//  Prefill booster tap: the rules behind the hidden states a request may ask the engine to leave on disk.
//
//  A program that grows its own adapter out of the vessel's activations (xmoe_rw's cold-slot clones) needs the rows the
//  prompt actually pushed through the late layers, while the vessel is still thinking. So a GEN / BGEN line may name a
//  directory with tap=<dir>, and only then:
//
//    h_pre   the last kMaxRows rows of layer taplayer's FFN input - the very rows the 5070's prefill booster reads
//            (prefill.cu hands l2::pf::step the same xh), written as one float16 [rows, N] .npy;
//    h_post  the newest row of the window that ended the turn, the head mixer's read (the same buffer
//            dd("result_norm") dumps), as one float16 [1, N] .npy;
//    cold    the K (layer, expert) pairs the routing tally fired least often, as l:e,l:e.
//    warm    the K pairs it fired most often that some tier can still run, as l:e:fires:TIER (TIER = L2 | L1).
//
//  Both files land through a name nobody reads and a rename, so a reader never sees half a tensor. The row math -
//  which rows of a chunk belong to the tail, and in which order a round buffer holds them - is here rather than in the
//  CUDA file, so tools/tap_rules_test.cpp can prove it on a desk with no card in the machine. So is the .npy header
//  and the float32 -> float16 rounding, both checked against numpy by the same test.
//
//  Nothing here touches CUDA, an Engine or a table: the counts, the row counts and the bytes come in as arguments.
#pragma once

#include <algorithm>
#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <utility>
#include <vector>
#include <unistd.h>

namespace fnx {
namespace tap {

// the tail a request leaves behind: 256 rows of 2560 float16 is 1.25 MiB, and xmoe_rw reads at most that many tokens
constexpr int kMaxRows = 256;

// Where a chunk's tail rows go in a round buffer of kMaxRows slots, and how many.
//
// The buffer holds the last kMaxRows rows seen so far: global row r lives in slot r % kMaxRows. A chunk of C rows ends
// at global row end_after (exclusive), so its last m = min(C, kMaxRows) rows are global rows [end_after - m, end_after)
// and land in slots starting at (end_after - m) % kMaxRows. That run wraps at most once, hence one or two copies.
struct Range {
    int slot = 0;   // the buffer slot the run starts at
    int row = 0;    // the chunk row it starts from
    int n = 0;      // how many rows
};

inline std::vector<Range> note_rows(long long end_after, int C) {
    std::vector<Range> out;
    if (C <= 0 || end_after <= 0) return out;
    const int m = C < kMaxRows ? C : kMaxRows;
    const long long start = end_after - m;                 // the oldest row the chunk keeps
    const long long slot0 = start % kMaxRows;              // and where it lives
    const int first = (int) std::min<long long>(m, kMaxRows - slot0);
    out.push_back({(int) slot0, C - m, first});
    if (m > first) out.push_back({0, C - m + first, m - first});
    return out;
}

// Reading the buffer back: after `total` rows, the newest tail starts at slot total % kMaxRows (or slot 0 when the
// prompt was short enough to never wrap) and runs for min(total, kMaxRows) rows.
struct Tail {
    long long slot = 0;   // the slot holding the oldest row of the tail
    int rows = 0;         // how many rows the tail has
};

inline Tail tail_of(long long total) {
    if (total <= 0) return {0, 0};
    if (total <= kMaxRows) return {0, (int) total};
    return {total % kMaxRows, kMaxRows};
}

// IEEE 754 half, round to nearest even: what numpy's '<f2' holds. Infinities and NaNs are kept (a NaN becomes quiet),
// a value under the smallest half subnormal becomes zero.
inline uint16_t f32_to_f16(float value) {
    uint32_t x = 0;
    std::memcpy(&x, &value, sizeof x);
    const uint16_t sign = (uint16_t) ((x >> 16) & 0x8000u);
    if ((x & 0x7f800000u) == 0x7f800000u)   // inf or nan
        return (uint16_t) (sign | (uint32_t) ((x & 0x007fffffu) ? 0x7e00u : 0x7c00u));
    int32_t exp = (int32_t) ((x >> 23) & 0xffu) - 127 + 15;   // the half's exponent
    uint32_t mant = x & 0x007fffffu;
    if (exp <= 0) {   // subnormal (or zero) in half: give the implicit bit back and shift down
        if (exp < -10) return sign;                  // below half of the smallest subnormal: rounds to zero
        mant |= 0x00800000u;
        const int shift = 14 - exp;                  // 15..25
        uint32_t half_mant = mant >> shift;
        const uint32_t rest = mant & ((1u << shift) - 1u);
        const uint32_t half = 1u << (shift - 1);
        if (rest > half || (rest == half && (half_mant & 1u))) ++half_mant;
        return (uint16_t) (sign | half_mant);        // a carry here makes it the smallest normal, as it should
    }
    if (exp >= 31) return (uint16_t) (sign | 0x7c00u);   // overflow: half's largest finite is 65504
    uint16_t h = (uint16_t) (sign | ((uint32_t) exp << 10) | (mant >> 13));
    const uint32_t rest = mant & 0x1fffu;
    if (rest > 0x1000u || (rest == 0x1000u && (h & 1u))) ++h;   // a carry may walk the exponent: that is correct
    return h;
}

inline std::vector<uint16_t> f32_to_f16(const std::vector<float>& v) {
    std::vector<uint16_t> out(v.size());
    for (size_t i = 0; i < v.size(); ++i) out[i] = f32_to_f16(v[i]);
    return out;
}

// numpy's v1.0 header for a C-contiguous float16 array of [rows, dim], padded the way numpy pads it so np.load reads it
inline std::string npy_header(int rows, int dim) {
    std::string line = "{'descr': '<f2', 'fortran_order': False, 'shape': (" + std::to_string(rows);
    if (dim >= 0) line += ", " + std::to_string(dim);
    line += "), }";
    const size_t count = 6 + 2 + 2;   // the magic, the version, and the header length that go before this line
    const size_t pad = 64 - ((count + line.size() + 1) % 64);
    line.append(pad, ' ');
    line += '\n';
    std::string out = std::string("\x93" "NUMPY", 6);
    out.push_back('\x01');
    out.push_back('\x00');
    const uint16_t len = (uint16_t) line.size();
    out.push_back((char) (len & 0xffu));
    out.push_back((char) (len >> 8));
    out += line;
    return out;
}

// The file, atomically: bytes into <path>.tmp-pid, then a rename over the name a reader may open at any moment. A tap
// directory on the same filesystem as itself makes that rename atomic; nothing ever reads a half-written tensor.
inline bool write_npy_f16(const std::string& path, const uint16_t* data, size_t n, int rows, int dim, std::string& err) {
    const std::string tmp = path + ".tmp-" + std::to_string((long) getpid());
    std::FILE* f = std::fopen(tmp.c_str(), "wb");
    if (!f) {
        err = tmp + ": " + std::strerror(errno);
        return false;
    }
    const std::string head = npy_header(rows, dim < 0 ? 0 : dim);
    bool ok = std::fwrite(head.data(), 1, head.size(), f) == head.size();
    if (ok && n) ok = std::fwrite(data, sizeof(uint16_t), n, f) == n;
    ok = (std::fclose(f) == 0) && ok;
    if (!ok) {
        std::remove(tmp.c_str());
        err = tmp + ": cannot write";
        return false;
    }
    if (std::rename(tmp.c_str(), path.c_str()) != 0) {
        err = path + ": " + std::strerror(errno);
        std::remove(tmp.c_str());
        return false;
    }
    return true;
}

inline bool write_npy_f16(const std::string& path, const std::vector<uint16_t>& v, int rows, int dim, std::string& err) {
    return write_npy_f16(path, v.data(), v.size(), rows, dim, err);
}

// The coldest K (layer, expert) pairs of a routing tally. The tally is the engine's own: unsigned
// [decode | prompt][NL][NEXP], so a pair's fire count is the sum of its two halves. Coldest = least fired; an expert
// that never fired is colder than one that fired once, and ties go to the lower layer then the lower expert, so the
// same engine and the same K always name the same slots.
inline std::vector<std::pair<int, int>> pick_cold(const std::vector<unsigned>& counts, int nl, int nexp, int k) {
    std::vector<std::pair<int, int>> out;
    if (nl <= 0 || nexp <= 0 || k <= 0) return out;
    const size_t half = (size_t) nl * (size_t) nexp;
    if (counts.size() < half) return out;
    struct Row {
        unsigned long long fires;
        int layer, expert;
    };
    std::vector<Row> all;
    all.reserve((size_t) nl * nexp);
    for (int l = 0; l < nl; ++l)
        for (int x = 0; x < nexp; ++x) {
            const size_t i = (size_t) l * nexp + (size_t) x;
            unsigned long long f = counts[i];
            if (counts.size() >= 2 * half) f += counts[half + i];
            all.push_back({f, l, x});
        }
    const size_t want = (size_t) k < all.size() ? (size_t) k : all.size();
    std::partial_sort(all.begin(), all.begin() + want, all.end(), [](const Row& a, const Row& b) {
        if (a.fires != b.fires) return a.fires < b.fires;
        if (a.layer != b.layer) return a.layer < b.layer;
        return a.expert < b.expert;
    });
    for (size_t i = 0; i < want; ++i) out.push_back({all[i].layer, all[i].expert});
    return out;
}

// the same list the front end can hand a python worker: "l:e,l:e,..."
inline std::string cold_csv(const std::vector<std::pair<int, int>>& v) {
    std::string s;
    for (const auto& p : v) {
        if (!s.empty()) s += ",";
        s += std::to_string(p.first) + ":" + std::to_string(p.second);
    }
    return s;
}

// The warm side of the same tally, for the learner that grows a fork out of the slots a prompt actually used
// (xmoe_rw's warm L2/L1 fork policy) rather than out of the coldest ones. The tally alone is not enough for that:
// a fork has to sit on an expert some tier can run right now, and an expert whose bank went back to a borrower
// answers from L3 - the parked block or the model's own file - until the tier's refill lifts it up again. So each
// fired pair carries the tier that holds its weights:
//
//   fires  the pair's fire count: both halves of the [decode | prompt][NL][NEXP] tally together
//   tier   who holds the weights - "L2" the spare card's arena, "L1" a first-tier card's own slot, "" nobody.
struct Fired {
    int layer = 0;
    int expert = 0;
    unsigned long long fires = 0;
    std::string tier;
};

// The K hottest pairs that both fired and have a tier. `tier_of(layer, expert)` answers from the caller's own
// tables - the arena's offsets, the bank lease's parked bitmap, the model's residency table - so this file keeps
// touching no Engine, no tier, no CUDA and no lock. A pair it leaves nameless drops out instead of reaching a
// worker as a slot no card can run, and a pair that never fired is not anybody's warm expert. Ordering is
// deterministic: fires descending, then the lower layer, then the lower expert, so two turns of one engine that
// fired the same way name the same rows.
template <class TierFn>
inline std::vector<Fired> pick_warm(const std::vector<unsigned>& counts, int nl, int nexp, int k,
                                    const TierFn& tier_of) {
    std::vector<Fired> out;
    if (nl <= 0 || nexp <= 0 || k <= 0) return out;
    const size_t half = (size_t) nl * (size_t) nexp;
    if (counts.size() < half) return out;   // a tally that is not the whole table is not guessed at
    for (int l = 0; l < nl; ++l)
        for (int x = 0; x < nexp; ++x) {
            const size_t i = (size_t) l * (size_t) nexp + (size_t) x;
            unsigned long long f = counts[i];
            if (counts.size() >= 2 * half) f += counts[half + i];
            if (f == 0) continue;
            const std::string t = tier_of(l, x);
            if (t.empty()) continue;
            out.push_back({l, x, f, t});
        }
    const size_t want = (size_t) k < out.size() ? (size_t) k : out.size();
    std::partial_sort(out.begin(), out.begin() + want, out.end(), [](const Fired& a, const Fired& b) {
        if (a.fires != b.fires) return a.fires > b.fires;
        if (a.layer != b.layer) return a.layer < b.layer;
        return a.expert < b.expert;
    });
    out.resize(want);
    return out;
}

// the same list a python worker can book: "l:e:fires:TIER,l:e:fires:TIER,...". One word, no spaces, and only the
// two tiers the pool's own rank reads are ever spelled here.
inline std::string warm_csv(const std::vector<Fired>& v) {
    std::string s;
    for (const Fired& f : v) {
        if (!s.empty()) s += ",";
        s += std::to_string(f.layer) + ":" + std::to_string(f.expert) + ":" + std::to_string(f.fires) + ":" +
             f.tier;
    }
    return s;
}

// A tap directory arrives as one word on a request line, so a space in it would be a different word. Anything else the
// engine will find out when it tries to write.
inline bool dir_ok(const std::string& dir) {
    if (dir.empty() || dir.size() > 4096) return false;
    for (char c : dir)
        if (c == ' ' || c == '\t' || c == '\n' || c == '\r') return false;
    return true;
}

}   // namespace tap
}   // namespace fnx
