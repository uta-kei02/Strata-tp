//  The host fold the L2 tier checks its arena against: the shape it had, the shape it has, and the definition, all
//  three over the same bytes (src/l2_fold.hpp).
//
//  host_fold() kept one running pair per thread in one shared array and let every 4-byte word bounce a cache line
//  between the cores that were supposed to be working beside each other: over 1 GiB in 1024 pieces, 2045.4 MB/s on
//  one thread, 82.2 on two, 125.6 on eight, and 37949.5 on eight with the counters kept to themselves. The counters
//  are the thread's own now. That has to be invisible: the pair the fold prints is the pair the card's k_fold_one
//  answers for the same bytes, and the load's selftest compares the two -- one value moved by the refactor and every
//  load fails its own copy check.
//
//  A desk proves it three ways, with no card anywhere near it:
//
//    1. the fold's definition. One range walked in order -- 4-byte little-endian words from the range's own
//       beginning, then the bytes a whole word does not cover, each added and xored as itself -- held up against the
//       implementation, so neither of the two is graded only against the other.
//    2. the shape that was there before. old_host_fold() below is the original body of src/l2_offload.cu, shared
//       array and all, and old_host_fold_all() is its original host_fold_all. Piece counts run 1..12 so the pool
//       lands on every size from one thread to eight; lengths run 0..43 bytes, so the 1, 2 and 3 byte remainders a
//       real expert row ends with are hit again and again; and every piece starts 0, 1, 2 or 3 bytes off a word
//       boundary, which is how a [gate|up] half and a gathered down slice lie next to each other in a block.
//    3. the padded slots host_fold_all() keeps now. Its accumulator block is a cache line wide and starts on one,
//       and the case that needs it is the small one -- two or three results and eight threads, where two threads
//       used to write inside one line. The ranges are the shape a checked trade hands it: 256 KiB cuts with odd
//       leftovers, several results open at once, result indices out of the order they were asked for.
//
//  A CPU pass proves the rule, not the card: k_fold_one folds the arena on a machine with the card in it, and the
//  load's own selftest is the comparison of the two. Nothing here reaches a GPU, and every byte comes from a rule
//  rather than from chance, so a failure repeats.
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

#include "../src/l2_fold.hpp"

using fnx::l2::fold::HostSeg;
using fnx::l2::fold::Piece;
using fnx::l2::fold::host_fold;
using fnx::l2::fold::host_fold_all;

static int fails = 0;
static void check(bool ok, const std::string& m) {
    if (!ok) {
        std::printf("FAIL: %s\n", m.c_str());
        ++fails;
    }
}

namespace {

// named by a rule, never by chance: the same run fails the same way twice
struct Lcg {
    unsigned long long s = 0x9e3779b97f4a7c15ull;
    unsigned long long next() {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        return s;
    }
    size_t below(size_t n) { return n == 0 ? 0 : (size_t) (next() % n); }
};

// 4 MiB: room for the 256 KiB cuts a trade makes, their odd leftovers, and one piece wide enough to straddle pages
constexpr size_t kPool = 4ull << 20;

std::vector<unsigned char> make_pool() {
    std::vector<unsigned char> pool(kPool);
    Lcg r;
    for (size_t i = 0; i < kPool; ++i) pool[i] = (unsigned char) (unsigned) r.next();
    return pool;
}

// The fold as it is defined, walked by one thread in one order: words from the range's own beginning, then whatever
// bytes a word does not cover. Both operations commute, so the total over several ranges is this per range added
// together in any order -- which is exactly the licence the threads and the card take.
void fold_ref(const unsigned char* p, size_t n, unsigned long long& s, unsigned long long& x) {
    const size_t nw = n >> 2;
    for (size_t i = 0; i < nw; ++i) {
        const unsigned long long w = (unsigned long long) p[4 * i] | ((unsigned long long) p[4 * i + 1] << 8) |
                                     ((unsigned long long) p[4 * i + 2] << 16) | ((unsigned long long) p[4 * i + 3] << 24);
        s += w;
        x ^= w;
    }
    for (size_t i = 4 * nw; i < n; ++i) {
        s += p[i];
        x ^= (unsigned long long) p[i];
    }
}

// The original src/l2_offload.cu host_fold, copied through unchanged: one element per thread in one array, added and
// xored once per word. Eight threads' eight elements are 64 bytes -- one line -- which is the cost being removed.
void old_host_fold(const std::vector<Piece>& pieces, unsigned long long& sum, unsigned long long& xr) {
    sum = 0;
    xr = 0;
    const int nth = std::min<int>(8, (int) pieces.size());
    if (nth <= 0) return;
    std::vector<unsigned long long> ps((size_t) nth, 0), px((size_t) nth, 0);
    std::vector<std::thread> th;
    for (int t = 0; t < nth; ++t)
        th.emplace_back([&, t] {
            const size_t a = pieces.size() * (size_t) t / (size_t) nth, b = pieces.size() * (size_t) (t + 1) / (size_t) nth;
            for (size_t k = a; k < b; ++k) {
                const unsigned char* p = (const unsigned char*) pieces[k].src;
                const size_t n = pieces[k].len, nw = n >> 2;
                for (size_t i = 0; i < nw; ++i) {
                    const unsigned long long w = (unsigned long long) p[4 * i] | ((unsigned long long) p[4 * i + 1] << 8) |
                                                 ((unsigned long long) p[4 * i + 2] << 16) | ((unsigned long long) p[4 * i + 3] << 24);
                    ps[(size_t) t] += w;
                    px[(size_t) t] ^= w;
                }
                for (size_t i = 4 * nw; i < n; ++i) {
                    ps[(size_t) t] += p[i];
                    px[(size_t) t] ^= (unsigned long long) p[i];
                }
            }
        });
    for (std::thread& x : th) x.join();
    for (int t = 0; t < nth; ++t) {
        sum += ps[(size_t) t];
        xr ^= px[(size_t) t];
    }
}

// The original host_fold_all, copied through unchanged: a thread's block is nres * 2 words, with no room between one
// block and the next, so the two or three pairs a checked trade asks for put neighbours on one line.
void old_host_fold_all(const std::vector<HostSeg>& segs, int nres, std::vector<unsigned long long>& out) {
    out.assign((size_t) nres * 2, 0ull);
    std::vector<HostSeg> part;
    for (const HostSeg& s : segs) {
        for (unsigned long long cut = 0; cut < s.len;) {
            unsigned long long take = s.len - cut;
            if (take > (256ull << 10)) take = 256ull << 10;
            if (take > 3ull) take &= ~3ull;
            part.push_back({s.p + cut, take, s.out});
            cut += take;
        }
    }
    const int nth = std::min<int>(8, (int) part.size());
    if (nth <= 0) return;
    std::vector<unsigned long long> ps((size_t) nth * (size_t) nres * 2, 0ull);
    std::vector<std::thread> th;
    for (int t = 0; t < nth; ++t)
        th.emplace_back([&, t] {
            const size_t a = part.size() * (size_t) t / (size_t) nth, b = part.size() * (size_t) (t + 1) / (size_t) nth;
            unsigned long long* mine = &ps[(size_t) t * (size_t) nres * 2];
            for (size_t k = a; k < b; ++k) {
                const unsigned char* p = (const unsigned char*) part[k].p;
                const size_t n = (size_t) part[k].len, nw = n >> 2;
                for (size_t i = 0; i < nw; ++i) {
                    const unsigned long long w = (unsigned long long) p[4 * i] | ((unsigned long long) p[4 * i + 1] << 8) |
                                                 ((unsigned long long) p[4 * i + 2] << 16) | ((unsigned long long) p[4 * i + 3] << 24);
                    mine[(size_t) part[k].out * 2] += w;
                    mine[(size_t) part[k].out * 2 + 1] ^= w;
                }
                for (size_t i = 4 * nw; i < n; ++i) {
                    mine[(size_t) part[k].out * 2] += p[i];
                    mine[(size_t) part[k].out * 2 + 1] ^= (unsigned long long) p[i];
                }
            }
        });
    for (std::thread& x : th) x.join();
    for (int t = 0; t < nth; ++t)
        for (int r = 0; r < nres; ++r) {
            out[(size_t) r * 2] += ps[(size_t) t * (size_t) nres * 2 + (size_t) r * 2];
            out[(size_t) r * 2 + 1] ^= ps[(size_t) t * (size_t) nres * 2 + (size_t) r * 2 + 1];
        }
}

// ---------------------------------------------------------------- 1. pieces: what the selftest hands the fold
void one_piece_round(Lcg& r, const std::vector<unsigned char>& pool, int round, std::vector<int>& pools_seen) {
    const size_t np = 1 + r.below(12);                       // 1..12: every pool size from 1 thread to 8
    std::vector<Piece> pieces;
    unsigned long long rs = 0, rx = 0;                       // the definition, range by range
    for (size_t k = 0; k < np; ++k) {
        size_t len = r.below(44);                            // 0..43: 1, 2 and 3 leftover bytes, over and over
        if (r.below(4) == 0) len = 4096 + r.below(4096);     // worth a thread's while, remainder still odd
        if (round % 7 == 3 && k == 0) len = (256ull << 10) + 7;   // a piece no single thread fits in its head
        const size_t off = r.below(kPool - len);             // alignment 0..3 against a word boundary, by chance
        pieces.push_back({(const char*) (pool.data() + off), len});
        fold_ref(pool.data() + off, len, rs, rx);
    }
    unsigned long long ns = 0, nx = 0;
    host_fold(pieces, ns, nx);
    unsigned long long os = 0, ox = 0;
    old_host_fold(pieces, os, ox);
    check(ns == rs && nx == rx, "host_fold left the fold's definition (round " + std::to_string(round) + ")");
    check(ns == os && nx == ox, "host_fold changed the pair the shared-array shape gave (round " + std::to_string(round) + ")");
    const int nth = std::min<int>(8, (int) pieces.size());
    if (std::find(pools_seen.begin(), pools_seen.end(), nth) == pools_seen.end()) pools_seen.push_back(nth);
}

void pieces_match_the_definition() {
    const std::vector<unsigned char> pool = make_pool();
    Lcg r;
    std::vector<int> pools_seen;
    for (int round = 0; round < 400; ++round) one_piece_round(r, pool, round, pools_seen);
    // an arena nobody filled: no threads at all, and the pair of nothing
    unsigned long long s = 1, x = 1;
    host_fold(std::vector<Piece>{}, s, x);
    check(s == 0 && x == 0, "an empty piece list is not the pair of nothing");
    std::sort(pools_seen.begin(), pools_seen.end());
    std::printf("fold rounds=400 pool sizes covered:");
    for (int c : pools_seen) std::printf(" %d", c);
    std::printf("\n");
    check(pools_seen.size() == 8, "the rounds never asked for every pool size from one thread to eight");
}

// ---------------------------------------------------------------- 2. ranges: what a checked trade hands it
void ranges_match_the_definition() {
    const std::vector<unsigned char> pool = make_pool();
    Lcg r;
    int padded_cases = 0;   // nres small enough that the old blocks shared a line, with 8 threads to share it
    for (int round = 0; round < 300; ++round) {
        const int nres = (int) r.below(4);        // 0..3; the trades run at 1..3, which is where lines were shared
        const size_t nseg = nres == 0 ? 0 : 1 + r.below(9);
        std::vector<HostSeg> segs;
        std::vector<unsigned long long> ref((size_t) nres * 2, 0ull);
        std::vector<size_t> lens;
        for (size_t k = 0; k < nseg; ++k) {
            size_t len = r.below(601);                                    // odd remainders at the 4-byte rule again
            if (r.below(5) == 0) len = (256ull << 10) + r.below(9);       // across a cut, odd by 0..8 bytes
            if (round % 11 == 5 && k == 0) len = (256ull << 10) - 1;      // just short of a cut: tail stays last
            const size_t off = r.below(kPool - len);
            const int out = (int) r.below((size_t) nres);                 // asked for out of order, on purpose
            segs.push_back({(const char*) (pool.data() + off), (unsigned long long) len, out});
            lens.push_back(len);
            fold_ref(pool.data() + off, len, ref[(size_t) out * 2], ref[(size_t) out * 2 + 1]);
        }
        std::vector<unsigned long long> got, old;
        host_fold_all(segs, nres, got);
        old_host_fold_all(segs, nres, old);
        check(got.size() == ref.size(), "host_fold_all returned a different number of pairs (round " + std::to_string(round) + ")");
        bool same_ref = got.size() == ref.size();
        for (size_t i = 0; same_ref && i < ref.size(); ++i) same_ref = got[i] == ref[i];
        check(same_ref, "host_fold_all left the fold's definition (round " + std::to_string(round) + ")");
        bool same_old = got.size() == old.size();
        for (size_t i = 0; same_old && i < old.size(); ++i) same_old = got[i] == old[i];
        check(same_old, "host_fold_all changed the pair the unpadded shape gave (round " + std::to_string(round) + ")");
        bool roomy = true;
        for (size_t n : lens)
            if (n < 4) roomy = false;                                     // a part per segment: 8 of them is 8 threads
        if (nres >= 1 && nres <= 3 && segs.size() >= 8 && roomy) ++padded_cases;
    }
    check(padded_cases > 0, "no round landed on the case the padding is for: two or three pairs, eight threads");
    std::printf("fold_all rounds=300 padded-slot rounds=%d\n", padded_cases);
}

}  // namespace

int main() {
    pieces_match_the_definition();
    ranges_match_the_definition();

    if (fails == 0)
        std::printf("ok (0 failures)\n");
    else
        std::printf("%d failure(s)\n", fails);
    std::printf("l2_fold_parity_test: pool=%zu KiB, old shape replayed beside the new one and beside the definition\n",
                kPool >> 10);
    return fails;
}
