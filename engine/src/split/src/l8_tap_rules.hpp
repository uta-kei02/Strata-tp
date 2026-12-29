//  Step 8b-2's minimal activation tap: the rules behind the (h_pre, h_post) pairs a desk run may ask for.
//
//  Step 8b-1 crystallized an identity fork: a seat's rows copied out of the mother, `alpha = 0`, so a republish moved
//  bytes but changed no answer.  A real distillation has to know what the seat actually did - the rows its experts
//  were handed and the rows they answered - and it has to know them for the few seats a route tally named, not for
//  every layer of every prompt.  So one environment variable names the seats, and nothing else changes:
//
//    FNX_TAP_SPEC="24:370,15:494"     (layer, expert) pairs, comma separated, nothing else; unset means off
//    FNX_TAP_OUT=/some/dir            where the tap files go; a path that is not a directory is a file prefix
//    FNX_TAP_MAX_SAMPLES=2048         rows kept per (layer, expert), the cap that stops a tap growing
//
//  What a reader gets is one file per card, because a split row's FFN answer is one partial sum per card
//  (prefill.cu:2400 writes each card's own slice into p.part and the ring adds the cards afterwards, exactly as
//  kernels.cu:901-907 does with topw).  A record is one pair's row of one seat:
//
//    layer, expert, token_pos, seq, h_pre[dim] float16, h_partial[dim] float16
//
//  and the reader adds the cards' partials in the same order the engine's ring does.  Nothing here pretends the
//  partial of one card is the FFN: with FNX_NCARD == 1 it is, and the file says how many cards the run had.
//
//  A seat the tier runs answers off-card, and the delta fold lives on that same step (l2_pf.cu:2741), so the tier's
//  step writes the very same framing: h_pre from the chunk's rows it copied and h_post from its own s.part, one file
//  per card because that loop runs one card's slice per turn.  A card record and a tier record are the same
//  quantity - that card's partial of the seat's down product, taken before any delta was added - so one reader and
//  one sum reads both.
//
//  Why the row math, the record framing and the float32 -> float16 rounding live here rather than in src/l8_tap.cpp:
//  src/tap_rules.hpp:1-21 states the same reason for the booster tap - a desk with no card in the machine has to be
//  able to prove them, and an arithmetic written down twice drifts (src/delta_apply.hpp:18-21).  tools/
//  l8_tap_rules_test.cpp walks every rule below, including the half rounding against the boundary values where a
//  tie goes to the even side.
//
//  Nothing here touches CUDA, an Engine, a table or a file: the counts and the bytes come in as arguments.
#pragma once

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <string>
#include <utility>
#include <vector>

namespace fnx {
namespace l8tap {

// The file's shape. A reader that cannot find the magic and the dim it expected refuses the file rather than reading
// halves out of the wrong width, which is the silent kind of wrong.
constexpr unsigned char kMagic[8] = { 'L', '8', 'T', 'A', 'P', '1', 0, 0 };
constexpr int kMagicBytes = 8;                 // six characters plus two zero pad bytes
constexpr int kVersion = 1;
constexpr int kHeaderBytes = 64;               // magic, version, dim, n_cards, cap, seat count, then seat pairs
constexpr int kRecordHeadBytes = 16;           // layer, expert, token_pos, seq, little endian
// Sixteen bytes of header past the counters hold (layer, expert) pairs as two unsigned shorts each, so a reader can
// tell "this file holds no row for seat 24:370" from "this file is truncated".  That is 9 seats; a spec may name 64,
// and the extra ones are still in the records.
constexpr int kSeatBytes = 4;
constexpr int kSeatsInHeader = (kHeaderBytes - 28) / kSeatBytes;

// One (layer, expert) pair the spec named.
struct Seat {
    int layer = -1;
    int expert = -1;
};

// The per-note copy cap: one cudaMemcpyAsync per row, so a note never queues more rows than this even when a seat's
// budget is wider.  512 rows of N = 2560 is 5 MiB of float and 2.5 MiB of half, which is the whole arena
// src/l8tap.cpp allocates - the cap is what keeps a 4096-token chunk from asking for a 100 MiB pinned buffer.
constexpr int kRowsPerNote = 512;

// ------------------------------------------------------------------ the spec, the cap and the path

// "24:370,15:494" -> two seats.  A null or empty value is not an error, it is the switch being off; anything that
// does not parse is a refusal the caller prints once, because a mistyped seat is a run whose tap silently collected
// nothing (or, worse, the wrong seat).
//
// The bounds are passed in rather than read from model.hpp: this header is included by a CPU test that has no model,
// and a negative nl/nexp of 0 skips the bound check for a caller that does not know the model.
inline bool parse_spec(const char* text, int nl, int nexp, std::vector<Seat>& out, std::string& err) {
    out.clear();
    if (!text || !text[0]) return true;   // off
    if (std::strlen(text) > 4096) {
        err = "FNX_TAP_SPEC is longer than 4096 characters: a tap names a handful of seats, not a layer table";
        return false;
    }
    const char* at = text;
    while (true) {
        // one item = digits, ':', digits.  No spaces, no sign, no leading zeros beyond a single "0", so "24 :370"
        // and "024:370" are refusals rather than surprises.
        const char* colon = at;
        while (*colon >= '0' && *colon <= '9') ++colon;
        if (colon == at) {
            err = std::string("FNX_TAP_SPEC ") + text + " names a seat without a layer number";
            return false;
        }
        if (colon - at > 1 && at[0] == '0') {
            err = std::string("FNX_TAP_SPEC ") + text + " writes a layer with a leading zero";
            return false;
        }
        if (*colon != ':') {
            err = std::string("FNX_TAP_SPEC ") + text + " has a seat with no ':' between the layer and the expert";
            return false;
        }
        const char* end = colon + 1;
        while (*end >= '0' && *end <= '9') ++end;
        if (end == colon + 1) {
            err = std::string("FNX_TAP_SPEC ") + text + " names a seat without an expert number";
            return false;
        }
        if (end - (colon + 1) > 1 && colon[1] == '0') {
            err = std::string("FNX_TAP_SPEC ") + text + " writes an expert with a leading zero";
            return false;
        }
        Seat s;
        s.layer = (int) std::strtoul(at, nullptr, 10);
        s.expert = (int) std::strtoul(colon + 1, nullptr, 10);
        if (nl > 0 && (s.layer < 0 || s.layer >= nl)) {
            err = "FNX_TAP_SPEC names layer " + std::to_string(s.layer) + ", and this model has layers 0.." +
                  std::to_string(nl - 1);
            return false;
        }
        if (nexp > 0 && (s.expert < 0 || s.expert >= nexp)) {
            err = "FNX_TAP_SPEC names expert " + std::to_string(s.expert) + ", and this model has experts 0.." +
                  std::to_string(nexp - 1);
            return false;
        }
        for (std::size_t k = 0; k < out.size(); ++k)
            if (out[k].layer == s.layer && out[k].expert == s.expert) {
                err = "FNX_TAP_SPEC names layer " + std::to_string(s.layer) + " expert " +
                      std::to_string(s.expert) + " twice: one seat, one budget";
                return false;
            }
        if (out.size() >= 64) {
            err = "FNX_TAP_SPEC names more than 64 seats: a tap is a diagnostic, not a full sweep";
            return false;
        }
        out.push_back(s);
        if (*end == '\0') return true;
        if (*end != ',') {
            err = std::string("FNX_TAP_SPEC ") + text + " has something that is not a seat after " +
                  std::string(at, (std::size_t) (end - at));
            return false;
        }
        at = end + 1;
        if (*at == '\0') {
            err = std::string("FNX_TAP_SPEC ") + text + " ends with a separator and no seat";
            return false;
        }
    }
}

// FNX_TAP_MAX_SAMPLES: rows kept per seat, default 2048, clamped to 1..65536.  Something that does not parse is the
// default rather than a refusal - the spec already had its chance to be refused, and a typo in a cap should cost a
// wider or narrower file, not the run.
inline int parse_max_samples(const char* text) {
    if (!text || !text[0]) return 2048;
    char* tail = nullptr;
    const long v = std::strtol(text, &tail, 10);
    if (!tail || tail == text || *tail != '\0') return 2048;
    if (v < 1) return 1;
    if (v > 65536) return 65536;
    return (int) v;
}

// One clean path, the same discipline src/tap_rules.hpp:261-266 holds for tap=.
inline bool path_ok(const std::string& path) {
    if (path.empty() || path.size() > 4096) return false;
    for (std::size_t k = 0; k < path.size(); ++k) {
        const char c = path[k];
        if (c == ' ' || c == '\t' || c == '\n' || c == '\r') return false;
    }
    return true;
}

// Where card `c`'s file goes. A directory (or a path that does not look like a file) gets a name of its own; a path
// that already ends in .bin is used as the leaf, with the card number in front of it.
inline std::string file_of(const std::string& out, int dim, int card) {
    char leaf[128];
    std::snprintf(leaf, sizeof leaf, "l8tap-dim%d-card%d.bin", dim, card);
    if (out.size() > 4 && out.compare(out.size() - 4, 4, ".bin") == 0) {
        const std::string stem = out.substr(0, out.size() - 4);
        return stem + "-card" + std::to_string(card) + ".bin";
    }
    if (!out.empty() && out[out.size() - 1] == '/') return out + leaf;
    return out + "/" + leaf;
}

// The same leaf for one *window* of a long-running process (Step 8b-3's rotate).
//
// Generation 0 is the name above, byte for byte, so every reader that knows `l8tap-dim2560-card0.bin` keeps finding
// the leaf it has always found. A later window gets the same shape with its number in front of the card:
// `l8tap-dim2560-g1-card0.bin` opens fresh while the window it follows stands where it was. That is the whole race
// story of an online tap - a runner that rotates between its passes must never have the file it has not read yet
// reopened in "wb" under it - and it costs one integer in a name rather than a rename, a link or a lock file.
inline std::string file_of_window(const std::string& out, int dim, int card, int gen) {
    const std::string one = file_of(out, dim, card);
    if (gen <= 0) return one;
    const std::string tail = "-card" + std::to_string(card) + ".bin";
    if (one.size() > tail.size() && one.compare(one.size() - tail.size(), tail.size(), tail) == 0)
        return one.substr(0, one.size() - tail.size()) + "-g" + std::to_string(gen) + tail;
    return one + ".g" + std::to_string(gen);
}

// ------------------------------------------------------------------ the framing

inline int record_bytes(int dim) { return kRecordHeadBytes + dim * 4; }   // two rows of float16

inline void put_u32(unsigned char* p, unsigned int v) {
    for (int k = 0; k < 4; ++k) p[k] = (unsigned char) ((v >> (8 * k)) & 0xFFu);
}
inline unsigned int get_u32(const unsigned char* p) {
    unsigned int v = 0;
    for (int k = 0; k < 4; ++k) v |= (unsigned int) p[k] << (8 * k);
    return v;
}

// The header: what the writer is, how wide a row is, how many cards answered, what the cap was, and the first seats
// it was told to watch, so a reader can tell a truncated file from a seat that never fired.
inline void encode_header(unsigned char* p, int dim, int n_cards, int max_samples, const std::vector<Seat>& seats) {
    std::memset(p, 0, (std::size_t) kHeaderBytes);
    std::memcpy(p, kMagic, (std::size_t) kMagicBytes);
    put_u32(p + 8, (unsigned int) kVersion);
    put_u32(p + 12, (unsigned int) dim);
    put_u32(p + 16, (unsigned int) n_cards);
    put_u32(p + 20, (unsigned int) max_samples);
    put_u32(p + 24, (unsigned int) seats.size());
    for (std::size_t k = 0; k < seats.size() && (int) k < kSeatsInHeader; ++k) {
        const unsigned int at = 28u + (unsigned int) k * (unsigned int) kSeatBytes;
        p[at] = (unsigned char) ((unsigned int) seats[k].layer & 0xFFu);
        p[at + 1] = (unsigned char) (((unsigned int) seats[k].layer >> 8) & 0xFFu);
        p[at + 2] = (unsigned char) ((unsigned int) seats[k].expert & 0xFFu);
        p[at + 3] = (unsigned char) (((unsigned int) seats[k].expert >> 8) & 0xFFu);
    }
}

// True when a header says "a tap of this width and this many cards". The seat list is not checked: a file with fewer
// seats than the spec asked for is a seat that never fired, which is a fact about the prompt, not a broken file.
inline bool header_matches(const unsigned char* p, int dim, int n_cards) {
    if (std::memcmp(p, kMagic, (std::size_t) kMagicBytes) != 0) return false;
    if ((int) get_u32(p + 8) != kVersion) return false;
    if ((int) get_u32(p + 12) != dim) return false;
    return (int) get_u32(p + 16) == n_cards;
}

inline void encode_record(unsigned char* p, int layer, int expert, int token_pos, int seq) {
    put_u32(p + 0, (unsigned int) layer);
    put_u32(p + 4, (unsigned int) expert);
    put_u32(p + 8, (unsigned int) token_pos);
    put_u32(p + 12, (unsigned int) seq);
}

struct RecordHead {
    int layer = 0;
    int expert = 0;
    int token_pos = 0;
    int seq = 0;
};

inline RecordHead decode_record(const unsigned char* p) {
    RecordHead r;
    r.layer = (int) get_u32(p + 0);
    r.expert = (int) get_u32(p + 4);
    r.token_pos = (int) get_u32(p + 8);
    r.seq = (int) get_u32(p + 12);
    return r;
}

// ------------------------------------------------------------------ float32 -> float16, round to nearest even
//
// The same rounding __float2half answers with, and the same one numpy's float16 answers with, so the .bin a card
// wrote and the tensor a distiller builds out of it are the same numbers.  Every band is spelled out:
//   inf / NaN -> inf / a quiet NaN,
//   the unbiased exponent at or above 16 -> inf (nothing below it can round back into the finite band),
//   E == 15 with a mantissa that carries -> inf, which is what IEEE asks at the midpoint between the largest finite
//   half and the next value up,
//   E <= -15 -> a subnormal, and a carry out of the 10 kept bits lands on the smallest normal by itself,
//   E <= -18 -> zero (half of the smallest subnormal is 2^-25, and a tie there goes to the even side, which is 0).
inline unsigned short h_from_f32(float value) {
    unsigned int x = 0;
    __builtin_memcpy(&x, &value, sizeof x);
    const unsigned int sign = (x >> 16) & 0x8000u;
    const unsigned int em = x & 0x7fffffffu;               // exponent and mantissa, sign apart
    const unsigned int mantissa_raw = em & 0x7fffffu;
    if (em >= 0x7f800000u)                                 // inf or NaN
        return (unsigned short) (sign | (em > 0x7f800000u ? 0x7e00u : 0x7c00u));
    int exp = (int) ((em >> 23) & 0xffu) - 127 + 15;       // the half's *biased* exponent
    if (exp > 30) return (unsigned short) (sign | 0x7c00u);
    if (exp <= 0) {
        if (exp < -17) return (unsigned short) sign;
        const unsigned int mantissa = mantissa_raw | 0x800000u;   // the implicit leading one
        const int shift = 14 - exp;                                  // 14 .. 31
        const unsigned int round_bit = 1u << (shift - 1);        // the top dropped bit
        const unsigned int kept = mantissa >> (unsigned) shift;
        // Everything dropped is the round bit plus the sticky bits under it, and a tie goes to the even side -- the
        // last kept bit, not the round bit, is what "even" means here.
        const unsigned int dropped = mantissa & (((unsigned) 1u << (unsigned) shift) - 1u);
        const unsigned int lsb = kept & 1u;
        const unsigned int up = (dropped > round_bit || (dropped == round_bit && lsb)) ? 1u : 0u;
        return (unsigned short) (sign | (kept + up));               // 0x400 is the smallest normal
    }
    unsigned int mantissa = mantissa_raw;
    const unsigned int round_bit = 0x1000u;                 // half of the 13 bits a half drops
    unsigned int kept = mantissa >> 13;
    const unsigned int lost = mantissa & 0x1fffu;
    const unsigned int lsb = kept & 1u;
    if (lost > round_bit || (lost == round_bit && lsb)) {
        ++kept;
        if (kept == 0x400u) {
            kept = 0;
            ++exp;
            if (exp > 30) return (unsigned short) (sign | 0x7c00u);
        }
    }
    return (unsigned short) (sign | ((unsigned int) exp << 10) | kept);
}

// One pair's answer, as the engine's own ring adds it: a card's partial is float, and the two cards' partials are
// exchanged as float16 (prefill.cu's ring sends f16 rows), so a float16 partial beside a float16 partial is what the
// machine really held.
inline unsigned short h_sum2(float a, float b) { return h_from_f32(a + b); }

// ------------------------------------------------------------------ which pairs are this seat's
//
// topi[p] is the expert of pair p and the token of pair p is p / TOPK (prefill.cu:286-287, where k_pf_fill writes
// gu[j].y[k] = p / TOPK and gu[j].out[k] = p).  The caller passes TOPK rather than this header naming a model.  So a seat's rows are exactly the pairs whose topi names it, and the
// token position of one is tok0 + p / TOPK.  No kernel, no job table: the same table the jobs were filled from.
inline void pick_pair_rows(const int* topi, int P, int topk, int expert, int cap, std::vector<int>& pairs,
                           std::vector<int>& tokens) {
    pairs.clear();
    tokens.clear();
    if (!topi || P <= 0 || cap <= 0) return;
    int last_token = -1;
    for (int p = 0; p < P && (int) pairs.size() < cap; ++p) {
        if (topi[p] != expert) continue;
        pairs.push_back(p);
        const int t = (topk > 0) ? (p / topk) : p;   // TOPK, the pair count of one token (model.hpp:33/:43)
        if (t != last_token) {
            last_token = t;
            tokens.push_back(t);
        }
    }
}

// A seat the tier runs answers off-card (prefill.cu:2360's pf_run table: 0 = the tier runs that expert), and its row
// of p.part keeps whatever the previous chunk left in it (prefill.cu:288-290's comment on k_pf_topw_mask).  So a
// tapped seat with run[e] == 0 has no h_post to give, and the tap says nothing rather than recording a stale row.
inline bool seat_answers_on_card(const int* run, int expert) {
    if (!run) return true;                 // no tier on this layer: the card computed all of it
    return run[expert] != 0;
}

// The same table read from the other side, for the seat the tier runs.  Its rows are not missing: they are one step
// away (l2_pf.cu:2650's step holds this chunk's FFN input in s.xin and answers pair by pair into s.part before
// fold_apply touches it at :2741), so the tier's own tap asks this question and records there.
//
// The polarity is the trap and is spelled out.  l2_pf.cu:1838 builds the two run tables from one `take` array: the
// tier's device table says 1 = the tier runs it (l2_pf.cu:109) while the cards' mapped table says 0 = the tier runs
// it (l2_pf.cu:110), and run_card(l) goes null for a layer the tier does not take at all (l2_pf.cu:963-967).  The
// tap reads the *cards'* table from both sides, so the two readings below are complements and a seat is recorded
// exactly once per chunk - which is what tools/l8_tap_rules_test.cpp holds against the mirrored tables.
inline bool seat_answers_on_tier(const int* run, int expert) {
    if (!run) return false;                // no tier on this layer: the card computed all of it
    return run[expert] == 0;               // the card skips it, which is the tier answering
}

// The invariant both paths rest on: one seat answers on one side, whichever side the run table put it on.
inline bool answered_on_exactly_one_side(const int* run, int expert) {
    return seat_answers_on_card(run, expert) != seat_answers_on_tier(run, expert);
}

// Is this seat still alive for the tap, as opposed to which side answers it this moment?
//
// The first build of this tap answered both questions with one flag each (l8_tap.cpp's said_off / said_tier), and on
// a run with the dynamic tier that was wrong twice over. `l2: dyn` moves seats between the cards and the tier while
// the same process serves - the desk run's own banner sets FNX_L2_DYN=2 (logs/tmp/s8b2_pilot/engine_apply.log:8) and
// its engine log says so per look (logs/tmp/s8b2_pilot/strata-tp.log:2561 "swap: 64 pairs ... in 33.2 ms") - so "the
// tier runs it" is a fact about this pass and not a life sentence. A seat that retired from the card side retired from
// the tier side too, and the process recorded nothing more for it: 3 rows per card where the boot before it had
// recorded 555 (logs/work.log:20211-20215), which is the whole reason a distiller got a 64-byte header and no record.
//
// So the budget is the only permanent answer here. `left <= 0` retires a seat, and the run table only routes it:
// whichever side it is standing on records, and the other side's question costs one array read.
inline bool seat_records_on_card(int left, const int* run, int expert) {
    return left > 0 && seat_answers_on_card(run, expert);
}

// The tier's side of the same two-part question - same budget, opposite reading of the cards' table.
inline bool seat_records_on_tier(int left, const int* run, int expert) {
    return left > 0 && seat_answers_on_tier(run, expert);
}

// The cap, in the order that matters: the seat's own remaining budget first, then the per-note copy cap, then the
// pairs this chunk really holds.
// The same budget asked a second time, because a tier step plans its rows once and writes them once *per card*: the
// plan above sizes a note against `left`, then every card that saw the step writes that note (l8_tap.cpp:tier_close).
// Two cards, one plan, and the seat spent up to twice what it had -- window 2 of the desk run closed at
// `24:370:2080:-32` with FNX_TAP_MAX_SAMPLES=2048, 64 rows for a seat with 32 left
// (logs/tmp/s8b3_online/run.json, tap windows).  The rows are already in the staging arena when this is asked; what
// it decides is how many of them reach the leaf, so a file never carries a row past the cap and `left` never goes
// below zero.  One card per step (NCARD == 1) takes exactly what was planned, as before.
inline int rows_to_write(int seat_left, int planned) {
    if (seat_left <= 0 || planned <= 0) return 0;
    return planned < seat_left ? planned : seat_left;
}

inline int rows_to_take(int seat_left, int pairs_here) {
    int n = pairs_here;
    if (n > seat_left) n = seat_left;
    if (n > kRowsPerNote) n = kRowsPerNote;
    return n < 0 ? 0 : n;
}

}   // namespace l8tap
}   // namespace fnx
