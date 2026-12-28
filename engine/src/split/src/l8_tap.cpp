//  Step 8b-2's activation tap, the card side of src/l8_tap_rules.hpp. The contract is in src/l8_tap.hpp; the rules -
//  what a spec means, which pairs belong to a seat, how a float32 becomes a float16, how a file is framed - live in
//  the header, where tools/l8_tap_rules_test.cpp walks them on a desk with no card in the machine.
//
//  This file is the part that needs a stream, and it has no kernel and opens no stream: the pair table and the rows
//  come across with cudaMemcpyAsync on the stream that wrote them and one cudaStreamSynchronize, which is the shape
//  src/tap.cpp:66-118 holds for the booster tap and prefill.cu:700-714 already holds for FNX_PF_HC_CHECK=1. Nothing
//  is allocated until a run names FNX_TAP_SPEC, and the page-locked arena is sized by kRowsPerNote rather than by the
//  chunk, so a 4096-token chunk asks for the same 7.5 MiB a 16-token chunk does. The split's device image - every
//  kernel, its registers, its stack - is exactly what it was before the tap existed, which is what Gate B's
//  cuobjdump diff proves.
//
//  The tap is a run-long diagnostic rather than a per-request one: the environment named the seats before the process
//  started, so the files stay open across prompts and one seat's FNX_TAP_MAX_SAMPLES rows are a budget for the
//  process. A seat that never fires leaves a header and no record, which is the honest answer: the prompt never
//  routed to it.  A seat the tier runs leaves no record in the card's file (that card's row of part holds the
//  previous chunk's bytes) but is recorded by the tier's own step through tier_open / tier_card / tier_close below,
//  because that is where its answer and the delta fold both live (l2_pf.cu:2740-2743).
#include "l8_tap.hpp"

#include "l8_tap_rules.hpp"
#include "model.hpp"

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

#include <sys/stat.h>   // stats() asks which of the leaves it names really exist

namespace fnx {
namespace l8tap {
namespace {

// One seat the spec named, plus what it has taken and what has already been said about it.
struct SeatBook {
    Seat seat;
    int left = 0;           // rows this seat may still take, process-wide
    int taken = 0;          // the seq the next record of this seat gets
    bool said_off = false;  // a card was found not to answer it: printed once, and nothing else says it again
    bool said_tier = false; // the tier was found not to run it: printed once, and nothing else says it again
    bool said_tier_rows = false;  // its first rows came off the tier: printed once, so a reader knows where
    bool said_full = false; // its budget is spent: printed once
};

// Can this seat still produce a row at all? Its budget is the only permanent answer (src/l8_tap_rules.hpp:
// seat_records_on_card, which says the same thing per side).
//
// It used to be two answers, and both were wrong on a run with the dynamic tier. `l2: dyn` moves a seat between the
// cards and the tier while the same process serves - the desk run boots with FNX_L2_DYN=2
// (logs/tmp/s8b2_pilot/engine_apply.log:8) and its engine says what it moved per look
// (logs/tmp/s8b2_pilot/strata-tp.log:2561, "swap: 64 pairs ... in 33.2 ms") - and a seat that had latched said_off was
// dead on *both* paths from then on: the tap that had recorded 555 rows per card in one boot ended the next one with
// 3, which is how a distiller came away with a 64-byte header and nothing to train on (logs/work.log:20211-20215). So
// said_off / said_tier say a sentence once, and only the budget retires a seat.
bool retired(const SeatBook& bk) { return bk.left <= 0; }

// The same question for the tier's step. Which side a seat is standing on is asked per pass, from the cards' run
// table (src/l8_tap_rules.hpp:seat_answers_on_tier), and never remembered across one.
bool retired_tier(const SeatBook& bk) { return bk.left <= 0; }

struct Card {
    float* part_h = nullptr;    // page-locked: kRowsPerNote rows of N floats, this card's partial answers
    uint16_t* xh_h = nullptr;   // page-locked: kRowsPerNote rows of N halves, the rows the seat was handed
    int* topi_h = nullptr;      // page-locked: this chunk's pair table, grown when a wider chunk comes
    size_t topi_bytes = 0;
    std::vector<unsigned char> rec;   // one framed record, reused row after row
    FILE* f = nullptr;
    bool tried = false;         // the open was attempted: a path that refused is not retried per layer
};

// One seat's rows for one tier step: which seat it is, where its staging starts (two seats of one layer share one
// arena), the pairs that belong to it, the tokens they came from, and the position the chunk starts at.
struct TierSeat {
    int book = 0;           // index into State::book, so taken and left move with the book
    int stage_off = 0;      // rows an earlier seat of the same layer already staged in front of these
    int tok0 = 0;           // this chunk's first token position (l2_pf.cu:2650's caller hands it in)
    int n = 0;              // rows this seat takes this step
    std::vector<int> pairs, tokens;
};

// What one tier step has queued and not yet written. tier_open fills it, tier_card queues a card's rows into it,
// tier_close writes the records and clears it. The prefill thread is the only caller of all three (l2_pf.cu's step
// and prefill.cu:2411 run on it), and each of them holds State::mu, so nothing can see this half-filled.
struct TierPending {
    bool on = false;
    int layer = -1;
    bool card_seen[NCARD] = {};
    std::vector<TierSeat> seats;

    void reset() {
        on = false;
        layer = -1;
        for (int c = 0; c < NCARD; ++c) card_seen[c] = false;
        seats.clear();
    }
};

struct State {
    std::once_flag once;
    std::atomic<bool> armed_{false};
    std::atomic<bool> live[NL];   // this layer holds a seat that can still answer on a card
    std::atomic<bool> live_tier[NL];   // this layer holds a seat that can still answer on the tier
    std::mutex mu;
    Card card[NCARD];             // one arena and one file per card: each card answers its own slice of the row
    bool broken = false;          // a copy or a file did not take: keep what landed, stop tapping
    std::vector<SeatBook> book;
    int cap = 2048;
    std::string out;
    long long records = 0;        // rows written, summed over seats and cards
    long long tier_records = 0;   // of those, the rows the tier's step answered
    TierPending tier;             // what the current tier step queued, between tier_open and tier_close
    int gen = 0;                  // windows opened: the boot's own is 0, and rotate() moves to 1
};

State& state() {
    static State s;
    return s;
}

// What one card's arena holds: the answers and the inputs of kRowsPerNote rows. The arena is allocated while that
// card's device is current - note() runs inside prefill.cu:1591-1594's per-card loop, which has already called
// cudaSetDevice for it - so no copy ever crosses a card boundary.
constexpr size_t kPartBytes = (size_t) kRowsPerNote * (size_t) N * sizeof(float);
constexpr size_t kXhBytes = (size_t) kRowsPerNote * (size_t) N * sizeof(uint16_t);
constexpr size_t kArenaBytes = kPartBytes + kXhBytes;

// with or without the lock: which layers still have a seat that can answer
void retire_layers(State& S) {
    for (int l = 0; l < NL; ++l) {
        bool any = false, any_tier = false;
        for (size_t k = 0; k < S.book.size(); ++k) {
            if (S.book[k].seat.layer != l) continue;
            if (!retired(S.book[k])) any = true;
            if (!retired_tier(S.book[k])) any_tier = true;
        }
        S.live[(size_t) l].store(any, std::memory_order_relaxed);
        S.live_tier[(size_t) l].store(any_tier, std::memory_order_relaxed);
    }
}

void shut_all(State& S) {
    for (int l = 0; l < NL; ++l) {
        S.live[(size_t) l].store(false, std::memory_order_relaxed);
        S.live_tier[(size_t) l].store(false, std::memory_order_relaxed);
    }
}

// with the lock held: a copy or a write did not take. The rows already in the file are a clean prefix - a record is
// only ever written once both of its copies have landed - so what landed stands and the rest of the run is not tapped.
void off_locked(State& S, const std::string& what) {
    S.broken = true;
    shut_all(S);
    std::fprintf(stderr, "fnx: l8tap: off: %s\n", what.c_str());
}

// Read the environment once. A spec that does not parse is a refusal printed once and a run that taps nothing: the
// alternative, guessing which seat was meant, is a distillation trained on the wrong expert.
void configure(State& S) {
    shut_all(S);
    const char* spec = std::getenv("FNX_TAP_SPEC");
    std::vector<Seat> seats;
    std::string err;
    if (!parse_spec(spec, NL, NEXP, seats, err)) {
        std::fprintf(stderr, "fnx: l8tap: refused: %s\n", err.c_str());
        return;
    }
    if (seats.empty()) return;   // off: nothing was named, which is every run that never heard of this tap
    const char* out = std::getenv("FNX_TAP_OUT");
    const std::string o = out ? out : "";
    if (!path_ok(o)) {
        std::fprintf(stderr, "fnx: l8tap: refused: FNX_TAP_OUT %s is not one clean path\n", o.empty() ? "(empty)" : o.c_str());
        return;
    }
    if (o.empty()) {
        std::fprintf(stderr, "fnx: l8tap: refused: FNX_TAP_SPEC names %zu seats and FNX_TAP_OUT says nowhere to put them\n",
                     seats.size());
        return;
    }
    S.cap = parse_max_samples(std::getenv("FNX_TAP_MAX_SAMPLES"));
    S.out = o;
    for (size_t k = 0; k < seats.size(); ++k) {
        SeatBook bk;
        bk.seat = seats[k];
        bk.left = S.cap;
        S.book.push_back(bk);
    }
    retire_layers(S);
    S.armed_.store(true, std::memory_order_relaxed);
    std::fprintf(stderr, "fnx: l8tap: on: seats=%s dim=%d cards=%d cap=%d per seat\n", spec, N, NCARD, S.cap);
}

// with the lock held: both staging rows landed, so frame and append one seat's rows to this card's file.  The card
// side calls this after its own stream sync and the tier side after the step's, from the same framing; `off` rows of
// staging are already in front for the next seat of one layer, which is what lets several seats share the one arena
// rather than paying for a second pinned buffer.  The framing lives here once, not once per path
// (src/delta_apply.hpp:18-21: arithmetic written down twice drifts).
int write_rows(State& S, Card& cd, SeatBook& bk, int layer, int tok0, int off, const std::vector<int>& pairs,
               const std::vector<int>& tokens, int n) {
    if (cd.rec.size() != (size_t) record_bytes(N)) cd.rec.resize((size_t) record_bytes(N));
    size_t ti = 0;
    int written = 0;
    for (int i = 0; i < n; ++i) {
        const int tok = pairs[(size_t) i] / TOPK;
        while (ti < tokens.size() && tokens[ti] != tok) ++ti;   // tokens names every pair's token, in ascending order
        if (ti >= tokens.size()) break;
        unsigned char* rec = cd.rec.data();
        encode_record(rec, layer, bk.seat.expert, tok0 + tok, bk.taken + written);
        uint16_t* halves = reinterpret_cast<uint16_t*>(rec + kRecordHeadBytes);
        std::memcpy(halves, cd.xh_h + ((size_t) ti + (size_t) off) * (size_t) N, (size_t) N * sizeof(uint16_t));
        const float* full = cd.part_h + ((size_t) i + (size_t) off) * (size_t) N;
        for (int k = 0; k < N; ++k) halves[N + k] = h_from_f32(full[k]);
        if (std::fwrite(rec, 1, (size_t) record_bytes(N), cd.f) != (size_t) record_bytes(N)) {
            off_locked(S, "the tap file would not take a record");
            break;
        }
        ++written;
    }
    std::fflush(cd.f);
    return written;
}

// with the lock held: this card's file, header and all. Opened on the first layer that can answer for it, so a run
// that taps nothing leaves no empty files behind.
bool open_locked(State& S, Card& cd, int card) {
    if (cd.f) return true;
    if (cd.tried) return false;
    cd.tried = true;
    // This window's own leaf (src/l8_tap_rules.hpp:file_of_window). Generation 0 is the name every reader already
    // knows; after a rotate the process writes a fresh leaf and the window it closed keeps the bytes it had.
    const std::string path = file_of_window(S.out, N, card, S.gen);
    cd.f = std::fopen(path.c_str(), "wb");
    if (!cd.f) {
        off_locked(S, "cannot open " + path + " for card " + std::to_string(card));
        return false;
    }
    unsigned char head[kHeaderBytes];
    std::vector<Seat> seats;
    for (size_t k = 0; k < S.book.size(); ++k) seats.push_back(S.book[k].seat);
    encode_header(head, N, NCARD, S.cap, seats);
    if (std::fwrite(head, 1, sizeof head, cd.f) != sizeof head || std::fflush(cd.f) != 0) {
        cd.f = nullptr;
        off_locked(S, "the header of " + path + " would not land");
        return false;
    }
    std::fprintf(stderr, "fnx: l8tap: card %d -> %s\n", card, path.c_str());
    return true;
}

// with the lock held: the page-locked staging this card copies into. One arena of a fixed size, plus a pair table
// that grows; both are taken back by the driver when the process ends, as src/tap.cpp:76-88 does for its ring.
bool arena_locked(State& S, Card& cd, size_t topi_bytes) {
    if (!cd.part_h) {
        void* p = nullptr;
        if (cudaMallocHost(&p, kArenaBytes) != cudaSuccess || p == nullptr) {
            off_locked(S, "no page-locked memory for the tapped rows");
            return false;
        }
        cd.part_h = reinterpret_cast<float*>(p);
        cd.xh_h = reinterpret_cast<uint16_t*>(reinterpret_cast<char*>(p) + kPartBytes);
    }
    if (cd.topi_bytes < topi_bytes) {
        void* p = nullptr;
        const size_t want = topi_bytes + topi_bytes / 4;   // grow past this chunk, so a wider one does not reallocate
        if (cd.topi_h) cudaFreeHost(cd.topi_h);
        cd.topi_h = nullptr;
        cd.topi_bytes = 0;
        if (cudaMallocHost(&p, want) != cudaSuccess || p == nullptr) {
            off_locked(S, "no page-locked memory for the pair table");
            return false;
        }
        cd.topi_h = reinterpret_cast<int*>(p);
        cd.topi_bytes = want;
    }
    return true;
}

}   // namespace

bool armed() {
    State& S = state();
    std::call_once(S.once, [&S] { configure(S); });
    return S.armed_.load(std::memory_order_relaxed);
}

void note(int card, int layer, int tok0, const int* topi, const void* xh, const float* part, const int* run, int P,
          cudaStream_t stream) {
    State& S = state();
    if (!armed()) return;   // one relaxed bool: every run that did not name a seat pays this and nothing else
    if (layer < 0 || layer >= NL || card < 0 || card >= NCARD || P <= 0) return;
    if (!S.live[(size_t) layer].load(std::memory_order_relaxed)) return;   // no seat of this layer can answer
    std::lock_guard<std::mutex> lk(S.mu);
    if (S.broken || topi == nullptr || xh == nullptr || part == nullptr) return;
    Card& cd = S.card[(size_t) card];
    // Does any seat of this layer stand on *this* side right now? The relaxed `live` flag above says the layer has a
    // seat with budget left, which is not the same question: the dynamic tier moves seats between the two sides
    // mid-run, so a layer whose every seat is on the tier at this moment has to be answered without copying a pair
    // table, opening a leaf, or saying the same sentence again. One pass over a handful of seats is what that costs,
    // and it is the reason a seat that comes back to the cards is recorded again instead of staying retired.
    bool here = false;
    for (size_t k = 0; k < S.book.size(); ++k)
        if (seat_records_on_card(S.book[k].left, run, S.book[k].seat.expert) && S.book[k].seat.layer == layer) {
            here = true;
            break;
        }
    if (!here) return;
    if (!open_locked(S, cd, card)) return;
    if (!arena_locked(S, cd, (size_t) P * sizeof(int))) return;

    // The pair table first, because which pairs this chunk handed the seat its row is a fact about the router, and the
    // router's answer is already sitting in topi (prefill.cu:2386). The same table k_pf_fill filled the jobs from -
    // pair p's row of part is p and its row of xh is p / TOPK (prefill.cu:284-287) - so no kernel and no job walk.
    if (cudaMemcpyAsync(cd.topi_h, topi, (size_t) P * sizeof(int), cudaMemcpyDeviceToHost, stream) != cudaSuccess)
        return off_locked(S, "the pair table would not come across");
    if (cudaStreamSynchronize(stream) != cudaSuccess) return off_locked(S, "the pair table did not land");

    for (size_t si = 0; si < S.book.size(); ++si) {
        SeatBook& bk = S.book[si];
        if (bk.seat.layer != layer || bk.left <= 0) continue;
        if (!seat_answers_on_card(run, bk.seat.expert)) {
            // Not this side, this pass. The sentence is said once; the seat is not written off, because the next pass
            // may well put it back here (l2: dyn) and the tier side records it meanwhile.
            if (!bk.said_off) {
                bk.said_off = true;
                std::fprintf(stderr,
                             "fnx: l8tap: layer %d expert %d runs off-card: its row of part holds the previous chunk,"
                             " so the tap records nothing for it\n",
                             bk.seat.layer, bk.seat.expert);
            }
            continue;
        }
        std::vector<int> pairs, tokens;
        pick_pair_rows(cd.topi_h, P, TOPK, bk.seat.expert, std::min(bk.left, kRowsPerNote), pairs, tokens);
        const int n = rows_to_take(bk.left, (int) pairs.size());
        if (n <= 0) continue;
        // h_post: one row per pair, this card's partial of the seat's down product (the ring adds the cards' partials
        // afterwards, exactly as kernels.cu:901-907 does; with NCARD == 1 this partial IS the answer).
        for (int i = 0; i < n; ++i) {
            const float* src = part + (size_t) pairs[(size_t) i] * (size_t) N;
            if (cudaMemcpyAsync(cd.part_h + (size_t) i * (size_t) N, src, (size_t) N * sizeof(float),
                                cudaMemcpyDeviceToHost, stream) != cudaSuccess)
                return off_locked(S, "an expert answer row would not come across");
        }
        // h_pre: once per token, because TOPK pairs of one token were handed the same row of xh.
        for (size_t t = 0; t < tokens.size(); ++t) {
            const uint16_t* src = reinterpret_cast<const uint16_t*>(xh) + (size_t) tokens[t] * (size_t) N;
            if (cudaMemcpyAsync(cd.xh_h + t * (size_t) N, src, (size_t) N * sizeof(uint16_t), cudaMemcpyDeviceToHost,
                                stream) != cudaSuccess)
                return off_locked(S, "an FFN input row would not come across");
        }
        if (cudaStreamSynchronize(stream) != cudaSuccess) return off_locked(S, "the tapped rows did not land");

        // Both copies landed. Until here nothing has been written, so a failed copy leaves the file on a clean prefix.
        const int written = write_rows(S, cd, bk, layer, tok0, 0, pairs, tokens, n);
        bk.taken += written;
        bk.left -= written;
        S.records += written;
        if (bk.left <= 0 && !bk.said_full) {
            bk.said_full = true;
            std::fprintf(stderr, "fnx: l8tap: layer %d expert %d holds %d rows: FNX_TAP_MAX_SAMPLES is spent for it\n",
                         layer, bk.seat.expert, bk.taken);
        }
    }
    retire_layers(S);
}

// ------------------------------------------------------------------ the tier's own step

void tier_open(int layer, int tok0, const int* run, const int* topi, int P, cudaStream_t lane) {
    State& S = state();
    S.tier.reset();
    if (!armed()) return;   // one relaxed bool: a run that named no seat pays this and nothing else
    if (layer < 0 || layer >= NL || P <= 0 || topi == nullptr || lane == nullptr) return;
    if (!S.live_tier[(size_t) layer].load(std::memory_order_relaxed)) return;   // no seat of this layer answers here
    std::lock_guard<std::mutex> lk(S.mu);
    if (S.broken) return;

    // Which seats of this layer the tier answers. The cards' table is read from this side as well, because that is
    // the one table with one meaning for both paths (l2_pf.cu:1838 builds it next to the tier's mirrored copy):
    // run[e] == 0 is the tier running e. A seat a card answers is simply not this side's business this pass, and the
    // sentence about it is said once - exactly as the card side says its side of the same fact. Neither one is a
    // retirement: the tier's step and the card's note ask the question again per pass, which is what lets a seat the
    // dynamic tier moved record on whichever side it landed.
    bool want = false;
    for (size_t k = 0; k < S.book.size(); ++k) {
        SeatBook& bk = S.book[k];
        if (bk.seat.layer != layer || bk.left <= 0) continue;
        if (seat_answers_on_card(run, bk.seat.expert)) {
            if (!bk.said_tier) {
                bk.said_tier = true;
                std::fprintf(stderr, "fnx: l8tap: layer %d expert %d answers on a card: the tier holds no row for it\n",
                             layer, bk.seat.expert);
            }
            continue;
        }
        want = true;
    }
    if (!want) { retire_layers(S); return; }

    // One copy of the pair table for the whole step, into card 0's staging: the tier's copy of it (s.topi[xs]) holds
    // the same numbers both cards would have read, and the rows below are chosen from it once.
    Card& cd = S.card[0];
    if (!arena_locked(S, cd, (size_t) P * sizeof(int))) return;
    // The step queued this copy on its own lane in front of every GEMM of the step, and what that lane waits for is
    // card 0's record_rows / record_pairs events (prefill.cu:2382 and :2388) - work the caller handed out before it
    // called step(). So the one host sync of the tier path cannot wait on a launch that has not happened yet.
    if (cudaMemcpyAsync(cd.topi_h, topi, (size_t) P * sizeof(int), cudaMemcpyDeviceToHost, lane) != cudaSuccess)
        return off_locked(S, "the tier's pair table would not come across");
    if (cudaStreamSynchronize(lane) != cudaSuccess) return off_locked(S, "the tier's pair table did not land");

    int off = 0;
    for (size_t k = 0; k < S.book.size(); ++k) {
        SeatBook& bk = S.book[k];
        if (bk.seat.layer != layer || !seat_records_on_tier(bk.left, run, bk.seat.expert)) continue;
        std::vector<int> pairs, tokens;
        pick_pair_rows(cd.topi_h, P, TOPK, bk.seat.expert, kRowsPerNote, pairs, tokens);
        // The same cap the card side obeys, minus the room an earlier seat of this layer has already taken: one arena
        // of kRowsPerNote rows answers for every seat of one step (src/l8_tap_rules.hpp:rows_to_take).
        const int n = rows_to_take(std::min(bk.left, kRowsPerNote - off), (int) pairs.size());
        if (n <= 0) continue;   // the seat did not fire in this chunk: a fact about the prompt, not a broken tap
        TierSeat ts;
        ts.book = (int) k;
        ts.stage_off = off;
        ts.tok0 = tok0;
        ts.n = n;
        ts.pairs.swap(pairs);
        ts.tokens.swap(tokens);
        S.tier.seats.push_back(std::move(ts));
        off += n;
    }
    if (S.tier.seats.empty()) { retire_layers(S); return; }
    S.tier.layer = layer;
    S.tier.on = true;
}

void tier_card(int card, const void* xin, const float* part, cudaStream_t stream) {
    State& S = state();
    if (!S.tier.on) return;   // the step's own bool: no lock and no copy for a run that is not tapping
    if (card < 0 || card >= NCARD || stream == nullptr) return;
    std::lock_guard<std::mutex> lk(S.mu);
    if (S.broken || xin == nullptr || part == nullptr) return;
    Card& cd = S.card[(size_t) card];
    if (!open_locked(S, cd, card)) return;
    if (!arena_locked(S, cd, 0)) return;   // rows only: this card never reads a pair table back
    for (size_t si = 0; si < S.tier.seats.size(); ++si) {
        const TierSeat& ts = S.tier.seats[si];
        // h_post: this card's partial of the seat's down product as the step's GEMM left it. Called between
        // moe_down_mma and fold_apply (l2_pf.cu:2740-2743), and queued on the same stream, so the stream itself puts
        // these copies in front of the fold and in front of the next turn of that loop overwriting the same rows.
        for (int i = 0; i < ts.n; ++i) {
            const float* src = part + (size_t) ts.pairs[(size_t) i] * (size_t) N;
            if (cudaMemcpyAsync(cd.part_h + ((size_t) i + (size_t) ts.stage_off) * (size_t) N, src,
                                (size_t) N * sizeof(float), cudaMemcpyDeviceToHost, stream) != cudaSuccess)
                return off_locked(S, "a tier answer row would not come across");
        }
        // h_pre: once per token, because every pair of one token was handed the same row of the chunk's input
        for (size_t t = 0; t < ts.tokens.size(); ++t) {
            const uint16_t* src = reinterpret_cast<const uint16_t*>(xin) + (size_t) ts.tokens[t] * (size_t) N;
            if (cudaMemcpyAsync(cd.xh_h + (t + (size_t) ts.stage_off) * (size_t) N, src,
                                (size_t) N * sizeof(uint16_t), cudaMemcpyDeviceToHost, stream) != cudaSuccess)
                return off_locked(S, "a tier FFN input row would not come across");
        }
    }
    S.tier.card_seen[card] = true;
}

void tier_close(cudaStream_t stream) {
    State& S = state();
    if (!S.tier.on) return;
    S.tier.on = false;
    std::lock_guard<std::mutex> lk(S.mu);
    if (S.broken) { S.tier.reset(); return; }
    // Everything still queued in front of this sync was launched by this step or waits an event the engine recorded
    // in an earlier pass (ev_cons, l2_pf.cu:2745) - work the caller handed out before this step began - so landing
    // the rows here cannot wait on a launch nobody made.
    if (stream == nullptr || cudaStreamSynchronize(stream) != cudaSuccess) {
        off_locked(S, "the tier's tapped rows did not land");
        S.tier.reset();
        return;
    }
    for (int c = 0; c < NCARD; ++c) {
        if (!S.tier.card_seen[c]) continue;   // this card's copies never went out: nothing to write, nothing stale
        Card& cd = S.card[(size_t) c];
        for (size_t si = 0; si < S.tier.seats.size(); ++si) {
            const TierSeat& ts = S.tier.seats[si];
            SeatBook& bk = S.book[(size_t) ts.book];
            // One note, two cards. The budget is process-wide, so each card takes only what the seat still has left
            // (l8_tap_rules.hpp:rows_to_write) -- the desk run's window 2 spent 64 rows on a seat with 32 left and
            // closed at `24:370:2080:-32` (logs/tmp/s8b3_online/run.json).
            const int n_take = rows_to_write(bk.left, ts.n);
            const int written = n_take > 0
                                    ? write_rows(S, cd, bk, S.tier.layer, ts.tok0, ts.stage_off, ts.pairs, ts.tokens,
                                                 n_take)
                                    : 0;
            bk.taken += written;
            bk.left -= written;
            S.records += written;
            S.tier_records += written;
            if (written > 0 && !bk.said_tier_rows) {
                bk.said_tier_rows = true;
                std::fprintf(stderr,
                             "fnx: l8tap: layer %d expert %d answers on the tier: its rows come off that step, ahead"
                             " of the delta fold (l2_pf.cu:2740-2743), one partial per card file\n",
                             bk.seat.layer, bk.seat.expert);
            }
            if (bk.left <= 0 && !bk.said_full) {
                bk.said_full = true;
                std::fprintf(stderr, "fnx: l8tap: layer %d expert %d holds %d rows: FNX_TAP_MAX_SAMPLES is spent for"
                                     " it\n", bk.seat.layer, bk.seat.expert, bk.taken);
            }
        }
    }
    S.tier.reset();
    retire_layers(S);
}

// ------------------------------------------------------------------ what it holds, and the next window

void stats(Stats& out) {
    out = Stats{};
    State& S = state();
    out.armed = armed();   // the environment has to have been read before there is anything to report
    std::lock_guard<std::mutex> lk(S.mu);
    out.broken = S.broken;
    out.gen = S.gen;
    out.cap = S.cap;
    out.records = S.records;
    out.tier_records = S.tier_records;
    out.seats = (int) S.book.size();
    for (size_t k = 0; k < S.book.size() && (int) k < kStatsSeats; ++k) {
        out.seat[k].layer = S.book[k].seat.layer;
        out.seat[k].expert = S.book[k].seat.expert;
        out.seat[k].taken = S.book[k].taken;
        out.seat[k].left = S.book[k].left;
    }
    out.out = S.out;
    // The leaves this generation writes, named the way the writer names them (src/l8_tap_rules.hpp:file_of_window),
    // and how many of them are really there. A window that recorded nothing has names and no files, and the runner
    // has to be able to tell that from a tap that stopped mid-run - which is the difference between a quiet prompt
    // and a broken instrument, and the whole reason this line exists next to `records=`.
    if (!S.out.empty())
        for (int c = 0; c < NCARD && c < kStatsFiles; ++c) {
            out.file[c] = file_of_window(S.out, N, c, S.gen);
            struct stat one;
            if (stat(out.file[c].c_str(), &one) == 0) ++out.files;
        }
}

long long rotate() {
    State& S = state();
    if (!armed()) return -1;   // a run that named no seat has no window to hand over
    std::lock_guard<std::mutex> lk(S.mu);
    const long long closed = S.records;
    for (int c = 0; c < NCARD; ++c) {
        Card& cd = S.card[(size_t) c];
        if (cd.f) {
            std::fflush(cd.f);
            std::fclose(cd.f);
            cd.f = nullptr;
        }
        cd.tried = false;   // the next window opens its own leaves; a path that refused once may take
    }
    for (size_t k = 0; k < S.book.size(); ++k) {
        SeatBook& bk = S.book[k];
        bk.left = S.cap;
        bk.taken = 0;
        bk.said_off = false;
        bk.said_tier = false;
        bk.said_tier_rows = false;
        bk.said_full = false;
    }
    S.tier.reset();
    S.records = 0;
    S.tier_records = 0;
    ++S.gen;
    retire_layers(S);
    std::fprintf(stderr, "fnx: l8tap: window %d closed with %lld row(s): window %d writes %s\n", S.gen - 1, closed,
                 S.gen, file_of_window(S.out, N, 0, S.gen).c_str());
    return closed;
}

}   // namespace l8tap
}   // namespace fnx
