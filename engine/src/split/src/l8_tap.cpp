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
//  process. A seat that never fires leaves a header and no record, which is the honest answer: on this card the seat
//  did not answer, either because the prompt never routed to it or because the tier ran it.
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
#include <vector>

namespace fnx {
namespace l8tap {
namespace {

// One seat the spec named, plus what it has taken and what has already been said about it.
struct SeatBook {
    Seat seat;
    int left = 0;           // rows this seat may still take, process-wide
    int taken = 0;          // the seq the next record of this seat gets
    bool said_off = false;  // it answers off-card: printed once, and it stops asking
    bool said_full = false; // its budget is spent: printed once
};

// A seat that cannot produce another row: its budget is gone, or the tier runs it and its row of part holds the
// previous chunk. Retiring it is what lets note() return on a relaxed bool instead of copying a pair table for a
// layer that will never answer.
bool retired(const SeatBook& bk) { return bk.left <= 0 || bk.said_off; }

struct Card {
    float* part_h = nullptr;    // page-locked: kRowsPerNote rows of N floats, this card's partial answers
    uint16_t* xh_h = nullptr;   // page-locked: kRowsPerNote rows of N halves, the rows the seat was handed
    int* topi_h = nullptr;      // page-locked: this chunk's pair table, grown when a wider chunk comes
    size_t topi_bytes = 0;
    std::vector<unsigned char> rec;   // one framed record, reused row after row
    FILE* f = nullptr;
    bool tried = false;         // the open was attempted: a path that refused is not retried per layer
};

struct State {
    std::once_flag once;
    std::atomic<bool> armed_{false};
    std::atomic<bool> live[NL];   // this layer holds a seat that can still answer on a card
    std::mutex mu;
    Card card[NCARD];             // one arena and one file per card: each card answers its own slice of the row
    bool broken = false;          // a copy or a file did not take: keep what landed, stop tapping
    std::vector<SeatBook> book;
    int cap = 2048;
    std::string out;
    long long records = 0;        // rows written, summed over seats and cards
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
        bool any = false;
        for (size_t k = 0; k < S.book.size(); ++k)
            if (S.book[k].seat.layer == l && !retired(S.book[k])) { any = true; break; }
        S.live[(size_t) l].store(any, std::memory_order_relaxed);
    }
}

void shut_all(State& S) {
    for (int l = 0; l < NL; ++l) S.live[(size_t) l].store(false, std::memory_order_relaxed);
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

// with the lock held: this card's file, header and all. Opened on the first layer that can answer for it, so a run
// that taps nothing leaves no empty files behind.
bool open_locked(State& S, Card& cd, int card) {
    if (cd.f) return true;
    if (cd.tried) return false;
    cd.tried = true;
    const std::string path = file_of(S.out, N, card);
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
            std::memcpy(halves, cd.xh_h + ti * (size_t) N, (size_t) N * sizeof(uint16_t));
            const float* full = cd.part_h + (size_t) i * (size_t) N;
            for (int k = 0; k < N; ++k) halves[N + k] = h_from_f32(full[k]);
            if (std::fwrite(rec, 1, (size_t) record_bytes(N), cd.f) != (size_t) record_bytes(N)) {
                off_locked(S, "the tap file would not take a record");
                break;
            }
            ++written;
        }
        std::fflush(cd.f);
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

}   // namespace l8tap
}   // namespace fnx
