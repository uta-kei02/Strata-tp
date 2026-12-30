// The expert tier on a spare card (rev.15-M2, docs/m2_design_rtx5070_l2.md). The split reads its routed experts from
// two places today: a slot in a card's VRAM (ExpertCache, model.hpp) and a page-locked copy in host RAM. A card left
// over - prod's RTX 5070, which is not a tensor-parallel member and shares no P2P path with the 2080 Tis - is the
// middle of the three: it holds experts the cards gave up and runs their FFN on its own, reached over PCIe from the
// host's pinned copies instead of the thin OCuLink the cards swap over.
//
// M2a is the ground only: ask for the card, budget its arena, fill it with the hottest experts host RAM holds, and
// prove the copy and the card's own code with a byte self-test and timed copies. Nothing reads the arena yet, so an
// unset FNX_L2_GPU leaves the engine on the path it has always had (and prints nothing).
#pragma once

#include <cstddef>
#include <utility>
#include <string>
#include <vector>

#include "env.hpp"

namespace fnx {

class Model;

namespace l2 {

// which visible device holds the arena (-1: off). Reads only the environment, so the model can ask before any CUDA
// context exists (model.cpp's card count check runs first); FNX_L2_GPU is a visible ordinal, not an nvidia-smi index
inline long long requested_device() { return env_int("FNX_L2_GPU", -1); }

// FNX_L2_PF as one number, read the same way by both files that spend it. 0 leaves the prompt path alone, 1 is the
// full booster (the arena's experts plus a stream of what host RAM still holds), and 2 - the narrow-link shape -
// means resident only: the tier computes the experts its arena holds and nothing else, so its streaming slots are
// never reserved and the whole envelope goes to the arena. A value that is not a number is refused by the reader
// that has always refused it, with the same one line.
inline long long pf_knob() { return env_int("FNX_L2_PF", 1); }

// whether the tier may stream host RAM's experts at all. FNX_L2_PF=2 says no on its own, whatever the older
// per-part knob says, because the two files must agree about the envelope: l2_offload.cu reserves the slots and
// l2_pf.cu spends them, and one of them quietly keeping a 320 MiB x2 slot the other never gave it is exactly the
// kind of disagreement that costs a desktop its reserve.
inline bool pf_stream_knob() { return pf_knob() != 2 && env_int("FNX_L2_PF_STREAM", 1) != 0; }

// FNX_L2_DIRECT_LOAD (off by default): an arena expert's weight goes straight from the file to the tier card, so it
// never becomes a page-locked host original. model.cpp reads this before it sizes the host plan; a value that is not
// a number means off, and the load takes the path it has always had.
inline long long direct_load_on() {
    try {
        return env_int("FNX_L2_DIRECT_LOAD", 0);
    } catch (const std::exception&) {
        return 0;
    }
}

// M3-1's two thresholds: the env names are frozen now so the launcher and the docs stop moving later, but M2b reads
// neither of them (an unread env_int cannot throw). promote = host RAM -> arena, demote = arena -> host RAM
inline long long promote_thresh() { return env_int("FNX_L2_PROMOTE_THRESH", 3); }
inline long long demote_thresh() { return env_int("FNX_L1_DEMOTE_THRESH", 0); }

// M3-2 (docs/m3_plan.md sec.9): the arena stops being a fixed set and becomes a dynamic first-tier cache. The steps
// are measured before they move anything, so 1 is step 0 (read-only probes plus the dry-run of one pass's picks), 2
// is step 1 - the re-lay itself at a pass boundary, 1-for-1 - and 3 and above are left for the decode-side triggers.
// 0 means none of it runs: at[], the cards' expert tables and both cards' tier maps keep what startup wrote, exactly
// as rev.15-M3-1b. A value that is not a number is off too - a measurement knob must never be the reason a working
// server stops.
inline long long dyn_mode() {
    try {
        return env_int("FNX_L2_DYN", 0);
    } catch (const std::exception&) {
        return 0;
    }
}

// how many experts one re-lay may move, and what step 0's dry-run sizes itself with. A re-lay moves pairs, so this is
// pairs per boundary: 64 pairs of this model is 141 MiB each way, which at the pinned speed step 0 measured is a
// hundredth of a second. 0 means as many as the arena holds now, which nobody wants while a server is answering.
inline long long dyn_swap_n() {
    try {
        return env_int("FNX_L2_DYN_N", 64);
    } catch (const std::exception&) {
        return 0;
    }
}

// the floor a re-lay will work for: fewer picks than this since the last look and the boundary is a five-token
// question, where every ranking is noise and moving weights would be pure thrash (docs/m3_plan.md sec.9.11). The
// default is the order of magnitude of one long prompt's picks, so a run of short asks never re-lays at all.
inline long long dyn_min_picks() {
    try {
        return env_int("FNX_L2_DYN_MIN_PICKS", 16384);
    } catch (const std::exception&) {
        return 0;
    }
}

// check the bytes: fold every victim's arena row before the copy and its newcomer's RAM row after, fold the other way
// round too, and stop the re-lay for the rest of the run if one byte disagrees. Two kernel launches a boundary, so it
// is a measuring knob and off by default.
inline long long dyn_verify() {
    try {
        return env_int("FNX_L2_DYN_VERIFY", 0);
    } catch (const std::exception&) {
        return 0;
    }
}

// Step 8z (FNX_L2_DYN_FILE, on by default): FNX_ZERO_BOOT's re-lay. A zero boot pages nothing into host RAM, so the
// re-lay's "does this row still have a page-locked copy" test leaves it not one newcomer - the 8010 grow run of
// 2026-12-30 traded 0 pairs against a 9.6% hit rate while the classic run beside it traded 64 in 22 ms. On, a row the
// MODEL'S OWN FILE can answer becomes a newcomer: its bytes come up out of the file's mapping card slice by card
// slice (the same read l2_offload.cu's idle_fill has always done), the victim is dropped clean because its bytes are
// in that same file, and not one host row, table entry or host mirror moves. It is only ever consulted under
// FNX_ZERO_BOOT - a classic run has its RAM copies and answers the question the way it always has - and off,
// FNX_L2_DYN=2 is exactly the re-lay it was before this knob existed. A value that is not a number is on, the same
// rule every other measuring knob here follows for a typo.
inline long long dyn_file_on() {
    try {
        return env_int("FNX_L2_DYN_FILE", 1);
    } catch (const std::exception&) {
        return 1;
    }
}

// how many of those file-sourced newcomers one boundary may take. FNX_L2_DYN_N caps the pairs and FNX_L2_DYN_MIN_PICKS
// says when a boundary is worth trading at all; this one caps the part of a re-lay whose bytes still have to come off
// the SSD, because a classic newcomer's row is already in page-locked RAM and costs no file read. 16 rows of the
// measured model is about 35 MiB, which at the cold read the bench measured (197 to 376 MiB/s) is a fifth to a tenth
// of a second of host-side reading - and it happens before the tier is parked, not inside the stop.
inline long long dyn_file_swap_n() {
    try {
        return env_int("FNX_L2_DYN_FILE_N", 16);
    } catch (const std::exception&) {
        return 16;
    }
}

// Step 8z B-4 (FNX_L2_DYN_WARMUP, on by default): the first looks at a COLD arena, where every ranking is still the
// loader's and not the run's. FNX_L2_DYN_MIN_PICKS (16,384) exists to stop a five-token question from re-laying the
// tier over noise -- and it does, so well that a cold arena never gets re-laid at all: the 8010 grow run of
// 2026-12-30 sat at a 9.6% cover through its first long prompt because the first look worth trading only came once
// the picks had already climbed past 16,384, by which point the prompt itself was over. A cold tier is the one case
// where an early trade is worth paying for, because the ranking that comes back is the workload's, not a guess.
//
// So the first FNX_L2_DYN_WARMUP_LOOKS looks (default 4) clear a quarter of the named floor instead, which at the
// default is 4,096 picks -- the order of magnitude of one short conversation, and still far above a single
// five-token ask. Once the window is walked the named floor is the floor again, and off (0) this function is the
// floor it always was, exactly. Only the zero-boot re-lay asks for it (src/l2_offload.cu), because a classic arena
// was filled from the same heat ranking at startup and has no cold start to warm out of. A value that is not a
// number is on, the rule every other measuring knob here follows for a typo.
inline long long dyn_warmup() {
    try {
        return env_int("FNX_L2_DYN_WARMUP", 1);
    } catch (const std::exception&) {
        return 1;
    }
}

// how many looks the warm window covers. 0 or less means the window is shut whatever the switch says.
inline long long dyn_warmup_looks() {
    try {
        return env_int("FNX_L2_DYN_WARMUP_LOOKS", 4);
    } catch (const std::exception&) {
        return 4;
    }
}

// The floor one look has to clear, with the window open or shut. Pure -- no environment, no state -- so the desk can
// drive the whole curve: a named floor of 0 means "no floor at all" and stays 0 in both modes, the first `looks`
// clear a quarter of it (never less than one pick), and from then on the answer is the named floor.
inline unsigned long long dyn_warmup_floor(unsigned long long named_floor, unsigned long long looks) {
    if (named_floor == 0) return 0;
    if (dyn_warmup() == 0) return named_floor;
    const long long n = dyn_warmup_looks();
    if (n <= 0 || looks >= (unsigned long long) n) return named_floor;
    const unsigned long long low = named_floor / 4ull;
    return low ? low : 1ull;
}

// Step 8z B-4 (FNX_L2_INIT_HOT, on by default): the order the idle refill walks the profile in while it lays the
// arena out under a zero boot. On, it walks the residency ranking hottest first (l1_plan()'s own order, which is the
// order expert-routes.bin was read in), so the first seats the arena takes are the rows the run is most likely to
// route. Off, it walks them in plain seat order -- l*NEXP+e, the order a fill that trusts no ranking would take --
// and keeps the first-tier exclusion, because that one is a fact about who answers the row (a row the cards' VRAM
// seats already answer buys the arena nothing) and not a ranking: 4506786ee is the record of what happens without it.
// The seats themselves are still taken from the arena's own offset 0 upwards in both modes, which is where the banks
// a demote is slowest to hand back live. A value that is not a number is on.
inline long long l2_init_hot() {
    try {
        return env_int("FNX_L2_INIT_HOT", 1);
    } catch (const std::exception&) {
        return 1;
    }
}

// M3-3 (docs/m3_plan.md sec.9.12), behind FNX_L2_2Q: the arena stops being re-laid only at pass boundaries and
// trades between decode rounds instead. A round's picks feed a two-queue ranking (l2_q2_core.hpp), the trades it
// chooses are staged on a spare stream while the next round runs, and only at a window boundary - where both cards,
// the tier's worker and the host workers all stand still - do the arena's rows and the six tables change. Off by
// default, and off means none of it exists: no reservation, no extra stream, no extra branch on the decode path.
// A value that is not a number is off too, the same rule every other measuring knob here follows.
namespace q2 {

// on / off
inline long long on() {
    try {
        return env_int("FNX_L2_2Q", 0);
    } catch (const std::exception&) {
        return 0;
    }
}

// pairs one round may stage. It is also the number of stage frames, so it is clamped to what arm() can reserve and
// to what a boundary can commit without making the next round wait.
inline long long k() {
    long long v = 8;
    try {
        v = env_int("FNX_L2_2Q_K", 8);
    } catch (const std::exception&) {
        v = 8;
    }
    return v < 1 ? 1 : (v > 16 ? 16 : v);
}

// how much hotter a newcomer must be than the coldest seat of its own shape before the trade is worth two DMAs
inline double hys() {
    try {
        const double v = env_num("FNX_L2_2Q_HYS", 2.0);
        return v > 0.0 ? v : 2.0;
    } catch (const std::exception&) {
        return 2.0;
    }
}

// ... and how hot it must be in absolute terms, so a round that named everything once buys nothing.
inline double min_heat() {
    try {
        const double v = env_num("FNX_L2_2Q_MIN_HEAT", 4.0);
        return v > 0.0 ? v : 4.0;
    } catch (const std::exception&) {
        return 4.0;
    }
}

// fold the bytes on both ends of every move and stop the policy for the rest of the run if one byte disagrees.
// Two kernel launches a boundary per pair, so it is a checking knob and off by default.
inline long long verify() {
    try {
        return env_int("FNX_L2_2Q_VERIFY", 0);
    } catch (const std::exception&) {
        return 0;
    }
}

// Take the tier's spare stream, the stage frames and the page-locked scratch this policy needs, and start feeding it
// the picks of every window. Called once, after l2::setup / l2::pf::setup / l2::dec::open, from the same place the
// M2b header is written. Every failure leaves the policy off and prints one line: the run keeps the placement it
// has, exactly as if the knob were unset.
void arm(Model& m);

// true once arm() succeeded. With it false, note_tier / note_miss / boundary return at the first branch, which is
// the only thing the knob costs a run that did not ask for it.
bool live();

// one window's picks, from each side of the placement. Both are the box arrays the workers already read: the tier's
// own arena hits (l2_dec.cu) and the picks that fell to host RAM (engine.cu). Card 0 only - the two halves route
// alike, so one side's ranking is the other's.
void note_tier(int layer, const int* ids, int n);
void note_miss(int layer, const int* ids, int n);

// a window boundary: commit what has landed, stage what the last window earned. Call it only where the previous
// window's streams have been synchronized and nothing is in flight; anything else and it defers to the next one.
void boundary(Model& m);

// The heat of one index row (layer * NEXP + expert), read without taking this policy's lock. Somebody outside
// the policy has to rank candidates and must never wait on a boundary for the answer: the seats a bank hand-back
// left empty are filled by the lease's own thread, which cannot take the policy lock without inverting the
// lease -> bank table order. The answer may be a round old, which is what an ordering hint is allowed to be, and
// it decays nothing. A negative answer means this run has no heat for that row at all - not armed, switched off,
// or out of range - so the caller sorts it last. What the bytes may hold is decided by the bank ledger, never here.
double heat_hint(size_t i);

// a prefill is about to read the arena on its own terms: drop everything that has not committed (nothing was
// written, so the placement is untouched) and keep the policy quiet until the pass is over.
void prefill_begin();
void prefill_end();

// FNX_L2_BANK_MIB: a bank hand-back is about to move arena bytes. Take the policy's lock once, briefly, so nothing
// is still mid-commit when the first byte moves - and give it straight back: holding it across a hand-back that
// copies gigabytes would hold a decode round hostage with it, which is the one thing this feature may not do.
void drain_for_banks();

}  // namespace q2

// FNX_L2_BANK_MIB lends the tier's VRAM to another program while the LLM keeps answering. Two live re-lay policies
// move arena rows on their own schedule - FNX_L2_DYN=2's relay_picks() and FNX_L2_2Q's boundary() - and a lease
// unmaps the very bytes they would read or write. So a lease stops both: every later call finds the flag and
// returns at its own gate (no lock, no wait, no token lost), and the two lock hand-offs below drain a trade that was
// already in flight. The flag counts, because a demote inside a promote is legal and the last one out turns it off.
// Lock order is always lease -> bank table (l2_banks' own mutex), never the other way round: nothing that holds the
// bank table ever takes a lease, so no path can cross.
void banks_lease_begin();
void banks_lease_end();

// true while a lease is held - while the bank table itself is moving. The decode path never calls it; the two
// traders and the prompt path do. Rows still answering from L3 (rows_out() non-zero) are NOT part of this answer:
// that is the normal state of a tier that lent part of its card and kept serving from the rest, and a trader that
// stopped for it would freeze for every hour a borrower held a bank. Each trader asks the ledger about the seats it
// actually lands on (l2_banks' span_live) instead, which is the part that could really be unmapped.
bool banks_lease_held();

// the lease as a scope guard, so every return path - including a refusal partway through a hand-back - hands the
// traders back their arena.
struct BanksLease {
    BanksLease() { banks_lease_begin(); }
    ~BanksLease() { banks_lease_end(); }
    BanksLease(const BanksLease&) = delete;
    BanksLease& operator=(const BanksLease&) = delete;
};

// Lane 1 of the three the tier runs at once: the L2 hit maths themselves - l2_dec's decode round, l2_pf's prompt
// tier work - share the card with a borrower's render or distillation kernels. FNX_L2_HIT_PRIORITY names the queue
// they ask for: "high" (unset, the greatest priority the driver will give), "default" (the plain non-blocking queue,
// exactly the one every one of these lanes had before this existed), or "low". Priority is a hint and never a
// contract: a driver with no range, a range with no width, a request it refuses and a name this parser cannot read
// all land on the plain queue, and none of those is a failure. out takes the address of the caller's cudaStream_t;
// cuda_runtime.h stays out of this header because plain C++ translation units read it too, so the address travels
// as void**. 1 = a queue at the greatest end, 2 = a queue at the least end, 0 = the plain queue, -1 = no stream.
// who names the lane in the one start-up line it prints ("l2dec", "l2pf"), ASCII only.
int hit_stream_open(void** out, const char* who);

// FNX_L2_DIRECT_LOAD's first half: what the tier will hold, decided before the loader pins a byte of host RAM.
// model.cpp calls preplan() the moment the L1 residency plan is final and before it sizes the page-locked expert
// blocks, so the experts this plan places on the tier never enter host RAM at all - which is the whole point on a
// 12 GiB tier card beside a big L1, where a load that first pinned every expert the tier was going to end up holding
// is what the host ran out of memory on. arena / at / dir are the same shape and the same meaning setup() would have
// produced, so everything downstream (l2_dec, l2_pf, FNX_L2_DYN, FNX_L2_2Q, audit_tables) reads one table.
struct PrePlan {
    bool asked = false;    // FNX_L2_DIRECT_LOAD was on and the tier was named (false: nothing of this applies)
    bool ok = false;       // the plan holds: arena is allocated and at / dir name every resident expert
    int dev = -1;          // the tier's visible ordinal
    std::string name;      // its name, so the line says which card the ordinal was
    std::string why;       // why the plan is not on, when it is not
    double gib = 0, cap_gib = 0, free_gib = 0, total_gib = 0, reserve_gib = 0;
    size_t stage_bytes = 0;   // what the prompt path's streamed slots kept (0 with FNX_L2_PF=2)
    size_t arena_bytes = 0;   // the allocation itself
    size_t used = 0;          // expert bytes placed on the tier, all cards' slices together
    int experts = 0;          // experts that fit
    int skipped = 0;          // candidates that did not fit, and so stay in host RAM as before
    int direct_experts = 0;   // experts that never got a host original (the same as experts today)
    size_t direct_bytes = 0;  // and how many bytes of page-locked RAM that is
    char* arena = nullptr;    // the tier's memory, allocated here and kept
    std::vector<long long> at;   // [NL * NEXP]: the expert's byte offset in arena, -1 when it stayed in host RAM
    std::vector<unsigned char> dir;   // [NL * NEXP]: 1 = this expert was written straight to the tier
    std::vector<size_t> need_l;       // [NL]: one expert of this layer, every card's slice of it together
    std::vector<size_t> pre;          // [NL * NCARD]: where card t's slice of a layer's expert row starts
    std::vector<int> card_dev;        // [NCARD]: each tensor-parallel card's visible ordinal, so the loader can tell
                                      // a plan made for these cards from one made before the cards moved
    std::vector<double> sec;          // [NCARD]: what the loader spent writing this card's slices to the tier
    std::vector<size_t> copied;       // [NCARD]: and how many bytes, so setup() can print one honest GB/s line
};

struct Ctx {
    int dev = -1;                      // the visible ordinal the arena lives on (-1: off)
    int major = 0, minor = 0;          // its compute capability: the cards' own check only looks at dev < NCARD
    bool ok = false;                   // the arena is allocated, filled and (when asked) verified
    bool selftest_ok = false;          // the host and the card agreed on the same byte fold
    std::string name;                  // the card's name, so the log shows which card the ordinal was
    std::string why;                   // why the tier is off, when it is
    double gib = 0, reserve_gib = 0, cap_gib = 0, free_gib = 0, total_gib = 0;
    double seconds = 0;                // the fill, copies included
    double h2d_pinned_gbs = 0;         // what the fill really moved (its source is the pinned host copies)
    double h2d_pageable_gbs = 0;       // the same size through an ordinary buffer, for comparison
    double d2h_gbs = 0;                // arena -> pinned host
    size_t bytes = 0;                  // arena bytes
    // M2b-1's streamed slots (l2_pf.cu): the bytes of one of its two slots. Sized here, because the arena and the
    // slots share one envelope and the envelope is the number that keeps FNX_L2_RESERVE_GIB for the desktop; asking
    // for the slots before the arena is what protects it. 0: nothing streams, and the arena keeps its full cap.
    size_t stage_bytes = 0;
    size_t moved = 0;                  // bytes actually placed
    int experts = 0;                   // host-tier experts now resident in the arena
    int skipped = 0;                   // host-tier experts that did not fit
    char* arena = nullptr;             // the card's memory
    // [NL * NEXP]: the expert's byte offset in arena, -1 when it stayed in host RAM. The weights are read-only, so a
    // copy is enough for M2a; M2b reads this to decide which experts the card computes instead of the host
    std::vector<long long> at;

    // --- M3-1 (FNX_L2_DROP_HOST, off by default): the arena's experts no longer need their page-locked RAM copy.
    //     drop_host() gives those bytes back and rewrites the cards' host mirrors and expert tables around what is
    //     left, so the tier is the only place an arena expert's weight exists. `dropped` is the flag every other path
    //     checks before it reads a host pointer that used to be there; false means nothing here was touched.
    bool dropped = false;            // at least one host expert block was handed back
    size_t freed = 0;                // page-locked bytes given back in total
    int dropped_experts = 0;         // [NL * NEXP] entries whose RAM copy is gone (the same on every card)
    double drop_seconds = 0;         // the compaction itself, so a slow knob is visible in the startup log
    std::vector<unsigned char> dropped_entry;   // [NL * NEXP]: 1 = this entry has no host copy any more

    // --- FNX_L2_DIRECT_LOAD (off by default): the arena was filled by the loader instead of by setup(), so these
    //     experts never had a page-locked original to hand back. `direct` is what tells setup()'s adopt path apart
    //     from a normal fill; `stream_off` records that FNX_L2_PF=2 left the streamed slots unreserved, which the
    //     startup line and the prompt path both read as "the tier answers for its arena and nothing else".
    bool direct = false;             // at[] came from preplan(); the arena's experts have no host original
    bool stream_off = false;         // FNX_L2_PF=2: resident only, stage_bytes is 0
    int direct_experts = 0;          // experts the loader wrote straight to the tier
    size_t direct_bytes = 0;         // the page-locked RAM that never existed because of it

    // --- the M3 hooks (docs/m2_design_rtx5070_l2.md sec.6): nothing writes them yet, so M2b/M2c stay as they are.
    //     They exist so M3's two-step gravity swap, and the demotion of a card's low-score slots onto this tier, do
    //     not have to reshape what M2b/M2c put in place.
    std::vector<unsigned int> hits;   // [NL * NEXP]: per-slot hit count (decode will count it / 0 until then)
    size_t demote_room = 0;           // arena bytes still free = how much a card may demote onto the tier (0: none)

    // --- M3-2's step 0 (FNX_L2_DYN, off by default): can this context reach the two kinds of page-locked block a
    //     re-lay would have to read and write, and what would one pass's picks have covered after a re-lay. Sizes,
    //     measurements and a dry-run only: none of it moves a weight, an entry of at[], a card table or a map.
    std::vector<size_t> expert_bytes;   // [NL]: one expert of this layer, every card's slice of it together
    std::vector<char*> new_host;        // [NCARD * NL]: drop_host's block for this card's layer (null: its old block stayed)
    std::vector<size_t> new_host_bytes;  // [NCARD * NL]: the bytes of that block, so a row inside it can be measured

    // What a drop handed BACK, as the byte ranges it released. The table guard needs these and nothing else gives
    // them: the device alias of a block that was cudaFreeHost'ed stays in a card's expert tables, and it sits inside
    // the one span drawn around the addresses those same tables still name, so "alive" cannot be decided without
    // being told which ranges are provably gone. Recorded per card and per layer, only for a block this function
    // really freed, and never cleared - a freed address is never alive again.
    struct GivenBack {
        const char* base = nullptr;
        size_t bytes = 0;
    };
    std::vector<GivenBack> freed_spans;

    // one answer to one question: is a page-locked block that another context laid down usable from the tier?
    struct Probe {
        bool ran = false;             // the knob asked and the tier is up (otherwise the probe never ran at all)
        bool found = false;           // a live block of this kind exists to sample
        bool map_ok = false;          // cudaHostGetDevicePointer named it inside the tier's own context
        bool h2d_ok = false, d2h_ok = false;
        double h2d_gbs = 0, d2h_gbs = 0;   // what the tier reads out of it, and what it writes into it
        int card = -1;                // whose block it sampled, since that card's context owns the allocation
        size_t bytes = 0;             // the size it measured with
        bool raw_ok = false;          // the raw host address worked too, so a re-lay would not need the mapped name
        std::string why;              // what stopped it, when something did
    };
    Probe probe_mapped, probe_portable;   // model.cpp's Mapped block / drop_host's Mapped | Portable one
    // at[] as a tier number in one call (0: still in host RAM, 1: resident in the arena). M3's victim choice goes
    // through this, so adding a tier later does not touch the callers
    int tier_of(size_t i) const { return i < at.size() && at[i] >= 0 ? 1 : 0; }
};

const Ctx& ctx();

// the same table, writable. at[] is what says where an expert's bytes are, and outside setup() / preplan() only
// one thing else may move a row: FNX_L2_BANK_MIB's demote and promote (l2_banks.cu), which take a bank's rows out
// of the arena and bring them back between two windows. Everything else reads.
Ctx& ctx_mutable();

// takes the requested card, fills it, checks it and prints one line (off: none). Never throws: every refusal leaves
// the tier off and the run on the old path, because losing the spare card must not stop a server that works without it
void setup(Model& m);

// FNX_L2_DIRECT_LOAD's planning half (see PrePlan). Called by model.cpp after the L1 residency plan is final and
// before any page-locked expert block is sized, so the host RAM check can subtract what will not be needed. Off
// unless FNX_L2_DIRECT_LOAD is on, FNX_L2_GPU names a spare card, decode is on the tier and the prompt path wants
// it (FNX_L2_PF 1 or 2). Never throws and never stops a load: a plan that cannot be made leaves asked set, ok
// clear and a `why`, and the loader goes on to pin everything it pinned before.
void preplan(Model& m, const std::vector<std::vector<char>>& resident, const std::vector<double>& score,
             const std::vector<std::pair<size_t, size_t>>& layer_exp_sizes);

// what preplan() settled, so the loader can pick the same experts up again without planning twice
const PrePlan& preplan_ctx();

// the same plan while the loader is still filling it in: it records per-card timing, and it may discover half way
// through a model that this layer's sizes are not what the plan assumed. Nothing else may write the plan.
PrePlan& preplan_mutable();

// the loader's escape hatch: from `first_layer` on, no expert is written straight to the tier any more, and the plan
// stops claiming bytes it will not place. Called when a layer's strides disagree with the geometry the plan was
// built from, so the rest of the model loads the way it always did.
void preplan_trim_from(int first_layer, const char* why);

// M3-1: hand the page-locked RAM copies of the arena's experts back, once the tier is up and both the prompt and the
// decode path agree they will never be read. Off unless FNX_L2_DROP_HOST says otherwise, and every gate below is a
// no: a run that does not ask for it (or that fails one gate) keeps every byte exactly where M2b-2 left it. Call it
// after l2::setup / l2::pf::setup / l2::dec::open and before anything computes.
void drop_host(Model& m);

// M3-2 step 0 (docs/m3_plan.md sec.9.5 / 9.8 / 9.9), behind FNX_L2_DYN: ask the tier's own context to name, read and
// write one live page-locked block of the kind named. 0 is the block model.cpp mapped for the cards' host copies
// (cudaHostAllocMapped, no Portable flag - sec.9.5's open question), 1 is the smaller block drop_host built from the
// survivors (Mapped | Portable). A probe only ever reads a live block, and its write lands in a fresh buffer of the
// same flags laid down by the same card's context, so no weight can be corrupted and no table is touched. What M3-2
// needs to know before it moves a byte is exactly these two numbers; with the knob off nothing runs and nothing prints.
void probe_pinned(Model& m, int kind);

// M3-2 step 0's other half: the picks of the passes so far, as card 0's [decode | prompt][NL][NEXP]
// counters (empty when FNX_ROUTE_COUNT is off, which the first line then says once). The dry-run only compares this
// pass's hottest experts outside the arena with its coldest residents and prints what a 1-for-1 re-lay would have
// covered. No weight, no at[], no expert table and no tier map moves, so the answers of the run do not change.
void note_route_counts(Model& m, const unsigned* counts, size_t n);

// M3-2 step 1 (docs/m3_plan.md sec.9.10 / 9.11), behind FNX_L2_DYN=2 and called at the same pass boundary as the
// dry-run above: make that re-lay real. The hottest experts host RAM still holds take the arena rows of the coldest
// residents, and every victim takes the newcomer's page-locked row in its place, so host RAM neither grows nor
// shrinks and what M3-1 gave back stays given back (sec.9.8). Not one byte moves while anything is in flight: both
// tier maps park the victims first, both cards and the tier are synchronized, and the tier's decode worker is idle.
// A newcomer that also holds a first-tier VRAM slot keeps that slot's pointer, and so does a victim that does -
// sec.9.9's rule, the one place a re-lay could otherwise point a card at a weight it no longer owns. With the knob
// below 2 nothing here runs, so at[], the six card tables and both maps are exactly what startup wrote.
void relay_picks(Model& m, const unsigned* counts, size_t n);

// FNX_ZERO_BOOT's idle refill for this tier (FNX_ZERO_BOOT_HYDRATE, on when the zero boot is). The zero boot leaves
// the arena holding addresses and no expert bytes, so the rows arrive afterwards: from the model's own GGUF, in the
// order the residency profile rates them, and -- because FNX_L2_BANK_MIB hands the tier back to the picture worker
// bank by bank from the coldest end -- laid down from bank 0 upwards so the hot experts sit in the banks a demote is
// slowest to take (src/l2_fill_order.hpp). Called from the one thread that runs the request loop, at the moment it
// has nothing queued; it takes the banks' lease and the decode worker's quiet gate, and seats at most `max_rows`
// experts before giving the run back. Returns how many it placed, and prints one line when it armed, one every so
// often as it goes, one when the tier has nothing left for it to do. Off, or with the tier down, or while anything
// is in flight: it returns 0 and touches nothing.
int idle_fill(Model& m, int max_rows);

}  // namespace l2
}  // namespace fnx
