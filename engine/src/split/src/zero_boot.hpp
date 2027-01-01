// FNX_ZERO_BOOT: a card comes up with every routed expert's seat there and none of its bytes, and the bytes come when
// the expert first fires.
//
// Off is the default, and off means off: any value but exactly "1" leaves every phase of the load on the path it has
// always taken - the same tensors uploaded, the same page-locked block sized, the same expert in each pool slot, and
// the same address in every row of the published tables. These rules live in one header because three sites have to
// agree about them and nothing else: the loader's seat initialization (model.cpp's expert_cache), the arena's first
// fill and its refills (engine.cu), and a slot's publish when it is lent (kernels.cu's k_arena_slots).
//
// An empty seat is a seat with no expert in it, and the number that says so is the one the plan already answers with:
// a slot's owner of -1. The plan's own victim scan (moe.cuh) scores any owner below zero at -1, colder than the lowest
// freq an expert can carry, so the plan reaches for the empty seats first and needs no rule of its own to do it. The
// seat's memory is zeroed at load, so a row read out of an empty seat is a row of zeros, which adds nothing to the
// sum the layer is building. Nothing is subtracted either: an expert that has not come back yet is answered zero by
// every path that looks at it, and saying so out loud (rather than quietly) is the other half of that rule.
//
// The published tables never hold a null. The decode GEMM reads ep_gu / ep_dn with no null test at all (moe_w.cuh:9),
// so "the body is not here yet" has to be a real address - the seat's own zeroed row - and not the absence of one.
// The host-side tables keep null as their answer for "no body yet", which is what every host-side reader already
// means by it: l2_banks.cu:427, l2_pf.cu:891 and the tier's own miss list at l2_banks.cu:1461-1462 all read a null
// pair as "this expert is not answerable out of RAM". One table says where the bytes are, the other says whether they
// exist at all, and neither of them has to be looked at twice to know which is which.
//
// CPU only: no CUDA, no file, nothing that cannot run in a desk test without a card in sight.

#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <algorithm>
#include <vector>

#include "../../tpopt/tp_opt.hpp"   // fnx::mem::boot_l3_cap_mib: FNX_L3_CAP_MIB=auto asks the host RAM planner
#include <functional>
#include <thread>

#include "env.hpp"
#ifndef SPLIT_ZERO_BOOT_HPP
#define SPLIT_ZERO_BOOT_HPP

namespace fnx {

namespace zero_boot_detail {
// the switch's own answer, as a function a desk can hand any string: only exactly "1" means on, and that is the same
// rule every other FNX_* switch in this engine keeps (unset, "0", "1x", "" and "true" all mean off)
inline bool env_says(const char* v) { return v != nullptr && v[0] == '1' && v[1] == '\0'; }
}  // namespace zero_boot_detail

// Read once for the life of the process. The loader asks this once per expert per layer on two threads at once, and a
// getenv() in that loop would move the very seconds the start-up ruler (load_trace.hpp) is there to measure.
inline bool zero_boot() {
    static const bool on = zero_boot_detail::env_says(std::getenv("FNX_ZERO_BOOT"));
    return on;
}

namespace seat {

// a slot with nobody in it, in the slot table's own numbering
inline constexpr int EMPTY = -1;

// what one slot's owner says at load: the expert it holds, or an empty seat when the body is coming later
inline int owner_of(bool zb, int expert_id) { return zb ? EMPTY : expert_id; }

// is there an expert in this seat? every site that indexes an expert table by a slot's owner has to ask this first:
// an empty seat is not expert number -1, and reading a table at -1 is a heap fault, not a wrong number
inline bool has_owner(int owner) { return owner >= 0; }

// Which pool slot an expert's answer comes out of while its bytes are still in the file. An expert the residency plan
// gave a seat to answers out of that seat - the row its bytes land in when they arrive - and one with no seat of its
// own shares the pool's rows round robin, because it is absent either way and needs no row of its own to be answered
// safely. Both passes that publish these addresses (model.cpp's table pass and the arena's own fill) call this, so
// neither of them can hand the GEMM a different row for the same expert. pool_first_slot is the pool's own first
// global slot number, n_rows the number of slots in the pool, and expert the expert's number within its layer.
inline int row_of(int seat, int pool_first_slot, int n_rows, int expert) {
    if (seat >= 0) return seat;
    return pool_first_slot + (int) ((unsigned int) expert % (unsigned int) (n_rows > 0 ? n_rows : 1));
}

// the plan's victim scan (moe.cuh, the coldest seat in the pool). An empty seat is colder than any expert's score,
// which is exactly why a zero boot needs no eviction rule of its own: the seats it left empty are the first ones the
// existing plan fills. A desk test walks this over a pool of mixed seats and watches the order it comes out in.
inline int victim_score(int owner, int owner_freq) { return owner < 0 ? -1 : owner_freq; }

// Where an expert's two matrices get published. gate|up and down are always written as one pair by whoever owns them
// (model.cpp:1220-1221, model.cpp:1262-1263, l2_banks.cu:1576-1580), so a pair is either two addresses or two nulls.
// never_null says whether a null pair may go into a published table: off (the load as it has always been) writes
// whatever it was handed, null included; on leaves the entry where it already answered and writes only a real pair.
// Returns whether the entry was written, so a caller that wants to leave the seat empty can count what it left out.
inline bool publish_pair(bool never_null, const char* gu, const char* dn, const char*& out_gu, const char*& out_dn) {
    if (never_null && (gu == nullptr || dn == nullptr)) return false;
    out_gu = gu;
    out_dn = dn;
    return true;
}

// The idle refill (Engine::zero_hydrate): the seats the start-up left empty get filled when the engine has nothing
// else to do, in the order the residency profile says is hottest, so a run converges on its normal steady state
// instead of paying a cold miss for every expert it has not reached yet. Two rules say when a tick may run at all:
// it is at a quiet boundary (nothing queued, nothing decoding), and it seats a capped handful rather than the whole
// tier. Off answers false, which is how a run without FNX_ZERO_BOOT keeps exactly the loop it always had.
inline bool may_hydrate(bool quiet, int max_rows) { return quiet && max_rows > 0; }

// Does a prompt pass read this layer's routed experts at all? It does not for the last one: the pass folds that
// layer's attention write into the source it hands the draft layer and leaves the FFN half to the window that follows
// it, so no kernel of the pass ever dereferences a pointer in the last layer's table rows (prefill.cu's `l == NL - 1`
// continues). Two sites far apart have to agree about that. The overflow buffer's size asked for the layers below the
// last one, so it reserved nothing for it; the table's promise did not ask, and counted seats for every expert of
// every layer. i_zb1 paid for the disagreement 82 s into a 99-token prompt: "layer 47 expert 284 has no readable
// copy at a zero boot", for a row of a layer that pass was never going to read.
inline bool rows_read(int l, int nl) { return l + 1 < nl; }

// The page-locked overflow buffer's size, in bytes: the widest tail of the rows past a stage's seats, over the layers
// a prompt pass actually reads. `stage_bytes` is that stage, `row[l]` is one (card, layer)'s row (its gu stride plus
// its down stride), `nexp` the experts in a layer. Said in one place because the table's promise counts the same
// seats row by row: a layer the promise needs a seat for is a layer this reserved the seat for, and a layer that reads
// no experts needs no seat and no promise. Seats are whole rows, so a stage that fits `seats` of them fits no more.
inline size_t overflow_reserve(size_t stage_bytes, const std::vector<size_t>& row, long long nexp) {
    size_t want = 0;
    if (!stage_bytes || nexp <= 0) return 0;
    const int nl = (int) row.size();
    for (int l = 0; l < nl; ++l) {
        if (!rows_read(l, nl) || !row[(size_t) l]) continue;
        const size_t seats = stage_bytes / row[(size_t) l];
        if (seats >= (size_t) nexp) continue;   // the stage answers this layer whole
        const size_t tail = ((size_t) nexp - seats) * row[(size_t) l];
        if (tail > want) want = tail;
    }
    return want;
}

// FNX_ZB_SEAT_SLACK_ROWS (Step 8z generalized M2-fix): the rows of mapping to leave PAST the last seat a promise
// counts. Both of the prompt path's rooms are sized to the promise exactly -- `cap = stage_bytes / (gs + ds)` rows of
// the stage (prefill.cu:1738) and `nexp - cap` rows of the page-locked overflow, the reserve above -- and on the
// 2026-12-31 8010 boot that left no room at all to be wrong in: stage_bytes was sized for exactly the widest
// layer's non-resident rows, so cap + tail = 512 = NEXP and the last overflow seat ended flush against the end of
// the cudaHostAlloc. The warm pass filled every one of those seats (the plan named no refusal, which is how the two
// figures above are known to be tight) and the process died with a write fault inside libc memmove at a destination
// that was already outside the mapping -- journal "segfault at 789a659b8600 ... error 6" twice, once per card, and
// grow_8010.log:22323 exit=1. A row of room turns "sized to the promise" into "sized to the promise, with a row to
// spare" without moving one seat: the promise still counts cap rows and (nexp - cap) rows, only the mapping is wider
// than it, and 0 answers the exact byte count every build until now allocated.
//
// Rows, not MiB, because rows are the unit both promises count in; a slack of one row is one row of the WIDEST layer
// the pass may read, which is also the widest seat any layer can ask for.
inline int clamp_seat_slack(long long v) { return v <= 0 ? 0 : (v > 64 ? 64 : (int) v); }

// What that many rows costs in bytes. `row[l]` is one (card, layer)'s row -- the gu stride plus the down stride, the
// same figure overflow_reserve() reads -- and a layer a prompt pass never reads carries 0, as it does there. An
// unnamed layer list, or a slack of 0, asks for nothing.
inline size_t seat_slack_bytes(const std::vector<size_t>& row, int slack_rows) {
    if (slack_rows <= 0) return 0;
    size_t widest = 0;
    for (const size_t v : row)
        if (v > widest) widest = v;
    return widest ? (size_t) slack_rows * widest : 0;
}

// How many rows of this width one prompt stage seats: the promise p.stage_bytes divided by a whole row, because a
// stage row is the gu half AND the down half (expert_fill.hpp:230-233 explains why a stage row has no single address).
// Said as a function so the desk can size the same seats the prompt pass sizes (Gate S phase 5 writes real bytes into
// real offsets); prefill.cu:1778 used to carry the division inline.
inline size_t stage_cap_rows(size_t stage_bytes, size_t gs, size_t ds) {
    const size_t row_bytes = gs + ds;
    return row_bytes ? stage_bytes / row_bytes : 0;
}

// The two regions of one stage, and the base of seat k inside each. The down region starts after `fit` rows of gu --
// `fit` being the rows this pass may seat at all, which is where a stage stops being a plain row array and is why the
// pair has to be computed in one place: prefill.cu:1796-1797 handed the two addresses out from an expression the
// pf_lease branch had already bent (`pf_lease ? cap : fit`), and a test that guessed the base got a different answer.
struct StageSeats {
    char* gu_at = nullptr;
    char* dn_at = nullptr;
    size_t cap = 0;
};

inline StageSeats stage_seats(char* stage, size_t stage_bytes, size_t fit, size_t gs, size_t ds) {
    StageSeats s;
    s.cap = stage_cap_rows(stage_bytes, gs, ds);
    if (!stage) return s;
    s.gu_at = stage;
    s.dn_at = stage + fit * gs;
    return s;
}

// The seats of one card's window that nobody owns, in slot order, at most max_rows of them. The owner array is the
// pool's own, read back from the card: an entry below zero is one of the empty seats, and those are the only seats a
// refill may take -- a seat with an expert in it already has its bytes, and stealing it would evict a hot row.
inline std::vector<int> free_seats(const int* owner, int n_slots, int max_rows) {
    std::vector<int> out;
    if (!owner || max_rows <= 0) return out;
    for (int s = 0; s < n_slots && (int) out.size() < max_rows; ++s)
        if (!has_owner(owner[(size_t) s])) out.push_back(s);
    return out;
}

// Order a pool's unseated experts hottest first. `score[i]` is what the residency profile gave expert i -- the same
// per-byte heat the arena's own plan ranks by, and the order expert-routes.bin was read in -- so the refill fills
// empty seats in that order and a cold expert never takes a seat a hot one is still waiting for. Stable, so two
// experts the profile rates the same keep the order the scan found them in and the tick is reproducible.
inline void order_hot_first(std::vector<int>& items, const double* score) {
    if (!score) return;
    std::stable_sort(items.begin(), items.end(), [&](int a, int z) { return score[(size_t) a] > score[(size_t) z]; });
}

// Which pool windows the idle refill may seat into, and how many of their slots are in play. A model's layers sit in
// up to EC_POOLS pools, and the pass used to look at one pool -- the arena's -- so a run started without FNX_ARENA
// (arena_pool of -1, model.hpp:119) seated nothing at all and said nothing either. Every pool with slots in it is in
// play; only the arena's own pool is narrowed to the window the engine has lent back, because the rest of that pool
// is K/V pages. `n[p]` is a pool's slots, `arena_pool` the pool the arena borrows (-1: none), and `arena_win` how
// many of that pool's slots are free of K/V -- -1 asks for the whole pool, 0 asks for none of it. Pools without slots
// drop out, and a window wider than its pool is the pool. `out` holds `cap` entries and the scan stops once they are
// full -- a table of one still finds the first pool with slots, it just cannot report the second. Returns how many
// windows it wrote.
struct HydrateWin {
    int pool = -1;
    int n_win = 0;
};

inline int hydrate_windows(const int* n, int n_pools, int arena_pool, int arena_win, HydrateWin* out, int cap) {
    if (!n || !out || cap <= 0) return 0;
    int k = 0;
    for (int p = 0; p < n_pools && k < cap; ++p) {
        if (n[(size_t) p] <= 0) continue;
        int n_win = n[(size_t) p];
        if (p == arena_pool) n_win = (arena_win < 0) ? n[(size_t) p] : arena_win;
        if (n_win > n[(size_t) p]) n_win = n[(size_t) p];
        if (n_win <= 0) continue;
        out[k].pool = p;
        out[k].n_win = n_win;
        ++k;
    }
    return k;
}

// The experts at least one card has no seat for, hottest first. With tensor parallelism a card owns only its own
// slice of a row, so half a pair seated answers nothing: the expert one card is missing while its peer already has
// it is exactly the one this pass should try for, and it cannot try for what it does not see. The pairing rule (the
// seats only when every card that lacks the expert has one) is what keeps the pair whole. An expert every card
// already seats drops out, which is how a filled tier stops asking.
inline std::vector<int> hydrate_candidates(const int* const* slot_of, int ncards, int n_items, const double* score) {
    std::vector<int> out;
    if (!slot_of || ncards <= 0 || n_items <= 0) return out;
    for (int i = 0; i < n_items; ++i)
        for (int c = 0; c < ncards; ++c)
            if (slot_of[c] && slot_of[c][(size_t) i] < 0) {
                out.push_back(i);
                break;
            }
    order_hot_first(out, score);
    return out;
}

// The cold pools' bound for one card, in MiB (FNX_L3_CAP_MIB). Read in one place, because two moments far apart have
// to mean the same number: the host RAM check that runs before a single pool exists, and the pools themselves when
// they are sized (Model::prepare_cold_pools). The loader's tolerance is part of the rule -- a value that is not a
// whole number leaves the default the way every other FNX_* knob does, and a negative one means no bound at all.
//
// Step 8z generalized M2 (revision 2.2): unset, empty or "auto" is the host RAM planner's answer -- the same
// fnx::mem::plan() the ceiling below was checked against, divided by the cards in the run -- because 4096 was never
// a number a machine answered: it is what a 61 GiB box with a 56 GiB scope and a 27.14 GiB word table happened to
// tolerate, and on a 32 GiB box it is a boot that pages 2 GiB of somebody else's working set into swap. The bound is
// a bound and not an allocation (l3_pool.hpp:549-561 maps a chunk only when a row is asked for and free_rows_ is
// empty), so an auto answer that is generous costs nothing until the pool really fills. A number the operator typed
// still wins, negative still means no bound, and when the planner cannot read the box the caller's default is what
// every build until now got.
inline long long cold_budget_mib(long long dflt = 4096) {
    const char* named = std::getenv("FNX_L3_CAP_MIB");
    const bool operator_named = named != nullptr && *named != '\0' && !fnx::mem::plan_word_is_auto(named);
    if (!operator_named) {
        const long long auto_mib = fnx::mem::boot_l3_cap_mib();
        if (auto_mib > 0) return auto_mib;
    }
    long long v = dflt;
    try {
        v = env_int("FNX_L3_CAP_MIB", dflt);
    } catch (const std::exception&) {
        v = dflt;   // an unreadable setting leaves the knob at its default rather than losing the run
    }
    return v < 0 ? 0 : v;
}

// The host RAM a zero boot plans to page-lock, in GiB: that bound for every card in the run. A normal boot's plan is
// the residency plan's GiB of page-locked expert originals (24.6 GiB measured on this model), because it really does
// pin them; a zero boot promises none of that and may spend only what its pools are capped at, mapped in chunks as
// rows arrive and let go again when the bound is full. The ceiling check has to run against the smaller number, or a
// 64 GiB box refuses a boot that would page-lock a tenth of what the check asked for. Not positive on either side
// means no budget: a run that cannot cut a cold row locks none of this.
inline double host_budget_gib(long long cap_mib_per_card, int ncard) {
    if (cap_mib_per_card <= 0 || ncard <= 0) return 0.0;
    return (double) cap_mib_per_card * (double) ncard / 1024.0;
}

// One card's cold pools, sized by ONE arithmetic instead of by the three expressions that used to sit in
// Model::prepare_cold_pools (src/model.cpp:2606-2611): the bound the run was given, divided over its layers. Said in
// one place for the same reason cold_budget_mib() is: the host RAM ceiling checked a number seconds before the pools
// existed, and a pool sized by a different reading of that number is a pool nobody can explain afterwards. It is also
// the only way the bound can be tested without a card in sight -- Gate S (engine/src/split/tools/lifecycle_sim_test.cpp)
// calls this and nothing else, so the phase-1 assertion is the production arithmetic and not a copy of it.
//
// The two verdicts are different questions and must not be merged:
//   no_pool    -- the bound (or a chunk of it) answered 0. FNX_L3_CAP_MIB=0 means "no cold rows at all" and has always
//                 started anyway, with one line saying so;
//   too_small  -- the bound is positive but smaller than ONE expert row of this layer. Every ask then refuses with
//                 l3_pool's own "room" reason and the engine answers zeros from an empty seat without ever naming the
//                 size. That is Bug A's failure shape: FNX_L3_CAP_MIB came back as 7 (a GiB figure returned under a
//                 MiB name, tpopt/tp_opt.hpp:846 before the fix) and the boot ran with "96 pools hold 0 of 13 MiB
//                 page-locked ... 3453200 refused since boot" while both cards reported "344064 expert rows answered
//                 zero because neither RAM nor the file could give them" (strata-tp.log:34228-34237).
struct ColdPoolSizing {
    long long cap_mib_per_card = 0;            // what FNX_L3_CAP_MIB answered, per card
    int pools = 0;                             // one bound per layer, so NL per card
    unsigned long long cap_all_bytes = 0;      // that many MiB for the card
    unsigned long long cap_bytes = 0;          // ... and one pool's share of it
    unsigned long long row_bytes = 0;          // the row this layer's pool has to seat
    bool no_pool = false;
    bool too_small = false;
};

inline ColdPoolSizing cold_pool_sizing(long long cap_mib_per_card, int nlayers, unsigned long long row_bytes) {
    ColdPoolSizing s;
    s.cap_mib_per_card = cap_mib_per_card > 0 ? cap_mib_per_card : 0;
    s.pools = nlayers > 0 ? nlayers : 0;
    s.row_bytes = row_bytes;
    s.cap_all_bytes = s.cap_mib_per_card * 1048576ull;   // MiB -> bytes, the pools' own unit
    if (!s.pools || !s.cap_all_bytes) {
        s.no_pool = true;
        return s;
    }
    s.cap_bytes = s.cap_all_bytes / (unsigned long long) s.pools;
    if (!s.cap_bytes) {
        s.no_pool = true;   // a bound under one layer's share: the same answer as saying 0
        return s;
    }
    s.too_small = row_bytes > 0 && s.cap_bytes < row_bytes;
    return s;
}

// The fail-fast's one line: the three numbers that decided it (the bound a card was given, how many pools it was cut
// over, and what one row costs) and the three levers that can answer it. Naming only "the pool is too small" would
// send a desk to a knob that is already sized -- which is exactly the wrong-message trap the refusal at
// src/prefill.cu:1877-1886 was written to avoid.
inline std::string cold_pool_too_small_line(const ColdPoolSizing& s, int card, int layer) {
    char buf[512];
    std::snprintf(buf, sizeof buf,
                  "fnx: zero boot: card %d layer %d cannot seat one cold expert: FNX_L3_CAP_MIB=%lld MiB for a card "
                  "divides over %d layers into %llu bytes a pool, and one row of this layer is %llu bytes; the pool "
                  "would refuse every ask and the cards would answer zeros. Raise FNX_L3_CAP_MIB (auto asks the host "
                  "RAM planner), give the pools more of STRATA_TP_MEM_CAP_GIB, or say FNX_L3_CAP_MIB=0 for no cold "
                  "pool at all",
                  card, layer, s.cap_mib_per_card, s.pools, s.cap_bytes, s.row_bytes);
    return std::string(buf);
}

// Is [off, off + bytes) inside a mapping of alloc_bytes that exists at all? Said without touching the pointer, so a
// null answers false and nothing dereferences it to find that out.
inline bool seat_fits(const char* base, unsigned long long alloc_bytes, unsigned long long bytes) {
    return base != nullptr && bytes <= alloc_bytes;
}

// The two seats of one host cut, checked against the mapping they were handed out of. Every cut between the first
// seat and the deepest one is inside whenever both of those are, because a layer's seats are taken in k order
// (src/prefill.cu:1813-1852 hands out gu_at + k*gs and dn_at + k*ds with k rising), so the check costs four
// comparisons however many rows the layer promised. Addresses, not pointer differences: the same answer, and no
// undefined comparison when one of the two pointers was never inside anything.
inline bool seat_pair_fits(const char* map_base, unsigned long long map_bytes, const char* gu_first,
                           const char* dn_first, const char* gu_last, const char* dn_last, unsigned long long gs,
                           unsigned long long ds) {
    if (!map_base || !gu_first || !dn_first || !gu_last || !dn_last) return false;
    const std::uintptr_t base = (std::uintptr_t) map_base;
    const std::uintptr_t end = base + (std::uintptr_t) map_bytes;
    auto inside = [base, end](const char* p, unsigned long long n) {
        const std::uintptr_t a = (std::uintptr_t) p;
        return a >= base && a < end && n <= (unsigned long long) (end - a);
    };
    return inside(gu_first, gs) && inside(dn_first, ds) && inside(gu_last, gs) && inside(dn_last, ds);
}

// ... and the line that names the refusal instead of letting the write fault: which road, which card and layer, how
// many rows it promised, what one row costs and what the mapping it was cut into actually holds.
inline std::string cut_road_fault_line(const char* road, int card, int layer, long long rows, unsigned long long gs,
                                       unsigned long long ds, unsigned long long map_bytes) {
    char buf[512];
    std::snprintf(buf, sizeof buf,
                  "fnx: zero boot: card %d layer %d: the %s road promised %lld rows of %llu + %llu bytes and the "
                  "%s stage it cuts into holds %llu bytes; refusing this request instead of writing past the mapping "
                  "(FNX_ZB_PF_CUT_HOST=0 hands the prompt pass back the cold pool road)",
                  card, layer, road ? road : "cold cut", rows, gs, ds, road ? road : "cold", map_bytes);
    return std::string(buf);
}

// How many tokens the start-up sends down the prompt path to warm it. A normal boot sends 1100, which is long enough
// to run the pass through more than one chunk and leave its kernels and cuBLAS's plans resident. Under a zero boot the
// same pass also routes experts, and every one of them it fires has to be cut out of the model's file before the
// first real request -- the pools' bound spent on a warm-up, and the seconds of that warm-up back where they started.
// So the length drops to the shortest run that still opens the buffers, the plan and the kernels:
// FNX_ZERO_BOOT_WARM_TOKENS (default 64), kept inside [one window, the normal length] and rounded down to a whole
// number of windows (grain = MAXT), because a warm-up that ends mid-window leaves a shape nothing will ask for again.
// Off, the caller passes zb = false and gets the normal length unchanged, whatever the knob says.
inline int warm_tokens(bool zb, int want, int normal, int grain) {
    if (!zb || normal <= 0) return normal;
    if (grain <= 0 || grain > normal) grain = 1;   // a window as wide as the warm-up is no window to round by
    int n = want;
    if (n < grain) n = grain;
    if (n > normal) n = normal;
    return (n / grain) * grain;
}

// ---- how a prompt read splits into passes (FNX_PROMPT_TAIL_MIN)
//
// A read cuts its rows at every message boundary it finds and leaves a checkpoint at each one. Under a zero boot the
// tier streams a pass of MAXT rows or more and answers a shorter one out of the cards' own seats (l2_pf.cu:916), so
// the ~11 rows that sit behind a ChatML header stream nothing at all -- and prefill.cu:1417 stages every pass a zero
// boot runs, so those eleven rows made the cards stage every expert the tier did not take: l_zb1 measured 94 cold
// reads of 24.13 GiB after the tier's 48 calls of 19.32 GiB, ~9.5 s of OCuLink for a row and a half of compute, at
// the end of every request however long it was (a 12,831-token prompt paid the same 94 calls).
//
// A boundary that close to the last row is therefore read along with the pass before it. The read keeps its reuse
// point: it leaves the checkpoint one step later, at the last row, which covers everything the boundary's did.
//
// `cps` is that read's sorted boundaries -- every one below `body`, with `root` marking the first message's boundary
// the conversation cache parks on its own. The trailing boundaries nearer to `body` than `tail_min` come out, and
// `root` never does: parking the first message every conversation shares is worth a pass however short what follows
// it is. The answer says whether anything came out, which is when the read has to leave that last checkpoint itself.
// A `tail_min` of 1 or less drops nothing, and that is what off a zero boot means.
inline bool merge_short_tails(std::vector<size_t>& cps, size_t body, size_t root, size_t tail_min) {
    if (tail_min <= 1) return false;
    bool moved = false;
    while (!cps.empty() && cps.back() < body && cps.back() != root && body - cps.back() < tail_min) {
        cps.pop_back();
        moved = true;
    }
    return moved;
}

// The default each mode starts with: 512 rows under a zero boot (the pass it merges into is then comfortably over
// the tier's 16-row streaming floor), 1 off it -- where a read splits exactly as it always split.
inline long long prompt_tail_default(bool zb) { return zb ? 512 : 1; }

// FNX_PROMPT_TAIL_MIN, read once for the life of the process the way every other FNX_* knob is. A value of 1 or
// below (or one that cannot be read) means no merge at all.
inline size_t prompt_tail_min() {
    static const size_t v = []() {
        const long long dflt = prompt_tail_default(zero_boot());
        long long n = dflt;
        try {
            n = env_int("FNX_PROMPT_TAIL_MIN", dflt);
        } catch (const std::exception&) {
            n = dflt;
        }
        return n > 1 ? (size_t) n : (size_t) 1;
    }();
    return v;
}

// ---- the page cache a zero boot's streaming leaves behind (FNX_ZB_DRAIN)
//
// A zero boot has no page-locked expert originals, so every cold row is cut out of the model's own mapping -- 46.84
// GiB of GGUF on the measured model, read again for every pass that fires experts it has not fired before. The pages
// those reads pull in stay in the host's page cache, and on a 64 GiB box they are what pushes the engine's own 27.5
// GiB token table into swap: i_zb1 paid 6.51 GiB of VmSwap and 469,242 major faults for one 12,831-token prompt.
// So a streamed layer hands the pages it just touched straight back -- this process's page tables first
// (madvise), then the cache itself (posix_fadvise) -- and only while the host is actually under pressure. Off, or
// with room to spare, nothing is advised and the run keeps the pages the way a normal boot's warm read always did.

// The pages wholly inside [addr, addr+bytes): the range an advise call may be told about without touching a page a
// neighbour's data still lives on. False when the span is narrower than a page, when `pg` is not a power of two, or
// when the span would wrap. Pure integer arithmetic, so a desk can hand it any alignment and any remainder.
inline bool inner_pages(std::uintptr_t addr, std::size_t bytes, std::size_t pg, std::uintptr_t* start,
                        std::size_t* len) {
    if (!start || !len || !pg || (pg & (pg - 1)) != 0 || bytes < pg) return false;
    if (addr + bytes < addr) return false;   // unsigned wrap: the span does not fit the address space
    const std::uintptr_t s = (addr + pg - 1) & ~(std::uintptr_t) (pg - 1);
    const std::uintptr_t e = (addr + bytes) & ~(std::uintptr_t) (pg - 1);
    if (e <= s) return false;
    *start = s;
    *len = (std::size_t) (e - s);
    return true;
}

// One of the kB figures /proc spells the same way, out of text a caller hands in: MemAvailable and AnonPages come
// out of /proc/meminfo, VmSwap out of /proc/self/status. The text is a caller's, so a desk can hand the parse the
// lines of a real file; -1 when the text names none, names something that is not a number, or names a negative,
// which is how a host that answers nothing is treated as a host with room.
inline long long parse_kb_line(const char* text, const char* key) {
    if (!text || !key) return -1;
    const char* p = std::strstr(text, key);
    if (!p) return -1;
    p += std::strlen(key);
    while (*p == ' ' || *p == '\t') ++p;
    char* end = nullptr;
    const long long v = std::strtoll(p, &end, 10);
    if (!end || end == p || v < 0) return -1;
    return v;
}

// MemAvailable, in KiB.
inline long long mem_avail_kib(const char* text) { return parse_kb_line(text, "MemAvailable:"); }

// This process's own anonymous pages that are out on disk, in KiB. The one reading of this box that a clean page
// cache cannot inflate: it is the engine's own token table already written to swap.
inline long long swap_used_kib(const char* text) { return parse_kb_line(text, "VmSwap:"); }

// The anonymous pages the kernel counts against this box's RAM, in KiB. Page cache is not in this figure, which is
// the point: it is what a streamed layer is filling, not what it owes.
inline long long anon_pages_kib(const char* text) { return parse_kb_line(text, "AnonPages:"); }

// Is the host under the pressure that makes a streamed layer hand its pages back?
//
// A floor at or below zero names no gate at all: what a pass streamed it hands back however full the host looks.
// j_zb1 is why handing everything back could not be the rule either -- the run with no floor streamed the same model
// seven times over a single 12,831 token prompt (340 GiB read out of the file) and every decode L3 miss went back to
// cold SSD, because the pages that would have answered them had been dropped for pressure nobody was under: after
// that prompt the same run sat flat at 40.6 GiB in RSS and 2.55 GiB in swap with some 13 GiB of its cgroup still
// free. So the default is a floor, and the number it is compared against is the one that names a real limit.
//
// j_zb1 is why that number cannot be MemAvailable alone: it saw 32..36 GiB free throughout a run that its own
// cgroup had already taken 47 GiB of, ending in 8.18 GiB in swap and 1,107,632 major faults. A figure that rises
// while the run drowns is not a gate; pressure_kib() narrows it with the cgroup's own room, and a floor set against
// that is what k_zb1's re-reads and j_zb1's swap both agree on.
//
// With a floor set, `room_kib` is what the answer was based on -- the narrower of MemAvailable and the room the
// process's own cgroup still has (Model::zb_drain_wanted). An unnamed reading there answers no: the run then keeps
// its pages exactly as it did before anyone measured, rather than advising every layer on a guess.
//
// l_zb1 is why two more readings have to be able to say yes. On a box whose cgroup spells memory.max as "max" the
// cgroup half answers nothing at all, and MemAvailable read 32 GiB the whole way through a run that ended with
// 7.40 GiB of its own anonymous pages in swap and 1.77 million major faults -- 20,572 of them in one warm 99-token
// read. A floor of 4 GiB against that figure never fired once. So the gate also asks this process whether it has
// anything out on swap at all (default: any), and whether its anonymous pages have eaten the RAM ceiling the
// launcher set. Those two cannot be inflated by the very cache a streaming read is filling.
enum class DrainWhy : unsigned char {
    NONE = 0,      // every reading says there is room: keep the pages, which is what k_zb1's re-reads paid to learn
    NO_FLOOR = 1,  // FNX_ZB_DRAIN_FLOOR_MIB at or below zero: no gate, hand back whatever a pass streamed
    ROOM = 2,      // the narrower of MemAvailable and this cgroup's room has fallen under the floor
    SWAP = 3,      // this process is putting anonymous pages out on disk: the box calls them free, the run pays in faults
    ANON = 4,      // those pages have eaten the RAM ceiling the launcher set, cache and all
};

// The gate as one truth table a desk can put every reading of. `swap_floor_kib` below zero turns the swap half off,
// and an unnamed (`-1`) swap, anon or ceiling answers nothing -- so the readings a caller cannot name leave the floor
// and the room to decide exactly as they always did.
//
// The seventh reading is the one the 8010 grow run of 2026-12-30 needed. VmSwap is a TOTAL, not a measure of the
// pressure a run is under now: a page the kernel pushed out and later read back stays in the count for the life of
// the process. So the run that had swapped once, early, answered "swap" at every layer for the rest of the day --
// 313 hand-back lines, 4,912.0 GiB of the model's own page cache thrown away, every one of them naming swap while
// 34.5 GiB of room sat under the 4 GiB floor. That cache is the material a cold expert row is cut out of, so every
// throwaway was a re-read waiting to happen, and the prompt pass paid it (47 tokens in 8.15 s). `swap_delta_kib` is
// what this process put out SINCE the previous look: name it, and a growth of nothing says "no page is going out
// now", while a growth of one KiB says the box is taking pages. Leave it unnamed (`-1`, which is what a caller that
// gave FNX_ZB_SWAP_FLOOR_MIB a figure of its own passes) and the half weighs the level exactly as it always did.
inline DrainWhy drain_why(long long room_kib, long long floor_kib, long long swap_kib, long long swap_floor_kib,
                          long long anon_kib, long long anon_ceiling_kib, long long swap_delta_kib) {
    if (floor_kib <= 0) return DrainWhy::NO_FLOOR;
    if (room_kib >= 0 && room_kib < floor_kib) return DrainWhy::ROOM;
    if (swap_floor_kib >= 0) {
        // What the swap half weighs: the growth since the last look when the caller can name one, the level when it
        // cannot. One comparison, one floor, and the same yes either way.
        const long long weighed = swap_delta_kib >= 0 ? swap_delta_kib : swap_kib;
        if (weighed > swap_floor_kib) return DrainWhy::SWAP;
    }
    if (anon_ceiling_kib > 0 && anon_kib >= 0 && anon_kib + floor_kib > anon_ceiling_kib) return DrainWhy::ANON;
    return DrainWhy::NONE;
}

inline DrainWhy drain_why(long long room_kib, long long floor_kib, long long swap_kib, long long swap_floor_kib,
                          long long anon_kib, long long anon_ceiling_kib) {
    return drain_why(room_kib, floor_kib, swap_kib, swap_floor_kib, anon_kib, anon_ceiling_kib, -1);
}

inline bool want_drain(long long room_kib, long long floor_kib) {
    return drain_why(room_kib, floor_kib, -1, 0, -1, -1) != DrainWhy::NONE;
}

inline bool want_drain(long long room_kib, long long floor_kib, long long swap_kib, long long swap_floor_kib,
                       long long anon_kib, long long anon_ceiling_kib) {
    return drain_why(room_kib, floor_kib, swap_kib, swap_floor_kib, anon_kib, anon_ceiling_kib) != DrainWhy::NONE;
}

inline bool want_drain(long long room_kib, long long floor_kib, long long swap_kib, long long swap_floor_kib,
                       long long anon_kib, long long anon_ceiling_kib, long long swap_delta_kib) {
    return drain_why(room_kib, floor_kib, swap_kib, swap_floor_kib, anon_kib, anon_ceiling_kib,
                     swap_delta_kib) != DrainWhy::NONE;
}

// A cgroup's own limit, as its file spells it: "max" and "infinity" name no limit, and so does a line that cannot
// be read. Bytes become KiB. The v1 kernel writes its "no limit" sentinel as 2^63-1 rounded down to a page, which
// is a number rather than a word, so anything at or above 2^62 bytes is read as no limit too.
inline long long parse_limit_kib(const char* text) {
    if (!text) return -1;
    const char* p = text;
    while (*p == ' ' || *p == '\t') ++p;
    if (*p == '\0') return -1;
    if (std::strncmp(p, "max", 3) == 0 || std::strncmp(p, "infinity", 8) == 0) return -1;
    char* end = nullptr;
    const long long v = std::strtoll(p, &end, 10);
    if (!end || end == p || v < 0) return -1;
    if (v >= (1LL << 62)) return -1;   // the sentinel, not a limit
    return v / 1024;
}

// How much a cgroup would still let this process take: its limit minus what it holds now. Either half unnamed
// ("max", a file that is not there) answers -1, and a group already over its limit answers 0.
inline long long cgroup_headroom_kib(long long limit_kib, long long current_kib) {
    if (limit_kib <= 0 || current_kib < 0) return -1;
    const long long room = limit_kib - current_kib;
    return room > 0 ? room : 0;
}

// The room worth believing: the narrower of what the host calls free and what this process's cgroup still has. j_zb1
// needs both halves -- the free figure saw 32..36 GiB throughout a run that its own cgroup had already taken 47 GiB
// of, and the cgroup figure says nothing at all on a box that puts the engine in a scope with no limit. Neither named:
// -1, which with a floor set means keep the pages.
inline long long pressure_kib(long long avail_kib, long long headroom_kib) {
    if (avail_kib < 0) return headroom_kib;
    if (headroom_kib < 0) return avail_kib;
    return avail_kib < headroom_kib ? avail_kib : headroom_kib;
}

// The switch and its floor, read once for the life of the process: FNX_ZB_DRAIN (default on) and
// FNX_ZB_DRAIN_FLOOR_MIB (default 4096: streamed pages stay in the cache until the narrower of MemAvailable and the
// process's cgroup room drops under 4 GiB, which is the pressure a run cannot read back cheaply). Set it to 0 for the
// old always-hand-back behaviour. An unreadable value leaves the default, the way every other FNX_* knob does,
// because a typo in a knob must not change what a run does with its page cache.
inline bool drain_on() {
    static const bool v = []() {
        try {
            return env_int("FNX_ZB_DRAIN", 1) != 0;
        } catch (const std::exception&) {
            return true;
        }
    }();
    return v;
}
inline long long drain_floor_kib() {
    static const long long v = []() {
        long long mib = 4096;
        try {
            mib = env_int("FNX_ZB_DRAIN_FLOOR_MIB", 4096);
        } catch (const std::exception&) {
            mib = 4096;
        }
        return mib > 0 ? mib * 1024 : 0;   // 0 or below: no gate, and want_drain answers yes
    }();
    return v;
}

// FNX_ZB_SWAP_FLOOR_MIB, as one parse a desk can put every setting of to the question. Two answers come back: the
// floor in KiB, and whether this half weighs GROWTH or the LEVEL.
//
//  * unset (the default): a floor of 0, and growth. A run that is putting no NEW page out on swap is not under the
//    pressure l_zb1 was, whatever its counter says about the morning -- which is the difference the grow run of
//    2026-12-30 could not tell: 4,912.0 GiB of cache thrown away with 34.5 GiB of cushion under the floor.
//  * a figure of its own (`=0`, `=2048`, ...): the absolute level, exactly as every run until here read it, so an
//    operator who wants l_zb1's rule back can still name it and get it byte for byte.
//  * a negative: this half of the gate does not answer at all, the way `=-1` already turned it off -- the retreat
//    knob, unchanged, and the room and the ceiling left to decide.
//  * a value that is not a number: the default, the way every other FNX_* knob treats a typo.
inline void parse_swap_gate(const char* raw, long long* floor_kib, bool* by_growth) noexcept {
    long long mib = 0;
    bool growth = true;
    if (raw && *raw) {
        long long x = 0;
        if (parse_whole(raw, x)) {
            mib = x;
            growth = false;   // an absolute figure was named, so an absolute figure is what gets weighed
        }
    }
    *floor_kib = mib >= 0 ? mib * 1024 : -1;   // negative: this half of the gate does not answer
    *by_growth = growth && *floor_kib >= 0;
}

inline long long swap_floor_kib() {
    static const long long v = []() {
        long long floor_kib = 0;
        bool growth = false;
        parse_swap_gate(std::getenv("FNX_ZB_SWAP_FLOOR_MIB"), &floor_kib, &growth);
        return floor_kib;
    }();
    return v;
}

// Which of the two rules the knob left the swap half on: growth (unset) or the level (a figure named). The caller
// reads VmSwap at four times a second at most (model.cpp's cache), which is what makes "since the last look" a
// number it can actually answer with.
inline bool swap_gate_by_growth() {
    static const bool v = []() {
        long long floor_kib = 0;
        bool growth = false;
        parse_swap_gate(std::getenv("FNX_ZB_SWAP_FLOOR_MIB"), &floor_kib, &growth);
        return growth;
    }();
    return v;
}

// How many threads a cold batch may read the model's file on. FNX_ZB_CUT_THREADS (default 8), kept inside 1..16:
// the launcher's cgroup gives this engine 16 CPUs (measured: the app scope's cpu.max), so a ninth reader past that
// buys queueing rather than bytes.
inline int clamp_cut_threads(int v) {
    if (v <= 0) return 8;
    return v > 16 ? 16 : v;
}
inline int cut_threads() {
    static const int v = []() {
        int n = 8;
        try {
            n = env_int("FNX_ZB_CUT_THREADS", 8);
        } catch (const std::exception&) {
            n = 8;
        }
        return clamp_cut_threads(n);
    }();
    return v;
}

// ---- Step 8a: the three ways the cold fill may walk wider, and the threshold that says when it should. Every one of
// them is off unless its variable says so exactly, and with all four off the fill is the fill it always was: no list
// built, no helper thread started, no line printed, no byte of the answer moved.

// FNX_ZB_CUT_PARALLEL: may the ROW itself -- the memcpy that cuts an expert out of the model's own mapping -- be cut
// on several threads, rather than only its pages (the prewarm, which has had a fan-out since Step 4)? Off, the cut
// runs on the one thread that also issues the copies, which is the shape every run before Step 8a had: the prewarm
// measured 1.90 GiB/s across eight threads while the cut behind it stayed at 0.38 GiB/s on one
// (src/expert_fill.hpp:273-279). Nothing about the copies moves: same pieces, same order, same stream, same events.
inline bool zb_cut_parallel() {
    static const bool on = zero_boot_detail::env_says(std::getenv("FNX_ZB_CUT_PARALLEL"));
    return on;
}

// FNX_ZB_LOOKAHEAD: once a layer's copies are queued, hand the rows the NEXT layer will stream to the kernel as a
// read-ahead hint -- madvise(MADV_WILLNEED) over the runs they fold into, and one fadvise per bank span -- instead
// of waiting for them. Nothing is allocated and no page is faulted before this returns: the queue is carrying the
// tier's DMA while the kernel starts fetching, and the next layer's own prewarm still walks whatever has not
// arrived by its turn. Off, the next layer warms itself when it is reached -- what every pass did before Step 8a.
// run/20261227-124508 measured the shape this replaced -- the same blocking warm as the layer's own, run one layer
// early from inside the fill -- at 41,637.4 ms for 47.78 cold GiB, so the look-ahead now asks; it never pays.
inline bool zb_lookahead() {
    static const bool on = zero_boot_detail::env_says(std::getenv("FNX_ZB_LOOKAHEAD"));
    return on;
}

// FNX_ZB_BANK_COOL: hand a bank's pages straight back (one fadvise per bank span) the moment its row is in the
// page-locked line, instead of only when FNX_ZB_DRAIN asks at the end of the fill. Step 4f left one question open --
// whether reading .bank128 pushes the model's own GGUF pages out of the cache and back to cold
// (docs/step4_unified_bank_catalog_design.md:1534-1536, and the +4.2 s a pass paid for it in
// logs/tmp/gatec_step1/run/20261224-114533) -- and the honest answer is a measurement, so this is a measurement
// switch. Off, the drain's own walk is the only thing that hands a bank page back, exactly as it was.
inline bool zb_bank_cool() {
    static const bool on = zero_boot_detail::env_says(std::getenv("FNX_ZB_BANK_COOL"));
    return on;
}

// Step 8z B-1 (FNX_ZB_PF_DIRECT, ON by default): may the PROMPT pass cut a cold expert row straight out of the
// model's own mapping into the two seats of its stage, instead of up through the page-locked cold pool and one copy
// across it? The 8010 grow run of 2026-12-30 answers that: a 400-row layer went file -> pool -> stage, so every
// streamed byte sat twice in RAM -- once in the pool's page-locked chunks (which `shared` grew with, 9.1 -> 17 ->
// 25 GiB as FNX_L3_CAP_MIB went 4096 -> 8192 -> 12288) and once in the stage -- and the pool it inflated is exactly
// what the decode's hot rows live in. With the pool out of the prompt road, one byte has one copy: the OS page cache
// holds the model, the stage holds this pass, and the pool keeps only what the decode asks for
// (logs/tmp/s8z_prefill_and_tier_fill_audit.md sec.2 and sec.6 B-1).
//
// Read once for the life of the process, like the other zero-boot switches: 0 hands the prompt pass back the cold
// pool road it has always had -- ensure(), the copy across, release(keep=false) -- with nothing else about the run
// changed, and an unparseable value keeps ON the way every other FNX_* knob does. Off with FNX_ZERO_BOOT unset,
// because both callers sit inside their own zb_boot branch: the prompt pass (src/prefill.cu), and since Step 8z
// B-1c the tier's streamed fill (src/l2_pf.cu), which uses the same door to ask its slot rows of the pool first.
inline bool zb_pf_direct() {
    static const bool v = []() {
        try {
            return env_int("FNX_ZB_PF_DIRECT", 1) != 0;
        } catch (const std::exception&) {
            return true;
        }
    }();
    return v;
}

// FNX_ZB_PF_CUT_HOST: where the direct road's seats LIVE, not whether it runs.
//
// zb_pf_direct() says a promised row is cut out of the model's own mapping by the host, into the two seats the table
// pass pointed at. Those seats were the prompt stage -- and the stage has always been allocated by palloc<char>()
// (src/prefill.cu:1354), which is cudaMalloc (src/pf_common.cuh:46-65): DEVICE memory. The host writing into it is
// the whole of Bug B. The road existed from Step 8z B-1 but never ran, because in every pass that had ever been
// measured the tier streamed every row the cards could not answer, so p.cold[l] was empty and no host ever wrote a
// seat -- strata-tp.log holds not one "prefill: cold rows" line across 1,494 loadtrace blocks. The generalized M1
// short-pass gate is what made p.cold[l] non-empty for the first time (l2_pf.cu:1725 do_stream=false, 69 rows, layer
// 0 handing 108 rows back: :34246-:34251), and the process died in libc's __memmove_avx_unaligned_erms with a WRITE
// into a page that is not there (grow_8010.log:22413, and the same signature at the earlier pid=1285687).
//
// On -- the default -- the stage the direct road cuts into is page-locked, mapped HOST memory, so the host write is a
// write to RAM and the card reads the same bytes over the link, exactly as it reads the page-locked overflow stage
// (src/prefill.cu:1731-1736) and exactly as a classic boot reads an expert the loader left in host RAM. The bytes
// cross the link once either way: the cold pool road copied them file -> pool -> stage and then read them from VRAM,
// which is the same traffic plus one more copy of the same bytes in RAM (the reason B-1 removed the pool). If the
// page-lock cannot be had, the boot says so once and keeps the device stage AND the cold pool road, so the fall-back
// is the road every build before B-1 ran.
//
// Off -- 0, or FNX_ZB_PF_CUT_HOST=0 with FNX_ZB_PF_DIRECT=1 -- the prompt pass takes the cold pool road back: the
// seats are the device stage again, the row comes up through l3_pool::ensure() and cudaMemcpyAsync, and the direct
// road never writes one. That is the one-second retreat for this change, and it is byte for byte the older road.
// Classic (FNX_ZERO_BOOT off) never reaches any of it: both callers sit inside their own zb_boot branch.
inline bool zb_pf_cut_host() {
    static const bool v = []() {
        try {
            return env_int("FNX_ZB_PF_CUT_HOST", 1) != 0;
        } catch (const std::exception&) {
            return true;   // an unreadable setting keeps the safe road, as every other FNX_* switch does
        }
    }();
    return v;
}

// Step 8z M3 column 2: the two ends of the cold pool's life under a zero boot.
//
// FNX_ZB_PF_SEED (ON by default): may a pass that has ALREADY read a cold row's bytes hand a copy of them to the
// card's cold pool, if and only if the pool has room for one without asking anybody else to give a row back
// (l3_pool.hpp's seed_if_room)?
//
// Why a zero boot's pool starts the run empty: Step 8z B-1's direct cut (FNX_ZB_PF_DIRECT) writes a cold row straight
// into the prompt's stage seats, and M2's fill scratch (FNX_ZB_FILL_SCRATCH) writes hydration rows straight into a
// pinned ring on their way to VRAM. Neither road leaves anything in the pool, so the pool the DECODE lives on starts
// at `0 ready` and builds its own rows one file read at a time -- the 2027-01-01 grow A/B measured exactly that: the
// first decode window after the short pass paid `wall 58.65 ms` with `wait_l3 17.06` and `refused(building)` rising
// all the way through it, while the same run's settled windows ran at 29.64 ms
// (logs/tmp/s8z_gen_m1m2_live_ab_v3.txt's decprof lines, and the two pool lines around them). The bytes were in the
// process's hands a moment earlier and were dropped.
//
// A seed is one memcpy at memory speed (the row is already in hand), it can never evict, `dropped` never moves
// because of it, and once the bound is mapped full the lock-free mirror answers "no room" for about one atomic load.
// It cannot read the file twice: it reads nothing.
//
// Off (FNX_ZB_PF_SEED=0): not one call, not one byte, and the pool fills exactly the way M2 left it.
inline bool zb_pf_seed() {
    static const bool v = []() {
        try {
            return env_int("FNX_ZB_PF_SEED", 1) != 0;
        } catch (const std::exception&) {
            return true;   // an unreadable setting keeps the cheaper road, as every other FNX_* switch does
        }
    }();
    return v;
}

// FNX_L3_DROP_PROMOTED (ON by default): when a HIGHER tier takes a row over -- the loader parked it in the card's
// VRAM (Engine::zero_hydrate's L1) or the tier raised it into its resident set -- may the pool take its page-locked
// frame back for the next cold row?
//
// The frame is worth more to a row nothing holds yet than to a row two tiers already answer, and a frame the pool
// cannot reuse is a row the decode gets refused for. Only UNPINNED rows are offered: drop_if_unpinned() goes through
// drop_locked(), which does the state-first / count-second Dekker pair and rolls itself back if a reader arrived in
// between, so a row a decode worker is copying is never taken out from under it -- the invariant FNX_L3_FAST_PIN and
// PR #27 exist to keep. Off (0): no call, and a promoted row keeps its pool copy until the LRU picks it.
inline bool l3_drop_promoted() {
    static const bool v = []() {
        try {
            return env_int("FNX_L3_DROP_PROMOTED", 1) != 0;
        } catch (const std::exception&) {
            return true;
        }
    }();
    return v;
}

// FNX_ZB_CLUSTER_MIN_ROWS: how many consecutive experts a run has to hold before it is worth naming as ONE span
// rather than one span per row. read_spans() already answers a range of experts (src/expert_fill.hpp:250-271) and
// coalesce_spans() already folds adjacent spans into whole runs (:305-330), so a wide run costs the drive one big
// sequential request instead of N strided ones -- and the desk bench over the same file says cold reads go 197.1 ->
// 376.5 MiB/s when the request gets wider (logs/tmp/s4f_io_bench.txt). 0 -- unset, 0, or anything unparseable --
// means off: every row keeps the narrow span it always asked for. 1 means "cluster whatever has formed", which
// reads the same bytes row by row would and only changes the shape of the request. Kept inside 1..64: past that the
// run is wider than any layer this engine routes, so only the clamp is real.
inline int clamp_cluster_min_rows(int v) {
    if (v <= 0) return 0;
    return v > 64 ? 64 : v;
}
inline int zb_cluster_min_rows() {
    static const int v = []() {
        int n = 0;
        try {
            n = env_int("FNX_ZB_CLUSTER_MIN_ROWS", 0);
        } catch (const std::exception&) {
            n = 0;
        }
        return clamp_cluster_min_rows(n);
    }();
    return v;
}

// One run of consecutive experts, and who owns it: the caller's own index into its own geometries, never looked at
// here. A cluster must not straddle two geometries, because the same expert number is a different range of bytes in
// the next card's mapping.
struct WarmRun {
    int owner;
    long long first;
    int count;
};

// Is a run of `count` rows wide enough to read as one cluster under a threshold of `min_rows`? A function so the desk
// can walk the threshold itself: min_rows 0 is off and answers false for every count, and min_rows 3 answers false
// for 1 and 2 rows and true from 3 up. A run below the threshold is warmed row by row, exactly as before.
inline bool cluster_worth(int count, int min_rows) { return min_rows > 0 && count >= min_rows; }

// Group an ordered list of experts into the maximal runs of consecutive numbers a cluster read can cover, dropping
// the rows keep(e) refuses -- a row a bank has promised is not worth warming out of the model's own mapping, because
// the pages this brings in are the same RAM the model's own tables live in. `owner` rides along on every run so one
// caller can name several lists -- one per geometry -- and still know which geometry answers which run. `out` is
// appended to, never cleared.
//
// A run of one row is emitted too: a row nobody is standing next to is warmed exactly the way it always was. The
// list is expected in the order the plan built it (ascending per owner); a number that is not the next one simply
// starts a new run, and a refused row ends the run before it rather than joining it.
template <typename Keep>
inline void warm_runs(int owner, const std::vector<long long>& exps, Keep keep, std::vector<WarmRun>& out) {
    std::size_t i = 0;
    while (i < exps.size()) {
        const long long first = exps[i];
        if (!keep(first)) {
            ++i;
            continue;
        }
        long long last = first;
        std::size_t j = i + 1;
        while (j < exps.size() && exps[j] == last + 1 && keep(exps[j])) {
            last = exps[j];
            ++j;
        }
        out.push_back(WarmRun{owner, first, (int) (last - first + 1)});
        i = j;
    }
}

// Cut a list of runs into the pieces a fan-out can actually spread. fan_out() hands out ITEMS and starts
// min(threads, items) workers, while a run of consecutive experts is ONE item: the grouping
// FNX_ZB_CLUSTER_MIN_ROWS exists for therefore takes the workers away, leaving one item per geometry where the same
// pass with the knob off handed one item per row piece. run/20261227-164227 measured that collapse --
// "l2pf: slot rows prewarmed from the file" answering 48.82 GiB in 13,431.0 ms with the knob off (3.64 GiB/s) and in
// 49,126.7 ms with FNX_ZB_CLUSTER_MIN_ROWS=3 (0.99 GiB/s), and the same pass inside a served prompt's fills going
// 9,100.6 ms -> 22,412.9 ms -- 13.3 s of that request's +13,653.5 ms, while its "cut and copied" moved by 0.5 ms.
// The bytes and the order are the same either way, so what moved is the worker count: the desk walks it as a unit --
// one unsplit run starts exactly one worker, the same run cut into eight parts starts all eight
// (zb_cluster_fill_test, case 7). So each run is cut into parts of about total/threads rows -- never below the
// cluster threshold -- which leaves every worker a sequential request of its own. A part keeps its owner, the parts
// tile their run exactly, and a part under the threshold warms row by row, which is what this walk did before the
// knob existed. Nothing is allocated beyond the part list itself.
inline void split_warm_runs(const std::vector<WarmRun>& in, int threads, int min_rows,
                            std::vector<WarmRun>& out) {
    out.clear();
    const int nth = threads <= 0 ? 8 : threads;
    long long total = 0;
    for (const WarmRun& r : in)
        if (r.count > 0) total += r.count;
    const long long floor_rows = min_rows > 0 ? (long long) min_rows : 1;
    // One worker, nothing asked for, or too few rows to cut without dropping the parts under the threshold: the
    // list goes out as it came in.
    if (nth <= 1 || in.empty() || total < (long long) nth * floor_rows) {
        for (const WarmRun& r : in) out.push_back(r);
        return;
    }
    long long part = total / nth;
    if (part < floor_rows) part = floor_rows;
    if (part > (long long) 0x40000000LL) part = (long long) 0x40000000LL;   // a part must fit an int offset
    for (const WarmRun& r : in) {
        if ((long long) r.count <= part) {
            out.push_back(r);   // already a piece one worker can carry
            continue;
        }
        for (int off = 0; off < r.count; off += (int) part) {
            const int n = (r.count - off < (int) part) ? r.count - off : (int) part;
            out.push_back(WarmRun{r.owner, r.first + off, n});
        }
    }
}

// Which parts of a grouped warm-up is the geometry actually going to read WIDER than it walks? A part whose hull the
// geometry turns down is walked row by row -- and a row-by-row walk then has to stay the walk the knob off walks, one
// item per row in the order the plan built the list, because THAT is the order which keeps one thread's request
// stream end to end: the list is a row's card slices back to back (l2_pf.cu:2364-2377 claims pc.card == t with
// pc.expert == rowp[0].expert), so card 0's half of expert e is followed inside the same matrix by card 1's half of
// expert e, and that ends exactly where expert e+1's first half begins. Grouping the same rows by geometry hands one
// thread 128 consecutive experts of ONE half, and the thread jumps src_mat_gu - half bytes between spans -- a stride
// of two halves whose gaps belong to another thread's range.
//
// run/20261227-211500 priced that ordering inside the engine: the same walk answered "l2pf: slot rows prewarmed from
// the file" in 13,652.1 ms (3.58 GiB/s) off and 16,793.3 ms (2.91 GiB/s) on at boot over 48.82 GiB, and in 8,191.4
// ms against 17,742.9 ms inside the served 1,794-token request (48.06 GiB), which is that request's whole
// +9,059.2 ms of prompt_ms -- while "slot rows cut and copied" moved 824.6 ms the OTHER way and FNX_ZB_CUT_PARALLEL
// has no hand in the warm-up at all (l2_pf.cu:2342 reads it, l2_pf.cu:2304-2305 measure this counter). The ordering
// alone, on the desk: 512 rows of the mother's own row numbers against one synthetic file on the same ntfs3 volume,
// the same eight threads, every page of the file handed back before every pass -- 3,977.8 MiB/s piece-major against
// 3,312.6 MiB/s grouped, 1.20x, with the fault pair moving from 19,262 minor + 71 major to 27,027 + 735 because a
// fault around a strided reference maps fewer pages the walk wants (logs/tmp/s8a_walk_bench.cpp, the same eight
// threads and the same touch_row() / cluster_hull_fits()). cluster_hull_fits() answers the other half of it: at a
// part of total/threads rows -- the layer's 1,024 card slices over 8 workers, so 128 rows of one mapping -- NONE of the
// 48 layers accepts a hull. The hull is 1.4020 times the bytes that part walks at layer 0 and 1.3602 at layer 2, and
// 1.3602 - 1.5997 across the 48; k = 4 already refuses all 48 (1.2723 - 1.4533) and k = 3 accepts only 15 of the 48
// (logs/tmp/s8a_hull_k.json). So on this mother the grouping at fan-out granularity bought the loss and no gain.
//
// Every caller therefore asks this before it fans out, and takes only the parts it will really read wide. An empty
// answer leaves the walk, the item count and the thread count exactly what they were with the knob off, which is
// what makes FNX_ZB_CLUSTER_MIN_ROWS unable to cost a model anything it cannot pay back.
template <typename Fits>
inline void wide_warm_parts(const std::vector<WarmRun>& parts, int min_rows, Fits fits, std::vector<int>& wide) {
    wide.clear();
    for (std::size_t i = 0; i < parts.size(); ++i) {
        const WarmRun& r = parts[i];
        if (cluster_worth(r.count, min_rows) && fits(r.owner, r.first, r.count)) wide.push_back((int) i);
    }
}

// Split n items over at most `threads` workers -- the calling thread included, and it takes the FIRST range while
// the helpers take the rest. A batch of one number needs no helper at all, so it starts none. A
// batch of nothing -- n <= 0, or a null body -- does nothing either, which is what a pass with no
// cold rows pays. body(a, b) is called once per worker with half-open ranges that tile [0, n), and
// every worker is joined before this returns.
//
// CPU reads only: a body that touches a card would race the caller's stream, and nothing here is device-aware. A
// body must not throw -- a helper that dies with an exception on its hands would take the process down, and every
// body this file has ever handed it is a loop of reads that answers by return value.
inline void fan_out(int n, int threads, const std::function<void(int, int)>& body) {
    if (n <= 0 || !body) return;
    int nth = threads <= 0 ? 8 : threads;
    if (nth > n) nth = n;
    if (nth <= 1) {
        body(0, n);
        return;
    }
    std::vector<std::thread> helpers;
    helpers.reserve((size_t) (nth - 1));
    for (int t = 1; t < nth; ++t)
        helpers.emplace_back([&, t]() {
            body((int) ((long long) n * t / nth), (int) ((long long) n * (t + 1) / nth));
        });
    body(0, (int) ((long long) n / nth));
    for (std::thread& h : helpers) h.join();
}

// How many cold rows to cut, copy and hand back in one go. Each batch ends on a stream sync, so a bigger batch is
// fewer waits over the same bytes -- until the batch itself is the bulk of the cold pool's bound, which every reader
// of that pool shares (the decode workers' expert_body and an arena refill ask the same pool the same rows). So at
// most a quarter of the bound's rows are in flight, and a pool whose whole bound is narrower than four rows still
// answers one at a time rather than refusing. cap_rows is the pool's own bound in rows (0: unnamed, which leaves the
// caller's number exactly as it was).
inline int zb_batch_rows(std::size_t cap_rows, int want) {
    if (want <= 0) return 0;
    if (cap_rows == 0) return want;
    std::size_t room = cap_rows / 4;
    if (room == 0) room = 1;
    if (room > (std::size_t) want) room = (std::size_t) want;
    return (int) room;
}

// Does the idle refill still have seats to fill? The serve loop asks this to decide how long to wait before its next
// quiet boundary: h_zb1 waited 30 s idle on a 5 s tick and the refill got one look at most, because nothing in the
// loop knew the refill still had empty seats. Off: never, which is how a run without FNX_ZERO_BOOT keeps the loop it
// always had. Once a scan has said no empty seat is left: never. While a tick seated rows, or left empty seats
// behind it: yes, because the next boundary may seat them.
inline bool hydrate_pending(bool on, bool done, int empty_seats, int seated) {
    return on && !done && (seated > 0 || empty_seats > 0);
}

}  // namespace seat
}  // namespace fnx

#endif  // SPLIT_ZERO_BOOT_HPP
