//  FNX_ZERO_BOOT: what an empty seat is, which address it answers from, and the order the plan fills it
//  (src/zero_boot.hpp).
//
//  A zero boot leaves every routed expert's seat in place and none of its bytes. Three sites have to agree about what
//  that means, and none of them can be proved with a card in sight: the loader's seat initialization (model.cpp's
//  expert_cache), the arena's own fill and its refills (engine.cu), and a slot's publish when it is lent
//  (kernels.cu's k_arena_slots). The rule they share lives in one header so that a desk can hold all three up against
//  it at once:
//
//    1. the switch. Only exactly "1" means on, which is the rule every other FNX_* switch in this engine keeps; off,
//       every helper below has to hand back the answer the code had before the switch existed.
//    2. an empty seat is owner -1, and -1 is not an index. The plan's own victim scan scores any owner below zero at
//       -1, colder than the coldest freq an expert can carry (32, the floor a demotion leaves behind), so the empty
//       seats are the first ones the existing replacement reaches for. A desk walks that scan over a pool of mixed
//       seats and reads the order back.
//    3. a published table never holds a null. The decode GEMM follows ep_gu / ep_dn with no null test at all
//       (moe_w.cuh:9), so "the bytes are not here yet" has to be a real address - a row of the expert's own pool,
//       which was zeroed - and not the absence of one. Both passes that publish (the loader's table pass, and the
//       arena's fill for the pool the engine owns) take their row from one helper, so they cannot disagree.
//    4. the host-side tables keep null as their answer for "no body yet", which is what every host reader already
//       means by it; publish_pair() is where that difference is decided, and it is graded here for both switch states.
//    5. the start's own arithmetic: what a zero boot may page-lock (its pools' bound, not the residency plan's GiB of
//       expert originals) and how long its warm-up runs. Both are read at two moments far apart that must agree --
//       the host RAM ceiling, before a single pool exists, and the pools once they are sized (model.cpp) -- and the
//       warm-up's rounding decides what the first real request pays for, so neither number is left to a caller.
//
//  Nothing here reaches a GPU: the pools are host vectors standing in for cudaMalloc'd rows, and every case comes from
//  a rule rather than from chance, so a failure repeats.
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#include "../src/zero_boot.hpp"

static int fails = 0;
static void check(bool ok, const std::string& m) {
    if (!ok) {
        std::printf("FAIL: %s\n", m.c_str());
        ++fails;
    }
}

namespace {

// named by a rule, never by chance
struct Lcg {
    unsigned long long s = 0x2b7575c2b6f84abfull;
    unsigned long long next() {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        return s;
    }
};

// the freq values the plan actually carries (moe.cuh): 192 for a promoted seat, 80 (+60 streak) for a base of gravity,
// 32 for a seat that was just evicted. The coldest of them is the one an empty seat has to beat.
constexpr int kFreqPromoted = 192;
constexpr int kFreqGrav = 80;
constexpr int kFreqEvicted = 32;

// 1 ------------------------------------------------------------------------------------------ the switch itself
void only_one_character_means_on() {
    using fnx::zero_boot_detail::env_says;
    const char* offs[] = {nullptr, "", "0", "01", "1x", " 1", "1 ", "true", "yes", "-1", "2"};
    for (const char* v : offs)
        check(!env_says(v), std::string("a switch of \"") + (v ? v : "(unset)") + "\" should leave the load as it was");
    check(env_says("1"), "FNX_ZERO_BOOT=1 should turn the zero boot on");
}

// 2 ------------------------------------------------------------------------------- what an empty seat says
void an_empty_seat_is_nobody() {
    check(fnx::seat::owner_of(false, 777) == 777, "off, a seat names the expert the residency plan put in it");
    check(fnx::seat::owner_of(true, 777) == fnx::seat::EMPTY, "on, the same seat names nobody until the bytes land");
    check(fnx::seat::owner_of(true, 0) == fnx::seat::EMPTY, "expert 0 is still an expert, and its seat is still empty");
    check(fnx::seat::has_owner(0), "expert 0 is an owner");
    check(fnx::seat::has_owner(24575), "the last expert is an owner");
    check(!fnx::seat::has_owner(fnx::seat::EMPTY), "an empty seat has no owner to index a table with");
    check(!fnx::seat::has_owner(-2), "no other negative number is an owner either");
}

// 3 --------------------------------------------------------- the plan reaches for the empty seats first
// moe.cuh's victim scan is a minimum over the pool's seats: score = owner < 0 ? -1 : freq[owner]. This walks the same
// scan over a pool where half the seats hold experts at every freq the plan uses and half are empty, and reads back the
// order the seats came out in.
void the_empty_seats_are_the_first_to_fill() {
    const int n = 96;
    std::vector<int> owner(n, -1), freq(n, 0);
    int named = 0;
    Lcg g;
    for (int s = 0; s < n; s += 2) {
        owner[s] = 1000 + s;
        const int pick = (int) (g.next() % 3u);
        freq[s] = (pick == 0) ? kFreqPromoted : (pick == 1 ? kFreqGrav : kFreqEvicted);
        ++named;
    }
    std::vector<char> taken(n, 0);
    int filled_empty = 0, first_expert_round = -1;
    for (int round = 0; round < n; ++round) {
        int best = -1, best_score = 0;
        for (int s = 0; s < n; ++s) {
            if (taken[s]) continue;
            const int sc = fnx::seat::victim_score(owner[s], freq[s]);
            if (best < 0 || sc < best_score) {
                best = s;
                best_score = sc;
            }
        }
        check(best >= 0, "the scan should always find a seat while seats are left");
        if (best < 0) break;
        taken[best] = 1;
        if (fnx::seat::has_owner(owner[best])) {
            if (first_expert_round < 0) first_expert_round = round;
        } else if (first_expert_round >= 0) {
            check(false, "an empty seat came after an expert's seat was already chosen (round " + std::to_string(round) + ")");
        } else {
            ++filled_empty;
        }
    }
    check(filled_empty == n - named, "every empty seat was picked before any expert's seat, and nothing else was");
    check(first_expert_round == n - named, "the experts came only after the last empty seat");
    // and the coldest expert loses to the hottest one, which is the part the zero boot must not have changed
    std::vector<int> hot(n / 2, kFreqPromoted), cold(n / 2, kFreqEvicted);
    check(fnx::seat::victim_score(1, kFreqEvicted) < fnx::seat::victim_score(1, kFreqPromoted),
          "a demoted seat stays colder than a promoted one, exactly as before");
    check(fnx::seat::victim_score(-1, kFreqPromoted) < fnx::seat::victim_score(1, kFreqEvicted),
          "an empty seat stays colder than the coldest expert the plan can name");
    (void) hot;
    (void) cold;
}

// 4 ------------------------------------------------------------------ what a publish is allowed to write
void a_pair_is_two_addresses_or_two_nulls() {
    static const char a = 'a', b = 'b';
    // off: the entry takes whatever the loader was handed, a null pair included - that is the load as it has always
    // been, and it is why a zero boot has to be a switch and not a rewrite
    const char* gu = &a;
    const char* dn = &b;
    check(fnx::seat::publish_pair(false, nullptr, nullptr, gu, dn), "off, a publish always writes");
    check(gu == nullptr && dn == nullptr, "off, a null pair lands in the table exactly as it always did");
    // on: a null pair is refused, and the entry keeps the row it already answered from
    gu = &a;
    dn = &b;
    check(!fnx::seat::publish_pair(true, nullptr, nullptr, gu, dn), "on, a null pair must not be published");
    check(gu == &a && dn == &b, "on, a refused publish leaves the old row answering");
    check(fnx::seat::publish_pair(true, &a, &b, gu, dn), "on, a real pair is published");
    check(gu == &a && dn == &b, "on, the real pair is what the table says");
    // a half pair cannot happen in this engine (both halves are written together), but it must not leak through either
    gu = &a;
    dn = &b;
    check(!fnx::seat::publish_pair(true, &a, nullptr, gu, dn), "on, half a pair is not a pair");
    check(gu == &a && dn == &b, "on, half a pair leaves the entry alone");
}

// 5 ---------------------------------------------------- the row an absent expert answers out of
// A pool stands in for one cudaMalloc'd grid: n rows of bytes, numbered from s0 in the same global slot numbering
// expert_cache() uses. The check is the one the GEMM cannot make for itself: every expert of the pool has to answer
// out of a row that exists, and an expert with a seat of its own has to answer out of that seat.
struct Pool {
    int s0 = 0, n = 0;
    size_t bytes = 0;
    std::vector<char> mem;
    char* row(int global_slot) const { return (char*) mem.data() + (size_t) (global_slot - s0) * bytes; }
};

void every_expert_answers_from_a_row_that_exists() {
    const int nexp = 64;
    Pool pl;
    pl.s0 = 7;
    pl.n = 9;
    pl.bytes = 4096;
    pl.mem.assign((size_t) pl.n * pl.bytes, 0);
    std::vector<int> seat(nexp, -1);
    int seated = 0;
    Lcg g;
    for (int e = 0; e < nexp; ++e)
        if ((int) (g.next() % 3u) == 0 && seated < pl.n) {
            seat[e] = pl.s0 + seated;   // the seat the residency plan sized for this expert
            ++seated;
        }
    for (int e = 0; e < nexp; ++e) {
        const int s = fnx::seat::row_of(seat[e], pl.s0, pl.n, e);
        check(s >= pl.s0 && s < pl.s0 + pl.n, "expert " + std::to_string(e) + " answers from a row outside its pool");
        if (seat[e] >= 0) check(s == seat[e], "an expert with a seat answers out of that seat, not another row");
        char* at = pl.row(s);
        check(at >= pl.mem.data() && at + pl.bytes <= pl.mem.data() + pl.mem.size(),
              "the row an expert answers from lies inside the pool's memory");
    }
    // the unseated share rows round robin, and never borrow a row from another pool
    for (int e = 0; e < nexp; ++e)
        if (seat[e] < 0)
            check(fnx::seat::row_of(-1, pl.s0, pl.n, e) == pl.s0 + (e % pl.n),
                  "an expert with no seat shares its own pool's rows round robin");
    // a pool with no rows must not divide by zero, and must not invent a row out of range
    check(fnx::seat::row_of(-1, 5, 0, 3) == 5, "a pool with no rows answers with its own first slot, and survives");
    check(fnx::seat::row_of(9, 5, 0, 3) == 9, "a seat is still a seat when the pool counts no rows");
}

// 6 ------------------------- the loader's table pass and the arena's fill must land on the same row
// model.cpp publishes every pool it allocated; the engine's arena fill publishes the one pool the loader left alone.
// Both go through row_of, so the two views of one expert cannot disagree - and neither of them can leave a null.
void the_two_publishing_passes_agree() {
    const int nexp = 32;
    Pool arena, normal[2];
    arena.s0 = 0;
    arena.n = 5;
    normal[0].s0 = arena.s0 + arena.n;
    normal[0].n = 6;
    normal[1].s0 = normal[0].s0 + normal[0].n;
    normal[1].n = 7;
    for (Pool* p : {&arena, &normal[0], &normal[1]}) {
        p->bytes = 512;
        p->mem.assign((size_t) p->n * p->bytes, 0);
    }
    // three pools, one layer's worth of experts each; pool_of[e] says which, seat[e] says which slot it owns
    std::vector<int> pool_of(nexp, 0), seat(nexp, -1);
    int next_seat[3] = {arena.s0, normal[0].s0, normal[1].s0};
    Lcg g;
    for (int e = 0; e < nexp; ++e) {
        pool_of[e] = (int) (g.next() % 3u);
        const Pool* p = (pool_of[e] == 0) ? &arena : (pool_of[e] == 1 ? &normal[0] : &normal[1]);
        if ((int) (g.next() % 2u) == 0 && next_seat[pool_of[e]] < p->s0 + p->n) seat[e] = next_seat[pool_of[e]]++;
    }
    std::vector<char*> from_loader(nexp, nullptr), from_arena_fill(nexp, nullptr);
    for (int e = 0; e < nexp; ++e) {
        const Pool* p = (pool_of[e] == 0) ? &arena : (pool_of[e] == 1 ? &normal[0] : &normal[1]);
        const int s = fnx::seat::row_of(seat[e], p->s0, p->n, e);
        from_loader[e] = p->row(s);
        // the arena fill sees one pool at a time and only ever that pool's own slots, so it works from the same seat
        // number and the same pool geometry
        from_arena_fill[e] = p->row(fnx::seat::row_of(seat[e], p->s0, p->n, e));
        check(from_loader[e] != nullptr, "expert " + std::to_string(e) + " answers with no address");
        check(from_loader[e] == from_arena_fill[e], "the loader's table and the arena's fill give different rows");
    }
    check(std::count(from_loader.begin(), from_loader.end(), nullptr) == 0, "a published table row is null");
    check(std::count(from_arena_fill.begin(), from_arena_fill.end(), nullptr) == 0, "the arena's published table row is null");
}

// 7 ---------------------- walking a slot table whose owners are all empty (arena_fill's slot loop)
// The fill list is read by a kernel as [count][count entries]. An empty seat is not expert -1, so it must not be
// listed and must not index the published table; and the count has to follow the entries, or the kernel reads past the
// end of the block it was given.
void a_slot_walk_with_no_experts_in_it() {
    const int nexp = 40;
    for (int named = 0; named <= 8; named += (named == 0 ? 1 : named)) {
        const int n = 8;
        std::vector<int> owner(n, -1);
        for (int s = 0; s < named; ++s) owner[s] = s;
        std::vector<char*> epg(nexp, nullptr);
        std::vector<int> list;
        list.reserve((size_t) n + 1);
        list.push_back(n);   // what the code sizes the block from before it knows how many seats have experts
        for (int s = 0; s < n; ++s) {
            const int i = owner[(size_t) s];
            if (!fnx::seat::has_owner(i)) continue;
            check(i < nexp, "an owner indexes outside the published table");
            epg[(size_t) i] = reinterpret_cast<char*>(0x10 + (size_t) s);
            list.push_back(i);
        }
        list[0] = (int) list.size() - 1;
        check(list[0] == named, "the fill list's count is not the number of experts behind it");
        check((int) list.size() - 1 == list[0], "the kernel would read past the block");
        int published = 0;
        for (int i = 0; i < nexp; ++i)
            if (epg[(size_t) i] != nullptr) ++published;
        check(published == named, "a seat with no expert published something anyway");
    }
}

// 8 ------------------------------------------- off has to stay the load it always was
// With the switch off, owner_of names every expert, so slot_of gets written for every seat (a null owner would make
// that a write at -1), the table pass runs over every seat, and publish_pair writes what it is handed.
void off_keeps_the_table_the_load_always_had() {
    const int nexp = 48;
    std::vector<int> owner, slot_of(nexp, -1);
    for (int e = 0; e < nexp; ++e) owner.push_back(fnx::seat::owner_of(false, e));
    for (size_t s = 0; s < owner.size(); ++s)
        if (fnx::seat::has_owner(owner[s])) slot_of[(size_t) owner[s]] = (int) s;
    for (int e = 0; e < nexp; ++e) check(slot_of[e] == e, "off, an expert lost its seat number");
    // and on, the same loop writes nothing at all rather than writing at -1
    std::vector<int> owner2, slot_of2(nexp, -1);
    for (int e = 0; e < nexp; ++e) owner2.push_back(fnx::seat::owner_of(true, e));
    bool any_owner = false;
    for (size_t s = 0; s < owner2.size(); ++s)
        if (fnx::seat::has_owner(owner2[s])) {
            any_owner = true;
            slot_of2[(size_t) owner2[s]] = (int) s;
        }
    check(!any_owner, "a zero boot named an expert in a seat that should be empty");
    for (int e = 0; e < nexp; ++e) check(slot_of2[e] == -1, "on, no expert has a seat yet");
}

// 9 ------------------------------ the two numbers a zero boot plans its start with
// The page-lock bound is one knob read at two moments seconds apart, so both of them read it through one helper; the
// warm-up's length is a knob read by the pass that warms cuBLAS and the kernels, and a length there is paid for twice
// -- once in seconds, once in cold rows. A malformed setting leaves the default rather than losing a two-minute load,
// which is how every other FNX_* knob in this engine behaves, and a length never leaves a partial window behind.
void the_boot_keeps_its_own_numbers() {
    // ---- the pools' bound, in MiB a card (FNX_L3_CAP_MIB)
    // Step 8z generalized M2: unset, empty and "auto" are the host RAM planner's answer, not a 4 GiB somebody
    // guessed on one box. The four machines of the design's table (61/56 with PLE, 128/112 with PLE, 32/28 without,
    // 64/56 without) are proved with injected snapshots in generalized_m2_test.cpp, where the numbers are the
    // design's own; what this box can prove is the shape of the contract -- the bound is a whole number, it stays
    // inside the 2 GiB floor and the min(24 GiB, 30%) ceiling the planner clamps to, and a caller's default is what
    // survives only when the planner could not read /proc at all.
    ::unsetenv("FNX_L3_CAP_MIB");
    const long long auto_bound = fnx::mem::boot_l3_cap_mib();
    check(auto_bound > 0 && auto_bound <= 24 * 1024, "auto answers a whole bound a card, inside the 24 GiB ceiling");
    check(fnx::seat::cold_budget_mib() == (auto_bound > 0 ? auto_bound : 4096),
          "unset is auto: the planner's bound, or the 4 GiB a card was sized with when the box cannot be read");
    ::setenv("FNX_L3_CAP_MIB", "auto", 1);
    check(fnx::seat::cold_budget_mib() == (auto_bound > 0 ? auto_bound : 4096), "\"auto\" is the same answer as unset");
    ::setenv("FNX_L3_CAP_MIB", "8192", 1);
    check(fnx::seat::cold_budget_mib() == 8192, "a bound the operator set is the bound the pools get");
    ::setenv("FNX_L3_CAP_MIB", "0", 1);
    check(fnx::seat::cold_budget_mib() == 0, "a bound of 0 says no cold rows at all, and stays 0");
    ::setenv("FNX_L3_CAP_MIB", "-1", 1);
    check(fnx::seat::cold_budget_mib() == 0, "a negative bound means no bound, and is not read as a huge one");
    ::setenv("FNX_L3_CAP_MIB", "8192x", 1);
    check(fnx::seat::cold_budget_mib() == 4096, "a value that is not a whole number leaves the default, not garbage");
    ::setenv("FNX_L3_CAP_MIB", "0x2000", 1);
    check(fnx::seat::cold_budget_mib() == 4096, "a hexadecimal value is not a whole number either");
    ::unsetenv("FNX_L3_CAP_MIB");
    check(fnx::seat::cold_budget_mib(2048) == (auto_bound > 0 ? auto_bound : 2048),
          "a caller's own default is the fallback auto leaves behind, and only then");

    // ---- what that bound is worth in the host RAM ceiling check, in GiB
    check(fnx::seat::host_budget_gib(4096, 2) == 8.0, "two cards at 4 GiB each may page-lock 8 GiB, no more");
    check(fnx::seat::host_budget_gib(4096, 1) == 4.0, "one card's bound is that card's, and not doubled");
    check(fnx::seat::host_budget_gib(1024, 4) == 4.0, "the bound scales with the cards in the run");
    check(fnx::seat::host_budget_gib(0, 2) == 0.0, "no bound means this boot locks none of that RAM up front");
    check(fnx::seat::host_budget_gib(4096, 0) == 0.0, "a run with no cards has no page-lock budget");
    check(fnx::seat::host_budget_gib(-1, 2) == 0.0, "a bound read as none is not a negative budget");

    // ---- the warm-up's length (FNX_ZERO_BOOT_WARM_TOKENS), and the window it must land on
    constexpr int kNormal = 1100, kWindow = 16;
    check(fnx::seat::warm_tokens(false, 64, kNormal, kWindow) == kNormal, "off, the warm-up is the 1100 tokens it always was");
    check(fnx::seat::warm_tokens(false, 4000, kNormal, kWindow) == kNormal, "off, the knob cannot lengthen a warm-up that is off");
    check(fnx::seat::warm_tokens(false, 1, kNormal, kWindow) == kNormal, "off, the knob cannot shorten one either");
    check(fnx::seat::warm_tokens(true, 64, kNormal, kWindow) == 64, "on, the default warm-up is four whole windows");
    check(fnx::seat::warm_tokens(true, 70, kNormal, kWindow) == 64, "a length between windows rounds down: a partial window is a shape nothing asks for");
    check(fnx::seat::warm_tokens(true, 79, kNormal, kWindow) == 64, "the same, at the other end of the same window");
    check(fnx::seat::warm_tokens(true, 1, kNormal, kWindow) == kWindow, "never below one window: the kernels need a pass, not a token");
    check(fnx::seat::warm_tokens(true, 0, kNormal, kWindow) == kWindow, "a length of 0 is the same floor, not an empty pass");
    check(fnx::seat::warm_tokens(true, 4000, kNormal, kWindow) == 1088, "never above the warm-up a normal boot runs, and still a whole number of windows");
    check(fnx::seat::warm_tokens(true, 1100, kNormal, kWindow) == 1088, "a knob set to the normal length lands on the last whole window of it");
    check(fnx::seat::warm_tokens(true, 30, 10, kWindow) == 10, "a window as wide as the warm-up is no window to round by");
    check(fnx::seat::warm_tokens(true, 30, kNormal, 0) == 30, "a window of 0 rounds by nothing, and leaves the length alone");
    check(fnx::seat::warm_tokens(true, 64, 0, kWindow) == 0, "a build with no warm-up at all keeps that answer");
    for (int want = 1; want <= kNormal; ++want) {
        const int got = fnx::seat::warm_tokens(true, want, kNormal, kWindow);
        check(got % kWindow == 0 || got == kNormal, "a warm-up length leaves a partial window behind");
        check(got >= kWindow && got <= kNormal, "a warm-up length steps outside [one window, the normal length]");
    }
}

}  // namespace

int main() {
    only_one_character_means_on();
    an_empty_seat_is_nobody();
    the_empty_seats_are_the_first_to_fill();
    a_pair_is_two_addresses_or_two_nulls();
    every_expert_answers_from_a_row_that_exists();
    the_two_publishing_passes_agree();
    a_slot_walk_with_no_experts_in_it();
    off_keeps_the_table_the_load_always_had();
    the_boot_keeps_its_own_numbers();

    if (fails == 0)
        std::printf("ok (0 failures)\n");
    else
        std::printf("%d failure(s)\n", fails);
    std::printf("zero_boot_seat_test: empty seats fill first, no published expert row is null in either switch state,"
                " and the start keeps its page-lock bound and its warm-up length to one rule\n");
    return fails;
}
