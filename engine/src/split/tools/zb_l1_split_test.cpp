//  FNX_ZERO_BOOT's two cheap tiers have to hold different experts, and the split is decided before a byte is read
//  (src/l2_fill_order.hpp, src/l2_offload.cu's idle refill, src/l2_pf.cu's plan).
//
//  A zero boot seats nothing anywhere, so two background passes fill it: the cards' own expert cache (L1, one slot
//  per pool's quota per card) and the tier's arena (L2, packed hottest first from offset 0). k_zb1 ran both and each
//  filled itself from the top of the profile's hot order, so the tier's 2,672 seats landed entirely inside the rows
//  the cards were seating anyway: 5.25 GiB of the tier bought nothing, the band it exists to hold was nowhere, and
//  the same request that ran at 81.6 tok/s with every expert loaded ran at 17.4. The prompt pass made the other half
//  of the same mistake -- l2_pf streamed 43.57 GiB of a 48.69 GiB model while the two cards were already sitting on
//  21.22 GiB of it, because plan() never looked at a card's slots at all (l2_pf.cu had no slot_of reference).
//
//  Both halves are arithmetic on tables the desk can build, so this test is what guards them:
//
//    1. mark_l1_owned() spends each pool's quota in the hot order and owns exactly that pool's hottest rows -- the
//       same set the loader seats a VRAM cache with (model.hpp:95-99) -- and leaves every other rank unmarked.
//    2. a tier filling its seats through that map, in the same hot order, never overlaps the cards and covers the
//       ranks straight below them; without the map it overlaps every seat it has, which is k_zb1.
//    3. the map does not move when a seat is already held, an unseated pool or a layer with no pool owns nothing, and
//       a quota wider than its pool owns that pool whole.
//    4. held_by_every_card() answers for a row only when every card's mirror holds it; a missing mirror, a -1, no
//       list at all and no cards all answer no, so nothing is excluded on a part of the model the caller cannot see.
//    5. the page drain's floor, at the new default of 4 GiB, keeps the streamed pages while the cgroup still has
//       room (k_zb1's 340 GiB of re-reads) and hands them back when it presses (j_zb1's 8.18 GiB of swap).
//    6. a graduation's organs (src/l2_naturalize.hpp's ledger) take a seat in the cards' band, cost exactly one
//       seat each, never a second one for a row the cut already seated, and leave the row they displaced to the
//       tier -- so cards plus tier cover the same ranks as they did without the ledger.
//
//  Nothing here reaches a GPU.
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#include <algorithm>

#include "../src/l2_fill_order.hpp"
#include "../src/zero_boot.hpp"

static int fails = 0;
static int marked = 0;
static void verdict(const std::string& name) {
    std::printf("%s: %s\n", name.c_str(), fails > marked ? "FAIL" : "ok");
    marked = fails;
}
static void check(bool ok, const std::string& m) {
    if (!ok) {
        std::printf("FAIL: %s\n", m.c_str());
        ++fails;
    }
}

namespace {

// A model in four pools' worth of shapes: 4 layers of 16 experts, layers 0 and 1 small (pool 0), layers 2 and 3 wide
// (pool 1), plus a layer nobody pools. The hot order is written by hand so a case can name the rank it expects.
constexpr size_t kPerLayer = 16;
constexpr size_t kLayers = 4;
constexpr size_t kN = kPerLayer * kLayers;

// hottest first: rank 0 is layer 3 expert 15, and each layer walks down from its last expert
std::vector<int> hot_order() {
    std::vector<int> o;
    o.reserve(kN);
    for (int l = (int) kLayers - 1; l >= 0; --l)
        for (int e = (int) kPerLayer - 1; e >= 0; --e) o.push_back(l * (int) kPerLayer + e);
    return o;
}

int pool_of_layer(int l) { return l >= 2 ? 1 : 0; }

std::vector<int> pool_table() {
    std::vector<int> p(kLayers);
    for (size_t l = 0; l < kLayers; ++l) p[l] = pool_of_layer((int) l);
    return p;
}

// ---------------------------------------------------------------- 1. who owns what, before a byte is read
void t1_the_split_is_decided_at_load() {
    const std::vector<int> order = hot_order();
    const std::vector<int> pool_of = pool_table();
    const int seats[2] = {6, 10};   // pool 0 holds 6 slots, pool 1 holds 10
    std::vector<int> left(2, 0);
    std::vector<unsigned char> owned(kN, 0);

    const size_t got = fnx::l2fill::mark_l1_owned(order.data(), kN, kPerLayer, pool_of.data(), seats, 2, left.data(),
                                                  owned.data(), kN);
    // 32 rows live in each pool (two layers apiece), so a 6 + 10 quota spends itself exactly and owns 16 of 64
    check(got == 16, "1: the marked count is not what the two quotas can seat");
    check(left[0] == 0 && left[1] == 0, "1: a quota that fitted its pool came back with seats to spare");

    // the owned rows are each pool's hottest ranks, and no other row is owned
    int in_pool0 = 0, in_pool1 = 0;
    for (size_t k = 0; k < kN; ++k) {
        const int i = order[k];
        const int p = pool_of[(size_t) i / kPerLayer];
        const bool want = (p == 0) ? (in_pool0 < seats[0]) : (in_pool1 < seats[1]);
        if (p == 0) ++in_pool0; else ++in_pool1;
        check(owned[(size_t) i] == (want ? 1 : 0), "1: a rank the pool can seat is not owned, or one it cannot is");
    }
    check(in_pool0 == 32 && in_pool1 == 32, "1: the walk did not visit every row of both pools");
    verdict("the cards own their pools' hottest rows, and only those");

    // a rank the cards own is the same row for both cards: a tier that seats it again holds the same bytes twice
    for (size_t i = 0; i < kN; ++i)
        if (owned[i]) check(pool_of[i / kPerLayer] >= 0, "1: a row with no pool was marked as the cards' own");
    verdict("every owned row belongs to a pool the cards can seat");

    // guards: nothing the caller cannot describe owns anything, and the table is left for the caller to clear
    std::vector<unsigned char> blank(kN, 0);
    check(fnx::l2fill::mark_l1_owned(nullptr, kN, kPerLayer, pool_of.data(), seats, 2, left.data(), blank.data(), kN) == 0,
          "1: no order still marked owners");
    check(fnx::l2fill::mark_l1_owned(order.data(), kN, kPerLayer, nullptr, seats, 2, left.data(), blank.data(), kN) == 0,
          "1: no pool table still marked owners");
    check(fnx::l2fill::mark_l1_owned(order.data(), kN, kPerLayer, pool_of.data(), nullptr, 2, left.data(), blank.data(), kN) == 0,
          "1: no seat counts still marked owners");
    check(fnx::l2fill::mark_l1_owned(order.data(), kN, kPerLayer, pool_of.data(), seats, 2, nullptr, blank.data(), kN) == 0,
          "1: no scratch still marked owners");
    check(fnx::l2fill::mark_l1_owned(order.data(), kN, kPerLayer, pool_of.data(), seats, 0, left.data(), blank.data(), kN) == 0,
          "1: a model with no pools marked owners");
    check(fnx::l2fill::mark_l1_owned(order.data(), kN + 1, kPerLayer, pool_of.data(), seats, 2, left.data(), blank.data(), kN + 1) == 0,
          "1: a row count that is not a whole number of layers was accepted");
    check(fnx::l2fill::mark_l1_owned(order.data(), kN, kPerLayer, pool_of.data(), seats, 2, left.data(), blank.data(), kN - 1) == 0,
          "1: a table too short for the model was accepted");
    bool none = true;
    for (size_t i = 0; i < kN; ++i) none = none && !blank[i];
    check(none, "1: a refused call still wrote into the table");
    verdict("an input that cannot describe a model answers nothing");

    // a layer nobody pools, and a pool with no slots: nobody seats those rows, so the tier may have all of them
    std::vector<int> lonely = pool_table();
    lonely[3] = -1;
    std::vector<unsigned char> o2(kN, 0);
    const int wide[2] = {0, 0};
    check(fnx::l2fill::mark_l1_owned(order.data(), kN, kPerLayer, lonely.data(), wide, 2, left.data(), o2.data(), kN) == 0,
          "1: a model with no seats anywhere still marked owners");
    const int one_pool[2] = {0, 4};
    std::vector<unsigned char> o3(kN, 0);
    const size_t got3 =
        fnx::l2fill::mark_l1_owned(order.data(), kN, kPerLayer, lonely.data(), one_pool, 2, left.data(), o3.data(), kN);
    // layer 3 has no pool, so pool 1's 4 slots go to layer 2's hottest four rows and nobody owns layer 3 at all
    check(got3 == 4, "1: a quota outside its pooled layers was still spent");
    check(o3[2 * kPerLayer + 15] && o3[2 * kPerLayer + 14] && o3[2 * kPerLayer + 13] && o3[2 * kPerLayer + 12],
          "1: the four slots did not go to the hottest rows of the pooled layer that has one");
    for (size_t e = 0; e < kPerLayer; ++e) check(!o3[3 * kPerLayer + e], "1: a layer with no pool was marked as owned");
    verdict("a pool with no slots, and a layer with no pool, own nothing");

    // a quota wider than its pool owns that pool whole and leaves the rest of the quota alone
    const int over[2] = {99, 99};
    std::vector<unsigned char> o4(kN, 0);
    const size_t got4 =
        fnx::l2fill::mark_l1_owned(order.data(), kN, kPerLayer, pool_of.data(), over, 2, left.data(), o4.data(), kN);
    check(got4 == kN, "1: a quota wider than the model did not own the model");
    check(left[0] == 99 - 32 && left[1] == 99 - 32, "1: the seats a wide pool could not use were spent anyway");
    verdict("a quota wider than its pool owns that pool and no more");
}

// ---------------------------------------------------------------- 2. the tier fills the band below the cards
void t2_the_tier_never_seats_a_row_the_cards_answer() {
    const std::vector<int> order = hot_order();
    const std::vector<int> pool_of = pool_table();
    const int seats[2] = {6, 10};
    std::vector<int> left(2, 0);
    std::vector<unsigned char> owned(kN, 0);
    fnx::l2fill::mark_l1_owned(order.data(), kN, kPerLayer, pool_of.data(), seats, 2, left.data(), owned.data(), kN);

    // the arena's pick loop (l2_offload.cu: the hot order, a row the arena already holds, a layer it cannot cut, and
    // the cards' rows left out) laid down 6 rows
    std::vector<long long> at(kN, -1);
    std::vector<int> picked, picked_without_the_map;
    size_t scan = 0;
    while (picked.size() < 6 && scan < order.size()) {
        const int cand = order[scan++];
        if (at[(size_t) cand] >= 0) continue;
        if (!owned.empty() && owned[(size_t) cand]) continue;
        at[(size_t) cand] = (long long) picked.size() * 1000;
        picked.push_back(cand);
    }
    scan = 0;
    std::vector<long long> at_old(kN, -1);
    while (picked_without_the_map.size() < 6 && scan < order.size()) {
        const int cand = order[scan++];
        if (at_old[(size_t) cand] >= 0) continue;
        at_old[(size_t) cand] = (long long) picked_without_the_map.size() * 1000;
        picked_without_the_map.push_back(cand);
    }

    check(picked.size() == 6, "2: the tier did not fill the seats it was asked for");
    for (size_t k = 0; k < picked.size(); ++k)
        check(!owned[(size_t) picked[k]], "2: the tier seated a row the cards answer from their own slot");
    // k_zb1: without the map the tier's first six ranks are the model's six hottest, every one of them the cards'
    for (size_t k = 0; k < picked_without_the_map.size(); ++k)
        check(owned[(size_t) picked_without_the_map[k]], "2: the k_zb1 shape (overlap with the cards) is not repeating");

    // and the six it did take are the six ranks below the cards' band, hottest first
    std::vector<int> want;
    for (size_t k = 0; k < order.size() && want.size() < 6; ++k)
        if (!owned[(size_t) order[k]]) want.push_back(order[k]);
    check(want.size() == 6, "2: the model has no overflow band to fill");
    for (size_t k = 0; k < want.size(); ++k) check(picked[k] == want[k], "2: the tier did not take the next hottest rows");
    verdict("the tier fills the band below the cards, and the cards' rows are never taken twice");

    // a row the arena already holds is skipped before the map is consulted, and a layer it cannot cut is left alone:
    // the map only removes candidates, it never seats one the loop would have passed
    at[picked[0]] = -1;   // the row went away (a demote parked it); the seat is free again
    std::vector<long long> at2 = at;
    std::vector<int> again;
    scan = 0;
    while (again.size() < 6 && scan < order.size()) {
        const int cand = order[scan++];
        if (at2[(size_t) cand] >= 0) continue;
        if (cand / (int) kPerLayer == 1) continue;   // a layer this run cannot cut out of the file
        if (!owned.empty() && owned[(size_t) cand]) continue;
        again.push_back(cand);
    }
    for (size_t k = 0; k < again.size(); ++k)
        check(again[k] / (int) kPerLayer != 1, "2: a layer with no file row was still seated");
    check(again.size() == 6, "2: skipping a layer did not still fill the seats from the rows that can be cut");
    verdict("the map only narrows the candidates the arena could already take");
}

// ---------------------------------------------------------------- 3. does every card hold this row
void t3_only_a_row_every_card_holds_is_left_out() {
    std::vector<int> a(kN, -1), b(kN, -1);
    const int* mirrors[2] = {a.data(), b.data()};
    for (size_t i = 0; i < kN; ++i) {
        check(!fnx::l2fill::held_by_every_card(mirrors, 2, i), "3: an empty cache answered a row");
        a[i] = (int) i;
        check(!fnx::l2fill::held_by_every_card(mirrors, 2, i), "3: one card holding a row is half a pair");
        b[i] = (int) i;
        check(fnx::l2fill::held_by_every_card(mirrors, 2, i), "3: both cards holding a row answered no");
    }
    a[3] = -1;
    check(!fnx::l2fill::held_by_every_card(mirrors, 2, 3), "3: an evicted row was still excluded");
    b[3] = -1;
    check(!fnx::l2fill::held_by_every_card(mirrors, 2, 3), "3: neither card holds it and it was still excluded");

    const int* one_missing[2] = {a.data(), nullptr};
    check(!fnx::l2fill::held_by_every_card(one_missing, 2, 0), "3: a card with no mirror excluded a row anyway");
    const int* no_list[2] = {nullptr, nullptr};
    check(!fnx::l2fill::held_by_every_card(no_list, 2, 0), "3: a list of nulls excluded a row anyway");
    check(!fnx::l2fill::held_by_every_card(nullptr, 2, 0), "3: no list at all excluded a row");
    check(!fnx::l2fill::held_by_every_card(mirrors, 0, 0), "3: no cards excluded a row");
    verdict("a row leaves the streamed set only when every card can answer it");
}

// ---------------------------------------------------------------- 4. the page drain, at its new default
void t4_the_floor_keeps_pages_it_has_no_reason_to_drop() {
    constexpr long long GiB = 1024LL * 1024LL;
    const long long limit = 56 * GiB;   // the launcher's app scope, as measured on the run's own cgroup
    if (!std::getenv("FNX_ZB_DRAIN_FLOOR_MIB")) {
        const long long floor_kib = fnx::seat::drain_floor_kib();
        check(floor_kib == 4096 * 1024, "4: the default floor is not 4 GiB");

        // k_zb1: 40.6 GiB resident, 2.55 GiB in swap, and some 13 GiB of the cgroup still free. The old no-floor
        // behaviour dropped every page the pass streamed and read the model seven times over one prompt.
        const long long room = fnx::seat::pressure_kib(33 * GiB, fnx::seat::cgroup_headroom_kib(limit, 47 * GiB));
        check(room == 9 * GiB, "4: the narrower of the two readings is not what the cgroup still has");
        check(!fnx::seat::want_drain(room, floor_kib), "4: 9 GiB of room under a 4 GiB floor still threw its pages away");

        // j_zb1: MemAvailable called the box 32 GiB free the whole way to 8.18 GiB of swap. Under the same floor the
        // cgroup half is what fires, once the scope is down to its last 2 GiB.
        const long long tight = fnx::seat::pressure_kib(32 * GiB, fnx::seat::cgroup_headroom_kib(limit, 54 * GiB));
        check(tight == 2 * GiB, "4: a cgroup at its edge did not narrow the reading");
        check(fnx::seat::want_drain(tight, floor_kib), "4: 2 GiB of room under a 4 GiB floor kept its pages");

        // a box that puts the engine in a scope with no limit answers with MemAvailable alone, and nothing else
        check(fnx::seat::cgroup_headroom_kib(-1, 47 * GiB) == -1, "4: a scope with no limit named a number");
        check(fnx::seat::pressure_kib(30 * GiB, -1) == 30 * GiB, "4: an unnamed cgroup hid the host's own figure");
        check(!fnx::seat::want_drain(fnx::seat::pressure_kib(30 * GiB, -1), floor_kib),
              "4: a host with room and no cgroup threw its pages away");
        // and neither named: keep the pages, exactly as before anyone measured
        check(!fnx::seat::want_drain(fnx::seat::pressure_kib(-1, -1), floor_kib), "4: nothing named advised a hand-back");
        verdict("the default floor keeps pages while the run has room and drops them when it does not");
    }

    // 0 is still the knob's "no gate at all", whatever the default is
    check(fnx::seat::want_drain(1LL << 40, 0), "4: a floor of 0 no longer hands back everything");
    check(fnx::seat::want_drain(-1, 0), "4: a floor of 0 no longer hands back an unnamed room");
    verdict("the knob can still name no gate, and means it");
}

// ---------------------------------------------------------------- 5. a graduation's organs, and what a seat costs
void t5_a_graduations_organs_cost_one_seat_each() {
    const std::vector<int> order = hot_order();
    const std::vector<int> pool_of = pool_table();
    const int seats[2] = {6, 10};
    std::vector<int> left(2, 0);

    // one place to ask, so a case cannot forget to clear the table it is about to read
    auto mark = [&](const std::vector<int>& pools, const int* cap, std::vector<unsigned char>& table,
                    const unsigned char* ledger) {
        std::fill(table.begin(), table.end(), 0);
        return fnx::l2fill::mark_l1_owned(order.data(), kN, kPerLayer, pools.data(), cap, 2, left.data(),
                                          table.data(), kN, ledger);
    };

    // the hot cut on its own, written down so the cases below can name the row each one moves: pool 0's band is
    // rows 26..31 (its layers' six hottest), pool 1's is 54..63, and 20 sits just below the cut
    std::vector<unsigned char> plain(kN, 0);
    const size_t plain_n = mark(pool_of, seats, plain, nullptr);
    check(plain_n == 16, "5: the plain hot cut no longer owns what its two quotas seat");
    for (int e = 26; e <= 31; ++e) check(plain[(size_t) e] == 1, "5: pool 0's six hottest rows are not its band");
    check(plain[20] == 0, "5: a row below pool 0's cut was already owned");
    verdict("the hot cut on its own is the table the ledger has to move");

    // no ledger, and a ledger that names nobody: the same table, so the switch being off is the cut alone
    std::vector<unsigned char> none(kN, 0), empty_ledger_table(kN, 0), nobody(kN, 0);
    const size_t none_n = mark(pool_of, seats, none, nullptr);
    const size_t empty_n = mark(pool_of, seats, empty_ledger_table, nobody.data());
    check(none_n == plain_n && empty_n == plain_n, "5: a ledger that names nobody marked a different count");
    check(none == plain && empty_ledger_table == plain, "5: a ledger that names nobody marked different rows");
    verdict("an off switch, and an empty ledger, are the hot cut byte for byte");

    // an organ below the cut takes a seat and costs exactly one: the coldest row of that pool's band falls out,
    // and no other row moves at all
    std::vector<unsigned char> led(kN, 0), one(kN, 0);
    led[20] = 1;
    const size_t one_n = mark(pool_of, seats, one, led.data());
    check(one_n == plain_n, "5: an organ inside a pool's quota grew the marked total");
    check(one[20] == 1, "5: the ledger's organ did not get the seat it was granted");
    check(one[26] == 0, "5: the row the organ displaced stayed in the cards' band");
    for (int e = 27; e <= 31; ++e) check(one[(size_t) e] == 1, "5: the organ pushed out a row other than the coldest");
    bool only_two_moved = true;
    for (size_t i = 0; i < kN; ++i)
        if (i != 20 && i != 26 && one[i] != plain[i]) only_two_moved = false;
    check(only_two_moved, "5: the organ moved rows other than the one it took and the one it displaced");
    verdict("one organ costs one seat, and costs the coldest row of the band");

    // an organ the cut already seated spends no second seat, and moves nothing
    std::vector<unsigned char> hot_led(kN, 0), hot(kN, 0);
    hot_led[31] = 1;
    const size_t hot_n = mark(pool_of, seats, hot, hot_led.data());
    check(hot_n == plain_n, "5: an organ the hot cut seated spent a second seat");
    check(hot == plain, "5: an organ the cards already own moved another row");
    verdict("an organ inside the band is already seated and changes nothing");

    // a layer nobody pools, and a pool with no slots: an organ there takes nothing and moves nothing
    std::vector<int> lonely = pool_table();
    lonely[3] = -1;
    const int four[2] = {0, 4};
    std::vector<unsigned char> base(kN, 0);
    const size_t base_n = mark(lonely, four, base, nullptr);
    check(base_n == 4, "5: four seats in the only pooled layer did not seat four rows");
    std::vector<unsigned char> unpooled_led(kN, 0), unpooled(kN, 0);
    unpooled_led[3 * kPerLayer + 5] = 1;
    const size_t unpooled_n = mark(lonely, four, unpooled, unpooled_led.data());
    check(unpooled_n == base_n && unpooled == base, "5: an organ in a layer nobody pools took a seat anyway");
    std::vector<unsigned char> seatless_led(kN, 0), seatless(kN, 0);
    seatless_led[20] = 1;   // pool 0 holds no slots in this shape
    const size_t seatless_n = mark(pool_of, four, seatless, seatless_led.data());
    check(seatless_n == 4, "5: an organ in a pool with no slots still spent a seat");
    check(!seatless[20] && seatless[63] && seatless[62] && seatless[61] && seatless[60],
          "5: an organ with nowhere to sit moved the rows that did have somewhere");
    verdict("an organ with no pool, or no seats, is left to the tier as it should be");

    // more organs than seats: the hottest of them keeps the seat, whatever order the ledger was written in
    const int tight[2] = {1, 10};
    std::vector<unsigned char> two_led(kN, 0), tight_table(kN, 0);
    two_led[20] = 1;
    two_led[21] = 1;
    const size_t tight_n = mark(pool_of, tight, tight_table, two_led.data());
    check(tight_n == 11, "5: a ledger of two organs for one seat marked a number of seats neither quota has");
    check(tight_table[21] == 1 && tight_table[20] == 0, "5: the colder organ kept the seat the hotter one should");
    verdict("a short pool seats its ledger's hottest organ, and no more");

    // determinism: the same ledger, asked twice, is the same table -- a restart rebuilds the plan it had
    std::vector<unsigned char> again(kN, 0);
    const size_t again_n = mark(pool_of, seats, again, led.data());
    check(again_n == one_n && again == one, "5: the same ledger seated a different set the second time");
    verdict("the ledger's plan does not move between calls");

    // and the row the organ displaced is not lost: the tier, filling 32 seats through the same map in the same
    // hot order, takes it -- cards plus tier cover the same number of ranks as they did without the ledger
    auto fill_tier = [&](const std::vector<unsigned char>& owned, std::vector<unsigned char>& seated) {
        seated.assign(kN, 0);
        size_t placed = 0;
        for (size_t k = 0; k < order.size() && placed < 32; ++k) {
            const int cand = order[k];
            if (owned[(size_t) cand]) continue;
            seated[(size_t) cand] = 1;
            ++placed;
        }
    };
    std::vector<unsigned char> tier_plain(kN, 0), tier_one(kN, 0);
    fill_tier(plain, tier_plain);
    fill_tier(one, tier_one);
    check(tier_plain[20] == 1 && tier_plain[26] == 0,
          "5: without a ledger the tier does not hold the row the cut left it");
    check(tier_one[26] == 1 && tier_one[20] == 0, "5: the tier did not pick up the row the organ pushed out of L1");
    size_t cover_plain = 0, cover_one = 0;
    for (size_t i = 0; i < kN; ++i) {
        check(!(plain[i] && tier_plain[i]), "5: the tier seated a row the cards own, with a ledger off");
        check(!(one[i] && tier_one[i]), "5: the tier seated a row the cards own, with a ledger on");
        if (plain[i] || tier_plain[i]) ++cover_plain;
        if (one[i] || tier_one[i]) ++cover_one;
    }
    check(cover_plain == plain_n + 32 && cover_one == one_n + 32,
          "5: a ledger changed how much of the model the two tiers cover");
    verdict("the tier receives what the ledger pushed out, and cover does not move");
}

}  // namespace

int main() {
    t1_the_split_is_decided_at_load();
    t2_the_tier_never_seats_a_row_the_cards_answer();
    t3_only_a_row_every_card_holds_is_left_out();
    t4_the_floor_keeps_pages_it_has_no_reason_to_drop();
    t5_a_graduations_organs_cost_one_seat_each();
    std::printf("zb_l1_split_test: %d check(s) failed\n", fails);
    return fails ? 1 : 0;
}
