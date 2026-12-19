//  FNX_ZERO_BOOT's idle refill: which seats may be filled, and which experts fill them (src/zero_boot.hpp's seat
//  helpers, the same ones Engine::zero_hydrate calls).
//
//  A zero boot leaves every routed expert's seat present and its bytes absent, so the run starts answering cold
//  experts from the file one at a time. The idle refill is what converges that onto the normal steady state: after
//  the request loop has nothing to do, a capped handful of experts is seated, hottest first. Three rules decide that
//  and all three are graded here, because each one is a way a refill can silently do damage:
//
//    1. only at a quiet boundary, and only a cap at a time. A refill that runs while a request is in flight touches
//       tables and slots the request is reading; one that seats the whole tier at once holds the boundary far too
//       long. Off answers false, and a run without FNX_ZERO_BOOT keeps exactly the loop it always had.
//    2. only empty seats. A seat with an expert in it already has its bytes and a score of its own; taking it from
//       the expert that holds it would evict a row the plan chose. The empty seats are the ones the plan's own
//       victim scan reaches for first (seat::victim_score rates them below any freq), so the refill does not need an
//       eviction rule of its own -- it needs to not invent one.
//    3. hottest first, and stably. The order is the residency profile's (the same numbers expert-routes.bin was read
//       in), so the seats go to the experts most likely to fire next, and two experts the profile rates the same
//       keep the order the scan found them in -- which is what makes a tick reproducible run to run.
//    4. every pool, and every card. A model's layers sit in up to EC_POOLS pools, and j_zb1's refill looked at the
//       arena's pool alone: without FNX_ARENA that number is -1, so both cards were skipped and 0 seats filled.
//       seat::hydrate_windows now walks every pool, narrowing only the arena's to the window the engine lent back;
//       seat::hydrate_candidates lists what any one card still lacks, because with tensor parallelism half a pair
//       seated answers nothing and the pass cannot pair what it never saw.
//
//  CPU only: the slots are arrays, the scores are doubles, and nothing here needs a card in sight.
#include <cstdio>
#include <string>
#include <vector>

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

constexpr int kLayers = 3;
constexpr int kExperts = 8;
constexpr int kItems = kLayers * kExperts;
constexpr int kSlots = 12;

// the profile's heat: distinct per item, so an order is checkable and a tie has to be arranged on purpose
double heat(int item) {
    if (item == 3 || item == 17) return 7.5;   // one deliberate tie
    return (double) (kItems - item) * 1.5 + (item % 3) * 0.25;
}

}  // namespace

int main() {
    namespace seat = fnx::seat;

    // 1. when a tick may run at all
    {
        check(seat::may_hydrate(true, 24), "the boundary guard: a quiet tick with a cap was refused");
        check(!seat::may_hydrate(false, 24), "the boundary guard: a tick ran with a request in flight");
        check(!seat::may_hydrate(true, 0), "the boundary guard: a zero cap seats nothing yet ran");
        check(!seat::may_hydrate(false, 0), "the boundary guard: busy and capped still ran");
        check(!seat::may_hydrate(true, -8), "the boundary guard: a negative cap ran");
        verdict("a refill runs only at a quiet boundary and only with a cap");
    }

    // 2. which seats a tick may take
    {
        std::vector<int> owner(kSlots, seat::EMPTY);
        owner[1] = 40;
        owner[4] = 41;
        owner[9] = 42;   // three seats taken, nine left over
        const std::vector<int> all = seat::free_seats(owner.data(), kSlots, 100);
        check(all.size() == 9, "the seats: the wrong number of empty seats was found");
        for (size_t k = 0; k < all.size(); ++k) {
            check(owner[(size_t) all[k]] == seat::EMPTY, "the seats: a seat with an expert in it was offered");
            if (k) check(all[k] > all[k - 1], "the seats: they did not come out in slot order");
        }
        check(owner[1] == 40 && owner[4] == 41 && owner[9] == 42, "the seats: an occupied seat's expert moved");
        const std::vector<int> capped = seat::free_seats(owner.data(), kSlots, 4);
        check(capped.size() == 4, "the seats: the cap was not honoured");
        check(capped == std::vector<int>({0, 2, 3, 5}), "the seats: the first four empty seats are not these");
        check(seat::free_seats(nullptr, kSlots, 4).empty(), "the seats: no owner array still handed seats out");
        check(seat::free_seats(owner.data(), 1, 4).size() == 1, "the seats: a shorter window was read past itself");
        verdict("only empty seats are offered, in slot order and capped");
    }

    // 3. an empty seat is colder than any expert the plan is holding, so the existing scan fills these first
    {
        std::vector<int> owner(kSlots, seat::EMPTY);
        std::vector<int> freq((size_t) kSlots, 0);
        owner[0] = 7;   // the coldest expert the profile can hand back is still freq 0
        for (int s = 0; s < kSlots; ++s) freq[(size_t) s] = (s == 0) ? 0 : 4096;
        const int cold_seat = seat::victim_score(seat::EMPTY, 4096);
        const int warmest = seat::victim_score(owner[0], freq[0]);
        check(cold_seat < warmest, "the plan's order: an empty seat is not colder than the coldest expert");
        check(warmest == 0, "the plan's order: an owned seat does not answer with its own freq");
        verdict("the plan reaches for the empty seats before any warm row");
    }

    // 4. the order the experts are seated in
    {
        std::vector<int> items;
        for (int i = 0; i < kItems; ++i) items.push_back(i);
        std::vector<double> score((size_t) kItems);
        for (int i = 0; i < kItems; ++i) score[(size_t) i] = heat(i);
        const std::vector<int> before = items;
        seat::order_hot_first(items, score.data());
        for (size_t k = 1; k < items.size(); ++k)
            check(score[(size_t) items[k - 1]] >= score[(size_t) items[k]], "the order: a colder expert is seated first");
        // the tie is broken by the scan's own order, so a tick is reproducible
        const auto at = [&](int item) {
            for (size_t k = 0; k < items.size(); ++k)
                if (items[k] == item) return (int) k;
            return -1;
        };
        check(at(3) + 1 == at(17), "the order: two experts with the same heat were seated in scan order");
        check(items != before, "the order: the sort did nothing at all");
        std::vector<int> again = before;
        seat::order_hot_first(again, nullptr);   // no profile to rank by: the scan's order stands
        check(again == before, "the order: a missing profile reordered the scan anyway");
        std::vector<int> nothing;
        seat::order_hot_first(nothing, score.data());
        check(nothing.empty(), "the order: an empty candidate list came back with entries");
        verdict("the seats go to the hottest experts, and a tie keeps the scan's order");
    }

    // 5. ticks to convergence: seats are filled hottest first, and a held seat is never disturbed
    {
        std::vector<int> owner(kSlots, seat::EMPTY);
        owner[2] = 5;   // one seat an expert already holds, and must keep: a hot one, so a wish to evict it is tempting
        std::vector<int> slot_of((size_t) kItems, -1);
        slot_of[5] = 2;
        const std::vector<double> score((size_t) kItems, 0.0);
        std::vector<double> heat_of = score;
        for (int i = 0; i < kItems; ++i) heat_of[(size_t) i] = heat(i);
        std::vector<int> seated_in_order;   // which experts got a seat, in the order they got one
        int ticks = 0;
        for (;;) {
            if (!seat::may_hydrate(true, 3)) break;   // the guard the real loop asks the same question with
            const std::vector<int> free_seats = seat::free_seats(owner.data(), kSlots, 3);
            std::vector<int> unseated;
            for (int i = 0; i < kItems; ++i)
                if (slot_of[(size_t) i] < 0) unseated.push_back(i);
            seat::order_hot_first(unseated, heat_of.data());
            const size_t take = free_seats.size() < unseated.size() ? free_seats.size() : unseated.size();
            if (!take) break;
            for (size_t k = 0; k < take; ++k) {
                owner[(size_t) free_seats[k]] = unseated[k];
                slot_of[(size_t) unseated[k]] = free_seats[k];
                seated_in_order.push_back(unseated[k]);
            }
            check(owner[2] == 5 && slot_of[5] == 2, "the ticks: a seat somebody held was taken from under it");
            if (++ticks > kItems) break;
        }
        check(owner[2] == 5, "the ticks: the held expert lost its seat");
        check(seated_in_order.size() == 11, "the ticks: the nine free seats did not fill up");
        for (size_t k = 1; k < seated_in_order.size(); ++k)
            check(heat(seated_in_order[k - 1]) >= heat(seated_in_order[k]),
                  "the ticks: a later seat went to a colder expert than an earlier one");
        int still_empty = 0;
        for (int s = 0; s < kSlots; ++s)
            if (!seat::has_owner(owner[(size_t) s])) ++still_empty;
        check(still_empty == 0, "the ticks: seats were left empty while experts waited");
        int unseated_left = 0;
        for (int i = 0; i < kItems; ++i)
            if (slot_of[(size_t) i] < 0) ++unseated_left;
        // 24 items, and 12 of them now have a slot: the one that already held seat 2 plus the 11 the ticks seated
        check(unseated_left == kItems - 12, "the ticks: an expert was seated twice or lost");
        verdict("capped ticks converge, hottest first, without disturbing a held seat");
    }

    // 6. which pool windows a tick may seat into. j_zb1 asked this one question and got the wrong answer: the pass
    //    looked at ec.arena_pool, which is -1 without FNX_ARENA, so a run without the arena seated nothing at all.
    {
        const int n[4] = {0, 8, 12, 0};   // two pools with slots, two without: only the two are in play
        seat::HydrateWin hw[4];
        const int k1 = seat::hydrate_windows(n, 4, -1, -1, hw, 4);
        check(k1 == 2, "the windows: without an arena the pools with slots were not all in play");
        check(hw[0].pool == 1 && hw[0].n_win == 8, "the windows: the first pool with slots is not this");
        check(hw[1].pool == 2 && hw[1].n_win == 12, "the windows: the second pool with slots is not this");
        // an arena narrows its own pool, and nothing else's
        const int k2 = seat::hydrate_windows(n, 4, 1, 5, hw, 4);
        check(k2 == 2 && hw[0].pool == 1 && hw[0].n_win == 5, "the windows: the arena's window did not narrow its pool");
        check(hw[1].pool == 2 && hw[1].n_win == 12, "the windows: the arena narrowed a pool that is not its own");
        // an arena with nothing lent back has no slot to seat, and a negative window asks for the whole pool
        const int k3 = seat::hydrate_windows(n, 4, 1, 0, hw, 4);
        check(k3 == 1 && hw[0].pool == 2, "the windows: an arena that has lent every slot still offered one");
        const int k4 = seat::hydrate_windows(n, 4, 1, -1, hw, 4);
        check(k4 == 2 && hw[0].pool == 1 && hw[0].n_win == 8, "the windows: no arena did not leave the arena pool whole");
        // a window wider than its pool is the pool, and a caller with room for one window gets one window
        const int k5 = seat::hydrate_windows(n, 4, 2, 99, hw, 4);
        check(k5 == 2 && hw[0].pool == 1 && hw[0].n_win == 8 && hw[1].pool == 2 && hw[1].n_win == 12,
              "the windows: a window wider than its pool was read past the pool");
        const int k6 = seat::hydrate_windows(n, 4, -1, -1, hw, 1);
        check(k6 == 1 && hw[0].pool == 1, "the windows: a one-window table was written past itself");
        check(seat::hydrate_windows(nullptr, 4, -1, -1, hw, 4) == 0, "the windows: no slot counts still handed windows out");
        check(seat::hydrate_windows(n, 0, -1, -1, hw, 4) == 0, "the windows: a card with no pools got one anyway");
        const int none[4] = {0, 0, 0, 0};
        check(seat::hydrate_windows(none, 4, -1, -1, hw, 4) == 0, "the windows: pools without slots were offered");
        verdict("every pool with slots is in play, and only the arena's is narrowed");
    }

    // 7. which experts a tick is missing. A card that already seats an expert and a card that lacks it are the same
    //    expert: with tensor parallelism the row is one slice per card, so the list is what ANY card lacks.
    {
        std::vector<double> score((size_t) kItems);
        for (int i = 0; i < kItems; ++i) score[(size_t) i] = heat(i);
        std::vector<int> a((size_t) kItems, 7), b((size_t) kItems, 7);
        a[3] = -1;    // card 0 is missing 3, card 1 is missing 17: the pair the tick has to seat together
        b[17] = -1;
        const int* cards[2] = {a.data(), b.data()};
        const std::vector<int> both = seat::hydrate_candidates(cards, 2, kItems, score.data());
        check(both == std::vector<int>({3, 17}), "the candidates: what one card lacks did not come out hottest first");
        // an expert every card seats is not asked for, and a one-card run asks only about its own card
        std::vector<int> full((size_t) kItems, 7);
        const int* both_full[2] = {full.data(), full.data()};
        check(seat::hydrate_candidates(both_full, 2, kItems, score.data()).empty(),
              "the candidates: a tier already seated kept asking");
        const int* one[1] = {a.data()};
        const std::vector<int> solo = seat::hydrate_candidates(one, 1, kItems, score.data());
        check(solo == std::vector<int>({3}), "the candidates: a single card was asked about its peer");
        // a card that cannot seat anything is not asked about, and does not hide what the other card lacks
        const int* half[2] = {a.data(), nullptr};
        const std::vector<int> lone = seat::hydrate_candidates(half, 2, kItems, score.data());
        check(lone == std::vector<int>({3}), "the candidates: a card with no window hid the other card's miss");
        // no profile to rank by: the scan's own order stands, which is what makes the tick reproducible
        const std::vector<int> raw = seat::hydrate_candidates(cards, 2, kItems, nullptr);
        check(raw == std::vector<int>({3, 17}), "the candidates: a missing profile reordered the scan anyway");
        check(seat::hydrate_candidates(nullptr, 2, kItems, score.data()).empty(),
              "the candidates: no tables at all still returned an expert");
        check(seat::hydrate_candidates(cards, 0, kItems, score.data()).empty(),
              "the candidates: no cards still returned an expert");
        verdict("a tick is told what any card lacks, hottest first, and nothing that is already seated");
    }

    std::printf("zero_hydrate_test: seats are quiet-boundary only, empty only, and hottest first\n");
    return fails ? 1 : 0;
}
