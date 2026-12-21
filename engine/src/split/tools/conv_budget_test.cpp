// The conversation cache's room contract (src/conv_budget.hpp), on the CPU alone -- no engine, no card, no thread.
//
// The bug this proves away is an order, not an arithmetic: park() copied the sequence state to host memory first and
// only let evict() hand room back afterwards, and the fresh arrival carried the read's older timestamp. Four things
// follow from the desk below, each run twice - once through the order that used to run (kept here as an independent
// copy of it, so the new one is measured against the old rather than against itself), and once through the new one:
//   1. over-budget skip - a conversation whose own size is over the budget parks nothing: no allocation, no copy, no
//      neighbour evicted, and the held total does not move at all (peak growth 0);
//   2. evict before the copy - when held plus the new state would pass the budget, the oldest parked conversations
//      leave first, so the peak of held stays inside the budget through the whole park. The old order puts the new
//      state on top of a full cache and only then trims: the same cache reaches over the budget by exactly the size
//      of the conversation that was just copied;
//   3. a first message parked on its own - the same contract, and the same answer to --conversation-cache-slots: the
//      slot the arrival needs is counted before it arrives, so the parked count never steps past the ceiling;
//   4. ordinary conversations - a park with room to spare still parks with no eviction and no copy of anything else,
//      a restore still takes the conversation back out of the cache, and the one that was just parked is never the
//      one evicted while an older one is standing.
//
// Along the way: the choice a hand-back makes is the choice the evict that has always run would have made (same
// least-recently-used walk, same tie on the earlier slot), the "budget" / "slots" reason is the reason the log printed,
// and a checkpoint shared between a lane and a parked conversation is counted once, because that is what the host is.
// Exit 0 when all pass; each failure printed.
#include <cstdio>
#include <string>
#include <vector>

#include "../src/conv_budget.hpp"

static int fails = 0;
static void check(bool ok, const std::string& m) {
    if (!ok) {
        std::printf("FAIL: %s\n", m.c_str());
        ++fails;
    }
}

using namespace fnx::convcache;

// one host state the cache can hold (a conversation's state, or one of its checkpoints). Identity is its index:
// a parked conversation shares the checkpoints of the lane that made them, and what the budget bounds is the number
// of these, not the number of places they are named.
struct Desk {
    struct Parked {
        size_t state = 0;            // its own sequence state
        std::vector<size_t> ckpts;   // the checkpoints it carries, shared with whoever made them
        long used = 0;
        size_t len = 0;
    };
    std::vector<size_t> states;                 // bytes of every distinct state ever made
    std::vector<size_t> live_ckpts;             // what the lane is standing on right now
    std::vector<Parked> parked;
    size_t budget = 0, slots = 0;
    size_t allocs = 0, evictions = 0, skips = 0;
    size_t peak = 0;                            // high water mark, sampled at the copy
    long clock = 0;

    size_t conv_bytes(const Parked& p) const {
        size_t t = states[p.state];
        for (size_t s : p.ckpts) t += states[s];
        return t;
    }
    // what Session::bytes_held() answers now: every distinct state once
    size_t held() const {
        std::vector<size_t> all = live_ckpts;
        for (const Parked& p : parked) {
            all.push_back(p.state);
            for (size_t s : p.ckpts) all.push_back(s);
        }
        size_t t = 0;
        for (size_t i = 0; i < all.size(); ++i) {
            bool seen = false;
            for (size_t j = 0; j < i; ++j)
                if (all[j] == all[i]) { seen = true; break; }
            if (!seen) t += states[all[i]];
        }
        return t;
    }
    // what it answered before: every container's sum, so a shared checkpoint counted twice
    size_t held_old() const {
        size_t t = 0;
        for (size_t s : live_ckpts) t += states[s];
        for (const Parked& p : parked) t += conv_bytes(p);
        return t;
    }

    // hand_back_(): the room first, parked conversations only, oldest use first
    void hand_back(size_t added, size_t joining) {
        for (;;) {
            std::vector<Slot> view;
            for (size_t i = 0; i < parked.size(); ++i)
                view.push_back(Slot{i, conv_bytes(parked[i]), parked[i].used});
            const size_t at = pick_room(view, held(), added, budget, slots, joining);
            if (at == SIZE_MAX) return;
            parked.erase(parked.begin() + (long) at);
            ++evictions;
        }
    }

    // park() as it runs now: price, decide, hand the room back, then copy, then the lane is emptied
    bool park(size_t state_bytes, long = 0) {
        if (budget == 0) return false;
        size_t whole = state_bytes;
        for (size_t s : live_ckpts) whole += states[s];
        if (decide(Ask{whole, state_bytes, budget}) != Way::park) {
            ++skips;
            return false;
        }
        hand_back(state_bytes, 1);
        ++allocs;
        const size_t st = states.size();
        states.push_back(state_bytes);
        // sampled where the copy happens: the arrival plus everything still held
        if (held() + state_bytes > peak) peak = held() + state_bytes;
        parked.push_back(Parked{st, live_ckpts, ++clock, 0});
        live_ckpts.clear();
        return true;
    }

    // park() as it ran before: copy first, evict afterwards, carrying the read's own (older) stamp
    bool park_old(size_t state_bytes, long used_from_read) {
        if (budget == 0) return false;
        ++allocs;
        const size_t st = states.size();
        states.push_back(state_bytes);
        parked.push_back(Parked{st, live_ckpts, used_from_read, 0});
        if (held_old() > peak) peak = held_old();
        evict_old(0);
        live_ckpts.clear();
        return true;
    }
    void evict_old(size_t need) {
        while ((held_old() + need > budget || (slots > 0 && parked.size() > slots)) && !parked.empty()) {
            size_t old = 0;
            for (size_t i = 1; i < parked.size(); ++i)
                if (parked[i].used < parked[old].used) old = i;
            parked.erase(parked.begin() + (long) old);
            ++evictions;
        }
    }

    // read()'s reuse: the conversation leaves the cache and its host copy goes back to the card
    void restore(size_t at) { parked.erase(parked.begin() + (long) at); }
};

static const size_t MIB = 1024 * 1024;

int main() {
    // ---- decide(): the four corners of one comparison -----------------------------------------------
    check(decide(Ask{0, 0, 0}) == Way::no_cache, "a cache with no budget parks nothing whatever the conversation is");
    check(decide(Ask{MIB, MIB, 4 * MIB}) == Way::park, "a small conversation parks");
    check(decide(Ask{4 * MIB, 3 * MIB, 4 * MIB}) == Way::park, "one that fills the budget exactly is not over it");
    check(decide(Ask{5 * MIB, 3 * MIB, 4 * MIB}) == Way::over_budget, "one over the budget on its own is");
    check(decide(Ask{4200 * MIB, 3400 * MIB, 4096 * MIB}) == Way::over_budget,
          "the prod shape - 3.4 GiB of state and 0.8 GiB of checkpoints against a 4,096 MiB budget - is refused");
    check(decide(Ask{4200 * MIB, 4200 * MIB, 4096 * MIB}) == Way::over_budget,
          "and a state alone over the budget is refused too: whole is never below added, whatever the lane holds");
    check(Ask{}.whole == 0 && Ask{}.added == 0 && Ask{}.budget == 0, "an Ask starts empty");

    // ---- 1. over-budget skip: nothing allocated, nothing evicted, held unmoved ----------------------
    {
        Desk d;
        d.budget = 4096 * MIB;
        for (int i = 0; i < 6; ++i) d.live_ckpts.push_back(d.states.size()), d.states.push_back(450 * MIB);
        const size_t held_before = d.held(), allocs_before = d.allocs, ev_before = d.evictions;
        const bool parked_it = d.park(3400 * MIB);   // 3.4 GiB of state on top of 2.7 GiB of checkpoints: 6.1 GiB whole
        check(!parked_it, "a conversation the cache could never hold is not parked");
        check(d.allocs == allocs_before, "and not one byte was allocated for it");
        check(d.evictions == ev_before, "and nothing already parked was thrown away for it");
        check(d.held() == held_before, "the held total did not move at all");
        check(d.peak == 0, "so there was no spike to swap out either");
        check(d.skips == 1, "the refusal is counted, and said once");
    }

    // ---- 2. evict first: held stays inside the budget through the park ------------------------------
    {
        const size_t BUD = 4096 * MIB;
        auto fill = [](Desk& d) {
            d.budget = BUD;
            for (int i = 0; i < 4; ++i) {
                const size_t st = d.states.size();
                d.states.push_back(1024 * MIB);
                d.parked.push_back(Desk::Parked{st, {}, (long) i + 1, 0});   // 4 GiB held, exactly the budget
            }
        };
        Desk nw, old;
        fill(nw);
        fill(old);
        const bool ok = nw.park(1200 * MIB);
        check(ok, "the new order still parks the conversation");
        check(nw.evictions == 2, "after handing back the two oldest, which is what the budget asks for");
        check(nw.allocs == 1, "and only then copying it in");
        check(nw.peak <= BUD, "the peak of held stays inside the budget: " + std::to_string(nw.peak / MIB) + " MiB of " +
                                  std::to_string(BUD / MIB));
        check(nw.held() <= BUD, "and the total it settles at is inside it too");

        const bool ok_old = old.park_old(1200 * MIB, 0);
        check(ok_old, "the old order parks it as well");
        check(nw.peak == 3248 * MIB, "the new order tops out at 3,248 MiB of a 4,096 MiB budget");
        check(old.peak == 5296 * MIB, "the old one tops out at 5,296: the budget, plus the state copied on top of it");
        check(old.peak - nw.peak == 2048 * MIB, "the difference is the room the old order should have taken back first");
        check(old.evictions == 1 && old.parked.size() == 4, "and the one eviction it needed was the arrival itself");
        bool kept_an_arrival = false;
        for (const Desk::Parked& p : old.parked)
            if (p.used == 0) kept_an_arrival = true;
        check(!kept_an_arrival, "stamped with the read's older use, the fresh copy was the first thing it gave back");
    }

    // ---- 3. a first message parked on its own, and the slots ceiling -------------------------------
    {
        Desk d;
        d.budget = 4096 * MIB;
        d.slots = 2;
        for (int i = 0; i < 2; ++i) {
            const size_t st = d.states.size();
            d.states.push_back(900 * MIB);
            d.parked.push_back(Desk::Parked{st, {}, (long) i + 1, 0});
        }
        // what the root park asks: room for one more conversation while it is still on its way in
        std::vector<Slot> view;
        for (size_t i = 0; i < d.parked.size(); ++i)
            view.push_back(Slot{i, d.conv_bytes(d.parked[i]), d.parked[i].used});
        check(pick_room(view, d.held(), 900 * MIB, d.budget, d.slots, 1) == 0,
              "a third first message in a two-slot cache takes the oldest slot back before the copy");
        check(pick_room(view, d.held(), 900 * MIB, d.budget, d.slots, 0) == SIZE_MAX,
              "the same cache is inside the ceiling until the arrival is counted");

        const size_t ev_before = d.evictions;
        check(d.park(900 * MIB), "and the park goes through");
        check(d.evictions == ev_before + 1, "having handed exactly one slot back");
        check(d.parked.size() == d.slots, "leaving the parked count at the ceiling, never over it");

        // the old order steps over the ceiling on its way in (evict runs after the arrival)
        Desk o;
        o.budget = 4096 * MIB;
        o.slots = 2;
        for (int i = 0; i < 2; ++i) {
            const size_t st = o.states.size();
            o.states.push_back(900 * MIB);
            o.parked.push_back(Desk::Parked{st, {}, (long) i + 1, 0});
        }
        o.allocs++;
        const size_t st = o.states.size();
        o.states.push_back(900 * MIB);
        o.parked.push_back(Desk::Parked{st, {}, 0, 0});
        check(o.parked.size() == 3, "the old order reached three conversations in a two-slot cache before trimming");
        o.evict_old(0);
        check(o.parked.size() == 2, "and only then came back inside");

        // a first message over the budget is skipped whole, the same contract
        Desk r;
        r.budget = 4096 * MIB;
        check(!r.park(4200 * MIB), "a 4.1 GiB first message against a 4 GiB budget is skipped");
        check(r.allocs == 0 && r.parked.empty() && r.skips == 1, "nothing allocated, nothing parked, the refusal said");
    }

    // ---- 4. ordinary conversations: park, restore, park again; and the arrival is never the one ----
    {
        Desk d;
        d.budget = 4096 * MIB;
        for (int i = 0; i < 3; ++i) {
            check(d.park(370 * MIB), "an ordinary conversation parks");
            check(d.evictions == 0, "with no eviction and no fuss");
            d.live_ckpts.push_back(d.states.size());
            d.states.push_back(120 * MIB);
        }
        check(d.parked.size() == 3 && d.held() <= d.budget, "three of them sit inside the budget");
        d.restore(1);
        check(d.parked.size() == 2, "a restore takes one back out of the cache");
        check(d.park(370 * MIB), "and the lane parks again when it finishes");

        // the arrival is the freshest thing in the cache, so an older one leaves before it does
        Desk n;
        n.budget = 1000 * MIB;
        for (int i = 0; i < 2; ++i) {
            const size_t st = n.states.size();
            n.states.push_back(480 * MIB);
            n.parked.push_back(Desk::Parked{st, {}, (long) i + 1, 0});
        }
        std::vector<Slot> view;
        for (size_t i = 0; i < n.parked.size(); ++i)
            view.push_back(Slot{i, n.conv_bytes(n.parked[i]), n.parked[i].used});
        check(pick_room(view, n.held(), 480 * MIB, n.budget, n.slots, 1) == 0, "the oldest use leaves");
        check(n.park(480 * MIB) && n.parked.size() == 2 && n.parked[0].used == 2,
              "and what stays is the older conversation, not the one that just arrived");

        // the same desk under the old rule: the arrival carries the read's older stamp and is the first to go
        Desk o;
        o.budget = 1000 * MIB;
        for (long used : {2L, 3L}) {
            const size_t st = o.states.size();
            o.states.push_back(480 * MIB);
            o.parked.push_back(Desk::Parked{st, {}, used, 0});
        }
        o.park_old(480 * MIB, 1);   // the read stamped this arrival 1: older than everything in the cache
        check(o.evictions == 1, "the old rule gave back exactly one conversation to make room");
        bool kept_the_arrival = false;
        for (const Desk::Parked& p : o.parked)
            if (p.used == 1) kept_the_arrival = true;
        check(!kept_the_arrival, "and the one it gave back was the conversation it had just copied, not an older one");
        check(o.allocs == 1 && o.parked.size() == 2,
              "a whole second of host copy, spent on a conversation dropped one log line later");

        // determinism: the same sequence of parks settles the same way twice
        Desk a, b;
        a.budget = b.budget = 2000 * MIB;
        for (int i = 0; i < 8; ++i) {
            a.park(600 * MIB);
            b.park(600 * MIB);
        }
        check(a.parked.size() == b.parked.size() && a.peak == b.peak && a.evictions == b.evictions,
              "the same eight requests park the same way twice");
        bool same = a.parked.size() == b.parked.size();
        for (size_t i = 0; same && i < a.parked.size(); ++i) same = a.parked[i].used == b.parked[i].used;
        check(same, "down to which conversation is parked and when it was last reached for");
    }

    // ---- the choice and the reason are the ones the evict that has always run made ------------------
    {
        // a small deterministic spread of desks, needs and slot ceilings: pick_room joins with the walk
        // session.cpp ran before, and over_bytes answers with the word that log printed
        for (size_t seed = 0; seed < 64; ++seed) {
            const size_t n = seed % 5;
            std::vector<Slot> parked;
            std::vector<long> used;
            size_t held = 0;
            for (size_t i = 0; i < n; ++i) {
                const long u = (long) ((seed * 7 + i * 13) % 11);
                const size_t bytes = 100 * MIB + ((seed * 31 + i * 17) % 900) * MIB;
                parked.push_back(Slot{i, bytes, u});
                used.push_back(u);
                held += bytes;
            }
            const size_t budget = ((seed % 4) + 1) * 1000 * MIB;
            const size_t slots = (seed % 3 == 0) ? 0 : (seed % 3);
            const size_t added = 200 * MIB + (seed % 9) * 400 * MIB;

            // the old walk, copied: min by used, the earlier slot wins a tie
            size_t old = SIZE_MAX;
            if ((held + added > budget || (slots > 0 && parked.size() + 1 > slots)) && !parked.empty()) {
                old = 0;
                for (size_t i = 1; i < parked.size(); ++i)
                    if (used[i] < used[old]) old = i;
            }
            check(pick_room(parked, held, added, budget, slots, 1) == old,
                  "the hand-back picks the conversation the evict would have picked, seed " + std::to_string(seed));
            const bool why_budget = held + added > budget;
            check(over_bytes(held, added, budget) == why_budget,
                  "and the log says the ceiling that is pressed, seed " + std::to_string(seed));
            if (parked.empty()) check(pick_room(parked, held, added, budget, slots, 1) == SIZE_MAX,
                                      "an empty cache hands back nothing, however over it is");
        }
    }

    // ---- a shared checkpoint is one piece of host memory -------------------------------------------
    {
        Desk d;
        d.budget = 4096 * MIB;
        for (int i = 0; i < 3; ++i) d.live_ckpts.push_back(d.states.size()), d.states.push_back(400 * MIB);
        check(d.held() == 1200 * MIB && d.held_old() == 1200 * MIB, "before a park the two ways of counting agree");
        // the instant park_live_() leaves behind: the copy is in the cache and the lane still names its checkpoints
        const size_t st = d.states.size();
        d.states.push_back(500 * MIB);
        d.parked.push_back(Desk::Parked{st, d.live_ckpts, ++d.clock, 0});
        check(d.held() == 1700 * MIB, "the state plus three checkpoints is 1,700 MiB of host memory");
        check(d.held_old() == 2900 * MIB, "where the old sum saw 2,900 MiB: the same checkpoints, named twice");
        d.live_ckpts.clear();   // park() empties the lane a line later
        check(d.held() == 1700 * MIB && d.held_old() == 1700 * MIB, "and once the lane is emptied the two agree again");
        check(d.held() <= d.budget, "which is the number the budget was always meant to bound");
    }

    std::printf("conv_budget_test: %s (%d failures)\n", fails ? "FAILED" : "ok", fails);
    return fails ? 1 : 0;
}
