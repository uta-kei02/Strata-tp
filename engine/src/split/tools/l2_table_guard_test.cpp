// The table guard's bar (src/l2_table_guard.hpp), on the CPU alone. The invariant every writer of a card's expert
// tables has to clear: an expert the first tier holds (slot_of >= 0) is read out of that slot by moe_expert() with
// no null check at all (moe_w.cuh:9, and moe.cuh:364 keeps that job on this card), so ep_gu / ep_dn must name
// pool[p] + (slot - s0[p]) * slot_bytes[p], with the down slice dn_off[p] after it. A slot that names no bytes is a
// warp faulting on page zero, which on 2080 Ti is Xid 13 "Out Of Range Address" under "window sync".
//
// What the desk drives:
//   1. the 8002 sequence end to end - demote, promote in "empty" mode, the free seats filled, a second demote, a
//      trade, another promote, the pool filled full and trading after that - with the invariant checked at every
//      step, and with the one state the run actually fell into (commit() publishing a null pair from a slot mirror
//      that the window had already moved) injected once: the guard names the row, repairs both halves, and after
//      the repair it has nothing left to say;
//   2. the repair itself: both halves missing, one half missing, a half that points somewhere else entirely;
//   3. what the guard must NEVER do: touch a pair that names two places, touch an expert with no slot, or invent an
//      address for a slot number that belongs to another pool;
//   4. may_publish_null(), and the seat a refill claims: both questions have to be answered from the card's own
//      table, because a bookkeeping list read before the window double-books a seat - two experts, one row of
//      bytes, and a pair rule alone that never sees it;
//      and the rows nobody can name: a pool whose down slice does not fit inside one row;
// Exit 0 when all pass; each failure printed.
#include <cstdio>
#include <string>
#include <vector>

#include "../src/l2_table_guard.hpp"

namespace q2 = fnx::l2::q2;

static int fails = 0;
static void check(bool ok, const std::string& m) {
    if (!ok) {
        std::printf("FAIL: %s\n", m.c_str());
        ++fails;
    }
}

namespace {

using q2::PoolRows;

constexpr int kLayers = 2, kNexp = 8, kNidx = kLayers * kNexp, kPools = 2;

// One card's pools and the three tables a guard pass reads, the way ExpertCache holds them (model.hpp:99-113):
// slots numbered across every pool at once, each pool owning the half-open range [s0, s0 + n).
struct Card {
    std::vector<char> pool[kPools];
    int s0[kPools] = {}, n[kPools] = {};
    size_t slot_bytes[kPools] = {}, dn_off[kPools] = {};
    // the model's own tables
    std::vector<const char*> ep_gu, ep_dn;
    std::vector<int> slot_of;
    // a page-locked row per expert: where an expert with no slot is read from
    std::vector<std::vector<char>> ram;

    Card() {
        const int ns[kPools] = {6, 5};
        const size_t sb[kPools] = {512, 256}, dno[kPools] = {320, 128};
        int next = 0;
        for (int p = 0; p < kPools; ++p) {
            s0[p] = next;
            n[p] = ns[p];
            slot_bytes[p] = sb[p];
            dn_off[p] = dno[p];
            pool[p].resize((size_t) ns[p] * sb[p], 0);
            next += ns[p];
        }
        ep_gu.assign(kNidx, nullptr);
        ep_dn.assign(kNidx, nullptr);
        slot_of.assign(kNidx, -1);
        ram.resize(kNidx);
        for (int i = 0; i < kNidx; ++i) ram[i].assign(64, 0);
    }

    int pool_of(int i) const { return i < kNexp ? 0 : 1; }
    PoolRows rows(int i) const {
        const int p = pool_of(i);
        PoolRows pr;
        pr.base = pool[p].data();
        pr.first = s0[p];
        pr.count = n[p];
        pr.row_bytes = slot_bytes[p];
        pr.dn_at = dn_off[p];
        return pr;
    }
    const char* row_of(int i, int slot) const {
        const int p = pool_of(i);
        return pool[p].data() + (size_t) (slot - s0[p]) * slot_bytes[p];
    }
    size_t dn_at(int i) const { return dn_off[pool_of(i)]; }
};

// k_dmz_commit (kernels.cu:1940-1950) and k_cache_commit (kernels.cu:1925-1935): the card gives an expert a slot and
// names that slot's row, in the same breath.
void device_promote(Card& c, int i, int slot) {
    c.slot_of[i] = slot;
    c.ep_gu[i] = c.row_of(i, slot);
    c.ep_dn[i] = c.row_of(i, slot) + c.dn_at(i);
}

// moe.cuh:155-157 (cache_plan's demote) and k_arena_slots (kernels.cu:2066-2068): the slot goes back, the expert is
// read from RAM from then on.
void device_park(Card& c, int i) {
    c.slot_of[i] = -1;
    c.ep_gu[i] = c.ram[i].data();
    c.ep_dn[i] = c.ram[i].data() + 32;
}

// The layout the engine loads with: as many of each pool's experts as that pool has seats, in slot order, and the
// rest read from RAM. Every one of those slots is inside the pool that owns it.
void lay_out_full(Card& c) {
    for (int i = 0; i < kNidx; ++i) {
        const int j = i % kNexp, p = c.pool_of(i);
        if (j < c.n[p]) device_promote(c, i, c.s0[p] + j);
        else device_park(c, i);
    }
}

// The bar itself, both halves of it. (a) every entry that holds a slot names that slot's row in both tables, and
// (b) no two entries name one row. Two experts reading one row is not a page fault but wrong answers forever, and
// the pair rule alone cannot see it: each entry still names a place.
bool pairs_name_their_slot(const Card& c) {
    for (int i = 0; i < kNidx; ++i) {
        if (c.slot_of[i] < 0) continue;
        const char* row = c.row_of(i, c.slot_of[i]);
        if (c.ep_gu[i] != row || c.ep_dn[i] != row + c.dn_at(i)) return false;
    }
    return true;
}

bool no_row_claimed_twice(const Card& c) {
    std::vector<const char*> rows;
    for (int i = 0; i < kNidx; ++i) {
        if (c.slot_of[i] < 0) continue;
        for (size_t q = 0; q < rows.size(); ++q)
            if (rows[q] == c.ep_gu[i]) return false;
        rows.push_back(c.ep_gu[i]);
    }
    return true;
}

bool invariant_holds(const Card& c) { return pairs_name_their_slot(c) && no_row_claimed_twice(c); }

int seats_of(const Card& c) {
    int n = 0;
    for (int p = 0; p < kPools; ++p) n += c.n[p];
    return n;
}

int resident(const Card& c) {
    int n = 0;
    for (int i = 0; i < kNidx; ++i)
        if (c.slot_of[i] >= 0) ++n;
    return n;
}

// A refill claims a seat that names nobody, read off the card's own table - the free-seat path a promote in "empty"
// mode leaves behind, where no victim goes out and an empty seat is taken (refill_parked, l2_banks.cu:1757).
int claim_free_seat(const Card& c, int i) {
    const int p = c.pool_of(i);
    for (int s = c.s0[p]; s < c.s0[p] + c.n[p]; ++s) {
        bool taken = false;
        for (int j = 0; j < kNidx; ++j)
            if (c.slot_of[j] == s) taken = true;
        if (!taken) return s;
    }
    return -1;
}

void refill_unclaimed(Card& c, long long& filled) {
    filled = 0;
    for (int i = 0; i < kNidx; ++i) {
        if (c.slot_of[i] >= 0) continue;
        const int s = claim_free_seat(c, i);
        if (s < 0) continue;
        device_promote(c, i, s);
        ++filled;
    }
}

// heal_slot_tables() on this card: hand every entry to the guard and write back only what it names.
void run_guard(Card& c, long long& healed, long long& unnameable, int& worst) {
    for (int i = 0; i < kNidx; ++i) {
        const char* wg = nullptr;
        const char* wd = nullptr;
        const int r = q2::heal_slot_row<const char*>(c.rows(i), (long long) c.slot_of[i], c.ep_gu[i], c.ep_dn[i], &wg, &wd);
        if (r > worst) worst = r;
        if (r <= 0) {
            if (r < 0) ++unnameable;
            continue;
        }
        if (r & 1) c.ep_gu[i] = wg;
        if (r & 2) c.ep_dn[i] = wd;
        ++healed;
    }
}

// commit() step (3) as it stands today: an expert with no slot follows the page-locked row, and the newcomer's row
// has gone to the victim - so its two table entries become null. "No slot" is decided by the mirror it was handed.
void publish_nulls(Card& c, const std::vector<int>& mirror, int i) {
    if (!q2::may_publish_null(mirror[i])) return;
    c.ep_gu[i] = nullptr;
    c.ep_dn[i] = nullptr;
}

}  // namespace

int main() {
    long long healed_total = 0, unnameable_total = 0;

    // ---- 1. the run's own sequence, invariant checked at every step ------------------------------
    {
        Card c;
        // boot: every seat of both pools taken, every table naming its row (the state arena_fill leaves, engine.cu:1103-1114)
        lay_out_full(c);
        check(invariant_holds(c), "the walk: the boot layout names every slot");

        // demote 26/43: rows of one bank go to RAM, their slots with them
        for (int i = 0; i < kNidx; i += 2) device_park(c, i);
        check(invariant_holds(c), "the walk: a demote leaves no slot behind without a row");

        // promote in "empty" mode: the banks come back mapped and unclaimed - no expert is named by a seat yet, so
        // the guard has nothing to say either way, which is what "free_slots exist and 2q must refill" looks like.
        std::vector<int> mirror_before = c.slot_of;
        long long healed = 0, unnameable = 0;
        int worst = 0;
        run_guard(c, healed, unnameable, worst);
        check(healed == 0 && unnameable == 0, "the walk: an empty promote leaves the guard silent");

        // the free seats filled on demand, hottest first (refill_parked, l2_banks.cu:1757), every claim read off the
        // card's own table: the seats the hand-back left behind come back, and no row is claimed twice
        const int wanted = seats_of(c) - resident(c);
        long long filled = 0;
        refill_unclaimed(c, filled);
        check(filled == (long long) wanted, "the walk: an empty promote fills every seat it left behind");
        check(resident(c) == seats_of(c), "the walk: every seat has an owner again");
        check(invariant_holds(c), "the walk: every filled seat names its row, and no row twice");
        healed = unnameable = 0;
        worst = 0;
        run_guard(c, healed, unnameable, worst);
        check(healed == 0 && unnameable == 0 && worst == 0, "the walk: a filled seat needs no repair");

        // the second demote, down to 5 of 43 banks: a chapter's draw takes nearly the whole card and the experts
        // that lose their rows fall back to the page-locked copies (cache_plan's demote, moe.cuh:155-157)
        for (int i = 5; i < kNidx; ++i) device_park(c, i);
        check(resident(c) == 5, "the walk: the demote leaves exactly the seats it meant to");
        check(invariant_holds(c), "the walk: the second demote is clean too");

        // A trade: the boundary read its slot mirror, the window then promoted an expert on the card (cache_plan,
        // moe.cuh:155-157), and commit publishes "this expert gave its page-locked row away" for that same expert.
        const int moved = 5;
        const int got_slot = claim_free_seat(c, moved);
        check(got_slot >= 0, "the walk: a demoted card still has a seat a trade can take");
        std::vector<int> mirror = mirror_before;             // stale by one window: the mirror the run published from
        mirror[moved] = -1;
        device_promote(c, moved, got_slot);
        check(invariant_holds(c), "the walk: the card's own promote kept the pair intact");
        publish_nulls(c, mirror, moved);
        check(!invariant_holds(c), "the walk: a null pair over a live slot is the fault the card dies on");

        // the guard, at the boundary after the commit
        healed = unnameable = 0;
        worst = 0;
        run_guard(c, healed, unnameable, worst);
        check(worst == 3, "the walk: the guard found both halves missing and named them");
        check(healed == 1 && unnameable == 0, "the walk: exactly one entry needed a row");
        healed_total += healed;
        unnameable_total += unnameable;
        check(c.ep_gu[moved] == c.row_of(moved, got_slot) && c.ep_dn[moved] == c.row_of(moved, got_slot) + c.dn_at(moved),
              "the walk: the row it wrote back is the row that slot owns");
        check(invariant_holds(c), "the walk: after the repair the bar holds again");
        healed = unnameable = 0;
        worst = 0;
        run_guard(c, healed, unnameable, worst);
        check(healed == 0 && unnameable == 0 && worst == 0, "the walk: a repaired table has nothing left to fix");

        // the pool filled full again and trading after that: nothing to name, and a pair that names two places is
        // never rewritten - the residency climbs back and 2q keeps its rounds instead of going "off".
        const int short_by = seats_of(c) - resident(c);
        refill_unclaimed(c, filled);
        check(filled == (long long) short_by, "the walk: the last empty seats go back to the hot experts");
        refill_unclaimed(c, filled);
        check(filled == 0, "the walk: a full pool offers a refill nothing to claim");
        check(invariant_holds(c), "the walk: the full pool names every seat again");
        const char* keep_gu = c.ep_gu[2], *keep_dn = c.ep_dn[2];
        healed = unnameable = 0;
        worst = 0;
        run_guard(c, healed, unnameable, worst);
        check(healed == 0 && worst == 0, "the walk: trading past the last seat costs the guard nothing");
        check(c.ep_gu[2] == keep_gu && c.ep_dn[2] == keep_dn, "the walk: a working pair is never rewritten");
        healed_total += healed;
        unnameable_total += unnameable;
    }

    // ---- 2. one half missing ---------------------------------------------------------------
    {
        Card c;
        const int i = 1, slot = c.s0[0] + 2;
        c.slot_of[i] = slot;
        c.ep_gu[i] = nullptr;
        c.ep_dn[i] = c.row_of(i, slot) + c.dn_at(i);
        const char* wg = nullptr;
        const char* wd = nullptr;
        const int r = q2::heal_slot_row<const char*>(c.rows(i), slot, c.ep_gu[i], c.ep_dn[i], &wg, &wd);
        check(r == 1, "a missing gate|up half is answered from the down half that is there");
        check(wg == c.row_of(i, slot), "and the answer is the row that slot owns, from its first slice");

        c.ep_dn[i] = nullptr;
        c.ep_gu[i] = c.row_of(i, slot);
        wg = nullptr;
        wd = nullptr;
        const int r2 = q2::heal_slot_row<const char*>(c.rows(i), slot, c.ep_gu[i], c.ep_dn[i], &wg, &wd);
        check(r2 == 2, "a missing down half is answered from the gate|up half");
        check(wd == c.row_of(i, slot) + c.dn_at(i), "and the answer is gu + dn_off");

        // a surviving half that sits in a NEIGHBOURING seat: the slot is the authority, not the survivor (audit rule
        // slotptr, l2_offload.cu:613-614 - "an address merely somewhere inside the pool is a different expert's
        // slot"), so the pair is canonicalised onto the row the slot owns.
        c.ep_gu[i] = c.row_of(i, c.s0[0]);
        c.ep_dn[i] = nullptr;
        wg = nullptr;
        wd = nullptr;
        const int r5 = q2::heal_slot_row<const char*>(c.rows(i), slot, c.ep_gu[i], c.ep_dn[i], &wg, &wd);
        check(r5 == 2, "a half from a neighbouring seat is still answered");
        check(wd == c.row_of(i, slot) + c.dn_at(i), "and the row it names is the row the slot holds, not the survivor's");

        // a down half from another pool: not this guard's arrangement to complete
        Card other;
        const int j = 9, oslot = other.s0[1] + 1;
        other.slot_of[j] = oslot;
        other.ep_gu[j] = nullptr;
        other.ep_dn[j] = other.row_of(j, oslot) + other.dn_at(j);
        wg = nullptr;
        wd = other.ep_dn[j];
        const int r3 = q2::heal_slot_row<const char*>(other.rows(j), oslot, other.ep_gu[j], other.ep_dn[j], &wg, &wd);
        check(r3 != -1, "a pair the same pool owns is answered, not refused");
        check(r3 == 1 && wg == other.row_of(j, oslot), "with the gate|up slice dn_off before the down half");

        // and a down half from a pool this entry does not belong to
        other.ep_dn[j] = other.pool[0].data() + 3 * other.slot_bytes[0] + other.dn_at(0);
        wg = nullptr;
        wd = nullptr;
        const int r4 = q2::heal_slot_row<const char*>(other.rows(j), oslot, other.ep_gu[j], other.ep_dn[j], &wg, &wd);
        check(r4 == -1, "a half from another pool is reported, not guessed at");
        check(wg == nullptr && wd == other.ep_dn[j], "and a refused entry writes nothing");
    }

    // ---- 3. what must never be touched -------------------------------------------------------
    {
        Card c;
        // no slot: a pair naming RAM is the honest encoding
        const char* rg = c.ram[3].data(), *rd = c.ram[3].data() + 32;
        c.slot_of[3] = -1;
        c.ep_gu[3] = rg;
        c.ep_dn[3] = rd;
        const char* wg = nullptr;
        const char* wd = nullptr;
        check(q2::heal_slot_row<const char*>(c.rows(3), -1, rg, rd, &wg, &wd) == 0, "an expert with no slot is left exactly as it is");
        check(wg == rg && wd == rd, "and the answer handed back is what was asked");

        // a slot number that belongs to another pool: nobody can name it, so write nothing
        c.slot_of[3] = c.s0[1] + 1;
        wg = nullptr;
        wd = nullptr;
        check(q2::heal_slot_row<const char*>(c.rows(3), c.s0[1] + 1, nullptr, nullptr, &wg, &wd) == -1,
              "a slot outside this entry's pool has no row to invent");
        check(wg == nullptr && wd == nullptr, "and nothing is handed back to write");

        // a slot number that is another pool's, and the seat just past this pool's last
        check(q2::heal_slot_row<const char*>(c.rows(0), c.s0[1], nullptr, nullptr, &wg, &wd) == -1,
              "a seat of the other pool is not this entry's row");
        check(q2::heal_slot_row<const char*>(c.rows(8), c.s0[1] + c.n[1], nullptr, nullptr, &wg, &wd) == -1,
              "one seat past this pool's last has no row");

        // an empty pool description (no base, no rows, no row size) is never a source of an address
        PoolRows none;
        check(q2::heal_slot_row<const char*>(none, 0, nullptr, nullptr, &wg, &wd) == -1, "a pool with no bytes names no row");
        PoolRows big;
        big.base = c.pool[0].data();
        big.first = 0;
        big.count = 0;
        big.row_bytes = 512;
        check(q2::heal_slot_row<const char*>(big, 0, nullptr, nullptr, &wg, &wd) == -1, "a pool of no slots names no row either");

        // the down slice would run past the pool's end: that entry is not this pool's row
        PoolRows tight;
        tight.base = c.pool[0].data();
        tight.first = 0;
        tight.count = 1;
        tight.row_bytes = 512;
        tight.dn_at = 512;
        const char* gu = c.pool[0].data();
        check(q2::heal_slot_row<const char*>(tight, 0, gu, nullptr, &wg, &wd) == -1,
              "a down slice past the pool's last byte is refused, not written");

        // a pool whose row has no down slice in it at all cannot name a row either: every caller checks that a row
        // is gate|up plus down before it lays one out (l2_offload.cu:2572, :907, :3451)
        PoolRows nogu;
        nogu.base = c.pool[0].data();
        nogu.first = 0;
        nogu.count = c.n[0];
        nogu.row_bytes = c.slot_bytes[0];
        nogu.dn_at = 0;
        wg = nullptr;
        wd = nullptr;
        check(q2::heal_slot_row<const char*>(nogu, 2, nullptr, nullptr, &wg, &wd) == -1,
              "a row with no down slice inside it names nothing");
        check(wg == nullptr && wd == nullptr, "and a refused entry writes nothing");
        nogu.dn_at = c.slot_bytes[0] + 1;
        wg = nullptr;
        wd = nullptr;
        check(q2::heal_slot_row<const char*>(nogu, 2, nullptr, nullptr, &wg, &wd) == -1,
              "a down slice wider than the row is refused too, not parked in the next expert's seat");

        // the last seat of a pool is a row like any other, and both halves of it stay inside the pool
        const int last = c.s0[0] + c.n[0] - 1;
        wg = nullptr;
        wd = nullptr;
        check(q2::heal_slot_row<const char*>(c.rows(0), last, nullptr, nullptr, &wg, &wd) == 3,
              "the last seat of a pool still names a whole row");
        check(wg == c.pool[0].data() + (size_t) (c.n[0] - 1) * c.slot_bytes[0] && wd == wg + c.dn_at(0),
              "and the row it names is the pool's last, with its down slice inside the pool");
    }

    // ---- 4. may_publish_null(), and the seat a refill claims ---------------------------------
    {
        check(q2::may_publish_null(-1), "no first-tier slot: the page-locked row is what the reader reaches");
        check(!q2::may_publish_null(0), "slot 0 is a slot: a null pair there is page zero");
        check(!q2::may_publish_null(43), "a slot the card took mid-window is a slot, whatever the mirror said");

        // A seat claim is the same question one level up: it has to be answered from the card's own table. A book
        // list that is one window old hands out a seat the card still has an owner for.
        Card c;
        lay_out_full(c);
        check(claim_free_seat(c, 7) < 0, "a full pool has no seat a refill may claim");
        const int freed = c.slot_of[9];
        device_park(c, 9);
        const int seat = claim_free_seat(c, 13);
        check(seat == freed, "the seat a demote let go is the seat the next claim takes");
        device_promote(c, 13, seat);
        check(invariant_holds(c), "and claiming a seat that is really free costs the card nothing");

        // the same claim made from the old list: expert 8 still answers from that seat, and now expert 13 does too.
        // Each entry names a place, so the pair rule alone never sees it - which is why the desk asks the ledger.
        device_park(c, 13);
        device_promote(c, 13, c.slot_of[8]);
        check(pairs_name_their_slot(c), "a double-booked seat still names a place, so the pair rule stays quiet");
        check(!no_row_claimed_twice(c), "and the ledger sees two experts reading one row of bytes");
        long long healed = 0, unnameable = 0;
        int worst = 0;
        run_guard(c, healed, unnameable, worst);
        check(healed == 0 && unnameable == 0, "the guard repairs missing rows, it does not decide who owns one");
    }

    if (fails == 0)
        std::printf("ok (0 failures)\n");
    else
        std::printf("%d failure(s)\n", fails);
    std::printf("l2_table_guard_test: walk entries=%d pools=%d healed_total=%lld unnameable_total=%lld\n", kNidx,
                kPools, healed_total, unnameable_total);
    return fails;
}
