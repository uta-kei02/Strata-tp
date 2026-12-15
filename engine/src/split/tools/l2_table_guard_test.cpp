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
//   5. the alias a drop hands back: an address inside a block that no longer exists names a place just as loudly
//      as a live row does, so a null test never sees it. Walked over two demote / promote cycles, with the dead
//      range recorded the way drop_host records it, and with the two questions that decide it - does a recorded
//      hand-back outrank the coarse span drawn around the same addresses, and does a live list outrank a hand-back
//      whose address somebody else has taken since;
//   6. live bytes in the wrong seat: counted, never rewritten, because the guard does not decide who owns a seat.
//   7. the two questions a boundary asks before it moves anything: trading stands down while part of the arena is
//      out (a demote is still parking rows, or an empty promote is still leaving mapped seats unclaimed), the refill
//      that takes those seats goes on either way. Driven as a desk over two demote / empty-promote cycles, with the
//      pair rule checked in every round and with a lease crossing in the middle of it;
//   8. the refusals a card makes for itself: the copy and the publish behind it both stand down when the page-locked
//      pair they were planned against has gone, and the address the field actually died on - NOT null, and gone
//      anyway - which only the ranges the card can still vouch for call dead.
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
    // [NL * NEXP]: this expert's page-locked block has been handed back, so the host tables now name nothing for it
    std::vector<unsigned char> handed_back;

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
        handed_back.assign(kNidx, 0);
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
    // The pair this card's own host tables name for an entry: its page-locked row, or nothing at all once a drop
    // has given that block back (drop_host's round 2 writes row_hgu[e] = row_hdn[e] = nullptr for a dropped entry).
    void give_back(int i) { handed_back[i] = 1; }
    const char* host_gu(int i) const { return handed_back[i] ? nullptr : ram[i].data(); }
    const char* host_dn(int i) const { return handed_back[i] ? nullptr : ram[i].data() + 32; }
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

// Which bytes this card may still be handed as an address, built the way heal_slot_tables() builds it
// (l2_offload.cu:749-773): its pools, the page-locked rows it still holds, and one coarse span drawn around every
// address its own host tables name. The originals never wrote their bounds down anywhere else, so the span is the
// only way to call them alive - and it is wide enough to swallow the block a drop gave back, which is exactly why
// that block has to be handed over as dead as well or the proof is buried under its own span.
q2::ReadRanges live_of(const Card& c, const char* gone, size_t gone_bytes, bool mark_dead) {
    q2::ReadRanges live;
    for (int p = 0; p < kPools; ++p) live.add(c.pool[p].data(), (size_t) c.n[p] * c.slot_bytes[p]);
    for (int i = 0; i < kNidx; ++i) live.add(c.ram[i].data(), c.ram[i].size());
    const char* lo = nullptr;
    const char* hi = nullptr;
    const auto wider = [&](const char* a, const char* b) {
        if (lo == nullptr || a < lo) lo = a;
        if (hi == nullptr || b > hi) hi = b;
    };
    for (int i = 0; i < kNidx; ++i) wider(c.ram[i].data(), c.ram[i].data() + (long long) c.ram[i].size());
    if (gone != nullptr && gone_bytes != 0) wider(gone, gone + (long long) gone_bytes);
    if (lo != nullptr && hi != nullptr) live.add_coarse(lo, (size_t) (hi - lo));
    if (mark_dead && gone != nullptr && gone_bytes != 0) live.add_dead(gone, gone_bytes);
    return live;
}

// One entry, asked the way the run's own guard pass asks it: the pair the card's host tables name, and the ranges
// the card can still vouch for, next to the slot and the two addresses the card reads in place.
int guard_one(const Card& c, const q2::ReadRanges& live, int i, const char** want_gu, const char** want_dn) {
    return q2::heal_slot_row_pair<const char*, q2::ReadRanges>(c.rows(i), live, (long long) c.slot_of[i], c.ep_gu[i],
                                                               c.ep_dn[i], c.host_gu(i), c.host_dn(i), want_gu, want_dn);
}

// The pass l2_offload.cu runs at every boundary: code 4 rewrites BOTH halves, 1 and 2 one each, -2 is counted and
// left alone, -1 is reported and left alone. A table with nothing wrong writes nothing at all.
void run_guard_pair(Card& c, const q2::ReadRanges& live, long long& healed, long long& unnameable,
                    long long& wrongpair) {
    healed = unnameable = wrongpair = 0;
    for (int i = 0; i < kNidx; ++i) {
        const char* wg = nullptr;
        const char* wd = nullptr;
        const int r = guard_one(c, live, i, &wg, &wd);
        if (r == -2) {
            ++wrongpair;
            continue;
        }
        if (r < 0) {
            ++unnameable;
            continue;
        }
        // a row that already names its own bytes has nothing to say: a healthy table stays at healed=0
        if (r == 0) continue;
        if (r == 4) {
            // the pair moves as one: half a row, with the other half left on a dead address, is the same fault
            c.ep_gu[i] = wg;
            c.ep_dn[i] = wd;
        } else {
            if (r & 1) c.ep_gu[i] = wg;
            if (r & 2) c.ep_dn[i] = wd;
        }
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

// The pass l2_offload.cu runs once at arm(), and it writes nothing: it records the arrangement this run has to
// live with, so no later pass rewrites it. Exactly one finding stays unrecorded - an address inside bytes that
// were handed back - because sitting in the table before this policy started is no proof those bytes were alive:
// a drop runs at load, and the alias it leaves behind is the address both 2080 Ti fault on together.
void run_guard_baseline(Card& c, const q2::ReadRanges& live, std::vector<unsigned char>& exempt,
                        long long& dead_alias) {
    exempt.assign((size_t) kNidx, 0);
    dead_alias = 0;
    for (int i = 0; i < kNidx; ++i) {
        const char* wg = nullptr;
        const char* wd = nullptr;
        const int r = guard_one(c, live, i, &wg, &wd);
        if (r != 0 && r != 4) exempt[(size_t) i] = 1;
        if (r == 4) ++dead_alias;
    }
}

// The repair pass that follows it, honouring that exemption list: the shape of run_guard_pair with the entries arm
// recorded skipped before they are even asked. The two passes together are what arm leaves behind - the model's own
// layout untouched, and no dead alias surviving into the first window that reads the table.
void run_guard_exempt(Card& c, const q2::ReadRanges& live, const std::vector<unsigned char>& exempt,
                      long long& healed, long long& unnameable, long long& wrongpair) {
    healed = unnameable = wrongpair = 0;
    for (int i = 0; i < kNidx; ++i) {
        if (exempt[(size_t) i]) continue;
        const char* wg = nullptr;
        const char* wd = nullptr;
        const int r = guard_one(c, live, i, &wg, &wd);
        if (r == -2) {
            ++wrongpair;
            continue;
        }
        if (r < 0) {
            ++unnameable;
            continue;
        }
        if (r == 0) continue;
        if (r == 4) {
            c.ep_gu[i] = wg;
            c.ep_dn[i] = wd;
        } else {
            if (r & 1) c.ep_gu[i] = wg;
            if (r & 2) c.ep_dn[i] = wd;
        }
        ++healed;
    }
}

}  // namespace

int main() {
    long long healed_total = 0, unnameable_total = 0, wrongpair_total = 0;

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

    // ---- 5. the alias a drop hands back, over two demote / promote cycles --------------------
    {
        Card c;
        std::vector<char> given(512, 0);   // one page-locked block, shared by a whole layer's experts
        lay_out_full(c);
        // the layout a load leaves for one layer: its experts read one block, and a demote left some of them naming
        // it while a seat still says >= 0 for others
        for (int i = 0; i < kNexp; ++i) {
            c.ep_gu[i] = given.data() + (size_t) i * 16;
            c.ep_dn[i] = given.data() + (size_t) i * 16 + 8;
        }
        check(!pairs_name_their_slot(c), "a shared block leaves a seated expert naming bytes instead of its seat");

        // FNX_L2_DROP_HOST: the block goes back, so this card's host tables say nothing for these entries any more,
        // and every address inside those bytes is gone - including the one a seat still names. A pair that points is
        // exactly what the old bar called fine, which is why both 2080 Ti take the same Out Of Range Address: the
        // block is Mapped | Portable, so both cards were handed the same UVA.
        for (int i = 0; i < kNexp; ++i) c.give_back(i);
        q2::ReadRanges live = live_of(c, given.data(), given.size(), true);
        long long healed = 0, unnameable = 0, wrongpair = 0;
        run_guard_pair(c, live, healed, unnameable, wrongpair);
        check(healed == kNexp && unnameable == 0 && wrongpair == 0,
              "a seated expert naming a freed block is repaired, and so is a parked one");
        check(invariant_holds(c), "after the repair every seat names its own row again, and a dropped expert names nothing");
        healed_total += healed;
        unnameable_total += unnameable;
        wrongpair_total += wrongpair;

        // the same table one boundary later: nothing left to say, which is the state a healthy run stays in
        run_guard_pair(c, live, healed, unnameable, wrongpair);
        check(healed == 0 && unnameable == 0 && wrongpair == 0, "a repaired table costs the next pass nothing");

        // promote in "empty" mode: the banks come back mapped and every seat unclaimed, and the freed block is
        // already gone. The tables still name rows - counted, not rewritten, because a seat is not the guard's to
        // hand out - and the refill that follows gives each of them a row of their own.
        int named_a_row = 0;
        for (int i = 0; i < kNidx; ++i)
            if (c.slot_of[i] >= 0) ++named_a_row;
        for (int i = 0; i < kNidx; ++i) c.slot_of[i] = -1;
        run_guard_pair(c, live, healed, unnameable, wrongpair);
        check(wrongpair == named_a_row && healed == 0 && unnameable == 0,
              "an empty promote counts the rows its seats went quiet about, and rewrites none of them");
        long long filled = 0;
        refill_unclaimed(c, filled);
        check(filled == seats_of(c), "the refill takes every seat the promote left behind");
        check(resident(c) == seats_of(c) && invariant_holds(c), "and each seat goes to exactly one expert's row");
        run_guard_pair(c, live, healed, unnameable, wrongpair);
        check(healed == 0 && unnameable == 0 && wrongpair == 0, "a refilled pool is silent, dead block and all");

        // cycle two, the shape chapter 2 of the run reaches: a second demote, a second block back, and an entry that
        // still holds a seat left naming the FIRST block - freed a cycle ago. bad=0 healed=0 unnameable=0 is what a
        // null-only test prints here while the card is already reading a dead address.
        for (int i = 5; i < kNidx; ++i) device_park(c, i);
        check(resident(c) == 5, "the second demote leaves exactly the seats it meant to");
        std::vector<char> given2(512, 0);
        for (int i = 5; i < kNexp; ++i) {
            c.give_back(i);
            c.ep_gu[i] = given2.data() + (size_t) i * 16;
            c.ep_dn[i] = given2.data() + (size_t) i * 16 + 8;
        }
        c.ep_gu[0] = given.data();
        c.ep_dn[0] = given.data() + 8;
        check(!invariant_holds(c), "a seated expert left on a block freed one cycle ago breaks the bar again");
        q2::ReadRanges live2 = live_of(c, given.data(), given.size(), true);
        live2.add_coarse(given2.data(), given2.size());
        live2.add_dead(given2.data(), given2.size());
        run_guard_pair(c, live2, healed, unnameable, wrongpair);
        check(healed == 4 && unnameable == 0 && wrongpair == 0,
              "the stale alias and the freshly freed rows are answered in the same pass");
        check(invariant_holds(c), "cycle two ends with every seat naming its own row");
        healed_total += healed;
        unnameable_total += unnameable;
        wrongpair_total += wrongpair;
        run_guard_pair(c, live2, healed, unnameable, wrongpair);
        check(healed == 0 && unnameable == 0 && wrongpair == 0, "and the second cycle has nothing left to repair");
        refill_unclaimed(c, filled);
        check(filled == (long long) (seats_of(c) - 5), "2q fills the seats a demote let go, and only those");
        check(invariant_holds(c), "the pool is full and named again, which is the state that keeps 2q on");
    }

    // ---- 6. a recorded hand-back has to outrank the span that covers it ----------------------
    {
        Card c;
        std::vector<char> given(256, 0);
        const int i = 2, slot = c.s0[0] + 3;
        c.slot_of[i] = slot;
        c.ep_gu[i] = given.data() + 32;
        c.ep_dn[i] = given.data() + 40;
        c.give_back(i);
        const char* wg = nullptr;
        const char* wd = nullptr;
        // asked without the drop's record: the alias sits inside the span drawn around the addresses the host tables
        // still name, so it looks alive - counted, nothing written, and the dead address stays in the table. That is
        // the state a guard that only knows spans dies in.
        q2::ReadRanges blind = live_of(c, given.data(), given.size(), false);
        check(guard_one(c, blind, i, &wg, &wd) == -2, "an alias no one recorded as freed is only counted");
        check(wg == c.ep_gu[i] && wd == c.ep_dn[i], "and the counted entry writes nothing: the dead address survives it");
        // the same pair once the hand-back is written down: the proof beats its own span, and both halves move
        q2::ReadRanges told = live_of(c, given.data(), given.size(), true);
        wg = nullptr;
        wd = nullptr;
        check(guard_one(c, told, i, &wg, &wd) == 4, "a recorded hand-back outranks the coarse span that covers it");
        check(wg == c.row_of(i, slot) && wd == c.row_of(i, slot) + c.dn_at(i), "and both halves go to the row that seat owns");
    }

    // ---- 7. an address somebody else took back is alive --------------------------------------
    {
        Card c;
        std::vector<char> given(256, 0);
        const int i = 2, slot = c.s0[0] + 3;
        c.slot_of[i] = slot;
        c.ep_gu[i] = given.data() + 32;
        c.ep_dn[i] = given.data() + 40;
        q2::ReadRanges reused = live_of(c, given.data(), given.size(), true);
        reused.add(given.data(), given.size());   // a new allocation holds those bytes now
        const char* wg = nullptr;
        const char* wd = nullptr;
        check(guard_one(c, reused, i, &wg, &wd) == -2, "a reused address is somebody's bytes, dead list or not");
    }

    // ---- 8. live bytes that are simply not this entry's pair ---------------------------------
    {
        Card d;
        const int i = 0, slot = d.s0[0] + 1;
        d.slot_of[i] = slot;
        d.ep_gu[i] = d.row_of(i, d.s0[0]);   // a neighbouring seat's row: live, and another expert's
        d.ep_dn[i] = d.row_of(i, d.s0[0]) + d.dn_at(i);
        const char* keep_gu = d.ep_gu[i];
        const char* keep_dn = d.ep_dn[i];
        long long healed = 0, unnameable = 0, wrongpair = 0;
        run_guard_pair(d, live_of(d, nullptr, 0, false), healed, unnameable, wrongpair);
        check(wrongpair == 1 && healed == 0 && unnameable == 0, "a live pair in the wrong seat is counted, not rewritten");
        check(d.ep_gu[i] == keep_gu && d.ep_dn[i] == keep_dn, "the guard does not decide who owns a seat");
        wrongpair_total += wrongpair;
    }

    // ---- 9. the pair bar the other callers still ask ------------------------------------------
    {
        Card c;
        lay_out_full(c);
        const char* wg = nullptr;
        const char* wd = nullptr;
        bool quiet = true;
        for (int i = 0; i < kNidx; ++i)
            if (q2::heal_slot_row<const char*>(c.rows(i), (long long) c.slot_of[i], c.ep_gu[i], c.ep_dn[i], &wg, &wd) != 0)
                quiet = false;
        check(quiet, "the pair bar still finds nothing wrong with a boot layout");
    }

    // ---- 10. what arm() records, and what it refuses to record ------------------------------
    {
        Card c;
        std::vector<char> given(512, 0);
        lay_out_full(c);
        for (int i = 0; i < kNexp; ++i) {
            c.ep_gu[i] = given.data() + (size_t) i * 16;
            c.ep_dn[i] = given.data() + (size_t) i * 16 + 8;
        }
        for (int i = 0; i < kNexp; ++i) c.give_back(i);
        const q2::ReadRanges live = live_of(c, given.data(), given.size(), true);
        // the first look at load time: it writes no table, and it calls exactly the handed-back aliases dead.
        // Everything else it saw - the boot layout the model arranged - it marks as this run's own
        std::vector<unsigned char> exempt;
        long long dead_alias = 0;
        run_guard_baseline(c, live, exempt, dead_alias);
        check(dead_alias == kNexp, "arm's first look names every alias a drop left behind");
        bool any_exempt = false;
        for (int i = 0; i < kNidx; ++i)
            if (exempt[(size_t) i]) any_exempt = true;
        check(!any_exempt, "and it exempts nothing that this run may still have to repair");
        // the pass right behind it, on the same mirrors: the dead aliases go, and the run never reads one in a window
        long long healed = 0, unnameable = 0, wrongpair = 0;
        run_guard_exempt(c, live, exempt, healed, unnameable, wrongpair);
        check(healed == kNexp && unnameable == 0 && wrongpair == 0,
              "the repair that follows arm acts on the dead aliases and nothing else");
        check(invariant_holds(c), "so no table reaches a window still naming bytes that were given back");
        healed_total += healed;
        unnameable_total += unnameable;
        wrongpair_total += wrongpair;

        // the other half of the contract: a finding the model itself arranged IS recorded, and the pass behind arm
        // leaves it exactly as the run has been answering from it. A missing gate|up half over a live down half is
        // that shape - the policy never wrote that pair, so it is not the policy's to invent one for
        Card b;
        lay_out_full(b);
        const int m = 4;
        b.ep_gu[m] = nullptr;
        std::vector<unsigned char> exempt2;
        long long dead_alias2 = 0;
        run_guard_baseline(b, live_of(b, nullptr, 0, false), exempt2, dead_alias2);
        check(dead_alias2 == 0, "with no hand-back written down, arm's first look calls nothing dead");
        check(exempt2[m], "the layout the model arranged is recorded as the run's own");
        const char* keep_gu = b.ep_gu[m];
        const char* keep_dn = b.ep_dn[m];
        run_guard_exempt(b, live_of(b, nullptr, 0, false), exempt2, healed, unnameable, wrongpair);
        check(healed == 0 && unnameable == 0 && wrongpair == 0, "and the pass behind arm rewrites none of it");
        check(b.ep_gu[m] == keep_gu && b.ep_dn[m] == keep_dn, "the boot layout survives arm exactly as it was");
    }

    // ---- 11. the two gates one boundary reads: a lease closes the round, rows out closes trading -----
    {
        // trade_allowed() and refill_allowed() (l2_table_guard.hpp) are what boundary() asks at l2_offload.cu:2118
        // and again at :2163. They are two questions, and the 8002 run paid for the difference: while a demote is
        // still parking rows, or an empty promote is still leaving mapped seats unclaimed, filling a seat moves no
        // expert's numbers but a trade moves four, and the copy that reads a trade's page-locked pair runs on the
        // card's own streams.
        check(q2::trade_allowed(0, 0), "a mapped, unleased arena trades");
        check(!q2::trade_allowed(43, 0), "a demote with 43 rows out closes the trade");
        check(!q2::trade_allowed(1, 0), "and one row out is enough to close it");
        check(!q2::trade_allowed(0, 1), "a bank lease closes it too");
        check(q2::refill_allowed(0, 0), "a mapped arena takes its seats back");
        check(q2::refill_allowed(43, 0), "and an arena that is part out does too: an empty seat is the borrower's leftover");
        check(!q2::refill_allowed(0, 1), "but a lease closes the refill with everything else");
        check(!q2::refill_allowed(43, 1), "and a lease over an arena that is part out closes it the same way");

        // The desk's boundary, in the shipped order: the due pairs first (commit, or requeue while the trade gate is
        // shut - l2_q2_core.hpp:284-292), then the refill a hand-back left behind, then the select that stages the
        // next trade. rows_out is what l2_banks hands over; lease is the bank table's lease.
        Card c;
        lay_out_full(c);
        const int full = resident(c);
        long long rows_out = 0;
        long long committed = 0, filled = 0, requeued = 0, staged = 0;
        long long committed_while_out = 0, refills_while_out = 0, rounds = 0;
        bool invariant = true;

        auto seats_free = [&c]() {
            int free_seats = 0;
            for (int p = 0; p < kPools; ++p)
                for (int sd = c.s0[p]; sd < c.s0[p] + c.n[p]; ++sd) {
                    bool taken = false;
                    for (int j = 0; j < kNidx; ++j)
                        if (c.slot_of[j] == sd) taken = true;
                    if (!taken) ++free_seats;
                }
            return free_seats;
        };
        auto round = [&](long long lease, long long due) {
            ++rounds;
            if (!q2::refill_allowed(rows_out, lease)) return;   // a lease closes the round outright
            const bool trade = q2::trade_allowed(rows_out, lease);
            if (due > 0) {
                if (!trade) {
                    requeued += due;
                } else {
                    // a committed pair, as commit() leaves it: one resident out to its page-locked row, one newcomer
                    // into the seat that row's owner just gave back
                    int victim = -1, incomer = -1, pool = 0;
                    for (int j = 0; j < kNidx && victim < 0; ++j)
                        if (c.slot_of[j] >= 0 && j % 4 != 0) {
                            victim = j;
                            pool = c.pool_of(j);
                        }
                    for (int j = 0; j < kNidx && incomer < 0; ++j)
                        if (c.slot_of[j] < 0 && c.pool_of(j) == pool) incomer = j;
                    if (victim >= 0 && incomer >= 0) {
                        const int sd = c.slot_of[victim];
                        device_park(c, victim);
                        device_promote(c, incomer, sd);
                    }
                    ++committed;
                    if (rows_out > 0) ++committed_while_out;
                }
            }
            long long got = 0;
            if (rows_out > 0) {
                refill_unclaimed(c, got);
                if (got > 0) {
                    filled += got;
                    ++refills_while_out;
                    rows_out -= got;
                    if (rows_out < 0) rows_out = 0;
                }
            }
            if (trade && !(got > 0 && seats_free() > 0)) ++staged;
        };

        for (int cycle = 0; cycle < 2 && invariant; ++cycle) {
            // (a) the demote: part of the arena is handed back and its experts answer from RAM again
            rows_out = 0;
            for (int j = 0; j < kNidx; ++j)
                if ((j + cycle) % 3 == 0 && c.slot_of[j] >= 0) {
                    device_park(c, j);
                    ++rows_out;
                }
            check(invariant_holds(c), "a demote leaves every entry naming its own bytes or none");
            check(seats_free() == rows_out && rows_out > 0, "and it really did leave mapped seats unclaimed");

            // (b) promote in "empty" mode: the banks come back mapped with nobody in them. The borrower has gone, so
            //     only the refill takes the seats - and the trade gate stays shut the whole time.
            for (int r = 0; r < 8 && rows_out > 0; ++r) {
                round(0, 4);
                if (!invariant_holds(c)) invariant = false;
            }
            check(rows_out == 0, "the refill took every seat an empty promote left behind");
            check(resident(c) == full, "so residency recovered without one trade being committed");

            // (c) the arena whole again: the normal 2Q round, stage then commit, the way the run resumes it
            for (int r = 0; r < 24; ++r) {
                round(0, 3);
                if (!invariant_holds(c)) invariant = false;
            }
            // and a lease crossing while all of that is going on: the whole boundary stands down, tables and all
            const long long committed_at_lease = committed, filled_at_lease = filled;
            round(1, 3);
            check(committed == committed_at_lease && filled == filled_at_lease, "a lease stops the round outright");
            check(invariant_holds(c), "and the tables are untouched across it");
        }
        check(invariant, "every round of two demote / empty-promote cycles kept the pair rule");
        check(committed_while_out == 0, "no trade was ever committed while part of the arena was out");
        check(refills_while_out > 0, "while rows were out the refill kept going, which is what recovered residency");
        check(committed > 0 && staged > 0, "and trading resumed as soon as the arena was mapped whole again");
        std::printf("l2_table_guard_test desk: rounds=%lld committed=%lld requeued=%lld staged=%lld filled=%lld\n",
                    rounds, committed, requeued, staged, filled);
    }

    // ---- 12. the card's own refusals, and the address a null test cannot see ----------------------
    {
        // k_cache_copy (kernels.cu:1920-1925) and its deferred twin on b.st_tail (kernels.cu:2000-2005) read the
        // page-locked pair an ENTIRE WINDOW after cache_plan checked it (moe.cuh:112), and k_dmz_commit
        // (kernels.cu:1958) with its twin (kernels.cu:2024) publishes the seat behind that copy. A dropped-host
        // commit is the one place that pair changes owner mid-window. The desk runs both answers: with the launch
        // asking pair_live() first, and without it.
        auto copy_then_publish = [](Card& c, int i, int seat, const char* pair_gu, const char* pair_dn, bool guarded,
                                    bool* touched, bool* claimed) {
            *touched = false;
            *claimed = false;
            if (guarded && !q2::pair_live(pair_gu, pair_dn)) return;   // the copy skips, and so does the publish
            *touched = true;
            device_promote(c, i, seat);
            *claimed = true;
        };

        Card c;
        lay_out_full(c);
        int seat = -1;
        for (int j = 0; j < kNexp && seat < 0; ++j)
            if (c.slot_of[j] >= 0 && j % 4 != 0) {
                seat = c.slot_of[j];
                device_park(c, j);
            }
        check(seat >= 0, "the desk has one unclaimed seat to hand a newcomer");
        const int incomer = kNexp - 1;   // pool 0, no seat: the parked row a refill or a trade is promoting
        check(c.slot_of[incomer] < 0 && c.pool_of(incomer) == c.pool_of(0), "and the newcomer belongs to that pool");

        // (a) the pair a dropped-host commit has already turned into nothing
        bool touched = false, claimed = false;
        copy_then_publish(c, incomer, seat, nullptr, nullptr, true, &touched, &claimed);
        check(!touched && !claimed, "the guarded launch never reads a pair that went away");
        check(c.slot_of[incomer] < 0, "and it leaves the seat unclaimed rather than naming bytes nobody copied");
        long long healed = 0, unnameable = 0;
        int worst = 0;
        run_guard(c, healed, unnameable, worst);
        check(healed == 0 && unnameable == 0, "so the table guard has nothing to repair behind the refusal");
        check(invariant_holds(c), "and the hole it leaves is first-tier room, not a fault");

        Card b;
        lay_out_full(b);
        copy_then_publish(b, incomer, seat, nullptr, nullptr, false, &touched, &claimed);
        check(touched && claimed, "the launch that never asks would have read page zero and claimed the seat");
        healed = unnameable = 0;
        worst = 0;
        run_guard(b, healed, unnameable, worst);
        check(healed == 0 && unnameable == 0, "and the pair rule alone cannot see that the row was never filled");
        check(b.slot_of[incomer] == seat, "so the run would answer from bytes no copy ever wrote");

        // (b) the address the field actually died on: NOT null, and gone anyway. A null test hands it straight to
        //     the copy; only the ranges the card can still vouch for call it dead.
        Card d;
        lay_out_full(d);
        std::vector<char> handed_back(96, 0);
        for (int j = 0; j < kNexp; ++j)
            if (d.slot_of[j] >= 0 && j % 4 != 0) device_park(d, j);
        const int stale = kNexp - 1;
        d.ep_gu[stale] = handed_back.data();
        d.ep_dn[stale] = handed_back.data() + 32;
        const q2::ReadRanges live = live_of(d, handed_back.data(), handed_back.size(), true);
        check(q2::pair_live(d.ep_gu[stale], d.ep_dn[stale]), "a dropped block leaves a NON-null address to read");
        check(!live.covers(d.ep_gu[stale]), "and the card's own ranges are the only thing that calls it gone");
        const char* wg = nullptr;
        const char* wd = nullptr;
        check(guard_one(d, live, stale, &wg, &wd) == 4, "the pair bar answers with the host pair, both halves");
        d.give_back(stale);
        check(guard_one(d, live, stale, &wg, &wd) == 4, "and still answers when the hand-back left no host pair");
    }

    if (fails == 0)
        std::printf("ok (0 failures)\n");
    else
        std::printf("%d failure(s)\n", fails);
    std::printf("l2_table_guard_test: walk entries=%d pools=%d healed_total=%lld unnameable_total=%lld wrongpair_total=%lld\n",
                kNidx, kPools, healed_total, unnameable_total, wrongpair_total);
    return fails;
}
