// The bar every writer of a card's expert tables has to clear, written once so the policy, its repair and the CPU
// desk test all ask the same question the same way:
//
//   a slot number and a row pointer are ONE pair. An expert the first tier holds (slot_of[i] >= 0) is read straight
//   out of that slot - moe.cuh:364 keeps the job on this card, and moe_expert() (moe_w.cuh:9) hands back w.ep[e]
//   with no null check at all. So ep_gu[i] / ep_dn[i] must name pool[p] + (slot - s0[p]) * slot_bytes[p]
//   (the same row the swap kernels derive, kernels.cu:1938), and a slot that names nothing is a warp faulting on
//   page zero: on 2080 Ti that is Xid 13 "Out Of Range Address" under "window sync".
//
// Nothing here decides policy; it answers "can this row be named, and if it is missing, what must it become".
#pragma once

#include <cstddef>

namespace fnx {
namespace l2 {
namespace q2 {

// One pool of one card, the way ExpertCache describes it (model.hpp:103-105): slots are numbered across every pool
// at once, so a pool owns the half-open range [first, first + count) and row s starts (s - first) * row_bytes into
// it. dn_at is the pool's dn_off: the down slice begins that far after the gate|up slice, in a slot as in a row.
struct PoolRows {
    const char* base = nullptr;
    long long first = 0, count = 0;
    size_t row_bytes = 0, dn_at = 0;

    bool ok() const { return base != nullptr && count > 0 && row_bytes > 0; }
    const char* row_of(long long s) const { return base + (size_t) (s - first) * row_bytes; }
    bool holds(const char* p) const { return p != nullptr && p >= base && p < base + (size_t) count * row_bytes; }
    // A row is only a row if the down slice fits inside it. Every caller checks this before it lays a pool out
    // (l2_offload.cu:2572, :907, :3451: slot_bytes must be dn_off plus a non-zero down size), so a pool that says
    // otherwise cannot name a whole row - and a dn_at of the whole row would put the down half in the NEXT
    // expert's slot, which is a fault waiting for a quiet round rather than an answer.
    bool rows_whole() const { return ok() && dn_at > 0 && dn_at < row_bytes; }
};

// A table entry's answer. 0 means leave it exactly as it is - including a null pair for an expert with no slot,
// which is the honest encoding (the job goes to the tier or to RAM, not to this card). 1, 2 or 3 say which half is
// missing and have filled want_gu / want_dn with the row that slot owns. -1 means the row cannot be named at all:
// report it, write nothing, because inventing an address is how a wrong one becomes a fault a thousand rounds later.
//
// A pair that already names two places is never rewritten. arm() takes a baseline of the model's own arrangement
// (audit_tables, l2_offload.cu:604) and a table that has worked for this run is no business of ours.
template <class Ptr>
int heal_slot_row(const PoolRows& pr, long long slot, Ptr gu, Ptr dn, Ptr* want_gu, Ptr* want_dn) {
    if (want_gu) *want_gu = gu;
    if (want_dn) *want_dn = dn;
    if (slot < 0) return 0;
    if (gu != nullptr && dn != nullptr) return 0;
    if (!pr.rows_whole()) return -1;
    if (slot < pr.first || slot >= pr.first + pr.count) return -1;
    // The slot is the authority, not the surviving half: audit rule slotptr (l2_offload.cu:613-614) says an expert
    // that holds a slot is read out of THAT slot, and that an address merely somewhere inside the pool is a
    // different expert's slot. So a half inside this pool anchors the pair to this pool, and the row written is the
    // row the slot owns - never the row the surviving half happens to sit in.
    if (gu == nullptr && dn == nullptr) {
        const char* row = pr.row_of(slot);
        if (want_gu) *want_gu = (Ptr) row;
        if (want_dn) *want_dn = (Ptr) (row + pr.dn_at);
        return 3;
    }
    if (gu == nullptr) {
        // A pointer from another pool (or a page-locked row) is not ours to complete - that arrangement is the
        // model's, and exempted, not repaired.
        if (!pr.holds((const char*) dn)) return -1;
        if (want_gu) *want_gu = (Ptr) pr.row_of(slot);
        return 1;
    }
    if (!pr.holds((const char*) gu)) return -1;
    if (want_dn) *want_dn = (Ptr) (pr.row_of(slot) + pr.dn_at);
    return 2;
}

// May a commit publish "this expert follows the page-locked row" (a null pair in the device tables) for an expert?
// Only while it holds no first-tier slot - and only while the answer is the card's own, not a mirror that was read
// before the card moved the slot underneath it (cache_plan promotes mid-window, moe.cuh:155-157).
inline bool may_publish_null(long long live_slot) { return live_slot < 0; }

// Whether a boundary may TRADE (move a resident expert out and a newcomer in) and whether it may still FILL the
// seats a bank hand-back left empty. Two different questions, and the 2080 Ti proved the difference:
//   lease  - part of the arena is being remapped. The bank table itself changes, so the whole boundary stands down.
//   out    - rows are simply not mapped right now: a demote is still parking them, or a promote in "empty" mode has
//            handed mapped seats back unclaimed. Filling such a seat writes no expert's numbers, so it goes on;
//            trading does, and the copy that reads a trade's page-locked row runs on the card's own streams
//            (k_cache_copy, kernels.cu:1920-1925, and its deferred twin on b.st_tail, kernels.cu:2000-2005),
//            which this boundary has no way to wait for. Trading inside that window is what put both cards at one
//            address under Xid 13 "Out Of Range Address".
inline bool trade_allowed(long long rows_out, long long lease) { return lease <= 0 && rows_out <= 0; }
// Filling a seat asks the lease and nothing else: rows_out is on purpose not consulted, because an unclaimed seat
// is exactly what the next hot expert goes into, and no expert's numbers move while it does.
inline bool refill_allowed(long long rows_out, long long lease) { (void) rows_out; return lease <= 0; }

// Whether an expert's page-locked pair still exists at all: the one question a card's deferred L1 copy has to answer
// before it reads (kernels.cu:1920-1925, :2000-2005), and the publish behind it has to answer before it makes an
// unfilled slot visible (kernels.cu:1958, :2024). A null pair is only half the story - see ReadRanges for the
// address that is NOT null and still gone - but reading one is the same fault, and the plan that checked this an
// entire window ago cannot answer it any more.
inline bool pair_live(const char* gu, const char* dn) { return gu != nullptr && dn != nullptr; }

// Which bytes a card may still be handed as an address, right now, as live ranges. The slot answers "what MUST this
// entry name"; it cannot answer "is the address the entry DOES name still somebody's bytes". A bank that has been
// unmapped, a page-locked block that a drop gave back (l2_offload.cu's drop_host) and a seat that moved under the
// table all leave a NON-null address behind, and only the ranges the card itself still holds tell those apart from a
// row - a freed alias is the fault the 2080 Ti dies on, and it is not page zero, so a null test cannot see it coming.
//
// Added in insertion order and scanned linearly: a card's own list is its pools, the page-locked rows the policy
// reserved, the smaller blocks a drop laid down and one span over the addresses the card's own host tables name.
// Never enough to want a sorted index. A list that runs out says so, and then every address it was asked about
// counts as live - an unknown set of ranges must not rewrite a table that may well be working.
//
// The three lists are not the same kind of fact, so they are kept apart rather than merged:
//   live   - exact ranges the card itself still holds (a pool, a staged row, a block a drop laid down). Nothing
//            that was handed back is inside one, and nothing a later allocation reused a handed-back address for is
//            either, because those allocations are on this list too.
//   coarse - one span drawn around the addresses this card's own host tables name. The page-locked originals never
//            wrote their bounds down anywhere else, so this is the only way to call them alive - and it is exactly
//            wide enough to hide the block a drop gave back, which sits between the lowest and the highest address
//            the same tables still name. A coarse span therefore answers "alive" only when nothing contradicts it.
//   dead   - the ranges a drop actually handed back (drop_host records each cudaFreeHost it performs). This is the
//            only set here that can PROVE an address is gone, and it has to outrank coarse or the proof is swallowed.
struct ReadRanges {
    struct Span {
        const char* base = nullptr;
        size_t bytes = 0;
    };
    // A card's own worst case: one entry per pool, one per staged row, one per layer whose block a drop replaced,
    // plus the blocks a re-lay lays down later. Room for twice that, and a list that runs out fails open anyway.
    static const int kMaxLive = 192;
    static const int kMaxCoarse = 8;
    static const int kMaxDead = 192;
    Span live[kMaxLive];
    int n = 0;
    Span coarse[kMaxCoarse];
    int nc = 0;
    Span dead[kMaxDead];
    int nd = 0;
    bool complete = true;       // false: a live list ran out, so "not live" is not an answer this object can give
    bool dead_complete = true;  // false: the dead list ran out, so nothing here can prove an address is gone

    void add(const char* base, size_t bytes) {
        if (base == nullptr || bytes == 0) return;
        if (n >= kMaxLive) {
            complete = false;
            return;
        }
        live[n].base = base;
        live[n].bytes = bytes;
        ++n;
    }
    // The wide, only-approximate kind: alive unless something on the dead list says otherwise.
    void add_coarse(const char* base, size_t bytes) {
        if (base == nullptr || bytes == 0) return;
        if (nc >= kMaxCoarse) {
            complete = false;
            return;
        }
        coarse[nc].base = base;
        coarse[nc].bytes = bytes;
        ++nc;
    }
    // Bytes that were handed back. A reused address is possible - the allocator gives a block it freed to somebody
    // else - and that is why this list only denies coarse: an allocation still standing on the live list outvotes it.
    void add_dead(const char* base, size_t bytes) {
        if (base == nullptr || bytes == 0) return;
        if (nd >= kMaxDead) {
            dead_complete = false;
            return;
        }
        dead[nd].base = base;
        dead[nd].bytes = bytes;
        ++nd;
    }
    bool covers(const char* p) const {
        if (p == nullptr) return true;   // a null pair is the honest encoding, not an address to check
        for (int i = 0; i < n; ++i)
            if (p >= live[i].base && p < live[i].base + live[i].bytes) return true;
        for (int i = 0; i < nd; ++i)
            if (p >= dead[i].base && p < dead[i].base + dead[i].bytes) return false;
        if (!complete) return true;
        for (int i = 0; i < nc; ++i)
            if (p >= coarse[i].base && p < coarse[i].base + coarse[i].bytes) return true;
        return false;
    }
};

// The same bar, asked with the two extra questions a stale address needs: what this card's host tables say for the
// entry (the pair a demote writes, and the pair a drop turns into nothing), and which bytes are still alive.
//
// The codes are heal_slot_row's, with two additions. 4 means "neither half is the pair this entry should name, and
// at least one half names bytes that are gone" - so write BOTH halves: a half left behind is the address a warp
// faults on, and half a row is no better than none. -2 means both halves name live bytes that are simply not this
// entry's pair (a seat another expert holds, a copy that outlived the slot): counting that is ours, rewriting it is
// not, because the guard does not decide who owns a seat. 0, -1 and the silence over a pair that points are exactly
// as they were, so a table that has worked is still nobody's business.
template <class Ptr, class Live>
int heal_slot_row_pair(const PoolRows& pr, const Live& live, long long slot, Ptr gu, Ptr dn, Ptr host_gu,
                       Ptr host_dn, Ptr* want_gu, Ptr* want_dn) {
    if (want_gu) *want_gu = gu;
    if (want_dn) *want_dn = dn;
    if (slot < 0) {
        // No slot: the pair the card's host tables name is the answer (kernels.cu:2091, moe.cuh:157), and a null
        // pair is the honest encoding of "nobody reads this entry in place". Anything else that still names live
        // bytes is an arrangement, not a fault - but an address inside a block that no longer exists IS the fault,
        // and the host pair is the only truthful thing to put in its place.
        if ((const char*) gu == (const char*) host_gu && (const char*) dn == (const char*) host_dn) return 0;
        if (gu == nullptr && dn == nullptr) return 0;
        // A host pair that is only half a pair cannot improve anything: leave that to the audit's nullpair rule.
        if ((host_gu == nullptr) != (host_dn == nullptr)) return 0;
        if (gu != nullptr && dn != nullptr && live.covers((const char*) gu) && live.covers((const char*) dn)) return -2;
        if (want_gu) *want_gu = host_gu;
        if (want_dn) *want_dn = host_dn;
        return 4;
    }
    const bool nameable = pr.rows_whole() && slot >= pr.first && slot < pr.first + pr.count;
    if (!nameable) {
        // No row of ours to name from: a pair that points stays (the model's arrangement, as before), and a half
        // pair is reported rather than guessed at - which is also how a seat of another pool gets answered.
        if (gu != nullptr && dn != nullptr) return 0;
        return -1;
    }
    const char* row = pr.row_of(slot);
    if ((const char*) gu == row && (const char*) dn == row + pr.dn_at) return 0;   // exactly what this slot owns
    const bool gu_live = live.covers((const char*) gu);
    const bool dn_live = live.covers((const char*) dn);
    if (gu == nullptr || dn == nullptr) {
        const char* surv = gu != nullptr ? (const char*) gu : (const char*) dn;
        if (pr.holds(surv)) {
            // heal_slot_row's answer, unchanged: the slot is the authority, the survivor only anchors the pool.
            if (want_gu && gu == nullptr) *want_gu = (Ptr) row;
            if (want_dn && dn == nullptr) *want_dn = (Ptr) (row + pr.dn_at);
            return gu == nullptr ? 1 : 2;
        }
        // The survivor sits outside this pool. Live bytes means an arrangement this guard does not own (reported,
        // nothing written); bytes that are gone means the slot is all there is, and the slot says this row.
        if (gu_live || dn_live) return -1;
        if (want_gu) *want_gu = (Ptr) row;
        if (want_dn) *want_dn = (Ptr) (row + pr.dn_at);
        return 4;
    }
    if (gu_live && dn_live) return -2;                       // live bytes, wrong pair: counted, never rewritten
    if (want_gu) *want_gu = (Ptr) row;
    if (want_dn) *want_dn = (Ptr) (row + pr.dn_at);
    return 4;                                                // at least one half is gone: put the whole pair back
}

}  // namespace q2
}  // namespace l2
}  // namespace fnx
