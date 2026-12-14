// The bar every writer of a card's expert tables has to clear, written once so the policy, its repair and the CPU
// desk test all ask the same question the same way:
//
//   a slot number and a row pointer are ONE pair. An expert the first tier holds (slot_of[i] >= 0) is read straight
//   out of that slot - moe.cuh:364 keeps the job on this card, and moe_expert() (moe_w.cuh:9) hands back w.ep[e]
//   with no null check at all. So ep_gu[i] / ep_dn[i] must name pool[p] + (slot - s0[p]) * slot_bytes[p]
//   (the same row the swap kernels derive, kernels.cu:1929), and a slot that names nothing is a warp faulting on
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

}  // namespace q2
}  // namespace l2
}  // namespace fnx
