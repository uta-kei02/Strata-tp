//  When a park block may go back to the host, and who might still be reading it.
//
//  A bank lease holds a demoted row's bytes in a plain pageable block (l2_banks.cu's std::malloc of MiB, so glibc
//  takes the span away from the process on free - munmap, not a poison). That is why a reader that arrives late is
//  reported as a READ fault at the head of the source range rather than as wrong numbers: the first 32 bytes of a
//  span the kernel already owns, inside libc's memcpy.
//
//  Two readers can still name those bytes after the row is live in the arena again:
//
//    - the cards' host tables. model.hpp:227's cpu_host_gu / cpu_host_dn are exactly what prefill.cu:1610-1621
//      latches into a stage copy, and stage_in (prefill.cu:1673) issues that copy later, on the pass's own thread.
//      The source is pageable, so the copy engine never touches it: the issuing thread's memcpy does. An entry that
//      still says "block + offset" is therefore a read of the block by whoever runs that table.
//    - a round somebody is inside. The address was a VALUE copied out of the table before the table went back, so
//      handing the entry home does not stop that reader - only its round ending does. That is the decode tier's
//      host MoE workers on one side (dec::host_idle) and the prompt pass on the other (pf::pass_active, because a
//      pass latches its list at plan time and copies from it layer by layer afterwards).
//
//  So the release question has three parts and every caller asks all three: the entry is home (give_back_entry),
//  no entry anywhere in the run names a byte inside the block (refs_inside), and the run is standing still
//  (Standstill). Anything else PARKS the block - it stays allocated, stays counted against the lease's RAM, and is
//  asked again at a quieter boundary. A lease holding memory is a worse draw; a process dying in a memcpy is a worse
//  bug, and the two are not the same risk.
//
//  The ring below is the net under that rule and the diagnosis of it. Every span the rule did let go is recorded,
//  and the prompt path asks one lock-free question per staged copy - "is this source inside a block the lease has
//  already let go?" - so a window the gate missed is named at the moment it would otherwise have faulted. Fixed
//  size, no allocation, never grown: a probe that can eat RAM is worse than the bug it watches.
#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>

namespace fnx {
namespace l2 {
namespace banks {

// Is every reader of a park block out of the round that could still be holding its address?
//   workers_out - the decode tier's host MoE workers. True when the decode tier is off: then the lease's device
//                 syncs are the whole standstill, and there is no worker left to be inside anything.
//   pass_out    - the prompt path. True while no pass guard is open, since a pass reads what it latched later and
//                 on its own stream.
// Each half has covered a real window on its own, so the rule ANDs them rather than preferring one.
struct Standstill {
    bool workers_out = false;
    bool pass_out = false;

    bool holds() const { return workers_out && pass_out; }
};

// May this block be freed right now?
//   entry_back - the lease's own table entries went home. Someone else's value in one of them means a card is
//                reading through an arrangement we did not make and may not change under it;
//   quiet      - the standstill above, read at the moment of the decision (not "was quiet a moment ago");
//   live_refs  - how many entries of the model's host tables point inside the block (refs_inside).
// Answering false is not a failure: it says park the block and ask again at a boundary that is quieter.
inline bool may_let_go(bool entry_back, const Standstill& quiet, int live_refs) {
    return entry_back && quiet.holds() && live_refs == 0;
}

// How many of these table entries name a byte inside [base, base + bytes)? A null entry names nothing, and the end
// of the span is outside it - which is the whole reason the range is half-open. The caller walks every card's gu
// and dn vector because those two arrays are what a stage copy is built out of.
inline int refs_inside(const char* const* entries, size_t n, const char* base, size_t bytes) {
    if (entries == nullptr || base == nullptr || bytes == 0) return 0;
    const char* end = base + bytes;
    int hits = 0;
    for (size_t k = 0; k < n; ++k) {
        const char* v = entries[k];
        if (v != nullptr && v >= base && v < end) ++hits;
    }
    return hits;
}

// One host block the rule would not let go. Kept with the size it was given so a later standstill can hand it back
// and take the right number off the lease's RAM tally: `tally` is the accounting unit (the demote's `need`), not
// the malloc span, because a one-shot lane's block is as wide as the arena row it packed.
struct Parked {
    char* base = nullptr;
    size_t bytes = 0;
    size_t tally = 0;
};

// The let-go window: a fixed ring of spans the lease has handed back, so a stage copy can ask whether its source is
// one of them. Writers are the lease's own hand-backs, always under the lease mutex; the reader is the prompt path,
// which may never take that mutex (the order is lease -> table, never table -> lease). A seqlock over 32 slots
// gives that: the reader takes two atomic loads when the address is nowhere near a freed span, which is every pass
// that never saw a bank move.
class LetGoRing {
  public:
    static constexpr int kSlots = 32;

    // A span the lease has just freed.
    void note_let_go(const void* base, size_t bytes) {
        if (base == nullptr || bytes == 0) return;
        begin_write();
        const int at = next_;
        next_ = (next_ + 1) % kSlots;
        slot_[at].first.store((uintptr_t) base, std::memory_order_relaxed);
        slot_[at].bytes.store(bytes, std::memory_order_relaxed);
        rewrite_window();
        ++records_;
        end_write();
    }

    // The same addresses are live again - a new park block over a span the allocator handed back. Stop calling them
    // let go: an allocated address is a source a copy may read, and a probe that skipped one would leave the stage
    // half-filled with nobody the wiser. Overlap rather than equality, because the allocator splits blocks.
    void note_taken(const void* base, size_t bytes) {
        if (base == nullptr || bytes == 0) return;
        begin_write();
        const uintptr_t lo = (uintptr_t) base, hi = lo + (uintptr_t) bytes;
        for (int k = 0; k < kSlots; ++k) {
            const uintptr_t s = slot_[k].first.load(std::memory_order_relaxed);
            if (s == 0) continue;
            const uintptr_t e = s + slot_[k].bytes.load(std::memory_order_relaxed);
            if (s < hi && lo < e) slot_[k].first.store(0, std::memory_order_relaxed);
        }
        rewrite_window();
        end_write();
    }

    // Is p inside a span this lease let go and nobody has taken back since? Never a wait, never an allocation.
    bool covers(const void* p) const {
        if (p == nullptr) return false;
        const unsigned long long s0 = seq_.load(std::memory_order_acquire);
        if ((s0 & 1ULL) != 0) return false;   // a hand-back is rewriting the ring; not this reader's answer
        const uintptr_t a = (uintptr_t) p;
        if (a < lo_.load(std::memory_order_relaxed) || a >= hi_.load(std::memory_order_relaxed)) return false;
        bool hit = false;
        for (int k = 0; k < kSlots; ++k) {
            const uintptr_t s = slot_[k].first.load(std::memory_order_relaxed);
            if (s == 0) continue;
            if (a >= s && a < s + slot_[k].bytes.load(std::memory_order_relaxed)) {
                hit = true;
                break;
            }
        }
        // A ring rewritten while it was walked answered about a state that no longer holds. "Not let go" is the
        // honest reply: the writer either gave the span back to somebody (live bytes, so the copy is right to run)
        // or recorded a different one, and this address was not in it.
        return hit && seq_.load(std::memory_order_acquire) == s0;
    }

    // how many spans the ring is holding right now, and how many hand-backs it has remembered since setup
    int held() const {
        const unsigned long long s0 = seq_.load(std::memory_order_acquire);
        if ((s0 & 1ULL) != 0) return -1;
        int n = 0;
        for (int k = 0; k < kSlots; ++k)
            if (slot_[k].first.load(std::memory_order_relaxed) != 0) ++n;
        return seq_.load(std::memory_order_acquire) == s0 ? n : -1;
    }
    unsigned long long records() const { return records_.load(std::memory_order_relaxed); }

    // the arena is gone (or the desk is starting over): forget every span, keep the counter
    void reset() {
        begin_write();
        for (int k = 0; k < kSlots; ++k) {
            slot_[k].first.store(0, std::memory_order_relaxed);
            slot_[k].bytes.store(0, std::memory_order_relaxed);
        }
        next_ = 0;
        lo_.store(0, std::memory_order_relaxed);
        hi_.store(0, std::memory_order_relaxed);
        end_write();
    }

  private:
    struct Slot {
        std::atomic<uintptr_t> first{0};   // 0 = unused. Never a real address, so no block starts at page zero.
        std::atomic<size_t> bytes{0};
    };

    void begin_write() { seq_.fetch_add(1, std::memory_order_seq_cst); }   // odd: a writer is inside
    void end_write() { seq_.fetch_add(1, std::memory_order_acq_rel); }     // even: what it wrote is visible

    // The reader's one-branch answer: the union of the spans still in the ring. Recomputed on every write rather
    // than widened forever, so a long run with many hand-backs cannot turn the fast reject into a full scan.
    void rewrite_window() {
        uintptr_t lo = 0, hi = 0;
        for (int k = 0; k < kSlots; ++k) {
            const uintptr_t s = slot_[k].first.load(std::memory_order_relaxed);
            if (s == 0) continue;
            const uintptr_t e = s + slot_[k].bytes.load(std::memory_order_relaxed);
            if (lo == 0 || s < lo) lo = s;
            if (e > hi) hi = e;
        }
        lo_.store(lo, std::memory_order_relaxed);
        hi_.store(hi, std::memory_order_relaxed);
    }

    Slot slot_[kSlots];
    int next_ = 0;   // writer-only: the lease mutex is the lock that keeps it single-threaded
    std::atomic<uintptr_t> lo_{0}, hi_{0};
    std::atomic<unsigned long long> seq_{0};
    std::atomic<unsigned long long> records_{0};
};

}  // namespace banks
}  // namespace l2
}  // namespace fnx
