// engine/src/split/src/fill_arena.hpp - a card's pinned scratch for a row that is not in its cold pool yet, and the
// rule that says when a reused slot is safe to write again.
//
// Why a scratch at all (design A, logs/tmp/s8z_generalized_design_spec.md 改訂 1). Under FNX_ZERO_BOOT the two roads
// that seat an expert -- Engine::arena_refill (engine.cu:1635-1720) and Engine::zero_hydrate (engine.cu:1765-2057) --
// both ask expert_body(), which for a row nobody has cut yet calls l3_pool::ensure(): the row is read out of the
// model's file INTO the pool, copied to the card, and then released with keep=false because PR #27 (engine.cu:1696-1706,
// :1994) -- a host copy of a row that now lives in VRAM, spending the pool's bound on bytes nobody will ask for. The
// 2026-12-31 grow boot is what that looks like: 27,900 built / 16,088 ready / 11,812 dropped and 73,999 refusals
// against a builder that was itself a refill row (logs/tmp/s8z_tier1_ple_oculink_probe.txt). Seating straight into a
// scratch cuts the same bytes from the same file and spends none of that bound.
//
// Why a RING and not one row. arena_refill copies with cudaMemcpy (engine.cu:1684-1685): synchronous, so the row it
// filled is nobody's business again the moment the call returns. zero_hydrate copies with cudaMemcpyAsync on the
// card's own stream (engine.cu:1948-1956) and does not look at the card again until the end of the batch
// (engine.cu:1987-1989), so up to max_rows x NCARD transfers are in flight at once -- 128 of them at the default
// FNX_ZERO_BOOT_HYDRATE_ROWS=64 (sfnx.cpp:1396) across two cards. One row of scratch handed to that loop is a
// buffer the DMA has not read yet being overwritten by the next fill: silently the wrong weights in the seat. The ring is what makes "this slot is
// somebody's unread transfer" a fact the allocator knows.
//
// The lifetime rule, in three states:
//   kFree      nobody holds it;
//   kReserved  a caller has it and is filling it (the file read, ~1.1 ms for this model's 1,086,208-byte row);
//   kInflight  the caller published a transfer from it, and only a device sync can say the card has read it.
// A drain (the wrap-around in take(), and the batch end) fences FIRST -- it records a generation under the lock --
// then syncs, then frees only the slots published at or below that generation. Without the fence a second thread
// that published between the sync and the clear would lose a slot whose transfer had not started yet, which is the
// same race the ring exists to close. The copy is issued while the caller holds the arena's lock (cudaMemcpyAsync
// only queues: microseconds), so publish and drain can never interleave around a live transfer.
//
// The sync is injected, because the header must be testable without a GPU: the engine hands a callback that does
// cudaSetDevice(card) + cudaStreamSynchronize(0) (it has to name the card -- zero_hydrate switches devices inside its
// own loop, engine.cu:1940, so a stream-0 sync without it drains the wrong card), and a unit test hands a mock that
// replays the pending reads and compares the bytes.
//
// Host only: no CUDA, no kernel, nothing compiled into the device pass. FNX_ZERO_BOOT off never reaches it --
// expert_body() answers from the loader's page-locked pair (engine.cu:168-176) and there is no row to cut.
#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <vector>

namespace fnx {
namespace fill {

// one MiB, because the knob that sizes the scratch is named in MiB
constexpr unsigned long long kFillMiB = 1024ull * 1024ull;

// no slot was free, and (with no sync installed) none will be
constexpr int kNoSlot = -1;

enum : unsigned char { kFree = 0, kReserved = 1, kInflight = 2 };

// The scratch's size when the operator said auto: 128 MiB on a 56 GiB box, and one MiB more for every 448 MiB of
// the ceiling above that, up to 1 GiB. The anchor is the row this model cuts -- 1,086,208 bytes, so 128 MiB is
// 124 slots and a 1,024-row batch drains the ring 8 times (8 stream syncs of 0.1-0.3 ms against the measured
// 14,711.2 ms a hydrate batch's file reads cost: logs/tmp/s8z_tier1_ple_oculink_probe.txt). A box with a bigger
// ceiling can afford a longer ring and pays fewer syncs; the floor keeps a 28 GiB box at the same 128 MiB rather
// than shrinking the ring to 5 rows and syncing every fifth line.
inline long long scratch_mib_auto(double hard_gib) {
    if (!(hard_gib > 0.0)) return 128;                 // an unread box keeps the measured 56 GiB answer
    const double mib = hard_gib * 1024.0 / 448.0;      // 56 GiB -> 128 MiB exactly
    if (mib < 128.0) return 128;
    if (mib > 1024.0) return 1024;
    return (long long) mib;
}

// How many rows the scratch holds: as many as fit, never more than a batch asks for, and never fewer than eight
// unless the batch itself is smaller (eight rows of an unusually wide model may cost more than the knob's bytes --
// the caller sizes the buffer from this number, so it pays for what it gets and the bound stays honest).
inline int arena_slots(long long scratch_bytes, long long row_bytes, int max_rows) {
    if (scratch_bytes <= 0 || row_bytes <= 0 || max_rows <= 0) return 0;
    long long fit = scratch_bytes / (unsigned long long) row_bytes;
    if (fit > (long long) max_rows) fit = max_rows;
    const int floor_slots = max_rows < 8 ? max_rows : 8;
    if (fit < floor_slots) fit = floor_slots;
    return (int) fit;
}

// The arena. `open()` owns nothing: the buffer is the caller's (a cudaHostAlloc of exactly slots x row_bytes) and the
// caller frees it, after a device sync, in Engine::~Engine. Every entry takes the lock; the lock is never held
// across a file read or a device sync, only across a state change and the caller's queueing of a copy.
class Arena {
public:
    typedef void (*SyncFn)(void* user);

    void open(char* buf, int slots, int row_bytes, SyncFn sync = nullptr, void* user = nullptr) {
        std::lock_guard<std::mutex> lk(mu_);
        buf_ = buf;
        slots_ = slots > 0 ? slots : 0;
        row_bytes_ = row_bytes > 0 ? row_bytes : 0;
        sync_ = sync;
        user_ = user;
        state_.assign((size_t) slots_, kFree);
        slot_gen_.assign((size_t) slots_, 0ull);
        cursor_ = 0;
    }

    // forgets the buffer without touching it: whoever allocated it is the one that frees it
    void close() {
        std::lock_guard<std::mutex> lk(mu_);
        buf_ = nullptr;
        slots_ = 0;
        cursor_ = 0;
        state_.clear();
        slot_gen_.clear();
    }

    bool open_() const { return buf_ != nullptr && slots_ > 0 && row_bytes_ > 0; }
    int slots() const { return slots_; }
    int row_bytes() const { return row_bytes_; }
    char* buf(int slot) const { return buf_ ? buf_ + (size_t) slot * (size_t) row_bytes_ : nullptr; }

    // A slot, marked reserved. When every slot is somebody's, the arena drains itself once -- that IS the
    // lifetime guarantee, and it is why a ring of any size is safe: the bytes go unread only after the card said so.
    // -1 when nothing is free even after draining (every slot held by another thread that has not published yet);
    // the caller then leaves the seat empty and the next look fills it, which is what both callers already do for a
    // row the pool could not answer.
    int take() {
        int s = take_locked();
        if (s >= 0) return s;
        blocked_.fetch_add(1, std::memory_order_relaxed);   // a take that had to drain is the number the boot line is about
        if (sync_ == nullptr) return kNoSlot;
        drain();
        return take_locked();   // -1 when another thread took the row that just freed: the seat stays empty
    }

    // the caller's critical section: hold this across cudaMemcpyAsync, then publish(). The copy's bytes are already
    // filled by then, so the only thing the lock protects is "a transfer exists" against a drain that is about to
    // believe it does not.
    void lock() { mu_.lock(); }
    void unlock() { mu_.unlock(); }
    void publish(int slot) {
        if (slot < 0 || slot >= slots_) return;   // the caller's own bug, and a harmless one: it keeps its slot
        state_[(size_t) slot] = kInflight;
        slot_gen_[(size_t) slot] = epoch_;
        published_.fetch_add(1, std::memory_order_relaxed);
    }

    // the synchronous road (arena_refill's cudaMemcpy): the transfer is over when the call returns, so the slot is
    // the arena's again. Works for a reserved or an inflight slot, and extra calls are harmless.
    void give_back(int slot) {
        if (slot < 0) return;
        std::lock_guard<std::mutex> lk(mu_);
        if (slot >= slots_) return;
        if (state_[(size_t) slot] == kInflight) returned_.fetch_add(1, std::memory_order_relaxed);
        state_[(size_t) slot] = kFree;
    }

    // the fence, taken BEFORE the caller's device sync: everything published at or below the number it answers is
    // complete once that sync has returned, and only those slots may go back.
    unsigned long long fence() {
        std::lock_guard<std::mutex> lk(mu_);
        return epoch_++;   // the bump is the point: a publish after this gets a number above `upto` and survives
    }
    void settle(unsigned long long upto) {
        std::lock_guard<std::mutex> lk(mu_);
        for (int s = 0; s < slots_; ++s)
            if (state_[(size_t) s] == kInflight && slot_gen_[(size_t) s] <= upto) {
                state_[(size_t) s] = kFree;
                returned_.fetch_add(1, std::memory_order_relaxed);
            }
    }

    // fence, sync, settle: the wrap-around's own three steps, and the batch end's when the caller prefers it here
    void drain() {
        const unsigned long long upto = fence();
        if (sync_) sync_(user_);
        settle(upto);
        drains_.fetch_add(1, std::memory_order_relaxed);
    }

    // what the boot line prints: a ring that never blocked is a ring the batch never filled
    // pure statistics: incremented under the lock where the state changes, and outside it in take()/drain(), so
    // they are atomics -- a boot line that races a counter is a log line, not a correctness question
    unsigned long long takes() const { return takes_.load(std::memory_order_relaxed); }
    unsigned long long published() const { return published_.load(std::memory_order_relaxed); }
    unsigned long long returned() const { return returned_.load(std::memory_order_relaxed); }
    unsigned long long drains() const { return drains_.load(std::memory_order_relaxed); }
    unsigned long long blocked() const { return blocked_.load(std::memory_order_relaxed); }

private:
    int take_locked() {
        std::lock_guard<std::mutex> lk(mu_);
        if (slots_ <= 0) return kNoSlot;
        for (int k = 0; k < slots_; ++k) {
            int idx = cursor_ + k;
            if (idx >= slots_) idx -= slots_;
            if (state_[(size_t) idx] != kFree) continue;
            state_[(size_t) idx] = kReserved;
            slot_gen_[(size_t) idx] = 0ull;
            cursor_ = idx + 1 >= slots_ ? 0 : idx + 1;
            takes_.fetch_add(1, std::memory_order_relaxed);
            return idx;
        }
        return kNoSlot;
    }

    mutable std::mutex mu_;
    char* buf_ = nullptr;
    int slots_ = 0, row_bytes_ = 0, cursor_ = 0;
    std::vector<unsigned char> state_;
    std::vector<unsigned long long> slot_gen_;
    SyncFn sync_ = nullptr;
    void* user_ = nullptr;
    unsigned long long epoch_ = 1;   // bumps only on a fence, so "published before that sync" is one comparison
    std::atomic<unsigned long long> takes_{0}, published_{0}, returned_{0}, drains_{0}, blocked_{0};
};

}  // namespace fill
}  // namespace fnx
