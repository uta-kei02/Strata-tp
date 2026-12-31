// Cold expert bodies, where a cold body belongs: page-locked host RAM, cut out of the model's own file the first time
// anything asks for one, and handed back when the pool needs the room for somebody else.
//
// Boot puts nothing here. The pool states a fixed upper bound in bytes and maps that bound in small chunks, and only
// when a row actually needs one -- so turning it on costs no cudaHostAlloc time and no locked RAM at load, which is
// the whole point on a 64 GB host where the page-locked ceiling is the run's real budget.
//
// A row is exactly what expert_fill::fill_row() writes (src/expert_fill.hpp): the gate half, the up half, then this
// card's slice of every down row. The pool never reads a file itself; the caller hands it a Source that answers rows.
// That is what lets a desk drive the whole state machine with a fake source and no GGUF in sight, and what lets the
// engine hand the same helper that filled a page-locked block at load (FNX_COLD_DIRECT_FILL) the job of filling one at
// runtime: one row layout, two moments.
//
// One row, one builder. A cold expert is claimed with a CAS before a byte is read, so two readers that race into the
// same expert fill it exactly once and the loser reads the finished row. Publication is release/acquire: the bytes
// first, then the address, then READY -- nothing can see a half-filled row.
//
// ensure() pins the row it answers, and the caller owns that reference until release(). A row with a reference on it
// is never dropped and never handed to another expert, so the caller can copy from the address it was given without a
// lock and without the bytes changing under it. A drop takes the row's bytes back for reuse; the chunk behind them
// stays mapped until the pool dies, so an address a caller still holds never becomes unmapped memory under its feet.
//
// Host-only: no CUDA, no kernel, nothing that needs a card in sight. The engine passes an Alloc whose alloc() is a
// cudaHostAlloc of one chunk; a desk passes malloc and reads every byte back.
#ifndef SPLIT_L3_POOL_HPP
#define SPLIT_L3_POOL_HPP

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <condition_variable>
#include <cstring>
#include <memory>
#include <mutex>
#include <vector>

#include "load_trace.hpp"   // FNX_LOAD_TRACE: one named counter for the rows this pool actually cut
#include "env.hpp"          // FNX_L3_FAST_PIN: read whole, or the engine names the value and keeps the default

namespace fnx {
namespace l3 {

// why an ensure() did not answer
enum : int {
    OK = 0,        // *out holds the row, and the caller owns a reference on it: release() when done copying
    BUILDING = 1,  // another thread is filling it right now: ask again later
    REFUSED = 2,   // no room it could take, no chunk it could map, or the source cannot answer this row
};

// The rows come from the caller. row_bytes() is asked on the first build and fixes the shape for the pool's life: the
// engine keeps one pool per card per layer, where every row is the same size, so a differing size is a bug and not a
// second shape -- it is refused and counted. fill() writes exactly row_bytes() bytes into dst; false, dst untouched,
// means "this source has no such row".
struct Source {
    void* ud = nullptr;
    std::size_t (*row_bytes)(void* ud) = nullptr;
    bool (*fill)(void* ud, int expert, char* dst) = nullptr;
};

// The chunks come from the caller too, so this header stays free of CUDA and a desk can watch all of it. alloc()
// returns 16-byte aligned memory or null. free() may be null, which means a chunk stays mapped until the pool is
// destroyed: that is how the engine uses it, because freeing page-locked memory some copy might still be reading is a
// fault, and the bound is fixed anyway.
struct Alloc {
    void* ud = nullptr;
    void* (*alloc)(void* ud, std::size_t bytes) = nullptr;
    void (*free)(void* ud, void* p, std::size_t bytes) = nullptr;
};

struct Stats {
    unsigned long long built = 0, dropped = 0, refused = 0, size_mismatch = 0, pins = 0, pin_retries = 0;
    unsigned long long waits = 0;  // asks that went to sleep rather than take "later" for an answer
    // Step 8z B-1b's ruler: how many of a prompt's rows were already sitting here (so the file walk skipped them) and
    // how many it had to cut. `refused` stays the one number the engine's error lines count; these three say WHICH of
    // the three ways an ask is refused moved it, because "the pool is full" and "the file has no such row" and
    // "someone else is mid-build" want opposite answers from an operator (logs/tmp/s8z_readme_systest_snapshot.txt
    // shows 1,199,102 built against 1,191,096 dropped and 5,737,245 refused with nothing saying which was which).
    unsigned long long peek_hits = 0, peek_miss = 0;
    unsigned long long refused_building = 0, refused_room = 0, refused_source = 0;
    std::size_t chunks = 0, mapped_bytes = 0, cap_bytes = 0, row_bytes = 0;
    int ready_rows = 0, building_rows = 0, pinned_rows = 0, free_rows = 0;
};

// What the pool did, as counters anyone may bump without the lock: they feed a log line and a desk assertion, and a
// torn count there is worse than a race, so each one is atomic on its own.
struct Counters {
    std::atomic<unsigned long long> built{0}, dropped{0}, refused{0}, size_mismatch{0}, pins{0}, pin_retries{0};
    std::atomic<unsigned long long> waits{0};
    std::atomic<unsigned long long> peek_hits{0}, peek_miss{0};
    std::atomic<unsigned long long> refused_building{0}, refused_room{0}, refused_source{0};
    void snap(Stats& s) const {
        s.built = built.load(std::memory_order_relaxed);
        s.dropped = dropped.load(std::memory_order_relaxed);
        s.refused = refused.load(std::memory_order_relaxed);
        s.size_mismatch = size_mismatch.load(std::memory_order_relaxed);
        s.pins = pins.load(std::memory_order_relaxed);
        s.pin_retries = pin_retries.load(std::memory_order_relaxed);
        s.waits = waits.load(std::memory_order_relaxed);
        s.peek_hits = peek_hits.load(std::memory_order_relaxed);
        s.peek_miss = peek_miss.load(std::memory_order_relaxed);
        s.refused_building = refused_building.load(std::memory_order_relaxed);
        s.refused_room = refused_room.load(std::memory_order_relaxed);
        s.refused_source = refused_source.load(std::memory_order_relaxed);
    }
};

// FNX_L3_FAST_PIN (ON by default): may the two hottest pool operations skip the mutex and the shared LRU clock?
//
//   * a reference taken on a row somebody already holds no longer advances the pool's LRU clock. The clock is
//     advisory ("an advisory order, so relaxed is enough", below) and its only reader is pick_victim_locked; a row
//     that starts being held still moves it, and a row the pool builds moves it, so the ORDER of first-touch -- the
//     thing an LRU victim pick is actually for -- is untouched. What goes away is one seq_cst read-modify-write on a
//     single shared line per ask, which under FNX_ZERO_BOOT is per COLUMN SLICE: the 8010 grow run's CPU Hybrid TP
//     workers ask again for the same row FNX_TP_GU_STEP-slices per expert per phase (engine.cu:743, :832), and a
//     row the pool is out of room for is built again in phase 2 exactly as it was in phase 1.
//   * handing a reference back with keep=false takes the lock only when the bound is actually mapped full, which is
//     the only case where letting go evicts anybody. mapped_at_ is the mirror of that one number, updated under the
//     lock; a mirror that lags low defers a drop nobody is waiting for, and the authoritative check still runs under
//     the lock when the mirror says full.
//
// Read once for the life of the process, like every other FNX_* switch; 0 is the pre-Step-8z road, lock for lock, and
// an unparseable value keeps ON the way the other knobs do. A desk drives both roads in one process through
// Pool::set_fast_pin(), because the knob itself is only read here.
inline bool fast_pin() {
    static const bool v = []() {
        try {
            return env_int("FNX_L3_FAST_PIN", 1) != 0;
        } catch (const std::exception&) {
            return true;
        }
    }();
    return v;
}

class Pool {
public:
    enum : unsigned char { ABSENT = 0, BUILDING = 1, READY = 2 };

    Pool(const Source& src, const Alloc& alloc, int n_experts, std::size_t cap_bytes, std::size_t chunk_bytes)
        : src_(src), alloc_(alloc), cap_bytes_(cap_bytes), chunk_bytes_(chunk_bytes), fast_pin_(fast_pin()) {
        if (chunk_bytes_ == 0) chunk_bytes_ = cap_bytes_;  // no chunk size named: one chunk is the whole bound
        if (n_experts < 0) n_experts = 0;
        nexp_ = n_experts;
        if (nexp_ > 0) slots_ = std::make_unique<Slot[]>((std::size_t) nexp_);
    }
    ~Pool() {
        for (std::size_t i = 0; i < chunks_.size(); ++i)
            if (alloc_.free && chunks_[i].p) alloc_.free(alloc_.ud, chunks_[i].p, chunks_[i].bytes);
    }
    Pool(const Pool&) = delete;
    Pool& operator=(const Pool&) = delete;

    // FNX_L3_FAST_PIN for THIS pool. The engine takes the knob's answer once, at construction, like every other
    // FNX_* switch, and the two hot paths below read this member so neither of them touches a function-local static
    // or the environment per ask. A desk needs both roads in one process (the knob is read once per process
    // otherwise a test could only ever drive one of them), so it calls this -- before the first thread asks, because
    // it is a plain bool read by every worker and written by none.
    void set_fast_pin(bool on) { fast_pin_ = on; }
    bool fast_pin_on() const { return fast_pin_; }

    // Ask for expert `expert`. OK answers a pinned row; anything else leaves *out null and says why. A REFUSED row
    // stays ABSENT, so a later ask can still build it once the room or the source comes back.
    //
    // BUILDING is the answer an opportunistic reader wants: it has another way to answer its question, so it can go
    // do that and ask again. A reader with no other way -- the MoE worker that has to multiply by exactly this row,
    // the prompt pass that has to stage it -- passes wait and sleeps until the builder holding the claim is done.
    // Waiting is the only way a mandatory read can be guaranteed not to drop an expert on the floor, which is what
    // keeps a model that started with empty seats answering with real numbers instead of zeros.
    // `built`, when given, answers true only when this call was the one that read the row out of the source. A call
    // that found it already here, or that slept until somebody else finished it, says false: which is what a caller
    // counting file reads wants, because a row read twice is still one row read.
    int ensure(int expert, const char** out, bool wait = false, bool* built = nullptr) {
        if (built) *built = false;
        if (!wait) return ensure_now(expert, out, built);
        for (;;) {
            const int r = ensure_now(expert, out, built);
            if (r != BUILDING) return r;
            std::unique_lock<std::mutex> lk(mu_);
            // re-check under the lock: a builder moves the state and notifies while holding this same lock, so a
            // waiter either sees the finished state here or is guaranteed to be woken by the one still to come
            if (slots_[(std::size_t) expert].st.load(std::memory_order_acquire) == BUILDING) {
                ct_.waits.fetch_add(1, std::memory_order_relaxed);
                cv_.wait(lk);
            }
        }
    }

private:
    // the single look half of ensure(): one attempt, never sleeps
    int ensure_now(int expert, const char** out, bool* built = nullptr) {
        if (out) *out = nullptr;
        if (expert < 0 || expert >= nexp_ || !src_.fill || !src_.row_bytes) {
            ct_.refused.fetch_add(1, std::memory_order_relaxed);
            ct_.refused_source.fetch_add(1, std::memory_order_relaxed);
            return REFUSED;
        }
        Slot& s = slots_[(std::size_t) expert];

        // the row may already be here, and no lock is needed to find that out
        // The address comes back out of try_pin, not out of a second look at s.addr: a drop that started before this
        // pin is allowed to zero that word, and run/20261227-201539 measured a reader that won the pin, was handed
        // OK, and then memcpy'd from address 0 (gdb: memcpy __src=0x0 at tools/l3_pool_test.cpp:346).
        for (int i = 0; i < 4; ++i) {
            uintptr_t a = 0;
            if (try_pin(s, &a)) {
                if (out) *out = (const char*) a;
                return OK;
            }
        }

        std::unique_lock<std::mutex> lk(mu_);
        unsigned char st = s.st.load(std::memory_order_acquire);
        if (st == BUILDING) {
            ct_.refused.fetch_add(1, std::memory_order_relaxed);  // someone is on it; the answer is "later", not "never"
            ct_.refused_building.fetch_add(1, std::memory_order_relaxed);
            return BUILDING;
        }
        if (st == READY) {
            uintptr_t a = 0;
            if (try_pin(s, &a)) {
                lk.unlock();
                if (out) *out = (const char*) a;
                return OK;
            }
        }

        // Claim it. Under the lock nothing else moves a slot except a drop, and a drop only reaches READY rows, so an
        // ABSENT slot here is ours to take.
        unsigned char expect = ABSENT;
        if (!s.st.compare_exchange_strong(expect, BUILDING, std::memory_order_acq_rel, std::memory_order_acquire)) {
            ct_.refused.fetch_add(1, std::memory_order_relaxed);
            // A lost CAS against BUILDING is the same "later"; one against READY is a drop caught mid-flight, which
            // has no bucket of its own -- which is why the three reason counts sum to LESS THAN OR EQUAL to refused,
            // and never to more.
            if (expect == BUILDING) ct_.refused_building.fetch_add(1, std::memory_order_relaxed);
            return (expect == BUILDING) ? (int) fnx::l3::BUILDING : (int) fnx::l3::REFUSED;
        }

        std::size_t rb = src_.row_bytes(src_.ud);
        char* dst = rb ? take_row_locked(rb) : nullptr;
        if (!dst) {
            s.st.store(ABSENT, std::memory_order_release);
            cv_.notify_all();  // under the lock: anyone asleep on this row asks again instead of sleeping on
            ct_.refused.fetch_add(1, std::memory_order_relaxed);
            // no free row, no room in the bound and no victim anybody was willing to let go. A row refused for its
            // SHAPE lands here too and counts in size_mismatch as well: that one is the precise answer, this one is
            // the honest umbrella.
            ct_.refused_room.fetch_add(1, std::memory_order_relaxed);
            return REFUSED;
        }
        lk.unlock();

        // filled outside the lock: a cold read of a few MiB from the file must not hold up every other cold expert.
        // The ruler's named counter sits here rather than at the callers because this is the only place that knows
        // whether a byte was read: a hundred asks for a row that is already pinned cost nothing, and a caller that
        // counted its own asks would report a hundred reads. Off: no clock, no lock, nothing stored.
        const double t_cut = fnx::load_ms();
        const bool filled = src_.fill(src_.ud, expert, dst);
        fnx::load_add("l3: cold expert rows cut out of the file", fnx::load_ms() - t_cut, (long long) rb);

        lk.lock();
        if (!filled) {
            free_rows_.push_back(dst);  // nothing of it was written, so the bytes go straight back
            s.st.store(ABSENT, std::memory_order_release);
            cv_.notify_all();  // the claim is gone: a sleeper may build it itself, or learn the file cannot answer
            ct_.refused.fetch_add(1, std::memory_order_relaxed);
            ct_.refused_source.fetch_add(1, std::memory_order_relaxed);
            return REFUSED;
        }
        s.addr.store((uintptr_t) dst, std::memory_order_relaxed);
        s.st.store(READY, std::memory_order_release);  // the bytes, then the address, then READY
        s.stamp.store(clock_.fetch_add(1, std::memory_order_relaxed) + 1, std::memory_order_relaxed);
        ct_.built.fetch_add(1, std::memory_order_relaxed);
        if (built) *built = true;  // this thread, and only this thread, read the row
        s.ref.fetch_add(1, std::memory_order_acq_rel);  // the builder hands its own row to the asker, pinned
        cv_.notify_all();  // every reader asleep on any row can now look, and this row is there for them
        lk.unlock();

        if (out) *out = dst;
        return OK;
    }

public:
    // Give back the reference ensure() handed over. Extra calls are harmless, and can never take the count negative.
    //
    // keep=false says more: this caller has finished with the row's bytes for good (a prompt pass copied the row into
    // its stage and will never ask for it again), so inside a bound that is already mapped the seat goes straight back
    // instead of staying READY for the next stranger to evict. Without that, one 99 token pass cuts ~285 rows per
    // layer per card through a pool of ~213 rows and the LRU sweeps out the rows the decode is living on: every decode
    // after it pays for the file again. Below the bound nothing is dropped, because an idle row there costs nobody.
    void release(int expert, bool keep = true) {
        if (expert < 0 || expert >= nexp_) return;
        Slot& s = slots_[(std::size_t) expert];
        if (s.ref.fetch_sub(1, std::memory_order_acq_rel) <= 0) s.ref.fetch_add(1, std::memory_order_relaxed);
        if (keep) return;
        // FNX_L3_FAST_PIN: below the bound a keep=false evicts nobody, which is the very first thing the path under
        // the lock says -- so when the mirror says there is room, the lock is pure contention on a pool the decode is
        // asking through a hundred times a token. mapped_at_ mirrors mapped_bytes_, is written under mu_ and never
        // moves down while the pool lives (a chunk is only unmapped when the pool dies), so the one way it can
        // disagree with the truth is by lagging LOW: that defers a drop that would have evicted nobody, until an ask
        // that fills the bound writes the mirror and the drop happens on the next reference back. It can never lag
        // HIGH, and when it says full the authoritative check under the lock still runs.
        if (fast_pin_ && mapped_at_.load(std::memory_order_relaxed) < cap_bytes_) return;
        std::lock_guard<std::mutex> lk(mu_);
        if (mapped_bytes_ < cap_bytes_) return;   // the bound is not full: keeping the row evicts nobody
        // the same pair the eviction path uses: the state first, then the count, so a reader that pinned the row a
        // moment ago is not dropped out from under it
        if (s.st.load(std::memory_order_acquire) != READY) return;
        std::atomic_thread_fence(std::memory_order_seq_cst);
        if (s.ref.load(std::memory_order_acquire) != 0) return;
        drop_locked(expert);
    }

    // Step 8z B-1: look at a row WITHOUT claiming it. OK answers only when the bytes are already here, and then pins
    // them exactly the way ensure() pins -- so no drop, no eviction and no refill can move them while the caller
    // reads. Anything else answers REFUSED: never a claim, never a chunk mapped, never a victim picked, and no
    // waiting for another thread's build. REFUSED rather than the slot's own ABSENT because the two enums share 0
    // (OK == 0 above, ABSENT == 0 in Slot), and a caller that asked "is it here?" must be able to tell "here, hold
    // it" from "not here" with one comparison.
    //
    // FNX_ZERO_BOOT's prompt pass asks this first and cuts the row out of the model's own mapping when the answer is
    // REFUSED (src/prefill.cu's FNX_ZB_PF_DIRECT road), which is what keeps a cold row from spending the pool's
    // page-locked bound at all: the bound stays the decode's, and a row the decode happens to hold is still read
    // once instead of twice. A peek that lands is given back with release()'s default keep=true -- a prompt pass
    // never hands the pool a reason to evict something the decode is living on.
    int peek(int expert, const char** out) {
        if (out) *out = nullptr;
        if (expert < 0 || expert >= nexp_) {
            ct_.peek_miss.fetch_add(1, std::memory_order_relaxed);
            return REFUSED;
        }
        Slot& s = slots_[(std::size_t) expert];
        // the same four tries ensure_now() gives a row: a pin that loses against a drop is normal, and the address
        // comes out of the pin rather than out of a second look at s.addr (the run/20261227-201539 lesson)
        for (int i = 0; i < 4; ++i) {
            uintptr_t a = 0;
            if (try_pin(s, &a)) {
                ct_.peek_hits.fetch_add(1, std::memory_order_relaxed);
                if (out) *out = (const char*) a;
                return OK;
            }
        }
        ct_.peek_miss.fetch_add(1, std::memory_order_relaxed);  // not here: cut it out of the file, and say so
        return REFUSED;
    }

    // Step 8z B-1b: which of these rows are ALREADY here, answered without taking one reference. `experts[i]` in,
    // `flags[i]` out (1 = READY right now, 0 = not here, and an expert outside the tensors answers 0); the return is
    // how many answered 1.
    //
    // The prompt pass asks this BEFORE it walks the file, so a row the decode is already holding in page-locked RAM
    // never gets read out of the mapping a second time for nobody: FNX_ZB_PF_DIRECT cut every promised row straight
    // into its stage, but the warm-up in front of it walked every one of them regardless (touch_row(), prefill.cu's
    // zb_warm_experts), which is a layer of ~400 rows x ~1 MiB of the model pushed through the page cache per pass on
    // top of the row the pool is about to hand over (logs/tmp/s8z_readme_systest_snapshot.txt: 585,728 rows a card
    // out of the file while these same pools held 6,539 rows of the same layers).
    //
    // It is a filter and never an address to copy from -- which is exactly why it takes no reference. A prompt pass
    // that pinned every READY row of its layer would pin the whole bound (FNX_L3_CAP_MIB is one ~85 MiB slice a
    // layer, ~83 rows at 4,096), take_row_locked would find every row held, and the decode sharing this pool would be
    // REFUSED and answer zeros (engine.cu's "neither RAM nor the file could give them"). A row that leaves the pool
    // between this look and the caller's own peek() loses nothing but the file read it was going to make anyway.
    int ready_mask(const int* experts, unsigned char* flags, int n) const {
        int hits = 0;
        for (int i = 0; i < n; ++i) {
            const int e = experts[i];
            const bool r = (e >= 0 && e < nexp_ && slots_[(std::size_t) e].st.load(std::memory_order_acquire) == READY);
            flags[i] = r ? 1 : 0;
            hits += r ? 1 : 0;
        }
        return hits;
    }

    // A ready_mask() that answered 0 IS a look this caller made and this pool refused -- and the caller will NOT ask
    // peek() afterwards, because the filter exists precisely so the cut never walks peek for it. Without this, the one
    // line that reports the pools counts only the rows that reached peek() and prints `found 49626 of 49626`: a 100%
    // hit rate for a fill that answered 3.45 GiB of the 37 GiB it needed out of RAM (logs/tmp/s8z_b1c_systest.log
    // :82 / :103). The mask's own hits need nothing here -- peek() counts them when the copy claims the row -- so a
    // row is counted once and never twice. The prompt pass does not need this either: its cut peeks EVERY row, hit
    // or not (src/prefill.cu:2017 and :2214), so its half of that tally was already honest.
    void note_mask_misses(unsigned long long n) {
        if (n) ct_.peek_miss.fetch_add(n, std::memory_order_relaxed);
    }

    // Step 8z B-1c: the tier's streamed fill asks the same question in the shape it actually needs -- here is a
    // line, put this row's bytes into it if they are already sitting in this pool's page-locked RAM. One look, one
    // copy, one give-back: peek() pins the row so no eviction can move it under the copy, and release() hands it
    // back with keep=true so a fill is never the reason the decode loses a row it is living on.
    //
    // Why the tier asks at all: under FNX_ZERO_BOOT a streamed expert has no page-locked original, so every row a
    // layer streams walked the model's mapping -- logs/tmp/s8z_b1bd1_bench.log with B-1b already in shows
    // "l2pf: slot rows prewarmed from the file 18.57 GiB/pass" (92.86 GiB and 7,191.8 ms on a cold long-A) while
    // these same 96 pools held 16,088 ready rows and the prompt line said "0 of 0", because the rows a prefill
    // filters out are the prefill's own cold rows and the tier's slot rows never went near the pool. The bytes in
    // front of the copy are the whole cost here: a pool row arrives at memory speed, the same row out of a cold
    // mapping arrives at 1.37 GiB/s across four threads (l2_pf.cu:2417-2421).
    //
    // False is a real answer, not a failure: the row is not here, or its width is not the caller's buffer, and the
    // caller cuts it out of the file exactly as it always did. Nothing is claimed, no chunk is mapped, no victim is
    // picked -- so this can sit in front of a hot copy loop without spending the bound the decode owns.
    bool copy_if_ready(int expert, char* dst, std::size_t len) {
        if (!dst || len == 0) return false;
        const char* row = nullptr;
        if (peek(expert, &row) != (int) OK || !row) return false;   // peek() counted the hit or the miss
        // A READY row had its width fixed by the first build (take_row_locked, under mu_), and every row of one
        // pool is that same width; the acquire inside try_pin() is what makes the value visible to this thread.
        // A caller whose buffer is any other width is asking a shape this engine does not have, and writing an
        // unmeasured number of bytes into someone else's page-locked line is worse than saying no.
        const bool exact = (len == row_bytes_);
        if (exact) std::memcpy(dst, row, len);
        release(expert);   // keep = true: the bytes are the file's, and this pool's bound stays the decode's
        return exact;
    }

    // for a desk: the state a row is in, right now
    int state_of(int expert) const {
        if (expert < 0 || expert >= nexp_) return -1;
        return (int) slots_[(std::size_t) expert].st.load(std::memory_order_acquire);
    }

    Stats stats() const {
        std::lock_guard<std::mutex> lk(mu_);
        Stats r = st_;
        ct_.snap(r);
        r.cap_bytes = cap_bytes_;
        r.row_bytes = row_bytes_;
        r.chunks = chunks_.size();
        r.mapped_bytes = mapped_bytes_;
        r.free_rows = (int) free_rows_.size();
        r.ready_rows = r.building_rows = r.pinned_rows = 0;
        for (int i = 0; i < nexp_; ++i) {
            const Slot& s = slots_[(std::size_t) i];
            if (s.st.load(std::memory_order_acquire) == READY) ++r.ready_rows;
            else if (s.st.load(std::memory_order_acquire) == BUILDING)
                ++r.building_rows;
            if (s.ref.load(std::memory_order_acquire) > 0) ++r.pinned_rows;
        }
        return r;
    }

private:
    struct Slot {
        std::atomic<unsigned char> st{ABSENT};
        std::atomic<int> ref{0};
        std::atomic<uintptr_t> addr{0};
        std::atomic<unsigned long long> stamp{0};
    };
    struct Chunk {
        void* p;
        std::size_t bytes;
    };

    // A row can be dropped between reading its state and taking the reference, so the reference comes first and the
    // state is read again after it. The fence is what makes that pair work against a dropper, which moves the state
    // and only then looks at the count: each side stores, fences, and reads the other's word (Dekker), so a pin and a
    // drop can never both think they own the row. Everything in the pair is seq_cst, which on x86 costs nothing -- a
    // seq_cst load is the same plain MOV as an acquire load -- and the one instruction added anywhere is the fence
    // inside drop_locked, on a path that is already holding a mutex.
    //
    // `addr` is the row this call now holds: it is read once, while the reference is up, and handed back with the
    // true. A pin that loses the race gives the reference back and says false, so no caller can ever see OK and a
    // null row; that is the failure run/20261227-201539 hit under CPU contention, where a drop decided itself between
    // the state read and the address read. TSan named the same window from the other side (4 runs out of 5): the
    // freed row was being refilled for a different expert while the losing reader was still copying bytes out of it.
    bool try_pin(Slot& s, uintptr_t* addr) {
        if (addr) *addr = 0;
        if (s.st.load(std::memory_order_seq_cst) != READY) return false;
        const int was = s.ref.fetch_add(1, std::memory_order_seq_cst);
        std::atomic_thread_fence(std::memory_order_seq_cst);
        if (s.st.load(std::memory_order_seq_cst) == READY) {
            const uintptr_t a = s.addr.load(std::memory_order_acquire);
            if (a) {  // READY with no address means a drop is mid-flight: lose it and let the caller ask again
                // FNX_L3_FAST_PIN: a row somebody is ALREADY holding does not need this ask to move the LRU clock --
                // the row is un-evictable for as long as anyone holds it, so the stamp that matters is the one written
                // when it became holdable and the one written when the last holder let go. The reference and the
                // stamp still both move; only the shared-line read-modify-write becomes a read, which is the whole
                // point: under FNX_ZERO_BOOT this function runs once per column slice of every missed expert in every
                // CPU Hybrid TP round (engine.cu:743 and :832 hand the same row to FNX_TP_GU_STEP tasks), and every
                // one of those asks was pulling this pool's clock line into a different core.
                // FNX_L3_FAST_PIN=0 keeps the fetch_add, exactly as it was.
                if (fast_pin_ && was != 0)
                    s.stamp.store(clock_.load(std::memory_order_relaxed) + 1, std::memory_order_relaxed);
                else
                    s.stamp.store(clock_.fetch_add(1, std::memory_order_relaxed) + 1, std::memory_order_relaxed);
                ct_.pins.fetch_add(1, std::memory_order_relaxed);
                if (addr) *addr = a;
                return true;
            }
        }
        s.ref.fetch_sub(1, std::memory_order_seq_cst);
        ct_.pin_retries.fetch_add(1, std::memory_order_relaxed);
        return false;
    }

    // under mu_. the least recently touched row nobody is holding, if any. The reference read here is a filter that
    // skips the obvious candidates; the authority is drop_locked, which re-checks the count after the state has
    // moved. A slot can gain a reader between this scan and that CAS, and a CAS that rolls itself back is normal.
    int pick_victim_locked() const {
        int best = -1;
        unsigned long long best_stamp = ~0ull;
        for (int i = 0; i < nexp_; ++i) {
            const Slot& s = slots_[(std::size_t) i];
            if (s.st.load(std::memory_order_acquire) != READY) continue;
            std::atomic_thread_fence(std::memory_order_seq_cst);
            if (s.ref.load(std::memory_order_acquire) != 0) continue;
            unsigned long long ts = s.stamp.load(std::memory_order_relaxed);
            if (ts < best_stamp) {
                best_stamp = ts;
                best = (int) i;
            }
        }
        return best;
    }

    // under mu_. let one row go. The state moves first and the count is read after it, which is the other half of the
    // pair try_pin closes: a reader that took its reference before this fence is seen here and the row goes back, and
    // a reader that takes one afterwards is stopped by the ABSENT state published here. The address is only zeroed
    // once the row is really ours, so a pinned reader never reads a zero it did not earn. Rolling the state back is
    // cheap and rare: nothing was freed, the row keeps its bytes, and the ask goes looking for a colder seat.
    bool drop_locked(int expert) {
        Slot& s = slots_[(std::size_t) expert];
        uintptr_t a = s.addr.load(std::memory_order_relaxed);
        unsigned char expect = READY;
        if (!a || !s.st.compare_exchange_strong(expect, ABSENT, std::memory_order_seq_cst, std::memory_order_seq_cst))
            return false;
        std::atomic_thread_fence(std::memory_order_seq_cst);
        if (s.ref.load(std::memory_order_seq_cst) != 0) {
            unsigned char back = ABSENT;
            s.st.compare_exchange_strong(back, READY, std::memory_order_seq_cst, std::memory_order_seq_cst);
            return false;  // somebody is reading it, or has only just started: this row is not the one to evict
        }
        s.addr.store(0, std::memory_order_relaxed);
        free_rows_.push_back((char*) a);
        ct_.dropped.fetch_add(1, std::memory_order_relaxed);
        return true;
    }

    // under mu_. one row's worth of bytes to fill, or null when nothing can be given
    char* take_row_locked(std::size_t rb) {
        if (row_bytes_ == 0) row_bytes_ = rb;
        else if (row_bytes_ != rb) {
            ct_.size_mismatch.fetch_add(1, std::memory_order_relaxed);
            return nullptr;
        }
        if (row_bytes_ > cap_bytes_) return nullptr;  // the bound cannot hold even one row
        // Room comes from what is already mapped first, then from the bound, and only then from somebody else's row:
        // the bound is the locked-memory budget the run signed up for, so filling it is no reason to let a warm row go.
        // Eviction is what happens once the bound is mapped and every row in it is held or warmer than this ask.
        while (free_rows_.empty() && mapped_bytes_ < cap_bytes_) {
            const std::size_t left = cap_bytes_ - mapped_bytes_;
            const std::size_t want = chunk_bytes_ < left ? chunk_bytes_ : left;
            if (want < row_bytes_) break;  // the tail of the bound is narrower than one row
            void* p = alloc_.alloc ? alloc_.alloc(alloc_.ud, want) : nullptr;
            if (!p) break;                 // the allocator says no; a held row may still be given back below
            chunks_.push_back({p, want});
            mapped_bytes_ += want;
            mapped_at_.store(mapped_bytes_, std::memory_order_relaxed);  // the lock-free look in release() reads this
            const std::size_t rows = want / row_bytes_;
            if (!rows) break;              // a chunk smaller than a row answers nothing
            for (std::size_t r = rows; r-- > 0;)
                free_rows_.push_back((char*) p + r * row_bytes_);
        }
        int refused_drops = 0;  // victims the pool offered and a reader claimed first
        while (free_rows_.empty()) {
            const int v = pick_victim_locked();
            if (v < 0) return nullptr;     // every row inside the bound is held: nothing here can be given away
            if (drop_locked(v)) continue;  // a row nobody is reading goes back, and the ask takes its place
            // Another ask's reader took the seat between the scan and the CAS. Retrying is honest -- any of those
            // rows can come free at any moment -- but it has to end: a scan that keeps offering the same seats is a
            // pool with nothing left to give, so the ask goes back null rather than spinning under the lock.
            if (++refused_drops > nexp_ + 1) return nullptr;
        }
        char* out = free_rows_.back();
        free_rows_.pop_back();
        return out;
    }

    Source src_;
    Alloc alloc_;
    std::size_t cap_bytes_ = 0, chunk_bytes_ = 0, row_bytes_ = 0, mapped_bytes_ = 0;
    // the FNX_L3_FAST_PIN mirror of mapped_bytes_, above: written only under mu_, read lock-free by release()
    std::atomic<std::size_t> mapped_at_{0};
    int nexp_ = 0;
    std::atomic<unsigned long long> clock_{0};  // LRU clock: an advisory order, so relaxed is enough
    mutable std::mutex mu_;
    std::condition_variable cv_;  // wakes the mandatory readers parked on a row another thread is building
    std::unique_ptr<Slot[]> slots_;  // fixed at nexp_: an atomic is not a movable thing
    std::vector<Chunk> chunks_;
    std::vector<char*> free_rows_;
    Stats st_;  // the shape fields of a snapshot; the moving counts live in ct_
    Counters ct_;
    bool fast_pin_ = true;  // FNX_L3_FAST_PIN, read once at construction; a desk flips it before its threads start
};

}  // namespace l3
}  // namespace fnx

#endif  // SPLIT_L3_POOL_HPP
