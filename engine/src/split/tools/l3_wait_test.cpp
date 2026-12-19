//  FNX_ZERO_BOOT's mandatory read: a reader that has no other way to answer sleeps until the builder holding the row
//  is finished, instead of being told "come back later" (src/l3_pool.hpp's ensure(expert, &out, wait)).
//
//  An opportunistic reader can take BUILDING: the arena's background fill has another tick to ask in, so it moves on.
//  A mandatory reader cannot. The MoE worker has to multiply by exactly this row, and a prompt pass has to stage it;
//  if either of them accepted "later" it would answer with zeros and the run would be quietly wrong (that is the
//  failure mode zero_boot.hpp calls out for a null pair). Waiting is what makes a mandatory read lose nothing.
//
//  Four things a card cannot show on demand and a desk can repeat, so they are graded here with an injected source:
//
//    1. nobody loses. Eight threads that race into the same cold expert, all of them waiting, all eight end with the
//       same address holding the same bytes -- the expert is filled exactly once, and no thread is turned away.
//    2. waiting is opt-in. A reader that asks without waiting still gets BUILDING while a builder is inside its fill,
//       and no sleep is charged to it. That is the off-side shape the engine keeps for its opportunistic paths.
//    3. a build is not serialized. Two different experts may be filled at the same moment, because the file read
//       happens outside the pool's lock -- which is what keeps an idle refill from holding up a request.
//    4. a refusal wakes, it does not strand. A source that cannot answer leaves the row ABSENT and returns REFUSED
//       in bounded time; the row is still buildable afterwards, and a thread asleep on it is not left behind.
//
//  Nothing here reaches a GPU: chunks come from aligned_alloc, rows come from a formula, and every wait is bounded.
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

#include "../src/l3_pool.hpp"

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

constexpr std::size_t kRow = 4096;
constexpr int kExperts = 32;
constexpr int kSlowMs = 150;

// the row the file would have handed over: predictable from (expert, offset), different for every expert
unsigned char want_byte(int expert, std::size_t j) {
    return (unsigned char) ((((unsigned) (expert * 37 + 11) * 2246822519u) >> ((j % 4) * 8)) ^ (unsigned) (j * 11 + 3));
}
void write_row(int expert, char* dst) {
    for (std::size_t j = 0; j < kRow; ++j) dst[j] = (char) want_byte(expert, j);
}
bool matches(const char* p, int expert, const std::string& where) {
    if (!p) {
        check(false, where + ": waiting answered no address");
        return false;
    }
    for (std::size_t j = 0; j < kRow; ++j)
        if ((unsigned char) p[j] != want_byte(expert, j)) {
            check(false, where + ": row byte " + std::to_string(j) + " is not what the source wrote");
            return false;
        }
    return true;
}

// The file, with the two behaviours a real one has and a desk needs to time against: a read that takes a while, and
// a row it cannot answer at all. Both are switched per expert, so one pool can show every case.
struct Source {
    std::atomic<int> slow{-1};            // this expert's read sleeps: the window every wait is measured against
    std::atomic<int> mute{-1};            // this expert's read finds nothing: REFUSED, and the row stays absent
    std::atomic<int> pair_a{-1}, pair_b{-1};   // both sleep until they meet inside their fills, or time out
    std::atomic<int> in_pair{0};
    std::atomic<int> fills{0};            // every read, whichever expert it answers
    std::atomic<int> peak{0};             // most fills in flight at once: proof the lock does not hold them
    int bump_peak() {
        const int now = ++in_pair;
        int was = peak.load(std::memory_order_relaxed);
        while (now > was && !peak.compare_exchange_weak(was, now, std::memory_order_relaxed)) {
        }
        return now;
    }
};

std::size_t src_row_bytes(void*) { return kRow; }

bool src_fill(void* ud, int expert, char* dst) {
    Source& f = *(Source*) ud;
    f.fills.fetch_add(1, std::memory_order_relaxed);
    const bool meeting = (expert == f.pair_a.load() || expert == f.pair_b.load()) && f.pair_a.load() >= 0 &&
                         f.pair_b.load() >= 0 && f.pair_a.load() != f.pair_b.load();
    if (meeting) {
        // inside the fill, outside the pool's lock: wait for the other half of the pair to arrive, so a serialized
        // build (one big lock around the read) fails this case instead of passing it by luck
        f.bump_peak();
        for (int spin = 0; spin < 400 && f.in_pair.load(std::memory_order_acquire) < 2; ++spin)
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
    } else if (f.slow.load(std::memory_order_relaxed) == expert) {
        std::this_thread::sleep_for(std::chrono::milliseconds(kSlowMs));
    }
    if (f.mute.load(std::memory_order_relaxed) == expert) {
        if (meeting) --f.in_pair;
        return false;   // the file has no such row: dst untouched, and the pool puts the bytes back
    }
    write_row(expert, dst);
    if (meeting) --f.in_pair;
    return true;
}

void* src_alloc(void*, std::size_t bytes) { return aligned_alloc(16, bytes); }
void src_free(void*, void* p, std::size_t) { free(p); }

// The pool is not movable, so a desk builds it in place from these two: the file and the chunks, both injected.
fnx::l3::Source make_src(Source& f) {
    fnx::l3::Source s;
    s.ud = &f;
    s.row_bytes = &src_row_bytes;
    s.fill = &src_fill;
    return s;
}
fnx::l3::Alloc make_alloc() {
    fnx::l3::Alloc a;
    a.ud = nullptr;
    a.alloc = &src_alloc;
    a.free = &src_free;
    return a;
}

}  // namespace

int main() {
    using namespace std::chrono;
    constexpr int kOk = fnx::l3::OK;

    // 1. eight mandatory readers, one cold expert: all eight get the row, and the file is read once
    {
        Source f;
        fnx::l3::Pool pool(make_src(f), make_alloc(), kExperts, 64 * kRow, 8 * kRow);
        f.slow = 3;
        std::atomic<int> ok_count{0}, refused{0}, bad{0};
        std::atomic<uintptr_t> seen{0};
        std::vector<std::thread> ts;
        for (int t = 0; t < 8; ++t)
            ts.push_back(std::thread([&] {
                const char* p = nullptr;
                const int r = pool.ensure(3, &p, /*wait=*/true);
                if (r != kOk) { refused.fetch_add(1, std::memory_order_relaxed); return; }
                if (!matches(p, 3, "eight waiters")) { bad.fetch_add(1, std::memory_order_relaxed); return; }
                uintptr_t want = 0;
                if (seen.compare_exchange_strong(want, (uintptr_t) p)) ok_count.fetch_add(1, std::memory_order_relaxed);
                else if (want != (uintptr_t) p) bad.fetch_add(1, std::memory_order_relaxed);
                else ok_count.fetch_add(1, std::memory_order_relaxed);
                pool.release(3);
            }));
        for (std::thread& t : ts) t.join();
        check(refused.load() == 0, "eight waiters: someone was told to come back later");
        check(bad.load() == 0, "eight waiters: a row differed or an address differed");
        check(ok_count.load() == 8, "eight waiters: not every thread was answered");
        const fnx::l3::Stats st = pool.stats();
        check(st.built == 1, "eight waiters: the row was filled more than once");
        check(st.waits >= 1, "eight waiters: nothing ever slept, so the wait path is not what answered them");
        check(st.ready_rows == 1 && st.pinned_rows == 0, "eight waiters: the references did not all come back");
        verdict("eight mandatory readers share one cold row");
    }

    // 2. waiting is opt-in: an opportunistic ask during a build says BUILDING, answers no address, and sleeps for none
    {
        Source f;
        fnx::l3::Pool pool(make_src(f), make_alloc(), kExperts, 64 * kRow, 8 * kRow);
        f.slow = 5;
        std::thread builder([&] {
            const char* p = nullptr;
            if (pool.ensure(5, &p, /*wait=*/true) != kOk) check(false, "opportunistic: the builder itself was refused");
            else pool.release(5);
        });
        for (int spin = 0; spin < 400 && f.fills.load(std::memory_order_relaxed) == 0; ++spin)
            std::this_thread::sleep_for(milliseconds(5));
        const unsigned long long waits_before = pool.stats().waits;
        const char* p = nullptr;
        const int r = pool.ensure(5, &p, /*wait=*/false);
        check(r == (int) fnx::l3::BUILDING, "opportunistic: a mid-build ask did not answer BUILDING");
        check(p == nullptr, "opportunistic: BUILDING handed out an address anyway");
        check(pool.state_of(5) == (int) fnx::l3::Pool::BUILDING, "opportunistic: the row is not marked building");
        builder.join();
        check(pool.state_of(5) == (int) fnx::l3::Pool::READY, "opportunistic: the build did not finish");
        check(pool.stats().waits == waits_before, "opportunistic: the non-waiting ask slept anyway");
        verdict("a non-waiting reader still gets told later");
    }

    // 3. two different experts, filled at the same moment: the file read happens outside the lock
    {
        Source f;
        fnx::l3::Pool pool(make_src(f), make_alloc(), kExperts, 64 * kRow, 8 * kRow);
        f.pair_a = 7;
        f.pair_b = 9;
        std::atomic<int> both{0}, badbytes{0};
        auto one = [&](int e) {
            const char* p = nullptr;
            if (pool.ensure(e, &p, true) != kOk) check(false, "parallel builds: expert " + std::to_string(e) + " refused");
            else if (!matches(p, e, "parallel builds")) badbytes.fetch_add(1, std::memory_order_relaxed);
            else both.fetch_add(1, std::memory_order_relaxed);
            pool.release(e);
        };
        std::thread a([&] { one(7); }), b([&] { one(9); });
        a.join();
        b.join();
        check(both.load() == 2 && badbytes.load() == 0, "parallel builds: both experts did not get their own bytes");
        check(f.peak.load(std::memory_order_relaxed) >= 2,
              "parallel builds: the two reads never overlapped, so the lock is holding the file");
        check(pool.stats().built == 2, "parallel builds: the built count is not two");
        verdict("two cold experts are filled at the same moment");
    }

    // 4. a source that cannot answer: bounded, no stranded waiter, and the row is still buildable afterwards
    {
        Source f;
        fnx::l3::Pool pool(make_src(f), make_alloc(), kExperts, 64 * kRow, 8 * kRow);
        f.mute = 11;
        f.slow = 11;
        const auto t0 = steady_clock::now();
        const char* p = nullptr;
        const int r = pool.ensure(11, &p, /*wait=*/true);
        const double secs = duration_cast<microseconds>(steady_clock::now() - t0).count() / 1e6;
        check(r == (int) fnx::l3::REFUSED, "a mute source: the wait did not end in REFUSED");
        check(p == nullptr, "a mute source: REFUSED came back with an address");
        check(pool.state_of(11) == (int) fnx::l3::Pool::ABSENT, "a mute source: the row is stuck in building");
        check(secs < 2.0, "a mute source: the wait ran on past its bounded time");
        f.mute = -1;
        f.slow = -1;
        const int r2 = pool.ensure(11, &p, /*wait=*/true);
        check(r2 == kOk, "a mute source: the row could not be built once the file could answer");
        check(matches(p, 11, "a mute source, second ask"), "a mute source: the row built later is not the file's row");
        pool.release(11);
        verdict("a refusal wakes everyone and leaves the row buildable");
    }

    // 5. a storm of mandatory reads: every thread, every expert, every time -- real bytes and nothing dropped
    {
        Source f;
        fnx::l3::Pool pool(make_src(f), make_alloc(), kExperts, 24 * kRow, 4 * kRow);   // a bound smaller than the working set
        std::atomic<int> answered{0}, wrong{0}, turned_away{0};
        std::vector<std::thread> ts;
        for (int t = 0; t < 6; ++t)
            ts.push_back(std::thread([&] {
                for (int pass = 0; pass < 4; ++pass)
                    for (int e = 0; e < kExperts; ++e) {
                        const char* p = nullptr;
                        const int r = pool.ensure(e, &p, /*wait=*/true);
                        if (r != kOk) { turned_away.fetch_add(1, std::memory_order_relaxed); continue; }
                        if (!matches(p, e, "storm")) { wrong.fetch_add(1, std::memory_order_relaxed); continue; }
                        answered.fetch_add(1, std::memory_order_relaxed);
                        pool.release(e);
                    }
            }));
        for (std::thread& t : ts) t.join();
        check(turned_away.load() == 0, "storm: a mandatory reader was told later, which is a dropped expert");
        check(wrong.load() == 0, "storm: a row read back differed from the source");
        check(answered.load() == 6 * 4 * kExperts, "storm: not every ask was answered with bytes");
        // the bound holds fewer rows than the storm asked for, so a warm row had to be given up at some point
        check(pool.stats().dropped > 0, "storm: the bound never bit, so it was not really tested");
        check(pool.stats().size_mismatch == 0, "storm: the row size was asked more than one way");
        verdict("a storm of mandatory reads drops no expert and no byte");
    }

    std::printf("l3_wait_test: waits answer real rows, non-wait still says later, and a refusal never strands a reader\n");
    return fails ? 1 : 0;
}
