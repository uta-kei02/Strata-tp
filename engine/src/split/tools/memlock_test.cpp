// src/memlock.hpp: the split engine locks its host-read tables as far as the machine lets it and never fails because of it. No GPU. Cases:
//   1 plan     budget handed out in order: the first part first, page-sized pieces, cut by the memory-lock limit and by the free RAM
//   2 fake     an mlock that always succeeds / always fails / fails past a total: no exception, the numbers add up, the tables are untouched, the line is right
//   3 real     the real mlock under a lowered RLIMIT_MEMLOCK in a child process (the lock may fail or succeed; either way the lock call returns and the bytes are intact)
//   4 raise    a soft limit below the need and a hard limit above it is raised (child process)
//   5 prefault read_in=false (FNX_TABLE_PREFAULT=0, design step6 3.4-2) leaves the pages past the locked prefix to demand paging:
//              a fresh mapping faulted page by page costs the process page faults, the same mapping left alone costs
//              none, and the bytes read back the same either way. Minor faults are the measure because a page cache
//              this box has no reason to shrink keeps every page of the file resident either way (measured: mincore
//              answers 1024/1024 before and after madvise(MADV_DONTNEED) and after five posix_fadvise(DONTNEED))
#include "../src/memlock.hpp"

#include <sys/mman.h>
#include <sys/resource.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <fcntl.h>
#include <unistd.h>

#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

using namespace fnx;

namespace {

int fails = 0;
#define CHECK(c)                                                                                  \
    do {                                                                                          \
        if (!(c)) {                                                                               \
            std::printf("FAIL line %d: %s\n", __LINE__, #c);                                      \
            ++fails;                                                                              \
        }                                                                                         \
    } while (0)

constexpr size_t MiB = 1u << 20;

uint8_t* map_pages(size_t n, uint8_t seed) {
    void* p = mmap(nullptr, n, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (p == MAP_FAILED) std::abort();
    auto* b = (uint8_t*) p;
    for (size_t i = 0; i < n; ++i) b[i] = (uint8_t) (seed + i * 7);
    return b;
}
uint64_t sum(const uint8_t* b, size_t n) {
    uint64_t s = 0;
    for (size_t i = 0; i < n; ++i) s = s * 31 + b[i];
    return s;
}

std::atomic<uint64_t> g_locked{0}, g_calls{0}, g_cap{UINT64_MAX};
int fake_ok(const void*, size_t) { ++g_calls; return 0; }
int fake_fail(const void*, size_t) { ++g_calls; errno = ENOMEM; return -1; }
int fake_cap(const void*, size_t n) {   // like the kernel: a call that would pass the allowance fails whole
    ++g_calls;
    uint64_t cur = g_locked.load();
    for (;;) {
        if (cur + n > g_cap.load()) { errno = ENOMEM; return -1; }
        if (g_locked.compare_exchange_weak(cur, cur + n)) return 0;
    }
}

std::vector<LockPart> two_parts(uint8_t* a, size_t na, uint8_t* b, size_t nb) {
    LockPart x, y;
    x.name = "token_embd.weight"; x.data = a; x.nbytes = na;
    y.name = "per_layer_token_embd.weight"; y.data = b; y.nbytes = nb;
    return {x, y};
}

void test_plan() {
    uint8_t* a = map_pages(2 * MiB, 1);
    uint8_t* b = map_pages(8 * MiB, 2);
    auto parts = two_parts(a, 2 * MiB, b, 8 * MiB);
    std::vector<uint64_t> t;
    LockEnv e;   // nothing limits
    CHECK(plan_lock(parts, e, t) == 10 * MiB && t[0] == 2 * MiB && t[1] == 8 * MiB);
    e.limit = 1 * MiB;   // the limit cuts inside the first part: the second gets nothing
    CHECK(plan_lock(parts, e, t) == 1 * MiB && t[0] == 1 * MiB && t[1] == 0);
    e.limit = 5 * MiB;   // the first whole, the second its start
    CHECK(plan_lock(parts, e, t) == 5 * MiB && t[0] == 2 * MiB && t[1] == 3 * MiB);
    e.limit = 0;
    CHECK(plan_lock(parts, e, t) == 0);
    e = LockEnv{};
    e.avail = 12 * MiB; e.reserve = 9 * MiB;   // the free RAM leaves 3 MiB
    bool ram = false;
    CHECK(plan_lock(parts, e, t, &ram) == 3 * MiB && ram);
    e.avail = 4 * MiB;   // below the reserve: nothing
    CHECK(plan_lock(parts, e, t, &ram) == 0 && ram);
    munmap(a, 2 * MiB); munmap(b, 8 * MiB);
}

void test_fake() {
    uint8_t* a = map_pages(2 * MiB + 100, 3);   // not a whole number of pages: the piece edges must still work
    uint8_t* b = map_pages(8 * MiB + 17, 4);
    const uint64_t sa = sum(a, 2 * MiB + 100), sb = sum(b, 8 * MiB + 17);
    // everything locks: no line
    {
        auto parts = two_parts(a, 2 * MiB + 100, b, 8 * MiB + 17);
        g_calls = 0;
        LockOutcome o = lock_parts(parts, LockEnv{}, fake_ok);
        CHECK(o.locked == o.want && o.want == 10 * MiB + 117);
        CHECK(parts[0].locked == parts[0].nbytes && parts[1].locked == parts[1].nbytes);
        CHECK(lock_line(parts, o).empty());
        CHECK(g_calls > 0);
    }
    // the limit lets the first part and a bit of the second: partial, the line says "only partly" and names the limit
    {
        auto parts = two_parts(a, 2 * MiB + 100, b, 8 * MiB + 17);
        LockEnv e;
        e.limit = 4 * MiB;
        LockOutcome o = lock_parts(parts, e, fake_ok);
        CHECK(parts[0].locked == parts[0].nbytes);
        CHECK(parts[1].locked > 0 && parts[1].locked < parts[1].nbytes);
        CHECK(o.locked <= 4 * MiB + 4096);
        const std::string l = lock_line(parts, o);
        CHECK(l.find(" of its ") != std::string::npos && l.find("locked in RAM") != std::string::npos && l.find("at most 4 MiB") != std::string::npos);
        CHECK(l.find("runs as usual") != std::string::npos);
    }
    // nothing may be locked: mlock is not even called, the tables are read in, the line says "not locked"
    {
        auto parts = two_parts(a, 2 * MiB + 100, b, 8 * MiB + 17);
        LockEnv e;
        e.limit = 0;
        g_calls = 0;
        LockOutcome o = lock_parts(parts, e, fake_ok);
        CHECK(o.locked == 0 && g_calls == 0);
        const std::string l = lock_line(parts, o);
        CHECK(l.find("not locked in RAM") != std::string::npos);
    }
    // the system refuses although the plan allowed it (another process took the allowance): no throw, nothing counted as locked, the errno in the line
    {
        auto parts = two_parts(a, 2 * MiB + 100, b, 8 * MiB + 17);
        LockEnv e;   // no limit known
        LockOutcome o = lock_parts(parts, e, fake_fail);
        CHECK(o.locked == 0 && o.err == ENOMEM);
        CHECK(lock_line(parts, o).find("the system refused") != std::string::npos);
    }
    // the allowance runs out in the middle (a kernel that fails a call whole): a partial state, no throw, the count equals what the fake locked
    {
        auto parts = two_parts(a, 2 * MiB + 100, b, 8 * MiB + 17);
        g_locked = 0; g_cap = 6 * MiB;
        LockOutcome o = lock_parts(parts, LockEnv{}, fake_cap);
        CHECK(o.locked > 0 && o.locked < o.want);
        CHECK(o.locked == g_locked.load());
        CHECK(!lock_line(parts, o).empty());
        g_cap = UINT64_MAX;
    }
    // RAM short: the line names the reserve
    {
        auto parts = two_parts(a, 2 * MiB + 100, b, 8 * MiB + 17);
        LockEnv e;
        e.avail = 6 * MiB; e.reserve = 5 * MiB;
        LockOutcome o = lock_parts(parts, e, fake_ok);
        CHECK(o.limited_by_ram && o.locked <= 1 * MiB + 4096);
        CHECK(lock_line(parts, o).find("less than") != std::string::npos);
    }
    CHECK(sum(a, 2 * MiB + 100) == sa && sum(b, 8 * MiB + 17) == sb);   // the tables are exactly as they were
    munmap(a, 2 * MiB + 100); munmap(b, 8 * MiB + 17);
}

// runs `f` in a child (limits set there stay there); returns the child's exit code
template <class F> int in_child(F f) {
    const pid_t pid = fork();
    if (pid == 0) _exit(f());
    int st = 0;
    waitpid(pid, &st, 0);
    return WIFEXITED(st) ? WEXITSTATUS(st) : 99;
}

// the sentences in the owner's wording of 11-11, at the real sizes
void test_words() {
    const uint64_t G = 1ull << 30;
    std::vector<LockPart> none;
    LockOutcome o;
    o.want = (size_t) (27.5 * G);
    o.env.limit = 8 * (1ull << 20);
    o.locked = 0;
    CHECK(lock_line(none, o) == "Split engine: its word tables (27.5 GiB) are not locked in RAM (this account may lock at most 8 MiB). It runs as usual. The tables are read into memory at the start; "
                                "only if the PC runs short of memory can long prompts slow down.");
    o.locked = 8u << 20;   // a sliver of a table of GiB counts as nothing locked
    CHECK(lock_line(none, o).find("are not locked in RAM") != std::string::npos);
    o.locked = (size_t) (14.0 * G);
    o.env.limit = 14 * G;
    CHECK(lock_line(none, o) == "Split engine: 14.0 of its 27.5 GiB of word tables are locked in RAM (this account may lock at most 14.0 GiB). It runs as usual. The rest is read into memory at the start; "
                                "only if the PC runs short of memory can long prompts slow down.");
    o.env.limit = UINT64_MAX;
    o.limited_by_ram = true;
    o.env.reserve = (uint64_t) (6.3 * G);
    CHECK(lock_line(none, o).find("(locking more would leave less than 6.3 GiB of RAM free)") != std::string::npos);
    o.locked = o.want;
    CHECK(lock_line(none, o).empty());
    // Step 6c: a caller that declined the read-in says so, and the standing promise is gone from that line. The
    // third argument (a reason of the caller's own) and the fourth (the tail) are independent of each other.
    o.locked = (size_t) (14.0 * G);
    o.env.limit = 14 * G;
    o.limited_by_ram = false;
    const std::string declined =
        lock_line(none, o, "this account was capped by hand", "Its rows are left to demand paging (FNX_TABLE_PREFAULT=0).");
    CHECK(declined.find("(this account was capped by hand)") != std::string::npos);
    CHECK(declined.find("Its rows are left to demand paging (FNX_TABLE_PREFAULT=0).") != std::string::npos);
    CHECK(declined.find("is read into memory at the start") == std::string::npos);
    CHECK(lock_line(none, o, "", "") == lock_line(none, o));   // an empty override is not an override
    o.locked = 0;
    CHECK(lock_line(none, o, "", "Its rows are left to demand paging (FNX_TABLE_PREFAULT=0).")
              .find("are not locked in RAM (this account may lock at most 14.0 GiB). It runs as usual. Its rows are left") != std::string::npos);
}

// Case 5. A file mapping, the way the model's tables really are (src/gguf.cpp:272 maps them MAP_SHARED): the pages
// past the locked prefix are the question. A fake mlock is used on purpose -- the case is about the touch loop, not
// about the kernel's lock, and a real lock would fault the pages it locks by itself. The measure is minor faults on a
// mapping that has never been touched: 16 threads over 32 MiB is 512 faults at the kernel's 64 KiB fault-around, and
// touching nothing is the cost of starting those threads and nothing more. That cost is not a constant: under a
// sanitizer the instrumentation and its shadow pages fault on every thread, so it is measured on its own (a control
// window on a mapping nobody reads) and the two "left alone" claims are made against it -- a table left alone costs
// no more than the threads, a table read in costs at least half its pages on top of them.
void test_prefault() {
    const size_t n = 32u * MiB;
    char path[256];
    std::snprintf(path, sizeof path, "%s/memlock_pf_%d.bin", getenv("TMPDIR") ? getenv("TMPDIR") : "/tmp", (int) getpid());
    int fd = ::open(path, O_RDWR | O_CREAT | O_TRUNC, 0644);
    if (fd < 0) std::abort();
    std::vector<uint8_t> bytes(n);
    for (size_t i = 0; i < n; ++i) bytes[i] = (uint8_t) (i * 31 + 7);
    if (::write(fd, bytes.data(), n) != (ssize_t) n) std::abort();
    if (::fsync(fd) != 0) std::abort();

    auto faults = [] {
        struct rusage ru;
        getrusage(RUSAGE_SELF, &ru);
        return (long long) ru.ru_minflt;
    };
    auto parts_over = [&](const void* m) {
        LockPart p;
        p.name = "per_layer_token_embd.weight";
        p.data = (const uint8_t*) m;
        p.nbytes = n;
        std::vector<LockPart> v;
        v.push_back(p);
        return v;
    };
    auto parts_over_small = [&](const void* m) {
        LockPart p;
        p.name = "per_layer_token_embd.weight";
        p.data = (const uint8_t*) m;
        p.nbytes = MiB;
        std::vector<LockPart> v;
        v.push_back(p);
        return v;
    };
    LockEnv env;
    env.limit = 0;   // nothing to lock: the whole table is the "rest" the knob is about

    // (ctl) what the harness and the 16 lockers cost when they are asked to read nothing at all: the same call, the
    // same thread count, over a 1 MiB mapping nobody touches. This is the floor the two claims below are made on.
    void* ctl = mmap(nullptr, MiB, PROT_READ, MAP_SHARED, fd, 0);
    if (ctl == MAP_FAILED) std::abort();
    LockEnv env_ctl;
    env_ctl.limit = 0;
    const long long fc = faults();
    std::vector<LockPart> cp = parts_over_small(ctl);
    const LockOutcome out_ctl = lock_parts(cp, env_ctl, fake_ok, false);
    const long long faulted_ctl = faults() - fc;
    CHECK(out_ctl.locked == 0);
    CHECK(faulted_ctl >= 0);

    // (a) the knob off: a fresh mapping, and no byte of it touched
    void* left = mmap(nullptr, n, PROT_READ, MAP_SHARED, fd, 0);
    if (left == MAP_FAILED) std::abort();
    g_calls = 0;
    const long long f0 = faults();
    std::vector<LockPart> lp = parts_over(left);
    const LockOutcome out_left = lock_parts(lp, env, fake_ok, false);
    const long long faulted_left = faults() - f0;
    CHECK(out_left.locked == 0);
    CHECK(g_calls.load() == 0);            // an account that allows nothing asks no lock, either way
    CHECK(faulted_left <= faulted_ctl + 64);   // the threads, and nothing else

    // (b) the standing behaviour: the same mapping, faulted through
    void* read = mmap(nullptr, n, PROT_READ, MAP_SHARED, fd, 0);
    if (read == MAP_FAILED) std::abort();
    g_calls = 0;
    const long long f1 = faults();
    std::vector<LockPart> rp = parts_over(read);
    const LockOutcome out_read = lock_parts(rp, env, fake_ok, true);
    const long long faulted_read = faults() - f1;
    CHECK(out_read.locked == 0);
    // 512 faults at the box's 64 KiB fault-around; half of that is claimed, the count itself is the box's
    CHECK(faulted_read >= faulted_left + (long long) (n / (128u * 1024u)));
    CHECK(faulted_read > faulted_ctl * 2);

    // (c) locked prefix + demand-paged rest: half the table locked, the other half left, and the split lands where it
    // was asked for while the second half stays un-faulted
    void* half = mmap(nullptr, n, PROT_READ, MAP_SHARED, fd, 0);
    if (half == MAP_FAILED) std::abort();
    LockEnv env2;
    env2.limit = n / 2;
    const long long f2 = faults();
    std::vector<LockPart> hp = parts_over(half);
    const LockOutcome out_half = lock_parts(hp, env2, fake_ok, false);
    const long long faulted_half = faults() - f2;
    CHECK(out_half.locked == n / 2);   // the prefix the account allowed, page-rounded and complete
    CHECK(hp[0].locked == n / 2);
    CHECK(faulted_half <= faulted_ctl + 64);   // and the half past it is the next reader's fault, not this one's

    // (d) either way the bytes are the model's own -- leaving a table unread at the start loses nothing
    uint64_t want = 0;
    for (size_t i = 0; i < n; ++i) want = want * 31 + bytes[i];
    CHECK(sum((const uint8_t*) left, n) == want);
    CHECK(sum((const uint8_t*) read, n) == want);
    CHECK(sum((const uint8_t*) half, n) == want);

    munmap(ctl, MiB);
    munmap(left, n);
    munmap(read, n);
    munmap(half, n);
    ::close(fd);
    ::unlink(path);
}

// Case 6. FNX_MLOCK_MAX_GIB (design step6 3.4-3): the cap is the operator's answer to a frame the engine cannot see.
// RLIMIT_MEMLOCK and /proc/meminfo are both host-wide, so inside a 16 GiB cgroup the standing budget still hands the
// lock the whole 27.5 GiB word table, and a locked page is charged to the group and cannot leave it. The cap spends
// the same account as the memory-lock limit, so plan_lock may not hand out a byte past it, a cap of "off" or a junk
// number is not a cap, and a cap above what the box allows loosens nothing.
void test_mlock_cap() {
    const int rc = in_child([] {
        const uint64_t G = 1ull << 30;
        const uint64_t need = 30 * G;
        (void) read_lock_env(need);   // the first read may raise the soft limit; compare against the state after it
        const LockEnv plain = read_lock_env(need);   // what the kernel and meminfo say with nothing asked

        if (::setenv("FNX_MLOCK_MAX_GIB", "2", 1) != 0) return 80;
        if (mlock_cap_bytes() != 2 * G) return 91;   // 2 GiB asked, 2 GiB capped
        const LockEnv capped = read_lock_env(need);
        if (capped.limit > 2 * G) return 92;         // the budget may not exceed the cap
        if (capped.limit > plain.limit) return 93;   // ... nor above what stood before: a cap never loosens
        if (plain.limit != UINT64_MAX && plain.limit < 2 * G && capped.limit != plain.limit) return 94;
        if (capped.avail != plain.avail || capped.reserve != plain.reserve) return 95;   // only the account moved

        // the plan stops at the cap: a 40 GiB table part, 2 GiB of account, and page-rounded arithmetic
        LockPart big;
        big.name = "per_layer_token_embd.weight";
        big.data = map_pages(4096, 3);
        big.nbytes = 40 * G;
        std::vector<LockPart> parts;
        parts.push_back(big);
        LockEnv e;
        e.limit = capped.limit;
        std::vector<uint64_t> t;
        const uint64_t handed = plan_lock(parts, e, t);
        if (handed > 2 * G || t[0] > 2 * G) return 96;
        if (e.limit == 2 * G && handed != 2 * G) return 97;   // an account of 2 GiB spends exactly 2 GiB here
        // and the one line says which account ran out, with the capped number in it
        LockOutcome o;
        o.want = (size_t) big.nbytes;
        o.locked = 1 * G;
        o.env = e;
        const std::string line = lock_line(parts, o);
        if (line.find("may lock at most 2.0 GiB") == std::string::npos) return 98;

        ::unsetenv("FNX_MLOCK_MAX_GIB");
        if (mlock_cap_bytes() != 0) return 99;
        ::setenv("FNX_MLOCK_MAX_GIB", "off", 1);
        if (mlock_cap_bytes() != 0) return 100;   // "off" is not a number: the standing budget, never a zero lock
        if (read_lock_env(need).limit != plain.limit) return 101;
        ::setenv("FNX_MLOCK_MAX_GIB", "-1", 1);
        if (mlock_cap_bytes() != 0) return 102;
        // A cap far above the box binds nothing that was going to be spent: the account may read the cap instead of
        // "no limit" (the min is the account the line then names), but it never loosens and never shrinks the plan.
        ::setenv("FNX_MLOCK_MAX_GIB", "100000", 1);
        const LockEnv huge = read_lock_env(need);
        if (huge.limit > plain.limit) return 103;
        std::vector<uint64_t> th;
        if (plan_lock(parts, huge, th) < handed) return 104;
        return 0;
    });
    if (rc != 0) std::printf("mlock_cap child rc=%d\n", rc);
    CHECK(rc == 0);
}

void test_real() {
    // the soft AND hard limit are lowered to 256 KiB: the soft limit cannot be raised, the real mlock refuses most of 10 MiB (a process with CAP_IPC_LOCK is not limited: then all locks)
    const int rc = in_child([] {
        struct rlimit lo { 256 * 1024, 256 * 1024 };
        if (setrlimit(RLIMIT_MEMLOCK, &lo) != 0) return 90;
        uint8_t* a = map_pages(2 * MiB, 5);
        uint8_t* b = map_pages(8 * MiB, 6);
        const uint64_t sa = sum(a, 2 * MiB), sb = sum(b, 8 * MiB);
        auto parts = two_parts(a, 2 * MiB, b, 8 * MiB);
        const LockEnv e = read_lock_env(10 * MiB);
        LockOutcome o = lock_parts(parts, e);   // must return, whatever the kernel says
        const bool privileged = o.locked == o.want;
        if (!privileged && o.locked > 256 * 1024 + 4096) return 91;
        if (!privileged && lock_line(parts, o).empty()) return 92;
        if (sum(a, 2 * MiB) != sa || sum(b, 8 * MiB) != sb) return 93;
        return 0;
    });
    CHECK(rc == 0);
}

void test_raise() {
    // soft 128 KiB, hard 64 MiB, need 10 MiB: the soft limit is raised (privileged or not) and the whole lock succeeds
    const int rc = in_child([] {
        struct rlimit lo { 128 * 1024, 64 * MiB };
        if (setrlimit(RLIMIT_MEMLOCK, &lo) != 0) return 77;   // the hard limit of this process is already below 64 MiB (a test run under ulimit -l 8192): it cannot be raised here, the case does not apply
        const LockEnv e = read_lock_env(10 * MiB);
        if (!e.raised) return 91;
        struct rlimit now {};
        getrlimit(RLIMIT_MEMLOCK, &now);
        if (now.rlim_cur != 64 * MiB) return 92;   // need + 1 GiB, capped at the hard limit
        uint8_t* a = map_pages(2 * MiB, 7);
        uint8_t* b = map_pages(8 * MiB, 8);
        auto parts = two_parts(a, 2 * MiB, b, 8 * MiB);
        LockOutcome o = lock_parts(parts, e);
        if (o.locked != o.want && !(e.avail != UINT64_MAX && e.avail < o.want + e.reserve)) return 93;   // all locked, unless this PC is short of RAM
        return 0;
    });
    CHECK(rc == 0 || rc == 77);
}

}  // namespace

int main() {
    test_plan();
    test_fake();
    test_words();
    test_real();
    test_raise();
    test_prefault();
    test_mlock_cap();
    std::printf("%s\n", fails ? "memlock_test: FAILED" : "memlock_test: all passed");
    return fails ? 1 : 0;
}
