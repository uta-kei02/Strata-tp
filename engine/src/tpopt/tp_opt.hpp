// engine/src/tpopt/tp_opt.hpp - the three limits this TP build has to live inside, in one place: the share of each card's
// VRAM the resident experts may take (MAX VRAM の 80% by default), the whole-box host RAM ceiling (OS 込み 56 GiB by
// default) and the CPU share (50% by default). Every one of them is a parameter, never a compiled-in constant: command line
// (the launcher), environment, and the engine's FNX_* variables all reach the same numbers.
//
// Why the VRAM share and not just "all that is free": the 5070 is an optional third card, and the hot experts that miss on
// the two 2080 Ti's are meant to land there. A card that grabs everything free leaves nothing for the KV cache, the arena
// and the desktop compositor, and the first big prompt OOMs or pushes the box into swap - the exact failures this build is
// supposed to stop. Capping at a share of the card's own total is also what makes an asymmetric set (22 GiB + 22 GiB + 12
// GiB) plan sanely: the small card is never asked to hold what the big ones hold.
//
// Why the CPU share is read here and not just set by the launcher: with CPU Hybrid TP on, the workers are barrier-synced,
// so 20 workers inside a 50%-of-32-threads quota means every worker runs at half speed and one stalled worker stalls the
// barrier (measured on the release: 10 workers per card, 4 threads left for the OS and the recorder). Clamping the worker
// count to the CPUs actually allowed is cheaper than paying that stall.
//
// Header only, no CUDA and no GPU: it is compiled into the engine and can be read by a plain C++ test.
#pragma once

#include <sched.h>

#include <atomic>
#include <chrono>
#include <climits>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#if defined(__linux__)
#include <cerrno>
#include <linux/futex.h>
#include <sys/syscall.h>
#include <unistd.h>
#endif

#include "strata/kernels/cpu/cgroup_cpu.hpp"

namespace tpopt {

inline double clampd(double x, double lo, double hi) { return x < lo ? lo : (x > hi ? hi : x); }

// a number from the environment: unset, empty or unparseable keeps the default
inline double env_num(const char* name, double dflt) {
    const char* v = std::getenv(name);
    if (!v || !*v) return dflt;
    char* end = nullptr;
    const double x = std::strtod(v, &end);
    if (!end || end == v) return dflt;
    return x;
}

// MAX VRAM の使い上限（割合 0..1）。FNX_VRAM_PCT wins, then STRATA_TP_VRAM_PCT, default 80%.
inline double vram_fraction() {
    const double pct = env_num("FNX_VRAM_PCT", env_num("STRATA_TP_VRAM_PCT", 80.0));
    return clampd(pct, 1.0, 100.0) / 100.0;
}

// What one card may spend on resident experts: never more than vram_fraction() of its own total (the rule the RTX 5070
// overflow tier runs by too), never more than what is actually free on it, and always with `reserve_gib` of KV cache and
// workspace left out of both. Below that floor it is better to keep experts in host RAM than to fail the load.
inline double expert_budget_gib(double total_gib, double free_gib, double reserve_gib) {
    if (total_gib <= 0.0 || free_gib <= 0.0) return 0.0;
    const double capped = total_gib * vram_fraction();
    const double room = (capped < free_gib ? capped : free_gib) - (reserve_gib > 0.0 ? reserve_gib : 0.0);
    return room < 2.0 ? 0.0 : room;
}

// The whole-box host RAM ceiling, OS and page cache included: STRATA_TP_MEM_CAP_GIB, then FNX_RAM_LIMIT_GB, default 56 GiB.
// (The launcher also sets a cgroup memory.max with the same number; this is the soft cap for when it cannot.)
inline double mem_cap_gib() {
    const double c = env_num("STRATA_TP_MEM_CAP_GIB", env_num("FNX_RAM_LIMIT_GB", 56.0));
    return c > 0.0 ? c : 56.0;
}

// /proc/meminfo: total and MemAvailable in GiB; false when the file cannot be read (a container without /proc)
inline bool meminfo(double& total_gib, double& avail_gib) {
    std::ifstream f("/proc/meminfo");
    if (!f.is_open()) return false;
    double total_kb = 0.0, avail_kb = 0.0;
    std::string key;
    long long val = 0;
    char unit[32] = {};
    while (f >> key >> val) {
        f.getline(unit, sizeof(unit));
        if (key == "MemTotal:") total_kb = (double) val;
        else if (key == "MemAvailable:") avail_kb = (double) val;
    }
    if (total_kb <= 0.0) return false;
    total_gib = total_kb / (1024.0 * 1024.0);
    avail_gib = avail_kb / (1024.0 * 1024.0);
    return true;
}

// How much RAM is still the engine's to use under the ceiling: the ceiling minus what the rest of the box is holding right
// now (MemTotal - MemAvailable: the kernel counts clean page cache as available, so a warm GGUF cache does not count here),
// and never more than MemAvailable itself. The second bound matters when the ceiling is above what the box has (a 62 GiB
// machine asked to live under 80 GiB, or a desktop eating half of it): the arithmetic alone would hand out RAM that is not
// there, and the host would pay for it in swap rather than the planner noticing.
inline double ram_allowance_gib() {
    double total = 0.0, avail = 0.0;
    if (!meminfo(total, avail)) return -1.0;   // unknown: the caller must not fail the start over a number it cannot read
    const double room = mem_cap_gib() - (total - avail);
    return avail < room ? avail : room;
}

// CPUs the box will really give this process: the affinity mask, the cgroup cpu quota (what systemd-run -p CPUQuota= or
// Docker --cpus set) and STRATA_TP_CPU_PCT / FNX_CPU_PCT (default 50% of the affinity mask), all as the smallest of them.
inline double cpu_allow() {
    double allow = 0.0;
    cpu_set_t set;
    CPU_ZERO(&set);
    if (sched_getaffinity(0, sizeof(set), &set) == 0) allow = (double) CPU_COUNT(&set);
    if (allow <= 0.0) allow = (double) std::thread::hardware_concurrency();
    if (allow <= 0.0) allow = 1.0;
    std::string self;
    if (std::ifstream("/proc/self/cgroup") >> std::noskipws) {
        std::string line;
        std::ifstream f("/proc/self/cgroup");
        while (std::getline(f, line)) self += line + "\n";
    }
    const double quota = strata::kernels::cpu::cgroup_cpu_quota_at("/sys/fs/cgroup", self);
    if (quota > 0.0 && quota < allow) allow = quota;
    const double pct = env_num("STRATA_TP_CPU_PCT", env_num("FNX_CPU_PCT", 50.0));
    const double by_pct = allow * clampd(pct, 1.0, 100.0) / 100.0;
    return by_pct < 1.0 ? 1.0 : by_pct;
}

// worker threads: never more than the wanted number, the hard ceiling, or the CPUs allowed
inline int clamp_threads(int want, int hard_max) {
    int n = want > 0 ? want : 1;
    if (hard_max > 0 && n > hard_max) n = hard_max;
    const int allowed = (int) cpu_allow();
    if (n > allowed) n = allowed < 1 ? 1 : allowed;
    return n < 1 ? 1 : n;
}

// FNX_CPU_THREADS is a budget for the whole process, not per card: the CPU Hybrid TP loop starts its workers once per card,
// so a wanted 8 across three cards is 24 threads inside a quota that was sized for 8, and every barrier pays for the
// difference (a throttled worker holds the others). Split the allowed count over the cards, and never below one.
inline int clamp_threads_per_card(int want, int hard_max, int ncards) {
    const int total = clamp_threads(want, hard_max);
    const int cards = ncards > 0 ? ncards : 1;
    const int each = total / cards;
    return each < 1 ? 1 : each;
}

// One step of waiting on a flag another thread will set. Pause is right for the tens of microseconds the handover really
// takes, and wrong for anything longer: inside a CPU quota a spinning thread is a running thread, so a waiter that keeps
// pausing takes CPU away from the thread that was about to release it. After `pause_limit` steps the wait sleeps instead.
inline void pause_cpu() {
#if defined(__x86_64__) || defined(__i386__)
    __builtin_ia32_pause();
#elif defined(__aarch64__)
    asm volatile("yield" ::: "memory");
#else
    std::this_thread::yield();
#endif
}

// How long a wait may burn CPU before it sleeps, and how deep the sleep is. A pause step is ~54 ns on the box this was
// measured on, so the default window of 20,000 steps is ~1.1 ms of wall clock: enough for the real handover, short enough
// that a stalled worker does not eat the quota. The window and the sleep are start-up parameters because the release
// (8000) waits with pure pause and comes back 47 ms a round faster on long prompts - sleeping at 1 ms granularity costs
// ~0.5 ms per barrier, twice per layer (measured with out/_work/barrier_wake_probe.c), and inside a CPU quota that sleep
// also delays the thread that has work. FNX_TP_SPIN_PAUSES is the window in pause steps, FNX_TP_SLEEP_MS is the sleep
// granularity in ms and 0 there means "never sleep, keep pausing" (the release's behaviour). Both are read once per
// process: they sit inside a spin loop, so getenv must not run on every step.
inline long long spin_pause_limit() {
    static const long long v = [] {
        const double x = env_num("FNX_TP_SPIN_PAUSES", 20000.0);
        return x < 1.0 ? 1LL : (long long) x;
    }();
    return v;
}

inline int spin_sleep_ms() {
    static const int v = (int) clampd(env_num("FNX_TP_SLEEP_MS", 1.0), 0.0, 1000.0);
    return v;
}

inline void backoff(long long& spins, long long pause_limit, int sleep_ms) {
    if (++spins < pause_limit || sleep_ms <= 0) {
        pause_cpu();
        return;
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(sleep_ms));
}

// every wait in the CPU Hybrid TP loop calls this, so the window and the granularity stay tunable without a rebuild
inline void backoff(long long& spins) { backoff(spins, spin_pause_limit(), spin_sleep_ms()); }

// ---------------------------------------------------------------- rev.14: 待機は「時間」と「notify」で決める
// Why this exists, with the numbers: the pause-count window above decides "the handover is late" after ~1.1 ms, but the
// gap a worker really waits through is not one layer. The manager only moves phase1_id/phase2_id on layers that miss
// (engine/src/split/src/engine.cu:512), so a phase-1 wait spans several layers, every miss event paid a ~0.5 ms wake-up,
// and a 3,019-token decode came out at 104.66 ms a round (out/logs/bench_8002.log:4181). Turning the sleep off reaches
// 30.32 ms a round but burns 700% of a core per idle worker, and inside a 50%-of-32 CPUQuota that spin crosses the frame
// (nr_throttled +645 / +57,517 ms in the same log, :4580).
// So the wait decides with wall clock, and past the window it gives the CPU back. For the two waits this process itself
// publishes (phase1_id / phase2_id) the wait is a futex on a companion word that the publisher wakes: measured p50 0.006 ms
// and worst 0.10 ms for the whole handover, against 0.5 ms for the sleep it replaces, and the idle cost of seven workers
// falls from 14,000 ms to 10 ms of CPU per 2 s (out/_work/probe3_rev14_v0b.txt). The waits whose writer is a CUDA kernel
// (hbox->req_seq) or a counter nobody watches cannot be woken, and those keep a timer park instead.
//
// "spin" puts rev.13 back exactly (pause-count window, FNX_TP_SLEEP_MS, 0 = pure pause) without a rebuild. That is the
// escape hatch if a kernel ever stops answering the publish path; it is also how 8000 (the release build, no quota) waits.
inline bool wait_mode_spin() {
    static const bool spin = [] {
        const char* v = std::getenv("FNX_TP_WAIT_MODE");
        if (!v || !*v) v = std::getenv("STRATA_TP_WAIT_MODE");
        return v && *v && std::string(v) == "spin";
    }();
    return spin;
}

// How long a wait may still burn CPU before it parks, in microseconds of wall clock (FNX_TP_HOT_US, default 2,000).
// A decode here advances a layer every ~397 us and a miss event every ~1.2 ms (30.32 ms a round / 1.59 tok / 48 layers),
// so 2 ms keeps the real handover inside the pause and adds nothing, while an idle engine parks after 2 ms and stops
// taking quota. Raising it buys nothing measurable: waking a parked worker is already ~0.01-0.10 ms.
inline long long hot_window_us() {
    static const long long v = (long long) clampd(env_num("FNX_TP_HOT_US", 2000.0), 0.0, 600000.0);
    return v;
}

// The park is bounded (FNX_TP_PARK_MS, default 50 ms). It is a safety valve, not the normal path: all 2,380 parks in the
// measurement ended on the notify, and without a bound a lost wake-up would hang a barrier instead of costing one gap.
inline int park_timeout_ms() {
    static const int v = (int) clampd(env_num("FNX_TP_PARK_MS", 50.0), 1.0, 5000.0);
    return v;
}

// The window for the waits that cannot be woken at all (FNX_TP_IDLE_US, default 20,000 us). A decode never reaches it, so
// those waits keep pausing exactly like the release while there is work, and only a stopped request stream sleeps.
inline long long idle_window_us() {
    static const long long v = (long long) clampd(env_num("FNX_TP_IDLE_US", 20000.0), 1000.0, 6000000.0);
    return v;
}

inline long long now_ns() {
    return (long long) std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

// A wait's clock. The first 512 steps are always "only just started" (a pause is ~54 ns, so ~28 us), and after that the
// monotonic clock is read once per 512 steps: now_ns() costs about as much as a pause, so reading it every step would
// double the spin it exists to cheapen. One HotWait lives per wait, not per step.
struct HotWait {
    long long spins = 0;
    long long t0 = 0;
    void reset() { spins = 0; t0 = 0; }
    bool inside(long long window_us) {
        if (window_us <= 0) return false;
        if (++spins < 512) return true;
        if (t0 == 0) t0 = now_ns();
        return (now_ns() - t0) / 1000 < window_us;
    }
};

// One parkable wait. The futex word has to be 32 bit, which is why the workers do not park on the 64 bit phase counter
// itself; `waiters` lets the publisher skip the syscall while nobody is parked.
struct WaitSlot {
    alignas(64) std::atomic<unsigned> epoch{0};
    std::atomic<long long> waiters{0};
};

// futex rather than std::condition_variable: a condition_variable cannot wait on an atomic counter without taking a
// mutex on every barrier, and these barriers run twice a layer for every token.
inline void futex_wait32(std::atomic<unsigned>* word, unsigned expect, int timeout_ms) {
#if defined(__linux__)
    struct timespec ts { timeout_ms / 1000, (timeout_ms % 1000) * 1000000L };
    ::syscall(SYS_futex, reinterpret_cast<const unsigned*>(word), FUTEX_WAIT_PRIVATE, static_cast<int>(expect), &ts, nullptr, 0);
    // EAGAIN (the word already moved) and EINTR are fine: the caller re-reads the work counter.
#else
    (void) word; (void) expect;
    std::this_thread::sleep_for(std::chrono::milliseconds(timeout_ms));
#endif
}

inline void futex_wake32(std::atomic<unsigned>* word) {
#if defined(__linux__)
    ::syscall(SYS_futex, reinterpret_cast<const unsigned*>(word), FUTEX_WAKE_PRIVATE, INT_MAX);
#else
    (void) word;
#endif
}

// The publisher: call immediately after the work counter moved. The seq_cst bump and the seq_cst read of `waiters` are one
// half of the Dekker handshake; wait_for_work() reading the work counter after it registered is the other half.
inline void publish(WaitSlot& slot) {
    slot.epoch.fetch_add(1, std::memory_order_seq_cst);
    if (slot.waiters.load(std::memory_order_seq_cst) > 0) futex_wake32(&slot.epoch);
}

// The wait on a counter this process publishes. has_work() must be a seq_cst read of the counter that decides the wait,
// and it is called here after registering as a waiter: if the publisher saw `waiters` as 0, the registration came after it
// in the total order, so this thread's read of the work counter must see that publish. That is the whole reason there is
// no 50 ms tail (a probe that parked on the futex word alone showed p99 51 ms; the re-check removed it).
template <typename HasWork>
inline void wait_for_work(WaitSlot& slot, HotWait& hw, HasWork has_work) {
    if (wait_mode_spin()) {
        backoff(hw.spins, spin_pause_limit(), spin_sleep_ms());
        return;
    }
    if (hw.inside(hot_window_us())) {
        pause_cpu();
        return;
    }
    const unsigned snap = slot.epoch.load(std::memory_order_relaxed);
    slot.waiters.fetch_add(1, std::memory_order_seq_cst);
    if (!has_work()) futex_wait32(&slot.epoch, snap, park_timeout_ms());
    slot.waiters.fetch_sub(1, std::memory_order_seq_cst);
}

// The waits with nobody to wake them (the manager's req_seq wait, whose writer is the CUDA side, and the phase barriers).
// Pause until FNX_TP_IDLE_US without progress, then sleep 1 ms at a time: measured 0.000 ms added at the 0.2 ms and 1.0 ms
// gaps a decode really has, and an idle process stops holding the quota.
inline void wait_for_progress(HotWait& hw) {
    if (wait_mode_spin()) {
        backoff(hw.spins, spin_pause_limit(), spin_sleep_ms());
        return;
    }
    if (hw.inside(idle_window_us())) {
        pause_cpu();
        return;
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
}

// what the start-up line prints, so a log always records the policy the process is actually running
inline std::string wait_policy_text() {
    if (wait_mode_spin())
        return "spin (" + std::to_string(spin_pause_limit()) + " pauses then " + std::to_string(spin_sleep_ms()) +
               " ms sleep, 0 = pure pause)";
    return "park (pause " + std::to_string(hot_window_us()) + " us then futex park, " + std::to_string(park_timeout_ms()) +
           " ms safety valve; waits with no notifier: " + std::to_string(idle_window_us()) + " us then 1 ms)";
}

// ---------------------------------------------------------------- TP 同期 watchdog
// A collective or a stream sync that never comes back is the failure mode this cannot see from the outside: the process sits
// in cudaStreamSynchronize forever, the server answers nothing, and only a restart clears it. So the wait is armed with a
// deadline: when it passes, one plain line says which wait timed out and the process exits non-zero, which is something a
// supervisor (or a human) can act on. FNX_TP_WATCHDOG_S is the deadline (default 300 s); 0 turns the watchdog off entirely,
// which is what a long prefill on a cold disk may want.
inline double watchdog_seconds() { return env_num("FNX_TP_WATCHDOG_S", 300.0); }

inline std::atomic<long long>& wd_deadline_ms() {
    static std::atomic<long long> d{0};
    return d;
}
inline std::atomic<const char*>& wd_label() {
    static std::atomic<const char*> l{""};
    return l;
}

inline long long now_ms() {
    return (long long) std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

inline void watchdog_thread();

// start the checker once, only when the watchdog is on
inline void watchdog_start() {
    static std::once_flag once;
    std::call_once(once, [] {
        if (watchdog_seconds() <= 0.0) return;
        std::thread(watchdog_thread).detach();
    });
}

inline void watchdog_arm(const char* what) {
    const double s = watchdog_seconds();
    if (s <= 0.0) return;
    watchdog_start();
    wd_label().store(what, std::memory_order_relaxed);
    wd_deadline_ms().store(now_ms() + (long long) (s * 1000.0), std::memory_order_release);
}

inline void watchdog_clear() { wd_deadline_ms().store(0, std::memory_order_release); }

// the wait armed for its whole scope: a throw out of the middle of it (a kernel that reported an error) must not leave the
// deadline running and kill a process that is already on its way out
struct WaitGuard {
    explicit WaitGuard(const char* what) { watchdog_arm(what); }
    ~WaitGuard() { watchdog_clear(); }
    WaitGuard(const WaitGuard&) = delete;
    WaitGuard& operator=(const WaitGuard&) = delete;
};

inline void watchdog_thread() {
    for (;;) {
        std::this_thread::sleep_for(std::chrono::milliseconds(250));
        const long long deadline = wd_deadline_ms().load(std::memory_order_acquire);
        if (deadline == 0 || now_ms() < deadline) continue;
        const char* what = wd_label().load(std::memory_order_relaxed);
        std::fprintf(stderr, "fnx: TP watchdog: %s did not return within %.0f s (the cards are not answering); exiting so the supervisor can restart%c",
                     what && *what ? what : "a card wait", watchdog_seconds(), 10);
        std::fflush(stderr);
        wd_deadline_ms().store(0, std::memory_order_release);
        std::_Exit(70);
    }
}

}  // namespace tpopt

// ============================================================================================ fnx::mem (Step 8z generalized M1)
//
// The host-RAM budget as arithmetic a test can feed. Everything above reads /proc inside the formula (meminfo() at
// tp_opt.hpp:79-95, and the same straight read at memlock.hpp:142-144), so every figure it produced could only ever
// be read back off the one machine that made it. The planner below takes a snapshot in and hands a plan out, so the
// same code answers for a 128 GiB box under a 112 GiB cgroup, a 32 GiB box running a PLE-less MoE on one card, and
// the 61 GiB box it was calibrated on (logs/tmp/s8z_generalized_design_spec.md §2.3, whose five rows this file's
// unit test re-derives number for number).
//
// The correction that made a new shape necessary, in one line: "self" is not the process's VmRSS and not the
// cgroup's memory.current. The kernel counts reclaimable pages as MemAvailable, and a clean page cache is
// reclaimable - which is exactly where a warm model's 48 GiB sits - so a self that carries the resident total bills
// that cache twice: once for not being available, once for being ours. On the probe that arithmetic printed
// "host RAM ceiling 56.0 GiB ... 15.9 GiB is left, and this start needs 12.0 + 4.0 = 16.0 GiB" and refused a boot
// that had 20.9 GiB free (logs/tmp/s8z_tier1_ple_oculink_probe.txt:23). What the kernel cannot take back is pinned,
// anonymous and shared memory - VmLck + RssAnon + RssShmem. That sum is self_nonreclaimable_bytes() below, and it is
// the only "self" in this planner.
//
// M1 moves no caller: model.cpp:2325-2375 still asks tpopt::ram_allowance_gib(), so a classic boot and a grow boot
// behave byte for byte as they did until M2 replaces that guard with this plan. Header only, no CUDA, no GPU, no
// syscall: the unit test feeds all four machines in as arguments.
namespace fnx {
namespace mem {

// one GiB, so a caller that read KiB out of /proc has one place to divide
constexpr double kPlanGib = 1024.0 * 1024.0 * 1024.0;

// The bytes of this process the kernel cannot take back. NOT VmRSS, NOT memory.current: a clean page cache is
// reclaimable and MemAvailable already knows it, so folding those bytes into self charges them twice (the review's
// point, and the reason the old allowance could refuse a start that had room). The three inputs are the KiB numbers
// parse_status_kib answers for VmLck / RssAnon / RssShmem; the sum is in bytes, like every other byte count here.
inline unsigned long long self_nonreclaimable_bytes(unsigned long long vm_lck_kib, unsigned long long rss_anon_kib,
                                                    unsigned long long rss_shmem_kib) {
    return (vm_lck_kib + rss_anon_kib + rss_shmem_kib) * 1024ull;   // parse_status_kib answers KiB; this answers bytes
}

// what the box looks like from the inside at the moment the plan is asked for
struct MemSnap {
    double mem_total_gib = 0.0;             // /proc/meminfo MemTotal
    double mem_avail_gib = 0.0;             // ... MemAvailable (a clean cache counts as available, by design)
    double self_nonreclaimable_gib = 0.0;   // self_nonreclaimable_bytes() / kPlanGib, in this process's pages
    double cgroup_mem_max_gib = 0.0;        // cgroup memory.max; 0 = no cgroup cap to honour (a bare box)
};

// what the model wants, in the same units
struct ModelSnap {
    double tok_embd_gib = 0.0;   // token_embd.weight: 322.1 MiB here (dims [2560, 248320] IQ4_XS), and far less than
                                 // the PLE on every Qwen3.8 build - which is why it must never be the one that starves
    double ple_gib = 0.0;        // per_layer_token_embd.weight: 27,466.0 MiB here; 0.0 for a PLE-less MoE
    int ncard = 1;               // NCARD: FNX_L3_CAP_MIB is per card, so the account carries ncard times it
};

// the operator's hand on the arithmetic: every field is auto (< 0 / unset) unless they named it, which is what lets
// one build run on a machine nobody has measured without inventing a number nobody can explain
struct PlanEnv {
    double cap_gib = 0.0;       // the whole-box ceiling; 0 = tpopt::mem_cap_gib() (STRATA_TP_MEM_CAP_GIB, else 56)
    double mlock_gib = -1.0;    // STRATA_TP_MLOCK_MAX_GIB: <0 auto, 0 lock nothing, N lock at most N GiB of tables
    double l3_cap_mib = -1.0;   // FNX_L3_CAP_MIB, per card: <0 auto, N that many MiB on every card
    bool strict = true;         // the guard's voice: refuse when the plan does not fit the room
    double cow_gib = 0.0;       // the L3 copy-on-write overlay's promise, in GiB: RAM it will pin and has not
                                // pinned yet. 0 (the default, and every run that never turned FNX_L3_COW_MIB on)
                                // takes part in no arithmetic below, byte for byte
};

struct Plan {
    bool known = false;        // false when MemTotal / MemAvailable could not be read: no verdict, and no refusal
    double cap_eff = 0.0;      // the cap that won: the cgroup's, or the operator's when there is no cgroup
    double hard = 0.0;         // min(MemTotal, cap_eff): a cap above the RAM in the box cannot be spent
    double self = 0.0;         // what this process holds that the kernel cannot take back
    double others = 0.0;       // the rest of the box, self excluded (the double-deduction fix)
    double room = 0.0;         // hard - others: the number the guard compares the need against
    double anon = 0.0;         // the engine's own anonymous working set, which is what lands in swap when it is out
    double tables = 0.0;       // tok_embd + ple: the tables a locked host stops faulting for
    double mlock = 0.0;        // how much of `tables` the plan can lock inside `room`
    double l3_total = 0.0;     // the cold pool's bound across the cards
    double l3_per_card = 0.0;  // ... and the number that goes into FNX_L3_CAP_MIB
    double cow = 0.0;          // the copy-on-write overlay's share of the room (PlanEnv's cow_gib)
    double need = 0.0;         // mlock + l3_total + anon + cow
    double left = 0.0;         // room - need: negative exactly when refused
    int ncard = 1;
    bool cgroup_bound = false;    // the cap came from cgroup memory.max rather than from the operator
    bool mlock_auto = false, l3_auto = false, l3_grew = false;
    bool partial_tables = false;  // only a prefix of the tables fits: embed keeps costing milliseconds, so say so
    bool refused = false;
};

inline double plan_clamp(double x, double lo, double hi) { return x < lo ? lo : (x > hi ? hi : x); }

// The page-cache reservation the pool may not grow through, in GiB. Not a machine constant: it is the middle of the
// one A/B that measured both sides of it on this box -- the starved arm left 6.0 GiB of cache and refaulted 20.0 M
// file pages, the healthy arm left 12.8 and refaulted 14.0 M (the plan lines and vmstat counters cited above). A
// reservation between them keeps the 5070's 55 GiB-class tier and the model's own reads alive at the same time, and
// it is the number an operator overrides with FNX_L3_CAP_MIB (a named bound never grows, and never shrinks).
constexpr double kPlanCacheKeepGiB = 10.5;

// The plan, in one pass, from three snapshots and nothing else:
//   cap_eff = min(cgroup memory.max when there is one, the operator's ceiling)
//   hard    = min(MemTotal, cap_eff)
//   others  = max(0, MemTotal - MemAvailable - self_nonreclaimable)      clean cache is not anybody's debt
//   room    = hard - others
//   anon    = max(1.5, 0.04 * hard)                                      the measured shape of the engine's own
//                                                                        anonymous set (the probe's [anon] 6.18 GiB
//                                                                        plus [heap] 1.78 GiB sat at 8 GiB of swap, so
//                                                                        the floor is the 1.5 GiB a PLE-less build
//                                                                        needs and the share is 4% of the box)
//   l3      = clamp(0.15 * hard, 2, min(24, 0.30 * hard))                a pool bound is not an allocation:
//                                                                        l3_pool.hpp:549-561 maps a chunk only when a
//                                                                        row is asked for and free_rows_ is empty, so
//                                                                        a generous bound costs nothing until the
//                                                                        pool is really full
//   mlock   = min(tables, room - l3 - anon)                              tables before pool: an unlocked table costs
//                                                                        4.3-5.8 ms a window in embed (the probe's
//                                                                        decprof), a cold row costs milliseconds in
//                                                                        wait_l3 at the very worst
//   cow     = PlanEnv's cow_gib, taken out of the room BEFORE the pool and the tables bid on it: the L3
//             copy-on-write overlay (src/l3_cow.hpp) keeps its revised rows page-locked for the whole run, because
//             cpu_host_gu / cpu_host_dn is what a card DMAs an L1 promotion out of (src/moe.cuh:110-113) and a
//             pageable block would put that promotion behind a copy. It is a promise rather than a debt only until
//             a row lands, so what is subtracted here is the headroom the overlay has not taken -- the part it has
//             taken is already in `self`, counted once by self_nonreclaimable_bytes() through VmLck. FNX_L3_COW_MIB
//             unset leaves cow_gib 0.0, and subtracting 0.0 from a double changes no branch of the arithmetic.
//   need    = mlock + l3 + anon + cow, and refused iff strict and need > room
//   left    = room - need. When the plan leaves room idle the pool may take it, but only down to a PAGE-CACHE
//             RESERVATION (kPlanCacheKeepGiB below), never into it -- and only when the operator did not name the
//             number themselves. The 2027-01-01 grow A/B priced the difference: the arm that planned
//             `l3 14.4 total ... left 6.0` finished with pgscan_direct 10,795,638 / pgmajfault 558,828 /
//             workingset_refault_file 20,003,035, while the arm that planned `l3 12.0 ... left 12.8` finished at
//             8,152,991 / 363,929 / 13,996,355 (logs/tmp/s8z_gen_m1m2_live_ab_v3.txt:99/:89-92 and :253/:242-244).
//             A cold pool byte is worth one page-locked frame; a page-cache byte is what every prefill cut, every
//             warm expert row and the model's own mmap are read out of, and the kernel takes those back first.
inline Plan plan(const MemSnap& mem, const ModelSnap& mdl, const PlanEnv& env) {
    Plan p;
    p.ncard = mdl.ncard > 0 ? mdl.ncard : 1;
    p.tables = (mdl.tok_embd_gib > 0.0 ? mdl.tok_embd_gib : 0.0) + (mdl.ple_gib > 0.0 ? mdl.ple_gib : 0.0);
    if (mem.mem_total_gib <= 0.0 || mem.mem_avail_gib <= 0.0) return p;   // unread /proc: the caller must not refuse
    p.known = true;
    const double op_cap = env.cap_gib > 0.0 ? env.cap_gib : 56.0;
    p.cgroup_bound = mem.cgroup_mem_max_gib > 0.0 && mem.cgroup_mem_max_gib < op_cap;
    p.cap_eff = p.cgroup_bound ? mem.cgroup_mem_max_gib : op_cap;
    p.hard = p.cap_eff < mem.mem_total_gib ? p.cap_eff : mem.mem_total_gib;
    p.self = mem.self_nonreclaimable_gib > 0.0 ? mem.self_nonreclaimable_gib : 0.0;
    const double held = mem.mem_total_gib - mem.mem_avail_gib;
    p.others = held - p.self > 0.0 ? held - p.self : 0.0;
    p.room = p.hard - p.others;
    // the overlay's promise, before anything else bids: see the rule above. Clamped, because a caller that names a
    // negative number is not describing a reservation.
    p.cow = env.cow_gib > 0.0 ? env.cow_gib : 0.0;
    p.anon = 0.04 * p.hard > 1.5 ? 0.04 * p.hard : 1.5;
    // the pool's bound: 30% of the box, never more than 24 GiB, and never under 2 GiB unless the box cannot pay 2
    const double l3_bound = 0.30 * p.hard < 24.0 ? 0.30 * p.hard : 24.0;
    const double l3_floor = l3_bound < 2.0 ? l3_bound : 2.0;
    p.l3_auto = env.l3_cap_mib < 0.0;
    if (p.l3_auto)
        p.l3_total = plan_clamp(0.15 * p.hard, l3_floor, l3_bound);
    else
        p.l3_total = (env.l3_cap_mib / 1024.0) * (double) p.ncard;   // the knob is per card; the account is not
    // what the tables may take is what is left after the pool and the anonymous set, and never more than the tables
    p.mlock_auto = env.mlock_gib < 0.0;
    const double avail = p.room - p.cow > 0.0 ? p.room - p.cow : 0.0;
    const double budget = avail - p.l3_total - p.anon > 0.0 ? avail - p.l3_total - p.anon : 0.0;
    p.mlock = p.mlock_auto ? (p.tables < budget ? p.tables : budget)
                           : (env.mlock_gib < p.tables ? env.mlock_gib : p.tables);
    if (p.mlock < 0.0) p.mlock = 0.0;
    // an idle 8 GiB buys nothing but a deeper pool, and the pool is the one number that grows without costing boot
    // time, because a row is mapped when it is asked for rather than when the bound was set
    const double left_before = avail - (p.mlock + p.l3_total + p.anon);
    if (p.l3_auto) {
        // what the page cache can give up, and no more: the pool stops at the reservation rather than taking half of
        // whatever happened to be idle, which is the rule that let the 2027-01-01 arm plan 14.4 GiB of locked pool on
        // top of a 6.0 GiB cache and then spend the run refaulting the model it was reading.
        const double can = l3_bound - p.l3_total, give = left_before - kPlanCacheKeepGiB;
        if (can > 0.0 && give > 0.0) {
            p.l3_total += give < can ? give : can;
            p.l3_grew = true;
        }
    }
    p.need = p.mlock + p.l3_total + p.anon + p.cow;
    p.left = p.room - p.need;
    p.l3_per_card = p.l3_total / (double) p.ncard;
    p.partial_tables = p.tables > 0.0 && p.mlock + 1e-9 < p.tables;
    p.refused = env.strict && p.need > p.room + 1e-9;
    return p;
}

// The one line the engine prints, so an operator can see which number came from where and a bench can grep it. It
// is built here rather than at the call site because the format is part of the contract (the same reason
// l2_pf.cu:967 and model.cpp:2351 keep their lines in one place).
inline std::string plan_line(const Plan& p) {
    char buf[512];
    if (!p.known) {
        std::snprintf(buf, sizeof(buf), "fnx: plan: /proc/meminfo unread: keeping the operator's numbers as they are");
        return std::string(buf);
    }
    // The overlay's word, only when there is one: a run with FNX_L3_COW_MIB unset prints exactly the line it has
    // always printed, so every log reader that has matched it so far keeps matching it.
    char tail[64];
    tail[0] = '\0';
    if (p.cow > 0.0) std::snprintf(tail, sizeof(tail), " cow %.2f", p.cow);
    std::snprintf(buf, sizeof(buf),
                  "fnx: plan: cap %.1f GiB%s hard %.1f self %.1f others %.1f room %.1f | tables %.2f lock %.2f %s%s"
                  " | l3 %.1f total = %.2f/card %s%s anon %.1f |%s need %.1f left %.1f -> %s",
                  p.cap_eff, p.cgroup_bound ? " (cgroup memory.max)" : "", p.hard, p.self, p.others, p.room,
                  p.tables, p.mlock, p.mlock_auto ? "(auto)" : "(named)", p.partial_tables ? " partial-tables" : "",
                  p.l3_total, p.l3_per_card, p.l3_auto ? "(auto)" : "(named)", p.l3_grew ? " grew-with-room" : "",
                  p.anon, tail, p.need, p.left, p.refused ? "REFUSED" : "ok");
    return std::string(buf);
}

// ------------------------------------------------------------------ the two-stage lock budget
//
// memlock.hpp:153-170 hands the budget out in parts order and stops where the budget stops, so an operator under a
// budget locks the whole of whichever table the list puts first and none of the other. With PLE first - the order
// model.cpp:2033-2035 has always used, and the order its own comment justifies with a measured 2,996 tokens/s
// against 160 - an 8 GiB cap buys 8 GiB of PLE and zero of tok_embd, and the token row then faults once per token
// for the rest of the run. Reversing the order trades that away; a floor does not have to. Every part keeps a floor
// nobody may take, and only what is left follows the prefix rule that has always run, so both orders keep working
// and the small table is never the one that starves. M2 wires this to plan_lock(); M1 only proves the arithmetic.
struct LockSlice {
    const char* name = "";             // for the log line only
    unsigned long long bytes = 0;      // the part's own length
    unsigned long long floor_bytes = 0;  // what it keeps whatever the budget is (0 = exactly today's behaviour)
};

constexpr unsigned long long kPlanLockPage = 4096;
// tok_embd's floor is capped at 1 GiB: the table is 322.1 MiB quantised IQ4_XS on this build, but the same weights
// carried as Q8_0 (or on a wider vocabulary) are bigger, and a floor that fit one quantisation would not be a floor
constexpr unsigned long long kTokFloorMaxBytes = 1024ULL * 1024ULL * 1024ULL;

inline unsigned long long tok_floor_bytes(unsigned long long tok_bytes) {
    return tok_bytes < kTokFloorMaxBytes ? tok_bytes : kTokFloorMaxBytes;
}

inline unsigned long long plan_lock_page(unsigned long long x) { return x / kPlanLockPage * kPlanLockPage; }

// the floors first (each one capped by its own part and by what is left), then the rest in the order the parts are
// listed. Returns the total handed out; every entry of target is page-sized, so it goes straight to ::mlock.
inline unsigned long long plan_lock_two_stage(unsigned long long budget_bytes, const std::vector<LockSlice>& parts,
                                              std::vector<unsigned long long>& target) {
    target.assign(parts.size(), 0);
    unsigned long long left = budget_bytes, total = 0;
    for (size_t i = 0; i < parts.size(); ++i) {
        unsigned long long want = parts[i].floor_bytes > parts[i].bytes ? parts[i].bytes : parts[i].floor_bytes;
        want = plan_lock_page(want);
        if (want > left) want = plan_lock_page(left);
        target[i] = want;
        left -= want;
        total += want;
    }
    for (size_t i = 0; i < parts.size() && left >= kPlanLockPage; ++i) {
        const unsigned long long room = parts[i].bytes - target[i];
        const unsigned long long take = plan_lock_page(room < left ? room : left);
        target[i] += take;
        left -= take;
        total += take;
    }
    return total;
}

// ------------------------------------------------------------------ reading the box (M2: the planner gets wired up)
//
// The parsers take text and the readers take a path: that is the whole separation, and it is what lets the four
// machines of the design review's table be tested without owning one (the M1 review asked for exactly this, while
// memlock.hpp:144 and the standing tpopt::meminfo() had the /proc read welded into the arithmetic).
//
// memory.max is read from THIS process's own cgroup, because that is the cgroup the launcher's
// systemd-run -p MemoryMax= really creates (out/run_strata_tp.sh:1085-1086): a cap the engine cannot see is a cap it
// pays twice - once through the operator's STRATA_TP_MEM_CAP_GIB, once through the scope that kills it.

inline std::string read_small_text(const char* path, std::size_t cap = 1u << 16) {
    std::ifstream f(path, std::ios::binary);
    if (!f.is_open()) return std::string();
    std::string out;
    char buf[4096];
    for (;;) {
        f.read(buf, sizeof buf);
        const std::streamsize got = f.gcount();
        if (got <= 0) break;
        out.append(buf, (size_t) got);
        if (out.size() >= cap) break;
    }
    return out;
}

// "MemTotal:  66052984832 kB ... MemAvailable:  21193273344 kB" in GiB. False when the text names no MemTotal, which
// is the same answer an unread file gives: no verdict, and no refusal over a number nobody read.
inline bool parse_meminfo_gib(const std::string& text, double& total_gib, double& avail_gib) {
    total_gib = avail_gib = 0.0;
    std::istringstream f(text);
    std::string line;
    while (std::getline(f, line)) {
        std::istringstream row(line);
        std::string key;
        long long val = 0;
        if (!(row >> key >> val)) continue;   // the unit ("kB") is the third token, and nobody reads it
        if (key == "MemTotal:") total_gib = (double) val / 1024.0 / 1024.0;
        else if (key == "MemAvailable:") avail_gib = (double) val / 1024.0 / 1024.0;
    }
    return total_gib > 0.0;
}

// One "Key:   12345 kB" line of /proc/self/status, in KiB; 0 when the text has no such line. VmLck / RssAnon /
// RssShmem are the three this planner wants: together they are the pages of ours the kernel cannot take back.
inline unsigned long long parse_status_kib(const std::string& text, const char* key) {
    std::istringstream f(text);
    std::string line;
    const std::string want = std::string(key) + ":";
    while (std::getline(f, line)) {
        if (line.compare(0, want.size(), want) != 0) continue;
        const char* p = line.c_str() + want.size();
        while (*p == ' ' || *p == '\t') ++p;
        char* end = nullptr;
        const unsigned long long v = std::strtoull(p, &end, 10);
        return end == p ? 0ull : v;   // "VmLck:  0" is a number; a word is not
    }
    return 0;
}

// A cgroup limit file: a byte count, or "max" / "infinity" for no limit. Non-positive means "no cap this planner
// should honour" - and so does text that does not parse, because a sentinel is not a reason to refuse a boot.
inline double parse_limit_bytes_gib(const std::string& text) {
    std::istringstream f(text);
    std::string word;
    if (!(f >> word)) return -1.0;
    if (word == "max" || word == "infinity" || word == "-1") return -1.0;
    char* end = nullptr;
    const unsigned long long bytes = std::strtoull(word.c_str(), &end, 10);
    if (end == word.c_str() || bytes == 0 || bytes == ~0ull) return -1.0;
    return (double) bytes / kPlanGib;   // a v1 "unlimited" is 2^63-ish and lands above every operator's cap anyway
}

// This process's cgroup: "0::<path>" on v2, and on v1 one line per controller whose memory line is the one that
// matters. Empty when nothing names one (a bare box, or a container whose /proc hides it).
inline std::string self_cgroup_mem_path() {
    std::istringstream f(read_small_text("/proc/self/cgroup", 1u << 14));
    std::string line, v2, v1;
    while (std::getline(f, line)) {
        if (line.size() >= 3 && line.compare(0, 3, "0::") == 0) { v2 = line.substr(3); break; }
        const std::size_t at = line.find(":memory:");
        if (at != std::string::npos && v1.empty()) v1 = line.substr(at + 8);
    }
    return !v2.empty() ? v2 : v1;
}

inline double read_cgroup_limit(const std::string& dir, const char* file) {
    if (dir.empty() || dir[0] != '/') return 0.0;
    std::string path = dir;
    if (path[path.size() - 1] != '/') path += '/';
    path += file;
    const std::string text = read_small_text(path.c_str(), 256);
    if (text.empty()) return 0.0;
    const double gib = parse_limit_bytes_gib(text);
    return gib > 0.0 ? gib : 0.0;
}

inline double cgroup_mem_max_gib() {
    const std::string rel = self_cgroup_mem_path();
    if (rel.empty()) return 0.0;
    const std::string base = rel[0] == '/' ? rel : "/" + rel;
    double gib = read_cgroup_limit("/sys/fs/cgroup" + base, "memory.max");                    // v2
    if (gib <= 0.0) gib = read_cgroup_limit("/sys/fs/cgroup/memory" + base, "memory.limit_in_bytes");   // v1
    return gib;
}

// The snapshot plan() wants, read from the box this process is standing on right now.
inline MemSnap read_mem_snap() {
    MemSnap s;
    double total = 0.0, avail = 0.0;
    if (parse_meminfo_gib(read_small_text("/proc/meminfo"), total, avail)) {
        s.mem_total_gib = total;
        s.mem_avail_gib = avail;
    }
    const std::string st = read_small_text("/proc/self/status", 1u << 20);
    if (!st.empty()) {
        const unsigned long long bytes = self_nonreclaimable_bytes(parse_status_kib(st, "VmLck"),
                                                                  parse_status_kib(st, "RssAnon"),
                                                                  parse_status_kib(st, "RssShmem"));
        s.self_nonreclaimable_gib = (double) bytes / kPlanGib;
    }
    s.cgroup_mem_max_gib = cgroup_mem_max_gib();
    return s;
}

// The operator's hand, read the way every other FNX_* knob is: a word that means auto, a number, or nothing at all.
// FNX_L3_CAP_MIB and STRATA_TP_MLOCK_MAX_GIB / FNX_MLOCK_MAX_GIB all take "auto"; a negative number keeps the meaning
// it has always had for the pools (no bound), because that is what zero_boot_seat_test asserts and a classic boot
// must not move. Text that is neither answers the standing default, never a surprise.
inline bool plan_word_is_auto(const char* v) {
    if (v == nullptr) return false;
    while (*v == ' ' || *v == '\t') ++v;
    if (*v != 'a' && *v != 'A') return false;
    const char* w = "auto";
    for (std::size_t i = 0; w[i] != '\0'; ++i) {
        const char c = v[i], u = w[i];
        const char lo = c >= 'A' && c <= 'Z' ? (char) (c + 32) : c;
        if (lo != u) return false;
    }
    // the word and nothing after it: "autostart" is a value someone typed wrong, and a wrong value keeps the standing
    // default the way every other FNX_* knob does -- answering "auto" for it would move a bound nobody asked to move
    return v[4] == '\0' || v[4] == ' ' || v[4] == '\t';
}

inline double plan_env_num(const char* first, const char* second, double dflt) {
    const char* v = std::getenv(first);
    if ((v == nullptr || *v == '\0') && second != nullptr) v = std::getenv(second);
    if (v == nullptr || *v == '\0') return dflt;
    if (plan_word_is_auto(v)) return -1.0;
    char* end = nullptr;
    const double x = std::strtod(v, &end);
    return end == v ? dflt : x;
}

// The L3 copy-on-write overlay's promise, in GiB. src/l3_cow.hpp owns the number -- it is the part of that table's
// pinned ceiling that a revised row has not taken yet -- and this header only ever subtracts it from the room, so the
// planner never has to know what a revised expert row is. FNX_L3_COW_MIB unset means nobody calls this and the number
// stays 0.0, which is what keeps every plan line this tree has printed printable unchanged.
inline std::mutex& cow_reserve_mutex() {
    static std::mutex mu;
    return mu;
}
inline double& cow_reserve_slot() {
    static double v = 0.0;
    return v;
}
inline void note_cow_reserve(double gib) {
    std::lock_guard<std::mutex> lk(cow_reserve_mutex());
    cow_reserve_slot() = gib > 0.0 ? gib : 0.0;
}
inline double cow_reserve_gib() {
    std::lock_guard<std::mutex> lk(cow_reserve_mutex());
    return cow_reserve_slot();
}

inline PlanEnv boot_plan_env() {
    PlanEnv e;
    const double cap = plan_env_num("STRATA_TP_MEM_CAP_GIB", "FNX_RAM_LIMIT_GB", 56.0);
    e.cap_gib = cap > 0.0 ? cap : 56.0;
    e.mlock_gib = plan_env_num("STRATA_TP_MLOCK_MAX_GIB", "FNX_MLOCK_MAX_GIB", -1.0);
    e.l3_cap_mib = plan_env_num("FNX_L3_CAP_MIB", nullptr, -1.0);
    e.strict = tpopt::env_num("FNX_MEM_STRICT", 1.0) != 0.0;
    e.cow_gib = cow_reserve_gib();
    return e;
}

// The boot's one plan, made once and remembered.
//
// One moment, because two moments far apart in a load have to answer the same question with the same number: the host
// RAM ceiling that runs before anything is mapped, and the cold pools that are sized after it - zero_boot.hpp:195-212
// has made that a rule since the day the pools were born. And because this planner's `self` is invariant to our own
// locking by construction: an mlock moves a page out of MemAvailable and into VmLck, so `held` and `self` both rise
// and `others` does not move. Asking early is therefore free, and it is what makes the lock and the ceiling agree.
// the pair, in one place: a function-local static is not visible to the next function, so a note that writes one and
// a reader that reads another say nothing to each other (nvcc's #550-D caught exactly that here).
inline ModelSnap& model_snap_state() {
    static ModelSnap snap;
    return snap;
}
inline std::mutex& model_snap_mutex() {
    static std::mutex mu;
    return mu;
}

inline void note_model_tables(double tok_gib, double ple_gib, int ncard) {
    std::lock_guard<std::mutex> lk(model_snap_mutex());
    ModelSnap& snap = model_snap_state();
    snap.tok_embd_gib = tok_gib > 0.0 ? tok_gib : 0.0;
    snap.ple_gib = ple_gib > 0.0 ? ple_gib : 0.0;
    snap.ncard = ncard > 0 ? ncard : 1;
}

inline ModelSnap model_tables() {
    std::lock_guard<std::mutex> lk(model_snap_mutex());
    return model_snap_state();
}

// The plan as the box looks like it, memoised on the first call; `refresh` asks for a fresh look.
inline const Plan& boot_plan(bool refresh = false) {
    static std::mutex mu;
    static Plan p;
    static bool made = false;
    std::lock_guard<std::mutex> lk(mu);
    if (!made || refresh) {
        p = plan(read_mem_snap(), model_tables(), boot_plan_env());
        made = true;
    }
    return p;
}

// The pools' bound in MiB per card as the plan decided it. 0 means the plan could not read the box, and a caller with
// ------------------------------------------------------------------ the CPU share a box can give the workers
//
// FNX_CPU_THREADS and the cgroup's CPUQuota are both derived from one number: how many of this machine's logical
// CPUs the engine's barrier workers may live on. Two reserves are known from measurements rather than guessed:
//   * 2 CPUs for the OS, and one per card for the per-card manager thread (engine.cu:493; the reason rev.14 added
//     +CARDS, with run/... CPU-throttling numbers behind it);
//   * a further quarter-of-eighth (max(2, n/8)) for everything that is NOT a barrier worker: the file I/O the
//     zero-boot cuts run through (l2_pf.cu's fan_out, prefill.cu's zb_warm_experts), the kernel's page-cache reclaim
//     (pgscan_direct, 10.8 M in the starved arm above) and the server thread answering requests while the pass runs.
//     A box with 32 threads gives up 4 of them, a 64-thread box 8, a 16-thread box 2; on THIS machine that lands on
//     24 CPUs = 75 %, which is the arm that measured ring_ffn 1.08 ms and a warm wait_l3 of 3.02 ms against 7.34-
//     21.85 ms at the 87 % the old formula answered (logs/tmp/s8z_gen_m1m2_live_ab_v3.txt's decprof lines).
// Never under the 50 % that has run since rev.14, never over 95 %.
struct CpuShare {
    long long logical = 0;      // the CPUs this box actually allows (affinity / cgroup quota, whichever is smaller)
    long long reserve = 0;      // OS 2 + one manager per card + the I/O / reclaim headroom
    long long allowed = 0;      // logical - reserve
    int pct = 50;               // the number CPU_PCT=auto answers
    int workers = 1;            // FNX_CPU_THREADS the launcher derives from the quota (allowed - OS - managers)
};

inline CpuShare plan_cpu_share(long long logical_cpus, int ncard) {
    CpuShare c;
    c.logical = logical_cpus > 0 ? logical_cpus : 1;
    const int cards = ncard > 0 ? ncard : 1;
    long long headroom = c.logical / 8;
    if (headroom < 2) headroom = 2;
    c.reserve = 2 + cards + headroom;
    c.allowed = c.logical - c.reserve > 0 ? c.logical - c.reserve : 1;
    double pct = 100.0 * (double) c.allowed / (double) c.logical;
    if (pct < 50.0) pct = 50.0;
    if (pct > 95.0) pct = 95.0;
    c.pct = (int) pct;
    c.workers = c.allowed - 2 - cards > 0 ? (int) (c.allowed - 2 - cards) : 1;
    return c;
}

inline int plan_cpu_pct(long long logical_cpus, int ncard) { return plan_cpu_share(logical_cpus, ncard).pct; }

inline std::string plan_cpu_line(long long logical_cpus, int ncard) {
    const CpuShare c = plan_cpu_share(logical_cpus, ncard);
    // 512, not 256: every width of %lld is an open question to the compiler, and a line the boot prints must not be
    // the one thing that truncates (gcc's -Wformat-truncation counts the worst case at 287 bytes).
    char buf[512];
    std::snprintf(buf, sizeof(buf),
                  "fnx: cpu: %d%% of %lld logical CPUs = %lld for the workers (reserve %lld = OS 2 + one manager per"
                  " card (%d) + %lld for file I/O and page-cache reclaim; worker threads %d)  [CPU_PCT / STRATA_TP_CPU_PCT]",
                  c.pct, c.logical, c.allowed, c.reserve, (ncard > 0 ? ncard : 1),
                  (long long) (c.logical / 8 > 2 ? c.logical / 8 : 2),
                  c.workers);
    return std::string(buf);
}

// no number of its own then keeps the default it has always had.
//
// Plan::l3_per_card is GiB -- plan_line() prints it as "%.2f/card" in the same unit as the cap, the lock and the
// anonymous set (engine/src/tpopt/tp_opt.hpp:573) -- while FNX_L3_CAP_MIB and fnx::seat::cold_budget_mib() speak
// whole MiB per card (src/zero_boot.hpp:225-252). The two units meet here and nowhere else, and returning the GiB
// figure under the MiB name is the whole of Bug A: the 2027-01-01 8010 grow boot planned "l3 14.0 total = 7.02/card
// (auto)" (logs ... grow_state_8010/strata-tp.log:33199), sized 96 pools "of 0 MiB each" from it (:33242-:33243),
// and ended the run with "96 pools hold 0 of 13 MiB page-locked ... 0 built, ... 3453200 refused since boot"
// (:34237) -- every cold row refused for lack of room, and both cards answering "344064 expert rows ... zero because
// neither RAM nor the file could give them" (:34228-:34229). A unit test could not catch that by comparing itself
// with itself, so the magnitude is asserted in absolute MiB now (engine/src/split/tools/lifecycle_sim_test.cpp).
// The conversion on its own, so a plan a test handed in can be asked the same question a boot asks its memo -- the
// desk tests below are not allowed to write the GiB-to-MiB step out again and hope they got it right.
inline long long plan_l3_cap_mib(const Plan& p) {
    if (!p.known || p.l3_per_card <= 0.0) return 0;
    const double mib = p.l3_per_card * 1024.0;   // GiB -> MiB: the plan answers GiB, the knob is MiB
    if (!(mib >= 1.0)) return 0;                 // less than one MiB is no bound at all, not a bound of 0 rows
    if (mib > (double) LLONG_MAX) return LLONG_MAX;
    return (long long) mib;                      // the knob is whole MiB, and a bound is a bound: floor, never round up
}

inline long long boot_l3_cap_mib() { return plan_l3_cap_mib(boot_plan()); }

// The lock ceiling the plan can pay for, in GiB. This is the answer for a run with no launcher and therefore no
// RLIMIT_MEMLOCK to inherit: the same arithmetic, said as a cap instead of as a plan.
inline double boot_mlock_cap_gib() {
    const Plan& p = boot_plan();
    if (!p.known) return -1.0;
    return p.mlock;
}

}  // namespace mem
}  // namespace fnx
