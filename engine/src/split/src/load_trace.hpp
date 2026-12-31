// The start-up ruler: FNX_LOAD_TRACE=1 prints, one line per phase, where the load spent its seconds.
//
// Off is the default, and off means off: any value but exactly "1" (including an unset variable) makes every call
// below return at its first line. Nothing is printed, nothing is stored, no clock is read - only a branch is left.
// That matters because these calls sit inside the load's largest loops: the per-layer expert placement of model.cpp
// runs once per layer per card, so a ruler that clocked while off would change the very number it is there to measure.
//
//   fnx: loadtrace: <phase> <ms> ms (cumulative <ms> ms)
//   fnx: loadtrace: <phase> <ms> ms for <GiB> GiB = <MB/s> MB/s (cumulative <ms> ms)   (load_rate)
//
// One shared origin, taken at the first call in the process (the top of main). The two tensor-parallel cards place
// their weights on their own threads, so each line carries the phase's own span and the moment it ended: two threads
// stay readable side by side, and every line reconciles against the same ruler.
//
// A phase is a span worth a line of its own. The calls too small for that - one cudaHostAlloc, one stream sync, one
// temp block freed - add up per name in load_add() and come out once, from a point reached at the end of a stage,
// as load_dump(). The counters are what make the total reconcilable: the phase lines and the counter lines together
// account for the whole load down to the millisecond, which is the point of the exercise.
#ifndef SPLIT_LOAD_TRACE_HPP
#define SPLIT_LOAD_TRACE_HPP

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>

namespace fnx {

// how many counter names one run may register; past that a name is dropped rather than grown into a heap. 24 of
// these were live when Step 8z B-1b added "prefill: cold rows taken from the file's own pool rows", which would have
// left exactly no room for the next one -- silently, which is the worst kind of drop an operator can chase. B-1c's
// "l2pf: slot rows taken from the pool instead of the file" is the name after that.
inline constexpr int LOAD_TRACE_SLOTS = 27;

namespace load_trace_detail {

struct Slot {
    const char* what = nullptr;
    double ms = 0.0;
    long long calls = 0;
    long long bytes = 0;
};

inline std::mutex& mu() {
    static std::mutex m;
    return m;
}

inline Slot* table() {
    static Slot t[LOAD_TRACE_SLOTS];
    return t;
}

}  // namespace load_trace_detail

// read once, from the environment only: the operator sets it, the code never does
inline bool load_trace_on() {
    static const bool on = [] {
        const char* e = std::getenv("FNX_LOAD_TRACE");
        return e && std::strcmp(e, "1") == 0;
    }();
    return on;
}

// milliseconds since the first call in this process. steady_clock, so a wall-clock jump cannot move the ruler.
inline double load_ms() {
    static const auto t0 = std::chrono::steady_clock::now();
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

// a phase a caller opened by keeping its load_ms() value. Prints nothing while off.
inline void load_phase(const char* what, double since_ms) {
    if (!load_trace_on()) return;
    const double now = load_ms();
    std::lock_guard<std::mutex> lk(load_trace_detail::mu());
    std::fprintf(stderr, "fnx: loadtrace: %s %.1f ms (cumulative %.1f ms)\n", what, now - since_ms, now);
    std::fflush(stderr);
}

// a phase whose span is worth a rate: the load_phase line, plus the bytes it moved and what they came out to. The
// selftest's host fold prints through this, because the number that matters there is not the span alone but the span
// against the pinned host -> card copy a few lines above it. Off: a branch, nothing printed, nothing stored.
inline void load_rate(const char* what, double since_ms, unsigned long long bytes) {
    if (!load_trace_on()) return;
    const double now = load_ms();
    const double spent = now - since_ms;
    const double mibs = spent > 0.0 ? (double) bytes / (spent / 1000.0) / 1e6 : 0.0;
    std::lock_guard<std::mutex> lk(load_trace_detail::mu());
    std::fprintf(stderr, "fnx: loadtrace: %s %.1f ms for %.2f GiB = %.1f MB/s (cumulative %.1f ms)\n", what, spent,
                 (double) bytes / (1024.0 * 1024.0 * 1024.0), mibs, now);
    std::fflush(stderr);
}

// one small call's cost, added to a named counter. Off: a branch and a return.
inline void load_add(const char* what, double spent_ms, long long bytes) {
    if (!load_trace_on()) return;
    using load_trace_detail::Slot;
    using load_trace_detail::table;
    std::lock_guard<std::mutex> lk(load_trace_detail::mu());
    Slot* hit = nullptr;
    for (int i = 0; i < LOAD_TRACE_SLOTS; ++i) {
        Slot& s = table()[i];
        if (!s.what) break;
        if (s.what == what) {  // every call site passes a string literal, so the pointer is the name
            hit = &s;
            break;
        }
    }
    if (!hit) {
        for (int i = 0; i < LOAD_TRACE_SLOTS; ++i)
            if (!table()[i].what) {
                hit = &table()[i];
                hit->what = what;
                break;
            }
        if (!hit) return;  // too many names: drop this one rather than allocate
    }
    hit->ms += spent_ms;
    hit->calls += 1;
    hit->bytes += bytes;
}

// one line per counter, from a point reached once. The counters clear, so a later dump shows only what came after.
inline void load_dump(const char* header) {
    if (!load_trace_on()) return;
    using load_trace_detail::Slot;
    using load_trace_detail::table;
    std::lock_guard<std::mutex> lk(load_trace_detail::mu());
    Slot* t = table();
    std::fprintf(stderr, "fnx: loadtrace: %s\n", header);
    for (int i = 0; i < LOAD_TRACE_SLOTS; ++i) {
        Slot& s = t[i];
        if (!s.what) break;
        std::fprintf(stderr, "fnx: loadtrace:   - %s %.1f ms in %lld call(s), %.2f GiB\n", s.what, s.ms, s.calls,
                     (double) s.bytes / (1024.0 * 1024.0 * 1024.0));
        s.what = nullptr;
        s.ms = 0.0;
        s.calls = 0;
        s.bytes = 0;
    }
    std::fflush(stderr);
}

}  // namespace fnx

#endif  // SPLIT_LOAD_TRACE_HPP
