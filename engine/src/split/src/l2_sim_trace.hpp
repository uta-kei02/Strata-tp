// FNX_L2_SIM_TRACE=<path>: the raw routing feed the offline expert-placement simulator reads (out/_work/l2_sim).
//
// What it records, for one card only: per decode window and layer, which experts the tier answered from its arena
// (the L2 hit list, l2_w / l2_n) and which it handed to the host worker (the L3 miss list, miss_w / miss_n), plus a
// start-up header with the resident maps and one expert's byte cost per layer. Nothing else - no timing claim is
// made from it, because a ruler that clocks the round it watches moves the round.
//
// Why this costs nothing when it is off, and nothing on the device when it is on:
//   - Off (unset, or set to the empty string - the default) every call below returns at the top of one branch on a
//     bool captured once at start-up, exactly like dec_stats.hpp. No file is opened and no RAM is reserved: the two
//     rings are allocated inside init(), which off never reaches.
//   - Both lists are already read on the host for their own reasons - l2_dec.cu walks l2_w / l2_n to build its jobs
//     and engine.cu walks miss_w / miss_n to build the CPU pool - so this header only copies what is in hand. No
//     .cuh kernel, no mapped-box field, no counter, no stream and no CUDA Graph node is added or reordered.
//   - Card 0 only. moe.cuh sorts one window's picks the same way on both cards, so the pair of lists is a property
//     of the model and the epoch, not of the card; a second card's copy would double the bytes for no new fact.
//
// One writer thread per side, which is why no lock sits on the decode path: card 0's tier worker appends the arena
// side, card 0's host manager appends the miss side (the two threads that already own those reads). A flush takes
// the mutex, but only when its ring has FLUSH_AT worth of bytes waiting or when it is about to overrun: the writers
// hand their records to the file as they go, so a run stopped by a signal - a bench that kills its launcher, which
// skips ~Engine - keeps everything but the last FLUSH_AT of one ring. flush_pending() does the same handover at the
// edges of a response, where the loop is idle anyway. The last flush runs from ~Engine, after both writers have been
// asked to stop; a record in flight at that moment may land torn, so the simulator tolerates a truncated tail (see
// read_trace()).
//
// File layout, native little-endian (the LP64 hosts this builds on), no padding:
//   header : char magic[8] = "L2SIMTR1" | u32 version | i32 nl | i32 nexp | i32 maxt | i32 topk | u64 t0_ns
//          | u64 expert_bytes[nl]        : one expert of that layer, every card's slice together (0: unknown)
//          | u8  l2_resident[nl*nexp]    : 1 = the expert sits in the tier's arena at start-up
//          | i8  l1_slot[nl*nexp]        : the card's VRAM slot number, -1 when it has none or is unknown
//   record : u64 t_ns | i32 layer | i32 T | u16 kind | u16 cnt | cnt x (u16 expert, u8 rows)
// kind 0 is the arena (tier) side, kind 1 the host (L3 miss) side. A side with no picks emits nothing at all, so an
// absent record means zero, and a round can carry zero, one or two records per layer.
#ifndef SPLIT_L2_SIM_TRACE_HPP
#define SPLIT_L2_SIM_TRACE_HPP

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <thread>
#include <vector>

namespace fnx {
namespace l2sim {

// which side a record describes; the simulator turns kind 1 into its L3 misses and kind 0 into its L2 hits
enum : unsigned short { KIND_TIER = 0, KIND_HOST = 1 };

// The start-up facts, handed over as plain pointers so this header needs neither Model nor CUDA. Every field is
// optional: a null array is written as "unknown" and the simulator falls back to what the records say.
struct Header {
    int nl = 0, nexp = 0, maxt = 0, topk = 0;
    const size_t* expert_bytes = nullptr;   // [nl]
    const long long* l2_at = nullptr;       // [nl * nexp]: at >= 0 == resident in the arena
    size_t l2_at_n = 0;
    const int* l1_slot = nullptr;           // [nl * nexp]: the VRAM slot, -1 when the expert is not in a card
    size_t l1_n = 0;
};

namespace detail {

// One list of a window holds at most MAXT * TOPK pairs, which for every shape this builds is 160. REC_CAP is the
// room a record reserves for that; the clamp below keeps a wild count in mapped host memory from running off the
// stack buffer, and the simulator treats a record that hit the cap as truncated.
constexpr int REC_CAP = 256;
constexpr size_t REC_MAX = 20 + (size_t) REC_CAP * 3;

// 32 MiB per side. A record is 20 bytes plus 3 per pick, so a window costs well under 1 KiB over 48 layers: a
// 3,000-token decode is roughly 1,900 rounds, which is a few hundred KiB. The ring is a soak-run safety valve.
constexpr size_t RING = (size_t) 32 << 20;

// ... and FLUSH_AT is the fine-grained half of that valve: once a ring is holding this much, its writer hands the
// bytes to the file instead of waiting for the ring to fill or for a destructor a kill never reaches. A round writes
// 48 layers x two lists of ~60 bytes, so this is one fwrite of at most 256 KiB plus an fflush roughly every hundred
// rounds - on the worker that appended, never on the decode loop's own thread, and small enough that the bytes are
// still in the page cache when they land.
constexpr size_t FLUSH_AT = (size_t) 256 << 10;

struct Ring {
    std::vector<unsigned char> buf;
    std::atomic<size_t> head{0};   // bytes ever appended; only the ring's own writer advances it
    size_t flushed = 0;            // bytes the file holds; only moved under the mutex
    unsigned long long recs = 0;   // records appended, for the closing line
};

struct State {
    bool live = false;               // a file is open and accepting records
    bool bad = false;                // a write below did not take all its bytes
    int nl = 0, nexp = 0;            // the bounds note() checks, set once by init()
    std::FILE* f = nullptr;
    std::atomic<bool> stop{false};   // set by the last flush; the writers answer it at their next record
    std::mutex mu;
    Ring side[2];
    int cap = REC_CAP;               // maxt * topk, clamped into REC_CAP
};

inline State& st() { static State s; return s; }

inline long long now_ns() {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

// the env is read once; anything but an unset or empty value turns the ruler on, and the value is the file to write
inline const char* trace_path() {
    static const char* path = [] {
        const char* e = std::getenv("FNX_L2_SIM_TRACE");
        return (e && *e) ? e : nullptr;
    }();
    return path;
}

// one record's bytes, then the file. Called with the mutex held.
inline void put(const void* p, size_t n) {
    State& s = st();
    if (s.f && std::fwrite(p, 1, n, s.f) != n) s.bad = true;
}

// Hand [from, snapshot) of the ring to the file. The ring is a wrapping buffer, so a stretch can straddle the end.
inline void flush_locked(Ring& r, size_t snapshot) {
    State& s = st();
    if (!s.f || snapshot <= r.flushed) return;
    size_t from = r.flushed;
    if (snapshot - from > RING) from = snapshot - RING;   // a soak that overran the ring lost its oldest bytes
    const size_t len = snapshot - from, off = from % RING;
    if (len > RING - off) {
        put(r.buf.data() + off, RING - off);
        put(r.buf.data(), len - (RING - off));
    } else {
        put(r.buf.data() + off, len);
    }
    std::fflush(s.f);
    r.flushed = snapshot;
}

// Append one record. Single writer per ring, so the index needs no lock - only the rare flush-when-full does.
inline void append(int side, const unsigned char* rec, size_t n) {
    State& s = st();
    Ring& r = s.side[side];
    if (r.buf.empty()) return;
    size_t h = r.head.load(std::memory_order_relaxed);
    if (h + n > r.flushed + RING) {
        std::lock_guard<std::mutex> l(s.mu);
        flush_locked(r, h);
        h = r.flushed;
    }
    const size_t off = h % RING, first = RING - off >= n ? n : RING - off;
    std::memcpy(r.buf.data() + off, rec, first);
    if (n > first) std::memcpy(r.buf.data(), rec + first, n - first);
    ++r.recs;
    r.head.store(h + n, std::memory_order_relaxed);
    // The valve. try_to_lock on purpose: the other side's writer may be handing its own bytes over, and waiting for
    // it would put that fwrite on this worker's path. Skipping is never a loss - the bytes stay in the ring, and the
    // next record, the edge flush, or the full-ring flush above takes them.
    if (r.head.load(std::memory_order_relaxed) - r.flushed >= FLUSH_AT) {
        std::unique_lock<std::mutex> l(s.mu, std::try_to_lock);
        if (l.owns_lock()) flush_locked(r, r.head.load(std::memory_order_relaxed));
    }
}

// layer / T / counts are written straight out of mapped host memory, so all of them are checked, not trusted
inline void note(int side, int layer, int T, const int* w, const int* n, int cnt) {
    State& s = st();
    if (!s.live || s.stop.load(std::memory_order_relaxed)) return;
    if (!w || !n || cnt <= 0 || layer < 0 || layer >= s.nl) return;
    if (cnt > s.cap) cnt = s.cap;
    unsigned char rec[REC_MAX];
    const unsigned long long t = (unsigned long long) now_ns();
    const int lay = layer, tw = T;
    const unsigned short kind = (unsigned short) side, c = (unsigned short) cnt;
    size_t o = 0;
    std::memcpy(rec + o, &t, sizeof(t)); o += sizeof(t);
    std::memcpy(rec + o, &lay, sizeof(lay)); o += sizeof(lay);
    std::memcpy(rec + o, &tw, sizeof(tw)); o += sizeof(tw);
    std::memcpy(rec + o, &kind, sizeof(kind)); o += sizeof(kind);
    std::memcpy(rec + o, &c, sizeof(c)); o += sizeof(c);
    for (int m = 0; m < cnt; ++m) {
        const int e = w[m], rows = n[m];
        if (e < 0 || e >= s.nexp || rows <= 0 || rows > 255) break;   // the same bound the walk itself answers on
        const unsigned short ee = (unsigned short) e;
        const unsigned char rr = (unsigned char) rows;
        std::memcpy(rec + o, &ee, sizeof(ee)); o += sizeof(ee);
        rec[o++] = rr;
    }
    if (o == 20) return;   // every entry was out of range: nothing to say
    append(side, rec, o);
}

}  // namespace detail

// Is the ruler on? Off (unset or empty) this is one cached bool, and that bool is the only thing the decode path
// pays for: every call site below is guarded by it, captured once at start-up like dec_stats_on() does.
inline bool on() { return detail::trace_path() != nullptr; }

// Open the file and write the header. Called once, on card 0, before either worker that appends is started.
inline void init(const Header& h) {
    using namespace detail;
    const char* path = trace_path();
    if (!path) return;
    State& s = st();
    if (s.f) return;   // already recording for this engine
    s.nl = h.nl > 0 ? h.nl : 0;
    s.nexp = h.nexp > 0 ? h.nexp : 0;
    long long cap = (long long) h.maxt * (long long) h.topk;
    if (cap <= 0) cap = REC_CAP;
    s.cap = cap > REC_CAP ? REC_CAP : (int) cap;
    s.side[0].buf.resize(RING);
    s.side[1].buf.resize(RING);
    s.side[0].head = s.side[1].head = 0;
    s.side[0].flushed = s.side[1].flushed = 0;
    s.side[0].recs = s.side[1].recs = 0;
    s.bad = false;
    s.stop.store(false, std::memory_order_relaxed);
    s.f = std::fopen(path, "wb");
    if (!s.f) {
        std::fprintf(stderr, "fnx: l2sim: cannot open %s for the routing trace, staying off%c", path, 10);
        return;
    }
    const char magic[8] = {'L', '2', 'S', 'I', 'M', 'T', 'R', '1'};
    const unsigned int ver = 1;
    const int nl = h.nl, nexp = h.nexp, maxt = h.maxt, topk = h.topk;
    const unsigned long long t0 = (unsigned long long) now_ns();
    put(magic, sizeof(magic));
    put(&ver, sizeof(ver));
    put(&nl, sizeof(nl));
    put(&nexp, sizeof(nexp));
    put(&maxt, sizeof(maxt));
    put(&topk, sizeof(topk));
    put(&t0, sizeof(t0));
    // one expert's cost per layer: the pool a swap has to trade inside (DROP_HOST's 1-for-1 exchange is same-size)
    std::vector<unsigned char> row((size_t) (nexp > 0 ? nexp : 1), 0);
    for (int l = 0; l < nl; ++l) {
        unsigned long long eb = 0;
        if (h.expert_bytes && (size_t) l < h.nl) eb = (unsigned long long) h.expert_bytes[(size_t) l];
        put(&eb, sizeof(eb));
    }
    for (int l = 0; l < nl; ++l) {
        for (int e = 0; e < nexp; ++e) {
            const size_t i = (size_t) l * (size_t) nexp + (size_t) e;
            row[(size_t) e] = (h.l2_at && i < h.l2_at_n && h.l2_at[i] >= 0) ? 1 : 0;
        }
        if (nexp > 0) put(row.data(), (size_t) nexp);
    }
    for (int l = 0; l < nl; ++l) {
        for (int e = 0; e < nexp; ++e) {
            const size_t i = (size_t) l * (size_t) nexp + (size_t) e;
            row[(size_t) e] = (unsigned char) (h.l1_slot && i < h.l1_n ? h.l1_slot[i] : -1);
        }
        if (nexp > 0) put(row.data(), (size_t) nexp);
    }
    s.live = true;
    std::fflush(s.f);
    std::fprintf(stderr, "fnx: l2sim: card 0 routing trace to %s (%d layers x %d experts, %d picks per list)%c", path, nl,
                 nexp, s.cap, 10);
}

// The arena side of one window, as the tier accepted it: the first cnt entries of the box's list, which is exactly
// the prefix the walk validated. A round that broke is not recorded (the tier answered it with zeros).
inline void note_tier(int layer, int T, const int* w, const int* n, int cnt) {
    if (!on()) return;
    detail::note((int) KIND_TIER, layer, T, w, n, cnt);
}

// ... and the host side: the window's L3 misses, read from the box by the host manager.
inline void note_host(int layer, int T, const int* w, const int* n, int cnt) {
    if (!on()) return;
    detail::note((int) KIND_HOST, layer, T, w, n, cnt);
}

// Last flush, from ~Engine. The two writers are still alive (they outlive the engine by design), so stop is asked
// first and they answer it at their next record; the pause covers a record already in flight.
inline void flush_final() {
    using namespace detail;
    State& s = st();
    if (!s.f) return;
    s.stop.store(true, std::memory_order_release);
    std::this_thread::sleep_for(std::chrono::milliseconds(120));
    const unsigned long long n0 = s.side[0].recs, n1 = s.side[1].recs;
    {
        std::lock_guard<std::mutex> l(s.mu);
        for (int i = 0; i < 2; ++i)
            flush_locked(s.side[i], s.side[i].head.load(std::memory_order_acquire));
        std::fclose(s.f);
        // Closed and marked dead under the same lock flush_pending() takes, so no caller can hand bytes to a FILE
        // that has already gone.
        s.f = nullptr;
        s.live = false;
    }
    std::fprintf(stderr, "fnx: l2sim: routing trace closed: %llu arena records, %llu host records%s%c", n0, n1,
                 s.bad ? " (a write was short)" : "", 10);
}

// A point outside the decode loop that wants the file up to date: the edge of a response, a pass boundary. Off, the
// first line is the same one cached bool every other call pays. On, it stops the two writers for one fwrite each -
// which is why callers keep it where the round is not waiting on them.
inline void flush_pending() {
    using namespace detail;
    State& s = st();
    if (!s.live) return;
    std::lock_guard<std::mutex> l(s.mu);
    if (!s.f) return;   // closed while we queued for the lock
    for (int i = 0; i < 2; ++i) flush_locked(s.side[i], s.side[i].head.load(std::memory_order_acquire));
}

}  // namespace l2sim
}  // namespace fnx

#endif  // SPLIT_L2_SIM_TRACE_HPP
