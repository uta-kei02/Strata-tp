// zb_fan_out_test.cpp -- the arithmetic a zero boot's cold reads lean on once several readers work at once.
//
//   1. fan_out splits [0, n) across up to `threads` workers, tiles it exactly once, and falls back to one serial call
//      when the batch or the pool is one wide. Checked with a per-index counter, so a range that overlapped or skipped
//      a number shows up as a cell counted twice or never; the ranges are sorted before they are walked,
//      because a helper that finishes early reports its range first.
//   2. clamp_cut_threads reads a knob the way every other FNX_* knob is read: nothing, zero, or a negative is the
//      default; anything above the ceiling is the ceiling.
//   3. want_drain answers with the gate the host actually has: a floor of zero -- the default -- hands every streamed
//      layer back, because a host whose limit is a cgroup never looks short of memory to MemAvailable.
//   4. The cgroup's own text: "max" is no limit, bytes become KiB, and the pressure a layer is judged by is the
//      narrower of the host's MemAvailable and the room left under the limit.
//   5. touch_row says yes to exactly the rows fill_row could answer, and no to the ones it could not.
#include <atomic>
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <cstdint>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "expert_fill.hpp"
#include "zero_boot.hpp"

namespace {
// A synthetic (card, layer), the same shape src/expert_fill.hpp's own test drives: 5 experts, a matrix of 128 rows of
// 7 bytes, this card owning FF rows [32, 96) of gate/up and down blocks [1, 3). Small on purpose: every byte a reader
// may reach is named, and a page touch has real bytes to reach.
constexpr int kNexp = 5, kFF = 128, kRbGu = 7, kNout = 6, kTiBytes = 34;
constexpr int kFf0 = 32, kFf1 = 96, kB0 = 1, kB1 = 3;
constexpr int kHalf = (kFf1 - kFf0) * kRbGu;
constexpr size_t kGs = 2 * (size_t) kHalf;
constexpr size_t kRbDn = (size_t) (kB1 - kB0) * kTiBytes;
constexpr size_t kSrcRowDn = (size_t) kFF / 32 * kTiBytes;
constexpr size_t kSrcMatGu = (size_t) kFF * kRbGu;
constexpr size_t kSrcMatDn = (size_t) kNout * kSrcRowDn;
constexpr size_t kDs = (size_t) kNout * kRbDn;

struct Mats {
    std::vector<uint8_t> g, u, d;
};

uint8_t pat(size_t i, int salt) { return (uint8_t) ((i * 31u + (size_t) salt * 977u + 7u) & 0xFFu); }

Mats make_mats() {
    Mats m;
    m.g.assign((size_t) kNexp * kSrcMatGu, 0);
    m.u.assign((size_t) kNexp * kSrcMatGu, 0);
    m.d.assign((size_t) kNexp * kSrcMatDn, 0);
    for (size_t i = 0; i < m.g.size(); ++i) m.g[i] = pat(i, 1);
    for (size_t i = 0; i < m.u.size(); ++i) m.u[i] = pat(i, 2);
    for (size_t i = 0; i < m.d.size(); ++i) m.d[i] = pat(i, 3);
    return m;
}

fnx::expert_fill::RowGeo make_geo(const Mats& m) {
    fnx::expert_fill::RowGeo rg;
    rg.g = m.g.data();
    rg.u = m.u.data();
    rg.d = m.d.data();
    rg.src_mat_gu = kSrcMatGu;
    rg.row_off = (size_t) kFf0 * kRbGu;
    rg.half = (size_t) kHalf;
    rg.gs = kGs;
    rg.src_mat_dn = kSrcMatDn;
    rg.src_row_dn = kSrcRowDn;
    rg.blk_off = (size_t) kB0 * kTiBytes;
    rg.rb_dn = kRbDn;
    rg.ds = kDs;
    rg.n_out = kNout;
    rg.nexp = kNexp;
    rg.g_end = m.g.data() + m.g.size();
    rg.u_end = m.u.data() + m.u.size();
    rg.d_end = m.d.data() + m.d.size();
    rg.ok = true;
    return rg;
}
}  // namespace

static int g_fail = 0;
static void check(bool ok, const char* what) {
    if (!ok) ++g_fail;
    std::printf("%s: %s\n", ok ? "ok" : "FAIL", what);
}

int main() {
    // ---- 1. the split covers the batch once, in every shape
    for (int n : {0, 1, 2, 7, 64, 4096, 24576}) {
        for (int th : {0, 1, 2, 3, 8, 16, 64}) {
            std::vector<std::atomic<int>> seen((size_t) (n ? n : 1));  // value-initialized, which is zero
            std::vector<std::pair<int, int>> ranges;
            std::mutex mu;
            fnx::seat::fan_out(n, th, [&](int a, int z) {
                std::lock_guard<std::mutex> lk(mu);
                ranges.emplace_back(a, z);
                for (int k = a; k < z; ++k) seen[(size_t) k].fetch_add(1, std::memory_order_relaxed);
            });
            bool once = true;
            for (int k = 0; k < n; ++k)
                if (seen[(size_t) k].load(std::memory_order_relaxed) != 1) once = false;
            bool tiled = true;
            if (n > 0) {
                int last = 0;
                std::sort(ranges.begin(), ranges.end());
                for (const std::pair<int, int>& r : ranges) {
                    if (r.first != last || r.second <= r.first) tiled = false;   // gaps and overlaps are both wrong
                    last = r.second;
                }
                if (last != n) tiled = false;
            } else if (!ranges.empty()) {
                tiled = false;
            }
            bool narrow = th > 1 && (int) ranges.size() > (n > 0 ? n : 1);   // never more workers than numbers
            check(once && tiled && !narrow, ("1: fan_out tiles [0," + std::to_string(n) + ") with " + std::to_string(th) +
                                             " workers").c_str());
        }
    }
    // the worker count is capped at the batch, so one number is answered by one call and no thread is spawned for it
    {
        int calls = 0, lo = 0, hi = 0;
        fnx::seat::fan_out(1, 8, [&](int a, int z) { ++calls; lo = a; hi = z; });
        check(calls == 1 && lo == 0 && hi == 1, "1: a one-number batch runs in the caller, once");
    }
    // ---- 2. the knob
    check(fnx::seat::clamp_cut_threads(0) == 8, "2: no knob asked for means the default readers");
    check(fnx::seat::clamp_cut_threads(-7) == 8, "2: a negative count asked for means the default readers");
    check(fnx::seat::clamp_cut_threads(1) == 1, "2: one reader stays one reader");
    check(fnx::seat::clamp_cut_threads(8) == 8, "2: eight stays eight");
    check(fnx::seat::clamp_cut_threads(99) == 16, "2: a hundred readers is the ceiling");
    check(fnx::seat::cut_threads() >= 1 && fnx::seat::cut_threads() <= 16, "2: the knob answers a usable count");
    // ---- 3. the gate
    check(fnx::seat::want_drain(-1, 0), "3: a floor of zero hands back even what the host did not name");
    check(fnx::seat::want_drain(1LL << 40, 0), "3: a floor of zero hands back a host with room to spare");
    check(fnx::seat::want_drain(1LL << 40, -1), "3: a floor below zero hands back too");
    check(!fnx::seat::want_drain(-1, 8192), "3: an unnamed host keeps its pages when a floor is set");
    check(!fnx::seat::want_drain(8192, 8192), "3: a host exactly at the floor keeps its pages");
    check(fnx::seat::want_drain(8191, 8192), "3: a host a KiB under the floor hands back");
    // ---- 4. the cgroup's own numbers
    check(fnx::seat::parse_limit_kib("max") == -1, "4: 'max' is no limit");
    check(fnx::seat::parse_limit_kib("infinity\n") == -1, "4: 'infinity' is no limit");
    check(fnx::seat::parse_limit_kib("") == -1, "4: nothing read is no limit");
    check(fnx::seat::parse_limit_kib("not a number") == -1, "4: a line that is not a number is no limit");
    check(fnx::seat::parse_limit_kib("9223372036854771712") == -1, "4: the v1 sentinel is no limit");
    // 56 GiB, the limit the launcher gives the run (j_zb1's scope answered exactly this)
    check(fnx::seat::parse_limit_kib("60129542144") == 58720256, "4: bytes become KiB");
    check(fnx::seat::cgroup_headroom_kib(58720256, 46137344) == 12582912, "4: the room left under a limit");
    check(fnx::seat::cgroup_headroom_kib(-1, 46137344) == -1, "4: no limit leaves the room unnamed");
    check(fnx::seat::cgroup_headroom_kib(58720256, -1) == -1, "4: no usage leaves the room unnamed");
    check(fnx::seat::pressure_kib(35651584, 12582912) == 12582912, "4: a cgroup narrower than the host is the pressure");
    check(fnx::seat::pressure_kib(4194304, 12582912) == 4194304, "4: a host narrower than the cgroup is the pressure");
    check(fnx::seat::pressure_kib(-1, 12582912) == 12582912, "4: an unnamed host is judged by its cgroup");
    check(fnx::seat::pressure_kib(35651584, -1) == 35651584, "4: an unnamed cgroup is judged by the host");
    check(fnx::seat::pressure_kib(-1, -1) == -1, "4: neither named is unnamed");
    // j_zb1 exactly: 32 GiB of MemAvailable and a 56 GiB scope with 8.18 GiB of the run in swap. The host says there
    // is room; the scope says the run is nearly out of it. The gate that fires is the scope's.
    check(fnx::seat::want_drain(fnx::seat::pressure_kib(33554432, 12582912 - 8579072), 8192 * 1024),
          "4: j_zb1's run is under the floor once its cgroup is counted");
    check(!fnx::seat::want_drain(33554432, 8192 * 1024), "4: the same run read off MemAvailable alone is not");
    // ---- 5. touch_row answers exactly the rows fill_row can, and parallel readers cut the same bytes
    {
        const Mats m = make_mats();
        const fnx::expert_fill::RowGeo geo = make_geo(m);
        check(geo.ok, "5: the synthetic layer answers");
        check(fnx::expert_fill::touch_row(geo, 0), "5: the first row can be touched");
        check(fnx::expert_fill::touch_row(geo, kNexp - 1), "5: the last row can be touched");
        check(!fnx::expert_fill::touch_row(geo, kNexp), "5: a row the layer does not hold is not touched");
        check(!fnx::expert_fill::touch_row(geo, -1), "5: a row below zero is not touched");
        fnx::expert_fill::RowGeo refused{};
        check(!fnx::expert_fill::touch_row(refused, 0), "5: a refused geometry is not touched");
        // touching reads: the mapping's own bytes come back exactly as they were
        std::vector<uint8_t> keep = m.g;
        std::vector<uint8_t> keep_d = m.d;
        for (int e = 0; e < kNexp; ++e) fnx::expert_fill::touch_row(geo, e);
        check(keep == m.g && keep_d == m.d, "5: touching a row writes nothing to the mapping");
        // a parallel cut, one writer per row, lands on the bytes one reader alone would have written
        const size_t rowb = geo.gs + geo.ds;
        std::vector<char> par((size_t) kNexp * rowb, 0);
        fnx::seat::fan_out(kNexp, 8, [&](int a, int z) {
            for (int e = a; e < z; ++e) fnx::expert_fill::fill_row(geo, e, par.data() + (size_t) e * rowb);
        });
        bool same = true;
        for (int e = 0; e < kNexp; ++e) {
            std::vector<char> one(rowb, 0);
            fnx::expert_fill::fill_row(geo, e, one.data());
            if (std::memcmp(one.data(), par.data() + (size_t) e * rowb, rowb) != 0) same = false;
        }
        check(same, "5: readers in parallel cut the same bytes as one reader alone");
    }
    std::printf("zb_fan_out_test: %d check(s) failed\n", g_fail);
    return g_fail ? 1 : 0;
}
