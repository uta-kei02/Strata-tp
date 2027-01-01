//  FNX_L2_BANK_MIB in force: banks the tier hands back one at a time, and takes again, while the LLM keeps answering.
//
//  A draw on the spare card (Experiment #1: an Illustrious UNet, an RW pass) asks for MiB, not for "the tier on or
//  off". One cudaMalloc for the arena can only answer the second question, so the arena is laid out as N banks cut
//  from one reserved address range with CUDA's virtual memory API. A bank's physical memory goes back to the card on
//  its own (cuMemUnmap + cuMemRelease) while the range stays reserved: every pointer anyone ever copied out of the
//  arena stays inside a live range, l2_dec's map device pointer never moves, and the decode CUDA Graphs are never
//  rebuilt. The rows whose bank went answer from L3 - the host copy FNX_L2_DROP_HOST left in place, or the model's
//  own GGUF read again - so the tokens keep flowing over L1 plus L3 the whole time the borrower has the card.
//
//  The L4 policy in one sentence: a demote writes no spill file and never trusts anonymous swap. Weights this run
//  did not change are clean-dropped and demand-loaded from the file they came from; the bytes an RW pass did change
//  never live in a bank at all, so nothing here can lose them.
//
//  FNX_L2_BANK_MIB=0 - the default - means this file does nothing: reserve() runs the old halving loop and returns,
//  the arena is one allocation exactly as it has always been, and a demote refuses with one line. Nothing about
//  L2_PF / L2_DEC / L2_DROP_HOST / L2_2Q changes for a run that did not ask for banks.
#include "l2_banks.hpp"

#include "model.hpp"
#include "env.hpp"
#include "expert_fill.hpp"
#include "gguf.hpp"
#include "l2_bank_pick.hpp"
#include "l3_cow.hpp"   // FNX_L3_COW_MIB: the arena row a revised expert answers, the same bytes the pool answers
#include "l4_bank.hpp"   // FNX_L4_BANK_FILL: the arena rows a cut bank answers, one pread instead of a strided walk
#include "l2_bank_class.hpp"
#include "l2_dec.hpp"
#include "l2_evac_book.hpp"
#include "l2_offload.hpp"
#include "l2_pf.hpp"
#include "l2_park_release.hpp"
#include "load_trace.hpp"

#include <cuda_runtime.h>
#if !FNX_HIP
#include <cuda.h>
#endif

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include <sys/mman.h>
#include <unistd.h>

namespace fnx {
namespace l2 {
namespace banks {

namespace {

constexpr size_t MIB = 1u << 20;
// setup() halves down to 2 GiB before it gives up. The number is named in l2_bank_pick.hpp (kMinArenaBytes) because
// the bank rounding in reserve() and the Phase O1 phases of tools/lifecycle_sim_test.cpp read the same floor.
constexpr size_t MIN_ARENA = banks::kMinArenaBytes;
constexpr long long RAM_FLOOR_DEF_MIB = 2048;
constexpr int DRAIN_TRIES = 25;   // the re-lay's patience, mirrored from l2_offload.cu:3146-3157
constexpr int GUARD_STEPS = 8;    // a pick that lands just short of the ask costs one extra bank, tried a few times

// env.hpp throws on a garbage value on purpose; here a bad knob must read as "off", never stop a working server.
long long env_int_safe(const char* name, long long def) {
    try {
        return env_int(name, def);
    } catch (...) {
        return def;
    }
}

double ms_since(const std::chrono::steady_clock::time_point& t0) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

long long ceil_mib(size_t bytes) {
    return (long long) ((bytes + MIB - 1) / MIB);
}

// what the kernel says it can still hand out, in MiB; -1 when /proc/meminfo will not say. Host RAM is the scarcer
// side of this trade (61 GiB for the L1 split, the KV cache, and often FNX_MLOCK_AFTER_DROP tables too), so a demote
// that would buy VRAM room with an OOM has to see the number before it commits.
long long mem_available_mib() {
    std::ifstream in("/proc/meminfo");
    if (!in) return -1;
    std::string line;
    while (std::getline(in, line)) {
        if (line.compare(0, 13, "MemAvailable:") != 0) continue;
        const long long kb = std::strtoll(line.c_str() + 13, nullptr, 10);
        return kb > 0 ? kb / 1024 : -1;
    }
    return -1;
}

// One card for the length of a block. l2_offload.cu and l2_dec.cu each keep their own guard for the same job; the
// device only goes back when the switch worked, so a failed switch cannot leave the caller on the wrong card.
struct OnDevice {
    int prev = 0;
    bool ok = false;
    explicit OnDevice(int d) {
        if (cudaGetDevice(&prev) != cudaSuccess) prev = d;
        ok = cudaSetDevice(d) == cudaSuccess;
    }
    ~OnDevice() {
        if (ok) cudaSetDevice(prev);
    }
    OnDevice(const OnDevice&) = delete;
    OnDevice& operator=(const OnDevice&) = delete;
};

long long tier_free_mib(int dev) {
    OnDevice on(dev);
    if (!on.ok) return 0;
    size_t free_b = 0, total = 0;
    if (cudaMemGetInfo(&free_b, &total) != cudaSuccess) return 0;
    return (long long) (free_b / MIB);
}

// ------------------------------------------------------------------ CUDA's virtual memory API
//
// One reserved address range, one physical allocation per bank. Unmapping a bank returns its memory to the driver
// while the addresses stay ours, so a pointer that still names a hole is a legal address (nothing but a read would
// fault on it) rather than a dangling one - which is what lets the CUDA Graphs and l2_dec's map go unbuilt.
#if !FNX_HIP
bool cu_ok(CUresult r, const char* what, std::string& why) {
    if (r == CUDA_SUCCESS) return true;
    const char* s = nullptr;
    cuGetErrorString(r, &s);
    why = std::string(what) + ": " + (s ? s : "unknown error");
    return false;
}

bool driver_ready(std::string& why) {
    const CUresult r = cuInit(0);
    // CUDA 13 counts initialisations, so calling it again after the engine has come up just succeeds (store.cpp:87)
    if (r == CUDA_SUCCESS) return true;
    return cu_ok(r, "cuInit", why);
}

size_t alloc_granularity(int dev, std::string& why) {
    CUdevice d = 0;
    if (!cu_ok(cuDeviceGet(&d, dev), "cuDeviceGet", why)) return 0;
    CUmemAllocationProp p{};
    p.type = CU_MEM_ALLOCATION_TYPE_PINNED;
    p.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    p.location.id = dev;
    size_t gran = 0;
    if (!cu_ok(cuMemGetAllocationGranularity(&gran, &p, CU_MEM_ALLOC_GRANULARITY_MINIMUM), "granularity", why)) return 0;
    return gran;
}

bool reserve_range(int dev, size_t bytes, uintptr_t& va, std::string& why) {
    (void) dev;
    CUdeviceptr got = 0;
    if (!cu_ok(cuMemAddressReserve(&got, bytes, 0, 0, 0), "cuMemAddressReserve", why)) return false;
    va = (uintptr_t) got;
    return true;
}

void release_range(uintptr_t va, size_t bytes) { (void) cuMemAddressFree((CUdeviceptr) va, bytes); }

bool unmap_bank(char* va, size_t bytes, std::string& why) {
    if (!cu_ok(cuMemUnmap((CUdeviceptr) va, bytes), "cuMemUnmap", why)) return false;
    return true;
}

bool map_bank(int dev, char* va, size_t bytes, std::string& why) {
    CUmemAllocationProp p{};
    p.type = CU_MEM_ALLOCATION_TYPE_PINNED;
    p.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    p.location.id = dev;
    CUmemGenericAllocationHandle h = 0;
    if (!cu_ok(cuMemCreate(&h, bytes, &p, 0), "cuMemCreate", why)) return false;
    if (!cu_ok(cuMemMap((CUdeviceptr) va, bytes, 0, h, 0), "cuMemMap", why)) {
        (void) cuMemRelease(h);
        return false;
    }
    (void) cuMemRelease(h);   // the mapping holds the memory; the handle was only ever a receipt
    CUmemAccessDesc d{};
    d.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    d.location.id = dev;
    d.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
    if (!cu_ok(cuMemSetAccess((CUdeviceptr) va, bytes, &d, 1), "cuMemSetAccess", why)) {
        std::string ignored;
        (void) unmap_bank(va, bytes, ignored);
        return false;
    }
    return true;
}
#else
// The HIP build has no CUDA driver API here. Every helper is still defined so the one call site below compiles the
// same either way; driver_ready() is the gate, and a HIP run simply keeps its single cudaMalloc arena.
bool driver_ready(std::string& why) {
    why = "not built on HIP";
    return false;
}
size_t alloc_granularity(int dev, std::string& why) {
    (void) dev;
    (void) why;
    return 0;
}
bool reserve_range(int dev, size_t bytes, uintptr_t& va, std::string& why) {
    (void) dev;
    (void) bytes;
    (void) va;
    why = "not built on HIP";
    return false;
}
void release_range(uintptr_t va, size_t bytes) {
    (void) va;
    (void) bytes;
}
bool unmap_bank(char* va, size_t bytes, std::string& why) {
    (void) va;
    (void) bytes;
    (void) why;
    return true;
}
bool map_bank(int dev, char* va, size_t bytes, std::string& why) {
    (void) dev;
    (void) va;
    (void) bytes;
    why = "not built on HIP";
    return false;
}
#endif

// The L4 lane: when host RAM will not take a bank's rows and no host copy is left, the row can still be re-read from
// the model's own GGUF - which is what 2-5's unified demand-load policy asks for, so it is on by default
// (FNX_L2_DEMOTE_ALLOW_FILE=0 shuts it and parks every missing copy in RAM instead). It stays the last lane a demote
// reaches for, not the first: while a row is down with nothing parked, a CPU worker whose gate/up pointer is null
// skips the expert and the token answers from the shared slot, so a demote takes this only once park has shown it
// will not fit. Settle it in the pricing order below, not by a default that quietly trades answer quality for room.
bool allow_file_lane() { return env_int_safe("FNX_L2_DEMOTE_ALLOW_FILE", 1) != 0; }

// ------------------------------------------------------------------ what one row costs, and where the file keeps it
//
// A bank's rows have to answer somewhere. Two answers exist: the page-locked host block FNX_L2_DROP_HOST left (or
// never took away), and this - the model's own GGUF, sliced into the arena's row layout the same way the loader
// sliced it into the host block (model.cpp's expert_rows2 / expert_cols). Geometry is checked once per (card, layer)
// and a geometry that does not match the arena's row exactly is not usable at all: a byte short is a wrong answer.
struct FileGeo {
    bool ok = false;
    int t = -1, l = -1;
    const Tensor* tg = nullptr;
    const Tensor* tu = nullptr;
    const Tensor* td = nullptr;
    size_t rb_gu = 0, half = 0, gs = 0, ds = 0;        // the arena row's two halves
    size_t src_mat_gu = 0, rb_dn = 0, src_row_dn = 0, src_mat_dn = 0;
    int r0 = 0, r1 = 0, b0 = 0, b1 = 0, ti_bytes = 0;
    int64_t n_out = 0;
    expert_fill::RowGeo rg;   // the same facts in the one shape the shared row-slicer takes (src/expert_fill.hpp)
};

FileGeo file_geo(const Model& m, int t, int l) {
    FileGeo fg;
    fg.t = t;
    fg.l = l;
    if (t < 0 || t >= NCARD || l < 0 || l >= NL) return fg;
    if ((size_t) t >= m.cards.size()) return fg;
    const CardW& cw = m.cards[(size_t) t];
    const int p = cw.ec.pool_of[l];
    if (p < 0 || p >= EC_POOLS) return fg;
    const size_t slot = cw.ec.slot_bytes[p];
    if (!slot) return fg;
    const size_t gs = cw.ec.dn_off[p];
    const size_t ds = slot - gs;
    if (gs == 0 || ds == 0) return fg;
    // The reader slices by whole 32-value blocks, exactly as load_card did. Card 0's slice starts at 0, and this
    // guard used to read that as "no slice at all": every two-card run therefore refused its first card, and a row
    // with one refused card can never be priced clean -- the measured run/20261223-104743 said "0 clean to the
    // original file" for all 2,934 resident rows, which is the same answer as a tier with no file lane at all.
    // The rule is expert_fill::slice_shape_ok() now, the one row_geometry() already used.
    if (!fnx::expert_fill::slice_shape_ok(cw.ff0, cw.ff1)) return fg;
    const std::string base = "blk." + std::to_string(l) + ".";
    const Tensor* tg = m.g.find(base + "ffn_gate_exps.weight");
    const Tensor* tu = m.g.find(base + "ffn_up_exps.weight");
    const Tensor* td = m.g.find(base + "ffn_down_exps.weight");
    if (!tg || !tu || !td) return fg;
    if (tg->type != tu->type || tg->ne[0] != tu->ne[0] || tg->ne[2] != tu->ne[2]) return fg;
    if (td->ne[2] != tg->ne[2] || tg->ne[2] < NEXP) return fg;
    size_t rb_gu = 0, ti_bytes = 0;
    int ti_block = 0;
    try {
        rb_gu = tg->row_bytes();
        ti_bytes = type_info(td->type).bytes;
        ti_block = type_info(td->type).block;
    } catch (...) {
        return fg;
    }
    if (!rb_gu || !ti_bytes || ti_block != 32) return fg;   // expert_cols slices by 32-value blocks
    if (tg->ne[1] <= 0 || cw.ff1 > tg->ne[1]) return fg;
    const int r0 = cw.ff0, r1 = cw.ff1, b0 = cw.ff0 / 32, b1 = cw.ff1 / 32;
    const size_t half = (size_t) (r1 - r0) * rb_gu;
    const size_t gu = 2 * half;
    const size_t rb_dn = (size_t) (b1 - b0) * ti_bytes;
    if (!half || !rb_dn) return fg;
    const int64_t n_out = td->ne[1];
    const size_t dn = (size_t) n_out * rb_dn;
    // the row this file can produce must be the row the arena holds, byte for byte, or the answer is a different expert
    if (gu != gs || dn != ds) return fg;
    if (gu != cw.L[(size_t) l].gu_e_stride || dn != cw.L[(size_t) l].down_e_stride) return fg;
    if ((size_t) b1 * ti_bytes > td->row_bytes()) return fg;
    // every byte the copy below would read has to be inside the mapping
    const size_t gu_last = (size_t) (tg->ne[2] - 1) * (size_t) tg->ne[1] * rb_gu + (size_t) r1 * rb_gu;
    if (gu_last > tg->nbytes || gu_last > tu->nbytes) return fg;
    const size_t dn_last = (size_t) (td->ne[2] - 1) * (size_t) td->ne[1] * td->row_bytes() + (size_t) n_out * td->row_bytes();
    if (dn_last > td->nbytes) return fg;
    fg.ok = true;
    fg.tg = tg;
    fg.tu = tu;
    fg.td = td;
    fg.rb_gu = rb_gu;
    fg.half = half;
    fg.gs = gs;
    fg.ds = ds;
    fg.src_mat_gu = (size_t) tg->ne[1] * rb_gu;
    fg.rb_dn = rb_dn;
    fg.src_row_dn = td->row_bytes();
    fg.src_mat_dn = (size_t) td->ne[1] * fg.src_row_dn;
    fg.r0 = r0;
    fg.r1 = r1;
    fg.b0 = b0;
    fg.b1 = b1;
    fg.ti_bytes = ti_bytes;
    fg.n_out = n_out;
    // every number fill_row() needs is one this function already worked out; only the mapping ends and the row's own
    // start and block offset are new, and they come from the same tensors
    fg.rg.ok = true;
    fg.rg.g = tg->data;
    fg.rg.u = tu->data;
    fg.rg.d = td->data;
    fg.rg.src_mat_gu = fg.src_mat_gu;
    fg.rg.row_off = (size_t) r0 * rb_gu;
    fg.rg.half = half;
    fg.rg.gs = gs;
    fg.rg.src_mat_dn = fg.src_mat_dn;
    fg.rg.src_row_dn = fg.src_row_dn;
    fg.rg.blk_off = (size_t) b0 * (size_t) ti_bytes;
    fg.rg.rb_dn = rb_dn;
    fg.rg.ds = ds;
    fg.rg.n_out = (long long) n_out;
    fg.rg.nexp = (long long) tg->ne[2];
    fg.rg.g_end = tg->data + tg->nbytes;
    fg.rg.u_end = tu->data + tu->nbytes;
    fg.rg.d_end = td->data + td->nbytes;
    // Step 8z Phase O2: a registered revision answers this card's arena row too, and from the SAME bytes the cold pool
    // answers -- fill_from_file() below calls expert_fill::fill_row(), which asks the overlay first. Off, bind() does
    // not touch the geometry, and a seat is the file's seat exactly as it has always been.
    fnx::cow::bind(fg.rg, t, l);
    return fg;
}

// expert `e` of this (card, layer), straight out of the mapping into one arena row (gate|up, then down). The slicing
// itself is model.cpp's cold fill's slicing too, so it lives in one header both of them call.
bool fill_from_file(const FileGeo& fg, int e, char* dst) { return expert_fill::fill_row(fg.rg, (long long) e, dst); }

// Describe every layer this boundary is about to walk to the bank fill (src/l4_bank.hpp). The tier already works the
// per-(card, layer) geometry out here, so describing it costs one walk over NL and nothing per row, and a layer whose
// bank row is not this model's row is refused once with both figures named instead of once per expert. Off -- no
// FNX_L4_BANK_FILL, or no FNX_L4_CATALOG to ask -- nothing is described, nothing is opened, and fill_from_file()
// above answers every row exactly as it did before Step 4b.
void note_bank_layers(const Model& m) {
    if (!fnx::l4bank::on()) return;
    for (int l = 0; l < NL; ++l) fnx::l4bank::note_layer(m, l);
}

// one arena row: where it sits and how wide it is, with each card's slice offsets. preplan() laid the arena end to end
// (l2_offload.cu:2473-2489 gives each expert its own at[]) and set each card's slice offset inside one expert side by
// side (l2_offload.cu:2420-2427), so the row is contiguous and a card's slice starts at off + pre[t]
bool row_span(const Model& m, const l2::Ctx& c, size_t i, size_t& off, size_t& bytes, size_t pre[NCARD], size_t gs[NCARD],
              size_t ds[NCARD]) {
    off = 0;
    bytes = 0;
    const int l = (int) (i / (size_t) NEXP);
    if (l < 0 || l >= NL) return false;
    size_t run = 0;
    for (int t = 0; t < NCARD; ++t) {
        if ((size_t) t >= m.cards.size()) return false;
        const CardW& cw = m.cards[(size_t) t];
        const int p = cw.ec.pool_of[l];
        if (p < 0 || p >= EC_POOLS) return false;
        const size_t slot = cw.ec.slot_bytes[p];
        if (!slot) return false;
        pre[t] = run;
        gs[t] = cw.ec.dn_off[p];
        ds[t] = slot - gs[t];
        run += slot;
    }
    if (!run || i >= c.at.size() || c.at[i] < 0) return false;
    off = (size_t) c.at[i];
    bytes = run;
    return true;
}

// row_span()'s body without the at[] gate. row_span() answers "where does this SEATED row sit", and refuses an
// entry of -1; a seat fill starts from exactly such an entry, and needs the same per-card layout -- pre[t] where the
// card's slice begins inside the arena row, and the card's gate|up / down widths. Same fields, same sources
// (cw.ec.pool_of / slot_bytes / dn_off), so the two rulers cannot drift.
bool row_layout(const Model& m, size_t i, size_t pre[NCARD], size_t gs[NCARD], size_t ds[NCARD], size_t& run) {
    run = 0;
    const int l = (int) (i / (size_t) NEXP);
    if (l < 0 || l >= NL) return false;
    for (int t = 0; t < NCARD; ++t) {
        if ((size_t) t >= m.cards.size()) return false;
        const CardW& cw = m.cards[(size_t) t];
        const int p = cw.ec.pool_of[l];
        if (p < 0 || p >= EC_POOLS) return false;
        const size_t slot = cw.ec.slot_bytes[p];
        if (!slot) return false;
        pre[t] = run;
        gs[t] = cw.ec.dn_off[p];
        ds[t] = slot - gs[t];
        run += slot;
    }
    return run != 0;
}

// one layer's row width, so an overlap check can measure a row it was not handed
std::vector<size_t> widths(const Model& m) {
    std::vector<size_t> w((size_t) NL, 0);
    for (int l = 0; l < NL; ++l) {
        size_t run = 0;
        bool good = true;
        for (int t = 0; t < NCARD && good; ++t) {
            if ((size_t) t >= m.cards.size()) {
                good = false;
                break;
            }
            const CardW& cw = m.cards[(size_t) t];
            const int p = cw.ec.pool_of[l];
            if (p < 0 || p >= EC_POOLS || !cw.ec.slot_bytes[p]) good = false;
            else run += cw.ec.slot_bytes[p];
        }
        w[(size_t) l] = good ? run : 0;
    }
    return w;
}

struct Lane {
    bool droppable = false;
    size_t blk_bytes = 0;   // host bytes to park for the cards whose copy this row no longer has (0: clean, or none missing)
    bool any_missing = false, all_missing = false, clean = false, one_shot = false;
};

// Where one arena row answers once its bank is handed back. The policy is row_answer()'s; this is the thin adapter
// that reads the cards' host tables and the file geometry. The row's widths come from row_span(), which has already
// measured them for the bank maths - pricing them twice from two places is how the two drifted apart once.
//
// A missing host copy is not a reason to refuse: the demote writes the row down into a plain pageable block and
// points the card's table inside it, so an expert FNX_L2_DROP_HOST dropped from RAM is exactly as droppable as one
// whose copy is still there - and one sharing a first-tier slot with L1 is droppable too, because a bank hand-back
// never touches the L1 slot (l2_dec's entry goes to 0 and the next token answers from L3).
Lane row_lane(const Model& m, const std::vector<FileGeo>& geo, size_t i, const size_t gs[NCARD], const size_t ds[NCARD],
              bool file_lane) {
    Lane out;
    const int l = (int) (i / (size_t) NEXP);
    if (l < 0 || l >= NL) return out;
    std::vector<char> have_host((size_t) NCARD, 0), file_ok((size_t) NCARD, 0);
    std::vector<size_t> slice((size_t) NCARD, 0);
    bool needs_the_bank = false;
    for (int t = 0; t < NCARD; ++t) {
        if ((size_t) t >= m.cards.size()) return out;
        const CardW& cw = m.cards[(size_t) t];
        have_host[(size_t) t] =
            (i < cw.cpu_host_gu.size() && i < cw.cpu_host_dn.size() && cw.cpu_host_gu[i] != nullptr && cw.cpu_host_dn[i] != nullptr)
                ? 1
                : 0;
        // no host copy: the other answer is the file, and only where the row can be rebuilt from it byte for byte
        file_ok[(size_t) t] = geo[(size_t) t * (size_t) NL + (size_t) l].ok ? 1 : 0;
        if (!file_ok[(size_t) t] && !have_host[(size_t) t]) needs_the_bank = true;
        slice[(size_t) t] = gs[t] + ds[t];
    }
    // The other half of the L4 lane: a row the ledger says a cut bank holds answers with one pread, so dropping it
    // costs the host no park block either -- the same clean answer, from a file that was cut for this row instead of
    // a strided walk through the mother ship. Asked only when a card would otherwise be left with no way back, and
    // only with the lane open, so a pricing that parks everything stays exactly the pricing it was. FNX_L4_BANK_FILL
    // off (or no FNX_L4_CATALOG to read) answers false before it looks at anything.
    if (needs_the_bank && file_lane && fnx::l4bank::on()) {
        std::string bank_why;
        if (fnx::l4bank::answers(l, (long long) (i % (size_t) NEXP), bank_why))
            for (size_t t = 0; t < file_ok.size(); ++t) file_ok[t] = 1;
    }
    const RowAnswer ans = row_answer(have_host, slice, file_ok, file_lane);
    out.droppable = ans.may_drop;
    out.one_shot = ans.one_shot;
    out.clean = ans.clean;
    out.blk_bytes = ans.park_bytes;
    for (int t = 0; t < NCARD; ++t)
        if (!have_host[(size_t) t]) out.any_missing = true;
    out.all_missing = out.one_shot;
    return out;
}

// ------------------------------------------------------------------ host RAM that can be given back first
//
// FNX_MLOCK_AFTER_DROP locked the word tables with the arena's host copies as its excuse; drop_host freed those, so
// the extra lock is what is pressing MemAvailable now. A demote that needs room may unlock that tail for the length
// of the transfer - the rows stay plain reads through the mapping, which is how they ran before the knob - and locks
// it back once the promote has put the arena together again.
size_t table_tail_bytes(const Model& m) {
    if (env_int_safe("FNX_MLOCK_AFTER_DROP", 0) != 1) return 0;
    size_t tail = 0;
    for (const Model::TableLock& t : m.table_locks) tail += t.nbytes > t.locked ? t.nbytes - t.locked : 0;
    return tail;
}

bool unlock_table_tails(Model& m, size_t& gave) {
    gave = 0;
    const long long page = sysconf(_SC_PAGESIZE);
    if (page <= 0) return false;
    const size_t ps = (size_t) page;
    bool any = false;
    for (Model::TableLock& t : m.table_locks) {
        if (!t.data || t.locked >= t.nbytes) continue;
        const uintptr_t begin = (uintptr_t)(t.data + t.locked);
        const uintptr_t end = (uintptr_t)(t.data + t.nbytes);
        const uintptr_t first = (begin + ps - 1) / ps * ps;   // munlock takes whole pages, and only the unlocked tail
        if (first >= end) continue;
        if (munlock((const void*) first, end - first) == 0) {
            gave += (size_t)(end - first);
            any = true;
        }
    }
    return any;
}

// is [off, off+bytes) nobody else's row? (FNX_L2_DYN's swap may have moved a row while it sat in L3; bringing a
// record back onto bytes somebody claimed in the meantime would put two experts on the same weights.)
bool span_free(const l2::Ctx& c, const std::vector<size_t>& width, size_t i, size_t off, size_t bytes) {
    const size_t end = off + bytes;
    for (size_t k = 0; k < c.at.size(); ++k) {
        if (k == i || c.at[k] < 0) continue;
        const int lk = (int) (k / (size_t) NEXP);
        const size_t w = lk < (int) width.size() ? width[(size_t) lk] : 0;
        if (!w) continue;
        const size_t o = (size_t) c.at[k];
        if (o < end && o + w > off) return false;
    }
    return true;
}

// ------------------------------------------------------------------ coming to a standstill between two windows
//
// A bank's bytes go away under a row that may be mid-read. The order is the one the re-lay already proved
// (l2_offload.cu:3138-3175): take the victims out of the decode picks first (park moves nothing, so relayout puts the
// maps back if anything below gives up), let the round the tier had already taken answer, let the host workers come
// out of theirs, then rest every card and the tier. One window boundary, no dropped token, no restarted request.
bool quiesce(Model& m, const l2::Ctx& c, const int* victims, size_t n, std::string& why) {
    const bool dec_on = dec::map(0) != nullptr;
    auto undo = [&] {
        if (dec_on) (void) dec::relayout();
    };
    if (dec_on) {
        if (!dec::park(victims, n)) {
            why = "a pick map would not park the demote's victims";
            return false;
        }
        if (!dec::quiescent()) {
            bool drained = false;
            for (int attempt = 0; attempt < DRAIN_TRIES && !drained; ++attempt) {
                drained = dec::quiescent();
                if (!drained) std::this_thread::sleep_for(std::chrono::milliseconds(2));
            }
            if (!drained) {
                undo();
                why = "a round the tier had already taken did not answer before a bank went back";
                return false;
            }
        }
        if (!dec::host_idle()) {
            bool drained = false;
            for (int attempt = 0; attempt < DRAIN_TRIES && !drained; ++attempt) {
                drained = dec::host_idle();
                if (!drained) std::this_thread::sleep_for(std::chrono::milliseconds(2));
            }
            if (!drained) {
                undo();
                why = "a host MoE worker was still inside a round the tier had taken";
                return false;
            }
        }
    }
    for (int t = 0; t < NCARD; ++t) {
        if ((size_t) t >= m.cards.size()) break;
        OnDevice on_card(m.cards[(size_t) t].dev);
        if (!on_card.ok || cudaDeviceSynchronize() != cudaSuccess) {
            undo();
            why = "a card would not come to rest for a bank hand-back";
            return false;
        }
    }
    {
        OnDevice on_tier(c.dev);
        if (!on_tier.ok || cudaDeviceSynchronize() != cudaSuccess) {
            undo();
            why = "the tier would not come to rest for a bank hand-back";
            return false;
        }
    }
    return true;
}

// one arena row this lease has taken out of the arena, and everything needed to put it back
struct Victim {
    int i = -1;
    long long prev_at = -1;
    size_t off = 0, bytes = 0;
    size_t need = 0;   // host bytes held for the cards whose copy was gone (0: the original is still there)
    char* block = nullptr;
    size_t blk_bytes = 0;   // the span malloc was given (a one-shot lane packs the whole arena row, so it is wider
                            // than `need`, and a reader faulting past the end faults inside THAT span)
    bool one_shot = false;
    size_t row_pre[NCARD] = {}, blk_of[NCARD] = {}, gs[NCARD] = {}, ds[NCARD] = {};
    bool miss[NCARD] = {}, moved_ptr[NCARD] = {};
    const char* was_gu[NCARD] = {};
    const char* was_dn[NCARD] = {};
    // where each card's host table entry itself lives, so a block can be handed back without a Model in hand (the
    // vectors are sized once, at load - model.cpp:1051 - so an element's address stays good for the whole run).
    // Null: that card has no entry for this row at all, so nothing of ours can be in it.
    const char** slot_gu[NCARD] = {};
    const char** slot_dn[NCARD] = {};
};

// How many banks the no-lock ledger can name: bank i lives in word i/64. A 12 GiB arena in 128 MiB banks is 96 of
// them, well inside this; a tier wider than the ledger answers any_down() the conservative way (see ledger_wide).
constexpr int BANK_WORDS = 4;

// How many words the parked-row ledger needs: entry i lives in word i/64, and the arena names NL * NEXP entries,
// so this is exact rather than a guess with a fallback. A few KiB of statics, walked only when a bank moves.
constexpr int PARK_WORDS = (NL * NEXP + 63) / 64;
static_assert(PARK_WORDS * 64 >= NL * NEXP, "the parked-row ledger has to name every entry the arena can hold");

// one lease's whole state. A demote and a promote cannot overlap each other, and neither can run while the caller is
// measuring the card, so one mutex covers the lot: the calls are rare (a program borrowing the card) and the LLM
// never takes this lock at all.
struct G {
    std::mutex mu;
    bool on = false;
    int dev = -1;
    uintptr_t va = 0;
    size_t va_bytes = 0, bank_bytes = 0;
    std::vector<Bank> banks;
    std::vector<Victim> out;   // rows in L3, ascending by entry
    size_t ram_held = 0;       // bytes of `out` we are holding
    // Blocks the release rule would not free yet: a prompt pass or a host worker still inside a round, or a table
    // entry that still names a byte inside them. Kept with their size so a quieter boundary can hand them back -
    // see collect_stray(), which is what stops this list growing over a long run of leases.
    std::vector<Parked> stray_blocks;
    size_t stray_held = 0;
    // Every span this lease has handed back, so a prompt pass can ask whether a stage copy's source is already gone
    // (park_let_go). Written under `mu`, read with no lock at all by the prompt path.
    LetGoRing let_go;
    bool pf_down = false;
    size_t pf_bytes = 0;
    bool munlocked = false;
    size_t munlock_bytes = 0;
    double last_demote_ms = 0, last_promote_ms = 0;
    // Phase O1 (2): the seats this lease filled from bytes that were NEVER in its parked list -- the arena tail, or a
    // span whose parked record went stale when a trade gave the entry a seat of its own. Under `mu`, with the fill;
    // a status line reads it, and nothing else does. With FNX_L2_BANK_MIB=0 there is no banked arena and these
    // stay exactly zero, so the ledger a default run prints is the ledger it always printed.
    long long seat_fill_rows = 0;
    size_t seat_fill_bytes = 0;
    std::atomic<long long> rows_out{0};   // rows the cards can no longer read in place; see rows_out()
    // The same residency, readable with no mutex at all. A decode boundary holds the table lock and may never take
    // this lease's mutex - the order is lease -> table, never table -> lease - so it asks any_down() / span_live() /
    // mask_unmapped() instead of status(): bank i's bit is 1 while its physical memory sits on the card. make_banks()
    // lays the banks side by side from offset 0 at one width, so a span's banks are the two quotients of a division -
    // no scan and no wait, on a path that decides what the next token reads.
    std::atomic<unsigned long long> bank_bytes_at{0};
    std::atomic<int> n_banks{0};
    std::atomic<bool> ledger_wide{false};   // more banks than the ledger can name: any_down() answers yes
    std::atomic<unsigned long long> resident[BANK_WORDS]{};
    // The parked rows the same way, for the policies that decide *who* trades and may not take this lease's mutex:
    // bit i is set while this lease answers entry i from L3, and `seats_free` counts the parked rows whose banks are
    // mapped again (the empty seats a promote in "empty" mode leaves). Derived from `out` under s.mu, so the two
    // can never drift apart, and read with no lock at all on a path that decides what the next token reads.
    std::atomic<unsigned long long> parked[PARK_WORDS]{};
    std::atomic<long long> seats_free{0};
    // What the words above said the last time they were published. Guarded by s.mu like `out` itself, and the
    // reason a publish writes only the words that changed: a reader that never takes this mutex then sees each
    // word whole - never a cleared bitmap with the bits still to come.
    unsigned long long park_pub[PARK_WORDS]{};
    // What the class row said the last time a demote priced one, kept so a status line can answer without asking the
    // pick again. Written and read under `mu`. FNX_L2_BANK_CLASS off (the default) nothing here is ever touched and
    // status() never asks for it, so the off path costs no counter, no string and no byte of output.
    bankcls::Tally cls_seen;
    bool cls_seen_valid = false;
    size_t cls_hot_banks = 0;
    // Who is holding banks right now, for as long as they hold them (Step 1c). A demote that names a tenant
    // lends the banks it moved to that name; the promote that names the same one gives them back. Under `mu`,
    // like everything else here - and with FNX_L2_BANK_CLASS off it is never even looked at.
    bankcls::Tenants tenants;
};

G& g() {
    static G v;
    return v;
}

// FNX_L2_BOOK: one line per evacuated row, and the generation of the lease that wrote it. The book has one writer at
// a time because the demote, the promote and a refill all hold the mutex above - the atomics inside it exist for the
// reader that looks over that writer's shoulder, not to make two writers safe. OFF (the default) this is never even
// sized: nothing is allocated, no line is written, and no restore asks it anything.
evac::Book& evac_book() {
    static evac::Book b;
    return b;
}

// The lease counter every line is stamped with. Under the same mutex, so it needs no atomic of its own: what it is
// for is the other direction, a demote that comes back from a retry and finds a newer lease has already answered
// the same row (see l2_evac_book.hpp:141, where the older of the two is the one that is refused).
unsigned long long& evac_gen() {
    static unsigned long long n = 0;
    return n;
}

// Rebuild the no-lock ledger from the bank table. Called under s.mu wherever a bank's memory goes or comes back - a
// handful of stores per demote or promote, never per token, and never while anyone else holds the ledger.
void publish_ledger(G& s) {
    const int nb = (int) s.banks.size();
    for (int w = 0; w < BANK_WORDS; ++w) s.resident[w].store(0, std::memory_order_release);
    if (nb > BANK_WORDS * 64) {
        // Too many banks for these words: stand aside rather than guess. An answer of yes here simply puts the old
        // stop-trading rule back, which is the safe side of the mistake - a trade that skips a bank loses nothing.
        s.ledger_wide.store(true, std::memory_order_release);
    } else {
        for (const Bank& b : s.banks)
            if (b.resident && b.id >= 0) s.resident[b.id >> 6].fetch_or(1ULL << (b.id & 63), std::memory_order_release);
        s.ledger_wide.store(false, std::memory_order_release);
    }
    s.n_banks.store(nb, std::memory_order_release);
    s.bank_bytes_at.store((unsigned long long) s.bank_bytes, std::memory_order_release);
}

// Are the banks under this parked row mapped again? One answer for the two places that count empty seats - the
// status() the API reports and the no-lock ledger the traders read - so a boundary's idea of "there is a seat
// waiting" is exactly the number the operator sees. Called under s.mu.
bool row_banks_up(const G& s, const Victim& v) {
    for (int id : banks_of(s.banks, v.off, v.bytes))
        if (!s.banks[(size_t) id].resident) return false;
    return true;
}

// Rebuild the parked-row ledger from the parked list: one bit per row still answered from L3, plus the count of
// parked rows whose banks are mapped again. Words are written whole and only when they changed, so a reader that
// takes no lock can never see the bitmap half-cleared; a bit one publish behind costs one skipped candidate,
// which is the safe side of the mistake. A handful of stores and one walk per demote, promote or bounded fill -
// never per token.
void publish_park(G& s) {
    unsigned long long next[PARK_WORDS]{};
    long long seats = 0;
    for (const Victim& v : s.out) {
        if (v.i >= 0 && v.i < NL * NEXP) next[(size_t) v.i >> 6] |= 1ULL << (v.i & 63);
        if (row_banks_up(s, v)) ++seats;
    }
    for (int w = 0; w < PARK_WORDS; ++w)
        if (next[w] != s.park_pub[w]) {
            s.parked[w].store(next[w], std::memory_order_release);
            s.park_pub[w] = next[w];
        }
    // the count goes last, so a boundary that reads seats_free() and then the words reads a bitmap at least as
    // fresh as the number that made it look
    s.seats_free.store(seats, std::memory_order_release);
}

// Is bank id mapped right now? Off the end of the ledger the answer is yes, and the caller has already ruled the
// wide case out; with no banks at all the arena is one allocation, mapped as it has always been.
bool ledger_up(const G& s, int id) {
    if (id < 0 || id >= BANK_WORDS * 64) return true;
    return (s.resident[id >> 6].load(std::memory_order_acquire) & (1ULL << (id & 63))) != 0;
}

// Recount the rows that lost their in-place answer. A parked block is pageable scratch (std::malloc), so only a
// copy into a staged device buffer or a CPU worker may read it; a clean-dropped row has no host entry at all. Both
// cases show up the same way here: the card's host table has a hole. Called under s.mu, four times, never per token.
void recount_rows_out(Model& m) {
    G& s = g();
    long long n = 0;
    for (const Victim& v : s.out)
        for (int t = 0; t < NCARD; ++t) {
            if ((size_t) t >= m.cards.size()) break;
            const CardW& cw = m.cards[(size_t) t];
            if ((size_t) v.i >= cw.ec_host_gu.size() || !cw.ec_host_gu[(size_t) v.i] || !cw.ec_host_dn[(size_t) v.i]) {
                ++n;
                break;
            }
        }
    s.rows_out.store(n, std::memory_order_release);
    // The parked list is what both numbers are built from, so the two ledgers move together: every caller that
    // recounts the rows has, by now, finished whatever it did to `out`.
    publish_park(s);
}

// The arena's untouched tail is the room a card's own demotion would write into (l2_offload.cu:2746 reads
// c.arena + c.moved). Once a bank inside that tail has gone back to the card, those bytes are nobody's to write:
// claim only what is still mapped.
void clamp_demote_room(l2::Ctx& c, const std::vector<Bank>& banks) {
    size_t limit = c.bytes;
    bool hole = false;
    for (const Bank& b : banks)
        if (!b.resident && b.off < limit) {
            limit = b.off;
            hole = true;
        }
    if (!hole) {
        c.demote_room = c.bytes > c.moved ? c.bytes - c.moved : 0;
        return;
    }
    c.demote_room = limit > c.moved ? std::min(c.demote_room, limit - c.moved) : 0;
}

// A held block belongs to this lease alone, but a card's host table may be pointing straight at it. Where the entry
// ought to point while the block is held. A card that never lost its copy was never redirected at all - its entry
// still says its own host block - so answering "block + offset" for it would make give_back_entry() declare the
// block somebody else's: the release parks it in `stray_blocks`, and collect_stray() keeps refusing it for as long
// as that foreign value is in the entry, because the card that wrote it may still hold a copy of our address.
inline const char* held_gu_of(const Victim& v, int t) {
    if (!v.miss[t]) return v.was_gu[t];
    return v.block ? v.block + v.blk_of[t] : nullptr;
}
inline const char* held_dn_of(const Victim& v, int t) {
    if (!v.miss[t]) return v.was_dn[t];
    return v.block ? held_gu_of(v, t) + v.gs[t] : nullptr;
}

// Hand the entry back whenever it says our block or says nothing at all; a value someone else installed while we
// were not looking stays, because that card no longer reads what we are holding. False: that happened, so the block
// cannot go yet - someone's table may still hold a copy of our address.
bool give_back_entry(Victim& v) {
    bool ours = true;
    for (int t = 0; t < NCARD; ++t) {
        if (!v.slot_gu[t] || !v.slot_dn[t]) continue;
        if (*v.slot_gu[t] != held_gu_of(v, t) && *v.slot_gu[t] != nullptr) ours = false;
        if (*v.slot_dn[t] != held_dn_of(v, t) && *v.slot_dn[t] != nullptr) ours = false;
    }
    if (!ours) return false;
    for (int t = 0; t < NCARD; ++t) {
        if (!v.slot_gu[t] || !v.slot_dn[t]) continue;
        if (*v.slot_gu[t] != held_gu_of(v, t) && *v.slot_gu[t] != nullptr) continue;
        *v.slot_gu[t] = v.was_gu[t];
        *v.slot_dn[t] = v.was_dn[t];
    }
    return true;
}

// ------------------------------------------------------------------ when a park block may go back to the host
//
// Two moments free one - a record a between-rounds trade made stale, and the release of a row that came back - and
// both ask the same question here, so they cannot disagree about when a park block is gone. The answer has to be
// taken NOW and not "a moment ago": a prompt pass latches the table's address into its own copy list at plan time
// and reads it layer by layer afterwards (prefill.cu:1610-1621 and :1673), and a host MoE worker is still reading a
// window it was handed before the entry went home.
Standstill standstill_now() {
    Standstill st;
    // With the decode tier off there is no host worker to be busy, and quiesce()'s device syncs are the whole
    // standstill - the same reasoning the release has always stood on (see its comment below).
    st.workers_out = dec::map(0) == nullptr || dec::host_idle();
    // The prompt pass is the half this file used not to ask about at all.
    st.pass_out = !pf::pass_active();
    return st;
}

// The same question with the patience the release has always had (25 tries x 2 ms, mirrored from
// l2_offload.cu:3146-3157). Only the worker half is waited for: a prompt pass belongs to a request thread, and the
// stray list exists precisely so a block waits for the next quiet boundary instead of anybody waiting for the pass.
Standstill standstill_drained() {
    Standstill st = standstill_now();
    for (int attempt = 0; dec::map(0) != nullptr && !st.workers_out && attempt < DRAIN_TRIES; ++attempt) {
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
        st.workers_out = dec::host_idle();
    }
    st.pass_out = !pf::pass_active();
    return st;
}

// How many entries of the model's own host tables point inside this block. prefill.cu:1610-1621 lays a stage copy
// out of exactly these two vectors, so a non-zero answer is a source in memory this lease is about to take away:
// the fault named before it happens rather than as a READ at the head of libc's memcpy afterwards.
int table_refs(const Model& m, const char* base, size_t bytes) {
    int hits = 0;
    for (const CardW& cw : m.cards) {
        hits += refs_inside(cw.cpu_host_gu.data(), cw.cpu_host_gu.size(), base, bytes);
        hits += refs_inside(cw.cpu_host_dn.data(), cw.cpu_host_dn.size(), base, bytes);
    }
    return hits;
}

// The pass half, asked again at the moment of the decision. A host worker's round was already running when the
// standstill was taken, so "a moment ago" is an honest reading for it; a prompt pass is not - the request thread
// starts one whenever it likes, and that pass latches its copy list before this lease has answered. Two atomic
// loads and no wait: the answer for a pass that just started is "park it", which is what the stray list is for.
inline Standstill reask(const Standstill& quiet) {
    Standstill st = quiet;
    st.pass_out = !pf::pass_active();
    return st;
}

// Hand one park block back, or keep it. Free it when the entry is home, no table anywhere names a byte inside it,
// and the run is standing still; park it otherwise. Parking is not a failure - it is the lease holding RAM for a
// while - and a block parked because a table entry we may not change still points inside it is worth saying once.
void release_park_block(G& s, const Model* m, const Victim& v, bool entry_back, const Standstill& quiet,
                        const char* who) {
    if (!v.block) return;
    const int refs = m ? table_refs(*m, v.block, v.blk_bytes) : 0;
    const Standstill now = reask(quiet);
    if (may_let_go(entry_back, now, refs)) {
        std::free(v.block);
        s.let_go.note_let_go(v.block, v.blk_bytes);
        return;
    }
    s.stray_blocks.push_back({v.block, v.blk_bytes, v.need});
    s.stray_held += v.need;
    static int said = 0;
    if (said < 3) {
        ++said;
        const char* why = (refs > 0)          ? "a host table entry still names a byte inside it"
                          : (!now.workers_out) ? "a host MoE worker is still inside a round"
                          : (!now.pass_out)    ? "a prompt pass is still inside its staging copies"
                                               : "the entry this lease wrote did not come home";
        std::fprintf(stderr, "fnx: l2: banks: %s kept a %zu MiB park block: %s\n", who, (size_t) (v.blk_bytes / MIB),
                     why);
    }
}

// The second chance for a parked block. A release parks one for one of three reasons: a reader was still inside the
// round that could hold the address, an entry of the model's host tables still names a byte inside the block, or the
// entry this lease wrote has been taken over by a between-rounds trade. The first kind goes quiet by itself and the
// third never gets its entry back, so both are asked again here from the two questions that still matter - is a byte
// inside the block named, and is anybody inside a round. Only the second is held on purpose, for as long as that
// entry is a read some card may issue. The callers are the places the lease mutex is already held and the cards are
// at rest: after a demote's or promote's quiesce(), at the release of a row, and at the refill's boundary. Without
// them a stray block sat there until the tier came down, which on a long run of leases is RAM the lease no longer
// needs and could not get back - the reason the list existed but never emptied.
void collect_stray(G& s, const Model* m, const Standstill& quiet) {
    if (s.stray_blocks.empty()) return;
    const Standstill now = reask(quiet);
    if (!now.holds()) return;
    std::vector<Parked> keep;
    keep.reserve(s.stray_blocks.size());
    for (const Parked& b : s.stray_blocks) {
        const int refs = m ? table_refs(*m, b.base, b.bytes) : 0;
        if (may_let_go(true, now, refs)) {
            std::free(b.base);
            s.let_go.note_let_go(b.base, b.bytes);
            s.stray_held = s.stray_held > b.tally ? s.stray_held - b.tally : 0;
        } else {
            keep.push_back(b);
        }
    }
    s.stray_blocks = std::move(keep);
}

// ------------------------------------------------------------------ putting one parked row back in
//
// The promote and the seat refill do the same three things to one row: prove the banks under it are mapped again and
// its bytes are still unclaimed, copy it in from wherever its bytes live, and claim its entry. Both call these, so
// the two can never drift apart about who owns an arena span - the one question a half-restored arena can get wrong.
enum Fill {
    FILL_LANDED = 0,   // the bytes are in and the entry is claimed; the caller publishes the pick maps once, at the end
    FILL_WAIT = 1,     // its bank is still out, or someone else claimed its bytes: it answers from L3 a while longer
    FILL_FAIL = 2      // a copy died: the row stays parked, and whoever asked knows the hand-back was not clean
};

// A between-rounds trade gave this entry a row of its own while it sat out in L3: the record is stale. Hand the
// table back if it still says our block, leave whatever the trade installed otherwise, and stop calling the held
// bytes ours. True when the entry no longer belongs to this lease, so the record can go. The block goes by the same
// rule it goes by everywhere else in this file - see release_park_block(); before, this one freed as soon as the
// entry was home and asked nothing about who was still inside a round.
bool drop_stale(l2::Ctx& c, G& s, const Model* m, Victim& v, const Standstill& quiet) {
    // park_is_stale(): the entry has a seat of its own. While it has not, L3 owns the row and its held block stays.
    if (!park_is_stale(c.at[(size_t) v.i])) return false;
    if (v.block) release_park_block(s, m, v, give_back_entry(v), quiet, "a stale park record");
    s.ram_held = s.ram_held > v.need ? s.ram_held - v.need : 0;
    v.block = nullptr;
    // The entry has a row of its own again, so nothing is evacuated: the line would send a later burst to a block
    // that has already been freed.
    if (evac::book_on()) evac_book().clear(v.i);
    return true;
}

// one row's slice for one card, refilled from wherever its bytes are: the card's own host copy, the block this
// lease is holding, or the model's own GGUF read again (the L4 lane - no spill file, ever)
// Where one card's slice of one arena row comes from when NO host copy of it is in play: the cut bank first (one
// contiguous pread of a span made for this row), the model's own GGUF second, false when neither knows the row.
// Step 4b: every check that decides "the bank answers this" lives in src/l4_bank.hpp and every one is fail-closed,
// so a refusal there is the strided file read this run has always done and never a smaller answer -- and
// tools/l4_bank_fill_test.cpp compares the two roads row for row.
//
// Phase O1 lifted this out of refill_card() rather than copying it: the refill and the seat fill must never disagree
// about who answers a row, and a second copy of the road is how two of them drift.
bool file_or_bank_into(const Model& m, const std::vector<FileGeo>& geo, size_t i, int t, const size_t gs[NCARD],
                       const size_t ds[NCARD], char* slice) {
    const int l = (int) (i / (size_t) NEXP);
    const int e = (int) (i % (size_t) NEXP);
    if (t >= NCARD || (size_t) t >= m.cards.size() || !gs || !ds || !slice) return false;
    const size_t whole = gs[t] + ds[t];
    if (!whole) return false;
    std::vector<char> tmp(whole);
    std::string bank_why;
    if (fnx::l4bank::fill_card(l, e, t, tmp.data(), whole, bank_why))
        return cudaMemcpy(slice, tmp.data(), whole, cudaMemcpyHostToDevice) == cudaSuccess;
    const FileGeo& fg = geo[(size_t) t * (size_t) NL + (size_t) l];
    if (!fg.ok) return false;
    if (!fill_from_file(fg, e, tmp.data())) return false;
    return cudaMemcpy(slice, tmp.data(), whole, cudaMemcpyHostToDevice) == cudaSuccess;
}

bool refill_card(const Model& m, const l2::Ctx& c, const Victim& v, int t, const std::vector<FileGeo>& g) {
    if (t >= NCARD || (size_t) t >= m.cards.size()) return false;
    char* slice = c.arena + v.off + v.row_pre[t];
    const size_t whole = v.gs[t] + v.ds[t];
    if (!v.miss[t]) {
        const CardW& cw = m.cards[(size_t) t];
        if ((size_t) v.i >= cw.cpu_host_gu.size() || (size_t) v.i >= cw.cpu_host_dn.size()) return false;
        const char* gu = cw.cpu_host_gu[(size_t) v.i];
        const char* dn = cw.cpu_host_dn[(size_t) v.i];
        if (!gu || !dn) return false;
        if (dn == gu + v.gs[t])
            return cudaMemcpy(slice, gu, whole, cudaMemcpyHostToDevice) == cudaSuccess;
        return cudaMemcpy(slice, gu, v.gs[t], cudaMemcpyHostToDevice) == cudaSuccess &&
               cudaMemcpy(slice + v.gs[t], dn, v.ds[t], cudaMemcpyHostToDevice) == cudaSuccess;
    }
    if (v.one_shot && v.block) return cudaMemcpy(slice, v.block, v.bytes, cudaMemcpyHostToDevice) == cudaSuccess;
    if (v.block) {
        size_t at = 0;
        for (int u = 0; u < t; ++u)
            if (v.miss[u]) at += v.gs[u] + v.ds[u];
        return cudaMemcpy(slice, v.block + at, whole, cudaMemcpyHostToDevice) == cudaSuccess;
    }
    // The row this card never had, and never paid to hold: read it out of the file, straight into the arena. The
    // bank-before-file order and every one of its checks are file_or_bank_into()'s now -- the seat fill walks the
    // same road, and one road cannot disagree with itself.
    return file_or_bank_into(m, g, (size_t) v.i, t, v.gs, v.ds, slice);
}

// Land one parked row onto arena bytes that are up again, without publishing it. The caller owns the publish - the
// placement table is already written here, but the pick maps go once, after a whole batch, exactly as the promote
// has always done it.
Fill fill_row(G& s, l2::Ctx& c, const Model& m, const std::vector<size_t>& width, const std::vector<FileGeo>& geo,
              Victim& v) {
    // span_live(): every bank the row crosses is mapped again. span_free(): and nobody claimed the bytes meanwhile.
    // Both are the header's, so the CPU desk test (tools/l2_bank_pick_test.cpp) is the proof of the card's answer.
    if (!span_live(s.banks, v.off, v.bytes) || !span_free(c, width, (size_t) v.i, v.off, v.bytes)) return FILL_WAIT;
    OnDevice on_tier(c.dev);
    if (!on_tier.ok) return FILL_FAIL;
    if (v.one_shot && v.block) {
        if (cudaMemcpy(c.arena + v.off, v.block, v.bytes, cudaMemcpyHostToDevice) != cudaSuccess) return FILL_FAIL;
    } else {
        for (int t = 0; t < NCARD; ++t)
            if (!refill_card(m, c, v, t, geo)) return FILL_FAIL;
    }
    c.at[(size_t) v.i] = v.prev_at;
    // Back inside the arena, so whatever the demote wrote down about where its bytes live is out of date - and the
    // block that line pointed at is about to be handed back.
    if (evac::book_on()) evac_book().clear(v.i);
    fnx::l4bank::say_if_moved("refill");   // off: one test; on: at most one line every five seconds that something moved
    return FILL_LANDED;
}

// The rows are live again, so the host bytes held for them are surplus. Hand each table back its own value first,
// then let the block go only under the rule the helper spells out - entry home, no table entry anywhere naming a
// byte inside it, and the run standing still. `quiet` comes from the caller, which is where the patience lives: a
// promote waits for the host workers (standstill_drained), a decode boundary does not (standstill_now), because a
// refill runs between two tokens. Either way a block that cannot go yet parks on the stray list, and collect_stray()
// - which this calls last, so a release is also a collection point - gives it back at the next quiet boundary.
void release_held(G& s, const Model* m, std::vector<Victim>& home, const Standstill& quiet) {
    for (Victim& v : home) {
        if (!v.block) continue;
        release_park_block(s, m, v, give_back_entry(v), quiet, "a promoted row's park block");
        s.ram_held = s.ram_held > v.need ? s.ram_held - v.need : 0;
    }
    collect_stray(s, m, quiet);
}

}   // namespace

// ------------------------------------------------------------------ what the knob says, and whether this arena answers to it
long long want_mib() {
    const long long v = env_int_safe("FNX_L2_BANK_MIB", 0);
    return v > 0 ? v : 0;
}

long long ram_floor_mib() {
    const long long v = env_int_safe("FNX_L2_DEMOTE_RAM_FLOOR_MIB", RAM_FLOOR_DEF_MIB);
    return v >= 0 ? v : RAM_FLOOR_DEF_MIB;
}

bool enabled() { return g().on; }

long long rows_out() { return g().rows_out.load(std::memory_order_acquire); }

// Has this lease already handed the block containing p back to the host? Takes no lock and no wait, for the same
// reason any_down() does: the asker is the prompt path, and the lock order is lease -> table, never table -> lease.
// The answer is "no" for every pass that never saw a bank move, which is why the prompt path can afford to ask once
// per staged copy (prefill.cu:1673, right before it issues that copy from pageable memory).
bool park_let_go(const void* p) { return g().let_go.covers(p); }

// Is any bank handed back right now? Takes no lock, so a decode boundary may ask it while holding the table. With
// the knob off there are no banks and the answer is no - the run that never called demote changes nothing.
bool any_down() {
    G& s = g();
    const int nb = s.n_banks.load(std::memory_order_acquire);
    if (nb <= 0 || s.ledger_wide.load(std::memory_order_acquire)) return nb > 0;
    for (int id = 0; id < nb; ++id)
        if (!ledger_up(s, id)) return true;
    return false;
}

// Is entry i parked - answered from L3 while this lease holds its bytes in RAM? Takes no lock, for the same reason
// as any_down(): the decode boundary that asks already holds the table mutex. Off the end of the arena nobody ever
// parked anything, and with the knob off every bit is 0, so the run that never borrowed a bank reads only zeroes.
bool holds_row(int i) {
    if (i < 0 || i >= NL * NEXP) return false;
    const G& s = g();
    return (s.parked[(size_t) i >> 6].load(std::memory_order_acquire) & (1ULL << (i & 63))) != 0;
}

// The same answer as a bitmap, for a caller that would otherwise ask once per entry. The width is a build-time
// constant, so the pointer stays valid and the shape never changes under a reader; before the first demote every
// word is 0, which is why a caller may hand the words over on every run and change nothing on the runs that have
// no banks.
int parked_words() { return PARK_WORDS; }
const std::atomic<unsigned long long>* parked_bits() { return g().parked; }

// How many parked rows are sitting on banks the card handed back: the empty seats a promote in "empty" mode left.
// No lock, and derived from the same walk status() reports free_slots from, so a boundary's "a seat is waiting" is
// the number the operator sees.
long long seats_free() { return g().seats_free.load(std::memory_order_acquire); }

// May a kernel or a copy engine touch [off, off+bytes) right now? Every bank it crosses has to be mapped. The banks
// are equal-width and side by side (make_banks(), and the reserve() that rounds the arena down to whole banks), so
// crossing them is two divisions. Off the tier - a wider span than the arena, or no banks - the answer is yes.
// Where a seated row answers from, for a caller that has to REWRITE a seat rather than fill an empty one
// (src/l3_cow.hpp: a revised expert whose row is already resident). The lease is asked first and the table's mutex
// with try_lock, both exactly as fill_seats() does: inside a lease the bank table is being rewritten under
// somebody's feet, and a crossing demote owns these seats until it ends. No lock is waited on, so a caller standing
// on a quiet boundary can ask and can never invert the lease -> table order.
bool seat_ptr(int i, size_t bytes, char*& dst) {
    dst = nullptr;
    G& s = g();
    if (!s.on) return false;
    if (l2::banks_lease_held()) return false;
    std::unique_lock<std::mutex> lk(s.mu, std::try_to_lock);
    if (!lk.owns_lock()) return false;
    l2::Ctx& c = ctx_mutable();
    if (!c.ok || c.arena == nullptr) return false;
    if (i < 0 || (size_t) i >= c.at.size()) return false;
    const long long o = c.at[(size_t) i];
    if (o < 0) return false;
    if (!bytes || !span_live((size_t) o, bytes)) return false;   // an unmapped bank is a fault waiting to be written
    dst = c.arena + (size_t) o;
    return true;
}

bool span_live(size_t off, size_t bytes) {
    G& s = g();
    const unsigned long long bb = s.bank_bytes_at.load(std::memory_order_acquire);
    const int nb = s.n_banks.load(std::memory_order_acquire);
    if (!bb || nb <= 0 || s.ledger_wide.load(std::memory_order_acquire) || !bytes) return true;
    if (off + bytes > (size_t) bb * (size_t) nb) return false;   // off the end of what the ledger can name
    const size_t first = off / (size_t) bb, last = (off + bytes - 1) / (size_t) bb;
    for (size_t id = first; id <= last; ++id)
        if (!ledger_up(s, (int) id)) return false;
    return true;
}

// ------------------------------------------------------------------ what a demote knew, and the burst it buys
//
// One parked row, in the shape the book keeps (l2_evac_book.hpp). A demote already knows all three answers below and
// then throws them away, so a later promote re-derives them by trying - and a row that RAM still holds pays a
// strided cold read of the GGUF anyway. Writing the answer down is what lets a restore pre-touch exactly the rows
// the file owes and leave the rows RAM answers alone.
//
// Three homes exist and a row always has at least one: a card's own page-locked original (a card that never missed
// its copy was never redirected at all - held_gu_of(), :755), this lease's malloced block, or nothing but the
// model's file (the clean lane, where filling a block was never worth the RAM). A TP pair can split one row between
// the first two; that is not a contradiction, it only means the line names the block, because the block is the half
// this lease has to keep alive. The reader still answers each card the way it always did - refill_card() asks per
// card - so the book is an order hint and a byte count, never the copy source.
evac::Entry evac_line(G& s, const Victim& v) {
    evac::Entry e;
    e.gen = evac_gen();
    e.bytes = (unsigned long long) v.bytes;
    const std::vector<int> hit = banks_of(s.banks, v.off, v.bytes);
    e.bank = hit.empty() ? -1 : hit.front();
    bool any_miss = false, own = false;
    int first_miss = -1;
    for (int t = 0; t < NCARD; ++t) {
        if (!v.miss[t]) {
            if (!own && v.was_gu[t] != nullptr) { e.src = v.was_gu[t]; own = true; }
            continue;
        }
        any_miss = true;
        if (first_miss < 0) first_miss = t;
    }
    if (!any_miss && own) {
        e.home = evac::Home::L3Chunk;   // every card can answer its half out of RAM it already owns
        return e;
    }
    if (v.block) {
        e.home = evac::Home::ParkBlock;
        e.src = v.block;
        // A one-shot block packed the whole arena row, so the row starts at its front. A packed block holds only the
        // cards that had no copy, and the first of them starts where the copy walk above left it (:1710).
        e.off = v.one_shot ? 0 : (first_miss >= 0 ? (unsigned long long) v.blk_of[first_miss] : 0);
        return e;
    }
    e.home = evac::Home::GgufSpan;      // no host copy anywhere: only the file answers, and that read is the cold one
    return e;
}

// What one read-ahead cost. `file_rows` is what it actually read; the rest are the rows it left alone. `left` is the
// rows it asked about and did not plan - no line written, or a cap reached - so they wait for the next boundary.
//
// `touched` names the same bytes the touch walked, so the caller can hand them back once its copies are done with
// them (burst_handback, below). It stays empty unless FNX_L2_BOOK is on, which is the only way a burst runs at all.
struct Burst {
    int file_rows = 0, ram_rows = 0, park_rows = 0, left = 0, bank_down = 0;
    // FNX_L4_BANK_FILL (Step 4b): rows already decided to answer out of a cut bank, whose GGUF span this read-ahead
    // therefore leaves cold. Off, the count stays 0 and not one line about a burst changes.
    int bank_rows = 0;
    // FNX_L4_BANK_FILL (Step 4e): of those rows, the ones whose bank span this read-ahead asked the drive for, and
    // the ones the hand-back gave back. A bank row is one contiguous span (bank128.hpp:1398), so the request is one
    // fadvise and the row arrives before the copy that wants it -- which is the whole point, because a burst that
    // leaves its bank rows cold hands the drive one request at a time and pays 160-185 MiB/s for the privilege
    // (run/20261223-200751: 254 MiB of bank rows in 1,561 ms).
    std::vector<int> bank_ask;
    int bank_warms = 0, bank_handed = 0;
    unsigned long long bank_handed_bytes = 0;
    unsigned long long bytes = 0;
    int threads = 0;
    double ms = 0.0;
    std::vector<fnx::expert_fill::Span> touched;
    int handed_runs = 0;              // runs actually released, 0 until a hand-back has run
    unsigned long long handed_bytes = 0;
    // FNX_PF_DELTA_SWAP (Step 2c): rows the swap ledger can answer from a base already held, and the whole-row bytes
    // their read-ahead therefore does not spend. Off, both stay zero and not one of these rows is treated differently.
    int delta_rows = 0;
    unsigned long long delta_saved = 0;
};

// Read ahead, from several threads, the file spans the rows in `rows` will need on the way back in. The book says
// which of them the file owes at all, and a row RAM answers is left out on purpose: touching it would spend page
// cache on bytes nobody has to re-read, and that cache is the same RAM the model's own tables live in. Rows whose
// bank is still out are not warmed either - this batch cannot copy them, and the borrower still owns the card.
//
// Caps are caps: plan_burst() stops at max_rows / max_bytes and the rest waits for the next boundary, which is how
// a refill between two tokens stays small while still naming the hottest rows first. max_bytes 0 means no cap.
Burst burst_warm(const std::vector<const Victim*>& rows, size_t max_rows, unsigned long long max_bytes,
                 const std::vector<FileGeo>& geo) {
    Burst b;
    if (!evac::book_on() || rows.empty()) return b;
    const std::chrono::steady_clock::time_point t0 = std::chrono::steady_clock::now();
    evac::Book& bk = evac_book();
    std::vector<int> ask;
    ask.reserve(rows.size());
    for (const Victim* v : rows) {
        if (!v) continue;
        if (!span_live(v->off, v->bytes)) { ++b.bank_down; continue; }
        ask.push_back(v->i);
    }
    if (ask.empty()) return b;
    std::vector<int> plan(ask.size());
    const int n = bk.plan_burst(ask.data(), ask.size(), max_rows, max_bytes, plan.data(), nullptr);
    if (n < (int) ask.size()) b.left = (int) ask.size() - n;
    if (n <= 0) return b;
    // The plan is already in cheapest-home-first order, so one serial walk here decides the touch list and the
    // threads below have nothing to agree about.
    std::vector<int> want;
    want.reserve((size_t) n);
    for (int k = 0; k < n; ++k) {
        evac::Entry e;
        if (!bk.get(plan[k], e)) continue;   // the line went away between the plan and here: leave it alone
        if (e.home == evac::Home::L3Chunk) ++b.ram_rows;
        else if (e.home == evac::Home::ParkBlock) ++b.park_rows;
        else if (e.home == evac::Home::GgufSpan) {
            // A row the fill has already decided a bank answers needs no page cache in front of it: the copy comes out
            // of one pread of the bank. Undecided rows keep their read-ahead, because deciding a row is what opens its
            // bank file, and a read-ahead between two tokens is not the place to be the first to ask.
            const int l = (int) ((size_t) plan[k] / (size_t) NEXP);
            const int eid = (int) ((size_t) plan[k] % (size_t) NEXP);
            if (fnx::l4bank::decided_bank(l, eid)) {
                ++b.bank_rows;
                // Step 4e: leaving the row out of the read-ahead was right about the GGUF and wrong about the row.
                // The bytes still arrive cold, and they arrive one at a time -- refill_card() asks the bank for them
                // when the copy is already waiting. Ask for the bank's own span here instead (one fadvise, no lock,
                // no open: src/l4_bank.hpp's warm_row reads the memo and the lease the decision published), so the
                // promote's 100 bank rows go out to the drive together instead of trickling.
                b.bank_ask.push_back(plan[k]);
                if (fnx::l4bank::warm_row(l, eid)) ++b.bank_warms;
                continue;
            }
            want.push_back(plan[k]);
            b.bytes += e.bytes;
        }
    }
    // FNX_PF_DELTA_SWAP: a row whose difference the ledger has recorded, on a base the ledger can name as already
    // held, does not have to be read out of the GGUF at all - the payload that turns the base into it is a few
    // hundred bytes out of a bank. So its file span is left out of the read-ahead, which is where the saving is
    // actually taken. Nothing about the copy changes: refill_card() still answers the row however it answers it
    // today, so a ledger line that turned out to be optimistic costs a cold read at worst and never a wrong byte.
    if (evac::pf_delta_swap() && !want.empty()) {
        evac::Ledger& lg = evac::swap_ledger();
        std::vector<int> keep;
        keep.reserve(want.size());
        for (int row : want) {
            evac::Delta d;
            evac::Why why = evac::Why::None;
            evac::Held h;
            const evac::BaseKey* hp = lg.held_of(row, h) ? &h.key : nullptr;
            if (lg.resolve(row, hp, d, &why) == evac::Carry::BasePlusDelta) {
                ++b.delta_rows;
                b.delta_saved += (d.row_bytes > d.payload_bytes) ? (d.row_bytes - d.payload_bytes) : 0;
                continue;
            }
            keep.push_back(row);
        }
        want.swap(keep);
    }
    b.file_rows = (int) want.size();
    const int nthr = evac::burst_threads();
    if (want.empty() || nthr <= 0) { b.ms = ms_since(t0); return b; }   // the book knew; the touch stays off
    std::atomic<size_t> next{0};
    const size_t total = want.size();
    // One list per worker, so the threads never touch the same vector: slot 0 is the caller's, slot i+1 is thread i's.
    // Each list holds the spans that worker walked, as read_spans() named them; joining them after the join costs one
    // pass and no lock, and the join is already there for the byte counters.
    std::vector<std::vector<expert_fill::Span>> mine((size_t) nthr + 1);
    auto walk = [&](size_t slot) {
        std::vector<expert_fill::Span>& got = mine[slot];
        for (size_t k = next.fetch_add(1, std::memory_order_relaxed); k < total;
             k = next.fetch_add(1, std::memory_order_relaxed)) {
            const int row = want[k];
            const int l = (int) ((size_t) row / (size_t) NEXP);
            const int eid = (int) ((size_t) row % (size_t) NEXP);
            if (l < 0 || l >= NL) continue;
            for (int t = 0; t < NCARD; ++t) {
                const FileGeo& fg = geo[(size_t) t * (size_t) NL + (size_t) l];
                if (!fg.ok) continue;
                expert_fill::Span sp[3];
                if (expert_fill::read_spans(fg.rg, eid, eid + 1, sp) != 3) continue;
                expert_fill::touch_spans(sp);
                for (int i = 0; i < 3; ++i)
                    if (sp[i].p && sp[i].n) got.push_back(sp[i]);
            }
        }
    };
    std::vector<std::thread> pool;
    pool.reserve((size_t) nthr);
    for (int i = 0; i < nthr; ++i) pool.emplace_back(walk, (size_t) i + 1);
    walk(0);
    for (std::thread& th : pool) th.join();
    size_t walked = 0;
    for (const std::vector<expert_fill::Span>& v : mine) walked += v.size();
    b.touched.reserve(walked);
    for (std::vector<expert_fill::Span>& v : mine) b.touched.insert(b.touched.end(), v.begin(), v.end());
    b.threads = nthr + 1;   // the caller works the same queue, which is why the knob says 4 and 5 threads run
    b.ms = ms_since(t0);
    return b;
}

// One line about a burst: the first one, and every 64th after it. A refill runs on a decode boundary, so a line per
// call would print tens of thousands of them per answer - the log spam this whole branch has been fixing. The
// counter is shared by the promote and the refill because both hold G::mu, which is also why it needs no atomic.
void burst_note(const char* who, const Burst& b) {
    static unsigned long long passes = 0;
    ++passes;
    if (passes != 1 && passes % 64 != 0) return;
    const double gib = 1024.0 * (double) MIB;
    // Off prints the line this file printed before the swap existed, byte for byte.
    if (!evac::pf_delta_swap()) {
        std::fprintf(stderr, "fnx: l2: %s burst: %d rows out of the file (%.2f GiB), %d from RAM, %d from a held "
                             "block, %d not planned, %d on a bank still out, %.1f ms over %d thread(s) (#%llu)\n",
                     who, b.file_rows, (double) b.bytes / gib, b.ram_rows, b.park_rows, b.left, b.bank_down, b.ms,
                     b.threads, passes);
        return;   // FNX_L4_BANK_FILL off leaves bank_rows at 0, and this is the line that printed before it existed
    }
    std::fprintf(stderr, "fnx: l2: %s burst: %d rows out of the file (%.2f GiB), %d from RAM, %d from a held "
                         "block, %d not planned, %d on a bank still out, %.1f ms over %d thread(s), %d answerable "
                         "from a base already held (%.3f GiB not read ahead) (#%llu)\n", who, b.file_rows,
                 (double) b.bytes / gib, b.ram_rows, b.park_rows, b.left, b.bank_down, b.ms, b.threads,
                 b.delta_rows, (double) b.delta_saved / gib, passes);
    if (b.bank_rows) {
        std::fprintf(stderr,
                     "fnx: l2: %s burst: %d of those rows answer out of a cut bank, so their file spans stayed cold\n",
                     who, b.bank_rows);
    }
}

// What the read-ahead warmed, the operating system can have back. The touch exists so the copies that follow hit
// pages the kernel already holds; after those copies the pages are worth only their place in the page cache, and the
// page cache is the same RAM the model's own tables live in. l_zb1 is the shape this pays for: MemAvailable read
// 32 GiB the whole way through a run that ended 7.40 GiB in swap with 1.77 million major faults, because that figure
// counts the clean cache a streamed read is filling. So a burst asks the same question the streamed layers ask --
// Model::zb_drain_wanted(), which reads this process's own swap and its anonymous pages against the RAM ceiling the
// launcher set, not just the room a cache can inflate -- and hands back exactly the spans it touched when that says
// the host is short. With room the answer is no and the cache stays, which is what k_zb1's re-reads paid to learn.
//
// Runs rather than spans where they touch: expert_fill::coalesce_spans folds the list, one madvise over a run is what
// the load's own page drop does, and the shards clamp themselves. A run that happens to run past the end of the shard
// its first byte lives in is cut short by Model::zb_drain_spans(), which costs its tail a re-read at worst and is
// tried again by the next burst.
void burst_handback(const Model& m, Burst& b, const char* who) {
    if ((b.touched.empty() && b.bank_ask.empty()) || b.handed_runs) return;
    long long why = 0;
    if (!m.zb_drain_wanted(nullptr, &why)) return;   // the host has room: the pages earn their keep as cache
    // Step 4e: the rows this burst warmed out of a cut bank rather than out of the model's mapping. The same rule,
    // asked the same question -- a bank row is read once and then lives on the card, so its pages buy the tier
    // nothing while the kernel evicts the engine's own tables to make room for them. One span per row, no coalescing
    // (the rows a burst names are scattered across nine bank files), and always clean pages of a read-only file.
    if (!b.bank_ask.empty()) {
        unsigned long long handed = 0;
        for (int i : b.bank_ask) {
            const int l = (int) ((size_t) i / (size_t) NEXP);
            const int eid = (int) ((size_t) i % (size_t) NEXP);
            if (!fnx::l4bank::drain_row(l, eid)) continue;
            ++b.bank_handed;
            handed += 2621440ULL;   // a row of the model's widest layer, an upper bound on what the span can be
        }
        b.bank_handed_bytes = handed;
        if (b.bank_handed)
            std::fprintf(stderr, "fnx: l2: %s burst hand-back: %d bank row(s) of at most %.2f GiB handed back while "
                                 "the host is short (FNX_ZB_DRAIN_FLOOR_MIB)\n", who, b.bank_handed,
                         (double) handed / (double) (1024.0 * 1024.0 * 1024.0));
    }
    if (b.touched.empty()) { b.handed_runs = b.bank_handed; return; }
    const size_t n = expert_fill::coalesce_spans(b.touched.data(), b.touched.size());
    if (!n) return;
    m.zb_drain_spans(b.touched.data(), (int) n);
    unsigned long long bytes = 0;
    for (size_t i = 0; i < n; ++i) bytes += b.touched[i].n;
    b.handed_runs = (int) n;
    b.handed_bytes = bytes;
}

// Hand back on the way out of whichever call warmed the bytes. Both call sites declare this outside the book's own
// block, because a promote returns early in several places after the read-ahead (every bank still out, a copy that
// died) and a refill keeps copying for as long as its cap lets it: either way the pages stay until that call is
// done, and neither of them has to remember the hand-back.
struct BurstGuard {
    const Model& m;
    Burst& b;
    const char* who;
    BurstGuard(const Model& m_, Burst& b_, const char* who_) : m(m_), b(b_), who(who_) {}
    BurstGuard(const BurstGuard&) = delete;
    BurstGuard& operator=(const BurstGuard&) = delete;
    ~BurstGuard() {
        burst_handback(m, b, who);
        if (!b.handed_runs) return;
        // One line the first time and every 64th after it, exactly like burst_note(): a refill runs on a decode
        // boundary, and a line per boundary is the log spam this branch has been fixing since it started.
        static unsigned long long handbacks = 0;
        ++handbacks;
        if (handbacks != 1 && handbacks % 64 != 0) return;
        std::fprintf(stderr, "fnx: l2: %s burst hand-back: %zu span(s) warmed, %d run(s) of %.2f GiB handed back "
                             "while the host is short (FNX_ZB_DRAIN_FLOOR_MIB) (#%llu)\n", who, b.touched.size(),
                     b.handed_runs,
                     (double) b.handed_bytes / (double) (1024.0 * 1024.0 * 1024.0), handbacks);
    }
};

// The same mask the desk test proves (l2_bank_pick.hpp), from the ledger instead of a bank vector: copy the
// placement table and set -1 every entry sitting in a bank the lease handed back, so neither re-lay policy can pick
// it or land on it. No lock, and 0 masked with a plain copy when the arena is not banked - the unchanged run.
size_t mask_unmapped(const long long* at, size_t n, std::vector<long long>& out) {
    G& s = g();
    out.assign(at, at + n);
    const unsigned long long bb = s.bank_bytes_at.load(std::memory_order_acquire);
    const int nb = s.n_banks.load(std::memory_order_acquire);
    if (!bb || nb <= 0 || s.ledger_wide.load(std::memory_order_acquire) || !at) return 0;
    size_t masked = 0;
    for (size_t k = 0; k < n; ++k) {
        const long long v = out[k];
        if (v < 0) continue;
        const size_t id = (size_t) v / (size_t) bb;
        if (id >= (size_t) nb) continue;
        if (!ledger_up(s, (int) id)) {
            out[k] = -1;
            ++masked;
        }
    }
    return masked;
}

bool owns(const void* p) {
    const G& s = g();
    return s.on && p != nullptr && (uintptr_t) p == s.va;
}

// FNX_L2_BANK_CLASS only: move the borrower's count with the banks it took or brought back. Off, or with no name
// given, this touches nothing - not a counter, not a string, not a byte of the status line. A tag the ledger
// cannot hold (see bankcls::usable_name) is dropped here rather than guessed at: sfnx refuses one out loud, and
// a card-side caller that slipped one past would otherwise park its banks in a column nobody can name.
void note_tenant(G& s, const std::string& who, long long banks, bool taking) {
    if (!bankcls::class_on() || !bankcls::usable_name(who) || banks <= 0) return;
    if (taking)
        s.tenants.add(who, (unsigned long long) banks);
    else
        s.tenants.give_back(who, (unsigned long long) banks);
}

Status status() {
    G& s = g();
    std::lock_guard<std::mutex> guard(s.mu);
    Status st;
    st.enabled = s.on && !s.banks.empty();
    st.dev = s.dev;
    st.bank_mib = (long long) (s.bank_bytes / MIB);
    st.banks_total = (int) s.banks.size();
    for (const Bank& b : s.banks)
        if (b.resident) ++st.banks_active; else ++st.banks_demoted;
    st.l2_pf_active = pf::stream_slots_active();
    st.demoted_experts = (int) s.out.size();
    for (const Bank& b : s.banks)
        if (!b.resident) st.freed_vram_bytes += b.bytes;
    if (s.pf_down) st.freed_vram_bytes += s.pf_bytes;
    st.ram_delta_bytes = s.ram_held + s.stray_held;
    // The seat count, derived rather than stored: every row this lease still answers from L3, and of those the ones
    // whose banks are mapped again. Those last rows are the empty slots - mapped arena memory that owns nobody,
    // which is exactly what a refill or the point policy puts the next hot expert into.
    st.park_rows = (long long) s.out.size();
    for (const Victim& v : s.out)
        if (row_banks_up(s, v)) {
            ++st.free_slots;
            st.free_mib += (long long) (v.bytes / MIB);
        }
    // Phase O1 (2): the OTHER seat ledger. `free_mib` / `free_slots` above are the parked rows a refill owns; these
    // two are the rows a seat fill landed into bytes that owned nobody, counted as they were published. The two are
    // reported apart on purpose: one is a debt this lease still holds in host RAM, the other is the arena closing.
    st.seat_fill_rows = s.seat_fill_rows;
    st.seat_fill_mib = (long long) (s.seat_fill_bytes / MIB);
    st.last_demote_ms = s.last_demote_ms;
    st.last_promote_ms = s.last_promote_ms;
    // FNX_L2_BANK_CLASS only. With the knob off the field stays empty, l2_status_fields() prints nothing for it, and
    // the status line is byte for byte the one this server has always written - which is what terminal/serve/
    // test_l2_tier.py:353-355 holds that line to.
    if (bankcls::class_on()) {
        const std::string breakdown = s.cls_seen_valid ? s.cls_seen.line() : std::string();
        st.bank_cls = breakdown.empty() ? "unpriced" : breakdown;
        st.bank_cls_hot_banks = (long long) s.cls_hot_banks;
        // And whose they are, once somebody has borrowed: "img_core:6,clip:2", empty while nobody holds a bank,
        // so a classed tier before the first named demote prints exactly the line it printed before this.
        st.bank_tenants = s.tenants.line();
    }
    if (s.banks.empty()) st.state = "unavailable";
    else if (st.banks_active == 0) st.state = "demoted_l3";
    else if (st.banks_demoted) st.state = "partial_l3";
    else st.state = "active";
    if (s.dev >= 0) st.tier_free_mib = tier_free_mib(s.dev);
    return st;
}

// ------------------------------------------------------------------ the arena allocation
bool reserve(char** arena, size_t* bytes, int dev, std::string& why) {
    const long long knob = want_mib();
    // The loadtrace ruler for the reservation: t_all is the whole call, t_part the moment the last phase line ended.
    const double t_all = fnx::load_ms();
    double t_part = t_all;
    if (knob <= 0) {
        // the arena as it has always been: half the ask until the card takes it, and nothing else
        while (*bytes >= MIN_ARENA && cudaMalloc((void**) arena, *bytes) != cudaSuccess) *bytes /= 2;
        fnx::load_phase("l2: banks: reserve: one plain allocation, because no banks were asked for", t_part);
        return *arena != nullptr;
    }
    G& s = g();
    std::lock_guard<std::mutex> guard(s.mu);
    const size_t ask = *bytes;
    if (s.on) {
        why = "this run already has a banked arena: this one stays a single allocation";
        while (*bytes >= MIN_ARENA && cudaMalloc((void**) arena, *bytes) != cudaSuccess) *bytes /= 2;
        fnx::load_phase("l2: banks: reserve: a banked arena already exists, so this one stays plain", t_part);
        return *arena != nullptr;
    }
    const size_t bank = (size_t) knob * MIB;
    // Phase O1: the rounding is bank_logical_bytes()'s, in the header the desk test calls, so what the card takes and
    // what the test grades are one arithmetic. It rounds DOWN, which is the only direction that cannot take a byte of
    // the reservation the two-tier contract (src/l2_defer.hpp) promised the growth loop.
    const size_t logical = bank_logical_bytes(ask, knob);
    if (logical == 0) {
        why = "an arena of " + std::to_string(ask / MIB) + " MiB is fewer than two banks of " + std::to_string(knob) +
              " MiB: this one stays a single allocation";
        while (*bytes >= MIN_ARENA && cudaMalloc((void**) arena, *bytes) != cudaSuccess) *bytes /= 2;
        fnx::load_phase("l2: banks: reserve: the ask is fewer than two banks, so it stays plain", t_part);
        return *arena != nullptr;
    }
    // everything the driver would rather not do falls back to the plain arena, with one line: a tier that works
    // without banks still beats a tier that is off
    auto plain = [&](const std::string& reason) {
        why = reason;
        *bytes = ask;
        while (*bytes >= MIN_ARENA && cudaMalloc((void**) arena, *bytes) != cudaSuccess) *bytes /= 2;
        fnx::load_phase("l2: banks: reserve: one plain allocation, after the banks gave up", t_part);
        return *arena != nullptr;
    };
    std::string dwhy;
    if (!driver_ready(dwhy)) return plain("the driver will not do virtual allocations (" + dwhy + "): a single allocation");
    const size_t gran = alloc_granularity(dev, dwhy);
    if (!gran || bank % gran) {
        uintptr_t probe = 0;
        if (reserve_range(dev, bank, probe, dwhy)) release_range(probe, bank);
        return plain("a bank of " + std::to_string(knob) + " MiB is not a whole number of the card's " +
                     std::to_string(gran / MIB) + " MiB granules: a single allocation");
    }
    fnx::load_phase("l2: banks: reserve: the driver ready and the card's allocation granule read", t_part);
    t_part = fnx::load_ms();
    uintptr_t va = 0;
    if (!reserve_range(dev, logical, va, dwhy)) return plain("the card would not reserve " + std::to_string(logical / MIB) +
                                                             " MiB of address space (" + dwhy + "): a single allocation");
    fnx::load_phase("l2: banks: reserve: the arena's address space reserved (cuMemAddressReserve)", t_part);
    t_part = fnx::load_ms();
    std::vector<Bank> banks = make_banks(logical, bank);
    size_t mapped = 0;
    for (Bank& b : banks) {
        if (!map_bank(dev, (char*) (va + b.off), b.bytes, dwhy)) break;
        mapped = b.off + b.bytes;
    }
    if (mapped != logical) {
        std::string ignored;
        if (mapped) (void) unmap_bank((char*) va, mapped, ignored);
        release_range(va, logical);
        return plain("the card would not map every bank of " + std::to_string(logical / MIB) + " MiB (" + dwhy +
                     "): a single allocation");
    }
    fnx::load_phase("l2: banks: reserve: every bank created, mapped and given access (cuMemCreate / cuMemMap / cuMemSetAccess)", t_part);
    t_part = fnx::load_ms();
    *arena = (char*) va;
    *bytes = logical;
    s.on = true;
    s.dev = dev;
    s.va = va;
    s.va_bytes = logical;
    s.bank_bytes = bank;
    s.banks = std::move(banks);
    // A fresh arena has shown a pick nothing yet: the class breakdown starts over with it.
    s.cls_seen.reset();
    s.cls_seen_valid = false;
    s.cls_hot_banks = 0;
    s.tenants.reset();   // and nobody has borrowed a bank of it yet
    publish_ledger(s);
    publish_park(s);
    s.rows_out.store(0, std::memory_order_release);
    fnx::load_phase("l2: banks: reserve: the ledger and the park table published", t_part);
    fnx::load_phase("l2: banks: reserve: total (a banked arena)", t_all);
    return true;
}

void free_arena(char*& p) {
    if (p == nullptr) return;
    G& s = g();
    std::lock_guard<std::mutex> guard(s.mu);
    if (!s.on || (uintptr_t) p != s.va) {
        cudaFree(p);
        p = nullptr;
        return;
    }
    {
        OnDevice on(s.dev);
        std::string ignored;
        for (const Bank& b : s.banks)
            if (b.resident) (void) unmap_bank((char*) (s.va + b.off), b.bytes, ignored);
    }
    release_range(s.va, s.va_bytes);
    // An expert's bytes are the arena's problem only while the arena exists. Its host tables were pointed at our
    // blocks: hand those entries back before the blocks go, so no card is left reading memory this run has given
    // back. Whatever owns a tier next builds its own tables from scratch, so nothing here has to survive.
    for (Victim& v : s.out) (void) give_back_entry(v);
    for (const Parked& b : s.stray_blocks) std::free(b.base);
    s.stray_blocks.clear();
    s.stray_held = 0;
    // The arena is going away, so its spans are somebody else's addresses now: a probe that went on calling them
    // "already let go" would only invent windows for the next tier.
    s.let_go.reset();
    for (Victim& v : s.out)
        if (v.block) std::free(v.block);
    s.out.clear();
    s.rows_out.store(0, std::memory_order_release);
    s.ram_held = 0;
    s.pf_down = false;
    s.pf_bytes = 0;
    s.munlocked = false;
    s.munlock_bytes = 0;
    s.banks.clear();
    s.on = false;
    s.dev = -1;
    s.va = 0;
    s.va_bytes = 0;
    s.bank_bytes = 0;
    publish_ledger(s);   // no banks: the ledger says mapped again, which is what a plain arena is
    publish_park(s);
    p = nullptr;
}

// ------------------------------------------------------------------ hand room back while the LLM keeps answering
Outcome demote(Model& m, long long target_free_mib, long long release_mib, bool all, bool allow_pf_bypass,
               const std::string& tenant) {
    const std::chrono::steady_clock::time_point t0 = std::chrono::steady_clock::now();
    Outcome o;
    // Take the traders' lease before the table lock and hold it for the whole hand-back: relay_picks() (FNX_L2_DYN=2)
    // and boundary() (FNX_L2_2Q) re-lay arena rows on their own schedule, and while banks are being unmapped they
    // must not read or publish a byte the driver has already taken back. The lease is two lock hand-offs plus a
    // flag, not a hold - a decode round that arrives mid-hand-back steps around the gate instead of queueing behind
    // gigabytes of D2H, which is what keeps the LLM answering. Order is always lease -> table, never table -> lease.
    const l2::BanksLease lease;
    G& s = g();
    std::lock_guard<std::mutex> guard(s.mu);
    if (!s.on || s.banks.empty()) {
        o.why = "FNX_L2_BANK_MIB is off: this arena is one allocation, so no part of it can be handed back";
        return o;
    }
    l2::Ctx& c = ctx_mutable();
    if (!c.ok || c.arena == nullptr) {
        o.why = "the tier is not up";
        return o;
    }
    const size_t nidx = (size_t) NL * NEXP;
    if (c.at.size() != nidx) {
        o.why = "the arena's expert table is " + std::to_string(c.at.size()) + " entries, not " + std::to_string(nidx);
        return o;
    }
    const long long free_before = tier_free_mib(c.dev);
    o.free_before_mib = free_before;
    o.free_after_mib = free_before;
    long long ask = 0;
    if (!all) {
        if (release_mib > 0) ask = release_mib;
        else if (target_free_mib > 0) ask = target_free_mib > free_before ? target_free_mib - free_before : 0;
        if (ask <= 0) {
            o.ok = o.met_target = true;
            o.why = "the tier already has the room it was asked for";
            s.last_demote_ms = o.took_ms = ms_since(t0);
            return o;
        }
    }

    // what every bank costs: the rows across it, how cold they are, and where each row's bytes will answer afterwards
    std::vector<FileGeo> geo((size_t) NCARD * (size_t) NL);
    for (int t = 0; t < NCARD; ++t)
        for (int l = 0; l < NL; ++l) geo[(size_t) t * (size_t) NL + (size_t) l] = file_geo(m, t, l);
    note_bank_layers(m);   // FNX_L4_BANK_FILL: which layers a bank can answer is decided once here, not once per row
    std::vector<size_t> exp_off(nidx, 0), exp_bytes(nidx, 0), need(nidx, 0);
    std::vector<double> cold(nidx, 0.0);
    std::vector<char> droppable(nidx, 0);
    // row_span() measured each card's slice for the bank maths; keep it, so pricing a row under two lanes cannot
    // drift from the bytes the demote will actually copy down.
    std::vector<size_t> row_gs(nidx * (size_t) NCARD, 0), row_ds(nidx * (size_t) NCARD, 0);
    std::vector<char> measurable(nidx, 0);
    long long resident_rows = 0, unmeasurable_rows = 0;
    for (size_t i = 0; i < nidx; ++i) {
        if (c.at[i] < 0) continue;
        ++resident_rows;
        cold[i] = (double) c.at[i];
        size_t off = 0, bytes = 0;
        size_t pre[NCARD], gs[NCARD], ds[NCARD];
        if (!row_span(m, c, i, off, bytes, pre, gs, ds)) {
            exp_off[i] = (size_t) c.at[i];
            exp_bytes[i] = 1;   // resident but unmeasurable: pin its bank rather than guess
            ++unmeasurable_rows;
            continue;
        }
        exp_off[i] = off;
        exp_bytes[i] = bytes;
        measurable[i] = 1;
        for (int t = 0; t < NCARD; ++t) {
            row_gs[i * (size_t) NCARD + (size_t) t] = gs[t];
            row_ds[i * (size_t) NCARD + (size_t) t] = ds[t];
        }
    }
    auto lane_of = [&](size_t i, bool file_lane) {
        const size_t base = i * (size_t) NCARD;
        return row_lane(m, geo, i, row_gs.data() + base, row_ds.data() + base, file_lane);
    };

    // what the last pricing decided, so a refusal can name the real reason instead of a shrug
    long long parked_rows = 0, clean_rows = 0;
    size_t park_total = 0, priced_bytes = 0;
    bool priced_file = false;
    auto price_rows = [&](bool file_lane) {
        parked_rows = clean_rows = 0;
        park_total = priced_bytes = 0;
        priced_file = file_lane;
        for (size_t i = 0; i < nidx; ++i) {
            droppable[i] = 0;
            need[i] = 0;
            if (!measurable[i]) continue;
            const Lane lane = lane_of(i, file_lane);
            droppable[i] = lane.droppable ? 1 : 0;
            need[i] = lane.blk_bytes;
            if (!lane.droppable) continue;
            priced_bytes += exp_bytes[i];
            if (lane.clean) {
                ++clean_rows;
                continue;
            }
            if (lane.blk_bytes) {
                ++parked_rows;
                park_total += lane.blk_bytes;
            }
        }
    };
    // which banks the last pricing left pinned, and how many could have gone
    auto bank_tally = [&]() {
        std::vector<char> pinned(s.banks.size(), 0);
        for (size_t i = 0; i < nidx; ++i) {
            if (!exp_bytes[i] || droppable[i]) continue;
            for (int b : banks_of(s.banks, exp_off[i], exp_bytes[i])) pinned[(size_t) b] = 1;
        }
        long long resident_banks = 0, pinned_banks = 0;
        for (const Bank& b : s.banks) {
            if (!b.resident) continue;
            ++resident_banks;
            if (pinned[(size_t) b.id]) ++pinned_banks;
        }
        return std::to_string(pinned_banks) + " of " + std::to_string(resident_banks) + " resident banks pinned by a row" +
               " with no L3 answer; rows: " + std::to_string(resident_rows) + " resident (" +
               std::to_string(unmeasurable_rows) + " unmeasurable), " + std::to_string(parked_rows) + " would park " +
               std::to_string(ceil_mib(park_total)) + " MiB of host RAM, " + std::to_string(clean_rows) +
               " clean to the original file, " + std::to_string(priced_bytes / MIB) + " MiB of rows priced" +
               (priced_file ? " with the L4 lane open" : " with the L4 lane shut") + "; MemAvailable " + std::to_string(mem_available_mib()) +
               " MiB against a floor of " + std::to_string(ram_floor_mib()) + " MiB";
    };

    // FNX_L2_BANK_CLASS: give every bank a name, so the room a classed demote takes back is chosen by what lives
    // there (design docs/step1_unified_128m_bank_design.md 2.2 / 2.3) instead of by whatever sits highest in the
    // arena. Off (the default) hands the pick a null class row: none of this is consulted, and the comparator that
    // has always run is the comparator that runs.
    const bool use_cls = bankcls::class_on();
    std::vector<unsigned char> cls, through;
    if (use_cls) {
        std::vector<unsigned char> crossed(s.banks.size(), 0);
        for (size_t i = 0; i < nidx; ++i) {
            if (!exp_bytes[i]) continue;
            for (int b : banks_of(s.banks, exp_off[i], exp_bytes[i])) crossed[(size_t) b] = 1;
        }
        // Step 1c is where an outsider gets to declare a bank as its own. Until then nothing is declared: a bank no
        // model row stands on is an empty seat, and every bank a model row stands on carries the model's own class.
        const long long hot = bankcls::hot_mib();
        size_t hot_banks = 0;
        if (hot > 0 && s.bank_bytes) hot_banks = (size_t) ((unsigned long long) hot * MIB / s.bank_bytes);
        cls.assign(s.banks.size(), (unsigned char) bankcls::Free);
        bankcls::assign(cls.data(), cls.size(), crossed.data(), nullptr, hot_banks);
        through.assign(s.banks.size(), 0);   // nothing has streamed past yet: the payload route (1c) will say so
        size_t seats = 0, hot_seats = 0, model_rows = 0;
        for (size_t b = 0; b < cls.size(); ++b) {
            if (cls[b] == bankcls::Free) ++seats;
            else if (cls[b] == bankcls::L2Hot) ++hot_seats;
            else if (cls[b] == bankcls::L2Cold) ++model_rows;
        }
        std::fprintf(stderr, "fnx: l2: banks class: %zu banks of %llu MiB, %zu empty seats first, %zu hot-band banks "
                             "held for %lld MiB, %zu overflow banks, one lease may take %d foreign banks, ask %lld MiB\n",
                     cls.size(), (unsigned long long) (s.bank_bytes / MIB), seats, hot_seats, hot, model_rows,
                     bankcls::foreign_max_banks(), ask);
        // The same row, remembered as a count for the status line. Remembered even when the demote goes on to refuse:
        // what the tier is made of stays true whatever the ask decided.
        s.cls_seen.reset();
        s.cls_seen.count_of(cls.data(), cls.size());
        s.cls_seen_valid = true;
        s.cls_hot_banks = hot_banks;
    }

    const long long floor_mib = ram_floor_mib();
    const long long avail = mem_available_mib();
    const size_t tail = table_tail_bytes(m);
    // The ask is an increment on what the tier already has; pick_banks() is told the absolute free level to reach.
    // Handing it the increment was the second half of this bug: on a tier that came with 1913 MiB free, an ask of
    // 2587 MiB (a 4500 MiB target) stopped the pick as soon as it had 674 MiB in hand - six banks, met_target false.
    const size_t target_bytes = (size_t) (all ? 0 : free_before + ask) * MIB;
    bool ram_blocked = false, anything_considered = false;
    Sel best;
    bool best_pf = false, best_credit = false, best_file = false, have_best = false;
    size_t best_room = 0;

    // Lanes, from the one that costs the answer nothing to the one that costs the answer something: price the rows
    // with the L4 lane shut first, so every missing copy is parked in host RAM and the row keeps answering exactly.
    // Only if no lane below that reaches the ask do the rows get priced again with the L4 lane open, where a row the
    // original file can rebuild costs no RAM at all. A run that has the RAM therefore never silently loses an expert.
    //
    // Inside one pricing there are four ways to make room, from the least helpful to the most: the banks alone, then
    // with the prompt path's streamed slots as well, then with the word tables' unlocked tail as well, then both. The
    // first that the host can carry AND that reaches the ask wins, so a demote that needs no favours never asks for
    // one. A pick that falls short is kept as a fallback and the search goes on: settling for the banks when the
    // streamed slots would have reached the ask is how a partial demote got reported as a finished one.
    // Phase O1 (1): WHOSE lane gets priced first. The order lives in the header (lane_probe_order), so the desk
    // test grades the same answer the card acts on. With the file lane shut there is one pricing to try, exactly as
    // every build before this one; with it open, a zero boot prices the clean lane FIRST, so a row the model's own
    // GGUF rebuilds is dropped with nothing malloced instead of buying a RAM duplicate of bytes the file answers a
    // moment later. classic keeps the park-first order byte for byte (clean_lane_first() defaults to FNX_ZERO_BOOT).
    int lane_order[2] = {0, 0};
    const int n_lane = lane_probe_order(allow_file_lane(), clean_lane_first(), lane_order);
    const bool clean_first = n_lane == 2 && lane_order[0] == 1;
    for (int li = 0; li < n_lane && !have_best; ++li) {
        const int file_lane = lane_order[li];
        price_rows(file_lane != 0);
        for (int pass = 0; pass < 4 && !have_best; ++pass) {
            const bool use_pf = (pass & 1) != 0, use_credit = (pass & 2) != 0;
            if (use_pf && !(allow_pf_bypass && pf::stream_slots_active())) continue;
            if (use_credit && !tail) continue;
            const size_t head = use_pf ? pf::ctx().env_bytes : 0;
            const size_t credit = use_credit ? tail : 0;
            const int steps = all ? 1 : GUARD_STEPS;
            for (int guard = 0; guard < steps && !have_best; ++guard) {
                const long long ask_try = ask > (long long) guard * s.bank_bytes / (long long) MIB ? ask - (long long) guard * s.bank_bytes / (long long) MIB : 0;
                const size_t w = all ? 0 : (size_t) (free_before + ask_try) * MIB;
                if (!all && !w) break;
                const Sel sel = pick_banks(s.banks, exp_off, exp_bytes, cold, droppable, w, (size_t) free_before * MIB + head,
                                           all, use_cls ? cls.data() : nullptr, use_cls ? through.data() : nullptr,
                                           use_cls ? bankcls::foreign_max_banks() : -1);
                // no bank to take: the streamed slots alone can still be the answer, and shrinking the ask will not
                // make a pinned bank let go, so that one is evaluated here and the walk stops either way.
                if (sel.banks.empty() && !use_pf) break;
                size_t need_total = 0;
                for (int e : sel.experts) need_total += need[(size_t) e];
                // never trade VRAM room for an OOM: the bytes the missing copies cost have to fit above the floor
                const bool fits = !need_total || avail < 0 || avail + (long long) (credit / MIB) - ceil_mib(need_total) >= floor_mib;
                if (!fits) {
                    ram_blocked = true;
                    continue;
                }
                const size_t room = head + sel.freed_bytes;
                const bool reaches = all || (size_t) free_before * MIB + room >= target_bytes;
                if (reaches || room > best_room) {
                    best = sel;
                    best_pf = use_pf;
                    best_credit = use_credit;
                    best_file = file_lane != 0;
                    best_room = room;
                    anything_considered = true;
                }
                if (reaches) {
                    have_best = true;
                    break;
                }
                if (sel.banks.empty()) continue;
            }
        }
    }
    if (!anything_considered || (best.banks.empty() && !best_pf)) {
        // Nothing moved. A full demote that finds every bank already down is done; a partial ask that freed nothing
        // is not - answering ok=true there is how a 4500 MiB request came back with 0 MiB and a smile.
        const bool idempotent = all;
        o.ok = o.met_target = idempotent;
        if (idempotent) {
            o.why = "every bank that may go is already in L3";
        } else {
            o.why = std::string(ram_blocked ? "host RAM will not take the bytes the cold banks hold: free host RAM, lower "
                                             "FNX_L2_DEMOTE_RAM_FLOOR_MIB, or leave FNX_L2_DEMOTE_ALLOW_FILE=1 (on) so the cold "
                                             "rows are dropped clean and read back from the original file"
                                            : "no bank may go: every cold bank is crossed by a row with no L3 answer") +
                    " (" + bank_tally() + ")";
        }
        s.last_demote_ms = o.took_ms = ms_since(t0);
        return o;
    }

    // hold the bytes that have nowhere else to answer before the bank goes: a plain pageable block, never page-locked,
    // because RLIMIT_MEMLOCK is already spent on the tables and this memory is only a lease
    std::vector<Victim> victims;
    bool alloc_failed = false;
    size_t walk_need = 0;   // what the walk has asked malloc for so far, so the refusal can name the real number
    long long clean_taken = 0;   // rows the demote dropped with nothing parked: they answer from the original file
    for (int i : best.experts) {
        Victim v;
        v.i = i;
        v.prev_at = c.at[(size_t) i];
        size_t pre[NCARD], gs[NCARD], ds[NCARD];
        size_t off = 0, bytes = 0;
        if (!row_span(m, c, (size_t) i, off, bytes, pre, gs, ds) || v.prev_at < 0) {
            alloc_failed = true;
            break;
        }
        v.off = off;
        v.bytes = bytes;
        const Lane lane = lane_of((size_t) i, best_file);
        for (int t = 0; t < NCARD; ++t) {
            const CardW& cw = m.cards[(size_t) t];
            v.miss[t] = !(i < cw.cpu_host_gu.size() && i < cw.cpu_host_dn.size() && cw.cpu_host_gu[i] != nullptr &&
                          cw.cpu_host_dn[i] != nullptr);
            v.row_pre[t] = pre[t];
            v.gs[t] = gs[t];
            v.ds[t] = ds[t];
            // The one-shot copy writes the whole arena row into one block, so a card's slice lives inside that block
            // where the arena keeps it. Left at 0, every card's host table pointed at card 0's slice and cards 1 and
            // 2 answered a demoted row with somebody else's expert. The packed walk below overwrites these.
            v.blk_of[t] = pre[t];
        }
        v.one_shot = lane.one_shot;
        v.need = lane.blk_bytes;
        if (lane.clean) ++clean_taken;
        walk_need += v.one_shot ? bytes : v.need;
        if (v.need) {
            const size_t blk = v.one_shot ? bytes : v.need;
            v.block = (char*) std::malloc(blk);
            if (!v.block) {
                alloc_failed = true;
                break;
            }
            // The span's size, kept so the release can say what it is letting go of: a one-shot lane's block is as
            // wide as the arena row it packed, which is wider than the bytes this lease counts against the RAM floor.
            v.blk_bytes = blk;
            // The allocator hands the same span back, so the probe has to stop calling it "already let go" the
            // moment it is live bytes again - an allocated source is a copy that is right to run.
            s.let_go.note_taken(v.block, blk);
        }
        victims.push_back(v);
    }
    auto drop_blocks = [&](std::vector<Victim>& vs) {
        for (Victim& v : vs)
            if (v.block) std::free(v.block);
        vs.clear();
    };
    if (alloc_failed) {
        drop_blocks(victims);
        o.why = "the host would not allocate " + std::to_string(ceil_mib(walk_need)) +
                " MiB or less to hold the demote's rows";
        s.last_demote_ms = o.took_ms = ms_since(t0);
        return o;
    }
    {
        OnDevice on_tier(c.dev);
        bool copy_ok = on_tier.ok;
        for (Victim& v : victims) {
            if (!v.block) continue;
            if (v.one_shot) {
                if (cudaMemcpy(v.block, c.arena + v.off, v.bytes, cudaMemcpyDeviceToHost) != cudaSuccess) copy_ok = false;
            } else {
                for (int t = 0; t < NCARD && copy_ok; ++t) {
                    if (!v.miss[t]) continue;
                    size_t at = 0;
                    for (int u = 0; u < t; ++u)
                        if (v.miss[u]) at += v.gs[u] + v.ds[u];
                    v.blk_of[t] = at;
                    if (cudaMemcpy(v.block + at, c.arena + v.off + v.row_pre[t], v.gs[t] + v.ds[t], cudaMemcpyDeviceToHost) != cudaSuccess)
                        copy_ok = false;
                }
            }
            if (!copy_ok) break;
        }
        if (!copy_ok) {
            drop_blocks(victims);
            o.why = "the card would not write the cold rows down to the host";
            s.last_demote_ms = o.took_ms = ms_since(t0);
            return o;
        }
    }
    // the word tables' unlocked tail, and only when the demote genuinely needs the room it buys
    if (best_credit) {
        size_t gave = 0;
        if (unlock_table_tails(m, gave)) {
            s.munlocked = true;
            s.munlock_bytes = gave;
        }
    }

    const std::vector<long long> before = c.at;
    std::vector<int> vids(victims.size());
    for (size_t k = 0; k < victims.size(); ++k) vids[k] = victims[k].i;
    std::string qwhy;
    const bool dec_on = dec::map(0) != nullptr;
    if (!quiesce(m, c, vids.data(), vids.size(), qwhy)) {
        drop_blocks(victims);
        o.why = qwhy;
        s.last_demote_ms = o.took_ms = ms_since(t0);
        return o;
    }
    // A quiesce is the quietest moment a lease has, so it is also where a block parked by an earlier round gets its
    // second answer. Nothing below depends on it: it only hands back spans nothing can read any more.
    collect_stray(s, &m, standstill_now());
    // a re-lay on another thread would have moved at[] while we were copying; the picks below are keyed to what we measured
    if (c.at != before) {
        if (dec_on) (void) dec::relayout();
        drop_blocks(victims);
        o.why = "the arena moved under the demote: nothing was taken";
        s.last_demote_ms = o.took_ms = ms_since(t0);
        return o;
    }

    // point the cards' host tables at the held bytes, then send the row out of the arena. at[] is what relayout reads,
    // so the maps follow in the same step and the very next token already answers from L3.
    for (Victim& v : victims) {
        for (int t = 0; t < NCARD; ++t) {
            if ((size_t) t >= m.cards.size()) break;
            CardW& cw = m.cards[(size_t) t];
            if ((size_t) v.i >= cw.cpu_host_gu.size() || (size_t) v.i >= cw.cpu_host_dn.size()) continue;
            v.was_gu[t] = cw.cpu_host_gu[(size_t) v.i];
            v.was_dn[t] = cw.cpu_host_dn[(size_t) v.i];
            // remember where the entry itself lives, so the block can be handed back later without a Model in hand
            v.slot_gu[t] = &cw.cpu_host_gu[(size_t) v.i];
            v.slot_dn[t] = &cw.cpu_host_dn[(size_t) v.i];
            if (!v.miss[t]) continue;
            if (v.block) {
                cw.cpu_host_gu[(size_t) v.i] = v.block + v.blk_of[t];
                cw.cpu_host_dn[(size_t) v.i] = v.block + v.blk_of[t] + v.gs[t];
            } else {
                cw.cpu_host_gu[(size_t) v.i] = nullptr;
                cw.cpu_host_dn[(size_t) v.i] = nullptr;
            }
            v.moved_ptr[t] = cw.cpu_host_gu[(size_t) v.i] != v.was_gu[t];
        }
        c.at[(size_t) v.i] = -1;
    }
    // The book, while this lease still knows every answer. One line per evacuated row, stamped with this lease's
    // generation: a row a newer lease already answered keeps its newer line (l2_evac_book.hpp:141), and a reader
    // never sees half of either. Sized here rather than at reserve(), because the book only ever exists for an arena
    // a demote has actually emptied - with the knob off it stays a null array, nothing is written, and nothing asks.
    // FNX_PF_DELTA_SWAP: the swap ledger is sized on the same day the book is, and by the same number. It keeps its
    // lines across a demote - what a row is made of is a property of the graduation, not of where the row happens to
    // be - so it is never cleared here, only sized. Off it is never even allocated.
    if (evac::pf_delta_swap()) {
        evac::Ledger& lg = evac::swap_ledger();
        if (lg.rows() != (int) c.at.size()) lg.reset_rows((int) c.at.size());
    }
    if (evac::book_on()) {
        evac::Book& bk = evac_book();
        if (bk.rows() != (int) c.at.size()) bk.reset_rows((int) c.at.size());
        ++evac_gen();
        for (const Victim& v : victims) {
            const evac::Entry e = evac_line(s, v);
            (void) bk.note(v.i, evac_gen(), e.home, e.off, e.bytes, e.src, e.bank);
        }
    }
    bool relayout_ok = true;
    if (dec::map(0) != nullptr) {
        relayout_ok = dec::relayout();
        if (!relayout_ok) {
            for (Victim& v : victims) {
                for (int t = 0; t < NCARD; ++t) {
                    if (!v.moved_ptr[t]) continue;
                    CardW& cw = m.cards[(size_t) t];
                    if ((size_t) v.i >= cw.cpu_host_gu.size()) continue;
                    cw.cpu_host_gu[(size_t) v.i] = v.was_gu[t];
                    cw.cpu_host_dn[(size_t) v.i] = v.was_dn[t];
                }
                c.at[(size_t) v.i] = v.prev_at;
            }
            (void) dec::relayout();
            // Nothing left the arena after all, so the lines written a moment ago describe something that did not
            // happen. A wrong line can only ever cost a wasted read-ahead, but a rollback is the cheap moment to fix it.
            if (evac::book_on()) {
                for (const Victim& v : victims) evac_book().clear(v.i);
            }
            drop_blocks(victims);
            o.why = "a pick map would not follow the demote";
            s.last_demote_ms = o.took_ms = ms_since(t0);
            return o;
        }
    }

    // the prompt path's streamed slots, when the ask needs them and the caller allowed it: the pass that follows runs
    // the ordinary 2080 Ti + host L3 prefill, exactly as it did before the tier ever streamed
    if (best_pf) {
        pf::free_stream_slots();
        s.pf_down = true;
        s.pf_bytes = pf::ctx().env_bytes;
    }

    size_t unmapped = 0;
    size_t unmap_count = 0;
    std::string unwhy;
    {
        OnDevice on_tier(c.dev);
        for (int id : best.banks) {
            Bank& b = s.banks[(size_t) id];
            if (!b.resident) continue;
            std::string one;
            if (!unmap_bank((char*) (s.va + b.off), b.bytes, one)) {
                unwhy = "the card would not take bank " + std::to_string(id) + " back (" + one + ")";
                break;
            }
            b.resident = false;
            unmapped += b.bytes;
            ++unmap_count;
        }
    }
    publish_ledger(s);   // whatever went back is unmapped from here on, for the traders that never take this lock
    publish_park(s);
    for (Victim& v : victims) s.ram_held += v.need;
    s.out.insert(s.out.end(), victims.begin(), victims.end());
    std::sort(s.out.begin(), s.out.end(), [](const Victim& a, const Victim& b) { return a.i < b.i; });
    recount_rows_out(m);
    clamp_demote_room(c, s.banks);

    const long long free_after = tier_free_mib(c.dev);
    o.free_after_mib = free_after;
    o.banks = (long long) unmap_count;
    o.experts = (long long) victims.size();
    o.freed_mib = (long long) (unmapped / MIB);
    o.ram_mib = (long long) ((s.ram_held + s.stray_held) / MIB);
    o.pf_bypassed = s.pf_down;
    o.met_target = all ? unmapped == best.freed_bytes : free_after >= free_before + ask;
    // a partial ask that brought no bank down is a refusal even when the streamed slots gave room: the caller wants
    // the arena smaller, and an ok here is how a 4500 MiB ask came back with 0 MiB of banks and a smile.
    o.ok = all || o.met_target || unmap_count > 0;
    if (!o.ok)
        o.why = std::string("no bank came down: ") + bank_tally() +
                (o.pf_bypassed ? "; only the prompt path's streamed slots gave room back" : "");
    if (!unwhy.empty()) o.why = unwhy;
    else if (best_pf && best_file && clean_taken && o.met_target)
        o.why = "the prompt path's streamed slots went with the cold banks, and " + std::to_string(clean_taken) +
                " rows with no host copy went clean to the original file" +
                (clean_first ? " (priced clean-first: FNX_L2_BANK_CLEAN_FIRST)" : "");
    else if (best_pf && o.met_target) o.why = "the prompt path's streamed slots went with the cold banks";
    else if (best_file && clean_taken)
        o.why = std::to_string(clean_taken) +
                " rows with no host copy were dropped clean: they read back from the model file when they fire or on promote" +
                (clean_first ? " (the file lane was priced first: FNX_L2_BANK_CLEAN_FIRST)" : "");
    else if (!relayout_ok) o.why = "a pick map would not follow the demote";
    // The banks that came down belong to whoever asked for room, as long as they said who they were. Recorded on
    // a partial hand-back too: six banks borrowed are six banks somebody has to bring back.
    note_tenant(s, tenant, o.banks, true);
    s.last_demote_ms = o.took_ms = ms_since(t0);
    return o;
}

// ------------------------------------------------------------------ take the room back when the borrower is done
//
// The mirror image, and the easier half: nothing has to be copied out, and the LLM is already answering from L1 + L3,
// so remapping a bank costs a fill and a re-lay. A row comes back only onto bytes that are (a) mapped again and (b)
// nobody else's - FNX_L2_DYN trades experts while a record sits out, and a row re-published onto claimed bytes would
// put two experts behind one weight. What the card will not give back stays down: a half-restored tier still runs the
// LLM, and the caller is told so it can try again.
Outcome promote(Model& m, long long restore_mib, bool all, bool empty_slots, const std::string& tenant) {
    const std::chrono::steady_clock::time_point t0 = std::chrono::steady_clock::now();
    Outcome o;
    // Take the traders' lease before the table lock and hold it for the whole hand-back: relay_picks() (FNX_L2_DYN=2)
    // and boundary() (FNX_L2_2Q) re-lay arena rows on their own schedule, and while banks are being unmapped they
    // must not read or publish a byte the driver has already taken back. The lease is two lock hand-offs plus a
    // flag, not a hold - a decode round that arrives mid-hand-back steps around the gate instead of queueing behind
    // gigabytes of D2H, which is what keeps the LLM answering. Order is always lease -> table, never table -> lease.
    const l2::BanksLease lease;
    G& s = g();
    std::lock_guard<std::mutex> guard(s.mu);
    if (!s.on || s.banks.empty()) {
        o.why = "FNX_L2_BANK_MIB is off: this arena is one allocation, so there is no bank to take back";
        return o;
    }
    l2::Ctx& c = ctx_mutable();
    if (!c.ok || c.arena == nullptr) {
        o.why = "the tier is not up";
        return o;
    }
    const size_t nidx = (size_t) NL * NEXP;
    if (c.at.size() != nidx) {
        o.why = "the arena's expert table is " + std::to_string(c.at.size()) + " entries, not " + std::to_string(nidx);
        return o;
    }
    o.free_before_mib = tier_free_mib(c.dev);

    std::vector<int> down;
    for (const Bank& b : s.banks)
        if (!b.resident) down.push_back(b.id);
    if (down.empty()) {
        o.ok = o.met_target = true;
        o.why = "the arena is already whole";
        o.free_after_mib = o.free_before_mib;
        s.last_promote_ms = o.took_ms = ms_since(t0);
        return o;
    }

    // bank 0 is the hottest ground the fill walked first, so a partial restore takes the low ids in order
    std::vector<int> want_banks;
    if (all || restore_mib <= 0) {
        want_banks = down;
    } else {
        size_t left = (size_t) restore_mib * MIB;
        for (int id : down) {
            want_banks.push_back(id);
            left = left > s.banks[(size_t) id].bytes ? left - s.banks[(size_t) id].bytes : 0;
            if (!left) break;
        }
    }

    std::vector<int> mapped;
    size_t mapped_bytes = 0;
    std::string map_why;
    {
        OnDevice on_tier(c.dev);
        for (int id : want_banks) {
            Bank& b = s.banks[(size_t) id];
            std::string one;
            if (!on_tier.ok || !map_bank(c.dev, (char*) (s.va + b.off), b.bytes, one)) {
                map_why = "the card would not give bank " + std::to_string(id) + " back (" + one + ")";
                break;
            }
            b.resident = true;
            mapped.push_back(id);
            mapped_bytes += b.bytes;
        }
    }
    publish_ledger(s);   // the seats are mapped before anybody is allowed to read or fill them
    publish_park(s);
    o.freed_mib = (long long) (mapped_bytes / MIB);
    if (mapped.empty()) {
        o.free_after_mib = tier_free_mib(c.dev);
        o.why = map_why.empty() ? "the card would not give any bank back (free " + std::to_string(o.free_after_mib) +
                                         " MiB): the LLM keeps running on L1 + L3, retry later"
                                : map_why + " (free " + std::to_string(o.free_after_mib) +
                                      " MiB): the LLM keeps running on L1 + L3, retry later";
        s.last_promote_ms = o.took_ms = ms_since(t0);
        return o;
    }

    // The rows go back onto fresh physical memory that holds whatever the card last did with it, so nothing may read
    // a bank before its rows are in it. Same standstill as the demote, with no victims to park.
    std::string qwhy;
    if (!quiesce(m, c, nullptr, 0, qwhy)) {
        OnDevice on_tier(c.dev);
        std::string ignored;
        for (int id : mapped) {
            if (unmap_bank((char*) (s.va + s.banks[(size_t) id].off), s.banks[(size_t) id].bytes, ignored))
                s.banks[(size_t) id].resident = false;
        }
        publish_ledger(s);
        publish_park(s);
        o.free_after_mib = tier_free_mib(c.dev);
        o.freed_mib = 0;
        o.why = qwhy + ": the banks went back to the card untouched";
        s.last_promote_ms = o.took_ms = ms_since(t0);
        return o;
    }
    // The same quiet moment as the demote's: a block an earlier release could not hand back is asked about again
    // here, before this promote touches a row of its own.
    collect_stray(s, &m, standstill_now());

    // -------------------------------------------------- the hand-back that writes nothing at all
    //
    // A borrower that finished while the card is still busy - one chapter's draw, one distill chunk - does not want
    // the arena's old occupants back: it wants the room. Writing the parked rows in is the only part of a promote
    // that costs seconds, so here the memory comes back alone. The banks go into the ledger mapped, every parked
    // row keeps its record and keeps answering from L3 (rows_out() does not move, so the prefill staging safety
    // valve stays shut and not one weight is lost), and the arena spans they own now name nobody: mapped, unheld,
    // and therefore the first place a point policy will put whatever is hot right now. q2::boundary() calls
    // banks::refill_parked() at its own standstills and fills these seats a bounded handful at a time, while the
    // LLM keeps answering from L1 + L2 + L3 on the rest.
    if (empty_slots) {
        if (s.pf_down) {
            if (pf::restore_stream_slots()) {
                s.pf_down = false;
                s.pf_bytes = 0;
            } else {
                o.why = "the prompt path's streamed slots are still out: the card will not give their memory back yet";
            }
        }
        recount_rows_out(m);
        clamp_demote_room(c, s.banks);
        o.banks = (long long) mapped.size();
        o.experts = 0;   // no weight moved: these are seats, not rows
        o.ram_mib = (long long) ((s.ram_held + s.stray_held) / MIB);
        o.pf_bypassed = s.pf_down;
        o.met_target = mapped.size() == want_banks.size();
        o.ok = o.met_target && !s.pf_down;
        o.free_after_mib = tier_free_mib(c.dev);
        if (o.ok && o.why.empty())
            o.why = "the banks came back as empty seats: " + std::to_string(mapped.size()) + " mapped, nothing " +
                    "written back, " + std::to_string(s.out.size()) + " rows still answering from L3 until the " +
                    "point policy fills them";
        else if (!o.met_target && o.why.empty())
            o.why = "the card gave back " + std::to_string(mapped.size()) + " of " +
                    std::to_string(want_banks.size()) + " banks (free " + std::to_string(o.free_after_mib) +
                    " MiB): retry when it is quieter";
        note_tenant(s, tenant, o.banks, false);   // seats that came home are no longer anybody's borrow
        s.last_promote_ms = o.took_ms = ms_since(t0);
        return o;
    }

    std::vector<FileGeo> geo((size_t) NCARD * (size_t) NL);
    for (int t = 0; t < NCARD; ++t)
        for (int l = 0; l < NL; ++l) geo[(size_t) t * (size_t) NL + (size_t) l] = file_geo(m, t, l);
    note_bank_layers(m);   // FNX_L4_BANK_FILL: which layers a bank can answer is decided once here, not once per row
    const std::vector<size_t> width = widths(m);

    // Before a single byte moves back in: every row this batch is about to copy gets the file span it owes read
    // ahead of it, in parallel, and only where the book says the file owes it. Under the same mutex, so no other
    // lease can evacuate a row mid-burst and leave the touch pointing at nothing.
    //
    // The burst and its guard are declared out here, not inside the book's block: the pages the read-ahead pulls in
    // are not free until this call's last copy is done with them, and promote() returns early in several places
    // below this point.
    Burst warm;
    const BurstGuard warm_guard{m, warm, "promote"};
    if (evac::book_on()) {
        const double burst_t0 = fnx::load_ms();
        std::vector<const Victim*> all;
        all.reserve(s.out.size());
        for (const Victim& v : s.out) all.push_back(&v);
        warm = burst_warm(all, all.size(), 0, geo);
        burst_note("promote", warm);
        fnx::load_phase("l2: promote: read ahead the rows only the file answers", burst_t0);
    }

    // One patient look at the standstill for the whole batch, taken before it: the drain for the host workers is
    // the one the promote has always paid, and it is paid once, not once per row. The prompt-pass half is re-asked
    // per block inside the release, because a pass can start while this batch is copying.
    const Standstill quiet = standstill_drained();
    long long restored = 0;
    bool copy_failed = false;
    // Where the bank ledger stood before this batch. A promote is one event, and its Gate C number is the whole
    // batch: the per-row line inside fill_row() is rate limited to one every five seconds, so a hand-back of a few
    // hundred rows that finishes in under one leaves only the reading taken on its first row in the log
    // (run/20261223-125426 printed "GGUF answered 2, refused no entry 1" for 127 and 254 restored rows). The line
    // below is this call's difference, printed once, and FNX_L4_BANK_FILL off never takes the reading or says it.
    const fnx::l4bank::Counts l4_base = fnx::l4bank::on() ? fnx::l4bank::snapshot() : fnx::l4bank::Counts{};
    std::vector<Victim> keep;
    keep.reserve(s.out.size());
    std::vector<Victim> home;   // rows back in the arena, whose held bytes can go once the workers let them
    for (Victim& v : s.out) {
        // a between-rounds trade gave this entry a row of its own while it sat out: the record is stale
        if (drop_stale(c, s, &m, v, quiet)) continue;
        const Fill f = fill_row(s, c, m, width, geo, v);
        if (f != FILL_LANDED) {
            // its bank is still down, its bytes were claimed, or a copy died: it answers from L3 a while longer
            keep.push_back(v);
            if (f == FILL_FAIL) copy_failed = true;
            continue;
        }
        ++restored;
        home.push_back(v);
    }
    fnx::l4bank::say_since("promote", l4_base);   // off: one test on the knob, and nothing printed

    bool relayout_ok = true;
    if (dec::map(0) != nullptr) {
        relayout_ok = dec::relayout();
        if (!relayout_ok) {
            for (const Victim& v : home) c.at[(size_t) v.i] = -1;   // un-publish what never made it onto a map
            (void) dec::relayout();
            for (Victim& v : home) keep.push_back(v);
            home.clear();
            restored = 0;
        }
    }

    release_held(s, &m, home, quiet);   // the rows are live again, so the host bytes held for them are surplus
    s.out = std::move(keep);
    recount_rows_out(m);

    if (s.pf_down) {
        if (pf::restore_stream_slots()) {
            s.pf_down = false;
            s.pf_bytes = 0;
        } else {
            o.why = "the prompt path's streamed slots are still out: the card will not give their memory back yet";
        }
    }
    // the word tables' unlocked tail goes back to the lockbox once nothing of this lease is pressing RAM any more
    if (s.munlocked && s.out.empty()) {
        m.lock_after_drop();
        s.munlocked = false;
        s.munlock_bytes = 0;
    }
    clamp_demote_room(c, s.banks);

    o.banks = (long long) mapped.size();
    o.experts = restored;
    o.ram_mib = (long long) ((s.ram_held + s.stray_held) / MIB);
    o.pf_bypassed = s.pf_down;
    o.met_target = mapped.size() == want_banks.size();
    o.ok = o.met_target && !copy_failed && relayout_ok && !s.pf_down;
    o.free_after_mib = tier_free_mib(c.dev);
    if (o.ok && o.why.empty()) o.why = "the arena is whole again";
    else if (!relayout_ok && o.why.empty()) o.why = "a pick map would not follow the promote: the rows stayed in L3";
    else if (!o.met_target && o.why.empty())
        o.why = "the card gave back " + std::to_string(mapped.size()) + " of " + std::to_string(want_banks.size()) +
                " banks (free " + std::to_string(o.free_after_mib) + " MiB): retry when it is quieter";
    note_tenant(s, tenant, o.banks, false);   // the arena is whole, or the borrower still holds what the card kept
    s.last_promote_ms = o.took_ms = ms_since(t0);
    return o;
}

// ------------------------------------------------------------------ filling the empty seats
//
// A promote in "empty" mode remaps banks without writing anybody into them: the arena memory is up, every entry it
// used to hold says -1, and nobody owns those spans. Something has to put rows back, and it must not be a second
// bulk promote - the whole reason the hand-back wrote nothing is that the borrower stopped for seconds, not minutes.
// So the fill runs where the tier already stands still: at a q2::boundary(), a bounded handful of rows per round,
// hottest entry first, each one the same copy and claim the promote does.
//
// The lock order is the reason this does not take a BanksLease. The caller is inside q2's own table mutex; a demote
// or a promote takes the lease first and only then that mutex, and taking the lease here would drain the very
// boundary that is holding it - lease -> table forever, never table -> lease. Every map and unmap of a bank happens
// under this mutex, so holding it is what actually stops a bank going out from under a copy; try_lock means a
// hand-over crossing us costs one boundary and nothing else, which is what lets a decode round call this at all.
long long refill_parked(Model& m, int max_rows, long long max_bytes) {
    G& s = g();
    // Stray blocks are collected here too, so a refill is not only a seat filler: with nothing left to fill but a
    // block waiting for a quiet boundary, the boundary still comes to look.
    if (!s.on || s.banks.empty() || (s.out.empty() && s.stray_blocks.empty())) return 0;
    if (max_rows <= 0 || max_bytes <= 0) return 0;
    const size_t row_cap = (size_t) max_rows;
    const size_t byte_cap = (size_t) max_bytes;   // bytes, not MiB: the caller already multiplied
    std::unique_lock<std::mutex> lk(s.mu, std::try_to_lock);
    if (!lk.owns_lock()) return 0;   // a demote or a promote is crossing: try again at the next standstill
    l2::Ctx& c = ctx_mutable();
    if (!c.ok || c.arena == nullptr) return 0;
    // This is the boundary a decode round calls, so it is where a block parked because a prompt pass was inside a
    // round comes back. No drain wait anywhere in this function: it runs between two tokens, and a block that is
    // not ready yet simply stays on the list until the next boundary.
    collect_stray(s, &m, standstill_now());

    const size_t n = s.out.size();
    // A row leaves this list for one of two reasons: its entry got a row of its own while it sat out (the record is
    // stale, and the held bytes went with it), or its bytes are back in the arena. Both are the same flag here.
    std::vector<char> gone(n, 0);
    std::vector<size_t> cand;
    cand.reserve(n);
    for (size_t k = 0; k < n; ++k) {
        if (drop_stale(c, s, &m, s.out[k], standstill_now())) {
            gone[k] = 1;
            continue;
        }
        cand.push_back(k);
    }
    if (cand.empty()) {
        recount_rows_out(m);
        return 0;
    }

    // Order the seats by how hot their entry is right now. The heat is an ordering hint, not a decision - what a row
    // may go back into is decided under this mutex, by fill_row(), which will not touch a span somebody claimed or a
    // bank that is still out. An entry with no heat (a tier that traded it away entirely) sorts last, and equal heat
    // breaks on the entry index so the same run always fills the same seats in the same order.
    std::sort(cand.begin(), cand.end(), [&](size_t a, size_t b) {
        const double ha = q2::heat_hint(s.out[a].i), hb = q2::heat_hint(s.out[b].i);
        if (ha != hb) {
            if (ha < 0.0) return false;
            if (hb < 0.0) return true;
            return ha > hb;
        }
        return s.out[a].i < s.out[b].i;
    });

    std::vector<FileGeo> geo((size_t) NCARD * (size_t) NL);
    for (int t = 0; t < NCARD; ++t)
        for (int l = 0; l < NL; ++l) geo[(size_t) t * (size_t) NL + (size_t) l] = file_geo(m, t, l);
    note_bank_layers(m);   // FNX_L4_BANK_FILL: which layers a bank can answer is decided once here, not once per row
    const std::vector<size_t> width = widths(m);

    // Same read-ahead, same rule, and the caller's own caps: a refill runs between two tokens, so it reads ahead no
    // more than this boundary can copy back in - and it names the hot seats first, exactly as the fill below does.
    // Declared out here for the same reason as the promote's: the copies that use these pages come after the block,
    // and the guard lets every way out of this function pay the cache back.
    Burst warm;
    const BurstGuard warm_guard{m, warm, "refill"};
    if (evac::book_on()) {
        const double burst_t0 = fnx::load_ms();
        std::vector<const Victim*> all;
        all.reserve(cand.size());
        for (size_t k : cand) all.push_back(&s.out[k]);
        warm = burst_warm(all, row_cap, (unsigned long long) byte_cap, geo);
        burst_note("refill", warm);
        fnx::load_phase("l2: refill: read ahead the rows only the file answers", burst_t0);
    }

    std::vector<Victim> home;
    size_t rows = 0, bytes = 0;
    for (size_t k : cand) {
        if (rows >= row_cap || bytes >= byte_cap) break;
        const Victim& v = s.out[k];
        if (bytes + v.bytes > byte_cap) continue;   // the cap is a cap, not a "one row anyway"
        const Fill f = fill_row(s, c, m, width, geo, s.out[k]);
        if (f != FILL_LANDED) continue;   // still no bank, someone claimed it, or a copy died: next boundary
        home.push_back(v);
        gone[k] = 1;
        ++rows;
        bytes += v.bytes;
    }
    if (home.empty()) {
        recount_rows_out(m);
        return 0;
    }

    // An empty seat was never in a pick map - an entry of -1 maps nowhere - so publishing a filled seat is one
    // relayout of the placement tables, exactly the one the promote does after a whole batch of rows.
    if (dec::map(0) != nullptr) {
        if (!dec::relayout()) {
            for (const Victim& v : home) c.at[(size_t) v.i] = -1;   // un-publish what never made it onto a map
            (void) dec::relayout();
            // The parked list never lost them, so the rows still answer from L3 and the next boundary tries again -
            // with the host blocks still held, which is the only reason a failed publish costs nothing at all.
            recount_rows_out(m);
            return 0;
        }
    }

    // The rows are live again, so the host bytes held for them are surplus - same rule, same helper, same moment as
    // the promote. Then the parked list loses them for good.
    release_held(s, &m, home, standstill_now());
    std::vector<Victim> left;
    left.reserve(n - home.size());
    for (size_t k = 0; k < n; ++k)
        if (!gone[k]) left.push_back(s.out[k]);
    s.out = std::move(left);
    recount_rows_out(m);
    return (long long) home.size();
}


// ------------------------------------------------------------------ Phase O1 (2): landing hot rows in seats that own nobody
//
// The half promote(mode="empty") always left unwired. A borrower takes banks, distills, and hands them back as
// seats: mapped arena memory that owns nobody. Since then only two things have ever filled one:
//
//   * banks::refill_parked(), which walks THIS lease's parked list -- right thing, and the priority, because a
//     parked row's host RAM is being paid for while it waits; and
//   * a point policy's trade, which charges the tier a victim: it moves somebody else's expert down into page-locked
//     RAM to make room for a newcomer (l2_offload.cu:2132 keeps the seat ahead of that trade, and stops there).
//
// So the arena tail the first fill never reached, and every span whose parked record went stale when a trade gave
// the entry a seat of its own (drop_stale()), sat empty while the tier kept paying victims for bytes it already had
// mapped. Phase O1 closes that: the hottest row that FITS walks in, evicting nothing and parking nothing, bounded
// per call, until the seats close by themselves. The ranking, the caps and the "smallest seat that fits" rule are
// plan_seat_fill()'s -- a pure function in l2_bank_pick.hpp the desk test calls directly, so the card and the CPU
// grade the same arithmetic.
//
// Two rules the arena itself imposes, both already written down in this file:
//   * the arena is device-only access (l2_banks.cu:167-190): a host memcpy into it faults, so every byte lands
//     through cudaMemcpy, exactly as the refill does;
//   * the lock order is BanksLease -> table mutex, never the reverse (l2_offload.cu:2229). A caller of this is
//     inside a standstill that may already hold the table's lock, so this takes the lease's own mutex with
//     try_lock and refuses while a demote or a promote is crossing -- the same shape refill_parked() has always
//     had. It also asks banks_lease_held() first: inside a lease the bank table is being rewritten under someone
//     else's feet, which is the moment seat_fill_may_run() says no (l2_naturalize.hpp:602-617 closes the native
//     bake the same way, so demote -> distill -> promote hands back a tier nobody wrote behind its back).
//
// The bytes come from the cheapest answer that holds, asked in the order the engine already ranks them:
//   1. a page-locked row the L3 pool is holding RIGHT NOW (the caller's SeatSupply) -- zero file reads, and a row
//      the pool pinned is a row a card already paid to cut;
//   2. otherwise the model's own file, or the cut bank made for it -- file_or_bank_into(), the same road refill
//      walks for a clean-dropped row, so no second read of anything the refill is already reading: a row that is in
//      the parked list is not a candidate here at all.
long long fill_seats(Model& m, const unsigned long long* heat, int max_rows, long long max_bytes,
                     const SeatSupply* supply, std::string& why) {
    G& s = g();
    if (!s.on || s.banks.empty()) return 0;   // no banked arena: this run never emptied a seat to fill
    if (max_rows <= 0 || max_bytes <= 0) return 0;
    if (l2::banks_lease_held()) {
        why = "a bank lease holds the tier: its hand-back owns these seats right now";
        return 0;
    }
    std::unique_lock<std::mutex> lk(s.mu, std::try_to_lock);
    if (!lk.owns_lock()) {
        why = "a demote or a promote is crossing: the seats are theirs until it ends";
        return 0;
    }
    if (!s.on || s.banks.empty()) return 0;
    l2::Ctx& c = ctx_mutable();
    if (!c.ok || c.arena == nullptr) return 0;
    const size_t nidx = (size_t) NL * NEXP;
    if (c.at.size() != nidx) return 0;

    // Who owns which bytes, from ONE walk: every seated row, and every span the parked list still owes itself. The
    // parked spans ride along because a refill is coming for them; a newcomer that lands on one would put two
    // experts behind one weight the moment that refill writes its row back.
    const std::vector<size_t> width = widths(m);
    std::vector<std::pair<size_t, size_t>> claimed;
    claimed.reserve(nidx / 4 + s.out.size() + 1);
    std::vector<char> parked(nidx, 0);
    for (size_t i = 0; i < nidx; ++i) {
        const long long o = c.at[i];
        if (o < 0) continue;
        const size_t l = i / (size_t) NEXP;
        const size_t w = l < width.size() ? width[l] : 0;
        if (w) claimed.push_back({(size_t) o, w});
    }
    for (const Victim& v : s.out) {
        if ((size_t) v.i < nidx) parked[(size_t) v.i] = 1;
        if (v.bytes) claimed.push_back({v.off, v.bytes});
    }

    std::vector<SeatFill> plan;
    plan_seat_fill(s.banks, claimed, c.at.data(), nidx, parked, width, NEXP, heat, max_rows, max_bytes, &plan);
    if (plan.empty()) return 0;

    std::vector<FileGeo> geo((size_t) NCARD * (size_t) NL);
    for (int t = 0; t < NCARD; ++t)
        for (int l = 0; l < NL; ++l) geo[(size_t) t * (size_t) NL + (size_t) l] = file_geo(m, t, l);
    note_bank_layers(m);   // FNX_L4_BANK_FILL: which layers a cut bank answers, decided once for the batch
    OnDevice on_tier(c.dev);
    if (!on_tier.ok) {
        why = "the tier's device is not current: the seat copies cannot run";
        return 0;
    }

    std::vector<size_t> landed;
    size_t rows = 0, bytes = 0;
    for (const SeatFill& f : plan) {
        size_t pre[NCARD], gs[NCARD], ds[NCARD], run = 0;
        // row_layout() is row_span()'s body without the at[] gate: an unseated row has no offset to read yet, and
        // the widths are the same measurement a demote prices with. run != need means the two rulers moved apart,
        // which is a reason to seat nothing rather than to guess.
        if (!row_layout(m, f.i, pre, gs, ds, run) || run != f.need) continue;
        if (!span_live(f.off, f.need) || !span_free(c, width, f.i, f.off, f.need)) continue;
        const int l = (int) (f.i / (size_t) NEXP);
        const int e = (int) (f.i % (size_t) NEXP);
        bool every_card = true;
        for (int t = 0; t < NCARD && every_card; ++t) {
            char* slice = c.arena + f.off + pre[t];
            const size_t whole = gs[t] + ds[t];
            bool landed_now = false;
            if (supply && supply->acquire) {
                size_t have = 0;
                const char* src = supply->acquire(supply->ctx, l, e, t, &have);
                if (src && have == whole)
                    landed_now = cudaMemcpy(slice, src, whole, cudaMemcpyHostToDevice) == cudaSuccess;
                if (supply->release) supply->release(supply->ctx, l, e, t, src);   // the pin is the pool's, not ours
            }
            if (!landed_now) landed_now = file_or_bank_into(m, geo, f.i, t, gs, ds, slice);
            if (!landed_now) every_card = false;
        }
        if (!every_card) continue;   // one card could not answer the row: leave the seat, and ask again next time
        c.at[f.i] = (long long) f.off;
        landed.push_back(f.i);
        ++rows;
        bytes += f.need;
    }
    if (landed.empty()) return 0;

    // An empty seat was never in a pick map -- an entry of -1 maps nowhere -- so publishing a filled seat is one
    // relayout, the same one refill_parked() and promote() do after a whole batch. A refused relayout takes every
    // claim back: the rows are simply not seated again, with nothing copied out of place.
    if (dec::map(0) != nullptr) {
        if (!dec::relayout()) {
            for (size_t i : landed) c.at[i] = -1;
            (void) dec::relayout();
            why = "a pick map would not follow the seat fill: the seats stay empty and the next boundary asks again";
            return 0;
        }
    }
    s.seat_fill_rows += (long long) rows;
    s.seat_fill_bytes += bytes;
    return (long long) rows;
}

}  // namespace banks
}  // namespace l2
}  // namespace fnx
