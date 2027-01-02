#include "model.hpp"
#include "card_check.hpp"
#include "dyn_draft.hpp"   // FNX_DYN_DRAFT: the draft head's re-chosen rows (dyn_draft_core.hpp decides them)
#include "env.hpp"
#include "expert_residency.hpp"
#include "expert_fill.hpp"
#include "l3_cow.hpp"   // FNX_L3_COW_MIB: a revised expert row, asked from the same three places
#include "l2_offload.hpp"
#include "load_trace.hpp"
#include "memlock.hpp"
#include "rope_gguf.hpp"
#include "zero_boot.hpp"   // FNX_ZERO_BOOT: empty seats, and the rows they answer from (one rule with engine.cu and kernels.cu)
#include "../../tpopt/tp_opt.hpp"

#include "store.hpp"
#if FNX_HIP
#include "hip/selftest_policy.hpp"
#include "selftest.hpp"
#endif

#include <cuda_runtime.h>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <sys/stat.h>
#else
#include <sys/mman.h>
#include <sys/stat.h>

#include <fcntl.h>
#include <unistd.h>
#endif

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <atomic>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <type_traits>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <thread>

namespace fnx {

static inline void advise_inner_pages(const char* ptr, size_t bytes, int advice) {
    if (!ptr || bytes < 4096) return;
    constexpr uintptr_t PG = 4096;
    const uintptr_t s = (reinterpret_cast<uintptr_t>(ptr) + PG - 1) & ~(PG - 1);
    const uintptr_t e = (reinterpret_cast<uintptr_t>(ptr) + bytes) & ~(PG - 1);
    if (e > s) madvise(reinterpret_cast<void*>(s), e - s, advice);
}


namespace {

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}

#if !FNX_HOSTRING && !defined(_WIN32)
// a card's PCI address in sysfs's spelling
std::string card_bdf(int dev) {
    char bus[32];
    ck(cudaDeviceGetPCIBusId(bus, sizeof bus, dev), "cudaDeviceGetPCIBusId");
    try {
        return sysfs_bdf(bus);
    } catch (const std::exception& e) {
        throw std::runtime_error("card " + std::to_string(dev) + ": " + e.what());
    }
}
// the ring stores straight into the next card's memory: with translated IOMMU domains every such write faults
// (dmesg: "DMAR: ... PTE Write access is not set") and the first window ends in a ring timeout that names nothing.
// Each card's IOMMU group must be identity (boot with iommu=pt); a card whose iommu_group link is absent has no IOMMU
// in the way. Only absent: a link that cannot be read or points nowhere (iommu_groups hidden from this process) is
// refused, as a translated domain behind it would look the same
void require_identity_iommu(int dev, const std::string& dir) {
    if (access(dir.c_str(), F_OK) != 0)
        throw std::runtime_error("card " + std::to_string(dev) + ": no " + dir + " to read its IOMMU group from");
    const std::string link = dir + "/iommu_group", path = link + "/type";
    struct stat st;
    if (lstat(link.c_str(), &st) != 0) {
        if (errno == ENOENT) return;
        throw std::runtime_error("card " + std::to_string(dev) + ": cannot read " + link + ": " + std::strerror(errno));
    }
    std::FILE* f = std::fopen(path.c_str(), "r");
    char type[64] = {0};
    if (!f || !std::fgets(type, sizeof type, f)) {
        if (f) std::fclose(f);
        throw std::runtime_error("card " + std::to_string(dev) + ": cannot read " + path);
    }
    std::fclose(f);
    std::string t(type);
    while (!t.empty() && (t.back() == '\n' || t.back() == ' ')) t.pop_back();
    if (t != "identity")
        throw std::runtime_error("card " + std::to_string(dev) + " is in an IOMMU group of type '" + t + "' (" + path +
                                 "): the ring's writes between cards need identity domains; boot with iommu=pt");
}
// the card's BAR1 from sysfs, held to its memory (require_bar1_covers)
void check_bar1(int dev, const std::string& bdf, const std::string& dir, const cudaDeviceProp& prop) {
    const std::string path = dir + "/resource";
    std::FILE* f = std::fopen(path.c_str(), "r");
    if (!f) throw std::runtime_error("card " + std::to_string(dev) + ": cannot open " + path + " to read its BAR1 from");
    std::string text;
    char buf[4096];
    for (size_t n; (n = std::fread(buf, 1, sizeof buf, f)) > 0;) text.append(buf, n);
    const bool bad = std::ferror(f);
    std::fclose(f);
    if (bad) throw std::runtime_error("card " + std::to_string(dev) + ": cannot read " + path);
    require_bar1_covers(dev, bdf, prop.name, bar1_bytes(text, path), prop.totalGlobalMem, NCARD);
}
#endif
// the Makefile passes the arch the kernels were compiled for (ARCH): a default here would let a card of another one
// run them through the driver's PTX compiler unchecked
#ifndef FNX_ARCH
#error "FNX_ARCH is unset: build through the Makefile (make ARCH=70 or 86)"
#endif
// The cards are checked before anything is placed on them (src/card_check.hpp has the rules): a card that fails one
// would otherwise take the whole load first and then fail far from the cause, an sm_70 build on 24 GB cards out of
// memory, a short BAR1 as a ring that never completes. The IOMMU check comes before BAR1's, as it is the one that
// refuses a card with no sysfs directory: BAR1's would only say it cannot open the file
void check_cards() {
    const bool skip_bar1 = env_flag("FNX_SKIP_BAR1_CHECK");
    if (skip_bar1) std::fprintf(stderr, "fnx: FNX_SKIP_BAR1_CHECK=1: the cards' BAR1 is not checked against their memory\n");
    for (int dev = 0; dev < NCARD; ++dev) {
        cudaDeviceProp prop;
        ck(cudaGetDeviceProperties(&prop, dev), "cudaGetDeviceProperties");
#if FNX_HIP
        // the code objects in the binary: gfx1201 (R9700, RX 9070; run), gfx1200 (RX 9060) and gfx1100..1103 (RDNA3; not run on a multi-card PC): the card's gfx name, not a
        // compute capability. Any other card would find no kernels
        {
            bool built = false;
            for (const char* a : {"gfx1201", "gfx1200", "gfx1100", "gfx1101", "gfx1102", "gfx1103"})
                if (std::strncmp(prop.gcnArchName, a, 7) == 0) built = true;
            if (!built)
                throw std::runtime_error("card " + std::to_string(dev) + " (" + prop.name + ") is " + prop.gcnArchName +
                                         " and this build has kernels for gfx1201, gfx1200 and gfx1100..gfx1103 only");
        }
        (void) FNX_ARCH;
#else
        require_card_arch(dev, prop.name, prop.major, prop.minor, FNX_ARCH);
#endif
#if FNX_HOSTRING
        (void) skip_bar1;   // no card writes into another: the identity-domain and BAR1 requirements do not apply
#else
        const std::string bdf = card_bdf(dev), dir = "/sys/bus/pci/devices/" + bdf;
        require_identity_iommu(dev, dir);
        if (!skip_bar1) check_bar1(dev, bdf, dir, prop);
#endif
    }
#if FNX_HIP
    // a card Strata has not run the split on (anything but gfx1201): say so once, then check its kernels against a scalar reference before the model is loaded (hip/selftest_policy.hpp)
    {
        cudaDeviceProp prop;
        ck(cudaGetDeviceProperties(&prop, 0), "cudaGetDeviceProperties");
        const SelftestDecision d = selftest_decide(prop.gcnArchName, std::getenv("FNX_SELFTEST"), std::getenv("FNX_SELFTEST_FAIL"), [&](std::string& covered) {
            for (int dev = 0; dev < NCARD; ++dev) {
                std::string c;
                const std::string bad = selftest_card(dev, c);
                if (!bad.empty()) return "card " + std::to_string(dev) + ": " + bad;
                covered += (covered.empty() ? "" : "; ") + c;
            }
            return std::string();
        });
        for (const std::string& line : d.lines) std::fprintf(stderr, "fnx: %s\n", line.c_str());
        if (!d.ok) throw std::runtime_error("the kernel self-test failed on " + std::string(prop.gcnArchName).substr(0, std::string(prop.gcnArchName).find(':')) + ", the split engine does not run on this card");
    }
#endif
}

float f16_to_f32(uint16_t h) {
    const uint32_t s = (h >> 15) & 1, e = (h >> 10) & 31, m = h & 1023;
    uint32_t u;
    if (e == 0) {
        if (m == 0) u = s << 31;
        else {
            int ee = 0;
            uint32_t mm = m;
            while (!(mm & 1024)) { mm <<= 1; --ee; }
            u = (s << 31) | ((uint32_t) (ee + 127 - 14) << 23) | ((mm & 1023) << 13);
        }
    } else if (e == 31) u = (s << 31) | 0x7f800000u | (m << 13);
    else u = (s << 31) | ((e + 112) << 23) | (m << 13);
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

uint16_t f32_to_f16(float x) {
    uint32_t u;
    std::memcpy(&u, &x, 4);
    const uint32_t s = (u >> 16) & 0x8000u;
    const int e = (int) ((u >> 23) & 0xff) - 127 + 15;
    uint32_t m = u & 0x7fffffu;
    if (e <= 0) {   // subnormal or zero in f16
        if (e < -10) return (uint16_t) s;
        m |= 0x800000u;
        const int shift = 14 - e;
        uint32_t h = m >> shift;
        if ((m >> (shift - 1)) & 1u && ((m & ((1u << (shift - 1)) - 1)) || (h & 1u))) ++h;
        return (uint16_t) (s | h);
    }
    if (e >= 31) return (uint16_t) (s | 0x7c00u);
    uint32_t h = ((uint32_t) e << 10) | (m >> 13);
    if ((m >> 12) & 1u && ((m & 0xfffu) || (h & 1u))) ++h;   // nearest, ties to even
    return (uint16_t) (s | h);
}

uint16_t f32_to_bf16(float x) {
    uint32_t u;
    std::memcpy(&u, &x, 4);
    return (uint16_t) ((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}

// an F32 tensor's first n values, read on the host
const float* f32_data(const Tensor& t, size_t n) {
    if (t.type != T_F32) throw std::runtime_error(t.name + " is not F32");
    if (t.nbytes < n * sizeof(float)) throw std::runtime_error(t.name + " holds fewer than " + std::to_string(n) + " values");
    return (const float*) t.data;
}

// FNX_MLOCK_AFTER_DROP's credit in GiB (docs/m3_plan.md sec.3): the host RAM the expert tier is expected to hand back
// after the load, so the table lock and the load's RAM check can keep those bytes in mind and spend them once they
// are really free. It is the operator's number, not a measurement, and it counts only with the whole chain switched
// on: the knob itself, FNX_L2_DROP_HOST at 1 or 2, and a tier card asked for. With the knob off - the default - this
// reads one variable and returns 0, so the lock and the check say exactly what they used to.
double drop_credit_gib() {
    // FNX_ZERO_BOOT: the tier comes up with no page-locked expert copy at all, so drop_host has nothing to hand back
    // and this credit would be a promise the load never collects: the tables would hold back 5 GiB of the memory-lock
    // account for RAM that is already free, and Model::lock_after_drop() would be left waiting for a hand-back that
    // does not come. Answering 0 here is also what makes the first lock take the whole allowance at once, which is
    // what a zero boot wants. Off, the line below is the first word and the number is what it always was.
    if (fnx::zero_boot()) return 0.0;
    if (env_int("FNX_MLOCK_AFTER_DROP", 0) != 1) return 0.0;
    const long long how = env_int("FNX_L2_DROP_HOST", 0);
    if (how != 1 && how != 2) return 0.0;
    if (l2::requested_device() < 0) return 0.0;
    return tpopt::env_num("FNX_MLOCK_CREDIT_GIB", 5.0);
}

// FNX_TABLE_PREFAULT (design step6 3.4-2): whether the start also *reads* the part of a word table the lock account
// could not lock. 1, the default, is what this engine has done since the first 27b run: 16 threads touch one byte of
// every page (src/memlock.hpp:211-214), so a 27.5 GiB PLE table is fully faulted before the first token. On a 16 GB class
// box that read-in is the pressure itself -- the pages are clean file pages the kernel can take back, but taking them
// back is exactly what the next gathered row pays for, and the cgroup charges them while they are there. 0 leaves the
// bytes past the locked prefix to demand paging: the lock the account allowed is still taken, and a row the host
// gathers that is not resident costs one read of the model file.
static bool table_prefault() {
    return env_int("FNX_TABLE_PREFAULT", 1) != 0;
}

// What the "It runs as usual." sentence says when the read-in was declined (src/memlock.hpp's standing sentence
// promises it, so the promise has to change with the choice).
static const char* const kDemandPagingTail =
    "Its rows are left to demand paging (FNX_TABLE_PREFAULT=0): a row the host gathers that is not in memory costs "
    "one read of the model file, and only if the PC runs short of memory can long prompts slow down.";

// The host-read tables locked in RAM as far as this machine lets the engine (memlock.hpp): the memory-lock limit raised as far as the hard limit allows, the free RAM
// respected, the parts locked in the order given, the rest read into memory by the same 16 threads. Never a failed start because of the lock. Returns the one log
// line (empty when everything is locked); it is printed here too.
//
// hold_back spends nothing of itself: it is the part of the memory-lock account FNX_MLOCK_AFTER_DROP keeps free on
// purpose, so these pages stay reclaimable while the pinned expert copies are still up; Model::lock_after_drop()
// takes it back once the tier has handed those copies back. done, when a caller hands one over, keeps what was asked
// for and how far the lock got, which is all that tail needs. Both default to the way it was before.
std::string lock_tables(const std::vector<const Tensor*>& ts, uint64_t hold_back = 0,
                        std::vector<Model::TableLock>* done = nullptr, bool read_in = true,
                        const std::vector<uint64_t>* floors = nullptr) {
    std::vector<LockPart> parts;
    uint64_t want = 0;
    for (size_t k = 0; k < ts.size(); ++k) {
        const Tensor* t = ts[k];
        LockPart p;
        p.name = t->name.c_str();
        p.data = t->data;
        p.nbytes = t->nbytes;
        // Step 8z generalized M2: the part's floor, when the caller named one. Without it plan_lock() is the prefix
        // split every build until now ran (memlock.hpp:161-177), which is the whole point of the parameter existing.
        if (floors != nullptr && k < floors->size()) p.floor_bytes = (size_t) (*floors)[k];
        parts.push_back(p);
        want += lock_page_ceil(t->nbytes) + kLockPage;
    }
    LockEnv env = read_lock_env(want);
    std::string why;
    // only the lock account is cut; the free-RAM bound is the machine's to hand out, not ours to spend twice. An
    // account with no limit, or one already below what to hold back, leaves the lock and the line as they were.
    if (hold_back > 0 && env.limit != UINT64_MAX && env.limit > hold_back) {
        env.limit -= hold_back;
        why = "holding back " + size_text((double) hold_back) +
              " of what this account may lock for the copy the expert tier hands back after the load";
    }
    const LockOutcome out = lock_parts(parts, env, default_mlock, read_in);
    if (done != nullptr) {
        done->clear();
        for (const LockPart& p : parts) done->push_back({p.name, p.data, p.nbytes, p.locked});
    }
    const std::string line = lock_line(parts, out, why.c_str(), read_in ? "" : kDemandPagingTail);
    if (!line.empty()) std::fprintf(stderr, "%s\n", line.c_str());
    return line;
}

// FNX_MLOCK_ORDER (M2, design revision 2.4): which table the budget's prefix rule feeds first. The default is the
// order this file's own note measured (PLE first: about 24 scattered rows of it a token against one row of the token
// embedding, and 2,996 tokens/s against 160 with only the token embedding locked), so nothing moves unless somebody
// asks. A name this loader cannot read stops the start-up naming the variable and the value, the way every other
// string knob does (engine.cu's FNX_ST2_PRIO); it is not silently a default, because the order is exactly the kind
// of number an operator turns when the first one was wrong.
static bool mlock_order_tok_first() {
    const char* v = std::getenv("FNX_MLOCK_ORDER");
    if (v == nullptr || *v == '\0') return false;
    char name[24];
    size_t n = 0;
    for (; v[n] != '\0' && n + 1 < sizeof(name); ++n)
        name[n] = (v[n] >= 'A' && v[n] <= 'Z') ? (char) (v[n] - 'A') : v[n];
    name[n] = '\0';
    if (std::strcmp(name, "ple,tok") == 0) return false;
    if (std::strcmp(name, "tok,ple") == 0) return true;
    throw std::runtime_error(std::string("FNX_MLOCK_ORDER: '") + v + "' is not ple,tok or tok,ple");
}

// FNX_MLOCK_TOK_MIN_MIB (M2): the slice of token_embd.weight a run keeps whatever the budget is, in MiB. Unset, empty
// or "auto" means min(the table itself, 1 GiB) -- the floor fnx::mem::tok_floor_bytes() is unit-tested for, and on
// this build the table (322.1 MiB of IQ4_XS) is under the 1 GiB ceiling, so the floor is the table: the whole of the
// one row a token costs, for the price of 1.2% of the pair. 0 turns the floor off and the split is the old one. A
// value that is not a number is the same answer as the floor being where the arithmetic put it: the default, never a
// guess. tp_opt.hpp:102-107's account calls this "auto" too: a number the box answers, not one a README guessed.
static uint64_t mlock_tok_floor_bytes(const Tensor& t) {
    const char* v = std::getenv("FNX_MLOCK_TOK_MIN_MIB");
    if (v == nullptr || *v == '\0' || fnx::mem::plan_word_is_auto(v)) return fnx::mem::tok_floor_bytes((uint64_t) t.nbytes);
    char* end = nullptr;
    const unsigned long long mib = std::strtoull(v, &end, 10);
    if (end == v) return fnx::mem::tok_floor_bytes((uint64_t) t.nbytes);
    return mib * 1024ull * 1024ull;
}

// the stager's groups for load_card: group l every tensor of layer l, group NL the output head's. The head is read
// through the page cache: the draft layer (Mtp) takes its rows of output.weight from the mapping after the load
std::vector<Stager::Group> stage_groups(const Gguf& g) {
#if FNX_27B
    // and group NL + 1 the draft layer, blk.NL (Flash-Next's comes from separate files, Mtp)
    std::vector<Stager::Group> gs(NL + 2);
    for (const auto& kv : g.tensors()) {
        int l = -1, n = 0;
        if (std::sscanf(kv.first.c_str(), "blk.%d.%n", &l, &n) == 1 && n > 0 && l >= 0 && l <= NL)
            gs[(size_t) (l < NL ? l : NL + 1)].names.push_back(kv.first);
    }
    gs[NL].names = {"output_norm.weight", "output.weight"};
#else
    std::vector<Stager::Group> gs(NL + 1);
    for (const auto& kv : g.tensors()) {
        int l = -1, n = 0;
        if (std::sscanf(kv.first.c_str(), "blk.%d.%n", &l, &n) == 1 && n > 0 && l >= 0 && l < NL) gs[(size_t) l].names.push_back(kv.first);
    }
    gs[NL].names = {"output_hc_norm.weight", "output_hc_down.weight", "output_hc_up.weight", "output.weight"};
#endif
    gs[NL].cached = true;
    return gs;
}

// the column slicers take block indices that the callers count in 32-value blocks (ff0 / 32, HS / 32, HD / 32)
TypeInfo block32(const Tensor& t) {
    const TypeInfo ti = type_info(t.type);
    if (ti.block != 32) throw std::runtime_error(t.name + ": sliced by columns, which needs 32-value blocks, not " + std::to_string(ti.block));
    return ti;
}

struct Up {
    CardW& c;
    Store* store = nullptr;               // the lab's holder: the shared memory instead of cudaMalloc / cudaHostAlloc
    std::vector<void*>* track = nullptr;  // a worker placing its experts: what it allocates (Model::free_experts)
    template <typename T> T* put(const void* host, size_t bytes) {
        void* d = nullptr;
        if (store) d = store->dev(c.dev, bytes);
        else ck(cudaMalloc(&d, bytes), "cudaMalloc");
        if (track) track->push_back(d);
        ck(cudaMemcpy(d, host, bytes, cudaMemcpyDefault), "upload");
        c.bytes += bytes;
        return (T*) d;
    }
    // a norm as the window reads it: exactly n floats. A tensor of another width would feed garbage rows silently;
    // the whole tensor must match, so extra rows fail too (the window never reads them)
    float* f32(const Tensor& t, size_t n) {
        if (t.type != T_F32) throw std::runtime_error(t.name + " is not F32");
        if (t.nbytes != n * 4)
            throw std::runtime_error(t.name + " holds " + std::to_string(t.nbytes / 4) + " floats, not the " + std::to_string(n) +
                                     " the window reads it at");
        return put<float>(t.data, t.nbytes);
    }
    // where a tensor's routed experts are assembled: with an ExpertCache (host_of) their mapped page-locked host copy,
    // else tmp
    uint8_t* expert_buf(size_t bytes, const char** host_of, std::vector<uint8_t>& tmp) {
        if (!host_of) {
            tmp.resize(bytes);
            return tmp.data();
        }
        void* hp = nullptr;
        const double t_pin = fnx::load_ms();
        const cudaError_t err = store ? (hp = store->host(c.dev, bytes), cudaSuccess) : cudaHostAlloc(&hp, bytes, cudaHostAllocMapped);
        fnx::load_add("model: expert_buf cudaHostAlloc (the path with no residency plan)", fnx::load_ms() - t_pin, (long long) bytes);
        if (err != cudaSuccess)
            throw std::runtime_error("place: " + std::to_string(bytes >> 20) + " MiB of page-locked host memory for experts: " +
                                     cudaGetErrorString(err));
        c.host_bytes += bytes;
        return (uint8_t*) hp;
    }
    // routed experts (h from expert_buf: every expert's matrix, stride bytes apart): to VRAM at p, or with an
    // ExpertCache each one's address in host_of (the layer's row of the card's host addresses)
    void place(DW& w, const uint8_t* h, size_t bytes, size_t stride, const char** host_of) {
        if (!host_of) {
            w.p = put<uint8_t>(h, bytes);
            return;
        }
        void* dp = nullptr;
        if (store) dp = (void*) h;   // the shared host memory has one address for the CPU and the cards
        else ck(cudaHostGetDevicePointer(&dp, (void*) h, 0), "place: mapped pointer");
        for (size_t e = 0; e < bytes / stride; ++e) host_of[e] = (const char*) dp + e * stride;
    }
    // the card's ExpertCache: a slot for each resident expert (res) in its size's pool, filled from its host copy; the
    // layers' tables. With arena_score (FNX_ARENA) the largest pool's slots go coldest first and are neither allocated
    // nor filled here: the engine puts them in its arena (Engine::arena_fill); until then its experts point at RAM
    void expert_cache(const std::vector<std::vector<char>>& res, const std::vector<const char*>& hgu, const std::vector<const char*>& hdn,
                      const std::vector<double>* arena_score) {
        ExpertCache& ec = c.ec;
        const char* sw_env = std::getenv("FNX_SWAP_SLOTS");
        const int swap_slots = sw_env ? std::max(0, std::atoi(sw_env)) : 64;
        const bool zb = fnx::zero_boot();
        std::vector<std::pair<size_t, size_t>> sizes;
        for (int l = 0; l < NL; ++l) {
            const LayerW& L = c.L[(size_t) l];
            if (L.gu_e_stride % 16 || L.down_e_stride % 16) throw std::runtime_error("expert cache: expert strides not in 16-byte units");
            const std::pair<size_t, size_t> s{L.gu_e_stride, L.down_e_stride};
            auto it = std::find(sizes.begin(), sizes.end(), s);
            if (it == sizes.end()) {
                if (sizes.size() == EC_POOLS) throw std::runtime_error("expert cache: more than " + std::to_string(EC_POOLS) + " expert sizes");
                sizes.push_back(s);
                it = sizes.end() - 1;
            }
            ec.pool_of[l] = (int) (it - sizes.begin());
        }
        ec.n_pools = (int) sizes.size();
        if (arena_score) {
            size_t most = 0;
            for (int p = 0; p < ec.n_pools; ++p) {
                size_t b = 0;
                for (int l = 0; l < NL; ++l) b += ec.pool_of[l] == p ? (size_t) NEXP * (sizes[(size_t) p].first + sizes[(size_t) p].second) : 0;
                if (b > most) most = b, ec.arena_pool = p;
            }
        }
        std::vector<int> owner, slot_of((size_t) NL * NEXP, -1);
        // Which slot number each expert's seat carries. Under a zero boot the owner column answers empty for every
        // seat, so this is the only way back from an expert to the row its bytes will land in; off, it records the
        // number slot_of already carries and nothing reads it. The arena's cold-first pass below rewrites slot_of and
        // is skipped by a zero boot, so the two of them cannot disagree about a seat number.
        std::vector<int> seat_of((size_t) NL * NEXP, -1);
        int immortal[EC_POOLS] = {};
        for (int p = 0; p < ec.n_pools; ++p) {
            ec.s0[p] = (int) owner.size();
            for (int l = 0; l < NL; ++l)
                if (ec.pool_of[l] == p)
                    for (int e = 0; e < NEXP; ++e)
                        if (res[(size_t) l][(size_t) e]) {
                            seat_of[(size_t) l * NEXP + e] = (int) owner.size();
                            owner.push_back(fnx::seat::owner_of(zb, l * NEXP + e));
                        }
            if (p == ec.arena_pool && !zb)
                std::stable_sort(owner.begin() + ec.s0[p], owner.end(),
                                 [&](int a, int b) { return (*arena_score)[(size_t) a] < (*arena_score)[(size_t) b]; });
            // A seat whose owner is empty has no expert to point at: writing slot_of at -1 is a heap fault, and an
            // expert with no seat is exactly what the plan expects to fill first (moe.cuh scores an empty seat below
            // any freq). Off, every seat names an expert and this is the loop it has always been.
            if (!zb)
                for (int s = ec.s0[p]; s < (int) owner.size(); ++s) slot_of[(size_t) owner[(size_t) s]] = s;
            ec.n[p] = (int) owner.size() - ec.s0[p];
            if (ec.n[p] < EXPERT_WINDOW_SLOTS)
                throw std::runtime_error("expert cache: pool " + std::to_string(p) + " has " + std::to_string(ec.n[p]) + " slots, a window needs " +
                                         std::to_string(EXPERT_WINDOW_SLOTS) + " (fewer experts in RAM)");
            ec.dn_off[p] = sizes[(size_t) p].first;
            ec.slot_bytes[p] = sizes[(size_t) p].first + sizes[(size_t) p].second;
            if (p == ec.arena_pool) {
                // the arena pool's VRAM is the engine's to allocate, not this loader's: zero it here if it is already there
                if (zb && ec.pool[p]) ck(cudaMemset(ec.pool[p], 0, (size_t) ec.n[p] * ec.slot_bytes[p]), "expert cache: empty seats read zero");
                continue;
            }
            if (!ec.pool[p]) {
                ck(cudaMalloc(&ec.pool[p], (size_t) ec.n[p] * ec.slot_bytes[p]), "expert cache: slots");
                if (track) track->push_back(ec.pool[p]);
                c.bytes += (size_t) ec.n[p] * ec.slot_bytes[p];
            }
            // A seat nobody has filled still gets read: the decode GEMM follows the published pointer with no null test
            // at all (moe_w.cuh:9). So the row behind an empty seat is zeroed -- it adds nothing to the sum the layer
            // is building -- and the cudaMalloc stays exactly the cudaMalloc it was: same size, same order, same
            // address. A captured graph baked the address of the tables and of these pools, not the bytes inside them,
            // which is the whole reason a zero boot cuts the bytes and keeps every allocation the load has always made.
            if (zb) ck(cudaMemset(ec.pool[p], 0, (size_t) ec.n[p] * ec.slot_bytes[p]), "expert cache: empty seats read zero");
            if (!arena_score && ec.n[p] > swap_slots) {
                immortal[p] = ec.n[p] - swap_slots;
            }
        }
        ec.n_slots = (int) owner.size();
        ec.arena_full = arena_score && ec.n_slots == NL * NEXP;
        std::vector<const char*> epg(hgu), epd(hdn);
        for (int s = 0; s < ec.n_slots; ++s) {
            // A zero boot names no expert in any seat, so there is nothing to fill and nothing to publish from here;
            // the rows every expert answers with come from the pool geometry just below instead.
            if (zb) break;
            const int i = owner[(size_t) s], p = ec.pool_of[i / NEXP];
            if (p == ec.arena_pool) continue;
            const LayerW& L = c.L[(size_t) (i / NEXP)];
            char* at = ec.pool[p] + (size_t) (s - ec.s0[p]) * ec.slot_bytes[p];
            if (hgu[(size_t) i] != at) {
                ck(cudaMemcpy(at, hgu[(size_t) i], L.gu_e_stride, cudaMemcpyDefault), "expert cache: fill");
                ck(cudaMemcpy(at + ec.dn_off[p], hdn[(size_t) i], L.down_e_stride, cudaMemcpyDefault), "expert cache: fill");
            }
            epg[(size_t) i] = at;
            epd[(size_t) i] = at + ec.dn_off[p];
        }
        if (zb) {
            // Every expert of a pool answers with a row of that same pool, and that row is zeroed. An expert with a
            // seat answers with its own seat -- the number the residency plan sized, and the row the plan's own copy
            // fills the moment its bytes arrive. An expert with no seat of its own shares the pool's rows round robin:
            // it is absent either way, it needs no row of its own to be answered safely, and it takes a row of its own
            // as soon as the plan gives it a seat. A null here would be the GEMM reading address zero, so this loop is
            // the one place that decides whether such a thing can happen at all.
            for (int l = 0; l < NL; ++l) {
                const int p = ec.pool_of[l];
                if (p == ec.arena_pool || ec.n[p] <= 0 || !ec.pool[p]) continue;
                for (int e = 0; e < NEXP; ++e) {
                    const size_t i = (size_t) l * NEXP + (size_t) e;
                    const int s = fnx::seat::row_of(seat_of[i], ec.s0[p], ec.n[p], e);
                    char* at = ec.pool[p] + (size_t) (s - ec.s0[p]) * ec.slot_bytes[p];
                    epg[i] = at;
                    epd[i] = at + ec.dn_off[p];
                }
            }
            size_t nulls = 0;
            for (size_t i = 0; i < epg.size(); ++i)
                if (epg[i] == nullptr || epd[i] == nullptr) ++nulls;
            if (nulls)
                std::fprintf(stderr, "fnx: card %d zero boot: %zu of %zu expert rows answer with no address, the arena pool places its own\n",
                             c.dev, nulls, epg.size());
        }
        ec.ep_gu = put<const char*>(epg.data(), epg.size() * sizeof(char*));
        ec.ep_dn = put<const char*>(epd.data(), epd.size() * sizeof(char*));
        ec.host_gu = put<const char*>(hgu.data(), hgu.size() * sizeof(char*));
        ec.host_dn = put<const char*>(hdn.data(), hdn.size() * sizeof(char*));
        c.ec_host_gu = hgu;
        c.ec_host_dn = hdn;
        std::vector<int> slot_and_freq(slot_of.size() * 2, 0);
        std::copy(slot_of.begin(), slot_of.end(), slot_and_freq.begin());
        for (size_t idx = 0; idx < slot_of.size(); ++idx) {
            if (slot_of[idx] >= 0) slot_and_freq[slot_of.size() + idx] = 192;
        }
        ec.slot_of = put<int>(slot_and_freq.data(), slot_and_freq.size() * sizeof(int));
        c.ec_owner0 = owner;
        c.ec_slot0 = slot_of;
        // the seat numbers themselves, which a zero boot's empty owner column would otherwise lose: the arena's own
        // fill (Engine::arena_fill) publishes an absent expert at its seat's row and has no other way back to it
        c.ec_seat0 = seat_of;
        ec.owner = put<int>(owner.data(), owner.size() * sizeof(int));
        const std::vector<unsigned char> ref((size_t) ec.n_slots, 0);
        ec.ref = put<unsigned char>(ref.data(), ref.size());
        int hand_init[EC_POOLS] = {};
        for (int p = 0; p < EC_POOLS; ++p) hand_init[p] = ec.s0[p] + immortal[p];
        ec.hand = put<int>(hand_init, sizeof hand_init);
        const char* th_env = std::getenv("FNX_SWAP_THRESH");
        const char* cp_env = std::getenv("FNX_SWAP_CAP");
        const int sw_thresh = (th_env && *th_env) ? std::max(1, std::atoi(th_env)) : 15;
        const int sw_cap = (cp_env && *cp_env) ? std::max(1, std::atoi(cp_env)) : 2;
        const int none[EC_POOLS + 4] = {0, 0, 0, 0, 0, sw_thresh, sw_cap, 0};
        ec.lent = put<int>(none, sizeof none);
        // The plan's five bars (model.hpp). The ruler's ffn_sub row made the copies they cause worth 1.56 ms a window,
        // so they are re-tunable without a rebuild; every default is the literal the plan used to carry, so a run that
        // sets none of them plans the same slots in the same order and prints nothing it did not print before. They
        // are struct fields rather than more lent[] slots because the plan reads them as bars, not as counts.
        auto bar = [](const char* name, int def, bool* set) {
            const char* v = std::getenv(name);
            if (!(v && *v)) return def;
            if (set) *set = true;
            return std::max(0, std::atoi(v));
        };
        bool bar_set = false;
        ec.swap_min_sc = bar("FNX_SWAP_MIN_SC", 64, &bar_set);
        ec.swap_seed = bar("FNX_SWAP_SEED", 192, &bar_set);
        ec.swap_cool = bar("FNX_SWAP_COOL", 32, &bar_set);
        ec.grav_base = bar("FNX_GRAV_BASE", 80, &bar_set);
        ec.grav_streak = bar("FNX_GRAV_STREAK", 60, &bar_set);
        if (bar_set)
            std::fprintf(stderr, "fnx: l1 cache bars: min_sc %d, seed %d, cool %d, grav %d plus %d (a bar left unset keeps its default)%c",
                         ec.swap_min_sc, ec.swap_seed, ec.swap_cool, ec.grav_base, ec.grav_streak, 10);
        for (int l = 0; l < NL; ++l) {
            c.L[(size_t) l].gu_e.ep = ec.ep_gu + (size_t) l * NEXP;
            c.L[(size_t) l].down_e.ep = ec.ep_dn + (size_t) l * NEXP;
        }
        size_t free_b = 0, total_b = 0;
        cudaMemGetInfo(&free_b, &total_b);
        std::fprintf(stderr, "[DEBUG-FNX] card %d expert_cache DONE: pools=%d, total_slots=%d, gpu_used=%.2f GiB, host_pinned=%.2f GiB, free_vram=%.2f GiB%c",
                     c.dev, ec.n_pools, ec.n_slots, (double) c.bytes / (1ULL << 30), (double) c.host_bytes / (1ULL << 30), (double) free_b / (1ULL << 30), 10);
    }
    // row r of t (counting every matrix's rows, in order), which must be one of its rows: a row list made from the model's
    // geometry would otherwise read the next tensor's bytes from the mapping when a GGUF's tensor is shorter than it
    static const uint8_t* row_of(const Tensor& t, int r, size_t row_bytes) {
        if (r < 0 || r >= t.nrows())
            throw std::runtime_error(t.name + ": row " + std::to_string(r) + " asked for, it has " + std::to_string(t.nrows()));
        return t.data + (size_t) r * row_bytes;
    }
    // rows `rows` of a 2-D F32 tensor (ne1 indexes rows)
    float* f32_rows(const Tensor& t, const std::vector<int>& rows, size_t row_floats) {
        if (t.type != T_F32) throw std::runtime_error(t.name + " is not F32");
        if ((size_t) t.ne[0] != row_floats)
            throw std::runtime_error(t.name + " is " + std::to_string(t.ne[0]) + " floats a row, not the " + std::to_string(row_floats) +
                                     " its reader takes");
        std::vector<float> h(rows.size() * (size_t) t.ne[0]);
        for (size_t i = 0; i < rows.size(); ++i)
            std::memcpy(&h[i * t.ne[0]], row_of(t, rows[i], (size_t) t.ne[0] * 4), (size_t) t.ne[0] * 4);
        return put<float>(h.data(), h.size() * 4);
    }
    // Q8_0 -> bf16, the whole tensor; F32 -> bf16 likewise
    uint16_t* bf16(const Tensor& t) {
        const size_t n = (size_t) (t.ne[0] * t.ne[1] * t.ne[2] * t.ne[3]);
        std::vector<uint16_t> h(n);
        if (t.type == T_F32) {
            const float* f = (const float*) t.data;
            for (size_t i = 0; i < n; ++i) h[i] = f32_to_bf16(f[i]);
        } else if (t.type == T_Q8_0) {
            for (size_t b = 0; b < n / 32; ++b) {
                const uint8_t* blk = t.data + b * 34;
                uint16_t dh;
                std::memcpy(&dh, blk, 2);
                const float d = f16_to_f32(dh);
                for (int j = 0; j < 32; ++j) h[b * 32 + j] = f32_to_bf16(d * (float) (int8_t) blk[2 + j]);
            }
        } else if (t.type == T_BF16) {
            std::memcpy(h.data(), t.data, n * 2);
        } else {
            throw std::runtime_error(t.name + ": bf16 conversion supports F32, Q8_0 and BF16");
        }
        return put<uint16_t>(h.data(), h.size() * 2);
    }
    // a dense matrix for q8s_gemv: Q8_0 slices move to the split layout (other types stay as they are)
    DW dense(DW w) {
        if (w.type != T_Q8_0) return w;
        const size_t bytes = (size_t) w.n_out * w.row_bytes, nblk = bytes / 34;
        std::vector<uint8_t> h(bytes);
        ck(cudaMemcpy(h.data(), w.p, bytes, cudaMemcpyDeviceToHost), "dense: download");
        if (store) store->free_dev(c.dev, w.p, bytes);   // the upload just before: its room is used again
        else ck(cudaFree(w.p), "dense: free");
        if (track) track->erase(std::remove(track->begin(), track->end(), (void*) w.p), track->end());   // not freed twice
        c.bytes -= bytes;
        std::vector<int8_t> q(nblk * 32);
        std::vector<uint16_t> d(nblk);
        for (size_t b = 0; b < nblk; ++b) {
            std::memcpy(&d[b], &h[b * 34], 2);
            std::memcpy(&q[b * 32], &h[b * 34 + 2], 32);
        }
        w.p = nullptr;
        w.s.q = put<int8_t>(q.data(), q.size());
        w.s.d = put<uint16_t>(d.data(), d.size() * 2);
        return w;
    }
    // bf16 values [n] as the split int8 layout (per 32 values: d = amax / 127, ggml's rounding)
    Q8S q8split_bf16(const uint16_t* v, size_t n) {
        std::vector<int8_t> q(n);
        std::vector<uint16_t> d(n / 32);
        for (size_t b = 0; b < n / 32; ++b) {
            float x[32], amax = 0.f;
            for (int j = 0; j < 32; ++j) {
                const uint32_t u = (uint32_t) v[b * 32 + j] << 16;
                std::memcpy(&x[j], &u, 4);
                amax = std::max(amax, std::fabs(x[j]));
            }
            const float dd = amax / 127.0f, id = dd > 0.f ? 1.0f / dd : 0.f;
            for (int j = 0; j < 32; ++j) q[b * 32 + j] = (int8_t) std::lround(x[j] * id);
            d[b] = f32_to_f16(dd);
        }
        Q8S s;
        s.q = put<int8_t>(q.data(), q.size());
        s.d = put<uint16_t>(d.data(), d.size() * 2);
        return s;
    }
    // a whole Q8_0 tensor as int8 values and f16 scales
    Q8S q8split(const Tensor& t) {
        if (t.type != T_Q8_0) throw std::runtime_error(t.name + ": q8split needs Q8_0");
        const size_t n = (size_t) (t.ne[0] * t.ne[1] * t.ne[2] * t.ne[3]);
        std::vector<int8_t> q(n);
        std::vector<uint16_t> d(n / 32);
        for (size_t b = 0; b < n / 32; ++b) {
            const uint8_t* blk = t.data + b * 34;
            std::memcpy(&d[b], blk, 2);
            std::memcpy(&q[b * 32], blk + 2, 32);
        }
        Q8S s;
        s.q = put<int8_t>(q.data(), q.size());
        s.d = put<uint16_t>(d.data(), d.size() * 2);
        return s;
    }
    // whole rows of a quantized 2-D tensor (or of matrix `mat` of a 3-D one)
    DW rows(const Tensor& t, const std::vector<int>& rows) {
        DW w;
        w.type = t.type;
        w.n_in = (int) t.ne[0];
        w.n_out = (int) rows.size();
        w.row_bytes = t.row_bytes();
        std::vector<uint8_t> h(rows.size() * w.row_bytes);
        for (size_t i = 0; i < rows.size(); ++i) std::memcpy(&h[i * w.row_bytes], row_of(t, rows[i], w.row_bytes), w.row_bytes);
        w.p = put<uint8_t>(h.data(), h.size());
        return w;
    }
    // rows r1 of t1 then rows r2 of t2 (same type and row width), one matrix
    DW rows2(const Tensor& t1, const std::vector<int>& r1, const Tensor& t2, const std::vector<int>& r2) {
        if (t1.type != t2.type || t1.ne[0] != t2.ne[0]) throw std::runtime_error(t1.name + " and " + t2.name + " do not stack");
        DW w;
        w.type = t1.type;
        w.n_in = (int) t1.ne[0];
        w.n_out = (int) (r1.size() + r2.size());
        w.row_bytes = t1.row_bytes();
        std::vector<uint8_t> h((size_t) w.n_out * w.row_bytes);
        size_t o = 0;
        for (int r : r1) { std::memcpy(&h[o], row_of(t1, r, w.row_bytes), w.row_bytes); o += w.row_bytes; }
        for (int r : r2) { std::memcpy(&h[o], row_of(t2, r, w.row_bytes), w.row_bytes); o += w.row_bytes; }
        w.p = put<uint8_t>(h.data(), h.size());
        return w;
    }
#if FNX_27B
    // rows r1 of t1, r2 of t2, then r3 of t3, one matrix
    DW rows3(const Tensor& t1, const std::vector<int>& r1, const Tensor& t2, const std::vector<int>& r2, const Tensor& t3,
             const std::vector<int>& r3) {
        for (const Tensor* t : {&t2, &t3})
            if (t1.type != t->type || t1.ne[0] != t->ne[0]) throw std::runtime_error(t1.name + " and " + t->name + " do not stack");
        DW w;
        w.type = t1.type;
        w.n_in = (int) t1.ne[0];
        w.n_out = (int) (r1.size() + r2.size() + r3.size());
        w.row_bytes = t1.row_bytes();
        std::vector<uint8_t> h((size_t) w.n_out * w.row_bytes);
        size_t o = 0;
        for (const auto& [t, rs] : {std::pair{&t1, &r1}, std::pair{&t2, &r2}, std::pair{&t3, &r3}})
            for (int r : *rs) { std::memcpy(&h[o], row_of(*t, r, w.row_bytes), w.row_bytes); o += w.row_bytes; }
        w.p = put<uint8_t>(h.data(), h.size());
        return w;
    }
#endif
    // rows `rows` of t1 then of t2 as f32 (F32 rows as they are, Q8_0 rows dequantized)
    float* f32_rows2(const Tensor& t1, const Tensor& t2, const std::vector<int>& rows, size_t row_floats) {
        std::vector<float> h;
        for (const Tensor* t : {&t1, &t2}) {
            const size_t n = (size_t) t->ne[0];
            if (n != row_floats)
                throw std::runtime_error(t->name + " is " + std::to_string(n) + " floats a row, not the " + std::to_string(row_floats) +
                                         " its reader takes");
            for (int r : rows) {
                if (t->type == T_F32) {
                    const float* row = (const float*) row_of(*t, r, n * 4);
                    h.insert(h.end(), row, row + n);
                } else if (t->type == T_Q8_0 && n % 32 == 0) {
                    const uint8_t* row = row_of(*t, r, t->row_bytes());
                    for (size_t b = 0; b < n / 32; ++b) {
                        uint16_t dh;
                        std::memcpy(&dh, row + b * 34, 2);
                        const float d = f16_to_f32(dh);
                        for (int j = 0; j < 32; ++j) h.push_back(d * (float) (int8_t) row[b * 34 + 2 + j]);
                    }
                } else {
                    throw std::runtime_error(t->name + " is neither F32 nor Q8_0");
                }
            }
        }
        return put<float>(h.data(), h.size() * 4);
    }
    // every row, keeping input blocks `blocks` (block indices along ne0) of each: a column slice
    DW cols(const Tensor& t, const std::vector<int>& blocks) {
        const TypeInfo ti = block32(t);
        DW w;
        w.type = t.type;
        w.n_in = (int) blocks.size() * ti.block;
        w.n_out = (int) t.ne[1];
        w.row_bytes = blocks.size() * ti.bytes;
        const size_t src_row = t.row_bytes();
        for (int b : blocks)
            if (b < 0 || (size_t) (b + 1) * ti.bytes > src_row)
                throw std::runtime_error(t.name + ": block " + std::to_string(b) + " asked for, a row has " + std::to_string(src_row / ti.bytes));
        std::vector<uint8_t> h((size_t) w.n_out * w.row_bytes);
        for (int r = 0; r < w.n_out; ++r)
            for (size_t b = 0; b < blocks.size(); ++b)
                std::memcpy(&h[(size_t) r * w.row_bytes + b * ti.bytes], t.data + (size_t) r * src_row + (size_t) blocks[b] * ti.bytes, ti.bytes);
        w.p = put<uint8_t>(h.data(), h.size());
        return w;
    }
    // per expert: rows [r0, r1) (gate / up), expert-major
    static void row_range(const Tensor& t, int r0, int r1) {
        if (r0 < 0 || r1 <= r0 || r1 > t.ne[1])
            throw std::runtime_error(t.name + ": rows [" + std::to_string(r0) + ", " + std::to_string(r1) + ") asked for, it has " +
                                     std::to_string(t.ne[1]) + " a matrix");
    }
    DW expert_rows(const Tensor& t, int r0, int r1, size_t& stride) {
        row_range(t, r0, r1);
        DW w;
        w.type = t.type;
        w.n_in = (int) t.ne[0];
        w.n_out = r1 - r0;
        w.row_bytes = t.row_bytes();
        stride = (size_t) w.n_out * w.row_bytes;
        const size_t src_mat = (size_t) t.ne[1] * w.row_bytes;
        std::vector<uint8_t> h((size_t) t.ne[2] * stride);
        for (int64_t e = 0; e < t.ne[2]; ++e) std::memcpy(&h[e * stride], t.data + e * src_mat + (size_t) r0 * w.row_bytes, stride);
        w.p = put<uint8_t>(h.data(), h.size());
        return w;
    }
    // per expert: rows [r0, r1) of t1 then of t2 (gate; up), expert-major. With `pick` (npick of them) the slab holds
    // those experts only, in that order: slab row k is expert pick[k], and no other row is asked for. Not with host_of
    // -- the table place() writes is indexed by expert id, and a partial slab has no such index.
    DW expert_rows2(const Tensor& t1, const Tensor& t2, int r0, int r1, size_t& stride, const char** host_of = nullptr,
                    const int* pick = nullptr, int npick = 0) {
        if (t1.type != t2.type || t1.ne[0] != t2.ne[0] || t1.ne[2] != t2.ne[2]) throw std::runtime_error(t1.name + " and " + t2.name + " do not stack");
        row_range(t1, r0, r1);
        row_range(t2, r0, r1);
        if (pick && host_of) throw std::runtime_error(t1.name + ": a picked expert slab has no host table to fill");
        if (pick && (npick < 0 || (int64_t) npick > t1.ne[2]))
            throw std::runtime_error(t1.name + ": a picked slab of " + std::to_string(npick) + " rows, it has " +
                                     std::to_string(t1.ne[2]) + " experts");
        DW w;
        w.type = t1.type;
        w.n_in = (int) t1.ne[0];
        w.n_out = 2 * (r1 - r0);
        w.row_bytes = t1.row_bytes();
        stride = (size_t) w.n_out * w.row_bytes;
        const size_t half = (size_t) (r1 - r0) * w.row_bytes, src_mat = (size_t) t1.ne[1] * w.row_bytes;
        std::vector<uint8_t> tmp;
        const int64_t nslab = pick ? (int64_t) npick : t1.ne[2];
        const size_t bytes = (size_t) nslab * stride;
        uint8_t* h = expert_buf(bytes, host_of, tmp);
        for (int64_t k = 0; k < nslab; ++k) {
            const int64_t e = pick ? (int64_t) pick[k] : k;
            std::memcpy(&h[k * stride], t1.data + e * src_mat + (size_t) r0 * w.row_bytes, half);
            std::memcpy(&h[k * stride + half], t2.data + e * src_mat + (size_t) r0 * w.row_bytes, half);
        }
        // an empty slab asks for no memory at all; the type and shape above still describe the rows it would have held
        if (bytes) place(w, h, bytes, stride, host_of);
        return w;
    }
    // f32 tensors' rows one after another
    float* f32_cat(const Tensor& t1, const Tensor& t2, size_t row_floats) {
        if (t1.type != T_F32 || t2.type != T_F32 || t1.ne[0] != t2.ne[0]) throw std::runtime_error(t1.name + " and " + t2.name + " do not stack");
        if ((size_t) t1.ne[0] != row_floats)
            throw std::runtime_error(t1.name + " is " + std::to_string(t1.ne[0]) + " floats a row, not the " + std::to_string(row_floats) +
                                     " its reader takes");
        std::vector<float> h((const float*) t1.data, (const float*) t1.data + t1.ne[0] * t1.ne[1]);
        h.insert(h.end(), (const float*) t2.data, (const float*) t2.data + t2.ne[0] * t2.ne[1]);
        return put<float>(h.data(), h.size() * 4);
    }
    // per expert: every row, input blocks [b0, b1) (down), expert-major
    DW expert_cols(const Tensor& t, int b0, int b1, size_t& stride, const char** host_of = nullptr, const int* pick = nullptr,
                   int npick = 0) {
        const TypeInfo ti = block32(t);
        if (pick && host_of) throw std::runtime_error(t.name + ": a picked expert slab has no host table to fill");
        if (pick && (npick < 0 || (int64_t) npick > t.ne[2]))
            throw std::runtime_error(t.name + ": a picked slab of " + std::to_string(npick) + " rows, it has " +
                                     std::to_string(t.ne[2]) + " experts");
        DW w;
        w.type = t.type;
        w.n_in = (b1 - b0) * ti.block;
        w.n_out = (int) t.ne[1];
        w.row_bytes = (size_t) (b1 - b0) * ti.bytes;
        stride = (size_t) w.n_out * w.row_bytes;
        const size_t src_row = t.row_bytes(), src_mat = (size_t) t.ne[1] * src_row;
        if (b0 < 0 || b1 <= b0 || (size_t) b1 * ti.bytes > src_row)
            throw std::runtime_error(t.name + ": blocks [" + std::to_string(b0) + ", " + std::to_string(b1) + ") asked for, a row has " +
                                     std::to_string(src_row / ti.bytes));
        std::vector<uint8_t> tmp;
        const int64_t nslab = pick ? (int64_t) npick : t.ne[2];
        const size_t bytes = (size_t) nslab * stride;
        uint8_t* h = expert_buf(bytes, host_of, tmp);
        for (int64_t k = 0; k < nslab; ++k) {
            const int64_t e = pick ? (int64_t) pick[k] : k;
            for (int r = 0; r < w.n_out; ++r)
                std::memcpy(&h[k * stride + (size_t) r * w.row_bytes], t.data + e * src_mat + (size_t) r * src_row + (size_t) b0 * ti.bytes,
                            w.row_bytes);
        }
        if (bytes) place(w, h, bytes, stride, host_of);
        return w;
    }
};

std::vector<int> range(int a, int b) {
    std::vector<int> v;
    for (int i = a; i < b; ++i) v.push_back(i);
    return v;
}

#if FNX_27B
// The 27B's layers on a card, from load_card's channel lists: the recurrent layers as Flash-Next's; attention split by
// heads (K/V too: each card keeps its own heads' cache, src/s27_attn.cuh), q | gate, K and V stacked in one matrix;
// the dense FFN by FF width; then the head, and the draft layer (blk.NL, stage group NL + 1). Every matrix q8s reads
// is Q8_0: the 27B's path has no other matvec
void load_layers_27b(Stager& st, CardW& c, Up& up, const std::vector<int>& conv_rows, const std::vector<int>& zrows,
                     const std::vector<int>& vblocks, const std::vector<int>& qrows, const std::vector<int>& kvrows,
                     const std::vector<int>& woblocks) {
    auto L = [&](int l, const char* s) -> const Tensor& { return st.t(l, "blk." + std::to_string(l) + "." + s); };
    const std::vector<int>& vheads = c.vheads;
    auto q8 = [](const DW& d, const std::string& what) {
        if (!d.s.q) throw std::runtime_error("27b: " + what + " is not Q8_0 (the 27B's matvecs read Q8_0 only)");
    };
    // the shape the window writes and reads it at (rows are the output stride; a wrong one would land at another)
    auto shape = [](const DW& d, int out, int in, const std::string& what) {
        if (d.n_out != out || d.n_in != in)
            throw std::runtime_error("27b: " + what + " is " + std::to_string(d.n_out) + " x " + std::to_string(d.n_in) + ", not " +
                                     std::to_string(out) + " x " + std::to_string(in));
    };
    const int ffs = c.fd1 - c.fd0, qkv = c.nq * 2 * HD + 2 * c.nkv * HD;
    auto attn = [&](LayerW& w, auto&& T) {
        w.wq = up.dense(up.rows3(T("attn_q.weight"), qrows, T("attn_k.weight"), kvrows, T("attn_v.weight"), kvrows));
        w.wo = up.dense(up.cols(T("attn_output.weight"), woblocks));
        w.q_norm = up.f32(T("attn_q_norm.weight"), HD);
        w.k_norm = up.f32(T("attn_k_norm.weight"), HD);
    };
    auto ffn = [&](LayerW& w, auto&& T) {
        w.attn_norm = up.f32(T("attn_norm.weight"), N);
        w.ffn_norm = up.f32(T("post_attention_norm.weight"), N);
        w.ffn_gu = up.dense(up.rows2(T("ffn_gate.weight"), range(c.fd0, c.fd1), T("ffn_up.weight"), range(c.fd0, c.fd1)));
        w.ffn_down = up.dense(up.cols(T("ffn_down.weight"), range(c.fd0 / 32, c.fd1 / 32)));
    };
    c.L.resize(NL);
    for (int l = 0; l < NL; ++l) {
        LayerW& w = c.L[l];
        auto T = [&](const char* s) -> const Tensor& { return L(l, s); };
        if (!is_attn(l)) {
            w.qkvz = up.dense(up.rows2(T("attn_qkv.weight"), conv_rows, T("attn_gate.weight"), zrows));
            w.ab = up.f32_rows2(T("ssm_alpha.weight"), T("ssm_beta.weight"), vheads, N);
            w.ssm_out = up.dense(up.cols(T("ssm_out.weight"), vblocks));
            w.conv = up.f32_rows(T("ssm_conv1d.weight"), conv_rows, 4);
            std::vector<float> a, dt;
            const size_t nh = (size_t) *std::max_element(vheads.begin(), vheads.end()) + 1;
            const float* af = f32_data(T("ssm_a"), nh);
            const float* df = f32_data(T("ssm_dt.bias"), nh);
            for (int h : vheads) { a.push_back(af[h]); dt.push_back(df[h]); }
            w.ssm_a = up.put<float>(a.data(), a.size() * 4);
            w.dt_bias = up.put<float>(dt.data(), dt.size() * 4);
            w.ssm_norm = up.f32(T("ssm_norm.weight"), HS);
            q8(w.qkvz, "layer " + std::to_string(l) + "'s qkv | gate"), q8(w.ssm_out, "layer " + std::to_string(l) + "'s ssm_out");
            shape(w.qkvz, c.conv_ch() + c.nv() * HS, N, "layer " + std::to_string(l) + "'s qkv | gate");
            shape(w.ssm_out, N, c.nv() * HS, "layer " + std::to_string(l) + "'s ssm_out");
        } else {
            attn(w, T);
            q8(w.wq, "layer " + std::to_string(l) + "'s q | k | v"), q8(w.wo, "layer " + std::to_string(l) + "'s attn_output");
            shape(w.wq, qkv, N, "layer " + std::to_string(l) + "'s q | k | v");
            shape(w.wo, N, c.nq * HD, "layer " + std::to_string(l) + "'s attn_output");
        }
        ffn(w, T);
        q8(w.ffn_gu, "layer " + std::to_string(l) + "'s gate | up"), q8(w.ffn_down, "layer " + std::to_string(l) + "'s down");
        shape(w.ffn_gu, 2 * ffs, N, "layer " + std::to_string(l) + "'s gate | up");
        shape(w.ffn_down, N, ffs, "layer " + std::to_string(l) + "'s down");
        st.done(l);
    }
    c.out_norm = up.f32(st.t(NL, "output_norm.weight"), N);
    c.out = up.dense(up.rows(st.t(NL, "output.weight"), range(c.v0, c.v1)));
    q8(c.out, "output.weight");
    shape(c.out, c.v1 - c.v0, N, "output.weight's rows");
    st.done(NL);
    {
        auto T = [&](const char* s) -> const Tensor& { return st.t(NL + 1, "blk." + std::to_string(NL) + "." + s); };
        attn(c.mtp, T);
        ffn(c.mtp, T);
        c.mtp_eh = up.dense(up.rows(T("nextn.eh_proj.weight"), range(0, N)));   // every card the whole of it
        c.mtp_enorm = up.f32(T("nextn.enorm.weight"), N);
        c.mtp_hnorm = up.f32(T("nextn.hnorm.weight"), N);
        c.mtp_head_norm = up.f32(T("nextn.shared_head_norm.weight"), N);
        for (const DW* d : {&c.mtp.wq, &c.mtp.wo, &c.mtp.ffn_gu, &c.mtp.ffn_down, &c.mtp_eh}) q8(*d, "a draft layer matrix");
        shape(c.mtp.wq, qkv, N, "the draft layer's q | k | v");
        shape(c.mtp.wo, N, c.nq * HD, "the draft layer's attn_output");
        shape(c.mtp.ffn_gu, 2 * ffs, N, "the draft layer's gate | up");
        shape(c.mtp.ffn_down, N, ffs, "the draft layer's down");
        shape(c.mtp_eh, N, 2 * N, "the draft layer's eh_proj");
        st.done(NL + 1);
    }
}
#endif

// The tensors come from st: group l is layer l's, group NL the output head's (stage_groups); each group is given back
// once this card is through with it.
// host_experts: every routed expert to a host copy (an ExpertCache, or the lab's holder); store: the holder's shared memory
static std::vector<std::pair<size_t, size_t>> g_layer_exp_sizes;

// FNX_COLD_DIRECT_FILL (off by default): an expert the residency plan left off both the cards' VRAM pools and the L2
// tier has one copy for the run -- its page-locked host original. The loader used to reach it the long way round:
// repack every expert of the layer into a VRAM slab, upload the slab, then copy this expert back out of the card it
// had just entered. For the host-only experts that is a whole model's worth of upload and copy-back the file can
// answer directly, straight into the pinned block. A value that is not a whole number means off, and the load takes
// the path it has always had.
static bool cold_direct_fill_on() {
    static const bool on = [] {
        try {
            return fnx::env_int("FNX_COLD_DIRECT_FILL", 0) != 0;
        } catch (const std::exception&) {
            return false;
        }
    }();
    return on;
}

// The row one (card, layer) can cut out of three tensors: their numbers into expert_fill::row_geometry(), which is
// where the arithmetic and every rule live. Which three tensors is the caller's business -- the loader hands the
// stager's, the fastest bytes there are but only until the card gives its group back, and a cold expert pool hands the
// reader's own mapping, which still answers a row an hour later. `why` names the first rule broken, for the log, and
// is cleared on an answer. The only calls here that can throw are the two type-table ones, and both are caught: a file
// this loader cannot read is a file that leaves the layer on the path it has always had.
static fnx::expert_fill::RowGeo row_geo_of_tensors(const Tensor& tg, const Tensor& tu, const Tensor& td, int ff0,
                                                  int ff1, int card, int layer, long long min_experts,
                                                  const char** why) {
    fnx::expert_fill::GeoIn gi;
    gi.ff0 = ff0;
    gi.ff1 = ff1;
    gi.min_experts = min_experts;
    gi.gate = {tg.data, tg.nbytes, (long long) tg.type, (long long) tg.ne[0], (long long) tg.ne[1], (long long) tg.ne[2], 0};
    gi.up = {tu.data, tu.nbytes, (long long) tu.type, (long long) tu.ne[0], (long long) tu.ne[1], (long long) tu.ne[2], 0};
    gi.down = {td.data, td.nbytes, (long long) td.type, (long long) td.ne[0], (long long) td.ne[1], (long long) td.ne[2], 0};
    try {
        gi.gate.row_bytes = tg.row_bytes();
        gi.up.row_bytes = tu.row_bytes();
        gi.down.row_bytes = td.row_bytes();
        const TypeInfo dti = type_info(td.type);
        gi.dn_block = dti.block;
        gi.dn_type_bytes = (size_t) dti.bytes;
    } catch (const std::exception&) {
        if (why) *why = "a tensor of this layer has a type the loader has no table for";
        return fnx::expert_fill::RowGeo{};
    }
    if (why) *why = nullptr;
    fnx::expert_fill::RowGeo rg;
    fnx::expert_fill::row_geometry(gi, rg, why);
    // Step 8z Phase O2: a registered revision of THIS card's row of THIS layer answers before the file does. The card
    // and the layer have to travel with the geometry for that -- the same expert of the same layer is a different half
    // of the row on the other card -- and with the switch off bind() changes nothing at all.
    if (rg.ok) fnx::cow::bind(rg, card, layer);
    return rg;
}

void load_card(Stager& st, CardW& c, int card_idx, const std::vector<std::vector<char>>& resident,
               const std::vector<double>* arena_score, Store* store, bool host_experts) {
    ck(cudaSetDevice(c.dev), "cudaSetDevice");
    Up up{c, store};
    auto L = [&](int l, const char* s) -> const Tensor& { return st.t(l, "blk." + std::to_string(l) + "." + s); };
    // recurrent channel lists: q, k for this card's key heads; v for its value heads (s * NKH + k)
    std::vector<int> qch, kch, vch, vblocks;
    const std::vector<int>& vheads = c.vheads;
    for (int k = c.k0; k < c.k0 + c.nk; ++k)
        for (int i = 0; i < HS; ++i) { qch.push_back(k * HS + i); kch.push_back(NKH * HS + k * HS + i); }
    {
        std::vector<int> vmap;
        std::vector<bool> seen(c.nk, false);
        for (int h : vheads) {
            const int kl = h % NKH - c.k0;
            if (kl < 0 || kl >= c.nk) throw std::runtime_error("fnx: a value head whose key head is not on its card");
            vmap.push_back(kl | (seen[kl] ? 0 : 1 << 8));
            seen[kl] = true;
            for (int i = 0; i < HS; ++i) vch.push_back(2 * NKH * HS + h * HS + i);
            for (int b = 0; b < HS / 32; ++b) vblocks.push_back(h * HS / 32 + b);
        }
        for (int kl = 0; kl < c.nk; ++kl)
            if (!seen[kl]) throw std::runtime_error("fnx: a key head with no value head on its card");
        c.vmap = up.put<int>(vmap.data(), vmap.size() * 4);
    }
    std::vector<int> conv_rows = qch;
    conv_rows.insert(conv_rows.end(), kch.begin(), kch.end());
    conv_rows.insert(conv_rows.end(), vch.begin(), vch.end());
    std::vector<int> zrows;
    for (int ch : vch) zrows.push_back(ch - 2 * NKH * HS);
    // attention rows: q heads (q + gate, 2 * HD rows each), KV heads; wo input blocks of the q heads
    std::vector<int> qrows, kvrows, woblocks;
    for (int h = c.q0; h < c.q0 + c.nq; ++h) {
        for (int i = 0; i < 2 * HD; ++i) qrows.push_back(h * 2 * HD + i);
        for (int b = 0; b < HD / 32; ++b) woblocks.push_back(h * HD / 32 + b);
    }
    for (int h = c.kv0; h < c.kv0 + c.nkv; ++h)
        for (int i = 0; i < HD; ++i) kvrows.push_back(h * HD + i);
#if FNX_27B
    (void) resident, (void) arena_score, (void) host_experts;
    load_layers_27b(st, c, up, conv_rows, zrows, vblocks, qrows, kvrows, woblocks);
    return;
#endif
    // the K/V cache is split by position: every card projects q for every head and k/v for both KV heads
    std::vector<int> qrows_all, kvrows_all;
    for (int i = 0; i < NQH * 2 * HD; ++i) qrows_all.push_back(i);
    for (int i = 0; i < NKVH * HD; ++i) kvrows_all.push_back(i);
    c.L.resize(NL);
    std::vector<const char*> hgu(host_experts ? (size_t) NL * NEXP : 0), hdn(hgu.size());   // the experts' host copies
    // FNX_L2_DIRECT_LOAD: preplan() may already hold the tier's arena and name the experts that belong on it, decided
    // before this loader pinned a byte of host RAM. When it did, this card writes its own slice of those experts
    // straight into the arena - through one small page-locked bounce it hands back at the end of the layer - and they
    // get no host original at all. That is the same table FNX_L2_DROP_HOST leaves behind when it frees one, so
    // l2_dec, l2_pf, FNX_L2_DYN, FNX_L2_2Q and audit_tables read one plan and not two.
    const l2::PrePlan& pp = l2::preplan_ctx();
    bool direct = false;
    int my_t = -1;
    for (int t = 0; t < NCARD; ++t)
        if (pp.card_dev.size() == (size_t) NCARD && pp.card_dev[(size_t) t] == c.dev) my_t = t;
    if (pp.ok && pp.arena != nullptr && pp.dev != c.dev && my_t >= 0 && !store && !arena_score && host_experts &&
        !resident.empty() && g_layer_exp_sizes.size() == (size_t) NL && pp.at.size() == (size_t) NL * NEXP &&
        pp.dir.size() == (size_t) NL * NEXP && pp.pre.size() == (size_t) NL * NCARD && pp.need_l.size() == (size_t) NL &&
        pp.sec.size() == (size_t) NCARD && pp.copied.size() == (size_t) NCARD)
        direct = true;
    // What one (card, layer) can answer for one expert out of the file it staged, in the shape expert_rows2 and
    // expert_cols pack into a slab row: gate half, up half, then the card's slice of every down row. Only
    // FNX_COLD_DIRECT_FILL ever asks for it, and every number below is one those two builders use too, so the row this
    // returns is the row the slab row would have been byte for byte. ok=false on any mismatch, which leaves the layer
    // on the path it has always had.
    //
    // The arithmetic itself lives in expert_fill::row_geometry(), next to the row it describes, so a desk test can hand
    // it card 0's numbers -- whose FF slice starts at 0, like every first card's does -- and watch it answer. All this
    // does is read the three tensors' numbers out of the file and catch the two calls that can throw on a type table
    // the loader does not have. cold_why is the refusal's reason for the log, fresh on every call.
    const char* cold_why = nullptr;
    auto file_row_geo = [&](int l) -> fnx::expert_fill::RowGeo {
        return row_geo_of_tensors(L(l, "ffn_gate_exps.weight"), L(l, "ffn_up_exps.weight"), L(l, "ffn_down_exps.weight"),
                                  c.ff0, c.ff1, card_idx, l, NEXP, &cold_why);
    };
    for (int l = 0; l < NL; ++l) {
        LayerW& w = c.L[l];
        const char** hg = host_experts ? hgu.data() + (size_t) l * NEXP : nullptr;
        const char** hd = host_experts ? hdn.data() + (size_t) l * NEXP : nullptr;
        const char* hp[2] = {"hc_attn_", "hc_ffn_"};
        for (int h = 0; h < 2; ++h) {
            w.hc_norm[h] = up.f32(L(l, (std::string(hp[h]) + "norm.weight").c_str()), D);
            w.hc_down[h] = up.q8split(L(l, (std::string(hp[h]) + "down.weight").c_str()));
            w.hc_up[h] = up.q8split(L(l, (std::string(hp[h]) + "up.weight").c_str()));
            w.hc_inj[h] = up.bf16(L(l, (std::string(hp[h]) + "inject.weight").c_str()));
        }
        const Tensor& gi = L(l, "ffn_gate_inp.weight");
        const Tensor& gs = L(l, "ffn_gate_inp_shexp.weight");
        if (gi.ne[1] != NEXP || gs.ne[1] != 1)
            throw std::runtime_error("fnx: " + gi.name + " holds " + std::to_string(gi.ne[1]) + " rows and " + gs.name + " " +
                                     std::to_string(gs.ne[1]) + ", not the " + std::to_string(NEXP) +
                                     " gate rows and 1 shared row k_router_route reads");
        w.router = up.f32_cat(gi, gs, N);
        if (!is_attn(l)) {
            w.qkvz = up.dense(up.rows2(L(l, "attn_qkv.weight"), conv_rows, L(l, "attn_gate.weight"), zrows));
            w.ab = up.f32_rows2(L(l, "ssm_alpha.weight"), L(l, "ssm_beta.weight"), vheads, N);
            w.ssm_out = up.dense(up.cols(L(l, "ssm_out.weight"), vblocks));
            w.conv = up.f32_rows(L(l, "ssm_conv1d.weight"), conv_rows, 4);
            std::vector<float> a, dt;
            const size_t nh = (size_t) *std::max_element(vheads.begin(), vheads.end()) + 1;
            const float* af = f32_data(L(l, "ssm_a"), nh);
            const float* df = f32_data(L(l, "ssm_dt.bias"), nh);
            for (int h : vheads) { a.push_back(af[h]); dt.push_back(df[h]); }
            w.ssm_a = up.put<float>(a.data(), a.size() * 4);
            w.dt_bias = up.put<float>(dt.data(), dt.size() * 4);
            w.ssm_norm = up.f32(L(l, "ssm_norm.weight"), HS);
        } else {
            w.wq = up.dense(up.rows(L(l, "attn_q.weight"), qrows_all));
            w.wk = up.dense(up.rows(L(l, "attn_k.weight"), kvrows_all));
            w.wv = up.dense(up.rows(L(l, "attn_v.weight"), kvrows_all));
            w.wo = up.dense(up.cols(L(l, "attn_output.weight"), woblocks));
            w.q_norm = up.f32(L(l, "attn_q_norm.weight"), HD);
            w.k_norm = up.f32(L(l, "attn_k_norm.weight"), HD);
            const Tensor& iq = L(l, "indexer.q_proj.weight");
            const Tensor& ik = L(l, "indexer.k_proj.weight");
            if (iq.ne[1] != QSA_HEADS * QSA_KEY || iq.ne[0] != N || ik.ne[1] != QSA_KEY || ik.ne[0] != N)
                throw std::runtime_error("fnx: " + iq.name + " is " + std::to_string(iq.ne[0]) + " by " + std::to_string(iq.ne[1]) +
                                         " and " + ik.name + " is " + std::to_string(ik.ne[0]) + " by " + std::to_string(ik.ne[1]) +
                                         ", not the " + std::to_string(N) + " by " + std::to_string(QSA_HEADS * QSA_KEY) + " and " +
                                         std::to_string(N) + " by " + std::to_string(QSA_KEY) + " k_idx_proj reads");
            w.idx_wq = up.bf16(iq);
            w.idx_wk = up.bf16(ik);
            w.idx_qn = up.f32(L(l, "indexer.q_norm.weight"), QSA_KEY);
            w.idx_kn = up.f32(L(l, "indexer.k_norm.weight"), QSA_KEY);
        }
        if (!resident.empty() && !store && !arena_score && g_layer_exp_sizes.size() == (size_t) NL) {
            const char* sw_env = std::getenv("FNX_SWAP_SLOTS");
            const int swap_slots = sw_env ? std::max(0, std::atoi(sw_env)) : 64;
            const double t_layer = fnx::load_ms();   // this layer, from the slab's repack to the temp slab's cudaFree
            // FNX_ZERO_BOOT: the seats are cut and the bodies stay in the file. One switch decides the whole of it, and
            // the three places that read the published tables (this file's expert_cache, engine.cu's arena, kernels.cu's
            // k_arena_slots) agree through src/zero_boot.hpp alone. Off -- the default -- this branch is the branch it
            // has always been, tensor for tensor and cudaHostAlloc for cudaHostAlloc.
            const bool zb = fnx::zero_boot();
            // FNX_COLD_DIRECT_FILL: which experts, if any, this layer can leave out of the slab. The pick is everyone
            // else -- the residency plan's own experts, and (FNX_L2_DIRECT_LOAD) the tier's, which still need a slab
            // row to bounce through. It is taken from `direct`, not from the layer's own lay_direct a few lines below,
            // so a layer that gives up on the tier mid-load still finds a slab row for every expert it now wants to
            // copy out of the card. sidx maps an expert to its slab row; -1 is a cold one, which has no slab row.
            bool cold_fill = false;
            fnx::expert_fill::RowGeo fg;
            std::vector<int> pick, sidx;
            size_t slab_rows = (size_t) NEXP;
            const double t_geo = fnx::load_ms();
            // A zero boot leaves every expert out of the slab, so there is no cold row to single out: the file geometry
            // it would have compared against is not asked for, and the stride check further down stays silent.
            if (cold_direct_fill_on() && !direct && !zb) {
                fg = file_row_geo(l);
                // The row the file answers has to be the row the residency plan sized, or the pinned block and the
                // pools drift apart. The plan's pool geometry comes from ec_pool_geometry() with the file's own sizes,
                // so it is recomputed here instead of read off the card: at layer 0 the card's pools do not exist yet,
                // and the two of them have to agree either way. Same function, same arguments, same answer.
                int l_pool_of[NL], l_n_pools = 0, l_s0[EC_POOLS], l_n[EC_POOLS];
                size_t l_dn[EC_POOLS], l_slot[EC_POOLS];
                if (fg.ok &&
                    ec_pool_geometry(resident, (size_t) (c.ff1 - c.ff0), g_layer_exp_sizes, l_pool_of, l_n_pools, l_s0, l_n, l_dn,
                                     l_slot) &&
                    l_pool_of[l] >= 0 && l_pool_of[l] < l_n_pools && fg.gs == l_dn[l_pool_of[l]] &&
                    fg.gs + fg.ds == l_slot[l_pool_of[l]])
                    cold_fill = true;
                if (!cold_fill)
                    std::fprintf(stderr,
                                 "fnx: card %d layer %d keeps the old cold path: the file's expert row is %llu + %llu bytes, %s\n", c.dev, l,
                                 (unsigned long long) fg.gs, (unsigned long long) fg.ds,
                                 fg.ok ? "which is not the row the residency plan sized"
                                       : (cold_why ? cold_why : "and the file cannot answer that row"));
                if (cold_fill) {
                    sidx.assign((size_t) NEXP, -1);
                    for (int e = 0; e < NEXP; ++e) {
                        const bool res = resident[(size_t) l][(size_t) e] != 0;
                        // preplan names a tier row for an expert it left out of the residency plan, so a resident expert
                        // is never on the tier; said out loud, the three loops below cannot drift by one expert
                        const bool tier = !res && direct && pp.dir[(size_t) l * NEXP + (size_t) e];
                        if (fnx::expert_fill::is_cold_row(fnx::expert_fill::PlaceIn{res, false, tier})) continue;
                        sidx[(size_t) e] = (int) pick.size();
                        pick.push_back(e);
                    }
                    // nothing cold after all: the slab would hold every expert, so take the path of the layer before
                    if (pick.size() == (size_t) NEXP) cold_fill = false;
                }
            }
            fnx::load_add("model: cold fill's file row layout (per layer)", fnx::load_ms() - t_geo, 0);
            const double t_slab = fnx::load_ms();
            const int npick = cold_fill ? (int) pick.size() : 0;
            // A zero boot asks the two slab builders for the rows they would have held and for none of their bytes:
            // the strides they read off the file are the strides every pool, plan and lease is sized from, and with
            // zero rows neither the block nor its upload is asked for (expert_rows2 / expert_cols: no bytes, no place).
            // A picked slab of zero rows is still a picked one, so the pick has to name a row: vector::data() may
            // answer null for an empty vector, which would read as "not picked" and size the whole 512 rows again.
            static const int k_no_expert_rows[1] = {0};
            const int* slab_pick = zb ? k_no_expert_rows : (cold_fill ? pick.data() : nullptr);
            const int slab_npick = zb ? 0 : npick;
            if (zb) slab_rows = 0;
            else if (cold_fill) slab_rows = (size_t) npick;
            w.gu_e = up.expert_rows2(L(l, "ffn_gate_exps.weight"), L(l, "ffn_up_exps.weight"), c.ff0, c.ff1, w.gu_e_stride, nullptr,
                                     slab_pick, slab_npick);
            w.down_e = up.expert_cols(L(l, "ffn_down_exps.weight"), c.ff0 / 32, c.ff1 / 32, w.down_e_stride, nullptr,
                                      slab_pick, slab_npick);
            fnx::load_add("model: layer expert slab (repack into tmp + upload to VRAM)", fnx::load_ms() - t_slab,
                          (long long) slab_rows * (long long) (w.gu_e_stride + w.down_e_stride));
            if (cold_fill && (w.gu_e_stride != fg.gs || w.down_e_stride != fg.ds))
                throw std::runtime_error("fnx: card " + std::to_string(c.dev) + " layer " + std::to_string(l) +
                                         " cuts an expert row of " + std::to_string(w.gu_e_stride) + " + " + std::to_string(w.down_e_stride) +
                                         " bytes, while FNX_COLD_DIRECT_FILL sized " + std::to_string(fg.gs) + " + " + std::to_string(fg.ds));
            ExpertCache& ec = c.ec;
            if (l == 0) {
                // the same first-seen pooling ec_pool_geometry() gives l2_offload's pre-plan, so the loader's pools and
                // the arena rows the plan sized cannot drift apart by how the two of them group equal expert sizes
                if (!ec_pool_geometry(resident, (size_t) (c.ff1 - c.ff0), g_layer_exp_sizes, ec.pool_of, ec.n_pools, ec.s0,
                                      ec.n, ec.dn_off, ec.slot_bytes))
                    throw std::runtime_error("expert cache: more than " + std::to_string(EC_POOLS) + " expert sizes");
                int total_s = 0;
                for (int p = 0; p < ec.n_pools; ++p) {
                    ck(cudaMalloc(&ec.pool[p], (size_t) ec.n[p] * ec.slot_bytes[p]), "expert cache: direct vram pool");
                    c.expert_mem.push_back(ec.pool[p]);
                    c.bytes += (size_t) ec.n[p] * ec.slot_bytes[p];
                    total_s += ec.n[p];
                }
                ec.n_slots = total_s;
            }
            const int p = ec.pool_of[l];
            int slot_in_p = 0;
            for (int ll = 0; ll < l; ++ll)
                if (ec.pool_of[ll] == p)
                    for (int ee = 0; ee < NEXP; ++ee)
                        if (resident[(size_t) ll][(size_t) ee]) ++slot_in_p;
            const int immortal_lim = ec.n[p] > swap_slots ? (ec.n[p] - swap_slots) : 0;
            int need_host = 0;
            int ndirect = 0;
            // A direct row has to be exactly what the plan sized, or the plan cannot hold for this layer any more:
            // expert_rows2 / expert_cols cut these strides from the file and the plan cut them from the file too, so a
            // disagreement means this is not the file the plan was made from, or the arena is smaller than it was told.
            bool lay_direct = direct;
            if (lay_direct) {
                const size_t gs = w.gu_e_stride, ds = w.down_e_stride;
                const size_t pool_dn = p >= 0 && p < EC_POOLS ? ec.dn_off[p] : 0;
                const size_t pool_slot = p >= 0 && p < EC_POOLS ? ec.slot_bytes[p] : 0;
                bool bad = gs == 0 || ds == 0 || p < 0 || p >= ec.n_pools || pool_dn != gs || pool_slot != gs + ds;
                for (int e = 0; !bad && e < NEXP; ++e) {
                    const size_t i = (size_t) l * NEXP + (size_t) e;
                    if (!pp.dir[i]) continue;
                    if (pp.at[i] < 0) { bad = true; break; }
                    const size_t off = (size_t) pp.at[i] + pp.pre[(size_t) l * NCARD + (size_t) my_t];
                    if (off + gs + ds > pp.arena_bytes) bad = true;
                }
                if (bad) {
                    if (NCARD >= 2)
                        // With two cards or more the other loader thread is filling this very plan right now, and two
                        // threads may not trim it between them: bytes one card placed where the other no longer looks
                        // would live in neither VRAM the cards own nor page-locked RAM. Stop the load instead.
                        throw std::runtime_error("fnx: card " + std::to_string(c.dev) + " layer " + std::to_string(l) +
                                                 " is not the expert FNX_L2_DIRECT_LOAD planned: " + std::to_string(gs) + " + " +
                                                 std::to_string(ds) + " bytes, the plan sized " + std::to_string(pool_dn) + " + " +
                                                 std::to_string(pool_slot));
                    std::fprintf(stderr, "fnx: card %d layer %d leaves FNX_L2_DIRECT_LOAD: this expert is %zu + %zu bytes, the plan sized %zu + %zu\n",
                                 c.dev, l, gs, ds, pool_dn, pool_slot);
                    l2::preplan_trim_from(l, "a layer whose expert bytes are not what the plan sized");
                    lay_direct = false;
                }
            }
            int sim_slot = slot_in_p;
            // A zero boot pages nothing here: no expert keeps a page-locked original, and none arrives through the
            // tier's one reused bounce row. Both blocks below are sized from these two counts, so zero of each means
            // neither cudaHostAlloc runs -- which is where the 16.5 s of page-locking of a 118 s load used to be.
            if (!zb) {
                for (int e = 0; e < NEXP; ++e) {
                    const bool res = resident[(size_t) l][(size_t) e] != 0;
                    const bool on_tier = !res && lay_direct && pp.dir[(size_t) l * NEXP + (size_t) e];
                    // one predicate for three loops that must not disagree: src/expert_fill.hpp
                    const fnx::expert_fill::PlaceIn who{res, res && sim_slot < immortal_lim, on_tier};
                    if (res) ++sim_slot;
                    if (on_tier) ++ndirect;   // the tier answers this one: it never needs a page-locked original
                    if (fnx::expert_fill::needs_host_copy(who)) ++need_host;
                }
            }
            const size_t exp_b = w.gu_e_stride + w.down_e_stride;
            char* h_block = nullptr;
            char* d_mapped = nullptr;
            if (need_host > 0) {
                const size_t h_bytes = (size_t) need_host * exp_b;
                const double t_pin = fnx::load_ms();
                ck(cudaHostAlloc((void**) &h_block, h_bytes, cudaHostAllocMapped), "direct loader: host swap buf");
                ck(cudaHostGetDevicePointer((void**) &d_mapped, (void*) h_block, 0), "direct loader: mapped ptr");
                fnx::load_add("model: layer host block cudaHostAlloc (the page-locked originals)", fnx::load_ms() - t_pin, (long long) h_bytes);
                c.host_bytes += h_bytes;
            }
            // The direct rows share one reused block instead: as large as a single expert of this layer, page-locked so
            // the card reads it at full speed, and gone before the next layer starts. Never counted in c.host_bytes -
            // that number is what stays pinned for the run, and this does not.
            char* bounce = nullptr;
            double dsec = 0.0;
            size_t dcopied = 0;
            if (ndirect > 0)
            {
                const double t_pin = fnx::load_ms();
                ck(cudaHostAlloc((void**) &bounce, exp_b, cudaHostAllocPortable), "direct loader: tier bounce");
                fnx::load_add("model: tier bounce cudaHostAlloc (the FNX_L2_DIRECT_LOAD rows only)", fnx::load_ms() - t_pin, (long long) exp_b);
            }
            if (c.cpu_host_gu.size() < (size_t) NL * NEXP) {
                c.cpu_host_gu.resize((size_t) NL * NEXP, nullptr);
                c.cpu_host_dn.resize((size_t) NL * NEXP, nullptr);
            }
            int h_idx = 0;
            const double t_place = fnx::load_ms();
            for (int e = 0; e < NEXP; ++e) {
                // FNX_ZERO_BOOT: nobody is placed on either side of the card -- not into a VRAM seat, not into the
                // page-locked block, not onto the tier. The pool slot still advances for a resident expert, so the
                // seat the residency plan sized stays the seat the engine plans against; only its bytes are missing,
                // and those come when the expert first fires (src/zero_boot.hpp).
                if (zb) {
                    if (resident[(size_t) l][(size_t) e]) ++slot_in_p;
                    continue;
                }
                // FNX_COLD_DIRECT_FILL left the cold experts out of the slab, so a row is found through sidx and not
                // by the expert id. A cold expert has no row here at all (-1), and none of the card paths below runs
                // for it: it is answered from the file, further down this same loop.
                const int slab_row = cold_fill ? sidx[(size_t) e] : e;
                const size_t slab_at = (size_t) (slab_row >= 0 ? slab_row : 0);
                const char* src_gu = (const char*) w.gu_e.p + slab_at * w.gu_e_stride;
                const char* src_dn = (const char*) w.down_e.p + slab_at * w.down_e_stride;
                if (resident[(size_t) l][(size_t) e]) {
                    char* at = ec.pool[p] + (size_t) slot_in_p * ec.slot_bytes[p];
                    ck(cudaMemcpyAsync(at, src_gu, w.gu_e_stride, cudaMemcpyDeviceToDevice, (cudaStream_t)0), "direct loader: vram gu");
                    ck(cudaMemcpyAsync(at + ec.dn_off[p], src_dn, w.down_e_stride, cudaMemcpyDeviceToDevice, (cudaStream_t)0), "direct loader: vram dn");
                    if (slot_in_p < immortal_lim) {
                        hg[e] = at;
                        hd[e] = at + ec.dn_off[p];
                    } else {
                        char* dst_h = h_block + (size_t) h_idx * exp_b;
                        char* dst_d = d_mapped + (size_t) h_idx * exp_b;
                        ++h_idx;
                        ck(cudaMemcpyAsync(dst_h, src_gu, w.gu_e_stride, cudaMemcpyDeviceToHost, (cudaStream_t)0), "direct loader: swap gu");
                        ck(cudaMemcpyAsync(dst_h + w.gu_e_stride, src_dn, w.down_e_stride, cudaMemcpyDeviceToHost, (cudaStream_t)0), "direct loader: swap dn");
                        hg[e] = dst_d;
                        hd[e] = dst_d + w.gu_e_stride;
                        c.cpu_host_gu[(size_t) l * NEXP + e] = dst_h;
                        c.cpu_host_dn[(size_t) l * NEXP + e] = dst_h + w.gu_e_stride;
                    }
                    ++slot_in_p;
                } else {
                    if (lay_direct && pp.dir[(size_t) l * NEXP + (size_t) e]) {
                        // the tier's row, at this card's slice of it: the same pre[] l2_dec and FNX_L2_DYN index with
                        char* dst = pp.arena + (size_t) pp.at[(size_t) l * NEXP + (size_t) e] +
                                    pp.pre[(size_t) l * NCARD + (size_t) my_t];
                        ck(cudaMemcpyAsync(bounce, src_gu, w.gu_e_stride, cudaMemcpyDeviceToHost, (cudaStream_t)0),
                           "direct loader: tier bounce gu");
                        ck(cudaMemcpyAsync(bounce + w.gu_e_stride, src_dn, w.down_e_stride, cudaMemcpyDeviceToHost, (cudaStream_t)0),
                           "direct loader: tier bounce dn");
                        ck(cudaStreamSynchronize((cudaStream_t)0), "direct loader: tier bounce sync");
                        ck(cudaSetDevice(pp.dev), "direct loader: tier device");
                        const auto tbeg = std::chrono::steady_clock::now();
                        const cudaError_t err = cudaMemcpy(dst, bounce, w.gu_e_stride + w.down_e_stride, cudaMemcpyHostToDevice);
                        const auto tend = std::chrono::steady_clock::now();
                        ck(cudaSetDevice(c.dev), "direct loader: own device");
                        ck(err, "direct loader: place on the tier");
                        dsec += std::chrono::duration<double>(tend - tbeg).count();
                        dcopied += w.gu_e_stride + w.down_e_stride;
                        // hgu[i] / hdn[i] and both cpu_host entries stay null on every card, which is what a dropped
                        // expert looks like to every reader: the tier answers it, nobody is holding it host-side
                        continue;
                    }
                    char* dst_h = h_block + (size_t) h_idx * exp_b;
                    char* dst_d = d_mapped + (size_t) h_idx * exp_b;
                    ++h_idx;
                    if (cold_fill) {
                        // straight from the mapping into the pinned block: no slab row, no upload, no copy back out
                        // of the card. The bytes are the bytes the two copies below would have written.
                        if (!fnx::expert_fill::fill_row(fg, e, dst_h))
                            throw std::runtime_error("fnx: card " + std::to_string(c.dev) + " layer " + std::to_string(l) + " expert " +
                                                     std::to_string(e) + " is not answerable from the file: FNX_COLD_DIRECT_FILL stopped");
                    } else {
                        ck(cudaMemcpyAsync(dst_h, src_gu, w.gu_e_stride, cudaMemcpyDeviceToHost, (cudaStream_t)0), "direct loader: cold gu");
                        ck(cudaMemcpyAsync(dst_h + w.gu_e_stride, src_dn, w.down_e_stride, cudaMemcpyDeviceToHost, (cudaStream_t)0),
                           "direct loader: cold dn");
                    }
                    hg[e] = dst_d;
                    hd[e] = dst_d + w.gu_e_stride;
                    c.cpu_host_gu[(size_t) l * NEXP + e] = dst_h;
                    c.cpu_host_dn[(size_t) l * NEXP + e] = dst_h + w.gu_e_stride;
                }
            }
            fnx::load_add("model: layer experts handed to the pools, the host block or the tier", fnx::load_ms() - t_place,
                          (long long) NEXP * (w.gu_e_stride + w.down_e_stride));
            if (zb)
                fnx::load_add("model: zero boot left these expert rows in the file", 0.0,
                              (long long) NEXP * (long long) (w.gu_e_stride + w.down_e_stride));
            const double t_sync = fnx::load_ms();
            ck(cudaStreamSynchronize((cudaStream_t)0), "direct loader: sync (cudaStream_t)0");
            fnx::load_add("model: layer stream sync before the temp slab goes", fnx::load_ms() - t_sync, 0);
            if (bounce) {
                ck(cudaFreeHost(bounce), "direct loader: free tier bounce");
                // one element per card, so the cards' threads never touch the same one while they load in parallel
                l2::preplan_mutable().sec[(size_t) my_t] += dsec;
                l2::preplan_mutable().copied[(size_t) my_t] += dcopied;
            }
            const double t_free = fnx::load_ms();
            ck(cudaFree(w.gu_e.p), "direct loader: free temp gu");
            ck(cudaFree(w.down_e.p), "direct loader: free temp dn");
            fnx::load_add("model: temp expert slab cudaFree", fnx::load_ms() - t_free,
                          (long long) slab_rows * (long long) (w.gu_e_stride + w.down_e_stride));
            c.bytes -= slab_rows * (w.gu_e_stride + w.down_e_stride);
            w.gu_e.p = w.down_e.p = nullptr;
            if (c.dev == 0 && (l == 0 || l == 15 || l == 31 || l == 47)) {
                size_t free_b = 0, total_b = 0;
                cudaMemGetInfo(&free_b, &total_b);
                std::fprintf(stderr, "[DEBUG-FNX] Layer %2d/48 done: card0 gpu_alloc=%.2f GiB, host_pinned=%.2f GiB, free_vram=%.2f GiB%c",
                             l + 1, (double) c.bytes / (1ULL << 30), (double) c.host_bytes / (1ULL << 30), (double) free_b / (1ULL << 30), 10);
                // the same four checkpoints the DEBUG line above already marks, on the loadtrace ruler
                fnx::load_phase(("model: card " + std::to_string(c.dev) + " layer " + std::to_string(l + 1) + " of " +
                                 std::to_string(NL) + " placed").c_str(), t_layer);
                fnx::load_dump("model: counters, this layer");
            }
        } else {
            w.gu_e = up.expert_rows2(L(l, "ffn_gate_exps.weight"), L(l, "ffn_up_exps.weight"), c.ff0, c.ff1, w.gu_e_stride, hg);
            w.down_e = up.expert_cols(L(l, "ffn_down_exps.weight"), c.ff0 / 32, c.ff1 / 32, w.down_e_stride, hd);
        }
        w.sh_gu = up.dense(up.rows2(L(l, "ffn_gate_shexp.weight"), range(c.ff0, c.ff1), L(l, "ffn_up_shexp.weight"), range(c.ff0, c.ff1)));
        w.sh_down = up.dense(up.cols(L(l, "ffn_down_shexp.weight"), range(c.ff0 / 32, c.ff1 / 32)));
        if (!w.sh_gu.s.q || !w.sh_down.s.q) throw std::runtime_error("fnx: the shared expert is not Q8_0");
        if (l == PLE_LAYER) {
            const Tensor& pk = L(l, "ple_key.weight");
            const Tensor& pv = L(l, "ple_value.weight");
            // dense() reads N-wide xq rows and writes D-float rows into b->ple_key, N-float into b->ple_val
            if (pk.ne[0] != N || pk.ne[1] != D)
                throw std::runtime_error("fnx: " + pk.name + " is " + std::to_string(pk.ne[0]) + " by " + std::to_string(pk.ne[1]) +
                                         ", not the " + std::to_string(N) + " by " + std::to_string(D) + " its dense into the ple_key rows reads");
            if (pv.ne[0] != N || pv.ne[1] != N)
                throw std::runtime_error("fnx: " + pv.name + " is " + std::to_string(pv.ne[0]) + " by " + std::to_string(pv.ne[1]) +
                                         ", not the " + std::to_string(N) + " by " + std::to_string(N) + " its dense into the ple_val rows reads");
            c.ple_key = up.dense(up.rows(pk, range(0, (int) pk.ne[1])));
            c.ple_value = up.dense(up.rows(pv, range(0, (int) pv.ne[1])));
            c.ple_norm_key = up.f32(L(l, "ple_norm_key.weight"), D);
            c.ple_norm_query = up.f32(L(l, "ple_norm_query.weight"), D);
            c.ple_norm_conv = up.f32(L(l, "ple_norm_conv.weight"), D);
            const Tensor& pc = L(l, "ple_conv1d.weight");   // k_ple_conv reads w[ch * 4 + k]: 4 a row, D of them
            if (pc.ne[0] != 4 || pc.ne[1] != D)
                throw std::runtime_error("fnx: " + pc.name + " is " + std::to_string(pc.ne[0]) + " by " + std::to_string(pc.ne[1]) +
                                         ", not the 4 by " + std::to_string(D) + " k_ple_conv reads");
            c.ple_conv = up.f32(pc, 4 * D);
        }
        st.done(l);
    }
    c.head_norm = up.f32(st.t(NL, "output_hc_norm.weight"), D);
    c.head_down = up.q8split(st.t(NL, "output_hc_down.weight"));
    c.head_up = up.q8split(st.t(NL, "output_hc_up.weight"));
    c.out = up.dense(up.rows(st.t(NL, "output.weight"), range(c.v0, c.v1)));
    st.done(NL);
    if (!resident.empty()) {   // tracked, so the engine can place them again with more in RAM (Engine: VRAM short)
        const size_t before = c.bytes;
        Up ue{c, store, &c.expert_mem};
        ue.expert_cache(resident, hgu, hdn, arena_score);
        c.expert_bytes = c.bytes - before;
    } else if (host_experts) c.ec_host_gu = hgu, c.ec_host_dn = hdn;   // the holder: placed by a worker
}

// ---------------------------------------------------------------- the draft layer
// Strata's runtime files: dense.txt lines "name kind rows cols offset bytes" into dense.bin (kind q8_0 | bf16 | f32)
struct MtpFiles {
    std::map<std::string, Tensor> t;
    void* base = nullptr;
    size_t size = 0;
#ifdef _WIN32
    void* hfile = nullptr;
    void* hmap = nullptr;
#endif
    std::vector<uint8_t> gate_b, up_b, down_b;   // the experts' blocks: [512][640][2560], [512][640][2560], [512][2560][640]
    uint32_t etype = T_Q4_0;
    Tensor gate, up, down;
    explicit MtpFiles(const std::string& dir) {
#ifdef _WIN32
        HANDLE hf = CreateFileA((dir + "/dense.bin").c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
        if (hf == INVALID_HANDLE_VALUE) throw std::runtime_error("mtp: cannot open " + dir + "/dense.bin");
        LARGE_INTEGER fsz{};
        if (!GetFileSizeEx(hf, &fsz) || fsz.QuadPart <= 0) {
            CloseHandle(hf);
            throw std::runtime_error("mtp: cannot stat " + dir + "/dense.bin");
        }
        HANDLE hm = CreateFileMappingA(hf, nullptr, PAGE_READONLY, 0, 0, nullptr);
        if (!hm) {
            CloseHandle(hf);
            throw std::runtime_error("mtp: cannot map dense.bin");
        }
        base = MapViewOfFile(hm, FILE_MAP_READ, 0, 0, 0);
        if (!base) {
            CloseHandle(hm);
            CloseHandle(hf);
            throw std::runtime_error("mtp: cannot map dense.bin");
        }
        hfile = (void*) hf;
        hmap = (void*) hm;
        size = (size_t) fsz.QuadPart;
#else
        const int fd = ::open((dir + "/dense.bin").c_str(), O_RDONLY);
        if (fd < 0) throw std::runtime_error("mtp: cannot open " + dir + "/dense.bin");
        size = (size_t) lseek(fd, 0, SEEK_END);
        base = mmap(nullptr, size, PROT_READ, MAP_PRIVATE, fd, 0);
        ::close(fd);
        if (base == MAP_FAILED) throw std::runtime_error("mtp: cannot map dense.bin");
#endif
        std::ifstream idx(dir + "/dense.txt");
        if (!idx) throw std::runtime_error("mtp: cannot open " + dir + "/dense.txt");
        std::string line;
        while (std::getline(idx, line)) {
            if (line.empty()) continue;
            std::istringstream is(line);
            std::string name, kind;
            int64_t rows, cols;
            uint64_t off, bytes;
            if (!(is >> name >> kind >> rows >> cols >> off >> bytes)) throw std::runtime_error("mtp: dense.txt: " + line);
            Tensor x;
            x.name = name;
            x.type = kind == "q8_0" ? T_Q8_0 : kind == "bf16" ? T_BF16 : kind == "f32" ? T_F32 : 0xffffffffu;
            if (x.type == 0xffffffffu) throw std::runtime_error("mtp: dense.txt: kind " + kind);
            x.ne[0] = cols;
            x.ne[1] = rows;
            x.n_dims = 2;
            x.data = (const uint8_t*) base + off;
            x.nbytes = bytes;
            if (off + bytes > size || x.row_bytes() * rows != bytes) throw std::runtime_error("mtp: dense.txt: " + name + " does not fit");
            t[name] = x;
        }
        // FNX_MTP_EXPERTS: q2_0 is Strata's experts.bin (unpacked to Q4_0 blocks), q4_0 is tools/mtp_experts.py's
        // experts-q4_0.bin, made from the BF16 checkpoint; the same VRAM either way. Q8_0 drafted exactly as Q4_0 did
        // for ~420 MiB more a card, which the arena's reserve does not count: not offered.
        const char* ex_s = std::getenv("FNX_MTP_EXPERTS");
        const std::string ex = ex_s ? ex_s : "q2_0";   // strata-split: Strata's draft-layer files (mtp/rt), no download; FNX_MTP_EXPERTS=q4_0 for sFNX's
        if (ex == "q2_0") experts(dir + "/experts.bin");
        else if (ex == "q4_0") experts_blocks(dir + "/experts-q4_0.bin", T_Q4_0, 18);
        else throw std::runtime_error("mtp: FNX_MTP_EXPERTS=" + ex + ": q2_0 or q4_0");
        std::fprintf(stderr, "fnx: draft layer experts %s\n", ex.c_str());
        views();
    }
    ~MtpFiles() {
#ifdef _WIN32
        if (base) UnmapViewOfFile(base);
        if (hmap) CloseHandle((HANDLE) hmap);
        if (hfile && hfile != INVALID_HANDLE_VALUE) CloseHandle((HANDLE) hfile);
#else
        if (base) munmap(base, size);
#endif
    }
    const Tensor& operator[](const std::string& n) const {
        const auto it = t.find(n);
        if (it == t.end()) throw std::runtime_error("mtp: " + n + " is missing");
        return it->second;
    }
    // experts.bin: per expert codes (gate/up rows interleaved, 640 B each; then 2560 down rows of 160 B), then the
    // fp16 scales (gate/up rows, 40 each; down rows, 10 each). Q2_0: value j of a 64-value block is code j (byte j / 4,
    // bits 2 (j % 4)) minus one, times the scale. Q4_0 keeps 32 values per block: nibble = code + 7 (value i low,
    // i + 16 high), the same scale for both halves of a Q2_0 block.
    void experts(const std::string& path) {
        constexpr int H = N, F = FF, NE = NEXP;
        constexpr size_t ROW_GU = H / 4, ROW_D = F / 4, SC_GU = H / 64, SC_D = F / 64;
        constexpr size_t O_D = 2ull * F * ROW_GU, O_GS = O_D + (size_t) H * ROW_D, O_DS = O_GS + 2ull * F * SC_GU * 2;
        constexpr size_t BLOB = O_DS + (size_t) H * SC_D * 2;
#if !FNX_27B
        static_assert(BLOB == 1382400, "Strata's Q2_0 expert blob");
#endif
        std::FILE* f = std::fopen(path.c_str(), "rb");
        if (!f) throw std::runtime_error("mtp: cannot open " + path);
        const size_t qrow_gu = (size_t) H / 32 * 18, qrow_d = (size_t) F / 32 * 18;
        gate_b.resize((size_t) NE * F * qrow_gu);
        up_b.resize((size_t) NE * F * qrow_gu);
        down_b.resize((size_t) NE * H * qrow_d);
        etype = T_Q4_0;
        std::vector<uint8_t> blob(BLOB);
        // one row of n values: codes (n / 4 bytes) and n / 64 scales -> n / 32 Q4_0 blocks
        auto row = [](const uint8_t* codes, const uint8_t* scales, int n, uint8_t* out) {
            for (int b = 0; b < n / 64; ++b) {
                uint16_t d;
                std::memcpy(&d, scales + b * 2, 2);
                const uint8_t* c = codes + b * 16;
                auto code = [&](int j) { return (c[j / 4] >> (2 * (j % 4))) & 3; };
                for (int h = 0; h < 2; ++h) {
                    uint8_t* o = out + (size_t) (2 * b + h) * 18;
                    std::memcpy(o, &d, 2);
                    for (int i = 0; i < 16; ++i)
                        o[2 + i] = (uint8_t) ((code(32 * h + i) + 7) | ((code(32 * h + 16 + i) + 7) << 4));
                }
            }
        };
        for (int e = 0; e < NE; ++e) {
            if (std::fread(blob.data(), 1, BLOB, f) != BLOB) {
                std::fclose(f);
                throw std::runtime_error("mtp: experts.bin is truncated");
            }
            for (int r = 0; r < F; ++r) {
                row(&blob[(2 * r) * ROW_GU], &blob[O_GS + (2 * r) * SC_GU * 2], H, &gate_b[((size_t) e * F + r) * qrow_gu]);
                row(&blob[(2 * r + 1) * ROW_GU], &blob[O_GS + (2 * r + 1) * SC_GU * 2], H, &up_b[((size_t) e * F + r) * qrow_gu]);
            }
            for (int r = 0; r < H; ++r)
                row(&blob[O_D + r * ROW_D], &blob[O_DS + r * SC_D * 2], F, &down_b[((size_t) e * H + r) * qrow_d]);
        }
        std::fclose(f);
    }
    // experts-q4_0.bin / experts-q8_0.bin: gate, up, down, each [512][rows] rows of 32-value blocks of `bb` bytes
    void experts_blocks(const std::string& path, uint32_t type, size_t bb) {
        const size_t qrow_gu = (size_t) N / 32 * bb, qrow_d = (size_t) FF / 32 * bb;
        gate_b.resize((size_t) NEXP * FF * qrow_gu);
        up_b.resize((size_t) NEXP * FF * qrow_gu);
        down_b.resize((size_t) NEXP * N * qrow_d);
        etype = type;
        std::FILE* f = std::fopen(path.c_str(), "rb");
        if (!f) throw std::runtime_error("mtp: cannot open " + path + " (tools/mtp_experts.py makes it)");
        const bool ok = std::fread(gate_b.data(), 1, gate_b.size(), f) == gate_b.size() &&
                        std::fread(up_b.data(), 1, up_b.size(), f) == up_b.size() &&
                        std::fread(down_b.data(), 1, down_b.size(), f) == down_b.size() && std::fgetc(f) == EOF;
        std::fclose(f);
        if (!ok) throw std::runtime_error("mtp: " + path + " is not " + std::to_string(gate_b.size() * 2 + down_b.size()) + " bytes");
    }
    void views() {
        constexpr int H = N, F = FF;
        auto view = [this](const char* name, std::vector<uint8_t>& v, int64_t cols, int64_t rows) {
            Tensor x;
            x.name = name;
            x.type = etype;
            x.ne[0] = cols;
            x.ne[1] = rows;
            x.ne[2] = NEXP;
            x.n_dims = 3;
            x.data = v.data();
            x.nbytes = v.size();
            return x;
        };
        gate = view("mtp gate", gate_b, H, F);
        up = view("mtp up", up_b, H, F);
        down = view("mtp down", down_b, F, H);
    }
};

void free_mtp_cards(std::vector<MtpCard>& cards) {
    for (MtpCard& mc : cards) {
        if (mc.allocs.empty()) continue;
        if (cudaSetDevice(mc.dev) != cudaSuccess) std::fprintf(stderr, "mtp: cudaSetDevice(%d) failed while freeing\n", mc.dev);
        for (size_t i = 0; i < mc.allocs.size(); ++i) {
            const cudaError_t e = cudaFree(mc.allocs[i]);
            if (e == cudaSuccess) continue;
            cudaGetLastError();
            cudaPointerAttributes at{};
            const cudaError_t ea = cudaPointerGetAttributes(&at, mc.allocs[i]);
            cudaGetLastError();
            std::fprintf(stderr, "mtp: card %d: cudaFree of allocation %zu of %zu (%p) failed: %s (%s); the pointer: %s, type %d, device %d\n",
                         mc.dev, i, mc.allocs.size(), mc.allocs[i], cudaGetErrorName(e), cudaGetErrorString(e),
                         ea == cudaSuccess ? "known" : cudaGetErrorName(ea), (int) at.type, at.device);
        }
        mc.allocs.clear();
    }
}

void load_mtp_card(const Model& m, const MtpFiles& f, const CardW& c, const std::vector<int>& vocab, MtpCard& mc) {
    ck(cudaSetDevice(c.dev), "cudaSetDevice");
    CardW sink;   // Up counts bytes into a CardW
    sink.dev = c.dev;
    mc.dev = c.dev;
    Up up{sink, nullptr, &mc.allocs};
    auto bf16_of = [&](const Tensor& t) {
        if (t.type != T_BF16) throw std::runtime_error("mtp: " + t.name + " is not bf16");
        return (const uint16_t*) t.data;
    };
    auto q8 = [&](const char* name) { return up.q8split_bf16(bf16_of(f[name]), (size_t) f[name].ne[0] * f[name].ne[1]); };
    std::vector<int> qrows, kvrows, woblocks;
    for (int h = c.q0; h < c.q0 + c.nq; ++h) {
        for (int i = 0; i < 2 * HD; ++i) qrows.push_back(h * 2 * HD + i);
        for (int b = 0; b < HD / 32; ++b) woblocks.push_back(h * HD / 32 + b);
    }
    for (int h = c.kv0; h < c.kv0 + c.nkv; ++h)
        for (int i = 0; i < HD; ++i) kvrows.push_back(h * HD + i);
    // the K/V cache is split by position: every card projects q for every head and k/v for both KV heads
    std::vector<int> qrows_all, kvrows_all;
    for (int i = 0; i < NQH * 2 * HD; ++i) qrows_all.push_back(i);
    for (int i = 0; i < NKVH * HD; ++i) kvrows_all.push_back(i);
    LayerW& w = mc.L;
    const char* hp[2] = {"attn_hyper_connection.", "mlp_hyper_connection."};
    for (int h = 0; h < 2; ++h) {
        const std::string p = hp[h];
        w.hc_norm[h] = up.f32(f[p + "hc_norm.weight"], D);
        w.hc_down[h] = q8((p + "input_mix_weight_down.weight").c_str());
        w.hc_up[h] = q8((p + "input_mix_weight_up.weight").c_str());
        const Tensor& inj = f[p + "block_inject_weight.weight"];
        w.hc_inj[h] = up.put<uint16_t>(bf16_of(inj), inj.nbytes);
    }
    {   // the router's rows, then the shared expert's gate, as f32
        const Tensor &r = f["mlp.gate.weight"], &sg = f["mlp.shared_expert_gate.weight"];
        if (r.ne[1] != NEXP || r.ne[0] != N)
            throw std::runtime_error("mtp: mlp.gate.weight is " + std::to_string(r.ne[0]) + " by " + std::to_string(r.ne[1]) +
                                     ", not the " + std::to_string(N) + " by " + std::to_string(NEXP) + " the router reads");
        if (sg.ne[0] != N || sg.ne[1] != 1)
            throw std::runtime_error("mtp: mlp.shared_expert_gate.weight is " + std::to_string(sg.ne[0]) + " by " +
                                     std::to_string(sg.ne[1]) + ", not the " + std::to_string(N) + " by 1 it reads");
        std::vector<float> h((size_t) (NEXP + 1) * N);
        const uint16_t* a = bf16_of(r);
        for (size_t i = 0; i < (size_t) NEXP * N; ++i) { const uint32_t u = (uint32_t) a[i] << 16; std::memcpy(&h[i], &u, 4); }
        const uint16_t* b = bf16_of(sg);
        for (size_t i = 0; i < (size_t) N; ++i) { const uint32_t u = (uint32_t) b[i] << 16; std::memcpy(&h[(size_t) NEXP * N + i], &u, 4); }
        w.router = up.put<float>(h.data(), h.size() * 4);
    }
    w.wq = up.dense(up.rows(f["self_attn.q_proj.weight"], qrows_all));
    w.wk = up.dense(up.rows(f["self_attn.k_proj.weight"], kvrows_all));
    w.wv = up.dense(up.rows(f["self_attn.v_proj.weight"], kvrows_all));
    w.wo = up.dense(up.cols(f["self_attn.o_proj.weight"], woblocks));
    w.q_norm = up.f32(f["self_attn.q_norm.weight"], HD);
    w.k_norm = up.f32(f["self_attn.k_norm.weight"], HD);
    const Tensor& iqk = f["self_attn.indexer.index_qk_proj.weight"];
    if (iqk.ne[1] != (QSA_HEADS + 1) * QSA_KEY || iqk.ne[0] != N)
        throw std::runtime_error("mtp: " + iqk.name + " is " + std::to_string(iqk.ne[0]) + " by " + std::to_string(iqk.ne[1]) + ", not the " +
                                 std::to_string(N) + " by " + std::to_string((QSA_HEADS + 1) * QSA_KEY) + " (queries then key) it reads");
    w.idx_qk = up.dense(up.rows(iqk, range(0, (QSA_HEADS + 1) * QSA_KEY)));
    w.idx_qn = up.f32(f["self_attn.indexer.q_layernorm.weight"], QSA_KEY);
    w.idx_kn = up.f32(f["self_attn.indexer.k_layernorm.weight"], QSA_KEY);
    w.gu_e = up.expert_rows2(f.gate, f.up, c.ff0, c.ff1, w.gu_e_stride);
    w.down_e = up.expert_cols(f.down, c.ff0 / 32, c.ff1 / 32, w.down_e_stride);
    w.sh_gu = up.dense(up.rows2(f["mlp.shared_expert.gate_proj.weight"], range(c.ff0, c.ff1), f["mlp.shared_expert.up_proj.weight"],
                                range(c.ff0, c.ff1)));
    w.sh_down = up.dense(up.cols(f["mlp.shared_expert.down_proj.weight"], range(c.ff0 / 32, c.ff1 / 32)));
    mc.fc_emb = up.dense(up.rows(f["fc_embedding.weight"], range(0, N)));
    mc.fc_hid = up.dense(up.rows(f["fc_hidden.weight"], range(0, N)));
    mc.norm_emb = up.f32(f["pre_fc_norm_embedding.weight"], N);
    mc.norm_hid = up.f32(f["pre_fc_norm_hidden.weight"], D);
    mc.mix_norm = up.f32(f["hyper_connection_mixer.hc_norm.weight"], D);
    mc.mix_down = q8("hyper_connection_mixer.input_mix_weight_down.weight");
    mc.mix_up = q8("hyper_connection_mixer.input_mix_weight_up.weight");
    std::vector<int> rows(vocab.begin() + mc.dv0, vocab.begin() + mc.dv1);
    mc.head = up.dense(up.rows(*m.g.find("output.weight"), rows));
    for (const DW* d : {&mc.head, &w.wq, &w.wk, &w.wv, &w.wo, &w.idx_qk, &w.sh_gu, &w.sh_down, &mc.fc_emb, &mc.fc_hid})
        if (!d->s.q) throw std::runtime_error("mtp: a projection is not Q8_0");
}

// The dynamic draft frame (FNX_DYN_DRAFT, dyn_draft.hpp). The draft head reads M_card rows of output.weight
// and never more, so which ids those rows hold is a choice; here it is made once, at start-up, by the same policy that
// will go on making it while the run answers (Engine::dd_boundary). Three things are decided together:
//
//   * the frame's size: M rows over every card, so ceil(M / NCARD) a card, fixed from here to the end of the process.
//     A card holds m_card(c) = min(that, v1 - v0) rows, so a card whose slice is smaller than the frame is not asked
//     for rows it does not have.
//   * the ids: the policy chooses only inside [v0, v1), the rows this card's output slice actually holds, so a script
//     that sits mostly on one card costs that card's rows and not the other's (dyn_draft_core.hpp's tiers).
//   * the order: the head's row i is vocab[dv0 + i], and dv0 = the card's offset in the flat frame. That is the same
//     relation mtp_attach builds draft_index_ from, so argmax's index, the penalties' indexes and the draft vocabulary
//     all keep agreeing after a swap without a single extra table.
//
// The head is built with exactly those rows, which is why nothing about the captured graph moves: the row count, the
// buffer and its pointers are the ones the capture saw. A run that does not set the knob gets null here and, with it,
// the vocabulary file's own rows, split evenly: nothing else in this function runs.
//
// Fail-closed, and never fatal: no meta the engine can trust (no FNX_DYN_DRAFT_META, a GGUF with no tokenizer, a meta
// for another vocabulary size), or a card range the meta does not cover, and the draft head is built as it always was,
// with one line saying why. A measuring knob is not a reason a serving engine fails to start.
std::shared_ptr<dd::Policy> mtp_dyn(const Model& m, std::vector<int>& vocab, std::vector<MtpCard>& cards) {
    auto off = [](const std::string& why) {
        if (!why.empty()) std::fprintf(stderr, "fnx: mtp: dyn_draft: off: %s%c", why.c_str(), 10);
        return nullptr;
    };
    const dd::Knobs& k = dd::knobs();
    if (!k.on) return off(k.note);   // the note carries a bad FNX_DYN_DRAFT_M, which is worth one line even though the default is off
    dd::Meta meta;
    std::string why;
    const std::vector<std::string>* toks = m.g.has_tokens() ? &m.g.tokens() : nullptr;
    if (!dd::resolve_meta(toks, vocab, m.vocab, meta, why)) return off(why);
    dd::Cfg cfg;
    cfg.M = (int) k.M;
    std::vector<std::pair<int, int>> ranges((size_t) NCARD);
    for (int c = 0; c < NCARD; ++c) ranges[(size_t) c] = {m.cards[c].v0, m.cards[c].v1};
    auto p = std::make_shared<dd::Policy>();
    if (!p->init(meta, cfg, ranges, vocab, why)) return off(why);
    p->prime();   // the rows the draft head is about to load, named: no swap, because no byte has to move
    if ((int) p->flat().size() <= 0) return off("the frame has no rows at all");
    vocab.assign(p->flat().begin(), p->flat().end());
    for (int c = 0; c < NCARD; ++c) {
        cards[(size_t) c].dv0 = (int) p->offset(c);
        cards[(size_t) c].dv1 = cards[(size_t) c].dv0 + p->m_card(c);
    }
    return p;
}

}  // namespace

// One card's pool geometry, from the file's sizes rather than from tensors. The loader below used to inline this
// (rev.15 direct loader); l2_offload needs the same numbers before any tensor exists, so it is a function now and
// both callers get the same first-seen pooling rule expert_cache() derives from LayerW's strides.
// model.hpp declares it and l2_offload calls it before a single tensor of this model exists, so the definition
// keeps external linkage and lives outside the anonymous namespace above.
bool ec_pool_geometry(const std::vector<std::vector<char>>& resident, size_t ff_slice,
                      const std::vector<std::pair<size_t, size_t>>& layer_exp_sizes, int pool_of[NL], int& n_pools,
                      int s0[EC_POOLS], int n[EC_POOLS], size_t dn_off[EC_POOLS], size_t slot_bytes[EC_POOLS]) {
    if (layer_exp_sizes.size() != (size_t) NL || resident.size() != (size_t) NL) return false;
    std::vector<std::pair<size_t, size_t>> psizes;
    for (int ll = 0; ll < NL; ++ll) {
        const std::pair<size_t, size_t> s{
            layer_exp_sizes[(size_t) ll].first * ff_slice / FF,
            layer_exp_sizes[(size_t) ll].second * ff_slice / FF
        };
        auto it = std::find(psizes.begin(), psizes.end(), s);
        if (it == psizes.end()) {
            if (psizes.size() == (size_t) EC_POOLS) return false;
            psizes.push_back(s);
            it = psizes.end() - 1;
        }
        pool_of[ll] = (int) (it - psizes.begin());
    }
    n_pools = (int) psizes.size();
    int total_s = 0;
    for (int p = 0; p < n_pools; ++p) {
        s0[p] = total_s;
        int cnt = 0;
        for (int ll = 0; ll < NL; ++ll)
            if (pool_of[ll] == p)
                for (int ee = 0; ee < NEXP; ++ee)
                    if (resident[(size_t) ll][(size_t) ee]) ++cnt;
        n[p] = cnt;
        total_s += cnt;
        dn_off[p] = psizes[(size_t) p].first;
        slot_bytes[p] = psizes[(size_t) p].first + psizes[(size_t) p].second;
    }
    return true;
}

#if FNX_27B
// the 27B's draft head: this card's rows of output.weight for its share of the draft vocabulary (the layer itself came
// with the model). dir names where the layer comes from, so a Flash-Next runtime directory in a 27B config fails here
Mtp::Mtp(const Model& m, const std::string& dir, const std::string& vocab_file) {
    if (dir != "nextn") throw std::runtime_error("mtp: the 27B's draft layer is the GGUF's own: its directory is \"nextn\", not \"" + dir + "\"");
    if (vocab_file.empty()) throw std::runtime_error("mtp: the 27B needs a draft vocabulary file");
    {
        std::FILE* f = std::fopen(vocab_file.c_str(), "rb");
        if (!f) throw std::runtime_error("mtp: cannot open " + vocab_file);
#ifdef _WIN32
        struct _stat64 stb{};
        const int st_ok = _fstat64(_fileno(f), &stb);
#else
        struct stat stb{};
        const int st_ok = fstat(fileno(f), &stb);
#endif
        if (st_ok != 0 || stb.st_size % 4 != 0) {
            std::fclose(f);
            throw std::runtime_error("mtp: " + vocab_file + " is not whole int32 token ids (" + std::to_string((long long) stb.st_size) + " bytes)");
        }
        int32_t id;
        while (std::fread(&id, 4, 1, f) == 1) vocab.push_back(id);
        const bool io_bad = std::ferror(f) != 0;
        std::fclose(f);
        if (io_bad || vocab.size() * 4 != (size_t) stb.st_size)
            throw std::runtime_error("mtp: " + vocab_file + " stopped at " + std::to_string(vocab.size() * 4) +
                                     " of its " + std::to_string((long long) stb.st_size) + " bytes");
        if (vocab.empty()) throw std::runtime_error("mtp: " + vocab_file + " is empty");
        for (int id2 : vocab)
            if (id2 < 0 || id2 >= m.vocab) throw std::runtime_error("mtp: " + vocab_file + " holds a token outside the vocabulary");
    }
    cards.resize(NCARD);
    const int step = ((int) vocab.size() + NCARD - 1) / NCARD;
    dyn = mtp_dyn(m, vocab, cards);   // FNX_DYN_DRAFT: null and nothing moved unless the knob is on
    std::vector<std::thread> th;
    std::vector<std::string> errs(NCARD);
    for (int c = 0; c < NCARD; ++c) {
        if (!dyn) {
            cards[c].dv0 = std::min((int) vocab.size(), c * step);
            cards[c].dv1 = std::min((int) vocab.size(), (c + 1) * step);
        }
        th.emplace_back([&, c] {
            try {
                MtpCard& mc = cards[c];
                ck(cudaSetDevice(m.cards[c].dev), "cudaSetDevice");
                CardW sink;   // Up counts bytes into a CardW
                sink.dev = mc.dev = m.cards[c].dev;
                Up up{sink, nullptr, &mc.allocs};
                mc.head = up.dense(up.rows(*m.g.find("output.weight"), std::vector<int>(vocab.begin() + mc.dv0, vocab.begin() + mc.dv1)));
                if (!mc.head.s.q) throw std::runtime_error("mtp: output.weight is not Q8_0");
            } catch (const std::exception& e) { errs[c] = e.what(); }
        });
    }
    for (auto& t : th) t.join();
    for (int c = 0; c < NCARD; ++c)
        if (!errs[c].empty()) {
            free_mtp_cards(cards);
            throw std::runtime_error("mtp card " + std::to_string(c) + ": " + errs[c]);
        }
}
#else
Mtp::Mtp(const Model& m, const std::string& dir, const std::string& vocab_file) {
    {
        const std::string vf = vocab_file.empty() ? dir + "/draft_vocab.bin" : vocab_file;
        std::FILE* f = std::fopen(vf.c_str(), "rb");
        if (!f) throw std::runtime_error("mtp: cannot open " + vf);
#ifdef _WIN32
        struct _stat64 stb{};
        const int st_ok = _fstat64(_fileno(f), &stb);
#else
        struct stat stb{};
        const int st_ok = fstat(fileno(f), &stb);
#endif
        if (st_ok != 0 || stb.st_size % 4 != 0) {
            std::fclose(f);
            throw std::runtime_error("mtp: " + vf + " is not whole int32 token ids (" + std::to_string((long long) stb.st_size) + " bytes)");
        }
        int32_t id;
        while (std::fread(&id, 4, 1, f) == 1) vocab.push_back(id);
        const bool io_bad = std::ferror(f) != 0;
        std::fclose(f);
        if (io_bad || vocab.size() * 4 != (size_t) stb.st_size)
            throw std::runtime_error("mtp: " + vf + " stopped at " + std::to_string(vocab.size() * 4) +
                                     " of its " + std::to_string((long long) stb.st_size) + " bytes");
        if (vocab.empty()) throw std::runtime_error("mtp: " + vf + " is empty");
        for (int id2 : vocab)
            if (id2 < 0 || id2 >= m.vocab) throw std::runtime_error("mtp: " + vf + " holds a token outside the vocabulary");
    }
    const MtpFiles files(dir);
    cards.resize(NCARD);
    const int step = ((int) vocab.size() + NCARD - 1) / NCARD;
    dyn = mtp_dyn(m, vocab, cards);   // FNX_DYN_DRAFT: null and nothing moved unless the knob is on
    for (int c = 0; c < NCARD; ++c) {
        if (!dyn) {
            cards[c].dv0 = std::min((int) vocab.size(), c * step);
            cards[c].dv1 = std::min((int) vocab.size(), (c + 1) * step);
        }
    }
    std::vector<std::thread> th;
    std::vector<std::string> errs(NCARD);
    for (int c = 0; c < NCARD; ++c)
        th.emplace_back([&, c] {
            try { load_mtp_card(m, files, m.cards[c], vocab, cards[c]); } catch (const std::exception& e) { errs[c] = e.what(); }
        });
    for (auto& t : th) t.join();
    for (int c = 0; c < NCARD; ++c)
        if (!errs[c].empty()) {
            free_mtp_cards(cards);   // no destructor runs for a constructor that throws
            throw std::runtime_error("mtp card " + std::to_string(c) + ": " + errs[c]);
        }
}
#endif

Mtp::~Mtp() { free_mtp_cards(cards); }

// A file whose routed experts the engine has no kernel for is refused here, in one plain line, before anything is read into RAM or placed on
// the cards (the app's rule, strata_control/split_engine.py, refuses it earlier; this is the same check for a start that skipped the rule). The
// server then starts the normal layer split. Q2_0 is not listed: the Gguf has already repacked it to Q4_0.
static void check_supported(const Gguf& g) {
    const uint32_t ok[] = {T_Q4_K, T_Q5_K, T_Q5_1, T_Q8_0, T_Q4_0, T_IQ4_NL, T_IQ4_XS, T_IQ3_S, T_IQ3_XXS, T_IQ2_S};
    for (const auto& kv : g.tensors()) {
        const std::string& n = kv.first;
        if (n.find("_exps.weight") == std::string::npos || n.find("shexp") != std::string::npos) continue;
        if (std::find(std::begin(ok), std::end(ok), kv.second.type) == std::end(ok))
            throw std::runtime_error("the all-cards split engine does not read this model's routed experts (" + n + " is ggml type " +
                                     std::to_string(kv.second.type) + "); use the normal layer split");
    }
}

Model::Model(const std::string& path, Load how, Store* store, const std::string* image) : g(path) {
    const double t_ctor = fnx::load_ms();   // the ruler's zero is main's: this says where the model's own share begins
    // the cards first: reading the embeddings into RAM below takes seconds on a cold cache
    {
        int ndev = 0;
        ck(cudaGetDeviceCount(&ndev), "cudaGetDeviceCount");
        // a build for another count than the cards it is given is a config or build mistake (a 2-card binary on
        // prod's three would serve, slower): CUDA_VISIBLE_DEVICES (the config's "gpu") must name exactly NCARD
        // ... plus, when FNX_L2_GPU asks for one, the spare card the expert tier lives on (l2_offload.hpp): the tensor
        // parallel path still runs on exactly NCARD of them, check_cards() only looks at devs below NCARD
        const int want_ndev = NCARD + (l2::requested_device() >= 0 ? 1 : 0);
        if (ndev != want_ndev)
            throw std::runtime_error("fnx: built for " + std::to_string(NCARD) + " cards (FNX_NCARD), " + std::to_string(ndev) +
                                     " visible: set CUDA_VISIBLE_DEVICES (a config's \"gpu\") to " + std::to_string(want_ndev) +
                                     " of them" + (l2::requested_device() >= 0 ? " (NCARD plus FNX_L2_GPU)" : "") +
                                     ", or build for " + std::to_string(ndev) + " (make FNX_NCARD=" + std::to_string(ndev) + ")");
        check_cards();
    }
    check_supported(g);
#if FNX_27B
    const std::string p = "qwen35.";
    // block_count holds the draft (nextn) layer too
    if (g.i(p + "block_count") != NL + g.i(p + "nextn_predict_layers") || g.i(p + "nextn_predict_layers") != 1 ||
        g.i(p + "embedding_length") != N || g.i(p + "feed_forward_length") != FFD || g.i(p + "ssm.group_count") != NKH ||
        g.i(p + "ssm.time_step_rank") != NVH || g.i(p + "attention.head_count") != NQH ||
        g.i(p + "attention.head_count_kv") != NKVH || g.i(p + "full_attention_interval") != 4 ||
        g.i(p + "attention.key_length") != HD || g.i(p + "attention.value_length") != HD || g.i(p + "ssm.state_size") != HS ||
        g.i(p + "ssm.inner_size") != NVH * HS || g.i(p + "ssm.conv_kernel") != 4 || g.i(p + "rope.dimension_count") != NROT)
        throw std::runtime_error("27b: this GGUF's geometry is not Qwen3.8-27B's");
#else
    const std::string p = "qwen4exp.";
    if (g.i(p + "block_count") != NL || g.i(p + "embedding_length") != N || g.i(p + "expert_count") != NEXP ||
        g.i(p + "ssm.group_count") != NKH || g.i(p + "ssm.time_step_rank") != NVH || g.i(p + "attention.head_count") != NQH ||
        g.i(p + "attention.head_count_kv") != NKVH || g.i(p + "hyper_connection.count") != HC ||
        g.i(p + "hyper_connection.low_rank") != LR || g.i(p + "expert_feed_forward_length") != FF ||
        g.i(p + "attention.indexer.head_count") != QSA_HEADS || g.i(p + "attention.indexer.key_length") != QSA_KEY ||
        g.i(p + "attention.indexer.top_k") != QSA_TOP_K || g.i(p + "expert_used_count") != TOPK ||
        g.i(p + "rope.dimension_count") != NROT)
        throw std::runtime_error("fnx: this GGUF's geometry is not Flash-Next's");
    // the shared expert is split by the routed experts' ff ranges (CardW ff0, ff1)
    for (int l = 0; l < NL; ++l) {
        const std::string b = "blk." + std::to_string(l) + ".";
        if (g.t(b + "ffn_gate_shexp.weight").ne[1] != FF || g.t(b + "ffn_up_shexp.weight").ne[1] != FF || g.t(b + "ffn_down_shexp.weight").ne[0] != FF)
            throw std::runtime_error("fnx: layer " + std::to_string(l) + "'s shared expert is not " + std::to_string(FF) + " wide");
    }
#endif
    eps = (float) g.f(p + "attention.layer_norm_rms_epsilon");
    rope_base = (float) g.f(p + "rope.freq_base");
    // the trained length bounds the context (Engine refuses past it, or past it x FNX_ROPE_SCALE), so a model must name it
    {
        const int64_t n = g.i(p + "context_length");
        if (n <= 0 || n > INT32_MAX) throw std::runtime_error("fnx: " + p + "context_length " + std::to_string(n) + " is not a context length");
        ctx_train = (int) n;
    }
    // the model's own rotary scaling, which Engine runs by default (choose_rope); what sFNX cannot follow throws here
    {
        const ModelRope mr = model_rope(g, p);
        yarn_factor = mr.yarn_factor;
        yarn_orig = mr.yarn_orig;
    }
    tok_embd = &g.t("token_embd.weight");
#if FNX_27B
    if (tok_embd->type != T_Q8_0) throw std::runtime_error("27b: token_embd.weight is not Q8_0 (the host's embedding reads Q8_0)");
    vocab = (int) tok_embd->ne[1];
    if (g.t("output.weight").ne[1] != vocab || g.t("output.weight").ne[0] != N)
        throw std::runtime_error("27b: output.weight is not [" + std::to_string(N) + "][" + std::to_string(vocab) + "] (token_embd's vocabulary)");
    {   // the host gathers its rows every window: a row read from the disk costs milliseconds, so keep it in RAM
        const auto t0 = std::chrono::steady_clock::now();
        const bool all = lock_tables({tok_embd}).empty();
        std::fprintf(stderr, "27b: %s (%.1f GB) %s in RAM in %.1f s\n", tok_embd->name.c_str(), tok_embd->nbytes / 1e9, all ? "locked" : "read",
                     std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
    }
#else
    ple_table = &g.t("per_layer_token_embd.weight");
    if (tok_embd->type != T_Q8_0) throw std::runtime_error("fnx: token_embd.weight is not Q8_0 (the host's embedding reads Q8_0)");
    if (ple_table->type != T_IQ4_NL && ple_table->type != T_Q8_0)
        throw std::runtime_error("fnx: per_layer_token_embd.weight is neither IQ4_NL nor Q8_0 (the host's PLE rows read those)");
    vocab = (int) tok_embd->ne[1];
    // the host gathers rows of these two every window: a row read from the disk costs milliseconds, so keep them in RAM
    {
        const double t_lock = fnx::load_ms();
        const auto t0 = std::chrono::steady_clock::now();
        // the PLE table first: the host reads about 24 scattered rows of it a token against one row of the token embedding, so when only part fits it is the part
        // that matters (measured on 2x A6000: with the unlocked pages dropped, locking the token embedding alone left prompts at 160 tokens/s, 4K, against 2,996 locked)
        // FNX_MLOCK_AFTER_DROP: hold the tier's expected hand-back out of the account for now, and keep what each table
        // got, so engine.cu can lock the rest the moment drop_host has given that RAM back (Model::lock_after_drop).
        const bool pre = table_prefault();
        // Step 8z generalized M2 (revision 2.4). The order stays the one the note above measured, and the small table
        // gets a floor instead: with an 8 GiB account the old split handed 8.00 GiB to the PLE and none of it to
        // token_embd.weight (memlock.hpp's prefix rule), and the row the host gathers once a token has been faulting
        // for the rest of the run. A floor of 322.1 MiB -- 1.2% of the pair, and the whole of that table -- is the
        // same answer either way round, so no measurement had to be re-traded to get it. FNX_MLOCK_TOK_MIN_MIB=0
        // puts the old split back exactly; FNX_MLOCK_ORDER=tok,ple is there for the A/B the design asks for.
        const bool tok_first = mlock_order_tok_first();
        const std::vector<const Tensor*> ts = tok_first ? std::vector<const Tensor*>{tok_embd, ple_table}
                                                        : std::vector<const Tensor*>{ple_table, tok_embd};
        const uint64_t tok_floor = mlock_tok_floor_bytes(*tok_embd);
        std::vector<uint64_t> floors(ts.size(), 0);
        for (size_t k = 0; k < ts.size(); ++k)
            floors[k] = ts[k] == tok_embd ? tok_floor : 0;
        const bool all =
            lock_tables(ts, (uint64_t) (drop_credit_gib() * (1ull << 30)), &table_locks, pre, &floors).empty();
        // The planner's second half needs the same two numbers this line prints, and reads them from here rather than
        // measuring them again: the host RAM plan (fnx::mem::plan) is what decides the pools' bound seconds later, and
        // a plan built on a table size it invented is a plan nobody can check (fnx::mem::note_model_tables).
        fnx::mem::note_model_tables((double) tok_embd->nbytes / (double) fnx::mem::kPlanGib,
                                    (double) ple_table->nbytes / (double) fnx::mem::kPlanGib, NCARD);
        // "read" is the truth only when the read-in happened. Off, the line says what the run did instead, so a reader
        // of one log line is not told 29.5 GB came into RAM when the account locked 2 GiB of it and nothing else.
        std::fprintf(stderr, "fnx: %s and %s (%.1f GB) %s in RAM in %.1f s\n", tok_embd->name.c_str(), ple_table->name.c_str(),
                     (tok_embd->nbytes + ple_table->nbytes) / 1e9,
                     all ? "locked" : (pre ? "read" : "left to demand paging"),
                     std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
        if (!all && tok_floor != 0)
            std::fprintf(stderr, "fnx: word tables: token_embd.weight keeps its first %.1f MiB of the account no matter"
                                 " what the budget says (FNX_MLOCK_TOK_MIN_MIB=%s), the rest of it follows FNX_MLOCK_ORDER=%s\n",
                         (double) std::min<uint64_t>(tok_floor, (uint64_t) tok_embd->nbytes) / (1024.0 * 1024.0),
                         std::getenv("FNX_MLOCK_TOK_MIN_MIB") ? std::getenv("FNX_MLOCK_TOK_MIN_MIB") : "auto",
                         tok_first ? "tok,ple" : "ple,tok");
        fnx::load_phase("model: word tables read and page-locked (token_embd + PLE)", t_lock);
    }
    for (int64_t v : g.ia(p + "ple.layer_multipliers")) ple_mult.push_back((uint64_t) v);
    for (int64_t v : g.ia(p + "ple.head_offsets")) ple_off.push_back((uint64_t) v);
    for (int64_t v : g.ia(p + "ple.head_vocab_sizes")) ple_vocab.push_back((uint64_t) v);
    // the gather reads ple_mult[0..PLE_ORDERS) and a head h at mixed % ple_vocab[h] + ple_off[h]: the arrays must be that
    // long and every head's range must stay inside the table, or the gather reads rows (or zero-modulo) the metadata invented
    if (ple_mult.size() != PLE_ORDERS || ple_off.size() != PLE_HEADS || ple_vocab.size() != PLE_HEADS)
        throw std::runtime_error("fnx: the PLE metadata holds " + std::to_string(ple_mult.size()) + " multipliers and " +
                                 std::to_string(ple_off.size()) + " offsets and " + std::to_string(ple_vocab.size()) +
                                 " vocab sizes, want " + std::to_string(PLE_ORDERS) + " and " + std::to_string(PLE_HEADS) + " and " +
                                 std::to_string(PLE_HEADS));
    {
        // a zero multiplier drops its n-gram from the hash silently: the gather still runs, on fewer orders than the model trained with
        for (int j = 0; j < PLE_ORDERS; ++j)
            if (!ple_mult[j]) throw std::runtime_error("fnx: PLE multiplier " + std::to_string(j) + " is 0, which drops that n-gram from the hash");
        static_assert(PLE_HEADS * PLE_DIM == N, "the gather tiles PLE_HEADS rows of PLE_DIM into one embedding row");
        if (ple_table->ne[0] != PLE_DIM)
            throw std::runtime_error("fnx: " + ple_table->name + " is " + std::to_string(ple_table->ne[0]) + " a row, not the " +
                                     std::to_string(PLE_DIM) + " the gather tiles into the embedding");
        const uint64_t rows = (uint64_t) ple_table->ne[1];   // the gather reads rows of per_layer_token_embd, not the layer's key table
        for (int h = 0; h < PLE_HEADS; ++h) {
            // head h gathers rows [off, off+vocab): bound each side on its own so a negative offset (which wraps huge)
            // trips the check instead of slipping past a summed top
            if (!ple_vocab[h]) throw std::runtime_error("fnx: PLE head " + std::to_string(h) + " has an empty vocabulary");
            if (ple_off[h] >= rows || ple_vocab[h] > rows - ple_off[h])
                throw std::runtime_error("fnx: PLE head " + std::to_string(h) + " gathers from row " + std::to_string((int64_t) ple_off[h]) +
                                         " for " + std::to_string(ple_vocab[h]) + ", past " + ple_table->name + "'s " + std::to_string(rows));
        }
    }
    ple_eos = g.i(p + "ple.eos_token_id");
    ple_image = g.i(p + "ple.image_token_id");
#endif
    cards.resize(NCARD);
    // key heads per card (their q and k), value heads (numbered s * NKH + k, listed ascending: the order the card's
    // slices are laid out in) and FF slices, by card_split.hpp's rule
    int kparts[NCARD][2], ffparts[NCARD][2];
    std::vector<std::vector<int>> vparts(NCARD);
    for (int c = 0; c < NCARD; ++c) {
        kparts[c][0] = khead_first(NCARD, c);
        kparts[c][1] = khead_count(NCARD, c);
        ffparts[c][0] = ff_lo(NCARD, c);
        ffparts[c][1] = ff_hi(NCARD, c);
    }
    for (int v = 0; v < NVH; ++v) vparts[(size_t) vhead_card(NCARD, v)].push_back(v);
    for (int c = 0; c < NCARD; ++c) {
        const std::string slice = "card " + std::to_string(c) + "'s FF slice [" + std::to_string(ffparts[c][0]) + ", " +
                                  std::to_string(ffparts[c][1]) + ")";
        if (ffparts[c][0] % 32 || ffparts[c][1] % 32) throw std::runtime_error("fnx: " + slice + " is not whole 32-value blocks");
        if (ffparts[c][1] - ffparts[c][0] > FF_CARD_MAX)
            throw std::runtime_error("fnx: " + slice + " is wider than FF_CARD_MAX (" + std::to_string(FF_CARD_MAX) + ")");
        if (ffparts[c][0] != (c ? ffparts[c - 1][1] : 0)) throw std::runtime_error("fnx: " + slice + " does not start where the last ended");
    }
    if (ffparts[NCARD - 1][1] != FF) throw std::runtime_error("fnx: the cards' FF slices do not cover the FF width");
    {   // every value head on exactly one card, beside its key head (value head v belongs to key head v % NKH)
        std::vector<int> seen(NVH, 0);
        for (int c = 0; c < NCARD; ++c)
            for (const int v : vparts[(size_t) c]) {
                if (v < 0 || v >= NVH) throw std::runtime_error("fnx: card " + std::to_string(c) + " lists value head " + std::to_string(v));
                ++seen[(size_t) v];
                const int k = v % NKH;
                if (k < kparts[c][0] || k >= kparts[c][0] + kparts[c][1])
                    throw std::runtime_error("fnx: card " + std::to_string(c) + " has value head " + std::to_string(v) + " without its key head " +
                                             std::to_string(k));
            }
        for (int v = 0; v < NVH; ++v)
            if (seen[(size_t) v] != 1)
                throw std::runtime_error("fnx: value head " + std::to_string(v) + " is on " + std::to_string(seen[(size_t) v]) + " cards");
    }
    const int vstep = (vocab + NCARD - 1) / NCARD;
    for (int c = 0; c < NCARD; ++c) {
        CardW& cw = cards[c];
        cw.dev = c;
        cw.k0 = kparts[c][0];
        cw.nk = kparts[c][1];
        cw.vheads = vparts[c];
        cw.q0 = c * (NQH / NCARD);
        cw.nq = NQH / NCARD;
        cw.kv0 = cw.q0 / (NQH / NKVH);
        cw.nkv = (cw.q0 + cw.nq - 1) / (NQH / NKVH) - cw.kv0 + 1;
        cw.ff0 = ffparts[c][0];
        cw.ff1 = ffparts[c][1];
        cw.v0 = c * vstep;
        cw.v1 = std::min(vocab, (c + 1) * vstep);
    }
#if FNX_27B
    for (int c = 0; c < NCARD; ++c) cards[c].fd0 = ffd_lo(NCARD, c), cards[c].fd1 = ffd_lo(NCARD, c + 1);
    if (cards[NCARD - 1].fd1 != FFD) throw std::runtime_error("27b: the cards' dense FF slices do not cover its width");
    {   // the image-pad token, whose runs in a prompt are a picture's cells (tools/sfnx.cpp, GENI)
        const std::vector<std::string>& toks = g.tokens();
        const auto it = std::find(toks.begin(), toks.end(), "<|image_pad|>");
        if (it == toks.end()) throw std::runtime_error("27b: the tokenizer has no <|image_pad|> token");
        ple_image = it - toks.begin();
        // the ids the engine process stops and starts turns on (tools/sfnx.cpp's EOS and 248045, front/engine_limits.py's
        // EOS_IDS), which are Flash-Next's tokenizer's: a GGUF tokenized otherwise would run past its turns' ends
        for (const auto& [id, want] : {std::pair{248044, "<|endoftext|>"}, std::pair{248045, "<|im_start|>"}, std::pair{248046, "<|im_end|>"}})
            if ((size_t) id >= toks.size() || toks[(size_t) id] != want)
                throw std::runtime_error("27b: token " + std::to_string(id) + " is '" + ((size_t) id < toks.size() ? toks[(size_t) id] : "") +
                                         "', the engine stops on it as " + want);
    }
    if (how != Load::PLAIN) throw std::runtime_error("27b: plain loads only (the lab's holder does not hold the 27B)");
#endif
    if (how == Load::ATTACH) {   // a lab worker: the holder's weights are mapped already; take its tables, place the experts
        if (!image) throw std::runtime_error("fnx: attaching needs the holder's image");
        if (!store) throw std::runtime_error("fnx: attaching needs the store the holder's memory is mapped in");
        restore(*image, *store);
        place_experts();
        fnx::load_phase("model: ATTACH (the holder's tables restored)", t_ctor);
        return;
    }
    if (how == Load::HOLD && !store) throw std::runtime_error("fnx: holding needs a store");
    // What the residency plan is about to map into host RAM (the experts that do not fit in VRAM, in GiB). Declared here,
    // outside the !FNX_27B block below, because the host RAM check under the ceiling is compiled for both builds and a
    // worker that ATTACHes the holder's tables never plans at all: -1 means "unknown, use the floor only".
    double plan_host_experts_gib = -1.0;
#if !FNX_27B
    if (how == Load::PLAIN) {
        const double t_plan = fnx::load_ms();
        choose_residency();
        fnx::load_phase("model: residency plan (expert-routes.bin)", t_plan);
        arena = false;
        g_layer_exp_sizes.resize((size_t) NL);
        size_t total_exp_b = 0;
        std::vector<std::pair<size_t, size_t>> pool_types;
        int layer_pool[NL] = {};
        for (int l = 0; l < NL; ++l) {
            const std::string b = "blk." + std::to_string(l) + ".";
            const Tensor& tg = g.t(b + "ffn_gate_exps.weight");
            const Tensor& tu = g.t(b + "ffn_up_exps.weight");
            const Tensor& td = g.t(b + "ffn_down_exps.weight");
            const size_t gu_b = (tg.type == T_Q2_0 ? tg.nbytes * 2 : tg.nbytes) + (tu.type == T_Q2_0 ? tu.nbytes * 2 : tu.nbytes);
            const size_t dn_b = (td.type == T_Q2_0 ? td.nbytes * 2 : td.nbytes);
            g_layer_exp_sizes[(size_t) l] = {gu_b / NEXP, dn_b / NEXP};
            total_exp_b += gu_b + dn_b;
            auto it = std::find(pool_types.begin(), pool_types.end(), g_layer_exp_sizes[(size_t) l]);
            if (it == pool_types.end()) {
                pool_types.push_back(g_layer_exp_sizes[(size_t) l]);
                it = pool_types.end() - 1;
            }
            layer_pool[l] = (int) (it - pool_types.begin());
        }
        const char* res_env = std::getenv("FNX_VRAM_RESERVE_GIB");
        const double reserve_gib = res_env ? std::atof(res_env) : 6.8;
        double min_free_gib = 999.0, min_budget_gib = 999.0;
        for (int c = 0; c < NCARD; ++c) {
            ck(cudaSetDevice(cards[c].dev), "cudaSetDevice");
            size_t free_b = 0, total_b = 0;
            if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess) {
                const double fg = (double) free_b / (double) (1ULL << 30);
                const double tg = (double) total_b / (double) (1ULL << 30);
                const double budget = tpopt::expert_budget_gib(tg, fg, reserve_gib);
                std::fprintf(stderr, "[DEBUG-FNX] GPU %d initial VRAM: free=%.2f GiB / total=%.2f GiB -> the experts may take %.2f GiB (MAX VRAM の %.0f%% minus %.2f GiB reserve)%c",
                             cards[c].dev, fg, tg, budget, tpopt::vram_fraction() * 100.0, reserve_gib, 10);
                if (fg < min_free_gib) min_free_gib = fg;
                if (budget < min_budget_gib) min_budget_gib = budget;
            }
        }
        // the residency plan is symmetric, so the smallest card's budget is the plan's budget. That is what lets an optional
        // third card (the 12 GiB RTX 5070 beside two 22 GiB RTX 2080 Ti's) be a card at all: it is never asked to hold the
        // share a 22 GiB card holds, and the hot experts that miss there stay in host RAM instead of OOMing the load.
        // (min_budget stays 999 when no card answered cudaMemGetInfo: then the old free-minus-reserve plan is kept)
        const double max_exp_per_card_gib = min_budget_gib > 900.0 ? std::max(2.0, min_free_gib - reserve_gib) : min_budget_gib;
        size_t max_total_vram_b = (size_t) (max_exp_per_card_gib * NCARD * (double) (1ULL << 30));
        if (resident.empty()) {
            resident.assign((size_t) NL, std::vector<char>((size_t) NEXP, 1));
        }
        const int min_pool_slots = EXPERT_WINDOW_SLOTS + 16;
        int pool_cnt[EC_POOLS] = {};
        for (int l = 0; l < NL; ++l)
            for (int e = 0; e < NEXP; ++e)
                if (resident[(size_t) l][(size_t) e]) ++pool_cnt[layer_pool[l]];
        for (int p = 0; p < (int) pool_types.size(); ++p) {
            if (pool_cnt[p] < min_pool_slots) {
                std::vector<int> cand;
                for (int l = 0; l < NL; ++l)
                    if (layer_pool[l] == p)
                        for (int e = 0; e < NEXP; ++e)
                            if (!resident[(size_t) l][(size_t) e]) cand.push_back(l * NEXP + e);
                if (score.size() == (size_t) NL * NEXP) {
                    std::stable_sort(cand.begin(), cand.end(), [&](int a, int b) { return score[(size_t) a] > score[(size_t) b]; });
                }
                for (int idx : cand) {
                    if (pool_cnt[p] >= min_pool_slots) break;
                    resident[(size_t) (idx / NEXP)][(size_t) (idx % NEXP)] = 1;
                    ++pool_cnt[p];
                }
                std::fprintf(stderr, "[DEBUG-FNX] Promoted pool %d slots to %d (minimum window requirement >= %d)%c",
                             p, pool_cnt[p], EXPERT_WINDOW_SLOTS, 10);
            }
        }
        size_t cur_vram_b = 0;
        for (int l = 0; l < NL; ++l) {
            const size_t eb = g_layer_exp_sizes[(size_t) l].first + g_layer_exp_sizes[(size_t) l].second;
            for (int e = 0; e < NEXP; ++e)
                if (resident[(size_t) l][(size_t) e]) cur_vram_b += eb;
        }
        std::fprintf(stderr, "[DEBUG-FNX] Before auto-cap: total_experts=%.2f GiB, initial_vram_experts=%.2f GiB, target_vram_cap=%.2f GiB (%.2f GiB/card)%c",
                     (double) total_exp_b / (1ULL << 30), (double) cur_vram_b / (1ULL << 30),
                     (double) max_total_vram_b / (1ULL << 30), max_exp_per_card_gib, 10);
        if (cur_vram_b < max_total_vram_b) {
            std::vector<int> cold_idx;
            for (int l = 0; l < NL; ++l)
                for (int e = 0; e < NEXP; ++e)
                    if (!resident[(size_t) l][(size_t) e]) cold_idx.push_back(l * NEXP + e);
            if (score.size() == (size_t) NL * NEXP) {
                std::stable_sort(cold_idx.begin(), cold_idx.end(), [&](int a, int b) { return score[(size_t) a] > score[(size_t) b]; });
            }
            int promoted = 0;
            for (int idx : cold_idx) {
                const int l = idx / NEXP, e = idx % NEXP, p = layer_pool[l];
                const size_t eb = g_layer_exp_sizes[(size_t) l].first + g_layer_exp_sizes[(size_t) l].second;
                if (cur_vram_b + eb > max_total_vram_b) continue;
                resident[(size_t) l][(size_t) e] = 1;
                cur_vram_b += eb;
                ++pool_cnt[p];
                ++promoted;
            }
            if (promoted > 0) {
                std::fprintf(stderr, "[DEBUG-FNX] Auto-promoted %d experts into GPU VRAM -> VRAM_experts=%.2f GiB (%.2f GiB/card), Host_RAM_experts=%.2f GiB [pools: %d, %d, %d, %d]%c",
                             promoted, (double) cur_vram_b / (1ULL << 30), (double) cur_vram_b / NCARD / (1ULL << 30),
                             (double) (total_exp_b - cur_vram_b) / (1ULL << 30),
                             pool_cnt[0], pool_cnt[1], pool_cnt[2], pool_cnt[3], 10);
            }
        }
        if (cur_vram_b > max_total_vram_b) {
            std::vector<int> res_idx;
            for (int l = 0; l < NL; ++l)
                for (int e = 0; e < NEXP; ++e)
                    if (resident[(size_t) l][(size_t) e]) res_idx.push_back(l * NEXP + e);
            if (score.size() == (size_t) NL * NEXP) {
                std::stable_sort(res_idx.begin(), res_idx.end(), [&](int a, int b) { return score[(size_t) a] < score[(size_t) b]; });
            }
            int demoted = 0;
            for (int idx : res_idx) {
                if (cur_vram_b <= max_total_vram_b) break;
                const int l = idx / NEXP, e = idx % NEXP, p = layer_pool[l];
                if (pool_cnt[p] <= min_pool_slots) continue;
                const size_t eb = g_layer_exp_sizes[(size_t) l].first + g_layer_exp_sizes[(size_t) l].second;
                resident[(size_t) l][(size_t) e] = 0;
                cur_vram_b -= eb;
                --pool_cnt[p];
                ++demoted;
            }
            std::fprintf(stderr, "[DEBUG-FNX] Auto-offloaded %d experts -> VRAM_experts=%.2f GiB (%.2f GiB/card), Host_RAM_experts=%.2f GiB [pools: %d, %d, %d, %d]%c",
                         demoted, (double) cur_vram_b / (1ULL << 30), (double) cur_vram_b / NCARD / (1ULL << 30),
                         (double) (total_exp_b - cur_vram_b) / (1ULL << 30),
                         pool_cnt[0], pool_cnt[1], pool_cnt[2], pool_cnt[3], 10);
        }
        // The plan is final here: the host copies below are pinned (cudaHostAlloc), so this is the largest single host
        // allocation the load is going to make. Measured on this box: pinned lands in tmpfs/shmem (shared 24 GiB while
        // 8000 is up, 149 MiB right after it stops) and the index/metadata that comes with it adds 2.18 GiB more
        // (8000: Host_RAM_experts 21.36 vs host_pinned 11.77 GiB/card x 2).
        plan_host_experts_gib = (double) (total_exp_b - cur_vram_b) / (double) (1ULL << 30);
        // FNX_L2_DIRECT_LOAD: ask the tier now, at the one moment the L1 plan is final and no host byte is pinned yet.
        // Whatever it takes onto its arena never becomes a page-locked host original, so the host plan below must stop
        // counting those bytes - otherwise a 12 GiB card beside a 22 GiB one plans 26 GiB of RAM it will never touch
        // and the ceiling refuses a load that would have fitted. The arena itself is allocated here, by preplan().
        // A plan that cannot be made costs one line and changes nothing else: the loader pins what it always pinned.
        if (l2::direct_load_on() != 0 && !arena && !resident.empty() && g_layer_exp_sizes.size() == (size_t) NL) {
            const double t_preplan = fnx::load_ms();
            l2::preplan(*this, resident, score, g_layer_exp_sizes);
            fnx::load_phase("model: l2::preplan (the FNX_L2_DIRECT_LOAD arena)", t_preplan);
            const l2::PrePlan& pp = l2::preplan_ctx();
            if (pp.ok && pp.direct_bytes > 0) {
                plan_host_experts_gib -= (double) pp.direct_bytes / (double) (1ULL << 30);
                int still = 0;
                for (int l = 0; l < NL; ++l)
                    for (int e = 0; e < NEXP; ++e)
                        if (!resident[(size_t) l][(size_t) e] && !pp.dir[(size_t) l * NEXP + (size_t) e]) ++still;
                std::fprintf(stderr,
                             "fnx: l2: FNX_L2_DIRECT_LOAD: VRAM L1 = %.2f GiB, VRAM L2 (direct) = %.2f GiB on card %d (%s), "
                             "Host_RAM_experts = %.2f GiB (%d experts never page-locked, %d still in RAM)%c",
                             (double) cur_vram_b / (double) (1ULL << 30), (double) pp.direct_bytes / (double) (1ULL << 30), pp.dev,
                             pp.name.c_str(), plan_host_experts_gib, pp.direct_experts, still, 10);
            }
        }
    }   // the holder leaves that to its workers: every expert to a host copy
#endif
    // FNX_ZERO_BOOT: the plan above counted the expert originals this load was going to page-lock, and a zero boot
    // reads none of them: every routed expert stays in the model's own file until the expert first fires, and what the
    // run may page-lock after that is its cold pools' bound -- FNX_L3_CAP_MIB per card, mapped in chunks as rows
    // arrive and let go again when the bound is full (Model::prepare_cold_pools). That, not the residency plan's
    // 24.6 GiB, is the number this ceiling is about; on two cards it is 8.0 GiB, and the difference is a start that
    // fits a 64 GiB box instead of a refusal of a load that would have needed a tenth of it. Only a run that has a
    // plan is reworded: with no plan (a FNX_27B build, an ATTACHing worker) the floor below still speaks. Off, this
    // line does not exist and the check reads the residency plan exactly as it did.
    // Step 8z generalized M2 (revision 2.1/2.2): under a zero boot this ceiling is the planner's answer, not a fixed
    // floor plus a margin -- see the block below, which reads the plan the same moment it prints it. Off (classic),
    // `plan_led` is false and every number in that block is the one every build until now compared.
    const bool zb_ceiling = fnx::zero_boot() && plan_host_experts_gib >= 0.0;
    const fnx::mem::Plan zb_plan = zb_ceiling ? fnx::mem::boot_plan() : fnx::mem::Plan{};
    const bool plan_led = zb_plan.known;
    if (zb_ceiling)
        plan_host_experts_gib = plan_led ? zb_plan.l3_total
                                         : fnx::seat::host_budget_gib(fnx::seat::cold_budget_mib(4096), NCARD);
    const double t_ceiling = fnx::load_ms();
    const auto t0 = std::chrono::steady_clock::now();
    // the host RAM ceiling (default 56 GiB, OS 込み: STRATA_TP_MEM_CAP_GIB / FNX_RAM_LIMIT_GB). A load that the OOM killer
    // stops half way through leaves a stuck engine and a stack of log lines; one line here says what the ceiling leaves and
    // refuses, so the operator can raise the cap or free RAM before anything is mapped. FNX_MEM_STRICT=0 turns the refusal
    // into the line only (the launcher's cgroup memory.max is the hard version of the same number when it is available).
    {
        // The one line that says where every number below came from (fnx::mem::plan_line, engine/src/tpopt/tp_opt.hpp
        // :564). It prints what the box said at this instant -- cap_eff / hard / self / others / room -- because the
        // failure mode it exists for is a refusal whose arithmetic nobody could re-check: the 2026-12-31 probe's
        // "15.9 GiB is left" against a 24 GiB lock that had just completed was the engine's own mlock counted as a
        // stranger's demand (logs/tmp/s8z_tier1_ple_oculink_probe.txt:23), and a line that prints `self` makes that
        // visible in one read.
        const fnx::mem::Plan& zp = zb_plan;
        if (plan_led) std::fprintf(stderr, "%s\n", fnx::mem::plan_line(zp).c_str());
        const double allow = plan_led ? zp.room : tpopt::ram_allowance_gib();
        // a room the plan read as negative is an answer, not "unreadable": only the old allowance's -1 sentinel means
        // nobody measured anything, and then the block has always stood aside
        if (allow >= 0.0 || plan_led) {
            // The need is the plan, not a fixed floor. The 2nd bench run on this box planned 29.64 GiB of host experts
            // while the ceiling left 9.9 GiB, passed a 6 GiB floor, loaded for 360 s and was killed by the host's
            // systemd-oomd (memory PSI 50 % / 20 s) half way through - with the operator's 8000 already stopped.
            // So: plan + FNX_RAM_MARGIN_GIB (default 4.0 GiB, for the pinned index/metadata 2.18 GiB + the
            // conversation cache + one staged layer group). FNX_RAM_MIN_GIB (default 6.0) stays as the floor used
            // when there is no plan (an ATTACHing worker, or a FNX_27B build).
            const double floor_gib = tpopt::env_num("FNX_RAM_MIN_GIB", 6.0);
            const double margin = tpopt::env_num("FNX_RAM_MARGIN_GIB", 4.0);
            const bool have_plan = plan_host_experts_gib >= 0.0;
            double need = floor_gib;
            if (have_plan && plan_host_experts_gib + margin > need) need = plan_host_experts_gib + margin;
            // The planner's need is page-locked tables + the pools' bound + the engine's own anonymous set, from one
            // arithmetic and with no invented margin: the margin this block used to add was calibrated on a classic
            // plan of 24.6 GiB of page-locked expert originals, and a zero boot has none of those. It is the same
            // number the pools will be sized with seconds later, because both read fnx::mem::boot_plan()'s one memo
            // (zero_boot.hpp:195-212 has made "two moments, one number" a rule since the pools were born).
            if (plan_led) need = zp.need;
            if (plan_led)
                std::fprintf(stderr, "fnx: host RAM ceiling %.1f GiB (STRATA_TP_MEM_CAP_GIB / FNX_RAM_LIMIT_GB): "
                                     "%.1f GiB is left for the engine on this box; the plan asks %.2f GiB of page-locked"
                                     " word tables + %.1f GiB of cold pools + %.1f GiB of its own anonymous set = %.1f GiB%c",
                             tpopt::mem_cap_gib(), allow, zp.mlock, zp.l3_total, zp.anon, need, 10);
            else if (have_plan)
                std::fprintf(stderr, "fnx: host RAM ceiling %.1f GiB (STRATA_TP_MEM_CAP_GIB / FNX_RAM_LIMIT_GB): %.1f GiB is left for the engine on this box; "
                                     "the plan puts %.1f GiB of experts in host RAM and needs +%.1f GiB of margin = %.1f GiB%c",
                             tpopt::mem_cap_gib(), allow, plan_host_experts_gib, margin, need, 10);
            else
                std::fprintf(stderr, "fnx: host RAM ceiling %.1f GiB (STRATA_TP_MEM_CAP_GIB / FNX_RAM_LIMIT_GB): %.1f GiB is left for the engine on this box; "
                                     "no residency plan to size, so the floor is %.1f GiB%c",
                             tpopt::mem_cap_gib(), allow, need, 10);
            // FNX_MLOCK_AFTER_DROP: part of that plan is the tier's host copies, which drop_host hands back after the
            // load (M3-1). With the chain on the check runs against the allowance plus that credit: the bytes are
            // borrowed once, on the way in, and are back before the word tables take them (Model::lock_after_drop).
            const double credit = drop_credit_gib();
            if (credit > 0.0)
                std::fprintf(stderr, "fnx: about %.1f GiB of that comes back after the load with FNX_L2_DROP_HOST on, "
                                     "so this check runs against %.1f GiB (FNX_MLOCK_CREDIT_GIB)%c", credit, allow + credit, 10);
            // the same refusal test as always -- room plus the hand-back credit against the need, under FNX_MEM_STRICT --
            // with the zero boot's own sentence, because the levers it names (FNX_MLOCK_MAX_GIB, FNX_L3_CAP_MIB) are the
            // ones that number this plan. Classic falls through to the message every run until now printed.
            const bool refuse = allow + credit < need && tpopt::env_num("FNX_MEM_STRICT", 1.0) != 0.0;
            if (refuse && plan_led)
                throw std::runtime_error("fnx: the zero boot plans " + std::to_string((long) (need + 0.5)) +
                                         " GiB of host RAM (" + std::to_string((long) (zp.mlock + 0.5)) + " GiB of "
                                         "page-locked word tables + " + std::to_string((long) (zp.l3_total + 0.5)) +
                                         " GiB of cold pools + " + std::to_string((long) (zp.anon + 0.5)) +
                                         " GiB of its own anonymous set) and the ceiling leaves " +
                                         std::to_string((long) allow) + " GiB: raise STRATA_TP_MEM_CAP_GIB, free RAM, "
                                         "give FNX_MLOCK_MAX_GIB / STRATA_TP_MLOCK_MAX_GIB less of the tables, or lower "
                                         "FNX_L3_CAP_MIB (auto says the same thing in one line). FNX_MEM_STRICT=0 "
                                         "starts anyway and lets the host OOM killer decide");
            if (refuse)
                throw std::runtime_error("fnx: the load needs " + std::to_string((long) (need + 0.5)) + " GiB of host RAM but only " +
                                         std::to_string((long) allow) + " GiB is free under the " +
                                         std::to_string((long) tpopt::mem_cap_gib()) +
                                         " GiB ceiling: raise STRATA_TP_MEM_CAP_GIB, free RAM, or give more of the card to the experts "
                                         "(--vram-pct / FNX_VRAM_PCT, or a lower --vram-reserve-gib / FNX_VRAM_RESERVE_GIB). "
                                         "FNX_MEM_STRICT=0 starts anyway and lets the host OOM killer decide");
        }
    }
    fnx::load_phase("model: host RAM ceiling decision", t_ceiling);
    const double t_stager = fnx::load_ms();
    Stager st(g, stage_groups(g), NCARD);
    fnx::load_phase("model: stager group plan", t_stager);
    const double t_stage = fnx::load_ms();
    std::vector<std::thread> th;
    std::vector<std::string> errs(NCARD);
    for (int c = 0; c < NCARD; ++c)
        th.emplace_back([&, c] {
            try {
                load_card(st, cards[c], c, resident, arena ? &score : nullptr, how == Load::HOLD ? store : nullptr,
                          how == Load::HOLD || !resident.empty());
            } catch (const std::exception& e) {
                errs[c] = e.what();
                st.abort("card " + std::to_string(c) + " failed");   // the other cards wait on groups no one gives back
            }
        });
    for (auto& t : th) t.join();
    for (int c = 0; c < NCARD; ++c)
        if (!errs[c].empty()) throw std::runtime_error("card " + std::to_string(c) + ": " + errs[c]);
    fnx::load_phase("model: every card placed (stager threads joined)", t_stage);
    // FNX_ZERO_BOOT: the seats are there and the bodies are in the file, so a pool has to exist for the bodies to be
    // cut into. This reads no expert byte and locks no page -- it only works out which layers can answer a cold row and
    // what each pool's bound is (Model::prepare_cold_pools). Off, the switch's own answer and nothing else happens.
    if (fnx::zero_boot()) {
        const double t_cold = fnx::load_ms();
        prepare_cold_pools();
        fnx::load_phase("model: cold expert pools sized (FNX_ZERO_BOOT)", t_cold);
    }
    const double t_advise = fnx::load_ms();
    if (fnx::zero_boot()) {
        // FNX_ZERO_BOOT: this is where a normal boot lets go of the model, because it has read every byte of it it is
        // going to read. A zero boot has read none of the routed experts: its first cold ask cuts rows out of this very
        // mapping, and dropping the pages here would make that ask pay twice -- once for the page tables, and once for
        // the disk behind a mapping that was still open. So the pages stay, and the file keeps answering rows at
        // page-cache speed for as long as the host's own reclaim decides otherwise. The ruler line is printed either
        // way, under the name of what actually happened, so the trace of a zero boot does not read as a drop.
        size_t kept = 0;
        for (int s = 0; s < g.shards(); ++s) kept += g.shard_size(s);
        std::fprintf(stderr, "fnx: zero boot: the model's own pages stay: %s of GGUF mapping is what a cold expert row"
                             " is cut from, so dropping it now would make the first ask read it twice%c",
                     size_text((double) kept).c_str(), 10);
        fnx::load_phase("model: gguf pages kept (FNX_ZERO_BOOT)", t_advise);
    } else {
        // 1段目: madvise(MADV_DONTNEED) でプロセスのページテーブル(Mapped)からGGUF領域を切り離す
        // 2段目: PTEが外れた状態で posix_fadvise(POSIX_FADV_DONTNEED) を呼び、buff/cache からも即座に解放する
        for (int s = 0; s < g.shards(); ++s) {
            advise_inner_pages((const char*) g.shard_base(s), g.shard_size(s), MADV_DONTNEED);
            int fd = ::open(g.shard_path(s).c_str(), O_RDONLY);
            if (fd >= 0) {
                ::posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
                ::close(fd);
            }
        }
        fnx::load_phase("model: gguf pages dropped (madvise then fadvise)", t_advise);
    }
    const double t_tier = fnx::load_ms();
    // the disk rate only when the disk gave nearly all of it (tools/lab.sh estimates its next cold loads from it)
    const double disk = st.disk_bytes() / 1e9, cache = st.cache_bytes() / 1e9;
    char rate[64] = "";
    if (cache < 0.05 * (disk + cache)) std::snprintf(rate, sizeof rate, " at %.2f GB/s", disk / st.read_seconds());
    std::fprintf(stderr, "fnx: weights read in %.1f s of reading (%.1f GB from the disk%s, %.1f GB from the page cache), placed in %.1f s\n",
                 st.read_seconds(), disk, rate, cache, std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
    // the spare card last: it takes the experts host RAM is holding, so it wants the residency plan and the profile's
    // scores (choose_residency, and the load that filled them). The holder's shared memory is its own allocator, so the
    // lab path keeps the tier off rather than cudaMalloc something the image cannot carry (docs/m2_design_rtx5070_l2.md)
    if (!store) l2::setup(*this);
    fnx::load_phase("model: l2::setup (the tier's arena, its fill and its selftest)", t_tier);
    fnx::load_phase("model: ctor total (the gguf mapped to the tier up)", t_ctor);
    fnx::load_dump("model: counters, at the end of the model load");
}

// ---------------------------------------------------------------- FNX_ZERO_BOOT's cold expert pools
//
// A zero boot leaves every routed expert's bytes in the model's own file (src/zero_boot.hpp). The engine's arena still
// answers every expert -- out of a seat of zeros -- and the moment a seat is offered to an expert whose bytes never
// arrived, Engine::arena_refill cuts those bytes out of the file and into the seat. Where they are cut into is what
// this builds: one bounded, page-locked pool per (card, layer), sized in bytes and never in rows.
//
// Nothing is page-locked here. A pool states its bound and maps a chunk of it the first time one of its rows is asked
// for, so a start-up that fires no cold expert pays no cudaHostAlloc at all -- neither the seconds nor the locked RAM,
// which on this box is the run's real ceiling. The bound is FNX_L3_CAP_MIB for a card, split across its layers; the
// chunks are FNX_L3_CHUNK_MIB each, which is where a row's few MiB and a page-lock of sane size meet.
//
// The geometry comes from the reader's mapping (g) and not from the stager: a pool answers a row long after the loader
// gave each staging group back, and expert_fill::fill_row() reads through the pointers it was handed. The row it cuts
// is checked against the strides this card's pools were actually sized from, byte for byte, before a pool exists for
// the layer; a layer that cannot answer keeps a null pool, which is what every reader of a null pair already means.
namespace {
// the pool's two answers, with this card's ColdPool behind `ud`
size_t cold_row_bytes(void* ud) {
    const ColdPool* cp = (const ColdPool*) ud;
    return (cp && cp->geo.ok) ? cp->geo.gs + cp->geo.ds : 0;
}
bool cold_fill_row(void* ud, int expert, char* dst) {
    const ColdPool* cp = (const ColdPool*) ud;
    return cp && fnx::expert_fill::fill_row(cp->geo, (long long) expert, dst);
}
// one page-locked chunk, mapped on the card that is asking (the refill runs on it) and never given back while the run
// lives: a chunk may still be under a copy the engine queued, and the pool's bound is fixed either way. A refusal is
// not fatal -- the row stays unbuilt, the seat stays empty, and the answer comes out of the zeros until a later ask
// finds room.
void* cold_alloc_chunk(void* ud, size_t bytes) {
    ColdPool* cp = (ColdPool*) ud;
    void* p = nullptr;
    if (cudaHostAlloc(&p, bytes, cudaHostAllocDefault) != cudaSuccess) {
        (void) cudaGetLastError();
        std::fprintf(stderr, "fnx: card %d layer %d cannot page-lock a %s cold expert chunk; its rows wait for room\n",
                     cp ? cp->dev : -1, cp ? cp->l : -1, size_text((double) bytes).c_str());
        return nullptr;
    }
    return p;
}
long long mib_env(const char* name, long long dflt) {
    long long v = dflt;
    try {
        v = fnx::env_int(name, dflt);
    } catch (const std::exception&) {
        v = dflt;   // a value this loader cannot read leaves the knob at its default, as every other FNX_* knob does
    }
    return v < 0 ? 0 : v;
}
}  // namespace

void Model::prepare_cold_pools() {
    // the same bound the host RAM ceiling was checked against some seconds earlier, read the same way, so the two
    // moments cannot state different numbers about one boot (fnx::seat::cold_budget_mib)
    // Step 8z M2-bugfix (Bug A): the division that cuts that bound into one pool per layer moved into
    // fnx::seat::cold_pool_sizing() with it, so the bound, the pool count and the verdict below are one arithmetic and
    // a desk test can call the same function without a card (lifecycle_sim_test.cpp phase 1). The 2027-01-01 8010
    // boot is what asked for the verdict: FNX_L3_CAP_MIB=auto answered 7 for a card -- a GiB figure returned under a
    // MiB name, tpopt/tp_opt.hpp:846 -- cap came out at 152,917 bytes, and the run served a 17,445-token prompt with
    // "96 pools hold 0 of 13 MiB page-locked" and 3,453,200 refusals while both cards answered
    // "344064 expert rows ... zero because neither RAM nor the file could give them"
    // (.../grow_state_8010/strata-tp.log:33242-33243, :34228-34237).
    const long long cap_mib = fnx::seat::cold_budget_mib(4096);
    const fnx::seat::ColdPoolSizing budget = fnx::seat::cold_pool_sizing(cap_mib, NL, 0);
    const size_t cap_all = (size_t) budget.cap_all_bytes;
    const size_t chunk = (size_t) mib_env("FNX_L3_CHUNK_MIB", 64) * (1ull << 20);
    const size_t cap = (size_t) budget.cap_bytes;   // one bound per layer, so a card cannot spend its whole budget on one
    if (!cap || !chunk) {
        std::fprintf(stderr, "fnx: zero boot: no cold expert pool (%s over %d layers, %lld MiB chunks): every cold row stays where it is\n",
                     size_text((double) cap_all).c_str(), NL, (long long) (chunk / (1ull << 20)));
        return;
    }
    for (size_t ci = 0; ci < cards.size(); ++ci) {
        CardW& c = cards[ci];
        c.cold_pool.clear();
        c.cold_pool.resize((size_t) NL);   // unique_ptr has no copy, so the seats are default-built
        int answered = 0, row_mib = 0;
        for (int l = 0; l < NL; ++l) {
            const LayerW& w = c.L[(size_t) l];
            const size_t gs = w.gu_e_stride, ds = w.down_e_stride;
            if (!gs || !ds) continue;   // no routed experts here: nothing to answer
            const std::string base = "blk." + std::to_string(l) + ".";
            const Tensor* tg = g.find(base + "ffn_gate_exps.weight");
            const Tensor* tu = g.find(base + "ffn_up_exps.weight");
            const Tensor* td = g.find(base + "ffn_down_exps.weight");
            if (!tg || !tu || !td) continue;
            const char* why = nullptr;
            const fnx::expert_fill::RowGeo rg = row_geo_of_tensors(*tg, *tu, *td, c.ff0, c.ff1, (int) ci, l, NEXP, &why);
            if (!rg.ok || rg.gs != gs || rg.gs + rg.ds != gs + ds) {
                std::fprintf(stderr,
                             "fnx: card %d layer %d keeps no cold pool: the file's expert row is %llu + %llu bytes, %s\n", c.dev, l,
                             (unsigned long long) rg.gs, (unsigned long long) rg.ds,
                             rg.ok ? "which is not the row this card's pools were sized from"
                                   : (why ? why : "and the file cannot answer that row"));
                continue;
            }
            // The fail-fast (Step 8z M2-bugfix): a pool whose bound is positive but smaller than ONE row of the layer
            // it belongs to cannot hold anything, and without this line it starts anyway and refuses every ask in
            // silence -- l3_pool answers "room" and the published table keeps the seat's zeroed bytes, so the run
            // answers zeros for the rest of its life (strata-tp.log:34228-34229). FNX_L3_CAP_MIB=0 is the named
            // "no cold rows" answer and already returned above; this is the unnamed, impossible middle.
            const fnx::seat::ColdPoolSizing seat =
                fnx::seat::cold_pool_sizing(cap_mib, NL, (unsigned long long) (gs + ds));
            if (seat.too_small)
                throw std::runtime_error(fnx::seat::cold_pool_too_small_line(seat, c.dev, l));
            std::unique_ptr<ColdPool> cp(new ColdPool());
            cp->geo = rg;
            cp->dev = c.dev;
            cp->l = l;
            fnx::l3::Source src;
            src.ud = cp.get();   // the pool's Source points into its own record, which lives as long as it does
            src.row_bytes = &cold_row_bytes;
            src.fill = &cold_fill_row;
            fnx::l3::Alloc al;
            al.ud = cp.get();
            al.alloc = &cold_alloc_chunk;
            al.free = nullptr;   // a chunk that once held a row may still be under a copy: it goes with the process
            cp->pool.reset(new fnx::l3::Pool(src, al, NEXP, cap, chunk));
            c.cold_pool[(size_t) l] = std::move(cp);
            ++answered;
            row_mib = (int) ((gs + ds) / (1ull << 20));
        }
        std::fprintf(stderr,
                     "fnx: card %d: %d of %d layers can cut a cold expert of %d MiB from the file; their rows land in "
                     "page-locked pools of %s each, %s at a time, on the first ask\n",
                     c.dev, answered, NL, row_mib, size_text((double) cap).c_str(), size_text((double) chunk).c_str());
    }
}

namespace {
// A procfs / cgroupfs file that holds one short line, read into the caller's buffer: the bytes it holds, or 0 when
// the file is not there or holds nothing. No string and no heap: the drain can ask for this once a layer when a floor
// is set, and a page-locked engine does not want an allocator on that path.
ssize_t read_small_file(const char* path, char* buf, std::size_t cap) {
    if (!path || !buf || cap < 2) return 0;
    const int fd = ::open(path, O_RDONLY | O_CLOEXEC);
    if (fd < 0) return 0;
    ssize_t got = 0;
    while (got + 1 < static_cast<ssize_t>(cap)) {
        const ssize_t n = ::read(fd, buf + got, static_cast<std::size_t>(cap) - static_cast<std::size_t>(got) - 1);
        if (n <= 0) break;
        got += n;
    }
    ::close(fd);
    buf[got] = '\0';
    return got;
}

// The first number such a line holds, as the cgroup files spell it: -1 when the line names none ("max", "infinity",
// a v1 sentinel, or text that does not start with a digit).
long long read_small_number(const char* path) {
    char line[128];
    return read_small_file(path, line, sizeof line) ? fnx::seat::parse_limit_kib(line) : -1;
}

// This process's memory cgroup path, out of /proc/self/cgroup: empty when nothing names one. A v2 box writes one
// line, "0::<path>"; a v1 box writes one line per controller, and its memory line is "<n>:memory:<path>". Filled once
// into static storage and handed out as a plain C string, so nothing on the drain path ever asks the heap.
const char* zb_mem_cgroup_path() {
    static const char* const path = []() -> const char* {
        static char found[1024];
        char raw[8192];
        const ssize_t got = read_small_file("/proc/self/cgroup", raw, sizeof raw);
        if (got <= 0) return found;   // no file, no cgroup named
        for (char* line = raw; *line;) {
            char* nl = std::strchr(line, '\n');
            if (nl) *nl = '\0';
            const char* rest = nullptr;
            if (std::strncmp(line, "0::", 3) == 0)
                rest = line + 3;   // v2: the one line there is
            else if (const char* m = std::strstr(line, ":memory:"))
                rest = m + 8;   // v1: the memory controller's line
            if (rest) {
                std::size_t n = 0;
                while (n + 1 < sizeof found && rest[n]) ++n;
                found[n] = '\0';
                while (n > 0 && (found[n - 1] == '\n' || found[n - 1] == '\r')) found[--n] = '\0';
                break;
            }
            if (!nl) break;
            line = nl + 1;
        }
        return found;
    }();
    return path;
}

// What this process may still take before its own cgroup stops it, in KiB; -1 when no cgroup names a limit. The
// engine lives inside a systemd scope whose memory.max is 56 GiB (measured: 60129542144 bytes, with memory.current
// at 47.19 GiB on a box whose /proc/meminfo called itself 32..36 GiB free), and the kernel evicts against the scope
// rather than against the machine. cgroup v2's pair first, v1's two differently-named files as the fallback.
long long zb_cgroup_room_kib() {
    const char* const path = zb_mem_cgroup_path();
    if (!path[0]) return -1;
    char file[1200];
    std::snprintf(file, sizeof file, "/sys/fs/cgroup%s/memory.max", path);
    const long long limit_v2 = read_small_number(file);
    std::snprintf(file, sizeof file, "/sys/fs/cgroup%s/memory.current", path);
    const long long head_v2 = fnx::seat::cgroup_headroom_kib(limit_v2, read_small_number(file));
    if (head_v2 >= 0) return head_v2;
    std::snprintf(file, sizeof file, "/sys/fs/cgroup/memory%s/memory.limit_in_bytes", path);
    const long long limit_v1 = read_small_number(file);
    std::snprintf(file, sizeof file, "/sys/fs/cgroup/memory%s/memory.usage_in_bytes", path);
    return fnx::seat::cgroup_headroom_kib(limit_v1, read_small_number(file));
}
}  // namespace

// ---------------------------------------------------------------- FNX_ZB_DRAIN: the pages a cold read leaves behind
//
// A zero boot has no page-locked expert originals, so every cold row is cut out of the model's own mapping (src/
// zero_boot.hpp). On the measured model that mapping is 46.84 GiB, and a pass that fires experts it has not fired
// before reads GiB of it -- pages the host then keeps, because keeping them is what a page cache does. i_zb1 is what
// that costs on a 64 GiB box: one 12,831-token prompt left 6.51 GiB of the run in swap and took 469,242 major faults
// doing it, because the pages it filled were the pages the kernel chose to evict the engine's own 27.5 GiB token
// table from. j_zb1 is what a gate alone costs: the drain never fired there, because every sample of MemAvailable
// called the box 32..36 GiB free the whole way to 8.18 GiB in swap and 1,107,632 major faults -- that figure counts
// the clean cache a streaming read is filling, and the 56 GiB cgroup the launcher put the engine in is nowhere in it.
// So the answer is the narrower of MemAvailable and the room this process's own cgroup still has, against a floor of
// 4 GiB (FNX_ZB_DRAIN_FLOOR_MIB, 0 to hand back whatever was streamed). k_zb1 is why the floor is not zero: a run
// with no floor handed back every page it streamed and read the same model seven times over one 12,831-token prompt
// (340 GiB out of the file), and every cold expert the decode then wanted came off the SSD too -- while the same run,
// once that prompt was over, sat flat at 40.6 GiB in RSS and 2.55 GiB in swap with some 13 GiB of its cgroup still
// free. Pages dropped for a pressure that does not exist are not saving anything. Under a floor, as
// without one, a streamed layer hands back exactly the pages it just touched -- this process's page tables first,
// then the cache behind them, in the order the load's own drop uses (src/model.cpp's gguf page drop). Nothing is
// handed back that the span did not touch, and the mapping is read-only, so the worst a hand-back can cost a
// neighbour is a page fault that reads the same bytes back off the same file.
//
// l_zb1 is why the room cannot be the only half of the question. Its MemAvailable read 32 GiB the whole way through
// a run that ended 7.40 GiB in swap with 1.77 million major faults -- that figure counts the clean cache a streaming
// read is filling, which is the very thing being weighed -- and its cgroup half said nothing at all, because the
// launcher's memory.max is spelled "max" there. So the answer now reads two figures a page cache cannot inflate:
// this process's own VmSwap (any of it, FNX_ZB_SWAP_FLOOR_MIB) and its anonymous pages against the RAM ceiling the
// launcher set (STRATA_TP_MEM_CAP_GIB / FNX_RAM_LIMIT_GB, 56 GiB by default -- the same number the cgroup carries).
// A run that has neither and has room keeps its pages, exactly as k_zb1 wanted.
bool Model::zb_drain_wanted(long long* avail_kib, long long* why) const {
    if (!fnx::seat::drain_on()) return false;
    const long long floor_kib = fnx::seat::drain_floor_kib();
    if (floor_kib <= 0) {
        // No gate, and nothing to read: the default costs no syscall at all, which matters because a prompt pass
        // asks this once a layer. What a pass streamed it does not need again, so the pages go back.
        if (avail_kib) *avail_kib = -1;
        if (why) *why = (long long) fnx::seat::DrainWhy::NO_FLOOR;
        return true;
    }
    // The pass asks this once a layer, and the answer costs three small files and a parse: keep it for a quarter of
    // a second. The steady clock, so a host that moves its wall clock cannot freeze the answer in place.
    static std::atomic<long long> s_at_ns{0};
    static std::atomic<long long> s_room{-1};
    static std::atomic<long long> s_why{(long long) fnx::seat::DrainWhy::NONE};
    // This process's own swap as the previous sample saw it, which is the subtrahend of the growth rule. Kept beside
    // the cache because a sample is only comparable to the one it replaced; -1 until there is a first reading.
    static std::atomic<long long> s_swap_seen{-1};
    const long long now = (long long) std::chrono::duration_cast<std::chrono::nanoseconds>(
                              std::chrono::steady_clock::now().time_since_epoch()).count();
    long long room = s_room.load(std::memory_order_relaxed);
    long long reason = s_why.load(std::memory_order_relaxed);
    if (now - s_at_ns.load(std::memory_order_relaxed) > 250000000LL) {
        // /proc/meminfo answers both of its halves now -- the free figure and the anonymous pages -- so the whole
        // text is kept instead of stopping at the first line that matched, and /proc/self/status answers this
        // process's own swap. Both together are a few kB, and they are read at most four times a second.
        std::string meminfo, status, line;
        {
            std::ifstream f("/proc/meminfo");
            while (std::getline(f, line)) meminfo += line + '\n';
        }
        {
            std::ifstream f("/proc/self/status");
            while (std::getline(f, line)) status += line + '\n';
        }
        room = fnx::seat::pressure_kib(fnx::seat::mem_avail_kib(meminfo.c_str()), zb_cgroup_room_kib());
        const long long ceiling_kib = (long long) (tpopt::mem_cap_gib() * 1024.0 * 1024.0);
        const long long swap_kib = fnx::seat::swap_used_kib(status.c_str());
        // Growth, not level, unless the knob named a figure of its own. VmSwap only ever goes up: the page the kernel
        // pushed out at 03:00 and read back at 09:00 is still in the total, so the level says "pressure" for the rest
        // of the run and every layer hands its streamed pages back forever. The first reading has no predecessor to
        // be compared against, and "nothing has gone out since I started looking" is the honest answer for it.
        long long swap_delta_kib = -1;
        if (fnx::seat::swap_gate_by_growth() && swap_kib >= 0) {
            const long long seen = s_swap_seen.load(std::memory_order_relaxed);
            swap_delta_kib = (seen >= 0 && swap_kib > seen) ? swap_kib - seen : 0;
            s_swap_seen.store(swap_kib, std::memory_order_relaxed);
        }
        reason = (long long) fnx::seat::drain_why(room, floor_kib, swap_kib,
                                                  fnx::seat::swap_floor_kib(),
                                                  fnx::seat::anon_pages_kib(meminfo.c_str()),
                                                  ceiling_kib, swap_delta_kib);
        s_room.store(room, std::memory_order_relaxed);
        s_why.store(reason, std::memory_order_relaxed);
        s_at_ns.store(now, std::memory_order_relaxed);
    }
    if (avail_kib) *avail_kib = room;
    if (why) *why = reason;
    return reason != (long long) fnx::seat::DrainWhy::NONE;
}

void Model::zb_drain_spans(const fnx::expert_fill::Span* spans, int n) const {
    if (!spans || n <= 0) return;
    constexpr std::size_t PG = 4096;
    std::size_t handed = 0;
    for (int i = 0; i < n; ++i) {
        const uint8_t* p = spans[i].p;
        std::size_t bytes = spans[i].n;
        if (!p || bytes < PG) continue;
        // which shard of the model's own file this span lives in; one that lives in none is left alone
        int shard = -1;
        for (int s = 0; s < g.shards(); ++s) {
            const uint8_t* base = g.shard_base(s);
            if (!base) continue;
            if (p >= base && p < base + g.shard_size(s)) {
                shard = s;
                break;
            }
        }
        if (shard < 0) continue;
        const uint8_t* base = g.shard_base(shard);
        if (bytes > (std::size_t) ((base + g.shard_size(shard)) - p)) bytes = (std::size_t) ((base + g.shard_size(shard)) - p);
        std::uintptr_t at = 0;
        std::size_t len = 0;
        if (!fnx::seat::inner_pages((std::uintptr_t) p, bytes, PG, &at, &len)) continue;   // no whole page inside
        advise_inner_pages((const char*) p, bytes, MADV_DONTNEED);
        // A mapping starts at its file's first byte, so the page-aligned pointer range is the page-aligned file range.
        // Handing back that range, and not the range rounded down from the span's first byte, is what keeps a page
        // another tensor's start lives on in the cache.
        const off_t fo = (off_t) (at - (std::uintptr_t) base);
        int fd = ::open(g.shard_path(shard).c_str(), O_RDONLY);
        if (fd >= 0) {
            ::posix_fadvise(fd, fo, (off_t) len, POSIX_FADV_DONTNEED);
            ::close(fd);
        }
        handed += len;
    }
    if (!handed) return;
    // One line the first time, then one every 16 GiB: a pass asks per layer, and a pass that streams 47 layers per
    // chunk of tokens would otherwise drown the log in the very thing it is doing.
    static std::atomic<unsigned long long> s_total{0};
    static bool said = false;
    constexpr unsigned long long LOG_EVERY = 16ull << 30;
    const unsigned long long before = s_total.load(std::memory_order_relaxed);
    const unsigned long long total = before + (unsigned long long) handed;
    s_total.store(total, std::memory_order_relaxed);
    if (!said || total / LOG_EVERY > before / LOG_EVERY) {
        said = true;
        long long room = -1;
        long long reason = 0;
        zb_drain_wanted(&room, &reason);   // the cached answer: printing a line costs no second read
        const long long floor_kib = fnx::seat::drain_floor_kib();
        // Which half of the host asked. l_zb1 is the case where naming the room alone would have lied: the line would
        // have read "32 GiB of room" over 7.40 GiB of this process's own pages out on disk.
        char why_b[224];
        if (floor_kib <= 0) {
            std::snprintf(why_b, sizeof why_b, "no floor set (FNX_ZB_DRAIN_FLOOR_MIB=0)");
        } else {
            const char* half = "";
            if ((fnx::seat::DrainWhy) reason == fnx::seat::DrainWhy::SWAP)
                // Which rule said yes matters to whoever reads the line: the default now says pages are going out
                // NOW, while a run that named a figure of its own still means the total crossed it.
                half = fnx::seat::swap_gate_by_growth()
                           ? "; this process has put pages out on swap since the last look (FNX_ZB_SWAP_FLOOR_MIB)"
                           : "; this process has its own pages out on swap (FNX_ZB_SWAP_FLOOR_MIB)";
            else if ((fnx::seat::DrainWhy) reason == fnx::seat::DrainWhy::ANON)
                half = "; its anonymous pages have eaten the RAM ceiling (STRATA_TP_MEM_CAP_GIB)";
            if (room >= 0)
                std::snprintf(why_b, sizeof why_b, "%s of room under a floor of %lld MiB%s",
                              size_text((double) room * 1024.0).c_str(), floor_kib / 1024, half);
            else
                std::snprintf(why_b, sizeof why_b, "no room reported under a floor of %lld MiB%s",
                              floor_kib / 1024, half);
        }
        std::fprintf(stderr, "fnx: zero boot: streamed expert pages handed back: %s in all (%s this layer), %s\n",
                     size_text((double) total).c_str(), size_text((double) handed).c_str(), why_b);
    }
}

void Model::choose_residency() {
    resident.clear();
    score.clear();
    // prod's settings are the defaults: the arena, the coldest 3 GiB of experts in RAM, ranked by
    // data/expert-routes.bin (expert use tallied over an agentic code-review panel).
    // FNX_ARENA=0 and FNX_EXPERT_RAM_GIB=off together: every expert in VRAM, no expert cache
    const char* ram_s = std::getenv("FNX_EXPERT_RAM_GIB");
    const char* arena_s = std::getenv("FNX_ARENA");
    if (arena_s && std::strcmp(arena_s, "0") && std::strcmp(arena_s, "1"))
        throw std::runtime_error(std::string("fnx: FNX_ARENA: 0 or 1, not '") + arena_s + "'");
    arena = !arena_s || !std::strcmp(arena_s, "1");
    const bool cache = !(ram_s && !std::strcmp(ram_s, "off"));
    double ram_gib = 3.0;
    if (ram_s && cache) {
        char* end = nullptr;
        ram_gib = std::strtod(ram_s, &end);
        if (end == ram_s || *end || ram_gib < 0)
            throw std::runtime_error(std::string("fnx: FNX_EXPERT_RAM_GIB: GiB (0 or more) or off, not '") + ram_s + "'");
    }
    if (arena && !cache) throw std::runtime_error("fnx: FNX_EXPERT_RAM_GIB=off needs FNX_ARENA=0 (the arena lends the cache's slots)");
    if (cache) {
        const double want = ram_gib * (double) (1ull << 30);
        const char* prof_s = std::getenv("FNX_EXPERT_PROFILE");
        const std::string prof_d = std::string(FNX_DIR) + "/data/expert-routes.bin";
        const char* prof = prof_s ? prof_s : prof_d.c_str();
        std::vector<unsigned> cnt((size_t) 2 * NL * NEXP);
        {
            std::FILE* f = std::fopen(prof, "rb");
            if (!f || std::fread(cnt.data(), sizeof(unsigned), cnt.size(), f) != cnt.size() || std::fgetc(f) != EOF)
                throw std::runtime_error(std::string("fnx: FNX_EXPERT_PROFILE ") + prof + ": not " + std::to_string(cnt.size()) + " tallies");
            std::fclose(f);
        }
        // decode and prompt picks weighted equally (each kind's share of its total), per byte; the coldest go to RAM
        double td = 0, tp = 0;
        for (int i = 0; i < NL * NEXP; ++i) { td += cnt[(size_t) i]; tp += cnt[(size_t) (NL * NEXP + i)]; }
        std::vector<double> bytes(NL);
        std::vector<std::pair<size_t, size_t>> sizes(NL);
        score.assign((size_t) NL * NEXP, 0.0);
        for (int l = 0; l < NL; ++l) {
            const std::string b = "blk." + std::to_string(l) + ".";
            sizes[(size_t) l] = {(g.t(b + "ffn_gate_exps.weight").nbytes + g.t(b + "ffn_up_exps.weight").nbytes) / NEXP,
                                g.t(b + "ffn_down_exps.weight").nbytes / NEXP};
            bytes[(size_t) l] = (double) sizes[(size_t) l].first + sizes[(size_t) l].second;
            for (int e = 0; e < NEXP; ++e) {
                const size_t i = (size_t) l * NEXP + e;
                score[i] = (cnt[i] / std::max(1.0, td) + cnt[(size_t) NL * NEXP + i] / std::max(1.0, tp)) / bytes[(size_t) l];
            }
        }
        auto plan = expert_residency(sizes, score, NEXP, EXPERT_WINDOW_SLOTS, want, ram_extra);
        resident = std::move(plan.resident);
        std::fprintf(stderr, "fnx: %d of %d routed experts (%.1f GiB) in RAM, ranked by %s%s\n", plan.count, NL * NEXP, plan.moved / (1ull << 30), prof,
                     ram_extra ? (" (" + std::to_string(ram_extra) + " of them because VRAM was short)").c_str() : "");
    }
}

namespace {
template <typename F>
void each_card(std::vector<CardW>& cards, F f) {
    std::vector<std::thread> th;
    std::vector<std::string> errs(NCARD);
    for (int c = 0; c < NCARD; ++c)
        th.emplace_back([&, c] {
            try {
                ck(cudaSetDevice(cards[c].dev), "cudaSetDevice");
                f(cards[c]);
            } catch (const std::exception& e) { errs[c] = e.what(); }
        });
    for (auto& t : th) t.join();
    for (int c = 0; c < NCARD; ++c)
        if (!errs[c].empty()) throw std::runtime_error("card " + std::to_string(c) + ": " + errs[c]);
}
}  // namespace

void Model::place_experts() {
    choose_residency();
    each_card(cards, [&](CardW& c) {
        if (c.ec_host_gu.size() != (size_t) NL * NEXP) throw std::runtime_error("fnx: placing experts needs their host copies");
        const size_t before = c.bytes;
        Up up{c, nullptr, &c.expert_mem};
        if (resident.empty()) {   // every expert in VRAM: each layer's host copy is one block
            for (int l = 0; l < NL; ++l) {
                LayerW& L = c.L[(size_t) l];
                L.gu_e.p = up.put<uint8_t>(c.ec_host_gu[(size_t) l * NEXP], (size_t) NEXP * L.gu_e_stride);
                L.down_e.p = up.put<uint8_t>(c.ec_host_dn[(size_t) l * NEXP], (size_t) NEXP * L.down_e_stride);
            }
        } else {
            const std::vector<const char*> hgu = c.ec_host_gu, hdn = c.ec_host_dn;
            up.expert_cache(resident, hgu, hdn, arena ? &score : nullptr);
        }
        c.expert_bytes = c.bytes - before;
    });
}

void Model::free_experts() {
    each_card(cards, [&](CardW& c) {
        for (void* p : c.expert_mem) ck(cudaFree(p), "free experts");
        c.expert_mem.clear();
        c.bytes -= c.expert_bytes;
        c.expert_bytes = 0;
        c.ec = ExpertCache{};
        c.ec_owner0.clear();
        c.ec_slot0.clear();
        for (LayerW& L : c.L) {
            L.gu_e.p = L.down_e.p = nullptr;
            L.gu_e.ep = L.down_e.ep = nullptr;
        }
    });
}

// FNX_MLOCK_AFTER_DROP: the part of the word tables the load had to leave unlocked, locked now - the expert tier has
// just given back the host copies that were spending it (l2_offload.cu's drop_host). Nothing here is needed to run:
// those rows stay plain reads through the mapping, so a start that locks nothing more runs the same, only slower if
// the box later reclaims the pages. A no-op when the knob is off, when the tables are locked end to end, or when the
// tier handed nothing back. It sits out here, past the loading helpers, because it is a member of Model.
void Model::lock_after_drop() {
    if (env_int("FNX_MLOCK_AFTER_DROP", 0) != 1) return;
    if (table_locks.empty()) return;
    std::vector<LockPart> parts;
    uint64_t want = 0;
    for (const TableLock& t : table_locks) {
        const size_t locked = std::min(t.locked, t.nbytes);
        if (locked >= t.nbytes) continue;
        LockPart p;
        p.name = t.name.c_str();
        p.data = t.data + locked;
        p.nbytes = t.nbytes - locked;
        parts.push_back(p);
        want += lock_page_ceil(p.nbytes) + kLockPage;
    }
    if (parts.empty()) return;
    const LockOutcome out = lock_parts(parts, read_lock_env(want), default_mlock, table_prefault());
    std::string line = "fnx: word tables after the tier's copy back: " + size_text((double) out.locked) + " newly locked";
    if (l2::ctx().freed) line += ", against the " + size_text((double) l2::ctx().freed) + " the tier handed back";
    if (out.locked < out.want) line += ", " + size_text((double) (out.want - out.locked)) + " still unlocked";
    std::fprintf(stderr, "%s\n", line.c_str());
}

// ---------------------------------------------------------------- the holder's tables for a worker
// Per card what load_card stored (the geometry the constructor sets again): its pointers, the layers, the experts'
// host copies. card_fields lists them once for both directions; a field added to CardW without it fails the size check.
namespace {
static_assert(std::is_trivially_copyable<LayerW>::value && std::is_trivially_copyable<DW>::value, "layers copied as bytes");
struct Img {
    std::string s;
    size_t at = 0;
    template <typename T> void put(const T& v) { s.append((const char*) &v, sizeof v); }
    template <typename T> void get(T& v) {
        if (at + sizeof v > s.size()) throw std::runtime_error("fnx: the holder's image is short");
        std::memcpy((void*) &v, s.data() + at, sizeof v);
        at += sizeof v;
    }
    template <typename T> void put_vec(const std::vector<T>& v) {
        put((uint64_t) v.size());
        s.append((const char*) v.data(), v.size() * sizeof(T));
    }
    template <typename T> void get_vec(std::vector<T>& v) {
        uint64_t n = 0;
        get(n);
        if (at + n * sizeof(T) > s.size()) throw std::runtime_error("fnx: the holder's image is short");
        v.resize(n);
        std::memcpy((void*) v.data(), s.data() + at, n * sizeof(T));
        at += n * sizeof(T);
    }
};
template <typename F>
void card_fields(CardW& c, F f) {
    f(c.vmap), f(c.head_norm), f(c.head_down), f(c.head_up), f(c.out), f(c.ple_key), f(c.ple_value), f(c.ple_norm_key),
        f(c.ple_norm_query), f(c.ple_norm_conv), f(c.ple_conv), f(c.bytes), f(c.host_bytes);
}
#if !FNX_27B   // the 27B has no holder (plain loads only)
// Grown by the cache's five bars (ExpertCache, model.hpp) and by the window's promotion flag: values the loader
// reads from the environment, or a word the engine writes on the card, in every process - not addresses a worker
// has to be told about, so they join neither card_fields nor the image, and this size only records that the holder's
// picture of a card is thirty-two bytes wider than it was.
// Grown again by FNX_ZERO_BOOT's seat column (ec_seat0, model.hpp): one more std::vector, 24 bytes of host numbers,
// read only by the process that loaded the card (the arena's own fill reaches an absent expert through it). It joins
// neither card_fields nor card_ptrs, so a worker's picture of a card does not change shape at all; this line only
// records that a card here is twenty-four bytes wider than it was.
// Grown a third time by FNX_ZERO_BOOT's cold expert pools (cold_pool, model.hpp): one more std::vector of host
// pointers, one per layer, each owning a page-locked pool and the file geometry it answers. The worker's image carries
// expert addresses, not pools, and a cold pool belongs to the process that loaded the card. It joins neither
// card_fields nor card_ptrs, so a worker's picture of a card does not change shape at all; this line only records that
// a card here is twenty-four bytes wider than it was.
static_assert(sizeof(CardW) == 1024, "CardW changed: put what load_card stores in card_fields, then update this size");
#endif
// every address load_card stores, in a card and in a layer: a worker moves them to where it mapped the holder's memory
template <typename F>
void card_ptrs(CardW& c, F f) {
    auto q8 = [&](Q8S& s) { f(s.q), f(s.d); };
    auto dw = [&](DW& d) { f(d.p), q8(d.s), f(d.ep); };
    f(c.vmap), f(c.head_norm), q8(c.head_down), q8(c.head_up), dw(c.out), dw(c.ple_key), dw(c.ple_value), f(c.ple_norm_key),
        f(c.ple_norm_query), f(c.ple_norm_conv), f(c.ple_conv);
    for (LayerW& w : c.L) {
        for (int h = 0; h < 2; ++h) f(w.hc_norm[h]), q8(w.hc_down[h]), q8(w.hc_up[h]), f(w.hc_inj[h]);
        f(w.router), dw(w.qkv), dw(w.z), dw(w.ssm_out), dw(w.qkvz), f(w.ab), f(w.conv), f(w.alpha), f(w.beta), f(w.ssm_a),
            f(w.dt_bias), f(w.ssm_norm);
        dw(w.wq), dw(w.wk), dw(w.wv), dw(w.wo), f(w.q_norm), f(w.k_norm), f(w.idx_wq), f(w.idx_wk), dw(w.idx_qk), f(w.idx_qn),
            f(w.idx_kn);
        dw(w.gu_e), dw(w.down_e), dw(w.sh_gu), dw(w.sh_down);
    }
    for (const char*& p : c.ec_host_gu) f(p);
    for (const char*& p : c.ec_host_dn) f(p);
}
#if !FNX_27B
static_assert(sizeof(LayerW) == 952, "LayerW changed: put its new addresses in card_ptrs, then update this size");
#endif
}  // namespace

std::string Model::image() const {
    Img m;
    m.put((uint32_t) 0x31474d49);   // "IMG1"
    for (const CardW& cc : cards) {
        CardW& c = const_cast<CardW&>(cc);
        card_fields(c, [&](auto& v) { m.put(v); });
        m.put_vec(c.L);
        m.put_vec(c.ec_host_gu);
        m.put_vec(c.ec_host_dn);
    }
    return m.s;
}

void Model::restore(const std::string& image, const Store& store) {
    Img m{image};
    uint32_t magic = 0;
    m.get(magic);
    if (magic != 0x31474d49) throw std::runtime_error("fnx: not a holder's image");
    for (CardW& c : cards) {
        card_fields(c, [&](auto& v) { m.get(v); });
        m.get_vec(c.L);
        m.get_vec(c.ec_host_gu);
        m.get_vec(c.ec_host_dn);
        if (c.L.size() != (size_t) NL) throw std::runtime_error("fnx: the holder's image has another layer count");
        card_ptrs(c, [&](auto& p) { store.move_ptr(p); });
    }
    if (m.at != image.size()) throw std::runtime_error("fnx: the holder's image is longer than its cards");
}

}  // namespace fnx
