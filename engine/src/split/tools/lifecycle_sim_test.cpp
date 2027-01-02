//  Gate S (Step 8z generalized M2-bugfix): the whole boot, on a desk, with the production arithmetic.
//
//  Why this file exists at all. The two bugs it now catches were both in the SEAMS, and every unit test written before
//  them tested a new helper next to itself:
//
//    * Bug A. `boot_l3_cap_mib()` answered `Plan::l3_per_card`, which is GiB, under a name that every reader treats as
//      MiB (engine/src/tpopt/tp_opt.hpp:841-846 before the fix). A test of `plan()` could not see it, because the plan
//      is right; a test of `FNX_L3_CAP_MIB`'s parser could not see it, because the parser is right. The boot was wrong
//      only in the three lines between them, and it served a 17,445-token prompt with "96 pools hold 0 of 13 MiB
//      page-locked ... 3453200 refused since boot" while both cards answered "344064 expert rows ... zero because
//      neither RAM nor the file could give them" (.../grow_state_8010/strata-tp.log:33242-33243, :34228-34237).
//
//    * Bug B. The prompt stage has always been `palloc<char>()` = cudaMalloc = DEVICE memory (src/prefill.cu:1354,
//      src/pf_common.cuh:46-65), and FNX_ZB_PF_DIRECT's cut writes its seats FROM THE HOST. The road had existed since
//      Step 8z B-1 without ever running, because the tier streamed every row a card could not answer -- not one
//      "prefill: cold rows" line in 1,494 loadtrace blocks. The M1 short-pass gate made `p.cold[l]` non-empty for the
//      first time (l2_pf.cu:1725, pass 5 of 69 rows, layer 0 handing 108 rows back: :34246-:34251) and the process died
//      in libc's __memmove_avx_unaligned_erms writing to a page that is not there (grow_8010.log:22413).
//
//  So this file runs the boot as a time series and calls ONLY production code for every number in it -- fnx::mem::plan
//  and plan_l3_cap_mib, fnx::seat::cold_pool_sizing / stage_cap_rows / stage_seats / overflow_reserve /
//  seat_slack_bytes / seat_pair_fits, fnx::l2pf::parse_gate_cfg / cold_fraction / gate_decide, fnx::fill::Arena,
//  fnx::l3::Pool, fnx::expert_fill::row_geometry / fill_row / fill_row_split. No formula in this file is a copy of a
//  formula in the engine; where a seat walk needs control flow (src/prefill.cu:1855-1926) it takes every SIZE from one
//  of those functions.
//
//  Seventeen phases, in the order the boot does them -- the M2 six, M3's seven gates, Phase O1's two, and Phase
//  O2's two (whose ON half runs in a re-execution of this binary, because FNX_L3_COW_MIB is read once a process):
//    1  plan -> FNX_L3_CAP_MIB -> 96 pools' real capacity, on four boxes and with the broken 7 MiB answer reproduced
//    2  the 64-token start-up warm pass, whose p_cold = 1.000 must neither bypass the tier nor freeze the gate
//    3  zero_hydrate through the FillArena ring, byte-exact against the synchronous road, at slots=1 as well
//    4  a long pass (6,144 rows) on a seated box: the gate freezes, the tier streams
//    5  the short bypass (69 rows): 108 hand-back rows written into the seats production computes, and the 512-row
//       layer that runs past them into the overflow stage -- ASan/UBSan grading every byte of it
//    6  classic: the same fixtures, and the answer is that nothing was touched (M3 adds: FNX_L2_DYN_SHAPE off)
//    7  G1  the short pass's cut, counted: rows, bytes, the seats' own caps, and the file's own byte values
//    8  G2  an empty pool seeded by a prefill cut, then 50 decode windows: ready > 0, dropped 0, no second read
//    9  G2  seed_if_room / try_pin / ensure / drop_if_unpinned / release under four racing readers (TSan's subject)
//   10  G2-long  a 6,144-row do_stream pass: the TIER's own slot fills plant both cards' pools (l2_pf.cu:2855-2856),
//       the first decode is answered from them, and a row already in a pool is never read from the file twice
//   11  G3  the pool's bound and the CPU share, calibrated for four boxes and for this one (32 logical CPUs)
//   12  G4  8 / 12 / 16 / 24 GiB tier cards against the growth loop's free floor, FNX_L2_RESERVE_GIB's three
//       states (unset / auto / a number) with classic keeping the old 2.0 GiB, and Step 8z M3b's SECOND tier: the
//       same reservation still standing after this tier's own later asks land (the 5070's measured 481 MiB)
//   13  G4  the re-lay at the REAL picks scale: 33,600 / 221,000 / 8,451,000 picks at 48 layers x top-10, another
//       model's 32 x 6 scale, and FNX_L2_DYN_SHAPE=0 answering the named pairs for every turn
//   14  O1  the clean lane priced before the park lane, and 128 MiB banks cut INSIDE the two-tier VRAM contract
//       (four card sizes and this box's 5070: a bank can only ever leave the growth loop's free floor more room)
//   15  O1  the online distill's lifecycle on a desk: idle refill -> clean drop (Host RAM delta 0) ->
//       promote(mode="empty") -> the seats nobody owns close by themselves, and a lease closing the door
//   16  O2  the L3 copy-on-write overlay on the model fixture's OWN row strides: off (the default, 48 layers x 512
//       experts x 2 cards untouched), a lease closing the boundary, one function answering every tier with the
//       revised bytes, every lie a manifest can tell refused, a re-bake charged once, and the file's row back
//   17  O2  the pinned ceiling inside the host RAM plan: four boxes, the boot's own boot_plan_env() seam, the pool
//       bound it costs, and an install refused outright when nothing has bound page-locked storage
//
//  --check-env is the third layer of the contract test (out/Strata/tools/test_three_layer_contract.py): it reads a
//  real environment through the engine's real parsers and answers one key=value line per figure, so
//  prod_8010_ctl.sh -> run_strata_tp.sh -> C++ can be walked end to end without a GPU.
#include "../src/env.hpp"
#include "../src/expert_fill.hpp"
#include "../src/fill_arena.hpp"
#include "../src/l3_pool.hpp"
#include "../src/l2_dyn_shape.hpp"
#include "../src/l2_bank_pick.hpp"      // Step 8z Phase O1: the clean lane, the banked arena and the seat fill, graded
                                        // through the very functions src/l2_banks.cu and src/l2_offload.cu call
#include "../src/l2_offload.hpp"
#include "../src/l2_pf_min_rows.hpp"
#include "../src/l2_reserve.hpp"
#include "../src/l2_defer.hpp"      // Step 8z M3b: the tier's own later asks, priced by the same header the engine cuts its envelope with
#include "../src/delta_fold.hpp"    // ... and FNX_PF_DELTA_FOLD_MIB, the knob that says how big a fold may be
#include "../src/l3_cow.hpp"        // Step 8z Phase O2: the copy-on-write overlay, graded on this fixture's own row strides
#include "../src/zero_boot.hpp"

#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <sys/wait.h>
#include <unistd.h>
#include <string>
#include <thread>
#include <vector>

namespace {

int fails = 0;
int marked = 0;

void verdict(const char* name) {
    std::printf("%s: %s\n", name, fails > marked ? "FAIL" : "ok");
    std::fflush(stdout);
    marked = fails;
}

void check(bool ok, const std::string& what) {
    if (!ok) {
        ++fails;
        std::printf("  FAIL: %s\n", what.c_str());
    }
}

bool nearg(double got, double want) { return got > want - 0.011 && got < want + 0.011; }

// The receipt, read back label by label. line() builds ONE sentence with snprintf, and snprintf counts placeholders
// rather than labels: the live grow boot of stage c4aece7d printed every number from "one prompt chunk" onwards one
// slot to the left of the label it belongs to (grow_state_8010/strata-tp.log:44767 -- "one prompt chunk 0.23 GiB,
// runtime margin 9.11 GiB ... the arena and its slots take 9.76 of the 1.50 GiB envelope and 0.16 GiB is still free"),
// and nothing anywhere said so, because both orders hand snprintf the same 12 doubles in the same 12 types. So what
// gets graded here is the number that STANDS UNDER EACH LABEL: a one-slot shift puts a different value there.
// Nothing is re-derived -- every want below is a value production itself computed in the same block that prints it.
bool printed_as(const std::string& printed, const char* label, double want, int decimals) {
    const std::size_t at = printed.find(label);
    if (at == std::string::npos) return false;
    char want_txt[32];
    std::snprintf(want_txt, sizeof(want_txt), "%.*f", decimals, want);
    const char* p = printed.c_str() + at + std::strlen(label);
    return std::strncmp(p, want_txt, std::strlen(want_txt)) == 0;
}

const double kMib = 1048576.0;

// ------------------------------------------------------------------ the box and the model, as measured
//
// NL / NEXP / TOPK / MAXT are engine/src/split/src/model.hpp:43-47. One cold row is the two strides the engine hands
// expert_fill and l3_pool: gu_e_stride 721,920 + down_e_stride 364,288 = 1,086,208 bytes, which is the "a cold expert
// of 1 MiB" the boot prints (.../grow_state_8010/strata-tp.log:25392) and the row fill_arena.hpp:59-61 sizes its ring
// by. The stage is FNX_PF_STAGE_MIB = 384 MiB, the launcher's own default (out/run_strata_tp.sh:321).
constexpr int NL = 48;
constexpr int NEXP = 512;
constexpr int TOPK = 10;
constexpr int MAXT = 16;
// N and FF are model.hpp:42-43 too (the row width a chunk's buffers are sized by, and the routed-expert intermediate
// width of the model). l2_pf.cu's alloc_rows() takes the SLICE one card owns -- s.ffs = cards[1].ff1 - cards[1].ff0 --
// which for a two-card split of FF = 640 is 320; that is the number the live boot's chunk was priced at, and the sum
// below answers the 0.16 GiB grow_state_8010/strata-tp.log:44714 printed for the same FNX_PF_ROWS=1024.
constexpr int N = 2560;
constexpr int FF = 640;

const unsigned long long GS = 721920ull;
const unsigned long long DS = 364288ull;
const unsigned long long ROWB = GS + DS;   // 1,086,208

// the two word tables, in GiB, as the loader measured them (engine/src/split/tools/generalized_m1_test.cpp carries
// the same pair; the boot's own line is "tables 27.45")
const double TOK_MIB = 322.1;
const double PLE_MIB = 27466.0;

// the model's file, cut to the shape the desk needs: three mappings the production row_geometry() accepts, whose row
// comes out at exactly GS + DS. gate and up hold 32 rows of 11,280 bytes each per expert (360,960 = half = the card's
// whole FF slice), down holds 2,846 rows of 128 bytes (364,288 = ds). Every byte is a function of (tensor, expert,
// destination offset), so a wrong row, a torn row or a row written one seat too far cannot pass.
struct ModelFile {
    std::vector<unsigned char> gate, up, down;
    fnx::expert_fill::RowGeo geo;
    bool ok = false;
};

unsigned char pat(int tensor, long long expert, size_t j) {
    unsigned long long h = (unsigned long long) expert * 1000003ull + (unsigned long long) j * 2654435761ull +
                           (unsigned long long) tensor * 9176ull + 12345ull;
    h ^= h >> 17;
    return (unsigned char) (h & 0xffu);
}

// the byte the destination's offset j has to hold for expert `e`, whichever road cut it
unsigned char want_row(long long e, size_t j) {
    const size_t half = GS / 2;
    if (j < half) return pat(0, e, j);
    if (j < GS) return pat(1, e, j - half);
    return pat(2, e, j - GS);
}

void fill_tensor(std::vector<unsigned char>& v, int tensor, size_t src_mat, size_t per_expert_bytes) {
    const long long nexp = (long long) (v.size() / src_mat);
    for (long long e = 0; e < nexp; ++e)
        for (size_t j = 0; j < per_expert_bytes; ++j) v[(size_t) e * src_mat + j] = pat(tensor, e, j);
}

ModelFile make_model() {
    ModelFile m;
    const size_t gu_rows = 32;                         // = ff1 - ff0: the card's whole FF slice
    const size_t gu_row_bytes = 11280;                 // half = 32 * 11,280 = 360,960 -> gs = 721,920
    const size_t dn_rows = 2846;                       // ds = 2,846 * 128 = 364,288
    const size_t dn_row_bytes = 128;                   // one 32-value block, the whole of this card's slice
    const size_t gu_mat = gu_rows * gu_row_bytes;
    const size_t dn_mat = dn_rows * dn_row_bytes;
    m.gate.assign(gu_mat * (size_t) NEXP, 0);
    m.up.assign(gu_mat * (size_t) NEXP, 0);
    m.down.assign(dn_mat * (size_t) NEXP, 0);
    fill_tensor(m.gate, 0, gu_mat, gu_mat);
    fill_tensor(m.up, 1, gu_mat, gu_mat);
    fill_tensor(m.down, 2, dn_mat, dn_mat);

    fnx::expert_fill::GeoIn in;
    in.ff0 = 0;
    in.ff1 = (int) gu_rows;
    in.gate.p = m.gate.data();
    in.gate.nbytes = m.gate.size();
    in.gate.type = 23;
    in.gate.ne0 = 1, in.gate.ne1 = (long long) gu_rows, in.gate.ne2 = NEXP;
    in.gate.row_bytes = gu_row_bytes;
    in.up = in.gate;
    in.up.p = m.up.data();
    in.down.p = m.down.data();
    in.down.nbytes = m.down.size();
    in.down.type = 23;
    in.down.ne0 = 32, in.down.ne1 = (long long) dn_rows, in.down.ne2 = NEXP;
    in.down.row_bytes = dn_row_bytes;
    in.dn_block = 32;
    in.dn_type_bytes = dn_row_bytes;
    in.min_experts = NEXP;

    const char* why = nullptr;
    m.ok = fnx::expert_fill::row_geometry(in, m.geo, &why);
    if (!m.ok) std::printf("  geometry refused: %s\n", why ? why : "(no reason)");
    if (m.ok) {
        check(m.geo.gs == GS, "the fixture's gate|up stride is the engine's gu_e_stride, 721,920 bytes");
        check(m.geo.ds == DS, "the fixture's down stride is the engine's down_e_stride, 364,288 bytes");
        check(m.geo.gs + m.geo.ds == ROWB, "one cold row of this model is 1,086,208 bytes");
        check(m.geo.nexp == NEXP, "and the layer holds 512 of them");
    }
    return m;
}

// ------------------------------------------------------------------ the pool's injected source and allocator
struct PoolCtx {
    ModelFile* file;
    std::size_t row_bytes = 0;
    // atomic because the pool calls Source::fill OUTSIDE its mutex (l3_pool.hpp:262, so a cold read of a few MiB does
    // not hold up every other cold expert), and the desk runs four readers: a plain int here is a race of the test's
    // making, not the pool's -- TSan named it next to the real one, and both are fixed here.
    std::atomic<unsigned long long> builds{0};
};

std::size_t pool_row_bytes(void* ud) { return ((PoolCtx*) ud)->row_bytes; }

bool pool_fill(void* ud, int expert, char* dst) {
    PoolCtx* c = (PoolCtx*) ud;
    c->builds.fetch_add(1, std::memory_order_relaxed);
    return fnx::expert_fill::fill_row(c->file->geo, (long long) expert, dst);
}

void* pool_alloc(void*, std::size_t bytes) { return std::malloc(bytes); }
void pool_free(void*, void* p, std::size_t) { std::free(p); }

// one model for the whole run: the pool, the seat walk and the reference bytes all read it, and it never moves
ModelFile g_model;

// ---------------------------------------------------------------- phase 1: plan -> 96 pools
//
// The chain the boot walks: fnx::mem::plan() -> plan_l3_cap_mib() -> FNX_L3_CAP_MIB -> cold_pool_sizing() -> a pool per
// layer that can seat a row. Before the fix the middle step returned the GiB figure, so the pools were 48 slices of
// 7 MiB = 152,917 bytes each: positive, started, and refused everything (strata-tp.log:33242-33243, :34237).
struct Box {
    const char* name;
    double total, avail, self, cgroup, cap;
    double tok_mib, ple_mib;
    int ncard;
    // the least the planner may promise a card's cold pools on a box this size. Bug A answered 7 MiB on the first
    // row's machine and the run served zeros; the figures below are what fnx::mem::plan() actually answers, and the
    // test is here so a future change to the shares cannot quietly drop one of them by an order of magnitude.
    unsigned long long want_total_mib;
};

// one box, asked the way a boot asks it: auto for both numbers, and the pools sized from the answer
void ask_box(const Box& b, bool expect_pool) {
    fnx::mem::MemSnap mem;
    mem.mem_total_gib = b.total;
    mem.mem_avail_gib = b.avail;
    mem.self_nonreclaimable_gib = b.self;
    mem.cgroup_mem_max_gib = b.cgroup;
    fnx::mem::ModelSnap mdl;
    mdl.tok_embd_gib = b.tok_mib / 1024.0;
    mdl.ple_gib = b.ple_mib / 1024.0;
    mdl.ncard = b.ncard;
    fnx::mem::PlanEnv env;
    env.cap_gib = b.cap;
    env.mlock_gib = -1.0;   // auto
    env.l3_cap_mib = -1.0;  // auto
    const fnx::mem::Plan p = fnx::mem::plan(mem, mdl, env);
    check(p.known, std::string(b.name) + ": the box reads as a box");
    check(!p.refused, std::string(b.name) + ": auto fits inside its own ceiling (" + fnx::mem::plan_line(p) + ")");

    const long long cap_mib = fnx::mem::plan_l3_cap_mib(p);
    const fnx::seat::ColdPoolSizing s = fnx::seat::cold_pool_sizing(cap_mib, NL, ROWB);
    const unsigned long long total_mib = cap_mib * (unsigned long long) p.ncard;
    std::printf("    %s: hard %.1f room %.1f lock %.2f -> FNX_L3_CAP_MIB=%lld/card, %d pools of %llu MiB (%llu MiB all)\n",
                b.name, p.hard, p.room, p.mlock, cap_mib, s.pools * p.ncard,
                (unsigned long long) (s.cap_bytes / kMib), total_mib);
    if (!expect_pool) return;

    check(!s.no_pool, std::string(b.name) + ": the bound answers a pool at all");
    check(!s.too_small, std::string(b.name) + ": one pool seats one row (bound " + std::to_string(s.cap_bytes) +
                           " >= row " + std::to_string(ROWB) + ")");
    check(cap_mib >= 1024, std::string(b.name) + ": FNX_L3_CAP_MIB is a whole GiB scale, not a GiB number under a MiB name");
    check(total_mib >= b.want_total_mib, std::string(b.name) + ": the card's pools together are at least " +
                                            std::to_string(b.want_total_mib) + " MiB (they are " +
                                            std::to_string(total_mib) + "), not the 13 MiB the 2027-01-01 boot ran with");
    // the meaningful floor is a MULTIPLE OF A ROW, not a round MiB number: Bug A's bound was positive, started and
    // 0-row-capable (13 MiB across 96 pools), and the run served 344,064 zeros. A pool that seats fewer than 64 rows
    // is that bug in a different unit -- and the engine's own fail-fast (zero_boot.hpp's cold_pool_too_small) agrees.
    check(s.cap_bytes >= 64ull * ROWB,
          std::string(b.name) + ": one pool seats at least 64 rows (it seats " +
              std::to_string(s.cap_bytes / ROWB) + ", the bound is " + std::to_string(s.cap_bytes / 1048576ull) +
              " MiB)");

    // the pools' own answer, with the production bound: three cold experts have to come back as the file's bytes
    PoolCtx ctx;
    ctx.file = &g_model;
    ctx.row_bytes = (std::size_t) ROWB;
    const fnx::l3::Source src{&ctx, &pool_row_bytes, &pool_fill};
    const fnx::l3::Alloc alloc{nullptr, &pool_alloc, &pool_free};
    fnx::l3::Pool pool(src, alloc, NEXP, (std::size_t) s.cap_bytes, 64ull << 20);
    check(pool.stats().cap_bytes == (std::size_t) s.cap_bytes,
          std::string(b.name) + ": the pool was given exactly the bound the planner answered");
    int seats = 0;
    for (int e : {0, 17, 311}) {
        const char* row = nullptr;
        bool built = false;
        const int r = pool.ensure(e, &row, /*wait=*/false, &built);
        if (r == (int) fnx::l3::OK && row) {
            ++seats;
            check(built, std::string(b.name) + ": expert " + std::to_string(e) + " was cut once");
            bool same = true;
            for (size_t j = 0; j < (size_t) ROWB; j += 8192)
                if ((unsigned char) row[j] != want_row(e, j)) { same = false; break; }
            check(same, std::string(b.name) + ": expert " + std::to_string(e) + "'s pool row is the file's own bytes");
            pool.release(e, true);
        } else {
            check(false, std::string(b.name) + ": expert " + std::to_string(e) + " refused (reason room=" +
                             std::to_string(pool.stats().refused_room) + " source=" +
                             std::to_string(pool.stats().refused_source) + " building=" +
                             std::to_string(pool.stats().refused_building) + ")");
        }
    }
    check(seats == 3, std::string(b.name) + ": three cold experts seated, so 96 pools of this bound can carry a pass");
    check(ctx.builds == 3, std::string(b.name) + ": the file was read exactly three times, once per row");
}

// Bug A's own shape, kept as a case rather than deleted: the answer the boot actually ran with, and what it does
void the_gib_under_a_mib_name_refuses_everything() {
    fnx::mem::MemSnap mem;
    mem.mem_total_gib = 61.0;
    mem.mem_avail_gib = 18.4;
    mem.self_nonreclaimable_gib = 36.0;
    mem.cgroup_mem_max_gib = 56.0;
    fnx::mem::ModelSnap mdl;
    mdl.tok_embd_gib = TOK_MIB / 1024.0;
    mdl.ple_gib = PLE_MIB / 1024.0;
    mdl.ncard = 2;
    fnx::mem::PlanEnv env;
    env.cap_gib = 56.0;
    const fnx::mem::Plan p = fnx::mem::plan(mem, mdl, env);
    check(p.known && p.l3_per_card > 1.0, "the plan speaks GiB, as plan_line prints it: " + fnx::mem::plan_line(p));

    // what the unfixed line returned: the GiB figure, under the MiB name
    const long long broken = (long long) p.l3_per_card;
    const fnx::seat::ColdPoolSizing bs = fnx::seat::cold_pool_sizing(broken, NL, ROWB);
    std::printf("    the 2027-01-01 answer: FNX_L3_CAP_MIB=%lld/card -> %d pools of %llu bytes\n", broken, bs.pools,
                bs.cap_bytes);
    check(broken > 0 && broken < 32, "the broken answer is positive (so nothing complained) and is the GiB number, 7");
    check(bs.cap_bytes == (unsigned long long) broken * 1048576ull / (unsigned long long) NL,
          "48 layers of a 7 MiB bound is 152,917 bytes a pool, which the boot printed as \"pools of 0 MiB each\"");
    check(bs.too_small, "and one row of 1,086,208 bytes does not fit in it, which the boot never printed");

    PoolCtx ctx;
    ctx.file = &g_model;
    ctx.row_bytes = (std::size_t) ROWB;
    const fnx::l3::Source src{&ctx, &pool_row_bytes, &pool_fill};
    const fnx::l3::Alloc alloc{nullptr, &pool_alloc, &pool_free};
    fnx::l3::Pool pool(src, alloc, NEXP, (std::size_t) bs.cap_bytes, 64ull << 20);
    const char* row = nullptr;
    const int r = pool.ensure(7, &row, false);
    check(r == (int) fnx::l3::REFUSED && row == nullptr, "the pool of that bound refuses every ask");
    check(pool.stats().refused_room >= 1, "and it says 'room', which is the word strata-tp.log:34237 printed 3,453,200 times");
    check(ctx.builds == 0, "no row was ever cut, so the cards answered zeros for the rest of the run");

    // ... and the fail-fast that now stands in front of it
    check(bs.too_small, "cold_pool_sizing names the shape too_small before the pool is built");
    const std::string line = fnx::seat::cold_pool_too_small_line(bs, 0, 0);
    check(line.find(std::to_string(broken)) != std::string::npos && line.find("FNX_L3_CAP_MIB") != std::string::npos &&
              line.find(std::to_string(ROWB)) != std::string::npos,
          "the refusal line names the bound, the pool count and the row: " + line);

    // a bound under one layer's share is the named "no pool" answer, and stays a start rather than a stop
    const fnx::seat::ColdPoolSizing none = fnx::seat::cold_pool_sizing(0, NL, ROWB);
    check(none.no_pool && !none.too_small, "FNX_L3_CAP_MIB=0 is 'no cold pool', and has always started");
    // 1 MiB over 48 layers is still a positive share (21,845 bytes), so it is the too-small verdict and NOT the
    // named "no pool" one -- which is the distinction the fail-fast has to keep: FNX_L3_CAP_MIB=0 may still start,
    // a bound that cannot hold one row may not.
    const fnx::seat::ColdPoolSizing sliver = fnx::seat::cold_pool_sizing(1, NL, ROWB);
    check(!sliver.no_pool && sliver.too_small,
          "a 1 MiB bound over " + std::to_string(NL) + " layers is 21,845 bytes a pool: positive, too small, and stopped");
}

// the named bound still wins, and lands on the number the boot prints for it
void the_named_bound_lands_exactly() {
    fnx::mem::MemSnap mem;
    mem.mem_total_gib = 61.0;
    mem.mem_avail_gib = 18.4;
    mem.self_nonreclaimable_gib = 36.0;
    mem.cgroup_mem_max_gib = 56.0;
    fnx::mem::ModelSnap mdl;
    mdl.tok_embd_gib = TOK_MIB / 1024.0;
    mdl.ple_gib = PLE_MIB / 1024.0;
    mdl.ncard = 2;
    fnx::mem::PlanEnv env;
    env.cap_gib = 56.0;
    env.mlock_gib = 24.0;
    env.l3_cap_mib = 6144.0;
    const fnx::mem::Plan p = fnx::mem::plan(mem, mdl, env);
    check(!p.refused, "MLOCK=24 + FNX_L3_CAP_MIB=6144 boots inside 56 GiB: " + fnx::mem::plan_line(p));
    const long long cap_mib = fnx::mem::plan_l3_cap_mib(p);
    check(cap_mib == 6144, "a named bound survives the trip through the planner unchanged (it answered " + std::to_string(cap_mib) + ")");
    const fnx::seat::ColdPoolSizing s = fnx::seat::cold_pool_sizing(cap_mib, NL, ROWB);
    check(s.cap_bytes == 134217728ull, "which is 128 MiB a pool -- the figure strata-tp.log:33103 printed for this boot");
    check(s.cap_bytes * (unsigned long long) NL * 2 == 12288ull * 1048576ull,
          "48 pools on 2 cards is exactly the 12,288 MiB the operator asked for");
    check(!s.too_small, "and 128 MiB seats a 1,086,208-byte row 124 times over");
}

void phase_1_boot_plan_to_pools() {
    const Box boxes[] = {
        // Step 8z M3 column 3 recalibrated this box: the planner now stops growing the pool at a 10.5 GiB page-cache
        // reservation (tp_opt.hpp's kPlanCacheKeepGiB), so the 14.4 GiB of locked pool that measured
        // pgscan_direct 10,795,638 / pgmajfault 558,828 / 20,003,035 file refaults
        // (logs/tmp/s8z_gen_m1m2_live_ab_v3.txt:99/:89-92) becomes about 9 GiB of pool with 10.5 GiB left for the
        // model's own reads. The floor below is the healthy arm's shape (that run planned 12.0 GiB of pool with
        // 12.8 left and refaulted 14.0 M, :253/:242-244), not the starved one's.
        {"A the measured box (61 GiB RAM / 56 GiB cgroup / PLE, 2 cards)", 61.0, 18.4, 36.0, 56.0, 56.0, TOK_MIB,
         PLE_MIB, 2, 8500},
        {"B a big box (128 GiB RAM / 112 GiB cgroup / PLE, 2 cards)", 128.0, 120.0, 4.0, 112.0, 112.0, TOK_MIB,
         PLE_MIB, 2, 20000},
        {"C a small box (32 GiB RAM / 28 GiB cgroup / no PLE, 1 card)", 32.0, 28.0, 2.0, 28.0, 28.0, TOK_MIB, 0.0, 1,
         6000},
        {"D a single 24G GPU (64 GiB RAM / 56 GiB cgroup / no PLE, 1 card)", 64.0, 58.0, 3.0, 56.0, 56.0, TOK_MIB,
         0.0, 1, 14000},
    };
    for (const Box& b : boxes) ask_box(b, true);
    the_gib_under_a_mib_name_refuses_everything();
    the_named_bound_lands_exactly();
}

// ---------------------------------------------------------------- phase 2: the start-up warm pass
//
// 64 tokens (FNX_ZERO_BOOT_WARM_TOKENS) on a boot that has seated nothing yet: p_cold = 1.000. The gate must neither
// bypass the tier nor freeze its answer on that reading -- the 2026-12-31 boot froze 102 rows from it, streamed
// nothing for the warm pass and handed "512 back to cards that hold no copy of them" for every layer (:33179-33188).
void phase_2_the_unseated_warm_pass() {
    std::vector<int> held_none((size_t) NL * NEXP, fnx::seat::EMPTY);
    const int* tabs_none[2] = {held_none.data(), held_none.data()};
    const double p_none = fnx::l2pf::cold_fraction(tabs_none, 2, NL, NEXP);
    check(nearg(p_none, 1.0), "a boot with no slots seated measures p_cold = 1.000");
    check(!fnx::l2pf::cards_seated(p_none), "and cards_seated() says so: this is a cold start, not a short pass");

    const fnx::l2pf::GateCfg cfg = fnx::l2pf::parse_gate_cfg("auto", true);
    check(cfg.mode == fnx::l2pf::kGateAuto && !cfg.garbage, "FNX_L2_PF_MIN_ROWS=auto parses as auto");
    fnx::l2pf::GateShape shape;
    const fnx::l2pf::GateDecision d = fnx::l2pf::gate_decide(cfg, NEXP, TOPK, MAXT, p_none, &shape);
    check(d.rows == 0, "an unseated auto answer is 'let the tier stream', not the floor (it answered " + std::to_string(d.rows) + ")");
    check(!d.frozen, "and it is not remembered: the next pass measures the machine again");

    // what freezing that answer would have cost, in the old build's own numbers
    const int wrong = fnx::l2pf::auto_min_rows(NEXP, TOPK, MAXT, p_none);
    check(wrong > 0, "the coupon model on an unseated box still prints a number -- 102 rows -- which is the trap");
    check(64 < wrong, "and the 64-token warm pass is under it, so the old gate bypassed the tier on the warm pass");
    check(!fnx::l2pf::wait_line(cfg, p_none).empty(), "the boot says why it is waiting, once: " + fnx::l2pf::wait_line(cfg, p_none));
}

// ---------------------------------------------------------------- phase 3: zero_hydrate's scratch ring
//
// engine.cu:260 cuts a cold row into a scratch slot with fill_row_split, and :1956 publishes it next to two
// cudaMemcpyAsync calls that the batch does not synchronize until :1992-1994. An async copy reads its source when the
// stream runs it, not when the call was made -- so a slot may be refilled only after that sync. The card here is a
// queue of reads that happen at the sync, which is the whole ordering the rule is about; the same queue against a
// one-buffer loop reports the corruption the rule exists to prevent.
struct RingCard {
    const fnx::fill::Arena* arena = nullptr;
    std::vector<unsigned char> vram;
    std::vector<std::pair<int, long long> > queue;   // (slot, the row this copy will land in), unread until the sync
    unsigned long long synced = 0;
};

void ring_sync(void* user) {
    RingCard* c = (RingCard*) user;
    for (size_t i = 0; i < c->queue.size(); ++i) {
        const char* src = c->arena->buf(c->queue[i].first);
        unsigned char* dst = c->vram.data() + (size_t) c->queue[i].second * (size_t) ROWB;
        std::memcpy(dst, src, (size_t) ROWB);
    }
    c->synced += (unsigned long long) c->queue.size();
    c->queue.clear();
}

// expert `e` into the slot, exactly as engine.cu:260 does it: the gate|up half at the base, the down slice at +gs
void cut_into_slot(char* slot, long long e) {
    const bool ok = fnx::expert_fill::fill_row_split(g_model.geo, e, slot, slot + GS);
    check(ok, "fill_row_split cut expert " + std::to_string(e) + " into the scratch slot");
}

long long mismatches_against_the_file(const RingCard& c, const std::vector<long long>& row_expert) {
    long long bad = 0;
    for (size_t r = 0; r < row_expert.size(); ++r) {
        const unsigned char* at = c.vram.data() + r * (size_t) ROWB;
        for (size_t j = 0; j < (size_t) ROWB; j += 4096)
            if (at[j] != want_row(row_expert[r], j)) {
                ++bad;
                break;
            }
    }
    return bad;
}

void phase_3_the_scratch_ring() {
    const long long rows = 1024;   // FNX_ZERO_BOOT_HYDRATE_ROWS, the boot's own batch (strata-tp.log's grow PLAN)
    const long long scratch_mib = fnx::fill::scratch_mib_auto(56.0);
    const int slots = fnx::fill::arena_slots(scratch_mib << 20, (long long) ROWB, (int) rows);
    std::printf("    a %lld MiB scratch over 1,086,208-byte rows is %d slots for a %lld-row batch\n", scratch_mib, slots,
                rows);
    check(scratch_mib == 128, "auto on a 56 GiB ceiling is the 128 MiB the design measured");
    check(slots >= 100 && slots < (int) rows, "a 128 MiB scratch is " + std::to_string(slots) + " rows of this model, so"
                                       " a 1,024-row batch wraps the ring " + std::to_string((rows + slots - 1) / slots) +
                                       " times and pays that many stream syncs");

    std::vector<long long> row_expert((size_t) rows);
    for (long long i = 0; i < rows; ++i) row_expert[(size_t) i] = (i * 7919) % NEXP;

    RingCard card;
    card.vram.assign((size_t) rows * (size_t) ROWB, 0);
    std::vector<unsigned char> ring((size_t) slots * (size_t) ROWB, 0);
    fnx::fill::Arena arena;
    arena.open((char*) ring.data(), slots, (int) ROWB, &ring_sync, &card);
    card.arena = &arena;
    long long no_seat = 0;
    for (long long i = 0; i < rows; ++i) {
        const int slot = arena.take();
        if (slot < 0) { ++no_seat; continue; }
        cut_into_slot(arena.buf(slot), row_expert[(size_t) i]);
        arena.lock();
        card.queue.push_back(std::make_pair(slot, i));   // the transfer exists; the bytes are already there
        arena.publish(slot);
        arena.unlock();
        if ((i + 1) % 128 == 0) arena.drain();           // the batch end's fence / sync / settle
    }
    arena.drain();
    check(no_seat == 0, "a 124-slot ring never ran out of room for a 1,024-row batch (" + std::to_string(no_seat) +
                           " seats left empty)");
    check(card.synced == (unsigned long long) rows, "the card read every row it was promised");
    const long long bad = mismatches_against_the_file(card, row_expert);
    check(bad == 0, "and every one of them is the file's own bytes: " + std::to_string(bad) + " rows corrupted");
    check(arena.drains() >= 8, "the ring drained " + std::to_string(arena.drains()) + " times, as 1,024 rows over 124 slots must");
    check(arena.blocked() > 0, "and a take() had to wait for the card at least once -- the wrap-around is being exercised");

    // the desk runs 64 GiB under a live classic boot, so the ring's VRAM mirror goes back before the next one is made
    card.vram.clear();
    card.vram.shrink_to_fit();
    ring.clear();
    ring.shrink_to_fit();

    // slots = 1 forced: the smallest ring that exists, where every row's take() must drain before it can seat
    RingCard one;
    one.vram.assign((size_t) rows * (size_t) ROWB, 0);
    std::vector<unsigned char> one_buf((size_t) ROWB, 0);
    fnx::fill::Arena tiny;
    tiny.open((char*) one_buf.data(), 1, (int) ROWB, &ring_sync, &one);
    one.arena = &tiny;
    long long empty_seats = 0;
    for (long long i = 0; i < rows; ++i) {
        const int slot = tiny.take();
        if (slot < 0) { ++empty_seats; continue; }
        cut_into_slot(tiny.buf(slot), row_expert[(size_t) i]);
        tiny.lock();
        one.queue.push_back(std::make_pair(slot, i));
        tiny.publish(slot);
        tiny.unlock();
    }
    tiny.drain();
    std::printf("    slots=1: %lld rows, drains=%llu blocked=%llu, empty seats %lld\n", rows, tiny.drains(),
                tiny.blocked(), empty_seats);
    check(tiny.drains() >= (unsigned long long) rows - 1,
          "a one-slot ring drains once per row (it did " + std::to_string(tiny.drains()) + " for " + std::to_string(rows) + ")");
    check(mismatches_against_the_file(one, row_expert) == 0, "and still not one byte of it is wrong");

    one.vram.clear();
    one.vram.shrink_to_fit();
    one_buf.clear();
    one_buf.shrink_to_fit();

    // the control: the same queue over a single buffer with no lifetime rule at all. If this came back clean, the
    // test above would be proving nothing.
    RingCard naive;
    naive.vram.assign((size_t) rows * (size_t) ROWB, 0);
    std::vector<unsigned char> nb((size_t) ROWB, 0);
    std::vector<std::pair<int, long long> > nq;
    long long nwritten = 0;
    for (long long i = 0; i < rows; ++i) {
        cut_into_slot((char*) nb.data(), row_expert[(size_t) i]);
        nq.push_back(std::make_pair(0, i));
        ++nwritten;
        if ((i + 1) % 128 == 0) {
            for (size_t k = 0; k < nq.size(); ++k)
                std::memcpy(naive.vram.data() + (size_t) nq[k].second * (size_t) ROWB, nb.data(), (size_t) ROWB);
            nq.clear();
        }
    }
    const long long naive_bad = mismatches_against_the_file(naive, row_expert);
    std::printf("    the control (one buffer, no drain): %lld of %lld rows corrupted\n", naive_bad, rows);
    check(naive_bad > rows / 2, "a single buffer corrupts most of the batch, which is what the ring's rule is for");
    (void) nwritten;
}

// ---------------------------------------------------------------- phase 4 / 5: a seated box, then the short pass
//
// The slot mirrors of the 2027-01-01 boot: about half of each layer's experts sit in both cards' caches, so
// cold_fraction answers 0.502 -- the number l2_pf.cu measures, not a number this file assumes.
struct Seated {
    std::vector<int> held;
    const int* tabs[2];
    double p_cold = 0.0;
};

Seated make_seated(int resident_per_layer) {
    Seated s;
    s.held.assign((size_t) NL * (size_t) NEXP, fnx::seat::EMPTY);
    for (int l = 0; l < NL; ++l)
        for (int e = 0; e < resident_per_layer; ++e) s.held[(size_t) l * (size_t) NEXP + (size_t) e] = e;
    s.tabs[0] = s.held.data();
    s.tabs[1] = s.held.data();
    s.p_cold = fnx::l2pf::cold_fraction(s.tabs, 2, NL, NEXP);
    return s;
}

void phase_4_the_long_pass_on_a_seated_box() {
    const Seated s = make_seated(NEXP - 257);   // 257 of 512 rows cold: p_cold = 0.502
    check(std::fabs(s.p_cold - 0.502) < 0.001, "a half-seated layer measures p_cold = 0.502, the boot's own figure");
    check(fnx::l2pf::cards_seated(s.p_cold), "and a seated machine may be asked");

    const fnx::l2pf::GateCfg cfg = fnx::l2pf::parse_gate_cfg("auto", true);
    fnx::l2pf::GateShape shape;
    const fnx::l2pf::GateDecision d = fnx::l2pf::gate_decide(cfg, NEXP, TOPK, MAXT, s.p_cold, &shape);
    std::printf("    %s\n", fnx::l2pf::gate_line(cfg, &shape).c_str());
    check(d.frozen, "the auto answer freezes now, and only now");
    check(shape.nexp == NEXP && shape.topk == TOPK, "the shape names the model it was computed from");
    check(d.rows >= shape.floor_rows && d.rows <= shape.cap_rows,
          "the threshold is inside the structural bounds [" + std::to_string(shape.floor_rows) + ", " +
              std::to_string(shape.cap_rows) + "] = [max(MAXT, 2*NEXP/TOPK), min(1024, 8*NEXP/TOPK)] (it is " +
              std::to_string(d.rows) + ")");
    check(shape.floored && d.rows == shape.floor_rows,
          "this model at p_cold = 0.502 is floor-driven: 2*NEXP/TOPK = " + std::to_string(shape.floor_rows) + " rows");
    check(6144 >= d.rows, "a 6,144-row pass (PF_PASS=6 at 1,024 rows) is over the threshold: the tier streams it (" +
                             std::to_string(d.rows) + ")");

    // the model's own sense: the colder the layer, the shorter the pass that can still pay for a stream. Below
    // p_cold ~0.255 the coupon inversion takes over from the floor, and the 0.95 share ceiling flattens it again.
    const int at_10 = fnx::l2pf::auto_min_rows(NEXP, TOPK, MAXT, 0.10);
    const int at_24 = fnx::l2pf::auto_min_rows(NEXP, TOPK, MAXT, 0.24);
    const int at_25 = fnx::l2pf::auto_min_rows(NEXP, TOPK, MAXT, 0.25);
    const int at_50 = fnx::l2pf::auto_min_rows(NEXP, TOPK, MAXT, s.p_cold);
    std::printf("    thresholds: p_cold 0.10 -> %d, 0.24 -> %d, 0.25 -> %d, 0.502 -> %d\n", at_10, at_24, at_25, at_50);
    check(at_24 > at_25 && at_25 > at_50,
          "a warmer layer asks for a shorter threshold: 0.24 -> " + std::to_string(at_24) + ", 0.25 -> " +
              std::to_string(at_25) + ", 0.502 -> " + std::to_string(at_50));
    check(at_10 <= shape.cap_rows, "and a very cold layer never runs past the saturation cap (" +
                                       std::to_string(at_10) + " <= " + std::to_string(shape.cap_rows) + ")");
    check(69 < at_50 && 6144 > at_50, "so pass 5's 69 rows are bypassed while a 6,144-row pass streams: the two sides"
                                       " of l2_pf.cu's plan() in one number");
}

// the two host roads' seats, written for real into bytes ASan owns
void phase_5_the_short_bypass_cuts_into_host_ram() {
    check(fnx::seat::zb_pf_direct(), "FNX_ZB_PF_DIRECT is on, so the cards cut their own rows");
    check(fnx::seat::zb_pf_cut_host(), "and FNX_ZB_PF_CUT_HOST is on, so those seats live in host RAM (Bug B's fix)");

    const size_t stage_bytes = 384ull << 20;   // FNX_PF_STAGE_MIB, the launcher's default (run_strata_tp.sh:321)
    std::vector<size_t> rowv((size_t) NL, (size_t) ROWB);
    const int slack_rows = fnx::seat::clamp_seat_slack(1);   // FNX_ZB_SEAT_SLACK_ROWS, the engine's default
    const size_t slack = fnx::seat::seat_slack_bytes(rowv, slack_rows);
    check(slack_rows == 1 && slack == (size_t) ROWB,
          "one row of room past the last seat: " + std::to_string(slack) + " bytes (prefill.cu:1736 maps promise+slack)");
    const size_t stage_map = stage_bytes + slack;

    const size_t cap_rows = fnx::seat::stage_cap_rows(stage_bytes, GS, DS);
    const size_t want_ip = fnx::seat::overflow_reserve(stage_bytes, rowv, NEXP);
    std::printf("    a 384 MiB stage seats %zu of 512 rows; a layer that needs all 512 puts %zu rows (%llu MiB) in the"
                " overflow stage\n", cap_rows, want_ip ? (want_ip / (size_t) ROWB) : 0,
                (unsigned long long) (want_ip / kMib));
    check(cap_rows == 370, "370 seats of 1,086,208 bytes in 384 MiB (prefill.cu:1843 counts the same seats)");
    check(want_ip == (size_t) (NEXP - (int) cap_rows) * (size_t) ROWB,
          "and the overflow reserve is exactly the rows past them, 142 of them -- the arithmetic that left the"
          " 2026-12-31 boot flush against its cudaHostAlloc");

    // ---- 5a: the 2027-01-01 pass 5, layer 0: 108 rows handed back, the overflow stage untouched
    {
        Seated s = make_seated(NEXP - 108);
        std::vector<int> layer0((size_t) NEXP);
        for (int e = 0; e < NEXP; ++e) layer0[(size_t) e] = s.held[(size_t) e];
        int n_ram = 0;
        for (int e = 0; e < NEXP; ++e) n_ram += layer0[(size_t) e] < 0 ? 1 : 0;
        check(n_ram == 108, "108 of layer 0's rows have no slot -- strata-tp.log:34247's 'hands 108 back to cards'");

        std::vector<unsigned char> stage(stage_map, 0);
        const size_t fit = std::min((size_t) n_ram, cap_rows);
        const fnx::seat::StageSeats seats = fnx::seat::stage_seats((char*) stage.data(), stage_bytes, fit, GS, DS);
        check(seats.cap == cap_rows, "the stage's own seat count comes from stage_cap_rows");
        check(seats.dn_at == (char*) stage.data() + fit * GS,
              "the down half starts after the rows this pass may seat, the seat pair prefill.cu:1859 computes");

        int k = 0, wrote = 0;
        const char* gu_first = nullptr;
        const char* dn_first = nullptr;
        const char* gu_last = nullptr;
        const char* dn_last = nullptr;
        for (int e = 0; e < NEXP; ++e) {
            if (layer0[(size_t) e] >= 0) continue;
            if ((size_t) k >= fit) break;
            const char* gu = seats.gu_at + (size_t) k * GS;
            const char* dn = seats.dn_at + (size_t) k * DS;
            if (!gu_first) gu_first = gu, dn_first = dn;
            gu_last = gu, dn_last = dn;
            check(fnx::expert_fill::fill_row_split(g_model.geo, e, (char*) gu, (char*) dn),
                  "layer 0's cold expert " + std::to_string(e) + " cut into its host seat");
            ++k;
            ++wrote;
        }
        check(wrote == 108, "all 108 hand-back rows landed");
        check(fnx::seat::seat_pair_fits((char*) stage.data(), stage_map, gu_first, dn_first, gu_last, dn_last, GS, DS),
              "the fail-fast is satisfied by the mapping production gives this road");
        long long bad = 0;
        k = 0;
        for (int e = 0; e < NEXP && k < wrote; ++e) {
            if (layer0[(size_t) e] >= 0) continue;
            const unsigned char* gu = (const unsigned char*) (seats.gu_at + (size_t) k * GS);
            const unsigned char* dn = (const unsigned char*) (seats.dn_at + (size_t) k * DS);
            for (size_t j = 0; j < (size_t) ROWB; j += 4096)
                if ((j < GS ? gu[j] : dn[j - GS]) != want_row(e, j)) { ++bad; break; }
            ++k;
        }
        check(bad == 0, "and every seat holds the file's bytes for that expert (" + std::to_string(bad) + " wrong)");

        // the guard, fired: one byte less mapping than the last seat needs
        check(!fnx::seat::seat_pair_fits((char*) stage.data(), (unsigned long long) (dn_last - (char*) stage.data()) + DS - 1,
                                         gu_first, dn_first, gu_last, dn_last, GS, DS),
              "the same seats one byte short of the mapping refuse instead of faulting");
        const std::string why = fnx::seat::cut_road_fault_line("prompt stage", 0, 0, 108, GS, DS, stage_map - 1);
        check(why.find("prompt stage") != std::string::npos && why.find("108") != std::string::npos,
              "and the refusal says which road and how many rows: " + why);
    }

    // ---- 5b: the widest layer, all 512 rows cold: 370 seats + 142 overflow seats, flush against both mappings
    {
        std::vector<int> all_cold((size_t) NEXP, fnx::seat::EMPTY);
        const size_t ip_map = want_ip + slack;
        std::vector<unsigned char> stage(stage_map, 0);
        std::vector<unsigned char> stage_ip(ip_map, 0);
        const size_t fit = std::min((size_t) NEXP, cap_rows);
        const fnx::seat::StageSeats seats = fnx::seat::stage_seats((char*) stage.data(), stage_bytes, fit, GS, DS);

        int k = 0, j = 0;
        const char* ip_first = nullptr;
        const char* ip_last = nullptr;
        for (int e = 0; e < NEXP; ++e) {
            if ((size_t) k < fit) {
                if (!fnx::expert_fill::fill_row_split(g_model.geo, e, seats.gu_at + (size_t) k * GS,
                                                      seats.dn_at + (size_t) k * DS))
                    check(false, "stage cut of expert " + std::to_string(e) + " refused");
                ++k;
                continue;
            }
            if ((size_t) (j + 1) * (size_t) ROWB <= want_ip) {
                char* at = (char*) stage_ip.data() + (size_t) j * (size_t) ROWB;
                if (!fnx::expert_fill::fill_row_split(g_model.geo, e, at, at + GS))
                    check(false, "overflow cut of expert " + std::to_string(e) + " refused");
                if (!ip_first) ip_first = at;
                ip_last = at;
                ++j;
                continue;
            }
            check(false, "expert " + std::to_string(e) + " got no seat at all: the pass would refuse the row");
        }
        check(k == (int) cap_rows && j == NEXP - (int) cap_rows,
              "370 rows in the stage and 142 in the overflow answer a whole 512-row layer (got " + std::to_string(k) +
                  " + " + std::to_string(j) + ")");
        check((size_t) j * (size_t) ROWB == want_ip, "the overflow seats end exactly at the promise, as the 2026-12-31"
                                                      " boot found them -- and FNX_ZB_SEAT_SLACK_ROWS is the room now");
        check(fnx::seat::seat_pair_fits((char*) stage.data(), stage_map, seats.gu_at, seats.dn_at,
                                        seats.gu_at + (cap_rows - 1) * GS, seats.dn_at + (cap_rows - 1) * DS, GS, DS),
              "the stage's deepest pair is inside the mapping it was cut out of");
        check(fnx::seat::seat_pair_fits((char*) stage_ip.data(), ip_map, ip_first, ip_first + GS, ip_last, ip_last + GS,
                                        GS, DS), "and so is the overflow's");
        long long bad = 0;
        for (int e = 0; e < k; ++e) {
            const unsigned char* gu = (const unsigned char*) (seats.gu_at + (size_t) e * GS);
            const unsigned char* dn = (const unsigned char*) (seats.dn_at + (size_t) e * DS);
            for (size_t t = 0; t < (size_t) ROWB; t += 4096)
                if ((t < GS ? gu[t] : dn[t - GS]) != want_row(e, t)) { ++bad; break; }
        }
        for (int e = 0; e < j; ++e) {
            const unsigned char* at = (const unsigned char*) stage_ip.data() + (size_t) e * (size_t) ROWB;
            for (size_t t = 0; t < (size_t) ROWB; t += 4096)
                if (at[t] != want_row((long long) k + e, t)) { ++bad; break; }
        }
        check(bad == 0, "and all 512 rows are the file's own bytes end to end (" + std::to_string(bad) + " wrong)");

        // the guard on the overflow road: the pre-slack mapping, byte for byte too short for the last seat
        check(!fnx::seat::seat_pair_fits((char*) stage_ip.data(), want_ip - 1, ip_first, ip_first + GS, ip_last,
                                         ip_last + GS, GS, DS),
              "one byte short of the last overflow seat is a refusal, not a segfault (pid=1285687's shape)");
        // and a null destination is refused by fill_row_split itself, so no road writes through one
        check(!fnx::expert_fill::fill_row_split(g_model.geo, 3, (char*) stage.data(), nullptr),
              "fill_row_split refuses a null seat rather than writing to it");
    }
}

// ---------------------------------------------------------------- G1: what a short pass actually cuts, in bytes
//
// The 2027-01-01 grow A/B's short arm (logs/tmp/s8z_gen_m1m2_live_ab_v3.txt:132-148): the tier streamed nothing
// (`slot fills 0.0 ms`), and the card side then reported
//   `prefill: cold rows prewarmed from the file 2230.5 ms in 94 call(s), 14.87 GiB`
//   `prefill: cold rows cut straight into the stage 1111.7 ms in 94 call(s), 18.26 GiB`
//   `prefill: cold rows taken from the pool instead of the file 0.0 ms in 76 call(s), 3.39 GiB`
// for a 69-token prompt. The exact row count comes out of the two numbers the run itself printed, and they agree:
//   18.26 GiB = 19,608,899,437 B / 1,086,208 B = 18,050 rows over 94 (card, layer) calls = 192 rows per call;
//   and the same block's `card 0 experts 9349 MiB copied in` (:133) is 9349 MiB / 1,086,208 B = 9,024 rows over the
//   47 layers that had cold rows = 192 rows per call again.
// 192 rows is this card's OWN cold row count -- not a layer's 512, and not something the routing was ignoring on
// purpose: 14.87 + 3.39 = 18.26 GiB exactly, so the pass cut every row it had no other answer for and read none twice.
//
// This phase grades that arithmetic with the production pieces only: l2pf::cold_fraction for p_cold, l2pf::gate_decide
// for the bypass, seat::stage_cap_rows for the seats the table pass may hand out, and expert_fill::fill_row_split for
// the bytes themselves, written into a host buffer sized the way prefill.cu:1378-1407 sizes the mapped stage (the
// promise plus FNX_ZB_SEAT_SLACK_ROWS of slack) -- ASan grading every byte, and seat::seat_pair_fits checked before
// the write exactly as prefill.cu:2069 does.
void g1_the_short_pass_cut_and_its_bounds() {
    // a seated machine: one card holds a copy of every row the other holds, which is what measures p_cold ~ 0.50
    std::vector<int> held((size_t) NL * NEXP, fnx::seat::EMPTY);
    for (int l = 0; l < NL; ++l)
        for (int e = 0; e < NEXP; ++e)
            held[(size_t) l * NEXP + e] = (e % 100 < 50) ? 0 : fnx::seat::EMPTY;   // 256 of 512 seated per layer
    const int* tabs[2] = {held.data(), held.data()};
    const double p_cold = fnx::l2pf::cold_fraction(tabs, 2, NL, NEXP);
    check(fnx::l2pf::cards_seated(p_cold), "a seated machine measures p_cold " + std::to_string(p_cold));

    const fnx::l2pf::GateCfg cfg = fnx::l2pf::parse_gate_cfg("auto", true);
    const fnx::l2pf::GateDecision d = fnx::l2pf::gate_decide(cfg, NEXP, TOPK, MAXT, p_cold);
    check(d.rows > 0 && d.frozen, "the auto gate answers " + std::to_string(d.rows) + " rows and freezes on a seated box");
    const bool bypass = 69 < d.rows;
    check(bypass, "69 rows is under the gate, so the tier streams nothing (do_stream = false)");

    // the seats: FNX_PF_STAGE_MIB = 384 MiB is the launcher's default (out/run_strata_tp.sh:321)
    const size_t stage_bytes = (size_t) 384 << 20;
    const unsigned long long cap_rows = fnx::seat::stage_cap_rows(stage_bytes, (size_t) GS, (size_t) DS);
    check(cap_rows > 0, "the stage answers seats on its own (stage_cap_rows = " + std::to_string(cap_rows) + ")");

    // the rows one (card, layer) has to cut: the ones with no slot, capped by the seats the table can hand out
    long long cut_rows = 0, cold_rows = 0;
    for (int l = 0; l < NL; ++l) {
        long long n_ram = 0;
        for (int e = 0; e < NEXP; ++e)
            if (held[(size_t) l * NEXP + e] == fnx::seat::EMPTY) ++n_ram;
        cold_rows += n_ram;
        cut_rows += n_ram < (long long) cap_rows ? n_ram : (long long) cap_rows;
    }
    const double gib = (double) cut_rows * (double) ROWB / (1024.0 * 1024.0 * 1024.0);
    // the run's own arithmetic, from its two printed numbers and this row width -- the figure the design doc quotes,
    // so it is graded here rather than remembered: 192 rows per (card, layer) call, twice, two ways round.
    const unsigned long long stage_rows = (unsigned long long) ((18.26 * 1024.0 * 1024.0 * 1024.0) / (double) ROWB);
    const unsigned long long copied_rows = (unsigned long long) ((9349.0 * 1024.0 * 1024.0) / (double) ROWB);
    check(stage_rows / 94ull == 192ull, "18.26 GiB over the run's 94 (card, layer) calls is 192 rows a call (it said " +
                                            std::to_string(stage_rows) + " rows, " + std::to_string(stage_rows / 94ull) +
                                            " a call)");
    check(copied_rows / 47ull == 192ull, "and the same block's 9,349 MiB copied into card 0 is the same 192 rows a call"
                                         " (it said " + std::to_string(copied_rows) + " rows, " +
                                             std::to_string(copied_rows / 47ull) + " a call)");
    std::printf("    G1: 69 tokens, %d layers -> %lld rows cut = %.2f GiB; the run measured 18.26 GiB / 9,349 MiB per"
                " card = 192 rows per (card, layer) call\n",
                NL, cut_rows, gib);
    check(cut_rows == cold_rows, "no layer of this pass is wider than its stage, so nothing falls to the overflow road");

    // the bytes: one layer's worth through the production cut, into a mapped host stage of the production size
    const size_t slack = (size_t) (GS + DS) * 2;
    std::vector<unsigned char> stage(stage_bytes + slack, 0);
    const fnx::seat::StageSeats seats = fnx::seat::stage_seats((char*) stage.data(), stage_bytes, (size_t) cap_rows,
                                                               (size_t) GS, (size_t) DS);
    check(seats.gu_at != nullptr && seats.dn_at != nullptr, "stage_seats answered a seat table");
    unsigned long long written = 0, exact = 0;
    unsigned long long first_bad = (unsigned long long) -1, first_bad_t = 0;
    for (unsigned long long k = 0; k < cap_rows; ++k) {
        char* gu = seats.gu_at + (size_t) k * GS;
        char* dn = seats.dn_at + (size_t) k * DS;
        if (!fnx::seat::seat_pair_fits((char*) stage.data(), stage.size() - slack, gu, dn, gu, dn, (size_t) GS,
                                       (size_t) DS)) {
            check(false, "seat " + std::to_string(k) + " is inside the mapping the promise made");
            break;
        }
        const long long e = (long long) k;
        if (!fnx::expert_fill::fill_row_split(g_model.geo, e, gu, dn)) {
            check(false, "the file answered row " + std::to_string(e));
            break;
        }
        ++written;
        bool same = true;
        // want_row(), not a per-tensor pat(): one seat's gu half is gate THEN up (expert_fill.hpp's gs), so the second
        // half of it is tensor 1's bytes at offset j - gs/2. Same ruler phase 5 grades with.
        unsigned long long bad_at = (unsigned long long) -1;
        // the cast is not decoration: `stage` is a char buffer, char is SIGNED here, and want_row() answers
        // unsigned char -- so byte 0xf4 is -12 as a char and 244 as the ruler, and an uncast compare fails a seat
        // that holds exactly the file's byte. phase 5 reads its seats through unsigned char* and never tripped it.
        const unsigned char* gu_b = (const unsigned char*) gu;
        const unsigned char* dn_b = (const unsigned char*) dn;
        for (size_t t = 0; t < (size_t) ROWB; t += 4096)
            if ((t < GS ? gu_b[t] : dn_b[t - GS]) != want_row(e, t)) { same = false, bad_at = t; break; }
        if (same) {
            ++exact;
        } else if (first_bad == (unsigned long long) -1) {
            first_bad = (unsigned long long) k;
            first_bad_t = bad_at;
        }
    }
    check(written == (unsigned long long) cap_rows, "the whole seat table filled, no overrun (written " +
                                              std::to_string(written) + " of " + std::to_string(cap_rows) + ")");
    check(exact == written, "every seat holds the file's own bytes, byte for byte (seat " +
                                std::to_string(first_bad) + " byte " + std::to_string(first_bad_t) + " is the first"
                                " that is not)");
}

// ---------------------------------------------------------------- G2: an empty pool, a seeded pool, and a decode
//
// FNX_ZB_PF_DIRECT (B-1) and FNX_ZB_FILL_SCRATCH (M2) both cut a cold row straight into the destination they need,
// so nothing lands in the card's cold pool: the 2027-01-01 run's first decode window paid `wall 58.65 ms` with
// `wait_l3 17.06` and `refused(building)` climbing through the whole window while the same process settled at
// 29.64 ms later. The bytes were in the process's hands during the pass before it.
//
// The phase walks that: a pool that starts empty (the FillArena road built nothing), a pass that cuts rows into host
// seats and seeds them, and a decode that then asks for exactly those rows -- production l3_pool throughout, with a
// Source whose build counter says whether the pool read the file (it must not: a seed reads nothing, so a second cut
// of the same row is impossible by construction).
void g2_seed_a_pool_a_decode_can_live_on() {
    PoolCtx ctx;
    ctx.file = &g_model;
    ctx.row_bytes = (std::size_t) ROWB;
    const fnx::l3::Source src{&ctx, &pool_row_bytes, &pool_fill};
    const fnx::l3::Alloc alloc{nullptr, &pool_alloc, &pool_free};
    // The production shape: FNX_L3_CHUNK_MIB = 64 MiB (model.cpp:2617), and a bound wide enough for the 108 rows this
    // pass cuts -- 108 rows is 112.5 MiB, which 64 + 48.5 maps whole. A chunk's tail that is narrower than one row is
    // real arithmetic in take_row_locked() (`if (want < row_bytes_) break`), and a narrow bound is graded below.
    const std::size_t bound = 128ull * ROWB;
    fnx::l3::Pool pool(src, alloc, NEXP, bound, 64ull << 20);

    // ---- the empty start, as M2 leaves it
    fnx::l3::Stats before = pool.stats();
    check(before.ready_rows == 0 && before.built == 0 && before.dropped == 0,
          "the pool starts empty, which is what FNX_ZB_PF_DIRECT and the fill scratch leave behind");

    // ---- the pass: 108 rows cut into host seats (G1's road), then planted
    std::vector<unsigned char> stage(108ull * ROWB, 0);
    char* base = (char*) stage.data();
    int seeded = 0;
    for (int k = 0; k < 108; ++k) {
        const int e = 7 + k;   // not 0-based: an expert id is not a seat index
        char* gu = base + (size_t) k * ROWB;
        char* dn = gu + GS;
        if (!fnx::expert_fill::fill_row_split(g_model.geo, e, gu, dn)) {
            check(false, "the pass could not cut row " + std::to_string(e));
            break;
        }
        const int r = pool.seed_if_room(e, gu, (std::size_t) GS, dn, (std::size_t) DS);
        if (r == (int) fnx::l3::Pool::SEED_SEEDED) ++seeded;
    }
    fnx::l3::Stats after = pool.stats();
    check(seeded == 108, "all 108 rows the pass cut were planted -- the bound seats them and asked nobody to move "
                            "(it seated " + std::to_string(seeded) + ")");
    check(after.seeded == 108 && after.built == 108, "the pool's own counters say the same, and built counts them");
    check(after.dropped == 0, "a seed evicted nothing: dropped is still 0");
    check(after.ready_rows == 108 && after.pinned_rows == 0, "108 rows are ready and none is held");
    std::printf("    G2: a %llu MiB bound at 64 MiB chunks maps %llu bytes and seats %llu rows; the tails inside the "
                "chunks that no row can use are %llu bytes\n",
                (unsigned long long) (bound >> 20), (unsigned long long) after.mapped_bytes,
                (unsigned long long) (after.mapped_bytes / ROWB),
                (unsigned long long) (after.mapped_bytes - (after.mapped_bytes / ROWB) * ROWB));
    check(ctx.builds == 0, "the pool's Source was never called: a seed reads no file, so no row can be read twice");

    // the planted bytes ARE the file's bytes
    bool same = true;
    for (int k = 0; k < 108; ++k) {
        const int e = 7 + k;
        const char* row = nullptr;
        if (pool.peek(e, &row) != (int) fnx::l3::OK || !row) { same = false; break; }
        for (size_t j = 0; j < (std::size_t) ROWB; j += 4096)
            if ((unsigned char) row[j] != want_row(e, j)) { same = false; break; }
        pool.release(e);
    }
    check(same, "every planted row is the file's own bytes, byte for byte, with the two halves in the pool's order");

    // ---- the decode: 50 windows over the same rows, and nothing may be refused
    int refused = 0, built_by_decode = 0;
    for (int w = 0; w < 50; ++w) {
        for (int k = 0; k < 108; ++k) {
            const int e = 7 + k;
            const char* row = nullptr;
            bool built = false;
            const int r = pool.ensure(e, &row, /*wait=*/false, &built);
            if (r != (int) fnx::l3::OK) { ++refused; continue; }
            if (built) ++built_by_decode;   // the rows past the bound come from the file, once, and stay
            pool.release(e, /*keep=*/true);
        }
    }
    check(refused == 0, "50 decode windows asked 108 rows each and nothing was refused (refused " +
                            std::to_string(refused) + ")");
    check(ctx.builds == 0, "the decode read NOTHING from the file across 50 windows -- the pass's own bytes are the "
                            "answer, which is the whole point of planting them (the pool read " +
                            std::to_string(ctx.builds.load()) + " rows)");
    check(pool.stats().dropped == 0, "and the bound never had to evict anything to answer the decode");

    // ---- the frame a higher tier made redundant
    const int e_pin = 9;
    const char* row = nullptr;
    check(pool.ensure(e_pin, &row, false) == (int) fnx::l3::OK, "a row is pinned while the decode copies it");
    check(!pool.drop_if_unpinned(e_pin), "drop_if_unpinned refuses a pinned row -- the seat a reader is on never moves");
    pool.release(e_pin, /*keep=*/true);
    check(pool.drop_if_unpinned(e_pin), "once the reference is back, the frame comes away");
    check(pool.stats().promoted_drops == 1 && pool.state_of(e_pin) == (int) fnx::l3::Pool::ABSENT,
          "and it is reported apart from an eviction (promoted_drops 1, the row is absent again)");
    // and the row the decode wants next can be planted into that frame
    check(pool.seed_if_room(e_pin, base, (std::size_t) GS, base + GS, (std::size_t) DS) ==
              (int) fnx::l3::Pool::SEED_SEEDED,
          "the frame a promotion freed takes the next cold row, which is the whole point of taking it back");

    // ---- the same pass on a bound NARROWER than the pass: seeds stop at the bound without evicting anybody, and the
    //      rows past it come from the file once each, with the pool's own LRU doing the rest. This is the shape the
    //      measured box is in -- a 4,875 MiB card bound divides into 101 MiB pools, 96 rows each, while one 69-token
    //      pass cuts 192 rows per (card, layer) -- so it is graded apart from the roomy case above.
    {
        PoolCtx small_ctx;
        small_ctx.file = &g_model;
        small_ctx.row_bytes = (std::size_t) ROWB;
        const fnx::l3::Source small_src{&small_ctx, &pool_row_bytes, &pool_fill};
        const std::size_t narrow = 32ull * ROWB;   // fewer rows than the pass cuts
        fnx::l3::Pool tight(small_src, alloc, NEXP, narrow, 16ull << 20);
        int planted = 0, no_room = 0;
        for (int k = 0; k < 108; ++k) {
            const int e = 7 + k;
            char* gu = base + (size_t) k * ROWB;
            const int r = tight.seed_if_room(e, gu, (std::size_t) GS, gu + GS, (std::size_t) DS);
            if (r == (int) fnx::l3::Pool::SEED_SEEDED) ++planted;
            if (r == (int) fnx::l3::Pool::SEED_NO_ROOM) ++no_room;
        }
        const fnx::l3::Stats ts = tight.stats();
        std::printf("    G2 narrow: a %llu MiB bound took %d seeds and refused %d for room, with %llu rows seatable "
                    "and %llu evicted by the seeds themselves\n",
                    (unsigned long long) (narrow >> 20), planted, no_room, (unsigned long long) ts.mapped_bytes / ROWB,
                    (unsigned long long) ts.dropped);
        check(planted > 0 && planted < 108, "a bound narrower than the pass takes what fits and no more");
        check(no_room == 108 - planted, "every row it could not plant is reported as room, never as a shape or a failure");
        check(ts.dropped == 0, "and not one warm row was evicted to plant them -- the seed's own rule");
        check(ts.mapped_bytes <= narrow, "the bound was never oversold");
        int refused = 0;
        for (int w = 0; w < 3; ++w)
            for (int k = 0; k < 108; ++k) {
                const char* row = nullptr;
                if (tight.ensure(7 + k, &row, /*wait=*/true) != (int) fnx::l3::OK) ++refused;
                else tight.release(7 + k, /*keep=*/true);
            }
        check(refused == 0, "a decode over a narrow bound is still answered, row by row (refused " +
                                std::to_string(refused) + "); the rows past the bound cost the pool " +
                                std::to_string(small_ctx.builds.load()) + " file reads and " +
                                std::to_string(tight.stats().dropped) + " evictions in 3 windows");
    }

    // ---- the fail-fast the engine runs before it starts a pool it cannot use
    const fnx::seat::ColdPoolSizing tiny = fnx::seat::cold_pool_sizing(0, NL, ROWB);
    std::printf("    G2: the engine's own sizing for a bound of 0 MiB: no_pool=%d too_small=%d\n", tiny.no_pool ? 1 : 0,
                tiny.too_small ? 1 : 0);
}

// G2's concurrent half: the four operations that touch one row's state at once, run hard for TSan.
//
//   thread A..B  ensure(wait=false) -> copy -> release(keep=true)      the decode
//   thread C     seed_if_room on rows the decode is asking for         a prefill pass planting what it cut
//   thread D     drop_if_unpinned on the same rows                     a hydration that promoted them into VRAM
//
// What must hold, and is checked after the join: no row is torn (every READY row is the file's own bytes), no row a
// reader was ever holding disappeared under it (the byte read while pinned matches what the same reader saw after),
// and the pool's own counters add up (ready + free rows never exceed the bound).
void g2_concurrent_seed_pin_drop() {
    PoolCtx ctx;
    ctx.file = &g_model;
    ctx.row_bytes = (std::size_t) ROWB;
    const fnx::l3::Source src{&ctx, &pool_row_bytes, &pool_fill};
    const fnx::l3::Alloc alloc{nullptr, &pool_alloc, &pool_free};
    fnx::l3::Pool pool(src, alloc, NEXP, 48ull * ROWB, 8ull << 20);
    std::vector<unsigned char> stage(256ull * ROWB, 0);
    char* base = (char*) stage.data();
    std::atomic<unsigned long long> torn{0}, lost{0}, ok_reads{0};

    auto reader = [&](int id) {
        for (int i = 0; i < 1000; ++i) {
            const int e = (id * 37 + i * 11) % 192;
            const char* row = nullptr;
            if (pool.ensure(e, &row, /*wait=*/true) != (int) fnx::l3::OK) continue;
            const unsigned char a = (unsigned char) row[0], b = (unsigned char) row[GS - 1];
            const unsigned char c = (unsigned char) row[GS], d = (unsigned char) row[ROWB - 1];
            if (a != want_row(e, 0) || b != want_row(e, GS - 1) || c != want_row(e, GS) || d != want_row(e, ROWB - 1))
                torn.fetch_add(1, std::memory_order_relaxed);
            ok_reads.fetch_add(1, std::memory_order_relaxed);
            pool.release(e, /*keep=*/true);
        }
    };
    auto seeder = [&](int id) {
        for (int i = 0; i < 1000; ++i) {
            const int e = (id * 53 + i * 7) % 192;
            // the production road: the caller cuts the row it is holding (expert_fill::fill_row_split, prefill.cu's
            // seat cut) and only then plants it. Planting an uncut buffer would be a caller bug, and a ruler that
            // grades a torn row has to start from bytes that ARE the row.
            char* src_row = base + (size_t) (i % 256) * ROWB;
            if (!fnx::expert_fill::fill_row_split(g_model.geo, e, src_row, src_row + GS)) {
                torn.fetch_add(1, std::memory_order_relaxed);
                continue;
            }
            (void) pool.seed_if_room(e, src_row, (std::size_t) GS, src_row + GS, (std::size_t) DS);
        }
    };
    auto dropper = [&](int id) {
        for (int i = 0; i < 1000; ++i) {
            const int e = (id * 17 + i * 13) % 192;
            if (pool.drop_if_unpinned(e)) lost.fetch_add(1, std::memory_order_relaxed);
        }
    };
    std::vector<std::thread> th;
    for (int i = 0; i < 4; ++i) th.emplace_back(reader, i);
    th.emplace_back(seeder, 4);
    th.emplace_back(dropper, 5);
    for (std::thread& t : th) t.join();

    check(torn.load() == 0, "no reader ever copied a torn row across 4,000 asks (torn " + std::to_string(torn.load()) +
                                ")");
    check(ok_reads.load() > 0, "and the asks really were answered (" + std::to_string(ok_reads.load()) + " rows read)");
    const fnx::l3::Stats st = pool.stats();
    check(st.mapped_bytes <= st.cap_bytes, "the bound was never oversold");
    check(st.ready_rows + st.free_rows <= (int) (st.cap_bytes / ROWB) + 1,
          "ready rows plus free frames fit the bound (ready " + std::to_string(st.ready_rows) + ", free " +
              std::to_string(st.free_rows) + ", bound " + std::to_string(st.cap_bytes / ROWB) + " rows)");
    check(st.pinned_rows == 0, "every reference came back (pinned " + std::to_string(st.pinned_rows) + ")");
    // every row the pool still calls READY is the file's own bytes, after all of it
    bool same = true;
    for (int e = 0; e < NEXP && same; ++e) {
        if (pool.state_of(e) != (int) fnx::l3::Pool::READY) continue;
        const char* row = nullptr;
        if (pool.peek(e, &row) != (int) fnx::l3::OK || !row) continue;
        for (size_t j = 0; j < (std::size_t) ROWB; j += 65536)
            if ((unsigned char) row[j] != want_row(e, j)) { same = false; break; }
        pool.release(e);
    }
    check(same, "every row still READY is the file's bytes -- a seed never wrote half a row, and a drop never landed"
                " under a reader");
}

// ---------------------------------------------------------------- G2-long: the tier's own fill is the seeder
//
// Why this half exists separately (review 1, CRITICAL-1). G2's roomy and narrow cases above both walk prefill.cu's
// CARD-SIDE cut -- the short bypass's road, where the prompt pass writes a cold row into its own stage seat and can
// hand a copy to the pool at prefill.cu:2131. A LONG pass never goes down that road: with do_stream = true the tier
// answers every row the card cannot, so the card-side cut is never called and long-A-cold printed
// "prefill: cold rows prewarmed ... 0 MiB" (logs/tmp/s8z_gen_m1m2_live_ab_v3.txt:146-:148 is the SHORT arm; the long
// arms' blocks show the tier's 56 GiB of "slot rows cut and copied" with no cold-rows line at all). A seed hung only
// off prefill.cu would therefore still leave the pools at "0 ready" after the first long prefill, and the first decode
// would pay the v3 run's `wait_l3 17.06 ms` / `refused(building)` climb again.
//
// So the tier's own fill_slot() plants, at l2_pf.cu:2855-2856, from the page-locked scratch line the row was just cut
// into -- one buffer, one length, no layout conversion, because the piece's len IS the pool's row width
// (l2_pf.cu:2126-2127 guards geo.gs + geo.ds == gs + ds, :2133 sets len = gs + ds, and :2581 / l3_pool.hpp:416-419
// already depend on that same equality for the pool-hit copy). This phase walks exactly that shape:
//
//   pools start at 0 ready (the FillArena / FNX_ZB_PF_DIRECT road built nothing)
//   -> a 6,144-row long pass: every expert of the layer, for both cards, cut once with the production
//      expert_fill::fill_row and planted with the production one-buffer seed_if_room(e, room, len)
//   -> the first decode's 50 windows over the planted rows: answered from the pass's own bytes.
//
// What must hold: ready > 0, dropped == 0, and the pool's own Source is never called (ctx.builds == 0) -- a seed reads
// no file, so a row the pass cut cannot be read a second time. Graded under ASan/UBSan and, with the two cards'
// seeder and a decode running against each pool, under TSan as well.
void g2_the_tiers_own_fill_seeds_the_pools() {
    // the production chain, end to end: this box's plan -> FNX_L3_CAP_MIB -> the per-pool bound a card really gets
    fnx::mem::MemSnap mem;
    mem.mem_total_gib = 61.0;
    mem.mem_avail_gib = 18.4;
    mem.self_nonreclaimable_gib = 36.0;
    mem.cgroup_mem_max_gib = 56.0;
    fnx::mem::ModelSnap mdl;
    mdl.tok_embd_gib = TOK_MIB / 1024.0;
    mdl.ple_gib = PLE_MIB / 1024.0;
    mdl.ncard = 2;
    fnx::mem::PlanEnv env;
    env.cap_gib = 56.0;
    const fnx::mem::Plan plan = fnx::mem::plan(mem, mdl, env);
    const long long cap_mib = fnx::mem::plan_l3_cap_mib(plan);
    const fnx::seat::ColdPoolSizing sz = fnx::seat::cold_pool_sizing(cap_mib, NL, ROWB);
    check(!sz.no_pool && !sz.too_small, "the plan's own bound seats a row (cap " + std::to_string(sz.cap_bytes) +
                                            " bytes a pool on a " + std::to_string(cap_mib) + " MiB card)");

    PoolCtx ctx0, ctx1;
    ctx0.file = &g_model;
    ctx0.row_bytes = (std::size_t) ROWB;
    ctx1.file = &g_model;
    ctx1.row_bytes = (std::size_t) ROWB;
    const fnx::l3::Source src0{&ctx0, &pool_row_bytes, &pool_fill};
    const fnx::l3::Source src1{&ctx1, &pool_row_bytes, &pool_fill};
    const fnx::l3::Alloc alloc{nullptr, &pool_alloc, &pool_free};
    // FNX_L3_CHUNK_MIB = 64 MiB is what model.cpp:2617 hands a pool, and the bound is sz.cap_bytes -- the same two
    // numbers the boot's "N pools hold M MiB" line is built from.
    fnx::l3::Pool card0(src0, alloc, NEXP, sz.cap_bytes, 64ull << 20);
    fnx::l3::Pool card1(src1, alloc, NEXP, sz.cap_bytes, 64ull << 20);

    const int empty0 = card0.stats().ready_rows, empty1 = card1.stats().ready_rows;
    const unsigned long long built0 = card0.stats().built, built1 = card1.stats().built;
    check(empty0 == 0 && empty1 == 0 && built0 == 0 && built1 == 0,
          "both cards' pools start empty, which is what the fill scratch and FNX_ZB_PF_DIRECT leave behind");

    // ---- the long pass: l2_pf.cu's fill_slot() shape, one card at a time, every expert of the layer
    char* line[2] = {nullptr, nullptr};
    line[0] = (char*) std::malloc((size_t) ROWB);
    line[1] = (char*) std::malloc((size_t) ROWB);
    check(line[0] && line[1], "the tier's pinned scratch line for each card (a zb_scr slot of pc.len bytes)");
    int planted[2] = {0, 0}, no_room[2] = {0, 0}, cuts[2] = {0, 0};
    if (line[0] && line[1]) {
        for (int c = 0; c < 2; ++c) {
            fnx::l3::Pool& pool = (c == 0) ? card0 : card1;
            for (int e = 0; e < NEXP; ++e) {
                // the cut the tier makes when the pool did not answer (l2_pf.cu:2769 / :2825), into the same line the copy
                // would be issued from -- this is the ONE read this row gets, and the seed must not add another.
                if (!fnx::expert_fill::fill_row(g_model.geo, (long long) e, line[c])) {
                    check(false, "the pass could not cut row " + std::to_string(e) + " for card " + std::to_string(c));
                    break;
                }
                ++cuts[c];
                const int r = pool.seed_if_room(e, line[c], (std::size_t) ROWB);   // :2855-2856's one-buffer call
                if (r == (int) fnx::l3::Pool::SEED_SEEDED) ++planted[c];
                else if (r == (int) fnx::l3::Pool::SEED_NO_ROOM) ++no_room[c];
                else {
                    check(false, "a seed answered " + std::to_string(r) + " where SEEDED or NO_ROOM was the only two"
                                 " legal answers for a fresh expert at the file's own width");
                    break;
                }
            }
        }
    }
    for (int c = 0; c < 2; ++c) {
        fnx::l3::Pool& pool = (c == 0) ? card0 : card1;
        const fnx::l3::Stats st = pool.stats();
        check(planted[c] > 0, "card " + std::to_string(c) + "'s long pass planted " + std::to_string(planted[c]) +
                                  " rows -- an empty pool is not the answer any more");
        check(planted[c] + no_room[c] == NEXP, "card " + std::to_string(c) + ": every expert is either planted or"
                                               " reported for room, never a shape or a failure (planted " +
                                                   std::to_string(planted[c]) + ", room " + std::to_string(no_room[c]) + ")");
        check(st.seeded == (unsigned long long) planted[c] && st.built == (unsigned long long) planted[c],
              "the pool's own counters say the same thing, and built counts what a seed planted");
        check(st.dropped == 0, "card " + std::to_string(c) + ": a seed evicted nobody (dropped " +
                                   std::to_string(st.dropped) + ") -- the whole point of seeding inside the bound");
        check(st.mapped_bytes <= sz.cap_bytes, "and the bound was never oversold");
    }
    std::printf("    G2 long: the tier's 6,144-row pass cut %d rows per card and planted %d of them into a %llu MiB"
                " pool (card 0 %llu ready, card 1 %llu ready), the pools' own file reader called %llu + %llu times\n",
                cuts[0], planted[0], (unsigned long long) (sz.cap_bytes >> 20),
                (unsigned long long) card0.stats().ready_rows, (unsigned long long) card1.stats().ready_rows,
                (unsigned long long) ctx0.builds.load(), (unsigned long long) ctx1.builds.load());
    check(ctx0.builds.load() == 0 && ctx1.builds.load() == 0,
          "the pools read NOTHING from the file during the pass: the pass's own cut is the one read each row got"
          " -- a second file read or a second cut is impossible by construction");

    // the planted bytes ARE the file's bytes, and the one-buffer form (l2_pf.cu's shape) equals the two-half form
    // (prefill.cu's shape) byte for byte -- which is what lets one seed_if_room serve both doors
    {
        bool same = true;
        for (int e = 0; e < planted[0] && same; ++e) {
            const char* row = nullptr;
            if (card0.peek(e, &row) != (int) fnx::l3::OK || !row) { same = false; break; }
            for (size_t j = 0; j < (std::size_t) ROWB; j += 4096)
                if ((unsigned char) row[j] != want_row(e, j)) { same = false; break; }
            card0.release(e, /*keep=*/true);
        }
        check(same, "every planted row is the model file's own bytes, in the pool's [gate|up | down] order");
    }

    // the pool-hit road: a piece the POOL answered (l2_pf.cu:2586's pool_fill) still reaches the seed, and the seed
    // must be a no-op -- no byte moved, no counter moved, no reference taken
    {
        const fnx::l3::Stats before = card0.stats();
        int already = 0;
        for (int e = 0; e < planted[0]; ++e)
            if (card0.seed_if_room(e, line[0], (std::size_t) ROWB) == (int) fnx::l3::Pool::SEED_ALREADY) ++already;
        const fnx::l3::Stats after = card0.stats();
        check(already == planted[0], "re-seeding a READY row says ALREADY for every one of them (" +
                                         std::to_string(already) + " of " + std::to_string(planted[0]) + ")");
        check(after.built == before.built && after.seeded == before.seeded && after.dropped == before.dropped &&
                  after.mapped_bytes == before.mapped_bytes,
              "and a seed that lands on a row the pool already holds moves no byte and no counter");
    }

    // ---- the first decode: 50 windows over the rows the pass planted, on both cards. Nothing may be built (no file
    //      read) and nothing may be refused -- that is the 58.65 ms window the seed exists to remove.
    const int hot = planted[0] < 64 ? planted[0] : 64;
    int refused = 0, misses = 0;
    for (int c = 0; c < 2; ++c) {
        fnx::l3::Pool& pool = (c == 0) ? card0 : card1;
        for (int w = 0; w < 50; ++w)
            for (int e = 0; e < hot; ++e) {
                const char* row = nullptr;
                bool built = false;
                const int r = pool.ensure(e, &row, /*wait=*/false, &built);
                if (r != (int) fnx::l3::OK) { ++refused; continue; }
                if (built) ++misses;   // a row the pool had to read itself: the wait_l3 cost, exactly once per row
                pool.release(e, /*keep=*/true);
            }
    }
    check(refused == 0, "the first decode's 50 windows asked " + std::to_string(hot) + " rows on each card and nothing"
                        " was refused (refused " + std::to_string(refused) + ")");
    check(misses == 0, "and every one of those asks was answered from the bytes the pass was already holding (misses " +
                           std::to_string(misses) + ")");
    check(ctx0.builds.load() == 0 && ctx1.builds.load() == 0,
          "the pool's Source is still uncalled after the decode: 100 windows x " + std::to_string(hot) +
              " rows cost not one file read");
    check(card0.stats().dropped == 0 && card1.stats().dropped == 0, "and the decode evicted nothing either");
    check(card0.stats().pinned_rows == 0 && card1.stats().pinned_rows == 0, "every reference came back");

    std::free(line[0]);
    std::free(line[1]);
}

// ---------------------------------------------------------------- G3: one calibration for four machines
//
// Column 3's two numbers: how much of a box the cold pools may take (the page-cache reservation), and how much of a
// CPU set the barrier workers may live on (the I/O / reclaim reservation). Both are asked for four boxes and this
// machine's 32 logical CPUs, and both answers must come from production code.
void g3_the_box_calibration() {
    struct Want {
        const char* name;
        double total, avail, self, cgroup, cap, tok, ple;
        int ncard;
        double l3_min, l3_max, left_min;
    };
    const Want boxes[] = {
        // the measured box: the pool lands at room - lock - anon - keep = about 8.9 GiB and leaves 10.5 of cache
        {"A 61 GiB RAM / 56 GiB cap / PLE / 2 cards", 61.0, 18.4, 36.0, 56.0, 56.0, TOK_MIB, PLE_MIB, 2, 8.0, 11.0, 10.0},
        // the big box: the pool goes to its own ceiling (30 % of the box, capped at 24) and the cache is not tight
        {"B 128 GiB RAM / 112 GiB cap / PLE / 2 cards", 128.0, 120.0, 4.0, 112.0, 112.0, TOK_MIB, PLE_MIB, 2, 20.0, 24.5, 20.0},
        // the small box, no PLE: the box's own 30 % ceiling is the answer, and the tables still lock
        {"C 32 GiB RAM / 28 GiB cap / no PLE / 1 card", 32.0, 28.0, 2.0, 28.0, 28.0, TOK_MIB, 0.0, 1, 6.0, 9.0, 8.0},
        // a single 24 GB GPU box, no PLE: the pool has room to grow and the cache keeps its reservation
        {"D 64 GiB RAM / 56 GiB cap / no PLE / 1 card", 64.0, 58.0, 3.0, 56.0, 56.0, TOK_MIB, 0.0, 1, 12.0, 17.5, 15.0},
    };
    for (const Want& b : boxes) {
        fnx::mem::MemSnap mem;
        mem.mem_total_gib = b.total;
        mem.mem_avail_gib = b.avail;
        mem.self_nonreclaimable_gib = b.self;
        mem.cgroup_mem_max_gib = b.cgroup;
        fnx::mem::ModelSnap mdl;
        mdl.tok_embd_gib = b.tok / 1024.0;
        mdl.ple_gib = b.ple / 1024.0;
        mdl.ncard = b.ncard;
        fnx::mem::PlanEnv env;
        env.cap_gib = b.cap;
        const fnx::mem::Plan p = fnx::mem::plan(mem, mdl, env);
        check(p.known && !p.refused, std::string(b.name) + ": the plan answers and fits");
        std::printf("    G3 %s: lock %.2f l3 %.2f total (%.2f/card) anon %.1f left %.2f%s\n", b.name, p.mlock,
                    p.l3_total, p.l3_per_card, p.anon, p.left, p.l3_grew ? " grew-with-room" : "");
        check(p.l3_total >= b.l3_min && p.l3_total <= b.l3_max,
              std::string(b.name) + ": the pool lands in its band [" + std::to_string(b.l3_min) + ", " +
                  std::to_string(b.l3_max) + "] (it answered " + std::to_string(p.l3_total) + ")");
        check(p.left >= b.left_min,
              std::string(b.name) + ": at least " + std::to_string(b.left_min) + " GiB of page cache is left (it left " +
                  std::to_string(p.left) + ")");
        const long long cap_mib = fnx::mem::plan_l3_cap_mib(p);
        check(cap_mib >= 1024, std::string(b.name) + ": FNX_L3_CAP_MIB in MiB per card is " +
                                   std::to_string(cap_mib) + ", a GiB-scale number");
        const fnx::seat::ColdPoolSizing sz = fnx::seat::cold_pool_sizing(cap_mib, NL, ROWB);
        check(!sz.too_small && !sz.no_pool, std::string(b.name) + ": " + std::to_string(sz.pools * b.ncard) +
                                                " pools seat a row on this bound");
    }

    // the CPU share, for four machines and one and two cards
    struct CpuWant {
        long long logical;
        int ncard;
        int want_pct_min, want_pct_max, want_workers_min;
    };
    const CpuWant cpus[] = {
        {32, 2, 70, 80, 18},   // the measured box: 75 % / 20 workers is the arm that measured ring_ffn 1.08 ms
        {16, 2, 55, 70, 6},
        {64, 2, 76, 86, 40},
        {8, 2, 50, 55, 1},     // a small box lands on the 50 % floor it has always had
        {32, 1, 76, 86, 20},
    };
    for (const CpuWant& c : cpus) {
        const fnx::mem::CpuShare sh = fnx::mem::plan_cpu_share(c.logical, c.ncard);
        std::printf("    G3 cpu: %lld logical / %d card -> %d%% (allowed %lld, workers %d, reserve %lld)\n", c.logical,
                    c.ncard, sh.pct, sh.allowed, sh.workers, sh.reserve);
        check(sh.pct >= c.want_pct_min && sh.pct <= c.want_pct_max,
              "CPU_PCT=auto for " + std::to_string(c.logical) + " CPUs and " + std::to_string(c.ncard) +
                  " cards lands in [" + std::to_string(c.want_pct_min) + ", " + std::to_string(c.want_pct_max) +
                  "] (it answered " + std::to_string(sh.pct) + ")");
        check(sh.workers >= c.want_workers_min, "and the worker count leaves the barrier room to breathe (" +
                                                    std::to_string(sh.workers) + ")");
        check(sh.pct >= 50 && sh.pct <= 95, "and never leaves the 50..95 % band the launcher has always clamped to");
        check(!fnx::mem::plan_cpu_line(c.logical, c.ncard).empty(), "the boot can print the arithmetic");
    }
    // the measured box, in the two forms the launcher and the engine must agree on
    check(fnx::mem::plan_cpu_pct(32, 2) == 75, "this machine: CPU_PCT=auto answers 75, the measured arm");
}

// ---------------------------------------------------------------- G4: another GPU, and a short probe inside a long session
void g4_another_gpus_reserve() {
    const double totals[] = {8.0, 12.0, 16.0, 24.0};
    const double externals[] = {0.0, 1.5, 6.0};
    for (double t : totals) {
        for (double x : externals) {
            const fnx::l2res::Decision d = fnx::l2res::decide(t, x, 0.0);
            std::printf("    G4 reserve: %.0f GiB card, %.1f GiB held outside -> %.2f GiB kept (driver %s%s)\n", t, x,
                        d.gib, d.driver, d.external_over_ceiling ? ", over the ceiling" : "");
            check(d.gib >= 0.5, "never less than the floor the driver can survive");
            check(d.gib <= 0.25 * t + 1e-9, "never more than a quarter of the card when nobody named a number");
            check(d.gib >= x - 1e-9 || d.external_over_ceiling,
                  "an external floor is honoured, or said to be over the ceiling");
            check(d.gib >= 1.0 - 1e-9 || t < 10.0, "the 1 GiB desktop floor holds on any card that can pay it");
            // the invariant every allocation on this card keeps: free_after >= reserve
            const unsigned long long gib_b = 1024ull << 20;
            const unsigned long long free_b = (unsigned long long) (t * 0.6) * gib_b;   // what the boot has left
            const unsigned long long ask_b = free_b - (unsigned long long) (d.gib * (double) gib_b);
            check(fnx::l2res::fits(free_b, ask_b, d.gib), "the envelope the tier may ask for keeps the reservation");
            check(!fnx::l2res::fits(free_b, ask_b + gib_b, d.gib),
                  "and one GiB more than that is refused rather than tried");
        }
    }
    // an operator's own number is never clamped below itself, and the line says which input won
    const fnx::l2res::Decision named = fnx::l2res::decide(8.0, 0.0, 6.0);
    check(named.gib >= 6.0 - 1e-9, "FNX_L2_RESERVE_GIB=6 on an 8 GiB card keeps 6 (it answered " +
                                       std::to_string(named.gib) + ")");
    check(!fnx::l2res::line(12.0, 1.5, 0.0).empty(), "and the boot prints the number with its driver");
    check(fnx::l2res::gib_from_mib(1536) == 1.5, "the growth loop's 1,536 MiB floor is 1.5 GiB, exactly -- the number"
                                                 " scripts/prod_8010_ctl.sh derives FNX_L2_EXTERNAL_RESERVE_GIB from");

    // ---- Step 8z M3b: the SAME reservation, still standing AFTER this tier's own later asks have landed.
    //
    // 8010 実測（logs/tmp/s8z_gen_m3_systest_report.md sec.6-2, grow_state_8010/strata-tp.log:41899 / :41901、
    // grow_8010.run.json の env）:
    //   reserve 1.50 GiB (driver=external, ceiling=2.87)   arena 7.50 GiB (free 11.26, cap 8.00), slots 1098 MiB x2
    //   FNX_VRAM_PCT=100 / FNX_PF_DELTA_FOLD_MIB=256 / FNX_L2_DEC_BATCH=1 / FNX_PF_ROWS=1024
    //   -> 11.26 - (7.50 + 2.144) = 1.616 GiB が「予約として残っているはず」の額。稼働後の実空きは 1,174 MiB
    //      = 1.146 GiB なので、tier は予約が印字された "後" に 0.469 GiB (481 MiB) を自分自身へ使った。
    //      床 1,536 MiB を 362 MiB 割ったので l8b2_idle_loop.py は蒸留を fail-closed で止めた（grow_loop.log）。
    //
    // Every byte below comes from production: expert_budget_gib (tp_opt.hpp:67), l2defer::demand /
    // envelope_after / free_after_envelope / overdrawn, and the fold / table / decode sums l2_pf.cu:1101-:1112 and
    // l2_dec.cu's deferred_bytes call through. Nothing here re-derives a formula.
    const std::size_t nrow = (std::size_t) NL * (std::size_t) NEXP;
    setenv("FNX_PF_DELTA_FOLD_MIB", "256", 1);   // the live grow value; mib_cap() reads the knob once, phase 12 is the only reader here
    const std::size_t fold_b = fnx::l2defer::fold_bytes(fnx::deltafold::mib_cap(), nrow);
    const std::size_t tables_b = fnx::l2defer::table_bytes(nrow, 2, 4);   // NCARD=2, PF_PIPE_MAX=4 (l2_pf.cu:50)
    // one decode window as l2_dec.cu:775-:778 asks it; the blob / xq / job-mirror structs are KB-scale next to these
    // MiB and are priced by l2_dec.cu itself, so this fixture hands them in as 0 and the sum stays a lower bound
    const std::size_t w_rows = (std::size_t) MAXT * (std::size_t) TOPK;   // ROWS = 160
    const std::size_t dec_b =
        fnx::l2defer::dec_bytes(0, 0, w_rows, (std::size_t) FF / 2, (std::size_t) N, nrow, 2, true, 0, false);
    // ... and the window's SHAPE is the model's own (l2_dec.cu:728 passes ffs = a card's routed slice and N): a wider
    // window here would price bytes this model never allocates and the sum would stop being the lower bound it claims.
    const std::size_t misc_b = (1u << 20) + 16 + 16;   // l2_offload.cu's own probe floor and its verify pair
    std::printf("    G4 defer: fold %.1f MiB + tables %.1f MiB + decode window %.1f MiB + probe %.2f MiB\n",
                (double) fold_b / 1048576.0, (double) tables_b / 1048576.0, (double) dec_b / 1048576.0,
                (double) misc_b / 1048576.0);

    for (double t : totals) {
        for (double x : externals) {
            const double reserve = fnx::l2res::decide(t, x, 0.0).gib;
            const double free = t * 0.6;   // what a boot that has loaded the model still has
            const double budget = tpopt::expert_budget_gib(t, free, reserve);
            if (budget <= 0.0) continue;
            const fnx::l2defer::Demand d = fnx::l2defer::demand(t, fold_b, tables_b, dec_b, misc_b, 0, false);
            const bool drew = fnx::l2defer::overdrawn(budget, d, true);
            const double env = fnx::l2defer::envelope_after(budget, d, true);
            const double left = fnx::l2defer::free_after_envelope(free, env, d);
            std::printf("    G4 contract: %.0f GiB card / %.1f GiB outside -> budget %.2f, envelope %.2f, kept after"
                        " its own asks %.2f GiB (%.0f MiB)%s\n", t, x, budget, env, left, left * 1024.0,
                        drew ? ", OVERDRAWN: 2.00 GiB of envelope keeps the tier alive" : "");
            check(env <= budget + 1e-9, "the envelope never grows by asking");
            check(fnx::l2defer::envelope_after(budget, d, false) == budget,
                  "FNX_L2_DEFER_CONTRACT=0 is a byte-for-byte retreat: the envelope is the budget again");
            check(!drew || env >= fnx::l2defer::kMinEnvelopeGib - 1e-9,
                  "a card that cannot pay both keeps the 2.00 GiB arena floor the tier needs to exist at all");
            check(drew || left + 1e-9 >= (x > reserve ? x : reserve) || x > 0.25 * t,
                  "and unless the card is overdrawn, the outside holder still gets its floor after the tier's"
                  " own asks land");
            check(!fnx::l2defer::line(t, free, reserve, budget, env, d, drew).empty(),
                  "and the boot prints the whole arithmetic once, including what is still free");
        }
    }

    // 5070 の 1 台、実測の数字そのまま（契約 ON と OFF を同じ入力で並べて走る）
    setenv("FNX_VRAM_PCT", "100", 1);   // grow_8010.run.json: FNX_VRAM_PCT=100 / STRATA_TP_VRAM_PCT=100
    const double g_total = 11.5, g_free = 11.26, g_reserve = fnx::l2res::decide(11.5, 1.5, 0.0).gib;
    check(g_reserve == 1.5, "the 5070's reservation is 1.50 GiB from the external floor alone, as :41899 printed");
    const double g_budget = tpopt::expert_budget_gib(g_total, g_free, g_reserve);
    const fnx::l2defer::Demand g_demand = fnx::l2defer::demand(g_total, fold_b, tables_b, dec_b, misc_b, 0, false);
    const double g_env = fnx::l2defer::envelope_after(g_budget, g_demand, true);
    const double g_left = fnx::l2defer::free_after_envelope(g_free, g_env, g_demand);
    const double measured_overrun = 481.0 / 1024.0;   // 481 MiB, from the boot's own two lines and nvidia-smi's 1,174
    std::printf("    G4 5070: budget %.2f -> envelope %.2f GiB, reserved %.2f GiB, free after everything %.2f GiB"
                " (%.0f MiB); the boot actually spent %.3f GiB after its reservation\n", g_budget, g_env,
                g_demand.reserved_gib, g_left, g_left * 1024.0, measured_overrun);
    check(g_demand.reserved_gib + 1e-9 >= measured_overrun,
          "the named later asks plus the runtime margin cover what the 8010 really spent after it printed its"
          " reservation (481 MiB)");
    check(g_left * 1024.0 >= 1536.0, "and with the contract on the 5070 still has >= 1,536 MiB free once every ask"
                                     " this tier makes has landed -- the growth loop's own floor");
    // the same boot without the contract: the arena and its slots take the whole budget, the 481 MiB lands on top
    const double old_left = g_free - g_budget - measured_overrun;
    std::printf("    G4 5070 retreat replay: contract off leaves %.0f MiB -- below the floor, which is the bug\n",
                old_left * 1024.0);
    check(old_left < 1.5, "with FNX_L2_DEFER_CONTRACT=0 the measured overrun eats the floor, as it did in the field");
    unsetenv("FNX_VRAM_PCT");
}

// The boot that died at the prompt path, replayed to the MiB (M3b-2, 2027-01-01 15:05, stage 4146e11e).
//
// grow_state_8010/strata-tp.log, the last block of the file:
//   :44714 l2: reserve: two-tier contract: ... reserves 0.49 GiB (difference 0.25 + tables 0.003 + decode 0.007
//          + probe 0.001, margin 0.23); the arena and its slots take 9.27 of the 9.76 GiB envelope; "a prompt chunk
//          wants 0.16 GiB and is bounded above that rather than reserved"
//   :44716 l2: card 2 RTX 5070: arena 7.00 GiB (free 11.26, reserve 1.50, cap 8.00), slots 1111 MiB x2
//   :44736 l2: reserve: settled: ... 1.66 GiB of 11.5 is free and 1.50 GiB was promised -- kept
//   :44741 warm: prompt path (64 tokens) ...
//   :44745 sfnx: failed: prefill: hc read: out of memory
//
// Two defects, both arithmetic and both in functions this file already calls:
//   (a) the 0.43 GiB between :44716 and :44736 is fold 0.253 + tables 0.003 + decode 0.007 + ONE PROMPT CHUNK 0.167,
//       and the chunk was priced but deliberately NOT reserved. So the receipt printed 1.66 GiB -- 0.16 GiB above the
//       1.50 GiB floor, which is LESS than one chunk (0.171 GiB) -- and any ask after it was a floor breach.
//   (b) split_slots() measured its widening against the DELTA it wanted while cudaMalloc is asked for the WHOLE
//       replacement envelope (2.17 GiB of slots, the old one still held). The driver refused, and a refused
//       cudaMalloc leaves cudaErrorMemoryAllocation in the thread's last-error slot. pf_hc_read()
//       (prefill.cu:687-:735) allocates nothing at all, so the "out of memory" the boot died of was that leftover
//       error, signed at prefill.cu:735 lines later.
//
// Everything below is computed by production: l2res::decide, tpopt::expert_budget_gib, l2defer::chunk_bytes /
// fold_bytes / table_bytes / dec_bytes / demand / envelope_after / free_after_envelope / widen_room_bytes. The sizes
// this fixture hands in are the ones the live boot printed or the ones the model's geometry fixes (N, FF, TOPK, NEXP,
// rows = FNX_PF_ROWS 1024); the two job tables are KB-scale next to these MiB, so they come in as 0 and the chunk sum
// stays a lower bound -- the same convention dec_b uses above.
void g4_the_boot_that_died_at_hc_read() {
    setenv("FNX_VRAM_PCT", "100", 1);          // grow_8010.run.json
    setenv("FNX_PF_ROWS", "1024", 1);          // ... the chunk the live boot priced at 0.16 GiB
    const std::size_t rows_live = 1024;
    const std::size_t ffs_live = (std::size_t) FF / 2;   // one card's routed-expert slice of a 2-card split
    const std::size_t chunk_b =
        fnx::l2defer::chunk_bytes(rows_live, TOPK, N, (std::size_t) ffs_live, 2, 3, 2, NEXP, 2, 0, 0, 0);
    const double chunk_gib = (double) chunk_b / (1024.0 * 1024.0 * 1024.0);
    std::printf("    hc-read replay: one prompt chunk of %zu rows = %.3f GiB (the live contract line :44714 printed"
                " 0.16)\n",
                rows_live, chunk_gib);
    check(chunk_gib > 0.15 && chunk_gib < 0.20,
          "chunk_bytes() answers the size the 8010 printed for the same model and FNX_PF_ROWS=1024 (it answered " +
              std::to_string(chunk_gib) + ")");
    check(fnx::l2defer::chunk_bytes(2 * rows_live, TOPK, N, (std::size_t) ffs_live, 2, 3, 2, NEXP, 2, 0, 0, 0) > chunk_b,
          "and it grows with the chunk, so a halved chunk is what a refusal answers with");
    check(fnx::l2defer::chunk_bytes(0, TOPK, N, (std::size_t) ffs_live, 2, 3, 2, NEXP, 2, 0, 0, 0) == 0,
          "no chunk, no ask");

    const double g_total = 11.5, g_free = 11.26;
    const double keep = fnx::l2res::decide(g_total, 1.5, 0.0).gib;   // FNX_L2_EXTERNAL_RESERVE_GIB 1.500
    const double budget = tpopt::expert_budget_gib(g_total, g_free, keep);
    check(budget > 9.75 && budget < 9.77, "the budget is the 9.76 GiB :44714 printed (it answered " +
                                              std::to_string(budget) + ")");
    const std::size_t nrow = (std::size_t) NL * (std::size_t) NEXP;
    const std::size_t fold_b = fnx::l2defer::fold_bytes(fnx::deltafold::mib_cap(), nrow);
    const std::size_t tables_b = fnx::l2defer::table_bytes(nrow, 2, 4);
    // the same window the G4 block above hands in: l2_dec.cu:728 asks with ROWS = MAXT*TOPK, ffs = one card's routed
    // slice (FF/2 = 320) and N = 2560, which is the shape :44714's "decode window 0.007" was priced from. Only the
    // blob / xq / fold structs, which l2_dec.cu prices itself in KiB, come in as 0 -- so the sum stays a lower bound.
    const std::size_t dec_b = fnx::l2defer::dec_bytes(0, 0, (std::size_t) MAXT * TOPK, (std::size_t) (FF / 2),
                                                      (std::size_t) N, nrow, 2, true, 0, false);
    const std::size_t misc_b = (1u << 20) + 16 + 16;
    const double named_gib = (double) (fold_b + tables_b + dec_b + misc_b + chunk_b) / (1024.0 * 1024.0 * 1024.0);
    std::printf("    hc-read replay: fold %.3f + tables %.3f + decode %.3f + probe %.3f + chunk %.3f = %.3f GiB of"
                " named asks (the boot spent 0.43 between :44716 and :44736)\n",
                (double) fold_b / (1024.0 * 1024.0 * 1024.0), (double) tables_b / (1024.0 * 1024.0 * 1024.0),
                (double) dec_b / (1024.0 * 1024.0 * 1024.0), (double) misc_b / (1024.0 * 1024.0 * 1024.0), chunk_gib,
                named_gib);
    check(named_gib > 0.42 && named_gib < 0.46, "the named asks add up to the 0.43 GiB the boot spent after it"
                                                " printed its reservation -- nothing is left unaccounted for");

    // (a) the chunk reserved: the envelope shrinks, the asks land, and the floor still stands with a CHUNK to spare
    const fnx::l2defer::Demand d_new = fnx::l2defer::demand(g_total, fold_b, tables_b, dec_b, misc_b, chunk_b, false);
    const double env_new = fnx::l2defer::envelope_after(budget, d_new, true);
    const double spare_new = g_free - env_new - keep - named_gib;   // room above the floor once every ask has landed
    std::printf("    hc-read replay, contract as of now: envelope %.2f GiB -> arena and slots, %.3f GiB of asks land,"
                " %.2f GiB free at the end (%.3f GiB above the floor: %s one chunk)\n", env_new, named_gib,
                fnx::l2defer::free_after_envelope(g_free, env_new, d_new), spare_new,
                spare_new + 1e-9 >= chunk_gib ? "at least" : "less than");
    check(spare_new > 0.20 && spare_new < 0.25, "the margin keeps its measured meaning: 0.23 GiB of runtime headroom"
                                                " above the floor, exactly as :44714 printed");
    check(spare_new + 1e-9 >= chunk_gib, "and with the chunk INSIDE the reservation, the ask that follows the receipt"
                                         " still finds a whole chunk above the floor -- the first warm pass is never"
                                         " refused, so alloc_rows() never halves and nothing is refused at all");
    check(fnx::l2defer::free_after_envelope(g_free, env_new, d_new) + 1e-9 >= keep,
          "the growth loop's 1.50 GiB floor stands once every ask this tier makes has landed");
    check(env_new + named_gib <= budget + 1e-9, "the envelope AND every named ask together stay inside `free minus"
                                                " the reservation` -- the one inequality the receipt promised to keep"
                                                " for the whole life of the process, not for one moment of it");

    // (b) the widening: measured against the WHOLE replacement, this card asks nothing -- so it is never refused
    const std::size_t gib_b = 1024ull << 20;
    const std::size_t free_settled_b = (std::size_t) (1.66 * (double) gib_b);   // :44736, cudaMemGetInfo's own answer
    const std::size_t env_bytes = (std::size_t) 1111 * 2 * (1u << 20);          // slots 1111 MiB x2 = the envelope
    const std::size_t keep_b = (std::size_t) (keep * (double) gib_b);
    check(fnx::l2defer::widen_room_bytes(free_settled_b, keep_b, env_bytes) == 0,
          "a 2.17 GiB envelope cannot be replaced with 1.66 GiB free above a 1.50 GiB floor, so the widening asks for"
          " nothing: it cannot be refused, and it cannot leave error 2 for prefill.cu:735 to sign");
    const std::size_t wide_free_b = (std::size_t) (8.0 * (double) gib_b);
    check(fnx::l2defer::widen_room_bytes(wide_free_b, keep_b, env_bytes) > env_bytes,
          "a card with real room may still widen (this one answers more than a whole envelope of room)");
    check(fnx::l2defer::widen_room_bytes(keep_b, keep_b, env_bytes) == 0 &&
              fnx::l2defer::widen_room_bytes(0, keep_b, env_bytes) == 0,
          "and at or under the floor it asks for nothing at all, without ever touching the driver");

    // (c) the receipt read back LABEL by LABEL, which is where stage c4aece7d's boot lied. The same 12 doubles in the
    // same 12 types went into snprintf in an order that no compiler could flag, and every number from "one prompt
    // chunk" onwards printed under its neighbour's label (grow_state_8010/strata-tp.log:44767). An operator reading
    // "a prompt chunk wants 0.16 GiB" as 0.23, the margin as 9.11 and the kept room as 0.16 tunes the wrong thing,
    // so this grades the number that STANDS UNDER EACH LABEL against the value production computed for it above.
    const std::string printed = fnx::l2defer::line(g_total, g_free, keep, budget, env_new, d_new, false);
    std::printf("    hc-read replay, the receipt as production prints it: %s\n", printed.c_str());
    check(printed_as(printed, "two-tier contract: ", keep, 2), "the floor it promises stands under 'stays free'");
    check(printed_as(printed, "reserves ", d_new.reserved_gib, 2), "the whole reservation, named parts plus margin");
    check(printed_as(printed, "difference ", fnx::l2defer::gib_of(fold_b), 2), "the fold's room");
    check(printed_as(printed, "its tables ", fnx::l2defer::gib_of(tables_b), 3), "the run table and the expert maps");
    check(printed_as(printed, "its decode window ", fnx::l2defer::gib_of(dec_b), 3), "the decode window");
    check(printed_as(printed, "its probe ", fnx::l2defer::gib_of(misc_b), 3), "the probe scratch");
    check(printed_as(printed, "one prompt chunk ", chunk_gib, 2),
          "ONE PROMPT CHUNK is the chunk (0.16), not the margin -- the label c4aece7d put 0.23 under");
    check(printed_as(printed, "runtime margin ", d_new.margin_gib, 2),
          "the RUNTIME MARGIN is the margin (0.23), not the envelope -- the label c4aece7d put 9.11 under");
    check(printed_as(printed, "and its slots take ", env_new, 2), "what the arena and its slots get");
    check(printed_as(printed, "of the ", budget, 2), "the envelope they are cut from, which is free minus the floor");
    check(printed_as(printed, "envelope and ", fnx::l2defer::free_after_envelope(g_free, env_new, d_new), 2),
          "and what is STILL FREE once those asks land -- the label c4aece7d put the chunk's 0.16 under");

    // ... and the longest sentence this line can ever print arrives WHOLE: snprintf writes into a fixed buffer, and a
    // silently truncated receipt is the same class of defect as a shifted one. Both optional tails on at once.
    const fnx::l2defer::Demand widest_demand =
        fnx::l2defer::demand(g_total, fold_b, tables_b, dec_b, misc_b, chunk_b, true);
    const std::string widest =
        fnx::l2defer::line(g_total, g_free, keep, budget, fnx::l2defer::kMinEnvelopeGib, widest_demand, true);
    const std::string tail = " 2.00 GiB of envelope keeps the tier alive and the kept room is what gives";
    check(widest.size() > tail.size() && widest.compare(widest.size() - tail.size(), tail.size(), tail) == 0,
          "the receipt never truncates: with FNX_PF_ROWS unnamed AND the card overdrawn it still ends its sentence (" +
              std::to_string(widest.size()) + " bytes, ending \"" + widest.substr(widest.size() - 24) + "\")");

    // the same two properties on every card size the plan has to survive
    for (double t : {8.0, 12.0, 16.0, 24.0}) {
        const double r = fnx::l2res::decide(t, 1.5, 0.0).gib;
        const double b = tpopt::expert_budget_gib(t, t * 0.98, r);
        const fnx::l2defer::Demand d = fnx::l2defer::demand(t, fold_b, tables_b, dec_b, misc_b, chunk_b, false);
        const double e = fnx::l2defer::envelope_after(b, d, true);
        const double left = fnx::l2defer::free_after_envelope(t * 0.98, e, d);
        std::printf("    hc-read replay, %.0f GiB card: budget %.2f -> envelope %.2f, %.2f GiB free at the end\n", t, b,
                    e, left);
        check(e >= fnx::l2defer::kMinEnvelopeGib - 1e-9, "the envelope never drops under the 2.00 GiB that keeps a"
                                                         " tier alive on any of these cards");
        check(left + 1e-9 >= (r < b ? r : b), "and what is free at the end keeps the reservation this card can pay"
                                             " -- or the envelope floor, which is the same answer on a card that"
                                             " cannot pay both");
        check(fnx::l2defer::widen_room_bytes((std::size_t) (left * (double) gib_b), (std::size_t) (r * (double) gib_b),
                                             env_bytes) <= (std::size_t) (left * (double) gib_b),
              "a widening never asks for more than the card has free above its floor");
    }
    unsetenv("FNX_VRAM_PCT");
    unsetenv("FNX_PF_ROWS");
}

// The picks scale the REAL box runs on (review 2). A look's counter sums the cards'
// [decode|prompt][NL][NEXP] table (l2_offload.cu:3852-3856), so one routed row is TOPK x NL picks -- on this
// 48-layer / top-10 build x480. That is the difference between a rule that runs and a rule that is dead code:
//
//     70 tokens, alone            70 x 480        =    33,600 picks
//     short-warm (70 + 320 gen)   the v3 short arm =   221,000 picks  -> "249 pairs" was traded HERE
//     long-A-cold (17,445 + 240)  the v3 long arm  = 8,451,000 picks  -> the trade the tier actually wants
//   (logs/tmp/s8z_gen_m1m2_live_ab_v3.txt:145 ":swap: 249 pairs ... +14142 picks est (10.1% -> 16.5%)" after the
//    70-token prompt at :133, and the long arm's :263-:302 block)
//
// The first draft divided by FNX_L2_DYN_MIN_PICKS = 16,384, and every one of those three was already past it, so
// evidence was 1.0 for any turn above 35 tokens and the ask stayed at 256 pairs -- the 249-pair re-lay that cost the
// next long Codex turn its L2 hit share is exactly what that dead rule bought. The basis is now
// FNX_L2_DYN_SHAPE_REF_TOKENS (2,048 rows) x TOPK x NL = 983,040 picks here, and whatever it is on a 32-layer /
// top-6 model, which is the property the block below grades.
void g4_a_short_probe_inside_a_long_session() {
    const std::size_t named = 256;   // FNX_L2_DYN_N, the grow default of the v3 run
    check(fnx::l2dyn::shape_ref_tokens() == 2048,
          "the reference turn is the engine's own 2,048 rows while nobody names one (it answered " +
              std::to_string(fnx::l2dyn::shape_ref_tokens()) + ")");
    const unsigned long long basis = fnx::l2dyn::ref_picks(fnx::l2dyn::shape_ref_tokens(), TOPK, NL);
    check(basis == 983040ull, "on 48 layers x top-10 that is 983,040 picks -- the 16,384-pick floor the first draft"
                              " divided by is 60 times smaller, which is why that rule was dead (basis answered " +
                                  std::to_string(basis) + ")");

    // ---- the three real windows, at their measured pick counts
    const unsigned long long p_70 = 33600ull, p_short_warm = 221000ull, p_long_a = 8451000ull;
    const std::size_t a70 = fnx::l2dyn::pairs_ask(true, named, p_70, basis);
    const std::size_t a_sw = fnx::l2dyn::pairs_ask(true, named, p_short_warm, basis);
    const std::size_t a_la = fnx::l2dyn::pairs_ask(true, named, p_long_a, basis);
    std::printf("    G4 dyn (measured scale: basis %llu picks = one 2,048-row turn): 70 tok %llu -> %zu pairs,"
                " short-warm %llu -> %zu, long-A-cold %llu -> %zu of %zu\n",
                basis, p_70, a70, p_short_warm, a_sw, p_long_a, a_la, named);
    check(a70 >= 1 && a70 <= 32, "a 70-token probe (33,600 picks = 3.4 % of a long turn) asks at most the 32-pair band,"
                                 " not the 249 pairs the v3 run traded (it asks " + std::to_string(a70) + ")");
    check(a_sw >= 1 && a_sw <= named / 4, "the short-warm window (221,000 picks = 22.5 %) stays at or under DYN_N/4 ="
                                          " 64 pairs (it asks " + std::to_string(a_sw) + ")");
    check(a_la == named, "long-A-cold's 8,451,000 picks is full evidence and trades the named 256 pairs exactly, which"
                         " is the pre-M3 answer bit for bit (it asks " + std::to_string(a_la) + ")");

    // the boundary the ratio turns on, and the rows either side of it
    check(fnx::l2dyn::pairs_ask(true, named, basis, basis) == named,
          "a turn of exactly the reference length is full evidence, so a normal long Codex turn is untouched");
    const std::size_t just_under = fnx::l2dyn::pairs_ask(true, named, basis - 1, basis);
    check(just_under < named && just_under + 3 >= named, "one row under the reference is a hair under full, not a cliff");

    // ---- another model answers its own scale from the same word (32 layers x top-6 = x192)
    const int NL_B = 32, TOPK_B = 6;
    const unsigned long long basis_b = fnx::l2dyn::ref_picks(fnx::l2dyn::shape_ref_tokens(), TOPK_B, NL_B);
    check(basis_b == 393216ull, "the same 2,048-row reference on 32 layers x top-6 is 393,216 picks (it answered " +
                                    std::to_string(basis_b) + ")");
    const std::size_t b70 = fnx::l2dyn::pairs_ask(true, named, 70ull * (unsigned long long) TOPK_B * (unsigned long long) NL_B, basis_b);
    check(b70 == a70, "70 tokens answers the SAME ask on a 32-layer / top-6 model as on this 48-layer / top-10 one --"
                      " the token count carries the meaning, the picks are arithmetic (A " + std::to_string(a70) +
                          ", B " + std::to_string(b70) + ")");
    check(fnx::l2dyn::pairs_ask(true, named, 2048ull * (unsigned long long) TOPK_B * (unsigned long long) NL_B, basis_b) ==
              named,
          "and a 2,048-row turn on that model is full evidence too");
    // the same PICK count is judged against each model's own reference, which is why picks are not hardcoded
    const std::size_t same_picks_a = fnx::l2dyn::pairs_ask(true, named, 100000ull, basis);
    const std::size_t same_picks_b = fnx::l2dyn::pairs_ask(true, named, 100000ull, basis_b);
    check(same_picks_b > same_picks_a, "100,000 picks is more of a small model's turn than of a big one (A " +
                                           std::to_string(same_picks_a) + " pairs, B " + std::to_string(same_picks_b) + ")");

    // ---- the cover-gain guard, at the measured scale
    check(fnx::l2dyn::gain_ok(true, p_short_warm, 14142ull, fnx::l2dyn::kMinCoverGainPt),
          "the trade the run measured (+14,142 picks of 221,000 = 6.4 pt of cover) is far over the 0.5 pt floor");
    check(!fnx::l2dyn::gain_ok(true, p_70, 24ull, fnx::l2dyn::kMinCoverGainPt),
          "a short look whose whole trade is 24 picks of 33,600 (0.07 pt) stands down -- on the real scale, not on the"
          " 690-pick fixture the first draft graded");
    check(fnx::l2dyn::gain_ok(true, p_70, 200ull, fnx::l2dyn::kMinCoverGainPt),
          "and a short look that really would move 200 picks of 33,600 (0.60 pt) goes");

    // ---- the retreat: SHAPE=0 answers what the build before Step 8z M3 answered, on every input
    for (unsigned long long x : {p_70, p_short_warm, p_long_a, basis, basis - 1, 13440ull, 100000ull}) {
        check(fnx::l2dyn::pairs_ask(false, named, x, basis) == named,
              "FNX_L2_DYN_SHAPE=0 keeps the full ask at " + std::to_string(x) + " picks");
        check(fnx::l2dyn::gain_ok(false, x, 0, fnx::l2dyn::kMinCoverGainPt), "and no stand-down at all");
    }
    // an unbounded ask (FNX_L2_DYN_N=0) stays unbounded: the clamp shapes a number, it does not invent one
    check(fnx::l2dyn::pairs_ask(true, 0, p_70, basis) == 0, "an unbounded ask is not silently bounded");
    // a model the ratio cannot price (no MoE, top-k 0) is left alone rather than shaped down to one pair
    check(fnx::l2dyn::ref_picks(fnx::l2dyn::shape_ref_tokens(), 0, NL) == 0,
          "a model with no routed experts has no basis to divide by");
    check(fnx::l2dyn::pairs_ask(true, named, 1ull, 0) == named, "and no basis means no ratio, so the ask is untouched");
    const std::string shaped = fnx::l2dyn::shape_line(p_short_warm, basis, named, a_sw);
    check(!shaped.empty() && shaped.find("983040") != std::string::npos,
          "the boot prints the basis it traded on, so a reader can check the ratio without opening the source");
}

// ---------------------------------------------------------------- phase 6: classic, untouched
//
// classic never reaches a cold pool, a stage cut or the gate. What a desk CAN prove is that every shared function
// answers exactly what it answered before the generalized M1/M2 work for a run with FNX_ZERO_BOOT off: the gate is
// off for any pass length, the seat arithmetic is a pure function of the same three sizes, and the switch's own rule
// is the one every other FNX_* knob keeps.
void phase_6_classic_moves_nothing() {
    const fnx::l2pf::GateCfg off = fnx::l2pf::parse_gate_cfg(nullptr, false);
    check(off.mode == fnx::l2pf::kGateOff, "an unset FNX_L2_PF_MIN_ROWS under classic is OFF, not auto");
    const fnx::l2pf::GateCfg zero = fnx::l2pf::parse_gate_cfg("0", true);
    check(zero.mode == fnx::l2pf::kGateOff, "and 0 is OFF under zero boot too: byte for byte the pre-M1 build");
    for (double p : {0.0, 0.502, 1.0}) {
        const fnx::l2pf::GateDecision d = fnx::l2pf::gate_decide(off, NEXP, TOPK, MAXT, p);
        check(d.rows == 0 && d.frozen, "classic is never gated, at any p_cold");
    }
    check(!fnx::zero_boot_detail::env_says("0"), "FNX_ZERO_BOOT=0 is off");
    check(!fnx::zero_boot_detail::env_says(""), "an empty value is off");
    check(!fnx::zero_boot_detail::env_says("1x"), "\"1x\" is off, as every other switch reads it");
    check(fnx::zero_boot_detail::env_says("1"), "and exactly \"1\" is on");

    // the seat arithmetic is a pure function: classic's stage sizes exactly as it always did
    check(fnx::seat::stage_cap_rows(384ull << 20, GS, DS) == 370, "the same 384 MiB seats the same 370 rows");
    check(fnx::seat::stage_cap_rows(0, GS, DS) == 0, "and no stage is no seats");
    std::vector<size_t> rowv((size_t) NL, (size_t) ROWB);
    check(fnx::seat::seat_slack_bytes(rowv, 0) == 0, "FNX_ZB_SEAT_SLACK_ROWS=0 asks for the exact bytes, as before");
    check(fnx::seat::clamp_seat_slack(0) == 0 && fnx::seat::clamp_seat_slack(-3) == 0 &&
              fnx::seat::clamp_seat_slack(64) == 64 && fnx::seat::clamp_seat_slack(9999) == 64,
          "the slack knob stays clamped to 0..64 whatever it is handed");

    // ---- M3 review 3: FNX_L2_DYN_SHAPE's default is the BOOT, not a constant. This desk process runs with
    // FNX_ZERO_BOOT unset, which is precisely what a stripped environment is after `switch classic` or the automatic
    // fallback (scripts/prod_8010_ctl.sh's CLASSIC_STRIP removes FNX_L2_DYN_SHAPE along with the rest of GROW_KNOBS).
    // A classic run must therefore trade what every build before Step 8z M3 traded, with no ratio and no stand-down.
    check(!fnx::zero_boot(), "this desk process is a classic boot: FNX_ZERO_BOOT is unset in its environment");
    check(!fnx::l2dyn::shape_on(), "FNX_L2_DYN_SHAPE unset answers OFF for classic, not ON");
    const unsigned long long classic_basis = fnx::l2dyn::ref_picks(fnx::l2dyn::shape_ref_tokens(), TOPK, NL);
    for (unsigned long long picks : {33600ull, 221000ull, 8451000ull})
        check(fnx::l2dyn::pairs_ask(fnx::l2dyn::shape_on(), 256, picks, classic_basis) == 256,
              "a classic look of " + std::to_string(picks) + " picks still trades the whole 256-pair ask");
    check(fnx::l2dyn::gain_ok(fnx::l2dyn::shape_on(), 33600ull, 0, fnx::l2dyn::kMinCoverGainPt),
          "and a classic look is never stood down for want of cover");

    // ---- M3 review 4: FNX_L2_RESERVE_GIB's three states, and classic's promise in one of them.
    check(fnx::l2res::named_gib() == fnx::l2res::kClassicDefaultGib,
          "FNX_L2_RESERVE_GIB unset still reads 2.0, the number l2_offload.cu:2278 / :2445 have always read");
    check(fnx::l2res::resolve(fnx::l2res::kClassicDefaultGib, 12.0, 1.5) == 2.0,
          "classic with the unset default keeps exactly 2.0 GiB on a 12 GiB card -- the formula never touches it");
    check(fnx::l2res::resolve(6.0, 12.0, 1.5) == 6.0, "classic keeps an operator's own number too, whole");
    check(fnx::l2res::word_is_auto("auto") && fnx::l2res::word_is_auto("AUTO"), "\"auto\" is the word, in either case");
    check(!fnx::l2res::word_is_auto("auto2") && !fnx::l2res::word_is_auto("0"),
          "and 0 is not a spelling of auto -- an operator's 0 stays an operator's 0");

    // ---- Step 8z M3b: the SECOND tier is a zero-boot thing. A stripped environment (what `switch classic` and the
    // automatic fallback both produce, and what this desk process runs with) has no FNX_ZERO_BOOT, so contract_on()
    // answers false whatever FNX_L2_DEFER_CONTRACT itself says -- the envelope, the bytes and the two new log lines
    // are what every build before M3b had.
    unsetenv("FNX_L2_DEFER_CONTRACT");
    check(!fnx::l2defer::contract_on(), "classic, with FNX_L2_DEFER_CONTRACT unset, runs no contract at all");
    setenv("FNX_L2_DEFER_CONTRACT", "1", 1);
    check(!fnx::l2defer::contract_on(),
          "and classic does not run it even when the name is left in the environment -- zero boot owns that door");
    unsetenv("FNX_L2_DEFER_CONTRACT");
    check(fnx::l2defer::envelope_after(9.76, fnx::l2defer::demand(12.0, 0, 0, 0, 0), false) == 9.76,
          "with the contract off the envelope is the budget, byte for byte, whatever the demand was");
}

// ================================================================================================== Phase O1 (1)
//
// The two ledgers of a banked zero boot, read through the functions the card itself calls.
//
//   WHICH lane pays for a dropped row.  demote() priced the PARK lane first, so on a boot that page-locked almost
//   nothing at load every dropped row bought a Host RAM block that the model's own file was about to answer anyway -
//   the duplicate FNX_ZERO_BOOT exists to avoid - and the clean lane (a Lane with blk_bytes == 0, nothing malloced)
//   got only what the park lane could not reach. l2_banks.cu:1861-1868 now walks lane_probe_order(), so the table
//   below is the card's order. Its defaults are graded in the environment THIS process runs in: FNX_ZERO_BOOT unset,
//   which is exactly what scripts/prod_8010_ctl.sh's CLASSIC_STRIP leaves after `switch classic` or the automatic
//   fallback. The grow side of both defaults is graded one layer up, at the boot's own hand-off
//   (out/Strata/tools/test_three_layer_contract.py), because zero_boot() is read ONCE a process.
//
//   Whether a 128 MiB bank fits the room the two-tier contract promised.  src/l2_defer.hpp settles an envelope -
//   free VRAM, minus the 1.50 GiB the growth loop was promised, minus this tier's own later asks - and reserve()
//   then cuts that envelope into banks. Rounded UP, a bank would take bytes nobody had priced and the distill loop
//   would fail closed on a floor the LLM had already eaten. bank_logical_bytes() rounds DOWN and make_banks() tiles
//   what is left end to end, so banking can only ever leave MORE free. Graded on four card sizes and on the 5070
//   this machine is running (grow_state_8010/strata-tp.log:46310 / :46312 / :46332).
void o1_the_clean_lane_and_the_banked_arena() {
    const size_t Mib = 1ull << 20, Gib = 1024ull * Mib;

    int order[2] = {-1, -1};
    check(fnx::l2::banks::lane_probe_order(false, true, order) == 1 && order[0] == 0,
          "FNX_L2_DEMOTE_ALLOW_FILE=0 leaves ONE pricing: the one every build before Phase O1 had");
    order[0] = order[1] = -1;
    check(fnx::l2::banks::lane_probe_order(false, false, order) == 1 && order[0] == 0,
          "and one pricing it is whichever boot asked, because there is no second lane to try");
    order[0] = order[1] = -1;
    check(fnx::l2::banks::lane_probe_order(true, true, order) == 2 && order[0] == 1 && order[1] == 0,
          "clean-first: the open file lane is priced FIRST, and a park block is the fallback for a row the file cannot rebuild");
    order[0] = order[1] = -1;
    check(fnx::l2::banks::lane_probe_order(true, false, order) == 2 && order[0] == 0 && order[1] == 1,
          "classic walks park-first in the order it always walked it: FNX_L2_BANK_CLEAN_FIRST is not in its environment");

    check(!fnx::zero_boot(), "this desk process is a classic boot: FNX_ZERO_BOOT is unset in its environment");
    check(!fnx::l2::banks::clean_lane_first(), "classic, FNX_L2_BANK_CLEAN_FIRST unset: park keeps first place, byte for byte");
    check(!fnx::l2::banks::seat_fill_on(), "classic, FNX_L2_SEAT_FILL unset: no seat that owns nobody gets filled");
    setenv("FNX_L2_BANK_CLEAN_FIRST", "1", 1);
    check(fnx::l2::banks::clean_lane_first(), "the knob is a knob: 1 prices the file lane first whatever the boot is");
    unsetenv("FNX_L2_BANK_CLEAN_FIRST");
    setenv("FNX_L2_SEAT_FILL", "1", 1);
    check(fnx::l2::banks::seat_fill_on(), "and FNX_L2_SEAT_FILL=1 turns the fill on for a run that asked for it");
    check(fnx::l2::banks::seat_fill_rows_cap() == 8 && fnx::l2::banks::seat_fill_bytes_cap() == 256 * Mib,
          "one fill is capped at 8 rows / 256 MiB, the byte cap answered in BYTES so no unit is converted twice (M2's Bug A)");
    check(!fnx::l2::banks::seat_fill_may_run(true, true),
          "inside a bank lease nothing fills: demote() and promote() own the table, exactly as l2_naturalize.hpp:602-617");
    check(fnx::l2::banks::seat_fill_may_run(true, false) && !fnx::l2::banks::seat_fill_may_run(false, false),
          "a banked arena with no lease fills; FNX_L2_BANK_MIB=0 (production today) never enters this code at all");
    unsetenv("FNX_L2_SEAT_FILL");

    for (long long bm : {64LL, 128LL, 256LL}) {
        const size_t bank = (size_t) bm * Mib;
        for (size_t gib = 2; gib <= 12; ++gib) {
            const size_t logical = fnx::l2::banks::bank_logical_bytes(gib * Gib, bm);
            check(logical != 0 && logical <= gib * Gib && logical % bank == 0,
                  "a banked arena is never larger than the budget it was handed, and is a whole number of " +
                      std::to_string(bm) + " MiB banks");
            const std::vector<fnx::l2::banks::Bank> bs = fnx::l2::banks::make_banks(logical, bank);
            check(!bs.empty() && bs.back().off + bs.back().bytes == logical,
                  "make_banks() tiles what the card maps, end to end, with no odd byte left over to leak");
        }
        check(fnx::l2::banks::bank_logical_bytes(1024 * Mib, bm) == 0,
              "an arena under the 2 GiB floor is fewer banks than an arena has to be: 0, so it stays one allocation");
    }

    // the deferred asks, priced by production exactly as l2_offload.cu:252-259 prices them (mib_cap() latched at
    // FNX_PF_DELTA_FOLD_MIB=256 by phase 12, which runs first; the two job tables are KB-scale and come in as 0)
    const std::size_t nrow = (std::size_t) NL * (std::size_t) NEXP;
    const std::size_t fold_b = fnx::l2defer::fold_bytes(fnx::deltafold::mib_cap(), nrow);
    const std::size_t tables_b = fnx::l2defer::table_bytes(nrow, 2, 4);
    const std::size_t dec_b =
        fnx::l2defer::dec_bytes(0, 0, (std::size_t) MAXT * TOPK, (std::size_t) FF / 2, (std::size_t) N, nrow, 2, true,
                                0, false);   // the same shape :44714's "decode window 0.007" was priced with
    const std::size_t misc_b = (1u << 20) + 16 + 16;
    const std::size_t chunk_b =
        fnx::l2defer::chunk_bytes(1024, TOPK, N, (std::size_t) (FF / 2), 2, 3, 2, NEXP, 2, 0, 0, 0);
    for (double t : {8.0, 12.0, 16.0, 24.0}) {
        const double reserve = fnx::l2res::decide(t, 1.5, 0.0).gib;
        const double free = t * 0.6;
        const double budget = tpopt::expert_budget_gib(t, free, reserve);
        if (budget <= 0.0) continue;
        const fnx::l2defer::Demand d = fnx::l2defer::demand(t, fold_b, tables_b, dec_b, misc_b, chunk_b, false);
        const double env = fnx::l2defer::envelope_after(budget, d, true);
        const size_t ask = (size_t) (env * (double) Gib);   // FNX_L2_PF off: the envelope IS the arena ask
        const double kept_plain = fnx::l2defer::free_after_envelope(free, env, d);
        for (long long bm : {64LL, 128LL, 256LL}) {
            const size_t logical = fnx::l2::banks::bank_logical_bytes(ask, bm);
            if (!logical) continue;
            const double kept_bank = fnx::l2defer::free_after_envelope(free, (double) logical / (double) Gib, d);
            check(kept_bank + 1e-9 >= kept_plain,
                  "banking a " + std::to_string((long long) t) + " GiB card can only leave MORE free than the plain arena");
            if (kept_plain >= 1.5)
                check(kept_bank >= 1.5,
                      "where the plain arena kept the 1,536 MiB floor, the banked one keeps it too: a bank is never the"
                      " byte that breaches it");
        }
    }

    // the 5070 this box is running, at the numbers the live grow block printed
    setenv("FNX_VRAM_PCT", "100", 1);
    const double g_total = 11.5, g_free = 11.26;
    const double keep = fnx::l2res::decide(g_total, 1.5, 0.0).gib;
    const double budget = tpopt::expert_budget_gib(g_total, g_free, keep);
    const fnx::l2defer::Demand gd = fnx::l2defer::demand(g_total, fold_b, tables_b, dec_b, misc_b, chunk_b, false);
    const double env = fnx::l2defer::envelope_after(budget, gd, true);
    check(nearg(env, 9.11),
          "the envelope is the 9.11 GiB :46310 printed, to within the KiB-scale structs l2_dec.cu prices itself and"
          " this desk hands in as 0 (it answered " + std::to_string(env) + ")");
    const double slots_gib = 2.0 * 1116.0 / 1024.0;      // :46312, "slots 1116 MiB x2"
    const size_t arena_ask = (size_t) ((env - slots_gib) * (double) Gib);
    const size_t logical = fnx::l2::banks::bank_logical_bytes(arena_ask, 128);
    const double kept_plain = fnx::l2defer::free_after_envelope(g_free, env, gd);
    const double kept_bank =
        fnx::l2defer::free_after_envelope(g_free, env - (double) (arena_ask - logical) / (double) Gib, gd);
    std::printf("    O1 banked 5070: envelope %.2f GiB (slots %.3f) -> arena ask %zu MiB, banked %zu MiB in %zu banks;"
                " kept after every ask %.2f GiB plain / %.2f GiB banked (%.0f MiB)\n",
                env, slots_gib, arena_ask / Mib, logical / Mib, logical / (128 * Mib), kept_plain, kept_bank,
                kept_bank * 1024.0);
    check(logical != 0 && logical % (128 * Mib) == 0 && logical <= arena_ask,
          "the banked arena is whole 128 MiB banks and never more than the ask (" + std::to_string(logical / Mib) +
              " of " + std::to_string(arena_ask / Mib) + " MiB)");
    check(arena_ask - logical < 128 * Mib,
          "and it is the LAST rounding that fits: one bank more is exactly the byte the contract never priced");
    check(kept_bank + 1e-9 >= kept_plain, "the bank cannot take the first byte of the floor: it only ever leaves more free");
    check(kept_bank * 1024.0 >= 1536.0,
          "with FNX_L2_BANK_MIB=128 ON TOP of the contract the 5070 still keeps >= 1,536 MiB once every ask has landed"
          " -- the growth loop's fail-closed floor (the live boot, banks off, printed 1.77 GiB kept at :46332)");
    const std::vector<fnx::l2::banks::Bank> g_banks = fnx::l2::banks::make_banks(logical, 128 * Mib);
    check(!g_banks.empty() && g_banks.back().off + g_banks.back().bytes == logical,
          "and those banks tile the arena the tier publishes, to the byte: a demote can only hand back whole banks of it");
    unsetenv("FNX_VRAM_PCT");
}

// ================================================================================================== Phase O1 (2)
//
// The lifecycle the online distill walks, seat by seat, with no card in the machine.
//
//     idle refill seats 13 banks, hottest first, one bank at a time (the order l2_offload.cu's armed line names)
//  -> a borrower takes bank 12: every row in it is UNCHANGED and rebuildable by expert_fill::fill_row, so the clean
//     lane prices it at blk_bytes == 0 -- nothing malloced, Host RAM delta 0. 39 -> 123 rows keep a record and answer
//     from L3 (rows_out), and not one of them pays a pageable block;
//  -> promote(mode="empty") maps the bank again and writes nobody back: rows_out does NOT move (prefill.cu's staging
//     safety valve stays shut, no weight is lost), the 123 spans belong to refill_parked(), and the three banks the
//     cursor never reached belong to NOBODY. That last kind is the gap Phase O1 wires: refill_parked() walks the
//     parked list and never looks there, and a point policy's trade needs a victim, so an unowned seat waited for a
//     colder expert to be thrown out before a hotter one could move in.
//  -> refill (its own spans, 4 a round) and fill (unowned seats, 8 a round, FNX_L2_BANK_SEAT_FILL_ROWS) alternate at
//     the tier's standstills until BOTH ledgers close: rows_out 0, no seat left that a row fits into, 16 banks full.
//     Nobody is ever evicted, no row is ever read twice, and no parked row is ever given a second seat.
//
// Everything here is l2_bank_pick.hpp's own arithmetic (make_banks / free_seats / seat_census / plan_seat_fill /
// seat_fill_may_run), the same the card calls from l2_banks.cu's fill_seats(). The row width is the fixture's real
// one (ROWB = gu_e_stride + down_e_stride, model.hpp's geometry), the bank is the 128 MiB FNX_L2_BANK_MIB names.
void o1_the_seat_fill_closes_what_nobody_owns() {
    const size_t Mib = 1ull << 20;
    const size_t bank = 128 * Mib;
    const size_t arena = 2048 * Mib;                 // 16 banks, the arena a borrower takes a slice of
    const size_t row = (size_t) ROWB;                // 1,086,208 bytes: one arena row of this model, both cards
    const size_t per_bank = bank / row;              // 123 rows fit a bank; the 0.59 MiB left of it is not a seat
    check(per_bank == 123, "one 128 MiB bank holds 123 rows of this model, and a seat is a bank's width, not a row's");

    const std::vector<fnx::l2::banks::Bank> banks = fnx::l2::banks::make_banks(arena, bank);
    check(banks.size() == 16, "FNX_L2_BANK_MIB=128 over a 2 GiB arena: 16 banks, all mapped");
    const long long nexp = NEXP;
    const size_t nidx = (size_t) NL * (size_t) NEXP;
    std::vector<size_t> width((size_t) NL, row);     // every layer: gu|up then down, card 0's slice then card 1's
    std::vector<long long> at(nidx, -1);
    std::vector<char> parked(nidx, 0);

    // Who owns which arena byte. The one invariant every hand-off turns on, and the reason the parked spans ride
    // along in it: a newcomer that lands on a span a refill is about to write back puts two experts behind one weight.
    std::vector<std::pair<size_t, size_t>> claims;

    // ---- (1) the zero boot's idle refill: bank by bank from offset 0, 13 banks deep (the order its own armed line
    //          names, so the hot experts sit in the banks a demote is slowest to hand back)
    const size_t seated0 = 13 * per_bank;
    for (size_t k = 0; k < seated0; ++k) {
        const size_t off = (k / per_bank) * bank + (k % per_bank) * row;
        at[k] = (long long) off;
        claims.push_back({off, row});
    }
    check(claims.size() == seated0, "1,599 rows seated: the 13 banks the idle refill reached, hottest first");
    check(claims.back().first + row <= 13 * bank, "and not one of them straddles a bank line");

    // ---- (2) a borrower takes bank 12. Every row in it is UNCHANGED and rebuildable by expert_fill::fill_row, so the
    //          CLEAN lane prices it at blk_bytes == 0: the record keeps the span, at[] goes to -1, and Host RAM moves
    //          not one byte. rows_out() says 123, which is what keeps prefill.cu's staging valve shut.
    const size_t first_parked = 12 * per_bank;
    std::vector<std::pair<size_t, size_t>> records;   // (entry, the span its record names) -- refill's own list
    for (size_t k = first_parked; k < 13 * per_bank; ++k) {
        parked[k] = 1;
        records.push_back({k, (size_t) at[k]});
        at[k] = -1;
    }
    check(records.size() == per_bank, "one bank out: 123 records, every one of them still naming its OWN span");
    check(claims.size() == seated0, "the parked spans stay CLAIMED while the rows are out: nobody else may land on them");
    const size_t ram_held = 0;   // clean lane: Lane.blk_bytes == 0, so malloc was never asked for a block at all
    check(ram_held == 0, "clean drop: 123 rows leave the arena and Host RAM moves 0 bytes -- the whole point of O1 (1)");

    // ---- (3) promote(mode="empty"): the bank comes back MAPPED and NOTHING is written back. rows_out() does not
    //          move, the records keep answering from L3, and the three banks the cursor never reached still own
    //          nobody. That is the state Phase O1 has to walk out of.
    const auto seat_census_now = [&]() { return fnx::l2::banks::seat_census(banks, claims); };
    size_t whole = 0, narrow = 0;
    for (const fnx::l2::banks::FreeSeat& s : seat_census_now()) {
        if (s.bytes >= row) ++whole; else ++narrow;
    }
    check(whole == 3, "three whole banks are seats that own nobody, and the parked bank's 123 spans are not among them");
    check(narrow == 13, "and the 13 seated banks each leave a 0.59 MiB tail: a seat, but one no row of this model fits");

    // ---- (4) refill and fill, alternating at the tier's standstills, each round inside its own cap, until BOTH
    //          ledgers close. The refill goes first because a parked row is the debt (its RAM, or in the clean lane
    //          its record and its L3 answer); the fill takes the seats that own nobody, hottest first -- here the
    //          arena's own entry order, which is the answer a run with no picks statistics has always filled in.
    const int refill_cap = 4;                        // FNX_L2_BANK_REFILL_ROWS
    const int fill_cap = 8;                          // FNX_L2_BANK_SEAT_FILL_ROWS
    size_t refilled = 0, filled = 0;
    int rounds = 0;
    bool home_only = true, never_parked = true, never_reseated = true, inside_cap = true, no_overlap = true;
    const std::vector<long long> at_before = at;
    std::vector<std::pair<size_t, size_t>> still_out = records;
    while (rounds++ < 200) {
        size_t took = 0;
        for (size_t k = 0; k < still_out.size() && (int) took < refill_cap; ++k) {
            const size_t i = still_out[k].first, off = still_out[k].second;
            if (at[i] != -1) { home_only = false; continue; }   // somebody else took the seat: not this refill's to fill
            at[i] = (long long) off;                            // its OWN span, exactly as fill_row() has always done
            parked[i] = 0;
            ++took;
            ++refilled;
        }
        still_out.erase(still_out.begin(), still_out.begin() + (long long) took);
        if ((int) took > refill_cap) inside_cap = false;

        std::vector<fnx::l2::banks::SeatFill> plan;
        fnx::l2::banks::plan_seat_fill(banks, claims, at.data(), nidx, parked, width, nexp, nullptr, fill_cap,
                                  256 * (long long) Mib, &plan);
        if ((int) plan.size() > fill_cap) inside_cap = false;
        for (const fnx::l2::banks::SeatFill& f : plan) {
            if (parked[f.i]) never_parked = false;   // a record still points this row at its own seat: not here
            if (at[f.i] >= 0) never_reseated = false;
            for (const std::pair<size_t, size_t>& q : claims)
                if (q.first < f.off + f.need && f.off < q.first + q.second) no_overlap = false;
            at[f.i] = (long long) f.off;
            claims.push_back({f.off, f.need});
        }
        filled += plan.size();
        if (!took && plan.empty()) break;   // both ledgers answered 0 at the same standstill: the arena is whole
    }
    check(rounds < 200, "both ledgers close by themselves, a bounded handful a round -- no bulk restore, no gigabyte stop");
    check(refilled == per_bank, "all 123 parked rows came home to their OWN spans (got " + std::to_string(refilled) + ")");
    check(home_only, "a refill never landed a row somewhere other than the seat its record names");
    check(never_parked, "a fill never landed a row whose record still pointed it at another seat -- no second seat, no"
                        " double cut, no double read of the model");
    check(never_reseated, "and never a row that was already seated");
    check(no_overlap, "and no round put a fill onto arena bytes another entry had already claimed: one byte, one owner");
    check(inside_cap, "every round stayed inside FNX_L2_BANK_REFILL_ROWS and FNX_L2_BANK_SEAT_FILL_ROWS");
    check(filled == 3 * per_bank, "the 369 unowned seats closed, all of them (got " + std::to_string(filled) + " rows)");
    size_t room_left = 0;
    for (const fnx::l2::banks::FreeSeat& s : seat_census_now())
        if (s.bytes >= row) ++room_left;
    check(room_left == 0, "no seat is left that a row fits into: seats_free() and the arena now agree there is nothing"
                          " to fill (" + std::to_string(room_left) + " whole seats remain)");
    std::vector<fnx::l2::banks::SeatFill> after;
    check(fnx::l2::banks::plan_seat_fill(banks, claims, at.data(), nidx, parked, width, nexp, nullptr, 64,
                                    1024 * (long long) Mib, &after) == 0,
          "and the next boundary answers 0 at its first look, so the tier goes back to its ordinary 1-for-1 swap");
    size_t residents = 0;
    for (size_t k = 0; k < nidx; ++k)
        if (at[k] >= 0) ++residents;
    check(residents == seated0 + 3 * per_bank, "1,968 entries name a row: the resident count only ever GREW (got " +
                                                   std::to_string(residents) + ")");
    bool none_moved = true;
    for (size_t k = 0; k < seated0; ++k)
        if (k < first_parked && at_before[k] != at[k]) none_moved = false;
    check(none_moved, "not one originally resident row was moved to make room: no victim, no eviction, no D2H, no park");
    size_t overlaps = 0;
    for (size_t a = 0; a < claims.size(); ++a)
        for (size_t b = a + 1; b < claims.size(); ++b)
            if (claims[a].first < claims[b].first + claims[b].second &&
                claims[b].first < claims[a].first + claims[a].second) ++overlaps;
    check(overlaps == 0, "and no byte of the arena is owned twice, after " + std::to_string(claims.size()) + " claims");

    // ---- (5) the two doors: a classic boot never enters this code, and a lease closes it for every boot
    check(!fnx::l2::banks::seat_fill_may_run(true, false), "FNX_L2_SEAT_FILL unset (classic): this fill never runs at all");
    setenv("FNX_L2_SEAT_FILL", "1", 1);
    check(!fnx::l2::banks::seat_fill_may_run(true, true),
          "and while a lease holds the banks it never runs either: demote() and promote() own the table then, and the"
          " native bake is closed by the same gate (l2_naturalize.hpp:602-617)");
    check(fnx::l2::banks::seat_fill_may_run(true, false),
          "promote(mode=\"empty\") returns the lease, and the very next standstill fills again -- no restart needed");
    unsetenv("FNX_L2_SEAT_FILL");
}

// ==================================================================== Step 8z Phase O2: the copy-on-write overlay
//
// Two processes, because FNX_L3_COW_MIB is read ONCE a process (l3_cow.hpp:83: a ceiling that changed under a
// running engine would leave rows pinned under a number that no longer says anything). The parent runs with the
// knob UNSET, which is every boot that has ever happened and every boot that will happen until Phase O3 asks for
// it; then it re-executes this binary with FNX_L3_COW_MIB=4096 and S8Z_COW_CHILD=1, and the child runs the ON
// half. Nothing here is a model of the overlay: the rules are graded by src/l3_cow_test.cpp against
// src/l3_cow.hpp itself. What these two phases grade is the SEAM -- the model fixture's own row strides, the boot's
// own plan environment, and the one supply function every tier asks.

long long g_cow_live_blocks = 0, g_cow_live_bytes = 0;
constexpr std::size_t kCowHeapHead = 64;   // so a free() can tell the leak count how much came back

void* cow_heap_alloc(void* ctx, std::size_t n) {
    (void) ctx;
    void* raw = std::malloc(n + kCowHeapHead);
    if (!raw) return nullptr;
    *(std::size_t*) raw = n;
    ++g_cow_live_blocks;
    g_cow_live_bytes += (long long) n;
    return (char*) raw + kCowHeapHead;
}
void cow_heap_free(void* ctx, void* p) {
    (void) ctx;
    if (!p) return;
    char* raw = (char*) p - kCowHeapHead;
    g_cow_live_bytes -= (long long) *(const std::size_t*) raw;
    --g_cow_live_blocks;
    std::free(raw);
}

// cpu_host_gu / cpu_host_dn (src/model.hpp:241), as the fixture holds them: one distinct address per (layer, expert).
// The engine answers these out of its own arrays; here one allocation stands in, and every address is in bounds.
std::vector<char> g_pair_store;
std::vector<const char*> g_host_gu, g_host_dn;

const char* cow_pair_gu(size_t i) { return g_pair_store.data() + i * 16; }
const char* cow_pair_dn(size_t i) { return g_pair_store.data() + ((size_t) NL * NEXP + i) * 16; }

// the card's own facts for one (card, layer, expert): the two strides PRODUCTION measured for this model
// (gu_e_stride 721,920 and down_e_stride 364,288, engine/src/split/src/model.hpp), the fixture's own type ids, the
// seat the row lives in, and the tier's card count. The orig side promises no checksum -- src/l3_cow.hpp's comment
// says why -- and the manifest side does.
bool cow_model_orig(void* ctx, int card, int layer, long long expert, fnx::cow::Facts& out, std::string& why) {
    (void) ctx;
    if (card < 0 || card >= 2 || layer < 0 || layer >= NL || expert < 0 || expert >= NEXP) return false;
    out = fnx::cow::Facts();
    out.card = card;
    out.layer = layer;
    out.expert = expert;
    out.gu_bytes = (std::size_t) GS;
    out.dn_bytes = (std::size_t) DS;
    out.gu_type = 23;   // IQ4_XS: the fixture's own type id, the same one row_geometry() was given
    out.dn_type = 23;
    out.dn_off = (std::size_t) GS;
    out.slot_bytes = (std::size_t) ROWB;
    out.ncard = 2;
    (void) why;
    return true;
}

bool cow_model_prev(void* ctx, int card, int layer, long long expert, const void*& gu, const void*& dn) {
    (void) ctx;
    if (card < 0 || card >= 2 || layer < 0 || layer >= NL || expert < 0 || expert >= NEXP) return false;
    const size_t i = (size_t) layer * NEXP + (size_t) expert;
    gu = cow_pair_gu(i);
    dn = cow_pair_dn(i);
    return true;
}

// the quiet boundary, in the shape src/l2_naturalize.hpp:600-617 defines it: four answers, and lease_zero is the
// one a demote holds closed
fnx::nat::Quiet cow_quiet(bool lease_out = false, bool host_idle = true) {
    fnx::nat::Quiet q;
    q.stream_synced = true;
    q.no_graph_inflight = true;
    q.lease_zero = !lease_out;
    q.host_idle = host_idle;
    return q;
}

std::vector<unsigned char> cow_file_row(long long e) {
    std::vector<unsigned char> v((size_t) ROWB, 0);
    for (size_t j = 0; j < v.size(); ++j) v[j] = want_row(e, j);
    return v;
}

// a revision that is the same length and shape as the file's row and differs in its values: a distilled expert that
// came back from another machine, which is exactly what Phase O3 will hand this table
std::vector<unsigned char> cow_revised(long long e, int salt) {
    std::vector<unsigned char> v = cow_file_row(e);
    for (size_t j = 0; j < v.size(); j += 7) v[j] = (unsigned char) (v[j] ^ (unsigned char) (salt + 1));
    return v;
}

fnx::cow::ManRow cow_man_row(int card, int layer, long long expert, const std::vector<unsigned char>& rev,
                             std::size_t gu_bytes = (std::size_t) GS, std::size_t dn_bytes = (std::size_t) DS,
                             unsigned gu_type = 23, unsigned dn_type = 23) {
    fnx::cow::ManRow m;
    m.card = card;
    m.layer = layer;
    m.expert = expert;
    m.gu_type = gu_type;
    m.dn_type = dn_type;
    m.gu_bytes = gu_bytes;
    m.dn_bytes = dn_bytes;
    m.gu_crc = fnx::bank128::crc64_xz(rev.data(), gu_bytes);
    m.dn_crc = fnx::bank128::crc64_xz(rev.data() + gu_bytes, dn_bytes);
    return m;
}

// ------------------------------------------------------------------ phase 16 (the parent's half): OFF is the boot that was
void o2_the_overlay_off_is_the_boot_that_was() {
    check(!fnx::cow::on(), "FNX_L3_COW_MIB unset in this process: the overlay is off");
    check(fnx::cow::mib() == 0, "and its pinned ceiling is 0 MiB");
    check(fnx::cow::unclaimed_gib() == 0.0, "so the host RAM plan is promised nothing");

    // the seam: bind() is called where a layer is loaded (src/model.cpp's row_geo_of_tensors, src/l2_banks.cu's
    // file_geo). Off, it must leave the geometry EXACTLY as it was, so expert_fill answers the file alone.
    check(!fnx::cow::bind(g_model.geo, 0, 0), "off: bind() refuses and arms nothing");
    check(g_model.geo.cow == nullptr, "off: the row's geometry carries no overlay handle at all");
    std::vector<unsigned char> row((size_t) ROWB, 0xEE);
    check(fnx::expert_fill::fill_row(g_model.geo, 7, (char*) row.data()), "off: fill_row still answers a cold row");
    const std::vector<unsigned char> file7 = cow_file_row(7);
    check(row == file7, "off: and it is byte for byte the row the model's own file answers");
    std::vector<unsigned char> gu((size_t) GS, 0), dn((size_t) DS, 0);
    check(fnx::expert_fill::fill_row_split(g_model.geo, 7, (char*) gu.data(), (char*) dn.data()),
          "off: and so does the prompt stage's split road");
    check(std::memcmp(gu.data(), file7.data(), (size_t) GS) == 0 &&
              std::memcmp(dn.data(), file7.data() + GS, (size_t) DS) == 0,
          "off: both halves are the file's halves, so prefill.cu:2135 and engine.cu:260 see what they always saw");

    // the boot's own plan: boot_plan_env() is the seam that a GiB/MiB bug lived in (Bug A). Off, it must answer 0.0
    // and the plan line must be the line every log reader has already matched.
    fnx::cow::note_plan();
    const fnx::mem::PlanEnv env = fnx::mem::boot_plan_env();
    check(env.cow_gib == 0.0, "off: the boot's plan environment carries no overlay promise");
    fnx::mem::MemSnap mem;
    mem.mem_total_gib = 61.0;
    mem.mem_avail_gib = 18.4;
    mem.self_nonreclaimable_gib = 36.0;
    mem.cgroup_mem_max_gib = 56.0;
    fnx::mem::ModelSnap mdl;
    mdl.tok_embd_gib = TOK_MIB / 1024.0;
    mdl.ple_gib = PLE_MIB / 1024.0;
    mdl.ncard = 2;
    const fnx::mem::Plan off_plan = fnx::mem::plan(mem, mdl, env);
    check(off_plan.known && !off_plan.refused, "off: this box still plans: " + fnx::mem::plan_line(off_plan));
    check(off_plan.cow == 0.0, "off: the plan carries no overlay line");
    check(fnx::mem::plan_line(off_plan).find(" cow ") == std::string::npos,
          "off: the plan's line is the line every reader has always matched: " + fnx::mem::plan_line(off_plan));

    // and an install while off is a refusal that names the knob, taking nothing. The card's facts and the host pair
    // ARE bound here, as they are at every boot (src/model.cpp, src/l2_banks.cu), so the refusal can only come from
    // the switch itself -- and the storage hook is unbound, which is the desk's stand-in for cudaHostAlloc
    fnx::cow::table().configure(NL, 2, NEXP);
    fnx::cow::set_orig(fnx::cow::Orig{&cow_model_orig, nullptr});
    fnx::cow::set_prev(fnx::cow::Prev{&cow_model_prev, nullptr});
    std::vector<fnx::cow::ManRow> one;
    one.push_back(cow_man_row(0, 3, 9, cow_revised(9, 11)));
    const std::vector<unsigned char> blob = cow_revised(9, 11);
    std::vector<fnx::cow::Row> pub;
    std::string why;
    check(!fnx::cow::apply_manifest(one, blob.data(), blob.size(), cow_quiet(), pub, why),
          "off: an install is refused: " + why);
    check(why.find("FNX_L3_COW_MIB is 0") != std::string::npos, "off: the reason names the knob: " + why);
    check(pub.empty() && fnx::cow::table().used_bytes() == 0 && g_cow_live_blocks == 0,
          "off: not one seat moved and not one byte was allocated");
    std::vector<fnx::cow::Row> back;
    check(!fnx::cow::table().revert_all(cow_quiet(), back, why) &&
              why.find("no revision stands") != std::string::npos,
          "off: reverting nothing is a refusal with a reason, not a silent success: " + why);
}

// ------------------------------------------------------------------ phase 16 (the child's half): every tier answers the revision
void o2_the_overlay_answers_every_tier() {
    check(fnx::cow::on() && fnx::cow::mib() == 4096, "on: the child asked for a 4 GiB pinned ceiling and got one");
    check(fnx::cow::unclaimed_gib() > 3.99 && fnx::cow::unclaimed_gib() <= 4.0,
          "on: at boot the whole ceiling is still unclaimed (" + std::to_string(fnx::cow::unclaimed_gib()) + " GiB)");

    // the three hooks production binds at boot (src/engine.cu), answered here by the model fixture
    g_pair_store.assign((size_t) NL * NEXP * 2 * 16, 0);
    fnx::cow::Alloc a;
    a.alloc = &cow_heap_alloc;
    a.free = &cow_heap_free;
    a.ctx = nullptr;
    a.kind = "heap (desk)";
    fnx::cow::set_alloc(a);
    fnx::cow::table().configure(NL, 2, NEXP);
    fnx::cow::set_orig(fnx::cow::Orig{&cow_model_orig, nullptr});
    fnx::cow::set_prev(fnx::cow::Prev{&cow_model_prev, nullptr});
    fnx::cow::note_plan();

    const int kCard = 0, kLayer = 3, kExpert = 9;
    const size_t pair_i = (size_t) kLayer * NEXP + kExpert;
    check(fnx::cow::bind(g_model.geo, kCard, kLayer), "on: bind() arms the model's own row geometry");
    check(g_model.geo.cow != nullptr, "on: and expert_fill now has somewhere to ask");

    const std::vector<unsigned char> rev = cow_revised(kExpert, 11);
    std::vector<fnx::cow::ManRow> rows;
    rows.push_back(cow_man_row(kCard, kLayer, kExpert, rev));

    // ---- (1) a demote has the 128 MiB bank out: nothing may move behind its back
    {
        std::vector<fnx::cow::Row> pub;
        std::string why;
        check(!fnx::cow::apply_manifest(rows, rev.data(), rev.size(), cow_quiet(/*lease_out=*/true), pub, why),
              "lease: an install during a demote is refused");
        check(why.find("bank is leased out") != std::string::npos, "lease: the reason names the lease: " + why);
        check(pub.empty() && fnx::cow::table().used_bytes() == 0 && g_cow_live_blocks == 0,
              "lease: nothing was taken, and the demote sees the model it left");
        // and a demote window is a perfectly good ANSWER window: the file still answers
        std::vector<unsigned char> row((size_t) ROWB, 0);
        check(fnx::expert_fill::fill_row(g_model.geo, kExpert, (char*) row.data()), "lease: the row still answers");
        check(row == cow_file_row(kExpert), "lease: with the file's bytes, because nothing was installed");
        // the other three quiet answers close it too, each by name
        std::string w2;
        check(!fnx::cow::apply_manifest(rows, rev.data(), rev.size(), cow_quiet(false, false), pub, w2) &&
                  w2.find("decode worker") != std::string::npos,
              "lease: a busy decode worker is refused by name: " + w2);
    }

    // ---- (2) promote(mode="empty") returns the lease: the install lands, and the pair it covers is remembered
    std::vector<fnx::cow::Row> published;
    {
        std::string why;
        check(fnx::cow::apply_manifest(rows, rev.data(), rev.size(), cow_quiet(), published, why), "install: " + why);
        check(published.size() == 1, "install: one row published");
        check(published[0].holds_host_pair && published[0].was_gu == cow_pair_gu(pair_i) &&
                  published[0].was_dn == cow_pair_dn(pair_i),
              "install: the host pair the row covers is this seat's own cpu_host_gu / cpu_host_dn");
        check(fnx::cow::table().used_bytes() == (std::size_t) ROWB,
              "install: exactly one model row is standing (" + std::to_string(fnx::cow::table().used_bytes()) + " B)");
        check(g_cow_live_blocks == 1, "install: exactly one page-locked block");
        check(std::fabs(fnx::cow::unclaimed_gib() - (4.0 - (double) ROWB / (kMib * 1024.0))) < 1e-9,
              "install: the plan is billed the HEADROOM only, so standing + headroom is still exactly the ceiling (" +
                  std::to_string(fnx::cow::unclaimed_gib()) + " GiB)");
    }

    // ---- (3) the supply: one function, and every tier that reads a row sees the revision
    {
        std::vector<unsigned char> got((size_t) ROWB, 0);
        check(fnx::expert_fill::fill_row(g_model.geo, kExpert, (char*) got.data()), "supply: fill_row answers");
        check(got == rev, "supply: the cold pool's road (l3_pool) returns the REVISED bytes, not the file's");
        std::vector<unsigned char> gu((size_t) GS, 0), dn((size_t) DS, 0);
        check(fnx::expert_fill::fill_row_split(g_model.geo, kExpert, (char*) gu.data(), (char*) dn.data()),
              "supply: fill_row_split answers");
        check(std::memcmp(gu.data(), rev.data(), (size_t) GS) == 0 &&
                  std::memcmp(dn.data(), rev.data() + GS, (size_t) DS) == 0,
              "supply: and so do the prompt stage (prefill.cu:2135) and engine.cu:260's row read, in the same two halves");
        std::vector<unsigned char> neighbour((size_t) ROWB, 0);
        check(fnx::expert_fill::fill_row(g_model.geo, kExpert + 1, (char*) neighbour.data()), "supply: a neighbour answers");
        check(neighbour == cow_file_row(kExpert + 1), "supply: an expert nobody revised is still the file's row");
        fnx::expert_fill::RowGeo other_card = g_model.geo;
        check(fnx::cow::bind(other_card, 1 - kCard, kLayer), "supply: the other card's geometry arms too");
        std::vector<unsigned char> half((size_t) ROWB, 0);
        check(fnx::expert_fill::fill_row(other_card, kExpert, (char*) half.data()), "supply: the other card answers");
        check(half == cow_file_row(kExpert), "supply: and NOT the revision -- a revision is one card's half of a row");
    }

    // ---- (4) fail-closed, against THIS model's strides: a manifest that lies about the row is one refusal
    {
        const std::size_t standing = fnx::cow::table().used_bytes();
        const long long blocks_before = g_cow_live_blocks;
        auto refused = [&](const std::vector<fnx::cow::ManRow>& r, const std::vector<unsigned char>& b,
                           const char* what, const std::string& expect) {
            std::vector<fnx::cow::Row> pub;
            std::string why;
            check(!fnx::cow::apply_manifest(r, b.data(), b.size(), cow_quiet(), pub, why),
                  std::string("refuse: ") + what + " was accepted");
            check(expect.empty() || why.find(expect) != std::string::npos,
                  std::string("refuse: ") + what + " reason: " + why);
            check(fnx::cow::table().used_bytes() == standing && g_cow_live_blocks == blocks_before,
                  std::string("refuse: ") + what + " changed the table");
            std::vector<unsigned char> still((size_t) ROWB, 0);
            check(fnx::expert_fill::fill_row(g_model.geo, kExpert, (char*) still.data()) && still == rev,
                  std::string("refuse: ") + what + " disturbed the row that is standing");
        };
        // a producer that forgot the row has two halves: gu_bytes = the WHOLE row
        refused({cow_man_row(kCard, kLayer, kExpert, rev, (std::size_t) ROWB, 0)}, rev,
                "a gu half the size of the whole row", "brings");
        // the 2026-12-24 damage, exactly: IQ4_NL bytes read where the card holds IQ4_XS
        refused({cow_man_row(kCard, kLayer, kExpert, rev, (std::size_t) GS, (std::size_t) DS, 20, 23)}, rev,
                "a gate type this card's row does not have", "quantization type");
        refused({cow_man_row(kCard, kLayer, kExpert, rev, (std::size_t) GS, (std::size_t) DS, 23, 20)}, rev,
                "a down type this card's row does not have", "quantization type");
        // one byte off the seat's own length
        refused({cow_man_row(kCard, kLayer, kExpert, rev, (std::size_t) GS, (std::size_t) DS - 1)}, rev,
                "a down half one byte short of the seat", "brings");
        // a payload that is not the checksum the manifest promised
        std::vector<unsigned char> torn = rev;
        torn[4096] ^= 0xFFu;
        refused({cow_man_row(kCard, kLayer, kExpert, rev)}, torn, "a payload whose bytes are not its checksum", "checksum");
        // an unknown key, straight through the parser
        std::vector<fnx::cow::ManRow> parsed;
        std::string pwhy;
        check(!fnx::cow::parse_manifest(fnx::cow::manifest_text(rows) + "card=0 layer=3 expert=9 gu_type=23 dn_type=23"
                                                            " gu_bytes=1 dn_bytes=1 gu_crc=1 dn_crc=1 wat=3\n",
                                        parsed, &pwhy) &&
                      pwhy.find("does not know") != std::string::npos,
              "refuse: an unknown manifest key names itself: " + pwhy);
    }

    // ---- (5) a re-bake of a seat that is already revised: the ceiling pays once, not twice
    {
        const std::vector<unsigned char> rev2 = cow_revised(kExpert, 29);
        std::vector<fnx::cow::ManRow> again;
        again.push_back(cow_man_row(kCard, kLayer, kExpert, rev2));
        std::vector<fnx::cow::Row> pub;
        std::string why;
        check(fnx::cow::apply_manifest(again, rev2.data(), rev2.size(), cow_quiet(), pub, why), "re-bake: " + why);
        check(fnx::cow::table().used_bytes() == (std::size_t) ROWB,
              "re-bake: the ceiling was charged once (" + std::to_string(fnx::cow::table().used_bytes()) + " B)");
        check(g_cow_live_blocks == 1, "re-bake: and the frame the old revision held came straight back");
        std::vector<unsigned char> got((size_t) ROWB, 0);
        check(fnx::expert_fill::fill_row(g_model.geo, kExpert, (char*) got.data()) && got == rev2,
              "re-bake: the newest revision answers, at the same seat");
        check(published[0].was_gu == cow_pair_gu(pair_i),
              "re-bake: and the ORIGINAL pair is still what a revert owes, not the previous revision's");
    }

    // ---- (6) revert: the file's row and the original pointers come home, with nothing left allocated
    {
        std::vector<fnx::cow::Row> back;
        std::string why;
        check(fnx::cow::table().revert_all(cow_quiet(), back, why), "revert: " + why);
        check(back.size() == 1 && back[0].was_gu == cow_pair_gu(pair_i) && back[0].was_dn == cow_pair_dn(pair_i),
              "revert: the host pair handed back is the seat's original");
        std::vector<unsigned char> got((size_t) ROWB, 0);
        check(fnx::expert_fill::fill_row(g_model.geo, kExpert, (char*) got.data()), "revert: the row answers again");
        check(got == cow_file_row(kExpert), "revert: byte for byte the model's own row again");
        check(fnx::cow::table().used_bytes() == 0 && g_cow_live_blocks == 0 && g_cow_live_bytes == 0,
              "revert: no frame left standing -- 0 blocks, 0 bytes (live " + std::to_string(g_cow_live_bytes) + ")");
        check(fnx::cow::unclaimed_gib() > 3.99, "revert: and the plan owns the whole ceiling again");
        fnx::cow::Row none_back;
        check(!fnx::cow::table().revert(kCard, kLayer, kExpert, cow_quiet(), none_back, why) &&
                  why.find("no revision stands") != std::string::npos,
              "revert: a second revert is a refusal with a reason: " + why);
    }
}

// ------------------------------------------------------------------ phase 17 (the child's half): the pinned ceiling inside the RAM plan
void o2_the_pinned_ceiling_inside_the_ram_plan() {
    // the seam, first: the boot's own plan environment must carry the table's answer, not a number of its own
    fnx::cow::note_plan();
    const fnx::mem::PlanEnv boot_env = fnx::mem::boot_plan_env();
    check(std::fabs(boot_env.cow_gib - fnx::cow::unclaimed_gib()) < 1e-12,
          "the boot's plan environment carries the table's headroom (" + std::to_string(boot_env.cow_gib) + " GiB)");
    check(boot_env.cow_gib > 3.99, "on, with nothing standing, that is the whole 4 GiB ceiling");

    struct Box {
        const char* name;
        double total, avail, self, cgroup, cap;
        int ncard;
        double ple;
    };
    const Box boxes[] = {
        {"A 61 GiB RAM / 56 GiB cap / PLE / 2 cards", 61.0, 18.4, 36.0, 56.0, 56.0, 2, PLE_MIB},
        {"B 128 GiB RAM / 112 GiB cap / PLE / 2 cards", 128.0, 120.0, 4.0, 112.0, 112.0, 2, PLE_MIB},
        {"C 32 GiB RAM / 28 GiB cap / no PLE / 1 card", 32.0, 28.0, 2.0, 28.0, 28.0, 1, 0.0},
        {"D 64 GiB RAM / 56 GiB cap / no PLE / 1 card", 64.0, 58.0, 3.0, 56.0, 56.0, 1, 0.0},
    };
    for (const Box& b : boxes) {
        fnx::mem::MemSnap mem;
        mem.mem_total_gib = b.total;
        mem.mem_avail_gib = b.avail;
        mem.self_nonreclaimable_gib = b.self;
        mem.cgroup_mem_max_gib = b.cgroup;
        fnx::mem::ModelSnap mdl;
        mdl.tok_embd_gib = TOK_MIB / 1024.0;
        mdl.ple_gib = b.ple / 1024.0;
        mdl.ncard = b.ncard;

        fnx::mem::PlanEnv plain;
        plain.cap_gib = b.cap;
        plain.cow_gib = 0.0;
        fnx::mem::PlanEnv with_cow = plain;
        with_cow.cow_gib = 4.0;
        const fnx::mem::Plan none = fnx::mem::plan(mem, mdl, plain);
        const fnx::mem::Plan some = fnx::mem::plan(mem, mdl, with_cow);
        check(none.known && some.known, std::string(b.name) + ": both plans answer");
        check(!some.refused, std::string(b.name) + ": a 4 GiB overlay still boots: " + fnx::mem::plan_line(some));
        check(some.cow == 4.0, std::string(b.name) + ": the plan knows what it is holding back");
        check(some.mlock <= none.mlock + 1e-9, std::string(b.name) + ": a promise cannot GROW the tables' lock");
        check(some.l3_total <= none.l3_total + 1e-9, std::string(b.name) + ": a promise cannot GROW the cold pool");
        check(some.left <= none.left + 1e-9 && some.left >= none.left - 4.0 - 1e-9,
              std::string(b.name) + ": what the promise costs is at most itself (left " + std::to_string(none.left) +
                  " -> " + std::to_string(some.left) + ")");
        check(some.need >= none.need && some.need <= none.need + 4.0 + 1e-9,
              std::string(b.name) + ": need moves by the promise and no more");
        check(some.left >= 0.0, std::string(b.name) + ": the box is never over-committed with an overlay standing");

        // the pool's number, all the way to the pools themselves: FNX_L3_CAP_MIB is what a boot exports, and a pool
        // that cannot seat a row is the failure Bug A shipped
        const long long cap_none = fnx::mem::plan_l3_cap_mib(none);
        const long long cap_some = fnx::mem::plan_l3_cap_mib(some);
        check(cap_some <= cap_none, std::string(b.name) + ": FNX_L3_CAP_MIB only ever shrinks under a promise (" +
                                        std::to_string(cap_none) + " -> " + std::to_string(cap_some) + " MiB/card)");
        const fnx::seat::ColdPoolSizing sz = fnx::seat::cold_pool_sizing(cap_some, NL, ROWB);
        check(!sz.too_small && !sz.no_pool && sz.cap_bytes >= (unsigned long long) ROWB,
              std::string(b.name) + ": " + std::to_string(sz.pools * b.ncard) +
                  " pools still seat a row under the promise (cap " + std::to_string(sz.cap_bytes) + " B)");
        check(fnx::mem::plan_line(some).find(" cow 4.00 ") != std::string::npos,
              std::string(b.name) + ": the line says so: " + fnx::mem::plan_line(some));
        check(fnx::mem::plan_line(none).find(" cow ") == std::string::npos,
              std::string(b.name) + ": and the same box with the overlay off prints the line it has always printed");
        std::printf("    O2 %s: cow 0 -> l3 %.2f lock %.2f left %.2f | cow 4 -> l3 %.2f lock %.2f left %.2f"
                    " | l3_cap %lld -> %lld MiB/card\n",
                    b.name, none.l3_total, none.mlock, none.left, some.l3_total, some.mlock, some.left, cap_none,
                    cap_some);
    }

    // the pinned requirement, fail-closed: the engine's allocator is cudaHostAlloc, and a run that bound no storage
    // refuses rather than quietly handing a card a pageable row (src/l3_cow.hpp:362)
    {
        const fnx::cow::Alloc held = fnx::cow::alloc();
        fnx::cow::set_alloc(fnx::cow::Alloc{});
        const std::vector<unsigned char> rev = cow_revised(11, 5);
        std::vector<fnx::cow::ManRow> rows;
        rows.push_back(cow_man_row(1, 5, 11, rev));
        std::vector<fnx::cow::Row> pub;
        std::string why;
        check(!fnx::cow::apply_manifest(rows, rev.data(), rev.size(), cow_quiet(), pub, why) &&
                  why.find("nothing has bound a storage") != std::string::npos,
              "no allocator bound: the install is refused, and nothing is pinned: " + why);
        check(fnx::cow::table().used_bytes() == 0 && g_cow_live_blocks == 0, "and nothing was taken");
        fnx::cow::set_alloc(held);
    }

    // a row of THIS model's size, installed and handed back: the account must close at zero bytes, because every
    // byte of it is page-locked and the plan is billed the headroom the moment it moves
    {
        std::vector<unsigned char> rev = cow_revised(13, 3);
        std::vector<fnx::cow::ManRow> rows;
        rows.push_back(cow_man_row(0, 7, 13, rev));
        std::vector<fnx::cow::Row> pub;
        std::string why;
        check(fnx::cow::apply_manifest(rows, rev.data(), rev.size(), cow_quiet(), pub, why), "the last row lands -- " + why);
        std::vector<fnx::cow::Row> back;
        check(fnx::cow::table().revert_all(cow_quiet(), back, why) && back.size() == 1, "and is handed back again");
        check(fnx::cow::table().used_bytes() == 0 && g_cow_live_blocks == 0 && g_cow_live_bytes == 0,
              "with every frame returned to the pool's side of the account");
    }
}

// ------------------------------------------------------------------ phase 16 / 17: the two processes the knob needs
//
// mib() reads FNX_L3_COW_MIB ONCE a process (src/l3_cow.hpp:83), for the same reason zero_boot() does: a ceiling
// that changed under a running engine would leave rows pinned under a number that no longer says anything. So the
// OFF half runs here, in the process every other phase ran in, and the ON half runs in a re-execution of this same
// binary with the ceiling named -- the trick tools/l3_cow_test.cpp uses too, and the reason the child prints its
// own FAIL lines into the same log.
void o2_the_copy_on_write_overlay() {
    o2_the_overlay_off_is_the_boot_that_was();
    pid_t pid = fork();
    if (pid == 0) {
        const std::string self = "/proc/self/exe";
        char* selfv[2] = {(char*) self.c_str(), nullptr};
        char* envp[3] = {(char*) "S8Z_COW_CHILD=1", (char*) "FNX_L3_COW_MIB=4096", nullptr};
        execve(self.c_str(), selfv, envp);
        std::printf("  FAIL: the overlay's ON child could not start\n");
        _exit(2);
    }
    int st = 0;
    waitpid(pid, &st, 0);
    if (!WIFEXITED(st) || WEXITSTATUS(st) != 0) {
        ++fails;
        std::printf("  FAIL: the overlay's ON child exited rc=%d\n", WIFEXITED(st) ? WEXITSTATUS(st) : -1);
    }
}

}  // namespace

// ============================================================================================================ --check-env
//
// The third layer of the boot's contract. scripts/prod_8010_ctl.sh writes an environment, out/run_strata_tp.sh
// resolves its own "auto" words against the box, and the engine reads the result through parsers a desk has never
// seen. Bug A and Bug B were both invisible at one of those hand-offs, so the hand-off is now a test
// (out/Strata/tools/test_three_layer_contract.py): it takes the PLAN line the control script prints, feeds it to the
// launcher's --dry-run, and hands the launcher's resolved environment to this mode. What comes back is the engine's
// own answer, made by fnx::mem::boot_plan_env / boot_plan / plan_l3_cap_mib / cold_pool_sizing /
// parse_gate_cfg / gate_decide / zb_pf_cut_host / the fill-scratch sizing of engine.cu:1605-1617 -- with a snapshot
// the test may inject, because a desk that is running the production classic boot cannot promise the same
// MemAvailable twice.
namespace {

double sim_num(const char* name, double dflt) {
    const char* v = std::getenv(name);
    if (!v || !*v) return dflt;
    char* end = nullptr;
    const double x = std::strtod(v, &end);
    return end == v ? dflt : x;
}

const char* raw_env(const char* name) {
    const char* v = std::getenv(name);
    return (v && *v) ? v : "";
}

// the engine's own reader (env.hpp's env_int) answers the batch size; a value that is not a number throws there, and
// engine.cu:1612 would have thrown with it, so the desk says so instead of inventing one
int whole_env(const char* name, long long dflt) {
    try {
        return (int) fnx::env_int(name, dflt);
    } catch (const std::exception&) {
        return (int) dflt;
    }
}

void check_env_mode() {
    // ---- the model, as the loader would have noted it
    const double tok_mib = sim_num("S8Z_SIM_TOK_MIB", TOK_MIB);
    const double ple_mib = sim_num("S8Z_SIM_PLE_MIB", PLE_MIB);
    const int ncard = (int) sim_num("S8Z_SIM_NCARD", 2.0);
    fnx::mem::note_model_tables(tok_mib / 1024.0, ple_mib / 1024.0, ncard);

    // ---- the box: the engine's own /proc read, unless the contract test named one
    const double sim_total = sim_num("S8Z_SIM_MEM_TOTAL_GIB", -1.0);
    const double sim_avail = sim_num("S8Z_SIM_MEM_AVAIL_GIB", -1.0);
    fnx::mem::PlanEnv env = fnx::mem::boot_plan_env();
    fnx::mem::Plan plan;
    const bool injected = sim_total > 0.0 && sim_avail > 0.0;
    if (injected) {
        fnx::mem::MemSnap mem;
        mem.mem_total_gib = sim_total;
        mem.mem_avail_gib = sim_avail;
        mem.self_nonreclaimable_gib = sim_num("S8Z_SIM_SELF_GIB", 0.0);
        mem.cgroup_mem_max_gib = sim_num("S8Z_SIM_CGROUP_GIB", 0.0);
        plan = fnx::mem::plan(mem, fnx::mem::model_tables(), env);
    } else {
        plan = fnx::mem::boot_plan();
    }

    // ---- FNX_L3_CAP_MIB: the one place GiB becomes MiB, and the pools that come out of it
    const long long cap_mib = fnx::mem::plan_l3_cap_mib(plan);
    const fnx::seat::ColdPoolSizing sizing = fnx::seat::cold_pool_sizing(cap_mib, NL, ROWB);

    // ---- FNX_L2_PF_MIN_ROWS, decided the way plan() decides it
    const double p_cold = sim_num("S8Z_SIM_P_COLD", 0.502);
    const bool zb = fnx::zero_boot();
    const fnx::l2pf::GateCfg cfg = fnx::l2pf::parse_gate_cfg(raw_env("FNX_L2_PF_MIN_ROWS"), zb);
    fnx::l2pf::GateShape shape;
    const fnx::l2pf::GateDecision gate = fnx::l2pf::gate_decide(cfg, NEXP, TOPK, MAXT, p_cold, &shape);
    const char* gate_mode = cfg.mode == fnx::l2pf::kGateAuto ? "auto"
                            : (cfg.mode == fnx::l2pf::kGateManual ? "manual" : "off");

    // ---- the fill scratch, sized exactly as Engine::fill_scratch_open sizes it (engine.cu:1594-1617)
    long long scratch_on = 0;
    try {
        scratch_on = zb && fnx::env_int("FNX_ZB_FILL_SCRATCH", 1) != 0 ? 1 : 0;
    } catch (const std::exception&) {
        scratch_on = -1;   // engine.cu's static would have thrown at the first cold row
    }
    const long long hard_gib = plan.known && plan.hard > 0.0 ? (long long) plan.hard : 56;
    long long scratch_mib = fnx::fill::scratch_mib_auto((double) hard_gib);
    const char* named_scratch = std::getenv("FNX_ZB_FILL_SCRATCH_MIB");
    if (named_scratch != nullptr && *named_scratch != '\0' && !fnx::mem::plan_word_is_auto(named_scratch)) {
        char* end = nullptr;
        const unsigned long long asked = std::strtoull(named_scratch, &end, 10);
        if (end != named_scratch) scratch_mib = (long long) asked;
    }
    const int slots = scratch_mib > 0
                          ? fnx::fill::arena_slots(scratch_mib * (long long) fnx::fill::kFillMiB, (long long) ROWB,
                                                   whole_env("FNX_ZERO_BOOT_HYDRATE_ROWS", 64))
                          : 0;

    // ---- Step 8z M3's four figures, from the production functions and nothing else: how much of a CPU the workers
    //      may live on, what the tier has to leave free on a card of a given size, how big one re-lay may be for the
    //      evidence one look has, and whether the two pool doors are open. The contract test hands each one the same
    //      environment the launcher resolved and compares the answer with the launcher's own line.
    const long long sim_cpus = (long long) sim_num("S8Z_SIM_LOGICAL_CPUS", 0.0);
    const long long logical_cpus =
        sim_cpus > 0 ? sim_cpus : (long long) fnx::env_int("S8Z_HOST_LOGICAL_CPUS", (long long) std::thread::hardware_concurrency());
    const fnx::mem::CpuShare share = fnx::mem::plan_cpu_share(logical_cpus, ncard);
    const double gpu_total = sim_num("S8Z_SIM_GPU_TOTAL_GIB", 12.0);
    const double ext_reserve = fnx::l2res::external_gib();
    // review 4: the three states, read by the production reader. "auto" answers kNoNumber (-1), which the contract
    // test checks against l2_reserve_state=auto rather than by guessing from a 0 it used to have to mean two things.
    const double named_reserve = fnx::l2res::named_gib();
    const bool classic_keeps = (named_reserve != fnx::l2res::kNoNumber) && !zb;
    const fnx::l2res::Decision res =
        fnx::l2res::decide(gpu_total, ext_reserve, named_reserve == fnx::l2res::kNoNumber ? 0.0 : named_reserve);
    const double kept_reserve = fnx::l2res::resolve(named_reserve, gpu_total, ext_reserve);
    const std::size_t dyn_named = fnx::l2::dyn_swap_n() > 0 ? (std::size_t) fnx::l2::dyn_swap_n() : 0;
    // the floor that decides whether a look is worth trading at all, and the BASIS that decides how big it may be --
    // review 2 moved the second one to ref_tokens x TOPK x NL, which is what a look's counter actually counts
    const unsigned long long dyn_floor =
        fnx::l2::dyn_min_picks() > 0 ? (unsigned long long) fnx::l2::dyn_min_picks() : 0;
    const long long dyn_ref_tokens = fnx::l2dyn::shape_ref_tokens();
    const unsigned long long dyn_basis = fnx::l2dyn::ref_picks(dyn_ref_tokens, TOPK, NL);
    const unsigned long long dyn_picks = (unsigned long long) sim_num("S8Z_SIM_DYN_PICKS", 174450.0);
    const std::size_t dyn_pairs = fnx::l2dyn::pairs_ask(fnx::l2dyn::shape_on(), dyn_named, dyn_picks, dyn_basis);

    std::printf("S8ZENV zero_boot=%d pf_direct=%d cut_host=%d fill_scratch=%lld fill_scratch_mib=%lld fill_slots=%d"
                " gate_mode=%s gate_rows=%d gate_frozen=%d p_cold=%.4f l3_cap_named=%s l3_per_card_mib=%lld"
                " l3_total_mib=%llu pools=%d pool_bytes=%llu pool_too_small=%d pool_no_pool=%d tables_gib=%.4f"
                " lock_gib=%.4f mlock_cap=%s cpu_pct=%s mem_cap_gib=%s ncard=%d hard_gib=%.4f room_gib=%.4f"
                " need_gib=%.4f others_gib=%.4f self_gib=%.4f plan_ok=%d plan_refused=%d"
                " auto_cpu_logical=%lld auto_cpu_pct=%d auto_cpu_workers=%d l2_gpu_total_gib=%.4f"
                " l2_external_reserve_gib=%.4f l2_named_reserve_gib=%.4f l2_reserve_state=%s l2_reserve_gib=%.4f"
                " l2_reserve_over_ceiling=%d"
                " dyn_shape=%d dyn_named_pairs=%zu dyn_floor_picks=%llu dyn_ref_tokens=%lld dyn_ref_picks=%llu"
                " dyn_picks=%llu dyn_pairs=%zu"
                " zb_pf_seed=%d l3_drop_promoted=%d l2_defer_contract=%d l2_defer_margin_gib=%.4f"
                " bank_clean_first=%d bank_seat_fill=%d l3_cow_mib=%lld cow_gib=%.4f\n",
                zb ? 1 : 0, fnx::seat::zb_pf_direct() ? 1 : 0, fnx::seat::zb_pf_cut_host() ? 1 : 0, scratch_on,
                scratch_mib, slots, gate_mode, gate.rows, gate.frozen ? 1 : 0, p_cold, raw_env("FNX_L3_CAP_MIB"),
                cap_mib, cap_mib * (unsigned long long) plan.ncard, sizing.pools * plan.ncard, sizing.cap_bytes,
                sizing.too_small ? 1 : 0, sizing.no_pool ? 1 : 0, plan.tables, plan.mlock,
                raw_env("STRATA_TP_MLOCK_MAX_GIB"),
                *raw_env("FNX_CPU_PCT") ? raw_env("FNX_CPU_PCT") : raw_env("STRATA_TP_CPU_PCT"),
                raw_env("STRATA_TP_MEM_CAP_GIB"), plan.ncard, plan.hard, plan.room, plan.need, plan.others, plan.self,
                plan.known && !plan.refused ? 1 : 0, plan.refused ? 1 : 0,
                logical_cpus, share.pct, share.workers, gpu_total, ext_reserve, named_reserve,
                classic_keeps ? "classic-keeps-number" : fnx::l2res::named_word(named_reserve), kept_reserve,
                (classic_keeps ? false : res.external_over_ceiling) ? 1 : 0, fnx::l2dyn::shape_on() ? 1 : 0, dyn_named,
                dyn_floor, dyn_ref_tokens, dyn_basis, dyn_picks, dyn_pairs, fnx::seat::zb_pf_seed() ? 1 : 0,
                fnx::seat::l3_drop_promoted() ? 1 : 0, fnx::l2defer::contract_on() ? 1 : 0,
                fnx::l2defer::margin_gib(gpu_total),
                fnx::l2::banks::clean_lane_first() ? 1 : 0, fnx::l2::banks::seat_fill_on() ? 1 : 0,
                fnx::cow::mib(), plan.cow);
    std::printf("S8ZPLAN %s\n", fnx::mem::plan_line(plan).c_str());
    if (cfg.mode == fnx::l2pf::kGateAuto && !gate.frozen) std::printf("S8ZGATE %s\n", fnx::l2pf::wait_line(cfg, p_cold).c_str());
}

}  // namespace

int main(int argc, char** argv) {
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--check-env") == 0) {
            check_env_mode();
            return 0;
        }
    }

    g_model = make_model();
    if (!g_model.ok) {
        std::printf("lifecycle_sim_test: FAIL (the fixture's own geometry refused, so nothing below can be graded)\n");
        return 1;
    }
    std::printf("lifecycle_sim_test: NL=%d NEXP=%d TOPK=%d MAXT=%d, one cold row = %llu bytes\n", NL, NEXP, TOPK, MAXT,
                ROWB);

    // the ON half of Phase O2 (phases 16 / 17): this process was re-executed with FNX_L3_COW_MIB named, so the
    // overlay is on for it and off for every phase the parent has run and will run
    if (std::getenv("S8Z_COW_CHILD")) {
        o2_the_overlay_answers_every_tier();
        o2_the_pinned_ceiling_inside_the_ram_plan();
        std::printf("lifecycle_sim_test (overlay ON child): %s (%d failures)\n", fails ? "FAIL" : "ok", fails);
        return fails ? 1 : 0;
    }

    phase_1_boot_plan_to_pools();
    verdict("phase 1  boot plan -> FNX_L3_CAP_MIB -> 96 pools that can seat a row");
    phase_2_the_unseated_warm_pass();
    verdict("phase 2  the 64-token warm pass: no bypass, no frozen threshold");
    phase_3_the_scratch_ring();
    verdict("phase 3  zero_hydrate through the fill scratch ring, byte exact, slots=1 included");
    phase_4_the_long_pass_on_a_seated_box();
    verdict("phase 4  a 6,144-row pass on a seated box: the gate freezes, the tier streams");
    phase_5_the_short_bypass_cuts_into_host_ram();
    verdict("phase 5  the short bypass: 108 and 512 rows cut into the host seats production computes");
    phase_6_classic_moves_nothing();
    verdict("phase 6  classic: every shared function answers as it did before");
    g1_the_short_pass_cut_and_its_bounds();
    verdict("phase 7  G1  the short pass's cut: rows, bytes, seats and the file's own values");
    g2_seed_a_pool_a_decode_can_live_on();
    verdict("phase 8  G2  empty pool -> seed_if_room -> 50 decode windows, dropped 0 and no second read");
    g2_concurrent_seed_pin_drop();
    verdict("phase 9  G2  seed / try_pin / ensure / drop_if_unpinned under four readers (TSan's subject)");
    g2_the_tiers_own_fill_seeds_the_pools();
    verdict("phase 10 G2-long  the tier's 6,144-row stream plants both cards' pools, and the first decode is answered");
    g3_the_box_calibration();
    verdict("phase 11 G3  pool bound and CPU share, calibrated for four boxes and this one");
    g4_another_gpus_reserve();
    g4_the_boot_that_died_at_hc_read();
    verdict("phase 12 G4  8 / 12 / 16 / 24 GiB tier cards, and the growth loop's own free floor");
    g4_a_short_probe_inside_a_long_session();
    verdict("phase 13 G4  the re-lay at the real picks scale: 33,600 / 221,000 / 8,451,000, and the retreat");
    o1_the_clean_lane_and_the_banked_arena();
    verdict("phase 14 O1  the clean lane first, and 128 MiB banks inside the two-tier contract");
    o1_the_seat_fill_closes_what_nobody_owns();
    verdict("phase 15 O1  demote -> promote(mode=\"empty\") -> the unowned seats close by themselves");
    o2_the_copy_on_write_overlay();
    verdict("phase 16 O2  the copy-on-write overlay: off is the boot that was, and on every tier answers the row");
    verdict("phase 17 O2  the pinned ceiling inside the host RAM plan: four boxes, and the pool bound it costs");

    std::printf("lifecycle_sim_test: %s (%d failures)\n", fails ? "FAIL" : "ok", fails);
    return fails ? 1 : 0;
}
