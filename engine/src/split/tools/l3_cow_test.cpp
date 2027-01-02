//  Step 8z Phase O2 (docs/step8z_generalized_tier_autotuning.md sec. 10): the L3 copy-on-write overlay, on the CPU
//  alone -- src/l3_cow.hpp's rules, src/expert_fill.hpp's supply, and src/l3_cow_pack.hpp's arithmetic, each one
//  called through the production header rather than re-enacted here.
//
//  Three processes, because FNX_L3_COW_MIB is read ONCE (a knob that changed under a running engine would leave rows
//  pinned under a ceiling that no longer says anything): main() re-executes this binary three times -- with the knob
//  unset (every run that has ever booted), with it at 1 MiB (the small fixture), and with it at 4 MiB (the
//  mother-ship child Phase O2-b added, whose rows are the model's own size). Each child prints and exits with its own
//  failure count; the parent adds them up.
//
//  The OFF child proves the empty case is really empty: no byte allocated, no seat touched, a refused install, and a
//  host RAM plan whose arithmetic did not move by one bit.
//
//  The ON child proves the four things the design promised:
//    1. nothing moves behind a demote's back -- an install with a bank lease out is refused, and the table is the
//       same table afterwards (src/l2_naturalize.hpp's Quiet, lease_zero included, is the same boundary the tier's
//       own seats move on);
//    2. a revision answers EVERY tier through one function -- expert_fill::fill_row and fill_row_split, which are what
//       the cold pool, the arena refill, the prompt stage and engine.cu's row read all call;
//    3. every shape of a bad manifest is refused with the reason, and a refusal changes nothing: a checksum that does
//       not match its bytes, a quantization type the card does not have, a row length the seat cannot hold, a blob
//       that does not end where the manifest says, a key nobody knows, and a ceiling that is full;
//    4. a revert hands back the ORIGINAL bytes and the ORIGINAL host pair, with no block left allocated -- the pair
//       being the point of the whole exercise, since cpu_host_gu / cpu_host_dn is what a card DMAs an L1 promotion
//       out of (src/moe.cuh:110-113).
//
//  A last section grades the packer: every type it bakes round-trips through the engine's own dequantizers
//  (strata/artifact/dequant.hpp) inside the bound the format allows, Q8_0 and Q4_0 come out byte for byte what the
//  engine's reference quantizers write, and a pass-through slice of a synthetic native tensor is byte for byte the
//  row expert_fill::fill_row cuts out of the same mapping.
#include <sys/wait.h>
#include <unistd.h>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "../src/l3_cow.hpp"
#include "../src/l3_cow_pack.hpp"
#include "strata/artifact/dequant.hpp"
#include "strata/quant/act.hpp"
#include "ref_quant.h"

#include <chrono>

static int fails = 0;
static void check(bool ok, const std::string& m) {
    if (!ok) {
        std::printf("FAIL: %s\n", m.c_str());
        ++fails;
    }
}

namespace {

// ------------------------------------------------------------------ the fixture: one (card, layer), five experts
//
// The same small synthetic model expert_fill_test.cpp grades: three mappings, this card's FF slice [32, 96) and down
// blocks [1, 3). Numbers are named by hand so a mismatch says which byte moved.
constexpr int kNexp = 5, kFF = 128, kRbGu = 7, kNout = 6, kTiBytes = 34;
constexpr int kFf0 = 32, kFf1 = 96, kB0 = 1, kB1 = 3;
constexpr int kHalf = (kFf1 - kFf0) * kRbGu;
constexpr size_t kSrcMatGu = (size_t) kFF * kRbGu;
constexpr size_t kSrcRowDn = (size_t) kFF / 32 * kTiBytes;
constexpr size_t kSrcMatDn = (size_t) kNout * kSrcRowDn;
constexpr size_t kRbDn = (size_t) (kB1 - kB0) * kTiBytes;
constexpr size_t kGs = 2 * (size_t) kHalf;
constexpr size_t kDs = (size_t) kNout * kRbDn;
constexpr size_t kRowBytes = kGs + kDs;
constexpr int kLayers = 2, kCards = 2;
// the ON child's ceiling, in MiB: one 800 KiB row (below) lands, lands AGAIN on the same seat, and a SECOND seat's
// worth of the same size cannot fit. A MiB is the finest grain the knob has, which is why the rows are sub-MiB.
constexpr long long kCowChildMib = 1;

uint8_t pat(size_t i, int salt) { return (uint8_t) ((i * 31u + (size_t) salt * 977u + 7u) & 0xFFu); }

// what a heap alloc/free pair owes the leak count: every block handed back
long long g_live_blocks = 0, g_live_bytes = 0;

// a header in front of every block, so a free() can tell the counter how much came back. The overlay's own contract
// is one block per row, which is exactly the claim the leak count grades -- and an engine's allocator of record
// (cudaHostAlloc) hands back the same one block per row, so the desk shape is not an accident.
constexpr std::size_t kHeapHead = 64;

void* heap_alloc(void* ctx, std::size_t n) {
    (void) ctx;
    void* raw = std::malloc(n + kHeapHead);
    if (!raw) return nullptr;
    *(std::size_t*) raw = n;
    ++g_live_blocks;
    g_live_bytes += (long long) n;
    return (char*) raw + kHeapHead;   // 64 past a malloc-aligned pointer is still malloc-aligned
}
void heap_free(void* ctx, void* p) {
    (void) ctx;
    if (!p) return;
    char* raw = (char*) p - kHeapHead;
    g_live_bytes -= (long long) *(const std::size_t*) raw;
    --g_live_blocks;
    std::free(raw);
}

struct Fixture {
    std::vector<uint8_t> g, u, d;
    std::vector<const char*> was_gu, was_dn;   // what each seat's host pair pointed at before anybody revised it
    fnx::expert_fill::RowGeo geo[kCards][kLayers];
};

Fixture make_fixture() {
    Fixture f;
    f.g.assign((size_t) kNexp * kSrcMatGu, 0);
    f.u.assign((size_t) kNexp * kSrcMatGu, 0);
    f.d.assign((size_t) kNexp * kSrcMatDn, 0);
    for (size_t i = 0; i < f.g.size(); ++i) f.g[i] = pat(i, 3);
    for (size_t i = 0; i < f.u.size(); ++i) f.u[i] = pat(i, 4);
    for (size_t i = 0; i < f.d.size(); ++i) f.d[i] = pat(i, 5);
    f.was_gu.assign((size_t) kLayers * kNexp, nullptr);
    f.was_dn.assign((size_t) kLayers * kNexp, nullptr);
    for (int l = 0; l < kLayers; ++l)
        for (int e = 0; e < kNexp; ++e) {
            const size_t i = (size_t) l * kNexp + (size_t) e;
            f.was_gu[i] = (const char*) (f.g.data() + (size_t) e * kSrcMatGu + (size_t) kFf0 * kRbGu);
            f.was_dn[i] = nullptr;   // a seat with no pair of its own yet: what a zero boot answers
        }
    for (int c = 0; c < kCards; ++c)
        for (int l = 0; l < kLayers; ++l) {
            fnx::expert_fill::RowGeo& rg = f.geo[c][l];
            rg.g = f.g.data();
            rg.u = f.u.data();
            rg.d = f.d.data();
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
            rg.g_end = f.g.data() + f.g.size();
            rg.u_end = f.u.data() + f.u.size();
            rg.d_end = f.d.data() + f.d.size();
            rg.ok = true;
        }
    return f;
}

// The card's own facts, in the shape src/l3_cow.hpp compares: the two halves, the seat's layout, the two types. The
// fixture's tensors are "type 1" for both halves, which is all agree() cares about -- it never interprets a type.
bool fixture_orig(void* ctx, int card, int layer, long long expert, fnx::cow::Facts& out, std::string& why) {
    (void) why;
    Fixture* f = (Fixture*) ctx;
    if (!f) return false;
    if (card < 0 || card >= kCards || layer < 0 || layer >= kLayers || expert < 0 || expert >= kNexp) return false;
    out = fnx::cow::Facts{};
    out.card = card;
    out.layer = layer;
    out.expert = expert;
    out.ncard = kCards;
    out.gu_bytes = kGs;
    out.dn_bytes = kDs;
    out.dn_off = kGs;
    out.slot_bytes = kRowBytes;
    out.gu_type = 1;
    out.dn_type = 1;
    return true;
}

bool fixture_prev(void* ctx, int card, int layer, long long expert, const void*& gu, const void*& dn) {
    (void) card;
    Fixture* f = (Fixture*) ctx;
    gu = dn = nullptr;
    if (!f || layer < 0 || layer >= kLayers || expert < 0 || expert >= kNexp) return false;
    const size_t i = (size_t) layer * kNexp + (size_t) expert;
    gu = f->was_gu[i];
    dn = f->was_dn[i];
    return true;
}

fnx::nat::Quiet boundary(bool lease_out = false, bool graph = true, bool synced = true, bool idle = true) {
    fnx::nat::Quiet q;
    q.stream_synced = synced;
    q.no_graph_inflight = graph;
    q.lease_zero = !lease_out;
    q.host_idle = idle;
    return q;
}

// one revised row's bytes: the same length as the file's row, every byte different from it
std::vector<uint8_t> revised_row(int salt) {
    std::vector<uint8_t> v(kRowBytes);
    for (size_t i = 0; i < v.size(); ++i) v[i] = (uint8_t) ((i * 17u + (size_t) salt * 4093u + 1u) & 0xFFu);
    return v;
}

fnx::cow::ManRow man_row(int card, int layer, long long expert, std::size_t gu_bytes, std::size_t dn_bytes,
                         const std::vector<uint8_t>& bytes) {
    fnx::cow::ManRow m;
    m.card = card;
    m.layer = layer;
    m.expert = expert;
    m.gu_type = 1;
    m.dn_type = 1;
    m.gu_bytes = gu_bytes;
    m.dn_bytes = dn_bytes;
    m.gu_crc = fnx::bank128::crc64_xz(bytes.data(), gu_bytes);
    m.dn_crc = fnx::bank128::crc64_xz(bytes.data() + gu_bytes, dn_bytes);
    return m;
}

// ------------------------------------------------------------------ 1. the plan's account (both children, it needs no knob)
//
// The rule src/tpopt/tp_opt.hpp promises: a promise takes part in `need`, comes off `left`, and shrinks what the pool
// and the tables may bid for -- and with the promise at 0.0 the arithmetic is the arithmetic every plan line in this
// tree has ever printed. Graded twice, because an AUTO budget answers a promise by taking back what it was about to
// spend: with the numbers named, the overlay's GiB is the only difference between the two plans and `left` moves by
// exactly it; with both auto, the honest claim is the one that still holds -- neither bidder grows, `left` never
// grows, and what the plan gives up is at most the promise itself.
void plan_account() {
    fnx::mem::MemSnap mem;
    mem.mem_total_gib = 56.0;
    mem.mem_avail_gib = 40.0;
    mem.self_nonreclaimable_gib = 1.0;
    mem.cgroup_mem_max_gib = 56.0;
    fnx::mem::ModelSnap mdl;
    mdl.tok_embd_gib = 0.32;
    mdl.ple_gib = 26.82;
    mdl.ncard = 2;

    // (a) the operator named both numbers: 20 GiB of tables (under the fixture's 27.14) and 4 GiB of pool per card
    fnx::mem::PlanEnv named;
    named.cap_gib = 56.0;
    named.mlock_gib = 20.0;
    named.l3_cap_mib = 4096.0;
    named.cow_gib = 0.0;
    const fnx::mem::Plan a = fnx::mem::plan(mem, mdl, named);
    check(a.known, "plan: the snapshots are readable");
    check(a.cow == 0.0, "plan: an unarm'd run carries no overlay promise");
    check(a.mlock == 20.0 && a.l3_total == 8.0, "plan: the named numbers are the named numbers");
    check(std::fabs(a.need - (a.mlock + a.l3_total + a.anon)) < 1e-9, "plan: off, need is still mlock + l3 + anon");
    check(std::fabs(a.left - (a.room - a.need)) < 1e-9, "plan: off, left is still room - need");
    check(fnx::mem::plan_line(a).find(" cow ") == std::string::npos, "plan: off, the line says nothing about an overlay");

    fnx::mem::PlanEnv four = named;
    four.cow_gib = 4.0;
    const fnx::mem::Plan b = fnx::mem::plan(mem, mdl, four);
    check(b.mlock == a.mlock && b.l3_total == a.l3_total, "plan: a named budget does not flinch at a promise");
    check(std::fabs(b.need - (a.need + 4.0)) < 1e-9, "plan: the promise is inside need");
    check(std::fabs(b.left - (a.left - 4.0)) < 1e-9, "plan: the promise comes straight off left");
    check(!b.refused, "plan: 4 GiB of overlay still boots inside 56 GiB: " + fnx::mem::plan_line(b));
    check(fnx::mem::plan_line(b).find(" cow 4.00 ") != std::string::npos, "plan: the line names the promise: " + fnx::mem::plan_line(b));

    // (b) both numbers auto -- the shape this box boots in
    fnx::mem::PlanEnv auto_off, auto_four;
    auto_off.cap_gib = 56.0;
    auto_four.cap_gib = 56.0;
    auto_four.cow_gib = 4.0;
    const fnx::mem::Plan x = fnx::mem::plan(mem, mdl, auto_off);
    const fnx::mem::Plan y = fnx::mem::plan(mem, mdl, auto_four);
    check(x.mlock_auto && x.l3_auto, "plan: with nothing named, both numbers are auto");
    check(y.mlock <= x.mlock + 1e-9, "plan: a promised GiB cannot grow the tables' lock");
    check(y.l3_total <= x.l3_total + 1e-9, "plan: a promised GiB cannot grow the pool");
    check(y.left <= x.left + 1e-9, "plan: a promised GiB cannot leave MORE room");
    check(std::fabs(y.need - (y.mlock + y.l3_total + y.anon + 4.0)) < 1e-9, "plan: the promise is inside need, auto too");
    check(y.left >= x.left - 4.0 - 1e-9, "plan: what an auto plan gives up is at most the promise itself");
    check(!y.refused, "plan: 4 GiB of overlay still boots inside an auto 56 GiB plan: " + fnx::mem::plan_line(y));

    // an answered "nothing promised" -- the value an off overlay notes -- must be exactly the unarm'd plan
    fnx::mem::note_cow_reserve(-3.0);
    check(fnx::mem::cow_reserve_gib() == 0.0, "plan: a negative reservation clamps to nothing");
    fnx::mem::note_cow_reserve(0.0);
    const fnx::mem::Plan c = fnx::mem::plan(mem, mdl, named);
    check(c.need == a.need && c.left == a.left && c.l3_total == a.l3_total && c.mlock == a.mlock,
          "plan: a zero reservation changes no number");
}

}  // namespace

// ------------------------------------------------------------------ the OFF child
static int case_off() {
    using namespace fnx;
    std::printf("CASE=off FNX_L3_COW_MIB=\"%s\"\n", std::getenv("FNX_L3_COW_MIB") ? std::getenv("FNX_L3_COW_MIB") : "");
    check(!cow::on(), "off: unset is off");
    check(cow::mib() == 0, "off: the ceiling is 0 MiB");
    check(cow::unclaimed_gib() == 0.0, "off: the plan is promised nothing");

    // the parse, which is not cached and can be asked directly
    bool bad = false;
    check(cow::parse_mib("512") == 512, "parse: a plain number reads as itself");
    check(cow::parse_mib("auto", &bad) == 0 && bad, "parse: `auto` is not a ceiling, and says so");
    check(cow::parse_mib("12x", &bad) == 0 && bad, "parse: junk after the number is refused, not truncated");
    check(cow::parse_mib("", &bad) == 0 && !bad, "parse: an empty value is the switch being off");
    check(cow::parse_mib("999999999") == cow::kCowMibCeiling, "parse: a ceiling is a ceiling");

    Fixture f = make_fixture();
    cow::set_alloc(fnx::cow::Alloc{});   // nobody bound a storage -- the default every run leaves
    cow::table().configure(kLayers, kCards, kNexp);
    cow::set_orig(fnx::cow::Orig{&fixture_orig, &f});
    cow::set_prev(fnx::cow::Prev{&fixture_prev, &f});

    // bind() off: the geometry does not even learn the handle exists
    for (int c = 0; c < kCards; ++c)
        for (int l = 0; l < kLayers; ++l) {
            check(!cow::bind(f.geo[c][l], c, l), "off: bind() refuses and says nothing happened");
            check(f.geo[c][l].cow == nullptr, "off: the geometry keeps no overlay handle");
        }

    // every row answers from the file, before and after a refused install
    std::vector<std::vector<uint8_t>> before((size_t) kNexp);
    for (int e = 0; e < kNexp; ++e) {
        before[(size_t) e].assign(kRowBytes, 0);
        check(fnx::expert_fill::fill_row(f.geo[0][1], e, (char*) before[(size_t) e].data()),
              "off: fill_row answers expert rows without an overlay");
    }
    const std::vector<uint8_t> rev = revised_row(11);
    std::string why;
    fnx::cow::Facts facts;
    std::string fw;
    check(fixture_orig(&f, 0, 1, 2, facts, fw), "off: the fixture can describe its own row");
    facts.gu_crc = fnx::bank128::crc64_xz(rev.data(), kGs);
    facts.dn_crc = fnx::bank128::crc64_xz(rev.data() + kGs, kDs);
    check(!cow::table().install(facts, facts, rev.data(), rev.data() + kGs, boundary(), why),
          "off: an install is refused -- " + why);
    check(why.find("FNX_L3_COW_MIB is 0") != std::string::npos, "off: the reason names the knob: " + why);
    check(cow::table().used_bytes() == 0, "off: not one byte was pinned");
    check(g_live_blocks == 0 && g_live_bytes == 0, "off: not one block was allocated");
    for (int e = 0; e < kNexp; ++e) {
        std::vector<uint8_t> after(kRowBytes, 0);
        check(fnx::expert_fill::fill_row(f.geo[0][1], e, (char*) after.data()), "off: fill_row still answers");
        check(after == before[(size_t) e], "off: every row is byte for byte the row the file answers");
    }
    std::vector<fnx::cow::Row> nothing;
    check(!cow::table().revert_all(boundary(), nothing, why),
          "off: reverting nothing is a refusal, not a crash");

    plan_account();
    std::printf("OFF fails=%d live_blocks=%lld\n", fails, g_live_blocks);
    return fails;
}

// ------------------------------------------------------------------ the ON child
static int case_on() {
    using namespace fnx;
    std::printf("CASE=on FNX_L3_COW_MIB=\"%s\"\n", std::getenv("FNX_L3_COW_MIB"));
    check(cow::on() && cow::mib() == kCowChildMib, "on: the ceiling is what the child asked for");
    check(cow::unclaimed_gib() > 0.0, "on: the whole ceiling is unclaimed at the start");

    Fixture f = make_fixture();
    cow::Alloc a;
    a.alloc = &heap_alloc;
    a.free = &heap_free;
    a.ctx = nullptr;
    a.kind = "heap (desk)";
    cow::set_alloc(a);
    cow::table().configure(kLayers, kCards, kNexp);
    cow::set_orig(fnx::cow::Orig{&fixture_orig, &f});
    cow::set_prev(fnx::cow::Prev{&fixture_prev, &f});
    cow::note_plan();
    check(std::fabs(fnx::mem::cow_reserve_gib() - cow::unclaimed_gib()) < 1e-12, "on: the plan is told the headroom");
    // production arms a geometry where the layer is loaded (src/model.cpp's row_geo_of_tensors,
    // src/l2_banks.cu's file_geo()); this fixture has no loader, so the same stores happen once, here
    for (int c = 0; c < kCards; ++c)
        for (int l = 0; l < kLayers; ++l) check(cow::bind(f.geo[c][l], c, l), "on: every geometry is armed");

    const int kCard = 0, kLayer = 1, kExpert = 2;
    const std::vector<uint8_t> rev = revised_row(11);
    auto blob_of = [&](const std::vector<std::vector<uint8_t>>& rows) -> std::vector<uint8_t> {
        std::vector<uint8_t> blob;
        for (const auto& r : rows) blob.insert(blob.end(), r.begin(), r.end());
        return blob;
    };
    std::vector<fnx::cow::ManRow> rows;
    rows.push_back(man_row(kCard, kLayer, kExpert, kGs, kDs, rev));
    std::vector<uint8_t> blob = blob_of({rev});

    // ---- 1. a bank lease out is not a quiet boundary
    {
        std::vector<fnx::cow::Row> published;
        std::string why;
        check(!cow::apply_manifest(rows, blob.data(), blob.size(), boundary(/*lease_out=*/true), published, why),
              "lease: an install during a demote is refused");
        check(why.find("bank is leased out") != std::string::npos, "lease: the reason names the lease: " + why);
        check(cow::table().used_bytes() == 0 && g_live_blocks == 0, "lease: nothing was taken");
        // and the OTHER three conditions are refused too, each by name
        std::string w2;
        check(!cow::apply_manifest(rows, blob.data(), blob.size(), boundary(false, false), published, w2) &&
                  w2.find("CUDA graph") != std::string::npos,
              "lease: a graph in flight is refused by name: " + w2);
        check(!cow::apply_manifest(rows, blob.data(), blob.size(), boundary(false, true, false), published, w2) &&
                  w2.find("stream is still copying") != std::string::npos,
              "lease: an un-synced stream is refused by name: " + w2);
        check(!cow::apply_manifest(rows, blob.data(), blob.size(), boundary(false, true, true, false), published, w2) &&
                  w2.find("decode worker") != std::string::npos, "lease: a busy decode worker is refused by name: " + w2);
    }

    // ---- 2. lease back to zero (promote mode=empty): the install lands, and every tier sees it
    {
        std::vector<fnx::cow::Row> published;
        std::string why;
        check(cow::apply_manifest(rows, blob.data(), blob.size(), boundary(), published, why),
              "install: " + why);
        check(published.size() == 1 && published[0].holds_host_pair, "install: one row published, remembering its pair");
        check(published[0].was_gu == f.was_gu[(size_t) kLayer * kNexp + kExpert], "install: the pair remembered is the seat's own");
        check(cow::table().used_bytes() == kRowBytes, "install: the row's bytes are standing");
        check(g_live_blocks == 1, "install: exactly one block");
        cow::note_plan();
        check(cow::unclaimed_gib() < (double) cow::mib() / 1024.0, "install: the headroom shrank by the row");

        // bind the fixture's geometries and ask the row -- the revised expert, and one nobody revised
        check(cow::bind(f.geo[kCard][kLayer], kCard, kLayer), "install: bind() arms the geometry");
        std::vector<uint8_t> got(kRowBytes, 0);
        check(fnx::expert_fill::fill_row(f.geo[kCard][kLayer], kExpert, (char*) got.data()), "install: fill_row answers");
        check(got == rev, "install: the cold pool's road returns the revised bytes");
        std::vector<uint8_t> gu(kGs, 0), dn(kDs, 0);
        check(fnx::expert_fill::fill_row_split(f.geo[kCard][kLayer], kExpert, (char*) gu.data(), (char*) dn.data()),
              "install: fill_row_split answers");
        check(std::memcmp(gu.data(), rev.data(), kGs) == 0 && std::memcmp(dn.data(), rev.data() + kGs, kDs) == 0,
              "install: the prompt stage's road returns the same two halves");
        std::vector<uint8_t> other(kRowBytes, 0);
        check(fnx::expert_fill::fill_row(f.geo[kCard][kLayer], 3, (char*) other.data()), "install: a neighbour answers");
        check(other == (([&]() {
                  std::vector<uint8_t> v(kRowBytes, 0);
                  fnx::expert_fill::RowGeo bare = f.geo[kCard][kLayer];
                  bare.cow = nullptr;
                  check(fnx::expert_fill::fill_row(bare, 3, (char*) v.data()), "install: the bare geometry answers too");
                  return v;
              })()),
              "install: an expert nobody revised is byte for byte the file's row");
        // the other card, same layer and expert: a revision is per card, and must not leak sideways
        std::vector<uint8_t> other_card(kRowBytes, 0);
        check(cow::bind(f.geo[1 - kCard][kLayer], 1 - kCard, kLayer), "install: the other card's geometry arms");
        check(fnx::expert_fill::fill_row(f.geo[1 - kCard][kLayer], kExpert, (char*) other_card.data()),
              "install: the other card answers its own row");
        check(other_card != rev, "install: the other card's half of the row was NOT revised");
    }

    // ---- 3. every bad manifest is a refusal that changed nothing
    {
        const std::size_t standing = cow::table().used_bytes();
        const long long live_before = g_live_blocks;
        auto refused = [&](const std::vector<fnx::cow::ManRow>& r, const std::vector<uint8_t>& b, const char* what,
                           const std::string& expect) {
            std::vector<fnx::cow::Row> pub;
            std::string why;
            const bool ok = cow::apply_manifest(r, b.data(), b.size(), boundary(), pub, why);
            check(!ok, std::string("refuse: ") + what + " was accepted");
            check(expect.empty() || why.find(expect) != std::string::npos,
                  std::string("refuse: ") + what + " reason: " + why);
            check(cow::table().used_bytes() == standing, std::string("refuse: ") + what + " moved a seat");
            check(g_live_blocks == live_before, std::string("refuse: ") + what + " leaked a staged block");
        };
        std::vector<uint8_t> corrupt = rev;
        corrupt[40] = (uint8_t) (corrupt[40] ^ 0xFFu);
        refused(rows, corrupt, "a payload whose checksum is not the one promised", "checksum");
        std::vector<fnx::cow::ManRow> wrong_type = rows;
        wrong_type[0].gu_type = 2;
        refused(wrong_type, blob, "a quantization type the card does not have", "quantization type");
        std::vector<fnx::cow::ManRow> wrong_len = rows;
        wrong_len[0].dn_bytes = kDs + 1;
        refused(wrong_len, blob, "a row length the seat cannot hold", "bytes");
        std::vector<fnx::cow::ManRow> wrong_card = rows;
        wrong_card[0].card = kCards + 3;
        refused(wrong_card, blob, "a card this tier does not have", "cannot describe this row");
        std::vector<fnx::cow::ManRow> wrong_layer = rows;
        wrong_layer[0].layer = kLayers + 1;
        refused(wrong_layer, blob, "a layer this model does not have", "cannot describe this row");
        std::vector<fnx::cow::ManRow> ok_rows = rows;
        refused(ok_rows, std::vector<uint8_t>(blob.begin(), blob.end() - 7), "a blob short of its manifest",
                "runs past the bytes");
        std::vector<uint8_t> longer = blob;
        longer.insert(longer.end(), 7, 0);
        refused(ok_rows, longer, "a blob longer than its manifest", "the manifest fills");
        // the same seat named twice in one manifest: not "last one wins", a refusal
        std::vector<fnx::cow::ManRow> twice = rows;
        twice.push_back(rows[0]);
        refused(twice, blob_of({rev, rev}), "the same seat named twice in one manifest", "names this seat twice");
        // an unknown key, straight through the parser
        std::string text = cow::manifest_text(rows) + "card=0 layer=1 expert=2 gu_type=1 dn_type=1 gu_bytes=1"
                                                        " dn_bytes=1 gu_crc=1 dn_crc=1 wat=3\n";
        std::vector<fnx::cow::ManRow> parsed;
        std::string pwhy;
        check(!cow::parse_manifest(text, parsed, &pwhy), "refuse: an unknown manifest key is refused");
        check(pwhy.find("does not know") != std::string::npos, "refuse: the unknown key names itself: " + pwhy);
        std::string no_magic = "card=0 layer=1 expert=2 gu_type=1 dn_type=1 gu_bytes=1 dn_bytes=1 gu_crc=1 dn_crc=1\n";
        check(!cow::parse_manifest(no_magic, parsed, &pwhy) && pwhy.find("version line") != std::string::npos,
              "refuse: a manifest with no version line is refused");
        // the ceiling, three questions: an 800 KiB row lands; the SAME seat revised again costs no fresh room,
        // because the frames the incumbent held come back in the same breath; and a SECOND seat of the same size
        // cannot fit under 1 MiB. The middle one is the accounting this header got wrong on its first run --
        // a re-bake billed the ceiling for frames it had just taken back, and a row that is already revised could
        // never be revised again.
        const std::size_t big_half = 400u * 1024u;
        const std::size_t big_row = 2 * big_half;
        std::vector<uint8_t> bigrow(2 * big_half, 0xABu);
        fnx::cow::Facts bigf;
        std::string bfw;
        check(fixture_orig(&f, 0, 0, 0, bigf, bfw), "ceiling: the fixture answers its own facts");
        bigf.gu_bytes = big_half;
        bigf.dn_bytes = big_half;
        bigf.dn_off = big_half;
        bigf.slot_bytes = 2 * big_half;
        bigf.gu_crc = fnx::bank128::crc64_xz(bigrow.data(), big_half);
        bigf.dn_crc = fnx::bank128::crc64_xz(bigrow.data() + big_half, big_half);
        std::string cwhy;
        check(cow::table().install(bigf, bigf, bigrow.data(), bigrow.data() + big_half, boundary(), cwhy),
              "ceiling: the first large row lands -- " + cwhy);
        check(cow::table().used_bytes() == standing + big_row && g_live_blocks == live_before + 1,
              "ceiling: the first large row took exactly its own room");
        check(cow::table().install(bigf, bigf, bigrow.data(), bigrow.data() + big_half, boundary(), cwhy),
              "ceiling: a second one replaces it in place -- " + cwhy);
        check(cow::table().used_bytes() == standing + big_row && g_live_blocks == live_before + 1,
              "ceiling: replacing a revision cost neither room nor a block it did not give back");
        std::vector<uint8_t> hugerow(2 * big_half, 0xCDu);
        fnx::cow::Facts hugef = bigf;
        hugef.layer = 1;
        hugef.expert = 1;
        hugef.gu_crc = fnx::bank128::crc64_xz(hugerow.data(), big_half);
        hugef.dn_crc = fnx::bank128::crc64_xz(hugerow.data() + big_half, big_half);
        check(!cow::table().install(hugef, hugef, hugerow.data(), hugerow.data() + big_half, boundary(), cwhy) &&
                  cwhy.find("ceiling") != std::string::npos,
              "ceiling: a third row would pass the ceiling, and is refused: " + cwhy);
        std::vector<fnx::cow::Row> back;
        std::string rwhy;
        check(cow::table().revert_all(boundary(), back, rwhy) && back.size() == 2, "ceiling: both seats handed back");
        check(cow::table().used_bytes() == 0 && g_live_blocks == 0, "ceiling: every block came back");
    }

    // ---- 4. install, revert, and the original comes home (bytes AND pointers)
    {
        std::vector<fnx::cow::Row> published;
        std::string why;
        check(cow::apply_manifest(rows, blob.data(), blob.size(), boundary(), published, why), "again: installed -- " + why);
        std::vector<uint8_t> got(kRowBytes, 0);
        check(fnx::expert_fill::fill_row(f.geo[kCard][kLayer], kExpert, (char*) got.data()) && got == rev,
              "again: the revised bytes answer");
        const size_t i = (size_t) kLayer * kNexp + kExpert;
        check(published[0].was_gu == f.was_gu[i] && published[0].was_dn == f.was_dn[i],
              "again: the pair the row covers is the seat's own pair");
        fnx::cow::Row back;
        check(cow::table().revert(kCard, kLayer, kExpert, boundary(), back, why), "revert: " + why);
        check(back.was_gu == f.was_gu[i] && back.was_dn == f.was_dn[i], "revert: the pair handed back is the original");
        check(cow::table().used_bytes() == 0 && g_live_blocks == 0, "revert: no block left standing -- the leak count");
        check(!cow::table().revert(kCard, kLayer, kExpert, boundary(), back, why) &&
                  why.find("no revision stands") != std::string::npos,
              "revert: a second revert is a refusal with a reason: " + why);
        check(fnx::expert_fill::fill_row(f.geo[kCard][kLayer], kExpert, (char*) got.data()), "revert: the row answers again");
        fnx::expert_fill::RowGeo bare = f.geo[kCard][kLayer];
        bare.cow = nullptr;
        std::vector<uint8_t> file_row(kRowBytes, 0);
        check(fnx::expert_fill::fill_row(bare, kExpert, (char*) file_row.data()), "revert: the bare geometry answers");
        check(got == file_row, "revert: the seat is byte for byte the model's own row again");
    }

    // ---- 5. the two files off disk, applied as one change (the contract with tools/split_l3_cow_pack)
    {
        const int kPackedCard = 1, kPackedLayer = 0;
        const std::vector<uint8_t> r0 = revised_row(21), r1 = revised_row(22);
        std::vector<fnx::cow::ManRow> two;
        two.push_back(man_row(kPackedCard, kPackedLayer, 1, kGs, kDs, r0));
        two.push_back(man_row(kPackedCard, kPackedLayer, 3, kGs, kDs, r1));
        const std::string man_path = "/tmp/l3_cow_test_" + std::to_string((long) getpid()) + ".manifest";
        const std::string blob_path = "/tmp/l3_cow_test_" + std::to_string((long) getpid()) + ".blob";
        {
            std::FILE* mf = std::fopen(man_path.c_str(), "wb");
            std::FILE* bf = std::fopen(blob_path.c_str(), "wb");
            const std::string text = cow::manifest_text(two);
            std::fwrite(text.data(), 1, text.size(), mf);
            std::fclose(mf);
            const std::vector<uint8_t> both = blob_of({r0, r1});
            std::fwrite(both.data(), 1, both.size(), bf);
            std::fclose(bf);
        }
        std::vector<fnx::cow::Row> published;
        std::string why;
        check(cow::load_and_apply(man_path, blob_path, boundary(), published, why), "files: " + why);
        check(published.size() == 2 && cow::table().used_bytes() == 2 * kRowBytes, "files: both rows standing");
        std::vector<uint8_t> got(kRowBytes, 0);
        check(fnx::expert_fill::fill_row(f.geo[kPackedCard][kPackedLayer], 1, (char*) got.data()) && got == r0,
              "files: the first row answers");
        std::vector<uint8_t> got2(kRowBytes, 0);
        check(fnx::expert_fill::fill_row(f.geo[kPackedCard][kPackedLayer], 3, (char*) got2.data()) && got2 == r1,
              "files: the second row answers");
        // one bad checksum in the SECOND row must unmake the first: one manifest, one change
        std::vector<fnx::cow::Row> back;
        check(cow::table().revert_all(boundary(), back, why) && back.size() == 2, "files: handed back");
        std::vector<uint8_t> broken = blob_of({r0, r1});
        broken[kRowBytes + 5] ^= 0xFFu;
        std::FILE* bf2 = std::fopen(blob_path.c_str(), "wb");
        std::fwrite(broken.data(), 1, broken.size(), bf2);
        std::fclose(bf2);
        check(!cow::load_and_apply(man_path, blob_path, boundary(), published, why), "files: a broken row refuses the pair");
        check(cow::table().used_bytes() == 0 && g_live_blocks == 0, "files: and the table is exactly as it was");
        std::remove(man_path.c_str());
        std::remove(blob_path.c_str());
    }

    // ---- 6. the packer: float32 in, this engine's native bytes out, read back by this engine's own dequantizers
    {
        // widths this tree really has, shrunk: a gate row of 128 values, an FF dimension of 256 rows the cards split,
        // 96 down rows. A revised row carries ONE card's slice of the FF dimension, so the slice graded here is
        // [128, 192) -- whole 32-value blocks at both ends, which is the rule src/expert_fill.hpp slices by.
        const long long kGuIn = 128, kFfW = 256, kDnOut = 96;
        const int kFf0 = 128, kFf1 = 192;
        auto wave = [](size_t i) {
            return 1.7f * std::sin((float) i * 0.35f) + 0.31f * std::cos((float) i * 1.13f) + 0.07f * (float) (i % 13);
        };
        std::vector<float> gate((size_t) kFfW * kGuIn), up((size_t) kFfW * kGuIn), down((size_t) kDnOut * kFfW);
        for (size_t i = 0; i < gate.size(); ++i) gate[i] = wave(i);
        for (size_t i = 0; i < up.size(); ++i) up[i] = wave(i + 7919);
        for (size_t i = 0; i < down.size(); ++i) down[i] = wave(i + 104729);
        // a silent expert: one whole 64-value run of exact zeros at the head of the sliced card's first gate row. The
        // packer promises a zero block decodes to zero, so a scale of 0 that came back with noise lands here.
        for (size_t i = 0; i < 64; ++i) gate[(size_t) kFf0 * kGuIn + i] = 0.0f;

        // one native block back to floats, through the decoder the ENGINE ships (strata/artifact/dequant.hpp), plus
        // that block's own scale and the widest error it carries against the float32 the packer was handed
        auto grade_block = [](int type, const std::uint8_t* blk, const float* want, double* err, double* scale) {
            float buf[64];
            double d = 0.0;
            int n = 32;
            switch (type) {
                case 0: n = 1; for (int i = 0; i < n; ++i) buf[i] = ((const float*) blk)[i]; break;
                case 8: strata::dequantize_q8_0(blk, buf); d = strata::fp16_to_fp32(strata::read_u16(blk)); break;
                case 2: strata::dequantize_q4_0(blk, buf); d = strata::fp16_to_fp32(strata::read_u16(blk)); break;
                case 20: strata::dequantize_iq4_nl(blk, buf); d = strata::fp16_to_fp32(strata::read_u16(blk)); break;
                case 42: n = 64; strata::dequantize_q2_0(blk, buf); d = strata::fp16_to_fp32(strata::read_u16(blk)); break;
                default: *err = 1e30; *scale = 0.0; return;
            }
            double w = 0.0;
            for (int i = 0; i < n; ++i) {
                const double e = std::fabs((double) buf[i] - (double) want[i]);
                if (e > w) w = e;
            }
            *err = w;
            *scale = std::fabs(d);
        };
        // the same, for a whole run of blocks: the worst ABSOLUTE error and the worst error in units of the block's
        // own scale. A zero scale is graded by its absolute error, which is how a silent expert is caught.
        auto grade_span = [&](int type, const std::uint8_t* got, const float* want, size_t n_values, double* ratio,
                              double* abs_err) {
            const fnx::cowpack::TypeFacts* tf = fnx::cowpack::type_facts(type);
            *ratio = 0.0;
            *abs_err = 0.0;
            if (!tf || !n_values) return;
            const size_t nblk = n_values / (size_t) tf->block;
            for (size_t b = 0; b < nblk; ++b) {
                double e = 0.0, d = 0.0;
                grade_block(type, got + b * (size_t) tf->bytes, want + b * (size_t) tf->block, &e, &d);
                if (e > *abs_err) *abs_err = e;
                const double r = d > 0.0 ? e / d : e;
                if (r > *ratio) *ratio = r;
            }
        };
        // what the engine's OWN reference encoder writes for the same span, so a byte-exact type is graded against
        // the shipped encoder rather than against a description of it
        auto ref_encode = [&](int type, const float* src, size_t n_values, std::uint8_t* dst) {
            if (type == 8) strata::quant::quantize_q8_0_ref(src, dst, (std::int64_t) n_values);
            else if (type == 2) strata::quant::quantize_q4_0_ref(src, dst, (std::int64_t) n_values);
            else std::memcpy(dst, src, n_values * sizeof(float));
        };

        // the bound each format can carry, derived rather than fitted. Every type stores its scale as fp16, so a
        // code q is decoded with a scale off by at most 2^-11 of itself: the error a block can hold is the step of
        // its own grid, times (1 + |q|max * 2^-11).
        //   F32    the values themselves: no step, no error
        //   Q8_0   act_ref.cpp:33 d = amax/127, int8 codes -> step |d|, |q|max 127 -> 0.5 * (1 + 127*2^-11) = 0.562
        //   Q4_0   act_ref.cpp:139 d = max/-8, codes 0..15 read as d*(q-8): when the block's extreme value is the
        //          NEGATIVE one, the positive end reaches only 0.875*amax and clamps there, so the worst error is
        //          0.125*amax = 1.0*|d| (measured 0.902 on one dataset and 0.604 on another, never above)
        //   IQ4_NL the packer's own bound: half the widest gap of the sixteen codebook values (l3_cow_pack.hpp:196)
        //          = 12 * |d|, plus the fp16 scale (127*2^-11) -> 12.07
        //   Q2_0   the packer's scale rule guarantees -d <= min and max <= 2d over the grid {-d, 0, d, 2d}, so
        //          nearest is inside |d|/2, plus the fp16 scale (2*2^-11) -> 0.501
        struct Grade {
            int gu_type, dn_type;
            const char* name;
            double gu_bound, dn_bound;
            bool byte_exact;
        };
        const Grade grades[] = {
            {0, 8, "F32 gate over Q8_0 down", 0.0, 0.6, true},
            {8, 8, "Q8_0", 0.6, 0.6, true},
            {2, 2, "Q4_0", 1.0, 1.0, true},
            {20, 20, "IQ4_NL", 12.5, 12.5, false},
            {42, 20, "Q2_0 gate over IQ4_NL down", 0.55, 12.5, false},
        };
        const size_t rows = (size_t) (kFf1 - kFf0);
        for (const Grade& gr : grades) {
            fnx::cowpack::Geom g;
            g.gu_in = kGuIn;
            g.ff_width = kFfW;
            g.dn_out = kDnOut;
            g.ff0 = kFf0;
            g.ff1 = kFf1;
            g.gu_type = gr.gu_type;
            g.dn_type = gr.dn_type;
            g.experts = 8;
            g.n_cards = 2;
            fnx::cowpack::Sizes sz;
            std::string swhy;
            check(fnx::cowpack::row_sizes(g, sz, &swhy), std::string("pack ") + gr.name + ": the shape was read -- " + swhy);
            fnx::cowpack::RowOut out;
            std::string pwhy;
            check(fnx::cowpack::pack_row(g, false, gate.data(), up.data(), down.data(), out, pwhy),
                  std::string("pack ") + gr.name + ": " + pwhy);
            check(out.gu.size() == sz.gs && out.dn.size() == sz.ds && sz.gs && sz.ds,
                  std::string("pack ") + gr.name + ": the row is the size the shape promised");

            double rg = 0.0, ag = 0.0, rr = 0.0, ar = 0.0, rd = 0.0, ad = 0.0;
            for (size_t i = 0; i < rows; ++i) {
                double r = 0.0, e = 0.0;
                grade_span(gr.gu_type, out.gu.data() + i * sz.gu_row_bytes, gate.data() + (kFf0 + (long long) i) * kGuIn,
                           (size_t) kGuIn, &r, &e);
                if (r > rg) rg = r;
                if (e > ag) ag = e;
                grade_span(gr.gu_type, out.gu.data() + sz.gs / 2 + i * sz.gu_row_bytes,
                           up.data() + (kFf0 + (long long) i) * kGuIn, (size_t) kGuIn, &r, &e);
                if (r > rr) rr = r;
                if (e > ar) ar = e;
            }
            for (size_t o = 0; o < (size_t) kDnOut; ++o) {
                double r = 0.0, e = 0.0;
                grade_span(gr.dn_type, out.dn.data() + o * sz.rb_dn, down.data() + o * (size_t) kFfW + kFf0,
                           (size_t) (kFf1 - kFf0), &r, &e);
                if (r > rd) rd = r;
                if (e > ad) ad = e;
            }
            const std::string tag = std::string("pack ") + gr.name;
            const fnx::cowpack::TypeFacts* guf = fnx::cowpack::type_facts(gr.gu_type);
            const fnx::cowpack::TypeFacts* dnf = fnx::cowpack::type_facts(gr.dn_type);
            check(guf && dnf, tag + ": both types are ones the packer knows");
            check(rg <= gr.gu_bound + 1e-9, tag + ": gate decodes outside the bound the format allows: " +
                                               std::to_string(rg) + " |d| (worst absolute " + std::to_string(ag) + ")");
            check(rr <= gr.gu_bound + 1e-9, tag + ": up decodes outside the bound: " + std::to_string(rr) +
                                                " |d| (worst absolute " + std::to_string(ar) + ")");
            check(rd <= gr.dn_bound + 1e-9, tag + ": down decodes outside the bound: " + std::to_string(rd) +
                                                " |d| (worst absolute " + std::to_string(ad) + ")");

            if (gr.byte_exact) {
                std::vector<std::uint8_t> ref(sz.gu_row_bytes, 0);
                bool same_gu = true, same_dn = true;
                for (size_t i = 0; i < rows && same_gu; ++i) {
                    ref_encode(gr.gu_type, gate.data() + (kFf0 + (long long) i) * kGuIn, (size_t) kGuIn, ref.data());
                    if (std::memcmp(ref.data(), out.gu.data() + i * sz.gu_row_bytes, sz.gu_row_bytes) != 0) same_gu = false;
                }
                const size_t dn_blocks = (size_t) (kFf1 - kFf0) / 32;
                std::vector<std::uint8_t> dref(dn_blocks * (size_t) dnf->bytes, 0);
                for (size_t o = 0; o < (size_t) kDnOut && same_dn; ++o) {
                    ref_encode(gr.dn_type, down.data() + o * (size_t) kFfW + kFf0, (size_t) (kFf1 - kFf0), dref.data());
                    if (std::memcmp(dref.data(), out.dn.data() + o * sz.rb_dn, sz.rb_dn) != 0) same_dn = false;
                }
                check(same_gu, tag + ": a byte-exact type is NOT what the engine's own reference encoder writes");
                check(same_dn, tag + ": the down half is NOT what the engine's own reference encoder writes");
            }

            // the pass-through: the same matrices already in these types' blocks must come back byte for byte what
            // the baker wrote, because that is the claim an external distiller leans on when it lifts an expert out
            // of another GGUF without touching it
            const std::size_t dn_mat_row = (size_t) (kFfW / 32) * (size_t) dnf->bytes;
            std::vector<std::uint8_t> ngate((size_t) kFfW * sz.gu_row_bytes), nup(ngate.size()),
                ndown((size_t) kDnOut * dn_mat_row);
            bool baked = true;
            for (size_t r = 0; r < (size_t) kFfW && baked; ++r) {
                if (!fnx::cowpack::bake_span(gr.gu_type, gate.data() + r * kGuIn, (size_t) kGuIn,
                                            ngate.data() + r * sz.gu_row_bytes, &pwhy)) baked = false;
                if (!fnx::cowpack::bake_span(gr.gu_type, up.data() + r * kGuIn, (size_t) kGuIn,
                                            nup.data() + r * sz.gu_row_bytes, &pwhy)) baked = false;
            }
            for (size_t o = 0; o < (size_t) kDnOut && baked; ++o)
                for (size_t b = 0; b < (size_t) (kFfW / 32) && baked; ++b)
                    if (!fnx::cowpack::bake_span(gr.dn_type, down.data() + o * kFfW + b * 32, 32,
                                                 ndown.data() + o * dn_mat_row + b * (size_t) dnf->bytes, &pwhy))
                        baked = false;
            check(baked, tag + ": the whole matrices would not bake -- " + pwhy);
            fnx::cowpack::RowOut thru;
            check(fnx::cowpack::pack_row(g, true, ngate.data(), nup.data(), ndown.data(), thru, pwhy),
                  tag + ": pass-through -- " + pwhy);
            check(thru.gu == out.gu && thru.dn == out.dn,
                  tag + ": a pass-through slice is not the bytes the baker wrote, so a lifted expert would land wrong");
            check(thru.gu_crc == out.gu_crc && thru.dn_crc == out.dn_crc, tag + ": and the manifest would say so");
            std::printf("PACK %s: gu_type=%d dn_type=%d gs=%zu ds=%zu | worst gu %.6g (%.4f|d|) up %.6g (%.4f|d|)"
                        " dn %.6g (%.4f|d|)\n",
                        gr.name, gr.gu_type, gr.dn_type, sz.gs, sz.ds, ag, rg, ar, rr, ad, rd);
        }

        // F32 cannot be a DOWN type: src/expert_fill.hpp cuts a down row by 32-value blocks, and an F32 "block" is one
        // value, so no card's slice of it can be named. The packer says so instead of inventing a padding rule.
        {
            fnx::cowpack::Geom g;
            g.gu_in = kGuIn;
            g.ff_width = kFfW;
            g.dn_out = kDnOut;
            g.ff0 = kFf0;
            g.ff1 = kFf1;
            g.gu_type = 0;
            g.dn_type = 0;
            g.experts = 8;
            g.n_cards = 2;
            fnx::cowpack::RowOut out;
            std::string w;
            check(!fnx::cowpack::pack_row(g, false, gate.data(), up.data(), down.data(), out, w) &&
                      w.find("not cut by 32-value blocks") != std::string::npos,
                  "pack F32 down: refused by name, not re-cut: " + w);
        }
    }

    // the leak count, in both units: the overlay's promise is that a revert leaves no frame behind, and an overlay
    // that lost a block would say so with used_bytes() == 0 and a heap that disagrees
    check(g_live_blocks == 0 && g_live_bytes == 0, "leak: every block and every byte came back");
    plan_account();
    std::printf("ON fails=%d live_blocks=%lld live_bytes=%lld\n", fails, g_live_blocks, g_live_bytes);
    return fails;
}


// ------------------------------------------------------------------ the mother-ship child (Phase O2-b)
//
// Everything above is small and named by hand, which is what makes a wrong byte pointable. It is not the model. The
// mother ship's routed experts are gu_in 2560 / n_ff 640 / dn_out 2560 over 512 experts and 48 layers, and the types
// each layer really carries are in strata_env/Strata-data/packs/iq3_s/native_experts.txt: gate|up is IQ2_S in 20
// layers, IQ3_XXS in 17, IQ3_S in 10 and IQ4_XS in 1, while down is IQ4_NL in 39 layers and Q2_0 in 9. That file's own
// per-layer byte counts are the arithmetic this child must answer -- (IQ3_XXS, IQ4_NL) 1,254,400 + 921,600 =
// 2,176,000, (IQ2_S, IQ4_NL) 1,049,600 + 921,600 = 1,971,200, (IQ3_S, IQ4_NL) 1,408,000 + 921,600 = 2,329,600 --
// because those are the bytes this card's loader cut out of the GGUF: a packer that priced a row differently would be
// refused by agree(), not fitted to it.
//
// What the small fixture cannot say is the thing Phase O3 leans on: that a real expert of a real shape survives the
// whole road. So this child packs ONE expert of that shape for BOTH TP=2 cards (six float32 matrices, 4,915,200
// values), writes the two rows exactly the way tools/l3_cow_pack.py writes them, applies them through the same loader
// the HTTP door calls, reads them back through expert_fill::fill_row and fill_row_split, and decodes them twice -- the
// packer's own decode_span and engine/metal/src/ref_quant.cpp's ref::dequant (ggml-quants.c transcribed at 3cf03257),
// which must agree bit for bit. An encoder graded only against its own decoder is how a wrong super-codebook reads as
// a plausible expert: the 2026-12-24 IQ4_XS-read-as-IQ4_NL damage (src/engine.cu:3590) is that failure mode, with six
// months of mileage on it.
//
// The weights are drawn at the scale a SwiGLU matrix really has (sigma 0.02), the same draw the O2-b probe graded; a
// heavy-tailed draw costs IQ2_S about 0.09 of cosine and that is reported in the phase report rather than asserted here.
namespace {

constexpr long long kMsChildMib = 4;   // both cards' rows of any pair below fit under this ceiling
constexpr long long kMsGuIn = 2560, kMsFfW = 640, kMsDnOut = 2560;
constexpr int kMsCards = 2, kMsNexp = 1, kMsLayer = 0;
constexpr int kMsRows = (int) (kMsFfW / kMsCards);   // 320 gate rows a card: whole 32-value blocks on both halves

struct Acc {
    double dot = 0, na = 0, nb = 0, se = 0;
    long long nan = 0, n = 0;
    void add(const float* want, const float* got, size_t k) {
        for (size_t i = 0; i < k; ++i) {
            if (!std::isfinite(got[i])) ++nan;
            dot += (double) want[i] * got[i];
            na += (double) want[i] * want[i];
            nb += (double) got[i] * got[i];
            const double e = (double) want[i] - (double) got[i];
            se += e * e;
        }
        n += (long long) k;
    }
    double cos_() const { return (na > 0 && nb > 0) ? dot / (std::sqrt(na) * std::sqrt(nb)) : 0.0; }
    double rel_() const { return (na > 0 && n > 0) ? std::sqrt(se / (double) n) / std::sqrt(na / (double) n) : 0.0; }
};

// deterministic normal draws, no <random>: the same seed answers the same weights under -O0, ASan and TSan
std::vector<float> ms_floats(size_t n, uint64_t seed, double scale) {
    std::vector<float> v(n, 0.0f);
    uint64_t s = seed * 0x9E3779B97F4A7C15ull + 1;
    auto rnd = [&]() { s ^= s << 13; s ^= s >> 7; s ^= s << 17; return (double) s / 18446744073709551616.0; };
    for (size_t i = 0; i < n; ++i) {
        double u1 = rnd();
        if (u1 < 1e-9) u1 = 1e-9;
        const double u2 = rnd();
        v[i] = (float) (scale * std::sqrt(-2.0 * std::log(u1)) * std::cos(2.0 * 3.14159265358979323846 * u2));
    }
    return v;
}

fnx::cowpack::Geom ms_geom(int card, int gu_type, int dn_type) {
    fnx::cowpack::Geom g;
    g.gu_in = kMsGuIn;
    g.ff_width = kMsFfW;
    g.dn_out = kMsDnOut;
    g.ff0 = (int) ((long long) card * kMsRows);
    g.ff1 = (int) ((long long) (card + 1) * kMsRows);
    g.gu_type = gu_type;
    g.dn_type = dn_type;
    g.experts = kMsNexp;
    g.n_cards = kMsCards;
    return g;
}

// One expert of the mother ship's own tensors, as a loaded layer would hold them: three mappings of native blocks
// (valid blocks, so the ORIGINAL row decodes into weights too -- a revert that handed back garbage would show), this
// card's RowGeo, and the pair each seat would be promoted from. The float32 the packer eats is NOT here: it is the
// distiller's side, drawn per pair below.
struct MsFixture {
    std::vector<uint8_t> g, u, d;
    std::vector<const char*> was_gu, was_dn;
    fnx::expert_fill::RowGeo geo[kMsCards];
    int gu_type = 18, dn_type = 20;
    size_t gu_row_bytes = 0, rb_dn = 0, gs = 0, ds = 0, row_bytes = 0;
    size_t src_mat_gu = 0, src_row_dn = 0, src_mat_dn = 0;
};

bool ms_orig(void* ctx, int card, int layer, long long expert, fnx::cow::Facts& out, std::string& why) {
    (void) why;
    MsFixture* f = (MsFixture*) ctx;
    if (!f || card < 0 || card >= kMsCards || layer != kMsLayer || expert < 0 || expert >= kMsNexp) return false;
    out = fnx::cow::Facts{};
    out.card = card;
    out.layer = layer;
    out.expert = expert;
    out.ncard = kMsCards;
    out.gu_bytes = f->gs;
    out.dn_bytes = f->ds;
    out.dn_off = f->gs;
    out.slot_bytes = f->row_bytes;
    out.gu_type = f->gu_type;
    out.dn_type = f->dn_type;
    return true;
}

bool ms_prev(void* ctx, int card, int layer, long long expert, const void*& gu, const void*& dn) {
    (void) layer;
    (void) expert;
    MsFixture* f = (MsFixture*) ctx;
    gu = dn = nullptr;
    if (!f || card < 0 || card >= kMsCards) return false;
    // gate|up already has a page-locked home (cpu_host_gu); down does not, which is what a zero boot answers
    gu = f->was_gu[(size_t) card];
    dn = f->was_dn[(size_t) card];
    return true;
}

MsFixture make_ms_fixture(int gu_type, int dn_type) {
    MsFixture f;
    f.gu_type = gu_type;
    f.dn_type = dn_type;
    fnx::cowpack::Sizes sz;
    std::string why;
    check(fnx::cowpack::row_sizes(ms_geom(0, gu_type, dn_type), sz, &why), "mship: a card's row was sized -- " + why);
    f.gu_row_bytes = sz.gu_row_bytes;
    f.gs = sz.gs;
    f.rb_dn = sz.rb_dn;
    f.ds = sz.ds;
    f.row_bytes = sz.gs + sz.ds;
    f.src_mat_gu = (size_t) kMsFfW * f.gu_row_bytes;
    f.src_row_dn = (size_t) (kMsFfW / 32) * (size_t) fnx::cowpack::type_facts(dn_type)->bytes;
    f.src_mat_dn = (size_t) kMsDnOut * f.src_row_dn;
    f.g.assign(f.src_mat_gu, 0);
    f.u.assign(f.src_mat_gu, 0);
    f.d.assign(f.src_mat_dn, 0);
    ref::random_blocks(gu_type, f.g.data(), (int) kMsFfW, (int) kMsGuIn, 91u + (uint64_t) gu_type * 3, 0.02f);
    ref::random_blocks(gu_type, f.u.data(), (int) kMsFfW, (int) kMsGuIn, 1991u + (uint64_t) gu_type * 5, 0.02f);
    ref::random_blocks(dn_type, f.d.data(), (int) kMsDnOut, (int) kMsFfW, 7717u + (uint64_t) dn_type * 7, 0.02f);
    for (int c = 0; c < kMsCards; ++c) {
        const long long ff0 = (long long) c * kMsRows;
        fnx::expert_fill::RowGeo& rg = f.geo[c];
        rg.g = f.g.data();
        rg.u = f.u.data();
        rg.d = f.d.data();
        rg.src_mat_gu = f.src_mat_gu;
        rg.row_off = (size_t) ff0 * f.gu_row_bytes;
        rg.half = (size_t) kMsRows * f.gu_row_bytes;
        rg.gs = f.gs;
        rg.src_mat_dn = f.src_mat_dn;
        rg.src_row_dn = f.src_row_dn;
        rg.blk_off = (size_t) (ff0 / 32) * (size_t) fnx::cowpack::type_facts(dn_type)->bytes;
        rg.rb_dn = f.rb_dn;
        rg.ds = f.ds;
        rg.n_out = kMsDnOut;
        rg.nexp = kMsNexp;
        rg.g_end = f.g.data() + f.g.size();
        rg.u_end = f.u.data() + f.u.size();
        rg.d_end = f.d.data() + f.d.size();
        rg.ok = true;
        f.was_gu.push_back((const char*) f.g.data() + rg.row_off);
        f.was_dn.push_back(nullptr);
    }
    return f;
}

// one card's manifest line, built from the bytes the packer wrote rather than from what was hoped for
fnx::cow::ManRow ms_man_row(int card, const fnx::cowpack::RowOut& r, size_t gs, size_t ds, int gu_type, int dn_type) {
    fnx::cow::ManRow m;
    m.card = card;
    m.layer = kMsLayer;
    m.expert = 0;
    m.gu_type = gu_type;
    m.dn_type = dn_type;
    m.gu_bytes = gs;
    m.dn_bytes = ds;
    m.gu_crc = fnx::bank128::crc64_xz(r.gu.data(), gs);
    m.dn_crc = fnx::bank128::crc64_xz(r.dn.data(), ds);
    return m;
}

// The native-experts ledger (strata_env/Strata-data/packs/iq3_s/native_experts.txt, "strata native experts v3",
// 48 layer lines, n_expert 512, total 50,292,326,400) names the pair each layer really is and the bytes ONE expert of
// it holds: 0 18 20 -> 2,176,000, 1 22 42 -> 1,510,400, 2..4 22 20 -> 1,971,200, 45 21 20 -> 2,329,600,
// 47 23 20 -> 2,662,400. Counting the same file's lines is how the shape of Phase O3's work got sized: gate|up is
// IQ2_S in 20 layers, IQ3_XXS in 17, IQ3_S in 10 and IQ4_XS in 1, and down is IQ4_NL in 39 and Q2_0 in 9. The packer
// prices a full expert from the same two type facts, so this is where a wrong block table would show up as a number
// the shipped ledger does not have -- before a byte of a fork is baked.
void ms_ledger_bytes(void) {
    struct Line {
        int layer, gu_type, dn_type;
        size_t blob_bytes;    // one expert, whole FF width, exactly as the ledger prints it
        size_t card_gu, card_dn;   // and what ONE TP=2 card's row of it holds
    };
    const Line lines[] = {
        {0, 18, 20, 2176000, 627200, 460800},   {1, 22, 42, 1510400, 524800, 460800},
        {2, 22, 20, 1971200, 524800, 460800},   {45, 21, 20, 2329600, 704000, 460800},
        {47, 23, 20, 2662400, 870400, 460800},
    };
    for (const Line& l : lines) {
        const fnx::cowpack::Geom g = ms_geom(0, l.gu_type, l.dn_type);
        const fnx::cowpack::TypeFacts* gu = fnx::cowpack::type_facts(l.gu_type);
        const fnx::cowpack::TypeFacts* dn = fnx::cowpack::type_facts(l.dn_type);
        check(gu && dn, "mship ledger: the ledger names a type the packer has no block for");
        if (!gu || !dn) continue;
        // gate | up: two matrices of ff_width rows of gu_in values. down: dn_out rows of ff_width values.
        const size_t full_gu = 2 * (size_t) kMsFfW * (size_t) gu->bytes * ((size_t) kMsGuIn / (size_t) gu->block);
        const size_t full_dn = (size_t) kMsDnOut * ((size_t) kMsFfW / (size_t) dn->block) * (size_t) dn->bytes;
        check(full_gu + full_dn == l.blob_bytes,
              "mship ledger layer " + std::to_string(l.layer) + ": a " + gu->name + "+" + dn->name + " expert prices " +
                  std::to_string(full_gu + full_dn) + " and the ledger says " + std::to_string(l.blob_bytes));
        fnx::cowpack::Sizes sz;
        std::string why;
        const bool sized = fnx::cowpack::row_sizes(g, sz, &why);
        if (dn->block == 32) {
            check(sized && sz.gs == l.card_gu && sz.ds == l.card_dn,
                  std::string("mship ledger layer ") + std::to_string(l.layer) + ": one card's row is " +
                      std::to_string(sz.gs) + "+" + std::to_string(sz.ds) + " and the tier needs " +
                      std::to_string(l.card_gu) + "+" + std::to_string(l.card_dn) + " -- " + why);
        } else {
            check(!sized && why.find("not cut by 32-value blocks") != std::string::npos,
                  std::string("mship ledger layer ") + std::to_string(l.layer) + ": a Q2_0 down has no card's slice"
                  " yet: " + why);
        }
    }
    std::printf("MSHIP ledger: 5 of 48 layer lines priced (18+20 2176000 / 22+42 1510400 / 22+20 1971200 / "
                "21+20 2329600 / 23+20 2662400); 4 card rows named, the Q2_0 one refused by name\n");
}

// one pair of the mother ship's five real combinations, both cards, end to end
void ms_round_trip(const char* name, int gu_type, int dn_type, double gu_floor, double dn_floor, double& ms_out) {
    using namespace fnx;
    MsFixture f = make_ms_fixture(gu_type, dn_type);
    cow::set_orig(cow::Orig{&ms_orig, &f});
    cow::set_prev(cow::Prev{&ms_prev, &f});
    for (int c = 0; c < kMsCards; ++c) check(cow::bind(f.geo[c], c, kMsLayer), "mship: bind() armed this card's geometry");

    // the distiller's float32: gate / up are ff_width rows of gu_in values, down is dn_out rows of ff_width. The two
    // cards' slices tile one matrix, so a slice cut wrong shows up as a card that decodes half a weight.
    const size_t kMatGu = (size_t) kMsFfW * (size_t) kMsGuIn;
    const size_t kMatDn = (size_t) kMsDnOut * (size_t) kMsFfW;
    std::vector<float> gate = ms_floats(kMatGu, 2027u + (uint64_t) gu_type * 31, 0.02);
    std::vector<float> up = ms_floats(kMatGu, 6007u + (uint64_t) gu_type * 17, 0.02);
    std::vector<float> down = ms_floats(kMatDn, 991u + (uint64_t) dn_type * 13, 0.02);

    // ---- pack one expert for both cards, and time it: this is the budget an online distillation cycle spends
    std::vector<fnx::cowpack::RowOut> packed(kMsCards);
    double ms = 0.0;
    for (int c = 0; c < kMsCards; ++c) {
        std::string why;
        const auto t0 = std::chrono::steady_clock::now();
        const bool ok = cowpack::pack_row(ms_geom(c, gu_type, dn_type), false, gate.data(), up.data(), down.data(),
                                          packed[(size_t) c], why);
        ms += (double) std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - t0).count() /
              1000.0;
        check(ok, std::string("mship ") + name + ": card " + std::to_string(c) + " packed -- " + why);
        if (!ok) return;
    }
    ms_out = ms;

    for (int c = 0; c < kMsCards; ++c) {
        check(packed[(size_t) c].gu.size() == f.gs && packed[(size_t) c].dn.size() == f.ds &&
                  f.gs + f.ds == f.row_bytes,
              std::string("mship ") + name + ": card " + std::to_string(c) + "'s row is the size the shape promised");
    }

    // ---- the two halves of every row, decoded twice: the packer's own decoder and the engine's independent one
    std::vector<float> mine((size_t) kMsRows * (size_t) kMsGuIn, 0.0f), want((size_t) kMsRows * (size_t) kMsGuIn, 0.0f);
    std::vector<float> dnmine((size_t) kMsDnOut * (size_t) kMsRows, 0.0f), dnmine2((size_t) kMsDnOut * (size_t) kMsRows, 0.0f);
    Acc ag, ad;
    int bit_diff_blocks = 0;
    const size_t vals_gu_row = (size_t) kMsGuIn;
    for (int c = 0; c < kMsCards; ++c) {
        const fnx::cowpack::RowOut& r = packed[(size_t) c];
        const long long ff0 = (long long) c * kMsRows;
        std::string why;
        for (int half = 0; half < 2; ++half) {
            const uint8_t* bytes = r.gu.data() + (half ? f.gs / 2 : 0);
            const float* src = (half ? up.data() : gate.data()) + (size_t) ff0 * (size_t) kMsGuIn;
            if (!cowpack::decode_span(gu_type, bytes, (size_t) kMsRows * vals_gu_row, mine.data(), &why)) {
                check(false, std::string("mship ") + name + ": decode_span refused the gate|up half -- " + why);
                return;
            }
            ref::dequant(gu_type, bytes, want.data(), (size_t) kMsRows * vals_gu_row);
            const size_t gu_blk = (size_t) cowpack::type_facts(gu_type)->block;      // VALUES in one block
            for (size_t b = 0; b < (size_t) kMsRows * vals_gu_row / gu_blk; ++b)
                if (std::memcmp(want.data() + b * gu_blk, mine.data() + b * gu_blk, gu_blk * sizeof(float)) != 0)
                    ++bit_diff_blocks;
            ag.add(src, mine.data(), (size_t) kMsRows * vals_gu_row);
        }
        if (!cowpack::decode_span(dn_type, r.dn.data(), (size_t) kMsDnOut * (size_t) kMsRows, dnmine.data(), &why)) {
            check(false, std::string("mship ") + name + ": decode_span refused the down half -- " + why);
            return;
        }
        ref::dequant(dn_type, r.dn.data(), dnmine2.data(), (size_t) kMsDnOut * (size_t) kMsRows);
        const size_t dn_vals_row = (size_t) kMsRows;
        const size_t dn_blk = (size_t) cowpack::type_facts(dn_type)->block;
        for (size_t b = 0; b < (size_t) kMsDnOut * dn_vals_row / dn_blk; ++b)
            if (std::memcmp(dnmine.data() + b * dn_blk, dnmine2.data() + b * dn_blk, dn_blk * sizeof(float)) != 0)
                ++bit_diff_blocks;
        for (size_t o = 0; o < (size_t) kMsDnOut; ++o)
            ad.add(down.data() + o * (size_t) kMsFfW + ff0, dnmine.data() + o * dn_vals_row, dn_vals_row);
    }
    check(bit_diff_blocks == 0, std::string("mship ") + name + ": the packer's decoder and the engine's independent one"
                                            " disagree on " + std::to_string(bit_diff_blocks) + " blocks");
    check(ag.nan == 0 && ad.nan == 0, std::string("mship ") + name + ": a decoded weight is not a number (" +
                                          std::to_string(ag.nan + ad.nan) + ")");
    check(ag.cos_() >= gu_floor, std::string("mship ") + name + ": gate|up rebuilt at cos " + std::to_string(ag.cos_()) +
                                     ", under the " + std::to_string(gu_floor) + " the type owes");
    check(ad.cos_() >= dn_floor, std::string("mship ") + name + ": down rebuilt at cos " + std::to_string(ad.cos_()) +
                                     ", under the " + std::to_string(dn_floor) + " the type owes");

    // ---- the two rows through the production door, as the two files tools/l3_cow_pack.py writes
    std::vector<cow::ManRow> rows;
    std::vector<uint8_t> blob;
    for (int c = 0; c < kMsCards; ++c) {
        rows.push_back(ms_man_row(c, packed[(size_t) c], f.gs, f.ds, gu_type, dn_type));
        blob.insert(blob.end(), packed[(size_t) c].gu.begin(), packed[(size_t) c].gu.end());
        blob.insert(blob.end(), packed[(size_t) c].dn.begin(), packed[(size_t) c].dn.end());
    }
    std::string safe = name;
    for (char& ch : safe)
        if (!((ch >= 'a' && ch <= 'z') || (ch >= 'A' && ch <= 'Z') || (ch >= '0' && ch <= '9') || ch == '_' ||
              ch == '-'))
            ch = '_';
    const std::string tag = std::to_string((long) getpid()) + "_" + safe;
    const std::string man_path = "/tmp/l3_cow_mship_" + tag + ".manifest";
    const std::string blob_path = "/tmp/l3_cow_mship_" + tag + ".blob";
    {
        std::FILE* mf = std::fopen(man_path.c_str(), "wb");
        std::FILE* bf = std::fopen(blob_path.c_str(), "wb");
        const std::string text = cow::manifest_text(rows);
        std::fwrite(text.data(), 1, text.size(), mf);
        std::fclose(mf);
        std::fwrite(blob.data(), 1, blob.size(), bf);
        std::fclose(bf);
    }

    // a demote's lease out is not a quiet boundary, at mother-ship sizes either
    {
        std::vector<cow::Row> pub;
        std::string why;
        check(!cow::apply_manifest(rows, blob.data(), blob.size(), boundary(/*lease_out=*/true), pub, why) &&
                  why.find("bank is leased out") != std::string::npos,
              std::string("mship ") + name + ": a lease out still refuses: " + why);
        check(cow::table().used_bytes() == 0 && g_live_blocks == 0, "mship: the refusal took nothing");
    }

    std::vector<cow::Row> published;
    std::string why;
    check(cow::load_and_apply(man_path, blob_path, boundary(), published, why), std::string("mship ") + name + ": the"
            " two files applied -- " + why);
    check(published.size() == (size_t) kMsCards && cow::table().used_bytes() == (size_t) kMsCards * f.row_bytes,
          std::string("mship ") + name + ": both cards' rows are standing");
    check(g_live_blocks == (long long) kMsCards, "mship: one block per row, no more");
    for (int c = 0; c < kMsCards; ++c) {
        check(published[(size_t) c].holds_host_pair &&
                  published[(size_t) c].was_gu == f.was_gu[(size_t) c] && published[(size_t) c].was_dn == nullptr,
              std::string("mship ") + name + ": card " + std::to_string(c) + " remembers the pair an L1 promotion"
              " would hand back");
        // the seat's own bytes are where the promotion DMA starts: look() must answer with the packed row
        const cow::Row* seat = cow::table().look(c, kMsLayer, 0);
        check(seat && std::memcmp(seat->gu, packed[(size_t) c].gu.data(), f.gs) == 0 &&
                  std::memcmp(seat->dn, packed[(size_t) c].dn.data(), f.ds) == 0,
              std::string("mship ") + name + ": card " + std::to_string(c) + "'s seat points at the revised bytes");
    }
    cow::note_plan();
    const double expect_headroom =
        (double) cow::mib() / 1024.0 - (double) cow::table().used_bytes() / (1024.0 * 1024.0 * 1024.0);
    check(std::fabs(cow::unclaimed_gib() - expect_headroom) < 1e-12 &&
              cow::unclaimed_gib() < (double) cow::mib() / 1024.0,
          "mship: the plan's headroom took the rows off");

    // ---- and every tier reads them through the one function that supplies a row
    for (int c = 0; c < kMsCards; ++c) {
        std::vector<uint8_t> got(f.row_bytes, 0);
        check(expert_fill::fill_row(f.geo[c], 0, (char*) got.data()), "mship: fill_row answers the revised seat");
        check(std::memcmp(got.data(), packed[(size_t) c].gu.data(), f.gs) == 0 &&
                  std::memcmp(got.data() + f.gs, packed[(size_t) c].dn.data(), f.ds) == 0,
              std::string("mship ") + name + ": card " + std::to_string(c) + "'s cold-pool road returns the revised row");
        std::vector<uint8_t> gu(f.gs, 0), dn(f.ds, 0);
        check(expert_fill::fill_row_split(f.geo[c], 0, (char*) gu.data(), (char*) dn.data()),
              "mship: fill_row_split answers");
        check(gu == packed[(size_t) c].gu && dn == packed[(size_t) c].dn,
              std::string("mship ") + name + ": the prompt stage's road returns the same two halves");
    }

    // ---- revert: the ORIGINAL bytes and the ORIGINAL pair, with no frame left standing
    std::vector<cow::Row> back;
    check(cow::table().revert_all(boundary(), back, why) && back.size() == (size_t) kMsCards,
          std::string("mship ") + name + ": both revisions handed back -- " + why);
    for (size_t k = 0; k < back.size(); ++k)
        check(back[k].was_gu == f.was_gu[(size_t) back[k].f.card] && back[k].was_dn == nullptr,
              "mship: the pair handed back is the seat's own original");
    check(cow::table().used_bytes() == 0 && g_live_blocks == 0 && g_live_bytes == 0,
          "mship: revert left no block and no byte -- the leak count");
    for (int c = 0; c < kMsCards; ++c) {
        std::vector<uint8_t> got(f.row_bytes, 0);
        check(expert_fill::fill_row(f.geo[c], 0, (char*) got.data()), "mship: the seat answers again after a revert");
        fnx::expert_fill::RowGeo bare = f.geo[c];
        bare.cow = nullptr;
        std::vector<uint8_t> file_row(f.row_bytes, 0);
        check(expert_fill::fill_row(bare, 0, (char*) file_row.data()), "mship: the bare geometry answers");
        check(got == file_row, std::string("mship ") + name + ": card " + std::to_string(c) +
                                   " is byte for byte the model's own row again");
    }
    std::remove(man_path.c_str());
    std::remove(blob_path.c_str());

    std::printf("MSHIP %-16s gu=%-8s dn=%-8s one card's row %zu+%zu=%zu bytes | cos gu %.6f (rel %.5f) dn %.6f"
                " (rel %.5f) | oracle bit_diff_blocks=0 nan=0 | one expert both cards %.1f ms\n",
                name, cowpack::type_facts(gu_type)->name, cowpack::type_facts(dn_type)->name, f.gs, f.ds, f.row_bytes,
                ag.cos_(), ag.rel_(), ad.cos_(), ad.rel_(), ms);
}

// the ninth layer's down type: Q2_0 blocks at 64 values, and src/expert_fill.hpp:187 cuts a down row by 32-value
// blocks, so no card's slice of it can be named. Phase O3-A must know this is a refusal and not a bug in its packer:
// the SPAN still round-trips, only the per-card row has no rule yet.
void ms_q2_0_span(void) {
    using namespace fnx;
    const size_t n = (size_t) kMsDnOut * (size_t) kMsFfW;      // one mother-ship down matrix, 640 wide
    std::vector<float> x = ms_floats(n, 4242u, 0.02);
    const cowpack::TypeFacts* tf = cowpack::type_facts(42);
    std::vector<uint8_t> blk(tf->bytes * (n / tf->block));
    std::string why;
    check(cowpack::bake_span(42, x.data(), n, blk.data(), &why), "mship Q2_0: the span baked -- " + why);
    std::vector<float> mine(n, 0.0f), oracle(n, 0.0f);
    check(cowpack::decode_span(42, blk.data(), n, mine.data(), &why), "mship Q2_0: decode_span read it -- " + why);
    ref::dequant(42, blk.data(), oracle.data(), n);
    int diff = 0;
    for (size_t b = 0; b < n / (size_t) tf->block; ++b)
        if (std::memcmp(oracle.data() + b * (size_t) tf->block, mine.data() + b * (size_t) tf->block,
                        (size_t) tf->block * sizeof(float)) != 0)
            ++diff;
    Acc a;
    a.add(x.data(), mine.data(), n);
    check(diff == 0, "mship Q2_0: the two decoders disagree on " + std::to_string(diff) + " blocks");
    check(a.nan == 0 && a.cos_() >= 0.80, "mship Q2_0: rebuilt at cos " + std::to_string(a.cos_()));
    for (int gu : {22, 18}) {
        const cowpack::Geom g = ms_geom(0, gu, 42);
        cowpack::Sizes sz;
        std::string rwhy;
        check(!cowpack::row_sizes(g, sz, &rwhy) && rwhy.find("not cut by 32-value blocks") != std::string::npos,
              std::string("mship Q2_0: a ") + cowpack::type_facts(gu)->name + " gate with a Q2_0 down is refused by"
              " name, not re-cut: " + rwhy);
        check(sz.gs == 0 && sz.ds == 0, "mship Q2_0: and the refusal prices nothing");
    }
    std::printf("MSHIP Q2_0 down span: n=%zu cos %.6f (rel %.5f) bit_diff_blocks=0 | row_sizes refuses: %s\n",
                n, a.cos_(), a.rel_(), "the down tensor is not cut by 32-value blocks");
}

}  // namespace

static int case_mship() {
    using namespace fnx;
    std::printf("CASE=mship FNX_L3_COW_MIB=\"%s\"\n", std::getenv("FNX_L3_COW_MIB"));
    check(cow::on() && cow::mib() == kMsChildMib, "mship: the ceiling is what the child asked for");
    cow::Alloc a;
    a.alloc = &heap_alloc;
    a.free = &heap_free;
    a.ctx = nullptr;
    a.kind = "heap (desk)";
    cow::set_alloc(a);
    cow::table().configure(1, kMsCards, kMsNexp);
    cow::note_plan();

    // the five pairs the mother ship really runs (native_experts.txt's 48 layer lines): three of them are the ones a
    // fork would land on, and the two wide ones are the headroom check
    double ms_iq3xxs = 0, ms_iq2s = 0, ms_iq3s = 0, ms_iq4xs = 0;
    ms_ledger_bytes();
    ms_round_trip("IQ3_XXS+IQ4_NL", 18, 20, 0.96, 0.99, ms_iq3xxs);
    ms_round_trip("IQ2_S+IQ4_NL", 22, 20, 0.90, 0.99, ms_iq2s);
    ms_round_trip("IQ3_S+IQ4_NL", 21, 20, 0.99, 0.99, ms_iq3s);
    ms_round_trip("IQ4_XS+IQ4_NL", 23, 20, 0.99, 0.99, ms_iq4xs);
    ms_q2_0_span();
    check(g_live_blocks == 0 && g_live_bytes == 0, "mship: every block and every byte came back");
    std::printf("MSHIP fails=%d live_blocks=%lld live_bytes=%lld\n", fails, g_live_blocks, g_live_bytes);
    return fails;
}

int main() {
    const char* only = std::getenv("L3COW_CASE");
    if (!only) {
        // re-execute this binary twice: once with the knob unset, once with the ceiling named above
        struct Case {
            const char* name;
            const char* mib;
        };
        const Case cases[] = {{"off", nullptr}, {"on", "1"}, {"mship", "4"}};
        int total = 0;
        for (const Case& c : cases) {
            std::string self = "/proc/self/exe";
            pid_t pid = fork();
            if (pid < 0) {
                std::printf("FAIL: fork\n");
                return 1;
            }
            if (pid == 0) {
                std::string marker = std::string("L3COW_CASE=") + c.name;
                if (c.mib) {
                    std::string kv = std::string("FNX_L3_COW_MIB=") + c.mib;
                    char* envp[3] = {(char*) marker.c_str(), (char*) kv.c_str(), nullptr};
                    char* selfv[2] = {(char*) self.c_str(), nullptr};
                    execve(self.c_str(), selfv, envp);
                } else {
                    char* envp[2] = {(char*) marker.c_str(), nullptr};
                    char* selfv[2] = {(char*) self.c_str(), nullptr};
                    execve(self.c_str(), selfv, envp);
                }
                std::printf("FAIL: exec %s\n", c.name);
                _exit(2);
            }
            int st = 0;
            waitpid(pid, &st, 0);
            if (!WIFEXITED(st) || WEXITSTATUS(st) != 0) {
                std::printf("CASE %s rc=%d\n", c.name, WIFEXITED(st) ? WEXITSTATUS(st) : -1);
                ++total;
            } else {
                std::printf("CASE %s ok\n", c.name);
            }
        }
        std::printf("L3COW_TEST children=%d failed=%d\n", (int) (sizeof(cases) / sizeof(cases[0])), total);
        return total ? 1 : 0;
    }
    const std::string which = only;
    int rc = 0;
    if (which == "off")
        rc = case_off();
    else if (which == "on")
        rc = case_on();
    else if (which == "mship")
        rc = case_mship();
    else {
        std::printf("FAIL: unknown L3COW_CASE=%s\n", only);
        rc = 1;
    }
    return rc ? 1 : 0;
}
