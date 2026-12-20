//  FNX_ZERO_BOOT answers through pointers the normal boot never builds. This desk puts the two routes side by side and
//  reads them byte for byte (src/l3_pool.hpp, src/expert_fill.hpp, src/warm_pass.hpp).
//
//  A normal boot page-locks every expert a card may read at load; the table entry for an expert is a pointer into that
//  block and the down half sits at a fixed offset inside it. A zero boot has no such block. Two new answers appear
//  instead, and both were wrong once -- the host MoE worker answered zero where it had no pointer (a 99-token prompt
//  that agreed with nothing and stopped at its first token), and the prompt stage ran out of rows partway through
//  layer 0 and refused the request. Neither is visible on a desk unless the desk holds both routes at once:
//
//    1. the pair a pool row hands over. cold_pair() splits a pool row at geo.gs and hands (gu, dn) to the host worker;
//       the loader handed (block, block + gs) to the same reader. Same bytes, same halves, or the two boots put
//       different weights on the same token.
//    2. a geometry that cannot answer. A row geometry that says "0 + 0 bytes" -- the shape Commit 3 found on all 48
//       layers -- must be refused, not read. Reading it is a wrong answer, which is worse than no answer.
//    3. the stage's seat bytes. The staged route copies a page-locked original into (gu_at + k*gs, dn_at + k*ds); the
//       zero-boot route promises the same seat and cuts the row out of the file when the stage is filled. Same experts,
//       same order, same k: the stage image must be identical, row by row and byte by byte.
//    4. the warm-up flag. The host workers are detached, so the warm-up they must not pay for is a process-wide flag
//       they can read -- and it must be off before the first warm-up and after the last, nest correctly, and be visible
//       from a worker thread.
//    5. the count. "expert rows read out of the file" has to count rows, not tasks: one row answers every column slice
//       of its expert, and counting tasks printed ~20 reads where one had happened.
//
//  Nothing here reaches a GPU.
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

#include "../src/expert_fill.hpp"
#include "../src/l3_pool.hpp"
#include "../src/warm_pass.hpp"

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

// A layer shaped like the real one but small enough to walk: 8 experts, FF width 256 values split between two cards
// (this card owns values [64, 192)), 128 down output rows, one quantization block of 32 values at a byte each.
constexpr long long kFf = 256, kFnout = 128, kFnexp = 8;
constexpr int kFFirst = 64, kFLast = 192;
constexpr size_t kFRbGu = 64;                       // one gate row of this card's slice, in bytes
constexpr size_t kFSrcRowDn = (size_t) kFf;         // one down output row at the file's whole width
constexpr long long kFTi = 1;                       // one quantization value, in bytes
constexpr int kBlk = 32;                                              // one quantization block, in values
constexpr int kBlks = (kFLast - kFFirst) / kBlk;                      // the blocks of one down row this card owns
constexpr size_t kGS = 2 * (size_t) (kFLast - kFFirst) * kFRbGu;      // gate half and up half, this card's rows
constexpr size_t kDS = (size_t) kFnout * (size_t) kBlks * (size_t) kFTi;  // every down row, this card's blocks of it
constexpr size_t kRowBytes = kGS + kDS;
constexpr size_t kSrcMatGu = (size_t) kFf * kFRbGu;
constexpr size_t kSrcMatDn = (size_t) kFnout * kFSrcRowDn;

uint8_t file_pat(size_t i, int salt) { return (uint8_t) ((i * 31u + (size_t) salt * 977u + 7u) & 0xFFu); }

struct FSrc {
    fnx::expert_fill::RowGeo geo;
    std::atomic<int> fills{0};
};
std::size_t fs_row_bytes(void* ud) {
    const fnx::expert_fill::RowGeo& rg = ((FSrc*) ud)->geo;
    return rg.gs + rg.ds;
}
bool fs_fill(void* ud, int e, char* dst) {
    FSrc* s = (FSrc*) ud;
    s->fills.fetch_add(1, std::memory_order_relaxed);
    return fnx::expert_fill::fill_row(s->geo, e, dst);
}

fnx::expert_fill::GeoIn file_in(const std::vector<uint8_t>& g, const std::vector<uint8_t>& u,
                                const std::vector<uint8_t>& d) {
    fnx::expert_fill::GeoIn in;
    in.ff0 = kFFirst;
    in.ff1 = kFLast;
    in.min_experts = kFnexp;
    in.gate = {g.data(), g.size(), 1, kFf, kFf, kFnexp, kFRbGu};
    in.up = {u.data(), u.size(), 1, kFf, kFf, kFnexp, kFRbGu};
    in.down = {d.data(), d.size(), 1, kFf, kFnout, kFnexp, kFSrcRowDn};
    in.dn_block = kBlk;
    in.dn_type_bytes = (size_t) kFTi;
    return in;
}

struct Al {
    std::vector<void*> chunks;
};
void* al_alloc(void* ud, std::size_t bytes) {
    void* p = aligned_alloc(16, ((bytes + 15) / 16) * 16);
    if (p) ((Al*) ud)->chunks.push_back(p);
    return p;
}
void al_free(void* ud, void* p, std::size_t) {
    std::free(p);
    Al* a = (Al*) ud;
    for (size_t i = 0; i < a->chunks.size(); ++i)
        if (a->chunks[i] == p) {
            a->chunks.erase(a->chunks.begin() + (long) i);
            break;
        }
}

// the file, once, as three mappings
struct File {
    std::vector<uint8_t> g, u, d;
    File() : g((size_t) kFnexp * kSrcMatGu), u((size_t) kFnexp * kSrcMatGu), d((size_t) kFnexp * kSrcMatDn) {
        for (size_t i = 0; i < g.size(); ++i) g[i] = file_pat(i, 0);
        for (size_t i = 0; i < u.size(); ++i) u[i] = file_pat(i, 1);
        for (size_t i = 0; i < d.size(); ++i) d[i] = file_pat(i, 2);
    }
};

// what cold_pair() answers for one (card, layer, expert), spelled out here because the function itself sits inside
// engine.cu with a CardW next to it: the row, split at the file's own offset, and only if that offset is the offset
// this card's readers split at
bool cold_pair_row(const fnx::expert_fill::RowGeo& geo, const char* row, const char** gu, const char** dn) {
    *gu = nullptr;
    *dn = nullptr;
    if (!geo.ok || !row) return false;
    if (geo.gs != kGS || geo.gs + geo.ds != kGS + kDS) return false;  // engine.cu's geometry guard
    *gu = row;
    *dn = row + geo.gs;
    return true;
}

const char* ask(fnx::l3::Pool& p, int e, bool* built) {
    const char* row = nullptr;
    if (p.ensure(e, &row, /*wait=*/true, built) != fnx::l3::OK) return nullptr;
    return row;
}

}  // namespace

// 1. the pair a pool row hands over is the pair the loader page-locked
static void t1_the_pair_is_the_pair() {
    File f;
    FSrc src;
    const char* why = nullptr;
    if (!fnx::expert_fill::row_geometry(file_in(f.g, f.u, f.d), src.geo, &why)) {
        check(false, std::string("1: the file refused to answer before a byte: ") + (why ? why : "?"));
        verdict("t1 the pair a pool row hands over");
        return;
    }
    const size_t gs = src.geo.gs, ds = src.geo.ds;
    check(gs == kGS && ds == kDS, "1: the row's halves are not the halves this card reads");

    Al al;
    const fnx::l3::Source s{&src, &fs_row_bytes, &fs_fill};
    const fnx::l3::Alloc a{&al, &al_alloc, &al_free};
    fnx::l3::Pool p(s, a, (int) kFnexp, 4 * kRowBytes, 2 * kRowBytes);

    int rows = 0;
    for (int e = 0; e < kFnexp; ++e) {
        // the normal boot's answer: the loader cut the row into a page-locked block at load, and the reader was
        // handed the block and the block plus its gate size
        std::vector<char> blk(gs + ds, 0x33);
        if (!fnx::expert_fill::fill_row(src.geo, e, blk.data())) {
            check(false, "1: the file has no expert " + std::to_string(e));
            continue;
        }
        const char* n_gu = blk.data();
        const char* n_dn = blk.data() + gs;

        // the zero boot's answer, two ways over the same pool row: the host worker's pair, and nothing else
        const char* row = ask(p, e, nullptr);
        if (!row) {
            check(false, "1: the pool has no row for expert " + std::to_string(e));
            continue;
        }
        ++rows;
        const char* z_gu = nullptr;
        const char* z_dn = nullptr;
        if (!cold_pair_row(src.geo, row, &z_gu, &z_dn)) {
            check(false, "1: this card refused its own row geometry (" + std::to_string(src.geo.gs) + " + " +
                             std::to_string(src.geo.ds) + " bytes, the reader wants " + std::to_string(gs) + " + " +
                             std::to_string(ds) + ")");
            p.release(e);
            continue;
        }
        check(z_dn == z_gu + gs, "1: expert " + std::to_string(e) + ": the pair is not (row, row + gs)");
        bool same = true;
        for (size_t j = 0; j < gs; ++j)
            if ((unsigned char) z_gu[j] != (unsigned char) n_gu[j]) same = false;
        for (size_t j = 0; j < ds; ++j)
            if ((unsigned char) z_dn[j] != (unsigned char) n_dn[j]) same = false;
        check(same, "1: expert " + std::to_string(e) + " reads different bytes through the two boots' pairs");
        p.release(e);
    }
    check(rows == kFnexp, "1: not every expert answered");
    verdict("t1 the pair a pool row hands over");
}

// 2. a geometry that cannot answer is refused, never read
static void t2_a_row_of_nothing_is_refused() {
    File f;
    FSrc src;
    const char* why = nullptr;
    if (!fnx::expert_fill::row_geometry(file_in(f.g, f.u, f.d), src.geo, &why)) {
        check(false, "2: the good file was refused");
        verdict("t2 a geometry that cannot answer");
        return;
    }
    // the shape Commit 3 found on every layer of a real boot: the file was asked, and it said 0 + 0 bytes
    fnx::expert_fill::RowGeo empty;
    check(!empty.ok, "2: a default RowGeo must not claim it can answer");
    check(empty.gs == 0 && empty.ds == 0, "2: a default RowGeo is not the 0 + 0 shape");
    std::vector<char> blk(kGS + kDS, 0x77);
    check(!fnx::expert_fill::fill_row(empty, 0, blk.data()), "2: a 0 + 0 geometry wrote a row it does not have");
    const char* gu = nullptr;
    const char* dn = nullptr;
    check(!cold_pair_row(empty, blk.data(), &gu, &dn), "2: a 0 + 0 geometry was handed to the reader anyway");
    check(gu == nullptr && dn == nullptr, "2: a refused row still handed pointers over");

    // and a geometry whose gate half is the wrong size is refused too: the bytes would be arranged somewhere else
    fnx::expert_fill::RowGeo skewed = src.geo;
    skewed.gs = src.geo.gs / 2;
    check(!cold_pair_row(skewed, blk.data(), &gu, &dn), "2: a gate half of another shape was accepted");
    verdict("t2 a geometry that cannot answer");
}

// 3. the stage's seat bytes are the same bytes whichever way they got there
static void t3_the_stage_matches() {
    File f;
    FSrc src;
    const char* why = nullptr;
    if (!fnx::expert_fill::row_geometry(file_in(f.g, f.u, f.d), src.geo, &why)) {
        check(false, "3: the file refused");
        verdict("t3 the stage's seat bytes");
        return;
    }
    const size_t gs = src.geo.gs, ds = src.geo.ds;
    const int cap = (int) kFnexp;   // rows the stage holds: stage_bytes / (gs + ds)

    // two stages, same size, same experts, same order of seats
    std::vector<char> stage_a((size_t) cap * (gs + ds), 0x00);
    std::vector<char> stage_b((size_t) cap * (gs + ds), 0x00);
    char* gu_at_a = stage_a.data();
    char* dn_at_a = gu_at_a + (size_t) cap * gs;
    char* gu_at_b = stage_b.data();
    char* dn_at_b = gu_at_b + (size_t) cap * gs;
    check(dn_at_a - gu_at_a == (ptrdiff_t) ((size_t) cap * gs), "3: the down half of the stage does not start after cap * gs");

    // route A, the normal boot: a page-locked original, copied into the seat in two pieces exactly as prefill.cu's
    // add() lists them (coalescing only matters for how many copies run, not for the bytes that land)
    for (int k = 0; k < cap; ++k) {
        const int e = k;
        std::vector<char> orig(gs + ds, 0x33);
        if (!fnx::expert_fill::fill_row(src.geo, e, orig.data())) check(false, "3: no expert in the file");
        std::memcpy(gu_at_a + (size_t) k * gs, orig.data(), gs);
        std::memcpy(dn_at_a + (size_t) k * ds, orig.data() + gs, ds);
    }
    // route B, the zero boot: the seat is promised, and the row is cut out of the file when the stage is filled --
    // the same two halves, at the same two addresses, straight out of expert_fill
    for (int k = 0; k < cap; ++k) {
        const int e = k;
        std::vector<char> row(gs + ds, 0x5a);
        if (!fnx::expert_fill::fill_row(src.geo, e, row.data())) check(false, "3: no expert in the file");
        std::memcpy(gu_at_b + (size_t) k * gs, row.data(), gs);
        std::memcpy(dn_at_b + (size_t) k * ds, row.data() + gs, ds);
    }
    check(std::memcmp(stage_a.data(), stage_b.data(), stage_a.size()) == 0,
          "3: the two boots' stages are not the same bytes");

    // and the seat a promise cannot fill must be refused rather than left pointing at somebody else's weights
    Al al;
    const fnx::l3::Source s{&src, &fs_row_bytes, &fs_fill};
    const fnx::l3::Alloc a{&al, &al_alloc, &al_free};
    fnx::l3::Pool tiny(s, a, (int) kFnexp, kRowBytes, kRowBytes);   // room for one row
    int promised = 0;
    std::vector<int> held;
    for (int e = 0; e < (int) kFnexp; ++e) {
        // the plan asks whether a row could be cut for seat k; holding every answer makes room impossible
        const char* row = nullptr;
        if (tiny.ensure(e, &row, /*wait=*/false) == fnx::l3::OK && row) {
            ++promised;
            held.push_back(e);   // held, so nothing else can take the row back
        }
    }
    check(promised <= 1, "3: a pool with room for one row promised " + std::to_string(promised) + " rows to a stage");
    for (int e : held) tiny.release(e);
    const char* after = ask(tiny, 0, nullptr);
    check(after != nullptr, "3: once the rows went back the stage could not be promised a row again");
    tiny.release(0);
    verdict("t3 the stage's seat bytes");
}

// 4. the warm-up flag: off outside, on inside, nesting, and visible from a worker
static void t4_the_warm_up_flag() {
    check(!fnx::warm_pass::on(), "4: the flag is on before the first warm-up");
    {
        fnx::warm_pass::Guard g;
        check(fnx::warm_pass::on(), "4: a held guard does not report a warm-up");
        {
            fnx::warm_pass::Guard inner;
            check(fnx::warm_pass::on(), "4: a nested warm-up lost the flag");
        }
        check(fnx::warm_pass::on(), "4: the flag went off while the outer warm-up still runs");
    }
    check(!fnx::warm_pass::on(), "4: the flag is still on after the last guard went away");

    // a detached worker reads it once per round; check that a thread sees the same two edges
    std::atomic<int> saw_on{0}, saw_off{0};
    {
        fnx::warm_pass::Guard g;
        std::thread t([&] { if (fnx::warm_pass::on()) ++saw_on; else ++saw_off; });
        t.join();
        check(saw_on == 1, "4: a worker thread did not see the warm-up it was started inside");
        (void) g;
    }
    std::thread t2([&] { if (fnx::warm_pass::on()) ++saw_on; else ++saw_off; });
    t2.join();
    check(saw_off == 1, "4: a worker thread started after the warm-up read it still on");
    check(!fnx::warm_pass::on(), "4: the flag outlived its guard");
    verdict("t4 the warm-up flag");
}

// 5. the count counts rows, not asks
static void t5_the_count_counts_rows() {
    File f;
    FSrc src;
    const char* why = nullptr;
    if (!fnx::expert_fill::row_geometry(file_in(f.g, f.u, f.d), src.geo, &why)) {
        check(false, "5: the file refused");
        verdict("t5 rows, not asks");
        return;
    }
    Al al;
    const fnx::l3::Source s{&src, &fs_row_bytes, &fs_fill};
    const fnx::l3::Alloc a{&al, &al_alloc, &al_free};
    fnx::l3::Pool p(s, a, (int) kFnexp, 8 * kRowBytes, 4 * kRowBytes);

    // eight readers, one row: exactly one of them cut it, and the rest were told so
    std::atomic<int> built_true{0}, built_false{0}, answered{0};
    std::vector<std::thread> ts;
    for (int i = 0; i < 8; ++i)
        ts.push_back(std::thread([&] {
            bool built = false;
            const char* row = ask(p, 0, &built);
            if (row) {
                ++answered;
                if (built) ++built_true;
                else ++built_false;
                p.release(0);
            }
        }));
    for (auto& t : ts) t.join();
    check(answered == 8, "5: not every reader got the row");
    check(built_true == 1, "5: " + std::to_string(built_true) + " threads reported cutting the same row");
    check(built_false == 7, "5: a reader that did not cut the row reported that it did");
    check(src.fills.load() == 1, "5: the source was asked " + std::to_string(src.fills.load()) + " times for one row");

    // twenty asks for a row that is already here cut nothing
    int again_built = 0;
    for (int i = 0; i < 20; ++i) {
        bool built = false;
        const char* row = ask(p, 1, &built);
        if (!row) {
            check(false, "5: a cold expert refused on the ask that should have built it");
            break;
        }
        if (built) ++again_built;
        p.release(1);
    }
    check(again_built == 1, "5: twenty asks for one row built it " + std::to_string(again_built) + " times");

    // a row the bound let go has to be cut again, and counted again: the count is the run's only evidence of what the
    // file was actually asked for, and a row that came back from a drop without a new count would hide the traffic
    fnx::l3::Pool tight(s, a, (int) kFnexp, 2 * kRowBytes, kRowBytes);   // room for two rows
    int first_built = 0;
    std::vector<int> got;
    for (int e = 0; e < (int) kFnexp; ++e) {
        bool built = false;
        const char* row = ask(tight, e, &built);
        if (!row) continue;   // the bound said no: nothing to count
        got.push_back(e);
        if (built) ++first_built;
        tight.release(e);
    }
    check(!got.empty(), "5: a pool with room for two rows answered nothing at all");
    fnx::l3::Stats st_tight = tight.stats();
    check(st_tight.built == (unsigned long long) first_built, "5: the built counter and the built answers disagree");
    check(st_tight.dropped >= 1 || st_tight.refused >= 1, "5: eight rows into a two-row bound and neither a let-go nor a refusal");
    bool rebuilt = false;
    const char* back = nullptr;
    check(tight.ensure(0, &back, /*wait=*/true, &rebuilt) == fnx::l3::OK && back, "5: a dropped row could not be had again");
    if (back) {
        std::vector<char> direct(kGS + kDS, 0x5a);
        check(fnx::expert_fill::fill_row(src.geo, 0, direct.data()), "5: the file has no expert 0");
        bool same = true;
        for (size_t j = 0; j < kGS + kDS; ++j)
            if ((unsigned char) back[j] != (unsigned char) direct[j]) same = false;
        check(same, "5: the row rebuilt after a let-go is not the file's bytes");
        tight.release(0);
    }
    check(rebuilt, "5: a row cut again after a let-go did not report that it was cut");
    verdict("t5 rows, not asks");
}

int main() {
    t1_the_pair_is_the_pair();
    t2_a_row_of_nothing_is_refused();
    t3_the_stage_matches();
    t4_the_warm_up_flag();
    t5_the_count_counts_rows();
    if (fails) {
        std::printf("zb_stage_parity_test: %d FAIL\n", fails);
        return 1;
    }
    std::printf("zb_stage_parity_test: all cases ok\n");
    return 0;
}
