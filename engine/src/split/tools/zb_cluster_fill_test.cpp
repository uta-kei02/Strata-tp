// zb_cluster_fill_test.cpp -- Step 8a: the four knobs, the runs they group, and the cut they widen.
//
//   1. Default off. With the environment saying nothing, every one of FNX_ZB_CUT_PARALLEL / FNX_ZB_CLUSTER_MIN_ROWS /
//      FNX_ZB_LOOKAHEAD / FNX_ZB_BANK_COOL answers off, and clamp_cluster_min_rows reads its number the way every
//      other FNX_* number is read: nothing, zero or a negative is off, 1..64 stands, past the ceiling is the ceiling.
//   2. cluster_worth is the dynamic threshold itself: 0 never clusters, 1 takes whatever run has formed, and 3 answers
//      false for one and two rows and true from three up -- the rule Run 22b measures.
//   3. warm_runs folds an ordered expert list into maximal runs of consecutive numbers, keeps the owner attached,
//      splits where keep(e) refuses, and appends rather than overwrites: the shape both cold-fill roads need.
//   4. touch_cluster names the bytes the row-by-row walk names, folds them into whole runs, writes nothing to the
//      model's mapping, and refuses exactly the ranges read_spans() refuses. Since run/20261227-124508 it also
//      refuses a run whose hull outgrows 5/4 of the row-by-row walk -- slices that each sit alone in a wider matrix
//      keep their narrow bytes. hint_cluster() and hint_row(), the non-blocking MADV_WILLNEED twins, answer over the
//      same ranges and keep the hull the walk turns down; hint_cluster_if_dense() is the door FNX_ZB_LOOKAHEAD goes
//      through now, and it turns a refused hull down too -- run/20261227-182945 measured the wide hint over such a
//      hull as a slowdown of the pass that receives it (the same 48.82 GiB of prewarm at 13,111.8 ms against
//      17,918.7 ms, because the hull names 1.2847 - 1.3203 times the bytes the walk walks (the 48-layer mean at k = 3 and k = 4)
//      and shares one drive with it).
//      That rule is one function now (cluster_hull_fits), and the mother-shaped slice -- half of every gate/up
//      matrix, half of every down row's blocks, which is how two cards summing fp16 read the shipping file -- is
//      refused from 2 rows up: the warm-ups therefore walk those rows and ask the drive for no byte of gap.
//   5. The cut a window does -- one row's two card slices, back to back in one page-locked line -- lands byte for byte
//      the same whether one thread walks it or the rows are spread over eight.
//   6. Fail-closed: a row the geometry cannot answer reports FAILED in parallel exactly where it would have failed
//      alone, leaves its neighbours' bytes alone, and is never copied.
//   7. The split a fan-out needs: one consecutive run is cut into parts of about total/threads rows -- never below
//      the threshold -- so a wide run costs one sequential request per worker instead of one per layer.
//   8. The door in front of that grouping (run/20261227-211500): wide_warm_parts() takes ONLY the parts the geometry
//      will read wider than it walks, it tiles what it takes, a range belongs to one mapping and never to the card
//      next door, and an empty answer -- which is every layer of the two-card mother, because cluster_hull_fits()
//      refuses a hull of 2 or more rows there -- leaves the walk, the item count and the thread count exactly what
//      the knob off leaves. The ordering the grouping would have imposed is measured at 1.20x slower in
//      logs/tmp/s8a_walk_bench.cpp (3,977.8 MiB/s contiguous against 3,312.6 MiB/s grouped, eight threads, every
//      page handed back before every pass).
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <string>
#include <vector>
#include <mutex>
#include <set>
#include <thread>

#include "expert_fill.hpp"
#include "zero_boot.hpp"

namespace {

// A synthetic model with 16 experts, the shape zb_fan_out_test drives: a matrix of 128 rows of 7 bytes, and two cards
// that own different FF slices of it. Small enough that every byte a reader may reach is named.
constexpr int kNexp = 16, kFF = 128, kRbGu = 7, kNout = 6, kTiBytes = 34;
constexpr size_t kSrcRowDn = (size_t) (kFF / 32) * kTiBytes;
constexpr size_t kSrcMatGu = (size_t) kFF * kRbGu;
constexpr size_t kSrcMatDn = (size_t) kNout * kSrcRowDn;

// the three states l2_pf.cu's window carries per slice (CutState there, spelled out here so the desk can walk them)
constexpr unsigned char kTodo = 0, kDone = 1, kFailed = 2;

uint8_t pat(size_t i, int salt) { return (uint8_t) ((i * 31u + (size_t) salt * 977u + 7u) & 0xFFu); }

struct Mats {
    std::vector<uint8_t> g, u, d;
};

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

// one card's view of the same file: FF rows [f0, f1) of gate/up, down blocks [b0, b1)
fnx::expert_fill::RowGeo make_geo(const Mats& m, int f0, int f1, int b0, int b1) {
    fnx::expert_fill::RowGeo rg;
    rg.g = m.g.data();
    rg.u = m.u.data();
    rg.d = m.d.data();
    rg.src_mat_gu = kSrcMatGu;
    rg.row_off = (size_t) f0 * kRbGu;
    rg.half = (size_t) (f1 - f0) * kRbGu;
    rg.gs = 2 * (size_t) (f1 - f0) * kRbGu;
    rg.src_mat_dn = kSrcMatDn;
    rg.src_row_dn = kSrcRowDn;
    rg.blk_off = (size_t) b0 * kTiBytes;
    rg.rb_dn = (size_t) (b1 - b0) * kTiBytes;
    rg.ds = (size_t) kNout * (size_t) (b1 - b0) * kTiBytes;
    rg.n_out = kNout;
    rg.nexp = kNexp;
    rg.g_end = m.g.data() + m.g.size();
    rg.u_end = m.u.data() + m.u.size();
    rg.d_end = m.d.data() + m.d.size();
    rg.ok = true;
    return rg;
}

size_t row_bytes(const fnx::expert_fill::RowGeo& rg) { return rg.gs + rg.ds; }

// The copy loop's decision, in one place so the desk can walk it: a line the bank filled wins; otherwise a line the
// parallel pass filled (kDone) or proved unreadable (kFailed) answers without a read; only a line nobody has answered
// (kTodo) is read by this thread, which is the walk from before Step 8a. Mirrors src/l2_pf.cu's three-way branch.
bool line_is_filled(bool from_bank, int state, bool serial_ok) {
    if (from_bank) return true;
    if (state == kDone) return true;
    if (state == kFailed) return false;
    return serial_ok;
}

}  // namespace

static int g_fail = 0;
static void check(bool ok, const char* what) {
    if (!ok) ++g_fail;
    std::printf("%s: %s\n", ok ? "ok" : "FAIL", what);
}

int main() {
    // ---- 1. the knobs are off unless the environment says otherwise (read before anything caches them)
    for (const char* k : {"FNX_ZB_CUT_PARALLEL", "FNX_ZB_CLUSTER_MIN_ROWS", "FNX_ZB_LOOKAHEAD", "FNX_ZB_BANK_COOL"})
        unsetenv(k);
    check(!fnx::seat::zb_cut_parallel(), "1: FNX_ZB_CUT_PARALLEL is off when nothing set it");
    check(!fnx::seat::zb_lookahead(), "1: FNX_ZB_LOOKAHEAD is off when nothing set it");
    check(!fnx::seat::zb_bank_cool(), "1: FNX_ZB_BANK_COOL is off when nothing set it");
    check(fnx::seat::zb_cluster_min_rows() == 0, "1: FNX_ZB_CLUSTER_MIN_ROWS is off when nothing set it");
    check(fnx::seat::clamp_cluster_min_rows(0) == 0 && fnx::seat::clamp_cluster_min_rows(-9) == 0,
          "1: a threshold of nothing, zero or a negative stays off");
    check(fnx::seat::clamp_cluster_min_rows(1) == 1 && fnx::seat::clamp_cluster_min_rows(3) == 3 &&
              fnx::seat::clamp_cluster_min_rows(64) == 64,
          "1: a threshold of 1, 3 or 64 stands as it was given");
    check(fnx::seat::clamp_cluster_min_rows(65) == 64 && fnx::seat::clamp_cluster_min_rows(1 << 20) == 64,
          "1: a threshold past the ceiling is the ceiling");

    // ---- 2. the dynamic threshold itself
    check(!fnx::seat::cluster_worth(0, 0) && !fnx::seat::cluster_worth(9, 0),
          "2: a threshold of 0 clusters nothing, however wide the run");
    check(!fnx::seat::cluster_worth(0, 1) && fnx::seat::cluster_worth(1, 1) && fnx::seat::cluster_worth(7, 1),
          "2: a threshold of 1 takes whatever run has formed");
    check(!fnx::seat::cluster_worth(1, 3) && !fnx::seat::cluster_worth(2, 3) && fnx::seat::cluster_worth(3, 3) &&
              fnx::seat::cluster_worth(4, 3) && fnx::seat::cluster_worth(512, 3),
          "2: a threshold of 3 reads one and two rows singly and three or more as a cluster");

    // ---- 3. the runs a layer's ordered expert list folds into
    {
        std::vector<fnx::seat::WarmRun> runs;
        fnx::seat::warm_runs(0, std::vector<long long>{}, [](long long) { return true; }, runs);
        check(runs.empty(), "3: a layer with no rows makes no run");

        fnx::seat::warm_runs(0, std::vector<long long>{0, 1, 2, 3, 4}, [](long long) { return true; }, runs);
        check(runs.size() == 1 && runs[0].owner == 0 && runs[0].first == 0 && runs[0].count == 5,
              "3: five consecutive experts are one run of five");

        runs.clear();
        fnx::seat::warm_runs(1, std::vector<long long>{0, 1, 3, 4, 5, 9}, [](long long) { return true; }, runs);
        check(runs.size() == 3 && runs[0].owner == 1 && runs[0].first == 0 && runs[0].count == 2 &&
                  runs[1].first == 3 && runs[1].count == 3 && runs[2].first == 9 && runs[2].count == 1,
              "3: a gap ends a run and the next number starts one; the owner rides along");

        runs.clear();
        fnx::seat::warm_runs(0, std::vector<long long>{2, 2, 3, 4}, [](long long) { return true; }, runs);
        check(runs.size() == 2 && runs[0].first == 2 && runs[0].count == 1 && runs[1].first == 2 && runs[1].count == 3,
              "3: a row named twice is a run of one, and the numbers after it form the next run");

        runs.clear();
        fnx::seat::warm_runs(0, std::vector<long long>{0, 1, 2, 3, 4}, [](long long e) { return e != 2; }, runs);
        check(runs.size() == 2 && runs[0].first == 0 && runs[0].count == 2 && runs[1].first == 3 && runs[1].count == 2,
              "3: a row the bank promised splits the run instead of joining it");

        runs.clear();
        fnx::seat::warm_runs(0, std::vector<long long>{0, 1, 2}, [](long long) { return false; }, runs);
        check(runs.empty(), "3: a layer whose rows are all promised warms nothing");

        runs.clear();
        runs.push_back(fnx::seat::WarmRun{7, 100, 2});
        fnx::seat::warm_runs(3, std::vector<long long>{5, 6}, [](long long) { return true; }, runs);
        check(runs.size() == 2 && runs[0].owner == 7 && runs[1].owner == 3 && runs[1].count == 2,
              "3: a second list appends its runs, so one fan-out can carry several geometries");
    }

    // ---- 4. the cluster read names the bytes the row walk names, keeps its hull inside 5/4 of them, and writes
    //         none of them; the hint twins answer over the same ranges without waiting for one page
    const Mats m = make_mats();
    const fnx::expert_fill::RowGeo card0 = make_geo(m, 0, kFF / 2, 0, 1);
    const fnx::expert_fill::RowGeo card1 = make_geo(m, kFF / 2, kFF, 1, 2);
    // one card owning whole matrices: the hull of a run then IS the row walk, and the wide span stands
    const fnx::expert_fill::RowGeo whole = make_geo(m, 0, kFF, 0, 4);
    check(card0.ok && card1.ok, "4: both cards' slices of the model answer");
    {
        const std::vector<uint8_t> keep_g = m.g, keep_u = m.u, keep_d = m.d;
        check(fnx::expert_fill::touch_cluster(whole, 0, 3) >= 1, "4: three consecutive rows warm as whole runs");
        check(fnx::expert_fill::touch_cluster(card0, 5, 6) >= 1, "4: a single row is nameable as a cluster of one");
        check(fnx::expert_fill::touch_cluster(card1, 4, 5) >= 1, "4: the other card's slice warms the same way");
        check(m.g == keep_g && m.u == keep_u && m.d == keep_d, "4: a cluster read writes nothing to the model's mapping");
        // the halved-slice hull: run/20261227-124508's model slices every matrix in two, and its walk of three
        // consecutive experts named 1.41x the bytes the row walk named -- the guard turns that hull down
        check(fnx::expert_fill::touch_cluster(card0, 0, 3) == 0, "4: a run whose hull outgrows the row walk is refused");
        check(fnx::expert_fill::touch_cluster(card1, 4, 12) == 0, "4: the other card's half-slices are refused the same way");
        check(fnx::expert_fill::touch_cluster(card0, 14, 15) >= 1, "4: a refused geometry's neighbour row still answers");
        check(fnx::expert_fill::touch_cluster(card0, -1, 3) == 0, "4: a range below zero is refused");
        check(fnx::expert_fill::touch_cluster(card0, 3, 3) == 0, "4: an empty range is refused");
        check(fnx::expert_fill::touch_cluster(card0, 0, kNexp + 1) == 0, "4: a range past the experts is refused");
        check(fnx::expert_fill::touch_cluster(card0, kNexp - 1, kNexp) >= 1, "4: the last expert is nameable");
        const fnx::expert_fill::RowGeo refused{};
        check(fnx::expert_fill::touch_cluster(refused, 0, 3) == 0, "4: a refused geometry is not warmed as a cluster");
        // and the refusal is the one touch_row gives, so a caller that falls back needs no second error path
        check(!fnx::expert_fill::touch_row(refused, 0), "4: the same refusal answers the row-by-row walk");
        // the hint doors: same ranges, same refusals, the hull kept (a stride early fetches pages the same pass's
        // other reader wants anyway), and no page faulted on the caller's clock
        check(fnx::expert_fill::hint_cluster(card0, 0, 3) >= 1,
              "4: a hull the walk refuses still answers as a hint");
        check(fnx::expert_fill::hint_row(card0, 7), "4: one row is hintable");
        check(!fnx::expert_fill::hint_row(refused, 0), "4: a refused geometry answers the hint as a refusal too");
        check(fnx::expert_fill::hint_cluster(card0, 3, 3) == 0 && fnx::expert_fill::hint_cluster(card0, 0, kNexp + 1) == 0,
              "4: the hint refuses exactly the ranges read_spans() refuses");
        check(m.g == keep_g && m.u == keep_u && m.d == keep_d, "4: a hint writes nothing to the model's mapping");

        // The door FNX_ZB_LOOKAHEAD stands on now (run/20261227-182945): a read-ahead may keep a hull only while
        // that hull stays inside 5/4 of the bytes the walk walks. The ranges above that answer hint_cluster() with a
        // wide fetch answer hint_cluster_if_dense() with 0 -- no madvise at all -- because the neighbour's bytes a
        // refused hull names are pages this pass will never read, and asking for them slowed the walk that follows.
        check(fnx::expert_fill::hint_cluster_if_dense(card0, 0, 3) == 0,
              "4: a refused hull is not read ahead wide -- the ask stops at the rows it walks");
        check(fnx::expert_fill::hint_cluster_if_dense(card1, 4, 12) == 0,
              "4: the other card's half-slices are not read ahead wide either");
        check(fnx::expert_fill::hint_cluster_if_dense(refused, 0, 3) == 0,
              "4: a refused geometry answers the dense read-ahead with 0 too");
        check(fnx::expert_fill::hint_cluster_if_dense(whole, 0, 3) >= 1,
              "4: a hull that IS the row walk is still read ahead as one wide fetch");
        check(fnx::expert_fill::hint_cluster_if_dense(card0, 5, 6) >= 1,
              "4: a run of one row is always dense, so a lone row is still hinted");
        check(fnx::expert_fill::hint_cluster_if_dense(card0, 3, 3) == 0 &&
                      fnx::expert_fill::hint_cluster_if_dense(card0, -1, 3) == 0 &&
                      fnx::expert_fill::hint_cluster_if_dense(card0, 0, kNexp + 1) == 0,
              "4: the dense read-ahead refuses exactly the ranges read_spans() refuses");
        {
            // Which ranges get a fetch must be cluster_hull_fits()'s answer and nothing else: one more ruler a
            // reader would have to trust is one ruler that can drift from the walk.
            bool dense_hint_agrees = true;
            const fnx::expert_fill::RowGeo* dh[4] = {&card0, &card1, &whole, &refused};
            for (const fnx::expert_fill::RowGeo* g : dh)
                for (long long a = -1; a < kNexp; ++a)
                    for (long long b = a; b <= kNexp + 1; ++b)
                        if ((fnx::expert_fill::hint_cluster_if_dense(*g, a, b) >= 1) !=
                            fnx::expert_fill::cluster_hull_fits(*g, a, b)) dense_hint_agrees = false;
            check(dense_hint_agrees,
                  "4: the dense read-ahead fires for exactly the ranges the 5/4 door lets through, every geometry");
            check(m.g == keep_g && m.u == keep_u && m.d == keep_d,
                  "4: none of that wrote a byte of the model's mapping either");
        }

        // The shipping mother model's proportions, said in this file's small numbers: a card owning HALF of every
        // gate and up matrix (card_split.hpp's ff_lo: 320 of 640 rows) and HALF of every down row's blocks (10 of
        // 20), which is how two cards summing in fp16 read the mother file's blk.N.ffn_gate_exps.weight
        // [2560, 640, 512] and blk.N.ffn_down_exps.weight [640, 2560, 512]. Said as the 5/4 rule, that shape is
        // refused from 2 rows up -- so FNX_ZB_CLUSTER_MIN_ROWS on this model never reaches the wide door at all,
        // which is why the warm-ups walk these rows rather than hint the hull: the hint door is shut by the same
        // 5/4 rule (hint_cluster_if_dense), and only the cut's parallelism and a wide walk that really fits remain.
        const fnx::expert_fill::RowGeo mother = make_geo(m, 0, kFF / 2, 0, 2);
        check(mother.ok && mother.half * 2 == mother.src_mat_gu && mother.rb_dn * 2 == mother.src_row_dn,
              "4: the mother-shaped slice owns half of the gate/up matrix and half of a down row's blocks");
        check(fnx::expert_fill::cluster_hull_fits(mother, 0, 1) && fnx::expert_fill::touch_cluster(mother, 0, 1) >= 1,
              "4: one row's hull is its own spans, so a run of one is always nameable");
        bool refused_from_two = true;
        for (int k = 2; k <= kNexp; ++k)
            if (fnx::expert_fill::cluster_hull_fits(mother, 0, k) ||
                fnx::expert_fill::touch_cluster(mother, 0, k) != 0) refused_from_two = false;
        check(refused_from_two,
              "4: at those proportions the 5/4 rule refuses every run of 2 or more rows (1.29 at k=2, 1.55 at k=16)");
        check(fnx::expert_fill::hint_cluster(mother, 0, kNexp) >= 1,
              "4: that refused run still answers the non-blocking hint -- the door the warm-up now takes");
        // The rule on its own must be exactly the walk's decision, or a caller reading it first would need a second
        // error path. Both cards and the whole-matrix slice, every range including the ones read_spans() refuses.
        bool agrees = true;
        const fnx::expert_fill::RowGeo* geos[3] = {&card0, &card1, &whole};
        for (const fnx::expert_fill::RowGeo* g : geos)
            for (long long a = -1; a < kNexp; ++a)
                for (long long b = a; b <= kNexp + 1; ++b)
                    if (fnx::expert_fill::cluster_hull_fits(*g, a, b) !=
                        (fnx::expert_fill::touch_cluster(*g, a, b) >= 1)) agrees = false;
        check(agrees, "4: cluster_hull_fits() is touch_cluster()'s decision exactly, over both cards and every range");
        check(m.g == keep_g && m.u == keep_u && m.d == keep_d, "4: none of that wrote a byte of the model's mapping");
    }

    // ---- 5. the window's cut: one row's slices back to back in one line, one thread or eight
    for (int rows : {1, 3, 8, 31}) {
        size_t line_bytes = 0;
        for (int r = 0; r < rows; ++r) line_bytes += row_bytes(card0) + row_bytes(card1);
        std::vector<char> one(line_bytes, 0), par(line_bytes, 0);

        // where one row's two slices land in the line: the same claim order fill_slot() uses, used by both walks
        std::vector<char*> room0((size_t) rows), room1((size_t) rows);
        size_t used = 0;
        for (int r = 0; r < rows; ++r) {
            room0[(size_t) r] = one.data() + used;
            used += row_bytes(card0);
            room1[(size_t) r] = one.data() + used;
            used += row_bytes(card1);
        }
        // the serial walk: row by row, card by card -- FNX_ZB_CUT_PARALLEL off
        std::vector<unsigned char> s_state((size_t) rows, kTodo);
        for (int r = 0; r < rows; ++r) {
            const bool ok0 = fnx::expert_fill::fill_row(card0, r, room0[(size_t) r]);
            const bool ok1 = fnx::expert_fill::fill_row(card1, r, room1[(size_t) r]);
            s_state[(size_t) r] = (ok0 && ok1) ? kDone : kFailed;
        }

        // the parallel pass: the unit is a ROW, because a row is one claim, one line in the ledger, one ask of a door
        std::vector<char*> prow0((size_t) rows), prow1((size_t) rows);
        used = 0;
        for (int r = 0; r < rows; ++r) {
            prow0[(size_t) r] = par.data() + used;
            used += row_bytes(card0);
            prow1[(size_t) r] = par.data() + used;
            used += row_bytes(card1);
        }
        std::vector<unsigned char> state((size_t) rows, kTodo);
        fnx::seat::fan_out(rows, 8, [&](int a, int z) {
            for (int r = a; r < z; ++r) {
                const bool ok0 = fnx::expert_fill::fill_row(card0, r, prow0[(size_t) r]);
                const bool ok1 = fnx::expert_fill::fill_row(card1, r, prow1[(size_t) r]);
                state[(size_t) r] = (ok0 && ok1) ? kDone : kFailed;
            }
        });

        check(std::memcmp(one.data(), par.data(), line_bytes) == 0,
              ("5: cutting " + std::to_string(rows) + " rows on eight threads writes the same line as one thread").c_str());
        bool same_answer = true;
        for (int r = 0; r < rows; ++r) {
            const bool serial_ok = (s_state[(size_t) r] == kDone);
            if (line_is_filled(false, (int) state[(size_t) r], serial_ok) != serial_ok) same_answer = false;
        }
        check(same_answer, ("5: cutting " + std::to_string(rows) + " rows on eight threads answers as one thread does").c_str());
    }

    // ---- 6. fail-closed: the row nobody can cut is reported where it fails, and its neighbours keep their bytes
    {
        const size_t rb0 = row_bytes(card0), rb1 = row_bytes(card1);
        const int rows = 4;
        std::vector<char> buf((size_t) rows * (rb0 + rb1), 0);
        std::vector<unsigned char> state((size_t) rows, kTodo);
        fnx::seat::fan_out(rows, 4, [&](int a, int z) {
            for (int r = a; r < z; ++r) {
                char* dst = buf.data() + (size_t) r * (rb0 + rb1);
                // row 2 is asked for an expert this model does not hold; the others are ordinary rows
                const bool ok0 = fnx::expert_fill::fill_row(card0, (r == 2) ? kNexp : r, dst);
                const bool ok1 = fnx::expert_fill::fill_row(card1, (r == 2) ? kNexp : r, dst + rb0);
                state[(size_t) r] = (ok0 && ok1) ? kDone : kFailed;
            }
        });
        check(state[2] == kFailed, "6: the row the file cannot answer reports FAILED in parallel too");
        check(state[0] == kDone && state[1] == kDone && state[3] == kDone, "6: the rows around it still answer");
        for (int r : {0, 1, 3}) {
            std::vector<char> solo(rb0, 0);
            if (!fnx::expert_fill::fill_row(card0, r, solo.data())) continue;
            if (std::memcmp(solo.data(), buf.data() + (size_t) r * (rb0 + rb1), rb0) != 0)
                check(false, "6: a neighbour of a failed row keeps the bytes it alone would have written");
        }
        check(!fnx::expert_fill::fill_row(card0, 0, nullptr), "6: a line with no room under it is refused");
        const fnx::expert_fill::RowGeo refused{};
        check(!fnx::expert_fill::fill_row(refused, 0, buf.data()), "6: a refused geometry cuts nothing");
        check(!line_is_filled(false, kFailed, true), "6: a FAILED line is never copied, whoever would have read it");
        check(line_is_filled(true, kFailed, false), "6: a row the bank answered is copied whatever the file said");
    }

    // ---- 7. the split a cluster needs: a wide span keeps its width, and the fan-out keeps its workers
    //         (run/20261227-164227: one run of 512 rows warmed 48.82 GiB on ONE thread, 49,126.7 ms, where the same
    //         pass with the knob off answered 13,431.0 ms over 512 items and 8 threads)
    {
        std::vector<long long> layer;
        for (long long e = 0; e < 512; ++e) layer.push_back(e);
        std::vector<fnx::seat::WarmRun> one;
        fnx::seat::warm_runs(0, layer, [](long long) { return true; }, one);
        check(one.size() == 1 && one[0].count == 512,
              "7: a layer of consecutive experts folds into one run -- the shape that collapsed");

        std::vector<fnx::seat::WarmRun> parts;
        fnx::seat::split_warm_runs(one, 8, 3, parts);
        long long rows = 0, next = one[0].first;
        bool tiles = true, wide = true, owns = true;
        for (const fnx::seat::WarmRun& p : parts) {
            rows += p.count;
            if (p.first != next) tiles = false;
            next += p.count;
            if (p.count < 3) wide = false;
            if (p.owner != one[0].owner) owns = false;
        }
        check(tiles && next == one[0].first + one[0].count,
              "7: the parts tile their run exactly -- no gap, no overlap, nothing named twice");
        check(rows == 512, "7: the parts name the same number of rows the run named");
        check(wide, "7: no part drops under the threshold, so every part is still one wide sequential request");
        check(owns, "7: every part keeps the geometry that answers it");
        check((int) parts.size() >= 8, "7: the fan-out is handed at least as many items as it has workers");

        // the same fan-out, unsplit and split: the workers it actually starts are the whole measurement. The lock is
        // taken INSIDE the body only -- fan_out() runs one range on the calling thread, so a lock held across the
        // call would be taken twice by the same thread and the desk would sit waiting on itself.
        auto workers = [](const std::vector<fnx::seat::WarmRun>& list) {
            std::mutex seen_mtx;
            std::set<std::thread::id> seen;
            fnx::seat::fan_out((int) list.size(), 8, [&](int, int) {
                const std::lock_guard<std::mutex> h(seen_mtx);
                seen.insert(std::this_thread::get_id());
            });
            return (int) seen.size();   // every helper is joined before fan_out() returns
        };
        check(workers(one) == 1, "7: an unsplit run starts one worker -- the collapse the split exists to fix");
        check(workers(parts) == 8, "7: the split parts start all eight workers");

        // a layer whose rows are broken up by promised rows, over two geometries: the parts stay inside their run
        std::vector<fnx::seat::WarmRun> mixed;
        fnx::seat::warm_runs(0, layer, [](long long e) { return e < 200; }, mixed);           // one run of 200
        std::vector<long long> second;
        for (long long e = 300; e < 420; ++e) second.push_back(e);
        fnx::seat::warm_runs(1, second, [](long long) { return true; }, mixed);              // one run of 120, owner 1
        std::vector<fnx::seat::WarmRun> mparts;
        fnx::seat::split_warm_runs(mixed, 8, 3, mparts);
        long long mrows = 0;
        bool inside = true, mwide = true;
        for (const fnx::seat::WarmRun& p : mparts) {
            mrows += p.count;
            if (p.owner == 0 && (p.first >= 200 || p.first + p.count > 200)) inside = false;
            if (p.owner == 1 && (p.first < 300 || p.first + p.count > 420)) inside = false;
            if (p.count < 3) mwide = false;
        }
        check(inside, "7: a part never straddles its run, so a cluster stays inside one mapping");
        check(mrows == 320, "7: the parts of several runs name every row once, across geometries");
        check(mwide, "7: every part of every run keeps the threshold's width");
        check((int) mparts.size() >= 8, "7: several short runs still fill the fan-out");

        // the cases where splitting would only make the parts worse than the rows they warm
        std::vector<fnx::seat::WarmRun> same;
        fnx::seat::split_warm_runs(one, 1, 3, same);
        check(same.size() == 1 && same[0].count == 512, "7: one worker gets the list as it came in");
        std::vector<fnx::seat::WarmRun> tiny;
        fnx::seat::warm_runs(0, std::vector<long long>{0, 1, 2, 3, 4}, [](long long) { return true; }, tiny);
        std::vector<fnx::seat::WarmRun> tparts;
        fnx::seat::split_warm_runs(tiny, 8, 3, tparts);
        check(tparts.size() == 1 && tparts[0].count == 5,
              "7: five rows are not cut into pieces of zero: a list under threads*threshold goes out whole");
        std::vector<fnx::seat::WarmRun> empt;
        fnx::seat::split_warm_runs(std::vector<fnx::seat::WarmRun>{}, 8, 3, empt);
        check(empt.empty(), "7: nothing asked for warms nothing");
        // FNX_ZB_CLUSTER_MIN_ROWS off never reaches the split at all: no count is worth a cluster
        std::vector<fnx::seat::WarmRun> offparts;
        fnx::seat::split_warm_runs(one, 8, 0, offparts);
        check(!fnx::seat::cluster_worth(512, 0), "7: with the knob off no run is warmed as a cluster at all");
        check((int) offparts.size() >= 8, "7: a threshold of 0 still leaves the fan-out enough items");
        bool off_wide = true;
        for (const fnx::seat::WarmRun& p : offparts)
            if (p.count < 1) off_wide = false;
        check(off_wide, "7: no part is empty");
    }

    // ---- 8. the door the grouping has to pass before it may move a range: only a part the geometry will really
    //         read wider joins it, and every row it does not take stays in the piece-by-piece walk.
    //         (run/20261227-211500: FNX_ZB_CLUSTER_MIN_ROWS=3 grouped the two-card mother's layer into parts of
    //         total/threads rows, cluster_hull_fits() refused every one of them -- 1.3545 at layer 0, 1.3176 at
    //         layer 2, logs/tmp/s8a_hull_k.json -- and the grouped walk that was left behind answered "l2pf: slot
    //         rows prewarmed from the file" at 8,191.4 ms off against 17,742.9 ms on, which is that request's whole
    //         +9,059.2 ms of prompt_ms. logs/tmp/s8a_walk_bench.cpp measures the ordering by itself, on the
    //         mother's own row numbers and the engine's own touch_row(): 3,977.8 MiB/s piece-major against
    //         3,312.6 MiB/s grouped, 1.20x, 19,262 minor + 71 major faults becoming 27,027 + 735.)
    {
        std::vector<long long> layer;
        for (long long e = 0; e < kNexp; ++e) layer.push_back(e);

        // the mother's shape: one run of the layer, cut into two parts of eight rows for a two-worker fan-out
        std::vector<fnx::seat::WarmRun> mruns;
        fnx::seat::warm_runs(0, layer, [](long long) { return true; }, mruns);
        std::vector<fnx::seat::WarmRun> mparts;
        fnx::seat::split_warm_runs(mruns, 2, 3, mparts);
        check(mparts.size() == 2 && mparts[0].count == 8, "8: the parts stand ready for the case that needs them");

        std::vector<int> mpick;
        fnx::seat::wide_warm_parts(mparts, 3,
                                   [&](int, long long f, int c) {
                                       return fnx::expert_fill::cluster_hull_fits(card0, f, f + c);
                                   },
                                   mpick);
        check(mpick.empty(), "8: a layer whose hulls the geometry refuses gets no wide part, so the walk stays piece-major");
        bool refused_every = true;
        for (const fnx::seat::WarmRun& r : mparts)
            if (fnx::expert_fill::cluster_hull_fits(card0, r.first, r.first + r.count)) refused_every = false;
        check(refused_every, "8: that empty answer is cluster_hull_fits()'s answer over every part, not a shorter list");

        // one card owning whole matrices: the hull IS the walk, so the parts it split are taken, end to end
        std::vector<int> wpick;
        fnx::seat::wide_warm_parts(mparts, 3,
                                   [&](int, long long f, int c) {
                                       return fnx::expert_fill::cluster_hull_fits(whole, f, f + c);
                                   },
                                   wpick);
        long long wrows = 0;
        bool wide = true, ordered = true;
        for (std::size_t i = 0; i < wpick.size(); ++i) {
            const fnx::seat::WarmRun& r = mparts[(size_t) wpick[i]];
            wrows += r.count;
            if (r.count < 3) wide = false;
            if (i && r.first <= mparts[(size_t) wpick[i - 1]].first) ordered = false;
        }
        check(wpick.size() == 2 && wrows == kNexp, "8: what the picker takes it tiles: no row of the layer twice, none missing");
        check(wide, "8: every part it takes kept the threshold's width");
        check(ordered, "8: the picked parts stay in order, which is what lets the walk skip them as ranges");

        // the picker reads the geometry through fits() and nothing else, so a layer where only ONE of the two cards
        // reads wide takes that card's parts alone -- and a range belongs to one mapping, because the same expert
        // number in the next card's mapping is a different range of bytes
        std::vector<fnx::seat::WarmRun> runs2;
        fnx::seat::warm_runs(0, layer, [](long long) { return true; }, runs2);
        fnx::seat::warm_runs(1, layer, [](long long) { return true; }, runs2);
        std::vector<fnx::seat::WarmRun> parts2;
        fnx::seat::split_warm_runs(runs2, 2, 3, parts2);
        std::vector<int> pick2;
        fnx::seat::wide_warm_parts(parts2, 3,
                                   [&](int owner, long long f, int c) {
                                       return fnx::expert_fill::cluster_hull_fits(owner == 0 ? card0 : whole, f, f + c);
                                   },
                                   pick2);
        check(pick2.size() == 1 && parts2[(size_t) pick2[0]].owner == 1,
              "8: only the geometry that reads wide gets a part, and the refused one keeps its rows");

        // the caller's coverage test, in the caller's own shape (l2_pf.cu compares the mapping POINTER as well as the
        // range): every row of the layer is answered exactly once -- one wide span, or one narrow walk
        int covered = 0, walked = 0;
        for (long long e = 0; e < kNexp; ++e)
            for (int owner = 0; owner < 2; ++owner) {
                const fnx::expert_fill::RowGeo* g = owner == 0 ? &card0 : &whole;
                bool in_wide = false;
                for (const int i : pick2) {
                    const fnx::seat::WarmRun& r = parts2[(size_t) i];
                    const fnx::expert_fill::RowGeo* wg = r.owner == 0 ? &card0 : &whole;
                    if (g == wg && e >= r.first && e < r.first + r.count) {
                        in_wide = true;
                        break;
                    }
                }
                if (in_wide) ++covered; else ++walked;
            }
        check(covered == kNexp && walked == kNexp,
              "8: a wide range names one mapping's rows only; the other card's same numbers stay in the walk");

        // the threshold still rules: a run below it is not taken however dense it is, and with the knob off the
        // picker never runs at all
        std::vector<fnx::seat::WarmRun> two;
        fnx::seat::warm_runs(0, std::vector<long long>{0, 1}, [](long long) { return true; }, two);
        std::vector<int> tpick;
        fnx::seat::wide_warm_parts(two, 3, [&](int, long long f, int c) { return fnx::expert_fill::cluster_hull_fits(whole, f, f + c); }, tpick);
        check(tpick.empty(), "8: two rows are below the threshold, dense as they are");
        fnx::seat::wide_warm_parts(two, 1, [&](int, long long f, int c) { return fnx::expert_fill::cluster_hull_fits(whole, f, f + c); }, tpick);
        check(tpick.size() == 1, "8: the same run at a threshold of 1 is taken");
        fnx::seat::wide_warm_parts(two, 0, [&](int, long long f, int c) { return fnx::expert_fill::cluster_hull_fits(whole, f, f + c); }, tpick);
        check(tpick.empty(), "8: with FNX_ZB_CLUSTER_MIN_ROWS off the picker takes nothing, so the fill never leaves its old road");
        fnx::seat::wide_warm_parts(std::vector<fnx::seat::WarmRun>{}, 3, [&](int, long long, int) { return true; }, tpick);
        check(tpick.empty(), "8: nothing asked for clears the list rather than keeping the last layer's answer");
    }

    std::printf("zb_cluster_fill_test: %d check(s) failed\n", g_fail);
    return g_fail ? 1 : 0;
}
