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
//      keep their narrow bytes -- while hint_cluster() and hint_row(), the non-blocking MADV_WILLNEED twins used by
//      FNX_ZB_LOOKAHEAD, answer over the same ranges and keep the hull the walk turns down.
//   5. The cut a window does -- one row's two card slices, back to back in one page-locked line -- lands byte for byte
//      the same whether one thread walks it or the rows are spread over eight.
//   6. Fail-closed: a row the geometry cannot answer reports FAILED in parallel exactly where it would have failed
//      alone, leaves its neighbours' bytes alone, and is never copied.
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <string>
#include <vector>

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

    std::printf("zb_cluster_fill_test: %d check(s) failed\n", g_fail);
    return g_fail ? 1 : 0;
}
