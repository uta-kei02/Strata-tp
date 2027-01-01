// Step 8z generalized M1, on the CPU alone: the host-RAM planner (engine/src/tpopt/tp_opt.hpp's fnx::mem) and the
// short-pass gate's cost model (engine/src/split/src/l2_pf_min_rows.hpp). No engine, no card, no thread -- both are
// pure functions whose inputs a test hands in, which is the whole point of separating them from the /proc read.
//
// Why the planner is a new function at all, and what this test proves about it: the box's allowance used to be
//     allow = min(MemAvailable, cap - (MemTotal - MemAvailable))            tp_opt.hpp:102-107
// and both terms treat this process's own memory as somebody else's debt. A clean page cache is reclaimable and the
// kernel says so through MemAvailable, so the cache is charged once for not being available and once more for being
// ours; and on a machine with more RAM than the ceiling (128 GiB under a 112 GiB cgroup, 61 GiB under 56) the whole
// difference between the two numbers is subtracted as well. The probe caught that arithmetic refusing a start it
// should have taken: "host RAM ceiling 56.0 GiB ... 15.9 GiB is left, and this start needs 12.0 + 4.0 = 16.0 GiB",
// on a box that had 20.9 GiB available at that instant (logs/tmp/s8z_tier1_ple_oculink_probe.txt:23). The desk below
// runs the same snapshots through the old expression and the new one, and checks the refusal disappears -- the four
// machines of logs/tmp/s8z_generalized_design_spec.md §2.3, plus the two boundaries that formula was built to get
// right: a warm page cache nobody may be billed for twice, and a PLE so large only a prefix of it can ever lock.
//
// The gate is proved the same way: the four model shapes of §3.3 come out of one function with only NEXP and TOPK
// changed, the three values of the FNX_L2_PF_MIN_ROWS contract resolve to three different behaviours, and the
// classic default (FNX_ZERO_BOOT=0) resolves to a gate of zero rows -- the one answer that cannot change a byte of
// what a classic build used to plan.
#include "../../tpopt/tp_opt.hpp"
#include "../src/l2_pf_min_rows.hpp"

#include <cstdio>
#include <string>
#include <vector>

namespace {

int fails = 0;

void check(bool ok, const std::string& what) {
    if (!ok) {
        ++fails;
        std::printf("  FAIL: %s\n", what.c_str());
    }
}

// about-equal, in GiB: every figure here is a share of a machine, so 0.01 GiB is a rounding, not a decision
bool nearg(double got, double want) { return got > want - 0.011 && got < want + 0.011; }

const double MIB = 1.0 / 1024.0;   // MiB -> GiB, the unit the design's tables are written in
const double TOK = 322.1 * MIB;    // token_embd.weight, dims [2560, 248320] IQ4_XS
const double PLE = 27466.0 * MIB;  // per_layer_token_embd.weight, dims [160, 320001536] IQ4_NL

// the expression the boot has been deciding with, kept here so the fix is measured against the thing it replaced
// rather than against a description of it
double old_allowance_gib(double total, double avail, double cap) {
    const double room = cap - (total - avail);
    return avail < room ? avail : room;
}

fnx::mem::MemSnap snap(double total, double avail, double self, double cgroup) {
    fnx::mem::MemSnap m;
    m.mem_total_gib = total, m.mem_avail_gib = avail, m.self_nonreclaimable_gib = self, m.cgroup_mem_max_gib = cgroup;
    return m;
}

fnx::mem::ModelSnap model(double tok, double ple, int ncard) {
    fnx::mem::ModelSnap d;
    d.tok_embd_gib = tok, d.ple_gib = ple, d.ncard = ncard;
    return d;
}

// (A) the box this was measured on: 61 GiB of RAM under a 56 GiB ceiling, PLE tables, two cards, and the probe's own
// MemAvailable / VmLck-plus-anon figures at the instant the guard refused the start
void desk_a() {
    const fnx::mem::MemSnap m = snap(61.0, 20.9, 24.5, 56.0);
    const fnx::mem::PlanEnv e;   // everything auto
    const fnx::mem::Plan p = fnx::mem::plan(m, model(TOK, PLE, 2), e);
    check(p.known, "A: the snapshot is readable");
    check(nearg(p.cap_eff, 56.0) && nearg(p.hard, 56.0), "A: cap 56.0, and 61.0 of RAM cannot lift it");
    check(nearg(p.self, 24.5) && nearg(p.others, 15.6), "A: others 15.6 = 61.0 - 20.9 - 24.5, self not billed twice");
    check(nearg(p.room, 40.4), "A: room 40.4 where the old expression answered 15.9");
    check(nearg(p.anon, 2.24), "A: anon 2.24 = 4% of the ceiling");
    check(nearg(p.l3_total, 8.4) && nearg(p.l3_per_card, 4.2), "A: l3 8.4 total, 4.2 on each of two cards");
    check(nearg(p.mlock, 27.14) && !p.partial_tables, "A: the whole 27.14 GiB of tables locks, so embed has nothing left to fault");
    check(nearg(p.need, 37.78) && nearg(p.left, 2.62) && !p.refused, "A: need 37.78 fits, so the boot goes ahead");
    check(!p.l3_grew, "A: 2.62 GiB left is under the 8 GiB that would deepen the pool");

    // the start the probe was turned away for: MLOCK_MAX_GIB=24 with L3_CAP_MIB=6144 a card. The old guard read
    // "15.9 GiB is left ... needs 12.0 + 4.0 = 16.0" and refused (probe:23); the plan says the same boot fits.
    fnx::mem::PlanEnv named;
    named.mlock_gib = 24.0, named.l3_cap_mib = 6144.0;
    const fnx::mem::Plan n = fnx::mem::plan(m, model(TOK, PLE, 2), named);
    check(nearg(n.l3_total, 12.0) && nearg(n.l3_per_card, 6.0), "A-named: the knob is per card, so 6144 MiB buys 12 GiB of account");
    check(nearg(n.mlock, 24.0) && n.partial_tables, "A-named: a named 24 GiB locks 24 of 27.14 and says the tables are partial");
    check(nearg(n.need, 38.24) && !n.refused, "A-named: need 38.24 against room 40.4 -- the start the old ruler refused");
    check(old_allowance_gib(61.0, 20.9, 56.0) < 16.0, "A-named: and the expression it replaces really did answer under 16.0");

    // a warm GGUF cache: MemAvailable is high because 30 GiB of clean cache can be dropped, and our own pinned 24.5
    // GiB must not be charged against that a second time
    const fnx::mem::Plan warm = fnx::mem::plan(snap(61.0, 55.0, 24.5, 56.0), model(TOK, PLE, 2), e);
    check(nearg(warm.others, 0.0) && nearg(warm.room, 56.0),
          "A-warm: a box whose shortfall is smaller than what we hold owes nothing, so room is the whole ceiling");
    check(old_allowance_gib(61.0, 55.0, 56.0) < warm.room - 5.0,
          "A-warm: and the old expression would have taken 6 GiB of that back as a debt");

    // a PLE four times the room: only a prefix locks, and that is a warning rather than a refused boot
    const fnx::mem::Plan huge = fnx::mem::plan(m, model(TOK, 103.0, 2), e);
    check(huge.partial_tables && nearg(huge.mlock, 29.76), "A-hugePLE: 29.76 of 103.31 GiB locks, and the plan says so");
    check(nearg(huge.need, 40.40) && !huge.refused, "A-hugePLE: the plan spends the room exactly and does not refuse");

    // a box with almost nothing left: an auto plan gives the tables back until it fits, so it degrades rather than
    // refusing -- the tables come out partial and the line says so, which is the §2.3 "break down, do not refuse" rule
    const fnx::mem::Plan tight = fnx::mem::plan(snap(61.0, 3.0, 24.5, 56.0), model(TOK, PLE, 2), e);
    check(nearg(tight.room, 22.5) && nearg(tight.mlock, 11.86) && tight.partial_tables,
          "A-tight: 22.5 of room leaves 11.86 for the tables after the pool and the anonymous set, and says it is a prefix");
    check(nearg(tight.need, 22.5) && !tight.refused, "A-tight: an auto plan spends the room exactly and boots anyway");
    // a refusal is still a refusal, and it belongs to a number the operator named: the same box with MLOCK=24
    fnx::mem::PlanEnv named_tight;
    named_tight.mlock_gib = 24.0;
    const fnx::mem::Plan refused = fnx::mem::plan(snap(61.0, 3.0, 24.5, 56.0), model(TOK, PLE, 2), named_tight);
    check(nearg(refused.need, 34.64) && refused.refused, "A-tight-named: a named 24 GiB the box cannot pay is refused, not swallowed");
    fnx::mem::PlanEnv loose;
    loose.strict = false;
    check(!fnx::mem::plan(snap(61.0, 3.0, 24.5, 56.0), model(TOK, PLE, 2), loose).refused,
          "A-tight-named: without strict the same plan reports the figures and refuses nothing");
    // the pool alone will not fit: that is the one shape an auto plan cannot shrink its way out of
    const fnx::mem::Plan gone = fnx::mem::plan(snap(61.0, 2.0, 0.0, 56.0), model(TOK, PLE, 2), e);
    check(gone.room < 0.0 && gone.mlock == 0.0 && gone.refused, "A-empty: when even the pool and the anon set do not fit, the answer is a refusal");

    // /proc unread (a container without it): no verdict, and never a refusal over a number that could not be read
    const fnx::mem::Plan blind = fnx::mem::plan(snap(0.0, 0.0, 0.0, 0.0), model(TOK, PLE, 2), e);
    check(!blind.known && !blind.refused, "blind: an unread MemTotal plans nothing and refuses nothing");
    check(fnx::mem::plan_line(blind).find("unread") != std::string::npos, "blind: and the line says it could not read");
    const std::string line = fnx::mem::plan_line(p);
    check(line.find("room 40.4") != std::string::npos && line.find("(auto)") != std::string::npos &&
              line.find("-> ok") != std::string::npos,
          "A: the boot line names the inputs and the answer: " + line);
}

// (B) a big machine: 128 GiB under a 112 GiB ceiling. The old expression subtracts the whole 16 GiB difference as if
// somebody else were holding it; the plan spends 112, hands the idle room to the pool, and still locks all 27.14 GiB.
void desk_b() {
    fnx::mem::PlanEnv e;
    e.cap_gib = 112.0;   // the operator's ceiling on that box: the plan takes the smaller of this and the cgroup
    const fnx::mem::Plan p = fnx::mem::plan(snap(128.0, 120.0, 4.0, 112.0), model(TOK, PLE, 2), e);
    check(nearg(p.cap_eff, 112.0) && nearg(p.hard, 112.0), "B: the ceiling 112 wins over the 128 of RAM");
    fnx::mem::PlanEnv small;
    check(nearg(fnx::mem::plan(snap(128.0, 120.0, 4.0, 112.0), model(TOK, PLE, 2), small).cap_eff, 56.0),
          "B: and an operator who left the ceiling at 56 spends 56, not the 112 the cgroup allows");
    check(nearg(p.others, 4.0) && nearg(p.room, 108.0), "B: others 4.0 (not 16.0), so room 108.0");
    check(nearg(p.anon, 4.48), "B: anon 4.48 = 4% of 112");
    check(p.l3_grew && nearg(p.l3_total, 24.0) && nearg(p.l3_per_card, 12.0),
          "B: the idle room deepens the pool once, to the 0.30 * hard bound of 24.0 (12.0 a card)");
    check(nearg(p.mlock, 27.14) && !p.partial_tables, "B: the tables lock in full");
    check(nearg(p.need, 55.62) && !p.refused, "B: need 55.62 against 108.0");
}

// (C) a small machine with no PLE on one card: the tables are 322.1 MiB, so they always fit, whatever the box.
void desk_c() {
    const fnx::mem::Plan p = fnx::mem::plan(snap(32.0, 28.0, 2.0, 28.0), model(TOK, 0.0, 1), fnx::mem::PlanEnv());
    check(nearg(p.cap_eff, 28.0) && p.cgroup_bound, "C: the cgroup's 28 is the ceiling");
    check(nearg(p.room, 26.0) && nearg(p.anon, 1.5), "C: room 26.0, and the 1.5 GiB anon floor rather than 4% of a small box");
    check(p.l3_grew && nearg(p.l3_total, 8.4) && nearg(p.l3_per_card, 8.4), "C: one card, so the pool's 8.4 is that card's cap");
    check(nearg(p.mlock, TOK) && !p.partial_tables, "C: a PLE-less model's tok_embd always locks whole");
    check(nearg(p.need, 10.21) && !p.refused, "C: need 10.21 against 26.0");
}

// (D) one 24 GiB GPU on a 64 GiB box: the same arithmetic, no ceiling fight at all.
void desk_d() {
    const fnx::mem::Plan p = fnx::mem::plan(snap(64.0, 58.0, 3.0, 0.0), model(TOK, 0.0, 1), fnx::mem::PlanEnv());
    check(nearg(p.cap_eff, 56.0) && !p.cgroup_bound, "D: no cgroup, so the operator's 56 stands");
    check(nearg(p.room, 53.0) && nearg(p.anon, 2.24), "D: room 53.0");
    check(p.l3_grew && nearg(p.l3_total, 16.8) && nearg(p.l3_per_card, 16.8), "D: the pool takes the idle room up to 0.30 * hard");
    check(nearg(p.need, 19.35) && !p.refused, "D: need 19.35 against 53.0");
}

// the two-stage lock budget: memlock.hpp:153-170 hands a budget out in parts order and stops at the budget, which
// is why an 8 GiB cap with PLE first buys 8 GiB of PLE and none of tok_embd. The floors are what let the order stay
// as its own comment insists (2,996 tokens/s against 160) while the token row still cannot starve.
void lock_desk() {
    const unsigned long long MiBb = 1024ULL * 1024ULL * 1024ULL / 1024ULL;
    const unsigned long long tok_b = 322ULL * MiBb;
    const unsigned long long ple_b = 26822ULL * MiBb;
    std::vector<fnx::mem::LockSlice> parts;
    parts.push_back({"ple_table", ple_b, 0});
    parts.push_back({"tok_embd", tok_b, fnx::mem::tok_floor_bytes(tok_b)});
    std::vector<unsigned long long> t;

    const unsigned long long eight = 8ULL * 1024ULL * MiBb;
    const unsigned long long got8 = fnx::mem::plan_lock_two_stage(eight, parts, t);
    check(t[1] == tok_b, "lock 8 GiB: tok_embd keeps its whole floor, whatever the list puts first");
    check(t[0] == eight - tok_b && got8 == eight, "lock 8 GiB: the rest of the budget follows the old prefix rule, to the byte");
    check(t[0] % fnx::mem::kPlanLockPage == 0 && t[1] % fnx::mem::kPlanLockPage == 0, "lock 8 GiB: every target is page-sized");

    const unsigned long long two_hundred = 200ULL * MiBb;
    fnx::mem::plan_lock_two_stage(two_hundred, parts, t);
    check(t[1] == two_hundred && t[0] == 0, "lock 200 MiB: the small table is first out of a starving budget, not last");

    fnx::mem::plan_lock_two_stage(0, parts, t);
    check(t[0] == 0 && t[1] == 0, "lock 0: nothing is planned, and nothing is thrown");

    const unsigned long long plenty = 40ULL * 1024ULL * MiBb;
    const unsigned long long got_all = fnx::mem::plan_lock_two_stage(plenty, parts, t);
    check(t[0] == ple_b && t[1] == tok_b && got_all == ple_b + tok_b,
          "lock 40 GiB: a budget bigger than both parts locks both parts and no more");

    // the floor is capped at 1 GiB, so a build whose tok_embd is carried wider (a Q8_0 twin, a bigger vocabulary)
    // still leaves the PLE a share instead of handing the whole budget to the floor
    check(fnx::mem::tok_floor_bytes(322ULL * MiBb) == 322ULL * MiBb, "floor: this build's 322 MiB table is its own floor");
    check(fnx::mem::tok_floor_bytes(4096ULL * MiBb) == 1024ULL * MiBb, "floor: and the cap is 1 GiB, not the table");
}

// the short-pass gate: four model shapes, one function, and the contract's three values
void gate_desk() {
    struct Want {
        int nexp, topk, rows, floor_rows, cap_rows;
    } wants[] = {{512, 10, 102, 102, 409}, {64, 6, 21, 21, 85}, {128, 8, 32, 32, 128}, {256, 8, 64, 64, 256}};
    for (const Want& w : wants) {
        const fnx::l2pf::GateShape g = fnx::l2pf::auto_gate_shape(w.nexp, w.topk, 16, 0.5);
        check(g.rows == w.rows, "gate " + std::to_string(w.nexp) + "/" + std::to_string(w.topk) +
                                    ": rows " + std::to_string(g.rows) + " want " + std::to_string(w.rows));
        check(g.floor_rows == w.floor_rows && g.cap_rows == w.cap_rows,
              "gate " + std::to_string(w.nexp) + "/" + std::to_string(w.topk) + ": the structural bounds are max(MAXT, 2N/K) and min(1024, 8N/K)");
        check(g.floored, "gate " + std::to_string(w.nexp) + "/" + std::to_string(w.topk) +
                             ": the shape is bound by the structure, which is what §3.3 predicts for these sizes");
    }
    // the two ends of p_cold, and the concentration the probe measured, all in one place: fewer cold experts means a
    // longer pass before the stream pays, which is the direction the formula has to move in
    const int all_cold = fnx::l2pf::auto_min_rows(512, 10, 16, 1.0);
    const int half_cold = fnx::l2pf::auto_min_rows(512, 10, 16, 0.5);
    const int none_cold = fnx::l2pf::auto_min_rows(512, 10, 16, 0.0);
    check(all_cold <= half_cold && half_cold < none_cold,
          "gate: a layer with fewer cold experts needs a longer pass -- " + std::to_string(all_cold) + " <= " +
              std::to_string(half_cold) + " < " + std::to_string(none_cold));
    const int k034 = fnx::l2pf::auto_min_rows(512, 10, 16, 0.5, 0.30, 0.842, 1.144, 0.34);
    check(k034 > half_cold, "gate: and concentrated routing (the probe's kappa 0.34) asks for a longer pass too");
    check(fnx::l2pf::auto_min_rows(512, 10, 16, 0.5) == fnx::l2pf::auto_min_rows(512, 10, 16, 0.5),
          "gate: the same inputs give the same answer, pass after pass (M1 keeps the EMA out on purpose)");
    check(fnx::l2pf::auto_min_rows(0, 0, 16, 0.5) == 16 && fnx::l2pf::auto_min_rows(8, 10, 16, 0.5) == 16,
          "gate: a shape the model does not have keeps the MAXT floor this build has always had");

    // p_cold measured off the cards' own tables, with the tier's own predicate: two cards, one layer of four experts,
    // held everywhere / held on one card only / held nowhere
    const int card0[4] = {3, 4, -1, 5}, card1[4] = {7, -1, 2, -1};
    const int* slots[2] = {card0, card1};
    const int* missing[2] = {nullptr, card1};
    const double held_one = fnx::l2pf::cold_fraction(slots, 2, 1, 4);
    check(nearg(held_one, 0.75), "gate p_cold: an expert in both cards' slots is not cold, and one card is not enough (1 cold of 4)");
    check(nearg(fnx::l2pf::cold_fraction(nullptr, 2, 1, 4), 1.0) &&
              nearg(fnx::l2pf::cold_fraction(missing, 2, 1, 4), 1.0) &&
              nearg(fnx::l2pf::cold_fraction(slots, 0, 1, 4), 1.0),
          "gate p_cold: a card whose tables were never handed over holds nothing, so every row is cold -- the same answer "
          "the tier's own in_l1 gives, and the direction that streams sooner");
    check(nearg(fnx::l2pf::cold_fraction(slots, 2, 0, 4), 0.0), "gate p_cold: no layers to ask about is no share at all");

    // the contract's three values, and the classic default
    const fnx::l2pf::GateCfg off = fnx::l2pf::parse_gate_cfg("0", true);
    check(off.mode == fnx::l2pf::kGateOff && off.manual == 0, "gate 0: off, and the only rows bound left is MAXT");
    const fnx::l2pf::GateCfg man = fnx::l2pf::parse_gate_cfg("256", true);
    check(man.mode == fnx::l2pf::kGateManual && man.manual == 256, "gate 256: manual, and compared as written");
    check(fnx::l2pf::parse_gate_cfg("auto", true).mode == fnx::l2pf::kGateAuto &&
              fnx::l2pf::parse_gate_cfg("AUTO", true).mode == fnx::l2pf::kGateAuto &&
              fnx::l2pf::parse_gate_cfg("-1", true).mode == fnx::l2pf::kGateAuto,
          "gate auto / AUTO / -1: all three ask the model");
    check(fnx::l2pf::parse_gate_cfg(nullptr, true).mode == fnx::l2pf::kGateAuto,
          "gate unset: auto under a zero boot, which is the default an operator gets without naming anything");
    check(fnx::l2pf::parse_gate_cfg("", true).mode == fnx::l2pf::kGateAuto, "gate empty: the same, under a zero boot");
    const fnx::l2pf::GateCfg cl_unset = fnx::l2pf::parse_gate_cfg(nullptr, false);
    const fnx::l2pf::GateCfg cl_empty = fnx::l2pf::parse_gate_cfg("", false);
    check(cl_unset.mode == fnx::l2pf::kGateOff && cl_empty.mode == fnx::l2pf::kGateOff,
          "classic: unset or empty is no gate at all, which is the byte-for-byte promise");
    const fnx::l2pf::GateCfg junk = fnx::l2pf::parse_gate_cfg("twelve", true);
    check(junk.mode == fnx::l2pf::kGateAuto && junk.garbage, "gate junk: auto, and the caller is told it was a spelling");
    check(fnx::l2pf::parse_gate_cfg("12x", false).mode == fnx::l2pf::kGateOff,
          "classic junk: still no gate -- a typo cannot start gating a classic run");

    // the lines an operator reads: §3.4's format, and the two other shapes of it
    const fnx::l2pf::GateShape g = fnx::l2pf::auto_gate_shape(512, 10, 16, 0.456);
    fnx::l2pf::GateCfg auto_cfg;
    auto_cfg.mode = fnx::l2pf::kGateAuto, auto_cfg.raw = "auto";
    const std::string line = fnx::l2pf::gate_line(auto_cfg, &g);
    check(line.find("short-pass gate auto: rows<102 streams nothing") != std::string::npos &&
              line.find("NEXP=512 TOPK=10 p_cold=0.456") != std::string::npos &&
              line.find("[FNX_L2_PF_MIN_ROWS=auto]") != std::string::npos,
          "gate line: it names the answer, the inputs and the knob: " + line);
    fnx::l2pf::GateCfg man_cfg;
    man_cfg.mode = fnx::l2pf::kGateManual, man_cfg.manual = 256, man_cfg.raw = "256";
    check(fnx::l2pf::gate_line(man_cfg, &g).find("rows<256 streams nothing") != std::string::npos,
          "gate line: manual says where the floor is");
    fnx::l2pf::GateCfg off_cfg;
    off_cfg.mode = fnx::l2pf::kGateOff, off_cfg.raw = "0";
    check(fnx::l2pf::gate_line(off_cfg, &g).find("rows<16 = MAXT is the only floor") != std::string::npos,
          "gate line: off says what is left, which is the bound this build has always had");
}

// A gate about a machine that has not seated its cards is a gate about a cold start, and the 2026-12-31 8010 boot is
// the record of what taking one cost: the 64-token warm-up measured p_cold = 1.000 (no expert of any layer held by
// BOTH cards, while each card was half full -- cold_fraction() asks over both, l2_fill_order.hpp:140), the auto answer
// froze 102 rows for the life of the process, the warm pass streamed nothing, printed "hands 512 back to cards that
// hold no copy of them" for every layer, and died writing those seats (grow_state_8010/strata-tp.log:33179-33188,
// grow_8010.log:22323 exit=1). The desk feeds the same measurements to the pure decision and asks for the two answers
// that bug needs: do not bypass, and do not decide yet.
void gate_waits_for_a_seated_machine() {
    const fnx::l2pf::GateCfg au = fnx::l2pf::parse_gate_cfg("auto", true);

    // ① the boot's own state: nothing seated
    fnx::l2pf::GateShape sh;
    const fnx::l2pf::GateDecision cold = fnx::l2pf::gate_decide(au, 512, 10, 16, 1.000, &sh);
    check(cold.rows == 0, "an unseated auto answer bypasses nothing: rows 0 is false for every pass");
    check(!cold.frozen, "an unseated auto answer is not the run's answer -- freezing it is the bug");
    check(sh.rows == 0 && sh.nexp == 0, "and it fills no shape, because no threshold was taken");

    // ② the probe's working state: L1 seated, p_cold 0.46, and the 69-token short pass that should bypass
    const fnx::l2pf::GateDecision warm = fnx::l2pf::gate_decide(au, 512, 10, 16, 0.46, &sh);
    check(warm.frozen, "a seated pass decides once, so every later pass plans against one number");
    check(warm.rows == 102, "512 experts / top-10 at p_cold 0.46 answers the coupon floor, 102 rows");
    check(69 < warm.rows, "the probe's 69-token pass is under it, which is the bypass 7.86 s was measured on");
    check(sh.p_cold > 0.45 && sh.p_cold < 0.47, "the boot line names the p_cold it was fed, not the warm-up's 1.000");
    const fnx::l2pf::GateDecision edge = fnx::l2pf::gate_decide(au, 512, 10, 16, 0.949, &sh);
    check(edge.frozen && edge.rows == 102, "a run that reaches just under the ceiling decides at once");

    // ③ the ceiling itself -- the same 0.95 auto_gate_shape() puts on the share a pass can win
    check(!fnx::l2pf::cards_seated(0.95), "0.95 is not seated: above it the coupon model has no answer anyway");
    check(fnx::l2pf::cards_seated(0.9499), "and just under it, it is");
    check(fnx::l2pf::cards_seated(0.46), "a working two-card run is seated");
    check(!fnx::l2pf::cards_seated(1.0), "an empty arena is not");

    // the two answers that ask the machine nothing still decide immediately -- classic especially
    const fnx::l2pf::GateCfg man = fnx::l2pf::parse_gate_cfg("256", true);
    const fnx::l2pf::GateDecision md = fnx::l2pf::gate_decide(man, 512, 10, 16, 1.000, &sh);
    check(md.frozen && md.rows == 256, "manual freezes on the spot, seated or not");
    const fnx::l2pf::GateCfg off = fnx::l2pf::parse_gate_cfg("0", true);
    const fnx::l2pf::GateDecision od = fnx::l2pf::gate_decide(off, 512, 10, 16, 1.000, &sh);
    check(od.frozen && od.rows == 0, "off freezes on the spot: rows 0 forever, the plan of the build before M1");
    const fnx::l2pf::GateCfg cl = fnx::l2pf::parse_gate_cfg("", false);   // classic, unset
    const fnx::l2pf::GateDecision cd = fnx::l2pf::gate_decide(cl, 512, 10, 16, 1.000, &sh);
    check(cd.frozen && cd.rows == 0, "classic is off whatever the machine says: it is never asked");

    // the one line a waiting run says, and only that one
    const std::string wl = fnx::l2pf::wait_line(au, 1.000);
    check(wl.find("not deciding yet") != std::string::npos, "a waiting run says it is waiting");
    check(wl.find("p_cold=1.000") != std::string::npos, "... and names the measurement it refused to freeze");
    check(wl.find("[FNX_L2_PF_MIN_ROWS=auto]") != std::string::npos, "... and the environment that asked for it");
}

}  // namespace

int main() {
    desk_a();
    desk_b();
    desk_c();
    desk_d();
    lock_desk();
    gate_desk();
    gate_waits_for_a_seated_machine();
    std::printf("generalized_m1_test: %s (%d failures)\n", fails ? "FAILED" : "ok", fails);
    return fails ? 1 : 0;
}
