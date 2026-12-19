//  How a prompt read cuts itself into Prefill passes, and what a tail too short to stream costs a zero boot: on the
//  CPU alone (src/zero_boot.hpp).
//
//  A read cuts its rows at every message boundary it finds and leaves a checkpoint at each one (src/session.cpp).
//  Under a zero boot the tier streams a pass of MAXT rows or more and answers a shorter one out of the cards' own
//  seats, while prefill.cu stages whatever a pass did not stream -- so the ~11 rows that sit behind a ChatML header
//  became, on l_zb1, 94 cold reads of 24.13 GiB (~9.5 s of OCuLink for a row and a half of compute) at the end of
//  every request, however long it was: a 99-token prompt and a 12,831-token one both paid exactly 94 calls.
//
//  merge_short_tails() is that cut: trailing boundaries nearer to the last row than the tail floor come out of the
//  read's list, and the read's caller then leaves its checkpoint at the last row instead. What the desk can put on
//  the table:
//
//    1. which boundaries survive the merge -- the first message's (`root`) never drops, the rest only when they are
//       far enough from the last row, and a floor of 1 or below drops nothing at all (off a zero boot).
//    2. the two defaults, and the streaming floor they are chosen against.
//    3. the read itself, replayed both ways: the rows it hands the engine are the same rows in the same order either
//       way (so the targets each row learns from cannot move), it is the count of passes and the position of one
//       checkpoint that change, and what survives is a reuse point no smaller than the one that was dropped.
//
//  Nothing here reaches a GPU, a file, or a running engine.
#include <cstddef>
#include <cstdio>
#include <algorithm>
#include <cstdlib>
#include <string>
#include <utility>
#include <vector>

#include "../src/zero_boot.hpp"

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

// ---------------------------------------------------------------- 1. which boundaries survive
void t1_which_boundaries_survive() {
    // the shape l_zb1 measured: one message boundary 11 rows before the last row of a 99-token read
    std::vector<size_t> cps = {87};
    check(fnx::seat::merge_short_tails(cps, 98, 0, 512), "1: an 11-row tail was not merged");
    check(cps.empty(), "1: a merged tail left a boundary behind");

    // far enough from the last row, and the boundary stays exactly where it was
    cps = {87};
    check(!fnx::seat::merge_short_tails(cps, 1087, 0, 512), "1: a 1000-row tail was merged away");
    check(cps.size() == 1 && cps[0] == 87, "1: a kept boundary moved");

    // the floor's own edge: a tail of exactly the floor is kept, one row shorter is merged
    cps = {512};
    check(!fnx::seat::merge_short_tails(cps, 1024, 0, 512), "1: a tail exactly as long as the floor was merged");
    cps = {513};
    check(fnx::seat::merge_short_tails(cps, 1024, 0, 512), "1: a tail a row under the floor was kept");
    check(cps.empty(), "1: a merged tail left a boundary behind");

    // several boundaries bunched at the end: all of them come out, and the first message's stops the walk
    cps = {500, 900, 1000};
    check(fnx::seat::merge_short_tails(cps, 1024, 0, 512), "1: a bunched tail was not merged");
    check(cps.size() == 1 && cps[0] == 500, "1: a bunched tail merged past the boundary that has room");
    cps = {200, 990, 1010};
    check(fnx::seat::merge_short_tails(cps, 1024, 200, 512), "1: a tail over a first message was not merged");
    check(cps.size() == 1 && cps[0] == 200, "1: the walk went past the first message's boundary");

    // `root` last with nothing but it after it: the first message is parked on its own however short what follows is,
    // so that read keeps its two passes
    cps = {1500};
    check(!fnx::seat::merge_short_tails(cps, 1511, 1500, 512), "1: the first message's boundary was merged away");
    check(cps.size() == 1 && cps[0] == 1500, "1: the first message's boundary moved");
    cps = {400, 1500};
    check(!fnx::seat::merge_short_tails(cps, 1511, 1500, 512), "1: a root at the end made the walk drop something else");
    check(cps.size() == 2 && cps[0] == 400 && cps[1] == 1500, "1: a read that merged nothing changed its boundaries");

    // a floor of 1 or below drops nothing, which is what off a zero boot means: every case above, unchanged. The
    // floor is a row count, and the knob's negatives are clamped to 1 before they get here (prompt_tail_min).
    struct Case { std::vector<size_t> cps; size_t body, root; };
    Case kCases[] = {
        {{87}, 98, 0}, {{500, 900, 1000}, 1024, 0}, {{200, 990, 1010}, 1024, 200},
        {{1500}, 1511, 1500}, {{}, 98, 0}, {{98}, 98, 0},
    };
    for (Case& c : kCases) {
        for (size_t floor : {(size_t) 1, (size_t) 0}) {
            const std::vector<size_t> before = c.cps;
            check(!fnx::seat::merge_short_tails(c.cps, c.body, c.root, (size_t) floor),
                  "1: a floor of 1 or below merged a boundary");
            check(c.cps == before, "1: a floor of 1 or below changed the read's boundaries");
        }
    }

    // the degenerate lists: nothing to merge, and a boundary already sitting on the last row (the read's own end,
    // which the caller adds after the merge -- it is never nearer to the last row than the floor)
    cps = {};
    check(!fnx::seat::merge_short_tails(cps, 98, 0, 512), "1: an empty boundary list answered a merge");
    check(cps.empty(), "1: an empty boundary list grew");
    cps = {98};
    check(!fnx::seat::merge_short_tails(cps, 98, 0, 512), "1: the last row itself was merged away");
    check(cps.size() == 1 && cps[0] == 98, "1: the last row moved");
    cps = {99};
    check(!fnx::seat::merge_short_tails(cps, 98, 0, 512), "1: a boundary past the last row was merged away");

    // what survives is always sorted, unique and below the last row, and always at least the floor away from it:
    // every boundary below, every floor, on a read 4,096 rows long with a boundary every 7 rows
    for (size_t floor = 1; floor <= 1200; floor += 7) {
        std::vector<size_t> all;
        for (size_t b = 7; b < 4096; b += 7) all.push_back(b);
        std::vector<size_t> out = all;
        fnx::seat::merge_short_tails(out, 4096, 1024, floor);
        check(std::equal(out.begin(), out.end(), all.begin()), "1: the merge did not only take boundaries off the end");
        if (floor <= 1) check(out == all, "1: a floor of 1 merged something");
        for (size_t b : out) {
            check(b < 4096, "1: a surviving boundary is at or past the last row");
            check(b == 1024 || 4096 - b >= floor, "1: a survivor is nearer to the last row than the floor");
        }
        const size_t kept = all.size() - out.size();
        check(!kept || out.size() == all.size() - kept, "1: the merge dropped boundaries from the front");
    }
    verdict("t1 the merge takes only the boundaries that sit too close to the last row");
}

// ---------------------------------------------------------------- 2. the defaults and the floor they answer
void t2_the_defaults() {
    // model.hpp's window: a pass under this is the one the tier answers out of the cards' seats (l2_pf.cu:916).
    constexpr size_t kStreamingFloor = 16;
    check(fnx::seat::prompt_tail_default(true) == 512, "2: a zero boot's default tail floor is not 512 rows");
    check(fnx::seat::prompt_tail_default(false) == 1, "2: off a zero boot the tail floor is not a no-op");
    check((size_t) fnx::seat::prompt_tail_default(true) >= 32 * kStreamingFloor,
          "2: the default tail floor does not leave the pass it merges into well over the streaming floor");

    // The knob, once for the life of the process: whatever the harness asked for, the value in use is that value
    // clamped at 1 -- and off an unset knob it is this mode's default.
    const char* set = std::getenv("FNX_PROMPT_TAIL_MIN");
    if (set) {
        long long want = -1;
        const bool whole = std::sscanf(set, "%lld", &want) == 1;
        const size_t use = fnx::seat::prompt_tail_min();
        check(whole ? (use == (want > 1 ? (size_t) want : (size_t) 1))
                    : (use == (size_t) fnx::seat::prompt_tail_default(fnx::zero_boot())),
              "2: FNX_PROMPT_TAIL_MIN in use is not what the harness asked for");
    } else {
        check(fnx::seat::prompt_tail_min() == (size_t) fnx::seat::prompt_tail_default(fnx::zero_boot()),
              "2: with no FNX_PROMPT_TAIL_MIN the read does not use this mode's default");
    }
    verdict("t2 each mode picks a tail floor the tier can stream into");
}

// ---------------------------------------------------------------- 3. the read, replayed both ways
// session.cpp's cut, in one place: the boundaries it reads, the passes that makes, and the checkpoints it leaves.
struct Read {
    std::vector<size_t> pass_from, pass_to;   // the rows handed to each Prefill call, [from, to)
    std::vector<size_t> ckpts;                // where a checkpoint was left
    size_t parked_root = 0;                   // the first message parked on its own, or 0
};

Read replay(std::vector<size_t> cps, size_t at, size_t body, size_t root, size_t tail_min) {
    Read r;
    const bool tail_cp = fnx::seat::merge_short_tails(cps, body, root, tail_min);
    cps.push_back(body);
    size_t pos = at;
    for (size_t end : cps) {
        if (end > pos) {
            r.pass_from.push_back(pos);
            r.pass_to.push_back(end);
            pos = end;
        }
        if (end == body) break;
        if (end == root) r.parked_root = root;
        r.ckpts.push_back(end);
    }
    if (tail_cp && pos == body) r.ckpts.push_back(body);
    return r;
}

// every row between `at` and `body` handed to exactly one pass, in order
void covers(const Read& r, size_t at, size_t body, const std::string& who) {
    size_t walked = at;
    for (size_t i = 0; i < r.pass_from.size(); ++i) {
        check(r.pass_from[i] == walked, who + ": a pass does not start where the one before it ended");
        check(r.pass_to[i] > r.pass_from[i], who + ": a pass covers no rows");
        walked = r.pass_to[i];
    }
    check(walked == body, who + ": a read left rows unread, or read past the last row");
}

void t3_the_same_read_cut_both_ways() {
    // l_zb1's 99-token read, from the start: one message boundary at 87, the last row at 98
    {
        const Read legacy = replay({87}, 0, 98, 0, 1);
        check(legacy.pass_to.size() == 2, "3: the old cut did not split a 99-token read");
        check(legacy.pass_to[0] == 87 && legacy.pass_to[1] == 98, "3: the old cut split somewhere else");
        check(legacy.pass_to[1] - legacy.pass_to[0] == 11, "3: the old cut's tail is not the 11 rows l_zb1 measured");
        check(legacy.pass_to[1] - legacy.pass_to[0] < 16,
              "3: that tail is not under the 16-row floor the tier streams at");
        check(legacy.ckpts.size() == 1 && legacy.ckpts[0] == 87, "3: the old cut left a checkpoint other than the boundary");

        const Read merged = replay({87}, 0, 98, 0, 512);
        check(merged.pass_to.size() == 1, "3: the merged read is still in more than one pass");
        check(merged.pass_to[0] == 98, "3: the merged read does not end at the last row");
        check(merged.ckpts.size() == 1 && merged.ckpts[0] == 98, "3: the merged read did not move its checkpoint to the last row");
        check(merged.ckpts.back() >= legacy.ckpts.back(), "3: the merged read's reuse point covers less than the boundary it dropped");
        covers(legacy, 0, 98, "3: the old cut");
        covers(merged, 0, 98, "3: the merged cut");
    }

    // The case the merge deliberately does not fix: when the boundary closest to the last row is the first message's
    // own, that pass stays -- parking what every other conversation shares is worth a pass however short what follows
    // it is, so a read shaped like this pays the old cut exactly.
    {
        const Read legacy = replay({400, 1500}, 0, 1511, 1500, 1);
        check(legacy.pass_to.size() == 3 && legacy.parked_root == 1500, "3: the old cut lost the first message's park");
        const Read merged = replay({400, 1500}, 0, 1511, 1500, 512);
        check(merged.pass_to == legacy.pass_to, "3: a read ending on its first message's boundary was cut differently");
        check(merged.ckpts == legacy.ckpts, "3: a read that merged nothing moved its checkpoints");
        check(merged.ckpts.size() == 2 && merged.ckpts[0] == 400 && merged.ckpts[1] == 1500,
              "3: that read's checkpoints are not its two boundaries");
        covers(legacy, 0, 1511, "3: the old cut");
        covers(merged, 0, 1511, "3: the merged cut");
    }

    // and the same read one row of chat further on: the boundary behind the parked first message is what merges, and
    // the park itself stays where it was
    {
        const Read legacy = replay({400, 1500, 2000}, 0, 2011, 1500, 1);
        check(legacy.pass_to.size() == 4 && legacy.parked_root == 1500, "3: the old cut of a longer read lost its park");
        const Read merged = replay({400, 1500, 2000}, 0, 2011, 1500, 512);
        check(merged.pass_to.size() == 3, "3: the merge did not fold the tail into the pass before it");
        check(merged.pass_to[0] == 400 && merged.pass_to[1] == 1500 && merged.pass_to[2] == 2011,
              "3: the merge moved a pass that was not the tail");
        check(merged.parked_root == 1500, "3: the merged read lost the first message's park");
        check(merged.ckpts.size() == 3 && merged.ckpts[0] == 400 && merged.ckpts[1] == 1500 && merged.ckpts[2] == 2011,
              "3: the merged read's checkpoints are not its two kept boundaries and the last row");
        covers(legacy, 0, 2011, "3: the old cut");
        covers(merged, 0, 2011, "3: the merged cut");
    }

    // a long prompt pays the same 94 calls on l_zb1: 12,831 tokens, one boundary 11 rows before its last row, and
    // seven streaming passes inside it -- the merge is one pass fewer and changes nothing else
    {
        std::vector<size_t> cps = {1500, 2048, 4096, 6144, 8192, 10240, 12288, 12820};
        const Read legacy = replay(cps, 0, 12830, 1500, 1);
        const Read merged = replay(cps, 0, 12830, 1500, 512);
        check(legacy.pass_to.size() == merged.pass_to.size() + 1, "3: the merge did not save exactly one pass");
        check(merged.pass_to.back() == 12830, "3: the merged read does not end at the last row");
        for (size_t i = 0; i + 1 < merged.pass_to.size(); ++i)
            check(merged.pass_to[i] == legacy.pass_to[i], "3: the merge moved a pass that was not the tail");
        check(legacy.ckpts.back() == 12820 && merged.ckpts.back() == 12830, "3: the long read's checkpoint did not move to the last row");
        covers(legacy, 0, 12830, "3: the old cut");
        covers(merged, 0, 12830, "3: the merged cut");
    }

    // every read of a walk: the rows never change, and the passes a merged read makes are a prefix of the old read's
    // plus the tail folded into the last one -- the targets each row learns from cannot move
    for (size_t body = 2; body <= 600; ++body) {
        for (size_t tail = 0; tail < 3; ++tail) {
            const size_t at = (body / 3 < tail) ? 0 : body / 3;
            std::vector<size_t> cps;
            for (size_t b = at + 1; b < body; b += 17) cps.push_back(b);
            cps.push_back(body - tail);
            std::sort(cps.begin(), cps.end());
            cps.erase(std::unique(cps.begin(), cps.end()), cps.end());
            const Read legacy = replay(cps, at, body, 0, 1);
            const Read merged = replay(cps, at, body, 0, 512);
            covers(legacy, at, body, "3: the walk, old cut");
            covers(merged, at, body, "3: the walk, merged cut");
            check(merged.pass_to.size() <= legacy.pass_to.size(), "3: the merge made more passes than the old cut");
            check(merged.pass_to.empty() || merged.pass_to.back() == body, "3: a merged read ended before the last row");
            check(!merged.ckpts.empty() || at == body, "3: a read that prefilled left no checkpoint at all");
            for (size_t c : merged.ckpts) check(c <= body, "3: a checkpoint sits past the last row");
        }
    }
    verdict("t3 the merged read hands the engine the same rows, in one pass fewer, and reuses more");
}

}  // namespace

int main() {
    t1_which_boundaries_survive();
    t2_the_defaults();
    t3_the_same_read_cut_both_ways();
    std::printf("zb_tail_pass: %s\n", fails ? "FAIL" : "all good");
    return fails ? 1 : 0;
}
