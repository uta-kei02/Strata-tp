//  A cold arena's first re-lay, and the two orders the arena can be filled in: on the CPU alone
//  (src/l2_offload.hpp's dyn_warmup / dyn_warmup_floor / l2_init_hot).
//
//  Step 8z B-4 changes WHEN a zero boot is allowed to re-lay its 5070 tier, and in what ORDER the idle refill packs
//  it. Both decisions are arithmetic over a knob, and both are the kind that only shows up on a real run:
//
//    1. the warm-up window. FNX_L2_DYN_MIN_PICKS (16,384) exists so a five-token question never re-lays the tier
//       over noise. Under FNX_ZERO_BOOT it also stopped the FIRST re-lay of a cold arena: the 8010 grow run of
//       2026-12-30 held a 9.6% cover through its first long prompt because no look was worth trading until the picks
//       had already passed the floor -- and by then the prompt was over. The window trades a quarter of the floor for
//       the first FNX_L2_DYN_WARMUP_LOOKS looks, so the whole curve matters: how many looks are cheap, when the named
//       floor comes back, what a named floor of 0 does, and what a typo does. A run that re-lays at every boundary is
//       a run that stops at every boundary, so "lower" without a bound is not the answer either.
//    2. the fill order. The refill takes the arena's SEATS from offset 0 upwards (the banks a demote is slowest to
//       hand back) and walks the ROWS either hottest first or in plain seat order. The exclusion of the rows the
//       cards' VRAM already answers stays in BOTH modes -- that one says who answers a row, and 4506786ee is the
//       record of what the tier pays without it -- so the knob only turns the ranking off. Its default and its typo
//       behaviour are what a desk can pin without a card; the packing itself is l2_fill_order_test's job.
//
//  Nothing here reaches a GPU, a model or a file: the floor is a number, the switches are numbers, and every case is
//  graded against the number a run signs up for.
#include <cstdio>
#include <cstdlib>
#include <string>

#include "../src/l2_offload.hpp"

static int fails = 0;
static void check(bool ok, const std::string& m) {
    if (!ok) {
        std::printf("FAIL: %s\n", m.c_str());
        ++fails;
    }
}
static void verdict(const char* name) { std::printf("%s: %s\n", name, fails ? "watch the FAIL lines above" : "ok"); }

namespace {

void set_var(const char* name, const char* value) {
    if (value) ::setenv(name, value, 1);
    else ::unsetenv(name);
}

// 1 ------------------------------------------------------------------ the named floor, and the window in front of it
void warm_window_curve() {
    set_var("FNX_L2_DYN_WARMUP", nullptr);
    set_var("FNX_L2_DYN_WARMUP_LOOKS", nullptr);
    // the production shape: a floor of 16,384 picks, and the first four looks clearing a quarter of it
    check(fnx::l2::dyn_min_picks() == 16384, "1: FNX_L2_DYN_MIN_PICKS still defaults to 16,384 picks");
    check(fnx::l2::dyn_warmup() == 1, "1: the warm-up window is ON with the variable unset");
    check(fnx::l2::dyn_warmup_looks() == 4, "1: and covers four looks by default");
    check(fnx::l2::dyn_warmup_floor(16384, 0) == 4096, "1: look 1 of a cold arena clears a quarter of the floor");
    check(fnx::l2::dyn_warmup_floor(16384, 3) == 4096, "1: and so does look 4, the last of the window");
    check(fnx::l2::dyn_warmup_floor(16384, 4) == 16384, "1: look 5 is back on the named floor, and stays there");
    check(fnx::l2::dyn_warmup_floor(16384, 4096) == 16384, "1: so a run that has traded a thousand times is unchanged");
    bool never_below_quarter = true;
    for (unsigned long long look = 0; look < 64; ++look)
        if (fnx::l2::dyn_warmup_floor(16384, look) < 4096) never_below_quarter = false;
    check(never_below_quarter, "1: the window never asks for less than a quarter of the floor, whatever the look");

    // a named floor of 0 means "no floor at all", and stays 0 either way: a knob that turns the floor off must not
    // turn it back on at a quarter of nothing
    check(fnx::l2::dyn_warmup_floor(0, 0) == 0, "1: no floor named, no floor to warm down");
    check(fnx::l2::dyn_warmup_floor(0, 99) == 0, "1: at any look");

    // a tiny named floor still answers at least one pick, so the window cannot decay into "trade at every look"
    check(fnx::l2::dyn_warmup_floor(3, 0) == 1, "1: a floor of 3 picks warms down to 1, not to 0");
    check(fnx::l2::dyn_warmup_floor(1, 0) == 1, "1: a floor of 1 stays 1");

    // an operator who names the looks names the window
    set_var("FNX_L2_DYN_WARMUP_LOOKS", "1");
    check(fnx::l2::dyn_warmup_floor(16384, 0) == 4096, "1: one look of window, and look 1 is inside it");
    check(fnx::l2::dyn_warmup_floor(16384, 1) == 16384, "1: and look 2 is outside it");
    set_var("FNX_L2_DYN_WARMUP_LOOKS", "0");
    check(fnx::l2::dyn_warmup_floor(16384, 0) == 16384, "1: 0 looks shuts the window whatever the switch says");
    set_var("FNX_L2_DYN_WARMUP_LOOKS", "-3");
    check(fnx::l2::dyn_warmup_floor(16384, 0) == 16384, "1: and a negative count shuts it the same way");
    set_var("FNX_L2_DYN_WARMUP_LOOKS", "1e9");
    check(fnx::l2::dyn_warmup_looks() == 4, "1: an unparseable look count keeps the default, the way every FNX_* does");
    check(fnx::l2::dyn_warmup_floor(16384, 0) == 4096, "1: so the curve is the default curve again");

    // the retreat knob: off means exactly the named floor at every look, which is the floor every run had before B-4
    set_var("FNX_L2_DYN_WARMUP", "0");
    bool named_only = true;
    for (unsigned long long look = 0; look < 16; ++look)
        if (fnx::l2::dyn_warmup_floor(16384, look) != 16384) named_only = false;
    check(named_only, "1: FNX_L2_DYN_WARMUP=0 is the named floor at every look -- the floor this run had before B-4");
    check(fnx::l2::dyn_warmup_floor(0, 0) == 0, "1: and it still cannot invent a floor out of nothing");
    set_var("FNX_L2_DYN_WARMUP", "banana");
    check(fnx::l2::dyn_warmup() == 1, "1: an unparseable switch is ON, like every measuring knob here");
    check(fnx::l2::dyn_warmup_floor(16384, 2) == 4096, "1: and the window is open with it");
    set_var("FNX_L2_DYN_WARMUP", nullptr);
    set_var("FNX_L2_DYN_WARMUP_LOOKS", nullptr);
    verdict("t1 warm-up window");
}

// 2 ------------------------------------------------------------------ the order the arena gets filled in
void fill_order_switch() {
    set_var("FNX_L2_INIT_HOT", nullptr);
    check(fnx::l2::l2_init_hot() == 1, "2: the idle refill walks hottest first with the variable unset");
    set_var("FNX_L2_INIT_HOT", "0");
    check(fnx::l2::l2_init_hot() == 0, "2: 0 is the plain seat order");
    set_var("FNX_L2_INIT_HOT", "1");
    check(fnx::l2::l2_init_hot() == 1, "2: 1 is the heat order again");
    set_var("FNX_L2_INIT_HOT", " 1");
    check(fnx::l2::l2_init_hot() == 1, "2: a value with a space is not a whole number, so it keeps the default ON");
    set_var("FNX_L2_INIT_HOT", "off");
    check(fnx::l2::l2_init_hot() == 1, "2: and so is the word");
    set_var("FNX_L2_INIT_HOT", nullptr);

    // the neighbouring defaults B-4 must not have moved: the file re-lay stays on with its own modest per-boundary
    // cap, so a warm window makes the FIRST trade happen sooner and never makes a trade bigger
    check(fnx::l2::dyn_file_on() == 1, "2: FNX_L2_DYN_FILE stays on by default");
    check(fnx::l2::dyn_file_swap_n() == 16, "2: FNX_L2_DYN_FILE_N stays at its 16 pairs a boundary");
    check(fnx::l2::dyn_swap_n() == 64, "2: FNX_L2_DYN_N stays at its 64 pairs a boundary");
    verdict("t2 fill order switch");
}

}  // namespace

int main() {
    warm_window_curve();
    fill_order_switch();
    if (fails) {
        std::printf("zb_warm_lay_test: %d FAIL\n", fails);
        return 1;
    }
    std::printf("zb_warm_lay_test: all cases ok\n");
    return 0;
}
