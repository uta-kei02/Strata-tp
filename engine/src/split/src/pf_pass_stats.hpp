// pf_pass_stats.hpp - what one prompt pass is worth saying about itself (host-only, CUDA-free).
//
// These two bundles used to be members of the prefill plan's state, and that is exactly how
// run/20261222-074007/s3bon/strata-tp.log:158-172 got its lie: a pass with `0 streamed` planned nothing, so the
// plan never wrote the fields, and it printed the *previous* pass's `swap 0 delta / 10310 whole for 21115 of
// 21115 MiB` and `no_entry 10310` again - four times, once per short request, beside a line that said 0 streamed
// 0 MiB. A figure a pass does not compute has to answer zero, so the figure is the pass's own local rather than
// state somebody has to remember to clear: a fresh `SwapPass{}` / `FoldPass{}` is the reset, and forgetting it
// is not a thing one can do.
//
// The names are the ones the log line prints, in the order the line prints them, so reading the source and
// reading a run's log are the same act. Nothing here is read by a kernel or by a step: it is accounting, said
// under FNX_PF_TIMING (l2_pf.cu:1677-1706), and a CPU test can fill it in and check it without a device.
#ifndef FNX_PF_PASS_STATS_HPP
#define FNX_PF_PASS_STATS_HPP

#include "delta_fold.hpp"   // fnx::deltafold::Why, the reason a row travels whole

#include <cstddef>

namespace fnx {
namespace l2 {
namespace pf {

// FNX_PF_DELTA_SWAP: what the swap ledger answered about the rows this one pass streams. `carry_plain` is what a
// pass with no swap would move; `carry_travels` is what a pass that could add onto a resident base moves. With
// the switch off the ledger is never asked, so every one of these stays zero and the pass plans, copies and
// launches exactly the bytes it always did.
//
// `carry_landing` is the part of `carry_travels` that is not payload: the bases, basis vectors and channel lists
// that crossed for the first time on this pass (l2_evac_book.hpp's Delta.landing_bytes). It is printed beside the
// two totals because a pass that saves 2 MiB while 37 MiB of vectors land under it is a pass a reader should be
// able to see, and `saved()` alone would hide it. `carry_fold_unmatched` is the pass's own consistency check: rows
// the fold decided to answer in two pieces that this same plan did not carry as differences. It answers 0 unless
// something has come apart.
// `carry_fold_veto` is the reason beside it, not the bug: rows that carry a difference line in the swap ledger and
// that this pass's fold still declined (a tag 3b' has not reached, a payload not smaller, a basis out of room), so
// the plan answered Whole for them like the fold did. run/20261222-133005/s3bon:157-158 printed 8 delta beside 7
// folded because a line like that was counted as a discount instead of as one of these.
struct SwapPass {
    int carry_delta = 0, carry_whole = 0;
    std::size_t carry_travels = 0, carry_plain = 0;
    std::size_t carry_landing = 0;
    int carry_fold_unmatched = 0;
    int carry_fold_veto = 0;
    int carry_no_line = 0, carry_no_payload = 0, carry_not_worth = 0;
    int carry_unnamed = 0, carry_not_held = 0, carry_mismatch = 0;
};

// FNX_PF_DELTA_FOLD: what folding did on this one pass. `fold_marked` is the additions this pass found it could
// not write (k_delta_apply marked them, and they stream whole from here on), and `fold_why` tallies every row it
// refused to fold by the named reason (delta_fold.hpp's Why); slot 0 is "off" and stays empty. `fold_basis_used`
// is deliberately NOT here - the vectors a tier has loaded stay loaded, so that figure is state, not a pass's.
struct FoldPass {
    int fold_delta = 0, fold_whole = 0, fold_marked = 0, fold_basis_up = 0;
    // Step 3b-2: of the rows this pass folded, how many came as coefficients (LOWRANK_DELTA) and how many as
    // masked channels (ACTIVE_CHAN_DELTA) and how many as one plane of an integer split (BITPLANE_SLICE, 3b').
    // Three kernels answer those, and a pass that folded one kind should not be read as if all three are working
    // -- the log line says the split rather than leaving it to a guess.
    int fold_lr = 0, fold_ch = 0, fold_pl = 0;
    std::size_t fold_base_bytes = 0;   // what the bases cost this pass, the first time only
    int fold_why[16] = {};
};

inline void fold_tally(FoldPass& f, fnx::deltafold::Why w) {
    const int k = (int) w;
    if (k >= 0 && k < (int) (sizeof(f.fold_why) / sizeof(f.fold_why[0]))) ++f.fold_why[k];
}

}  // namespace pf
}  // namespace l2
}  // namespace fnx

#endif  // FNX_PF_PASS_STATS_HPP
