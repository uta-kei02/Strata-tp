//  Step 8b-2's minimal activation tap: the card side of src/l8_tap_rules.hpp.
//
//  A desk run that names FNX_TAP_SPEC="24:370,15:494" and FNX_TAP_OUT=<dir> gets, per card, one file of
//  (layer, expert, token_pos, seq, h_pre, h_post) records for those seats only: the rows the prompt path handed the
//  expert and the row that expert answered.  Unset means off - one bool, no allocation, no file, and the default
//  path is the byte it always was.
//
//  There is no kernel here and no new stream. The rows come across with cudaMemcpyAsync on the stream that wrote
//  them (the same shape src/tap.cpp holds for the booster tap), one stream sync per tapped layer and card, into a
//  pinned arena sized by l8tap::kRowsPerNote.  So adding this changes nothing about the split's device image - every
//  kernel, its registers, its stack - which is what Gate B's cuobjdump diff proves.
//
//  One file per card, because a split row's FFN answer is one partial sum per card (prefill.cu:2400 writes each
//  card's own slice into p.part, and kernels.cu:901-907's ring add is what makes the answer): the reader adds the
//  partials in the order the header's card count says, and with FNX_NCARD == 1 the single partial IS the answer.
//
//  What is deliberately not tapped: the decode path (a generated token's expert rows).  A seat the tier runs rather
//  than a card is tapped too - the card cannot answer for it (its row of p.part keeps the previous chunk's bytes,
//  prefill.cu:288-290), so tier_open/tier_card/tier_close below read the tier's own step instead, where the delta
//  would be folded (l2_pf.cu:2740-2743).  A tap is a diagnostic for a handful of seats over one run, not a tracing
//  framework: still no kernel, no stream, and no pinned buffer the card side does not already hold.
#pragma once

#include <cuda_runtime.h>

namespace fnx {
namespace l8tap {

// Off unless FNX_TAP_SPEC parsed into at least one seat. Read once per layer: two bools when off.
bool armed();

// One layer, one chunk, one card: called right after that card's MoE down GEMM went out, while p.xh still holds this
// chunk's FFN input and p.part still holds this chunk's expert rows (prefill.cu:2394-2407).  Returns without
// touching a lock unless the tap is armed and this layer names a seat that still wants rows.
//
//   card     which card this callback is for (0..NCARD-1), which names the file it writes
//   layer    the layer this FFN half is
//   tok0     the position of this chunk's first token, so a record names a position in the prompt and not in a chunk
//   topi     the device table of (layer, chunk) pair -> expert (prefill.cu:2386 k_pf_top10 wrote it)
//   xh       the device f16 rows of this chunk's FFN input (p.xh, N wide, the row the gate/up GEMM reads)
//   part     the device float rows of this chunk's expert answers (p.part, N wide, row = pair index)
//   run      this layer's tier table (l2_pf's run_card: 0 = the tier runs that expert), null when there is no tier
//   P        C * TOPK: how many pairs this chunk holds
//   stream   the stream that wrote part and xh
void note(int card, int layer, int tok0, const int* topi, const void* xh, const float* part, const int* run, int P,
          cudaStream_t stream);

// The tier's side of the same tap.  A seat the tier runs has its FFN input and its answer inside the tier's step, so
// three calls wrap that step (l2_pf.cu:2650-2760) in the order its own stream allows:
//
//   tier_open()   once per step, before the step's first GEMM went out: takes the step's pair table across on the
//                 lane that copied it and picks the seat rows.  The one stream sync it takes waits on card 0's
//                 record_rows / record_pairs events, which the caller recorded in prefill.cu:2382 and :2388 - already
//                 enqueued work - so the host can never block on work it has still to enqueue.
//   tier_card()   once per turn of the step's per-card loop, between moe_down_mma (l2_pf.cu:2740) and the fold that
//                 follows at :2741-2743: queues that card's rows across on the step's GEMM stream, so the stream's
//                 own order puts them in front of the fold and in front of the next card overwriting s.part.
//   tier_close()  the step's last act: lands those copies and appends the records.  Everything still in front of it
//                 on that stream waits events the engine recorded in an earlier pass (ev_cons), which is what makes
//                 this sync safe to take; a fold or an allocation that threw skips it and the next step starts clean.
//
// run is the cards' table (l2_pf::run_card(l), 0 = the tier runs that expert), which is the table the tap reads from
// both sides (src/l8_tap_rules.hpp:seat_answers_on_tier) - not the tier's device table, whose 1 means the same thing.
// A record written here is that card's partial of the seat's down product before any delta was folded onto it, which
// is the number the distiller reconstructs from the mother's own weights.
void tier_open(int layer, int tok0, const int* run, const int* topi, int P, cudaStream_t lane);
void tier_card(int card, const void* xin, const float* part, cudaStream_t stream);
void tier_close(cudaStream_t stream);

}   // namespace l8tap
}   // namespace fnx
