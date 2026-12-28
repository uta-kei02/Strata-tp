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
//  What is deliberately not tapped: the decode path (a generated token's expert rows), and any seat the tier runs
//  rather than the card (l8tap::seat_answers_on_card, because that card's row of p.part keeps the previous chunk's
//  bytes).  A tap is a diagnostic for one seat over one prompt, not a tracing framework.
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

}   // namespace l8tap
}   // namespace fnx
