// What M2b-2 does with the tier card at decode (docs/m2_design_rtx5070_l2.md sec.5.8). M2b-1 gave the prompt pass the
// arena; the decode round went on sending every expert a card had no slot for to the host worker and left that arena
// idle between prompts. This is the handoff the host worker already runs - the router writes a list into a mapped
// page-locked box, a worker answers it - done a second time beside the first: the router sorts each window's picks
// into the card's own slots (L1), the arena (L2) and host RAM (L3) in one pass, and the two workers answer their
// lists at the same time the cards run their own experts.
//
// The single-count guarantee is the router's, not a worker's: a pick that goes to the tier drops out of the card's
// job list in the same pass (moe.cuh), so exactly one of the three answers each pair row. Each worker computes only
// the picks its own card sent, over that card's slice of the arena (l2_offload.hpp holds one slice per card), and
// the card assigns those rows into its own part; the ring then sums every card once, as it always did. A card never
// answers another card's rows, so nothing is counted twice and nothing is missing.
//
// A layer with no tier picks launches nothing: no kernel, no event, no stream sync on either side, only a counter.
// That is what keeps a captured CUDA graph replayable on a run without a tier, and FNX_L2_DEC=0 asks for exactly
// that. Nothing here may stop a server that works without the extra card: the gates keep it off, and a tier that
// fails mid-decode hands the picks back to the cards and the host worker instead of throwing.
#pragma once

#include <cstddef>
#include <string>

#include "kernels.hpp"
#include "../../tpopt/tp_opt.hpp"

namespace fnx {

class Model;

namespace l2 {
namespace dec {

// take the arena for decode on behalf of `card`, whose mapped page-locked box is hbox. False: this card answers every
// pick itself, as it did before. Never throws; the first refusal prints one line with the reason and stays refused.
bool open(int card, Model& m, CpuMoeBox* hbox);

// Step 8z M3b (l2_defer.hpp): every byte open() below will ask the TIER card for - blob / xq / gu / part and the
// three folded-window tables - priced from the model and the environment without touching CUDA. l2_offload.cu
// reserves this out of the arena's envelope before the arena asks for a byte, because today it landed after the
// reservation was printed and nothing was watching it.
std::size_t deferred_bytes(const Model& m);

// M3-2 step 1 (docs/m3_plan.md sec.9.11), all three of them only for a re-lay at a pass boundary:
//
// quiescent(): is the tier answering nothing right now, so the arena's rows and the tables over them may be moved?
// False for a tier that is off or broken, false while the worker is between taking a card's list and answering it,
// and false while any card's list has gone unanswered. It never waits, so a caller that is not idle simply re-lays
// at the next boundary instead of parking one inside a round.
bool quiescent();

// park(): stop both cards sending picks for `idx` (n entries of [NL * NEXP]) to the arena, leaving every other entry
// exactly as it was. Nothing moves and no table changes, so relayout() below is the undo: the victims' arena rows
// stay theirs the whole time. False: a map would not upload (it may be half written) - call relayout() and change
// nothing else.
bool park(const int* idx, size_t n);

// relayout(): rebuild from l2::ctx().at[] as it is now what open() built at startup - each card's two expert tables
// on the tier, then both cards' pick maps. The tables go first on purpose: a map that starts sending picks to an
// expert must never reach it before the row behind those picks does. Bounds-checked the same way open() checks them,
// so a re-lay that would point a card outside the arena is refused here rather than as an illegal access a layer
// later. False: nothing was uploaded, and the tables still say what they said before.
bool relayout();

// patch_rows() / patch_map(): re-point one card at the n experts named by idx (entry numbers of [NL * NEXP])
// without uploading a whole table. Both read l2::ctx().at[] as the truth, so the caller only says which entries a
// between-rounds trade touched and never has to guess what the rows are now. rows first, map last, in exactly the
// order relayout() publishes a re-lay: an expert's table has to lead to its new row before a map may send a pick
// that reads it. Both walk idx as runs of neighbours, one copy per run, so a trade of a handful of experts stays a
// handful of transfers. Neither waits for anything: call them only where every card, the tier worker and the host
// workers already stand still. False: that card's tables are what they were, so the caller can put its own book back.
bool patch_rows(int card, const int* idx, size_t n);
bool patch_map(int card, const int* idx, size_t n);

// host_idle(): is every card's host worker done with the last window it was given? The tier's own quiescent() only
// watches the tier's counter pair, so a trade that also moves a page-locked RAM row needs this second pair (the host
// worker's) as well. It never waits, and a caller that is not idle simply defers to the next boundary.
bool host_idle();

// the card's [NL * NEXP] pick map (1: the arena holds this expert, so the router may send a pick that missed the
// card's slots there), in the card's own memory; null when the tier is off for it. Zeroing it at any moment is safe:
// it only moves picks between the three lists, it can neither duplicate one nor drop one.
const char* map(int card);

// the most picks one window may send to the tier (FNX_L2_DEC_MAX; 0: the whole box, which is what the lists hold)
int cap();

// the slot a card's CPU Hybrid TP manager publishes each round, so the tier's worker wakes with the host workers
// rather than polling for the work: req_seq is written from the CUDA side, so nobody else can reach it
tpopt::WaitSlot* wake();

}  // namespace dec
}  // namespace l2
}  // namespace fnx
