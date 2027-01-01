// What M2b-1 does with the tier card (docs/m2_design_rtx5070_l2.md §4): the prompt pass stops copying the routed
// experts host RAM holds up the thin OCuLink and asks the tier to compute them instead. Two sets of experts are
// involved and only one of them moves: the ones l2_offload put in the card's arena (already there, no copy at all),
// and the ones still in page-locked host RAM, streamed through FNX_L2_PF_PIPE slots at the pinned rate the M2a probe
// (37.70 GB/s, strata-tp.log:615) while the layer before it computes.
//
// TP stays exact. The tier runs each hosted expert's FFN twice, once per card, because the expert's weight is the sum
// of the cards' slices: card t's pass reads card t's bytes and writes card t's addend. Nothing crosses the AllReduce
// except that addend, added to the card's own part before its chunk sum, so a pair row is counted once and once only
// (docs/design_spec.md §4.16). The cards drop the same experts from their jobs by the same table, so neither side
// computes what the other already did.
//
// Off unless the tier is on and FNX_L2_PF says otherwise, and every part of the prompt path is guarded by `use()`:
// a run without FNX_L2_GPU enqueues exactly what it enqueued before.
#pragma once

#include <cstddef>
#include <string>
#include <vector>

namespace fnx {

class Model;
struct RingMoe;   // kernels.hpp: the sum's addend, which collect() hands back and set_add() fills

namespace l2 {
namespace pf {

struct Ctx {
    bool want = false;    // the tier is up and FNX_L2_PF did not say no
    bool ok = false;      // its buffers are ready, so a pass may hand experts to it
    std::string why;      // why not, when it is not (printed once)
    int dev = -1;         // the tier's visible ordinal (l2::ctx().dev)
    int max_rows = 0;     // the largest chunk the buffers were sized for
    int ring = 2;         // addend slots per card (FNX_L2_PF_RING)
    bool stream = true;   // FNX_L2_PF_STREAM: the experts host RAM holds also go to the tier
    int npipe = 2;        // FNX_L2_PF_PIPE: how many streamed slots a pass overlaps (2 = the rev.15-M2b-1 shape)
    bool auto_slots = true;   // FNX_L2_PF_AUTO: cut the slot envelope as wide as the widest layer of this pass needs
    bool pull = true;     // FNX_L2_PF_PULL: an addend comes to the card on a stream of its own, off the card's critical path
    int dst_ring = 2;     // landing slots per card for those addends (>= ring, so a pull never waits on a sum)
    bool timing = false;  // FNX_L2_PF_TIMING: one line per pass, where the tier's milliseconds went
    int ffs = 0;          // one card's slice of a routed expert's intermediate width
    size_t slot_bytes = 0;        // one streamed-expert slot (two of them)
    size_t env_bytes = 0;         // the envelope those slots are cut out of (l2_offload.cu:238-259 reserved it)
    size_t xin_bytes = 0;         // one card's activation rows for a chunk, as f16 or q8_1
    size_t stream_bytes = 0;      // what the last pass streamed
    int taken = 0, n_arena = 0, n_stream = 0;   // the last pass's experts
    int passes = 0;
};

const Ctx& ctx();

// Step 8z M3b: what this tier will ask the card for AFTER l2_offload.cu cut the arena's envelope, said part by
// part so the boot can reserve the parts that are not negotiable and bound the one that is (l2_defer.hpp). These
// are host-only arithmetic - no CUDA call, no card needed - and each one mirrors the allocation that owns its
// bytes, so an estimate cannot quietly stop matching the cudaMalloc it stands for.
constexpr int kDefaultPfRows = 4096;   // engine.hpp:458 / prefill.cu:2: FNX_PF_ROWS' documented default chunk

// one prompt chunk's tier-side buffers at the chunk this environment will get. `max_rows_hint` is what the caller
// would pass to setup(); when FNX_PF_ROWS is not named, *assumed comes back true and the hint is what is priced.
std::size_t deferred_rows_bytes(const Model& m, int max_rows_hint, bool* assumed);
// the difference fold's room: bases + basis vectors + the four entry tables, 0 with FNX_PF_DELTA_FOLD off
std::size_t deferred_fold_bytes();
// the tier's own run table and its NCARD x 2 x PF_PIPE_MAX expert maps
std::size_t deferred_table_bytes();

// the prompt path asks this before it changes anything
bool use();

// Is a prompt pass in flight? A pass latches host addresses into its own copy list (prefill.cu:1610-1621 puts a
// parked block's address into p.copies[l]) and issues the copies LATER, on the pass's own thread, so "the table
// entry no longer names those bytes" says nothing about a pass that read the entry a moment ago. pass_begin() opens
// the scope at the guard prefill.cu already declares for every pass - tier or not - and end_pass() closes it, so a
// throw out of a collective cannot leave the flag standing. pass_active() answers with no lock and no wait: true
// while such a guard is open, or while the tier's own pass flag stands. Nothing else in this namespace takes a
// caller's lock, and nothing here is on a path a token waits on: a bank lease asks once per hand-back.
void pass_begin();
bool pass_active();

// The streamed-expert slots are the prompt path's second allocation: one envelope (env_bytes, cut into npipe slots
// by split_slots) that sits on the tier next to the arena. FNX_L2_BANK_MIB's demotion (l2_banks.cu) is asked for
// MiB, and leaving those slots mapped while it works means the borrower gets less room than it named - so a demote
// that needs them hands them back here, and the pass that follows runs the ordinary 2080 Ti + host L3 prefill for
// the streamed experts (plan() with slot_bytes == 0 is exactly the shape prefill.cu:1542 already takes when the tier
// dropped its host copies). A run with FNX_L2_PF=2, or one whose envelope never fit, never had slots: for it free
// is a no-op and restore is already satisfied.
//
// free keeps env_bytes (the size to ask for again) and takes the slots and the envelope off the card; restore takes
// what the card will give back and re-cuts it, halving before refusing. Both switch to the tier themselves.
void free_stream_slots();

// true when the slots are back. False only when the card would not give the memory again: the pass keeps running,
// just without streaming, and the bank lease reports it so a caller can retry the promote later.
bool restore_stream_slots();

// are the streamed slots holding tier memory right now? (status() reports it; a demote that asked for room and left
// these in place freed less than it named.)
bool stream_slots_active();

// the tier's buffers, sized for a chunk of max_rows (Engine::pf_c_). Never throws: every failure leaves the tier out
// of the prompt path with one line, the pass then exactly what it was without M2b-1
void setup(Model& m, int max_rows);

// which experts the tier computes for this pass (rows x nk chunks). Called once, before the pass builds its expert
// tables, so the cards can leave those bytes in host RAM instead of copying them. False: the pass is today's
// stream=false is M3-1's resident-only ask: a short prompt has no streaming slots to spare, but the tier still takes
// what its arena holds so the cards never read a host copy that FNX_L2_DROP_HOST gave back. Nothing is streamed then.
// l1_slots is one mirror per card of that card's expert-cache slots, read at the start of the pass: an expert every
// card already holds in VRAM is streamed by nobody, because the cards compute it from the slot they own and the tier
// reading it out of the file would be the same bytes paid for twice. Null (or a card with no mirror) keeps the pass
// exactly as it was.
bool plan(Model& m, int rows, int nk, bool stream = true, const int* const* l1_slots = nullptr);

bool take(size_t i);          // [NL * NEXP]: the tier computes this expert this pass
bool layer_taken(int l);      // and this layer's worth of them fits
// the cards' own table for layer l (mapped pinned RAM: 0 = skip this expert, 1 = run it), null when the layer stays
// entirely on them; the same table both sides mask with, which is what keeps a pair counted once
const int* run_card(int l);

// a chunk's work. `k` is the pass step (l * nk + j); xin / topi / topw are card 0's rows for the chunk (every card
// holds the same numbers, which is what makes one tier pass per card correct), `st_in` the stream that produced them.
// Every handle belongs to one device: an event is made on the device whose stream records it (cudaEventRecord wants
// event and stream in the same CUDA context), only waiting on one crosses devices. ev_in is made on card 0 because
// its stream records it, ev_cons on the card that sums the addend, the rest on the tier. Each of these switches to
// the tier and back; the caller's device is what they leave, on every way out.
// card 0's activation rows are written, so the tier may copy them. With FNX_L2_PF_EARLY_IN (the default) this marks
// ev_in right there, which lets the 21 MiB copy cross while card 0 still runs its router, its top-k and its job
// tables; with the knob off it marks nothing and record_pairs marks both at rev.15-M2b-1v's point.
void record_rows(int k, void* st_in);
// card 0's top-k pairs (topi / topw) are written: the rows lane waits this just before it copies them, so an early
// rows mark can never send a pair out before the router's answer exists. Without FNX_L2_PF_EARLY_IN this is where
// ev_in gets marked too, a few launches before where the copy's single mark stood at rev.15-M2b-1v (the count and
// the job tables came after it) and reading the same bytes either way.
void record_pairs(int k, void* st_in);
// card 0 may overwrite its activation rows again only once step k-1's copy of them has left its memory
void wait_xread(int k, void* st);     // throws when the wait would not hold
// stream layer l's experts, and every layer of this pass whose fill has not gone out yet, into their slots and mark
// each fill done, so step's launches wait for it: sc and s5 are both non-blocking streams, and those events are the
// only order between the copies and the GEMMs. Naming a layer ahead of the running one is how a pass keeps fills in
// flight (lookahead); each layer is filled exactly once per pass. A layer that would not fill is handed back to the
// cards: its run table is read when the layer's chunk runs, which is later.
void layer_in(int l);
// how many layers ahead of the running one layer_in may name without a slot being overwritten before s5 read it
int lookahead();
// A tier failure here throws: the cards built this chunk's jobs with the tier's table before it ran, so continuing
// quietly would leave the tier's rows out of the sum. Layers that have not run go back to the cards (run_card goes
// null), which is the only hand-back that is safe.
//
// tok0 is this chunk's first token position (prefill.cu:1565's pos0[j]), which only the caller knows: it is what
// makes a tap record name a position in the prompt instead of a position in a chunk, and the tap is the only reader
// of it (src/l8_tap.hpp: tier_open / tier_card / tier_close, called from this step).
void step(int l, int j, int C, int k, const void* xin, const int* topi, const float* topw, int tok0);
// wait for step k and bring its addend to `card`; its card-local buffer, null when the layer did not go to the tier.
// Null means that layer; a tier failure after the drop throws, because a null then would be a hole in the sum.
// The bytes are f16 rows when FNX_L2_PF_FP16 (the default) and f32 rows when it is off: one width, chosen once at
// setup, so a pass never mixes them. l2_pf.hpp's set_add() is what puts them into a RingMoe, and it fills exactly
// one of the two addend pointers.
void* collect(int card, int l, int k, int C, void* st);
// which addend pointer of the card's RingMoe the bytes collect() returned belong to: add_h for f16 rows, add for f32
// rows, and neither when it returned null (the layer stayed on the cards). Both null is what a run without a tier has
// always had, so nothing about the cards' own sum changes.
void set_add(RingMoe& m, void* landed);

// the card is done reading the addend collect() handed it: call it once the layer's sum has consumed it, on the stream
// that summed it (every such stream is the card's own, which is where ev_read was made). Only FNX_L2_PF_PULL uses it;
// it lets the next addend land in that landing slot without waiting for the sum, and losing it only stops a later copy.
void read_done(int card, int k, void* st);

// FNX_L2_PF_TIMING: one line for the pass that has just finished, with the tier's copy / GEMM / slot-fill / pull time.
// Nothing is recorded, and no line printed, unless the knob asked; a run that did not pays nothing at all.
void timing_report();
void end_pass();

// ------------------------------------------------------------------ the difference ledger, swapped while serving
//
// Step 8b-3. The host half of the fold ledger (src/delta_fold.hpp) can be cleared and re-read by itself; what it
// cannot reach is what the tier cached, and that is what these four answer for. They are CUDA-free by design, so a
// control line (tools/sfnx.cpp's L2FOLD) and the desk runner read them without including a kernel header.

// Is the fold plumbing live on this tier at all? Both knobs (FNX_PF_DELTA_FOLD and FNX_PF_DELTA_SWAP) plus a tier that
// took its room. Off, the reload has nothing to reload and says so rather than pretending a ledger is riding.
bool fold_armed();

// How many low-rank additions have really gone out since the process started, and how many rows they covered. A
// ledger that was registered but never fires leaves these at zero, which is the difference between an armed door and
// an answer that changed. It is why "1 streamed row noted" alone was never a verdict: the note runs in the engine,
// while whether the addition is wired at all is answered two files away, with `fnx: l2pf: fold: off` beside it
// (logs/work.log:20217-20220, which is exactly the pair the desk run had to read side by side).
long long fold_fired();
long long fold_fired_rows();

// How many of the rows the last plan wired a difference onto were seats the arena is holding -- 0 unless
// FNX_PF_DELTA_FOLD_SEAT is on.  A prompt shorter than the tier's stream floor has no streamed row to fold at all
// (the Step 3 run prints "3060 resident, 0 streamed" for its 4-row and 62-row passes), so this is the figure that
// says whether a difference is riding on a short prompt or the door was shut beside it.
long long fold_arena_seats();

// That same plan's count of streamed rows it refused because no page-locked copy of their base existed to check
// (delta_fold.hpp's Why::NoMirror).  It is one of the two reasons a ledger can be armed, noted, and still add 0.
long long fold_no_mirror();

// How many times this process has handed its fold registry back: 0 means the ledger it folds is the one it read at
// load, which is every run until one learned the word.
int fold_reload_gen();

// Hand the registry back at a boundary the caller has proven quiet, so the next fold_plan() reads a ledger that is not
// the boot's: the two bump allocators rewind, the cached device pointers go back, the row bookkeeping starts empty and
// the three device tables are wiped. Nothing is freed and nothing is allocated, and no kernel, stream or event is
// created. False when the fold is not wired or a table would not write, in which case nothing was claimed.
bool fold_reload_boundary();

// ------------------------------------------------------------------ the same difference, riding a decode window
//
// Step 8b-5. A prompt pass folds, and until now the tokens written after it did not: the difference was added onto the
// tier's *prompt* rows only (l2_pf.cu:2865 and :2877), so the several hundred tokens of a code answer ran on the
// mother's weights alone. The ledger, the bases and the coefficients are one process-wide set of device tables, so
// nothing has to be loaded twice for a decode window to add the same numbers: these ask the tier for what a caller
// that already owns a decode round has in hand.
//
// CUDA-free like the four above (the two job arguments are `const void*` on purpose: l2_pf.hpp does not pull a kernel
// header in, and a control line reads these without one). Every one of them answers false / 0 for a run that never
// armed FNX_PF_DELTA_FOLD, which is every shipping run.

// Does this layer have anything to add at all right now? `fold_on` and a non-zero per-layer count -- any of the three
// kinds the tier keeps (low-rank, masked, plane), because dec_fold_apply() below launches whichever a layer has.
// False here means a decode round may skip the whole fold without looking at its own buffers -- including after a
// rollback, whose boundary zeroes every layer count.
//
// This is the *per-round* gate, and it is deliberately not the arm. A decode window is opened before this tier is
// wired (engine.cu:888 against engine.cu:1107/1141 -> prefill.cu:1348 -> l2_pf.cu:865-872), so the worker arms from
// delta_fold.hpp's dec_window_armed() -- the three knobs -- and asks this every round. Reading fold_on at open time
// is what left the tier of logs/tmp/s8b12_online adding 240 times over a prompt and 0 times over its answer.
bool dec_fold_wanted(int layer);

// Add this layer's difference onto one decode window's down answer. The tier's *own* tables are what gets read: the
// row table for this layer, the mark array, and the channel map this card's band was cut with (fold_band, which is
// geometry only and does not depend on which ledger is riding). Nothing is copied, allocated or re-noted here.
//
//   h16     the window's swiglu rows, f16, `x_stride` wide: the same activation the down GEMM multiplied, made by
//           swiglu_h16() from the window's own gate|up rows -- the same kernel and the same `silu_` the prompt pass
//           uses at l2_pf.cu:2872, so a decode answer and a prompt answer add the same term over the same numbers
//   part    the rows the window's down GEMM wrote, `out_stride` wide: this adds onto them in place
//   jobs    the window's down jobs in the layout the addition's kernel reads (BigJob, device side). A decode box
//           writes Job, whose y / out sit at different byte offsets, so the caller widens its own rows on the way up
//   njobs_dev  the device count beside those jobs (the same one the window's GEMMs read), and njobs its host value
//   x_stride / out_stride this window's row widths, checked against the band before a launch: a band whose columns
//           are not this window's activation width, or whose rows are not its output width, adds nothing
// False when there is nothing to add, or when a shape says the band and this window are not the same rows -- in both
// cases the mother's answer stands alone, exactly as it did before Step 8b-5.
bool dec_fold_apply(int layer, int card, const void* h16, float* part, const void* jobs, const void* njobs_dev,
                    int njobs, long long x_stride, long long out_stride, void* st);

// The two figures an operator reads beside the prompt pass's: how many low-rank additions a *decode* window has
// really sent out, and how many rows they covered. Counted by the same rule as `fired` / `fired_rows` (one per
// low-rank launch, the masked and plane halves uncounted), so the two pairs tell one story instead of two.
long long dec_fold_fired();
long long dec_fold_fired_rows();

}  // namespace pf
}  // namespace l2
}  // namespace fnx
