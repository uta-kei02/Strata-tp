// M2b-1: the prompt pass's routed experts on the tier card. l2_pf.hpp says what it is for; the numbers it replaces are
// the staging copies of prefill.cu (10449 MiB a card a pass, bench_8002.log:7189) against the pinned H2D the M2a probe
// measured (37.70 GB/s, strata-tp.log:615).
#include "l2_pf.hpp"

#include "l2_offload.hpp"
#include "model.hpp"
#include "kernels.hpp"
#include "zero_boot.hpp"
#include "l2_reserve.hpp"   // Step 8z M3 column 4: one formula for the tier's free-memory reservation   // FNX_ZERO_BOOT: a streamed expert with no page-locked copy is cut out of the file
#include "load_trace.hpp"   // FNX_LOAD_TRACE: what a slot's file reads actually cost
#include "expert_fill.hpp"   // ... with the same row layout the loader and l2_banks.cu use
#include "l2_pf_regions.hpp"   // ... and a layer wider than one streamed slot owns a run of them
#include "l2_fill_order.hpp"   // ... and which rows the cards' own cache already answers
#include "l2_evac_book.hpp"   // FNX_PF_DELTA_SWAP: which rows a difference could bring in place of the whole row
#include "delta_apply.hpp"   // FNX_PF_DELTA_FOLD: the band a difference is added onto, and the launch that adds it
#include "delta_fold.hpp"   // ... with the ledger of which rows are differences, and where each one's channels are
#include "delta_decode.hpp"   // ... and how wide one difference row is, which is what travels in place of the row itself
#include "l8_tap.hpp"   // FNX_TAP_SPEC: the seats whose activations a desk run wants, and the tier step that answers them
#include "pf_pass_stats.hpp"   // ... and the per-pass bundles the swap and fold figures are answered into
#include "l4_bank.hpp"   // FNX_L4_PF_BANK: a streamed slot's row can come out of a cut bank instead of the platter
#include "l2_pf_min_rows.hpp"   // FNX_L2_PF_MIN_ROWS: when a pass is too short for the tier's stream to pay for itself
#include "l2_defer.hpp"   // Step 8z M3b: the tier's OWN later asks, so its reservation is a promise and not a moment
#include "../../tpopt/tp_opt.hpp"

#include <cuda_runtime.h>
#include <cuda_fp16.h>

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace fnx {
namespace l2 {
namespace pf {
namespace {

constexpr size_t MIB = 1u << 20;
constexpr int PF_PASS_MAX = 8;      // Engine::PF_PASS (engine.hpp:396): a pass has at most this many chunks
constexpr int PF_FILL = 256;        // prefill.cu's PF_FILL_THREADS: the tier fills its jobs the same way
constexpr int STEPS = NL * PF_PASS_MAX;   // a pass's largest step index (l * nk + j)
// how many streamed-expert slots one pass may overlap (FNX_L2_PF_PIPE). 2 is the rev.15-M2b-1 shape: fill layer l+1
// while layer l computes, so the link and the GEMM never meet. 3 or 4 keep two or three fills in flight, which is
// what the layer's whole 281 MiB needs (l2_offload reserves one envelope for all of them, l2_offload.cu:245)
constexpr int PF_PIPE_MAX = 4;
// how many chunk-row buffers the tier keeps (FNX_L2_PF_XRING). A rows copy is 21 MiB for a 2048-row chunk, and left
// on s5 it cannot start while the step before it computes; on its own lane (sx) it needs a slot of its own to land in
// while the GEMM still reads the previous one. 2 is the rev.15-M2b-1u shape, 3 lets one copy run a whole step ahead
constexpr int XRING_MAX = 4;

// FNX_ZERO_BOOT: how many page-locked lines a streamed pass may cut file rows into, and how many rows one line holds.
// The line is the unit the tier's copy engine reads before the CPU may write it again, so the ring is the whole
// footprint of a zero-boot stream -- ZB_SCRATCH_RING x ZB_SCRATCH_ROWS expert rows, about 110 MiB for this model --
// rather than every row a layer streams, which for a 512-expert layer would be four times its own slot.
constexpr int ZB_SCRATCH_RING = 8;
constexpr int ZB_SCRATCH_ROWS = 8;

// one host -> tier copy: a card's slice of one expert, straight out of its page-locked block (the same pieces
// l2_offload.cu:242-249 fills the arena from)
struct Piece {
    const char* src;
    char* dst;
    size_t len;
    // FNX_ZERO_BOOT: a row with no page-locked original, because a zero boot made none. `src` is null and these two
    // fields say what to cut instead: the expert, and the (card, layer) geometry that knows which bytes of the model's
    // own mapping that row is. fill_slot() cuts it into a page-locked line and copies the line.
    int expert = -1;
    const fnx::expert_fill::RowGeo* geo = nullptr;
    // which card this slice belongs to: a bank row is one pread shared by both cards, and the gather cuts one card
    // out of it. Only a `geo` piece needs it, and the page-locked pieces leave it at -1 as they always did.
    // A `geo` piece names it: the slot's fill asks src/l4_bank.hpp::fill_pf_row() with this number, and a piece that
    // left it at -1 is refused (counted) there rather than answered by accident.
    int card = -1;
    // Step 8z B-1c: the cold pool that answers THIS card's row, taken from the same record `geo` came from -- so the
    // two of them are one (card, layer) answer or neither is set, and the two widths cannot drift apart. A fill that
    // finds it null, or finds the row not in it, walks the model's mapping exactly where it always walked it.
    fnx::l3::Pool* pool = nullptr;
};

struct S {
    bool want = false, ok = false;
    std::string why;
    Model* mp = nullptr;        // the engine's model, for the cards' devices and layer tables
    int dev = -1, max_rows = 0, ffs = 0, ring = 2, npipe = 2, xring = 2;
    bool stream = true;         // the experts host RAM holds also go to the tier (FNX_L2_PF_STREAM)
    bool auto_slots = true;     // FNX_L2_PF_AUTO: size the slots by what a layer really streams, rather than by npipe alone
    bool pull = true;           // FNX_L2_PF_PULL: the addend travels to the card on a stream of its own
    bool xcopy = true;          // FNX_L2_PF_XCOPY: a chunk's rows travel on a lane of their own, ahead of the GEMMs
    bool timing = false;        // FNX_L2_PF_TIMING: the tier's own breakdown, one line a pass
    bool add_h = true;          // FNX_L2_PF_FP16: an addend comes back as f16 rows, half the bytes over the host relay
    int add_bytes = 4;          // one addend row in bytes: 2 with the above, 4 with rev.15-M2b-1v's f32 rows
    bool early_in = true;       // FNX_L2_PF_EARLY_IN: card 0 marks its rows ready before its router runs
    int dst_ring = 2;           // landing slots per card (>= ring), so a pull does not queue behind the sum it follows
    bool moe_q8 = false;        // FNX_PF_MOE_Q8: the cards' experts run q8_1, whose activation twin the tier has not got
    char* slot[PF_PIPE_MAX] = {};
    char* env = nullptr;        // the envelope those slots are one cut out of (l2_offload.cu:238-259 sized it)
    size_t env_bytes = 0;
    float* part = nullptr;      // [C * TOPK][N]
    float* gu = nullptr;        // [C * TOPK][2 * ffs]
    uint16_t* h16 = nullptr;    // [C * TOPK][ffs]
    char* xin[XRING_MAX] = {};  // a chunk's activation rows, f16 (s.xring of them, by step modulo)
    int* topi[XRING_MAX] = {};
    float* topw[XRING_MAX] = {};  // masked by the run table, so the reduce needs no mask of its own
    int prev_read[XRING_MAX] = {};  // the last step that read a rows slot: the lane waits for exactly that one, so a
                                    // layer that stayed on the cards cannot leave the wait naming a stale slot
    int* cnt = nullptr, *jbase = nullptr, *njobs = nullptr;
    BigJob* jobs_gu = nullptr;
    BigJob* jobs_dn = nullptr;
    char* vec = nullptr;        // [card][ring slot][C * N * add_bytes]: one card's addend for a step, on the tier
    char* l2_in[NCARD] = {};    // the same, on the card that sums it (f16 rows with FNX_L2_PF_FP16, f32 rows without)
    char** ep[NCARD][2][PF_PIPE_MAX] = {};   // device [NL * NEXP] per card and kind, one set per streamed slot
    char** hep[NCARD][2][PF_PIPE_MAX] = {};  // pinned staging for those tables
    int* run_tier = nullptr;    // device, on the tier: [NL * NEXP], 1 = the tier runs this expert
    int* run_host = nullptr;    // mapped pinned host [NL * NEXP], 1 = the card runs it (the cards read it directly)
    std::vector<int> take;      // host [NL * NEXP], 1 = the tier runs it
    std::vector<long long> off; // its byte offset in slot[l % npipe] (-1: already in the arena)
    std::vector<Piece> pieces[NL];
    // FNX_ZERO_BOOT: page-locked lines a file row is cut into, and the event that says the copies which read a line
    // are over. The CPU writes these bytes, so no stream orders them against the copy still reading them: a line is
    // closed with an event on sc and waited out before it is written again. The ring is opened on the first row that
    // needs one, never at set-up -- a run with the switch off allocates nothing here.
    char* zb_scr[ZB_SCRATCH_RING] = {};
    cudaEvent_t zb_ev[ZB_SCRATCH_RING] = {};
    int zb_next = 0;
    size_t zb_maxrow = 0;   // the widest expert row any layer streams: what one line is sized by
    int wide_said = 0;      // FNX_ZERO_BOOT only: how many of these plans have said a layer did not fit
    bool ltake[NL] = {};
    int taken = 0, n_arena = 0, n_stream = 0;
    size_t stream_bytes = 0;
    // FNX_L2_PF_MIN_ROWS (Step 8z generalized M1): the pass length below which this tier does not stream at all,
    // decided once (so a bench of six passes compares against one number rather than six) and frozen for the run.
    // -1 = not decided yet, 0 = no gate: exactly the old build, where the only rows bound is MAXT at plan() below.
    int gate_rows = -1;
    int gate_wait_said = 0;     // an unseated auto answer says so once, not once per pass
    int gate_garbage_said = 0;  // ... and so does a FNX_L2_PF_MIN_ROWS the launcher somehow let through
    fnx::l2pf::GateShape gate_shape;   // what an auto answer was made of, so the boot line can name its inputs
    // FNX_PF_DELTA_SWAP and FNX_PF_DELTA_FOLD: what a pass decided lives in that pass's own SwapPass / FoldPass
    // locals (pf_pass_stats.hpp), planned into them and printed from them. They sat in this struct until
    // run/20261222-074007/s3bon:158-172, where three `0 streamed 0 MiB` passes went on printing the warm pass's
    // `swap 0 delta / 10310 whole for 21115 of 21115 MiB` and `no_entry 10310` because nothing wrote them again.
    // FNX_PF_DELTA_FOLD (Step 3a): a row the delta ledger knows as "base plus a difference" can be answered in two
    // pieces. The tier keeps each such base once, in its own store, and k_delta_apply adds the difference after the
    // GEMM that read the base. Everything below exists only with the switch on: an off run allocates none of it,
    // launches none of it, and copies the bytes it always copied. Off is the default, and off is what every run
    // before Step 3 was.
    bool fold_on = false;
    char* fold_store = nullptr;    size_t fold_store_bytes = 0, fold_store_used = 0;   // the bases, one per card
    char* fold_basis = nullptr;    size_t fold_basis_bytes = 0, fold_basis_used = 0;   // the bank's vectors, once
    DeltaTab* fold_tabs = nullptr;      // device [NL * NEXP]: what may be added, and with what
    unsigned char* fold_bad = nullptr;  // device [NL * NEXP]: an addition that could not be written
    std::vector<DeltaTab> fold_tabs_host;
    std::vector<unsigned char> fold_bad_host;
    std::vector<const float*> fold_basis_dev;   // by basis index, this tier's copy (empty until one is asked for)
    // Step 3b-2: the same two tables for an ACTIVE_CHAN_DELTA row, whose difference names channels instead of
    // multiplying vectors. `fold_mask_dev` is one tier copy of a bank's ascending channel list (shared by every row
    // of that bank, like the basis vectors above), and `fold_val_at` / `fold_val_gen` remember where a row's own
    // floats were put and which noting of that row they belong to. Nothing here exists with the switch off.
    DeltaChanTab* fold_chan_tabs = nullptr;
    std::vector<DeltaChanTab> fold_chan_tabs_host;
    std::vector<const unsigned int*> fold_mask_dev;
    std::vector<long long> fold_val_at;
    std::vector<unsigned long long> fold_val_gen;
    std::vector<int> fold_chan_ln;               // [layer]: how many of this layer's rows are masked rows
    // Step 3b': a third table for a third tag -- one plane of an integer split, whose row payload *is* the table
    // (bits, and the value one set bit adds). It gets its own table and its own per-layer count for the same reason
    // the other two do: a layer whose rows are all low-rank must not pay for a launch that adds nothing, and the
    // three kernels must stay three symbols (docs/step3_delta_fold_design.md 0.2). A plane row has no bank-shared
    // material, so it borrows fold_val_at / fold_val_gen below -- a row is one kind or another, never both.
    DeltaPlaneTab* fold_plane_tabs = nullptr;    // device [NL * NEXP]
    std::vector<DeltaPlaneTab> fold_plane_tabs_host;
    std::vector<int> fold_plane_ln;              // [layer]: how many of this layer's rows are plane rows
    std::vector<long long> fold_at;             // [row * NCARD + card]: where this row's base sits, -1 = not yet
    std::vector<unsigned char> fold_res;        // [row]: this pass, this row arrives as base plus difference
    std::vector<unsigned long long> fold_hgen;  // [row]: the ledger generation that wrote the base's line
    std::vector<int> fold_ln;                   // [layer]: how many rows of this layer fold, 0 skips both launches
    std::vector<DeltaBand> fold_band;           // [layer * NCARD + card][2]: the channel map, built once a plan
    std::vector<unsigned char> fold_band_ok;
    // Step 8b-3: did a difference actually go onto an answer? Every figure above this line answers "what did the plan
    // decide", and the plan's own line (the `fnx: l2pf: fold:` one, printed under FNX_PF_TIMING only) is per pass and
    // gone by the time anyone reads a status page. What an operator asks on a live server is one step later: the
    // ledger was registered, so is the difference riding on the answers *now*? `fold_fired` counts the low-rank
    // additions that really went out - layer, card and band each being one launch, which is what the kernel saw - and
    // `fold_fired_rows` the rows those launches covered. Both are host-side counters beside a launch, never a kernel,
    // so Gate B's device image does not move by one symbol.
    unsigned long long fold_fired = 0, fold_fired_rows = 0;
    // Step 8b-5: the same two figures for the *decode* half. A decode round is a different caller, on the tier's own
    // decode stream, answering one window at a time -- and an operator has to be able to tell "the prompt pass
    // folded" from "the tokens being written right now fold". Kept apart for that reason, and host-side beside a
    // launch exactly as the pair above is, so again no symbol of Gate B's device image moves.
    unsigned long long dec_fired = 0, dec_fired_rows = 0;
    // Step 8b-3b, the desk run of 2026-12-29: `fired` stayed 0 and nothing on a serving process said why.  The plan
    // line that would have (`fnx: l2pf: fold: N of M streamed rows ...`) only prints under FNX_PF_TIMING, and a
    // serving process does not set it -- so the two questions a status page has to answer moved here.
    // `fold_arena_seats` is how many rows the last plan wired a difference onto were seats the arena is holding: 0
    // unless FNX_PF_DELTA_FOLD_SEAT is on, and the figure that says whether a difference is riding on a prompt too
    // short to stream a single row.  `fold_no_mirror` is that plan's count of streamed rows refused because no
    // page-locked copy of their base existed to be checked (delta_fold.hpp's Why::NoMirror).
    int fold_arena_seats = 0, fold_no_mirror = 0;
    std::vector<char> fold_scratch;   // one seat's row, read off the arena to check a resident base once
    int fold_reload_gen = 0;    // reload boundaries this process has taken: 0 means its ledger is the boot's own
    // fold_delta / fold_whole / fold_marked / fold_basis_up / fold_base_bytes / fold_why are the FoldPass local a
    // plan carries (pf_pass_stats.hpp). What stays here is what really outlives the pass that made it: the bases
    // in the tier's own store, the vectors loaded once, and the row tables the next pass reads back.
    size_t slot_bytes = 0;      // one streamed-expert slot (s.npipe of them)
    size_t xin_bytes = 0;       // one card's activation rows for a chunk, as f16 or q8_1
    cudaStream_t s5 = nullptr, sc = nullptr, sx = nullptr;
    cudaStream_t pull_st[NCARD] = {};   // the card's own addend lane: made and destroyed on that card, never on the tier
    cudaEvent_t ev_in[STEPS] = {}, ev_xread[STEPS] = {};
    cudaEvent_t ev_pair[STEPS] = {};     // card 0's top-k pairs are ready: the rows lane waits it before copying them
    cudaEvent_t ev_done[NCARD][STEPS] = {};  // one per card: its own shard's addend is ready before the other's GEMM ran
    cudaEvent_t ev_rows[XRING_MAX] = {};     // rows landed on the tier: the lane records it, the GEMM stream waits for it
    cudaEvent_t ev_layer[PF_PIPE_MAX] = {};   // one slot read, by slot: recorded on s5, waited by sc before that slot is filled again
    cudaEvent_t ev_fill[PF_PIPE_MAX] = {};    // one slot fill, by slot: recorded on sc, waited by s5 before the layer's GEMM
    cudaEvent_t ev_cons[NCARD][PF_PASS_MAX] = {};
    cudaEvent_t ev_pull[NCARD][PF_PASS_MAX] = {};   // an addend has landed in a card's landing slot (the pull lane records it)
    cudaEvent_t ev_read[NCARD][PF_PASS_MAX] = {};   // ... and the card's sum has read it again (that card records it)
    // Two flags a DIFFERENT thread asks about: a bank lease wants to know whether a prompt pass is in flight before
    // it hands a host block back (prefill.cu reads what it latched later, on its own thread). Plain bools would let
    // that reader spin on a cached byte forever, so both are atomic; every `s.pass &&` below is an acquire load,
    // which on x86 is the same single mov it was before. The writes are pass boundaries, never a layer.
    std::atomic<bool> pass{false};
    std::atomic<int> in_prefill{0};   // guards open right now, tier pass or not
    int nk = 0, rows = 0;
    int filled_to = -1;         // the deepest layer whose slot fill this pass has handed to sc (layer_in runs each one once)
    // FNX_ZERO_BOOT: which run of streamed slots each layer's bytes land in, and what a fill of it has to wait for
    // (l2_pf_regions.hpp). A layer that fits one slot - and every layer, with the switch off - gets reg = {l % npipe,
    // 1}, which is the address and the single event every run before this used. reg_prev names the deepest earlier
    // layer that may still be reading this one's run: a fill waits that layer's ev_layer before it copies, so
    // layer_in holds a fill back until that step has gone out (ran_layer) and the wait names the read it means.
    pfreg::Reg reg[NL] = {};
    int reg_prev[NL] = {};
    int ran_layer = -1;         // the deepest layer whose step has closed its slots this pass (its ev_layer records)
    // FNX_L4_PF_BANK (Step 4c): where the bank ledger stood when this pass began. end_pass() prints the difference,
    // which is this pass's own line -- the running ledger inside a fill is rate limited to one every five seconds,
    // so a pass of a few hundred slot fills would otherwise report only its first row (run/20261223-125426).
    fnx::l4bank::Counts pf_base;
    // ... and the first sentence this pass's refusals carried back. One string, remembered once: the twelve
    // columns say how many rows went to the model's mapping, and this says why the first of them did. Only the
    // pass that answered nothing prints it (end_pass()), so a healthy pass pays no line and the hot loop pays no
    // print -- just the test that already decided whether the sentence is still empty.
    std::string pf_why;
    // FNX_L2_PF_TIMING only: four marks per step (tm_a / tm_b on whatever lane carries the rows, tm_d / tm_c on the
    // GEMM stream), two per fill on sc, two per step on the lane that carries an
    // addend to a card. They are made with timing (a timing event costs a little, a disabled one does not answer an
    // elapsed query), and only the ones this pass recorded count (tm_step / tm_fill), so a layer that stayed on the
    // cards cannot feed the totals with an older pass's pair.
    cudaEvent_t tm_a[STEPS] = {}, tm_b[STEPS] = {}, tm_c[STEPS] = {}, tm_d[STEPS] = {};
    cudaEvent_t tm_f0[NL] = {}, tm_f1[NL] = {};
    cudaEvent_t tm_q0[NCARD][STEPS] = {}, tm_q1[NCARD][STEPS] = {};
    std::vector<unsigned char> tm_step, tm_fill;
    int tm_pass = 0;            // the pass number those marks belong to, so one pass reports exactly once
};

S& g() {
    static S s;
    return s;
}

// The first byte of the run of streamed slots layer l owns. With one slot per layer this is exactly s.slot[l % npipe],
// because split_slots cuts those slots out of the envelope at env + q * slot_bytes - so a run of one is the address
// every pass has always used, and the copies, the tier's tables and the events all name it the same way.
inline char* reg_addr(const S& s, int l) {
    return s.env + (size_t) s.reg[l].base * s.slot_bytes;
}

inline int blocks_for(size_t n, int threads = 256) {
    const size_t b = (n + (size_t) threads - 1) / (size_t) threads;
    return (int) (b > 65535u ? 65535u : b);
}

// pair p's expert count (the cards' k_pf_count, for the tier's own copy of topi)
__global__ void k_l2_count(const int* __restrict__ topi, int P, int* __restrict__ cnt) {
    for (int p = blockIdx.x * blockDim.x + threadIdx.x; p < P; p += gridDim.x * blockDim.x) atomicAdd(&cnt[topi[p]], 1);
}
// the jobs, of the experts that run here only: an expert the tier does not own gets no job slot at all, so the blocks
// past *njobs return before they touch a weight (moe_mma.cuh:311, moe.cuh:468)
__global__ void k_l2_jobbase(const int* __restrict__ cnt, int* __restrict__ jbase, int* __restrict__ njobs,
                             const int* __restrict__ run) {
    __shared__ int s[NEXP];
    const int e = threadIdx.x;
    const int nj = (run && !run[e]) ? 0 : (cnt[e] + PF_JOB - 1) / PF_JOB;
    s[e] = nj;
    __syncthreads();
    for (int o = 1; o < NEXP; o <<= 1) {
        const int a = e >= o ? s[e - o] : 0;
        __syncthreads();
        s[e] += a;
        __syncthreads();
    }
    jbase[e] = s[e] - nj;
    if (e == NEXP - 1) njobs[0] = s[e];
}
// the same fill as the cards' k_pf_fill (same pair order, so a pair lands in the same job either way), stopped short
// of the experts that do not run here
__global__ void __launch_bounds__(PF_FILL) k_l2_fill(const int* __restrict__ topi, int P, const int* __restrict__ cnt,
                                                     const int* __restrict__ jbase, BigJob* __restrict__ gu,
                                                     BigJob* __restrict__ dn, const int* __restrict__ run) {
    const int e = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    if (cnt[e] == 0 || (run && !run[e])) return;
    __shared__ int wsum[PF_FILL / 32];
    int base = 0;
    for (int p0 = 0; p0 < P; p0 += PF_FILL) {
        const int p = p0 + tid;
        const bool mine = p < P && topi[p] == e;
        const unsigned m = __ballot_sync(0xffffffffu, mine);
        if (lane == 0) wsum[warp] = __popc(m);
        __syncthreads();
        int before = 0, total = 0;
#pragma unroll
        for (int w = 0; w < PF_FILL / 32; ++w) {
            before += w < warp ? wsum[w] : 0;
            total += wsum[w];
        }
        if (mine) {
            const int s = base + before + __popc(m & ((1u << lane) - 1u)), j = jbase[e] + s / PF_JOB, k = s % PF_JOB;
            gu[j].y[k] = p / TOPK;
            gu[j].out[k] = p;
            dn[j].y[k] = p;
            dn[j].out[k] = p;
            if (k == 0) {
                gu[j].w = dn[j].w = e;
                gu[j].n = dn[j].n = min(PF_JOB, cnt[e] - (s / PF_JOB) * PF_JOB);
            }
        }
        base += total;
        __syncthreads();
    }
}
// topw with the experts that do not run here zeroed: their pair rows of part stay whatever they were, and a zero
// weight makes them worth nothing (the same trick both sides use, so no pair is counted twice or missed)
__global__ void k_l2_topw_mask(const int* __restrict__ topi, const float* __restrict__ topw, float* __restrict__ out, int P,
                               const int* __restrict__ run) {
    for (int p = blockIdx.x * blockDim.x + threadIdx.x; p < P; p += gridDim.x * blockDim.x)
        out[p] = run[topi[p]] ? topw[p] : 0.f;
}
// one card's addend: its own part rows, weighted. Rows of `vec` are written, never added to, so no clear is needed
template <bool H16>   // rev.15-M2b-1w: f16 rows halve what a card has to take back over its link (FNX_L2_PF_FP16)
__global__ void k_l2_reduce(const float* __restrict__ part, const int* __restrict__ topi, const float* __restrict__ topw,
                            void* __restrict__ vec, int C) {
    for (size_t e = blockIdx.x * (size_t) blockDim.x + threadIdx.x; e < (size_t) C * N; e += (size_t) gridDim.x * blockDim.x) {
        const int t = (int) (e / N), i = (int) (e % N);
        float s = 0.f;
#pragma unroll
        for (int k = 0; k < TOPK; ++k) {
            const int p = t * TOPK + k;
            // a pair the cards run is masked to 0 here and has no part row on this card: skipping it rather than
            // multiplying it keeps every finite sum bit-identical and never reads a row this card did not write
            const float wv = topw[p];
            if (wv != 0.f) s = fmaf(wv, part[((size_t) p) * N + i], s);
        }
        // rows of `vec` are written, never added to, so no clear is needed; f16 is one rounding of a sum the card
        // rounds to f16 again when it packs its side of the AllReduce (prefill.cu's k_pfr_pack), and a weight that
        // large would already have packed to inf on its own
        if constexpr (H16) reinterpret_cast<__half*>(vec)[e] = __float2half_rn(s);
        else reinterpret_cast<float*>(vec)[e] = s;
    }
}

// The tier is a second device, and CUDA is strict about which one a handle belongs to: cudaEventRecord needs the
// event and the stream in the same CUDA context, so an event is made on the device whose stream records it and dies
// there too. Every entry point that switches to the tier switches back with this, on every path it can leave by.
struct DevGuard {
    int prev = 0;
    bool ok = false;

    explicit DevGuard(int dev) { ok = cudaGetDevice(&prev) == cudaSuccess && cudaSetDevice(dev) == cudaSuccess; }
    ~DevGuard() {
        if (ok) cudaSetDevice(prev);
    }
    DevGuard(const DevGuard&) = delete;
    DevGuard& operator=(const DevGuard&) = delete;
};

void free_rows(S& s) {
    if (s.part) cudaFree(s.part);
    if (s.gu) cudaFree(s.gu);
    if (s.h16) cudaFree(s.h16);
    for (char*& p : s.xin) {
        if (p) cudaFree(p);
        p = nullptr;
    }
    for (int q = 0; q < XRING_MAX; ++q) {
        if (s.topi[q]) cudaFree(s.topi[q]);
        s.topi[q] = nullptr;
        if (s.topw[q]) cudaFree(s.topw[q]);
        s.topw[q] = nullptr;
    }
    if (s.cnt) cudaFree(s.cnt);
    if (s.jbase) cudaFree(s.jbase);
    if (s.njobs) cudaFree(s.njobs);
    if (s.jobs_gu) cudaFree(s.jobs_gu);
    if (s.jobs_dn) cudaFree(s.jobs_dn);
    if (s.vec) cudaFree(s.vec);
    s.part = s.gu = nullptr;
    s.h16 = nullptr;
    s.cnt = s.jbase = s.njobs = nullptr;
    s.jobs_gu = s.jobs_dn = nullptr;
    s.vec = nullptr;
    for (int t = 0; t < NCARD; ++t) {   // the landing place of an addend, freed where it was made: on that card
        DevGuard on_card(s.mp ? s.mp->cards[(size_t) t].dev : s.dev);
        if (s.l2_in[t]) cudaFree(s.l2_in[t]);
        s.l2_in[t] = nullptr;
    }
}

// FNX_ZERO_BOOT: let go of the scratch ring. A line is host page-locked memory and its event marks the copies that
// read it, so both go together; an event nothing recorded destroys cleanly, which is what a pass that never streamed
// a file row leaves behind. The caller already stands on the tier's device.
void zb_free(S& s) {
    for (int i = 0; i < ZB_SCRATCH_RING; ++i) {
        if (s.zb_scr[i]) cudaFreeHost(s.zb_scr[i]);
        s.zb_scr[i] = nullptr;
        if (s.zb_ev[i]) cudaEventDestroy(s.zb_ev[i]);
        s.zb_ev[i] = nullptr;
    }
    s.zb_next = 0;
}

void free_all(S& s) {
    DevGuard on_tier(s.dev);   // what is left here is the tier's: its rows, slots, tables, events and streams
    free_rows(s);
    // FNX_ZERO_BOOT: the scratch lines are the tier's page-locked memory too, made on the first fill that asked for
    // one - so they die here, and on a fill that could not open its ring, by the same hand
    zb_free(s);
    for (char*& p : s.slot) {
        if (p) cudaFree(p);
        p = nullptr;
    }
    if (s.env) cudaFree(s.env);
    s.env = nullptr;
    s.env_bytes = 0;
    // FNX_PF_DELTA_FOLD: the base store and the vector store die with the rest of the tier, and every offset into
    // them goes back to "never": the delta ledger may keep what a row *is*, but nothing in it may keep an address
    // that has stopped being good.
    if (s.fold_plane_tabs) cudaFree(s.fold_plane_tabs);
    if (s.fold_tabs) cudaFree(s.fold_tabs);
    if (s.fold_bad) cudaFree(s.fold_bad);
    if (s.fold_basis) cudaFree(s.fold_basis);
    if (s.fold_store) cudaFree(s.fold_store);
    s.fold_plane_tabs = nullptr;
    s.fold_tabs = nullptr;
    s.fold_bad = nullptr;
    s.fold_basis = nullptr;
    s.fold_store = nullptr;
    s.fold_on = false;
    s.fold_store_bytes = s.fold_basis_bytes = s.fold_store_used = s.fold_basis_used = 0;
    s.fold_basis_dev.clear();
    std::fill(s.fold_at.begin(), s.fold_at.end(), (long long) -1);
    std::fill(s.fold_hgen.begin(), s.fold_hgen.end(), (unsigned long long) 0);
    std::fill(s.fold_res.begin(), s.fold_res.end(), (unsigned char) 0);
    if (s.run_tier) cudaFree(s.run_tier);
    if (s.run_host) cudaFreeHost(s.run_host);
    s.run_tier = nullptr;
    s.run_host = nullptr;
    for (int t = 0; t < NCARD; ++t)
        for (int q = 0; q < 2; ++q)
            for (int r = 0; r < PF_PIPE_MAX; ++r) {
                if (s.ep[t][q][r]) cudaFree(s.ep[t][q][r]);
                s.ep[t][q][r] = nullptr;
                if (s.hep[t][q][r]) cudaFreeHost(s.hep[t][q][r]);
                s.hep[t][q][r] = nullptr;
            }
    // an event dies where it was made: ev_in with the card that records it, ev_cons with the card that sums an
    // addend, the tier's own four with the tier. Destroying one from another device is not what keeps it correct.
    for (int t = 0; t < NCARD; ++t) {
        DevGuard on_card(s.mp ? s.mp->cards[(size_t) t].dev : s.dev);
        if (t == 0)
            for (int q = 0; q < STEPS; ++q) {
                if (s.ev_in[q]) cudaEventDestroy(s.ev_in[q]);
                s.ev_in[q] = nullptr;
                if (s.ev_pair[q]) cudaEventDestroy(s.ev_pair[q]);   // made here too, so it dies here too
                s.ev_pair[q] = nullptr;
            }
        for (int r = 0; r < PF_PASS_MAX; ++r) {
            if (s.ev_cons[t][r]) cudaEventDestroy(s.ev_cons[t][r]);
            s.ev_cons[t][r] = nullptr;
            if (s.ev_pull[t][r]) cudaEventDestroy(s.ev_pull[t][r]);
            s.ev_pull[t][r] = nullptr;
            if (s.ev_read[t][r]) cudaEventDestroy(s.ev_read[t][r]);
            s.ev_read[t][r] = nullptr;
        }
        for (int q = 0; q < STEPS; ++q) {
            if (s.tm_q0[t][q]) cudaEventDestroy(s.tm_q0[t][q]);
            s.tm_q0[t][q] = nullptr;
            if (s.tm_q1[t][q]) cudaEventDestroy(s.tm_q1[t][q]);
            s.tm_q1[t][q] = nullptr;
        }
        if (s.pull_st[t]) cudaStreamDestroy(s.pull_st[t]);
        s.pull_st[t] = nullptr;
    }
    for (int t = 0; t < NCARD; ++t)
        for (int q = 0; q < STEPS; ++q) {
            if (s.ev_done[t][q]) cudaEventDestroy(s.ev_done[t][q]);
            s.ev_done[t][q] = nullptr;
        }
    for (cudaEvent_t* ev : {s.ev_xread})
        for (int q = 0; q < STEPS; ++q) {
            if (ev[q]) cudaEventDestroy(ev[q]);
            ev[q] = nullptr;
        }
    for (cudaEvent_t& ev : s.ev_rows) {
        if (ev) cudaEventDestroy(ev);
        ev = nullptr;
    }
    for (cudaEvent_t& ev : s.ev_layer) {
        if (ev) cudaEventDestroy(ev);
        ev = nullptr;
    }
    for (cudaEvent_t& ev : s.ev_fill) {
        if (ev) cudaEventDestroy(ev);
        ev = nullptr;
    }
    for (cudaEvent_t* ev : {s.tm_a, s.tm_b, s.tm_c, s.tm_d})
        for (int q = 0; q < STEPS; ++q) {
            if (ev[q]) cudaEventDestroy(ev[q]);
            ev[q] = nullptr;
        }
    for (cudaEvent_t* ev : {s.tm_f0, s.tm_f1})
        for (int q = 0; q < NL; ++q) {
            if (ev[q]) cudaEventDestroy(ev[q]);
            ev[q] = nullptr;
        }
    if (s.s5) cudaStreamDestroy(s.s5);
    if (s.sc) cudaStreamDestroy(s.sc);
    if (s.sx) cudaStreamDestroy(s.sx);
    s.s5 = s.sc = s.sx = nullptr;
    s.slot_bytes = 0;
}

// One prompt chunk's tier-side buffers, sized the way alloc_rows() below sizes them: one place, so the number the
// arena's envelope is cut against (l2_pf.hpp's deferred_rows_bytes, read by l2_offload.cu before the arena asks for
// a byte) and the bytes that actually reach the card cannot drift apart. alloc_rows() checks its own running total
// against this and says so if they ever disagree. The SHAPE lives in l2_defer.hpp's chunk_bytes() -- the same
// function Gate S's phase 12 grades and the envelope is priced against, so no test re-derives it. The cards' addend
// landing place (s.l2_in, :636) is NOT in it: it lives on the tensor-parallel cards, and this reservation is tier 2.
size_t row_ask(int ffs, int ring, int xring, int add_bytes, size_t rows) {
    return fnx::l2defer::chunk_bytes(rows, (size_t) TOPK, (size_t) N, (size_t) ffs, ring, xring, add_bytes,
                                     (size_t) NEXP, NCARD, (size_t) PF_JOB, sizeof(BigJob), q8_1_bytes(N));
}

// The enforcement half of the two-tier contract (l2_defer.hpp): every ask made after the arena was cut has to leave
// tier 1 standing. start() reads the card once and counts down, so a chain of small asks cannot each pass a check
// made against the same free number. With the contract off - which is what classic always is - left is unbounded
// and the behaviour is exactly the one every build before this one had: ask, halve, retry.
struct TierRoom {
    size_t left = ~(size_t) 0;
    bool guarded = false;
    void start() {
        guarded = fnx::l2defer::contract_on();
        if (!guarded) return;
        size_t free_b = 0, total_b = 0;
        if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) {
            guarded = false;   // a card that will not answer is not why a working server stops
            return;
        }
        const double r = fnx::l2res::resolve(l2::ctx().reserve_gib, (double) total_b / fnx::l2defer::kGib,
                                             fnx::l2res::external_gib());
        const size_t keep = (size_t) (r * fnx::l2defer::kGib);
        left = free_b > keep ? free_b - keep : 0;
    }
    bool take(size_t n) {
        if (n > left) return false;
        left -= n;
        return true;
    }
};

// the row-sized buffers, at most `rows` chunk rows; freed and tried again at half the size when the card says no,
// and refused whole when the chunk would bring the card under its reservation - a smaller chunk answers, never a
// growth loop that stops seeing a free card (logs/tmp/s8z_gen_m3_systest_report.md sec.6-2)
bool alloc_rows(S& s, size_t rows) {
    const size_t P = rows * TOPK;
    const size_t priced = row_ask(s.ffs, s.ring, s.xring, s.add_bytes, rows);
    size_t got = 0;
    TierRoom room;
    room.start();
    // A refusal the tier LIVES WITH must not stay in the CUDA runtime's last-error slot. alloc_rows() is a
    // halve-and-retry loop: it is designed to be told no, and the run carries on with a smaller chunk. But the next
    // cudaGetLastError() checkpoint in the process belongs to somebody else -- on the 2027-01-01 8010 boot it was
    // prefill.cu:735 `ckc(cudaGetLastError(), "hc read")`, which signed a "prefill: hc read: out of memory" for a
    // refusal made here (pf_hc_read() :687-:735 asks the card for no memory at all, so error 2 cannot be born there).
    auto try_alloc = [&](void** p, size_t n) {
        if (!room.take(n)) {
            *p = nullptr;
            return false;
        }
        if (cudaMalloc(p, n ? n : 1) != cudaSuccess) {
            *p = nullptr;
            (void) cudaGetLastError();   // asked and answered: a chunk the card will not take is an answer, not an error
            return false;
        }
        got += n;
        return true;
    };
    s.xin_bytes = std::max(rows * N * sizeof(__half), rows * q8_1_bytes(N));
    // the rows slots: s.xring of them, so the lane may keep one copy landing while the GEMM reads the previous one.
    // setup narrows s.xring before it narrows the chunk, so a tier with little room left keeps the lane rather than
    // losing the tier
    auto try_xrows = [&]() {
        for (int q = 0; q < s.xring; ++q)
            if (!try_alloc((void**) &s.xin[q], s.xin_bytes)) return false;
        for (int q = 0; q < s.xring; ++q)
            if (!try_alloc((void**) &s.topi[q], P * sizeof(int))) return false;
        for (int q = 0; q < s.xring; ++q)
            if (!try_alloc((void**) &s.topw[q], P * sizeof(float))) return false;
        return true;
    };
    bool all = try_alloc((void**) &s.part, P * N * sizeof(float)) &&
               try_alloc((void**) &s.gu, P * 2 * s.ffs * sizeof(float)) && try_alloc((void**) &s.h16, P * s.ffs * sizeof(__half)) &&
               try_xrows() &&
               try_alloc((void**) &s.cnt, NEXP * sizeof(int)) && try_alloc((void**) &s.jbase, NEXP * sizeof(int)) &&
               try_alloc((void**) &s.njobs, sizeof(int)) && try_alloc((void**) &s.jobs_gu, (P / PF_JOB + NEXP) * sizeof(BigJob)) &&
               try_alloc((void**) &s.jobs_dn, (P / PF_JOB + NEXP) * sizeof(BigJob)) &&
               try_alloc((void**) &s.vec, (size_t) s.ring * NCARD * rows * N * (size_t) s.add_bytes);
    if (!all) return false;
    // the pair rows of an expert the tier does not run are read with a zero weight: zero them once, so 0 * stale is 0
    // and never whatever cudaMalloc left there (a NaN would reach the sum)
    if (cudaMemsetAsync(s.part, 0, P * N * sizeof(float), s.s5) != cudaSuccess) {
        (void) cudaGetLastError();   // same: the chunk is going back to be halved
        return false;
    }
    for (int t = 0; t < NCARD; ++t) {
        DevGuard on_card(s.mp->cards[(size_t) t].dev);   // the addend landing place lives on the card that sums it
        if (!on_card.ok) return false;
        // dst_ring, not ring: with FNX_L2_PF_PULL the lane that carries an addend runs ahead of the card's sum, and the
        // slots are what lets it (collect waits ev_read before it reuses one, so the depth only buys slack)
        if (cudaMalloc((void**) &s.l2_in[t], (size_t) s.dst_ring * rows * N * (size_t) s.add_bytes) != cudaSuccess) {
            s.l2_in[t] = nullptr;
            (void) cudaGetLastError();   // the card said no to this chunk: halve it, leak nothing
            return false;
        }
    }
    if (got != priced)   // row_ask() and this function are one number, and the arena was cut against it
        std::fprintf(stderr, "fnx: l2pf: rows: the chunk priced for the envelope is %zu bytes, the chunk that landed"
                             " is %zu\n", priced, got);
    s.max_rows = (int) rows;
    return true;
}

// How the streamed-expert slots are cut. One layer's streamed experts all live in one slot, so a slot has to be as
// wide as the widest layer a pass wants to stream; plan counts that (need_max, in the same expert order it fills the
// slot with) before it cuts anything, and calls this with it. The envelope is the one envelope l2_offload reserved
// for streaming and took out of the card's budget before the arena asked for a byte (l2_offload.cu:238-259, "two
// slots, with 2 GiB of arena still standing"), so cutting the same envelope into three or four slots spends nothing
// the desktop has not already given up, and a pass whose layer fits into one slot copies nothing up the link at all
// (the "copied in" line of the pass says when it does).
//
// Only when even two slots of that envelope are too narrow does the envelope itself grow, and then only out of the
// memory free above FNX_L2_RESERVE_GIB (l2_offload.hpp's reserve, never below 2 GiB): the wider one is taken before
// the old one goes, so the reserve is measured against a tier that still holds both, never against a half-freed one.
// A card that will not give it keeps the slots as they are and plan hands the tail of that layer back to the cards,
// which is the same short fill a too-small slot always was. The caller's device comes back either way.
static void split_slots(S& s, size_t need_max) {
    if (!s.env || s.env_bytes < 2 * MIB) return;
    tpopt::WaitGuard guard("the expert tier's slots");
    DevGuard on_tier(s.dev);
    if (!on_tier.ok) return;
    auto cut = [&](int n) { return s.env_bytes / (size_t) n / MIB * MIB; };
    int want = s.npipe;
    if (s.auto_slots) {
        for (int n = s.npipe; n >= 2; --n)
            if (cut(n) >= need_max) {
                want = n;
                break;
            }
    }
    if (s.auto_slots && need_max > cut(want)) {   // the envelope is the narrow thing, not the cut: widen it, carefully
        size_t free_b = 0, total_b = 0;
        if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess) {
            // Step 8z M3 column 4: the room the tier must leave is fnx::l2res' answer for THIS card -- the operator's
            // FNX_L2_RESERVE_GIB, the room somebody OUTSIDE the engine is holding (FNX_L2_EXTERNAL_RESERVE_GIB, which
            // scripts/prod_8010_ctl.sh sets from GROW_FREE_MIB_FLOOR so the online growth loop's free-MiB floor and the
            // engine's reservation stop being two different numbers), and 10 % of the card, under a quarter-of-card
            // ceiling. The hardcoded 2.0 GiB floor this line used to fall back to silently outranked
            // FNX_L2_RESERVE_GIB, which is one of the reasons the 5070's 1,699 MiB of free VRAM sat unreachable in
            // logs/tmp/s8z_gen_m1m2_live_ab_v3.txt while the envelope was being widened.
            //
            // Review 4: resolve(), not auto_gib(). ctx().reserve_gib is already the number setup() settled on, so this
            // is the same answer again (idempotent: the formula's answer never exceeds its own ceiling, and an
            // operator's number never gets clamped below itself); and for a classic run resolve() answers that number
            // straight, which is the point -- a classic boot never reads FNX_L2_EXTERNAL_RESERVE_GIB, so letting the
            // formula re-price it here would be a second opinion nobody asked for.
            const double r = fnx::l2res::resolve(l2::ctx().reserve_gib,
                                                 (double) total_b / (1024.0 * 1024.0 * 1024.0),
                                                 fnx::l2res::external_gib());
            const size_t keep = (size_t) (r * 1024.0 * 1024.0 * 1024.0);
            // l2_defer.hpp's widen_room_bytes: the new envelope is taken BEFORE the old one is freed, so the room is
            // what is left above the reservation MINUS the envelope this card is still holding. Pricing the room
            // against the DELTA alone asked the DRIVER for 2.17 GiB with 0.16 GiB above the floor -- a no it could
            // never answer -- and the refused cudaMalloc's error 2 sat in the thread's last-error slot until
            // prefill.cu:735 signed it as "hc read: out of memory" (grow_state_8010/strata-tp.log:44736-:44745).
            const size_t room = fnx::l2defer::widen_room_bytes(free_b, keep, s.env_bytes);
            const size_t ask = 2 * need_max > s.env_bytes ? 2 * need_max - s.env_bytes : 0;
            const size_t grow = ask < room ? ask : room;
            if (grow >= MIB) {
                char* bigger = nullptr;
                if (cudaMalloc((void**) &bigger, s.env_bytes + grow) == cudaSuccess) {
                    cudaStreamSynchronize(s.s5);
                    cudaStreamSynchronize(s.sc);
                    cudaFree(s.env);
                    s.env = bigger;
                    s.env_bytes += grow;
                    for (int n = s.npipe; n >= 2; --n)
                        if (cut(n) >= need_max) {
                            want = n;
                            break;
                        }
                }
                else {
                    (void) cudaGetLastError();   // a card that will not widen keeps its slots; that is an answer
                    static int widen_said = 0;
                    if (widen_said < 3) {
                        ++widen_said;
                        std::fprintf(stderr, "fnx: l2pf: slots: a layer streams %zu MiB and the %zu MiB envelope"
                                             " cannot grow here (%zu MiB above the reservation, a new envelope needs"
                                             " %zu MiB): the tail of that layer goes back to the cards\n",
                                     need_max >> 20, s.env_bytes >> 20, room >> 20, (s.env_bytes + grow) >> 20);
                    }
                }
            }
        }
    }
    const size_t slot = cut(want);
    if (!slot || (slot == s.slot_bytes && want == s.npipe && s.slot[0] == s.env)) return;   // nothing moved
    // nothing of this pass has run yet, and the pass before it drained (prefill waits every card stream, and every
    // tier answer is on one); these two syncs are what makes that fact enough to free the old envelope
    cudaStreamSynchronize(s.s5);
    cudaStreamSynchronize(s.sc);
    for (int q = 0; q < PF_PIPE_MAX; ++q) s.slot[q] = (q < want ? s.env + (size_t) q * slot : nullptr);
    s.slot_bytes = slot;
    s.npipe = want;
    if (s.timing)
        std::fprintf(stderr, "fnx: l2pf: slots: a layer streams %zu MiB, so %zu MiB x %d of %zu MiB, reserve kept\n",
                     need_max >> 20, slot >> 20, want, s.env_bytes >> 20);
}

// FNX_L2_PF_TIMING only: add one span to a total when this pass really recorded both marks of it. An event pair left
// over from an earlier pass is not this pass's time, so `live` says which pairs are; nothing is guessed at here.
static void span_ms(cudaEvent_t a, cudaEvent_t b, bool live, double* into) {
    if (!live || !a || !b) return;
    float ms = 0.f;
    if (cudaEventElapsedTime(&ms, a, b) != cudaSuccess) return;
    if (!(ms >= 0.f) || ms > 1e7f) return;
    *into += (double) ms;
}

}  // namespace

const Ctx& ctx() {
    static Ctx c;
    return c;
}

bool use() {
    const S& s = g();
    return s.ok;
}

// The prompt pass opens its scope here and closes it in end_pass(), from the one guard prefill.cu:1531 already
// declares - so a pass that throws out of an NCCL group closes it too, and a run with no tier at all is counted the
// same way as one with it (the stage copies read the parked host bytes either way).
void pass_begin() {
    g().in_prefill.fetch_add(1, std::memory_order_seq_cst);
}

// Lock-free, and cheap enough for the prompt path to ask once per staged row: the tier's own flag answers for a
// plan() that has started but whose guard is not the asker, and the depth answers for every pass the guard covers.
bool pass_active() {
    S& s = g();
    return s.pass.load(std::memory_order_seq_cst) || s.in_prefill.load(std::memory_order_seq_cst) > 0;
}

// A bank demotion (l2_banks.cu) borrows the tier's MiB while the LLM keeps answering. These three are the door it
// uses for the streamed slots, which are the second-biggest thing the prompt path holds on the card. Nothing here
// turns the tier off: s.ok stays as it is, and with slot_bytes back to 0 plan() takes only the arena's experts, so
// the next pass is the shape prefill.cu:1542 already runs when the tier has dropped its host copies.
void free_stream_slots() {
    S& s = g();
    if (!s.ok || !s.env) return;   // no slots, or the pass path is off entirely: there is nothing to borrow
    DevGuard on_tier(s.dev);
    if (!on_tier.ok) return;
    // a pass leaves its work on these three streams and prefill drains them before it returns, but a lease cannot
    // assume that from outside: wait, then free. env_bytes stays as it was - it is the size restore asks for again.
    cudaStreamSynchronize(s.s5);
    cudaStreamSynchronize(s.sc);
    if (s.sx != cudaStream_t()) cudaStreamSynchronize(s.sx);
    if (cudaFree(s.env) != cudaSuccess) return;   // gave nothing back: leave the slots mapped and running
    s.env = nullptr;
    for (char*& p : s.slot) p = nullptr;
    s.slot_bytes = 0;
    s.stream = false;
    Ctx& c = const_cast<Ctx&>(ctx());
    c.stream = false;
    c.slot_bytes = 0;
}

bool restore_stream_slots() {
    S& s = g();
    if (!s.ok) return false;
    if (s.env) return true;
    if (!s.env_bytes) return true;   // this run never had a slot envelope (FNX_L2_PF=2, or none fitted at setup)
    DevGuard on_tier(s.dev);
    if (!on_tier.ok) return false;
    char* env = nullptr;
    size_t got = 0;
    for (size_t n = s.env_bytes; n >= 2 * MIB && !env; n /= 2)
        if (cudaMalloc((void**) &env, n) == cudaSuccess) {
            got = n;
            break;
        } else
            env = nullptr, (void) cudaGetLastError();   // the narrower envelope is the answer; leak nothing upward
    if (!env) return false;   // the card is still borrowed: the slots stay off, the pass runs, a retry can come
    s.env = env;
    s.env_bytes = got;
    split_slots(s, 0);   // the first cut again; the next pass recuts by what its widest layer really streams
    if (!s.slot[0]) {
        cudaFree(s.env);
        s.env = nullptr;
        s.slot_bytes = 0;
        return false;
    }
    s.stream = true;
    Ctx& c = const_cast<Ctx&>(ctx());
    c.stream = true;
    c.slot_bytes = s.slot_bytes;
    c.env_bytes = s.env_bytes;
    c.npipe = s.npipe;
    return true;
}

bool stream_slots_active() {
    const S& s = g();
    return s.ok && s.env != nullptr;
}

// The room a folding pass keeps lives with the fold plumbing below (it is asked for under the tier's own device
// context, next to the plan that fills it), but setup() is the one that asks - so the name comes here first.
namespace { bool fold_setup(S& s); }

void setup(Model& m, int max_rows) {
    Ctx& c = const_cast<Ctx&>(ctx());
    S& s = g();
    if (s.ok) return;
    const l2::Ctx& lc = l2::ctx();
    if (!lc.ok) return;   // no arena: M2b-1 has nothing to say, M2a already printed why the tier is out
    if (!m.cards[0].ec.n_slots) return;   // no expert slots to share the layer with: the cards run all of it
    try {
        // one reader of the knob for both halves of the tier (l2_offload's setup reads the same helper): 0 is off,
        // 1 is the full booster, 2 keeps the prompt path on the tier but only for what its arena already holds.
        s.want = l2::pf_knob() != 0;
        s.ring = (int) env_int("FNX_L2_PF_RING", 2);
        s.stream = l2::pf_stream_knob();
        // how many streamed slots one pass may overlap; 0 (or 1) asks for the rev.15-M2b-1 shape back, two slots and
        // one layer of lookahead, which is the switch a pipelined run is compared against
        s.npipe = (int) env_int("FNX_L2_PF_PIPE", PF_PIPE_MAX);
        // how the slot envelope is cut (split_slots): 1 sizes it by the widest layer of the pass, 0 keeps the fixed
        // npipe-way split the first rev.15-M2b-1 runs used. And whether an addend travels to a card on a lane of its
        // own (collect), 0 putting it back on the card's stream where the card's own work has to wait for it
        s.auto_slots = env_int("FNX_L2_PF_AUTO", 1) != 0;
        s.pull = env_int("FNX_L2_PF_PULL", 1) != 0;
        // whether a chunk's rows ride a lane of their own (so a 21 MiB copy overlaps the tier's own GEMMs instead of
        // sitting in front of it), and how many rows slots that lane may keep filled ahead of the GEMMs
        s.xcopy = env_int("FNX_L2_PF_XCOPY", 1) != 0;
        s.xring = (int) env_int("FNX_L2_PF_XRING", 3);
        // how an addend comes back and when card 0 lets the tier read its rows. The addend is the bigger half of what
        // crosses: 5,120 MiB a card a pass as f32 rows (2048 rows x N x 4 x 128 steps), against the 10-12.5 GB/s a
        // 2080 Ti's link answers, so f16 rows is what halves it. The early mark buys the same on the other 21 MiB a
        // step. FNX_L2_PF_FP16=0 puts those bytes back to f32 (byte for byte what rev.15-M2b-1v sent);
        // FNX_L2_PF_EARLY_IN=0 moves the rows mark back after the chunk's top-k, which is a few launches later
        // than the early mark and leaves every copy reading the same bytes
        s.add_h = env_int("FNX_L2_PF_FP16", 1) != 0;
        s.early_in = env_int("FNX_L2_PF_EARLY_IN", 1) != 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "fnx: l2pf: off: %s\n", e.what());
        return;
    }
    if (!s.want) return;
    if (max_rows < MAXT) return;
    if (s.ring < 1 || s.ring > PF_PASS_MAX) s.ring = 2;
    if (s.npipe <= 1) s.npipe = 2;
    if (s.npipe > PF_PIPE_MAX) s.npipe = PF_PIPE_MAX;
    if (s.xring < 2 || s.xring > XRING_MAX) s.xring = 3;
    if (!s.xcopy) s.xring = 2;   // rows back on s5: parity is all the rev.15-M2b-1u shape had, and all it needs
    // the width of an addend row, settled before any addend buffer is sized (alloc_rows and collect below)
    s.add_bytes = s.add_h ? 2 : 4;
    // the landing slots a card keeps for addends: deeper than the tier's own addend ring, which is what lets the pull
    // run ahead of the sum. It costs the card (dst_ring - ring) * rows * N * add_bytes bytes and nothing else
    s.dst_ring = s.pull ? (s.ring + 2 < PF_PASS_MAX ? s.ring + 2 : PF_PASS_MAX) : s.ring;
    s.timing = env_flag("FNX_L2_PF_TIMING");
    s.moe_q8 = env_flag("FNX_PF_MOE_Q8");   // the q8_1 activation path has a split twin the tier copy does not have
    const long long stage_mib = env_int("FNX_L2_PF_STAGE_MIB", 320);
    if (stage_mib < 0) {
        std::fprintf(stderr, "fnx: l2pf: off: FNX_L2_PF_STAGE_MIB: want MiB >= 0\n");
        return;
    }
    long long ask = max_rows;
    if (const long long cap = env_int("FNX_L2_PF_ROWS", max_rows); cap > 0 && cap < ask) ask = cap;

    s.dev = lc.dev;
    s.mp = &m;
    int prev = 0;
    if (cudaGetDevice(&prev) != cudaSuccess) prev = 0;
    auto off = [&](const char* why) {
        s.ok = false;
        s.why = why;
        cudaSetDevice(s.dev);
        free_all(s);
        cudaSetDevice(prev);
        std::fprintf(stderr, "fnx: l2pf: off: %s\n", why);
        // A tier that turns ITSELF off must leave no error behind either. Every `return off(...)` below is a decision
        // to carry on answering the way the run answered before the tier existed -- and the next unchecked
        // cudaGetLastError() in the process belongs to the prompt path (prefill.cu:735), which would otherwise be
        // blamed for a stream the engine gave up on deliberately.
        (void) cudaGetLastError();
    };
    if (cudaSetDevice(s.dev) != cudaSuccess) return off("cudaSetDevice on the tier failed");
    // one card's slice of a routed expert's intermediate width: what a gate|up row is once the shard is taken
    // (tp-opt) with strata-split-1 there is one split card and it is card 0: reading cards[1] there walks off the
    // end of the vector (Model::cards holds NCARD entries), so name the card that really holds the slice.
    s.ffs = (int) (m.cards[NCARD >= 2 ? 1 : 0].ff1 - m.cards[NCARD >= 2 ? 1 : 0].ff0);
    if (s.ffs <= 0) return off("a split card has no routed-expert slice (ff1 - ff0)");
    for (int l = 0; l < NL; ++l)
        if (m.cards[0].L[(size_t) l].gu_e.s.q || m.cards[0].L[(size_t) l].down_e.s.q)
            return off("its experts carry split Q8_0 scales, which the tier copy does not carry");
    if (s.moe_q8) return off("FNX_PF_MOE_Q8: the q8_1 expert path has no twin for the tier's activation copy");
    // lane 1 again: s5 is the tier's own compute queue. The two copy lanes (sc, sx) stay on the plain queue -
    // their job is to keep the compute lane fed, and a fed lane needs no rank.
    if (hit_stream_open(reinterpret_cast<void**>(&s.s5), "l2pf") < 0) return off("no stream for the tier");
    if (cudaStreamCreateWithFlags(&s.sc, cudaStreamNonBlocking) != cudaSuccess) return off("no copy stream for the tier");
    if (cudaStreamCreateWithFlags(&s.sx, cudaStreamNonBlocking) != cudaSuccess) return off("no rows lane for the tier");

    // the streamed experts' slots: one envelope, which plan cuts by what a layer really streams (split_slots).
    // l2_offload sized that envelope and took it out of the card's budget before the arena asked for anything
    // (l2_offload.cu:255-289 stage_envelope, "two slots, with 2 GiB of arena still standing"), so the cut spends no
    // extra byte and
    // leaves the desktop's FNX_L2_RESERVE_GIB alone. The envelope is halved before it is refused: a narrower one still
    // streams, it just hands a few more experts of a layer back to the cards (plan). The tier must never be why a
    // working server stopped, and with no room at all the arena's experts still go to the tier.
    if (s.stream && stage_mib > 0 && lc.stage_bytes > 0) {
        const size_t total = 2 * lc.stage_bytes;   // what was reserved, whatever the slots are cut into
        size_t got = 0;
        for (size_t n = total; n >= 2 * MIB && !s.env; n /= 2)
            if (cudaMalloc((void**) &s.env, n) == cudaSuccess)
                got = n;
            else
                s.env = nullptr, (void) cudaGetLastError();   // a narrower envelope streams; it is not this run's error
        if (got) {
            s.env_bytes = got;
            split_slots(s, 0);   // the first cut: as many even slots as the pass may overlap; plan recuts by need
        } else {
            s.stream = false;   // no room to stream: the arena's experts still go to the tier
            s.npipe = 2;
        }
    } else
        s.stream = false;

    // the run tables: the tier's own in device memory, the cards' in mapped pinned RAM they can read from any card.
    // Step 8z M3b: l2_offload.cu already RESERVED these through l2_defer.hpp's tier 2, so this guard is a belt -
    // it fires only on a card that could not pay for what its own boot line printed it was taking.
    TierRoom tables_room;
    tables_room.start();
    if (!tables_room.take((size_t) NL * NEXP * sizeof(int)))
        return off("its own expert table would cross the tier's reservation (FNX_L2_DEFER_CONTRACT=0 is the retreat)");
    if (cudaMalloc((void**) &s.run_tier, (size_t) NL * NEXP * sizeof(int)) != cudaSuccess)
        return off("no room on the tier for its expert table");
    if (cudaHostAlloc((void**) &s.run_host, (size_t) NL * NEXP * sizeof(int), cudaHostAllocMapped) != cudaSuccess)
        return off("no pinned host memory for the cards' expert table");
    const size_t tbytes = (size_t) NL * NEXP * sizeof(char*);
    for (int t = 0; t < NCARD; ++t)
        for (int q = 0; q < 2; ++q)
            for (int r = 0; r < PF_PIPE_MAX; ++r) {
                if (!tables_room.take(tbytes))
                    return off("its expert maps would cross the tier's reservation (FNX_L2_DEFER_CONTRACT=0 is the retreat)");
                if (cudaMalloc((void**) &s.ep[t][q][r], tbytes) != cudaSuccess) return off("no room on the tier for its expert maps");
                if (cudaMallocHost((void**) &s.hep[t][q][r], tbytes) != cudaSuccess) return off("no pinned host memory for its expert maps");
            }
    // FNX_PF_DELTA_FOLD: the store a base lives in, and the vectors its differences are made of. Nothing here is
    // asked for with the switch off, and a tier that cannot find the room says so once and carries on answering the
    // way it answered before - the fold is an optimization, and an optimization that stops a server is a bug.
    if (fnx::deltafold::on()) {
        if (!evac::pf_delta_swap())
            std::fprintf(stderr, "fnx: l2pf: fold: off (FNX_PF_DELTA_FOLD is on with no FNX_PF_DELTA_SWAP, and a"
                                 " difference nobody has written down has nothing to be added onto)\n");
        else if (fold_setup(s))
            s.fold_on = true;
        else
            std::fprintf(stderr, "fnx: l2pf: fold: off (no room on the tier for %zu MiB of bases and vectors)\n",
                         fnx::deltafold::mib_cap() >> 20);
    }
    // Where an event is made is decided by the stream that records it, not by who owns the work: cudaEventRecord wants
    // event and stream in the same CUDA context. ev_in is recorded by card 0's stream and ev_cons by the stream of the
    // card that sums the addend, so both are made there; ev_done / ev_xread / ev_rows / ev_layer / ev_fill go on the tier's own
    // streams and stay on the tier. Only waiting on an event crosses devices, which cudaStreamWaitEvent allows.
    for (int q = 0; q < STEPS; ++q) {
        for (int t = 0; t < NCARD; ++t)
            if (cudaEventCreateWithFlags(&s.ev_done[t][q], cudaEventDisableTiming) != cudaSuccess) return off("no events for the tier");
        if (cudaEventCreateWithFlags(&s.ev_xread[q], cudaEventDisableTiming) != cudaSuccess) return off("no events for the tier");
    }
    for (cudaEvent_t& ev : s.ev_rows)
        if (cudaEventCreateWithFlags(&ev, cudaEventDisableTiming) != cudaSuccess) return off("no events for the tier");
    for (cudaEvent_t& ev : s.ev_layer)
        if (cudaEventCreateWithFlags(&ev, cudaEventDisableTiming) != cudaSuccess) return off("no events for the tier");
    for (cudaEvent_t& ev : s.ev_fill)
        if (cudaEventCreateWithFlags(&ev, cudaEventDisableTiming) != cudaSuccess) return off("no events for the tier");
    if (s.timing) {   // timing events, and only now: on the tier they mark s5 and sc, both of which live here
        for (int q = 0; q < STEPS; ++q) {
            if (cudaEventCreateWithFlags(&s.tm_a[q], cudaEventDefault) != cudaSuccess) return off("no timing events for the tier");
            if (cudaEventCreateWithFlags(&s.tm_b[q], cudaEventDefault) != cudaSuccess) return off("no timing events for the tier");
            if (cudaEventCreateWithFlags(&s.tm_c[q], cudaEventDefault) != cudaSuccess) return off("no timing events for the tier");
            if (cudaEventCreateWithFlags(&s.tm_d[q], cudaEventDefault) != cudaSuccess) return off("no timing events for the tier");
        }
        for (int q = 0; q < NL; ++q) {
            if (cudaEventCreateWithFlags(&s.tm_f0[q], cudaEventDefault) != cudaSuccess) return off("no timing events for the tier");
            if (cudaEventCreateWithFlags(&s.tm_f1[q], cudaEventDefault) != cudaSuccess) return off("no timing events for the tier");
        }
        s.tm_step.assign(STEPS, 0);
        s.tm_fill.assign(NL, 0);
    }
    const char* ev_off = nullptr;
    for (int t = 0; t < NCARD && !ev_off; ++t) {
        DevGuard on_card(m.cards[(size_t) t].dev);
        if (!on_card.ok) ev_off = "a card would not take the events its own stream records";
        if (t == 0 && !ev_off)   // ev_pair with ev_in: card 0's stream is what records both
            for (int q = 0; q < STEPS && !ev_off; ++q) {
                if (cudaEventCreateWithFlags(&s.ev_in[q], cudaEventDisableTiming) != cudaSuccess ||
                    cudaEventCreateWithFlags(&s.ev_pair[q], cudaEventDisableTiming) != cudaSuccess)
                    ev_off = "no events for the card that records them";
            }
        for (int r = 0; r < s.ring && !ev_off; ++r)
            if (cudaEventCreateWithFlags(&s.ev_cons[t][r], cudaEventDisableTiming) != cudaSuccess) ev_off = "no events for the card that records them";
        // the addend lane and its two events belong to this card: its own stream records ev_pull and ev_read, and the
        // card pays for the wider landing ring. A card that will not take them puts the addend back on its stream
        if (s.pull) {
            bool lane = cudaStreamCreateWithFlags(&s.pull_st[t], cudaStreamNonBlocking) == cudaSuccess;
            for (int r = 0; lane && r < s.dst_ring; ++r)
                lane = cudaEventCreateWithFlags(&s.ev_pull[t][r], cudaEventDisableTiming) == cudaSuccess &&
                       cudaEventCreateWithFlags(&s.ev_read[t][r], cudaEventDisableTiming) == cudaSuccess;
            if (!lane) {
                s.pull = false;
                s.dst_ring = s.ring;   // no lane: the landing slots are the addend ring again, byte for byte
            }
        }
        if (s.timing && !ev_off)
            for (int q = 0; q < STEPS && !ev_off; ++q) {
                if (cudaEventCreateWithFlags(&s.tm_q0[t][q], cudaEventDefault) != cudaSuccess) ev_off = "no timing events for the card";
                else if (cudaEventCreateWithFlags(&s.tm_q1[t][q], cudaEventDefault) != cudaSuccess) ev_off = "no timing events for the card";
            }
    }
    if (ev_off) return off(ev_off);   // after the guard: off() hands the caller its own device back

    bool got_rows = false;
    for (size_t rows = (size_t) ask; rows >= (size_t) MAXT && !got_rows; rows /= 2)
        for (int xr = s.xring; xr >= 2 && !got_rows; --xr) {   // fewer rows slots first, a narrower chunk only after
            free_rows(s);
            s.xring = xr;
            if (alloc_rows(s, rows)) got_rows = true;
        }
    if (!got_rows) return off("no room left on the card after its arena for a chunk of its expert rows");
    // The two-tier contract's receipt: every one of this tier's own later asks has landed, and this is what is left
    // for whoever is outside. nvidia-smi reads the same number, so a boot that promised 1.50 GiB and delivered
    // 1.15 GiB says which of the two was wrong instead of leaving it to a growth loop to work out (the 8010 did
    // exactly that, and grow_loop.log has been declining to distil ever since).
    if (fnx::l2defer::contract_on()) {
        size_t free_b = 0, total_b = 0;
        if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess) {
            const double keep = fnx::l2res::resolve(l2::ctx().reserve_gib, (double) total_b / fnx::l2defer::kGib,
                                                    fnx::l2res::external_gib());
            const double free_gib = (double) free_b / fnx::l2defer::kGib;
            std::fprintf(stderr,
                         "fnx: l2: reserve: settled: every byte this tier asked for has landed, %.2f GiB of %.1f is"
                         " free and %.2f GiB was promised to whoever is outside -- %s\n",
                         free_gib, (double) total_b / fnx::l2defer::kGib, keep,
                         free_gib + 1e-9 >= keep ? "kept" : "SHORT, and the ask above that crossed it is named");
        }
    }
    cudaSetDevice(prev);

    c.ok = s.ok = true;
    c.dev = s.dev;
    c.max_rows = s.max_rows;
    c.ring = s.ring;
    c.stream = s.stream;
    c.slot_bytes = s.slot_bytes;
    c.env_bytes = s.env_bytes;
    c.xin_bytes = s.xin_bytes;
    c.npipe = s.npipe;
    c.auto_slots = s.auto_slots;
    c.pull = s.pull;
    c.dst_ring = s.dst_ring;
    c.timing = s.timing;
    c.why.clear();
    // FNX_L2_PF=2 in one line, so an operator can tell a resident-only tier from a streaming one without reading the
    // per-pass log: the streamed slots stayed unreserved, so the arena got the whole envelope.
    if (l2::pf_knob() == 2)
        std::fprintf(stderr,
                     "fnx: l2pf: card %d (%s): prompt path on, resident only: no streamed slots, the arena kept all %zu MiB of the envelope\n",
                     s.dev, lc.name.c_str(), lc.bytes >> 20);
    if (env_flag("FNX_PF_TIMING"))
        std::fprintf(stderr, "fnx: l2pf: card %d (%s): prompt path on, chunks of %d rows, %zu MiB streamed slots x%d, %zu MiB of rows, ring %d\n",
                     s.dev, lc.name.c_str(), s.max_rows, s.slot_bytes >> 20, s.npipe, (size_t) (s.max_rows * N * 4) >> 20, s.ring);
    if (s.timing)   // what a timing run can tell apart: the addend lane, how deep each card's landing ring is, and
                    // whether a chunk's rows ride their own lane (the thing that lets a copy overlap a GEMM)
        std::fprintf(stderr,
                     "fnx: l2pf: timing on: addends %s %s, rows marked %s, %d landing slots a card, rows %s in %d slots, slots out of %zu MiB\n",
                     s.add_h ? "f16" : "f32", s.pull ? "on their own lane" : "on the card's own stream",
                     s.early_in ? "before the router" : "after its top-k", s.dst_ring,
                     s.xcopy ? "their own lane" : "the GEMM stream", s.xring, s.env_bytes >> 20);
}

// ------------------------------------------------------------------ what the tier will ask for later (l2_pf.hpp)
//
// Host arithmetic only: no CUDA call, no card, no state. l2_offload.cu asks these three BEFORE the arena is cut, so
// the bytes the tier needs afterwards are standing somewhere other than the reservation it printed. Each sum is the
// consumer's own: fold_setup() and alloc_rows() are the shape these mirror, row_ask() is shared with alloc_rows()
// for the negotiable half, and the boot prints a receipt when the two disagree.
std::size_t deferred_table_bytes() {
    return fnx::l2defer::table_bytes((std::size_t) NL * (std::size_t) NEXP, NCARD, PF_PIPE_MAX);
}

std::size_t deferred_fold_bytes() {
    // the same door fold_setup() walks through: FNX_PF_DELTA_FOLD without FNX_PF_DELTA_SWAP writes no difference
    // down, so nothing is asked for and nothing has to be reserved
    if (!fnx::deltafold::on() || !evac::pf_delta_swap()) return 0;
    // l2_defer.hpp's fold_bytes is the same sum Gate S's G4 grades: the knob (bases + vectors, split in two by
    // fold_setup) and the four entry tables, one seat per row of the model
    return fnx::l2defer::fold_bytes(fnx::deltafold::mib_cap(), (std::size_t) NL * (std::size_t) NEXP);
}

std::size_t deferred_rows_bytes(const Model& m, int max_rows_hint, bool* assumed) {
    if (assumed) *assumed = false;
    if (l2::pf_knob() == 0) return 0;   // no streamed prompt path: no chunk, no chunk buffers
    if (env_flag("FNX_PF_MOE_Q8")) return 0;   // the q8_1 activation path never reaches alloc_rows()
    const int ffs = (int) (m.cards[(size_t) (NCARD >= 2 ? 1 : 0)].ff1 - m.cards[(size_t) (NCARD >= 2 ? 1 : 0)].ff0);
    if (ffs <= 0) return 0;
    // the same reads and the same clamps setup() applies, so the priced chunk is the chunk setup() would try for
    int ring = (int) env_int("FNX_L2_PF_RING", 2);
    if (ring < 1 || ring > PF_PASS_MAX) ring = 2;
    int xring = (int) env_int("FNX_L2_PF_XRING", 3);
    if (xring < 2 || xring > XRING_MAX) xring = 3;
    if (env_int("FNX_L2_PF_XCOPY", 1) == 0) xring = 2;
    const int add_bytes = env_int("FNX_L2_PF_FP16", 1) != 0 ? 2 : 4;
    long long ask = max_rows_hint;
    const long long cap = env_int("FNX_PF_ROWS", 0);
    if (cap > 0 && cap < ask) ask = cap;
    if (cap <= 0 && assumed) *assumed = true;   // FNX_PF_ROWS unnamed: the caller's default chunk is what is priced
    if (ask < MAXT) return 0;
    return row_ask(ffs, ring, xring, add_bytes, (size_t) ask);
}

bool take(size_t i) {
    const S& s = g();
    return s.pass && i < s.take.size() && s.take[i] != 0;
}

bool layer_taken(int l) {
    const S& s = g();
    return s.pass && l >= 0 && l < NL && s.ltake[l];
}

const int* run_card(int l) {
    const S& s = g();
    if (!s.pass || l < 0 || l >= NL || !s.ltake[l]) return nullptr;
    return s.run_host + (size_t) l * NEXP;
}

void wait_xread(int k, void* st) {
    const S& s = g();
    if (!s.pass || k < 1 || k >= STEPS || !s.ev_xread[k - 1]) return;
    // the tier's read event, waited by a card: cross-device is allowed here, and losing this wait would let the card
    // write over rows the tier has not read yet, which is a wrong number rather than a missing one
    if (cudaStreamWaitEvent((cudaStream_t) st, s.ev_xread[k - 1], 0) != cudaSuccess)
        throw std::runtime_error("l2pf: the card could not wait for the tier's read of its rows");
}

// card 0's activation rows are written (the hc read, or the hyper-connection join, made them), so the tier may read
// them. This is what FNX_L2_PF_EARLY_IN moves up: on the old position a 21 MiB copy queued behind the router, the
// top-k, the count and the job tables of the same chunk - seven launches of card 0 work the copy has no part in.
// Recorded on card 0's stream, the device ev_in was made on (setup); an error means the tier would read rows nobody
// told it were written, so it goes up at once rather than being left for the next launch.
void record_rows(int k, void* st_in) {
    S& s = g();
    if (!s.pass || !s.early_in || k < 0 || k >= STEPS || !s.ev_in[k]) return;
    if (cudaEventRecord(s.ev_in[k], (cudaStream_t) st_in) != cudaSuccess)
        throw std::runtime_error("l2pf: the card could not mark its rows ready for the tier");
}

// card 0's top-k pairs are written. The lane waits this immediately before the two copies that read them (step), so
// marking the rows early cannot send a chunk up whose weights the router has not chosen yet. With
// FNX_L2_PF_EARLY_IN off, ev_in is marked here as well: rows and pairs were both written by that point of card 0's
// stream; rev.15-M2b-1v recorded its single event a few launches later, after the count and the job tables, and
// nothing between the two points writes the rows or the pairs.
void record_pairs(int k, void* st_in) {
    S& s = g();
    if (!s.pass || k < 0 || k >= STEPS) return;
    if (s.ev_pair[k] && cudaEventRecord(s.ev_pair[k], (cudaStream_t) st_in) != cudaSuccess)
        throw std::runtime_error("l2pf: the card could not mark its top-k pairs for the tier");
    if (!s.early_in && s.ev_in[k] && cudaEventRecord(s.ev_in[k], (cudaStream_t) st_in) != cudaSuccess)
        throw std::runtime_error("l2pf: the card could not mark its rows ready for the tier");
}

// ------------------------------------------------------------------ FNX_PF_DELTA_FOLD (Step 3a)
//
// The tier's half of answering a routed expert as "the base, plus a difference". Three things happen here and none
// of them needs a new stream: a base is copied into the tier's own store once, the expert's table entry is made to
// point at it instead of at a slot that would be refilled every pass, and k_delta_apply goes onto the same compute
// lane the GEMM that read the base is already on. Everything is refused with a named reason (delta_fold.hpp's Why),
// because a plan that only says "whole" cannot be fixed by the person reading the log.
namespace {

// The row geometry one layer's experts are cut along, from the same LayerW and CardW a decode window and
// engine.cu:2232-2241 read. Said once here so the bands and the base check below cannot disagree with each other.
bool fold_geo(const Model& m, int l, fnx::nat::WideGeo& g, std::string& err) {
    fnx::nat::CardGeo cg[NCARD];
    for (int c = 0; c < NCARD; ++c) {
        const CardW& w = m.cards[(size_t) c];
        const LayerW& Lc = w.L[(size_t) l];
        const int nfc = Lc.down_e.n_in;
        cg[c] = {w.ff0,
                 w.ff1,
                 (std::size_t) Lc.gu_e.row_bytes,
                 (std::size_t) Lc.gu_e.n_in,
                 (std::size_t) Lc.down_e.n_out,
                 (nfc > 0 && nfc % 32 == 0) ? ((std::size_t) Lc.down_e.row_bytes * 32) / (std::size_t) nfc
                                            : (std::size_t) 0,
                 Lc.gu_e_stride,
                 Lc.down_e_stride};
    }
    return fnx::nat::wide_geometry(cg, NCARD, g, err);
}

// Where this card's two GEMMs' elements live inside the row a difference was measured over. Built per (layer, card)
// at plan time, so a step launches with nothing to compute and nothing to refuse.
void fold_bands(S& s, const Model& m, int l) {
    fnx::nat::WideGeo g;
    std::string err;
    const bool ok = fold_geo(m, l, g, err);
    for (int t = 0; t < NCARD; ++t) {
        const size_t k0 = ((size_t) l * NCARD + (size_t) t) * 2;
        s.fold_band_ok[k0] = s.fold_band_ok[k0 + 1] = 0;
        if (!ok) continue;
        if (fnx::deltafold::band_gu(g, t, s.fold_band[k0], err)) s.fold_band_ok[k0] = 1;
        if (fnx::deltafold::band_dn(g, t, s.fold_band[k0 + 1], err)) s.fold_band_ok[k0 + 1] = 1;
    }
}

// The two buffers and the two tables. Halved on failure rather than refused, exactly like the slot envelope above:
// a tier that cannot find room for an optimization must keep the run it was already having.
bool fold_setup(S& s) {
    // The knob is the whole reservation the tier is asked for, so the two pools split it: half for the bases, half for
    // the vectors. Asked for 128, a pass keeps 64 + 64 - an operator reading "128" in the environment must not get a
    // quarter gigabyte, which on this tier is room the streamed slots were promised.
    size_t want = fnx::deltafold::mib_cap() / 2;
    if (!want) return false;
    // Step 8z M3b: this is the ask l2_offload.cu reserves a place for up front (l2_defer.hpp's tier 2), and the card
    // is asked for it only down to that floor. Today it halved until the DRIVER said no, which is how a "1.50 GiB
    // kept" boot reached 1,174 MiB free.
    TierRoom room;
    room.start();
    for (; want >= (2 * MIB) && !s.fold_store; want /= 2) {
        if (room.take(want) && cudaMalloc((void**) &s.fold_store, want) == cudaSuccess) s.fold_store_bytes = want;
        else {
            s.fold_store = nullptr;
            (void) cudaGetLastError();   // halved on purpose: an optimization that cannot fit is not the run's error
        }
    }
    if (!s.fold_store) return false;
    want = s.fold_store_bytes;   // the basis room is the same size as the base room: one row, one set of vectors
    if (!room.take(want) || cudaMalloc((void**) &s.fold_basis, want) != cudaSuccess) {
        cudaFree(s.fold_store);
        s.fold_store = nullptr;
        s.fold_store_bytes = 0;
        (void) cudaGetLastError();   // the caller prints "fold: off" and the run answers as it did a moment ago
        return false;
    }
    s.fold_basis_bytes = want;
    const size_t nrow = (size_t) NL * NEXP;
    // the four entry tables ride with the two pools: no room for the whole fold is no fold at all, and the run keeps
    // answering the way it answered a moment ago
    if (!room.take(fnx::l2defer::fold_tables_bytes(nrow))) return false;
    if (cudaMalloc((void**) &s.fold_tabs, nrow * sizeof(DeltaTab)) != cudaSuccess ||
        cudaMalloc((void**) &s.fold_bad, nrow) != cudaSuccess ||
        cudaMalloc((void**) &s.fold_chan_tabs, nrow * sizeof(DeltaChanTab)) != cudaSuccess ||
        cudaMalloc((void**) &s.fold_plane_tabs, nrow * sizeof(DeltaPlaneTab)) != cudaSuccess) {
        (void) cudaGetLastError();   // fold off, as above: the run answers the way it answered a moment ago
        return false;
    }
    if (cudaMemset(s.fold_tabs, 0, nrow * sizeof(DeltaTab)) != cudaSuccess ||
        cudaMemset(s.fold_bad, 0, nrow) != cudaSuccess ||
        cudaMemset(s.fold_chan_tabs, 0, nrow * sizeof(DeltaChanTab)) != cudaSuccess ||
        cudaMemset(s.fold_plane_tabs, 0, nrow * sizeof(DeltaPlaneTab)) != cudaSuccess)
        return false;
    s.fold_tabs_host.assign(nrow, DeltaTab{});
    s.fold_bad_host.assign(nrow, 0);
    s.fold_chan_tabs_host.assign(nrow, DeltaChanTab{});
    s.fold_plane_tabs_host.assign(nrow, DeltaPlaneTab{});
    s.fold_mask_dev.clear();
    s.fold_val_at.assign(nrow, -1);
    s.fold_val_gen.assign(nrow, 0);
    s.fold_chan_ln.assign((size_t) NL, 0);
    s.fold_plane_ln.assign((size_t) NL, 0);
    s.fold_at.assign(nrow * (size_t) NCARD, -1);
    s.fold_res.assign(nrow, 0);
    s.fold_hgen.assign(nrow, 0);
    s.fold_ln.assign((size_t) NL, 0);
    s.fold_band.assign((size_t) NL * NCARD * 2, DeltaBand{});
    s.fold_band_ok.assign((size_t) NL * NCARD * 2, 0);
    // The host half of the same table. fold_plan() asks it for every streamed row, and a tier that sized its
    // device mirrors but not the ledger it reads first was a tier that streamed everything whole with no_entry
    // (delta_fold.hpp:464 ensure_rows, and run/20261222-022247/s3aon/strata-tp.log:134).
    fnx::deltafold::ensure_rows(NL, NEXP);
    return true;
}

// An addition that could not be written. k_delta_apply marks the row rather than seating a value that is not a
// number; this is where the mark comes back, and what it means is that the row streams whole from now on and the
// tier's line about its base is given back, so the next plan says so out loud instead of repeating the mistake.
void fold_readback(S& s, FoldPass& fp) {
    const size_t nrow = (size_t) NL * NEXP;
    if (cudaMemcpy(s.fold_bad_host.data(), s.fold_bad, nrow, cudaMemcpyDeviceToHost) != cudaSuccess) return;
    bool any = false;
    for (size_t i = 0; i < nrow; ++i)
        if (s.fold_bad_host[i]) {
            s.fold_bad_host[i] = 0;
            any = true;
            if (fnx::deltafold::mark_unusable((int) i, fnx::deltafold::Why::Marked)) {
                ++fp.fold_marked;
                fold_tally(fp, fnx::deltafold::Why::Marked);
            }
        }
    if (any) (void) cudaMemcpy(s.fold_bad, s.fold_bad_host.data(), nrow, cudaMemcpyHostToDevice);
}

// Who folds this pass, and where each base lives. `stride[l]` is the bytes one expert's row costs in a slot, the
// same figure the slot sizing above and the swap accounting below use, so a row that stops folding costs exactly
// what it cost before and the slot layout of a pass cannot drift.
// A resident seat's base, checked once -- Step 8b-3b.
//
// A row the arena holds has no page-locked mirror to walk: a promoted seat gives its RAM pair back (l2_offload.cu
// hands it over and takes it away again, which is why `l2: dyn` counts "resident" and "outside with a RAM copy"
// apart), and the desk run read exactly that beside its hot seat -- "1 with no copy at this boundary"
// (logs/tmp/s8b3_online/strata-tp.log:602).  The bytes themselves are there, though: the ep table this pass uploads
// points the seat's two GEMMs at `l2::ctx().arena + at[row]` (l2_pf.cu:1886), which is the row the model was loaded
// with.  So the check runs against that -- one read of the row off the device, the same bytes through the same
// wide_crc the mirror road feeds -- and a seat whose copy is not the base the bank was learned on is refused with
// Digest rather than folded.
//
// Once per seat per registration: fold_plan() only re-asks while fold_at[row] still says "not yet", and
// fold_reload_boundary() puts it back to "not yet", so a swapped ledger is checked against the arena again.  Nothing
// is copied into the tier's store, because a resident base is already where the GEMM reads it: the store cap and the
// byte count keep telling the truth, and fold_res stays 0 -- with no base in the store there is nothing for a slot
// piece to stand aside for.
bool arena_base_holds(S& s, const Model& m, const fnx::nat::WideGeo& g, size_t i,
                      const fnx::deltafold::Entry& en, FoldPass& fp) {
    const int l = (int) (i / NEXP);
    const l2::Ctx& lc = l2::ctx();
    if (i >= lc.at.size() || lc.at[i] < 0) {   // it left the arena between the table and here
        ++fp.fold_whole;
        fold_tally(fp, fnx::deltafold::Why::NoMirror);
        return false;
    }
    const char* gu[NCARD];
    const char* dn[NCARD];
    size_t at[NCARD] = {}, need[NCARD] = {}, all = 0, gu_len = 0, dn_len = 0;
    for (int t = 0; t < NCARD; ++t) {
        const CardW& cw = m.cards[(size_t) t];
        const int p = cw.ec.pool_of[l];
        if (p < 0 || p >= EC_POOLS) {
            ++fp.fold_whole;
            fold_tally(fp, fnx::deltafold::Why::Width);
            return false;
        }
        const size_t gs = cw.ec.dn_off[p];
        need[(size_t) t] = gs + (cw.ec.slot_bytes[p] - gs);
        at[(size_t) t] = all;   // each card's slice sits inside the wide row, in card order (:1872-1886)
        gu_len = gs;
        dn_len = need[(size_t) t] - gs;
        all += need[(size_t) t];
    }
    if (!all || !gu_len) {
        ++fp.fold_whole;
        fold_tally(fp, fnx::deltafold::Why::Width);
        return false;
    }
    if (s.fold_scratch.size() < all) s.fold_scratch.resize(all);
    if (cudaMemcpy(s.fold_scratch.data(), lc.arena + lc.at[i], all, cudaMemcpyDeviceToHost) != cudaSuccess) {
        ++fp.fold_whole;
        fold_tally(fp, fnx::deltafold::Why::NoMirror);
        return false;
    }
    for (int t = 0; t < NCARD; ++t) {
        gu[t] = s.fold_scratch.data() + at[(size_t) t];
        dn[t] = gu[t] + gu_len;
    }
    unsigned long long got = 0;
    std::string cerr;
    if (!fnx::deltafold::wide_crc(g, gu, dn, gu_len, dn_len, got, cerr)) {
        ++fp.fold_whole;
        fold_tally(fp, fnx::deltafold::Why::NoMirror);
        return false;
    }
    if (got != en.base_crc) {
        ++fp.fold_whole;
        fold_tally(fp, fnx::deltafold::Why::Digest);   // the arena is holding other bytes: add nothing onto them
        return false;
    }
    return true;
}

// fold_at() for a seat whose base is the arena's own row: not a place in the tier's store, but the answer to "this
// seat's bytes were checked and are the base".  Any negative number says that; -2 keeps it apart from "not yet", so
// the read happens once per registration and every pass after it costs nothing.
constexpr long long kArenaBase = -2;

void fold_plan(S& s, Model& m, const std::vector<size_t>& stride, FoldPass& fp) {
    const size_t nrow = (size_t) NL * NEXP;
    // What folded on the pass before this one, remembered before the table is wiped. A row that folded and no
    // longer does -- marked not-a-number, or pushed out of the store by a row that needed the room first -- has to
    // give the swap ledger's two lines back, or the figures keep discounting bytes that are travelling again
    // (delta_fold.hpp:577 mark_unusable, and l2_evac_book.hpp's clear, which is generation-free for exactly this).
    std::vector<unsigned char> folded_before;
    folded_before.assign(s.fold_res.begin(), s.fold_res.end());
    folded_before.resize(nrow, 0);
    std::fill(s.fold_res.begin(), s.fold_res.end(), (unsigned char) 0);
    std::fill(s.fold_ln.begin(), s.fold_ln.end(), 0);
    std::fill(s.fold_chan_ln.begin(), s.fold_chan_ln.end(), 0);
    std::fill(s.fold_plane_ln.begin(), s.fold_plane_ln.end(), 0);
    std::fill(s.fold_tabs_host.begin(), s.fold_tabs_host.end(), DeltaTab{});
    std::fill(s.fold_chan_tabs_host.begin(), s.fold_chan_tabs_host.end(), DeltaChanTab{});
    std::fill(s.fold_plane_tabs_host.begin(), s.fold_plane_tabs_host.end(), DeltaPlaneTab{});
    // No reset of fold_delta / fold_whole / fold_base_bytes / fold_basis_up here: the caller handed in a fresh
    // FoldPass, and that is the reset (pf_pass_stats.hpp).
    for (int l = 0; l < NL; ++l) fold_bands(s, m, l);

    evac::Ledger& lg = evac::swap_ledger();
    // One generation per pass, and every line below written at it. Bumping the shared counter (the same one a
    // graduation bumps at engine.cu:2954 before it notes its own seats) keeps a fold's line newer than any seat's
    // line written before this plan, and -- which is what Step 3b-2 is fixing -- lets the *next* pass write its own
    // line for the same row instead of having note_held()/note_delta() refuse it as stale at the generation the
    // previous pass left behind (l2_evac_book.hpp:471 and :511 refuse exactly that).
    const unsigned long long gen = ++evac::swap_gen();

    (void) stride;   // the bytes a whole row would cost are already counted by the pass; folding changes who moves them
    // Step 8b-3b: the seat door (FNX_PF_DELTA_FOLD_SEAT) and this plan's count of resident seats it let through.
    const bool seats_free = fnx::deltafold::seat_free();
    int seat_folds = 0;
    for (int l = 0; l < NL; ++l) {
        if (!s.ltake[l]) continue;
        bool geo_ok = true;
        for (int t = 0; t < NCARD; ++t) {
            const size_t k0 = ((size_t) l * NCARD + (size_t) t) * 2;
            if (!s.fold_band_ok[k0] || !s.fold_band_ok[k0 + 1]) geo_ok = false;
        }
        fnx::nat::WideGeo g;
        std::string gerr;
        if (geo_ok && !fold_geo(m, l, g, gerr)) geo_ok = false;
        for (int e = 0; e < NEXP; ++e) {
            const size_t i = (size_t) l * NEXP + (size_t) e;
            const bool resident = s.off[i] < 0;   // the tier is standing on this row's own bytes, not on a slot
            if (!fnx::deltafold::row_is_candidate(seats_free, s.take[i] != 0, s.off[i]))
                continue;   // the tier is not running it this pass: nothing here could add anything
            if (!geo_ok) { ++fp.fold_whole; fold_tally(fp, fnx::deltafold::Why::Width); continue; }
            fnx::deltafold::Entry en;
            if (!fnx::deltafold::get_row((int) i, en)) { ++fp.fold_whole; fold_tally(fp, fnx::deltafold::Why::NoEntry); continue; }
            if (!en.usable) { ++fp.fold_whole; fold_tally(fp, en.why); continue; }
            if (en.ffn != g.ffn || en.chans != (long long) g.chans) {
                ++fp.fold_whole;
                fold_tally(fp, fnx::deltafold::Why::Width);
                continue;
            }
            // A difference that is not smaller than the row it replaces is not a difference worth
            // shipping, and the plan says so with the reason plan_swap() would have said: an
            // ACTIVE_CHAN_DELTA that masks one channel in seven carries 2.7 MiB of floats over a row
            // whose quantized bytes are 2.5 MiB, and folding that ships more than streaming. Refusing
            // it here, before a byte is uploaded, is what keeps one pass's fold line and one pass's
            // swap line telling one story about the same row.
            const unsigned long long pbytes = fnx::deltafold::entry_payload_bytes(en);
            if (!pbytes || pbytes >= en.row_bytes) {
                ++fp.fold_whole;
                fold_tally(fp, fnx::deltafold::Why::NotWorth);
                continue;
            }
            // What this pass pays besides the payload. The base's copies and the bank's vectors (or
            // channel list) cross once, on the pass that lands them, and a plan that prints only the
            // payload prints a saving this pass never had -- run/20261222-094759/s3bon:133-134 folded
            // 5 rows while 12 MiB of bases and 37 MiB of vectors were crossing under the same line.
            // Charged once, into the same pass's swap figures (l2_evac_book.hpp's Delta.landing_bytes).
            unsigned long long landing = 0;
            const float* bdev = nullptr;
            DeltaChanTab ctab{};
            DeltaPlaneTab ptab{};
            if (en.kind == 1) {
                // Step 3b-2: an ACTIVE_CHAN_DELTA row. The bank's channel list is one upload per bank,
                // in the same room the basis vectors use (it is the same kind of thing: the tier's copy
                // of what a difference is made of); this row's floats are their own upload, and only
                // once -- a row that lands twice a run does not pay for them twice, and a row noted
                // again with different floats (a newer gen) is uploaded again rather than trusted with
                // a copy of numbers it never agreed to.
                const fnx::deltafold::Chan* cm = fnx::deltafold::chan_at(en.chan);
                if (!cm || (unsigned long long) cm->w.size() != (unsigned long long) en.n_active ||
                    en.n_active <= 0 || (unsigned long long) en.n_active != en.vals.size()) {
                    ++fp.fold_whole;
                    fold_tally(fp, fnx::deltafold::Why::NoBasis);
                    continue;
                }
                if (s.fold_mask_dev.size() <= (size_t) en.chan)
                    s.fold_mask_dev.resize((size_t) en.chan + 1, nullptr);
                const size_t mbytes = (size_t) cm->w.size() * sizeof(unsigned int);
                if (!s.fold_mask_dev[(size_t) en.chan]) {
                    if (s.fold_basis_used + mbytes > s.fold_basis_bytes) {
                        ++fp.fold_whole;
                        fold_tally(fp, fnx::deltafold::Why::BasisOverCap);
                        continue;
                    }
                    const unsigned int* dst = (const unsigned int*) (s.fold_basis + s.fold_basis_used);
                    if (cudaMemcpy((void*) dst, cm->w.data(), mbytes, cudaMemcpyHostToDevice) != cudaSuccess) {
                        ++fp.fold_whole;
                        fold_tally(fp, fnx::deltafold::Why::NoBasis);
                        continue;
                    }
                    s.fold_basis_used += mbytes;
                    s.fold_mask_dev[(size_t) en.chan] = dst;
                    ++fp.fold_basis_up;
                    landing += mbytes;
                }
                const size_t vbytes = (size_t) cm->w.size() * sizeof(float);
                if (s.fold_val_at[i] < 0 || s.fold_val_gen[i] != en.gen) {
                    if (s.fold_basis_used + vbytes > s.fold_basis_bytes) {
                        ++fp.fold_whole;
                        fold_tally(fp, fnx::deltafold::Why::BasisOverCap);
                        continue;
                    }
                    const float* dst = (const float*) (s.fold_basis + s.fold_basis_used);
                    if (cudaMemcpy((void*) dst, en.vals.data(), vbytes, cudaMemcpyHostToDevice) != cudaSuccess) {
                        ++fp.fold_whole;
                        fold_tally(fp, fnx::deltafold::Why::NoBasis);
                        continue;
                    }
                    s.fold_basis_used += vbytes;
                    s.fold_val_at[i] = (long long) (s.fold_basis_used - vbytes);
                    s.fold_val_gen[i] = en.gen;
                    ++fp.fold_basis_up;
                    landing += vbytes;
                }
                ctab.w = s.fold_mask_dev[(size_t) en.chan];
                ctab.vals = (const float*) (s.fold_basis + (size_t) s.fold_val_at[i]);
                ctab.n = (long long) cm->w.size();
                ctab.ok = 1;
            } else if (en.kind == 2) {
                // Step 3b': one plane of an integer split. Nothing bank-shared exists for a plane: the bank's index
                // carries the plane number and the value one set bit of it adds, and the row's payload *is* the
                // table -- its bits, over this row's width. So the only thing that can cross here is the row's own
                // bytes, once per noting, into the same room a masked row's floats use (which is why fold_val_at /
                // fold_val_gen answer for both: a row is one kind or the other, never both, and a newer noting of the
                // same row is uploaded again rather than trusted with bits it never agreed to).
                //
                // The unit was read out of the bank's index at the boundary that opened the bank, and note_plane_row
                // refused it if it was not a number; it is re-checked here because a plan also runs after another
                // process wrote the ledger it read, and an addition whose every term is a unit nobody measured would
                // write numbers into a running graph. A NaN is asked for by what it is not equal to, so no math
                // header has to come into this translation unit for one comparison.
                if (en.unit != en.unit || en.unit == 0.f || en.bits.empty() ||
                    (unsigned long long) en.bits.size() != pbytes) {
                    ++fp.fold_whole;
                    fold_tally(fp, fnx::deltafold::Why::NoBasis);
                    continue;
                }
                const size_t nbytes = (size_t) en.bits.size();
                if (s.fold_val_at[i] < 0 || s.fold_val_gen[i] != en.gen) {
                    if (s.fold_basis_used + nbytes > s.fold_basis_bytes) {
                        ++fp.fold_whole;
                        fold_tally(fp, fnx::deltafold::Why::BasisOverCap);
                        continue;
                    }
                    const unsigned char* dst = (const unsigned char*) (s.fold_basis + s.fold_basis_used);
                    if (cudaMemcpy((void*) dst, en.bits.data(), nbytes, cudaMemcpyHostToDevice) != cudaSuccess) {
                        ++fp.fold_whole;
                        fold_tally(fp, fnx::deltafold::Why::NoBasis);
                        continue;
                    }
                    s.fold_basis_used += nbytes;
                    s.fold_val_at[i] = (long long) (s.fold_basis_used - nbytes);
                    s.fold_val_gen[i] = en.gen;
                    ++fp.fold_basis_up;
                    landing += nbytes;   // the plane's bits crossed on this pass, into the tier's own room
                }
                ptab.bits = (const unsigned char*) (s.fold_basis + (size_t) s.fold_val_at[i]);
                ptab.unit = en.unit;
                ptab.chans = en.chans;
                ptab.ok = 1;
            } else {
                // The bank's vectors, once per bank. They are the same numbers for every row of that bank, which is
                // what "low rank across the experts of one bank" means, so the first row that asks for them pays for
                // all the rows behind it.
                if (en.basis < 0) { ++fp.fold_whole; fold_tally(fp, fnx::deltafold::Why::NoBasis); continue; }
                if (s.fold_basis_dev.size() <= (size_t) en.basis)
                    s.fold_basis_dev.resize((size_t) en.basis + 1, nullptr);
                const size_t bbytes = (size_t) en.rank * (size_t) en.chans * sizeof(float);
                if (!s.fold_basis_dev[(size_t) en.basis]) {
                    if (s.fold_basis_used + bbytes > s.fold_basis_bytes) {
                        ++fp.fold_whole;
                        fold_tally(fp, fnx::deltafold::Why::BasisOverCap);
                        continue;
                    }
                    const float* dst = (const float*) (s.fold_basis + s.fold_basis_used);
                    const fnx::deltafold::Basis* bs = fnx::deltafold::basis_at(en.basis);
                    if (!bs || cudaMemcpy((void*) dst, bs->v.data(), bbytes, cudaMemcpyHostToDevice) != cudaSuccess) {
                        ++fp.fold_whole;
                        fold_tally(fp, fnx::deltafold::Why::NoBasis);
                        continue;
                    }
                    s.fold_basis_used += bbytes;
                    s.fold_basis_dev[(size_t) en.basis] = dst;
                    ++fp.fold_basis_up;
                    landing += bbytes;   // the vectors crossed on this pass, whatever the payload's own 8 bytes say
                }
                bdev = s.fold_basis_dev[(size_t) en.basis];
            }

            // The base itself. Each card holds its own slice of it, so each card gets its own copy; and the copies
            // are checked against the digest the bank wrote, once per row, before any of them is trusted.
            if (resident && s.fold_at[i * (size_t) NCARD] < 0) {
                // The arena *is* the base.  Read the row once, fold it to the digest the bank wrote, stand on it.
                if (!arena_base_holds(s, m, g, i, en, fp)) continue;
                for (int t = 0; t < NCARD; ++t) s.fold_at[i * (size_t) NCARD + (size_t) t] = kArenaBase;
            } else if (!resident && s.fold_at[i * (size_t) NCARD] < 0) {
                // The host bytes a whole copy of this row would have travelled out of, and their lengths: the same
                // pair the pieces below are built from, so the bytes this check walks are the bytes that would have
                // been copied, and not some third copy of them that happens to agree.
                const char* gu[NCARD];
                const char* dn[NCARD];
                size_t need[NCARD];
                size_t all = 0, gu_len = 0, dn_len = 0;
                bool mirrors = true;
                for (int t = 0; t < NCARD; ++t) {
                    const CardW& cw = m.cards[(size_t) t];
                    gu[t] = i < cw.cpu_host_gu.size() ? cw.cpu_host_gu[i] : nullptr;
                    dn[t] = i < cw.cpu_host_dn.size() ? cw.cpu_host_dn[i] : nullptr;
                    const int p = cw.ec.pool_of[l];
                    const size_t gs = cw.ec.dn_off[p];
                    need[(size_t) t] = gs + (cw.ec.slot_bytes[p] - gs);
                    gu_len = gs;
                    dn_len = need[(size_t) t] - gs;
                    all += need[(size_t) t];
                    if (!gu[t] || !dn[t]) mirrors = false;
                }
                if (!mirrors) { ++fp.fold_whole; fold_tally(fp, fnx::deltafold::Why::NoMirror); continue; }
                unsigned long long got = 0;
                std::string cerr;
                if (!fnx::deltafold::wide_crc(g, gu, dn, gu_len, dn_len, got, cerr)) {
                    ++fp.fold_whole;
                    fold_tally(fp, fnx::deltafold::Why::NoMirror);
                    continue;
                }
                if (got != en.base_crc) { ++fp.fold_whole; fold_tally(fp, fnx::deltafold::Why::Digest); continue; }
                if (s.fold_store_used + all > s.fold_store_bytes) {
                    ++fp.fold_whole;
                    fold_tally(fp, fnx::deltafold::Why::StoreOverCap);
                    continue;
                }
                bool copied = true;
                for (int t = 0; t < NCARD && copied; ++t) {
                    const CardW& cw = m.cards[(size_t) t];
                    const int p = cw.ec.pool_of[l];
                    const size_t gs = cw.ec.dn_off[p];
                    char* at = s.fold_store + s.fold_store_used;
                    if (cudaMemcpy(at, gu[t], gs, cudaMemcpyHostToDevice) != cudaSuccess ||
                        cudaMemcpy(at + gs, dn[t], need[(size_t) t] - gs, cudaMemcpyHostToDevice) != cudaSuccess)
                        copied = false;
                    else
                        s.fold_at[i * (size_t) NCARD + (size_t) t] = (long long) s.fold_store_used;
                    s.fold_store_used += need[(size_t) t];
                }
                if (!copied) {
                    for (int t = 0; t < NCARD; ++t) s.fold_at[i * (size_t) NCARD + (size_t) t] = -1;
                    ++fp.fold_whole;
                    fold_tally(fp, fnx::deltafold::Why::NoMirror);
                    continue;
                }
                fp.fold_base_bytes += all;
                landing += all;   // the base's own copies crossed on this pass -- into the tier's store rather than
                                  // into a slot that would have been emptied again, but across the same link
            }

            // The ledger's two lines, from the party that decided this row travels in two pieces: the tier, right
            // now, on this pass. They are written for *every* row this pass folds, not only for the one whose base
            // has just landed, because the swap figures printed below are read on the same pass they are said: a row
            // that folded and left no line is a row printed as whole bytes travelling, which is the mismatch
            // run/20261222-094759/s3bon:157-158 recorded as 7 rows folded against 3 counted as differences. The
            // generation moves with the pass (`gen`, above), so a note written on pass two is not refused as stale
            // by the same row's note from pass one.
            if (!resident && lg.rows() == NL * NEXP && s.fold_hgen[i] != gen) {
                evac::BaseKey bk;
                std::memcpy(bk.digest, en.digest, sizeof(bk.digest));
                bk.row_id = en.base_row;
                bk.bytes = en.row_bytes;
                bk.crc64 = en.base_crc;
                (void) lg.note_held((int) i, gen, bk);
                // ... and what the row is made of, written by the same party that put the base here. Without this
                // second line the swap ledger still holds a *whole* row for a row whose copies were just skipped
                // (the slot piece below, and l2_banks.cu's read-ahead) -- and the two figures it prints, the MiB that
                // travel and the MiB a pass with no fold would have moved, would answer a question nobody asked.
                // The payload is the difference bank's own row under whichever of the two addable tags it carries:
                // rank floats, or the floats of the channels its mask names. The base travels once, and what it cost
                // to get here is `landing`, charged to this pass and to no other.
                (void) lg.note_delta((int) i, gen,
                                     en.kind == 1 ? fnx::bank128::tag_name(fnx::bank128::TagActiveChanDelta)
                                                  : (en.kind == 2 ? fnx::bank128::tag_name(
                                                         fnx::bank128::TagBitplaneSlice)
                                                                  : fnx::bank128::tag_name(
                                                         fnx::bank128::TagLowrankDelta)),
                                     bk, nullptr, pbytes, en.row_bytes, 0, en.row_bytes, landing);
                s.fold_hgen[i] = gen;
            }

            if (resident) {
                // The row's bytes never travelled and never will, so the swap ledger keeps the line it had and only
                // the seat count moves.  fold_res stays 0 on purpose: it is what tells a slot piece to stand aside
                // for a base sitting in the tier's store (:1913), and this row has no such base and no such piece.
                ++seat_folds;
            } else {
                s.fold_res[i] = 1;
                ++fp.fold_delta;
            }
            if (en.kind == 2) {
                // ... and the plane half, the third of three. The same rule as the other two: the launch is guarded
                // by this layer's own count, so a layer with no plane row never asks k_delta_apply_plane to run.
                ++s.fold_plane_ln[(size_t) l];
                s.fold_plane_tabs_host[i] = ptab;
                ++fp.fold_pl;
            } else if (en.kind == 1) {
                // The masked half has its own table and its own kernel, and each of the three launches is guarded by
                // its layer's count: a layer whose rows are all masked never asks k_delta_apply to look at it, and a
                // layer whose rows are all low-rank never asks k_delta_apply_chan to.
                ++s.fold_chan_ln[(size_t) l];
                s.fold_chan_tabs_host[i] = ctab;
                ++fp.fold_ch;
            } else {
                ++s.fold_ln[(size_t) l];
                DeltaTab& tab = s.fold_tabs_host[i];
                tab.basis = bdev;
                tab.chans = en.chans;
                tab.rank = en.rank;
                tab.ok = 1;
                for (int j = 0; j < en.rank && j < DA_RANK_MAX; ++j) tab.coef[j] = en.coef[j];
                ++fp.fold_lr;   // the split the log line below prints
            }
        }
    }
    // A row that folded last pass and does not this one: both ledger lines go, and the row answers Whole from here
    // on -- which is also what its slot piece and the read-ahead go back to, since both ask fold_res on this pass.
    // The two lines are given back with the generation this pass wrote them at, so a newer line somebody else wrote
    // for the same row -- a graduation seated in the meantime, engine.cu:2665 -- survives a plan that no longer
    // streams the row at all. Generation-free here would be a plan erasing a seat's answer.
    if (lg.rows() == NL * NEXP)
        for (size_t i = 0; i < nrow; ++i)
            if (folded_before[i] && !s.fold_res[i] && s.fold_hgen[i]) {
                (void) lg.clear_delta((int) i, s.fold_hgen[i]);
                (void) lg.clear_held((int) i, s.fold_hgen[i]);
                s.fold_hgen[i] = 0;
            }
    if (cudaMemcpy(s.fold_tabs, s.fold_tabs_host.data(), nrow * sizeof(DeltaTab), cudaMemcpyHostToDevice) != cudaSuccess)
        std::fill(s.fold_ln.begin(), s.fold_ln.end(), 0);   // nothing to add with: the bases answer alone, as before
    if (cudaMemcpy(s.fold_chan_tabs, s.fold_chan_tabs_host.data(), nrow * sizeof(DeltaChanTab),
                   cudaMemcpyHostToDevice) != cudaSuccess)
        std::fill(s.fold_chan_ln.begin(), s.fold_chan_ln.end(), 0);   // ... and the same for the masked half
    if (cudaMemcpy(s.fold_plane_tabs, s.fold_plane_tabs_host.data(), nrow * sizeof(DeltaPlaneTab),
                   cudaMemcpyHostToDevice) != cudaSuccess)
        std::fill(s.fold_plane_ln.begin(), s.fold_plane_ln.end(), 0);   // ... and for the plane half (3b')
    // ... and the two figures the plan is the only place that knows.  `seat_folds` only counts when a per-layer count
    // survived the upload above, because a table that would not write left nothing riding on anything.
    bool riding = false;
    for (int l = 0; l < NL; ++l)
        if (s.fold_ln[(size_t) l]) { riding = true; break; }
    s.fold_arena_seats = riding ? seat_folds : 0;
    s.fold_no_mirror = fp.fold_why[(int) fnx::deltafold::Why::NoMirror];
}

// One band's addition, with the two buffers a step owns filled in. The channel map was agreed at plan time, so a
// step has nothing to work out here: either there is a map for this card and this band, or there is nothing to add.
// The band one step is adding onto, filled from the map agreed at plan time. Shared by the two additions so a step
// cannot launch the low-rank one with a band the masked one would have refused: the map, the activation, the output
// and the two strides are the same six figures for both, and only the table and the kernel differ.
bool fold_band_fill(S& s, int l, int t, int which, const void* x, float* out, const LayerW& L, DeltaBand& b) {
    const size_t k0 = ((size_t) l * (size_t) NCARD + (size_t) t) * 2 + (size_t) which;
    if (!s.fold_band_ok[k0]) return false;
    b = s.fold_band[k0];
    // The band's columns and the GEMM's input width are the same number by construction (fold_geo() reads both out of
    // this layer), and if a future change ever moves one of them the addition stops rather than multiplying one row's
    // difference into another row's activation. Saying so here, per layer, would be 192 lines a pass for a condition
    // that cannot happen while both sides read the same LayerW.
    if (b.ncols <= 0 || b.ncols != (which ? (long long) L.down_e.n_in : (long long) L.gu_e.n_in)) return false;
    b.x = x;
    b.x_f16 = 1;   // the prompt path keeps f16 activation rows (FNX_L2_PF_FP16), which da_h2f reads exactly
    b.x_col0 = 0;
    b.out = out;
    b.x_stride = which ? (long long) L.down_e.n_in : (long long) L.gu_e.n_in;
    b.out_stride = which ? (long long) L.down_e.n_out : (long long) L.gu_e.n_out;
    return true;
}

void fold_apply(S& s, int l, int t, int which, const void* x, float* out, const LayerW& L, int cap, cudaStream_t st) {
    DeltaBand b;
    if (!fold_band_fill(s, l, t, which, x, out, L, b)) return;
    // Step 8b-3's evidence that a difference is riding on the answers and not only sitting in a ledger: the count is
    // taken here, where the addition went out, and nowhere a plan could dream it up. Host-side only - one increment
    // beside a launch on a path the fold already walks - so no kernel, no register and no symbol moves.
    ++s.fold_fired;
    const int covered = (l >= 0 && l < NL) ? s.fold_ln[(size_t) l] : 0;
    if (covered > 0) s.fold_fired_rows += (unsigned long long) covered;
    delta_apply_launch(b, s.fold_tabs + (size_t) l * NEXP, which ? s.jobs_dn : s.jobs_gu, s.njobs, cap,
                       s.fold_bad + (size_t) l * NEXP, (void*) st);
}

// Step 3b-2: the masked half, on the same band, the same job tables, the same mark array and the same stream. A new
// stream would be a new CUDA Graph a run has never seen; a new event would be one more thing to destroy.
void fold_apply_chan(S& s, int l, int t, int which, const void* x, float* out, const LayerW& L, int cap,
                     cudaStream_t st) {
    DeltaBand b;
    if (!fold_band_fill(s, l, t, which, x, out, L, b)) return;
    delta_apply_chan_launch(b, s.fold_chan_tabs + (size_t) l * NEXP, which ? s.jobs_dn : s.jobs_gu, s.njobs, cap,
                            s.fold_bad + (size_t) l * NEXP, (void*) st);
}

// Step 3b': the plane half, again on the same band, the same job tables, the same mark array and the same stream
// (s.s5, the one the GEMM that wrote these rows used). No new stream and no new event: a new stream would be a new
// CUDA Graph a run has never seen, and Gate B is the rule that says nothing about the graphs may move.
void fold_apply_plane(S& s, int l, int t, int which, const void* x, float* out, const LayerW& L, int cap,
                      cudaStream_t st) {
    DeltaBand b;
    if (!fold_band_fill(s, l, t, which, x, out, L, b)) return;
    delta_apply_plane_launch(b, s.fold_plane_tabs + (size_t) l * NEXP, which ? s.jobs_dn : s.jobs_gu, s.njobs, cap,
                             s.fold_bad + (size_t) l * NEXP, (void*) st);
}

}  // namespace

// FNX_L2_PF_MIN_ROWS (Step 8z generalized M1): is a pass of this length worth the tier's stream at all? The tier does
// not stream what a prompt routes to, it streams what its slots can hold, and a 69-token prompt paid 6,200.3 ms of
// slot fills for 7,368 rows to answer the 381 experts a layer had been asked for (logs/tmp/
// s8z_tier1_ple_oculink_probe.txt:14 / :19, where the cards' own cut of the same prompt cost 3,528.0 ms in 3,084
// calls). Below the gate a pass takes the resident-only road this file already serves for M3-1 -- the cards' own
// zb_direct and cold_ip paths cut exactly the experts the router picked -- and above it the tier streams as it always
// has. The threshold comes out of the model's own shape and this run's measured p_cold (l2_pf_min_rows.hpp) rather
// than a constant tuned on one machine. An auto answer is also only taken from a machine that has seated its cards
// (l2_pf_min_rows.hpp's gate_decide, and the note there about the threshold frozen at p_cold = 1.000 on the
// 2026-12-31 8010 boot), and classic gets no gate at all: with FNX_ZERO_BOOT=0 the answer is 0, so
// `rows < 0` is false for every pass and a classic plan() is byte for byte the plan() of the build before this one.
// The line below it is not printed for classic either, for exactly the same reason: it would be new bytes.
int short_pass_gate_rows(S& s, const int* const* l1_slots) {
    if (s.gate_rows >= 0) return s.gate_rows;
    const fnx::l2pf::GateCfg cfg = fnx::l2pf::parse_gate_cfg(std::getenv("FNX_L2_PF_MIN_ROWS"), fnx::zero_boot());
    // Only an auto answer asks the machine anything, so classic (mode off) never walks the tables -- its gate_rows is
    // 0, its plan() takes the line below exactly as the build before FNX_L2_PF_MIN_ROWS took it, and it says nothing.
    const double p_cold =
        cfg.mode == fnx::l2pf::kGateAuto ? fnx::l2pf::cold_fraction(l1_slots, NCARD, NL, NEXP) : 0.0;
    const fnx::l2pf::GateDecision d = fnx::l2pf::gate_decide(cfg, NEXP, TOPK, MAXT, p_cold, &s.gate_shape);
    if (cfg.garbage && fnx::zero_boot() && !s.gate_garbage_said) {
        s.gate_garbage_said = 1;   // said once whether the answer froze now or comes back a pass later
        std::fprintf(stderr,
                     "fnx: l2pf: short-pass gate: FNX_L2_PF_MIN_ROWS='%s' is neither auto nor a number, taking auto\n",
                     cfg.raw.c_str());
    }
    if (!d.frozen) {
        // Nothing cached: this run has not seated its cards, so the tier streams and the next pass measures again.
        // The warm-up of a zero boot lands here -- 64 tokens over layers whose arena seats are still being laid --
        // and freezing an answer taken there is what made the 2026-12-31 8010 pass hand all 512 rows of every layer
        // back to cards that hold no copy of them (l2_pf_min_rows.hpp above the gate_decide() it calls).
        if (fnx::zero_boot() && !s.gate_wait_said) {
            s.gate_wait_said = 1;
            std::fprintf(stderr, "%s\n", fnx::l2pf::wait_line(cfg, p_cold).c_str());
        }
        return 0;
    }
    s.gate_rows = d.rows;
    if (fnx::zero_boot())   // a grow boot has to be able to explain the number it picked; classic says nothing
        std::fprintf(stderr, "%s\n", fnx::l2pf::gate_line(cfg, &s.gate_shape).c_str());
    return s.gate_rows;
}

bool plan(Model& m, int rows, int nk, bool stream, const int* const* l1_slots) {
    S& s = g();
    Ctx& c = const_cast<Ctx&>(ctx());
    if (!s.ok) return false;
    // stream=false is the resident-only ask (M3-1): the tier takes what its arena holds and nothing else, so a short
    // prompt can run with the RAM copies given back. The slots keep whatever the last pass sized them to; nothing
    // streams into them this time, so a stale size cannot move a byte.
    bool do_stream = stream && s.stream;
    // rev.15-M3-1b: with the RAM copies handed back the cards cannot read the arena's experts at all, so a pass that
    // is too short to stream - the 12-row tail of a long prompt, staged like the rest of it - still has to hand them
    // over. The rows bound below then gives up streaming, never the tier: resident-only only needs rows >= 1. Only the
    // dropped case changes, so a pass asked for while the copies are still in place is bit for bit what it was.
    if (do_stream && rows < MAXT && l2::ctx().dropped) do_stream = false;
    // FNX_L2_PF_MIN_ROWS: the same give-up one floor higher, for the tier's own cost rather than for handed-back
    // copies. Nothing else about the pass changes: do_stream=false is the resident-only ask plan() already serves
    // (the comment above this pair), so the slots keep whatever size the last streaming pass gave them, every
    // layer's take() stays at zero rows, and the cards answer the routed experts the way they answer them with no
    // tier at all. With the gate off short_pass_gate_rows() answers 0 and this line is false for every pass there
    // has ever been, which is what keeps the classic road and the FNX_L2_PF_MIN_ROWS=0 road the same road.
    if (do_stream && rows < short_pass_gate_rows(s, l1_slots)) do_stream = false;
    s.pass = false;
    s.filled_to = -1;   // a new pass fills its slots from the first layer again
    s.ran_layer = -1;   // ... and no layer of this pass has closed one yet (layer_in reads that pair)
    for (int q = 0; q < XRING_MAX; ++q) s.prev_read[q] = -1;   // ... and every rows slot starts unread
    // FNX_L4_PF_BANK (Step 4c): the pass's ledger starts here, and describing the layers happens once for the run.
    // Describing is what turns "a bank cut for another layer" into a refusal naming both figures instead of an
    // expert with somebody else's weights under it, so it is done before any row is asked. The second gate is the
    // catalog's; with the door shut this is two tests on a pointer -- no layer walked, no ledger read, no bank
    // opened, and end_pass() says nothing.
    if (fnx::l4bank::pf_on()) {
        s.pf_base = fnx::l4bank::snapshot();
        s.pf_why.clear();   // this pass's own first refusal, so the line below can name this pass
        for (int l = 0; l < NL; ++l) fnx::l4bank::note_layer(m, l);
    }
    if (s.timing) {   // only this pass's own marks count (split_slots' line aside), so start the pass clean
        std::fill(s.tm_step.begin(), s.tm_step.end(), (unsigned char) 0);
        std::fill(s.tm_fill.begin(), s.tm_fill.end(), (unsigned char) 0);
    }
    if (nk < 1 || nk > PF_PASS_MAX || rows < (do_stream ? MAXT : 1)) return false;
    if (rows > s.max_rows) {   // wider than the rows buffers were sized for: the cards run this pass, and say so once
        static int told = 0;   // or it would fall back silently, with nothing in the log to compare a bench against
        if (env_flag("FNX_PF_TIMING") || told < 3) {
            ++told;
            std::fprintf(stderr, "fnx: l2pf: skip: a pass of %d rows does not fit the tier's buffers of %d rows\n", rows,
                         s.max_rows);
        }
        return false;
    }
    const l2::Ctx& lc = l2::ctx();
    s.rows = rows, s.nk = nk;
    s.mp = &m;
    s.take.assign((size_t) NL * NEXP, 0);
    s.off.assign((size_t) NL * NEXP, -1);
    for (int l = 0; l < NL; ++l) s.pieces[(size_t) l].clear(), s.ltake[l] = false;

    // which experts the tier may run at all: every card has a page-locked copy of its slice and a pool that describes
    // it (l2_offload.cu:206-224, the same test that filled the arena). Everything else stays on the cards' tables
    // A streamed expert is only worth taking when both cards really hold its slice page-locked: the run table would
    // otherwise name a slot that no copy ever fills, and the GEMM would compute from whatever was left in it.
    auto in_host = [&m](size_t i) {
        for (int t = 0; t < NCARD; ++t) {
            const CardW& cw = m.cards[(size_t) t];
            if (i >= cw.cpu_host_gu.size() || i >= cw.cpu_host_dn.size() || !cw.cpu_host_gu[i] || !cw.cpu_host_dn[i]) return false;
        }
        return true;
    };
    // FNX_ZERO_BOOT: an expert the tier can still answer, because the model's own file can -- every card has a cold
    // pool for this layer whose row geometry is exactly the slot's row. This is the same test the pieces below are
    // built on, so a take here can never end in a piece with nothing behind it. Off, the first line answers false for
    // every expert and the tier streams exactly the page-locked rows it always streamed.
    const bool zb_pf = fnx::zero_boot();
    auto in_file = [zb_pf, &m](size_t i) {
        if (!zb_pf) return false;
        const int l = (int) (i / NEXP), e = (int) (i % NEXP);
        for (int t = 0; t < NCARD; ++t) {
            const CardW& cw = m.cards[(size_t) t];
            if ((size_t) l >= cw.cold_pool.size() || !cw.cold_pool[(size_t) l]) return false;
            const ColdPool& cp = *cw.cold_pool[(size_t) l];
            if (!cp.pool || !cp.geo.ok || cp.geo.nexp <= e) return false;
            const int p = cw.ec.pool_of[l];
            if (p < 0 || p >= EC_POOLS) return false;
            // the row the file cuts has to lie in the slot the way model.cpp laid one out: gate|up first, down right
            // after it. A layer whose strides the geometry does not match keeps its experts on the cards.
            if (cp.geo.gs != cw.ec.dn_off[p] || cp.geo.gs + cp.geo.ds != cw.ec.slot_bytes[p]) return false;
        }
        return true;
    };
    auto in_reach = [&](size_t i) { return in_host(i) || in_file(i); };
    // FNX_ZERO_BOOT: the rows every card already holds in its own expert cache. k_zb1 streamed 43.57 GiB of a
    // 48.69 GiB model while the two cards sat on 11,200 of its 24,576 rows, and read what they already had;
    // those rows leave the streamed set and the cards answer them out of the slot they own, which is what the same
    // pass does without a zero boot. A pass whose mirrors were not handed over keeps every row it used to keep.
    auto in_l1 = [&](size_t i) { return fnx::l2fill::held_by_every_card(l1_slots, NCARD, i); };
    std::vector<size_t> stride((size_t) NL, 0);
    std::vector<size_t> wide_bytes((size_t) NL, 0);   // what each layer would stream if its run of slots were wide enough
    size_t need_max = 0;
    for (int l = 0; l < NL; ++l) {
        size_t tot = 0;
        for (int t = 0; t < NCARD; ++t) {
            const CardW& cw = m.cards[(size_t) t];
            const int p = cw.ec.pool_of[l];
            if (p < 0 || p >= EC_POOLS || cw.ec.slot_bytes[p] <= cw.ec.dn_off[p]) {
                tot = 0;
                break;
            }
            tot += cw.ec.slot_bytes[p];
        }
        stride[(size_t) l] = tot;
        // FNX_ZERO_BOOT: a scratch line has to hold rows of every layer this pass may stream, so it is sized by the
        // widest of them and not by the layer that happens to ask first.
        if (tot > s.zb_maxrow) s.zb_maxrow = tot;
        if (!tot) continue;
        // What this layer would stream if its slot were wide enough: the experts host RAM still holds, counted in the
        // very order the packing below fills a slot with, so the number is a real prefix of the slot and never a wish.
        // The arena's experts cost no copy and always go, so they are not in it. This is what split_slots sizes the
        // slots by: measure every layer first, cut once, and a layer whose need fits its slot hands the cards nothing
        // at all to copy up the link (a pass line of "0 MiB copied in"). The cut below only bites when the tier
        // really has no room for a layer, which is the same short fill a too-small slot always was.
        if (do_stream) {
            size_t need = 0;
            for (int e = 0; e < NEXP; ++e) {
                const size_t i = (size_t) l * NEXP + e;
                if (i < lc.at.size() && lc.at[i] >= 0) continue;
                if (in_l1(i)) continue;   // a card's own slot: no copy for the tier to size, so no part of the need
                if (in_reach(i)) need += tot;
            }
            wide_bytes[(size_t) l] = need;
            if (need > need_max) need_max = need;
        }
    }
    // one pass, one cut: nothing of it has been enqueued yet and no device memory has been touched here, so moving the
    // slots now costs the pass nothing and every table below is built against the slots that will really hold them
    if (do_stream) split_slots(s, need_max);
    // FNX_ZERO_BOOT: which run of slots each layer streams into. Off, every layer gets {l % npipe, 1} and the layout is
    // the one every pass has used. On, a layer whose rows want more than one slot owns a run of them and streams all
    // of them, rather than the prefix that happened to fit and the 400 the rest of them turned into. The widest layer
    // still cannot beat the envelope: slots_needed stops at npipe slots and what does not fit goes back to the cards,
    // exactly as a short fill always handed it back. Sized after split_slots, because the slots it divides by are the
    // ones that pass will really have.
    {
        const bool wide = zb_pf && do_stream && s.slot_bytes > 0;
        pfreg::layout(NL, wide ? wide_bytes.data() : nullptr, s.slot_bytes, s.npipe, wide, s.reg);
    }
    for (int l = 0; l < NL; ++l) {
        const size_t tot = stride[(size_t) l];
        if (!tot) continue;
        const bool str_ok = do_stream && s.slot_bytes > 0;
        int k = 0;
        for (int e = 0; e < NEXP; ++e) {
            const size_t i = (size_t) l * NEXP + e;
            const bool resident = i < lc.at.size() && lc.at[i] >= 0;
            // The arena's experts cost no copy, so they always go. The ones host RAM still holds go too, in this same
            // expert order, while the layer's slot has room: the first expert that would run past the end of the slot
            // ends the layer's streamed set, and everything after it keeps take = 0. The cards copy and compute those
            // exactly as they did before, which is why a partly filled slot neither double-counts a pair nor drops one.
            // The room is the layer's whole run of slots, not one of them: a layer that owns two streams into both,
            // and only a layer wider than the envelope still hands a tail back to the cards.
            if (!resident) {
                if (in_l1(i)) continue;   // the cards hold it: streaming it here would read the same row twice
                if (!str_ok || (size_t) (k + 1) * tot > (size_t) s.reg[l].nreg * s.slot_bytes) continue;
                if (!in_reach(i)) continue;   // nothing to stream: the cards keep this one, so no hole appears
                s.off[i] = (long long) ((size_t) k++ * tot);
            }
            s.take[i] = 1;
        }
    }
    // A slot filled in order can never pass its own end, so this guard no longer fires on sizes alone. It stays for the
    // one case that can still come out uneven: the card would not hand over the reserved bytes, so setup halved them
    // after plan's predecessor sized the layer. Handing the surplus back to the cards is the only way to keep every
    // expert that stays there in the sum, and nothing has been dropped yet at this point in the pass.
    for (int l = 0; l < NL; ++l) {
        const size_t tot = stride[(size_t) l];
        if (!tot) continue;
        size_t n_res = 0, n_str = 0;
        for (int e = 0; e < NEXP; ++e) {
            const size_t i = (size_t) l * NEXP + e;
            if (!s.take[i]) continue;
            if (s.off[i] < 0) ++n_res;
            else ++n_str;
        }
        if (n_str * tot > (size_t) s.reg[l].nreg * s.slot_bytes)   // too many to stream: leave the whole layer to the cards
            for (int e = 0; e < NEXP; ++e) {
                const size_t i = (size_t) l * NEXP + e;
                if (s.off[i] >= 0) {
                    s.take[i] = 0;
                    s.off[i] = -1;
                }
            }
        size_t left = 0, handed = 0;
        for (int e = 0; e < NEXP; ++e) {
            const size_t i = (size_t) l * NEXP + e;
            if (s.take[i]) ++left;
            else if (i >= lc.at.size() || lc.at[i] < 0) {
                // rows the tier could have streamed, and the cards must answer instead -- a row a card's own slot
                // already holds is not one of them, so handing it back says nothing a zero boot has to fear
                if (in_reach(i) && !in_l1(i)) ++handed;
            }
        }
        s.ltake[l] = left > 0;
        // FNX_ZERO_BOOT: a layer that hands rows back is the one thing a zero boot must never do quietly - the cards
        // hold no copy of them, so those rows are what a prompt pass then refuses. Named four times at most, with the
        // numbers that decide it (the run's slots, their size, and how many rows fell outside them).
        if (zb_pf && handed && s.wide_said < 4) {
            ++s.wide_said;
            std::fprintf(stderr, "fnx: l2pf: layer %d streams %d of %d rows into %d slot(s) of %lld MiB and hands %d"
                                 " back to cards that hold no copy of them\n", l, (int) left, NEXP, s.reg[l].nreg,
                         (long long) (s.slot_bytes >> 20), (int) handed);
        }
        (void) n_res;
    }
    s.taken = s.n_arena = s.n_stream = 0;
    s.stream_bytes = 0;
    for (int l = 0; l < NL; ++l) {
        if (!s.ltake[l]) continue;
        const size_t tot = stride[(size_t) l];
        for (int e = 0; e < NEXP; ++e) {
            const size_t i = (size_t) l * NEXP + e;
            if (!s.take[i]) continue;
            ++s.taken;
            if (s.off[i] < 0) ++s.n_arena;
            else {
                ++s.n_stream;
                s.stream_bytes += tot;
            }
        }
    }
    if (!s.taken) return false;

    // FNX_PF_DELTA_FOLD: before the swap is costed, decide which streamed rows can really be answered in two pieces
    // and put their bases where the tier will read them. Doing it here - on the existing per-layer boundary, with
    // the tables about to be uploaded, and with no stream of its own - is what lets the accounting below tell the
    // truth about a pass rather than the promise of one.
    // The pass's two bundles of figures, made here rather than kept: every one of them is either written below or
    // answers zero, so a pass that streams nothing says 0 delta / 0 whole for 0 of 0 MiB and no_entry 0 instead of
    // repeating, verbatim, the 1100-token pass that came before it.
    // Step 3b-2: the swap ledger is sized *before* the fold writes into it. It used to be sized below, after the
    // fold had already asked -- and a row in a ledger nobody sized answers "no delta", so the first pass of every
    // run wrote nothing and printed no_line for all 10,310 of them
    // (run/20261222-094759/s3bon:133-134: fold 5 rows, swap 0 delta / no_line 10310). The sizing below stays where
    // it is: it is a no-op once the size agrees, and it is what a run with the fold off still needs.
    if (evac::pf_delta_swap()) {
        evac::Ledger& lg0 = evac::swap_ledger();
        if (lg0.rows() != NL * NEXP) lg0.reset_rows(NL * NEXP);
    }
    SwapPass sp;
    FoldPass fp;
    if (s.fold_on) {
        DevGuard on_fold(s.dev);
        if (!on_fold.ok) s.fold_on = false;   // the pass goes on planning exactly the bytes it always planned
        else {
            fold_readback(s, fp);
            fold_plan(s, m, stride, fp);
        }
    }

    // FNX_PF_DELTA_SWAP: the one question Step 2c asks of a prompt pass - could these rows arrive as a base plus a
    // difference instead of as themselves? Every row here is one the tier has to bring in, so its width is known.
    // What the answer changes today is only the accounting: a stream slot is filled fresh each pass and the tier's
    // kernels read a whole row out of it, so a streamed row that has no base named in front of it is the row itself,
    // which is what `base_not_held` below counts. The decision path lives here, on the existing per-layer boundary
    // and with no stream of its own, so the pass that can add onto a resident base has one place to read from and a
    // cap it cannot exceed. Off, none of this is asked.
    if (evac::pf_delta_swap()) {
        evac::Ledger& lg = evac::swap_ledger();
        if (lg.rows() != NL * NEXP) lg.reset_rows(NL * NEXP);
        // `swap_rows`, not `rows`: plan() already carries the token count under that name, and a row here is a
        // flattened layer * NEXP + expert, not a count of anything.
        std::vector<int> swap_rows;
        std::vector<unsigned long long> widths;
        swap_rows.reserve((size_t) s.n_stream);
        widths.reserve((size_t) s.n_stream);
        for (int l = 0; l < NL; ++l) {
            if (!s.ltake[l]) continue;
            const size_t tot = stride[(size_t) l];
            for (int e = 0; e < NEXP; ++e) {
                const size_t i = (size_t) l * NEXP + e;
                if (!s.take[i] || s.off[i] < 0) continue;
                swap_rows.push_back((int) i);
                widths.push_back((unsigned long long) tot);
            }
        }
        if (!swap_rows.empty()) {
            std::vector<evac::BaseKey> held(swap_rows.size());
            lg.held_keys(swap_rows.data(), swap_rows.size(), held.data());
            // Step 3b-3: with a fold in this pass, the fold's own answer for each row is handed to plan_swap() as a
            // veto, so one pass cannot print "8 rows carried as a difference" beside "7 rows folded". fold_plan()
            // above is what fills s.fold_res, and the slot pieces and the read-ahead ask that same table, so the
            // veto has exactly the source of truth the copies will use. Null when the fold is off -- Step 2c asked
            // the ledger alone, and it still does, one byte at a time.
            // run/20261222-133005/s3bon:157-158 is what the veto fixes: the boundary seated four organs, and the
            // ledger got a difference line for every one of them (engine.cu:2712) while the fold book took the two
            // it can carry coefficients for. 8 delta, 7 folded, and a saving no byte ever made.
            std::vector<unsigned char> fold_ok;
            if (s.fold_on) {
                fold_ok.assign(swap_rows.size(), 0);
                for (size_t k = 0; k < swap_rows.size(); ++k)
                    if (fnx::deltafold::row_folds(s.fold_res, (size_t) swap_rows[k])) fold_ok[k] = 1;
            }
            evac::SwapCount cnt;
            // Caps 0 means "this pass, all of it": the plan only reads, and what it costs a row is decided by the
            // row's own width, so a boundary cannot grow because a delta turned up.
            (void) lg.plan_swap(swap_rows.data(), widths.data(), swap_rows.size(), 0, 0ull, held.data(), nullptr,
                                &cnt, s.fold_on ? fold_ok.data() : nullptr);
            sp.carry_delta = cnt.delta;
            sp.carry_whole = cnt.whole;
            sp.carry_travels = (size_t) cnt.travels();
            sp.carry_plain = (size_t) cnt.plain();
            sp.carry_no_line = cnt.no_ledger;
            sp.carry_no_payload = cnt.no_payload;
            sp.carry_not_worth = cnt.not_worth;
            sp.carry_unnamed = cnt.unnamed_base;
            sp.carry_not_held = cnt.not_held;
            sp.carry_mismatch = cnt.mismatch;
            sp.carry_landing = (size_t) cnt.landing;
            // Both figures of the self-check now come out of the place the decision is made, so a CPU test can
            // drive the same code the tier runs: fold_unmatched is the contradiction (folded yet planned whole, or
            // planned delta yet folded by nobody), fold_veto is the honest reason a row with a line still travelled
            // whole. The old loop asked only one direction and asked it after the fact.
            sp.carry_fold_unmatched = cnt.fold_unmatched;
            sp.carry_fold_veto = cnt.fold_veto;
        }
    }

    // the run tables: the tier runs what take says, the cards run everything else
    std::vector<int> ht((size_t) NL * NEXP), hc((size_t) NL * NEXP);
    for (size_t i = 0; i < s.take.size(); ++i) ht[i] = s.take[i], hc[i] = s.take[i] ? 0 : 1;
    DevGuard on_tier(s.dev);   // every way out of plan(), this function's last line included, gives the device back
    if (!on_tier.ok) return false;
    bool bad = cudaMemcpy(s.run_tier, ht.data(), ht.size() * sizeof(int), cudaMemcpyHostToDevice) != cudaSuccess;
    std::memcpy(s.run_host, hc.data(), hc.size() * sizeof(int));
    for (int par = 0; par < s.npipe && !bad; ++par)
        for (int t = 0; t < NCARD && !bad; ++t) {
            const CardW& cw = m.cards[(size_t) t];
            for (int q = 0; q < 2; ++q) std::memset(s.hep[t][q][par], 0, (size_t) NL * NEXP * sizeof(char*));
            for (int l = 0; l < NL; ++l) {
                // A layer whose bytes land in more than one slot owns the same table in each of them: a fill writes
                // all of them from one copy run, and the GEMM picks the table by the layer, so every slot of the run
                // has to answer. With one slot per layer this is exactly the l % npipe test it always was.
                if (!s.ltake[l] || !pfreg::holds(s.reg[l], par)) continue;
                const int p = cw.ec.pool_of[l];
                const size_t gs = cw.ec.dn_off[p];
                size_t pre = 0;
                for (int u = 0; u < t; ++u) {
                    const CardW& ow = m.cards[(size_t) u];
                    pre += ow.ec.slot_bytes[ow.ec.pool_of[l]];
                }
                for (int e = 0; e < NEXP; ++e) {
                    const size_t i = (size_t) l * NEXP + e;
                    if (!s.take[i]) continue;
                    // FNX_PF_DELTA_FOLD: a row that arrives as a base plus a difference names the base the tier is
                    // already holding, and its own bytes never enter a slot this pass. One different address in the
                    // same table: the GEMMs below read it with the strides they have always used.
                    // row_folds(), not the vector: with the switch off fold_setup() never sized it, and asking a
                    // NL * NEXP row question of an empty answer is how this pass died (delta_fold.hpp:114).
                    const long long fat = fnx::deltafold::row_folds(s.fold_res, i)
                                              ? s.fold_at[i * (size_t) NCARD + (size_t) t] : (long long) -1;
                    if (fat >= 0) {
                        s.hep[t][0][par][i] = s.fold_store + fat;
                        s.hep[t][1][par][i] = s.fold_store + fat + gs;
                        continue;
                    }
                    char* at = s.off[i] < 0 ? lc.arena + lc.at[i] : reg_addr(s, l) + s.off[i];
                    s.hep[t][0][par][i] = at + pre;
                    s.hep[t][1][par][i] = at + pre + gs;
                }
            }
            for (int q = 0; q < 2 && !bad; ++q)
                if (cudaMemcpy(s.ep[t][q][par], s.hep[t][q][par], (size_t) NL * NEXP * sizeof(char*), cudaMemcpyHostToDevice) != cudaSuccess)
                    bad = true;
        }
    if (bad) {
        std::fprintf(stderr, "fnx: l2pf: off: the pass's tables would not upload\n");
        s.ok = false;
        return false;
    }

    // the streamed experts of each layer, as the copies that fill its slot
    int unfilled = 0;
    for (int l = 0; l < NL; ++l) {
        if (!s.ltake[l]) continue;
        std::vector<Piece>& pv = s.pieces[(size_t) l];
        for (int e = 0; e < NEXP; ++e) {
            const size_t i = (size_t) l * NEXP + e;
            if (!s.take[i] || s.off[i] < 0) continue;
            // FNX_PF_DELTA_FOLD: the base is already on the card, so this row has no copy left to make - only the
            // coefficients, which travel in the table above and cost a pass a few kilobytes.
            if (fnx::deltafold::row_folds(s.fold_res, i)) continue;
            for (int t = 0; t < NCARD; ++t) {
                const CardW& cw = m.cards[(size_t) t];
                const int p = cw.ec.pool_of[l];
                const size_t gs = cw.ec.dn_off[p], ds = cw.ec.slot_bytes[p] - gs;
                size_t pre = 0;
                for (int u = 0; u < t; ++u) {
                    const CardW& ow = m.cards[(size_t) u];
                    pre += ow.ec.slot_bytes[ow.ec.pool_of[l]];
                }
                char* dst = reg_addr(s, l) + s.off[i] + pre;
                const char* gu = i < cw.cpu_host_gu.size() ? cw.cpu_host_gu[i] : nullptr;
                const char* dn = i < cw.cpu_host_dn.size() ? cw.cpu_host_dn[i] : nullptr;
                if (gu && dn) {
                    if (dn == gu + gs) pv.push_back({gu, dst, gs + ds});   // one block [gate|up | down], as model.cpp wrote it
                    else {
                        pv.push_back({gu, dst, gs});
                        pv.push_back({dn, dst + gs, ds});
                    }
                    continue;
                }
                // FNX_ZERO_BOOT: no page-locked pair, because the loader made none. The bytes come out of the model's
                // own mapping instead, cut when the slot is filled. The geometry has to say exactly this card's row --
                // the same test the take above was made on -- or the two halves would land in wrong places, so a
                // layer whose strides do not match keeps its experts on the cards (unfilled, and the pass stays there).
                const ColdPool* cp = ((size_t) l < cw.cold_pool.size()) ? cw.cold_pool[(size_t) l].get() : nullptr;
                if (!cp || !cp->pool || !cp->geo.ok || cp->geo.nexp <= e || cp->geo.gs != gs ||
                    cp->geo.gs + cp->geo.ds != gs + ds) { ++unfilled; continue; }
                // The card travels with the piece. A bank row is one pread shared by both cards and the gather cuts
                // one card's slice out of it, so a piece that leaves `card` at its -1 cannot be asked at all:
                // Step 4c's first build did exactly that, and src/l4_bank.hpp::fill_into() sent every one of
                // run/20261223-160836's s4pon 49,016 streamed rows back with an uncounted false, so the pass printed
                // "l4fill: prefill: 0 row(s) ... GGUF answered 0" while the file walk did all the work.
                //
                // Step 8z B-1c: the pool travels with it for the same reason. The row a pool holds is this card's
                // slice at this layer, cut by this same geometry -- the test just above is what guarantees
                // `cp->geo.gs + cp->geo.ds == gs + ds`, which is exactly this piece's length and exactly the width
                // l3_pool fixed at its first build, so a pool row is byte-for-byte the bytes this copy wants. A
                // delta-fold row never reaches here at all (the row_folds() test above skips it), so what the pool can
                // answer is only ever the original file's bytes: the same bytes a fold was computed against.
                pv.push_back({nullptr, dst, gs + ds, e, &cp->geo, t, cp->pool.get()});
            }
        }
    }
    // take means a copy: if one streamed expert lost its page-locked pair between the take and here, its table entry
    // would point at bytes nobody wrote, so the pass stays on the cards instead (nothing has run yet to lose).
    if (unfilled) {
        std::fprintf(stderr, "fnx: l2pf: off: %d streamed experts have no page-locked copy\n", unfilled);
        return false;
    }

    // A fill may not land in a slot an earlier layer is still reading, and the wait that says so only counts once
    // that layer's step has recorded it. prev_reader names the deepest of them per layer, counting only layers that
    // put bytes in a slot themselves; with one slot per layer it is always l - npipe or none, so a pass of this run's
    // old shape is never held back by a check it did not have.
    {
        bool wr[NL] = {};
        for (int l = 0; l < NL; ++l) wr[l] = !s.pieces[(size_t) l].empty();
        for (int l = 0; l < NL; ++l) s.reg_prev[l] = pfreg::prev_reader(NL, s.reg, wr, l);
    }

    s.pass = true;
    c.taken = s.taken;
    c.n_arena = s.n_arena;
    c.n_stream = s.n_stream;
    c.stream_bytes = s.stream_bytes;
    c.slot_bytes = s.slot_bytes;
    c.xin_bytes = s.xin_bytes;
    c.stream = s.stream;
    c.ring = s.ring;
    ++c.passes;
    if (env_flag("FNX_PF_TIMING")) {
        if (!evac::pf_delta_swap())
            std::fprintf(stderr,
                         "fnx: l2pf: pass %d of %d rows x %d chunks: %d experts to card %d (%d resident, "
                         "%d streamed %zu MiB into %zu MiB x%d, ring %d)\n",
                         c.passes, rows, nk, s.taken, s.dev, s.n_arena, s.n_stream, s.stream_bytes >> 20,
                         s.slot_bytes >> 20, s.npipe, s.ring);
        else
            std::fprintf(stderr,
                         "fnx: l2pf: pass %d of %d rows x %d chunks: %d experts to card %d (%d resident, "
                         "%d streamed %zu MiB into %zu MiB x%d, ring %d, swap %d delta / %d whole for %zu of "
                         "%zu MiB: no_line %d no_payload %d not_smaller %d base_unnamed %d base_not_held %d "
                         "base_mismatch %d landing %zu MiB fold_unmatched %d fold_declined %d)\n",
                         c.passes, rows, nk, s.taken, s.dev, s.n_arena, s.n_stream, s.stream_bytes >> 20,
                         s.slot_bytes >> 20, s.npipe, s.ring, sp.carry_delta, sp.carry_whole, sp.carry_travels >> 20,
                         sp.carry_plain >> 20, sp.carry_no_line, sp.carry_no_payload, sp.carry_not_worth, sp.carry_unnamed,
                         sp.carry_not_held, sp.carry_mismatch, sp.carry_landing >> 20, sp.carry_fold_unmatched,
                         sp.carry_fold_veto);
        // ... and, only for a run that is folding, what the fold itself did. Said after the line above rather than
        // inside it, so the line a run before Step 3 would have printed is still printed one byte at a time.
        if (s.fold_on) {
            const int* w = fp.fold_why;
            std::fprintf(stderr,
                         "fnx: l2pf: fold: %d of %d streamed rows arrive as a base plus a difference (%zu MiB of"
                         " bases this pass, %zu MiB of vectors, %d new, %d marked not-a-number): no_entry %d tag %d"
                         " rank_over %d no_basis %d basis_over %d store_over %d width %d no_mirror %d digest %d"
                         " overflows %d marked %d not_worth %d: %d low-rank plus %d masked and %d bit-plane"
                         " differences\n",
                         fp.fold_delta, s.n_stream, fp.fold_base_bytes >> 20, s.fold_basis_used >> 20, fp.fold_basis_up,
                         fp.fold_marked, w[1], w[2], w[3], w[4], w[5], w[6], w[7], w[8], w[9], w[10], w[11], w[12],
                         fp.fold_lr, fp.fold_ch, fp.fold_pl);
        }
    }
    return true;
}

// The runs of consecutive streamed ROWS one layer's pieces name, handed to `fn` as (first expert, how many rows).
// Pieces come one per card, so a row is NCARD pieces and the count below is in rows: a bank answers a row once, and
// the read-ahead and the hand-back that follow it are one advise per bank file for the whole run. The card and its
// geometry do not matter here -- the file road's own drain (l2_pf.cu:2289) walks the same list by mapping, because
// its spans are ranges inside one card's mapping -- but a bank's span is the row's, shared by every card, so this
// walk keeps only what a bank cares about: experts in a row. A piece with no geometry is a page-locked
// original: it names no bytes of the file, so it is not part of a run and worth no advise.
template <typename Fn>
static void for_each_streamed_row_run(const std::vector<Piece>& v, const Fn& fn) {
    size_t k = 0;
    while (k < v.size()) {
        if (!v[k].geo) {
            ++k;
            continue;
        }
        const long long first = v[k].expert;
        long long last = first;
        for (;;) {
            while (k < v.size() && v[k].geo && v[k].expert == last) ++k;   // this row's other cards
            if (k < v.size() && v[k].geo && v[k].expert == last + 1) {
                last = v[k].expert;
                continue;
            }
            break;
        }
        fn(first, (int) (last - first + 1));
    }
}

// The spans a bank has promised for layer q, advised once per bank rather than once per row (Step 4f). The blocking
// walk below and the non-blocking hint FNX_ZB_LOOKAHEAD sends one layer ahead both start here, so the promise is one
// implementation: an fadvise is already asynchronous, so advising is a request, never a wait.
static void advise_bank_row_runs(int q, const std::vector<Piece>& v) {
    // Step 4f: the rows a bank has promised come in as spans, once per bank, before the fan-out. The prewarm used to
    // advise one row at a time from inside the fan-out, and a row of this model costs 1.26 ms of advise alone
    // (logs/tmp/s4j_io_bench.txt: 512 rows, 646 ms) -- run/20261223-210851's +4,553 ms of prewarm is that bill. The
    // same bytes advised as the runs they actually are costs one call per bank file, because a bank packs its rows
    // back to back: 11 calls for the 512 rows of layer 47 instead of 512.
    if (fnx::l4bank::pf_on() && fnx::l4bank::layer_has_banks(q))
        for_each_streamed_row_run(v, [&](long long first, int cnt) {
            (void) fnx::l4bank::warm_run(q, first, cnt);
        });
}

// The runs of consecutive experts a layer's pieces fold into, kept next to the geometries that answer them. One
// list per geometry, in the order the plan built it, so a run of consecutive experts is consecutive in the file
// too: a cluster may not straddle two mappings, because the same expert number in the next card's mapping is a
// different range of bytes. A piece with no geometry names no bytes of the file and is not part of any run.
struct WarmLists {
    struct PerGeo {
        const fnx::expert_fill::RowGeo* geo;
        std::vector<long long> exps;
    };
    std::vector<PerGeo> by;
    std::vector<fnx::seat::WarmRun> runs;
};

static void build_warm_runs(int q, const std::vector<Piece>& v, WarmLists& w) {
    for (const Piece& pc : v) {
        if (!pc.geo) continue;
        std::size_t g = 0;
        for (; g < w.by.size(); ++g)
            if (w.by[g].geo == pc.geo) break;
        if (g == w.by.size()) w.by.push_back({pc.geo, std::vector<long long>()});
        w.by[g].exps.push_back((long long) pc.expert);
    }
    for (std::size_t g = 0; g < w.by.size(); ++g)
        fnx::seat::warm_runs((int) g, w.by[g].exps, [&](long long e) { return !fnx::l4bank::pf_decided_bank(q, e); },
                             w.runs);
}

// The read-ahead one layer's file rows get: a bank's promised rows advised as the runs they actually are (Step 4f),
// then the model's own mapping touched ahead of the copies that will read it. fill_slot() calls this for its own
// layer. FNX_ZB_LOOKAHEAD asks the layer after that as a hint instead -- hint_streamed_rows() below -- because
// run/20261227-124508 measured the same walk run one layer early, paid inside a fill, at +27.6 s of prompt path.
//
// With FNX_ZB_CLUSTER_MIN_ROWS off this is the walk it always was: piece by piece, one narrow span per row, one item
// per row for the fan-out to spread. With it on, the rows are grouped by the geometry that answers them -- a cluster
// may not straddle two mappings, because the same expert number in the next card's mapping is a different range of
// bytes -- and ONLY a part that cluster_hull_fits() accepts is read as one wide span. Every other row stays in the
// piece-by-piece walk in the piece order, because that ordering is what keeps a thread's request stream contiguous
// (run/20261227-211500 and logs/tmp/s8a_walk_bench.txt put the numbers on that inside the walk below). A part the
// geometry refuses is walked row by row and asked for NOTHING wider: the hull it would read ahead names a quarter
// more bytes than the walk walks, and shares one drive with it. The pages are the same pages either way, the
// decisions are the same decisions in the same order, and nothing is written.
static void warm_streamed_rows(int q, const std::vector<Piece>& v) {
    advise_bank_row_runs(q, v);
    const int cluster_min = fnx::seat::zb_cluster_min_rows();
    // The parts of this layer's rows that a geometry will read as ONE wide span, with the mapping that answers them
    // attached. Empty with the knob off, and empty on any model whose hulls cluster_hull_fits() turns down -- which
    // is every layer of the shipping mother at a part of total/threads rows -- 128 rows of one mapping: the hull is
    // 1.4020 times the bytes such a part walks at layer 0, 1.3602 at layer 2, 1.3602 - 1.5997 across the 48 layers
    // (logs/tmp/s8a_hull_k.json). Empty means the walk below is the walk the knob off walks, ranges and
    // thread count included.
    struct WideSpan {
        const fnx::expert_fill::RowGeo* geo = nullptr;
        long long first = 0, last = 0;
    };
    std::vector<WideSpan> wide;
    if (cluster_min > 0) {
        // A cluster may not straddle two mappings -- the same expert number in the next card's mapping is a different
        // range of bytes -- so the rows are grouped by the geometry that answers them first, and each run cut into
        // parts so the fan-out has one sequential request per worker again (split_warm_runs(): run/20261227-164227
        // measured the collapse it repairs at 13,431.0 ms -> 49,126.7 ms, and zb_cluster_fill_test case 7 walks it).
        WarmLists w;
        build_warm_runs(q, v, w);
        std::vector<fnx::seat::WarmRun> parts;
        fnx::seat::split_warm_runs(w.runs, fnx::seat::cut_threads(), cluster_min, parts);
        std::vector<int> pick;
        fnx::seat::wide_warm_parts(parts, cluster_min,
                                   [&](int owner, long long first, int count) {
                                       return fnx::expert_fill::cluster_hull_fits(*w.by[(size_t) owner].geo, first,
                                                                                 first + count);
                                   },
                                   pick);
        for (const int i : pick) {
            const fnx::seat::WarmRun& r = parts[(size_t) i];
            wide.push_back(WideSpan{w.by[(size_t) r.owner].geo, r.first, r.first + r.count});
        }
        // One wide fetch per dense part, ahead of the rows around them. A refused part asks for nothing wider:
        // MADV_WILLNEED over such a hull names 1.2847 - 1.3203 times the bytes the row walk names (the 48-layer mean
        // at k = 3 and k = 4) and shares one drive and one page cache with it, which run/20261227-182945 measured at
        // +4,806.9 ms of this counter and +5,202.8 ms of the request's wall clock.
        fnx::seat::fan_out((int) wide.size(), fnx::seat::cut_threads(), [&](int a, int b) {
            for (int i = a; i < b; ++i)
                (void) fnx::expert_fill::touch_cluster(*wide[(size_t) i].geo, wide[(size_t) i].first,
                                                       wide[(size_t) i].last);
        });
    }
    // Every row a wide span above did not name, warmed one piece at a time in the order the plan built the list: the
    // walk this function had before Step 8a, and with the knob off the only walk it has.
    //
    // Why the ordering is the thing here, and not the bytes -- run/20261227-211500. Over the same 48.82 GiB at boot
    // this counter answered 13,652.1 ms with FNX_ZB_CLUSTER_MIN_ROWS off and 16,793.3 ms with it on, and inside the
    // served 1,794-token request 8,191.4 ms against 17,742.9 ms: that request's whole +9,059.2 ms of prompt_ms,
    // while its "slot rows cut and copied" moved 824.6 ms the OTHER way. FNX_ZB_LOOKAHEAD was shut in that arm, and
    // the fill reads FNX_ZB_CUT_PARALLEL nowhere inside this counter (l2_pf.cu:2342 is its only reading of it), so
    // the grouping is what cost those seconds -- and it costs them by MOVING THE RANGES, not the pages. fan_out()
    // splits ITEMS: piece by piece, one thread's successive touches are a row's card slices back to back -- card 0's
    // half of expert e, then card 1's half of the SAME expert, which ends where expert e+1's first half begins -- so
    // every matrix gets one contiguous sweep and each fault maps a neighbour page the next touch wants. Grouped by
    // geometry, a thread owns total/threads consecutive experts of ONE half and jumps src_mat_gu - half bytes
    // between its spans, and the bytes it skipped belong to another thread's range. Measured on the desk, that
    // ordering alone: the mother's own row numbers, one file on the same ntfs3 volume, the same eight threads, the
    // engine's own touch_row() and cluster_hull_fits(), every page handed back before every pass -- 3,977.8 MiB/s
    // contiguous against 3,312.6 MiB/s grouped (1.20x), with the fault pair 19,262 minor + 71 major becoming 27,027
    // + 735 because a fault around a strided reference maps fewer pages the walk wants (logs/tmp/s8a_walk_bench.cpp).
    fnx::seat::fan_out((int) v.size(), fnx::seat::cut_threads(), [&](int a, int b) {
        for (int i = a; i < b; ++i) {
            const Piece& pc = v[(size_t) i];
            // Step 4c: a row a bank has already promised to answer is not worth warming out of the model's
            // mapping, because the pages this brings in are the same RAM the model's own tables live in and nobody
            // re-reads them. Step 4e keeps the skip and takes the read-ahead anyway -- from the bank's own span
            // this time, in this same fan-out: run/20261223-200751 streamed 2,577 MiB of bank rows at 185 MiB/s
            // because the rows it skipped arrived cold and one at a time, and the drive never saw a second request
            // while the first was still in. Step 4f keeps the skip and moves the read-ahead out of here: the
            // bank's spans are advised once per bank above, and this fan-out is left to the model's own mapping,
            // which is the only thing it can warm. The promise counts only once an ask has made it, so a first
            // pass warms every row exactly as it did before Step 4c.
            if (!pc.geo) continue;
            if (fnx::l4bank::pf_decided_bank(q, pc.expert)) continue;   // warmed as a span, above
            // A row the wide fan-out above already read stays out of this walk: same pages, and touching them twice
            // costs the bandwidth the copies behind are asking for.
            bool warmed_wide = false;
            for (const WideSpan& ws : wide)
                if (pc.geo == ws.geo && (long long) pc.expert >= ws.first && (long long) pc.expert < ws.last) {
                    warmed_wide = true;
                    break;
                }
            if (warmed_wide) continue;
            (void) fnx::expert_fill::touch_row(*pc.geo, (long long) pc.expert);
        }
    });
}

// FNX_ZB_LOOKAHEAD's read-ahead, run the way a read-ahead was always meant to run: the same runs
// warm_streamed_rows() groups, handed to the kernel as hints instead of walked. hint_cluster_if_dense() names a
// dense range with madvise(MADV_WILLNEED), which starts the fetch and returns without faulting one page, so a cold
// next layer costs a handful of calls now rather than a walk the copies have to wait behind. Nothing here is split
// across threads: one wide hint per dense run is already cheaper than the walk it replaces (run/20261227-164227:
// 3.1 ms / 47 calls for 47.78 GiB named), and a hint never waits, so there is no latency for threads to hide.
// What it replaced was: run/20261227-124508 warmed these same rows through the blocking path from inside
// fill_slot() and answered 41,637.4 ms in 47 calls for the 47.78 GiB it named -- 1.15 GiB/s, the speed cold pages
// arrive at here -- and the wall clock took all of it: "warm: the prompt path" went 27,769.6 ms -> 55,366.0 ms
// while the phases outside the fills moved by at most 1.5 s.
//
// What run/20261227-182945 added: the hint may not keep a refused hull either. Asking for it cost the pass that
// RECEIVES the pages, not the pass that asks -- the counter reads 3.2 ms because asking is a syscall, while the
// fetch it started slowed the next layer's own prewarm by +3,610.7 ms (the long pass went 14,353.2 ms with this
// knob shut and the same walk on, to 17,963.9 ms with it open) and the served prompt by +3,244.7 ms (28,774.2 ms
// -> 32,018.9 ms). So only a hull inside cluster_hull_fits()'s 5/4 door is asked for; a refused run
// asks for nothing at all, and the layer's own prewarm walks its rows when it arrives (row-unit hints are not the
// substitute either: 24,320 streamed rows x 3 spans is 72,960 madvise calls for ONE layer's read-ahead, 3.11 s of
// syscalls per pass at the measured floor of 0.906 us each -- logs/tmp/s8a_madvise_bench.txt, and that floor was
// measured with every page already resident, so the fetch would be priced on top of it). A bank's promised rows
// are still advised above, dense by construction and one call per bank file.
//
// A hint promises nothing: pages that did not arrive in time are walked by the layer's own prewarm exactly as
// before, and pages that did make it are cache hits when the copies ask. Nothing is allocated and no stream is
// named. On a two-card fp16-sliced mother no next-layer hull is dense, so the knob lands where OFF is and asks
// the drive for no extra byte; where consecutive experts really do sit end to end (single-card geometries, and
// the .bank128 clusters this engine packs itself) the dense door opens and the read-ahead pays.
static void hint_streamed_rows(int q, const std::vector<Piece>& v) {
    advise_bank_row_runs(q, v);   // already a request, never a wait
    WarmLists w;
    build_warm_runs(q, v, w);
    for (const fnx::seat::WarmRun& r : w.runs) {
        const fnx::expert_fill::RowGeo& fg = *w.by[(size_t) r.owner].geo;
        // One wide fetch for a dense hull, and NOTHING for a refused one: the gaps a refused hull names are
        // exactly the bytes run/20261227-182945 measured at +8,813.5 ms of the receiving layer's prewarm.
        (void) fnx::expert_fill::hint_cluster_if_dense(fg, r.first, r.first + r.count);
    }
}

// One slot fill: layer q's streamed experts into the run of slots it owns, then the events that close them. The
// ordering is the reason this path is exact at all, so it lives in one place however many fills a pass has queued:
//   wait ev_layer of every slot it owns (s5 read those slots out) -> copies on sc -> record ev_fill of every slot it
// owns (step's GEMM waits for it on s5). Both streams are non-blocking, so without those events the copy and the GEMM
// race, and the card's fp16 range check reports what it finds as `prefill: ring error 2`. A layer that owns one slot
// - every layer, with FNX_ZERO_BOOT off - waits and marks the same one event on the same slot q % npipe as before.
static bool fill_slot(int q) {
    S& s = g();
    const int rb = s.reg[q].base, rn = s.reg[q].nreg;
    tpopt::WaitGuard guard("the expert tier's slot fills");
    DevGuard on_tier(s.dev);
    if (!on_tier.ok) {
        s.pass = false;
        s.why = "cudaSetDevice on the tier failed in a slot fill";
        std::fprintf(stderr, "fnx: l2pf: off: %s\n", s.why.c_str());
        return false;
    }
    // the slots are free once the layer that used them last has read them; an event nothing recorded is no wait at all
    for (int u = 0; u < rn; ++u)
        if (s.ev_layer[rb + u]) cudaStreamWaitEvent(s.sc, s.ev_layer[rb + u], 0);
    // FNX_L2_PF_TIMING: after the wait, so the span says what the copies themselves cost and not how long the tier
    // spent queueing for the layer before it to finish reading the slot out
    if (s.timing && s.tm_f0[q]) cudaEventRecord(s.tm_f0[q], s.sc);
    bool undelivered = false;
    // FNX_ZERO_BOOT: a piece with no page-locked original is cut out of the model's own mapping when its slot is
    // filled, into a line of the scratch ring. A line may not be rewritten while the copies that read it are still
    // running, so each line is closed by an event on sc and the wait for a reused line sits on that event - never on
    // the whole stream, which would hold up everything queued behind it. The ring is the entire page-locked footprint
    // this adds: ZB_SCRATCH_RING lines of ZB_SCRATCH_ROWS rows, whatever the layer streams and however many rows of
    // the cold pool it streams them from.
    char* zb_line = nullptr;
    size_t zb_used = 0;
    const size_t zb_cap = (size_t) ZB_SCRATCH_ROWS * s.zb_maxrow;
    // the line in hand is spoken for: mark the copies that read it, then step to the next one. Marking even when this
    // fill is going off is what keeps the ring honest - the event then covers every copy actually issued from it.
    auto zb_finish = [&]() {
        if (!zb_used) return;
        if (cudaEventRecord(s.zb_ev[s.zb_next], s.sc) != cudaSuccess) {
            s.pass = false;
            s.why = "a scratch line would not mark itself read";
            std::fprintf(stderr, "fnx: l2pf: off: %s\n", s.why.c_str());
            undelivered = true;
        }
        zb_line = nullptr;
        zb_used = 0;
        s.zb_next = (s.zb_next + 1) % ZB_SCRATCH_RING;
    };
    // len bytes of a line the CPU may write right now: null once the fill is off. The line is opened the first time
    // a pass really streams a file row, so a run that never does pays no page-locked memory and no event at all.
    auto zb_room = [&](size_t len) -> char* {
        if (zb_line && zb_used + len <= zb_cap) return zb_line + zb_used;
        if (zb_line) zb_finish();
        if (undelivered) return nullptr;
        char*& line = s.zb_scr[s.zb_next];
        if (!line) {
            const bool made = cudaHostAlloc((void**) &line, zb_cap, cudaHostAllocDefault) == cudaSuccess &&
                              cudaEventCreate(&s.zb_ev[s.zb_next]) == cudaSuccess;
            if (!made) {
                if (!s.zb_ev[s.zb_next]) line = nullptr;   // zb_free takes a half-open line back down with it
                s.pass = false;
                s.why = "the scratch ring could not be opened";
                std::fprintf(stderr, "fnx: l2pf: off: %s\n", s.why.c_str());
                zb_free(s);
                (void) cudaGetLastError();   // the tier stopped streaming on purpose; nothing left for hc read to sign
                return nullptr;
            }
        } else if (cudaEventSynchronize(s.zb_ev[s.zb_next]) != cudaSuccess) {
            s.pass = false;
            s.why = "a reused scratch line would not wait for its copies";
            std::fprintf(stderr, "fnx: l2pf: off: %s\n", s.why.c_str());
            return nullptr;
        }
        zb_line = line;
        return zb_line;
    };
    // The pages this fill is about to read, brought in by several threads at once. A streamed piece is a strided read
    // of the model's own mapping, and one thread doing them in order measured 0.38 GiB/s of a 6.4 GB/s device on this
    // very file (448 KiB reads 2.1 MiB apart: 1.37 GiB/s across four threads, 1.90 across eight). The copy loop below
    // is untouched -- same pieces, same order, same stream -- so the ring and its events keep exactly the semantics
    // they had; only the pages arrive before the copy that reads them asks for them. A boot with page-locked originals
    // has no geo pieces, and this whole block is behind that switch.
    const std::vector<Piece>& qv = s.pieces[(size_t) q];
    unsigned long long geo_bytes = 0;
    bool any_geo = false;
    for (const Piece& pc : qv)
        if (pc.geo) {
            any_geo = true;
            geo_bytes += (unsigned long long) pc.len;
        }
    // Step 8z B-1c: ask the pool before the platter. A zero boot streams its slot rows out of the model's mapping
    // because it made no page-locked originals, and B-1b taught the PROMPT pass to look at the cold pools first --
    // the tier's own fill was never taught, so it kept walking every row regardless. run/2026-12-31's
    // logs/tmp/s8z_b1bd1_bench.log is the proof, with B-1b already shipped: "l2pf: slot rows prewarmed from the
    // file 18.57 GiB" per pass (92.86 GiB / 7,191.8 ms on a cold long-A, 111.43 GiB on long-B) against the same
    // line printing "prompt found 0 of 0 rows already here" while these pools held 16,088 ready rows. A row the
    // pool already holds is copied at memory speed; the same row out of a cold mapping arrives at 1.37 GiB/s across
    // four threads (the measurements at the top of this function) -- and it arrives while the copy engine waits.
    //
    // The look is ready_mask(), which takes NO reference: pinning every READY row of a layer would pin the pool's
    // whole bound (l3_pool.hpp's ready_mask comment), the decode's own asks would find every row held, and a decode
    // sharing this pool would start answering zeros. What the mask says is only ever "do not prewarm this one"; the
    // bytes themselves are claimed later, one at a time, by copy_if_ready() -- which re-looks, pins for the copy
    // alone, and gives the row back with keep=true. A row that leaves the pool in between loses a hint, nothing more:
    // the cut below falls through to fill_row() and reads the row out of the file, which is exactly what it did
    // before this knob existed.
    //
    // The door is FNX_ZB_PF_DIRECT, the same switch the prompt pass retreats behind: at 0 both roads go back to
    // walking every row, and a classic run (FNX_ZERO_BOOT unset) has no geo pieces, so it never comes near here.
    const bool tier_pool = fnx::zero_boot() && any_geo && fnx::seat::zb_pf_direct();
    // Step 8z M3 column 2 (FNX_ZB_PF_SEED), the tier's half: a piece the bank or the FILE answered below is a row
    // this card's cold pool may want for the decode, and the bytes are in `room` at the moment the copy is made --
    // so one memcpy plants it, with no second file read and no eviction (l3_pool.hpp's seed_if_room takes a free
    // frame or one more chunk inside the bound, and refuses rather than evict). One knob covers both doors this
    // column opens -- prefill.cu:2131 (the short bypass's card-side cut) and :2856 below (the long stream) -- and
    // FNX_ZB_PF_SEED=0 closes both, which leaves M2 exactly as the v3 A/B measured it.
    const bool fill_seed = tier_pool && fnx::seat::zb_pf_seed();
    std::vector<unsigned char> pool_hit;   // one byte per piece of this layer: this slice's row is in its pool now
    std::vector<Piece> need;               // the pieces that still have to walk the model's mapping
    // What the FILE has to answer for this layer, and nothing else. On the pool road a READY row never touches the
    // mapping, so the honest ruler starts at zero and only the misses below are added to it: seeding it with
    // geo_bytes priced every hit a second time and left the prewarm line reading 33.70 GiB in 218.7 ms (154 GiB/s,
    // which no platter of this machine's gives) next to a fill that took 3.45 GiB out of page-locked RAM
    // (logs/tmp/s8z_b1c_systest.log:81/:82). Off the road -- FNX_ZB_PF_DIRECT=0, or a classic boot with no pool to
    // ask -- the ruler is what it always was: every streamed row of this layer.
    unsigned long long file_bytes = tier_pool ? 0ULL : geo_bytes;
    if (tier_pool) {
        pool_hit.assign(qv.size(), 0);
        need.reserve(qv.size());
        // Every 0 the mask answers is a look at this pool that the pool refused, and the cut below never asks
        // peek() for it -- so the refusal is reported here, on the pool that was asked, or the `found N of M` line
        // reads as a perfect hit rate (l3_pool.hpp::note_mask_misses). A layer's pieces carry one pool per card,
        // so the two cards' refusals stay on their own pools instead of landing on whichever one came first.
        std::vector<std::pair<fnx::l3::Pool*, unsigned long long>> mask_miss;
        for (std::size_t k = 0; k < qv.size(); ++k) {
            const Piece& pc = qv[k];
            if (!pc.geo) continue;   // a page-locked original names no bytes of the file, and no pool row
            unsigned char here = 0;
            const int one = pc.expert;
            if (pc.pool) (void) pc.pool->ready_mask(&one, &here, 1);
            pool_hit[k] = here;
            if (!here) {
                need.push_back(pc);
                file_bytes += (unsigned long long) pc.len;
                if (pc.pool) {
                    bool seen = false;
                    for (auto& m : mask_miss)
                        if (m.first == pc.pool) { ++m.second; seen = true; break; }
                    if (!seen) mask_miss.push_back({pc.pool, 1ULL});
                }
            }
        }
        for (const auto& m : mask_miss) m.first->note_mask_misses(m.second);
    }
    // What the pool answered, so the pass can say so. The fan-out below runs the same helper on several threads, so
    // the two tallies are relaxed counters: they exist for the ruler and for nothing that decides a byte. The time
    // is whole microseconds because C++17's std::atomic has no fetch_add for a double (nvcc says so, loudly), and a
    // microsecond is far finer than anything the ruler prints.
    std::atomic<unsigned long long> pool_bytes{0}, pool_us{0};
    auto pool_fill = [&](const Piece& pc, char* room) -> bool {
        if (!pc.pool || !room) return false;
        const double t0 = fnx::load_trace_on() ? fnx::load_ms() : 0.0;
        if (!pc.pool->copy_if_ready(pc.expert, room, pc.len)) return false;
        pool_bytes.fetch_add((unsigned long long) pc.len, std::memory_order_relaxed);
        if (fnx::load_trace_on())
            pool_us.fetch_add((unsigned long long) ((fnx::load_ms() - t0) * 1000.0), std::memory_order_relaxed);
        return true;
    };
    double t_fill = 0.0;
    if (fnx::zero_boot()) {
        const double t_pre = fnx::load_trace_on() ? fnx::load_ms() : 0.0;
        // The whole read-ahead lives in warm_streamed_rows() now, because FNX_ZB_LOOKAHEAD asks for the same thing one
        // layer further on and two copies of these rules is one copy that can drift.
        const std::vector<Piece>& warm_in = tier_pool ? need : qv;
        if (file_bytes) warm_streamed_rows(q, warm_in);
        fnx::load_add("l2pf: slot rows prewarmed from the file", fnx::load_ms() - t_pre, (long long) file_bytes);
        t_fill = fnx::load_trace_on() ? fnx::load_ms() : 0.0;
    }
    // The cut and the copies, in windows of one ring's worth of rows. A window claims its lines first -- one
    // zb_room() per piece, in the very order the copies below issue them -- and then, with FNX_L4_PF_BANK open on a
    // layer the banks cover, reads that window's bank rows with several threads at once before any copy is issued.
    //
    // That ordering is what keeps the ring honest. The event that closes a line is recorded when the next line is
    // claimed (zb_room's own rule, l2_pf.cu:2072), and a window is exactly ZB_SCRATCH_RING lines of ZB_SCRATCH_ROWS
    // rows counted in card slices, so by the time a window claims a line back the copies that read it were all
    // issued -- the same guarantee the piece-by-piece walk had, with nothing else moved. The pieces, their order,
    // their destination and their stream are unchanged, so the ring and its events keep the semantics that make this
    // path exact; only the moment the bytes are read moves, and it moves earlier.
    //
    // Why it is worth moving: run/20261223-210851 streamed 2,577 MiB of bank rows in 12,762 ms, 200 MiB/s with one
    // pread in flight at a time, while the desk bench over the same eleven banks answers the same 1,300 MiB at
    // 373.8 MiB/s cold on four readers and 2,643.3 MiB/s warm on eight (logs/tmp/s4j_io_bench.txt). Step 4e made the
    // reads lock-free and sixteen-bucketed; this is the caller that finally asks for them. A layer the banks do not
    // cover at all -- 47 of this model's 48 -- pays one remembered byte for the answer and stays serial, and with
    // FNX_L4_PF_BANK shut this loop is the loop that ran before Step 4 existed.
    const std::vector<Piece>& pv = s.pieces[(size_t) q];
    const int np = (int) pv.size();
    const bool par_bank = any_geo && fnx::l4bank::pf_on() && fnx::l4bank::layer_has_banks(q);
    // One scratch line is one window. zb_room() closes the line in hand by recording its event at the moment the
    // NEXT line is claimed (l2_pf.cu:2072), and a window that claimed two lines would record that event before the
    // copies that read the first one had even been issued: the pass would then wait on an event that predates its
    // own copies and rewrite a line still under one. So a window claims one line and no more, and it ends on a ROW
    // boundary -- a row's NCARD slices are one pread, one line in the ledger, and never half a row.
    const int win = any_geo ? ZB_SCRATCH_ROWS * NCARD : (np > 0 ? np : 1);
    std::vector<char*> win_room;
    std::vector<unsigned char> win_banked;
    std::vector<unsigned char> win_grouped;
    std::vector<std::string> win_why;
    // FNX_ZB_CUT_PARALLEL: whether this window's row is already in the line, still waiting to be cut, or a row the
    // file could not answer. Off, the vector is never allocated and the copies below read the file exactly where they
    // always read it; on, the bytes arrive on another thread beforehand and the copy loop only reports.
    enum CutState { CUT_TODO = 0, CUT_DONE = 1, CUT_FAILED = 2 };
    const bool cut_par = any_geo && fnx::seat::zb_cut_parallel();
    std::vector<unsigned char> win_cut;
    bool stop = false;
    int base = 0;
    while (base < np && !stop) {
        const int n = (np - base) < win ? (np - base) : win;
        if (any_geo) win_room.assign((size_t) n, nullptr);
        if (par_bank) {
            win_banked.assign((size_t) n, 0);
            win_grouped.assign((size_t) n, 0);
            win_why.assign((size_t) n, std::string());
        }
        if (cut_par) win_cut.assign((size_t) n, (unsigned char) CUT_TODO);
        // ---- the lines, claimed a row at a time. A row is claimed only when every slice of it fits the line in
        // hand -- zb_room()'s own rule, read before the call, so the only claim that may close a line is the first
        // claim of a window: by then every copy that read the closing line has been issued. Whole rows are claimed
        // in a prefix; once the list stops describing whole rows (a shape plan() does not build, or the tail of it)
        // the rest of the window is claimed one piece at a time the way the walk always did, and the door below
        // asks for those slices singly.
        int claimed = 0;   // pieces of this window that own a line of the ring
        int whole_end = 0; // ... and where its leading whole rows end: the only part read on several threads
        bool one_by_one = false;
        while (claimed < n) {
            const Piece* rowp = &pv[(size_t) (base + claimed)];
            bool group = (claimed + NCARD <= n) && !one_by_one;
            std::size_t row_need = 0;
            if (group)
                for (int t = 0; t < NCARD; ++t) {
                    const Piece& pc = rowp[t];
                    if (!pc.geo) continue;   // a page-locked original names no bytes of the file
                    if (pc.card != t || pc.expert != rowp[0].expert) {
                        group = false;
                        break;
                    }
                    row_need += pc.len;
                }
            if (group) {
                if (row_need > 0 && claimed > 0 && zb_line && zb_used + row_need > zb_cap) break;   // line is full
                bool room_ok = true;
                for (int t = 0; t < NCARD; ++t) {
                    const Piece& pc = rowp[t];
                    if (!pc.geo) continue;
                    char* room = zb_room(pc.len);
                    if (!room) {
                        room_ok = false;
                        break;
                    }
                    win_room[(size_t) (claimed + t)] = room;
                    zb_used += pc.len;
                }
                claimed += NCARD;
                whole_end = claimed;
                if (!room_ok) break;   // the ring is off: the copies stop at the first piece with no line under it
                continue;
            }
            // the tail, or a row that is not its NCARD slices in order: the claim the piece-by-piece walk made
            one_by_one = true;
            const Piece& pc = rowp[0];
            if (pc.geo) {
                if (claimed > 0 && zb_line && zb_used + pc.len > zb_cap) break;
                char* room = zb_room(pc.len);
                if (!room) break;
                win_room[(size_t) claimed] = room;
                zb_used += pc.len;
            }
            ++claimed;
        }
        // The bank rows of this window, read off every lock: the bucket, one pread, and the gathers out of it. The
        // unit is a ROW, not a piece -- a row is one pread and one line in the ledger, and src/l4_bank.hpp counts
        // rows, so the threads have to be handed rows. A refusal comes back false and costs this loop only the
        // column it is counted in; which thread refused first is not a fact anyone reports, so a row's sentence
        // rides with its first piece and the copies below take the first sentence in piece order, as they always did.
        const int ngroup = whole_end / NCARD;
        if (par_bank && ngroup > 0)
            fnx::seat::fan_out(ngroup, fnx::seat::cut_threads(), [&](int a, int b) {
                for (int gi = a; gi < b; ++gi) {
                    const int k0 = gi * NCARD;
                    int cards[NCARD];
                    char* dsts[NCARD];
                    std::size_t needs[NCARD];
                    const int row_expert = pv[(size_t) (base + k0)].expert;
                    for (int t = 0; t < NCARD; ++t) {
                        const Piece& pc = pv[(size_t) (base + k0 + t)];
                        cards[t] = pc.card;
                        dsts[t] = win_room[(size_t) (k0 + t)];
                        needs[t] = pc.len;
                    }
                    for (int t = 0; t < NCARD; ++t) win_grouped[(size_t) (k0 + t)] = 1;
                    std::string bank_why;
                    if (fnx::l4bank::fill_pf_row_slices(q, row_expert, cards, dsts, needs, NCARD, bank_why)) {
                        for (int t = 0; t < NCARD; ++t) win_banked[(size_t) (k0 + t)] = 1;
                    } else {
                        win_why[(size_t) k0] = bank_why;
                    }
                }
            });
        // FNX_ZB_BANK_COOL: the bank's pages, handed back as soon as its rows are in the line instead of at the end of
        // the fill. cool_run() advises only the spans a ledger points at, so a row the model's own file answered costs
        // no syscall here. It rides on top of FNX_ZB_DRAIN's end-of-fill walk rather than instead of it, on purpose:
        // Run 22b is measuring whether reading .bank128 pushes the model's own GGUF pages out of the cache at all
        // (docs/step4_unified_bank_catalog_design.md:1534-1536), and to see that, one variable has to move alone.
        if (fnx::seat::zb_bank_cool() && par_bank)
            for_each_streamed_row_run(pv, [&](long long first, int cnt) {
                (void) fnx::l4bank::cool_run(q, first, cnt);
            });
        // FNX_ZB_CUT_PARALLEL: the rows this window is about to copy, cut out of the model's mapping by several threads
        // at once. The unit is still a ROW -- a row's NCARD slices are one claim, one line in the ledger and one ask of
        // the bank door -- so the accounting stays a row count and no card's question reaches the door out of order.
        // A slice the bank already answered is skipped: its bytes are in the line. The claim, the ring's events and the
        // stream stay on this thread; a body here writes page-locked memory and answers by return value, which is all
        // fan_out() asks of one. Nothing is enqueued, so the order of the copies below is the order it always was.
        const int ncut = cut_par ? whole_end / NCARD : 0;
        if (ncut > 0)
            fnx::seat::fan_out(ncut, fnx::seat::cut_threads(), [&](int a, int b) {
                for (int gi = a; gi < b; ++gi) {
                    const int k0 = gi * NCARD;
                    for (int t = 0; t < NCARD; ++t) {
                        const int k = k0 + t;
                        const Piece& pc = pv[(size_t) (base + k)];
                        if (!pc.geo) continue;                                // a page-locked original names no bytes
                        if (par_bank && win_banked[(size_t) k]) continue;     // the bank put this slice in the line
                        // Step 8z B-1c: the row is sitting in page-locked RAM two metres away, so the line gets it at
                        // memory speed and the drive never hears about it. CUT_DONE is the same sentence the file
                        // answer writes -- "the bytes are in the line" -- and the copy below reads them the same way.
                        // A row that left the pool since the mask is not here, pool_fill() says false, and the file
                        // answers it on this same thread exactly as it did before this knob existed.
                        if (tier_pool && pool_hit[(size_t) (base + k)] && pool_fill(pc, win_room[(size_t) k])) {
                            win_cut[(size_t) k] = (unsigned char) CUT_DONE;
                            continue;
                        }
                        win_cut[(size_t) k] = fnx::expert_fill::fill_row(*pc.geo, (long long) pc.expert,
                                                                         win_room[(size_t) k])
                                                  ? (unsigned char) CUT_DONE
                                                  : (unsigned char) CUT_FAILED;
                    }
                }
            });
        // and the copies: same pieces, same order, same stream, same events.
        for (int k = 0; k < claimed; ++k) {
            const Piece& pc = pv[(size_t) (base + k)];
            const char* src = pc.src;
            if (pc.geo) {
                char* room = win_room[(size_t) k];
                if (!room) {
                    undelivered = true;
                    stop = true;
                    break;
                }
                // FNX_L4_PF_BANK: the bank is asked first, and it answers at exactly this card's slice or not at all
                // -- every check that decides so lives in src/l4_bank.hpp and is fail-closed, so a refusal there is
                // the strided walk this run has always done and never a smaller answer. The line this lands in is
                // the same page-locked scratch the file road uses: no new pinned block, no new stream, no new event.
                bool from_bank = false;
                if (par_bank) {
                    from_bank = win_banked[(size_t) k] != 0;
                    if (!from_bank && s.pf_why.empty() && !win_why[(size_t) k].empty()) s.pf_why = win_why[(size_t) k];
                    if (!win_grouped[(size_t) k]) {
                        // a slice no row group covered: the tail, or a shape this build does not produce today, and
                        // a door that stays open anyway rather than quietly hand a bankable row to the file
                        std::string bank_why;
                        from_bank = fnx::l4bank::fill_pf_row(q, pc.expert, pc.card, room, pc.len, bank_why);
                        if (!from_bank && s.pf_why.empty() && !bank_why.empty()) s.pf_why = bank_why;
                    }
                } else {
                    std::string bank_why;
                    from_bank = fnx::l4bank::fill_pf_row(q, pc.expert, pc.card, room, pc.len, bank_why);
                    if (!from_bank && s.pf_why.empty() && !bank_why.empty()) s.pf_why = bank_why;
                }
                // FNX_ZB_CUT_PARALLEL: the pass above may already have answered for this row. DONE says the bytes are
                // in the line, FAILED says the file has no such row -- either way the sentence below is the sentence
                // this loop would have printed itself, at the same piece in the same order, because a serial walk
                // reaches the same row first. Off the state is TODO, so the read is this thread's and the line the
                // file gave it, exactly as they always were.
                bool filled = from_bank;
                if (!filled) {
                    const int state = cut_par ? (int) win_cut[(size_t) k] : CUT_TODO;
                    if (state == CUT_DONE)
                        filled = true;
                    else if (state == CUT_FAILED)
                        filled = false;
                    else {
                        // Step 8z B-1c, the serial road (FNX_ZB_CUT_PARALLEL=0): the same look, the same one-line
                        // claim and give-back, only without the fan-out around it. The bank already had its turn
                        // above, so the order of who answers one slice -- bank, pool, file -- is the order on both
                        // roads, which is the property a measurement of one knob at a time needs.
                        if (tier_pool && pool_hit[(size_t) (base + k)]) filled = pool_fill(pc, room);
                        if (!filled) filled = fnx::expert_fill::fill_row(*pc.geo, (long long) pc.expert, room);
                    }
                }
                if (!filled) {
                    std::fprintf(stderr, "fnx: l2pf: off: layer %d expert %d has no readable row in the file\n", q,
                                 pc.expert);
                    s.pass = false;
                    s.why = "a zero boot row could not be cut out of the file";
                    undelivered = true;
                    stop = true;
                    zb_used -= pc.len;   // the line gives the claim back, so the ring's books say what they said
                    break;
                }
                src = room;
                // Step 8z M3 column 2 (review 1: the LONG stream side, which is where the first decode actually comes
                // from). A long pass -- do_stream = true, rows >= FNX_L2_PF_MIN_ROWS -- never calls prefill.cu's
                // card-side cut at all (long-A-cold printed "prefill: cold rows ... 0 MiB"), so a seed hanging only
                // off prefill.cu:2131 left the pools at "0 ready" for the first decode: the 58.65 ms window and the
                // 35,520 refused(building) of logs/tmp/s8z_gen_m1m2_live_ab_v3.txt.
                //
                // Here the bytes ARE in hand: `room` is the page-locked scratch line this piece was just cut into, by
                // the bank (:2765 / :2797) or by fill_row (:2769 / :2825) -- a row the POOL answered went
                // through pool_fill() at :2765 / :2824 and is already sitting in that pool READY, so seed_if_room() reads its state
                // word and returns SEED_ALREADY at once (l3_pool.hpp:470) without touching a byte. No second file
                // read is possible: a seed reads nothing, and this piece already made the one read it will make.
                //
                // The width is exact and not measured here: the guard that built this piece at :2132-2134 requires
                // cp->geo.gs + cp->geo.ds == gs + ds, the piece's len IS gs + ds (:2148), and that is the same fact
                // copy_if_ready() leans on at :2589 (l3_pool.hpp:416-419 refuses any other width). So one buffer, one
                // length, and the pool's row is this card's slice -- no layout conversion, no extra copy.
                if (fill_seed && pc.pool && pc.geo && pc.len)
                    (void) pc.pool->seed_if_room(pc.expert, room, pc.len);
            }
            if (cudaMemcpyAsync(pc.dst, src, pc.len, cudaMemcpyHostToDevice, s.sc) != cudaSuccess) {
                std::fprintf(stderr, "fnx: l2pf: off: layer %d slot fill failed\n", q);
                s.pass = false;
                s.why = "a slot fill failed";
                undelivered = true;
                stop = true;
                break;
            }
        }
        base += claimed;
        if (claimed == 0) stop = true;   // nothing could be claimed and nothing was copied: the walk is over
    }
    // the last line of the fill is marked like any other, so the next pass that reuses it waits for these copies
    zb_finish();
    // B-1c split the one number into two honest ones: `file_bytes` is what this fill actually asked of the mapping
    // (with the pool road shut it is geo_bytes, byte for byte, exactly as the ruler read before), and the line after
    // it is what the pool handed over instead. The two together are geo_bytes, and what the bench wants to see is
    // the second one RISING while the first one falls -- the same layer, the same rows, fewer platter bytes.
    if (file_bytes)
        fnx::load_add("l2pf: slot rows cut and copied", fnx::load_ms() - t_fill, (long long) file_bytes);
    if (pool_bytes.load(std::memory_order_relaxed))
        fnx::load_add("l2pf: slot rows taken from the pool instead of the file",
                      (double) pool_us.load(std::memory_order_relaxed) / 1000.0,
                      (long long) pool_bytes.load(std::memory_order_relaxed));
    // FNX_ZB_DRAIN: the pages this fill read out of the model's mapping, handed straight back. A streamed slot's rows
    // are read once and then live on the tier, so keeping the cache behind them buys the tier nothing while the kernel
    // evicts the engine's own tables to make room for it -- j_zb1's 8.18 GiB in swap and 1,107,632 major faults are
    // that trade, and the tier streamed a layer of it per pass. Ranges are the same per (geometry, expert run) ones
    // the prefill hands back, so a page where a neighbour tensor's first byte lives is never advised away. A boot
    // whose experts have page-locked originals has no geo pieces, so this whole block costs it nothing.
    if (geo_bytes && s.mp && s.mp->zb_drain_wanted()) {
        const std::vector<Piece>& v = s.pieces[(size_t) q];
        for (size_t k = 0; k < v.size();) {
            if (!v[k].geo) { ++k; continue; }
            int last = v[k].expert;
            size_t z = k + 1;
            while (z < v.size() && v[z].geo == v[k].geo && v[z].expert == last + 1) { ++last; ++z; }
            fnx::expert_fill::Span sp[3];
            if (fnx::expert_fill::read_spans(*v[k].geo, (long long) v[k].expert, (long long) last + 1, sp) == 3)
                s.mp->zb_drain_spans(sp, 3);
            k = z;
        }
    }
    // FNX_ZB_DRAIN, again for the bytes this header added: the pages a bank row left behind. The streamed slot's rows
    // are read once and then live on the tier, exactly as the model's own mapping's are, so the same question answers
    // for both (Model::zb_drain_wanted) and the same worst case applies -- clean pages of a read-only file, a
    // re-read at worst. Step 4f asks per run rather than per row: a run's rows are contiguous inside one bank, so
    // eleven files cost about eleven advises instead of one per row, and the range never names a byte the run did
    // not read (a hole in the run closes a span, and a row the ledger leaves to the model's file is not on a bank's
    // pages at all). The policy is the one FNX_ZB_DRAIN has always had -- every bank page this pass read is handed
    // back when the pass is done with it -- and it is still off unless FNX_L4_PF_BANK is open.
    if (geo_bytes && s.mp && fnx::l4bank::pf_on() && s.mp->zb_drain_wanted())
        for_each_streamed_row_run(s.pieces[(size_t) q], [&](long long first, int cnt) {
            (void) fnx::l4bank::cool_run(q, first, cnt);
        });
    // and the fill has to be over before the layer's GEMM reads the slot. Bailing here is safe the same way a short
    // fill is - run_card(q) is read when the layer's chunk runs, which is later, so the cards take the whole layer back.
    for (int u = 0; !undelivered && u < rn; ++u) {
        if (!s.ev_fill[rb + u]) continue;
        if (cudaEventRecord(s.ev_fill[rb + u], s.sc) != cudaSuccess) {
            s.pass = false;
            s.why = "a slot fill would not mark itself done";
            std::fprintf(stderr, "fnx: l2pf: off: %s\n", s.why.c_str());
            undelivered = true;
        }
    }
    if (s.timing) {
        if (!undelivered && s.timing && s.tm_f1[q]) cudaEventRecord(s.tm_f1[q], s.sc);
        if (!undelivered) s.tm_fill[q] = 1;   // only a fill that really went out is this pass's time
    }
    // FNX_ZB_LOOKAHEAD: hint the rows the NEXT layer's fill will cut from here -- while the queue is still carrying
    // this fill's copies to the tier. Fills go out in layer order (layer_in), so q + 1 is the next one that will ask,
    // and hint_streamed_rows() asks for this layer's own runs one layer early without waiting for a page of them: a
    // bank's rows advised as spans, the model's mapping WILLNEED-ed over the runs it folded, and rows the bank has
    // promised skipped. The counter keeps its name for that reason -- this is the next layer's read-ahead whether it
    // is paid now or promised now, and a reader of "slot rows prewarmed" should not have to know which -- but it now
    // measures the cost of asking, not the cost of carrying (run/20261227-124508: 41,637.4 ms the carrying way).
    //
    // Nothing is allocated and no stream is named, so the fail-closed half is quiet: a pass whose next layer has no
    // file rows, or whose own fill just went off, reads the pages when it arrives and loses nothing else.
    if (fnx::seat::zb_lookahead() && !undelivered && q + 1 < NL) {
        const std::vector<Piece>& nx = s.pieces[(size_t) (q + 1)];
        // B-1c one layer early: a hint for a row the pool is about to hand over is a fetch the drive pays for and
        // the fill never asks for -- run/20261227-182945 priced an unwanted hint's bytes at +3,610.7 ms of the
        // receiving layer's own prewarm. The look is one acquire-load per piece, and the rows that stay in the list
        // are the only ones that fill can still miss. With the pool road shut the list is nx itself, unchanged.
        std::vector<Piece> nx_need;
        const std::vector<Piece>* hint_in = &nx;
        if (tier_pool) {
            nx_need.reserve(nx.size());
            for (const Piece& pc : nx) {
                if (!pc.geo) continue;
                unsigned char here = 0;
                const int one = pc.expert;
                if (pc.pool) (void) pc.pool->ready_mask(&one, &here, 1);
                if (!here) nx_need.push_back(pc);
            }
            hint_in = &nx_need;
        }
        unsigned long long nx_bytes = 0;
        for (const Piece& pc : *hint_in)
            if (pc.geo) nx_bytes += (unsigned long long) pc.len;
        if (nx_bytes) {
            const double t_next = fnx::load_trace_on() ? fnx::load_ms() : 0.0;
            hint_streamed_rows(q + 1, *hint_in);
            fnx::load_add("l2pf: next layer rows prewarmed from the file", fnx::load_ms() - t_next, (long long) nx_bytes);
        }
    }
    return !undelivered;
}

// A layer whose streamed experts would not fill their slot is safe to hand back: run_card(l) is read when the layer's
// chunk runs (prefill.cu), which is after this call, so pass = false makes the cards mask nothing and compute all of
// it again. Nothing this layer dropped is lost, which is why layer_in bails and step does not.
//
// Fills go out in layer order and every layer exactly once (filled_to), so naming any layer ahead of the running one
// is safe: the queue behind s5 holds at most npipe - 1 fills, which is what FNX_L2_PF_PIPE = 3 or 4 uses to keep two
// or three of them in flight while s5 and the cards compute. The caller's device comes back either way.
void layer_in(int l) {
    S& s = g();
    if (!s.pass || l < 0) return;
    if (l >= NL) l = NL - 1;
    while (s.filled_to < l) {
        const int q = s.filled_to + 1;
        const bool writes = s.ltake[q] && !s.pieces[(size_t) q].empty();
        // a slot still owed a read by an earlier layer of this run is not free yet: the wait would name a record that
        // has not gone out, so this fill waits for the next ask instead (lookahead covers it, and the layer's own fill
        // is always safe by the time the pass reaches the layer)
        if (writes && s.reg_prev[q] > s.ran_layer) break;
        ++s.filled_to;
        if (!writes) continue;
        if (!fill_slot(q)) break;
    }
}

// how many layers ahead of the running one layer_in may name: the slots that may hold a fill before one is read out
int lookahead() {
    const S& s = g();
    return s.npipe - 1;
}

// What a tier-side CUDA failure costs, and what it may not: run_card() goes null with s.pass, so the layers that have
// not run yet mask nothing and the cards compute every expert of theirs again. That hand-back is only safe while the
// drop itself has not happened, which is true of layer_in and false of step: by the time a step runs, both cards have
// already built this chunk's jobs with the tier's table and left the tier's experts out of them. Continuing there
// would leave those rows out of the sum with nothing said about it, so a failed step turns the tier off behind it and
// throws instead. DevGuard puts the caller's device back whichever way this function leaves.
void step(int l, int j, int C, int k, const void* xin, const int* topi, const float* topw, int tok0) {
    S& s = g();
    if (!s.pass || !s.ltake[l] || C < 1 || C > s.max_rows || k < 0 || k >= STEPS) return;
    auto lost = [&](const char* why) {
        s.pass = false;
        s.why = why;
        std::fprintf(stderr, "fnx: l2pf: off: %s\n", why);
        throw std::runtime_error(std::string("l2pf: a step lost work: ") + why);
    };
    // a layer whose slot fill never reached sc would read the previous occupant of that slot, so check the queue
    // covers this layer before anything is launched; layer_in fills every layer up to the one it names
    if (!s.pieces[(size_t) l].empty() && s.filled_to < l) lost("a step ran a layer whose slot was never filled");
    // the layer's run of slots: base names its table (every slot of the run holds the same one, and with one slot per
    // layer base is exactly l % npipe as it always was), rb..rb+rn-1 names the fills this step reads
    const int rb = s.reg[l].base, rn = s.reg[l].nreg, par = rb, sp = k % s.ring, xs = k % s.xring, P = C * TOPK;
    const cudaStream_t lane = s.xcopy ? s.sx : s.s5;   // the lane that carries this chunk's rows
    Model& m = *s.mp;
    tpopt::WaitGuard guard("the expert tier's step");
    DevGuard on_tier(s.dev);
    if (!on_tier.ok) lost("cudaSetDevice on the tier failed in a step");
    if (s.timing && s.tm_a[k]) cudaEventRecord(s.tm_a[k], lane);   // where this step's own time starts
    // streamed weights come first: their copies went out on sc, and every launch below reads them from s5
    for (int u = 0; u < rn; ++u)
        if (s.ev_fill[rb + u] && !s.pieces[(size_t) l].empty() &&
            cudaStreamWaitEvent(s.s5, s.ev_fill[rb + u], 0) != cudaSuccess)
            lost("a step would not wait for its layer's slot fill");
    const size_t in_bytes = (size_t) C * N * sizeof(__half);   // the chunk's rows, not the buffer's whole size
    bool bad = false;
    // FNX_L2_PF_XCOPY: the rows ride a lane of their own. Left on s5 this copy could only start behind the step
    // before it, so every card's wait on ev_xread reached back through a whole step of GEMMs: 128 copies sat in
    // front of 128 GEMMs and a timing run read rows 2486 ms + compute 1912 ms, the sum of a pass that did one thing
    // at a time. Here the copy of step k runs on sx while s5 still computes step k-1. What it waits for is exactly
    // two things: card 0's rows (ev_in, recorded by the card), and the slot it lands in - which is free once the
    // last kernel that read it is over, that kernel being the last card's reduce of the step that used this slot
    // before (prev_read, because a layer that stayed on the cards leaves no event of its own to name). Nothing on
    // sx waits for s5, so this cannot stick: s5 is always behind the copy it waits for, never in front of it.
    if (s.ev_in[k] && cudaStreamWaitEvent(lane, s.ev_in[k], 0) != cudaSuccess) bad = true;   // card 0's rows are ready
    if (!bad && s.xcopy && s.prev_read[xs] >= 0 && s.ev_done[NCARD - 1][s.prev_read[xs]] &&
        cudaStreamWaitEvent(s.sx, s.ev_done[NCARD - 1][s.prev_read[xs]], 0) != cudaSuccess) bad = true;
    if (cudaMemcpyAsync(s.xin[xs], xin, in_bytes, cudaMemcpyDefault, lane) != cudaSuccess) bad = true;
    // FNX_L2_PF_EARLY_IN: ev_in says the rows are written, not that the router has answered. The rows copy above is
    // what the early mark is for and goes first; the pairs wait here, in front of the two copies that read them. The
    // order stays provable: both events are card 0's, this lane waits card 0 only, and card 0 waits only ev_xread of
    // the step before (wait_xread), so neither lane can reach around the other
    if (!bad && s.early_in && s.ev_pair[k] && cudaStreamWaitEvent(lane, s.ev_pair[k], 0) != cudaSuccess) bad = true;
    if (!bad && cudaMemcpyAsync(s.topi[xs], topi, (size_t) P * sizeof(int), cudaMemcpyDefault, lane) != cudaSuccess)
        bad = true;
    if (!bad && cudaMemcpyAsync(s.topw[xs], topw, (size_t) P * sizeof(float), cudaMemcpyDefault, lane) != cudaSuccess)
        bad = true;
    // the cards may overwrite their activation rows as soon as this copy is off their memory
    if (!bad && s.ev_xread[k] && cudaEventRecord(s.ev_xread[k], lane) != cudaSuccess) bad = true;
    // ... and only then may the GEMM stream read them: on s5 the order alone says it, on sx an event has to
    if (!bad && s.xcopy && s.ev_rows[xs] && cudaEventRecord(s.ev_rows[xs], s.sx) != cudaSuccess) bad = true;
    if (bad) lost("a step could not copy the chunk to the tier");
    if (s.timing && s.tm_b[k]) cudaEventRecord(s.tm_b[k], lane);   // the rows are on the tier: past here is compute
    if (s.timing) s.tm_step[k] = 1;
    if (s.xcopy) s.prev_read[xs] = k;
    if (s.xcopy && s.ev_rows[xs] && cudaStreamWaitEvent(s.s5, s.ev_rows[xs], 0) != cudaSuccess)
        lost("a step would not wait for its rows to land on the tier");
    if (s.timing && s.tm_d[k]) cudaEventRecord(s.tm_d[k], s.s5);   // the GEMMs start here; tm_a..tm_b is only the lane
    const int* run = s.run_tier + (size_t) l * NEXP;
    // Step 8b-2's activation tap (src/l8_tap.hpp): a seat the tier runs has its FFN input and its answer here and
    // nowhere on a card, so this is the one place a tap can read it. The pair table crosses on the lane that just
    // copied it, in front of this step's first GEMM, so the one host sync it takes waits only on card 0's
    // record_rows / record_pairs events (prefill.cu:2382 and :2388) - work the caller handed out before calling here.
    // Off unless FNX_TAP_SPEC named seats: one relaxed bool, and the call returns. run_card(l) is the cards' table,
    // which is the one table read the same way by both paths (l2_pf.cu:1838 builds it beside the tier's mirror).
    fnx::l8tap::tier_open(l, tok0, run_card(l), s.topi[xs], P, lane);
    try {
        // The layer's table and its masked weights, once per step instead of once per card: both come from the run
        // table (one per layer, the same for the two cards) and from card 0's rows (which hold the same numbers on
        // every card, the thing that makes one tier pass per card correct), and the job buffers they write are shared
        // too. Two cards building them twice was 4 more launches in front of every card's GEMMs, on the step's own
        // stream; the GEMMs below read the same jobs either way, so the numbers are bit for bit what they were.
        cudaMemsetAsync(s.cnt, 0, NEXP * sizeof(int), s.s5);
        k_l2_count<<<blocks_for((size_t) P), 256, 0, s.s5>>>(s.topi[xs], P, s.cnt);
        k_l2_jobbase<<<1, NEXP, 0, s.s5>>>(s.cnt, s.jbase, s.njobs, run);
        k_l2_fill<<<NEXP, PF_FILL, 0, s.s5>>>(s.topi[xs], P, s.cnt, s.jbase, s.jobs_gu, s.jobs_dn, run);
        k_l2_topw_mask<<<blocks_for((size_t) P), 256, 0, s.s5>>>(s.topi[xs], s.topw[xs], s.topw[xs], P, run);
        for (int t = 0; t < NCARD; ++t) {
            const LayerW& L = m.cards[(size_t) t].L[(size_t) l];
            DW gu_e = L.gu_e, dn_e = L.down_e;
            gu_e.ep = s.ep[t][0][par] + (size_t) l * NEXP;
            dn_e.ep = s.ep[t][1][par] + (size_t) l * NEXP;
            const int cap = P / PF_JOB + NEXP;
            moe_gate_up_mma(gu_e, L.gu_e_stride, s.jobs_gu, s.njobs, cap, reinterpret_cast<const uint16_t*>(s.xin[xs]), s.gu, s.s5);
            // FNX_PF_DELTA_FOLD: this card's differences go onto the gate|up rows the GEMM just wrote, on the same
            // lane and ahead of swiglu, so the stream's own order says what the GEMM answer means. A layer with
            // nothing to fold launches nothing at all.
            if (s.fold_on && s.fold_ln[l]) fold_apply(s, l, t, 0, s.xin[xs], s.gu, L, cap, s.s5);
            // FNX_PF_DELTA_FOLD / Step 3b-2: the masked rows of the same layer go onto the same rows, in front of
            // the same swiglu, on the same lane. Two kernels rather than one because a difference that names
            // channels has nothing in common with a difference that names vectors except where it lands -- and one
            // layer count each, so a layer with only one kind of difference launches one addition.
            if (s.fold_on && s.fold_chan_ln[l]) fold_apply_chan(s, l, t, 0, s.xin[xs], s.gu, L, cap, s.s5);
            if (s.fold_on && s.fold_plane_ln[l]) fold_apply_plane(s, l, t, 0, s.xin[xs], s.gu, L, cap, s.s5);
            swiglu_h16(s.gu, s.ffs, P, s.h16, s.s5);
            moe_down_mma(dn_e, L.down_e_stride, s.jobs_dn, s.njobs, cap, s.h16, s.part, s.s5);
            // the tap's h_post, queued ahead of the fold on the same stream: this card's rows of s.part as the mother's
            // own GEMM left them, which is what a distiller reconstructs from the mother's weights (src/l8_tap.hpp)
            fnx::l8tap::tier_card(t, s.xin[xs], s.part, s.s5);
            if (s.fold_on && s.fold_ln[l]) fold_apply(s, l, t, 1, s.h16, s.part, L, cap, s.s5);
            if (s.fold_on && s.fold_chan_ln[l]) fold_apply_chan(s, l, t, 1, s.h16, s.part, L, cap, s.s5);
            if (s.fold_on && s.fold_plane_ln[l]) fold_apply_plane(s, l, t, 1, s.h16, s.part, L, cap, s.s5);
            // the slot's earlier addend must be off the card before this one lands on it
            if (s.ev_cons[t][sp] && cudaStreamWaitEvent(s.s5, s.ev_cons[t][sp], 0) != cudaSuccess) bad = true;
            const size_t voff = ((size_t) t * s.ring + sp) * (size_t) s.max_rows * N * (size_t) s.add_bytes;
            if (s.add_h)
                k_l2_reduce<true><<<blocks_for((size_t) C * N), 256, 0, s.s5>>>(s.part, s.topi[xs], s.topw[xs], s.vec + voff, C);
            else
                k_l2_reduce<false><<<blocks_for((size_t) C * N), 256, 0, s.s5>>>(s.part, s.topi[xs], s.topw[xs], s.vec + voff, C);
            // this card's addend is ready here, before the other card's gate_up / down even launch. One event per
            // card instead of one per step is what lets card 0's sum start while the tier still works on card 1, and
            // the rows lane waits the last of them by name (NCARD - 1), which is the whole slot-free proof it needs
            if (s.ev_done[t][k] && cudaEventRecord(s.ev_done[t][k], s.s5) != cudaSuccess) bad = true;
        }
        // ... and the rows land here, the step's last act: whatever is still queued in front of this sync is this
        // step's own work or an ev_cons the engine recorded in an earlier pass (:2745), so the host never waits on a
        // launch it still owes. A fold or allocation that threw skips it, and the next step starts clean.
        fnx::l8tap::tier_close(s.s5);
    } catch (const std::exception& e) {
        s.pass = false;
        s.why = e.what();
        std::fprintf(stderr, "fnx: l2pf: off: %s\n", e.what());
        throw;
    }
    if (bad) lost("a step could not hand its addend to a card");
    // the last chunk of the layer leaves every slot of its run readable: a later fill sharing any of them waits on
    // these records, which is why its own wait always names a read that really came before it
    if (j == s.nk - 1) {
        for (int u = 0; u < rn; ++u)
            if (s.ev_layer[rb + u] && cudaEventRecord(s.ev_layer[rb + u], s.s5) != cudaSuccess)
                lost("a step could not close a layer slot");
        s.ran_layer = l;
    }
    if (s.timing && s.tm_c[k]) cudaEventRecord(s.tm_c[k], s.s5);
}


void* collect(int card, int l, int k, int C, void* st) {
    S& s = g();
    if (!s.pass || !s.ltake[l] || card < 0 || card >= NCARD || C < 1 || C > s.max_rows || k < 0 || k >= STEPS) return nullptr;
    if (!s.l2_in[card] || !s.ev_done[card][k]) return nullptr;
    const int sp = k % s.ring;         // the tier's addend slot for this step, which this card alone reads
    const int dsp = k % s.dst_ring;    // the card's landing slot for it, deeper than the tier's ring on purpose
    cudaStream_t stn = (cudaStream_t) st;
    // FNX_L2_PF_PULL: the addend crosses on a lane of the card's own instead of sitting in front of the card's work.
    // Nine steps' worth of 20 MiB a pass rode the stream that also does the attention, the FFN and the sum, and the
    // card could not start its sum until it had landed; here it lands while the card computes, and only the sum waits.
    // What keeps the arithmetic exact is the pair of events around it: ev_read (recorded by read_done, on the stream
    // that summed) says the card has left a landing slot behind, ev_pull says this one has landed before that stream
    // reads it again, and ev_cons keeps the meaning the tier relies on - the addend has left the tier's slot, so a
    // later step may write that slot again. Landing slots are per card, so neither card's copy touches the other's.
    cudaStream_t ps = (s.pull && s.pull_st[card]) ? s.pull_st[card] : stn;
    char* dst = s.l2_in[card] + (size_t) dsp * (size_t) s.max_rows * N * (size_t) s.add_bytes;
    tpopt::WaitGuard guard("the expert tier's addend");
    // Past the two nulls above a null is not "this layer stayed on the cards": its experts are already off the card's
    // tables, so the sum would just miss them. Hence errors go up rather than becoming a quiet missing addend.
    // Nothing here switches device: waiting ev_done (the tier's) from a card stream is what cudaStreamWaitEvent is for,
    // and ev_cons / ev_pull / ev_read[card] were made on this card, whose streams record them - the lane is the card's
    // own stream, made there, so recording on it needs no device switch either.
    auto gone = [&](const char* why) {
        s.pass = false;
        s.why = why;
        std::fprintf(stderr, "fnx: l2pf: off: %s\n", why);
        throw std::runtime_error(std::string("l2pf: the tier's addend ") + why);
    };
    if (s.timing && s.tm_q0[card][k]) cudaEventRecord(s.tm_q0[card][k], ps);   // from here to tm_q1 is wait plus the copy
    // a landing slot the card has not summed yet is not free: an event nothing recorded is no wait at all, which is
    // what a pass's first (dst_ring) steps want. Every collect of a pass goes in step order, so the wait here always
    // names the read that came before this copy, never one that has still to come
    if (ps != stn && s.ev_read[card][dsp] && cudaStreamWaitEvent(ps, s.ev_read[card][dsp], 0) != cudaSuccess)
        gone("would not wait for the card to leave its landing slot");
    if (cudaStreamWaitEvent(ps, s.ev_done[card][k], 0) != cudaSuccess) gone("would not wait for the card");
    if (cudaMemcpyAsync(dst, s.vec + ((size_t) card * s.ring + sp) * (size_t) s.max_rows * N * (size_t) s.add_bytes,
                        (size_t) C * N * (size_t) s.add_bytes, cudaMemcpyDefault, ps) != cudaSuccess)
        gone("would not copy to the card");
    if (s.ev_cons[card][sp] && cudaEventRecord(s.ev_cons[card][sp], ps) != cudaSuccess) gone("would not mark its slot as read");
    if (s.timing && s.tm_q1[card][k]) cudaEventRecord(s.tm_q1[card][k], ps);
    if (ps != stn) {
        if (s.ev_pull[card][dsp] && cudaEventRecord(s.ev_pull[card][dsp], ps) != cudaSuccess) gone("would not mark its addend as landed");
        // the sum runs on the card's stream and reads the rows from there: the wait is only the order between the two
        // streams of one card, and it can never stick - the lane carries nothing but addends
        if (cudaStreamWaitEvent(stn, s.ev_pull[card][dsp], 0) != cudaSuccess) gone("would not hand the addend to the sum");
    }
    return dst;
}

// The card's sum has read what collect() landed for step k, so that landing slot is free for the next one. Call it on
// the stream that summed, which is the card's own and where ev_read was made; every addend read of a pass goes through
// one of those (kernels.cu:876, k_ring / k_ring_big / k_pfr_addend, all launched on the card's stream). Skipping it is
// not wrong, it only parks the lane until the wait's event happens to be over - hence a throw, not a silent widening.
void read_done(int card, int k, void* st) {
    S& s = g();
    if (!s.pass || !s.pull || card < 0 || card >= NCARD || !s.pull_st[card]) return;
    if (k < 0 || k >= STEPS) return;
    const int dsp = k % s.dst_ring;
    if (!s.ev_read[card][dsp]) return;
    if (cudaEventRecord(s.ev_read[card][dsp], (cudaStream_t) st) != cudaSuccess)
        throw std::runtime_error("l2pf: the card could not mark the tier's addend as summed");
}

// Which of a RingMoe's two addend pointers the bytes collect() landed belong to: add_h for f16 rows, add for f32
// rows, neither for null. One width per run (settled at setup), so a consumer reads one pointer and the f32 path is
// bit for bit what it was before the f16 one existed; a null is a layer that stayed entirely on the cards, which is
// the no-tier case the cards have always handled.
void set_add(RingMoe& m, void* landed) {
    const S& s = g();
    m.add = nullptr;
    m.add_h = nullptr;
    if (!landed) return;
    if (s.add_h) m.add_h = reinterpret_cast<const __half*>(landed);
    else m.add = reinterpret_cast<const float*>(landed);
}

// FNX_L2_PF_TIMING: one line for the pass that has just been enqueued and drained. Nothing is created, recorded or
// printed unless the knob asked, so an ordinary run pays nothing for it. prefill calls it after it has waited every
// card's stream, which is after every addend and therefore after every tier launch and every slot fill as well - so
// the marks are all over, and an elapsed query answers instead of guessing. A pair that does not answer (a layer that
// stayed on the cards, a card that refused its timing events) is skipped, never counted as zero.
void timing_report() {
    S& s = g();
    Ctx& c = const_cast<Ctx&>(ctx());
    if (!s.ok || !s.timing || s.nk < 1 || s.tm_pass == c.passes) return;
    s.tm_pass = c.passes;
    const int steps = NL * s.nk;
    double copy_ms = 0, gemm_ms = 0, fill_ms = 0, wait_ms[NCARD] = {};
    {
        DevGuard on_tier(s.dev);
        if (on_tier.ok) {
            for (int k = 0; k < steps; ++k) {
                const bool live = k < (int) s.tm_step.size() && s.tm_step[(size_t) k] != 0;
                span_ms(s.tm_a[k], s.tm_b[k], live, &copy_ms);   // the chunk's rows, onto the tier (its own lane)
                span_ms(s.tm_d[k], s.tm_c[k], live, &gemm_ms);   // the tier's own GEMMs, from rows landed to addends sent
            }
            for (int l = 0; l < NL; ++l)
                span_ms(s.tm_f0[l], s.tm_f1[l], l < (int) s.tm_fill.size() && s.tm_fill[(size_t) l] != 0, &fill_ms);
        }
    }
    for (int t = 0; t < NCARD; ++t) {
        DevGuard on_card(s.mp ? s.mp->cards[(size_t) t].dev : s.dev);
        if (!on_card.ok) continue;
        for (int k = 0; k < steps; ++k)
            span_ms(s.tm_q0[t][k], s.tm_q1[t][k], k < (int) s.tm_step.size() && s.tm_step[(size_t) k] != 0, &wait_ms[t]);
    }
    std::fprintf(stderr,
                 "fnx: l2pf: pass %d timing: tier rows %.1f ms, tier compute %.1f ms, slot fills %.1f ms, addends %.1f ms and %.1f ms\n",
                 c.passes, copy_ms, gemm_ms, fill_ms, wait_ms[0], wait_ms[1]);
}

void end_pass() {
    S& s = g();
    s.pass = false;
    // One line for the pass that just closed: what its streamed slots really read out of a bank, gathered into the
    // page-locked lines, and what the model's own mapping answered instead. Not rate limited -- a pass is one event,
    // and its number is the whole pass. The gate is this path's own door, not the arena's: a run with
    // FNX_L4_BANK_FILL unset and FNX_L4_PF_BANK=1 asked the banks for its streamed slots and must be able to say so.
    // Off, no reading was taken and nothing is said.
    fnx::l4bank::say_since("prefill", s.pf_base, fnx::l4bank::pf_on());
    // A pass that opened the door and answered nothing is the shape run/20261223-160836 ended in, and its twelve
    // zeros did not say why. One extra line, on its own label (nothing that reads "l4fill: prefill:" can mistake
    // it), only for that shape: the first refusal this pass heard, in the header's own words.
    if (fnx::l4bank::pf_on()) {
        const fnx::l4bank::Counts d = fnx::l4bank::since(fnx::l4bank::snapshot(), s.pf_base);
        if (d.rows == 0 && d.gguf > 0 && !s.pf_why.empty())
            std::fprintf(stderr, "fnx: l4fill: why: %s\n", s.pf_why.c_str());
    }
    if (s.in_prefill.load(std::memory_order_seq_cst) > 0)
        s.in_prefill.fetch_sub(1, std::memory_order_seq_cst);
}

// ------------------------------------------------------------------ the fold, swapped while the process serves
//
// Step 8b-3's half of a restart-free ledger. The host side (src/delta_fold.hpp's clear_all and engine.cu's re-note)
// can forget which rows are differences on its own; what it cannot touch is what lives here, because the tier is what
// owns the device pointers. Until now the only way to change any of it was to end the process -- which is what made
// "learn from the last hour, while the answers keep coming" a restart, and a restart a conversation thrown away.
//
// So this hands the registry back, and does not free the room:
//   * the two bump allocators rewind (fold_store_used / fold_basis_used), because the next plan lays the next
//     ledger's bases and vectors out from the front of the same arenas. A ledger that wants more than the boot sized
//     is refused per row with a named reason (Why::StoreOverCap / Why::BasisOverCap), not by an allocation nobody asked
//     for at a boundary that is supposed to be quiet;
//   * every cached device pointer is dropped (fold_basis_dev / fold_mask_dev). Both are keyed by the *ledger's* own
//     index (the basis side reads en.basis at :1305, the masked one en.chan), and a re-noted ledger renumbers them:
//     keeping them is how a difference bank rewritten at the same path would keep folding the vectors it replaced;
//   * the row bookkeeping goes back to "nobody has landed anything" -- fold_at / fold_hgen / fold_res / fold_val_at /
//     fold_val_gen -- and the per-layer counts go to zero, which is the one thing that skips both launches until the
//     next fold_plan() refills them from the new ledger;
//   * the three device tables are wiped as well as their host mirrors. A stale tab holds a `basis` pointer this call
//     has just given back, and a kernel reading it would read bytes the arena has already handed to somebody else.
//
// No cudaFree, no cudaMalloc, no kernel, no stream, no event: the teardown above (:402-416) is the same walk with the
// two frees taken out of it, which is what keeps this callable between two requests.
bool fold_armed() { return g().fold_on; }

long long fold_fired() { return (long long) g().fold_fired; }

long long fold_fired_rows() { return (long long) g().fold_fired_rows; }

long long fold_arena_seats() { return (long long) g().fold_arena_seats; }

long long fold_no_mirror() { return (long long) g().fold_no_mirror; }

int fold_reload_gen() { return g().fold_reload_gen; }

bool fold_reload_boundary() {
    S& s = g();
    if (!s.fold_on) return false;   // the fold was never wired: there is no registry here to hand back
    s.fold_store_used = 0;
    s.fold_basis_used = 0;
    s.fold_basis_dev.clear();
    s.fold_mask_dev.clear();
    std::fill(s.fold_at.begin(), s.fold_at.end(), (long long) -1);
    std::fill(s.fold_hgen.begin(), s.fold_hgen.end(), (unsigned long long) 0);
    std::fill(s.fold_res.begin(), s.fold_res.end(), (unsigned char) 0);
    std::fill(s.fold_val_at.begin(), s.fold_val_at.end(), (long long) -1);
    std::fill(s.fold_val_gen.begin(), s.fold_val_gen.end(), (unsigned long long) 0);
    std::fill(s.fold_ln.begin(), s.fold_ln.end(), 0);
    std::fill(s.fold_chan_ln.begin(), s.fold_chan_ln.end(), 0);
    std::fill(s.fold_plane_ln.begin(), s.fold_plane_ln.end(), 0);
    std::fill(s.fold_tabs_host.begin(), s.fold_tabs_host.end(), DeltaTab{});
    std::fill(s.fold_chan_tabs_host.begin(), s.fold_chan_tabs_host.end(), DeltaChanTab{});
    std::fill(s.fold_plane_tabs_host.begin(), s.fold_plane_tabs_host.end(), DeltaPlaneTab{});
    std::fill(s.fold_bad_host.begin(), s.fold_bad_host.end(), (unsigned char) 0);
    // The card's own copies, on the same plain cudaMemcpy the plan itself uses for the same tables after it fills
    // them (:1455 onwards). The caller stands at a boundary it has proven quiet, which is the only place either of
    // them is allowed to block on the device.
    if (s.fold_tabs && cudaMemcpy(s.fold_tabs, s.fold_tabs_host.data(), s.fold_tabs_host.size() * sizeof(DeltaTab),
                                  cudaMemcpyHostToDevice) != cudaSuccess)
        return false;
    if (s.fold_chan_tabs && cudaMemcpy(s.fold_chan_tabs, s.fold_chan_tabs_host.data(),
                                       s.fold_chan_tabs_host.size() * sizeof(DeltaChanTab),
                                       cudaMemcpyHostToDevice) != cudaSuccess)
        return false;
    if (s.fold_plane_tabs && cudaMemcpy(s.fold_plane_tabs, s.fold_plane_tabs_host.data(),
                                        s.fold_plane_tabs_host.size() * sizeof(DeltaPlaneTab),
                                        cudaMemcpyHostToDevice) != cudaSuccess)
        return false;
    if (s.fold_bad &&
        cudaMemcpy(s.fold_bad, s.fold_bad_host.data(), s.fold_bad_host.size(), cudaMemcpyHostToDevice) != cudaSuccess)
        return false;
    ++s.fold_reload_gen;
    return true;
}

// ------------------------------------------------------------------ the same difference, riding a decode window
//
// Step 8b-5. Until now the addition only ever rode a prompt pass: the two fold_apply() calls of a step
// (l2_pf.cu:2865 and :2877) are prompt rows, and the several hundred tokens that write a code answer -- which is the
// part an operator wants smarter -- went out on the mother's weights. delta_apply.hpp:20-22 wrote this half off in
// advance ("a later step can ... run it on a decode window"): the kernel takes x, basis, coef and out by pointer, so
// the window's own rows are enough and nothing about a pass, a slot, a lease or a card has to move.
//
// What that leaves to do is exactly three things, none of them a kernel: hand the kernel this layer's row table (the
// one device array the plan already filled -- no second load, no second copy of a basis, no second arena), hand it
// the window's activation as the arithmetic wants it (f16 swiglu rows, which the window's down GEMM builds in shared
// memory and throws away, so the caller keeps a copy of its own), and hand it the window's jobs in the record layout
// the kernel indexes (BigJob, not the box's Job).
//
// Which is also the scope, stated plainly: a decode window folds the *down* band, because that is the one band whose
// activation this path can produce. The gate|up band's addition needs the window's token activations, and a decode
// round holds those as q8_1 (the box's x_q8), which DeltaBand has no reader for -- so a decode answer carries the
// down term and the prompt answer carries both. The masked and plane halves ride whenever the layer has them, on the
// same band and the same jobs, exactly as the prompt pass runs all three over one band (l2_pf.cu:2865-2880).
bool dec_fold_wanted(int layer) {
    const S& s = g();
    if (!s.fold_on || layer < 0 || layer >= NL) return false;
    // Any of the three halves is enough: dec_fold_apply() below launches whichever this layer has, and a caller that
    // skipped a layer holding only a masked or a plane difference would lose an answer the prompt pass adds.
    // `dec_fired` counts the low-rank launches only, so a layer with nothing low-rank still adds, and still says so
    // with the rows it covered rather than with a launch nobody made.
    return s.fold_ln[(size_t) layer] != 0 || s.fold_chan_ln[(size_t) layer] != 0 ||
           s.fold_plane_ln[(size_t) layer] != 0;
}

bool dec_fold_apply(int layer, int card, const void* h16, float* part, const void* jobs, const void* njobs_dev,
                    int njobs, long long x_stride, long long out_stride, void* st) {
    S& s = g();
    if (!s.fold_on || layer < 0 || layer >= NL || card < 0 || card >= NCARD) return false;
    if (njobs <= 0 || !h16 || !part || !jobs || !njobs_dev || !s.fold_tabs) return false;
    const int low = s.fold_ln[(size_t) layer];
    const int masked = s.fold_chan_ln[(size_t) layer];
    const int plane = s.fold_plane_ln[(size_t) layer];
    if (low <= 0 && masked <= 0 && plane <= 0) return false;   // nothing agreed for this layer: the base answers alone
    // This card's down band, cut at plan time by delta_fold.hpp's band_dn(). It is geometry and nothing else, so a
    // rollback that hands the registry back leaves it standing -- which is right: what a boundary zeroes is the three
    // layer counts above, and a band with no row to add is exactly as inert as a row with no band.
    const size_t k0 = ((size_t) layer * (size_t) NCARD + (size_t) card) * 2 + 1;
    if (!s.fold_band_ok[k0]) return false;
    DeltaBand b = s.fold_band[k0];
    if (b.rows_out <= 0 || b.ncols <= 0) return false;
    // The same two figures fold_band_fill() takes from the layer for a prompt step (l2_pf.cu:1591-1605), read here
    // from the window instead: a band whose columns are not this window's activation width, or whose output rows are
    // not its answer width, would multiply one row's difference into another row's activation. It adds nothing.
    if (b.ncols != x_stride || b.rows_out != out_stride) return false;
    b.x = h16;
    b.x_f16 = 1;   // f16 rows, the same swiglu_h16() output the prompt pass adds over (l2_pf.cu:2872)
    b.x_col0 = 0;
    b.x_stride = x_stride;
    b.out = part;
    b.out_stride = out_stride;
    const BigJob* jb = static_cast<const BigJob*>(jobs);
    const int* cnt = static_cast<const int*>(njobs_dev);
    unsigned char* bad = s.fold_bad ? s.fold_bad + (size_t) layer * NEXP : nullptr;
    if (low > 0) {
        // One per launch, and the rows it covered added once -- fold_apply()'s rule (:1609-1618) kept word for word
        // so `fired` and `dec_fired` are one story and not two. Host-side beside the launch: no kernel, no register,
        // no symbol of the image Gate B reads.
        ++s.dec_fired;
        s.dec_fired_rows += (unsigned long long) low;
        delta_apply_launch(b, s.fold_tabs + (size_t) layer * NEXP, jb, cnt, njobs, bad, st);
    }
    if (masked > 0)
        delta_apply_chan_launch(b, s.fold_chan_tabs + (size_t) layer * NEXP, jb, cnt, njobs, bad, st);
    if (plane > 0)
        delta_apply_plane_launch(b, s.fold_plane_tabs + (size_t) layer * NEXP, jb, cnt, njobs, bad, st);
    return true;
}

long long dec_fold_fired() { return (long long) g().dec_fired; }

long long dec_fold_fired_rows() { return (long long) g().dec_fired_rows; }

}  // namespace pf
}  // namespace l2
}  // namespace fnx
