//  FNX_L2_BANK_MIB: the tier's arena as fixed-size banks, so a program can borrow the 5070 mid-run and give it back.
//
//  One cudaMalloc for the whole arena means one question with one answer: is the tier up, or is it not. A draw on the
//  same card (Experiment #1: an Illustrious UNet, an RW pass) needs an answer in MiB, and it needs it while the LLM
//  is answering someone else - the L1 cards keep their weights, KV and rings untouched, and the tokens keep flowing.
//  So the arena is laid out as N independent banks of FNX_L2_BANK_MIB MiB, cut from one reserved address range with
//  CUDA's virtual memory API. Each bank's physical memory can be handed back on its own (cuMemUnmap + cuMemRelease)
//  while the address range stays reserved: every pointer anyone ever copied from the arena stays inside a valid
//  range, so the decode CUDA Graphs never have to be rebuilt, and l2_dec's map device pointer never moves.
//
//  What is in a bank? Expert rows - and an expert whose bank went must answer from somewhere. That "somewhere" is
//  never a spill file and never anonymous swap (docs: the L4 policy is clean drop + demand load): the answer is
//  either the host RAM copy FNX_L2_DROP_HOST left in place, or a row re-read from the model's own GGUF when the
//  expert fires again. A bank whose rows have no such answer is not pickable at all: losing a weight is worse than
//  a draw that got less room than it asked for.
//
//  The knob defaults to 0, and 0 means this file does nothing at all: the arena is one cudaMalloc exactly as it has
//  always been, and a demote call refuses. Nothing about L2_PF / L2_DEC / L2_DROP_HOST / L2_2Q changes for a run that
//  did not ask for banks.
#pragma once

#include <atomic>
#include <cstddef>
#include <string>

namespace fnx {

class Model;

namespace l2 {
namespace banks {

// the requested bank size in MiB (FNX_L2_BANK_MIB, 0 = off). Never throws: a garbage value reads as off.
long long want_mib();
// how much MemAvailable a demote insists on leaving behind (FNX_L2_DEMOTE_RAM_FLOOR_MIB, default 2048). Host RAM is
// the scarcer side here: the 61 GiB box runs the L1 split, the KV cache and often FNX_MLOCK_AFTER_DROP tables too,
// so a demote that would trade VRAM room for an OOM must refuse instead.
long long ram_floor_mib();
// the arena really is banks (set by the reserve() that took the knob, cleared when the arena is given back).
bool enabled();

// How many demoted rows no card can read in place (its host copy went back, so only L3 - the parked block or a
// fresh read of the original file - can answer it). A prefill pass that does not stage reads its experts where the
// table points, so this number is what tells it staging is mandatory. Lock-free atomic read: the LLM's own path may
// ask it once per pass and never waits on a lease. 0 until a demote has taken something, which is why a run that
// never called demote behaves exactly as it always did.
long long rows_out();

// Is any bank unmapped right now? The two live re-lay policies used to stop trading for as long as rows_out() was
// non-zero, which also stopped them for every hour a program borrowed a few banks while the rest of the tier kept
// answering. They may trade now; they must skip the spans this answers no to (span_live), and a seat inside a bank
// that is out is masked out of the placement table before either policy looks at it.
bool any_down();

// Is entry i one of the rows this lease still answers from L3 (parked)? Lock-free, exactly like any_down(): a
// decode boundary holds the table mutex and may never take this lease's. The point policy asks it about a
// newcomer, because a parked expert's host entry names this lease's pageable scratch - and a page-locked row
// ledger that adopts scratch as a lendable row ends up lending memory the lease is free to release. False with
// the knob off, and false for every row nobody ever demoted, so a run that never borrowed a bank is unchanged.
bool holds_row(int i);

// The parked rows as a bitmap, for a policy that would otherwise ask holds_row() once per entry: word w holds
// entries 64w .. 64w+63, a bit set while this lease answers that entry from L3. The width is fixed at build time
// (every entry the arena can name), so it never changes under a reader; every bit is 0 until something was
// demoted, which is what lets a caller hand the words to q2::Core::select on every run and change nothing on the
// runs that have no banks. Published under this lease's mutex, read with acquire.
int parked_words();
const std::atomic<unsigned long long>* parked_bits();

// How many parked rows sit on banks that are mapped again: the empty seats a promote in "empty" mode leaves,
// derived from the same walk status() uses for free_slots so the two can never disagree. Lock-free for the same
// reason as above, and the number a boundary reads when it decides whether the next bounded fill comes before
// this round's trade. 0 until a demote has parked something that came back on mapped memory.
long long seats_free();

// May a kernel or a copy engine touch the arena span [off, off+bytes) right now? Every bank it crosses has to be
// mapped. With the knob off, or with nothing handed back, this always says yes - the run that never called demote
// pays one read and changes nothing.
bool span_live(size_t off, size_t bytes);

// Step 8z Phase O2 (src/l3_cow.hpp): where a SEATED row's bytes lie inside the arena, so a revised expert can be
// written into the seat it already holds instead of waiting for the tier to trade it out. `dst` is that row's first
// byte; its two halves sit at dst and dst + dn_off, exactly as the arena cut them. False -- and `dst` untouched --
// when no banked arena is up, when the row is not seated, when a bank lease owns the tier, or when a demote or a
// promote is crossing: the lease's own mutex is taken with try_lock and never waited on, so a caller on a decode
// boundary cannot invert the lease -> table order (l2_offload.cu:2229). `bytes` is the row's whole length: a span
// whose bank is unmapped is refused too, because writing into it is what faults. The caller writes with cudaMemcpy --
// the arena is device-only access (l2_banks.cu:167-190) and a host memcpy into it faults.
bool seat_ptr(int i, size_t bytes, char*& dst);

struct Status {
    bool enabled = false;          // the arena is banked
    std::string state = "unavailable";   // active | partial_l3 | demoted_l3 | unavailable
    int dev = -1;                  // the tier's visible ordinal
    long long bank_mib = 0;        // bytes of one bank, in MiB
    long long tier_free_mib = 0;   // what the card reports as free right now
    int banks_total = 0, banks_active = 0, banks_demoted = 0;
    bool l2_pf_active = false;     // the prompt path's streamed slots still hold their memory
    int demoted_experts = 0;       // arena rows this lease has sent to L3 (0 until something was demoted)
    unsigned long long freed_vram_bytes = 0;   // what the last demote actually gave the card back
    unsigned long long ram_delta_bytes = 0;    // host RAM this lease is holding on top of what was there
    // The empty-slot ledger, and the reason the tier can be handed back without a bulk rewrite: `free_mib` is mapped
    // arena memory that owns nobody because a promote in "empty" mode remapped its bank without writing the old
    // weights into it, `free_slots` is the same rows named the way a policy picks them, and `park_rows` is every row
    // this lease still answers from L3 (parked block or the model's own file) - which is the number the prefill
    // staging safety valve reads before it lets a kernel touch a table row.
    long long free_mib = 0, free_slots = 0, park_rows = 0;
    // Step 8z Phase O1 (2): the OTHER seat ledger. The three above are the rows THIS lease parked and a refill owns;
    // these two count the rows a seat fill landed into mapped arena bytes that owned nobody -- the tail the first
    // fill never reached, and the spans whose parked record went stale. They are reported apart because one is a RAM
    // debt and the other is the arena closing. Both stay 0 until a fill runs, and a fill only runs on a banked arena
    // (FNX_L2_BANK_MIB>0) with FNX_L2_SEAT_FILL on, so a default run's status is the status it always was.
    long long seat_fill_rows = 0, seat_fill_mib = 0;
    double last_demote_ms = 0, last_promote_ms = 0;
    // FNX_L2_BANK_CLASS only (design 2.2): what the class row said the last time a demote priced one, shaped
    // "FREE:6,L2_COLD:36" with no spaces so it travels as one value of the status line, and how many of the youngest
    // banks the hot reservation covers. Empty / 0 with the knob off - the off line gains no character at all - and
    // "unpriced" with the knob on but no classed demote priced yet.
    std::string bank_cls;
    long long bank_cls_hot_banks = 0;
    // FNX_L2_BANK_CLASS only, and only once somebody has borrowed: who is holding banks right now, in the same
    // one-value-no-spaces shape ("img_core:6,clip:2"). Empty while nobody holds anything - before the first
    // demote that named a tenant, and in every run with the knob off - so the status line gains no character
    // for a caller that did not ask who is in the arena.
    std::string bank_tenants;
};

Status status();

// The arena allocation, in the shape setup() and preplan() already use: `*bytes` comes in as the ask and leaves as
// what the tier really has. With the knob off this is the old loop and nothing else - halve the ask until cudaMalloc
// takes it - so a run that did not ask for banks gets the byte-for-byte arena it always got, and returns false only
// when no ask of 2 GiB or more fit.
//
// With the knob on the ask is rounded down to whole banks and the banks are mapped one at a time. A tier that cannot
// do virtual allocations, a bank size the granularity will not divide, or a bank that will not map: all of them fall
// back to the plain loop rather than turning the tier off, and say why.
bool reserve(char** arena, size_t* bytes, int dev, std::string& why);

// give the arena back (a banked arena loses its address range too). Sets the caller's pointer to null.
void free_arena(char*& p);

// is this address the base of the banked arena? (setup() hands the preplan's arena to the tier without re-allocating
// it, and the registration is keyed by that base, so the handover needs nothing.)
bool owns(const void* p);

// What a demote or a promote cost, so the caller can report room in MiB instead of guessing. `freed_mib` is the bytes
// handed back on a demote and the bytes taken back on a promote; `met_target` says the ask was reached (on a promote:
// that every bank asked for came back, which is the difference between a finished promote and one the card cut short).
struct Outcome {
    bool ok = false;             // the call did what it could and left the tier consistent
    bool met_target = false;     // the ask - the MiB, or the banks - was fully satisfied
    bool pf_bypassed = false;    // the prompt path's streamed slots went too (demote) / are still out (promote)
    long long free_before_mib = 0, free_after_mib = 0;   // what the card reported free either side
    long long freed_mib = 0;     // demote: given back. promote: taken back
    long long banks = 0;         // banks moved by this call
    long long experts = 0;       // arena rows moved by this call
    long long ram_mib = 0;       // host RAM this lease is holding on top of what was there before
    double took_ms = 0;          // the call itself, so a slow card shows up somewhere
    std::string why;             // what stopped it, when something did
};

// Hand room on the tier back while the LLM keeps serving. `release_mib` overrides the ask with a fixed amount to
// take; `all` takes every bank that may go. `allow_pf_bypass` lets the prompt path's streamed slots go too (the pass
// then runs the ordinary 2080 Ti + host L3 prefill, which is what it did before M2b-1). A repeat of an ask the tier
// already satisfies takes nothing and says so - the caller may poll this.
//
// ok=false, with a `why`, when the ask cannot be met without losing a weight or risking the host: nothing moved, the
// LLM never stopped, and the tier is exactly as it was.
// `tenant` is a name for whoever is asking (FNX_L2_BANK_CLASS only): the demote records the banks it moved
// under that name, and a promote naming the same one hands them back. An empty tag - the tag every caller has
// always sent - records nothing, so the ledger stays silent until somebody identifies themselves.
Outcome demote(Model& m, long long target_free_mib, long long release_mib, bool all, bool allow_pf_bypass,
               const std::string& tenant = std::string());

// Bring the banks back. `restore_mib` takes the hottest banks up to that much; `all` (or a restore of 0) takes every
// bank that is down. A bank the card will not give back stops the walk where it is: what was mapped stays mapped, the
// experts that came back with it are live again, and the rest keep answering from L3. Never a crash - a tier that is
// only half restored still runs the LLM - but ok=false when the card gave back less than was asked, so a caller that
// wants the whole arena back knows to retry.
// `empty_slots` hands the banks back as seats that own nobody: the physical memory is mapped again, the rows this
// lease parked stay in L3 and stay counted by rows_out(), and not one weight is written - the seconds a bulk
// restore costs are the seconds the caller stopped. Call it through promote_empty(); the argument is here so the
// one implementation stays in one place.
// `tenant` names whoever is giving the banks back, and clears that name from the ledger once its last bank is
// home; empty, as always, says nothing and records nothing.
Outcome promote(Model& m, long long restore_mib, bool all, bool empty_slots = false,
                const std::string& tenant = std::string());

// Fill the empty seats a promote_empty() left, a few rows at a time, at a standstill: exactly the copy and the
// publish the promote does, without waiting for the whole arena. It takes the lease's own mutex with try_lock and
// returns 0 when a demote or a promote is crossing, so a decode boundary may call it and can never invert the
// lease -> table lock order. `max_rows` and `max_bytes` cap one call, so the fill costs the next token a bounded
// piece of one boundary and nothing else.
long long refill_parked(Model& m, int max_rows, long long max_bytes);

// ------------------------------------------------------------------ Phase O1 (2): filling the seats that own nobody
//
// refill_parked() brings back the rows THIS lease parked. That leaves two kinds of empty seat with nobody for them:
// the arena tail the first fill never reached, and any span whose parked record went stale when a trade gave the
// entry a seat of its own. fill_seats() fills exactly those, hottest row first, evicting and parking nothing, and
// converges by itself: each call lands a bounded handful until no seat is left that a row can fit into.
//
// The ranking is the caller's: `heat` is an nidx-wide pick/pool statistic (higher first), and null answers the
// arena's own coldness order -- the entry order setup() laid the rows in (l2_bank_pick.hpp:1-10). The selection
// itself -- smallest seat that fits, no overlap with a seated row or with a parked row's span, rows and bytes both
// capped -- is plan_seat_fill(), a pure function of the same header, so tools/l2_bank_pick_test.cpp grades the very
// arithmetic the card acts on.
//
// `supply` is where a row's bytes come from before the model's file is asked for them: a page-locked row the L3
// pool is holding right now costs zero file reads. It is a pair of callbacks because the pool's answer is a pin --
// the reference must outlive the copy and no other code may drop the row under it. Null, or an acquire that answers
// null, falls back to the model's own file (or the cut bank made for that row), which is the road refill walks for
// a clean-dropped row and never a second read of anything the refill is already reading.
//
// Returns the rows landed, and leaves `why` saying why it landed none: no banked arena, a lease or a hand-back
// crossing (try_lock, never a wait), a card that could not answer a row, or a pick map that refused the batch -- in
// every case with nothing half-written and the tier exactly as it was.
struct SeatSupply {
    // Hand back this card's slice of (layer, expert) as `*bytes` readable host bytes, or null. The reference, if
    // any, belongs to the acquire until the matching release -- the copy happens between the two.
    const char* (*acquire)(void* ctx, int layer, int expert, int card, size_t* bytes);
    void (*release)(void* ctx, int layer, int expert, int card, const char* row);
    void* ctx = nullptr;
};

long long fill_seats(Model& m, const unsigned long long* heat, int max_rows, long long max_bytes,
                     const SeatSupply* supply, std::string& why);

// Has this lease already handed the block containing `p` back to the host? A parked row's bytes live in a plain
// pageable block, and the prompt path reads them LATER than it latches them: prefill.cu:1610-1621 puts a table
// entry's value into the pass's own copy list, and stage_in issues that copy a layer at a time afterwards. A bank
// lease that lets such a block go while a round is still inside it shows up as a read fault at the head of the
// source range, inside libc's memcpy. The lease's release rule is what prevents that; this is the net under it, and
// the diagnosis when it fires. Takes no lock (the asker is a prompt pass), and answers "no" for a pass that never
// saw a bank move.
bool park_let_go(const void* p);

}  // namespace banks
}  // namespace l2
}  // namespace fnx
