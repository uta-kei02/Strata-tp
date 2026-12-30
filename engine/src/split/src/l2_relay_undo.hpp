//  Which way a re-lay's undo may read a row back, and who may be asked to trade at all.
//
//  A re-lay (l2_offload.cu's relay_picks()) moves a newcomer's bytes into the arena row a victim leaves behind. With
//  FNX_L2_DROP_HOST the tier gave its page-locked RAM copies back, so the victim's bytes take over the row the
//  newcomer was read from. Give any step after that up and the undo has to read the newcomer's bytes back OUT OF THE
//  ARENA ROW and write them where they came from - and the arena is the tier's own memory: banked, with every bank's
//  access set to the device only (l2_banks.cu:167-190 map_bank()), so nothing in the process can read those addresses
//  from a CPU. What the 8010 run died of, three times on 2026-12-17, is exactly that: a READ fault at the head of a
//  source range inside libc's memcpy, on the request thread, each time right after a bank demote - the run's state
//  was partial_l3, which is what put enough parked rows in front of a failure exit for the undo to be reached at all.
//
//  So the question per destination is not "memcpy or cudaMemcpy" by habit; it is decided by what the SOURCE is. A
//  byte range the arena owns goes over the copy engine (cudaMemcpy DeviceToHost, on the tier's context, the same
//  pairing every other step of that file already uses). A byte range in host memory - a page-locked row, or a bank
//  lease's park block - stays a plain memcpy. A source the arena owns never goes to a CPU, and the route function
//  below is what makes that a checked answer instead of a caller's assumption.
//
//  The other half is why a parked row may not be a newcomer in the first place. A demote holds a row's bytes in the
//  lease's own pageable block and points the cards' host entries at them (l2_banks.cu:1536-1553), then sets the
//  tier's seat to -1. So with FNX_L2_DROP_HOST a parked row still looks to a re-lay like "an outside expert with a
//  pair of host rows" - while the memory behind those rows is the lease's to release, and the entries themselves are
//  the lease's to hand back. Adopting such a row would copy over memory that can go away under it, write the victim's
//  bytes into the lease's parked copy, and leave the lease's ledger naming an entry somebody else now owns. The 2Q
//  boundary stopped doing that the same way (l2_offload.cu:1975 hands banks::holds_row() to hand_back_land()); this
//  is the relay's turn, at the pick and at the hand-over.
//
//  Everything here is decision logic with no CUDA, no allocation and no global state, so a CPU desk test drives the
//  whole table (tools/l2_relay_undo_test.cpp). What a caller does with the answers is exercised on a card.
#pragma once

#include <cstddef>

namespace fnx {
namespace l2 {
namespace relay {

// Does p name a byte inside the half-open span [base, base + bytes)? Null-safe on both sides - no base, no pointer,
// or an empty span says no. The head is what classifies a copy source here: a range that STARTS inside a span was
// addressed by whoever owns it, whatever its length, and a source that starts just outside it belongs to somebody
// else. Both edges are checked separately by the desk test.
inline bool names_span(const void* base, size_t bytes, const void* p) noexcept {
    if (!base || !p || bytes == 0) return false;
    const char* b = static_cast<const char*>(base);
    const char* q = static_cast<const char*>(p);
    return q >= b && q < b + bytes;
}

// How one destination's bytes may be read back, or whether anything may be read at all.
//   Dma  - the source is the tier's own arena: only the copy engine can read it.
//   Cpu  - the source is host memory: a plain memcpy is right.
//   Skip - there is nothing this pair can read back: the row it sat on has no seat, or its seat sits inside a bank
//          the card has handed back, so both the read-back and the restore would be addressed into memory the tier
//          does not hold. The pair is left where it landed rather than guessed at.
enum class Route { Skip, Dma, Cpu };

struct Decision {
    Route route = Route::Skip;
    const char* why = "";   // empty when the route needs no explanation
};

// Is a seat something a copy may be addressed through at all - a real offset, into a span the card still maps? The
// ledger owns the second half (only it knows which banks are up), and a seat of -1 is what a demote leaves behind.
// Both halves are asked before a WRITE into the arena as well as before a read back, so the two can never disagree
// about when a row has stopped being real.
inline bool seat_is_real(long long seat, bool seat_live) noexcept { return seat >= 0 && seat_live; }

// The undo's one question, in the order the answers matter: first whether the seat is real at all, then whether the
// span it names is still mapped, and only then what kind of memory the source is. `seat_live` is the caller's answer
// from the bank ledger (banks::span_live over this row's span), because only the ledger knows which banks are up.
inline Decision put_back_route(const void* arena, size_t arena_bytes, long long seat, bool seat_live,
                               const void* src) noexcept {
    Decision d;
    if (seat < 0) {
        d.why = "the victim's row has no seat to read back from";
        return d;
    }
    if (!seat_is_real(seat, seat_live)) {
        d.why = "the victim's seat sits in a bank the card has handed back";
        return d;
    }
    if (!src) {
        d.why = "the row an undo would read is not addressed";
        return d;
    }
    if (names_span(arena, arena_bytes, src)) {
        d.route = Route::Dma;   // the arena is device-side memory: the copy engine reads it
        return d;
    }
    d.route = Route::Cpu;   // a page-locked row or a lease block: host memory, so the CPU may read it
    return d;
}

// Every fact a candidate has to answer before a re-lay may take its row. One of them false and the entry is simply
// not a trade partner this pass - the next candidate answers instead, and not one byte moves.
struct NewcomerFacts {
    bool resident = false;     // the tier holds it already (an arena seat): then it is a victim, never a newcomer
    bool wanted = false;       // it was picked at all over the window being traded on
    bool holds_slot = false;   // a first-tier slot holds its weights: those bytes are the card's, not this tier's to take
    bool ram_pair = false;     // a host row a copy can be read from, on every card
    bool parked = false;       // a bank lease answers this row from L3: those "host rows" are the lease's park block
    // FNX_ZERO_BOOT (Step 8z, 2026-12-30): such a run has no page-locked host rows at all - model.cpp leaves
    // cpu_host_gu / cpu_host_dn null for every expert - so `ram_pair` alone leaves the tier not one candidate. The
    // 8010 grow run said exactly that: "0 outside with a RAM copy", and a dry-run of 0 pairs over 2,110,84 picks.
    // `file_pair` says the row is answerable the other way: the model's own file can be read into it, card slice by
    // card slice, exactly as the idle refill already does (l2_offload.cu's idle_fill). A row whose weights a
    // first-tier VRAM slot holds is still refused, by holds_slot and not by this one, and nothing is ever written to
    // host memory on this path - so the classic run, whose answer is ram_pair, does not change one byte.
    bool file_pair = false;
};

// One candidate's one answer: `ram_pair` is the trade a classic run has always made, `file_pair` the same seat moved
// by bytes read out of the model's file instead. The two are never both true in practice - a zero boot has no RAM
// copies to trade - and either one is enough to move a row.
inline bool may_be_newcomer(const NewcomerFacts& f) noexcept {
    return !f.resident && f.wanted && !f.holds_slot && (f.ram_pair || f.file_pair) && !f.parked;
}

// Where an admitted newcomer's bytes will come from: false out of its page-locked host rows, true out of the file.
// Asked of a candidate may_be_newcomer() has already admitted; anything else has no bytes to move at all.
inline bool bytes_come_from_the_file(const NewcomerFacts& f) noexcept {
    return may_be_newcomer(f) && !f.ram_pair && f.file_pair;
}

// May the row an expert leaves behind be handed to another row - the card's table entry and the host mirror that
// follows it? Not while a bank lease still answers it: the pointer is the lease's, and the lease recorded the
// ENTRY's address (l2_banks.cu:1543-1544) so it can hand it back on its own schedule. Whoever adopted it would read
// memory the lease is free to let go, and the lease would hand back an entry that names somebody else's row.
inline bool may_hand_over_row(bool parked_now) noexcept { return !parked_now; }

// May this resident row be the one a newcomer takes over? Not while the fold ledger is carrying a difference for it:
// the tier ADDS that difference onto whatever stands in the row (delta_apply.hpp adds, it never replaces), so
// overwriting the bytes under a live entry would add one expert's difference to another expert's weights. Off the
// fold - no entry, or FNX_PF_DELTA_FOLD unset - every resident row answers exactly as it always did.
inline bool may_be_victim(bool fold_holds_row) noexcept { return !fold_holds_row; }

// Does a first-tier (L1) seat answer this row for good, so the tier below must not offer it a second copy? Two tables
// can say so and they answer differently. `seat_says` is the card's own slot table: the loader's host snapshot
// (model.hpp:242) or the live device one, whichever the caller could read. `plan_says` is the cards' SEAT PLAN -- each
// pool's capacity spent in the profile's hot order (l2_fill_order.hpp's mark_l1_owned), the set the loader fills.
//
// A run with FNX_ZERO_BOOT seats nothing at load, so its snapshot is all -1 for the whole run while its idle refill
// writes only the live tables (engine.cu:1700-1706); asking the snapshot alone printed "0 held by a first-tier slot
// for good" on the 8010 grow run of 2026-12-30 over rows the 2080 TIs answered. So the plan counts as well, and only
// there: with FNX_ZERO_BOOT off this is `seat_says` byte for byte, which is what every classic run has always used.
inline bool held_by_a_first_tier_seat(bool zero_boot, bool plan_says, bool seat_says) noexcept {
    return seat_says || (zero_boot && plan_says);
}

}  // namespace relay
}  // namespace l2
}  // namespace fnx
