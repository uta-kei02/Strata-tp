//  L2 in banks: which of the tier's banks a forced demotion takes back, and which arena rows go with them.
//
//  FNX_L2_BANK_MIB=N lays the arena out as fixed-size banks the tier can hand back one at a time, so a program that
//  needs room on the 5070 mid-run (a draw, an RW pass) gets exactly the MiB it asked for without the LLM stopping.
//  Which banks? The cold ones - and "cold" here is a fact the fill already left behind: setup() walks the hot list in
//  score order and stacks each expert's cards' slices at the next free byte (l2_offload.cu:2243-2267), so a bigger
//  at[] offset is a colder expert. No counter, no history: the arena layout is the heat map.
//
//  One expert's row is not one bank. slot_bytes per card, summed over the cards, is several hundred KiB and a bank is
//  tens of MiB, so a row straddles two or more banks, and a bank holds dozens of rows. A bank may go only when every
//  resident row crossing it may go too: half a row is worth nothing, and the other half would sit in a bank that
//  stayed mapped holding bytes nobody reads. So a bank's coldness is the WARMEST row crossing it (the smallest of
//  their coldnesses), and a bank crossed by a row this call refuses to drop cannot be picked at all.
//
//  Two edges of the arena get their own rule. A bank no resident row crosses - the tail the fill never reached, or
//  the room left under FNX_L2_RESERVE_GIB - costs nothing to take, so it goes first (+inf). A bank crossed only by
//  rows that are already gone is the same bank.
//
//  Nothing here touches CUDA, a Model, or a table: the row spans, their coldness and their droppability come in as
//  arrays, so tools/l2_bank_pick_test.cpp can prove the choice on a desk with no card in the machine.
#pragma once

#include <algorithm>
#include <cstddef>
#include <limits>
#include <stdexcept>        // Phase O1: the two new knobs catch what env_int() throws, so the header names what it uses
#include <utility>
#include <vector>

#include "env.hpp"            // Phase O1: the two new knobs are read here, so the engine and the desk test read one parser
#include "zero_boot.hpp"       // ... and their defaults answer FNX_ZERO_BOOT, which is what keeps classic untouched
#include "l2_bank_class.hpp"

namespace fnx {
namespace l2 {
namespace banks {

struct Bank {
    int id = -1;
    size_t off = 0, bytes = 0;
    bool resident = true;   // false: its physical memory is already handed back (demoted to L3)
};

// the arena's [0, total_bytes) cut into banks of bank_bytes, the last one no wider than what is left.
// An empty answer means the arena is one allocation after all (either number missing), which is exactly what
// FNX_L2_BANK_MIB=0 asks for.
inline std::vector<Bank> make_banks(size_t total_bytes, size_t bank_bytes) {
    std::vector<Bank> out;
    if (!total_bytes || !bank_bytes) return out;
    for (size_t off = 0, id = 0; off < total_bytes; off += bank_bytes, ++id) {
        Bank b;
        b.id = (int) id;
        b.off = off;
        b.bytes = bank_bytes < total_bytes - off ? bank_bytes : total_bytes - off;
        out.push_back(b);
    }
    return out;
}

// every bank an arena span [off, off+bytes) crosses, in increasing order. make_banks() lays the banks side by side
// with no gaps, so this is a scan of the window rather than a search.
inline std::vector<int> banks_of(const std::vector<Bank>& banks, size_t off, size_t bytes) {
    std::vector<int> hit;
    if (!bytes) return hit;
    const size_t end = off + bytes;
    for (const Bank& b : banks) {
        if (b.off >= end) break;
        if (b.off + b.bytes > off) hit.push_back(b.id);
    }
    return hit;
}

struct Sel {
    std::vector<int> banks;      // to hand back, coldest first
    std::vector<int> experts;    // the arena rows that go with them, ascending (each one's banks are all in `banks`)
    size_t freed_bytes = 0;      // bytes of physical tier memory this releases
    bool met_target = false;     // freed + what was already free reached the ask
};

// pick_banks(): the coldest banks that together reach `want_bytes`, given `headroom_bytes` of VRAM the caller has
// already (a tier that is only half full needs fewer banks than an idle one).
//
//   exp_off[e] / exp_bytes[e]  the arena row of expert e, as it is right now. A row that is not resident has
//                              exp_bytes[e] == 0 - it crossed into L3 already and buys nothing here.
//   cold[e]                    higher is colder (at[] itself will do, see above).
//   droppable[e]               this call is willing to take row e out of the arena: its bytes answer somewhere else
//                              afterwards, either because host RAM still holds them or because the original file can
//                              be read again. A resident row without such an answer pins its banks in place - that is
//                              the one thing that keeps a demotion from losing a weight.
//   all                        the full demotion: every bank that may go, whatever the ask.
//   cls[b]                     what kind of bytes bank b holds (l2_bank_class.hpp). Null (the default) means the
//                              tier has one tenant: the coldness key below is the only order, exactly as before.
//   through[b]                 non-null, and 1 where an outsider's payload has already streamed past bank b. Those
//                              banks leave before anything still being read (design 2.3, element 1).
//   max_foreign                how many banks a borrower (a teacher, a picture core, a distilled pass) may hold for
//                              one lease. -1 (the default) sets no ceiling at all.
//
// The ask is a stopping point, not a constraint on the choice: banks are taken strictly coldest-first until
// freed + headroom reaches it, so a partial demotion never pays for a warm row it did not need. An ask of 0 means
// "no room is needed": with `all` off nothing is taken at all, which is what a repeat of a satisfied request looks
// like. Dropping a row costs the whole row (its bytes answer somewhere else, all of them or not at all), so an
// expert that straddles two banks leaves its other bank holding unread bytes behind - room, not a hazard.
inline Sel pick_banks(const std::vector<Bank>& banks, const std::vector<size_t>& exp_off, const std::vector<size_t>& exp_bytes,
                      const std::vector<double>& cold, const std::vector<char>& droppable, size_t want_bytes,
                      size_t headroom_bytes, bool all, const unsigned char* cls = nullptr,
                      const unsigned char* through = nullptr, int max_foreign = -1) {
    Sel s;
    const size_t nexp = exp_off.size();
    const double never = -std::numeric_limits<double>::infinity();

    // one pass per bank: the rows crossing it, the warmest of them, and whether any of them refuses to go
    std::vector<double> key(banks.size(), std::numeric_limits<double>::infinity());
    std::vector<std::vector<int>> cross(banks.size());
    for (size_t e = 0; e < nexp; ++e) {
        if (!exp_bytes[e]) continue;
        const std::vector<int> hit = banks_of(banks, exp_off[e], exp_bytes[e]);
        for (int b : hit) {
            const double c = e < cold.size() ? cold[e] : 0.0;
            if (c < key[(size_t) b]) key[(size_t) b] = c;
            cross[(size_t) b].push_back((int) e);
            const bool may = e < droppable.size() && droppable[e];
            if (!may) key[(size_t) b] = never;
        }
    }
    // A bank crossed by nothing resident has no rows to lose, so its key stayed +inf and it leads the queue.
    // A bank some non-droppable row crosses has key -inf and can only be taken by nothing at all.
    std::vector<int> order(banks.size());
    for (size_t i = 0; i < order.size(); ++i) order[i] = (int) i;
    std::stable_sort(order.begin(), order.end(), [&](int a, int b) {
        if (!cls) {
            if (key[(size_t) a] != key[(size_t) b]) return key[(size_t) a] > key[(size_t) b];
            return a < b;   // equal coldness: the lower address first, so two calls decide the same way
        }
        // A classed pick orders by what lives in a bank, not by where it sits: spent external bytes first, then the
        // class dictionary, then the higher bank id (a zero boot lays its hottest rows down at offset 0, so the tail
        // of the arena is the part a borrower should get). The "no answer for a row" rule below still outranks all
        // of this: it is a refusal, not an order, and it is checked in the walk rather than here.
        const int ga = bankcls::through_gate(cls[(size_t) a], through && through[(size_t) a]);
        const int gb = bankcls::through_gate(cls[(size_t) b], through && through[(size_t) b]);
        if (ga != gb) return ga < gb;
        const int ra = bankcls::evict_rank(cls[(size_t) a]), rb = bankcls::evict_rank(cls[(size_t) b]);
        if (ra != rb) return ra < rb;
        return a > b;
    });

    std::vector<char> taken(banks.size(), 0), gone(nexp, 0);
    bankcls::ForeignBudget room = bankcls::budget(max_foreign);
    for (int id : order) {
        const Bank& b = banks[(size_t) id];
        if (!b.resident) continue;                       // already handed back; it cannot free a second time
        if (key[(size_t) id] == never) continue;         // a row this call will not drop lives across it
        if (cls) {
            // The model's hot band leaves only to a caller that asked for the whole arena, and an outsider's budget
            // stops at max_foreign banks. Neither one quits: the model's own overflow rows are still behind them, so
            // an outsider that cannot get its full ask still gets a narrower window instead of nothing.
            if (cls[(size_t) id] == bankcls::L2Hot && !all) continue;
            if (!room.may_take(cls[(size_t) id])) continue;
        }
        if (!all && (!want_bytes || headroom_bytes + s.freed_bytes >= want_bytes)) break;
        s.banks.push_back(id);
        if (cls) room.take(cls[(size_t) id]);
        s.freed_bytes += b.bytes;
        taken[(size_t) id] = 1;
        for (int e : cross[(size_t) id])
            if (e < (int) nexp && !gone[(size_t) e]) {
                gone[(size_t) e] = 1;
                s.experts.push_back(e);
            }
    }
    std::sort(s.experts.begin(), s.experts.end());
    // Every resident row that crosses a bank handed back is named here: a row whose bank went but that the caller
    // never hears about would keep a table pointer (relayout's ep_gu / ep_dn) into memory that no longer exists, and
    // the card would answer a router with an illegal access a layer later. A row's other banks may stay mapped
    // holding bytes nobody reads - stale bytes cost room, a stale pointer costs the run.
    for (size_t i = 0; i < banks.size(); ++i)
        if (taken[i])
            for (int e : cross[i])
                if (!gone[e]) {
                    s.banks.clear();
                    s.experts.clear();
                    s.freed_bytes = 0;
                    s.met_target = false;
                    return s;   // unreachable while the spans are honest; a caller that lied gets an empty pick
                }
    s.met_target = !want_bytes || headroom_bytes + s.freed_bytes >= want_bytes;
    return s;
}

// row_answer(): where one arena row's bytes will answer once its bank is handed back, and what that costs the host.
//
//   have_host[t]    this card's host copy is still there (FNX_L2_DROP_HOST never took it, or a lane left it)
//   slice_bytes[t]  what this card's half of the row weighs in the arena. Zero means "not measurable": a row of
//                   unknown width cannot be dropped at all, because the demote could not copy it down exactly.
//   file_ok[t]      the original model file can rebuild this card's slice byte for byte (the L4 lane)
//   allow_file      the caller accepts the L4 lane for this row
//
// Three answers exist, and the cheapest one that holds wins:
//   - nothing is missing: the row already answers from host RAM, so losing the bank costs the host nothing;
//   - park: the bank's bytes are written down into a plain pageable block the D2H step fills - exact, but it costs
//     MemAvailable;
//   - clean: with the file lane open and every missing slice rebuildable from it, nothing is parked at all - the
//     row is dropped on the spot and read back out of its own GGUF when it fires again or when the promote puts
//     the arena together. A CPU worker that misses while the row is down answers with the shared slot, so this
//     lane is the last resort, not the first.
//
// `one_shot` is the walk's shortcut: no card has a copy left, so the whole arena row goes down in a single D2H and
// each card's slice is addressed inside that block at its arena offset.
struct RowAnswer {
    bool may_drop = false;
    bool one_shot = false;
    bool clean = false;
    size_t park_bytes = 0;
};

inline RowAnswer row_answer(const std::vector<char>& have_host, const std::vector<size_t>& slice_bytes,
                            const std::vector<char>& file_ok, bool allow_file) {
    RowAnswer out;
    if (have_host.empty() || have_host.size() != slice_bytes.size()) return out;
    for (size_t t = 0; t < slice_bytes.size(); ++t)
        if (!slice_bytes[t]) return out;   // an unmeasurable slice pins its banks rather than guess at them
    bool have = false, missing = false, file_all = true;
    for (size_t t = 0; t < have_host.size(); ++t) {
        if (have_host[t]) {
            have = true;
            continue;
        }
        missing = true;
        if (t >= file_ok.size() || !file_ok[t]) file_all = false;
        out.park_bytes += slice_bytes[t];
    }
    out.may_drop = true;
    out.one_shot = missing && !have;
    out.clean = missing && allow_file && file_all;
    if (out.clean) out.park_bytes = 0;
    return out;
}

// dyn_may_trade(): may a live re-lay policy (FNX_L2_DYN=2's relay_picks, FNX_L2_2Q's boundary) move a row while the
// banks stand like this? No, as soon as one bank is out: the trader reads at[] as "arena byte offset", and a bank
// this lease unmapped has no physical memory behind its address at all. A write there is a silent corruption, a
// read a page fault - and neither shows up as an error the trader can see, because the address range stayed
// reserved on purpose so the decode CUDA Graphs never had to be rebuilt.
//
// This is the strict whole-arena answer, and it is still the right one for a caller that moves rows anywhere in the
// arena in one step. The two live policies no longer gate on it: they gate on the lease alone and ask about each
// seat they land on instead - mask_unmapped() takes the unmapped seats out of the placement table before either one
// reads it, span_live() answers again at the moment bytes move, and free_seats() only ever names mapped memory.
// That is what lets the tier keep trading (and keep filling the seats a promote left empty) behind a borrower that
// holds a handful of banks, which is the window in which this function says no to everything.
//
// A run that never demoted has every bank resident, so this says yes exactly as loud as it always did.
inline bool dyn_may_trade(const std::vector<Bank>& banks) {
    for (const Bank& b : banks)
        if (!b.resident) return false;
    return true;
}

// any_down(): is part of the arena unmapped right now? The two live re-lay policies used to answer this with
// rows_out() and stop trading for the whole lease, which also stopped them for the hours a borrow left a few banks
// out while the rest of the tier kept serving. They ask this instead, and mask what they cannot touch (below).
inline bool any_down(const std::vector<Bank>& banks) {
    for (const Bank& b : banks)
        if (!b.resident) return true;
    return false;
}

// bank_index_of(): which bank an arena offset falls in, -1 outside the arena. make_banks() lays the banks side by
// side and every bank but the last is exactly bank_bytes wide, so the id is one division - no search, no map.
inline int bank_index_of(const std::vector<Bank>& banks, size_t off) {
    if (banks.empty() || !banks[0].bytes) return -1;
    const Bank& last = banks.back();
    if (off >= last.off + last.bytes) return -1;
    const size_t id = off / banks[0].bytes;
    return id < banks.size() ? (int) id : (int) banks.size() - 1;
}

// span_live(): may a kernel or a copy engine touch the arena span [off, off+bytes) right now? Only while every bank
// it crosses is mapped. The address range stays reserved on purpose (a demote must not rebuild the decode graphs),
// so nothing faults here - an unmapped span answers with whatever the card last wrote, which is why a trader that
// publishes into one loses a weight in silence.
inline bool span_live(const std::vector<Bank>& banks, size_t off, size_t bytes) {
    if (!bytes) return true;
    if (banks.empty()) return true;   // one allocation: nothing was ever handed back
    for (int id = bank_index_of(banks, off); id >= 0 && (size_t) id < banks.size(); ++id) {
        const Bank& b = banks[(size_t) id];
        if (b.off >= off + bytes) break;
        if (!b.resident) return false;
    }
    return true;
}

// mask_unmapped(): copy a placement table and set every entry whose arena offset lies in a bank the lease unmapped
// to -1, which is the table's own way of saying "no seat". A live policy reads at[] as a seat, so this is the one
// edit that makes it safe to keep trading while part of the arena is out: a parked row's entry already reads -1,
// and an entry this call masks can be neither a victim nor a target. Returns how many entries went out of the
// table - 0 for an all-resident arena, which is every run that never called demote.
inline size_t mask_unmapped(const std::vector<Bank>& banks, const long long* at, size_t n, std::vector<long long>& out) {
    out.clear();
    if (!at || !n || banks.empty() || !banks[0].bytes) return 0;
    bool down = false;
    for (const Bank& b : banks)
        if (!b.resident) { down = true; break; }
    if (!down) return 0;
    out.assign(at, at + n);
    size_t masked = 0;
    for (size_t i = 0; i < n; ++i) {
        const long long v = out[i];
        if (v < 0) continue;
        const int id = bank_index_of(banks, (size_t) v);
        if (id >= 0 && !banks[(size_t) id].resident) {
            out[i] = -1;
            ++masked;
        }
    }
    return masked;
}

// FreeSeat: mapped arena bytes that own nobody. promote(mode="empty") hands a bank's memory back and deliberately
// does not write the demoted weights into it - the seconds that bulk copy costs are the seconds the LLM waits - so
// the bank comes back as one or more seats a hot L3 row may move into. `off` is an arena offset, `bytes` the run of
// unclaimed bytes from there.
struct FreeSeat {
    size_t off = 0, bytes = 0;
};

// free_seats(): the unclaimed runs inside the banks that are mapped, given what does claim bytes. `claimed` is any
// list of {arena offset, length} pairs, in any order, and may overlap itself; everything outside a claim inside a
// resident bank is free. Down banks answer with nothing - their memory is the card's, not the arena's - and an
// arena with no banks at all answers with nothing either, because then nobody ever emptied one.
//
// First-fit, lowest address first: with no victim to evict there is no coldness to rank, and a fixed order is what
// lets the CPU test and the card agree on the same answer.
inline std::vector<FreeSeat> free_seats(const std::vector<Bank>& banks,
                                        const std::vector<std::pair<size_t, size_t>>& claimed) {
    std::vector<FreeSeat> out;
    std::vector<std::pair<size_t, size_t>> runs;
    for (const std::pair<size_t, size_t>& q : claimed)
        if (q.second) runs.push_back(q);
    if (runs.empty()) return out;
    std::sort(runs.begin(), runs.end());
    // Merge the claims once, so a row that straddles two banks (or two claims that touch) leaves one hole, not two.
    // The merged list is {first byte, one past}: a run that grew in place used to leave a length in the same field
    // it had just stored an end in, and the bank walk below reads that field as an end - so the LAST claim of every
    // merged run was read as ending before it began and cut no bank at all. Converting on the way in is what makes
    // the answer the desk test and the card agree on.
    std::vector<std::pair<size_t, size_t>> solid;   // {first byte, one past}
    for (const std::pair<size_t, size_t>& q : runs) {
        const size_t end = q.first + q.second;
        if (!solid.empty() && q.first <= solid.back().second) {
            if (end > solid.back().second) solid.back().second = end;
            continue;
        }
        solid.push_back({q.first, end});
    }
    for (const Bank& b : banks) {
        if (!b.resident) continue;
        size_t at = b.off;
        for (const std::pair<size_t, size_t>& q : solid) {
            if (q.first >= b.off + b.bytes) break;
            if (q.second <= at) continue;
            if (q.first > at && q.first - at) out.push_back({at, q.first - at});
            at = q.second > at ? q.second : at;
            if (at >= b.off + b.bytes) break;
        }
        if (at < b.off + b.bytes) out.push_back({at, b.off + b.bytes - at});
    }
    return out;
}

// seat_fits(): the only gate a free seat has. Filling it evicts nothing and parks nothing, so heat does not have to
// beat a victim's heat - the newcomer just has to fit, and the answer must be finite bytes the tier can hold.
inline bool seat_fits(const FreeSeat& seat, size_t need) {
    return need && seat.bytes >= need;
}

// seat_is_claimed(): does something own this span already? A fill and a promote can both eye the same bytes: the
// first one to publish owns them, and the other must keep the row in L3 rather than put two experts behind one
// weight. `table` is the same {offset, length} list free_seats() was built from.
inline bool seat_is_claimed(const std::vector<std::pair<size_t, size_t>>& table, size_t off, size_t bytes) {
    if (!bytes) return true;
    const size_t end = off + bytes;
    for (const std::pair<size_t, size_t>& q : table)
        if (q.second && q.first < end && q.first + q.second > off) return true;
    return false;
}

// park_is_stale(): the held host block for a demoted row may go as soon as the entry has been given a seat of its
// own - a re-lay filled it, or a restore put the row back - because then this record is the only thing left calling
// those bytes ours. While the answer is no, the row stays owned by L3 and rows_out() keeps counting it, which is
// what holds the prefill staging safety valve closed (Xid 31).
inline bool park_is_stale(long long at_now) {
    return at_now >= 0;
}

// RowHome: where one expert row's bytes are for the pass that is being planned, and - the point of the whole enum -
// whether a Turing kernel is allowed to read them in place. The prefill table builder (prefill.cu:1583-1639) walks
// this decision per row; the fault that FNX_L2_BANK_MIB's first live run hit was a row that answered "the table
// still points at the pinned copy" when the drop had already freed it (Xid 31 FAULT_PDE, VIRT_READ).
//
//   slot      the row sits in one of the card's own first-tier slots: device bytes, always readable
//   tier      the 5070 streams or holds it, so the entry is masked out of the card's jobs and never read
//   stage     lifted into the pass's device stage by a copy engine: device bytes, always readable
//   in_place  the card reads its own host copy where the table points - legal only while that copy is mapped pinned
//   none      nobody holds readable bytes: the pass must refuse this row by name, not fault on it later
//
//   slot            this row took a first-tier slot this pass (p.slot_h[i] >= 0)
//   tier_takes      the tier planned a slot for it (pf_tier && l2::pf::take(i))
//   host_copy       the card still owns a page-locked copy of its slice (w.ec_host_gu / _dn both non-null)
//   parked          a lease parked the bank, so L3 (w.cpu_host_gu / _dn) holds the bytes and a copy engine can lift them
//   ram_room        a stage row is still free for a row with its own host copy (k < fit)
//   park_room       a stage row is still free for a row the lease parked (k < room)
enum class RowHome { Slot, Tier, Stage, InPlace, None };

inline RowHome row_home(bool slot, bool tier_takes, bool host_copy, bool parked, bool ram_room, bool park_room) {
    if (slot) return RowHome::Slot;
    if (tier_takes) return RowHome::Tier;
    if (host_copy && ram_room) return RowHome::Stage;
    if (!host_copy && parked && park_room) return RowHome::Stage;
    // A row with no copy of its own has exactly one way left, and reading the table where the drop left a freed
    // pointer is not it: it is named and the request is refused instead.
    if (!host_copy) return RowHome::None;
    return RowHome::InPlace;
}

// may_deref_gpu(): is a kernel allowed to read this answer? Everything but `none` is either device bytes or a copy
// engine's destination; `in_place` is only reached for a row that still owns a mapped host copy (see above).
inline bool may_deref_gpu(RowHome h) { return h != RowHome::None; }

// ------------------------------------------------------------------ Phase O1 (1): which lane a demote prices FIRST
//
// One more number lives here for the same reason the lane order does: the arena a banked tier really takes.
// reserve() in l2_banks.cu rounds the setup() budget DOWN to a whole number of banks, and that rounding is the one
// thing standing between FNX_L2_BANK_MIB=128 and the two-tier VRAM contract (src/l2_defer.hpp) quietly losing its
// bed. A desk has to grade the arithmetic the card acts on rather than a copy of it, which is what the Phase O1
// phases of tools/lifecycle_sim_test.cpp are for.
//
// setup() halves its ask down to 2 GiB before it gives up on a card (l2_banks.cu's MIN_ARENA, :64). Named here so
// the rounding below, the reserve() that calls it and the desk test read ONE number.
inline constexpr size_t kMinArenaBytes = (size_t) 2048ull * (1ull << 20);

// The arena a banked tier takes: the budget rounded DOWN to a whole number of banks.
//
// DOWN is the whole point. What an arena may ask for is the two-tier contract's envelope -- free VRAM, minus the
// reservation the growth loop was promised, minus this tier's own later asks -- so a rounding that GREW the arena
// would take bytes nobody had priced, and the 1,536 MiB floor the distill loop fail-closes on would be breached by
// a bank rather than by a consumer. Rounding down can only leave MORE free, and make_banks() tiles exactly what is
// left of it, end to end.
//
// 0 answers when the whole banks left are smaller than the arena's own floor -- fewer banks of this size than an
// arena has to be -- so banking buys nothing and the caller keeps the single allocation it always had. A card too
// small for banks is a tier that works, not a tier switched off by its own knob.
inline size_t bank_logical_bytes(size_t ask_bytes, long long bank_mib) {
    if (bank_mib <= 0) return ask_bytes;   // FNX_L2_BANK_MIB off: one allocation, exactly the build that never had banks
    const size_t bank = (size_t) bank_mib * (1ull << 20);
    if (!bank) return ask_bytes;
    const size_t whole = ask_bytes / bank * bank;
    return whole < kMinArenaBytes ? 0 : whole;
}

// demote() has always priced its rows twice at most: once with the file lane SHUT (a card that lost its host copy
// gets a pageable park block, so the row answers exactly and the HOST pays the bytes), and only when that lane
// cannot reach the ask, once with it OPEN (a row the model's own GGUF rebuilds costs the host nothing at all -
// l2_banks.cu's L4 lane). That order is right for a run that page-locked its host copies at load. It is backwards
// for a zero boot: FNX_ZERO_BOOT never locked most of those rows in the first place, so pricing it parked-first
// buys a RAM duplicate of bytes the file was going to answer a moment later - the duplicate the whole zero boot
// exists to avoid (l3_pool.hpp:1-12, docs/step8_zeroboot_cluster_prefetch_and_coding_design.md).
//
// FNX_L2_BANK_CLEAN_FIRST: 1 = price the open-file lane first, so a rebuildable row goes clean (Lane.blk_bytes == 0,
// nothing malloced, Host RAM delta 0) and only an unrebuildable one is ever parked. The default is fnx::zero_boot():
// a classic run keeps the park-first order it has always had, byte for byte. Retreat: this knob to 0, or
// FNX_L2_DEMOTE_ALLOW_FILE=0 to shut both lanes. With FNX_L2_BANK_MIB=0 (the default) there is no banked arena and
// demote() never runs at all, so a run that never asked for banks sees none of this.
inline bool clean_lane_first() {
    const long long def = fnx::zero_boot() ? 1 : 0;
    long long v = def;
    try {
        v = env_int("FNX_L2_BANK_CLEAN_FIRST", def);
    } catch (const std::exception&) {
        v = def;   // an unparseable value keeps the default, like every other FNX_* switch here
    }
    return v != 0;
}

// The order demote() walks its pricings in. The return value is how many entries were written: ONE when the file
// lane is shut for this call (one pricing to try, exactly as every build before this one had), TWO when both lanes
// are open. Nothing else about a pricing changes, so a clean-first run reaches the same ask with the same banks --
// it just pays no park block for the rows the file can answer.
inline int lane_probe_order(bool file_allowed, bool clean_first, int order[2]) {
    if (!file_allowed) {
        order[0] = 0;
        return 1;
    }
    order[0] = clean_first ? 1 : 0;
    order[1] = clean_first ? 0 : 1;
    return 2;
}

// ------------------------------------------------------------------ Phase O1 (2): filling the seats that own nobody
//
// free_seats() names mapped arena bytes that no entry claims: the tail the fill never reached, and every span a
// promote in mode="empty" handed back without writing anybody into it. Two of those are different problems.
//
//   * a row this lease PARKED (its record is still in the parked list) has a refill that knows its old offsets, its
//     held block, and its exact bytes: that is banks::refill_parked(), and it stays the priority, because a parked
//     row's RAM is being paid for right now;
//   * a row that is merely not resident - the arena tail, or a record that went stale when a trade gave the entry a
//     seat of its own - has no refill at all. Nothing put it back, so the seat stayed empty while the tier traded
//     somebody else's expert into it at the cost of a victim. This is the half Phase O1 wires: fill it with the
//     hottest row that FITS, evicting and parking nothing, until the seats close by themselves.
//
// FNX_L2_SEAT_FILL: the retreat knob. The default is fnx::zero_boot() again, so classic never enters this branch;
// 0 with the zero boot on answers "no seat fill" and every path is the one it was.
// FNX_L2_BANK_SEAT_FILL_ROWS / _MIB: one call's caps, so the fill costs the next token a bounded piece of one
// standstill (8 rows / 256 MiB by default, clamped to 64 rows / 2 GiB). The turn-boundary re-lay caps itself with
// its own FNX_L2_DYN_N / FNX_L2_DYN_FILE_N instead, and passes THOSE numbers in.
inline bool seat_fill_on() {
    const long long def = fnx::zero_boot() ? 1 : 0;
    long long v = def;
    try {
        v = env_int("FNX_L2_SEAT_FILL", def);
    } catch (const std::exception&) {
        v = def;
    }
    return v != 0;
}

inline int seat_fill_rows_cap() {
    long long v = 8;
    try {
        v = env_int("FNX_L2_BANK_SEAT_FILL_ROWS", 8);
    } catch (const std::exception&) {
        v = 8;
    }
    if (v < 0) v = 0;
    if (v > 64) v = 64;
    return (int) v;
}

// The byte cap in BYTES, the way refill_parked() takes its argument -- the caller multiplies, so no unit is guessed
// twice (the M2 Bug A was exactly one header answering GiB under a name every reader read as MiB).
inline long long seat_fill_bytes_cap() {
    long long v = 256;
    try {
        v = env_int("FNX_L2_BANK_SEAT_FILL_MIB", 256);
    } catch (const std::exception&) {
        v = 256;
    }
    if (v < 0) v = 0;
    if (v > 2048) v = 2048;
    const long long MIB = 1024LL * 1024LL;
    if (v > (std::numeric_limits<long long>::max() / MIB)) return std::numeric_limits<long long>::max();
    return v * MIB;
}

// The door, said once so every caller and the desk test agree: a seat fill may run on a banked arena only, and only
// while nobody holds a bank lease. Inside a lease the bank table is being rewritten -- a seat could go unmapped
// between the plan and the copy -- and the lease is exactly the moment demote() and promote() own the tier
// (l2_naturalize.hpp:602-617 closes the native bake the same way, and l2_offload.cu's boundary() the same way).
inline bool seat_fill_may_run(bool banks_on, bool lease_held) {
    return banks_on && !lease_held && seat_fill_on();
}

// One row the plan wants to land: the entry, the arena offset it fits at, and the whole arena row's width.
struct SeatFill {
    size_t i = 0, off = 0, need = 0;
};

// The seats a fill may use. free_seats() names holes RELATIVE to a claim list, so an arena in which every row is
// down -- claims empty -- answers "no seats" although every mapped bank is one seat. This wrapper closes that edge
// and otherwise IS free_seats(), so the desk test and the card keep agreeing seat for seat.
inline std::vector<FreeSeat> seat_census(const std::vector<Bank>& banks,
                                         const std::vector<std::pair<size_t, size_t>>& claimed) {
    std::vector<std::pair<size_t, size_t>> real;
    for (const std::pair<size_t, size_t>& q : claimed)
        if (q.second) real.push_back(q);
    if (!real.empty()) return free_seats(banks, real);
    std::vector<FreeSeat> out;
    for (const Bank& b : banks)
        if (b.resident && b.bytes) out.push_back({b.off, b.bytes});
    return out;
}

// plan_seat_fill(): the ranking and the caps, with no CUDA, no Model and no clock in sight.
//
//   at[i] >= 0        the entry is already seated: it is not a candidate, and nothing here ever moves it
//   parked[i]         this lease answers the row from L3 and refill_parked() owns its return -- a parked row is
//                     NEVER landed into a second seat while its own record still names the first one
//   width_of_layer[l] the arena row's width, from the SAME row_span() measurement a demote prices with; 0 means
//                     "unmeasurable", and an unmeasurable row is never seated on a guess
//   heat              the caller's ranking (picks statistics, l3 heat): higher first. Null answers entry order,
//                     which is the arena's own coldness order (l2_bank_pick.hpp:1-10) and the answer a run with no
//                     statistics yet gets at a standstill. NAMED, and a row that ranking puts at 0, is NOT wanted:
//                     the caller has the statistics and said so, and a seat fill costs a read of the model for every
//                     row it lands. relay_picks() zeroes the rows a card answers from its own VRAM, exactly the way
//                     its 1-for-1 trade's may_be_newcomer excludes them
//   claimed           every span that owns bytes INCLUDING the parked rows' spans, so a newcomer cannot land on
//                     bytes a refill is about to write back
//
// The smallest seat that fits wins, lowest address on a tie: a wide seat stays wide for the row that needs it, and
// the same inputs always produce the same plan. Rows and bytes both cap one call, and a row that does not fit in
// what is left is skipped rather than taken "just this once".
inline size_t plan_seat_fill(const std::vector<Bank>& banks, const std::vector<std::pair<size_t, size_t>>& claimed,
                             const long long* at, size_t nidx, const std::vector<char>& parked,
                             const std::vector<size_t>& width_of_layer, long long nexp,
                             const unsigned long long* heat, int max_rows, long long max_bytes,
                             std::vector<SeatFill>* out) {
    if (out) out->clear();
    if (!at || !out || nidx == 0 || nexp <= 0 || max_rows <= 0 || max_bytes <= 0) return 0;
    std::vector<FreeSeat> seats = seat_census(banks, claimed);
    if (seats.empty()) return 0;

    std::vector<size_t> cand;
    for (size_t i = 0; i < nidx; ++i) {
        if (at[i] >= 0) continue;
        if (i < parked.size() && parked[i]) continue;
        if (heat && !heat[i]) continue;   // named ranking, no heat: not wanted this look, so not worth a read
        const size_t l = i / (size_t) nexp;
        if (l >= width_of_layer.size() || !width_of_layer[l]) continue;
        cand.push_back(i);
    }
    if (cand.empty()) return 0;
    if (heat) {
        std::stable_sort(cand.begin(), cand.end(), [&](size_t a, size_t b) {
            if (heat[a] != heat[b]) return heat[a] > heat[b];
            return a < b;
        });
    }

    long long used = 0;   // BYTES, the unit the caller passed in: seat_fill_bytes_cap() multiplied, so nothing converts here
    for (size_t i : cand) {
        if ((int) out->size() >= max_rows || used >= max_bytes) break;
        const size_t need = width_of_layer[i / (size_t) nexp];
        if (!need || used + (long long) need > max_bytes) continue;   // the cap is a cap, not a "one row anyway"
        size_t best = seats.size();
        for (size_t k = 0; k < seats.size(); ++k)
            if (seat_fits(seats[k], need) && (best == seats.size() || seats[k].bytes < seats[best].bytes)) best = k;
        if (best == seats.size()) continue;
        out->push_back({i, seats[best].off, need});
        seats[best].off += need;
        seats[best].bytes -= need;
        used += (long long) need;
    }
    return out->size();
}


}   // namespace banks
}   // namespace l2
}   // namespace fnx
