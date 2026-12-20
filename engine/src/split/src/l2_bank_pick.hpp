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
#include <utility>
#include <vector>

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

}   // namespace banks
}   // namespace l2
}   // namespace fnx
