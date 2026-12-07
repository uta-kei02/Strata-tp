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
#include <vector>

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
//
// The ask is a stopping point, not a constraint on the choice: banks are taken strictly coldest-first until
// freed + headroom reaches it, so a partial demotion never pays for a warm row it did not need. An ask of 0 means
// "no room is needed": with `all` off nothing is taken at all, which is what a repeat of a satisfied request looks
// like. Dropping a row costs the whole row (its bytes answer somewhere else, all of them or not at all), so an
// expert that straddles two banks leaves its other bank holding unread bytes behind - room, not a hazard.
inline Sel pick_banks(const std::vector<Bank>& banks, const std::vector<size_t>& exp_off, const std::vector<size_t>& exp_bytes,
                      const std::vector<double>& cold, const std::vector<char>& droppable, size_t want_bytes,
                      size_t headroom_bytes, bool all) {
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
        if (key[(size_t) a] != key[(size_t) b]) return key[(size_t) a] > key[(size_t) b];
        return a < b;   // equal coldness: the lower address first, so two calls of the same ask decide the same way
    });

    std::vector<char> taken(banks.size(), 0), gone(nexp, 0);
    for (int id : order) {
        const Bank& b = banks[(size_t) id];
        if (!b.resident) continue;                       // already handed back; it cannot free a second time
        if (key[(size_t) id] == never) continue;         // a row this call will not drop lives across it
        if (!all && (!want_bytes || headroom_bytes + s.freed_bytes >= want_bytes)) break;
        s.banks.push_back(id);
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
// A run that never demoted has every bank resident, so this says yes exactly as loud as it always did.
inline bool dyn_may_trade(const std::vector<Bank>& banks) {
    for (const Bank& b : banks)
        if (!b.resident) return false;
    return true;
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
