// A layer wider than one streamed slot: which run of slots it owns, and which earlier layer it has to wait for.
//
// A tier pass cuts its streamed-expert envelope into nslot slots of slot_bytes each (l2_pf.cu's split_slots) and has
// always given layer l exactly slot l % nslot. That is right for a layer whose streamed rows fit one slot, and wrong
// for every layer that does not: the take stopped at the first row that would run past the end of the slot, and the
// rest of the layer went back to the cards, where the stage had no seat left for them either. The measured model cuts
// rows of 0.7202 .. 1.2695 MiB per card, so a 512 row layer is 368.8 .. 650.0 MiB per card and 43 of its 48 layers
// overflow a 384 MiB card stage; read from both cards together, layer 47 alone (1300.0 MiB) overflows one 1162 MiB
// slot. The first row nobody could answer on the measured pass was layer 31's expert 279, and a 384 MiB stage seats
// 370 rows of that width - so 279 is the count of rows that had somewhere to live, not the count the stage could
// seat. Which of the three rooms ran out there is now printed instead of guessed (prefill.cu). The slot count and
// width themselves come out of split_slots at run time.
//
// A layer may instead own a RUN of consecutive slots. Everything here is arithmetic, so a desk grades it with no card
// in sight; l2_pf.cu turns the answer into addresses and events.
//
//   * one run, never two: a layer's slots are consecutive and never wrap the end of the envelope. One fill then lands
//     in one contiguous byte range, so an expert's copy stays one copy (a wrapped run would have to split it).
//   * the cursor only moves forward: a layer takes the run at the cursor, and when that run would pass the end of the
//     envelope the cursor restarts at slot 0. Nothing is reserved past a layer and nothing is taken from one already
//     placed, so two live layers share a slot only when the envelope really is the narrow thing.
//   * every layer that fits one slot gets exactly slot l % nslot, and when every layer fits the cursor walks
//     0, 1, ... nslot-1, 0, ... so the addresses are byte for byte the ones every run before this header used. That is
//     what the switch off means: wide false, one slot per layer, the old layout.
//   * a layer wider than the whole envelope gets the whole envelope, and what is left over goes back to the cards the
//     same way a short fill always handed it back. Nothing here drops an expert: the take simply stops at the run's end.
//
// Two events keep a shared slot honest (l2_pf.cu): a fill waits ev_layer for every slot of its run before it copies,
// and a step records ev_layer for every slot of its run when its last chunk goes out. A wait only names the read it
// means when that record was already enqueued, which is what prev_reader answers: the deepest earlier layer that
// writes one of this layer's slots. A fill that is not yet safe just does not go out - layer_in is asked again on
// every layer, and by the time the pass reaches a layer its own fill is always safe, so a careful fill costs a layer
// its overlap and never a byte.
#ifndef SPLIT_L2_PF_REGIONS_HPP
#define SPLIT_L2_PF_REGIONS_HPP

#include <cstddef>

namespace fnx {
namespace l2 {
namespace pfreg {

// One layer's place in the envelope: nreg consecutive slots from base. nreg >= 1, base >= 0, base + nreg <= nslot.
struct Reg {
    int base = 0;
    int nreg = 1;
};

// Slots a layer of `bytes` streamed rows needs: as many as it takes, never fewer than one, never more than the
// envelope holds. A layer with no bytes of its own still names a slot, because the layout below indexes one for every
// layer whether it streams anything or not.
inline int slots_needed(std::size_t bytes, std::size_t slot_bytes, int nslot) {
    if (nslot < 1) return 1;
    if (bytes == 0 || slot_bytes == 0) return 1;
    const std::size_t need = (bytes + slot_bytes - 1) / slot_bytes;
    return need > (std::size_t) nslot ? nslot : (int) need;
}

// Is slot p part of this layer's run?
inline bool holds(const Reg& r, int p) { return p >= r.base && p < r.base + r.nreg; }

// Lay nl layers out, in layer order. wide false (or no bytes to divide by) gives every layer one slot at l % nslot:
// exactly what l2_pf.cu did before this header existed, address for address. wide true gives each layer
// slots_needed(bytes[l]) slots from a forward cursor that restarts at 0 when a run would not fit.
inline void layout(int nl, const std::size_t* bytes, std::size_t slot_bytes, int nslot, bool wide, Reg* reg) {
    if (nl <= 0 || !reg) return;
    if (nslot < 1) nslot = 1;
    int cursor = 0;
    for (int l = 0; l < nl; ++l) {
        if (!wide || !bytes) {
            reg[l] = {l % nslot, 1};   // the layout every run before this used, byte for byte
            continue;
        }
        const int n = slots_needed(bytes[(std::size_t) l], slot_bytes, nslot);
        const int base = (cursor + n > nslot) ? 0 : cursor;
        reg[l] = {base, n};
        cursor = base + n;   // == nslot means the next run has to start again from 0
    }
}

// The deepest earlier layer still able to be reading a slot of layer l's run, counting only the layers that put bytes
// in a slot themselves (a layer that stayed on the cards launches nothing and records no event, so waiting for it
// would park this fill forever). -1 when no earlier writer shares a slot with l.
inline int prev_reader(int nl, const Reg* reg, const bool* writes, int l) {
    if (nl <= 0 || !reg || l <= 0) return -1;
    for (int p = l - 1; p >= 0; --p) {
        if (writes && !writes[p]) continue;
        for (int u = 0; u < reg[l].nreg; ++u)
            if (holds(reg[p], reg[l].base + u)) return p;
    }
    return -1;
}

// Every run inside the envelope, and none wrapping its end: the invariant the addresses and the events both rest on.
inline bool in_range(int nl, const Reg* reg, int nslot) {
    if (nl <= 0 || !reg || nslot < 1) return false;
    for (int l = 0; l < nl; ++l)
        if (reg[l].nreg < 1 || reg[l].base < 0 || reg[l].base + reg[l].nreg > nslot) return false;
    return true;
}

// The other half of the same question, asked of a card instead of the tier: a layer's rows that the card's own prompt
// stage cannot seat. `demand` is the number of rows that want a seat there (the ones with a page-locked original, the
// ones a bank lease parked, and the ones the model's file could cut - three disjoint sets), `seats` how many rows of
// this width the stage holds, and `only_here` the rows nothing else can answer at all (no original, no tier, parked
// bytes gone). Those must be placed somewhere else whatever the stage does; the rest only when the seats run out.
// A row with an original that misses its seat is not lost - it is read where it lies - so this is never an
// undercount, and the demand sets being disjoint makes it exact.
inline long long stage_tail(long long only_here, long long demand, long long seats) {
    if (demand < 0) demand = 0;
    if (seats < 0) seats = 0;
    const long long left = demand > seats ? demand - seats : 0;
    return (only_here > 0 ? only_here : 0) + left;
}

}   // namespace pfreg
}   // namespace l2
}   // namespace fnx

#endif   // SPLIT_L2_PF_REGIONS_HPP
