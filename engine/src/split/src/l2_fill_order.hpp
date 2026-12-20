// FNX_ZERO_BOOT's idle refill, and the order it lays rows down: hottest expert first, into the youngest bank first.
//
// A zero boot comes up with an arena of addresses and none of the bytes, so the refill that runs while the run is
// quiet decides something the loader used to decide: which 128 MiB of the tier holds the experts the model reaches
// for most. That order is not a detail. FNX_L2_BANK_MIB hands the tier's room back to the picture worker bank by
// bank, and it hands back the *coldest* banks first -- so rows packed from offset 0 upwards sit in the banks the
// demote leaves alone, and the empty tail is what gets lent out. Rows laid down in any other order put hot experts
// in the banks the lease takes back, and a demote then parks exactly the rows the next request needs.
//
// The same rule reaches the tier's own trading (l2_offload.cu's relay): it re-uses a victim's seat, and under a zero
// boot a victim is a row this refill placed, so the seat's place in the bank order survives a trade.
//
// A bank the lease has handed back is unmapped: its address answers nothing, and a copy into it faults exactly the
// way a copy out of it did (the SIGSEGV this whole branch started on). So a row may only be placed where
// banks::span_live() says the whole span is mapped, and the search steps bank boundary to bank boundary because
// inside one bank the answer cannot change.
//
// CPU only, and a predicate rather than a call into l2_banks.cu: a desk test hands it the bank map of a run and
// watches where rows land, with no card in sight.
#ifndef SPLIT_L2_FILL_ORDER_HPP
#define SPLIT_L2_FILL_ORDER_HPP

#include <cstddef>

namespace fnx {
namespace l2fill {

// Where one row of `need` bytes goes in an arena of `arena_bytes`, at or after `from`.
// Not placed means "no live span of this size is left at or after from" -- the caller stops laying rows and tries
// again at the next quiet boundary, when a promote may have mapped a bank back.
struct Seat {
    size_t off = 0;
    bool placed = false;
};

// The first offset whose whole row sits inside live banks. `bank_bytes` is the width the banks were made from
// (FNX_L2_BANK_MIB, or the arena itself when the tier is not banked -- one bank, so either every row fits or none
// does). `live(off, bytes)` answers whether that span may be written right now; it is called with the same span the
// copy will cover, never with a narrower one.
template <class Live>
inline Seat first_seat(size_t from, size_t need, size_t arena_bytes, size_t bank_bytes, Live live) {
    Seat out;
    if (!need || need > arena_bytes || !bank_bytes) return out;   // a row wider than the arena never has a span
    size_t off = from;
    while (off + need <= arena_bytes) {
        if (live(off, need)) {
            out.off = off;
            out.placed = true;
            return out;
        }
        // the next bank's first byte: a span that starts inside this one either dies in the same dead bank or
        // reaches the same answer one boundary later, and stepping byte by byte would cost a call per byte
        const size_t next = (off / bank_bytes + 1) * bank_bytes;
        if (next <= off) break;   // an arena wider than the largest whole bank ends its own walk
        off = next;
    }
    return out;
}

// The bank a byte belongs to, and the byte the bank starts at. The demote's ledger counts in these, so a line that
// says how full a bank got has to say it in the same unit.
inline size_t bank_of(size_t off, size_t bank_bytes) { return bank_bytes ? off / bank_bytes : 0; }
inline size_t bank_start(size_t bank, size_t bank_bytes) { return bank_bytes ? bank * bank_bytes : 0; }

// The refill's cursor: the first byte past the deepest row already laid down, which is where the next row goes and
// therefore the bank the next row starts filling. A row whose seat the lease moved still names a seat, so its
// offset counts here too -- a refill that ignored it would write over a parked expert's bytes.
inline size_t high_water(const long long* at, size_t n, size_t (*row_bytes_of)(size_t i)) {
    size_t end = 0;
    if (!at || !n || !row_bytes_of) return end;
    for (size_t i = 0; i < n; ++i) {
        if (at[i] < 0) continue;
        const size_t done = (size_t) at[i] + row_bytes_of(i);
        if (done > end) end = done;
    }
    return end;
}

// Which experts the cards' own cache (L1) owns, and therefore which the tier below them must leave alone.
//
// A pool's slots take that pool's hottest experts (model.hpp:95-99: the loader fills each pool with the hottest by
// the profile), so the split between the two tiers is decided before a byte of the model is loaded: walk the
// profile's hot order, spend each pool's seat count as its layers come up, and every rank that still had a seat
// when it was met belongs to the cards. Everything the walk leaves unmarked is overflow -- what the tier exists to
// hold, and the same set a run with no zero boot seats there.
//
// Getting this wrong is invisible and expensive. k_zb1's tier filled all 2,672 of its seats from the top of the
// hot order and every one of them was a row the cards' 11,200 seats already answered: 5.25 GiB of the tier bought
// nothing, the band the tier was meant to hold was nowhere, and the decode ran at 17.4 tok/s (k_zb1) where the same
// test with every expert loaded ran at 78.1 (k_zb0).
//
// `pool_of` names a layer's pool and covers n / per_layer entries; `seats` is each pool's capacity, `left` scratch
// of the same length that comes back at zero. A layer with no pool nobody seats at all. Returns the marked count,
// 0 when the inputs cannot describe a model. One case is deliberately conservative: with FNX_ARENA the idle refill
// seats only the arena pool's window (zero_boot.hpp's hydrate_windows), a few slots short of the pool, so this
// mark can name rows the cards never seat. The tier leaves those unseated rather than duplicating what it is sure
// of, which costs seats and never bytes twice. Without FNX_ARENA (arena_pool of -1) the mark is exact.
//
// `forced`, when the caller passes one, is a row-wide bitmap of the organs a graduation handed the cards
// (src/l2_naturalize.hpp's record ledger). Those organs go into the cards' cache below the hot cut, in place of
// the coldest rows of the band; a tier that read only the hot cut would go on holding rows the cards now answer
// themselves. So the walk spends the seats twice -- the ledger's rows first, hottest first, then the rest in the
// hot order -- and the rows the ledger pushed out of the band fall back to the tier, so the marked total and the
// cover both stay exactly what they were. A ledger row whose pool is already full stays unowned, which is what a
// quota of more organs than seats has to mean. With no list the second walk is the only one, and the answer is
// byte for byte what it has always been.
inline size_t mark_l1_owned(const int* order, size_t n, size_t per_layer, const int* pool_of, const int* seats,
                            int n_pools, int* left, unsigned char* owned, size_t owned_n,
                            const unsigned char* forced = nullptr) {
    if (!order || !pool_of || !seats || !left || !owned || !n || !per_layer || n % per_layer || n_pools <= 0)
        return 0;
    if (owned_n < n) return 0;
    for (int p = 0; p < n_pools; ++p) left[p] = seats[p] > 0 ? seats[p] : 0;
    size_t marked = 0;
    for (int pass = 0; pass < 2; ++pass) {
        if (pass == 0 && !forced) continue;
        for (size_t k = 0; k < n; ++k) {
            const int i = order[k];
            if (i < 0 || (size_t) i >= n) continue;
            if (forced) {
                const bool f = forced[(size_t) i] != 0;
                // the first walk is the ledger's rows alone; the second is everyone else's, and a row the first
                // walk already owned must not spend a second seat
                if (pass == 0 ? !f : (f || owned[(size_t) i])) continue;
            }
            const int p = pool_of[(size_t) i / per_layer];
            if (p < 0 || p >= n_pools || left[p] <= 0) continue;
            --left[p];
            owned[(size_t) i] = 1;
            ++marked;
        }
    }
    return marked;
}

// Does every card already hold this expert in its own cache? The mirrors are the cards' slot tables (a slot
// number, or -1) -- the same rows the prompt path reads at the start of a pass before it decides where any byte
// goes. A card with no mirror answers no: nothing is excluded on a tier of the model the caller cannot see, which
// is what every pass was before this predicate existed.
inline bool held_by_every_card(const int* const* slot_of, int n_cards, size_t i) {
    if (!slot_of || n_cards <= 0) return false;
    for (int t = 0; t < n_cards; ++t) {
        const int* s = slot_of[t];
        if (!s || s[i] < 0) return false;
    }
    return true;
}

}  // namespace l2fill
}  // namespace fnx

#endif  // SPLIT_L2_FILL_ORDER_HPP
