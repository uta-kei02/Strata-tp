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

}  // namespace l2fill
}  // namespace fnx

#endif  // SPLIT_L2_FILL_ORDER_HPP
