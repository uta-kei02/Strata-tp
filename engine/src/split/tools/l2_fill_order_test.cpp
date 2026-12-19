//  FNX_ZERO_BOOT's idle refill decides, on its own, which 128 MiB of the tier holds the hot experts
//  (src/l2_fill_order.hpp). A zero boot reserves the arena and writes none of its bytes, so the refill that runs
//  while the run is quiet is what fills the banks -- and FNX_L2_BANK_MIB lends the tier back to the picture worker
//  bank by bank, coldest bank first. Rows laid down in any other order put the experts the next request needs into
//  the banks the lease takes back, and a demote then parks exactly the rows that were just warmed.
//
//  A bank the lease handed back is unmapped, and a copy into it faults the same way a copy out of it did, so the
//  helper's whole job is arithmetic with one predicate:
//
//    1. with nothing leased out, the seat is simply the cursor -- the arena packed from offset 0 upwards.
//    2. a dead bank is stepped over at its boundary, not byte by byte, and the walk lands on the next bank's first
//       byte rather than inside the dead one.
//    3. a row that would reach into a dead bank starts again past it, so no seat ever straddles an unmapped span;
//       and a refill stops there rather than letting a colder, narrower expert buy the seat first.
//    4. a row wider than the arena, an arena with no bank width to count in, and an empty row are all "no seat",
//       which the caller reads as "stop laying rows and try at the next quiet boundary" -- never "write it anyway".
//    5. laid down hottest first, the packing is monotone, never lands in a lent bank, and fills the lowest-numbered
//       live banks first, so the empty tail is what a demote lends out.
//    6. the cursor is the deepest row already held -- including a row whose seat a trade moved -- and it ignores
//       the entries nobody owns.
//
//  Nothing here reaches a GPU.
#include <cstddef>
#include <cstdio>
#include <string>
#include <vector>

#include "../src/l2_fill_order.hpp"

static int fails = 0;
static int marked = 0;
static void verdict(const std::string& name) {
    std::printf("%s: %s\n", name.c_str(), fails > marked ? "FAIL" : "ok");
    marked = fails;
}
static void check(bool ok, const std::string& m) {
    if (!ok) {
        std::printf("FAIL: %s\n", m.c_str());
        ++fails;
    }
}

namespace {

constexpr size_t MIB = 1024u * 1024u;
constexpr size_t BANK = 128u * MIB;                 // FNX_L2_BANK_MIB=128, the width the lease counts in
constexpr size_t ARENA = 40u * BANK;                // 5.00 GiB of arena: 40 whole banks
constexpr size_t ROW = 2534400u;                    // one expert of the widest layer, both cards' slices (1.2695 MiB x 2)
constexpr size_t NARROW = 1474560u;                 // the narrowest layer's row, for the same walk (0.7202 MiB x 2)

// The lease's ledger: bank ids 0..nb-1, the coldest `dead` of them handed back and therefore unmapped. The same
// shape span_live() answers from its own atomics, cut down to a vector so a desk can set it by hand.
struct Ledger {
    size_t nb = 0;
    std::vector<char> up;
    Ledger() : nb(0) {}
    explicit Ledger(size_t n, size_t dead) : nb(n), up(n, 1) {
        for (size_t k = n > dead ? n - dead : 0; k < n; ++k) up[k] = 0;
    }
    bool operator()(size_t off, size_t bytes) const {
        if (!bytes || !nb || off + bytes > nb * BANK) return false;
        for (size_t b = off / BANK; b <= (off + bytes - 1) / BANK; ++b)
            if (!up[b]) return false;
        return true;
    }
};

const Ledger ALL_LIVE(40u, 0u);

// high_water() takes a plain function, so the widths a check walks over live where a captureless reader can reach.
const std::vector<size_t>* g_widths = nullptr;
size_t width_of(size_t i) { return g_widths && i < g_widths->size() ? (*g_widths)[i] : 0; }

}  // namespace

int main() {
    using fnx::l2fill::bank_of;
    using fnx::l2fill::bank_start;
    using fnx::l2fill::first_seat;
    using fnx::l2fill::high_water;

    // 1. Nothing leased out: the cursor is the seat, exactly, and the walk never moves a row sideways.
    {
        const fnx::l2fill::Seat s = first_seat(0, ROW, ARENA, BANK, ALL_LIVE);
        check(s.placed && s.off == 0, "a live arena seats the first row at offset 0");
        const fnx::l2fill::Seat t = first_seat(ROW * 7, ROW, ARENA, BANK, ALL_LIVE);
        check(t.placed && t.off == ROW * 7, "and the next row where the cursor stands");
        check(bank_of(0, BANK) == 0 && bank_of(ROW * 20u, BANK) == 0, "the hot rows sit inside bank 0");
        check(bank_start(bank_of(ARENA - 1, BANK), BANK) == 39u * BANK, "the arena's last byte belongs to bank 39");
        check(BANK / ROW == 52u, "one 128 MiB bank seats 52 rows of the widest layer");
        verdict("a tier nobody is borrowing packs from the cursor");
    }

    // 2. Dead banks are stepped over at their boundary. Bank 0 gone: the row starts at bank 1's first byte, which
    // is what keeps a copy out of an unmapped address -- the fault this whole branch started on.
    {
        Ledger l(40u, 0u);
        l.up[0] = 0;
        const fnx::l2fill::Seat s = first_seat(0, ROW, ARENA, BANK, l);
        check(s.placed && s.off == BANK, "a dead bank 0 pushes the row to bank 1's first byte");
        check(bank_of(s.off, BANK) == 1, "and the seat is inside bank 1, not bank 0");
        Ledger l2(40u, 0u);
        l2.up[0] = l2.up[1] = l2.up[2] = 0;
        const fnx::l2fill::Seat t = first_seat(0, ROW, ARENA, BANK, l2);
        check(t.placed && t.off == 3u * BANK, "three dead banks are one step, not three hundred thousand bytes");
        verdict("an unmapped bank is walked past at its boundary");
    }

    // 3. A row that would reach into a dead bank starts again past the bank: no seat ever straddles a span the
    // lease took back, whatever the row's width or where the cursor stands inside the last live bank.
    {
        Ledger l(40u, 0u);
        l.up[3] = 0;   // banks 0..2 live, bank 3 lent out to a picture worker, banks 4.. live again
        const size_t one_row_left = 3u * BANK - ROW;
        const fnx::l2fill::Seat inside = first_seat(one_row_left, ROW, ARENA, BANK, l);
        check(inside.placed && inside.off == one_row_left, "the last row that still fits inside bank 2 keeps its seat");
        check(bank_of(inside.off + ROW - 1, BANK) == 2, "and its last byte is in the same bank as its first");
        const fnx::l2fill::Seat cross = first_seat(3u * BANK - ROW / 2u, ROW, ARENA, BANK, l);
        check(cross.placed && cross.off == 4u * BANK, "half a bank further and the row waits for bank 4");
        check(bank_of(cross.off, BANK) == 4 && bank_of(cross.off + ROW - 1, BANK) == 4, "and it never straddles the unmapped bank");
        // The refill stops rather than skipping the hot expert: the row behind it, a narrower one, would still fit
        // where the hot one failed -- and giving it the seat would move the hot expert's bytes further into the tier
        // every single tick.
        const size_t narrow_left = 3u * BANK - NARROW;   // bank 2 has exactly a narrow row's worth left
        const fnx::l2fill::Seat hot = first_seat(narrow_left, ROW, ARENA, BANK, l);
        const fnx::l2fill::Seat cold = first_seat(narrow_left, NARROW, ARENA, BANK, l);
        check(hot.placed && bank_of(hot.off, BANK) == 4, "the hot row has no seat before bank 4");
        check(cold.placed && cold.off == narrow_left, "a narrower row would have taken that seat, and does not");
        verdict("no seat ever straddles a bank the lease handed back");
    }

    // 4. "No seat" is a real answer. A row wider than the arena, an arena with no bank width to count in, an empty
    // row and a fully leased arena all refuse -- the caller stops and waits for a promote.
    {
        const Ledger NONE_LIVE(40u, 40u);
        check(!first_seat(0, ROW, ARENA, BANK, NONE_LIVE).placed, "an arena with every bank lent out has no seat");
        check(!first_seat(0, ARENA + ROW, ARENA, BANK, ALL_LIVE).placed, "a row wider than the arena never has a span");
        check(!first_seat(0, ROW, ARENA, 0, ALL_LIVE).placed, "a bank width of 0 is no answer, not one whole bank");
        check(!first_seat(0, 0, ARENA, BANK, ALL_LIVE).placed, "a row of no bytes is not a row");
        const fnx::l2fill::Seat edge = first_seat(ARENA - ROW, ROW, ARENA, BANK, ALL_LIVE);
        check(edge.placed && edge.off + ROW == ARENA, "a row that ends exactly at the arena's end has a seat");
        check(!first_seat(ARENA - ROW + 1, ROW, ARENA, BANK, ALL_LIVE).placed, "one byte further and it no longer does");
        verdict("a refill that cannot seat a row stops instead of writing anyway");
    }

    // 5. The packing itself: hottest first, one row after another, over the ledger a demote leaves behind. Every
    // seat must be live, the offsets must climb, and the banks they touch must be the lowest ones still mapped --
    // so the empty tail is what the next picture lease gets.
    {
        std::vector<size_t> widths;
        for (size_t k = 0; k < 2048u; ++k) widths.push_back(ROW);
        for (size_t k = 0; k < 32u; ++k) widths.push_back(NARROW);   // colder rows: never reached, and that is the point
        Ledger led(40u, 12u);   // a picture worker is holding banks 28..39
        std::vector<long long> at(widths.size(), -1);
        g_widths = &widths;
        size_t cursor = 0, laid = 0, deepest_bank = 0;
        bool monotone = true, seats_live = true;
        while (laid < widths.size()) {
            const fnx::l2fill::Seat s = first_seat(cursor, widths[laid], ARENA, BANK, led);
            if (!s.placed) break;
            if (s.off < cursor) monotone = false;
            for (size_t b = bank_of(s.off, BANK); b <= bank_of(s.off + widths[laid] - 1, BANK); ++b) {
                if (!led.up[b]) seats_live = false;
                deepest_bank = b;
            }
            at[laid] = (long long) s.off;
            cursor = s.off + widths[laid];
            ++laid;
        }
        check(laid == 1482u, "28 live banks seat 1482 rows of the widest layer and no more");
        check(cursor == 1482u * ROW, "and the cursor stops exactly where the packed rows end");
        check(monotone, "the seats only ever move forward");
        check(seats_live, "and not one of them is inside a bank somebody is borrowing");
        check(deepest_bank == 27u, "the packing fills banks 0..27 and leaves the lent ones alone");
        check(high_water(at.data(), at.size(), width_of) == cursor, "the cursor a rebuild finds is the one the walk reached");

        // The lease hands bank 28 back: the next tick keeps going from the same cursor, and the row that failed now
        // lands because the span it needs is mapped again.
        led.up[28] = 1;
        const fnx::l2fill::Seat again = first_seat(cursor, ROW, ARENA, BANK, led);
        check(again.placed && again.off == cursor, "a bank a promote gave back is filled from where the cursor stood");
        check(again.placed && bank_of(again.off + ROW - 1, BANK) == 28, "and the row reaches into the bank that came back");
        g_widths = nullptr;
        verdict("hottest first into the youngest bank, and the lent tail is left empty");
    }

    // 6. The cursor rule on its own: entries nobody owns are skipped, and a row whose seat a trade moved still
    // counts the span it was laid across -- a refill that ignored it would write over a parked expert's bytes.
    {
        std::vector<size_t> wb = {100, 7, 9, 900, 5, 3};
        std::vector<long long> at(6, -1);
        at[0] = 0;
        at[3] = 4000;
        g_widths = &wb;
        check(high_water(at.data(), at.size(), width_of) == 4900, "the deepest row's end is the cursor, and an unowned entry adds nothing");
        at[3] = -1;   // the entry went away; the arena keeps its bytes until something else claims them
        check(high_water(at.data(), at.size(), width_of) == 100, "an entry back to -1 drops the cursor to what is left seated");
        at[3] = 4000;
        check(high_water(at.data(), at.size(), width_of) == 4900, "and one moved seat still counts its own span");
        check(high_water(nullptr, 6, width_of) == 0, "no table is an empty arena");
        check(high_water(at.data(), 0, width_of) == 0, "no entries is an empty arena");
        check(high_water(at.data(), at.size(), nullptr) == 0, "no widths is an empty arena");
        g_widths = nullptr;
        verdict("the cursor counts every row the tier still holds");
    }

    std::printf("l2_fill_order_test: %d check(s) failed\n", fails);
    return fails ? 1 : 0;
}
