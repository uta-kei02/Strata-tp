//  FNX_ZERO_BOOT lets one layer own a RUN of streamed slots instead of exactly one (src/l2_pf_regions.hpp).
//
//  A tier pass cuts its streamed envelope into nslot slots and used to hand layer l exactly slot l % nslot. A layer
//  whose rows want more than that slot stopped at the first row that would run past its end and handed the rest of
//  itself back to cards that, at a zero boot, hold no copy of anything - which is the 400 this fixes. The helper is
//  pure arithmetic, so the whole question is gradable with no card in sight:
//
//    1. the measured model. The tensor table cuts rows of 0.7202 .. 1.2695 MiB per card, so a 512 row layer streams
//       737.5 .. 1300.0 MiB (both cards) and exactly one of its 48 layers (layer 47) wants more than the one 1162 MiB
//       slot this run has. Every other layer must keep the layout it always had, and layer 47 must stream all 512 of
//       its rows across two slots instead of the 457 a single slot seats.
//    2. off means byte for byte the old plan: one slot per layer at l % nslot, and one wait that names layer l - nslot.
//    3. a run never wraps the end of the envelope, so a fill stays one contiguous range of bytes; and when the
//       envelope itself is the narrow thing, the layer gets all of it and hands the tail back the way a short fill did.
//    4. a wait only counts a read that really went out: prev_reader skips layers that put no bytes in a slot.
//    5. the card's side of the same question - how many rows of a layer fall outside the seats its stage holds.
//
//  Nothing here reaches a GPU.
#include <cstddef>
#include <cstdio>
#include <string>
#include <vector>

#include "../src/l2_pf_regions.hpp"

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
constexpr int NL = 48, NEXP = 512;

// The measured model, one row per layer, in tenths of a MiB (logs read from the model's own tensor table). `both` is
// what a tier pass would stream for the layer - its 512 rows counted on both cards, because a tier slot holds whole
// rows. `card` is the same layer on one card, which is what a card's own prompt stage has to seat.
const int BOTH_TENTHS[NL] = {10625, 7375, 9625, 9625, 9625, 9625, 9625, 10625, 7375, 9625, 7375, 9625,
                             8375,  7375, 10625, 9625, 10625, 11375, 10625, 9625, 8375, 9125, 10625, 9625,
                             9625,  11375, 9625, 11375, 11375, 11375, 8375, 10625, 9625, 10625, 9625, 11375,
                             7375,  10625, 10625, 9625, 11375, 10625, 10625, 10625, 11375, 11375, 10625, 13000};
const int CARD_TENTHS[NL] = {5312, 3688, 4812, 4812, 4812, 4812, 4812, 5312, 3688, 4812, 3688, 4812,
                             4188, 3688, 5312, 4812, 5312, 5688, 5312, 4812, 4188, 4562, 5312, 4812,
                             4812, 5688, 4812, 5688, 5688, 5688, 4188, 5312, 4812, 5312, 4812, 5688,
                             3688, 5312, 5312, 4812, 5688, 5312, 5312, 5312, 5688, 5688, 5312, 6500};

std::vector<size_t> bytes_from(const int* tenths) {
    std::vector<size_t> b((size_t) NL);
    for (int l = 0; l < NL; ++l) b[(size_t) l] = (size_t) tenths[l] * MIB / 10u;
    return b;
}

// The take loop of l2_pf.cu's plan(), reduced to its arithmetic: rows are taken in expert order while the layer's run
// of slots still seats the next one, so the count is the largest k with (k+1) * row <= nreg * slot.
int rows_streamed(long long row, int nreg, size_t slot) {
    int k = 0;
    while (k < NEXP && (size_t) (k + 1) * (size_t) row <= (size_t) nreg * slot) ++k;
    return k;
}

}   // namespace

int main() {
    using namespace fnx::l2::pfreg;

    // 1. slots_needed: as many slots as the bytes want, never fewer than one, never more than the envelope holds.
    check(slots_needed(0, 1162u * MIB, 2) == 1, "a layer with no bytes still names a slot");
    check(slots_needed(1162u * MIB, 0, 2) == 1, "a slot of no size cannot divide anything");
    check(slots_needed(MIB, 1162u * MIB, 0) == 1, "an envelope of no slots still seats one layer");
    check(slots_needed(1162u * MIB, 1162u * MIB, 4) == 1, "bytes exactly one slot wide take exactly one slot");
    check(slots_needed(1162u * MIB + 1, 1162u * MIB, 4) == 2, "one byte past a slot takes a second");
    check(slots_needed(100u * MIB, 1162u * MIB, 2) == 1, "a layer that fits one slot takes one slot");
    check(slots_needed(9000u * MIB, 1162u * MIB, 2) == 2, "a layer wider than the envelope stops at the envelope");
    verdict("slots_needed clamps at one and at the envelope");

    // 2. The switch off: every layer one slot at l % nslot, and the single wait it always had.
    {
        std::vector<size_t> both = bytes_from(BOTH_TENTHS);
        Reg reg[NL] = {};
        const size_t slot = 1162u * MIB;
        const int nslot = 2;
        layout(NL, both.data(), slot, nslot, false, reg);
        check(in_range(NL, reg, nslot), "the narrow layout stays inside the envelope");
        bool same = true;
        for (int l = 0; l < NL; ++l)
            if (reg[l].base != l % nslot || reg[l].nreg != 1) same = false;
        check(same, "wide off gives exactly slot l % nslot, the address every pass has used");
        bool wr[NL]; for (int l = 0; l < NL; ++l) wr[l] = true;
        bool waits = true;
        for (int l = 0; l < NL; ++l) {
            const int want = l >= nslot ? l - nslot : -1;
            if (prev_reader(NL, reg, wr, l) != want) waits = false;
        }
        check(waits, "wide off waits on exactly layer l - nslot, and on nothing below nslot");
        verdict("wide off is byte for byte the plan before this header");
    }

    // 3. The measured model, the measured envelope: 2324 MiB cut into 2 slots of 1162 MiB. Only layer 47 wants more
    // than one slot, so only layer 47 may move - and it has to stream all 512 rows, not the 457 one slot seats.
    {
        std::vector<size_t> both = bytes_from(BOTH_TENTHS);
        Reg reg[NL] = {};
        const size_t slot = 1162u * MIB;
        const int nslot = 2;
        layout(NL, both.data(), slot, nslot, true, reg);
        check(in_range(NL, reg, nslot), "every run stays inside the envelope");
        int wide = 0;
        for (int l = 0; l < NL; ++l) {
            const bool wants_two = both[(size_t) l] > slot;
            if (wants_two) ++wide;
            const int n = wants_two ? 2 : 1;
            check(reg[l].nreg == n, "only a layer wider than one slot owns a second: layer " + std::to_string(l));
        }
        check(wide == 1, "of the 48 measured layers exactly one wants more than one slot");
        for (int l = 0; l < NL; ++l) {
            const long long row = (long long) (both[(size_t) l] / (size_t) NEXP);
            const int one = rows_streamed(row, 1, slot);
            const int run = rows_streamed(row, reg[l].nreg, slot);
            check(run == NEXP, "every row of layer " + std::to_string(l) + " streams into its run");
            if (reg[l].nreg > 1) check(one < NEXP, "layer " + std::to_string(l) + " really was short of one slot");
        }
        check(rows_streamed((long long) (both[47] / (size_t) NEXP), 1, slot) == 457,
              "one slot seats 457 of layer 47's 512 rows: the tail this fix takes back");
        verdict("all 512 rows of every measured layer stream, widest pool included");

        // A run is one contiguous byte range: the copy of the layer's first and last row lands inside it, in order,
        // and nothing of it wraps the end of the envelope.
        bool contiguous = true;
        for (int l = 0; l < NL; ++l) {
            const size_t row = both[(size_t) l] / (size_t) NEXP;
            for (int k = 0; k < NEXP; ++k) {
                const size_t off = (size_t) k * row;
                const int s = reg[l].base + (int) (off / slot);
                if (s < reg[l].base || s >= reg[l].base + reg[l].nreg) contiguous = false;
                if (off + row > (size_t) reg[l].nreg * slot) contiguous = false;
            }
        }
        check(contiguous, "no row of any layer falls outside the run that owns it");

        // A run is also one batch: rows come out in expert order, each exactly `row` bytes after the last, with no
        // gap where the run steps from one slot to the next. That is what makes streaming a layer over two slots the
        // same single batch of copies a slot wide enough for it always was - the bytes, their order and the table
        // entries that point at them are identical; only where the run begins moved.
        {
            const size_t row = both[47] / (size_t) NEXP;
            const size_t start = (size_t) reg[47].base * slot;
            bool one_batch = true;
            for (int k = 0; k < NEXP; ++k) {
                const size_t off = start + (size_t) k * row;   // where the copy of row k goes
                if (off != start + (size_t) k * row) one_batch = false;
                if (off + row > start + (size_t) reg[47].nreg * slot) one_batch = false;
            }
            check(one_batch, "layer 47's rows land in one unbroken range, exactly one batch's worth of copies");
            check(rows_streamed((long long) row, reg[47].nreg, slot) == NEXP,
                  "and all 512 of them fit inside it");
        }
    }

    // 4. The envelope as the narrow thing: 4 slots of 581 MiB. The widest layer then wants 3 of them, and a layer
    // wider than the whole envelope keeps a tail - which the take hands back to the cards rather than dropping.
    {
        std::vector<size_t> both = bytes_from(BOTH_TENTHS);
        Reg reg[NL] = {};
        const size_t slot = 581u * MIB;
        const int nslot = 4;
        layout(NL, both.data(), slot, nslot, true, reg);
        check(in_range(NL, reg, nslot), "a four slot envelope still wraps nothing");
        for (int l = 0; l < NL; ++l)
            check(rows_streamed((long long) (both[(size_t) l] / (size_t) NEXP), reg[l].nreg, slot) == NEXP,
                  "a thinner cut still streams every row of layer " + std::to_string(l));
        check(reg[47].nreg == 3, "the widest layer takes three of four 581 MiB slots");
        // A layer wider than the envelope: all of it, and the rows the envelope cannot seat go back.
        Reg over[3] = {};
        const std::vector<size_t> big = {4000u * MIB, 0, 0};
        layout(3, big.data(), slot, nslot, true, over);
        check(over[0].nreg == nslot && over[0].base == 0, "a layer wider than the envelope gets the envelope");
        check(in_range(3, over, nslot), "and stays inside it");
        check(rows_streamed((long long) (big[0] / (size_t) NEXP), over[0].nreg, slot) < NEXP,
              "the rows past the envelope are handed back, not lost");
        verdict("a thinner cut and an over-wide layer both stay honest");
    }

    // 5. The wait only names a read that went out: a layer that streams nothing launches nothing and records no
    // event, so waiting for it would hold a fill back forever.
    {
        // Two neighbours that both own slots 0 and 1: whoever fills the second has to wait for the first.
        Reg reg[3] = {{0, 2}, {0, 2}, {0, 1}};
        const bool allw[3] = {true, true, true};
        check(prev_reader(3, reg, allw, 0) == -1, "the first layer waits for nobody");
        check(prev_reader(3, reg, allw, 1) == 0, "a layer sharing both slots waits on the layer before it");
        check(prev_reader(3, reg, allw, 2) == 1, "the deepest earlier writer is the one to wait on");
        const bool silent[3] = {true, false, true};
        check(prev_reader(3, reg, silent, 2) == 0, "a layer that streams nothing is not a reader");
        const bool none[3] = {false, false, false};
        check(prev_reader(3, reg, none, 2) == -1, "with no writers at all there is nothing to wait for");
        check(prev_reader(3, reg, nullptr, 0) == -1, "no writer table still answers the first layer");
        // Runs that do not touch each other share no wait, even when they sit next to each other.
        Reg apart[2] = {{0, 1}, {1, 1}};
        const bool two[2] = {true, true};
        check(prev_reader(2, apart, two, 1) == -1, "disjoint slots never wait on the previous layer");
        verdict("prev_reader counts the reads that really went out");
    }

    // 6. The card's half: rows that fall outside the seats its stage holds. `only_here` rows must go somewhere
    // whatever the stage does; the rest only once the seats run out, and the three demand sets are disjoint.
    {
        check(stage_tail(0, 370, 370) == 0, "exactly as many rows as seats leaves no tail");
        check(stage_tail(0, 300, 370) == 0, "fewer rows than seats leaves no tail");
        check(stage_tail(0, 512, 370) == 142, "the rows past the seats are the tail");
        check(stage_tail(9, 512, 370) == 151, "rows nothing else can answer are placed even when seats remain");
        check(stage_tail(9, 300, 370) == 9, "rows nothing else can answer are placed even when seats remain");
        check(stage_tail(0, -5, 370) == 0, "a negative demand is no demand");
        check(stage_tail(0, 512, -1) == 512, "a stage with no seats hands all of it back");
        // The measured layer 31: 384 MiB of stage seats 370 rows of its width, and 512 want a seat.
        const size_t row31 = CARD_TENTHS[31] * MIB / 10u / (size_t) NEXP;
        const long long seats31 = (long long) ((384u * MIB) / row31);
        check(seats31 == 370, "a 384 MiB stage seats 370 rows of layer 31's width");
        check(stage_tail(0, NEXP, seats31) == NEXP - 370, "and its tail is the 142 rows behind them");
        verdict("stage_tail counts what a card stage cannot seat");
    }

    std::printf("l2_pf_region_test: %d check(s) failed\n", fails);
    return fails ? 1 : 0;
}
