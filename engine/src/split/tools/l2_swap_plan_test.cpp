// The Step 2c swap ledger of src/l2_evac_book.hpp (FNX_PF_DELTA_SWAP), on the CPU alone:
//   1. the keys - a base is named by asset digest + row id + width + check value, an incomplete key names nothing,
//      and two keys agree only when every figure in them agrees (a one-hex-digit difference is a different base);
//   2. the tags - only the three that add themselves onto a base are accepted, RAW and a made-up name are refused
//      and counted, and a refusal moves no line;
//   3. resolve - line present and base held -> BasePlusDelta; no line, no payload, a payload that is not smaller, an
//      unnamed base, a destination that cannot name itself, and a held row that is not the base -> Whole with the
//      reason named;
//   4. plan_swap - the caller's order kept, the byte cap measured in what the decision costs (so a delta fits where
//      its row would not), max_rows as a boundary with the rest skipped rather than trimmed, and skipped rows losing
//      nothing (they go whole on the next boundary);
//   5. held_keys - a whole list filled at once agrees with asking one row at a time, and a row nobody named stays
//      unnamed rather than borrowing its neighbour;
//   6. touched_spans - a range widened outward to whole blocks, clamped to the row, with block_bytes 0 or wider than
//      the row giving exactly one span, and max_spans merging the tail instead of overflowing the caller's array;
//   7. clearing - a landing drops both lines, a generation-guarded clear leaves a newer line alone, and a reshaped
//      arena forgets everything (which is what makes a rollback go back to whole rows);
//   8. races - a reader looking over a writer's shoulder never sees half a line;
//   9. the knobs, every one off by default;
//  10b. the Step 3b-1 accounting of a streamed row - the payload is the difference bank's row (rank floats), so
//      travels < plain at the real row width, and a row that stops folding gives both lines back;
//  10c. the Step 3b-2 accounting of one pass - what the base and the bank's vectors cost the pass that moved them
//      (landing, charged to the byte), that every pass writes its own line at its own generation, that both addable
//      tags are carried as differences in one and the same pass, and that a difference which is not smaller than its
//      row answers Whole with payload_not_smaller rather than being counted twice in two different ways;
//  10. the cancel path - a graduation taken back (an undo, an arena lending its slot) takes the ledger line naming
//      it with it, so the swap counters say what the seats actually are; an older generation cannot wipe a newer
//      line, a caller that stamped nothing forgets the row the way a reshaped arena does, and with
//      FNX_PF_DELTA_SWAP off the whole path touches nothing.
// Exit 0 when all pass; each failure printed.
#include <atomic>
#include <cstdio>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

#include <cstdlib>

#include "../src/l2_evac_book.hpp"
#include "../src/l2_naturalize.hpp"      // the seat, its mirrors and the cancel an undo hands a ledger
#include "../src/delta_decode.hpp"       // how wide one difference row really is, which is what travels instead

static int fails = 0;
static void check(bool ok, const std::string& m) {
    if (!ok) {
        std::printf("FAIL: %s\n", m.c_str());
        ++fails;
    }
}

using namespace fnx::l2;
using evac::BaseKey;
using evac::Carry;
using evac::Delta;
using evac::Held;
using evac::Ledger;
using evac::PlanRow;
using evac::Span;
using evac::SwapCount;
using evac::Why;

// A 32-hex digest, distinct per letter, so two bases that differ by one digit really do differ here.
static BaseKey key(char letter, long long row_id, unsigned long long bytes, unsigned long long crc) {
    BaseKey k;
    unsigned long long v = (unsigned long long) (unsigned char) letter * 0x9e3779b97f4a7c15ull + 1;
    for (int i = 0; i < 32; i += 2) {
        v = v * 6364136223846793005ull + 1442695040888963407ull + crc * (unsigned long long) (i + 3);
        const int hi = (int) ((v >> 40) & 0xFull), lo2 = (int) ((v >> 36) & 0xFull);
        k.digest[i] = (char) (hi < 10 ? '0' + hi : 'a' + hi - 10);
        k.digest[i + 1] = (char) (lo2 < 10 ? '0' + lo2 : 'a' + lo2 - 10);
    }
    k.digest[32] = '\0';
    k.row_id = row_id;
    k.bytes = bytes;
    k.crc64 = crc;
    return k;
}

int main() {
    // ---------------------------------------------------------------- 1. the keys
    {
        BaseKey none;
        check(!evac::named(none), "an all-zero key names nothing");
        BaseKey k = key('a', 7, 1310720, 0x1234ull);
        check(evac::named(k), "digest + row + width is a key");
        BaseKey no_row = k;
        no_row.row_id = -1;
        check(!evac::named(no_row), "a digest with no row number is a library, not a row");
        BaseKey no_w = k;
        no_w.bytes = 0;
        check(!evac::named(no_w), "and a row with no width cannot be checked");
        check(evac::same_key(k, key('a', 7, 1310720, 0x1234ull)), "the same four figures are the same row");
        check(!evac::same_key(k, key('b', 7, 1310720, 0x1234ull)), "one hex digit off is a different base");
        check(!evac::same_key(k, key('a', 8, 1310720, 0x1234ull)), "a different row of the same base is another row");
        check(!evac::same_key(k, key('a', 7, 1310720, 0x1235ull)), "and another check value is a moved base");
        check(!evac::same_key(no_row, no_row), "two keys that name nothing are never the same row");
    }

    // ---------------------------------------------------------------- 2. the tags
    {
        check(evac::delta_tag_name("LOWRANK_DELTA"), "a low-rank difference adds onto a base");
        check(evac::delta_tag_name("ACTIVE_CHAN_DELTA"), "so does an active-channel replacement");
        check(evac::delta_tag_name("BITPLANE_SLICE"), "and so does one plane of a 32-plane split");
        check(!evac::delta_tag_name("RAW"), "a whole row is not a difference");
        check(!evac::delta_tag_name("LOWRANK_DELTAX"), "a name outside the dictionary is refused, never guessed");
        check(!evac::delta_tag_name(""), "and an empty name is refused too");
        Ledger lk;
        lk.reset_rows(8);
        const BaseKey b = key('c', 3, 1310720, 9);
        check(!lk.note_delta(1, 1, "RAW", b, (const unsigned char*) 1, 32, 1310720, 0, 40),
              "a RAW line never gets written");
        check(!lk.note_delta(1, 1, "SOMETHING", b, (const unsigned char*) 1, 32, 1310720, 0, 40),
              "nor does a made-up tag");
        Ledger::Refusals r = lk.refusals();
        check(r.tag == 2, "both refusals counted as tag refusals");
        Delta d;
        check(!lk.get_delta(1, d), "and the row still has no line to read");
        check(!lk.note_delta(99, 1, "LOWRANK_DELTA", b, (const unsigned char*) 1, 32, 1310720, 0, 40),
              "a row outside the arena is refused");
        check(lk.refusals().range == 1, "and counted as a range refusal");
    }

    // ---------------------------------------------------------------- 3. resolve
    {
        Ledger lk;
        lk.reset_rows(16);
        const unsigned long long RB = 1310720;   // one wide row: gate|up + down, as a seat holds it
        Delta d;
        Why why = Why::None;
        check(lk.resolve(0, nullptr, d, &why) == Carry::Whole && why == Why::NoLedger,
              "no line at all: the row travels whole, and the reason is said");

        const BaseKey base = key('d', 12, RB, 0xaaull);
        check(lk.note_delta(1, 5, "LOWRANK_DELTA", BaseKey{}, nullptr, 32, RB, 0, 40), "a delta may name no base yet");
        check(lk.resolve(1, nullptr, d, &why) == Carry::Whole && why == Why::UnnamedBase,
              "a difference with no named base is a whole row");

        check(lk.note_delta(2, 5, "LOWRANK_DELTA", base, nullptr, 0, RB, 0, 40), "a line with no payload width");
        check(lk.resolve(2, nullptr, d, &why) == Carry::Whole && why == Why::NoPayload,
              "records nothing cheaper than the row, so the row goes");

        check(lk.note_delta(3, 5, "LOWRANK_DELTA", base, nullptr, RB + 1, RB, 0, 40), "a payload wider than its row");
        check(lk.resolve(3, nullptr, d, &why) == Carry::Whole && why == Why::NotWorth,
              "is not worth carrying: the row is the smaller answer");

        check(lk.note_delta(4, 5, "LOWRANK_DELTA", base, nullptr, 32, RB, 0, 40), "a real difference");
        check(lk.resolve(4, nullptr, d, &why) == Carry::Whole && why == Why::NotHeld,
              "with nobody able to say what is in front of it, still goes whole");
        const BaseKey empty;
        check(lk.resolve(4, &empty, d, &why) == Carry::Whole && why == Why::NotHeld,
              "and an empty key says the same thing as asking nothing");
        check(!lk.note_held(4, 5, BaseKey{}), "naming nothing needs no line, and writes none");
        Held hh;
        check(!lk.held_of(4, hh), "so nothing was written for it");

        check(lk.note_held(4, 5, key('e', 12, RB, 0xbbull)), "the destination holds a row of some base");
        Held wrong;
        check(lk.held_of(4, wrong) && evac::named(wrong.key), "the seat's own line can be read back");
        check(lk.resolve(4, &wrong.key, d, &why) == Carry::Whole && why == Why::Mismatch,
              "and it is not the base this delta was learned on");
        check(lk.note_held(4, 6, base), "a newer generation takes the seat's line over, as the book lets it");
        check(lk.resolve(4, nullptr, d, &why) == Carry::Whole,
              "a null `held` is still a caller that named nothing: honest, and still whole");
        Held got;
        check(lk.held_of(4, got) && evac::same_key(got.key, base), "the held line round-trips every figure");
        check(lk.resolve(4, &got.key, d, &why) == Carry::BasePlusDelta && why == Why::None,
              "base held, delta named: only the payload has to arrive");
        check(d.payload_bytes == 32 && d.row_bytes == RB && std::strcmp(d.tag, "LOWRANK_DELTA") == 0,
              "and the line the caller gets says what it costs, in the tag it came from");
    }

    // ---------------------------------------------------------------- 4. plan_swap
    {
        Ledger lk;
        const int N = 8;
        lk.reset_rows(N);
        const unsigned long long RB = 1 << 20;
        std::vector<int> rows = {0, 1, 2, 3, 4, 5, 6, 7};
        std::vector<unsigned long long> rb(N, RB);
        std::vector<BaseKey> held(N);
        for (int i = 0; i < N; ++i) held[i] = BaseKey{};

        // rows 0 and 3 swap; 1 has a base that does not match; 2 has no line; 4 has a base but is not held;
        // 5 has an unnamed base; 6's payload is not smaller; 7 has no payload.
        const BaseKey b0 = key('a', 0, RB, 1), b3 = key('b', 3, RB, 4);
        lk.note_delta(0, 1, "LOWRANK_DELTA", b0, nullptr, 32, RB, 0, 40);
        lk.note_held(0, 1, b0);
        lk.note_delta(3, 1, "BITPLANE_SLICE", b3, nullptr, 163840, RB, 0, RB);
        lk.note_held(3, 1, b3);
        lk.note_delta(1, 1, "ACTIVE_CHAN_DELTA", key('c', 1, RB, 2), nullptr, 64, RB, 0, 40);
        lk.note_held(1, 1, key('d', 1, RB, 3));
        lk.note_delta(4, 1, "LOWRANK_DELTA", key('e', 4, RB, 5), nullptr, 32, RB, 0, 40);
        lk.note_delta(5, 1, "LOWRANK_DELTA", BaseKey{}, nullptr, 32, RB, 0, 40);
        lk.note_delta(6, 1, "LOWRANK_DELTA", key('f', 6, RB, 6), nullptr, RB, RB, 0, 40);
        lk.note_held(6, 1, key('f', 6, RB, 6));
        lk.note_delta(7, 1, "LOWRANK_DELTA", key('g', 7, RB, 7), nullptr, 0, RB, 0, 40);
        lk.note_held(7, 1, key('g', 7, RB, 7));

        check(lk.held_keys(rows.data(), rows.size(), held.data()) == 5,
              "five of the eight destinations can name themselves, and the list says so");
        for (int i = 0; i < N; ++i) {
            Held one;
            const bool have = lk.held_of(rows[i], one);
            check(have == evac::named(held[i]), "the list and the single ask agree on row id");
            if (have) check(evac::same_key(held[i], one.key), "and name the same bytes for it");
        }

        std::vector<PlanRow> out(N);
        SwapCount c;
        const int n = lk.plan_swap(rows.data(), rb.data(), rows.size(), 64, 0, held.data(), out.data(), &c);
        check(n == 8, "with no cap every row is planned");
        check(c.delta == 2 && c.whole == 6, "exactly the two with their base held go as differences");
        check(c.delta_payload == 32 + 163840 && c.delta_full == 2 * RB, "and they cost their payload, not their row");
        check(c.whole_bytes == 6 * RB, "the rest cost a full row each");
        check(c.plain() == 8 * RB && c.travels() == c.plain() - c.saved(), "the saving is the difference between them");
        check(c.saved() == 2 * RB - c.delta_payload, "named to the byte");
        for (int i = 0; i < n; ++i) check(out[(size_t) i].row == rows[i], "and the plan keeps the caller's order");
        check(out[0].carry == Carry::BasePlusDelta && out[0].bytes == 32, "row 0 is a swap");
        check(out[1].carry == Carry::Whole && out[1].why == Why::Mismatch, "row 1 is refused by a base mismatch");
        check(out[2].carry == Carry::Whole && out[2].why == Why::NoLedger, "row 2 was never a delta");
        check(out[3].carry == Carry::BasePlusDelta && out[3].bytes == 163840, "row 3 is a swap");
        check(out[4].carry == Carry::Whole && out[4].why == Why::NotHeld, "row 4 has a base nobody holds");
        check(out[5].carry == Carry::Whole && out[5].why == Why::UnnamedBase, "row 5 names no base");
        check(out[6].carry == Carry::Whole && out[6].why == Why::NotWorth, "row 6's payload is not smaller");
        check(out[7].carry == Carry::Whole && out[7].why == Why::NoPayload, "row 7 recorded no payload");
        check(c.not_held == 1 && c.mismatch == 1 && c.no_ledger == 1 && c.unnamed_base == 1 && c.not_worth == 1 &&
                  c.no_payload == 1,
              "and every reason is counted once, so a swap that stopped swapping cannot hide");

        // A cap measured in what the decision costs: a byte budget that cannot fit a whole row still fits its delta.
        SwapCount c2;
        const unsigned long long budget = 32 + 163840;   // exactly the two payloads, and no row of either
        const int n2 = lk.plan_swap(rows.data(), rb.data(), rows.size(), 64, budget, held.data(), nullptr, &c2);
        check(n2 == 2, "a budget of two payloads buys exactly two rows");
        check(c2.travels() <= budget, "and the plan never runs past the budget it was given");
        check(c2.delta == 2 && c2.whole == 0, "a delta is taken where its row would not have fitted");
        check(c2.skipped == (int) rows.size() - n2, "the rest is skipped, and named as skipped");

        // max_rows is a boundary, and the rows past it are skipped rather than trimmed.
        SwapCount c3;
        const int n3 = lk.plan_swap(rows.data(), rb.data(), rows.size(), 3, 0, held.data(), nullptr, &c3);
        check(n3 == 3 && c3.skipped == 5, "three rows taken, five left for the next boundary");
        check(c3.delta + c3.whole == 3, "and the three are the first three of the caller's own list");

        // No held array at all: nothing can be a swap, and every row still gets planned.
        SwapCount c4;
        const int n4 = lk.plan_swap(rows.data(), rb.data(), rows.size(), 64, 0, nullptr, nullptr, &c4);
        check(n4 == 8 && c4.delta == 0 && c4.whole == 8 && c4.not_held == 4 && c4.no_ledger == 1 &&
                  c4.unnamed_base == 1 && c4.not_worth == 1 && c4.no_payload == 1,
              "with no destination named every row goes whole, and every reason is still counted");

        // A row with no width known is planned at zero, not at a guess.
        std::vector<unsigned long long> no_rb(N, 0);
        SwapCount c5;
        lk.plan_swap(rows.data(), no_rb.data(), rows.size(), 64, 0, held.data(), nullptr, &c5);
        check(c5.whole_bytes == 0 && c5.delta == 2 && c5.delta_full == 2 * RB,
              "an unknown row width costs the plan nothing, but a swap still knows the row it saved");

        // ---- Step 3b-1: the two lines a tier writes for a *streamed* row (l2_pf.cu:1226-1236).
        // fold_plan() keeps the base in its own store and notes, from the same generation, what the difference
        // costs -- the delta bank's own row width, rank floats (delta_decode.hpp:127).  At this model's real
        // expert row (2,662,400 B = gatec-l47-0010's row_bytes) that is the whole saving: a rank 1 difference
        // travels 8 bytes where its row travels 2.54 MiB.  A row that stops folding gives both lines back
        // (l2_pf.cu:1252-1262), or the printed counters keep discounting bytes that are travelling again.
        Ledger lk2;
        const int M2 = 2;
        lk2.reset_rows(M2);
        const unsigned long long REAL_ROW = 2662400ull;
        const unsigned long long p1 = fnx::delta::delta_row_bytes(fnx::bank128::TagLowrankDelta, 1, 4915200ull, 0);
        const unsigned long long p8 = fnx::delta::delta_row_bytes(fnx::bank128::TagLowrankDelta, 8, 4915200ull, 0);
        check(p1 == 8 && p8 == 32,
              "a low-rank difference row is rank floats rounded up to 8 bytes, whatever the row it was measured over");
        std::vector<int> rows2 = {0, 1};
        std::vector<unsigned long long> rb2(M2, REAL_ROW);
        std::vector<BaseKey> held2(M2);
        held2[0] = key('z', 0, REAL_ROW, 0x5a43dd85f6b147f4ull);
        held2[1] = key('r', 1, REAL_ROW, 0x5a43dd85f6b147f4ull);
        check(lk2.note_delta(0, 3, "LOWRANK_DELTA", held2[0], nullptr, p1, REAL_ROW, 0, 40),
              "the difference of nothing notes its 8 bytes");
        check(lk2.note_held(0, 3, held2[0]), "and the tier says it is holding that row's base");
        check(lk2.note_delta(1, 3, "LOWRANK_DELTA", held2[1], nullptr, p8, REAL_ROW, 0, 40),
              "and the rank 8 difference its 32");
        check(lk2.note_held(1, 3, held2[1]), "for the streamed row beside it");
        std::vector<PlanRow> out2(M2);
        SwapCount c6;
        const int n6 = lk2.plan_swap(rows2.data(), rb2.data(), rows2.size(), 64, 0, held2.data(), out2.data(), &c6);
        check(n6 == 2 && c6.delta == 2 && c6.whole == 0, "both streamed rows are carried as a base plus a difference");
        check(c6.travels() == p1 + p8 && c6.plain() == 2 * REAL_ROW && c6.travels() < c6.plain(),
              "travels is the two payloads (" + std::to_string(c6.travels()) + ") and plain is the two rows (" +
                  std::to_string(c6.plain()) + ")");
        check(c6.plain() - c6.travels() == 2 * REAL_ROW - p1 - p8,
              "the saving is named to the byte: 5 MiB of two rows, and a fold that saved nothing prints equal figures");
        SwapCount c7;
        check(!lk2.clear_delta(0, 2), "an older generation cannot take the streamed row's line back");
        lk2.plan_swap(rows2.data(), rb2.data(), rows2.size(), 64, 0, held2.data(), out2.data(), &c7);
        check(c7.delta == 2 && c7.travels() == c6.travels(), "and a clear that missed leaves the discount standing");
        check(lk2.clear_delta(0, 3) && lk2.clear_held(0, 3), "the plan that stopped folding gives both lines back");
        SwapCount c8;
        lk2.plan_swap(rows2.data(), rb2.data(), rows2.size(), 64, 0, held2.data(), out2.data(), &c8);
        check(c8.delta == 1 && c8.whole == 1 && c8.travels() == p8 + REAL_ROW,
              "and the next plan counts that row's whole row again -- no discount for bytes that are travelling");
    }

    // ---------------------------------------------------------------- 10c. Step 3b-2: the pass that pays for the base
    //
    // run/20261222-094759/s3bon:133-134 printed "fold: 5 of 10310" beside "swap 0 delta ... no_line 10310", and
    // :157-158 printed "fold: 7" beside "3 delta + 1 not_smaller".  Three causes, all fixed in l2_pf.cu: the swap
    // ledger was sized *after* the fold had already written into it, a fold wrote its lines only on the pass whose
    // base landed (so every later pass described the pass before it), and the bytes a base and a bank's vectors
    // crossed with were not counted anywhere.  What has to hold afterwards is here:
    //   * the landing is charged, to the byte, to the pass that moved it (Delta::landing_bytes), so a first pass
    //     honestly says it travelled more than a plain pass would have rather than printing a saving it never had;
    //   * every pass writes its own line at its own generation, and a stamp from a pass that already went by is
    //     refused instead of quietly replacing the current one;
    //   * a difference that is not smaller than the row it replaces answers Whole with payload_not_smaller -- the
    //     same answer fold_plan() gives with Why::NotWorth before a byte of it is uploaded -- so one row cannot be
    //     "folded" in one line of one pass and "whole" in the other.
    {
        Ledger lk4;
        const int M5 = 2;
        lk4.reset_rows(M5);
        const unsigned long long REAL_ROW5 = 2662400ull;      // gatec-l47-0010's own row, from its .idx
        const unsigned long long PL5 = fnx::delta::delta_row_bytes(fnx::bank128::TagLowrankDelta, 1, 4915200ull, 0);
        const unsigned long long VECT5 = 4915200ull * 4ull;   // one rank-1 basis at this width: 18.75 MiB
        std::vector<int> rows5 = {0, 1};
        std::vector<unsigned long long> rb5(M5, REAL_ROW5);
        std::vector<BaseKey> held5(M5);
        held5[0] = key('u', 0, REAL_ROW5, 0x5a43dd85f6b147f4ull);
        held5[1] = key('v', 1, REAL_ROW5, 0x5a43dd85f6b147f4ull);

        // ---- pass 1: both bases land, and the bank's vectors with them
        check(lk4.note_delta(0, 21, "LOWRANK_DELTA", held5[0], nullptr, PL5, REAL_ROW5, 0, REAL_ROW5,
                             REAL_ROW5 + VECT5), "pass one notes its payload and what landed beside it");
        check(lk4.note_held(0, 21, held5[0]), "... and that the tier is holding the base it adds onto");
        check(lk4.note_delta(1, 21, "LOWRANK_DELTA", held5[1], nullptr, PL5, REAL_ROW5, 0, REAL_ROW5, REAL_ROW5),
              "the second row pays for its base only, because the vectors are already up");
        check(lk4.note_held(1, 21, held5[1]), "... and says where that base sits");
        SwapCount c20;
        (void) lk4.plan_swap(rows5.data(), rb5.data(), rows5.size(), 64, 0, held5.data(), nullptr, &c20);
        check(c20.delta == 2 && c20.landing == 2 * REAL_ROW5 + VECT5,
              "the landing is counted to the byte: " + std::to_string(c20.landing));
        check(c20.travels() == 2 * PL5 + c20.landing,
              "and travels says what crossed -- the two payloads plus the landing, not the payload alone");
        check(c20.plain() == 2 * REAL_ROW5, "plain stays what a pass with no fold would have moved: two rows");
        check(c20.travels() > c20.plain(),
              "a first pass honestly costs more than it saves, and prints landing so the log can be read");
        check(lk4.counts().delta == 2, "the desk view and the plan answer for the same two rows, on one pass");

        // ---- pass 2: the same two rows, a newer generation, nothing left to land
        check(lk4.note_delta(0, 22, "LOWRANK_DELTA", held5[0], nullptr, PL5, REAL_ROW5, 0, REAL_ROW5),
              "a newer pass writes the same row's line again -- an older note is no reason to refuse it");
        check(lk4.note_held(0, 22, held5[0]), "... and the newer held line stands beside it");
        check(lk4.note_delta(1, 22, "LOWRANK_DELTA", held5[1], nullptr, PL5, REAL_ROW5, 0, REAL_ROW5),
              "for the row next to it");
        check(lk4.note_held(1, 22, held5[1]), "... likewise");
        SwapCount c21;
        (void) lk4.plan_swap(rows5.data(), rb5.data(), rows5.size(), 64, 0, held5.data(), nullptr, &c21);
        check(c21.delta == 2 && c21.landing == 0 && c21.travels() == 2 * PL5 && c21.travels() < c21.plain(),
              "steady state: two payloads travel where two rows would (" + std::to_string(c21.travels()) + " of " +
                  std::to_string(c21.plain()) + " bytes)");
        check(!lk4.note_delta(0, 22, "LOWRANK_DELTA", held5[0], nullptr, PL5, REAL_ROW5, 0, REAL_ROW5, REAL_ROW5),
              "and a line stamped with a pass that already went by is refused, not written behind the current one");
        SwapCount c22;
        (void) lk4.plan_swap(rows5.data(), rb5.data(), rows5.size(), 64, 0, held5.data(), nullptr, &c22);
        check(c22.delta == 2 && c22.landing == 0, "which leaves the current pass's figures standing, discount and all");
        bool matched = true;
        for (int i = 0; i < M5; ++i) {
            Delta d;
            Why wy = Why::None;
            if (lk4.resolve(i, &held5[i], d, &wy) != Carry::BasePlusDelta) matched = false;
        }
        check(matched, "every folded row is a difference in the same pass's plan (fold_unmatched answers 0)");

        // ---- the density rule, in bytes: one channel in seven (the real gatec-s2-active-0000 bank) never folds,
        // one channel in 64 (gatec-s2-thin-0000) folds with room to spare
        const unsigned long long dense =
            fnx::delta::delta_row_bytes(fnx::bank128::TagActiveChanDelta, 0, 4915200ull, (4915200ull + 6ull) / 7ull);
        const unsigned long long thin =
            fnx::delta::delta_row_bytes(fnx::bank128::TagActiveChanDelta, 0, 4915200ull, (4915200ull + 63ull) / 64ull);
        check(dense > REAL_ROW5, "one channel in seven is " + std::to_string(dense) +
                                     " bytes over a " + std::to_string(REAL_ROW5) + " byte row: never worth shipping");
        check(thin * 8ull < REAL_ROW5, "one channel in 64 is " + std::to_string(thin) + " bytes, under an eighth of it");
        check(lk4.note_delta(0, 23, "ACTIVE_CHAN_DELTA", held5[0], nullptr, dense, REAL_ROW5, 0, REAL_ROW5),
              "the dense one is still a legal line -- refused for size, never for its tag");
        SwapCount c23;
        (void) lk4.plan_swap(rows5.data(), rb5.data(), rows5.size(), 64, 0, held5.data(), nullptr, &c23);
        Delta d23;
        Why why23 = Why::None;
        (void) lk4.resolve(0, &held5[0], d23, &why23);
        check(c23.whole == 1 && c23.delta == 1 && why23 == Why::NotWorth,
              "and plan_swap carries it whole with payload_not_smaller, which is fold_plan's not_worth in other words");
        check(lk4.note_delta(0, 24, "ACTIVE_CHAN_DELTA", held5[0], nullptr, thin, REAL_ROW5, 0, REAL_ROW5),
              "the sparse one notes its " + std::to_string(thin) + " bytes");
        check(lk4.note_held(0, 24, held5[0]), "with the base it is adding onto");
        SwapCount c24;
        (void) lk4.plan_swap(rows5.data(), rb5.data(), rows5.size(), 64, 0, held5.data(), nullptr, &c24);
        check(c24.delta == 2 && c24.travels() == thin + PL5 && c24.plain() == 2 * REAL_ROW5,
              "and both tags travel as differences in one pass: " + std::to_string(c24.travels()) + " of " +
                  std::to_string(c24.plain()) + " bytes");
    }

    // ---------------------------------------------------------------- 10d. Step 3b-3: this pass's fold answers for the row
    //
    // run/20261222-133005/s3bon:157-158 printed "swap 8 delta ... no_line 10301" beside "fold: 7 ... no_entry
    // 10303", and the pass claimed a saving it did not have (travels 21120 of plain 21115 MiB).  The reason was
    // two writers, not a wrong byte: seating an organ writes a difference line for every tag it seats
    // (engine.cu:2712), while the fold book only ever takes the rows it can carry coefficients or a channel mask
    // for -- a BITPLANE_SLICE until 3b', and the dense ACTIVE a seat describes but never carried.  A ledger line
    // for a row the fold declined is therefore not a discount.  What has to hold now:
    //   * with the pass's fold mask handed in, plan_swap() counts delta for exactly the folded rows; a declined
    //     row travels whole and is counted as Why::FoldUnpicked ("fold_declined"), so whole = no_line + ... +
    //     fold_declined and the two log lines add up to the same streamed count;
    //   * fold_unmatched is asked in both directions and answers 0 for an honest veto -- it stays the bug counter;
    //   * with no mask (the fold off, or Step 2c running alone) the ledger's own answer is the answer, unchanged.
    {
        Ledger lk6;
        const int M6 = 3;
        lk6.reset_rows(M6);
        const unsigned long long ROW6 = 2662400ull;            // the real gatec row width again
        const unsigned long long PL6 = fnx::delta::delta_row_bytes(fnx::bank128::TagLowrankDelta, 1, 4915200ull, 0);
        // The row the fold turned down has to be one the *ledger* would have shipped: the dense ACTIVE answers
        // payload_not_smaller on its own, and what the log of run/20261222-133005 left behind was a BITPLANE_SLICE
        // whose bits are smaller than the row -- a seat's line, no fold entry.  One channel in 64 is that shape.
        const unsigned long long VETO6 =
            fnx::delta::delta_row_bytes(fnx::bank128::TagActiveChanDelta, 0, 4915200ull, (4915200ull + 63ull) / 64ull);
        std::vector<int> rows6 = {0, 1, 2};
        std::vector<unsigned long long> rb6(M6, ROW6);
        std::vector<BaseKey> held6(M6);
        held6[0] = key('u', 0, ROW6, 0x5a43dd85f6b147f4ull);
        held6[1] = key('v', 1, ROW6, 0x5a43dd85f6b147f4ull);
        held6[2] = key('w', 2, ROW6, 0x5a43dd85f6b147f4ull);

        // row 0: folded low-rank, base held, vectors landed on the pass that first noted it.
        check(lk6.note_delta(0, 31, "LOWRANK_DELTA", held6[0], nullptr, PL6, ROW6, 0, ROW6, ROW6 + 18750000ull),
              "a folded row notes its payload and the vectors that landed with it");
        check(lk6.note_held(0, 31, held6[0]), "... and where the base it adds onto sits");
        // row 1: a seated organ's line -- smaller than the row, so the ledger itself would call it a difference.
        // This is exactly the dense ACTIVE row that the fold book has no entry for.
        check(lk6.note_delta(1, 31, "ACTIVE_CHAN_DELTA", held6[1], nullptr, VETO6, ROW6, 0, ROW6),
              "a seated organ notes a difference line for its own tag");
        check(lk6.note_held(1, 31, held6[1]), "... with the base it was learned on");
        // row 2: nothing at all -- the ordinary streamed row.
        check(VETO6 * 6ull < ROW6, "and it is smaller than its row, so the ledger offers it as a delta (" +
                                       std::to_string(VETO6) + " of " + std::to_string(ROW6) + " bytes)");

        // ---- what the two writers answered for the same pass, one mask in hand
        const unsigned char mask6[M6] = {1, 0, 0};   // fold_plan folded row 0 only
        SwapCount c25;
        (void) lk6.plan_swap(rows6.data(), rb6.data(), rows6.size(), 64, 0, held6.data(), nullptr, &c25, mask6);
        check(c25.delta == 1, "one folded row is one delta -- the organ's line for a row the fold declined is not a "
                              "second one (" + std::to_string(c25.delta) + ")");
        check(c25.whole == 2 && c25.fold_veto == 1 && c25.no_ledger == 1,
              "and both rows travel whole: one declined by the fold, one with no line at all (whole " +
                  std::to_string(c25.whole) + " / fold_declined " + std::to_string(c25.fold_veto) + " / no_line " +
                  std::to_string(c25.no_ledger) + ")");
        check(c25.fold_unmatched == 0,
              "an honest veto is not a contradiction: fold_unmatched stays 0 (" + std::to_string(c25.fold_unmatched) + ")");
        check(c25.travels() == c25.plain() - (ROW6 - PL6) + (ROW6 + 18750000ull),
              "travels charges the payload, the landing and two whole rows, nothing discounted twice");
        check(c25.plain() == 3 * ROW6, "plain is still the three rows a fold-less pass would have moved");

        // ---- the same three rows with no mask: Step 2c's answer, one byte at a time
        SwapCount c26;
        (void) lk6.plan_swap(rows6.data(), rb6.data(), rows6.size(), 64, 0, held6.data(), nullptr, &c26);
        check(c26.delta == 2 && c26.whole == 1 && c26.fold_veto == 0 && c26.fold_unmatched == 0,
              "no mask, no veto: the ledger's own two deltas stand, and neither self-check fires");

        // ---- direction one of the self-check: the mask says "folded", the ledger has nothing to add onto.  Row 2
        // has no line at all, so a mask that points there is the wrong-mask bug this counter exists for.
        const unsigned char mask7[M6] = {0, 0, 1};
        SwapCount c27;
        (void) lk6.plan_swap(rows6.data(), rb6.data(), rows6.size(), 64, 0, held6.data(), nullptr, &c27, mask7);
        check(c27.fold_unmatched == 1,
              "a row the fold answered that this plan carries whole is a contradiction, counted (" +
                  std::to_string(c27.fold_unmatched) + ")");
        check(c27.delta == 0 && c27.whole == 3 && c27.fold_veto == 2,
              "... and the two rows it vetoed instead are counted as their own reason, not as that contradiction "
              "(delta " + std::to_string(c27.delta) + " / whole " + std::to_string(c27.whole) + " / declined " +
                  std::to_string(c27.fold_veto) + ")");

        // ---- direction two: a plan that carries a difference nobody folded.  Reachable only with a mask wired
        // to the wrong rows, which is the point of keeping the second condition.
        Ledger lk7;
        lk7.reset_rows(1);
        std::vector<int> rows8 = {0};
        std::vector<unsigned long long> rb8(1, ROW6);
        std::vector<BaseKey> held8(1, key('u', 0, ROW6, 0x5a43dd85f6b147f4ull));
        SwapCount c28;
        (void) lk7.plan_swap(rows8.data(), rb8.data(), rows8.size(), 64, 0, held8.data(), nullptr, &c28, nullptr);
        check(c28.whole == 1 && c28.no_ledger == 1 && c28.fold_unmatched == 0,
              "an empty ledger with no mask says whole and stays quiet");

        // ---- steady state under a mask: the second pass of the same two folded rows, nothing left to land
        check(lk6.note_delta(0, 32, "LOWRANK_DELTA", held6[0], nullptr, PL6, ROW6, 0, ROW6),
              "the next pass writes its own line for the folded row");
        check(lk6.note_held(0, 32, held6[0]), "... and its base again");
        SwapCount c29;
        (void) lk6.plan_swap(rows6.data(), rb6.data(), rows6.size(), 64, 0, held6.data(), nullptr, &c29, mask6);
        check(c29.delta == 1 && c29.landing == 0 && c29.fold_veto == 1 && c29.fold_unmatched == 0,
              "steady pass: one delta, landing 0, one row the fold declined (delta " + std::to_string(c29.delta) +
                  " / landing " + std::to_string(c29.landing) + " / declined " + std::to_string(c29.fold_veto) + ")");
        check(c29.travels() < c29.plain() && c29.plain() - c29.travels() == ROW6 - PL6,
              "and the steady pass saves exactly the folded row minus its payload, in bytes: " +
                  std::to_string(c29.plain() - c29.travels()) + " of " + std::to_string(c29.plain()));
    }

    // ---------------------------------------------------------------- 6. touched_spans
    {
        Span sp[8];
        check(evac::touched_spans(0, 0, 0, 512, sp, 8) == 0, "an empty row owes no span");
        check(evac::touched_spans(1 << 20, 100, 300, 0, sp, 8) == 1 && sp[0].off == 100 && sp[0].bytes == 200,
              "a format with no blocks gets exactly the range");
        check(evac::touched_spans(1 << 20, 100, 300, 1u << 20, sp, 8) == 1 && sp[0].off == 100 && sp[0].bytes == 200,
              "and so does a block wider than the row");
        // iq4_xs: 32 channels per block, 18 bytes a block - a payload over channels 100..300 lives in blocks 3..9.
        const unsigned long long blk = 18;
        const int n = evac::touched_spans(1 << 20, 3 * blk + 5, 9 * blk - 2, blk, sp, 8);
        check(n == 6, "widened outward to whole blocks, that is blocks 3 to 8: six of them");
        check(sp[0].off == 3 * blk && sp[0].bytes == blk, "the first block is whole, not cut at the payload's edge");
        check(sp[n - 1].off == 8 * blk && sp[n - 1].off + sp[n - 1].bytes == 9 * blk,
              "and the last one closes the block the payload stops in");
        unsigned long long sum = 0;
        for (int i = 0; i < n; ++i) sum += sp[i].bytes;
        check(sum == (unsigned long long) n * blk, "the spans tile the widened range with no gap and no overlap");
        const int n1 = evac::touched_spans(1 << 20, 3 * blk + 5, 9 * blk - 2, blk, sp, 1);
        check(n1 == 1 && sp[0].off == 3 * blk && sp[0].bytes == 6 * blk,
              "one span of room merges the whole widened range instead of overflowing");
        const int ncount = evac::touched_spans(1 << 20, 3 * blk + 5, 9 * blk - 2, blk, nullptr, 0);
        check(ncount == 6, "and a count-only ask names the same six");
        check(evac::touched_spans(1000, 990, 5000, 128, sp, 4) == 1 && sp[0].off == 896 && sp[0].bytes == 104,
              "a range running off the end of the row is clamped, not read past it");
        check(evac::touched_spans(1000, 4000, 9000, 128, sp, 4) == 1 && sp[0].off == 896 && sp[0].bytes == 104,
              "and so is one that starts past the end");
        check(evac::touched_spans(1000, 500, 400, 128, sp, 4) == 1 && sp[0].off == 384 && sp[0].bytes == 128,
              "a reversed range still answers with the one block it points at");
    }

    // ---------------------------------------------------------------- 7. clearing, generations and rollback
    {
        Ledger lk;
        lk.reset_rows(4);
        const unsigned long long RB = 1 << 20;
        const BaseKey b = key('h', 1, RB, 8);
        lk.note_delta(1, 10, "LOWRANK_DELTA", b, nullptr, 32, RB, 0, 40);
        lk.note_held(1, 10, b);
        Delta d;
        Why why = Why::None;
        check(lk.resolve(1, nullptr, d, &why) == Carry::Whole, "a null held stays whole");
        Held h;
        check(lk.resolve(1, &(h = Held{}, h.key), d, &why) == Carry::Whole, "and an empty one too");
        lk.held_of(1, h);
        check(lk.resolve(1, &h.key, d, &why) == Carry::BasePlusDelta, "the real held key swaps");
        check(!lk.clear_delta(1, 9), "an older generation cannot wipe a newer delta line");
        check(!lk.clear_held(1, 9), "nor a newer held line");
        check(lk.clear_delta(1, 10) && lk.clear_held(1, 10), "the generation that wrote them can");
        check(lk.resolve(1, &h.key, d, &why) == Carry::Whole && why == Why::NoLedger,
              "and after the clear the row is a whole row again - which is the rollback");
        check(lk.note_delta(1, 9, "LOWRANK_DELTA", b, nullptr, 32, RB, 0, 40),
              "a cleared line is open again: the clear was generation-free, so any writer may take it");
        check(lk.resolve(1, &h.key, d, &why) == Carry::BasePlusDelta, "and the row swaps again right away");
        check(lk.note_delta(1, 12, "LOWRANK_DELTA", b, nullptr, 32, RB, 0, 40),
              "a newer generation still takes the line back over an older one");
        check(lk.resolve(1, &h.key, d, &why) == Carry::BasePlusDelta, "and still swaps");
        lk.reset_rows(4);
        check(lk.resolve(1, &h.key, d, &why) == Carry::Whole && why == Why::NoLedger,
              "and a reshaped arena forgets every line: 0 rows, then 1 rows, is the same as a fresh boot");
        check(lk.rows() == 4, "the reshape still reports the shape");
        lk.reset_rows(-1);
        check(lk.rows() == 0, "a negative shape is no arena");
        Delta dd;
        check(!lk.get_delta(0, dd) && !lk.held_of(0, h), "and no row is readable in it");
    }

    // -------------------  7b. a graduation taken back takes the ledger's line about it back too
    //
    // engine.cu seats an organ and writes two lines: the difference it is made of (note_delta) and the name of what
    // the seat holds (note_held).  A slot is not the organ's forever -- an arena lend hands the slot to K/V -- and a
    // ledger that still says "the base is home" after that sends a difference onto weights that are not there.  The
    // undo path is what takes the line back, through the Cancel hook l2_naturalize.hpp now carries; this is that
    // path wired the way engine.cu wires it, on the CPU alone.
    {
        Ledger lk;
        lk.reset_rows(2048);
        const unsigned long long RB = 1 << 20;
        const BaseKey b = key('m', 7, RB, 7);
        const int row = 1031;                       // layer * n_experts + expert, the number the seat reports
        lk.note_delta(row, 5, "LOWRANK_DELTA", b, nullptr, 32, RB, 0, 40);
        lk.note_held(row, 5, b);
        Delta d;
        Held h;
        Why why = Why::None;
        check(lk.counts().delta == 1, "while the organ holds its seat the row counts as a swap");
        lk.held_of(row, h);
        check(lk.resolve(row, &h.key, d, &why) == Carry::BasePlusDelta, "and a plan carries it as a difference");

        // the seat, the two mirrors it publishes, and the cancel -- one organ, one card, one free seat
        struct Mir {
            std::vector<int> slot_of;
            std::vector<int> owner;
        } mir{{std::vector<int>(2048, -1)}, {std::vector<int>(4096, -1)}};
        fnx::nat::Write w;
        w.ctx = &mir;
        w.set_slot_of = [](void* ctx, int, int expert, int slot) {
            Mir* m = static_cast<Mir*>(ctx);
            if (expert >= 0 && expert < (int) m->slot_of.size()) m->slot_of[(size_t) expert] = slot;
        };
        w.set_owner = [](void* ctx, int, int pool, int seat, int own) {
            Mir* m = static_cast<Mir*>(ctx);
            const size_t k = (size_t) pool * 1024 + (size_t) seat;
            if (k < m->owner.size()) m->owner[k] = own;
        };
        fnx::nat::Plan one;
        fnx::nat::Action a;
        a.organ = 0;
        a.expert = row;
        a.cards_used = 1;
        a.card[0].card = 0;
        a.card[0].pool = 0;
        a.card[0].seat = 41;
        a.card[0].taken = true;
        a.seated_gen = 5;                                   // what the party that wrote the lines stamped
        one.actions.push_back(a);
        one.seated = 1;
        fnx::nat::apply(one, w, fnx::nat::SlotBase{});
        check(mir.slot_of[(size_t) row] == 41 && mir.owner[41] == row, "the seat lands on both mirrors");

        struct Cx {
            Ledger* lk;
            int calls = 0;
            int expert = -1;
            unsigned long long gen = 0;
        } cb{&lk, 0, -1, 0};
        fnx::nat::Cancel cx;
        cx.ctx = &cb;
        cx.forget = [](void* ctx, int expert, unsigned long long gen) -> bool {
            Cx* c = static_cast<Cx*>(ctx);
            ++c->calls;
            c->expert = expert;
            c->gen = gen;
            return c->lk->cancel_graduation(expert, gen);
        };

        // the generation guard first: the boundary that wrote the line is the one that may take it back
        check(!lk.cancel_graduation(row, 4), "an older rollback cannot wipe a newer boundary's line");
        check(lk.counts().delta == 1, "and the counter stays where it was");

        fnx::nat::undo(one, w, &cx);
        check(cb.calls == 1 && cb.expert == row && cb.gen == 5,
              "one undo names the organ once, with the generation the seat carried - not once per card");
        check(mir.slot_of[(size_t) row] == -1 && mir.owner[41] == -1, "the seat is back to nobody");
        check(lk.counts().delta == 0, "and the swap counter goes back with the seat, which is the whole point");
        check(!lk.get_delta(row, d) && !lk.held_of(row, h), "both lines are gone: the difference and the base's name");
        check(lk.resolve(row, &h.key, d, &why) == Carry::Whole && why == Why::NoLedger,
              "the row travels whole again, so a plan can never add a difference onto a base that left");

        // a newer boundary seats the same organ, and a caller with no generation stamped forgets the row outright
        lk.note_delta(row, 6, "LOWRANK_DELTA", b, nullptr, 32, RB, 0, 40);
        lk.note_held(row, 6, b);
        check(lk.counts().delta == 1, "a newer boundary seats the organ again");
        check(lk.cancel_graduation(row, 0),
              "a cancel that stamped no generation still clears the row, the way a reshaped arena does");
        check(lk.counts().delta == 0 && !lk.get_delta(row, d) && !lk.held_of(row, h),
              "and both lines go with it, older or not");

        // the switch itself: off (the default) there is no ledger to cancel in, and nothing moves
        {
            Ledger& g = evac::swap_ledger();
            g.reset_rows(64);
            g.note_delta(9, 7, "LOWRANK_DELTA", b, nullptr, 32, RB, 0, 40);
            g.note_held(9, 7, b);
            check(g.counts().delta == 1, "the shared ledger knows the row");
            check(!evac::cancel_graduation(9, 7), "off, the cancel path is not asked at all");
            check(g.counts().delta == 1, "and the shared ledger keeps every line it had");
            setenv("FNX_PF_DELTA_SWAP", "1", 1);
            check(evac::cancel_graduation(9, 7), "on, the generation that wrote the line takes it back");
            check(g.counts().delta == 0, "and the counter comes down with it");
            check(!evac::cancel_graduation(-1, 7) && !evac::cancel_graduation(64, 7),
                  "a row outside the arena is refused rather than guessed at");
            unsetenv("FNX_PF_DELTA_SWAP");
        }
    }

    // ----------------------------  5b. counts(): the ceiling a plan is measured against
    {
        Ledger lk;
        lk.reset_rows(6);
        const unsigned long long RB = 1 << 20;
        for (int i = 0; i < 3; ++i) {
            const BaseKey b = key((char) ('i' + i), i, RB, (unsigned long long) i);
            lk.note_delta(i, 1, "LOWRANK_DELTA", b, nullptr, 32, RB, 0, 40);
            lk.note_held(i, 1, b);
        }
        lk.note_delta(3, 1, "LOWRANK_DELTA", key('l', 3, RB, 3), nullptr, 32, RB, 0, 40);   // base not held
        SwapCount c = lk.counts();
        check(c.delta == 3 && c.whole == 1, "three rows are ready to swap and one is waiting for its base");
        check(c.delta_payload == 96 && c.delta_full == 3 * RB, "the ceiling is stated in payload and in rows");
        check(c.not_held == 1, "and the row that is waiting says why");
        Held g;
        lk.held_of(4, g);
        lk.note_delta(4, 1, "LOWRANK_DELTA", key('m', 4, RB, 4), nullptr, 32, RB, 0, 40);
        SwapCount c2 = lk.counts();
        check(c2.delta == 3 && c2.not_held == 2, "a delta with nothing written about its seat is still not swappable");
        (void) g;
    }

    // ---------------------------------------------------------------- 8. races
    {
        Ledger lk;
        lk.reset_rows(64);
        const unsigned long long RB = 1 << 20;
        std::atomic<int> ready{0};
        std::thread writer([&] {
            for (int i = 0; i < 64; ++i) {
                const BaseKey b = key('n', i, RB, (unsigned long long) i);
                lk.note_delta(i, 1, "LOWRANK_DELTA", b, nullptr, 32, RB, 0, 40);
                lk.note_held(i, 1, b);
                ready.store(i + 1, std::memory_order_release);
            }
        });
        bool torn = false;
        while (ready.load(std::memory_order_acquire) < 64) {
            for (int i = 0; i < 64; ++i) {
                Delta d;
                Why why = Why::None;
                if (lk.resolve(i, nullptr, d, &why) == Carry::Whole && why == Why::NoLedger) continue;
                // Any line a reader sees has to be complete: a tag off the three, or a width pair half written, is a
                // torn line and the run would seat weights off it.
                if (!evac::delta_tag_name(d.tag)) torn = true;
                if (d.row_bytes != 0 && d.row_bytes != RB) torn = true;
                Held h;
                if (lk.held_of(i, h) && h.key.bytes != RB) torn = true;
            }
        }
        writer.join();
        check(!torn, "a reader over a writer's shoulder never sees half a line");
        bool all = true;
        for (int i = 0; i < 64; ++i) {
            Delta d;
            Held h;
            lk.held_of(i, h);
            Why why = Why::None;
            if (lk.resolve(i, &h.key, d, &why) != Carry::BasePlusDelta) all = false;
        }
        check(all, "and once the writer is done every row swaps");
    }

    // ---------------------------------------------------------------- 9. the knobs, every one off by default
    {
        const char* names[] = {"FNX_PF_DELTA_SWAP", "FNX_PF_DELTA_SWAP_ROWS", "FNX_PF_DELTA_SWAP_MIB"};
        for (const char* n : names) unsetenv(n);
        check(!evac::pf_delta_swap(), "a run with no environment never plans a swap");
        check(evac::pf_delta_burst_rows() == 32, "and when it does, one boundary carries 32 rows at most");
        check(evac::pf_delta_burst_mib() == 64, "and 64 MiB of payload at most");
        setenv("FNX_PF_DELTA_SWAP", "junk", 1);
        setenv("FNX_PF_DELTA_SWAP_ROWS", "0", 1);
        setenv("FNX_PF_DELTA_SWAP_MIB", "-3", 1);
        check(!evac::pf_delta_swap(), "a garbage swap knob reads as off rather than stopping a server");
        check(evac::pf_delta_burst_rows() == 1, "a zero row cap is one row, never zero planning");
        check(evac::pf_delta_burst_mib() == 0, "and a negative byte cap means no cap");
        setenv("FNX_PF_DELTA_SWAP_ROWS", "999999", 1);
        check(evac::pf_delta_burst_rows() == 4096, "a wild row cap is clamped, not believed");
        setenv("FNX_PF_DELTA_SWAP", "1", 1);
        setenv("FNX_PF_DELTA_SWAP_ROWS", "128", 1);
        setenv("FNX_PF_DELTA_SWAP_MIB", "0", 1);
        check(evac::pf_delta_swap() && evac::pf_delta_burst_rows() == 128 && evac::pf_delta_burst_mib() == 0,
              "the switch, a bigger boundary and an uncapped one all read as set");
        for (const char* n : names) unsetenv(n);
        check(!evac::pf_delta_swap(), "the default is the environment an engine ships with");
    }

    // The book above the swap ledger is untouched by it: the homes, their names and their order are still three.
    {
        check(evac::burst_rank(evac::Home::L3Chunk) == 0 && evac::burst_rank(evac::Home::ParkBlock) == 1 &&
                  evac::burst_rank(evac::Home::GgufSpan) == 2 && evac::burst_rank(evac::Home::None) == 3,
              "the burst order of the three homes is exactly what Step 1a tested");
        check(std::strcmp(evac::name_of(evac::Home::GgufSpan), "GGUF_SPAN") == 0, "and they still print their names");
        check(std::strcmp(evac::name_of(Carry::BasePlusDelta), "delta") == 0 &&
                  std::strcmp(evac::name_of(Why::Mismatch), "base_mismatch") == 0,
              "a swap and its refusals print too, so a Gate C log can be read by a human");
    }

    std::printf("l2_swap_plan_test: %s (%d failures)\n", fails ? "FAILED" : "ok", fails);
    return fails ? 1 : 0;
}
