// The tier's bank pick for a forced L2 -> L3 demotion (src/l2_bank_pick.hpp), on the CPU alone:
//   1. make_banks() cuts the arena into fixed banks (a short last one) and says "one allocation" when either size is missing;
//   2. banks_of() answers which banks a row crosses, and only the ones it really touches;
//   3. pick_banks() hands back the COLDEST banks first and stops at the ask: an ask of 0 takes nothing, headroom it can
//      already cover takes nothing, and a row this call will not drop pins its banks (a partial demotion never pays for
//      a warm expert it did not need, and nothing is ever lost - every row that goes is named).
// Exit 0 when all pass; each failure printed.
#include <cstdio>
#include <string>
#include <utility>
#include <vector>

#include "../src/l2_bank_pick.hpp"

static int fails = 0;
static void check(bool ok, const std::string& m) {
    if (!ok) {
        std::printf("FAIL: %s\n", m.c_str());
        ++fails;
    }
}

static std::string join(const std::vector<int>& v) {
    std::string s;
    for (int x : v) {
        if (!s.empty()) s += ",";
        s += std::to_string(x);
    }
    return s;
}

int main() {
    using namespace fnx::l2::banks;
    constexpr size_t MiB = 1ull << 20;

    // 1. the cut
    const std::vector<Bank> whole = make_banks(768 * MiB, 0);
    check(whole.empty(), "bank size 0: the arena stays one allocation");
    check(make_banks(0, 64 * MiB).empty(), "arena size 0: nothing to cut");
    const std::vector<Bank> odd = make_banks(700 * MiB, 64 * MiB);
    check(odd.size() == 11, "700 MiB by 64 MiB: 11 banks");
    check(odd.size() == 11 && odd[10].bytes == 60 * MiB, "the last bank is what is left (60 MiB)");
    check(odd.size() == 11 && odd[10].off == 640 * MiB, "banks lie side by side, no gap");

    // 2. which banks a row touches (64 MiB banks)
    const std::vector<Bank> B = make_banks(768 * MiB, 64 * MiB);
    check(B.size() == 12, "768 MiB by 64 MiB: 12 banks");
    check(join(banks_of(B, 56 * MiB, 8 * MiB)) == "0", "a row ending exactly on a bank line stays in that bank");
    check(join(banks_of(B, 64 * MiB, 8 * MiB)) == "1", "a row starting exactly on a bank line starts the next bank");
    check(banks_of(B, 100 * MiB, 0).empty(), "a zero-length row crosses nothing");
    check(join(banks_of(B, 60 * MiB, 8 * MiB)) == "0,1", "a straddling row names both banks");

    // 3. the desk. Setup stacks the hot list first, so a bigger at[] is colder: cold[] = at[].
    //   e0 16..48M   cold 100  -> bank 0
    //   e1 60..68M   cold 500  -> banks 0,1
    //   e2 200..232M cold 900  -> bank 3
    //   e3 316..324M cold 1000 -> banks 4,5
    //   e4 700..732M cold 50   -> banks 10,11  (the warmest row of the desk, at the far end)
    //   e5 not resident (its bytes left for an earlier demotion) -> buys nothing
    const size_t n = 6;
    std::vector<size_t> off = {16 * MiB, 60 * MiB, 200 * MiB, 316 * MiB, 700 * MiB, 400 * MiB};
    std::vector<size_t> len = {32 * MiB, 8 * MiB, 32 * MiB, 8 * MiB, 32 * MiB, 0};
    std::vector<double> cold = {100, 500, 900, 1000, 50, 700};
    std::vector<char> droppable(n, 1);

    // keys: bank 2,6,7,8,9 = +inf (nothing resident crosses them) -> first; 4,5 = 1000; 3 = 900; 1 = 500; 0 = 100; 10,11 = 50
    const Sel a = pick_banks(B, off, len, cold, droppable, 100 * MiB, 0, false);
    check(join(a.banks) == "2,6", "100 MiB ask: the two empty banks, coldest first");
    check(a.experts.empty(), "no row lives in them: nothing is lost");
    check(a.freed_bytes == 128 * MiB, "two banks of 64 MiB");
    check(a.met_target, "the ask is met");

    const Sel b = pick_banks(B, off, len, cold, droppable, 400 * MiB, 0, false);
    check(join(b.banks) == "2,6,7,8,9,4,5", "400 MiB ask: empty banks, then the coldest rows, and it stops there");
    check(join(b.experts) == "3", "only e3's row goes, and it goes whole (banks 4 and 5 both taken)");
    check(b.freed_bytes == 448 * MiB, "7 banks, so more than the ask: bank granularity");
    check(b.met_target, "the ask is met");

    const Sel c = pick_banks(B, off, len, cold, droppable, 0, 0, true);
    check(join(c.banks) == "2,6,7,8,9,4,5,3,1,0,10,11", "the full demotion takes every bank it may");
    check(join(c.experts) == "0,1,2,3,4", "every resident row goes with them, ascending");
    check(c.freed_bytes == 768 * MiB, "the whole arena back");
    check(c.met_target, "an ask of 0 is met by definition");

    // e2 answers nowhere else this call: bank 3 cannot go, and the pick works around it
    std::vector<char> guarded = droppable;
    guarded[2] = 0;
    const Sel d = pick_banks(B, off, len, cold, guarded, 400 * MiB, 0, false);
    check(join(d.banks) == "2,6,7,8,9,4,5", "a pinned row's bank is skipped, not obeyed: same 7 banks");
    check(join(d.experts) == "3", "e2 stays in the arena");
    check(d.met_target, "still met");

    const Sel e = pick_banks(B, off, len, cold, guarded, 0, 0, true);
    check(join(e.banks) == "2,6,7,8,9,4,5,1,0,10,11", "the full demotion takes 11 of 12: bank 3 holds the pinned row");
    check(join(e.experts) == "0,1,3,4", "the pinned row is not named");
    check(e.freed_bytes == 704 * MiB, "768 - 64 MiB");
    check(e.met_target, "a full demotion is met whatever the ask");

    // a tier that is already roomy needs no banks; an ask of 0 needs no banks
    const Sel f = pick_banks(B, off, len, cold, droppable, 100 * MiB, 700 * MiB, false);
    check(f.banks.empty() && f.met_target, "700 MiB already free: no bank moves for a 100 MiB ask");
    const Sel g = pick_banks(B, off, len, cold, droppable, 0, 0, false);
    check(g.banks.empty() && g.freed_bytes == 0 && g.met_target, "no ask, no `all`: nothing moves (a repeat call)");

    // banks 2 and 6 are already handed back: they cannot free a second time, so the next coldest pay
    std::vector<Bank> half = B;
    half[2].resident = false;
    half[6].resident = false;
    const Sel h = pick_banks(half, off, len, cold, droppable, 100 * MiB, 0, false);
    check(join(h.banks) == "7,8", "an already-demoted bank is counted gone, not taken twice");
    check(h.freed_bytes == 128 * MiB && h.met_target, "still 128 MiB of new room");

    // 4. the machine as it stood when this was reported: an arena of 45 banks of 128 MiB, 2835 expert rows spread
    //    across every one of them, FNX_L2_DROP_HOST=2 (so no row has a host copy left to answer from), and 223 of
    //    those rows sharing a first-tier slot. The tier came with 1913 MiB free and the caller asked for 4500 MiB.
    //
    //    Two things went wrong there, and both live in this file's decisions:
    //      - every row was priced as "may not go" (the old row_lane() refused a missing host copy unless the file lane
    //        was open, and the file lane was off by default), so all 45 banks came back pinned and the pick was empty;
    //      - the caller handed pick_banks() the increment it still needed (2587 MiB) as `want_bytes` while also giving
    //        it the 1913 MiB the tier already had as headroom, so even an unblocked pick stopped after 674 MiB - six
    //        banks against a 21-bank ask - and called the shortfall met_target=false with a smile.
    const std::vector<Bank> machine = make_banks(5760 * MiB, 128 * MiB);
    check(machine.size() == 45, "5.625 GiB by 128 MiB: 45 banks");
    const size_t nrows = 2835;
    std::vector<size_t> moff(nrows), mlen(nrows);
    std::vector<double> mcold(nrows);
    for (size_t i = 0; i < nrows; ++i) {
        moff[i] = i * 2 * MiB + (i % 3);   // 2 MiB rows, staggered so some straddle a bank line
        mlen[i] = 2 * MiB;
        mcold[i] = (double) i;             // higher is colder; the hot list is stacked first
    }
    check(join(banks_of(machine, moff[0], mlen[0])) == "0", "the first row sits in bank 0");

    // what one of those rows answers once its bank goes back. DROP_HOST=2 means neither card has a copy, so:
    //   - with the file lane shut the row parks its whole 2 MiB in host RAM and stays exact (the old answer was: no);
    //   - with the file lane open the row goes clean to the original GGUF and parks nothing at all.
    const std::vector<char> no_host = {0, 0}, both_host = {1, 1}, half_host = {1, 0};
    const std::vector<size_t> slices = {1 * MiB, 1 * MiB};
    const std::vector<char> file_ok = {1, 1}, file_no = {1, 0};
    const RowAnswer parked = row_answer(no_host, slices, file_ok, false);
    check(parked.may_drop, "DROP_HOST=2 with the file lane shut may still go: the demote parks the bytes itself");
    check(parked.one_shot && !parked.clean, "no card has a copy: one D2H writes the whole arena row, and it is parked not clean");
    check(parked.park_bytes == 2 * MiB, "parking costs the host the row's 2 MiB");
    const RowAnswer clean = row_answer(no_host, slices, file_ok, true);
    check(clean.may_drop && clean.clean && clean.one_shot && clean.park_bytes == 0, "the L4 lane costs the host nothing");
    const RowAnswer shared = row_answer(half_host, slices, file_no, false);   // a row one card can still answer alone
    check(shared.may_drop && !shared.one_shot && !shared.clean && shared.park_bytes == 1 * MiB,
          "a row with one copy left parks only the half that has nowhere to answer, and its first-tier slot is untouched");
    check(!row_answer(std::vector<char>{1, 1}, slices, file_ok, true).clean, "a row host RAM already holds never needs the file");
    check(!row_answer(no_host, std::vector<size_t>{0, 1 * MiB}, file_ok, true).may_drop,
          "an unmeasurable slice may not go at all: it pins its banks rather than guess at them");
    const RowAnswer no_file = row_answer(no_host, slices, file_no, false);
    check(no_file.may_drop && !no_file.clean && no_file.park_bytes == 2 * MiB,
          "no copy and a file that cannot rebuild it: the row still goes, by paying for its own park");
    // run/20261223-104743: the tier priced 0 of its 2,934 resident rows clean and refused all 503 demotes, because
    // l2_banks.cu's file_geo() refused card 0 -- a two-card run's first slice starts at 0, and the guard there read
    // "ff0 <= 0" as "no slice at all". One card with no way back is the whole shape of that bug: the lane is open,
    // and the row still parks every byte of itself. The rule is expert_fill::slice_shape_ok() now, the one
    // row_geometry() has always used; l4_bank_fill_test's slice_shape_rule is its other half.
    const RowAnswer card_zero_refused = row_answer(no_host, slices, file_no, true);
    check(card_zero_refused.may_drop && !card_zero_refused.clean && card_zero_refused.park_bytes == 2 * MiB,
          "the lane open is not enough: one card whose file cannot rebuild it parks the whole row (the 0 clean run)");
    const RowAnswer card_one_refused = row_answer(no_host, slices, std::vector<char>{0, 1}, true);
    check(!card_one_refused.clean && card_one_refused.park_bytes == 2 * MiB,
          "and it is the same answer whichever card is the one the file refused");
    check(clean.clean && clean.park_bytes == 0, "both cards rebuildable: the row goes clean and parks nothing at all");
    check(!row_answer(std::vector<char>{}, slices, file_ok, true).may_drop, "an empty host table cannot be priced");
    check(!row_answer(no_host, std::vector<size_t>{1 * MiB}, file_ok, true).may_drop,
          "a host table that does not match the slices may not go");

    // the pick under the old answer (every row refused) and the new one (every row may go)
    const long long free_came = 1913, target_free = 4500;
    const std::vector<char> refused(nrows, 0);
    const Sel none = pick_banks(machine, moff, mlen, mcold, refused, (size_t) target_free * MiB, (size_t) free_came * MiB, false);
    check(none.banks.empty() && !none.met_target, "old answer: all 45 banks pinned by a row with no answer, so an empty pick");

    const std::vector<char> may(nrows, 1);   // every row has an answer after its bank goes
    const Sel got = pick_banks(machine, moff, mlen, mcold, may, (size_t) target_free * MiB, (size_t) free_came * MiB, false);
    check(!got.banks.empty(), "new answer: banks go, and the ask is reachable");
    check(got.freed_bytes >= (size_t) (target_free - free_came) * MiB,
          "the pick frees at least the increment the tier is short by (2587 MiB), not the headroom's worth of it");
    check(got.met_target, "4500 MiB free after the demote");
    check(got.freed_bytes < 45 * 128 * MiB, "a partial demote stops at the ask instead of emptying the tier");
    check(got.freed_bytes == got.banks.size() * 128 * MiB, "128 MiB of bank each, and the last one is not a partial");
    // 2 MiB rows in 128 MiB banks: about 21 banks pay for this ask, and the rows in them are all named
    check(got.banks.size() >= 21 && got.banks.size() <= 23, "21 banks of 128 MiB reach 2587 MiB");
    check(got.experts.size() >= 21 * 60, "the rows inside the handed-back banks all go with them");
    {
        // What keeps the card out of memory the card took back: every resident row crossing a handed-back bank has to
        // be named by the pick, so every one of them leaves the arena (at[] = -1) and off the decode map with it. A
        // row that straddles into a bank still mapped is fine - the named row is gone either way, the extra bank is
        // merely bytes nobody reads.
        std::vector<char> named(nrows, 0);
        for (int e : got.experts) named[(size_t) e] = 1;
        bool honest = true;
        for (int b : got.banks) {
            for (size_t e = 0; e < nrows; ++e) {
                if (!mlen[e] || named[e]) continue;
                for (int cb : banks_of(machine, moff[e], mlen[e]))
                    if (cb == b) honest = false;
            }
        }
        check(honest, "every row that crosses a handed-back bank is named, so none keeps a pointer into it");
    }
    // the promote: the banks come back resident, and the arena is whole again for the next ask
    {
        std::vector<Bank> down = machine;
        for (int b : got.banks) down[(size_t) b].resident = false;
        const Sel rest = pick_banks(down, moff, mlen, mcold, may, 0, 0, true);
        check(rest.freed_bytes == 5760 * MiB - got.freed_bytes, "what is still on the card is exactly what the demote left");
        std::vector<Bank> whole_again = machine;
        for (Bank& b : whole_again) b.resident = true;
        const Sel again = pick_banks(whole_again, moff, mlen, mcold, may, (size_t) target_free * MiB, (size_t) free_came * MiB, false);
        check(join(again.banks) == join(got.banks) && again.freed_bytes == got.freed_bytes,
              "after a promote the same ask decides the same banks: the tier round-trips");
    }
    // and the ask that the tier can already answer moves nothing, even on this crowded arena
    const Sel roomy = pick_banks(machine, moff, mlen, mcold, may, 3000 * MiB, 4600 * MiB, false);
    check(roomy.banks.empty() && roomy.met_target, "4600 MiB free already: a 4500 MiB target asks for no bank");

    // 5. the same demote seen from where the card either reads a weight or faults: the prefill row table, plus the
    //    two live re-lay policies that move arena rows on their own schedule. The first live run of FNX_L2_BANK_MIB
    //    lost both 2080 Ti at once to Xid 31 (FAULT_PDE, ACCESS_TYPE_VIRT_READ) one layer into the prefill after a
    //    demote, because the row table still pointed at the pinned copy the drop had already cudaFreeHost'ed.
    {
        const size_t row_mib = 2;                              // one arena row, both cards' slices together
        const size_t nlayer = 64;                              // NL
        const int cap = (int) (384 * MiB / (row_mib * MiB));   // FNX_PF_STAGE_MIB=384 -> rows one layer can stage
        check(cap == 192, "a 384 MiB stage holds 192 rows of this shape, and a layer is only ~44 rows");

        // the answer table itself, row by row. A run that never demoted, a stage that is full, and a row that still
        // owns a page-locked copy: reading it in place is exactly what that run has always done, and may still do.
        check(row_home(false, false, true, false, false, false) == RowHome::InPlace,
              "stage full but the card owns its pinned copy: in place, the way it always was");
        check(row_home(true, false, false, true, false, false) == RowHome::Slot,
              "a first-tier slot answers from the card, lease or no lease - and the lease never touches L1");
        check(row_home(false, true, false, true, false, false) == RowHome::Tier,
              "a row the tier holds is masked out of the card's jobs, so its entry is never read");
        check(row_home(false, false, false, true, false, true) == RowHome::Stage,
              "a row the lease parked crosses into the stage by copy engine instead of by pointer");
        check(row_home(false, false, false, true, false, false) == RowHome::None,
              "parked but no stage row left: refused, which is a message - not an Xid");
        check(row_home(false, false, false, false, false, false) == RowHome::None,
              "nothing readable at all is refused too, banks or no banks");
        check(!may_deref_gpu(RowHome::None), "the answer nobody can read is the one that must not reach a kernel");
        check(may_deref_gpu(RowHome::Slot) && may_deref_gpu(RowHome::Stage) && may_deref_gpu(RowHome::InPlace),
              "device bytes, a staged device copy and a mapped pinned copy are all readable");

        std::vector<char> slot(nrows, 0);   // 223 rows share a first-tier slot; they answer from the card either way
        for (size_t e = 0; e < 223 && e < nrows; ++e)
            if (e % 13 == 0) slot[(size_t) e] = 1;
        size_t slot_total = 0;
        for (size_t e = 0; e < nrows; ++e) slot_total += slot[e] ? 1 : 0;
        check(slot_total == 18, "the desk names 18 of its rows as first-tier duplicates");

        std::vector<char> named(nrows, 0);
        for (int e : got.experts) named[(size_t) e] = 1;   // the rows the partial demote handed back to L3

        // what the traders see: not one row left in the arena may cross a handed-back bank, or its at[] offset -
        // what relay_picks moves and what l2_dec's map resolves - would name bytes with no physical memory behind
        // them, inside an address range that stayed reserved on purpose for the decode CUDA Graphs.
        std::vector<char> demoted_bank(machine.size(), 0);
        for (int b : got.banks) demoted_bank[(size_t) b] = 1;
        bool seats_clear = true;
        for (size_t e = 0; e < nrows; ++e) {
            if (named[e]) continue;
            for (int cb : banks_of(machine, moff[e], mlen[e]))
                if (demoted_bank[(size_t) cb]) seats_clear = false;
        }
        check(seats_clear, "no row left in the arena crosses a handed-back bank, so neither trader can reach one");

        std::vector<Bank> down = machine;
        for (int b : got.banks) down[(size_t) b].resident = false;
        std::vector<Bank> gone = machine;
        for (Bank& b : gone) b.resident = false;
        check(dyn_may_trade(machine), "an untouched tier is the traders' own, exactly as before the knob existed");
        check(!dyn_may_trade(down), "one bank out: FNX_L2_DYN and FNX_L2_2Q must not re-lay anything");
        check(!dyn_may_trade(gone), "a full demote stops them the same way");
        for (Bank& b : down) b.resident = true;
        check(dyn_may_trade(down), "after the promote the tier is theirs again");

        // the pass's own plan, one layer at a time, exactly as prefill.cu builds it: DROP_HOST=2 means not one row
        // has a host copy of its own, so every row the lease parked has to be lifted and the stage is what says
        // whether that is possible. Returns (staged, refused); in_place must never appear at all.
        const auto plan_layer = [&](int stage_rows, const std::vector<char>& gone_rows, size_t lo, size_t hi) {
            int n_park = 0;
            for (size_t e = lo; e < hi; ++e)
                if (!slot[e] && gone_rows[e]) ++n_park;
            const int fit = 0;   // no row of this desk has a copy of its own to lift: nothing to reserve for them
            int k = 0, staged = 0, refused = 0;
            for (size_t e = lo; e < hi; ++e) {
                const bool has_slot = slot[e] != 0;
                const bool tier_takes = !has_slot && !gone_rows[e];
                const RowHome home = row_home(has_slot, tier_takes, /*host_copy=*/false, gone_rows[e] != 0,
                                              /*ram_room=*/k < fit, /*park_room=*/k < stage_rows);
                check(home != RowHome::InPlace, "a row with no copy of its own never answers in place again");
                if (home == RowHome::None) {
                    check(gone_rows[e] != 0 && !has_slot, "the rows refused are exactly the parked ones that did not fit");
                    ++refused;
                }
                if (home == RowHome::Stage) {
                    ++staged;
                    ++k;
                }
                check(home != RowHome::Tier || !gone_rows[e], "a row whose bank went is not the tier's to run");
            }
            check(n_park == 0 || staged > 0, "a layer with parked rows lifts at least one of them");
            return std::make_pair(staged, refused);
        };

        size_t staged_part = 0, refused_part = 0, park_part = 0;
        for (size_t l = 0; l < nlayer; ++l) {
            const size_t lo = l * nrows / nlayer, hi = (l + 1) * nrows / nlayer;
            for (size_t e = lo; e < hi; ++e)
                if (!slot[e] && named[e]) ++park_part;
            const std::pair<int, int> r = plan_layer(cap, named, lo, hi);
            staged_part += (size_t) r.first;
            refused_part += (size_t) r.second;
        }
        check(park_part == got.experts.size() - [&] { size_t s = 0; for (int e : got.experts) s += slot[(size_t) e] ? 1 : 0; return s; }(),
              "the rows a demote handed back are the parked rows plus the ones the card answers from its own slot");
        check(refused_part == 0, "a real 384 MiB stage lifts every parked row: this demote needs no refusal at all");
        check(staged_part == park_part, "and it lifts exactly those rows, not one row more");

        {
            // the same pass with a stage too small for what the lease took: the rows that do not fit are refused by
            // name, and not one of them is handed back the pointer the drop invalidated. The pick hands back the
            // COLDEST banks, so the parked rows pile into the last third of the arena and the early layers have
            // nothing to lift at all - a stage of N per layer lifts min(N, what that layer parked).
            const int squeeze = 8;
            size_t staged = 0, refused = 0, want = 0, capped = 0;
            for (size_t l = 0; l < nlayer; ++l) {
                const size_t lo = l * nrows / nlayer, hi = (l + 1) * nrows / nlayer;
                size_t park_here = 0;
                for (size_t e = lo; e < hi; ++e)
                    if (!slot[e] && named[e]) ++park_here;
                want += park_here < (size_t) squeeze ? park_here : (size_t) squeeze;
                if (park_here > (size_t) squeeze) ++capped;
                const std::pair<int, int> r = plan_layer(squeeze, named, lo, hi);
                staged += (size_t) r.first;
                refused += (size_t) r.second;
            }
            check(capped > 0, "the parked rows pile into the cold layers, so a stage of 8 really does bite");
            check(staged == want, "a stage of 8 lifts 8 per layer where 8 waited, and never one row further");
            check(refused == park_part - staged && refused > 0, "the rest are named and the request is refused");
        }

        {
            // and the full demote, which is the mode a draw on the whole card asks for: every row of every layer
            // comes up through the stage, so a tier with no bank left still answers the LLM.
            const std::vector<char> everything(nrows, 1);
            size_t staged = 0, refused = 0;
            for (size_t l = 0; l < nlayer; ++l) {
                const size_t lo = l * nrows / nlayer, hi = (l + 1) * nrows / nlayer;
                const std::pair<int, int> r = plan_layer(cap, everything, lo, hi);
                staged += (size_t) r.first;
                refused += (size_t) r.second;
            }
            check(refused == 0, "the full demote answers every row out of the stage: no bank, and no fault either");
            check(staged == nrows - slot_total, "every row that is not a first-tier slot came up; the slots stayed put");
        }
    }

    // 6. the ledger a hand-back leaves behind. promote(mode="empty") remaps a bank's memory on purpose WITHOUT
    //    writing anybody's weight into it - the seconds that bulk copy costs are the seconds the LLM waits - so the
    //    bank comes back as unclaimed bytes. For the points trader that changes one question into three, and every
    //    one of them is answered by this header alone, on the CPU, with no card: which bank is an offset in
    //    (bank_index_of), may anything touch these bytes right now (span_live), which seats are empty (free_seats),
    //    and when may the host block a parked row was held in go (park_is_stale). mask_unmapped() is the one edit
    //    that turns the first answer into a placement table a live policy may keep using while a borrower holds part
    //    of the card, which is the whole point of the 3-lane design.
    {
        const std::vector<Bank> A = make_banks(512 * MiB, 128 * MiB);
        check(A.size() == 4, "512 MiB by 128 MiB: 4 banks");
        check(bank_index_of(A, 0) == 0 && bank_index_of(A, 127 * MiB) == 0, "bank 0 holds 0 up to 128 MiB");
        check(bank_index_of(A, 128 * MiB) == 1, "a bank line belongs to the bank it starts");
        check(bank_index_of(A, 511 * MiB) == 3, "the last bank is still a bank");
        check(bank_index_of(A, 512 * MiB) == -1 && bank_index_of(A, 900 * MiB) == -1, "past the arena is no bank");
        check(bank_index_of(std::vector<Bank>{}, 0) == -1, "an arena cut into no banks has no bank id");

        check(!any_down(A), "an untouched arena is not down: every bank of every run that never demoted is mapped");
        std::vector<Bank> d2 = A;
        d2[2].resident = false;
        check(any_down(d2), "one bank out is already any_down()");

        check(span_live(A, 0, 512 * MiB), "all mapped: the whole arena may be touched");
        check(span_live(d2, 0, 128 * MiB) && span_live(d2, 384 * MiB, 8 * MiB), "the banks still mapped may be touched");
        check(!span_live(d2, 256 * MiB, 8 * MiB), "a seat inside the down bank may not be");
        check(!span_live(d2, 200 * MiB, 100 * MiB), "a row straddling out of a down bank may not be either");
        check(span_live(d2, 120 * MiB, 8 * MiB), "a row ending exactly on a bank line never enters the next bank");
        check(span_live(d2, 120 * MiB, 0), "zero bytes asks for nothing, lease or no lease");

        // a placement table over that arena. Two of the six entries sit inside the down bank: they must leave the
        // table as -1, which is the table's own "no seat", and the four on mapped bytes must keep their offsets
        // entry for entry - a trader that re-numbered the survivors would move a warm expert by accident.
        std::vector<long long> at(6, -1);
        at[0] = 1 * MiB;
        at[1] = 130 * MiB;
        at[2] = 260 * MiB;
        at[3] = 264 * MiB;
        at[4] = 400 * MiB;
        std::vector<long long> view;
        check(mask_unmapped(A, at.data(), at.size(), view) == 0,
              "an all-resident arena masks nothing: the run that never demoted reads the table it always read");
        check(mask_unmapped(d2, at.data(), at.size(), view) == 2, "exactly the two rows inside the down bank go");
        check(view.size() == at.size() && view[0] == at[0] && view[1] == at[1] && view[4] == at[4],
              "the rows on mapped bytes keep their seats, entry for entry");
        check(view[2] < 0 && view[3] < 0, "the masked rows answer no seat, victim and target alike");
        check(mask_unmapped(d2, nullptr, 6, view) == 0, "no table: nothing to mask");

        // the hand-back: bank 2's memory is mapped again and owns nobody, so it is one seat of 128 MiB.
        std::vector<Bank> back = d2;
        back[2].resident = true;
        std::vector<std::pair<size_t, size_t>> claims;
        for (int b = 0; b < 4; ++b)
            if (b != 2) claims.push_back({(size_t) b * 128 * MiB, 128 * MiB});
        const std::vector<FreeSeat> seats = free_seats(back, claims);
        check(seats.size() == 1 && seats[0].off == 256 * MiB && seats[0].bytes == 128 * MiB,
              "the hand-back leaves exactly one seat: the bank it remapped and did not refill");
        check(seat_fits(seats[0], 2 * MiB) && seat_fits(seats[0], 128 * MiB), "a 2 MiB row and a 128 MiB row both fit");
        check(!seat_fits(seats[0], 129 * MiB), "one MiB too many does not fit");
        check(!seat_fits(seats[0], 0), "a zero-length row fits nothing, so it never claims a seat by accident");
        check(!seat_is_claimed(claims, 256 * MiB, 2 * MiB), "the empty bank belongs to nobody yet");
        check(seat_is_claimed(claims, 130 * MiB, 2 * MiB), "the bytes a resident row owns are claimed");
        check(seat_is_claimed(claims, 255 * MiB, 2 * MiB), "a span that reaches into a claim counts as claimed");
        check(seat_is_claimed(claims, 256 * MiB, 0), "no bytes is owned by definition, so it cannot be handed out");
        const std::vector<FreeSeat> none_while_down = free_seats(d2, claims);
        check(none_while_down.empty(), "while the bank is out its memory is the card's: no seat to aim a fill at");
        check(free_seats(back, std::vector<std::pair<size_t, size_t>>{}).empty(),
              "with no claim recorded there is no evidence of an empty seat, so a fill never starts");

        {
            // claims that touch merge into one hole, and a claim that starts inside a bank cuts that bank's head off.
            const std::vector<std::pair<size_t, size_t>> part = {{0, 100 * MiB}, {100 * MiB, 40 * MiB}, {400 * MiB, 112 * MiB}};
            const std::vector<FreeSeat> s2 = free_seats(back, part);
            check(s2.size() == 3, "three holes: bank 1's tail, all of bank 2, bank 3's head");
            check(s2.size() == 3 && s2[0].off == 140 * MiB && s2[0].bytes == 116 * MiB,
                  "two claims that touch leave ONE seat (140..256 MiB), not one per claim");
            check(s2.size() == 3 && s2[1].off == 256 * MiB && s2[1].bytes == 128 * MiB, "an unclaimed bank is one whole seat");
            check(s2.size() == 3 && s2[2].off == 384 * MiB && s2[2].bytes == 16 * MiB,
                  "a claim starting mid-bank cuts that bank's head out of the pool");
        }

        // the host block's release rule, which is what keeps FNX_L2_DROP_HOST=2 from losing a weight: a parked row's
        // pageable copy goes only once its entry has a seat of its own. Until then rows_out() still counts the row,
        // and prefill's staging safety valve stays closed (Xid 31).
        check(park_is_stale(130 * MiB), "a re-lay gave the row its own seat: the parked copy is the last caller");
        check(park_is_stale(0), "offset 0 is a seat like any other");
        check(!park_is_stale(-1), "no seat yet: L3 still owns the row, and the valve stays shut");
    }

    std::printf("l2_bank_pick_test: %s (%d failures)\n", fails ? "FAILED" : "ok", fails);
    return fails ? 1 : 0;
}
