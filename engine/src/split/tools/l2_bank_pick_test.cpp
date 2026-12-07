// The tier's bank pick for a forced L2 -> L3 demotion (src/l2_bank_pick.hpp), on the CPU alone:
//   1. make_banks() cuts the arena into fixed banks (a short last one) and says "one allocation" when either size is missing;
//   2. banks_of() answers which banks a row crosses, and only the ones it really touches;
//   3. pick_banks() hands back the COLDEST banks first and stops at the ask: an ask of 0 takes nothing, headroom it can
//      already cover takes nothing, and a row this call will not drop pins its banks (a partial demotion never pays for
//      a warm expert it did not need, and nothing is ever lost - every row that goes is named).
// Exit 0 when all pass; each failure printed.
#include <cstdio>
#include <string>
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

    std::printf("l2_bank_pick_test: %s (%d failures)\n", fails ? "FAILED" : "ok", fails);
    return fails ? 1 : 0;
}
