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

    std::printf("l2_bank_pick_test: %s (%d failures)\n", fails ? "FAILED" : "ok", fails);
    return fails ? 1 : 0;
}
