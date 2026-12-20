// The bank ledger of FNX_L2_BANK_CLASS (src/l2_bank_class.hpp) and the classed pick it feeds, on the CPU alone:
//   1. OFF parity - with cls == nullptr a random desk comes out of pick_banks() exactly as it did before a class
//      existed, banks, experts, freed bytes and met_target included. The reference below is an independent copy of
//      the comparator and walk that ran before this switch, so parity is proven against the old code, not against
//      the new one run twice;
//   2. ON dictionary - an empty seat leaves first, then the read-only externals, then a distilled pass's own pages,
//      then the prompt path's streamed slots, then the model's overflow rows, and its hot band only for a caller
//      that asked for the whole arena. A row with no other answer still outranks the whole dictionary;
//   3. through - external bytes that have streamed past leave before an empty seat, because those bytes are spent;
//   4. the per-lease foreign ceiling - an outsider that asks for more than its budget gets a narrower window and
//      the model's own rows still keep walking, rather than a refusal;
//   5. assign() - a bank a model row stands on carries the model's class whatever an outsider declared there;
//   6. the tenant ledger - who is holding banks right now, the three rules a tag has to pass, and the one line
//      a status carries, so a front end can tell a picture turn's banks from a distilled pass's.
// Exit 0 when all pass; each failure printed.
#include <algorithm>
#include <cstdio>
#include <limits>
#include <string>
#include <vector>

#include <cstdlib>

#include "../src/l2_bank_class.hpp"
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

// An independent copy of the pre-class pick: coldness descending, id ascending, the -inf bank refused, the ask a
// stopping point, and the walk's back stop on an unnamed row. Kept verbatim so a drift in the default path shows up
// as a failure here instead of as a behaviour change in a running engine.
static fnx::l2::banks::Sel pick_ref(const std::vector<fnx::l2::banks::Bank>& banks, const std::vector<size_t>& exp_off,
                                    const std::vector<size_t>& exp_bytes, const std::vector<double>& cold,
                                    const std::vector<char>& droppable, size_t want_bytes, size_t headroom_bytes, bool all) {
    using namespace fnx::l2::banks;
    Sel s;
    const size_t nexp = exp_off.size();
    const double never = -std::numeric_limits<double>::infinity();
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
    std::vector<int> order(banks.size());
    for (size_t i = 0; i < order.size(); ++i) order[i] = (int) i;
    std::stable_sort(order.begin(), order.end(), [&](int a, int b) {
        if (key[(size_t) a] != key[(size_t) b]) return key[(size_t) a] > key[(size_t) b];
        return a < b;
    });
    std::vector<char> taken(banks.size(), 0), gone(nexp, 0);
    for (int id : order) {
        const Bank& b = banks[(size_t) id];
        if (!b.resident) continue;
        if (key[(size_t) id] == never) continue;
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
    for (size_t i = 0; i < banks.size(); ++i)
        if (taken[i])
            for (int e : cross[i])
                if (!gone[e]) {
                    Sel cleared;
                    return cleared;
                }
    s.met_target = !want_bytes || headroom_bytes + s.freed_bytes >= want_bytes;
    return s;
}

int main() {
    using namespace fnx::l2::banks;
    namespace bankcls = fnx::l2::bankcls;
    constexpr size_t MiB = 1ull << 20;
    constexpr size_t BANK = 128 * MiB;

    // ---------------------------------------------------------------- 1. OFF: parity with the pre-class pick
    // A desk generator: 24 banks, a handful of rows dropped across them, some rows refusing to go, some banks
    // already handed back. Every ask, headroom and all-flag combination is compared against pick_ref().
    unsigned long long st = 0x9e3779b97f4a7c15ull;
    auto rnd = [&]() {
        st ^= st << 13;
        st ^= st >> 7;
        st ^= st << 17;
        return st;
    };
    int desks = 0, same = 0;
    for (int trial = 0; trial < 400; ++trial) {
        const std::vector<Bank> banks = make_banks(24 * BANK, BANK);
        const size_t nrow = 3 + (size_t) (rnd() % 9);
        std::vector<size_t> exp_off(nrow, 0), exp_bytes(nrow, 0);
        std::vector<double> cold(nrow, 0.0);
        std::vector<char> droppable(nrow, 0);
        for (size_t e = 0; e < nrow; ++e) {
            if (rnd() % 5 == 0) continue;   // not resident: its bytes went to L3 earlier
            const size_t first = (size_t) (rnd() % banks.size());
            const size_t start = first * BANK + (rnd() % (BANK / 2));
            const size_t bytes = (size_t) ((rnd() % (3 * BANK)) + 8);
            if (start + bytes > banks.size() * BANK) continue;
            exp_off[e] = start;
            exp_bytes[e] = bytes;
            cold[e] = (double) (long long) (rnd() % 4096) - 2048.0;
            droppable[e] = (char) (rnd() % 4 != 0);
        }
        std::vector<Bank> live = banks;
        for (Bank& b : live)
            if (rnd() % 7 == 0) b.resident = false;
        for (int guard = 0; guard < 6; ++guard) {
            const size_t want = (size_t) (rnd() % 9) * BANK;
            const size_t head = (size_t) (rnd() % 5) * BANK;
            for (int fl = 0; fl < 2; ++fl) {
                const bool all = fl != 0;
                const Sel got = pick_banks(live, exp_off, exp_bytes, cold, droppable, want, head, all);
                const Sel exp = pick_ref(live, exp_off, exp_bytes, cold, droppable, want, head, all);
                ++desks;
                const bool equal = got.banks == exp.banks && got.experts == exp.experts && got.freed_bytes == exp.freed_bytes &&
                                   got.met_target == exp.met_target;
                if (equal) ++same;
                if (!equal && fails < 6)
                    std::printf("  desk %d want %zu head %zu all %d: got [%s] want [%s]\n", trial, want / MiB, head / MiB, all,
                                join(got.banks).c_str(), join(exp.banks).c_str());
            }
        }
    }
    check(same == desks, "cls == nullptr answers exactly like the pre-class pick on every desk");
    check(desks >= 4000, "the parity sweep really swept");

    // ---------------------------------------------------------------- 2. ON: the dictionary order
    {
        // 12 banks, one droppable row each, so no bank is pinned and none is an empty seat by absence.
        // Coldness is set the OTHER way round from the classes, so a pick that follows the dictionary cannot be
        // following coldness by accident: bank 0 holds the coldest row and is the hot band, bank 11 the warmest.
        const std::vector<Bank> banks = make_banks(12 * BANK, BANK);
        std::vector<size_t> exp_off(banks.size(), 0), exp_bytes(banks.size(), 0);
        std::vector<double> cold(banks.size(), 0.0);
        std::vector<char> droppable(banks.size(), 1);
        for (size_t b = 0; b < banks.size(); ++b) {
            exp_off[b] = b * BANK + 4 * MiB;
            exp_bytes[b] = 64 * MiB;
            cold[b] = (double) (long long) (1000 - (long long) b * 100);
        }
        std::vector<unsigned char> cls(banks.size(), (unsigned char) bankcls::Free), through(banks.size(), 0);
        cls[0] = bankcls::L2Hot;
        cls[1] = bankcls::L2Cold;
        cls[2] = bankcls::L2Cold;
        cls[3] = bankcls::ColdStream;
        cls[4] = bankcls::DistillRw;
        cls[5] = bankcls::TeacherRo;
        cls[6] = bankcls::ImgCoreRo;
        cls[7] = bankcls::AudioCoreRo;
        cls[8] = bankcls::Free;
        cls[9] = bankcls::L2Cold;
        cls[10] = bankcls::L2Cold;
        cls[11] = bankcls::L2Cold;
        const Sel s = pick_banks(banks, exp_off, exp_bytes, cold, droppable, 0, 0, true, cls.data(), through.data(), -1);
        check(join(s.banks) == "8,7,6,5,4,3,11,10,9,2,1,0",
              "a classed full demote walks Free, the three read-only cores, the distilled pages, the streamed slots, "
              "then the model's overflow rows (highest bank id first) and its hot band last");
        check(s.freed_bytes == banks.size() * BANK, "a full demote still names every bank it frees");
        check(s.experts.size() == banks.size(), "and every row that goes with them");
    }

    // The hot band is not for an ordinary ask: with all off it stays put, and the overflow rows answer instead.
    {
        const std::vector<Bank> banks = make_banks(6 * BANK, BANK);
        std::vector<size_t> exp_off(banks.size(), 0), exp_bytes(banks.size(), 0);
        std::vector<double> cold(banks.size(), 0.0);
        std::vector<char> droppable(banks.size(), 1);
        for (size_t b = 0; b < banks.size(); ++b) {
            exp_off[b] = b * BANK + MiB;
            exp_bytes[b] = 16 * MiB;
            cold[b] = (double) (long long) b;   // bank 5 coldest by the old rule
        }
        std::vector<unsigned char> cls(banks.size(), (unsigned char) bankcls::L2Cold), through(banks.size(), 0);
        cls[5] = bankcls::L2Hot;   // the coldest bank by coldness, and the one band the next token reads
        const Sel part = pick_banks(banks, exp_off, exp_bytes, cold, droppable, 5 * BANK, 0, false, cls.data(), through.data(), -1);
        check(join(part.banks) == "4,3,2,1,0", "an ordinary ask takes four overflow banks and never the hot band");
        check(part.met_target, "and it still reports the ask met, because the hot band was never part of the room");
        const Sel whole = pick_banks(banks, exp_off, exp_bytes, cold, droppable, 6 * BANK, 0, true, cls.data(), through.data(), -1);
        check(join(whole.banks) == "4,3,2,1,0,5", "only a caller that asked for the arena is allowed the hot band");
    }

    // A row with no other answer pins its bank, and that outranks the whole dictionary.
    {
        const std::vector<Bank> banks = make_banks(4 * BANK, BANK);
        std::vector<size_t> exp_off(banks.size(), 0), exp_bytes(banks.size(), 0);
        std::vector<double> cold(banks.size(), 0.0);
        std::vector<char> droppable(banks.size(), 1);
        for (size_t b = 0; b < banks.size(); ++b) {
            exp_off[b] = b * BANK + MiB;
            exp_bytes[b] = 16 * MiB;
        }
        std::vector<unsigned char> cls(banks.size(), (unsigned char) bankcls::Free), through(banks.size(), 0);
        droppable[1] = 0;   // bank 1 is the emptiest-looking seat and the one row that cannot go
        const Sel s = pick_banks(banks, exp_off, exp_bytes, cold, droppable, 0, 0, true, cls.data(), through.data(), -1);
        check(join(s.banks) == "3,2,0", "the pinned bank is refused even when its class says it is first");
    }

    // ---------------------------------------------------------------- 3. through: spent external bytes go first
    {
        const std::vector<Bank> banks = make_banks(4 * BANK, BANK);
        std::vector<size_t> exp_off(banks.size(), 0), exp_bytes(banks.size(), 0);
        std::vector<double> cold(banks.size(), 0.0);
        std::vector<char> droppable(banks.size(), 1);
        for (size_t b = 0; b < banks.size(); ++b) {
            exp_off[b] = b * BANK + MiB;
            exp_bytes[b] = 16 * MiB;
        }
        std::vector<unsigned char> cls = {(unsigned char) bankcls::Free, (unsigned char) bankcls::L2Cold,
                                          (unsigned char) bankcls::TeacherRo, (unsigned char) bankcls::ImgCoreRo};
        std::vector<unsigned char> off = {0, 0, 0, 0};
        const Sel not_yet = pick_banks(banks, exp_off, exp_bytes, cold, droppable, 0, 0, true, cls.data(), off.data(), -1);
        check(join(not_yet.banks) == "0,3,2,1", "a teacher still being read leaves after an empty seat");
        std::vector<unsigned char> past = {0, 0, 1, 1};
        const Sel spent = pick_banks(banks, exp_off, exp_bytes, cold, droppable, 0, 0, true, cls.data(), past.data(), -1);
        check(join(spent.banks) == "3,2,0,1", "a teacher whose pass has streamed past leaves before an empty seat");
    }

    // ---------------------------------------------------------------- 4. the foreign ceiling, at its boundary
    {
        // 8 distilled banks and 4 of the model's own. A lease with a 4-bank ceiling gets the four highest distilled
        // banks and then keeps walking into the model's rows: a narrower window, not a refusal.
        const std::vector<Bank> banks = make_banks(12 * BANK, BANK);
        std::vector<size_t> exp_off(banks.size(), 0), exp_bytes(banks.size(), 0);
        std::vector<double> cold(banks.size(), 0.0);
        std::vector<char> droppable(banks.size(), 1);
        for (size_t b = 0; b < banks.size(); ++b) {
            exp_off[b] = b * BANK + MiB;
            exp_bytes[b] = 16 * MiB;
        }
        std::vector<unsigned char> cls(banks.size(), (unsigned char) bankcls::L2Cold), through(banks.size(), 0);
        for (size_t b = 0; b < 8; ++b) cls[b] = bankcls::DistillRw;
        const Sel four = pick_banks(banks, exp_off, exp_bytes, cold, droppable, 6 * BANK, 0, false, cls.data(), through.data(), 4);
        check(join(four.banks) == "7,6,5,4,11,10", "a four-bank ceiling takes four distilled banks and no fifth");
        size_t foreign = 0;
        for (int b : four.banks)
            if (bankcls::is_foreign(cls[(size_t) b])) ++foreign;
        check(foreign == 4, "the ceiling holds exactly at four, never over");
        check(four.met_target, "and the ask is answered out of the model's own room");
        const Sel open = pick_banks(banks, exp_off, exp_bytes, cold, droppable, 6 * BANK, 0, false, cls.data(), through.data(), -1);
        check(join(open.banks) == "7,6,5,4,3,2", "no ceiling means the dictionary alone decides");
        const Sel none = pick_banks(banks, exp_off, exp_bytes, cold, droppable, 6 * BANK, 0, false, cls.data(), through.data(), 0);
        check(join(none.banks) == "11,10,9,8", "a zero ceiling leaves an outsider the model's rows only, and falls short");
        check(!none.met_target, "and says so, rather than pretending the ask was answered");
        // an empty seat is not foreign: ceiling 0 must not block it
        std::vector<unsigned char> seats(banks.size(), (unsigned char) bankcls::Free);
        for (size_t b = 0; b < 4; ++b) seats[b] = bankcls::L2Cold;
        const Sel freeb = pick_banks(banks, exp_off, exp_bytes, cold, droppable, 6 * BANK, 0, false, seats.data(), through.data(), 0);
        check(join(freeb.banks) == "11,10,9,8,7,6", "empty seats are everyone's room, so a zero ceiling does not stop them");
    }

    // ---------------------------------------------------------------- 5. assign()
    {
        std::vector<unsigned char> crossed = {1, 1, 0, 0, 0, 0};
        std::vector<unsigned char> declared = {(unsigned char) bankcls::ImgCoreRo, (unsigned char) bankcls::DistillRw,
                                               (unsigned char) bankcls::TeacherRo, (unsigned char) bankcls::Free,
                                               (unsigned char) 200, (unsigned char) bankcls::AudioCoreRo};
        unsigned char cls[6] = {9, 9, 9, 9, 9, 9};
        bankcls::assign(cls, 6, crossed.data(), declared.data(), 1);
        check(cls[0] == bankcls::L2Hot && cls[1] == bankcls::L2Cold,
              "a bank a model row stands on keeps the model's class, even where an outsider declared itself");
        check(cls[2] == bankcls::TeacherRo, "a bank no model row stands on leaves as its outsider's class");
        check(cls[3] == bankcls::Free, "a declared FREE is an empty seat, nothing more");
        check(cls[4] == bankcls::Free, "a class outside the dictionary is an empty seat, the safe side");
        check(cls[5] == bankcls::AudioCoreRo, "an undeclared bank past the reservation is an empty seat");
        // hot_banks beyond the arena, and a reservation of nothing
        bankcls::assign(cls, 6, crossed.data(), nullptr, 99);
        check(cls[0] == bankcls::L2Hot && cls[1] == bankcls::L2Hot && cls[2] == bankcls::Free,
              "a reservation wider than the arena still holds, and an unoccupied bank stays a seat");
        bankcls::assign(cls, 6, crossed.data(), nullptr, 0);
        check(cls[0] == bankcls::L2Cold && cls[1] == bankcls::L2Cold, "no reservation: every occupied bank is overflow");
        bankcls::assign(cls, 6, nullptr, nullptr, 0);
        check(cls[0] == bankcls::Free, "no crossing row named at all: every bank is an empty seat");
    }

    // ---------------------------------------------------------------- 6. the dictionary itself
    check(bankcls::evict_rank(bankcls::Free) < bankcls::evict_rank(bankcls::TeacherRo), "an empty seat leaves first");
    check(bankcls::evict_rank(bankcls::TeacherRo) == bankcls::evict_rank(bankcls::ImgCoreRo) &&
              bankcls::evict_rank(bankcls::ImgCoreRo) == bankcls::evict_rank(bankcls::AudioCoreRo),
          "the three read-only cores leave on one step");
    check(bankcls::evict_rank(bankcls::DistillRw) < bankcls::evict_rank(bankcls::ColdStream) &&
              bankcls::evict_rank(bankcls::ColdStream) < bankcls::evict_rank(bankcls::L2Cold) &&
              bankcls::evict_rank(bankcls::L2Cold) < bankcls::evict_rank(bankcls::L2Hot),
          "distilled pages, then streamed slots, then overflow rows, then the hot band");
    check(bankcls::evict_rank((unsigned char) 200) == bankcls::evict_rank(bankcls::L2Cold),
          "a class nobody knows prices as the model's own overflow");
    check(bankcls::is_foreign(bankcls::TeacherRo) && bankcls::is_foreign(bankcls::ImgCoreRo) &&
              bankcls::is_foreign(bankcls::AudioCoreRo) && bankcls::is_foreign(bankcls::DistillRw),
          "the borrowers are the three cores and the distilled pass");
    check(!bankcls::is_foreign(bankcls::Free) && !bankcls::is_foreign(bankcls::ColdStream) &&
              !bankcls::is_foreign(bankcls::L2Cold) && !bankcls::is_foreign(bankcls::L2Hot),
          "the tier's own bytes are not a borrower, so no ceiling limits them");
    check(bankcls::through_gate(bankcls::L2Cold, true) == bankcls::through_gate(bankcls::L2Cold, false),
          "the model's own rows get no head start from a streamed past");
    for (unsigned char c = 0; c < bankcls::Count; ++c) {
        check(bankcls::known(c), "every declared class is known");
        unsigned char back = 9;
        const bool read = bankcls::kind_from_name(bankcls::name_of(c), back);
        if (c == bankcls::Free) check(!read && back == 9, "FREE is not something a caller may declare");
        else check(read && back == c, "a class name reads back to its number");
    }
    unsigned char junk = 7;
    check(!bankcls::kind_from_name("L2_COLDX", junk) && !bankcls::kind_from_name("", junk), "a name off the list is refused");

    // ---------------------------------------------------------------- 7. the knobs, every one off by default
    const char* names[] = {"FNX_L2_BANK_CLASS", "FNX_L2_BANK_HOT_MIB", "FNX_L2_WINDOW_BANKS", "FNX_L2_FOREIGN_MAX_BANKS"};
    for (const char* n : names) unsetenv(n);
    check(!bankcls::class_on(), "a class-off run needs no environment at all");
    check(bankcls::hot_mib() == 0, "no hot reservation by default, so an order change is only empty seats and a ceiling");
    check(bankcls::window_banks() == 2, "one window is two banks");
    check(bankcls::foreign_max_banks() == 4, "an outsider may hold four banks");
    setenv("FNX_L2_BANK_CLASS", "not a number", 1);
    setenv("FNX_L2_BANK_HOT_MIB", "-7", 1);
    setenv("FNX_L2_WINDOW_BANKS", "0", 1);
    setenv("FNX_L2_FOREIGN_MAX_BANKS", "-3", 1);
    check(!bankcls::class_on(), "a garbage class knob reads as off rather than stopping a server");
    check(bankcls::hot_mib() == 0, "a negative reservation is no reservation");
    check(bankcls::window_banks() == 1, "a window of zero still maps one bank");
    check(bankcls::foreign_max_banks() == 0, "a negative ceiling is no banks for an outsider");
    setenv("FNX_L2_BANK_CLASS", "1", 1);
    setenv("FNX_L2_WINDOW_BANKS", "9999", 1);
    check(bankcls::class_on(), "the switch turns on");
    check(bankcls::window_banks() == 64, "and a wild window is clamped, not believed");
    for (const char* n : names) unsetenv(n);

    // ---------------------------------------------------------------- 8. the tally a status line carries
    // The row assign() produced, counted: what GET /v1/l2/status answers when FNX_L2_BANK_CLASS is on. The string is
    // proven here rather than on a card because the status line is one key per whitespace token
    // (terminal/serve/server.py's _l2_parse), so a space inside the breakdown would split a figure in half.
    {
        const size_t n = 42;
        std::vector<unsigned char> crossed(n, 0), declared(n, 0), cls(n, 0);
        for (size_t b = 0; b < 30; ++b) crossed[b] = 1;    // the model's rows, the youngest 20 of them the hot band
        declared[30] = (unsigned char) bankcls::TeacherRo;   // one teacher window out on the arena
        declared[31] = (unsigned char) bankcls::DistillRw;   // and one distilled pass's own pages
        bankcls::assign(cls.data(), n, crossed.data(), declared.data(), 20);
        bankcls::Tally t;
        check(t.empty(), "a fresh tally has counted nothing");
        t.count_of(cls.data(), n);
        check(t.of(bankcls::L2Hot) == 20 && t.of(bankcls::L2Cold) == 10,
              "the model's two bands count exactly as assign() laid them");
        check(t.of(bankcls::TeacherRo) == 1 && t.of(bankcls::DistillRw) == 1,
              "a declared bank counts in its own class");
        check(t.of(bankcls::Free) == 10, "the banks nobody stands on are the empty seats");
        check(!t.empty(), "a tally with banks in it is not empty");
        const std::string breakdown = t.line();
        check(breakdown == "FREE:10,TEACHER_RO:1,DISTILL_RW:1,L2_COLD:10,L2_HOT:20",
              "the breakdown is this one value: " + breakdown);
        check(breakdown.find(' ') == std::string::npos && breakdown.find('=') == std::string::npos,
              "and it holds no space and no '=', so one status token carries it whole");
        t.reset();
        check(t.empty() && t.line().empty(), "reset leaves nothing behind, not even a comma");
        // what the desk refuses to guess: a byte outside the dictionary is counted nowhere, rather than read as
        // L2_COLD the way a pick's comparator does - a status figure has to be one an operator can add up.
        const unsigned char odd[] = {(unsigned char) 200, (unsigned char) 201, bankcls::Free};
        bankcls::Tally u;
        u.count_of(odd, sizeof(odd) / sizeof(odd[0]));
        check(u.of(bankcls::Free) == 1 && u.of((unsigned char) 200) == 0 && u.line() == "FREE:1",
              "an out-of-range class byte is not guessed into a class");
        bankcls::Tally v;
        v.count_of(nullptr, 12);
        v.add((unsigned char) 99);
        check(v.empty() && v.of(bankcls::L2Cold) == 0, "a class row that is not there counts as nothing");
    }

    // ---------------------------------------------------------------- 9. who is holding the banks
    // The class row says what kind of byte is on a bank; the tenant ledger says whose. It goes out on the status
    // line as one value ("img_core:6,clip:2"), so both of its rules - a name the line can carry, and a count that
    // comes back when the banks do - are proven here rather than on a card.
    {
        check(!bankcls::usable_name(""), "an empty tag names nobody");
        check(bankcls::usable_name("img_core") && bankcls::usable_name("cli-core"),
              "a worker's word and a manifest's leaf are both names");
        check(!bankcls::usable_name("img core"), "a space would cut the status value in half");
        check(!bankcls::usable_name("img:core") && !bankcls::usable_name("img,core"),
              "neither separator may appear inside a name");
        check(!bankcls::usable_name(std::string("img\x01")), "a byte the terminal cannot print is not a name");
        check(!bankcls::usable_name("\xe3\x83\xa1"), "and neither is a byte that is not ASCII at all");
        check(bankcls::usable_name(std::string(bankcls::kMaxName, 'x')), "the longest allowed tag is a tag");
        check(!bankcls::usable_name(std::string(bankcls::kMaxName + 1, 'x')), "one character more is not");

        bankcls::Tenants t;
        check(t.empty() && t.line().empty() && t.total() == 0, "a tier with no borrower says nothing");
        check(t.add("img_core", 6) && t.add("clip", 2), "two workers name themselves");
        check(t.add("img_core", 4), "the same worker asking twice is one column, not two");
        check(t.of("img_core") == 10 && t.of("clip") == 2 && t.of("audio") == 0, "the counts land where the names are");
        check(t.total() == 12, "and the total adds up the way an operator can check it");
        const std::string held = t.line();
        check(held == "img_core:10,clip:2", "first-seen order, one value: " + held);
        check(held.find(' ') == std::string::npos && held.find('=') == std::string::npos,
              "so one status token carries the whole ledger");
        check(t.add("audio_core", 0), "an ask of no banks borrows nothing, so it is not a refusal");
        check(t.line() == held && t.n == 2, "and it leaves the ledger exactly as it was");

        // the ceiling, refused rather than folded: a ninth worker's banks must not disappear into a name it did not
        // choose, because the line is how the operator finds out who to ask for them back.
        check(t.add("a1", 1) && t.add("a2", 1) && t.add("a3", 1) && t.add("a4", 1) && t.add("a5", 1) &&
              t.add("a6", 1), "the ledger fills to its promise");
        check(t.n == bankcls::kMaxTenants, "and no further");
        const std::string full = t.line();
        check(!t.add("ninth", 3), "a ninth borrower is refused");
        check(t.line() == full && t.of("ninth") == 0, "and the refusal changes nothing at all");

        // handing room back: an unknown name is a no-op, more than borrowed clamps, and the last bank closes the
        // column without disturbing the order of the ones that stay.
        check(!t.give_back("whoever", 4), "a promote that names nobody's ledger answers false");
        check(t.give_back("clip", 9), "more back than borrowed is a bookkeeping slip, not a lost weight");
        check(t.of("clip") == 0 && t.index_of("clip") < 0, "so the column closes when its last bank comes home");
        check(t.give_back("img_core", 4), "and a worker that brings part of it back keeps its column");
        check(t.of("img_core") == 6, "with only what it still holds in it");
        check(t.line() == "img_core:6,a1:1,a2:1,a3:1,a4:1,a5:1,a6:1",
              "the order of the rest does not move: " + t.line());
        for (const char* who : {"img_core", "a1", "a2", "a3", "a4", "a5", "a6"}) t.give_back(who, 64);
        check(t.empty() && t.line().empty(), "an arena that is whole again names no borrower");
        t.reset();
        check(t.empty() && t.of("img_core") == 0, "and a fresh arena has lent nothing to anybody");
    }

    std::printf("l2_bank_class_test: %s (%d failures)\n", fails ? "FAILED" : "ok", fails);
    return fails ? 1 : 0;
}
