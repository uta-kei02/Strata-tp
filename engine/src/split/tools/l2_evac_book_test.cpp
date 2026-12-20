// The evacuation book of FNX_L2_BOOK (src/l2_evac_book.hpp), on the CPU alone:
//   1. the three homes - L3_CHUNK, PARK_BLOCK and GGUF_SPAN each round-trip every field a restore needs (the address,
//      the span inside it, the arena bytes, the bank hint and the lease generation), and each names itself the way a
//      status line prints it;
//   2. the state machine - absent -> building -> ready, one builder per row, a building line invisible to a reader,
//      and an abort that hands the row back;
//   3. generations - an older lease cannot rewrite a newer line, a newer lease takes over an older one, and a lease
//      only wipes the line it wrote;
//   4. refusals - a row outside the arena, a home off the three, a line another writer holds; each counted why;
//   5. plan_burst - cheapest home first (RAM, this lease's block, then the file), the caller's own order kept inside
//      a home, and the same-lease caps as boundaries: exact fit taken, one byte over skipped (not trimmed), a row
//      that does not fit skipped so a smaller one behind it still gets in;
//   6. a landing clears the line, and a reshaped arena forgets everything;
//   7. races - eight writers on distinct rows, eight writers claiming one row, and a reader looking over a writer's
//      shoulder never seeing half an answer;
//   8. the knobs, every one off by default.
// Exit 0 when all pass; each failure printed.
#include <atomic>
#include <cstdio>
#include <string>
#include <thread>
#include <vector>

#include <cstdlib>

#include "../src/l2_evac_book.hpp"

static int fails = 0;
static void check(bool ok, const std::string& m) {
    if (!ok) {
        std::printf("FAIL: %s\n", m.c_str());
        ++fails;
    }
}

using namespace fnx::l2;
using evac::Book;
using evac::Count;
using evac::Entry;
using evac::Home;

// Distinct host addresses, so a round-trip that mixed two rows' lines cannot pass by accident.
static const void* mark(int n) { return (const void*) ((size_t) 0x1000 + (size_t) n * 0x40); }

int main() {
    // ---------------------------------------------------------------- 1. the three homes carry everything back
    {
        Book bk;
        bk.reset_rows(16);
        check(bk.rows() == 16, "the book is shaped for the arena it is told about");

        struct Case {
            int row;
            Home home;
            unsigned long long off, bytes;
            int bank;
            const char* text;
        } cases[] = {
            {4, Home::L3Chunk, 1024, 4096, 7, "L3_CHUNK"},
            {9, Home::ParkBlock, 0, 2048, 2, "PARK_BLOCK"},
            {1, Home::GgufSpan, 0, 8192, 3, "GGUF_SPAN"},
        };
        for (const Case& c : cases) {
            const bool wrote = bk.note(c.row, 1, c.home, c.off, c.bytes, mark(c.row), c.bank);
            check(wrote, "a demote may write down a real home");
            Entry e;
            if (!bk.get(c.row, e)) {
                check(false, "the line a demote wrote is readable");
                continue;
            }
            check(e.home == c.home, "the home comes back as written");
            check(e.off == c.off && e.bytes == c.bytes, "the span comes back as written");
            check(e.src == mark(c.row), "the host bytes come back as written");
            check(e.bank == c.bank, "the bank hint comes back as written");
            check(e.gen == 1, "the lease generation comes back as written");
            check(bk.home_of(c.row) == c.home, "a caller that only wants the home gets it");
            check(std::string(evac::name_of(c.home)) == c.text, "each home prints the name the status line uses");
        }
        check(evac::known(Home::L3Chunk) && evac::known(Home::ParkBlock) && evac::known(Home::GgufSpan),
              "the three homes are all known");
        check(!evac::known(Home::None) && !evac::known((Home) 9), "anything off the three reads as no answer");
        check(evac::burst_rank(Home::L3Chunk) < evac::burst_rank(Home::ParkBlock) &&
                  evac::burst_rank(Home::ParkBlock) < evac::burst_rank(Home::GgufSpan),
              "the burst order is RAM, then the block this lease malloced, then the file");
        check(evac::burst_rank(Home::None) > evac::burst_rank(Home::GgufSpan), "a row the book never named comes last");
    }

    // ---------------------------------------------------------------- 2. absent -> building -> ready
    {
        Book bk;
        bk.reset_rows(8);
        Entry e;
        check(!bk.get(3, e) && bk.home_of(3) == Home::None, "an unwritten row answers nothing");

        check(bk.claim(3), "a writer may take an absent row");
        check(!bk.claim(3), "a second writer for the same row is refused: one row, one builder");
        check(!bk.get(3, e), "a building line is not readable, so no reader ever sees a half answer");
        bk.stage(3, 1, Home::ParkBlock, 64, 256, mark(3), 1);
        check(!bk.get(3, e), "staging alone still shows nothing");
        bk.publish(3);
        check(bk.get(3, e) && e.home == Home::ParkBlock && e.bytes == 256, "publishing makes the whole line visible");

        bk.abort(3);
        check(!bk.get(3, e), "an abort takes the line away again");
        check(bk.claim(3), "and hands the row back to a writer");
        bk.abort(3);
    }

    // ---------------------------------------------------------------- 3. generations, oldest refused
    {
        Book bk;
        bk.reset_rows(8);
        check(bk.note(2, 5, Home::L3Chunk, 0, 100, mark(2), 0), "a lease writes its line");
        const unsigned long long before_stale = bk.refusals().stale;
        check(!bk.note(2, 5, Home::GgufSpan, 0, 7, nullptr, 1), "the same lease does not rewrite its own line");
        check(bk.refusals().stale == before_stale + 1, "and that refusal is counted as stale");
        check(!bk.note(2, 4, Home::GgufSpan, 0, 7, nullptr, 1), "an older lease is refused too");
        Entry e;
        check(bk.get(2, e) && e.home == Home::L3Chunk && e.gen == 5, "the refused notes left the line alone");
        check(bk.note(2, 6, Home::GgufSpan, 0, 7, nullptr, 1), "a newer lease takes the row over");
        check(bk.get(2, e) && e.home == Home::GgufSpan && e.gen == 6 && e.src == nullptr,
              "and its answer is the one now on the line");

        check(!bk.clear_gen(2, 7), "a lease cannot wipe a line it did not write");
        check(bk.get(2, e), "which left the newer line in place");
        check(bk.clear_gen(2, 6), "a lease does wipe its own line");
        check(!bk.get(2, e), "and then the row answers nothing");
    }

    // ---------------------------------------------------------------- 4. refusals, each counted why
    {
        Book bk;
        bk.reset_rows(8);
        const evac::Book::Why zero;
        check(bk.refusals().range == zero.range && bk.refusals().home == zero.home, "a fresh book has refused nothing");
        check(!bk.note(-1, 1, Home::L3Chunk, 0, 8, mark(1), 0), "a row below the arena is refused");
        check(!bk.note(8, 1, Home::L3Chunk, 0, 8, mark(1), 0), "a row past the arena is refused");
        check(bk.refusals().range == 2, "and both count as out of range");
        check(!bk.note(1, 1, Home::None, 0, 8, mark(1), 0), "no home is not an answer");
        check(!bk.note(1, 1, (Home) 9, 0, 8, mark(1), 0), "nor is a home off the three");
        check(bk.refusals().home == 2, "and both count as an unknown home");
        check(!bk.get(1, *(new Entry)), "the refused notes left row 1 unnamed");

        check(bk.claim(4), "one writer holds row 4");
        check(!bk.note(4, 1, Home::L3Chunk, 0, 8, mark(4), 0), "a second writer is refused while the line is building");
        check(bk.refusals().building == 1, "and that counts as a building refusal");
        bk.abort(4);
        check(bk.note(4, 1, Home::L3Chunk, 0, 8, mark(4), 0), "once it lets go the note lands");

        bk.reset_rows(4);
        check(bk.rows() == 4, "a reshaped arena is the new size");
        Entry e;
        check(!bk.get(5, e) && !bk.get(1, e), "and a reshaped arena remembers nothing");
        check(bk.claim(3), "the smaller arena still has its last row");
        check(!bk.claim(4), "and not one past it");
        bk.abort(3);
        bk.reset_rows(0);
        check(bk.rows() == 0 && !bk.claim(0) && !bk.get(0, e), "an arena of none has no lines at all");
    }

    // ---------------------------------------------------------------- 5. counts, per home
    {
        Book bk;
        bk.reset_rows(16);
        bk.note(4, 1, Home::L3Chunk, 1024, 4096, mark(4), 7);
        bk.note(9, 1, Home::ParkBlock, 0, 2048, mark(9), 2);
        bk.note(1, 1, Home::GgufSpan, 0, 8192, nullptr, 3);
        bk.note(12, 1, Home::L3Chunk, 64, 512, mark(12), 0);
        bk.note(6, 1, Home::ParkBlock, 128, 1024, mark(6), 11);
        const Count c = bk.counts();
        check(c.l3 == 2 && c.park == 2 && c.gguf == 1 && c.total() == 5, "the sweep counts each home apart");
        check(c.bytes == 4096 + 2048 + 8192 + 512 + 1024, "and the bytes of every line it read");
        check(c.none == 0, "an unwritten row is not an unnamed answer");
    }

    // ---------------------------------------------------------------- 6. the burst plan and its caps
    {
        Book bk;
        bk.reset_rows(16);
        bk.note(4, 1, Home::L3Chunk, 1024, 4096, mark(4), 7);
        bk.note(9, 1, Home::ParkBlock, 0, 2048, mark(9), 2);
        bk.note(1, 1, Home::GgufSpan, 0, 8192, nullptr, 3);
        bk.note(12, 1, Home::L3Chunk, 64, 512, mark(12), 0);
        bk.note(6, 1, Home::ParkBlock, 128, 1024, mark(6), 11);

        const int ask[] = {4, 9, 1, 12, 6, 7, -1, 16};
        Count c;
        int out[8] = {-1, -1, -1, -1, -1, -1, -1, -1};
        const int n = bk.plan_burst(ask, sizeof(ask) / sizeof(ask[0]), 64, 0, out, &c);
        check(n == 5, "the plan names the five rows the book knows and leaves the rest");
        check(out[0] == 4 && out[1] == 12 && out[2] == 9 && out[3] == 6 && out[4] == 1,
              "cheapest home first, and the caller's own order inside a home");
        check(c.l3 == 2 && c.park == 2 && c.gguf == 1 && c.bytes == 4096 + 512 + 2048 + 1024 + 8192,
              "and the count matches what it named");

        // the same ask, no output wanted: counting must not change the answer
        Count c2;
        const int n2 = bk.plan_burst(ask, sizeof(ask) / sizeof(ask[0]), 64, 0, nullptr, &c2);
        check(n2 == n && c2.l3 == c.l3 && c2.park == c.park && c2.gguf == c.gguf && c2.bytes == c.bytes,
              "a plan that only counts comes out the same");

        // rows cap: the first three of the burst order, and nothing past them
        int three[3] = {-1, -1, -1};
        Count c3;
        check(bk.plan_burst(ask, sizeof(ask) / sizeof(ask[0]), 3, 0, three, &c3) == 3, "a row cap is a cap");
        check(three[0] == 4 && three[1] == 12 && three[2] == 9, "and it cuts at the end of the burst order");
        check(c3.l3 == 2 && c3.park == 1 && c3.gguf == 0, "counting only what it actually took");

        // bytes cap, exact fit: 512 + 4096 = 4608 is the cap itself, so both rows go
        const int fit[] = {12, 4};
        int got[2] = {-1, -1};
        Count cf;
        check(bk.plan_burst(fit, 2, 64, 512 + 4096, got, &cf) == 2, "a plan that fits the cap exactly takes both rows");
        check(got[0] == 12 && got[1] == 4 && cf.bytes == 512 + 4096, "to the byte, not one byte short");

        // one byte over is a skip, not a trim: and a smaller row behind the skipped one still gets in
        int one[2] = {-1, -1};
        Count co;
        check(bk.plan_burst(fit, 2, 64, 512 + 4096 - 1, one, &co) == 1, "one byte over the cap is not taken");
        check(one[0] == 12 && one[1] == -1 && co.bytes == 512, "the over-large row is skipped whole");
        const int behind[] = {4, 12};
        int reb[2] = {-1, -1};
        Count cr;
        check(bk.plan_burst(behind, 2, 64, 512, reb, &cr) == 1, "a row that does not fit is skipped, not queued");
        check(reb[0] == 12, "and the smaller row behind it is the one that goes");

        // a cap of zero bytes takes nothing, and an empty ask is not an error
        Count cz;
        check(bk.plan_burst(ask, 5, 64, 0, nullptr, nullptr) != 0, "a zero byte cap means no byte cap at all");
        check(bk.plan_burst(nullptr, 0, 64, 0, nullptr, &cz) == 0 && cz.total() == 0, "an empty ask plans nothing");

        // a row back on the card is out of the plan
        bk.clear(12);
        int after[8] = {-1, -1, -1, -1, -1, -1, -1, -1};
        Count ca;
        const int na = bk.plan_burst(ask, sizeof(ask) / sizeof(ask[0]), 64, 0, after, &ca);
        check(na == 4 && ca.l3 == 1 && ca.park == 2 && ca.gguf == 1, "a landed row is no longer an evacuation to warm");
        check(after[0] == 4 && after[1] == 9 && after[2] == 6 && after[3] == 1, "and the order closes the gap");
    }

    // ---------------------------------------------------------------- 7. races: eight writers, one reader
    {
        Book bk;
        bk.reset_rows(64);
        std::vector<std::thread> th;
        std::atomic<int> landed{0};
        for (int t = 0; t < 8; ++t) {
            th.emplace_back([&, t] {
                if (bk.note(t, 1, Home::L3Chunk, 0, 64 + (unsigned) t, mark(t), t)) ++landed;
            });
        }
        for (std::thread& x : th) x.join();
        check(landed == 8, "eight writers on eight different rows all get their line in");
        int ok_rows = 0;
        for (int t = 0; t < 8; ++t) {
            Entry e;
            if (bk.get(t, e) && e.home == Home::L3Chunk && e.bytes == 64 + (unsigned) t && e.src == mark(t)) ++ok_rows;
        }
        check(ok_rows == 8, "and no line was lost or mixed with another row's");

        Book one;
        one.reset_rows(4);
        std::vector<std::thread> cl;
        std::atomic<int> wins{0};
        for (int t = 0; t < 8; ++t) {
            cl.emplace_back([&] {
                if (one.claim(2)) ++wins;
            });
        }
        for (std::thread& x : cl) x.join();
        check(wins == 1, "eight writers claiming one row: exactly one of them is the builder");

        // A reader that is not the lease, looking over a writer rewriting the same row 2000 times. The contract is
        // that it either sees nothing or sees one whole home - never a number that is not a home.
        Book live;
        live.reset_rows(8);
        std::atomic<bool> stop{false};
        std::atomic<int> junk{0}, seen{0};
        std::thread reader([&] {
            Entry e;
            while (!stop.load(std::memory_order_relaxed)) {
                if (live.get(3, e)) {
                    ++seen;
                    if (!evac::known(e.home) || e.bytes != 4096) ++junk;
                }
            }
        });
        for (int i = 0; i < 2000; ++i) {
            const Home flip = (i & 1) ? Home::ParkBlock : Home::L3Chunk;
            live.note(3, (unsigned long long) (i + 1), flip, 0, 4096, mark(i), i & 3);
        }
        stop.store(true, std::memory_order_relaxed);
        reader.join();
        check(junk == 0, "a reader never sees half an answer, even over a rewriting writer");
        check(seen > 0, "and it does read the line, so that check was not vacuous");
        check(live.refusals().building == 0, "a newer lease takes over an older line instead of being refused");
        check(live.refusals().stale == 0, "and nothing on that run is stale");
    }

    // ---------------------------------------------------------------- 8. the knobs, every one off by default
    {
        const char* names[] = {"FNX_L2_BOOK", "FNX_L2_BURST_THREADS"};
        for (const char* n : names) unsetenv(n);
        check(!evac::book_on(), "a run with no environment never writes the book and never asks it");
        check(evac::burst_threads() == 4, "and when it does, four threads pre-touch the file's rows");
        setenv("FNX_L2_BOOK", "not a number", 1);
        setenv("FNX_L2_BURST_THREADS", "junk", 1);
        check(!evac::book_on(), "a garbage book knob reads as off rather than stopping a server");
        check(evac::burst_threads() == 4, "and a garbage thread knob keeps the default");
        setenv("FNX_L2_BOOK", "1", 1);
        check(evac::book_on(), "the switch turns on");
        setenv("FNX_L2_BURST_THREADS", "0", 1);
        check(evac::burst_threads() == 0, "zero threads turns the burst off and leaves the book on");
        setenv("FNX_L2_BURST_THREADS", "-5", 1);
        check(evac::burst_threads() == 0, "a negative count is no burst");
        setenv("FNX_L2_BURST_THREADS", "9999", 1);
        check(evac::burst_threads() == 32, "and a wild count is clamped, not believed");
        for (const char* n : names) unsetenv(n);
        check(!evac::book_on() && evac::burst_threads() == 4, "the default is the environment an engine ships with");
    }

    std::printf("l2_evac_book_test: %s (%d failures)\n", fails ? "FAILED" : "ok", fails);
    return fails ? 1 : 0;
}
