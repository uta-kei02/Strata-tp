//  When a park block may go back to the host, on the CPU alone (src/l2_park_release.hpp).
//
//  A bank lease keeps a demoted row's bytes in a plain pageable block and gives the span back with free(), which for
//  a MiB-sized block takes it out of the process (munmap). The reader that arrives late is therefore a read fault at
//  the head of the source range inside libc's memcpy - what the 8010 run did four times on 2026-12-17, each time
//  right after a promote in "empty" mode - and not wrong numbers. Two things have to be true before the span may go,
//  and this desk drives both:
//
//    1. the release question itself: the lease's table entries are home, no entry anywhere in the run names a byte
//       inside the block, and every reader is out of the round that could still hold the address (host workers and
//       the prompt pass separately, because each half has covered a real window on its own);
//    2. the let-go window: every span the rule DID let go is recorded in a fixed ring, and a stage copy asks one
//       lock-free question about its source, so a window the gate missed is named instead of faulting.
//
//  The last section re-enacts the production call order - a stale record dropped during a prompt pass, a row
//  released during it, a collection at the next quiet boundary - over a fake lease, a fake set of card tables and a
//  fake pass flag. That proves the rule and the ring; the .cu that uses them is exercised on a card, and a CPU pass
//  here is no proof that the fault is gone.
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#include "../src/l2_park_release.hpp"

using fnx::l2::banks::LetGoRing;
using fnx::l2::banks::Parked;
using fnx::l2::banks::Standstill;

static int fails = 0;
static void check(bool ok, const std::string& m) {
    if (!ok) {
        std::printf("FAIL: %s\n", m.c_str());
        ++fails;
    }
}

namespace {

using fnx::l2::banks::may_let_go;
using fnx::l2::banks::refs_inside;

// ---------------------------------------------------------------- 1. the release question
void rule_table() {
    const Standstill quiet{true, true};
    const Standstill busy_pass{true, false};
    const Standstill busy_workers{false, true};
    const Standstill both_out{false, false};

    check(may_let_go(true, quiet, 0), "entry home, nothing reading, no table left pointing: let it go");
    check(!may_let_go(false, quiet, 0), "the entry did not come home: keep it, whoever is quiet");
    check(!may_let_go(true, busy_pass, 0), "a prompt pass is inside a round: it latched the address, not the entry");
    check(!may_let_go(true, busy_workers, 0), "a host worker is inside a round: same argument, other reader");
    check(!may_let_go(true, both_out, 0), "both readers out: still keep it");
    check(!may_let_go(true, quiet, 3), "a table entry still names a byte inside: that entry is a read we may not stop");
    check(!may_let_go(false, both_out, 1), "all three reasons at once: one is enough to park it");
    check(!busy_pass.holds() && !busy_workers.holds() && quiet.holds(), "a standstill only holds when both halves do");
}

// ---------------------------------------------------------------- 2. who still points inside a block
void pointing() {
    std::vector<char> block(4096, 7);
    char* base = block.data();

    std::vector<const char*> table(6, nullptr);
    check(refs_inside(table.data(), table.size(), base, block.size()) == 0, "a table of nulls names nothing");
    check(refs_inside(nullptr, 6, base, block.size()) == 0, "no table at all names nothing");
    check(refs_inside(table.data(), table.size(), nullptr, block.size()) == 0, "no block has nothing to point inside");
    check(refs_inside(table.data(), table.size(), base, 0) == 0, "a zero-length span contains no address");

    table[0] = base;                       // the head, the address a memcpy dies on
    table[1] = base + 2048;                // the middle
    table[2] = base + block.size() - 1;    // the last byte that is still inside
    table[3] = base + block.size();        // the end: outside, and the reason the range is half-open
    table[4] = base - 1;                   // just below
    table[5] = nullptr;
    check(refs_inside(table.data(), table.size(), base, block.size()) == 3, "head, middle and last byte point inside");
    table[0] = table[1] = table[2] = nullptr;
    check(refs_inside(table.data(), table.size(), base, block.size()) == 0, "and the two neighbours alone do not");
}

// ---------------------------------------------------------------- 3. the let-go window
void window() {
    LetGoRing ring;
    check(!ring.covers("x"), "an empty ring calls no address let go");
    check(ring.held() == 0, "and holds nothing");
    check(ring.records() == 0, "and has remembered nothing");

    std::vector<char> a(1024), b(2048);
    ring.note_let_go(a.data(), a.size());
    check(ring.covers(a.data()), "the head of a span the lease let go");
    check(ring.covers(a.data() + 512), "a byte inside it");
    check(ring.covers(a.data() + a.size() - 1), "and its last byte");
    check(!ring.covers(a.data() + a.size()), "but not the byte just past it");
    check(!ring.covers(b.data()), "and not a block it never saw");
    check(ring.held() == 1 && ring.records() == 1, "one span held, one hand-back remembered");

    check(!ring.covers(nullptr), "null is never inside anything");

    // The allocator hands the same span back: the addresses are live again and the probe must go quiet about them.
    ring.note_taken(a.data(), a.size());
    check(!ring.covers(a.data()), "a span taken back is live bytes, not a window");
    check(!ring.covers(a.data() + 512), "the whole span goes quiet, not just its head");
    check(ring.held() == 0, "and the ring is empty again");

    // Overlap rather than equality: the allocator splits blocks, so a wider re-use has to clear the older record too.
    ring.note_let_go(a.data(), a.size());
    ring.note_taken(a.data() + 256, 4096);
    check(!ring.covers(a.data() + 300), "a re-use that starts inside the old span clears it");
    ring.note_let_go(a.data(), a.size());
    ring.note_taken(a.data() - 128, 128);   // touches the byte below, so it does not overlap
    check(ring.covers(a.data()), "a re-use that stops short of the span leaves the record alone");
    ring.reset();
    check(!ring.covers(a.data()), "and a reset forgets every span");

    // A run with more hand-backs than slots: the window keeps following the spans actually in the ring, so the
    // reader's fast reject never decays into a scan over the process's whole address space.
    LetGoRing wrap;
    std::vector<std::vector<char>> blocks;
    const int n = LetGoRing::kSlots * 3;
    for (int k = 0; k < n; ++k) {
        blocks.emplace_back(64 + 8 * k);
        wrap.note_let_go(blocks.back().data(), blocks.back().size());
    }
    check(wrap.held() <= LetGoRing::kSlots && wrap.held() >= 0, "the ring never holds more than its slots");
    check(wrap.records() == (unsigned long long) n, "every hand-back is still counted");
    const char* newest = blocks.back().data();
    check(wrap.covers(newest), "the newest span is in it");
    const char* oldest = blocks.front().data();
    check(!wrap.covers(oldest), "and the oldest has been overwritten, not widened into the window");
    bool every_kept = true;
    for (int k = 1; k <= LetGoRing::kSlots; ++k)
        if (!wrap.covers(blocks[(size_t) (n - k)].data())) every_kept = false;
    check(every_kept, "and every span still in the ring is covered");
    wrap.reset();
    check(wrap.held() == 0 && !wrap.covers(newest), "reset empties it whatever the wrap state was");
}

// ---------------------------------------------------------------- 4. the production call order, over a fake lease
//
// Mirrors l2_banks.cu: one standstill taken by the caller, the pass half re-asked at the moment of the decision, the
// block parked when the answer is no, and a collection at the next boundary. `g` stands in for the lease's state,
// `tables` for the cards' cpu_host_gu / cpu_host_dn vectors, `pass_live` for pf::pass_active().
struct FakeLease {
    std::vector<Parked> stray;
    size_t stray_held = 0;
    size_t freed = 0, parked = 0;
    LetGoRing let_go;
};

bool pass_live = false;

Standstill reask(const Standstill& quiet) {
    Standstill st = quiet;
    st.pass_out = !pass_live;
    return st;
}

int table_refs(const std::vector<std::vector<const char*>>& tables, const char* base, size_t bytes) {
    int hits = 0;
    for (const std::vector<const char*>& t : tables) hits += refs_inside(t.data(), t.size(), base, bytes);
    return hits;
}

void release_park(FakeLease& g, const std::vector<std::vector<const char*>>& tables, const char* block,
                  size_t blk_bytes, size_t need, bool entry_back, const Standstill& quiet) {
    if (block == nullptr) return;
    const int refs = table_refs(tables, block, blk_bytes);
    if (may_let_go(entry_back, reask(quiet), refs)) {
        ++g.freed;
        g.let_go.note_let_go(block, blk_bytes);
        return;
    }
    g.stray.push_back({const_cast<char*>(block), blk_bytes, need});
    g.stray_held += need;
    ++g.parked;
}

void collect(FakeLease& g, const std::vector<std::vector<const char*>>& tables, const Standstill& quiet) {
    if (g.stray.empty()) return;
    const Standstill now = reask(quiet);
    if (!now.holds()) return;
    std::vector<Parked> keep;
    for (const Parked& b : g.stray) {
        if (may_let_go(true, now, table_refs(tables, b.base, b.bytes))) {
            ++g.freed;
            g.let_go.note_let_go(b.base, b.bytes);
            g.stray_held = g.stray_held > b.tally ? g.stray_held - b.tally : 0;
        } else {
            keep.push_back(b);
        }
    }
    g.stray = keep;
}

void lease_walk() {
    FakeLease g;
    std::vector<char> stale(4096), promoted(8192), wedged(1024);
    // The cards' tables as the demote left them: one entry per parked row, naming the held block.
    std::vector<std::vector<const char*>> tables = {{stale.data(), promoted.data(), wedged.data() + 32},
                                                    {stale.data() + 16, promoted.data() + 4096, wedged.data() + 64}};
    const Standstill quiet{true, true};

    // A prompt pass is in flight - it has latched these very addresses into its copy list (prefill.cu:1610-1621) and
    // issues the copies afterwards. A between-rounds trade makes one record stale, and a row comes back to the arena.
    pass_live = true;
    tables[0][0] = nullptr;   // the trade took the entry for itself: our entry is home
    tables[1][0] = nullptr;
    tables[0][1] = nullptr;   // this row is back in the arena, so give_back_entry() ran first
    tables[1][1] = nullptr;
    release_park(g, tables, stale.data(), stale.size(), 4096, true, quiet);
    release_park(g, tables, promoted.data(), promoted.size(), 8192, true, quiet);
    check(g.freed == 0, "nothing may be freed while a pass is inside the round that latched it");
    check(g.parked == 2 && g.stray.size() == 2, "both blocks park instead");
    check(g.stray_held == 4096 + 8192, "and the lease counts the RAM it is still holding");
    check(!g.let_go.covers(stale.data()), "a parked block is not let go, so the probe stays quiet about it");
    collect(g, tables, quiet);
    check(g.freed == 0, "a collection during the pass frees nothing either");

    // The pass ends. Nothing else changed, so both blocks can go at the next boundary.
    pass_live = false;
    collect(g, tables, quiet);
    check(g.freed == 2, "the next quiet boundary hands both back");
    check(g.stray.empty() && g.stray_held == 0,
          "the list and the tally both fall back to nothing, so a long run cannot fill them");
    check(g.let_go.covers(stale.data()) && g.let_go.covers(promoted.data()), "and both spans are on the window");

    // A block a table entry still names is held on purpose, standstill or not: the entry is a read some card may
    // still issue, and taking the span away under it is exactly the fault this whole rule exists to avoid.
    g.freed = g.parked = 0;
    release_park(g, tables, wedged.data(), wedged.size(), 1024, true, quiet);
    check(g.freed == 0 && g.parked == 1, "a live table reference parks the block");
    for (int round = 0; round < 8; ++round) collect(g, tables, quiet);
    check(g.freed == 0 && g.stray.size() == 1 && g.stray_held == 1024, "and no number of quiet boundaries frees it");
    // Hand the entries back the way give_back_entry() does and it is collectable at once.
    for (std::vector<const char*>& t : tables)
        for (const char*& v : t)
            if (v >= wedged.data() && v < wedged.data() + wedged.size()) v = nullptr;
    collect(g, tables, quiet);
    check(g.freed == 1 && g.stray.empty() && g.stray_held == 0, "and once the last entry is home it goes");

    // A stale record whose entry a between-rounds trade took over: the entry is no longer ours to hand back, so the
    // release parks the block. The collection then decides on the only two things that still matter - does any entry
    // name a byte inside it, and is anybody inside a round - and hands it back. That is what keeps the stray list from
    // growing over a long run of leases: a block nobody can read any more never waits for an entry it will not get.
    g.freed = g.parked = 0;
    std::vector<char> ours(512), trade_row(512);   // two allocations: what the trade installed is not inside our block
    tables[0].push_back(trade_row.data());         // ... and that is the value give_back_entry() refuses to write
    release_park(g, tables, ours.data(), ours.size(), 512, false, quiet);
    check(g.freed == 0 && g.parked == 1, "an entry that did not come home parks the block even at a standstill");
    collect(g, tables, quiet);
    check(g.freed == 1 && g.stray.empty() && g.stray_held == 0,
          "and the next boundary gives it back: nothing names it any more");
}

}  // namespace

int main() {
    rule_table();
    pointing();
    window();
    lease_walk();

    if (fails == 0)
        std::printf("ok (0 failures)\n");
    else
        std::printf("%d failure(s)\n", fails);
    std::printf("l2_park_release_test: readers=2 release_conditions=3 ring_slots=%d\n", LetGoRing::kSlots);
    return fails;
}
