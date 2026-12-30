//  What a zero boot's streaming owes the host it streamed through: on the CPU alone (src/zero_boot.hpp,
//  src/expert_fill.hpp).
//
//  A zero boot keeps no page-locked expert originals, so every cold row of every pass is cut out of the model's own
//  GGUF mapping -- 46.84 GiB of file on the measured model. Those pages do not just leave: the host keeps them, and
//  keeping them is what pushed the engine's own 27.5 GiB token table into swap during i_zb1, where one 12,831-token
//  prompt paid 6.51 GiB of VmSwap and took 469,242 major faults. The fix hands the pages back the moment the layer
//  that touched them has been staged, and every part of that hand-back is arithmetic a desk can put on the table:
//
//    1. the pages an advise call may be told about. The span a cold read touched starts and ends inside pages that
//       other data lives on -- the previous tensor's tail, the next tensor's head. inner_pages() rounds inwards, and
//       a span with no whole page inside it must answer "nothing", or the round would drop a neighbour's bytes.
//    2. the pressure gate. MemAvailable, this process's own VmSwap and the host's AnonPages read out of the text a
//       caller hands in, the three readings put through one truth table, and the answers a host that names nothing
//       (or names a broken number) has to give: behave exactly as the run did before anyone measured.
//    3. how wide a cold batch may be. Every batch ends on a stream sync, and the pool it fills is shared with the
//       decode workers and an arena refill, so the pool's own bound in rows says how wide a batch is affordable.
//    4. the ranges themselves. read_spans() names the bytes a run of experts reads -- the same bytes fill_row()
//       copies -- so a hand-back covers what was read and nothing else. Rebuilt from the three ranges alone, every
//       row of the run must be byte-identical to fill_row(), and each range must start on the first byte read and
//       end one past the last.
//    5. the idle refill's pending answer, which is what lets the serve loop come back sooner than its five seconds
//       while seats are still waiting, and stops waking for them once they are not.
//
//  The synthetic geometry (5 experts, 128 FF rows, 7-byte gate rows, 6 down rows of 34-byte blocks, this card owning
//  FF rows [32,96) and down blocks [1,3)) is deliberately not the model's: it is small enough that every byte of a
//  range is named by hand. Where a number is the measured model's, the case says so and cites where it came from.
//  Nothing here reaches a GPU or a file.
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "../src/expert_fill.hpp"
#include "../src/zero_boot.hpp"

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

constexpr std::size_t PG = 4096;   // the page size the engine advises in (model.cpp's own constant)

// ---------------------------------------------------------------- 1. the pages inside a span
void t1_the_pages_an_advise_may_be_told_about() {
    std::uintptr_t at = 0;
    std::size_t len = 0;

    // an aligned span of whole pages: every page of it, exactly
    const std::uintptr_t base = 0x7f0000000000ull;   // page-aligned, like a mapping's first byte
    check(fnx::seat::inner_pages(base, 3 * PG, PG, &at, &len) && at == base && len == 3 * PG,
          "1: an aligned span of three pages advises other than three pages");

    // a span that starts 3 bytes into a page: that page is not wholly inside, and the range must not name it
    check(fnx::seat::inner_pages(base + 3, 3 * PG, PG, &at, &len) && at == base + PG && len == 2 * PG,
          "1: a span offset by 3 bytes advises a page its first bytes still live on");

    // a span that ends 1 byte into the last page: same rule at the other end
    check(fnx::seat::inner_pages(base, 3 * PG + 1, PG, &at, &len) && at == base && len == 3 * PG,
          "1: a span one byte over a page boundary loses the whole page it filled");
    check(fnx::seat::inner_pages(base + 3, 3 * PG + 1, PG, &at, &len) && at == base + PG && len == 2 * PG,
          "1: an unaligned span rounding up advises a page its last bytes live on");

    // the two narrow cases: nothing whole inside, and exactly one page whole inside
    check(!fnx::seat::inner_pages(base, PG - 1, PG, &at, &len), "1: a span narrower than a page answers a range");
    check(!fnx::seat::inner_pages(base + 1, PG, PG, &at, &len),
          "1: a page-sized span that straddles a boundary answers a range");
    check(fnx::seat::inner_pages(base, PG, PG, &at, &len) && at == base && len == PG,
          "1: a span of exactly one whole page answers nothing");

    // every alignment and every remainder of a 5-page walk: the answer is always page-aligned, whole, and inside
    for (std::size_t off = 0; off < 5; ++off) {
        for (std::size_t bytes = 1; bytes <= 5 * PG + 3; ++bytes) {
            const bool ok = fnx::seat::inner_pages(base + off, bytes, PG, &at, &len);
            if (!ok) continue;
            check((at % PG) == 0 && (len % PG) == 0, "1: an advised range is not page aligned");
            check(at >= base + off && at + len <= base + off + bytes, "1: an advised range names bytes outside the span");
            check(len >= PG, "1: an advised range is narrower than a page");
        }
    }

    // a hand-back is only ever as good as the page size it was told: zero and a non-power-of-two answer nothing
    check(!fnx::seat::inner_pages(base, 4 * PG, 0, &at, &len), "1: a page size of zero was accepted");
    check(!fnx::seat::inner_pages(base, 4 * PG, 3, &at, &len), "1: a page size that is not a power of two was accepted");
    check(!fnx::seat::inner_pages(base, 4 * PG, PG, nullptr, &len), "1: a missing start pointer was accepted");
    check(!fnx::seat::inner_pages(base, 4 * PG, PG, &at, nullptr), "1: a missing length pointer was accepted");

    // and a span that wraps the address space is not a span
    check(!fnx::seat::inner_pages(std::uintptr_t(-1) - 100, 4 * PG, PG, &at, &len),
          "1: a span that wraps the address space answers a range");
    verdict("t1 only whole pages inside the span go back");
}

// ---------------------------------------------------------------- 2. the pressure gate
void t2_the_pressure_gate() {
    // the host's own text: MemTotal comes first and MemFree is not the answer
    const char* meminfo = "MemTotal:       64424509 kB\n"
                          "MemFree:          182304 kB\n"
                          "MemAvailable:   19712000 kB\n"
                          "Buffers:            4096 kB\n";
    check(fnx::seat::mem_avail_kib(meminfo) == 19712000, "2: MemAvailable was read as another number");
    check(fnx::seat::mem_avail_kib("MemAvailable:\t  512 kB\n") == 512, "2: a tab between the name and the number is a miss");
    check(fnx::seat::mem_avail_kib("MemAvailable:    0 kB\n") == 0, "2: zero free is not a miss");
    check(fnx::seat::mem_avail_kib(nullptr) == -1, "2: no text at all answered a number");
    check(fnx::seat::mem_avail_kib("MemTotal:  64424509 kB\nSwapTotal: 33552380 kB\n") == -1,
          "2: a host that names no MemAvailable answered a number");
    check(fnx::seat::mem_avail_kib("MemAvailable:   n/a kB\n") == -1, "2: a non-numeric MemAvailable answered a number");
    check(fnx::seat::mem_avail_kib("MemAvailable:   -5 kB\n") == -1, "2: a negative MemAvailable answered a number");
    check(fnx::seat::mem_avail_kib("MemAvailable:  \n") == -1, "2: an empty MemAvailable answered a number");

    // The gate itself, with a floor set: the drain runs only where the room has fallen under it, and a room nobody
    // named is not a reason to advise anything. j_zb1 is why a floor alone cannot be the rule -- MemAvailable read
    // 32..36 GiB through a run that ended with 8.18 GiB in swap, because that figure counts the clean cache a
    // streaming read fills and knows nothing of the 56 GiB cgroup the run lives inside.
    const long long floor_kib = 8192 * 1024;
    check(!fnx::seat::want_drain(floor_kib, floor_kib), "2: a host exactly at a floor keeps its pages");
    check(fnx::seat::want_drain(floor_kib - 1, floor_kib), "2: a host a KiB under a floor hands them back");
    check(!fnx::seat::want_drain(floor_kib + 1, floor_kib), "2: a host with room over a floor keeps its pages");
    check(!fnx::seat::want_drain(-1, floor_kib), "2: a room nobody named keeps its pages under a floor");
    // With no floor set (FNX_ZB_DRAIN_FLOOR_MIB=0) there is no number to disbelieve, so every streamed layer hands
    // its pages back -- which is what k_zb1 paid 340 GiB of re-reads for, and why it is not the default any more.
    check(fnx::seat::want_drain(0, 0), "2: no floor hands back a host with nothing free");
    check(fnx::seat::want_drain(1LL << 40, 0), "2: no floor hands back a host that looks full of room");
    check(fnx::seat::want_drain(-1, 0), "2: no floor hands back a room nobody named");
    check(fnx::seat::want_drain(-1, -1), "2: a floor below zero hands back too");

    // l_zb1 is the run where the room alone lied. Its cgroup spelled memory.max as "max", so the cgroup half of the
    // room answered nothing, and MemAvailable read 32 GiB the whole way through a run that ended with 7.40 GiB of
    // this process's own pages out on swap and 1.77 million major faults -- 20,572 of them in one warm 99-token read.
    // The two figures a page cache cannot inflate come out of the same text shape, so they are parsed the same way.
    const char* self_status = "Name:   strata-split-2\n"
                              "VmRSS:   40429568 kB\n"
                              "VmSwap:   7759468 kB\n"
                              "Threads:         64\n";
    check(fnx::seat::swap_used_kib(self_status) == 7759468, "2: VmSwap was read as another number");
    check(fnx::seat::swap_used_kib("VmSwap:  0 kB\n") == 0, "2: nothing out on swap answered a miss");
    check(fnx::seat::swap_used_kib("VmSwap:\t  512 kB\n") == 512, "2: a tab between VmSwap and its number is a miss");
    check(fnx::seat::swap_used_kib(nullptr) == -1, "2: no status text at all answered a number");
    check(fnx::seat::swap_used_kib("VmPin:  0 kB\n") == -1, "2: a status that names no VmSwap answered a number");
    check(fnx::seat::swap_used_kib("VmSwap:  max\n") == -1, "2: a non-numeric VmSwap answered a number");

    const char* meminfo2 = "MemAvailable:   33554432 kB\n"
                           "Node 1 AnonHugePages: 0 kB\n"
                           "AnonPages:    26214400 kB\n"
                           "Mapped:       4096000 kB\n";
    check(fnx::seat::anon_pages_kib(meminfo2) == 26214400, "2: AnonPages was read as another number");
    check(fnx::seat::anon_pages_kib("AnonPages: 0 kB\n") == 0, "2: no anonymous pages answered a miss");
    check(fnx::seat::anon_pages_kib(meminfo) == -1, "2: a meminfo that names no AnonPages answered a number");
    check(fnx::seat::mem_avail_kib(meminfo2) == 33554432, "2: the same text read for MemAvailable answered another number");

    // One parse behind all three: the key has to be spelled as the file spells it, and a key that names no line, or
    // a number that is not there, is the same -1 a missing figure has always been.
    check(fnx::seat::parse_kb_line(self_status, "VmRSS:") == 40429568, "2: parse_kb_line read a different line than it was asked for");
    check(fnx::seat::parse_kb_line(self_status, "VmSwap") == -1, "2: a key without the colon the file spells answered a number");
    check(fnx::seat::parse_kb_line(nullptr, "VmSwap:") == -1, "2: no text answered a number");
    check(fnx::seat::parse_kb_line(self_status, nullptr) == -1, "2: no key answered a number");
    check(fnx::seat::parse_kb_line("", "VmSwap:") == -1, "2: empty text answered a number");

    // The gate as one truth table a desk can put every reading of. The order is the rule: no floor first, then the
    // room (the only half before l_zb1), then this process's swap, then the anonymous pages against the ceiling.
    using DW = fnx::seat::DrainWhy;
    constexpr long long kCeil = 56LL * 1024 * 1024;   // the launcher's 56 GiB, in KiB
    check(fnx::seat::drain_why(1LL << 30, 0, -1, 0, -1, -1) == DW::NO_FLOOR, "2: no floor is not reported as no floor");
    check(fnx::seat::drain_why(-1, 0, -1, 0, -1, -1) == DW::NO_FLOOR, "2: no floor needs a reading it never took");
    check(fnx::seat::drain_why(floor_kib - 1, floor_kib, -1, 0, -1, -1) == DW::ROOM, "2: a room under the floor is not the room");
    check(fnx::seat::drain_why(-1, floor_kib, -1, 0, -1, -1) == DW::NONE, "2: a room nobody named drains under a floor");
    check(fnx::seat::drain_why(floor_kib + 1, floor_kib, 1, 0, -1, -1) == DW::SWAP, "2: a page of its own swap is not the swap half");
    check(fnx::seat::drain_why(floor_kib - 1, floor_kib, 1, 0, -1, -1) == DW::ROOM, "2: the swap half overrode a room that had already said yes");
    check(fnx::seat::drain_why(-1, floor_kib, 0, 0, -1, -1) == DW::NONE, "2: swap exactly at its own floor is pressure");
    check(fnx::seat::drain_why(-1, floor_kib, 1, 1, -1, -1) == DW::NONE, "2: swap exactly at a floor above zero is pressure");
    check(fnx::seat::drain_why(-1, floor_kib, 1 << 30, -1, -1, -1) == DW::NONE, "2: a swap floor below zero did not turn that half off");
    check(fnx::seat::drain_why(-1, floor_kib, -1, -1, kCeil, kCeil) == DW::ANON, "2: anonymous pages over the ceiling are not the ceiling half");
    check(fnx::seat::drain_why(-1, floor_kib, -1, -1, kCeil - floor_kib, kCeil) == DW::NONE,
          "2: anonymous pages exactly filling the room the floor keeps is pressure");
    check(fnx::seat::drain_why(-1, floor_kib, -1, -1, kCeil - floor_kib + 1, kCeil) == DW::ANON,
          "2: a KiB of anonymous pages over the room the floor keeps is not pressure");
    check(fnx::seat::drain_why(-1, floor_kib, -1, -1, 1LL << 30, -1) == DW::NONE, "2: a ceiling nobody named is pressure");
    check(fnx::seat::drain_why(-1, floor_kib, -1, -1, 1LL << 30, 0) == DW::NONE, "2: a ceiling of zero is pressure");
    check(fnx::seat::drain_why(-1, floor_kib, -1, -1, -1, kCeil) == DW::NONE, "2: anonymous pages nobody named is pressure");
    check(fnx::seat::drain_why(floor_kib + 1, floor_kib, 1, 0, kCeil, kCeil) == DW::SWAP,
          "2: the ceiling half overrode the swap that had already said yes");

    // The seventh reading: growth instead of the level. The grow run of 2026-12-30 in the numbers its own log
    // recorded -- VmSwap 8.0 GiB of pages that had gone out at some point earlier, nothing going out NOW, and 34.5
    // GiB of room sitting under a floor of 4096 MiB. The level says drain, every layer, for the life of the process
    // (313 lines, 4,912.0 GiB thrown away); the growth says keep the cache, which is the material a cold row of this
    // model is cut out of. Both halves of the answer are on the table here, so a future change cannot pick one by
    // accident.
    constexpr long long kSwap8GiB = 8LL * 1024 * 1024;   // the residual swap the run was sitting on, in KiB
    constexpr long long kRoom34 = 34LL * 1024 * 1024;    // and the room the same sample called free
    check(fnx::seat::drain_why(kRoom34, floor_kib, kSwap8GiB, 0, -1, -1, 0) == DW::NONE,
          "2: swap that is not growing hands its pages back under a comfortable room");
    check(fnx::seat::drain_why(kRoom34, floor_kib, kSwap8GiB, 0, -1, -1, 1) == DW::SWAP,
          "2: a KiB of NEW swap-out is not reported as anything but the swap half");
    check(fnx::seat::drain_why(kRoom34, floor_kib, 0, 0, -1, -1, 4096) == DW::SWAP,
          "2: a run with nothing out on swap yet but 4 MiB going out now is not pressure-free");
    check(fnx::seat::drain_why(kRoom34, floor_kib, kSwap8GiB, 0, -1, -1, -1) == DW::SWAP,
          "2: a caller that cannot name the growth stopped weighing the level the way it always did");
    check(fnx::seat::drain_why(floor_kib - 1, floor_kib, kSwap8GiB, 0, -1, -1, 0) == DW::ROOM,
          "2: a room under the floor stopped answering the room just because no page was going out");
    check(fnx::seat::drain_why(kRoom34, floor_kib, kSwap8GiB, -1, -1, -1, 4096) == DW::NONE,
          "2: a swap floor below zero let even a growth answer something");
    check(fnx::seat::drain_why(kRoom34, floor_kib, kSwap8GiB, 2048 * 1024, -1, -1, 0) == DW::NONE,
          "2: growth of nothing over a named floor is not pressure");
    check(fnx::seat::drain_why(kRoom34, floor_kib, kSwap8GiB, 2048 * 1024, -1, -1, 2048LL * 1024 + 1) == DW::SWAP,
          "2: growth past a named floor is not reported as anything but the swap half");
    check(fnx::seat::drain_why(kRoom34, floor_kib, kSwap8GiB, 0, kCeil, kCeil, 0) == DW::ANON,
          "2: a growth of nothing excused anonymous pages that had already eaten the ceiling");

    for (long long swap : {0LL, 1LL, kSwap8GiB})
        for (long long delta : {-1LL, 0LL, 1LL, 2048LL * 1024})
            for (long long sfloor : {-1LL, 0LL, 2048LL * 1024})
                check(fnx::seat::want_drain(kRoom34, floor_kib, swap, sfloor, -1, -1, delta) ==
                          (fnx::seat::drain_why(kRoom34, floor_kib, swap, sfloor, -1, -1, delta) != DW::NONE) &&
                      fnx::seat::want_drain(kRoom34, floor_kib, swap, sfloor, -1, -1, delta) ==
                          (sfloor >= 0 && (delta >= 0 ? delta : swap) > sfloor),
                  "2: the growth half of the question disagrees with the table");

    // The knob as one parse, so a desk can put every setting of FNX_ZB_SWAP_FLOOR_MIB to the question without
    // restarting the process: unset is growth at a floor of zero, a figure of its own is the old absolute level, a
    // negative turns the half off, and a typo leaves the default the way every other FNX_* knob treats one.
    long long gate_kib = -7;
    bool gate_growth = false;
    fnx::seat::parse_swap_gate(nullptr, &gate_kib, &gate_growth);
    check(gate_kib == 0 && gate_growth, "2: FNX_ZB_SWAP_FLOOR_MIB unset does not leave growth at a floor of zero");
    fnx::seat::parse_swap_gate("", &gate_kib, &gate_growth);
    check(gate_kib == 0 && gate_growth, "2: an empty FNX_ZB_SWAP_FLOOR_MIB answered other than the default");
    fnx::seat::parse_swap_gate("0", &gate_kib, &gate_growth);
    check(gate_kib == 0 && !gate_growth, "2: an explicit 0 stopped weighing the level it always weighed");
    fnx::seat::parse_swap_gate("2048", &gate_kib, &gate_growth);
    check(gate_kib == 2048 * 1024 && !gate_growth, "2: a named swap floor is not the KiB figure it names");
    fnx::seat::parse_swap_gate("-1", &gate_kib, &gate_growth);
    check(gate_kib == -1 && !gate_growth, "2: FNX_ZB_SWAP_FLOOR_MIB=-1 does not turn this half off");
    fnx::seat::parse_swap_gate("-4", &gate_kib, &gate_growth);
    check(gate_kib == -1 && !gate_growth, "2: a negative of another size does not turn this half off either");
    fnx::seat::parse_swap_gate("0x10", &gate_kib, &gate_growth);
    check(gate_kib == 0 && gate_growth, "2: a swap floor that is not a whole number answered its own thing");

    // The six-reading question agrees with the table, and the two-reading question leaves it exactly as it was: for
    // every room and floor, drain when there is no floor or when a named room has fallen under it, and never otherwise.
    const long long kRooms[] = {-1, 0, 1, floor_kib - 1, floor_kib, floor_kib + 1, 1LL << 30};
    const long long kFloors[] = {-1, 0, 1, floor_kib};
    for (long long room : kRooms) {
        for (long long floor : kFloors) {
            check(fnx::seat::want_drain(room, floor) == (floor <= 0 || (room >= 0 && room < floor)),
                  "2: the two-reading gate changed the answer it always gave");
            check(fnx::seat::want_drain(room, floor, -1, -1, -1, -1) == (floor <= 0 || (room >= 0 && room < floor)),
                  "2: readings nobody named left the old rule and answered something else");
        }
    }
    for (long long swap : {0LL, 1LL, 4096LL, 1LL << 30})
        for (long long swap_floor : {-1LL, 0LL, 1LL, 4096LL})
            check(fnx::seat::want_drain(-1, floor_kib, swap, swap_floor, -1, -1) ==
                      (fnx::seat::drain_why(-1, floor_kib, swap, swap_floor, -1, -1) != DW::NONE) &&
                      fnx::seat::want_drain(-1, floor_kib, swap, swap_floor, -1, -1) == (swap_floor >= 0 && swap > swap_floor),
                  "2: the swap half of the question disagrees with the table");

    // The knobs, at their defaults: on, and holding a floor of 4 GiB. Skipped when the harness itself set one, so a
    // run that drives the knob elsewhere cannot be failed by an assertion about what the knob defaults to.
    if (!std::getenv("FNX_ZB_DRAIN"))
        check(fnx::seat::drain_on(), "2: a zero boot without FNX_ZB_DRAIN leaves its streamed pages behind");
    if (!std::getenv("FNX_ZB_DRAIN_FLOOR_MIB"))
        check(fnx::seat::drain_floor_kib() == 4096 * 1024, "2: the drain's default floor is not 4 GiB");
    // The swap half defaults to "any of it at all", which is the only reading that caught l_zb1.
    if (!std::getenv("FNX_ZB_SWAP_FLOOR_MIB"))
        check(fnx::seat::swap_floor_kib() == 0, "2: the swap half of the gate does not default to any swap at all");
    // ... and since 2026-12-30, "any of it" means any of it going out NOW: unset weighs the growth, and only a
    // figure of its own puts the old absolute level back.
    if (!std::getenv("FNX_ZB_SWAP_FLOOR_MIB"))
        check(fnx::seat::swap_gate_by_growth(), "2: the swap half of the gate does not default to the growth rule");
    verdict("t2 the drain answers a floor, a page of swap, and a ceiling it can believe");
}

// ---------------------------------------------------------------- 3. how wide a cold batch may be
void t3_the_batch_a_pool_can_afford() {
    // a pool that has not said its bound leaves the caller's number exactly as it was
    check(fnx::seat::zb_batch_rows(0, 32) == 32, "3: an unbounded pool changed the batch it used to run");
    check(fnx::seat::zb_batch_rows(0, 1) == 1, "3: an unbounded pool changed a one-row batch");
    check(fnx::seat::zb_batch_rows(0, 0) == 0, "3: a caller asking for nothing got a batch");
    check(fnx::seat::zb_batch_rows(64, -5) == 0, "3: a caller asking for nothing got a batch");

    // a bounded pool: at most a quarter of what every reader of the pool shares, and never less than one row
    constexpr int kWant = 32;
    for (std::size_t cap = 1; cap <= 4096; ++cap) {
        const int b = fnx::seat::zb_batch_rows(cap, kWant);
        check(b >= 1 && b <= kWant, "3: a batch is out of the range a pool can be asked for");
        check((std::size_t) b <= cap, "3: a batch is wider than the pool that bounds it");
        if (cap >= 4) check((std::size_t) b * 4 <= cap, "3: a batch is more than a quarter of the pool's bound");
    }
    check(fnx::seat::zb_batch_rows(1, kWant) == 1, "3: a pool one row wide refused to answer one row");
    check(fnx::seat::zb_batch_rows(3, kWant) == 1, "3: a pool three rows wide refused to answer one row");
    check(fnx::seat::zb_batch_rows(4, kWant) == 1, "3: a pool four rows wide does not answer a quarter of itself");
    check(fnx::seat::zb_batch_rows(100, kWant) == 25, "3: a pool 100 rows wide answers other than a quarter");
    check(fnx::seat::zb_batch_rows(128, kWant) == kWant, "3: a quarter of 128 is not what the batch was capped to");
    check(fnx::seat::zb_batch_rows(1000, kWant) == kWant, "3: a wide pool grew the batch past the caller's number");

    // the measured pools: a card's bound is FNX_L3_CAP_MIB (4096 MiB) divided by its 48 layers, one bound per layer
    // (model.cpp's prepare_cold_pools), which the load prints as "85 MiB". Over the model's narrowest and widest
    // (card, layer) row -- 755,200 B and 1,331,200 B, the byte counts read out of the GGUF tensor table -- that is
    // 118 rows and 67 rows, and the batch below is what a pass now cuts in one go instead of the 8 rows i_zb1 paid
    // about 3,000 stream syncs with.
    const std::size_t kLayerBound = (4096ull << 20) / 48;
    const std::size_t kRowNarrow = 755200, kRowWide = 1331200;
    const std::size_t cap_narrow = kLayerBound / kRowNarrow, cap_wide = kLayerBound / kRowWide;
    check(cap_narrow == 118 && cap_wide == 67,
          "3: the measured cold pools bound other than 118 / 67 rows of the narrowest / widest layer");
    check(kLayerBound / (1ull << 20) == 85, "3: the measured pool bound is not what the load prints (85 MiB)");
    check(fnx::seat::zb_batch_rows(cap_narrow, kWant) == 29, "3: the narrowest layer's pool answers other than 29 rows");
    check(fnx::seat::zb_batch_rows(cap_wide, kWant) == 16, "3: the widest layer's pool answers other than 16 rows");
    check((size_t) fnx::seat::zb_batch_rows(cap_wide, kWant) * kRowWide < kLayerBound,
          "3: the widest layer's batch no longer fits inside the pool's bound");
    verdict("t3 the batch grows as far as the pool it shares allows");
}

// ---------------------------------------------------------------- 4. the ranges a run of experts reads
// a synthetic (card, layer): 5 experts, 128 FF rows a matrix at 7 bytes a row, 6 down rows whose whole-FF width is
// 4 blocks of 34 bytes; this card owns FF rows [32, 96) and down blocks [1, 3).
constexpr int kNexp = 5, kFF = 128, kRbGu = 7, kNout = 6, kTiBytes = 34;
constexpr int kFf0 = 32, kFf1 = 96, kB0 = 1, kB1 = 3;
constexpr size_t kHalf = (size_t) (kFf1 - kFf0) * kRbGu;
constexpr size_t kGs = 2 * kHalf;
constexpr size_t kRbDn = (size_t) (kB1 - kB0) * kTiBytes;
constexpr size_t kSrcRowDn = (size_t) kFF / 32 * kTiBytes;
constexpr size_t kSrcMatGu = (size_t) kFF * kRbGu;
constexpr size_t kSrcMatDn = (size_t) kNout * kSrcRowDn;
constexpr size_t kDs = (size_t) kNout * kRbDn;
constexpr size_t kRowBytes = kGs + kDs;

uint8_t pat(size_t i, int salt) { return (uint8_t) ((i * 31u + (size_t) salt * 977u + 7u) & 0xFFu); }

struct Mats {
    std::vector<uint8_t> g, u, d;
};

Mats make_mats(int salt) {
    Mats m;
    m.g.assign((size_t) kNexp * kSrcMatGu, 0);
    m.u.assign((size_t) kNexp * kSrcMatGu, 0);
    m.d.assign((size_t) kNexp * kSrcMatDn, 0);
    for (size_t i = 0; i < m.g.size(); ++i) m.g[i] = pat(i, salt);
    for (size_t i = 0; i < m.u.size(); ++i) m.u[i] = pat(i, salt + 1);
    for (size_t i = 0; i < m.d.size(); ++i) m.d[i] = pat(i, salt + 2);
    return m;
}

fnx::expert_fill::RowGeo make_geo(const Mats& m) {
    fnx::expert_fill::RowGeo rg;
    rg.g = m.g.data();
    rg.u = m.u.data();
    rg.d = m.d.data();
    rg.src_mat_gu = kSrcMatGu;
    rg.row_off = (size_t) kFf0 * kRbGu;
    rg.half = kHalf;
    rg.gs = kGs;
    rg.src_mat_dn = kSrcMatDn;
    rg.src_row_dn = kSrcRowDn;
    rg.blk_off = (size_t) kB0 * kTiBytes;
    rg.rb_dn = kRbDn;
    rg.ds = kDs;
    rg.n_out = kNout;
    rg.nexp = kNexp;
    rg.g_end = m.g.data() + m.g.size();
    rg.u_end = m.u.data() + m.u.size();
    rg.d_end = m.d.data() + m.d.size();
    rg.ok = true;
    return rg;
}

void t4_the_ranges_name_the_bytes_a_run_reads() {
    const Mats m = make_mats(11);
    const fnx::expert_fill::RowGeo geo = make_geo(m);

    struct Run { long long e0, e1; };
    const Run runs[] = {{0, 1}, {2, 3}, {1, 4}, {4, 5}, {0, kNexp}, {3, 4}};
    for (const Run& r : runs) {
        fnx::expert_fill::Span sp[3];
        check(fnx::expert_fill::read_spans(geo, r.e0, r.e1, sp) == 3, "4: a run the geometry can answer was refused");
        // every range stays inside the one mapping it came from: an advise across two mappings would name the gap
        check(sp[0].p >= m.g.data() && sp[0].p + sp[0].n <= m.g.data() + m.g.size(),
              "4: gate's range leaves the mapping");
        check(sp[1].p >= m.u.data() && sp[1].p + sp[1].n <= m.u.data() + m.u.size(), "4: up's range leaves the mapping");
        check(sp[2].p >= m.d.data() && sp[2].p + sp[2].n <= m.d.data() + m.d.size(), "4: down's range leaves the mapping");
        check(sp[0].n > 0 && sp[1].n > 0 && sp[2].n > 0, "4: a range of a run that reads bytes is empty");

        // the hull is tight: it starts on the first byte fill_row(e0) reads and ends one past the last of fill_row(e1-1)
        check(sp[0].p == m.g.data() + (size_t) r.e0 * kSrcMatGu + (size_t) kFf0 * kRbGu,
              "4: gate's range does not start where the run's first read starts");
        check(sp[0].p + sp[0].n == m.g.data() + (size_t) (r.e1 - 1) * kSrcMatGu + (size_t) kFf0 * kRbGu + kHalf,
              "4: gate's range runs past the run's last byte");
        check(sp[1].p == m.u.data() + (size_t) r.e0 * kSrcMatGu + (size_t) kFf0 * kRbGu,
              "4: up's range is not gate's range in the up tensor");
        check(sp[1].n == sp[0].n, "4: up's range is a different width than gate's");
        check(sp[2].p == m.d.data() + (size_t) r.e0 * kSrcMatDn + (size_t) kB0 * kTiBytes,
              "4: down's range does not start where the run's first gather starts");
        check(sp[2].p + sp[2].n ==
                  m.d.data() + (size_t) (r.e1 - 1) * kSrcMatDn + (size_t) (kNout - 1) * kSrcRowDn + (size_t) kB0 * kTiBytes +
                      kRbDn,
              "4: down's range runs past the run's last byte");

        // and the three ranges are enough: every row of the run, rebuilt out of them alone, is fill_row()'s row
        std::vector<uint8_t> bg(sp[0].p, sp[0].p + sp[0].n), bu(sp[1].p, sp[1].p + sp[1].n),
            bd(sp[2].p, sp[2].p + sp[2].n);
        for (long long e = r.e0; e < r.e1; ++e) {
            std::vector<char> want(kRowBytes, 0), got(kRowBytes, 'x');
            check(fnx::expert_fill::fill_row(geo, e, want.data()), "4: the run's own fill_row refused");
            const size_t de = (size_t) (e - r.e0);
            std::memcpy(got.data(), bg.data() + de * kSrcMatGu, kHalf);
            std::memcpy(got.data() + kHalf, bu.data() + de * kSrcMatGu, kHalf);
            for (int row = 0; row < kNout; ++row)
                std::memcpy(got.data() + kGs + (size_t) row * kRbDn, bd.data() + de * kSrcMatDn + (size_t) row * kSrcRowDn,
                            kRbDn);
            check(want == got, "4: a row rebuilt from the three ranges is not the row fill_row answered");
        }
    }
    verdict("t4 the hand-back covers the run's bytes and nothing else");
}

void t5_a_run_the_geometry_cannot_answer_is_refused_whole() {
    const Mats m = make_mats(23);
    fnx::expert_fill::RowGeo geo = make_geo(m);
    fnx::expert_fill::Span sp[3];

    // an empty or backwards run, and one past the last expert: never shortened silently
    check(fnx::expert_fill::read_spans(geo, 2, 2, sp) == 0, "4: a run of no experts answered ranges");
    check(fnx::expert_fill::read_spans(geo, 3, 2, sp) == 0, "4: a backwards run answered ranges");
    check(fnx::expert_fill::read_spans(geo, 0, kNexp + 1, sp) == 0, "4: a run past the last expert answered ranges");
    check(fnx::expert_fill::read_spans(geo, 5, 6, sp) == 0, "4: a run starting past the last expert answered ranges");
    check(fnx::expert_fill::read_spans(geo, -1, 2, sp) == 0, "4: a negative expert answered ranges");

    // a geometry that refused, and a caller with nowhere to put the answer
    fnx::expert_fill::RowGeo no = make_geo(m);
    no.ok = false;
    check(fnx::expert_fill::read_spans(no, 0, 2, sp) == 0, "4: a refused geometry answered ranges");
    check(fnx::expert_fill::read_spans(geo, 0, 2, nullptr) == 0, "4: no answer buffer was accepted");

    // a mapping one byte short of what the run needs is a refusal, not a shorter answer: the same rule fill_row
    // follows. "What the run needs" is the last byte the run reads plus one -- not the buffer's end, which is why a
    // mapping wider than the run may still be trimmed without refusing it.
    const size_t gu_need = (size_t) (kNexp - 1) * kSrcMatGu + (size_t) kFf0 * kRbGu + kHalf;
    const size_t dn_need =
        (size_t) (kNexp - 1) * kSrcMatDn + (size_t) (kNout - 1) * kSrcRowDn + (size_t) kB0 * kTiBytes + kRbDn;
    check(gu_need < m.g.size() && dn_need < m.d.size(), "4: the synthetic mappings hold no room to trim");
    fnx::expert_fill::RowGeo short_g = make_geo(m);
    short_g.g_end = m.g.data() + gu_need - 1;
    check(fnx::expert_fill::read_spans(short_g, 0, kNexp, sp) == 0, "4: a gate mapping a byte short answered ranges");
    check(fnx::expert_fill::read_spans(make_geo(m), 0, kNexp, sp) == 3,
          "4: the same run needs a mapping wider than the one above");
    check(fnx::expert_fill::read_spans(short_g, 0, kNexp - 1, sp) == 3,
          "4: a gate mapping a byte short refused a run it still fully covers");
    fnx::expert_fill::RowGeo short_d = make_geo(m);
    short_d.d_end = m.d.data() + dn_need - 1;
    check(fnx::expert_fill::read_spans(short_d, 0, kNexp, sp) == 0, "4: a down mapping a byte short answered ranges");
    check(fnx::expert_fill::read_spans(short_d, 0, kNexp - 1, sp) == 3,
          "4: a down mapping a byte short refused a run it still fully covers");
    fnx::expert_fill::RowGeo short_u = make_geo(m);
    short_u.u_end = m.u.data() + gu_need - 1;
    check(fnx::expert_fill::read_spans(short_u, 0, kNexp, sp) == 0, "4: an up mapping a byte short answered ranges");
    check(fnx::expert_fill::read_spans(short_u, 0, kNexp - 1, sp) == 3,
          "4: an up mapping a byte short refused a run it still fully covers");
    for (int i = 0; i < 3; ++i) {
        fnx::expert_fill::RowGeo gone = make_geo(m);
        if (i == 0) gone.g = nullptr;
        if (i == 1) gone.u = nullptr;
        if (i == 2) gone.d = nullptr;
        check(fnx::expert_fill::read_spans(gone, 0, kNexp, sp) == 0, "4: a mapping that is not there answered ranges");
    }

    // where the range arithmetic meets the page arithmetic: the synthetic row above is 1,304 bytes, narrower than a
    // page, so a hand-back of one synthetic row skips it rather than guessing at a partial page (model.cpp's drain
    // answers the same way). The measured model's rows are nothing like that -- 755,200 B narrowest, 1,331,200 B
    // widest -- so a cold layer, which is 512 rows per card, always has whole pages to hand back.
    std::uintptr_t at = 0;
    std::size_t len = 0;
    const std::uintptr_t kMapBase = 0x7f0000000000ull;   // a mapping's first byte is page aligned
    check(!fnx::seat::inner_pages(kMapBase, kRowBytes, PG, &at, &len),
          "4: a synthetic row narrower than a page answers a range");
    for (const size_t row : {(size_t) 755200, (size_t) 1331200}) {
        check(row > 8 * PG, "4: a measured row is narrower than eight pages");
        const size_t layer = row * 512;   // one layer, one card: the model's 512 experts, not the synthetic 5 above
        check(fnx::seat::inner_pages(kMapBase, layer, PG, &at, &len) && at == kMapBase && len == layer,
              "4: a measured layer's span does not come back as whole pages");
        check(fnx::seat::inner_pages(kMapBase + 1, layer, PG, &at, &len) && at == kMapBase + PG && len == layer - PG,
              "4: a measured layer that starts mid-page hands back a page it partly names");
    }
    verdict("t5 a run nobody can answer is refused whole, and no range is ever guessed");
}

// ---------------------------------------------------------------- 5. the idle refill's pending answer
void t6_the_refill_says_when_it_still_has_seats() {
    // off: the serve loop keeps the wait it always had, whatever else is true
    check(!fnx::seat::hydrate_pending(false, false, 4096, 24), "5: a run without a zero boot waits up for a refill");
    // asked once and unknown: seats exist, so come back for the next quiet boundary sooner
    check(fnx::seat::hydrate_pending(true, false, 4096, 0), "5: empty seats do not ask for another look");
    // a tick that seated rows has more of the same order to work through
    check(fnx::seat::hydrate_pending(true, false, 0, 24), "5: a tick that seated rows does not ask for another look");
    // done, or nothing left: back to the five seconds
    check(!fnx::seat::hydrate_pending(true, true, 4096, 24), "5: a refill that said it is done still asks to be woken");
    check(!fnx::seat::hydrate_pending(true, false, 0, 0), "5: a refill with no seats and no progress still asks to be woken");
    verdict("t6 the refill wakes the loop only while it has seats to fill");
}

}  // namespace

int main() {
    t1_the_pages_an_advise_may_be_told_about();
    t2_the_pressure_gate();
    t3_the_batch_a_pool_can_afford();
    t4_the_ranges_name_the_bytes_a_run_reads();
    t5_a_run_the_geometry_cannot_answer_is_refused_whole();
    t6_the_refill_says_when_it_still_has_seats();
    if (fails) {
        std::printf("zb_page_drain_test: %d FAIL\n", fails);
        return 1;
    }
    std::printf("zb_page_drain_test: all cases ok\n");
    return 0;
}
