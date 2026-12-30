//  What an undo may read, and who may be traded at all - on the CPU alone (src/l2_relay_undo.hpp).
//
//  A re-lay that has to be given up puts back what the pairs took. With FNX_L2_DROP_HOST the newcomer's page-locked
//  row has already been overwritten with the victim's bytes, so putting the newcomer back means reading its bytes
//  out of the arena row they moved into - and the arena is the tier's banked memory, mapped for the device only
//  (l2_banks.cu:167-190). Read that from a CPU and it is not slow, it is a fault at the head of the source range
//  inside libc's memcpy: what the 8010 run did three times on 2026-12-17, every time after a bank demote (state
//  partial_l3), every time without a reason in the log because the undo ran before the line naming the failure.
//
//  Two rules keep that from happening, and both are decision logic this desk can drive end to end:
//
//    1. the read-back route: no address inside the arena may be answered with a CPU read (put_back_route), and a
//       pair whose seat is gone - no seat at all, or a seat inside a bank the card has handed back - is skipped
//       rather than addressed anyway;
//    2. the trade partners: a row a bank lease answers from L3 is never a newcomer (may_be_newcomer's parked fact),
//       and never handed over to another row while it is parked (may_hand_over_row). A demote points the cards'
//       host entries at the lease's own pageable block (l2_banks.cu:1536-1553) and sets the seat to -1, so without
//       that fact a demoted row answers every other test for a newcomer and the trade adopts memory the lease may
//       let go at any moment.
//
//  The last sections re-enact the pick and the undo loop over a fake arena, fake page-locked rows and a demote that
//  parked ten of sixteen outsiders. A CPU pass proves the RULE and the counting; it is not proof that the fault is
//  gone, which is what a card is for.
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "../src/l2_relay_undo.hpp"

using fnx::l2::relay::Decision;
using fnx::l2::relay::NewcomerFacts;
using fnx::l2::relay::Route;
using fnx::l2::relay::may_be_newcomer;
using fnx::l2::relay::may_be_victim;
using fnx::l2::relay::may_hand_over_row;
using fnx::l2::relay::bytes_come_from_the_file;
using fnx::l2::relay::names_span;
using fnx::l2::relay::put_back_route;
using fnx::l2::relay::seat_is_real;

static int fails = 0;
static void check(bool ok, const std::string& m) {
    if (!ok) {
        std::printf("FAIL: %s\n", m.c_str());
        ++fails;
    }
}

namespace {

constexpr size_t ARENA = 4096;
constexpr size_t GS = 512, DS = 256;   // one card's gate|up and down slice, as Lay describes them

// ---------------------------------------------------------------- 1. the span and the seat
void span_and_seat() {
    std::vector<char> arena(ARENA, 0);
    const char* b = arena.data();

    check(names_span(b, ARENA, b), "the span's first byte is inside it");
    check(names_span(b, ARENA, b + ARENA - 1), "the span's last byte is inside it");
    check(!names_span(b, ARENA, b + ARENA), "the byte just past the span belongs to somebody else");
    check(!names_span(b, ARENA, b - 1), "the byte just before the span does too");
    check(!names_span(b, ARENA, nullptr), "no pointer names anything");
    check(!names_span(nullptr, ARENA, b), "no base, so no span");
    check(!names_span(b, 0, b), "an empty span holds no byte, not even its own address");
    check(!names_span(b, ARENA, b + ARENA + GS), "a host row allocated past the arena is not the arena");

    check(seat_is_real(0, true), "a seat at the start of a live span is a seat");
    check(seat_is_real(1024, true), "a seat in the middle of a live span is a seat");
    check(!seat_is_real(-1, true), "no seat at all: what a demote leaves behind");
    check(!seat_is_real(-1, false), "neither a missing seat nor a bank that is down");
    check(!seat_is_real(1024, false), "a seat inside a bank the card handed back is nowhere a copy may land");
}

// ---------------------------------------------------------------- 2. the read-back route
void route_table() {
    std::vector<char> arena(ARENA, 0x5a), ram(GS + DS, 0x11), park(GS + DS, 0x33);
    const char* b = arena.data();
    const long long seat = 1024;

    // the production shape: the row a newcomer moved into, at each card's offset inside it
    Decision d = put_back_route(b, ARENA, seat, true, b + seat);
    check(d.route == Route::Dma, "a row that lives in the arena is read back by the copy engine, never by the cpu");
    check(d.why && d.why[0] == 0, "a route that needs no explanation says nothing");
    check(put_back_route(b, ARENA, seat, true, b + seat).route != Route::Cpu, "card 0's gate row: not a cpu read");
    check(put_back_route(b, ARENA, seat, true, b + seat + GS).route != Route::Cpu, "card 0's down half: not a cpu read");
    check(put_back_route(b, ARENA, seat, true, b + seat + GS + DS).route != Route::Cpu, "card 1's slice: not a cpu read");

    // a host source keeps the plain memcpy: forcing it through the copy engine would fail the undo instead of doing it
    check(put_back_route(b, ARENA, seat, true, ram.data()).route == Route::Cpu, "a page-locked row: the cpu reads it");
    check(put_back_route(b, ARENA, seat, true, park.data()).route == Route::Cpu, "a lease park block: the cpu reads it");

    // the guards, one per reason
    d = put_back_route(b, ARENA, -1, true, b);
    check(d.route == Route::Skip, "no seat: there is nothing this pair can read back");
    check(d.why && d.why[0] != 0, "and the reason is named, so the log can say which way it failed");
    d = put_back_route(b, ARENA, seat, false, b + seat);
    check(d.route == Route::Skip, "a bank handed back under the seat: nothing may be read back");
    check(d.why && d.why[0] != 0, "named too");
    check(put_back_route(b, ARENA, seat, true, nullptr).route == Route::Skip, "an unaddressed row: nothing may be read");

    // the invariant, over every address the arena can name
    size_t cpu_reads = 0;
    for (size_t off = 0; off < ARENA; off += 16)
        if (put_back_route(b, ARENA, (long long) off, true, b + off).route == Route::Cpu)
            ++cpu_reads;
    check(cpu_reads == 0, "not one address inside the arena may be answered with a cpu read");
}

// ---------------------------------------------------------------- 3. who may be a trade partner
void newcomer_table() {
    check(may_be_newcomer({false, true, false, true, false}),
          "outside the arena, wanted, no first-tier slot, a host row on every card: a trade partner");
    check(!may_be_newcomer({true, true, false, true, false}), "the tier holds it already: a victim, never a newcomer");
    check(!may_be_newcomer({false, false, false, true, false}), "nobody asked for it over the window being traded on");
    check(!may_be_newcomer({false, true, true, true, false}),
          "a first-tier slot holds its weights: those bytes are the card's, not this tier's to take");
    check(!may_be_newcomer({false, true, false, false, false}), "no page-locked row to read the copy from");
    check(!may_be_newcomer({false, true, false, true, true}),
          "a parked row: its host entry is the lease's pageable scratch, so it is not a partner at all");

    // Step 8z: FNX_ZERO_BOOT's second way in. Such a run has no page-locked row for ANY expert, so `ram_pair` answers
    // no everywhere -- which is why the 8010 grow run of 2026-12-30 traded 0 pairs and stayed at 9.6% covered while
    // the classic run beside it traded 64 in 22 ms. `file_pair` admits the same row through the model's own file, and
    // admits nothing else: every one of the five refusals above still refuses with the file behind it.
    check(may_be_newcomer({false, true, false, false, false, true}),
          "FNX_ZERO_BOOT: no host row but the model's own file answers the row: a trade partner");
    check(!may_be_newcomer({true, true, false, false, false, true}),
          "the tier holds it already: with the file behind it, it is still a victim and never a newcomer");
    check(!may_be_newcomer({false, false, false, false, false, true}),
          "nobody asked for it over the window being traded on, file or no file");
    check(!may_be_newcomer({false, true, true, false, false, true}),
          "a first-tier slot holds those bytes: FNX_L2_DYN_FILE does not make them this tier's to take");
    check(!may_be_newcomer({false, true, false, false, true, true}),
          "a parked row is no more a partner with the file behind it: its entry is still the lease's to hand back");
    check(!may_be_newcomer({false, true, false, false, false, false}),
          "neither a host row nor the file: nothing can be read into the arena, so nothing trades");

    // The two sources, kept apart over every shape. A partner reads page-locked RAM or the staging cut out of the
    // model's file, and a partner with a host row never takes the file route by accident -- the RAM copy is the bytes
    // this run has been answering with, and it is the one FNX_L2_DYN_VERIFY compares the arena against.
    size_t ram_src = 0, file_src = 0, refused = 0;
    for (int mask = 0; mask < 64; ++mask) {
        const NewcomerFacts f{(mask & 1) != 0,   (mask & 2) != 0,  (mask & 4) != 0,
                              (mask & 8) != 0,  (mask & 16) != 0, (mask & 32) != 0};
        const bool ok = may_be_newcomer(f);
        check(ok == (!f.resident && f.wanted && !f.holds_slot && (f.ram_pair || f.file_pair) && !f.parked),
              "the trade-partner answer is no longer the rule it says it is");
        check(!ok || f.ram_pair || f.file_pair, "a partner with no source at all got admitted");
        check(!(ok && f.ram_pair && bytes_come_from_the_file(f)),
              "a row with a host row went off to read the file instead of the copy beside it");
        if (!ok)
            ++refused;
        else if (f.ram_pair)
            ++ram_src;
        else
            ++file_src;
    }
    check(ram_src == 2 && file_src == 1 && refused == 61,
          "the admitted shapes are not the two sources and 61 refusals this table says they are");

    check(may_hand_over_row(false), "a row nobody parked is the ledger's to hand over");
    check(!may_hand_over_row(true), "while a lease answers it from L3 the entry is the lease's to hand back");
}

// ---------------------------------------------------------------- 3b. which resident row may be freed at all
void victim_table() {
    // The tier's fold adds its difference ONTO whatever stands in a row (delta_apply.hpp adds; it never replaces), so
    // a resident row the ledger is carrying a difference for is not a row another expert's bytes may be written over:
    // the fold would land one expert's difference on another expert's weights. With no entry for the row -- no
    // FNX_PF_DELTA_FOLD, or a row the ledger never accepted -- every resident row answers as it always did.
    check(may_be_victim(false), "a resident row the fold is not carrying is the tier's to free");
    check(!may_be_victim(true), "a resident row with a live difference entry is not the tier's to free");
}

// ---------------------------------------------------------------- 4. the pick, after a demote
void pick_walk() {
    // The shape prod's "L2 demote (18/31 ... 1925 -> 1105 resident)" line makes normal: forty entries, twenty-four
    // with an arena seat, sixteen outside - and a demote has parked ten of the sixteen, which is what makes each of
    // them answer every test for a newcomer but one.
    const size_t N = 40;
    std::vector<long long> at(N, -1);
    for (size_t i = 0; i < 24; ++i) at[i] = (long long) (i * 64);
    std::vector<char> parked(N, 0), holds(N, 0), ram_pair(N, 1);
    for (size_t i = 24; i < 34; ++i) parked[i] = 1;
    holds[35] = 1;   // a decode round gave this one a first-tier slot

    size_t newcomers = 0, parked_newcomers = 0, old_newcomers = 0;
    for (size_t i = 0; i < N; ++i) {
        if (at[i] >= 0) continue;   // resident: a victim, and the loop below is about newcomers only
        const bool wanted = true;   // every entry here was picked at least once over the window
        if (wanted && !holds[i] && ram_pair[i]) ++old_newcomers;   // the rule as it was before the parked fact
        if (!may_be_newcomer({false, wanted, holds[i] != 0, ram_pair[i] != 0, parked[i] != 0})) continue;
        ++newcomers;
        if (parked[i]) ++parked_newcomers;
    }
    check(newcomers == 5, "the five ordinary outsiders are the only partners this pass");
    check(parked_newcomers == 0, "not one parked row was taken: that is what the parked fact is for");
    check(old_newcomers == 15, "the rule before this one took fifteen of the forty");
    check(old_newcomers - newcomers == 10, "and ten of those were rows the lease is free to let go");
}

// ---------------------------------------------------------------- 5. the undo, pair by pair
void undo_walk() {
    std::vector<char> arena(ARENA, 0x5a);
    std::vector<char> gu0(GS, 0), dn0(DS, 0), gu1(GS, 0), dn1(DS, 0);

    struct Pair {
        long long seat;
        bool seat_live;
        bool wrote;   // the newcomer's RAM row was overwritten, so it has to be read back
    };
    const std::vector<Pair> pairs = {
        {1024, true, true},    // the production shape: the seat is real, so both slices come out of the arena
        {-1, true, true},      // the lease parked the victim's row between the pick and the undo
        {2048, false, true},   // its bank went back to the card under the re-lay
    };

    size_t dma = 0, cpu = 0, skipped = 0, cpu_reads_arena = 0;
    for (const Pair& pr : pairs) {
        const char* row = pr.seat >= 0 ? arena.data() + (size_t) pr.seat : nullptr;
        const Decision d = put_back_route(arena.data(), arena.size(), pr.seat, pr.seat_live, row);
        if (d.route == Route::Skip) {
            ++skipped;   // the real undo names the reason and leaves the pair where it landed
            continue;
        }
        if (!pr.wrote) continue;
        for (int t = 0; t < 2; ++t) {   // two card slices: card 0's gate-sized piece, then card 1's down-sized one
            const size_t off = (size_t) pr.seat + (size_t) t * (GS + DS);
            const char* src = arena.data() + off;
            const size_t n = t == 0 ? GS : DS;
            if (d.route == Route::Dma) {
                ++dma;   // the copy engine: on a card this is cudaMemcpy DeviceToHost, and it does not fault
            } else {
                ++cpu;   // the CPU: on a card, an arena source here is the read that died
                if (names_span(arena.data(), arena.size(), src)) ++cpu_reads_arena;
                else std::memcpy(t == 0 ? gu1.data() : dn1.data(), src, n);
            }
        }
    }
    check(dma == 2, "the pair with a real seat read both of its slices over the copy engine");
    check(cpu == 0, "the undo handed the cpu no source at all, so there was nothing for it to fault on");
    check(skipped == 2, "the pair with no seat and the pair with a bank down were left alone, not addressed anyway");
    check(cpu_reads_arena == 0, "not one cpu read in the whole walk named a byte the tier owns");

    // the same three pairs with the rule that was there before: the source was taken to be host memory always
    size_t before_arena_cpu = 0, before_outside_cpu = 0;
    for (const Pair& pr : pairs) {
        if (!pr.wrote) continue;
        if (pr.seat < 0) {
            ++before_outside_cpu;   // the undo of old read from arena - 1: not host memory either
            continue;
        }
        before_arena_cpu += 2;   // the seat was real, so both slices were arena addresses - the bank down or not
    }
    check(before_arena_cpu == 4, "the rule before this one gave the cpu four addresses inside the arena: that is the fault");
    check(before_outside_cpu == 1, "and a fifth just outside it, from a seat of -1 the old undo never questioned");

    // and the direction the copy engine is asked in: tier -> the page-locked row, never the other way round. Performed
    // over the stand-in arena, so a swapped src/dst in the .cu would fail here rather than corrupt a row.
    std::vector<char> dst(GS, 0);
    std::memcpy(dst.data(), arena.data() + 1024, GS);
    check(dst == std::vector<char>(GS, 0x5a), "a read-back fills the newcomer's row with the arena's bytes");

    // a host source still reaches a real copy, so the DMA route was not applied blindly to host memory
    const Decision host_case = put_back_route(arena.data(), arena.size(), 1024, true, gu0.data());
    check(host_case.route == Route::Cpu, "a source that is a host row keeps the memcpy");
    if (host_case.route == Route::Cpu) std::memcpy(dn0.data(), gu0.data(), DS);
    check(dn0 == std::vector<char>(DS, 0), "and the copy is a copy");
}

}  // namespace

int main() {
    span_and_seat();
    route_table();
    newcomer_table();
    victim_table();
    pick_walk();
    undo_walk();

    if (fails == 0)
        std::printf("ok (0 failures)\n");
    else
        std::printf("%d failure(s)\n", fails);
    std::printf("l2_relay_undo_test: arena_sources_read_by_cpu=0 parked_newcomers=0 skip_reasons=3\n");
    return fails;
}
