// Step 8z generalized M2, on the CPU alone: the fill scratch's DMA lifetime rule (engine/src/split/src/fill_arena.hpp),
// the floors-first lock split (engine/src/split/src/memlock.hpp's plan_lock over fnx::mem::plan_lock_two_stage), and
// the host RAM planner's /proc readers (engine/src/tpopt/tp_opt.hpp's read_mem_snap and the parsers under it).
//
// What each half has to prove, and why a desk test can prove it:
//
//   * the ring. Under FNX_ZERO_BOOT the two roads that seat an expert (engine.cu's arena_refill and zero_hydrate) cut
//     a cold row into a host buffer and copy it to the card. arena_refill's copy is synchronous; zero_hydrate's is
//     cudaMemcpyAsync x 2 per row with no sync until the end of a batch of FNX_ZERO_BOOT_HYDRATE_ROWS (engine.cu:
//     1773-1775 and :1801-1802), so up to 2,048 transfers are live at once. One row of scratch would be overwritten
//     before the card read it. A GPU is not needed to see that: the "card" here is a queue of reads that happen when
//     the sync happens, which is exactly the ordering the rule is about -- and the same queue, run against a naive
//     one-buffer loop, reports the corruption the rule exists to prevent (check the naive control is NOT clean, or
//     the test proves nothing).
//
//   * the lock split. 8 GiB of lock account and a 27.14 GiB word-table pair used to hand 8.00 GiB to the PLE and
//     none of it to token_embd.weight, because memlock.hpp's rule is a prefix in parts order and model.cpp:2030-2035
//     puts the PLE first for measured reasons. A floor is the fix that keeps both measurements; the four budgets
//     below are the ones the design's table names, and the last one is the pre-M2 rule reproduced exactly.
//
//   * the readers. The four machines of logs/tmp/s8z_generalized_design_spec.md §2.3 cannot be wished into existence,
//     so they are injected: /proc/meminfo text, /proc/self/status text and a cgroup limit file go in as strings, and
//     the numbers that come out are the design's. The M1 review's point -- that the arithmetic and the read have to
//     be separable -- is what this file is made of.
#include "../src/fill_arena.hpp"
#include "../src/zero_boot.hpp"
#include "../src/memlock.hpp"

#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

namespace {

int fails = 0;

void check(bool ok, const std::string& what) {
    if (!ok) {
        ++fails;
        std::printf("  FAIL: %s\n", what.c_str());
    }
}

bool nearg(double got, double want) { return got > want - 0.011 && got < want + 0.011; }

const double MIB = 1.0 / 1024.0;
const double TOK = 322.1 * MIB;    // token_embd.weight, dims [2560, 248320] IQ4_XS
const double PLE = 27466.0 * MIB;  // per_layer_token_embd.weight, dims [160, 320001536] IQ4_NL

// ---------------------------------------------------------------- 1. the scratch's slot arithmetic
void the_ring_is_sized_by_the_model() {
    // the row this model cuts: 1,086,208 bytes (gu_e_stride 721,920 + down_e_stride 364,288 -- the same two strides
    // expert_fill.hpp's RowGeo carries, and what l3_pool.hpp maps a chunk per)
    const long long rb = 1086208;
    check(fnx::fill::scratch_mib_auto(56.0) == 128, "auto on a 56 GiB ceiling is the 128 MiB the design measured");
    check(fnx::fill::scratch_mib_auto(112.0) == 256, "a box twice the ceiling gets twice the ring, and drains half as often");
    check(fnx::fill::scratch_mib_auto(28.0) == 128, "a smaller box keeps the 128 MiB floor rather than a five-row ring");
    check(fnx::fill::scratch_mib_auto(4096.0) == 1024, "and 1 GiB is the ceiling auto never walks past");
    check(fnx::fill::scratch_mib_auto(0.0) == 128, "an unread box answers the measured number, not zero");

    const long long b128 = 128LL * 1024 * 1024;
    check(fnx::fill::arena_slots(b128, rb, 1024) == 123, "128 MiB of this row is 123 slots, so a 1,024-row batch drains 8 times");
    check(fnx::fill::arena_slots(b128, rb, 64) == 64, "a ring never holds more slots than one batch can put in flight");
    check(fnx::fill::arena_slots(4LL * 1024 * 1024, rb, 1024) == 8, "a ring smaller than eight rows is still eight rows wide");
    check(fnx::fill::arena_slots(b128, rb, 0) == 0, "a batch of no rows wants no ring at all");
    check(fnx::fill::arena_slots(0, rb, 1024) == 0, "and no bytes want no ring");
}

// ---------------------------------------------------------------- 2. the DMA lifetime rule, with the card as a queue
// one row, said as bytes: the pattern is a function of the row number, so a read that landed in a slot somebody
// had already refilled is a mismatch rather than a shrug
constexpr int kRowBytes = 4096;

void fill_row(char* at, long long row) {
    for (int i = 0; i < kRowBytes; ++i) at[i] = (char) ((row * 31 + i * 7 + 1) & 0x7f);
}

bool row_is(const char* at, long long row) {
    for (int i = 0; i < kRowBytes; ++i)
        if (at[i] != (char) ((row * 31 + i * 7 + 1) & 0x7f)) return false;
    return true;
}

unsigned long long fnv(const char* at) {
    unsigned long long h = 1469598103934665603ull;
    for (int i = 0; i < kRowBytes; ++i) {
        h ^= (unsigned char) at[i];
        h *= 1099511628211ull;
    }
    return h;
}

// The card: reads happen when the sync says they happen, from whatever the bytes are at that instant. A slot the host
// refilled before the card looked is read wrong here and nowhere else, which is why this is the test for the rule.
struct MockCard {
    struct Read {
        const char* src;
        long long row;
    };
    std::vector<Read> pending;
    std::vector<unsigned long long> hashes;   // what the card actually read, in order: the comparison's other side
    long long wrong = 0, reads = 0;

    void post(const char* src, long long row) { pending.push_back({src, row}); }
    void sync() {
        for (const Read& r : pending) {
            ++reads;
            hashes.push_back(fnv(r.src));
            if (!row_is(r.src, r.row)) ++wrong;   // the buffer was refilled under a transfer that had not read it
        }
        pending.clear();
    }
};

void sync_drain(void* user) { ((MockCard*) user)->sync(); }

// The road a build with the ring takes: take, cut, queue, publish; and at the batch end, fence / sync / settle.
void stream_with_the_ring(fnx::fill::Arena& ar, MockCard& card, int rows) {
    for (int row = 0; row < rows; ++row) {
        const int s = ar.take();
        if (s < 0) {
            ++fails;
            std::printf("  FAIL: the ring handed back no slot at row %d of %d\n", row, rows);
            return;
        }
        fill_row(ar.buf(s), row);
        ar.lock();
        card.post(ar.buf(s), row);   // the transfer, as the card will read it at the next sync
        ar.publish(s);
        ar.unlock();
    }
    const unsigned long long gen = ar.fence();   // before the wait, exactly as zero_hydrate does it
    card.sync();
    ar.settle(gen);
}

void the_ring_keeps_a_transfer_readable() {
    // (a) one slot, four rows: every row after the first has to wait for the card. Without the drain this is the
    //     corruption; with it, the ring blocks and drains, and nothing is read wrong.
    char buf[kRowBytes];
    MockCard card;
    fnx::fill::Arena ar;
    ar.open(buf, 1, kRowBytes, &sync_drain, &card);
    stream_with_the_ring(ar, card, 4);
    check(card.reads == 4 && card.wrong == 0, "one slot and four transfers: every row is read as itself");
    check(ar.drains() >= 1, "the ring drained itself rather than handing back an unread slot");
    check(ar.takes() == 4 && ar.published() == 4, "four slots taken, four transfers published");

    // (b) the same rows on the ring's own terms vs the synchronous road (one row at a time, synced at once). The
    //     hashes have to be identical: the ring is a lifetime rule, not a different set of bytes.
    MockCard sync_card, ring_card;
    for (int row = 0; row < 24; ++row) {
        fill_row(buf, row);
        sync_card.post(buf, row);
        sync_card.sync();   // cudaMemcpy: the copy is over when the call returns
    }
    char wide[kRowBytes * 3];
    fnx::fill::Arena wide_ar;
    wide_ar.open(wide, 3, kRowBytes, &sync_drain, &ring_card);
    stream_with_the_ring(wide_ar, ring_card, 24);
    check(sync_card.hashes.size() == ring_card.hashes.size() && ring_card.wrong == 0,
          "24 rows came through both roads with every row intact");
    bool same = sync_card.hashes.size() == ring_card.hashes.size();
    for (size_t i = 0; same && i < sync_card.hashes.size(); ++i) same = sync_card.hashes[i] == ring_card.hashes[i];
    check(same, "the asynchronous ring and the synchronous copy read byte-identical rows");

    // (c) the naive control, which is what a single-row scratch would have been: post and never drain, syncing only
    //     at the end. If this one is clean, the test above is measuring nothing.
    MockCard naive;
    for (int row = 0; row < 4; ++row) {
        fill_row(buf, row);
        naive.post(buf, row);
    }
    naive.sync();
    check(naive.reads == 4 && naive.wrong >= 3, "the same queue with no lifetime rule reads 3 of 4 rows wrong (the control)");

    // (d) an error path: a caller that took a slot and could not use it gives it back, and the next ask gets a slot
    //     with nothing left over. blocked() says whether a drain had to happen, so a leak would show as a blocked ring.
    fnx::fill::Arena one;
    one.open(buf, 1, kRowBytes, nullptr, nullptr);
    const int s0 = one.take();
    check(s0 >= 0, "a fresh ring answers a slot");
    check(one.take() < 0, "a ring with one reserved slot and no sync installed says so instead of reusing it");
    one.give_back(s0);
    check(one.take() == s0, "a slot given back is the next slot handed out, and nothing was drained for it");
    check(one.blocked() >= 1 && one.drains() == 0, "a refused take counts as blocked, and a ring with no sync never drains");

    // (e) the generation, said out loud: a fence before a wait must not free what a second caller published after it
    fnx::fill::Arena two;
    two.open(wide, 2, kRowBytes, nullptr, nullptr);
    const int a0 = two.take();
    two.lock();
    two.publish(a0);
    two.unlock();
    const unsigned long long gen = two.fence();
    const int a1 = two.take();
    two.lock();
    two.publish(a1);
    two.unlock();
    two.settle(gen);   // the wait this stand-in covers had happened before a1 was queued
    check(two.take() == a0, "settle() frees only what was in flight when the fence was taken");
    check(two.take() < 0, "... and the slot published after the fence is still somebody's transfer");
}

// ---------------------------------------------------------------- 3. two threads, one ring (the TSan case)
//
// arena_refill (engine.cu:3585's idle boundary) and zero_hydrate (its own worker) seat into the same card from
// different threads, so the ring's bookkeeping is the thing under test here -- and each thread checks the bytes of
// the slot it holds before anyone else can have it, so a reuse bug lands as a content mismatch rather than a shrug.
void two_threads_share_one_ring() {
    constexpr int kSlots = 8, kRows = 1000;
    std::vector<char> buf((size_t) kSlots * kRowBytes, 0);
    std::atomic<long long> drains{0};
    fnx::fill::Arena ar;
    auto count_sync = [](void* user) { ((std::atomic<long long>*) user)->fetch_add(1, std::memory_order_relaxed); };
    ar.open(buf.data(), kSlots, kRowBytes, +count_sync, &drains);

    std::atomic<long long> mismatches{0}, taken{0};   // two workers count into the same word
    auto worker = [&](int id) {
        for (int k = 0; k < kRows; ++k) {
            if ((k % 7) == 3) ar.drain();   // the wrap-around, from either thread, at an arbitrary moment
            const int s = ar.take();
            if (s < 0) continue;   // every slot is the other thread's: leave the seat empty, as both callers do
            taken.fetch_add(1, std::memory_order_relaxed);
            const long long row = (long long) id * 1000000 + k;
            fill_row(ar.buf(s), row);
            // while the slot is ours nobody else may hold it, so this is where a reuse bug has to show up
            if (!row_is(ar.buf(s), row)) mismatches.fetch_add(1, std::memory_order_relaxed);
            ar.lock();
            ar.publish(s);   // ... and it stays ours until a drain says the card has read it: no give_back here
            ar.unlock();
        }
    };
    std::thread t0(worker, 0), t1(worker, 1);
    t0.join();
    t1.join();
    check(mismatches.load() == 0, "two threads and a drainer: no slot was ever filled while somebody else held it");
    check(taken.load() >= 1500, "two threads through eight slots did the great majority of their rows (no livelock)");
    check(drains.load() >= 100, "the fence/sync/settle path ran hundreds of times under contention");
}

// ---------------------------------------------------------------- 4. the floors-first lock split
fnx::LockPart part(const char* name, const uint8_t* data, size_t nbytes, size_t floor_bytes) {
    fnx::LockPart p;
    p.name = name;
    p.data = data;
    p.nbytes = nbytes;
    p.floor_bytes = floor_bytes;
    return p;
}

// the page start to the end, which is the length memlock.hpp hands to plan_lock and to ::mlock
size_t span_from_page_start(const uint8_t* p, size_t n) {
    const uintptr_t a = (uintptr_t) p / 4096 * 4096;
    return (size_t) ((uintptr_t) p + n - a);
}

// A table's bytes do not matter to the split -- only the page-aligned span does -- so two offsets stand in for two
// mapped tensors, with the same unalignment a real gguf mapping has.
void the_lock_split_keeps_the_small_table() {
    // 20 MiB and 32 MiB stand in for the 26.82 GiB PLE and the 322.1 MiB token table: the split does not care how big
    // the tables are, only which of them the account runs out in front of -- and both stand-ins start inside a partial
    // page, the way a gguf mapping does, because that is where an off-by-a-page lock would hide.
    const size_t ple_b = 20u << 20, tok_b = 32u << 20;
    static std::vector<uint8_t> ple(ple_b + 4096, 0), tok(tok_b + 4096, 0);
    const uint8_t* pbase = ple.data() + 3;
    const uint8_t* tbase = tok.data() + 1;
    // the span plan_lock splits is the page start to the end, and where the page start falls depends on how the
    // allocator lined the vector up -- so it is measured here rather than assumed, exactly as memlock.hpp:170-174 does
    const size_t ple_span = span_from_page_start(pbase, ple_b), tok_span = span_from_page_start(tbase, tok_b);
    check(ple_span >= ple_b && ple_span < ple_b + 4096 && tok_span >= tok_b && tok_span < tok_b + 4096,
          "both stand-in tables really do start inside a partial page (the case an off-by-a-page lock would hide in)");

    std::vector<fnx::LockPart> parts = {part("ple", pbase, ple_b, 0), part("tok_embd", tbase, tok_b, tok_b)};
    fnx::LockEnv env;
    env.avail = UINT64_MAX;
    env.reserve = 0;
    std::vector<uint64_t> t;

    // an account the pair does not fit: 40 MiB against 52 MiB of tables. The floor is what changed, so this is the case.
    env.limit = 40ull << 20;
    uint64_t total = fnx::plan_lock(parts, env, t);
    check(t[1] >= (uint64_t) tok_b && t[1] <= (uint64_t) tok_b + 4096,
          "40 MiB of account, PLE first: token_embd still keeps the whole of its 32 MiB table (the floor, not the order)");
    check(t[0] >= (40ull << 20) - tok_b - 8192 && t[0] <= (40ull << 20) - tok_b + 8192,
          "... and the PLE takes exactly the 8 MiB the account has left, as the prefix rule has always handed it out");
    check(total <= (40ull << 20) + 8192, "the split never spends more than the account, page slack except");

    // the same account, the same order, and no floor: the pre-M2 answer, and the reason the floor exists
    std::vector<fnx::LockPart> plain = {part("ple", pbase, ple_b, 0), part("tok_embd", tbase, tok_b, 0)};
    fnx::plan_lock(plain, env, t);
    check(t[0] == ple_span, "no floor, PLE first: the PLE's whole 20 MiB goes first, exactly as memlock.hpp:161-177 ran");
    // the pre-M2 rule floors what each part may take to a whole page, so the second part lands on a page boundary
    // and the last bytes of the account stay unlocked -- reproduced here rather than rounded into the test
    const uint64_t rest = (40ull << 20) - ple_span;
    check(t[1] == rest / 4096 * 4096 && t[1] > rest - 4096,
          "... and token_embd gets the page-sized rest: a locked prefix of it, which is the 4 ms embed of an 8 GiB box");

    // an account under the floor: the floor is what the money buys, and nothing is overspent or thrown
    env.limit = 8ull << 20;
    total = fnx::plan_lock(parts, env, t);
    check(t[1] >= (8ull << 20) - 3 * 4096 && t[1] <= (8ull << 20) + 4096, "under the floor: the budget buys the floor and nothing else");
    check(t[0] == 0, "under the floor: the big table gets none of it, which is the point of protecting the small one");
    check(total <= (8ull << 20) + 8192, "an under-floor budget is not overspent");

    // an account the pair fits: everything locked, floors or not (the budget >= T case the design promises is unchanged)
    env.limit = 200ull << 20;
    fnx::plan_lock(parts, env, t);
    check(t[0] == ple_span && t[1] >= tok_span && t[1] <= tok_span + 4096, "a fitting account locks both tables whole, floor or no floor");
    env.limit = UINT64_MAX;
    fnx::plan_lock(parts, env, t);
    check(t[0] == ple_span && t[1] >= tok_span && t[1] <= tok_span + 4096,
          "an unlimited account locks both whole too: ~0 arithmetic is not a page-floored surprise");

    // a PLE-less model: one part, floor = the table, so the table is protected at any budget
    std::vector<fnx::LockPart> single = {part("tok_embd", tbase, tok_b, fnx::mem::tok_floor_bytes(tok_b))};
    env.limit = 40ull << 20;
    fnx::plan_lock(single, env, t);
    check(t[0] >= tok_span && t[0] <= tok_span + 4096, "a model with no PLE protects its token table whole, which is the 27b road");
    env.limit = 8ull << 20;
    fnx::plan_lock(single, env, t);
    check(t[0] >= (8ull << 20) - 3 * 4096 && t[0] <= (8ull << 20) + 4096,
          "and a smaller account buys as much of it as there is: a floor is a floor, not a reservation");

    // the floor's own ceiling, so a wider quantisation cannot ask for more protection than the plan can pay
    check(fnx::mem::tok_floor_bytes(337746637ull) == 337746637ull,
          "a table under 1 GiB floors at itself (this build: 322.1 MiB of IQ4_XS = 337,746,637 bytes)");
    check(fnx::mem::tok_floor_bytes(4ull << 30) == 1ull << 30, "a 4 GiB token table floors at 1 GiB, not at 4 (a Q8_0 build fits)");
    check(fnx::mem::tok_floor_bytes(0) == 0, "no table, no floor");
}

// ---------------------------------------------------------------- 5. the /proc readers, four machines injected
void the_planner_reads_a_box_it_has_never_seen() {
    // the 2026-12-31 probe's box, as /proc/meminfo says it: 61.0 GiB total, 20.9 GiB available straight after a
    // 24 GiB lock (logs/tmp/s8z_tier1_ple_oculink_probe.txt:23 -- the line that refused MLOCK=24 + L3=6144)
    const std::string meminfo =
        "MemTotal:       63963136 kB\nMemFree:         1048576 kB\nMemAvailable:   21915648 kB\nBuffers:  131072 kB\n";
    double total = 0, avail = 0;
    check(fnx::mem::parse_meminfo_gib(meminfo, total, avail), "meminfo text parses");
    check(nearg(total, 61.0) && nearg(avail, 20.9), "61.0 GiB total and 20.9 GiB available, in the units plan() wants");
    check(!fnx::mem::parse_meminfo_gib("SwapTotal: 8388608 kB\n", total, avail),
          "a meminfo with no MemTotal is an unread box, not a zero one");

    // 24.0 GiB locked + 0.4 GiB of anonymous + 0.1 GiB of shmem = 24.5 GiB of "ours", and the 44 GiB of VmRSS that
    // line also prints is mostly clean page cache -- which is exactly the number the old formula billed us for
    const std::string status =
        "Name:   strata-split-2\nVmLck:    25165824 kB\nVmRSS:    46137344 kB\nRssAnon:   419430 kB\n"
        "RssShmem:  104858 kB\nShmem:    2097152 kB\n";
    const unsigned long long lck = fnx::mem::parse_status_kib(status, "VmLck");
    const unsigned long long anon = fnx::mem::parse_status_kib(status, "RssAnon");
    const unsigned long long shm = fnx::mem::parse_status_kib(status, "RssShmem");
    check(lck == 25165824ull && anon == 419430ull && shm == 104858ull, "VmLck / RssAnon / RssShmem parse out of status text");
    const unsigned long long self = fnx::mem::self_nonreclaimable_bytes(lck, anon, shm);
    check(self == (25165824ull + 419430ull + 104858ull) * 1024ull,
          "self is lock + anon + shmem = 24.5 GiB: VmRSS's 44 GiB of clean cache is not anybody's debt (the review's point)");
    check(fnx::mem::parse_status_kib(status, "VmPeak") == 0, "a key the status text does not have reads as zero, not as garbage");
    check(fnx::mem::parse_status_kib("VmLck:  n/a kB\n", "VmLck") == 0, "and a value that is not a number reads as zero too");

    check(fnx::mem::parse_limit_bytes_gib("max\n") < 0, "cgroup memory.max = max is no cap");
    check(fnx::mem::parse_limit_bytes_gib("18446744073709551615\n") < 0, "a v1 unlimited is not a cap either");
    check(nearg(fnx::mem::parse_limit_bytes_gib("60129542144\n"), 56.0), "a 56 GiB scope reads as 56.0 GiB");

    // ---- machine A, the probe's, with the operator's 24 GiB and 6,144 MiB a card named: the refusal has to be gone
    fnx::mem::MemSnap a;
    a.mem_total_gib = 61.0;
    a.mem_avail_gib = 20.9;
    a.self_nonreclaimable_gib = (double) self / (double) fnx::mem::kPlanGib;
    a.cgroup_mem_max_gib = 56.0;
    fnx::mem::PlanEnv ea;
    ea.cap_gib = 56.0;
    ea.mlock_gib = 24.0;
    ea.l3_cap_mib = 6144.0;
    fnx::mem::ModelSnap ma;
    ma.tok_embd_gib = TOK;
    ma.ple_gib = PLE;
    ma.ncard = 2;
    const fnx::mem::Plan pa = fnx::mem::plan(a, ma, ea);
    check(pa.known, "machine A reads as a machine");
    check(nearg(pa.room, 40.4), "room 40.4 GiB: 56.0 minus the 15.6 GiB of strangers, our own 24 GiB lock not among them");
    check(nearg(pa.need, 38.24), "need 38.24 = 24.00 tables + 12.0 pools + 2.24 anonymous");
    check(!pa.refused, "MLOCK=24 + FNX_L3_CAP_MIB=6144 boots inside the 56 GiB scope (the probe refused it)");
    check(pa.left > 2.0 && pa.left < 2.3, "and it leaves 2.1 GiB of room, which is the answer the design's table predicts");

    // the same snapshot through the expression the boot used before: the refusal, reproduced from the same numbers
    const double old_allow = a.mem_avail_gib < (ea.cap_gib - (a.mem_total_gib - a.mem_avail_gib))
                                 ? a.mem_avail_gib
                                 : ea.cap_gib - (a.mem_total_gib - a.mem_avail_gib);
    check(nearg(old_allow, 15.9), "the old allowance reads 15.9 on the very snapshot the probe printed it on");
    check(old_allow < 38.24, "and that is why the same boot it refused fits: 38.24 needed, 15.9 'left'");

    // ---- machines B / C / D of the design's table, with the planner's own auto answers
    struct Case {
        const char* name;
        double total, avail, self, cgroup, cap, tok, ple;
        int ncard;
        double want_room, want_l3, want_mlock;
    } cases[] = {
        {"B 128 GiB / 112 cap / PLE, 2 cards", 128.0, 120.0, 4.0, 112.0, 112.0, TOK, PLE, 2, 108.0, 24.0, TOK + PLE},
        {"C 32 GiB / 28 cap / no PLE, 1 card", 32.0, 28.0, 2.0, 28.0, 28.0, 0.32, 0.0, 1, 26.0, 8.4, 0.32},
        {"D 64 GiB / 56 cap / no PLE, 1 card", 64.0, 58.0, 3.0, 56.0, 56.0, 0.32, 0.0, 1, 53.0, 16.8, 0.32},
    };
    for (const Case& c : cases) {
        fnx::mem::MemSnap m;
        m.mem_total_gib = c.total;
        m.mem_avail_gib = c.avail;
        m.self_nonreclaimable_gib = c.self;
        m.cgroup_mem_max_gib = c.cgroup;
        fnx::mem::PlanEnv e;
        e.cap_gib = c.cap;
        e.mlock_gib = -1.0;   // auto
        e.l3_cap_mib = -1.0;  // auto
        fnx::mem::ModelSnap md;
        md.tok_embd_gib = c.tok;
        md.ple_gib = c.ple;
        md.ncard = c.ncard;
        const fnx::mem::Plan p = fnx::mem::plan(m, md, e);
        check(p.known && !p.refused, std::string(c.name) + ": auto answers a boot that starts");
        check(nearg(p.room, c.want_room), std::string(c.name) + ": the design's room, from the injected meminfo");
        check(nearg(p.l3_total, c.want_l3), std::string(c.name) + ": the pool bound auto grows to once the tables fit");
        check(nearg(p.mlock, c.want_mlock), std::string(c.name) + ": the word tables are protected whole when they fit");
        check(p.l3_per_card > 0.0 && p.l3_per_card * (double) c.ncard <= p.l3_total + 0.001,
              std::string(c.name) + ": the bound is stated per card, the way FNX_L3_CAP_MIB reads it");
        const std::string line = fnx::mem::plan_line(p);
        check(line.find("fnx: plan:") == 0 && line.find("room") != std::string::npos,
              std::string(c.name) + ": the boot's one line says where the numbers came from");
    }

    // ---- the operator's words: auto is auto, a number is a number, junk is the standing default
    ::setenv("FNX_L3_CAP_MIB", "auto", 1);
    check(fnx::mem::plan_env_num("FNX_L3_CAP_MIB", nullptr, -7.0) == -1.0, "\"auto\" asks the planner");
    ::setenv("FNX_L3_CAP_MIB", "AUTO", 1);
    check(fnx::mem::plan_env_num("FNX_L3_CAP_MIB", nullptr, -7.0) == -1.0, "\"AUTO\" is the same word");
    ::setenv("FNX_L3_CAP_MIB", "6144", 1);
    check(fnx::mem::plan_env_num("FNX_L3_CAP_MIB", nullptr, -7.0) == 6144.0, "a number is the number the operator typed");
    ::setenv("FNX_L3_CAP_MIB", "autostart", 1);
    check(fnx::mem::plan_env_num("FNX_L3_CAP_MIB", nullptr, -7.0) == -7.0, "\"autostart\" is junk, and junk keeps the default");
    ::setenv("FNX_L3_CAP_MIB", "", 1);
    check(fnx::mem::plan_env_num("FNX_L3_CAP_MIB", "STRATA_TP_L3_CAP", -7.0) == -7.0, "an empty value is unset, not zero");
    ::unsetenv("FNX_L3_CAP_MIB");
    ::setenv("STRATA_TP_MLOCK_MAX_GIB", "", 1);
    ::setenv("FNX_MLOCK_MAX_GIB", "24", 1);
    check(fnx::mem::plan_env_num("STRATA_TP_MLOCK_MAX_GIB", "FNX_MLOCK_MAX_GIB", -1.0) == 24.0,
          "the launcher's name falls through to the engine's, the way every other knob does");
    ::unsetenv("STRATA_TP_MLOCK_MAX_GIB");
    ::unsetenv("FNX_MLOCK_MAX_GIB");
}

// The seat arithmetic of the 2026-12-31 8010 warm pass, reproduced and then given room. prefill.cu sizes a stage to
// the widest layer's non-resident rows (pf_stage_bytes:1310-1331) and counts its seats as cap = stage_bytes / row
// (:1738), while the rows past those seats go into a page-locked buffer reserved by overflow_reserve (zero_boot.hpp
// :116-131) as exactly (NEXP - cap) rows. Put together -- and the boot's own two printed figures say it happened,
// "stages of 362 MiB" and "keeps a 206 MiB page-locked overflow stage" -- a 512-row layer fills every seat of both
// rooms with nothing left over: 326 + 186. The plan named no refusal (prefill.cu:1849-1886 would have printed
// "has no readable copy at a zero boot"), so the table was exactly tight, and the process then died with a WRITE
// fault inside libc memmove at a destination that was already outside a mapping (journal "segfault at 789a659b8600
// ... error 6" and "...7409e00 ... error 6", once per card). One row of room behind the promise is the fix that
// cannot move a seat: the promise still counts the same rows, only the mapping is wider than it.
void the_flush_seat_has_room_behind_it() {
    const long long kNexp = 512;
    const size_t kRows = 48;
    // three rows: a clean MiB, the figure this model's pools measure (8,191 MiB / 7,366 ready rows), and the stride
    // figure the grow launcher quotes for the same model's fill scratch
    for (const size_t row : {std::size_t(1048576), std::size_t(1165875), std::size_t(1086208)}) {
        std::vector<size_t> rows(kRows, row);
        const size_t stage = 326 * row;                       // sized to exactly the widest layer's cold rows
        const size_t cap = stage / row;                       // prefill.cu:1738's seat count
        const size_t want = fnx::seat::overflow_reserve(stage, rows, kNexp);
        check(cap + want / row == (size_t) kNexp, "the two promises seat one layer exactly: cap + tail = NEXP, flush");
        check(want == (size_t) (kNexp - cap) * row, "and the reserve is exactly the tail's bytes, with no room");

        const size_t slack = fnx::seat::seat_slack_bytes(rows, 1);
        check(slack == row, "FNX_ZB_SEAT_SLACK_ROWS=1 leaves one row of the widest layer");
        // the last seat the table can hand out, and the write that fills it
        const size_t last_seat = want - row;                  // prefill.cu:1832 admits j while (j+1)*row <= want
        check(last_seat + row == want, "without slack that write ends flush against the end of the mapping");
        check(want + slack >= last_seat + row + 1, "with slack the same write, plus a byte, is inside the mapping");
        check(fnx::seat::seat_slack_bytes(rows, 0) == 0, "slack 0 is the byte count every build until now allocated");
    }

    // the clamp, and the layer list the price is read from
    check(fnx::seat::clamp_seat_slack(-5) == 0 && fnx::seat::clamp_seat_slack(0) == 0, "0 or less asks for no room");
    check(fnx::seat::clamp_seat_slack(1) == 1 && fnx::seat::clamp_seat_slack(64) == 64, "1..64 as named");
    check(fnx::seat::clamp_seat_slack(999) == 64, "an absurd number is clamped, not trusted");
    std::vector<size_t> mixed = {1024, 4096, 2048};
    check(fnx::seat::seat_slack_bytes(mixed, 2) == 8192, "rows price the WIDEST layer, because that is the widest seat");
    std::vector<size_t> none;
    check(fnx::seat::seat_slack_bytes(none, 3) == 0, "an unnamed layer list asks for nothing");
    std::vector<size_t> zeros(kRows, 0);
    check(fnx::seat::seat_slack_bytes(zeros, 4) == 0, "layers no pass reads need no room");
}

}  // namespace

int main() {
    std::printf("generalized_m2_test:\n");
    the_ring_is_sized_by_the_model();
    the_ring_keeps_a_transfer_readable();
    two_threads_share_one_ring();
    the_lock_split_keeps_the_small_table();
    the_planner_reads_a_box_it_has_never_seen();
    the_flush_seat_has_room_behind_it();
    if (fails) {
        std::printf("generalized_m2_test: %d FAILURE(S)\n", fails);
        return 1;
    }
    std::printf("generalized_m2_test: ok (0 failures)\n");
    return 0;
}
