//  FNX_ZERO_BOOT's cold body pool: one row, one builder, a fixed bound, and every row byte the file would have given
//  (src/l3_pool.hpp).
//
//  A zero boot leaves the routed experts at nothing, so the first ask for one has to answer from somewhere. That
//  somewhere is a page-locked host pool with a fixed upper bound, mapped a chunk at a time on first need, and filled
//  from the model's own file through expert_fill::fill_row. Four things about it cannot be proved on a card, only
//  next to one -- the engine's boot path is where they matter and a desk is where they can be repeated -- so the pool
//  is host-only and the file is injected:
//
//    1. the state machine. ABSENT -> BUILDING -> READY, claimed with a CAS before a byte is read, published with the
//       bytes first and the address and READY after. A desk watches the states from the outside and reads the order
//       back; nothing may see a half-filled row.
//    2. one builder per row. Eight threads that race into the same cold expert fill it exactly once: the winner
//       builds, the rest wait or re-read, and every one of them gets the same address holding the same bytes.
//    4. the bytes are the file's own. A pool built over expert_fill's slicing answers the same row that fill_row()
//       called straight into a stage buffer answers, which is what the prompt pass does when it cuts a cold expert
//       into its streaming slot instead of routing it through a RAM copy first. If those two ever disagree, a
//       zero-boot prompt weights one token with one expert and decodes the next with another.
//    3. the bound. A row is taken from the free list, else from a victim nobody is holding (least recently touched),
//       else from a fresh chunk, else the ask is refused -- and a refused row stays ABSENT, so it can still be built
//       later. A row the caller is holding can never be given away, and a dropped row comes back byte for byte,
//       because its only owner is the file.
//
//  Nothing here reaches a GPU: the chunks come from aligned_alloc, the rows come from a rule, and every case is
//  graded against bytes a formula predicts.
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

#include "../src/expert_fill.hpp"
#include "../src/l3_pool.hpp"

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

constexpr std::size_t kRow = 4096;
constexpr int kExperts = 64;

// a row the file could have written: predictable from (expert, offset) and different for any pair of experts, so a
// wrong row, a torn row, or a row that changed under a reader cannot pass
unsigned char want_byte(int expert, std::size_t j) {
    return (unsigned char) ((unsigned) (expert * 31 + 7) * 2654435761u >> ((j % 4) * 8) ^ (j * 7 + 5));
}

bool matches(const char* p, int expert, const std::string& where) {
    if (!p) {
        check(false, where + ": no address to read");
        return false;
    }
    for (std::size_t j = 0; j < kRow; ++j) {
        if ((unsigned char) p[j] != want_byte(expert, j)) {
            check(false, where + ": byte " + std::to_string(j) + " is " + std::to_string((int) (unsigned char) p[j]) +
                             ", the source's row for expert " + std::to_string(expert) + " has " +
                             std::to_string((int) want_byte(expert, j)));
            return false;
        }
    }
    return true;
}

// the injected file
struct Src {
    std::atomic<int> fills{0};       // every ask, refused ones included
    int max_expert = kExperts;       // above this the tensors hold nothing
    std::size_t rb = kRow;
    std::atomic<int> delay_us{0};    // stand in for a cold read from the mapping
    std::atomic<int> fail_expert{-1};
};
std::size_t sb_row_bytes(void* ud) { return ((Src*) ud)->rb; }
bool sb_fill(void* ud, int e, char* dst) {
    Src* s = (Src*) ud;
    s->fills.fetch_add(1, std::memory_order_relaxed);
    if (e < 0 || e >= s->max_expert) return false;
    if (s->fail_expert.load(std::memory_order_relaxed) == e) return false;
    const int d = s->delay_us.load(std::memory_order_relaxed);
    if (d > 0) std::this_thread::sleep_for(std::chrono::microseconds(d));
    for (std::size_t j = 0; j < s->rb; ++j) dst[j] = (char) want_byte(e, j);
    return true;
}

// the injected page-locked allocator: chunks counted, and able to say no
struct Al {
    std::atomic<int> calls{0}, live{0}, limit{-1};
    std::size_t total = 0;
};
void* al_alloc(void* ud, std::size_t bytes) {
    Al* a = (Al*) ud;
    a->calls.fetch_add(1, std::memory_order_relaxed);
    if (a->limit.load(std::memory_order_relaxed) >= 0 && a->live.load(std::memory_order_relaxed) >= a->limit) return nullptr;
    const std::size_t up = (bytes + 63) / 64 * 64;  // the pool asks for 16-byte memory; hand it more than that
    void* p = std::aligned_alloc(64, up);
    if (p) {
        a->live.fetch_add(1, std::memory_order_relaxed);
        a->total += bytes;
    }
    return p;
}
void al_free(void* ud, void* p, std::size_t) {
    Al* a = (Al*) ud;
    if (!p) return;
    a->live.fetch_sub(1, std::memory_order_relaxed);
    std::free(p);
}

fnx::l3::Pool make_pool(Src& src, Al& al, int nexp, std::size_t cap, std::size_t chunk) {
    fnx::l3::Source s{&src, &sb_row_bytes, &sb_fill};
    fnx::l3::Alloc a{&al, &al_alloc, &al_free};
    return fnx::l3::Pool(s, a, nexp, cap, chunk);
}

const char* ask(fnx::l3::Pool& p, int e, const char** why_name) {
    const char* out = nullptr;
    const int r = p.ensure(e, &out);
    if (why_name) *why_name = (r == fnx::l3::OK) ? "ok" : (r == fnx::l3::BUILDING) ? "building" : "refused";
    return r == fnx::l3::OK ? out : nullptr;
}

}  // namespace

// 1 --------------------------------------------------------------------------------- the state machine, and pinning
static void t1_states() {
    Src src;
    Al al;
    auto p = make_pool(src, al, kExperts, 4 * kRow, 2 * kRow);
    check(p.stats().ready_rows == 0 && p.stats().chunks == 0, "1: a fresh pool holds nothing and has mapped nothing");

    const char* a0 = ask(p, 0, nullptr);
    check(a0 != nullptr, "1: the first ask answers a row");
    check(p.state_of(0) == fnx::l3::Pool::READY, "1: the row is READY once it answers");
    check(matches(a0, 0, "1"), "1: the row holds the source's own bytes");
    check(p.stats().chunks == 1 && p.stats().mapped_bytes == 2 * kRow, "1: one chunk, mapped once");
    check(p.stats().pinned_rows == 1, "1: the asker holds a reference");

    const char* a0b = ask(p, 0, nullptr);
    check(a0b == a0, "1: a warm ask answers the same address");
    check(src.fills.load() == 1, "1: a warm ask reads the file again for nothing");
    check(p.stats().pinned_rows == 1, "1: the reference count does not double under one owner");

    p.release(0);
    p.release(0);  // an extra give-back must not take the count negative
    check(p.stats().pinned_rows == 0, "1: release hands the row back, and an extra release changes nothing");
    verdict("t1 states");
}

// 2 ------------------------------------------------------------------------------------------ refusals say what
static void t2_refusals() {
    Src src;
    Al al;
    auto p = make_pool(src, al, kExperts, 4 * kRow, 2 * kRow);
    check(ask(p, kExperts, nullptr) == nullptr, "2: an expert the tensors do not have answers nothing");
    check(ask(p, -1, nullptr) == nullptr, "2: a negative expert answers nothing");
    check(p.state_of(kExperts) == -1 && p.state_of(-1) == -1, "2: a row outside the model has no state at all");
    check(p.stats().refused >= 2 && p.stats().chunks == 0, "2: a refused ask maps nothing");

    // the switch is off until it is turned on: a pool with no bound never touches the allocator
    Src src2;
    Al al2;
    auto z = make_pool(src2, al2, kExperts, 0, 2 * kRow);
    check(ask(z, 3, nullptr) == nullptr && z.state_of(3) == fnx::l3::Pool::ABSENT, "2: no bound, no row");
    check(al2.calls.load() == 0, "2: no bound, and not one page-locked call");

    // the source itself can refuse, and the row has to go back
    src.fail_expert = 5;
    check(ask(p, 5, nullptr) == nullptr, "2: a source that has no such row answers nothing");
    check(p.state_of(5) == fnx::l3::Pool::ABSENT, "2: a refused build leaves the row ABSENT, so it can be asked again");
    check(ask(p, 6, nullptr) != nullptr, "2: a refused build gave its bytes back: the next ask fits without a victim");
    check(p.stats().dropped == 0, "2: and it did that without letting anyone else go");
    verdict("t2 refusals");
}

// 3 ------------------------------------------------------------------ eight threads, one cold expert, one fill
static void t3_one_builder() {
    Src src;
    Al al;
    src.delay_us = 4000;  // wide enough that every thread arrives while the row is still BUILDING
    auto p = make_pool(src, al, kExperts, 8 * kRow, kRow);

    std::atomic<int> ok_threads{0}, building{0}, refused{0};
    std::vector<std::thread> th;
    std::atomic<uintptr_t> first{0};
    for (int i = 0; i < 8; ++i) {
        th.emplace_back([&]() {
            const char* out = nullptr;
            int tries = 0;
            while (true) {
                const int r = p.ensure(11, &out);
                if (r == fnx::l3::OK) {
                    // copy while holding the reference, then check: a row handed to somebody else mid-copy shows up here
                    char buf[kRow];
                    std::memcpy(buf, out, kRow);
                    if (matches(buf, 11, "3")) ++ok_threads;
                    p.release(11);
                    return;
                }
                if (r == fnx::l3::BUILDING) ++building;
                else ++refused;
                if (++tries > 500) {
                    check(false, "3: a racing thread never got the row");
                    return;
                }
                std::this_thread::sleep_for(std::chrono::microseconds(200));
            }
        });
    }
    for (auto& t : th) t.join();

    check(ok_threads.load() == 8, "3: every racing thread read the finished row");
    check(src.fills.load() == 1, "3: the cold expert was filled exactly once, not eight times");
    check(building.load() >= 1, "3: at least one thread was told BUILDING rather than filling it itself");
    check(p.stats().built == 1 && p.stats().ready_rows == 1, "3: one built row, no second owner of it");
    check(p.stats().pinned_rows == 0, "3: every thread gave its reference back");
    verdict("t3 one builder");
}

// 4 ------------------------------------------------------------------- the bound: let go, then get the same bytes
static void t4_bound_and_clean_drop() {
    Src src;
    Al al;
    auto p = make_pool(src, al, kExperts, 2 * kRow, kRow);  // room for two rows, one chunk at a time

    check(matches(ask(p, 0, nullptr), 0, "4"), "4: the first row");
    p.release(0);
    check(ask(p, 1, nullptr) != nullptr, "4: the second row");
    p.release(1);
    check(p.stats().dropped == 0 && p.stats().chunks == 2, "4: two rows, two chunks, nobody let go yet");

    check(ask(p, 2, nullptr) != nullptr, "4: a third row inside a fixed bound");
    p.release(2);
    check(p.stats().dropped == 1, "4: and one row had to be let go for it");
    check(p.state_of(0) == fnx::l3::Pool::ABSENT, "4: the least recently touched row was the one that went");
    check(p.state_of(1) == fnx::l3::Pool::READY && p.state_of(2) == fnx::l3::Pool::READY, "4: the two newer rows stayed");

    const char* back = ask(p, 0, nullptr);
    check(back != nullptr, "4: a dropped row can be asked for again");
    check(matches(back, 0, "4"), "4: and it comes back byte for byte, because the file is its only owner");
    p.release(0);
    check(src.fills.load() == 4, "4: the dropped row was read from the source a second time");
    check(p.stats().mapped_bytes == 2 * kRow && p.stats().chunks == 2, "4: a drop reuses a row, it does not map more");

    // a touch is what keeps a row: reading 1 again before asking for 3 costs 2 instead
    check(matches(ask(p, 1, nullptr), 1, "4"), "4: reread 1, which marks it warmer than 2");
    p.release(1);
    check(ask(p, 3, nullptr) != nullptr, "4: a fourth row");
    p.release(3);
    check(p.state_of(1) == fnx::l3::Pool::READY, "4: the row that was just touched kept its place");
    check(p.state_of(2) == fnx::l3::Pool::ABSENT, "4: the one nobody touched since is the one that went");
    verdict("t4 bound, clean drop");
}

// 5 ---------------------------------------------------------------------- a held row is never given away
static void t5_held_rows() {
    Src src;
    Al al;
    auto p = make_pool(src, al, kExperts, 2 * kRow, kRow);

    const char* a0 = ask(p, 0, nullptr);
    const char* a1 = ask(p, 1, nullptr);
    check(a0 && a1, "5: two rows inside the bound");
    const unsigned long long refusals = p.stats().refused;
    check(ask(p, 2, nullptr) == nullptr, "5: a third ask with both rows held answers nothing");
    check(p.stats().refused == refusals + 1, "5: and says so rather than building anyway");
    check(p.stats().chunks == 2 && p.stats().mapped_bytes == 2 * kRow, "5: a refused ask maps nothing more");
    check(p.state_of(0) == fnx::l3::Pool::READY && p.state_of(1) == fnx::l3::Pool::READY, "5: neither held row moved");
    check(ask(p, 0, nullptr) == a0, "5: a held row still answers its own address");
    check(p.state_of(2) == fnx::l3::Pool::ABSENT, "5: the refused row stayed ABSENT");
    p.release(0);  // the warm ask above took a reference of its own

    p.release(0);
    check(ask(p, 2, nullptr) != nullptr, "5: the moment a reference is handed back, its room is there");
    check(p.state_of(0) == fnx::l3::Pool::ABSENT, "5: and the row that gave it up is ABSENT again");
    verdict("t5 held rows");
}

// 6 ---------------------------------------------------------------------- the allocator can say no as well
static void t6_allocator_says_no() {
    Src src;
    Al al;
    al.limit = 1;
    auto p = make_pool(src, al, kExperts, 64 * kRow, kRow);

    check(ask(p, 0, nullptr) != nullptr, "6: the first chunk mapped");
    check(ask(p, 1, nullptr) == nullptr, "6: a second chunk the allocator refuses answers nothing");
    check(p.state_of(1) == fnx::l3::Pool::ABSENT, "6: a refused map leaves the row ABSENT");
    check(p.stats().refused >= 1, "6: and counts the refusal");
    check(matches(ask(p, 0, nullptr), 0, "6"), "6: the row that did map is still intact");

    al.limit = -1;  // the locked-memory ceiling lifts
    const char* again = ask(p, 1, nullptr);
    check(again != nullptr, "6: and the same ask works once there is room again");
    check(matches(again, 1, "6"), "6: on the second try the bytes are the source's own as well");
    verdict("t6 allocator no");
}

// 7 ------------------------------------------------------------------------- one pool, one row shape
static void t7_one_shape() {
    Src src;
    Al al;
    auto p = make_pool(src, al, kExperts, 4 * kRow, 2 * kRow);
    check(ask(p, 0, nullptr) != nullptr, "7: the first row fixes the shape");
    src.rb = kRow + 8;
    check(ask(p, 1, nullptr) == nullptr, "7: a source that changes its row size answers nothing");
    check(p.stats().size_mismatch == 1, "7: and the mismatch is counted rather than hidden");
    check(p.state_of(1) == fnx::l3::Pool::ABSENT, "7: a refused shape leaves the row ABSENT");
    src.rb = kRow;
    const char* shape = ask(p, 1, nullptr);
    check(shape != nullptr, "7: the same ask answers once the shape agrees again");
    check(matches(shape, 1, "7"), "7: and the row is the one the source would have written");
    verdict("t7 one shape");
}

// 8 ----------------------------------------------------------------- stress: a bound under eight threads
static void t8_stress() {
    Src src;
    Al al;
    auto p = make_pool(src, al, kExperts, 4 * kRow, 2 * kRow);  // four rows, twenty-four experts asking

    std::atomic<long long> oks{0}, later{0}, nos{0}, bad{0}, nulls{0};
    std::vector<std::thread> th;
    for (int t = 0; t < 8; ++t) {
        th.emplace_back([&, t]() {
            for (int it = 0; it < 200; ++it) {
                const int e = (t * 7 + it * 5) % 24;  // a rule, not a shuffle: the same walk every time
                const char* out = nullptr;
                const auto t0 = std::chrono::steady_clock::now();
                long long tries = 0;
                while (true) {
                    const int r = p.ensure(e, &out);
                    if (r == fnx::l3::OK) {
                        // OK with no row is the crash run/20261227-201539 died on: the pin won its race against a
                        // drop, and the address it was handed had already been zeroed. Counting it here names the
                        // bug in the verdict instead of dying inside memcpy with the verdict still in a pipe buffer.
                        if (!out) {
                            ++nulls;
                            break;
                        }
                        char buf[kRow];
                        std::memcpy(buf, out, kRow);
                        for (std::size_t j = 0; j < kRow; ++j) {
                            if ((unsigned char) buf[j] != want_byte(e, j)) {
                                ++bad;
                                break;
                            }
                        }
                        ++oks;
                        p.release(e);
                        break;
                    }
                    if (r == fnx::l3::BUILDING) ++later;
                    else ++nos;
                    // BUILDING and REFUSED both mean "someone else is on this row: go and ask again". With eight of
                    // these loops on twelve cores and eight processes, a spinner holds the core the builder needs,
                    // so 2,000 tries of a tight spin is what measured FAIL 8 under load (28 runs out of 40, each one
                    // answer short at ok=1599). Yielding past the first short spin is what the contract invites;
                    // the ask still has to end with an answer, so the budget is a wall clock now, not a try count.
                    if (++tries > 64) std::this_thread::yield();
                    if (std::chrono::steady_clock::now() - t0 > std::chrono::seconds(120)) {
                        check(false, "8: a thread starved for the whole stress run (tries=" + std::to_string(tries) + ")");
                        break;
                    }
                }
            }
        });
    }
    for (auto& x : th) x.join();

    const fnx::l3::Stats s = p.stats();
    check(bad.load() == 0, "8: every row read under a reference held the bytes of the expert that was asked for");
    check(nulls.load() == 0, "8: an OK answer always carried a row (null rows=" + std::to_string(nulls.load()) + ")");
    check(oks.load() == 8 * 200, "8: every ask ended with an answer (ok=" + std::to_string(oks.load()) +
                                    ", building=" + std::to_string(later.load()) + ", refused=" + std::to_string(nos.load()) + ")");
    check(s.mapped_bytes <= s.cap_bytes, "8: and the bound held throughout: mapped " + std::to_string(s.mapped_bytes) +
                                            " over cap " + std::to_string(s.cap_bytes));
    check(s.pinned_rows == 0, "8: nobody kept a reference");
    check(s.ready_rows + s.free_rows == (int) (s.mapped_bytes / s.row_bytes),
          "8: every mapped row is either ready or back on the free list");
    check(al.live.load() == (int) s.chunks, "8: every chunk it mapped is still there, and only those");
    std::printf("   (fills=%d ok=%lld building=%lld refused=%lld dropped=%llu)\n", src.fills.load(), oks.load(),
                later.load(), nos.load(), s.dropped);
    verdict("t8 stress");
}

// 9 ------- the row a pool builds is the row the file's own slicing answers (src/expert_fill.hpp)
namespace {

// a synthetic (card, layer) of the shape a real one has: 5 experts, 128 rows a matrix, 7 bytes a row, this card
// owning FF rows [32, 96) of the gate/up pair and blocks [1, 3) of every down row. Small numbers on purpose, so a
// wrong half, a wrong gather or a wrong expert is one byte out instead of one invisible GiB out.
constexpr int kFnexp = 5, kFf = 128, kFRbGu = 7, kFnout = 6, kFTi = 34;
constexpr int kFFirst = 32, kFLast = 96;
constexpr size_t kFSrcMatGu = (size_t) kFf * kFRbGu;
constexpr size_t kFSrcRowDn = (size_t) kFf / 32 * kFTi;
constexpr size_t kFSrcMatDn = (size_t) kFnout * kFSrcRowDn;
constexpr size_t kFRowBytes = 2 * (size_t) (kFLast - kFFirst) * kFRbGu + (size_t) kFnout * 2 * kFTi;

uint8_t file_pat(size_t i, int salt) { return (uint8_t) ((i * 31u + (size_t) salt * 977u + 7u) & 0xFFu); }

// the pool's file, cutting its rows out of the shared header instead of out of a formula
struct FSrc {
    fnx::expert_fill::RowGeo geo;
    std::atomic<int> fills{0};
};
std::size_t fs_row_bytes(void* ud) {
    const fnx::expert_fill::RowGeo& rg = ((FSrc*) ud)->geo;
    return rg.gs + rg.ds;
}
bool fs_fill(void* ud, int e, char* dst) {
    FSrc* s = (FSrc*) ud;
    s->fills.fetch_add(1, std::memory_order_relaxed);
    return fnx::expert_fill::fill_row(s->geo, e, dst);
}

// the three mappings said as plain numbers, the way model.cpp says them once a layer has been read out of the file
fnx::expert_fill::GeoIn file_in(const std::vector<uint8_t>& g, const std::vector<uint8_t>& u,
                                const std::vector<uint8_t>& d) {
    fnx::expert_fill::GeoIn in;
    in.ff0 = kFFirst;
    in.ff1 = kFLast;
    in.min_experts = kFnexp;
    in.gate = {g.data(), g.size(), 1, kFf, kFf, kFnexp, (size_t) kFRbGu};
    in.up = {u.data(), u.size(), 1, kFf, kFf, kFnexp, (size_t) kFRbGu};
    in.down = {d.data(), d.size(), 1, kFf, kFnout, kFnexp, kFSrcRowDn};
    in.dn_block = 32;
    in.dn_type_bytes = (size_t) kFTi;
    return in;
}

}  // namespace

static void t9_the_rows_are_the_files() {
    std::vector<uint8_t> g((size_t) kFnexp * kFSrcMatGu), u(g.size()), d((size_t) kFnexp * kFSrcMatDn);
    for (size_t i = 0; i < g.size(); ++i) g[i] = file_pat(i, 0);
    for (size_t i = 0; i < u.size(); ++i) u[i] = file_pat(i, 1);
    for (size_t i = 0; i < d.size(); ++i) d[i] = file_pat(i, 2);

    FSrc src;
    const char* why = nullptr;
    if (!fnx::expert_fill::row_geometry(file_in(g, u, d), src.geo, &why)) {
        check(false, std::string("9: the file was refused before a byte of it could answer: ") + (why ? why : "?"));
        verdict("t9 the pool's row is the file's row");
        return;
    }
    check(src.geo.gs + src.geo.ds == kFRowBytes, "9: the row the pool sizes is not the row the slicer writes");

    Al al;
    const fnx::l3::Source fsrc{&src, &fs_row_bytes, &fs_fill};
    const fnx::l3::Alloc alloc{&al, &al_alloc, &al_free};
    fnx::l3::Pool p(fsrc, alloc, kFnexp + 1, 3 * kFRowBytes, 2 * kFRowBytes);

    // every expert this layer owns, twice over: once cut straight into a plain buffer the way the prompt pass cuts one
    // into its streaming slot, once out of the pool the way the host MoE worker reads it
    int cuts = 0;
    for (int e = 0; e < kFnexp; ++e) {
        std::vector<char> direct(kFRowBytes, 0x5a);
        if (!fnx::expert_fill::fill_row(src.geo, e, direct.data())) {
            check(false, "9: the file answers expert " + std::to_string(e) + " nowhere");
            continue;
        }
        ++cuts;
        const char* row = ask(p, e, nullptr);
        if (!row) {
            check(false, "9: the pool has no row where the file had one, expert " + std::to_string(e));
            continue;
        }
        bool same = true;
        for (size_t j = 0; j < kFRowBytes; ++j)
            if ((unsigned char) row[j] != (unsigned char) direct[j]) {
                check(false, "9: expert " + std::to_string(e) + " byte " + std::to_string(j) + ": the pool has " +
                                 std::to_string((int) (unsigned char) row[j]) + " and a direct cut has " +
                                 std::to_string((int) (unsigned char) direct[j]));
                same = false;
                break;
            }
        p.release(e);
        (void) same;
    }

    // the row the tensors do not hold is refused twice, and a refused cut leaves the stage buffer alone -- the
    // geometry that answers 0 + 0 bytes must never be taken for an answer
    std::vector<char> beyond(kFRowBytes, 0x5a);
    check(!fnx::expert_fill::fill_row(src.geo, kFnexp, beyond.data()),
          "9: a row the tensors do not hold is not refused by the slicer");
    for (size_t j = 0; j < kFRowBytes; ++j)
        if ((unsigned char) beyond[j] != 0x5a) {
            check(false, "9: a refused direct cut still touched the stage buffer");
            break;
        }
    check(ask(p, kFnexp, nullptr) == nullptr, "9: the same row is built out of nothing instead of refused");

    // and a row the bound let go comes back from the file identical, so the two routes cannot drift apart over a run
    std::vector<char> direct0(kFRowBytes, 0);
    check(fnx::expert_fill::fill_row(src.geo, 0, direct0.data()), "9: expert 0 is answerable directly");
    const char* again = ask(p, 0, nullptr);
    if (!again)
        check(false, "9: expert 0 could not be had again after the bound let rows go");
    else
        check(std::memcmp(again, direct0.data(), kFRowBytes) == 0, "9: a row had after a let-go is not the file's bytes");
    p.release(0);

    std::printf("   (experts=%d direct cuts=%d pool fills=%d row_bytes=%zu)\n", kFnexp, cuts, src.fills.load(),
                kFRowBytes);
    verdict("t9 the pool's row is the file's row");
}

// 10 ------------------------------------------------------------------- peek(): a prompt that spends nothing
// FNX_ZB_PF_DIRECT (Step 8z B-1) asks the pool "is it here?" and never "may I have it": a cold prompt row that is not
// already sitting in the pool comes out of the model's file straight into the stage instead, so the page-locked bound
// stays the DECODE's. The 2026-12-30 8010 grow run is why that sentence is a test and not a comment -- the prompt
// routed 400 rows a layer through the pool with release(keep=false), which mapped chunks a decode never needed and
// swept the rows the decode was reading, while the same bytes sat in the stage twice (logs/tmp/
// s8z_prefill_and_tier_fill_audit.md sec.2). A two-row bound is the shape where both of those are visible.
static void t10_peek_never_builds_nor_evicts() {
    Src src;
    Al al;
    auto p = make_pool(src, al, kExperts, 2 * kRow, kRow);

    const char* row = nullptr;
    check(p.peek(0, &row) == fnx::l3::REFUSED && !row, "10: an ABSENT row is not here, and says so without claiming it");
    check(p.state_of(0) == fnx::l3::Pool::ABSENT, "10: and the state is exactly where it was");
    check(p.stats().built == 0 && p.stats().chunks == 0 && p.stats().mapped_bytes == 0,
          "10: a peek builds nothing, maps nothing and allocates nothing");
    check(src.fills.load() == 0, "10: and asks the source for not one byte");

    const char* a0 = ask(p, 0, nullptr);
    check(a0 != nullptr, "10: the decode builds its first row the ordinary way");
    const char* peeked = nullptr;
    check(p.peek(0, &peeked) == fnx::l3::OK && peeked == a0, "10: a row that IS here answers the same address");
    check(matches(peeked, 0, "10"), "10: and the same bytes, pinned while the caller reads them");
    check(p.stats().pins >= 1, "10: the peek took a reference, which is what keeps a dropper off it");

    // the full bound is where a peek's keep=true release is proved: the row it hands back has to still be there for
    // the decode, which is exactly what the prompt road used to break with keep=false
    check(ask(p, 1, nullptr) != nullptr, "10: the second row fills the bound");
    const unsigned long long drops = p.stats().dropped;
    p.release(0);   // a peek's reference, handed back with the default keep=true
    check(p.stats().dropped == drops, "10: handing a peek's reference back drops nothing");
    check(p.state_of(0) == fnx::l3::Pool::READY && p.state_of(1) == fnx::l3::Pool::READY,
          "10: and both rows are still sitting there for the decode");
    check(p.peek(0, &peeked) == fnx::l3::OK && matches(peeked, 0, "10"), "10: still the same bytes a second peek later");

    // a prompt pass shaped like the real one: 200 peeks over a full bound, some hits and some misses. Nothing is
    // built, nothing is dropped, nothing is claimed, and the two rows the decode lives on keep their places.
    const unsigned long long built_before = p.stats().built;
    const int fills_before = src.fills.load();
    const unsigned long long refused_before = p.stats().refused;
    size_t hits = 0, misses = 0;
    for (int k = 0; k < 200; ++k) {
        const int e = (k % 3 == 0) ? 7 : (k % 2 ? 0 : 1);   // mostly absent, sometimes one of the decode's rows
        const char* r = nullptr;
        if (p.peek(e, &r) == fnx::l3::OK) {
            ++hits;
            check(matches(r, e, "10"), "10: every hit is the row the file would have answered");
            p.release(e);
        } else {
            ++misses;
            check(p.state_of(e) != fnx::l3::Pool::BUILDING, "10: a miss never leaves a row half-claimed");
        }
    }
    check(hits > 0 && misses > 0, "10: the walk drove both answers");
    check(p.stats().built == built_before, "10: 200 peeks built nothing, so no chunk mapped for a prompt");
    check(src.fills.load() == fills_before, "10: and read the file no once");
    check(p.stats().dropped == drops, "10: and let go of nothing the decode was holding");
    check(p.stats().refused == refused_before,
          "10: and spent none of the refused counter either, so the engine's error line keeps counting real refusals");
    check(p.state_of(0) == fnx::l3::Pool::READY && p.state_of(1) == fnx::l3::Pool::READY,
          "10: the decode's two rows are still resident, exactly as they were");
    check(p.peek(-1, &row) == fnx::l3::REFUSED && p.peek(kExperts, &row) == fnx::l3::REFUSED,
          "10: a row outside the tensors is refused, not a fault");
    verdict("t10 peek, the prompt road that spends nothing");
}

int main() {
    t1_states();
    t2_refusals();
    t3_one_builder();
    t4_bound_and_clean_drop();
    t5_held_rows();
    t6_allocator_says_no();
    t7_one_shape();
    t8_stress();
    t9_the_rows_are_the_files();
    t10_peek_never_builds_nor_evicts();
    if (fails) {
        std::printf("l3_pool_test: %d FAIL\n", fails);
        return 1;
    }
    std::printf("l3_pool_test: all cases ok\n");
    return 0;
}
