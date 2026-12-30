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

// 11 ------------------------- Step 8z B-1b: ready_mask(), the look a prompt asks BEFORE it walks the file
// FNX_ZB_PF_DIRECT (B-1) already cuts a cold prompt row straight into its stage, but it still walked the model's
// mapping for EVERY promised row first -- including the rows this very layer's pool was about to hand over from
// page-locked RAM. B-1b asks the pool which rows are already here and warms only the rest (src/prefill.cu,
// logs/tmp/s8z_post_b1b4_gap_audit.md). The one thing that makes that safe rather than lucky is that the look takes
// no reference: FNX_L3_CAP_MIB is one ~85 MiB slice a layer (~83 rows at 4,096), so a prompt pass that pinned every
// READY row of the layer it was staging would hold the whole bound, take_row_locked() would find nothing to give, and
// the DECODE sharing that pool would be refused -- and a refused decode row is answered with zeros (engine.cu:792).
static void t11_ready_mask_is_a_filter_not_a_reference() {
    Src src;
    Al al;
    auto p = make_pool(src, al, kExperts, 3 * kRow, kRow);  // three rows: a layer's bound, shrunk

    int experts[6] = {0, 1, 2, -1, kExperts, 3};
    unsigned char flags[6] = {0, 0, 0, 0, 0, 0};
    check(p.ready_mask(experts, flags, 6) == 0, "11: an empty pool answers ready for none of them");
    check(flags[0] == 0 && flags[1] == 0 && flags[2] == 0 && flags[3] == 0 && flags[4] == 0 && flags[5] == 0,
          "11: every flag says not here, the two out-of-range experts included");
    check(p.stats().built == 0 && p.stats().chunks == 0 && src.fills.load() == 0,
          "11: and the look built nothing, mapped nothing and asked the source for not one byte");

    const char* r0 = ask(p, 0, nullptr);
    const char* r1 = ask(p, 1, nullptr);
    const char* r2 = ask(p, 2, nullptr);
    check(r0 && r1 && r2, "11: three rows seated, which is the whole bound");
    p.release(0);
    p.release(1);
    p.release(2);
    check(p.ready_mask(experts, flags, 6) == 3, "11: the three resident rows answer ready, and only they do");
    check(flags[0] == 1 && flags[1] == 1 && flags[2] == 1, "11: the flags name exactly the three rows B-1b must NOT warm");
    check(flags[3] == 0 && flags[5] == 0, "11: an absent row and the row past the tensors answer 0, so they get walked");
    check(flags[4] == 0, "11: and an expert outside the pool is an answer rather than a fault");

    // the part the whole thing rests on: the look claims nothing, so a bound that is exactly full can still answer a
    // fourth row. Pins, refusals, the peek counters and the held shape all stay where they were.
    const unsigned long long pins = p.stats().pins, refused = p.stats().refused;
    const unsigned long long peeks = p.stats().peek_hits + p.stats().peek_miss;
    const int held = p.stats().pinned_rows;
    check(p.ready_mask(experts, flags, 6) == 3, "11: the same answer a second time, over a full bound");
    check(p.stats().pins == pins, "11: a ready_mask takes no reference, so the pin counter never moves");
    check(p.stats().refused == refused, "11: and it spends no refusal either");
    check(p.stats().peek_hits + p.stats().peek_miss == peeks,
          "11: and it is not a peek, so `found already here` stays the number of rows really copied out");
    check(p.stats().pinned_rows == held, "11: nothing is held after the look, which is what keeps the decode's ask alive");
    const char* r3 = ask(p, 3, nullptr);
    check(r3 != nullptr, "11: with the bound exactly full and nothing claimed, a fourth ask still answers");
    check(matches(r3, 3, "11"), "11: and with the bytes the file would have given");
    p.release(3);

    // and the filter agrees with reality: every row it called ready is a row a peek really answers, and every row it
    // called absent is a row the prompt has to cut for itself. The counters around the walk are B-1b's promise in one
    // place: a prompt pass that masks and peeks its way across a full bound builds nothing, maps nothing, drops
    // nothing -- which is the exact shape logs/tmp/s8z_readme_systest_snapshot.txt could not show (1,199,102 built
    // and 1,191,096 dropped with no line saying who asked).
    const unsigned long long built_steady = p.stats().built, dropped_steady = p.stats().dropped;
    const unsigned long long chunks_steady = p.stats().chunks, mapped_steady = p.stats().mapped_bytes;
    int walked = 0, copied = 0;
    std::vector<int> resident;
    for (int e = 0; e < kExperts; ++e) {
        unsigned char one = 0;
        const int e1 = e;
        check(p.ready_mask(&e1, &one, 1) == (int) one, "11: a one-row mask answers its own count");
        const char* row = nullptr;
        const bool here = p.peek(e, &row) == fnx::l3::OK;
        if (one) {
            ++copied;
            resident.push_back(e);
            check(here && matches(row, e, "11"), "11: every row the filter kept out of the walk is a row the pool answers");
            p.release(e);
        } else {
            ++walked;
            check(!here, "11: and every row it walked is a row the pool could not answer");
        }
    }
    check(copied > 0 && walked > copied, "11: a three row bound over " + std::to_string(kExperts) +
                                            " experts walks most of them: copied=" + std::to_string(copied));
    check(p.stats().built == built_steady && p.stats().dropped == dropped_steady,
          "11: the prompt's own walk built nothing and dropped nothing, so no decode row moved");
    check(p.stats().chunks == chunks_steady && p.stats().mapped_bytes == mapped_steady,
          "11: and it mapped nothing new: the page-locked bound stays the decode's");
    for (const int e : resident)
        check(p.state_of(e) == fnx::l3::Pool::READY, "11: row " + std::to_string(e) +
                                                        " the walk read out of the pool is still in the pool");
    verdict("t11 ready_mask, the filter before the walk");
}

// 12 ------------------------- FNX_L3_FAST_PIN: the lock-free road and the mutex road answer alike, and count alike
// Two claims, because the fast road removes work rather than adding it:
//   * a reference is one `pins`, whichever road took it (case 10 reads that counter, and an operator's line does);
//   * `release(keep=false)` below the bound keeps the row and at the bound lets it go, whichever road decided that --
//     the fast road just decides the first half without the mutex, off a mirror of mapped_bytes_ that can only ever
//     lag LOW (a chunk is unmapped when the pool dies), so the worst it can do is defer a drop that evicted nobody.
static void t12_fast_pin_and_the_lock_road_answer_alike() {
    for (int mode = 0; mode < 2; ++mode) {
        const bool fast = (mode == 0);
        const std::string w = fast ? "fast" : "lock";
        Src src;
        Al al;
        auto p = make_pool(src, al, kExperts, 3 * kRow, kRow);
        p.set_fast_pin(fast);
        check(p.fast_pin_on() == fast, w + ": 12: the road under test is the road the desk asked for");

        unsigned long long pins = p.stats().pins;
        const char* a0 = ask(p, 0, nullptr);
        check(a0 != nullptr, w + ": 12: the first row is built");
        check(p.stats().pins == pins, w + ": 12: a build hands its own reference over, and does not count a pin");
        const char* peeked = nullptr;
        check(p.peek(0, &peeked) == fnx::l3::OK && peeked == a0, w + ": 12: a resident row answers a peek with the same row");
        check(p.stats().pins == pins + 1, w + ": 12: a peek that lands is exactly one reference, whichever road took it");
        check(p.stats().peek_hits == 1 && p.stats().peek_miss == 0,
              w + ": 12: the peek counters count peeks and nothing else");
        const char* again = ask(p, 0, nullptr);
        check(again == a0, w + ": 12: an ask that finds the row here answers the same address");
        check(p.stats().pins == pins + 2, w + ": 12: and it is one reference more, which is what B-1's peek and D-1's hold ride on");
        check(p.stats().pinned_rows == 1, w + ": 12: three references, still one held row");
        p.release(0);  // the reuse
        p.release(0);  // the peek
        p.release(0);  // the build that first answered
        check(p.stats().pinned_rows == 0, w + ": 12: all three handed back, and an extra release changes nothing");
        p.release(0);

        // keep=false below the bound: an idle row there costs nobody, so it stays. The fast road reaches that answer
        // with no mutex at all -- which is the whole point, since a decode round hands rows back hundreds of times.
        unsigned long long drops = p.stats().dropped;
        const char* r1 = ask(p, 1, nullptr);
        check(r1 != nullptr, w + ": 12: the second row, still under the bound");
        p.release(1, false);
        check(p.state_of(1) == fnx::l3::Pool::READY, w + ": 12: keep=false inside a bound that is not full evicts nobody");
        check(p.stats().dropped == drops, w + ": 12: and says so by dropping nothing");

        // keep=false at the bound: the seat goes straight back, so the next cold ask maps nothing new
        const char* r2 = ask(p, 2, nullptr);
        check(r2 != nullptr && p.stats().mapped_bytes == 3 * kRow, w + ": 12: the third row fills the bound");
        p.release(2, false);
        check(p.state_of(2) == fnx::l3::Pool::ABSENT, w + ": 12: at the bound, keep=false gives the row straight back");
        check(p.stats().dropped == drops + 1, w + ": 12: one drop, whichever road decided it");
        check(p.stats().mapped_bytes == 3 * kRow && p.stats().chunks == 3,
              w + ": 12: a drop reuses a row, it does not map another");
        int gone_e = 2;
        unsigned char gone_f = 1;
        check(p.ready_mask(&gone_e, &gone_f, 1) == 0 && gone_f == 0,
              w + ": 12: and the filter B-1b trusts agrees the row is gone");
    }
    verdict("t12 fast pin and the mutex road alike");
}

// 13 ------------------- FNX_L3_FAST_PIN under eight threads: pins, peeks and drops all at once, both roads
// The bound-full case is the one the 8010 grow run lives in (~83 rows a layer against ~92 asked a round), where
// `release(keep=false)` takes the lock on the mutex road and every evict races a pin. The roomy bound is the other
// half: there the fast road answers with the mirror alone, which is only safe while a lagging mirror just defers a
// drop nobody was waiting for. Both are driven, in both modes, by eight threads that mix ensure / peek /
// release(true) / release(false) and grade every row byte they ever read against the formula.
namespace {

struct StressTally {
    std::atomic<long long> ok{0}, later{0}, nos{0}, bad{0}, nulls{0}, peek_hits{0};
};

// eight threads, one pool, three roads at once: the decode's ask (ensure + release(keep=true)), the prompt's look
// (peek + release), and the road FNX_ZB_PF_DIRECT=0 had (ensure + release(keep=false), which hands the seat straight
// back). A peek that misses answers from the file exactly the way prefill.cu's road does, so every iteration ends with
// a row it can grade -- and every byte it ever graded has to be the byte the formula says.
void run_stress(fnx::l3::Pool& p, StressTally& t, int threads, int iters, int nexp) {
    std::vector<std::thread> th;
    for (int T = 0; T < threads; ++T) {
        th.emplace_back([&, T, iters, nexp]() {
            for (int it = 0; it < iters; ++it) {
                const int e = (T * 7 + it * 5) % nexp;  // a rule, not a shuffle: the same walk every time
                const bool via_peek = (it % 4) == 3;    // a quarter of the walk is the prompt road
                const bool let_go = (it % 4) == 2;      // a quarter hands the seat straight back
                char buf[kRow];
                if (via_peek) {
                    const char* row = nullptr;
                    if (p.peek(e, &row) == fnx::l3::OK) {
                        if (!row) {
                            ++t.nulls;
                            continue;
                        }
                        std::memcpy(buf, row, kRow);
                        for (std::size_t j = 0; j < kRow; ++j)
                            if ((unsigned char) buf[j] != want_byte(e, j)) {
                                ++t.bad;
                                break;
                            }
                        ++t.peek_hits;
                        p.release(e);  // keep=true: a prompt pass never evicts a row the decode is living on
                        continue;
                    }
                    ++t.nos;  // not here, and the look claims nothing: answer it the way the ask road does
                }
                const auto t0 = std::chrono::steady_clock::now();
                long long tries = 0;
                for (;;) {
                    const char* out = nullptr;
                    const int r = p.ensure(e, &out);
                    if (r == fnx::l3::OK) {
                        if (!out) {
                            ++t.nulls;  // the run/20261227-201539 shape: OK, and no row
                            break;
                        }
                        std::memcpy(buf, out, kRow);
                        for (std::size_t j = 0; j < kRow; ++j)
                            if ((unsigned char) buf[j] != want_byte(e, j)) {
                                ++t.bad;
                                break;
                            }
                        ++t.ok;
                        p.release(e, let_go);
                        break;
                    }
                    if (r == fnx::l3::BUILDING) ++t.later;
                    else ++t.nos;
                    // the same lesson case 8 learned under load: a tight spin holds the core the builder needs, so
                    // past a few tries this yields and the budget is a wall clock
                    if (++tries > 64) std::this_thread::yield();
                    if (std::chrono::steady_clock::now() - t0 > std::chrono::seconds(120)) {
                        check(false, "13: a thread starved for the whole stress run (tries=" + std::to_string(tries) + ")");
                        break;
                    }
                }
            }
        });
    }
    for (auto& x : th) x.join();
}

}  // namespace

static void t13_fast_pin_under_eight_threads() {
    for (int mode = 0; mode < 2; ++mode) {
        const bool fast = (mode == 0);
        const std::string w = fast ? "fast" : "lock";
        for (int shape = 0; shape < 2; ++shape) {
            // shape 0: four rows, twenty-four experts -> the bound is full and every ask is an evict race
            // shape 1: twenty-four rows, twenty-four experts -> the mirror answers alone, and drops should be rare
            const std::size_t bound_rows = shape == 0 ? 4 : 24;
            Src src;
            Al al;
            auto p = make_pool(src, al, kExperts, bound_rows * kRow, kRow);
            p.set_fast_pin(fast);
            StressTally t;
            run_stress(p, t, 8, 200, 24);

            const fnx::l3::Stats s = p.stats();
            check(t.bad.load() == 0, w + "/" + std::to_string(bound_rows) + ": 13: every row read held the bytes it was asked for");
            check(t.nulls.load() == 0, w + "/" + std::to_string(bound_rows) + ": 13: an answer always carried a row (nulls=" +
                                       std::to_string(t.nulls.load()) + ")");
            check(t.ok.load() + t.peek_hits.load() == 8 * 200, w + "/" + std::to_string(bound_rows) +
                                                                   ": 13: every walk ended with a row (ok=" +
                                                                   std::to_string(t.ok.load()) + ", peek=" +
                                                                   std::to_string(t.peek_hits.load()) + ", building=" +
                                                                   std::to_string(t.later.load()) + ", refused=" +
                                                                   std::to_string(t.nos.load()) + ")");
            check(s.pinned_rows == 0, w + "/" + std::to_string(bound_rows) + ": 13: nobody kept a reference");
            check(s.mapped_bytes <= s.cap_bytes, w + "/" + std::to_string(bound_rows) + ": 13: the bound held");
            check(s.ready_rows + s.free_rows == (int) (s.mapped_bytes / s.row_bytes),
                  w + "/" + std::to_string(bound_rows) + ": 13: every mapped row is ready or back on the free list");
            check(al.live.load() == (int) s.chunks, w + "/" + std::to_string(bound_rows) + ": 13: and every chunk is accounted for");
            check(s.refused_source == 0, w + "/" + std::to_string(bound_rows) + ": 13: the file answered every row it was asked"
                                                 " (source refusals=" + std::to_string(s.refused_source) + ")");
            check(s.refused == s.refused_room + s.refused_source + s.refused_building ||
                      s.refused >= s.refused_room + s.refused_source + s.refused_building,
                  w + "/" + std::to_string(bound_rows) + ": 13: the three reason counts never exceed refused");
            // a bound the whole walk fits inside has room for every row it ever saw: the only way it drops is the
            // keep=false road, and only once the mirror says the bound is mapped -- which it is, by the end. So drops
            // are allowed here; what is NOT allowed is a byte that went wrong or a reference nobody gave back.
            std::printf("   (%s / %zu rows: ok=%lld peek=%lld building=%lld refused=%lld room=%llu source=%llu "
                        "building=%llu dropped=%llu built=%llu)\n",
                        w.c_str(), bound_rows, t.ok.load(), t.peek_hits.load(), t.later.load(), t.nos.load(),
                        s.refused_room, s.refused_source, s.refused_building, s.dropped, s.built);
        }
    }
    verdict("t13 fast pin, eight threads, both roads");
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
    t11_ready_mask_is_a_filter_not_a_reference();
    t12_fast_pin_and_the_lock_road_answer_alike();
    t13_fast_pin_under_eight_threads();
    if (fails) {
        std::printf("l3_pool_test: %d FAIL\n", fails);
        return 1;
    }
    std::printf("l3_pool_test: all cases ok\n");
    return 0;
}
