// The rules behind a request's hidden-state tap (src/tap_rules.hpp), on the CPU alone - no card, no Engine:
//   1. note_rows() puts a chunk's tail rows in the round buffer at slot = global row % kMaxRows, in one or two runs,
//      and tail_of() reads them back in order: what lands on disk is the newest kMaxRows rows, oldest first;
//   2. f32_to_f16() is numpy's '<f2' - the table below was read out of numpy itself, subnormals, ties and overflow
//      included - and npy_header() is numpy's v1.0 header byte for byte for the shapes a tap actually writes;
//   3. write_npy_f16() is atomic (a name nobody reads, then a rename), leaves no .tmp- behind, overwrites in place,
//      and on failure says why without leaving a half file at the name a reader would open;
//   4. pick_cold() names the K coldest (layer, expert) pairs of the engine's own [decode | prompt][NL][NEXP] tally,
//      deterministically (ties to the lower layer, then the lower expert), and cold_csv() spells them for a worker;
//   5. pick_warm() names the K hottest pairs that fired AND that some tier can run (tier_of() non-empty), in the
//      same deterministic order, and warm_csv() spells "l:e:fires:TIER" for a worker's warm fork policy;
//   6. dir_ok() refuses the one word a request line cannot carry (a space).
// Exit 0 when all pass; each failure printed.
#include <cerrno>
#include <cstdint>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include <dirent.h>
#include <unistd.h>

#include "../src/tap_rules.hpp"

static int fails = 0;
static void check(bool ok, const std::string& m) {
    if (!ok) {
        std::printf("FAIL: %s\n", m.c_str());
        ++fails;
    }
}

// every name in `dir`, so the test can see what a write left behind
static std::vector<std::string> names(const std::string& dir) {
    std::vector<std::string> out;
    DIR* d = opendir(dir.c_str());
    if (!d) return out;
    while (struct dirent* e = readdir(d)) {
        const std::string n = e->d_name;
        if (n != "." && n != "..") out.push_back(n);
    }
    closedir(d);
    return out;
}

static std::string read_all(const std::string& path, size_t limit = 1u << 20) {
    std::FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) return {};
    std::string out;
    char buf[4096];
    while (out.size() < limit) {
        const size_t got = std::fread(buf, 1, sizeof buf, f);
        if (!got) break;
        out.append(buf, got);
    }
    std::fclose(f);
    return out;
}

int main() {
    using namespace fnx::tap;

    // 1. the round buffer: feed chunks of varying size, and every row must land on its own slot
    {
        std::vector<long long> slot(kMaxRows, -1);   // slot -> the global row it holds
        long long next = 0;
        const int chunks[] = {1, 7, 256, 255, 257, 1, 1024, 3, 4096, 300, 1, 512};
        for (int C : chunks) {
            long long kept = 0;
            for (const Range& r : note_rows(next + C, C)) {
                check(r.n > 0 && r.n <= C, "a run copies a positive number of rows at most the chunk had");
                check(r.row >= 0 && r.row + r.n <= C, "a run reads rows this chunk actually has");
                for (int i = 0; i < r.n; ++i) {
                    const long long g = next + r.row + i;
                    check((long long) ((r.slot + i) % kMaxRows) == g % kMaxRows, "row g lives in slot g % kMaxRows");
                    slot[(r.slot + i) % kMaxRows] = g;
                }
                kept += r.n;
            }
            check(kept == (C < kMaxRows ? C : kMaxRows), "a chunk keeps exactly its newest min(C, kMaxRows) rows");
            next += C;
        }
        // read the buffer back the way collect() does, and the tail must be the newest rows in order
        const Tail t = tail_of(next);
        check(t.rows == kMaxRows, "a long prompt keeps the whole buffer");
        bool ordered = true;
        for (int i = 0; i < t.rows; ++i)
            if (slot[(t.slot + i) % kMaxRows] != next - t.rows + i) ordered = false;
        check(ordered, "tail_of() starts at the oldest row the buffer still holds and runs newest");
        check(note_rows(0, 10).empty() && note_rows(10, 0).empty(), "nothing written, or no rows: no run at all");

        // a short prompt never wraps: slot 0, and as many rows as there were
        std::fill(slot.begin(), slot.end(), -1);
        for (const Range& r : note_rows(40, 40))
            for (int i = 0; i < r.n; ++i) slot[(r.slot + i) % kMaxRows] = r.row + i;
        check(tail_of(40).slot == 0 && tail_of(40).rows == 40, "40 rows: the tail is all 40, from slot 0");
        bool short_ok = true;
        for (int i = 0; i < 40; ++i)
            if (slot[i] != i) short_ok = false;
        check(short_ok, "a short prompt fills slots 0..39 in order");
        check(note_rows(40, 40).size() == 1, "a short chunk needs one copy");
        check(note_rows(kMaxRows + 5, kMaxRows).size() == 2, "a chunk that wraps the buffer needs two");
    }

    // 2. float32 -> float16, against the bits numpy itself produced for these very values
    {
        struct Golden {
            float v;
            uint16_t h;
        };
        const Golden g[] = {
            {0.0f, 0},        {1.0f, 15360},   {-1.0f, 48128}, {0.5f, 14336},   {1.5f, 15872},
            {2.0f, 16384},    {3.0f, 16896},   {1024.0f, 25600}, {117.0f, 22352}, {0.99951171875f, 15359},
            {65504.0f, 31743},   // half's largest finite
            {65512.0f, 31743},   // below the tie: down
            {65519.0f, 31743},   // still below
            {65520.0f, 31744},   // exactly the tie: to even, which is the infinity
            {65536.0f, 31744},   {-65520.0f, 64512}, {-65536.0f, 64512}, {1e30f, 31744}, {-1e30f, 64512},
            {0.3333333333333333f, 13653},   {-0.3333333333333333f, 46421},   {3.141592653589793f, 16968},
            {-3.141592653589793f, 49736},   {1e-06f, 17},   {6e-08f, 1},   {1e-07f, 2},   {-1e-07f, 32770},
            {5.960464477539063e-08f, 1},    // 2^-24: half's smallest subnormal
            {6.103515625e-05f, 1024},       // 2^-14: half's smallest normal
            {3.0517578125e-05f, 512},       // 2^-15: half a normal down
            {1.52587890625e-05f, 256},      // 2^-16
            {2.9802322387695312e-08f, 0},   // 2^-25: half of the smallest, and zero (to even)
            {8.940696716308594e-08f, 2},    // 1.5 * 2^-24: the tie goes to even, which is 2
            {-8.940696716308594e-08f, 32770},
        };
        for (const Golden& x : g)
            check(f32_to_f16(x.v) == x.h, "f32_to_f16(" + std::to_string(x.v) + ") is numpy's bits");
        check(f32_to_f16(-0.0f) == 0x8000u, "negative zero keeps its sign, as numpy's does");
        check(f32_to_f16(1.0f / 0.0f) == 0x7c00u, "infinity stays infinity");
        const uint16_t nan = f32_to_f16(0.0f / 0.0f);
        check((nan & 0x7c00u) == 0x7c00u && (nan & 0x03ffu), "a NaN stays a NaN, made quiet");
        // the vector overload does every element
        const std::vector<float> in = {1.0f, 0.5f, 65504.0f};
        check(f32_to_f16(in) == std::vector<uint16_t>({15360, 14336, 31743}), "the vector overload maps every row");
    }

    // 3. the header, byte for byte as numpy writes it for the shapes a tap uses
    {
        struct Head {
            int rows, dim;
            std::string want;
        };
        const Head h[] = {
            {3, 4, "{'descr': '<f2', 'fortran_order': False, 'shape': (3, 4), }"},
            {1, 2560, "{'descr': '<f2', 'fortran_order': False, 'shape': (1, 2560), }"},
            {256, 2560, "{'descr': '<f2', 'fortran_order': False, 'shape': (256, 2560), }"},
        };
        for (const Head& x : h) {
            const std::string got = npy_header(x.rows, x.dim);
            check(got.size() >= 10, "a header at least as long as its own preamble");
            const char want_magic[8] = {'\x93', 'N', 'U', 'M', 'P', 'Y', '\x01', '\x00'};
            check(std::memcmp(got.data(), want_magic, sizeof want_magic) == 0, "the magic and version 1.0");
            const unsigned len = (uint8_t) got[8] | ((unsigned) (uint8_t) got[9] << 8);
            check(got.size() == 10 + len, "the header length field counts the dict line");
            check(got.size() % 64 == 0, "the whole header is a multiple of 64 bytes, so np.load reads it");
            check(got.compare(10, x.want.size(), x.want) == 0, "the dict line, exactly as numpy spells it");
            check(got.back() == '\n', "the dict line ends with a newline");
            bool spaces = true;
            for (size_t i = 10 + x.want.size(); i + 1 < got.size(); ++i)
                if (got[i] != ' ') spaces = false;
            check(spaces, "numpy pads with spaces");
        }
    }

    // 4. the file itself: atomic, complete, and silent about itself afterwards
    {
        const char* base = std::getenv("TMPDIR");
        char tmpl[512];
        std::snprintf(tmpl, sizeof tmpl, "%s/tap_rules_test.XXXXXX", base && *base ? base : "/tmp");
        if (!mkdtemp(tmpl)) {
            std::printf("SKIP: no temporary directory (%s)\n", std::strerror(errno));
        } else {
            const std::string dir = tmpl;
            std::string err;
            const std::vector<uint16_t> data = {15360, 14336, 16384, 16896};
            const std::string path = dir + "/h_pre-7.npy";
            check(write_npy_f16(path, data, 2, 4, err), "a tap file lands");
            check(err.empty(), "a good write says nothing");
            const std::string bytes = read_all(path);
            check(bytes.size() == npy_header(2, 4).size() + 8, "header plus four float16 rows");
            check(bytes.compare(0, npy_header(2, 4).size(), npy_header(2, 4)) == 0, "the bytes on disk start with that header");
            check(std::memcmp(bytes.data() + npy_header(2, 4).size(), data.data(), 8) == 0, "then the tensor");
            check(names(dir) == std::vector<std::string>({"h_pre-7.npy"}), "and nothing else is left in the directory");
            // overwrite the same name: a reader never sees a mix of the two tensors
            const std::vector<uint16_t> again = {1, 2, 3, 4};
            check(write_npy_f16(path, again, 2, 4, err), "the same name is replaced");
            check(read_all(path).compare(npy_header(2, 4).size(), 8, std::string((const char*) again.data(), 8)) == 0,
                  "with the new tensor, whole");
            check(names(dir) == std::vector<std::string>({"h_pre-7.npy"}), "still one file, no .tmp- left");
            // a directory that is not there: a reason, and no file where a reader would look
            std::string gone;
            check(!write_npy_f16(dir + "/nowhere/h.npy", again, 2, 4, gone), "a missing directory is refused");
            check(!gone.empty(), "and the reason is named");
            check(names(dir) == std::vector<std::string>({"h_pre-7.npy"}), "a failed write leaves nothing behind");
            std::remove(path.c_str());
            rmdir(dir.c_str());
        }
    }

    // 5. the coldest slots of the engine's tally
    {
        // two layers, three experts: the tally is [decode | prompt][NL][NEXP], so a pair's fires are both halves
        std::vector<unsigned> c(2 * 2 * 3, 0);
        const auto at = [](int half, int l, int x) { return (size_t) half * 6 + (size_t) l * 3 + (size_t) x; };
        c[at(0, 0, 0)] = 5;    // (0,0) fires 5 + 9 = 14
        c[at(1, 0, 0)] = 9;
        c[at(0, 0, 1)] = 40;   // (0,1) fires 40
        c[at(1, 0, 2)] = 3;    // (0,2) fires only on the prompt side: 3
        c[at(0, 1, 0)] = 100;  // (1,0) fires 100, the warmest slot on the desk
        c[at(1, 1, 1)] = 7;    // (1,1) fires 7, and (1,2) never fired at all
        const std::vector<std::pair<int, int>> cold = pick_cold(c, 2, 3, 4);
        check(cold_csv(cold) == "1:2,0:2,1:1,0:0", "coldest first: never fired, then 3, then 7, then 14");
        // a bigger K than there are slots hands back every slot, still ordered
        const std::vector<std::pair<int, int>> all = pick_cold(c, 2, 3, 99);
        check(all.size() == 6, "K over the slot count clamps to the slot count");
        check(cold_csv(all) == "1:2,0:2,1:1,0:0,0:1,1:0", "and the whole list keeps the same order");
        // ties go to the lower layer, then the lower expert - so the same engine always names the same slots
        std::vector<unsigned> even(2 * 2 * 3, 4);
        even[at(1, 1, 1)] = 1;
        check(cold_csv(pick_cold(even, 2, 3, 4)) == "1:1,0:0,0:1,0:2", "tied fires break by layer then expert");
        // a tally that is off, too short, or asks for nothing
        check(pick_cold({}, 2, 3, 8).empty(), "no tally at all (FNX_ROUTE_COUNT off): no cold slots");
        check(pick_cold(c, 2, 3, 0).empty(), "K 0 asks for nothing");
        check(pick_cold(std::vector<unsigned>(5, 1), 2, 3, 8).empty(), "a tally that is not the whole table is not guessed at");
        check(cold_csv({}).empty(), "an empty list is an empty word");
    }

    // 6. the warm side of the same tally: hottest first, and only rows a tier can actually run
    {
        // the same desk as section 5: [decode | prompt][NL][NEXP], two layers, three experts
        std::vector<unsigned> c(2 * 2 * 3, 0);
        const auto at = [](int half, int l, int x) { return (size_t) half * 6 + (size_t) l * 3 + (size_t) x; };
        c[at(0, 0, 0)] = 5;
        c[at(1, 0, 0)] = 9;    // (0,0) fires 5 + 9 = 14, and the arena holds its weights
        c[at(0, 0, 1)] = 40;   // (0,1) fires 40: the hottest pair a tier can run
        c[at(1, 0, 2)] = 3;    // (0,2) fires only on the prompt side, in a first-tier card's own slot
        c[at(0, 1, 0)] = 100;  // (1,0) fires 100 - the warmest row on the desk - but nobody can run it right now
        c[at(1, 1, 1)] = 7;    // (1,1) fires 7, also in the arena; (1,2) never fired, and would be "L2" too
        const auto tier = [](int l, int x) -> std::string {
            if (l == 1 && x == 0) return "";   // its bank went back to a borrower: L3 answers, so it is not warm
            if (l == 0 && x == 2) return "L1";
            return "L2";
        };
        const std::vector<Fired> hot = pick_warm(c, 2, 3, 4, tier);
        check(warm_csv(hot) == "0:1:40:L2,0:0:14:L2,1:1:7:L2,0:2:3:L1",
              "hottest first, both tally halves counted, and the nameless pair drops out of the list");
        // a bigger K than there are runnable rows hands back every runnable row, still ordered
        const std::vector<Fired> all = pick_warm(c, 2, 3, 99, tier);
        check(all.size() == 4, "K over the runnable count clamps to that count");
        check(warm_csv(all) == "0:1:40:L2,0:0:14:L2,1:1:7:L2,0:2:3:L1", "and the whole list keeps the same order");
        // ties break by layer then expert, so two turns that fired the same way name the same rows
        std::vector<unsigned> even(2 * 2 * 3, 4);   // every row, both halves: 4 + 4 fires each
        const std::vector<Fired> flat = pick_warm(even, 2, 3, 4, [](int, int) { return std::string("L2"); });
        check(warm_csv(flat) == "0:0:8:L2,0:1:8:L2,0:2:8:L2,1:0:8:L2", "tied fires break by layer then expert");
        // a row that fired for every layer but names no tier is not anybody's warm expert
        const std::vector<Fired> none = pick_warm(even, 2, 3, 8, [](int, int) { return std::string(); });
        check(none.empty(), "no runnable tier anywhere: an empty warm list, not a guess");
        // one half of the table is a legal tally (FNX_ROUTE_COUNT writes both, but a caller may hold only one)
        const std::vector<Fired> one = pick_warm(std::vector<unsigned>(6, 2), 2, 3, 99, tier);
        check(warm_csv(one) == "0:0:2:L2,0:1:2:L2,0:2:2:L1,1:1:2:L2,1:2:2:L2", "one half tallies on its own");
        // a tally that is off, too short, or asks for nothing
        check(pick_warm({}, 2, 3, 8, tier).empty(), "no tally at all (FNX_ROUTE_COUNT off): no warm rows");
        check(pick_warm(c, 2, 3, 0, tier).empty(), "K 0 asks for nothing");
        check(pick_warm(std::vector<unsigned>(5, 1), 2, 3, 8, tier).empty(),
              "a tally that is not the whole table is not guessed at");
        check(warm_csv({}).empty(), "an empty list is an empty word");
    }

    // 7. the one word a request line carries
    check(dir_ok("/some/where"), "a plain directory is fine");
    check(dir_ok("a/b-c.d_e/1"), "so is one with the punctuation a path may hold");
    check(!dir_ok(""), "empty is not a directory");
    check(!dir_ok("/some where"), "a space would be a second word on the line");
    check(!dir_ok("a\tb") && !dir_ok("a\nb") && !dir_ok("a\rb"), "so is a tab, a newline, a carriage return");
    check(!dir_ok(std::string(4097, 'x')), "and a path longer than a line's worth is refused");

    if (fails)
        std::printf("FAILED: %d tap rule checks\n", fails);
    else
        std::printf("ok: all tap rules hold\n");
    return fails ? 1 : 0;
}
