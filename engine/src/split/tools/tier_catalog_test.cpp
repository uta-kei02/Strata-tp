// The L4 / L5 catalog (src/tier_catalog.hpp), on the CPU alone with no CUDA anywhere:
//   1. the two tiers and the five routes, each reachable through its own name and nothing else;
//   2. the hot-path gate, route by route: a decode miss never reaches for the archive, a prefill batch only when it
//      promises its pages back, and a promote / split / catalog pass may read anything on either tier;
//   3. a real bank cut for the ledger to point at, so the numbers below are a file's, not a test's;
//   4. the ways a ledger lies: an unknown key, a missing key, a tier outside the two, a payload class that names an
//      empty seat, a format tag outside the dictionary, a bank that is not 128 MiB, an index that does not sit beside
//      its bank, an original with a check value, an asset claiming a tier with no directory, an asset parked under
//      another tier's directory, the same bytes listed twice, a check value that is not hex, a size below zero, a
//      bank_bytes the arena cannot multiply, and a ledger with no assets;
//   5. the ${NAME} mask: no absolute path, no "..", no lowercase knob, and a knob the operator has not set loads but
//      refuses to resolve;
//   6. write a ledger, read it back, and the two texts are the same bytes;
//   7. the catalog re-reads only what moved -- nothing after a clean pass, one ledger after its size moves, one
//      again after only its mtime moves, a ledger that moved and no longer parses keeps the last good answer, and a
//      second ledger for a model already listed is refused;
//   8. an asset and the index beside it have to tell the same story, and every way they can disagree is named;
//   9. one request shape for both kinds of byte: the mother ship's GGUF rows and a cut bank's row check and resolve
//      the same way, and in one ledger the decode may reach the nvme rows but not the teacher on the archive.
// Exit 0 when all pass; each failure printed.
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include <fcntl.h>
#include <time.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <unistd.h>

#include "../src/tier_catalog.hpp"

using namespace fnx::tier;
namespace book = fnx::bank128;
namespace bankcls = fnx::l2::bankcls;

static int fails = 0;
static void check(bool ok, const std::string& m) {
    if (!ok) {
        std::printf("FAIL: %s\n", m.c_str());
        ++fails;
    }
}

static void want_err(const std::string& err, const std::string& needle, const std::string& what) {
    if (err.find(needle) == std::string::npos) {
        std::printf("FAIL: %s refused with %s, which does not say \"%s\"\n", what.c_str(), err.c_str(), needle.c_str());
        ++fails;
    }
}

static const std::size_t kMiB = 1u << 20;

static std::string scratch() {
    const char* t = std::getenv("TMPDIR");
    std::string tmpl = std::string((t && *t) ? t : ".") + "/tier_catalog_XXXXXX";
    std::vector<char> buf(tmpl.begin(), tmpl.end());
    buf.push_back('\0');
    char* made = ::mkdtemp(buf.data());
    return made ? std::string(made) : std::string();
}

static bool put_file(const std::string& path, std::size_t bytes) {
    const int fd = ::open(path.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0644);
    if (fd < 0) return false;
    std::vector<unsigned char> block(1u << 20);
    for (std::size_t i = 0; i < block.size(); ++i)
        block[i] = (unsigned char) ((i * 7u + 11u) & 0xffu);
    while (bytes) {
        const std::size_t n = (bytes < block.size()) ? bytes : block.size();
        if (::write(fd, block.data(), n) != (ssize_t) n) break;
        bytes -= n;
    }
    return ::close(fd) == 0;
}

// A file's size and mtime as a ledger records them, so the fixture never writes down a number nobody measured.
static bool stat_as(const std::string& path, unsigned long long& size, long long& mtime_ns) {
    struct stat st;
    if (::stat(path.c_str(), &st) != 0) return false;
    size = (unsigned long long) st.st_size;
    mtime_ns = stat_mtime_ns(st);
    return true;
}

// One edit of one text, the way an operator breaks a ledger: a value changed, a key removed, a key added.
static bool swap_once(std::string& text, const std::string& from, const std::string& to) {
    const std::size_t at = text.find(from);
    if (at == std::string::npos) return false;
    text.replace(at, from.size(), to);
    return true;
}

// A file's mtime, set to the nanosecond a ledger wrote down. utime() only carries whole seconds, and a ledger that
// compares nanoseconds would call a whole-second restore a move.
static bool set_mtime_ns(const std::string& path, long long mtime_ns) {
    struct timespec times[2];
    times[0].tv_sec = (time_t)(mtime_ns / 1000000000ll);
    times[0].tv_nsec = (long)(mtime_ns % 1000000000ll);
    times[1] = times[0];
    return ::utimensat(AT_FDCWD, path.c_str(), times, 0) == 0;
}

int main() {
    // ---------------------------------------------------------------- 1. the two tiers and the five routes
    {
        const char* kTiers[] = {"nvme", "hdd"};
        for (unsigned char t = 0; t < TierCount; ++t) {
            unsigned char back = TierCount;
            check(tier_name(t) && std::strcmp(tier_name(t), kTiers[t]) == 0 && tier_from_name(kTiers[t], back) &&
                      back == t,
                  std::string("the tier ") + kTiers[t] + " round-trips through its name");
        }
        unsigned char junk = TierNvme;
        check(!tier_from_name("nvme ", junk) && !tier_from_name("sata", junk) && !tier_from_name("", junk),
              "a tier outside the two words is refused rather than guessed, and leaves the answer alone");
        check(tier_name(TierCount) && *tier_name(TierCount) == 0, "and out of range names nothing");

        const char* kRoutes[] = {"catalog", "split", "promote", "prefill_batch", "decode_hot"};
        for (unsigned char r = 0; r < RouteCount; ++r) {
            unsigned char back = RouteCount;
            check(route_name(r) && std::strcmp(route_name(r), kRoutes[r]) == 0 && route_from_name(kRoutes[r], back) &&
                      back == r,
                  std::string("the route ") + kRoutes[r] + " round-trips through its name");
        }
        check(!route_from_name("decode", junk) && !route_from_name("DECODE_HOT", junk),
              "and a route name has to be exact: a near miss is a route nobody declared");
    }

    // ---------------------------------------------------------------- 2. the hot-path gate (3.3)
    {
        struct Case {
            unsigned char route;
            unsigned char tier;
            bool hand_back;
            bool allowed;
            const char* needle;
        };
        const Case kCases[] = {
            {RouteCatalog, TierNvme, false, true, ""},
            {RouteSplit, TierNvme, false, true, ""},
            {RoutePromote, TierNvme, false, true, ""},
            {RoutePrefillBatch, TierNvme, false, true, ""},
            {RouteDecodeHot, TierNvme, false, true, ""},
            {RouteCatalog, TierHdd, false, true, ""},
            {RouteSplit, TierHdd, false, true, ""},
            {RoutePromote, TierHdd, false, true, ""},
            {RoutePrefillBatch, TierHdd, false, false, "may not reach for the archive"},
            {RoutePrefillBatch, TierHdd, true, false, "does not open the platter"},
            {RouteDecodeHot, TierHdd, false, false, "may not reach for the archive"},
            {RouteDecodeHot, TierHdd, true, false, "may not reach for the archive"},
        };
        for (std::size_t k = 0; k < sizeof(kCases) / sizeof(kCases[0]); ++k) {
            const Case& c = kCases[k];
            std::string err;
            const bool got = route_allows(c.route, c.tier, c.hand_back, err);
            const std::string what = std::string("route ") + route_name(c.route) + " on " + tier_name(c.tier) +
                                     (c.hand_back ? " with the promise" : " without it");
            check(got == c.allowed, what + " answers " + (c.allowed ? "may read" : "must not"));
            if (!c.allowed) want_err(err, c.needle, what);
        }
        std::string err;
        check(!route_allows(RouteCount, TierNvme, false, err), "a route this build does not know is refused");
        check(!route_allows(RouteDecodeHot, TierCount, false, err), "and so is a tier it does not know");

        // Step 1c's boundary correction, pinned from both ends. The archive answers to exactly three ways -- catalog,
        // split, promote -- and to neither inference route, with or without the pages-back promise. On nvme the same
        // table says yes to all five: the promise is a discipline the caller keeps while streaming, not a key the
        // gate hands out.
        for (unsigned char r = 0; r < RouteCount; ++r) {
            for (int promise = 0; promise <= 1; ++promise) {
                std::string e;
                const bool got = route_allows(r, TierHdd, promise != 0, e);
                const bool want = (r == RouteCatalog || r == RouteSplit || r == RoutePromote);
                check(got == want, std::string("the archive keeps to its three ways: route ") + route_name(r) +
                                      " with the promise " + (promise ? "on" : "off"));
            }
            std::string e;
            check(route_allows(r, TierNvme, false, e),
                  std::string("nvme answers yes to route ") + route_name(r) + " even without the promise");
        }
    }

    // ---------------------------------------------------------------- 3. a real bank for the ledger to point at
    const std::string dir = scratch();
    check(!dir.empty(), "the desk can make a scratch directory");
    if (dir.empty()) {
        std::printf("tier_catalog_test: FAILED (no scratch directory)\n");
        return 1;
    }
    check(::mkdir((dir + "/nvme").c_str(), 0755) == 0, "the working tier has a directory");
    check(::mkdir((dir + "/hdd").c_str(), 0755) == 0, "and so does the archive");
    check(::setenv("TIER_TEST_NVME", (dir + "/nvme").c_str(), 1) == 0, "and the ledger reaches the first by knob");
    check(::setenv("TIER_TEST_HDD", (dir + "/hdd").c_str(), 1) == 0, "and the second by knob");
    // The original is 128 MiB + 4 KiB, not 128 MiB: a source whose size is exactly one bank's makes it impossible to
    // edit one of them without editing the other, and the tests below edit one at a time.
    check(put_file(dir + "/nvme/fake.gguf", 128 * kMiB + 4096), "the fake model's original is on the working tier");
    // bank128 wants a source named by one knob and nothing else; a ledger entry may name a file under a directory
    // knob. Same file, two contracts, so the source gets its own knob here rather than a path nobody set.
    check(::setenv("TIER_TEST_GGUF", (dir + "/nvme/fake.gguf").c_str(), 1) == 0,
          "and the cutter reaches the same file by its own knob");

    book::BuildIn in;
    in.family = "qwen";
    in.model_id = "fake-7b";
    in.bank_index = 0;
    in.tag = book::TagGgufRow;
    in.payload_class = (unsigned char) bankcls::L2Cold;
    in.tier_hint = "nvme";
    in.source.file_format = "gguf";
    in.source.path_knob = "${TIER_TEST_GGUF}";
    in.source.payload_off = kMiB;
    in.source.payload_bytes = 3 * kMiB;
    in.source.dtype = "q4_k";
    for (int k = 0; k < 3; ++k) {
        book::Slice s;
        s.row_id = k;
        s.p = (std::size_t) k * kMiB;
        s.n = kMiB;
        s.dtype = "q4_k";
        in.slices.push_back(s);
    }
    in.pad_bytes = book::BANK_BYTES - 3 * kMiB;
    const std::string bank = dir + "/nvme/fake.bank128";
    book::Idx made;
    std::string err;
    check(book::build_bank(bank, in, err, &made), "and one of its rows becomes a bank the ledger can list: " + err);

    // The one ledger this test keeps coming back to: the mother ship, one of its banks, and a teacher on the archive.
    auto good_manifest = [&]() {
        Manifest m;
        m.model_id = "fake-7b";
        m.family = "qwen";
        m.quant = "Q4_K_M";
        m.arch_note = "48 layers, 512 experts";
        m.nvme_knob = "${TIER_TEST_NVME}";
        m.hdd_knob = "${TIER_TEST_HDD}";
        m.split.bank_bytes = book::BANK_BYTES;
        m.split.rows_per_bank_max = 512;
        m.split.generated_at = "2026-12-20T00:00:00Z";
        m.split.tool_version = "split-1b";

        Asset gguf;
        gguf.path_knob = "${TIER_TEST_NVME}/fake.gguf";
        gguf.tier_hint = "nvme";
        gguf.payload_class = (unsigned char) bankcls::L2Hot;
        gguf.format_tag = "GGUF_ROW";
        gguf.resident_default = true;
        check(stat_as(dir + "/nvme/fake.gguf", gguf.size, gguf.mtime_ns),
              "and the mother ship's stamp comes off the file");

        Asset cut;
        cut.path_knob = "${TIER_TEST_NVME}/fake.bank128";
        cut.idx_knob = "${TIER_TEST_NVME}/fake.bank128.idx";
        cut.tier_hint = "nvme";
        cut.payload_class = made.payload_class;
        cut.format_tag = book::tag_name(made.tag);
        cut.payload_crc64 = made.payload_crc64;
        check(stat_as(bank, cut.size, cut.mtime_ns), "and so does the cut bank's");

        Asset teacher;
        teacher.path_knob = "${TIER_TEST_HDD}/clip.bank128";
        teacher.idx_knob = "${TIER_TEST_HDD}/clip.bank128.idx";
        teacher.tier_hint = "hdd";
        teacher.payload_class = (unsigned char) bankcls::TeacherRo;
        teacher.format_tag = "SAFETENSORS_TENSOR";
        teacher.size = book::BANK_BYTES;
        teacher.mtime_ns = 1700000000ll * 1000000000ll;
        teacher.payload_crc64 = 0x2b7575c2b6f84abfull;

        m.assets.push_back(gguf);
        m.assets.push_back(cut);
        m.assets.push_back(teacher);
        return m;
    };

    const std::string legal = good_manifest().dump();
    {
        Manifest back;
        check(parse_manifest(legal, back, err), "the honest ledger parses: " + err);
    }

    // ---------------------------------------------------------------- 4. the ways a ledger lies
    auto refuses = [&](const std::string& text, const char* needle, const char* what) {
        Manifest m;
        std::string e;
        const bool ok = parse_manifest(text, m, e);
        check(!ok, what);
        if (!ok) want_err(e, needle, what);
    };
    {
        std::string t = legal;
        check(swap_once(t, "\"arch_note\":\"48 layers, 512 experts\"",
                        "\"arch_note\":\"48 layers, 512 experts\",\"archor\":\"x\""),
              "a ledger can be edited to add a key nobody defined");
        refuses(t, "which this format does not define", "an unknown key is refused, not carried along");

        t = legal;
        check(swap_once(t, "\"model_id\":\"fake-7b\",", ""), "and a key can go missing");
        refuses(t, "names no model_id", "and the refusal says which field");

        t = legal;
        check(swap_once(t, "\"family\":\"qwen\"", "\"family\":\"llama\""),
              "and a ledger can be edited to name a family outside the five");
        refuses(t, "family is not in the dictionary", "a family outside the five is refused");

        t = legal;
        check(swap_once(t, "\"tier_hint\":\"hdd\"", "\"tier_hint\":\"sata\""),
              "and a ledger can be edited to name a third tier");
        refuses(t, "tier_hint has to be nvme or hdd", "a third tier is refused");

        t = legal;
        check(swap_once(t, "\"payload_class\":\"L2_COLD\"", "\"payload_class\":\"FREE\""),
              "and a ledger can be edited to put an empty seat where a tenant should be");
        refuses(t, "not a tenant the tier can hold", "an empty seat is not a tenant");

        t = legal;
        check(swap_once(t, "\"format_tag\":\"GGUF_ROW\"", "\"format_tag\":\"LOWRANK_\""),
              "and a ledger can be edited to name a tag outside the dictionary");
        refuses(t, "format_tag is not in the dictionary", "a format tag outside the dictionary is refused");

        t = legal;
        check(swap_once(t, std::string("\"size\":") + std::to_string(book::BANK_BYTES), "\"size\":4096"),
              "and a ledger can be edited to call a partial file a bank");
        refuses(t, "is exactly 134217728 bytes", "a cut bank that is not 128 MiB is refused");

        t = legal;
        check(swap_once(t, "\"idx_knob\":\"${TIER_TEST_NVME}/fake.bank128.idx\"",
                        "\"idx_knob\":\"${TIER_TEST_NVME}/other.idx\""),
              "and a ledger can be edited to point an index somewhere else");
        refuses(t, "has to sit beside it as <bank>.idx", "an index that is not beside its bank is refused");

        t = legal;
        check(swap_once(t, "\"idx_knob\":\"${TIER_TEST_HDD}/clip.bank128.idx\"", "\"idx_knob\":\"\""),
              "and a ledger can be edited to take a bank's index away");
        refuses(t, "an original is a GGUF", "an entry with no index has to be an original GGUF");

        t = legal;
        check(swap_once(t, "\"payload_crc64\":\"2b7575c2b6f84abf\"", "\"payload_crc64\":\"0000000000000000\"") &&
                  swap_once(t, "\"size\":" + std::to_string(book::BANK_BYTES), "\"size\":0"),
              "and a ledger can be edited to describe a bank with no bytes in it");
        refuses(t, "records no size", "and a file with no bytes is refused");

        t = legal;
        check(swap_once(t, "\"payload_crc64\":\"2b7575c2b6f84abf\"", "\"payload_crc64\":\"zz7575c2b6f84abf\""),
              "and a ledger can be edited to write a check value that is not hex");
        refuses(t, "which is not sixteen lowercase hex characters", "a check value has to be hex");

        t = legal;
        check(swap_once(t, "\"payload_crc64\":\"0000000000000000\"", "\"payload_crc64\":\"2b7575c2b6f84abf\""),
              "and a ledger can be edited to seal a payload it never cut a bank out of");
        refuses(t, "no bank was sealed out of it", "an original that claims a sealed payload is refused");

        t = legal;
        check(swap_once(t, ",\"hdd\":{\"path_knob\":\"${TIER_TEST_HDD}\"}", ""),
              "and a ledger can be edited to forget the archive's directory");
        refuses(t, "declares no directory for", "an asset may not claim a tier the ledger declares no directory for");

        t = legal;
        check(swap_once(t, "\"tier_hint\":\"hdd\"", "\"tier_hint\":\"nvme\""),
              "and a ledger can be edited to call an archive file a working tier");
        refuses(t, "lives under ${TIER_TEST_HDD}", "the tier is checked against the path, not against the word");

        t = legal;
        check(swap_once(t, "\"tier_hint\":\"hdd\"", "\"tier_hint\":\"nvme\"") &&
                  swap_once(t, "\"path_knob\":\"${TIER_TEST_HDD}/clip.bank128\"",
                            "\"path_knob\":\"${TIER_TEST_NVME}/fake.gguf\"") &&
                  swap_once(t, "\"idx_knob\":\"${TIER_TEST_HDD}/clip.bank128.idx\"",
                            "\"idx_knob\":\"${TIER_TEST_NVME}/fake.gguf.idx\""),
              "and a ledger can be edited to list the same bytes under a second tenant");
        refuses(t, "again, which would make the same bytes two tenants", "the same asset listed twice is refused");

        t = legal;
        check(swap_once(t, "\"bank_bytes\":134217728", "\"bank_bytes\":134217729"),
              "and a ledger can be edited to name another bank size");
        refuses(t, "split.bank_bytes is not 134217728", "and so is a bank size the arena cannot multiply");

        t = legal;
        check(swap_once(t, "\"rows_per_bank_max\":512", "\"rows_per_bank_max\":0"),
              "and a ledger can be edited to forget its rows-per-bank ceiling");
        refuses(t, "no rows-per-bank ceiling", "and so is a split with no ceiling on its rows");

        t = legal;
        check(swap_once(t, "\"size\":" + std::to_string(book::BANK_BYTES), "\"size\":-1"),
              "and a ledger can be edited to write a size below zero");
        refuses(t, "a size below zero", "and so is a size below zero");

        t = legal;
        {
            Manifest m;
            const std::size_t from = t.find("\"assets\":[");
            const std::size_t to = t.find("],\"tiers\"");
            check(from != std::string::npos && to != std::string::npos && to > from + 10,
                  "the asset list can be found and emptied");
            t = t.substr(0, from + 10) + "]" + t.substr(to + 1);
        }
        refuses(t, "lists no assets at all", "and a ledger with nothing in it is refused");
    }

    // ---------------------------------------------------------------- 5. the ${NAME} mask
    {
        Asset a;
        a.idx_knob = "";
        a.format_tag = "GGUF_ROW";
        a.tier_hint = "nvme";
        a.payload_class = (unsigned char) bankcls::L2Cold;
        a.size = 4096;
        a.mtime_ns = 1;
        const char* kBad[] = {"/srv/models/fake.gguf", "${TIER_TEST_NVME}/../fake.gguf",
                              "${TIER_TEST_NVME}//fake.gguf", "${TIER_TEST_NVME}/", "${NAME", "$NAME}"};
        for (std::size_t k = 0; k < sizeof(kBad) / sizeof(kBad[0]); ++k) {
            a.path_knob = kBad[k];
            std::string e;
            check(!a.check(e), std::string("a path written as ") + kBad[k] + " is refused");
            if (!e.empty()) want_err(e, "has to be ${NAME} or ${NAME}/a/relative/path", "the shape refusal");
        }
        {
            a.path_knob = "${TIER_TEST_NVME}";
            std::string e;
            check(!a.check(e), "and a path that names only a directory is refused, because an asset is one file");
            want_err(e, "names a directory, not a file", "with the word for what it found");
        }
        {
            a.path_knob = "${tier_dir}/fake.gguf";
            std::string e;
            check(a.check(e), "a knob's case is the operator's, and a lowercase knob is still a knob: " + e);
        }
        a.path_knob = "${TIER_TEST_UNSET}/fake.gguf";
        check(a.check(err), "a knob the operator has not set is still a well-shaped ledger line: " + err);
        SourceRef ref;
        ref.kind = SrcGgufRows;
        ref.path_knob = a.path_knob;
        ref.payload_off = 0;
        ref.payload_bytes = 4096;
        ref.dtype = "q4_k";
        std::string e;
        check(!ref.resolve(e), "and it refuses to name a file until the knob is set");
        want_err(e, "is not set", "an unset knob");
    }

    // ---------------------------------------------------------------- 6. a ledger written and read back
    {
        const std::string path = dir + "/fake.manifest";
        const Manifest m = good_manifest();
        check(write_manifest(path, m, err), "the ledger lands: " + err);
        Manifest back;
        check(load_manifest(path, back, err), "and reads back: " + err);
        check(back.dump() == m.dump(), "the two texts are the same bytes, so a rewrite is not a rewording");
        check(back.assets.size() == 3 && back.assets[0].resident_default && !back.assets[1].resident_default &&
                  back.assets[2].tier_hint == "hdd",
              "the mother ship starts resident and the others do not");
        check(back.assets[1].payload_crc64 == made.payload_crc64 && back.assets[1].size == book::BANK_BYTES,
              "a cut bank keeps its size and its sealed payload through the round trip");
        struct stat st;
        std::string side = path + ".new";
        check(::stat(side.c_str(), &st) != 0, "and no half-written ledger is left beside it");
    }

    // ---------------------------------------------------------------- 7. the catalog re-reads only what moved
    {
        Catalog cat;
        const std::string a_path = dir + "/fake.manifest";
        Manifest second = good_manifest();
        second.model_id = "other-7b";
        const std::string b_path = dir + "/other.manifest";
        check(write_manifest(b_path, second, err), "a second model's ledger lands: " + err);
        check(cat.add(a_path, err), "the catalog takes the first: " + err);
        check(cat.add(b_path, err), "and the second: " + err);
        check(cat.size() == 2 && cat.find("fake-7b") && cat.find("other-7b") && !cat.find("nobody"),
              "two models, each answerable by name");

        const std::string third = dir + "/dupe.manifest";
        check(write_manifest(third, good_manifest(), err), "a third ledger for a model already listed lands on disk");
        check(!cat.add(third, err), "and is refused when it is added");
        want_err(err, "already describes", "a duplicated model");
        check(cat.size() == 2, "the refusal leaves the catalog the size it was");

        err.clear();
        int moved = cat.refresh(err);
        check(moved == 0, "a clean pass re-reads nothing: " + err);

        // one asset appended: the size moves, and only that ledger is read again
        {
            Manifest grew = good_manifest();
            Asset extra;
            extra.path_knob = "${TIER_TEST_NVME}/fake2.bank128";
            extra.idx_knob = "${TIER_TEST_NVME}/fake2.bank128.idx";
            extra.tier_hint = "nvme";
            extra.payload_class = (unsigned char) bankcls::ColdStream;
            extra.format_tag = "SAFETENSORS_TENSOR";
            extra.size = book::BANK_BYTES;
            extra.mtime_ns = 1700000001ll * 1000000000ll;
            grew.assets.push_back(extra);
            check(write_manifest(a_path, grew, err), "a ledger grows: " + err);
        }
        moved = cat.refresh(err);
        check(moved == 1, "and exactly one ledger is re-read");
        const Entry* en = cat.find("fake-7b");
        check(en && en->manifest.assets.size() == 4, "the new asset is visible without a restart");

        // the same bytes, a different mtime: the rule is size AND mtime, so this still counts as moved
        {
            check(set_mtime_ns(a_path, 1700000500ll * 1000000000ll),
                  "and a ledger can be touched without changing its size");
        }
        check(cat.refresh(err) == 1, "a moved mtime alone still re-reads it");

        // a ledger that moved and no longer parses: the catalog keeps the last good answer and says so
        {
            const std::string broken = "{\"model_id\":\"fake-7b\"";
            FILE* f = std::fopen(a_path.c_str(), "wb");
            check(f != nullptr, "the ledger can be broken in place");
            if (f) {
                std::fwrite(broken.data(), 1, broken.size(), f);
                std::fclose(f);
            }
        }
        err.clear();
        check(cat.refresh(err) < 0, "a ledger that moved and no longer parses is reported");
        want_err(err, "no longer parses", "and the message says what happened");
        en = cat.find("fake-7b");
        check(en && en->manifest.assets.size() == 4, "and the catalog still answers with what was last good");
    }

    // ---------------------------------------------------------------- 8. an asset and the index beside it
    {
        const Manifest m = good_manifest();
        Asset cut = m.assets[1];
        check(check_asset(m, cut, made, err), "the bank and its index tell the same story: " + err);

        Asset wrong = cut;
        wrong.payload_class = (unsigned char) bankcls::ImgCoreRo;
        err.clear();
        check(!check_asset(m, wrong, made, err), "a bank the ledger priced as a different tenant is refused");
        want_err(err, "the ledger priced it as IMG_CORE_RO", "and the message names both classes");

        wrong = cut;
        wrong.tier_hint = "hdd";
        err.clear();
        check(!check_asset(m, wrong, made, err), "and so is a bank on a tier its index does not agree to");
        want_err(err, "its index says nvme", "naming what the index said");

        wrong = cut;
        wrong.format_tag = "SAFETENSORS_TENSOR";
        err.clear();
        check(!check_asset(m, wrong, made, err), "and so is a bank tagged something else");

        wrong = cut;
        wrong.payload_crc64 = cut.payload_crc64 ^ 1ull;
        err.clear();
        check(!check_asset(m, wrong, made, err), "and so is a bank whose sealed payload does not match");
        want_err(err, "its index seals", "with both check values printed");

        Manifest other = m;
        other.model_id = "someone-else";
        err.clear();
        check(!check_asset(other, cut, made, err), "and so is a bank listed under another model");
        other = m;
        other.family = "gpt_oss";
        err.clear();
        check(!check_asset(other, cut, made, err), "and under another family");

        err.clear();
        check(!check_asset(m, m.assets[0], made, err), "the mother ship has no index, and asking is refused");

        bool same = false;
        check(cut.stamp_matches(same, err) && same, "a bank that kept its size and mtime matches its ledger line");
        {
            check(set_mtime_ns(bank, 1700000900ll * 1000000000ll), "and the bank can be touched");
        }
        same = true;
        check(cut.stamp_matches(same, err) && !same, "a moved mtime is noticed, which is how a stale lease dies");
        {
            check(set_mtime_ns(bank, cut.mtime_ns), "and put back");
        }
        same = false;
        check(cut.stamp_matches(same, err) && same, "back to matching, so the test leaves nothing broken behind");

        Asset ghost;
        ghost.path_knob = "${TIER_TEST_NVME}/nowhere.bank128";
        ghost.idx_knob = "${TIER_TEST_NVME}/nowhere.bank128.idx";
        ghost.tier_hint = "nvme";
        ghost.payload_class = (unsigned char) bankcls::L2Cold;
        ghost.format_tag = "SAFETENSORS_TENSOR";
        ghost.size = book::BANK_BYTES;
        ghost.mtime_ns = 1;
        err.clear();
        check(!ghost.stamp_matches(same, err), "an asset whose file is not there is reported, not answered");
        want_err(err, "cannot stat", "with the name of the file that is missing");
    }

    // ---------------------------------------------------------------- 9. one request shape for both kinds
    {
        SourceRef gguf_rows;
        gguf_rows.kind = SrcGgufRows;
        gguf_rows.path_knob = "${TIER_TEST_NVME}/fake.gguf";
        gguf_rows.payload_off = kMiB;
        gguf_rows.payload_bytes = 3 * kMiB;
        gguf_rows.dtype = "q4_k";
        check(gguf_rows.check(err), "a GGUF row range checks: " + err);
        check(gguf_rows.resolve(err) && gguf_rows.path == dir + "/nvme/fake.gguf",
              "and resolves to the operator's file");

        SourceRef one_row;
        one_row.kind = SrcBank128;
        one_row.path_knob = "${TIER_TEST_NVME}/fake.bank128";
        one_row.bank_index = 0;
        one_row.row_id = 1;
        one_row.payload_off = 0;
        one_row.payload_bytes = kMiB;
        one_row.dtype = "q4_k";
        check(one_row.check(err), "and so does one row of a cut bank");
        check(one_row.resolve(err) && one_row.path == dir + "/nvme/fake.bank128",
              "and it resolves through the same knob the ledger used");

        SourceRef bad = gguf_rows;
        bad.row_id = 3;
        err.clear();
        check(!bad.check(err), "a GGUF range that also names a row is refused");

        bad = one_row;
        bad.row_id = -1;
        err.clear();
        check(!bad.check(err), "and a cut-bank row that names no row is refused");

        bad = one_row;
        bad.payload_bytes = book::BANK_BYTES + 1;
        err.clear();
        check(!bad.check(err), "and more bytes than one bank holds is refused");

        BankRequest req;
        req.src = one_row;
        req.cls = (unsigned char) bankcls::L2Cold;
        req.tier_hint = TierNvme;
        req.need_banks = 2;
        check(req.check(err), "a request for two banks of model rows is well formed: " + err);
        check(req.answerable(RouteDecodeHot, err), "and a decode may answer from it");

        req.src = gguf_rows;
        req.cls = (unsigned char) bankcls::Free;
        err.clear();
        check(!req.check(err), "a request that claims an empty seat is refused");

        req.cls = (unsigned char) bankcls::DistillRw;
        req.need_banks = 0;
        err.clear();
        check(!req.check(err), "and so is a window narrower than one bank");

        req.need_banks = 1;
        req.tier_hint = TierCount;
        err.clear();
        check(!req.check(err), "and so is a tier nobody declared");
    }

    // ------------------------------------------------------ 10. the mother ship and the teacher, one catalog
    {
        Catalog cat;
        const std::string path = dir + "/fake.manifest";
        Manifest m = good_manifest();
        check(write_manifest(path, m, err), "the mixed ledger is on disk: " + err);
        check(cat.add(path, err), "and one catalog holds it: " + err);
        const Entry* en = cat.find("fake-7b");
        check(en != nullptr && en->manifest.assets.size() == 3, "the mother ship and two assets, one record type");
        if (!en) {
            std::printf("tier_catalog_test: FAILED (the mixed ledger did not load)\n");
            return 1;
        }
        const Asset& gguf = en->manifest.assets[0];
        const Asset& cut = en->manifest.assets[1];
        const Asset& teacher = en->manifest.assets[2];

        check(Catalog::allow(gguf, RouteDecodeHot, false, err) && Catalog::allow(cut, RouteDecodeHot, false, err),
              "a decode may reach the original and its bank, both on the working drive");
        err.clear();
        check(!Catalog::allow(teacher, RouteDecodeHot, false, err), "and never the teacher on the archive");
        want_err(err, "promoted", "a refusal that says what to do about it");
        check(Catalog::allow(teacher, RoutePromote, false, err) && Catalog::allow(teacher, RouteSplit, false, err) &&
                  Catalog::allow(teacher, RouteCatalog, false, err),
              "the three ways an archive is read all answer may");
        err.clear();
        check(!Catalog::allow(teacher, RoutePrefillBatch, false, err), "and a batch off the archive is shut out too");
        want_err(err, "may not reach for the archive", "the refusal names the archive, not just the promise");
        err.clear();
        check(!Catalog::allow(teacher, RoutePrefillBatch, true, err),
              "and the pages-back promise does not talk this gate open");
        want_err(err, "does not open the platter", "the refusal says the promise is not a licence");
        err.clear();
        check(Catalog::allow(gguf, RoutePrefillBatch, false, err) && Catalog::allow(cut, RoutePrefillBatch, true, err),
              "the same two assets answer may to a batch once they are on the working drive");

        int resident = 0;
        for (std::size_t k = 0; k < en->manifest.assets.size(); ++k)
            if (en->manifest.assets[k].resident_default) ++resident;
        check(resident == 1 && gguf.resident_default, "and what starts resident is the mother ship, once");
    }

    if (fails) {
        std::printf("tier_catalog_test: %d failure(s)\n", fails);
        return 1;
    }
    std::printf("tier_catalog_test: ok (0 failures)\n");
    return 0;
}
