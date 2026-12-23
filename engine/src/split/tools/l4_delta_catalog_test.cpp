//  Step 4d: the difference shelf (src/l4_catalog.hpp), read off one manifest next to the whole-row banks it belongs
//  to, and the two ledgers it replaces (docs/step4_unified_bank_catalog_design.md 15). No CUDA, no card.
//
//  What has to be true before a graduation and a prompt pass are allowed to take their row lists from the catalog:
//
//    1. the shelf is parallel, never a replacement. A LOWRANK_DELTA / ACTIVE_CHAN_DELTA / BITPLANE_SLICE asset that
//       covers rows a whole-row bank already answers does not take those seats: `answer()` keeps naming the plain
//       bank (with its row length), `delta_answer()` names the difference beside it, and rows_conflict stays 0 --
//       two claims for one expert is the one thing this table may never say.
//    2. three tags, three counts. The breakdown by tag is what a Gate C reads to know a ledger really holds all
//       three shapes, and the basis/meta row (delta_decode.hpp:61's floor) is a row of the *difference*, never a
//       row of the model, so it is skipped and counted apart.
//    3. 3.3's gate asked of the difference itself: an archive delta is out of reach of a decode miss and of a prompt
//       batch, the shelf still knows it exists, and the two consumers refuse it with the route counted rather than
//       quietly dropping it.
//    4. the two consumers agree with the hand-written ledgers they replace. The fold row carries the very
//       bank/base/digest/tag a graduates-style line carries, so the engine's note below needs no new trust; the
//       organ carries the row's own check value and a named base, and an organ with no base to add itself onto is
//       refused here rather than twenty lines later. A difference priced no smaller than its whole row is counted
//       (fold_plan() declines it on the pass -- Why::NotWorth -- and this is the same fact seen at the boundary).
//    5. FNX_DELTA_FROM_CATALOG off is nothing at all: no shelf allocated, no answer, and not one word printed --
//       measured in a forked child with its own stderr, because "printed nothing" is a fact about bytes. With it on,
//       exactly one line per boundary. The whole-row answers are byte for byte the same in both positions.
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
#include <sys/wait.h>
#include <unistd.h>

#include "../src/bank_split.hpp"   // Step 4d: the same ledger read back by the desk's own verifier
#include "../src/delta_fold.hpp"
#include "../src/l4_catalog.hpp"

namespace book = fnx::bank128;
namespace bankcls = fnx::l2::bankcls;
namespace tier = fnx::tier;
namespace cut128 = fnx::split128;
namespace dfold = fnx::deltafold;
namespace nat = fnx::nat;
using namespace fnx::l4cat;

static int fails = 0;
static void check(bool ok, const std::string& m) {
    if (!ok) {
        std::printf("FAIL: %s\n", m.c_str());
        ++fails;
    }
}

static void want_err(const std::string& err, const std::string& needle, const std::string& what) {
    if (err.find(needle) == std::string::npos) {
        std::printf("FAIL: %s refused with %s, which does not say \"%s\"\n", what.c_str(), err.c_str(),
                    needle.c_str());
        ++fails;
    }
}

static const int kNL = 48;                 // model.hpp:43
static const int kNEXP = 512;
static const long long kRows = (long long) kNL * kNEXP;
static const long long kL47 = 47LL * 512LL;              // 24,064
static const std::size_t kRowBytes = 2662400;            // layer 47's wide row
static const std::size_t kBankBytes = 134217728;         // one bank
static const char* const kDigest = "5a43dd85f6b147f4";   // the base this fixture's differences were "learned" on

// The rows this fixture lays out, all of them inside layer 47's first dozen and a half.
static const long long kPlainFirst = 0;    // plain.bank128 answers rows 0..11
static const int kPlainRows = 12;
static const long long kLrFirst = 4;       static const int kLrRows = 4;      // dl  -> 24068..24071
static const long long kChFirst = 8;       static const int kChRows = 2;      // dc  -> 24072..24073
static const long long kPlFirst = 10;      static const int kPlRows = 2;      // dp  -> 24074..24075
static const long long kNoFirst = 20;      static const int kNoRows = 2;      // dn  -> no whole-row bank under it
static const long long kHddFirst = 22;     static const int kHddRows = 2;     // dh  -> on a platter
static const long long kMissFirst = 24;    static const int kMissRows = 2;    // da  -> its payload is not mounted
static const long long kDupeFirst = 4;     static const int kDupeRows = 2;    // dd  -> claims what dl already owns
// With the door shut a difference is booked the way Step 4a through 4c booked it: still onto a seat. Six of these
// fixture rows sit under no whole-row bank and join the seats; the ten that plain.bank128 answers first come back as
// claimed twice. Both numbers are the off contract, and they are the two the open door takes away.
static const int kOffExtraSeats = 6;       // dn 2 + dh 2 + da 2
static const int kOffSeatConflicts = 10;   // dl 4 + dc 2 + dp 2 + dd 2

static std::string g_dir, g_nvme, g_hdd;

static std::string scratch() {
    const char* t = std::getenv("TMPDIR");
    std::string tmpl = std::string((t && *t) ? t : ".") + "/l4_delta_XXXXXX";
    std::vector<char> buf(tmpl.begin(), tmpl.end());
    buf.push_back('\0');
    char* made = ::mkdtemp(buf.data());
    return made ? std::string(made) : std::string();
}

static bool put_sparse(const std::string& path, std::size_t bytes) {
    const int fd = ::open(path.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0644);
    if (fd < 0) return false;
    if (::ftruncate(fd, (off_t) bytes) != 0) {
        ::close(fd);
        return false;
    }
    return ::close(fd) == 0;
}

static bool stat_as(const std::string& path, unsigned long long& size, long long& mtime_ns) {
    struct stat st;
    if (::stat(path.c_str(), &st) != 0) return false;
    size = (unsigned long long) st.st_size;
    mtime_ns = (long long) st.st_mtim.tv_sec * 1000000000LL + (long long) st.st_mtim.tv_nsec;
    return true;
}

// One source record: the cut's own, so check() has nothing to refuse about where the bytes came from.
static void fill_source(book::Idx& ix) {
    ix.source.file_format = "gguf";
    ix.source.path_knob = "${L4T_SRC}";
    ix.source.payload_off = 0;
    ix.source.payload_bytes = 1u << 20;
    ix.source.dtype = "iq4_xs";
    ix.source.size = 1ULL << 30;
    ix.source.mtime = 1700000000;
}

// A whole-row bank's index, exactly the shape Step 1 cuts.
static bool make_plain_idx(const std::string& path, const std::string& model_id, long long bank_index,
                           const std::string& tier_hint, std::string& err) {
    book::Idx ix;
    ix.payload_class = (unsigned char) bankcls::ColdStream;
    ix.tag = book::TagGgufRow;
    ix.family = "qwen";
    ix.model_id = model_id;
    ix.bank_index = bank_index;
    ix.tier_hint = tier_hint;
    fill_source(ix);
    std::size_t at = 0;
    for (int k = 0; k < kPlainRows; ++k) {
        book::Row r;
        r.row_id = kPlainFirst + k;
        r.off_in_bank = at;
        r.bytes = kRowBytes;
        r.dtype = "iq4_xs";
        r.quant = "iq4_xs";
        r.crc64 = (unsigned long long) (0x9e3779b97f4a7c15ULL + (unsigned long long) (k + 1) * 0x100000001b3ULL);
        ix.rows.push_back(r);
        at += kRowBytes;
    }
    ix.payload_crc64 = 0x0123456789abcdefULL;
    return book::write_idx(path, ix, err);
}

// A difference bank's index: one of the three tags, its own delta record, its rows at the payload width the tag
// really has (a rank-1 coefficient row is 8 bytes, a masked channel row is wide, one plane is narrower still), and
// optionally the basis row above delta_decode.hpp:61's floor.
static bool make_delta_idx(const std::string& path, const std::string& model_id, long long bank_index,
                           const std::string& tier_hint, unsigned char tag, long long first_row, int n_rows,
                           std::size_t row_bytes, bool with_meta, std::string& err) {
    book::Idx ix;
    ix.payload_class = (unsigned char) bankcls::DistillRw;
    ix.tag = tag;
    ix.family = "qwen";
    ix.model_id = model_id;
    ix.bank_index = bank_index;
    ix.tier_hint = tier_hint;
    fill_source(ix);
    ix.delta.kind = book::tag_name(tag);
    ix.delta.base_digest = kDigest;
    if (tag == book::TagLowrankDelta) ix.delta.rank = 1;
    if (tag == book::TagActiveChanDelta) ix.delta.chan_mask_off = 33704256;   // inside the bank, as bank128.hpp:891 wants
    if (tag == book::TagBitplaneSlice) {
        ix.delta.plane_index = 1;
        ix.delta.scale = "1.25";
        ix.delta.unit = "2.5";   // 1.25 times plane 1: the two decimals are one number seen twice (bank128.hpp:928)
    }
    std::size_t at = 0;
    for (int k = 0; k < n_rows; ++k) {
        book::Row r;
        r.row_id = first_row + k;
        r.off_in_bank = at;
        r.bytes = row_bytes;
        r.dtype = "f32";
        r.quant = "iq4_xs";
        r.crc64 = (unsigned long long) (0xc2b2ae3d27d4eb4fULL + (unsigned long long) (k + 1) * 0x9e3779b97f4a7c15ULL);
        ix.rows.push_back(r);
        at += row_bytes;
    }
    if (with_meta) {
        book::Row r;
        r.row_id = fnx::delta::DELTA_META_ROW_ID0 + bank_index;
        r.off_in_bank = at;
        r.bytes = 19660800;
        r.dtype = "f32";
        r.crc64 = 0x1122334455667788ULL;
        ix.rows.push_back(r);
    }
    ix.payload_crc64 = 0x0123456789abcdefULL;
    return book::write_idx(path, ix, err);
}

// What a bank of zeros really folds to, so a verifier that reads the bytes back is not fooled by a number the
// fixture invented: bank_split.hpp's verify_ledger opens the file, folds 1 MiB at a time and compares every row span
// as well as the whole bank (src/bank128.hpp:1856-1930). Chaining the same fold the tool uses is the whole trick.
static unsigned long long zeros_crc(std::size_t n) {
    static const std::vector<unsigned char> z(1u << 20, 0);
    unsigned long long c = 0;
    for (std::size_t done = 0; done < n;) {
        const std::size_t w = (n - done < z.size()) ? (n - done) : z.size();
        c = book::crc64_xz(z.data(), w, c);
        done += w;
    }
    return c;
}

// Two difference banks laid the way encode-delta lays them: model rows first, and above them the index's own basis
// row at delta_decode.hpp:61's floor -- the *same* number in both banks, because a basis row belongs to the
// difference and not to a row of the model (l4_catalog.hpp:420-423 skips it, and Step 4d's real ledger holds four of
// them at once). Every check value here is measured off the file, so the only thing left to disagree about is the
// row table.
static bool make_measured_delta_idx(const std::string& path, const std::string& model_id, long long bank_index,
                                    long long first_row, int n_rows, std::size_t row_bytes,
                                    unsigned long long bank_crc, std::string& err) {
    book::Idx ix;
    ix.payload_class = (unsigned char) bankcls::DistillRw;
    ix.tag = book::TagLowrankDelta;
    ix.family = "qwen";
    ix.model_id = model_id;
    ix.bank_index = bank_index;
    ix.tier_hint = "nvme";
    fill_source(ix);
    ix.delta.kind = book::tag_name(book::TagLowrankDelta);
    ix.delta.base_digest = kDigest;
    ix.delta.rank = 1;
    std::size_t at = 0;
    for (int k = 0; k < n_rows; ++k) {
        book::Row r;
        r.row_id = first_row + k;
        r.off_in_bank = at;
        r.bytes = row_bytes;
        r.dtype = "f32";
        r.quant = "iq4_xs";
        r.crc64 = zeros_crc(row_bytes);
        ix.rows.push_back(r);
        at += row_bytes;
    }
    book::Row meta;
    meta.row_id = fnx::delta::DELTA_META_ROW_ID0;   // the number every difference index shares
    meta.off_in_bank = at;
    meta.bytes = 1024;
    meta.dtype = "f32";
    meta.crc64 = zeros_crc(1024);
    ix.rows.push_back(meta);
    ix.payload_crc64 = bank_crc;
    return book::write_idx(path, ix, err);
}

// One ledger record. `payload_there` decides whether the record describes a mounted file or an archive that is not;
// either way the size and the stamp are read off the real file when it is there, so no number below is unchecked.
static tier::Asset make_asset(const std::string& knob, const std::string& leaf, const std::string& tier_hint,
                              unsigned char cls, const std::string& format_tag, long long row_base,
                              bool payload_there) {
    tier::Asset a;
    a.path_knob = knob + "/" + leaf;
    a.idx_knob = a.path_knob + book::IDX_SUFFIX;
    a.tier_hint = tier_hint;
    a.payload_class = cls;
    a.format_tag = format_tag;
    a.row_base = row_base;
    unsigned long long sz = 0;
    long long mt = 0;
    if (payload_there) {
        std::string got, e;
        if (book::resolve_ref(a.path_knob, got, e) && stat_as(got, sz, mt)) {
            a.size = sz;
            a.mtime_ns = mt;
        }
    }
    if (a.size == 0) {
        a.size = kBankBytes;
        a.mtime_ns = 1700000001000000000LL;
    }
    a.payload_crc64 = 0x0123456789abcdefULL;
    return a;
}

// The manifest this fixture reads, in its two spellings: the same assets, and a note that says the ledger moved.
static bool write_ledger_note(const std::string& path, const std::string& model_id,
                              const std::vector<tier::Asset>& assets, const std::string& note, std::string& err);

static bool write_ledger(const std::string& path, const std::string& model_id,
                         const std::vector<tier::Asset>& assets, std::string& err) {
    return write_ledger_note(path, model_id, assets,
                             "the Step 4d desk fixture: whole-row banks and three difference tags on one manifest",
                             err);
}

static bool write_ledger_note(const std::string& path, const std::string& model_id,
                              const std::vector<tier::Asset>& assets, const std::string& note, std::string& err) {
    tier::Manifest m;
    m.model_id = model_id;
    m.family = "qwen";
    m.quant = "iq4_xs";
    m.arch_note = note;
    m.nvme_knob = "${L4T_NVME}";
    m.hdd_knob = "${L4T_HDD}";
    m.assets = assets;
    m.split.bank_bytes = kBankBytes;
    m.split.rows_per_bank_max = 13;
    m.split.generated_at = "1700000000";
    m.split.tool_version = "l4_delta_catalog_test-1";
    return tier::write_manifest(path, m, err);
}

static int line_count(const std::string& path, const std::string& needle) {
    std::string text, e;
    if (!book::read_small(path, text, e)) return -1;
    int n = 0, at = 0;
    while ((at = (int) text.find(needle, at)) != -1) {
        ++n;
        at += (int) needle.size();
    }
    return n;
}

// ------------------------------------------------------------------ the two knob positions, in child processes
// delta_armed() and armed() are `static const char*` reads: one position per process. The off child is forked
// before the parent ever touches the knob, so the child inherits a static that has not been decided yet; the on
// child is forked after the parent has decided it. Both write their stderr into a file, so "printed nothing" and
// "printed exactly one line" are measured in bytes.
static int off_child(const std::string& ledger, const std::string& log) {
    (void) ledger;   // the knob names it once for the process; the child inherits the environment it was forked with
    const pid_t pid = ::fork();
    if (pid < 0) return -99;
    if (pid == 0) {
        if (!::freopen(log.c_str(), "w", stderr)) _exit(-98);
        ::unsetenv("FNX_DELTA_FROM_CATALOG");
        int rc = 0;
        std::string err;
        Ledger L;
        if (delta_armed()) rc = 1;                    // the door has to be shut
        if (!L.open(kNL, kNEXP, "", err)) {
            std::printf("FAIL: off: the ledger refused: %s\n", err.c_str());
            ++fails;
        }
        // The shelf was never allocated, so it answers nothing anywhere in the model.
        if (L.delta_answer(kL47 + kLrFirst) != nullptr) rc = 2;
        if (L.delta_answer(kL47 + kMissFirst) != nullptr) rc = 17;
        if (L.delta_answer(kL47) != nullptr) rc = 3;
        if (L.delta_answer(kRows - 1) != nullptr) rc = 4;
        // ... and it cost nothing: the counts say the rows were seen and left off the shelf. The seat table is the
        // one Step 4a through 4c built, differences and all -- src/l4_bank.hpp is what turns one away at the read.
        const Counts& c = L.counts();
        if (c.delta_rows != 0) rc = 5;
        if (c.delta_assets != 7) rc = 6;
        if (c.delta_unbuilt != 16) rc = 7;            // 4+2+2+2+2+2+2, the meta row not counted
        if (c.delta_paired != 0) rc = 8;
        if (c.rows_bank != kPlainRows + kOffExtraSeats) rc = 9;
        if (c.rows_conflict != kOffSeatConflicts) rc = 10;
        // The row itself still answers from the bank that took it first, not from the difference beside it.
        const Answer* under = L.answer(kL47 + kLrFirst);
        const tier::Asset* first = under ? L.asset_of(*under) : nullptr;
        if (!first || first->path_knob.find("plain.bank128") == std::string::npos) rc = 18;
        // The two consumers see nothing.
        std::vector<dfold::SrcRow> want;
        dfold::CatalogCounts cc;
        if (dfold::load_src_from_catalog(L, kNL, kNEXP, want, cc)) rc = 11;
        if (!want.empty()) rc = 12;
        if (cc.rows != 0 || cc.no_base != 0 || cc.route != 0) rc = 13;
        std::vector<nat::Organ> org;
        nat::CatalogOrganCounts oc;
        if (!nat::records_from_catalog(L, kNL, kNEXP, org, oc)) rc = 14;
        if (!org.empty() || oc.organs != 0) rc = 15;
        // The route gate for a row the shelf does not hold is the read that has always happened: allowed.
        std::string why;
        if (!L.delta_route_ok(kL47 + kHddFirst, (unsigned char) tier::RouteDecodeHot, why)) rc = 16;
        L.say("off");
        L.say_delta("off");
        ::fflush(stderr);
        _exit(rc);
    }
    int st = 0;
    if (::waitpid(pid, &st, 0) < 0) return -98;
    if (!WIFEXITED(st)) return -97;
    return WEXITSTATUS(st);
}

static int on_child(const std::string& ledger, const std::string& log) {
    (void) ledger;   // as above
    const pid_t pid = ::fork();
    if (pid < 0) return -99;
    if (pid == 0) {
        if (!::freopen(log.c_str(), "w", stderr)) _exit(-98);
        int rc = 0;
        std::string err;
        Ledger L;
        if (!delta_armed()) rc = 1;
        if (!L.open(kNL, kNEXP, "", err)) {
            std::printf("FAIL: on child: the ledger refused: %s\n", err.c_str());
            ++fails;
        }
        if (L.delta_answer(kL47 + kLrFirst) == nullptr) rc = 2;
        L.say("load");
        L.say_delta("load");
        ::fflush(stderr);
        _exit(rc);
    }
    int st = 0;
    if (::waitpid(pid, &st, 0) < 0) return -98;
    if (!WIFEXITED(st)) return -97;
    return WEXITSTATUS(st);
}

int main() {
    ::unsetenv("FNX_DELTA_FROM_CATALOG");
    g_dir = scratch();
    if (g_dir.empty()) {
        std::printf("FAIL: no scratch directory\n");
        return 1;
    }
    g_nvme = g_dir + "/nvme";
    g_hdd = g_dir + "/hdd";
    ::mkdir(g_nvme.c_str(), 0777);
    ::mkdir(g_hdd.c_str(), 0777);
    ::setenv("L4T_NVME", g_nvme.c_str(), 1);
    ::setenv("L4T_HDD", g_hdd.c_str(), 1);
    ::setenv("L4T_SRC", g_nvme.c_str(), 1);

    std::string err;
    // ---- the payloads. Every bank is 128 MiB; the archive one sits under ${L4T_HDD}; `da` has no file at all.
    if (!put_sparse(g_nvme + "/plain.bank128", kBankBytes)) {
        std::printf("FAIL: cannot lay plain.bank128\n");
        return 1;
    }
    if (!make_plain_idx(g_nvme + "/plain.bank128" + book::IDX_SUFFIX, "gatec-d4", 0, "nvme", err)) {
        std::printf("FAIL: plain.bank128.idx: %s\n", err.c_str());
        return 1;
    }
    struct Delta {
        const char* leaf;
        unsigned char tag;
        long long first;
        int n;
        std::size_t row_bytes;
        bool meta;
        bool in_hdd;
        bool payload;
    };
    const Delta deltas[] = {
        {"dl.bank128", book::TagLowrankDelta, kLrFirst, kLrRows, 8, true, false, true},
        {"dc.bank128", book::TagActiveChanDelta, kChFirst, kChRows, 2808688, false, false, true},
        {"dp.bank128", book::TagBitplaneSlice, kPlFirst, kPlRows, 614400, false, false, true},
        {"dn.bank128", book::TagLowrankDelta, kNoFirst, kNoRows, 8, false, false, true},
        {"dh.bank128", book::TagLowrankDelta, kHddFirst, kHddRows, 8, false, true, true},
        {"da.bank128", book::TagLowrankDelta, kMissFirst, kMissRows, 8, false, false, false},
        {"dd.bank128", book::TagLowrankDelta, kDupeFirst, kDupeRows, 8, false, false, true},
    };
    for (const Delta& d : deltas) {
        const std::string dir = d.in_hdd ? g_hdd : g_nvme;
        if (d.payload && !put_sparse(dir + "/" + d.leaf, kBankBytes)) {
            std::printf("FAIL: cannot lay %s\n", d.leaf);
            return 1;
        }
        if (!make_delta_idx(dir + "/" + d.leaf + book::IDX_SUFFIX, "gatec-d4", 1,
                            d.in_hdd ? "hdd" : "nvme", d.tag, d.first, d.n, d.row_bytes, d.meta, err)) {
            std::printf("FAIL: %s.idx: %s\n", d.leaf, err.c_str());
            return 1;
        }
    }
    // A broken difference index: the text bent where check() wants a 16 hex base_digest, so the index will not load
    // and the whole asset drops out -- fail-closed, and the row under it keeps answering from the bank.
    if (!put_sparse(g_nvme + "/db.bank128", kBankBytes)) return 1;
    if (!make_delta_idx(g_nvme + "/db.bank128" + book::IDX_SUFFIX, "gatec-d4", 1, "nvme",
                        book::TagLowrankDelta, 30, 2, 8, false, err)) {
        std::printf("FAIL: db.bank128.idx: %s\n", err.c_str());
        return 1;
    }
    {
        std::string text, e;
        if (!book::read_small(g_nvme + "/db.bank128" + book::IDX_SUFFIX, text, e)) {
            std::printf("FAIL: cannot read db.bank128.idx back\n");
            return 1;
        }
        const std::string needle = "\"base_digest\":\"5a43dd85f6b147f4\"";
        const size_t at = text.find(needle);
        if (at == std::string::npos) {
            std::printf("FAIL: db.bank128.idx does not spell its base_digest as expected\n");
            return 1;
        }
        text.replace(at, needle.size(), "\"base_digest\":\"5a43\"");
        // The seal has to go with the bent body: left in, the refusal would be about a crc mismatch and not about
        // the digest that is the subject of this fixture.
        const size_t comma = text.rfind(",\"idx_crc64\"");
        if (comma == std::string::npos) {
            std::printf("FAIL: db.bank128.idx carries no idx_crc64 to drop\n");
            return 1;
        }
        text.erase(comma, text.find('}', comma) - comma);
        if (!book::write_atomic(g_nvme + "/db.bank128" + book::IDX_SUFFIX, text, err)) {
            std::printf("FAIL: cannot bend db.bank128.idx: %s\n", err.c_str());
            return 1;
        }
    }

    // ---- one manifest: the original, the whole-row bank, and the seven difference assets (one of them broken).
    std::vector<tier::Asset> assets;
    assets.push_back(make_asset("${L4T_NVME}", "mothership.gguf", "nvme", (unsigned char) bankcls::ColdStream,
                                "GGUF_ROW", 0, false));
    assets.back().idx_knob = "";
    assets.back().payload_crc64 = 0;
    if (!put_sparse(g_nvme + "/mothership.gguf", 1ULL << 30)) return 1;
    assets.push_back(make_asset("${L4T_NVME}", "plain.bank128", "nvme", (unsigned char) bankcls::ColdStream,
                                "GGUF_ROW", kL47, true));
    assets.push_back(make_asset("${L4T_NVME}", "dl.bank128", "nvme", (unsigned char) bankcls::DistillRw,
                                "LOWRANK_DELTA", kL47, true));
    assets.push_back(make_asset("${L4T_NVME}", "dc.bank128", "nvme", (unsigned char) bankcls::DistillRw,
                                "ACTIVE_CHAN_DELTA", kL47, true));
    assets.push_back(make_asset("${L4T_NVME}", "dp.bank128", "nvme", (unsigned char) bankcls::DistillRw,
                                "BITPLANE_SLICE", kL47, true));
    assets.push_back(make_asset("${L4T_NVME}", "dn.bank128", "nvme", (unsigned char) bankcls::DistillRw,
                                "LOWRANK_DELTA", kL47, true));
    assets.push_back(make_asset("${L4T_HDD}", "dh.bank128", "hdd", (unsigned char) bankcls::DistillRw,
                                "LOWRANK_DELTA", kL47, true));
    assets.push_back(make_asset("${L4T_HDD}", "da.bank128", "nvme", (unsigned char) bankcls::DistillRw,
                                "LOWRANK_DELTA", kL47, false));
    assets.back().path_knob = "${L4T_NVME}/da.bank128";
    assets.back().idx_knob = std::string("${L4T_NVME}/da.bank128") + book::IDX_SUFFIX;
    assets.push_back(make_asset("${L4T_NVME}", "dd.bank128", "nvme", (unsigned char) bankcls::DistillRw,
                                "LOWRANK_DELTA", kL47, true));
    assets.push_back(make_asset("${L4T_NVME}", "db.bank128", "nvme", (unsigned char) bankcls::DistillRw,
                                "LOWRANK_DELTA", kL47, true));
    const std::string ledger = g_dir + "/shelf.manifest";
    if (!write_ledger(ledger, "gatec-d4", assets, err)) {
        std::printf("FAIL: the shelf manifest refused: %s\n", err.c_str());
        return 1;
    }
    // The GGUF record has to describe the file it just laid, or check() would price an unmoved original wrongly.
    {
        unsigned long long sz = 0;
        long long mt = 0;
        if (!stat_as(g_nvme + "/mothership.gguf", sz, mt)) return 1;
        std::vector<tier::Asset> fixed_assets = assets;
        fixed_assets[0].size = sz;
        fixed_assets[0].mtime_ns = mt;
        if (!write_ledger(ledger, "gatec-d4", fixed_assets, err)) {
            std::printf("FAIL: the shelf manifest refused the second time: %s\n", err.c_str());
            return 1;
        }
    }

    ::setenv("FNX_L4_CATALOG", ledger.c_str(), 1);

    // ---- the off position, in a child that never saw the door open
    {
        const std::string log = g_dir + "/off.log";
        const int rc = off_child(ledger, log);
        check(rc == 0, "the FNX_DELTA_FROM_CATALOG off child answered " + std::to_string(rc));
        check(line_count(log, "fnx: l4delta:") == 0, "the off child printed a l4delta line");
        check(line_count(log, "fnx: l4cat: off:") == 1, "the off child did not print exactly one l4cat line");
    }

    // ---- the on position, in the parent
    ::setenv("FNX_DELTA_FROM_CATALOG", "1", 1);
    check(delta_armed(), "FNX_DELTA_FROM_CATALOG=1 does not arm the shelf");

    Ledger L;
    if (!L.open(kNL, kNEXP, "", err)) {
        std::printf("FAIL: the shelf ledger refused: %s\n", err.c_str());
        return 1;
    }
    const Counts& c = L.counts();

    // 1. the seat table is untouched by the shelf
    check(c.rows_bank == kPlainRows, "a difference asset moved the seat table: rows_bank is " +
                                         std::to_string(c.rows_bank));
    check(c.rows_conflict == 0, "a difference asset claimed a seat: rows_conflict is " +
                                    std::to_string(c.rows_conflict));
    check(c.originals == 1, "the original is not the one entry it was: " + std::to_string(c.originals));
    const Answer* a0 = L.answer(kL47);
    check(a0 && a0->bank && a0->row_id == 0, "row 24064 no longer answers from the whole-row bank");
    const Answer* a1 = L.answer(kL47 + kLrFirst);
    check(a1 && a1->bank && a1->row_id == kLrFirst, "the bank under a difference was replaced: row 24068 says " +
                                                        std::to_string(a1 ? a1->row_id : -1));
    check(a1 && a1->bytes == kRowBytes, "the whole-row answer lost its row length: " +
                                            std::to_string(a1 ? (long long) a1->bytes : -1));
    check(!L.answer(kL47 + kNoFirst)->bank, "row 24084 should answer from the original");

    // 2. the shelf, and its counts
    check(c.delta_assets == 7, "delta_assets is " + std::to_string(c.delta_assets) + ", want the 7 readable ones");
    check(c.assets_refused == 1, "the bent base_digest index was not refused the way one refusal reads: " +
                                     std::to_string(c.assets_refused));
    check(c.delta_rows == 14, "delta_rows is " + std::to_string(c.delta_rows) +
                                  ", want 4 low-rank paired + 2 masked + 2 plane + 2 with no base + 2 on a platter + "
                                  "2 with no payload");
    check(c.delta_lowrank == 10 && c.delta_chan == 2 && c.delta_plane == 2,
          "the tag breakdown reads " + std::to_string(c.delta_lowrank) + " / " + std::to_string(c.delta_chan) +
              " / " + std::to_string(c.delta_plane));
    check(c.delta_meta == 1, "the basis row was not skipped as a row: delta_meta " + std::to_string(c.delta_meta));
    check(c.delta_conflict == kDupeRows, "the second difference over row 24068/24069 was not counted: " +
                                             std::to_string(c.delta_conflict));
    check(c.delta_range == 0, "delta_range is " + std::to_string(c.delta_range));
    check(c.delta_hdd == kHddRows, "the archive difference rows are " + std::to_string(c.delta_hdd));
    check(c.delta_no_digest == 0, "delta_no_digest is " + std::to_string(c.delta_no_digest));
    check(c.delta_unbuilt == 0, "delta_unbuilt moved with the door open: " + std::to_string(c.delta_unbuilt));
    check(c.delta_paired == kLrRows + kChRows + kPlRows,
          "delta_paired is " + std::to_string(c.delta_paired) + ", want the 8 rows a whole-row bank answers too");

    const DeltaAnswer* d1 = L.delta_answer(kL47 + kLrFirst);
    check(d1 != nullptr, "row 24068 has no difference answer");
    if (d1) {
        check(d1->tag == book::TagLowrankDelta, "row 24068's difference is not a LOWRANK_DELTA");
        check(d1->row_id == kLrFirst, "row 24068's difference names row " + std::to_string(d1->row_id));
        check(d1->digest == kDigest, "the difference answer lost its base_digest: " + d1->digest);
        check(d1->present, "row 24068's difference says its payload is not there");
        check(d1->bytes == 8, "row 24068's difference payload is " + std::to_string((long long) d1->bytes));
        const tier::Asset* rec = L.asset_of(*d1);
        check(rec && rec->path_knob == "${L4T_NVME}/dl.bank128",
              "row 24068's difference names " + std::string(rec ? rec->path_knob : "(nothing)"));
        check(rec && rec->payload_class == (unsigned char) bankcls::DistillRw,
              "a difference asset is priced as somebody else's tenant");
        check(!d1->hdd, "an nvme difference is marked as sleeping on a platter");
    }
    // the meta row is on the difference's own index and never in the shelf
    check(L.delta_answer(kL47 + 500) == nullptr, "a row the shelf never heard of answered");
    // the same number carries both answers, and neither overwrote the other
    check(a1 && d1 && a1->asset != 0, "the seat answer and the difference answer collapsed onto one asset index");

    // 3. 3.3's gate, asked of the difference
    {
        std::string why;
        check(!L.delta_route_ok(kL47 + kHddFirst, (unsigned char) tier::RouteDecodeHot, why),
              "a decode miss was allowed to reach an archive difference");
        want_err(why, "a decode miss may not reach for the archive", "the delta decode gate");
        why.clear();
        check(!L.delta_route_ok(kL47 + kHddFirst, (unsigned char) tier::RoutePrefillBatch, why),
              "a prompt batch was allowed to reach an archive difference");
        want_err(why, "may not reach for the archive either", "the delta prefill gate");
        why.clear();
        check(L.delta_route_ok(kL47 + kHddFirst, (unsigned char) tier::RoutePromote, why),
              "a promote was refused the archive difference it is there to move");
        why.clear();
        check(L.delta_route_ok(kL47 + kLrFirst, (unsigned char) tier::RoutePrefillBatch, why),
              "an nvme difference was refused a prompt batch");
        check(L.delta_route_ok(kL47 + 500, (unsigned char) tier::RouteDecodeHot, why),
              "a row the shelf does not hold was refused a decode it has always done");
    }
    // the payload that is not mounted is still on the shelf, and says so
    {
        const DeltaAnswer* d = L.delta_answer(kL47 + kMissFirst);
        check(d != nullptr && !d->present, "an unmounted difference is not on the shelf saying it is unmounted");
    }

    // 4a. the fold ledger the manifest writes
    {
        std::vector<dfold::SrcRow> want;
        dfold::CatalogCounts cc;
        check(dfold::load_src_from_catalog(L, kNL, kNEXP, want, cc), "the shelf offered no fold rows");
        check(cc.rows == 8, "the shelf offered " + std::to_string(cc.rows) + " fold rows, want the 8 paired ones");
        check(cc.lowrank == kLrRows && cc.chan == kChRows && cc.plane == kPlRows,
              "the fold rows' tag breakdown reads " + std::to_string(cc.lowrank) + " / " + std::to_string(cc.chan) +
                  " / " + std::to_string(cc.plane));
        check(cc.no_base == kNoRows, "differences with no whole-row base: " + std::to_string(cc.no_base));
        check(cc.route == kHddRows, "differences a platter shut out of a batch: " + std::to_string(cc.route));
        check(cc.absent == kMissRows, "differences with their payload missing: " + std::to_string(cc.absent));
        check(cc.no_tag == 0, "the shelf held a tag this build cannot add back: " + std::to_string(cc.no_tag));
        check(cc.priced == kChRows,
              "the masked-channel rows are wider than their whole row, so the price should name " +
                  std::to_string(kChRows) + " and named " + std::to_string(cc.priced));
        bool shapes = !want.empty();
        for (const dfold::SrcRow& sr : want) {
            if (sr.layer != 47 || sr.expert < 0 || sr.expert >= kNEXP) shapes = false;
            if (sr.bank.empty() || sr.base.empty() || sr.digest != kDigest) shapes = false;
            if (!book::delta_tag(book::tag_from_name(sr.tag))) shapes = false;
            if (sr.row_id < 0) shapes = false;
        }
        check(shapes, "a catalog fold row is not shaped like the graduates-style line it replaces");
        // the same row the hand-written ledger would have named: bank, base, digest, tag
        bool found = false;
        for (const dfold::SrcRow& sr : want)
            if (sr.expert == (int) kLrFirst && sr.row_id == kLrFirst && sr.bank == "${L4T_NVME}/dl.bank128" &&
                sr.base == "${L4T_NVME}/plain.bank128" && sr.tag == "LOWRANK_DELTA")
                found = true;
        check(found, "the shelf did not offer layer 47 expert 4 as dl over plain with the digest it carries");
    }

    // 4b. the graduation list the same manifest writes
    {
        std::vector<nat::Organ> org;
        nat::CatalogOrganCounts oc;
        check(nat::records_from_catalog(L, kNL, kNEXP, org, oc), "the shelf refused to answer for organs");
        check(oc.organs == 8, "the shelf resolved " + std::to_string(oc.organs) + " organs, want the 8 paired ones");
        check(oc.lowrank == kLrRows && oc.chan == kChRows && oc.plane == kPlRows,
              "the organ tag breakdown reads " + std::to_string(oc.lowrank) + " / " + std::to_string(oc.chan) +
                  " / " + std::to_string(oc.plane));
        check(oc.no_base == kNoRows, "organs with no base named: " + std::to_string(oc.no_base));
        check(oc.route == kHddRows, "organs a platter shut out of a decode: " + std::to_string(oc.route));
        check(oc.absent == kMissRows, "organs whose bank is not mounted: " + std::to_string(oc.absent));
        bool all_delta = !org.empty();
        for (const nat::Organ& o : org) {
            if (!nat::organ_is_delta(o)) all_delta = false;
            if (o.base_ref.empty()) all_delta = false;      // engine.cu:2574 refuses these: none may reach the seat
            if (o.layer != 47 || o.expert < 0 || o.expert >= kNEXP) all_delta = false;
            if (o.organ_id.compare(0, 9, "gatec-d4-") != 0) all_delta = false;
        }
        check(all_delta, "an organ off the shelf is not a delta organ with a base named and a name of its own");
        // its check value is the row's own, so engine.cu:2599's comparison is a real one
        const DeltaAnswer* d = L.delta_answer(kL47 + kChFirst);
        bool crc = false;
        for (const nat::Organ& o : org)
            if (o.expert == (int) kChFirst && d && o.payload_crc64 == d->row_crc64 && o.row_id == d->row_id &&
                o.bank == "${L4T_NVME}/dc.bank128" && o.format_tag == "ACTIVE_CHAN_DELTA")
                crc = true;
        check(crc, "the masked-channel organ does not carry its row's own check value and its own bank");
    }

    // 5. the on child says the line, exactly once per boundary
    {
        const std::string log = g_dir + "/on.log";
        const int rc = on_child(ledger, log);
        check(rc == 0, "the FNX_DELTA_FROM_CATALOG on child answered " + std::to_string(rc));
        check(line_count(log, "fnx: l4cat: load:") == 1, "the on child did not print one l4cat line");
        check(line_count(log, "fnx: l4delta: load:") == 1, "the on child did not print one l4delta line");
        std::string text, e2;
        if (book::read_small(log, text, e2)) {
            check(text.find("7 difference asset(s)") != std::string::npos &&
                      text.find("14 row(s) on the delta table") != std::string::npos &&
                      text.find("10 low-rank, 2 masked-channel, 2 bit-plane") != std::string::npos,
                  "the l4delta line does not say the counts the table holds: " + text);
        } else {
            check(false, "the on child's stderr could not be read back");
        }
    }

    // 6. a ledger that moved is a ledger re-read: one stat per boundary, and a rebuild when the stamp moved. The
    // shelf has to come back with exactly the answers it had, and so does the seat table.
    {
        unsigned long long sz = 0;
        long long mt = 0;
        if (!stat_as(g_nvme + "/mothership.gguf", sz, mt)) return 1;
        std::vector<tier::Asset> same = assets;
        same[0].size = sz;
        same[0].mtime_ns = mt;
        if (!write_ledger_note(ledger, "gatec-d4", same,
                               "the same shelf, rewritten: the note moves so the ledger's own stamp moves", err))
            check(false, "rewriting the shelf manifest failed: " + err);
        const int moved = L.refresh(err);
        check(moved >= 1, "a rewritten ledger did not look like a move to the catalog: " + std::to_string(moved));
        check(moved >= 0, "a refresh of the shelf reported " + std::to_string(moved) + ": " + err);
        check(L.delta_answer(kL47 + kLrFirst) != nullptr, "a refresh lost the difference answers");
        check(L.counts().delta_rows == 14, "a refresh changed the shelf: " + std::to_string(L.counts().delta_rows));
        check(L.counts().rows_bank == kPlainRows, "a refresh changed the seats: " +
                                                      std::to_string(L.counts().rows_bank));
    }

    // 7. two difference banks in one ledger, each carrying its basis row: the desk's verifier has to agree with the
    // engine's table. Step 4d's manifest is exactly this shape -- five difference assets, four of them with a basis
    // row, all under one model -- and a verifier that books a basis row as a claim on a seat refuses the ledger the
    // engine has already accepted (the same number 1000000000 four times over).
    {
        const unsigned long long real_bank = zeros_crc(kBankBytes);
        const char* kLeaves[2] = {"dm1.bank128", "dm2.bank128"};
        std::vector<tier::Asset> pair;
        bool laid = true;
        for (int k = 0; k < 2; ++k) {
            const std::string leaf = kLeaves[k];
            if (!put_sparse(g_nvme + "/" + leaf, kBankBytes)) {
                std::printf("FAIL: cannot lay %s\n", leaf.c_str());
                laid = false;
                break;
            }
            if (!make_measured_delta_idx(g_nvme + "/" + leaf + book::IDX_SUFFIX, "gatec-d5", k, 40 + 2 * k, 2, 8,
                                         real_bank, err)) {
                std::printf("FAIL: %s.idx: %s\n", leaf.c_str(), err.c_str());
                laid = false;
                break;
            }
            tier::Asset a = make_asset("${L4T_NVME}", leaf, "nvme", (unsigned char) bankcls::DistillRw,
                                       "LOWRANK_DELTA", kL47, true);
            a.payload_crc64 = real_bank;   // measured, not invented: verify_ledger reads the bank back
            pair.push_back(a);
        }
        if (laid) {
            const std::string two_ledger = g_dir + "/two-basis.manifest";
            if (!write_ledger(two_ledger, "gatec-d5", pair, err)) {
                check(false, "the two-basis-row ledger would not write: " + err);
            } else {
                tier::Manifest m5;
                if (!tier::load_manifest(two_ledger, m5, err)) {
                    check(false, "the two-basis-row ledger could not be read back: " + err);
                } else {
                    std::size_t vb = 0, vr = 0;
                    std::string vwhy;
                    check(cut128::verify_ledger(m5, &vb, &vr, vwhy),
                          "two difference banks with one basis row each are refused by their own verifier: " + vwhy);
                    check(vb == 2, "the two-basis-row ledger verified " + std::to_string(vb) + " banks, want 2");
                }
                Ledger two;
                if (two.open_list(two_ledger.c_str(), kNL, kNEXP, "", err)) {
                    check(two.counts().delta_rows == 4,
                          "the two-basis shelf answers " + std::to_string(two.counts().delta_rows) + " rows, want 4");
                    check(two.counts().delta_meta == 2,
                          "the two-basis shelf counted " + std::to_string(two.counts().delta_meta) +
                              " basis rows apart, want 2");
                    check(two.counts().delta_conflict == 0,
                          "the two-basis shelf booked the basis row as a second claim: " +
                              std::to_string(two.counts().delta_conflict));
                } else {
                    check(false, "the two-basis-row ledger refused the engine's table: " + err);
                }
            }
        }
    }

    std::printf("l4_delta_catalog_test: %s (%d failure(s))\n", fails ? "FAILED" : "ok", fails);
    return fails ? 1 : 0;
}
