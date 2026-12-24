// Step 4b: an arena row answered out of a `.bank128` instead of out of the mother ship (src/l4_bank.hpp,
// docs/step4_unified_bank_catalog_design.md 7). CPU only: no CUDA, no card, and every byte compared is a byte this
// run wrote itself.
//
// What has to be true before the tier is allowed to read rows out of banks (design 7's contract):
//
//   1. the two roads give the same bytes. The arena has always been filled by slicing three GGUF tensors one expert
//      at a time (expert_fill::fill_row, the loader's own slicing); a bank row is one contiguous span in the order
//      gate | up | down. So the bank road is one pread plus a gather per card, and this desk builds both roads out of
//      the same three mappings and compares them byte for byte -- for two cards, for two layers whose rows are
//      different widths (the mother ship's 48 layers have seven different row widths, and a bank is cut for one of
//      them), and against l2_naturalize.hpp's gather_card, which is the third place this layout is spelled.
//   2. every mismatch is a refusal, and a refusal is the file read this run has always done: a row whose recorded
//      length is one byte off, a row whose two matrix names are another model's, a payload that no longer folds to
//      the value the cut sealed, an asset on the archive (a decode miss may not reach for a platter), a delta bank
//      whose bytes add onto a base nobody decodes here, a row the ledger leaves to the original, and a seat smaller
//      than the slice. Each one counted in the column that names it, and each one answered by the GGUF afterwards.
//   3. a layer this model cannot describe is refused once and named, and a layer nobody described yet is not a
//      decision at all -- describing it later still lets its rows answer out of the bank.
//   4. FNX_L4_BANK_FILL unset, or FNX_L4_CATALOG unset, is nothing at all: no table read, no bank opened, no scratch
//      grown, no row counted and not one word printed. Measured as bytes, in a forked child with its own stderr.
//   5. (Step 4c) FNX_L4_PF_BANK is a separate door over the same banks: the streamed slot reads the same bytes the
//      cold pool's strided walk cuts, an archive asset is closed on the batch route too, the two read-aheads keep
//      their own gates over one memo, and a shut door is again nothing at all.
//   6. every call's columns add up: rows + the reason columns is the number of rows that call looked at, counted on
//      rows rather than on card asks, and a refusal decided by an earlier call still answers the call after it.
//
// The knobs are read once per process (both headers hold theirs as a pointer in a static -- the fatbin trap step1
// design 5 and step3 design 10.8 record), so every scenario below runs in its own child, which sets its environment
// before either header is first asked.
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <algorithm>
#include <atomic>
#include <string>
#include <thread>
#include <vector>

#include <fcntl.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>

#include "../src/bank128.hpp"
#include "../src/expert_fill.hpp"
#include "../src/l2_naturalize.hpp"
#include "../src/l4_bank.hpp"
#include "../src/l4_catalog.hpp"
#include "../src/tier_catalog.hpp"

namespace book = fnx::bank128;
namespace bankcls = fnx::l2::bankcls;
namespace tier = fnx::tier;
namespace nat = fnx::nat;
namespace l4bank = fnx::l4bank;
namespace l4cat = fnx::l4cat;
namespace expert_fill = fnx::expert_fill;
using namespace fnx::l4cat;

static int fails = 0;
static void check(bool ok, const std::string& m) {
    if (!ok) {
        std::printf("FAIL: %s\n", m.c_str());
        ++fails;
    }
}

static const int kNL = 48;              // model.hpp:43, the shape this split's engine is built with
static const int kNEXP = 512;
static const std::size_t kBankBytes = 134217728;   // 128 MiB: one bank, and nothing else
static const int kNexp = 8;                        // experts this desk actually cuts; the ledger is sparse on purpose

// ------------------------------------------------------------------ one layer, said twice
//
// The fixture's layer is plain numbers: the FF width it was cut at, one gate row's bytes at that width, down's rows
// and its 32-value block width, and how the two cards divide the width. Everything else -- a card's seat, an arena
// row, a bank row -- is arithmetic over those, and the same arithmetic appears in three headers.
struct Geom {
    int layer = 0;
    int ffn = 0;                // the whole FF width a row was cut at
    int cut = 0;                // where card 1's slice starts
    std::size_t gu_row = 0;     // one gate row (and one up row) at the full width
    long long dn_out = 0;       // down's output rows, held whole by every card
    std::size_t dn_type = 0;    // one 32-value block of a down row
    const char* gu_name = "iq4_xs";
    const char* dn_name = "iq4_nl";

    std::size_t ff(int card) const { return card == 0 ? (std::size_t) cut : (std::size_t) (ffn - cut); }
    std::size_t gu_stride(int card) const { return 2 * ff(card) * gu_row; }
    std::size_t dn_row_bytes() const { return ((std::size_t) ffn / 32) * dn_type; }
    std::size_t dn_stride(int card) const { return (std::size_t) dn_out * ((ff(card) / 32) * dn_type); }
    std::size_t seat(int card) const { return gu_stride(card) + dn_stride(card); }
    std::size_t arena() const { return seat(0) + seat(1); }
    std::size_t gu_bytes() const { return 2 * (std::size_t) ffn * gu_row; }
    std::size_t wide_bytes() const { return gu_bytes() + (std::size_t) dn_out * dn_row_bytes(); }
    std::size_t gu_mat() const { return (std::size_t) ffn * gu_row; }
};

// The mother ship's two layers, at two different widths: layer 47's row and a narrower layer's, so a bank cut for
// one cannot answer the other by accident.
static Geom geom47() {
    Geom g;
    g.layer = 47;
    g.ffn = 1024;
    g.cut = 512;
    g.gu_row = 128;
    g.dn_out = 64;
    g.dn_type = 32;
    return g;
}
static Geom geom12() {
    Geom g;
    g.layer = 12;
    g.ffn = 768;
    g.cut = 384;
    g.gu_row = 96;
    g.dn_out = 32;
    g.dn_type = 32;
    return g;
}

// The three mappings of a layer, filled with bytes that depend on where they sit. Zeros would pass a gather that
// copied nothing, so every byte here is a different one.
struct Src {
    std::vector<unsigned char> gate, up, down;
    std::size_t gu_mat = 0, dn_mat = 0, dn_row = 0;
};

static unsigned char byte_of(unsigned long long mix) {
    unsigned long long h = mix * 0x9e3779b97f4a7c15ULL + 0x100000001b3ULL;
    h ^= h >> 29;
    h *= 0xbf58476d1ce4e5b9ULL;
    h ^= h >> 32;
    return (unsigned char) (h & 0xffu);
}

static void fill_src(const Geom& g, Src& s) {
    s.gu_mat = g.gu_mat();
    s.dn_row = g.dn_row_bytes();
    s.dn_mat = (std::size_t) g.dn_out * s.dn_row;
    s.gate.assign((std::size_t) kNexp * s.gu_mat, 0);
    s.up.assign((std::size_t) kNexp * s.gu_mat, 0);
    s.down.assign((std::size_t) kNexp * s.dn_mat, 0);
    for (int e = 0; e < kNexp; ++e) {
        for (std::size_t k = 0; k < s.gu_mat; ++k) {
            s.gate[(std::size_t) e * s.gu_mat + k] = byte_of((unsigned long long) (g.layer * 17 + 1) * 1000003ULL +
                                                              (unsigned long long) e * 7919ULL + (unsigned long long) k);
            s.up[(std::size_t) e * s.gu_mat + k] = byte_of((unsigned long long) (g.layer * 23 + 2) * 1000003ULL +
                                                            (unsigned long long) e * 7919ULL + (unsigned long long) k);
        }
        for (std::size_t k = 0; k < s.dn_mat; ++k)
            s.down[(std::size_t) e * s.dn_mat + k] =
                byte_of((unsigned long long) (g.layer * 31 + 3) * 1000003ULL + (unsigned long long) e * 104729ULL +
                        (unsigned long long) k);
    }
}

// The row the loader would have packed for one expert: gate, up, down end to end. This is exactly what a bank holds.
static std::vector<unsigned char> wide_row(const Geom& g, const Src& s, int e) {
    std::vector<unsigned char> out(g.wide_bytes(), 0);
    unsigned char* at = out.data();
    std::memcpy(at, s.gate.data() + (std::size_t) e * s.gu_mat, s.gu_mat);
    at += s.gu_mat;
    std::memcpy(at, s.up.data() + (std::size_t) e * s.gu_mat, s.gu_mat);
    at += s.gu_mat;
    std::memcpy(at, s.down.data() + (std::size_t) e * s.dn_mat, s.dn_mat);
    return out;
}

// The GGUF road: the geometry model.cpp's cold fill and l2_banks.cu's refill have always used, for one card.
static bool gguf_geo(const Geom& g, const Src& s, int card, expert_fill::RowGeo& out) {
    expert_fill::GeoIn in;
    in.ff0 = card == 0 ? 0 : g.cut;
    in.ff1 = card == 0 ? g.cut : g.ffn;
    in.gate.p = s.gate.data();
    in.gate.nbytes = s.gate.size();
    in.gate.type = 10;                 // compared, never interpreted
    in.gate.ne0 = g.ffn;
    in.gate.ne1 = g.ffn;
    in.gate.ne2 = kNexp;
    in.gate.row_bytes = g.gu_row;
    in.up = in.gate;
    in.up.p = s.up.data();
    in.down.p = s.down.data();
    in.down.nbytes = s.down.size();
    in.down.type = 12;
    in.down.ne0 = g.ffn;
    in.down.ne1 = g.dn_out;
    in.down.ne2 = kNexp;
    in.down.row_bytes = s.dn_row;
    in.dn_block = 32;
    in.dn_type_bytes = g.dn_type;
    in.min_experts = kNexp;
    return expert_fill::row_geometry(in, out);
}

// ------------------------------------------------------------------ the files
static long long file_size(const std::string& path) {
    struct stat st;
    return ::stat(path.c_str(), &st) == 0 ? (long long) st.st_size : -1;
}

static std::string scratch() {
    static std::string dir;
    if (!dir.empty()) return dir;
    char tmpl[512];
    std::snprintf(tmpl, sizeof(tmpl), "%s/l4bank-XXXXXX", getenv("TMPDIR") ? getenv("TMPDIR") : "/tmp");
    const char* made = mkdtemp(tmpl);
    dir = made ? made : "/tmp/l4bank-fallback";
    return dir;
}

static bool put_sparse(const std::string& path, std::size_t bytes) {
    const int fd = ::open(path.c_str(), O_RDWR | O_CREAT | O_TRUNC, 0644);
    if (fd < 0) return false;
    const bool ok = ::ftruncate(fd, (off_t) bytes) == 0;
    ::close(fd);
    return ok;
}

static bool write_at(const std::string& path, std::size_t off, const unsigned char* p, std::size_t n) {
    const int fd = ::open(path.c_str(), O_RDWR);
    if (fd < 0) return false;
    std::size_t at = 0;
    while (at < n) {
        const ssize_t w = ::pwrite(fd, p + at, n - at, (off_t) (off + at));
        if (w <= 0) {
            ::close(fd);
            return false;
        }
        at += (std::size_t) w;
    }
    ::close(fd);
    return true;
}

static bool stat_as(const std::string& path, unsigned long long& size, long long& mtime_ns) {
    struct stat st;
    if (::stat(path.c_str(), &st) != 0) return false;
    size = (unsigned long long) st.st_size;
    mtime_ns = (long long) st.st_mtime * 1000000000LL + (long long) st.st_mtim.tv_nsec;
    return true;
}

// One row as the bank's index will record it. `crc` 0 means "fold the bytes you were given", which is the honest
// answer; a caller that wants a bank that lies says so by naming a value.
struct Cut {
    long long row_id = 0;
    std::vector<unsigned char> bytes;
    std::string dtype = "iq4_xs";
    std::string quant = "iq4_nl";
    unsigned long long crc = 0;
};

// Cut a bank: the payload written end to end at the offsets the index will name, and the index beside it. The file is
// sparse out to 128 MiB because a bank is 128 MiB and a reader refuses anything else.
static bool cut_bank(const std::string& path, const std::string& model_id, const std::string& tier_hint,
                     const std::vector<Cut>& rows, std::string& err, unsigned char tag = book::TagGgufRow) {
    if (!put_sparse(path, kBankBytes)) {
        err = "cannot make " + path;
        return false;
    }
    book::Idx ix;
    ix.payload_class = (unsigned char) bankcls::ColdStream;
    ix.tag = tag;
    ix.family = "qwen";
    ix.model_id = model_id;
    ix.bank_index = 0;
    ix.tier_hint = tier_hint;
    ix.source.file_format = "gguf";
    ix.source.path_knob = "${L4B_SRC}";
    ix.source.payload_off = 0;
    ix.source.payload_bytes = 1u << 20;
    ix.source.dtype = "iq4_xs";
    ix.source.size = 1ULL << 30;
    ix.source.mtime = 1700000000;
    std::size_t at = 0;
    for (std::size_t k = 0; k < rows.size(); ++k) {
        const Cut& c = rows[k];
        if (!write_at(path, at, c.bytes.data(), c.bytes.size())) {
            err = "cannot write row " + std::to_string(c.row_id) + " of " + path;
            return false;
        }
        book::Row r;
        r.row_id = c.row_id;
        r.off_in_bank = at;
        r.bytes = c.bytes.size();
        r.dtype = c.dtype;
        r.quant = c.quant;
        r.crc64 = c.crc ? c.crc : book::crc64_xz(c.bytes.data(), c.bytes.size());
        ix.rows.push_back(r);
        at += r.bytes;
    }
    ix.payload_crc64 = 0x0123456789abcdefULL;
    if (book::delta_tag(tag)) {
        ix.delta.kind = book::tag_name(tag);
        ix.delta.base_digest = "5a43dd85f6b147f4";   // a crc-64/xz of the base, 16 hex: the 4b form
        ix.delta.rank = 4;
    }
    return book::write_idx(book::idx_path(path), ix, err);
}

static tier::Asset bank_asset(const std::string& knob, const std::string& leaf, const std::string& where,
                              long long row_base, const std::string& format_tag = "GGUF_ROW") {
    tier::Asset a;
    a.path_knob = knob + "/" + leaf;
    a.idx_knob = a.path_knob + book::IDX_SUFFIX;
    a.tier_hint = where;
    a.payload_class = (unsigned char) bankcls::ColdStream;
    a.format_tag = format_tag;   // the ledger line has to carry the tag its index carries, or the ledger refuses the asset
    a.row_base = row_base;
    std::string got, e;
    unsigned long long sz = 0;
    long long mt = 0;
    if (book::resolve_ref(a.path_knob, got, e) && stat_as(got, sz, mt)) {
        a.size = sz;
        a.mtime_ns = mt;
    } else {
        a.size = kBankBytes;
        a.mtime_ns = 1700000001000000000LL;
    }
    a.payload_crc64 = 0x0123456789abcdefULL;
    return a;
}

static tier::Asset gguf_asset(const std::string& knob, const std::string& leaf) {
    tier::Asset a;
    a.path_knob = knob + "/" + leaf;
    a.idx_knob = "";
    a.tier_hint = "nvme";
    a.payload_class = (unsigned char) bankcls::ColdStream;
    a.format_tag = "GGUF_ROW";
    std::string got, e;
    unsigned long long sz = 0;
    long long mt = 0;
    if (book::resolve_ref(a.path_knob, got, e) && stat_as(got, sz, mt)) {
        a.size = sz;
        a.mtime_ns = mt;
    }
    return a;
}

static bool write_ledger(const std::string& path, const std::string& model_id, const std::vector<tier::Asset>& assets,
                         std::string& err) {
    tier::Manifest m;
    m.model_id = model_id;
    m.family = "qwen";
    m.quant = "iq4_xs";
    m.arch_note = "the Step 4b desk fixture: two layers' banks, one archive bank, and the original for the rest";
    m.nvme_knob = "${L4B_NVME}";
    m.hdd_knob = "${L4B_HDD}";
    m.assets = assets;
    m.split.bank_bytes = kBankBytes;
    m.split.rows_per_bank_max = 10;
    m.split.generated_at = "1700000000";
    m.split.tool_version = "l4_bank_fill_test-1";
    return tier::write_manifest(path, m, err);
}

// ------------------------------------------------------------------ the fixture
//
// Every bank this desk needs, in two directories the manifest reaches by knob. The files are built once, in the
// parent, before any child has read a knob.
struct Fixture {
    std::string nvme, hdd, manifest, model_id = "l4b-desk";
    Geom a = geom47(), b = geom12();
    Src sa, sb;
    std::vector<int> rows47;   // the experts layer 47's bank actually holds
};

// The files, built once by the parent: re-cutting a bank in a child would move its mtime, and a ledger that records
// a size and a time would then call its own bank stale. The byte buffers each scenario compares against are filled
// separately, in the process that needs them.
static bool build_files() {
    Fixture f;                 // paths, the two geometries and their bytes: the ledger and the banks are what outlive us
    const std::string root = scratch();
    f.nvme = root + "/nvme";
    f.hdd = root + "/hdd";
    ::mkdir(root.c_str(), 0775);
    ::mkdir(f.nvme.c_str(), 0775);
    ::mkdir(f.hdd.c_str(), 0775);
    setenv("L4B_NVME", f.nvme.c_str(), 1);
    setenv("L4B_HDD", f.hdd.c_str(), 1);
    setenv("L4B_SRC", (f.nvme + "/mother.gguf").c_str(), 1);
    f.rows47 = {0, 1, 2, 3};
    fill_src(f.a, f.sa);
    fill_src(f.b, f.sb);

    // the original: an asset with no index beside it, which is what the rest of the model means
    put_sparse(f.nvme + "/mother.gguf", 1ULL << 20);

    std::string err;
    std::vector<tier::Asset> assets;

    // 1. layer 47's bank, cut honestly: rows 0..3 of this desk's model, at row_base 47 * 512
    {
        std::vector<Cut> rows;
        for (int e : f.rows47) {
            Cut c;
            c.row_id = e;
            c.bytes = wide_row(f.a, f.sa, e);
            rows.push_back(c);
        }
        if (!cut_bank(f.nvme + "/l4b-l47.bank128", f.model_id, "nvme", rows, err)) {
            std::printf("FAIL: the layer 47 bank would not be cut: %s\n", err.c_str());
            ++fails;
        }
        assets.push_back(bank_asset("${L4B_NVME}", "l4b-l47.bank128", "nvme", 47LL * 512LL));
    }
    // 2. a narrower layer, its own bank: the same header, another row width
    {
        std::vector<Cut> rows;
        {
            Cut c;
            c.row_id = 5;
            c.bytes = wide_row(f.b, f.sb, 5);
            rows.push_back(c);
        }
        if (!cut_bank(f.nvme + "/l4b-l12.bank128", f.model_id, "nvme", rows, err)) {
            std::printf("FAIL: the layer 12 bank would not be cut: %s\n", err.c_str());
            ++fails;
        }
        assets.push_back(bank_asset("${L4B_NVME}", "l4b-l12.bank128", "nvme", 12LL * 512LL));
    }
    // 3. a bank whose row is one byte longer than this layer's: cut for another width, and nothing else says so
    {
        std::vector<Cut> rows;
        {
            Cut c;
            c.row_id = 96;
            c.bytes = wide_row(f.a, f.sa, 0);
            c.bytes.push_back(0x5a);
            rows.push_back(c);
        }
        if (!cut_bank(f.nvme + "/l4b-wide.bank128", f.model_id, "nvme", rows, err)) {
            std::printf("FAIL: the wrong-width bank would not be cut: %s\n", err.c_str());
            ++fails;
        }
        assets.push_back(bank_asset("${L4B_NVME}", "l4b-wide.bank128", "nvme", 16LL * 512LL));
    }
    // 4. a bank that names another model's two matrices at the right length
    {
        std::vector<Cut> rows;
        {
            Cut c;
            c.row_id = 200;
            c.bytes = wide_row(f.a, f.sa, 1);
            c.dtype = "q4_k";
            c.quant = "q4_k";
            rows.push_back(c);
        }
        if (!cut_bank(f.nvme + "/l4b-names.bank128", f.model_id, "nvme", rows, err)) {
            std::printf("FAIL: the wrong-names bank would not be cut: %s\n", err.c_str());
            ++fails;
        }
        assets.push_back(bank_asset("${L4B_NVME}", "l4b-names.bank128", "nvme", 16LL * 512LL));
    }
    // 5. a bank whose payload no longer folds to the value its index sealed
    {
        std::vector<Cut> rows;
        {
            Cut c;
            c.row_id = 300;
            c.bytes = wide_row(f.a, f.sa, 2);
            c.crc = 0x0f0f0f0f0f0f0f0fULL;
            rows.push_back(c);
        }
        if (!cut_bank(f.nvme + "/l4b-crc.bank128", f.model_id, "nvme", rows, err)) {
            std::printf("FAIL: the bad-check bank would not be cut: %s\n", err.c_str());
            ++fails;
        }
        assets.push_back(bank_asset("${L4B_NVME}", "l4b-crc.bank128", "nvme", 16LL * 512LL));
    }
    // 6. a bank on the archive: the same bytes, a platter's word about itself
    {
        std::vector<Cut> rows;
        {
            Cut c;
            c.row_id = 448;
            c.bytes = wide_row(f.a, f.sa, 3);
            rows.push_back(c);
        }
        if (!cut_bank(f.hdd + "/l4b-platter.bank128", f.model_id, "hdd", rows, err)) {
            std::printf("FAIL: the archive bank would not be cut: %s\n", err.c_str());
            ++fails;
        }
        assets.push_back(bank_asset("${L4B_HDD}", "l4b-platter.bank128", "hdd", 47LL * 512LL));
    }
    // 7. a difference bank: its bytes add onto a base, and the arena fills whole rows
    {
        std::vector<Cut> rows;
        {
            Cut c;
            c.row_id = 400;
            c.bytes = wide_row(f.a, f.sa, 0);
            rows.push_back(c);
        }
        if (!cut_bank(f.nvme + "/l4b-delta.bank128", f.model_id, "nvme", rows, err, book::TagLowrankDelta)) {
            std::printf("FAIL: the delta bank would not be cut: %s\n", err.c_str());
            ++fails;
        }
        assets.push_back(bank_asset("${L4B_NVME}", "l4b-delta.bank128", "nvme", 16LL * 512LL, book::tag_name(book::TagLowrankDelta)));
    }
    // 8. a layer whose rows a bank would answer, but which the fill is never told about
    {
        std::vector<Cut> rows;
        {
            Cut c;
            c.row_id = 7;
            c.bytes = wide_row(f.b, f.sb, 5);
            rows.push_back(c);
        }
        if (!cut_bank(f.nvme + "/l4b-undescribed.bank128", f.model_id, "nvme", rows, err)) {
            std::printf("FAIL: the undescribed layer's bank would not be cut: %s\n", err.c_str());
            ++fails;
        }
        assets.push_back(bank_asset("${L4B_NVME}", "l4b-undescribed.bank128", "nvme", 30LL * 512LL));
    }
    assets.push_back(gguf_asset("${L4B_NVME}", "mother.gguf"));

    f.manifest = f.nvme + "/l4b.manifest";
    if (!write_ledger(f.manifest, f.model_id, assets, err)) {
        std::printf("FAIL: the ledger would not stand: %s\n", err.c_str());
        ++fails;
    }
    return fails == 0;
}

static void load_fixture(Fixture& f) {
    f.nvme = scratch() + "/nvme";
    f.hdd = scratch() + "/hdd";
    f.manifest = f.nvme + "/l4b.manifest";
    f.rows47 = {0, 1, 2, 3};
    fill_src(f.a, f.sa);
    fill_src(f.b, f.sb);
}

// ------------------------------------------------------------------ the geometry the fill agrees to
static l4bank::CardSlice slice_of(const Geom& g, int card) {
    l4bank::CardSlice c;
    c.ff0 = card == 0 ? 0 : g.cut;
    c.ff1 = card == 0 ? g.cut : g.ffn;
    c.gu_row_bytes = g.gu_row;
    c.gu_n_in = (std::size_t) g.ffn;
    c.dn_n_out = (std::size_t) g.dn_out;
    c.dn_type_bytes = g.dn_type;
    c.gu_stride = g.gu_stride(card);
    c.dn_stride = g.dn_stride(card);
    return c;
}

static bool describe(const Geom& g, std::string& why) {
    l4bank::CardSlice cs[2] = {slice_of(g, 0), slice_of(g, 1)};
    return l4bank::layer_setup(g.layer, cs, 2, g.arena(), g.gu_name, g.dn_name, why);
}

// The naturalize geometry for the same layer, so the third spelling of this layout can be compared too.
static bool describe_nat(const Geom& g, nat::WideGeo& out, std::string& why) {
    nat::CardGeo cg[2];
    for (int t = 0; t < 2; ++t) {
        const l4bank::CardSlice c = slice_of(g, t);
        cg[(size_t) t] = {c.ff0, c.ff1, c.gu_row_bytes, c.gu_n_in, c.dn_n_out, c.dn_type_bytes, c.gu_stride, c.dn_stride};
    }
    return nat::wide_geometry(cg, 2, out, why);
}

// A ledger, opened the way the engine's boundary opens one: from the knob, into a table over this model's rows --
// and handed over through arm(), which is the exact line engine.cu:200 executes. Going straight to use_ledger() is
// what let run/20261223-151018 ship: every case here installed a table by hand, so a boot that opened only
// FNX_L4_PF_BANK and therefore received no table at all was invisible to all twelve of them.
static bool open_ledger(Ledger& L, std::string& why) {
    if (!L.opened() && !L.open(kNL, kNEXP, "", why)) return false;
    l4bank::arm(&L);
    return true;
}

// ------------------------------------------------------------------ scenario 1: the two roads, byte for byte
static int road_parity() {
    Fixture f;
    load_fixture(f);
    std::string why;
    Ledger L;
    if (!open_ledger(L, why)) {
        std::printf("FAIL: the ledger would not open: %s\n", why.c_str());
        return fails + 1;
    }
    if (!describe(f.a, why) || !describe(f.b, why)) {
        std::printf("FAIL: a fixture layer was refused its own geometry: %s\n", why.c_str());
        return fails + 1;
    }
    nat::WideGeo wa, wb;
    if (!describe_nat(f.a, wa, why) || !describe_nat(f.b, wb, why)) {
        std::printf("FAIL: naturalize refused the same geometry: %s\n", why.c_str());
        return fails + 1;
    }
    if (wa.bytes != f.a.wide_bytes() || wb.bytes != f.b.wide_bytes()) {
        std::printf("FAIL: the two geometries disagree about a row: %zu / %zu against %zu / %zu\n", (size_t) wa.bytes,
                    (size_t) wb.bytes, f.a.wide_bytes(), f.b.wide_bytes());
        ++fails;
    }

    for (int e : f.rows47) {
        for (int t = 0; t < 2; ++t) {
            const std::size_t need = f.a.seat(t);
            std::vector<char> by_bank(need, 0), by_file(need, 0), by_nat(need, 0);
            std::string w;
            const bool got = l4bank::fill_card(f.a.layer, e, t, by_bank.data(), need, w);
            if (!got) {
                std::printf("FAIL: layer 47 expert %d card %d did not answer out of its bank: %s\n", e, t, w.c_str());
                ++fails;
                continue;
            }
            expert_fill::RowGeo rg;
            if (!gguf_geo(f.a, f.sa, t, rg) || !expert_fill::fill_row(rg, e, by_file.data())) {
                std::printf("FAIL: layer 47 expert %d card %d did not answer out of the file\n", e, t);
                ++fails;
                continue;
            }
            if (std::memcmp(by_bank.data(), by_file.data(), need) != 0) {
                std::size_t at = 0;
                while (at < need && by_bank[at] == by_file[at]) ++at;
                std::printf("FAIL: layer 47 expert %d card %d reads byte %zu of %zu differently out of the bank and "
                            "out of the file (%02x against %02x)\n",
                            e, t, at, need, (unsigned char) by_bank[at], (unsigned char) by_file[at]);
                ++fails;
            }
            if (!nat::gather_card(wa, t, (const unsigned char*) wide_row(f.a, f.sa, e).data(), wa.bytes,
                                  (unsigned char*) by_nat.data(), need, w) ||
                std::memcmp(by_bank.data(), by_nat.data(), need) != 0) {
                std::printf("FAIL: layer 47 expert %d card %d and naturalize's gather disagree: %s\n", e, t, w.c_str());
                ++fails;
            }
        }
    }
    // the narrower layer, same two roads
    {
        const std::size_t need = f.b.seat(1);
        std::vector<char> by_bank(need, 0), by_file(need, 0);
        std::string w;
        if (!l4bank::fill_card(f.b.layer, 5, 1, by_bank.data(), need, w)) {
            std::printf("FAIL: layer 12 expert 5 card 1 did not answer out of its bank: %s\n", w.c_str());
            ++fails;
        } else {
            expert_fill::RowGeo rg;
            if (!gguf_geo(f.b, f.sb, 1, rg) || !expert_fill::fill_row(rg, 5, by_file.data())) {
                std::printf("FAIL: layer 12 expert 5 card 1 did not answer out of the file\n");
                ++fails;
            } else if (std::memcmp(by_bank.data(), by_file.data(), need) != 0) {
                std::printf("FAIL: layer 12 expert 5 card 1 reads its slice differently out of the bank\n");
                ++fails;
            }
        }
    }
    const l4bank::Counts& c = l4bank::counts();
    check(c.rows == 5, "five rows answered out of a bank, and the count says " + std::to_string(c.rows));
    check(c.slices == 9, "nine card slices were gathered, and the count says " + std::to_string(c.slices));
    check(c.banks == 2, "two bank files were opened for five rows, and the count says " + std::to_string(c.banks));
    check(c.width == 0 && c.name == 0 && c.crc == 0 && c.archive == 0 && c.open == 0 && c.delta == 0,
          "nothing honest was refused (width " + std::to_string(c.width) + " / names " + std::to_string(c.name) +
              " / check " + std::to_string(c.crc) + " / archive " + std::to_string(c.archive) + " / open " +
              std::to_string(c.open) + " / delta " + std::to_string(c.delta) + ")");
    check(c.pread_ms >= 0 && (long long) c.bytes > 0,
          "the reads were timed and the bytes counted (" + std::to_string(c.bytes) + " bytes in " +
              std::to_string(c.pread_ms) + " ms)");
    check(l4bank::decided_bank(f.a.layer, 0) && l4bank::decided_bank(f.b.layer, 5),
          "a decided row stays decided, and the read-ahead can ask it without opening a bank");
    check(!l4bank::decided_bank(f.a.layer, 511), "a row nobody asked about is not decided");
    check((unsigned long long) c.bytes == 4ull * f.a.arena() + f.b.seat(1),
          "and the bytes are the seats that landed and nothing else: " + std::to_string(c.bytes) + " against " +
              std::to_string(4ull * f.a.arena() + f.b.seat(1)));

    // and the same row again, after another row has used the one scratch in between
    {
        std::vector<char> first(f.a.seat(0), 0), again(f.a.seat(0), 0);
        std::string w;
        std::vector<char> other(f.b.seat(0), 0);
        l4bank::fill_card(f.b.layer, 5, 0, other.data(), other.size(), w);
        l4bank::fill_card(f.a.layer, 2, 0, again.data(), again.size(), w);
        if (!l4bank::fill_card(f.a.layer, 2, 0, first.data(), first.size(), w) || first != again || first.empty()) {
            std::printf("FAIL: a row read after another row through the same scratch came back different\n");
            ++fails;
        }
    }

    // the one line the Gate C runner reads, printed and parsed back
    std::fflush(stderr);
    const std::string logpath = scratch() + "/say.txt";
    const int saved = dup(2);
    const int fd = open(logpath.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
    if (fd >= 0) {
        dup2(fd, 2);
        l4bank::say("desk");
        std::fflush(stderr);
        close(fd);
        dup2(saved, 2);
        ::close(saved);
        std::string text, e;
        if (book::read_small(logpath, text, e) && text.find("fnx: l4fill: desk:") == 0) {
            long long r = -1, ms = -1, bk = -1, sl = -1;
            double mib = -1.0;
            if (std::sscanf(text.c_str(),
                            "fnx: l4fill: desk: %lld row(s) and %lf MiB gathered out of .bank128 in %lld ms (%lld "
                            "bank file(s) opened, %lld slice(s)",
                            &r, &mib, &ms, &bk, &sl) != 5) {
                std::printf("FAIL: the l4fill line does not read back: %s\n", text.substr(0, 200).c_str());
                ++fails;
            } else {
                check(r == c.rows && bk == c.banks && sl == c.slices && ms == c.pread_ms,
                      "the l4fill line says the same figures the counters hold");
                check(text.find("refused no entry") != std::string::npos &&
                      text.find("archive") != std::string::npos && text.find("crc") != std::string::npos,
                      "the l4fill line names every refusal column a Gate C has to read");
            }
        } else {
            std::printf("FAIL: nothing was printed about the bank fill: %s\n", e.c_str());
            ++fails;
        }
    }
    return fails;
}

// ------------------------------------------------------------------ scenario 2: every refusal, counted
static int refusals() {
    Fixture f;
    load_fixture(f);
    std::string why;
    Ledger L;
    if (!open_ledger(L, why)) {
        std::printf("FAIL: the ledger would not open: %s\n", why.c_str());
        return fails + 1;
    }
    if (!describe(f.a, why)) {
        std::printf("FAIL: layer 47 refused its own geometry: %s\n", why.c_str());
        return fails + 1;
    }
    // The four banks that refuse live under layer 16, so layer 16 has to be described before any of them can be
    // judged: an undescribed layer is not a refusal, and the whole point of that rule is that it costs no count.
    Geom h = geom47();
    h.layer = 16;
    if (!describe(h, why)) {
        std::printf("FAIL: layer 16 refused layer 47's geometry: %s\n", why.c_str());
        return fails + 1;
    }
    std::vector<char> buf(f.a.wide_bytes(), 0);
    std::string w;

    // the row the ledger leaves to the original: expert 4 of layer 47 has no bank line, and the file has it
    check(!l4bank::fill_card(47, 4, 0, buf.data(), f.a.seat(0), w), "the original answers its own row");
    check(l4bank::counts().no_entry >= 1, "and that is counted as no entry, not as a failure");
    {
        expert_fill::RowGeo rg;
        check(gguf_geo(f.a, f.sa, 0, rg) && expert_fill::fill_row(rg, 4, buf.data()),
              "the file road still answers a row the ledger does not know");
    }

    // a row whose recorded length is one byte off (layer 16 expert 96)
    check(!l4bank::fill_card(16, 96, 0, buf.data(), f.a.seat(0), w), "a bank cut at another width is refused");
    check(w.find("is") != std::string::npos && w.find("bytes") != std::string::npos,
          "and the refusal names both lengths");
    check(l4bank::counts().width >= 1, "counted in the width column");

    // another model's two matrices, at the right length (layer 16 expert 200)
    check(!l4bank::fill_card(16, 200, 0, buf.data(), f.a.seat(0), w), "a bank of another model's weights is refused");
    check(w.find("q4_k") != std::string::npos, "and the refusal says what the bank called them");
    check(l4bank::counts().name >= 1, "counted in the names column");

    // a payload that no longer folds to the sealed value (layer 16 expert 300)
    check(!l4bank::fill_card(16, 300, 0, buf.data(), f.a.seat(0), w), "a payload that moved is refused");
    check(l4bank::counts().crc >= 1, "counted as a check-value disagreement");

    // an asset on the archive, which a decode miss may not reach for (layer 47 expert 448)
    check(!l4bank::fill_card(47, 448, 0, buf.data(), f.a.seat(0), w), "a platter row is refused on the hot route");
    check(w.find("hdd") != std::string::npos, "and the refusal says the archive");
    check(l4bank::counts().archive >= 1, "counted in the archive column");

    // a difference bank, whose bytes are not a row (layer 16 expert 400)
    check(!l4bank::fill_card(16, 400, 0, buf.data(), f.a.seat(0), w), "a delta bank is refused by the arena fill");
    check(w.find("LOWRANK_DELTA") != std::string::npos, "and the refusal names the tag");
    check(l4bank::counts().delta >= 1, "counted in the delta column");

    // a seat smaller than the slice it was handed
    {
        std::vector<char> small(f.a.seat(0) - 1, 0);
        check(!l4bank::fill_card(47, 1, 0, small.data(), small.size(), w), "a seat too small is refused with both sizes");
        check(w.find(std::to_string(f.a.seat(0))) != std::string::npos, "and the refusal says the slice's own length");
    }

    // a layer nobody described: not a refusal, and not a decision either
    {
        const l4bank::Counts before = l4bank::counts();
        std::vector<char> b2(f.b.seat(0), 0);
        check(!l4bank::fill_card(30, 7, 0, b2.data(), b2.size(), w), "a layer nobody described answers from the file");
        const l4bank::Counts after = l4bank::counts();
        check(before.width == after.width && before.no_entry == after.no_entry && before.archive == after.archive &&
                  before.open == after.open && before.name == after.name && before.crc == after.crc &&
                  before.rows == after.rows && before.banks == after.banks,
              "and asking about it judged nothing: no width, no entry, no bank opened, no row answered"
              " -- the caller's own GGUF column moves, because the caller did go to the file");
        Geom g = geom12();
        g.layer = 30;
        check(describe(g, w), "describing it afterwards is answered");
        check(l4bank::fill_card(30, 7, 0, b2.data(), b2.size(), w), "and its rows do answer out of the bank");
    }
    return fails;
}

// ------------------------------------------------------------------ scenario 3: a geometry this model cannot describe
static int geometry_refusals() {
    Fixture f;
    load_fixture(f);
    std::string why;
    const Geom g = geom47();
    l4bank::CardSlice ok[2] = {slice_of(g, 0), slice_of(g, 1)};

    {   // a gap: card 1 starts above where card 0 stopped, and its own seat still matches its own slice
        l4bank::CardSlice cs[2] = {ok[0], slice_of(g, 1)};
        cs[1].ff0 = g.cut + 32;
        cs[1].gu_stride = 2 * (std::size_t) (g.ffn - cs[1].ff0) * g.gu_row;
        cs[1].dn_stride = (std::size_t) g.dn_out * ((std::size_t) (g.ffn - cs[1].ff0) / 32) * g.dn_type;
        check(!l4bank::layer_setup(g.layer, cs, 2, cs[0].gu_stride + cs[0].dn_stride + cs[1].gu_stride + cs[1].dn_stride,
                                   g.gu_name, g.dn_name, why),
              "a card that does not start where the last one ended is refused");
        check(why.find(std::to_string(g.cut + 32)) != std::string::npos && why.find(std::to_string(g.cut)) != std::string::npos,
              "and the refusal names both ends of the gap");
    }
    {   // a seat that is not its own slice
        l4bank::CardSlice cs[2] = {ok[0], ok[1]};
        cs[1].gu_stride = g.gu_stride(1) + 4096;
        check(!l4bank::layer_setup(g.layer, cs, 2, g.arena(), g.gu_name, g.dn_name, why),
              "a seat bigger than its slice is refused");
    }
    {   // an arena row one byte off the bank row
        check(!l4bank::layer_setup(g.layer, ok, 2, g.arena() - 1, g.gu_name, g.dn_name, why),
              "an arena row one byte away from the bank row is refused");
        check(why.find(std::to_string(g.arena() - 1)) != std::string::npos, "and both figures are named");
    }
    {   // cards that disagree about the layer
        l4bank::CardSlice cs[2] = {ok[0], ok[1]};
        cs[1].dn_type_bytes = 16;
        check(!l4bank::layer_setup(g.layer, cs, 2, g.arena(), g.gu_name, g.dn_name, why),
              "two cards that disagree about a layer are refused");
    }
    {   // a slice that is not whole 32-value blocks
        l4bank::CardSlice cs[2] = {ok[0], ok[1]};
        cs[1].ff1 = g.ffn - 1;
        check(!l4bank::layer_setup(g.layer, cs, 2, g.arena(), g.gu_name, g.dn_name, why),
              "a slice that is not whole 32-value blocks is refused");
    }
    {   // no names: nothing to tell this bank from another model's
        check(!l4bank::layer_setup(g.layer, ok, 2, g.arena(), "", g.dn_name, why),
              "a layer with no matrix name is refused before any bank is opened");
    }
    {   // three cards, and a row that only divides between two
        check(!l4bank::layer_setup(g.layer, ok, 3, g.arena(), g.gu_name, g.dn_name, why),
              "a card count the slices do not answer is refused");
    }
    return fails;
}

// ------------------------------------------------------------------ scenario 4: off is nothing at all
//
// A knob unset is a claim about bytes, so it is measured as bytes: the child's stderr is redirected into a file and
// the file has to be empty, and no bank may be opened and no counter may move.
static int off_is_nothing() {
    Fixture f;
    load_fixture(f);
    std::string why;
    Ledger L;
    if (!L.open(kNL, kNEXP, "", why)) {
        std::printf("FAIL: the ledger would not open with the fill off: %s\n", why.c_str());
        return fails + 1;
    }
    check(!l4bank::on(), "FNX_L4_BANK_FILL unset means the fill is off whatever the ledger says");
    check(!l4bank::has_ledger(), "and the fill was never handed a table to ask");

    std::vector<char> buf(f.a.wide_bytes(), 0);
    std::string w;
    check(!l4bank::fill_card(47, 0, 0, buf.data(), f.a.seat(0), w), "a row the bank would answer is not answered");
    check(w.empty(), "and no reason is carried back, because nothing was asked");
    check(!l4bank::fill_card(16, 96, 0, buf.data(), f.a.seat(0), w), "a row the fill would refuse is not answered either");
    check(!l4bank::decided_bank(47, 0), "and nothing is decided");
    check(!l4bank::answers(47, 0, w), "and the pricing question a demote asks is answered false before it looks");
    check(w.empty(), "with no reason carried back, because nothing was asked");

    const l4bank::Counts c = l4bank::counts();
    check(c.rows == 0 && c.bytes == 0 && c.slices == 0 && c.banks == 0 && c.gguf == 0 && c.no_entry == 0 &&
              c.archive == 0 && c.width == 0 && c.name == 0 && c.open == 0 && c.delta == 0 && c.crc == 0,
          "no counter moved (rows " + std::to_string(c.rows) + " / banks " + std::to_string(c.banks) + " / gguf " +
              std::to_string(c.gguf) + " / no entry " + std::to_string(c.no_entry) + ")");

    std::fflush(stderr);
    const int saved = dup(2);
    const std::string logpath = scratch() + "/off.txt";
    const int fd = open(logpath.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
    if (fd >= 0) {
        dup2(fd, 2);
        l4bank::fill_card(47, 0, 0, buf.data(), f.a.seat(0), w);
        l4bank::say("off");
        l4bank::say_if_moved("off");
        l4bank::say_since("promote", l4bank::Counts{});
        std::fflush(stderr);
        close(fd);
        dup2(saved, 2);
        ::close(saved);
        check(file_size(logpath) == 0,
              "and not one byte was printed about a fill that was never armed (" + std::to_string(file_size(logpath)) +
                  " bytes)");
    }
    return fails;
}

// ------------------------------------------------------------------ scenario 5: no table, no bank rows
static int no_table_is_nothing() {
    Fixture f;
    load_fixture(f);
    std::string why;
    // The fill is armed by two knobs, not one: with nothing to ask, a bank row is not a row anyone can name.
    check(!l4bank::on(), "FNX_L4_BANK_FILL=1 with no FNX_L4_CATALOG is still off, because the table is the second gate");
    check(!l4cat::armed(), "and no ledger was named");
    std::vector<char> buf(f.a.wide_bytes(), 0);
    std::string w;
    check(!l4bank::fill_card(47, 0, 0, buf.data(), f.a.seat(0), w), "and no row answers out of a bank");
    check(!l4bank::decided_bank(47, 0), "and nothing is decided");
    check(!l4bank::answers(47, 0, w), "and the pricing question is answered false by the second gate too");
    check(!l4bank::pf_on(), "FNX_L4_PF_BANK=1 with no FNX_L4_CATALOG is closed as well, for the same reason");
    check(!l4bank::fill_pf_row(47, 0, 0, buf.data(), f.a.seat(0), w), "and the streamed slot reads the file");
    check(!l4bank::pf_decided_bank(47, 0), "... warming its pages exactly as it always did");
    const l4bank::Counts c = l4bank::counts();
    check(c.rows == 0 && c.banks == 0 && c.slices == 0 && c.gguf == 0 && c.no_entry == 0 && c.width == 0 &&
              c.open == 0,
          "off by way of the second gate counts nothing either (rows " + std::to_string(c.rows) + " / banks " +
              std::to_string(c.banks) + " / gguf " + std::to_string(c.gguf) + ")");

    std::fflush(stderr);
    const int saved = dup(2);
    const std::string logpath = scratch() + "/no-table.txt";
    const int fd = open(logpath.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
    if (fd >= 0) {
        dup2(fd, 2);
        Geom g = geom47();
        describe(g, why);   // describing a layer is the tier's own call, and it is the fill that decides to ignore it
        l4bank::say("no table");
        l4bank::say_if_moved("no table");
        std::fflush(stderr);
        close(fd);
        dup2(saved, 2);
        ::close(saved);
        check(file_size(logpath) == 0,
              "and nothing was printed about a fill the second gate closed (" +
                  std::to_string(file_size(logpath)) + " bytes)");
    }
    return fails;
}

//
// scenario 6: the demote's pricing asks this header the same question, quietly.
//
// run/20261223-104743 said "0 clean to the original file" for all 2,934 resident rows and refused every demote: a
// row whose card has neither a host copy nor a file geometry costs the host a park block, and with the RAM floor
// above what the host can give, a demote that has to park is a demote that says no. The arena fill is the other way
// a row's bytes come back, so l2_banks.cu's row_lane() now asks this header before it prices such a row. Two things
// have to hold at that boundary:
//
//   1. the answer is the answer the fill would give -- the same memo, the same refusal reasons, the same fail-closed
//      rules (a row on the archive is not clean, a bank cut at another width is not clean, a row the ledger leaves
//      to the original is priced by the original);
//   2. the walk is silent. The twelve columns say() prints are the ledger of bytes that moved; a walk over every
//      resident row would otherwise count thousands of refusals that never cost a byte. So every column is put back
//      after a pricing question -- except the bank files the probe really opened, which are a resource the run spent.
static int pricing_asks_quietly() {
    Fixture f;
    load_fixture(f);
    std::string why;
    Ledger L;
    if (!open_ledger(L, why)) {
        std::printf("FAIL: the ledger would not open: %s\n", why.c_str());
        return fails + 1;
    }
    Geom g47 = geom47();
    if (!describe(g47, why)) {
        std::printf("FAIL: layer 47 refused its own geometry: %s\n", why.c_str());
        return fails + 1;
    }
    Geom g30 = geom12();
    g30.layer = 30;
    if (!describe(g30, why)) {
        std::printf("FAIL: layer 30 refused layer 12's geometry: %s\n", why.c_str());
        return fails + 1;
    }
    Geom g16 = geom47();
    g16.layer = 16;
    if (!describe(g16, why)) {
        std::printf("FAIL: layer 16 refused layer 47's geometry: %s\n", why.c_str());
        return fails + 1;
    }

    // The four questions a demote asks before it drops a row, asked once each and judged exactly the way the fill
    // would judge them. Asked first, because a memo carries no refusal reason: asking the same row a second time
    // answers the same way and names nothing more.
    std::string w;
    const l4bank::Counts before = l4bank::counts();
    w.clear();
    check(l4bank::answers(47, 2, w), "a cut row is clean for a demote");
    check(l4bank::decided_bank(47, 2), "and the decision is remembered, so the next pricing pays nothing");
    w.clear();
    check(!l4bank::answers(47, 448, w), "an archive row is not clean: a decode miss may not reach the platter");
    check(w.find("hdd") != std::string::npos, "and the refusal says the archive");
    w.clear();
    check(!l4bank::answers(16, 96, w), "a bank cut at another width is not clean");
    check(w.find("bytes") != std::string::npos, "and the refusal names both lengths");
    w.clear();
    check(!l4bank::answers(47, 4, w), "a row the ledger leaves to the original is priced by the original");

    // Asked quietly: none of these four gathered a byte, and none of them reported itself. The one column allowed
    // to move is the bank files the questions really opened -- a descriptor and an index read the run did spend.
    const l4bank::Counts asked = l4bank::counts();
    check(asked.rows == before.rows && asked.bytes == before.bytes && asked.slices == before.slices,
          "a judgement gathers nothing: rows " + std::to_string(asked.rows) + " / slices " +
              std::to_string(asked.slices));
    check(asked.no_entry == before.no_entry && asked.width == before.width && asked.name == before.name &&
              asked.archive == before.archive && asked.delta == before.delta && asked.crc == before.crc &&
              asked.open == before.open,
          "a fresh judgement reports no refusal: no_entry " + std::to_string(asked.no_entry) + " / width " +
              std::to_string(asked.width) + " / names " + std::to_string(asked.name) + " / archive " +
              std::to_string(asked.archive) + " / delta " + std::to_string(asked.delta) + " / crc " +
              std::to_string(asked.crc) + " / open " + std::to_string(asked.open));
    check(asked.gguf == before.gguf,
          "and it claims no GGUF read it never did (gguf " + std::to_string(asked.gguf) + ")");
    check(asked.banks > before.banks, "the one column allowed to move is the bank files opened (" +
                                          std::to_string(before.banks) + " -> " + std::to_string(asked.banks) + ")");

    // The walk itself: one question per row, over the twelve rows this desk can name. The six the cut banks answer
    // are layer 47 experts 0..3, layer 30 expert 7, and layer 16 expert 300 (whose payload only fails at read time,
    // which the fill catches and the pricing cannot); the six they do not are a row the ledger leaves out, a platter
    // row, a bank cut at another width, another model's matrix names, a delta bank, and a row the bank does not
    // hold. Four of the twelve were judged a moment ago, so those four come out of the memo for free and the walk
    // judges the other eight -- silently, which is the whole point of this scenario.
    const int kRows[][2] = {{47, 0}, {47, 1}, {47, 2}, {47, 3}, {47, 4}, {47, 448},
                            {16, 96}, {16, 200}, {16, 300}, {16, 400}, {30, 7}, {30, 9}};
    int bank_rows = 0;
    for (const int (&r)[2] : kRows) {
        w.clear();
        if (l4bank::answers(r[0], r[1], w)) ++bank_rows;
    }
    const l4bank::Counts after = l4bank::counts();
    check(bank_rows == 6, "of these 12 rows the cut banks answer 6 (got " + std::to_string(bank_rows) + ")");
    check(after.rows == asked.rows && after.bytes == asked.bytes && after.slices == asked.slices,
          "a walk over 12 resident rows gathers nothing: rows " + std::to_string(after.rows) + " / slices " +
              std::to_string(after.slices));
    check(after.no_entry == asked.no_entry && after.width == asked.width && after.name == asked.name &&
              after.archive == asked.archive && after.delta == asked.delta && after.crc == asked.crc &&
              after.open == asked.open,
          "and reports none of the eight refusals it judged: no_entry " + std::to_string(after.no_entry) +
              " / width " + std::to_string(after.width) + " / names " + std::to_string(after.name) + " / archive " +
              std::to_string(after.archive) + " / delta " + std::to_string(after.delta) + " / crc " +
              std::to_string(after.crc) + " / open " + std::to_string(after.open));
    check(after.gguf == asked.gguf,
          "and claims no GGUF read it never did (gguf " + std::to_string(after.gguf) + ")");

    // and the memo the walk left behind is what the fill answers from: the refusal is reported where a byte moves
    const l4bank::Counts mid = l4bank::counts();
    std::vector<char> buf(f.a.seat(0), 0);
    check(!l4bank::fill_card(16, 96, 0, buf.data(), f.a.seat(0), w),
          "the fill after the walk still goes to the GGUF for a refused row");
    const l4bank::Counts last = l4bank::counts();
    check(last.gguf == mid.gguf + 1, "and that is where the GGUF column moves (was " + std::to_string(mid.gguf) +
                                         ", now " + std::to_string(last.gguf) + ")");
    check(last.width == mid.width + 1,
          "and so is the reason that refused it: the walk rolled its own judgement back, and the fallback this call "
          "actually made is this call's to report (was " + std::to_string(mid.width) + ", now " +
              std::to_string(last.width) + " -- the other reading is what lost 126 restored rows their column in "
              "run/20261223-134504)");
    check(last.rows == mid.rows, "while a refusal gathers no row");
    return fails;
}


// A batch is one event, so it gets exactly one line. A promote restores a few hundred rows inside a second, and the
// line inside fill_row() is rate limited to one every five seconds -- so the only reading a hand-back ever leaves in
// the log is the one taken on its first row (run/20261223-125426: a 127-row and a 254-row promote printed "GGUF
// answered 2, refused no entry 1" and nothing else). l4bank::say_since() prints the difference between the ledger the
// caller took before the batch and the ledger after it, and this scenario is that shape: work from an earlier call
// first, so a difference that prints the run's totals instead of its own is caught, then three bank rows for two
// cards plus one refused row, then the line itself.
static int promote_says_its_own_line() {
    Fixture f;
    load_fixture(f);
    std::string why;
    Ledger L;
    if (!open_ledger(L, why)) {
        std::printf("FAIL: the ledger would not open: %s\n", why.c_str());
        return fails + 1;
    }
    if (!describe(f.a, why) || !describe(f.b, why)) {
        std::printf("FAIL: a fixture layer was refused its own geometry: %s\n", why.c_str());
        return fails + 1;
    }
    Geom g16 = geom47();
    g16.layer = 16;
    if (!describe(g16, why)) {
        std::printf("FAIL: layer 16 refused layer 47's geometry: %s\n", why.c_str());
        return fails + 1;
    }
    std::string w;
    std::vector<char> buf(f.a.wide_bytes(), 0);

    // Somebody else's call first: a batch line that repeats the run's totals is only visible against a ledger that
    // already holds something.
    if (!l4bank::fill_card(f.a.layer, f.rows47[0], 0, buf.data(), f.a.seat(0), w)) {
        std::printf("FAIL: the row before the batch did not answer out of its bank: %s\n", w.c_str());
        return fails + 1;
    }
    const l4bank::Counts base = l4bank::snapshot();
    check(base.rows >= 1, "and the reading a batch takes already holds the earlier call's row");

    // The batch: three rows out of a bank, both cards, and one row a bank cannot answer at this width.
    int landed = 0;
    for (int k = 1; k < 4 && k < (int) f.rows47.size(); ++k)
        for (int t = 0; t < 2; ++t)
            if (l4bank::fill_card(f.a.layer, f.rows47[k], t, buf.data(), f.a.seat(t), w)) ++landed;
    check(landed == 6, "the batch landed three bank rows for two cards (landed " + std::to_string(landed) + ")");
    w.clear();
    check(!l4bank::fill_card(16, 96, 0, buf.data(), f.a.seat(0), w), "and refused one row cut at another width");

    const l4bank::Counts now = l4bank::snapshot();
    const l4bank::Counts d = l4bank::since(now, base);
    check(d.rows == 3 && d.slices == 6, "the difference names the batch, not the run: rows " + std::to_string(d.rows) +
                                            " / slices " + std::to_string(d.slices));
    check(d.gguf == 1, "the row that went to the model's mapping is in this call's GGUF column");
    check(d.width == 1 && d.no_entry == 0 && d.crc == 0 && d.name == 0,
          "and the reason it refused is the width column, not another one's");
    check(d.bytes == (long long) (3ull * f.a.arena()), "with the bytes that actually landed (was " +
                                                          std::to_string(d.bytes) + " of " +
                                                          std::to_string(3ull * f.a.arena()) + ")");

    // The line itself: exactly one, labelled with the call, carrying the difference and not the totals.
    std::fflush(stderr);
    const int saved = dup(2);
    const std::string logpath = scratch() + "/promote_line.txt";
    const int fd = open(logpath.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
    if (fd < 0) {
        std::printf("FAIL: cannot open a file to catch the batch line\n");
        return fails + 1;
    }
    dup2(fd, 2);
    l4bank::say_since("promote", base);
    std::fflush(stderr);
    close(fd);
    dup2(saved, 2);
    ::close(saved);
    FILE* rd = std::fopen(logpath.c_str(), "rb");
    std::string text;
    if (rd) {
        char chunk[4096];
        std::size_t got = 0;
        while ((got = std::fread(chunk, 1, sizeof(chunk), rd)) > 0) text.append(chunk, got);
        std::fclose(rd);
    }
    const int lines_written = (int) std::count(text.begin(), text.end(), '\n');
    check(lines_written == 1, "one line for one call (" + std::to_string(lines_written) + " written)");
    check(text.rfind("fnx: l4fill: promote: 3 row(s) ", 0) == 0, "labelled with the call: " + text.substr(0, 60));
    check(text.find("6 slice(s)") != std::string::npos, "with the gathers this call made");
    check(text.find("GGUF answered 1,") != std::string::npos, "with this call's GGUF answer");
    check(text.find("width 1,") != std::string::npos, "and the refusal in the column that names it");
    check(text.find(std::to_string(now.rows) + " row(s)") == std::string::npos,
          "never the run's total of " + std::to_string(now.rows) + " rows: " + text.substr(0, 60));
    return fails;
}

// ------------------------------------------------------------------ the runner
//
// The one rule about a card's FF slice. A two-card run's first card starts at 0, and l2_banks.cu's file_geo() used
// to read that as "no slice at all": every (card 0, layer) geometry was refused, no row could be priced clean, and
// run/20261223-104743 refused all 503 of its demotes with "0 clean to the original file". expert_fill.hpp spells
// the rule once now, and row_geometry() above has always used it -- the desk's own file road (gguf_geo with card 0,
// which every scenario here drives) is the proof that a slice starting at 0 is a slice.
static int slice_shape_rule() {
    check(expert_fill::slice_shape_ok(0, 512), "card 0's slice starts at 0, which is a whole number of 32-value blocks");
    check(expert_fill::slice_shape_ok(512, 1024), "card 1's slice is accepted");
    check(!expert_fill::slice_shape_ok(0, 0), "an empty slice is refused");
    check(!expert_fill::slice_shape_ok(-1, 512), "a slice that starts below the first value is refused");
    check(!expert_fill::slice_shape_ok(3, 512), "a slice that starts mid-block is refused");
    check(!expert_fill::slice_shape_ok(0, 515), "a slice that ends mid-block is refused");
    return fails;
}

typedef int (*Scenario)();
// ------------------------------------------------------------------ the prompt path's own road (Step 4c)
//
// FNX_L4_PF_BANK is a second door and not a second copy of the first one, and what it fills is a page-locked scratch
// line rather than an arena row. What has to hold before a pass is allowed to read its streamed rows out of a bank:
// the bytes are the file road's bytes at both widths and both cards; the door closes on its own knob and on a missing
// catalog; an archive asset is closed on the batch route for the batch's own reason (tier_catalog.hpp:111-134), which
// is the same answer the hot route gives; the two read-aheads keep their own gates over one memo; and the pass's line
// is one line, printed once, that a Gate C can parse back.
static std::string captured_stderr(void (*fn)(void*), void* ctx) {
    const std::string path = scratch() + "/cap.txt";
    std::fflush(stderr);
    const int saved = dup(2);
    const int fd = open(path.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
    if (fd < 0) {
        if (saved >= 0) ::close(saved);
        return std::string();
    }
    dup2(fd, 2);
    fn(ctx);
    std::fflush(stderr);
    close(fd);
    dup2(saved, 2);
    ::close(saved);
    std::string text, e;
    if (!book::read_small(path, text, e)) return std::string();
    return text;
}

struct SayCtx {
    l4bank::Counts base;
    const char* at;
    bool gate = true;   // which door asked: the arena's fill, or the prompt's streamed slot
};

static void say_since_thunk(void* v) {
    SayCtx* c = (SayCtx*) v;
    l4bank::say_since(c->at, c->base, c->gate);
}

static int count_lines(const std::string& text, const std::string& at) {
    int n = 0;
    for (std::string::size_type at_pos = 0; (at_pos = text.find(at, at_pos)) != std::string::npos; at_pos += at.size())
        ++n;
    return n;
}

static int prefill_parity() {
    Fixture f;
    load_fixture(f);
    std::string why;
    Ledger L;
    if (!open_ledger(L, why)) {
        std::printf("FAIL: the ledger would not open: %s\n", why.c_str());
        return fails + 1;
    }
    if (!describe(f.a, why) || !describe(f.b, why)) {
        std::printf("FAIL: a fixture layer was refused its own geometry: %s\n", why.c_str());
        return fails + 1;
    }
    if (!l4bank::pf_on()) {
        std::printf("FAIL: FNX_L4_PF_BANK=1 with a catalog standing did not open the prompt door\n");
        return fails + 1;
    }
    const l4bank::Counts base = l4bank::counts();

    // a streamed slot is one card's slice: the same bytes the strided walk cuts, out of one pread and a gather
    for (int e : f.rows47) {
        for (int t = 0; t < 2; ++t) {
            const std::size_t need = f.a.seat(t);
            std::vector<char> by_bank(need, 0), by_file(need, 0);
            std::string w;
            if (!l4bank::fill_pf_row(f.a.layer, e, t, by_bank.data(), need, w)) {
                std::printf("FAIL: layer 47 expert %d card %d did not answer a streamed slot out of its bank: %s\n", e, t,
                            w.c_str());
                ++fails;
                continue;
            }
            expert_fill::RowGeo rg;
            if (!gguf_geo(f.a, f.sa, t, rg) || !expert_fill::fill_row(rg, e, by_file.data())) {
                std::printf("FAIL: layer 47 expert %d card %d did not answer the same slot out of the file\n", e, t);
                ++fails;
                continue;
            }
            check(by_bank == by_file,
                  "layer 47 expert " + std::to_string(e) + " card " + std::to_string(t) +
                      " lands the same bytes in a streamed slot from the bank and from the file");
        }
    }
    // the narrower layer, whose row is a different width: the same seat rule, the same bytes
    {
        const std::size_t need = f.b.seat(1);
        std::vector<char> by_bank(need, 0), by_file(need, 0);
        std::string w;
        if (!l4bank::fill_pf_row(f.b.layer, 5, 1, by_bank.data(), need, w)) {
            std::printf("FAIL: layer 12 expert 5 card 1 did not answer a streamed slot out of its bank: %s\n", w.c_str());
            ++fails;
        } else {
            expert_fill::RowGeo rg;
            if (!gguf_geo(f.b, f.sb, 1, rg) || !expert_fill::fill_row(rg, 5, by_file.data())) {
                std::printf("FAIL: layer 12 expert 5 card 1 did not answer the same slot out of the file\n");
                ++fails;
            } else
                check(by_bank == by_file, "and a narrower layer's slot lands the same bytes either way");
        }
    }
    // the batch's own sentence for a platter row: an hdd asset is closed here too, and says why in batch words
    {
        std::vector<char> buf(f.a.seat(0), 0);
        std::string w;
        check(!l4bank::fill_pf_row(47, 448, 0, buf.data(), f.a.seat(0), w),
              "a prompt batch may not reach for the archive either, and reads no byte of it");
        check(w.find("hdd") != std::string::npos, "the refusal names the platter");
        check(w.find("prefill batch") != std::string::npos, "... and the route that refused it");
    }

    const l4bank::Counts c = l4bank::since(l4bank::snapshot(), base);
    check(c.rows == 5 && c.slices == 9,
          "five rows out of the banks and nine card slices gathered, and the count says " + std::to_string(c.rows) +
              " / " + std::to_string(c.slices));
    check(c.archive == 1 && c.width == 0 && c.name == 0 && c.crc == 0 && c.delta == 0 && c.open == 0 && c.gguf == 1,
          "one refusal, in the column for the route that made it, and no other column moved");
    check(l4bank::pf_decided_bank(f.a.layer, 0) && !l4bank::pf_decided_bank(47, 448),
          "the slot's read-ahead believes a row a bank answered and leaves the platter one to warm");
    check(!l4bank::pf_decided_bank(47, 511), "a row nobody asked about is not promised cold");

    // the pass's own line: one line, and a Gate C can read its figures back
    SayCtx ctx{base, "prefill"};
    ctx.gate = l4bank::pf_on();   // the gate l2_pf's end_pass() hands over
    const std::string text = captured_stderr(say_since_thunk, &ctx);
    check(count_lines(text, "fnx: l4fill: prefill:") == 1,
          "one l4fill: prefill: line for one pass, and the capture says " + std::to_string(count_lines(text, "fnx: l4fill: prefill:")));
    long long r = -1, ms = -1, bk = -1, sl = -1;
    double mib = -1.0;
    check(std::sscanf(text.c_str(),
                      "fnx: l4fill: prefill: %lld row(s) and %lf MiB gathered out of .bank128 in %lld ms (%lld bank "
                      "file(s) opened, %lld slice(s)",
                      &r, &mib, &ms, &bk, &sl) == 5 && r == c.rows && sl == c.slices && bk == c.banks && ms == c.pread_ms,
          "and the line says this pass's own figures: " + text.substr(0, 220));
    return fails;
}

// ------------------------------------------------------------------ scenario: rows filled at the same time
//
// Step 4e's contract, at the desk. The tier asks banks for rows from more than one thread now: the prewarm's fan-out
// (src/l2_pf.cu:2085), the burst's read-ahead (src/l2_banks.cu:1219), and a refill whose pread no longer runs inside
// the decision lock. What may not change is the answer. A row out of a bank is the same bytes whoever asks, in
// whatever order, and the ledger still counts rows, slices and reasons the way a Gate C line reads them back.
//
// The counters are checked where they are still deterministic: a slice and its bytes are one per successful fill no
// matter how the threads interleave, a row is at least once per distinct row and at most once per fill (a bucket that
// lost its row to a collision re-reads it, which is what sixteen buckets buy), and a refusal is zero because every
// row this scenario asks has a bank behind it.
static int parallel_fills() {
    Fixture f;
    load_fixture(f);
    std::string why;
    Ledger L;
    if (!open_ledger(L, why)) {
        std::printf("FAIL: the ledger would not open: %s\n", why.c_str());
        return fails + 1;
    }
    if (!describe(f.a, why) || !describe(f.b, why)) {
        std::printf("FAIL: a fixture layer was refused its own geometry: %s\n", why.c_str());
        return fails + 1;
    }
    if (!l4bank::on() || !l4bank::pf_on()) {
        std::printf("FAIL: neither door is open, and a storm of fills proves nothing\n");
        return fails + 1;
    }

    // the reference roads, built one row at a time before a second thread exists
    struct Ask { int layer, expert, card; std::size_t need; };
    std::vector<Ask> asks;
    for (int e : f.rows47)
        for (int t = 0; t < 2; ++t) asks.push_back({f.a.layer, e, t, f.a.seat(t)});
    asks.push_back({f.b.layer, 5, 1, f.b.seat(1)});
    std::vector<std::vector<char> > want(asks.size());
    for (size_t k = 0; k < asks.size(); ++k) {
        want[k].assign(asks[k].need, 0);
        std::string w;
        if (!l4bank::fill_card(asks[k].layer, asks[k].expert, asks[k].card, want[k].data(), asks[k].need, w)) {
            std::printf("FAIL: expert %d card %d refused its own reference fill: %s\n", asks[k].expert,
                        asks[k].card, w.c_str());
            ++fails;
            return fails;
        }
        const bool wide = asks[k].layer == f.a.layer;
        expert_fill::RowGeo rg;
        std::vector<char> by_file(asks[k].need, 0);
        if (!gguf_geo(wide ? f.a : f.b, wide ? f.sa : f.sb, asks[k].card, rg) ||
            !expert_fill::fill_row(rg, asks[k].expert, by_file.data())) {
            std::printf("FAIL: expert %d card %d had no file road to compare against\n", asks[k].expert,
                        asks[k].card);
            ++fails;
            return fails;
        }
        check(want[k] == by_file, "expert " + std::to_string(asks[k].expert) + " card " +
                                      std::to_string(asks[k].card) + ": the reference fill is the file's own bytes");
    }

    // The platter row is decided before the storm so its memo says "the file", and the read-ahead has to believe
    // that without ever reaching for a bank -- the same rule the burst obeys at src/l2_banks.cu:1219.
    {
        std::vector<char> buf(f.a.seat(0), 0);
        std::string w;
        (void) l4bank::fill_pf_row(47, 448, 0, buf.data(), f.a.seat(0), w);
        check(!l4bank::warm_row(47, 448) && !l4bank::drain_row(47, 448),
              "a row the archive refused is neither warmed nor handed back by this header");
    }

    // ---- the storm: eight threads, the same rows, three different orders, and the read-ahead asked from the same
    // threads that are filling. Everything they write is their own; the only shared things are the buckets, the
    // lease pool, the memo and the ledger.
    const l4bank::Counts base = l4bank::counts();
    const int kThreads = 8, kRounds = 12;
    std::atomic<int> wrong(0), good(0);
    std::atomic<long long> good_bytes(0);
    std::vector<std::thread> th;
    for (int h = 0; h < kThreads; ++h) {
        th.push_back(std::thread([&, h]() {
            for (int r = 0; r < kRounds; ++r) {
                const size_t k = (size_t) ((h * 7 + r * 3 + (h & 1) * 5) % asks.size());
                const Ask& a = asks[k];
                std::vector<char> got(a.need, 0);
                std::string w;
                if (!l4bank::fill_card(a.layer, a.expert, a.card, got.data(), a.need, w)) {
                    ++wrong;
                    continue;
                }
                if (got != want[k]) {
                    ++wrong;
                } else {
                    ++good;
                    good_bytes += (long long) a.need;
                }
                (void) l4bank::warm_row(a.layer, a.expert);
                (void) l4bank::drain_row(a.layer, a.expert);
                (void) l4bank::decided_bank(a.layer, a.expert);
            }
        }));
    }
    for (size_t k = 0; k < th.size(); ++k) th[k].join();

    const long long fills = (long long) good + (long long) wrong;
    check(wrong == 0, "eight threads over " + std::to_string(fills) +
                          " bank fills, in three orders: every one of them landed the reference bytes");
    const l4bank::Counts c = l4bank::since(l4bank::snapshot(), base);
    check(c.slices == fills, "one slice per successful fill, and the ledger says " + std::to_string(c.slices) +
                                 " of " + std::to_string(fills));
    check((long long) c.bytes == good_bytes.load(), "and the bytes say so too: " + std::to_string((long long) c.bytes) +
                                                        " of " + std::to_string(good_bytes.load()));
    check(c.rows >= (long long) asks.size() && c.rows <= fills,
          "rows counted per row read, never per card ask: " + std::to_string(c.rows) + " reads for " +
              std::to_string(asks.size()) + " rows and " + std::to_string(fills) + " fills");
    check(c.gguf == 0 && c.no_entry == 0 && c.archive == 0 && c.width == 0 && c.name == 0 && c.open == 0 &&
              c.delta == 0 && c.crc == 0,
          "no column of refusals moved while every row in the storm had a bank behind it");

    // The read-ahead and the hand-back are a request to the kernel, not a line in the ledger: nothing they do may
    // move a counter, and a run that never opened a door may not ask at all.
    const l4bank::Counts quiet_before = l4bank::snapshot();
    for (int k = 0; k < 64; ++k) {
        check(l4bank::warm_row(f.a.layer, 0) == l4bank::warm_row(f.a.layer, 0), "warming a bank row twice is twice");
        (void) l4bank::drain_row(f.a.layer, (k % 4));
        (void) l4bank::memo_answers(f.a.layer, 0);
    }
    const l4bank::Counts quiet = l4bank::since(l4bank::snapshot(), quiet_before);
    check(quiet.rows == 0 && quiet.slices == 0 && quiet.bytes == 0 && quiet.gguf == 0 && quiet.banks == 0 &&
              quiet.pread_ms >= 0,
          "and neither the read-ahead nor the hand-back wrote a figure into the ledger");
    return fails;
}

// ------------------------------------------------------------------ two doors, and neither opens the other
static int pf_two_doors() {
    Fixture f;
    load_fixture(f);
    std::string why;
    Ledger L;
    if (!open_ledger(L, why)) {
        std::printf("FAIL: the ledger would not open: %s\n", why.c_str());
        return fails + 1;
    }
    if (!describe(f.a, why)) {
        std::printf("FAIL: layer 47 refused its own geometry: %s\n", why.c_str());
        return fails + 1;
    }
    check(!l4bank::on(), "FNX_L4_BANK_FILL unset keeps the arena's door shut");
    check(l4bank::pf_on(), "... and FNX_L4_PF_BANK opens only its own");
    std::vector<char> buf(f.a.seat(0), 0);
    std::string w;
    check(!l4bank::fill_card(47, 0, 0, buf.data(), buf.size(), w), "a shut arena door asks nothing of a bank");
    const l4bank::Counts& shut = l4bank::counts();
    check(shut.rows == 0 && shut.slices == 0 && shut.banks == 0 && shut.gguf == 0 && shut.no_entry == 0,
          "and it reads no table, opens no file, counts nothing and refuses nothing");
    check(!l4bank::decided_bank(47, 0), "the arena's read-ahead is shut with it, so its pages warm as they always did");
    check(l4bank::fill_pf_row(47, 0, 0, buf.data(), buf.size(), w), "the streamed slot asks for itself");
    check(l4bank::counts().rows == 1 && l4bank::counts().slices == 1 && l4bank::counts().banks == 1,
          "and that is the only thing the count moves");
    check(!l4bank::decided_bank(47, 0) && l4bank::pf_decided_bank(47, 0),
          "the two read-aheads keep their own gates over one shared memo, so one door's answer cannot cool the other");
    // ... and the prompt path can report on its own. With FNX_L4_BANK_FILL unset the only door that asked is
    // FNX_L4_PF_BANK's; a pass that read a bank and printed nothing is unauditable (run/20261223-134504 had no
    // prefill line to read at all, because say_since() listened to the arena's knob).
    SayCtx asked{l4bank::Counts{}, "prefill"};
    asked.gate = l4bank::pf_on();
    const std::string text = captured_stderr(say_since_thunk, &asked);
    check(count_lines(text, "fnx: l4fill: prefill:") == 1,
          "the slot's own door prints its line with the arena's door still shut: " + text.substr(0, 160));
    long long rows = -1;
    check(std::sscanf(text.c_str(), "fnx: l4fill: prefill: %lld row(s)", &rows) == 1 && rows == 1,
          "and the line names the one row this pass asked for: " + text.substr(0, 200));
    SayCtx quiet{l4bank::Counts{}, "promote"};
    quiet.gate = l4bank::on();
    check(captured_stderr(say_since_thunk, &quiet).find("l4fill") == std::string::npos,
          "while the arena's door, which asked nothing at all, still says nothing");
    return fails;
}

// ------------------------------------------------------------------ a shut prompt door is nothing at all
static int pf_off_is_nothing() {
    Fixture f;
    load_fixture(f);
    std::string why;
    Ledger L;
    if (!open_ledger(L, why)) {
        std::printf("FAIL: the ledger would not open: %s\n", why.c_str());
        return fails + 1;
    }
    if (!describe(f.a, why)) {
        std::printf("FAIL: layer 47 refused its own geometry: %s\n", why.c_str());
        return fails + 1;
    }
    check(!l4bank::pf_on(), "FNX_L4_PF_BANK unset or 0 is a closed door, catalog or no catalog");
    std::vector<char> buf(f.a.seat(0), 0);
    std::string w;
    check(!l4bank::fill_pf_row(47, 0, 0, buf.data(), buf.size(), w), "and the slot reads the file as it always did");
    check(!l4bank::pf_decided_bank(47, 0), "... warming its pages as it always did");
    const l4bank::Counts& c = l4bank::counts();
    check(c.rows == 0 && c.bytes == 0 && c.slices == 0 && c.banks == 0 && c.gguf == 0 && c.no_entry == 0 && c.archive == 0 &&
              c.width == 0 && c.name == 0 && c.open == 0 && c.delta == 0 && c.crc == 0,
          "twelve columns, all of them still zero");
    SayCtx ctx{l4bank::Counts{}, "prefill"};
    ctx.gate = l4bank::pf_on();   // closed: end_pass() hands over a false gate and the ledger stays silent
    const std::string text = captured_stderr(say_since_thunk, &ctx);
    check(text.find("l4fill") == std::string::npos, "and not one word printed: " + text.substr(0, 120));
    return fails;
}

// ------------------------------------------------------------------ the handoff a boot actually performs
//
// engine.cu hands the ledger over through l4bank::arm(), and note_layer() describes a layer only while
// layers_wanted() says so. Before run/20261223-151018 both of them listened to FNX_L4_BANK_FILL alone, so a boot
// that opened only the prompt's door -- Run 11b, FNX_L4_PF_BANK=1 -- reached a streamed slot with no table and no
// layer geometry: every row fell back to the model's mapping, not one column moved, and the pass printed
// "l4fill: prefill: 0 row(s) ... refused no entry 0". A desk run that installed its own table by hand could not see
// that, which is why open_ledger() goes through arm() now and these two cases read the doors the boot reads.
static int arm_takes_the_table_for_one_door() {
    Fixture f;
    load_fixture(f);
    std::string why;
    Ledger L;
    check(!l4bank::on() && l4bank::pf_on(), "FNX_L4_PF_BANK alone leaves the arena's own door shut");
    check(l4bank::armed() && l4bank::layers_wanted(), "but a door stands open, so the table and the geometry are wanted");
    if (!open_ledger(L, why)) {
        std::printf("FAIL: the ledger would not open: %s\n", why.c_str());
        return fails + 1;
    }
    check(l4bank::has_ledger(), "and the boot's own handoff handed it over, table and all");
    if (!describe(f.a, why)) {
        std::printf("FAIL: layer 47 refused its own geometry: %s\n", why.c_str());
        return fails + 1;
    }
    std::vector<char> buf(f.a.seat(0), 0);
    std::string w;
    check(l4bank::fill_pf_row(47, 0, 0, buf.data(), buf.size(), w), "so the streamed slot reads its row from a bank: " + w);
    check(l4bank::counts().rows == 1 && l4bank::counts().slices == 1 && l4bank::counts().no_entry == 0,
          "one row, one slice, not one refusal: rows " + std::to_string(l4bank::counts().rows) + ", no_entry " +
              std::to_string(l4bank::counts().no_entry));
    return fails;
}

static int arm_off_keeps_the_table_to_itself() {
    Fixture f;
    load_fixture(f);
    (void) f;
    check(!l4bank::armed() && !l4bank::layers_wanted(),
          "with neither FNX_L4_BANK_FILL nor FNX_L4_PF_BANK open, no door is open at all");
    Ledger L;
    l4bank::arm(&L);   // the boot's line, run behind two shut doors
    check(!l4bank::has_ledger(), "and arm() hands nothing over: no table, no pointer, no ledger read");
    std::vector<char> buf(64, 0);
    std::string w;
    check(!l4bank::fill_pf_row(47, 0, 0, buf.data(), buf.size(), w), "the slot keeps reading the file it always read");
    const l4bank::Counts& c = l4bank::counts();
    check(c.rows == 0 && c.banks == 0 && c.gguf == 0 && c.no_entry == 0, "and the twelve columns stay zero");
    return fails;
}

// ------------------------------------------------------------------ a streamed piece names its card
//
// plan() builds one layer's streamed copies as aggregates of its own Piece record (src/l2_pf.cu:60-72 and
// :1899-1925), and for a zero boot the piece is {nullptr, dst, gs + ds, expert, &cp->geo, t}. The build that first
// ran run/20261223-160836 stopped after the fifth member, so every geo piece carried card == -1; fill_into() answered
// that with a bare false -- no column, no sentence -- and the pass printed "l4fill: prefill: 0 row(s) ... refused no
// entry 0" across 49,016 streamed rows with FNX_L4_BANK_FILL unset, FNX_L4_PF_BANK=1, FNX_ZERO_BOOT=1 and a ledger
// that named 512 of them. The record below is that caller at the same arity, in the same door combination, and what
// it gets now is the two answers the contract says: the bank's own bytes when the piece names a card, and a refusal
// the pass can count and name when it does not.
static int pf_piece_names_its_card() {
    Fixture f;
    load_fixture(f);
    std::string why;
    Ledger L;
    if (!open_ledger(L, why)) {
        std::printf("FAIL: the ledger would not open: %s\n", why.c_str());
        return fails + 1;
    }
    check(!l4bank::on() && l4bank::pf_on(), "the arena's door shut and the prompt's door open is Run 11b's combination");
    if (!describe(f.a, why)) {
        std::printf("FAIL: layer 47 refused its own geometry: %s\n", why.c_str());
        return fails + 1;
    }

    // the caller's record, member for member with src/l2_pf.cu:60-72: leave the last one out and it stays at -1
    struct SlotPiece {
        const char* src;
        char* dst;
        std::size_t len;
        int expert = -1;
        const expert_fill::RowGeo* geo = nullptr;
        int card = -1;
    };

    const l4bank::Counts base = l4bank::counts();

    // 1. the shape of the bug, and the loudness it owes it
    expert_fill::RowGeo lost_geo;
    if (!gguf_geo(f.a, f.sa, 0, lost_geo)) {
        std::printf("FAIL: layer 47 card 0 refused its own file geometry\n");
        return fails + 1;
    }
    std::vector<char> lost(f.a.seat(0), 0);
    SlotPiece forgotten{nullptr, lost.data(), f.a.seat(0), f.rows47[1], &lost_geo};
    check(forgotten.card == -1, "an aggregate that stops before the card leaves it at -1, exactly as plan() did");
    std::string w;
    const l4bank::Counts before_lost = l4bank::counts();
    check(!l4bank::fill_pf_row(f.a.layer, forgotten.expert, forgotten.card, forgotten.dst, forgotten.len, w),
          "and the header refuses such a piece instead of answering it by accident");
    const l4bank::Counts after_lost = l4bank::counts();
    check(after_lost.gguf == before_lost.gguf + 1 && after_lost.width == before_lost.width + 1 &&
              after_lost.rows == before_lost.rows && after_lost.slices == before_lost.slices,
          "counted once, in the GGUF column and in the width column: gguf +" +
              std::to_string(after_lost.gguf - before_lost.gguf) + ", width +" +
              std::to_string(after_lost.width - before_lost.width));
    check(w.find("card -1") != std::string::npos && w.find(std::to_string(fnx::NCARD)) != std::string::npos,
          "and the sentence names the card it could not place: " + w);
    check(!l4bank::fill_pf_row(f.a.layer, forgotten.expert, forgotten.card, forgotten.dst, forgotten.len, w),
          "asked again for that row's second card, still refused");
    check(l4bank::counts().gguf == after_lost.gguf && l4bank::counts().width == after_lost.width,
          "and still one row counted, because a row is one row and not two asks");
    check(!l4bank::pf_decided_bank(f.a.layer, f.rows47[1]), "... and an unplaceable ask promises nothing about the row");

    // 2. the same piece with its card: the bank answers, and the bytes are the file's own
    for (int t = 0; t < fnx::NCARD; ++t) {
        expert_fill::RowGeo rg;
        if (!gguf_geo(f.a, f.sa, t, rg)) {
            std::printf("FAIL: layer 47 card %d refused its own file geometry\n", t);
            ++fails;
            continue;
        }
        std::vector<char> by_bank(f.a.seat(t), 0), by_file(f.a.seat(t), 0);
        SlotPiece named{nullptr, by_bank.data(), f.a.seat(t), f.rows47[0], &rg, t};
        if (!l4bank::fill_pf_row(f.a.layer, named.expert, named.card, named.dst, named.len, w)) {
            std::printf("FAIL: layer 47 expert %d card %d did not answer a streamed slot once the piece named it: %s\n",
                        f.rows47[0], t, w.c_str());
            ++fails;
            continue;
        }
        if (!expert_fill::fill_row(rg, f.rows47[0], by_file.data())) {
            std::printf("FAIL: layer 47 expert %d card %d did not answer the same slot out of the file\n", f.rows47[0], t);
            ++fails;
            continue;
        }
        check(by_bank == by_file,
              "layer 47 expert " + std::to_string(f.rows47[0]) + " card " + std::to_string(t) +
                  " lands the same bytes from the bank as from the strided walk");
    }

    // 3. the row the ledger leaves to the model: no entry, and that is the GGUF column talking
    std::vector<char> original(f.a.seat(0), 0);
    check(!l4bank::fill_pf_row(f.a.layer, 4, 0, original.data(), original.size(), w),
          "the row the ledger leaves to the model's own file answers from the file, counted");

    const l4bank::Counts c = l4bank::since(l4bank::snapshot(), base);
    const long long refused = c.no_entry + c.width + c.archive + c.name + c.crc + c.open + c.delta;
    check(c.rows > 0 && c.gguf > 0 && c.no_entry > 0,
          "this combination really fills the three columns a Gate C reads: rows " + std::to_string(c.rows) + ", gguf " +
              std::to_string(c.gguf) + ", no_entry " + std::to_string(c.no_entry));
    check(refused == c.gguf,
          "and every row the model's mapping answered names its reason: reasons " + std::to_string(refused) +
              " vs gguf " + std::to_string(c.gguf));
    check(c.rows + c.gguf == 3 && c.slices == fnx::NCARD,
          "three rows looked at (one unplaceable, one answered, one left to the model) and one bank row gathered once "
          "per card: rows " + std::to_string(c.rows) + " + gguf " + std::to_string(c.gguf) + ", slices " +
              std::to_string(c.slices));

    SayCtx ctx{base, "prefill"};
    ctx.gate = l4bank::pf_on();   // end_pass() hands over this path's own door
    const std::string text = captured_stderr(say_since_thunk, &ctx);
    long long r = -1, ms = -1, bk = -1, sl = -1;
    double mib = -1.0;
    check(std::sscanf(text.c_str(),
                      "fnx: l4fill: prefill: %lld row(s) and %lf MiB gathered out of .bank128 in %lld ms (%lld bank "
                      "file(s) opened, %lld slice(s)",
                      &r, &mib, &ms, &bk, &sl) == 5 && r == c.rows && sl == c.slices && bk == c.banks && ms == c.pread_ms,
          "and the pass's line carries these figures: " + text.substr(0, 220));
    check(text.find("GGUF answered 2, refused no entry 1, archive 0, width 1, names 0, open 0, delta 0, crc 0") !=
              std::string::npos,
          "... in the one format the runner parses back: " + text.substr(0, 320));
    return fails;
}

// ------------------------------------------------------------------ every call's columns add up
//
// run/20261223-134504 is the bug this pins down. A promote restored 2,934 rows and its own line named 85 + 2,708 + 14
// + 1 of them: the GGUF column had been counting card slices (twice the rows), and a refusal was counted only by the
// call that first made it, so the 126 rows an earlier boundary had already refused belonged to no column at all. Both
// halves are fixed in fill_into(), and a row's two cards are asked back to back -- the same adjacency the one scratch
// line already assumes -- so a row is one row.
static int reasons_answer_twice() {
    Fixture f;
    load_fixture(f);
    std::string why;
    Ledger L;
    if (!open_ledger(L, why)) {
        std::printf("FAIL: the ledger would not open: %s\n", why.c_str());
        return fails + 1;
    }
    if (!describe(f.a, why)) {
        std::printf("FAIL: layer 47 refused its own geometry: %s\n", why.c_str());
        return fails + 1;
    }
    Geom h = geom47();
    h.layer = 16;
    if (!describe(h, why)) {
        std::printf("FAIL: layer 16 refused layer 47's geometry: %s\n", why.c_str());
        return fails + 1;
    }
    // five rows, each asked for both cards back to back: two the bank answers, one the ledger leaves to the original,
    // one cut at another width, one asleep on the platter
    const int rows[5][2] = {{47, 0}, {47, 1}, {47, 4}, {16, 96}, {47, 448}};
    auto batch = [&]() {
        for (const int (&r)[2] : rows) {
            std::vector<char> b0(f.a.seat(0), 0), b1(f.a.seat(0), 0);
            std::string w;
            l4bank::fill_card(r[0], r[1], 0, b0.data(), b0.size(), w);
            l4bank::fill_card(r[0], r[1], 1, b1.data(), b1.size(), w);
        }
    };
    const l4bank::Counts zero = l4bank::counts();
    batch();
    const l4bank::Counts one = l4bank::since(l4bank::snapshot(), zero);
    check(one.rows == 2 && one.slices == 4,
          "two rows out of the banks, four card slices: the line says " + std::to_string(one.rows) + " / " +
              std::to_string(one.slices));
    check(one.gguf == 3,
          "three rows went to the model's mapping, counted as rows and not as the two cards of each (" +
              std::to_string(one.gguf) + ")");
    check(one.no_entry == 1 && one.width == 1 && one.archive == 1 && one.name == 0 && one.crc == 0 && one.open == 0 &&
              one.delta == 0,
          "each refusal in the column that names it");
    const long long refused_one = one.no_entry + one.width + one.archive + one.name + one.crc + one.open + one.delta;
    check(one.rows + one.gguf == 5 && refused_one == one.gguf,
          "rows + the reason columns is the five rows this call looked at: " + std::to_string(one.rows) + " + " +
              std::to_string(one.gguf) + ", reasons " + std::to_string(refused_one));

    // the second call, which is what a promote is: all three refusals are memos now, and this call still has to say
    // what it fell back on and why
    const l4bank::Counts before2 = l4bank::snapshot();
    batch();
    const l4bank::Counts two = l4bank::since(l4bank::snapshot(), before2);
    check(two.rows == 2 && two.slices == 4, "the second call reads its rows again, and its line says so");
    check(two.gguf == 3,
          "a row an earlier call refused is still a row this call handed to the model's mapping (" +
              std::to_string(two.gguf) + ")");
    check(two.no_entry == 1 && two.width == 1 && two.archive == 1,
          "and this call can name why: the reason rides with the decision, which is what 126 restored rows could not");
    const long long refused_two = two.no_entry + two.width + two.archive + two.name + two.crc + two.open + two.delta;
    check(two.rows + two.gguf == 5 && refused_two == two.gguf,
          "the identity closes in the second call too: " + std::to_string(two.rows) + " + " +
              std::to_string(two.gguf) + ", reasons " + std::to_string(refused_two));
    return fails;
}

// ------------------------------------------------------------------ a run of rows is one advise, not one per row
//
// Step 4f's other half (src/l4_bank.hpp::advise_run, docs/step4_unified_bank_catalog_design.md 18).
// run/20261223-210851 paid 646 ms of posix_fadvise over 512 streamed rows -- 1.26 ms a row, asked from inside the
// prewarm's own fan-out -- which is the whole of that run's +4.5 s of prewarm, and the desk bench
// (logs/tmp/s4j_io_bench.txt) measures the read gain that bought at about the same size. A bank makes the fix free:
// its rows are contiguous in one file, so a run of them is one range and one syscall.
static int advise_runs_are_spans() {
    Fixture f;
    load_fixture(f);
    std::string why;
    Ledger L;
    if (!open_ledger(L, why)) {
        std::printf("FAIL: the ledger would not open: %s\n", why.c_str());
        return fails + 1;
    }
    if (!describe(f.a, why)) {
        std::printf("FAIL: layer 47 refused its own geometry: %s\n", why.c_str());
        return fails + 1;
    }

    // Which layers have a bank at all is a table question, answered once per layer with no open, no stat and no
    // count: 47 and 12 have one, a layer no asset names has none, and a pass that gets "none" does not spread.
    check(l4bank::layer_has_banks(47), "layer 47 has rows on a cut bank, and the note says so");
    check(l4bank::layer_has_banks(12), "layer 12 has a bank of its own, at another row width");
    check(!l4bank::layer_has_banks(20), "and a layer no asset names answers none: no threads for nothing");

    // Nothing has been decided yet, so nothing is promised, so nothing is read ahead -- the rule warm_row always
    // obeyed, and the reason a first pass costs exactly what it cost before Step 4f.
    const l4bank::RunAdvice before = l4bank::warm_run(47, 0, 8);
    check(before.calls == 0 && before.rows == 0 && before.bytes == 0,
          "no decision, no promise, no advise: " + std::to_string(before.calls) + " calls for " +
              std::to_string(before.rows) + " rows");

    // Decide the four rows this desk cut, the way the prompt path decides them.
    for (int e : f.rows47) {
        std::vector<char> buf(f.a.seat(0), 0);
        std::string w;
        if (!l4bank::fill_pf_row(47, e, 0, buf.data(), f.a.seat(0), w)) {
            std::printf("FAIL: layer 47 expert %d would not answer a slot: %s\n", e, w.c_str());
            ++fails;
        }
    }

    const l4bank::RunAdvice all4 = l4bank::warm_run(47, 0, 8);
    check(all4.rows == 4, "a run of eight, four of them promised, covers the four: " + std::to_string(all4.rows));
    check(all4.calls == 1, "and it costs ONE fadvise, not four: " + std::to_string(all4.calls) + " call(s)");
    check(all4.bytes == (long long) (4 * f.a.wide_bytes()),
          "the range is the four rows end to end: " + std::to_string(all4.bytes) + " against " +
              std::to_string(4 * f.a.wide_bytes()));

    const l4bank::RunAdvice mid2 = l4bank::warm_run(47, 1, 2);
    check(mid2.calls == 1 && mid2.rows == 2 && mid2.bytes == (long long) (2 * f.a.wide_bytes()),
          "a run inside the bank is one advise over its own two rows");

    const l4bank::RunAdvice hole = l4bank::warm_run(47, 3, 3);   // rows 3, 4, 5: only row 3 is cut
    check(hole.calls == 1 && hole.rows == 1 && hole.bytes == (long long) f.a.wide_bytes(),
          "a hole closes the span: the advise names row 3 and never runs past it (" + std::to_string(hole.rows) +
              " row(s), " + std::to_string(hole.bytes) + " bytes)");

    const l4bank::RunAdvice none = l4bank::warm_run(47, 4, 4);
    check(none.calls == 0 && none.rows == 0, "a run with nothing cut in it asks the drive for nothing at all");

    // A row the route gate refused is a file row: its pages belong to the model's mapping, and this header neither
    // warms them nor hands them back -- the same rule src/l2_banks.cu:1219's burst obeys.
    {
        std::vector<char> buf(f.a.seat(0), 0);
        std::string w;
        (void) l4bank::fill_pf_row(47, 448, 0, buf.data(), f.a.seat(0), w);
        check(!l4bank::pf_decided_bank(47, 448), "the archive row is refused and remembered as a file row");
        const l4bank::RunAdvice platter = l4bank::warm_run(47, 448, 1);
        const l4bank::RunAdvice platter_cool = l4bank::cool_run(47, 448, 1);
        check(platter.calls == 0 && platter.rows == 0 && platter_cool.calls == 0 && platter_cool.rows == 0,
              "and no advise, warm or cold, is spent on a row no bank will answer");
    }

    // The hand-back is the same shape pointed the other way, and it is the same one range.
    const l4bank::RunAdvice cool4 = l4bank::cool_run(47, 0, 8);
    check(cool4.calls == all4.calls && cool4.rows == all4.rows && cool4.bytes == all4.bytes,
          "handing the run back is one advise over the same bytes: " + std::to_string(cool4.calls) + " call(s) for " +
              std::to_string(cool4.rows) + " row(s)");

    // Neither of them writes in the ledger. The twelve columns are the record of bytes that moved; a read-ahead
    // nobody answered, and a hand-back, are not bytes.
    const l4bank::Counts quiet_before = l4bank::snapshot();
    for (int k = 0; k < 32; ++k) {
        (void) l4bank::warm_run(47, 0, 8);
        (void) l4bank::cool_run(47, 0, 8);
    }
    const l4bank::Counts quiet = l4bank::since(l4bank::snapshot(), quiet_before);
    check(quiet.rows == 0 && quiet.slices == 0 && quiet.bytes == 0 && quiet.gguf == 0 && quiet.banks == 0 &&
              quiet.pread_ms >= 0,
          "64 runs of read-ahead and hand-back moved not one figure in the ledger");
    return fails;
}

// ------------------------------------------------------------------ the window a prompt pass really fills
//
// Step 4f reads a window's bank rows on several threads at once (src/l2_pf.cu:2164). The ledger counts ROWS, and the
// door that used to serve the prompt path was a per-card door whose "is this a row's first ask" came from one global
// last-asked row -- true while one thread asked a row's two cards back to back, and wrong the moment a second thread
// asked about another row in between. That drift is what this case pins: with the row as the unit, six rows are six
// rows however the workers interleave, and `rows + gguf == streamed` stays a figure a Gate C can read back.
static int row_slices_are_one_ask() {
    Fixture f;
    load_fixture(f);
    std::string why;
    Ledger L;
    if (!open_ledger(L, why)) {
        std::printf("FAIL: the ledger would not open: %s\n", why.c_str());
        return fails + 1;
    }
    if (!describe(f.a, why)) {
        std::printf("FAIL: layer 47 refused its own geometry: %s\n", why.c_str());
        return fails + 1;
    }
    expert_fill::RowGeo rg[fnx::NCARD];
    for (int t = 0; t < fnx::NCARD; ++t) {
        if (!gguf_geo(f.a, f.sa, t, rg[t])) {
            std::printf("FAIL: card %d had no file geometry to compare against\n", t);
            ++fails;
            return fails;
        }
    }

    // six rows in window order: four the bank answers, one the ledger leaves to the original, one asleep on the
    // platter. Each row is fnx::NCARD pieces, back to back, exactly as src/l2_pf.cu:1899 builds them.
    const int kRows = 6;
    const int rows[kRows] = {0, 1, 2, 3, 4, 448};
    struct WP {
        int expert = 0, card = 0;
        std::size_t len = 0;
        std::vector<char> room;   // len bytes of slice, then a guard that must stay untouched
    };
    std::vector<WP> w;
    for (int r = 0; r < kRows; ++r)
        for (int t = 0; t < fnx::NCARD; ++t) {
            WP p;
            p.expert = rows[r];
            p.card = t;
            p.len = f.a.seat(t);
            p.room.assign(p.len + 128, 0x5c);
            w.push_back(std::move(p));
        }
    const int np = (int) w.size();
    const int ngroup = np / fnx::NCARD;
    std::vector<unsigned char> banked((size_t) np, 0), grouped((size_t) np, 0);
    std::vector<std::string> whys((size_t) np);

    // one group = one row = one ask, and four workers over six rows: the ranges fan_out gives a window, with one
    // worker's row asked while another is inside its own pread
    auto body = [&](int a, int b) {
        for (int gi = a; gi < b; ++gi) {
            const int k0 = gi * fnx::NCARD;
            int cards[fnx::NCARD];
            char* dsts[fnx::NCARD];
            std::size_t needs[fnx::NCARD];
            for (int t = 0; t < fnx::NCARD; ++t) {
                cards[t] = w[(size_t) (k0 + t)].card;
                dsts[t] = w[(size_t) (k0 + t)].room.data();
                needs[t] = w[(size_t) (k0 + t)].len;
                grouped[(size_t) (k0 + t)] = 1;
            }
            std::string wrow;
            if (l4bank::fill_pf_row_slices(f.a.layer, w[(size_t) k0].expert, cards, dsts, needs, fnx::NCARD, wrow)) {
                for (int t = 0; t < fnx::NCARD; ++t) banked[(size_t) (k0 + t)] = 1;
            } else {
                whys[(size_t) k0] = wrow;
            }
        }
    };
    const l4bank::Counts base = l4bank::counts();
    const int kThreads = 4;
    std::vector<std::thread> th;
    for (int h = 1; h < kThreads; ++h)
        th.push_back(std::thread([&, h]() {
            body((int) ((long long) ngroup * h / kThreads), (int) ((long long) ngroup * (h + 1) / kThreads));
        }));
    body(0, (int) ((long long) ngroup / kThreads));
    for (size_t h = 0; h < th.size(); ++h) th[h].join();

    // A refusal's sentence is this call's, and a second call that finds the memo says nothing: decide() keeps the
    // reason with the decision and bumps the column again (src/l4_bank.hpp:600-607), which is what 126 restored rows
    // could not do in run/20261223-125426. So the sentences below are read from the parallel pass, before the tidy
    // one-thread re-read replaces them with silence.
    const std::vector<std::string> first_whys = whys;

    // Which of these rows has a file road at all on this desk: the fixture's tensors hold kNexp experts, so expert
    // 448 -- a row the ledger names and the source never had -- is refused by the bank and has no byte here to
    // compare against, exactly as the platter row of reasons_answer_twice.
    const auto on_the_source = [](long long expert) { return expert < kNexp; };

    // the file road for everything the bank refused -- the same order the copy loop walks
    for (int k = 0; k < np; ++k) {
        if (banked[(size_t) k] || !on_the_source(w[(size_t) k].expert)) continue;
        if (!expert_fill::fill_row(rg[w[(size_t) k].card], w[(size_t) k].expert, w[(size_t) k].room.data())) {
            std::printf("FAIL: expert %d card %d had no file road after a refusal\n", w[(size_t) k].expert,
                        w[(size_t) k].card);
            ++fails;
        }
    }
    int wrong = 0;
    for (int k = 0; k < np; ++k) {
        if (!on_the_source(w[(size_t) k].expert)) continue;
        std::vector<char> ref(w[(size_t) k].len, 0);
        if (!expert_fill::fill_row(rg[w[(size_t) k].card], w[(size_t) k].expert, ref.data())) {
            std::printf("FAIL: expert %d card %d has no reference row\n", w[(size_t) k].expert, w[(size_t) k].card);
            ++wrong;
            continue;
        }
        if (std::memcmp(w[(size_t) k].room.data(), ref.data(), w[(size_t) k].len) != 0) ++wrong;
        for (std::size_t b = w[(size_t) k].len; b < w[(size_t) k].room.size(); ++b)
            if ((unsigned char) w[(size_t) k].room[b] != 0x5c) {
                ++wrong;
                break;
            }
    }
    check(wrong == 0, std::to_string(kThreads) + " workers over a window of " + std::to_string(kRows) +
                          " rows and " + std::to_string(np) + " slices: every byte the file road writes, and not one"
                                          " byte past a slice");

    check(banked[0] && banked[(size_t) (1 * fnx::NCARD)] && banked[(size_t) (2 * fnx::NCARD)] &&
              banked[(size_t) (3 * fnx::NCARD)],
          "the four cut rows answered from the banks, both cards of each");
    check(!banked[(size_t) (4 * fnx::NCARD)] && !banked[(size_t) (5 * fnx::NCARD)],
          "the row the ledger leaves, and the row on the platter, did not");

    const l4bank::Counts c = l4bank::since(l4bank::snapshot(), base);
    check(c.rows == 4 && c.slices == 4 * fnx::NCARD,
          "four rows, " + std::to_string(4 * fnx::NCARD) + " slices: the ledger counts the window's rows, not the"
                                                          " threads that read them (" +
              std::to_string(c.rows) + " / " + std::to_string(c.slices) + ")");
    check(c.gguf == 2 && c.no_entry == 1 && c.archive == 1 && c.width == 0 && c.name == 0 && c.crc == 0 &&
              c.open == 0 && c.delta == 0,
          "two fallbacks, each in the column that names why: gguf " + std::to_string(c.gguf) + ", no entry " +
              std::to_string(c.no_entry) + ", archive " + std::to_string(c.archive));
    check(c.rows + c.gguf == kRows,
          "rows + gguf is the six rows this window looked at: " + std::to_string(c.rows) + " + " +
              std::to_string(c.gguf));
    const long long refused = c.no_entry + c.width + c.archive + c.name + c.crc + c.open + c.delta;
    check(refused == c.gguf, "and every fallback names a reason: " + std::to_string(refused));

    // the same window read by one thread: the figures are identical, which is what "counted on rows" means
    const l4bank::Counts before2 = l4bank::snapshot();
    body(0, ngroup);
    const l4bank::Counts again = l4bank::since(l4bank::snapshot(), before2);
    check(again.rows == c.rows && again.slices == c.slices && again.gguf == c.gguf && again.no_entry == c.no_entry &&
              again.archive == c.archive,
          "the same window on one thread counts exactly what " + std::to_string(kThreads) + " counted: " +
              std::to_string(again.rows) + " / " + std::to_string(again.slices) + " / " + std::to_string(again.gguf));

    // a refusal's sentence rides with the row's first piece, and the pass reports the first one in piece order -- the
    // order the copy loop walks, so which thread got there first is not a fact anyone can print
    int first_why = -1;
    for (int k = 0; k < np; ++k)
        if (!first_whys[(size_t) k].empty()) {
            first_why = k;
            break;
        }
    check(first_why == 4 * fnx::NCARD,
          "the first sentence in the window belongs to the first refused row, in piece order: piece " +
              std::to_string(first_why) + " of " + std::to_string(4 * fnx::NCARD));
    check(first_why >= 0 && first_whys[(size_t) first_why].find("leaves this row") != std::string::npos,
          "and it says the ledger leaves the row to the model's own file: " +
              (first_why >= 0 ? first_whys[(size_t) first_why] : std::string("(none)")));

    // and the read-ahead the window's rows have now earned is still one advise for the run, both ways
    const l4bank::RunAdvice adv = l4bank::warm_run(47, 0, 5);
    check(adv.calls == 1 && adv.rows == 4,
          "the window's four promised rows are one read-ahead: " + std::to_string(adv.calls) + " call(s) for " +
              std::to_string(adv.rows) + " row(s)");

    // and a memoized refusal still speaks the ledger's counters, if not the sentence: the second pass above counted
    // the same three fallbacks in the same three columns, which is the half of this a Gate C reads back.
    check(again.no_entry == c.no_entry && again.archive == c.archive,
          "a re-read names its fallbacks again, in the columns that say why");
    return fails;
}

// ------------------------------------------------------------------ one door is enough, and no door is nothing
static int row_slices_one_door_is_enough() {
    Fixture f;
    load_fixture(f);
    std::string why;
    Ledger L;
    if (!open_ledger(L, why)) {
        std::printf("FAIL: the ledger would not open: %s\n", why.c_str());
        return fails + 1;
    }
    if (!describe(f.a, why)) {
        std::printf("FAIL: layer 47 refused its own geometry: %s\n", why.c_str());
        return fails + 1;
    }
    check(!l4bank::on() && l4bank::pf_on(), "Run 11b's combination: the arena's door shut, the prompt's door open");
    check(l4bank::layer_has_banks(47), "and one open door is enough to answer which layers have banks");

    std::vector<char> d0(f.a.seat(0), 0), d1(f.a.seat(1), 0);
    int cards[fnx::NCARD];
    char* dsts[fnx::NCARD];
    std::size_t needs[fnx::NCARD];
    for (int t = 0; t < fnx::NCARD; ++t) {
        cards[t] = t;
        dsts[t] = t == 0 ? d0.data() : d1.data();
        needs[t] = f.a.seat(t);
    }
    const l4bank::Counts base = l4bank::counts();
    std::string w;
    check(l4bank::fill_pf_row_slices(47, 0, cards, dsts, needs, fnx::NCARD, w),
          "the prompt's own door reads a row and both of its slices: " + w);
    const l4bank::Counts c = l4bank::since(l4bank::snapshot(), base);
    check(c.rows == 1 && c.slices == fnx::NCARD && c.banks >= 1 && c.gguf == 0 && c.no_entry == 0,
          "one row, " + std::to_string(c.slices) + " slices, and no fallback said");
    const l4bank::RunAdvice adv = l4bank::warm_run(47, 0, 1);
    check(adv.calls == 1 && adv.rows == 1, "and the row that door read is warmed by one advise");

    // the arena's own door stays shut behind its own knob: it asks nothing and counts nothing
    const l4bank::Counts before2 = l4bank::snapshot();
    std::string w2;
    check(!l4bank::fill_card(47, 1, 0, d0.data(), d0.size(), w2), "the arena's shut door asks nothing of a bank");
    const l4bank::Counts shut = l4bank::since(l4bank::snapshot(), before2);
    check(shut.rows == 0 && shut.slices == 0 && shut.gguf == 0 && shut.banks == 0,
          "... and writes no figure while doing it");
    return fails;
}

static int row_slices_off_is_nothing() {
    Fixture f;
    load_fixture(f);
    Ledger L;
    std::string lw;
    (void) L.open(kNL, kNEXP, "", lw);   // a table on the knob, and both bank doors shut
    l4bank::arm(&L);                     // arm() itself hands nothing over with the doors shut

    std::vector<char> d0(f.a.seat(0), 0), d1(f.a.seat(1), 0);
    int cards[fnx::NCARD];
    char* dsts[fnx::NCARD];
    std::size_t needs[fnx::NCARD];
    for (int t = 0; t < fnx::NCARD; ++t) {
        cards[t] = t;
        dsts[t] = t == 0 ? d0.data() : d1.data();
        needs[t] = f.a.seat(t);
    }
    check(!l4bank::layer_has_banks(47), "no door open: not one row of any layer is claimed for a bank");
    const l4bank::RunAdvice adv = l4bank::warm_run(47, 0, 8);
    const l4bank::RunAdvice cool = l4bank::cool_run(47, 0, 8);
    check(adv.calls == 0 && adv.rows == 0 && cool.calls == 0 && cool.rows == 0,
          "and neither the read-ahead nor the hand-back reaches for an fd");
    std::string w;
    check(!l4bank::fill_pf_row_slices(47, 0, cards, dsts, needs, fnx::NCARD, w),
          "the row door answers false on its first line, table or no table");
    const l4bank::Counts c = l4bank::counts();
    check(c.rows == 0 && c.bytes == 0 && c.slices == 0 && c.banks == 0 && c.gguf == 0 && c.no_entry == 0 &&
              c.archive == 0 && c.width == 0 && c.name == 0 && c.open == 0 && c.delta == 0 && c.crc == 0,
          "and the twelve columns, the leases and the scratch stay exactly as they were");
    return fails;
}

struct Case {
    const char* name;
    Scenario fn;
    const char* fill;   // FNX_L4_BANK_FILL
    const char* catalog;   // FNX_L4_CATALOG
    const char* pf = "";   // FNX_L4_PF_BANK (Step 4c)
};

static int run_case(const Case& cse) {
    std::fflush(stdout);   // a child inherits the parent's buffer, and prints it a second time at its exit otherwise
    pid_t kid = fork();
    if (kid < 0) {
        std::printf("FAIL: cannot fork %s\n", cse.name);
        return 1;
    }
    if (kid == 0) {
        if (cse.fill && *cse.fill)
            setenv("FNX_L4_BANK_FILL", cse.fill, 1);
        else
            unsetenv("FNX_L4_BANK_FILL");
        if (cse.catalog && *cse.catalog)
            setenv("FNX_L4_CATALOG", cse.catalog, 1);
        else
            unsetenv("FNX_L4_CATALOG");
        if (cse.pf && *cse.pf)
            setenv("FNX_L4_PF_BANK", cse.pf, 1);
        else
            unsetenv("FNX_L4_PF_BANK");
        const int rc = cse.fn();
        std::fflush(stdout);
        _exit(rc > 255 ? 255 : rc);
    }
    int st = 0;
    if (::waitpid(kid, &st, 0) < 0 || !WIFEXITED(st)) {
        std::printf("FAIL: %s did not answer\n", cse.name);
        return 1;
    }
    const int bad = WEXITSTATUS(st);
    std::printf("%-24s %s\n", cse.name, bad == 0 ? "ok" : ("FAILED (" + std::to_string(bad) + ")").c_str());
    return bad;
}

int main() {
    if (!build_files()) return 1;
    Fixture f;
    load_fixture(f);
    std::printf("l4_bank_fill_test: %s (%d x %d rows, 128 MiB banks, two layer widths)\n", f.manifest.c_str(), kNL,
                kNEXP);

    int bad = 0;
    const std::string cat = f.manifest;
    const Case cases[] = {
        {"off_is_nothing", off_is_nothing, "", cat.c_str()},
        {"no_table_is_nothing", no_table_is_nothing, "1", "", "1"},
        {"road_parity", road_parity, "1", cat.c_str()},
        {"refusals", refusals, "1", cat.c_str()},
        {"geometry_refusals", geometry_refusals, "1", cat.c_str()},
        {"pricing_asks_quietly", pricing_asks_quietly, "1", cat.c_str()},
        {"promote_says_its_own_line", promote_says_its_own_line, "1", cat.c_str()},
        {"slice_shape_rule", slice_shape_rule, "", ""},
        {"reasons_answer_twice", reasons_answer_twice, "1", cat.c_str(), "1"},
        {"prefill_parity", prefill_parity, "1", cat.c_str(), "1"},
        {"pf_two_doors", pf_two_doors, "", cat.c_str(), "1"},
        {"pf_off_is_nothing", pf_off_is_nothing, "", cat.c_str(), ""},
        {"pf_piece_names_its_card", pf_piece_names_its_card, "", cat.c_str(), "1"},
        {"arm_one_door", arm_takes_the_table_for_one_door, "", cat.c_str(), "1"},
        {"arm_off_is_nothing", arm_off_keeps_the_table_to_itself, "", cat.c_str(), ""},
        {"parallel_fills", parallel_fills, "1", cat.c_str(), "1"},
        {"advise_runs", advise_runs_are_spans, "1", cat.c_str(), "1"},
        {"row_slices_one_ask", row_slices_are_one_ask, "1", cat.c_str(), "1"},
        {"row_slices_one_door", row_slices_one_door_is_enough, "", cat.c_str(), "1"},
        {"row_slices_off", row_slices_off_is_nothing, "", cat.c_str(), ""},
    };
    for (const Case& cse : cases) bad += run_case(cse);

    std::printf("%s: %d failure(s)\n", bad == 0 ? "l4_bank_fill_test ok" : "l4_bank_fill_test FAILED", bad);
    return bad == 0 ? 0 : 1;
}
