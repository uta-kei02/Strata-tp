//  Step 5a: a seat table that can be swapped while the rows are being read
//  (docs/step5_dynamic_catalog_staging_design.md 3, 5.1).
//
//  Ten questions, each answered in its own child process -- the knobs are pointers read once per process
//  (l4_catalog.hpp's own fatbin discipline, step1 design 5), so a case that wants FNX_L4_CATALOG_RELOAD=1 has to set
//  it before the first question is asked, and a case that wants it off cannot run in the same process as one that
//  turned it on.
//
//    1. off is nothing at all: no generation slot, no thread, no line printed, and the fill answers exactly as it
//       did before this header existed -- measured as bytes and as a thread count, not as a comment.
//    2. a reload adopts: a second bank joins, its rows answer out of it, the rows that were already answering come
//       back byte for byte through the *carried* lease, and the memo is reset to the whole table.
//    3. a broken ledger is refused whole: the generation in front of the engine is not touched, and the next fill
//       reads the same bytes it read before the attempt.
//    4. a list change without FNX_L4_CATALOG_RELOAD_ALLOW_LIST is refused in its own words, and the switch lets it
//       through in another child.
//    5. leases are carried, not re-opened: a reload of the same ledgers opens no file and closes no descriptor.
//    6. with a TTL of 0 a lease the new table does not want hands its descriptor straight back, and a later reload
//       that wants it again opens it once.
//    7. with a TTL the lease waits: nothing is closed while the wait runs, and one sweep after it closes exactly one.
//    8. eight threads read rows while the main thread reloads between two manifests, so a lease is retired under a
//       fill and a generation is retired under a decision. Every byte still matches the reference, the twelve
//       columns still add up, and the only refusal allowed is the one that says "this lease is on its way out".
//    9. a platter asset stays a platter across a generation change: a bank moved to the archive tier is refused by
//       both hot routes in the new generation too, and the refusal is counted, not silent.
//
//  Byte-for-byte parity between the bank road and the GGUF road is src/l4_bank_fill_test.cpp's job and is not
//  repeated here; what this file insists on is that a *reload* cannot change the answer, and that swapping a table
//  mid-read cannot free anything underneath a reader.
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <string>
#include <thread>
#include <vector>

#include <dirent.h>
#include <fcntl.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

#include "../src/bank128.hpp"
#include "../src/l4_bank.hpp"
#include "../src/l4_catalog.hpp"
#include "../src/l4_reload.hpp"
#include "../src/tier_catalog.hpp"
#include "../src/l2_bank_class.hpp"

namespace book = fnx::bank128;
namespace bankcls = fnx::l2::bankcls;
namespace tier = fnx::tier;
namespace l4bank = fnx::l4bank;
namespace l4cat = fnx::l4cat;
namespace l4reload = fnx::l4reload;

static int fails = 0;
static void check(bool ok, const std::string& m) {
    if (ok) return;
    ++fails;
    // The child ends with _exit(), so stdout's buffer never drains: the complaint goes to the captured stderr.
    std::fprintf(stderr, "  FAIL: %s\n", m.c_str());
}

static const int kNL = 48;              // the shape this split's engine is built with (model.hpp)
static const int kNEXP = 512;
static const std::size_t kBankBytes = 134217728;   // 128 MiB: one bank, and nothing else
static const int kNexp = 8;                        // experts this desk cuts; the ledger is sparse on purpose
static const int kLayer = 47;                      // the layer whose banks this fixture cuts
static const long long kBase = (long long) kLayer * kNEXP;

// ------------------------------------------------------------------ one layer, said the way the fill says it
struct Geom {
    int layer = kLayer;
    int ffn = 1024, cut = 512;
    std::size_t gu_row = 128;
    long long dn_out = 64;
    std::size_t dn_type = 32;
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

static void fill_src(Src& s) {
    const Geom g;
    s.gu_mat = g.gu_mat();
    s.dn_row = g.dn_row_bytes();
    s.dn_mat = (std::size_t) g.dn_out * s.dn_row;
    s.gate.assign((std::size_t) kNexp * s.gu_mat, 0);
    s.up.assign((std::size_t) kNexp * s.gu_mat, 0);
    s.down.assign((std::size_t) kNexp * s.dn_mat, 0);
    for (int e = 0; e < kNexp; ++e) {
        for (std::size_t k = 0; k < s.gu_mat; ++k) {
            s.gate[(std::size_t) e * s.gu_mat + k] =
                byte_of((unsigned long long) (kLayer * 17 + 1) * 1000003ULL + (unsigned long long) e * 7919ULL + k);
            s.up[(std::size_t) e * s.gu_mat + k] =
                byte_of((unsigned long long) (kLayer * 23 + 2) * 1000003ULL + (unsigned long long) e * 7919ULL + k);
        }
        for (std::size_t k = 0; k < s.dn_mat; ++k)
            s.down[(std::size_t) e * s.dn_mat + k] =
                byte_of((unsigned long long) (kLayer * 31 + 3) * 1000003ULL + (unsigned long long) e * 104729ULL + k);
    }
}

static std::vector<unsigned char> wide_row(const Src& s, int e) {
    const Geom g;
    std::vector<unsigned char> out(g.wide_bytes(), 0);
    unsigned char* at = out.data();
    std::memcpy(at, s.gate.data() + (std::size_t) e * s.gu_mat, s.gu_mat);
    at += s.gu_mat;
    std::memcpy(at, s.up.data() + (std::size_t) e * s.gu_mat, s.gu_mat);
    at += s.gu_mat;
    std::memcpy(at, s.down.data() + (std::size_t) e * s.dn_mat, s.dn_mat);
    return out;
}

// ------------------------------------------------------------------ files
static bool mkdir_p(const std::string& path) {
    return ::mkdir(path.c_str(), 0755) == 0 || errno == EEXIST;
}

static std::string scratch() {
    static std::string dir;
    if (dir.empty()) {
        const char* t = std::getenv("TMPDIR");
        char leaf[128];
        std::snprintf(leaf, sizeof(leaf), "l4reload_%ld", (long) ::getpid());
        dir = std::string(t && *t ? t : "/tmp") + "/" + leaf;
        mkdir_p(dir);
    }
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
    const bool ok = ::pwrite(fd, p, n, (off_t) off) == (ssize_t) n;
    ::close(fd);
    return ok;
}

static bool stat_as(const std::string& path, unsigned long long& size, long long& mtime_ns) {
    struct stat st;
    if (::stat(path.c_str(), &st) != 0) return false;
    size = (unsigned long long) st.st_size;
    mtime_ns = (long long) st.st_mtim.tv_sec * 1000000000LL + st.st_mtim.tv_nsec;
    return true;
}

static bool slurp(const std::string& path, std::string& out) {
    const int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) return false;
    out.clear();
    char buf[4096];
    ssize_t n = 0;
    while ((n = ::read(fd, buf, sizeof(buf))) > 0) out.append(buf, (size_t) n);
    ::close(fd);
    return n >= 0;
}

static int count_dir(const char* path) {
    int n = 0;
    DIR* d = opendir(path);
    if (!d) return -1;
    while (dirent* e = readdir(d)) {
        if (std::strcmp(e->d_name, ".") == 0 || std::strcmp(e->d_name, "..") == 0) continue;
        ++n;
    }
    closedir(d);
    return n;
}

static int fd_count() { return count_dir("/proc/self/fd"); }
static int task_count() { return count_dir("/proc/self/task"); }

// Cut a bank: the payload end to end at the offsets its index names, and the index beside it. Sparse out to 128 MiB,
// because a bank is 128 MiB and a Reader refuses anything else.
struct Cut {
    long long row_id = 0;
    std::vector<unsigned char> bytes;
};

static bool cut_bank(const std::string& path, const std::string& model_id, const std::string& tier_hint,
                     const std::vector<Cut>& rows, std::string& err) {
    if (!put_sparse(path, kBankBytes)) {
        err = "cannot make " + path;
        return false;
    }
    book::Idx ix;
    ix.payload_class = (unsigned char) bankcls::ColdStream;
    ix.tag = book::TagGgufRow;
    ix.family = "qwen";
    ix.model_id = model_id;
    ix.bank_index = 0;
    ix.tier_hint = tier_hint;
    ix.source.file_format = "gguf";
    ix.source.path_knob = "${L4R_SRC}";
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
        r.dtype = "iq4_xs";
        r.quant = "iq4_nl";
        r.crc64 = book::crc64_xz(c.bytes.data(), c.bytes.size());
        ix.rows.push_back(r);
        at += r.bytes;
    }
    ix.payload_crc64 = 0x0123456789abcdefULL;
    return book::write_idx(book::idx_path(path), ix, err);
}

static tier::Asset bank_asset(const std::string& leaf, const std::string& where, long long row_base) {
    tier::Asset a;
    a.path_knob = "${L4R_" + where + "}/" + leaf;
    a.idx_knob = a.path_knob + book::IDX_SUFFIX;
    a.tier_hint = where;
    a.payload_class = (unsigned char) bankcls::ColdStream;
    a.format_tag = "GGUF_ROW";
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

static bool write_ledger(const std::string& path, const std::string& model_id,
                         const std::vector<tier::Asset>& assets, std::string& err) {
    tier::Manifest m;
    m.model_id = model_id;
    m.family = "qwen";
    m.quant = "iq4_xs";
    m.arch_note = "the Step 5a desk fixture: banks that join while the engine is answering tokens";
    m.nvme_knob = "${L4R_nvme}";
    m.hdd_knob = "${L4R_hdd}";
    m.assets = assets;
    m.split.bank_bytes = kBankBytes;
    m.split.rows_per_bank_max = 10;
    m.split.generated_at = "1700000000";
    m.split.tool_version = "l4_catalog_reload_test-1";
    return tier::write_manifest(path, m, err);
}

// ------------------------------------------------------------------ the tree, built inside each child
struct Tree {
    std::string root, nvme, hdd, only_a, a_and_b, swapped, broken, model_id = "reload-desk-1";
};

static void make_dirs(Tree& t) {
    t.root = scratch();
    t.nvme = t.root + "/nvme";
    t.hdd = t.root + "/hdd";
    mkdir_p(t.nvme);
    mkdir_p(t.hdd);
    t.only_a = t.root + "/only_a.manifest";
    t.a_and_b = t.root + "/a_and_b.manifest";
    t.swapped = t.root + "/swapped.manifest";
    t.broken = t.root + "/broken.manifest";
    ::setenv("L4R_nvme", t.nvme.c_str(), 1);
    ::setenv("L4R_hdd", t.hdd.c_str(), 1);
    ::setenv("L4R_SRC", t.nvme.c_str(), 1);
}

// bank A answers experts 0..2, bank B answers 3..4. `rows` are the experts each bank holds.
static bool build_banks(Tree& t, const Src& s, std::string& err) {
    std::vector<Cut> a, b;
    for (int e = 0; e <= 2; ++e) a.push_back(Cut{e, wide_row(s, e)});
    for (int e = 3; e <= 4; ++e) b.push_back(Cut{e, wide_row(s, e)});
    // The payload has to sit where its asset's path knob resolves to (${L4R_nvme}/<leaf>, line 258): a bank written
    // to the tree root is a file the ledger cannot name, and every case below would read it as a payload missing.
    if (!cut_bank(t.nvme + "/bank_a.bank128", t.model_id, "nvme", a, err)) return false;
    if (!cut_bank(t.nvme + "/bank_b.bank128", t.model_id, "nvme", b, err)) return false;
    return true;
}

static bool build_ledgers(Tree& t, std::string& err) {
    const tier::Asset A = bank_asset("bank_a.bank128", "nvme", kBase);
    const tier::Asset B = bank_asset("bank_b.bank128", "nvme", kBase);
    if (!write_ledger(t.only_a, t.model_id, {A}, err)) return false;
    if (!write_ledger(t.a_and_b, t.model_id, {A, B}, err)) return false;
    if (!write_ledger(t.swapped, t.model_id, {B}, err)) return false;
    std::string body;
    if (!slurp(t.a_and_b, body)) {
        err = "cannot read back " + t.a_and_b;
        return false;
    }
    body.erase(body.begin() + (long) (body.size() / 2));   // cut the JSON in half: a manifest that will not parse
    FILE* f = std::fopen(t.broken.c_str(), "wb");
    if (!f) {
        err = "cannot write " + t.broken;
        return false;
    }
    std::fwrite(body.data(), 1, body.size(), f);
    std::fclose(f);
    return true;
}

// ------------------------------------------------------------------ the fill, asked the way the arena asks it
static bool describe_layer(std::string& why) {
    const Geom g;
    l4bank::CardSlice cs[2];
    for (int card = 0; card < 2; ++card) {
        cs[card].ff0 = card == 0 ? 0 : g.cut;
        cs[card].ff1 = card == 0 ? g.cut : g.ffn;
        cs[card].gu_row_bytes = g.gu_row;
        cs[card].gu_n_in = (std::size_t) g.ffn;
        cs[card].dn_n_out = (std::size_t) g.dn_out;
        cs[card].dn_type_bytes = g.dn_type;
        cs[card].gu_stride = g.gu_stride(card);
        cs[card].dn_stride = g.dn_stride(card);
    }
    return l4bank::layer_setup(kLayer, cs, 2, g.arena(), g.gu_name, g.dn_name, why);
}

// Fill one expert's whole row, both cards, through the prompt path's row door (the one that is safe to call from
// several threads at once, because a row asked as a row counts as one row whatever interleaves).
static bool fill_row(int expert, std::vector<unsigned char>& out, std::string& why) {
    const Geom g;
    out.assign(g.seat(0) + g.seat(1), 0);
    const int cards[2] = {0, 1};
    char* dsts[2] = {(char*) out.data(), (char*) out.data() + g.seat(0)};
    const std::size_t needs[2] = {g.seat(0), g.seat(1)};
    return l4bank::fill_pf_row_slices(kLayer, expert, cards, dsts, needs, 2, why);
}

// The bytes one expert's row must come back as, from the wide payload this fixture cut.
static std::vector<unsigned char> expected_row(const Src& s, int e) {
    const Geom g;
    const std::vector<unsigned char> wide = wide_row(s, e);
    std::vector<unsigned char> out(g.seat(0) + g.seat(1), 0);
    // card t's slice: gate rows [ff0,ff1) then up rows [ff0,ff1), then the down rows at their block offsets
    for (int card = 0; card < 2; ++card) {
        const std::size_t ff0 = card == 0 ? 0 : (std::size_t) g.cut;
        const std::size_t half = g.ff(card) * g.gu_row;
        unsigned char* dst = out.data() + (card == 0 ? 0 : g.seat(0));
        std::memcpy(dst, wide.data() + ff0 * g.gu_row, half);
        std::memcpy(dst + half, wide.data() + g.gu_bytes() / 2 + ff0 * g.gu_row, half);
        const std::size_t rb_dn = (g.ff(card) / 32) * g.dn_type;
        const std::size_t blk = (ff0 / 32) * g.dn_type;
        const unsigned char* src = wide.data() + g.gu_bytes() + blk;
        unsigned char* o2 = dst + g.gu_stride(card);
        for (long long j = 0; j < g.dn_out; ++j) std::memcpy(o2 + (std::size_t) j * rb_dn, src + (std::size_t) j * g.dn_row_bytes(), rb_dn);
    }
    return out;
}

// ------------------------------------------------------------------ cases
static bool boot(const std::string& manifest, std::string& why) {
    l4cat::Ledger& L = *(new l4cat::Ledger());   // the desk's own table; the generation machinery owns the next ones
    if (!L.opened() && !L.open(kNL, kNEXP, "", why)) return false;
    if (manifest.empty()) {   // the case handed us the list it setenv'd: an empty one is a broken fixture, not a run
        why = "the fixture booted a table from an empty ledger list";
        return false;
    }
    l4bank::arm(&L);
    return true;
}

// 1 -- off is nothing at all.
static int case_off_is_nothing() {
    ::unsetenv("FNX_L4_CATALOG_RELOAD");
    Tree t;
    make_dirs(t);
    Src s;
    fill_src(s);
    std::string err, why;
    if (!build_banks(t, s, err) || !build_ledgers(t, err)) {
        check(false, "fixture: " + err);
        return fails;
    }
    ::setenv("FNX_L4_CATALOG", t.only_a.c_str(), 1);
    ::setenv("FNX_L4_BANK_FILL", "1", 1);
    ::setenv("FNX_L4_PF_BANK", "1", 1);
    const int tasks_before = task_count();
    if (!boot(t.only_a, why)) {
        check(false, "boot: " + why);
        return fails;
    }
    check(describe_layer(why), "layer 47 was not describable: " + why);
    std::vector<unsigned char> got;
    check(fill_row(0, got, why), "row 0 did not answer from the bank");
    check(got == expected_row(s, 0), "row 0's bytes are not the row that was cut");
    check(l4cat::current_slot().load() == nullptr, "the generation slot moved with the reload door shut");
    const l4reload::Report r = l4reload::run(t.a_and_b.c_str());
    check(!r.attempted && !r.ok, "a reload attempted with FNX_L4_CATALOG_RELOAD off");
    check(l4cat::current_slot().load() == nullptr, "a shut door still published a generation");
    check(!l4bank::watchdog_live(), "the watchdog started with the reload door shut");
    check(task_count() == tasks_before,
          "the thread count moved with the reload door shut (" + std::to_string(tasks_before) + " -> " +
              std::to_string(task_count()) + ")");
    check(fill_row(0, got, why) && got == expected_row(s, 0), "the refused reload moved the answer");
    return fails;
}

// 2 -- a reload adopts the second bank.
static int case_reload_adopts() {
    ::setenv("FNX_L4_CATALOG_RELOAD", "1", 1);
    // A knob is a pointer read once per process (l4_catalog.hpp), so the list switch is open from the start here;
    // case 4 is the child that answers what happens with the switch shut.
    ::setenv("FNX_L4_CATALOG_RELOAD_ALLOW_LIST", "1", 1);
    Tree t;
    make_dirs(t);
    Src s;
    fill_src(s);
    std::string err, why;
    if (!build_banks(t, s, err) || !build_ledgers(t, err)) {
        check(false, "fixture: " + err);
        return fails;
    }
    ::setenv("FNX_L4_CATALOG", t.only_a.c_str(), 1);
    ::setenv("FNX_L4_BANK_FILL", "1", 1);
    ::setenv("FNX_L4_PF_BANK", "1", 1);
    if (!boot(t.only_a, why)) {
        check(false, "boot: " + why);
        return fails;
    }
    check(describe_layer(why), "layer 47 was not describable: " + why);
    std::vector<unsigned char> got;
    for (int e = 0; e <= 2; ++e)
        check(fill_row(e, got, why) && got == expected_row(s, e), "row " + std::to_string(e) + " did not answer");
    check(l4bank::counts().rows == 3, "three rows did not land in the ledger (rows=" +
                                          std::to_string(l4bank::counts().rows) + ")");

    const l4reload::Report r = l4reload::run(nullptr);   // the boot list, re-read
    check(r.attempted && r.ok, "the reload was refused: " + r.why);
    check(r.gen == 1 && r.from_gen == 0, "the generation went " + std::to_string(r.from_gen) + " -> " + std::to_string(r.gen));
    check(r.rows_bank == 3, "the boot list answers " + std::to_string(r.rows_bank) + " rows, and 3 were expected");
    check(r.prev_rows_bank == 3, "the line does not say what the table before answered (" +
                                     std::to_string(r.prev_rows_bank) + ")");
    check(r.carried == 1 && r.opened == 0 && r.retired == 0,
          "the same ledgers re-read carried " + std::to_string(r.carried) + ", opened " + std::to_string(r.opened) +
              ", retired " + std::to_string(r.retired));
    check(r.deferred == 0, "a table whose every bank is open still reported one waiting to open (deferred=" +
                               std::to_string(r.deferred) + ")");
    check(r.memo_reset == kNL * kNEXP, "the memo reset " + std::to_string(r.memo_reset) + " rows of " +
                                           std::to_string(kNL * kNEXP));
    for (int e = 0; e <= 2; ++e)
        check(fill_row(e, got, why) && got == expected_row(s, e),
              "row " + std::to_string(e) + " changed across a reload that changed nothing");

    // Now let a second bank join, through the switch (a different list of ledgers).
    const l4reload::Report g = l4reload::run(t.a_and_b.c_str());
    check(g.ok, "the reload that adds a bank was refused: " + g.why);
    check(g.rows_bank == 5, "the new table answers " + std::to_string(g.rows_bank) + " rows, and 5 were expected");
    check(g.carried == 1, "bank A was not carried into the generation that still names it (carried=" +
                              std::to_string(g.carried) + ")");
    // The bank that just joined stays shut: boot opens lazily and so does a reload, or a run that adopts twelve
    // manifests pays for twelve descriptors and twelve row tables before a row has asked for one.
    check(g.opened == 0, "the reload opened a bank it did not need yet (opened=" +
                             std::to_string(g.opened) + ")");
    check(g.deferred == 1, "bank B was not counted as waiting to open (deferred=" +
                               std::to_string(g.deferred) + ")");
    for (int e = 3; e <= 4; ++e)
        check(fill_row(e, got, why) && got == expected_row(s, e),
              "row " + std::to_string(e) + " did not answer from the bank that just joined");
    for (int e = 0; e <= 2; ++e)
        check(fill_row(e, got, why) && got == expected_row(s, e),
              "row " + std::to_string(e) + " changed across a reload that added a different bank");
    const l4bank::Counts& c = l4bank::counts();
    check(c.crc == 0 && c.width == 0 && c.name == 0 && c.archive == 0 && c.delta == 0,
          "a hard refusal moved while banks were being adopted");
    return fails;
}

// 3 -- a broken ledger is refused whole, and the table in front of the engine does not move.
static int case_broken_ledger() {
    ::setenv("FNX_L4_CATALOG_RELOAD", "1", 1);
    ::setenv("FNX_L4_CATALOG_RELOAD_ALLOW_LIST", "1", 1);
    Tree t;
    make_dirs(t);
    Src s;
    fill_src(s);
    std::string err, why;
    if (!build_banks(t, s, err) || !build_ledgers(t, err)) {
        check(false, "fixture: " + err);
        return fails;
    }
    ::setenv("FNX_L4_CATALOG", t.a_and_b.c_str(), 1);
    ::setenv("FNX_L4_BANK_FILL", "1", 1);
    ::setenv("FNX_L4_PF_BANK", "1", 1);
    if (!boot(t.a_and_b, why)) {
        check(false, "boot: " + why);
        return fails;
    }
    check(describe_layer(why), "layer 47 was not describable: " + why);
    std::vector<unsigned char> got;
    check(fill_row(4, got, why) && got == expected_row(s, 4), "row 4 did not answer before the attempt");
    const l4cat::Snapshot* tried_from = l4cat::current_slot().load();
    const l4reload::Report r = l4reload::run(t.broken.c_str());
    check(r.attempted && !r.ok, "a manifest that will not parse was adopted");
    check(r.refused_ledgers == 1, "the refusal is not counted in the ledger column (" +
                                      std::to_string(r.refused_ledgers) + ")");
    check(r.why.find("ledger") != std::string::npos, "the refusal does not name the ledger: " + r.why);
    // The boot table is generation 0 and owns no slot pointer until the first reload publishes one, so what a
    // refusal must not move is the pointer that was in front of the engine, whatever that pointer was.
    check(l4cat::current_slot().load() == tried_from, "a refused reload moved the generation");
    check(fill_row(4, got, why) && got == expected_row(s, 4), "the refused reload moved the answer");
    const l4reload::Report g = l4reload::run(t.a_and_b.c_str());
    check(g.ok && g.gen == 1, "the same manifest, made whole again, was refused: " + g.why);
    check(fill_row(4, got, why) && got == expected_row(s, 4), "a good reload moved the answer");
    return fails;
}

// 4 -- a list change needs the switch.
static int case_list_switch() {
    ::setenv("FNX_L4_CATALOG_RELOAD", "1", 1);
    ::unsetenv("FNX_L4_CATALOG_RELOAD_ALLOW_LIST");
    Tree t;
    make_dirs(t);
    Src s;
    fill_src(s);
    std::string err, why;
    if (!build_banks(t, s, err) || !build_ledgers(t, err)) {
        check(false, "fixture: " + err);
        return fails;
    }
    ::setenv("FNX_L4_CATALOG", t.only_a.c_str(), 1);
    ::setenv("FNX_L4_BANK_FILL", "1", 1);
    ::setenv("FNX_L4_PF_BANK", "1", 1);
    if (!boot(t.only_a, why)) {
        check(false, "boot: " + why);
        return fails;
    }
    check(describe_layer(why), "layer 47 was not describable: " + why);
    const l4reload::Report r = l4reload::run(t.a_and_b.c_str());
    check(r.attempted && !r.ok, "a list change was adopted without FNX_L4_CATALOG_RELOAD_ALLOW_LIST");
    check(r.why.find("ALLOW_LIST") != std::string::npos, "the refusal does not name its own switch: " + r.why);
    check(l4cat::current_slot().load() == nullptr, "the refused list change published a generation");
    std::vector<unsigned char> got;
    check(!fill_row(3, got, why), "a row outside the boot list answered after the refused list change");
    check(l4bank::counts().no_entry > 0, "the refused row was not counted in the no-entry column");
    return fails;
}

// 5 / 6 -- the lease pool: carried, not re-opened; handed back when the wait is over.
static int case_leases_carry_and_close() {
    ::setenv("FNX_L4_CATALOG_RELOAD", "1", 1);
    ::setenv("FNX_L4_CATALOG_RELOAD_ALLOW_LIST", "1", 1);
    ::setenv("FNX_L4_READER_IDLE_TTL_S", "0", 1);
    Tree t;
    make_dirs(t);
    Src s;
    fill_src(s);
    std::string err, why;
    if (!build_banks(t, s, err) || !build_ledgers(t, err)) {
        check(false, "fixture: " + err);
        return fails;
    }
    ::setenv("FNX_L4_CATALOG", t.only_a.c_str(), 1);
    ::setenv("FNX_L4_BANK_FILL", "1", 1);
    ::setenv("FNX_L4_PF_BANK", "1", 1);
    if (!boot(t.only_a, why)) {
        check(false, "boot: " + why);
        return fails;
    }
    check(describe_layer(why), "layer 47 was not describable: " + why);
    std::vector<unsigned char> got;
    check(fill_row(0, got, why), "row 0 did not answer");
    const int fds_open = fd_count();
    const l4reload::Report same = l4reload::run(nullptr);
    check(same.ok && same.carried == 1 && same.opened == 0 && same.closed == 0,
          "the same ledgers opened or closed a descriptor (carried=" + std::to_string(same.carried) +
              " opened=" + std::to_string(same.opened) + " closed=" + std::to_string(same.closed) + ")");
    check(fd_count() == fds_open, "a reload of the same ledgers moved the descriptors (" + std::to_string(fds_open) +
                                      " -> " + std::to_string(fd_count()) + ")");
    check(fill_row(0, got, why) && got == expected_row(s, 0), "the carried lease stopped answering");

    // The table that no longer names bank A: with a TTL of 0 its descriptor goes straight back.
    const l4reload::Report gone = l4reload::run(t.swapped.c_str());
    check(gone.ok && gone.retired == 1 && gone.closed == 1 && gone.opened == 0,
          "the lease A was not handed back (retired=" + std::to_string(gone.retired) + " closed=" +
              std::to_string(gone.closed) + " opened=" + std::to_string(gone.opened) + ")");
    check(gone.deferred == 1, "the bank the new table names was not counted as waiting to open (deferred=" +
                                  std::to_string(gone.deferred) + ")");
    // One descriptor back, and not one opened in its place: the reload that dropped A costs a descriptor and buys
    // none. run/20261224-032246 bought eleven.
    check(fd_count() == fds_open - 1, "the reload that dropped a lease also opened one (" +
                                          std::to_string(fds_open) + " -> " + std::to_string(fd_count()) + ")");
    const l4bank::Sweep w = l4bank::sweep();
    check(w.waiting == 0, "a lease is still idle with a TTL of 0 (waiting=" + std::to_string(w.waiting) + ")");
    check(fill_row(3, got, why) && got == expected_row(s, 3), "bank B does not answer the generation that names it");
    check(fd_count() == fds_open, "the first row that needed bank B did not open it lazily (" +
                                      std::to_string(fds_open) + " -> " + std::to_string(fd_count()) + ")");

    // And back again: the file joins the table a third time, and opens once.
    const l4reload::Report back = l4reload::run(t.a_and_b.c_str());
    check(back.ok && back.opened == 0 && back.deferred == 1,
          "the returning bank was opened by the reload instead of by the row that asked for it (opened=" +
              std::to_string(back.opened) + " deferred=" + std::to_string(back.deferred) + ")");
    check(fill_row(0, got, why) && got == expected_row(s, 0), "the re-opened lease does not answer");
    check(fd_count() == fds_open + 1,
          "the third table holds the wrong number of descriptors (" + std::to_string(fd_count()) + ")");
    return fails;
}

// 7 -- a lease the table no longer wants waits its TTL, and one sweep after it closes exactly one.
static int case_idle_lease_waits() {
    ::setenv("FNX_L4_CATALOG_RELOAD", "1", 1);
    ::setenv("FNX_L4_CATALOG_RELOAD_ALLOW_LIST", "1", 1);
    ::setenv("FNX_L4_READER_IDLE_TTL_S", "1", 1);
    Tree t;
    make_dirs(t);
    Src s;
    fill_src(s);
    std::string err, why;
    if (!build_banks(t, s, err) || !build_ledgers(t, err)) {
        check(false, "fixture: " + err);
        return fails;
    }
    ::setenv("FNX_L4_CATALOG", t.only_a.c_str(), 1);
    ::setenv("FNX_L4_BANK_FILL", "1", 1);
    ::setenv("FNX_L4_PF_BANK", "1", 1);
    if (!boot(t.only_a, why)) {
        check(false, "boot: " + why);
        return fails;
    }
    check(describe_layer(why), "layer 47 was not describable: " + why);
    std::vector<unsigned char> got;
    check(fill_row(0, got, why), "row 0 did not answer");
    const int fds_open = fd_count();
    const l4reload::Report r = l4reload::run(t.swapped.c_str());
    check(r.ok && r.retired == 1 && r.closed == 0,
          "the retired lease closed before its wait began (closed=" + std::to_string(r.closed) + ")");
    // The new table names a bank this run never opened, and a reload does not open it: so the descriptor count
    // stands where it was, with the retired lease still held inside its wait.
    check(fd_count() == fds_open, "the reload opened a bank it named, or the retired lease went back early (" +
                                      std::to_string(fds_open) + " -> " + std::to_string(fd_count()) + ")");
    check(l4bank::watchdog_live(), "the watchdog is not standing with the reload door open");
    // The watchdog sweeps once a second, which is exactly the wait this case is measuring. Ask it to stand down
    // first (its own last pass runs inside the wait, so it can close nothing here) and drive the sweep by hand, so
    // "one pass after the wait closes exactly one" means one *measured* pass rather than a race with a thread.
    const long long closed_by_watchdog = l4bank::sweep_closed_slot();
    l4bank::stop_watchdog();
    check(!l4bank::watchdog_live(), "the watchdog did not stop when it was asked to");
    check(l4bank::sweep_closed_slot() == closed_by_watchdog,
          "the watchdog closed the lease inside its wait (" + std::to_string(closed_by_watchdog) + " -> " +
              std::to_string(l4bank::sweep_closed_slot()) + ")");
    const l4bank::Sweep early = l4bank::sweep();
    check(early.closed == 0 && early.waiting == 1, "the sweep closed inside the wait (closed=" +
                                                       std::to_string(early.closed) + " waiting=" +
                                                       std::to_string(early.waiting) + ")");
    struct timespec ts;
    ts.tv_sec = 1;
    ts.tv_nsec = 300000000L;
    nanosleep(&ts, nullptr);
    const l4bank::Sweep late = l4bank::sweep();
    check(late.closed == 1, "the sweep did not close the lease whose wait was over (closed=" +
                                std::to_string(late.closed) + ")");
    check(fd_count() == fds_open - 1, "the descriptor is still held after its wait (" + std::to_string(fds_open) +
                                          " -> " + std::to_string(fd_count()) + ")");
    return fails;
}

// 8 -- eight threads read rows while the main thread swaps the table between two manifests.
static std::atomic<int> bad_bytes{0};
static std::atomic<int> fell_back{0};
static std::atomic<long long> filled{0};
static std::atomic<bool> stop_reading{false};

// The bytes each expert's row has to come back as. The case fills these before the first reader starts, so a thread
// never builds a reference of its own: eight threads that lazily share one half-built source is a race in the
// fixture, not an answer about the table.
static std::vector<unsigned char> g_want[kNexp];

static void reader_thread(int seed) {
    std::string why;
    for (int pass = 0; pass < 4000 && !stop_reading.load(std::memory_order_acquire); ++pass) {
        for (int e = seed % 3; e <= 4; e += (seed % 2) ? 1 : 2) {
            std::vector<unsigned char> got;
            std::string w;
            if (!fill_row(e, got, w)) {
                fell_back.fetch_add(1);
                continue;
            }
            filled.fetch_add(1);
            if (got != g_want[e]) bad_bytes.fetch_add(1);
        }
    }
}

static int case_threads_read_while_reloading() {
    ::setenv("FNX_L4_CATALOG_RELOAD", "1", 1);
    ::setenv("FNX_L4_CATALOG_RELOAD_ALLOW_LIST", "1", 1);
    ::setenv("FNX_L4_READER_IDLE_TTL_S", "0", 1);
    Tree t;
    make_dirs(t);
    Src s;
    fill_src(s);
    std::string err, why;
    if (!build_banks(t, s, err) || !build_ledgers(t, err)) {
        check(false, "fixture: " + err);
        return fails;
    }
    ::setenv("FNX_L4_CATALOG", t.a_and_b.c_str(), 1);
    ::setenv("FNX_L4_BANK_FILL", "1", 1);
    ::setenv("FNX_L4_PF_BANK", "1", 1);
    if (!boot(t.a_and_b, why)) {
        check(false, "boot: " + why);
        return fails;
    }
    check(describe_layer(why), "layer 47 was not describable: " + why);
    std::vector<unsigned char> got;
    for (int e = 0; e <= 4; ++e) {
        check(fill_row(e, got, why) && got == expected_row(s, e), "row " + std::to_string(e) + " has no reference");
        g_want[e] = expected_row(s, e);   // written before the first reader thread exists, read only afterwards
    }

    const l4bank::Counts before = l4bank::snapshot();
    std::vector<std::thread> threads;
    for (int k = 0; k < 8; ++k) threads.emplace_back(reader_thread, k);
    int refusals = 0;
    for (int k = 0; k < 12; ++k) {
        const char* which = (k % 2) ? t.swapped.c_str() : t.a_and_b.c_str();
        const l4reload::Report r = l4reload::run(which);
        if (!r.ok) ++refusals;
        // A swap costs a millisecond here, so the reads are given a window to overlap it; without the pause the
        // twelve swaps finish before a thread has asked for a row.
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
    }
    stop_reading.store(true);
    for (std::size_t k = 0; k < threads.size(); ++k) threads[k].join();

    const l4bank::Counts now = l4bank::snapshot();
    const l4bank::Counts d = l4bank::since(now, before);
    check(refusals == 0, "a reload during the reads was refused " + std::to_string(refusals) + " time(s)");
    check(bad_bytes.load() == 0, "a thread read " + std::to_string(bad_bytes.load()) + " wrong row(s) across a swap");
    check(filled.load() + fell_back.load() > 200, "the threads asked too little to prove anything (filled " +
                                                      std::to_string(filled.load()) + ", fell back " +
                                                      std::to_string(fell_back.load()) + ")");
    // The twelve columns still add up on rows: every row either came out of a bank or went to the model's own
    // mapping with its reason named. The two reasons allowed here are the two the swap itself creates -- a row the
    // new table no longer names, and a lease that was on its way out under a reader.
    check(d.rows + d.gguf == filled.load() + fell_back.load(),
          "the ledger does not add up to the asks (rows " + std::to_string(d.rows) + " + gguf " +
              std::to_string(d.gguf) + " against " + std::to_string(filled.load() + fell_back.load()) + ")");
    check(d.archive == 0 && d.width == 0 && d.name == 0 && d.delta == 0 && d.crc == 0,
          "a hard refusal moved under a reload");
    check(d.open + d.no_entry == fell_back.load(),
          "a fall back named no reason (open=" + std::to_string(d.open) + " no_entry=" + std::to_string(d.no_entry) +
              " fell back=" + std::to_string(fell_back.load()) + ")");
    // Everything still answers once the list is back to what the process booted with, and no descriptor was lost.
    check(l4reload::run(t.a_and_b.c_str()).ok, "the table would not settle back after the reads");
    check(fill_row(0, got, why) && got == expected_row(s, 0), "row 0 does not answer after settling back");
    l4bank::stop_watchdog();
    check(!l4bank::watchdog_live(), "the watchdog did not stop when it was asked to");
    return fails;
}

// 9 -- a bank that moved to the platter is refused by both hot routes in the new generation too.
static int case_platter_stays_shut() {
    ::setenv("FNX_L4_CATALOG_RELOAD", "1", 1);
    ::setenv("FNX_L4_CATALOG_RELOAD_ALLOW_LIST", "1", 1);
    Tree t;
    make_dirs(t);
    Src s;
    fill_src(s);
    std::string err, why;
    // The nvme bank beside the platter one is this case's own, not one a case before it happened to leave behind.
    if (!build_banks(t, s, err)) {
        check(false, "fixture: " + err);
        return fails;
    }
    // The manifest names a payload as "${L4R_hdd}/<leaf>", so the file lives where that knob points.
    if (!put_sparse(t.hdd + "/bank_h.bank128", kBankBytes)) {
        check(false, "cannot make the platter bank");
        return fails;
    }
    std::vector<Cut> h;
    for (int e = 5; e <= 6; ++e) h.push_back(Cut{e, wide_row(s, e)});
    if (!cut_bank(t.hdd + "/bank_h.bank128", t.model_id, "hdd", h, err)) {
        check(false, "platter bank: " + err);
        return fails;
    }
    const tier::Asset A = bank_asset("bank_a.bank128", "nvme", kBase);
    const tier::Asset H = bank_asset("bank_h.bank128", "hdd", kBase);
    std::string one = t.root + "/one_h.manifest";
    if (!write_ledger(one, t.model_id, {A, H}, err)) {
        check(false, "ledger: " + err);
        return fails;
    }
    ::setenv("FNX_L4_CATALOG", one.c_str(), 1);
    ::setenv("FNX_L4_BANK_FILL", "1", 1);
    ::setenv("FNX_L4_PF_BANK", "1", 1);
    if (!boot(one, why)) {
        check(false, "boot: " + why);
        return fails;
    }
    check(describe_layer(why), "layer 47 was not describable: " + why);
    std::vector<unsigned char> got;
    check(fill_row(0, got, why), "the nvme row stopped answering beside a platter row: " + why);
    check(!fill_row(5, got, why), "a platter row answered from the arena route");
    check(!fill_row(6, got, why), "a platter row answered from the prompt route");
    check(l4bank::counts().archive >= 2, "the platter refusals are not counted (" +
                                             std::to_string(l4bank::counts().archive) + ")");
    const l4reload::Report r = l4reload::run(nullptr);
    check(r.ok, "the reload beside a platter asset was refused: " + r.why);
    check(fill_row(0, got, why) && got == expected_row(s, 0), "the nvme row changed across a reload");
    check(!fill_row(5, got, why), "the platter row answered after the generation changed");
    check(!fill_row(6, got, why), "the other platter row answered after the generation changed");
    check(l4bank::counts().archive >= 4, "the platter refusals are not counted in the new generation either (" +
                                             std::to_string(l4bank::counts().archive) + ")");
    return fails;
}

// 10 -- a row that moves to a different bank is read again, not answered out of the scratch line the old table cut.
// This is the whole point of grown experts: the same global_row, cut a second time with different bytes, joins while
// readers are going through the line that still holds the first table's answer.
static int case_recut_reads_again() {
    ::setenv("FNX_L4_CATALOG_RELOAD", "1", 1);
    ::setenv("FNX_L4_CATALOG_RELOAD_ALLOW_LIST", "1", 1);
    Tree t;
    make_dirs(t);
    Src s;
    fill_src(s);
    std::string err, why;
    if (!build_banks(t, s, err) || !build_ledgers(t, err)) {
        check(false, "fixture: " + err);
        return fails;
    }
    // The same three experts, cut again with different bytes: what a re-distilled expert is.
    Src alt = s;
    for (unsigned char& b : alt.gate) b = (unsigned char) (b ^ 0x5Au);
    for (unsigned char& b : alt.up) b = (unsigned char) (b ^ 0x5Au);
    for (unsigned char& b : alt.down) b = (unsigned char) (b ^ 0x5Au);
    std::vector<Cut> a2;
    for (int e = 0; e <= 2; ++e) a2.push_back(Cut{e, wide_row(alt, e)});
    if (!cut_bank(t.nvme + "/bank_a2.bank128", t.model_id, "nvme", a2, err)) {
        check(false, "the re-cut bank: " + err);
        return fails;
    }
    const tier::Asset A2 = bank_asset("bank_a2.bank128", "nvme", kBase);
    const tier::Asset B = bank_asset("bank_b.bank128", "nvme", kBase);
    std::string recut = t.root + "/a2_and_b.manifest";
    if (!write_ledger(recut, t.model_id, {A2, B}, err)) {
        check(false, "the re-cut ledger: " + err);
        return fails;
    }
    ::setenv("FNX_L4_CATALOG", t.a_and_b.c_str(), 1);
    ::setenv("FNX_L4_BANK_FILL", "1", 1);
    ::setenv("FNX_L4_PF_BANK", "1", 1);
    if (!boot(t.a_and_b, why)) {
        check(false, "boot: " + why);
        return fails;
    }
    check(describe_layer(why), "layer 47 was not describable: " + why);
    std::vector<unsigned char> got;
    for (int e = 0; e <= 2; ++e)
        check(fill_row(e, got, why) && got == expected_row(s, e),
              "row " + std::to_string(e) + " did not answer out of bank A before the re-cut");

    const l4reload::Report r = l4reload::run(recut.c_str());
    check(r.ok, "the re-cut table was refused: " + r.why);
    check(r.rows_bank == 5, "the re-cut table answers " + std::to_string(r.rows_bank) + " rows, and 5 were expected");
    // The re-cut bank's path was never opened by this run, so the reload counts it as waiting and the row below
    // opens it. What matters is that the old lease went back and the new one answers from the new file.
    check(r.retired >= 1 && r.deferred >= 1,
          "the re-cut bank joined without being counted as waiting to open (retired=" + std::to_string(r.retired) +
              " deferred=" + std::to_string(r.deferred) + ")");
    check(r.opened == 0, "the reload opened the re-cut bank itself (opened=" + std::to_string(r.opened) + ")");
    for (int e = 0; e <= 2; ++e) {
        check(fill_row(e, got, why), "row " + std::to_string(e) + " did not answer out of the re-cut bank");
        check(got == expected_row(alt, e),
              "row " + std::to_string(e) + " came back out of the previous table's scratch line, not out of the bank "
              "the new table names");
        check(got != expected_row(s, e), "row " + std::to_string(e) + " answers the same bytes in both tables");
    }
    // And the other bank, whose lease was carried rather than re-opened, still answers exactly what it answered
    // before: the epoch only costs the rows that actually moved.
    for (int e = 3; e <= 4; ++e)
        check(fill_row(e, got, why) && got == expected_row(s, e),
              "row " + std::to_string(e) + " moved with a lease that was carried into the new generation");
    const l4bank::Counts& c = l4bank::counts();
    check(c.crc == 0 && c.width == 0 && c.name == 0 && c.archive == 0 && c.delta == 0,
          "a hard refusal moved while a bank was being re-cut under the readers");
    l4bank::stop_watchdog();
    return fails;
}

// ------------------------------------------------------------------ the runner
struct Case {
    const char* name;
    int (*fn)();
};

static const Case kCases[] = {
    {"off_is_nothing", case_off_is_nothing},
    {"reload_adopts", case_reload_adopts},
    {"broken_ledger", case_broken_ledger},
    {"list_switch", case_list_switch},
    {"leases_carry_and_close", case_leases_carry_and_close},
    {"idle_lease_waits", case_idle_lease_waits},
    {"threads_read_while_reloading", case_threads_read_while_reloading},
    {"platter_stays_shut", case_platter_stays_shut},
    {"recut_reads_again", case_recut_reads_again},
};

int main() {
    // One case, in this process, for a debugger: L4RL_ONE=<case name>. The children below fork, and a child that
    // dies on a signal leaves nothing but an exit status behind.
    if (const char* one = std::getenv("L4RL_ONE")) {
        for (std::size_t k = 0; k < sizeof(kCases) / sizeof(kCases[0]); ++k) {
            if (std::strcmp(kCases[k].name, one) != 0) continue;
            const int mine = kCases[k].fn();
            std::printf("%s %-32s fails=%d\n", mine == 0 ? "ok  " : "FAIL", kCases[k].name, mine);
            return mine == 0 ? 0 : 1;
        }
        std::printf("l4_catalog_reload_test: no case named %s\n", one);
        return 2;
    }
    int failed_cases = 0;
    for (std::size_t k = 0; k < sizeof(kCases) / sizeof(kCases[0]); ++k) {
        const std::string capture = scratch() + "/stderr_" + kCases[k].name + ".txt";
        ::mkdir(scratch().c_str(), 0755);
        const pid_t kid = fork();
        if (kid == 0) {
            std::FILE* log = std::freopen(capture.c_str(), "wb", stderr);
            (void) log;
            std::setvbuf(stderr, nullptr, _IONBF, 0);   // a child that dies on a signal still leaves its complaints
            const int mine = kCases[k].fn();
            std::fflush(stderr);
            _exit(mine == 0 ? 0 : 1);
        }
        int st = 0;
        waitpid(kid, &st, 0);
        std::string body;
        slurp(capture, body);
        const int reload_lines = std::count(body.begin(), body.end(), '\n') >= 0
                                     ? (int) std::count(body.begin(), body.end(), '\n')
                                     : 0;
        int l4reload_lines = 0;
        for (std::size_t at = body.find("l4cat: reload:"); at != std::string::npos;
             at = body.find("l4cat: reload:", at + 1))
            ++l4reload_lines;
        const bool ok = WIFEXITED(st) && WEXITSTATUS(st) == 0;
        std::printf("%s %-32s lines=%d reload_lines=%d\n", ok ? "ok  " : "FAIL", kCases[k].name, reload_lines,
                    l4reload_lines);
        if (!body.empty() && !ok) std::printf("%s", body.c_str());
        if (!ok) ++failed_cases;
    }
    if (failed_cases) {
        std::printf("l4_catalog_reload_test: %d case(s) failed\n", failed_cases);
        return 1;
    }
    std::printf("l4_catalog_reload_test: %d cases, every one of them its own process\n",
                (int) (sizeof(kCases) / sizeof(kCases[0])));
    return 0;
}
