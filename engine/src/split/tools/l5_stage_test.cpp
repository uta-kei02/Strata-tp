//  Step 5b: the platter bank a hot route keeps asking for, brought onto the working drive behind the run
//  (docs/step5_dynamic_catalog_staging_design.md 4, 5.1).
//
//  Seven questions, each answered in its own child process -- the two doors are pointers read once per process
//  (l4_catalog.hpp's own fatbin discipline, step1 design 5), so a case that wants FNX_L5_STAGE=1 has to set it before
//  the first row is refused, and a case that wants the door shut cannot share a process with one that opened it.
//
//    1. off is nothing at all: no thread, no job book, no hook hung on the archive gate, no byte read off the platter
//       and no line printed -- measured as a thread count, an fd count and a directory listing, not as a comment.
//    2. the threshold is the ask: two refusals promote nothing, the third one costs the platter a read and buys a
//       bank on the working drive, and the row that was refused answers out of it byte for byte afterwards.
//    3. a StageGroup is all-or-nothing: two banks that share one row_base are one promotion, and a member whose size
//       is not what the ledger wrote down loses the whole group -- no bank exposed, no ledger byte changed, no
//       generation moved. Fixed up, the same two banks land together.
//    4. a check value that does not come back the same way twice is a refusal, not a rename: the copy is thrown away,
//       the ledger stands, and the refused key backs off before it is worth asking about again.
//    5. the job book counts a bank, not a row: repeated asks make one record, a full window drops the coldest key,
//       and a key below the threshold never becomes a job.
//    6. the quota hands bytes back rather than failing: the coldest staged bank goes back to the platter before the
//       new one is written, its rows refuse again exactly as they refused before it was promoted, and the archive
//       copy is still there to refuse.
//    7. eight threads read rows while a bank is being copied, verified, renamed, published and swapped under them.
//       Every byte that came out is the byte that was cut, and the twelve columns still add up the way they did
//       before this header existed.
//
//  Byte-for-byte parity between the bank road and the GGUF road is src/l4_bank_fill_test.cpp's job and is not
//  repeated here; what this file insists on is that a *promotion* cannot change an answer, cannot half-expose a
//  layer, and cannot cost a token.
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
#include "../src/l4_stage.hpp"
#include "../src/tier_catalog.hpp"
#include "../src/l2_bank_class.hpp"

namespace book = fnx::bank128;
namespace bankcls = fnx::l2::bankcls;
namespace tier = fnx::tier;
namespace l4bank = fnx::l4bank;
namespace l4cat = fnx::l4cat;
namespace l4reload = fnx::l4reload;
namespace l4stage = fnx::l4stage;

static int fails = 0;
static void check(bool ok, const std::string& m) {
    if (ok) return;
    ++fails;
    // The child ends with _exit(), so stdout's buffer never drains: the complaint goes to the captured stderr.
    std::fprintf(stderr, "  FAIL: %s\n", m.c_str());
}

static const int kNL = 48;                          // the shape this split's engine is built with (model.hpp)
static const int kNEXP = 512;
static const std::size_t kBankBytes = 134217728;    // 128 MiB: one bank, and nothing else
static const int kNexp = 8;                         // experts this desk cuts; the ledger is sparse on purpose
static const int kLayer = 47;                       // the layer this fixture describes for the fill
static const long long kBase = (long long) kLayer * kNEXP;
static const long long kBase2 = (long long) 46 * kNEXP;   // a second row_base, so two StageGroups can exist
static const int kMib = 1 << 20;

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

static void src_fill(Src& s) {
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

// One directory per case, not one per process: the children below fork after the parent has named the capture file,
// and a memoised scratch directory is one directory shared by seven cases whose whole subject is what a listing
// looks like. L5ST_CASE is set by the runner before it forks, and the name is recomputed on every call.
static std::string scratch() {
    const char* t = std::getenv("TMPDIR");
    const char* c = std::getenv("L5ST_CASE");
    char leaf[192];
    std::snprintf(leaf, sizeof leaf, "l5stage_%ld%s%s", (long) ::getpid(), (c && *c) ? "_" : "", (c && *c) ? c : "");
    std::string dir = std::string(t && *t ? t : "/tmp") + "/" + leaf;
    mkdir_p(dir);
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

static bool exists(const std::string& path) {
    struct stat st;
    return ::stat(path.c_str(), &st) == 0;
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

// The names in a directory, sorted: a promotion leaves exactly two files (payload and index) and no .tmp behind, and
// an eviction takes exactly those two away again. A listing is the honest way to read that.
static std::vector<std::string> listing(const std::string& dir) {
    std::vector<std::string> out;
    DIR* d = opendir(dir.c_str());
    if (!d) return out;
    while (dirent* e = readdir(d)) {
        if (std::strcmp(e->d_name, ".") == 0 || std::strcmp(e->d_name, "..") == 0) continue;
        out.push_back(e->d_name);
    }
    closedir(d);
    std::sort(out.begin(), out.end());
    return out;
}

static std::string joined(const std::vector<std::string>& v) {
    std::string s;
    for (std::size_t k = 0; k < v.size(); ++k) s += (k ? " " : "") + v[k];
    return s;
}

// ------------------------------------------------------------------ cutting a bank, and naming it in a ledger
struct Cut {
    long long row_id = 0;
    std::vector<unsigned char> bytes;
};

// Fold a bank's payload: every byte of it, padding included, in one mebibyte at a time. This is the number
// bank128.hpp:1881 writes into an index and the number l4_stage.hpp folds again on the read-back.
static unsigned long long fold_bank(const std::string& path, std::size_t bytes) {
    const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) return 0;
    std::vector<unsigned char> buf(1u << 20, 0);
    unsigned long long crc = 0;
    std::size_t pos = 0;
    while (pos < bytes) {
        const std::size_t want = (bytes - pos < buf.size()) ? (bytes - pos) : buf.size();
        std::size_t got = 0;
        while (got < want) {
            const ssize_t r = ::pread(fd, buf.data() + got, want - got, (off_t) (pos + got));
            if (r < 0) {
                if (errno == EINTR) continue;
                break;
            }
            if (r == 0) break;
            got += (std::size_t) r;
        }
        if (got < want) std::memset(buf.data() + got, 0, want - got);   // a hole the drive handed back as nothing
        crc = book::crc64_xz(buf.data(), want, crc);
        pos += want;
    }
    ::close(fd);
    return crc;
}

static bool cut_bank(const std::string& path, const std::string& model_id, const std::string& tier_hint,
                     long long row_base, const std::vector<Cut>& rows, std::string& err) {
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
    ix.source.path_knob = "${L4S_SRC}";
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
    (void) row_base;   // the ledger carries the anchor; the index's row_ids stay relative (l4_catalog.hpp:20)
    // The bank's own check value is the fold of the whole 128 MiB, padding included -- the number
    // bank128.hpp:1881 writes and the number l4_stage.hpp's read-back compares against. A placeholder here is a
    // bank that fails its own audit, which is exactly the wrong thing for a fixture to teach.
    ix.payload_crc64 = fold_bank(path, kBankBytes);
    return book::write_idx(book::idx_path(path), ix, err);
}

// A ledger line for one bank, sized and stamped as the file stands right now -- the way bank_split's anchor writes
// one, and the number the copy is later measured against.
static tier::Asset bank_asset(const std::string& leaf, const std::string& where, long long row_base) {
    tier::Asset a;
    a.path_knob = "${L4S_" + where + "}/" + leaf;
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
    std::string idx_path_resolved;
    if (book::resolve_ref(a.idx_knob, idx_path_resolved, e)) {
        book::Idx ix;
        std::string e3;
        if (book::load_idx(idx_path_resolved, ix, e3)) a.payload_crc64 = ix.payload_crc64;
    }
    return a;
}

static bool write_ledger(const std::string& path, const std::string& model_id,
                         const std::vector<tier::Asset>& assets, std::string& err) {
    tier::Manifest m;
    m.model_id = model_id;
    m.family = "qwen";
    m.quant = "iq4_xs";
    m.arch_note = "the Step 5b desk fixture: platter banks the hot route keeps asking for";
    m.nvme_knob = "${L4S_nvme}";
    m.hdd_knob = "${L4S_hdd}";
    m.assets = assets;
    m.split.bank_bytes = kBankBytes;
    m.split.rows_per_bank_max = 10;
    m.split.generated_at = "1700000000";
    m.split.tool_version = "l5_stage_test-1";
    return tier::write_manifest(path, m, err);
}

// ------------------------------------------------------------------ the tree, built inside each child
struct Tree {
    std::string root, nvme, hdd, manifest, model_id = "stage-desk-1";
};

static void make_dirs(Tree& t) {
    t.root = scratch();
    t.nvme = t.root + "/nvme";
    t.hdd = t.root + "/hdd";
    mkdir_p(t.nvme);
    mkdir_p(t.hdd);
    t.manifest = t.root + "/ledgers.manifest";
    ::setenv("L4S_nvme", t.nvme.c_str(), 1);
    ::setenv("L4S_hdd", t.hdd.c_str(), 1);
    ::setenv("L4S_SRC", t.nvme.c_str(), 1);
}

// One nvme bank (experts 6..7, always answerable) beside the platter banks this file moves. `hdd_rows` are the
// (leaf, row_base, experts) triples cut onto the archive.
struct BankSpec {
    const char* leaf;
    const char* where;
    long long row_base;
    int first, last;         // the experts it answers, and the row_ids it carries
};

static bool build_tree(Tree& t, const Src& s, const std::vector<BankSpec>& specs, std::string& err) {
    std::vector<tier::Asset> assets;
    for (std::size_t k = 0; k < specs.size(); ++k) {
        const BankSpec& b = specs[k];
        const std::string dir = (std::strcmp(b.where, "hdd") == 0) ? t.hdd : t.nvme;
        const std::vector<Cut> rows = [&]() {
            std::vector<Cut> v;
            for (int e = b.first; e <= b.last; ++e) v.push_back(Cut{e, wide_row(s, e)});
            return v;
        }();
        if (!cut_bank(dir + "/" + b.leaf, t.model_id, b.where, b.row_base, rows, err)) return false;
        assets.push_back(bank_asset(b.leaf, b.where, b.row_base));
    }
    return write_ledger(t.manifest, t.model_id, assets, err);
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

static bool fill_row(int expert, std::vector<unsigned char>& out, std::string& why) {
    const Geom g;
    out.assign(g.seat(0) + g.seat(1), 0);
    const int cards[2] = {0, 1};
    char* dsts[2] = {(char*) out.data(), (char*) out.data() + g.seat(0)};
    const std::size_t needs[2] = {g.seat(0), g.seat(1)};
    return l4bank::fill_pf_row_slices(kLayer, expert, cards, dsts, needs, 2, why);
}

static std::vector<unsigned char> expected_row(const Src& s, int e) {
    const Geom g;
    const std::vector<unsigned char> wide = wide_row(s, e);
    std::vector<unsigned char> out(g.seat(0) + g.seat(1), 0);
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
        for (long long j = 0; j < g.dn_out; ++j)
            std::memcpy(o2 + (std::size_t) j * rb_dn, src + (std::size_t) j * g.dn_row_bytes(), rb_dn);
    }
    return out;
}

// ------------------------------------------------------------------ boot, the way the load boundary boots
static bool boot(const Tree& t, std::string& why) {
    l4cat::Ledger* L = new l4cat::Ledger();
    if (!L->opened() && !L->open(kNL, kNEXP, "", why)) return false;
    if (t.manifest.empty()) {
        why = "the fixture booted a table from an empty ledger list";
        return false;
    }
    l4bank::arm(L);
    return true;
}

// The hook src/l4_stage.hpp reaches the generation machinery through -- the same two lines tools/sfnx.cpp binds.
static unsigned long long test_republish(const char* at) {
    const l4reload::Report again = l4reload::run(nullptr, at ? at : "stage");
    return again.ok ? again.gen : 0;
}

static unsigned long long live_gen() {
    const l4cat::Snapshot* snap = l4cat::current_slot().load(std::memory_order_acquire);
    return snap ? snap->gen : 0;
}

// One hot-route refusal, asked exactly the way engine.cu's l4_route_ok() asks it. The refusal is the trigger: it is
// what puts the bank on the worker's book, so a case that wants an ask asks for a row rather than calling the ear.
static bool row_refused(long long global_row) {
    std::string err;
    l4cat::Guard tab;
    tab.take(l4bank::pointed_ledger());
    if (!tab) return false;
    return !tab->route_ok(global_row, (unsigned char) tier::RoutePrefillBatch, false, err);
}

static void ask(long long row_base, int n) {
    for (int k = 0; k < n; ++k) row_refused(row_base + k);
}

// The ledger's own line for one leaf, read back off the file: what a promotion is supposed to have changed, and
// what it must not have changed when it was refused.
static bool ledger_says(const std::string& manifest, const std::string& leaf, std::string& tier_hint,
                        std::string& path_knob) {
    tier::Manifest man;
    std::string err;
    if (!tier::load_manifest(manifest, man, err)) return false;
    for (std::size_t k = 0; k < man.assets.size(); ++k) {
        const std::string& p = man.assets[k].path_knob;
        const std::size_t sep = p.find_last_of('/');
        if (p.substr(sep == std::string::npos ? 0 : sep + 1) != leaf) continue;
        tier_hint = man.assets[k].tier_hint;
        path_knob = p;
        return true;
    }
    return false;
}

// The index beside a payload, and the tier it tells. A promoted bank that still says "hdd" in its own index is the
// pair of witnesses tier_catalog.hpp:675 refuses, so this is a fact the test has to look at, not assume.
static bool index_says(const std::string& payload, std::string& tier_hint, int& rows) {
    book::Idx ix;
    std::string err;
    if (!book::load_idx(book::idx_path(payload), ix, err)) return false;
    tier_hint = ix.tier_hint;
    rows = (int) ix.rows.size();
    return true;
}

// The desk drives the worker itself in the deterministic cases: the ear is the same function start() hangs, the
// republish hook is the same one tools/sfnx.cpp binds, and run_pending() is the same call the worker thread makes.
// No thread exists here, so a pass can be asked for exactly once and its counters read as they stand.
static void bind_desk_hooks() {
    l4cat::refuse_hook_slot().store(&l4stage::ear, std::memory_order_release);
    l4stage::bind_republish(&test_republish);
}

// A payload and the index beside it, read the way the boot path reads a pair: the index's own seal, then one pass
// over the file folding every row's check value and the bank's. This is the audit the promotion ran before it
// renamed; reading it here is how the test says "what landed is a bank", not "a file of the right length landed".
static bool bank_is_sound(const std::string& payload, std::string& err, int* rows_out = nullptr) {
    book::Idx ix;
    if (!book::load_idx(book::idx_path(payload), ix, err)) return false;
    if (!book::verify_bank(payload, ix, err)) return false;
    if (rows_out) *rows_out = (int) ix.rows.size();
    return true;
}

static bool any_tmp(const std::string& dir) {
    std::vector<std::string> v = listing(dir);
    for (std::size_t k = 0; k < v.size(); ++k)
        if (v[k].find(".tmp") != std::string::npos) return true;
    return false;
}

// ------------------------------------------------------------------ the cases
// 1 -- off is nothing at all.
static int case_off_is_nothing() {
    ::unsetenv("FNX_L5_STAGE");
    ::unsetenv("FNX_L4_CATALOG_RELOAD");
    Tree t;
    make_dirs(t);
    Src s;
    src_fill(s);
    std::string err, why;
    const BankSpec specs[] = {{"bank_a.bank128", "nvme", kBase, 6, 7},
                              {"bank_h1.bank128", "hdd", kBase, 0, 2}};
    if (!build_tree(t, s, std::vector<BankSpec>(specs, specs + 2), err)) {
        check(false, "fixture: " + err);
        return fails;
    }
    ::setenv("FNX_L4_CATALOG", t.manifest.c_str(), 1);
    ::setenv("FNX_L4_BANK_FILL", "1", 1);
    ::setenv("FNX_L4_PF_BANK", "1", 1);
    const int tasks0 = task_count();
    if (!boot(t, why)) {
        check(false, "boot: " + why);
        return fails;
    }
    check(describe_layer(why), "layer 47 was not describable: " + why);
    std::vector<unsigned char> got;
    check(fill_row(6, got, why) && got == expected_row(s, 6), "the nvme row does not answer with staging off");
    const int fds0 = fd_count();   // after the one open this run was always going to do
    l4stage::bind_republish(&test_republish);   // offered, and still nothing happens: the door is start()'s
    l4stage::start();
    check(!l4stage::worker_live(), "the staging worker started with FNX_L5_STAGE shut");
    check(l4cat::refuse_hook_slot().load() == nullptr, "the ear hung on the archive gate with the door shut");
    check(task_count() == tasks0, "the thread count moved with staging off (" + std::to_string(tasks0) + " -> " +
                                      std::to_string(task_count()) + ")");
    check(!fill_row(0, got, why), "a platter row answered from the arena with staging off");
    check(!fill_row(1, got, why), "a second platter row answered from the arena with staging off");
    check(row_refused(kBase + 2), "the archive gate and the fill disagree about a platter row");
    check(l4bank::counts().archive >= 2, "the platter refusals are not counted (" +
                                             std::to_string(l4bank::counts().archive) + ")");
    check(l4stage::c().asked.load() == 0 && l4stage::c().groups.load() == 0,
          "the job book moved with the door shut");
    check(l4reload::run(nullptr, "stage").attempted == false, "a shut door attempted a republish");
    check(l4cat::current_slot().load() == nullptr, "a generation appeared with both doors shut");
    check(listing(t.nvme).size() == 2, "staging off still wrote to the working drive: " + joined(listing(t.nvme)));
    check(exists(t.hdd + "/bank_h1.bank128"), "the platter copy is not where it was");
    check(fd_count() == fds0, "staging off opened a descriptor (" + std::to_string(fds0) + " -> " +
                                  std::to_string(fd_count()) + ")");
    return fails;
}

// 2 -- two refusals promote nothing; the third buys the bank, and the refused rows answer out of it afterwards.
static int case_threshold_then_promote() {
    ::setenv("FNX_L5_STAGE", "1", 1);
    ::setenv("FNX_L5_STAGE_FLOOR_MIB", "1", 1);   // the desk is about the quota, not about this partition
    Tree t;
    make_dirs(t);
    Src s;
    src_fill(s);
    std::string err, why;
    const BankSpec specs[] = {{"bank_a.bank128", "nvme", kBase, 6, 7},
                              {"bank_h1.bank128", "hdd", kBase, 0, 2}};
    if (!build_tree(t, s, std::vector<BankSpec>(specs, specs + 2), err)) {
        check(false, "fixture: " + err);
        return fails;
    }
    ::setenv("FNX_L4_CATALOG", t.manifest.c_str(), 1);
    ::setenv("FNX_L4_BANK_FILL", "1", 1);
    ::setenv("FNX_L4_PF_BANK", "1", 1);
    if (!boot(t, why)) {
        check(false, "boot: " + why);
        return fails;
    }
    check(describe_layer(why), "layer 47 was not describable: " + why);
    std::string manifest_before;
    if (!slurp(t.manifest, manifest_before)) {
        check(false, "cannot read the ledger back");
        return fails;
    }
    bind_desk_hooks();
    check(l4stage::min_asks() == 3, "the threshold is not the default three (" + std::to_string(l4stage::min_asks()) +
                                        ")");
    // Two refusals on two different rows of one bank: one record, two asks, and a bank nobody has woken the platter
    // for yet. The threshold's whole meaning is that one miss is not worth a rotation.
    ask(kBase, 2);
    check(l4stage::c().asked.load() == 1, "the two refusals did not make exactly one bank asked (" +
                                              std::to_string(l4stage::c().asked.load()) + ")");
    check(l4stage::run_pending() == 0, "a bank was promoted below the threshold");
    check(l4stage::c().groups.load() == 0, "a group ran below the threshold");
    check(listing(t.nvme).size() == 2, "a bank landed below the threshold: " + joined(listing(t.nvme)));
    std::string standing;
    check(slurp(t.manifest, standing) && standing == manifest_before,
          "a bank below the threshold still rewrote the ledger");
    // The third ask, and the promotion.
    row_refused(kBase + 2);
    check(l4stage::run_pending() == 1, "the third ask did not promote the bank");
    l4stage::Counters& k = l4stage::c();
    check(k.groups.load() == 1 && k.promoted.load() == 1,
          "the promotion is not counted (groups " + std::to_string(k.groups.load()) + " promoted " +
              std::to_string(k.promoted.load()) + ")");
    check(k.refused.load() == 0, "a promotion that succeeded also refused (" +
                                     std::to_string(k.refused.load()) + ": " + std::to_string(k.refused_crc.load()) +
                                     "/" + std::to_string(k.refused_disk.load()) + "/" +
                                     std::to_string(k.refused_cap.load()) + ")");
    check(k.rows.load() == 3, "the promoted bank answered for " + std::to_string(k.rows.load()) + " rows, not 3");
    check(k.bytes.load() == (unsigned long long) kBankBytes,
          "the promotion moved " + std::to_string(k.bytes.load() / kMib) + " MiB, not 128");
    check(k.platter_banks.load() == 1 && k.platter_bytes.load() == (unsigned long long) kBankBytes,
          "the platter read is not counted as one bank of 128 MiB");
    check(k.republished.load() == 1, "the promotion did not turn the generation over (" +
                                         std::to_string(k.republished.load()) + ")");
    check(live_gen() == 1, "the generation did not move to 1 (" + std::to_string(live_gen()) + ")");
    check(listing(t.nvme).size() == 4, "the working drive does not hold exactly the pair beside the old one: " +
                                           joined(listing(t.nvme)));
    check(!any_tmp(t.nvme), "a .tmp survived the promotion: " + joined(listing(t.nvme)));
    check(exists(t.hdd + "/bank_h1.bank128") && exists(t.hdd + "/bank_h1.bank128" + book::IDX_SUFFIX),
          "the promotion ate the archive");
    std::string tier_hint, path_knob;
    check(ledger_says(t.manifest, "bank_h1.bank128", tier_hint, path_knob),
          "the ledger no longer names the promoted bank");
    check(tier_hint == "nvme", "the ledger still says " + tier_hint + " for a promoted bank");
    check(path_knob == "${L4S_nvme}/bank_h1.bank128", "the ledger names " + path_knob);
    check(t.manifest != manifest_before, "the ledger was not rewritten by the promotion");
    int ix_rows = 0;
    check(index_says(t.nvme + "/bank_h1.bank128", tier_hint, ix_rows) && tier_hint == "nvme" && ix_rows == 3,
          "the index beside the promoted bank does not say nvme/3 rows (" + tier_hint + "/" +
              std::to_string(ix_rows) + ")");
    check(bank_is_sound(t.nvme + "/bank_h1.bank128", err), "the promoted pair does not audit: " + err);
    // The rows that were refused are the whole point: they answer now, out of the working drive, byte for byte.
    std::vector<unsigned char> got;
    for (int e = 0; e <= 2; ++e) {
        check(!row_refused(kBase + e), "row " + std::to_string(e) + " is still refused after the promotion");
        check(fill_row(e, got, why), "row " + std::to_string(e) + " does not answer after the promotion: " + why);
        check(got == expected_row(s, e), "row " + std::to_string(e) + "'s bytes changed on the way to the drive");
    }
    check(fill_row(6, got, why) && got == expected_row(s, 6), "the bank that was already answering changed");
    check(l4stage::run_pending() == 0, "a settled book still found work");
    return fails;
}

// 3 -- a StageGroup is one promotion or none at all.
static int case_group_all_or_nothing() {
    ::setenv("FNX_L5_STAGE", "1", 1);
    ::setenv("FNX_L5_STAGE_FLOOR_MIB", "1", 1);
    Tree t;
    make_dirs(t);
    Src s;
    src_fill(s);
    std::string err, why;
    // Two banks over one row_base: an expert too wide for a single 128 MiB bank (design 6-5).
    const BankSpec specs[] = {{"bank_a.bank128", "nvme", kBase, 6, 7},
                              {"bank_h1.bank128", "hdd", kBase, 0, 2},
                              {"bank_h2.bank128", "hdd", kBase, 3, 5}};
    if (!build_tree(t, s, std::vector<BankSpec>(specs, specs + 3), err)) {
        check(false, "fixture: " + err);
        return fails;
    }
    ::setenv("FNX_L4_CATALOG", t.manifest.c_str(), 1);
    ::setenv("FNX_L4_BANK_FILL", "1", 1);
    ::setenv("FNX_L4_PF_BANK", "1", 1);
    if (!boot(t, why)) {
        check(false, "boot: " + why);
        return fails;
    }
    check(describe_layer(why), "layer 47 was not describable: " + why);
    std::string manifest_before;
    if (!slurp(t.manifest, manifest_before)) {
        check(false, "cannot read the ledger back");
        return fails;
    }
    // One member of the group is no longer the size the ledger wrote down.
    const std::string h2 = t.hdd + "/bank_h2.bank128";
    if (::truncate(h2.c_str(), (off_t) (100 * kMib)) != 0) {
        check(false, "cannot shrink the platter's " + h2);
        return fails;
    }
    bind_desk_hooks();
    ask(kBase, 3);
    check(l4stage::run_pending() == 0, "a group with a wrong-sized member promoted anyway");
    l4stage::Counters& k = l4stage::c();
    check(k.groups.load() == 1, "the refused group was not counted as a group");
    check(k.promoted.load() == 0, "a refused group promoted");
    check(k.refused.load() == 1 && k.refused_crc.load() == 1 && k.refused_disk.load() == 0 &&
              k.refused_cap.load() == 0,
          "the size refusal landed in the wrong bucket (crc " + std::to_string(k.refused_crc.load()) + " disk " +
              std::to_string(k.refused_disk.load()) + " cap " + std::to_string(k.refused_cap.load()) + ")");
    std::string manifest_after;
    check(slurp(t.manifest, manifest_after) && manifest_after == manifest_before,
          "a refused group touched the ledger");
    check(live_gen() == 0, "a refused group moved the generation (" + std::to_string(live_gen()) + ")");
    check(listing(t.nvme).size() == 2, "a refused group left files on the working drive: " + joined(listing(t.nvme)));
    check(!any_tmp(t.nvme), "a refused group left a .tmp: " + joined(listing(t.nvme)));
    check(row_refused(kBase + 3) && row_refused(kBase), "the refused rows stopped being refused");
    check(l4stage::run_pending() == 0 && k.groups.load() == 1, "a refused key retried before its backoff");
    // Put the member back and ask again: the same two banks land together, or not at all.
    const std::vector<Cut> rows = [&]() {
        std::vector<Cut> v;
        for (int e = 3; e <= 5; ++e) v.push_back(Cut{e, wide_row(s, e)});
        return v;
    }();
    if (!cut_bank(h2, t.model_id, "hdd", kBase, rows, err)) {
        check(false, "cannot re-cut " + h2 + ": " + err);
        return fails;
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(2100));
    ask(kBase, 3);
    check(l4stage::run_pending() == 1, "the fixed group did not promote");
    check(k.promoted.load() == 1, "the fixed group did not land");
    check(k.bytes.load() == (unsigned long long) (2 * kBankBytes),
          "the group moved " + std::to_string(k.bytes.load() / kMib) + " MiB instead of both banks");
    check(k.rows.load() == 6, "the group answered for " + std::to_string(k.rows.load()) + " rows, not 6");
    check(k.republished.load() == 1 && live_gen() == 1, "the landed group did not turn the generation over");
    check(listing(t.nvme).size() == 6, "the group did not leave exactly two pairs: " + joined(listing(t.nvme)));
    std::string tier_hint, path_knob;
    std::vector<unsigned char> got;
    for (const char* leaf : {"bank_h1.bank128", "bank_h2.bank128"}) {
        check(ledger_says(t.manifest, leaf, tier_hint, path_knob) && tier_hint == "nvme",
              std::string(leaf) + " is not exposed as nvme");
        check(bank_is_sound(t.nvme + "/" + leaf, err), std::string(leaf) + " does not audit: " + err);
    }
    for (int e = 0; e <= 5; ++e) {
        check(fill_row(e, got, why), "row " + std::to_string(e) + " does not answer after the group landed: " + why);
        check(got == expected_row(s, e), "row " + std::to_string(e) + "'s bytes are not the cut's");
    }
    check(!fill_row(6, got, why) || got == expected_row(s, 6), "the bank beside the group changed its bytes");
    return fails;
}

// 4 -- a check value that does not come back twice is a refusal, and the key backs off.
static int case_verify_fails_closed() {
    ::setenv("FNX_L5_STAGE", "1", 1);
    ::setenv("FNX_L5_STAGE_MIN", "1", 1);
    ::setenv("FNX_L5_STAGE_FLOOR_MIB", "1", 1);
    Tree t;
    make_dirs(t);
    Src s;
    src_fill(s);
    std::string err, why;
    const BankSpec specs[] = {{"bank_a.bank128", "nvme", kBase, 6, 7},
                              {"bank_h1.bank128", "hdd", kBase, 0, 2}};
    if (!build_tree(t, s, std::vector<BankSpec>(specs, specs + 2), err)) {
        check(false, "fixture: " + err);
        return fails;
    }
    ::setenv("FNX_L4_CATALOG", t.manifest.c_str(), 1);
    ::setenv("FNX_L4_BANK_FILL", "1", 1);
    ::setenv("FNX_L4_PF_BANK", "1", 1);
    if (!boot(t, why)) {
        check(false, "boot: " + why);
        return fails;
    }
    check(describe_layer(why), "layer 47 was not describable: " + why);
    std::string manifest_before;
    if (!slurp(t.manifest, manifest_before)) {
        check(false, "cannot read the ledger back");
        return fails;
    }
    // The size the ledger wrote down is still right; a byte inside a row is not. That is the case a drive answers
    // with a bit flipped, and it is why the copy is read back and folded a second time instead of trusted.
    const std::string h1 = t.hdd + "/bank_h1.bank128";
    unsigned char flip[1] = {0};
    const int fd = ::open(h1.c_str(), O_RDWR);
    if (fd < 0) {
        check(false, "cannot open " + h1);
        return fails;
    }
    if (::pread(fd, flip, 1, 4096) != 1) {
        ::close(fd);
        check(false, "cannot read a byte of " + h1);
        return fails;
    }
    flip[0] = (unsigned char) (flip[0] ^ 0xFF);
    const bool wrote = ::pwrite(fd, flip, 1, 4096) == 1;
    ::close(fd);
    if (!wrote) {
        check(false, "cannot write a byte of " + h1);
        return fails;
    }
    bind_desk_hooks();
    l4stage::Counters& k = l4stage::c();
    // Five asks, five refusals, and the backoff between them (2 s, 4 s, 6 s, 8 s), and the fifth one is the key
    // being parked rather than a drive being hammered.
    long long waited = 0;
    for (int round = 1; round <= 5; ++round) {
        ask(kBase, 1);
        l4stage::run_pending();
        check(k.groups.load() == round, "the " + std::to_string(round) + "th ask did not run a group");
        check(k.refused.load() == round && k.refused_crc.load() == round,
              "round " + std::to_string(round) + " did not refuse as a check-value failure (refused " +
                  std::to_string(k.refused.load()) + " crc " + std::to_string(k.refused_crc.load()) + ")");
        check(k.promoted.load() == 0 && live_gen() == 0, "a bank that failed its check value was exposed");
        check(listing(t.nvme).size() == 2 && !any_tmp(t.nvme),
              "a failed copy left a file behind: " + joined(listing(t.nvme)));
        std::string now;
        check(slurp(t.manifest, now) && now == manifest_before, "a failed copy rewrote the ledger");
        check(k.retried.load() == (round >= 5 ? 1 : 0),
              "the parked key is not counted at five refusals (" + std::to_string(k.retried.load()) + ")");
        if (round < 5) {
            const long long back = 2000LL * round + 100;
            std::this_thread::sleep_for(std::chrono::milliseconds(back));
            waited += back;
        }
    }
    check(waited >= 14000, "the fixture did not actually sit through the backoff (" + std::to_string(waited) + " ms)");
    // And the run the refusals happened in is the run it always was: the refused rows keep refusing with the same
    // reason in the same column, and the bank that answers keeps answering.
    std::vector<unsigned char> got;
    check(!fill_row(0, got, why), "a platter row answered while its copy was failing");
    check(l4bank::counts().crc == 0 && l4bank::counts().width == 0 && l4bank::counts().name == 0,
          "a staging refusal invented a hot-path reason");
    check(fill_row(6, got, why) && got == expected_row(s, 6), "the refusals moved the row that was answering");
    return fails;
}

// 5 -- the book counts banks, drops the coldest key, and leaves a cold one alone.
static int case_job_book_accounting() {
    ::setenv("FNX_L5_STAGE", "1", 1);
    ::setenv("FNX_L5_STAGE_MIN", "2", 1);
    ::setenv("FNX_L5_STAGE_FLOOR_MIB", "1", 1);
    Tree t;
    make_dirs(t);
    Src s;
    src_fill(s);
    std::string err, why;
    const BankSpec specs[] = {{"bank_a.bank128", "nvme", kBase, 6, 7},
                              {"bank_h1.bank128", "hdd", kBase, 0, 2}};
    if (!build_tree(t, s, std::vector<BankSpec>(specs, specs + 2), err)) {
        check(false, "fixture: " + err);
        return fails;
    }
    ::setenv("FNX_L4_CATALOG", t.manifest.c_str(), 1);
    ::setenv("FNX_L4_BANK_FILL", "1", 1);
    ::setenv("FNX_L4_PF_BANK", "1", 1);
    if (!boot(t, why)) {
        check(false, "boot: " + why);
        return fails;
    }
    l4stage::Counters& k = l4stage::c();
    // Sixteen keys that all start their probe at the same record, so the window is full on the seventeenth. The
    // ledger has two assets, so every one of these names a bank the table does not hold -- the point here is the
    // book, not the copy.
    for (int i = 0; i < 16; ++i) l4stage::ear(1ULL + 64ULL * (unsigned long long) i, (unsigned long long) i + 1, 1);
    check(k.asked.load() == 16, "the window did not hold sixteen keys (" + std::to_string(k.asked.load()) + ")");
    check(k.dropped.load() == 0, "a key was dropped before the window was full");
    l4stage::ear(1ULL + 64ULL * 3ULL, 4, 1);   // an ask for a key the book already holds
    check(k.asked.load() == 16 && k.dropped.load() == 0,
          "a repeat ask made a second record (asked " + std::to_string(k.asked.load()) + ")");
    l4stage::ear(1ULL + 64ULL * 16ULL, 17, 1);   // the seventeenth: the coldest key leaves
    check(k.dropped.load() == 1, "a full window did not drop one key (" + std::to_string(k.dropped.load()) + ")");
    check(k.asked.load() == 17, "the full window counted the replacement twice (" +
                                    std::to_string(k.asked.load()) + ")");
    // The key that reached the threshold names an asset this ledger does not hold: stale, counted as skipped, and
    // nothing else happens -- no copy, no ledger byte, no generation.
    l4stage::run_pending();   // a skip is not a promotion: the book is drained, and run_pending answers 0
    check(k.groups.load() >= 1, "the key at the threshold was never looked at");
    check(k.skipped.load() >= 1 && k.promoted.load() == 0,
          "a stale key did something other than skip (skipped " + std::to_string(k.skipped.load()) + " promoted " +
              std::to_string(k.promoted.load()) + ")");
    check(live_gen() == 0 && listing(t.nvme).size() == 2, "a skipped key moved the run");
    return fails;
}

// 6 -- the quota hands bytes back rather than failing, and statvfs says when there is no room at all.
static int case_quota_lru_and_floor() {
    ::setenv("FNX_L5_STAGE", "1", 1);
    ::setenv("FNX_L5_STAGE_QUOTA_MIB", "128", 1);   // one bank of working drive, and no more
    ::setenv("FNX_L5_STAGE_FLOOR_MIB", "1", 1);
    Tree t;
    make_dirs(t);
    Src s;
    src_fill(s);
    std::string err, why;
    // Two StageGroups: one over layer 47's rows, one over layer 46's.
    const BankSpec specs[] = {{"bank_a.bank128", "nvme", kBase, 6, 7},
                              {"bank_h1.bank128", "hdd", kBase, 0, 2},
                              {"bank_h3.bank128", "hdd", kBase2, 0, 2}};
    if (!build_tree(t, s, std::vector<BankSpec>(specs, specs + 3), err)) {
        check(false, "fixture: " + err);
        return fails;
    }
    ::setenv("FNX_L4_CATALOG", t.manifest.c_str(), 1);
    ::setenv("FNX_L4_BANK_FILL", "1", 1);
    ::setenv("FNX_L4_PF_BANK", "1", 1);
    if (!boot(t, why)) {
        check(false, "boot: " + why);
        return fails;
    }
    check(describe_layer(why), "layer 47 was not describable: " + why);
    bind_desk_hooks();
    l4stage::Counters& k = l4stage::c();
    ask(kBase, 3);
    check(l4stage::run_pending() == 1, "the first bank did not promote");
    check(k.evicted.load() == 0, "the first promotion evicted something");
    std::vector<unsigned char> got;
    check(fill_row(0, got, why) && got == expected_row(s, 0), "the first promoted row does not answer");
    // The second group does not fit under the ceiling, so the coldest staged bank goes back before the copy is
    // written -- and its rows refuse again exactly the way they refused before it was ever promoted.
    ask(kBase2, 3);
    check(l4stage::run_pending() == 1, "the second bank did not promote under the quota");
    check(k.evicted.load() == 1, "the quota did not hand a bank back (" + std::to_string(k.evicted.load()) + ")");
    check(k.evicted_bytes.load() == (unsigned long long) kBankBytes,
          "the eviction handed back " + std::to_string(k.evicted_bytes.load() / kMib) + " MiB");
    check(k.promoted.load() == 2, "the second group did not land (promoted " + std::to_string(k.promoted.load()) +
                                      ")");
    check(k.republished.load() == 3 && live_gen() == 3,
          "the eviction and the promotion did not both turn the table over (republish " +
              std::to_string(k.republished.load()) + " gen " + std::to_string(live_gen()) + ")");
    std::vector<std::string> have = listing(t.nvme);
    check(have.size() == 4, "the working drive does not hold exactly one pair plus the original: " + joined(have));
    std::string tier_hint, path_knob;
    check(ledger_says(t.manifest, "bank_h1.bank128", tier_hint, path_knob) && tier_hint == "hdd" &&
              path_knob == "${L4S_hdd}/bank_h1.bank128",
          "the evicted bank is not back on the platter in the ledger (" + tier_hint + " / " + path_knob + ")");
    check(ledger_says(t.manifest, "bank_h3.bank128", tier_hint, path_knob) && tier_hint == "nvme",
          "the second bank is not exposed as nvme");
    check(!exists(t.nvme + "/bank_h1.bank128") && !exists(t.nvme + "/bank_h1.bank128" + book::IDX_SUFFIX),
          "the evicted bank's files are still on the working drive");
    check(exists(t.hdd + "/bank_h1.bank128"), "the eviction ate the archive copy it went back to");
    check(!row_refused(kBase2), "the promoted row of the second group is still refused");
    ask(kBase, 1);
    check(row_refused(kBase), "an evicted row stopped refusing: back to exactly the behaviour before it was promoted");
    check(bank_is_sound(t.nvme + "/bank_h3.bank128", err), "the bank that stayed does not audit: " + err);
    // A floor the drive cannot meet is a refusal before a byte is written, and it must not evict anything on the way.
    std::string manifest_before;
    check(slurp(t.manifest, manifest_before), "cannot read the ledger back");
    ::setenv("FNX_L5_STAGE_FLOOR_MIB", "999999999", 1);
    ask(kBase, 3);
    const int evicted_before = (int) k.evicted.load();
    check(l4stage::run_pending() == 0, "a floor the drive cannot meet promoted anyway");
    check(k.refused_cap.load() >= 1, "the floor refusal did not land in the cap bucket");
    check((int) k.evicted.load() == evicted_before, "the floor refusal evicted something first");
    std::string manifest_after;
    check(slurp(t.manifest, manifest_after) && manifest_after == manifest_before,
          "the floor refusal rewrote the ledger");
    check(listing(t.nvme).size() == 4 && !any_tmp(t.nvme), "the floor refusal left the drive in another state: " +
                                                               joined(listing(t.nvme)));
    return fails;
}

// 7 -- threads read rows while a bank is copied, verified, renamed, published and swapped under them.
static std::atomic<int> bad_bytes{0};
static std::atomic<int> fell_back{0};
static std::atomic<long long> filled{0};
static std::atomic<bool> stop_reading{false};
static std::vector<unsigned char> g_want[kNexp];

// The experts this fixture's ledger actually names: three on the platter this case moves, two already on the drive.
static const int kLedgerExperts[] = {0, 1, 2, 6, 7};
static const int kLedgerN = (int) (sizeof(kLedgerExperts) / sizeof(kLedgerExperts[0]));

static void reader_thread(int seed) {
    for (int pass = 0; pass < 900 && !stop_reading.load(std::memory_order_acquire); ++pass) {
        for (int k = seed % 3; k < kLedgerN; k += (seed % 2) ? 1 : 2) {
            const int e = kLedgerExperts[k];
            std::vector<unsigned char> got;
            std::string why;
            if (!fill_row(e, got, why)) {
                fell_back.fetch_add(1);
                continue;
            }
            filled.fetch_add(1);
            if (got != g_want[e]) bad_bytes.fetch_add(1);
        }
    }
}

static int case_threads_read_while_staging() {
    ::setenv("FNX_L5_STAGE", "1", 1);
    ::setenv("FNX_L5_STAGE_MIN", "1", 1);
    ::setenv("FNX_L5_STAGE_FLOOR_MIB", "1", 1);
    Tree t;
    make_dirs(t);
    Src s;
    src_fill(s);
    std::string err, why;
    const BankSpec specs[] = {{"bank_a.bank128", "nvme", kBase, 6, 7},
                              {"bank_h1.bank128", "hdd", kBase, 0, 2}};
    if (!build_tree(t, s, std::vector<BankSpec>(specs, specs + 2), err)) {
        check(false, "fixture: " + err);
        return fails;
    }
    ::setenv("FNX_L4_CATALOG", t.manifest.c_str(), 1);
    ::setenv("FNX_L4_BANK_FILL", "1", 1);
    ::setenv("FNX_L4_PF_BANK", "1", 1);
    if (!boot(t, why)) {
        check(false, "boot: " + why);
        return fails;
    }
    check(describe_layer(why), "layer 47 was not describable: " + why);
    std::vector<unsigned char> got;
    // The reference is built before any thread exists: threads that lazily share a half-built fixture are a race in
    // the test, not an answer about the tier.
    for (int k = 0; k < kLedgerN; ++k) g_want[kLedgerExperts[k]] = expected_row(s, kLedgerExperts[k]);
    check(fill_row(6, got, why) && got == g_want[6], "the nvme row has no reference");
    check(!fill_row(0, got, why), "the platter row answered before the promotion");
    ask(kBase, 1);   // one ask is enough to put the bank on the book with MIN=1
    l4stage::bind_republish(&test_republish);
    l4stage::start();   // the real worker, this case: a copy that lands while readers are going through the line
    check(l4stage::worker_live(), "the worker did not start behind both doors");
    const l4bank::Counts before = l4bank::snapshot();
    std::vector<std::thread> threads;
    for (int k = 0; k < 6; ++k) threads.emplace_back(reader_thread, k);
    const long long deadline = l4stage::now_ms() + 20000;
    while (l4stage::c().promoted.load() == 0 && l4stage::now_ms() < deadline &&
           !stop_reading.load(std::memory_order_acquire))
        std::this_thread::sleep_for(std::chrono::milliseconds(25));
    check(l4stage::c().promoted.load() == 1, "the worker never promoted while the threads were reading");
    check(live_gen() == 1, "the promotion the threads lived through did not move the generation");
    std::this_thread::sleep_for(std::chrono::milliseconds(200));
    stop_reading.store(true);
    for (std::size_t k = 0; k < threads.size(); ++k) threads[k].join();
    l4stage::stop_worker();
    check(!l4stage::worker_live(), "the worker did not stop when it was asked to");

    const l4bank::Counts now = l4bank::snapshot();
    const l4bank::Counts d = l4bank::since(now, before);
    check(bad_bytes.load() == 0, "a thread read " + std::to_string(bad_bytes.load()) +
                                     " wrong row(s) across a promotion and a swap");
    check(filled.load() + fell_back.load() > 200, "the threads asked too little to prove anything (filled " +
                                                      std::to_string(filled.load()) + ", fell back " +
                                                      std::to_string(fell_back.load()) + ")");
    // The twelve columns still add up with a copy running through the middle of them: every row either came out of a
    // bank or went to the model's own mapping with exactly one reason named, and the only reason allowed here is the
    // one the tier itself owns.
    check(d.gguf == d.archive + d.no_entry + d.open + d.width + d.name + d.delta + d.crc,
          "a refusal and its accounting disagree (gguf " + std::to_string(d.gguf) + " against reasons " +
              std::to_string(d.archive + d.no_entry + d.open + d.width + d.name + d.delta + d.crc) + ")");
    check(d.rows + d.gguf <= filled.load() + fell_back.load(),
          "the ledger counted more rows than were asked (rows " + std::to_string(d.rows) + " gguf " +
              std::to_string(d.gguf) + ")");
    check(d.rows >= 3, "the promoted rows never answered out of a bank (" + std::to_string(d.rows) + ")");
    check(d.no_entry == 0 && d.width == 0 && d.name == 0 && d.delta == 0 && d.crc == 0,
          "a hard refusal moved under a promotion (no_entry " + std::to_string(d.no_entry) + " width " +
              std::to_string(d.width) + " name " +
              std::to_string(d.name) + " delta " + std::to_string(d.delta) + " crc " + std::to_string(d.crc) + ")");
    // Everything the ledger names still answers, once, in one thread, after the worker is gone.
    for (int k = 0; k < kLedgerN; ++k) {
        const int e = kLedgerExperts[k];
        check(fill_row(e, got, why), "row " + std::to_string(e) + " does not answer after the worker stopped: " + why);
        check(got == g_want[e], "row " + std::to_string(e) + "'s bytes are not the cut's after the worker stopped");
    }
    check(listing(t.nvme).size() == 4 && !any_tmp(t.nvme), "the run left the working drive elsewhere: " +
                                                               joined(listing(t.nvme)));
    return fails;
}


// ================================================================== Step 5c's ten questions
// The gate, the pages, and the unlink that waits (docs/step5_dynamic_catalog_staging_design.md 11.5). Same one-case
// -per-process discipline as the seven above, because every one of these knobs is a pointer read once.
//
//    8  the phase gate holds a copy at its chunk boundaries while a window is decoding, and lets it go the moment the
//       window is quiet -- measured as a counter that moves in one half of the case and does not move in the other.
//    9  a witness nobody published is not a reason to wait: an engine that never sets the phase copies at full speed.
//   10  FNX_L5_STAGE_GATE_MAX_WAIT_MS is a ceiling, not a suggestion: hot forever, the bank still lands, and the job
//       book never drops the ask.
//   11  eight threads read rows across a two-phase eviction: nothing fails to open, and the file that left the drive
//       left only after the last reader came down.
//   12  Phase A that cannot rewrite the ledger unlinks nothing: the bank, its index, the ledger and the generation all
//       stand exactly where they were.
//   13  the drain's cost is the call count, so the count is asserted: one advise per 16 MiB slice, and the slice knob
//       moves the count the way the knob says it does.
//   14  FNX_L5_STAGE_DRAIN=0 asks the kernel for nothing at all.
//   15  the bank that just landed is not the victim this pass takes back, and the window's own arithmetic is checked
//       at its edges rather than assumed.
//   16  a queued unlink waits for a reference it can see, and goes the moment that reference is given back.
//   17  a `.bank128` no ledger names is counted and said in one line, and not deleted; a `.tmp` whose pid is gone is.

// A second StageGroup's platter bank, for the cases that need an eviction: layer 46's rows are never described in the
// arena, so they route (which is all an eviction asks) without ever being filled.
static const BankSpec kPairH1H3[] = {{"bank_a.bank128", "nvme", kBase, 6, 7},
                                     {"bank_h1.bank128", "hdd", kBase, 0, 2},
                                     {"bank_h3.bank128", "hdd", kBase2, 0, 2}};

// 8 -- the gate waits while a window is hot, and not while it is quiet.
static int case_gate_pauses_and_resumes() {
    ::setenv("FNX_L5_STAGE", "1", 1);
    ::setenv("FNX_L5_STAGE_FLOOR_MIB", "1", 1);
    ::setenv("FNX_L5_STAGE_GATE_MAX_WAIT_MS", "300", 1);   // bounded, so the case ends in seconds either way
    Tree t;
    make_dirs(t);
    Src s;
    src_fill(s);
    std::string err, why;
    if (!build_tree(t, s, std::vector<BankSpec>(kPairH1H3, kPairH1H3 + 3), err)) {
        check(false, "fixture: " + err);
        return fails;
    }
    ::setenv("FNX_L4_CATALOG", t.manifest.c_str(), 1);
    ::setenv("FNX_L4_BANK_FILL", "1", 1);
    ::setenv("FNX_L4_PF_BANK", "1", 1);
    if (!boot(t, why)) {
        check(false, "boot: " + why);
        return fails;
    }
    check(describe_layer(why), "layer 47 was not describable: " + why);
    bind_desk_hooks();
    check(l4stage::gate_armed(), "the phase gate is not on by default once the staging door is open (11.6-1 案 A)");
    l4stage::Counters& k = l4stage::c();

    // Quiet first: the same copy, the same chunk boundaries, and a gate that spends nothing on it.
    l4stage::set_phase(true);
    check(l4stage::phase_now() == 0, "a quiet window did not publish phase 0");
    ask(kBase, 3);
    const long long q0 = l4stage::now_ms();
    check(l4stage::run_pending() == 1, "the quiet pass did not promote");
    const long long q_ms = l4stage::now_ms() - q0;
    check(k.promoted.load() == 1, "the quiet pass did not count a promotion");
    check(k.gated.load() == 0 && k.gate_ms.load() == 0,
          "a quiet window made the gate wait (" + std::to_string(k.gated.load()) + " pauses, " +
              std::to_string(k.gate_ms.load()) + " ms)");
    std::vector<unsigned char> got;
    for (int e = 0; e <= 2; ++e)
        check(fill_row(e, got, why) && got == expected_row(s, e),
              "a gated copy changed row " + std::to_string(e) + "'s bytes");

    // Hot: the second group crosses the gate at every boundary past its first 4 MiB, and lands anyway.
    l4stage::set_phase(false);
    check(l4stage::phase_now() == 1, "a hot window did not publish phase 1");
    ask(kBase2, 3);
    const long long h0 = l4stage::now_ms();
    check(l4stage::run_pending() == 1, "the hot pass did not promote");
    const long long h_ms = l4stage::now_ms() - h0;
    check(k.promoted.load() == 2, "the hot pass did not land its bank (promoted " +
                                      std::to_string(k.promoted.load()) + ")");
    check(k.gated.load() > 0, "a hot window did not make the copy wait at a single chunk boundary");
    check(k.gate_ms.load() >= 300, "the gate did not spend its ceiling before sending (" +
                                       std::to_string(k.gate_ms.load()) + " ms)");
    check(h_ms > q_ms, "a gated copy was no slower than a quiet one (" + std::to_string(h_ms) + " ms against " +
                           std::to_string(q_ms) + " ms)");
    check(k.bytes.load() == 2ULL * kBankBytes, "the two banks are not two times 128 MiB (" +
                                                   std::to_string(k.bytes.load() / kMib) + " MiB)");
    check(k.dropped.load() == 0, "the gate made the job book drop an ask");
    // ... and quiet again: the third group would wait for nothing.
    l4stage::set_phase(true);
    const int gated_before = (int) k.gated.load();
    ask(kBase, 3);   // already promoted: rows that answer are not asks, and a gate with no copy cannot move
    check(l4stage::run_pending() == 0, "a settled key started a third group");
    check((int) k.gated.load() == gated_before, "a pass with no copy moved the gate counter");
    return fails;
}

// 9 -- nobody published the witness: the gate must not wait, and must not pretend it did.
static int case_gate_unknown_never_waits() {
    ::setenv("FNX_L5_STAGE", "1", 1);
    ::setenv("FNX_L5_STAGE_FLOOR_MIB", "1", 1);
    Tree t;
    make_dirs(t);
    Src s;
    src_fill(s);
    std::string err, why;
    const BankSpec specs[] = {{"bank_a.bank128", "nvme", kBase, 6, 7},
                              {"bank_h1.bank128", "hdd", kBase, 0, 2}};
    if (!build_tree(t, s, std::vector<BankSpec>(specs, specs + 2), err)) {
        check(false, "fixture: " + err);
        return fails;
    }
    ::setenv("FNX_L4_CATALOG", t.manifest.c_str(), 1);
    ::setenv("FNX_L4_BANK_FILL", "1", 1);
    ::setenv("FNX_L4_PF_BANK", "1", 1);
    if (!boot(t, why)) {
        check(false, "boot: " + why);
        return fails;
    }
    check(describe_layer(why), "layer 47 was not describable: " + why);
    bind_desk_hooks();
    check(l4stage::phase_now() == -1, "the witness did not start unpublished (-1)");
    ask(kBase, 3);
    const long long t0 = l4stage::now_ms();
    check(l4stage::run_pending() == 1, "an unpublished witness stopped the promotion");
    const long long took = l4stage::now_ms() - t0;
    l4stage::Counters& k = l4stage::c();
    check(k.promoted.load() == 1, "the copy did not land under an unknown phase");
    check(k.gated.load() == 0 && k.gate_ms.load() == 0,
          "an unknown phase made the gate wait, which is a wait nobody asked for (" +
              std::to_string(k.gated.load()) + " / " + std::to_string(k.gate_ms.load()) + " ms)");
    check(took < 5000, "an unknown-phase copy still cost " + std::to_string(took) + " ms of ceiling");
    std::vector<unsigned char> got;
    check(fill_row(0, got, why) && got == expected_row(s, 0), "the bank that landed under an unknown phase answers wrong");
    return fails;
}

// 10 -- hot forever: the ceiling is a ceiling, and the ask is never lost.
static int case_gate_max_wait_bounds() {
    ::setenv("FNX_L5_STAGE", "1", 1);
    ::setenv("FNX_L5_STAGE_FLOOR_MIB", "1", 1);
    ::setenv("FNX_L5_STAGE_GATE_MAX_WAIT_MS", "200", 1);
    Tree t;
    make_dirs(t);
    Src s;
    src_fill(s);
    std::string err, why;
    const BankSpec specs[] = {{"bank_a.bank128", "nvme", kBase, 6, 7},
                              {"bank_h1.bank128", "hdd", kBase, 0, 2}};
    if (!build_tree(t, s, std::vector<BankSpec>(specs, specs + 2), err)) {
        check(false, "fixture: " + err);
        return fails;
    }
    ::setenv("FNX_L4_CATALOG", t.manifest.c_str(), 1);
    ::setenv("FNX_L4_BANK_FILL", "1", 1);
    ::setenv("FNX_L4_PF_BANK", "1", 1);
    if (!boot(t, why)) {
        check(false, "boot: " + why);
        return fails;
    }
    check(describe_layer(why), "layer 47 was not describable: " + why);
    bind_desk_hooks();
    l4stage::set_phase(false);   // and it never comes back: a prompt that runs longer than any ceiling
    ask(kBase, 3);
    const long long t0 = l4stage::now_ms();
    check(l4stage::run_pending() == 1, "a gate with a spent ceiling refused the copy");
    const long long took = l4stage::now_ms() - t0;
    l4stage::Counters& k = l4stage::c();
    check(k.promoted.load() == 1, "a starved group never landed at all");
    check(k.refused.load() == 0, "a spent ceiling turned into a refusal (" + std::to_string(k.refused.load()) + ")");
    check(k.dropped.load() == 0, "a spent ceiling dropped the ask from the book");
    check(k.gate_ms.load() <= 220 && k.gate_ms.load() >= 200,
          "the gate spent " + std::to_string(k.gate_ms.load()) + " ms against a 200 ms ceiling");
    check(took < 10000, "the ceiling did not bound the wait: " + std::to_string(took) + " ms");
    std::vector<unsigned char> got;
    check(fill_row(0, got, why) && got == expected_row(s, 0), "a bank that landed past its ceiling answers wrong");
    return fails;
}

// 11 -- readers on the drive while the ledger sends a bank back to the platter.
static int case_evict_two_phase_no_enoent() {
    ::setenv("FNX_L5_STAGE", "1", 1);
    ::setenv("FNX_L5_STAGE_MIN", "1", 1);
    ::setenv("FNX_L5_STAGE_QUOTA_MIB", "128", 1);
    ::setenv("FNX_L5_STAGE_FLOOR_MIB", "1", 1);
    ::setenv("FNX_L5_STAGE_UNLINK_WAIT_MS", "60000", 1);   // long enough that no unlink here is ever forced
    Tree t;
    make_dirs(t);
    Src s;
    src_fill(s);
    std::string err, why;
    if (!build_tree(t, s, std::vector<BankSpec>(kPairH1H3, kPairH1H3 + 3), err)) {
        check(false, "fixture: " + err);
        return fails;
    }
    ::setenv("FNX_L4_CATALOG", t.manifest.c_str(), 1);
    ::setenv("FNX_L4_BANK_FILL", "1", 1);
    ::setenv("FNX_L4_PF_BANK", "1", 1);
    if (!boot(t, why)) {
        check(false, "boot: " + why);
        return fails;
    }
    check(describe_layer(why), "layer 47 was not describable: " + why);
    for (int k = 0; k < kLedgerN; ++k) g_want[kLedgerExperts[k]] = expected_row(s, kLedgerExperts[k]);
    bind_desk_hooks();
    l4stage::Counters& k = l4stage::c();
    std::vector<unsigned char> got;
    ask(kBase, 1);
    check(l4stage::run_pending() == 1, "the first bank did not promote");
    check(fill_row(0, got, why) && got == g_want[0], "the first promoted row has no reference");
    const l4bank::Counts before = l4bank::snapshot();

    std::vector<std::thread> threads;
    for (int q = 0; q < 6; ++q) threads.emplace_back(reader_thread, q);
    const long long warm = l4stage::now_ms() + 4000;
    while (filled.load() < 40 && l4stage::now_ms() < warm && !stop_reading.load(std::memory_order_acquire))
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
    // The eviction, with readers on the row of the bank being sent back. 300 ms of it: long enough that a thread
    // halfway through a fill is a certainty rather than a hope, short enough that the case is over in seconds.
    ask(kBase2, 1);
    check(l4stage::run_pending() >= 1, "the second bank did not promote and evict under readers");
    check(k.evicted.load() >= 1, "the quota did not hand a bank back under readers");
    check(k.unlinked.load() >= 1,
          "an eviction that queued nothing is Step 5b's unlink-first, not 5c's two phases (unlinked " +
              std::to_string(k.unlinked.load()) + ")");
    std::this_thread::sleep_for(std::chrono::milliseconds(300));
    stop_reading.store(true);
    for (std::size_t q = 0; q < threads.size(); ++q) threads[q].join();

    const l4bank::Counts now = l4bank::snapshot();
    const l4bank::Counts d = l4bank::since(now, before);
    check(bad_bytes.load() == 0, "a reader took " + std::to_string(bad_bytes.load()) +
                                     " wrong row(s) across a two-phase eviction");
    check(d.open == 0, "a reader opened a bank that had already been unlinked: the " +
                           std::to_string(d.open) + " column moved, which is the window 5c exists to close");
    check(d.gguf == d.archive + d.no_entry + d.open + d.width + d.name + d.delta + d.crc,
          "a refusal and its accounting disagree (gguf " + std::to_string(d.gguf) + " against reasons " +
              std::to_string(d.archive + d.no_entry + d.open + d.width + d.name + d.delta + d.crc) + ")");
    check(d.width == 0 && d.name == 0 && d.crc == 0 && d.delta == 0,
          "a hard refusal moved under the eviction (width " + std::to_string(d.width) + " name " +
              std::to_string(d.name) + " crc " + std::to_string(d.crc) + " delta " + std::to_string(d.delta) + ")");
    check(filled.load() > 40, "the readers asked too little to prove anything (" + std::to_string(filled.load()) + ")");
    // With every reader gone, the queue is the only thing left waiting: one more pass for anything the readers
    // re-asked, then the reap, and the drive has to agree with the ledger line for line. Threads make the number of
    // promotions and evictions a matter of timing; the agreement below is not.
    while (l4stage::run_pending() > 0) { }
    l4stage::reap_pending();
    check(k.unlinked.load() >= 1, "no queued payload ever went (unlinked " + std::to_string(k.unlinked.load()) +
                                      ", pending " + std::to_string(l4stage::pending_count()) + ")");
    check(k.unlink_forced.load() == 0, "an unlink went past its window with 60 seconds still to wait");
    check(l4stage::pending_count() == 0, "the queue did not empty once the window closed");
    check(!any_tmp(t.nvme), "a .tmp survived the run: " + joined(listing(t.nvme)));
    check(exists(t.hdd + "/bank_h1.bank128") && exists(t.hdd + "/bank_h3.bank128"),
          "a promotion or an eviction ate the archive it was supposed to leave alone");
    {
        tier::Manifest man;
        if (!tier::load_manifest(t.manifest, man, err)) {
            check(false, "the run's own ledger does not load: " + err);
        } else {
            for (std::size_t q = 0; q < man.assets.size(); ++q) {
                const tier::Asset& x = man.assets[q];
                std::string payload, e2;
                if (!x.bank_path(payload, e2)) {
                    check(false, "asset " + x.path_knob + " does not resolve: " + e2);
                    continue;
                }
                // A promoted bank keeps its platter twin -- a promotion never eats the archive -- so the only thing
                // this walk can insist on is that the drive the ledger names holds the pair it names.
                const bool here = exists(payload);
                check(here, "the ledger names " + x.path_knob + " (" + x.tier_hint +
                                ") and the file is not where it says");
                check(!here || exists(payload + book::IDX_SUFFIX),
                      "the ledger names " + x.path_knob + " and its index is not beside it");
            }
        }
    }
    // Whatever the timing did, the row the readers were on answers one of two ways and both are honest: out of a
    // bank on the working drive, or with the archive refusal the tier has always printed.
    std::vector<unsigned char> after;
    const bool refused = row_refused(kBase2);
    const bool answered = fill_row(0, after, why) && after == g_want[0];
    check(refused || answered, "a row after the eviction neither refused cleanly nor answered from a bank");
    return fails;
}

// 12 -- Phase A refused: the ledger was written by somebody else, so nothing else may move.
static int case_evict_phase_a_refusal_keeps_bytes() {
    ::setenv("FNX_L5_STAGE", "1", 1);
    ::setenv("FNX_L5_STAGE_MIN", "1", 1);
    ::setenv("FNX_L5_STAGE_QUOTA_MIB", "128", 1);
    ::setenv("FNX_L5_STAGE_FLOOR_MIB", "1", 1);
    Tree t;
    make_dirs(t);
    Src s;
    src_fill(s);
    std::string err, why;
    if (!build_tree(t, s, std::vector<BankSpec>(kPairH1H3, kPairH1H3 + 3), err)) {
        check(false, "fixture: " + err);
        return fails;
    }
    ::setenv("FNX_L4_CATALOG", t.manifest.c_str(), 1);
    ::setenv("FNX_L4_BANK_FILL", "1", 1);
    ::setenv("FNX_L4_PF_BANK", "1", 1);
    if (!boot(t, why)) {
        check(false, "boot: " + why);
        return fails;
    }
    check(describe_layer(why), "layer 47 was not describable: " + why);
    bind_desk_hooks();
    l4stage::Counters& k = l4stage::c();
    ask(kBase, 1);
    check(l4stage::run_pending() == 1, "the first bank did not promote");
    const std::string staged = t.nvme + "/bank_h1.bank128";
    const std::string staged_idx = staged + book::IDX_SUFFIX;

    // Somebody else's hand on the ledger: bank_h1's line is taken out from under the worker's feet, so the merge this
    // eviction wants has no line to merge into. 5b had already unlinked the pair by then; 5c has touched nothing.
    tier::Manifest man;
    if (!tier::load_manifest(t.manifest, man, err)) {
        check(false, "fixture manifest: " + err);
        return fails;
    }
    bool moved = false;
    for (std::size_t q = 0; q < man.assets.size(); ++q) {
        if (man.assets[q].path_knob != "${L4S_nvme}/bank_h1.bank128") continue;
        man.assets.erase(man.assets.begin() + (long) q);
        moved = true;
        break;
    }
    check(moved, "the fixture ledger does not name the staged bank the way the worker sees it");
    if (!tier::write_manifest(t.manifest, man, err)) {
        check(false, "cannot rewrite the fixture ledger: " + err);
        return fails;
    }
    std::string ledger_before, payload_before, idx_before;
    check(slurp(t.manifest, ledger_before) && slurp(staged, payload_before) && slurp(staged_idx, idx_before),
          "cannot read the three witnesses before the refusal");
    const unsigned long long crc_before = fold_bank(staged, kBankBytes);
    unsigned long long size_before = 0;
    long long mtime_before = 0;
    check(stat_as(staged, size_before, mtime_before), "cannot stamp the staged payload");
    const unsigned long long gen_before = live_gen();

    ask(kBase2, 1);
    const int done = l4stage::run_pending();
    check(done == 0, "an eviction whose ledger line had moved anyway promoted the second bank");
    check(k.evicted.load() == 0, "a refused Phase A still counted the bank as evicted (" +
                                     std::to_string(k.evicted.load()) + ")");
    check(k.unlinked.load() == 0 && l4stage::pending_count() == 0,
          "a refused Phase A unlinked or queued something (unlinked " + std::to_string(k.unlinked.load()) +
              ", pending " + std::to_string(l4stage::pending_count()) + ")");
    std::string ledger_after, payload_after, idx_after;
    check(slurp(t.manifest, ledger_after) && ledger_after == ledger_before,
          "the refusal rewrote the ledger it was not allowed to write");
    check(slurp(staged, payload_after) && payload_after == payload_before,
          "the refusal touched the staged payload it was not allowed to touch");
    check(slurp(staged_idx, idx_after) && idx_after == idx_before, "the refusal touched the staged index");
    check(fold_bank(staged, kBankBytes) == crc_before, "the staged bank's bytes changed under a refused eviction");
    unsigned long long size_after = 0;
    long long mtime_after = 0;
    check(stat_as(staged, size_after, mtime_after) && size_after == size_before && mtime_after == mtime_before,
          "the staged bank's stamp changed under a refused eviction");
    check(live_gen() == gen_before, "a refused eviction turned the generation over anyway");
    check(k.refused.load() >= 1, "the refusal was not counted at all");
    return fails;
}

// 13 -- advise is a call, and a call is the cost: the count is the contract.
static int case_drain_calls_are_counted() {
    ::setenv("FNX_L5_STAGE", "1", 1);
    ::setenv("FNX_L5_STAGE_FLOOR_MIB", "1", 1);
    ::setenv("FNX_L5_STAGE_DRAIN_SLICE_MIB", "16", 1);
    Tree t;
    make_dirs(t);
    Src s;
    src_fill(s);
    std::string err, why;
    if (!build_tree(t, s, std::vector<BankSpec>(kPairH1H3, kPairH1H3 + 3), err)) {
        check(false, "fixture: " + err);
        return fails;
    }
    ::setenv("FNX_L4_CATALOG", t.manifest.c_str(), 1);
    ::setenv("FNX_L4_BANK_FILL", "1", 1);
    ::setenv("FNX_L4_PF_BANK", "1", 1);
    if (!boot(t, why)) {
        check(false, "boot: " + why);
        return fails;
    }
    check(describe_layer(why), "layer 47 was not describable: " + why);
    bind_desk_hooks();
    l4stage::Counters& k = l4stage::c();
    check(l4stage::drain_armed(), "the drain is not on by default once the staging door is open (11.6-1 案 A)");
    check(l4stage::drain_slice_bytes() == 16ULL * kMib, "the slice knob did not land on 16 MiB");
    ask(kBase, 3);
    check(l4stage::run_pending() == 1, "the first bank did not promote");
    check(k.drain_src_calls.load() == 8,
          "one 128 MiB bank at a 16 MiB slice is eight advises, not " +
              std::to_string(k.drain_src_calls.load()));
    check(k.drain_src_bytes.load() == (unsigned long long) kBankBytes,
          "the drain handed back " + std::to_string(k.drain_src_bytes.load() / kMib) + " MiB for one bank");
    check(k.drain_shelf_calls.load() == 0, "the shelf side was advised on a run that evicted nothing");
    std::vector<unsigned char> got;
    check(fill_row(0, got, why) && got == expected_row(s, 0),
          "a drained platter copy changed the bytes the row answers with");

    // A slice that does not divide the bank: the tail of the file still has to be handed back, or the last 3 MiB of
    // every promotion stays in the page cache and the count says so. 5 MiB is 25 whole slices and one tail.
    ::setenv("FNX_L5_STAGE_DRAIN_SLICE_MIB", "5", 1);
    check(l4stage::drain_slice_bytes() == 5ULL * kMib, "the slice knob is read inside the door, not frozen at boot");
    ask(kBase2, 3);
    check(l4stage::run_pending() == 1, "the second bank did not promote");
    check(k.drain_src_calls.load() == 34,
          "two banks, 16 MiB then a 5 MiB slice, is 8 + 26 calls, not " +
              std::to_string(k.drain_src_calls.load()));
    check(k.drain_src_bytes.load() == 2ULL * kBankBytes,
          "the drain counted " + std::to_string(k.drain_src_bytes.load() / kMib) + " MiB for two banks");
    return fails;
}

// 14 -- off is off: no advise call reaches the kernel at all.
static int case_drain_off_is_silent() {
    ::setenv("FNX_L5_STAGE", "1", 1);
    ::setenv("FNX_L5_STAGE_FLOOR_MIB", "1", 1);
    ::setenv("FNX_L5_STAGE_DRAIN", "0", 1);
    Tree t;
    make_dirs(t);
    Src s;
    src_fill(s);
    std::string err, why;
    const BankSpec specs[] = {{"bank_a.bank128", "nvme", kBase, 6, 7},
                              {"bank_h1.bank128", "hdd", kBase, 0, 2}};
    if (!build_tree(t, s, std::vector<BankSpec>(specs, specs + 2), err)) {
        check(false, "fixture: " + err);
        return fails;
    }
    ::setenv("FNX_L4_CATALOG", t.manifest.c_str(), 1);
    ::setenv("FNX_L4_BANK_FILL", "1", 1);
    ::setenv("FNX_L4_PF_BANK", "1", 1);
    if (!boot(t, why)) {
        check(false, "boot: " + why);
        return fails;
    }
    check(describe_layer(why), "layer 47 was not describable: " + why);
    bind_desk_hooks();
    check(!l4stage::drain_armed(), "FNX_L5_STAGE_DRAIN=0 did not shut the drain");
    ask(kBase, 3);
    check(l4stage::run_pending() == 1, "a shut drain stopped the promotion");
    l4stage::Counters& k = l4stage::c();
    check(k.promoted.load() == 1, "the promotion did not land with the drain shut");
    check(k.drain_src_calls.load() == 0 && k.drain_src_bytes.load() == 0,
          "a shut drain still advised the platter (" + std::to_string(k.drain_src_calls.load()) + " calls, " +
              std::to_string(k.drain_src_bytes.load() / kMib) + " MiB)");
    check(k.drain_shelf_calls.load() == 0 && k.drain_shelf_bytes.load() == 0, "a shut drain advised the shelf");
    check(k.platter_bytes.load() == (unsigned long long) kBankBytes, "the copy itself changed with the drain shut");
    std::vector<unsigned char> got;
    check(fill_row(0, got, why) && got == expected_row(s, 0), "the row answers differently with the drain shut");
    return fails;
}

// 15 -- the window's own arithmetic, and the bank that just landed.
static int case_drain_keeps_a_landed_bank() {
    ::setenv("FNX_L5_STAGE", "1", 1);
    ::setenv("FNX_L5_STAGE_MIN", "1", 1);
    ::setenv("FNX_L5_STAGE_QUOTA_MIB", "128", 1);
    ::setenv("FNX_L5_STAGE_FLOOR_MIB", "1", 1);
    Tree t;
    make_dirs(t);
    Src s;
    src_fill(s);
    std::string err, why;
    if (!build_tree(t, s, std::vector<BankSpec>(kPairH1H3, kPairH1H3 + 3), err)) {
        check(false, "fixture: " + err);
        return fails;
    }
    ::setenv("FNX_L4_CATALOG", t.manifest.c_str(), 1);
    ::setenv("FNX_L4_BANK_FILL", "1", 1);
    ::setenv("FNX_L4_PF_BANK", "1", 1);
    if (!boot(t, why)) {
        check(false, "boot: " + why);
        return fails;
    }
    check(describe_layer(why), "layer 47 was not describable: " + why);
    bind_desk_hooks();
    l4stage::Counters& k = l4stage::c();
    check(l4stage::keep_bytes() == 128ULL * kMib, "the keep window is not one bank by default");

    // The arithmetic first, because the end-to-end shape below cannot separate 127 MiB from 129 MiB.
    {
        std::vector<l4stage::Evict> cands;
        l4stage::Evict a; a.payload = "a"; a.bytes = kBankBytes; a.touch = 100;
        l4stage::Evict b; b.payload = "b"; b.bytes = kBankBytes; b.touch = 200;
        l4stage::Evict cc; cc.payload = "c"; cc.bytes = kBankBytes; cc.touch = 300;
        cands.push_back(a); cands.push_back(b); cands.push_back(cc);   // oldest first, as make_room sorts them
        check(l4stage::keep_window_count(cands, 128ULL * kMib) == 1, "one bank of keep is not one candidate");
        check(l4stage::keep_window_count(cands, 256ULL * kMib) == 2, "two banks of keep are not two candidates");
        check(l4stage::keep_window_count(cands, 0) == 0, "a keep of 0 still protects something");
        check(l4stage::keep_window_count(cands, 384ULL * kMib) == 3, "a keep larger than the drive protects less");
        check(l4stage::keep_window_count(cands, 127ULL * kMib) == 0, "a keep one MiB short of a bank protects a bank");
        std::vector<l4stage::Evict> out;
        l4stage::pick_victims(cands, kBankBytes, out);
        check(out.size() == 1 && out[0].payload == "a",
              "the first victim is not the oldest (" + (out.empty() ? "none" : out[0].payload) + ")");
        out.clear();
        l4stage::pick_victims(cands, 256ULL * kMib, out);
        check(out.size() == 2 && out[0].payload == "a" && out[1].payload == "b",
              "two banks of need did not take the two oldest (got " + std::to_string(out.size()) + ")");
        out.clear();
        l4stage::pick_victims(cands, 384ULL * kMib, out);
        check(out.size() == 3, "a need larger than the window did not fall back into it (" +
                                   std::to_string(out.size()) + ")");
        std::vector<l4stage::Evict> none;
        std::vector<l4stage::Evict> nothing;
        l4stage::pick_victims(none, kBankBytes, nothing);
        check(nothing.empty(), "an empty candidate list produced a victim");
    }

    // And the shape it buys: the quota takes the coldest bank back, and the one that landed a moment ago stays.
    ask(kBase, 1);
    check(l4stage::run_pending() == 1, "the first bank did not promote");
    check(k.evicted.load() == 0 && k.drain_shelf_calls.load() == 0,
          "the first promotion took a bank back on a drive with room for one");
    ask(kBase2, 1);
    check(l4stage::run_pending() == 1, "the second bank did not promote under the quota");
    check(k.evicted.load() == 1, "the quota did not hand the coldest bank back (" +
                                     std::to_string(k.evicted.load()) + ")");
    check(exists(t.nvme + "/bank_h3.bank128"), "the bank that just landed is not on the working drive");
    check(!exists(t.nvme + "/bank_h1.bank128"), "the coldest bank is still on the working drive: " +
                                                    joined(listing(t.nvme)));
    check(k.drain_shelf_calls.load() == 0,
          "the shelf was advised with no pressure to advise it under (" +
              std::to_string(k.drain_shelf_calls.load()) + " calls)");
    std::string tier_hint, path_knob;
    check(ledger_says(t.manifest, "bank_h3.bank128", tier_hint, path_knob) && tier_hint == "nvme",
          "the landed bank is not what the ledger names");
    return fails;
}

// 16 -- a queued unlink waits for the reference it can see, and goes when the reference is given back.
static int case_pending_unlink_waits_then_goes() {
    ::setenv("FNX_L5_STAGE", "1", 1);
    ::setenv("FNX_L5_STAGE_MIN", "1", 1);
    ::setenv("FNX_L5_STAGE_QUOTA_MIB", "128", 1);
    ::setenv("FNX_L5_STAGE_FLOOR_MIB", "1", 1);
    ::setenv("FNX_L5_STAGE_UNLINK_WAIT_MS", "60000", 1);
    Tree t;
    make_dirs(t);
    Src s;
    src_fill(s);
    std::string err, why;
    if (!build_tree(t, s, std::vector<BankSpec>(kPairH1H3, kPairH1H3 + 3), err)) {
        check(false, "fixture: " + err);
        return fails;
    }
    ::setenv("FNX_L4_CATALOG", t.manifest.c_str(), 1);
    ::setenv("FNX_L4_BANK_FILL", "1", 1);
    ::setenv("FNX_L4_PF_BANK", "1", 1);
    if (!boot(t, why)) {
        check(false, "boot: " + why);
        return fails;
    }
    check(describe_layer(why), "layer 47 was not describable: " + why);
    bind_desk_hooks();
    l4stage::Counters& k = l4stage::c();
    ask(kBase, 1);
    check(l4stage::run_pending() == 1, "the first bank did not promote");
    std::vector<unsigned char> got;
    check(fill_row(0, got, why) && got == expected_row(s, 0), "the promoted row has no reference");
    // The lease the fill opened is still in the pool, and it is quiet -- a row that finished has given its reference
    // back. Pinning it is how this case says "a window is inside this file" without holding a thread open.
    const std::string staged = t.nvme + "/bank_h1.bank128";
    check(l4bank::path_quiet(staged), "a lease that has just answered a row still counts as a reader");
    check(l4bank::path_pin(staged), "no lease could be pinned for " + staged);
    check(!l4bank::path_quiet(staged), "a pinned lease did not count as a reader");

    const unsigned long long gen_before = live_gen();
    ask(kBase2, 1);
    check(l4stage::run_pending() == 1, "the second bank did not promote and evict");
    check(k.evicted.load() == 1, "the eviction is not counted");
    check(live_gen() > gen_before, "Phase A did not turn the generation over");
    check(exists(staged) && exists(staged + book::IDX_SUFFIX),
          "Phase B unlinked a payload with a reference on it: " + joined(listing(t.nvme)));
    check(l4stage::pending_count() == 1, "the eviction queued " + std::to_string(l4stage::pending_count()) +
                                             " entries and not exactly one");
    check(k.unlinked.load() == 0 && k.unlink_forced.load() == 0,
          "a reference was waited past rather than waited for (unlinked " + std::to_string(k.unlinked.load()) +
              ", forced " + std::to_string(k.unlink_forced.load()) + ")");
    std::string tier_hint, path_knob;
    check(ledger_says(t.manifest, "bank_h1.bank128", tier_hint, path_knob) && tier_hint == "hdd",
          "Phase A left the ledger naming the staged path (" + tier_hint + ")");
    check(row_refused(kBase), "a row the ledger put back on the platter stopped refusing");

    // The reference comes back, and the queue drains without a second thought.
    l4bank::path_unpin(staged);
    check(l4bank::path_quiet(staged), "the pinned reference was not given back");

    // ... but not before a third act, which is the one run/20261224's readers taught us: a window asks for the same
    // bank again, the worker copies it back, and `rename` puts a *new* inode at the path the queue is still holding.
    // A queue that only counts references deletes 128 MiB the current generation is reading; a queue that reads the
    // table it is about cancels, and the fresh bank survives. One pass does both: the re-promotion, then the reap at
    // its tail, with the older entry cancelled and the newer one earned.
    ask(kBase, 1);
    check(l4stage::run_pending() == 1, "a re-asked bank did not come back to the working drive");
    // three, not two: the bank, the one that took its place, and the one the third act asked back.
    check(k.promoted.load() == 3, "the re-promotion is not counted (promoted " +
                                      std::to_string(k.promoted.load()) + ")");
    check(k.evicted.load() == 2, "the re-promotion did not send the other bank back (evicted " +
                                     std::to_string(k.evicted.load()) + ")");
    check(exists(staged) && exists(staged + book::IDX_SUFFIX),
          "the queue unlinked the payload a later promotion had just landed: " + joined(listing(t.nvme)));
    check(k.unlink_cancelled.load() == 1,
          "a path the current table names again was not cancelled (" +
              std::to_string(k.unlink_cancelled.load()) + ")");
    check(k.unlinked.load() == 1, "the queue did not unlink the one file it was still entitled to (unlinked " +
                                      std::to_string(k.unlinked.load()) + ")");
    check(k.unlink_forced.load() == 0, "an unlink went on its timeout path with 60 seconds still to wait");
    check(l4stage::pending_count() == 0, "the queue did not empty: " + std::to_string(l4stage::pending_count()));
    check(!exists(t.nvme + "/bank_h3.bank128"), "the bank the second act landed is still on the drive: " +
                                                    joined(listing(t.nvme)));
    std::string tier_back, knob_back;
    check(ledger_says(t.manifest, "bank_h1.bank128", tier_back, knob_back) && tier_back == "nvme" &&
              knob_back == "${L4S_nvme}/bank_h1.bank128",
          "the re-promoted bank is not what the ledger names (" + tier_back + " / " + knob_back + ")");
    std::vector<unsigned char> again;
    check(fill_row(0, again, why) && again == expected_row(s, 0),
          "the bank the queue refused to delete does not answer its row byte for byte");
    check(exists(t.hdd + "/bank_h1.bank128") && exists(t.hdd + "/bank_h3.bank128"),
          "an archive copy went with one of the promotions");
    return fails;
}

// 17 -- a boot that finds something no ledger names: count it, say it, keep it.
static int case_boot_orphans_are_reported() {
    ::setenv("FNX_L5_STAGE", "1", 1);
    ::setenv("FNX_L5_STAGE_FLOOR_MIB", "1", 1);
    Tree t;
    make_dirs(t);
    Src s;
    src_fill(s);
    std::string err, why;
    const BankSpec specs[] = {{"bank_a.bank128", "nvme", kBase, 6, 7}};
    if (!build_tree(t, s, std::vector<BankSpec>(specs, specs + 1), err)) {
        check(false, "fixture: " + err);
        return fails;
    }
    ::setenv("FNX_L4_CATALOG", t.manifest.c_str(), 1);
    ::setenv("FNX_L4_BANK_FILL", "1", 1);
    ::setenv("FNX_L4_PF_BANK", "1", 1);
    if (!boot(t, why)) {
        check(false, "boot: " + why);
        return fails;
    }
    check(l4stage::orphans_armed(), "the orphan report is not on by default behind the staging door");
    const std::string stray = t.nvme + "/stray_orphan.bank128";
    const std::string stale = t.nvme + "/bank_a.bank128.tmp.999999999999.0";
    if (!put_sparse(stray, 4 * kMib) || !put_sparse(stale, 4096)) {
        check(false, "cannot plant the residue the boot is supposed to find");
        return fails;
    }
    l4stage::report_orphans();
    l4stage::Counters& k = l4stage::c();
    check(k.orphans.load() == 1, "the boot counted " + std::to_string(k.orphans.load()) + " orphan bank(s), not one");
    check(k.orphan_bytes.load() == 4ULL * kMib,
          "the orphan is counted as " + std::to_string(k.orphan_bytes.load() / kMib) + " MiB");
    check(k.stale_tmp.load() == 1, "the dead-pid .tmp is not counted (" + std::to_string(k.stale_tmp.load()) + ")");
    check(exists(stray), "the boot deleted the orphan it was only told to report (11.6-3 案 A)");
    check(exists(stray + book::IDX_SUFFIX) == false, "a payload with no index of its own counted as two");
    check(!exists(stale), "a .tmp whose pid is gone is still on the drive");
    check(exists(t.nvme + "/bank_a.bank128"), "the walk ate a bank the ledger does name");
    check(listing(t.nvme).size() == 3, "the working drive is not the named pair plus the orphan: " +
                                           joined(listing(t.nvme)));
    return fails;
}

// ------------------------------------------------------------------ the runner
struct Case {
    const char* name;
    int (*fn)();
    int min_stage_lines;
    int max_stage_lines;   // -1 is no upper bound
};

static const Case kCases[] = {
    {"off_is_nothing", case_off_is_nothing, 0, 0},
    {"threshold_then_promote", case_threshold_then_promote, 1, 1},
    {"group_all_or_nothing", case_group_all_or_nothing, 2, 2},
    {"verify_fails_closed", case_verify_fails_closed, 5, 5},
    {"job_book_accounting", case_job_book_accounting, 0, 0},
    {"quota_lru_and_floor", case_quota_lru_and_floor, 4, 4},
    {"threads_read_while_staging", case_threads_read_while_staging, 1, 3},
    // Step 5c (design 11.5). The upper bounds are the contract that a gate, a drain or a boot walk never prints
    // into a run that did not ask for it.
    {"gate_pauses_and_resumes", case_gate_pauses_and_resumes, 2, 2},
    {"gate_unknown_never_waits", case_gate_unknown_never_waits, 1, 1},
    {"gate_max_wait_bounds", case_gate_max_wait_bounds, 1, 1},
    // The upper bound is wider here on purpose: with MIN=1 and six readers, how many times a bank comes back and
    // goes again is a matter of timing. What the case checks is the end state and the accounting, not the count.
    {"evict_two_phase_no_enoent", case_evict_two_phase_no_enoent, 3, 8},
    {"evict_phase_a_refusal_keeps_bytes", case_evict_phase_a_refusal_keeps_bytes, 2, 2},
    {"drain_calls_are_counted", case_drain_calls_are_counted, 2, 2},
    {"drain_off_is_silent", case_drain_off_is_silent, 1, 1},
    {"drain_keeps_a_landed_bank", case_drain_keeps_a_landed_bank, 2, 3},
    {"pending_unlink_waits_then_goes", case_pending_unlink_waits_then_goes, 5, 5},
    {"boot_orphans_are_reported", case_boot_orphans_are_reported, 1, 1},
};

// The line's shape is part of the contract: a Gate C greps it, so the words it is built out of are checked here
// rather than left to a comment. Every l4stage: line names its verb, its ok, its detail, its cost, the generation
// it left and the generation it made, and then the totals.
static bool line_is_well_formed(const std::string& body, std::string& bad) {
    const char* needle = "fnx: l4stage: ";
    for (std::size_t at = body.find(needle); at != std::string::npos; at = body.find(needle, at + 1)) {
        const std::size_t end = body.find('\n', at);
        const std::string line = body.substr(at, end == std::string::npos ? std::string::npos : end - at);
        const char* must[] = {": ok=", " in ", " ms: gen ", " -> ", "; totals asked ", " promoted ", " refused ",
                              " evicted ", " republish ", " platter read "};
        for (std::size_t m = 0; m < sizeof(must) / sizeof(must[0]); ++m) {
            if (line.find(must[m]) == std::string::npos) {
                bad = line.substr(0, line.size() < 160 ? line.size() : 160);
                return false;
            }
        }
    }
    return true;
}

int main() {
    // One case, in this process, for a debugger: L5ST_ONE=<case name>. The children below fork, and a child that
    // dies on a signal leaves nothing but an exit status behind.
    if (const char* one = std::getenv("L5ST_ONE")) {
        for (std::size_t k = 0; k < sizeof(kCases) / sizeof(kCases[0]); ++k) {
            if (std::strcmp(kCases[k].name, one) != 0) continue;
            ::setenv("L5ST_CASE", one, 1);
            const int mine = kCases[k].fn();
            std::printf("%s %-32s fails=%d\n", mine == 0 ? "ok  " : "FAIL", kCases[k].name, mine);
            return mine == 0 ? 0 : 1;
        }
        std::printf("l5_stage_test: no case named %s\n", one);
        return 2;
    }
    int failed_cases = 0;
    for (std::size_t k = 0; k < sizeof(kCases) / sizeof(kCases[0]); ++k) {
        ::setenv("L5ST_CASE", kCases[k].name, 1);
        const std::string capture = scratch() + "/stderr_" + kCases[k].name + ".txt";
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
        int stage_lines = 0;
        for (std::size_t at = body.find("fnx: l4stage:"); at != std::string::npos;
             at = body.find("fnx: l4stage:", at + 1))
            ++stage_lines;
        std::string bad_line;
        const bool shaped = line_is_well_formed(body, bad_line);
        const bool exited = WIFEXITED(st) && WEXITSTATUS(st) == 0;
        const bool counted = stage_lines >= kCases[k].min_stage_lines &&
                             (kCases[k].max_stage_lines < 0 || stage_lines <= kCases[k].max_stage_lines);
        const bool ok = exited && shaped && counted;
        std::printf("%s %-32s stage_lines=%d wants=%d..%d\n", ok ? "ok  " : "FAIL", kCases[k].name, stage_lines,
                    kCases[k].min_stage_lines, kCases[k].max_stage_lines);
        if (!exited) {
            std::printf("  the child did not exit cleanly (signalled=%d status=%d)\n", WIFSIGNALED(st),
                        WIFEXITED(st) ? WEXITSTATUS(st) : -1);
            std::printf("%s", body.c_str());
        } else if (!counted || !shaped) {
            std::printf("  line shape %s%s%s\n", shaped ? "ok" : "MALFORMED", bad_line.empty() ? "" : ": ",
                        bad_line.c_str());
            std::printf("%s", body.c_str());
        }
        if (!ok) ++failed_cases;
    }
    if (failed_cases) {
        std::printf("l5_stage_test: %d case(s) failed\n", failed_cases);
        return 1;
    }
    std::printf("l5_stage_test: %d cases, every one of them its own process\n",
                (int) (sizeof(kCases) / sizeof(kCases[0])));
    return 0;
}
