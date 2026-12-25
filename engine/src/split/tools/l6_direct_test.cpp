//  Step 6a: the experts that sleep inside a GGUF, read where they sleep -- a virtual bank table out of the file's own
//  header, an L3 seat pool that drops instead of writing back, and a platter refusal that becomes a real bank
//  (docs/step6_idle_quant_and_heterogeneous_routing_design.md 3.3, 3.5, 4.1, 7.1).
//
//  Thirteen questions, each in its own child process -- the doors are pointers read once per process, the same
//  discipline src/l4_catalog.hpp:65 keeps for the ledger list, so a case that wants FNX_L6_DIRECT=1 cannot share a
//  process with one that wants it shut.
//
//    1. off is nothing at all: no table, no seat pool, no descriptor, no drive byte, no line, no thread. Measured as
//       an fd count, a task count and the absence of the word `l6direct:`, with a real GGUF asset on a real ledger
//       sitting right in front of it.
//    2. one expert is three extents, and the table answers it byte for byte. The fixture's patches sit at the front,
//       the middle and the back of each extent, so an offset read one expert sideways, a length one block short or a
//       gate/up/down trio answered in the wrong order all fail here rather than in a chat reply.
//    3. a bank is 128 MiB and its rows are consecutive. Two layers of eight experts make ten experts in one bank and
//       six in the next; a layer that is missing -- an MTP block, somebody's pruning -- closes the bank instead of
//       folding across the gap.
//    4. the seat pool pushes out and drops. The pushed-out seat costs no write (the original still holds every byte,
//       so the writeback count is the proof), the pool's charge comes down with the bytes it freed, and a seat every
//       reader is still inside is never taken.
//    5. a bank bigger than one seat is a refusal, not a split: the table resolves it, the pool and the cut both say
//       so, and the ledger and the drive are left exactly as they were.
//    6. the platter refusal that becomes a bank. A decode is refused a row whose original sleeps on a platter, the
//       refusal queues one cut, the cut gathers 128 MiB, lands `.bank128` plus `.idx`, appends the asset behind the
//       ledger's `.lock`, and turns the generation over. The row that was refused answers from the new generation
//       afterwards, and every row of the bank is the bytes the GGUF holds.
//    7. a cut's index names one file. A GGUF in `N-of-M` pieces parses, resolves rows and refuses a cut -- an index
//       sealed against one shard and read from all of them is an invalidation rule that misses.
//    8. a drive answer that goes wrong leaves the ledger alone. The bank cannot be written, so no asset is appended,
//     no generation moves and no `.tmp` is left behind; the refused key cools down and is worth asking again.
//    9. a header this build cannot turn into experts is counted and skipped, not fatal -- an unknown ggml type, a
//       tensor whose dimensions disagree with the expert count, a file with no expert tensors at all, and a file that
//       is not a GGUF.
//   10. the platter hands its pages back and the working drive does not. The advise count and byte count for one
//       bank's worth of gathered reads are exactly the extents that were read, and `FNX_L6_DIRECT_DRAIN=0` stops
//       them without stopping the read.
//   11. the phase gate pauses at a piece boundary and never starves. Hot, it sleeps 20 ms a boundary up to the
//       ceiling and then finishes anyway; the ceiling is the design's answer to a run that never goes quiet.
//   12. eight threads read banks and rows while seats are filled, looked up, retired and reaped underneath them.
//       Every byte that came out is the byte the GGUF holds, no read answers ENOENT, and the pool's charge never
//       once stands above its cap.
//   13. the ggml tables are pinned to src/gguf.cpp number by number, so a second opinion in this header cannot
//       drift away from the loader's.
//
//  What is *not* re-litigated here: byte-for-byte parity between a bank road and a GGUF road for the engine's own
//  decode (that switch is Step 6c, and src/l4_bank_fill_test.cpp owns the parity question). What this file insists on
//  is that a table built from a header answers the right bytes, that a seat never writes anything back, and that a
//  cut cannot half-expose a model or move a ledger without a bank under it.
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <mutex>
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
#include "../src/l2_bank_class.hpp"
#include "../src/l4_bank.hpp"
#include "../src/l4_catalog.hpp"
#include "../src/l4_reload.hpp"
#include "../src/l4_stage.hpp"
#include "../src/l6_direct.hpp"
#include "../src/tier_catalog.hpp"

namespace book = fnx::bank128;
namespace bankcls = fnx::l2::bankcls;
namespace tier = fnx::tier;
namespace l4bank = fnx::l4bank;
namespace l4cat = fnx::l4cat;
namespace l4reload = fnx::l4reload;
namespace l4stage = fnx::l4stage;
namespace l6 = fnx::l6direct;

static int fails = 0;
static void check(bool ok, const std::string& m) {
    if (ok) return;
    ++fails;
    // The child ends with _exit(), so stdout's buffer never drains: the complaint goes to the captured stderr.
    std::fprintf(stderr, "  FAIL: %s\n", m.c_str());
}

// ------------------------------------------------------------------ the shape of the fixture model
// 1024 x 1024 f32 per expert matrix, three matrices an expert: 4 MiB an extent, 12 MiB an expert, ten experts to a
// 128 MiB bank. The numbers are chosen so the bank grouping has something to group -- one bank of ten and one of six
// out of two layers of eight -- and so nothing in the fixture is a rounding of anything else.
static const char* kArch = "l6arch";
static const long long kNexp = 8;
static const long long kHidden = 1024;
static const long long kDff = 1024;
static const unsigned int kF32 = 0;
static const int kTypeBytes = 4;
static const unsigned long long kSlice = (unsigned long long) kDff * (unsigned long long) kHidden * kTypeBytes;  // 4 MiB
static const unsigned long long kExpert = kSlice * 3;                                                        // 12 MiB
static const int kMib = 1 << 20;
static const int kNL = 48;         // the shape this split's engine is built with (model.hpp)
static const int kModelExp = 512;  // ... and its expert count, so the ledger's rows and the fixture's agree

// ------------------------------------------------------------------ the fixture's bytes
// A model of mostly holes: every extent carries three 4 KiB patches -- at its front, at its middle, at its back --
// and nothing between them. The patches are what make an offset error visible; the holes are what make a 192 MiB
// fixture cost a few hundred kilobytes of writes. The same function answers the expected bytes, so the check is
// "the table answered these numbers", not "the table answered something the same length".
static const std::size_t kPatch = 4096;

static unsigned char pat(unsigned long long off) {
    unsigned long long h = off * 6364136223846793005ULL + 1442695040888963407ULL;
    h ^= h >> 33;
    h *= 0xff51afd7ed558ccdULL;
    h ^= h >> 33;
    return (unsigned char) (h & 0xffu);
}

static void pat_fill(unsigned char* dst, unsigned long long abs_off, std::size_t n) {
    for (std::size_t k = 0; k < n; ++k) dst[k] = pat(abs_off + k);
}

// The three places of one extent that hold bytes.
struct Patch {
    unsigned long long abs = 0;
    std::size_t n = 0;
};

static void extent_patches(unsigned long long off, unsigned long long bytes, Patch p[3]) {
    p[0].abs = off;
    p[0].n = kPatch;
    p[1].abs = off + (bytes / 2);
    p[1].n = kPatch;
    p[2].abs = off + bytes - kPatch;
    p[2].n = kPatch;
}

static bool stamp_extent(int fd, unsigned long long off, unsigned long long bytes) {
    Patch p[3];
    extent_patches(off, bytes, p);
    unsigned char buf[kPatch];
    for (int k = 0; k < 3; ++k) {
        pat_fill(buf, p[k].abs, p[k].n);
        std::size_t done = 0;
        while (done < p[k].n) {
            const ssize_t w = ::pwrite(fd, buf + done, p[k].n - done, (off_t) (p[k].abs + done));
            if (w < 0) {
                if (errno == EINTR) continue;
                return false;
            }
            done += (std::size_t) w;
        }
    }
    return true;
}

// The bytes a reader should get back for a list of extents: holes answer zero, the patches answer their pattern.
static std::vector<unsigned char> expected_extents(const l6::Extent* ex, int n_ex) {
    unsigned long long total = 0;
    for (int k = 0; k < n_ex; ++k) total += ex[k].bytes;
    std::vector<unsigned char> out((std::size_t) total, 0);
    unsigned long long at = 0;
    for (int k = 0; k < n_ex; ++k) {
        Patch p[3];
        extent_patches(ex[k].off, ex[k].bytes, p);
        for (int q = 0; q < 3; ++q) {
            const unsigned long long local = p[q].abs - ex[k].off;
            for (std::size_t i = 0; i < p[q].n; ++i) out[(std::size_t) (at + local + i)] = pat(p[q].abs + i);
        }
        at += ex[k].bytes;
    }
    return out;
}

static std::vector<unsigned char> expected_expert(const l6::Expert& x) {
    l6::Extent e3[3] = {x.e[0], x.e[1], x.e[2]};
    return expected_extents(e3, 3);
}

// ------------------------------------------------------------------ a GGUF, written by hand
// Magic, version, a KV block and a tensor information table -- the whole of what src/l6_direct.hpp reads, and none
// of what it does not. The tensor payload is sparse: the file is sized with ftruncate and only the patches are
// written, which is why a 192 MiB model costs a case a few hundred kilobytes.
struct Bin {
    std::string s;
    void u32(unsigned int v) { s.append((const char*) &v, 4); }
    void u64(unsigned long long v) { s.append((const char*) &v, 8); }
    void str(const std::string& t) {
        u64((unsigned long long) t.size());
        s.append(t);
    }
    void kv_str(const std::string& key, const std::string& v) {
        str(key);
        u32(8);
        str(v);
    }
    void kv_u32(const std::string& key, unsigned int v) {
        str(key);
        u32(5);
        u32(v);
    }
    void kv_bool(const std::string& key, bool v) {
        str(key);
        u32(7);                                              // GGUF metadata BOOL: one byte, as gguf.cpp:117 reads it
        const unsigned char x = v ? 1 : 0;
        s.append((const char*) &x, 1);
    }
};

struct FixSpec {
    std::string path;                 // where the file goes
    std::vector<long long> layers;    // the layers this piece carries tensors for
    std::string model_name = "l6desk-1";
    long long nexp = kNexp;
    long long hidden = kHidden;
    long long dff = kDff;
    unsigned int type = kF32;
    bool bad_magic = false;           // a file that is not a GGUF at all
    bool no_experts = false;          // a GGUF of dense tensors only
    bool dim_mismatch = false;        // no dimension equals the expert count the metadata states
};

// One tensor's information record, as the header writes it: name, dimensions, ggml type, and the offset relative to
// the aligned start of the payload area.
static void put_tensor(Bin& b, const std::string& name, unsigned long long d0, unsigned long long d1,
                       unsigned long long d2, unsigned int type, unsigned long long rel_off) {
    b.str(name);
    b.u32(3);
    b.u64(d0);
    b.u64(d1);
    b.u64(d2);
    b.u32(type);
    b.u64(rel_off);
}

static bool write_gguf(const FixSpec& f, unsigned long long& file_size_out, std::string& err) {
    const unsigned long long align = 32;
    // The bytes an expert occupies inside one fused matrix are a consequence of the dimensions the header states and
    // of the ggml type's width -- never a separate figure this writer could disagree with.
    const unsigned long long slice = (unsigned long long) f.dff * (unsigned long long) f.hidden * kTypeBytes;
    const unsigned long long per_tensor = (unsigned long long) f.nexp * slice;     // one fused matrix of experts
    Bin kv;
    kv.u32(f.bad_magic ? 0x42424242u : 0x46554747u);
    kv.u32(3);
    unsigned long long n_tensors = 0;
    if (!f.no_experts) n_tensors = (unsigned long long) f.layers.size() * 3;
    else n_tensors = (unsigned long long) f.layers.size();
    unsigned long long n_kv = 8;
    kv.u64(n_tensors);
    kv.u64(n_kv);
    kv.kv_str("general.architecture", kArch);
    kv.kv_str("general.name", f.model_name);
    kv.kv_u32("general.alignment", (unsigned int) align);
    kv.kv_u32(std::string(kArch) + ".block_count", (unsigned int) (f.layers.empty() ? 0 : f.layers.back() + 1));
    kv.kv_u32(std::string(kArch) + ".embedding_length", (unsigned int) (f.dim_mismatch ? f.hidden + 7 : f.hidden));
    kv.kv_u32(std::string(kArch) + ".expert_count", (unsigned int) f.nexp);
    kv.kv_u32(std::string(kArch) + ".expert_feed_forward_length", (unsigned int) f.dff);
    // A BOOL in the KV is not decoration: every GGUF this box carries has
    // tokenizer.ggml.add_bos_token, and a header walk that cannot read one refuses the whole model.
    kv.kv_bool("tokenizer.ggml.add_bos_token", false);

    Bin ti;
    unsigned long long rel = 0;
    for (std::size_t k = 0; k < f.layers.size(); ++k) {
        const std::string p = "blk." + std::to_string(f.layers[k]) + ".";
        if (f.no_experts) {
            put_tensor(ti, p + "ffn_gate.weight", (unsigned long long) f.hidden, (unsigned long long) f.hidden, 1,
                       f.type, rel);
            rel += per_tensor;
            continue;
        }
        const unsigned long long d0 = (unsigned long long) f.dff;
        const unsigned long long d1 = (unsigned long long) f.hidden;
        const unsigned long long d2 = (unsigned long long) f.nexp;
        put_tensor(ti, p + "ffn_gate_exps.weight", d0, d1, d2, f.type, rel);
        rel += per_tensor;
        put_tensor(ti, p + "ffn_up_exps.weight", d0, d1, d2, f.type, rel);
        rel += per_tensor;
        put_tensor(ti, p + "ffn_down_exps.weight", d0, d1, d2, f.type, rel);
        rel += per_tensor;
    }

    const unsigned long long head = (unsigned long long) kv.s.size() + (unsigned long long) ti.s.size();
    const unsigned long long data0 = (head + align - 1) / align * align;
    const unsigned long long total = data0 + rel;

    const int fd = ::open(f.path.c_str(), O_RDWR | O_CREAT | O_TRUNC | O_CLOEXEC, 0644);
    if (fd < 0) {
        err = "cannot create " + f.path + ": " + std::strerror(errno);
        return false;
    }
    bool ok = true;
    unsigned long long at = 0;
    const std::string both = kv.s + ti.s;
    while (at < both.size()) {
        const ssize_t w = ::pwrite(fd, both.data() + at, both.size() - at, (off_t) at);
        if (w < 0) {
            if (errno == EINTR) continue;
            ok = false;
            break;
        }
        at += (unsigned long long) w;
    }
    // The payload area: sized, and then the patches of every expert of every layer this piece carries.
    if (ok) {
        if (::ftruncate(fd, (off_t) total) != 0) ok = false;
    }
    if (ok && !f.no_experts) {
        for (std::size_t k = 0; k < f.layers.size() && ok; ++k) {
            const unsigned long long base = data0 + (unsigned long long) k * 3 * per_tensor;
            for (int j = 0; j < 3 && ok; ++j) {
                const unsigned long long tstart = base + (unsigned long long) j * per_tensor;
                for (long long e = 0; e < f.nexp && ok; ++e)
                    ok = stamp_extent(fd, tstart + (unsigned long long) e * slice, slice);
            }
        }
    }
    if (::fsync(fd) != 0) ok = false;
    ::close(fd);
    if (!ok) {
        err = "cannot write " + f.path + ": " + std::strerror(errno);
        return false;
    }
    file_size_out = total;
    return true;
}

// ------------------------------------------------------------------ the tree, and the ledger that names it
struct Tree {
    std::string root, src, nvme, manifest, gguf, model_id = "l6desk-1";
};

static bool mkdir_p(const std::string& path) {
    if (::mkdir(path.c_str(), 0755) == 0) return true;
    return errno == EEXIST;
}

static std::string scratch() {
    static std::string cached;
    static std::string cached_for;   // the case this directory belongs to -- see below
    const char* c = std::getenv("L6DT_CASE");
    const std::string base = (c && *c) ? std::string(c) : std::string("case");
    // main() calls this for the capture path before it forks, so a cache keyed on nothing at all would hand every
    // child the parent's directory -- seven cases writing one platter. The case name is the key.
    if (!cached.empty() && cached_for == base) return cached;
    // The scratch lives wherever the caller pointed TMPDIR: a Gate A run wants it on a filesystem with room for a
    // 128 MiB bank, and a tmpfs-backed run wants the bank's pages in RAM rather than on the drive under test.
    const char* tmp = std::getenv("TMPDIR");
    const std::string root = (tmp && *tmp) ? std::string(tmp) : std::string("/tmp");
    std::string tmpl = root + "/l6dt-" + base + "-XXXXXX";
    char* got = ::mkdtemp(&tmpl[0]);
    cached = got ? tmpl : std::string("/tmp/l6dt-failed");
    cached_for = base;
    return cached;
}

static void make_dirs(Tree& t) {
    t.root = scratch();
    t.src = t.root + "/platter";     // the archive tier, where the original sleeps
    t.nvme = t.root + "/working";    // the working tier, where a cut lands
    mkdir_p(t.src);
    mkdir_p(t.nvme);
    t.manifest = t.root + "/l6desk.manifest";
    t.gguf = t.src + "/l6desk.gguf";
    ::setenv("L6S_hdd", t.src.c_str(), 1);
    ::setenv("L6S_nvme", t.nvme.c_str(), 1);
    ::setenv("L6S_SRC", t.gguf.c_str(), 1);   // the bare ${NAME} an index records its source as
}

static bool stat_as(const std::string& path, unsigned long long& size, long long& mtime_ns) {
    struct stat st;
    if (::stat(path.c_str(), &st) != 0) return false;
    size = (unsigned long long) st.st_size;
    mtime_ns = tier::stat_mtime_ns(st);
    return true;
}

static tier::Asset gguf_asset(const std::string& path_knob, const std::string& tier_hint,
                              const std::string& resolved) {
    tier::Asset a;
    a.path_knob = path_knob;
    a.idx_knob = "";                       // no index beside it: an original
    a.tier_hint = tier_hint;
    a.payload_class = (unsigned char) bankcls::ColdStream;
    a.format_tag = "GGUF_ROW";
    a.resident_default = false;
    a.row_base = 0;
    a.payload_crc64 = 0;                   // tier_catalog.hpp:322: no bank was sealed out of an original
    unsigned long long sz = 0;
    long long mt = 0;
    if (stat_as(resolved, sz, mt)) {
        a.size = sz;
        a.mtime_ns = mt;
    } else {
        a.size = 1;
        a.mtime_ns = 1700000001000000000LL;
    }
    return a;
}

static bool write_ledger(const std::string& path, const std::string& model_id,
                         const std::vector<tier::Asset>& assets, std::string& err) {
    tier::Manifest m;
    m.model_id = model_id;
    m.family = "qwen";
    m.quant = "f32";
    m.arch_note = "the Step 6a desk fixture: one GGUF original, and the banks 6a gathers out of it";
    m.nvme_knob = "${L6S_nvme}";
    m.hdd_knob = "${L6S_hdd}";
    m.assets = assets;
    m.split.bank_bytes = book::BANK_BYTES;
    m.split.rows_per_bank_max = 10;
    m.split.generated_at = "1700000000";
    m.split.tool_version = "l6_direct_test-1";
    return tier::write_manifest(path, m, err);
}

// ------------------------------------------------------------------ boot, the way the load boundary boots
static bool boot(const Tree& t, std::string& why) {
    // The bank layer's door goes up with the catalog's, exactly the way a production boot and every 5b/5c run does
    // it: src/l4_bank.hpp:597's arm() hands the ledger over behind FNX_L4_BANK_FILL, and both Step 5b's worker
    // (src/l4_stage.hpp:1366) and Step 6a's boot walk read the ledger through that pointer. A 6a run without the
    // bank door open has a catalog and nobody holding it -- the boot says so in one line and builds no tables.
    ::setenv("FNX_L4_BANK_FILL", "1", 1);
    l4cat::Ledger* L = new l4cat::Ledger();
    if (!L->opened() && !L->open(kNL, kModelExp, "", why)) return false;
    if (t.manifest.empty()) {
        why = "the fixture booted a table from an empty ledger list";
        return false;
    }
    l4bank::arm(L);
    return true;
}

// The hook src/l6_direct.hpp reaches the generation machinery through -- the same two lines tools/sfnx.cpp binds.
static unsigned long long test_republish(const char* at) {
    const l4reload::Report again = l4reload::run(nullptr, at ? at : "l6direct");
    return again.ok ? again.gen : 0;
}

static unsigned long long live_gen() { return l6::current_gen(); }

// ------------------------------------------------------------------ small file helpers
static bool exists(const std::string& path) {
    struct stat st;
    return ::stat(path.c_str(), &st) == 0 && S_ISREG(st.st_mode);
}

static bool slurp(const std::string& path, std::string& out) {
    const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) return false;
    out.clear();
    char buf[65536];
    for (;;) {
        const ssize_t r = ::read(fd, buf, sizeof buf);
        if (r == 0) break;
        if (r < 0) {
            if (errno == EINTR) continue;
            ::close(fd);
            return false;
        }
        out.append(buf, (std::size_t) r);
    }
    ::close(fd);
    return true;
}

static unsigned long long fold_file(const std::string& path) {
    std::string body;
    if (!slurp(path, body)) return 0;
    return book::crc64_xz(body.data(), body.size(), 0);
}

static int count_dir(const char* path) {
    DIR* d = ::opendir(path);
    if (!d) return -1;
    int n = 0;
    struct dirent* e;
    while ((e = ::readdir(d)) != nullptr) {
        if (std::strcmp(e->d_name, ".") == 0 || std::strcmp(e->d_name, "..") == 0) continue;
        ++n;
    }
    ::closedir(d);
    return n;
}

static int fd_count() { return count_dir("/proc/self/fd"); }
static int task_count() { return count_dir("/proc/self/task"); }

static std::vector<std::string> listing(const std::string& dir) {
    std::vector<std::string> out;
    DIR* d = ::opendir(dir.c_str());
    if (!d) return out;
    struct dirent* e;
    while ((e = ::readdir(d)) != nullptr) {
        if (std::strcmp(e->d_name, ".") == 0 || std::strcmp(e->d_name, "..") == 0) continue;
        out.push_back(e->d_name);
    }
    ::closedir(d);
    std::sort(out.begin(), out.end());
    return out;
}

static bool any_tmp(const std::string& dir) {
    std::vector<std::string> v = listing(dir);
    for (std::size_t k = 0; k < v.size(); ++k)
        if (v[k].find(".tmp") != std::string::npos) return true;
    return false;
}

// The bank and its index, read the way the boot path reads a pair: the index's own seal, then one pass over the
// payload folding every row's check value and the bank's.
static bool bank_is_sound(const std::string& payload, std::string& err, book::Idx* idx_out = nullptr) {
    book::Idx ix;
    if (!book::load_idx(book::idx_path(payload), ix, err)) return false;
    if (!book::verify_bank(payload, ix, err)) return false;
    if (idx_out) *idx_out = ix;
    return true;
}

// The ledger's own line for one leaf, read back off the file.
static bool ledger_line(const std::string& manifest, const std::string& leaf, tier::Asset& out) {
    tier::Manifest man;
    std::string err;
    if (!tier::load_manifest(manifest, man, err)) return false;
    for (std::size_t k = 0; k < man.assets.size(); ++k) {
        const std::string& p = man.assets[k].path_knob;
        const std::size_t sep = p.find_last_of('/');
        if (p.substr(sep == std::string::npos ? 0 : sep + 1) != leaf) continue;
        out = man.assets[k];
        return true;
    }
    return false;
}

// One row of a landed bank, read back off the drive and compared with the bytes the GGUF states for that expert.
static bool bank_row_matches(const std::string& bank_path, const book::Row& r, const l6::Expert& x,
                             std::string& what) {
    std::vector<unsigned char> want = expected_expert(x);
    std::vector<unsigned char> got(want.size(), 0);
    const int fd = ::open(bank_path.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) {
        what = "cannot open the landed bank";
        return false;
    }
    std::size_t done = 0;
    bool ok = true;
    while (done < got.size()) {
        const ssize_t n = ::pread(fd, got.data() + done, got.size() - done, (off_t) (r.off_in_bank + done));
        if (n < 0) {
            if (errno == EINTR) continue;
            ok = false;
            break;
        }
        if (n == 0) {
            ok = false;
            break;
        }
        done += (std::size_t) n;
    }
    ::close(fd);
    if (!ok) {
        what = "row " + std::to_string(r.row_id) + " could not be read back from the bank";
        return false;
    }
    if (r.bytes != want.size()) {
        what = "row " + std::to_string(r.row_id) + " is " + std::to_string(r.bytes) + " bytes in the index and the "
               "expert holds " + std::to_string(want.size());
        return false;
    }
    if (std::memcmp(got.data(), want.data(), got.size()) != 0) {
        std::size_t at = 0;
        while (at < got.size() && got[at] == want[at]) ++at;
        what = "row " + std::to_string(r.row_id) + " differs from the GGUF at bank byte " + std::to_string(at);
        return false;
    }
    if (r.crc64 != book::crc64_xz(want.data(), want.size(), 0)) {
        what = "row " + std::to_string(r.row_id) + " seals a check value the bytes do not answer";
        return false;
    }
    return true;
}

// ------------------------------------------------------------------ the line's shape
// `fnx: l6direct: <what>: ok=<0|1> <detail> in <n> ms: gen <a> -> <b>; totals ...`. A step that prints a line nobody
// can split on a boundary is a step a Gate C cannot check, so the shape is part of the test and not of the docs.
static bool line_is_well_formed(const std::string& body, std::string& bad) {
    std::size_t at = 0;
    while ((at = body.find("fnx: l6direct:", at)) != std::string::npos) {
        const std::size_t eol = body.find('\n', at);
        const std::string line = body.substr(at, (eol == std::string::npos ? body.size() : eol) - at);
        const char* need[] = {": ok=", " in ", " ms: gen ", " -> ", "; totals "};
        for (int k = 0; k < 5; ++k) {
            if (line.find(need[k]) == std::string::npos) {
                bad = line;
                return false;
            }
        }
        at = (eol == std::string::npos ? body.size() : eol + 1);
    }
    return true;
}

static int l6_lines(const std::string& body) {
    int n = 0;
    for (std::size_t at = body.find("fnx: l6direct:"); at != std::string::npos;
         at = body.find("fnx: l6direct:", at + 1))
        ++n;
    return n;
}

// One seat's bytes against the table's own answer, expert by expert. A whole 128 MiB expected buffer would be a
// second copy of the thing being checked, and the point of the seat is that RAM is the scarce thing here.
static bool seat_matches(const l6::Guard& g, const l6::Table* t, long long vbank) {
    const l6::VBank* b = t->bank(vbank);
    if (!b || !g.ok()) return false;
    if (g.bytes() != b->payload) return false;
    unsigned long long at = 0;
    for (int q = 0; q < b->experts; ++q) {
        const l6::Expert* x = t->expert(b->first_expert + q);
        if (!x) return false;
        std::vector<unsigned char> want = expected_expert(*x);
        if (std::memcmp(g.data() + at, want.data(), want.size()) != 0) return false;
        at += x->bytes;
    }
    return at == b->payload;
}

// ------------------------------------------------------------------ the cases
// 1 -- off is nothing at all, with a real GGUF asset on a real ledger sitting right in front of it.
static int case_off_is_nothing() {
    ::unsetenv("FNX_L6_DIRECT");
    ::unsetenv("FNX_L6_CUT");
    ::unsetenv("FNX_L5_STAGE");
    ::unsetenv("FNX_L4_CATALOG_RELOAD");
    ::unsetenv("FNX_L4_CATALOG_RELOAD_ALLOW_LIST");
    Tree t;
    make_dirs(t);
    std::string err;
    FixSpec f;
    f.path = t.gguf;
    f.layers.push_back(0);
    unsigned long long fsz = 0;
    if (!write_gguf(f, fsz, err)) check(false, "fixture: " + err);
    check(fsz > 0, "the fixture wrote no bytes");
    std::vector<tier::Asset> as;
    as.push_back(gguf_asset("${L6S_hdd}/l6desk.gguf", "hdd", t.gguf));
    if (!write_ledger(t.manifest, t.model_id, as, err)) check(false, "ledger: " + err);
    ::setenv("FNX_L4_CATALOG", t.manifest.c_str(), 1);   // Step 4a's door open, 6a's shut

    check(!l6::direct_armed(), "direct_armed() answered on with FNX_L6_DIRECT unset");
    check(!l6::cut_armed(), "cut_armed() answered on with FNX_L6_CUT unset");
    check(!l4cat::l6_armed(), "the catalog thinks 6a can put a generation in front of it");
    check(!l4cat::generations_armed(), "a shut 6a opened the generation machinery by itself");

    std::string why;
    if (!boot(t, why)) check(false, "boot: " + why);
    const int fds0 = fd_count(), tasks0 = task_count();
    const unsigned long long before = fold_file(t.manifest);

    l6::boot_report();
    l6::pump();
    l6::pump();
    l6::say("probe", true, "a line an off run must never print", std::string(), 0, 0, 0);

    long long tb = -7, vb = -7;
    std::string rerr;
    check(!l6::resolve_row(3, (unsigned char) tier::RouteDecodeHot, tb, vb, rerr),
          "resolve_row answered with the door shut");
    check(tb == -1 && vb == -1, "a shut 6a answered table/bank " + std::to_string(tb) + "/" + std::to_string(vb) +
                                    ", and -1 is the only thing it may answer");

    check(l6::table_count() == 0, "off built " + std::to_string(l6::table_count()) + " virtual tables");
    check(l6::pool().opened == false, "off opened a seat pool");
    check(l6::pool_seat_count() == 0, "off seated a bank");
    check(fd_count() == fds0, "off cost " + std::to_string(fd_count() - fds0) + " descriptors");
    check(task_count() == tasks0, "off started a thread: " + std::to_string(tasks0) + " -> " +
                                      std::to_string(task_count()));
    check(fold_file(t.manifest) == before, "off touched the ledger");
    l6::Counters& k = l6::c();
    check(k.tables.load() == 0 && k.experts.load() == 0 && k.banks.load() == 0, "off counted a table");
    check(k.reads_expert.load() == 0 && k.reads_bank.load() == 0 && k.read_bytes.load() == 0, "off read a drive");
    check(k.cut_asked.load() == 0 && k.cut_made.load() == 0 && k.refused_route.load() == 0, "off cut a bank");
    check(k.drained_calls.load() == 0 && k.gated.load() == 0, "off advised or paused");
    return fails;
}

// 2 -- one expert is three extents, and the table answers it byte for byte.
static int case_roundtrip_expert() {
    Tree t;
    make_dirs(t);
    std::string err;
    FixSpec f;
    f.path = t.gguf;
    f.layers.push_back(0);
    f.layers.push_back(1);
    unsigned long long fsz = 0;
    if (!write_gguf(f, fsz, err)) { check(false, "fixture: " + err); return fails; }
    std::vector<tier::Asset> as;
    as.push_back(gguf_asset("${L6S_hdd}/l6desk.gguf", "hdd", t.gguf));
    if (!write_ledger(t.manifest, t.model_id, as, err)) { check(false, "ledger: " + err); return fails; }
    ::setenv("FNX_L4_CATALOG", t.manifest.c_str(), 1);
    ::setenv("FNX_L6_DIRECT", "1", 1);
    ::setenv("FNX_L6_DIRECT_L3_MIB", "0", 1);
    std::string why;
    if (!boot(t, why)) { check(false, "boot: " + why); return fails; }
    l6::bind_republish(&test_republish);
    l6::boot_report();

    check(l6::table_count() == 1, "the book holds " + std::to_string(l6::table_count()) + " tables, one was asked");
    const l6::Table* t0 = l6::table_at(0);
    if (!t0) { check(false, "table 0 is gone"); return fails; }
    check(t0->ok(), "the table refused its own fixture: " + t0->why());
    check(t0->shard_count() == 1, "the table sees " + std::to_string(t0->shard_count()) + " shards");
    check(t0->nexp() == kNexp && t0->nl() == 2, "the table read nexp/nl as " + std::to_string(t0->nexp()) + "/" +
                                                    std::to_string(t0->nl()));
    check(t0->expert_count() == kNexp * 2, "the table resolved " + std::to_string(t0->expert_count()) + " experts");
    check(t0->model_id() == "l6desk-1", "the table's model_id is " + t0->model_id());
    check(t0->stamp() != 0, "the table has no stamp to keep a lease on");

    const long long wants[3] = {0, 5, 15};
    for (int q = 0; q < 3; ++q) {
        const long long ord = wants[q];
        const l6::Expert* x = t0->expert(ord);
        if (!x) { check(false, "expert " + std::to_string(ord) + " is not in the table"); continue; }
        check(x->bytes == kExpert, "expert " + std::to_string(ord) + " is " + std::to_string(x->bytes) +
                                       " bytes and three extents of " + std::to_string(kSlice) + " were asked");
        check(x->row == ord, "expert " + std::to_string(ord) + " answers row " + std::to_string(x->row));
        check(x->e[0].shard == 0 && x->e[1].shard == 0 && x->e[2].shard == 0, "an extent names another shard");
        check(x->e[0].bytes == kSlice && x->e[1].bytes == kSlice && x->e[2].bytes == kSlice,
              "an extent is not one expert's slice of its matrix");
        std::vector<unsigned char> got((std::size_t) x->bytes, 0);
        unsigned long long crc = 0;
        if (!t0->read_expert(ord, got.data(), err, &crc)) { check(false, "read_expert: " + err); continue; }
        std::vector<unsigned char> want = expected_expert(*x);
        check(want.size() == got.size(), "the expected answer is another length");
        bool same = (want.size() == got.size());
        if (same) same = (std::memcmp(got.data(), want.data(), want.size()) == 0);
        if (!same) {
            std::size_t at = 0;
            while (at < got.size() && got[at] == want[at]) ++at;
            check(false, "expert " + std::to_string(ord) + " answered wrong at byte " + std::to_string(at) +
                             " (three extents, gate then up then down)");
        }
        check(crc == book::crc64_xz(want.data(), want.size(), 0), "expert " + std::to_string(ord) +
                                                                     " folded a check value its bytes do not answer");
        check(t0->expert_of_row(x->row) == ord, "row " + std::to_string(x->row) + " resolves to another expert");
    }
    check(l6::c().reads_expert.load() == 3, "the reads were not counted");
    check(l6::c().read_bytes.load() == 3 * kExpert, "the read bytes were not counted");
    return fails;
}

// 3 -- a bank is 128 MiB, its rows are consecutive, and a missing layer closes one.
static int case_bank_grouping() {
    Tree t;
    make_dirs(t);
    std::string err;
    const long long experts_per_bank = (long long) (book::BANK_BYTES / kExpert);
    check(experts_per_bank == 10, "the arithmetic of this fixture expects ten 12 MiB experts in a bank");

    {   // two full layers of eight: ten experts in one bank, six in the next
        FixSpec f;
        f.path = t.root + "/two.gguf";
        f.layers.push_back(0);
        f.layers.push_back(1);
        unsigned long long fsz = 0;
        if (!write_gguf(f, fsz, err)) { check(false, "fixture: " + err); return fails; }
        l6::Table tb;
        if (!tb.load(f.path, err)) { check(false, "load: " + err); return fails; }
        check(tb.bank_count() == 2, "two layers made " + std::to_string(tb.bank_count()) + " banks, two were asked");
        const l6::VBank* b0 = tb.bank(0);
        const l6::VBank* b1 = tb.bank(1);
        if (!b0 || !b1) { check(false, "a bank vanished"); return fails; }
        check(b0->experts == 10 && b0->payload == 10 * kExpert, "bank 0 is " + std::to_string(b0->experts) +
                                                                    " experts of " + std::to_string(b0->payload));
        check(b1->experts == 6 && b1->payload == 6 * kExpert, "bank 1 is " + std::to_string(b1->experts) +
                                                                  " experts of " + std::to_string(b1->payload));
        check(b0->first_row == 0 && b1->first_row == 10, "the banks anchor at " + std::to_string(b0->first_row) +
                                                            " and " + std::to_string(b1->first_row));
        check(b0->payload <= book::BANK_BYTES && b1->payload <= book::BANK_BYTES, "a bank is bigger than one bank");
        check(tb.bank_of_expert(9) == 0 && tb.bank_of_expert(10) == 1, "expert 10 sits in another bank than expected");
        // The gather's row numbers, which is what a ledger anchors a bank by: consecutive inside one bank, and the
        // absolute row of the model rather than a number of this file's own.
        bool rows_ok = true;
        for (int q = 0; q < b0->experts; ++q) {
            const l6::Expert* x = tb.expert(b0->first_expert + q);
            if (!x || x->row != b0->first_row + q) rows_ok = false;
        }
        check(rows_ok, "bank 0's rows are not consecutive from its own first row");
    }
    {   // a gap: layer 1 does not exist, so bank 0 closes at eight instead of folding across sixteen rows
        FixSpec f;
        f.path = t.root + "/gap.gguf";
        f.layers.push_back(0);
        f.layers.push_back(2);
        unsigned long long fsz = 0;
        if (!write_gguf(f, fsz, err)) { check(false, "fixture: " + err); return fails; }
        l6::Table tb;
        if (!tb.load(f.path, err)) { check(false, "load: " + err); return fails; }
        check(tb.nl() == 3, "a file whose top layer is 2 answers nl " + std::to_string(tb.nl()));
        check(tb.bank_count() == 2, "a missing layer made " + std::to_string(tb.bank_count()) + " banks, two were asked");
        const l6::VBank* b0 = tb.bank(0);
        const l6::VBank* b1 = tb.bank(1);
        if (!b0 || !b1) { check(false, "a bank vanished"); return fails; }
        check(b0->experts == kNexp && b1->experts == kNexp, "the gap bank did not close: " + std::to_string(b0->experts) +
                                                               " and " + std::to_string(b1->experts));
        check(b0->first_row == 0 && b1->first_row == 2 * kNexp, "the gap anchored at " +
                                                                    std::to_string(b0->first_row) + " and " +
                                                                    std::to_string(b1->first_row));
        check(tb.expert_of_row(kNexp) == -1, "row " + std::to_string(kNexp) + " answers for a layer that is not there");
    }
    {   // two pieces, one table: the tensors merge, the experts span shards
        FixSpec p1;
        p1.path = t.src + "/l6multi-00001-of-00002.gguf";
        p1.layers.push_back(0);
        FixSpec p2;
        p2.path = t.src + "/l6multi-00002-of-00002.gguf";
        p2.layers.push_back(1);
        unsigned long long s1 = 0, s2 = 0;
        if (!write_gguf(p1, s1, err) || !write_gguf(p2, s2, err)) { check(false, "fixture: " + err); return fails; }
        l6::Table tb;
        if (!tb.load(p1.path, err)) { check(false, "a two-piece GGUF did not load: " + err); return fails; }
        check(tb.shard_count() == 2, "the loader found " + std::to_string(tb.shard_count()) + " shards of a two-piece GGUF");
        check(tb.expert_count() == kNexp * 2, "a two-piece GGUF resolved " + std::to_string(tb.expert_count()) +
                                                  " experts");
        const l6::Expert* up = tb.expert(kNexp);
        if (!up) {
            check(false, "the second piece resolved no expert");
        } else {
            check(up->e[0].shard == 1, "an expert of the second piece is numbered to shard " +
                                           std::to_string(up->e[0].shard));
            std::vector<unsigned char> got((std::size_t) up->bytes, 0);
            if (!tb.read_expert(kNexp, got.data(), err)) {
                check(false, "an expert of the second piece could not be read: " + err);
            } else {
                std::vector<unsigned char> want = expected_expert(*up);
                check(std::memcmp(got.data(), want.data(), want.size()) == 0,
                      "an expert read across shards answered the wrong bytes");
            }
        }
    }
    return fails;
}

// 4 -- the seat pool pushes out and drops, and never once writes anything back.
static int case_seat_pool_drops() {
    Tree t;
    make_dirs(t);
    std::string err;
    FixSpec f;
    f.path = t.gguf;
    f.layers.push_back(0);
    f.layers.push_back(1);
    unsigned long long fsz = 0;
    if (!write_gguf(f, fsz, err)) { check(false, "fixture: " + err); return fails; }
    std::vector<tier::Asset> as;
    as.push_back(gguf_asset("${L6S_hdd}/l6desk.gguf", "hdd", t.gguf));
    if (!write_ledger(t.manifest, t.model_id, as, err)) { check(false, "ledger: " + err); return fails; }
    ::setenv("FNX_L4_CATALOG", t.manifest.c_str(), 1);
    ::setenv("FNX_L6_DIRECT", "1", 1);
    ::setenv("FNX_L6_DIRECT_L3_MIB", "128", 1);   // one seat: the tightest ceiling that is still a ceiling
    std::string why;
    if (!boot(t, why)) { check(false, "boot: " + why); return fails; }
    l6::bind_republish(&test_republish);
    l6::boot_report();
    const l6::Table* t0 = l6::table_at(0);
    if (!t0) { check(false, "table 0 is gone"); return fails; }

    check(l6::pool().n_seats == 1, "a 128 MiB cap made " + std::to_string(l6::pool().n_seats) + " seats");
    unsigned long long gg_size = 0, gg_after = 0;
    long long gg_mtime = 0, gg_mtime_after = 0;
    if (!stat_as(t.gguf, gg_size, gg_mtime)) check(false, "the original vanished");

    const bool first_ok = l6::pool_fill(0, *t0, 0, err);
    check(first_ok, "the first fill refused: " + err);
    check(l6::pool_seat_count() == 1, "the first fill seated nothing");
    check(l6::pool().charged == 10 * kExpert, "the pool charged " + std::to_string(l6::pool().charged >> 20) +
                                                  " MiB for one bank of " + std::to_string(10 * kExpert >> 20));
    l6::Guard held0 = l6::pool_look(0, 0);
    check(held0.ok(), "a seated bank cannot be looked up");
    check(seat_matches(held0, t0, 0), "the seated bytes are not the original's bytes");

    // One seat, one reader inside it: the pool refuses rather than going over its cap, and changes nothing while it
    // refuses. The cap is not a suggestion the fill can step past because the LRU has nowhere to go.
    const bool pinned_fill = l6::pool_fill(0, *t0, 1, err);
    check(!pinned_fill, "a fill took the one seat a reader was inside");
    check(l6::c().seats_pinned.load() == 1, "the pinned refusal was not counted");
    check(l6::pool_seat_count() == 1, "a refused fill seated a second bank anyway");
    check(l6::pool().charged == 10 * kExpert, "a refused fill changed the charge");

    // Push it out. The original holds every byte the seat held, so the drop costs no write -- and the pool's charge
    // has to come down with the bytes it gave back, or the ceiling counts memory nobody is holding. The reader has
    // to leave first: a seat somebody is inside is not a seat to take, which is the pinned check's business below.
    held0.reset();
    const bool second_ok = l6::pool_fill(0, *t0, 1, err);
    check(second_ok, "the second fill refused: " + err);
    check(l6::c().seats_evicted.load() == 1, "the newer bank did not push the older one out");
    check(l6::c().writebacks.load() == 0, "a seat was written back: Step 6a has nothing to write");
    check(l6::pool().charged == 6 * kExpert, "after an eviction the pool still charges " +
                                                 std::to_string(l6::pool().charged >> 20) + " MiB");
    check(l6::pool_seat_count() == 1, "an eviction left two seats standing");
    check(!l6::pool_look(0, 0).ok(), "the pushed-out bank still answers");
    l6::Guard held1 = l6::pool_look(0, 1);
    check(held1.ok(), "the newer bank does not answer");
    check(seat_matches(held1, t0, 1), "the second bank's seat is not the original's bytes");

    // A seat every reader is inside is not a seat to take, and the cap does not grow by waiting.
    const int pinned0 = l6::c().seats_pinned.load();
    const bool pinned_again = l6::pool_fill(0, *t0, 0, err);
    check(!pinned_again, "a fill took a seat a reader was inside");
    check(l6::c().seats_pinned.load() == pinned0 + 1, "the refusal was not counted");
    check(l6::pool().charged == 6 * kExpert, "a refused fill changed the charge");
    check(held1.ok() && seat_matches(held1, t0, 1), "a refused fill disturbed the seat that was held");

    // The original never moved: no write, no truncate, no touch.
    if (!stat_as(t.gguf, gg_after, gg_mtime_after)) check(false, "the original vanished again");
    check(gg_after == gg_size, "the original's size moved: " + std::to_string(gg_size) + " -> " +
                                   std::to_string(gg_after));
    check(gg_mtime_after == gg_mtime, "the original's mtime moved");

    // Retire and reap: the bytes go back when the last reader does, and the charge goes with them.
    held1.reset();
    check(l6::pool_retire(0, 1), "a standing seat could not be retired");
    check(l6::pool_reap() == 1, "the reap did not free the retired seat");
    check(l6::pool_seat_count() == 0, "a retired and reaped seat still counts");
    check(l6::pool().charged == 0, "the charge did not come back with the freed seat");
    check(l6::c().writebacks.load() == 0, "a reap wrote something back");
    return fails;
}

// 5 -- a bank bigger than one seat is a refusal, not a split.
static int case_oversized_bank() {
    Tree t;
    make_dirs(t);
    std::string err;
    FixSpec f;
    f.path = t.gguf;
    f.dff = 16384;                       // 64 MiB an extent, 192 MiB an expert: one expert is already a bank too far
    f.layers.push_back(0);
    unsigned long long fsz = 0;
    if (!write_gguf(f, fsz, err)) { check(false, "fixture: " + err); return fails; }
    std::vector<tier::Asset> as;
    as.push_back(gguf_asset("${L6S_hdd}/l6desk.gguf", "hdd", t.gguf));
    if (!write_ledger(t.manifest, t.model_id, as, err)) { check(false, "ledger: " + err); return fails; }
    ::setenv("FNX_L4_CATALOG", t.manifest.c_str(), 1);
    ::setenv("FNX_L6_DIRECT", "1", 1);
    ::setenv("FNX_L6_CUT", "1", 1);
    ::setenv("FNX_L6_DIRECT_L3_MIB", "256", 1);
    std::string why;
    if (!boot(t, why)) { check(false, "boot: " + why); return fails; }
    l6::bind_republish(&test_republish);
    l6::boot_report();
    const l6::Table* t0 = l6::table_at(0);
    if (!t0) { check(false, "table 0 is gone"); return fails; }
    check(t0->ok(), "an oversized expert was refused the table altogether: " + t0->why());
    check(t0->bank_count() == kNexp, "eight oversized experts made " + std::to_string(t0->bank_count()) + " banks");
    const l6::VBank* b = t0->bank(0);
    if (!b) { check(false, "bank 0 is gone"); return fails; }
    check(b->payload > book::BANK_BYTES, "an expert of 192 MiB grouped into a bank of " +
                                             std::to_string(b->payload >> 20) + " MiB");

    const unsigned long long md5_before = fold_file(t.manifest);
    check(!l6::pool_fill(0, *t0, 0, err), "a seat swallowed a bank bigger than itself");
    check(err.find("more than one seat") != std::string::npos, "the seat refusal says something else: " + err);
    check(l6::c().seats_oversized.load() >= 1, "the oversized refusal was not counted");
    check(!l6::cut_one(0, 0, err), "a cut split a bank across a file");
    check(err.find("does not split a bank") != std::string::npos, "the cut refusal says something else: " + err);
    check(listing(t.nvme).empty(), "an oversized cut left files behind");
    check(!any_tmp(t.nvme), "an oversized cut left a .tmp behind");
    check(fold_file(t.manifest) == md5_before, "an oversized cut changed the ledger");
    check(live_gen() == 0, "an oversized cut moved a generation");

    // The idle tick over an oversized bank is one refusal and no spin.
    l6::pump();
    return fails;
}

// 6 -- the platter refusal that becomes a bank.
static int case_refusal_becomes_a_bank() {
    Tree t;
    make_dirs(t);
    std::string err;
    FixSpec f;
    f.path = t.gguf;
    f.layers.push_back(0);
    f.layers.push_back(1);
    unsigned long long fsz = 0;
    if (!write_gguf(f, fsz, err)) { check(false, "fixture: " + err); return fails; }
    std::vector<tier::Asset> as;
    as.push_back(gguf_asset("${L6S_hdd}/l6desk.gguf", "hdd", t.gguf));
    if (!write_ledger(t.manifest, t.model_id, as, err)) { check(false, "ledger: " + err); return fails; }
    ::setenv("FNX_L4_CATALOG", t.manifest.c_str(), 1);
    ::setenv("FNX_L6_DIRECT", "1", 1);
    ::setenv("FNX_L6_CUT", "1", 1);
    ::setenv("FNX_L6_DIRECT_L3_MIB", "0", 1);
    std::string why;
    if (!boot(t, why)) { check(false, "boot: " + why); return fails; }
    l6::bind_republish(&test_republish);
    l6::boot_report();
    const l6::Table* t0 = l6::table_at(0);
    if (!t0) { check(false, "table 0 is gone"); return fails; }
    check(live_gen() == 0, "the desk booted with a generation in front of it");

    // The refusal, asked the way a decode asks it. A row whose original sleeps on a platter is not reachable from a
    // hot path, and the refusal is the whole trigger.
    long long tb = -1, vb = -1;
    check(!l6::resolve_row(3, (unsigned char) tier::RouteDecodeHot, tb, vb, err),
          "a decode was allowed to read a platter original");
    check(err.find("promote") != std::string::npos, "the refusal is not Step 4a's sentence: " + err);
    check(tb == 0 && vb == 0, "the refusal named table/bank " + std::to_string(tb) + "/" + std::to_string(vb));
    check(l6::c().refused_route.load() == 1, "the refusal was not counted");
    check(l6::c().cut_asked.load() == 1, "the refusal queued " + std::to_string(l6::c().cut_asked.load()) + " cuts");
    // A second ask for the same bank is one job, not two.
    check(!l6::resolve_row(9, (unsigned char) tier::RoutePrefillBatch, tb, vb, err),
          "a prefill batch was also allowed the platter");
    check(l6::c().cut_asked.load() == 1, "ten refusals of one bank queued " + std::to_string(l6::c().cut_asked.load()));

    // The cut itself.
    l6::run_cuts(l6::fill_cap_bytes());
    check(l6::c().cut_made.load() == 1, "no bank landed: refused with " + std::string(l6::c().cut_refused.load() ? "one" : "no") + " refusal");
    const std::string landed = t.nvme + "/l6cut-0.bank128";
    check(exists(landed), "the bank did not land where the ledger's nvme tier says");
    check(exists(book::idx_path(landed)), "the bank landed without the index beside it");
    check(!any_tmp(t.nvme), "the cut left a .tmp behind");

    book::Idx ix;
    std::string berr;
    if (!bank_is_sound(landed, berr, &ix)) {
        check(false, "the landed bank is not a bank: " + berr);
    } else {
        check(ix.rows.size() == 10, "the bank answers " + std::to_string(ix.rows.size()) + " rows, ten were gathered");
        check(ix.tier_hint == "nvme", "the bank's own index says " + ix.tier_hint);
        check(ix.source.path_knob == "${L6S_SRC}", "the index names its source " + ix.source.path_knob);
        check(ix.source.file_format == "gguf", "the index says the source is " + ix.source.file_format);
        check(ix.model_id == t.model_id, "the index says the model is " + ix.model_id);
        bool same_rows = true;
        for (std::size_t q = 0; q < ix.rows.size(); ++q) {
            const long long ord = t0->expert_of_row(ix.rows[q].row_id);
            const l6::Expert* x = (ord < 0) ? nullptr : t0->expert(ord);
            if (!x) { same_rows = false; continue; }
            std::string what;
            if (!bank_row_matches(landed, ix.rows[q], *x, what)) { check(false, what); same_rows = false; }
        }
        check(same_rows, "the gathered rows are not the GGUF's bytes");
        check(ix.payload_crc64 != 0, "the bank sealed nothing");
    }
    // The drain is measured here too: the platter handed back exactly the extents it was read for, and the working
    // drive's side of the same cut handed back nothing.
    check(l6::c().drained_calls.load() == 30, "the cut advised " + std::to_string(l6::c().drained_calls.load()) +
                                                  " times for thirty extents");
    check(l6::c().drained_bytes.load() == 10 * kExpert, "the cut handed back " +
                                                            std::to_string(l6::c().drained_bytes.load() >> 20) +
                                                            " MiB for ten experts");

    // The ledger, and the generation.
    tier::Asset na;
    check(ledger_line(t.manifest, "l6cut-0.bank128", na), "the ledger does not name the bank that landed");
    check(na.tier_hint == "nvme", "the ledger priced the landed bank as " + na.tier_hint);
    check(na.idx_knob == na.path_knob + book::IDX_SUFFIX, "the ledger's index line is " + na.idx_knob);
    check(na.row_base == 0, "the ledger anchored a bank whose rows are absolute at " + std::to_string(na.row_base));
    check(na.size == book::BANK_BYTES, "the ledger recorded " + std::to_string(na.size) + " bytes for a bank");
    check(na.payload_crc64 == ix.payload_crc64, "the ledger's check value is not the index's");
    check(live_gen() == 1, "the cut did not turn the generation over: " + std::to_string(live_gen()));
    check(l6::c().republished.load() == 1, "the republish hook did not run");

    // The refusal is lifted: the new generation seats these rows on the working drive, and a hot read is allowed.
    check(l6::resolve_row(3, (unsigned char) tier::RouteDecodeHot, tb, vb, err),
          "the cut did not lift the refusal: " + err);
    {
        l4cat::Guard tab;
        tab.take(l4bank::pointed_ledger());
        std::string terr;
        check(tab && tab->route_ok(3, (unsigned char) tier::RouteDecodeHot, false, terr),
              "the engine's own gate still refuses a row the cut staged: " + terr);
    }
    // And a row nobody cut is still refused: a cut is a bank, not a whole model.
    check(!l6::resolve_row(12, (unsigned char) tier::RouteDecodeHot, tb, vb, err),
          "a row outside the cut answered as though it had been staged");
    check(tb == 0 && vb == 1, "the row outside the cut named " + std::to_string(tb) + "/" + std::to_string(vb));

    // Re-cutting a bank that already landed is one verification and no second write.
    const unsigned long long bank_md5 = fold_file(landed);
    const bool recut = l6::cut_one(0, 0, err);
    check(recut, "re-cutting a landed bank failed: " + err);
    check(l6::c().cut_made.load() == 1, "a bank that was already there was gathered a second time");
    check(fold_file(landed) == bank_md5, "re-cutting rewrote a bank nobody asked to rewrite");
    return fails;
}
// ------------------------------------------------------------------ the check values a read should answer
// Computed out of the fixture's own pattern, never out of the read being checked: a gather that answered the wrong
// bytes but folded them consistently would pass a self-referential expectation.
static unsigned long long expected_expert_crc(const l6::Expert& x) {
    std::vector<unsigned char> want = expected_expert(x);
    return book::crc64_xz(want.data(), want.size(), 0);
}

static unsigned long long expected_bank_crc(const l6::Table& t, long long vbank) {
    const l6::VBank* b = t.bank(vbank);
    if (!b) return 0;
    unsigned long long crc = 0;
    for (int q = 0; q < b->experts; ++q) {
        const l6::Expert* x = t.expert(b->first_expert + q);
        if (!x) return 0;
        std::vector<unsigned char> want = expected_expert(*x);
        crc = book::crc64_xz(want.data(), want.size(), crc);
    }
    return crc;
}

// Two layers of eight experts on a platter, an empty working drive, a ledger naming the original. The cases below
// differ in their doors, not in their bytes, so the fixture is one function rather than seven copies of it.
static const l6::Table* boot_fixture(Tree& t, bool cut_on, long long l3_mib, std::string& err) {
    make_dirs(t);
    FixSpec f;
    f.path = t.gguf;
    f.layers.push_back(0);
    f.layers.push_back(1);
    unsigned long long fsz = 0;
    if (!write_gguf(f, fsz, err)) return nullptr;
    std::vector<tier::Asset> as;
    as.push_back(gguf_asset("${L6S_hdd}/l6desk.gguf", "hdd", t.gguf));
    if (!write_ledger(t.manifest, t.model_id, as, err)) return nullptr;
    ::setenv("FNX_L4_CATALOG", t.manifest.c_str(), 1);
    ::setenv("FNX_L6_DIRECT", "1", 1);
    if (cut_on) ::setenv("FNX_L6_CUT", "1", 1);
    char num[32];
    std::snprintf(num, sizeof num, "%lld", l3_mib);
    ::setenv("FNX_L6_DIRECT_L3_MIB", num, 1);
    std::string why;
    if (!boot(t, why)) {
        err = "boot: " + why;
        return nullptr;
    }
    l6::bind_republish(&test_republish);
    l6::boot_report();
    return l6::table_at(0);
}

// 7 -- a cut's index names one file, so a GGUF in pieces is a refusal and not a bank.
static int case_multi_shard_cut_refused() {
    Tree t;
    make_dirs(t);
    std::string err;
    const std::string p1 = t.src + "/l6many-00001-of-00002.gguf";
    const std::string p2 = t.src + "/l6many-00002-of-00002.gguf";
    FixSpec f1;
    f1.path = p1;
    f1.layers.push_back(0);
    FixSpec f2;
    f2.path = p2;
    f2.layers.push_back(1);
    unsigned long long s1 = 0, s2 = 0;
    if (!write_gguf(f1, s1, err) || !write_gguf(f2, s2, err)) { check(false, "fixture: " + err); return fails; }
    std::vector<tier::Asset> as;
    as.push_back(gguf_asset("${L6S_hdd}/l6many-00001-of-00002.gguf", "hdd", p1));
    if (!write_ledger(t.manifest, t.model_id, as, err)) { check(false, "ledger: " + err); return fails; }
    ::setenv("FNX_L4_CATALOG", t.manifest.c_str(), 1);
    ::setenv("FNX_L6_DIRECT", "1", 1);
    ::setenv("FNX_L6_CUT", "1", 1);
    ::setenv("FNX_L6_DIRECT_L3_MIB", "0", 1);
    std::string why;
    if (!boot(t, why)) { check(false, "boot: " + why); return fails; }
    l6::bind_republish(&test_republish);
    l6::boot_report();
    const l6::Table* t0 = l6::table_at(0);
    if (!t0) { check(false, "table 0 is gone"); return fails; }
    check(t0->ok(), "a two-piece GGUF was refused the table: " + t0->why());
    check(t0->shard_count() == 2, "the loader found " + std::to_string(t0->shard_count()) + " shards of a two-piece GGUF");
    check(t0->expert_count() == kNexp * 2, "a two-piece GGUF resolved " + std::to_string(t0->expert_count()) +
                                               " experts, sixteen were asked");
    check(t0->bank_count() == 2, "sixteen experts grouped into " + std::to_string(t0->bank_count()) + " banks");

    // The reads are not the part that gives up: an expert sleeping in the second piece answers its bytes out of the
    // second piece, and the descriptor for it is opened on the way.
    const l6::Expert* up = t0->expert(kNexp);
    if (!up) { check(false, "the second piece resolved no expert"); return fails; }
    check(up->e[0].shard == 1, "an expert of the second piece is numbered to shard " + std::to_string(up->e[0].shard));
    {
        std::vector<unsigned char> want = expected_expert(*up);
        std::vector<unsigned char> got(want.size(), 0);
        unsigned long long crc = 0;
        const bool piece_ok = t0->read_expert(kNexp, got.data(), err, &crc);
        check(piece_ok, "the second piece could not be read: " + err);
        check(std::memcmp(got.data(), want.data(), want.size()) == 0,
              "an expert of the second piece answered other bytes");
        check(crc == expected_expert_crc(*up), "the second piece folded a check value its bytes do not answer");
    }

    // A cut is the part that refuses. One index, one source file, one invalidation rule -- an index sealed against
    // one shard and read from all of them is a rule that would quietly stop holding on the next re-shard.
    const unsigned long long md5_before = fold_file(t.manifest);
    check(!l6::cut_one(0, 1, err), "cut_one answered yes to a GGUF in two pieces");
    check(err.find("one source file") != std::string::npos, "the multi-shard refusal says something else: " + err);
    check(l6::c().cut_refused.load() == 1, "the multi-shard refusal was not counted");

    // The refusal a hot route raises goes the same way: asked once, run once, cooled down, nothing moved.
    long long tb = -1, vb = -1;
    check(!l6::resolve_row(3, (unsigned char) tier::RouteDecodeHot, tb, vb, err),
          "a hot route was allowed a platter original in pieces");
    check(tb == 0 && vb == 0, "the refusal named table/bank " + std::to_string(tb) + "/" + std::to_string(vb));
    check(l6::c().cut_asked.load() == 1, "the refusal queued " + std::to_string(l6::c().cut_asked.load()) + " asks");
    l6::run_cuts(l6::fill_cap_bytes());
    check(l6::c().cut_made.load() == 0, "a refused multi-shard cut landed a bank anyway");
    check(l6::c().cut_refused.load() == 2, "the idle tick did not refuse the same way");
    check(listing(t.nvme).empty(), "a refused cut left files on the working drive");
    check(!any_tmp(t.nvme), "a refused cut left a .tmp behind");
    check(fold_file(t.manifest) == md5_before, "a refused cut moved the ledger");
    check(live_gen() == 0, "a refused cut moved the generation");
    check(l6::c().republished.load() == 0, "a refused cut republished a generation");
    check(l6::c().cut_requeued.load() == 1, "the refused key was not put back for later");
    check(!l6::ask_cut(l6::cut_key(0, 0), t0->stamp(), 0, 0), "a refused key was worth asking again immediately");
    check(l6::c().cut_asked.load() == 1, "a cooling key was counted as a new ask");

    // And the read path is untouched by all of it: the same expert, the same bytes, the second time as well.
    {
        std::vector<unsigned char> want = expected_expert(*up);
        std::vector<unsigned char> got(want.size(), 0);
        unsigned long long crc = 0;
        const bool again_ok = t0->read_expert(kNexp, got.data(), err, &crc);
        check(again_ok, "the refusal broke the read path: " + err);
        check(std::memcmp(got.data(), want.data(), want.size()) == 0, "the refusal changed the bytes");
    }
    return fails;
}

// 8 -- a drive answer that goes wrong leaves the ledger, the generation and the drive exactly as they were.
static int case_write_refused_keeps_ledger() {
    Tree t;
    std::string err;
    const l6::Table* t0 = boot_fixture(t, true /* a cut may be asked */, 0 /* no seats */, err);
    if (!t0) { check(false, "fixture: " + err); return fails; }
    const unsigned long long md5_before = fold_file(t.manifest);
    const unsigned long long gen0 = live_gen();

    // The working drive will not take the file. Everything before the write -- the gather, the table, the plan --
    // already happened, and none of it may leave a trace behind.
    check(::chmod(t.nvme.c_str(), 0555) == 0, "cannot make the working drive read-only");
    check(!l6::cut_one(0, 0, err), "a cut answered success on a directory it cannot write");
    check(l6::c().cut_made.load() == 0, "a cut that could not write counted a bank");
    check(l6::c().cut_refused.load() == 1, "the write refusal was not counted");
    check(listing(t.nvme).empty(), "a refused cut left files on the working drive");
    check(!any_tmp(t.nvme), "a refused cut left a .tmp behind");
    check(fold_file(t.manifest) == md5_before, "a cut that could not write moved the ledger");
    check(live_gen() == gen0, "a cut that could not write moved the generation");
    check(l6::c().republished.load() == 0, "a cut that could not write republished");

    // Five refusals park the key: a hot route that keeps asking for an impossible bank costs five gathers, not one
    // per token. The desk resets the cooldown instead of waiting two seconds a round.
    const unsigned long long key = l6::cut_key(0, 0);
    for (int round = 0; round < 5; ++round) {
        l6::CutBook& CB = l6::cutbook();
        for (int k = 0; k < l6::kCutSlots; ++k) {
            if (CB.asks[k].used && CB.asks[k].key == key) CB.asks[k].cool_ms = 0;
        }
        check(l6::ask_cut(key, t0->stamp(), 0, 0), "round " + std::to_string(round) + " could not re-ask its key");
        l6::run_cuts(l6::fill_cap_bytes());
    }
    l6::CutBook& CB = l6::cutbook();
    int fails_seen = -1, parked = -1;
    for (int k = 0; k < l6::kCutSlots; ++k) {
        const l6::CutAsk& a = CB.asks[k];
        if (!a.used || a.key != key) continue;
        fails_seen = a.fails;
        parked = a.parked ? 1 : 0;
    }
    check(fails_seen == 5, "the key carries " + std::to_string(fails_seen) + " refusals, five were asked");
    check(parked == 1, "five refusals did not park the key");
    check(!l6::ask_cut(key, t0->stamp(), 0, 0), "a parked key was worth asking again");
    check(l6::c().cut_made.load() == 0 && l6::c().cut_refused.load() == 6,
          "the parked key moved " + std::to_string(l6::c().cut_made.load()) + " banks");
    check(listing(t.nvme).empty(), "six refused cuts left files behind");
    check(fold_file(t.manifest) == md5_before, "six refused cuts moved the ledger");

    // A parked key is parked, not poisoned: a different bank of the same model lands the moment the drive answers.
    check(::chmod(t.nvme.c_str(), 0755) == 0, "cannot make the working drive writable again");
    check(l6::ask_cut(l6::cut_key(0, 1), t0->stamp(), 0, 1), "a fresh key could not be asked once the drive answered");
    l6::run_cuts(l6::fill_cap_bytes());
    check(l6::c().cut_made.load() == 1, "the cut did not land once the working drive could be written");
    check(exists(t.nvme + "/l6cut-1.bank128"), "the recovered bank landed under another name");
    check(!any_tmp(t.nvme), "the recovered cut left a .tmp behind");
    book::Idx ix;
    check(l6::c().cut_refused.load() == 6, "the recovery counted a refusal of its own");
    std::string berr;
    check(bank_is_sound(t.nvme + "/l6cut-1.bank128", berr, &ix), "the recovered bank is not a bank: " + berr);
    check(ix.rows.size() == 6, "the second bank answers " + std::to_string(ix.rows.size()) + " rows, six were gathered");
    tier::Asset na;
    check(ledger_line(t.manifest, "l6cut-1.bank128", na), "the ledger does not name the recovered bank");
    check(na.row_base == 0, "the recovered bank anchored at " + std::to_string(na.row_base));
    check(live_gen() == gen0 + 1, "the recovered cut did not turn the generation over: " + std::to_string(gen0) +
                                      " -> " + std::to_string(live_gen()));
    check(l6::c().republished.load() == 1, "the recovered cut did not republish");
    check(!l6::ask_cut(key, t0->stamp(), 0, 0), "a parked key came back to life on its own");
    return fails;
}

// 9 -- a header this build cannot turn into experts is counted and skipped, not fatal.
static int case_bad_headers_are_counted() {
    Tree t;
    make_dirs(t);
    std::string err;
    {   // a ggml type this build has no shape for
        FixSpec f;
        f.path = t.root + "/bad_type.gguf";
        f.type = 99;
        f.layers.push_back(0);
        unsigned long long sz = 0;
        if (!write_gguf(f, sz, err)) { check(false, "fixture: " + err); return fails; }
        l6::Table tb;
        check(!tb.load(f.path, err), "a table swallowed a tensor type it has no shape for");
        check(!tb.ok() && !tb.why().empty(), "a refused table still calls itself open");
        check(tb.why().find("no shape for") != std::string::npos, "the type refusal says something else: " + tb.why());
        check(tb.expert_count() == 0 && tb.bank_count() == 0, "a refused table built rows anyway");
    }
    {   // a GGUF of dense tensors only
        FixSpec f;
        f.path = t.root + "/bad_dense.gguf";
        f.no_experts = true;
        f.layers.push_back(0);
        unsigned long long sz = 0;
        if (!write_gguf(f, sz, err)) { check(false, "fixture: " + err); return fails; }
        l6::Table tb;
        check(!tb.load(f.path, err), "a table made experts out of a file that has none");
        check(tb.why().find("no expert tensor") != std::string::npos,
              "the dense refusal says something else: " + tb.why());
    }
    {   // dimensions that disagree with the metadata
        FixSpec f;
        f.path = t.root + "/bad_dims.gguf";
        f.dim_mismatch = true;
        f.layers.push_back(0);
        unsigned long long sz = 0;
        if (!write_gguf(f, sz, err)) { check(false, "fixture: " + err); return fails; }
        l6::Table tb;
        check(!tb.load(f.path, err), "a table picked an expert axis out of a file that contradicts itself");
        check(tb.why().find("per expert and the file says an embedding of") != std::string::npos,
              "the dimension refusal says something else: " + tb.why());
    }
    {   // not a GGUF at all
        FixSpec f;
        f.path = t.root + "/bad_magic.gguf";
        f.bad_magic = true;
        f.layers.push_back(0);
        unsigned long long sz = 0;
        if (!write_gguf(f, sz, err)) { check(false, "fixture: " + err); return fails; }
        l6::Table tb;
        check(!tb.load(f.path, err), "a table read a header it should not have recognised");
        check(tb.why().find("is not a GGUF") != std::string::npos,
              "the magic refusal says something else: " + tb.why());
    }

    // The boot walk: one good GGUF, one bad one, one table, one counted skip and one line about it.
    {
        FixSpec good;
        good.path = t.gguf;
        good.layers.push_back(0);
        good.layers.push_back(1);
        unsigned long long sz = 0;
        if (!write_gguf(good, sz, err)) { check(false, "fixture: " + err); return fails; }
        const std::string bad = t.src + "/l6bad.gguf";
        FixSpec badf;
        badf.path = bad;
        badf.dim_mismatch = true;
        badf.layers.push_back(3);   // rows nobody else in this ledger would have answered
        if (!write_gguf(badf, sz, err)) { check(false, "fixture: " + err); return fails; }
        std::vector<tier::Asset> as;
        as.push_back(gguf_asset("${L6S_hdd}/l6desk.gguf", "hdd", t.gguf));
        as.push_back(gguf_asset("${L6S_hdd}/l6bad.gguf", "hdd", bad));
        if (!write_ledger(t.manifest, t.model_id, as, err)) { check(false, "ledger: " + err); return fails; }
        ::setenv("FNX_L4_CATALOG", t.manifest.c_str(), 1);
        ::setenv("FNX_L6_DIRECT", "1", 1);
        ::setenv("FNX_L6_CUT", "1", 1);
        ::setenv("FNX_L6_DIRECT_L3_MIB", "0", 1);
        std::string why;
        if (!boot(t, why)) { check(false, "boot: " + why); return fails; }
        l6::bind_republish(&test_republish);
        l6::boot_report();
        check(l6::table_count() == 1, "the boot built " + std::to_string(l6::table_count()) +
                                          " tables out of one readable GGUF and one unreadable one");
        check(l6::c().refused_shape.load() == 1, "the skipped GGUF was not counted as a shape refusal");
        const l6::Table* t0 = l6::table_at(0);
        check(t0 && t0->ok(), "the readable GGUF was taken down with the unreadable one");
        check(t0 && t0->expert_count() == kNexp * 2, "the readable table resolved the wrong number of experts");

        // The rows only the bad header would have covered are nobody's rows, and a cut against a table that was
        // never built is a sentence, not a crash.
        long long tb = -1, vb = -1;
        check(!l6::resolve_row(3 * kNexp + 1, (unsigned char) tier::RouteDecodeHot, tb, vb, err),
              "a row only the bad header had answered as though it had a bank");
        check(err.find("no virtual bank") != std::string::npos, "the missing row says something else: " + err);
        check(tb == -1 && vb == -1, "the missing row answered " + std::to_string(tb) + "/" + std::to_string(vb));
        std::string cp;
        check(!l6::cut_path_of(1, 0, cp), "the skipped GGUF still holds a cut slot");
        check(!l6::cut_one(1, 0, err), "a cut ran against a table that was never built");
        check(err.find("no entry") != std::string::npos, "the missing-table refusal says something else: " + err);
        check(listing(t.nvme).empty(), "a skipped GGUF put a file on the working drive");
    }
    return fails;
}

// 10 -- the platter hands its pages back; the working drive keeps its.
static int case_drain_is_the_platters_side() {
    Tree t;
    std::string err;
    const l6::Table* t0 = boot_fixture(t, false /* no cut: this case reads only */, 0 /* no seats */, err);
    if (!t0) { check(false, "fixture: " + err); return fails; }
    ::unsetenv("FNX_L6_DIRECT_DRAIN");
    check(l6::drain_armed(), "an absent FNX_L6_DIRECT_DRAIN is not the design's default");
    check(l6::c().drained_calls.load() == 0 && l6::c().drained_bytes.load() == 0, "the boot drained a drive");

    // One bank of gathered reads: thirty extents of 4 MiB. A 4 MiB extent never reaches a 16 MiB run, so each extent
    // hands its own tail back -- one advise per extent read, and never one per piece.
    {
        const l6::VBank* b = t0->bank(0);
        std::vector<unsigned char> got((std::size_t) b->payload, 0);
        unsigned long long crc = 0;
        const bool bank_ok = t0->read_bank(0, got.data(), err, &crc);
        check(bank_ok, "bank 0 could not be read: " + err);
        check(crc == expected_bank_crc(*t0, 0), "bank 0 folded a check value its bytes do not answer");
    }
    check(l6::c().drained_calls.load() == 30, "one bank advised " + std::to_string(l6::c().drained_calls.load()) +
                                                  " times for thirty extents");
    check(l6::c().drained_bytes.load() == 10 * kExpert, "the drain handed back " +
                                                            std::to_string(l6::c().drained_bytes.load() >> 20) +
                                                            " MiB for 120 MiB of reads");

    // Shut: the same read, the same answer, and no advise at all. The read is not the thing the knob turns off.
    const int calls0 = l6::c().drained_calls.load();
    const unsigned long long bytes0 = l6::c().drained_bytes.load();
    ::setenv("FNX_L6_DIRECT_DRAIN", "0", 1);
    check(!l6::drain_armed(), "FNX_L6_DIRECT_DRAIN=0 still drains");
    {
        const l6::VBank* b = t0->bank(1);
        std::vector<unsigned char> got((std::size_t) b->payload, 0);
        unsigned long long crc = 0;
        check(t0->read_bank(1, got.data(), err, &crc), "a read stopped when the drain was shut");
        check(crc == expected_bank_crc(*t0, 1), "a drain-less read answered other bytes");
    }
    check(l6::c().drained_calls.load() == calls0,
          "a shut drain advised " + std::to_string(l6::c().drained_calls.load() - calls0) + " more times");
    check(l6::c().drained_bytes.load() == bytes0, "a shut drain handed back " +
                                                      std::to_string(l6::c().drained_bytes.load() - bytes0) + " bytes");

    // And back on: the second bank's eighteen extents count, which is the counting working and not a one-off.
    ::setenv("FNX_L6_DIRECT_DRAIN", "1", 1);
    {
        const l6::VBank* b = t0->bank(1);
        std::vector<unsigned char> got((std::size_t) b->payload, 0);
        unsigned long long crc = 0;
        check(t0->read_bank(1, got.data(), err, &crc), "a read stopped when the drain came back on");
    }
    check(l6::c().drained_calls.load() == calls0 + 18,
          "the second bank advised " + std::to_string(l6::c().drained_calls.load() - calls0) + " times, eighteen were asked");
    check(l6::c().drained_bytes.load() == bytes0 + 6 * kExpert, "the second bank handed back " +
                                                                    std::to_string((l6::c().drained_bytes.load() - bytes0) >> 20) +
                                                                    " MiB for 72 MiB");
    // The destination half of this promise -- that a cut's own `.tmp` and landed bank are never dropped -- is measured
    // in case 6, where one 128 MiB bank gathers and the advise count stays exactly the source's thirty extents.
    return fails;
}

// 11 -- the phase gate pauses at a piece boundary, and never starves a bank.
static int case_gate_pauses_and_never_starves() {
    Tree t;
    std::string err;
    const l6::Table* t0 = boot_fixture(t, false, 0, err);
    if (!t0) { check(false, "fixture: " + err); return fails; }
    ::setenv("FNX_L6_DIRECT_GATE_MAX_WAIT_MS", "60", 1);
    check(l6::gate_max_wait_ms() == 60, "the ceiling reads as " + std::to_string(l6::gate_max_wait_ms()) + " ms");

    // One expert is three extents of 4 MiB, and a piece is 1 MiB: twelve boundaries, and a 60 ms ceiling that buys
    // three of them. The read finishing anyway is the whole point -- late beats never.
    const l6::Expert* x = t0->expert(0);
    if (!x) { check(false, "expert 0 is gone"); return fails; }
    std::vector<unsigned char> want = expected_expert(*x);
    std::vector<unsigned char> got(want.size(), 0);

    // Unknown phase -- a desk run, a tool, a front end that is not tools/sfnx.cpp: never waited on, because a gather
    // that waits for a witness nobody publishes is a gather that never finishes.
    check(l4stage::phase_now() == l4stage::kPhaseUnknown,
          "the witness did not start unknown: " + std::to_string(l4stage::phase_now()));
    check(l6::phase_unknown_or_quiet(), "an unknown phase is not a phase to work in");
    {
        unsigned long long crc = 0;
        const bool unk_ok = t0->read_expert(0, got.data(), err, &crc);
        check(unk_ok, "an unknown phase stopped the read: " + err);
        check(crc == expected_expert_crc(*x), "an unknown phase changed the bytes");
    }
    check(l6::c().gated.load() == 0 && l6::c().gate_ms.load() == 0,
          "an unknown phase waited on a witness nobody published: " + std::to_string(l6::c().gated.load()) +
              " pauses");

    // Hot: exactly three boundaries held, exactly the ceiling slept, and the answer is still the file's bytes.
    l4stage::set_phase(false);   // the witness's argument is "quiet"; false is hot
    check(l4stage::phase_now() == l4stage::kPhaseHot, "the witness did not go hot: " + std::to_string(l4stage::phase_now()));
    check(!l6::phase_unknown_or_quiet(), "a hot phase answered as a quiet one");
    {
        unsigned long long crc = 0;
        const bool hot_ok = t0->read_expert(0, got.data(), err, &crc);
        check(hot_ok, "a hot phase stopped the read: " + err);
        check(crc == expected_expert_crc(*x), "a hot phase changed the bytes");
    }
    check(l6::c().gated.load() == 3, "a hot gate held " + std::to_string(l6::c().gated.load()) +
                                         " boundaries, three is a 60 ms ceiling at a 20 ms step");
    check(l6::c().gate_ms.load() == 60, "the gate slept " + std::to_string(l6::c().gate_ms.load()) +
                                            " ms against a 60 ms ceiling");

    // Quiet: the same read costs the gate nothing, and nothing is remembered between the two.
    l4stage::set_phase(true);
    {
        unsigned long long crc = 0;
        const bool quiet_ok = t0->read_expert(0, got.data(), err, &crc);
        check(quiet_ok, "a quiet window stopped the read: " + err);
        check(crc == expected_expert_crc(*x), "a quiet window changed the bytes");
    }
    check(l6::c().gated.load() == 3, "a quiet window paused " + std::to_string(l6::c().gated.load() - 3) +
                                         " more boundaries");
    check(l6::c().gate_ms.load() == 60, "a quiet window slept again");
    check(std::memcmp(got.data(), want.data(), want.size()) == 0, "the bytes moved between phases");

    // A ceiling of zero is the operator's answer to "never wait": the gate counts what it skipped and goes.
    ::setenv("FNX_L6_DIRECT_GATE_MAX_WAIT_MS", "0", 1);
    l4stage::set_phase(false);
    {
        unsigned long long crc = 0;
        const bool zero_ok = t0->read_expert(0, got.data(), err, &crc);
        check(zero_ok, "a zero ceiling stopped the read: " + err);
    }
    check(l6::c().gated.load() == 3 && l6::c().gate_ms.load() == 60,
          "a zero ceiling still slept " + std::to_string(l6::c().gate_ms.load() - 60) + " ms");
    return fails;
}

// 12 -- eight threads read banks and rows while seats are filled, looked up, retired and reaped underneath them.
static int case_threads_read_and_reseat() {
    Tree t;
    std::string err;
    const l6::Table* t0 = boot_fixture(t, false, 256 /* two seats: both banks fit */, err);
    if (!t0) { check(false, "fixture: " + err); return fails; }
    const int kExperts = (int) t0->expert_count();
    const int kBanks = (int) t0->bank_count();
    if (kExperts <= 0 || kBanks <= 0) { check(false, "the fixture resolved nothing to read"); return fails; }

    // What every answer has to look like, worked out before any thread starts -- so a thread cannot both produce and
    // bless the bytes it is checking.
    std::vector<unsigned long long> want_exp((std::size_t) kExperts, 0), want_bank((std::size_t) kBanks, 0);
    std::vector<unsigned long long> bank_len((std::size_t) kBanks, 0);
    for (int k = 0; k < kExperts; ++k) {
        const l6::Expert* x = t0->expert(k);
        if (!x) { check(false, "expert " + std::to_string(k) + " is gone"); return fails; }
        want_exp[(std::size_t) k] = expected_expert_crc(*x);
    }
    for (int v = 0; v < kBanks; ++v) {
        const l6::VBank* b = t0->bank(v);
        if (!b) { check(false, "bank " + std::to_string(v) + " is gone"); return fails; }
        bank_len[(std::size_t) v] = b->payload;
        std::vector<unsigned char> got((std::size_t) b->payload, 0);
        unsigned long long crc = 0;
        if (!t0->read_bank(v, got.data(), err, &crc)) { check(false, "bank " + std::to_string(v) + ": " + err); return fails; }
        want_bank[(std::size_t) v] = expected_bank_crc(*t0, v);
        check(crc == want_bank[(std::size_t) v], "bank " + std::to_string(v) + " answered a check value its bytes do not answer");
    }

    std::atomic<int> hits{0}, fills{0}, refusals{0}, bad_crc{0}, read_fail{0}, enoent{0}, seats_over{0};
    const int kThreads = 8;
    std::vector<std::thread> crew;
    for (int id = 0; id < kThreads; ++id) {
        crew.push_back(std::thread([&, id] {
            std::string e;
            const l6::Expert* x0 = t0->expert(0);
            std::vector<unsigned char> buf(x0 ? (std::size_t) x0->bytes : 1, 0);
            for (int round = 0; round < 12; ++round) {
                const long long v = (long long) ((round + id) % kBanks);
                {
                    l6::Guard g = l6::pool_look(0, v);
                    if (g.ok()) {
                        hits.fetch_add(1, std::memory_order_relaxed);
                        if (g.crc() != want_bank[(std::size_t) v] || g.bytes() != bank_len[(std::size_t) v])
                            bad_crc.fetch_add(1, std::memory_order_relaxed);
                    } else if (l6::pool_fill(0, *t0, v, e)) {
                        fills.fetch_add(1, std::memory_order_relaxed);
                    } else {
                        refusals.fetch_add(1, std::memory_order_relaxed);
                    }
                }
                const long long ord = (long long) (((long long) id * 7 + round * 3) % kExperts);
                const l6::Expert* x = t0->expert(ord);
                if (x && (unsigned long long) buf.size() != x->bytes) buf.assign((std::size_t) x->bytes, 0);
                unsigned long long crc = 0;
                if (!t0->read_expert(ord, buf.data(), e, &crc)) {
                    read_fail.fetch_add(1, std::memory_order_relaxed);
                    if (e.find("No such file") != std::string::npos) enoent.fetch_add(1, std::memory_order_relaxed);
                } else if (crc != want_exp[(std::size_t) ord]) {
                    bad_crc.fetch_add(1, std::memory_order_relaxed);
                }
                {   // the ceiling, read where it is written: the pool's own mutex, never a bare load of a shared figure
                    std::lock_guard<std::mutex> lk(l6::pool().mu);
                    if (l6::pool().charged > l6::pool().cap) seats_over.fetch_add(1, std::memory_order_relaxed);
                }
                if (round % 3 == 2) l6::pool_retire(0, v);
                if (round % 5 == 4) l6::pool_reap();
            }
        }));
    }
    for (std::thread& th : crew) th.join();

    check(read_fail.load() == 0, "a reader failed " + std::to_string(read_fail.load()) + " times");
    check(enoent.load() == 0, "a reader saw ENOENT under a seat swap");
    check(bad_crc.load() == 0, "a seat or a read answered other bytes " + std::to_string(bad_crc.load()) + " times");
    check(hits.load() > 0, "eight threads never once found a seat to hold");
    check(fills.load() > 0, "eight threads never once filled a seat");
    check(seats_over.load() == 0, "the pool stood above its cap " + std::to_string(seats_over.load()) + " times");
    check(l6::c().writebacks.load() == 0, "a seat was written back under concurrency");

    // Quiescent accounting: the charge is exactly the bytes the seats hold, published or on their way.
    l6::Pool& P = l6::pool();
    unsigned long long sum = 0;
    for (int k = 0; k < P.n_seats; ++k) {
        const l6::Seat& s = P.seats[k];
        if (s.mem || s.filling.load(std::memory_order_acquire)) sum += s.payload;
    }
    check(sum == P.charged, "the pool charges " + std::to_string(P.charged >> 20) + " MiB and its seats hold " +
                                std::to_string(sum >> 20));
    check(P.charged <= P.cap, "the pool charges " + std::to_string(P.charged >> 20) + " MiB against a cap of " +
                                   std::to_string(P.cap >> 20));

    // Every standing seat is still the original's byte for byte, and taking them all out costs no write.
    for (long long v = 0; v < (long long) kBanks; ++v) {
        l6::Guard g = l6::pool_look(0, v);
        if (g.ok()) check(seat_matches(g, t0, v), "a seat that survived eight threads is not the original's bytes");
    }
    l6::pool_reap();
    const int standing = l6::pool_seat_count();
    check(standing <= P.n_seats, "the pool counts more seats than it has");
    for (long long v = 0; v < (long long) kBanks; ++v) l6::pool_retire(0, v);
    const int freed = l6::pool_reap();
    check(freed == standing, "the reap freed " + std::to_string(freed) + " of " +
                                  std::to_string(standing) + " standing seats");
    check(l6::pool_seat_count() == 0, "a reaped pool still counts a seat");
    check(P.charged == 0, "a reaped pool still charges " + std::to_string(P.charged >> 20) + " MiB");
    check(l6::c().writebacks.load() == 0, "the reap wrote something back");
    return fails;
}

// 13 -- the ggml tables are pinned to the loader's, number by number.
// 14 -- what the idle tick prints. A run that never cuts still gathers banks: without a line for the seat walk, a
// machine that read two banks of the GGUF logs a boot line full of zeroes (design 7.1's 観測契約).
static int case_idle_tick_prints_what_it_seats() {
    Tree t;
    std::string err;
    ::setenv("FNX_L6_DIRECT_LOG_EVERY", "1", 1);   // one line per bank, which is what a runner asks for
    const l6::Table* t0 = boot_fixture(t, false /* the seat walk alone: no cut, no ledger write */, 256, err);
    if (!t0) { check(false, "fixture: " + err); return fails; }
    const int tasks0 = task_count();
    check(l6::c().seats_seated.load() == 0, "the boot itself seated a bank");
    l6::pump();
    check(l6::c().seats_seated.load() == 1, "one idle tick seated " +
                                                std::to_string(l6::c().seats_seated.load()) + " banks");
    l6::pump();
    check(l6::c().seats_seated.load() == 2, "two idle ticks seated " +
                                                std::to_string(l6::c().seats_seated.load()) + " banks");
    l6::pump();
    check(l6::c().seats_seated.load() == 2, "an idle tick past the last bank seated another one");
    const l6::Counters& k = l6::c();
    check(k.reads_bank.load() == 2, "the seat walk read " + std::to_string(k.reads_bank.load()) + " banks for two seats");
    check(k.reads_expert.load() == 0, "the seat walk read an expert it was not asked for");
    check(k.read_bytes.load() == 120 * kMib + 72 * kMib, "two banks of seats read " +
                                                             std::to_string(k.read_bytes.load() >> 20) + " MiB");
    check(k.drained_calls.load() >= 1, "the seat walk read 192 MiB and handed no page back");
    check(k.gated.load() == 0, "the seat walk paused at a gate nobody was hot behind");
    check(k.writebacks.load() == 0, "an idle seat fill wrote something back");
    check(k.seats_evicted.load() == 0, "two banks of seats pushed a seat out under a 256 MiB cap");
    check(listing(t.nvme).empty(), "the seat walk left a file on the working drive");
    check(task_count() == tasks0, "the idle tick started a thread of its own: " + std::to_string(tasks0) +
                                      " -> " + std::to_string(task_count()));
    return fails;
}

static int case_ggml_tables_are_pinned() {
    // src/gguf.cpp:50-70 (type_info) and src/gguf.hpp:24-26 (the T_* numbering), row by row. A table this header
    // carries on its own is a second opinion, and a second opinion that drifts is an expert read at the wrong stride.
    struct Row {
        unsigned int id;
        const char* name;
        int block, bytes;
    };
    static const Row kLoader[] = {
        {0, "f32", 1, 4},     {1, "f16", 1, 2},     {2, "q4_0", 32, 18},   {3, "q4_1", 32, 20},
        {6, "q5_0", 32, 22},  {7, "q5_1", 32, 24},  {8, "q8_0", 32, 34},   {9, "q8_1", 32, 36},
        {10, "q2_k", 256, 84}, {11, "q3_k", 256, 110}, {12, "q4_k", 256, 144}, {13, "q5_k", 256, 176},
        {14, "q6_k", 256, 210}, {18, "iq3_xxs", 256, 98}, {20, "iq4_nl", 32, 18}, {21, "iq3_s", 256, 110},
        {22, "iq2_s", 256, 82}, {23, "iq4_xs", 256, 136}, {30, "bf16", 1, 2}, {42, "q2_0", 64, 18},
    };
    for (std::size_t k = 0; k < sizeof(kLoader) / sizeof(kLoader[0]); ++k) {
        int block = -1, bytes = -1;
        check(l6::ggml_shape(kLoader[k].id, block, bytes),
              "this build has no shape for ggml type " + std::to_string(kLoader[k].id) +
                  ", which src/gguf.cpp:50-70 does have");
        check(block == kLoader[k].block && bytes == kLoader[k].bytes,
              "ggml type " + std::to_string(kLoader[k].id) + " is " + std::to_string(block) + "/" +
                  std::to_string(bytes) + " here and " + std::to_string(kLoader[k].block) + "/" +
                  std::to_string(kLoader[k].bytes) + " in the loader");
        check(l6::ggml_name(kLoader[k].id) == kLoader[k].name,
              "ggml type " + std::to_string(kLoader[k].id) + " names itself " + l6::ggml_name(kLoader[k].id) +
                  " and the loader's name is " + kLoader[k].name);
    }
    // The ids neither side knows. Q8_K (15) is the honest example: real files carry it, this engine has no shape for
    // it, and a table that guessed a stride for it would read an expert at the wrong one.
    static const unsigned int kBothRefuse[] = {4, 5, 15, 16, 17, 19, 24, 25, 26, 27, 28, 29, 31, 41, 43, 99};
    for (std::size_t k = 0; k < sizeof(kBothRefuse) / sizeof(kBothRefuse[0]); ++k) {
        int block = 0, bytes = 0;
        check(!l6::ggml_shape(kBothRefuse[k], block, bytes),
              "this build invented a shape for ggml type " + std::to_string(kBothRefuse[k]) +
                  ", which src/gguf.cpp:50-70 refuses");
        check(l6::ggml_name(kBothRefuse[k]) == "unknown",
              "ggml type " + std::to_string(kBothRefuse[k]) + " names itself " + l6::ggml_name(kBothRefuse[k]));
    }

    // The metadata numbering, where the one real trap is: 6 is FLOAT32 and 7 is BOOL. A copy that took 7 for a float
    // would skip a token-score array at a quarter of its length and lose the tensor table behind it.
    struct Sc {
        unsigned int id;
        int width;
    };
    static const Sc kScalar[] = {
        {0, 1}, {1, 1}, {2, 2}, {3, 2}, {4, 4}, {5, 4}, {6, 4}, {7, 1}, {8, -1}, {9, -1}, {10, 8}, {11, 8},
        {12, 8}, {13, -1},
    };
    for (std::size_t k = 0; k < sizeof(kScalar) / sizeof(kScalar[0]); ++k) {
        check(l6::ggml_scalar_size(kScalar[k].id) == kScalar[k].width,
              "metadata type " + std::to_string(kScalar[k].id) + " is " +
                  std::to_string(l6::ggml_scalar_size(kScalar[k].id)) + " bytes here and " +
                  std::to_string(kScalar[k].width) + " in src/gguf.cpp:100-108");
    }
    // The scalar reader follows the same split: 6 and 12 are read as floats by the caller, never widened here.
    {
        unsigned char mem[8];
        for (int k = 0; k < 8; ++k) mem[k] = (unsigned char) k;
        l6::Cur c{mem, mem + sizeof mem, false};
        long long v = 0;
        check(l6::read_scalar(c, 5, v) && v == 0x03020100, "an INT32 metadata value read as " + std::to_string(v));
        l6::Cur c2{mem, mem + sizeof mem, false};
        check(!l6::read_scalar(c2, 6, v), "the scalar reader widened a FLOAT32, which the caller reads as a float");
        l6::Cur c3{mem, mem + sizeof mem, false};
        check(!l6::read_scalar(c3, 8, v), "the scalar reader took a STRING for a scalar");
    }
    return fails;
}

// ------------------------------------------------------------------ the table
struct Case {
    const char* name;
    int (*fn)();
    int min_lines, max_lines;   // how many `fnx: l6direct:` lines the case may print
};

static const Case kCases[] = {
    {"off_is_nothing", case_off_is_nothing, 0, 0},
    {"roundtrip_expert", case_roundtrip_expert, 1, 1},
    {"bank_grouping", case_bank_grouping, 0, 0},
    {"seat_pool_drops", case_seat_pool_drops, 1, 1},
    {"oversized_bank", case_oversized_bank, 1, 1},
    {"refusal_becomes_a_bank", case_refusal_becomes_a_bank, 3, 3},
    {"multi_shard_cut_refused", case_multi_shard_cut_refused, 1, 1},
    {"write_refused_keeps_ledger", case_write_refused_keeps_ledger, 2, 2},
    {"bad_headers_are_counted", case_bad_headers_are_counted, 1, 1},
    {"drain_is_the_platters_side", case_drain_is_the_platters_side, 1, 1},
    {"gate_pauses_and_never_starves", case_gate_pauses_and_never_starves, 1, 1},
    {"threads_read_and_reseat", case_threads_read_and_reseat, 1, 1},
    {"idle_tick_prints_what_it_seats", case_idle_tick_prints_what_it_seats, 3, 3},
    {"ggml_tables_are_pinned", case_ggml_tables_are_pinned, 0, 0},
};

int main() {
    // One case, in this process, for a debugger and for the sanitizer runs: L6DT_ONE=<case name>. The children below
    // fork, and a child that dies on a signal leaves nothing behind but an exit status.
    if (const char* one = std::getenv("L6DT_ONE")) {
        for (std::size_t k = 0; k < sizeof(kCases) / sizeof(kCases[0]); ++k) {
            if (std::strcmp(kCases[k].name, one) != 0) continue;
            ::setenv("L6DT_CASE", one, 1);
            const int mine = kCases[k].fn();
            std::printf("%s %-32s fails=%d\n", mine == 0 ? "ok  " : "FAIL", kCases[k].name, mine);
            return mine == 0 ? 0 : 1;
        }
        std::printf("l6_direct_test: no case named %s\n", one);
        return 2;
    }
    int failed_cases = 0;
    for (std::size_t k = 0; k < sizeof(kCases) / sizeof(kCases[0]); ++k) {
        ::setenv("L6DT_CASE", kCases[k].name, 1);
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
        const int printed = l6_lines(body);
        std::string bad_line;
        const bool shaped = line_is_well_formed(body, bad_line);
        const bool exited = WIFEXITED(st) && WEXITSTATUS(st) == 0;
        const bool counted = printed >= kCases[k].min_lines &&
                             (kCases[k].max_lines < 0 || printed <= kCases[k].max_lines);
        const bool ok = exited && shaped && counted;
        std::printf("%s %-32s l6_lines=%d wants=%d..%d\n", ok ? "ok  " : "FAIL", kCases[k].name, printed,
                    kCases[k].min_lines, kCases[k].max_lines);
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
        std::printf("l6_direct_test: %d case(s) failed\n", failed_cases);
        return 1;
    }
    std::printf("l6_direct_test: %d cases, every one of them its own process\n",
                (int) (sizeof(kCases) / sizeof(kCases[0])));
    return 0;
}
