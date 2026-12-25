//  Step 6b: quantize in the quiet window and crystallize the bank a ledger can name -- the desk test
//  (docs/step6_idle_quant_and_heterogeneous_routing_design.md 5.2, 5.3, 5.4, 7.2, 8-3 案 A).
//
//  Ten questions, each in its own child process: the doors are pointers read once per process
//  (src/l6_idle.hpp:84), so a case that wants FNX_L6_IDLE_QUANT=1 cannot share a process with one that wants it shut.
//
//    1. off is nothing at all: no job book, no drive byte read, no `.bank128` written, no line printed, no thread
//       started, and the ledger untouched -- with a real GGUF asset on a real ledger right in front of it.
//    2. the quiet window crystallizes. One pump gathers one 128 MiB virtual bank, encodes every row into the mother
//       ship's own type, lands `.bank128` plus `.idx` behind `.tmp` -> check value -> fsync -> rename, appends the
//       asset behind the ledger's `.lock`, turns the generation over, and the rows that used to sleep in a GGUF
//       answer out of a bank afterwards. The row bytes are a re-encode this test computes itself, per extent, and
//       the error against the source floats is inside one Q8_0 block's bound -- lossy on purpose, bounded by design.
//    3. a window that comes up mid-encode stops the pass at a chunk boundary and costs nothing: the job keeps both
//       buffers and its position, nothing is written, the ledger and the generation stay where they were, and the
//       next quiet window continues from the byte the first one stopped at -- landing the same bank, byte for byte.
//    4. a graded type the host has a reader for but no encoder for goes through unchanged and says so, row for row,
//       instead of being guessed into another format.
//    5. `FNX_L6_QUANT_TARGET=delta` is Step 7's difference shelf, and 6b refuses it in one sentence rather than
//       writing something the Step 4d contract does not describe.
//    6. one NaN in one extent stops the whole bank -- five refusals park that key, and the sweep walks past a parked
//       bank to the next one, which lands. Fail-closed means the drive holds the second bank and the first bank's
//       name, and the ledger grew by exactly one asset.
//    7. a working drive that will not take the file leaves nothing behind: no `.new`, no `.tmp`, no asset, no
//       generation, and the workspace is dropped -- then the drive answers, the cooled-down bank lands, and the
//       cursor comes back to the bank that failed instead of walking past it.
//    8. steady state is a compare and no I/O: two banks land, every further pump prints nothing and counts a skip,
//       and no thread was ever started.
//    9. eight threads read the GGUF and the seat table while the crystallization lands and the generation turns
//       over underneath them: no read answers ENOENT, every byte that came out is the byte the model holds, and a
//       row that answers out of a bank still routes.
//   10. the knobs answer the design's numbers -- 16 MiB chunks, a 20 s gate ceiling, the mother ship's format -- and
//       the per-layer target table answers f32/f16/bf16 -> Q8_0 and everything else unchanged.
//
//  What is *not* re-litigated here: the engine's own decode reading a crystallized bank (Step 6c), and the parity
//  question src/l4_bank_fill_test.cpp owns. What this file insists on is that a crystallization is all-or-nothing,
//  that it never touches a hot window, and that a ledger never moves without a verified bank under it.
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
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
#include "../src/l6_idle.hpp"
#include "../src/tensor_convert.hpp"
#include "../src/tier_catalog.hpp"

namespace book = fnx::bank128;
namespace bankcls = fnx::l2::bankcls;
namespace conv = fnx::conv;
namespace tier = fnx::tier;
namespace l4bank = fnx::l4bank;
namespace l4cat = fnx::l4cat;
namespace l4reload = fnx::l4reload;
namespace l4stage = fnx::l4stage;
namespace l6 = fnx::l6direct;
namespace l6i = fnx::l6idle;

static int fails = 0;
static void check(bool ok, const std::string& m) {
    if (ok) return;
    ++fails;
    // The child ends with _exit(), so stdout's buffer never drains: the complaint goes to the captured stderr.
    std::fprintf(stderr, "  FAIL: %s\n", m.c_str());
}

// ------------------------------------------------------------------ the shape of the fixture model
// 1024 x 1024 per expert matrix, three matrices an expert. f32 answers 4 MiB an extent and 12 MiB an expert, so two
// layers of eight experts make ten rows in bank 0 and six in bank 1 -- the same arithmetic src/l6_direct.hpp's
// virtual banks use, and the reason bank 1 exists at all for the cases that need a second bank.
static const char* kArch = "l6arch";
static const long long kNexp = 8;
static const long long kHidden = 1024;
static const long long kDff = 1024;
static const unsigned int kF32 = 0;
static const unsigned int kIQ3S = 21;
static const int kMib = 1 << 20;
static const int kNL = 48;         // the shape this split's engine is built with (model.hpp)
static const int kModelExp = 512;  // ... and its expert count, so the ledger's rows and the fixture's agree

static unsigned long long slice_bytes(unsigned int type) {
    int block = 1, tb = 4;
    if (!l6::ggml_shape(type, block, tb)) return 0;
    const unsigned long long vals = (unsigned long long) kHidden * (unsigned long long) kDff;
    return vals / (unsigned long long) block * (unsigned long long) tb;
}

// ------------------------------------------------------------------ the fixture's bytes
// A model of mostly holes: every extent carries three 4 KiB patches -- at its front, at its middle, at its back --
// and nothing between them. The patches make an offset error visible; the holes make a 192 MiB fixture cost a few
// hundred kilobytes of writes. The same function answers the expected bytes, so the check is "the pass crystallized
// these numbers", not "the pass produced something the same length".
//
// One difference from src/l6_direct_test.cpp's pattern, and it is the whole point of 6b's fixture: the high byte of
// a little-endian float decides the exponent, and a random one gives values up to 1e38 -- a range Q8_0 cannot hold,
// because a Q8_0 block stores its scale as an IEEE half (src/tensor_convert.hpp:231) and a scale of amax/127 overflows
// a half at amax above ~8e6. Real weights sit around 1e-2, so this pattern keeps the fourth byte of every float in
// the range 0x30..0x3f: always finite, and always in a range a Q8_0 row can carry. The refusal case stamps a real
// NaN back over one value.
static const std::size_t kPatch = 4096;

static unsigned char pat(unsigned long long off) {
    unsigned long long h = off * 6364136223846793005ULL + 1442695040888963407ULL;
    h ^= h >> 33;
    h *= 0xff51afd7ed558ccdULL;
    h ^= h >> 33;
    const unsigned char b = (unsigned char) (h & 0xffu);
    if ((off & 3ULL) == 3ULL) return (unsigned char) (0x30u + (b & 0x0fu));   // a float an encoder can survive
    return b;
}

// The file image the fixture writes: the patches, and nothing else -- every other byte of the payload area is a hole
// that answers zero. Case 9's readers compare what they pread against exactly this, so an offset error shows up as a
// mismatch rather than as a coincidence.
static std::vector<unsigned char> g_image;

static void pat_fill(unsigned char* dst, unsigned long long abs_off, std::size_t n) {
    for (std::size_t k = 0; k < n; ++k) dst[k] = pat(abs_off + k);
}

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

static bool pwrite_all(int fd, const void* data, std::size_t n, unsigned long long off) {
    std::size_t done = 0;
    while (done < n) {
        const ssize_t w = ::pwrite(fd, (const char*) data + done, n - done, (off_t) (off + done));
        if (w < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        done += (std::size_t) w;
    }
    return true;
}

static bool stamp_extent(int fd, unsigned long long off, unsigned long long bytes) {
    Patch p[3];
    extent_patches(off, bytes, p);
    unsigned char buf[kPatch];
    for (int k = 0; k < 3; ++k) {
        pat_fill(buf, p[k].abs, p[k].n);
        if (!pwrite_all(fd, buf, p[k].n, p[k].abs)) return false;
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

// What one bank row must hold after the pass: the mother ship's encoding of each extent on its own (a Q8_0 block
// never spans an extent, because the pass encodes extent by extent), or the model's own bytes for a type this host
// can read but cannot write.
static bool row_is_encoded(const l6::Expert& x) {
    return x.type == 0 || x.type == 1 || x.type == 30;
}

static void expected_row_bytes(const l6::Expert& x, std::vector<unsigned char>& out) {
    out.clear();
    for (int k = 0; k < 3; ++k) {
        std::vector<unsigned char> raw = expected_extents(&x.e[k], 1);
        if (!row_is_encoded(x)) {
            out.insert(out.end(), raw.begin(), raw.end());
            continue;
        }
        int block = 1, tb = 4;
        if (!l6::ggml_shape(x.type, block, tb)) return;
        const std::size_t vals = raw.size() / (std::size_t) tb * (std::size_t) block;
        std::vector<float> f(vals, 0.f);
        conv::dequantize(x.type, raw.data(), vals, f.data());
        const std::size_t at = out.size();
        out.resize(at + vals / 32ULL * 34ULL);
        conv::quantize_q8_0(f.data(), vals, out.data() + at);
    }
}

// The check value a crystallized bank seals: its rows in index order, then the padding that lands the file on
// exactly 128 MiB. Computed out of the fixture's pattern, never out of the bank being checked.
static unsigned long long expected_crystallized_crc(const l6::Table* t, long long vbank) {
    const l6::VBank* b = t->bank(vbank);
    if (!b) return 0;
    unsigned long long crc = 0;
    std::vector<unsigned char> row;
    std::size_t payload = 0;
    for (int q = 0; q < b->experts; ++q) {
        const l6::Expert* x = t->expert(b->first_expert + q);
        if (!x) return 0;
        expected_row_bytes(*x, row);
        crc = book::crc64_xz(row.data(), row.size(), crc);
        payload += row.size();
    }
    std::vector<unsigned char> zeros(1u << 20, 0);
    std::size_t pad = book::BANK_BYTES - payload;
    while (pad) {
        const std::size_t n = pad < zeros.size() ? pad : zeros.size();
        crc = book::crc64_xz(zeros.data(), n, crc);
        pad -= n;
    }
    return crc;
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
        u32(7);
        const unsigned char x = v ? 1 : 0;
        s.append((const char*) &x, 1);
    }
};

struct FixSpec {
    std::string path;                 // where the file goes
    std::vector<long long> layers;    // the layers this piece carries tensors for
    std::string model_name = "l6desk-1";
    unsigned int type = kF32;
    bool nan_at_first_value = false;  // one real NaN at the front of the first extent of the first expert
};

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

static bool write_gguf(const FixSpec& f, unsigned long long& data0_out, std::string& err) {
    const unsigned long long align = 32;
    const unsigned long long slice = slice_bytes(f.type);
    const unsigned long long per_tensor = slice * (unsigned long long) kNexp;     // one fused matrix of experts
    Bin kv;
    kv.u32(0x46554747u);
    kv.u32(3);
    const unsigned long long n_tensors = (unsigned long long) f.layers.size() * 3;
    const unsigned long long n_kv = 8;
    kv.u64(n_tensors);
    kv.u64(n_kv);
    kv.kv_str("general.architecture", kArch);
    kv.kv_str("general.name", f.model_name);
    kv.kv_u32("general.alignment", (unsigned int) align);
    kv.kv_u32(std::string(kArch) + ".block_count", (unsigned int) (f.layers.empty() ? 0 : f.layers.back() + 1));
    kv.kv_u32(std::string(kArch) + ".embedding_length", (unsigned int) kHidden);
    kv.kv_u32(std::string(kArch) + ".expert_count", (unsigned int) kNexp);
    kv.kv_u32(std::string(kArch) + ".expert_feed_forward_length", (unsigned int) kDff);
    kv.kv_bool("tokenizer.ggml.add_bos_token", false);

    Bin ti;
    unsigned long long rel = 0;
    for (std::size_t k = 0; k < f.layers.size(); ++k) {
        const std::string p = "blk." + std::to_string(f.layers[k]) + ".";
        put_tensor(ti, p + "ffn_gate_exps.weight", (unsigned long long) kDff, (unsigned long long) kHidden,
                   (unsigned long long) kNexp, f.type, rel);
        rel += per_tensor;
        put_tensor(ti, p + "ffn_up_exps.weight", (unsigned long long) kDff, (unsigned long long) kHidden,
                   (unsigned long long) kNexp, f.type, rel);
        rel += per_tensor;
        put_tensor(ti, p + "ffn_down_exps.weight", (unsigned long long) kDff, (unsigned long long) kHidden,
                   (unsigned long long) kNexp, f.type, rel);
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
    const std::string both = kv.s + ti.s;
    if (!pwrite_all(fd, both.data(), both.size(), 0)) ok = false;
    if (ok && ::ftruncate(fd, (off_t) total) != 0) ok = false;
    if (ok) {
        g_image.assign((std::size_t) total, 0);
        // The header is part of the model's bytes too. Case 9 walks the file from the front and compares every 64 KiB
        // window against this image, and after ~250,000 rounds a window lands on the first 64 KiB -- magic, counts,
        // KV section, tensor-info section -- where an image of zeros answered 0x00 while the file held 0x08 at offset
        // 16 (measured 2026-12-25: 4..6 mismatches, always at off=16). The hole between the metadata and the first
        // payload needs no mirror: a hole reads as zeros, which is what the assign already put there.
        std::memcpy(g_image.data(), both.data(), both.size());
        for (std::size_t k = 0; k < f.layers.size() && ok; ++k) {
            const unsigned long long base = data0 + (unsigned long long) k * 3 * per_tensor;
            for (int j = 0; j < 3 && ok; ++j) {
                const unsigned long long tstart = base + (unsigned long long) j * per_tensor;
                for (long long e = 0; e < kNexp && ok; ++e) {
                    const unsigned long long estart = tstart + (unsigned long long) e * slice;
                    ok = stamp_extent(fd, estart, slice);
                    if (!ok) break;
                    Patch p3[3];
                    extent_patches(estart, slice, p3);
                    for (int q = 0; q < 3; ++q)
                        pat_fill(g_image.data() + (std::size_t) p3[q].abs, p3[q].abs, p3[q].n);
                }
            }
        }
    }
    // One IEEE-754 single-precision NaN, little-endian, at the first value of the first extent. Everything else in
    // the fixture is finite by construction, so a refusal here can only mean "the pass looked at the numbers".
    if (ok && f.nan_at_first_value) {
        const unsigned char nan4[4] = {0x00, 0x00, 0x80, 0x7f};
        ok = pwrite_all(fd, nan4, 4, data0);
        if (ok)
            for (int q = 0; q < 4; ++q) g_image[(std::size_t) (data0 + (unsigned long long) q)] = nan4[q];
    }
    if (ok && ::fsync(fd) != 0) ok = false;
    ::close(fd);
    if (!ok) {
        err = "cannot write " + f.path + ": " + std::strerror(errno);
        return false;
    }
    data0_out = data0;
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
    static std::string cached_for;
    const char* c = std::getenv("L6IT_CASE");
    const std::string base = (c && *c) ? std::string(c) : std::string("case");
    if (!cached.empty() && cached_for == base) return cached;
    const char* tmp = std::getenv("TMPDIR");
    const std::string root = (tmp && *tmp) ? std::string(tmp) : std::string("/tmp");
    std::string tmpl = root + "/l6it-" + base + "-XXXXXX";
    char* got = ::mkdtemp(&tmpl[0]);
    cached = got ? tmpl : std::string("/tmp/l6it-failed");
    cached_for = base;
    return cached;
}

static void make_dirs(Tree& t) {
    t.root = scratch();
    t.src = t.root + "/platter";     // the tier the original sleeps on
    t.nvme = t.root + "/working";    // the tier a crystallized bank lands on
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

static tier::Asset gguf_asset(const std::string& path_knob, const std::string& tier_hint, const std::string& resolved,
                              unsigned int type) {
    tier::Asset a;
    a.path_knob = path_knob;
    a.idx_knob = "";
    a.tier_hint = tier_hint;
    a.payload_class = (unsigned char) bankcls::ColdStream;
    a.format_tag = "GGUF_ROW";
    a.resident_default = false;
    a.row_base = 0;
    a.payload_crc64 = 0;
    unsigned long long sz = 0;
    long long mt = 0;
    if (stat_as(resolved, sz, mt)) {
        a.size = sz;
        a.mtime_ns = mt;
    } else {
        a.size = 1;
        a.mtime_ns = 1700000001000000000LL;
    }
    (void) type;
    return a;
}

static bool write_ledger(const std::string& path, const std::string& model_id,
                         const std::vector<tier::Asset>& assets, std::string& err) {
    tier::Manifest m;
    m.model_id = model_id;
    m.family = "qwen";
    m.quant = "f32";
    m.arch_note = "the Step 6b desk fixture: one GGUF original, and the banks 6b crystallizes out of it";
    m.nvme_knob = "${L6S_nvme}";
    m.hdd_knob = "${L6S_hdd}";
    m.assets = assets;
    m.split.bank_bytes = book::BANK_BYTES;
    m.split.rows_per_bank_max = 10;
    m.split.generated_at = "1700000000";
    m.split.tool_version = "l6_idle_test-1";
    return tier::write_manifest(path, m, err);
}

// ------------------------------------------------------------------ boot, the way the load boundary boots
static bool boot(const Tree& t, std::string& why) {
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

// The hook src/l6_idle.hpp reaches the generation machinery through: tools/sfnx.cpp:1681 binds the same one, and it
// binds it for Step 6a's door too, because both land banks the same way.
static unsigned long long test_republish(const char* at) {
    const l4reload::Report again = l4reload::run(nullptr, at ? at : "l6idle");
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

static bool read_at(const std::string& path, unsigned long long off, std::vector<unsigned char>& into) {
    const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) return false;
    std::size_t done = 0;
    bool ok = true;
    while (done < into.size()) {
        const ssize_t n = ::pread(fd, into.data() + done, into.size() - done, (off_t) (off + done));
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
    return ok;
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

// A half-written bank is a `.new` until it is renamed, and 5b's staging writes a `.tmp`: neither may survive a pass
// that stopped, whatever the reason it stopped for.
static bool any_partial(const std::string& dir) {
    std::vector<std::string> v = listing(dir);
    for (std::size_t k = 0; k < v.size(); ++k)
        if (v[k].find(".tmp") != std::string::npos || v[k].find(".new") != std::string::npos) return true;
    return false;
}

static bool bank_is_sound(const std::string& payload, std::string& err, book::Idx* idx_out = nullptr) {
    book::Idx ix;
    if (!book::load_idx(book::idx_path(payload), ix, err)) return false;
    if (!book::verify_bank(payload, ix, err)) return false;
    if (idx_out) *idx_out = ix;
    return true;
}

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

static int ledger_asset_count(const std::string& manifest) {
    tier::Manifest man;
    std::string err;
    if (!tier::load_manifest(manifest, man, err)) return -1;
    return (int) man.assets.size();
}

// ------------------------------------------------------------------ the job book, as a test sees it
// The cooldown is two seconds by design (src/l6_idle.hpp:270), and a case that wants the next round now rather than
// in two seconds resets it -- the same concession tools/l6_direct_test.cpp:1252 makes to a cut's cooldown, for the
// same reason: a test that sleeps through a knob is a test of the clock.
static void poke_cool(long long table, long long vbank) {
    l6i::IdleBook& IB = l6i::idle_book();
    std::lock_guard<std::mutex> g(IB.mu);
    for (int q = 0; q < l6i::kSlots; ++q)
        if (IB.job_[q].used && IB.job_[q].table == table && IB.job_[q].vbank == vbank) IB.job_[q].cool_ms = 0;
}

struct JobView {
    bool used = false;
    bool parked = false;
    bool live = false;
    int fails = 0;
    std::size_t src = 0, out = 0;
};

static JobView job_view(long long table, long long vbank) {
    l6i::IdleBook& IB = l6i::idle_book();
    JobView v;
    std::lock_guard<std::mutex> g(IB.mu);
    for (int q = 0; q < l6i::kSlots; ++q) {
        const l6i::Job& j = IB.job_[q];
        if (!j.used || j.table != table || j.vbank != vbank) continue;
        v.used = true;
        v.parked = j.parked;
        v.live = j.live;
        v.fails = j.fails;
        v.src = j.src.size();
        v.out = j.out.size();
    }
    return v;
}

// ------------------------------------------------------------------ the line's shape
// `fnx: l6idle: <what>: ok=<0|1> <detail> in <n> ms: gen <a> -> <b>; totals ...`. A step that prints a line nobody
// can split on a boundary is a step a Gate C cannot check, so the shape is part of the test and not of the docs
// (design 5.4).
static bool line_is_well_formed(const std::string& body, std::string& bad) {
    std::size_t at = 0;
    while ((at = body.find("fnx: l6idle:", at)) != std::string::npos) {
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

static int l6idle_lines(const std::string& body) {
    int n = 0;
    for (std::size_t at = body.find("fnx: l6idle:"); at != std::string::npos; at = body.find("fnx: l6idle:", at + 1))
        ++n;
    return n;
}

// ------------------------------------------------------------------ one fixture, two doors
// Two layers of eight experts on a platter, an empty working drive, a ledger naming the original. The cases differ
// in their doors and their knobs, not in their bytes, so the fixture is one function rather than nine copies.
static bool boot_6b(Tree& t, unsigned int type, bool nan_at_first, std::string& err) {
    make_dirs(t);
    FixSpec f;
    f.path = t.gguf;
    f.type = type;
    f.nan_at_first_value = nan_at_first;
    f.layers.push_back(0);
    f.layers.push_back(1);
    unsigned long long data0 = 0;
    if (!write_gguf(f, data0, err)) return false;
    std::vector<tier::Asset> as;
    as.push_back(gguf_asset("${L6S_hdd}/l6desk.gguf", "hdd", t.gguf, type));
    if (!write_ledger(t.manifest, t.model_id, as, err)) return false;
    ::setenv("FNX_L4_CATALOG", t.manifest.c_str(), 1);
    ::setenv("FNX_L6_IDLE_QUANT", "1", 1);
    std::string why;
    if (!boot(t, why)) {
        err = "boot: " + why;
        return false;
    }
    l6::bind_republish(&test_republish);
    return true;
}

// One bank's rows, read back off the drive and compared with the bytes the pass should have made.
static bool crystallized_rows_match(const std::string& bank_path, const l6::Table* t, long long vbank,
                                    std::string& what, bool check_loss_bound) {
    book::Idx ix;
    std::string berr;
    if (!bank_is_sound(bank_path, berr, &ix)) {
        what = "the landed bank is not a bank: " + berr;
        return false;
    }
    const l6::VBank* b = t->bank(vbank);
    if (!b || ix.rows.size() != (std::size_t) b->experts) {
        what = "the bank answers " + std::to_string(ix.rows.size()) + " rows and virtual bank " +
               std::to_string(vbank) + " holds " + std::to_string(b ? b->experts : -1);
        return false;
    }
    std::vector<unsigned char> want, got;
    for (std::size_t q = 0; q < ix.rows.size(); ++q) {
        const book::Row& r = ix.rows[q];
        const long long ord = t->expert_of_row(r.row_id);
        const l6::Expert* x = (ord < 0) ? nullptr : t->expert(ord);
        if (!x) {
            what = "row " + std::to_string(r.row_id) + " names no expert of this table";
            return false;
        }
        expected_row_bytes(*x, want);
        if (r.bytes != want.size()) {
            what = "row " + std::to_string(r.row_id) + " is " + std::to_string(r.bytes) + " bytes in the index and "
                   "the re-encode holds " + std::to_string(want.size());
            return false;
        }
        got.assign(want.size(), 0);
        if (!read_at(bank_path, r.off_in_bank, got)) {
            what = "row " + std::to_string(r.row_id) + " could not be read back from the bank";
            return false;
        }
        if (std::memcmp(got.data(), want.data(), got.size()) != 0) {
            std::size_t at = 0;
            while (at < got.size() && got[at] == want[at]) ++at;
            what = "row " + std::to_string(r.row_id) + " differs from the re-encode at bank byte " +
                   std::to_string(at);
            return false;
        }
        if (r.crc64 != book::crc64_xz(want.data(), want.size(), 0)) {
            what = "row " + std::to_string(r.row_id) + " seals a check value the bytes do not answer";
            return false;
        }
        const std::string want_quant = row_is_encoded(*x) ? std::string("q8_0") : l6::ggml_name(x->type);
        if (r.quant != want_quant) {
            what = "row " + std::to_string(r.row_id) + " says it carries " + r.quant + ", the design says " +
                   want_quant;
            return false;
        }
        // The bound a Q8_0 row is allowed to miss its source by: half a block's scale, plus the f16 rounding of the
        // scale itself. Anything bigger means the pass encoded something else.
        if (check_loss_bound && row_is_encoded(*x)) {
            std::vector<unsigned char> raw = expected_expert(*x);
            std::vector<float> src(raw.size() / 4, 0.f);
            conv::dequantize(x->type, raw.data(), src.size(), src.data());
            const std::size_t vals_q = got.size() / 34u * 32u;   // a Q8_0 row answers 32 values for 34 bytes
            std::vector<float> back(vals_q, 0.f);
            conv::dequantize(fnx::T_Q8_0, got.data(), vals_q, back.data());
            double amax = 0.0, err = 0.0;
            for (std::size_t v = 0; v < vals_q && v < src.size(); ++v) {
                const double s = std::fabs((double) src[v]);
                if (s > amax) amax = s;
                const double d = std::fabs((double) src[v] - (double) back[v]);
                if (d > err) err = d;
            }
            if (amax <= 0.0 || !(err <= amax / 100.0)) {
                what = "row " + std::to_string(r.row_id) + " misses its source by " + std::to_string(err) +
                       " against a largest value of " + std::to_string(amax) + " (one Q8_0 block may cost half a "
                       "scale, not a tenth of the range)";
                return false;
            }
        }
    }
    return true;
}

// The sweep's position, moved back to the front. In a live run only src/l6_idle.hpp's next_work writes it; a case
// that wants to see what an idle tick costs once every bank has been answered has to walk the banks again on purpose.
static void rewind_cursors() {
    l6i::IdleBook& IB = l6i::idle_book();
    std::lock_guard<std::mutex> g(IB.mu);
    for (std::size_t k = 0; k < IB.cursor.size(); ++k) IB.cursor[k] = 0;
}

// The sentence the last refusal said, read back off the book (src/l6_idle.hpp's release_failed writes it).
static std::string last_why() {
    l6i::IdleBook& IB = l6i::idle_book();
    std::lock_guard<std::mutex> g(IB.mu);
    return IB.last_why;
}

// ------------------------------------------------------------------ the cases
// 1 -- off is nothing at all, with a real GGUF asset on a real ledger sitting right in front of it.
static int case_off_is_nothing() {
    ::unsetenv("FNX_L6_IDLE_QUANT");
    ::unsetenv("FNX_L6_QUANT_TARGET");
    ::unsetenv("FNX_L6_QUANT_CHUNK_MIB");
    ::unsetenv("FNX_L6_QUANT_MAX_WAIT_MS");
    ::unsetenv("FNX_L6_DIRECT");
    ::unsetenv("FNX_L5_STAGE");
    ::unsetenv("FNX_L4_CATALOG_RELOAD");
    ::unsetenv("FNX_L4_CATALOG_RELOAD_ALLOW_LIST");
    Tree t;
    make_dirs(t);
    std::string err;
    FixSpec f;
    f.path = t.gguf;
    f.layers.push_back(0);
    f.layers.push_back(1);
    unsigned long long data0 = 0;
    if (!write_gguf(f, data0, err)) { check(false, "fixture: " + err); return fails; }
    std::vector<tier::Asset> as;
    as.push_back(gguf_asset("${L6S_hdd}/l6desk.gguf", "hdd", t.gguf, kF32));
    if (!write_ledger(t.manifest, t.model_id, as, err)) { check(false, "ledger: " + err); return fails; }
    ::setenv("FNX_L4_CATALOG", t.manifest.c_str(), 1);   // Step 4a's door open, 6b's shut

    check(!l6i::idle_armed(), "idle_armed() answered on with FNX_L6_IDLE_QUANT unset");
    check(!l4cat::l6idle_armed(), "the catalog thinks 6b can put a generation in front of it");
    check(!l4cat::generations_armed(), "a shut 6b opened the generation machinery by itself");

    std::string why;
    if (!boot(t, why)) check(false, "boot: " + why);
    const int fds0 = fd_count(), tasks0 = task_count();
    const unsigned long long before = fold_file(t.manifest);
    const int nvme_before = (int) listing(t.nvme).size();

    l6i::boot_report();
    l6i::pump();
    l6i::pump();
    l6i::pump();
    l6i::say("probe", true, "a line an off run must never print", std::string(), 0, 0, 0);

    check(l6i::live_jobs() == 0, "off holds a job");
    check(l6i::banks_left() == 0, "off left a bank queued: " + std::to_string(l6i::banks_left()));
    check(l6i::parked_keys() == 0, "off parked a key");
    l6i::Counters& k = l6i::c();
    check(k.jobs.load() == 0 && k.claimed.load() == 0 && k.landed.load() == 0, "off ran a crystallization");
    check(k.rows_quant.load() == 0 && k.rows_pass.load() == 0 && k.rows_refused.load() == 0, "off encoded a row");
    check(k.src_reads.load() == 0 && k.src_bytes.load() == 0, "off read a drive");
    check(k.drain_calls.load() == 0 && k.drain_bytes.load() == 0, "off advised a drive");
    check(k.gated.load() == 0 && k.abandoned.load() == 0 && k.parked.load() == 0, "off paused, abandoned or parked");
    check(k.republished.load() == 0, "off turned a generation over");
    check(fold_file(t.manifest) == before, "off touched the ledger");
    check((int) listing(t.nvme).size() == nvme_before, "off wrote onto the working drive");
    check(!any_partial(t.nvme), "off left a half-written file behind");
    check(fd_count() == fds0, "off cost " + std::to_string(fd_count() - fds0) + " descriptors");
    check(task_count() == tasks0, "off started a thread: " + std::to_string(tasks0) + " -> " +
                                      std::to_string(task_count()));
    return fails;
}

// 2 -- the quiet window crystallizes, and everything the design promises about that one line of work.
static int case_quiet_crystallizes_one_bank() {
    Tree t;
    std::string err;
    if (!boot_6b(t, kF32, false, err)) { check(false, "fixture: " + err); return fails; }
    check(l6i::idle_armed(), "idle_armed() is shut with its knob open");
    check(l4cat::l6idle_armed(), "the catalog does not know 6b can turn a generation over");
    check(!l4cat::reload_armed(), "6b opened Step 5a's reload door by itself");
    check(!l4cat::l6_armed(), "6b opened Step 6a's door by itself");
    check(l4cat::generations_armed(), "a run with only 6b's door open cannot turn the table over");

    l6i::boot_report();
    const l6::Table* t0 = l6::table_at(0);
    if (!t0) { check(false, "table 0 is gone"); return fails; }
    check(l6::book_state().booted, "6b's boot did not build the virtual bank tables it reads from");
    check(live_gen() == 0, "the desk booted with a generation in front of it");
    {
        // What the table says before the pass ran: row 0 is carried by the original, which is not a bank, and the
        // row that names no asset at all names nothing. Both are Step 4a's answer, and neither changes until a bank
        // with an index beside it lands -- which is the whole contract the second half of this case checks.
        l4cat::Guard tab;
        tab.take(l4bank::pointed_ledger());
        const l4cat::Answer* a0 = tab ? tab->answer(0) : nullptr;
        check(!a0 || !a0->bank, "row 0 answered out of a bank before 6b wrote one");
    }
    const unsigned long long md5_before = fold_file(t.manifest);
    unsigned long long gguf_size = 0;
    long long gguf_mtime = 0;
    check(stat_as(t.gguf, gguf_size, gguf_mtime), "the fixture's GGUF cannot be stat'ed");
    const int tasks0 = task_count();
    check(ledger_asset_count(t.manifest) == 1, "the fixture's ledger did not start with exactly one asset");

    l6i::pump();

    const std::string landed = t.nvme + "/l6idle-0.bank128";
    check(exists(landed), "no crystallized bank landed where the ledger's nvme tier says");
    check(exists(book::idx_path(landed)), "the bank landed without the index beside it");
    check(!any_partial(t.nvme), "the pass left a .tmp or a .new behind");

    l6i::Counters& k = l6i::c();
    check(k.landed.load() == 1, "the pass landed " + std::to_string(k.landed.load()) + " banks, one was asked");
    check(k.rows_quant.load() == 10, "the pass re-encoded " + std::to_string(k.rows_quant.load()) +
                                         " rows, ten sit in virtual bank 0");
    check(k.rows_pass.load() == 0, "the pass passed " + std::to_string(k.rows_pass.load()) +
                                       " f32 rows through unchanged, which is not the design's answer");
    check(k.rows_refused.load() == 0, "a clean fixture refused " + std::to_string(k.rows_refused.load()) + " rows");
    check(k.src_reads.load() == 1 && k.src_bytes.load() == 120ULL * kMib,
          "the pass read " + std::to_string(k.src_reads.load()) + " bank(s) / " +
              std::to_string(k.src_bytes.load() >> 20) + " MiB");
    check(k.drain_calls.load() == 30 && k.drain_bytes.load() == 120ULL * kMib,
          "the source side handed back " + std::to_string(k.drain_calls.load()) + " call(s) / " +
              std::to_string(k.drain_bytes.load() >> 20) + " MiB for thirty extents");
    check(k.gated.load() == 0 && k.abandoned.load() == 0, "a quiet desk paused at a gate");
    check(k.republished.load() == 1, "the landed bank republished " + std::to_string(k.republished.load()) +
                                         " times");
    check(!l6i::out_drain_on() && k.out_drain_calls.load() == 0 && k.out_drain_bytes.load() == 0,
          "a run with FNX_L6_IDLE_DRAIN_OUT shut asked for a hand-back");

    book::Idx ix;
    std::string berr;
    if (!bank_is_sound(landed, berr, &ix)) {
        check(false, "the crystallized bank is not a bank: " + berr);
    } else {
        check(ix.payload_crc64 == expected_crystallized_crc(t0, 0),
              "the bank sealed a check value its own rows do not answer");
        check(ix.rows.size() == 10, "the bank answers " + std::to_string(ix.rows.size()) + " rows, ten were planned");
        check(ix.tier_hint == "nvme", "the bank's own index says " + ix.tier_hint);
        check(ix.bank_index == 0, "the index calls this bank " + std::to_string(ix.bank_index));
        check(ix.model_id == t.model_id, "the index says the model is " + ix.model_id);
        check(ix.tag == book::TagGgufRow, "the index tags the bank as something a GGUF row is not");
        check(ix.source.file_format == "gguf", "the index says the source is " + ix.source.file_format);
        check(ix.source.path_knob == "${L6S_SRC}", "the index names its source " + ix.source.path_knob);
        check(ix.source.dtype == "f32", "the index says the model's own rows are " + ix.source.dtype);
    }
    std::string what;
    if (!crystallized_rows_match(landed, t0, 0, what, true)) check(false, what);
    unsigned long long landed_size = 0;
    long long landed_mtime = 0;
    check(stat_as(landed, landed_size, landed_mtime) && landed_size == book::BANK_BYTES,
          "the landed bank is " + std::to_string(landed_size) + " bytes, and a bank is " +
              std::to_string(book::BANK_BYTES));

    tier::Asset na;
    check(ledger_line(t.manifest, "l6idle-0.bank128", na), "the ledger does not name the bank that landed");
    check(na.row_base == 0, "the ledger anchored a bank whose rows are absolute at " + std::to_string(na.row_base));
    check(na.size == book::BANK_BYTES, "the ledger recorded " + std::to_string(na.size) + " bytes for a bank");
    check(na.idx_knob == na.path_knob + book::IDX_SUFFIX, "the ledger's index line is " + na.idx_knob);
    check(na.tier_hint == "nvme", "the ledger priced the crystallized bank as " + na.tier_hint);
    check(na.payload_crc64 == ix.payload_crc64, "the ledger's check value is not the index's");
    check(ledger_asset_count(t.manifest) == 2, "the ledger grew by something other than one asset");
    check(fold_file(t.manifest) != md5_before, "the ledger did not move at all");
    check(live_gen() == 1, "the crystallization did not turn the generation over: " + std::to_string(live_gen()));

    {
        l4cat::Guard tab;
        tab.take(l4bank::pointed_ledger());
        bool all_bank = true;
        for (long long r = 0; r < 8; ++r) {
            const l4cat::Answer* a = tab ? tab->answer(r) : nullptr;
            if (!(a && a->bank)) all_bank = false;
        }
        check(all_bank, "the rows that used to sleep in a GGUF still do not answer out of a bank");
        std::string terr;
        check(tab && tab->route_ok(3, (unsigned char) tier::RouteDecodeHot, false, terr),
              "a decode is still refused a row 6b crystallized: " + terr);
        check(tab && tab->answer(20) && !tab->answer(20)->bank,
              "a row nobody crystallized answered out of a bank");
    }

    unsigned long long gguf_size_after = 0;
    long long gguf_mtime_after = 0;
    check(stat_as(t.gguf, gguf_size_after, gguf_mtime_after), "the source GGUF disappeared");
    check(gguf_size_after == gguf_size && gguf_mtime_after == gguf_mtime,
          "the pass changed the GGUF it only ever reads");
    check(task_count() == tasks0, "6b started a thread: " + std::to_string(tasks0) + " -> " +
                                      std::to_string(task_count()));
    check(l6i::live_jobs() == 0, "a landed job still holds its slot");
    check(l6i::banks_left() == 1, "the cursor did not move on to the second bank: " +
                                      std::to_string(l6i::banks_left()) + " left");
    return fails;
}

// 3 -- a window that comes up mid-encode stops the pass at a chunk boundary and loses nothing.
static int case_hot_pauses_and_continues() {
    ::setenv("FNX_L6_QUANT_MAX_WAIT_MS", "40", 1);
    Tree t;
    std::string err;
    if (!boot_6b(t, kF32, false, err)) { check(false, "fixture: " + err); return fails; }
    check(l6i::gate_max_wait_ms() == 40, "the gate ceiling knob did not answer 40 ms");
    l6i::boot_report();
    const l6::Table* t0 = l6::table_at(0);
    if (!t0) { check(false, "table 0 is gone"); return fails; }
    const unsigned long long md5_before = fold_file(t.manifest);
    const unsigned long long gen0 = live_gen();

    // A window in flight: the pass may not cross the boundary it is standing on. The witness's argument is
    // `quiet` (src/l4_stage.hpp:337), so false is the hot answer here.
    l4stage::set_phase(false);
    check(l4stage::phase_now() == l4stage::kPhaseHot, "the fixture did not put a hot window in front of the pass");
    l6i::pump();
    l6i::Counters& k = l6i::c();
    check(k.abandoned.load() == 1, "a hot window did not release the job: abandoned=" +
                                       std::to_string(k.abandoned.load()));
    check(k.gated.load() >= 1 && k.gate_ms.load() >= 20,
          "the gate counted " + std::to_string(k.gated.load()) + " boundaries / " +
              std::to_string(k.gate_ms.load()) + " ms, which is not the design's pause");
    check(k.landed.load() == 0, "a pass that never went quiet landed a bank anyway");
    check(k.rows_quant.load() == 0, "a paused pass counted rows it did not finish");
    check(listing(t.nvme).empty(), "a paused pass wrote onto the working drive");
    check(!any_partial(t.nvme), "a paused pass left a half-written file");
    check(fold_file(t.manifest) == md5_before, "a paused pass moved the ledger");
    check(live_gen() == gen0, "a paused pass moved the generation");
    const JobView v = job_view(0, 0);
    check(v.used && !v.live, "the paused job is neither on the book nor being worked");
    check(v.src == 120ULL * kMib && v.out == book::BANK_BYTES,
          "the paused job dropped its workspace: " + std::to_string(v.src >> 20) + " MiB in / " +
              std::to_string(v.out >> 20) + " MiB out");

    // The next quiet window continues from the byte the first one stopped at -- the same bank, the same bytes.
    poke_cool(0, 0);
    l4stage::set_phase(true);   // quiet again: the window finished answering
    check(l4stage::phase_now() == l4stage::kPhaseQuiet, "the fixture did not hand the pass a quiet window");
    l6i::pump();
    const std::string landed = t.nvme + "/l6idle-0.bank128";
    check(k.landed.load() == 1, "the continued pass did not land: landed=" + std::to_string(k.landed.load()));
    check(k.rows_quant.load() == 10, "the continued pass re-encoded " + std::to_string(k.rows_quant.load()) +
                                         " rows, ten were planned");
    check(k.claimed.load() >= 2, "the continued pass did not come back through the book");
    check(exists(landed) && exists(book::idx_path(landed)), "the continued pass landed something incomplete");
    check(!any_partial(t.nvme), "the continued pass left a half-written file");
    book::Idx ix;
    std::string berr;
    if (!bank_is_sound(landed, berr, &ix)) {
        check(false, "the resumed bank is not a bank: " + berr);
    } else {
        check(ix.payload_crc64 == expected_crystallized_crc(t0, 0),
              "the resumed pass sealed a bank whose bytes are not the ones a single pass would seal");
    }
    std::string what;
    if (!crystallized_rows_match(landed, t0, 0, what, false)) check(false, what);
    check(live_gen() == gen0 + 1, "the resumed pass did not turn the generation over");
    check(l6i::live_jobs() == 0, "the resumed job still holds its slot");
    return fails;
}

// 4 -- a graded type goes through unchanged and says so, instead of being guessed at.
static int case_graded_type_passes_through() {
    Tree t;
    std::string err;
    if (!boot_6b(t, kIQ3S, false, err)) { check(false, "fixture: " + err); return fails; }
    l6i::boot_report();
    const l6::Table* t0 = l6::table_at(0);
    if (!t0) { check(false, "table 0 is gone"); return fails; }
    const l6::Expert* x = t0->expert(0);
    if (!x) { check(false, "expert 0 is gone"); return fails; }
    check(x->type == kIQ3S, "the fixture's rows are " + l6::ggml_name(x->type) + ", not the graded type asked for");

    // One iq3_s expert is 1.3 MiB, not 12 MiB, so this fixture's whole model fits in one virtual bank: the case
    // asks the table how many rows that bank holds instead of hard-coding the f32 fixture's ten.
    const l6::VBank* b0 = t0->bank(0);
    if (!b0) { check(false, "virtual bank 0 is gone"); return fails; }
    check(t0->bank_count() == 1, "the graded fixture spread over " + std::to_string(t0->bank_count()) +
                                     " banks, one was expected");
    const int rows0 = b0->experts;
    l6i::pump();
    l6i::Counters& k = l6i::c();
    check(k.rows_pass.load() == rows0, "the pass quantized " + std::to_string(k.rows_quant.load()) + " and passed " +
                                           std::to_string(k.rows_pass.load()) + " rows; a host with no encoder for "
                                           "iq3_s must pass all " + std::to_string(rows0));
    check(k.rows_quant.load() == 0, "the pass invented an encoder for a graded type");
    check(k.landed.load() == 1, "the pass-through bank did not land");
    const std::string landed = t.nvme + "/l6idle-0.bank128";
    book::Idx ix;
    std::string berr;
    if (!bank_is_sound(landed, berr, &ix)) {
        check(false, "the pass-through bank is not a bank: " + berr);
    } else {
        check(ix.source.dtype == "iq3_s", "the index says the model's rows are " + ix.source.dtype);
        check(ix.payload_crc64 == expected_crystallized_crc(t0, 0),
              "the pass-through bank sealed a check value its rows do not answer");
    }
    std::string what;
    if (!crystallized_rows_match(landed, t0, 0, what, false)) check(false, what);
    check(live_gen() == 1, "a pass-through bank did not turn the generation over");
    return fails;
}

// 5 -- `target=delta` is Step 7's shelf: 6b refuses it, in one sentence, and writes nothing.
static int case_delta_target_is_refused() {
    ::setenv("FNX_L6_QUANT_TARGET", "delta", 1);
    Tree t;
    std::string err;
    if (!boot_6b(t, kF32, false, err)) { check(false, "fixture: " + err); return fails; }
    check(l6i::target_mode() == "delta", "the target knob did not answer `delta`");
    l6i::boot_report();
    const unsigned long long md5_before = fold_file(t.manifest);
    const unsigned long long gen0 = live_gen();

    l6i::pump();
    l6i::Counters& k = l6i::c();
    check(k.landed.load() == 0, "a delta target landed a bank");
    check(k.refused.load() == 1, "the delta target was refused " + std::to_string(k.refused.load()) + " times");
    check(listing(t.nvme).empty(), "the delta target wrote onto the working drive");
    check(!any_partial(t.nvme), "the delta target left a half-written file");
    check(fold_file(t.manifest) == md5_before, "the delta target moved the ledger");
    check(live_gen() == gen0, "the delta target moved the generation");
    const std::string why = last_why();
    check(why.find("Step 7") != std::string::npos, "the refusal does not name where the difference shelf belongs: " + why);
    check(k.src_reads.load() == 0, "a planned refusal still read a bank of the drive");
    return fails;
}

// 6 -- one NaN stops a bank, five refusals park it, and the sweep walks past it to the next bank.
static int case_nan_parks_and_moves_on() {
    Tree t;
    std::string err;
    if (!boot_6b(t, kF32, true /* one real NaN in the first value */, err)) {
        check(false, "fixture: " + err);
        return fails;
    }
    l6i::boot_report();
    const l6::Table* t0 = l6::table_at(0);
    if (!t0) { check(false, "table 0 is gone"); return fails; }
    const unsigned long long md5_before = fold_file(t.manifest);

    l6i::Counters& k = l6i::c();
    for (int round = 1; round <= 5; ++round) {
        l6i::pump();
        check(k.landed.load() == 0, "round " + std::to_string(round) + " landed a bank that holds a NaN");
        check(k.refused.load() == round, "round " + std::to_string(round) + " refused " +
                                             std::to_string(k.refused.load()) + " times");
        check(listing(t.nvme).empty(), "round " + std::to_string(round) + " wrote onto the working drive");
        check(!any_partial(t.nvme), "round " + std::to_string(round) + " left a half-written file");
        check(fold_file(t.manifest) == md5_before, "round " + std::to_string(round) + " moved the ledger");
        check(live_gen() == 0, "round " + std::to_string(round) + " moved the generation");
        const JobView v = job_view(0, 0);
        check(v.fails == round, "the record carries " + std::to_string(v.fails) + " refusals in round " +
                                    std::to_string(round));
        check(v.src == 0 && v.out == 0, "a failed pass kept a workspace it has no use for");
        if (round < 5) poke_cool(0, 0);
    }
    check(l6i::parked_keys() == 1, "five refusals did not park the key");
    const std::string why = last_why();
    check(why.find("not a number") != std::string::npos, "the refusal does not say the row held a NaN: " + why);

    // A parked bank must not stop the sweep: virtual bank 1 holds no NaN, and it lands on the next tick.
    l6i::pump();
    check(k.landed.load() == 1, "the sweep stopped at the parked bank: landed=" + std::to_string(k.landed.load()));
    check(exists(t.nvme + "/l6idle-1.bank128"), "the second bank did not land");
    check(!exists(t.nvme + "/l6idle-0.bank128"), "the parked bank wrote itself after all");
    std::vector<std::string> files = listing(t.nvme);
    check(files.size() == 2, "the working drive holds " + std::to_string(files.size()) +
                                 " files, two were expected: " +
                                 (files.empty() ? std::string() : files[0]));
    check(ledger_asset_count(t.manifest) == 2, "the ledger grew by something other than one asset");
    tier::Asset na;
    check(ledger_line(t.manifest, "l6idle-1.bank128", na), "the ledger does not name the bank that landed");
    check(!ledger_line(t.manifest, "l6idle-0.bank128", na), "the ledger names a bank that never landed");
    check(k.rows_quant.load() == 6, "the second bank re-encoded " + std::to_string(k.rows_quant.load()) +
                                        " rows, six sit in it");
    book::Idx ix;
    std::string berr;
    if (!bank_is_sound(t.nvme + "/l6idle-1.bank128", berr, &ix)) {
        check(false, "the second bank is not a bank: " + berr);
    } else {
        check(ix.bank_index == 1, "the second bank calls itself " + std::to_string(ix.bank_index));
        check(ix.payload_crc64 == expected_crystallized_crc(t0, 1),
              "the second bank sealed a check value its rows do not answer");
    }
    std::string what;
    if (!crystallized_rows_match(t.nvme + "/l6idle-1.bank128", t0, 1, what, false)) check(false, what);
    check(live_gen() == 1, "the second bank did not turn the generation over");
    check(l6i::parked_keys() == 1, "the parked key came back to life on its own");
    return fails;
}

// 7 -- a working drive that will not take the file leaves nothing behind, and the cooled-down bank comes back.
static int case_write_refused_keeps_ledger() {
    Tree t;
    std::string err;
    if (!boot_6b(t, kF32, false, err)) { check(false, "fixture: " + err); return fails; }
    l6i::boot_report();
    const l6::Table* t0 = l6::table_at(0);
    if (!t0) { check(false, "table 0 is gone"); return fails; }
    const unsigned long long md5_before = fold_file(t.manifest);
    const unsigned long long gen0 = live_gen();

    check(::chmod(t.nvme.c_str(), 0555) == 0, "cannot make the working drive read-only");
    l6i::pump();
    l6i::Counters& k = l6i::c();
    check(k.landed.load() == 0, "a bank landed on a drive that cannot be written");
    check(k.refused.load() == 1, "the write refusal was not counted");
    check(k.republished.load() == 0, "a bank that could not be written republished");
    check(listing(t.nvme).empty(), "a refused write left files on the working drive");
    check(!any_partial(t.nvme), "a refused write left a .tmp or a .new");
    check(fold_file(t.manifest) == md5_before, "a write that could not happen moved the ledger");
    check(live_gen() == gen0, "a write that could not happen moved the generation");
    check(ledger_asset_count(t.manifest) == 1, "a write that could not happen appended an asset");
    const JobView v = job_view(0, 0);
    check(v.src == 0 && v.out == 0, "a failed pass kept 248 MiB of workspace for a bank that does not exist");
    check(v.fails == 1, "the write refusal did not count against the key");

    // The drive answers, the key has cooled down, and the cursor came back to the bank that failed -- it did not
    // walk past it, which is what src/l6_idle.hpp's release_failed() exists to guarantee.
    check(::chmod(t.nvme.c_str(), 0755) == 0, "cannot make the working drive writable again");
    poke_cool(0, 0);
    l6i::pump();
    check(k.landed.load() == 1, "the retry after the drive answered did not land: " +
                                    std::to_string(k.landed.load()));
    check(exists(t.nvme + "/l6idle-0.bank128"), "the retry crystallized a different bank than the one that failed");
    check(!exists(t.nvme + "/l6idle-1.bank128"), "the retry ran past the bank that failed");
    check(ledger_asset_count(t.manifest) == 2, "the retry moved the ledger by more than one asset");
    check(live_gen() == gen0 + 1, "the retry did not turn the generation over");
    book::Idx ix;
    std::string berr;
    check(bank_is_sound(t.nvme + "/l6idle-0.bank128", berr, &ix), "the retry's bank is not a bank: " + berr);
    check(ix.payload_crc64 == expected_crystallized_crc(t0, 0),
          "the retry's bank sealed a check value its rows do not answer");
    std::string what;
    if (!crystallized_rows_match(t.nvme + "/l6idle-0.bank128", t0, 0, what, false)) check(false, what);
    return fails;
}

// 8 -- steady state is a compare and no I/O: everything answered costs a tick nothing.
static int case_answered_banks_cost_a_skip() {
    Tree t;
    std::string err;
    if (!boot_6b(t, kF32, false, err)) { check(false, "fixture: " + err); return fails; }
    const int tasks0 = task_count();
    l6i::boot_report();
    l6i::pump();
    l6i::pump();
    l6i::Counters& k = l6i::c();
    check(k.landed.load() == 2, "the two banks of the fixture landed " + std::to_string(k.landed.load()));
    check(exists(t.nvme + "/l6idle-0.bank128") && exists(t.nvme + "/l6idle-1.bank128"),
          "one of the two crystallized banks is missing");
    check(l6i::banks_left() == 0, std::to_string(l6i::banks_left()) + " banks are still queued");
    check(k.republished.load() == 2, "the two banks turned the generation over " +
                                         std::to_string(k.republished.load()) + " times");
    check(live_gen() == 2, "the generation stands at " + std::to_string(live_gen()) + " after two banks");

    // The steady state: three more ticks, no line, no read, no write, no ledger move. The cursor is already past
    // the last bank, so a tick costs one door test, one mutex and one compare per table -- and not even a skip.
    const unsigned long long md5_before = fold_file(t.manifest);
    const int gguf_reads = (int) k.src_reads.load();
    const int skipped_before = (int) k.skipped.load();
    for (int q = 0; q < 3; ++q) l6i::pump();
    check(k.skipped.load() == skipped_before,
          "a tick with an exhausted cursor still walked the banks: " + std::to_string(k.skipped.load()) + " skips");

    // Walk the answered banks on purpose: every one of them is a skip, and none of them is a second crystallization.
    rewind_cursors();
    l6i::pump();
    check(k.skipped.load() >= skipped_before + 2,
          "an answered bank was not skipped: " + std::to_string(k.skipped.load() - skipped_before) +
              " skips for two answered banks");
    check(k.landed.load() == 2, "an answered bank was crystallized a second time");
    check(k.src_reads.load() == gguf_reads, "a steady-state tick read the drive again");
    check(fold_file(t.manifest) == md5_before, "a steady-state tick moved the ledger");
    check(live_gen() == 2, "a steady-state tick moved the generation");
    check(l6i::live_jobs() == 0, "a steady-state tick holds a job");
    check(!any_partial(t.nvme), "a steady-state tick left a half-written file");
    check(task_count() == tasks0, "6b started a thread: " + std::to_string(tasks0) + " -> " +
                                      std::to_string(task_count()));
    return fails;
}

// 9 -- eight threads read the model and the seat table while a bank crystallizes and the generation turns over.
struct ReadErrs {
    std::atomic<int> enoent{0};
    std::atomic<int> short_read{0};
    std::atomic<int> mismatch{0};
    std::atomic<int> route{0};
};

static void read_the_model(std::atomic<bool>& stop, const std::string& gguf, unsigned long long size, int id,
                           ReadErrs& e, std::atomic<bool>& landed) {
    const int fd = ::open(gguf.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) {
        ++e.enoent;
        return;
    }
    const std::size_t n = 64u * 1024u;
    std::vector<unsigned char> buf(n, 0);
    // The header first, once, before the walk: it is the window a reader reaches only after some 250,000 rounds of
    // 64 KiB, which is how the fixture's zero-filled image hid a real difference for as long as a run was slow
    // enough to stop before it. Asking for it here makes that window a check instead of an accident, and it is the
    // one part of the file the pass rewrites no ledger over -- the metadata a bank index points into.
    {
        std::size_t done = 0;
        while (done < n) {
            const ssize_t r = ::pread(fd, buf.data() + done, n - done, (off_t) done);
            if (r <= 0) {
                if (r < 0) ++e.enoent;
                else ++e.short_read;
                break;
            }
            done += (std::size_t) r;
        }
        if (done == n && std::memcmp(buf.data(), g_image.data(), n) != 0) ++e.mismatch;
    }
    unsigned long long round = 0;
    while (!stop.load(std::memory_order_relaxed)) {
        unsigned long long off = ((round + 1) * 65536ULL + (unsigned long long) id * 4096ULL * 1024ULL) %
                                 (size - n - 1);
        off = off / 4 * 4;
        const unsigned char* want = g_image.data() + (std::size_t) off;   // the bytes the model actually holds
        std::size_t done = 0;
        bool ok = true;
        while (done < n) {
            const ssize_t r = ::pread(fd, buf.data() + done, n - done, (off_t) (off + done));
            if (r < 0) {
                if (errno == ENOENT) ++e.enoent;
                ok = false;
                break;
            }
            if (r == 0) {
                ++e.short_read;
                ok = false;
                break;
            }
            done += (std::size_t) r;
        }
        if (ok && std::memcmp(buf.data(), want, n) != 0) ++e.mismatch;
        // Once the bank has landed, a reader that asks the table must get an answer that routes.
        if (landed.load(std::memory_order_relaxed)) {
            l4cat::Guard tab;
            tab.take(l4bank::pointed_ledger());
            std::string terr;
            if (!tab || !tab->route_ok(3, (unsigned char) tier::RouteDecodeHot, false, terr)) ++e.route;
        }
        ++round;
    }
    ::close(fd);
}

static int case_threads_read_while_crystallizing() {
    Tree t;
    std::string err;
    if (!boot_6b(t, kF32, false, err)) { check(false, "fixture: " + err); return fails; }
    l6i::boot_report();
    const l6::Table* t0 = l6::table_at(0);
    if (!t0) { check(false, "table 0 is gone"); return fails; }
    unsigned long long gguf_size = 0;
    long long gguf_mtime = 0;
    if (!stat_as(t.gguf, gguf_size, gguf_mtime) || gguf_size <= 64u * 1024u + 1) {
        check(false, "the fixture's GGUF is too small for a reader to walk");
        return fails;
    }
    // ThreadSanitizer's runtime helper thread shows up on the first std::thread a process makes. Spawn it before
    // counting, or the eight readers' bookkeeping gets dragged by the sanitizer rather than by the engine (native
    // builds never show this: three clean runs in a row there).
    { std::thread warm([] {}); warm.join(); }
    const int tasks0 = task_count();

    std::atomic<bool> stop(false), landed(false);
    ReadErrs e;
    std::vector<std::thread> th;
    for (int q = 0; q < 6; ++q)
        th.push_back(std::thread(read_the_model, std::ref(stop), t.gguf, gguf_size, q, std::ref(e),
                                 std::ref(landed)));
    // Two more readers walk the seat table itself while the generation is swapped underneath them: an answer that
    // says "bank" must route, and a row nobody crystallized must not start answering out of one.
    for (int q = 0; q < 2; ++q) {
        th.push_back(std::thread([&stop, &e, &landed] {
            unsigned long long round = 0;
            for (;;) {
                if (stop.load(std::memory_order_relaxed)) break;
                l4cat::Guard tab;
                tab.take(l4bank::pointed_ledger());
                const l4cat::Answer* a = tab ? tab->answer(3) : nullptr;
                if (landed.load(std::memory_order_relaxed) && !(a && a->bank)) ++e.route;
                const l4cat::Answer* u = tab ? tab->answer(20) : nullptr;
                if (u && u->bank) ++e.route;
                if ((++round % 64ULL) == 0) std::this_thread::yield();
            }
        }));
    }
    check(task_count() == tasks0 + 8, "eight readers did not start: " + std::to_string(tasks0) + " -> " +
                                          std::to_string(task_count()));

    for (int q = 0; q < 3 && l6i::c().landed.load() == 0; ++q) l6i::pump();
    landed.store(true);
    stop.store(true);
    for (std::size_t q = 0; q < th.size(); ++q) th[q].join();

    l6i::Counters& k = l6i::c();
    check(k.landed.load() == 1, "no bank landed while eight threads were reading: landed=" +
                                    std::to_string(k.landed.load()));
    check(e.enoent.load() == 0, "a reader answered ENOENT " + std::to_string(e.enoent.load()) + " times");
    check(e.short_read.load() == 0, "a reader ran out of file " + std::to_string(e.short_read.load()) + " times");
    check(e.mismatch.load() == 0, "a reader got bytes the model does not hold, " + std::to_string(e.mismatch.load()) +
                                      " times");
    check(e.route.load() == 0, "the seat table answered inconsistently under the generation change, " +
                                   std::to_string(e.route.load()) + " times");
    const std::string landed_path = t.nvme + "/l6idle-0.bank128";
    book::Idx ix;
    std::string berr;
    check(bank_is_sound(landed_path, berr, &ix), "the bank that landed under readers is not a bank: " + berr);
    check(ix.payload_crc64 == expected_crystallized_crc(t0, 0),
          "the bank that landed under readers sealed a value its own rows do not answer");
    std::string what;
    if (!crystallized_rows_match(landed_path, t0, 0, what, false)) check(false, what);
    check(live_gen() == 1, "the generation did not turn over while readers were inside the old one");
    check(task_count() == tasks0, "the readers did not all come back: " + std::to_string(tasks0) + " -> " +
                                      std::to_string(task_count()));
    return fails;
}

// 10 -- FNX_L6_IDLE_DRAIN_OUT: handing the crystallized bank back to the kernel must not cost a byte of it. The
// drive holds the only copy that matters (build_bank fsyncs before it renames), so what a hand-back may change is
// how fast the next reader is, never what it reads.
static int case_drained_bank_still_answers() {
    ::setenv("FNX_L6_IDLE_DRAIN_OUT", "1", 1);
    Tree t;
    std::string err;
    if (!boot_6b(t, kF32, false, err)) { check(false, "fixture: " + err); return fails; }
    check(l6i::out_drain_on(), "FNX_L6_IDLE_DRAIN_OUT=1 did not open the door");
    l6i::boot_report();
    const l6::Table* t0 = l6::table_at(0);
    if (!t0) { check(false, "table 0 is gone"); return fails; }
    const unsigned long long md5_before = fold_file(t.manifest);
    unsigned long long gguf_size = 0;
    long long gguf_mtime = 0;
    check(stat_as(t.gguf, gguf_size, gguf_mtime), "the fixture's GGUF cannot be stat'ed");

    l6i::pump();

    l6i::Counters& k = l6i::c();
    const std::string landed = t.nvme + "/l6idle-0.bank128";
    check(k.landed.load() == 1, "the pass landed " + std::to_string(k.landed.load()) + " banks, one was asked");
    check(k.out_drain_calls.load() == 2,
          "the hand-back asked " + std::to_string(k.out_drain_calls.load()) + " calls, two were asked (bank and index)");
    const unsigned long long drained = k.out_drain_bytes.load();
    check(drained >= book::BANK_BYTES && drained < book::BANK_BYTES + (1ULL << 20),
          "the hand-back named " + std::to_string(drained >> 20) + " MiB; a bank is 128 MiB and its index is small");

    // and the file is still a bank: same size, same check value, rows that answer, ledger that names it
    book::Idx ix;
    std::string berr;
    if (!bank_is_sound(landed, berr, &ix)) {
        check(false, "the drained bank is not a bank: " + berr);
    } else {
        check(ix.payload_crc64 == expected_crystallized_crc(t0, 0),
              "the drained bank seals a check value its own rows do not answer");
        check(ix.rows.size() == 10, "the drained bank answers " + std::to_string(ix.rows.size()) + " rows");
    }
    std::string what;
    if (!crystallized_rows_match(landed, t0, 0, what, false)) check(false, what);
    unsigned long long landed_size = 0;
    long long landed_mtime = 0;
    check(stat_as(landed, landed_size, landed_mtime) && landed_size == book::BANK_BYTES,
          "the drained bank is " + std::to_string(landed_size) + " bytes, and a bank is " +
              std::to_string(book::BANK_BYTES));
    tier::Asset na;
    check(ledger_line(t.manifest, "l6idle-0.bank128", na), "the drained run's ledger does not name the bank");
    check(na.payload_crc64 == ix.payload_crc64, "the drained run's ledger and index disagree");
    check(live_gen() == 1, "the drained crystallization did not turn the generation over");
    check(fold_file(t.manifest) != md5_before, "the drained run's ledger did not move");
    check(!any_partial(t.nvme), "the drained pass left a half-written file");
    unsigned long long gguf_size_after = 0;
    long long gguf_mtime_after = 0;
    check(stat_as(t.gguf, gguf_size_after, gguf_mtime_after) && gguf_size_after == gguf_size &&
              gguf_mtime_after == gguf_mtime,
          "the drained pass touched the GGUF it only reads");
    return fails;
}

// 10 -- the knobs answer the design's numbers, and so does the per-layer target table (案 A).
static int case_knobs_and_targets_are_pinned() {
    ::setenv("FNX_L6_IDLE_QUANT", "1", 1);
    ::unsetenv("FNX_L6_QUANT_CHUNK_MIB");
    ::unsetenv("FNX_L6_QUANT_MAX_WAIT_MS");
    ::unsetenv("FNX_L6_QUANT_TARGET");
    check(l6i::chunk_bytes() == 16ULL << 20, "the default chunk is not 16 MiB");
    ::setenv("FNX_L6_QUANT_CHUNK_MIB", "64", 1);
    check(l6i::chunk_bytes() == 64ULL << 20, "64 did not answer 64 MiB");
    ::setenv("FNX_L6_QUANT_CHUNK_MIB", "99999", 1);
    check(l6i::chunk_bytes() == 128ULL << 20, "the chunk cap is not one bank");
    ::setenv("FNX_L6_QUANT_CHUNK_MIB", "0", 1);
    check(l6i::chunk_bytes() == 16ULL << 20, "a zero chunk did not fall back to the default");
    ::setenv("FNX_L6_QUANT_CHUNK_MIB", "nonsense", 1);
    check(l6i::chunk_bytes() == 16ULL << 20, "a word in a number knob did not fall back to the default");
    ::unsetenv("FNX_L6_QUANT_CHUNK_MIB");

    check(l6i::gate_max_wait_ms() == 20000, "the gate ceiling default is not Step 5c's 20 s");
    ::setenv("FNX_L6_QUANT_MAX_WAIT_MS", "0", 1);
    check(l6i::gate_max_wait_ms() == 0, "a ceiling of zero has to mean hand back the job at once");
    ::unsetenv("FNX_L6_QUANT_MAX_WAIT_MS");

    check(l6i::target_mode() == "mother", "the default target is not the mother ship's own format");

    // Step 6c's third door (design step6 3.4-3): off unless the run says so. Read once, like the other doors, so this
    // is the first call in this process -- which is what makes the answer the boot's answer.
    ::unsetenv("FNX_L6_IDLE_DRAIN_OUT");
    check(!l6i::out_drain_on(), "the output hand-back is not off by default");

    check(l6i::target_type_for(fnx::T_F32) == fnx::T_Q8_0, "f32 does not aim at Q8_0");
    check(l6i::target_type_for(fnx::T_F16) == fnx::T_Q8_0, "f16 does not aim at Q8_0");
    check(l6i::target_type_for(fnx::T_BF16) == fnx::T_Q8_0, "bf16 does not aim at Q8_0");
    check(l6i::target_type_for(fnx::T_Q8_0) == fnx::T_Q8_0, "q8_0 is not already an answer");
    check(l6i::target_type_for(fnx::T_IQ3_S) == fnx::T_IQ3_S, "a graded type was guessed into something else");
    check(l6i::target_type_for(fnx::T_Q4_K) == fnx::T_Q4_K, "a K-quant was guessed into something else");
    check(l6i::encodable_from(fnx::T_F32) && l6i::encodable_from(fnx::T_F16) && l6i::encodable_from(fnx::T_BF16),
          "the three types this host can both read and write are not all encodable");
    check(!l6i::encodable_from(fnx::T_Q8_0) && !l6i::encodable_from(fnx::T_IQ3_S) &&
              !l6i::encodable_from(fnx::T_Q4_K),
          "a type with no encoder here claims to be encodable");
    return fails;
}

// ------------------------------------------------------------------ the table
struct Case {
    const char* name;
    int (*fn)();
    int min_lines, max_lines;   // how many `fnx: l6idle:` lines the case may print
    // Text every printed line of the case must carry (nullptr: no such demand). The parent reads the child's
    // captured stderr, so this is where a clause that only exists in the printed line can be pinned.
    const char* must_contain = nullptr;
};

static const Case kCases[] = {
    {"off_is_nothing", case_off_is_nothing, 0, 0},
    {"quiet_crystallizes_one_bank", case_quiet_crystallizes_one_bank, 2, 2},
    {"hot_pauses_and_continues", case_hot_pauses_and_continues, 3, 3},
    {"graded_type_passes_through", case_graded_type_passes_through, 2, 2},
    {"delta_target_is_refused", case_delta_target_is_refused, 2, 2},
    {"nan_parks_and_moves_on", case_nan_parks_and_moves_on, 7, 7},
    {"write_refused_keeps_ledger", case_write_refused_keeps_ledger, 3, 3},
    {"answered_banks_cost_a_skip", case_answered_banks_cost_a_skip, 3, 3},
    {"threads_read_while_crystallizing", case_threads_read_while_crystallizing, 2, 2},
    {"drained_bank_still_answers", case_drained_bank_still_answers, 2, 2, ", out drain 2 call(s) "},
    {"knobs_and_targets_are_pinned", case_knobs_and_targets_are_pinned, 0, 0},
};

int main() {
    // One case, in this process, for a debugger and for the sanitizer runs: L6IT_ONE=<case name>. The children below
    // fork, and a child that dies on a signal leaves nothing behind but an exit status.
    if (const char* one = std::getenv("L6IT_ONE")) {
        for (std::size_t k = 0; k < sizeof(kCases) / sizeof(kCases[0]); ++k) {
            if (std::strcmp(kCases[k].name, one) != 0) continue;
            ::setenv("L6IT_CASE", one, 1);
            const int mine = kCases[k].fn();
            std::printf("%s %-32s fails=%d\n", mine == 0 ? "ok  " : "FAIL", kCases[k].name, mine);
            return mine == 0 ? 0 : 1;
        }
        std::printf("l6_idle_test: no case named %s\n", one);
        return 2;
    }
    int failed_cases = 0;
    for (std::size_t k = 0; k < sizeof(kCases) / sizeof(kCases[0]); ++k) {
        ::setenv("L6IT_CASE", kCases[k].name, 1);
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
        const int printed = l6idle_lines(body);
        std::string bad_line;
        const bool shaped = line_is_well_formed(body, bad_line);
        const bool missing = kCases[k].must_contain != nullptr && body.find(kCases[k].must_contain) == std::string::npos;
        const bool exited = WIFEXITED(st) && WEXITSTATUS(st) == 0;
        const bool counted = printed >= kCases[k].min_lines &&
                             (kCases[k].max_lines < 0 || printed <= kCases[k].max_lines);
        const bool ok = exited && shaped && counted && !missing;
        std::printf("%s %-32s l6idle_lines=%d wants=%d..%d\n", ok ? "ok  " : "FAIL", kCases[k].name, printed,
                    kCases[k].min_lines, kCases[k].max_lines);
        if (!exited) {
            std::printf("  the child did not exit cleanly (signalled=%d status=%d)\n", WIFSIGNALED(st),
                        WIFEXITED(st) ? WEXITSTATUS(st) : -1);
            std::printf("%s", body.c_str());
        } else if (!counted || !shaped || missing) {
            if (missing) std::printf("  the printed lines do not carry \"%s\"\n", kCases[k].must_contain);
            std::printf("  line shape %s%s%s\n", shaped ? "ok" : "MALFORMED", bad_line.empty() ? "" : ": ",
                        bad_line.c_str());
            std::printf("%s", body.c_str());
        }
        if (!ok) ++failed_cases;
    }
    if (failed_cases) {
        std::printf("l6_idle_test: %d case(s) failed\n", failed_cases);
        return 1;
    }
    std::printf("l6_idle_test: %d cases, every one of them its own process\n",
                (int) (sizeof(kCases) / sizeof(kCases[0])));
    return 0;
}
