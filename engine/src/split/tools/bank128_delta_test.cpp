//  A difference that says which weights it adds onto, or it is not a difference: it is a second model that happens
//  to be smaller.
//
//  Step 1 reserved three format_tags for exactly that shape (src/bank128.hpp:64-66) and left the decoder to Step 2.
//  Step 2a is the encoder that fills the reservation, and this file is what proves the reservation was kept: every
//  bank it cuts has to pass the same index check (src/bank128.hpp:699) and the same delta record check
//  (src/bank128.hpp:824) a whole-model bank passes, with nothing added to the format.
//
//  Three questions, one per tag.  The composition that answers each one is the host math Step 2b's card-side
//  composer is written against, so it is checked here against the diff it started from rather than against itself:
//
//    LOWRANK_DELTA      rank coordinates a row, and the basis they live in rides in the same bank as a meta row.  A
//                       bank of rank 2 over 64 channels therefore carries its own basis: lease that bank and its
//                       rows rebuild with nothing else to fetch.  An all-zero diff is not a special case -- the fit
//                       finds no direction, the basis stays where it started, every coordinate is zero, and the
//                       composition answers the zeros exactly rather than approximately.
//    ACTIVE_CHAN_DELTA  only the channels the diff itself filled.  The mask is read out of the diff rather than
//                       promised by the plan, because a channel the diff never touched must not be carried and a
//                       channel it did touched has to be -- and it is written into the bank, so one bank in hand is
//                       still enough to say which column each float belongs to.  Composition there is bit exact:
//                       placement, no arithmetic.
//    BITPLANE_SLICE     one bit per channel in one of 32 planes.  One slice says almost nothing; the 32 of them
//                       answer for the integer, so this file cuts all 32 planes of the same rows and folds them
//                       back into one number, negative values included.
//
//  The base.  A delta bank carries a digest of the exact rows it was learned on -- where they live, what shape they
//  are, and one check value per row -- because a graduation added onto weights it was not learned on is not a
//  smaller answer, it is a wrong one.  Two roads fold that digest: a flat range of a file, and a bank's own row
//  table.  Both are compared here over the same bytes, and the two ways a base stops being the base are compared
//  too: one byte moved changes the digest, and a row table whose recorded check value has gone stale no longer
//  agrees with the bytes underneath it.
//
//  L5 is the other subject, and it is a name test.  An unfinished download and a half-arrived multi-part set are
//  refused before a byte is opened, with a message that says plainly that nothing was cut and nothing was deleted:
//  banks cut out of half a model seal perfectly and mean nothing.  A refusal that deletes would turn somebody's
//  in-flight archive into a re-download, so the files have to be sitting there afterwards, untouched.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include <ftw.h>
#include <dirent.h>
#include <fcntl.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <unistd.h>

#include "../src/bank_split.hpp"
#include "../src/delta_decode.hpp"

namespace book = fnx::bank128;
namespace tier = fnx::tier;
namespace cut128 = fnx::split128;
namespace bankcls = fnx::l2::bankcls;
namespace dec = fnx::delta;

static int fails = 0;

static void check(bool ok, const std::string& m) {
    if (!ok) {
        std::printf("FAIL: %s\n", m.c_str());
        ++fails;
    }
}

// A refusal has to be actionable from the one line a desk prints, so what is asked for here is the words an operator
// acts on -- not a pointer, not a code.
static void want_err(const std::string& err, const std::string& needle, const std::string& what) {
    if (err.find(needle) == std::string::npos) {
        std::printf("FAIL: %s refused with %s, which does not say \"%s\"\n", what.c_str(), err.c_str(), needle.c_str());
        ++fails;
    }
}

// One sequence for the whole run, so a rerun answers with the same diff and the same refusals as the run before it.
static unsigned long long g_seed = 0x9E3779B97F4A7C15ull;
static unsigned long long rnd() {
    g_seed = g_seed * 6364136223846793005ull + 1442695040888963407ull;
    return g_seed >> 33;
}

// The synthetic diff's shape.  64 channels is small enough to compose by hand in the test and wide enough that a
// rank-1 or rank-2 fit has something to find; a payload that starts behind a header is what a safetensors tensor
// actually looks like, so nothing here is accidentally proved by an offset of zero.
static const std::size_t kChans = 64;
static const std::size_t kBaseRowBytes = kChans * 4;             // the base's row, as the f32 rows were cut
static const unsigned long long kDiffHead = 512;                 // a payload that does not start at zero
static const char* const kHex16 = "0123456789abcdef";             // a well-formed base_digest

static std::string jstr(const std::string& s) { return "\"" + s + "\""; }

static std::string scratch() {
    const char* t = std::getenv("TMPDIR");
    std::string tmpl = std::string((t && *t) ? t : ".") + "/bank128_delta_XXXXXX";
    std::vector<char> buf(tmpl.begin(), tmpl.end());
    buf.push_back('\0');
    char* made = ::mkdtemp(buf.data());
    return made ? std::string(made) : std::string();
}

static bool make_dir(const std::string& path) {
    if (::mkdir(path.c_str(), 0755) == 0) return true;
    struct stat st;
    return ::stat(path.c_str(), &st) == 0 && S_ISDIR(st.st_mode);
}

static bool write_whole(const std::string& path, const void* p, std::size_t n, std::string& err) {
    const int fd = ::open(path.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0644);
    if (fd < 0) {
        err = "cannot create " + path;
        return false;
    }
    bool ok = true;
    std::size_t at = 0;
    const unsigned char* bytes = (const unsigned char*) p;
    while (ok && at < n) {
        const ssize_t w = ::write(fd, bytes + at, n - at);
        if (w <= 0) ok = false;
        else at += (std::size_t) w;
    }
    if (ok && ::fsync(fd) != 0) ok = false;
    ::close(fd);
    if (!ok) err = "cannot write " + path;
    return ok;
}

static bool read_range(const std::string& path, unsigned long long off, std::size_t n,
                       std::vector<unsigned char>& out, std::string& err) {
    const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) {
        err = "cannot open " + path;
        return false;
    }
    out.assign(n, 0);
    const bool ok = (n == 0) || cut128::read_at_all(fd, off, out.data(), n, path, err);
    ::close(fd);
    if (!ok && err.empty())
        err = "cannot read " + std::to_string(n) + " bytes at " + std::to_string(off) + " of " + path;
    return ok;
}

static std::size_t count_with_suffix(const std::string& dir, const std::string& suffix) {
    DIR* d = ::opendir(dir.c_str());
    if (!d) return 0;
    std::size_t n = 0;
    while (struct dirent* de = ::readdir(d)) {
        const std::string name = de->d_name;
        if (name.size() > suffix.size() && name.compare(name.size() - suffix.size(), suffix.size(), suffix) == 0) ++n;
    }
    ::closedir(d);
    return n;
}

static int wipe(const char* path, const struct stat*, int, struct FTW*) {
    if (::unlink(path) == 0) return 0;
    return (::rmdir(path) == 0) ? 0 : -1;
}

// One case's shelf: a directory of its own, and the five names a plan reaches through published against it.  The
// knobs are re-published per case so the 128 MiB banks one case spends cannot land beside another case's, and a
// case that passed spends no space at all once it is done.
struct Shelf {
    std::string root, nvme, hdd, diff, base, base_idx;
};

static bool publish(const char* name, const std::string& path) {
    return ::setenv(name, path.c_str(), 1) == 0;
}

static bool open_shelf(const std::string& top, const char* name, Shelf& s) {
    s.root = top + "/" + name;
    s.nvme = s.root + "/nvme";
    s.hdd = s.root + "/hdd";
    s.diff = s.root + "/diff.f32";
    s.base = s.root + "/base.f32";
    s.base_idx = s.root + "/base.idx";
    if (!make_dir(s.root) || !make_dir(s.nvme) || !make_dir(s.hdd)) return false;
    return publish("SPLIT128_NVME", s.nvme) && publish("SPLIT128_HDD", s.hdd) &&
           publish("SPLIT128_DIFF", s.diff) && publish("SPLIT128_BASE", s.base) &&
           publish("SPLIT128_BASEIDX", s.base_idx);
}

static void close_shelf(const Shelf& s, int fails_before) {
    if (fails == fails_before) ::nftw(s.root.c_str(), wipe, 8, FTW_DEPTH | FTW_PHYS);
    else std::printf("  the wreckage of this case stays in %s\n", s.root.c_str());
}

// The diff file: a header's worth of bytes, then the rows laid end to end as plain f32.
static bool write_diff(const std::string& path, const std::vector<float>& v, std::string& err) {
    std::vector<unsigned char> bytes(kDiffHead + v.size() * 4u, 0);
    if (!v.empty()) std::memcpy(bytes.data() + kDiffHead, v.data(), v.size() * 4u);
    return write_whole(path, bytes.data(), bytes.size(), err);
}

// The base file: count rows of the width the plan will name, with a pattern the digest can key on.
static bool write_base(const std::string& path, long long count, std::vector<unsigned char>& bytes, std::string& err) {
    bytes.assign((std::size_t) count * kBaseRowBytes, 0);
    for (std::size_t k = 0; k < bytes.size(); ++k) bytes[k] = (unsigned char) ((k * 37u + 11u) & 0xffu);
    return write_whole(path, bytes.data(), bytes.size(), err);
}

// ------------------------------------------------------------------ the plan one case cuts from
// Every case starts from the same shape: 64-channel f32 rows, a diff that begins behind a header, and a base cut the
// same width.  A case changes the fields its subject is about and leaves the rest alone, so the gap between two
// cases is the thing under test and not an accident of the text.
struct Cfg {
    std::string model_id = "delta-qwen";
    std::string tag = "LOWRANK_DELTA";
    std::string klass = "DISTILL_RW";
    std::string prefix = "delta-qwen";
    std::string file_format = "safetensors";
    int rank = 0;
    int plane = 0;
    std::string scale;              // BITPLANE_SLICE (Step 3b'): the quantum the split is cut at
    int rpm = 8;                      // rows_per_bank_max: how many delta rows share a bank
    long long first_bank = 0;
    long long count = 8;
    long long first_row = 0;
    long long base_count = 8;         // a case that means to disagree about the base moves this one only
    long long base_first_row = 0;
    std::size_t elems = kChans;
    std::size_t base_row_bytes = kBaseRowBytes;   // the width the plan names for the base's rows
    bool use_base_idx = false;        // the base arrives through a bank's row table instead of a flat range
};

static std::string plan_text(const Cfg& c, const std::string& manifest_path) {
    std::string s = "{";
    s += "\"model_id\":" + jstr(c.model_id);
    s += ",\"family\":\"qwen\"";
    s += ",\"payload_class\":" + jstr(c.klass);
    s += ",\"format_tag\":" + jstr(c.tag);
    s += ",\"dirty\":false";
    s += ",\"rows_per_bank_max\":" + std::to_string(c.rpm);
    s += ",\"first_bank_index\":" + std::to_string(c.first_bank);
    s += ",\"out_knob\":\"${SPLIT128_NVME}\"";
    s += ",\"asset_prefix\":" + jstr(c.prefix);
    s += ",\"rank\":" + std::to_string(c.rank);
    s += ",\"plane_index\":" + std::to_string(c.plane);
    if (!c.scale.empty()) s += ",\"scale\":" + jstr(c.scale);   // optional: absent means the 2b quantum of 1
    s += ",\"quant\":\"f32\"";
    s += ",\"base\":{\"path_knob\":\"${SPLIT128_BASE}\"";
    if (c.use_base_idx) s += ",\"idx_knob\":\"${SPLIT128_BASEIDX}\"";
    s += ",\"payload_off\":0";
    s += ",\"row_bytes\":" + std::to_string(c.base_row_bytes);
    s += ",\"first_row\":" + std::to_string(c.base_first_row);
    s += ",\"count\":" + std::to_string(c.base_count);
    s += ",\"dtype\":\"f32\"}";
    s += ",\"diff\":{\"file_format\":" + jstr(c.file_format);
    s += ",\"path_knob\":\"${SPLIT128_DIFF}\"";
    s += ",\"payload_off\":" + std::to_string(kDiffHead);
    s += ",\"first_row\":" + std::to_string(c.first_row);
    s += ",\"count\":" + std::to_string(c.count);
    s += ",\"elems_per_row\":" + std::to_string(c.elems) + "}";
    s += ",\"manifest\":{\"path\":" + jstr(manifest_path);
    s += ",\"nvme_knob\":\"${SPLIT128_NVME}\"";
    s += ",\"hdd_knob\":\"${SPLIT128_HDD}\"";
    s += ",\"quant\":\"f32\"";
    s += ",\"arch_note\":\"a delta cut for the test desk\"}";
    s += "}";
    return s;
}

// What a successful cut leaves behind: the banks, their base's digest, the shape the encoder derived from the diff's
// bytes, and the ledger as it read back off the disk.
struct Made {
    cut128::DeltaPlan plan;
    std::vector<cut128::Bank> banks;
    std::string digest;
    cut128::DeltaShape shape;
    tier::Manifest back;
    std::size_t seen_banks = 0;
    std::size_t seen_rows = 0;
};

// Cut, then answer the ledger the way a lease answers it: every bank checked against its own row table, the ledger
// read back from the file rather than reused from memory, and every asset walked by verify_ledger.  A delta only the
// encoder believes in is not a delta.
static bool cut_and_check(const std::string& js, const std::string& out_dir, Made& m, std::string& err) {
    if (!m.plan.from_json(js, err)) return false;
    if (!cut128::encode_delta(m.plan, out_dir, m.banks, m.digest, m.shape, err)) return false;
    for (std::size_t k = 0; k < m.banks.size(); ++k) {
        if (!book::verify_bank(m.banks[k].path, m.banks[k].idx, err)) {
            err = "bank " + std::to_string(k) + ": " + err;
            return false;
        }
    }
    tier::Manifest man;
    if (!cut128::delta_ledger(m.plan, m.banks, man, err)) return false;
    if (!tier::write_manifest(m.plan.manifest.path, man, err)) return false;
    if (!tier::load_manifest(m.plan.manifest.path, m.back, err)) return false;
    return cut128::verify_ledger(m.back, &m.seen_banks, &m.seen_rows, err);
}

// One row as it actually sits on the drive: one pread at the recorded offset for the recorded length.
static bool row_bytes_of(const cut128::Bank& b, const book::Row& r, std::vector<unsigned char>& out,
                         std::string& err) {
    return read_range(b.path, r.off_in_bank, r.bytes, out, err);
}

// A digest is a digest only in exactly sixteen lowercase hex digits.
static bool is_hex16(const std::string& s) {
    if (s.size() != 16) return false;
    for (std::size_t k = 0; k < s.size(); ++k) {
        if (std::string(kHex16).find(s[k]) == std::string::npos) return false;
    }
    return true;
}

// One field of the good text, edited once.  The needle is wide enough to be unique in the plan, so a refusal below
// changes one key and nothing else.
static std::string swap_once(const std::string& hay, const std::string& needle,
                             const std::string& repl, bool& ok) {
    const std::size_t at = hay.find(needle);
    ok = (at != std::string::npos);
    if (!ok) return hay;
    std::string out = hay;
    return out.replace(at, needle.size(), repl);
}

// ------------------------------------------------------------------ LOWRANK_DELTA
// An all-zero difference is the case that says the encoder is not quietly falling back to the row.  No direction has
// any energy, so the fit keeps the basis where it started, every coordinate comes out zero, and the composition of
// zero coordinates answers zero exactly.  A basis that stopped being orthonormal halfway would still compose the
// zeros, which is why the basis itself is checked here as well.
static void case_lowrank_zero(const std::string& top) {
    const int before = fails;
    Shelf s;
    if (!open_shelf(top, "lowrank-zero", s)) {
        check(false, "the lowrank zero desk could be laid out");
        return;
    }
    std::string err;
    const long long rows = 8;
    std::vector<unsigned char> raw;
    check(write_base(s.base, rows, raw, err), "the base is written");
    check(write_diff(s.diff, std::vector<float>((std::size_t) rows * kChans, 0.0f), err), "a zero diff is written");

    Cfg c;
    c.model_id = "delta-zero";
    c.prefix = "delta-zero";
    c.rank = 2;
    c.count = c.base_count = rows;
    Made m;
    const bool ok = cut_and_check(plan_text(c, s.root + "/ledger.manifest"), s.nvme, m, err);
    check(ok, "a rank-2 delta over an all-zero diff is cut: " + err);
    if (ok) {
        check(m.shape.row_bytes == cut128::delta_round8(2 * 4u), "a lowrank delta row is rank floats wide");
        check(m.shape.meta_bytes == cut128::delta_round8(2 * kChans * 4u), "the basis rides as the bank's meta row");
        check(m.shape.rows_per_bank == rows && m.shape.banks == 1, "eight rows fit one bank");
        check(m.shape.active == 0 && m.shape.mask.empty(), "a lowrank delta promises no channel mask");
        check(m.banks.size() == 1, "one bank was cut");
        check(m.banks[0].path == s.nvme + "/delta-zero-0000" + book::BANK_SUFFIX,
              "the bank is named by its prefix and index");
        check(m.seen_banks == 1 && m.seen_rows == (std::size_t) rows + 1, "the ledger answers every row");
        check(m.back.assets.size() == 1, "the base does not take a seat in its own delta's ledger");
        check(m.back.split.rows_per_bank_max == (int) (rows + 1),
              "the ledger's widest bank counts the meta row it really holds");
        check(is_hex16(m.digest), "the base's digest is sixteen hex digits: " + m.digest);

        const book::Idx& ix = m.banks[0].idx;
        check(ix.tag == book::TagLowrankDelta, "the bank is tagged LOWRANK_DELTA");
        check(ix.delta.kind == "LOWRANK_DELTA", "the delta record names its own tag");
        check(ix.delta.base_digest == m.digest, "the bank carries the digest of the base it adds onto");
        check(ix.delta.rank == 2, "the bank records the rank");
        check(ix.delta.plane_index == 0 && ix.delta.chan_mask_off == 0,
              "a lowrank bank records no plane and no mask offset");
        check(ix.rows.size() == (std::size_t) rows + 1, "eight rows and one basis row");

        const book::Row& meta = ix.rows[ix.rows.size() - 1];
        check(meta.row_id == cut128::DELTA_META_ROW_ID0, "the basis row sits above every row a model can name");
        check(meta.bytes == m.shape.meta_bytes, "the basis row is rank by chans");
        check(meta.quant.empty(), "the basis row is not a quantized weight");
        check(m.banks[0].idx.rows[0].bytes == m.shape.row_bytes, "a data row is as wide as the shape said");
        check(m.banks[0].idx.rows[0].dtype == "f32", "a delta row is f32");
        check(m.banks[0].idx.rows[0].quant == "f32", "a delta row records the quant it was cut with");

        std::vector<unsigned char> mb, rb;
        check(row_bytes_of(m.banks[0], meta, mb, err), "the basis row reads back");
        check(mb.size() == 2 * kChans * 4u, "the basis row is rank by chans of float");
        const float* basis = (const float*) mb.data();
        for (int i = 0; i < 2; ++i) {
            for (int j = 0; j <= i; ++j) {
                double dot = 0.0;
                const float* bi = basis + (std::size_t) i * kChans;
                const float* bj = basis + (std::size_t) j * kChans;
                for (std::size_t ch = 0; ch < kChans; ++ch) dot += (double) bi[ch] * (double) bj[ch];
                const double want_dot = (i == j) ? 1.0 : 0.0;
                check(std::fabs(dot - want_dot) <= 1e-9, "the basis rows are orthonormal");
            }
        }
        for (std::size_t r = 0; r < (std::size_t) rows; ++r) {
            check(ix.rows[r].row_id == (long long) r, "the delta seats the base's row ids in order");
            check(row_bytes_of(m.banks[0], ix.rows[r], rb, err), "a data row reads back");
            check(rb.size() == 8 && m.shape.row_bytes == 8, "the row is eight bytes wide");
            check(rb == std::vector<unsigned char>(8, 0), "every coordinate, and the pad, is zero");
            check(ix.rows[r].crc64 == book::crc64_xz(rb.data(), rb.size(), 0),
                  "the row's check value is the row's bytes");
            std::vector<float> back(kChans, 1.0f);
            cut128::lowrank_compose_row((const float*) rb.data(), basis, 2, kChans, back.data());
            bool exact = true;
            for (std::size_t ch = 0; ch < kChans; ++ch)
                if (back[ch] != 0.0f) exact = false;
            check(exact, "zero coordinates compose back to the zero row");
        }
    }
    close_shelf(s, before);
}

// How far a composition sits from the diff it was cut from: the two figures a desk reads to decide whether a
// graduation is worth leasing at all.
static void compare_rows(const std::vector<float>& want, const std::vector<float>& got, double& rmse,
                         double& cosine) {
    double sq = 0.0, dot = 0.0, nw = 0.0, ng = 0.0;
    for (std::size_t k = 0; k < want.size(); ++k) {
        const double a = (double) want[k], b = (double) got[k];
        sq += (a - b) * (a - b);
        dot += a * b;
        nw += a * a;
        ng += b * b;
    }
    rmse = want.empty() ? 0.0 : std::sqrt(sq / (double) want.size());
    cosine = (nw <= 0.0 || ng <= 0.0) ? 0.0 : dot / (std::sqrt(nw) * std::sqrt(ng));
}

// A diff that really is rank 1: every row is one direction scaled.  The fit has to find that direction out of the
// bank's own rows, and the coordinates plus the bank's own basis have to bring the rows back.
static void case_lowrank_fit(const std::string& top) {
    const int before = fails;
    Shelf s;
    if (!open_shelf(top, "lowrank-fit", s)) {
        check(false, "the lowrank fit desk could be laid out");
        return;
    }
    std::string err;
    const long long rows = 8;
    std::vector<float> dir(kChans), diff((std::size_t) rows * kChans, 0.0f);
    for (std::size_t ch = 0; ch < kChans; ++ch)
        dir[ch] = (float) ((ch % 7) + 1) / 8.0f * ((ch & 1) ? -1.0f : 1.0f);
    for (long long r = 0; r < rows; ++r) {
        const float amp = (float) (r + 1) * 0.25f;
        for (std::size_t ch = 0; ch < kChans; ++ch) diff[(std::size_t) r * kChans + ch] = amp * dir[ch];
    }
    std::vector<unsigned char> raw;
    check(write_base(s.base, rows, raw, err), "the base is written");
    check(write_diff(s.diff, diff, err), "a rank-1 diff is written");

    Cfg c;
    c.model_id = "delta-fit";
    c.prefix = "delta-fit";
    c.rank = 1;
    c.count = c.base_count = rows;
    Made m;
    const bool ok = cut_and_check(plan_text(c, s.root + "/ledger.manifest"), s.nvme, m, err);
    check(ok, "a rank-1 delta is cut: " + err);
    if (ok) {
        check(m.shape.row_bytes == 8 && m.shape.meta_bytes == 256, "one coordinate and a 64-wide basis row");
        check(m.shape.banks == 1 && m.banks.size() == 1, "eight rows of a coordinate fit one bank");
        check(m.banks[0].idx.delta.rank == 1, "the rank travels with the bank");

        std::vector<unsigned char> mb;
        check(row_bytes_of(m.banks[0], m.banks[0].idx.rows[8], mb, err), "the basis row reads back");
        const float* basis = (const float*) mb.data();
        double norm = 0.0;
        for (std::size_t ch = 0; ch < kChans; ++ch) norm += (double) basis[ch] * (double) basis[ch];
        check(std::fabs(std::sqrt(norm) - 1.0) <= 1e-6, "the fitted basis is a unit vector");

        std::vector<float> back((std::size_t) rows * kChans, 0.0f);
        for (long long r = 0; r < rows; ++r) {
            std::vector<unsigned char> rb;
            if (!row_bytes_of(m.banks[0], m.banks[0].idx.rows[(std::size_t) r], rb, err)) {
                check(false, "a coordinate row reads back");
                break;
            }
            cut128::lowrank_compose_row((const float*) rb.data(), basis, 1, kChans,
                                        back.data() + (std::size_t) r * kChans);
        }
        double rmse = 0.0, cosine = 0.0;
        compare_rows(diff, back, rmse, cosine);
        check(rmse <= 1e-4, "a rank-1 delta composes back within 1e-4 (rmse " + std::to_string(rmse) + ")");
        check(cosine >= 0.9999, "and points the same way (cos " + std::to_string(cosine) + ")");
    }
    close_shelf(s, before);
}

// More rows than one bank holds, and an asset that does not start at bank zero.  Every bank has to carry its own
// basis -- a lease takes one bank, not the asset -- and the row ids have to keep counting from the base's first row
// across the joins with nothing seated twice.
static void case_multi_bank(const std::string& top) {
    const int before = fails;
    Shelf s;
    if (!open_shelf(top, "multi-bank", s)) {
        check(false, "the multi-bank desk could be laid out");
        return;
    }
    std::string err;
    const long long rows = 9;
    std::vector<float> dir(kChans), diff((std::size_t) rows * kChans, 0.0f);
    for (std::size_t ch = 0; ch < kChans; ++ch)
        dir[ch] = (float) ((ch % 5) + 2) / 16.0f * ((ch % 3) ? -1.0f : 1.0f);
    for (long long r = 0; r < rows; ++r) {
        const float amp = (float) (r + 1) * 0.5f + 1.0f;
        for (std::size_t ch = 0; ch < kChans; ++ch) diff[(std::size_t) r * kChans + ch] = amp * dir[ch];
    }
    std::vector<unsigned char> raw;
    check(write_base(s.base, rows, raw, err), "the base is written");
    check(write_diff(s.diff, diff, err), "a nine-row diff is written");

    Cfg c;
    c.model_id = "delta-wide";
    c.prefix = "delta-wide";
    c.rank = 1;
    c.rpm = 4;
    c.first_bank = 5;
    c.first_row = c.base_first_row = 100;
    c.count = c.base_count = rows;
    Made m;
    const bool ok = cut_and_check(plan_text(c, s.root + "/ledger.manifest"), s.nvme, m, err);
    check(ok, "nine rows at four a bank are cut: " + err);
    if (ok) {
        check(m.shape.rows_per_bank == 4 && m.shape.banks == 3, "four, four and the last one");
        check(m.banks.size() == 3, "three banks were cut");
        const long long want_rows[3] = {5, 5, 2};
        for (std::size_t b = 0; b < m.banks.size(); ++b) {
            const long long idx = 5 + (long long) b;
            std::string leaf = "/delta-wide-";
            if (idx < 1000) leaf += std::string(4 - (int) std::to_string(idx).size(), '0');
            leaf += std::to_string(idx) + book::BANK_SUFFIX;
            check(m.banks[b].path == s.nvme + leaf, "bank " + std::to_string(b) + " carries its own index in its name");
            check(m.banks[b].idx.bank_index == idx, "and records it");
            check(m.banks[b].idx.rows.size() == (std::size_t) want_rows[b],
                  "bank " + std::to_string(b) + " holds the rows it should, basis row included");
            check(m.banks[b].idx.rows[m.banks[b].idx.rows.size() - 1].row_id ==
                      cut128::DELTA_META_ROW_ID0 + idx,
                  "and its basis row is named by that bank alone");
        }
        check(m.seen_banks == 3 && m.seen_rows == 12, "the ledger answers nine rows and three bases");
        check(m.back.split.rows_per_bank_max == 5, "the widest bank is five seats");

        std::vector<float> back((std::size_t) rows * kChans, 0.0f);
        std::vector<bool> seated((std::size_t) rows, false);
        long long next = 100;
        for (std::size_t b = 0; b < m.banks.size(); ++b) {
            const book::Idx& ix = m.banks[b].idx;
            std::vector<unsigned char> mb;
            if (!row_bytes_of(m.banks[b], ix.rows[ix.rows.size() - 1], mb, err)) {
                check(false, "a bank's basis row reads back");
                break;
            }
            const float* basis = (const float*) mb.data();
            for (std::size_t r = 0; r + 1 < ix.rows.size(); ++r) {
                check(ix.rows[r].row_id == next, "row ids run unbroken across the banks");
                ++next;
                const long long which = ix.rows[r].row_id - 100;
                if (which < 0 || which >= rows) {
                    check(false, "a row id is inside the range the plan named");
                    continue;
                }
                check(!seated[(std::size_t) which], "one expert, one seat");
                seated[(std::size_t) which] = true;
                std::vector<unsigned char> rb;
                if (!row_bytes_of(m.banks[b], ix.rows[r], rb, err)) {
                    check(false, "a coordinate row reads back");
                    break;
                }
                cut128::lowrank_compose_row((const float*) rb.data(), basis, 1, kChans,
                                            back.data() + (std::size_t) which * kChans);
            }
        }
        check(std::find(seated.begin(), seated.end(), false) == seated.end(), "every row of the diff found a bank");
        double rmse = 0.0, cosine = 0.0;
        compare_rows(diff, back, rmse, cosine);
        check(rmse <= 1e-4, "each bank rebuilds its own rows within 1e-4 (rmse " + std::to_string(rmse) + ")");
        check(cosine >= 0.9999, "and the asset points the same way (cos " + std::to_string(cosine) + ")");
    }
    close_shelf(s, before);
}

// ------------------------------------------------------------------ ACTIVE_CHAN_DELTA
// The mask is read out of the diff, not promised by a plan.  Sixteen channels answer in every row and one channel
// answers in a single row: seventeen columns are carried, and a channel that was flat zero everywhere is not --
// which is the whole economy of the tag.  Composition here is placement only, so the rows have to come back bit for
// bit, and the mask has to be readable out of the bank at the offset the delta record names.
static void case_active_chan(const std::string& top) {
    const int before = fails;
    Shelf s;
    if (!open_shelf(top, "active-chan", s)) {
        check(false, "the active-channel desk could be laid out");
        return;
    }
    std::string err;
    const long long rows = 8;
    std::vector<float> diff((std::size_t) rows * kChans, 0.0f);
    std::vector<bool> ever(kChans, false);
    for (long long r = 0; r < rows; ++r) {
        for (std::size_t ch = 0; ch < kChans; ++ch) {
            if (ch % 4 == 0) diff[(std::size_t) r * kChans + ch] = (float) ((int) ch - 30) / 4.0f;
        }
        if (r == 3) diff[(std::size_t) r * kChans + 2] = 1.5f;
    }
    for (std::size_t ch = 0; ch < kChans; ++ch)
        for (long long r = 0; r < rows; ++r)
            if (diff[(std::size_t) r * kChans + ch] != 0.0f) ever[ch] = true;
    std::vector<unsigned char> want_mask((kChans + 7) / 8, 0);
    std::size_t want_active = 0;
    for (std::size_t ch = 0; ch < kChans; ++ch) {
        if (!ever[ch]) continue;
        ++want_active;
        cut128::chan_put(want_mask.data(), ch);
    }
    check(want_active == 17, "sixteen always and one once is seventeen channels");

    std::vector<unsigned char> raw;
    check(write_base(s.base, rows, raw, err), "the base is written");
    check(write_diff(s.diff, diff, err), "a sparse diff is written");

    Cfg c;
    c.model_id = "delta-chan";
    c.tag = "ACTIVE_CHAN_DELTA";
    c.prefix = "delta-chan";
    c.rank = 0;
    c.count = c.base_count = rows;
    Made m;
    const bool ok = cut_and_check(plan_text(c, s.root + "/ledger.manifest"), s.nvme, m, err);
    check(ok, "an active-channel delta is cut: " + err);
    if (ok) {
        check(m.shape.active == want_active, "the encoder found the seventeen channels the diff filled");
        check(m.shape.mask == want_mask, "and read the same mask the rows spell");
        check(m.shape.row_bytes == cut128::delta_round8(17 * 4u) && m.shape.row_bytes == 72,
              "seventeen coordinates is a row of 72 bytes");
        check(m.shape.meta_bytes == 8, "the mask rides as a meta row of its own");
        check(m.banks.size() == 1, "eight rows fit one bank");
        check(m.banks[0].idx.delta.chan_mask_off == (std::size_t) rows * m.shape.row_bytes,
              "the record names where in the bank the mask sits");
        check(m.banks[0].idx.delta.rank == 0 && m.banks[0].idx.delta.plane_index == 0,
              "and neither a rank nor a plane");

        std::vector<unsigned char> at_mask;
        check(read_range(m.banks[0].path, m.banks[0].idx.delta.chan_mask_off, want_mask.size(), at_mask, err),
              "the mask reads back out of the bank at its own offset");
        check(at_mask == want_mask, "and it is the mask the diff implied");

        const book::Row& meta = m.banks[0].idx.rows[rows];
        check(meta.row_id == cut128::DELTA_META_ROW_ID0, "the mask row is a meta row");
        check(meta.bytes == 8 && meta.quant.empty(), "one byte per eight channels, and not a weight");
        std::vector<unsigned char> mb;
        check(row_bytes_of(m.banks[0], meta, mb, err), "the mask row reads back");
        check(mb == want_mask, "with the same bytes as the offset the record names");

        std::vector<float> back((std::size_t) rows * kChans, 1.0f);
        for (long long r = 0; r < rows; ++r) {
            std::vector<unsigned char> rb;
            if (!row_bytes_of(m.banks[0], m.banks[0].idx.rows[(std::size_t) r], rb, err)) {
                check(false, "a packed row reads back");
                break;
            }
            check(rb.size() == 72, "a packed row is 72 bytes on the drive");
            bool pad_zero = true;
            for (std::size_t k = 17 * 4; k < 72; ++k) if (rb[k] != 0) pad_zero = false;
            check(pad_zero, "the four bytes that round a row up to eight are zero");
            cut128::active_chan_compose_row((const float*) rb.data(), want_mask.data(), kChans,
                                            back.data() + (std::size_t) r * kChans);
        }
        check(back == diff, "an active-channel delta composes back bit for bit");
    }
    close_shelf(s, before);
}

// ------------------------------------------------------------------ BITPLANE_SLICE
// One plane says one bit per channel, so this case cuts all 32 planes of the same two rows and folds them back into
// one number.  Negative values are the point: plane 31 is the sign, and a slice that forgot which plane it was would
// put the sign anywhere.  The 32 banks all stay on the drive until the fold is done, because a slice is only worth
// something in the presence of the other 31.
static void case_bitplanes(const std::string& top) {
    const int before = fails;
    Shelf s;
    if (!open_shelf(top, "bitplanes", s)) {
        check(false, "the bitplane desk could be laid out");
        return;
    }
    std::string err;
    const long long rows = 2;
    std::vector<int> want((std::size_t) rows * kChans, 0);
    std::vector<float> diff((std::size_t) rows * kChans, 0.0f);
    for (std::size_t k = 0; k < want.size(); ++k) {
        want[k] = (int) (rnd() % 4096ull) - 2048;
        diff[k] = (float) want[k];
    }
    std::vector<unsigned char> raw;
    check(write_base(s.base, rows, raw, err), "the base is written");
    check(write_diff(s.diff, diff, err), "an integer diff is written");

    std::vector<Made> planes;
    bool all_ok = true;
    for (int p = 0; p < cut128::DELTA_PLANES; ++p) {
        Cfg c;
        c.model_id = "delta-planes";
        c.tag = "BITPLANE_SLICE";
        c.klass = "TEACHER_RO";
        c.prefix = "delta-planes";
        c.plane = p;
        c.first_bank = p;
        c.count = c.base_count = rows;
        Made m;
        std::string leaf = "/ledger-plane-";
        leaf += std::string(3 - (int) std::to_string(p).size(), '0');
        leaf += std::to_string(p) + ".manifest";
        if (!cut_and_check(plan_text(c, s.root + leaf), s.nvme, m, err)) {
            check(false, "plane " + std::to_string(p) + " is cut: " + err);
            all_ok = false;
            break;
        }
        planes.push_back(std::move(m));
    }
    if (all_ok && planes.size() == (std::size_t) cut128::DELTA_PLANES) {
        for (std::size_t p = 0; p < planes.size(); ++p) {
            const Made& m = planes[p];
            check(m.shape.meta_bytes == 0, "a plane carries no meta row of its own");
            check(m.shape.row_bytes == cut128::delta_round8((kChans + 7) / 8) && m.shape.row_bytes == 8,
                  "one bit per channel over 64 channels is 8 bytes");
            check(m.banks.size() == 1 && m.banks[0].idx.rows.size() == (std::size_t) rows,
                  "two rows, one bank, no meta row");
            check(m.banks[0].idx.delta.plane_index == (long long) p, "and the slice says which plane it is");
            check(m.banks[0].idx.delta.kind == "BITPLANE_SLICE", "the record names the tag");
            check(m.digest == planes[0].digest, "every plane of one base carries one digest");
            // Step 3b' added two optional decimals to a plane's record. A bank cut without one carries neither, and
            // the reader's answer for it is still the 2b convention -- 2^plane, sign bit negative -- so every slice
            // this file cut before 3b' (and every one on somebody's drive) decodes as it always did.
            check(m.banks[0].idx.delta.scale.empty() && m.banks[0].idx.delta.unit.empty(),
                  "a plane cut without a scale carries neither decimal, so its index is the bytes it always was");
            float lunit = 0.f;
            std::string uerr;
            const float legacy = (p == 31) ? -2147483648.0f : (float) (1u << (unsigned) p);
            check(dec::plane_unit_of_index(m.banks[0].idx, lunit, uerr) && lunit == legacy,
                  "and such a plane still answers its 2b unit of " + book::j_float(legacy) + ": " + uerr);
        }
        std::vector<unsigned int> acc(kChans, 0);
        for (long long r = 0; r < rows; ++r) {
            std::fill(acc.begin(), acc.end(), 0u);
            for (std::size_t p = 0; p < planes.size(); ++p) {
                std::vector<unsigned char> rb;
                const book::Idx& ix = planes[p].banks[0].idx;
                if (!row_bytes_of(planes[p].banks[0], ix.rows[(std::size_t) r], rb, err)) {
                    check(false, "a plane's row reads back");
                    break;
                }
                check(rb.size() == 8, "a plane row is 8 bytes, pad included");
                cut128::bitplane_apply_row(rb.data(), (int) p, kChans, acc.data());
            }
            bool same = true;
            for (std::size_t ch = 0; ch < kChans; ++ch) {
                long long v = (long long) acc[ch];
                if (v >= 2147483648ll) v -= 4294967296ll;
                if (v != (long long) want[(std::size_t) r * kChans + ch]) same = false;
            }
            check(same, "all 32 planes fold back into row " + std::to_string(r) + ", negatives included");
        }
        check(count_with_suffix(s.nvme, book::BANK_SUFFIX) == 32, "32 plane banks are on the drive");
        check(count_with_suffix(s.nvme, ".idx") == 32, "each with its own row table");
        check(count_with_suffix(s.root, ".manifest") == 32, "each with its own ledger");
    }
    close_shelf(s, before);
}

// A plane cut at a quantum (Step 3b').  The 32 slices above are cut at 1, which is the convention Step 2b left
// behind and which is only right for a diff already measured in integers: a difference learned on weights of order
// 1e-2 rounds to zero at that quantum, so no plane of it is ever set.  Here the same two rows are cut at a quantum
// of 1/16, which makes the same diff land inside the planes while keeping the numbers small enough that every figure
// below is exact rather than approximate.  Three things are under test:
//   * the index carries both decimals, spelled the one way its crc can follow (src/bank128.hpp j_float), and the
//     pair round-trips through write / load with the same seal;
//   * the unit is the scale times *this* plane, which is the promise check() makes and the only arithmetic a bit
//     knows at an output;
//   * the 32 slices fold back into the diff they were cut from -- the integer times the quantum, exactly -- which is
//     what delta_decode.hpp:520 answers a row with, and what src/delta_apply.hpp's kernel adds onto a GEMM's answer.
static void case_bitplane_scaled(const std::string& top) {
    const int before = fails;
    Shelf s;
    if (!open_shelf(top, "bitplanes-scaled", s)) {
        check(false, "the scaled bitplane desk could be laid out");
        return;
    }
    constexpr float kScale = 0.0625f;      // the quantum, in the row's own weight units
    std::string err;
    const long long rows = 2;
    std::vector<int> want((std::size_t) rows * kChans, 0);
    std::vector<float> diff((std::size_t) rows * kChans, 0.0f);
    for (std::size_t k = 0; k < want.size(); ++k) {
        want[k] = (int) (rnd() % 4096ull) - 2048;      // not multiples of the quantum's own plane step by design
        diff[k] = (float) want[k];
    }
    std::vector<unsigned char> raw;
    check(write_base(s.base, rows, raw, err), "the base is written");
    check(write_diff(s.diff, diff, err), "an integer diff is written");

    std::vector<Made> planes;
    bool all_ok = true;
    for (int p = 0; p < cut128::DELTA_PLANES; ++p) {
        Cfg c;
        c.model_id = "delta-planes-scaled";
        c.tag = "BITPLANE_SLICE";
        c.klass = "TEACHER_RO";
        c.prefix = "delta-planes-scaled";
        c.plane = p;
        c.scale = "0.0625";
        c.first_bank = p;
        c.count = c.base_count = rows;
        Made m;
        std::string leaf = "/ledger-scaled-";
        leaf += std::string(3 - (int) std::to_string(p).size(), '0');
        leaf += std::to_string(p) + ".manifest";
        if (!cut_and_check(plan_text(c, s.root + leaf), s.nvme, m, err)) {
            check(false, "scaled plane " + std::to_string(p) + " is cut: " + err);
            all_ok = false;
            break;
        }
        planes.push_back(std::move(m));
    }
    if (all_ok && planes.size() == (std::size_t) cut128::DELTA_PLANES) {
        for (std::size_t p = 0; p < planes.size(); ++p) {
            const book::Idx& ix = planes[p].banks[0].idx;
            const float pu = (p == 31) ? -2147483648.0f : (float) (1u << (unsigned) p);
            check(ix.delta.scale == "0.0625", "plane " + std::to_string(p) + " carries the quantum it was cut at");
            check(ix.delta.unit == book::j_float(kScale * pu),
                  "and the unit one set bit adds, spelled the way its crc can follow (" +
                      book::j_float(kScale * pu) + " is what it says: " + ix.delta.unit + ")");
            float unit = 0.f;
            std::string uerr;
            check(dec::plane_unit_of_index(ix, unit, uerr) && unit == kScale * pu,
                  "the reader agrees, plane by plane: " + uerr);
            // the seal follows the spelling: rewrite what was read and the crc is the same number
            const std::string back = s.root + "/rescaled-" + std::to_string(p) + ".idx";
            if (book::write_idx(back, ix, err)) {
                book::Idx again;
                check(book::load_idx(back, again, err) && again.idx_crc64 == ix.idx_crc64 &&
                          again.delta.scale == ix.delta.scale && again.delta.unit == ix.delta.unit,
                      "a sealed scaled index rewritten reads back with the same crc: " + err);
            } else {
                check(false, "a scaled index can be rewritten: " + err);
            }
        }
        // 32 planes folded at the quantum are the diff, and nothing else: the integer is what the bits say, and the
        // float is that integer times the scale.  A unit that had drifted from the scale would show here.
        for (long long r = 0; r < rows; ++r) {
            std::vector<unsigned int> acc(kChans, 0u);
            bool readable = true;
            for (std::size_t p = 0; p < planes.size() && readable; ++p) {
                std::vector<unsigned char> rb;
                const book::Idx& ix = planes[p].banks[0].idx;
                if (!row_bytes_of(planes[p].banks[0], ix.rows[(std::size_t) r], rb, err)) {
                    check(false, "a scaled plane's row reads back");
                    readable = false;
                    break;
                }
                cut128::bitplane_apply_row(rb.data(), (int) p, kChans, acc.data());
            }
            if (!readable) break;
            bool int_same = true, scaled_same = true;
            for (std::size_t ch = 0; ch < kChans; ++ch) {
                const std::size_t k = (std::size_t) r * kChans + ch;
                long long v = (long long) acc[ch];
                if (v >= 2147483648ll) v -= 4294967296ll;
                // The integer the 32 planes name is the diff over the quantum, not the diff: at a quantum of 1/16
                // that is 16 times the weight, and it is the next line that promises the walk back onto the weight.
                const long long qi = (long long) std::llround((double) diff[k] / (double) kScale);
                if (v != qi) int_same = false;
                const float scaled = kScale * (float) v;
                if (!(scaled == diff[k])) scaled_same = false;
            }
            check(int_same, "the 32 scaled planes name row " + std::to_string(r) + "'s diff over the quantum");
            check(scaled_same, "and that integer times the quantum is row " + std::to_string(r) + "'s diff exactly");
        }
    }
    close_shelf(s, before);
}

// ------------------------------------------------------------------ the base's two roads
// A delta says which weights it adds onto by folding a digest of them.  There are two ways to get at those rows -- a
// flat range of a file, and a bank's own row table -- and they have to answer with the same sixteen digits over the
// same bytes, because a graduation written today is added onto whatever the base looked like when the digest was
// folded, and the desk cannot be asked which road it came by.
static bool base_flat_ref(cut128::BaseRef& b) {
    b.path_knob = "${SPLIT128_BASE}";
    b.idx_knob = "";
    b.payload_off = 0;
    b.row_bytes = kBaseRowBytes;
    b.first_row = 0;
    b.count = 8;
    b.dtype = "f32";
    return true;
}

// The base as a bank's row table: one row per expert, the check value of the bytes that are really there, and the
// source the table was cut out of.  crc_flip says whether the recorded values still agree with the file.
static bool write_base_idx(const Shelf& s, long long rows, const std::vector<unsigned char>& raw,
                           const std::string& dtype, bool break_ids, bool stale_crc, std::string& err) {
    book::Idx ix;
    ix.payload_class = (unsigned char) bankcls::L2Cold;
    ix.tag = book::TagRaw;
    ix.family = "qwen";
    ix.model_id = "base-flat";
    ix.bank_index = 0;
    ix.tier_hint = "nvme";
    struct stat st;
    if (::stat(s.base.c_str(), &st) != 0) {
        err = "the base has to be on the drive before its row table is written";
        return false;
    }
    ix.source.file_format = "safetensors";
    ix.source.path_knob = "${SPLIT128_BASE}";
    ix.source.payload_off = 0;
    ix.source.payload_bytes = (unsigned long long) rows * kBaseRowBytes;
    ix.source.dtype = dtype;
    ix.source.size = (unsigned long long) st.st_size;
    ix.source.mtime = (long long) st.st_mtime;
    for (long long k = 0; k < rows; ++k) {
        book::Row r;
        r.row_id = k + (break_ids && k == rows - 1 ? 2 : 0);
        r.off_in_bank = (std::size_t) k * kBaseRowBytes;
        r.bytes = kBaseRowBytes;
        r.dtype = dtype;
        r.quant = "f32";
        r.crc64 = book::crc64_xz(raw.data() + (std::size_t) k * kBaseRowBytes, kBaseRowBytes, 0);
        if (stale_crc && k == 1) r.crc64 ^= 1ull;
        ix.rows.push_back(r);
    }
    return book::write_idx(s.base_idx, ix, err);
}

static void case_digest_roads(const std::string& top) {
    const int before = fails;
    Shelf s;
    if (!open_shelf(top, "digest-roads", s)) {
        check(false, "the digest desk could be laid out");
        return;
    }
    std::string err;
    std::vector<unsigned char> raw;
    check(write_base(s.base, 8, raw, err), "the base is written");
    check(publish("SPLIT128_BASEIDX", s.base_idx), "the base's row table is published");

    cut128::BaseRef b;
    base_flat_ref(b);
    std::string flat, via_idx;
    check(cut128::base_digest(b, flat, err), "the flat road folds a digest: " + err);
    check(is_hex16(flat), "the flat digest is sixteen hex digits: " + flat);

    check(write_base_idx(s, 8, raw, "f32", false, false, err), "the base's row table is written: " + err);
    b.idx_knob = "${SPLIT128_BASEIDX}";
    check(cut128::base_digest(b, via_idx, err), "the row table folds a digest too: " + err);
    check(via_idx == flat, "and both roads agree: flat " + flat + ", row table " + via_idx);

    // One byte moved.  The flat road sees the new bytes; the row table still carries the check values of the old ones,
    // so it no longer answers with what the file now says -- which is the whole reason a digest is folded from rows.
    std::vector<unsigned char> moved = raw;
    moved[7] = (unsigned char) (moved[7] ^ 0xFFu);
    check(write_whole(s.base, moved.data(), moved.size(), err), "one byte of the base is moved");
    std::string flat_moved, stale_idx;
    b.idx_knob = "";
    check(cut128::base_digest(b, flat_moved, err), "the moved base folds");
    b.idx_knob = "${SPLIT128_BASEIDX}";
    check(cut128::base_digest(b, stale_idx, err), "and so does its stale row table");
    check(flat_moved != flat, "a moved byte changes the digest");
    check(stale_idx != flat_moved, "and an index that no longer matches its file stops answering for it");

    // The bytes back where they were, and only one recorded check value wrong: the road that trusts the table is the
    // road that has to refuse.
    check(write_whole(s.base, raw.data(), raw.size(), err), "the base is put back");
    check(write_base_idx(s, 8, raw, "f32", false, true, err), "a stale check value is written into the table");
    std::string wrong;
    check(cut128::base_digest(b, wrong, err), "the row table with one stale check value folds");
    check(wrong != flat, "and it is no longer the digest of those bytes");
    // The name the base is reached through is part of what a digest folds.  A graduation aimed at a copy of the very
    // same bytes under another name therefore refuses, which is the answer the desk wants: the same weights sitting
    // in two places are not one base until somebody says which of them is authoritative.
    book::Idx bix;
    if (!book::load_idx(s.base_idx, bix, err)) {
        check(false, "the base's row table reads back for a name test: " + err);
    } else {
        std::string here, copy, again;
        check(dec::base_digest_of_index(bix, s.base, here, err), "the base folds under its own name: " + err);
        check(dec::base_digest_of_index(bix, s.base + "-copy", copy, err),
              "and under the name of a copy that holds those same bytes");
        check(!here.empty() && here != copy, "a base under another name is another base: " + here + " against " + copy);
        check(dec::base_digest_of_index(bix, s.base, again, err) && again == here,
              "and one name folds the same digits every time it is asked");
    }
    check(count_with_suffix(s.nvme, book::BANK_SUFFIX) == 0, "a digest folds bytes; it cuts no banks");
    close_shelf(s, before);
}

// ------------------------------------------------------------------ what is refused, and in whose words
// A delta that meant something slightly different is a wrong answer with a crc on it, so every one of these has to be
// turned away before a byte of bank is written, and with words an operator can act on.  A refusal that wrote half a
// bank would leave an asset the ledger does not name; a refusal that deleted would turn somebody's archive into a
// re-download.
static void refuse_plan(const std::string& js, const std::string& needle, const std::string& what) {
    std::string why;
    check(!cut128::DeltaPlan().from_json(js, why), what + " is turned away");
    want_err(why, needle, what);
}

static void refuse_encode(const std::string& js, const std::string& out_dir, const std::string& needle,
                          const std::string& what) {
    std::string err, digest;
    cut128::DeltaShape shape;
    cut128::DeltaPlan plan;
    if (!plan.from_json(js, err)) {
        std::printf("FAIL: %s reaches the encoder, and it did not: %s\n", what.c_str(), err.c_str());
        ++fails;
        return;
    }
    std::vector<cut128::Bank> banks;
    check(!cut128::encode_delta(plan, out_dir, banks, digest, shape, err), what + " is turned away");
    want_err(err, needle, what);
}

static void case_refusals(const std::string& top) {
    const int before = fails;
    Shelf s;
    if (!open_shelf(top, "refusals", s)) {
        check(false, "the refusal desk could be laid out");
        return;
    }
    std::string err;
    const long long rows = 8;
    std::vector<unsigned char> raw;
    check(write_base(s.base, rows, raw, err), "the base is written");
    std::vector<float> good((std::size_t) rows * kChans, 0.0f);
    for (std::size_t k = 0; k < good.size(); ++k) good[k] = (float) ((int) (k % 17) - 8) / 3.0f;
    check(write_diff(s.diff, good, err), "a workable diff is written");

    Cfg base_cfg;
    base_cfg.model_id = "delta-refuse";
    base_cfg.prefix = "delta-refuse";
    base_cfg.rank = 2;
    base_cfg.count = base_cfg.base_count = rows;
    const std::string mpath = s.root + "/ledger.manifest";

    // ---- the plan's own refusals: nothing on the drive is needed for these, and nothing is written by them.
    {
        Cfg c = base_cfg;
        c.tag = "RAW";
        refuse_plan(plan_text(c, mpath), "reserved delta slots", "a plan that names RAW, which is no delta at all");
    }
    {
        Cfg c = base_cfg;
        c.rank = 0;
        refuse_plan(plan_text(c, mpath), "names no rank", "a LOWRANK plan with no basis to carry");
    }
    {
        Cfg c = base_cfg;
        c.rank = cut128::DELTA_RANK_MAX + 1;
        refuse_plan(plan_text(c, mpath), "above 64", "a LOWRANK plan whose basis is the row written twice");
    }
    {
        Cfg c = base_cfg;
        c.rank = 4;
        c.elems = 2;
        refuse_plan(plan_text(c, mpath), "wider than its rows are long", "a basis wider than the rows it spans");
    }
    {
        Cfg c = base_cfg;
        c.plane = 3;
        refuse_plan(plan_text(c, mpath), "a plane belongs to a bitplane", "a LOWRANK plan that also names a plane");
    }
    {
        Cfg c = base_cfg;
        c.tag = "ACTIVE_CHAN_DELTA";
        refuse_plan(plan_text(c, mpath), "names a rank or a plane", "an ACTIVE_CHAN plan that names a rank");
    }
    {
        Cfg c = base_cfg;
        c.scale = "0.0625";
        refuse_plan(plan_text(c, mpath), "a coefficient is already a weight", "a LOWRANK plan that names a scale");
    }
    {
        Cfg c = base_cfg;
        c.tag = "ACTIVE_CHAN_DELTA";
        c.rank = 0;
        c.scale = "0.0625";
        refuse_plan(plan_text(c, mpath), "a masked float is already a weight",
                    "an ACTIVE_CHAN plan that names a scale");
    }
    {
        Cfg c = base_cfg;
        c.tag = "BITPLANE_SLICE";
        c.rank = 0;
        c.scale = "0.06250";
        refuse_plan(plan_text(c, mpath), "the only spelling that reads back",
                    "a slice whose quantum is spelled wider than the float it seals");
    }
    {
        Cfg c = base_cfg;
        c.tag = "BITPLANE_SLICE";
        c.rank = 0;
        c.scale = "0";
        refuse_plan(plan_text(c, mpath), "no planes", "a slice cut by a quantum of zero");
    }
    {
        Cfg c = base_cfg;
        c.tag = "BITPLANE_SLICE";
        c.rank = 0;
        c.scale = "-0.0625";
        refuse_plan(plan_text(c, mpath), "no planes", "a slice cut by a quantum below zero");
    }
    {
        Cfg c = base_cfg;
        c.tag = "BITPLANE_SLICE";
        c.rank = 0;
        c.plane = cut128::DELTA_PLANES;
        refuse_plan(plan_text(c, mpath), "planes 0 to 31", "a slice above the last plane an integer has");
    }
    {
        Cfg c = base_cfg;
        c.tag = "BITPLANE_SLICE";
        c.rank = 0;
        c.plane = -1;
        refuse_plan(plan_text(c, mpath), "plane below zero", "a slice below the first plane");
    }
    {
        Cfg c = base_cfg;
        c.base_count = rows + 1;
        refuse_plan(plan_text(c, mpath), "one delta row per base row", "a plan that mismatches the two row counts");
    }
    {
        Cfg c = base_cfg;
        c.base_first_row = 7;
        refuse_plan(plan_text(c, mpath), "a delta is cut row onto row", "a plan whose base starts elsewhere");
    }
    {
        Cfg c = base_cfg;
        c.first_row = c.base_first_row = cut128::DELTA_META_ROW_ID0 - 2;
        refuse_plan(plan_text(c, mpath), "are the meta rows every delta bank ends with",
                    "a base that runs into the band the meta rows live in");
    }
    {
        bool hit = false;
        const std::string head = plan_text(base_cfg, mpath);
        const std::string js = swap_once(head, "{\"model_id\":", "{\"strange\":0,\"model_id\":", hit);
        check(hit, "the plan text starts with its first key");
        refuse_plan(js, "which this format does not define", "a plan with a key nobody defined");
    }

    // ---- the diff's own refusals.  Each one gets past the plan and is turned away while the diff is being read.
    // The plan and the file have to disagree about how many rows there are, and a plan that simply names more rows
    // than its base has is turned away earlier, by the plan (bank_split.hpp:2083).  So the file is what comes up
    // short here: the same plan, one row fewer of bytes under it.
    {
        std::vector<float> short_diff(good.begin(), good.begin() + (std::size_t) (rows - 1) * kChans);
        check(write_diff(s.diff, short_diff, err), "a diff one row shorter than the plan names is written");
        refuse_encode(plan_text(base_cfg, mpath), s.nvme, "and the delta's rows reach",
                      "a diff shorter than the rows it names");
        check(write_diff(s.diff, good, err), "the workable diff is back");
    }
    {
        std::vector<float> bad = good;
        bad[3 * kChans + 5] = NAN;
        check(write_diff(s.diff, bad, err), "a diff with a NaN is written");
        refuse_encode(plan_text(base_cfg, mpath), s.nvme, "carries a value that is not a number",
                      "a difference that is not a number");
        check(write_diff(s.diff, good, err), "the workable diff is back");
    }
    {
        std::vector<float> big((std::size_t) rows * kChans, 3.0e9f);
        check(write_diff(s.diff, big, err), "a diff of values above the planes is written");
        Cfg c = base_cfg;
        c.tag = "BITPLANE_SLICE";
        c.rank = 0;
        refuse_encode(plan_text(c, mpath), s.nvme, "outside the 32 planes",
                      "a slice of a value the 32 planes cannot hold");
        check(write_diff(s.diff, good, err), "the workable diff is back");
    }
    {
        check(write_diff(s.diff, std::vector<float>((std::size_t) rows * kChans, 0.0f), err),
              "an all-zero diff is written for the active-channel case");
        Cfg c = base_cfg;
        c.tag = "ACTIVE_CHAN_DELTA";
        c.rank = 0;
        refuse_encode(plan_text(c, mpath), s.nvme, "is flat zero in every channel",
                      "an active-channel delta with nothing active");
        check(write_diff(s.diff, good, err), "the workable diff is back");
    }
    check(count_with_suffix(s.nvme, book::BANK_SUFFIX) == 0, "no refusal above wrote a bank");

    // ---- L5.  An in-flight leaf and a half-arrived set are refused before the file is opened, and they stay where
    // they are afterwards: a tool that tidies deletes somebody's download.
    {
        const std::string leaf = s.root + "/model.crdownload";
        const unsigned char one = 0;
        check(write_whole(leaf, &one, 1, err), "a downloader's leaf is laid down");
        check(publish("SPLIT128_DIFF", leaf), "and the diff knob points at it");
        refuse_encode(plan_text(base_cfg, mpath), s.nvme, "a leaf a downloader leaves behind",
                      "a diff that is still arriving");
        struct stat st;
        check(::stat(leaf.c_str(), &st) == 0, "the refusal left the in-flight leaf alone");
        check(publish("SPLIT128_DIFF", s.diff), "the diff knob is back on the real diff");
    }
    {
        const std::string leaf = s.root + "/m-00001-of-00003.gguf";
        const unsigned char one = 0;
        check(write_whole(leaf, &one, 1, err), "one shard of three is laid down");
        check(publish("SPLIT128_DIFF", leaf), "and the diff knob points at that shard");
        bool hit = false;
        const std::string js = swap_once(plan_text(base_cfg, mpath), "\"file_format\":\"safetensors\"",
                                        "\"file_format\":\"gguf\"", hit);
        check(hit, "the plan text names its diff format");
        refuse_encode(js, s.nvme, "shards of", "a shard whose set is not whole");
        std::string why, dig;
        cut128::DeltaShape sh;
        cut128::DeltaPlan pl;
        if (!pl.from_json(js, why)) {
            check(false, "the shard plan reads: " + why);
        } else {
            std::vector<cut128::Bank> none;
            check(!cut128::encode_delta(pl, s.nvme, none, dig, sh, why), "the half-arrived set is turned away again");
            want_err(why, "not as damage", "a shard refusal that promises nothing was deleted");
        }
        struct stat st;
        check(::stat(leaf.c_str(), &st) == 0, "and the shard is still sitting there");
        check(publish("SPLIT128_DIFF", s.diff), "the diff knob is back on the real diff");
    }
    check(count_with_suffix(s.nvme, book::BANK_SUFFIX) == 0, "L5 refused without cutting");
    close_shelf(s, before);
}

// ------------------------------------------------------------------ the record on its own
// A delta bank is read back by a lease that has never seen the encoder, so the record has to stand on its own: the
// index check (src/bank128.hpp:699) and the delta clause of it (src/bank128.hpp:824-845) are what decide whether a
// bank can be composed later.  Here the index is written by hand rather than cut, so the field under test is the
// record and nothing else.
static book::Idx delta_idx(const Shelf& s, unsigned char tag, const std::string& kind, const std::string& digest,
                           long long rank, long long plane, std::size_t mask_off) {
    book::Idx ix;
    ix.payload_class = (unsigned char) bankcls::DistillRw;
    ix.tag = tag;
    ix.family = "qwen";
    ix.model_id = "delta-record";
    ix.bank_index = 0;
    ix.tier_hint = "nvme";
    struct stat st;
    if (::stat(s.diff.c_str(), &st) == 0) {
        ix.source.size = (unsigned long long) st.st_size;
        ix.source.mtime = (long long) st.st_mtime;
    }
    ix.source.file_format = "safetensors";
    ix.source.path_knob = "${SPLIT128_DIFF}";
    ix.source.payload_off = 0;
    ix.source.payload_bytes = 16;
    ix.source.dtype = "f32";
    for (long long k = 0; k < 2; ++k) {
        book::Row r;
        r.row_id = k;
        r.off_in_bank = (std::size_t) k * 8;
        r.bytes = 8;
        r.dtype = "f32";
        r.quant = "f32";
        r.crc64 = book::crc64_xz("x", 1, (unsigned long long) k);
        ix.rows.push_back(r);
    }
    ix.delta.kind = kind;
    ix.delta.base_digest = digest;
    ix.delta.rank = rank;
    ix.delta.plane_index = plane;
    ix.delta.chan_mask_off = mask_off;
    return ix;
}

static void case_index_contract(const std::string& top) {
    const int before = fails;
    Shelf s;
    if (!open_shelf(top, "index-contract", s)) {
        check(false, "the record desk could be laid out");
        return;
    }
    std::string err, why;
    std::vector<unsigned char> raw;
    check(write_base(s.base, 8, raw, err), "the base is written");
    const float two[2 * kChans] = {1.5f, -2.5f};
    check(write_diff(s.diff, std::vector<float>(two, two + 2 * kChans), err), "a short diff is written");
    check(publish("SPLIT128_BASEIDX", s.base_idx), "the base's row table is published");

    // A row table named as a base has to be that bank's whole table, one unbroken run, cut as the base says.
    cut128::BaseRef b;
    base_flat_ref(b);
    b.idx_knob = "${SPLIT128_BASEIDX}";
    std::string dig;
    check(write_base_idx(s, 8, raw, "f32", false, false, err), "a whole base table is written: " + err);
    check(cut128::base_digest(b, dig, err), "and a base folded from it answers");

    book::Idx whole;
    check(book::load_idx(s.base_idx, whole, err), "the base table reads back");
    whole.rows.pop_back();
    whole.idx_crc64 = 0;
    check(book::write_idx(s.base_idx, whole, err), "a base table one row short is written: " + err);
    check(!cut128::base_digest(b, dig, err), "a base table missing its last row is refused as a base");
    want_err(err, "whole row table", "a base index that is not the whole table");

    check(write_base_idx(s, 8, raw, "f32", true, false, err), "a base table with a hole in the ids is written");
    check(!cut128::base_digest(b, dig, err), "and refused: a base has to be the run of rows it claims");
    want_err(err, "one unbroken run", "a base index with an id missing from the middle");

    check(write_base_idx(s, 8, raw, "f16", false, false, err), "a base table cut as another dtype is written");
    check(!cut128::base_digest(b, dig, err), "and refused: a difference learned on f32 does not add onto f16");
    want_err(err, "does not add onto another", "a base index whose dtype is not the base's dtype");

    // The delta clause of the index check.
    {
        book::Idx ix = delta_idx(s, book::TagLowrankDelta, "LOWRANK_DELTA", "", 2, 0, 0);
        check(!ix.check(why), "a LOWRANK bank with no base digest is refused");
        want_err(why, "not a hex digest", "a delta bank that cannot say what it adds onto");
    }
    {
        book::Idx ix = delta_idx(s, book::TagLowrankDelta, "BITPLANE_SLICE", kHex16, 2, 0, 0);
        check(!ix.check(why), "a delta bank whose record names another tag is refused");
        want_err(why, "not its own format_tag", "a delta bank wearing the wrong kind");
    }
    {
        book::Idx ix = delta_idx(s, book::TagLowrankDelta, "LOWRANK_DELTA", kHex16, 0, 0, 0);
        check(!ix.check(why), "a LOWRANK bank with no rank in it is refused");
        want_err(why, "records no rank", "a LOWRANK bank that cannot size its basis");
    }
    {
        book::Idx ix = delta_idx(s, book::TagBitplaneSlice, "BITPLANE_SLICE", kHex16, 0, -1, 0);
        check(!ix.check(why), "a slice with no plane in it is refused");
        want_err(why, "records no plane", "a bitplane slice that cannot say which plane it is");
    }
    {
        book::Idx ix = delta_idx(s, book::TagActiveChanDelta, "ACTIVE_CHAN_DELTA", kHex16, 0, 0, book::BANK_BYTES);
        check(!ix.check(why), "a mask that points outside the bank is refused");
        want_err(why, "mask sits outside the bank", "an ACTIVE_CHAN bank whose mask offset is past the file");
    }
    {
        book::Idx ix = delta_idx(s, book::TagRaw, "LOWRANK_DELTA", kHex16, 0, 0, 0);
        check(!ix.check(why), "a RAW bank carrying a delta record is refused");
        want_err(why, "still carries a delta record", "a RAW bank that would be read as a delta");
    }

    // Step 3b''s pair. Hand-written here rather than cut, because the point is what a reader does with a record
    // somebody typed: half a pair, a spelling the seal cannot follow, a quantum of zero and a unit that is not the
    // scale times the plane are each refused by name, and a whole pair is checked and round-trips.
    {
        book::Idx ix = delta_idx(s, book::TagBitplaneSlice, "BITPLANE_SLICE", kHex16, 0, 4, 0);
        ix.delta.scale = "0.0625";
        ix.delta.unit = book::j_float(0.0625f * 16.0f);
        check(ix.check(why), "a slice that carries its quantum and its unit is checkable: " + why);
        const std::string path = s.root + "/contract-scaled.idx";
        ix.idx_crc64 = 0;   // seal it here, so the number below is the one this record earned
        if (!book::write_idx(path, ix, err)) {
            check(false, "and written: " + err);
        } else {
            book::Idx back;
            const bool read = book::load_idx(path, back, err);
            check(read && back.delta.scale == ix.delta.scale && back.delta.unit == ix.delta.unit,
                  "and it reads back with both decimals: " + err);
            const std::string again = s.root + "/contract-scaled-again.idx";
            book::Idx twice;
            check(read && book::write_idx(again, back, err) && book::load_idx(again, twice, err) &&
                      twice.idx_crc64 == back.idx_crc64,
                  "and the seal follows the spelling: rewrite what was read and the crc is the same number");
        }
    }
    {
        book::Idx ix = delta_idx(s, book::TagBitplaneSlice, "BITPLANE_SLICE", kHex16, 0, 4, 0);
        ix.delta.scale = "0.0625";
        check(!ix.check(why), "a scale with no unit is refused rather than guessed at");
        want_err(why, "half a number", "a slice that carries only one of the two decimals");
    }
    {
        book::Idx ix = delta_idx(s, book::TagBitplaneSlice, "BITPLANE_SLICE", kHex16, 0, 4, 0);
        ix.delta.unit = "1";
        check(!ix.check(why), "a unit with no scale is refused too");
        want_err(why, "half a number", "a slice whose quantum went missing but whose unit stayed");
    }
    {
        book::Idx ix = delta_idx(s, book::TagBitplaneSlice, "BITPLANE_SLICE", kHex16, 0, 4, 0);
        ix.delta.scale = "0.06250";
        ix.delta.unit = "1";
        check(!ix.check(why), "a quantum spelled wider than the float is refused, not renormalized");
        want_err(why, "the only spelling that reads back", "a hand-edited quantum whose crc cannot follow it");
    }
    {
        book::Idx ix = delta_idx(s, book::TagBitplaneSlice, "BITPLANE_SLICE", kHex16, 0, 4, 0);
        ix.delta.scale = "nan";
        ix.delta.unit = "1";
        check(!ix.check(why), "a quantum that is not a number is refused");
        want_err(why, "not a finite number", "a slice whose quantum is not-a-number");
    }
    {
        book::Idx ix = delta_idx(s, book::TagBitplaneSlice, "BITPLANE_SLICE", kHex16, 0, 4, 0);
        ix.delta.scale = "0";
        ix.delta.unit = "0";
        check(!ix.check(why), "a quantum of zero is refused");
        want_err(why, "no planes at all", "a slice cut by nothing");
    }
    {
        book::Idx ix = delta_idx(s, book::TagBitplaneSlice, "BITPLANE_SLICE", kHex16, 0, 4, 0);
        ix.delta.scale = "0.0625";
        ix.delta.unit = "0";
        check(!ix.check(why), "a unit of zero is refused: a plane that adds nothing was never cut");
        want_err(why, "adds nothing", "a slice whose set bit is worth zero");
    }
    {
        book::Idx ix = delta_idx(s, book::TagBitplaneSlice, "BITPLANE_SLICE", kHex16, 0, 4, 0);
        ix.delta.scale = "0.0625";
        ix.delta.unit = "2";   // plane 4 at this quantum is 1, not 2: two readings of one number
        check(!ix.check(why), "a unit that is not the scale times its plane is refused");
        want_err(why, "is not its scale", "a hand-edited unit drifting from the quantum beside it");
    }
    {
        book::Idx ix = delta_idx(s, book::TagLowrankDelta, "LOWRANK_DELTA", kHex16, 3, 0, 0);
        ix.delta.scale = "0.0625";
        ix.delta.unit = "0.0625";
        check(!ix.check(why), "a scale beside a low-rank record is refused");
        want_err(why, "only a plane is cut out of an integer", "a quantum that belongs to no coefficient");
    }
    {
        book::Idx ix = delta_idx(s, book::TagRaw, "", kHex16, 0, 0, 0);
        ix.delta.scale = "0.0625";
        ix.delta.unit = "0.0625";
        check(!ix.check(why), "a RAW bank carrying only the two decimals is refused as a delta");
        want_err(why, "still carries a delta record", "two decimals nobody asked for on a whole row");
    }

    // And the round trip: what was written is what a reader composes against, for each of the three tags.
    struct Want {
        unsigned char tag;
        const char* kind;
        long long rank, plane;
        std::size_t mask_off;
    };
    const Want wants[] = {
        { book::TagLowrankDelta, "LOWRANK_DELTA", 3, 0, 0 },
        { book::TagActiveChanDelta, "ACTIVE_CHAN_DELTA", 0, 0, 640 },
        { book::TagBitplaneSlice, "BITPLANE_SLICE", 0, 17, 0 },
    };
    for (std::size_t k = 0; k < sizeof(wants) / sizeof(wants[0]); ++k) {
        book::Idx ix = delta_idx(s, wants[k].tag, wants[k].kind, kHex16, wants[k].rank, wants[k].plane,
                                 wants[k].mask_off);
        check(ix.check(why), std::string("a whole ") + wants[k].kind + " record is checkable: " + why);
        const std::string path = s.root + "/contract-" + std::to_string(k) + ".idx";
        check(book::write_idx(path, ix, err), std::string("a ") + wants[k].kind + " record is written: " + err);
        book::Idx back;
        if (!book::load_idx(path, back, err)) {
            check(false, "and reads back: " + err);
            continue;
        }
        check(back.tag == wants[k].tag, "still the same tag");
        check(back.delta.kind == std::string(wants[k].kind), "still the same kind");
        check(back.delta.base_digest == std::string(kHex16), "still the same base");
        check(back.delta.rank == wants[k].rank, "still the same rank");
        check(back.delta.plane_index == wants[k].plane, "still the same plane");
        check(back.delta.chan_mask_off == wants[k].mask_off, "still the same mask offset");
        check(back.rows.size() == 2 && back.rows[1].row_id == 1, "still the same two rows");
        check(back.crc_ok(), "and sealed");
    }
    check(count_with_suffix(s.nvme, book::BANK_SUFFIX) == 0, "a record test writes no banks");
    close_shelf(s, before);
}

// ------------------------------------------------------------------ the row put back
//
// 2a cut a delta; 2b has to add it back.  The math lives in src/delta_decode.hpp, and this is where it is answered
// against the diff it started from rather than against itself: a composer checked only against its own arithmetic is
// a composer that can be wrong all the way through and say so confidently.
//
// Two codecs answer here.  Floats that are their own format keep the addition in view.  A signed byte per value is a
// format a seat holds that the base does not, which is the only way to show the decoder quantizes on the way out
// instead of handing back the sum it made.  The engine hands ggml's reader and writer into the same two slots
// (engine.cu's nat_codec_to_float / nat_codec_from_float); the header never learns the difference.
static bool codec_f32_to_float(const void*, const char* dtype, const unsigned char* row, std::size_t values,
                               float* out) {
    if (!dtype || std::strcmp(dtype, "f32") != 0) return false;
    std::memcpy(out, row, values * 4u);
    return true;
}
static bool codec_f32_from_float(const void*, const char* dtype, const float* row, std::size_t values,
                                 unsigned char* dst) {
    if (!dtype || std::strcmp(dtype, "f32") != 0) return false;
    std::memcpy(dst, row, values * 4u);
    return true;
}
static bool codec_i8_to_float(const void*, const char* dtype, const unsigned char* row, std::size_t values,
                              float* out) {
    if (!dtype || std::strcmp(dtype, "toy_i8") != 0) return false;
    for (std::size_t k = 0; k < values; ++k) out[k] = (float) ((signed char) row[k]);
    return true;
}
static bool codec_i8_from_float(const void*, const char* dtype, const float* row, std::size_t values,
                                unsigned char* dst) {
    if (!dtype || std::strcmp(dtype, "toy_i8") != 0) return false;
    for (std::size_t k = 0; k < values; ++k) {
        double v = std::nearbyint((double) row[k]);
        if (v > 127.0) v = 127.0;
        if (v < -128.0) v = -128.0;
        dst[k] = (unsigned char) ((signed char) (long long) v);
    }
    return true;
}
static dec::Codec f32_codec() {
    dec::Codec c;
    c.to_float = codec_f32_to_float;
    c.from_float = codec_f32_from_float;
    return c;
}
// One seat is two matrices in two formats, so the codec a real caller hands over answers on the name it is asked for
// and refuses every other name.  engine.cu does exactly this over ggml's type names (its nat_codec_to_float /
// nat_codec_from_float); the desk does it over these two, so a row of two formats is asked of one codec -- which is
// what the decoder actually gets, and what would otherwise quietly refuse the first half of every seat.
static bool codec_two_to_float(const void* ctx, const char* dtype, const unsigned char* row, std::size_t values,
                               float* out) {
    if (dtype && std::strcmp(dtype, "f32") == 0) return codec_f32_to_float(ctx, dtype, row, values, out);
    if (dtype && std::strcmp(dtype, "toy_i8") == 0) return codec_i8_to_float(ctx, dtype, row, values, out);
    return false;
}
static bool codec_two_from_float(const void* ctx, const char* dtype, const float* row, std::size_t values,
                                 unsigned char* dst) {
    if (dtype && std::strcmp(dtype, "f32") == 0) return codec_f32_from_float(ctx, dtype, row, values, dst);
    if (dtype && std::strcmp(dtype, "toy_i8") == 0) return codec_i8_from_float(ctx, dtype, row, values, dst);
    return false;
}
static dec::Codec two_format_codec() {
    dec::Codec c;
    c.to_float = codec_two_to_float;
    c.from_float = codec_two_from_float;
    return c;
}

// A seat is two matrices in two formats, and a delta that pretends otherwise seats one half of them wrong.  The desk
// uses one segment where the arithmetic is the subject and two where the layout is.
static dec::Seg seg_of(std::size_t off, std::size_t values, std::size_t bytes, const char* dtype) {
    dec::Seg s;
    s.off = off;
    s.values = values;
    s.bytes = bytes;
    s.dtype = dtype;
    return s;
}

// A delta bank's record made in memory, for the questions decode_row answers out of an index alone: which tag it is,
// what rank it carries, which plane it cut.  The row table and the seal are nobody's business in those cases.
static book::Idx handcut(const char* kind, int rank, long long plane) {
    book::Idx ix;
    ix.payload_class = (unsigned char) bankcls::DistillRw;
    ix.tag = book::tag_from_name(kind);
    ix.family = "qwen";
    ix.model_id = "handcut";
    ix.bank_index = 0;
    ix.tier_hint = "nvme";
    ix.delta.kind = kind;
    ix.delta.base_digest = kHex16;
    ix.delta.rank = rank;
    ix.delta.plane_index = plane;
    return ix;
}

// A base of real numbers.  A digest is content with any pattern, but a decoder reads the base in the row's own
// format and adds itself onto it, and "not a number plus one" comes back as a refusal rather than a weight.
static bool write_base_rows(const std::string& path, long long rows, std::vector<unsigned char>& bytes,
                            std::vector<float>& values, std::string& err) {
    values.assign((std::size_t) rows * kChans, 0.0f);
    for (std::size_t k = 0; k < values.size(); ++k) values[k] = (float) ((long long) (k % 251) - 125) / 16.0f;
    bytes.assign(values.size() * 4u, 0);
    std::memcpy(bytes.data(), values.data(), bytes.size());
    return write_whole(path, bytes.data(), bytes.size(), err);
}

// How many bytes of a decoded row stopped being the base's.  A delta that added nothing and a delta that was ignored
// answer the same way here, which is why every case that means to add something also says this is not zero.
static std::size_t bytes_moved(const unsigned char* base, const unsigned char* got, std::size_t n) {
    std::size_t moved = 0;
    for (std::size_t k = 0; k < n; ++k)
        if (base[k] != got[k]) ++moved;
    return moved;
}

// LOWRANK_DELTA, rebuilt.  The bank the encoder wrote, opened by bank128's own reader, its basis reached through the
// one door allowed to touch it, and eight rows put back one at a time.  The comparison is the whole seat -- base plus
// diff -- because that is what a card is handed, and the fit's error is measured against the answer rather than
// against the coefficient that produced it.
static void case_decode_lowrank(const std::string& top) {
    const int before = fails;
    Shelf s;
    if (!open_shelf(top, "decode-lowrank", s)) {
        check(false, "the lowrank decode desk could be laid out");
        return;
    }
    std::string err;
    const long long rows = 8;
    std::vector<float> d0(kChans), d1(kChans), diff((std::size_t) rows * kChans, 0.0f);
    for (std::size_t ch = 0; ch < kChans; ++ch) {
        d0[ch] = (float) ((ch % 7) + 1) / 8.0f * ((ch & 1) ? -1.0f : 1.0f);
        d1[ch] = (float) ((ch % 5) + 1) / 16.0f * ((ch & 2) ? -1.0f : 1.0f);
    }
    for (long long r = 0; r < rows; ++r) {
        const double a0 = (double) (r + 1) * 0.5, a1 = (double) (rows - r) * 0.25;
        for (std::size_t ch = 0; ch < kChans; ++ch)
            diff[(std::size_t) r * kChans + ch] = (float) (a0 * (double) d0[ch] + a1 * (double) d1[ch]);
    }
    std::vector<unsigned char> raw;
    std::vector<float> bval;
    check(write_base_rows(s.base, rows, raw, bval, err), "a base of real numbers is written");
    // The base arrives through its own row table here, because that is the road an engine can walk: a graduation
    // names a bank, not a byte range of somebody's file.
    check(write_base_idx(s, rows, raw, "f32", false, false, err), "and the base keeps a row table");
    check(write_diff(s.diff, diff, err), "a rank-2 diff is written");
    Cfg c;
    c.model_id = "delta-decode";
    c.prefix = "delta-decode";
    c.rank = 2;
    c.use_base_idx = true;
    c.count = c.base_count = rows;
    Made m;
    const bool ok = cut_and_check(plan_text(c, s.root + "/ledger.manifest"), s.nvme, m, err);
    check(ok, "a rank-2 delta is cut for a decoder to read: " + err);
    if (ok) {
        book::Reader rd;
        if (!rd.open(m.banks[0].path, err)) check(false, "the delta bank opens for decoding: " + err);
        std::vector<unsigned char> refused;
        check(!rd.read_row(m.banks[0].idx.rows[0].row_id, refused, err) &&
              err.find("LOWRANK_DELTA") != std::string::npos,
              "and the whole-rows door still refuses a coordinate vector: " + err);
        dec::Meta meta;
        if (!dec::load_meta(rd, meta, err)) check(false, "the bank's own basis reads in: " + err);
        check(meta.present && meta.bytes.size() == m.shape.meta_bytes,
              "the basis row is the width the encoder recorded");
        dec::Seg segs[1] = {seg_of(0, kChans, kBaseRowBytes, "f32")};
        const dec::Codec codec = f32_codec();
        std::vector<float> got_all(diff.size(), 0.0f), want_all(diff.size(), 0.0f);
        bool every = true;
        for (long long r = 0; r < rows && every; ++r) {
            std::vector<unsigned char> drow, dst, again;
            if (!rd.read_row_raw(m.banks[0].idx.rows[(std::size_t) r].row_id, drow, err)) {
                check(false, "a coordinate row reads through the raw door: " + err);
                every = false;
                break;
            }
            check(drow.size() == m.shape.row_bytes, "and is the width the index recorded");
            const unsigned char* brow = raw.data() + (std::size_t) r * kBaseRowBytes;
            dst.assign(kBaseRowBytes, 0);
            if (!dec::decode_row(rd.index(), meta, drow.data(), drow.size(), brow, kBaseRowBytes, segs, 1, codec,
                                 dst.data(), dst.size(), err)) {
                check(false, "row " + std::to_string(r) + " rebuilds: " + err);
                every = false;
                break;
            }
            // The same row a second time answers byte for byte: what a seat is written from has to be reproducible,
            // and a restart that lands on different weights is the kind of nondeterminism a graph cannot be
            // rebuilt around.
            again.assign(kBaseRowBytes, 0);
            if (!dec::decode_row(rd.index(), meta, drow.data(), drow.size(), brow, kBaseRowBytes, segs, 1, codec,
                                 again.data(), again.size(), err)) {
                check(false, "row " + std::to_string(r) + " rebuilds twice: " + err);
                every = false;
                break;
            }
            check(std::memcmp(dst.data(), again.data(), kBaseRowBytes) == 0,
                  "and the same row twice lands on the same bytes");
            check(bytes_moved(brow, dst.data(), kBaseRowBytes) > 0,
                  "row " + std::to_string(r) + " is not the base it started from");
            const float* gotf = (const float*) dst.data();
            for (std::size_t ch = 0; ch < kChans; ++ch) {
                got_all[(std::size_t) r * kChans + ch] = gotf[ch];
                want_all[(std::size_t) r * kChans + ch] =
                    (float) ((double) bval[(std::size_t) r * kChans + ch] +
                             (double) diff[(std::size_t) r * kChans + ch]);
            }
        }
        if (every) {
            double rmse = 0.0, cosine = 0.0;
            compare_rows(want_all, got_all, rmse, cosine);
            check(rmse <= 1e-3, "eight seats rebuild within 1e-3 of base + diff (rmse " + std::to_string(rmse) + ")");
            check(cosine >= 0.9999, "and point the same way as it (cos " + std::to_string(cosine) + ")");
            std::printf("decoded lowrank: rmse=%.8f cos=%.8f\n", rmse, cosine);
        }
        // The digest a delta carries is only useful if the engine can fold the same one out of the base it is handed,
        // with no plan in front of it.  The encoder folded the base's row table; this is that fold again.
        book::Idx bix;
        std::string hex;
        if (!book::load_idx(s.base_idx, bix, err)) {
            check(false, "the base's row table reads back for a digest: " + err);
        } else if (!dec::base_digest_of_index(bix, "${SPLIT128_BASE}", hex, err)) {
            check(false, "and folds the way an engine folds it: " + err);
        } else {
            check(hex == m.digest, "one base folds to one digest, by either road (" + hex + " and " + m.digest + ")");
        }
        // And a delta is not a base.  The ledger has one base field, no chain, and no test for a chain either.
        check(!dec::base_digest_of_index(m.banks[0].idx, "${SPLIT128_DIFF}", hex, err) &&
              err.find("cannot add itself onto a delta") != std::string::npos,
              "a delta refused as a base says that it is: " + err);
    }
    close_shelf(s, before);
}

// ACTIVE_CHAN_DELTA, rebuilt.  The mask the encoder read out of the diff is the only thing that says which channel a
// number belongs to, so this is where the decoder is asked to place them: the masked channels come back base + diff
// bit for bit, and the channels the delta never carried are still the base's own bytes.  Placement, no arithmetic --
// a decoder that rounds here has quantized when it was only asked to move bytes.
static void case_decode_active(const std::string& top) {
    const int before = fails;
    Shelf s;
    if (!open_shelf(top, "decode-active", s)) {
        check(false, "the active-channel decode desk could be laid out");
        return;
    }
    std::string err;
    const long long rows = 6;
    std::vector<float> diff((std::size_t) rows * kChans, 0.0f);
    for (long long r = 0; r < rows; ++r) {
        for (std::size_t ch = 0; ch < kChans; ++ch)
            if (ch % 4 == 1) diff[(std::size_t) r * kChans + ch] = (float) ((long long) ch - 30) / 8.0f;
        if (r == rows - 1) diff[(std::size_t) r * kChans + (kChans - 1)] = -1.25f;
    }
    std::vector<bool> ever(kChans, false);
    for (std::size_t ch = 0; ch < kChans; ++ch)
        for (long long r = 0; r < rows; ++r)
            if (diff[(std::size_t) r * kChans + ch] != 0.0f) ever[ch] = true;
    std::vector<unsigned char> raw;
    std::vector<float> bval;
    check(write_base_rows(s.base, rows, raw, bval, err), "a base of real numbers is written");
    check(write_base_idx(s, rows, raw, "f32", false, false, err), "and the base keeps a row table");
    check(write_diff(s.diff, diff, err), "a sparse diff is written");
    Cfg c;
    c.model_id = "delta-decode-chan";
    c.prefix = "delta-decode-chan";
    c.tag = "ACTIVE_CHAN_DELTA";
    c.rank = 0;
    c.use_base_idx = true;
    c.count = c.base_count = rows;
    Made m;
    const bool ok = cut_and_check(plan_text(c, s.root + "/ledger.manifest"), s.nvme, m, err);
    check(ok, "an active-channel delta is cut for a decoder: " + err);
    if (ok) {
        check(m.shape.active == 17 && m.shape.meta_bytes == (kChans + 7) / 8,
              "seventeen carried channels is one mask byte per eight of them");
        book::Reader rd;
        if (!rd.open(m.banks[0].path, err)) check(false, "the delta bank opens for decoding: " + err);
        dec::Meta meta;
        if (!dec::load_meta(rd, meta, err)) check(false, "the bank's own mask reads in: " + err);
        check(meta.present && meta.bytes == m.shape.mask, "and it is the mask the encoder recorded");
        dec::Seg segs[1] = {seg_of(0, kChans, kBaseRowBytes, "f32")};
        const dec::Codec codec = f32_codec();
        bool every = true;
        for (long long r = 0; r < rows && every; ++r) {
            std::vector<unsigned char> drow, dst;
            if (!rd.read_row_raw(m.banks[0].idx.rows[(std::size_t) r].row_id, drow, err)) {
                check(false, "a masked row reads through the raw door: " + err);
                every = false;
                break;
            }
            const unsigned char* brow = raw.data() + (std::size_t) r * kBaseRowBytes;
            dst.assign(kBaseRowBytes, 0);
            if (!dec::decode_row(rd.index(), meta, drow.data(), drow.size(), brow, kBaseRowBytes, segs, 1, codec,
                                 dst.data(), dst.size(), err)) {
                check(false, "row " + std::to_string(r) + " rebuilds: " + err);
                every = false;
                break;
            }
            std::vector<unsigned char> wantrow(kBaseRowBytes, 0);
            float* wf = (float*) wantrow.data();
            for (std::size_t ch = 0; ch < kChans; ++ch) {
                const std::size_t at = (std::size_t) r * kChans + ch;
                wf[ch] = ever[ch] ? (float) ((double) bval[at] + (double) diff[at]) : bval[at];
            }
            check(std::memcmp(dst.data(), wantrow.data(), kBaseRowBytes) == 0,
                  "row " + std::to_string(r) + " comes back bit for bit, carried and skipped alike");
            // A channel the diff never filled is not carried at all, so its bytes have to be the base's still.  A
            // decoder that rewrote all 64 of them paid for a whole row and bought seventeen numbers.
            bool held = true;
            for (std::size_t ch = 0; ch < kChans; ++ch) {
                if (ever[ch]) continue;
                if (std::memcmp(dst.data() + ch * 4u, brow + ch * 4u, 4u) != 0) held = false;
            }
            check(held, "and the channels this row's delta skipped are still the base's");
            check(bytes_moved(brow, dst.data(), kBaseRowBytes) > 0,
                  "and the row is not the base it started from");
        }
    }
    close_shelf(s, before);
}

// BITPLANE_SLICE, rebuilt.  One plane is one bit per channel, so the only honest question is the whole set: the 32
// slices of the same rows, folded back one channel at a time, have to answer with the integer they were cut from.
// The base here is zeros, which does two things at once -- the fold becomes an exact sum, and a plane whose bits are
// all zero takes the short path that hands the base back, the same answer arrived at differently.  The two edges of
// a signed integer are named on purpose: -2^31 lives only in plane 31, and 2^30 only in plane 30.
static void case_decode_bitplanes(const std::string& top) {
    const int before = fails;
    Shelf s;
    if (!open_shelf(top, "decode-bitplanes", s)) {
        check(false, "the bitplane decode desk could be laid out");
        return;
    }
    std::string err;
    const long long rows = 2;
    std::vector<long long> want((std::size_t) rows * kChans, 0);
    std::vector<float> diff((std::size_t) rows * kChans, 0.0f);
    for (std::size_t k = 0; k < want.size(); ++k) {
        long long v = (long long) (rnd() % 4096ull) - 2048;
        if (k == 0)
            v = -2147483648ll;
        else if (k == 1)
            v = 1073741824ll;
        want[k] = v;
        diff[k] = (float) v;
    }
    std::vector<unsigned char> raw((std::size_t) rows * kBaseRowBytes, 0);
    check(write_whole(s.base, raw.data(), raw.size(), err), "a base of zeros is written");
    check(write_base_idx(s, rows, raw, "f32", false, false, err), "and it keeps a row table");
    check(write_diff(s.diff, diff, err), "an integer diff is written");
    std::vector<Made> planes;
    bool all_ok = true;
    for (int p = 0; p < cut128::DELTA_PLANES; ++p) {
        Cfg c;
        c.model_id = "delta-decode-planes";
        c.prefix = "delta-decode-planes";
        c.tag = "BITPLANE_SLICE";
        c.klass = "TEACHER_RO";
        c.plane = p;
        c.first_bank = p;
        c.count = c.base_count = rows;
        Made m;
        std::string leaf = "/ledger-plane-";
        leaf += std::string(3 - (int) std::to_string(p).size(), '0');
        leaf += std::to_string(p) + ".manifest";
        if (!cut_and_check(plan_text(c, s.root + leaf), s.nvme, m, err)) {
            check(false, "plane " + std::to_string(p) + " is cut for a decoder: " + err);
            all_ok = false;
            break;
        }
        planes.push_back(std::move(m));
    }
    if (all_ok && planes.size() == (std::size_t) cut128::DELTA_PLANES) {
        dec::Seg segs[1] = {seg_of(0, kChans, kBaseRowBytes, "f32")};
        const dec::Codec codec = f32_codec();
        for (long long r = 0; r < rows; ++r) {
            std::vector<double> acc(kChans, 0.0);
            bool every = true;
            for (std::size_t p = 0; p < planes.size() && every; ++p) {
                book::Reader rd;
                if (!rd.open(planes[p].banks[0].path, err)) {
                    check(false, "plane " + std::to_string(p) + " opens for decoding: " + err);
                    every = false;
                    break;
                }
                dec::Meta meta;
                if (!dec::load_meta(rd, meta, err)) {
                    check(false, "and asks for no meta row of its own: " + err);
                    every = false;
                    break;
                }
                check(!meta.present, "plane " + std::to_string(p) + " arrives with no basis and needs none");
                std::vector<unsigned char> drow, dst;
                if (!rd.read_row_raw(planes[p].banks[0].idx.rows[(std::size_t) r].row_id, drow, err)) {
                    check(false, "a plane's row reads through the raw door: " + err);
                    every = false;
                    break;
                }
                const unsigned char* brow = raw.data() + (std::size_t) r * kBaseRowBytes;
                dst.assign(kBaseRowBytes, 0);
                if (!dec::decode_row(rd.index(), meta, drow.data(), drow.size(), brow, kBaseRowBytes, segs, 1, codec,
                                     dst.data(), dst.size(), err)) {
                    check(false, "plane " + std::to_string(p) + " rebuilds row " + std::to_string(r) + ": " + err);
                    every = false;
                    break;
                }
                const double unit = (p == 31u) ? -2147483648.0 : (double) (1u << (unsigned int) p);
                const float* gf = (const float*) dst.data();
                bool none = true, exact = true;
                for (std::size_t k = 0; k < (kChans + 7) / 8; ++k)
                    if (drow[k]) none = false;
                for (std::size_t ch = 0; ch < kChans; ++ch) {
                    const unsigned int bits = (unsigned int) want[(std::size_t) r * kChans + ch];
                    const double one = ((bits >> (unsigned int) p) & 1u) ? unit : 0.0;
                    if ((double) gf[ch] != one) exact = false;
                    acc[ch] += (double) gf[ch];
                }
                check(exact, "plane " + std::to_string(p) + " answers its own bit in every channel of row " +
                                 std::to_string(r));
                if (none)
                    check(std::memcmp(dst.data(), brow, kBaseRowBytes) == 0,
                          "a plane that set no bit hands the base straight back");
            }
            if (!every) break;
            bool exact = true;
            for (std::size_t ch = 0; ch < kChans; ++ch)
                if (acc[ch] != (double) want[(std::size_t) r * kChans + ch]) exact = false;
            check(exact, "all 32 planes fold back into row " + std::to_string(r) + " exactly, sign included");
        }
    }
    close_shelf(s, before);
}

// ------------------------------------------------------------------ one plane, at a mother ship's width
// 64 channels proves the arithmetic and nothing else.  The plane a real card seats is 4,915,200 bits wide, and a
// slice that picks its byte with a counter too narrow goes wrong somewhere above 65,535 channels -- quietly, in the
// middle of a row nobody looks at.  Channel 1642592 is checked here by name because it is the channel a real
// graduation named when a stage was read at the wrong width, and the first and last channel of the row are checked
// beside it: a bitplane is only right if the byte at the far end of a 4.9M-channel row lands as surely as the byte
// at the near end.  One row, all 32 planes, folded twice -- through the pack reader, and through the decoder that
// writes the seat.  The second fold is the pass that once answered "a value no seat can hold".
static void case_bitplanes_real_width(const std::string& top) {
    const int before = fails;
    Shelf s;
    if (!open_shelf(top, "decode-bitplanes-wide", s)) {
        check(false, "the wide bitplane desk could be laid out");
        return;
    }
    std::string err;
    const std::size_t chans = 4915200;      // the mother ship's whole FF row, as its experts were cut
    const std::size_t wide = chans * 4u;    // ... and as the f32 rows a base is cut at
    const std::size_t hard_chan = 1642592;  // the channel the real refusal named
    std::vector<long long> want(chans, 0);
    std::vector<float> diff(chans, 0.0f);
    for (std::size_t ch = 0; ch < chans; ++ch) {
        long long v = (long long) (rnd() % 4096ull) - 2048;
        if (ch == hard_chan)
            v = -2147483648ll;
        else if (ch + 1 == chans)
            v = 1073741824ll;
        want[ch] = v;
        diff[ch] = (float) v;
    }
    std::vector<unsigned char> raw(wide, 0);
    check(write_whole(s.base, raw.data(), raw.size(), err), "a wide base of zeros is written: " + err);
    check(write_diff(s.diff, diff, err), "and a wide integer diff beside it: " + err);
    std::vector<Made> planes;
    bool all_ok = true;
    for (int p = 0; p < cut128::DELTA_PLANES; ++p) {
        Cfg c;
        c.model_id = "delta-wide-planes";
        c.prefix = "delta-wide-planes";
        c.tag = "BITPLANE_SLICE";
        c.klass = "TEACHER_RO";
        c.plane = p;
        c.first_bank = p;
        c.count = c.base_count = 1;
        c.elems = chans;
        c.base_row_bytes = wide;
        Made m;
        std::string leaf = "/ledger-wide-plane-";
        leaf += std::string(3 - (int) std::to_string(p).size(), '0');
        leaf += std::to_string(p) + ".manifest";
        if (!cut_and_check(plan_text(c, s.root + leaf), s.nvme, m, err)) {
            check(false, "the wide plane " + std::to_string(p) + " is cut: " + err);
            all_ok = false;
            break;
        }
        planes.push_back(std::move(m));
    }
    const std::size_t plane_row = cut128::delta_round8((chans + 7u) / 8u);
    check(plane_row == 614400, "one bit over 4,915,200 channels is 614400 bytes, pad included");
    if (all_ok && planes.size() == (std::size_t) cut128::DELTA_PLANES) {
        for (std::size_t p = 0; p < planes.size(); ++p) {
            const Made& m = planes[p];
            check(m.shape.chans == chans, "plane " + std::to_string(p) + " knows the model's channel count");
            check(m.shape.row_bytes == plane_row, "and cuts its slice at that width, not a truncated one");
            check(m.shape.meta_bytes == 0 && m.banks.size() == 1 && m.banks[0].idx.rows.size() == 1,
                  "one wide row, one bank, and no basis row of its own");
            check(m.digest == planes[0].digest, "every plane of the wide base folds one digest");
        }
        // The bits as the pack reader hands them over, one plane at a time.
        std::vector<unsigned int> acc(chans, 0);
        for (std::size_t p = 0; p < planes.size() && all_ok; ++p) {
            std::vector<unsigned char> rb;
            if (!row_bytes_of(planes[p].banks[0], planes[p].banks[0].idx.rows[0], rb, err)) {
                check(false, "the wide plane " + std::to_string(p) + " reads back: " + err);
                all_ok = false;
                break;
            }
            check(rb.size() == plane_row, "at the width its own row table recorded");
            cut128::bitplane_apply_row(rb.data(), (int) p, chans, acc.data());
        }
        if (all_ok) {
            std::size_t bad = chans;
            for (std::size_t ch = 0; ch < chans; ++ch) {
                long long v = (long long) acc[ch];
                if (v >= 2147483648ll)
                    v -= 4294967296ll;
                if (v != want[ch]) {
                    bad = ch;
                    break;
                }
            }
            if (bad != chans)
                std::printf("  the wide fold stops at channel %zu: byte %zu bit %zu of a slice\n", bad, bad / 8u,
                            bad % 8u);
            check(bad == chans, "all 32 wide planes fold back into every channel of the row, negatives included");
            check(acc[hard_chan] == (unsigned int) (long long) want[hard_chan],
                  "channel 1642592 comes back as the int32 minimum it was cut from");
            check(acc[0] == (unsigned int) (long long) want[0], "and so does the first channel of the row");
            check(acc[chans - 1] == (unsigned int) (long long) want[chans - 1],
                  "and the last, where a slice cut at a narrower width stops answering");
        }
        // The same 32 planes again through the decoder that writes the seat: base plus one plane, one segment, at the
        // width the seat is.  A width that answers the pack reader but not this one is a graduation that never lands.
        if (all_ok) {
            dec::Seg segs[1] = {seg_of(0, chans, wide, "f32")};
            const dec::Codec codec = f32_codec();
            std::vector<double> total(chans, 0.0);
            for (std::size_t p = 0; p < planes.size(); ++p) {
                book::Reader rd;
                if (!rd.open(planes[p].banks[0].path, err)) {
                    check(false, "the wide plane " + std::to_string(p) + " opens for a decoder: " + err);
                    all_ok = false;
                    break;
                }
                dec::Meta meta;
                check(dec::load_meta(rd, meta, err) && !meta.present,
                      "a wide slice asks for no basis, and arrives with none: " + err);
                std::vector<unsigned char> drow, dst;
                if (!rd.read_row_raw(planes[p].banks[0].idx.rows[0].row_id, drow, err)) {
                    check(false, "and hands its own row over raw: " + err);
                    all_ok = false;
                    break;
                }
                check(drow.size() == plane_row, "the row a decoder sees is the slice, pad and all");
                dst.assign(wide, 0);
                if (!dec::decode_row(rd.index(), meta, drow.data(), drow.size(), raw.data(), wide, segs, 1, codec,
                                     dst.data(), dst.size(), err)) {
                    check(false, "wide plane " + std::to_string(p) + " rebuilds the row: " + err);
                    all_ok = false;
                    break;
                }
                const float* gf = (const float*) dst.data();
                for (std::size_t ch = 0; ch < chans; ++ch) total[ch] += (double) gf[ch];
            }
            if (all_ok) {
                std::size_t bad = chans;
                for (std::size_t ch = 0; ch < chans; ++ch) {
                    if (total[ch] != (double) want[ch]) {
                        bad = ch;
                        break;
                    }
                }
                check(bad == chans, "and the seat folds to the same 4,915,200 numbers, sign included");
                check(total[hard_chan] == -2147483648.0,
                      "channel 1642592 seats a whole weight, not a value no seat can hold");
                check(total[chans - 1] == 1073741824.0, "and the last channel seats its own bit");
            }
        }
    }
    close_shelf(s, before);
}

// A difference of nothing.  2a proved the encoder cuts one; this proves the decoder answers it exactly rather than
// "close enough after a round trip".  The whole economy of a delta rests here: an asset that changed nothing has to
// seat the weights it started from, byte for byte, and not a sum that happens to be near them.
static void case_decode_zero(const std::string& top) {
    const int before = fails;
    Shelf s;
    if (!open_shelf(top, "decode-zero", s)) {
        check(false, "the zero-difference decode desk could be laid out");
        return;
    }
    std::string err;
    const long long rows = 4;
    std::vector<float> diff((std::size_t) rows * kChans, 0.0f);
    std::vector<unsigned char> raw;
    std::vector<float> bval;
    check(write_base_rows(s.base, rows, raw, bval, err), "a base of real numbers is written");
    check(write_base_idx(s, rows, raw, "f32", false, false, err), "and the base keeps a row table");
    check(write_diff(s.diff, diff, err), "a difference with nothing in it is written");
    Cfg c;
    c.model_id = "delta-decode-zero";
    c.prefix = "delta-decode-zero";
    c.rank = 2;
    c.use_base_idx = true;
    c.count = c.base_count = rows;
    Made m;
    const bool ok = cut_and_check(plan_text(c, s.root + "/ledger.manifest"), s.nvme, m, err);
    check(ok, "a zero low-rank delta is cut: " + err);
    if (ok) {
        book::Reader rd;
        if (!rd.open(m.banks[0].path, err)) check(false, "the zero delta bank opens for decoding: " + err);
        dec::Meta meta;
        if (!dec::load_meta(rd, meta, err)) check(false, "and its basis reads in: " + err);
        dec::Seg segs[1] = {seg_of(0, kChans, kBaseRowBytes, "f32")};
        const dec::Codec codec = f32_codec();
        bool every = true;
        for (long long r = 0; r < rows && every; ++r) {
            std::vector<unsigned char> drow, dst;
            if (!rd.read_row_raw(m.banks[0].idx.rows[(std::size_t) r].row_id, drow, err)) {
                check(false, "a zero coordinate row reads through the raw door: " + err);
                every = false;
                break;
            }
            const unsigned char* brow = raw.data() + (std::size_t) r * kBaseRowBytes;
            dst.assign(kBaseRowBytes, 0);
            if (!dec::decode_row(rd.index(), meta, drow.data(), drow.size(), brow, kBaseRowBytes, segs, 1, codec,
                                 dst.data(), dst.size(), err)) {
                check(false, "a zero difference rebuilds row " + std::to_string(r) + ": " + err);
                every = false;
                break;
            }
            check(std::memcmp(dst.data(), brow, kBaseRowBytes) == 0,
                  "row " + std::to_string(r) + " of a nothing delta is its base, byte for byte");
            check(bytes_moved(brow, dst.data(), kBaseRowBytes) == 0, "and not one channel of it moved");
        }
    }
    // An active-channel difference of nothing is the one case the encoder refuses outright: the mask would carry no
    // channel, and a bank of nothing with a mask of nothing is a lease nobody can rebuild.  That refusal lives with
    // the other encoder refusals (case_refusals); what matters here is that the two tags answer differently.
    close_shelf(s, before);
}

// Two formats in one row.  A card's seat of one expert is its gate|up half and its down half, in two quantizations
// side by side, and a delta that decoded the row as one blob would seat one of them in the other's format.  Here the
// first half is floats, which survive exactly, and the second is a signed byte, which cannot: the answer is a first
// half bit for bit and a second half inside one quantization step of the sum.  That gap is what "requantized on the
// way out" looks like from the outside, and it is why the decoder is handed a reader and a writer rather than a blob.
static void case_decode_segs_requant() {
    const book::Idx dix = handcut("LOWRANK_DELTA", 1, 0);
    std::string err;
    dec::Meta meta;
    meta.present = true;
    meta.row_id = dec::DELTA_META_ROW_ID0;
    meta.bytes.assign(dec::delta_meta_bytes(dix.tag, 1, kChans), 0);
    check(meta.bytes.size() == 256, "one basis vector over 64 channels is a meta row of 256 bytes");
    float* basis = (float*) meta.bytes.data();
    for (std::size_t ch = 0; ch < kChans; ++ch) basis[ch] = (float) ((long long) (ch % 7) + 1) / 8.0f;
    std::vector<unsigned char> drow(dec::delta_round8(4), 0);
    const float coef = 8.0f;
    std::memcpy(drow.data(), &coef, sizeof(coef));
    const std::size_t row_bytes = 160;
    std::vector<unsigned char> brow(row_bytes, 0);
    float* gf = (float*) brow.data();
    for (std::size_t k = 0; k < 32; ++k) gf[k] = (float) ((long long) (k % 16) - 8) / 2.0f;
    signed char* dn = (signed char*) (brow.data() + 128);
    for (std::size_t k = 0; k < 32; ++k) dn[k] = (signed char) (long long) (-100 + (long long) ((k * 37) % 200));
    dec::Seg segs[2] = {seg_of(0, 32, 128, "f32"), seg_of(128, 32, 32, "toy_i8")};
    const dec::Codec codec = two_format_codec();
    std::vector<unsigned char> dst(row_bytes, 0);
    // The answer is taken out of the call before the message is built: a check that names its reason hands over a
    // string the call may not have filled yet, and the log then blames the previous case.
    const bool built = dec::decode_row(dix, meta, drow.data(), drow.size(), brow.data(), brow.size(), segs, 2, codec,
                                       dst.data(), dst.size(), err);
    check(built, "a row that is two formats rebuilds in one call: " + err);
    std::vector<unsigned char> want_gf(128, 0);
    float* wf = (float*) want_gf.data();
    std::vector<float> want_all(kChans, 0.0f), got_all(kChans, 0.0f);
    for (std::size_t k = 0; k < 32; ++k) {
        wf[k] = (float) ((double) gf[k] + (double) coef * (double) basis[k]);
        want_all[k] = wf[k];
        got_all[k] = ((const float*) dst.data())[k];
    }
    check(std::memcmp(dst.data(), want_gf.data(), 128) == 0, "the half the seat holds as floats is bit exact");
    const signed char* gd = (const signed char*) (dst.data() + 128);
    bool within = true;
    for (std::size_t k = 0; k < 32; ++k) {
        const double sum = (double) dn[k] + (double) coef * (double) basis[32 + k];
        want_all[32 + k] = (float) sum;
        got_all[32 + k] = (float) gd[k];
        if ((double) gd[k] - sum > 0.5 || (double) gd[k] - sum < -0.5) within = false;
    }
    check(within, "the half it holds as a signed byte lands within one step of the same sum");
    check(bytes_moved(brow.data() + 128, dst.data() + 128, 32) > 0,
          "and that half really was written back, not carried through untouched");
    double rmse = 0.0, cosine = 0.0;
    compare_rows(want_all, got_all, rmse, cosine);
    check(rmse <= 0.5,
          "the whole seat is inside a quantization step of base + diff (rmse " + std::to_string(rmse) + ")");
    check(cosine >= 0.99, "and still points the same way (cos " + std::to_string(cosine) + ")");
    // A format the codec was not handed is a refusal, not a guess: guessing here seats one matrix's bytes under the
    // other matrix's reader and nothing downstream can tell.
    dec::Seg blind[2] = {seg_of(0, 32, 128, "bf16"), seg_of(128, 32, 32, "toy_i8")};
    std::vector<unsigned char> out(row_bytes, 0);
    const std::vector<unsigned char> as_found = out;
    const bool blind_refused =
        !dec::decode_row(dix, meta, drow.data(), drow.size(), brow.data(), brow.size(), blind, 2, codec, out.data(),
                         out.size(), err) &&
        err.find("cannot be read as bf16") != std::string::npos;
    check(blind_refused, "a format nobody handed it a reader for is refused by name: " + err);
    check(bytes_moved(as_found.data(), out.data(), row_bytes) == 0,
          "and a refusal leaves the caller's buffer alone: " + std::to_string(bytes_moved(as_found.data(), out.data(),
                                                                                         row_bytes)) +
              " of " + std::to_string(row_bytes) + " bytes moved");
}

// What the decoder turns away, and in whose words.  The first block is asked of records made in memory -- a lease
// handed a bank whose row table stopped matching what it claims -- and the second of one real bank whose index has
// been rewritten underneath it, which is the only way to ask load_meta the same questions.
static void case_decode_refusals(const std::string& top) {
    const int before = fails;
    Shelf s;
    if (!open_shelf(top, "decode-refusals", s)) {
        check(false, "the decode refusal desk could be laid out");
        return;
    }
    std::string err;
    std::vector<unsigned char> base(kBaseRowBytes, 0), dst(kBaseRowBytes, 0);
    float* bf = (float*) base.data();
    for (std::size_t ch = 0; ch < kChans; ++ch) bf[ch] = 1.0f;
    const dec::Codec codec = f32_codec();
    dec::Seg one[1] = {seg_of(0, kChans, kBaseRowBytes, "f32")};
    const book::Idx lowrank = handcut("LOWRANK_DELTA", 1, 0);
    dec::Meta lrmeta;
    lrmeta.present = true;
    lrmeta.row_id = dec::DELTA_META_ROW_ID0;
    lrmeta.bytes.assign(dec::delta_meta_bytes(lowrank.tag, 1, kChans), 0);
    float* basis = (float*) lrmeta.bytes.data();
    for (std::size_t ch = 0; ch < kChans; ++ch) basis[ch] = 1.0f;
    std::vector<unsigned char> lrdelta(dec::delta_round8(4), 0);
    const float one_f = 1.0f;
    std::memcpy(lrdelta.data(), &one_f, sizeof(one_f));
    const bool handcut_decodes =
        dec::decode_row(lowrank, lrmeta, lrdelta.data(), lrdelta.size(), base.data(), base.size(), one, 1, codec,
                        dst.data(), dst.size(), err);
    check(handcut_decodes, "a record made in memory decodes as well as one cut to a drive: " + err);

    const book::Idx raw = handcut("RAW", 1, 0);
    check(!dec::decode_row(raw, lrmeta, lrdelta.data(), lrdelta.size(), base.data(), base.size(), one, 1, codec,
                           dst.data(), dst.size(), err) &&
              err.find("not one of the tags that add themselves onto a base") != std::string::npos,
          "a RAW bank is refused before a value moves: " + err);
    check(!dec::decode_row(lowrank, lrmeta, lrdelta.data(), lrdelta.size(), base.data(), base.size(), one, 1, codec,
                           nullptr, 0, err) && err.find("no room to put it") != std::string::npos,
          "and a row with nowhere to land is refused: " + err);
    std::vector<unsigned char> wider(kBaseRowBytes + 4, 0);
    check(!dec::decode_row(lowrank, lrmeta, lrdelta.data(), lrdelta.size(), base.data(), base.size(), one, 1, codec,
                           wider.data(), wider.size(), err) &&
              err.find("keeps a row the width it found") != std::string::npos,
          "a seat of another width is refused: " + err);
    const dec::Codec blind;
    check(!dec::decode_row(lowrank, lrmeta, lrdelta.data(), lrdelta.size(), base.data(), base.size(), one, 1, blind,
                           dst.data(), dst.size(), err) &&
              err.find("no reader and no writer") != std::string::npos,
          "and a row nobody can read or write is refused: " + err);
    check(!dec::decode_row(lowrank, lrmeta, lrdelta.data(), lrdelta.size(), nullptr, 0, one, 1, codec, dst.data(),
                           dst.size(), err) && err.find("add itself onto no base bytes") != std::string::npos,
          "a delta with no base in hand is refused: " + err);
    check(!dec::decode_row(lowrank, lrmeta, nullptr, 0, base.data(), base.size(), one, 1, codec, dst.data(),
                           dst.size(), err) && err.find("no bytes of its own") != std::string::npos,
          "and a delta with no bytes of its own is refused: " + err);

    // The segments.  A row is its segments laid end to end, in order, in formats the caller named.
    check(!dec::decode_row(lowrank, lrmeta, lrdelta.data(), lrdelta.size(), base.data(), base.size(), one, 0, codec,
                           dst.data(), dst.size(), err) &&
              err.find("divide between 0 segments") != std::string::npos,
          "a row split between no segments is refused: " + err);
    dec::Seg gap[2] = {seg_of(0, 32, 128, "f32"), seg_of(136, 32, 120, "f32")};
    check(!dec::decode_row(lowrank, lrmeta, lrdelta.data(), lrdelta.size(), base.data(), base.size(), gap, 2, codec,
                           dst.data(), dst.size(), err) &&
              err.find("laid end to end, in order") != std::string::npos,
          "a hole between two segments is refused: " + err);
    dec::Seg novals[1] = {seg_of(0, 0, kBaseRowBytes, "f32")};
    check(!dec::decode_row(lowrank, lrmeta, lrdelta.data(), lrdelta.size(), base.data(), base.size(), novals, 1, codec,
                           dst.data(), dst.size(), err) && err.find("holds no values") != std::string::npos,
          "a segment with no numbers in it is refused: " + err);
    dec::Seg nodtype[1] = {seg_of(0, kChans, kBaseRowBytes, "")};
    check(!dec::decode_row(lowrank, lrmeta, lrdelta.data(), lrdelta.size(), base.data(), base.size(), nodtype, 1,
                           codec, dst.data(), dst.size(), err) &&
              err.find("names no format to be read and written as") != std::string::npos,
          "a segment with no format named is refused: " + err);
    dec::Seg shorty[1] = {seg_of(0, kChans, 128, "f32")};
    check(!dec::decode_row(lowrank, lrmeta, lrdelta.data(), lrdelta.size(), base.data(), base.size(), shorty, 1, codec,
                           dst.data(), dst.size(), err) &&
              err.find("are not the 128 bytes its 1 segments add up to") != std::string::npos,
          "segments that stop short of the row are refused: " + err);

    // The record against the row: rank, basis width, mask, plane.
    const book::Idx rank0 = handcut("LOWRANK_DELTA", 0, 0);
    check(!dec::decode_row(rank0, lrmeta, lrdelta.data(), lrdelta.size(), base.data(), base.size(), one, 1, codec,
                           dst.data(), dst.size(), err) && err.find("names rank 0") != std::string::npos,
          "a low-rank bank with no rank is refused: " + err);
    const book::Idx rank99 = handcut("LOWRANK_DELTA", dec::DELTA_RANK_MAX + 1, 0);
    check(!dec::decode_row(rank99, lrmeta, lrdelta.data(), lrdelta.size(), base.data(), base.size(), one, 1, codec,
                           dst.data(), dst.size(), err) &&
              err.find("between 1 and 64 coefficients a row") != std::string::npos,
          "and a rank past the reservation is refused: " + err);
    dec::Meta nobasis;
    nobasis.present = false;
    check(!dec::decode_row(lowrank, nobasis, lrdelta.data(), lrdelta.size(), base.data(), base.size(), one, 1, codec,
                           dst.data(), dst.size(), err) &&
              err.find("came without the bank's meta row") != std::string::npos,
          "a low-rank bank whose basis stayed on the drive is refused: " + err);
    const book::Idx rank2 = handcut("LOWRANK_DELTA", 2, 0);
    check(!dec::decode_row(rank2, lrmeta, lrdelta.data(), lrdelta.size(), base.data(), base.size(), one, 1, codec,
                           dst.data(), dst.size(), err) &&
              err.find("does not add onto another") != std::string::npos,
          "a basis learned over another width is refused: " + err);
    std::vector<unsigned char> twocoef(dec::delta_round8(8), 0);
    std::memcpy(twocoef.data(), &one_f, sizeof(one_f));
    dec::Meta wide2;
    wide2.present = true;
    wide2.row_id = dec::DELTA_META_ROW_ID0;
    wide2.bytes.assign(dec::delta_meta_bytes(rank2.tag, 2, kChans), 0);
    const bool wide_decodes =
        dec::decode_row(rank2, wide2, twocoef.data(), twocoef.size(), base.data(), base.size(), one, 1, codec,
                        dst.data(), dst.size(), err);
    check(wide_decodes, "the same record with a basis of its own width decodes: " + err);

    const book::Idx act = handcut("ACTIVE_CHAN_DELTA", 0, 0);
    dec::Meta nomask;
    nomask.present = true;
    nomask.row_id = dec::DELTA_META_ROW_ID0;
    nomask.bytes.assign(dec::delta_meta_bytes(act.tag, 0, kChans), 0);
    std::vector<unsigned char> eight(dec::delta_round8(4), 0);
    std::memcpy(eight.data(), &one_f, sizeof(one_f));
    check(!dec::decode_row(act, nomask, eight.data(), eight.size(), base.data(), base.size(), one, 1, codec,
                           dst.data(), dst.size(), err) && err.find("masks no channel") != std::string::npos,
          "an active-channel bank that masks nothing is refused: " + err);
    dec::Meta tightmask = nomask;
    tightmask.bytes.push_back(0);
    const bool tight_refused = !dec::decode_row(act, tightmask, eight.data(), eight.size(), base.data(), base.size(),
                                                one, 1, codec, dst.data(), dst.size(), err);
    const std::string tight_err = err;
    check(tight_refused && tight_err.find("64 channels need 8") != std::string::npos,
          "and a mask a byte longer than the row is refused: " + tight_err);
    dec::Meta onemask = nomask;
    onemask.bytes[0] = 0x01;
    const bool one_channel_decodes =
        dec::decode_row(act, onemask, eight.data(), eight.size(), base.data(), base.size(), one, 1, codec, dst.data(),
                        dst.size(), err);
    check(one_channel_decodes, "a mask that names one channel decodes that channel: " + err);

    const book::Idx plane_low = handcut("BITPLANE_SLICE", 0, -1);
    const book::Idx plane_high = handcut("BITPLANE_SLICE", 0, dec::DELTA_PLANES);
    check(!dec::decode_row(plane_low, nobasis, eight.data(), eight.size(), base.data(), base.size(), one, 1, codec,
                           dst.data(), dst.size(), err) && err.find("names plane -1") != std::string::npos,
          "a slice below plane zero is refused: " + err);
    check(!dec::decode_row(plane_high, nobasis, eight.data(), eight.size(), base.data(), base.size(), one, 1, codec,
                           dst.data(), dst.size(), err) && err.find("names plane 32") != std::string::npos,
          "and a slice past the sign bit is refused: " + err);

    // A sum no seat can hold.  This is the one refusal that cannot be settled by looking at the record alone, and the
    // one that would otherwise seat an infinity under a running graph.
    std::vector<unsigned char> huge(kBaseRowBytes, 0);
    float* hf = (float*) huge.data();
    for (std::size_t ch = 0; ch < kChans; ++ch) hf[ch] = 2.0e38f;
    std::vector<unsigned char> out(kBaseRowBytes, 0);
    std::vector<unsigned char> bigcoef(dec::delta_round8(4), 0);
    const float big = 2.0e38f;
    std::memcpy(bigcoef.data(), &big, sizeof(big));
    check(!dec::decode_row(lowrank, lrmeta, bigcoef.data(), bigcoef.size(), huge.data(), huge.size(), one, 1, codec,
                           out.data(), out.size(), err) &&
              err.find("a weight that is not a number is seated nowhere") != std::string::npos,
          "a sum wider than a weight is refused, not clamped: " + err);

    // load_meta, over a real bank whose index has been rewritten underneath it.
    std::vector<unsigned char> rawbase;
    check(write_base(s.base, 2, rawbase, err), "a base is written for the meta refusals");
    check(write_diff(s.diff, std::vector<float>((std::size_t) 2 * kChans, 1.0f), err), "and a diff to cut from");
    Cfg c;
    c.model_id = "delta-meta-refusals";
    c.prefix = "delta-meta-refusals";
    c.rank = 1;
    c.count = c.base_count = 2;
    Made m;
    const bool cut_ok = cut_and_check(plan_text(c, s.root + "/ledger.manifest"), s.nvme, m, err);
    check(cut_ok, "one low-rank bank is cut for the meta refusals: " + err);
    if (cut_ok) {
        const std::string bank = m.banks[0].path;
        const std::string ip = book::idx_path(bank);
        dec::Meta meta;
        book::Reader fresh;
        check(!dec::load_meta(fresh, meta, err) && err.find("no bank is open") != std::string::npos,
              "a reader with no bank says so: " + err);
        book::Idx ix;
        if (!book::load_idx(ip, ix, err)) {
            check(false, "the cut bank's row table reads back: " + err);
        } else {
            book::Idx as_raw = ix;
            as_raw.tag = book::TagRaw;
            as_raw.delta = book::Delta{};
            as_raw.idx_crc64 = 0;
            if (!book::write_idx(ip, as_raw, err))
                check(false, "a row table retagged RAW writes: " + err);
            book::Reader rd;
            if (!rd.open(bank, err))
                check(false, "and the bank still opens under it: " + err);
            else
                check(!dec::load_meta(rd, meta, err) && err.find("tagged RAW") != std::string::npos,
                      "but a meta row asked for in a RAW bank is refused: " + err);

            book::Idx no_meta = ix;
            std::vector<book::Row> keep;
            for (const book::Row& r : no_meta.rows)
                if (r.row_id < dec::DELTA_META_ROW_ID0) keep.push_back(r);
            no_meta.rows.swap(keep);
            no_meta.idx_crc64 = 0;
            if (!book::write_idx(ip, no_meta, err))
                check(false, "a row table with its meta row removed writes: " + err);
            book::Reader rd2;
            if (!rd2.open(bank, err))
                check(false, "and the bank still opens under it: " + err);
            else
                check(!dec::load_meta(rd2, meta, err) && err.find("carries 0 meta row") != std::string::npos,
                      "a low-rank bank with no basis row is refused by name: " + err);

            book::Idx as_plane = ix;
            as_plane.tag = book::TagBitplaneSlice;
            as_plane.delta.kind = "BITPLANE_SLICE";
            as_plane.delta.rank = 0;
            as_plane.delta.chan_mask_off = 0;
            as_plane.delta.plane_index = 3;
            as_plane.idx_crc64 = 0;
            if (!book::write_idx(ip, as_plane, err))
                check(false, "a row table retagged BITPLANE_SLICE writes: " + err);
            book::Reader rd3;
            if (!rd3.open(bank, err))
                check(false, "and the bank still opens under it: " + err);
            else
                check(!dec::load_meta(rd3, meta, err) &&
                          err.find("bitplane bank and carries 1 meta row") != std::string::npos,
                      "a bitplane that kept a meta row is refused: " + err);
        }
    }
    close_shelf(s, before);
}

// 38 whole banks of 128 MiB change hands here, so the run wants room on the drive it is pointed at (TMPDIR).  Each
// case wipes its own shelf when it passed; a case that failed leaves it where it is, because the wreckage of a
// refused delta is the finding.
int main() {
    const std::string top = scratch();
    if (top.empty()) {
        std::printf("FAIL: no scratch directory to cut into; set TMPDIR to a drive with room\n");
        return 1;
    }
    case_lowrank_zero(top);
    case_lowrank_fit(top);
    case_multi_bank(top);
    case_active_chan(top);
    case_bitplanes(top);
    case_bitplane_scaled(top);
    case_digest_roads(top);
    case_refusals(top);
    case_index_contract(top);
    case_decode_lowrank(top);
    case_decode_active(top);
    case_decode_bitplanes(top);
    case_bitplanes_real_width(top);
    case_decode_zero(top);
    case_decode_segs_requant();
    case_decode_refusals(top);
    if (!fails) {
        ::nftw(top.c_str(), wipe, 8, FTW_DEPTH | FTW_PHYS);
        ::rmdir(top.c_str());
    } else {
        std::printf("the wreckage stays in %s\n", top.c_str());
    }
    std::printf("bank128_delta_test: %s (%d failures)\n", fails ? "FAILED" : "ok", fails);
    return fails ? 1 : 0;
}
