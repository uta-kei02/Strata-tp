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

namespace book = fnx::bank128;
namespace tier = fnx::tier;
namespace cut128 = fnx::split128;
namespace bankcls = fnx::l2::bankcls;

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
    int rpm = 8;                      // rows_per_bank_max: how many delta rows share a bank
    long long first_bank = 0;
    long long count = 8;
    long long first_row = 0;
    long long base_count = 8;         // a case that means to disagree about the base moves this one only
    long long base_first_row = 0;
    std::size_t elems = kChans;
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
    s += ",\"quant\":\"f32\"";
    s += ",\"base\":{\"path_knob\":\"${SPLIT128_BASE}\"";
    if (c.use_base_idx) s += ",\"idx_knob\":\"${SPLIT128_BASEIDX}\"";
    s += ",\"payload_off\":0";
    s += ",\"row_bytes\":" + std::to_string(kBaseRowBytes);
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
    case_digest_roads(top);
    case_refusals(top);
    case_index_contract(top);
    if (!fails) {
        ::nftw(top.c_str(), wipe, 8, FTW_DEPTH | FTW_PHYS);
        ::rmdir(top.c_str());
    } else {
        std::printf("the wreckage stays in %s\n", top.c_str());
    }
    std::printf("bank128_delta_test: %s (%d failures)\n", fails ? "FAILED" : "ok", fails);
    return fails ? 1 : 0;
}
