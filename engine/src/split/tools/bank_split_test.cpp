//  The cutter, end to end: src/bank_split.hpp on the CPU alone, with no CUDA device and no card anywhere.
//
//  A 128 MiB bank is only worth having on the working drive when three things hold at once, and every one of them is
//  a place a tool can be quietly wrong:
//
//    1. the bytes. A bank row has to be the row the loader would have cut from the model's own file. The GGUF road
//       answers through expert_fill's geometry (GgufRows::read -> fill_row), so what is compared here is a THIRD
//       answer -- a hand-written slice of the same three tensors -- because agreeing with oneself proves nothing.
//       Four pools of 512 rows, at 652 / 1,304 / 1,956 and 2,608 bytes a row, are the real spread across the mother
//       ship's 48 layers, and every row of every pool is compared.
//    2. the packing. A bank holds at most 128 MiB and never half a weight, so a layer wider than one bank becomes
//       several banks -- the same sub-batch shape a prefill already walks. Cutting one pool at rows_per_bank_max=200
//       and again with no ceiling has to answer with the same 512 rows, and the ceiling a ledger records has to be
//       the widest bank the cut did (200) rather than the number the plan hoped for.
//    3. the ledger. A manifest is written from the files that exist (bank_asset / original_asset), read back, and
//       then verified the way a lease verifies: the original re-statted, every bank opened, its index's own check
//       value proved and its 128 MiB folded a second time. Row ids seat in exactly one bank or the ledger is
//       refused -- two seats for one expert is what the eviction reads as a stranger.
//
//  Both roads a plan takes are walked. "flat" is an array of equal rows a source answers with one pread -- the cut
//  for a model that was never a GGUF -- and "groups" is a layer's three tensors as the loader describes them, cut
//  through the gather. The refusals travel with them, because each one is a cut that would otherwise ship a bank of
//  plausible bytes: a row wider than a bank, row ids out of order, a plan with both roads or with neither, a key the
//  plan does not have, a ${NAME} that resolves somewhere else than the directory the tool wrote into, a group whose
//  tensors leave the mapping, a delta tag with nothing to apply it to, an original that moved, a model that seats one
//  row twice, and a cut that died halfway leaving a bank with no index beside it.
//
//  L5 -> L4 is this file's third subject. promote_copy is the one copy an archive is allowed: it folds the bytes
//  twice, leaves the platter's original where it was, and asks the route gate before opening anything -- decode_hot
//  and prefill_batch stay refused for an hdd source (src/tier_catalog.hpp:106-133), and catalog / split / promote are
//  the three ways it answers.
#include <algorithm>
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
namespace efill = fnx::expert_fill;

static int fails = 0;

static void check(bool ok, const std::string& m) {
    if (!ok) {
        std::printf("FAIL: %s\n", m.c_str());
        ++fails;
    }
}

// A refusal has to be actionable from the one line a load prints, so the desk asks for the words an operator acts on.
static void want_err(const std::string& err, const std::string& needle, const std::string& what) {
    if (err.find(needle) == std::string::npos) {
        std::printf("FAIL: %s refused with %s, which does not say \"%s\"\n", what.c_str(), err.c_str(), needle.c_str());
        ++fails;
    }
}

// The synthetic model's numbers, the same ones tools/bank128_read_test.cpp cuts rows with: 128 FF values in a matrix
// of 7-byte rows, and a down tensor cut in 32-value blocks of 34 bytes. A card's FF slice [ff0, ff1) is what makes
// one pool's rows another pool's length, which is the point -- a bank is only as good as the slicing it was cut with.
static const int kFF = 128, kRbGu = 7, kNout = 6, kTiBytes = 34;
static const std::size_t kSrcRowDn = (std::size_t) kFF / 32 * (std::size_t) kTiBytes;
static const std::size_t kSrcMatGu = (std::size_t) kFF * (std::size_t) kRbGu;
static const std::size_t kSrcMatDn = (std::size_t) kNout * kSrcRowDn;
static const std::size_t kHead = 4096;  // a header's worth: a payload range does not have to start at zero

static unsigned char pat(std::size_t i, int salt) {
    return (unsigned char) ((i * 31u + (std::size_t) salt * 977u + 7u) & 0xffu);
}

static std::string scratch() {
    const char* t = std::getenv("TMPDIR");
    std::string tmpl = std::string((t && *t) ? t : ".") + "/bank_split_XXXXXX";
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

static bool write_whole(const std::string& path, const unsigned char* p, std::size_t n, std::string& err) {
    const int fd = ::open(path.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0644);
    if (fd < 0) {
        err = "cannot create " + path;
        return false;
    }
    bool ok = true;
    std::size_t at = 0;
    while (ok && at < n) {
        const ssize_t w = ::write(fd, p + at, n - at);
        if (w <= 0) ok = false;
        else at += (std::size_t) w;
    }
    if (ok && ::fsync(fd) != 0) ok = false;
    ::close(fd);
    if (!ok) err = "cannot write " + path;
    return ok;
}

static bool copy_whole(const std::string& from, const std::string& to, std::string& err) {
    const int fd = ::open(from.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) {
        err = "cannot open " + from;
        return false;
    }
    struct stat st;
    bool ok = (::fstat(fd, &st) == 0 && S_ISREG(st.st_mode));
    std::vector<unsigned char> buf(ok ? std::vector<unsigned char>((std::size_t) st.st_size)
                                      : std::vector<unsigned char>());
    std::size_t at = 0;
    while (ok && at < buf.size()) {
        const ssize_t r = ::read(fd, buf.data() + at, buf.size() - at);
        if (r <= 0) ok = false;
        else at += (std::size_t) r;
    }
    ::close(fd);
    if (!ok) {
        err = "cannot read " + from;
        return false;
    }
    return write_whole(to, buf.data(), buf.size(), err);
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

// One pool of the model: an expert count, the FF slice one card owns, and the names its banks will carry.
struct Conf {
    long long nexp;
    int ff0, ff1;
    int salt;
    const char* model_id;
    const char* dtype;
};

// The three tensors of one layer, and the file that holds them behind a header. Offsets are inside the file, because
// a plan names offsets and GgufRows checks them against the mapping it opened.
struct Model {
    std::vector<unsigned char> gate, up, down;
    std::size_t gate_off = 0, up_off = 0, down_off = 0;
    std::size_t payload_bytes = 0;
    std::vector<unsigned char> bytes;

    void build(const Conf& c) {
        const std::size_t n = (std::size_t) c.nexp;
        gate.assign(n * kSrcMatGu, 0);
        up.assign(n * kSrcMatGu, 0);
        down.assign(n * kSrcMatDn, 0);
        for (std::size_t i = 0; i < gate.size(); ++i) gate[i] = pat(i, c.salt);
        for (std::size_t i = 0; i < up.size(); ++i) up[i] = pat(i, c.salt + 1);
        for (std::size_t i = 0; i < down.size(); ++i) down[i] = pat(i, c.salt + 2);
        gate_off = kHead;
        up_off = gate_off + gate.size();
        down_off = up_off + up.size();
        payload_bytes = gate.size() + up.size() + down.size();
        bytes.clear();
        bytes.reserve(kHead + payload_bytes);
        for (std::size_t k = 0; k < kHead; ++k) bytes.push_back(pat(k, 9));
        bytes.insert(bytes.end(), gate.begin(), gate.end());
        bytes.insert(bytes.end(), up.begin(), up.end());
        bytes.insert(bytes.end(), down.begin(), down.end());
    }
};

// The row this card owes, written out by hand: gate's slice, up's same slice, then every output row of down's block
// slice. This is the definition, not a call into the code under test -- which is the only way a bank that agrees with
// expert_fill but disagrees with the loader is caught at all.
static std::vector<unsigned char> expect_row(const Model& m, int ff0, int ff1, long long e) {
    const std::size_t half = (std::size_t) (ff1 - ff0) * (std::size_t) kRbGu;
    const std::size_t row_dn = (std::size_t) (ff1 - ff0) / 32 * (std::size_t) kTiBytes;
    const std::size_t blk = (std::size_t) ff0 / 32 * (std::size_t) kTiBytes;
    const std::size_t wide = 2 * half + (std::size_t) kNout * row_dn;
    std::vector<unsigned char> want(wide, 0);
    const unsigned char* g = m.gate.data() + (std::size_t) e * kSrcMatGu + (std::size_t) ff0 * (std::size_t) kRbGu;
    const unsigned char* u = m.up.data() + (std::size_t) e * kSrcMatGu + (std::size_t) ff0 * (std::size_t) kRbGu;
    std::memcpy(want.data(), g, half);
    std::memcpy(want.data() + half, u, half);
    for (int r = 0; r < kNout; ++r)
        std::memcpy(want.data() + 2 * half + (std::size_t) r * row_dn,
                    m.down.data() + (std::size_t) e * kSrcMatDn + (std::size_t) r * kSrcRowDn + blk, row_dn);
    return want;
}

// Read every row of every bank back through a Reader of one's own, and compare it with the definition. The row ids
// come back sorted, so a cut that dropped a row, cut one twice or wrote one bank's row into another's seat is all
// the same kind of failure here: the desk can name the row it cannot account for.
struct Seen {
    std::vector<long long> ids;
    std::size_t rows = 0, bad = 0;
};

// A row table answers by its own fields: the id, where the row sits, how wide it is, and what it is. The
// struct carries no operator== of its own, so a vector of them cannot be compared with one sign.
static bool same_rows(const std::vector<book::Row>& a, const std::vector<book::Row>& b) {
    if (a.size() != b.size())
        return false;
    for (std::size_t k = 0; k < a.size(); ++k) {
        if (a[k].row_id != b[k].row_id || a[k].off_in_bank != b[k].off_in_bank || a[k].bytes != b[k].bytes ||
            a[k].dtype != b[k].dtype || a[k].quant != b[k].quant || a[k].crc64 != b[k].crc64)
            return false;
    }
    return true;
}

static Seen read_all(const std::vector<cut128::Bank>& banks, const Model& m, int ff0, int ff1,
                     const std::string& what) {
    Seen s;
    for (std::size_t k = 0; k < banks.size(); ++k) {
        book::Reader rd;
        std::string err;
        if (!rd.open(banks[k].path, err)) {
            check(false, what + ": " + banks[k].path + " will not open after the cut wrote it: " + err);
            ++s.bad;
            continue;
        }
        check(same_rows(rd.index().rows, banks[k].idx.rows),
              what + ": " + banks[k].path + " reads back a different table");
        for (std::size_t r = 0; r < banks[k].idx.rows.size(); ++r) {
            const std::vector<unsigned char>& want = expect_row(m, ff0, ff1, banks[k].idx.rows[r].row_id);
            std::vector<unsigned char> got;
            if (!rd.read_row(banks[k].idx.rows[r].row_id, got, err)) {
                check(false, what + ": " + banks[k].path + " refuses row " +
                                  std::to_string(banks[k].idx.rows[r].row_id) + ": " + err);
                ++s.bad;
                continue;
            }
            if (got.size() != want.size() || std::memcmp(got.data(), want.data(), want.size()) != 0) {
                check(false, what + ": " + banks[k].path + " row " + std::to_string(banks[k].idx.rows[r].row_id) +
                                  " came back as " + std::to_string(got.size()) + " bytes, and the loader owes " +
                                  std::to_string(want.size()));
                ++s.bad;
                continue;
            }
            s.ids.push_back(banks[k].idx.rows[r].row_id);
            ++s.rows;
        }
    }
    std::sort(s.ids.begin(), s.ids.end());
    return s;
}

static void check_seats(const Seen& s, long long nexp, const std::string& what) {
    bool once = (s.ids.size() == (std::size_t) nexp);
    for (long long e = 0; once && e < nexp; ++e)
        if (s.ids[(std::size_t) e] != e) once = false;
    check(once, what + ": the banks do not seat rows 0.." + std::to_string(nexp - 1) + " exactly once (" +
                     std::to_string(s.ids.size()) + " seats, " + std::to_string(s.bad) + " bad reads)");
}

// ------------------------------------------------------------------ the two roads a cut takes
// The gather road: one layer as the loader described it, its rows out of the mapping, and the banks the cut writes.
// The GgufRows object owns the mapping the gather reads through, so it lives exactly as long as the cut does.
static bool cut_gguf(const std::string& file, const std::string& src_knob, const Model& m, const Conf& c,
                     const std::string& out_dir, int rows_per_bank_max, long long first_bank,
                     std::vector<cut128::Bank>& banks, std::string& err) {
    cut128::GgufRows gr;
    if (!gr.open(file, err)) return false;
    efill::GeoIn gi;
    gi.ff0 = c.ff0;
    gi.ff1 = c.ff1;
    gi.min_experts = c.nexp;
    gi.gate = {gr.base() + m.gate_off, m.gate.size(), 1, kFF, kFF, c.nexp, (std::size_t) kRbGu};
    gi.up = {gr.base() + m.up_off, m.up.size(), 1, kFF, kFF, c.nexp, (std::size_t) kRbGu};
    gi.down = {gr.base() + m.down_off, m.down.size(), 1, kFF, kNout, c.nexp, kSrcRowDn};
    gi.dn_block = 32;
    gi.dn_type_bytes = (std::size_t) kTiBytes;
    if (!gr.add_group(0, gi, err)) return false;
    const cut128::GgufRows::Group* g = gr.group_of(0);
    if (!g) {
        err = "the mapping answers no group at row 0";
        return false;
    }
    std::vector<cut128::RowPlan> rows;
    const unsigned long long first = (unsigned long long) (m.gate_off - kHead) + g->geo.row_off;
    const std::size_t wide = g->geo.gs + g->geo.ds;
    for (long long e = 0; e < c.nexp; ++e) {
        cut128::RowPlan r;
        r.row_id = e;
        r.p = first + (unsigned long long) e * (unsigned long long) g->geo.src_mat_gu;
        r.n = wide;
        r.dtype = c.dtype;
        rows.push_back(r);
    }
    cut128::CutIn in;
    in.family = "qwen";
    in.model_id = c.model_id;
    in.tag = "GGUF_ROW";
    in.payload_class = (unsigned char) bankcls::L2Cold;
    in.source.file_format = "gguf";
    in.source.path_knob = src_knob;
    in.source.payload_off = kHead;
    in.source.payload_bytes = m.payload_bytes;
    in.source.dtype = c.dtype;
    in.rows_per_bank_max = rows_per_bank_max;
    in.first_bank_index = first_bank;
    in.out_dir = out_dir;
    in.asset_prefix = c.model_id;
    in.rows = rows;
    in.gather = gr.gather();
    return cut128::cut_banks(in, banks, err);
}

// The flat road: equal rows laid end to end, which no gather and no loader is needed for. A distilled or image core
// that was never a GGUF comes in this way, and the desk has to prove that road answers too.
static bool cut_flat(const std::string& src_knob, const std::string& out_dir, const std::string& model_id,
                     long long count, std::size_t row_bytes, unsigned char cls,
                     std::vector<cut128::Bank>& banks, std::string& err) {
    cut128::FlatRows f;
    f.first_row = 0;
    f.first_off = 0;
    f.row_bytes = row_bytes;
    f.count = count;
    f.dtype = "f32";
    const std::size_t payload = (std::size_t) count * row_bytes;
    std::string why;
    if (!f.fits(payload, why)) {
        err = why;
        return false;
    }
    std::vector<cut128::RowPlan> rows;
    if (!f.plan(rows, err)) return false;
    cut128::CutIn in;
    in.family = "sdxl_core";
    in.model_id = model_id;
    in.tag = "SAFETENSORS_TENSOR";
    in.payload_class = cls;
    in.source.file_format = "safetensors";
    in.source.path_knob = src_knob;
    in.source.payload_off = kHead;
    in.source.payload_bytes = payload;
    in.source.dtype = "f32";
    in.out_dir = out_dir;
    in.asset_prefix = model_id;
    in.rows = rows;
    return cut128::cut_banks(in, banks, err);
}

static unsigned long long file_size(const std::string& path) {
    struct stat st;
    return (::stat(path.c_str(), &st) == 0 && S_ISREG(st.st_mode)) ? (unsigned long long) st.st_size : 0;
}

// ------------------------------------------------------------------ the four pools, cut and read back
static void cut_pools(const std::string& hdd, const std::string& nvme, std::vector<Model>& models,
                      std::vector<std::vector<cut128::Bank>>& single, std::vector<std::vector<cut128::Bank>>& by200) {
    static const Conf kConfs[4] = {
        {512, 96, 128, 3, "pool-narrow-7b", "q4_k"},
        {512, 32, 96, 5, "pool-mid-7b", "q4_k"},
        {512, 0, 96, 7, "pool-wide-7b", "q8_0"},
        {512, 0, 128, 11, "pool-full-7b", "q8_0"},
    };
    for (int k = 0; k < 4; ++k) {
        const Conf& c = kConfs[k];
        models[k].build(c);
        const std::string file = hdd + "/" + c.model_id + ".gguf";
        const std::string env_name = "SPLIT128_POOL" + std::to_string(k);
        const std::string knob = "${" + env_name + "}";
        std::string err;
        check(::setenv(env_name.c_str(), file.c_str(), 1) == 0, "pool " + std::to_string(k) + "'s knob is published");
        check(write_whole(file, models[k].bytes.data(), models[k].bytes.size(), err),
              std::string(c.model_id) + "'s model file is written: " + err);
        const std::string what = std::string(c.model_id) + " through the gather";

        check(cut_gguf(file, knob, models[k], c, nvme, 0, 0, single[k], err), what + " cuts in one bank: " + err);
        check(single[k].size() == 1,
              what + ": 512 rows of " + std::to_string(2 * (c.ff1 - c.ff0) * kRbGu) + " bytes still fit one bank");
        if (single[k].size() == 1) {
            check(file_size(single[k][0].path) == book::BANK_BYTES,
                  what + ": the bank is not a full 128 MiB (" + std::to_string(file_size(single[k][0].path)) + ")");
            check(book::verify_bank(single[k][0].path, single[k][0].idx, err),
                  what + ": the sealed bank folds back whole: " + err);
        }
        Seen whole = read_all(single[k], models[k], c.ff0, c.ff1, what);
        check_seats(whole, c.nexp, what);

        // The same pool at a seat ceiling: three banks of 200 / 200 / 112, and the same 512 answers. A layer wider
        // than one slot is what the prefill sub-batch already walks, so the split has to be invisible in the bytes.
        check(cut_gguf(file, knob, models[k], c, nvme, 200, 100, by200[k], err),
              what + " cuts again at 200 seats a bank: " + err);
        check(by200[k].size() == 3, what + ": 512 rows at 200 seats a bank is three banks, not " +
                                         std::to_string(by200[k].size()));
        if (by200[k].size() == 3) {
            check(by200[k][0].idx.rows.size() == 200 && by200[k][1].idx.rows.size() == 200 &&
                      by200[k][2].idx.rows.size() == 112,
                  what + ": the seats are not 200 / 200 / 112 (" +
                      std::to_string(by200[k][0].idx.rows.size()) + " / " +
                      std::to_string(by200[k][1].idx.rows.size()) + " / " +
                      std::to_string(by200[k][2].idx.rows.size()) + ")");
            check(by200[k][0].idx.bank_index == 100 && by200[k][2].idx.bank_index == 102,
                  what + ": a cut that starts at bank 100 does not number its banks from there");
            for (std::size_t b = 0; b < by200[k].size(); ++b)
                check(file_size(by200[k][b].path) == book::BANK_BYTES,
                      what + ": bank " + std::to_string(b) + " of the split is not a full 128 MiB");
        }
        Seen pieces = read_all(by200[k], models[k], c.ff0, c.ff1, what + " at 200 seats");
        check_seats(pieces, c.nexp, what + " at 200 seats");
        check(pieces.rows == whole.rows && pieces.ids == whole.ids,
              what + ": the split answers a different set of rows than the single bank did");
        if (by200[k].size() == 3 && single[k].size() == 1) {
            std::vector<book::Row> all;
            for (std::size_t b = 0; b < by200[k].size(); ++b)
                for (std::size_t r = 0; r < by200[k][b].idx.rows.size(); ++r) all.push_back(by200[k][b].idx.rows[r]);
            check(all.size() == single[k][0].idx.rows.size(),
                  what + ": the two cuts write down a different number of rows");
            bool same = (all.size() == single[k][0].idx.rows.size());
            for (std::size_t r = 0; same && r < all.size(); ++r)
                same = (all[r].row_id == single[k][0].idx.rows[r].row_id &&
                        all[r].bytes == single[k][0].idx.rows[r].bytes);
            check(same, what + ": the split's row table is not the single bank's table, row for row");
        }
    }
}

// ------------------------------------------------------------------ the flat road
// A distilled core, an image weight or an audio frame that was never a GGUF comes in as an array of equal rows: one
// pread answers a row, no gather and no loader is involved, and the desk has to prove that road answers too. The rows
// here are the widest pool's width (2,608 bytes), so the packing is the arithmetic the gather road just cleared.
// The index's own words are checked as well -- a bank that holds the right bytes under the wrong model_id is a bank
// the pick will evict for the wrong tenant.
static void flat_road(const std::string& hdd, const std::string& nvme) {
    const long long kCount = 512;
    const std::size_t kWide = 2608;
    const std::size_t payload = (std::size_t) kCount * kWide;
    std::vector<unsigned char> body(payload);
    for (std::size_t i = 0; i < payload; ++i) body[i] = pat(i, 21);
    std::vector<unsigned char> file;
    file.reserve(kHead + payload);
    for (std::size_t k = 0; k < kHead; ++k) file.push_back(pat(k, 20));
    file.insert(file.end(), body.begin(), body.end());

    const std::string path = hdd + "/img-core-1.safetensors";
    std::string err;
    check(::setenv("SPLIT128_FLAT", path.c_str(), 1) == 0, "the flat core's knob is published");
    check(write_whole(path, file.data(), file.size(), err), "the flat core is written: " + err);

    std::vector<cut128::Bank> banks;
    check(cut_flat("${SPLIT128_FLAT}", nvme, "img-core-1", kCount, kWide,
                   (unsigned char) bankcls::DistillRw, banks, err),
          "the flat core cuts: " + err);
    check(banks.size() == 1, "512 rows of 2,608 bytes is one bank, not " + std::to_string(banks.size()));
    if (banks.size() != 1) return;

    check(file_size(banks[0].path) == book::BANK_BYTES, "the flat bank is not a full 128 MiB");
    check(book::verify_bank(banks[0].path, banks[0].idx, err), "the flat bank folds back whole: " + err);
    const book::Idx& ix = banks[0].idx;
    check(ix.model_id == "img-core-1", "the flat bank says it belongs to " + ix.model_id);
    check(ix.family == "sdxl_core", "the flat bank says it belongs to the " + ix.family + " family");
    check(ix.payload_class == (unsigned char) bankcls::DistillRw,
          "the flat bank is booked as " + std::string(bankcls::name_of(ix.payload_class)));
    check(ix.tier_hint == "nvme", "a cut bank that landed on the SSD is booked on " + ix.tier_hint);
    check(ix.tag == book::tag_from_name("SAFETENSORS_TENSOR"), "the flat bank carries a " +
                                                                   std::string(book::tag_name(ix.tag)) + " tag");
    check(ix.source.path_knob == "${SPLIT128_FLAT}", "the flat bank names " + ix.source.path_knob + " as its source");
    check(ix.source.payload_off == kHead, "the flat bank's payload starts at byte " +
                                              std::to_string(ix.source.payload_off));
    check(ix.source.payload_bytes == payload, "the flat bank's payload is " + std::to_string(ix.source.payload_bytes) +
                                                  " bytes of a " + std::to_string(payload) + " byte body");
    check(ix.source.size == (unsigned long long) file.size(), "the flat bank stamped a source of " +
                                                                  std::to_string(ix.source.size) +
                                                                  " bytes on a file of " +
                                                                  std::to_string(file.size()));

    book::Reader rd;
    if (!rd.open(banks[0].path, err)) {
        check(false, "the flat bank will not open: " + err);
        return;
    }
    long long bad = 0;
    for (long long id = 0; id < kCount; ++id) {
        std::vector<unsigned char> got;
        if (!rd.read_row(id, got, err)) {
            ++bad;
            if (bad == 1) check(false, "the flat bank refuses row " + std::to_string(id) + ": " + err);
            continue;
        }
        const unsigned char* want = body.data() + (std::size_t) id * kWide;
        if (got.size() != kWide || std::memcmp(got.data(), want, kWide) != 0) {
            ++bad;
            if (bad == 1)
                check(false, "the flat bank's row " + std::to_string(id) + " is not the body's own bytes");
        }
    }
    check(bad == 0, "the flat bank answers " + std::to_string(bad) + " of " + std::to_string(kCount) +
                        " rows wrongly");
}

// ------------------------------------------------------------------ the ledger, written and then believed
// A ledger is only worth the day it was written when every line of it still answers. So the cut's own files become
// ledger lines (bank_asset / original_asset), the ledger goes to disk, comes back, and is verified the way a lease
// verifies it: the original re-statted, every bank opened, its index's check value proved and its 128 MiB folded a
// second time. The ceiling it records is the widest bank the cut produced (200), not the number the plan hoped for.
static void ledger_round(const std::string& hdd, const std::string& nvme,
                         const std::vector<cut128::Bank>& by200) {
    std::string err;
    std::vector<tier::Asset> assets;
    tier::Asset orig;
    check(cut128::original_asset("${SPLIT128_HDD}/pool-full-7b.gguf", "hdd", (unsigned char) bankcls::L2Cold,
                                 "GGUF_ROW", false, orig, err),
          "the platter's original becomes a ledger line: " + err);
    assets.push_back(orig);
    for (std::size_t k = 0; k < by200.size(); ++k) {
        tier::Asset a;
        check(cut128::bank_asset("${SPLIT128_NVME}", by200[k], a, err), "a cut bank becomes a ledger line: " + err);
        check(a.tier_hint == "nvme" && a.idx_knob == a.path_knob + book::IDX_SUFFIX && !a.is_gguf(),
              "the cut bank's line is not a cut bank's line");
        assets.push_back(a);
    }

    tier::Manifest m;
    m.model_id = "pool-full-7b";
    m.family = "qwen";
    m.quant = "q8_0";
    m.arch_note = "512 experts, cut at 200 seats a bank";
    m.nvme_knob = "${SPLIT128_NVME}";
    m.hdd_knob = "${SPLIT128_HDD}";
    m.assets = assets;
    m.split.bank_bytes = book::BANK_BYTES;
    m.split.rows_per_bank_max = 200;
    m.split.generated_at = "1700000000";
    m.split.tool_version = cut128::TOOL_VERSION;
    check(m.check(err), "the ledger stands on its own: " + err);

    const std::string manifest = nvme + "/pool-full-7b.manifest";
    check(tier::write_manifest(manifest, m, err), "the ledger is written: " + err);
    tier::Manifest back;
    check(tier::load_manifest(manifest, back, err), "the ledger reads back: " + err);
    check(back.dump() == m.dump(), "the ledger that came back is not the ledger that went in");

    std::size_t banks_seen = 0, rows_seen = 0;
    check(cut128::verify_ledger(back, &banks_seen, &rows_seen, err), "every ledger line still answers: " + err);
    check(banks_seen == by200.size() && rows_seen == 512,
          "the ledger verified " + std::to_string(banks_seen) + " banks and " + std::to_string(rows_seen) +
              " rows, and the cut wrote " + std::to_string(by200.size()) + " banks of 512 rows");

    // Two seats for one expert: the same bank under a second name. This is the one thing no single file can say --
    // each bank is on its own correct, and a lease cannot tell which of the two it filled.
    {
        const std::string leaf = "dup-full-7b.bank128";
        const std::string cp = nvme + "/" + leaf;
        if (copy_whole(by200[0].path, cp, err)) {
            check(copy_whole(by200[0].path + book::IDX_SUFFIX, cp + book::IDX_SUFFIX, err),
                  "a copied bank has to travel with its index: " + err);
            tier::Asset a;
            if (cut128::bank_asset("${SPLIT128_NVME}", by200[0], a, err)) {
                a.path_knob = "${SPLIT128_NVME}/" + leaf;
                a.idx_knob = a.path_knob + book::IDX_SUFFIX;
                tier::Manifest d = m;
                std::vector<tier::Asset> both = assets;
                both.push_back(a);
                d.assets = both;
                std::size_t nb = 0, nr = 0;
                std::string why;
                check(!cut128::verify_ledger(d, &nb, &nr, why), "a row seated twice is not let through");
                want_err(why, "seats row", "the ledger's refusal of a duplicated seat");
            } else {
                check(false, "the copy's ledger line cannot be written: " + err);
            }
        } else {
            check(false, "a bank cannot be copied for the duplicate test: " + err);
        }
    }

    // And the rule header_catalog.py:13 already runs on, in the ledger's own words: an original that moved makes
    // every bank cut from it suspect, because the bytes the bank holds are no longer the bytes the file holds.
    const std::size_t kSmall = 64 * 1024;
    std::vector<unsigned char> small(kSmall);
    for (std::size_t i = 0; i < kSmall; ++i) small[i] = pat(i, 31);
    const std::string moved = hdd + "/moved.gguf";
    check(write_whole(moved, small.data(), small.size(), err), "an archive original is written: " + err);
    tier::Asset mv;
    check(cut128::original_asset("${SPLIT128_HDD}/moved.gguf", "hdd", (unsigned char) bankcls::L2Cold, "GGUF_ROW",
                                 false, mv, err),
          "an untouched original is a ledger line: " + err);
    tier::Manifest one;
    one.model_id = "moved-once";
    one.family = "qwen";
    one.nvme_knob = "${SPLIT128_NVME}";
    one.hdd_knob = "${SPLIT128_HDD}";
    one.assets.push_back(mv);
    one.split.bank_bytes = book::BANK_BYTES;
    one.split.rows_per_bank_max = 1;
    one.split.generated_at = "1700000001";
    one.split.tool_version = cut128::TOOL_VERSION;
    std::size_t nb = 0, nr = 0;
    check(cut128::verify_ledger(one, &nb, &nr, err), "an untouched original answers: " + err);
    check(nb == 0 && nr == 0, "an original is not counted as a bank (" + std::to_string(nb) + " banks, " +
                                  std::to_string(nr) + " rows)");
    {
        const int fd = ::open(moved.c_str(), O_WRONLY | O_APPEND | O_CLOEXEC);
        bool grew = false;
        if (fd >= 0) {
            const unsigned char byte = 0x5a;
            grew = (::write(fd, &byte, 1) == 1);
            ::close(fd);
        }
        check(grew, "the archive original is grown by one byte");
    }
    nb = 0;
    nr = 0;
    check(!cut128::verify_ledger(one, &nb, &nr, err), "an original that moved is caught by its own stamp");
    want_err(err, "the original moved", "the ledger's refusal of a moved original");

    // Step 4b: one ledger answering some rows out of cut banks and the rest out of the original -- the shape a
    // partially cut layer has, and the shape the engine's 24,576 row table is built over (l4_catalog.hpp). The anchor
    // goes on the bank lines, an original carries none, and a row seated twice across the mix is still refused.
    {
        std::string merr;
        // A ledger line for an original carries the source's own size and mtime, so the file has to be there to
        // be booked: 4 KiB of pattern is enough to be an original this desk never reads.
        std::vector<unsigned char> mixb(4096);
        for (std::size_t i = 0; i < mixb.size(); ++i) mixb[i] = pat(i, 17);
        check(write_whole(hdd + "/mixed.gguf", mixb.data(), mixb.size(), merr),
              "the mixed original is written: " + merr);
        tier::Asset orig;
        check(cut128::original_asset("${SPLIT128_HDD}/mixed.gguf", "hdd", (unsigned char) bankcls::L2Cold, "GGUF_ROW",
                                     false, orig, merr),
              "an original beside a cut is a ledger line: " + merr);
        check(orig.row_base == 0, "and an original carries no anchor of its own");
        std::vector<tier::Asset> lines = assets;
        for (std::size_t k = 0; k < lines.size(); ++k)
            if (!lines[k].is_gguf()) lines[k].row_base = 4096;   // this cut answers absolute row 4096 + its own id
        lines.push_back(orig);
        tier::Manifest mix;
        // The banks keep their own index stamps, so the mix answers as the same model: an index that says one model
        // and a ledger that says another is a mismatch, not a second name for the same bytes.
        mix.model_id = m.model_id;
        mix.family = m.family;
        mix.nvme_knob = "${SPLIT128_NVME}";
        mix.hdd_knob = "${SPLIT128_HDD}";
        mix.assets = lines;
        mix.split.bank_bytes = book::BANK_BYTES;
        mix.split.rows_per_bank_max = 200;
        mix.split.generated_at = "1700000002";
        mix.split.tool_version = cut128::TOOL_VERSION;
        check(mix.check(merr), "a mixed bank/original ledger stands on its own: " + merr);
        std::size_t mb = 0, mr = 0;
        const bool mix_ok = cut128::verify_ledger(mix, &mb, &mr, merr);
        check(mix_ok, "the mixed ledger still answers: " + merr);
        check(mb == by200.size() && mr == 512,
              "the mixed ledger verified " + std::to_string(mb) + " banks and " + std::to_string(mr) +
                  " rows: the original line adds neither a bank nor a row");
        const std::string mixfile = nvme + "/mixed-full-7b.manifest";
        check(tier::write_manifest(mixfile, mix, merr), "the mixed ledger is written: " + merr);
        tier::Manifest back2;
        check(tier::load_manifest(mixfile, back2, merr), "the mixed ledger reads back: " + merr);
        check(back2.dump() == mix.dump(), "the mixed ledger that came back is the ledger that went in");
        check(back2.assets.size() == lines.size() && back2.assets[lines.size() - 1].row_base == 0 &&
                  back2.assets[lines.size() - 1].is_gguf(),
              "and the anchors came back on the bank lines, leaving the original unanchored");
        // The same bank named by a second line: each file is on its own correct, and only the ledger can say that two
        // of its lines fill one expert. A row_base anchor does not excuse it -- two lines with the same anchor and the
        // same row ids are two claims on one absolute row, which is the double bookkeeping Step 4 must not leave in.
        {
            std::size_t bank_at = back2.assets.size();
            for (std::size_t k = 0; k < back2.assets.size(); ++k)
                if (!back2.assets[k].is_gguf()) { bank_at = k; break; }
            check(bank_at < back2.assets.size(), "the mix has a bank line to name twice");
            if (bank_at < back2.assets.size()) {
                // (a) the same line written twice: the same bytes booked as two tenants, caught before any file is read.
                tier::Manifest again = back2;
                std::vector<tier::Asset> two = back2.assets;
                two.push_back(back2.assets[bank_at]);
                again.assets = two;
                std::size_t tb = 0, tr = 0;
                std::string why;
                const bool again_ok = cut128::verify_ledger(again, &tb, &tr, why);
                check(!again_ok, "one bank named by two lines is not let through");
                want_err(why, "again", "the mixed ledger's refusal of a line that names one file twice");
                // (b) the same bytes under a second leaf: two files, one expert each side, and the seat check is the
                // only thing that can see it. This is the shape a hand-copied bank leaves behind on a working drive.
                std::string src;
                if (back2.assets[bank_at].bank_path(src, merr)) {
                    const std::string leaf = "mixed-dup-7b.bank128";
                    const std::string cp = nvme + "/" + leaf;
                    if (copy_whole(src, cp, merr) && copy_whole(src + book::IDX_SUFFIX, cp + book::IDX_SUFFIX, merr)) {
                        tier::Asset dup = back2.assets[bank_at];
                        dup.path_knob = "${SPLIT128_NVME}/" + leaf;
                        dup.idx_knob = dup.path_knob + book::IDX_SUFFIX;
                        tier::Manifest twice = back2;
                        std::vector<tier::Asset> both = back2.assets;
                        both.push_back(dup);
                        twice.assets = both;
                        std::size_t ub = 0, ur = 0;
                        std::string why2;
                        const bool twice_ok = cut128::verify_ledger(twice, &ub, &ur, why2);
                        check(!twice_ok, "a row seated twice across a mix is not let through");
                        want_err(why2, "seats row", "the mixed ledger's refusal of a duplicated seat");

                        // (c) the same bytes under a second leaf, but numbered from a different anchor: two lines, two
                        // numbering schemes, two different experts. This is Step 6b's shape on a working drive -- a
                        // crystallized bank that numbers its rows from its own 0, put beside a Step 4 cut anchored far
                        // away -- and the engine resolves both lines (src/l4_catalog.hpp:470 and :505 fill
                        // global_row = asset.row_base + idx_row_id). A verifier that compares the raw ids alone calls
                        // that a double seat and refuses a ledger the engine reads happily.
                        const std::string leaf_far = "mixed-anchor-7b.bank128";
                        const std::string cp_far = nvme + "/" + leaf_far;
                        if (copy_whole(src, cp_far, merr) &&
                            copy_whole(src + book::IDX_SUFFIX, cp_far + book::IDX_SUFFIX, merr)) {
                            tier::Asset far = back2.assets[bank_at];
                            far.path_knob = "${SPLIT128_NVME}/" + leaf_far;
                            far.idx_knob = far.path_knob + book::IDX_SUFFIX;
                            far.row_base = 0;   // every other bank line here answers 4096 plus its own id
                            tier::Manifest anchored = back2;
                            std::vector<tier::Asset> lines_far = back2.assets;
                            lines_far.push_back(far);
                            anchored.assets = lines_far;
                            std::size_t fb = 0, fr = 0;
                            std::string why3;
                            const bool far_ok = cut128::verify_ledger(anchored, &fb, &fr, why3);
                            check(far_ok, "two anchors naming different absolute rows are two seats, not one: " + why3);

                            // (d) and the mirror of it: one absolute row reached from two lines whose own numbering
                            // starts in different places. The raw ids differ here, so only the anchored comparison can
                            // see the collision -- which is the same table the engine builds when it counts a row
                            // claimed twice, and the reason (c) cannot be bought by dropping the anchor altogether.
                            std::size_t bank2_at = back2.assets.size();
                            for (std::size_t k = 0; k < back2.assets.size(); ++k)
                                if (!back2.assets[k].is_gguf() && k != bank_at) { bank2_at = k; break; }
                            check(bank2_at < back2.assets.size(), "the mix has a second bank line to re-anchor");
                            std::string src2;
                            if (bank2_at < back2.assets.size() && back2.assets[bank2_at].bank_path(src2, merr) &&
                                copy_whole(src2, nvme + "/mixed-anchor-nudge-7b.bank128", merr) &&
                                copy_whole(src2 + book::IDX_SUFFIX, nvme + "/mixed-anchor-nudge-7b.bank128" + book::IDX_SUFFIX, merr)) {
                                const std::string leaf_nudge = "mixed-anchor-nudge-7b.bank128";
                                std::string idx_here, idx_there;
                                book::Idx ix_here, ix_there;
                                if (!back2.assets[bank_at].index_path(idx_here, merr) ||
                                    !back2.assets[bank2_at].index_path(idx_there, merr)) {
                                    check(false, "the two bank lines do not name an index to compare: " + merr);
                                } else if (!book::load_idx(idx_here, ix_here, merr) ||
                                           !book::load_idx(idx_there, ix_there, merr)) {
                                    check(false, "the two indexes do not read back: " + merr);
                                } else {
                                    long long lo_here = ix_here.rows[0].row_id, lo_there = ix_there.rows[0].row_id;
                                    for (std::size_t r = 1; r < ix_here.rows.size(); ++r)
                                        if (ix_here.rows[r].row_id < lo_here) lo_here = ix_here.rows[r].row_id;
                                    for (std::size_t r = 1; r < ix_there.rows.size(); ++r)
                                        if (ix_there.rows[r].row_id < lo_there) lo_there = ix_there.rows[r].row_id;
                                    check(lo_here != lo_there,
                                          "the mix's two bank lines number their own rows differently (" +
                                              std::to_string(lo_here) + " and " + std::to_string(lo_there) + ")");
                                    tier::Asset nudge = back2.assets[bank2_at];
                                    nudge.path_knob = "${SPLIT128_NVME}/" + leaf_nudge;
                                    nudge.idx_knob = nudge.path_knob + book::IDX_SUFFIX;
                                    // 4096 is the anchor every other bank line here carries, so this line lands its
                                    // own first row exactly on the row the first bank line already fills.
                                    nudge.row_base = 4096 + lo_here - lo_there;
                                    tier::Manifest landed = back2;
                                    std::vector<tier::Asset> lines_nudge = back2.assets;
                                    lines_nudge.push_back(nudge);
                                    landed.assets = lines_nudge;
                                    std::size_t nb2 = 0, nr2 = 0;
                                    std::string why4;
                                    const bool landed_ok = cut128::verify_ledger(landed, &nb2, &nr2, why4);
                                    check(!landed_ok, "an anchor that lands on a filled row is still a double seat");
                                    want_err(why4, "seats row",
                                             "the anchored refusal of one absolute row reached from two lines");
                                }
                            } else {
                                check(false, "a second bank cannot be copied for the anchored duplicate test: " + merr);
                            }
                        } else {
                            check(false, "a bank cannot be copied for the anchored seat test: " + merr);
                        }
                    } else {
                        check(false, "a bank cannot be copied for the mixed duplicate test: " + merr);
                    }
                } else {
                    check(false, "the mixed bank line does not resolve for the copy: " + merr);
                }
            }
        }
    }
}

// ------------------------------------------------------------------ a shard set named the way an archive names it
// The completeness rule that stands in front of a cut asks a sharded model for its sibling leaves. shard_leaf's stem
// keeps the dash that sat in front of the index digits, so a sibling is spelled with ONE dash: "model-00002-of-
// 00002.gguf". A rule that asked for "model--00002-of-00002.gguf" called every real two-shard model an unfinished
// download -- which is how the promoted CLI refused the mother plan's --dry-run in Step 4b's first pass, on a model
// whose bytes were all there.
static void shard_names(const std::string& dir) {
    const std::string box = dir + "/shards";
    if (!make_dir(box)) {
        check(false, "the shard box is not made");
        return;
    }
    std::string err;
    check(write_whole(box + "/model-00001-of-00002.gguf", (const unsigned char*) "a", 1, err),
          "shard 1 of the box is written: " + err);
    check(write_whole(box + "/model-00002-of-00002.gguf", (const unsigned char*) "b", 1, err),
          "shard 2 of the box is written: " + err);
    check(cut128::shard_set_complete(box + "/model-00001-of-00002.gguf", err),
          "a complete two-shard set is complete: " + err);
    check(cut128::shard_set_complete(box + "/model-00002-of-00002.gguf", err),
          "and complete whichever shard it was asked about: " + err);

    // Take the second shard away: the refusal has to name the leaf that is really missing, with one dash.
    if (::unlink((box + "/model-00002-of-00002.gguf").c_str()) != 0) {
        check(false, "the second shard is not removed for the hole test");
        return;
    }
    check(!cut128::shard_set_complete(box + "/model-00001-of-00002.gguf", err), "a hole still stops the cut");
    want_err(err, "/model-00002-of-00002.gguf", "the hole names the sibling by its real leaf");
    check(err.find("--00002") == std::string::npos, "and the refusal invents no doubled dash: " + err);

    // A leaf that is not a shard set promises nothing, and a set of one is not a set.
    check(write_whole(box + "/plain.gguf", (const unsigned char*) "c", 1, err), "a plain gguf is written: " + err);
    check(cut128::shard_set_complete(box + "/plain.gguf", err), "a leaf that is not a shard set is let through");
    check(write_whole(box + "/solo-00001-of-00001.gguf", (const unsigned char*) "d", 1, err),
          "the only shard of its set is written: " + err);
    check(!cut128::shard_set_complete(box + "/solo-00001-of-00001.gguf", err), "a set of one is refused");
    want_err(err, "a set of one or fewer", "and the refusal says why");

    // The widths come off the leaf itself: a set written "1-of-100" asks for "2-of-100", not for a padded width.
    check(write_whole(box + "/wide-1-of-100.gguf", (const unsigned char*) "e", 1, err),
          "a narrow-width shard is written: " + err);
    check(!cut128::shard_set_complete(box + "/wide-1-of-100.gguf", err), "99 of its siblings are a hole");
    want_err(err, "/wide-2-of-100.gguf", "and the first hole keeps the leaf's own width");
}

// ------------------------------------------------------------------ what a cut is not allowed to do
// Each refusal below is a cut that would otherwise ship a bank of plausible bytes. They are checked before a single
// byte is written, so every one of them also proves the desk left nothing behind: no bank, no index, no half file.
struct FewRows {
    long long stop_at = 0;
    static bool read_at(const void* handle, long long row_id, char* dst, std::size_t n) {
        const FewRows* self = (const FewRows*) handle;
        if (row_id >= self->stop_at) return false;
        std::memset(dst, 0x33, n);
        return true;
    }
    book::Gather gather() const {
        book::Gather g;
        g.handle = this;
        g.read = &read_at;
        return g;
    }
};

static cut128::CutIn base_cut(const std::string& out_dir, long long count, std::size_t row_bytes) {
    cut128::CutIn in;
    in.family = "sdxl_core";
    in.model_id = "refuse-1";
    in.tag = "SAFETENSORS_TENSOR";
    in.payload_class = (unsigned char) bankcls::ImgCoreRo;
    in.source.file_format = "safetensors";
    in.source.path_knob = "${SPLIT128_FLAT}";
    in.source.payload_off = kHead;
    in.source.payload_bytes = (unsigned long long) count * row_bytes;
    in.source.dtype = "f32";
    in.out_dir = out_dir;
    in.asset_prefix = "refuse-1";
    std::vector<cut128::RowPlan> rows;
    for (long long k = 0; k < count; ++k) {
        cut128::RowPlan r;
        r.row_id = k;
        r.p = (unsigned long long) k * row_bytes;
        r.n = row_bytes;
        rows.push_back(r);
    }
    in.rows = rows;
    return in;
}

static void refusals(const std::string& hdd, const std::string& nvme, const Model& m0, long long nexp0) {
    const std::size_t kWide = 2608;
    std::vector<cut128::Bank> banks;
    std::string why;

    // pack_rows, on its own: no rows, a row that is not ahead, and a row wider than a bank.
    {
        std::vector<std::vector<cut128::RowPlan>> out;
        std::vector<cut128::RowPlan> none;
        check(!cut128::pack_rows(none, 0, out, why), "a cut with no rows is refused");
        want_err(why, "lists no rows", "pack_rows on an empty row table");
        cut128::RowPlan a;
        a.row_id = 4;
        a.n = 64;
        cut128::RowPlan b;
        b.row_id = 4;
        b.n = 64;
        std::vector<cut128::RowPlan> twice = {a, b};
        check(!cut128::pack_rows(twice, 0, out, why), "a row asked for twice is refused");
        want_err(why, "not ahead of row", "pack_rows on rows out of order");
        cut128::RowPlan fat;
        fat.row_id = 0;
        fat.n = book::BANK_BYTES + 1;
        std::vector<cut128::RowPlan> one_fat = {fat};
        check(!cut128::pack_rows(one_fat, 0, out, why), "a row wider than a bank is refused");
        want_err(why, "does not cross a bank", "pack_rows on an oversized row");
    }

    // The flat range on its own: a row no bank can hold, and a range that runs past the payload.
    {
        cut128::FlatRows f;
        f.first_row = 0;
        f.first_off = 0;
        f.row_bytes = book::BANK_BYTES + 1;
        f.count = 1;
        f.dtype = "f32";
        check(!f.check(why), "a flat row wider than a bank is refused");
        want_err(why, "more than one bank", "FlatRows::check on an oversized row");
        f.row_bytes = kWide;
        f.count = 512;
        check(!f.fits((unsigned long long) kWide * 511, why), "a flat range past the payload is refused");
        want_err(why, "of a payload of", "FlatRows::fits past the payload");
        f.first_off = (unsigned long long) kWide * 511;
        f.count = 1;
        check(f.fits((unsigned long long) kWide * 512, why),
              "a range that ends on the payload's last byte is allowed");
        f.first_off = (unsigned long long) kWide * 512;
        check(!f.fits((unsigned long long) kWide * 512, why), "a range that starts past the payload is refused");
        want_err(why, "of a payload of", "FlatRows::fits at the payload's edge");
    }

    // cut_banks' own gate, one field at a time.
    {
        static const char* kNeedles[] = {"not in the dictionary", "no base to add itself to", "exactly ${NAME}",
                                        "empty payload range", "has to name the dtype", "ends in a separator",
                                        "names a directory", "half a gather", "below zero", "lists no rows"};
        cut128::CutIn v = base_cut(nvme, 8, kWide);
        std::vector<cut128::CutIn> bad;
        {
            cut128::CutIn c = v;
            c.tag = "MYSTERY_TAG";
            bad.push_back(c);
        }
        {
            cut128::CutIn c = v;
            c.tag = "LOWRANK_DELTA";
            bad.push_back(c);
        }
        {
            cut128::CutIn c = v;
            c.source.path_knob = "${SPLIT128_FLAT}/inside";
            bad.push_back(c);
        }
        {
            cut128::CutIn c = v;
            c.source.payload_bytes = 0;
            bad.push_back(c);
        }
        {
            cut128::CutIn c = v;
            c.source.dtype.clear();
            bad.push_back(c);
        }
        {
            cut128::CutIn c = v;
            c.out_dir = nvme + "/";
            bad.push_back(c);
        }
        {
            cut128::CutIn c = v;
            c.asset_prefix = "refuse/1";
            bad.push_back(c);
        }
        {
            cut128::CutIn c = v;
            c.gather.handle = (const void*) &v;
            bad.push_back(c);
        }
        {
            cut128::CutIn c = v;
            c.first_bank_index = -1;
            bad.push_back(c);
        }
        {
            cut128::CutIn c = v;
            c.rows.clear();
            bad.push_back(c);
        }
        for (std::size_t k = 0; k < bad.size(); ++k) {
            banks.clear();
            check(!cut128::cut_banks(bad[k], banks, why),
                  "refusal " + std::to_string(k) + " (" + kNeedles[k] + ") was let through");
            want_err(why, kNeedles[k], "refusal " + std::to_string(k));
        }
        check(count_with_suffix(nvme, ".bank128.new") == 0, "a refused cut leaves a half-written bank behind");
    }

    // A ${NAME} that resolves somewhere else than the directory the tool wrote into. This is the accident a ledger
    // cannot see from its own strings: the knobs say SSD, the bytes went to the platter.
    {
        check(!cut128::knob_matches_dir("${SPLIT128_HDD}", nvme, why), "${HDD} matches the SSD directory anyway");
        want_err(why, "different directories", "knob_matches_dir across two drives");
        check(cut128::knob_matches_dir("${SPLIT128_NVME}", nvme, why), "${NVME} does not match the SSD: " + why);
    }

    // The mapping's two refusals: a hole in the row numbering, and a tensor that leaves the file.
    {
        const std::string file = hdd + "/pool-narrow-7b.gguf";
        cut128::GgufRows gr;
        std::string err;
        if (!gr.open(file, err)) {
            check(false, "the mapping refuses the model file: " + err);
        } else {
            efill::GeoIn gi;
            gi.ff0 = 96;
            gi.ff1 = 128;
            gi.min_experts = nexp0;
            gi.gate = {gr.base() + m0.gate_off, m0.gate.size(), 1, kFF, kFF, nexp0, (std::size_t) kRbGu};
            gi.up = {gr.base() + m0.up_off, m0.up.size(), 1, kFF, kFF, nexp0, (std::size_t) kRbGu};
            gi.down = {gr.base() + m0.down_off, m0.down.size(), 1, kFF, kNout, nexp0, kSrcRowDn};
            gi.dn_block = 32;
            gi.dn_type_bytes = (std::size_t) kTiBytes;
            check(gr.add_group(0, gi, why), "the first group is added: " + why);
            check(!gr.add_group(5, gi, why), "a group that starts before the last one ends is accepted");
            want_err(why, "without a gap", "add_group across a hole in the row numbers");
            efill::GeoIn past = gi;
            past.gate.p = gr.base() + m0.bytes.size();
            check(!gr.add_group(nexp0, past, why), "a gate tensor outside the mapping is accepted");
            want_err(why, "does not hold", "add_group with a tensor outside the mapping");
            gr.close();
            check(gr.groups() == 0 && gr.base() == nullptr, "close() leaves a group behind");
        }
    }

    // And the mid-cut refusal: a gather that stops answering partway. The banks finished before it are the cutter's
    // business, and the bank that did not finish leaves neither a half file nor an index without a bank.
    {
        FewRows few;
        few.stop_at = 100;
        cut128::CutIn in = base_cut(nvme, 512, kWide);
        in.model_id = "cut-died-7b";
        in.asset_prefix = "cut-died-7b";
        in.rows_per_bank_max = 100;
        in.gather = few.gather();
        const std::size_t banks_before = count_with_suffix(nvme, ".bank128");
        const std::size_t idx_before = count_with_suffix(nvme, ".idx");
        banks.clear();
        check(!cut128::cut_banks(in, banks, why), "a gather that stops answering is accepted");
        want_err(why, "stopped at", "cut_banks when the gather gives out");
        check(count_with_suffix(nvme, ".bank128.new") == 0, "a cut that died leaves a .new behind");
        check(count_with_suffix(nvme, ".idx") == count_with_suffix(nvme, ".bank128"),
              "a cut that died leaves an index beside no bank");
        check(count_with_suffix(nvme, ".bank128") == banks_before + 1,
              "the finished bank before the refusal is not accounted for");
        check(idx_before == count_with_suffix(nvme, ".idx") - 1, "the finished bank has no index of its own");
    }
}

// ------------------------------------------------------------------ L5 -> L4, and the gate in front of it
// The one copy an archive is allowed. It folds the bytes twice (once while copying, once from the renamed file),
// leaves the platter's original where it was, and asks the route gate before opening anything. The gate is the whole
// of design 3.3 turned into a table a desk test can enumerate: an archive answers to catalog / split / promote, and
// neither a decode miss nor a prefill batch reaches for it.
static void promote_road(const std::string& hdd, const std::string& nvme, std::size_t src_bytes) {
    std::string err;

    // The route table, route by route.
    {
        std::string why;
        check(!tier::route_allows(tier::RouteDecodeHot, tier::TierHdd, true, why),
              "a decode miss is let onto the platter even with the pages back");
        want_err(why, "promoted", "route_allows(decode_hot, hdd, pages back)");
        check(!tier::route_allows(tier::RouteDecodeHot, tier::TierHdd, false, why),
              "a decode miss is let onto the platter without the pages back");
        want_err(why, "promoted", "route_allows(decode_hot, hdd, no promise)");
        check(!tier::route_allows(tier::RoutePrefillBatch, tier::TierHdd, true, why),
              "a prefill batch is let onto the platter with the pages back");
        want_err(why, "does not open the platter", "route_allows(prefill_batch, hdd, pages back)");
        check(!tier::route_allows(tier::RoutePrefillBatch, tier::TierHdd, false, why),
              "a prefill batch is let onto the platter without the pages back");
        want_err(why, "does not open the platter", "route_allows(prefill_batch, hdd, no promise)");
        check(tier::route_allows(tier::RouteCatalog, tier::TierHdd, false, why),
              "the catalog is refused the archive: " + why);
        check(tier::route_allows(tier::RouteSplit, tier::TierHdd, false, why),
              "the cutter is refused the archive: " + why);
        check(tier::route_allows(tier::RoutePromote, tier::TierHdd, false, why),
              "the promotion is refused the archive: " + why);
        for (int r = 0; r < (int) tier::RouteCount; ++r)
            check(tier::route_allows((unsigned char) r, tier::TierNvme, r >= tier::RoutePrefillBatch, why),
                  "the SSD refuses route " + std::to_string(r));
        check(!tier::route_allows(tier::RouteDecodeHot, (unsigned char) 9, false, why), "an unknown tier is accepted");
        check(!tier::route_allows((unsigned char) 9, tier::TierHdd, false, why), "an unknown route is accepted");
    }

    // The copy itself, and the refusals around it.
    {
        cut128::PromoteIn in;
        in.src_path = hdd + "/pool-full-7b.gguf";
        in.dst_dir = nvme;
        in.name = "promoted.gguf";
        in.src_tier = (unsigned char) tier::TierHdd;
        cut128::Promoted got;
        check(cut128::promote_copy(in, got, err), "the archive is promoted onto the SSD: " + err);
        check(got.path == nvme + "/promoted.gguf", "the promoted file landed at " + got.path);
        check(file_size(got.path) == (unsigned long long) src_bytes,
              "the promoted file is " + std::to_string(file_size(got.path)) + " bytes of a " +
                  std::to_string(src_bytes) + " byte original");
        check(file_size(in.src_path) == (unsigned long long) src_bytes,
              "a copy ate the platter's original: " + std::to_string(file_size(in.src_path)) + " bytes left");
        check(got.mtime_ns != 0, "the promoted file records no mtime");
        unsigned long long crc = 0, size = 0;
        check(cut128::fold_file(got.path, crc, size, err), "the promoted file folds: " + err);
        check(crc == got.crc64 && size == got.size, "the second fold disagrees with the copy's own");

        cut128::PromoteIn bad = in;
        bad.name = "two/leaves";
        check(!cut128::promote_copy(bad, got, err), "a promote that names a path is accepted");
        want_err(err, "not one file inside a directory", "promote_copy with a name that holds a separator");
        bad = in;
        bad.dst_dir = nvme + "/";
        check(!cut128::promote_copy(bad, got, err), "a promote into a path is accepted");
        want_err(err, "ends in a separator", "promote_copy with a trailing separator");
        bad = in;
        bad.src_tier = (unsigned char) 9;
        check(!cut128::promote_copy(bad, got, err), "a promote from an unknown tier is accepted");
        check(count_with_suffix(nvme, ".part") == 0, "a refused promote leaves a .part behind");
    }
}

// ------------------------------------------------------------------ the same cut, reached through a plan
// The CLI is a plan document and eight calls; the desk walks the same two roads here so a mistake in the document's
// shape -- a key the plan does not have, both roads named at once, a payload the flat range runs out of -- is caught
// before it becomes a tool that ships nothing. The groups road also carries its original in the ledger, which is how
// an operator is supposed to be able to tell where a bank's bytes came from a year later.
static std::string tensor_json(const char* name, unsigned long long off, unsigned long long bytes, long long ne0,
                               long long ne1, long long ne2, unsigned long long row_bytes) {
    std::string s = std::string("\"") + name + "\":{\"off\":" + std::to_string(off);
    s += ",\"bytes\":" + std::to_string(bytes) + ",\"type\":1";
    s += ",\"ne0\":" + std::to_string(ne0) + ",\"ne1\":" + std::to_string(ne1) + ",\"ne2\":" + std::to_string(ne2);
    s += ",\"row_bytes\":" + std::to_string(row_bytes) + "}";
    return s;
}

// One field, edited once. Each refusal below changes a single key of the same good text, and the width of the
// change comes from the needle itself rather than from a length counted by hand.
static std::string swap_once(const std::string& hay, const std::string& needle,
                             const std::string& repl, bool& ok) {
    const std::size_t at = hay.find(needle);
    ok = (at != std::string::npos);
    if (!ok)
        return hay;
    std::string out = hay;
    return out.replace(at, needle.size(), repl);
}

static void plan_text(const std::string& hdd, const std::string& nvme, const Model& m0, long long nexp0) {
    const std::size_t kWide = 2608;
    const long long kCount = 512;
    std::string err;

    std::string js = "{";
    js += "\"model_id\":\"plan-flat-core\",\"family\":\"sdxl_core\",\"payload_class\":\"DISTILL_RW\",";
    js += "\"format_tag\":\"SAFETENSORS_TENSOR\",\"dirty\":false,\"rows_per_bank_max\":0,";
    js += "\"first_bank_index\":0,\"out_knob\":\"${SPLIT128_NVME}\",\"asset_prefix\":\"plan-flat-core\",";
    js += "\"source\":{\"file_format\":\"safetensors\",\"path_knob\":\"${SPLIT128_FLAT}\",\"payload_off\":" +
          std::to_string(kHead) + ",\"payload_bytes\":" + std::to_string((unsigned long long) kCount * kWide) +
          ",\"dtype\":\"f32\"},";
    js += "\"manifest\":{\"path\":\"" + nvme + "/plan-flat-core.manifest\",\"nvme_knob\":\"${SPLIT128_NVME}\","
          "\"hdd_knob\":\"${SPLIT128_HDD}\",\"quant\":\"f32\",\"arch_note\":\"a flat core, cut from text\"},";
    js += "\"flat\":{\"first_row\":0,\"first_off\":0,\"row_bytes\":" + std::to_string(kWide) + ",\"count\":512,"
          "\"dtype\":\"f32\"}}";

    cut128::Plan p;
    check(p.from_json(js, err), "the flat plan is read: " + err);
    std::vector<cut128::RowPlan> rows;
    check(p.rows(rows, err), "the flat plan's rows answer: " + err);
    check(rows.size() == (std::size_t) kCount && rows[0].p == 0 && rows[1].p == kWide &&
              rows[kCount - 1].p == (unsigned long long) (kCount - 1) * kWide,
          "the flat plan's rows are not its flat range (" + std::to_string(rows.size()) + " rows)");

    std::string out_dir;
    check(book::resolve_knob(p.out_knob, out_dir, err), "the plan's out_knob resolves: " + err);
    check(cut128::knob_matches_dir(p.out_knob, nvme, err), "the plan's out_knob is not the SSD it writes: " + err);

    cut128::CutIn in;
    check(p.cut_in(out_dir, book::Gather(), rows, in, err), "the flat plan becomes a cut: " + err);
    std::vector<cut128::Bank> banks;
    check(cut128::cut_banks(in, banks, err), "the flat plan's cut runs: " + err);
    tier::Manifest man;
    check(p.ledger(banks, {}, man, err), "the flat plan's ledger stands: " + err);
    check(man.split.rows_per_bank_max == (int) kCount,
          "the ledger's ceiling is " + std::to_string(man.split.rows_per_bank_max) + " and the bank holds " +
              std::to_string(kCount));
    check(man.split.tool_version == cut128::TOOL_VERSION, "the ledger does not say which tool cut it");
    check(!man.split.generated_at.empty(), "the ledger says nothing about when it was cut");
    check(tier::write_manifest(p.manifest.path, man, err), "the flat plan's ledger is written: " + err);
    tier::Manifest back;
    check(tier::load_manifest(p.manifest.path, back, err), "the flat plan's ledger reads back: " + err);
    std::size_t nb = 0, nr = 0;
    check(cut128::verify_ledger(back, &nb, &nr, err), "the flat plan's ledger answers: " + err);
    check(nb == banks.size() && nr == (std::size_t) kCount,
          "the flat plan's ledger verified " + std::to_string(nb) + " banks and " + std::to_string(nr) + " rows");

    // The groups road: one layer as the loader describes it, with its original kept in the ledger beside the banks.
    const std::string gguf = hdd + "/pool-narrow-7b.gguf";
    std::string tg = "{";
    tg += "\"model_id\":\"plan-mapped-7b\",\"family\":\"qwen\",\"payload_class\":\"COLD_STREAM\",";
    tg += "\"format_tag\":\"GGUF_ROW\",\"dirty\":false,\"rows_per_bank_max\":0,";
    tg += "\"first_bank_index\":0,\"out_knob\":\"${SPLIT128_NVME}\",\"asset_prefix\":\"plan-mapped-7b\",";
    tg += "\"source\":{\"file_format\":\"gguf\",\"path_knob\":\"${SPLIT128_POOL0}\",\"payload_off\":" +
          std::to_string(kHead) + ",\"payload_bytes\":" + std::to_string(m0.payload_bytes) + ",\"dtype\":\"q4_k\"},";
    tg += "\"manifest\":{\"path\":\"" + nvme + "/plan-mapped-7b.manifest\",\"nvme_knob\":\"${SPLIT128_NVME}\","
          "\"hdd_knob\":\"${SPLIT128_HDD}\",\"quant\":\"q4_k\",\"arch_note\":\"512 experts, one mapped layer\","
          "\"include_original\":true,\"original_knob\":\"${SPLIT128_HDD}/pool-narrow-7b.gguf\","
          "\"original_tier\":\"hdd\",\"original_resident\":false},";
    tg += "\"groups\":[{\"first_row\":0,\"ff0\":96,\"ff1\":128,\"dn_block\":32,\"dn_type_bytes\":" +
          std::to_string(kTiBytes) + ",\"min_experts\":" + std::to_string(nexp0) + "," +
          tensor_json("gate", m0.gate_off, m0.gate.size(), kFF, kFF, nexp0, kRbGu) + "," +
          tensor_json("up", m0.up_off, m0.up.size(), kFF, kFF, nexp0, kRbGu) + "," +
          tensor_json("down", m0.down_off, m0.down.size(), kFF, kNout, nexp0, kSrcRowDn) + "}]}";

    cut128::Plan gp;
    check(gp.from_json(tg, err), "the mapped plan is read: " + err);
    check(!gp.has_flat && gp.groups.size() == 1, "the mapped plan is not a one-group plan");
    cut128::GgufRows gr;
    if (gr.open(gguf, err)) {
        check(gp.add_groups(gr, err), "the mapped plan's group is added: " + err);
        check(gr.groups() == 1 && gr.rows() == (std::size_t) nexp0,
              "the mapped plan's group answers " + std::to_string(gr.rows()) + " rows of " + std::to_string(nexp0));
        std::vector<cut128::RowPlan> grows;
        check(gp.gguf_rows(gr, grows, err), "the mapped plan's rows answer: " + err);
        check(grows.size() == (std::size_t) nexp0 && grows[0].n == 652,
              "the mapped plan's rows are not the layer's (" + std::to_string(grows.size()) + " rows)");
        cut128::CutIn cin;
        check(gp.cut_in(nvme, gr.gather(), grows, cin, err), "the mapped plan becomes a cut: " + err);
        std::vector<cut128::Bank> gb;
        check(cut128::cut_banks(cin, gb, err), "the mapped plan's cut runs: " + err);
        tier::Asset orig;
        check(gp.original_line(orig, err), "the mapped plan's original is a ledger line: " + err);
        check(orig.is_gguf() && orig.tier_hint == "hdd" && orig.format_tag == "GGUF_ROW",
              "the original's line is not an original's line");
        tier::Manifest gm;
        std::vector<tier::Asset> origs = {orig};
        check(gp.ledger(gb, origs, gm, err), "the mapped plan's ledger stands: " + err);
        check(gm.assets.size() == gb.size() + 1,
              "the ledger holds " + std::to_string(gm.assets.size()) + " lines for " +
                  std::to_string(gb.size()) + " banks and an original");
        check(tier::write_manifest(gp.manifest.path, gm, err), "the mapped plan's ledger is written: " + err);
        tier::Manifest gback;
        check(tier::load_manifest(gp.manifest.path, gback, err), "the mapped plan's ledger reads back: " + err);
        std::size_t gnb = 0, gnr = 0;
        check(cut128::verify_ledger(gback, &gnb, &gnr, err), "the mapped plan's ledger answers: " + err);
        check(gnb == gb.size() && gnr == (std::size_t) nexp0,
              "the mapped ledger verified " + std::to_string(gnb) + " banks and " + std::to_string(gnr) + " rows");

        // And the bytes: a plan that cuts 512 rows has to answer the definition of three of them, chosen at the ends
        // and the middle of the range where an off-by-one would show up.
        if (!gb.empty()) {
            const long long kPick[3] = {0, nexp0 / 2, nexp0 - 1};
            book::Reader rd;
            if (rd.open(gb[0].path, err)) {
                for (std::size_t k = 0; k < 3; ++k) {
                    std::vector<unsigned char> got;
                    if (!rd.read_row(kPick[k], got, err)) {
                        check(false, "the mapped bank refuses row " + std::to_string(kPick[k]) + ": " + err);
                        continue;
                    }
                    const std::vector<unsigned char> want = expect_row(m0, 96, 128, kPick[k]);
                    check(got.size() == want.size() && std::memcmp(got.data(), want.data(), want.size()) == 0,
                          "the mapped bank's row " + std::to_string(kPick[k]) + " is not the loader's row");
                }
            } else {
                check(false, "the mapped bank will not open: " + err);
            }
        }
    } else {
        check(false, "the mapped plan cannot open its model file: " + err);
    }

    // The plan's own refusals. Each one edits a single field out of the good text above, so what comes back names
    // the field rather than an accident of where a hand-counted length happened to land.
    {
        std::string why;
        bool hit = false;

        // A key the plan does not have.
        std::string one = js;
        one.insert(one.size() - 1, ",\"extra\":1");
        check(!cut128::Plan().from_json(one, why), "a plan with a key nobody asked for is read");

        // Both roads at once: a groups list beside the flat range. Its members are never looked at, because the
        // plan refuses the shape before it reads either road.
        std::string both = js;
        both.insert(both.size() - 1, ",\"groups\":[{}]");
        check(!cut128::Plan().from_json(both, why), "a plan that names both roads is read");
        want_err(why, "both a flat range and groups", "a plan with both roads");

        // Neither road.
        const std::size_t flat_at = js.find(",\"flat\":{");
        check(flat_at != std::string::npos, "the flat plan names a flat range");
        check(!cut128::Plan().from_json(js.substr(0, flat_at) + "}", why), "a plan with no rows at all is read");
        want_err(why, "neither a flat range nor groups", "a plan with no road");

        // A tenant the tier cannot hold bytes on.
        const std::string cls =
            swap_once(js, "\"payload_class\":\"DISTILL_RW\"", "\"payload_class\":\"NOT_A_TENANT\"", hit);
        check(hit, "the flat plan names its tenant");
        check(!cut128::Plan().from_json(cls, why), "a plan that names a stranger tenant is read");
        want_err(why, "not a tenant", "a plan with an unknown payload_class");

        // A tag nobody defined.
        const std::string tag =
            swap_once(js, "\"format_tag\":\"SAFETENSORS_TENSOR\"", "\"format_tag\":\"MYSTERY_TAG\"", hit);
        check(hit, "the flat plan names its tag");
        check(!cut128::Plan().from_json(tag, why), "a plan that names a stranger tag is read");
        want_err(why, "not in the dictionary", "a plan with an unknown format_tag");

        // An out_knob that is a bare path rather than a knob.
        const std::string knob =
            swap_once(js, "\"out_knob\":\"${SPLIT128_NVME}\"", "\"out_knob\":\"" + nvme + "\"", hit);
        check(hit, "the flat plan names its out knob");
        check(!cut128::Plan().from_json(knob, why), "a plan that writes to a bare path is read");
        want_err(why, "exactly ${NAME}", "a plan whose out_knob is a path");

        // A seat ceiling below zero.
        const std::string seats = swap_once(js, "\"rows_per_bank_max\":0", "\"rows_per_bank_max\":-4", hit);
        check(hit, "the flat plan names its seat ceiling");
        check(!cut128::Plan().from_json(seats, why), "a plan with a negative seat ceiling is read");
        want_err(why, "below zero", "a plan with rows_per_bank_max below zero");

        // A flat range that runs off the end of the payload its own source names.
        const std::string wide =
            swap_once(js, "\"count\":512,\"dtype\":\"f32\"", "\"count\":513,\"dtype\":\"f32\"", hit);
        check(hit, "the flat plan names its row count");
        check(!cut128::Plan().from_json(wide, why), "a plan whose rows run past its payload is read");
        want_err(why, "of a payload of", "a plan whose flat range leaves the payload");
    }
}

// ------------------------------------------------------------------ the desk
static int wipe(const char* path, const struct stat*, int, struct FTW*) {
    if (::unlink(path) == 0) return 0;
    return (::rmdir(path) == 0) ? 0 : -1;
}

int main() {
    const std::string dir = scratch();
    if (dir.empty()) {
        std::printf("FAIL: no scratch directory to cut into\n");
        return 1;
    }
    const std::string nvme = dir + "/nvme";
    const std::string hdd = dir + "/hdd";
    if (!make_dir(nvme) || !make_dir(hdd)) {
        std::printf("FAIL: no nvme and hdd directories under %s\n", dir.c_str());
        return 1;
    }
    if (::setenv("SPLIT128_NVME", nvme.c_str(), 1) != 0 || ::setenv("SPLIT128_HDD", hdd.c_str(), 1) != 0) {
        std::printf("FAIL: the two drives are not published as knobs\n");
        return 1;
    }

    std::vector<Model> models(4);
    std::vector<std::vector<cut128::Bank>> single(4), by200(4);
    cut_pools(hdd, nvme, models, single, by200);
    flat_road(hdd, nvme);
    if (by200[3].size() == 3) ledger_round(hdd, nvme, by200[3]);
    refusals(hdd, nvme, models[0], 512);
    promote_road(hdd, nvme, models[3].bytes.size());
    plan_text(hdd, nvme, models[0], 512);
    shard_names(dir);

    // Whatever passed or failed, no half file is left behind and no index sits beside a bank that is not there.
    check(count_with_suffix(nvme, ".new") == 0, "a .new outlives the cut that wrote it");
    check(count_with_suffix(nvme, ".part") == 0, "a .part outlives the promote that wrote it");
    check(count_with_suffix(nvme, ".bank128") == count_with_suffix(nvme, ".idx"),
          std::to_string(count_with_suffix(nvme, ".bank128")) + " banks and " +
              std::to_string(count_with_suffix(nvme, ".idx")) + " indexes do not agree");
    check(count_with_suffix(nvme, ".manifest") == 4,
          "the desk wrote " + std::to_string(count_with_suffix(nvme, ".manifest")) + " ledgers, not 4");

    if (!fails) {
        ::nftw(dir.c_str(), wipe, 8, FTW_DEPTH | FTW_PHYS);
        ::rmdir(dir.c_str());
    } else {
        std::printf("the wreckage stays in %s\n", dir.c_str());
    }

    std::printf("bank_split_test: %s (%d failures)\n", fails ? "FAILED" : "ok", fails);
    return fails ? 1 : 0;
}
