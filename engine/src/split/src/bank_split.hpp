//  The cutter, the copy and the ledger's other half: what has to happen OFF the hot path before a 128 MiB bank can
//  be leased, and what has to be true of a ledger before a lease is granted (design 3.1, 3.2, 3.3, 3.5) -- on the CPU
//  alone, with no CUDA anywhere.
//
//  src/bank128.hpp writes one bank and reads it back. It deliberately knows nothing about where rows come from, and
//  this header is where that knowledge lives:
//
//    - pack_rows() decides which rows share a bank. The rule is the arena's: a row never crosses a bank, so a layer
//      whose 512 rows are wider than slot_bytes cuts into several banks and every one of them is still a bank of
//      exactly 128 MiB (the sub-batch shape prefill.cu and l2_pf.cu already stream against);
//    - a flat range needs no loader (FlatRows): one safetensors tensor, or one array of equal rows, is a range and a
//      length, so the builder preads it. A GGUF expert row is three spans, so GgufRows answers it through
//      expert_fill::fill_row() -- the same call, from the same geometry, the engine makes on the hot path. A bank cut
//      that way holds the bytes the loader would have packed, by construction rather than by a second copy of the
//      arithmetic that could drift;
//    - the ledger is written from what was actually cut (bank_asset / original_asset) and then re-read the way a
//      lease is granted (verify_ledger): every original still the size it was, every bank still answering its own
//      index, ledger and index agreeing, and no row of the model sitting in two banks at once.
//
//  L5 is where an archive sleeps, and the hot path may not touch it (3.3). promote_copy() is the one copy that moves
//  an original from the platter onto the SSD: it asks the tier gate before it opens anything, it writes a .part and
//  renames, and it reads the finished file back and folds the check value a second time -- so "promoted" means the
//  bytes on the SSD are the bytes the archive had, not the bytes the copy hoped to write. The original stays where
//  it is: the platter is the archive, and an archive that loses its originals on a copy is not an archive.
//
//  Like the two headers it builds on, everything answers through bool plus a one-line err the caller can print, and a
//  false return leaves its output object exactly as it was found -- a caller that already holds a good ledger, a good
//  plan or a good bank list keeps it.
#pragma once

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <cerrno>
#include <string>
#include <vector>

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include "bank128.hpp"
#include "expert_fill.hpp"
#include "tier_catalog.hpp"

namespace fnx {
namespace split128 {

// One dictionary for everything a bank carries: the classes and the tier words are the arena's and the catalog's, and
// the row geometry is the loader's. A second copy of any of them is a second opinion, and the second opinion is the
// one that is wrong.
namespace book = fnx::bank128;
namespace tier = fnx::tier;
namespace exp = fnx::expert_fill;
namespace bankcls = fnx::l2::bankcls;

// Written into every ledger this tool makes (3.2's split.tool_version). A re-cut with different arithmetic is a
// different tool version, and an operator comparing two ledgers of one model can see that without reading either.
inline constexpr const char* TOOL_VERSION = "strata-split128-1";

// ------------------------------------------------------------------ one row, said before anybody reads it
// The cut's unit, and the unit a plan talks about. `p` is where the row's first byte sits inside the source's payload
// range and `n` how many bytes the row is; for a gathered cut `p` is only where the first of its spans sits, because
// three spans have no single range -- which is exactly why a gathered build asks a reader instead of a pread.
struct RowPlan {
    long long row_id = -1;
    unsigned long long p = 0;
    std::size_t n = 0;
    std::string dtype;
    std::string quant;
};

// Which rows share a bank. Greedy, in row order, and the only two ceilings are the arena's: the bytes of one bank,
// and (when the plan names one) how many rows a bank may hold. A row is never split to make a bank fit -- if it did,
// a reader holding one bank would hold half a weight, and the half is the kind of wrong number a quantized model
// cannot hear about. So a layer wider than one bank becomes several banks of the same model, which is the shape the
// prefill sub-batch already walks, and a row wider than a bank is a refusal rather than a layer nobody can lease.
//
// rows_per_bank_max <= 0 means "no row ceiling, only the byte bound". A ledger still records a ceiling (3.2 requires
// one), so the tool writes down the largest number of rows that actually landed in a bank; that number is what a
// reader needs to size a window, and it is never a number the cut did not do.
inline bool pack_rows(const std::vector<RowPlan>& rows, int rows_per_bank_max,
                      std::vector<std::vector<RowPlan>>& out, std::string& err) {
    if (rows.empty()) {
        err = "a cut lists no rows: a bank with no rows in it is an empty file, not an asset";
        return false;
    }
    std::vector<std::vector<RowPlan>> banks;
    std::vector<RowPlan> bank;
    std::size_t used = 0;
    long long at_id = -1;
    for (std::size_t k = 0; k < rows.size(); ++k) {
        const RowPlan& r = rows[k];
        const std::string what = "row " + std::to_string(r.row_id);
        if (r.row_id <= at_id) {
            err = "a cut asked for " + what + ", which is not ahead of row " + std::to_string(at_id) +
                  ": rows are cut in row order, and a bank's table is written in the order it filled";
            return false;
        }
        at_id = r.row_id;
        if (r.n == 0) {
            err = what + " has no bytes: an empty row would take a seat in a bank and answer nothing";
            return false;
        }
        if (r.n > book::BANK_BYTES) {
            err = what + " is " + std::to_string(r.n) + " bytes, more than one bank of " +
                  std::to_string(book::BANK_BYTES) + " holds, and a row does not cross a bank";
            return false;
        }
        const bool full_bytes = (used + r.n > book::BANK_BYTES);
        const bool full_seats = (rows_per_bank_max > 0 && (int) bank.size() >= rows_per_bank_max);
        if (!bank.empty() && (full_bytes || full_seats)) {
            banks.push_back(bank);
            bank.clear();
            used = 0;
        }
        used += r.n;
        bank.push_back(r);
    }
    if (!bank.empty()) banks.push_back(bank);
    out = banks;
    return true;
}

// The rows a bank gets cut out of when they are one flat range: a safetensors tensor, or any array of equal rows laid
// end to end. This is the cheapest cut there is -- no gather, no loader, one pread per row -- and it is why the
// contract has room for models that were never a GGUF. `first_off` is inside the source's payload range, like every
// other offset here, so a header's worth of bytes costs nothing.
struct FlatRows {
    long long first_row = 0;
    unsigned long long first_off = 0;
    std::size_t row_bytes = 0;
    long long count = 0;
    std::string dtype;
    std::string quant;

    bool check(std::string& err) const {
        if (first_row < 0) {
            err = "a flat row range starts below row 0";
            return false;
        }
        if (count <= 0) {
            err = "a flat row range holds no rows";
            return false;
        }
        if (!row_bytes) {
            err = "a flat row range has rows of no bytes";
            return false;
        }
        if (row_bytes > book::BANK_BYTES) {
            err = "a flat row is " + std::to_string(row_bytes) + " bytes, more than one bank of " +
                  std::to_string(book::BANK_BYTES) + " holds";
            return false;
        }
        if (!book::plain_ascii(dtype, "a flat row range's dtype", err)) return false;
        if (!quant.empty() && !book::plain_ascii(quant, "a flat row range's quant", err)) return false;
        return true;
    }

    // The rows, one per row, at the offsets the file holds them.
    bool plan(std::vector<RowPlan>& out, std::string& err) const {
        if (!check(err)) return false;
        std::vector<RowPlan> rows;
        rows.reserve((std::size_t) count);
        for (long long k = 0; k < count; ++k) {
            RowPlan r;
            r.row_id = first_row + k;
            r.p = first_off + (unsigned long long) k * (unsigned long long) row_bytes;
            r.n = row_bytes;
            r.dtype = dtype;
            r.quant = quant;
            rows.push_back(r);
        }
        out = std::move(rows);
        return true;
    }

    // Does the range still sit inside the payload the source names? Checked against the payload rather than the file:
    // a payload range is what the index seals, so a row past it is a row nobody sealed.
    bool fits(unsigned long long payload_bytes, std::string& err) const {
        if (!check(err)) return false;
        const unsigned long long span = (unsigned long long) count * (unsigned long long) row_bytes;
        if (first_off > payload_bytes || span > payload_bytes - first_off) {
            err = "the flat rows end at byte " + std::to_string(first_off + span) + " of a payload of " +
                  std::to_string(payload_bytes) + " bytes";
            return false;
        }
        return true;
    }
};

// ------------------------------------------------------------------ the rows a GGUF can answer (3.1's other half)
// One mapped file and the three tensors of each layer, held the way the loader holds them -- so the gather answers a
// row by calling expert_fill::fill_row() with the same geometry the engine calls it with, and the bytes that land in a
// bank are the bytes a cold miss would have packed. A second implementation of the slicing is what would drift; this
// one cannot, because there is only one.
//
// A group is one layer's rows, and the layers have to run one after the other with no gap: the row id is what a lease
// asks for, and a hole in the middle of it is a row nobody can name. The group's expert count is not asked for either
// -- row_geometry() reads it out of the tensors, so a plan cannot claim more rows than the file holds.
class GgufRows {
public:
    struct Group {
        long long first_row = 0;
        long long last_row = 0;   // inclusive, and it is first_row + nexp - 1
        exp::RowGeo geo;
    };

    GgufRows() = default;
    GgufRows(const GgufRows&) = delete;
    GgufRows& operator=(const GgufRows&) = delete;
    ~GgufRows() { close(); }

    // Mapped read-only. The whole file, because a row's three spans sit wherever the tensor directory put them and a
    // range that guessed would read a neighbour's weights; the operating system's page cache decides what stays.
    bool open(const std::string& path, std::string& err) {
        close();
        const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
        if (fd < 0) {
            err = "cannot open " + path + " to cut rows out of it";
            return false;
        }
        struct stat st;
        if (::fstat(fd, &st) != 0 || !S_ISREG(st.st_mode)) {
            err = path + " is not a regular file";
            ::close(fd);
            return false;
        }
        if (st.st_size <= 0) {
            err = path + " is empty, so no row of it can be cut";
            ::close(fd);
            return false;
        }
        void* m = ::mmap(nullptr, (std::size_t) st.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
        if (m == MAP_FAILED) {
            err = "cannot map " + path + " to cut rows out of it";
            ::close(fd);
            return false;
        }
        fd_ = fd;
        base_ = (const std::uint8_t*) m;
        len_ = (std::size_t) st.st_size;
        path_ = path;
        return true;
    }

    // Every geometry this object handed out points inside the mapping, so dropping the mapping drops them with it.
    void close() {
        if (base_) ::munmap((void*) base_, len_);
        if (fd_ >= 0) ::close(fd_);
        fd_ = -1;
        base_ = nullptr;
        len_ = 0;
        path_.clear();
        g_.clear();
    }

    const std::string& path() const { return path_; }
    std::size_t mapping_bytes() const { return len_; }
    std::size_t groups() const { return g_.size(); }
    std::size_t rows() const {
        std::size_t n = 0;
        for (std::size_t k = 0; k < g_.size(); ++k) n += (std::size_t) (g_[k].last_row - g_[k].first_row + 1);
        return n;
    }
    std::size_t row_bytes(long long row_id) const {
        const Group* gr = group_of(row_id);
        return gr ? (gr->geo.gs + gr->geo.ds) : 0;
    }
    const Group* group_of(long long row_id) const {
        for (std::size_t k = 0; k < g_.size(); ++k)
            if (row_id >= g_[k].first_row && row_id <= g_[k].last_row) return &g_[k];
        return nullptr;
    }

    // One layer as the loader described it: the FF slice this card owns, and the three tensors' facts. The mappings
    // have to be inside this file's mapping -- a plan that named another file's offsets would otherwise answer with
    // bytes from the wrong model and never know.
    bool add_group(long long first_row, const exp::GeoIn& in, std::string& err) {
        if (!base_) {
            err = "a group was asked of a GGUF that is not mapped";
            return false;
        }
        if (first_row < 0) {
            err = "a group starts below row 0";
            return false;
        }
        if (!g_.empty() && first_row != g_.back().last_row + 1) {
            err = "a group starts at row " + std::to_string(first_row) + ", and the group before it ends at row " +
                  std::to_string(g_.back().last_row) + ": the rows of a cut run without a gap, or a lease cannot name "
                  "the one in between";
            return false;
        }
        const exp::TensorFacts* t[3] = {&in.gate, &in.up, &in.down};
        for (std::size_t k = 0; k < 3; ++k) {
            const exp::TensorFacts& f = *t[k];
            if (!inside(f.p, f.nbytes)) {
                err = std::string("a ") + (k == 0 ? "gate" : (k == 1 ? "up" : "down")) + " mapping, " +
                      std::to_string(f.nbytes) + " bytes at an offset this file does not hold";
                return false;
            }
        }
        exp::RowGeo geo;
        const char* why = nullptr;
        if (!exp::row_geometry(in, geo, &why)) {
            err = "a group of rows starting at " + std::to_string(first_row) + " was refused: " +
                  (why ? why : "no reason given");
            return false;
        }
        Group gr;
        gr.first_row = first_row;
        gr.last_row = first_row + geo.nexp - 1;
        gr.geo = geo;
        g_.push_back(gr);
        return true;
    }

    // A whole row into dst, which has to hold exactly gs + ds bytes. Short is false, not a partial answer: half a
    // weight written into a bank is the kind of damage a crc catches only after the bank was shipped.
    bool read(long long row_id, char* dst, std::size_t n) const {
        const Group* gr = group_of(row_id);
        if (!gr || !dst) return false;
        if (n != gr->geo.gs + gr->geo.ds) return false;
        return exp::fill_row(gr->geo, row_id - gr->first_row, dst);
    }

    // The gather this object answers through, ready for a BuildIn. `this` has to outlive the cut, which it does: the
    // caller holds it for the whole cut.
    book::Gather gather() const {
        book::Gather g;
        g.handle = this;
        g.read = &answer;
        return g;
    }

    // The mapping's first byte. A plan names tensor offsets inside the file, and adding one to this is how an offset
    // becomes the pointer row_geometry() wants -- the length travels with it, so an offset past the file is refused
    // before it becomes a pointer nobody can dereference.
    const std::uint8_t* base() const { return base_; }

    static bool answer(const void* handle, long long row_id, char* dst, std::size_t n) {
        if (!handle) return false;
        return reinterpret_cast<const GgufRows*>(handle)->read(row_id, dst, n);
    }

private:
    bool inside(const std::uint8_t* p, std::size_t n) const {
        if (!p || !n || !base_) return false;
        if (p < base_) return false;
        const std::size_t off = (std::size_t) (p - base_);
        return off <= len_ && n <= len_ - off;
    }

    int fd_ = -1;
    const std::uint8_t* base_ = nullptr;
    std::size_t len_ = 0;
    std::string path_;
    std::vector<Group> g_;
};

// ------------------------------------------------------------------ cut the banks
// A whole asset's rows in, the files that hold them out. The name is the bank_index, padded, so a directory listing
// of one model's banks is already in the order a lease asks for them and nothing else has to be remembered.
struct CutIn {
    std::string family;
    std::string model_id;
    std::string tag;   // a format_tag name (3.1): RAW, GGUF_ROW, SAFETENSORS_TENSOR, AUDIO_FRAME, or a delta slot
    unsigned char payload_class = (unsigned char) bankcls::L2Cold;
    bool dirty = false;
    book::Source source;   // file_format / path_knob / payload range; size and mtime come from the file
    book::Delta delta;     // only meaningful with a delta tag, and then never empty
    int rows_per_bank_max = 0;
    long long first_bank_index = 0;
    std::string out_dir;       // a real directory, already created
    std::string asset_prefix;  // no '/', because the name is one file
    std::vector<RowPlan> rows;
    book::Gather gather;   // set together, or not at all: a GGUF cut sets it, a flat cut does not need it
};

struct Bank {
    std::string path;
    book::Idx idx;
};

// The tier a cut always lands on is nvme: a bank is an L4 asset by definition (3.3), and an archive original that has
// not been promoted yet is still an original. A gather that answers from a platter file would put a seek in the hot
// path of the tool, which is allowed -- the tool is not the hot path -- but the bank it writes is still SSD's.
inline bool cut_banks(const CutIn& in, std::vector<Bank>& out, std::string& err) {
    if (in.model_id.empty() || !book::plain_ascii(in.model_id, "a cut's model_id", err)) return false;
    if (!book::family_known(in.family)) {
        err = "a cut's family is not in the dictionary: " + in.family;
        return false;
    }
    const unsigned char tag = book::tag_from_name(in.tag);
    if (!book::tag_known(tag)) {
        err = "a cut's format_tag is not in the dictionary: " + in.tag;
        return false;
    }
    if (!book::bankcls::known(in.payload_class) || in.payload_class == bankcls::Free) {
        err = "a cut's payload_class is not a tenant the tier can hold bytes on";
        return false;
    }
    if (!book::file_format_known(in.source.file_format)) {
        err = "a cut's source format is not one a bank can be cut out of: " + in.source.file_format;
        return false;
    }
    if (!book::knob_shape(in.source.path_knob)) {
        err = "a cut's source path_knob has to be exactly ${NAME}, and this one is " + in.source.path_knob;
        return false;
    }
    if (in.source.payload_bytes == 0) {
        err = "a cut's source names an empty payload range";
        return false;
    }
    // A RAW bank is the one that cannot vouch for a name (3.1); anything else that leaves the name blank is a bank
    // whose rows could have come from any tensor of any model.
    if (tag != book::TagRaw && in.source.dtype.empty()) {
        err = "a bank tagged " + in.tag + " has to name the dtype its rows carry";
        return false;
    }
    if (book::delta_tag(tag) && in.delta.base_digest.empty()) {
        err = "a " + in.tag + " cut names no base to add itself to, and without it the bank cannot be rebuilt";
        return false;
    }
    if (in.out_dir.empty() || in.out_dir[in.out_dir.size() - 1] == '/') {
        err = "a cut's out_dir is empty or ends in a separator: pass the directory, not a path";
        return false;
    }
    if (in.asset_prefix.empty() || in.asset_prefix.find('/') != std::string::npos) {
        err = "a cut's asset_prefix is empty or names a directory: " + in.asset_prefix;
        return false;
    }
    if (!book::plain_ascii(in.asset_prefix, "a cut's asset_prefix", err)) return false;
    if (in.first_bank_index < 0) {
        err = "a cut's first bank index is below zero";
        return false;
    }
    if ((in.gather.handle == nullptr) != (in.gather.read == nullptr)) {
        err = "a cut set half a gather: a gather is a handle and a reader together";
        return false;
    }

    std::vector<std::vector<RowPlan>> banks;
    if (!pack_rows(in.rows, in.rows_per_bank_max, banks, err)) return false;

    std::vector<Bank> made;
    for (std::size_t k = 0; k < banks.size(); ++k) {
        const long long index = in.first_bank_index + (long long) k;
        char leaf[64];
        std::snprintf(leaf, sizeof(leaf), "/%s-%04lld%s", in.asset_prefix.c_str(), index, book::BANK_SUFFIX);
        const std::string path = in.out_dir + leaf;

        book::BuildIn b;
        b.family = in.family;
        b.model_id = in.model_id;
        b.bank_index = index;
        b.tag = tag;
        b.payload_class = in.payload_class;
        b.tier_hint = "nvme";
        b.dirty = in.dirty;
        b.source = in.source;
        b.delta = in.delta;
        b.gather = in.gather;
        std::size_t payload = 0;
        for (std::size_t r = 0; r < banks[k].size(); ++r) {
            const RowPlan& rp = banks[k][r];
            book::Slice s;
            s.row_id = rp.row_id;
            s.p = (std::size_t) rp.p;
            s.n = rp.n;
            s.dtype = rp.dtype.empty() ? in.source.dtype : rp.dtype;
            s.quant = rp.quant;
            b.slices.push_back(s);
            payload += rp.n;
        }
        b.pad_bytes = book::BANK_BYTES - payload;

        book::Idx sealed;
        if (!book::build_bank(path, b, err, &sealed)) {
            err = "the cut of " + in.model_id + " stopped at " + path + " after " + std::to_string(made.size()) +
                  " whole banks: " + err;
            return false;
        }
        Bank bank;
        bank.path = path;
        bank.idx = std::move(sealed);
        made.push_back(std::move(bank));
    }
    out = std::move(made);
    return true;
}

// The directory a knob names and the directory the tool wrote into have to be one directory, not two directories with
// the same name in them. Checked by st_dev and st_ino rather than by the text: ${NVME} set to the platter while the
// banks went to the SSD is exactly the accident a ledger cannot see from its own strings.
inline bool knob_matches_dir(const std::string& knob, const std::string& dir, std::string& err) {
    std::string got;
    if (!book::resolve_knob(knob, got, err)) return false;
    struct stat a, b;
    if (::stat(got.c_str(), &a) != 0) {
        err = "cannot stat the directory ${" + knob.substr(2, knob.size() - 3) + "} resolves to, " + got;
        return false;
    }
    if (!S_ISDIR(a.st_mode)) {
        err = got + " is not a directory, and a ledger's tier names one";
        return false;
    }
    if (::stat(dir.c_str(), &b) != 0) {
        err = "cannot stat the directory this cut wrote into, " + dir;
        return false;
    }
    if (!S_ISDIR(b.st_mode)) {
        err = dir + " is not a directory";
        return false;
    }
    if (a.st_dev != b.st_dev || a.st_ino != b.st_ino) {
        err = "${...} resolves to " + got + " and this cut wrote into " + dir +
              ", which are different directories: the ledger would name banks that are not the ones it wrote";
        return false;
    }
    return true;
}

// ------------------------------------------------------------------ a ledger line out of a bank that exists
// The ledger is written from what the tool just cut, not from what the plan asked for: the size, the mtime and the
// sealed payload come off the file and its index. A hand-written ledger is how an asset gets into a catalog without a
// copy, and this is how it gets in without a guess.
inline std::string leaf_of(const std::string& path) {
    const std::size_t slash = path.find_last_of('/');
    return (slash == std::string::npos) ? path : path.substr(slash + 1);
}

inline bool stat_ns(const std::string& path, unsigned long long& size, long long& mtime_ns, std::string& err) {
    struct stat st;
    if (::stat(path.c_str(), &st) != 0) {
        err = "cannot stat " + path;
        return false;
    }
    if (!S_ISREG(st.st_mode)) {
        err = path + " is not a regular file";
        return false;
    }
    size = (unsigned long long) st.st_size;
    mtime_ns = tier::stat_mtime_ns(st);
    return true;
}

// One cut bank, as the ledger records it. The tier is nvme because the cut landed on the SSD, and resident_default is
// false because an outsider's bytes start cold (3.2) -- the mother ship's rows are the exception, and they are not cut.
inline bool bank_asset(const std::string& out_knob, const Bank& b, tier::Asset& out, std::string& err) {
    if (!book::knob_shape(out_knob)) {
        err = "an out directory has to be exactly ${NAME}, and this one is " + out_knob;
        return false;
    }
    const std::string leaf = leaf_of(b.path);
    if (leaf.empty() || leaf == "." || leaf == "..") {
        err = "a cut bank's name is not a name: " + b.path;
        return false;
    }
    tier::Asset a;
    a.path_knob = out_knob + "/" + leaf;
    a.idx_knob = a.path_knob + book::IDX_SUFFIX;
    a.tier_hint = "nvme";
    a.payload_class = b.idx.payload_class;
    a.format_tag = book::tag_name(b.idx.tag);
    a.payload_crc64 = b.idx.payload_crc64;
    a.resident_default = false;
    if (!stat_ns(b.path, a.size, a.mtime_ns, err)) {
        err = "the bank this cut wrote, " + b.path + ": " + err;
        return false;
    }
    if (!a.check(err)) {
        err = "the ledger line for " + b.path + ": " + err;
        return false;
    }
    out = a;
    return true;
}

// The mother ship's GGUF, or an archive original, as the same kind of record. What makes it an original is the empty
// index beside it -- nothing indexes a whole GGUF, so the entry with no index is the file the banks were cut from.
inline bool original_asset(const std::string& path_knob, const std::string& tier_hint, unsigned char payload_class,
                           const std::string& format_tag, bool resident_default, tier::Asset& out, std::string& err) {
    if (!book::tier_hint_known(tier_hint)) {
        err = "an original's tier is neither nvme nor hdd: " + tier_hint;
        return false;
    }
    if (book::tag_from_name(format_tag) == book::TagUnknown) {
        err = "an original's format_tag is not in the dictionary: " + format_tag;
        return false;
    }
    if (!book::knob_ref_shape(path_knob)) {
        err = "an original's path_knob has to be ${NAME} or ${NAME}/a/relative/path, and this one is " + path_knob;
        return false;
    }
    std::string path;
    if (!book::resolve_ref(path_knob, path, err)) return false;
    tier::Asset a;
    a.path_knob = path_knob;
    a.tier_hint = tier_hint;
    a.payload_class = payload_class;
    a.format_tag = format_tag;
    a.resident_default = resident_default;
    if (!stat_ns(path, a.size, a.mtime_ns, err)) {
        err = "the original " + path + ": " + err;
        return false;
    }
    if (!a.check(err)) {
        err = "the ledger line for " + path + ": " + err;
        return false;
    }
    out = a;
    return true;
}

// ------------------------------------------------------------------ reading a ledger the way a lease does
// A catalog entry is only worth trusting when every line of it still answers. An original is re-statted (the rule
// header_catalog.py:13 already runs on); a bank is opened, its index's own check value proved, and the 128 MiB read
// back and folded a second time. That is a lot of I/O for a catalog command and no I/O at all for a decode, which is
// the split 3.2 was built around: the tool pays it once per cut, the hot path never pays it.
//
// The one thing no single file can say is here: two banks of one model that both claim row 12. A duplicated row is
// not a slower cache, it is two seats for one expert, and the eviction that follows reads the second seat as if it
// were somebody the router had never asked about.
inline bool verify_ledger(const tier::Manifest& m, std::size_t* banks_out, std::size_t* rows_out, std::string& err) {
    if (!m.check(err)) return false;
    std::vector<long long> ids;
    std::size_t banks = 0, rows = 0;
    for (std::size_t k = 0; k < m.assets.size(); ++k) {
        const tier::Asset& a = m.assets[k];
        std::string path;
        if (!a.bank_path(path, err)) {
            err = "asset " + std::to_string(k) + " of " + m.model_id + ": " + err;
            return false;
        }
        unsigned long long size = 0;
        long long mtime_ns = 0;
        if (!stat_ns(path, size, mtime_ns, err)) {
            err = "asset " + std::to_string(k) + " of " + m.model_id + ": " + err;
            return false;
        }
        if (a.is_gguf()) {
            if (size != a.size || mtime_ns != a.mtime_ns) {
                err = path + " is " + std::to_string(size) + " bytes as of " + std::to_string(mtime_ns) +
                      " ns, and the ledger wrote it down as " + std::to_string(a.size) + " bytes at " +
                      std::to_string(a.mtime_ns) + " ns: the original moved, so every bank cut from it is suspect";
                return false;
            }
            continue;
        }
        std::string idx_path;
        if (!a.index_path(idx_path, err)) {
            err = "asset " + std::to_string(k) + " of " + m.model_id + ": " + err;
            return false;
        }
        book::Idx idx;
        if (!book::load_idx(idx_path, idx, err)) {
            err = "asset " + std::to_string(k) + " of " + m.model_id + ": " + err;
            return false;
        }
        if (!book::verify_bank(path, idx, err)) {
            err = "asset " + std::to_string(k) + " of " + m.model_id + ": " + err;
            return false;
        }
        if (!tier::check_asset(m, a, idx, err)) return false;
        if (size != a.size) {
            err = path + " is " + std::to_string(size) + " bytes and the ledger recorded " + std::to_string(a.size) +
                  ": a re-cut bank keeps its name and changes its bytes";
            return false;
        }
        for (std::size_t r = 0; r < idx.rows.size(); ++r) ids.push_back(idx.rows[r].row_id);
        ++banks;
        rows += idx.rows.size();
    }
    std::sort(ids.begin(), ids.end());
    for (std::size_t k = 1; k < ids.size(); ++k) {
        if (ids[k] == ids[k - 1]) {
            err = m.model_id + " seats row " + std::to_string(ids[k]) + " in two banks at once: one expert, two seats, "
                  "and a lease that cannot say which one it filled";
            return false;
        }
    }
    if (banks_out) *banks_out = banks;
    if (rows_out) *rows_out = rows;
    return true;
}

// ------------------------------------------------------------------ L5 -> L4, the one copy that is allowed
// The three ways a platter is touched (3.3's item 2), and this is the first of them. The gate is asked before the
// source is opened, so a request to promote something that is already on the SSD -- or to promote a tier word that is
// not a tier -- costs nothing and says why.
struct PromoteIn {
    std::string src_path;
    std::string dst_dir;
    std::string name;   // one leaf, no separator: the directory is dst_dir's business
    unsigned char src_tier = (unsigned char) tier::TierHdd;
};

struct Promoted {
    std::string path;
    unsigned long long size = 0;
    unsigned long long crc64 = 0;
    long long mtime_ns = 0;
};

// Read once onto a .part, flush it, rename it, then read the finished file again and fold its check value a second
// time. The second pass is not paranoia: the first pass folded the bytes as they were copied, and only a read of the
// renamed file says the rename did not land somebody else's file. The original is left where it is -- the platter is
// the archive, and an archive that eats its originals on a copy is not an archive.
//
// The fold walks the file a megabyte at a time and never holds it: the originals on a platter are 20 to 50 GiB, and
// a check value that needs the file resident is a check value that cannot be taken over the archive.
inline bool fold_file(const std::string& path, unsigned long long& crc_out, unsigned long long& size_out,
                      std::string& err) {
    const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) {
        err = "cannot open " + path;
        return false;
    }
    struct stat st;
    if (::fstat(fd, &st) != 0 || !S_ISREG(st.st_mode)) {
        err = path + " is not a regular file";
        ::close(fd);
        return false;
    }
    const std::size_t kBuf = 1u << 20;
    std::vector<unsigned char> chunk(kBuf);
    unsigned long long crc = 0, size = 0;
    while (true) {
        const ssize_t got = ::read(fd, chunk.data(), kBuf);
        if (got < 0) {
            if (errno == EINTR) continue;
            err = "cannot read " + path;
            ::close(fd);
            return false;
        }
        if (got == 0) break;
        crc = book::crc64_xz(chunk.data(), (std::size_t) got, crc);
        size += (unsigned long long) got;
    }
    ::close(fd);
    if (size != (unsigned long long) st.st_size) {
        err = path + " answered " + std::to_string(size) + " of the " + std::to_string(st.st_size) +
              " bytes it claims";
        return false;
    }
    crc_out = crc;
    size_out = size;
    return true;
}

inline bool promote_copy(const PromoteIn& in, Promoted& out, std::string& err) {
    if (!tier::route_allows(tier::RoutePromote, in.src_tier, false, err)) return false;
    if (in.name.empty() || in.name.find('/') != std::string::npos) {
        err = "a promote names " + in.name + ", which is not one file inside a directory";
        return false;
    }
    if (!book::plain_ascii(in.name, "a promoted file's name", err)) return false;
    if (in.dst_dir.empty() || in.dst_dir[in.dst_dir.size() - 1] == '/') {
        err = "a promote's destination is empty or ends in a separator: pass the directory, not a path";
        return false;
    }
    const std::string dst = in.dst_dir + "/" + in.name;
    const std::string part = dst + ".part";

    const int sfd = ::open(in.src_path.c_str(), O_RDONLY | O_CLOEXEC);
    if (sfd < 0) {
        err = "cannot open the archive original " + in.src_path;
        return false;
    }
    struct stat st;
    if (::fstat(sfd, &st) != 0 || !S_ISREG(st.st_mode)) {
        err = in.src_path + " is not a regular file";
        ::close(sfd);
        return false;
    }
    const int dfd = ::open(part.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0644);
    if (dfd < 0) {
        err = "cannot open " + part + " to copy the archive into it";
        ::close(sfd);
        return false;
    }

    const std::size_t kBuf = 1u << 20;
    std::vector<unsigned char> chunk(kBuf);
    unsigned long long crc = 0;
    bool ok = true;
    while (true) {
        const ssize_t got = ::read(sfd, chunk.data(), kBuf);
        if (got < 0) {
            if (errno == EINTR) continue;
            err = "cannot read " + in.src_path;
            ok = false;
            break;
        }
        if (got == 0) break;
        crc = book::crc64_xz(chunk.data(), (std::size_t) got, crc);
        if (!book::write_all(dfd, chunk.data(), (std::size_t) got, part, err)) {
            ok = false;
            break;
        }
    }
    ::close(sfd);
    if (ok && ::fsync(dfd) != 0) {
        err = "cannot flush " + part;
        ok = false;
    }
    ::close(dfd);
    if (ok && ::rename(part.c_str(), dst.c_str()) != 0) {
        err = "cannot move " + part + " onto " + dst;
        ok = false;
    }
    if (!ok) {
        ::unlink(part.c_str());
        return false;
    }

    // The audit pass over the renamed file, with its own open: what the SSD holds now, not what the copy wrote.
    unsigned long long again = 0, size = 0;
    if (!fold_file(dst, again, size, err)) {
        err = "cannot read back " + dst + " to prove the copy: " + err;
        return false;
    }
    if (again != crc) {
        err = dst + " reads back as " + book::j_hex(again) + " and the copy folded " + book::j_hex(crc) +
              ": the bytes on the SSD are not the bytes the archive had";
        return false;
    }
    long long mtime_ns = 0;
    if (!stat_ns(dst, size, mtime_ns, err)) return false;
    if (size != (unsigned long long) st.st_size) {
        err = dst + " is " + std::to_string(size) + " bytes and the archive's " + in.src_path + " is " +
              std::to_string(st.st_size) + ": the copy came up short";
        return false;
    }
    Promoted got_one;
    got_one.path = dst;
    got_one.size = size;
    got_one.crc64 = crc;
    got_one.mtime_ns = mtime_ns;
    out = got_one;
    return true;
}

// ------------------------------------------------------------------ reading a plan's numbers
// The format stores unsigned quantities, and a JSON "-" in front of one is a mistake an operator should hear about by
// name rather than a value that wrapped into the trillions. as_int() already refuses what does not fit; these two
// refuse what does not mean.
inline bool json_u64(const book::Json& j, const char* key, unsigned long long& out, const char* what,
                     std::string& err) {
    long long v = 0;
    if (!book::as_int(j, key, v, what, err)) return false;
    if (v < 0) {
        err = std::string(what) + " names " + key + ", and the format stores nothing below zero there";
        return false;
    }
    out = (unsigned long long) v;
    return true;
}

inline bool json_i32(const book::Json& j, const char* key, int& out, const char* what, std::string& err) {
    long long v = 0;
    if (!book::as_int(j, key, v, what, err)) return false;
    if (v < -2147483647LL - 1 || v > 2147483647LL) {
        err = std::string(what) + " names " + key + " outside the range an int holds";
        return false;
    }
    out = (int) v;
    return true;
}

// A member a plan may leave out. The default is whatever the struct starts with, and only a present member has to
// parse -- so an absent "quant" is an empty quant, and a present one that is a number is still an error.
inline bool json_opt_str(const book::Json& j, const char* key, std::string& out, std::string& err) {
    if (!j.member(key)) return true;
    return book::as_str(j, key, out, "a plan", err);
}

// ------------------------------------------------------------------ one cut, written down before it runs (3.1)
// A plan is the cutter's whole input: the source, the rows, where the banks land, and which ledger they belong to.
// Text, because an operator writes one per model and reads it again when a cut went wrong, and because two plans of
// one model diff into the answer. Unknown keys are refused rather than ignored -- "payloadd_off" would otherwise cut
// a bank out of the wrong bytes, seal them, and read back perfectly happy.
//
// The rows come one of two ways and never both: "flat" is an array of equal rows the source answers with one range,
// "groups" is a layer's three tensors as the loader describes them. A plan that named both would have to be asked
// which one was meant, and the guess is the kind that ships a bank of the wrong model.
struct TensorPlan {
    unsigned long long off = 0;        // the tensor's first byte inside the file
    unsigned long long bytes = 0;      // how many bytes of it this plan may read
    long long type = 0;                // compared and never interpreted (expert_fill.hpp:102)
    long long ne0 = 0, ne1 = 0, ne2 = 0;
    unsigned long long row_bytes = 0;

    bool from_json(const book::Json& j, const char* what, std::string& err) {
        static const char* const kKeys[] = {"off", "bytes", "type", "ne0", "ne1", "ne2", "row_bytes"};
        if (j.type != book::Json::Obj) {
            err = std::string(what) + " is not an object";
            return false;
        }
        if (!book::only_keys(j, kKeys, sizeof(kKeys) / sizeof(kKeys[0]), what, err)) return false;
        TensorPlan t;
        if (!json_u64(j, "off", t.off, what, err)) return false;
        if (!json_u64(j, "bytes", t.bytes, what, err)) return false;
        if (!book::as_int(j, "type", t.type, what, err)) return false;
        if (!book::as_int(j, "ne0", t.ne0, what, err)) return false;
        if (!book::as_int(j, "ne1", t.ne1, what, err)) return false;
        if (!book::as_int(j, "ne2", t.ne2, what, err)) return false;
        if (!json_u64(j, "row_bytes", t.row_bytes, what, err)) return false;
        if (!t.bytes) {
            err = std::string(what) + " maps no bytes, so no row of it can be cut";
            return false;
        }
        if (!t.row_bytes) {
            err = std::string(what) + " has rows of no bytes";
            return false;
        }
        *this = t;
        return true;
    }
};

// One layer as the loader described it (expert_fill.hpp:113), in text. The expert count is not asked for: row
// geometry reads it out of gate.ne2, so a group cannot claim more rows than the tensors hold.
struct GroupPlan {
    long long first_row = 0;
    int ff0 = 0, ff1 = 0;
    long long dn_block = 32;
    unsigned long long dn_type_bytes = 0;
    long long min_experts = 0;
    TensorPlan gate, up, down;

    bool from_json(const book::Json& j, std::string& err) {
        static const char* const kKeys[] = {"first_row", "ff0", "ff1", "dn_block", "dn_type_bytes", "min_experts",
                                            "gate", "up", "down"};
        const char* what = "a plan's group";
        if (j.type != book::Json::Obj) {
            err = "a plan's group is not an object";
            return false;
        }
        if (!book::only_keys(j, kKeys, sizeof(kKeys) / sizeof(kKeys[0]), what, err)) return false;
        GroupPlan g;
        if (!book::as_int(j, "first_row", g.first_row, what, err)) return false;
        if (!json_i32(j, "ff0", g.ff0, what, err)) return false;
        if (!json_i32(j, "ff1", g.ff1, what, err)) return false;
        if (!book::as_int(j, "dn_block", g.dn_block, what, err)) return false;
        if (!json_u64(j, "dn_type_bytes", g.dn_type_bytes, what, err)) return false;
        if (!book::as_int(j, "min_experts", g.min_experts, what, err)) return false;
        const book::Json* one = book::want(j, "gate", what, err);
        if (!one || !g.gate.from_json(*one, "a plan's gate tensor", err)) return false;
        one = book::want(j, "up", what, err);
        if (!one || !g.up.from_json(*one, "a plan's up tensor", err)) return false;
        one = book::want(j, "down", what, err);
        if (!one || !g.down.from_json(*one, "a plan's down tensor", err)) return false;
        *this = g;
        return true;
    }

    // The loader's own GeoIn, with each tensor's mapping pointing into the mapped file. The offsets are checked
    // against the file's length first: add_group() checks them again against the mapping, and a plan that runs past
    // the file is refused here by its own numbers rather than by a pointer comparison far away.
    bool geo_in(const std::uint8_t* base, std::size_t len, exp::GeoIn& out, std::string& err) const {
        if (!base || !len) {
            err = "a group was asked of a source that is not mapped";
            return false;
        }
        const TensorPlan* t[3] = {&gate, &up, &down};
        const char* name[3] = {"gate", "up", "down"};
        for (std::size_t k = 0; k < 3; ++k) {
            if (t[k]->off >= len) {
                err = std::string("a plan's ") + name[k] + " tensor starts at byte " + std::to_string(t[k]->off) +
                      " of a file of " + std::to_string(len) + " bytes";
                return false;
            }
            if (t[k]->bytes > len - t[k]->off) {
                err = std::string("a plan's ") + name[k] + " tensor maps " + std::to_string(t[k]->bytes) +
                      " bytes from byte " + std::to_string(t[k]->off) + " of a file of " + std::to_string(len) +
                      " bytes";
                return false;
            }
        }
        exp::GeoIn in;
        in.ff0 = ff0;
        in.ff1 = ff1;
        in.dn_block = dn_block;
        in.dn_type_bytes = (std::size_t) dn_type_bytes;
        in.min_experts = min_experts;
        exp::TensorFacts* f[3] = {&in.gate, &in.up, &in.down};
        for (std::size_t k = 0; k < 3; ++k) {
            f[k]->p = base + t[k]->off;
            f[k]->nbytes = (std::size_t) t[k]->bytes;
            f[k]->type = t[k]->type;
            f[k]->ne0 = t[k]->ne0;
            f[k]->ne1 = t[k]->ne1;
            f[k]->ne2 = t[k]->ne2;
            f[k]->row_bytes = (std::size_t) t[k]->row_bytes;
        }
        out = in;
        return true;
    }
};

// Where the bytes came from, in the words bank128 seals into every index. The size and the mtime are not in a plan:
// the builder stats the file itself, so a plan cannot record a stamp that was never true.
struct SourcePlan {
    std::string file_format;
    std::string path_knob;
    unsigned long long payload_off = 0;
    unsigned long long payload_bytes = 0;
    std::string dtype;

    bool from_json(const book::Json& j, std::string& err) {
        static const char* const kKeys[] = {"file_format", "path_knob", "payload_off", "payload_bytes", "dtype"};
        const char* what = "a plan's source";
        if (j.type != book::Json::Obj) {
            err = "a plan's source is not an object";
            return false;
        }
        if (!book::only_keys(j, kKeys, sizeof(kKeys) / sizeof(kKeys[0]), what, err)) return false;
        SourcePlan s;
        if (!book::as_str(j, "file_format", s.file_format, what, err)) return false;
        if (!book::as_str(j, "path_knob", s.path_knob, what, err)) return false;
        if (!json_u64(j, "payload_off", s.payload_off, what, err)) return false;
        if (!json_u64(j, "payload_bytes", s.payload_bytes, what, err)) return false;
        if (!book::as_str(j, "dtype", s.dtype, what, err)) return false;
        *this = s;
        return true;
    }

    book::Source record() const {
        book::Source s;
        s.file_format = file_format;
        s.path_knob = path_knob;
        s.payload_off = payload_off;
        s.payload_bytes = payload_bytes;
        s.dtype = dtype;
        return s;
    }
};

// The ledger this cut belongs to. The path is a real path, not a knob: the ledger is the document the cutter writes,
// and what it says about directories is knobs all the way down. quant and arch_note are the two figures the engine
// reads back for its own log (tier_catalog.hpp:376), and generated_at or tool_version left out are stamped here --
// a ledger with no stamp is a ledger nobody can date against a re-cut.
struct ManifestPlan {
    std::string path;
    std::string nvme_knob;
    std::string hdd_knob;
    std::string quant;
    std::string arch_note;
    std::string generated_at;
    std::string tool_version;
    bool include_original = false;
    std::string original_knob;
    std::string original_tier = "nvme";
    bool original_resident = false;

    bool from_json(const book::Json& j, std::string& err) {
        static const char* const kKeys[] = {"path", "nvme_knob", "hdd_knob", "quant", "arch_note", "generated_at",
                                            "tool_version", "include_original", "original_knob", "original_tier",
                                            "original_resident"};
        const char* what = "a plan's manifest";
        if (j.type != book::Json::Obj) {
            err = "a plan's manifest is not an object";
            return false;
        }
        if (!book::only_keys(j, kKeys, sizeof(kKeys) / sizeof(kKeys[0]), what, err)) return false;
        ManifestPlan m;
        if (!book::as_str(j, "path", m.path, what, err)) return false;
        if (!book::as_str(j, "nvme_knob", m.nvme_knob, what, err)) return false;
        if (!json_opt_str(j, "hdd_knob", m.hdd_knob, err)) return false;
        if (!json_opt_str(j, "quant", m.quant, err)) return false;
        if (!json_opt_str(j, "arch_note", m.arch_note, err)) return false;
        if (!json_opt_str(j, "generated_at", m.generated_at, err)) return false;
        if (!json_opt_str(j, "tool_version", m.tool_version, err)) return false;
        if (j.member("include_original")) {
            if (!book::as_bool(j, "include_original", m.include_original, what, err)) return false;
            if (!book::as_str(j, "original_knob", m.original_knob, what, err)) return false;
            if (!book::as_str(j, "original_tier", m.original_tier, what, err)) return false;
            if (!book::as_bool(j, "original_resident", m.original_resident, what, err)) return false;
        }
        *this = m;
        return true;
    }
};

struct Plan {
    std::string model_id;
    std::string family;
    std::string payload_class_name;
    unsigned char payload_class = (unsigned char) bankcls::L2Cold;
    std::string format_tag;
    bool dirty = false;
    int rows_per_bank_max = 0;
    long long first_bank_index = 0;
    std::string out_knob;
    std::string asset_prefix;
    SourcePlan source;
    ManifestPlan manifest;
    FlatRows flat;
    std::vector<GroupPlan> groups;
    bool has_flat = false;

    bool flat_from_json(const book::Json& j, FlatRows& out, std::string& err) {
        static const char* const kKeys[] = {"first_row", "first_off", "row_bytes", "count", "dtype", "quant"};
        const char* what = "a plan's flat range";
        if (!book::only_keys(j, kKeys, sizeof(kKeys) / sizeof(kKeys[0]), what, err)) return false;
        FlatRows f;
        if (!book::as_int(j, "first_row", f.first_row, what, err)) return false;
        if (!json_u64(j, "first_off", f.first_off, what, err)) return false;
        if (!book::as_count(j, "row_bytes", f.row_bytes, what, err)) return false;
        if (!book::as_int(j, "count", f.count, what, err)) return false;
        if (!book::as_str(j, "dtype", f.dtype, what, err)) return false;
        if (!json_opt_str(j, "quant", f.quant, err)) return false;
        if (!f.check(err)) {
            err = std::string(what) + ": " + err;
            return false;
        }
        out = f;
        return true;
    }

    bool from_json(const std::string& text, std::string& err) {
        book::Json root;
        if (!book::json_parse(text, root, err)) return false;
        static const char* const kKeys[] = {"model_id", "family", "payload_class", "format_tag", "dirty",
                                            "rows_per_bank_max", "first_bank_index", "out_knob", "asset_prefix",
                                            "source", "manifest", "flat", "groups"};
        const char* what = "a plan";
        if (root.type != book::Json::Obj) {
            err = "a plan is not an object";
            return false;
        }
        if (!book::only_keys(root, kKeys, sizeof(kKeys) / sizeof(kKeys[0]), what, err)) return false;
        Plan p;
        if (!book::as_str(root, "model_id", p.model_id, what, err)) return false;
        if (!book::as_str(root, "family", p.family, what, err)) return false;
        if (!book::as_str(root, "payload_class", p.payload_class_name, what, err)) return false;
        if (!bankcls::kind_from_name(p.payload_class_name, p.payload_class)) {
            err = "a plan's payload_class names " + p.payload_class_name + ", which is not a tenant the tier can hold";
            return false;
        }
        if (!book::as_str(root, "format_tag", p.format_tag, what, err)) return false;
        if (book::tag_from_name(p.format_tag) == book::TagUnknown) {
            err = "a plan's format_tag is not in the dictionary: " + p.format_tag;
            return false;
        }
        if (!book::as_bool(root, "dirty", p.dirty, what, err)) return false;
        if (!json_i32(root, "rows_per_bank_max", p.rows_per_bank_max, what, err)) return false;
        if (p.rows_per_bank_max < 0) {
            err = "a plan's rows_per_bank_max is below zero; zero says the bank's bytes are the only ceiling";
            return false;
        }
        if (!book::as_int(root, "first_bank_index", p.first_bank_index, what, err)) return false;
        if (!book::as_str(root, "out_knob", p.out_knob, what, err)) return false;
        if (!book::knob_shape(p.out_knob)) {
            err = "a plan's out_knob has to be exactly ${NAME}, and this one is " + p.out_knob;
            return false;
        }
        if (!book::as_str(root, "asset_prefix", p.asset_prefix, what, err)) return false;
        if (!book::plain_ascii(p.asset_prefix, "a plan's asset_prefix", err)) return false;
        const book::Json* one = book::want(root, "source", what, err);
        if (!one || !p.source.from_json(*one, err)) return false;
        one = book::want(root, "manifest", what, err);
        if (!one || !p.manifest.from_json(*one, err)) return false;

        const book::Json* flat = root.member("flat");
        const book::Json* grp = root.member("groups");
        if (flat && grp) {
            err = "a plan names both a flat range and groups of rows, and the rows are cut one way";
            return false;
        }
        if (!flat && !grp) {
            err = "a plan names neither a flat range nor groups of rows, so its cut would have nothing to write";
            return false;
        }
        if (flat) {
            if (!p.flat_from_json(*flat, p.flat, err)) return false;
            p.has_flat = true;
            if (!p.flat.fits(p.source.payload_bytes, err)) {
                err = "a plan's flat range does not sit in its payload: " + err;
                return false;
            }
        } else {
            if (grp->type != book::Json::Arr || grp->arr.empty()) {
                err = "a plan's groups is not a list of at least one group";
                return false;
            }
            std::vector<GroupPlan> got;
            for (std::size_t k = 0; k < grp->arr.size(); ++k) {
                GroupPlan g;
                if (!g.from_json(grp->arr[k], err)) return false;
                got.push_back(g);
            }
            p.groups = std::move(got);
        }
        *this = p;
        return true;
    }

    // The flat rows: arithmetic, no mapping, and the source's payload range as the bound the plan already cleared.
    bool rows(std::vector<RowPlan>& out, std::string& err) const {
        if (!has_flat) {
            err = "this plan's rows come from groups, so they are not answerable without the file";
            return false;
        }
        return flat.plan(out, err);
    }

    // The mapped groups a plan describes, handed to the loader in plan order. GgufRows refuses a group whose tensors
    // leave the mapping, and a plan whose layers are not consecutive, so after this the mapping answers every row id
    // the plan names -- or the cut never started, and the mapping is left as it was found.
    bool add_groups(GgufRows& g, std::string& err) const {
        if (has_flat) {
            err = "a flat plan has no groups to add to a mapping";
            return false;
        }
        if (groups.empty()) {
            err = "this plan names no groups at all";
            return false;
        }
        for (std::size_t k = 0; k < groups.size(); ++k) {
            exp::GeoIn in;
            if (!groups[k].geo_in(g.base(), g.mapping_bytes(), in, err)) {
                err = "the group at row " + std::to_string(groups[k].first_row) + ": " + err;
                return false;
            }
            if (!g.add_group(groups[k].first_row, in, err)) return false;
        }
        return true;
    }

    // The rows of a GGUF cut, in row order, one per expert. The geometry is read back out of the mapping rather than
    // recomputed here: it is the same answer the engine takes on the hot path, and a second calculation is what
    // would drift. `p` names the row's first span -- the gate slice -- inside the payload range, because a gathered
    // row is three spans with no single range, which is why the build asks the gather for the row.
    bool gguf_rows(const GgufRows& g, std::vector<RowPlan>& out, std::string& err) const {
        if (has_flat) {
            err = "a flat plan's rows are cut by offset and length, not out of a mapping";
            return false;
        }
        std::vector<RowPlan> rows;
        for (std::size_t k = 0; k < groups.size(); ++k) {
            const GroupPlan& gp = groups[k];
            const GgufRows::Group* gr = g.group_of(gp.first_row);
            if (!gr || gr->first_row != gp.first_row) {
                err = "the mapping holds no group starting at row " + std::to_string(gp.first_row) +
                      ": the groups have to be added before their rows are asked for";
                return false;
            }
            if (gp.gate.off < source.payload_off) {
                err = "the group at row " + std::to_string(gp.first_row) + " puts its gate tensor at byte " +
                      std::to_string(gp.gate.off) + ", below the payload's first byte " +
                      std::to_string(source.payload_off);
                return false;
            }
            const unsigned long long first = (gp.gate.off - source.payload_off) + gr->geo.row_off;
            const std::size_t wide = gr->geo.gs + gr->geo.ds;
            for (long long e = 0; e <= gr->last_row - gr->first_row; ++e) {
                RowPlan r;
                r.row_id = gr->first_row + e;
                r.p = first + (unsigned long long) e * (unsigned long long) gr->geo.src_mat_gu;
                r.n = wide;
                rows.push_back(r);
            }
        }
        out = std::move(rows);
        return true;
    }

    // The CutIn this plan describes, aimed at a directory the caller resolved. The gather comes in from the caller
    // because only the caller knows whether the rows are gathered (a GGUF) or pread straight (a flat range).
    bool cut_in(const std::string& out_dir, const book::Gather& gather, const std::vector<RowPlan>& rows,
                CutIn& out, std::string& err) const {
        CutIn in;
        in.family = family;
        in.model_id = model_id;
        in.tag = format_tag;
        in.payload_class = payload_class;
        in.dirty = dirty;
        in.source = source.record();
        in.rows_per_bank_max = rows_per_bank_max;
        in.first_bank_index = first_bank_index;
        in.out_dir = out_dir;
        in.asset_prefix = asset_prefix;
        in.rows = rows;
        in.gather = gather;
        if (in.rows.empty()) {
            err = "the plan for " + model_id + " produced no rows to cut";
            return false;
        }
        out = in;
        return true;
    }

    // The original the ledger may also carry. An original is tagged for what it is -- a GGUF original is GGUF_ROW,
    // because that is the shape its rows have -- and it keeps the plan's tenant, since the banks cut out of it and
    // the file they came from are one asset in the operator's eyes.
    bool wants_original() const { return manifest.include_original; }

    bool original_line(tier::Asset& out, std::string& err) const {
        if (!manifest.include_original) {
            err = "the plan for " + model_id + " keeps its original out of the ledger";
            return false;
        }
        const std::string tag = (source.file_format == "gguf") ? "GGUF_ROW" : format_tag;
        return original_asset(manifest.original_knob, manifest.original_tier, payload_class, tag,
                              manifest.original_resident, out, err);
    }

    // The ledger, written from the banks that were actually cut. rows_per_bank_max is the widest bank the cut
    // produced -- 3.2 asks for a ceiling, and the honest ceiling is a number the cut did rather than a number the
    // plan hoped for. generated_at and tool_version fall back to this run, so a ledger always says when it was made.
    bool ledger(const std::vector<Bank>& banks, const std::vector<tier::Asset>& originals, tier::Manifest& out,
                std::string& err) const {
        std::vector<tier::Asset> assets = originals;
        for (std::size_t k = 0; k < banks.size(); ++k) {
            tier::Asset a;
            if (!bank_asset(out_knob, banks[k], a, err)) return false;
            assets.push_back(a);
        }
        int widest = 0;
        for (std::size_t k = 0; k < banks.size(); ++k) {
            const int seats = (int) banks[k].idx.rows.size();
            if (seats > widest) widest = seats;
        }
        tier::Manifest m;
        m.model_id = model_id;
        m.family = family;
        m.quant = manifest.quant;
        m.arch_note = manifest.arch_note;
        m.nvme_knob = manifest.nvme_knob;
        m.hdd_knob = manifest.hdd_knob;
        m.assets = std::move(assets);
        m.split.bank_bytes = book::BANK_BYTES;
        m.split.rows_per_bank_max = widest;
        m.split.generated_at =
            manifest.generated_at.empty() ? std::to_string((long long) std::time(nullptr)) : manifest.generated_at;
        m.split.tool_version = manifest.tool_version.empty() ? TOOL_VERSION : manifest.tool_version;
        if (!m.check(err)) {
            err = "the ledger this cut produced: " + err;
            return false;
        }
        out = std::move(m);
        return true;
    }
};

}  // namespace split128
}  // namespace fnx
