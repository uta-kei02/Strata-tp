//  The rows a split wrote down, answered by one pread: src/bank128.hpp's Reader, and the branch of
//  expert_fill::fill_row() that reads a bank instead of a mapping (src/expert_fill.hpp:85-95, :179-197, :242-247).
//  On the CPU alone, with no CUDA and no card anywhere.
//
//  FNX_ZERO_BOOT left the cold experts off the model's own mapping and onto rows somebody cut out of it. Two things
//  have to hold for such a bank to sit where a mapping used to sit, and a desk proves both without a GPU:
//
//    1. the bytes. A bank row has to be the row row_geometry() + fill_row() would have cut from the file, byte for
//       byte, at the offset the index recorded. Five synthetic pools cut rows of 652, 1304, 1956 and 2608 bytes, so a
//       reader that mixed one pool's rows into another is caught by length -- except for the one pair whose rows are
//       the same length, which is exactly the case only a dtype name can catch (section 2).
//    2. the refusal. A bank is a copy of somebody's bytes, and the figures that say it is THIS model's copy are the
//       row's length and, when the caller names them, the dtype the index carries. Another pool's geometry, a row this
//       bank never cut, a buffer a byte short, another model's dtype, one spoiled byte, a hand-edited index and a
//       source that grew are each a refusal that says why in one line -- never a plausible expert whose weights came
//       from somewhere else, which is the failure a quantized model cannot hear about.
//
//  The lease rules come with them: open() proves the index's check value and the bank's size, read_row() proves the
//  row's own check value on the way out unless the caller states otherwise, and fresh() decides whether an open lease
//  still describes the asset it was granted for -- a re-cut of the same bank continues, a bank that turned into
//  somebody else's asset does not, and a row at the very end of a bank (section 6) is still one pread.
//
//  Section 8 holds design 4.2's reserved half of the contract: a delta bank (LOWRANK_DELTA, ACTIVE_CHAN_DELTA,
//  BITPLANE_SLICE) writes and opens today, its delta record round-trips, and its audit pass still walks it -- but a
//  row of it is refused by every path that could hand the tier its bytes, because seating a delta as if it were a
//  whole row would answer that layer wrong.  A whole-row twin of the same slices proves the tag alone is the cause.
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include <fcntl.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <unistd.h>

#include "../src/bank128.hpp"
#include "../src/expert_fill.hpp"

using namespace fnx::bank128;
namespace bankcls = fnx::l2::bankcls;
namespace efill = fnx::expert_fill;

static int fails = 0;
static void check(bool ok, const std::string& m) {
    if (!ok) {
        std::printf("FAIL: %s\n", m.c_str());
        ++fails;
    }
}

// A refusal has to be actionable from the one line the load prints, so the test asks for the words an operator acts on.
static void want_err(const std::string& err, const std::string& needle, const std::string& what) {
    if (err.find(needle) == std::string::npos) {
        std::printf("FAIL: %s refused with %s, which does not say \"%s\"\n", what.c_str(), err.c_str(), needle.c_str());
        ++fails;
    }
}

// The synthetic model's numbers, taken from tools/expert_fill_test.cpp: 128 FF values a matrix at 7 bytes a row, and a
// down tensor cut by 32-value blocks of 34 bytes. A card's FF slice [ff0, ff1) is what makes one pool's rows a
// different length from the next pool's, which is the point: a bank is only as good as the slicing it was cut with.
static const int kFF = 128, kRbGu = 7, kNout = 6, kTiBytes = 34;
static const std::size_t kSrcRowDn = (std::size_t) kFF / 32 * (std::size_t) kTiBytes;
static const std::size_t kSrcMatGu = (std::size_t) kFF * (std::size_t) kRbGu;
static const std::size_t kSrcMatDn = (std::size_t) kNout * kSrcRowDn;
static const std::size_t kPayloadOff = 4096;  // a header's worth: a payload range does not have to start at zero

static unsigned char pat(std::size_t i, int salt) {
    return (unsigned char) ((i * 31u + (std::size_t) salt * 977u + 7u) & 0xffu);
}

static std::string scratch() {
    const char* t = std::getenv("TMPDIR");
    std::string tmpl = std::string((t && *t) ? t : ".") + "/bank128_read_XXXXXX";
    std::vector<char> buf(tmpl.begin(), tmpl.end());
    buf.push_back('\0');
    char* made = ::mkdtemp(buf.data());
    return made ? std::string(made) : std::string();
}

struct Mats {
    std::vector<unsigned char> g, u, d;
};

static Mats make_mats(long long nexp, int salt) {
    Mats m;
    m.g.assign((std::size_t) nexp * kSrcMatGu, 0);
    m.u.assign((std::size_t) nexp * kSrcMatGu, 0);
    m.d.assign((std::size_t) nexp * kSrcMatDn, 0);
    for (std::size_t i = 0; i < m.g.size(); ++i) m.g[i] = pat(i, salt);
    for (std::size_t i = 0; i < m.u.size(); ++i) m.u[i] = pat(i, salt + 1);
    for (std::size_t i = 0; i < m.d.size(); ++i) m.d[i] = pat(i, salt + 2);
    return m;
}

// One pool: an expert count, the FF slice one card owns, and the names the bank will carry. An empty dtype says RAW,
// and a RAW bank is the one that cannot vouch for a name -- the case a caller has to be able to tell apart.
struct Conf {
    long long nexp;
    int ff0, ff1;
    int salt;
    const char* model_id;
    const char* dtype;
};

// The pool as the loader saw it: three mappings, the geometry worked out from them, and the rows the mapping answered.
// The Mats live here so a geometry never points at a buffer that went away.
struct Cut {
    Mats mats;
    efill::RowGeo rg;
    std::vector<std::vector<unsigned char>> rows;
    std::size_t row_bytes = 0;
};

static bool cut_pool(const Conf& c, Cut& out) {
    out.mats = make_mats(c.nexp, c.salt);
    efill::GeoIn gi;
    gi.ff0 = c.ff0;
    gi.ff1 = c.ff1;
    gi.min_experts = c.nexp;
    gi.gate = {out.mats.g.data(), out.mats.g.size(), 1, kFF, kFF, c.nexp, (std::size_t) kRbGu};
    gi.up = {out.mats.u.data(), out.mats.u.size(), 1, kFF, kFF, c.nexp, (std::size_t) kRbGu};
    gi.down = {out.mats.d.data(), out.mats.d.size(), 1, kFF, kNout, c.nexp, kSrcRowDn};
    gi.dn_block = 32;
    gi.dn_type_bytes = (std::size_t) kTiBytes;
    const char* why = nullptr;
    if (!efill::row_geometry(gi, out.rg, &why)) {
        std::printf("FAIL: the desk cannot work out %s's rows: %s\n", c.model_id, why ? why : "no reason given");
        ++fails;
        return false;
    }
    out.row_bytes = out.rg.gs + out.rg.ds;
    for (long long e = 0; e < out.rg.nexp; ++e) {
        std::vector<unsigned char> row(out.row_bytes, 0);
        if (!efill::fill_row(out.rg, e, (char*) row.data())) {
            std::printf("FAIL: the mapping cannot answer row %lld of %s\n", e, c.model_id);
            ++fails;
            return false;
        }
        out.rows.push_back(std::move(row));
    }
    return true;
}

// The rows written down end to end behind a header, which is the fake model file a bank gets cut out of.
static bool write_fake_gguf(const std::string& path, const std::vector<std::vector<unsigned char>>& rows,
                            std::size_t& payload_bytes, std::string& err) {
    const int fd = ::open(path.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0644);
    if (fd < 0) {
        err = "cannot create " + path;
        return false;
    }
    std::vector<unsigned char> head(kPayloadOff);
    for (std::size_t k = 0; k < head.size(); ++k) head[k] = pat(k, 9);
    bool ok = write_all(fd, head.data(), head.size(), path, err);
    std::size_t total = 0;
    for (std::size_t k = 0; ok && k < rows.size(); ++k) {
        ok = write_all(fd, rows[k].data(), rows[k].size(), path, err);
        total += rows[k].size();
    }
    if (ok && ::fsync(fd) != 0) {
        err = "cannot flush " + path;
        ok = false;
    }
    ::close(fd);
    payload_bytes = total;
    return ok;
}

// The same rows handed to the builder, one slice a row, at the offsets the fake file holds them. This is what the
// split tool will do for real (Commit 31's CLI); here it is the shortest way to a bank whose rows are known good.
static bool cut_bank(const std::string& bank, const std::string& knob, const Conf& c, const Cut& cut,
                     std::size_t payload_bytes, std::string& err, Idx* idx_out = nullptr,
                     unsigned char tag = 0, const Delta* dlt = nullptr) {
    BuildIn in;
    in.family = "qwen";
    in.model_id = c.model_id;
    in.bank_index = 0;
    in.tag = tag ? tag : static_cast<unsigned char>((c.dtype && *c.dtype == '\0') ? TagRaw : TagGgufRow);
    in.payload_class = (unsigned char) bankcls::L2Cold;
    in.tier_hint = "nvme";
    in.source.file_format = "gguf";
    in.source.path_knob = knob;
    in.source.payload_off = kPayloadOff;
    in.source.payload_bytes = payload_bytes;
    in.source.dtype = c.dtype;
    if (dlt) in.delta = *dlt;
    std::size_t at = 0;
    for (std::size_t k = 0; k < cut.rows.size(); ++k) {
        Slice s;
        s.row_id = (long long) k;
        s.p = at;
        s.n = cut.rows[k].size();
        s.dtype = c.dtype;
        in.slices.push_back(s);
        at += cut.rows[k].size();
    }
    in.pad_bytes = BANK_BYTES - at;
    return build_bank(bank, in, err, idx_out);
}

// A geometry that answers from a bank instead of a mapping -- what a lease hands a pass. The Reader has to outlive it.
static efill::RowGeo bank_geo(const efill::RowGeo& rg, const Reader& rd, const char* dtype) {
    efill::RowGeo bg = rg;
    bg.bank = rd.source();
    if (dtype && *dtype) bg.bank_dtype = dtype;
    return bg;
}

static std::string replace_once(const std::string& text, const std::string& from, const std::string& to) {
    std::string out = text;
    const std::size_t at = out.find(from);
    if (at != std::string::npos) out.replace(at, from.size(), to);
    return out;
}

int main() {
    const std::string dir = scratch();
    check(!dir.empty(), "the desk can make a scratch directory");
    if (dir.empty()) {
        std::printf("bank128_read_test: FAILED (no scratch directory)\n");
        return 1;
    }
    // Five pools whose rows differ in length from their neighbours -- narrow, middle, wide, the whole FF width at the
    // model's full expert count, and one RAW core that names no dtype at all.
    static const Conf kConfs[5] = {
        {3, 96, 128, 3, "pool-narrow-7b", "q4_k"},
        {5, 32, 96, 5, "pool-mid-7b", "q4_k"},
        {9, 0, 96, 7, "pool-wide-7b", "q8_0"},
        {512, 0, 128, 11, "pool-full-7b", "q8_0"},
        {4, 64, 96, 13, "raw-core-7b", ""},
    };
    std::vector<Cut> cuts;
    cuts.resize(5);  // filled in place: a geometry taken from a Cut that later moved would point at moved buffers
    std::vector<std::string> srcs, banks, envs;
    std::vector<std::size_t> payloads;
    for (int k = 0; k < 5; ++k) {
        check(cut_pool(kConfs[k], cuts[k]), "pool " + std::to_string(k) + "'s rows come out of a synthetic mapping");
        srcs.push_back(dir + "/pool" + std::to_string(k) + ".gguf");
        banks.push_back(dir + "/pool" + std::to_string(k) + ".bank128");
        envs.push_back("POOL_GGUF_" + std::to_string(k));
        std::string err;
        std::size_t total = 0;
        check(write_fake_gguf(srcs[k], cuts[k].rows, total, err),
              "and pool " + std::to_string(k) + " writes them down behind a header: " + err);
        check(total == cuts[k].rows.size() * cuts[k].row_bytes,
              "whose payload range is exactly one whole row a row, not a byte more");
        check(::setenv(envs[k].c_str(), srcs[k].c_str(), 1) == 0,
              "and the file is reachable through the knob its index will name");
        payloads.push_back(total);
    }
    for (int k = 0; k + 1 < 5; ++k)
        check(cuts[k].row_bytes != cuts[k + 1].row_bytes,
              "pool " + std::to_string(k) + " and pool " + std::to_string(k + 1) + " cut rows of different lengths");
    check(cuts[0].row_bytes == cuts[4].row_bytes,
          "while pool 0 and pool 4 cut rows of one length, which is the pair length alone cannot tell apart");
    if (fails) {
        std::printf("bank128_read_test: %d failure(s) before the reader could start\n", fails);
        return 1;
    }

    // ---------------------------------------------------------------- 1. the bytes, five pools deep
    for (int k = 0; k < 5; ++k) {
        const Conf& c = kConfs[k];
        const std::string bank = banks[k];
        Idx made;
        std::string err;
        check(cut_bank(bank, "${" + envs[k] + "}", c, cuts[k], payloads[k], err, &made),
              "pool " + std::to_string(k) + " cuts into a bank: " + err);
        check(verify_bank(bank, made, err), "and the audit pass agrees with every byte of it: " + err);
        Reader rd;
        check(rd.open(bank, err), "pool " + std::to_string(k) + "'s bank opens for reading: " + err);
        if (!rd.is_open()) continue;
        check(rd.index().rows.size() == cuts[k].rows.size(), "and its row table holds one record a row");

        bool every_row = true;
        for (long long e = 0; e < (long long) cuts[k].rows.size(); ++e) {
            std::vector<unsigned char> got(cuts[k].row_bytes, 1);
            std::size_t n = 0;
            std::string one;
            if (!rd.read_row(e, (char*) got.data(), cuts[k].row_bytes, n, one)) {
                std::printf("FAIL: pool %d row %lld: %s\n", k, e, one.c_str());
                every_row = false;
                break;
            }
            if (n != cuts[k].row_bytes || got != cuts[k].rows[e]) {
                std::printf("FAIL: pool %d row %lld came back as %zu bytes that are not the mapped row\n", k, e, n);
                every_row = false;
                break;
            }
        }
        check(every_row, "one pread answers every row with the bytes the file's slicing answered, none shifted");

        {
            std::vector<unsigned char> hold;
            std::string one;
            const long long last = (long long) cuts[k].rows.size() - 1;
            check(read_bank_row(bank, last, hold, one) && hold == cuts[k].rows[last],
                  "and the same row answers for a caller that keeps no lease: " + one);
        }

        const efill::RowGeo bg = bank_geo(cuts[k].rg, rd, c.dtype);
        bool via_bank = true, no_mapping = true;
        for (long long e = 0; e < (long long) cuts[k].rows.size(); ++e) {
            std::vector<char> out(cuts[k].row_bytes, 0);
            if (!efill::fill_row(bg, e, out.data()) ||
                std::memcmp(out.data(), cuts[k].rows[e].data(), cuts[k].row_bytes) != 0) {
                via_bank = false;
                break;
            }
            efill::RowGeo bare = bg;
            bare.g = bare.u = bare.d = nullptr;
            bare.g_end = bare.u_end = bare.d_end = nullptr;
            std::vector<char> again(cuts[k].row_bytes, 0);
            if (!efill::fill_row(bare, e, again.data()) ||
                std::memcmp(again.data(), cuts[k].rows[e].data(), cuts[k].row_bytes) != 0) {
                no_mapping = false;
                break;
            }
        }
        check(via_bank, "fill_row() answers the bank's rows wherever a mapping of the model's own file used to");
        check(no_mapping, "no mapping pointer is in the geometry at all -- length is the only arithmetic");

        efill::Span sp[3];
        check(efill::read_spans(bg, 0, (long long) cuts[k].rows.size(), sp) == 0,
              "a streaming caller is told a bank row has no mapped span to hand back, rather than being handed a null");
        check(!efill::touch_row(bg, 0), "and warming a bank row warms no page of the model's mapping");
    }

    // ---------------------------------------------------------------- 2. what a bank refuses
    {
        std::string err;
        Reader r0, r1, r2, r4;
        check(r0.open(banks[0], err), "pool 0's bank is open to be refused through: " + err);
        check(r1.open(banks[1], err), "pool 1's bank too: " + err);
        check(r2.open(banks[2], err), "and pool 2's: " + err);
        check(r4.open(banks[4], err), "and the RAW bank's: " + err);
        if (r0.is_open() && r1.is_open() && r2.is_open() && r4.is_open()) {
            std::vector<char> out(cuts[1].row_bytes, 0);
            const efill::RowGeo longer = bank_geo(cuts[1].rg, r0, kConfs[1].dtype);
            check(!efill::fill_row(longer, 0, out.data()),
                  "a bank that cut 652 bytes a row is refused by a card that needs 1304, not padded to fit");
            out.assign(cuts[0].row_bytes, 0);
            const efill::RowGeo shorter = bank_geo(cuts[0].rg, r1, kConfs[0].dtype);
            check(!efill::fill_row(shorter, 0, out.data()),
                  "and the other way round too, because a bank's rows are read whole or not at all");

            efill::RowGeo wider = cuts[0].rg;
            wider.nexp = (long long) cuts[0].rows.size() + 1;
            wider.bank = r0.source();
            wider.bank_dtype = kConfs[0].dtype;
            out.assign(cuts[0].row_bytes, 0);
            check(!efill::fill_row(wider, wider.nexp - 1, out.data()),
                  "an expert this bank never cut is a refusal, not a row of zeros where a weight belongs");
            std::size_t got = 0;
            std::string one;
            check(!r0.read_row(wider.nexp - 1, out.data(), cuts[0].row_bytes, got, one), "the reader says so itself");
            want_err(one, "holds no row 3", "a row the table does not carry");

            check(!r0.read_row(0, out.data(), cuts[0].row_bytes - 1, got, one) && got == 0,
                  "a buffer one byte short is refused rather than filled with the front half of a row");
            want_err(one, "the buffer holds", "a short buffer");

            const efill::RowGeo named = bank_geo(cuts[2].rg, r2, "q4_k");
            std::vector<char> wide_out(cuts[2].row_bytes, 0);
            check(!efill::fill_row(named, 0, wide_out.data()),
                  "a dtype the index does not carry is refused even when every byte count agrees");
            const efill::RowGeo agreed = bank_geo(cuts[2].rg, r2, "q8_0");
            check(efill::fill_row(agreed, 0, wide_out.data()) &&
                      std::memcmp(wide_out.data(), cuts[2].rows[0].data(), cuts[2].row_bytes) == 0,
                  "and the name the index does carry answers the row");

            // The pair the lengths cannot separate: pool 4 cut rows of the same 652 bytes, out of another model.
            const efill::RowGeo refused = bank_geo(cuts[0].rg, r4, "q4_k");
            out.assign(cuts[0].row_bytes, 0);
            check(!efill::fill_row(refused, 0, out.data()),
                  "a RAW bank cannot vouch for a dtype, so a caller that asked for one is refused rather than trusted");
            const efill::RowGeo unnamed = bank_geo(cuts[0].rg, r4, nullptr);
            std::vector<char> guess(cuts[0].row_bytes, 0);
            check(efill::fill_row(unnamed, 0, guess.data()), "a caller that names no dtype is answered by it");
            check(std::memcmp(guess.data(), cuts[0].rows[0].data(), cuts[0].row_bytes) != 0,
                  "and that answer is another model's weights -- which is why a run that knows its type has to say so");
        }
    }

    // ---------------------------------------------------------------- 3. one byte moved inside a bank
    {
        Reader rd;
        std::string err;
        if (!rd.open(banks[3], err)) {
            check(false, "the 512-row pool opens to be spoiled: " + err);
        } else {
            const Row* r3 = row_at(rd.index(), 3);
            check(r3 != nullptr, "and its table answers row 3 by itself, among 512 records");
            std::vector<unsigned char> hold;
            check(r3 != nullptr && rd.read_row(3, hold, err) && hold == cuts[3].rows[3],
                  "row 3 reads clean before anything moves: " + err);
            const int fd = ::open(banks[3].c_str(), O_RDWR | O_CLOEXEC);
            check(fd >= 0, "and the bank can be reopened to be spoiled");
            if (r3 != nullptr && fd >= 0) {
                const std::size_t at = r3->off_in_bank + r3->bytes / 2;
                unsigned char one = 0;
                check(::pread(fd, &one, 1, (off_t) at) == 1, "the middle byte of the row can be read");
                one = (unsigned char) (one ^ 0xffu);
                check(::pwrite(fd, &one, 1, (off_t) at) == 1, "and written back flipped");
                // open() itself is untroubled: it proves the index's crc and the file's size, and neither of them moved
                Reader fresh;
                std::string one_err;
                check(fresh.open(banks[3], one_err), "a bank with one moved byte still opens: " + one_err);
                std::size_t got = 0;
                check(!fresh.read_row(3, (char*) hold.data(), r3->bytes, got, one_err),
                      "but its row is refused on the way out, once the bytes are in hand");
                want_err(one_err, "reads row 3 as", "a row whose bytes moved");
                check(got == r3->bytes, "and the reader says how much it read before noticing");
                fresh.verify_rows(false);
                hold.assign(r3->bytes, 0);
                check(fresh.read_row(3, (char*) hold.data(), r3->bytes, got, one_err) && got == r3->bytes,
                      "a caller that states it has its own outer check still gets its bytes: " + one_err);
                check(hold[0] == cuts[3].rows[3][0] && hold[r3->bytes / 2] != cuts[3].rows[3][r3->bytes / 2],
                      "and they are the bytes the file holds, the spoiled one exactly where it was spoiled");
                check(!verify_bank(banks[3], rd.index(), one_err), "the audit pass finds the same one byte");
                want_err(one_err, "reads row 3 as", "the audit pass over a moved byte");
                const unsigned char back = cuts[3].rows[3][r3->bytes / 2];
                check(::pwrite(fd, &back, 1, (off_t) at) == 1, "the byte goes back where it was");
                fresh.verify_rows(true);
                check(fresh.read_row(3, (char*) hold.data(), r3->bytes, got, one_err),
                      "and the row answers again: " + one_err);
                check(verify_bank(banks[3], rd.index(), one_err), "and the whole bank audits again: " + one_err);
            }
            if (fd >= 0) ::close(fd);
        }
    }

    // ---------------------------------------------------------------- 4. an index that stopped describing its bank
    {
        Reader rd;
        std::string err;
        check(!rd.open(dir + "/nothing.bank128", err), "a bank with no index beside it is not read at all");
        want_err(err, "cannot open", "a missing index");
        check(!rd.is_open(), "and a refused open leaves no descriptor and no half-state behind");

        std::string text;
        check(read_small(idx_path(banks[1]), text, err), "an index is text, so an operator can edit it: " + err);
        const std::string edited = replace_once(text, "\"nvme\"", "\"hdd\"");
        check(edited != text, "and the edit finds a tier word to change");
        check(write_atomic(dir + "/edited.bank128.idx", edited, err), "the edited index joins its own bank: " + err);
        check(!rd.open(dir + "/edited.bank128", err),
              "an edited value still parses -- tier_hint is still a word the table knows -- and is caught by the crc");
        want_err(err, "a bank index's crc reads", "a hand-edited index");
    }

    // ---------------------------------------------------------------- 5. whether an open lease still stands
    {
        Reader rd;
        std::string err;
        if (!rd.open(banks[1], err)) {
            check(false, "a lease opens to be asked whether it still stands: " + err);
        } else {
            bool same = false;
            check(rd.fresh(same, err) && same, "an untouched lease stands: " + err);
            Idx again = rd.index();
            again.family = "gpt_oss";
            again.idx_crc64 = 0;
            check(write_idx(idx_path(banks[1]), again, err), "a re-cut under the same name is written: " + err);
            check(rd.fresh(same, err) && same, "and the lease continues -- same bank, a row table that moved");
            check(rd.index().family == "gpt_oss", "and the reader took the new table, not the one it opened with");
            Idx other = rd.index();
            other.model_id = "somebody-elses-7b";
            other.idx_crc64 = 0;
            check(write_idx(idx_path(banks[1]), other, err), "and a re-cut as another asset is written: " + err);
            check(!rd.fresh(same, err), "a bank that turned into another asset is not the lease this reader holds");
            want_err(err, "this lease was granted for", "a lease over a re-cut asset");
            std::vector<unsigned char> hold;
            check(rd.read_row(0, hold, err) && hold == cuts[1].rows[0],
                  "and the rows it already promised are still answerable from the table it was granted: " + err);
        }

        Reader rd0;
        if (!rd0.open(banks[0], err)) {
            check(false, "a second lease opens to watch its file: " + err);
        } else {
            const int fd = ::open(banks[0].c_str(), O_RDWR | O_CLOEXEC);
            check(fd >= 0, "the leased bank can be reopened to be cut short");
            if (fd >= 0) {
                bool same = false;
                check(::ftruncate(fd, (off_t) (BANK_BYTES - 1)) == 0, "the last byte can be taken away");
                check(!rd0.fresh(same, err), "a lease notices its bank stopped being one bank of bytes");
                want_err(err, "no longer one bank", "a leased bank that shrank");
                Reader probe;
                check(!probe.open(banks[0], err), "a fresh lease on a short file is refused at open, not read short");
                want_err(err, "and a bank is", "a bank that stopped being 128 MiB");
                check(::ftruncate(fd, (off_t) BANK_BYTES) == 0, "put back to a bank,");
                check(rd0.fresh(same, err) && same, "the same lease stands again: " + err);
                ::close(fd);
            }
        }
    }

    // ---------------------------------------------------------------- 6. the source a bank was cut from
    {
        Reader armed;
        std::string err;
        check(armed.open(banks[4], err, true), "a lease armed for its source opens while the source stands: " + err);
        bool same = false;
        if (armed.is_open()) check(armed.fresh(same, err) && same, "and stands: " + err);
        const int fd = ::open(srcs[4].c_str(), O_WRONLY | O_APPEND | O_CLOEXEC);
        check(fd >= 0, "the source file can be reopened to grow");
        if (fd >= 0) {
            const unsigned char one = 0x5a;
            check(::write(fd, &one, 1) == 1, "one byte is enough to make it a different file");
            ::close(fd);
        }
        check(!armed.fresh(same, err), "an armed lease refuses to keep reading rows out of a source that grew");
        want_err(err, "has moved since", "a source that moved");
        Reader late;
        check(!late.open(banks[4], err, true), "and a new armed lease refuses to open at all");
        want_err(err, "has moved since", "an armed open after the source moved");
    }

    // ---------------------------------------------------------------- 7. one row at the very end of a bank
    {
        const std::string bank = dir + "/tail.bank128";
        const std::vector<unsigned char>& row = cuts[0].rows[0];
        const std::size_t at = BANK_BYTES - row.size();
        const int fd = ::open(bank.c_str(), O_RDWR | O_CREAT | O_TRUNC | O_CLOEXEC, 0644);
        bool ok = (fd >= 0);
        if (ok && ::ftruncate(fd, (off_t) BANK_BYTES) != 0) ok = false;
        if (ok && ::pwrite(fd, row.data(), row.size(), (off_t) at) != (ssize_t) row.size()) ok = false;
        if (ok && ::fsync(fd) != 0) ok = false;
        if (fd >= 0) ::close(fd);
        check(ok, "a bank can be written by hand with its one row lying against the end of it");

        Idx idx;
        idx.payload_class = (unsigned char) bankcls::L2Cold;
        idx.tag = TagGgufRow;
        idx.family = "qwen";
        idx.model_id = "tail-7b";
        idx.bank_index = 0;
        Row r;
        r.row_id = 0;
        r.off_in_bank = at;
        r.bytes = row.size();
        r.dtype = "q4_k";
        r.crc64 = crc64_xz(row.data(), row.size());
        idx.rows.push_back(r);
        idx.source.file_format = "gguf";
        idx.source.path_knob = "${TAIL_GGUF}";
        idx.source.payload_off = 0;
        idx.source.payload_bytes = row.size();
        idx.source.dtype = "q4_k";
        idx.source.size = row.size();
        idx.source.mtime = 1700000000LL;
        // A bank's check value covers the whole file, so the zero hole ahead of the row is part of it -- the same
        // arithmetic the builder folds when it pads, and the reason a row may be placed anywhere in a bank.
        unsigned long long hole = 0;
        std::vector<unsigned char> zero(1u << 20, 0);
        for (std::size_t pos = 0; pos < at;) {
            const std::size_t want = (at - pos < zero.size()) ? (at - pos) : zero.size();
            hole = crc64_xz(zero.data(), want, hole);
            pos += want;
        }
        idx.payload_crc64 = crc64_xz(row.data(), row.size(), hole);
        std::string err;
        check(write_idx(idx_path(bank), idx, err), "and its index is sealed by the same rules: " + err);
        Reader rd;
        check(rd.open(bank, err), "a bank whose row sits at byte " + std::to_string(at) + " opens: " + err);
        std::vector<unsigned char> hold;
        check(rd.read_row(0, hold, err) && hold == row, "one pread answers the offset the index wrote: " + err);
        check(verify_bank(bank, rd.index(), err),
              "the audit pass agrees, hole included: " + err);
        check(row_at(rd.index(), 1) == nullptr && row_at(rd.index(), -1) == nullptr,
              "and a table answers a row it does not hold with nothing, never with the row next door");
    }

    // ---------------------------------------------------------------- 8. a delta bank: written today, decoded tomorrow
    {
        // The three tags design 4.2 reserves for the OCuLink differential swaps. A graduation is allowed to write
        // one now, and nothing about the format has to be invented later for it: the bank, the index, the delta
        // record and the audit pass all work today.  What does not work today is reading a delta as a row -- those
        // bytes only mean something with a base added to them, and seating them under a running graph would answer
        // that layer wrong, which costs more than not seating it at all.  So every door into the bytes refuses, and
        // Step 2 opens it.  The twin is the proof: identical slices, identical offsets, only the tag different.
        static const struct { const char* name; unsigned char tag; } kDelta[] = {
            {"LOWRANK_DELTA", TagLowrankDelta},
            {"ACTIVE_CHAN_DELTA", TagActiveChanDelta},
            {"BITPLANE_SLICE", TagBitplaneSlice},
        };
        for (const auto& d : kDelta) {
            const std::string bank = dir + "/d-" + d.name + ".bank128";
            const std::string twin = dir + "/w-" + d.name + ".bank128";
            Delta rec;
            rec.kind = d.name;
            rec.base_digest = "0123456789abcdef0123456789abcdef";
            rec.rank = 8;
            rec.chan_mask_off = 4096;
            rec.plane_index = 1;
            std::string err;
            std::string one;
            const bool built = cut_bank(bank, "${" + envs[2] + "}", kConfs[2], cuts[2], payloads[2], err, nullptr,
                                        d.tag, &rec);
            check(built, "a graduation can write a " + std::string(d.name) + " bank: " + err);
            check(cut_bank(twin, "${" + envs[2] + "}", kConfs[2], cuts[2], payloads[2], err),
                  "and the same slices under a whole-row tag: " + err);

            Reader rd, wd;
            const bool opened = rd.open(bank, err);
            check(opened, "a " + std::string(d.name) + " bank opens -- the contract holds without a decoder: " + err);
            check(wd.open(twin, err), "and so does its whole-row twin: " + err);
            if (opened && rd.is_open()) {
                check(rd.index().tag == d.tag && std::string(tag_name(rd.index().tag)) == d.name,
                      "the tag comes back out of the index by its exact name");
                check(delta_tag(rd.index().tag), "and bank128 itself calls it a delta, from its own dictionary");
                check(rd.index().delta.kind == d.name && rd.index().delta.base_digest == rec.base_digest &&
                          rd.index().delta.rank == rec.rank &&
                          rd.index().delta.chan_mask_off == rec.chan_mask_off &&
                          rd.index().delta.plane_index == rec.plane_index,
                      "and the delta record round-trips: without the base digest a clean drop could never be rebuilt");
                check(rd.index().rows.size() == cuts[2].rows.size(),
                      "and its row table is the table a whole-row bank would carry");

                std::vector<unsigned char> hold;
                check(!rd.read_row(0, hold, one), "a row of it is refused rather than read as a row");
                want_err(one, "Step 2 decodes the deltas", "a delta bank's row");
                want_err(one, d.name, "and the refusal names the tag it refused");
                check(!read_bank_row(bank, 0, hold, one), "and so does the one-call helper every caller reaches for");
                want_err(one, "Step 2 decodes the deltas", "read_bank_row() against a delta bank");

                const efill::RowGeo bg = bank_geo(cuts[2].rg, rd, kConfs[2].dtype);
                std::vector<char> out(cuts[2].row_bytes, 0);
                check(!efill::fill_row(bg, 0, out.data()),
                      "and fill_row()'s BANK128 branch, the tier's own door, refuses it too");

                // The audit pass needs no decoder: a delta bank is auditable, and therefore clean-droppable against
                // its base, exactly like a whole-row bank is clean-droppable against the model's own file.
                check(verify_bank(bank, rd.index(), one), "the audit pass still walks a delta bank: " + one);
            }
            if (wd.is_open()) {
                const efill::RowGeo wg = bank_geo(cuts[2].rg, wd, kConfs[2].dtype);
                std::vector<char> out(cuts[2].row_bytes, 0);
                std::size_t got = 0;
                check(wd.read_row(0, out.data(), cuts[2].row_bytes, got, one) && got == cuts[2].row_bytes,
                      "the twin reads its first row with one pread: " + one);
                check(efill::fill_row(wg, 0, out.data()) &&
                          std::memcmp(out.data(), cuts[2].rows[0].data(), cuts[2].row_bytes) == 0,
                      "and its row answers byte for byte, so it was the tag and nothing else that refused");
            }
            ::unlink(bank.c_str());
            ::unlink(idx_path(bank).c_str());
            ::unlink(twin.c_str());
            ::unlink(idx_path(twin).c_str());
        }
    }

    for (int k = 0; k < 5; ++k) {
        ::unlink(srcs[k].c_str());
        ::unlink(banks[k].c_str());
        const std::string ip = idx_path(banks[k]);
        ::unlink(ip.c_str());
    }
    for (const char* name : {"edited.bank128.idx", "tail.bank128", "tail.bank128.idx"}) {
        const std::string victim = dir + "/" + name;
        ::unlink(victim.c_str());
    }
    ::rmdir(dir.c_str());

    std::printf("bank128_read_test: %s (%d failures)\n", fails ? "FAILED" : "ok", fails);
    return fails ? 1 : 0;
}
