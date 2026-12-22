// Step 4a: the L4 / L5 ledger read at the engine's own boundary (src/l4_catalog.hpp), on the CPU alone with no CUDA
// anywhere and no card in sight. What has to be true before Step 4b starts spending the answer (docs/
// step4_unified_bank_catalog_design.md 3, and the five points the design records as settled):
//
//   1. the anchor. An asset's row numbers become absolute as `row_base + row_id`, a ledger written before Step 4a
//      carries no `row_base` and means 0, its bytes stay the bytes they were, and a negative or a non-number is
//      refused by name rather than read as zero. A plan's `row_base` lands on every bank of the cut it describes.
//   2. the table over the engine's own 48 x 512 = 24,576 rows: banks cut layer by layer (the existing gatec-l47
//      asset, whose index numbers rows 0..511), a cut whose ids are already absolute, an original with no index at
//      all, an archive asset whose file is not mounted, a second ledger claiming rows the first already owns, and an
//      asset that runs past the model's last row. Every one of those is counted, and none of them takes a row away
//      from the answer it did not win.
//   3. the route gate, per row: the archive is shut out of a decode miss and of a prompt batch -- and the pages-back
//      promise does not talk it open -- while a promote, a split and a catalog pass may read it. A row the table does
//      not know is the read that has always happened, so it is allowed, and so is a row outside the model.
//   4. a ledger that will not parse is refused with its path and the table keeps answering; a ledger that moves and
//      no longer parses keeps the last good answers whole (refresh -1); a bank whose file moved out from under its
//      recorded size drops out and its rows go back to the original; and a ledger that heals is rebuilt (refresh >= 1).
//   5. FNX_L4_CATALOG unset is nothing at all: not armed, nothing opened, no table allocated, no answer, no refusal,
//      and not one word printed -- measured in a forked child with its own stderr redirected into a file, because
//      "printed nothing" is a fact about bytes and not about a comment. Set, the same child reads the same ledgers
//      through the knob and says the line.
// Exit 0 when all pass; each failure printed.
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include <fcntl.h>
#include <time.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>

#include "../src/bank_split.hpp"
#include "../src/l4_catalog.hpp"

namespace book = fnx::bank128;
namespace bankcls = fnx::l2::bankcls;
namespace cut128 = fnx::split128;
namespace tier = fnx::tier;
using namespace fnx::l4cat;

static int fails = 0;
static void check(bool ok, const std::string& m) {
    if (!ok) {
        std::printf("FAIL: %s\n", m.c_str());
        ++fails;
    }
}

static void want_err(const std::string& err, const std::string& needle, const std::string& what) {
    if (err.find(needle) == std::string::npos) {
        std::printf("FAIL: %s refused with %s, which does not say \"%s\"\n", what.c_str(), err.c_str(), needle.c_str());
        ++fails;
    }
}

// One text bent in exactly one place, so a fixture that could not find what it meant to bend says so, instead of
// quietly testing a string nobody wrote.
static std::string erase_once(std::string s, const std::string& needle, bool& found) {
    const size_t at = s.find(needle);
    found = (at != std::string::npos);
    if (found) s.erase(at, needle.size());
    return s;
}

static std::string replace_once(std::string s, const std::string& needle, const std::string& with, bool& found) {
    const size_t at = s.find(needle);
    found = (at != std::string::npos);
    if (found) s.replace(at, needle.size(), with);
    return s;
}


static const int kNL = 48;                 // model.hpp:43, the shape this split's engine is built with
static const int kNEXP = 512;
static const long long kRows = (long long) kNL * kNEXP;    // 24,576: the table's length, and the only one it has
static const long long kL47 = 47LL * 512LL;                // 24,064: layer 47's first absolute row
static const std::size_t kRowBytes = 2662400;              // layer 47's wide row: gate, up and down together
static const std::size_t kBankBytes = 134217728;           // 128 MiB: one bank, and nothing else

static std::string scratch() {
    const char* t = std::getenv("TMPDIR");
    std::string tmpl = std::string((t && *t) ? t : ".") + "/l4_catalog_XXXXXX";
    std::vector<char> buf(tmpl.begin(), tmpl.end());
    buf.push_back('\0');
    char* made = ::mkdtemp(buf.data());
    return made ? std::string(made) : std::string();
}

// A file of exactly `bytes`, sparse: nothing in Step 4a reads a bank's payload, and a fixture that wrote 128 MiB of
// pattern per asset would spend the test's whole budget on bytes no assertion looks at. What the ledger records about
// the file is measured from the file itself, so no number below is a figure nobody checked.
static bool put_sparse(const std::string& path, std::size_t bytes) {
    const int fd = ::open(path.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0644);
    if (fd < 0) return false;
    if (::ftruncate(fd, (off_t) bytes) != 0) {
        ::close(fd);
        return false;
    }
    return ::close(fd) == 0;
}

static bool stat_as(const std::string& path, unsigned long long& size, long long& mtime_ns) {
    struct stat st;
    if (::stat(path.c_str(), &st) != 0) return false;
    size = (unsigned long long) st.st_size;
    mtime_ns = (long long) st.st_mtim.tv_sec * 1000000000LL + (long long) st.st_mtim.tv_nsec;
    return true;
}

// One bank's index, written the way the cut writes it: rows in row order, each at the offset the packer left it,
// every field the ledger is going to repeat. The row ids are the bank's own -- what makes them absolute is the
// ledger's row_base, which is the whole subject of section 1.
static bool make_idx(const std::string& path, const std::string& model_id, long long bank_index,
                     const std::string& tier_hint, long long first_row_id, int n_rows, std::string& err) {
    book::Idx ix;
    ix.payload_class = (unsigned char) bankcls::ColdStream;
    ix.tag = book::TagGgufRow;
    ix.family = "qwen";
    ix.model_id = model_id;
    ix.bank_index = bank_index;
    ix.tier_hint = tier_hint;
    ix.source.file_format = "gguf";
    ix.source.path_knob = "${L4T_SRC}";
    ix.source.payload_off = 0;
    ix.source.payload_bytes = 1u << 20;
    ix.source.dtype = "iq4_xs";
    ix.source.size = 1ULL << 30;
    ix.source.mtime = 1700000000;
    std::size_t at = 0;
    for (int k = 0; k < n_rows; ++k) {
        book::Row r;
        r.row_id = first_row_id + k;
        r.off_in_bank = at;
        r.bytes = kRowBytes;
        r.dtype = "iq4_xs";
        r.quant = "iq4_xs";
        r.crc64 = (unsigned long long) (0x9e3779b97f4a7c15ULL + (unsigned long long) (k + 1) * 0x100000001b3ULL);
        ix.rows.push_back(r);
        at += kRowBytes;
    }
    ix.payload_crc64 = 0x0123456789abcdefULL;
    return book::write_idx(path, ix, err);
}

// One ledger record for a bank: the knob form, the index beside it, and the size and mtime read off the files.
static tier::Asset bank_asset(const std::string& knob, const std::string& leaf, const std::string& model_id,
                              const std::string& where, long long row_base, bool payload_there) {
    tier::Asset a;
    a.path_knob = knob + "/" + leaf;
    a.idx_knob = a.path_knob + book::IDX_SUFFIX;
    a.tier_hint = where;
    a.payload_class = (unsigned char) bankcls::ColdStream;
    a.format_tag = "GGUF_ROW";
    a.row_base = row_base;
    unsigned long long sz = 0;
    long long mt = 0;
    if (payload_there) {
        std::string got;
        std::string e;
        if (book::resolve_ref(a.path_knob, got, e) && stat_as(got, sz, mt)) {
            a.size = sz;
            a.mtime_ns = mt;
        }
    }
    if (a.size == 0) {
        a.size = kBankBytes;                 // what the ledger priced, whether or not the file is mounted today
        a.mtime_ns = 1700000001000000000LL;
    }
    a.payload_crc64 = 0x0123456789abcdefULL;   // the index's own seal, repeated: check_asset compares the two
    (void) model_id;
    return a;
}

static tier::Asset gguf_asset(const std::string& knob, const std::string& leaf) {
    tier::Asset a;
    a.path_knob = knob + "/" + leaf;
    a.idx_knob = "";                 // an entry with no index beside it is an original
    a.tier_hint = "nvme";
    a.payload_class = (unsigned char) bankcls::ColdStream;
    a.format_tag = "GGUF_ROW";
    unsigned long long sz = 0;
    long long mt = 0;
    std::string got, e;
    if (book::resolve_ref(a.path_knob, got, e) && stat_as(got, sz, mt)) {
        a.size = sz;
        a.mtime_ns = mt;
    }
    return a;
}

static bool write_ledger(const std::string& path, const std::string& model_id,
                         const std::vector<tier::Asset>& assets, std::string& err,
                         const std::string& note =
                             "the Step 4a desk fixture: layer 47's banks, one absolute cut, one original and one "
                             "archive asset") {
    tier::Manifest m;
    m.model_id = model_id;
    m.family = "qwen";
    m.quant = "iq4_xs";
    m.arch_note = note;   // the one field a rewrite can move the ledger's own stamp with
    m.nvme_knob = "${L4T_NVME}";
    m.hdd_knob = "${L4T_HDD}";
    m.assets = assets;
    m.split.bank_bytes = kBankBytes;
    m.split.rows_per_bank_max = 10;
    m.split.generated_at = "1700000000";
    m.split.tool_version = "l4_catalog_engine_test-1";
    return tier::write_manifest(path, m, err);
}

static bool read_file(const std::string& path, std::string& out) {
    std::string e;
    return book::read_small(path, out, e);
}

static long long file_bytes(const std::string& path) {
    struct stat st;
    return ::stat(path.c_str(), &st) == 0 ? (long long) st.st_size : -1;
}

// ------------------------------------------------------------------ the two knob positions, in a child process
// The knob is read once per process (l4_catalog.hpp's `static const char*`), so the two positions cannot be tried
// one after the other in the parent. A fork gets a fresh copy of that static for the price of a clone, and the
// child's stderr goes into a file so "printed nothing" is measured rather than asserted.
static int child_run(const std::string& knob_value, const std::string& log, const char* const* ledgers,
                     int n_ledgers) {
    std::string list;
    for (int k = 0; k < n_ledgers; ++k) {
        if (k) list += ":";
        list += ledgers[k];
    }
    const pid_t pid = ::fork();
    if (pid < 0) return -99;
    if (pid == 0) {
        if (!::freopen(log.c_str(), "w", stderr)) return -98;
        ::setenv("FNX_L4_CATALOG", knob_value.c_str(), 1);
        int rc = 0;
        std::string err;
        Ledger L;
        if (knob_value.empty()) {
            if (armed()) rc = 1;
            if (L.open(kNL, kNEXP, "", err)) rc = 2;
            if (L.opened()) rc = 3;
            if (L.rows() != 0) rc = 4;
            if (L.answer(kL47) != nullptr) rc = 5;
            if (L.refresh(err) != 0) rc = 6;
            std::string why;
            if (!L.route_ok(kL47, (unsigned char) tier::RouteDecodeHot, false, why)) rc = 7;
            L.say("off");
            L.say(nullptr);
        } else {
            if (!armed()) rc = 1;
            if (!L.open(kNL, kNEXP, "", err)) rc = 2;
            if (!L.opened()) rc = 3;
            if (L.rows() != (int) kRows) rc = 4;
            const Answer* a = L.answer(kL47);
            if (!a || !a->bank || a->row_id != 0) rc = 5;
            L.say("load");
        }
        ::fflush(stderr);
        _exit(rc);
    }
    int st = 0;
    if (::waitpid(pid, &st, 0) < 0) return -98;
    if (!WIFEXITED(st)) return -97;
    return WEXITSTATUS(st);
}

int main() {
    // The ambient environment must not decide what the off position means.
    ::unsetenv("FNX_L4_CATALOG");

    const std::string dir = scratch();
    if (dir.empty()) {
        std::printf("FAIL: no scratch directory\n");
        return 1;
    }
    const std::string nvme = dir + "/nvme";
    const std::string hdd = dir + "/hdd";
    if (::mkdir(nvme.c_str(), 0777) != 0 || ::mkdir(hdd.c_str(), 0777) != 0) {
        std::printf("FAIL: the scratch tiers could not be made under %s\n", dir.c_str());
        return 1;
    }
    ::setenv("L4T_NVME", nvme.c_str(), 1);
    ::setenv("L4T_HDD", hdd.c_str(), 1);

    // the mother ship, the archive's file, and the source every index names
    const std::string mother = nvme + "/mother.gguf";
    if (!put_sparse(mother, 1ULL << 30)) {
        std::printf("FAIL: no mother ship to point at\n");
        return 1;
    }
    ::setenv("L4T_SRC", mother.c_str(), 1);

    // six banks: five on the working drive, one whose payload is not mounted. The last two belong to the other two
    // ledgers, so a row can be claimed twice and an asset can run past the model.
    std::string err;
    struct Fix {
        std::string leaf, model_id, where;
        long long row_base;
        long long first_id;
        int n_rows;
        bool payload;
    };
    const Fix fixes[] = {
        {"plain-0000.bank128", "l4t-mother", "nvme", kL47, 0, 10, true},
        {"plain-0001.bank128", "l4t-mother", "nvme", kL47, 10, 3, true},
        {"plain-abs.bank128", "l4t-mother", "nvme", 0, 512, 3, true},
        {"plain-hdd.bank128", "l4t-mother", "hdd", kL47, 13, 3, false},
        {"clone-0000.bank128", "l4t-clone", "nvme", kL47, 0, 3, true},
        {"over-0000.bank128", "l4t-over", "nvme", 24570, 0, 8, true},
        {"clone-0001.bank128", "l4t-clone", "nvme", kL47, 20, 2, true},
    };
    std::vector<std::string> made;
    for (const Fix& f : fixes) {
        const std::string knob = (f.where == "hdd") ? "${L4T_HDD}" : "${L4T_NVME}";
        const std::string under = (f.where == "hdd") ? hdd : nvme;
        if (f.payload && !put_sparse(under + "/" + f.leaf, kBankBytes)) {
            std::printf("FAIL: no bank at %s\n", (under + "/" + f.leaf).c_str());
            return 1;
        }
        if (!make_idx(under + "/" + f.leaf + book::IDX_SUFFIX, f.model_id, 0, f.where, f.first_id, f.n_rows, err)) {
            std::printf("FAIL: no index for %s: %s\n", f.leaf.c_str(), err.c_str());
            return 1;
        }
        made.push_back(knob + "/" + f.leaf);
    }

    const std::string led0 = dir + "/l4t-mother.manifest";
    const std::string led1 = dir + "/l4t-clone.manifest";
    const std::string led2 = dir + "/l4t-over.manifest";
    {
        std::vector<tier::Asset> v;
        v.push_back(gguf_asset("${L4T_NVME}", "mother.gguf"));
        for (std::size_t k = 0; k < 4; ++k) {
            const Fix& f = fixes[k];
            v.push_back(bank_asset((f.where == "hdd") ? "${L4T_HDD}" : "${L4T_NVME}", f.leaf, f.model_id, f.where,
                                   f.row_base, f.payload));
        }
        if (!write_ledger(led0, "l4t-mother", v, err)) {
            std::printf("FAIL: the mother ledger could not be written: %s\n", err.c_str());
            return 1;
        }
    }
    {
        std::vector<tier::Asset> v;
        const Fix& f = fixes[4];
        v.push_back(bank_asset("${L4T_NVME}", f.leaf, f.model_id, f.where, f.row_base, f.payload));
        const Fix& kept = fixes[6];
        v.push_back(bank_asset("${L4T_NVME}", kept.leaf, kept.model_id, kept.where, kept.row_base, kept.payload));
        if (!write_ledger(led1, "l4t-clone", v, err)) {
            std::printf("FAIL: the clone ledger could not be written: %s\n", err.c_str());
            return 1;
        }
    }
    {
        std::vector<tier::Asset> v;
        const Fix& f = fixes[5];
        v.push_back(bank_asset("${L4T_NVME}", f.leaf, f.model_id, f.where, f.row_base, f.payload));
        if (!write_ledger(led2, "l4t-over", v, err)) {
            std::printf("FAIL: the over ledger could not be written: %s\n", err.c_str());
            return 1;
        }
    }

    // ---------------------------------------------------------------- 1. the anchor
    {
        tier::Manifest m;
        std::vector<tier::Asset> v;
        v.push_back(gguf_asset("${L4T_NVME}", "mother.gguf"));
        v.push_back(bank_asset("${L4T_NVME}", "plain-0000.bank128", "l4t-mother", "nvme", 0, true));
        if (!write_ledger(dir + "/zero.manifest", "l4t-zero", v, err)) {
            std::printf("FAIL: a ledger of zero anchors could not be written: %s\n", err.c_str());
            return 1;
        }
        tier::Manifest back;
        check(tier::load_manifest(dir + "/zero.manifest", back, err), "a ledger with no anchor is read: " + err);
        check(back.assets.size() == 2 && back.assets[1].row_base == 0,
              "and an asset that named no anchor sits at 0, which is what it sat at before this field existed");
        const std::string zero_text = back.dump();
        check(zero_text.find("row_base") == std::string::npos,
              "and the text of a ledger that needs no anchor does not mention one: every ledger written before "
              "Step 4a keeps the bytes it was written with");

        back.assets[1].row_base = kL47;
        const std::string anchored = back.dump();
        check(anchored.find("\"row_base\":24064") != std::string::npos,
              "an anchor of layer 47 is written as 24064, the row Step 2's ledgers already spell layer * NEXP + expert");
        tier::Manifest again;
        check(tier::parse_manifest(anchored, again, err), "and the anchored ledger reads back: " + err);
        check(again.assets.size() == 2 && again.assets[1].row_base == kL47,
              "the anchor survives the round trip, and its neighbour keeps its own");
        check(again.dump() == anchored, "dump, parse, dump: the second text is the first byte for byte");

        const size_t at = anchored.find("\"resident_default\":false}");
        check(at != std::string::npos, "the fixture found the asset it means to bend");
        if (at != std::string::npos) {
            bool found = false;
            const std::string bad_text =
                replace_once(anchored, "\"resident_default\":false}",
                             "\"resident_default\":false,\"row_base\":\"nope\"}", found);
            check(found, "the fixture found an asset that closes without an anchor, and bent that one");
            tier::Manifest bad;
            check(!tier::parse_manifest(bad_text, bad, err), "an anchor that is not a number is refused");
            want_err(err, "row_base", "the refusal names the field");
            const std::string neg =
                replace_once(anchored, "\"resident_default\":false}",
                             "\"resident_default\":false,\"row_base\":-1}", found);
            tier::Manifest below;
            check(!tier::parse_manifest(neg, below, err), "an anchor below zero is refused");
            want_err(err, "below zero", "and says why");
        }
    }

    // ---------------------------------------------------------------- 5. a cut's anchor lands on every bank it wrote
    {
        const std::string plan_json =
            "{\"model_id\":\"l4t-cut\",\"family\":\"qwen\",\"payload_class\":\"COLD_STREAM\","
            "\"format_tag\":\"GGUF_ROW\",\"dirty\":false,\"rows_per_bank_max\":0,\"first_bank_index\":0,"
            "\"out_knob\":\"${L4T_NVME}\",\"asset_prefix\":\"cut\",\"row_base\":24064,"
            "\"source\":{\"file_format\":\"gguf\",\"path_knob\":\"${L4T_SRC}\",\"payload_off\":0,"
            "\"payload_bytes\":1048576,\"dtype\":\"iq4_xs\"},\"manifest\":{\"path\":\"" + led0 + "\","
            "\"nvme_knob\":\"${L4T_NVME}\",\"hdd_knob\":\"${L4T_HDD}\",\"quant\":\"iq4_xs\","
            "\"arch_note\":\"the same fixture\"},"
            "\"flat\":{\"first_row\":0,\"first_off\":0,\"row_bytes\":4096,\"count\":2,\"dtype\":\"iq4_xs\","
            "\"quant\":\"iq4_xs\"}}";
        cut128::Plan p;
        check(p.from_json(plan_json, err), "a plan that names its anchor is read: " + err);
        check(p.row_base == kL47, "and the plan carries it");
        bool found = false;
        const std::string plain = erase_once(plan_json, ",\"row_base\":24064", found);
        check(found, "the anchor the fixture means to take out is where it wrote it");
        cut128::Plan absent;
        check(absent.from_json(plain, err), "a plan written before Step 4a is read: " + err);
        check(absent.row_base == 0, "and it anchors at nothing, which is what it anchored at then");
        const std::string negative = replace_once(plan_json, "\"row_base\":24064", "\"row_base\":-3", found);
        check(found, "and the anchor it means to bend below zero is there too");
        cut128::Plan below;
        check(!below.from_json(negative, err), "a plan anchored below the model's first row is refused");
        want_err(err, "below zero", "and the refusal says which number it means");
        // A delta plan carries the same anchor: its rows keep their base's row ids, so a difference cut for layer
        // 47's experts 500 and 501 numbers them 500 and 501 and sits at 47 * 512 -- which is how one number finds
        // the plain bank and its difference (design 2.2), the thing Step 2's ledgers have always spelled out.
        const std::string delta_json =
            "{\"model_id\":\"l4t-cut-delta\",\"family\":\"qwen\",\"payload_class\":\"DISTILL_RW\","
            "\"format_tag\":\"LOWRANK_DELTA\",\"dirty\":false,\"rows_per_bank_max\":0,\"first_bank_index\":0,"
            "\"out_knob\":\"${L4T_NVME}\",\"asset_prefix\":\"cutd\",\"rank\":1,\"plane_index\":0,"
            "\"quant\":\"iq4_xs\",\"row_base\":24564,"
            "\"base\":{\"path_knob\":\"${L4T_NVME}/plain-0000.bank128\","
            "\"idx_knob\":\"${L4T_NVME}/plain-0000.bank128.idx\",\"payload_off\":0,\"row_bytes\":2662400,"
            "\"first_row\":500,\"count\":2,\"dtype\":\"iq4_xs\"},"
            "\"diff\":{\"file_format\":\"safetensors\",\"path_knob\":\"${L4T_SRC}\",\"payload_off\":0,"
            "\"first_row\":500,\"count\":2,\"elems_per_row\":122880},"
            "\"manifest\":{\"path\":\"" + led0 + "\",\"nvme_knob\":\"${L4T_NVME}\",\"hdd_knob\":\"${L4T_HDD}\","
            "\"quant\":\"iq4_xs\",\"arch_note\":\"a difference at layer 47\"}}";
        cut128::DeltaPlan dp;
        check(dp.from_json(delta_json, err), "a delta plan that names its anchor is read: " + err);
        check(dp.row_base == kL47 + 500, "and carries it, so its rows land on 24564 and 24565 and nowhere else");
        const std::string delta_plain = erase_once(delta_json, ",\"row_base\":24564", found);
        check(found, "the delta anchor the fixture means to take out is where it wrote it");
        cut128::DeltaPlan delta_absent;
        check(delta_absent.from_json(delta_plain, err), "a delta plan written before Step 4a is read: " + err);
        check(delta_absent.row_base == 0, "and it anchors at nothing, which is what it anchored at then");
        const std::string delta_neg = replace_once(delta_json, "\"row_base\":24564", "\"row_base\":-1", found);
        check(found, "and the delta anchor it means to bend is there too");
        cut128::DeltaPlan delta_below;
        check(!delta_below.from_json(delta_neg, err), "a delta plan anchored below the model's first row is refused");
        want_err(err, "below zero", "and says which number it means");

        // The ledger this cut would write, from two banks it really wrote: an anchor is worth nothing if it does not
        // reach the records, and this is the only path from a plan to a ledger.
        std::vector<cut128::Bank> banks;
        for (int k = 0; k < 2; ++k) {
            cut128::Bank b;
            b.path = nvme + "/cut-000" + std::to_string(k) + ".bank128";
            if (!put_sparse(b.path, kBankBytes)) {
                std::printf("FAIL: no cut bank at %s\n", b.path.c_str());
                return 1;
            }
            if (!make_idx(b.path + book::IDX_SUFFIX, "l4t-cut", k, "nvme", kL47 + k * 4, 4, err)) {
                std::printf("FAIL: no index for a cut bank: %s\n", err.c_str());
                return 1;
            }
            if (!book::load_idx(b.path + book::IDX_SUFFIX, b.idx, err)) {   // what the cut itself leaves in hand
                std::printf("FAIL: the index a cut bank wrote cannot be read back: %s\n", err.c_str());
                return 1;
            }
            banks.push_back(b);
        }
        tier::Manifest written;
        check(p.ledger(banks, {}, written, err), "the cut's ledger is written: " + err);
        bool all_anchored = (written.assets.size() == 2);
        for (std::size_t k = 0; k < written.assets.size(); ++k)
            if (written.assets[k].row_base != kL47) all_anchored = false;
        check(all_anchored, "two banks, two records, and every one of them carries the anchor: a layer cut from 0 and "
                            "a full-model cut meet in one absolute row space");

        // the same for a delta cut, whose rows keep their base's ids
        std::vector<cut128::Bank> dbanks;
        {
            cut128::Bank b;
            b.path = nvme + "/cutd-0000.bank128";
            if (!put_sparse(b.path, kBankBytes)) {
                std::printf("FAIL: no delta bank\n");
                return 1;
            }
            book::Idx ix;
            ix.payload_class = (unsigned char) bankcls::DistillRw;
            ix.tag = book::TagLowrankDelta;
            ix.family = "qwen";
            ix.model_id = "l4t-cut-delta";
            ix.bank_index = 0;
            ix.tier_hint = "nvme";
            ix.source.file_format = "gguf";
            ix.source.path_knob = "${L4T_SRC}";
            ix.source.payload_off = 0;
            ix.source.payload_bytes = 1u << 20;
            ix.source.dtype = "iq4_xs";
            ix.source.size = 1ULL << 30;
            ix.source.mtime = 1700000000;
            for (int k = 0; k < 2; ++k) {
                book::Row r;
                r.row_id = 500 + k;
                r.off_in_bank = (std::size_t) k * kRowBytes;
                r.bytes = kRowBytes;
                r.dtype = "iq4_xs";
                r.quant = "iq4_xs";
                r.crc64 = 0x0123456789abcdefULL + (unsigned long long) k;
                ix.rows.push_back(r);
            }
            ix.delta.kind = "LOWRANK_DELTA";
            ix.delta.base_digest = "5a43dd85f6b147f4";
            ix.delta.rank = 1;
            ix.payload_crc64 = 0x0123456789abcdefULL;
            if (!book::write_idx(b.path + book::IDX_SUFFIX, ix, err)) {
                std::printf("FAIL: no index for the delta bank: %s\n", err.c_str());
                return 1;
            }
            b.idx = ix;   // the cut keeps the index it wrote, and the ledger is written from it
            dbanks.push_back(b);
        }
        tier::Manifest dwritten;
        check(cut128::delta_ledger(dp, dbanks, dwritten, err), "the delta's ledger is written: " + err);
        check(dwritten.assets.size() == 1 && dwritten.assets[0].row_base == kL47 + 500,
              "and a difference cut under an anchor sits at the same absolute rows as the bank it adds itself onto");
    }

    // ---------------------------------------------------------------- the two knob positions (forked, before anything moves)
    {
        const char* const ledgers[3] = {led0.c_str(), led1.c_str(), led2.c_str()};
        const int off_rc = child_run("", dir + "/off.log", ledgers, 3);
        check(off_rc == 0, "the unset position answers nothing at all (child rc=" + std::to_string(off_rc) + ")");
        check(file_bytes(dir + "/off.log") == 0, "and it says not one word: the redirected stderr holds 0 bytes");

        const int on_rc = child_run(led0 + ":" + led1 + ":" + led2, dir + "/on.log", ledgers, 3);
        check(on_rc == 0, "the same ledgers through FNX_L4_CATALOG build the same table (child rc=" +
                              std::to_string(on_rc) + ")");
        std::string said;
        check(read_file(dir + "/on.log", said), "the armed position can read its own line back");
        check(said.find("fnx: l4cat: load:") != std::string::npos, "the line names the boundary it was said at");
        check(said.find("of 24576 rows") != std::string::npos, "and the table's length, which is the model's rows");
        check(said.find("decode refuses 1") != std::string::npos,
              "and the one archive asset the gate closes for a decode miss");
    }

    // ---------------------------------------------------------------- 2. the table
    Ledger L;
    {
        const std::string list = led0 + ":" + led1 + ":" + led2;
        check(L.open_list(list.c_str(), kNL, kNEXP, "", err), "the three ledgers are read: " + err);
        check(L.opened(), "and the table is open");
        check(L.rows() == (int) kRows, "the table is one entry per row of this model, no more and no less");
        const Counts& c = L.counts();
        check(c.ledgers == 3, "three ledgers, in the order they were named (got " + std::to_string(c.ledgers) +
                              ", refused " + std::to_string(c.ledgers_refused) + ": " + L.why() + ")");
        check(c.assets == 8, "eight assets, the original among them (got " + std::to_string(c.assets) + ")");
        check(c.originals == 1, "one of them an original, with no index beside it (got " +
                                std::to_string(c.originals) + ")");
        check(c.rows_total == (int) kRows, "the model's row count, not a number a fixture hoped for");
        check(c.rows_bank == 27, "27 rows answer from a cut bank: 10 + 3 + 3 from layer 47 and the absolute cut, "
                                 "3 from the archive, the clone's 2 that nobody had taken and 6 from the over asset; "
                                 "its other 3 walked onto rows the mother ledger already owned and won none (got " +
                                 std::to_string(c.rows_bank) + ")");
        check(c.rows_present == 24, "24 of them with their payload at the recorded size; the archive's 3 are there "
                                    "as a fact and not as bytes (got " + std::to_string(c.rows_present) + ")");
        check(c.payload_missing == 1, "one asset whose file is not mounted, counted rather than guessed at (got " +
                                      std::to_string(c.payload_missing) + ")");
        check(c.rows_conflict == 3, "three rows the clone claimed after the mother had them, and took none of the "
                                    "three (got " + std::to_string(c.rows_conflict) + ")");
        check(c.rows_range == 2, "two rows the over cut named that this model does not have (got " +
                                 std::to_string(c.rows_range) + ")");
        check(c.decode_refused == 1 && c.prefill_refused == 1, "the archive asset is shut out of both hot routes");
        check(c.stats == 7, "one stat per asset that carries an index -- the mounted one and the missing one each "
                            "cost one, and an original costs none (got " + std::to_string(c.stats) + ")");

        const Answer* a0 = L.answer(kL47);
        check(a0 && a0->bank && a0->row_id == 0, "layer 47's first expert answers from the bank cut under row_base");
        check(a0 && L.asset_of(*a0) && L.asset_of(*a0)->path_knob.find("plain-0000") != std::string::npos,
              "and it names the bank it came from, not a number a caller has to remember");
        const Answer* a2 = L.answer(kL47 + 12);
        check(a2 && a2->bank && a2->row_id == 12, "the second bank of the same layer continues where the first ended");
        const Answer* abs512 = L.answer(512);
        check(abs512 && abs512->bank && abs512->row_id == 512,
              "a cut whose ids are already absolute needs no anchor and lands where it said");
        check(!L.answer(515)->bank, "one row past that cut is the mother ship's again, which is today's answer");
        const Answer* arch = L.answer(kL47 + 13);
        check(arch && arch->bank && !arch->present,
              "the archive asset resolves and says its payload is not there, without refusing the row");
        const Answer* clone = L.answer(kL47 + 20);
        check(clone && clone->bank && L.asset_of(*clone) && L.asset_of(*clone)->path_knob.find("clone-0001") !=
                  std::string::npos,
              "the clone keeps the two rows nobody had taken");
        bool lost_all_three = true;
        for (long long id = 0; id < 3; ++id) {
            const Answer* a = L.answer(kL47 + id);
            if (!a->bank || !L.asset_of(*a) || L.asset_of(*a)->path_knob.find("plain-0000") == std::string::npos)
                lost_all_three = false;
        }
        check(lost_all_three, "and loses every row it walked onto: the first ledger to name a row owns it, and a "
                              "second asset never takes a seat a first one already filled");
        const Answer* over = L.answer(24575);
        check(over && over->bank && over->row_id == 5, "the model's last row is answered");
        check(L.answer(24576) == nullptr, "one row past it is not an answer at all");
        check(L.answer(-1) == nullptr, "and one before the first");
        int claimed = 0;
        for (long long r = 0; r < kRows; ++r)
            if (L.answer(r)->bank) ++claimed;
        check(claimed == c.rows_bank, "walking the whole table agrees with the count it was built with");
    }

    // ---------------------------------------------------------------- 3. the route gate, per row
    {
        std::string why;
        check(L.route_ok(kL47, (unsigned char) tier::RouteDecodeHot, false, why),
              "a bank on the working drive answers a decode miss");
        why.clear();
        check(!L.route_ok(kL47 + 13, (unsigned char) tier::RouteDecodeHot, false, why),
              "the same question about a row on the archive is refused");
        want_err(why, "may not reach for the archive", "the refusal names the archive");
        why.clear();
        check(!L.route_ok(kL47 + 13, (unsigned char) tier::RoutePrefillBatch, true, why),
              "and a prompt batch is shut out too, promise and all");
        want_err(why, "does not open the platter", "the refusal says a promise is not a licence");
        why.clear();
        check(L.route_ok(kL47 + 13, (unsigned char) tier::RoutePromote, false, why) &&
                  L.route_ok(kL47 + 13, (unsigned char) tier::RouteSplit, false, why) &&
                  L.route_ok(kL47 + 13, (unsigned char) tier::RouteCatalog, false, why),
              "the three offline ways an archive is read all answer may");
        why.clear();
        check(L.route_ok(1000, (unsigned char) tier::RouteDecodeHot, false, why),
              "a row the table does not know is the GGUF read that has always happened, so it is allowed");
        why.clear();
        check(L.route_ok(24576, (unsigned char) tier::RouteDecodeHot, false, why),
              "and so is a row this model does not have: the gate refuses bytes, not arithmetic");
    }

    // ---------------------------------------------------------------- 4. a ledger that moves
    {
        std::string e;
        check(L.refresh(e) == 0, "a quiet boundary re-reads nothing");

        // a fourth ledger appears, and does not parse: it is refused, counted, and the table goes on answering
        const std::string led3 = dir + "/l4t-broken.manifest";
        {
            std::string raw;
            check(read_file(led0, raw), "the mother ledger can be read to be broken with");
            raw = "{ not json at all";
            std::string w;
            check(book::write_atomic(led3, raw, w), "a ledger that will not parse is on disk: " + w);
        }
        Ledger fresh;
        const std::string four = led0 + ":" + led1 + ":" + led2 + ":" + led3;
        check(fresh.open_list(four.c_str(), kNL, kNEXP, "", e), "three good ledgers and a broken one still open");
        check(fresh.counts().ledgers_refused == 1, "the broken one is counted as refused");
        check(fresh.counts().rows_bank == L.counts().rows_bank, "and it took no row away from anybody");
        check(!fresh.why().empty() && fresh.why().find(led3) != std::string::npos,
              "the first refusal names the file that is broken, not the reader");

        // One place rebuilds the mother ledger, with two knobs: what its note says (a rewritten ledger has to move
        // its own size or mtime to be noticed at all -- the rule is one stat per ledger, so a rewrite that lands in
        // the same second at the same length is the same file), and whether the record still prices the bank at
        // 128 MiB while its file is smaller. Only the second one is a fault; a ledger that prices what the file
        // really is says so honestly, and there is nothing left to catch.
        auto write_mother = [&](const std::string& note, bool price_the_recorded_size) -> bool {
            std::vector<tier::Asset> v;
            v.push_back(gguf_asset("${L4T_NVME}", "mother.gguf"));
            for (std::size_t k = 0; k < 4; ++k) {
                const Fix& f = fixes[k];
                tier::Asset a = bank_asset((f.where == "hdd") ? "${L4T_HDD}" : "${L4T_NVME}", f.leaf, f.model_id,
                                           f.where, f.row_base, f.payload);
                if (price_the_recorded_size) a.size = kBankBytes;   // the size the cut wrote, whatever the file is now
                v.push_back(a);
            }
            return write_ledger(led0, "l4t-mother", v, e, note);
        };

        // the mother bank's file moves out from under the size its ledger recorded
        check(put_sparse(nvme + "/plain-0000.bank128", 100u << 20), "a bank's file is truncated behind its ledger");
        check(write_mother("the Step 4a desk fixture, rewritten once while one bank's file was the wrong size", true),
              "the same ledger is rewritten, so its stamp moves: " + e);
        const int moved = L.refresh(e);
        check(moved == 1, "the boundary notices the one ledger whose stamp moved (got " + std::to_string(moved) + ")");
        check(L.counts().payload_stale == 1, "that bank's file is a different size from the one recorded, counted "
                                             "(got " + std::to_string(L.counts().payload_stale) + ")");
        check(!L.answer(kL47 + 7)->bank, "a row only that bank had named goes back to the original rather than "
                                         "answer to a stranger");
        check(L.answer(kL47)->bank && L.asset_of(*L.answer(kL47)) &&
                  L.asset_of(*L.answer(kL47))->path_knob.find("clone-0000") != std::string::npos,
              "and a row the second ledger had asked for and lost is now the second ledger's: the table is rebuilt "
              "from what is answerable now, not from what was true at boot");
        check(L.counts().rows_bank == 20, "the rest of the table went on answering: 27 less the dropped bank's 10, "
                                          "plus the 3 the clone had asked for and now holds (got " +
                                              std::to_string(L.counts().rows_bank) + ")");
        check(L.counts().rows_conflict == 0, "and with the bank that owned them gone, the collision is gone (got " +
                                                 std::to_string(L.counts().rows_conflict) + ")");
        check(L.why().find("plain-0000") != std::string::npos,
              "and the refusal that is left to tell names the bank whose size moved: " + L.why());

        // and it heals: the file comes back at the recorded size
        check(put_sparse(nvme + "/plain-0000.bank128", kBankBytes), "the bank is the size its ledger said again");
        check(write_mother("the Step 4a desk fixture, rewritten once more with the bank back at its size", false),
              "and the ledger is rewritten once more: " + e);
        const int healed = L.refresh(e);
        check(healed == 1, "the healed ledger is re-read (got " + std::to_string(healed) + ")");
        check(L.answer(kL47)->bank && L.asset_of(*L.answer(kL47)) &&
                  L.asset_of(*L.answer(kL47))->path_knob.find("plain-0000") != std::string::npos,
              "the table answers layer 47 from its first ledger again, and hands the row back");
        check(L.counts().payload_stale == 0 && L.counts().rows_bank == 27, "the counts go back to the truth (got " +
                                                                               std::to_string(L.counts().rows_bank) +
                                                                               " rows)");
        check(L.why().find("priced") == std::string::npos && L.why().find("claimed twice") != std::string::npos,
              "and a boundary that healed stops accusing the bank that healed: what is left to say is the row two "
              "ledgers both named, which was true before the file moved and is true after -- the archive asset with "
              "no file behind it is counted, and a count is not an accusation: " + L.why());

        // a ledger that moved and no longer parses keeps the last good answers whole
        {
            std::string w;
            check(book::write_atomic(led0, "{\"model_id\":", w), "the good ledger is broken where it stands");
        }
        const int broke = L.refresh(e);
        check(broke == -1, "a moved ledger that no longer parses answers -1 (got " + std::to_string(broke) + ")");
        check(L.counts().ledgers_refused == 1, "and the refusal is counted, not swallowed (got " +
                                                   std::to_string(L.counts().ledgers_refused) + ")");
        check(L.answer(kL47)->bank && L.rows() == (int) kRows,
              "the table in front of the engine is still the last one that was good: atomic, not half-updated");
        check(L.refresh(e) == -1, "and the same broken ledger is tried again, because a pass that did not parse "
                                  "commits no stamp -- the bad file is never quietly accepted as the good one");
        check(L.counts().ledgers_refused == 2, "every boundary that refused counted itself (got " +
                                                   std::to_string(L.counts().ledgers_refused) + ")");
        check(write_mother("the Step 4a desk fixture, written well again", false), "and it is written well again: " + e);
        check(L.refresh(e) == 1, "the repair is seen at the next boundary");
        check(L.counts().ledgers_refused == 0, "and the count goes back to the truth");
    }

    // ---------------------------------------------------------------- 3.1 a ledger for another model
    {
        const std::string led4 = dir + "/l4t-other.manifest";
        const std::string led5 = dir + "/l4t-named.manifest";
        std::vector<tier::Asset> v;
        v.push_back(gguf_asset("${L4T_NVME}", "mother.gguf"));
        check(write_ledger(led4, "l4t-other", v, err), "a ledger for a second model is written");
        Ledger named;
        check(named.open_list((led4 + ":" + led5).c_str(), kNL, kNEXP, "", err),
              "a list that names a ledger that is not there still opens: the missing one is refused");
        check(named.counts().ledgers_refused == 1, "and counted");
        Ledger bymodel;
        check(bymodel.open_list(led4.c_str(), kNL, kNEXP, "l4t-different", err),
              "a ledger describing another model opens, because the refusal is per ledger");
        check(bymodel.counts().ledgers == 0, "and that ledger is not in the table");
    }

    // ---------------------------------------------------------------- 3.2 one ledger per model
    {
        // A catalog holds one ledger per model (src/tier_catalog.hpp:713-718), and FNX_L4_CATALOG is a list an
        // operator can repeat by hand. The repeat is refused by name the way a ledger that will not parse is, and
        // the reading that arrived first keeps every row it owned.
        Ledger twice, once;
        std::string why;
        check(twice.open_list((led0 + ":" + led0).c_str(), kNL, kNEXP, "", why),
              "a knob that names one ledger twice still opens: " + why);
        check(twice.counts().ledgers_refused == 1, "and the second reading is the refused one, counted rather than "
                                                   "swallowed (got " + std::to_string(twice.counts().ledgers_refused) + ")");
        check(twice.why().find("already describes") != std::string::npos,
              "and the sentence names the ledger that got there first: " + twice.why());
        check(once.open_list(led0.c_str(), kNL, kNEXP, "", why), "the same ledger read alone opens: " + why);
        check(twice.counts().rows_bank == once.counts().rows_bank && twice.counts().assets == once.counts().assets,
              "and the refusal cost no row and no asset: the repeat leaves exactly the table the single reading built "
              "(twice " + std::to_string(twice.counts().rows_bank) + "/" + std::to_string(twice.counts().assets) +
              " vs once " + std::to_string(once.counts().rows_bank) + "/" + std::to_string(once.counts().assets) + ")");
    }

    if (fails) {
        std::printf("l4_catalog_engine_test: %d failure(s)\n", fails);
        return 1;
    }
    std::printf("l4_catalog_engine_test: ok (0 failures)\n");
    return 0;
}
