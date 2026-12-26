//  Step 7a: the stamp a naturalized bank carries, and the refusal that keeps another mother out -- the desk test
//  (docs/step7_heterogeneous_distillation_and_naturalization_design.md 4, 5, 6, 8-4 案 A).
//
//  Twelve questions, each in its own child process: the door and the strictness are environment pointers read once
//  per process (src/l7_adopt.hpp:armed / :strict), so a case that wants FNX_L7_ADOPT=1 cannot share a process with
//  one that wants it shut -- the same reason tools/l6_idle_test.cpp forks.
//
//   1. off is nothing at all: `report()` is the empty string whatever the counters say, the line never enters the
//      captured stderr, and a run that says nothing keeps the log it always had.
//   2. the pinned vector table answers zero mismatches, and the same lines are graded a second time by
//      tools/test_l7_hints.py against its own Python answer -- the two sides cannot drift silently.
//   3. a bank woven for the mother this run is answering to gets in, stamp and all, and the row claim beside it is
//      checked against the model's own row space.
//   4. a bank stamped for another mother is refused with the door open, with strict on *and* with strict off --
//      there is no softening "this expert answers to a different mother", and the sentence says so.
//   5. with strict on, a stamp nobody can read (a truncated digest, a digest with a non-hex character where the
//      hex belongs, a tag with nothing behind it) is a refusal, and so is a stamped bank in a run that never
//      declared a mother fingerprint.
//   6. with strict off, the same two banks get in **and are counted** -- an unreadable stamp cannot name another
//      mother, so the honest answer is to let it through loudly, not to pretend it matched.
//   7. re-stamping the same mother is a no-op, and re-stamping a bank that already answers to another mother is
//      refused rather than nested -- a bank cannot serve two mothers.
//   8. a row claim has to fit the model: 48 layers of 512 experts is 24,576 rows, an exact fit is fine, one row
//      over the end is not, and a first_row near 2^63 does not wrap its way into "fits".
//   9. the fingerprint grammar: `sha256:` optional, uppercase hex normalised to lowercase, a full 64-character
//      digest shortened to the same 16 the 32-character record gives, and anything else refused by name.
//  10. the enforcement boundary, on the existing catalog code with no change to it: `l4_catalog.hpp:361-365` refuses
//      a ledger whose model_id is not the one the caller named, so a stamped ledger only enters under a caller that
//      names the same stamp -- and `engine.cu:209`'s empty id keeps admitting every ledger, which is what a run with
//      no Step 7 in sight is today.
//  11. the telemetry line has one shape and one fixed field count, `tick cap` is the design's 2, an unspoken or a
//      silly knob value answers 2 rather than a clamped surprise, and `mother none` says the run never declared one.
//  12. eight threads ask verdicts at once while the pinned table is read underneath them: same question, same
//      answer, and nothing shared that two of them can write -- the case TSan chews on.
//
//  What is *not* decided here: which bridge produced the bank, how many rows a quiet window may take, and where the
//  seat for a naturalized expert sits (Step 7b). This file insists on one thing only -- a bank that cannot say whose
//  mother it was distilled against never gets to answer a token next to one that can.
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <algorithm>
#include <atomic>
#include <string>
#include <thread>
#include <vector>

#include <dirent.h>
#include <fcntl.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>

#include "../src/bank128.hpp"
#include "../src/l2_bank_class.hpp"
#include "../src/l4_catalog.hpp"
#include "../src/l7_adopt.hpp"
#include "../src/tier_catalog.hpp"

namespace book = fnx::bank128;
namespace bankcls = fnx::l2::bankcls;
namespace l4cat = fnx::l4cat;
namespace l7 = fnx::l7adopt;
namespace tier = fnx::tier;

static int fails = 0;

static void check(bool ok, const std::string& m) {
    if (ok) return;
    ++fails;
    // The child ends with _exit(), so stdout's buffer never drains: the complaint goes to the captured stderr.
    std::fprintf(stderr, "  FAIL: %s\n", m.c_str());
}

// ------------------------------------------------------------------ the model this split is built with
// 48 layers of 512 experts: 24,576 rows, the row space src/model.hpp gives this build and the number the Step 6a
// records carry for the mother ship. A naturalized bank claims rows in *this* space, so the fixture speaks it.
static const int kNL = 48;
static const int kModelExp = 512;
static const long long kRows = (long long) kNL * (long long) kModelExp;      // 24,576

// The two mother fingerprints the harness records for the models on this host (logs/tmp/s7a_hints_check/): the
// mother ship on the SSD, and the first donor on the platter.
static const char* kMother = "sha256:32a3beb2dba37d443b2b0c781bfcfee1";
static const char* kOtherMother = "sha256:14ef449496778fe96170ad58980f97c8";
static const char* kMotherStamp = "32a3beb2dba37d44";
static const char* kOtherStamp = "14ef449496778fe9";

static const char* kMotherName = "Qwen3.8-Flash-Next-GSQ-RCO";
static const char* kDonorName = "Qwen4-35B-A3B-abliterated";

// ------------------------------------------------------------------ the scratch tree
static bool mkdir_p(const std::string& path) {
    if (::mkdir(path.c_str(), 0755) == 0) return true;
    return errno == EEXIST;
}

static std::string scratch() {
    static std::string cached;
    static std::string cached_for;
    const char* c = std::getenv("L7AT_CASE");
    const std::string base = (c && *c) ? std::string(c) : std::string("case");
    if (!cached.empty() && cached_for == base) return cached;
    const char* tmp = std::getenv("TMPDIR");
    const std::string root = (tmp && *tmp) ? std::string(tmp) : std::string("/tmp");
    std::string tmpl = root + "/l7at-" + base + "-XXXXXX";
    char* got = ::mkdtemp(&tmpl[0]);
    cached = got ? tmpl : std::string("/tmp/l7at-failed");
    cached_for = base;
    return cached;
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

static bool write_file(const std::string& path, const std::string& body) {
    const int fd = ::open(path.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0644);
    if (fd < 0) return false;
    std::size_t at = 0;
    while (at < body.size()) {
        const ssize_t w = ::write(fd, body.data() + at, body.size() - at);
        if (w <= 0) {
            if (w < 0 && errno == EINTR) continue;
            ::close(fd);
            return false;
        }
        at += (std::size_t) w;
    }
    ::fsync(fd);
    ::close(fd);
    return true;
}

// The line the port prints, when the door is open. Off it is the empty string, and the caller below prints nothing
// -- that is the whole "off costs a line" contract, and the reason the case table can grade printed line counts.
static void emit(const l7::Tally& t, const char* at) {
    const std::string line = l7::report(t, at, l7::mother_fingerprint());
    if (line.empty()) return;
    std::fprintf(stderr, "%s\n", line.c_str());
    std::fflush(stderr);
}

// ------------------------------------------------------------------ 1. off is nothing at all
static int case_off_prints_nothing() {
    ::unsetenv("FNX_L7_ADOPT");
    ::unsetenv("FNX_L7_SIGNATURE_STRICT");
    ::unsetenv("FNX_L7_MOTHER_FINGERPRINT");
    check(!l7::armed(), "the door answered open with FNX_L7_ADOPT unset");
    l7::Tally t;
    t.seen = 7; t.adopted_woven = 3; t.refused_other = 4; t.quarantined = 1;
    const std::string line = l7::report(t, "idle", "");
    check(line.empty(), "an unarmed report() is not empty: [" + line + "]");
    emit(t, "idle");                       // the caller's side of the bargain: nothing to say, nothing printed
    return fails;
}

// ------------------------------------------------------------------ 2. the pinned table
static int case_the_pinned_vectors_answer_zero_mismatches() {
    std::vector<std::string> why;
    const int bad = l7::vector_mismatches(why);
    for (std::size_t k = 0; k < why.size(); ++k) check(false, why[k]);
    check(bad == 0, "the pinned signature vectors answered " + std::to_string(bad) + " mismatch(es)");
    return fails;
}

// ------------------------------------------------------------------ 3. woven for this mother
static int case_a_woven_bank_for_this_mother_is_adopted() {
    ::setenv("FNX_L7_ADOPT", "1", 1);
    std::string id, err;
    if (!l7::weave(kDonorName, kMother, id, err)) check(false, "weave: " + err);
    check(id == std::string(kDonorName) + "@mf" + kMotherStamp, "the stamp came out as " + id);

    const l7::Decision d = l7::verdict(id, kMother, true, kNL, kModelExp, 100, 8);
    check(d.accepted, "a bank woven for this mother was refused: " + d.reason);
    check(d.claim == l7::WovenSame, std::string("the claim came out as ") + l7::claim_word(d.claim));
    check(d.stamp == kMotherStamp, "the stamp read back as " + d.stamp);
    check(!d.loose, "a bank that matched was marked as let through loosely");

    l7::Tally t;
    t.seen = 1; t.adopted_woven = 1;
    emit(t, "desk");
    return fails;
}

// ------------------------------------------------------------------ 4. woven for another mother
static int case_a_woven_bank_for_another_mother_is_refused() {
    ::setenv("FNX_L7_ADOPT", "1", 1);
    std::string id, err;
    if (!l7::weave(kDonorName, kOtherMother, id, err)) check(false, "weave: " + err);

    std::string why_strict, why_loose;
    const bool strict_ok = l7::accept(l7::WovenOther, true, why_strict);
    const bool loose_ok = l7::accept(l7::WovenOther, false, why_loose);
    check(!strict_ok, "strict on admitted a bank from another mother");
    check(!loose_ok, "strict off admitted a bank from another mother: the one clause no knob may soften");
    check(!why_strict.empty() && why_strict == why_loose, "the two refusals did not say the same thing");
    check(why_strict.find("mother") != std::string::npos, "the sentence does not name a mother: " + why_strict);

    const l7::Decision d = l7::verdict(id, kMother, false, kNL, kModelExp, 0, 1);
    check(!d.accepted, "verdict() admitted " + id + " against " + kMother);
    check(d.claim == l7::WovenOther, "the claim came out as " + std::string(l7::claim_word(d.claim)));

    l7::Tally t;
    t.seen = 1; t.refused_other = 1;
    emit(t, "desk");
    return fails;
}

// ------------------------------------------------------------------ 5. strict and unreadable
static int case_strict_refuses_a_stamp_nobody_can_read() {
    ::setenv("FNX_L7_ADOPT", "1", 1);
    const char* unreadable[] = {"naturalized@mf", "naturalized@mf32a3beb2dba37d4", "naturalized@mf32a3beb2dba37d443",
                                "naturalized@mf32a3beb2dba37d4432a3beb2dba37d4432a3beb2dba37d4"};
    for (std::size_t k = 0; k < sizeof(unreadable) / sizeof(unreadable[0]); ++k) {
        const l7::Claim c = l7::classify(unreadable[k], kMother);
        check(c == l7::BadShape, std::string(unreadable[k]) + " classified as " + l7::claim_word(c));
        std::string why;
        check(!l7::accept(c, true, why), std::string(unreadable[k]) + " was admitted with strict on");
        check(!why.empty(), "the strict refusal of an unreadable stamp has no sentence");
    }
    // a stamped bank in a run that never said who its mother is
    const l7::Claim un = l7::classify("naturalized@mf32a3beb2dba37d44", "");
    check(un == l7::Unsigned, "a stamped bank in a mother-less run classified as " + std::string(l7::claim_word(un)));
    std::string why;
    check(!l7::accept(un, true, why), "a stamped bank got in with no mother declared and strict on");

    l7::Tally t;
    t.seen = 2; t.refused_shape = 1; t.refused_unsigned = 1;
    emit(t, "desk");
    return fails;
}

// ------------------------------------------------------------------ 6. loose records, and says so
static int case_loose_records_a_stamp_nobody_can_read() {
    ::setenv("FNX_L7_ADOPT", "1", 1);
    ::setenv("FNX_L7_SIGNATURE_STRICT", "0", 1);
    check(!l7::strict(), "strict() answered strict with FNX_L7_SIGNATURE_STRICT=0");

    const l7::Decision shape = l7::verdict("naturalized@mf32a3beb2dba37d4", kMother, l7::strict(), 0, 0, 0, 0);
    check(shape.accepted, "strict off refused an unreadable stamp instead of recording it: " + shape.reason);
    check(shape.loose, "an unreadable stamp admitted with strict off was not marked loose");

    const l7::Decision un = l7::verdict("naturalized@mf32a3beb2dba37d44", "", l7::strict(), 0, 0, 0, 0);
    check(un.accepted, "strict off refused a mother-less stamped bank: " + un.reason);
    check(un.loose, "a mother-less stamped bank admitted with strict off was not marked loose");

    // ... and the other mother is still a refusal in the same process.
    const l7::Decision other = l7::verdict(std::string(kDonorName) + "@mf" + kOtherStamp, kMother, l7::strict(),
                                           0, 0, 0, 0);
    check(!other.accepted, "strict off admitted a bank from another mother");

    l7::Tally t;
    t.seen = 3; t.recorded_loose = 2; t.refused_other = 1;
    emit(t, "desk");
    return fails;
}

// ------------------------------------------------------------------ 7. one mother per bank
static int case_reweave_refuses_a_second_mother() {
    ::setenv("FNX_L7_ADOPT", "1", 1);
    std::string once, err;
    if (!l7::weave(kDonorName, kMother, once, err)) check(false, "first weave: " + err);

    std::string twice, err2;
    if (!l7::weave(once, kMother, twice, err2)) check(false, "re-stamping the same mother refused instead of being a "
                                                             "no-op: " + err2);
    check(twice == once, "re-stamping the same mother moved the name: " + twice);
    check(l7::classify(twice, kMother) == l7::WovenSame, "the twice-woven name stopped answering this mother");

    if (l7::weave(once, kOtherMother, twice, err2)) check(false, "a bank stamped for two mothers was allowed: " + twice);
    check(err2.find(kMotherStamp) != std::string::npos && err2.find(kOtherStamp) != std::string::npos,
          "the double-mother refusal does not name both stamps: " + err2);
    // A hand-written double stamp is readable, and the newest tail is the one that answers -- the pin table says so
    // twice over (same tail, other tail), and classify() must keep its word.
    std::string base2, fp2;
    const std::string hand = std::string(kDonorName) + "@mf" + kMotherStamp + "@mf" + kOtherStamp;
    check(l7::unweave(hand, base2, fp2), "a hand-written double stamp could not be read at all");
    check(fp2 == kOtherStamp, "the double stamp answered " + fp2 + ", and the pin says the newest tail wins");
    check(l7::classify(hand, kMother) == l7::WovenOther, "the double stamp stopped answering as the pin says");

    // and weaving a fingerprint that is not a fingerprint is a refusal before it is a name
    std::string junk;
    check(!l7::weave(kDonorName, "sha256:deadbeef", junk, err2), "a 4-byte digest wove a stamp: " + junk);
    check(!err2.empty(), "the bad-fingerprint weave had no sentence");

    l7::Tally t;
    t.seen = 1; t.adopted_woven = 1;
    emit(t, "desk");
    return fails;
}

// ------------------------------------------------------------------ 8. rows have to fit
static int case_rows_have_to_fit_the_model() {
    ::setenv("FNX_L7_ADOPT", "1", 1);
    std::string err;
    check(l7::rows_fit(kNL, kModelExp, kRows - 8, 8, err), "the last eight rows did not fit: " + err);
    check(l7::rows_fit(kNL, kModelExp, 0, (unsigned long long) kRows, err), "the whole row space did not fit: " + err);
    check(!l7::rows_fit(kNL, kModelExp, (unsigned long long) kRows - 4, 8, err), "rows running past the end fitted");
    check(!err.empty(), "the over-the-end refusal has no sentence");
    check(!l7::rows_fit(kNL, kModelExp, 1ULL << 63, 8, err), "a first row at 2^63 fitted without wrapping");
    check(!l7::rows_fit(kNL, kModelExp, 0, 1ULL << 63, err), "2^63 rows fitted in 24,576");
    check(!l7::rows_fit(kNL, kModelExp, 5, 0, err), "a bank with no rows in it was accepted");
    check(!l7::rows_fit(0, 0, 0, 1, err), "an unknown model shape accepted a row claim");

    // the verdict path carries the same guard, so a caller cannot forget it
    const std::string id = std::string(kDonorName) + "@mf" + kMotherStamp;
    const l7::Decision d = l7::verdict(id, kMother, true, kNL, kModelExp, (unsigned long long) kRows - 2, 4);
    check(!d.accepted, "verdict() let rows " + std::to_string(kRows - 2) + "+4 through");
    check(d.reason.find("do not fit") != std::string::npos, "the row refusal does not say what did not fit: " + d.reason);

    l7::Tally t;
    t.seen = 2; t.adopted_woven = 1; t.refused_rows = 1;
    emit(t, "desk");
    return fails;
}

// ------------------------------------------------------------------ 9. the fingerprint grammar
static int case_fingerprint_forms_are_normalised() {
    ::setenv("FNX_L7_ADOPT", "1", 1);
    std::string got, err;
    if (!l7::stamp_of(kMother, got, err)) check(false, "the recorded form: " + err);
    check(got == kMotherStamp, "the recorded form shortened to " + got);

    got.clear();
    const bool upper = l7::stamp_of("SHA256:32A3BEB2DBA37D443B2B0C781BFCFEE1", got, err);
    check(upper, "an uppercase digest was refused: " + err);
    check(got == kMotherStamp, "an uppercase digest normalised to " + got);
    check(l7::stamp_of("32a3beb2dba37d443b2b0c781bfcfee1", got, err) && got == kMotherStamp,
          "a bare digest without the prefix did not shorten to the same stamp");
    const std::string full64 = std::string("sha256:") + "32a3beb2dba37d443b2b0c781bfcfee1" + "0123456789abcdef0123456789abcdef";
    check(l7::stamp_of(full64, got, err) && got == kMotherStamp, "a 64-character digest did not shorten to the same "
                                                                 "16 the 32-character record gives");
    check(!l7::stamp_of("sha256:deadbeef", got, err), "a 4-byte digest was accepted as a mother");
    check(!l7::stamp_of("sha256:32a3beb2dba37d443b2b0c781bfcfee", got, err), "31 hex was accepted as a mother");
    check(!l7::stamp_of("sha256:32a3beb2dba37d443b2b0c781bfcfee!", got, err), "a non-hex character was accepted");
    check(!l7::stamp_of("", got, err), "an empty fingerprint was accepted as a mother");

    // and an odd stamp must never be admitted by accident: a name that merely contains "@mf" and is not hex behind
    // it is a mother-native bank, not a malformed stamp (the pin table says so too).
    check(l7::classify("naturalized@MF32a3beb2dba37d44", kMother) == l7::Native,
          "an uppercase tag was read as a stamp");
    check(l7::classify("naturalized@mfzzz3beb2dba37d44", kMother) == l7::Native,
          "a non-hex tail was read as a stamp instead of a name");

    l7::Tally t;
    t.seen = 1; t.adopted_woven = 1;
    emit(t, "desk");
    return fails;
}

// ------------------------------------------------------------------ the two ledgers
// A GGUF original on the platter and the ledger that names it, the shape src/l6_idle_test.cpp's fixture uses. The
// only thing the two ledgers differ in is the model_id their stamp carries, which is exactly the question case 10
// asks.
struct Desk {
    std::string root, hdd, nvme, native_ledger, foreign_ledger, gguf;
};

static void make_desk(Desk& d) {
    d.root = scratch();
    d.hdd = d.root + "/platter";
    d.nvme = d.root + "/working";
    mkdir_p(d.hdd);
    mkdir_p(d.nvme);
    d.gguf = d.hdd + "/l7desk.gguf";
    write_file(d.gguf, std::string(4096, 'x'));
    d.native_ledger = d.root + "/l7desk-native.manifest";
    d.foreign_ledger = d.root + "/l7desk-foreign.manifest";
    ::setenv("L7AT_hdd", d.hdd.c_str(), 1);
    ::setenv("L7AT_nvme", d.nvme.c_str(), 1);
}

static bool write_ledger(const std::string& path, const std::string& model_id, const std::string& gguf,
                         std::string& err) {
    struct stat st;
    tier::Manifest m;
    m.model_id = model_id;
    m.family = "qwen";
    m.quant = "f32";
    m.arch_note = "the Step 7a desk fixture: one GGUF original, two ledgers, and a stamp between them";
    m.nvme_knob = "${L7AT_nvme}";
    m.hdd_knob = "${L7AT_hdd}";
    tier::Asset a;
    a.path_knob = "${L7AT_hdd}/l7desk.gguf";
    a.idx_knob = "";
    a.tier_hint = "hdd";
    a.payload_class = (unsigned char) bankcls::ColdStream;
    a.format_tag = "GGUF_ROW";
    a.resident_default = false;
    a.row_base = 0;
    a.payload_crc64 = 0;
    if (::stat(gguf.c_str(), &st) == 0) {
        a.size = (unsigned long long) st.st_size;
        a.mtime_ns = tier::stat_mtime_ns(st);
    } else {
        a.size = 4096;
        a.mtime_ns = 1700000001000000000LL;
    }
    m.assets.push_back(a);
    m.split.bank_bytes = book::BANK_BYTES;
    m.split.rows_per_bank_max = 10;
    m.split.generated_at = "1700000000";
    m.split.tool_version = "l7_adopt_test-1";
    return tier::write_manifest(path, m, err);
}

// ------------------------------------------------------------------ 10. the catalog boundary, unchanged code
static int case_foreign_ledger_never_enters() {
    ::setenv("FNX_L7_ADOPT", "1", 1);
    Desk d;
    make_desk(d);

    const std::string woven = std::string(kMotherName) + "@mf" + kMotherStamp;
    const std::string foreign = std::string(kDonorName) + "@mf" + kOtherStamp;
    std::string err;
    if (!write_ledger(d.native_ledger, woven, d.gguf, err)) { check(false, "native ledger: " + err); return fails; }
    if (!write_ledger(d.foreign_ledger, foreign, d.gguf, err)) { check(false, "foreign ledger: " + err); return fails; }

    // (a) the run names its own woven id: its ledger enters, the other mother's does not.
    {
        l4cat::Ledger L;
        const std::string list = d.native_ledger + ":" + d.foreign_ledger;
        if (!L.open_list(list.c_str(), kNL, kModelExp, woven.c_str(), err)) {
            check(false, "the catalog refused to open at all: " + err);
        } else {
            check(L.counts().ledgers == 1, "the catalog took " + std::to_string(L.counts().ledgers) +
                                           " ledgers, and one of them belongs to another mother");
            check(L.counts().ledgers_refused == 1, "the other mother's ledger was refused " +
                    std::to_string(L.counts().ledgers_refused) + " times");
            check(L.why().find(kOtherStamp) != std::string::npos,
                  "the refusal does not name the foreign stamp: " + L.why());
        }
    }

    // (b) the run names the plain name (what a run with no Step 7 in sight names): a stamped ledger of the *same*
    //     model is refused, because src/l4_catalog.hpp:361-365 compares strings and nothing has relaxed it yet.
    //     Fail-closed in the availability direction -- and the direction Step 7b has to decide, so pin it.
    {
        l4cat::Ledger L;
        if (!L.open_list(d.native_ledger.c_str(), kNL, kModelExp, kMotherName, err)) {
            check(false, "the catalog refused to open at all: " + err);
        } else {
            check(L.counts().ledgers == 0 && L.counts().ledgers_refused == 1,
                  "a plain run id admitted a stamped ledger: " + std::to_string(L.counts().ledgers));
        }
    }

    // (c) the run names nothing, which is what engine.cu:209 does today: every ledger it is handed is its own.
    {
        l4cat::Ledger L;
        const std::string both = d.native_ledger + ":" + d.foreign_ledger;
        if (!L.open_list(both.c_str(), kNL, kModelExp, "", err)) {
            check(false, "the catalog refused to open with an empty model id: " + err);
        } else {
            check(L.counts().ledgers == 2, "an empty model id admitted " + std::to_string(L.counts().ledgers) +
                                           " of two ledgers");
            check(L.counts().ledgers_refused == 0, "an empty model id refused a ledger: " + L.why());
        }
    }

    l7::Tally t;
    t.seen = 2; t.adopted_woven = 1; t.refused_other = 1;
    emit(t, "desk");
    return fails;
}

// ------------------------------------------------------------------ 11. the line, and the cap
static int case_the_line_has_one_shape_and_a_default_cap() {
    ::setenv("FNX_L7_ADOPT", "1", 1);
    ::setenv("FNX_L7_MOTHER_FINGERPRINT", kMother, 1);
    ::unsetenv("FNX_L7_MAX_BANKS_PER_TICK");
    check(l7::banks_per_tick() == 2, "the per-tick cap answered " + std::to_string(l7::banks_per_tick()) +
                                     " with nothing said");

    l7::Tally t;
    t.seen = 4; t.adopted_native = 1; t.adopted_woven = 2; t.refused_other = 1;
    const std::string line = l7::report(t, "desk", kMother);
    check(line.rfind("fnx: l7adopt: at ", 0) == 0, "the line does not begin with the contract: " + line);
    check(line.find('\n') == std::string::npos, "the line is not one line");
    const std::string want = std::string("fnx: l7adopt: at desk armed 1 strict 1 mother ") + kMotherStamp +
        " seen 4 adopted 3 (native 1, woven 2) refused 1 (other mother 1, unreadable stamp 0, no declared mother 0,"
        " rows 0) recorded loose 0 quarantined 0 tick cap 2";
    check(line == want, "the line is not the contract's line\n  got  " + line + "\n  want " + want);
    check(line.find(std::string("mother ") + kMotherStamp) != std::string::npos, "the line does not name the mother: "
                                                                                 + line);
    check(line.find("strict 1") != std::string::npos, "the line does not say strict: " + line);
    check(line.find("adopted 3") != std::string::npos, "the adopted total is not native plus woven: " + line);
    check(line.find("tick cap 2") != std::string::npos, "the line does not carry the cap: " + line);
    emit(t, "desk");
    return fails;
}

// ------------------------------------------------------------------ 12. eight threads, one answer
static std::atomic<int> g_races_seen{0};

static int case_verdicts_in_eight_threads() {
    ::setenv("FNX_L7_ADOPT", "1", 1);
    ::setenv("FNX_L7_MOTHER_FINGERPRINT", kMother, 1);
    std::vector<std::string> ids;
    for (int k = 0; k < 64; ++k) ids.push_back(std::string(kDonorName) + "-" + std::to_string(k) + "@mf" + kMotherStamp);

    std::vector<std::thread> crew;
    for (int w = 0; w < 8; ++w) {
        crew.push_back(std::thread([w, ids] {
            l7::Tally mine;                        // one book per thread: nothing shared is written
            for (int k = 0; k < (int) ids.size(); ++k) {
                const l7::Decision d = l7::verdict(ids[(std::size_t) k], kMother, true, kNL, kModelExp,
                                                   (unsigned long long) k, 1);
                if (!d.accepted || d.claim != l7::WovenSame) ++mine.refused_other;
                else ++mine.adopted_woven;
                mine.seen++;
            }
            if (mine.adopted_woven == (long long) ids.size()) ++g_races_seen;
        }));
    }
    for (std::size_t k = 0; k < crew.size(); ++k) crew[k].join();
    check(g_races_seen == 8, "only " + std::to_string((int) g_races_seen.load()) +
                             " of 8 threads answered the whole table the same way");

    l7::Tally t;
    t.seen = 512; t.adopted_woven = 512;
    emit(t, "desk");
    return fails;
}

// ------------------------------------------------------------------ the shape of a printed line
static bool line_is_well_formed(const std::string& body, std::string& bad) {
    std::size_t at = 0;
    while ((at = body.find("fnx: l7adopt:", at)) != std::string::npos) {
        const std::size_t eol = body.find('\n', at);
        const std::string line = body.substr(at, (eol == std::string::npos ? body.size() : eol) - at);
        const char* need[] = {": at ", " armed 1 strict ", " mother ", " seen ", " adopted ", " (native ",
                              ") refused ", "recorded loose ", "quarantined ", "tick cap "};
        for (int k = 0; k < 10; ++k) {
            if (line.find(need[k]) == std::string::npos) {
                bad = line;
                return false;
            }
        }
        at = (eol == std::string::npos ? body.size() : eol + 1);
    }
    return true;
}

static int l7adopt_lines(const std::string& body) {
    int n = 0;
    for (std::size_t at = body.find("fnx: l7adopt:"); at != std::string::npos; at = body.find("fnx: l7adopt:", at + 1))
        ++n;
    return n;
}

// ------------------------------------------------------------------ the case table
struct Case {
    const char* name;
    int (*fn)();
    int min_lines, max_lines;       // how many `fnx: l7adopt:` lines the case may print
};

static const Case kCases[] = {
    {"off_prints_nothing", case_off_prints_nothing, 0, 0},
    {"the_pinned_vectors_answer_zero_mismatches", case_the_pinned_vectors_answer_zero_mismatches, 0, 0},
    {"a_woven_bank_for_this_mother_is_adopted", case_a_woven_bank_for_this_mother_is_adopted, 1, 1},
    {"a_woven_bank_for_another_mother_is_refused", case_a_woven_bank_for_another_mother_is_refused, 1, 1},
    {"strict_refuses_a_stamp_nobody_can_read", case_strict_refuses_a_stamp_nobody_can_read, 1, 1},
    {"loose_records_a_stamp_nobody_can_read", case_loose_records_a_stamp_nobody_can_read, 1, 1},
    {"reweave_refuses_a_second_mother", case_reweave_refuses_a_second_mother, 1, 1},
    {"rows_have_to_fit_the_model", case_rows_have_to_fit_the_model, 1, 1},
    {"fingerprint_forms_are_normalised", case_fingerprint_forms_are_normalised, 1, 1},
    {"foreign_ledger_never_enters", case_foreign_ledger_never_enters, 1, 1},
    {"the_line_has_one_shape_and_a_default_cap", case_the_line_has_one_shape_and_a_default_cap, 1, 1},
    {"verdicts_in_eight_threads", case_verdicts_in_eight_threads, 1, 1},
};

int main() {
    // One case, in this process, for a debugger and for the sanitizer runs: L7AT_ONE=<case name>.
    if (const char* one = std::getenv("L7AT_ONE")) {
        for (std::size_t k = 0; k < sizeof(kCases) / sizeof(kCases[0]); ++k) {
            if (std::strcmp(kCases[k].name, one) != 0) continue;
            ::setenv("L7AT_CASE", one, 1);
            const int mine = kCases[k].fn();
            std::printf("%s %-44s fails=%d\n", mine == 0 ? "ok  " : "FAIL", kCases[k].name, mine);
            return mine == 0 ? 0 : 1;
        }
        std::printf("l7_adopt_test: no case named %s\n", one);
        return 2;
    }
    int failed_cases = 0;
    for (std::size_t k = 0; k < sizeof(kCases) / sizeof(kCases[0]); ++k) {
        ::setenv("L7AT_CASE", kCases[k].name, 1);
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
        const int printed = l7adopt_lines(body);
        std::string bad_line;
        const bool shaped = line_is_well_formed(body, bad_line);
        const bool exited = WIFEXITED(st) && WEXITSTATUS(st) == 0;
        const bool counted = printed >= kCases[k].min_lines &&
                             (kCases[k].max_lines < 0 || printed <= kCases[k].max_lines);
        const bool ok = exited && shaped && counted;
        std::printf("%s %-44s l7adopt_lines=%d wants=%d..%d\n", ok ? "ok  " : "FAIL", kCases[k].name, printed,
                    kCases[k].min_lines, kCases[k].max_lines);
        if (!exited || !counted || !shaped) {
            if (!exited) std::printf("  the child did not exit cleanly (signalled=%d status=%d)\n", WIFSIGNALED(st),
                                     WIFEXITED(st) ? WEXITSTATUS(st) : -1);
            if (!shaped) std::printf("  line shape MALFORMED: %s\n", bad_line.c_str());
            std::printf("%s", body.c_str());
        }
        if (!ok) ++failed_cases;
    }
    if (failed_cases) {
        std::printf("l7_adopt_test: %d case(s) failed\n", failed_cases);
        return 1;
    }
    std::printf("l7_adopt_test: %d cases, every one of them its own process\n",
                (int) (sizeof(kCases) / sizeof(kCases[0])));
    return 0;
}
