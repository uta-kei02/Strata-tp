//  Step 7a: the stamp a naturalized bank carries, and the refusal that keeps another mother out
//  (docs/step7_heterogeneous_distillation_and_naturalization_design.md 4, 5, 6, 8-4 案 A).
//
//  Step 6b crystallizes a bank out of the mother ship's own bytes, so the bank needs no introduction: the ledger it
//  lands on already describes that model. Step 7 is different -- a naturalized expert is *answered for* the mother
//  ship by a bridge that was synthesized for one (mother, donor) pair, and the bytes underneath it came from a
//  different file. A bank like that has to say whose mother it was distilled against, and a run has to be able to
//  refuse it in one line, because the one mistake that cannot be survived is feeding a Qwen-shaped expert row into a
//  DeepSeek-shaped router and watching it print confident garbage.
//
//  Where the stamp lives is design 8-4 案 A: **the existing `model_id`**, in both files that already carry one --
//  the ledger (`tier_catalog.hpp:389`, checked against the engine's own id at `l4_catalog.hpp:361-365` and against
//  its own index at `tier_catalog.hpp:662-664`) and the bank index (`bank128.hpp:810`, which insists it is non-empty
//  and printable ASCII). No new field, no new file, no schema change: the closed `.idx` / manifest grammars stay
//  exactly as they are, and every Step 4 / 5 / 6 reader of them keeps reading. The stamp is a suffix:
//
//      <what the model calls itself> @ mf <16 lowercase hex>      -- 19 characters, plain ASCII
//
//  Those 16 hex digits are the leading 64 bits of the mother ship's **header fingerprint** -- the same value
//  tools/l7_hints.py prints for a GGUF set (shard sizes, data starts and header bytes hashed; tensor payload bytes
//  hashed: 0; file names outside the key). Nothing here hashes anything: the C++ side never sees a GGUF header, it
//  compares a stamp against the fingerprint the run was told to expect. That is what keeps this header free of a
//  SHA-256 implementation the engine does not otherwise need (it carries a CRC-64 for payload, `bank128.hpp`).
//
//  Model independence, said as a rule and not as a hope: this header never looks at a model name, an `arch` string
//  or a vocabulary. It reads three things -- a `model_id`, a mother fingerprint, and a row range -- so the same
//  refusal answers a Qwen donor, a DeepSeek donor, a dense donor, and a model that does not exist yet. The vector
//  table at the bottom of this file is the pin: tools/test_l7_hints.py reads those very lines back out of this
//  header and grades its own implementation against them, so the C++ answer and the Python answer cannot drift.
//
//  Off -- and it is off, with every other Step 7 knob -- nothing here costs a thing: `armed()` is one cached
//  environment read, `report()` answers with the empty string before it looks at a counter, and the word `l7adopt`
//  never enters the log. Step 7a wires **no** engine translation unit to this header: the crystallizer is Step 6b's,
//  the router seat is Step 7b's, and the engine binary is unchanged byte for byte (STAGE_MD5
//  6611a43aae43f142ae12eb81d59cec9d, logs/tmp/s6c_gateB.txt). What lands here is the contract, its refusal, its
//  counters, and the desk tool that lets a Gate C put real fingerprints through it.
//
//  One honest caveat about the enforcement point, because it is easy to misread. `engine/src/split/engine.cu:209`
//  opens the catalog with an **empty** model id, and `l4_catalog.hpp:361-365` deliberately treats an empty id as
//  "the caller does not name a model, so do not compare" -- that is why a run that has never heard of Step 7 keeps
//  loading every ledger it always loaded, woven or not. The comparison therefore bites on the paths that *do* name a
//  model: a reload that passes the running model's id, and every tool that opens a ledger for one. Step 7b's job is
//  to hand that id; 7a's job is to make sure the id it hands is well formed and that a foreign stamp cannot be
//  mistaken for a local one. The test `foreign_ledger_never_enters` in tools/l7_adopt_test.cpp pins exactly that
//  boundary, on the existing catalog code, with no change to it.
#pragma once

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "bank128.hpp"
#include "l4_catalog.hpp"

namespace fnx {
namespace l7adopt {

namespace book = fnx::bank128;
namespace l4cat = fnx::l4cat;

// ------------------------------------------------------------------ the stamp's grammar (design 4.1)
// A suffix, not a prefix and not a field: a bank whose id was written before Step 7 exists stays readable, and a
// bank written by Step 7 reads as `<name>@mf<16 hex>` to a human in `l4cat` output and in a log line.
inline const char* stamp_tag() { return "@mf"; }
inline const std::size_t kTagLen = 3;             // '@', 'm', 'f'
inline const std::size_t kStampLen = kTagLen + 16;   // 19 characters at the tail
inline const std::size_t kHexLen = 16;

// An id an operator has to read is an id worth capping. 256 is far above any name a GGUF has ever carried
// (`general.name` measured on the three models on this host: 28, 17 and 3 characters) and far below the point where
// a manifest line stops fitting a terminal.
inline const std::size_t kMaxModelId = 256;

inline bool hex_char(char c) {
    return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f');
}

inline char lower_char(char c) {
    return (c >= 'A' && c <= 'Z') ? (char) (c + 32) : c;
}

// ------------------------------------------------------------------ the mother fingerprint, as a stamp
// The fingerprint tools/l7_hints.py prints: `sha256:<hex>`, hex lowercased for the record and 32 characters today
// (`header_fingerprint`, tools/l7_hints.py:251-270). A bare hex string is accepted too, and a full 64-character
// digest is accepted and shortened the same way -- shortening is the whole point, so a stamp costs 19 characters in
// a name and not 67. Anything else is refused by name, because "which mother" is not a question to guess at.
inline bool stamp_of(const std::string& fingerprint, std::string& out, std::string& err) {
    std::string hex = fingerprint;
    for (std::size_t i = 0; i < hex.size(); ++i) hex[i] = lower_char(hex[i]);   // a digest is case-insensitive
    const std::string pfx = "sha256:";
    if (hex.size() > pfx.size() && hex.compare(0, pfx.size(), pfx) == 0) hex = hex.substr(pfx.size());
    if (hex.size() != 32 && hex.size() != 64) {
        err = "the mother fingerprint has to be sha256:<32 or 64 hex characters, and this one says \"" +
              fingerprint + "\"";
        return false;
    }
    for (std::size_t i = 0; i < hex.size(); ++i) {
        if (!hex_char(hex[i])) {
            err = "the mother fingerprint holds a character that is not hex: \"" + fingerprint + "\"";
            return false;
        }
    }
    out = hex.substr(0, kHexLen);
    return true;
}

// ------------------------------------------------------------------ weave, unweave
inline bool unweave(const std::string& id, std::string& base, std::string& fp);

// `<base>` plus the stamp, and two rules about repeating the call. Re-stamping the mother that is already on the
// name answers that same name back: a caller may repeat it, a reload may run twice, and neither grows a second
// stamp. Re-stamping a bank that already answers to *another* mother is refused rather than nested -- a bank cannot
// be distilled against two mothers at once, and a name carrying two stamps would make the newest one silently win.
inline bool weave(const std::string& base, const std::string& fingerprint, std::string& id, std::string& err) {
    err.clear();
    if (base.empty()) {
        err = "a stamp needs a name to sit on: an empty model_id would make a bank whose only content is a digest";
        return false;
    }
    if (!book::plain_ascii(base, "the model_id a stamp is woven onto", err)) return false;
    std::string fp;
    if (!stamp_of(fingerprint, fp, err)) return false;
    std::string had, had_fp;
    if (!unweave(base, had, had_fp)) return false;   // a stamp this code cannot read is not a stamp to compare
    if (!had_fp.empty()) {
        if (had_fp == fp) {
            id = base;                                  // the mother it already answers to: the name does not move
            return true;
        }
        err = "this bank is already stamped for " + std::string(stamp_tag()) + had_fp + ", and a bank cannot "
              "answer to two mothers (this run says " + std::string(stamp_tag()) + fp + "): " + base;
        return false;
    }
    if (base.size() + kStampLen > kMaxModelId) {
        err = "weaving a stamp onto " + base + " would pass the " + std::to_string(kMaxModelId) +
              " character ceiling a model_id is held to";
        return false;
    }
    id = base + stamp_tag() + fp;
    return true;
}

// The tail, read back. `base` is everything before the stamp and `fp` the 16 hex digits, and the pair answers the
// three states a stamp can be in -- absent, well formed, or malformed -- without ever guessing that a malformed one
// was "probably the same mother".
//
//   * no `@mf` at all                -> native: a bank that was never naturalized
//   * `@mf` at the very tail          -> malformed: a stamp with no digest behind it
//   * `@mf` then 1..64 hex chars      -> malformed unless the run is exactly kStampLen long: a stamp that lost or
//                                        grew characters is a stamp nobody can compare, and "probably the same
//                                        mother" is not a fact anybody should bet a token on
//   * `@mf` then something not hex    -> native: a model name that happens to contain "@mf" and never meant a stamp
inline bool unweave(const std::string& id, std::string& base, std::string& fp) {
    base = id;
    fp.clear();
    const std::size_t p = id.rfind(stamp_tag());
    if (p == std::string::npos) return true;
    const std::size_t rest = id.size() - (p + kTagLen);
    if (rest == 0) return false;                                  // the tag is the whole tail
    bool all_hex = true;
    for (std::size_t i = p + kTagLen; i < id.size(); ++i) {
        if (!hex_char(id[i])) { all_hex = false; break; }
    }
    if (!all_hex) return true;                                    // a name, not a stamp
    if (rest > 64) return true;                                   // too long to be a digest we would recognise
    if (rest == kHexLen && p + kStampLen == id.size()) {          // the tag sits at the tail, the digest is 16 hex
        fp = id.substr(p + kTagLen, kHexLen);
        base = id.substr(0, p);
        return true;
    }
    return false;                                                 // an attempt at a stamp, badly formed
}

// ------------------------------------------------------------------ whose mother is this?
// The five answers, and nothing else. `Native` is not a suspicion: a bank that was cut by hand (Step 1) or
// crystallized out of the mother's own bytes (Step 6b) has never been near a donor, and design 5.1 keeps those
// working with the strictest setting on.
enum Claim {
    Native = 0,        // no stamp: a mother-native bank
    WovenSame = 1,     // stamped, and for the mother this run is
    WovenOther = 2,    // stamped for a different mother -- the one answer that is always a refusal
    BadShape = 3,      // a stamp nobody can read
    Unsigned = 4       // stamped, but this run never declared a mother to compare against
};

inline const char* claim_name(Claim c) {
    switch (c) {
        case Native: return "native";
        case WovenSame: return "woven same mother";
        case WovenOther: return "woven for another mother";
        case BadShape: return "stamp nobody can read";
        case Unsigned: return "stamped with no declared mother";
    }
    return "unknown";
}

inline Claim classify(const std::string& model_id, const std::string& mother_fingerprint) {
    std::string base, fp;
    if (!unweave(model_id, base, fp)) return BadShape;
    if (fp.empty()) return Native;
    if (mother_fingerprint.empty()) return Unsigned;   // nobody declared a mother, so nobody can compare
    std::string want, junk;
    if (!stamp_of(mother_fingerprint, want, junk)) return Unsigned;   // a run whose own stamp is unreadable
    return want == fp ? WovenSame : WovenOther;
}

// ------------------------------------------------------------------ accept, with the strictness the operator chose
// `strict` is `FNX_L7_SIGNATURE_STRICT` (on by default when the door is open, design 5.3): with it on, a stamp this
// engine cannot read is a refusal. With it off, the same bank is admitted **and counted** -- it cannot mean another
// mother, because the engine cannot read a mother out of it, so the honest answer is "let it through and say so
// loudly", not "pretend it matched". A stamp that names another mother is refused either way; that is the half of
// the contract no knob is allowed to soften.
inline bool accept(Claim c, bool strict, std::string& reason) {
    reason.clear();
    switch (c) {
        case Native: return true;
        case WovenSame: return true;
        case WovenOther:
            reason = "its stamp names a mother this engine is not running: a naturalized bank is only worth as much "
                     "as the mother it was distilled against";
            return false;
        case BadShape:
            if (!strict) return true;
            reason = "it carries an @mf stamp this engine cannot read: a truncated or non-hex digest is not a "
                     "mother, it is a typo";
            return false;
        case Unsigned:
            if (!strict) return true;
            reason = "it carries a stamp and this run never declared a mother fingerprint to compare it with, so "
                     "nobody can say whose expert this is";
            return false;
    }
    reason = "the claim came back as a number this switch does not know";
    return false;
}

// ------------------------------------------------------------------ the rows a naturalized bank claims
// A distilled expert is a range of rows in the *mother's* row space: `first_row + rows` must fit inside
// `nl * nexp`, exactly the bound the catalog builds its table against (l4_catalog.hpp:376 onwards). The multiply and
// the add are both done wide and checked, because a bank whose header came out of a bridge with a bad shape can
// claim 2^63 rows and an unchecked `first + rows` would wrap into a number that fits.
inline bool rows_fit(int nl, int nexp, unsigned long long first_row, unsigned long long rows, std::string& err) {
    err.clear();
    if (nl <= 0 || nexp <= 0) {
        err = "the model shape has to be known before a bank's rows can be: this run says " + std::to_string(nl) +
              " layers of " + std::to_string(nexp);
        return false;
    }
    if (rows == 0) {
        err = "a naturalized bank with no rows in it is a file, not an expert";
        return false;
    }
    const unsigned long long space = (unsigned long long) nl * (unsigned long long) nexp;
    if (first_row >= space) {
        err = "its first row " + std::to_string(first_row) + " is past the last row of this model (" +
              std::to_string(space) + " rows over " + std::to_string(nl) + " layers of " + std::to_string(nexp) + ")";
        return false;
    }
    if (rows > space - first_row) {
        err = "its rows " + std::to_string(first_row) + "+" + std::to_string(rows) + " do not fit the " +
              std::to_string(space) + " rows this model has";
        return false;
    }
    return true;
}

// ------------------------------------------------------------------ the doors (design 6.2)
// Cached the way every other door in this tree is cached (l4_catalog.hpp:66, l6_direct.hpp:90, l6_idle.hpp:90): an
// operator editing the environment halfway through a run means "restart", and a function-local std::string would be
// a static with a destructor on a path the loader has opinions about.
inline const char* adopt_knob() {
    static const char* p = std::getenv("FNX_L7_ADOPT");
    return p ? p : "";
}

inline bool armed() {
    static const int v = l4cat::word_on(adopt_knob()) ? 1 : 0;
    return v != 0;
}

// Strict by default *once the door is open*: an operator who opted into naturalized banks opted into knowing whose.
// `FNX_L7_SIGNATURE_STRICT=0` is the soft position, and it records rather than refuses (see accept above).
inline bool strict() {
    static const int v = [] {
        const char* p = std::getenv("FNX_L7_SIGNATURE_STRICT");
        if (!p || !*p) return 1;                                        // the door open and nothing said
        if (l4cat::word_on(p)) return 1;                                // 1 / true / yes
        if (std::strcmp(p, "0") == 0 || std::strcmp(p, "no") == 0 || std::strcmp(p, "false") == 0 ||
            std::strcmp(p, "off") == 0) return 0;                       // the soft position, named four ways
        return 1;                                                       // a word this knob does not speak: stay strict
    }();
    return v != 0;
}

// The mother this run answers to. Empty means "nobody told me", and classify() answers Unsigned for any stamped
// bank it sees from here. It is read once, like a door: a fingerprint is a fact about the model on disk, not a dial.
inline const char* mother_fingerprint() {
    static const char* p = std::getenv("FNX_L7_MOTHER_FINGERPRINT");
    return p ? p : "";
}

// How many naturalized banks a single idle tick may take. 2 is the number design 6.2 settles on: enough that a
// 128 MiB bank pair lands inside one quiet window pair, few enough that the window is never the reason a token is
// late. Out-of-range values fall back rather than being clamped, so a typo is visible in the line below.
inline int banks_per_tick() {
    const char* p = std::getenv("FNX_L7_MAX_BANKS_PER_TICK");
    if (!p || !*p) return 2;
    char* end = nullptr;
    const long long v = std::strtoll(p, &end, 10);
    if (end == p || v < 1 || v > 16) return 2;
    return (int) v;
}

// ------------------------------------------------------------------ what the port counts
// Plain counters behind the one thread that pumps the idle tick; a reader takes a copy. The distinction this keeps
// is the one design 6.1 asks for: `refused` never let a bank in, `quarantined` took one out again after it answered
// badly, and only the second one is a rollback.
struct Tally {
    long long seen = 0;               // verdicts asked
    long long adopted_native = 0;     // mother-native, admitted
    long long adopted_woven = 0;      // stamped for this mother, admitted
    long long refused_other = 0;      // stamped for another mother
    long long refused_shape = 0;      // a stamp nobody can read, refused because strict is on
    long long refused_unsigned = 0;   // stamped, and this run never declared a mother
    long long recorded_loose = 0;     // admitted anyway because strict is off, and said so
    long long refused_rows = 0;       // the rows it claims are not rows this model has
    long long quarantined = 0;        // taken out of the table after it answered
};

// One line, always the same fields, and printed by nobody until the door is open. Off: the empty string, and the
// caller prints nothing -- the same bargain `fnx: l6direct:` (Step 6a) and `fnx: l6idle:` (Step 6b) made, so the
// Step 5 / 6 parsers keep their line counts and this one is a new key rather than a new field.
//
// The mother named in the line is the one the verdicts were actually graded against, handed in rather than read from
// the environment here: a caller that overrode it (a desk run, a test, a tool) must not report somebody else's
// mother and let an operator read a match that never happened.
inline std::string report(const Tally& t, const char* at, const std::string& mother_fingerprint) {
    if (!armed()) return std::string();
    std::string fp, err;
    const bool have = stamp_of(mother_fingerprint, fp, err);
    const std::string who = have ? fp : std::string("none");
    char buf[512];
    std::snprintf(buf, sizeof(buf),
                  "fnx: l7adopt: at %s armed 1 strict %d mother %s seen %lld adopted %lld (native %lld, woven "
                  "%lld) refused %lld (other mother %lld, unreadable stamp %lld, no declared mother %lld, rows %lld) "
                  "recorded loose %lld quarantined %lld tick cap %d",
                  at ? at : "idle", strict() ? 1 : 0, who.c_str(), t.seen,
                  t.adopted_native + t.adopted_woven, t.adopted_native, t.adopted_woven,
                  t.refused_other + t.refused_shape + t.refused_unsigned + t.refused_rows, t.refused_other,
                  t.refused_shape, t.refused_unsigned, t.refused_rows, t.recorded_loose, t.quarantined,
                  banks_per_tick());
    return std::string(buf);
}

// ------------------------------------------------------------------ one verdict, the whole decision
struct Decision {
    bool accepted = false;
    Claim claim = Native;
    std::string reason;               // empty when accepted
    bool loose = false;               // accepted, but only because strict is off
    std::string stamp;                // the 16 hex digits, when there were 16 to read
};

inline Decision verdict(const std::string& model_id, const std::string& mother_fingerprint, bool strict_on,
                        int nl = 0, int nexp = 0, unsigned long long first_row = 0, unsigned long long rows = 0) {
    Decision d;
    d.claim = classify(model_id, mother_fingerprint);
    std::string base, fp;
    if (unweave(model_id, base, fp)) d.stamp = fp;
    std::string why;
    if (!accept(d.claim, strict_on, why)) {
        d.reason = model_id.empty() ? "an empty model_id: the stamp contract wants a name and a digest" : why;
        return d;
    }
    d.loose = (d.claim == BadShape || d.claim == Unsigned);
    if (rows != 0 || first_row != 0) {                 // 0/0: the caller has no row book to ask about yet
        std::string e;
        if (!rows_fit(nl, nexp, first_row, rows, e)) {
            d.reason = e;
            return d;
        }
    }
    d.accepted = true;
    return d;
}

// ------------------------------------------------------------------ the vector table (the cross-language pin)
// Every row is one (model_id, mother fingerprint, claim, accepted with strict on, accepted with strict off). The
// same lines are read back out of this file by tools/test_l7_hints.py and graded against its own answer, so the C++
// side and the Python side cannot quietly start disagreeing about what a stamp means. Keep the format exactly as
// the regex in that file expects it: L7VEC("<model_id>", "<mother fingerprint>", "<claim>", "<yes|no>", "<yes|no>").
struct SigVector {
    const char* model_id;
    const char* mother;
    const char* claim;
    const char* strict_yes;
    const char* loose_yes;
};

#define L7VEC(MODEL_ID, MOTHER, CLAIM, STRICT_YES, LOOSE_YES) {MODEL_ID, MOTHER, CLAIM, STRICT_YES, LOOSE_YES}

// The two fingerprints are the ones logs/tmp/s7a_hints_check/ records for the models on this host: the mother ship
// on the SSD and the first donor on the platter. They are constants here on purpose -- a pin that recomputes its own
// expectation proves nothing.
static const SigVector kVectors[] = {
    L7VEC("Qwen3.8-Flash-Next-GSQ-RCO", "sha256:32a3beb2dba37d443b2b0c781bfcfee1", "native", "yes", "yes"),
    L7VEC("l6idle-0.bank128", "sha256:32a3beb2dba37d443b2b0c781bfcfee1", "native", "yes", "yes"),
    L7VEC("Qwen3.8-Flash-Next-GSQ-RCO@mf32a3beb2dba37d44", "sha256:32a3beb2dba37d443b2b0c781bfcfee1", "same", "yes", "yes"),
    L7VEC("Qwen4-35B-A3B-abliterated@mf32a3beb2dba37d44", "sha256:32a3beb2dba37d443b2b0c781bfcfee1", "same", "yes", "yes"),
    L7VEC("Qwen4-35B-A3B-abliterated@mf14ef449496778fe9", "sha256:32a3beb2dba37d443b2b0c781bfcfee1", "other", "no", "no"),
    L7VEC("deepseek-donor@mfe8c9f5cc48df1730", "sha256:32a3beb2dba37d443b2b0c781bfcfee1", "other", "no", "no"),
    L7VEC("naturalized@MF32a3beb2dba37d44", "sha256:32a3beb2dba37d443b2b0c781bfcfee1", "native", "yes", "yes"),
    L7VEC("naturalized@mf", "sha256:32a3beb2dba37d443b2b0c781bfcfee1", "shape", "no", "yes"),
    L7VEC("naturalized@mf32a3beb2dba37d4", "sha256:32a3beb2dba37d443b2b0c781bfcfee1", "shape", "no", "yes"),
    L7VEC("naturalized@mf32a3beb2dba37d443", "sha256:32a3beb2dba37d443b2b0c781bfcfee1", "shape", "no", "yes"),
    L7VEC("naturalized@mfzzz3beb2dba37d44", "sha256:32a3beb2dba37d443b2b0c781bfcfee1", "native", "yes", "yes"),
    L7VEC("naturalized@mf32a3beb2dba37d44@mf32a3beb2dba37d44", "sha256:32a3beb2dba37d443b2b0c781bfcfee1", "same", "yes", "yes"),
    L7VEC("naturalized@mf32a3beb2dba37d44@mf14ef449496778fe9", "sha256:32a3beb2dba37d443b2b0c781bfcfee1", "other", "no", "no"),
    L7VEC("naturalized@mf32a3beb2dba37d44", "", "unsigned", "no", "yes"),
    L7VEC("naturalized@mf32a3beb2dba37d44", "sha256:deadbeef", "unsigned", "no", "yes"),
    L7VEC("", "sha256:32a3beb2dba37d443b2b0c781bfcfee1", "native", "yes", "yes"),
};

#undef L7VEC

// The claim name a vector line uses, next to the claim this code answers. Shared by the test and the desk tool so
// neither one invents a spelling.
inline const char* claim_word(Claim c) {
    switch (c) {
        case Native: return "native";
        case WovenSame: return "same";
        case WovenOther: return "other";
        case BadShape: return "shape";
        case Unsigned: return "unsigned";
    }
    return "unknown";
}

// How many of the pinned vectors this code answers differently. Zero is the contract; a non-zero answer is printed
// case by case by tools/l7_adopt_test.cpp so a regression names itself.
inline int vector_mismatches(std::vector<std::string>& complaints) {
    int bad = 0;
    for (std::size_t k = 0; k < sizeof(kVectors) / sizeof(kVectors[0]); ++k) {
        const SigVector& v = kVectors[k];
        const Claim got = classify(v.model_id, v.mother);
        if (std::strcmp(claim_word(got), v.claim) != 0) {
            complaints.push_back(std::string("vector ") + v.model_id + " answers " + claim_word(got) + ", the pin "
                                 "says " + v.claim);
            ++bad;
            continue;
        }
        std::string why;
        const bool got_strict = accept(got, true, why);
        const bool got_loose = accept(got, false, why);
        const bool want_strict = std::strcmp(v.strict_yes, "yes") == 0;
        const bool want_loose = std::strcmp(v.loose_yes, "yes") == 0;
        if (got_strict != want_strict || got_loose != want_loose) {
            complaints.push_back(std::string("vector ") + v.model_id + " accepts strict " +
                                 (got_strict ? "yes" : "no") + " loose " + (got_loose ? "yes" : "no") +
                                 ", the pin says strict " + v.strict_yes + " loose " + v.loose_yes);
            ++bad;
        }
    }
    return bad;
}

}   // namespace l7adopt
}   // namespace fnx
