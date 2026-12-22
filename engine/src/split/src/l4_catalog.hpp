//  Step 4a: the L4 / L5 ledger, read once at the engine's own boundary (docs/step4_unified_bank_catalog_design.md).
//
//  Until now the catalog existed only on the command line: src/tier_catalog.hpp was included by nothing but
//  src/bank_split.hpp:50, and the engine answered every expert row out of the mother ship's GGUF (model.cpp:1352,
//  l2_banks.cu:353, l2_pf.cu:2069). l2_evac_book.hpp:282 named the missing step -- "until a catalog step gives a GGUF
//  row a key of its own". This header is that step, and only that step: it turns a manifest into an absolute table of
//  row -> (ledger, asset, row_id) so a later step can ask "where do these bytes sleep, and may this route reach them"
//  without inventing its own answer. It seats nothing, copies nothing and calls no CUDA.
//
//  FNX_L4_CATALOG names one `.manifest`, or several separated by ':'. Unset or empty is the off position, and off is
//  the whole contract: no allocation, no file opened, no stat, no line printed -- a run without the knob is byte for
//  byte the run it always was (design 4).
//
//  Two conventions for a row number meet here, and both are legal on purpose (design 2.2). An asset whose `.idx`
//  already numbers its rows absolutely (a full-model cut, where bank_split.hpp:173 wrote first_row + k and first_row
//  was layer * NEXP + expert) needs no anchor. An asset cut layer by layer from 0 -- every asset this repo has cut so
//  far, and what graduates.txt's `row=500` means today -- carries an explicit `row_base` in its ledger record, and
//  the engine adds it. The absolute space is one and only one:
//
//      global_row = asset.row_base + idx_row_id        (0 .. nl * nexp - 1)
//
//  A row that two assets both claim is a ledger lying about its own bytes, so the first entry wins in ledger order
//  and the second is counted -- never silently overwritten, because the second one is the mistake somebody has to
//  find. A row that is not inside the model the engine is running is refused the same way a seat too small is
//  refused: counted, named, and left to the original.
//
//  Fail-closed, in the same shape the rest of the tree uses. A manifest that will not parse is refused with its path
//  and the catalog keeps the last good answer (tier_catalog.hpp:687); an asset whose index disagrees with its ledger
//  record (check_asset, tier_catalog.hpp:639), whose file moved out from under its recorded size, or whose index will
//  not load drops out with a counted reason and its rows keep travelling on the GGUF path. Nothing here can make a
//  row answer worse than it answers today.
//
//  The knob is held as a pointer in a static, exactly the way l2_naturalize.hpp:525 and delta_fold.hpp:898 hold one.
//  A function-local `std::string` here would be a static with a destructor, and taking that address is what grew a
//  cubin nobody launches twice before (step1 design 5, step3 design 10.8). This header's own state lives in the
//  Engine, not in a static.
#pragma once

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include <sys/stat.h>
#include <sys/types.h>
#include <unistd.h>

#include "bank128.hpp"
#include "tier_catalog.hpp"

namespace fnx {
namespace l4cat {

namespace book = fnx::bank128;
namespace tier = fnx::tier;

// Where the ledgers are. A pointer, kept once per process: an operator editing the environment mid-run is a restart,
// the same rule delta_fold.hpp:898 states for the fold ledger.
inline const char* knob() {
    static const char* p = std::getenv("FNX_L4_CATALOG");
    return p ? p : "";
}

inline bool armed() { return knob()[0] != '\0'; }

// What the table says about one absolute row. `bank == false` is not a refusal: it is "the original answers this row",
// which is exactly what every row does today. `present` is the one thing a stat can promise without reading a byte:
// the file was there, at the size the ledger recorded, at the moment the table was built.
struct Answer {
    int ledger = -1;
    int asset = -1;
    long long row_id = -1;
    bool bank = false;
    bool present = false;
};

// Every count a Gate C line reads. Counts are the table's current truth, recomputed when a ledger moves; a refusal
// that cost nothing is still a refusal somebody has to be able to see.
struct Counts {
    int ledgers = 0;
    int ledgers_refused = 0;
    int assets = 0;
    int assets_refused = 0;
    int originals = 0;
    int rows_total = 0;
    int rows_bank = 0;      // rows a cut bank answers
    int rows_present = 0;   // ... and their payload was there at its recorded size
    int rows_conflict = 0;  // a second asset claiming a row the first one already owned
    int rows_range = 0;     // a row this model does not have
    int payload_missing = 0;
    int payload_stale = 0;  // the file moved: its size is not what the ledger wrote down
    int decode_refused = 0;   // assets the archive gate closes for a decode miss (3.3)
    int prefill_refused = 0;  // ... and for a prompt batch
    long long stats = 0;      // stat() calls this pass spent: one per asset, plus one per ledger on a refresh
};

// The shelf itself. One Catalog, one absolute table, and the counters above.
class Ledger {
public:
    // Read every ledger FNX_L4_CATALOG names, then build the table over nl * nexp rows. `model_id` may be empty (a
    // desk run with no model); a non-empty one refuses a ledger that describes a different model, because a table
    // holding another model's rows is the one mistake a fallback cannot undo. False only for a caller's own mistake
    // (a shape the model does not have); a ledger that will not parse is counted and the run keeps the GGUF path.
    bool open(int nl, int nexp, const char* model_id, std::string& err);

    // The same read with the list of ledgers handed in, for the desk test and for anything else that wants the table
    // without the environment: open() is this with knob()'s list. The knob stays the engine's one way in; a test that
    // setenvs after the first armed() call would be testing a pointer that was already read (design 3.1).
    bool open_list(const char* list, int nl, int nexp, const char* model_id, std::string& err);

    // The invalidation rule, one step above the catalog's: re-read only a ledger whose size or mtime moved, and
    // rebuild the table only when one did. Returns how many were re-read, 0 for a quiet boundary, -1 when a moved
    // ledger no longer parses (which keeps the last good table, tier_catalog.hpp:715).
    int refresh(std::string& err);

    // Null when nothing is in sight: the knob off, a shape never opened, or a row number the model does not have.
    const Answer* answer(long long global_row) const {
        if (rows_.empty() || global_row < 0 || (std::size_t) global_row >= rows_.size()) return nullptr;
        return &rows_[(std::size_t) global_row];
    }

    // The route gate for one row. A row the original answers is today's read and always allowed -- the gate exists
    // for the bytes the catalog put somewhere a hot path must not reach.
    bool route_ok(long long global_row, unsigned char route, bool hand_back_pages, std::string& err) const;

    // The record beside an answer, or null when the table has none. The Catalog keeps its entries in place across a
    // refresh, so an index taken before one stays valid.
    const tier::Asset* asset_of(const Answer& a) const {
        const tier::Entry* en = cat_.at((std::size_t) a.ledger);
        if (!en || a.asset < 0 || (std::size_t) a.asset >= en->manifest.assets.size()) return nullptr;
        return &en->manifest.assets[(std::size_t) a.asset];
    }

    const Counts& counts() const { return c_; }
    const std::string& why() const { return why_; }
    bool opened() const { return opened_; }
    int rows() const { return (int) rows_.size(); }
    const tier::Catalog& catalog() const { return cat_; }

    // One line, and a second one only when something was refused. Off, this says nothing at all: the caller reaches
    // it only from a path the knob opened.
    void say(const char* at) const;

private:
    void remember(const std::string& why) { if (why_.empty() && !why.empty()) why_ = why; }
    void build(int nl, int nexp);
    void count_routes();

    tier::Catalog cat_;
    std::vector<Answer> rows_;
    Counts c_;
    std::string why_;
    bool opened_ = false;
    int nl_ = 0, nexp_ = 0;
};

// The hot-path gate, per row: the asset the ledger named, the tier it says it sleeps on, and 3.3's answer. A row the
// catalog does not know is not a refusal -- it is the read that has always happened.
inline bool Ledger::route_ok(long long global_row, unsigned char route, bool hand_back_pages, std::string& err) const {
    const Answer* a = answer(global_row);
    if (!a || !a->bank) return true;
    const tier::Asset* rec = asset_of(*a);
    if (!rec) {
        err = "the table names an asset this catalog no longer holds";
        return false;
    }
    return tier::Catalog::allow(*rec, route, hand_back_pages, err);
}

// One ledger path of FNX_L4_CATALOG; a doubled or trailing ':' yields the empty one, and the last path runs to the
// end of the list. The list is split here rather
// than by a library call so the engine's own rules -- a path is a path, and an empty entry is an operator's typo --
// are the ones a desk test can name.
inline bool next_ledger_path(const std::string& list, std::size_t& at, std::string& out) {
    if (at > list.size()) return false;
    const std::size_t sep = list.find(':', at);
    out = list.substr(at, sep == std::string::npos ? std::string::npos : sep - at);
    at = (sep == std::string::npos) ? list.size() + 1 : sep + 1;
    return true;
}

inline bool Ledger::open(int nl, int nexp, const char* model_id, std::string& err) {
    if (!armed()) return false;   // the knob off: no file, no stat, no allocation, no line
    return open_list(knob(), nl, nexp, model_id, err);
}

inline bool Ledger::open_list(const char* list, int nl, int nexp, const char* model_id, std::string& err) {
    err.clear();
    if (!list || !*list) return false;   // an empty list is the off position, whoever handed it over
    if (nl <= 0 || nexp <= 0) {
        err = "the catalog wants a model shape, and this run says " + std::to_string(nl) + " layers of " +
              std::to_string(nexp);
        return false;
    }
    std::size_t at = 0;
    for (std::string path; next_ledger_path(list, at, path);) {
        if (path.empty()) {
            ++c_.ledgers_refused;
            remember("FNX_L4_CATALOG names an empty ledger path");
            continue;
        }
        // Read it once to ask whose model it is, then let the catalog read it the way it wants to. Two reads of a
        // few hundred bytes, so a ledger for another model never enters the catalog at all -- Catalog has no undo.
        tier::Manifest probe;
        if (!tier::load_manifest(path, probe, err)) {
            ++c_.ledgers_refused;
            remember(err);
            err.clear();
            continue;
        }
        if (model_id && *model_id && !probe.model_id.empty() && probe.model_id != model_id) {
            ++c_.ledgers_refused;
            remember(path + ": its ledger describes " + probe.model_id + ", and this engine is running " + model_id);
            continue;
        }
        std::string e;
        if (!cat_.add(path, e)) {
            ++c_.ledgers_refused;
            remember(e);
            continue;
        }
    }
    nl_ = nl;
    nexp_ = nexp;
    opened_ = true;
    build(nl, nexp);
    return true;
}

inline void Ledger::build(int nl, int nexp) {
    rows_.assign((std::size_t) nl * (std::size_t) nexp, Answer{});
    Counts c;
    c.rows_total = nl * nexp;
    for (std::size_t k = 0; k < cat_.size(); ++k) {
        const tier::Entry* en = cat_.at(k);
        if (!en) continue;
        ++c.ledgers;
        const tier::Manifest& m = en->manifest;
        for (std::size_t j = 0; j < m.assets.size(); ++j) {
            const tier::Asset& a = m.assets[j];
            ++c.assets;
            if (a.is_gguf()) {   // an original: it has no row table, so the rows it carries are the ones nobody claimed
                ++c.originals;
                continue;
            }
            std::string got, idx_path, e;
            if (!book::resolve_ref(a.path_knob, got, e) || !book::resolve_ref(a.idx_knob, idx_path, e)) {
                ++c.assets_refused;
                remember(m.model_id + " " + a.path_knob + ": " + e);
                continue;
            }
            // One stat per asset, and nothing else: the promise the ledger is kept on (tier_catalog.hpp:20-22). A
            // file whose size moved is a different asset than the one priced, so its rows go back to the original.
            struct stat st;
            const bool there = ::stat(got.c_str(), &st) == 0;
            ++c.stats;
            bool present = false;
            if (!there) {
                ++c.payload_missing;   // an archive asset nobody mounted is a fact, not a lie: its rows still resolve
            } else if (a.size != 0 && (unsigned long long) st.st_size != a.size) {
                ++c.payload_stale;
                ++c.assets_refused;
                remember(got + ": the ledger priced " + std::to_string(a.size) + " bytes and the file is " +
                         std::to_string((long long) st.st_size));
                continue;
            } else {
                present = true;
            }
            book::Idx idx;
            if (!book::load_idx(idx_path, idx, e)) {
                ++c.assets_refused;
                remember(idx_path + ": " + e);
                continue;
            }
            if (!tier::check_asset(m, a, idx, e)) {
                ++c.assets_refused;
                remember(idx_path + ": " + e);
                continue;
            }
            // The route gate, asked once per asset at the boundary rather than once per row on a hot one.
            std::string re;
            if (!tier::Catalog::allow(a, (unsigned char) tier::RouteDecodeHot, false, re)) ++c.decode_refused;
            if (!tier::Catalog::allow(a, (unsigned char) tier::RoutePrefillBatch, false, re)) ++c.prefill_refused;
            for (std::size_t r = 0; r < idx.rows.size(); ++r) {
                const long long g = a.row_base + idx.rows[r].row_id;
                if (g < 0 || g >= (long long) rows_.size()) {
                    ++c.rows_range;
                    remember(m.model_id + " " + a.path_knob + " row " + std::to_string(idx.rows[r].row_id) +
                             " lands on " + std::to_string(g) + ", and this model has rows 0.." +
                             std::to_string((long long) rows_.size() - 1));
                    continue;
                }
                Answer& cur = rows_[(std::size_t) g];
                if (cur.bank) {
                    ++c.rows_conflict;
                    remember("row " + std::to_string(g) + " is claimed twice: by " +
                             (asset_of(cur) ? asset_of(cur)->path_knob : std::string("(earlier ledger)")) +
                             " first, and by " + a.path_knob + " again");
                    continue;
                }
                cur.ledger = (int) k;
                cur.asset = (int) j;
                cur.row_id = idx.rows[r].row_id;
                cur.bank = true;
                cur.present = present;
                ++c.rows_bank;
                if (present) ++c.rows_present;
            }
        }
    }
    c_.ledgers = c.ledgers;
    c_.assets = c.assets;
    c_.originals = c.originals;
    c_.assets_refused = c.assets_refused;
    c_.payload_missing = c.payload_missing;
    c_.payload_stale = c.payload_stale;
    c_.rows_total = c.rows_total;
    c_.rows_bank = c.rows_bank;
    c_.rows_present = c.rows_present;
    c_.rows_conflict = c.rows_conflict;
    c_.rows_range = c.rows_range;
    c_.decode_refused = c.decode_refused;
    c_.prefill_refused = c.prefill_refused;
    // The stat count is the one number that says what opening the table cost, so it is copied like the rest: left at
    // zero here, the line would promise a budget it never spent and a Gate C run could not tell a 12-stat table from
    // a table that walked the platter a thousand times.
    c_.stats = c.stats;
}

inline int Ledger::refresh(std::string& err) {
    if (!opened_) return 0;   // the knob off, or nothing was ever opened: a quiet boundary answers zero
    std::string e;
    const int moved = cat_.refresh(e);
    if (moved < 0) {
        ++c_.ledgers_refused;
        remember(e);   // the last good table stays in front of the engine, exactly as tier_catalog.hpp:715 promises
        err = e;
        return -1;
    }
    if (moved == 0) return 0;
    c_.ledgers_refused = 0;   // a boundary that healed does not keep accusing the ledger that healed
    why_.clear();
    build(nl_, nexp_);
    return moved;
}

inline void Ledger::say(const char* at) const {
    if (!opened_) return;   // off: the caller never reaches here, and if it does, nothing is said
    std::fprintf(stderr,
                 "fnx: l4cat: %s: %d ledger(s) and %d asset(s) read, %d of %d rows answer from a cut bank (%d with "
                 "their payload at the recorded size), %d original(s) carry the rest; refused %d ledger(s), %d "
                 "asset(s), %d row(s) outside this model, %d row(s) claimed twice; %d asset(s) missing their file, "
                 "%d with a size that moved; decode refuses %d and a prompt batch %d (%d stat)\n",
                 at ? at : "armed", c_.ledgers, c_.assets, c_.rows_bank, c_.rows_total, c_.rows_present, c_.originals,
                 c_.ledgers_refused, c_.assets_refused, c_.rows_range, c_.rows_conflict, c_.payload_missing,
                 c_.payload_stale, c_.decode_refused, c_.prefill_refused, (int) c_.stats);
    if (!why_.empty()) std::fprintf(stderr, "fnx: l4cat: the first refusal: %s\n", why_.c_str());
}

}  // namespace l4cat
}  // namespace fnx
