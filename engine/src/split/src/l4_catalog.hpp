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
#include <algorithm>
#include <atomic>
#include <mutex>
#include <string>
#include <vector>

#include <sys/stat.h>
#include <sys/types.h>
#include <unistd.h>

#include "bank128.hpp"
#include "tier_catalog.hpp"
// delta_decode.hpp:61 is what says which rows of a difference bank are the basis and not rows of the model. The
// header is host-only and pulls nothing but bank128.hpp, so naming the floor here cannot grow the device image.
#include "delta_decode.hpp"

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

// Step 4d's door (docs/step4_unified_bank_catalog_design.md 2.5 and 15): the same ledgers, read the same once, but
// the difference banks they name become first-class entries of a *second* table instead of seats in the first one.
// A LOWRANK_DELTA / ACTIVE_CHAN_DELTA / BITPLANE_SLICE asset carries bytes that are not a row of the model -- they
// add themselves onto one -- so it can never win a whole-row seat, and today it either collides with the bank beside
// it (rows_conflict) or steals the row from it and then gets refused by src/l4_bank.hpp's own delta rule. The knob
// gives those ledgers a shelf of their own: the same absolute row number answers both, the plain bank keeps saying
// where the row sleeps, and the delta says what may be added onto it.
//
// Held as a pointer in a static, exactly like the one above: a function-local std::string here is a static with a
// destructor, and taking its address is what grew a cubin nobody launches twice (step1 design 5, step3 design 10.8).
inline const char* delta_knob() {
    static const char* p = std::getenv("FNX_DELTA_FROM_CATALOG");
    return p ? p : "";
}

// Two gates, and the second one is Step 4a's: with no FNX_L4_CATALOG there is no ledger to read a difference out of.
// Off -- the default -- this answers false before an asset's tag is even looked at, the delta table is never
// allocated, not one delta row is counted, and the whole-row table below is built one byte at a time as it was
// before this header grew a second shelf.
inline bool delta_armed() {
    static const int v = (std::strcmp(delta_knob(), "1") == 0 || std::strcmp(delta_knob(), "true") == 0 ||
                          std::strcmp(delta_knob(), "yes") == 0)
                             ? 1
                             : 0;
    return v != 0 && armed();
}

// What the table says about one absolute row. `bank == false` is not a refusal: it is "the original answers this row",
// which is exactly what every row does today. `present` is the one thing a stat can promise without reading a byte:
// the file was there, at the size the ledger recorded, at the moment the table was built.
struct Answer {
    int ledger = -1;
    int asset = -1;
    long long row_id = -1;
    bool bank = false;
    bool present = false;
    // Step 4d: the row's own length, as the index beside this asset recorded it. The difference shelf prices itself
    // against exactly this number -- a difference no smaller than the row it adds itself onto is not worth folding --
    // and a Gate C can read that price without opening a second file.
    std::size_t bytes = 0;
};

// What the difference shelf says about one absolute row. This is a parallel answer, never a replacement: the Answer
// above still names the whole-row bank (or the original) that answers the same number, and neither Step 2b's seat
// nor Step 3's fold changes that. `tag` is which of the three difference shapes it is, because three different
// kernels add them back (src/delta_apply.cu's k_delta_apply / _chan / _plane).
struct DeltaAnswer {
    int ledger = -1;
    int asset = -1;
    long long row_id = -1;
    bool present = false;
    unsigned char tag = 0;              // bank128's TagLowrankDelta / TagActiveChanDelta / TagBitplaneSlice
    std::string digest;                 // the difference's own base_digest: 16 hex, made one by bank128.hpp:882
    unsigned long long row_crc64 = 0;   // this row's check value, the one a graduation's crc64= has to repeat
    std::size_t bytes = 0;              // the payload this difference carries, against Answer::bytes above
    bool hdd = false;                   // its asset sleeps on a platter: both hot routes are shut (design 3.3)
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
    // Step 4d: the difference shelf, counted apart so "the door was shut" can never be read as "this model has no
    // differences". None of these move unless FNX_DELTA_FROM_CATALOG is on; the last one moves only when it is off.
    int delta_assets = 0;      // assets whose index is a difference (any of the three tags)
    int delta_rows = 0;        // rows on the delta table -- the basis/meta rows are not rows of the model
    int delta_lowrank = 0;     // ... by which kernel answers them
    int delta_chan = 0;
    int delta_plane = 0;
    int delta_paired = 0;      // delta rows whose number a whole-row bank answers too (the normal, intended shape)
    int delta_meta = 0;        // rows at or above delta_decode.hpp:61's meta floor, skipped as rows
    int delta_range = 0;       // a difference row this model does not have
    int delta_conflict = 0;    // a second difference asset claiming one this shelf already owns
    int delta_no_digest = 0;   // a difference index with no base_digest to bind itself to
    int delta_hdd = 0;         // difference rows whose asset a platter puts out of reach of both hot routes (3.3)
    int delta_unbuilt = 0;     // difference rows left off the shelf because FNX_DELTA_FROM_CATALOG is off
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

    // Step 4d: what the difference shelf answers for the same absolute number, or null when it holds nothing there.
    // Null is the whole story of a run with FNX_DELTA_FROM_CATALOG off: the shelf was never allocated, so there is
    // no allocation, no count and no word -- and the whole-row table above is the only answer there ever was.
    const DeltaAnswer* delta_answer(long long global_row) const {
        if (delta_.empty() || global_row < 0 || (std::size_t) global_row >= delta_.size()) return nullptr;
        const DeltaAnswer& d = delta_[(std::size_t) global_row];
        return d.asset >= 0 ? &d : nullptr;
    }

    // The ledger record beside a difference answer. Same catalog, different shelf: a difference asset and the
    // whole-row bank under the same row are two records, and neither one overwrites the other.
    const tier::Asset* asset_of(const DeltaAnswer& d) const {
        const tier::Entry* en = cat_.at((std::size_t) d.ledger);
        if (!en || d.asset < 0 || (std::size_t) d.asset >= en->manifest.assets.size()) return nullptr;
        return &en->manifest.assets[(std::size_t) d.asset];
    }

    // 3.3's gate asked of the difference itself. A delta bank on the archive is out of reach of a decode miss and of
    // a prompt batch whatever the bank under it may legally do, and the answer never reads a byte.
    bool delta_route_ok(long long global_row, unsigned char route, std::string& err) const;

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

    // Step 5a: every payload path this table can name, sorted and deduplicated. A reload asks the lease pool which
    // files the next generation still wants, and the answer has to be the assets and not the rows: a row that is not
    // cut today can be cut by the manifest that is being adopted, and a lease nobody has asked for yet is not a
    // lease to hand back. One resolve per asset, no stat, no open -- the pool stats what it carries.
    std::vector<std::string> named_payloads() const;

    // One line, and a second one only when something was refused. Off, this says nothing at all: the caller reaches
    // it only from a path the knob opened.
    void say(const char* at) const;

    // Step 4d's line, and its own prefix: `l4delta:` and not `l4cat:`, so a run that read a difference shelf and a
    // run that read only seats cannot be counted as each other. Off (the default) this prints nothing at all.
    void say_delta(const char* at) const;

private:
    void remember(const std::string& why) { if (why_.empty() && !why.empty()) why_ = why; }
    void build(int nl, int nexp);
    void count_routes();

    tier::Catalog cat_;
    std::vector<Answer> rows_;
    std::vector<DeltaAnswer> delta_;   // Step 4d's shelf: allocated only with FNX_DELTA_FROM_CATALOG on
    Counts c_;
    std::string why_;
    bool opened_ = false;
    int nl_ = 0, nexp_ = 0;
};

// Step 5b's ear. A hot route that the archive gate shut is the only event worth waking a platter for, and this is
// the one place that both of them -- the arena fill's decision (src/l4_bank.hpp) and the prompt's batch check
// (engine.cu's l4_route_ok) -- pass through, so the trigger is wired here once instead of twice.
//
// The hook is an atomic pointer that starts null and stays null unless the staging worker binds it, which it does
// only when FNX_L5_STAGE names a ledger (src/l4_stage.hpp). A run without the knob therefore pays one relaxed load
// of a null pointer on a refusal it was already paying for, and no thread, table or word appears anywhere: the
// direction of the dependency is the reason this sits in this header rather than the other way round --
// l4_stage.hpp reads the seat table, so the seat table cannot read l4_stage.hpp.
using RefuseHook = void (*)(unsigned long long key, unsigned long long stamp, unsigned char route);

inline std::atomic<RefuseHook>& refuse_hook_slot() {
    static std::atomic<RefuseHook> h{nullptr};
    return h;
}

// The job's name, made only out of numbers the table already holds: which ledger, which asset inside it, plus one so
// that asset 0 of ledger 0 is not the empty slot. A worker resolves the pair against whatever generation answers
// now, and the stamp below is what tells it when "now" has moved the asset somewhere else.
inline unsigned long long job_key(int ledger, int asset) {
    return ((unsigned long long) (unsigned int) ledger << 32) | ((unsigned int) asset + 1u);
}

// The three figures that say *which* bytes this line of the ledger meant. A promotion rewrites all three, so a job
// that outlives its own promotion reads back a different stamp and is dropped rather than promoting a stranger.
inline unsigned long long job_stamp(const tier::Asset& a) {
    const unsigned long long fold[3] = {a.size, (unsigned long long) a.mtime_ns, a.payload_crc64};
    return book::crc64_xz(fold, sizeof fold);
}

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
    const bool may = tier::Catalog::allow(*rec, route, hand_back_pages, err);
    if (!may) {
        // Off, this is one relaxed load of a null pointer. On, it is the ask: never a wait, never a read, never a
        // word -- the platter is woken by the worker that reads the counter, not by the row that filled it.
        const RefuseHook ear = refuse_hook_slot().load(std::memory_order_relaxed);
        if (ear) ear(job_key(a->ledger, a->asset), job_stamp(*rec), route);
    }
    return may;
}

// The same gate for the difference shelf. A row the shelf does not know is not a refusal either: it is a row nobody
// proposed to fold, and the caller's whole-row read is the read that has always happened.
inline bool Ledger::delta_route_ok(long long global_row, unsigned char route, std::string& err) const {
    const DeltaAnswer* d = delta_answer(global_row);
    if (!d) return true;
    const tier::Asset* rec = asset_of(*d);
    if (!rec) {
        err = "the difference table names an asset this catalog no longer holds";
        return false;
    }
    return tier::Catalog::allow(*rec, route, false, err);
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
    // Step 4d: the shelf is rebuilt whole, exactly like the seat table above it. Left standing, its own rows would
    // be claimed a second time by the very asset that put them there -- a refresh would report every difference as
    // a conflict and answer none of them, which tools/l4_delta_catalog_test.cpp caught on its second build. Off,
    // the shelf is dropped rather than kept: the door does not open mid-process, and holding 24,576 slots for a
    // shelf nobody will read is not what "off" promises.
    if (delta_armed()) delta_.assign((std::size_t) nl * (std::size_t) nexp, DeltaAnswer{});
    else delta_.clear();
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
            const bool decode_ok = tier::Catalog::allow(a, (unsigned char) tier::RouteDecodeHot, false, re);
            if (!decode_ok) ++c.decode_refused;
            const bool prefill_ok = tier::Catalog::allow(a, (unsigned char) tier::RoutePrefillBatch, false, re);
            if (!prefill_ok) ++c.prefill_refused;
            // Step 4d: a difference goes onto its own shelf, and the seats above never see it. Its bytes are not a
            // row of the model -- they add themselves onto one (bank128.hpp:98's delta_tag is what says so) -- so
            // letting it claim a whole-row seat would either collide with the bank that really answers the row or
            // steal that row and then be refused by src/l4_bank.hpp's own delta rule. Both of those are silent
            // losses a Gate C cannot tell apart from a model with no differences at all.
            //
            // With the door shut the rows are counted and left out (delta_unbuilt): not allocated, not answerable,
            // not one word about them beyond this number. That is the off contract, and it is measurable.
            if (book::delta_tag(idx.tag)) {
                ++c.delta_assets;
                if (idx.delta.base_digest.empty()) ++c.delta_no_digest;
                if (!delta_armed()) {
                    for (std::size_t r = 0; r < idx.rows.size(); ++r)
                        if (idx.rows[r].row_id < fnx::delta::DELTA_META_ROW_ID0) ++c.delta_unbuilt;
                    // Falling through is the point: a shut door means no shelf, not a different seat table. The
                    // asset keeps the seat Step 4a through 4c gave it, and src/l4_bank.hpp is what refuses a
                    // difference there by name into its own delta column -- the answer tools/l4_bank_fill_test.cpp
                    // holds that road to. Only an open door moves a difference off the seats, below.
                } else {
                    for (std::size_t r = 0; r < idx.rows.size(); ++r) {
                        const book::Row& rr = idx.rows[r];
                        // The basis a low-rank difference multiplies into, or the channel mask a masked one reads: a row
                        // of the *difference*, never a row of the model (delta_decode.hpp:229 counts them apart).
                        if (rr.row_id >= fnx::delta::DELTA_META_ROW_ID0) {
                            ++c.delta_meta;
                            continue;
                        }
                        const long long g = a.row_base + rr.row_id;
                        if (g < 0 || g >= (long long) delta_.size()) {
                            ++c.delta_range;
                            remember(m.model_id + " " + a.path_knob + " difference row " + std::to_string(rr.row_id) +
                                     " lands on " + std::to_string(g) + ", and this model has rows 0.." +
                                     std::to_string((long long) delta_.size() - 1));
                            continue;
                        }
                        DeltaAnswer& cur = delta_[(std::size_t) g];
                        if (cur.asset >= 0) {
                            ++c.delta_conflict;
                            remember("difference row " + std::to_string(g) + " is claimed twice: by " +
                                     (asset_of(cur) ? asset_of(cur)->path_knob : std::string("(earlier ledger)")) +
                                     " first, and by " + a.path_knob + " again");
                            continue;
                        }
                        cur.ledger = (int) k;
                        cur.asset = (int) j;
                        cur.row_id = rr.row_id;
                        cur.present = present;
                        cur.tag = idx.tag;
                        cur.digest = idx.delta.base_digest;
                        cur.row_crc64 = rr.crc64;
                        cur.bytes = rr.bytes;
                        cur.hdd = !decode_ok || !prefill_ok;
                        if (cur.hdd) ++c.delta_hdd;
                        ++c.delta_rows;
                        if (idx.tag == book::TagLowrankDelta) ++c.delta_lowrank;
                        else if (idx.tag == book::TagActiveChanDelta) ++c.delta_chan;
                        else if (idx.tag == book::TagBitplaneSlice) ++c.delta_plane;
                    }
                    continue;
                }
            }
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
                // The row's own length, off the same index: Step 4d's shelf prices a difference against this, and
                // a bank whose row is a different length than this model's is refused above, so the number here is
                // one the index and the ledger both signed.
                cur.bytes = idx.rows[r].bytes;
                ++c.rows_bank;
                if (present) ++c.rows_present;
            }
        }
    }
    c_.ledgers = c.ledgers;
    c_.assets = c.assets;
    // Both shelves are full now, so the pairing can be counted once instead of per asset: an asset order inside a
    // ledger is not a promise about which shelf lands first.
    for (std::size_t g = 0; g < delta_.size(); ++g)
        if (delta_[g].asset >= 0 && g < rows_.size() && rows_[g].bank) ++c.delta_paired;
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
    // Step 4d's shelf, copied like every other column: a count that stays in the local is a count a Gate C never
    // sees, and the one line below is the only place a reader looks.
    c_.delta_assets = c.delta_assets;
    c_.delta_rows = c.delta_rows;
    c_.delta_lowrank = c.delta_lowrank;
    c_.delta_chan = c.delta_chan;
    c_.delta_plane = c.delta_plane;
    c_.delta_paired = c.delta_paired;
    c_.delta_meta = c.delta_meta;
    c_.delta_range = c.delta_range;
    c_.delta_conflict = c.delta_conflict;
    c_.delta_no_digest = c.delta_no_digest;
    c_.delta_hdd = c.delta_hdd;
    c_.delta_unbuilt = c.delta_unbuilt;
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

// Step 4d's one line. It is said by whoever says the seat line, at the same boundary, and only with the door open:
// FNX_DELTA_FROM_CATALOG off (the default) leaves the process with no `l4delta:` line at all, which is what a Gate C
// reads as "this run never looked at a difference bank". The columns are the table's own counts -- a run that read a
// shelf of three tags, a run that read one, and a run whose ledgers hold no differences each say something
// different, and none of them is silent.
inline void Ledger::say_delta(const char* at) const {
    if (!opened_ || !delta_armed()) return;   // off: not one byte
    std::fprintf(stderr,
                 "fnx: l4delta: %s: %d difference asset(s) read as first-class entries and %d row(s) on the delta "
                 "table (%d low-rank, %d masked-channel, %d bit-plane); %d of them share their number with a "
                 "whole-row bank, %d meta row(s) skipped, %d row(s) outside this model, %d claimed twice, %d row(s) "
                 "on a platter both hot routes shut, %d asset(s) with no base_digest; %d difference row(s) left off "
                 "the shelf with the door shut\n",
                 at ? at : "load", c_.delta_assets, c_.delta_rows, c_.delta_lowrank, c_.delta_chan, c_.delta_plane,
                 c_.delta_paired, c_.delta_meta, c_.delta_range, c_.delta_conflict, c_.delta_hdd, c_.delta_no_digest,
                 c_.delta_unbuilt);
}

// ------------------------------------------------------------------ Step 5a: a table that can change between windows
//
// Everything above answers "where do these bytes sleep" for a table read once, at the engine's own load boundary
// (docs/step5_dynamic_catalog_staging_design.md 3.1). Step 5a lets a manifest join while the engine is serving: a
// grown expert is cut into a .bank128, the manifest is rewritten, the seat table is rebuilt, and the next window
// reads the new answer -- no restart, no lock in front of the reads already running, and no half-adopted table when
// the manifest is broken.
//
// The shape is a generation. A Snapshot pairs one Ledger with a number and a reference count: a reader takes the
// current pointer and pins it, a writer swaps the pointer, and a retired generation dies only when its count comes
// back to zero. The count is one atomic and the swap is one pointer store, so the hot paths keep exactly the
// lock-free reads Step 4e and 4f gave them -- no mutex appears anywhere between a decision and a pread.
//
// Death is a claim, not a decrement. Whatever wants to die compares its count from 0 to -1; whoever wins owns it,
// and a pin that arrives afterwards sees the -1, steps back, and answers out of whatever table is current. That is
// what makes "freed while somebody is still reading" impossible without putting a lock in the reader's way, and it
// is why the count is a signed int rather than a plain counter.

// A switch word, spelled the way every other switch in this tree spells it.
inline bool word_on(const char* p) {
    return p && (std::strcmp(p, "1") == 0 || std::strcmp(p, "true") == 0 || std::strcmp(p, "yes") == 0);
}

// The reload door. Two gates, and the second one is Step 4a's: with no FNX_L4_CATALOG there is no table to reload.
// Off -- the default -- the generation slot stays empty, acquire() answers null on one relaxed load, no snapshot is
// allocated, no thread starts and nothing is said: a run without this knob is, byte for byte, the run it always was.
inline const char* reload_knob() {
    static const char* p = std::getenv("FNX_L4_CATALOG_RELOAD");
    return p ? p : "";
}

inline bool reload_armed() {
    static const int v = word_on(reload_knob()) ? 1 : 0;
    return v != 0 && armed();
}

// Whether a reload may take a *different list* of ledgers than the one the process started with. The default is no:
// FNX_L4_CATALOG stays the engine's one way in for the life of the process, the rule knob() above keeps. An operator
// who wants a new manifest to join asks for this switch as well, and a request that names a list without it is
// refused in its own words instead of being quietly narrowed to the boot list.
inline const char* allow_list_knob() {
    static const char* p = std::getenv("FNX_L4_CATALOG_RELOAD_ALLOW_LIST");
    return p ? p : "";
}

inline bool allow_list_armed() {
    static const int v = word_on(allow_list_knob()) ? 1 : 0;
    return v != 0;
}

// Step 5b's second way into the generation machinery. A promotion rewrites a ledger from behind the engine, and the
// reader that has to notice is the same reader Step 5a made generation-aware -- so a run with FNX_L5_STAGE open and
// FNX_L4_CATALOG_RELOAD shut still turns the table over when a bank lands, rather than waiting for a boundary that
// may not come. The slot starts empty either way, so acquire() answers null and every row reads the table the load
// boundary handed over until the first promotion publishes one: a knob nobody turned costs nothing.
inline bool stage_armed() {
    static const int v = word_on(std::getenv("FNX_L5_STAGE")) ? 1 : 0;
    return v != 0 && armed();
}

// Step 6a's way into the same machinery. A cut gathers a platter GGUF into a real bank and rewrites a ledger from
// behind the engine, which is the same job Step 5b's promotion does and the same reader Step 5a made aware of
// generations -- so a run with FNX_L6_DIRECT open and FNX_L4_CATALOG_RELOAD shut still turns the table over when a
// cut lands, instead of waiting for a boundary that may not come. Off -- the default -- it is one static and a test
// against zero, and the slot stays empty exactly as it was.
inline bool l6_armed() {
    static const int v = word_on(std::getenv("FNX_L6_DIRECT")) ? 1 : 0;
    return v != 0 && armed();
}

// Step 6b's way into the same machinery, and the same story a third time: an idle-window crystallization appends a
// quantized asset to a ledger from behind the engine, so a run with FNX_L6_IDLE_QUANT open and
// FNX_L4_CATALOG_RELOAD shut still turns the table over when that bank lands. Off -- the default -- one static and a
// test against zero, and the slot stays empty exactly as it was.
inline bool l6idle_armed() {
    static const int v = word_on(std::getenv("FNX_L6_IDLE_QUANT")) ? 1 : 0;
    return v != 0 && armed();
}

// The one question the reader asks: may a generation be in front of me at all. The reload door, the staging door or
// the direct-read door opens it; nothing else does, and with none of them the answer is one static and a test
// against zero.
inline bool generations_armed() { return reload_armed() || stage_armed() || l6_armed() || l6idle_armed(); }

// One generation of the seat table. `owns` says whether this generation has to delete the Ledger behind it, which is
// false for generation 0: that table is engine.cu's own function-local object, alive for the life of the process,
// and only the wrapper around it dies.
struct Snapshot {
    const Ledger* led = nullptr;
    bool owns = false;
    unsigned long long gen = 0;
    std::atomic<int> refs{0};
    std::atomic<bool> retired{false};
};

// The slot the current generation stands in, and the list of retired ones still holding references. A pointer and a
// list behind one mutex that only a writer and a reclaim pass ever touch; readers touch neither.
inline std::atomic<const Snapshot*>& current_slot() {
    static std::atomic<const Snapshot*> p{nullptr};
    return p;
}

inline std::mutex& reclaim_mu() {
    static std::mutex m;
    return m;
}

inline std::vector<const Snapshot*>& pending_slot() {
    static std::vector<const Snapshot*> v;
    return v;
}

// A pin: "this generation is not dying, and you are counted in it".
inline bool pin(const Snapshot* s) {
    if (!s) return false;
    const int was = const_cast<std::atomic<int>&>(s->refs).fetch_add(1, std::memory_order_acq_rel);
    if (was >= 0) return true;
    const_cast<std::atomic<int>&>(s->refs).fetch_sub(1, std::memory_order_acq_rel);
    return false;
}

// The only way a generation dies: claim it out from under every reader at once.
inline bool claim(const Snapshot* s) {
    if (!s) return false;
    int expect = 0;
    return const_cast<std::atomic<int>&>(s->refs).compare_exchange_strong(
        expect, -1, std::memory_order_acq_rel, std::memory_order_relaxed);
}

inline void release(const Snapshot* s) {
    if (s) const_cast<std::atomic<int>&>(s->refs).fetch_sub(1, std::memory_order_acq_rel);
}

// The generation to read *now*, or null when the reload door is shut. The retry is not decoration: between reading
// the pointer and pinning it a writer may have swapped it, and backing off is what separates an answer from the
// table that is current from an answer from one that was current for a moment.
inline const Snapshot* acquire() {
    if (!generations_armed()) return nullptr;
    for (int tries = 0; tries < 64; ++tries) {
        const Snapshot* s = current_slot().load(std::memory_order_acquire);
        if (!s) return nullptr;
        if (!pin(s)) continue;
        if (current_slot().load(std::memory_order_acquire) == s) return s;
        release(s);
    }
    return nullptr;   // 64 swaps deep: answer from the table that answers today rather than spin forever
}

inline void destroy(const Snapshot* s) {
    if (!s) return;
    if (s->owns) delete const_cast<Ledger*>(s->led);
    delete s;
}

// Put a generation in front of the engine and hand back the one that stood there. One pointer store: a reader that
// already pinned the old one keeps reading it, and a reader that starts now reads the new one.
inline const Snapshot* publish(const Ledger* led, unsigned long long gen, bool owns) {
    Snapshot* made = new Snapshot();
    made->led = led;
    made->owns = owns;
    made->gen = gen;
    return current_slot().exchange(made, std::memory_order_acq_rel);
}

// Take a generation out of service. It dies here if nobody is inside it, and otherwise waits on the pending list
// for the reclaim pass -- the same shape the lease pool uses for a descriptor (src/l4_bank.hpp), for the same
// reason: the run that is reading is never the run that has to stop.
inline bool retire(const Snapshot* s) {
    if (!s) return true;
    // The snapshot reached us through a const pointer - the reads hold it that way on purpose - so marking it out of
    // service is the one place a writer reaches through that const, exactly like claim() and release() above.
    const_cast<std::atomic<bool>&>(s->retired).store(true, std::memory_order_release);
    if (claim(s)) {
        destroy(s);
        return true;
    }
    std::lock_guard<std::mutex> lk(reclaim_mu());
    pending_slot().push_back(s);
    return false;
}

// Sweep the retired generations whose count has come back, and say how many died: a reload reports what it reclaimed
// next to what it adopted, and a reference that never came back shows up as a number instead of as a slow leak.
inline int reclaim() {
    std::vector<const Snapshot*> ready;
    {
        std::lock_guard<std::mutex> lk(reclaim_mu());
        std::vector<const Snapshot*>& p = pending_slot();
        for (std::size_t k = 0; k < p.size();) {
            if (claim(p[k])) {
                ready.push_back(p[k]);
                p.erase(p.begin() + (long) k);
            } else {
                ++k;
            }
        }
    }
    for (std::size_t k = 0; k < ready.size(); ++k) destroy(ready[k]);
    return (int) ready.size();
}

// How many retired generations are still waiting. The watchdog reports this, so "a window outlived its generation"
// is a figure an operator can watch rather than a leak they have to guess at.
inline int pending() {
    std::lock_guard<std::mutex> lk(reclaim_mu());
    return (int) pending_slot().size();
}

// The read-side guard. `take(fallback)` pins the current generation when the reload door is open, and borrows the
// table the load boundary handed over when it is not -- which is the whole of Step 4a's contract with this section:
// the fallback pointer is what every run has always read, and off, this guard adds nothing to it.
struct Guard {
    const Snapshot* snap = nullptr;
    const Ledger* led = nullptr;
    Guard() = default;
    void take(const Ledger* fallback) {
        snap = acquire();
        led = snap ? snap->led : fallback;
    }
    ~Guard() { release(snap); }
    const Ledger* operator->() const { return led; }
    const Ledger* get() const { return led; }
    unsigned long long gen() const { return snap ? snap->gen : 0; }
    explicit operator bool() const { return led != nullptr; }
};

inline std::vector<std::string> Ledger::named_payloads() const {
    std::vector<std::string> out;
    if (!opened_) return out;
    for (std::size_t k = 0; k < cat_.size(); ++k) {
        const tier::Entry* en = cat_.at(k);
        if (!en) continue;
        for (std::size_t a = 0; a < en->manifest.assets.size(); ++a) {
            std::string path, err;
            if (!book::resolve_ref(en->manifest.assets[a].path_knob, path, err)) continue;
            out.push_back(path);
        }
    }
    std::sort(out.begin(), out.end());
    out.erase(std::unique(out.begin(), out.end()), out.end());
    return out;
}

}  // namespace l4cat
}  // namespace fnx
