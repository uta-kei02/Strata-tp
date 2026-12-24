//  Step 5a: read the ledgers again while the engine is serving, and put the new answer in front of the next window
//  (docs/step5_dynamic_catalog_staging_design.md 3).
//
//  Step 4a read a manifest once, at the engine's own load boundary, and said so. That is enough for a bank an operator
//  cut before the run, and it is the wall between the run and everything after it: a grown expert -- a row distilled
//  into a .bank128 while the engine answers tokens -- cannot join without a restart, and a restart is a conversation
//  thrown away. This header is the restart-free way in: the same Ledger, built the same way, in a generation the reads
//  swap over (src/l4_catalog.hpp), with the lease pool reconciled underneath them (src/l4_bank.hpp).
//
//  Three doors, and the order matters.
//
//    FNX_L4_CATALOG          the ledgers. Without it there is nothing to reload, and this answers "off" on one test.
//    FNX_L4_CATALOG_RELOAD   the reload door itself. Off -- the default -- nothing here is reached: no thread, no
//                            allocation, no line, and the seat table is the one the process booted with.
//    FNX_L4_CATALOG_RELOAD_ALLOW_LIST
//                            whether a reload may read a *different list* of ledgers than the one the process started
//                            with. Off (the default) FNX_L4_CATALOG stays the one way in for the life of the process
//                            -- the rule l4_catalog.hpp:knob() keeps -- and a request naming another list is refused
//                            with both lists quoted rather than narrowed to the old one.
//
//  Fail-closed, in the same shape as everything else here. A manifest that will not parse, a path that is not there,
//  a ledger that describes somebody else's model: the whole reload is refused, the generation in front of the engine
//  is not touched by one byte, and the reason is the ledger's own sentence with its path. An asset whose payload is
//  missing or whose size moved is refused *as an asset*, exactly as at boot -- its rows keep travelling on the model's
//  own file, and the line counts them, because a half-complete manifest is a normal thing to load and not a reason to
//  stop serving.
//
//  The order of the swap. The new generation is published first, and only then is the lease pool reconciled and the
//  memo reset. In between, a decision can land against the new table while the pool still looks like the old one; the
//  memo reset clears it, so the cost is one re-look at a row and never a wrong answer. The other order -- reconcile,
//  then publish -- would let a decision about the *old* table be memoized as an answer of the new generation, and
//  that is the one mistake a hot swap is allowed not to make.
//
//  Nothing here is a kernel, nothing pins a page, and nothing creates a CUDA stream: this is a table, a set of file
//  descriptors, and one thread that only ever exists while the reload door is open.
#pragma once

#include <cstdio>
#include <cstring>
#include <mutex>
#include <string>

#include "l4_bank.hpp"
#include "l4_catalog.hpp"

namespace fnx {
namespace l4reload {

namespace cat = fnx::l4cat;

// Everything the one line says, and everything a Gate C reads out of it. The figures are the new table's own counts
// plus what the swap did to the leases and the memo: a reader who wants to know "did the reload answer more rows than
// the table before, and what did it cost in descriptors" reads this line and nothing else.
struct Report {
    bool attempted = false;   // the door was open, so an attempt -- even a refused one -- gets a line
    bool ok = false;
    unsigned long long gen = 0, from_gen = 0;
    long long ms = 0;
    int ledgers = 0, assets = 0, rows_total = 0, rows_bank = 0, rows_present = 0, originals = 0;
    int prev_rows_bank = 0;
    int refused_ledgers = 0, refused_assets = 0, payload_missing = 0, payload_stale = 0;
    long long stats = 0;
    int carried = 0, opened = 0, retired = 0, closed = 0, deferred = 0, memo_reset = 0;
    int generations_freed = 0, generations_waiting = 0;
    std::string list, why;
};

// One line, always the same twelve-plus columns, so a runner can grep it and a human can read it. `reload` is the
// word; a refusal says ok=0 and ends with the ledger's own sentence rather than a code.
inline void say(const Report& r, const char* at) {
    if (!r.attempted) return;   // door shut: not one word, and that is the OFF contract
    std::fprintf(stderr,
                 "fnx: l4cat: %s: ok=%d gen %llu -> %llu in %lld ms: %d ledger(s) and %d asset(s) read, %d of %d "
                 "row(s) answer from a cut bank (%d at their recorded size), %d original(s) carry the rest; leases "
                 "carried %d, opened %d, retired %d, closed %d, deferred %d; memo reset %d row(s); generations "
                 "freed %d, still pinned %d; refused %d ledger(s), %d asset(s), %d payload missing, %d payload stale "
                 "(%lld stat); the table before answered %d row(s)%s%s\n",
                 at ? at : "reload", r.ok ? 1 : 0, r.from_gen, r.gen, r.ms, r.ledgers, r.assets, r.rows_bank,
                 r.rows_total, r.rows_present, r.originals, r.carried, r.opened, r.retired, r.closed, r.deferred,
                 r.memo_reset, r.generations_freed, r.generations_waiting, r.refused_ledgers, r.refused_assets,
                 r.payload_missing, r.payload_stale, r.stats, r.prev_rows_bank,
                 r.why.empty() ? "" : " -- ", r.why.c_str());
    std::fflush(stderr);
}

// One reload. `list` empty means "the ledgers this process started with", which is the only thing the default answers;
// anything else needs FNX_L4_CATALOG_RELOAD_ALLOW_LIST. Returns the report and says the line; the caller answers its
// own protocol with the same figures.
//
// Two doors can put a generation in front of the engine. Step 5a's is FNX_L4_CATALOG_RELOAD, asked by a control line;
// Step 5b's is a promotion, asked by the staging worker the moment a bank has landed and its ledger has been renamed
// (src/l4_stage.hpp). With neither -- every run that has ever booted -- this answers "not attempted" on one test: no
// line, no allocation, no thread, and the seat table stays the one the load boundary handed over.
//
// The lock is not a hot-path lock. Step 5a had exactly one caller (the control queue, which runs between windows), so
// publish() and adopt() never met; Step 5b adds a second one that runs whenever a copy finishes, and two reloads
// going at once would build two tables and reconcile the lease pool twice underneath them. Nothing but a reload or a
// promotion ever takes it, and a run with both doors shut never reaches it.
inline std::mutex& reload_mutex() {
    static std::mutex m;
    return m;
}

inline Report run(const char* list, const char* at = "reload") {
    Report r;
    r.list = (list && *list) ? list : cat::knob();
    const long long t0 = fnx::l4bank::detail::now_ms();

    if (!cat::generations_armed()) {
        r.why = "FNX_L4_CATALOG_RELOAD is off, so no table was re-read";
        r.ms = fnx::l4bank::detail::now_ms() - t0;
        return r;   // not attempted: nothing is printed, nothing moved, and the run is the run it was
    }
    r.attempted = true;
    std::lock_guard<std::mutex> one(reload_mutex());

    // What is standing in front of the engine right now, and what it answered. Read once, before anything moves --
    // and before the list check, because a refusal has to be able to say which generation it left standing.
    const cat::Snapshot* snap = cat::current_slot().load(std::memory_order_acquire);
    const cat::Ledger* prev = snap ? snap->led : fnx::l4bank::pointed_ledger();
    r.from_gen = snap ? snap->gen : 0;
    if (prev && prev->opened()) r.prev_rows_bank = prev->counts().rows_bank;

    if (!cat::allow_list_armed() && std::strcmp(r.list.c_str(), cat::knob()) != 0) {
        r.gen = r.from_gen;   // the generation in front of the engine is the one it booted with: unchanged
        r.why = "a reload may not change the list of ledgers while FNX_L4_CATALOG_RELOAD_ALLOW_LIST is off: asked "
                "for [" + r.list + "], this process started with [" + cat::knob() + "]";
        r.ms = fnx::l4bank::detail::now_ms() - t0;
        say(r, at);
        return r;
    }

    // Build the whole next table before the current one is touched. open_list() is the same call the load boundary
    // makes, so a manifest that joins mid-run is read by exactly the code that read it at boot -- no second dialect.
    cat::Ledger* made = new cat::Ledger();
    std::string err;
    if (!made->open_list(r.list.c_str(), NL, NEXP, "", err)) {
        delete made;
        r.gen = r.from_gen;   // not one byte moved, and the line says so
r.why = "the ledgers were not re-read: " + (err.empty() ? std::string("the list named nothing") : err);
        r.ms = fnx::l4bank::detail::now_ms() - t0;
        say(r, at);
        return r;
    }
    const cat::Counts& n = made->counts();
    r.ledgers = n.ledgers;
    r.assets = n.assets;
    r.rows_total = n.rows_total;
    r.rows_bank = n.rows_bank;
    r.rows_present = n.rows_present;
    r.originals = n.originals;
    r.refused_ledgers = n.ledgers_refused;
    r.refused_assets = n.assets_refused;
    r.payload_missing = n.payload_missing;
    r.payload_stale = n.payload_stale;
    r.stats = n.stats;

    // A ledger this reload cannot read at all is not a table to adopt. The generation in front of the engine stays
    // exactly as it was -- one byte -- and the operator reads the ledger's own sentence. Partial is allowed at asset
    // level, exactly as at boot: a bank that is not on the drive yet leaves its rows to the model's own file.
    if (n.ledgers_refused > 0) {
        r.gen = r.from_gen;   // not one byte moved, and the line says so
r.why = "refused " + std::to_string(n.ledgers_refused) + " ledger(s): " + made->why();
        delete made;
        r.ms = fnx::l4bank::detail::now_ms() - t0;
        say(r, at);
        return r;
    }
    if (!made->opened()) {
        r.gen = r.from_gen;   // not one byte moved, and the line says so
r.why = "the list named no ledger this engine could open";
        delete made;
        r.ms = fnx::l4bank::detail::now_ms() - t0;
        say(r, at);
        return r;
    }

    const unsigned long long gen = r.from_gen + 1;
    const cat::Snapshot* gone = cat::publish(made, gen, true);   // one pointer store: the reads turn over here
    r.gen = gen;

    l4bank::AdoptNote an;
    l4bank::adopt(made, gen, an);
    r.carried = an.carried;
    r.opened = an.opened;
    r.retired = an.retired;
    r.closed = an.closed;
    r.deferred = an.deferred;
    r.memo_reset = an.decided;

    // The unwinder. Started here rather than at boot so a run that never reloads -- every run that has ever booted --
    // never grows the thread, and hooked to the process exit so a descriptor is never left open behind it.
    l4bank::start_watchdog();

    // The generation that stood here is out of service: it dies when its last reader leaves, and a fill in flight
    // through one of its leases is exactly the reader that decides when that is.
    cat::retire(gone);
    const l4bank::Sweep w = l4bank::sweep();
    r.generations_freed = w.generations;
    r.generations_waiting = w.gen_waiting;

    r.ok = true;
    r.ms = fnx::l4bank::detail::now_ms() - t0;
    say(r, at);
    return r;
}

// The same figures in the shape the engine's control line answers with: key=value, so the front end never has to
// know the layout of a report. The words are the columns of the line above, and one helper builds both -- the shape
// tools/sfnx.cpp keeps for the tier's own lines, for the same reason.
inline std::string fields(const Report& r) {
    std::string out;
    auto add = [&](const char* k, long long v) { out += " " + std::string(k) + "=" + std::to_string(v); };
    add("gen", (long long) r.gen);
    add("from_gen", (long long) r.from_gen);
    add("took_ms", r.ms);
    add("ledgers", r.ledgers);
    add("assets", r.assets);
    add("rows_total", r.rows_total);
    add("rows_bank", r.rows_bank);
    add("rows_present", r.rows_present);
    add("prev_rows_bank", r.prev_rows_bank);
    add("carried", r.carried);
    add("opened", r.opened);
    add("retired", r.retired);
    add("closed", r.closed);
    add("deferred", r.deferred);   // named by the new table, still shut: opens on the first row that asks
    add("memo_reset", r.memo_reset);
    add("generations_freed", r.generations_freed);
    add("generations_waiting", r.generations_waiting);
    add("refused_ledgers", r.refused_ledgers);
    add("refused_assets", r.refused_assets);
    add("payload_missing", r.payload_missing);
    add("payload_stale", r.payload_stale);
    return out;
}

}  // namespace l4reload
}  // namespace fnx
