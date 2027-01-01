// Step 8z Phase O2 (online distillation, stage 2): L3 copy-on-write revised expert rows.
//
// What it is. One (card, layer, expert) row of the model, replaced by bytes somebody else produced -- a distilled
// expert, a rebaked expert, a visual fork's expert -- without ever touching the model's own GGUF or its .bank128.
// The original file stays byte for byte what it was; the engine answers this one expert from the revised bytes, and
// every tier that reads a row (the L3 cold pool through expert_fill::fill_row, the tier's arena through
// l2_banks.cu's file_geo, the prompt stage through prefill.cu:2135 and engine.cu:260) asks the same one function and
// therefore sees the same revised row. Reverting one expert, or all of them, hands the original back.
//
// Why the bytes have to be page-locked. A revised row is not only a tier row: cpu_host_gu / cpu_host_dn
// (src/model.hpp:241, published to ec.host_gu / host_dn and read by the first tier's promotion plan at
// src/moe.cuh:110-113) are the pair an expert is promoted to L1 from, and that pair has always been page-locked
// host memory -- a card DMA reads it, and a plain malloc block would put the promotion behind a pageable copy.
// So the table's storage is allocated through one allocator hook, page-locked in the engine (cudaHostAlloc, bound
// in src/engine.cu at boot) and the plain heap in a desk test. The engine never asks this header for CUDA.
//
// Why the budget is fixed and counted. Every byte here is page-locked, so it competes with the tables' mlock
// budget and with the cold pool for exactly the same frames the cgroup caps (56 GiB here). The ceiling is therefore
// an explicit knob, FNX_L3_COW_MIB, default 0 == off: off costs nothing, allocates nothing and changes not one
// branch of what every run has always done. On, the plan's headroom (src/tpopt/tp_opt.hpp's plan()) subtracts the
// part of the ceiling this table has not taken yet, so a pool cannot grow into RAM the overlay is going to lock.
//
// Why a revision must agree exactly. The seat, the strides and the quantization type are not this header's opinion:
// l2_banks.cu's arena row, l3_pool's rows and the kernels' per-type reads all assume the file's row. A revision that
// is one byte longer, or the same length cut with another type, is a plausible expert whose dot products are wrong
// -- the 2026-12-24 run measured exactly that class of bug (IQ4_XS bytes decoded as IQ4_NL, src/engine.cu:3590).
// So agree() below compares type ids and byte lengths against the facts the card itself published, and the payload
// must carry the checksum the manifest promised. Anything else is refused with the reason, and the table keeps
// standing exactly as it was.
//
// CPU only, and lock-free to read. look() answers from one atomic pointer per seat; writes (install, revert) happen
// only on a quiet boundary -- the same four conditions the tier's own seat moves require (src/l2_naturalize.hpp's
// Quiet / may_write, including lease_zero, so nothing moves while a 128 MiB bank is lent out to the growth loop).
#ifndef SPLIT_L3_COW_HPP
#define SPLIT_L3_COW_HPP

#include <atomic>
#include <cctype>
#include <fstream>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <memory>
#include <string>
#include <vector>

#include "bank128.hpp"        // crc64_xz: the same checksum the banks and the ledgers use, never a copy of it
#include "expert_fill.hpp"    // the row shape this table answers, and the handle fill_row() asks
#include "l2_naturalize.hpp"  // Quiet / may_write: the one definition of "the engine is standing still"
#include "../../tpopt/tp_opt.hpp"   // fnx::mem::note_cow_reserve: the host RAM plan this table bills itself to

namespace fnx {
namespace cow {

// ------------------------------------------------------------------ the knob
//
// FNX_L3_COW_MIB: the pinned ceiling of this table, in MiB. Absent or 0 is off. The parse is strict on purpose --
// an operator who writes `auto` here, or a typo, gets the ceiling they can see in `status` rather than a guess, and
// `bad` says so once in the log. The ceiling is a ceiling, not a reservation: nothing is pinned until a row lands.
inline constexpr long long kCowMibCeiling = 64LL * 1024;   // 64 GiB: no two-card tier's overlay is bigger than that

inline long long parse_mib(const char* v, bool* bad = nullptr) {
    if (bad) *bad = false;
    if (!v) return 0;
    while (*v == ' ' || *v == '\t') ++v;
    if (!*v) return 0;                 // an explicitly empty value is the switch being off
    long long n = 0;
    const char* p = v;
    for (; *p; ++p) {
        if (*p < '0' || *p > '9') break;
        const long long digit = *p - '0';
        if (n > (kCowMibCeiling - digit) / 10) { n = kCowMibCeiling; continue; }   // still scan: the tail must be digits
        n = n * 10 + digit;
    }
    if (p == v || (*p && *p != ' ' && *p != '\t')) {   // nothing parsed, or junk after the number
        if (bad) *bad = true;
        return 0;
    }
    return n > kCowMibCeiling ? kCowMibCeiling : n;
}

inline long long mib(bool* bad = nullptr) {
    static const long long cached = parse_mib(std::getenv("FNX_L3_COW_MIB"), nullptr);
    if (bad) parse_mib(std::getenv("FNX_L3_COW_MIB"), bad);
    return cached;
}

inline bool on() { return mib() > 0; }

// ------------------------------------------------------------------ the facts a revision has to agree with
//
// One (card, layer, expert) as the card itself describes it: the two halves of the row in bytes, the two tensors'
// quantization type ids (fnx::GgmlType -- compared, never interpreted, exactly like expert_fill's names), the seat
// the row lives in (dn_off / slot_bytes, so the down slice starts where the arena row expects it), and how many
// cards the tier has (a revision cut for one card of a two-card tier is half a row).
struct Facts {
    int card = -1, layer = -1;
    long long expert = -1;
    std::size_t gu_bytes = 0, dn_bytes = 0;
    std::uint32_t gu_type = 0, dn_type = 0;
    std::size_t dn_off = 0, slot_bytes = 0;
    int ncard = 0;
    unsigned long long gu_crc = 0, dn_crc = 0;    // 0 on the orig side: "no checksum was promised"
};

inline bool facts_sane(const Facts& f, std::string* why) {
    auto no = [&](const char* m) { if (why) *why = m; return false; };
    if (f.card < 0) return no("the revision names no card");
    if (f.ncard <= 0 || f.card >= f.ncard) return no("the revision's card is outside the tier");
    if (f.layer < 0) return no("the revision names no layer");
    if (f.expert < 0) return no("the revision names no expert");
    if (!f.gu_bytes || !f.dn_bytes) return no("one half of the revised row has no bytes");
    if (f.dn_off != f.gu_bytes) return no("the revised row's down half does not start where its gu half ends");
    if (f.slot_bytes != f.gu_bytes + f.dn_bytes) return no("the revised row is not the seat it was promised");
    return true;
}

// The revision and the original must be the same row of the same card of the same model: same geometry, same seat,
// same type ids. Anything else is a refusal -- the table does not trim, pad or reinterpret bytes.
inline bool agree(const Facts& rev, const Facts& orig, std::string* why) {
    auto no = [&](const char* m) { if (why) *why = m; return false; };
    if (!facts_sane(rev, why)) return false;
    if (!facts_sane(orig, why)) return false;
    if (rev.card != orig.card || rev.layer != orig.layer || rev.expert != orig.expert)
        return no("the revision is not the (card, layer, expert) it names");
    if (rev.ncard != orig.ncard) return no("the revision was cut for another tier's card count");
    if (rev.gu_bytes != orig.gu_bytes || rev.dn_bytes != orig.dn_bytes)
        return no("the revised row is not the byte length this card's seat holds");
    if (rev.dn_off != orig.dn_off || rev.slot_bytes != orig.slot_bytes)
        return no("the revised row does not fit the seat's own layout");
    if (rev.gu_type != orig.gu_type) return no("the revised gate|up half is not the original's quantization type");
    if (rev.dn_type != orig.dn_type) return no("the revised down half is not the original's quantization type");
    return true;
}

// ------------------------------------------------------------------ the manifest the packer writes
//
// One line per revised row, plus the blob the payloads live in. The text form is the contract between the packer
// (tools/l3_cow_pack.py over src/l3_cow_pack.hpp) and the engine, and it is parsed strictly: an unknown key, a
// missing field, a byte count that contradicts the blob, or a checksum that does not match the bytes refuses the
// whole install, never a row at a time.
inline constexpr const char* kManifestMagic = "# strata l3 cow manifest v1";

struct ManRow {
    // a revision is per card: the same expert of the same layer is the OTHER half of the row on the other
    // card, so a manifest that names no card cannot be applied without guessing which card it was cut for
    int card = -1;
    int layer = -1;
    long long expert = -1;
    std::uint32_t gu_type = 0, dn_type = 0;
    std::size_t gu_bytes = 0, dn_bytes = 0;
    unsigned long long gu_crc = 0, dn_crc = 0;
    std::size_t gu_off = 0, dn_off = 0;      // where its two halves sit inside the blob
};

// `key=value` in a fixed order; the order is not the contract, the keys are. A line the reader cannot fill
// completely is refused with the line number.
inline bool parse_manifest(const std::string& text, std::vector<ManRow>& out, std::string* why) {
    auto no = [&](const char* m) { if (why) *why = m; return false; };
    out.clear();
    bool saw_magic = false;
    std::size_t pos = 0, lineno = 0;
    while (pos <= text.size()) {
        const std::size_t nl = text.find('\n', pos);
        std::string line = text.substr(pos, nl == std::string::npos ? std::string::npos : nl - pos);
        ++lineno;
        pos = (nl == std::string::npos) ? text.size() + 1 : nl + 1;
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line.empty()) continue;
        if (line[0] == '#') {
            if (!saw_magic && line == kManifestMagic) saw_magic = true;
            continue;
        }
        if (!saw_magic) return no("the manifest has no version line of its own");
        ManRow r;
        bool have[9] = {false, false, false, false, false, false, false, false, false};
        std::size_t p = 0;
        while (p < line.size()) {
            while (p < line.size() && line[p] == ' ') ++p;
            const std::size_t sp = line.find(' ', p);
            const std::string tok = line.substr(p, sp == std::string::npos ? std::string::npos : sp - p);
            p = (sp == std::string::npos) ? line.size() : sp + 1;
            if (tok.empty()) continue;
            const std::size_t eq = tok.find('=');
            if (eq == std::string::npos) return no("a manifest line carries a word that is not key=value");
            const std::string k = tok.substr(0, eq), v = tok.substr(eq + 1);
            const char* vend = v.c_str();
            char* end = nullptr;
            const unsigned long long n = std::strtoull(vend, &end, 0);
            if (end == vend || *end) return no("a manifest value is not a number");
            if (k == "card") { r.card = (int) n; have[0] = true; }
            else if (k == "layer") { r.layer = (int) n; have[1] = true; }
            else if (k == "expert") { r.expert = (long long) n; have[2] = true; }
            else if (k == "gu_type") { r.gu_type = (std::uint32_t) n; have[3] = true; }
            else if (k == "dn_type") { r.dn_type = (std::uint32_t) n; have[4] = true; }
            else if (k == "gu_bytes") { r.gu_bytes = (std::size_t) n; have[5] = true; }
            else if (k == "dn_bytes") { r.dn_bytes = (std::size_t) n; have[6] = true; }
            else if (k == "gu_crc") { r.gu_crc = n; have[7] = true; }
            else if (k == "dn_crc") { r.dn_crc = n; have[8] = true; }
            else return no("the manifest carries a key this engine does not know");
        }
        for (int i = 0; i < 9; ++i)
            if (!have[i]) return no("a manifest line is missing a field");
        if (r.card < 0 || r.layer < 0 || r.expert < 0) return no("a manifest line names no row");
        if (!r.gu_bytes || !r.dn_bytes) return no("a manifest line has a row half of no bytes");
        out.push_back(r);
    }
    if (!saw_magic) return no("the manifest has no version line of its own");
    return true;
}

inline std::string manifest_text(const std::vector<ManRow>& rows) {
    std::string s = std::string(kManifestMagic) + "\n";
    s += "# card layer expert gu_type dn_type gu_bytes dn_bytes gu_crc dn_crc\n";
    for (const ManRow& r : rows) {
        char buf[256];
        std::snprintf(buf, sizeof(buf),
                      "card=%d layer=%d expert=%lld gu_type=%u dn_type=%u gu_bytes=%zu dn_bytes=%zu"
                      " gu_crc=%llu dn_crc=%llu\n",
                      r.card, r.layer, r.expert, r.gu_type, r.dn_type, r.gu_bytes, r.dn_bytes, r.gu_crc, r.dn_crc);
        s += buf;
    }
    return s;
}

// ------------------------------------------------------------------ the storage, through one hook
//
// The engine binds cudaHostAlloc (portable, like every page-locked block the loader takes); a desk test binds the
// plain heap so ASan and a leak count can see every byte. Null -- the default -- means nobody has bound a storage,
// so an install is refused rather than quietly pinning somebody's frames.
struct Alloc {
    void* (*alloc)(void* ctx, std::size_t n) = nullptr;
    void (*free)(void* ctx, void* p) = nullptr;
    void* ctx = nullptr;
    const char* kind = "";      // for the log: "page-locked" or "heap"
};

inline Alloc& alloc_slot() {
    static Alloc a;
    return a;
}
inline void set_alloc(const Alloc& a) { alloc_slot() = a; }
inline const Alloc& alloc() { return alloc_slot(); }

// ------------------------------------------------------------------ what a seat's host pair pointed at before
//
// A revision is not only tier bytes: cpu_host_gu / cpu_host_dn (src/model.hpp:241) is the pair the first tier
// promotes an expert out of, and to hand that pair back on a revert somebody has to remember what it was. The engine
// owns those arrays, so it binds this hook and the table asks it the one question it cannot answer alone -- what does
// this seat's pair point at right now -- rather than owning a copy of the model's pointer tables. Bound once at boot,
// next to set_alloc(); unbound (a desk run, or a run with the overlay off) simply means the row remembers nothing,
// and a revert of such a row says "the pair is this row's own" instead of lying about an original.
struct Prev {
    bool (*get)(void* ctx, int card, int layer, long long expert, const void*& gu, const void*& dn) = nullptr;
    void* ctx = nullptr;
};

inline Prev& prev_slot() {
    static Prev p;
    return p;
}
inline void set_prev(const Prev& p) { prev_slot() = p; }

// The host RAM plan's standing order: tell it how much of this table's ceiling is still unclaimed. Declared here
// because publish() and the reverts below call it, and defined next to unclaimed_gib() at the foot of this header.
// An off overlay reports 0.0 and the planner's arithmetic is untouched.
inline void note_plan();

// ------------------------------------------------------------------ the table
//
// The rows that are standing, in the order the seats are indexed: entry(card, layer, expert). A seat holds a
// pointer to an immutable record, published with a release store and read with an acquire load, so the prompt
// path's reader never takes a lock and never sees half a row.
struct Row {
    Facts f;
    const std::uint8_t* gu = nullptr, *dn = nullptr;
    unsigned long long gen = 0;
    // what cpu_host_gu / cpu_host_dn pointed at before this revision, so a revert hands the original back exactly
    const char* was_gu = nullptr, *was_dn = nullptr;
    bool holds_host_pair = false;
};

struct Stats {
    long long rows = 0;             // revised seats standing now
    long long installs = 0, reverts = 0, refused = 0;
    long long gen = 0;              // the table's own generation: every accepted write bumps it once
    std::size_t bytes = 0;          // payload bytes pinned now
    std::size_t ceiling_bytes = 0;
    std::string kind;               // the allocator's word
};

class Table {
public:
    // How the seats are laid out. Called once at boot by whoever owns the model (the engine, or a desk test), so
    // the table never has to know NL / NCARD / NEXP by itself and a test can size it small.
    void configure(int n_layers, int n_cards, long long n_experts) {
        std::lock_guard<std::mutex> lk(mu_);
        nl_ = n_layers > 0 ? n_layers : 0;
        nc_ = n_cards > 0 ? n_cards : 0;
        ne_ = n_experts > 0 ? n_experts : 0;
        // an array rather than a vector: a pointer atomic cannot be moved, so a container that reallocates could
        // not grow one -- and this one is sized exactly once, at boot, which is a moment nobody is reading yet
        nseats_ = (std::size_t) nl_ * (std::size_t) nc_ * (std::size_t) ne_;
        seats_.reset(new std::atomic<const Row*>[nseats_]);
        for (std::size_t i = 0; i < nseats_; ++i) seats_[i].store(nullptr, std::memory_order_relaxed);
    }

    bool configured() const { return nl_ > 0 && nc_ > 0 && ne_ > 0; }
    int n_layers() const { return nl_; }
    int n_cards() const { return nc_; }
    long long n_experts() const { return ne_; }

    std::size_t ceiling_bytes() const { return (std::size_t) mib() * (1024ull * 1024ull); }

    // The bytes standing now. Read by plan() for the headroom, and by `status`.
    std::size_t used_bytes() const {
        std::lock_guard<std::mutex> lk(mu_);
        return used_;
    }

    long long used_mib() const { return (long long) (used_bytes() / (1024ull * 1024ull)); }

    // The lock-free read every tier asks. Null -- the default everywhere -- means "answer from the file", which is
    // exactly what every run that never heard of this header does.
    const Row* look(int card, int layer, long long expert) const {
        if (!configured() || card < 0 || layer < 0 || expert < 0) return nullptr;
        const std::size_t i = index(card, layer, expert);
        if (!seats_ || i >= nseats_) return nullptr;
        return seats_[i].load(std::memory_order_acquire);
    }

    // One revised row, staged: every rule checked, the bytes copied into fresh storage, and not one seat moved.
    // On a refusal `why` names the rule and nothing was taken. On success the caller owns `row` and must either
    // publish it (publish()) or hand the bytes back (drop_staged()) -- which is what lets a whole manifest be
    // applied as ONE change: stage every row first, publish the batch only when the last one passed.
    //
    // The bytes come from anywhere the caller owns (the blob, the model's mapping, a buffer): install copies, so a
    // revised row never depends on a mapping outliving it. `q` is the boundary the caller believes it is standing on;
    // may_write() decides, exactly as it does for the tier's own seat moves -- a bank still lent out is a seat whose
    // bytes somebody else may be reading.
    bool stage(const Facts& rev, const Facts& orig, const void* gu_src, const void* dn_src, const nat::Quiet& q,
               Row*& row, std::string& why) {
        row = nullptr;
        std::string miss;
        if (!nat::may_write(q, &miss)) { refuse(why, ("not a quiet boundary: " + miss).c_str()); return false; }
        if (!configured()) { refuse(why, "the table was never told how the seats are laid out"); return false; }
        if (!on()) { refuse(why, "FNX_L3_COW_MIB is 0: this run pins no revised rows"); return false; }
        std::string ag;
        if (!agree(rev, orig, &ag)) { refuse(why, ag.c_str()); return false; }
        if (!rev.gu_crc || !rev.dn_crc) { refuse(why, "the revision promised no checksum"); return false; }
        if (!gu_src || !dn_src) { refuse(why, "the revision carries no bytes"); return false; }
        const unsigned long long got_gu = bank128::crc64_xz(gu_src, rev.gu_bytes);
        if (got_gu != rev.gu_crc) { refuse(why, "the revised gate|up bytes are not the checksum the manifest gave"); return false; }
        const unsigned long long got_dn = bank128::crc64_xz(dn_src, rev.dn_bytes);
        if (got_dn != rev.dn_crc) { refuse(why, "the revised down bytes are not the checksum the manifest gave"); return false; }
        const std::size_t i = index(rev.card, rev.layer, rev.expert);
        if (!seats_ || i >= nseats_) { refuse(why, "the seat this row names is outside the layout"); return false; }
        const Alloc& a = alloc_slot();
        if (!a.alloc || !a.free) { refuse(why, "nothing has bound a storage for revised rows"); return false; }
        const std::size_t need = rev.gu_bytes + rev.dn_bytes;
        std::lock_guard<std::mutex> lk(mu_);
        const std::size_t cap = ceiling_bytes();
        if (cap == 0) { refuse(why, "FNX_L3_COW_MIB is 0: this run pins no revised rows"); return false; }
        // Revising a seat that already holds a revision costs no NEW room: the frames the incumbent held come back in
        // the same breath, on a boundary that is precisely the moment nobody is reading them. A ceiling that refused
        // its own replacement could never be re-baked -- and the row it would displace is already being counted.
        const Row* incumbent = seats_[i].load(std::memory_order_acquire);
        const std::size_t held = incumbent ? incumbent->f.gu_bytes + incumbent->f.dn_bytes : 0;
        if (used_ + need > cap + held) {
            char buf[192];
            std::snprintf(buf, sizeof(buf),
                          "the ceiling is %llu MiB and this row's %llu MiB would not fit beside the %llu MiB already"
                          " standing",
                          (unsigned long long) (cap / (1024ull * 1024ull)), (unsigned long long) (need / (1024ull * 1024ull)),
                          (unsigned long long) (used_ / (1024ull * 1024ull)));
            refuse(why, buf);
            return false;
        }
        void* block = a.alloc(a.ctx, need);
        if (!block) { refuse(why, "the page-locked allocation itself failed"); return false; }
        std::memcpy(block, gu_src, rev.gu_bytes);
        std::memcpy((char*) block + rev.gu_bytes, dn_src, rev.dn_bytes);
        Row* r = new Row();
        r->f = rev;
        r->gu = (const std::uint8_t*) block;
        r->dn = (const std::uint8_t*) block + rev.gu_bytes;
        row = r;
        why.clear();
        return true;
    }

    // The bytes one staged row took, given back with nothing published. Called for a batch that was refused before it
    // moved, and for nothing else: a published row's bytes belong to its seat until a revert frees them.
    void drop_staged(Row* row) {
        if (!row) return;
        const Alloc& a = alloc_slot();
        if (a.free && row->gu) a.free(a.ctx, (void*) row->gu);
        delete row;
    }

    // Publish a batch of staged rows: either every seat named by the batch moves, or none does. The ceiling is asked
    // again here, because a stage() that passed a moment ago can meet a table that filled up in the meantime, and a
    // batch that no longer fits is refused whole. Replacing a revision frees the bytes it held right away: this runs
    // only on a quiet boundary, and a quiet boundary is precisely the moment nobody is reading them. What the replaced
    // row used to point cpu_host_gu / cpu_host_dn at travels onto the new row, so a revert of a chain of revisions
    // still hands the ORIGINAL pair back rather than the previous revision's.
    bool publish(std::vector<Row*>& rows, std::string& why) {
        std::lock_guard<std::mutex> lk(mu_);
        if (rows.empty()) { why.clear(); return true; }
        // every seat looked up before the first exchange, so an answer of "outside the layout" cannot leave half a
        // batch standing
        std::vector<std::size_t> at(rows.size(), (std::size_t) -1);
        for (std::size_t k = 0; k < rows.size(); ++k) {
            const std::size_t i = index(rows[k]->f.card, rows[k]->f.layer, rows[k]->f.expert);
            if (!seats_ || i >= nseats_) { refuse(why, "the seat this row names is outside the layout"); return false; }
            at[k] = i;
        }
        // the same accounting as stage(), asked of the batch: what the seats standing on those indices hold comes back
        // as the batch lands, so a re-bake of a row that is already revised does not need room it cannot show
        const std::size_t cap = ceiling_bytes();
        if (cap == 0) { refuse(why, "FNX_L3_COW_MIB is 0: this run pins no revised rows"); return false; }
        std::size_t need = 0, freed = 0;
        for (std::size_t k = 0; k < rows.size(); ++k) {
            need += rows[k]->f.gu_bytes + rows[k]->f.dn_bytes;
            const Row* old = seats_[at[k]].load(std::memory_order_acquire);
            if (old) freed += old->f.gu_bytes + old->f.dn_bytes;
        }
        if (used_ + need > cap + freed) { refuse(why, "the ceiling filled between staging and publishing"); return false; }
        for (std::size_t k = 0; k < rows.size(); ++k) {
            Row* r = rows[k];
            r->gen = ++gen_;
            // the first time a seat moves, remember the pair it is covering. Asked here rather than at stage()
            // because a staged row is not owed a seat yet, and only a published one changes what a revert owes.
            if (!r->was_gu && !r->was_dn) remember_host_pair(*r);
            const Row* old = seats_[at[k]].exchange(r, std::memory_order_acq_rel);
            if (old) {
                alloc_slot().free(alloc_slot().ctx, (void*) old->gu);
                // the bytes the incumbent held are the new row's to have: adding this row's without taking those away
                // is how a re-bake appeared to fill the ceiling twice over
                used_ -= old->f.gu_bytes + old->f.dn_bytes;
                --rows_;
                if (!r->was_gu) r->was_gu = old->was_gu;
                if (!r->was_dn) r->was_dn = old->was_dn;
                if (old->holds_host_pair) r->holds_host_pair = true;
                // the incumbent's OWN record goes with its frames. A re-bake gave back the pinned bytes but left the
                // 128-byte Row standing, so a seat re-baked n times leaked n records: the same quiet boundary that
                // makes freeing them safe (nobody is reading) is what makes deleting them safe, exactly as revert()
                // and revert_all() already delete the row they take down.
                delete old;
            }
            used_ += r->f.gu_bytes + r->f.dn_bytes;
            ++rows_;
            ++installs_;
        }
        why.clear();
        note_plan_locked();   // the room the plan bills this overlay is smaller now that these frames are locked
        return true;
    }

    // One revised row, all by itself: stage it and publish it. Kept because it is the shape a caller that has exactly
    // one row to register wants, and because the desk test grades a single seat with it.
    bool install(const Facts& rev, const Facts& orig, const void* gu_src, const void* dn_src, const nat::Quiet& q,
                 std::string& why) {
        Row* row = nullptr;
        if (!stage(rev, orig, gu_src, dn_src, q, row, why)) return false;
        std::vector<Row*> one(1, row);
        if (!publish(one, why)) { drop_staged(row); return false; }
        return true;
    }

    // Take one row's revision away. The caller (src/model.cpp's refresh, under the same quiet boundary) hands back
    // the pair it publishes; `out` keeps what to restore. False, and nothing moves, when no revision stands here.
    bool revert(int card, int layer, long long expert, const nat::Quiet& q, Row& out, std::string& why) {
        std::string miss;
        if (!nat::may_write(q, &miss)) { refuse(why, ("not a quiet boundary: " + miss).c_str()); return false; }
        const std::size_t i = index(card, layer, expert);
        std::lock_guard<std::mutex> lk(mu_);
        if (!seats_ || i >= nseats_) { refuse(why, "the seat this row names is outside the layout"); return false; }
        const Row* cur = seats_[i].load(std::memory_order_acquire);
        if (!cur) { refuse(why, "no revision stands on that seat"); return false; }
        seats_[i].store(nullptr, std::memory_order_release);
        out = *cur;
        alloc_slot().free(alloc_slot().ctx, (void*) cur->gu);
        delete cur;
        used_ -= out.f.gu_bytes + out.f.dn_bytes;
        --rows_;
        ++reverts_;
        ++gen_;
        why.clear();
        note_plan_locked();   // those frames are the pool's again
        return true;
    }

    // Every revision at once, for the same price as one: the caller collects them to restore each published pair.
    bool revert_all(const nat::Quiet& q, std::vector<Row>& out, std::string& why) {
        std::string miss;
        if (!nat::may_write(q, &miss)) { refuse(why, ("not a quiet boundary: " + miss).c_str()); return false; }
        std::lock_guard<std::mutex> lk(mu_);
        out.clear();
        for (std::size_t i = 0; seats_ && i < nseats_; ++i) {
            const Row* cur = seats_[i].load(std::memory_order_acquire);
            if (!cur) continue;
            seats_[i].store(nullptr, std::memory_order_release);
            out.push_back(*cur);
            alloc_slot().free(alloc_slot().ctx, (void*) cur->gu);
            const std::size_t freed = cur->f.gu_bytes + cur->f.dn_bytes;
            delete cur;
            used_ -= freed;
            --rows_;
            ++reverts_;
        }
        // a revert_all that found nothing is a refusal, not a silent success: the operator asked for the original
        // weights back, and the honest answer is that no revision was standing anywhere
        if (out.empty()) { refuse(why, "no revision stands anywhere in the table"); return false; }
        ++gen_;
        why.clear();
        note_plan_locked();
        return true;
    }

    // The row a seat holds for a reader that cannot take the lock -- the same acquire load as look().
    Stats stats() const {
        std::lock_guard<std::mutex> lk(mu_);
        Stats s;
        s.rows = rows_;
        s.installs = installs_;
        s.reverts = reverts_;
        s.refused = refused_;
        s.gen = gen_;
        s.bytes = used_;
        s.ceiling_bytes = ceiling_bytes();
        s.kind = alloc_slot().kind ? alloc_slot().kind : "";
        return s;
    }

    long long refused_count() const { return refused_; }

    // The room this overlay still owes itself: its ceiling minus the rows standing on it. The planner's number
    // (`note_plan()` below), the one `status` prints, and the one a desk test checks -- one arithmetic, three asks.
    double headroom_gib() const { return headroom_for((double) used_bytes() / (1024.0 * 1024.0 * 1024.0)); }

private:
    // The GiB arithmetic, given the bytes already standing. The CALLER supplies them, because publish() and the two
    // reverts hold mu_ already -- asking table().used_bytes() for the same lock a second time is a deadlock, not a
    // number, which is exactly what a desk run caught on its first install.
    static double headroom_for(double used_gib) {
        const long long ceil_mib = mib();
        if (ceil_mib <= 0) return 0.0;
        const double h = (double) ceil_mib / 1024.0 - used_gib;
        return h > 0.0 ? h : 0.0;
    }
    // The same note note_plan() gives the planner, read from `used_` because the caller holds mu_.
    void note_plan_locked() const { fnx::mem::note_cow_reserve(headroom_for((double) used_ / (1024.0 * 1024.0 * 1024.0))); }
    std::size_t index(int card, int layer, long long expert) const {
        if (card < 0 || layer < 0 || expert < 0 || !configured()) return (std::size_t) -1;
        if (card >= nc_ || layer >= nl_ || expert >= ne_) return (std::size_t) -1;
        return ((std::size_t) layer * (std::size_t) nc_ + (std::size_t) card) * (std::size_t) ne_ + (std::size_t) expert;
    }
    // What cpu_host_gu / cpu_host_dn point at for this seat, if anybody bound the hook. Answered once, the first time
    // a seat moves: a later revision of the same seat keeps the ORIGINAL pair (publish() below), which is the one a
    // revert owes back. No hook -- every run but an engine's -- and the row remembers nothing it could hand back.
    static void remember_host_pair(Row& r) {
        const Prev& p = prev_slot();
        if (!p.get) return;
        const void* gu = nullptr;
        const void* dn = nullptr;
        // An answer of "no pair yet" is an answer: a zero boot has no page-locked original to cover, and its revert
        // owes null back rather than a pointer nobody had. Only a hook that cannot answer at all leaves the row
        // holding nothing, which is what tells the engine not to move the pair.
        if (!p.get(p.ctx, r.f.card, r.f.layer, r.f.expert, gu, dn)) return;
        r.was_gu = (const char*) gu;
        r.was_dn = (const char*) dn;
        r.holds_host_pair = true;
    }
    void refuse(std::string& why, const char* m) const {
        why = m;
        ++refused_;
    }
    void refuse_locked(std::string& why, const char* m) const { ++refused_; why = m; }

    mutable std::mutex mu_;
    std::unique_ptr<std::atomic<const Row*>[]> seats_;   // nseats_ of them, all null until a revision lands
    std::size_t nseats_ = 0;
    int nl_ = 0, nc_ = 0;
    long long ne_ = 0;
    std::size_t used_ = 0;
    mutable long long rows_ = 0, installs_ = 0, reverts_ = 0, refused_ = 0;
    long long gen_ = 0;
};

inline Table& table() {
    static Table t;
    return t;
}

// ------------------------------------------------------------------ what the card itself published
//
// The table cannot read a model. The ORIGINAL side of every comparison -- this card's gate|up and down byte lengths,
// its seat's layout, and the two quantization type ids -- is answered by whoever loaded the layer, once, through a
// plain function pointer: the engine from the GGUF tensor table and the strides its cards were sized from
// (src/engine.cu), a desk test from its own fixture. Null, the default, means nobody can answer, and then an install
// is refused rather than trusting a manifest about a row nobody measured -- the 2026-12-24 IQ4_XS-read-as-IQ4_NL
// damage (src/engine.cu:3590) is exactly what a manifest that nobody checked against the file can do.
struct Orig {
    bool (*of)(void* ctx, int card, int layer, long long expert, Facts& out, std::string& why) = nullptr;
    void* ctx = nullptr;
};

inline Orig& orig_slot() {
    static Orig o;
    return o;
}
inline void set_orig(const Orig& o) { orig_slot() = o; }

inline bool orig_facts(int card, int layer, long long expert, Facts& out, std::string& why) {
    const Orig& o = orig_slot();
    if (!o.of) { why = "nobody has bound where this run reads a card's own expert row"; return false; }
    return o.of(o.ctx, card, layer, expert, out, why);
}

// ------------------------------------------------------------------ one manifest, applied as one change
//
// A manifest names rows; the blob holds their two halves, one after another in manifest order (that is the shape
// tools/l3_cow_pack.py writes, and the offsets below are computed from it rather than trusted). Every row is checked
// against the card's own facts and its own checksum, and every block is taken, BEFORE a single seat moves: the first
// refusal leaves the table exactly as it was, which is what makes it safe to hand a manifest written on another
// machine -- by another model's distillation -- to an engine that is answering tokens.
//
// On success `published` holds every row as the table now has it, in manifest order, so the caller can move the pair
// each seat used to point at (cpu_host_gu / cpu_host_dn, src/model.hpp:241) and still be able to hand the original
// back. The manifest's own type and length claims are not believed: `rev` starts from the card's facts and takes only
// the checksums, so a manifest that disagrees about a row's shape is a refusal by agree() and not a reinterpretation.
inline void unstage(std::vector<Row*>& staged) {
    for (std::size_t k = 0; k < staged.size(); ++k) table().drop_staged(staged[k]);
    staged.clear();
}

inline bool apply_manifest(const std::vector<ManRow>& rows, const std::uint8_t* blob, std::size_t blob_bytes,
                           const nat::Quiet& q, std::vector<Row>& published, std::string& why) {
    published.clear();
    if (rows.empty()) { why = "the manifest names no row"; return false; }
    if (!blob || !blob_bytes) { why = "the manifest came with no bytes"; return false; }
    std::vector<Row*> staged;
    std::size_t off = 0;
    // one seat, one row: the same (card, layer, expert) named twice in ONE manifest is not "the later row wins", it
    // is a producer that has lost track of its own blob -- and a batch that names one seat twice has no honest
    // ceiling arithmetic
    std::vector<ManRow> seen;
    for (std::size_t k = 0; k < rows.size(); ++k) {
        const ManRow& m = rows[k];
        std::string err;
        for (std::size_t s = 0; s < seen.size(); ++s) {
            if (seen[s].card == m.card && seen[s].layer == m.layer && seen[s].expert == m.expert) {
                unstage(staged);
                why = "card " + std::to_string(m.card) + " layer " + std::to_string(m.layer) + ", expert " +
                      std::to_string(m.expert) + ": the manifest names this seat twice";
                return false;
            }
        }
        seen.push_back(m);
        Facts orig;
        if (!orig_facts(m.card, m.layer, m.expert, orig, err)) {
            unstage(staged);
            why = "card " + std::to_string(m.card) + " layer " + std::to_string(m.layer) + ", expert " +
                  std::to_string(m.expert) + ": " + (err.empty() ? "the card cannot describe this row" : err);
            return false;
        }
        // The manifest's claims are checked against the card rather than believed. A producer that measured another
        // model, another quantization type or another row length is refused here -- not quietly re-cut to this
        // card's size, and not read past the bytes it actually brought. This is the rule that turns the
        // 2026-12-24 IQ4_XS-read-as-IQ4_NL damage (src/engine.cu:3590) into one refusal with a reason in it.
        std::string claim;
        if (m.gu_type != orig.gu_type || m.dn_type != orig.dn_type) {
            unstage(staged);
            claim = "names a quantization type this card's row does not have: gate|up type " +
                    std::to_string(m.gu_type) + " and down type " + std::to_string(m.dn_type) +
                    " where this card's row is " + std::to_string(orig.gu_type) + " and " + std::to_string(orig.dn_type);
            why = "card " + std::to_string(m.card) + " layer " + std::to_string(m.layer) + ", expert " +
                  std::to_string(m.expert) + ": " + claim;
            return false;
        }
        if (m.gu_bytes != orig.gu_bytes || m.dn_bytes != orig.dn_bytes) {
            unstage(staged);
            why = "card " + std::to_string(m.card) + " layer " + std::to_string(m.layer) + ", expert " +
                  std::to_string(m.expert) + ": brings " + std::to_string(m.gu_bytes) + " + " + std::to_string(m.dn_bytes) +
                  " bytes where this card's seat holds " + std::to_string(orig.gu_bytes) + " + " + std::to_string(orig.dn_bytes);
            return false;
        }
        Facts rev = orig;
        rev.gu_crc = m.gu_crc;
        rev.dn_crc = m.dn_crc;
        if (m.gu_bytes > blob_bytes - off || m.dn_bytes > blob_bytes - off - m.gu_bytes) {
            unstage(staged);
            why = "the manifest's row " + std::to_string(k) + " runs past the bytes it came with";
            return false;
        }
        Row* row = nullptr;
        if (!table().stage(rev, orig, blob + off, blob + off + m.gu_bytes, q, row, err)) {
            unstage(staged);
            why = "card " + std::to_string(m.card) + " layer " + std::to_string(m.layer) + ", expert " +
                  std::to_string(m.expert) + ": " + (err.empty() ? "the revision was refused" : err);
            return false;
        }
        staged.push_back(row);
        off += m.gu_bytes + m.dn_bytes;
    }
    if (off != blob_bytes) {
        unstage(staged);
        why = "the blob is " + std::to_string(blob_bytes) + " bytes and the manifest fills " + std::to_string(off);
        return false;
    }
    if (!table().publish(staged, why)) {
        unstage(staged);
        return false;
    }
    for (std::size_t k = 0; k < staged.size(); ++k) published.push_back(*staged[k]);
    return true;
}

// Read a manifest and its blob off disk and apply them. Both files are read whole before a row is staged, and a file
// that cannot be read is one refusal with the path in it -- there is no such thing as half a manifest here.
inline bool load_and_apply(const std::string& manifest_path, const std::string& blob_path, const nat::Quiet& q,
                           std::vector<Row>& published, std::string& why) {
    published.clear();
    std::ifstream mf(manifest_path.c_str(), std::ios::binary | std::ios::ate);
    if (!mf) { why = "the manifest at " + manifest_path + " cannot be read"; return false; }
    const std::streamsize manifest_bytes = mf.tellg();
    if (manifest_bytes <= 0) { why = "the manifest at " + manifest_path + " is empty"; return false; }
    std::string text((std::size_t) manifest_bytes, '\0');
    mf.seekg(0, std::ios::beg);
    mf.read(&text[0], manifest_bytes);
    if (mf.gcount() != manifest_bytes) { why = "the manifest at " + manifest_path + " is short of its own length"; return false; }
    std::vector<ManRow> rows;
    if (!parse_manifest(text, rows, &why)) {
        why += " (" + manifest_path + ")";
        return false;
    }
    std::ifstream bf(blob_path.c_str(), std::ios::binary | std::ios::ate);
    if (!bf) { why = "the bytes named by " + manifest_path + " at " + blob_path + " cannot be read"; return false; }
    const std::streamsize bytes = bf.tellg();
    if (bytes <= 0) { why = "the bytes at " + blob_path + " are empty"; return false; }
    std::vector<std::uint8_t> blob((std::size_t) bytes);
    bf.seekg(0, std::ios::beg);
    bf.read((char*) blob.data(), bytes);
    if (bf.gcount() != bytes) { why = "the bytes at " + blob_path + " are short of their own length"; return false; }
    return apply_manifest(rows, blob.data(), blob.size(), q, published, why);
}

// ------------------------------------------------------------------ the handle fill_row() asks
//
// One process-wide handle, because the row's identity needs (card, layer) and both travel in the RowGeo next to it
// (src/expert_fill.hpp's cow / cow_card / cow_layer). Filling them costs three stores at the place the geometry is
// built, and off -- the default -- bind() does not touch the geometry at all.
inline bool cow_look(const void* handle, long long card_layer_key, long long e, expert_fill::CowRow& out) {
    (void) handle;
    const int card = (int) (card_layer_key >> 32);
    const int layer = (int) (card_layer_key & 0x7fffffff);
    const Row* r = table().look(card, layer, e);
    if (!r) return false;
    out.gu = r->gu;
    out.dn = r->dn;
    out.gs = r->f.gu_bytes;
    out.ds = r->f.dn_bytes;
    out.gen = r->gen;
    return true;
}

inline const expert_fill::Cow& cow_handle() {
    static const expert_fill::Cow c{nullptr, &cow_look};
    return c;
}

// Put the overlay in front of one (card, layer)'s geometry. Returns false, and leaves the geometry exactly as it
// was, when the switch is off -- which is the case for every run that has ever booted.
inline bool bind(expert_fill::RowGeo& fg, int card, int layer) {
    if (!on()) return false;
    fg.cow = &cow_handle();
    fg.cow_key = (long long) ((unsigned long long) (unsigned) card << 32) | (unsigned) (layer & 0x7fffffff);
    return true;
}

// ------------------------------------------------------------------ the plan's account
//
// The part of the ceiling this table has not pinned yet, in GiB. plan() subtracts it from the room the tables'
// mlock budget and the cold pool may take: the bytes that ARE standing are already inside this process's own
// VmLck, which self_nonreclaimable_bytes() measures, so charging the whole ceiling on top of that would bill the
// same frame twice -- and charging nothing would let the pool grow into RAM the overlay locks an hour later.
inline double unclaimed_gib() {
    return table().headroom_gib();
}

// The plan's number, kept fresh. Rows that landed are inside this process's VmLck already, so the plan is billed the
// HEADROOM only -- the ceiling minus what is standing -- and the total it holds back is exactly the ceiling whichever
// way the table fills. Called at boot (before the plan is made, when nothing stands); the writes call the locked
// sibling inside the table, so `fnx: plan:` and `status` can never drift apart and never ask for mu_ twice.
inline void note_plan() { fnx::mem::note_cow_reserve(table().headroom_gib()); }

// The boot's note, taken before main() has anything to ask with. A ceiling is a promise made at boot, and
// fnx::mem::boot_plan() memoizes itself on the FIRST ask -- Model::load takes that ask (src/model.cpp:2401) seconds
// before the Engine ctor arms this table (src/engine.cu:1481), so a note that arrives with the arming is a number
// nobody reads and the cold pools keep room the overlay meant to hold back. Static init is the only moment that
// precedes every ask. It is safe to run before anything else in this header: table() / alloc() / mib() and the plan's
// own slot are all function-local statics, so each initialises on its first use rather than by order, and the note
// is idempotent -- every TU that includes this header writes the same ceiling, and an install or a revert rewrites
// it through the table's locked sibling the moment a byte moves. With FNX_L3_COW_MIB unset this notes 0.0, which is
// what every plan until this phase was billed.
namespace {
struct CowBootNote {
    CowBootNote() { note_plan(); }
} cow_boot_note;
}  // namespace

}  // namespace cow
}  // namespace fnx

#endif  // SPLIT_L3_COW_HPP
