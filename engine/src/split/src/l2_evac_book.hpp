// FNX_L2_BOOK: one line per evacuated expert row - where its bytes can be answered from once the bank is unmapped.
//
// A demote already knows every answer the restore will need, and then forgets it. A row leaves the arena with either
// the card's own page-locked original (a row the card paid to hold in host RAM), or the pageable block this lease
// malloced for it (l2_banks.cu:1670-1671), or nothing at all: the clean lane, where the model's own GGUF is the only
// answer (l2_banks.cu:944-949). A promote or a refill afterwards walks the parked list and finds that out again by
// trying, so a restore that could have been one host -> card burst pays a strided cold read for rows RAM holds.
//
// This header writes it down while the demote still knows: row -> home, with the host address, the byte span, and the
// generation of the lease that wrote it. Home is the whole contract (design 2.5): L3Chunk, ParkBlock, GgufSpan. One
// lookup is what lets a restore pre-touch exactly the rows the file owes - expert_fill::touch_row() measured
// 0.38 GiB/s on one thread and 1.37 GiB/s across four of this model's own mapping (expert_fill.hpp:210) - and
// leave the rows RAM answers alone, which is what stops a burst spending page cache on bytes nobody has to re-read.
//
// CPU only: no CUDA, no card, no file, no thread of its own. The atomics exist so a reader that is not the lease -
// a status route looking over the shoulder - can never read half an entry. The writer side already serialises: the
// demote, the promote and a refill all hold l2_banks.cu's G::mu, which is also the only reason one row can have one
// builder. FNX_L2_BOOK=0 (the default) writes nothing and asks nothing: a refill reads the file exactly as it did.
#pragma once

#include <atomic>
#include <cstddef>
#include <cstring>
#include <memory>

#include "env.hpp"

namespace fnx {
namespace l2 {
namespace evac {

// Where one evacuated row's bytes are answerable from. The numeric order is the burst order (design 2.5), because
// that is the order of what each one costs: RAM, then this lease's own block, then the model's file.
enum class Home : unsigned char {
    None = 0,       // the book says nothing: handle the row as one nobody has ever looked at
    L3Chunk = 1,    // a host copy is already in RAM - the card's own page-locked original answers it
    ParkBlock = 2,  // the pageable block this lease malloced holds the bytes
    GgufSpan = 3,   // no host copy anywhere: only the file answers, and that read is the strided cold one
};

inline const char* name_of(Home h) {
    switch (h) {
        case Home::L3Chunk: return "L3_CHUNK";
        case Home::ParkBlock: return "PARK_BLOCK";
        case Home::GgufSpan: return "GGUF_SPAN";
        default: return "NONE";
    }
}

// Anything outside the three real homes reads as "the book says nothing", which is the safe side of every decision
// below: a caller that cannot name a home keeps whatever it was already doing.
inline bool known(Home h) { return h >= Home::L3Chunk && h <= Home::GgufSpan; }

// The burst rank: 0 = answer it first. None is last and never actually picked (plan_burst() skips it).
inline int burst_rank(Home h) {
    switch (h) {
        case Home::L3Chunk: return 0;
        case Home::ParkBlock: return 1;
        case Home::GgufSpan: return 2;
        default: return 3;
    }
}

// One row's answer. Plain fields: every write happens while the row is building, and nothing is readable until the
// state moves to ready (see Book::note), so a reader that sees ready sees all of it.
struct Entry {
    unsigned long long gen = 0;    // the lease generation that wrote this line
    Home home = Home::None;
    unsigned long long off = 0;    // byte offset inside `src`; for GgufSpan, unused (the caller derives the spans)
    unsigned long long bytes = 0;  // the arena row's bytes: what a restore has to put back
    const void* src = nullptr;     // the host bytes that answer it, when host bytes answer it
    int bank = -1;                 // the first bank the row's span crossed: an order hint, nothing more
};

// What a plan or a sweep found, per home. `bytes` only counts the rows this call actually took.
struct Count {
    int l3 = 0, park = 0, gguf = 0, none = 0;
    unsigned long long bytes = 0;
    int total() const { return l3 + park + gguf; }
};

class Book {
public:
    // Shape the book for an arena of `rows` expert rows. Reshaping forgets everything: a different arena is a
    // different set of answers, and a stale line here can only ever cost a wasted pre-touch, never a wrong byte.
    void reset_rows(int rows) {
        const int n = rows > 0 ? rows : 0;
        slots_.reset(n ? new Slot[(size_t) n] : nullptr);
        rows_ = n;
    }
    int rows() const { return rows_; }

    // Claim a row for one writer: absent -> building. False means somebody else is already writing this line, which
    // is the "one row, one builder" rule the pool uses for the same reason (l3_pool.hpp:14, claim at :171).
    bool claim(int row) {
        Slot* s = slot_of(row);
        if (!s) return false;
        unsigned char absent = Absent;
        return s->st.compare_exchange_strong(absent, Building, std::memory_order_acq_rel);
    }
    // Fill the line while it is building. Nothing above `publish()` can be read yet.
    void stage(int row, unsigned long long gen, Home home, unsigned long long off, unsigned long long bytes,
               const void* src, int bank) {
        Slot* s = slot_of(row);
        if (!s) return;
        s->e.gen = gen;
        s->e.home = home;
        s->e.off = off;
        s->e.bytes = bytes;
        s->e.src = src;
        s->e.bank = bank;
    }
    void publish(int row) {
        Slot* s = slot_of(row);
        if (s) s->st.store(Ready, std::memory_order_release);
    }
    void abort(int row) {
        Slot* s = slot_of(row);
        if (s) s->st.store(Absent, std::memory_order_release);
    }

    // The one call a demote makes. Refused, and counted why: an unknown home, a row outside the arena, a line that is
    // already being written, or an older lease trying to rewrite a newer one (a promote that raced a second demote).
    bool note(int row, unsigned long long gen, Home home, unsigned long long off, unsigned long long bytes,
              const void* src, int bank) {
        Slot* s = slot_of(row);
        if (!s || !known(home)) {
            if (!known(home)) ++refused_home_;
            else ++refused_range_;
            return false;
        }
        if (s->st.load(std::memory_order_acquire) == Ready && s->e.gen >= gen) {
            ++refused_stale_;
            return false;
        }
        if (!claim(row)) {
            // The row is taken. One of those cases is not a collision but a handover: a ready line written by an
            // older lease. The demote, the promote and a refill all hold G::mu, so there is one writer at a time,
            // and a reader treats Building as "not written yet" - so taking the older line this way is what lets a
            // newer lease answer the same row without ever showing a reader half of each answer.
            unsigned char ready = Ready;
            const bool older = s->st.load(std::memory_order_acquire) == Ready && s->e.gen < gen;
            if (!older || !s->st.compare_exchange_strong(ready, Building, std::memory_order_acq_rel)) {
                ++refused_building_;
                return false;
            }
        }
        stage(row, gen, home, off, bytes, src, bank);
        publish(row);
        return true;
    }

    // The reader's dance, same shape as l3_pool.hpp:276-289: read the state, take the value, read the state again. A
    // writer rewriting a ready line leaves either the old entry or the new one behind, and either is a real answer;
    // a line that went absent mid-copy is dropped here rather than trusted.
    bool get(int row, Entry& out) const {
        const Slot* s = slot_of(row);
        if (!s || s->st.load(std::memory_order_acquire) != Ready) return false;
        out = s->e;
        if (s->st.load(std::memory_order_acquire) != Ready) return false;
        return true;
    }
    Home home_of(int row) const {
        Entry e;
        return get(row, e) ? e.home : Home::None;
    }

    // A row back inside the arena has no home: its bytes are on the card again. Generation-free on purpose - after a
    // landing the held host bytes are gone, so whatever line is there describes something that no longer exists.
    void clear(int row) {
        Slot* s = slot_of(row);
        if (s) s->st.store(Absent, std::memory_order_release);
    }
    // ... or only the line this lease wrote, so an old lease cannot wipe a newer one out on its way out.
    bool clear_gen(int row, unsigned long long gen) {
        Slot* s = slot_of(row);
        if (!s || s->st.load(std::memory_order_acquire) != Ready || s->e.gen != gen) return false;
        s->st.store(Absent, std::memory_order_release);
        return true;
    }

    Count counts() const {
        Count c;
        for (int i = 0; i < rows_; ++i) {
            Entry e;
            if (!get(i, e)) {
                if (state_of(i) == Building) ++c.none;
                continue;
            }
            add(c, e.home, e.bytes);
        }
        return c;
    }

    // The burst plan: out of the rows the caller is about to fill, the ones the book can name, cheapest home first.
    // Within a home the caller's own order is kept, so a refill that walked its seats hottest-first fills hottest
    // first and a desk test can name the exact list. Caps are caps: a row that does not fit is skipped, not taken.
    // `out` may be null, in which case this counts only. Returns how many rows it named.
    int plan_burst(const int* rows, size_t n, size_t max_rows, unsigned long long max_bytes, int* out,
                   Count* taken) const {
        Count c;
        size_t picked = 0;
        unsigned long long bytes = 0;
        for (int rank = 0; rank < 3; ++rank) {
            for (size_t k = 0; k < n; ++k) {
                if (picked >= max_rows) break;
                const Entry* hit = nullptr;
                Entry hold;
                if (!get(rows[k], hold)) continue;
                if (burst_rank(hold.home) != rank) continue;
                if (max_bytes && bytes + hold.bytes > max_bytes) continue;
                hit = &hold;
                if (out) out[picked] = rows[k];
                ++picked;
                bytes += hit->bytes;
                add(c, hit->home, hit->bytes);
            }
        }
        if (taken) *taken = c;
        return (int) picked;
    }

    // why a note did not land, for the same reason the pool counts its refusals (l3_pool.hpp:78)
    struct Why {
        unsigned long long stale = 0, building = 0, home = 0, range = 0;
    };
    Why refusals() const {
        return Why{refused_stale_, refused_building_, refused_home_, refused_range_};
    }

private:
    enum State : unsigned char { Absent = 0, Building = 1, Ready = 2 };
    struct Slot {
        std::atomic<unsigned char> st{Absent};
        Entry e;
    };

    static void add(Count& c, Home h, unsigned long long bytes) {
        c.bytes += bytes;
        switch (h) {
            case Home::L3Chunk: ++c.l3; break;
            case Home::ParkBlock: ++c.park; break;
            case Home::GgufSpan: ++c.gguf; break;
            default: ++c.none; break;
        }
    }
    unsigned char state_of(int row) const {
        const Slot* s = slot_of(row);
        return s ? s->st.load(std::memory_order_acquire) : (unsigned char) Ready;
    }
    Slot* slot_of(int row) { return (row >= 0 && row < rows_) ? &slots_[(size_t) row] : nullptr; }
    const Slot* slot_of(int row) const { return (row >= 0 && row < rows_) ? &slots_[(size_t) row] : nullptr; }

    // One array, allocated once per reshape. A slot holds an atomic, which has no move constructor, so the lines
    // can never be pushed through a vector's reallocation; an array is also what this is - a table with exactly one
    // line per row of the arena, addressed by row number, for as long as that arena exists.
    std::unique_ptr<Slot[]> slots_;
    int rows_ = 0;
    unsigned long long refused_stale_ = 0, refused_building_ = 0, refused_home_ = 0, refused_range_ = 0;
};

// ===========================  Step 2c: what one row has to travel
//
// A delta bank says, per row, "I am the difference onto base row #k of asset X": the format_tag dictionary of
// src/bank128.hpp, and delta_decode.hpp's base_fold_hex for the fold that names X. Only one half of that sentence is
// cheaper on the wire than the row it describes. Where the destination already holds base row #k, an update is the
// payload - 32 bytes for a rank-8 low-rank row, against the ~1.3 MiB a whole gate|up + down row costs across the
// link. Where it does not, a difference with no subject is a whole row, and this section's whole job is to say which
// one it is: a row whose base cannot be named travels in full, counted, and never silently half-copied. Design 4.2 of
// docs/step1_unified_128m_bank_design.md reserves the shape; 3.3 of docs/step2_delta_naturalize_design.md is 2c.
//
// Three destinations exist, and one of them can name a base today:
//
//   * an organ seat the engine itself filled out of a bank whose row table it has read. The engine saw that table, so
//     handing this ledger the (asset digest, row id, check value) of the bytes now in the seat costs it nothing - and
//     the next generation's organ, learned on exactly those weights, then travels as its payload alone. Its base does
//     not have to be read back out of the base asset either, which is the second half of the saving.
//   * a streamed prefill slot (l2_pf.cu's fill_slot): empty before the row lands, and the kernel reads a whole row
//     out of it, so there is nothing to add onto. plan_swap() names that NotHeld and counts the row as whole, which
//     is what makes a Gate C line reading "0 rows as differences" a measurement instead of an excuse.
//   * a seat filled at boot out of the model's own GGUF: no bank index is in sight to name it by, so it is NotHeld
//     too, until a catalog step gives a GGUF row a key of its own. Counted, and it costs nothing but the count.
//
// Still CPU only: no CUDA, no card, no file, no thread of its own. A plan is read at the same boundaries the book is
// read at - a promote, a refill, the naturalize pass - while a worker may be writing the next line, which is why
// every field here sits behind the same absent -> building -> ready dance the Book above uses.

// One base, named the way both sides can fold it without reading a byte of it: the asset's own base_digest (the
// CRC-64/XZ written as 16 lower hex, bank128.hpp:592), plus which row of it, plus what that asset's index says the
// row weighs. Four figures, because a digest on its
// own names a library and not a row, and a row number on its own names every library there is.
struct BaseKey {
    char digest[33] = {0};   // all zeros (digest[0] == 0) means "this side cannot name the asset"
    long long row_id = -1;
    unsigned long long bytes = 0;
    unsigned long long crc64 = 0;
};

// The three names that add themselves onto a base, spelled as src/bank128.hpp's dictionary spells them. Repeated here
// instead of included: this header is read by CUDA translation units too, and a tag is only ever compared, never
// interpreted. Anything outside these three is refused at the door, never guessed at.
inline bool delta_tag_name(const char* tag) {
    if (!tag) return false;
    static const char* const kNames[] = {"LOWRANK_DELTA", "ACTIVE_CHAN_DELTA", "BITPLANE_SLICE"};
    for (const char* n : kNames)
        if (std::strcmp(tag, n) == 0) return true;
    return false;
}

// A key that does not name an asset, a row and a width is not a key: it is a hint, and a hint cannot be checked.
inline bool named(const BaseKey& k) { return k.digest[0] != '\0' && k.row_id >= 0 && k.bytes != 0; }

// Two keys are the same row when every figure in them is the same. A digest that differs by one hex digit is a
// different base, and a base that is a different base is a whole row - never a near miss.
inline bool same_key(const BaseKey& a, const BaseKey& b) {
    if (!named(a) || !named(b)) return false;
    if (std::strncmp(a.digest, b.digest, 32) != 0) return false;
    return a.row_id == b.row_id && a.bytes == b.bytes && a.crc64 == b.crc64;
}

// How one row reaches its destination. Whole is the safe answer, and it is the one every caller already implements,
// so a caller that never asks this question keeps behaving exactly as it did before it was asked.
enum class Carry : unsigned char {
    Unknown = 0,        // nobody planned this row: do what a run with FNX_PF_DELTA_SWAP off does
    Whole = 1,          // the full row travels, because its base is not provably where the row is going
    BasePlusDelta = 2,  // the base is already sitting there: only the payload has to arrive
};
inline const char* name_of(Carry c) {
    switch (c) {
        case Carry::Whole: return "whole";
        case Carry::BasePlusDelta: return "delta";
        default: return "unplanned";
    }
}

// Why a row that has a difference written for it still travels in full. Every one of these is counted, because a swap
// that quietly stopped swapping looks, from the outside, exactly like a run that never had anything to swap.
enum class Why : unsigned char {
    None = 0,
    NoLedger = 1,    // no line for this row: it is not a delta row at all
    NoPayload = 2,   // a line that recorded no payload, or no row width: nothing was ever recorded as cheaper
    NotWorth = 3,    // the payload is not smaller than the row: carrying the row is the smaller answer
    UnnamedBase = 4, // the delta names no base asset, or names one without saying which row of it
    NotHeld = 5,     // the destination cannot name what it holds: there is no base in front of us to add onto
    Mismatch = 6,    // the destination holds a row, and it is not the row this delta was learned on
    // A line the ledger offers for a row that this pass's fold declined: a tag the fold does not carry yet (a
    // BITPLANE_SLICE until 3b'), or the dense ACTIVE a seated organ noted without ever carrying its channels
    // into the fold book. The row travels whole, so the line is no lie -- but with a fold mask in hand it is
    // the fold, not this ledger, that answers for the row, and the answer has to be counted as itself.
    FoldUnpicked = 7,
};
inline const char* name_of(Why w) {
    switch (w) {
        case Why::NoLedger: return "no_line";
        case Why::NoPayload: return "no_payload";
        case Why::NotWorth: return "payload_not_smaller";
        case Why::UnnamedBase: return "base_unnamed";
        case Why::NotHeld: return "base_not_held";
        case Why::Mismatch: return "base_mismatch";
        case Why::FoldUnpicked: return "fold_declined";
        default: return "none";
    }
}

// One row's difference, as the graduation and its bank describe it. `payload` may be null: the bytes stay readable
// out of the asset they came from, and a caller that has to move them re-reads a few hundred of them. What a plan
// needs is their width, and the pair of keys that says whether they can be used at all.
struct Delta {
    unsigned long long gen = 0;
    char tag[24] = {0};                  // one of the three names above; anything else never got written
    BaseKey base;                        // the row this difference adds itself onto
    const unsigned char* payload = nullptr;
    unsigned long long payload_bytes = 0;  // what has to travel when the base is held
    unsigned long long row_bytes = 0;      // what would have travelled if the base were not
    unsigned long long first_byte = 0;     // the byte range of the row this delta rewrites; touched_spans() widens it
    unsigned long long last_byte = 0;
    // The bytes this difference costs *besides* its payload, on the pass that pays them: the base's own copies
    // landing in the tier's store for the first time, and the bank's basis vectors or channel mask coming up with
    // them. A payload of 8 bytes that carries 18 MiB of vectors behind it is not an 8-byte pass, and a plan that
    // counts only the payload prints a saving that pass never had (run/20261222-094759/s3bon:133-134 folded 5 rows
    // while 12 MiB of bases and 37 MiB of vectors were crossing at the same moment). Charged once, by the pass that
    // copies them; a later pass says 0, and the payload alone is the truth there.
    unsigned long long landing_bytes = 0;
};

// What one destination holds right now, written down by whoever put it there.
struct Held {
    unsigned long long gen = 0;
    BaseKey key;
};

// A byte range, widened outward to whole blocks. A payload that rewrites channels 100..300 still lives inside the
// quantization blocks that hold them, and a read that takes the middle of a block answers with a block cut in half.
struct Span {
    unsigned long long off = 0;
    unsigned long long bytes = 0;
};

// The span a delta actually has to answer for. `block_bytes` 0 means the format has no blocks: one span, exactly the
// range. Otherwise the range grows outward to the blocks that contain it and is clamped to the row. `max_spans` caps
// the list by merging the tail into the last span, so the caller's array size is a promise and never an overflow;
// `out` may be null, which only counts. Returns the number of spans (written, or owed when counting).
inline int touched_spans(unsigned long long row_bytes, unsigned long long first, unsigned long long last,
                         unsigned long long block_bytes, Span* out, int max_spans) {
    if (!row_bytes) return 0;
    if (first >= row_bytes) first = row_bytes - 1;
    if (last <= first) last = first + 1;
    if (last > row_bytes) last = row_bytes;
    if (!block_bytes || block_bytes >= row_bytes) {
        if (out && max_spans >= 1) {
            out[0].off = first;
            out[0].bytes = last - first;
        }
        return 1;
    }
    const unsigned long long lo = (first / block_bytes) * block_bytes;
    unsigned long long hi = ((last + block_bytes - 1) / block_bytes) * block_bytes;
    if (hi > row_bytes) hi = row_bytes;
    if (hi <= lo) hi = lo + block_bytes > row_bytes ? row_bytes : lo + block_bytes;
    const int nblocks = (int) ((hi - lo + block_bytes - 1) / block_bytes);
    if (!out || max_spans < 1) return nblocks;
    const int n = nblocks < max_spans ? nblocks : max_spans;
    for (int i = 0; i < n; ++i) {
        out[i].off = lo + (unsigned long long) i * block_bytes;
        const unsigned long long end = (i + 1 < n) ? lo + (unsigned long long) (i + 1) * block_bytes : hi;
        out[i].bytes = end - out[i].off;
    }
    return n;
}

// What a plan, or a sweep of the whole ledger, found. `travels()` is the answer a Gate C line prints next to the
// answer an unplanned run would have printed, and `saved()` is the difference between them.
struct SwapCount {
    int delta = 0, whole = 0, skipped = 0;
    unsigned long long delta_payload = 0, delta_full = 0, whole_bytes = 0;
    unsigned long long landing = 0;   // the once-per-base/vector bytes, charged to the pass that moved them
    int no_ledger = 0, no_payload = 0, not_worth = 0, unnamed_base = 0, not_held = 0, mismatch = 0;
    // Two figures about a fold that shares the pass with this plan. `fold_veto` is how many rows carried a
    // difference line that this pass's fold declined, so the plan answered Whole for them; `fold_unmatched` is
    // the contradiction that is left after that veto -- a row folded but planned whole, or a row planned delta
    // that nobody folded. One of them is a reason, the other is a bug, and printing both is how a Gate C line
    // can tell them apart (run/20261222-133005/s3bon:157-158 is the first one, and it was read as the second).
    int fold_veto = 0, fold_unmatched = 0;
    int total() const { return delta + whole; }
    unsigned long long travels() const { return delta_payload + landing + whole_bytes; }
    unsigned long long plain() const { return delta_full + whole_bytes; }
    unsigned long long saved() const { return plain() > travels() ? plain() - travels() : 0; }
    void add_why(Why w) {
        switch (w) {
            case Why::NoLedger: ++no_ledger; break;
            case Why::NoPayload: ++no_payload; break;
            case Why::NotWorth: ++not_worth; break;
            case Why::UnnamedBase: ++unnamed_base; break;
            case Why::NotHeld: ++not_held; break;
            case Why::Mismatch: ++mismatch; break;
            case Why::FoldUnpicked: ++fold_veto; break;
            default: break;
        }
    }
};

// One row a plan took, and what it decided about it.
struct PlanRow {
    int row = -1;
    Carry carry = Carry::Whole;
    Why why = Why::None;
    unsigned long long bytes = 0;   // what this decision costs: the payload, or the row
};

class Ledger {
public:
    // Same reshape rule as the book: a different arena is a different set of answers, and a stale line here can only
    // ever cost a row that travels in full, never a wrong byte.
    void reset_rows(int rows) {
        const int n = rows > 0 ? rows : 0;
        slots_.reset(n ? new Slot[(size_t) n] : nullptr);
        rows_ = n;
    }
    int rows() const { return rows_; }

    // ---- the difference side. Refused, and counted why: a tag outside the three that add onto a base, a row outside
    // the arena, or an older generation trying to rewrite a newer line.
    bool note_delta(int row, unsigned long long gen, const char* tag, const BaseKey& base,
                    const unsigned char* payload, unsigned long long payload_bytes, unsigned long long row_bytes,
                    unsigned long long first_byte, unsigned long long last_byte,
                    unsigned long long landing_bytes = 0) {
        Slot* s = slot_of(row);
        if (!s) {
            ++refused_range_;
            return false;
        }
        if (!delta_tag_name(tag)) {
            ++refused_tag_;
            return false;
        }
        if (s->dst.load(std::memory_order_acquire) == Ready && s->d.gen >= gen) {
            ++refused_stale_;
            return false;
        }
        if (!take(s->dst, gen, s->d.gen)) {
            ++refused_building_;
            return false;
        }
        Delta d;
        d.gen = gen;
        std::strncpy(d.tag, tag, sizeof(d.tag) - 1);
        d.base = base;
        d.payload = payload;
        d.payload_bytes = payload_bytes;
        d.row_bytes = row_bytes;
        d.first_byte = first_byte;
        d.last_byte = last_byte;
        d.landing_bytes = landing_bytes;
        s->d = d;
        s->dst.store(Ready, std::memory_order_release);
        return true;
    }
    bool get_delta(int row, Delta& out) const {
        const Slot* s = slot_of(row);
        if (!s || s->dst.load(std::memory_order_acquire) != Ready) return false;
        out = s->d;
        if (s->dst.load(std::memory_order_acquire) != Ready) return false;
        return true;
    }

    // ---- what the destination holds. Written by whoever filled the seat, from the index it read the bytes out of.
    bool note_held(int row, unsigned long long gen, const BaseKey& key) {
        Slot* s = slot_of(row);
        if (!s) {
            ++refused_held_range_;
            return false;
        }
        if (!named(key)) return false;   // naming nothing is saying nothing, and saying nothing needs no line
        if (s->hst.load(std::memory_order_acquire) == Ready && s->h.gen >= gen) {
            ++refused_stale_;
            return false;
        }
        if (!take(s->hst, gen, s->h.gen)) {
            ++refused_building_;
            return false;
        }
        s->h.gen = gen;
        s->h.key = key;
        s->hst.store(Ready, std::memory_order_release);
        return true;
    }
    bool held_of(int row, Held& out) const {
        const Slot* s = slot_of(row);
        if (!s || s->hst.load(std::memory_order_acquire) != Ready) return false;
        out = s->h;
        if (s->hst.load(std::memory_order_acquire) != Ready) return false;
        return true;
    }
    // The whole list at once, for a plan about to be made. An unnamed entry keeps digest[0] == 0, which resolve()
    // reads as NotHeld - the same answer as asking one row at a time and getting nothing.
    int held_keys(const int* rows, size_t n, BaseKey* out) const {
        if (!out || !rows) return 0;
        int named_n = 0;
        for (size_t k = 0; k < n; ++k) {
            out[k] = BaseKey{};
            Held h;
            if (held_of(rows[k], h)) {
                out[k] = h.key;
                ++named_n;
            }
        }
        return named_n;
    }

    // The one question Step 2c asks: is this row's base already sitting where the row is going? Out always carries
    // the line that was found (empty when there was none), and `why` always says why a delta was not used.
    Carry resolve(int row, const BaseKey* held, Delta& out, Why* why) const {
        if (why) *why = Why::None;
        Delta d;
        if (!get_delta(row, d)) {
            out = Delta{};
            if (why) *why = Why::NoLedger;
            return Carry::Whole;
        }
        out = d;
        if (!d.payload_bytes || !d.row_bytes) {
            if (why) *why = Why::NoPayload;
            return Carry::Whole;
        }
        if (d.payload_bytes >= d.row_bytes) {
            if (why) *why = Why::NotWorth;
            return Carry::Whole;
        }
        if (!named(d.base)) {
            if (why) *why = Why::UnnamedBase;
            return Carry::Whole;
        }
        if (!held || !named(*held)) {
            if (why) *why = Why::NotHeld;
            return Carry::Whole;
        }
        if (!same_key(*held, d.base)) {
            if (why) *why = Why::Mismatch;
            return Carry::Whole;
        }
        return Carry::BasePlusDelta;
    }

    // A plan over a list of rows, in the caller's own order: what each one would cost as a whole row (`row_bytes`,
    // which only the caller knows) against what the ledger can make it cost. Caps are caps: max_rows / max_bytes
    // bound what this call takes, and a row that does not fit is skipped, not trimmed - the same discipline as
    // Book::plan_burst, which is why one boundary's burst can never grow because a delta turned up. `held` may be
    // null (nothing anywhere can name a base), and `out` may be null (count only).
    //
    // `fold_ok`, when a fold shares this pass, is one byte per row of `rows` in the same order: 1 for a row the
    // fold of *this pass* decided to answer as a base plus a difference. It is the veto that keeps the two
    // ledgers telling one story - a row the fold declined travels whole here as well, whatever an older line
    // (a seated organ's note, engine.cu:2712) still offers for it, and the refusal is counted as itself rather
    // than as a discount that no byte will ever confirm. Null is the answer Step 2c runs with: no fold, so the
    // ledger's own answer is the answer, one byte at a time as before.
    int plan_swap(const int* rows, const unsigned long long* row_bytes, size_t n, size_t max_rows,
                  unsigned long long max_bytes, const BaseKey* held, PlanRow* out, SwapCount* taken,
                  const unsigned char* fold_ok = nullptr) const {
        SwapCount c;
        size_t picked = 0;
        unsigned long long bytes = 0;
        for (size_t k = 0; k < n; ++k) {
            const unsigned long long full = row_bytes ? row_bytes[k] : 0;
            Delta d;
            Why why = Why::None;
            const Carry offered = resolve(rows[k], held ? &held[k] : nullptr, d, &why);
            const bool folded = !fold_ok || fold_ok[k] != 0;
            const Carry cy = (offered == Carry::BasePlusDelta && folded) ? Carry::BasePlusDelta : Carry::Whole;
            const Why wy = (offered == Carry::BasePlusDelta && !folded) ? Why::FoldUnpicked : why;
            const unsigned long long cost = cy == Carry::BasePlusDelta ? d.payload_bytes : full;
            if (max_rows && picked >= max_rows) {
                ++c.skipped;
                continue;
            }
            if (max_bytes && cost && bytes + cost > max_bytes) {
                ++c.skipped;
                continue;
            }
            if (cy == Carry::BasePlusDelta) {
                ++c.delta;
                c.delta_payload += d.payload_bytes;
                c.landing += d.landing_bytes;
                c.delta_full += full ? full : d.row_bytes;
            } else {
                ++c.whole;
                c.whole_bytes += cost;
                c.add_why(wy);
            }
            // Both directions of one question, and both asked about the decision this plan actually made: a row
            // the fold answered for that this plan is about to carry whole, and a row this plan is about to carry
            // as a difference that no fold answered for. The veto above makes the second one unreachable by
            // construction, which is exactly why it is still counted: a mask wired to the wrong vector, or a
            // second writer between here and fold_plan(), shows up as a number instead of as two log lines that
            // a reader has to compare by eye.
            if (fold_ok && ((folded && cy != Carry::BasePlusDelta) || (!folded && cy == Carry::BasePlusDelta)))
                ++c.fold_unmatched;
            bytes += cost;
            if (out) {
                out[picked].row = rows[k];
                out[picked].carry = cy;
                out[picked].why = wy;
                out[picked].bytes = cost;
            }
            ++picked;
        }
        if (taken) *taken = c;
        return (int) picked;
    }

    // A row back inside the arena holds nothing of its own, and its base is whatever the arena put there: both lines
    // go, generation-free, exactly like Book::clear.
    void clear(int row) {
        Slot* s = slot_of(row);
        if (!s) return;
        s->dst.store(Absent, std::memory_order_release);
        s->hst.store(Absent, std::memory_order_release);
    }
    bool clear_delta(int row, unsigned long long gen) {
        Slot* s = slot_of(row);
        if (!s || s->dst.load(std::memory_order_acquire) != Ready || s->d.gen != gen) return false;
        s->dst.store(Absent, std::memory_order_release);
        return true;
    }
    bool clear_held(int row, unsigned long long gen) {
        Slot* s = slot_of(row);
        if (!s || s->hst.load(std::memory_order_acquire) != Ready || s->h.gen != gen) return false;
        s->hst.store(Absent, std::memory_order_release);
        return true;
    }

    // A graduation taken back: the seat that carried the organ is gone, so everything the ledger says about that
    // row has to go with it - both the difference it was made of and the name of what the seat held. A generation
    // is honoured the way the two clears above honour it, so an old rollback cannot wipe what a newer boundary
    // wrote; generation 0 means the caller never stamped a line, and the row is forgotten the way a reshaped arena
    // forgets every line. Either way the row falls back to Whole, which is the safe answer: a plan that cannot name
    // a base carries the whole row rather than a difference onto weights it is no longer sure of.
    bool cancel_graduation(int row, unsigned long long gen) {
        if (!gen) {
            clear(row);
            return true;
        }
        const bool gone = clear_delta(row, gen);
        const bool free = clear_held(row, gen);
        return gone || free;
    }

    // Everything the ledger knows, for a status line or a desk test: the width of the swap it could offer if every
    // base turned out to be held, which is the ceiling the plan is measured against.
    SwapCount counts() const {
        SwapCount c;
        for (int i = 0; i < rows_; ++i) {
            Delta d;
            if (!get_delta(i, d)) continue;
            Held h;
            const bool held_ok = held_of(i, h) && named(h.key) && same_key(h.key, d.base);
            if (d.payload_bytes && d.row_bytes && d.payload_bytes < d.row_bytes && named(d.base) && held_ok) {
                ++c.delta;
                c.delta_payload += d.payload_bytes;
                c.landing += d.landing_bytes;
                c.delta_full += d.row_bytes;
            } else {
                ++c.whole;
                c.add_why(d.payload_bytes && d.row_bytes && d.payload_bytes < d.row_bytes ? Why::NotHeld
                          : (named(d.base) ? Why::NoPayload : Why::UnnamedBase));
            }
        }
        return c;
    }

    struct Refusals {
        unsigned long long stale = 0, building = 0, tag = 0, range = 0, held_range = 0;
    };
    Refusals refusals() const {
        return Refusals{refused_stale_, refused_building_, refused_tag_, refused_range_, refused_held_range_};
    }

private:
    enum State : unsigned char { Absent = 0, Building = 1, Ready = 2 };
    struct Slot {
        std::atomic<unsigned char> dst{Absent};
        std::atomic<unsigned char> hst{Absent};
        Delta d;
        Held h;
    };

    // One line, one writer at a time, and a reader that never sees half an answer: the same three states the Book
    // above runs on, because the reason is the same (the demote, the promote and a naturalize pass all hold
    // l2_banks.cu's G::mu, and a plan reads over their shoulder). A Ready line written by an older generation is
    // taken over rather than refused, which is what lets a newer organ answer the same seat - and a reader treats
    // Building as "not written yet", so it sees either the whole old line or the whole new one.
    bool take(std::atomic<unsigned char>& st, unsigned long long gen, unsigned long long have) {
        if (st.load(std::memory_order_acquire) != Ready) return claim(st);
        unsigned char ready = Ready;
        return have < gen && st.compare_exchange_strong(ready, Building, std::memory_order_acq_rel);
    }
    static bool claim(std::atomic<unsigned char>& st) {
        unsigned char absent = Absent;
        return st.compare_exchange_strong(absent, Building, std::memory_order_acq_rel);
    }
    Slot* slot_of(int row) { return (row >= 0 && row < rows_) ? &slots_[(size_t) row] : nullptr; }
    const Slot* slot_of(int row) const { return (row >= 0 && row < rows_) ? &slots_[(size_t) row] : nullptr; }

    std::unique_ptr<Slot[]> slots_;
    int rows_ = 0;
    unsigned long long refused_stale_ = 0, refused_building_ = 0, refused_tag_ = 0, refused_range_ = 0;
    unsigned long long refused_held_range_ = 0;
};

// The one ledger a process carries. The Book above is file-local in l2_banks.cu on purpose - a burst only ever asks
// the book its own demote wrote - while this one is shared, because its writer is the naturalize pass in engine.cu
// and its readers are a burst in l2_banks.cu and a prefill plan in l2_pf.cu. An inline function's static is the one
// object that survives being read from three translation units, and a CUDA build reads headers too.
inline Ledger& swap_ledger() {
    static Ledger l;
    return l;
}

// The generation stamped on every line the engine writes. Bumped once per organ whose bytes land, so a re-arm after
// a rollback can rewrite its own answer while an older boundary cannot overwrite a newer one - the same rule as
// evac_gen() beside the Book, for the same reason.
inline unsigned long long& swap_gen() {
    static unsigned long long n = 0;
    return n;
}

// ------------------------------------------------------------------ the knobs (design 2.6), every one off by default
// env.hpp:37 throws on a garbage value on purpose; a book knob has to read as "off" rather than stop a server that
// was otherwise answering, exactly like l2_bank_class.hpp:119's env_safe.
inline long long env_safe(const char* name, long long def) {
    try {
        return env_int(name, def);
    } catch (...) {
        return def;
    }
}

// the master switch: 0 (the default) never writes the book and never asks it anything
inline bool book_on() { return env_safe("FNX_L2_BOOK", 0) != 0; }

// how many threads pre-touch the pages the file owes. 0 turns the burst off while leaving the book itself on, which
// is how a Gate C run can separate "the book knew" from "the touch was parallel". 1 .. 32, default 4.
inline int burst_threads() {
    const long long v = env_safe("FNX_L2_BURST_THREADS", 4);
    if (v < 0) return 0;
    if (v > 32) return 32;
    return (int) v;
}

// FNX_PF_DELTA_SWAP (Step 2c, docs/step2_delta_naturalize_design.md 3.3): plan a row as its base plus its difference
// instead of as the whole row, wherever the base is provably already where the row is going. Off is the default, and
// off means none of this is asked: no ledger line is read, no plan is made, and a burst, a promote and a prefill pass
// behave byte for byte as they did before the branch existed.
inline bool pf_delta_swap() { return env_safe("FNX_PF_DELTA_SWAP", 0) != 0; }

// The one cancel the engine calls when a naturalized seat is taken back (an arena lend, a rollback): off -- the
// default -- nothing was ever written to this ledger, so there is nothing to forget and the call leaves every byte
// of the switch's own path as it found it. The row is the model's own wide row, which is the same number the seat's
// expert id carries (engine.cu's note_delta / note_held), so the caller passes what it has.
inline bool cancel_graduation(int row, unsigned long long gen) {
    if (!pf_delta_swap()) return false;
    Ledger& l = swap_ledger();
    if (row < 0 || row >= l.rows()) return false;
    return l.cancel_graduation(row, gen);
}

// how many rows one boundary's burst may carry as differences at a time. A cap and never a target: a boundary that
// names fewer rows than this takes fewer, and a row that does not fit is left for the next boundary. 1 .. 4096.
inline int pf_delta_burst_rows() {
    const long long v = env_safe("FNX_PF_DELTA_SWAP_ROWS", 32);
    if (v < 1) return 1;
    if (v > 4096) return 4096;
    return (int) v;
}

// the payload bytes one boundary's swap is allowed to cost. A swap that costs payload is already thousands of times
// cheaper than the row it replaces, so the cap exists only to keep one boundary bounded, never to make a swap
// competitive. 0 means no cap. MiB.
inline unsigned long long pf_delta_burst_mib() {
    const long long v = env_safe("FNX_PF_DELTA_SWAP_MIB", 64);
    return v < 0 ? 0 : (unsigned long long) v;
}

}  // namespace evac
}  // namespace l2
}  // namespace fnx
