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

}  // namespace evac
}  // namespace l2
}  // namespace fnx
