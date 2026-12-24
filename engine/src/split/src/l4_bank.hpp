//  Step 4b: fill an arena row out of a `.bank128` instead of out of the mother ship's GGUF
//  (docs/step4_unified_bank_catalog_design.md 7).
//
//  Step 4a taught the engine which file answers which absolute row (src/l4_catalog.hpp) and spent exactly one of
//  those answers -- the archive gate in front of a naturalize seat. This header spends the other one: the L2 tier's
//  arena rows, which until now were cut out of the model's own mapping, strided, one expert at a time
//  (l2_banks.cu:353's `fill_from_file()` and l2_offload.cu:4441's idle refill). A bank row is one contiguous span
//  with the check value the cut sealed beside it, so one pread answers a row that used to cost a strided walk of
//  three tensors -- which is the whole point of Step 4, and the reason 2b's and 3's banks were already sitting on
//  the working drive unused by the tier.
//
//  Two shapes meet here, and neither may be fudged.
//
//    the bank's row   [ gate's rows at the full FF width ][ up's rows at the full FF width ][ down's rows at the
//                                                                                              full FF width ]
//    an arena row     [ card 0's slice: gate|up then down ][ card 1's slice: gate|up then down ] ...
//
//  They are the same bytes in a different order (l2_naturalize.hpp:318's `WideGeo` and :445's `gather_card` state
//  it for the L1 seats, and the desk test in tools/l4_bank_fill_test.cpp checks this header's gather against
//  `gather_card` byte for byte). So the read is one pread and the answer is a gather per card, never a read at a
//  per-card offset: card 0 of a two-card row read at offset 0 and cut to its seat length lands half of it in the
//  wrong matrix, and the bytes underneath then decode in a block format they were never written in.
//
//  Fail-closed, row by row, exactly like the rest of the tree. A row the table does not know, a bank whose payload
//  is not there at the recorded size, an asset on the archive, a bank that will not open, a delta bank (its bytes
//  add onto a base and nobody decodes them here yet), a row whose recorded length differs from this model's row for
//  that layer by one byte, a row whose names are not the names ggml gives this layer's two matrices -- every one of
//  them is counted and answered by the GGUF path it would have taken anyway. Nothing in this header can make a row
//  answer worse than it answers with `FNX_L4_BANK_FILL=0`, and off is zero allocation, zero open, zero words.
//
//  The knob is a pointer in a static, the way l2_naturalize.hpp:525 and delta_fold.hpp:898 hold one: a
//  function-local `std::string` here would be a static with a destructor, and taking that address grew a cubin
//  nobody launches twice (step1 design 5, step3 design 10.8). The second gate is Step 4a's: without
//  `FNX_L4_CATALOG` there is no table, so the fill is off whatever this knob says.
//
//  Memory discipline, restated because a tier refill is where an engine quietly grows its resident set: one row of
//  host scratch, grown once and reused, never page-locked and never mlock'd. Step 4e gives that scratch one bucket
//  per sixteen rows instead of one line for the whole process, because a refill that reads under a lock is a refill
//  that never gets the drive's queue depth -- see the note on detail::Slot below. The count is still a row of scratch
//  per bucket, grown once, and no bucket is ever page-locked. The Reader pool is one lease per bank
//  file -- the rule engine.cu:1863-1874 keeps for the graduation's banks -- and a refusal to open is remembered, so
//  a file on a mount nobody brought up is opened once per run and not once per boundary.
//
//  The table is handed in, not reached for: the engine points this header at the Ledger its own load boundary opened
//  (engine.cu's l4_state(), whose static stays in that translation unit exactly where Step 4a left it), and a desk
//  run points it at one it built itself. A pointer in a static, again no destructor of its own.
#pragma once

#include <array>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <memory>
#include <mutex>
#include <thread>
#include <algorithm>
#include <chrono>
#include <string>
#include <vector>

#include <sys/stat.h>
#include <unistd.h>

#include "../../dsv41/ds4_gguf_cpu.hpp"
#include "bank128.hpp"
#include "l4_catalog.hpp"
#include "model.hpp"

namespace fnx {
namespace l4bank {

namespace book = fnx::bank128;
namespace tier = fnx::tier;

// FNX_L4_BANK_FILL=1 turns the arena's row reads over to the banks the ledger names. Off is the default and the
// contract: every line below returns before it touches anything, so the tier keeps cutting rows out of the GGUF.
inline const char* knob() {
    static const char* p = std::getenv("FNX_L4_BANK_FILL");
    return p ? p : "";
}

inline bool on() {
    static const int v = (std::strcmp(knob(), "1") == 0 || std::strcmp(knob(), "true") == 0 ||
                          std::strcmp(knob(), "yes") == 0)
                             ? 1
                             : 0;
    return v != 0 && l4cat::armed();   // the second gate: no table, no bank rows
}

// FNX_L4_PF_BANK=1 lets the prompt path's streamed rows come out of a cut bank too. It is a third door and not a
// copy of the first: the arena fill keeps its own switch, and a run that turns only this on asks the banks for the
// streamed slot and nothing else. Off is the default and the contract -- one test on a pointer, no ledger read, no
// bank opened, no scratch grown, no word said -- and the second gate is the same one: with no FNX_L4_CATALOG there
// is no table to ask.
inline const char* pf_knob() {
    static const char* p = std::getenv("FNX_L4_PF_BANK");
    return p ? p : "";
}

inline bool pf_on() {
    static const int v = (std::strcmp(pf_knob(), "1") == 0 || std::strcmp(pf_knob(), "true") == 0 ||
                          std::strcmp(pf_knob(), "yes") == 0)
                             ? 1
                             : 0;
    return v != 0 && l4cat::armed();
}

// Either door. What a door needs to answer a row at all is the same two things whatever it is -- the table
// engine.cu's load boundary opened, and the layer geometry note_layer() describes -- and neither of them belongs to
// one door alone: a run that opens only FNX_L4_PF_BANK still has to be able to read a streamed row out of a bank.
// run/20261223-151018's Run 11b opened exactly that door, and because both helpers below listened to the arena's
// knob, the ledger stayed a nullptr, no layer was described, and every streamed row fell back to the model's own
// mapping with "l4fill: prefill: 0 row(s)" and nothing counted at all. The contract the other way is unchanged:
// both doors shut is still one test on a pointer, no table read, no bank opened, no word said.
inline bool armed() { return on() || pf_on(); }

// Step 5a: how long a retired lease keeps its descriptor. A bank the next manifest no longer names is not a bank this
// run is finished with -- manifests get edited as often as they are written -- and a descriptor closed and re-opened a
// second later costs the mount it lives on more than it costs the engine. So a retired lease nobody is reading through
// any more waits this many seconds; a lease whose file was replaced or unlinked waits nothing, because the space on
// the working drive is the thing the reload was for.
//
// Read from the environment on every use rather than cached in a static: an operator tightening the TTL between two
// reloads means the next two, and a desk run has to be able to ask for 0 without restarting the binary. Garbage
// answers the default rather than a surprise, and 0 is a legal answer: hand it back the moment nobody is reading.
inline long long idle_ttl_ms() {
    const char* p = std::getenv("FNX_L4_READER_IDLE_TTL_S");
    if (!p || !*p) return 60LL * 1000;
    char* end = nullptr;
    const long long v = std::strtoll(p, &end, 10);
    if (end == p || v < 0) return 60LL * 1000;
    return v * 1000;
}

// Does either door want a layer described? note_layer() answers this, and a desk run checks the same answer,
// because "the knob nobody turned describes nothing" is a contract, not a comment.
inline bool layers_wanted() { return armed(); }

// One card's slice of one layer, in the same eight numbers l2_naturalize.hpp's CardGeo carries -- on purpose, so a
// caller can hand the two headers the same description of the same layout and a desk test can compare their answers.
struct CardSlice {
    int ff0 = 0, ff1 = 0;
    std::size_t gu_row_bytes = 0, gu_n_in = 0, dn_n_out = 0, dn_type_bytes = 0;
    std::size_t gu_stride = 0, dn_stride = 0;
};

// What one layer's rows are, as the bank holds them and as the cards divide them. Decided once per layer, because
// the checks below are the ones that turn "a bank cut for another layer" into a refusal rather than an expert with
// somebody else's weights under it.
struct Wide {
    CardSlice cards[NCARD];
    int n = 0;
    int ffn = 0;
    std::size_t gu_row_bytes = 0, dn_n_out = 0, dn_type_bytes = 0;
    std::size_t gu_bytes = 0;         // 2 * ffn * gu_row_bytes: gate's rows, then up's
    std::size_t dn_row_bytes = 0;     // one down row at the full FF width
    std::size_t bytes = 0;            // the row a bank holds, and the only length a pread may be asked for
    std::size_t seat[NCARD] = {};     // what one card's slice is, and where it sits inside an arena row
    std::size_t seat_off[NCARD] = {};
    std::size_t arena = 0;
    const char* gu_name = nullptr;    // ggml's own names for the two matrices, compared and never interpreted
    const char* dn_name = nullptr;
    bool ok = false;
};

// Every figure one Gate C line reads. Counted, not promised: a fallback that cost nothing is still a fallback
// somebody has to be able to count, and the reason column is how a run says which rule refused.
struct Counts {
    long long rows = 0;        // rows answered by one pread of a bank
    long long bytes = 0;       // ... and the bytes of them that landed in arena rows
    long long slices = 0;      // the gathers that made those bytes (rows x cards, when nothing refused)
    long long pread_ms = 0;    // the wall the preads spent, which is the number a demote/promote race asks for
    long long banks = 0;       // bank files this process opened for the arena
    long long gguf = 0;        // rows that went to the model's mapping after all
    long long no_entry = 0;    // the table does not know the row, or its payload is not where it said
    long long archive = 0;     // the route gate closed: an asset on the archive is a rotation, not a read
    long long width = 0;       // the recorded row length is not this model's row for that layer
    long long name = 0;        // the row's names are not this layer's two matrices
    long long open = 0;        // the bank would not open, or its index would not load
    long long delta = 0;       // a delta bank: its bytes add onto a base nobody decodes here yet
    long long crc = 0;         // the payload disagrees with the value the cut sealed
};

// Which column a refusal belongs to. The name is kept next to the decision, because the call that decided a row is
// usually not the call that has to report it: a promote restoring a row some earlier boundary refused still fell
// back to the model's mapping, and its own line has to say so. run/20261223-134504 is the proof -- its second
// promote printed 85 + 2708 + 14 + 1 of the 2,934 rows it restored, and the 126 missing ones were exactly the rows
// an earlier call had already decided.
enum : unsigned char {
    WhyNone = 0, WhyNoEntry = 1, WhyArchive = 2, WhyWidth = 3, WhyName = 4, WhyOpen = 5, WhyDelta = 6, WhyCrc = 7
};

inline void bump(Counts& c, unsigned char why) {
    switch (why) {
        case WhyNoEntry: ++c.no_entry; break;
        case WhyArchive: ++c.archive; break;
        case WhyWidth: ++c.width; break;
        case WhyName: ++c.name; break;
        case WhyOpen: ++c.open; break;
        case WhyDelta: ++c.delta; break;
        case WhyCrc: ++c.crc; break;
        default: break;   // WhyNone: a row the fill never got as far as refusing (see decide's undescribed layer)
    }
}

namespace detail {

struct Bank;

struct Ent {
    // The payload of a decision. Which of the three states a row is in lives in the separate atomic table in State
    // below, and only there: a caller that wants to know whether a bank answers this row -- the read-ahead in a
    // prompt pass, the burst in a refill -- must be able to ask that without taking a lock, and an answer published
    // with release ordering carries the three fields here along with it. They are never written after publication,
    // which is what makes reading them without a lock honest rather than merely usually right.
    unsigned char why = WhyNone;   // for a refusal, the column that refusal belongs to
    book::Reader* rd = nullptr;    // the lease that answered: a heap pointer, stable while the pool grows
    // Step 5a: the same lease as the object that owns it, so a fill can pin it. `rd` alone was enough while one
    // table lived for the whole process; a reload hands the file back and the descriptor with it, and the read that
    // is already in flight has to be able to say "this one is still mine" without taking a lock.
    Bank* bk = nullptr;
    long long row_id = -1;
    std::size_t bytes = 0;
};

// What one file is, not merely how big it is. Size and mtime -- bank128.hpp's Stamp -- cannot answer "is this the
// same bytes-on-disk I opened a minute ago": replacing a bank with a copy of itself moves the mtime and changes
// nothing else. dev/ino does, and it is what a reload compares before it carries a lease into the next generation
// instead of opening the same file twice, and before it decides a descriptor is safe to hand back.
struct Ident {
    unsigned long long dev = 0, ino = 0, size = 0;
    long long mtime = 0, nlink = 0;
    bool valid = false;
    bool same(const Ident& o) const {
        return valid && o.valid && dev == o.dev && ino == o.ino && size == o.size && mtime == o.mtime;
    }
};

inline bool ident_of_path(const std::string& path, Ident& out) {
    struct stat st;
    if (::stat(path.c_str(), &st) != 0 || !S_ISREG(st.st_mode)) return false;
    out.dev = (unsigned long long) st.st_dev;
    out.ino = (unsigned long long) st.st_ino;
    out.size = (unsigned long long) st.st_size;
    out.mtime = (long long) st.st_mtime;
    out.nlink = (long long) st.st_nlink;
    out.valid = true;
    return true;
}

// The same question of a descriptor already open, so a reload does not open a path again to learn what it is holding.
// nlink 0 here means the file was unlinked while this lease held it: the bytes stay readable through this fd, and
// nothing on the drive is waiting for them any more -- which is exactly when a descriptor should go back.
inline bool ident_of_lease(const book::Reader& rd, Ident& out) {
    const int fd = rd.fd();
    if (fd < 0) return false;
    struct stat st;
    if (::fstat(fd, &st) != 0) return false;
    out.dev = (unsigned long long) st.st_dev;
    out.ino = (unsigned long long) st.st_ino;
    out.size = (unsigned long long) st.st_size;
    out.mtime = (long long) st.st_mtime;
    out.nlink = (long long) st.st_nlink;
    out.valid = true;
    return true;
}

// A lease's references move the way a generation's do (src/l4_catalog.hpp): a pin raises the count from anything
// non-negative, and whoever wants the descriptor back claims it from 0 to -1. A pin that arrives after the claim sees
// the -1 and steps back -- for a read-ahead that costs nothing at all, and for a fill it is one more refusal the
// caller's existing fallback already answers out of the model's own mapping.
inline bool ref_pin(std::atomic<int>& n) {
    const int was = n.fetch_add(1, std::memory_order_acq_rel);
    if (was >= 0) return true;
    n.fetch_sub(1, std::memory_order_acq_rel);
    return false;
}

inline bool ref_claim(std::atomic<int>& n) {
    int expect = 0;
    return n.compare_exchange_strong(expect, -1, std::memory_order_acq_rel, std::memory_order_relaxed);
}

inline void ref_drop(std::atomic<int>& n) { n.fetch_sub(1, std::memory_order_acq_rel); }

// One bank file, and the descriptor that reads it. Heap-owned for the reason Step 4b already had -- a Reader must not
// move while a row is pointing into it -- and now with a stable address for the reference count to live at too.
struct Bank {
    std::string path;
    std::unique_ptr<book::Reader> rd;
    Ident id;                    // who the file was when this lease opened it
    std::atomic<int> refs{0};    // fills, read-aheads and hand-backs in flight through this descriptor
    bool retired = false;        // no generation still in service names this file
    bool closed = false;         // the descriptor is back; the object may outlive it by one sweep
    long long idle_since = 0;    // the millisecond this lease stopped being anybody's answer
};

// The pin, for the length of one read. Declared before the section that takes the decision lock, so every way out of
// that section -- the mis-sized slice, the closed lease, the row whose check value did not match -- gives the
// reference back on its own, on the path that returns and on the one that falls through.
struct Lease {
    Bank* b = nullptr;
    ~Lease() { if (b) ref_drop(b->refs); }
    bool hold(Bank* x) {
        if (!x || !ref_pin(x->refs)) return false;
        b = x;
        return true;
    }
    book::Reader* reader() const { return (b && b->rd) ? b->rd.get() : nullptr; }
};

// One row of host scratch, and the row it currently holds. Step 4e splits the old single line into sixteen of these:
// the two cards of one row -- the pattern every real caller has -- still share one read out of the bank, while two
// threads restoring two different rows no longer queue behind each other's pread. Sixteen buckets at the model's
// widest row is a few tens of megabytes of ordinary heap, grown once per bucket, never page-locked, never mlock'd.
// A bucket that loses its row to another row costs a re-read of 2.5 MiB and nothing else, which is the same rule the
// single line already paid and sixteen times less often.
constexpr int SLOTS = 16;
struct Slot {
    std::mutex mu;
    std::vector<unsigned char> wide;
    long long held = -1;
    unsigned long long held_epoch = 0;   // 5a: which seat table this line's bytes answer (0 until a reload happens)
};

struct State {
    std::vector<Wide> layers;            // one Wide per layer, `ok` false for a refused or undecided one
    std::vector<std::string> layer_why;  // and the sentence that refused it, said once
    std::vector<char> layer_asked;
    // Step 4f: does this layer have a single row a cut bank can answer? 0 nobody has looked, 1 none of its rows is
    // cut, 2 at least one is. Pure table lookups (l4_catalog.hpp:182's answer(), immutable once the ledger opened),
    // so a pass can ask it before deciding whether to spread a layer's reads over threads, and pays nothing for a
    // layer the banks do not cover at all -- which is 47 of this model's 48 layers today.
    std::vector<unsigned char> layer_bank;
    std::vector<Ent> rows;               // NL x NEXP, absolute: what a decision remembered
    std::unique_ptr<std::atomic<unsigned char>[]> row_state;   // the same span: 0 never asked / 1 bank / 2 file
    std::atomic<bool> rows_ready{false}; // published with release once both tables above exist and are zeroed
    // One lease per bank file, opened lazily. Heap-owned so the Ent that names one stays valid while the pool grows
    // and while a reload reshapes it. `idle` holds the leases a reload retired but somebody is still reading through;
    // `buried` holds the ones whose descriptor is already back and whose memory waits one sweep, so a reader that
    // read the pointer just before the retire has certainly given its reference back by then.
    std::vector<std::unique_ptr<Bank>> banks;
    std::vector<std::unique_ptr<Bank>> idle;
    std::vector<std::unique_ptr<Bank>> buried;
    unsigned long long gen = 0;          // the generation these notes were decided against (5a)
    std::array<Slot, SLOTS> slots;       // one row of scratch per bucket, per the note above
    long long last_asked = -1;           // the row the last fill ask named: a row's cards are asked back to back
    Counts c;
    long long last_say_rows = -1, last_say_ms = 0;
    std::mutex mu;
};

inline State& st() {
    static State s;
    return s;
}

// The table this header asks, pointed at by whoever owns one: the engine's own Ledger at its load boundary
// (engine.cu's l4_state(), a static that stays in that translation unit), or a desk run's. Unset is not a refusal:
// it is "nothing was ever armed", and every row keeps answering out of the model's file.
// Step 5a makes this an atomic pointer rather than a plain one: a reload writes it while the rows are being decided
// out of the table it points at (src/l4_reload.hpp).  A reader still never takes a lock for it -- the whole memo is
// lock-free -- it loads a pointer whose object was published before the store and outlives every reader that can
// still name it (l4cat::Snapshot's reference count, and the boot table, which is never freed).
inline std::atomic<const l4cat::Ledger*>& ledger_slot() {
    static std::atomic<const l4cat::Ledger*> p{nullptr};
    return p;
}

// Step 5a: how many times this header has swapped the seat table underneath its scratch lines. A line holds one row's
// wide cut, and that cut is an answer of *one* table: when a reload moves a row to a different bank or re-cuts it,
// the bytes already in the line are the previous table's answer and must not be handed out as the new one. Reading it
// is one atomic load, taken before the decision, so a swap that runs alongside this call leaves the line stamped with
// the older epoch and costs one re-read -- never a wrong byte. With the reload door shut nothing ever bumps it, so a
// scratch line is reused exactly when it was before this counter existed.
inline std::atomic<unsigned long long>& table_epoch() {
    static std::atomic<unsigned long long> v{0};
    return v;
}

// The clock this header counts its own reads in, in milliseconds.
inline long long now_ms() {
    struct timespec ts;
    if (::clock_gettime(CLOCK_MONOTONIC, &ts) != 0) return 0;
    return (long long) ts.tv_sec * 1000 + ts.tv_nsec / 1000000;
}

// The memo's two tables, allocated once for the life of the process and never resized afterwards: the payload under
// whoever holds the decision lock, and the state published from it. arm() calls this as well as decide() so the
// first fill of an armed run never finds the table missing, and a lock-free reader that sees rows_ready false simply
// takes the lock and asks the slow way.
inline void ensure_rows() {
    State& s = st();
    if (s.rows_ready.load(std::memory_order_acquire)) return;
    const std::size_t total = (std::size_t) NL * NEXP;
    s.rows.assign(total, Ent{});
    s.row_state.reset(new std::atomic<unsigned char>[total]);
    for (std::size_t k = 0; k < total; ++k) s.row_state[k].store(0, std::memory_order_relaxed);
    s.rows_ready.store(true, std::memory_order_release);
}

// The published answer for one absolute row, without a lock: 1 means some earlier ask found a bank that answers it
// at this model's width, 2 means the model's own file answers it and always will, and 0 means nobody has decided.
// Called from the read-ahead of every prompt pass and from every burst refill, so it may not touch the lock the
// refill itself holds.
inline unsigned char memo(long long g) {
    State& s = st();
    if (!s.rows_ready.load(std::memory_order_acquire)) return 0;
    if (g < 0 || g >= (long long) NL * NEXP) return 0;
    return s.row_state[(std::size_t) g].load(std::memory_order_acquire);
}

}   // namespace detail

// A row that two headers must agree about, said once: the gather below and l2_naturalize.hpp's gather_card.
inline void gather_into(const Wide& w, int card, const unsigned char* wide, unsigned char* dst) {
    const CardSlice& g = w.cards[(size_t) card];
    const std::size_t half = (std::size_t) (g.ff1 - g.ff0) * g.gu_row_bytes;
    const std::size_t gu_from = (std::size_t) g.ff0 * g.gu_row_bytes;
    const std::size_t up_at = w.gu_bytes / 2;
    std::memcpy(dst, wide + gu_from, half);
    std::memcpy(dst + half, wide + up_at + gu_from, half);
    const std::size_t rb_dn = ((std::size_t) (g.ff1 - g.ff0) / 32) * g.dn_type_bytes;
    const std::size_t blk_from = ((std::size_t) g.ff0 / 32) * g.dn_type_bytes;
    const unsigned char* src = wide + w.gu_bytes + blk_from;
    unsigned char* out = dst + g.gu_stride;
    for (std::size_t j = 0; j < w.dn_n_out; ++j)
        std::memcpy(out + j * rb_dn, src + j * w.dn_row_bytes, rb_dn);
}

// Decide one layer: the cards' slices have to tile the FF width exactly once, each seat has to be that slice and
// nothing else, and the row this leaves has to be the arena row byte for byte. The last of those is what makes the
// model's seven different row widths (docs/step4_unified_bank_catalog_design.md 3) a refusal rather than a wrong
// expert: a bank cut for a wider layer is longer, a bank cut at another FF width is shorter, and a bank cut for
// another model happens to be the right length and is refused on its names below.
inline bool layer_setup(int layer, const CardSlice* cards, int n, std::size_t arena_row_bytes, const char* gu_name,
                        const char* dn_name, std::string& why) {
    why.clear();
    if (layer < 0 || layer >= NL) {
        why = "a row was asked of layer " + std::to_string(layer) + ", and this model has layers 0.." +
              std::to_string(NL - 1);
        return false;
    }
    if (n <= 0 || n > NCARD || !cards) {
        why = "a row was asked to divide between " + std::to_string(n) + " cards";
        return false;
    }
    if (!gu_name || !*gu_name || !dn_name || !*dn_name) {
        why = "layer " + std::to_string(layer) + " is a block format ggml has no name for: a bank row that cannot "
              "be named cannot be told from another model's";
        return false;
    }
    Wide w;
    w.n = n;
    w.gu_name = gu_name;
    w.dn_name = dn_name;
    for (int c = 0; c < n; ++c) {
        const CardSlice& g = cards[(size_t) c];
        if (g.ff1 <= g.ff0 || g.ff0 % 32 || g.ff1 % 32) {
            why = "card " + std::to_string(c) + "'s FF slice [" + std::to_string(g.ff0) + ", " + std::to_string(g.ff1) +
                  ") is not whole 32-value blocks, which is the only width a down row cuts at";
            return false;
        }
        if (!g.gu_row_bytes || !g.gu_n_in || !g.dn_n_out || !g.dn_type_bytes) {
            why = "card " + std::to_string(c) + " describes layer " + std::to_string(layer) + " as " +
                  std::to_string(g.gu_row_bytes) + " bytes a gate row of " + std::to_string(g.gu_n_in) + " values, " +
                  std::to_string(g.dn_n_out) + " down rows of " + std::to_string(g.dn_type_bytes) + " bytes a block";
            return false;
        }
        if (c > 0 && (g.gu_row_bytes != w.cards[0].gu_row_bytes || g.gu_n_in != w.cards[0].gu_n_in ||
                      g.dn_n_out != w.cards[0].dn_n_out || g.dn_type_bytes != w.cards[0].dn_type_bytes)) {
            why = "card 0 and card " + std::to_string(c) + " are not the same layer: " +
                  std::to_string(w.cards[0].gu_row_bytes) + " bytes a gate row against " +
                  std::to_string(g.gu_row_bytes);
            return false;
        }
        const std::size_t half = (std::size_t) (g.ff1 - g.ff0) * g.gu_row_bytes;
        const std::size_t rb_dn = ((std::size_t) (g.ff1 - g.ff0) / 32) * g.dn_type_bytes;
        if (g.gu_stride != 2 * half || g.dn_stride != (std::size_t) g.dn_n_out * rb_dn) {
            why = "card " + std::to_string(c) + " seats layer " + std::to_string(layer) + " as " +
                  std::to_string(g.gu_stride) + " + " + std::to_string(g.dn_stride) + " bytes and its FF slice [" +
                  std::to_string(g.ff0) + ", " + std::to_string(g.ff1) + ") cuts " + std::to_string(2 * half) +
                  " + " + std::to_string((std::size_t) g.dn_n_out * rb_dn);
            return false;
        }
        w.cards[(size_t) c] = g;
        w.ffn += g.ff1 - g.ff0;
    }
    // The slices, in the order the engine lays an arena row: card order *is* FF order (model.cpp:2071 refuses a card
    // that does not start where the last one ended), so card 0 starts at 0, every card starts where the one before it
    // ended, and the last ends at the width the sum above counted. A gap would mean a range of FF rows nobody seats,
    // and the bank row would then be longer than the arena row while adding to the same total.
    {
        int at = 0;
        std::size_t off = 0;
        for (int c = 0; c < n; ++c) {
            if (w.cards[(size_t) c].ff0 != at) {
                why = "layer " + std::to_string(layer) + ": card " + std::to_string(c) + " holds the FF rows starting at " +
                      std::to_string(w.cards[(size_t) c].ff0) + " and the card before it stopped at " + std::to_string(at) +
                      ", so a bank row and an arena row cannot be the same bytes";
                return false;
            }
            w.seat_off[(size_t) c] = off;
            off += w.cards[(size_t) c].gu_stride + w.cards[(size_t) c].dn_stride;
            at = w.cards[(size_t) c].ff1;
        }
        if (at != w.ffn) {
            why = "layer " + std::to_string(layer) + ": the cards' FF slices stop at " + std::to_string(at) +
                  " and the row was cut at " + std::to_string(w.ffn);
            return false;
        }
    }
    w.gu_row_bytes = w.cards[0].gu_row_bytes;
    w.dn_n_out = w.cards[0].dn_n_out;
    w.dn_type_bytes = w.cards[0].dn_type_bytes;
    w.gu_bytes = 2 * (std::size_t) w.ffn * w.gu_row_bytes;
    w.dn_row_bytes = ((std::size_t) w.ffn / 32) * w.dn_type_bytes;
    w.bytes = w.gu_bytes + (std::size_t) w.dn_n_out * w.dn_row_bytes;
    std::size_t sum = 0;
    for (int c = 0; c < n; ++c) {
        w.seat[(size_t) c] = w.cards[(size_t) c].gu_stride + w.cards[(size_t) c].dn_stride;
        sum += w.seat[(size_t) c];
    }
    w.arena = sum;
    if (!w.bytes || w.bytes != arena_row_bytes) {
        why = "layer " + std::to_string(layer) + " is a bank row of " + std::to_string(w.bytes) + " bytes and an arena "
              "row of " + std::to_string(arena_row_bytes) + ": one byte apart is a different expert, not a smaller one";
        return false;
    }
    detail::State& s = detail::st();
    if (s.layers.size() <= (size_t) layer) {
        s.layers.resize((size_t) layer + 1);
        s.layer_why.resize((size_t) layer + 1);
        s.layer_asked.resize((size_t) layer + 1, 0);
        s.layer_bank.resize((size_t) layer + 1, 0);   // Step 4f: the bank note grows with the layer's other notes
    }
    s.layer_asked[(size_t) layer] = 1;
    s.layer_why[(size_t) layer].clear();
    s.layers[(size_t) layer] = w;
    s.layers[(size_t) layer].ok = true;
    return true;
}

// The same decision, read off the model the run is actually running -- the eight numbers and the two names, taken
// the way engine.cu:2627 takes them for a seat.
inline bool layer_of_model(const Model& m, int layer, std::string& why) {
    CardSlice cs[(size_t) NCARD];
    for (int c = 0; c < NCARD; ++c) {
        const CardW& cw = m.cards[(size_t) c];
        const LayerW& L = cw.L[(size_t) layer];
        const int nf = L.down_e.n_in;
        cs[(size_t) c].ff0 = cw.ff0;
        cs[(size_t) c].ff1 = cw.ff1;
        cs[(size_t) c].gu_row_bytes = L.gu_e.row_bytes;
        cs[(size_t) c].gu_n_in = (std::size_t) L.gu_e.n_in;
        cs[(size_t) c].dn_n_out = (std::size_t) L.down_e.n_out;
        cs[(size_t) c].dn_type_bytes =
            (nf > 0 && nf % 32 == 0) ? ((std::size_t) L.down_e.row_bytes * 32) / (std::size_t) nf : (std::size_t) 0;
        cs[(size_t) c].gu_stride = L.gu_e_stride;
        cs[(size_t) c].dn_stride = L.down_e_stride;
    }
    const char* gname = strata::ds4::gguf::gg_type_name((int) m.cards[0].L[(size_t) layer].gu_e.type);
    const char* dname = strata::ds4::gguf::gg_type_name((int) m.cards[0].L[(size_t) layer].down_e.type);
    std::size_t arena = 0;
    for (int c = 0; c < NCARD; ++c)
        arena += m.cards[(size_t) c].L[(size_t) layer].gu_e_stride + m.cards[(size_t) c].L[(size_t) layer].down_e_stride;
    return layer_setup(layer, cs, NCARD, arena, gname, dname, why);
}

// Describe one layer from the model the run is running, and remember the verdict. A tier boundary calls this while
// it builds the geometry it already builds, so the checks are paid once per layer and not once per row; a refusal is
// remembered, because a layer this model cannot describe is not going to become describable between two tokens.
inline void note_layer(const Model& m, int layer) {
    if (!layers_wanted()) return;   // off: the tier never describes a layer it is never going to read from a bank
    if (layer < 0 || layer >= NL) return;
    detail::State& s = detail::st();
    if (s.layers.empty()) {
        s.layers.assign((std::size_t) NL, Wide{});
        s.layer_why.assign((std::size_t) NL, std::string());
        s.layer_asked.assign((std::size_t) NL, 0);
        s.layer_bank.assign((std::size_t) NL, 0);
    }
    if (s.layer_asked[(size_t) layer]) return;
    s.layer_asked[(size_t) layer] = 1;
    std::string lw;
    if (!layer_of_model(m, layer, lw)) s.layer_why[(size_t) layer] = lw;
}

// The table this header reads. The engine hands its own over at the load boundary; a desk run hands over one it built.
inline void use_ledger(const l4cat::Ledger* L) { detail::ledger_slot().store(L, std::memory_order_release); }

// Hand the ledger over, but only to a run that opened one of the two doors. engine.cu's load boundary calls this
// rather than use_ledger() so the gate lives in exactly one place -- and so a desk run can execute the very line a
// boot executes instead of a copy of it.
inline void arm(const l4cat::Ledger* L) {
    if (!armed()) return;
    use_ledger(L);
    // The memo's tables are made here and not on the first ask, because every reader that wants an answer without a
    // lock -- the prewarm's fan-out, the burst's read-ahead -- has to be able to tell "nobody has decided yet" from
    // "the table does not exist yet", and both of those answers come back as 0.
    detail::ensure_rows();
}

// Has a table ever been handed over? A desk run asks, because "the knob was off, so nobody pointed" is a fact it
// intends to check and not a comment.
inline bool has_ledger() { return detail::ledger_slot().load(std::memory_order_acquire) != nullptr; }

// Step 5a: which table that is. A reload asks this before it swaps anything, so its one line can say "512 rows of 24,576
// became 1,024" instead of only what the new table happens to answer. With the reload door open this is the *fallback*
// table (generation 0); the reads go through l4cat::Guard and the generation slot, which is what they were decided on.
inline const l4cat::Ledger* pointed_ledger() { return detail::ledger_slot().load(std::memory_order_acquire); }

// The counts, and the one line that says them. Off, neither says nor prints anything.
inline const Counts& counts() { return detail::st().c; }

// A copy taken under the same mutex the fill writes under, so a caller that wants to measure one call can hold a
// reading of the ledger without racing the row that is being copied.
inline Counts snapshot() {
    std::lock_guard<std::mutex> lk(detail::st().mu);
    return detail::st().c;
}

// What one call moved: the difference between two readings, field by field. Nothing here clamps at zero -- if a
// difference ever went negative the ledger itself broke, and a clamp is how that fact stops being visible.
inline Counts since(const Counts& now, const Counts& base) {
    Counts d;
    d.rows = now.rows - base.rows;
    d.bytes = now.bytes - base.bytes;
    d.slices = now.slices - base.slices;
    d.pread_ms = now.pread_ms - base.pread_ms;
    d.banks = now.banks - base.banks;
    d.gguf = now.gguf - base.gguf;
    d.no_entry = now.no_entry - base.no_entry;
    d.archive = now.archive - base.archive;
    d.width = now.width - base.width;
    d.name = now.name - base.name;
    d.open = now.open - base.open;
    d.delta = now.delta - base.delta;
    d.crc = now.crc - base.crc;
    return d;
}

// Everything the rate limiter watches: any of the columns moving is a thing that happened.
inline long long moved(const Counts& c) {
    return c.rows + c.slices + c.gguf + c.no_entry + c.archive + c.width + c.name + c.open + c.delta + c.crc;
}

// The one line, spelled once. Every column is a figure a Gate C line reads, so both the running ledger and a single
// call's difference print through this: a field added here is in both, and a field renamed there cannot drift.
inline void say_fields(const char* at, const Counts& c) {
    std::fprintf(stderr,
                 "fnx: l4fill: %s: %lld row(s) and %.2f MiB gathered out of .bank128 in %lld ms (%lld bank file(s) "
                 "opened, %lld slice(s)); GGUF answered %lld, refused no entry %lld, archive %lld, width %lld, "
                 "names %lld, open %lld, delta %lld, crc %lld\n",
                 at ? at : "count", c.rows, (double) c.bytes / 1048576.0, c.pread_ms, c.banks, c.slices, c.gguf,
                 c.no_entry, c.archive, c.width, c.name, c.open, c.delta, c.crc);
}

inline void say(const char* at) {
    if (!on()) return;   // off: the tier never came here, and if it did, it has nothing to report
    say_fields(at, detail::st().c);
}

// Print at most once every five seconds, and only when something new happened. A refill boundary runs between two
// tokens, and a line per boundary would bury the run in its own bookkeeping. This is the wrong tool for a batch: a
// promote restores a few hundred rows inside one second, so the only line its own rate-limited say gets is the one
// printed on the first row (run/20261223-125426 printed "GGUF answered 2, refused no entry 1" for a 127-row and a
// 254-row hand-back). The batch asks for its own line below, and this one keeps the boundary quiet.
inline void say_if_moved(const char* at) {
    if (!on()) return;
    std::lock_guard<std::mutex> lk(detail::st().mu);
    detail::State& s = detail::st();
    const long long moved_now = moved(s.c);
    if (moved_now == s.last_say_rows) return;
    const long long now = detail::now_ms();
    if (s.last_say_rows >= 0 && now - s.last_say_ms < 5000) return;
    s.last_say_rows = moved_now;
    s.last_say_ms = now;
    say_fields(at, s.c);
}

// One line about one call: the same twelve columns, read as the difference between the ledger the caller took before
// the batch and the ledger it stands at now. Not rate limited, because a batch is one event and its number is the
// whole batch -- which is what a Gate C line has to be able to read ("this promote answered N rows out of a bank,
// the rest out of the model's mapping, refused these for these reasons"). The caller hands over the door that asked,
// because there are two of them now: the arena's fill answers to FNX_L4_BANK_FILL and the prompt's streamed slot to
// FNX_L4_PF_BANK, and a run that opens only the second one still has to be able to say what its passes read
// (defaulting to the arena's door keeps promote, refill and idle fill speaking exactly when they always did). It
// leaves the limiter's witness where this call actually stands, so the boundary line does not repeat it.
inline void say_since(const char* at, const Counts& base, bool asked = on()) {
    if (!asked) return;   // a door that never asked the banks has nothing to report
    std::lock_guard<std::mutex> lk(detail::st().mu);
    detail::State& s = detail::st();
    say_fields(at, since(s.c, base));
    s.last_say_rows = moved(s.c);
    s.last_say_ms = detail::now_ms();
}

// Open one bank for the arena, once per file, and remember a refusal the way engine.cu:1925 does for the
// graduation's: a vector of pointers, so a Reader never moves while a row is pointing into it.
inline detail::Bank* bank_open(const std::string& path, std::string& why) {
    detail::State& s = detail::st();
    for (std::size_t k = 0; k < s.banks.size(); ++k) {
        detail::Bank* b = s.banks[k].get();
        if (b->path != path) continue;
        if (!b->rd) {
            why = "the bank was refused earlier, and a bank is opened once per run";
            return nullptr;
        }
        return b;
    }
    std::unique_ptr<detail::Bank> made(new detail::Bank());
    made->path = path;
    made->rd.reset(new book::Reader());
    if (!made->rd->open(path, why)) {
        made->rd.reset();
        s.banks.push_back(std::move(made));   // a file that will not open refuses rows, and says so once per run
        return nullptr;
    }
    ident_of_lease(*made->rd, made->id);   // 5a: who this file is, for the next generation to compare against
    detail::Bank* raw = made.get();
    s.banks.push_back(std::move(made));
    ++s.c.banks;
    return raw;
}

// Decide one absolute row: the table, the gate, the open, the length and the names. Permanent either way, so a
// boundary pays at most one decision per row for the rest of the run.
//
// `route` is the request being served. It changes the sentence and not the answer: an nvme asset is allowed on both
// the decode answer and the prompt batch, and an hdd one is refused on both (tier_catalog.hpp:111-134), so one memo
// answers the arena and the streamed slot. `count` says whether this caller has to report the refusal: a row's two
// cards are asked back to back, and a row is one row, so the caller marks the first ask of each row.
inline const detail::Ent* decide(int layer, long long expert, std::string& why, unsigned char route, bool count) {
    detail::State& s = detail::st();
    if (layer < 0 || layer >= NL || expert < 0 || expert >= NEXP) return nullptr;
    const long long g = (long long) layer * NEXP + expert;
    detail::ensure_rows();
    detail::Ent& e = s.rows[(std::size_t) g];
    const unsigned char was = s.row_state[(std::size_t) g].load(std::memory_order_relaxed);
    if (was) {
        if (was == 1) return &e;
        // Refused before, by this call or by one that ran earlier. The fallback is this call's own -- the row still
        // goes to the model's mapping here, for these bytes -- so the reason is kept with the decision.
        if (count) bump(s.c, e.why);
        return nullptr;
    }

    // A layer nobody described is not a refusal and not a decision either: the tier asks about rows in whatever
    // order the profile names them, and a boundary that built no geometry for a layer has simply not looked at it.
    // Answering "the GGUF" there would be a promise this run never earned, and it would stick for the rest of the run.
    if (s.layers.empty() || !s.layer_asked[(std::size_t) layer]) return nullptr;
    if (!s.layers[(std::size_t) layer].ok) {
        e.why = WhyWidth;
        s.row_state[(std::size_t) g].store(2, std::memory_order_release);
        if (count) bump(s.c, WhyWidth);
        why = s.layers.empty() || (std::size_t) layer >= s.layer_why.size()
                  ? std::string("layer " + std::to_string(layer) + " was never described to the arena fill")
                  : s.layer_why[(std::size_t) layer];
        return nullptr;
    }
    const Wide& w = s.layers[(std::size_t) layer];

    // Step 5a: ask for the table that is current *now*. With FNX_L4_CATALOG_RELOAD off -- the default, and every run
    // a Gate C compares against -- this is one relaxed load that answers null and the pointer the load boundary handed
    // over, exactly the two lines this function had before a generation existed. With it on, the guard holds one
    // generation pinned for the length of the decision, so the table underneath the asset record cannot be deleted by
    // a reload halfway through reading it.
    l4cat::Guard tab;
    tab.take(detail::ledger_slot().load(std::memory_order_acquire));
    const l4cat::Ledger* Lp = tab.get();
    if (!Lp || !Lp->opened()) {
        e.why = WhyNoEntry;
        s.row_state[(std::size_t) g].store(2, std::memory_order_release);
        if (count) bump(s.c, WhyNoEntry);
        why = "no ledger was handed to the arena fill";
        return nullptr;
    }
    const l4cat::Ledger& L = *Lp;
    const l4cat::Answer* a = L.answer(g);
    if (!a || !a->bank || !a->present) {
        e.why = WhyNoEntry;
        s.row_state[(std::size_t) g].store(2, std::memory_order_release);
        if (count) bump(s.c, WhyNoEntry);
        why = a && a->bank ? "the ledger's payload is not at the size it recorded"
                           : "the ledger leaves this row to the model's own file";
        return nullptr;
    }
    std::string gate;
    if (!L.route_ok(g, route, false, gate)) {
        e.why = WhyArchive;
        s.row_state[(std::size_t) g].store(2, std::memory_order_release);
        if (count) bump(s.c, WhyArchive);
        why = gate;
        return nullptr;
    }
    const tier::Asset* rec = L.asset_of(*a);
    if (!rec) {
        e.why = WhyOpen;
        s.row_state[(std::size_t) g].store(2, std::memory_order_release);
        if (count) bump(s.c, WhyOpen);
        why = "the table names an asset this catalog no longer holds";
        return nullptr;
    }
    std::string path, e2;
    if (!book::resolve_ref(rec->path_knob, path, e2)) {
        e.why = WhyOpen;
        s.row_state[(std::size_t) g].store(2, std::memory_order_release);
        if (count) bump(s.c, WhyOpen);
        why = path + ": " + e2;
        return nullptr;
    }
    detail::Bank* bk = bank_open(path, e2);
    if (!bk) {
        e.why = WhyOpen;
        s.row_state[(std::size_t) g].store(2, std::memory_order_release);
        if (count) bump(s.c, WhyOpen);
        why = path + ": " + e2;   // bank_open() counted this: one refusal counted once, whoever found it
        return nullptr;
    }
    const book::Idx& idx = bk->rd->index();
    if (book::delta_tag(idx.tag)) {
        e.why = WhyDelta;
        s.row_state[(std::size_t) g].store(2, std::memory_order_release);
        if (count) bump(s.c, WhyDelta);
        why = path + " holds " + std::string(book::tag_name(idx.tag)) +
              " bytes, which add onto a base: the arena fills whole rows";
        return nullptr;
    }
    const book::Row* rr = nullptr;
    for (std::size_t k = 0; k < idx.rows.size(); ++k) {
        if (idx.rows[k].row_id == a->row_id) {
            rr = &idx.rows[k];
            break;
        }
    }
    if (!rr) {
        e.why = WhyWidth;
        s.row_state[(std::size_t) g].store(2, std::memory_order_release);
        if (count) bump(s.c, WhyWidth);
        why = path + " answers no row " + std::to_string(a->row_id);
        return nullptr;
    }
    if (rr->bytes != w.bytes) {
        e.why = WhyWidth;
        s.row_state[(std::size_t) g].store(2, std::memory_order_release);
        if (count) bump(s.c, WhyWidth);
        why = path + " row " + std::to_string(a->row_id) + " is " + std::to_string(rr->bytes) + " bytes and layer " +
              std::to_string(layer) + " is a row of " + std::to_string(w.bytes) + " at the FF width " +
              std::to_string(w.ffn) + ": a bank is read for the row it was cut for and not for one that looks close";
        return nullptr;
    }
    if (rr->dtype != w.gu_name || (!rr->quant.empty() && rr->quant != w.dn_name)) {
        e.why = WhyName;
        s.row_state[(std::size_t) g].store(2, std::memory_order_release);
        if (count) bump(s.c, WhyName);
        why = path + " row " + std::to_string(a->row_id) + " says " + rr->dtype +
              (rr->quant.empty() ? "" : (" / " + rr->quant)) + " and layer " + std::to_string(layer) + " is " +
              std::string(w.gu_name) + " and " + std::string(w.dn_name) + ": a bank whose payload ggml would name "
              "differently is another model's weights, not this one's at another width";
        return nullptr;
    }
    e.row_id = a->row_id;
    e.bytes = rr->bytes;
    e.bk = bk;
    e.rd = bk->rd.get();   // the lease is this one, and a fill pins it by reference count from here on
    // Published last, and with release ordering. The four fields above are exactly what a caller that never takes this
    // lock reads next -- the read-ahead in a prompt pass, the burst in a refill -- and nothing here is written again
    // for this row, which is what makes acquire on the state enough to carry them.
    s.row_state[(std::size_t) g].store(1, std::memory_order_release);
    return &e;
}

// The memo, read without deciding anything and without the lock: 1 means an earlier ask already found a bank that
// answers this row at this model's width. Both doors read it the same way, so a caller that only wants to know
// whether a row may be left cold pays one atomic load -- no stat, no lease, and no waiting behind the thread that
// happens to be inside a refill. Step 4e took the lock out because this is asked once per streamed piece, from
// inside the prewarm's own fan-out (src/l2_pf.cu:2085) and from every burst (src/l2_banks.cu:1219), where one mutex
// turned a parallel read-ahead back into a serial one.
inline bool memo_answers(int layer, long long expert) {
    return detail::memo((long long) layer * NEXP + expert) == 1;
}

// The payload behind that promise, also read without a lock: nullptr until a decision has said a bank answers this
// row, and after that the lease and the row id it named -- carried by the same release/acquire pair as the state.
// nullptr for a layer nobody described, which is exactly the row nobody has promised anything about.
inline const detail::Ent* published(int layer, long long expert) {
    if (layer < 0 || layer >= NL || expert < 0 || expert >= NEXP) return nullptr;
    const long long g = (long long) layer * NEXP + expert;
    if (detail::memo(g) != 1) return nullptr;
    const detail::Ent& e = detail::st().rows[(size_t) g];
    return e.rd ? &e : nullptr;
}

// Step 4e: ask the drive for a bank row before the copy that wants it, and hand its pages back afterwards. Both are
// lock-free for the reason above, and both are a request rather than a promise: a read-ahead nobody answered costs
// the drive a little and costs the run no byte, and a hand-back costs a re-read at worst on pages that are, behind a
// read-only file, always clean. Off -- neither door open -- they return before they look at a table.
inline bool warm_row(int layer, long long expert) {
    if (!armed()) return false;
    const detail::Ent* e = published(layer, expert);
    if (!e) return false;
    detail::Lease lease;   // 5a: this lease may be on its way back to the drive; an advise nobody issued costs nothing
    if (!lease.hold(e->bk)) return false;
    const book::Reader* rd = lease.reader();
    return rd && rd->warm_row(e->row_id);
}

// The same span handed back. Only asked for when the run already has FNX_ZB_DRAIN's policy turned on -- see
// Model::zb_drain_wanted() at src/model.hpp:336, which is the rule the model's own mapping obeys for the same bytes.
inline bool drain_row(int layer, long long expert) {
    if (!armed()) return false;
    const detail::Ent* e = published(layer, expert);
    if (!e) return false;
    detail::Lease lease;   // 5a: same rule as warm_row(): a hand-back nobody issued costs nothing at all
    if (!lease.hold(e->bk)) return false;
    const book::Reader* rd = lease.reader();
    return rd && rd->cool_row(e->row_id);
}

// What one run of rows cost the page cache, in the two figures a Gate C can check: how many advise calls it took,
// and how many rows and bytes those calls covered. The pair is the point -- a run that answers in one call per bank
// file is the fix, and a run that answers in one call per row is the regression, and "the same rows, a twentieth of
// the syscalls" is exactly the sentence a test and a log line can both agree on.
struct RunAdvice {
    int calls = 0;         // fadvise calls this run issued
    long long rows = 0;    // rows of the run those spans cover
    long long bytes = 0;   // ... and the payload bytes they name
};

// Step 4f: warm, or hand back, a run of consecutive rows as spans. Rows nobody has decided about are skipped exactly
// as warm_row() and drain_row() skip them, so a first pass behaves as it always did and a later one gets the
// read-ahead it has earned. A run never spans two files: rows of one bank are contiguous in it (the cut writes one
// payload in row order), so consecutive rows extend the range, and a row that lands in the next bank closes one span
// and opens another. A hole in the middle -- a row the ledger leaves to the model's own file -- closes the span too,
// so an advise never names a byte this run has no claim on.
//
// Off, this returns before it looks at a table, like everything else here: no lease, no fd, no syscall.
inline RunAdvice advise_run(int layer, long long first_expert, int n, bool warm) {
    RunAdvice r;
    if (!armed()) return r;
    if (layer < 0 || layer >= NL || n <= 0) return r;
    long long e = first_expert;
    if (e < 0) { n += (int) e; e = 0; }
    if (e + n > NEXP) n = (int) (NEXP - e);
    if (n <= 0) return r;

    // 5a: the run's span is issued against a lease, not a raw pointer, so a reload that retires this file while the
    // run is walking it cannot take the descriptor out from under the fadvise. The pin is per span, not per row: a run
    // over one bank is one reference and one syscall, which is the whole point of Step 4f.
    detail::Bank* cur = nullptr;
    long long off = 0;
    std::size_t len = 0;
    auto flush = [&]() {
        if (!cur) return;
        book::Reader* rd = (cur->rd) ? cur->rd.get() : nullptr;
        if (rd) {
            if (warm) rd->warm_span((off_t) off, len);
            else rd->cool_span((off_t) off, len);
            ++r.calls;
        }
        detail::ref_drop(cur->refs);   // the span is out the door: this lease is not ours any more
        cur = nullptr;
        off = 0;
        len = 0;
    };
    for (int k = 0; k < n; ++k) {
        const detail::Ent* ent = published(layer, e + k);   // lock-free: the memo, and the lease it published
        if (!ent || !ent->bk || !ent->rd) { flush(); continue; }
        const book::Row* row = ent->rd->row_span(ent->row_id);
        if (!row || row->bytes == 0) { flush(); continue; }
        if (cur && ent->bk == cur && (unsigned long long) off + len == row->off_in_bank) {
            len += row->bytes;
            ++r.rows;
            r.bytes += (long long) row->bytes;
            continue;
        }
        flush();
        if (!detail::ref_pin(ent->bk->refs)) continue;   // retired between the memo and here: nothing lost, nothing read
        cur = ent->bk;
        off = (long long) row->off_in_bank;
        len = row->bytes;
        ++r.rows;
        r.bytes += (long long) row->bytes;
    }
    flush();
    return r;
}

inline RunAdvice warm_run(int layer, long long first_expert, int n) {
    return advise_run(layer, first_expert, n, true);
}

inline RunAdvice cool_run(int layer, long long first_expert, int n) {
    return advise_run(layer, first_expert, n, false);
}

// The cached answer for one row, asked without opening anything. True only when an earlier decision already said the
// bank answers it; a row nobody has decided about answers false, which is exactly what a read-ahead wants. The burst
// that warms the page cache for a row asks this first, because warming a row a bank is going to answer spends page
// cache on bytes nobody re-reads -- and page cache is the same RAM the model's own tables live in.
inline bool decided_bank(int layer, long long expert) {
    return on() && memo_answers(layer, expert);
}

// The prompt path's "may I leave this row cold?", asked before the pages of a row are brought in. Warming a row a
// bank is about to hand over spends the same RAM the model's own tables live in, and the answer is only trustworthy
// once some ask has decided it -- an undecided row is warmed exactly as it was before Step 4c. Off with the knob, so
// a run that never opens this door never claims a row cold.
inline bool pf_decided_bank(int layer, long long expert) {
    return pf_on() && memo_answers(layer, expert);
}

// Step 4f: does this layer have any row the ledger points at a present cut bank? A pass asks this before it decides
// whether to spread a layer's bank reads over threads, because the answer for 47 of this model's 48 layers is "no",
// and spawning readers for a layer whose rows all come out of the model's mapping is a cost with no byte behind it.
//
// It is a hint, not a promise: a bank the ledger points at can still be refused row by row for its width, its names
// or its tier, and those refusals are counted where they always were. The only thing the note decides is whether
// this pass spreads a layer's reads at all.
//
// The scan is 512 lookups in a table that does not change after the ledger opened, so it is done at most once per
// layer and remembered next to the layer's other notes. It opens nothing, stats nothing and counts nothing: the
// twelve columns stay the ledger of bytes that moved, exactly as answers() keeps them for a pricing walk. A ledger
// that never opened, and a run that described no layers, answer "no" without looking.
inline bool layer_has_banks(int layer) {
    if (!armed()) return false;
    if (layer < 0 || layer >= NL) return false;
    detail::State& s = detail::st();
    if (s.layer_bank.size() <= (size_t) layer) return false;   // nobody described this layer: nothing to say about it
    {
        std::lock_guard<std::mutex> lk(s.mu);
        const unsigned char noted = s.layer_bank[(size_t) layer];
        if (noted) return noted == 2;
    }
    // 5a: the current generation, pinned for the length of the scan. Off, the guard is one relaxed load and the
    // pointer the load boundary handed over; the 512 lookups below are the same lookups they always were.
    l4cat::Guard tab;
    tab.take(detail::ledger_slot().load(std::memory_order_acquire));
    const l4cat::Ledger* Lp = tab.get();
    unsigned char note = 1;
    if (Lp && Lp->opened()) {
        for (long long x = 0; x < NEXP; ++x) {
            const l4cat::Answer* a = Lp->answer((long long) layer * NEXP + x);
            if (a && a->bank && a->present) {
                note = 2;
                break;
            }
        }
    }
    std::lock_guard<std::mutex> lk(s.mu);
    s.layer_bank[(size_t) layer] = note;   // two threads may compute it: they compute the same byte
    return note == 2;
}

// The question the demote's pricing asks before it drops a row: would a cut bank answer this row, so the row can go
// clean and cost the host no park block at all? Same memo decide() keeps, so a pricing walk pays at most one
// decision per row for the rest of the run and opens each bank file once (engine.cu:1863-1874's one lease per file).
//
// Asking must not *report*. The twelve columns say() prints are the ledger of what happened to bytes that moved; a
// walk over 2,934 resident rows would otherwise count thousands of refusals that never cost a byte, and Gate C's one
// line would stop meaning "what the arena fill actually did". So every column is put back exactly as it was, with one
// exception: the bank files this probe really opened stay counted, because opening them is a resource the run spent.
// A refusal stays a memo, which is what the rest of this header already does -- the row goes to the GGUF afterwards
// and says so in the GGUF column when a byte of it really moves.
//
// Off -- FNX_L4_BANK_FILL unset, or FNX_L4_CATALOG with no table behind it -- this answers false before it looks at
// anything, so the pricing that has always run is the pricing that runs.
inline bool answers(int layer, long long expert, std::string& why) {
    if (!on()) return false;
    if (layer < 0 || layer >= NL || expert < 0 || expert >= NEXP) return false;
    std::lock_guard<std::mutex> lk(detail::st().mu);
    detail::State& s = detail::st();
    const Counts before = s.c;
    const bool ok = decide(layer, expert, why, (unsigned char) tier::RouteDecodeHot, true) != nullptr;
    const long long opened = s.c.banks;
    s.c = before;
    s.c.banks = opened;
    return ok;
}

// A refusal, counted the way every refusal in this header is counted: once per row, on the ask that called the row
// fresh, and never twice for its two cards. Off the decision lock the read runs, so this takes the lock itself.
inline void count_refusal(detail::State& s, bool fresh, unsigned char why) {
    std::lock_guard<std::mutex> lk(s.mu);
    if (!fresh) return;
    ++s.c.gguf;
    bump(s.c, why);
}

// The body both roads share: one pread of the row (shared by every card of it, so a two-card run reads the row
// once) and the gather that cuts this card's slice out of it. False means "the model's own mapping answers this row
// after all", and the caller's existing path is exactly what it was before this header existed.
//
// Every column counts rows, not asks, and it counts them on the first ask of a row: a row's cards are asked back to
// back, which is the same adjacency a row's scratch bucket already relies on. A row the bank refused is a row the
// model's mapping answered, so the GGUF column and the reason column move together and `rows + the reason columns`
// is the number of rows one call looked at. run/20261223-134504 could not add up: its GGUF column held card slices
// (twice the rows) and its reasons missed every row an earlier call had refused, so 126 of the 2,934 rows a promote
// restored belonged to no column at all. The one exception left is a row in a layer nobody described -- decide()
// refuses to answer for that, counts nothing, and says why below. Neither door can reach it as it stands
// (src/l2_pf.cu:1536 and src/l2_banks.cu:367 describe every layer before they ask, and src/l2_offload.cu:4322
// describes each layer it builds geometry for), and if one ever did, the GGUF column would move alone and the
// per-line identity a Gate C reads would say so out loud instead of hiding it.
//
// Step 4e split this body in three, because until now it held the decision lock across all of it:
//
//   the short lease  the memo, the decision, and the six numbers the read needs -- no byte moves in here;
//   the long part    one pread into this row's scratch bucket, and the gather out of it, with no lock on the read;
//   the ledger       the counters, back on the short lock.
//
// run/20261223-200751 is what that cost: a 48-bank hand-back read 254 MiB of bank rows at 163 MiB/s with one row in
// flight at a time, and the two read-aheads that could have covered for it -- src/l2_pf.cu:2085's prewarm and
// src/l2_banks.cu:1219's burst -- both stepped around the rows a bank was going to answer, so the drive never saw
// more than one request and the rows arrived cold. Rows hashed into one of detail::SLOTS buckets now: the two cards
// of one row still share one read, two different rows are read by two different threads at the same time, and a
// bucket that lost its row to a collision costs one re-read of a row and nothing else. The counters do not move with
// the buckets -- see the ledger block at the end of the body -- they move with rows, which is what every Gate C line
// reads back. POSIX pread on a read-only fd is safe from any number of threads (bank128.hpp:1444 keeps no state
// across a read), and a reader's row table is loaded at open and never written again.
inline bool fill_slices(int layer, long long expert, const int* cards, char* const* dsts,
                        const std::size_t* needs, int n, std::string& why, unsigned char route, bool gate,
                        bool row_unit) {
    if (!gate) return false;   // off: no table read, no bank opened, no scratch grown, no word said
    if (n <= 0) return false;
    if (layer < 0 || layer >= NL || expert < 0 || expert >= NEXP) return false;
    detail::State& s = detail::st();
    const long long g = (long long) layer * NEXP + expert;

    // ---- the short lease.
    // 5a: the epoch is read here, before anything is decided, so a reload that runs while this row is being filled
    // leaves the scratch stamped with the older one (see detail::table_epoch()).
    const unsigned long long epoch = detail::table_epoch().load(std::memory_order_acquire);
    bool fresh = false;
    detail::Slot* slot = nullptr;
    book::Reader* rd = nullptr;
    detail::Lease lease;   // 5a: pinned inside the short lease, dropped on every way out, held across the pread
    long long row_id = -1;
    std::size_t row_bytes = 0;
    Wide wd;
    {
        std::lock_guard<std::mutex> lk(s.mu);
        // Who owns the row's one line in the ledger. A single-slice door keeps the rule it has always had: the row's
        // first ask is the one whose predecessor was another row, remembered in last_asked, because the arena asks a
        // row's two cards back to back from one thread. A row-unit door says so instead -- this call IS that row's
        // ask, once, whatever another thread said in between. Step 4f needs the second rule: the prompt path now
        // reads a window's rows on several threads, and a global "who was asked last" cannot tell two cards of one
        // row from two cards of two rows when a third thread spoke between them. rows + gguf == streamed is a figure
        // a Gate C reads back, so the count has to hold on the interleaving and not only on the tidy order.
        fresh = row_unit || s.last_asked != g;
        if (!row_unit) s.last_asked = g;
        // A caller that cannot name the card it is filling used to be answered with a bare false, and that silence is
        // what hid Step 4c's first shape: src/l2_pf.cu built its streamed pieces with `card` left at -1, so every ask
        // of run/20261223-160836's s4pon went back uncounted and the pass said "l4fill: prefill: 0 row(s) ... GGUF
        // answered 0" for 49,016 rows. The row does go to the model's mapping after this, so it belongs in the GGUF
        // column, and the width column names which of the two the caller lost. Off above, still nothing counted.
        bool bad_dst = false;
        bool bad_card = false;
        int lost_card = -1;
        for (int i = 0; i < n; ++i)
            if (!dsts[i]) {
                bad_dst = true;
                break;
            }
        for (int i = 0; i < n; ++i)
            if (cards[i] < 0 || cards[i] >= NCARD) {
                bad_card = true;
                lost_card = cards[i];
                break;
            }
        if (bad_dst || bad_card) {
            if (fresh) {
                ++s.c.gguf;
                bump(s.c, WhyWidth);
            }
            why = bad_dst
                      ? "the ask had no destination to gather into"
                      : ("the ask named card " + std::to_string(lost_card) + ", and this run has " +
                         std::to_string(NCARD));
            return false;
        }
        std::string w;
        const detail::Ent* e = decide(layer, expert, w, route, fresh);
        if (!e) {
            if (fresh) ++s.c.gguf;   // rows that went to the model's mapping after all
            if (!w.empty()) why = w;
            return false;
        }
        const Wide& seen = s.layers[(size_t) layer];
        for (int i = 0; i < n; ++i) {
            if (needs[i] >= seen.seat[(size_t) cards[i]]) continue;
            if (fresh) { ++s.c.gguf; bump(s.c, WhyWidth); }
            why = "card " + std::to_string(cards[i]) + " was handed " + std::to_string(needs[i]) +
                  " bytes for a slice of " + std::to_string(seen.seat[(size_t) cards[i]]);
            return false;
        }
        if (!e->rd) {
            if (fresh) { ++s.c.gguf; bump(s.c, WhyOpen); }
            why = "the bank this row was decided on is no longer open";
            return false;
        }
        wd = seen;   // copied, not borrowed: a reference here would outlive a note_layer() that hands the layer a Wide
        rd = e->rd;
        row_id = e->row_id;
        row_bytes = wd.bytes;
        slot = &s.slots[(size_t) (g % detail::SLOTS)];
        // Step 5a: take the reference before the lock goes, so a reload that retires this file cannot hand the
        // descriptor back under the pread that is about to run. A lease that will not pin is one already on its way
        // out of service: the row goes to the model's own mapping, counted in the same column that refuses a lease
        // that is no longer open -- the answer is the same row, from a file that certainly exists.
        if (!lease.hold(e->bk)) {
            if (fresh) { ++s.c.gguf; bump(s.c, WhyOpen); }
            why = "the bank this row was decided on is being retired, and its next read belongs to the new table";
            return false;
        }
    }

    // ---- the long part, off the decision lock.
    bool read_it = false;
    std::size_t got = 0;
    long long spent = 0;
    {
        std::lock_guard<std::mutex> lk(slot->mu);
        if (slot->held != g || slot->held_epoch != epoch) {
            if (slot->wide.size() < row_bytes) slot->wide.resize(row_bytes);
            std::string err;
            const long long t0 = detail::now_ms();
            const bool ok = rd->read_row(row_id, (char*) slot->wide.data(), row_bytes, got, err);
            spent = detail::now_ms() - t0;
            if (!ok) {
                count_refusal(s, fresh, WhyCrc);
                why = err;
                return false;
            }
            if (got != row_bytes) {
                count_refusal(s, fresh, WhyCrc);
                why = "the bank answered " + std::to_string(got) + " bytes of a row of " + std::to_string(row_bytes);
                return false;
            }
            slot->held = g;
            slot->held_epoch = epoch;   // 5a: the bytes in this line answer the table that stood here when we read
            read_it = true;
        }
        for (int i = 0; i < n; ++i)
            gather_into(wd, cards[i], (const unsigned char*) slot->wide.data(), (unsigned char*) dsts[i]);
    }

    // ---- the ledger, back on the short lock: counters only, so a 15 ms read never holds up another thread's row.
    //
    // The row is the unit, and `fresh` is the row-level event: the first ask of a row is its first card, and the
    // second card follows behind it. Counting there rather than on "the scratch line lost this row" is what keeps
    // `rows + the reason columns` the number of rows this call looked at, and Step 4e makes it hold independently of
    // the buckets: a row whose bucket still holds it from an earlier call costs no pread and is still one row this
    // call answered out of a bank, exactly as it was when one line for the whole process made that a re-read. The
    // milliseconds stay with the preads that actually ran, so a second hand-back of the same rows says "N row(s) ...
    // in 0 ms", which is the truth about the drive and not a lost count.
    {
        std::lock_guard<std::mutex> lk(s.mu);
        if (fresh) ++s.c.rows;
        if (read_it) s.c.pread_ms += spent;
        s.c.slices += n;
        for (int i = 0; i < n; ++i) s.c.bytes += wd.seat[(size_t) cards[i]];
    }
    return true;
}

// The one-slice doors keep the shape they have always had: one card, and the row's first ask guessed from the row
// that was asked before it. The arena's refill and every desk test come through here.
inline bool fill_into(int layer, long long expert, int card, char* dst, std::size_t need, std::string& why,
                      unsigned char route, bool gate) {
    return fill_slices(layer, expert, &card, &dst, &need, 1, why, route, gate, false);
}

// The prompt path's row door (Step 4f): the row a window is reading, asked once, with every card slice it owns. A
// bank row is one pread, so the two -- or however many this run has -- gathers come out of the one read, and the
// ledger sees one row for the one row the pass is filling. The row is answered by the bank whole or not at all: a
// slice the caller mis-sized refuses the whole row, and every piece of it then takes the file road, which is the
// only way `rows + gguf == streamed` can mean what it says when several threads are filling at once.
inline bool fill_pf_row_slices(int layer, long long expert, const int* cards, char* const* dsts,
                               const std::size_t* needs, int n, std::string& why) {
    return fill_slices(layer, expert, cards, dsts, needs, n, why, (unsigned char) tier::RoutePrefillBatch, pf_on(),
                       true);
}

// The arena's own road (Step 4b): a row demoted out of the arena comes back on the decode answer's route.
inline bool fill_card(int layer, long long expert, int card, char* dst, std::size_t need, std::string& why) {
    return fill_into(layer, expert, card, dst, need, why, (unsigned char) tier::RouteDecodeHot, on());
}

// The prompt path's road (Step 4c): a streamed row comes into the page-locked line the pass is filling, on the
// batch's own route. FNX_L4_PF_BANK off returns on its first line, so the cold pool's geometry cuts that row out of
// the model's mapping exactly as it did before this call existed -- same bytes, same strided walk, same page cache.
// Whether the ask is worth making at all is the caller's test (src/l2_pf.cu:1990), and the two roads hand over the
// same bytes: tools/l4_bank_fill_test.cpp compares them row for row at the arena's width and the slot's.
inline bool fill_pf_row(int layer, long long expert, int card, char* dst, std::size_t need, std::string& why) {
    return fill_into(layer, expert, card, dst, need, why, (unsigned char) tier::RoutePrefillBatch, pf_on());
}

// ------------------------------------------------------------------ Step 5a: adopting a generation, and the leases it inherits
//
// What the memo holds is a decision about a *table*: which file answers this row, at what width, through which
// descriptor. A reload changes the table, so every one of those decisions has to be asked again -- not because the
// old answer was wrong, but because the manifest that produced it moved. This is the only place the memo is reset,
// and it happens holding the same mutex every decision is written under, so no window ever sees a row half-decided
// between two tables.
//
// The leases are the other half. A path the new table names, whose file has not moved by dev/ino/size/mtime, is
// carried across without a re-open: a Reader's row table is read at open and never written again, so the lease the
// last generation opened is exactly the lease this one wants, and a re-open would cost an index read for nothing. A
// path the new table does not name, or whose file was replaced underneath the lease, is retired: its descriptor goes
// back as soon as the last reference does (5a-3), immediately when the file was replaced or unlinked, after
// FNX_L4_READER_IDLE_TTL_S when it is merely unwanted.
//
// The generations are the third half, and they die here too: a retired table whose last reader has left is deleted
// by the same sweep that closes a lease, so one thread is what unwinds both.

struct AdoptNote {
    int decided = 0;      // rows whose decision was thrown away with the old table (the memo, always the whole of it)
    int carried = 0;      // leases the new generation inherited without opening the file again
    int opened = 0;       // descriptors this reload opened. It opens none: the column stays 0 by contract, and a
                          // Gate C reads it as the proof that boot's lazy open survived the swap.
    int retired = 0;      // leases the new generation does not want
    int closed = 0;       // ... of which the descriptor went straight back (replaced, unlinked, or a TTL of 0)
    int deferred = 0;     // paths the new table names that this run has not read a row out of: named, checked, and
                          // deliberately left shut. A reload opens nothing it does not already have open -- see the
                          // loop below -- because boot opens lazily and a reload that opens the whole list costs the
                          // box 11 descriptors, 11 row tables and the page cache behind them (measured:
                          // run/20261224-032246 opened 11 files at gen 0 -> 1 and VmSwap rose by 691,124 kB).
    unsigned long long gen = 0;
};

// Swap the table this header reads and reconcile the pool with it. Called after the new generation is in front of the
// engine, so the only decisions that can land in between are decisions about the new table -- and those are cleared
// by the memo reset below, which is a cost of one re-look per row and never a wrong answer.
inline bool adopt(const l4cat::Ledger* next, unsigned long long gen, AdoptNote& note) {
    detail::State& s = detail::st();
    std::lock_guard<std::mutex> lk(s.mu);
    note.gen = gen;

    // The memo first: from this line on every row asks the new table again. The tables themselves do not move, only
    // their contents, so `rows_ready` stays true and a lock-free reader that reads a 0 gets "nobody has decided yet"
    // -- which is the truth, and not a missing allocation.
    if (s.rows_ready.load(std::memory_order_acquire) && s.row_state) {
        const std::size_t total = (std::size_t) NL * NEXP;
        for (std::size_t k = 0; k < total; ++k) s.row_state[k].store(0, std::memory_order_relaxed);
        if (s.rows.size() == total) std::fill(s.rows.begin(), s.rows.end(), detail::Ent{});
        note.decided = (int) total;
    }
    if (!s.layer_bank.empty())
        std::fill(s.layer_bank.begin(), s.layer_bank.end(), (unsigned char) 0);   // re-asked from the new table
    // `layer_asked` and `layers` stay exactly as they are: the cards' slices and a layer's row width are facts about
    // this model, not about the manifest, and a decision that found "nobody described layer 12" would answer the
    // next ask with the GGUF column moving alone.
    // The scratch lines keep their bytes and lose their claim: each is stamped with the epoch it was cut under, and
    // this bump is what makes a row that moved to a different bank get read again rather than answered out of the
    // previous table's line. Nothing here touches the lines themselves, so a fill in flight never meets a second lock
    // (their own lock and s.mu already cross on a refused read, and an epoch load crosses nothing).
    detail::table_epoch().fetch_add(1, std::memory_order_release);

    // Which files the new table can name (sorted and deduplicated by named_payloads), and who each of them is now.
    const std::vector<std::string> named = next ? next->named_payloads() : std::vector<std::string>();
    auto wants = [&](const std::string& path) {
        return std::binary_search(named.begin(), named.end(), path);
    };

    const long long now = detail::now_ms();
    const long long ttl = idle_ttl_ms();
    std::vector<std::unique_ptr<detail::Bank>> keep;
    for (std::size_t k = 0; k < s.banks.size(); ++k) {
        std::unique_ptr<detail::Bank> b = std::move(s.banks[k]);
        if (!b) continue;
        detail::Ident seen;
        const bool alive = detail::ident_of_path(b->path, seen);
        const bool wanted = wants(b->path);
        if (wanted && b->rd && alive && seen.same(b->id)) {
            ++note.carried;   // the same file, the same descriptor: no re-open, and no window without a lease
            keep.push_back(std::move(b));
            continue;
        }
        ++note.retired;
        b->retired = true;
        b->idle_since = now;
        if (!b->rd) continue;   // a refusal memo: nothing to close, and the next manifest may well bring the file back
        // A file that is gone, replaced, or unlinked is not worth an idle wait -- the working drive's space is what
        // the reload was for. A file that is merely unwanted waits the TTL, in case the very next manifest names it
        // again after all.
        const bool moved_on = !alive || seen.nlink == 0 || (wanted && !seen.same(b->id));
        if ((moved_on || ttl == 0) && detail::ref_claim(b->refs)) {
            b->rd.reset();
            b->closed = true;
            ++note.closed;
            s.buried.push_back(std::move(b));
            continue;
        }
        s.idle.push_back(std::move(b));   // somebody is still reading through it, or the TTL says wait
    }
    s.banks.swap(keep);

    // Files the new table names and this run has never read a row out of: count them and leave them shut. Opening
    // them here was the obvious thing to want -- a bank that will not open would then be a refusal the reload line
    // could name on the spot -- but the ledger already answered that question one call earlier, by stat: a payload
    // that is missing or the wrong size drops out of the new table as `payload missing` / `payload stale` and its
    // rows keep travelling on the model's own file, exactly as at boot. What a reload must not do is pay for 11
    // descriptors, 11 row tables and the page cache behind them on the chance that a row asks. The lease opens on
    // the first ask, through the same bank_open() the boot uses, and l4_reload.hpp's line reports the count in the
    // `deferred` column so an operator can see how much of the new table is still waiting to be read.
    for (std::size_t k = 0; k < named.size(); ++k) {
        bool open_already = false;
        for (std::size_t j = 0; j < s.banks.size(); ++j)
            if (s.banks[j] && s.banks[j]->path == named[k] && s.banks[j]->rd) {
                open_already = true;
                break;
            }
        if (!open_already) ++note.deferred;
    }

    s.gen = gen;
    detail::ledger_slot().store(next, std::memory_order_release);
    return true;
}

// One pass of unwinding, in the order that makes it safe: free what an *earlier* pass buried (a reader that read the
// pointer just before the retire has had a whole pass to give its reference back), then close the descriptors whose
// wait is over, then let any generation that has finished being read die. Exposed because a desk run drives it by
// hand instead of waiting for a second of wall clock.
struct Sweep {
    int closed = 0;       // descriptors handed back this pass
    int freed = 0;        // lease objects freed
    int waiting = 0;      // leases still idle because somebody is inside one, or their wait is not over
    int generations = 0;  // retired generations reclaimed
    int gen_waiting = 0;  // generations still pinned by a reader
};

inline Sweep sweep() {
    detail::State& s = detail::st();
    Sweep w;
    {
        std::lock_guard<std::mutex> lk(s.mu);
        w.freed = (int) s.buried.size();
        s.buried.clear();   // frees them: the unique_ptrs go, and with them the last of the old generation
        const long long now = detail::now_ms();
        const long long ttl = idle_ttl_ms();
        for (std::size_t k = 0; k < s.idle.size();) {
            std::unique_ptr<detail::Bank>& b = s.idle[k];
            if (now - b->idle_since >= ttl && detail::ref_claim(b->refs)) {
                if (b->rd) {
                    b->rd.reset();
                    ++w.closed;
                }
                b->closed = true;
                s.buried.push_back(std::move(b));
                s.idle.erase(s.idle.begin() + (long) k);
                continue;
            }
            ++w.waiting;
            ++k;
        }
    }
    w.generations = l4cat::reclaim();
    w.gen_waiting = l4cat::pending();
    return w;
}

// Step 5c (design 11.3): whoever owns a file the tier has just stopped naming may ask to be called at the end of a
// sweep, once this section's lock is back down. The staging worker queues an unlink there and needs the unwinding
// pass the reload door already pays for -- a second thread would be one too many, so it borrows this one. The answer
// for every run that never armed the staging door is null, and a null call is one atomic load.
using SweepTail = void (*)();
inline std::atomic<SweepTail>& sweep_tail_slot() { static std::atomic<SweepTail> f{nullptr}; return f; }
inline void bind_sweep_tail(SweepTail f) { sweep_tail_slot().store(f, std::memory_order_release); }

// Is any lease that could still answer through this path inside a reader right now? Step 5c's eviction asks before it
// unlinks: Phase A has already moved the ledger back to the platter and turned the generation over, so no *new* row
// can name this path, and the only thing left to wait for is the reference a row that was deciding is giving back.
// A claimed lease (-1) counts as quiet: its descriptor is on its way back and nobody can read through it again.
inline bool path_quiet(const std::string& path) {
    detail::State& s = detail::st();
    std::lock_guard<std::mutex> lk(s.mu);
    for (std::size_t k = 0; k < s.banks.size(); ++k)
        if (s.banks[k] && s.banks[k]->path == path && s.banks[k]->refs.load(std::memory_order_acquire) > 0) return false;
    for (std::size_t k = 0; k < s.idle.size(); ++k)
        if (s.idle[k] && s.idle[k]->path == path && s.idle[k]->refs.load(std::memory_order_acquire) > 0) return false;
    for (std::size_t k = 0; k < s.buried.size(); ++k)
        if (s.buried[k] && s.buried[k]->path == path && s.buried[k]->refs.load(std::memory_order_acquire) > 0) return false;
    return true;
}

// One reference on the lease for a path, held and given back on purpose. The arena pins through Lease; this is the
// same count from the outside, for the two-phase eviction's test (a reader that will not come down yet) and for a
// Gate C that wants to watch the pending unlink wait for it. A pinned lease is never claimed by a sweep, so the
// count cannot leak: whoever pins gives the reference back before the lease is freed.
inline bool path_pin(const std::string& path) {
    detail::State& s = detail::st();
    std::lock_guard<std::mutex> lk(s.mu);
    for (std::size_t k = 0; k < s.banks.size(); ++k)
        if (s.banks[k] && s.banks[k]->path == path && detail::ref_pin(s.banks[k]->refs)) return true;
    for (std::size_t k = 0; k < s.idle.size(); ++k)
        if (s.idle[k] && s.idle[k]->path == path && detail::ref_pin(s.idle[k]->refs)) return true;
    return false;
}

inline void path_unpin(const std::string& path) {
    detail::State& s = detail::st();
    std::lock_guard<std::mutex> lk(s.mu);
    for (std::size_t k = 0; k < s.banks.size(); ++k)
        if (s.banks[k] && s.banks[k]->path == path && s.banks[k]->refs.load(std::memory_order_acquire) > 0) {
            detail::ref_drop(s.banks[k]->refs);
            return;
        }
    for (std::size_t k = 0; k < s.idle.size(); ++k)
        if (s.idle[k] && s.idle[k]->path == path && s.idle[k]->refs.load(std::memory_order_acquire) > 0) {
            detail::ref_drop(s.idle[k]->refs);
            return;
        }
}

// The figures of the last sweeps, so a Gate C line and a test can read what the thread did without asking it.
inline std::atomic<long long>& sweep_closed_slot() { static std::atomic<long long> v{0}; return v; }
inline std::atomic<long long>& sweep_freed_slot() { static std::atomic<long long> v{0}; return v; }

// The watchdog: one thread, and only ever started with the reload door open. A run with FNX_L4_CATALOG_RELOAD unset
// -- every run that has ever booted, and every run a comparison is made against -- grows no thread, reserves nothing,
// stats nothing and says nothing.
inline std::atomic<bool>& watchdog_running() { static std::atomic<bool> v{false}; return v; }
inline std::atomic<bool>& watchdog_stop() { static std::atomic<bool> v{false}; return v; }
inline std::thread& watchdog_thread() { static std::thread t; return t; }

inline void stop_watchdog() {
    bool expect = true;
    if (!watchdog_running().compare_exchange_strong(expect, false)) return;
    watchdog_stop().store(true, std::memory_order_release);
    if (watchdog_thread().joinable()) watchdog_thread().join();
}

// 5c's queued work runs at the end of a sweep, not inside one: the file calls belong outside this section's lock, and
// the order that makes an eviction safe is the order sweep() already keeps -- dead leases freed, generations
// reclaimed -- with the unlink after it. One load and a test against null for every run that never armed the door.
inline void call_sweep_tail() {
    const SweepTail f = sweep_tail_slot().load(std::memory_order_acquire);
    if (f) f();
}

inline void watchdog_loop() {
    while (!watchdog_stop().load(std::memory_order_acquire)) {
        for (int k = 0; k < 20 && !watchdog_stop().load(std::memory_order_acquire); ++k)
            std::this_thread::sleep_for(std::chrono::milliseconds(50));
        const Sweep w = sweep();
        sweep_closed_slot() += w.closed;
        sweep_freed_slot() += w.freed;
        call_sweep_tail();   // 5c: the queued unlinks run here, with this section's lock back down
    }
    const Sweep w = sweep();   // one last pass, so a descriptor is never left open behind a thread that stopped
    sweep_closed_slot() += w.closed;
    sweep_freed_slot() += w.freed;
    call_sweep_tail();         // ... and a queued file is never left on the drive behind a thread that stopped either
}

inline void start_watchdog() {
    if (!l4cat::reload_armed()) return;   // the door shut: not one thread
    bool expect = false;
    if (!watchdog_running().compare_exchange_strong(expect, true)) return;
    watchdog_stop().store(false, std::memory_order_release);
    // The thread object is constructed before the exit hook is registered, on purpose: atexit handlers and static
    // destructors run in reverse order of registration, and a std::thread still joinable when its destructor runs
    // takes the whole process down with std::terminate. Constructed first, it is destroyed last -- and the hook,
    // which joins it, runs first. A desk run that exits without ever calling stop_watchdog() proves this.
    std::thread& who = watchdog_thread();
    static const bool hooked = (std::atexit(&stop_watchdog), true);   // a process that never learned to shut down
    (void) hooked;   // ... still closes what it opened, and joins before the runtime takes the thread away
    who = std::thread(watchdog_loop);
}

// Is the watchdog standing? A test of the OFF contract asks this, and the answer has to be no before a reload has
// ever been attempted.
inline bool watchdog_live() { return watchdog_running().load(std::memory_order_acquire); }

// A desk run's reset, so one binary can answer the same questions twice without remembering the last one's mount.
inline void reset_for_test() {
    std::lock_guard<std::mutex> lk(detail::st().mu);
    detail::State& s = detail::st();
    s.layers.clear();
    s.layer_why.clear();
    s.layer_asked.clear();
    s.layer_bank.clear();
    s.rows.clear();
    s.row_state.reset();
    s.rows_ready.store(false, std::memory_order_release);
    s.banks.clear();   // destroys the leases: every Ent that pointed at one went with the rows above
    s.idle.clear();
    s.buried.clear();
    s.gen = 0;
    l4cat::current_slot().store(nullptr, std::memory_order_release);
    l4cat::reclaim();   // a desk run that resets mid-generation must not keep the old table alive out of sight
    for (int k = 0; k < detail::SLOTS; ++k) {
        s.slots[(size_t) k].wide.clear();
        s.slots[(size_t) k].held = -1;
    }
    s.last_asked = -1;
    s.c = Counts{};
    s.last_say_rows = -1;
    s.last_say_ms = 0;
}

}   // namespace l4bank
}   // namespace fnx
