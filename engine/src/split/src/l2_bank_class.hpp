// FNX_L2_BANK_CLASS: a name for every bank, so the room the tier hands back is chosen by what lives there.
//
// Until now a demote chose banks by one number: the coldest row each bank holds (l2_bank_pick.hpp's key). That was
// enough while the tier held one tenant. The five-tier plan (docs/step1_unified_128m_bank_design.md 2.1) puts a
// second kind of byte in the same arena - a distilled pass's read/write pages, a CLIP teacher, an Illustrious core,
// an audio model - and a pick that cannot tell those from the model's own overflow rows takes whatever sits highest
// in the arena. One image turn asks for 4000 MiB (terminal/serve/images.py:2611) and the synthesis plans 4115 MiB of
// room (xmoe_rw/jit_synthesis.py:4115), so 14 to 32 of the 42 banks can go at once, and the first of them are
// experts the next token reaches for.
//
// So this header names the banks. A dictionary and three small pure things, nothing else: no CUDA, no card, no
// allocation, no thread. The card's state stays where it was (l2_banks.cu's G) and a desk test enumerates every order
// a pick can produce - which is how a rule about eviction gets proven without borrowing a running engine.
//
// The order a classed demote walks (design 2.3), first key wins:
//   -1. a bank some row with no other answer crosses is not pickable at all. The existing -inf rule
//       (l2_bank_pick.hpp:109, skipped at :131) outranks everything below and is not touched here.
//    1. an external bank whose payload has already streamed past: first, because those bytes are spent.
//    2. the class dictionary: empty seats, then the read-only externals, then a distilled pass's own pages, then the
//       prompt path's streamed slots, then the model's overflow rows, then its hot band.
//    3. the higher bank id first: a zero boot lays rows down from offset 0 upwards, hottest first
//       (l2_fill_order.hpp:1-16), so the tail of the arena is the part a borrower should get.
//
// One byte per bank, inside the frame BANK_WORDS already publishes (l2_banks.cu:577): 42 banks, and no published
// table changes shape. FNX_L2_BANK_CLASS=0 (the default) means none of this is consulted - the demote hands the pick
// a null class row and the comparator that has always run is the comparator that runs.
#pragma once

#include <cstddef>
#include <string>

#include "env.hpp"

namespace fnx {
namespace l2 {
namespace bankcls {

// Plain numbers, so the ledger can be a byte array and the pick header needs no type of its own. There is no
// "unknown": assign() gives every bank a class, and a number outside this set answers as the model's own overflow
// (design 2.1 - an undeclared bank is L2_COLD, the safe side of the queue).
enum : unsigned char {
    Free = 0,         // no resident row crosses it: empty seats, the first thing anyone may overwrite
    TeacherRo = 1,    // a CLIP teacher: read-only, streamed
    ImgCoreRo = 2,    // an Illustrious UNet / VAE core: read-only, streamed
    AudioCoreRo = 3,  // an audio model's core weights: read-only, streamed
    DistillRw = 4,    // a distilled pass's own pages: it writes, so its bytes may not be dropped clean
    ColdStream = 5,   // the prompt path's streamed slots: worthless once the layer is done
    L2Cold = 6,       // the model's overflow experts - the band this tier exists to hold
    L2Hot = 7,        // the model's steady hot band: last out, and only for a caller that asked for everything
    DeltaBaseRo = 8,  // Step 3: the base rows a graduated difference is added onto - read-only, and read again
    Count = 9
};

// Step 3a's one addition to the dictionary (docs/step3_delta_fold_design.md 4). A delta base is the model's own
// byte, not an outsider's: it is what a graduated expert is made of, and it is read on every prompt pass that
// reaches that expert. So it is not `is_foreign` - a picture turn must not be able to evict it by borrowing banks -
// and it is not `through_gate` either, because "streamed past" is exactly the opposite of what a base is for.
// Where it sits in the queue is between a streamed slot and the model's overflow rows: a base the tier is holding
// is worth more than an overflow row nobody has asked for since the last demote, and less than an overflow row the
// next token is likely to reach for. Out of range still answers L2Cold, which is the safe side (design 2.1).

// The dictionary, lower leaves first. Out of range reads as L2Cold.
inline int evict_rank(unsigned char c) {
    switch (c) {
        case Free: return 0;
        case TeacherRo: return 1;
        case ImgCoreRo: return 1;
        case AudioCoreRo: return 1;
        case DistillRw: return 2;
        case ColdStream: return 3;
        case DeltaBaseRo: return 4;
        case L2Cold: return 5;
        case L2Hot: return 6;
        default: return 5;
    }
}

// The classes that borrow the tier instead of owning it, and therefore answer to a per-lease ceiling.
inline bool is_foreign(unsigned char c) {
    return c == TeacherRo || c == ImgCoreRo || c == AudioCoreRo || c == DistillRw;
}

// Order element 1. External bytes that have streamed past are spent, so they leave before anything still being read.
// design 2.3's element 1 names TEACHER_RO / IMG_CORE_RO / DISTILL_RW; AUDIO_CORE_RO is included because 2.1's table
// ranks it first of all with the other two cores, and a queue that sorted a third core last would
// contradict the table that promised it first.
inline int through_gate(unsigned char c, bool passed_through) {
    if (!passed_through) return 1;
    switch (c) {
        case TeacherRo: return 0;
        case ImgCoreRo: return 0;
        case AudioCoreRo: return 0;
        case DistillRw: return 0;
        default: return 1;
    }
}

inline bool known(unsigned char c) { return c < Count; }

// Names, for the one log line a classed demote writes and for the declaration route Step 1c will add.
inline const char* name_of(unsigned char c) {
    switch (c) {
        case Free: return "FREE";
        case TeacherRo: return "TEACHER_RO";
        case ImgCoreRo: return "IMG_CORE_RO";
        case AudioCoreRo: return "AUDIO_CORE_RO";
        case DistillRw: return "DISTILL_RW";
        case ColdStream: return "COLD_STREAM";
        case L2Cold: return "L2_COLD";
        case L2Hot: return "L2_HOT";
        case DeltaBaseRo: return "DELTA_BASE_RO";
        default: return "L2_COLD";
    }
}

// A declaration arrives as a name (an HTTP route, a worker's config). Exact match only, and FREE is not something a
// caller may claim: an empty seat is the tier's answer, not a tenant's. False leaves `out` untouched.
inline bool kind_from_name(const std::string& s, unsigned char& out) {
    for (unsigned char c = 1; c < Count; ++c)
        if (c != Free && s == name_of(c)) {
            out = c;
            return true;
        }
    return false;
}

// ------------------------------------------------------------------ the knobs (design 2.6), every one off by default
// env.hpp:35 throws on a garbage value on purpose; a bank-class knob must read as "off" rather than stop a server
// that was otherwise answering, exactly like l2_banks.cu:67's env_int_safe.
inline long long env_safe(const char* name, long long def) {
    try {
        return env_int(name, def);
    } catch (...) {
        return def;
    }
}

// the master switch: 0 (default) never asks this header anything
inline bool class_on() { return env_safe("FNX_L2_BANK_CLASS", 0) != 0; }

// how much of the arena's young end is the model's hot band, in MiB. 0 (default) reserves nothing, so a classed run
// with no reservation orders exactly like the coldness order does today - only empty seats and the foreign ceiling
// change. A reservation is what stops a 4000 MiB picture ask from eating the band the next token reads.
inline long long hot_mib() {
    const long long v = env_safe("FNX_L2_BANK_HOT_MIB", 0);
    return v > 0 ? v : 0;
}

// one window's width (design 2.4): an outsider maps at most this many banks at a time, and a wider ask is answered
// with a narrower window rather than refused. 1 .. 64.
inline int window_banks() {
    const long long v = env_safe("FNX_L2_WINDOW_BANKS", 2);
    if (v < 1) return 1;
    if (v > 64) return 64;
    return (int) v;
}

// how many foreign banks one lease may hold at once. 0 .. 64; 0 means an outsider may only take empty seats.
inline int foreign_max_banks() {
    const long long v = env_safe("FNX_L2_FOREIGN_MAX_BANKS", 4);
    if (v < 0) return 0;
    if (v > 64) return 64;
    return (int) v;
}

// ------------------------------------------------------------------ the ledger's two pure decisions
// What class each bank is, from what is standing on it.
//   crossed[b]  : non-null, and 1 where at least one resident row's span touches the bank
//   declared[b] : the class an outsider claimed for the bank (Step 1c), or null while the tier has one tenant
//   hot_banks   : how many of the youngest banks the hot reservation covers (hot_mib() / bank_mib)
//
// An outsider's declaration only names a bank the model is not standing on: a bank with a resident row carries the
// model's own class, because the demote has to price that row whatever the outsider called the bank. That keeps the
// existing rule (a row with no other answer pins its bank) in front of the new one, and means a classed demote can
// never throw the model's weights out on an outsider's say-so. A bank that holds no model row and was declared
// leaves as the outsider's class; one that holds no model row and was not declared is an empty seat.
inline void assign(unsigned char* cls, size_t n_banks, const unsigned char* crossed, const unsigned char* declared,
                   size_t hot_banks) {
    if (!cls || !n_banks) return;
    for (size_t b = 0; b < n_banks; ++b) {
        if (crossed && crossed[b]) {
            cls[b] = b < hot_banks ? L2Hot : L2Cold;
            continue;
        }
        unsigned char claimed = Free;
        if (declared && known(declared[b]) && declared[b] != Free) claimed = declared[b];
        cls[b] = claimed;
    }
}

// A desk proves the class row it hands a pick; this counts what that row says, so a status line can say the same
// thing. Nothing but a counter and a string: same rules as the rest of this header - no card, no allocation, no
// thread.
//
// How many banks sit in each class, and the one string a status line carries. Built only where FNX_L2_BANK_CLASS is
// on, and written without a single space: the status line is `key=value` pairs that terminal/serve/server.py's
// _l2_parse splits on whitespace (:1648-1673), so the breakdown travels as one value shaped "FREE:6,L2_COLD:36".
// Classes come out in this header's own dictionary order, zero counts left out, and an out-of-range byte is not
// counted at all rather than guessed into L2_COLD - a status figure has to be one the desk can reproduce.
struct Tally {
    unsigned long long n[Count]{};

    void reset() {
        for (unsigned char c = 0; c < Count; ++c) n[c] = 0;
    }

    void add(unsigned char c) {
        if (known(c)) ++n[c];
    }

    unsigned long long of(unsigned char c) const { return known(c) ? n[c] : 0; }

    // True when nothing has been counted, which is how status() tells "no classed lease has priced a demote yet"
    // from a lease where every bank really is an empty seat.
    bool empty() const {
        for (unsigned char c = 0; c < Count; ++c)
            if (n[c]) return false;
        return true;
    }

    // One whole class row, as assign() left it: how a caller records what the pick was shown without keeping a copy
    // of the row itself.
    void count_of(const unsigned char* cls, size_t n_banks) {
        if (!cls) return;
        for (size_t b = 0; b < n_banks; ++b) add(cls[b]);
    }

    std::string line() const {
        std::string s;
        for (unsigned char c = 0; c < Count; ++c) {
            if (!n[c]) continue;
            if (!s.empty()) s += ",";
            s += name_of(c);
            s += ":";
            s += std::to_string(n[c]);
        }
        return s;
    }
};

// ------------------------------------------------------------------ whose banks these are right now
// The class row says what kind of byte sits on a bank; it does not say who put it there. A tier that lent 30 banks
// to a picture turn and 2 to a distilled pass answers differently when the LLM wants the arena back, and the front
// end watching a demote go by wants to know which of its workers to ask about the room that has not come home. So
// the ledger keeps the borrower too: a name and a count, nothing else, and no lock - the tier's own mutex already
// covers the only two callers (a demote that names one, a promote that names the same one).
//
// A tag has to survive the trip to the status line: terminal/serve/server.py's _l2_parse (:1650-1673) splits the
// line into `key=value` pairs on whitespace, so the whole ledger travels as one value with no spaces in it -
// "img_core:6,clip:2". Hence the three rules a name passes before anything is recorded under it.
constexpr int kMaxTenants = 8;   // who may hold banks at once; an overflow is refused, never folded into a guess
constexpr int kMaxName = 32;     // a manifest leaf fits with room to spare, and one line stays readable

// Printable ASCII, no space, neither separator, and not empty. A `.manifest` leaf (src/tier_catalog.hpp) is
// already that shape, which is why the short identifier the archive carries can be handed here unchanged.
inline bool usable_name(const std::string& s) {
    if (s.empty() || s.size() > (size_t) kMaxName) return false;
    for (char ch : s) {
        const unsigned char u = (unsigned char) ch;
        if (u < 0x21 || u > 0x7e) return false;
        if (ch == ':' || ch == ',') return false;
    }
    return true;
}

// First-seen order, so the same borrowers in the same order print the same line and a desk can compare two runs
// string for string. An entry at zero banks is dropped rather than remembered: a tenant that holds nothing is not
// a tenant, and a status line full of zeroes is a status line nobody can act on.
struct Tenants {
    struct Entry {
        std::string name;
        unsigned long long banks = 0;
    };
    Entry e[kMaxTenants];
    int n = 0;

    void reset() {
        for (int k = 0; k < n; ++k) {
            e[k].name.clear();
            e[k].banks = 0;
        }
        n = 0;
    }

    int index_of(const std::string& name) const {
        for (int k = 0; k < n; ++k)
            if (e[k].name == name) return k;
        return -1;
    }

    unsigned long long of(const std::string& name) const {
        const int k = index_of(name);
        return k < 0 ? 0 : e[k].banks;
    }

    unsigned long long total() const {
        unsigned long long t = 0;
        for (int k = 0; k < n; ++k) t += e[k].banks;
        return t;
    }

    bool empty() const { return n == 0; }

    // False leaves the ledger exactly as it was, which is what lets a caller say "your banks are in nobody's
    // column" instead of quietly losing them: an unusable tag, or a ninth borrower, is a refusal. An ask of no
    // banks at all answers true without opening an entry - nothing was borrowed, so there is nothing to say.
    bool add(const std::string& name, unsigned long long banks) {
        if (!usable_name(name)) return false;
        if (!banks) return true;
        int k = index_of(name);
        if (k < 0) {
            if (n >= kMaxTenants) return false;
            k = n++;
            e[k].name = name;
            e[k].banks = 0;
        }
        e[k].banks += banks;
        return true;
    }

    // A promote hands some of it back. An unknown name answers false and changes nothing; a count larger than what
    // that tenant borrowed clamps to zero, because handing back more than you borrowed is a bookkeeping slip and
    // losing a weight is not.
    bool give_back(const std::string& name, unsigned long long banks) {
        const int k = index_of(name);
        if (k < 0) return false;
        e[k].banks = e[k].banks > banks ? e[k].banks - banks : 0;
        if (!e[k].banks) {
            for (int j = k; j + 1 < n; ++j) e[j] = e[j + 1];
            --n;
            e[n].name.clear();
        }
        return true;
    }

    // The one value a status line carries. Empty when nobody is holding anything, which is how the caller tells
    // "no borrower yet" without inventing a word for it.
    std::string line() const {
        std::string s;
        for (int k = 0; k < n; ++k) {
            if (!e[k].banks) continue;
            if (!s.empty()) s += ",";
            s += e[k].name;
            s += ":";
            s += std::to_string(e[k].banks);
        }
        return s;
    }
};

// The ceiling one lease holds while it walks: every bank is admissible, a foreign one only while the budget lasts.
// A pick that runs out keeps going through the model's own banks, which is what "answer with a narrower window
// instead of refusing" means at the level of a loop. `left` below 0 means the caller set no ceiling at all (the
// class-off path, and any caller that has its own reason to ask for more).
struct ForeignBudget {
    int left = -1;
    bool may_take(unsigned char c) const { return !is_foreign(c) || left != 0; }
    void take(unsigned char c) {
        if (left > 0 && is_foreign(c)) --left;
    }
};

inline ForeignBudget budget(int max_foreign) { return ForeignBudget{ max_foreign }; }

}  // namespace bankcls
}  // namespace l2
}  // namespace fnx
