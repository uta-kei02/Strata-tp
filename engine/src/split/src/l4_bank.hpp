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
//  host scratch, grown once and reused, never page-locked and never mlock'd. The Reader pool is one lease per bank
//  file -- the rule engine.cu:1863-1874 keeps for the graduation's banks -- and a refusal to open is remembered, so
//  a file on a mount nobody brought up is opened once per run and not once per boundary.
//
//  The table is handed in, not reached for: the engine points this header at the Ledger its own load boundary opened
//  (engine.cu's l4_state(), whose static stays in that translation unit exactly where Step 4a left it), and a desk
//  run points it at one it built itself. A pointer in a static, again no destructor of its own.
#pragma once

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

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

struct Ent {
    // 0 = never asked, 1 = the bank answers, 2 = the GGUF answers and this row will keep answering that way. A
    // decision is permanent, the same way naturalize remembers one: a mount an operator brings up mid-run is a
    // restart, and re-asking at every boundary would pay a stat and an open for an answer that cannot change.
    unsigned char state = 0;
    unsigned char why = WhyNone;   // for state 2, the column that refusal belongs to
    int reader = -1;
    long long row_id = -1;
    std::size_t bytes = 0;
};

struct Bank {
    std::string path;
    std::unique_ptr<book::Reader> rd;
};

struct State {
    std::vector<Wide> layers;            // one Wide per layer, `ok` false for a refused or undecided one
    std::vector<std::string> layer_why;  // and the sentence that refused it, said once
    std::vector<char> layer_asked;
    std::vector<Ent> rows;               // NL x NEXP, absolute
    std::vector<Bank> banks;             // one lease per bank file, opened lazily
    std::vector<char> wide;              // one row of scratch: grown once, reused, never pinned, never mlock'd
    long long held = -1;                 // which absolute row that scratch currently holds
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
inline const l4cat::Ledger*& ledger_slot() {
    static const l4cat::Ledger* p = nullptr;
    return p;
}

// The clock this header counts its own reads in, in milliseconds.
inline long long now_ms() {
    struct timespec ts;
    if (::clock_gettime(CLOCK_MONOTONIC, &ts) != 0) return 0;
    return (long long) ts.tv_sec * 1000 + ts.tv_nsec / 1000000;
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
    }
    if (s.layer_asked[(size_t) layer]) return;
    s.layer_asked[(size_t) layer] = 1;
    std::string lw;
    if (!layer_of_model(m, layer, lw)) s.layer_why[(size_t) layer] = lw;
}

// The table this header reads. The engine hands its own over at the load boundary; a desk run hands over one it built.
inline void use_ledger(const l4cat::Ledger* L) { detail::ledger_slot() = L; }

// Hand the ledger over, but only to a run that opened one of the two doors. engine.cu's load boundary calls this
// rather than use_ledger() so the gate lives in exactly one place -- and so a desk run can execute the very line a
// boot executes instead of a copy of it.
inline void arm(const l4cat::Ledger* L) {
    if (armed()) use_ledger(L);
}

// Has a table ever been handed over? A desk run asks, because "the knob was off, so nobody pointed" is a fact it
// intends to check and not a comment.
inline bool has_ledger() { return detail::ledger_slot() != nullptr; }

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
inline book::Reader* bank_open(const std::string& path, std::string& why) {
    detail::State& s = detail::st();
    for (std::size_t k = 0; k < s.banks.size(); ++k) {
        if (s.banks[k].path != path) continue;
        if (!s.banks[k].rd) {
            why = "the bank was refused earlier, and a bank is opened once per run";
            return nullptr;
        }
        return s.banks[k].rd.get();
    }
    detail::Bank b;
    b.path = path;
    b.rd.reset(new book::Reader());
    if (!b.rd->open(path, why)) {
        b.rd.reset();
        s.banks.push_back(std::move(b));   // the row that asked counts this: a file that will not open refuses rows
        return nullptr;
    }
    ++s.c.banks;
    s.banks.push_back(std::move(b));
    return s.banks.back().rd.get();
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
    if (s.rows.empty()) s.rows.assign((std::size_t) NL * NEXP, detail::Ent{});
    detail::Ent& e = s.rows[(std::size_t) g];
    if (e.state) {
        if (e.state == 1) return &e;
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
        e.state = 2;
        e.why = WhyWidth;
        if (count) bump(s.c, WhyWidth);
        why = s.layers.empty() || (std::size_t) layer >= s.layer_why.size()
                  ? std::string("layer " + std::to_string(layer) + " was never described to the arena fill")
                  : s.layer_why[(std::size_t) layer];
        return nullptr;
    }
    const Wide& w = s.layers[(std::size_t) layer];

    const l4cat::Ledger* Lp = detail::ledger_slot();
    if (!Lp || !Lp->opened()) {
        e.state = 2;
        e.why = WhyNoEntry;
        if (count) bump(s.c, WhyNoEntry);
        why = "no ledger was handed to the arena fill";
        return nullptr;
    }
    const l4cat::Ledger& L = *Lp;
    const l4cat::Answer* a = L.answer(g);
    if (!a || !a->bank || !a->present) {
        e.state = 2;
        e.why = WhyNoEntry;
        if (count) bump(s.c, WhyNoEntry);
        why = a && a->bank ? "the ledger's payload is not at the size it recorded"
                           : "the ledger leaves this row to the model's own file";
        return nullptr;
    }
    std::string gate;
    if (!L.route_ok(g, route, false, gate)) {
        e.state = 2;
        e.why = WhyArchive;
        if (count) bump(s.c, WhyArchive);
        why = gate;
        return nullptr;
    }
    const tier::Asset* rec = L.asset_of(*a);
    if (!rec) {
        e.state = 2;
        e.why = WhyOpen;
        if (count) bump(s.c, WhyOpen);
        why = "the table names an asset this catalog no longer holds";
        return nullptr;
    }
    std::string path, e2;
    if (!book::resolve_ref(rec->path_knob, path, e2)) {
        e.state = 2;
        e.why = WhyOpen;
        if (count) bump(s.c, WhyOpen);
        why = path + ": " + e2;
        return nullptr;
    }
    book::Reader* rd = bank_open(path, e2);
    if (!rd) {
        e.state = 2;
        e.why = WhyOpen;
        if (count) bump(s.c, WhyOpen);
        why = path + ": " + e2;   // bank_open() counted this: one refusal counted once, whoever found it
        return nullptr;
    }
    const book::Idx& idx = rd->index();
    if (book::delta_tag(idx.tag)) {
        e.state = 2;
        e.why = WhyDelta;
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
        e.state = 2;
        e.why = WhyWidth;
        if (count) bump(s.c, WhyWidth);
        why = path + " answers no row " + std::to_string(a->row_id);
        return nullptr;
    }
    if (rr->bytes != w.bytes) {
        e.state = 2;
        e.why = WhyWidth;
        if (count) bump(s.c, WhyWidth);
        why = path + " row " + std::to_string(a->row_id) + " is " + std::to_string(rr->bytes) + " bytes and layer " +
              std::to_string(layer) + " is a row of " + std::to_string(w.bytes) + " at the FF width " +
              std::to_string(w.ffn) + ": a bank is read for the row it was cut for and not for one that looks close";
        return nullptr;
    }
    if (rr->dtype != w.gu_name || (!rr->quant.empty() && rr->quant != w.dn_name)) {
        e.state = 2;
        e.why = WhyName;
        if (count) bump(s.c, WhyName);
        why = path + " row " + std::to_string(a->row_id) + " says " + rr->dtype +
              (rr->quant.empty() ? "" : (" / " + rr->quant)) + " and layer " + std::to_string(layer) + " is " +
              std::string(w.gu_name) + " and " + std::string(w.dn_name) + ": a bank whose payload ggml would name "
              "differently is another model's weights, not this one's at another width";
        return nullptr;
    }
    e.state = 1;
    e.row_id = a->row_id;
    e.bytes = rr->bytes;
    for (std::size_t k = 0; k < s.banks.size(); ++k)
        if (s.banks[k].rd && s.banks[k].path == path) e.reader = (int) k;
    return &e;
}

// The memo, read without deciding anything: 1 means an earlier ask already found a bank that answers this row at
// this model's width. Both gates read it the same way, so a caller that only wants to know whether it may leave a
// row cold pays one lock and no stat.
inline bool memo_answers(int layer, long long expert) {
    if (layer < 0 || layer >= NL || expert < 0 || expert >= NEXP) return false;
    std::lock_guard<std::mutex> lk(detail::st().mu);
    detail::State& s = detail::st();
    if (s.rows.empty()) return false;
    return s.rows[(std::size_t) ((long long) layer * NEXP + expert)].state == 1;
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

// The body both roads share: one pread of the row (shared by every card of it, so a two-card run reads the row
// once) and the gather that cuts this card's slice out of it. False means "the model's own mapping answers this row
// after all", and the caller's existing path is exactly what it was before this header existed.
//
// Every column counts rows, not asks, and it counts them on the first ask of a row: a row's cards are asked back to
// back, which is the same adjacency s.held already relies on to keep one scratch line for a whole run. A row the bank
// refused is a row the model's mapping answered, so the GGUF column and the reason column move together and
// `rows + the reason columns` is the number of rows one call looked at. run/20261223-134504 could not add up: its
// GGUF column held card slices (twice the rows) and its reasons missed every row an earlier call had refused, so 126
// of the 2,934 rows a promote restored belonged to no column at all. The one exception left is a row in a layer
// nobody described -- decide() refuses to answer for that, counts nothing, and says why below. Neither door can
// reach it as it stands (src/l2_pf.cu:1536 and src/l2_banks.cu:367 describe every layer before they ask, and
// src/l2_offload.cu:4322 describes each layer it builds geometry for), and if one ever did, the GGUF column would
// move alone and the per-line identity a Gate C reads would say so out loud instead of hiding it.
inline bool fill_into(int layer, long long expert, int card, char* dst, std::size_t need, std::string& why,
                      unsigned char route, bool gate) {
    if (!gate) return false;   // off: no table read, no bank opened, no scratch grown, no word said
    std::lock_guard<std::mutex> lk(detail::st().mu);
    detail::State& s = detail::st();
    const long long g = (long long) layer * NEXP + expert;
    const bool fresh = s.last_asked != g;   // the row's first ask: its second card follows right behind
    s.last_asked = g;
    // A caller that cannot name the card it is filling used to be answered with a bare false, and that silence is
    // what hid Step 4c's first shape: src/l2_pf.cu built its streamed pieces with `card` left at -1, so every ask
    // of run/20261223-160836's s4pon went back uncounted and the pass said "l4fill: prefill: 0 row(s) ... GGUF
    // answered 0" for 49,016 rows. The row does go to the model's mapping after this, so it belongs in the GGUF
    // column, and the width column names which of the two the caller lost. Off above, still nothing counted.
    if (!dst || card < 0 || card >= NCARD) {
        if (fresh) {
            ++s.c.gguf;
            bump(s.c, WhyWidth);
        }
        why = !dst ? "the ask had no destination to gather into"
                   : "the ask named card " + std::to_string(card) + ", and this run has " + std::to_string(NCARD);
        return false;
    }
    std::string w;
    const detail::Ent* e = decide(layer, expert, w, route, fresh);
    if (!e) {
        if (fresh) ++s.c.gguf;   // rows that went to the model's mapping after all
        if (!w.empty()) why = w;
        return false;
    }
    const Wide& wd = s.layers[(size_t) layer];
    if (need < wd.seat[(size_t) card]) {
        if (fresh) { ++s.c.gguf; bump(s.c, WhyWidth); }
        why = "card " + std::to_string(card) + " was handed " + std::to_string(need) + " bytes for a slice of " +
              std::to_string(wd.seat[(size_t) card]);
        return false;
    }
    if (e->reader < 0 || (std::size_t) e->reader >= s.banks.size() || !s.banks[(size_t) e->reader].rd) {
        if (fresh) { ++s.c.gguf; bump(s.c, WhyOpen); }
        why = "the bank this row was decided on is no longer open";
        return false;
    }
    if (s.held != g) {
        if (s.wide.size() < wd.bytes) s.wide.resize(wd.bytes);
        std::string err;
        std::size_t got = 0;
        const long long t0 = detail::now_ms();
        const bool ok = s.banks[(size_t) e->reader].rd->read_row(e->row_id, s.wide.data(), wd.bytes, got, err);
        s.c.pread_ms += detail::now_ms() - t0;
        if (!ok) {
            if (fresh) { ++s.c.gguf; bump(s.c, WhyCrc); }
            why = err;
            return false;
        }
        if (got != wd.bytes) {
            if (fresh) { ++s.c.gguf; bump(s.c, WhyCrc); }
            why = "the bank answered " + std::to_string(got) + " bytes of a row of " + std::to_string(wd.bytes);
            return false;
        }
        s.held = g;
        ++s.c.rows;
    }
    gather_into(wd, card, (const unsigned char*) s.wide.data(), (unsigned char*) dst);
    s.c.slices += 1;
    s.c.bytes += wd.seat[(size_t) card];
    return true;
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

// A desk run's reset, so one binary can answer the same questions twice without remembering the last one's mount.
inline void reset_for_test() {
    std::lock_guard<std::mutex> lk(detail::st().mu);
    detail::State& s = detail::st();
    s.layers.clear();
    s.layer_why.clear();
    s.layer_asked.clear();
    s.rows.clear();
    s.banks.clear();
    s.wide.clear();
    s.held = -1;
    s.last_asked = -1;
    s.c = Counts{};
    s.last_say_rows = -1;
    s.last_say_ms = 0;
}

}   // namespace l4bank
}   // namespace fnx
