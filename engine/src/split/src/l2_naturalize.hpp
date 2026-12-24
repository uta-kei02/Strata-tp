// FNX_L2_NATURALIZE: an organ a distillation run grew on the tier (class DISTILL_RW) takes a seat in the cards'
// own cache (L1), and the coldest row that was sitting in it goes back to the tier below.
//
// Off is the default, and off means the engine never reads a record file, never plans, and never writes a seat:
// the idle refill that exists today (engine.cu's zero_hydrate) and the tier's own one (l2_offload.cu's idle_fill)
// seat exactly what they have always seated. Every rule lives here because two tiers and a worker have to agree
// about one list and nothing else: design 4.1 of docs/step1_unified_128m_bank_design.md is the contract, and the
// record's fields are that design's list -- organ_id, layer, expert, the row it lives in, payload_crc64,
// quant_target, the gate that let it graduate, an optional seat hint and a generation.
//
// Two things make this different from the refill it sits beside.
//
//   1. L1 is already full. The cards' 24,460 seats are all owned at steady state (design 4.1.5, m_zb1:342), so an
//      organ buys its seat from somebody: the coldest owner in the layer's pool, by the same heat the residency
//      plan scores with (expert-routes.bin, model.cpp:1832-1840). An empty seat is still preferred when one is
//      free, which is the same preference zero boot's victim scan already carries (zero_boot.hpp's victim_score).
//   2. A seat is per card, and a row is not. TP=2 answers a MoE layer by summing the cards' slices of one expert,
//      so an organ seated on one card and not the other is a wrong answer, not a faster one -- the same reason the
//      refill below it pairs its cards (engine.cu:1568-1573: "the pair waits for its other card"). A plan is
//      therefore all-or-nothing per organ, and a card that cannot seat it stops the organ rather than half-seating
//      it.  row_slices() states the width of that split, and wide_geometry() / gather_card() state where each card's
//      bytes sit inside the row: a ledger's row is the model's own wide row, and a row whose bytes are not the sum
//      of what the cards hold is refused with both numbers named rather than fitted to one card.
//
// A seat write is a weight write under a running CUDA graph, and Xid 13 is what the engine calls it when the graph
// was still reading. The pass is allowed at one boundary and one only -- the cards' streams synced, no graph in
// flight, no bank leased out, and both decode workers quiet -- which is the same gate the tier's refill already
// demands (l2_offload.cu:4283-4289). may_write() says it in one place so the caller cannot improvise a narrower one.
//
// Determinism is the other half of the contract. mark_l1_owned() (l2_fill_order.hpp:98) decides the L1/L2 split
// from the profile's hot order alone, and Commit 20's non-duplication rests on that being the same on every boot.
// An organ list is applied in its own file order -- the order the graduation wrote it, generation by generation --
// and a victim is picked by (score, then the largest expert id) so a tie never depends on a hash, a thread, or the
// order a pool's owners happened to be read back in. Boot the same box twice and the same 24,460 seats are the
// same 24,460 experts.
//
// What the organ's bytes are is said by the bank they came out of, not by this ledger: `tag=` carries the very
// format_tag dictionary src/bank128.hpp owns (3.1), so a graduation that produced a whole row and one that produced
// a low-rank delta travel through one interface without either side inventing a field.  The three delta tags are a
// reservation, not a decoder -- this build seats whole rows, so an organ whose tag is a delta is refused before a
// seat moves and the contract that the tag round-trips is what the desk tests hold today (4.2).
//
// CPU only: no CUDA, no GPU, one file read for the record list. Everything else is arithmetic a desk test walks.

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "bank128.hpp"
// Step 4d: the difference shelf of the manifest FNX_L4_CATALOG names (src/l4_catalog.hpp). It carries the same
// fields a graduation writes by hand -- organ, layer, expert, the row inside the asset, its check value, the base the
// difference adds itself onto -- so the seat path below does not change to read it.
#include "l4_catalog.hpp"

#ifndef SPLIT_L2_NATURALIZE_HPP
#define SPLIT_L2_NATURALIZE_HPP

namespace fnx {
namespace nat {

// a seat with nobody in it, in the owner table's own numbering (zero_boot.hpp's seat::EMPTY)
inline constexpr int EMPTY = -1;

// A seat this very plan has already handed to an earlier record.  The owner table numbers its seats from 0
// and calls an empty one EMPTY, so -2 is a number that cannot be confused with a real owner: it lives only
// inside the bookkeeping plan() walks, and it is what keeps two organs out of one seat while the caller's
// mirrors still say the seat belongs to whoever was there before.
inline constexpr int RESERVED = -2;

// ------------------------------------------------------------------ the record list
//
// One organ: one expert's worth of graduated weights, and everything the engine needs before it will write a seat
// for it. `row_id` is the row inside the asset the organ lives in (the `.idx` row table of a `.bank128`; design
// 3.1), not a number in the model, and `organ_id` is the graduation's own name -- so a log line can say which
// organ is in which seat without anybody guessing.
struct Organ {
    int layer = -1;
    int expert = -1;
    long long row_id = -1;
    long long generation = 0;
    unsigned long long payload_crc64 = 0;
    int seat_hint = EMPTY;
    std::string organ_id;
    std::string quant_target;   // the name the row's quant carries, compared and never interpreted
    std::string gate;           // the graduation's evidence, kept so a refusal can be traced
    std::string bank;           // where the organ's bytes live: `${NAME}` or `${NAME}/a/relative/path`, read the
                                // way a bank128 ledger names a bank (src/bank128.hpp's resolve_ref). A record with
                                // no bank is a well-formed record the planner can still seat; it is the engine that
                                // needs the bytes, and it is the engine that refuses such a record.
    std::string base_ref;       // the same kind of reference, but to the asset whose rows this organ adds onto: the
                                // `base=` of a delta record (Step 2 design 1.3). Required by a delta tag and refused
                                // without it, because a difference with no named base is a difference that cannot be
                                // checked against the weights it was learned on. A RAW record leaves it empty.
    std::string format_tag = "RAW";   // the tag the bank its rows live in carries. Exact dictionary match: a name
                                      // outside it is a parse refusal, never a quiet fall back to RAW.
};

// The record list as the graduation writes it: one organ per line, `key=value` pairs, `#` starts a comment. The
// keys are design 4.1.2's fields and nothing else; an unknown key is refused rather than ignored, because an
// ignored key is a rule somebody thought they set. `layer` and `expert` are the only two required.
//
// Duplicates are refused: two records for the same (layer, expert) would seat the second over the first, and which
// one won would depend on the file. A blank line is fine.
inline bool parse_records(const std::string& text, std::vector<Organ>& out, std::string& err) {
    out.clear();
    std::vector<std::pair<int, int>> seen;
    std::string line;
    size_t at = 0, ln = 0;
    for (;;) {
        const size_t nl = text.find('\n', at);
        line = text.substr(at, nl == std::string::npos ? std::string::npos : nl - at);
        ++ln;
        const bool more = nl != std::string::npos;
        at = more ? nl + 1 : text.size();
        const size_t hash = line.find('#');
        if (hash != std::string::npos) line.erase(hash);
        while (!line.empty() && (line.back() == '\r' || line.back() == ' ' || line.back() == '\t')) line.pop_back();
        size_t b = 0;
        while (b < line.size() && (line[b] == ' ' || line[b] == '\t')) ++b;
        line.erase(0, b);
        if (line.empty()) {
            if (!more) break;
            continue;
        }
        Organ o;
        bool has_layer = false, has_expert = false;
        bool bad = false;
        size_t p = 0;
        while (p < line.size()) {
            const size_t sp = line.find_first_of(" \t", p);
            const std::string kv = line.substr(p, sp == std::string::npos ? std::string::npos : sp - p);
            p = sp == std::string::npos ? line.size() : sp + 1;
            while (p < line.size() && (line[p] == ' ' || line[p] == '\t')) ++p;
            const size_t eq = kv.find('=');
            if (eq == std::string::npos) {
                err = "record line " + std::to_string(ln) + " is not a key=value pair: " + kv;
                bad = true;
                break;
            }
            const std::string k = kv.substr(0, eq), v = kv.substr(eq + 1);
            if (k == "layer") { o.layer = std::atoi(v.c_str()); has_layer = true; }
            else if (k == "expert") { o.expert = std::atoi(v.c_str()); has_expert = true; }
            else if (k == "row") o.row_id = std::atoll(v.c_str());
            else if (k == "gen") o.generation = std::atoll(v.c_str());
            else if (k == "crc64") o.payload_crc64 = std::strtoull(v.c_str(), nullptr, 0);
            else if (k == "seat") o.seat_hint = std::atoi(v.c_str());
            else if (k == "organ") o.organ_id = v;
            else if (k == "quant") o.quant_target = v;
            else if (k == "gate") o.gate = v;
            else if (k == "bank") o.bank = v;
            else if (k == "base") o.base_ref = v;
            else if (k == "tag") {
                if (!bank128::tag_known(bank128::tag_from_name(v))) {
                    err = "record line " + std::to_string(ln) + " names a format_tag " +
                          (bank128::tag_reserved_name(v)
                               ? "the bank128 dictionary has only reserved a slot for: "
                               : "outside the bank128 dictionary: ") +
                          v;
                    bad = true;
                    break;
                }
                o.format_tag = v;
            }
            else {
                err = "record line " + std::to_string(ln) + " names a key this engine does not know: " + k;
                bad = true;
                break;
            }
        }
        if (bad) return false;
        if (!has_layer || !has_expert) {
            err = "record line " + std::to_string(ln) + " names no layer and expert";
            return false;
        }
        if (o.layer < 0 || o.expert < 0) {
            err = "record line " + std::to_string(ln) + " is layer " + std::to_string(o.layer) + ", expert " +
                  std::to_string(o.expert);
            return false;
        }
        bool dupe = false;
        for (const std::pair<int, int>& s : seen)
            if (s.first == o.layer && s.second == o.expert) dupe = true;
        if (dupe) {
            err = "record line " + std::to_string(ln) + " is layer " + std::to_string(o.layer) + ", expert " +
                  std::to_string(o.expert) + " again: two records would seat one organ twice";
            return false;
        }
        seen.push_back({o.layer, o.expert});
        out.push_back(o);
        if (!more) break;
    }
    return true;
}

// The same list out of a file. The path is the operator's, not the catalog's -- a record list is a small text
// ledger an operator edits, and the asset it points at is what the catalog vouches for.
inline bool load_records(const std::string& path, std::vector<Organ>& out, std::string& err) {
    std::FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) {
        err = path + ": cannot open the naturalization record list";
        return false;
    }
    std::string text;
    char buf[4096];
    size_t got = 0;
    while ((got = std::fread(buf, 1, sizeof(buf), f)) > 0) text.append(buf, got);
    const bool bad = std::ferror(f) != 0;
    std::fclose(f);
    if (bad) {
        err = path + ": cannot read the naturalization record list";
        return false;
    }
    return parse_records(text, out, err);
}

// ------------------------------------------------------------------ the same list, off the catalog (Step 4d)
//
// Step 2's graduation writes graduates.txt by hand because the distillation run is the only party that knows which
// organ it grew and which generation of it. A manifest written by Step 1d's cut or Step 2's encode-delta knows the
// same things about its own bytes: the row, the row's check value, the tag, and the base_digest the difference was
// learned on. `generation` is left at 0 here on purpose -- the catalog states no distillation generation, and the
// engine's seat stamp treats 0 as "the ledger that named this organ did not say", which is the truth.
//
// A difference with no whole-row bank under it gets no organ at all: engine.cu:2574 refuses an organ whose `base=`
// is empty, and refusing it here keeps the count next to the reason instead of twenty lines later.
struct CatalogOrganCounts {
    int organs = 0;      // organs handed back, in absolute row order
    int lowrank = 0, chan = 0, plane = 0;   // ... by the tag the bank carries
    int no_base = 0;     // no whole-row asset answers that number, so the difference has no named base
    int route = 0;       // 3.3: a platter shuts a decode miss out, and a seat is what the next decode reads
    int absent = 0;      // the difference bank is not there at the size its ledger recorded
};

// One organ per difference row the shelf answers, with `base_ref` set to whatever whole-row asset answers the same
// absolute number -- which is the whole point of putting differences on the catalog: the seat, the base and the
// tier they sleep on come out of one manifest instead of two files somebody has to keep in step.
inline bool records_from_catalog(const l4cat::Ledger& L, int nl, int nexp, std::vector<Organ>& out,
                                 CatalogOrganCounts& c) {
    out.clear();
    if (nl <= 0 || nexp <= 0) return false;
    const long long n = (long long) nl * (long long) nexp;
    for (long long g = 0; g < n; ++g) {
        const l4cat::DeltaAnswer* d = L.delta_answer(g);
        if (!d) continue;
        if (!d->present) { ++c.absent; continue; }
        std::string re;
        if (!L.delta_route_ok(g, (unsigned char) fnx::tier::RouteDecodeHot, re)) { ++c.route; continue; }
        const l4cat::Answer* under = L.answer(g);
        const l4cat::DeltaAnswer held = *d;
        const fnx::tier::Asset* rec = L.asset_of(held);
        const fnx::tier::Asset* base_rec = (under && under->bank) ? L.asset_of(*under) : nullptr;
        if (!rec) { ++c.no_base; continue; }
        Organ o;
        o.layer = (int) (g / nexp);
        o.expert = (int) (g % nexp);
        o.row_id = held.row_id;
        o.payload_crc64 = held.row_crc64;      // the very value engine.cu:2599 compares against the bank's row
        o.bank = rec->path_knob;
        o.base_ref = base_rec ? base_rec->path_knob : std::string();
        o.format_tag = bank128::tag_name(held.tag);
        // The graduation's own name for the organ: the asset's model and the row inside it. Two ledgers naming the
        // same row say so here rather than in a seat that cannot tell them apart.
        if (const fnx::tier::Entry* en = L.catalog().at((std::size_t) held.ledger))
            o.organ_id = en->manifest.model_id + "-r" + std::to_string(held.row_id);
        else
            o.organ_id = "layer " + std::to_string(o.layer) + ", expert " + std::to_string(o.expert);
        if (o.base_ref.empty()) {
            ++c.no_base;
            continue;   // a difference with no base named is a difference that cannot be checked against its weights
        }
        out.push_back(std::move(o));
        ++c.organs;
        if (held.tag == bank128::TagLowrankDelta) ++c.lowrank;
        else if (held.tag == bank128::TagActiveChanDelta) ++c.chan;
        else if (held.tag == bank128::TagBitplaneSlice) ++c.plane;
    }
    return true;   // an empty list is a fact about the ledgers, not a parse failure
}

// ------------------------------------------------------------------ the payload's shape
//
// Whether an organ's bytes are a whole row this build can seat, or half a story that needs a base added to them.
// A delta tag is not a broken record: a graduation is allowed to write one, and the manifest, the index and this
// ledger all carry the name through untouched.  It is a promise this build does not keep yet -- seating a delta as
// if it were a row would answer that layer wrong, which costs more than not seating it at all -- so the engine
// asks this before it plans a seat and refuses the organ with its tag named.  Step 2 decodes them.
inline bool organ_is_delta(const Organ& o) { return bank128::delta_tag(bank128::tag_from_name(o.format_tag)); }

// The refusal, said once so the tier and the cards say the same sentence about the same organ.
inline std::string delta_refusal(const Organ& o) {
    return "organ " + (o.organ_id.empty() ? std::string("layer ") + std::to_string(o.layer) + ", expert " +
                                                 std::to_string(o.expert)
                                          : o.organ_id) +
           " carries " + o.format_tag + ": its bytes add onto a base, and this build seats whole rows";
}

// ------------------------------------------------------------------ one row, shared by the cards
//
// A `.bank128` row is a whole expert -- the graduation wrote it as one payload, with one check value -- and a card's
// seat holds one card's slice of it.  TP=2 answers a MoE layer by summing the two slices, so the row and the seats
// are the same bytes seen at two widths -- but not laid out in card order.  The row a bank holds is the row
// expert_fill.hpp's row_geometry() and fill_row() cut out of the model, because a bank is cut from the file and not
// from a card: the full gate rows, then the full up rows, then the down matrix's rows at the full FF width.  A
// card's seat is the same expert at the card's own FF slice: its gate rows, its up rows, and its own whole
// 32-value blocks of every down row.  When the slices tile the FF width the two views hold the same number of
// bytes -- which is exactly why an arithmetic sum agrees while the bytes underneath it sit somewhere else, and a
// seat written from somewhere else answers the layer with weights read in a block format they were not written in.
// That is the silent kind of wrong, and under a CUDA graph it is also the expensive kind.
//
// So two questions get two answers, both arithmetic and nothing else.  `row_slices` answers whether the row and the
// seats agree in size at all: `row_bytes` is what the index says the row is (bank128::Row::bytes), `card_bytes[c]`
// is what card c's seat holds for that layer -- its own `gu_e_stride` plus its own `down_e_stride`, the two a slot
// is written with -- and a disagreement is refused with both numbers named, because the operator who has to read the
// log is the one who knows which of the two is wrong.  `wide_geometry` and `gather_card` below answer where a card's
// bytes live inside the row, and they are the ones engine.cu seats from.
struct Slice {
    std::size_t off = 0;     // where this card's slice begins inside the row
    std::size_t bytes = 0;   // and how many bytes it is
};

inline bool row_slices(std::size_t row_bytes, const std::size_t* card_bytes, int n_cards, Slice* out,
                       std::string& err) {
    if (n_cards <= 0) {
        err = "a row was asked to divide between " + std::to_string(n_cards) + " cards";
        return false;
    }
    if (!card_bytes) {
        err = "the slices of " + std::to_string(n_cards) + " cards were not given";
        return false;
    }
    for (int c = 0; c < n_cards; ++c)
        if (card_bytes[c] == 0) {
            err = "card " + std::to_string(c) + " claims no slice of a " + std::to_string(row_bytes) +
                  " byte row: every card that answers a layer holds part of it";
            return false;
        }
    std::size_t total = 0;
    for (int c = 0; c < n_cards; ++c) total += card_bytes[c];
    if (total != row_bytes) {
        err = std::to_string(row_bytes) + " bytes of row are not the " + std::to_string(total) +
              " bytes the " + std::to_string(n_cards) + " card slices add up to";
        return false;
    }
    if (!out) {
        err = "the row's " + std::to_string(n_cards) + " slices were asked for with nowhere to write them";
        return false;
    }
    std::size_t at = 0;
    for (int c = 0; c < n_cards; ++c) {
        out[c].off = at;
        out[c].bytes = card_bytes[c];
        at += card_bytes[c];
    }
    return true;
}

// ------------------------------------------------------------------ where a card's bytes actually sit
//
// The row a bank holds, in the order the bytes come out of it:
//
//     gate rows [0, ffn) at the model's input width | up rows [0, ffn) | down row j = ffn values, for every j
//
// and card c's seat, in the order a slot is written (`gu_e_stride` at the slot's start, `down_e_stride` at its
// `dn_off`):
//
//     gate rows [ff0, ff1) | up rows [ff0, ff1) | down row j = the 32-value blocks [ff0/32, ff1/32)
//
// Nothing here guesses a shape: every number is one the cards themselves report, and the checks below are the ones
// expert_fill.hpp already makes when it cuts a row out of a model (`row_geometry`, which refuses a slice that is
// not whole 32-value blocks and demands the same type and shape behind gate and up).  A card set that does not tile
// the FF width -- a gap, an overlap, a card that disagrees with its sibling about the layer, or a seat whose halves
// are not its own slice -- is refused with both numbers named rather than seated, because a seat built on a guess
// here is a wrong answer that nobody can see from the outside.
struct CardGeo {
    int ff0 = 0, ff1 = 0;             // this card's half-open slice of the FF width, in values
    std::size_t gu_row_bytes = 0;     // one gate row, and one up row, at the model's input width
    std::size_t gu_n_in = 0;          // values in one of those rows
    std::size_t dn_n_out = 0;         // down's rows: the model's width, which every card holds whole
    std::size_t dn_type_bytes = 0;    // one whole 32-value block of a down row
    std::size_t gu_stride = 0;        // what this card's seat holds for gate|up
    std::size_t dn_stride = 0;        // ... and for down
};

struct WideGeo {
    std::vector<CardGeo> cards;
    int ffn = 0;                      // the FF width the row was cut at
    std::size_t gu_row_bytes = 0, gu_n_in = 0, dn_n_out = 0, dn_type_bytes = 0;
    std::size_t gu_bytes = 0;         // gate and up laid end to end: 2 * ffn * gu_row_bytes
    std::size_t dn_row_bytes = 0;     // one down row at the full FF width
    std::size_t dn_bytes = 0;
    std::size_t bytes = 0;            // the row a bank holds, and a delta is measured over
    std::size_t chans = 0;            // ... as this many numbers
};

// The row and the seats, from the cards the engine is holding.  On a refusal `out` is the empty geometry it started
// with, and `err` names both figures so the log says which side of the pair is the odd one.
inline bool wide_geometry(const CardGeo* cards, int n_cards, WideGeo& out, std::string& err) {
    out = WideGeo{};
    if (n_cards <= 0) {
        err = "a row was asked to divide between " + std::to_string(n_cards) + " cards";
        return false;
    }
    if (!cards) {
        err = "the FF slices of " + std::to_string(n_cards) + " cards were not given";
        return false;
    }
    out.cards.assign(cards, cards + (size_t) n_cards);
    for (int c = 0; c < n_cards; ++c) {
        const CardGeo& g = out.cards[(size_t) c];
        if (g.ff1 <= g.ff0) {
            err = "card " + std::to_string(c) + " holds FF rows [" + std::to_string(g.ff0) + ", " +
                  std::to_string(g.ff1) + "): a card that answers a layer holds some of them";
            return false;
        }
        if (g.ff0 % 32 || g.ff1 % 32) {
            err = "card " + std::to_string(c) + "'s FF slice [" + std::to_string(g.ff0) + ", " +
                  std::to_string(g.ff1) + ") is not whole 32-value blocks, which is the only width a down row cuts at";
            return false;
        }
        if (!g.gu_row_bytes || !g.gu_n_in || !g.dn_n_out || !g.dn_type_bytes) {
            err = "card " + std::to_string(c) + " describes the layer as " + std::to_string(g.gu_row_bytes) +
                  " bytes a gate row, " + std::to_string(g.gu_n_in) + " values in one, " + std::to_string(g.dn_n_out) +
                  " down rows and " + std::to_string(g.dn_type_bytes) + " bytes a 32-value block";
            return false;
        }
        if (c > 0) {
            const CardGeo& a = out.cards[0];
            if (g.gu_row_bytes != a.gu_row_bytes || g.gu_n_in != a.gu_n_in || g.dn_n_out != a.dn_n_out ||
                g.dn_type_bytes != a.dn_type_bytes) {
                err = "card 0 and card " + std::to_string(c) + " are not the same layer: " +
                      std::to_string(a.gu_row_bytes) + " bytes a gate row of " + std::to_string(a.gu_n_in) +
                      " values, " + std::to_string(a.dn_n_out) + " down rows of " + std::to_string(a.dn_type_bytes) +
                      " bytes a block against " + std::to_string(g.gu_row_bytes) + ", " + std::to_string(g.gu_n_in) +
                      ", " + std::to_string(g.dn_n_out) + " and " + std::to_string(g.dn_type_bytes);
                return false;
            }
        }
        // The seat's two halves have to be this card's slice and nothing else: the copies are made at those widths,
        // so a seat that is the slice plus padding, or the slice of another card, moves bytes without saying so.
        const std::size_t half = (std::size_t) (g.ff1 - g.ff0) * g.gu_row_bytes;
        if (g.gu_stride != 2 * half) {
            err = "card " + std::to_string(c) + " seats gate|up as " + std::to_string(g.gu_stride) +
                  " bytes and its FF slice [" + std::to_string(g.ff0) + ", " + std::to_string(g.ff1) + ") is " +
                  std::to_string(2 * half) + ": two matrices of " + std::to_string(half) +
                  " bytes each, gate's rows and then up's";
            return false;
        }
        const std::size_t rb_dn = ((std::size_t) (g.ff1 - g.ff0) / 32) * g.dn_type_bytes;
        if (g.dn_stride != g.dn_n_out * rb_dn) {
            err = "card " + std::to_string(c) + " seats down as " + std::to_string(g.dn_stride) + " bytes and its FF "
                  "slice cuts " + std::to_string(g.dn_n_out) + " rows of " + std::to_string(rb_dn);
            return false;
        }
    }
    // ---- the slices have to cover [0, ffn) exactly once. Sorted by where each one starts, the first starts at 0,
    // every next one starts where the one before it ended, and the last ends at ffn. A gap means a range of FF rows
    // nobody seats, and both cards around it are named, because "which card was supposed to hold row 320" is the
    // question the operator has to answer.
    std::vector<int> ord;
    ord.reserve((size_t) n_cards);
    for (int c = 0; c < n_cards; ++c) ord.push_back(c);
    for (size_t i = 1; i < ord.size(); ++i) {
        const int key = ord[i];
        const int key_ff0 = out.cards[(size_t) key].ff0;
        size_t j = i;
        while (j > 0 && out.cards[(size_t) ord[j - 1]].ff0 > key_ff0) {
            ord[j] = ord[j - 1];
            --j;
        }
        ord[j] = key;
    }
    // (a straight insertion sort over at most a handful of cards: no <algorithm>, and no order that depends on a
    // hash or a thread, which is what a restart has to be able to reproduce)
    if (out.cards[(size_t) ord[0]].ff0 != 0) {
        err = "no card holds FF row 0: the lowest slice starts at " + std::to_string(out.cards[(size_t) ord[0]].ff0);
        return false;
    }
    for (size_t i = 1; i < ord.size(); ++i) {
        const CardGeo& prev = out.cards[(size_t) ord[i - 1]];
        const CardGeo& now = out.cards[(size_t) ord[i]];
        if (now.ff0 != prev.ff1) {
            err = "FF row " + std::to_string(prev.ff1) + " belongs to no card: card " + std::to_string(ord[i - 1]) +
                  " ends its slice there and card " + std::to_string(ord[i]) + " starts its own at " +
                  std::to_string(now.ff0);
            return false;
        }
    }
    const CardGeo& last = out.cards[(size_t) ord[ord.size() - 1]];
    out.ffn = last.ff1;
    out.gu_row_bytes = out.cards[(size_t) ord[0]].gu_row_bytes;
    out.gu_n_in = out.cards[(size_t) ord[0]].gu_n_in;
    out.dn_n_out = out.cards[(size_t) ord[0]].dn_n_out;
    out.dn_type_bytes = out.cards[(size_t) ord[0]].dn_type_bytes;
    out.gu_bytes = 2 * (size_t) out.ffn * out.gu_row_bytes;
    out.dn_row_bytes = ((size_t) out.ffn / 32) * out.dn_type_bytes;
    out.dn_bytes = out.dn_n_out * out.dn_row_bytes;
    out.bytes = out.gu_bytes + out.dn_bytes;
    out.chans = 2 * (size_t) out.ffn * out.gu_n_in + out.dn_n_out * (size_t) out.ffn;
    if (!out.bytes || !out.chans) {
        err = "FF rows [0, " + std::to_string(out.ffn) + ") leave a row of " + std::to_string(out.bytes) +
              " bytes and " + std::to_string(out.chans) + " numbers";
        return false;
    }
    return true;
}

// The row a bank holds, and one card's seat, in `dst`.  `wide` has to be exactly the row the geometry describes, and
// `dst` at least what this card's seat holds; both are refused with the numbers named rather than trimmed.  The
// gate|up half is two memcpys and the down half one per output row, so a 2.5 MB seat is gathered in the time it
// takes to copy it, and nothing is expanded a second time (design 1.2's no-bulk-expansion rule).
inline bool gather_card(const WideGeo& g, int card, const unsigned char* wide, std::size_t wide_bytes,
                        unsigned char* dst, std::size_t dst_bytes, std::string& err) {
    const int n = (int) g.cards.size();
    if (g.bytes == 0 || n == 0) {
        err = "a row was gathered before its geometry was agreed";
        return false;
    }
    if (card < 0 || card >= n) {
        err = "card " + std::to_string(card) + " was asked for a slice of a row held by " + std::to_string(n) +
              " card(s)";
        return false;
    }
    if (!wide) {
        err = "the wide row card " + std::to_string(card) + " was asked to gather is not there";
        return false;
    }
    if (!dst) {
        err = "card " + std::to_string(card) + "'s seat was asked for with nowhere to write it";
        return false;
    }
    if (wide_bytes != g.bytes) {
        err = std::to_string(wide_bytes) + " bytes were handed over for a row of " + std::to_string(g.bytes) +
              ": a card gathers a row, not part of one";
        return false;
    }
    const CardGeo& c = g.cards[(size_t) card];
    const std::size_t need = c.gu_stride + c.dn_stride;
    if (dst_bytes < need) {
        err = "card " + std::to_string(card) + "'s seat holds " + std::to_string(dst_bytes) +
              " bytes and its slice needs " + std::to_string(need);
        return false;
    }
    const std::size_t half = (std::size_t) (c.ff1 - c.ff0) * c.gu_row_bytes;
    const std::size_t gu_from = (std::size_t) c.ff0 * c.gu_row_bytes;
    const std::size_t up_at = g.gu_bytes / 2;   // up's rows begin where gate's end
    std::memcpy(dst, wide + gu_from, half);
    std::memcpy(dst + half, wide + up_at + gu_from, half);
    const std::size_t rb_dn = ((std::size_t) (c.ff1 - c.ff0) / 32) * c.dn_type_bytes;
    const std::size_t blk_from = ((std::size_t) c.ff0 / 32) * c.dn_type_bytes;
    const unsigned char* src = wide + g.gu_bytes + blk_from;
    unsigned char* out = dst + c.gu_stride;
    for (std::size_t j = 0; j < g.dn_n_out; ++j)
        std::memcpy(out + j * rb_dn, src + j * g.dn_row_bytes, rb_dn);
    return true;
}

// ------------------------------------------------------------------ the knobs
//
// The switch's own answer is the engine's one rule: exactly "1" means on (zero_boot.hpp's env_says).
inline bool knob_says(const char* v) { return v != nullptr && v[0] == '1' && v[1] == '\0'; }

// Read once for the life of the process: a seat layout decided half-way through a run would be a layout the plan
// never asked for.
inline bool on() {
    static const bool yes = knob_says(std::getenv("FNX_L2_NATURALIZE"));
    return yes;
}

// Whether this build decodes a delta, or says what it has always said about one.  Off (the default) is Step 1's
// engine exactly: a delta organ is refused with delta_refusal()'s sentence, its bytes never read.  On is Step 2b:
// the record's base is opened, its digest compared with the one the delta was cut against, and the row rebuilt one
// at a time (split/src/delta_decode.hpp).  Read once, like every other knob here: a build that decides half-way
// through a run which rows it believes would seat some organs twice and lose others.
inline bool delta_on() {
    static const bool yes = knob_says(std::getenv("FNX_L2_NAT_DELTA"));
    return yes;
}

// How many organs one process may seat at all. A quota of 0 -- the default -- is the switch being on but nobody
// having asked for a seat yet, and it means the pass reads nothing and writes nothing.
inline constexpr int QUOTA_CEILING = 4096;
inline int clamp_quota(int asked) { return asked < 0 ? 0 : (asked > QUOTA_CEILING ? QUOTA_CEILING : asked); }
inline int quota() {
    static const int n = clamp_quota(std::atoi(std::getenv("FNX_L2_NATURALIZE_QUOTA") ?
                                               std::getenv("FNX_L2_NATURALIZE_QUOTA") : "0"));
    return n;
}

// The record list this process reads. Unset is not an error: on with no list is a pass that plans nothing.
inline const char* src() {
    static const char* p = std::getenv("FNX_L2_NATURALIZE_SRC");
    return p;
}

// ------------------------------------------------------------------ the quiet boundary
//
// Who has to be standing still before a seat may change. The four answers come from the caller, which is the only
// place that knows them; this says what "still" means so a caller cannot decide a narrower quiet on its own.
struct Quiet {
    bool stream_synced = false;      // every card's stream drained: no copy is still on its way to a seat
    bool no_graph_inflight = false;  // no CUDA graph is reading the tables this pass is about to write
    bool lease_zero = false;         // no 128 MiB bank is lent out (l2_offload.cu:4287's lease count)
    bool host_idle = false;          // both decode workers say no weight is being read (dec::host_idle)
};

inline bool may_write(const Quiet& q, std::string* why = nullptr) {
    const char* miss = !q.stream_synced ? "a card's stream is still copying"
                     : !q.no_graph_inflight ? "a CUDA graph is still reading the tables"
                     : !q.lease_zero ? "a bank is leased out"
                     : !q.host_idle ? "a decode worker is reading weights"
                     : nullptr;
    if (!miss) return true;
    if (why) *why = miss;
    return false;
}

// ------------------------------------------------------------------ the cards' seats, as the caller sees them
//
// Four questions, answered per card, in the shapes the engine already holds them in: which pool a layer's rows
// live in, how many slots that pool has, which global slot an expert's answer comes out of (-1 when the card has
// no seat for it), and who owns one seat of one pool. A desk test answers them out of two vectors; the engine
// answers them out of its CardW mirrors after a sync, which is the only moment they are true.
struct Seats {
    const void* ctx = nullptr;
    int n_layers = 0;
    int n_experts = 0;
    int n_cards = 0;
    int (*pool_of)(const void* ctx, int layer) = nullptr;
    int (*pool_seats)(const void* ctx, int pool) = nullptr;
    int (*slot_of)(const void* ctx, int card, int expert) = nullptr;
    int (*owner)(const void* ctx, int card, int pool, int seat) = nullptr;
    // The route file's heat, one entry per expert id (layer * n_experts + expert).  The engine's copy is the
    // profile's own double column -- Model::score, model.hpp:316 -- so the ledger compares what the residency plan
    // compares and never rescales it into an int and loses the order near the bottom, which is exactly the end of
    // the list an organ buys a seat from.  Null when nothing is known.
    const double* score = nullptr;
};

// What became of one organ.  A plan is asked about a slice of the ledger at a time (the quota, and the organs the
// cards' own seats have not answered yet), so the only way a run can say at the end what happened to every line the
// operator wrote is to remember these codes per organ and add them up once.  They are codes, not a counter: an
// organ seated in one pass stays seated, and an organ that was only free because its turn had not come is not the
// same as an organ no card can hold.
inline constexpr int OUT_NONE = 0;      // this plan was not asked about it
inline constexpr int OUT_SEATED = 1;    // every card holds it, or has a seat reserved for it in this plan
inline constexpr int OUT_HELD = 2;      // every card already seated it before the plan: nothing to move
inline constexpr int OUT_NO_ROOM = 3;   // a card cannot hold it at all: no seat anywhere
inline constexpr int OUT_REFUSED = 4;   // the record does not describe this model

// One card's part of seating one organ: the pool and seat it takes, and who was sitting there. A victim of EMPTY
// means the seat was free, and `victim_slot` is that expert's old slot number (EMPTY for a free seat), which is
// exactly what an undo has to put back.
struct Move {
    int card = 0;
    int pool = EMPTY;
    int seat = EMPTY;
    int victim = EMPTY;
    int victim_slot = EMPTY;
    bool taken = false;
};

// One organ, seated on every card or on none.
struct Action {
    int organ = -1;         // index into the record list
    int expert = -1;        // layer * n_experts + expert, the number the tables index by
    Move card[8];
    int cards_used = 0;
    // Which generation of the caller's ledger this seat's answer belongs to. plan() cannot know it -- only the
    // party that filled the seat and wrote the line does -- so the writer stamps it before it applies the plan.
    // 0 says no line was written, and an undo then forgets the row the way a reshaped arena does.
    unsigned long long seated_gen = 0;
};

struct Plan {
    std::vector<Action> actions;
    int seated = 0;         // organs this plan puts on every card that can hold them
    int held = 0;           // organs already seated everywhere: nothing to do, and nothing to log every tick
    int no_room = 0;        // organs a card cannot hold at all
    int cut = 0;            // organs the quota would not let through
    int refused = 0;        // records that do not describe this model
    std::string why;        // the first refusal's reason, so one bad line says what it got wrong
    // One OUT_ code per organ, in the caller's own order.  `held` and `no_room` above answer for the organs this
    // plan was handed, and a plan is asked for a slice of the ledger at a time; the engine's closing line answers
    // for the whole ledger, so it keeps its own tally of these codes rather than printing one pass as if it were
    // the whole run.  Organs the quota cut stay OUT_NONE: no card was asked about them, so nothing was decided.
    std::vector<int> outcome;
};

// The ledger added up once, in the shape the engine's closing line prints.  A plan answers for the slice it was
// handed; a run answers for the ledger, and the only honest way to do that is to count each organ once.  `whole()`
// is the invariant the runner reads: seats, the cards' own answers, the seats no card can give and the refusals
// together are the records the operator wrote -- never more.
struct Tally {
    int seated = 0, answered = 0, noroom = 0, refused = 0;
    int whole() const { return seated + answered + noroom + refused; }
};

// Fold one boundary's codes into the verdicts the run keeps.  A seat an earlier boundary filled stays filled in the
// ledger's eyes, and a boundary that was not asked about an organ decides nothing about it.  This is the loop the
// engine runs and the desk test drives; keeping it here is what lets a desk reproduce a boot's sentence.
inline void fold(std::vector<int>& verdict, const std::vector<int>& ready_org, const std::vector<int>& outcome) {
    for (std::size_t j = 0; j < outcome.size() && j < ready_org.size(); ++j) {
        const int k = ready_org[j];
        if (k < 0 || k >= (int) verdict.size()) continue;
        const int code = outcome[j];
        if (verdict[k] == OUT_SEATED || code == OUT_NONE) continue;
        if (code == OUT_HELD || code == OUT_NO_ROOM || code == OUT_SEATED) verdict[k] = code;
    }
}

// Add the ledger up.  `landed` is the caller's per-organ proof that a seat's bytes really arrived; an organ the run
// filled is one seat however many times the arena takes it back and the run fills it again, and it is never the
// cards' own answer even when a later boundary -- correctly -- finds it seated.  Without that proof a repeat landing
// reads as a fresh seat: run/20261224-032246's Run 12a printed "48 of 48 seat(s) hold ... 33 organ(s) already
// answered" out of a 48-organ graduation, because the engine summed its landings instead of counting its seats.
// An empty `landed` means the verdicts are the whole story, which is what a desk with no copies to make says.
inline Tally tally(const std::vector<int>& verdict, const std::vector<unsigned char>& landed = {}) {
    Tally t;
    for (std::size_t k = 0; k < verdict.size(); ++k) {
        if (k < landed.size() && landed[k]) {
            ++t.seated;   // this run put the organ on the cards: counted once, whatever a later plan called it
            continue;
        }
        if (verdict[k] == OUT_SEATED) ++t.seated;
        else if (verdict[k] == OUT_HELD) ++t.answered;
        else if (verdict[k] == OUT_NO_ROOM) ++t.noroom;
        else if (verdict[k] == OUT_REFUSED) ++t.refused;
    }
    return t;
}

// A seat this plan has already handed over, remembered while the caller's mirrors still say otherwise. Small
// enough to walk: a plan is a quota, and a quota is capped at 4,096.
struct Taken {
    long long key = -1;   // card * (1<<40) + pool * (1<<20) + seat, the three in one number
    int owner = EMPTY;
};
inline long long seat_key(int card, int pool, int seat) {
    return ((long long) card << 42) + ((long long) (pool + 1) << 21) + (long long) seat;
}

// The seat one card should give this organ, or an untaken Move.
//
// A seat hint is honoured only while it is free, because a hint written in one generation is a suggestion to the
// next one and an occupied seat is somebody's answer right now. Past that: the pool's lowest free seat, and then
// the coldest owner by the route file's heat, with the largest expert id winning a tie so the choice never rides on
// the order the owners were read back in.
inline Move pick_seat(const Seats& cards, const Organ& o, int card, int pool, const std::vector<Taken>& taken) {
    Move mv;
    mv.card = card;
    mv.pool = pool;
    const int n = cards.pool_seats ? cards.pool_seats(cards.ctx, pool) : 0;
    if (n <= 0) return mv;
    // A hint is a seat one generation already paid for.  It is honoured while it is free, and never by
    // evicting whoever is answering from it now: that somebody is a live row, and a hint is only a memory.
    // Past a free hint the walk below is the ordinary one -- lowest free seat, then the coldest owner.
    if (o.seat_hint >= 0 && o.seat_hint < n) {
        const long long hk = seat_key(card, pool, o.seat_hint);
        int hone = cards.owner ? cards.owner(cards.ctx, card, pool, o.seat_hint) : EMPTY;
        bool taken_already = false;
        for (const Taken& t : taken)
            if (t.key == hk) { hone = t.owner; taken_already = (t.owner == RESERVED); }
        if (!taken_already && hone == EMPTY) {
            mv.seat = o.seat_hint;
            mv.victim = EMPTY;
            mv.taken = true;
            return mv;
        }
    }
    int best = EMPTY, best_owner = EMPTY;
    double best_score = 0.0;
    for (int s = 0; s < n; ++s) {
        const long long k = seat_key(card, pool, s);
        int own = cards.owner ? cards.owner(cards.ctx, card, pool, s) : EMPTY;
        bool reserved = false;
        for (const Taken& t : taken)
            if (t.key == k) { own = t.owner; reserved = (t.owner == RESERVED); }
        if (reserved) continue;   // an earlier organ in this plan answers from here already
        if (own == EMPTY) { mv.seat = s; mv.victim = EMPTY; mv.taken = true; return mv; }
        const double sc = cards.score && own >= 0 ? cards.score[own] : 0.0;
        // The coldest owner pays, and a tie goes to the largest expert id -- compared on the owner, not on the
        // seat number: two boards that recorded the same owners in a different order would otherwise send two
        // different rows home, and design 4.1's determinism promise is exactly about that.
        if (best == EMPTY || sc < best_score || (sc == best_score && own > best_owner)) {
            best = s;
            best_score = sc;
            best_owner = own;
        }
    }
    if (best == EMPTY) return mv;
    mv.seat = best;
    mv.victim = best_owner;
    mv.taken = mv.victim >= 0;   // a seat this plan gave away was stepped over above, never stolen back
    return mv;
}

// The plan, in the record list's own order and no other.
inline Plan plan(const std::vector<Organ>& organs, const Seats& cards, int quota_ask) {
    Plan p;
    p.outcome.assign(organs.size(), OUT_NONE);
    if (cards.n_cards <= 0 || cards.n_layers <= 0 || cards.n_experts <= 0 || !cards.pool_of || !cards.slot_of)
        return p;
    const int limit = clamp_quota(quota_ask);
    if (limit <= 0) {
        p.cut = (int) organs.size();
        return p;
    }
    std::vector<Taken> taken;
    for (size_t k = 0; k < organs.size(); ++k) {
        const Organ& o = organs[k];
        if ((int) p.actions.size() >= limit) { ++p.cut; continue; }
        if (o.layer >= cards.n_layers || o.expert >= cards.n_experts) {
            ++p.refused;
            p.outcome[k] = OUT_REFUSED;
            if (p.why.empty())
                p.why = "record " + std::to_string(k) + " is layer " + std::to_string(o.layer) + ", expert " +
                        std::to_string(o.expert) + " of a " + std::to_string(cards.n_layers) + " x " +
                        std::to_string(cards.n_experts) + " model";
            continue;
        }
        const int expert = o.layer * cards.n_experts + o.expert;
        Action a;
        a.organ = (int) k;
        a.expert = expert;
        bool all = true, every_card_holds = true;
        for (int c = 0; c < cards.n_cards; ++c) {
            if (cards.slot_of && cards.slot_of(cards.ctx, c, expert) >= 0) continue;   // this card already holds it
            every_card_holds = false;
            const int pool = cards.pool_of(cards.ctx, o.layer);
            if (pool < 0) { all = false; break; }
            Move mv = pick_seat(cards, o, c, pool, taken);
            if (!mv.taken) { all = false; break; }
            if (mv.victim >= 0 && cards.slot_of)
                mv.victim_slot = cards.slot_of(cards.ctx, c, mv.victim);
            a.card[c] = mv;
            a.cards_used = a.cards_used > c + 1 ? a.cards_used : c + 1;
        }
        if (!all) {                                 // one card short is no seat at all: seat it nowhere
            ++p.no_room;
            p.outcome[k] = OUT_NO_ROOM;
            continue;
        }
        if (every_card_holds) {                     // the cards gave this answer before the ledger was read
            ++p.held;
            p.outcome[k] = OUT_HELD;
            continue;
        }
        for (int c = 0; c < cards.n_cards; ++c) {
            if (!a.card[c].taken) continue;
            taken.push_back({seat_key(c, a.card[c].pool, a.card[c].seat), RESERVED});
        }
        p.actions.push_back(a);
        ++p.seated;
        p.outcome[k] = OUT_SEATED;
    }
    return p;
}

// Where the writes go: the same four numbers, applied to the caller's mirrors. The engine's writer does the CUDA
// copies and then calls these to keep its own mirrors true; a desk test calls them on vectors and reads them back.
struct Write {
    void* ctx = nullptr;
    void (*set_slot_of)(void* ctx, int card, int expert, int slot) = nullptr;
    void (*set_owner)(void* ctx, int card, int pool, int seat, int owner) = nullptr;
};

// The global slot number one seat answers with. The caller owns the arithmetic -- the engine's is
// `ec.s0[pool] + seat` -- because only it knows its pools' first slots.
struct SlotBase {
    const void* ctx = nullptr;
    int (*first_slot)(const void* ctx, int pool) = nullptr;
};

inline void apply(const Plan& p, const Write& w, const SlotBase& sb) {
    for (const Action& a : p.actions)
        for (int c = 0; c < a.cards_used; ++c) {
            const Move& mv = a.card[c];
            if (!mv.taken) continue;
            if (w.set_owner) w.set_owner(w.ctx, c, mv.pool, mv.seat, a.expert);
            if (w.set_slot_of) {
                w.set_slot_of(w.ctx, c, a.expert, sb.first_slot ? sb.first_slot(sb.ctx, mv.pool) + mv.seat : mv.seat);
                // The row this seat displaced answers from the tier now.  Leave its slot pointing here and the
                // card reads the organ's bytes twice and the displaced row not at all.
                if (mv.victim >= 0) w.set_slot_of(w.ctx, c, mv.victim, EMPTY);
            }
        }
}

// Who hands back the ledger line a seat carries. The Step 2c swap ledger (l2_evac_book.hpp's Ledger) is keyed by
// exactly the number Action::expert holds -- the model's own wide row -- so one organ is one line however many cards
// it sits on, and the hook is called once per action.  An organ whose bytes landed wrote a line naming what the seat
// holds; a plan that hands the seat back without saying so leaves the ledger promising a base that is no longer in
// front of it, which is a wrong count at best and a difference added onto somebody else's weights at worst.
//
// Null (the default) is every caller that carries no ledger, and it changes nothing about the seats: the eight
// desk calls that existed before this hook are exactly that call.
struct Cancel {
    void* ctx = nullptr;
    bool (*forget)(void* ctx, int expert, unsigned long long seated_gen) = nullptr;
};

// Back to exactly the layout before the plan, newest organ first: its seat goes back to the victim it displaced,
// and that expert's slot number goes back to what it was. An organ that evicted nothing leaves an empty seat, which
// is where a zero boot put it in the first place. Once the seat is back, cx (when there is one) is told the organ
// is no longer there, with the generation the seat was stamped at -- so the ledger forgets this organ's line and
// never a newer one written by a later boundary.
inline void undo(const Plan& p, const Write& w, const Cancel* cx = nullptr) {
    for (size_t k = p.actions.size(); k-- > 0;) {
        const Action& a = p.actions[k];
        bool gave_back = false;
        for (int c = a.cards_used; c-- > 0;) {
            const Move& mv = a.card[c];
            if (!mv.taken) continue;
            gave_back = true;
            if (w.set_owner) w.set_owner(w.ctx, c, mv.pool, mv.seat, mv.victim);
            if (w.set_slot_of) {
                w.set_slot_of(w.ctx, c, a.expert, EMPTY);
                if (mv.victim >= 0) w.set_slot_of(w.ctx, c, mv.victim, mv.victim_slot);
            }
        }
        if (gave_back && cx && cx->forget) cx->forget(cx->ctx, a.expert, a.seated_gen);
    }
}

}  // namespace nat
}  // namespace fnx

#endif  // SPLIT_L2_NATURALIZE_HPP
