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
//      it.  row_slices() states the split itself -- a ledger's row is the cards' slices joined in card order, and a
//      row that is not that sum is refused with both numbers named rather than fitted to one card.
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
// are the same bytes seen at two widths, and there is exactly one way to see them: the row is the cards' slices
// joined end to end, in card order (engine.cu's own seating does that, one card's gate|up and down into one slot at
// a time, and mark_l1_owned's split is the same expert on every card).  Anything else is a mismatch the engine has
// to refuse rather than guess at: half a row seated as a whole one answers that layer wrong, and a silent wrong
// answer under a CUDA graph is the expensive kind.
//
// So this is arithmetic and nothing else.  `row_bytes` is what the index says the row is (bank128::Row::bytes),
// `card_bytes[c]` is what card c's seat holds for that layer -- its own `gu_e_stride` plus its own
// `down_e_stride`, the two a slot is written with -- and the answer is where inside the row each card's slice
// begins.  A row that is not the sum of the slices is refused with both numbers named, because the operator who has
// to read the log is the one who knows which of the two is wrong.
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
};

struct Plan {
    std::vector<Action> actions;
    int seated = 0;         // organs this plan puts on every card that can hold them
    int held = 0;           // organs already seated everywhere: nothing to do, and nothing to log every tick
    int no_room = 0;        // organs a card cannot hold at all
    int cut = 0;            // organs the quota would not let through
    int refused = 0;        // records that do not describe this model
    std::string why;        // the first refusal's reason, so one bad line says what it got wrong
};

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
        if (!all) { ++p.no_room; continue; }        // one card short is no seat at all: seat it nowhere
        if (every_card_holds) { ++p.held; continue; }
        for (int c = 0; c < cards.n_cards; ++c) {
            if (!a.card[c].taken) continue;
            taken.push_back({seat_key(c, a.card[c].pool, a.card[c].seat), RESERVED});
        }
        p.actions.push_back(a);
        ++p.seated;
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

// Back to exactly the layout before the plan, newest organ first: its seat goes back to the victim it displaced,
// and that expert's slot number goes back to what it was. An organ that evicted nothing leaves an empty seat, which
// is where a zero boot put it in the first place.
inline void undo(const Plan& p, const Write& w) {
    for (size_t k = p.actions.size(); k-- > 0;) {
        const Action& a = p.actions[k];
        for (int c = a.cards_used; c-- > 0;) {
            const Move& mv = a.card[c];
            if (!mv.taken) continue;
            if (w.set_owner) w.set_owner(w.ctx, c, mv.pool, mv.seat, mv.victim);
            if (w.set_slot_of) {
                w.set_slot_of(w.ctx, c, a.expert, EMPTY);
                if (mv.victim >= 0) w.set_slot_of(w.ctx, c, mv.victim, mv.victim_slot);
            }
        }
    }
}

}  // namespace nat
}  // namespace fnx

#endif  // SPLIT_L2_NATURALIZE_HPP
