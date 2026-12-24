//  FNX_L2_NATURALIZE moves an organ that a distillation run grew on the tier (payload class DISTILL_RW) into a seat
//  in the cards' own cache, L1, and sends the coldest row that was sitting in that seat back down the tiers
//  (src/l2_naturalize.hpp).  Nothing here reaches a GPU: the four questions the pass asks the cards -- which pool a
//  layer's rows live in, how many seats that pool has, which slot an expert answers from, and who owns one seat --
//  are answered out of two vectors, and the seat writes land on the same two vectors, so a desk walks the whole
//  contract before a card ever does.
//
//  What has to hold, and which group below holds it:
//
//    1. the record list is one organ per line, with design 4.1.2's fields and nothing else: an unknown key is a
//       refusal rather than a rule somebody thought they set, a record with no layer or no expert is a refusal, a
//       second record for one (layer, expert) is a refusal, and every refusal names the line that got it wrong;
//    2. the quiet boundary is four answers and never three -- a stream still copying, a graph still reading the
//       tables, a bank leased out, or a decode worker reading weights -- and the reason says which one stopped it;
//    3. seating prefers an empty seat, honours a seat hint only while that hint is free, and otherwise buys the
//       seat from the coldest owner by the route file's heat, a tie going to the largest expert id so the choice
//       never rides on the order the owners happened to be read back in;
//    4. TP=2 is all-or-nothing: one row is the sum of both cards' slices, so a card that cannot seat an organ stops
//       the organ rather than half-seating it and answering that layer wrong;
//    5. the quota is the ceiling on seats: zero -- the default -- plans nothing and writes nothing, and the ceiling
//       clamps a typo instead of seating a typo's worth of weights;
//    6. apply and undo are each other's exact inverse, seat for seat and slot for slot, and the row an organ
//       displaces loses its slot on the way in and gets the one it had on the way out;
//    7. the same records against the same tables plan the same way twice, which is what makes one boot's L1 layout
//       reproducible and keeps design 4.1's non-duplication promise alive;
//    8. one seat holds one organ: a seat an earlier record took inside the same plan is stepped over, not stolen
//       back, and planning leaves the caller's mirrors untouched until the write pass says otherwise.
//    9. the payload's shape is said by src/bank128.hpp's own format_tag dictionary (design 3.1/4.2): the ledger
//       takes those names and no others, the whole-row tags seat and the three delta tags are a known reservation
//       this build refuses by name, and a name outside the dictionary -- a typo, a lower-case tag, a reserved slot
//       -- is a refusal that says which line, never a quiet fall back to RAW.
//   10. a ledger row is a whole expert, and a seat is one card's slice of it: row_slices() splits the row the only
//       way TP can read it -- the cards' slices joined in card order -- and refuses anything that is not that sum
//       with both numbers named, so an organ cut for one card is never seated whole across two;
//   12. a delta says which rows it adds onto and which quant it answers in (Step 2b): `base=` and `quant=` travel
//       through the ledger byte for byte, a Step 1 line without `base=` is still readable, the keys next door to
//       them are still refused, the refusal a Step 1 operator read is the characters the default reads today,
//       FNX_L2_NAT_DELTA is read once per process and on for exactly "1", and the seat arithmetic never asks about
//       the tag -- one organ seats, displaces and restores the same way whether it is a row or a difference.  A
//       difference arrives with two widths, and only one of them is a seat's: its packed bytes are refused by the
//       same row_slices() that accepts its base's width, which is why the engine reads the seat's width from the base.
//   13. a bank row is the whole layer row at the full FF width and a seat is one card's slice of it (Step 2b's
//       gather): wide_geometry() agrees the row and the seats from the numbers the cards report, and gather_card()
//       cuts a seat out of the decoded row, checked byte for byte against expert_fill's own row_geometry and
//       fill_row.  The front of the stage is exactly as long as a seat and holds different bytes, which is how a
//       graduation whose sums all added up landed a weight that is not a number once;
//   14. one ledger, one closing tally: a plan answers for the slice it was handed and each organ keeps one OUT_ code
//       for the whole run, so a graduation seated over three boundaries still closes with the seats it filled, the
//       organs the cards answered for themselves and the one a base check refused, all counted exactly once -- and
//       an organ the quota cut is not counted at all.
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include <unistd.h>
#include <sys/wait.h>

#include "../src/l2_naturalize.hpp"
#include "../src/delta_decode.hpp"
// expert_fill.hpp is the desk's witness for both layouts: it cuts a row out of the tensors the way a card does, and
// group 13 checks gather_card() against it rather than against itself.
#include "../src/expert_fill.hpp"

static int fails = 0;
static int marked = 0;
static void verdict(const std::string& name) {
    std::printf("%s: %s\n", name.c_str(), fails > marked ? "FAIL" : "ok");
    marked = fails;
}
static void check(bool ok, const std::string& m) {
    if (!ok) {
        std::printf("FAIL: %s\n", m.c_str());
        ++fails;
    }
}

namespace {

using fnx::nat::Action;
using fnx::nat::EMPTY;
using fnx::nat::Move;
using fnx::nat::Organ;
using fnx::nat::Plan;
using fnx::nat::Quiet;
using fnx::nat::Seats;
using fnx::nat::SlotBase;
using fnx::nat::Write;
using fnx::nat::Tally;
using fnx::nat::fold;
using fnx::nat::tally;

// A stand-in for the model: 4 layers of 8 experts on 2 cards, in 2 pools.  The numbers are small on purpose --
// every seat the planner can pick is one a test can write down by hand.
constexpr int NL = 4;              // layers
constexpr int NE = 8;              // experts per layer
constexpr int NC = 2;              // cards, so TP=2 is the shape every plan has to survive
constexpr int NP = 2;              // pools: layers 0 and 1 answer out of pool 0, layers 2 and 3 out of pool 1
constexpr int SEATS_OF[NP] = {6, 5};
constexpr int FIRST_OF[NP] = {0, 100};   // the engine's answer is `ec.s0[pool] + seat`

struct Board {
    int seats_of[NP];
    int first_of[NP];
    int layer_pool[NL];   // which pool one layer's rows answer out of
    std::vector<std::vector<int>> own;   // own[card * NP + pool][seat] = the expert id sitting there, or EMPTY
    std::vector<std::vector<int>> slot;  // slot[card][layer * NE + expert] = the slot it answers from, or EMPTY
    std::vector<double> heat;            // expert-routes.bin's heat, per expert id (Model::score's own type)

    Board() : heat(NL * NE, 0) {
        for (int p = 0; p < NP; ++p) {
            seats_of[p] = SEATS_OF[p];
            first_of[p] = FIRST_OF[p];
        }
        for (int l = 0; l < NL; ++l) layer_pool[l] = (l < 2 ? 0 : 1);
        for (int c = 0; c < NC; ++c) {
            for (int p = 0; p < NP; ++p) own.push_back(std::vector<int>(seats_of[p], EMPTY));
            slot.push_back(std::vector<int>(NL * NE, EMPTY));
        }
    }

    // Seat one expert by hand, tables kept consistent the way the engine keeps them: an owner column and a slot.
    void put(int card, int pool, int seat, int expert) {
        own[card * NP + pool][seat] = expert;
        slot[card][expert] = first_of[pool] + seat;
    }
    // ... on every card, which is the only state a real row is ever in.
    void put_everywhere(int pool, int seat, int expert) {
        for (int c = 0; c < NC; ++c) put(c, pool, seat, expert);
    }
    // Pack a pool on every card from its lowest seat upwards, with the given experts in the given order.
    void pack(int pool, const int* experts, int n) {
        for (int k = 0; k < n && k < seats_of[pool]; ++k) put_everywhere(pool, k, experts[k]);
    }

    static int t_pool_of(const void* ctx, int layer) {
        const Board* b = static_cast<const Board*>(ctx);
        return (layer >= 0 && layer < NL) ? b->layer_pool[layer] : EMPTY;
    }
    static int t_pool_seats(const void* ctx, int pool) {
        const Board* b = static_cast<const Board*>(ctx);
        return (pool >= 0 && pool < NP) ? b->seats_of[pool] : 0;
    }
    static int t_slot_of(const void* ctx, int card, int expert) {
        const Board* b = static_cast<const Board*>(ctx);
        if (card < 0 || card >= NC || expert < 0 || expert >= NL * NE) return EMPTY;
        return b->slot[card][expert];
    }
    static int t_owner(const void* ctx, int card, int pool, int seat) {
        const Board* b = static_cast<const Board*>(ctx);
        if (card < 0 || card >= NC || pool < 0 || pool >= NP) return EMPTY;
        const std::vector<int>& col = b->own[card * NP + pool];
        return (seat >= 0 && seat < (int) col.size()) ? col[seat] : EMPTY;
    }
    static void t_set_slot_of(void* ctx, int card, int expert, int slot) {
        Board* b = static_cast<Board*>(ctx);
        if (card >= 0 && card < NC && expert >= 0 && expert < NL * NE) b->slot[card][expert] = slot;
    }
    static void t_set_owner(void* ctx, int card, int pool, int seat, int owner) {
        Board* b = static_cast<Board*>(ctx);
        if (card < 0 || card >= NC || pool < 0 || pool >= NP) return;
        std::vector<int>& col = b->own[card * NP + pool];
        if (seat >= 0 && seat < (int) col.size()) col[seat] = owner;
    }
    static int t_first_slot(const void* ctx, int pool) {
        const Board* b = static_cast<const Board*>(ctx);
        return (pool >= 0 && pool < NP) ? b->first_of[pool] : 0;
    }

    Seats seats() const {
        Seats s;
        s.ctx = this;
        s.n_layers = NL;
        s.n_experts = NE;
        s.n_cards = NC;
        s.pool_of = &t_pool_of;
        s.pool_seats = &t_pool_seats;
        s.slot_of = &t_slot_of;
        s.owner = &t_owner;
        s.score = heat.data();
        return s;
    }
    Write writer() {
        Write w;
        w.ctx = this;
        w.set_slot_of = &t_set_slot_of;
        w.set_owner = &t_set_owner;
        return w;
    }
    SlotBase slots() const {
        SlotBase sb;
        sb.ctx = this;
        sb.first_slot = &t_first_slot;
        return sb;
    }

    // What the tables looked like before a pass, so "restored" can mean every entry and not a sample of them.
    std::vector<std::vector<int>> take_own() const { return own; }
    std::vector<std::vector<int>> take_slot() const { return slot; }
};

struct Snap {
    std::vector<std::vector<int>> own;
    std::vector<std::vector<int>> slot;
};
static Snap take(const Board& b) {
    Snap s;
    s.own = b.take_own();
    s.slot = b.take_slot();
    return s;
}
static bool restored(const Snap& s, const Board& b) { return s.own == b.own && s.slot == b.slot; }

static Organ organ(int layer, int expert, int hint = EMPTY) {
    Organ o;
    o.layer = layer;
    o.expert = expert;
    o.row_id = layer * NE + expert;
    o.generation = 7;
    o.payload_crc64 = 0x2b7575c2b6f84abfull;
    o.organ_id = "g7-" + std::to_string(layer) + "-" + std::to_string(expert);
    o.quant_target = "q4_k";
    o.gate = "agree";
    o.seat_hint = hint;
    return o;
}

static const Action* action_for(const Plan& p, int organ_index) {
    for (const Action& a : p.actions)
        if (a.organ == organ_index) return &a;
    return nullptr;
}

static std::string where(const char* tag, int card, int organ_index) {
    return std::string(tag) + " (card " + std::to_string(card) + ", organ " + std::to_string(organ_index) + ")";
}

// No two organs in one plan may end up in one seat on one card, and no two may displace the same row.
static void check_one_seat_one_organ(const Plan& p, const char* tag) {
    for (size_t i = 0; i < p.actions.size(); ++i)
        for (size_t j = i + 1; j < p.actions.size(); ++j)
            for (int c = 0; c < NC; ++c) {
                const Move& x = p.actions[i].card[c];
                const Move& y = p.actions[j].card[c];
                if (!x.taken || !y.taken) continue;
                check(!(x.pool == y.pool && x.seat == y.seat),
                      std::string(tag) + ": organs " + std::to_string(i) + " and " + std::to_string(j) +
                      " both took card " + std::to_string(c) + "'s pool " + std::to_string(x.pool) + " seat " +
                      std::to_string(x.seat));
                if (x.victim >= 0 && y.victim >= 0)
                    check(x.victim != y.victim,
                          std::string(tag) + ": organs " + std::to_string(i) + " and " + std::to_string(j) +
                          " both sent expert " + std::to_string(y.victim) + " home from card " + std::to_string(c));
            }
}

// A plan is described by its numbers alone, so "the same plan twice" is a comparison and not a feeling.
static std::string fingerprint(const Plan& p) {
    std::string s;
    s += "seated=" + std::to_string(p.seated) + " held=" + std::to_string(p.held) +
         " no_room=" + std::to_string(p.no_room) + " cut=" + std::to_string(p.cut) +
         " refused=" + std::to_string(p.refused) + "\n";
    for (const Action& a : p.actions) {
        s += "organ " + std::to_string(a.organ) + " expert " + std::to_string(a.expert) + " cards " +
             std::to_string(a.cards_used) + ":";
        for (int c = 0; c < a.cards_used; ++c)
            s += " [" + std::to_string(a.card[c].pool) + "/" + std::to_string(a.card[c].seat) + "/victim " +
                 std::to_string(a.card[c].victim) + "/slot " + std::to_string(a.card[c].victim_slot) +
                 "/taken " + std::to_string(a.card[c].taken ? 1 : 0) + "]";
        s += "\n";
    }
    return s;
}

// Which row goes home is what the recorded order must not change; which seat it came out of is a fact about
// where that owner was sitting, and the plan puts the organ in exactly that seat.
static std::string victims_of(const Plan& p) {
    std::string s;
    for (const Action& a : p.actions)
        for (int c = 0; c < a.cards_used; ++c)
            s += "organ " + std::to_string(a.organ) + " card " + std::to_string(c) + " victim " +
                 std::to_string(a.card[c].victim) + "\n";
    return s;
}

static std::string scratch() {
    const char* t = std::getenv("TMPDIR");
    std::string tmpl = std::string((t && *t) ? t : ".") + "/l2_nat_XXXXXX";
    std::vector<char> buf(tmpl.begin(), tmpl.end());
    buf.push_back('\0');
    char* made = ::mkdtemp(buf.data());
    return made ? std::string(made) : std::string();
}

static bool write_file(const std::string& path, const std::string& text) {
    std::FILE* f = std::fopen(path.c_str(), "wb");
    if (!f) return false;
    const size_t put = std::fwrite(text.data(), 1, text.size(), f);
    std::fclose(f);
    return put == text.size();
}

}  // namespace

int main() {
    // ---------------------------------------------------------------- 1. the record list
    {
        std::vector<Organ> got;
        std::string err;
        const std::string good =
            "# a graduation's ledger: one organ per line\n"
            "layer=0 expert=3 row=41 gen=7 crc64=0x2b7575c2b6f84abf seat=5 organ=g7-0-3 quant=q4_k gate=agree "
            "bank=${L2_GRADS}/g7.bank128\n"
            "\n"
            "   layer=2 expert=7 row=19 organ=g7-2-7 gate=agree   # trailing spaces and a comment\n"
            "layer=3 expert=0 row=0 organ=g7-3-0\r\n";
        check(fnx::nat::parse_records(good, got, err), "a well-formed list parses: " + err);
        check(got.size() == 3, "three records in, three organs out, not " + std::to_string(got.size()));
        if (got.size() == 3) {
            check(got[0].layer == 0 && got[0].expert == 3, "the first organ is layer 0 expert 3");
            check(got[0].row_id == 41, "the first organ names row 41 of its asset");
            check(got[0].generation == 7, "the first organ belongs to generation 7");
            check(got[0].payload_crc64 == 0x2b7575c2b6f84abfull, "the first organ's payload checksum round-trips");
            check(got[0].seat_hint == 5, "the first organ hints at seat 5");
            check(got[0].organ_id == "g7-0-3", "the first organ carries the graduation's own name");
            check(got[0].quant_target == "q4_k" && got[0].gate == "agree", "the quant and the gate travel with it");
            check(got[0].bank == "${L2_GRADS}/g7.bank128", "and so does the bank its bytes came out of");
            check(got[1].bank.empty() && got[2].bank.empty(),
                  "an organ that names no bank is still a record: it is the engine that needs the bytes");
            check(got[1].layer == 2 && got[1].expert == 7 && got[1].seat_hint == EMPTY,
                  "an organ without a seat hint is un-hinted, not hinted at seat 0");
            check(got[2].layer == 3 && got[2].expert == 0 && got[2].generation == 0,
                  "a record with no generation is generation 0, the first one");
        }

        got.clear();
        check(fnx::nat::parse_records("", got, err) && got.empty(), "an empty list is an empty plan, not an error");
        got.clear();
        check(fnx::nat::parse_records("# only a header\n\n# and another comment\n", got, err) && got.empty(),
              "a ledger of comments asks for nothing");

        got.clear();
        err.clear();
        check(!fnx::nat::parse_records("layer=0 expert=1 ladder=2\n", got, err),
              "a key the design does not name is refused, not ignored");
        check(err.find("ladder") != std::string::npos && err.find("line 1") != std::string::npos,
              "and the refusal says which key on which line: " + err);

        got.clear();
        err.clear();
        check(!fnx::nat::parse_records("layer=1 expert=2\nlayer=0\n", got, err), "a record with no expert is refused");
        check(err.find("line 2") != std::string::npos, "and it names the second line: " + err);

        got.clear();
        err.clear();
        check(!fnx::nat::parse_records("expert=2\n", got, err), "a record with no layer is refused");

        got.clear();
        err.clear();
        check(!fnx::nat::parse_records("layer=-1 expert=2\n", got, err), "a negative layer is refused");

        got.clear();
        err.clear();
        check(!fnx::nat::parse_records("layer=1 expert=4\nlayer=1 expert=4\n", got, err),
              "two records for one organ are refused: the winner would depend on the file");
        check(err.find("again") != std::string::npos && err.find("line 2") != std::string::npos,
              "and it says which line repeats: " + err);

        got.clear();
        err.clear();
        check(!fnx::nat::parse_records("layer=1 expert=2 token=9\n", got, err), "a stray word is refused too");

        const std::string dir = scratch();
        check(!dir.empty(), "the desk has somewhere to write a ledger");
        if (!dir.empty()) {
            const std::string path = dir + "/graduates.txt";
            check(write_file(path, good), "the ledger went to disk");
            got.clear();
            err.clear();
            check(fnx::nat::load_records(path, got, err) && got.size() == 3, "the same list loads back: " + err);
            err.clear();
            check(!fnx::nat::load_records(dir + "/not-here.txt", got, err),
                  "a missing ledger is a refusal with the path in it");
            check(err.find("not-here.txt") != std::string::npos, "and the path is the one asked for: " + err);
            check(write_file(path, "layer=0 expert=1 ladder=2\n"), "a bad ledger goes to disk too");
            err.clear();
            check(!fnx::nat::load_records(path, got, err) && err.find("line 1") != std::string::npos,
                  "and loading it says which line of that file is wrong");
        }
        verdict("the record list is one organ per line and nothing else");
    }

    // ---------------------------------------------------------------- 2. the quiet boundary
    {
        Quiet q;
        std::string why;
        check(!fnx::nat::may_write(q, &why), "a pass with nothing answered yet may not write a seat");
        check(why == "a card's stream is still copying", "it names the stream first: " + why);
        q.stream_synced = true;
        why.clear();
        check(!fnx::nat::may_write(q, &why), "a synced stream alone is not quiet");
        check(why == "a CUDA graph is still reading the tables", "it names the graph: " + why);
        q.no_graph_inflight = true;
        why.clear();
        check(!fnx::nat::may_write(q, &why), "no graph alone is not quiet");
        check(why == "a bank is leased out", "it names the lease: " + why);
        q.lease_zero = true;
        why.clear();
        check(!fnx::nat::may_write(q, &why), "no lease alone is not quiet");
        check(why == "a decode worker is reading weights", "it names the worker: " + why);
        q.host_idle = true;
        check(fnx::nat::may_write(q, &why), "four nothings together are a quiet boundary");
        check(fnx::nat::may_write(q), "and the same answer without asking for a reason");

        Quiet broken = q;
        broken.stream_synced = false;
        check(!fnx::nat::may_write(broken), "and taking one of the four away breaks it again");
        verdict("a seat changes only while all four are standing still");
    }

    // ---------------------------------------------------------------- 3. which seat
    {
        // (a) an empty pool: the lowest seat, nobody displaced.
        Board fresh;
        std::vector<Organ> one = {organ(0, 2)};
        Plan p = fnx::nat::plan(one, fresh.seats(), 8);
        check(p.seated == 1 && p.actions.size() == 1, "one organ in an empty pool seats");
        if (!p.actions.empty()) {
            const Action& a = p.actions[0];
            check(a.expert == 2 && a.cards_used == NC, "it is expert 2 of layer 0, seated on both cards");
            for (int c = 0; c < NC; ++c) {
                check(a.card[c].pool == 0 && a.card[c].seat == 0,
                      where("the organ wants pool 0 seat 0", c, 0));
                check(a.card[c].victim == EMPTY && a.card[c].victim_slot == EMPTY,
                      where("an empty seat displaces nobody", c, 0));
            }
        }

        // (b) a free seat in a busy pool: the free one wins, the hint does not buy a held seat.
        Board half;
        const int packed[5] = {0, 1, 2, 3, 4};
        half.pack(0, packed, 5);              // seats 0..3 and 5 hold experts; seat 4 is the free one
        for (int c = 0; c < NC; ++c) {
            half.own[c * NP + 0][3] = EMPTY;  // ... and the free seat is 3, below the hint at 4
            half.slot[c][3] = EMPTY;
        }
        std::vector<Organ> hinted = {organ(1, 6, 4)};   // expert id 14, hinting at a seat that is occupied
        Plan hp = fnx::nat::plan(hinted, half.seats(), 8);
        check(hp.seated == 1, "the hinted organ still seats, on the free seat");
        if (!hp.actions.empty())
            for (int c = 0; c < NC; ++c) {
                check(hp.actions[0].card[c].seat == 3,
                      where("a hint never buys a held seat: the free one wins", c, 0));
                check(hp.actions[0].card[c].victim == EMPTY,
                      where("and the free seat still displaces nobody", c, 0));
            }
        // a hint that is free wins, even when another seat is free below it...
        Board hint_free;
        hint_free.pack(0, packed, 5);
        for (int c = 0; c < NC; ++c) {
            hint_free.own[c * NP + 0][3] = EMPTY;
            hint_free.slot[c][3] = EMPTY;
            hint_free.own[c * NP + 0][0] = EMPTY;
            hint_free.slot[c][0] = EMPTY;
        }
        std::vector<Organ> hinted2 = {organ(1, 6, 3)};
        Plan hp2 = fnx::nat::plan(hinted2, hint_free.seats(), 8);
        check(hp2.seated == 1 && hp2.actions[0].card[0].seat == 3,
              "a free hint keeps its seat while a lower free seat is what an un-hinted organ would take");
        // ... and an un-hinted organ takes the lowest free one instead.
        std::vector<Organ> plain = {organ(1, 6)};
        Plan hp3 = fnx::nat::plan(plain, hint_free.seats(), 8);
        check(hp3.seated == 1 && hp3.actions[0].card[0].seat == 0,
              "without a hint the lowest free seat is the seat");

        // (c) a full pool: the coldest owner pays, by the route file's heat.
        Board full;
        const int owners[6] = {0, 1, 2, 3, 4, 5};
        full.pack(0, owners, 6);
        full.heat[0] = 500;
        full.heat[1] = 100;
        full.heat[2] = 300;
        full.heat[3] = 100;
        full.heat[4] = 100;
        full.heat[5] = 100;
        std::vector<Organ> cold = {organ(0, 7)};      // expert id 7: nothing owns it
        Plan cp = fnx::nat::plan(cold, full.seats(), 8);
        check(cp.seated == 1, "a full pool still seats, by displacing somebody");
        if (!cp.actions.empty())
            for (int c = 0; c < NC; ++c) {
                check(cp.actions[0].card[c].victim == 5,
                      where("three owners tie at the coldest score and the largest expert id pays", c, 0));
                check(cp.actions[0].card[c].seat == 5, "the coldest owner's own seat is the seat");
                check(cp.actions[0].card[c].victim_slot == 0 + 5,
                      "the victim's old slot number is remembered for the way back");
            }
        // a colder owner elsewhere wins outright
        Board colder = full;
        colder.heat[2] = 1;
        Plan c2 = fnx::nat::plan(cold, colder.seats(), 8);
        check(!c2.actions.empty() && c2.actions[0].card[0].victim == 2 && c2.actions[0].card[0].seat == 2,
              "one genuinely colder owner takes the blame, whoever is numbered higher");

        // (d) no heat at all: still deterministic, still the largest expert id
        Board dark;
        dark.pack(0, owners, 6);
        Seats noseat = dark.seats();
        noseat.score = nullptr;
        Plan d1 = fnx::nat::plan(cold, noseat, 8);
        Plan d2 = fnx::nat::plan(cold, noseat, 8);
        check(!d1.actions.empty() && d1.actions[0].card[0].victim == 5,
              "with no route file the pick is the largest expert id, not whatever the table happened to read first");
        check(fingerprint(d1) == fingerprint(d2), "and it is the same pick twice over");

        // (e) the same owners written down in the other order pick the same victim
        Board flipped;
        const int backwards[6] = {5, 4, 3, 2, 1, 0};
        flipped.pack(0, backwards, 6);
        flipped.heat = full.heat;
        Plan f1 = fnx::nat::plan(cold, flipped.seats(), 8);
        const bool same_victim = !f1.actions.empty() && !cp.actions.empty() &&
                                   f1.actions[0].card[0].victim == cp.actions[0].card[0].victim;
        check(same_victim, "the order the owners were recorded in changes nothing about who is coldest");
        verdict("an empty seat wins, a hint buys only a free one, and the coldest owner pays otherwise");
    }

    // ---------------------------------------------------------------- 4. TP=2 is all-or-nothing
    {
        Board b;
        const int owners[6] = {0, 1, 2, 3, 4, 5};
        b.pack(0, owners, 6);            // both cards full
        b.slot[1][2] = EMPTY;             // ... and card 1 alone has the seat under expert 2 loose
        b.own[1 * NP + 0][2] = EMPTY;
        std::vector<Organ> two = {organ(0, 6)};    // expert id 6, unseated everywhere
        // card 0 is full: its coldest is 5. card 1 has seat 2 free. Both must be seated or neither is.
        b.heat[0] = 500; b.heat[1] = 500; b.heat[2] = 500; b.heat[3] = 500; b.heat[4] = 500; b.heat[5] = 1;
        Plan p = fnx::nat::plan(two, b.seats(), 8);
        check(p.seated == 1 && p.actions.size() == 1, "a card with room seats it on both cards, and both moves exist");
        if (!p.actions.empty()) {
            const Action& a = p.actions[0];
            check(a.cards_used == NC && a.card[0].taken && a.card[1].taken,
                  "no card is left out of the row: half a row is a wrong answer, not a faster one");
            check(a.card[1].seat == 2 && a.card[1].victim == EMPTY, "card 1 uses its free seat");
            check(a.card[0].victim == 5, "card 0 buys its seat from its coldest owner");
        }

        // A card that cannot seat it at all stops the organ everywhere.
        Board jammed;
        jammed.pack(0, owners, 6);
        jammed.seats_of[0] = 0;          // a pool with no seat in it at all, on every card at once
        // The fixture's seat counts are per pool and therefore shared by both cards, so this is the shape
        // "no card can hold it": the organ is counted as no_room and seated nowhere, never on one card.
        Plan jp = fnx::nat::plan(two, jammed.seats(), 8);
        check(jp.seated == 0 && jp.no_room == 1 && jp.actions.empty(),
              "no room anywhere is no seat at all, and the organ is counted as no_room rather than half-seated");

        // A layer whose pool the engine does not know is refused rather than guessed.
        Board nopool;
        std::vector<Organ> odd = {organ(0, 0)};
        Seats s = nopool.seats();
        s.pool_of = [](const void*, int) -> int { return -1; };
        Plan np = fnx::nat::plan(odd, s, 8);
        check(np.seated == 0 && np.no_room == 1, "a layer with no pool seats nothing, and says so in the count");

        // Already seated on both cards: held, and nothing to do or to log.
        Board held_board;
        held_board.put_everywhere(0, 0, 2);
        std::vector<Organ> two2 = {organ(0, 2)};
        Snap before = take(held_board);
        Plan hp = fnx::nat::plan(two2, held_board.seats(), 8);
        check(hp.seated == 0 && hp.held == 1 && hp.actions.empty(),
              "an organ every card already holds is held, not re-seated and not logged as work every tick");
        check(restored(before, held_board), "and holding it writes nothing at all");
        verdict("one card short is no seat at all, and a row is seated on every card or on none");
    }

    // ---------------------------------------------------------------- 5. the quota
    {
        Board b;
        std::vector<Organ> list;
        for (int e = 0; e < 6; ++e) list.push_back(organ(0, e));
        Plan p0 = fnx::nat::plan(list, b.seats(), 0);
        check(p0.actions.empty() && p0.seated == 0 && p0.cut == 6,
              "a quota of zero -- the default -- reads nothing, plans nothing and cuts the whole list");
        Snap snap = take(b);
        fnx::nat::apply(p0, b.writer(), b.slots());
        check(restored(snap, b), "and applying an empty plan writes nothing to either card");
        fnx::nat::undo(p0, b.writer());
        check(restored(snap, b), "and undoing one writes nothing either");

        Plan p2 = fnx::nat::plan(list, b.seats(), 2);
        check(p2.seated == 2 && p2.cut == 4 && p2.actions.size() == 2,
              "a quota of two seats two organs and cuts the rest, in the ledger's own order");
        if (p2.actions.size() == 2) {
            check(action_for(p2, 0) != nullptr && action_for(p2, 1) != nullptr &&
                      action_for(p2, 2) == nullptr,
                  "the two seated organs are the first two records, not whichever two came to mind");
            check(p2.actions[0].card[0].seat == 0 && p2.actions[1].card[0].seat == 1,
                  "they land on different seats: the quota does not stack them");
        }
        Plan pbig = fnx::nat::plan(list, b.seats(), 4096);
        check(pbig.seated == 6 && pbig.cut == 0, "a quota over the list seats the whole list");

        check(fnx::nat::clamp_quota(-7) == 0, "a negative quota is zero, not a very large number");
        check(fnx::nat::clamp_quota(0) == 0, "zero stays zero");
        check(fnx::nat::clamp_quota(fnx::nat::QUOTA_CEILING) == fnx::nat::QUOTA_CEILING,
              "the ceiling itself passes through");
        check(fnx::nat::clamp_quota(fnx::nat::QUOTA_CEILING + 1) == fnx::nat::QUOTA_CEILING,
              "a typo over the ceiling becomes the ceiling, and never a typo's worth of weight writes");
        check(fnx::nat::knob_says("1"), "the switch is on for exactly 1");
        check(!fnx::nat::knob_says("0") && !fnx::nat::knob_says("") && !fnx::nat::knob_says("1x") &&
                  !fnx::nat::knob_says("true") && !fnx::nat::knob_says(nullptr),
              "and off for anything else, including a 1 with a word after it");
        verdict("the quota is a ceiling on seats, and zero is a pass that does nothing");
    }

    // ---------------------------------------------------------------- 6. records that are not this model
    {
        Board b;
        std::vector<Organ> list = {organ(4, 0), organ(0, 3)};
        Plan p = fnx::nat::plan(list, b.seats(), 8);
        check(p.refused == 1 && p.seated == 1, "a record outside the model is refused and its neighbour still seats");
        check(p.why.find("layer 4") != std::string::npos && p.why.find("4 x 8") != std::string::npos,
              "and the first refusal says what it got wrong: " + p.why);

        std::vector<Organ> wide = {organ(0, 8)};
        Plan w = fnx::nat::plan(wide, b.seats(), 8);
        check(w.refused == 1 && w.actions.empty(), "an expert number over the model's count is refused too");

        // A record list for a bigger model never writes a seat, whatever else it promised.
        Snap before = take(b);
        fnx::nat::apply(p, b.writer(), b.slots());
        check(!restored(before, b), "the good record did write its seat");
        fnx::nat::undo(p, b.writer());
        check(restored(before, b), "and the pass takes it back, refusal and all");
        verdict("a record that does not describe this model is refused with a reason");
    }

    // ---------------------------------------------------------------- 7. apply and undo are inverses
    {
        Board b;
        const int owners[6] = {0, 1, 2, 3, 4, 5};
        b.pack(0, owners, 6);
        const int p1owners[5] = {8, 9, 10, 11, 12};
        b.pack(1, p1owners, 5);          // pool 1 is full on both cards too
        for (int e = 0; e < 6; ++e) b.heat[e] = 600 - 100 * e;
        for (int e = 8; e < 13; ++e) b.heat[e] = 400 - 10 * e;

        std::vector<Organ> list = {organ(0, 6),     // expert id 6,  pool 0, full  -> displaces somebody
                                   organ(1, 7),     // expert id 15, pool 0, full  -> displaces somebody else
                                   organ(2, 3),     // expert id 19, pool 1, full  -> displaces somebody
                                   organ(3, 4)};    // expert id 28, pool 1, full  -> displaces somebody
        Plan p = fnx::nat::plan(list, b.seats(), 8);
        check(p.seated == 4, "four organs, four pools' worth of seats: all four seat");
        check_one_seat_one_organ(p, "planning alone must not share a seat");

        const Snap before = take(b);
        fnx::nat::apply(p, b.writer(), b.slots());

        for (const Action& a : p.actions)
            for (int c = 0; c < a.cards_used; ++c) {
                const Move& mv = a.card[c];
                if (!mv.taken) continue;
                check(b.own[c * NP + mv.pool][mv.seat] == a.expert,
                      where("the owner column names the organ", c, a.organ));
                check(b.slot[c][a.expert] == b.first_of[mv.pool] + mv.seat,
                      where("the organ's slot is the pool's first slot plus the seat", c, a.organ));
                if (mv.victim >= 0) {
                    check(b.slot[c][mv.victim] == EMPTY,
                          where("the row it displaced has no slot to answer from any more", c, a.organ));
                    check(mv.victim_slot == b.first_of[mv.pool] + mv.seat,
                          where("the victim's remembered slot is the one it had", c, a.organ));
                }
            }
        check(!restored(before, b), "and the tables really moved");

        fnx::nat::undo(p, b.writer());
        check(restored(before, b), "undo returns every owner entry and every slot number, not a sample of them");

        // Twice through, twice back: a pass that fails half way and retries cannot drift.
        fnx::nat::apply(p, b.writer(), b.slots());
        fnx::nat::undo(p, b.writer());
        fnx::nat::apply(p, b.writer(), b.slots());
        check(!restored(before, b), "the third apply is still an apply");
        fnx::nat::undo(p, b.writer());
        check(restored(before, b), "and the third undo is still an undo");

        // An organ that displaced nobody leaves an empty seat behind, which is where a zero boot put it anyway.
        Board open_board;
        std::vector<Organ> just_one = {organ(0, 2)};
        Plan one = fnx::nat::plan(just_one, open_board.seats(), 8);
        const Snap clean = take(open_board);
        fnx::nat::apply(one, open_board.writer(), open_board.slots());
        check(open_board.own[0 * NP + 0][0] == 2 && open_board.slot[0][2] == 0,
              "seating into an empty seat writes the owner and the slot");
        fnx::nat::undo(one, open_board.writer());
        check(restored(clean, open_board), "and undoing it leaves an empty seat and an unset slot, exactly as it was");
        verdict("apply and undo are each other's exact inverse, seat for seat and slot for slot");
    }

    // ---------------------------------------------------------------- 8. determinism
    {
        auto fixture = [](const int* order) {
            Board b;
            b.pack(0, order, 6);
            for (int e = 0; e < 6; ++e) b.heat[e] = 300;      // every owner equally cold
            const int tail[5] = {16, 17, 18, 19, 20};
            b.pack(1, tail, 5);
            for (int e = 16; e < 21; ++e) b.heat[e] = 200;
            return b;
        };
        std::vector<Organ> list = {organ(0, 6), organ(1, 7), organ(2, 3), organ(3, 4), organ(0, 5)};
        // organ(0, 5) is expert id 5, which pool 0 already owns, and organ(2, 3) is expert id 19, which
        // pool 1 owns: both of those are held, not re-seated, so three of the five records ask for a seat.
        const int ascending[6] = {0, 1, 2, 3, 4, 5};
        const int shuffled[6] = {4, 0, 5, 2, 1, 3};

        Board a = fixture(ascending);
        Board b = fixture(shuffled);
        Plan pa = fnx::nat::plan(list, a.seats(), 8);
        Plan pb = fnx::nat::plan(list, b.seats(), 8);
        check(victims_of(pa) == victims_of(pb),
              "the same ledger over the same owners in a different recorded order sends the same rows home");
        check(pa.seated == 3 && pa.held == 2,
              "three organs seat and the two rows both cards already hold stay held");

        Plan again = fnx::nat::plan(list, a.seats(), 8);
        check(fingerprint(pa) == fingerprint(again), "and planning the same thing twice changes nothing about it");

        // A whole pass, applied, undone and applied again, lands on the same tables.
        const Snap start = take(a);
        fnx::nat::apply(pa, a.writer(), a.slots());
        fnx::nat::undo(pa, a.writer());
        check(restored(start, a), "a round trip is the identity on the tables");
        fnx::nat::apply(pa, a.writer(), a.slots());
        const Snap after = take(a);
        Board a2 = fixture(ascending);
        fnx::nat::apply(again, a2.writer(), a2.slots());
        check(after.own == a2.own && after.slot == a2.slot,
              "a second boot applies the same plan to the same tables and gets the same L1 layout");
        verdict("the same ledger on the same cards plans, writes and restores the same way every time");
    }

    // ---------------------------------------------------------------- 9. one seat, one organ
    {
        // One loose seat, three organs: the first takes it, the other two must buy their seats from owners, and
        // none of the three may end up in the same place.
        Board b;
        const int owners[6] = {0, 1, 2, 3, 4, 5};
        b.pack(0, owners, 6);
        for (int c = 0; c < NC; ++c) {
            b.own[c * NP + 0][5] = EMPTY;
            b.slot[c][5] = EMPTY;
        }
        std::vector<Organ> list = {organ(0, 6), organ(1, 6), organ(1, 7)};   // expert ids 6, 14, 15
        Plan p = fnx::nat::plan(list, b.seats(), 8);
        check(p.seated == 3, "three organs seat in a pool with one loose seat and five owners to displace");
        if (p.actions.size() == 3) {
            check(p.actions[0].card[0].seat == 5 && p.actions[0].card[0].victim == EMPTY,
                  "the loose seat goes to the first record in the ledger");
            check(p.actions[1].card[0].seat != 5 && p.actions[2].card[0].seat != 5,
                  "a seat an earlier record took is stepped over, not stolen back");
            check_one_seat_one_organ(p, "one loose seat and two displacements");
        }

        // No loose seat at all: every organ pays an owner, and the owners never repeat.
        Board full;
        full.pack(0, owners, 6);
        std::vector<Organ> three = {organ(0, 6), organ(1, 6), organ(1, 7)};
        Plan fp = fnx::nat::plan(three, full.seats(), 8);
        check(fp.seated == 3, "a full pool still seats three organs");
        if (fp.actions.size() == 3) {
            check(fp.actions[0].card[0].victim == 5 && fp.actions[1].card[0].victim == 4 &&
                      fp.actions[2].card[0].victim == 3,
                  "all equally cold, so the largest expert id pays first, then the next, and never the same row twice");
            check_one_seat_one_organ(fp, "a full pool, three organs, three different victims");
        }

        // Planning reads the cards; it never writes them.
        Board watched;
        watched.pack(0, owners, 6);
        const Snap untouched = take(watched);
        fnx::nat::plan(three, watched.seats(), 8);
        check(restored(untouched, watched), "a plan on its own leaves both cards' tables exactly as it found them");

        // A plan is bounded by the quota even when the pool could take more.
        Board wide;
        const int small[6] = {0, 1, 2, 3, 4, 5};
        wide.pack(0, small, 6);
        std::vector<Organ> many;
        for (int e = 0; e < 8; ++e) many.push_back(organ(0, e));
        for (int e = 0; e < 4; ++e) many.push_back(organ(1, e));
        Plan mp = fnx::nat::plan(many, wide.seats(), 3);
        // Records 0..5 name rows both cards already answer from, so they are held; 6, 7 and 8 buy the quota;
        // 9, 10 and 11 arrive after the quota is spent and are cut.
        check(mp.seated == 3 && mp.held == 6 && mp.cut == 3,
              "twelve records and a quota of three: three seat, six are already held, three are cut");
        check_one_seat_one_organ(mp, "a quota's worth of organs out of a full pool");
        verdict("one seat holds one organ, and planning never touches the cards");
    }

    // ---------------------------------------------------------------- 10. the payload's tag is the bank's dictionary
    {
        // The names are borrowed, not invented: a graduation writes what src/bank128.hpp calls a bank, and this
        // ledger carries that exact name.  The four whole-row tags seat today; the three delta tags are design
        // 4.2's reservation -- known, parseable, refused by name -- so the contract can be held on a desk now and
        // the decoder can arrive in Step 2 without either side changing the file format.
        static const char* WHOLE[] = {"RAW", "GGUF_ROW", "SAFETENSORS_TENSOR", "AUDIO_FRAME"};
        static const char* DELTA[] = {"LOWRANK_DELTA", "ACTIVE_CHAN_DELTA", "BITPLANE_SLICE"};

        Organ fresh;
        fresh.layer = 0;
        fresh.expert = 1;
        check(fresh.format_tag == "RAW", "a record that names no tag carries the whole-row default, not a guess");
        check(!fnx::nat::organ_is_delta(fresh), "and the default is a row this build can seat");

        for (const char* name : WHOLE) {
            std::vector<Organ> got;
            std::string err;
            const std::string line =
                "layer=0 expert=1 organ=t-" + std::string(name) + " tag=" + std::string(name) + "\n";
            check(fnx::nat::parse_records(line, got, err) && got.size() == 1,
                  "the whole-row tag " + std::string(name) + " walks through the parser: " + err);
            if (got.size() != 1) continue;
            check(got[0].format_tag == name, "and keeps its exact name: " + std::string(name));
            check(!fnx::nat::organ_is_delta(got[0]), "and is seated, not refused: " + std::string(name));
        }

        for (const char* name : DELTA) {
            std::vector<Organ> got;
            std::string err;
            const std::string line = "layer=2 expert=5 organ=g9-delta tag=" + std::string(name) + "\n";
            check(fnx::nat::parse_records(line, got, err) && got.size() == 1,
                  "the delta tag " + std::string(name) + " is known, not a typo to refuse: " + err);
            if (got.size() != 1) continue;
            check(got[0].format_tag == name, "and travels through the ledger untouched: " + std::string(name));
            check(fnx::nat::organ_is_delta(got[0]), "and is recognised as half a story: " + std::string(name));
            const std::string refusal = fnx::nat::delta_refusal(got[0]);
            check(refusal.find(name) != std::string::npos && refusal.find("g9-delta") != std::string::npos &&
                      refusal.find("whole rows") != std::string::npos,
                  "and the refusal names both the organ and its tag: " + refusal);
        }

        // The dictionary, walked from the dictionary rather than from a list copied into this test: if bank128
        // takes a new tag tomorrow, an organ written with that tag today must not read as a delta by accident.
        for (unsigned char t = fnx::bank128::TagUnknown + 1; t < fnx::bank128::TagCount; ++t) {
            const std::string name = fnx::bank128::tag_name(t);
            std::vector<Organ> got;
            std::string err;
            check(fnx::bank128::tag_known(fnx::bank128::tag_from_name(name)),
                  "bank128's own name for tag " + std::to_string(t) + " is a tag it knows");
            check(fnx::nat::parse_records("layer=0 expert=2 tag=" + name + "\n", got, err) && got.size() == 1,
                  "and the ledger accepts it: " + name + " -- " + err);
            if (got.size() != 1) continue;
            check(fnx::nat::organ_is_delta(got[0]) == fnx::bank128::delta_tag(t),
                  "and calls it a delta exactly when bank128 does: " + name);
        }

        // Outside the dictionary there is no nearest tag. A typo, a lower-case name, a slot the dictionary has
        // reserved but not taken, and an empty value are each a refusal that names the line it went wrong on.
        std::vector<Organ> got;
        std::string err;
        check(!fnx::nat::parse_records("layer=0 expert=1 tag=MYSTERY_TAG\n", got, err),
              "a tag nobody defined is refused");
        check(err.find("MYSTERY_TAG") != std::string::npos && err.find("line 1") != std::string::npos,
              "and the refusal repeats the tag and the line: " + err);
        check(err.find("outside the bank128 dictionary") != std::string::npos,
              "and says plainly that the dictionary does not hold it: " + err);

        check(!fnx::nat::parse_records("layer=0 expert=1\nlayer=1 expert=2 tag=raw\n", got, err),
              "a tag that differs only by case is a different string, and is refused");
        check(err.find("line 2") != std::string::npos && err.find("raw") != std::string::npos,
              "naming the second line: " + err);

        check(!fnx::nat::parse_records("layer=0 expert=1 tag=RESERVED_80\n", got, err),
              "a reserved slot is refused too, rather than guessed at");
        check(err.find("reserved a slot") != std::string::npos, "and says it is a slot: " + err);

        check(!fnx::nat::parse_records("layer=0 expert=1 tag=\n", got, err), "an empty tag is refused");
        check(err.find("outside the bank128 dictionary") != std::string::npos, "as not a tag: " + err);

        // A refused record leaves the ledger holding nothing half-parsed: the caller's vector is the parser's to
        // clear, and a caller that went on seating would otherwise seat the previous line's organ twice.
        check(got.empty(), "and a refusal hands back no organ at all, not the last one it read");
        verdict("a payload's shape is named by bank128's dictionary, and a delta is a reservation this build says so");
    }

    {
        // 11. One ledger row is a whole expert, and a card's seat holds one card's slice of it.  row_slices() is the
        //     only place that says how the two are related (src/l2_naturalize.hpp), and there is one right answer:
        //     the row is the cards' slices joined end to end in card order.  Anything that is not that sum is a
        //     refusal that names both numbers, because half a row seated as a whole one answers the layer wrong --
        //     the same mistake the pairing rule above refuses to make, one level further down.
        using fnx::nat::Slice;

        // (a) a single card: the row and the slice are the same thing, from byte 0.
        {
            const std::size_t one[1] = {4096};
            Slice got[1] = {};
            std::string err;
            check(fnx::nat::row_slices(4096, one, 1, got, err), "one card holds a one-card row whole: " + err);
            check(got[0].off == 0 && got[0].bytes == 4096, "and its slice is the whole row from byte 0");
        }

        // (b) TP=2 at equal width: the shape the model is actually built with.
        {
            const std::size_t two[2] = {2048, 2048};
            Slice got[2] = {};
            std::string err;
            check(fnx::nat::row_slices(4096, two, 2, got, err), "two equal slices make one row: " + err);
            check(got[0].off == 0 && got[0].bytes == 2048, "card 0 takes the row's front half");
            check(got[1].off == 2048 && got[1].bytes == 2048, "card 1 takes the back half, in card order");
            check(got[1].off + got[1].bytes == 4096, "and the last slice ends exactly at the row's end");
        }

        // (c) uneven cards. A slice is a card's own gu_e_stride + down_e_stride, so two cards of different FF share
        //     are not equal widths, and the offsets have to follow the sizes rather than a fixed half.
        {
            const std::size_t odd[2] = {1536, 2560};
            Slice got[2] = {};
            std::string err;
            check(fnx::nat::row_slices(4096, odd, 2, got, err), "unequal slices still make one row: " + err);
            check(got[0].off == 0 && got[0].bytes == 1536, "card 0 stays at the front");
            check(got[1].off == 1536 && got[1].bytes == 2560, "and card 1 starts where card 0 ends, not at 2048");
        }

        // (d) eight cards, because Action::card is sized for 8 and a plan can ask for all of them.
        {
            std::size_t eight[8];
            for (int c = 0; c < 8; ++c) eight[c] = 512;
            Slice got[8] = {};
            std::string err;
            check(fnx::nat::row_slices(4096, eight, 8, got, err), "eight slices of 512 make the row whole: " + err);
            bool walk = true;
            for (int c = 0; c < 8; ++c) walk = walk && got[c].off == (std::size_t) c * 512 && got[c].bytes == 512;
            check(walk, "and the walk is the card order, one slice after another");
        }

        // (e) a row that is one card's worth against two cards' worth of seats: refused, and the refusal repeats
        //     both figures so the operator knows which side of the mismatch to look at.
        {
            const std::size_t two[2] = {2048, 2048};
            Slice got[2] = {};
            std::string err;
            check(!fnx::nat::row_slices(2048, two, 2, got, err), "a one-card row is not a two-card row");
            check(err.find("2048") != std::string::npos && err.find("4096") != std::string::npos,
                  "and the refusal names the row's bytes and the slices' sum: " + err);
        }

        // (f) and the other way round: more row than there are seats for it.
        {
            const std::size_t two[2] = {2048, 1024};
            Slice got[2] = {};
            std::string err;
            check(!fnx::nat::row_slices(6144, two, 2, got, err), "a row longer than both slices is refused too");
            check(err.find("6144") != std::string::npos && err.find("3072") != std::string::npos,
                  "with both numbers again: " + err);
        }

        // (g) a card that holds nothing cannot be part of a row: it would be seated as an empty slice and the layer
        //     would silently lose a share.
        {
            const std::size_t hole[2] = {2048, 0};
            Slice got[2] = {};
            std::string err;
            check(!fnx::nat::row_slices(2048, hole, 2, got, err), "a card with no slice is refused");
            check(err.find("card 1") != std::string::npos, "and the refusal says which card: " + err);
        }

        // (h) the shapes a caller gets wrong rather than the model does.
        {
            const std::size_t two[2] = {2048, 2048};
            Slice got[2] = {};
            std::string err;
            check(!fnx::nat::row_slices(4096, nullptr, 2, got, err), "no slice sizes is a refusal, not a guess");
            check(!fnx::nat::row_slices(4096, two, 0, got, err), "and so is no card at all");
            check(!fnx::nat::row_slices(4096, two, -1, got, err), "or a negative one");
            check(!fnx::nat::row_slices(4096, two, 2, nullptr, err), "and no room for the answers");
            check(!fnx::nat::row_slices(0, two, 2, got, err), "a zero byte row is no row between two cards");
        }

        // (i) arithmetic, so it is repeatable: the same sizes asked twice answer the same way, which is what keeps
        //     one boot's seat layout reproducible (group 8's promise, one level down).
        {
            const std::size_t two[2] = {1000, 2000};
            Slice a[2] = {}, b[2] = {};
            std::string err;
            check(fnx::nat::row_slices(3000, two, 2, a, err) && fnx::nat::row_slices(3000, two, 2, b, err),
                  "the same sizes answer twice");
            check(a[0].off == b[0].off && a[0].bytes == b[0].bytes && a[1].off == b[1].off && a[1].bytes == b[1].bytes,
                  "and both answers are the same bytes");
        }

        verdict("a ledger row is the cards' slices joined in card order, and anything else is refused by both numbers");
    }


    // ---------------------------------------------------------------- 12. a delta names the base it adds onto
    {
        // Step 2b's two ledger keys (design 1.3): `base=` names the asset whose rows a difference adds onto, and
        // `quant=` says which quantization the rebuilt row has to answer in.  Neither is interpreted by the parser.
        // The base is a reference of the same kind `bank=` is -- the engine resolves it, and only the engine knows
        // whether the file behind it is there -- and the quant is a name compared with the seat's own names.  What
        // the parser owns is carrying both exactly, and still refusing a key nobody told it about.
        std::vector<Organ> got;
        std::string err;
        const std::string with_base =
            "layer=31 expert=279 organ=g7-31-279 row=97 gen=12 crc64=0x2b7575c2b6f84abf "
            "bank=${ORG}/core.bank128 base=${BASE}/qwen.gguf quant=iq4_xs tag=LOWRANK_DELTA\n";
        check(fnx::nat::parse_records(with_base, got, err) && got.size() == 1,
              "a delta record with base= and quant= parses: " + err);
        if (got.size() == 1) {
            check(got[0].base_ref == "${BASE}/qwen.gguf",
                  "and base_ref is carried byte for byte, never resolved here: " + got[0].base_ref);
            check(got[0].quant_target == "iq4_xs", "and quant= keeps the name it was given: " + got[0].quant_target);
            check(got[0].format_tag == "LOWRANK_DELTA", "and the tag beside it stays the dictionary's own name");
            check(got[0].layer == 31 && got[0].expert == 279 && got[0].row_id == 97 && got[0].generation == 12 &&
                      got[0].payload_crc64 == 0x2b7575c2b6f84abfull && got[0].bank == "${ORG}/core.bank128",
                  "and no Step 1 field moved out of the way to make room for the two new ones");
        }

        // A Step 1 ledger is one key shorter and reads exactly as it always did -- Step 1's Gate C Run 4 fed these
        // very lines to the engine.  An empty base_ref is not a half-parsed delta: it is a whole row.
        got.clear();
        const std::string step1 =
            "layer=31 expert=279 organ=g7-31-279 row=97 gen=12 crc64=0x2b7575c2b6f84abf "
            "bank=${ORG}/core.bank128 quant=q4_k\n";
        check(fnx::nat::parse_records(step1, got, err) && got.size() == 1,
              "the same record without base= still parses: " + err);
        if (got.size() == 1) {
            check(got[0].base_ref.empty(), "and its base_ref stays empty, because a whole row adds onto nothing");
            check(got[0].quant_target == "q4_k", "and the quant a Step 1 ledger named is the quant it still names");
            check(!fnx::nat::organ_is_delta(got[0]), "and it is still a row this build seats");
        }

        // A whole row is allowed to say where it came from, and a delta without a base is allowed to be read: the
        // requirement belongs to the engine, which is the one that needs the weights.  A parser that demanded it
        // would refuse a file it has always read.
        got.clear();
        check(fnx::nat::parse_records("layer=0 expert=3 tag=RAW base=${BASE}/qwen.gguf\n", got, err) &&
                  got.size() == 1,
              "a whole row that names a base parses too: " + err);
        check(got.size() == 1 && got[0].base_ref == "${BASE}/qwen.gguf" && !fnx::nat::organ_is_delta(got[0]),
              "and the base rides along without turning the row into a difference");
        got.clear();
        check(fnx::nat::parse_records("layer=0 expert=3 tag=LOWRANK_DELTA\n", got, err) && got.size() == 1 &&
                  got[0].base_ref.empty(),
              "and a delta with no base parses, with the refusal left to the engine: " + err);

        // The keys an operator might type instead are refused, not read as the one they meant: an ignored key is a
        // rule somebody thought they had set, and `base` is precisely the kind of field a near-miss would silently
        // drop -- a delta seated against the wrong base answers that layer wrong.
        static const char* WRONG_KEYS[] = {"bases", "Base", "requant", "delta_base", "base_path", "quant_target"};
        for (const char* k : WRONG_KEYS) {
            got.clear();
            const std::string line = std::string("layer=0 expert=4 ") + k + "=${BASE}/qwen.gguf\n";
            check(!fnx::nat::parse_records(line, got, err),
                  "a key spelled next to base= is refused: " + std::string(k));
            check(err.find("does not know") != std::string::npos && err.find(k) != std::string::npos,
                  "and the refusal names the key it did not recognise: " + err);
            check(got.empty(), "and a refused line hands back no half-parsed organ");
        }

        // The sentence a Step 1 operator read is the sentence the default reads today, character for character:
        // design 1.2 keeps Run 4's log greppable, so the comparison is the whole string rather than a fragment.
        Organ named = organ(31, 279);
        named.format_tag = "LOWRANK_DELTA";
        check(fnx::nat::delta_refusal(named) ==
                  "organ g7-31-279 carries LOWRANK_DELTA: its bytes add onto a base, and this build seats whole rows",
              "the delta refusal is still the same characters it was in Step 1: " + fnx::nat::delta_refusal(named));
        Organ anonymous;
        anonymous.layer = 31;
        anonymous.expert = 279;
        anonymous.format_tag = "BITPLANE_SLICE";
        check(fnx::nat::delta_refusal(anonymous) ==
                  "organ layer 31, expert 279 carries BITPLANE_SLICE: its bytes add onto a base, and this build "
                  "seats whole rows",
              "and an organ with no name of its own is named by its layer and expert: " +
                  fnx::nat::delta_refusal(anonymous));

        // Whether this build decodes is decided once, from a knob that is on for exactly "1".  A static latch lives
        // for the life of a process, so every spelling needs a process of its own: each child sets the knob and
        // asks before anybody in it has asked before.
        struct Spell {
            const char* value;   // nullptr is the knob not set at all
            bool expect;
        };
        static const Spell SPELLS[] = {{"1", true}, {"0", false}, {"", false},   {"11", false},
                                       {"yes", false}, {"true", false}, {nullptr, false}};
        std::string wrong;
        fflush(nullptr);
        for (const Spell& sp : SPELLS) {
            const pid_t pid = ::fork();
            if (pid == 0) {
                if (sp.value) ::setenv("FNX_L2_NAT_DELTA", sp.value, 1);
                else ::unsetenv("FNX_L2_NAT_DELTA");
                const bool asked = fnx::nat::delta_on();
                const bool again = fnx::nat::delta_on();
                const bool right = asked == sp.expect && again == sp.expect;
                if (!right) {
                    std::fprintf(stderr, "FNX_L2_NAT_DELTA=%s answered %d then %d, wanted %d\n",
                                 sp.value ? sp.value : "(unset)", (int) asked, (int) again, (int) sp.expect);
                    std::fflush(stderr);
                }
                _exit(right ? 0 : 1);
            }
            int st = 0;
            if (pid < 0 || ::waitpid(pid, &st, 0) < 0 || !WIFEXITED(st) || WEXITSTATUS(st) != 0)
                wrong += wrong.empty() ? std::string(sp.value ? sp.value : "(unset)")
                                       : std::string(", ") + (sp.value ? sp.value : "(unset)");
        }
        check(wrong.empty(), "and only \"1\" turns the decoder on, set in every other spelling or not set at all" +
                                 (wrong.empty() ? std::string() : ": not " + wrong));

        // ... and in the process that has answered, turning the knob afterwards changes nothing: a build that
        // decided half-way through a run which rows believe would seat some organs twice and lose the others.
        ::setenv("FNX_L2_NAT_DELTA", "0", 1);
        const bool first_reading = fnx::nat::delta_on();
        ::setenv("FNX_L2_NAT_DELTA", "1", 1);
        const bool later_reading = fnx::nat::delta_on();
        check(!first_reading && !later_reading, "and the latch is the first reading, not the last one");
        ::unsetenv("FNX_L2_NAT_DELTA");

        // The seat arithmetic never asks about the tag.  What a delta changes is how a row's bytes are made, not
        // which seat they belong in: the same organ planned as a whole row and as a difference takes the same seat,
        // buys the same victim, remembers the same slot, and writes and restores identically.  That is what lets a
        // decoder arrive without moving the layout a Step 1 boot had already decided.
        {
            Board full;
            const int owners[6] = {0, 1, 2, 3, 4, 5};
            full.pack(0, owners, 6);
            for (int e = 0; e < 6; ++e) full.heat[e] = 600 - 100 * e;

            Organ as_row = organ(0, 6);
            Organ as_delta = organ(0, 6);
            as_delta.format_tag = "LOWRANK_DELTA";
            as_delta.base_ref = "${BASE}/qwen.gguf";
            as_delta.quant_target = "iq4_xs";

            const Plan row_plan = fnx::nat::plan(std::vector<Organ>{as_row}, full.seats(), 8);
            const Plan delta_plan = fnx::nat::plan(std::vector<Organ>{as_delta}, full.seats(), 8);
            const Action* ra = action_for(row_plan, 0);
            const Action* da = action_for(delta_plan, 0);
            check(row_plan.seated == 1 && delta_plan.seated == 1 && ra && da,
                  "the organ seats once as a row and once as a delta, so the tag is no planning question");
            if (ra && da) {
                check(ra->expert == da->expert && ra->cards_used == da->cards_used && ra->cards_used == NC,
                      "and it is the same expert, on every card, in both plans");
                bool same = ra->cards_used == da->cards_used;
                for (int c = 0; c < ra->cards_used && c < da->cards_used; ++c)
                    same = same && ra->card[c].pool == da->card[c].pool && ra->card[c].seat == da->card[c].seat &&
                           ra->card[c].victim == da->card[c].victim &&
                           ra->card[c].victim_slot == da->card[c].victim_slot;
                check(same, "seat for seat: the pool, the seat, the victim and the victim's slot are identical");
                check(ra->card[0].victim >= 0 && da->card[0].victim >= 0,
                      "and this board was full, so a real row was displaced either way");
            }

            const Snap before = take(full);
            fnx::nat::apply(delta_plan, full.writer(), full.slots());
            check(!restored(before, full), "the delta plan's write moves the tables like any other write");
            fnx::nat::undo(delta_plan, full.writer());
            check(restored(before, full), "and undo takes every row of it back, owner and slot both");
        }

        // ---- 2b's two widths, and which one is a seat's.  A difference carries its own packed bytes -- rank
        //     coefficients, the values of the channels its mask opens, or one plane of a bit split -- and what has to
        //     land in a seat is the row those bytes were measured over: the base's row.  The engine therefore asks
        //     row_slices() for the base bank's width and keeps the packed width beside it as delta_bytes.  Asked the
        //     other way round every delta is refused, which is the point of this group: the numbers are the mother
        //     ship's own (one expert row of 1,331,200 bytes per card over 4,915,200 channels), so a future edit that
        //     confuses the two fails here instead of on a card.
        {
            const std::size_t card[2] = {1331200, 1331200};
            const std::size_t seat = 2662400;
            const std::size_t chans = 4915200;
            fnx::nat::Slice got[2] = {};
            std::string err;
            check(fnx::nat::row_slices(seat, card, 2, got, err), "a base row of two cards' slices seats");
            check(got[0].off == 0 && got[0].bytes == card[0] && got[1].off == card[0] && got[1].bytes == card[1],
                  "at card order, the first slice first: " + std::to_string(got[1].off));

            const unsigned char tags[3] = {fnx::bank128::TagLowrankDelta, fnx::bank128::TagActiveChanDelta,
                                           fnx::bank128::TagBitplaneSlice};
            const std::size_t packed[3] = {fnx::delta::delta_row_bytes(tags[0], 2, chans, chans),
                                           fnx::delta::delta_row_bytes(tags[1], 0, chans, 1024),
                                           fnx::delta::delta_row_bytes(tags[2], 0, chans, 0)};
            for (int t = 0; t < 3; ++t) {
                const std::string name = fnx::bank128::tag_name(tags[t]);
                check(packed[t] != 0 && packed[t] != seat, name + " carries its own width, not the seat's");
                fnx::nat::Slice no[2] = {};
                err.clear();
                check(!fnx::nat::row_slices(packed[t], card, 2, no, err),
                      name + "'s packed width is refused as a seat width: " + err);
                check(err.find(std::to_string(packed[t])) != std::string::npos &&
                          err.find(std::to_string(seat)) != std::string::npos,
                      "and the refusal names both widths, so the log says which one to read: " + err);
            }

            // A delta that opens every channel is wider than the seat it lands in, not narrower: 4,915,200 fp32
            // values are 19,660,800 bytes against a 2,662,400 byte row.  Nothing in the seat's arithmetic assumes a
            // delta is the smaller of the two, so this too is refused only as a seat width and never as a rule.
            const std::size_t wide = fnx::delta::delta_row_bytes(tags[1], 0, chans, chans);
            check(wide > seat, "a fully open mask is wider than the row it adds onto, and that is legal");
            fnx::nat::Slice nope[2] = {};
            check(!fnx::nat::row_slices(wide, card, 2, nope, err), "and it is refused as a seat width by the same sum");
        }

        verdict("a delta carries its base and its quant, the default says what Step 1 said, and the seat "
                "arithmetic ignores the tag");
    }

    // ---------------------------------------------------------------- 13. a seat is the card's slice of the row
    {
        // A bank holds one whole layer row at the FF width the row was cut at; a card's seat is that card's slice of
        // it.  Group 10 checked the seat's arithmetic on bare sizes, so the two ways of reading a seat had to be
        // told apart by their bytes: the engine used to take a seat from the front of the decoded row, which is the
        // same length and a different set of bytes.  The proportions below are the model that failed Gate C -- 640
        // FF rows of 2,560 input values at 1,360 bytes a row, and 2,560 down rows at 18 bytes a 32-value block --
        // because the refusal named channel 1,642,592 of exactly this row.
        constexpr int kFfn = 640, kGuNin = 2560, kDnNout = 2560, kNexp = 2;
        const std::size_t kGuRb = 1360, kDnBlk = 18, kDnRow = 360;
        std::vector<uint8_t> gmat((std::size_t) kNexp * (std::size_t) kFfn * kGuRb);
        std::vector<uint8_t> umat(gmat.size());
        std::vector<uint8_t> dmat((std::size_t) kNexp * (std::size_t) kDnNout * kDnRow);
        for (std::size_t k = 0; k < gmat.size(); ++k) gmat[k] = (uint8_t) ((k * 131 + 17) & 0xff);
        for (std::size_t k = 0; k < umat.size(); ++k) umat[k] = (uint8_t) ((k * 131 + 91) & 0xff);
        for (std::size_t k = 0; k < dmat.size(); ++k) dmat[k] = (uint8_t) ((k * 131 + 211) & 0xff);

        fnx::expert_fill::GeoIn in;
        in.ff0 = 0;
        in.ff1 = kFfn;
        in.gate.p = gmat.data();
        in.gate.nbytes = gmat.size();
        in.gate.type = 1;
        in.gate.ne0 = kGuNin;
        in.gate.ne1 = kFfn;
        in.gate.ne2 = kNexp;
        in.gate.row_bytes = kGuRb;
        in.up = in.gate;
        in.up.p = umat.data();
        in.down.p = dmat.data();
        in.down.nbytes = dmat.size();
        in.down.type = 2;
        in.down.ne0 = kFfn;
        in.down.ne1 = kDnNout;
        in.down.ne2 = kNexp;
        in.down.row_bytes = kDnRow;
        in.dn_block = 32;
        in.dn_type_bytes = kDnBlk;
        in.min_experts = kNexp;

        fnx::expert_fill::RowGeo wfg;
        const char* why = nullptr;
        check(fnx::expert_fill::row_geometry(in, wfg, &why),
              "the row at the whole FF width is a row: " + std::string(why ? why : ""));
        check(wfg.ok && wfg.gs == (std::size_t) 1740800 && wfg.ds == (std::size_t) 921600,
              "and it is gate|up of 1,740,800 bytes over down of 921,600, not " + std::to_string(wfg.gs) + " + " +
                  std::to_string(wfg.ds));
        std::vector<char> wide[2];
        for (int e = 0; e < kNexp; ++e) {
            wide[e].assign(wfg.gs + wfg.ds, 0);
            check(fnx::expert_fill::fill_row(wfg, e, wide[e].data()), "the whole row of expert " +
                      std::to_string(e) + " is cut");
        }

        fnx::nat::CardGeo cgeo[2] = {};
        cgeo[0].ff0 = 0;
        cgeo[0].ff1 = 320;
        cgeo[1].ff0 = 320;
        cgeo[1].ff1 = kFfn;
        for (int c = 0; c < 2; ++c) {
            const std::size_t span = (std::size_t) (cgeo[c].ff1 - cgeo[c].ff0);
            cgeo[c].gu_row_bytes = kGuRb;
            cgeo[c].gu_n_in = kGuNin;
            cgeo[c].dn_n_out = kDnNout;
            cgeo[c].dn_type_bytes = kDnBlk;
            cgeo[c].gu_stride = 2 * span * kGuRb;
            cgeo[c].dn_stride = (std::size_t) kDnNout * (span / 32) * kDnBlk;
        }
        const std::size_t seat_bytes = cgeo[0].gu_stride + cgeo[0].dn_stride;
        check(cgeo[0].gu_stride == (std::size_t) 870400 && cgeo[0].dn_stride == (std::size_t) 460800 &&
                  seat_bytes == (std::size_t) 1331200,
              "a card's seat is 870,400 + 460,800 = 1,331,200 bytes, half the row and no more");

        fnx::nat::WideGeo wg;
        std::string err;
        check(fnx::nat::wide_geometry(cgeo, 2, wg, err), "the two slices agree on one row: " + err);
        check(wg.ffn == kFfn && wg.bytes == wide[0].size() && wg.chans == (std::size_t) 4915200,
              "and the row they describe is " + std::to_string(wg.bytes) + " bytes over " +
                  std::to_string(wg.chans) + " channels, which is the width a delta is measured over");
        check(wg.gu_bytes == wfg.gs && wg.dn_bytes == wfg.ds,
              "geometry and fill agree on both halves: " + std::to_string(wg.gu_bytes) + " + " +
                  std::to_string(wg.dn_bytes));

        for (int e = 0; e < kNexp; ++e) {
            for (int c = 0; c < 2; ++c) {
                fnx::expert_fill::GeoIn card_in = in;
                card_in.ff0 = cgeo[c].ff0;
                card_in.ff1 = cgeo[c].ff1;
                fnx::expert_fill::RowGeo cfg;
                const char* cwhy = nullptr;
                check(fnx::expert_fill::row_geometry(card_in, cfg, &cwhy), "card " + std::to_string(c) +
                          " cuts its own slice: " + std::string(cwhy ? cwhy : ""));
                check(cfg.gs + cfg.ds == seat_bytes, "and its seat is the length the two copies use");
                std::vector<char> ref(cfg.gs + cfg.ds, -1);
                std::vector<unsigned char> got(cfg.gs + cfg.ds, 0);
                check(fnx::expert_fill::fill_row(cfg, e, ref.data()), "the tensors answer for that slice");
                check(fnx::nat::gather_card(wg, c, (const unsigned char*) wide[e].data(), wide[e].size(), got.data(),
                                            got.size(), err), "and the row gathers to the same answer");
                check(std::memcmp(got.data(), ref.data(), got.size()) == 0,
                      "card " + std::to_string(c) + " expert " + std::to_string(e) +
                                      ": the gathered seat is the sliced seat, byte for byte");
            }
        }

        // The old read took card 0's seat from the front of the stage: both are 1,331,200 bytes, so every length
        // check and every sum agreed and only the bytes disagreed.  Channel 1,642,592 -- up row 1, block 51 -- sits
        // at byte 872,627 of the row, where a card's seat wants down row 12's block offset 67: byte 1,745,187.
        {
            const std::size_t gu_blk = kGuRb * 32 / (std::size_t) kGuNin;
            const std::size_t probe_chan = 1642592;
            const std::size_t up_idx = probe_chan - (std::size_t) kFfn * (std::size_t) kGuNin;
            const std::size_t at = wg.gu_bytes / 2 + (up_idx / (std::size_t) kGuNin) * kGuRb +
                                   (up_idx % (std::size_t) kGuNin / 32) * gu_blk;
            check(at == (std::size_t) 872627, "the refused channel is byte 872,627 of the row, not of a seat");
            std::vector<char> old0(seat_bytes, 0);
            std::vector<unsigned char> got0(seat_bytes, 0);
            std::memcpy(old0.data(), wide[0].data(), seat_bytes);
            check(fnx::nat::gather_card(wg, 0, (const unsigned char*) wide[0].data(), wide[0].size(), got0.data(),
                                        got0.size(), err), "card 0 gathers its seat once more");
            check(std::memcmp(old0.data(), got0.data(), seat_bytes) != 0,
                  "the front of the row is not the seat: an equal length is not an equal row");
            const std::size_t down_at = wg.gu_bytes + (std::size_t) 12 * wg.dn_row_bytes + 67;
            check(down_at == (std::size_t) 1745187 && got0[at] == (unsigned char) wide[0][down_at],
                  "what belongs at byte 872,627 of the seat is down row 12 of the row, at " +
                      std::to_string(down_at));
            check((unsigned char) old0[at] != got0[at],
                  "the old read had an up byte sitting in a down block: decoded in the wrong format, that is the "
                  "value no seat can hold");
        }

        // A card set that does not tile the FF width is refused with both figures, never seated on a guess.  Every
        // case goes through one helper, because a message built at the call site can be built before the call: a
        // check that reads the error of the case before it passes for the wrong reason, and the operator reading
        // the log later is shown the wrong reason too.
        {
            auto refused = [&](const fnx::nat::CardGeo* cs, int n, const char* want, const std::string& what) {
                fnx::nat::WideGeo bad;
                std::string e2;
                const bool refused_it = !fnx::nat::wide_geometry(cs, n, bad, e2);
                check(refused_it && e2.find(want) != std::string::npos, what + ": " + e2);
            };
            // A slice is three figures at once: the range and the two strides it implies.  Changing the range alone
            // tests the seat check, not the one it is meant to test, so a mutated card gets all three.
            auto slice_of = [&](fnx::nat::CardGeo& g, int f0, int f1) {
                g.ff0 = f0;
                g.ff1 = f1;
                const std::size_t span = (std::size_t) (f1 - f0);
                g.gu_stride = 2 * span * kGuRb;
                g.dn_stride = (std::size_t) kDnNout * (span / 32) * kDnBlk;
            };
            refused(cgeo, 0, "divide between", "no card at all is refused");
            refused(nullptr, 2, "FF slices of", "and so is no set of slices");
            const fnx::nat::CardGeo dup[2] = {cgeo[0], cgeo[0]};
            refused(dup, 2, "FF row 320 belongs to no card", "two cards claiming one slice strand the rest");
            fnx::nat::CardGeo gap[2] = {cgeo[0], cgeo[1]};
            slice_of(gap[1], 352, kFfn);
            refused(gap, 2, "FF row 320 belongs to no card", "a gap names the row nobody holds");
            fnx::nat::CardGeo off[2] = {cgeo[0], cgeo[1]};
            slice_of(off[0], 32, 352);
            refused(off, 2, "no card holds FF row 0", "a set that starts above zero strands the layer's bottom");
            fnx::nat::CardGeo odd[2] = {cgeo[0], cgeo[1]};
            odd[0].ff1 = 321;
            odd[1].ff0 = 321;
            refused(odd, 2, "not whole 32-value blocks", "a slice that is not whole blocks cannot cut a down row");
            fnx::nat::CardGeo other[2] = {cgeo[0], cgeo[1]};
            other[1].gu_row_bytes = kGuRb + 1;
            refused(other, 2, "are not the same layer", "a card that disagrees about the layer is refused");
            fnx::nat::CardGeo pad_gu[2] = {cgeo[0], cgeo[1]};
            pad_gu[1].gu_stride += 1;
            refused(pad_gu, 2, "seats gate|up as", "a padded gate|up half moves bytes without saying so");
            fnx::nat::CardGeo pad_dn[2] = {cgeo[0], cgeo[1]};
            pad_dn[1].dn_stride += 1;
            refused(pad_dn, 2, "seats down as", "and so does a padded down half");
            fnx::nat::CardGeo hole[1] = {cgeo[0]};
            hole[0].ff1 = hole[0].ff0;
            refused(hole, 1, "holds some of them", "a card that seats no FF row is not a card that seats a layer");
        }

        // The caller's own mistakes, refused with the numbers named rather than trimmed into place.
        {
            std::vector<unsigned char> seat(seat_bytes, 0);
            auto bad_gather = [&](const fnx::nat::WideGeo& g, int card, const unsigned char* row,
                                  std::size_t row_bytes, unsigned char* dst, std::size_t dst_bytes,
                                  const char* want, const std::string& what) {
                std::string e3;
                const bool refused_it = !fnx::nat::gather_card(g, card, row, row_bytes, dst, dst_bytes, e3);
                check(refused_it && e3.find(want) != std::string::npos, what + ": " + e3);
            };
            bad_gather(wg, 0, nullptr, wg.bytes, seat.data(), seat.size(), "is not there", "no row to gather");
            bad_gather(wg, 0, (const unsigned char*) wide[0].data(), wg.bytes, nullptr, seat_bytes,
                       "nowhere to write it", "no seat to write into");
            bad_gather(wg, -1, (const unsigned char*) wide[0].data(), wg.bytes, seat.data(), seat.size(),
                       "was asked for a slice of a row held by", "card -1 is not a card");
            bad_gather(wg, 2, (const unsigned char*) wide[0].data(), wg.bytes, seat.data(), seat.size(),
                       "held by 2", "card 2 of a two-card row is not either");
            bad_gather(wg, 0, (const unsigned char*) wide[0].data(), wg.bytes - 1, seat.data(), seat.size(),
                       "handed over for a row of", "part of a row is not a row");
            bad_gather(wg, 0, (const unsigned char*) wide[0].data(), wg.bytes, seat.data(), seat_bytes - 1,
                       "its slice needs", "and a seat too small is refused, not trimmed");
            const fnx::nat::WideGeo nothing;
            bad_gather(nothing, 0, (const unsigned char*) wide[0].data(), wide[0].size(), seat.data(), seat.size(),
                       "geometry was agreed", "gathering before the geometry is agreed is refused too");
        }

        verdict("a card's seat is gathered out of the whole row, and the front of the row is not that seat");
    }

    // ---------------------------------------------------------------- 14. one ledger, one closing tally
    {
        // The engine's closing line answers for the whole ledger, while plan() answers for the slice it was handed:
        // a graduation seats its organs over several quiet boundaries, and printing the last boundary's numbers is
        // how one boot read "0 of 4 ... 2 already answered" out of a four-organ graduation whose base check had
        // refused exactly one organ.  The engine keeps one verdict per organ and folds each plan's outcome vector
        // into it; the fold and the count below are that same code, so the sentence a real boot prints is a sentence
        // a desk can reproduce without a card.
        // The fold and the count are l2_naturalize.hpp's own -- the same two calls engine.cu makes at every quiet
        // boundary and from which it prints its closing line -- so the sentence a real boot prints is a sentence a
        // desk can reproduce without a card. They used to be copied out here, which is how the engine's running sum
        // of landings and this desk's per-organ count could drift apart and did (see the last case below).

        Board full;
        const int packed[6] = {0, 1, 2, 3, 4, 5};
        full.pack(0, packed, 6);
        for (int e = 0; e < NL * NE; ++e) full.heat[(std::size_t) e] = 600 - 100 * e;
        // Experts 0..5 sit in every card's pool 0; these four organs are the ones no card holds yet, so a seat has
        // to be bought for each of them.
        const std::vector<Organ> four = {organ(0, 6), organ(0, 7), organ(1, 0), organ(1, 1)};
        const std::vector<int> all = {0, 1, 2, 3};

        {
            std::vector<int> verdict(four.size(), fnx::nat::OUT_NONE);
            const Plan pl = plan(four, full.seats(), 8);
            fold(verdict, all, pl.outcome);
            const Tally t = tally(verdict);
            check(pl.seated == 4 && pl.held == 0 && pl.no_room == 0 && pl.refused == 0 && pl.cut == 0,
                  "four organs nobody holds and a quota of 8: four seats, nothing held");
            check(t.seated == 4 && t.answered == 0 && t.noroom == 0 && t.refused == 0,
                  "and the closing line reads four seats and no other word");
            check(t.whole() == (int) four.size(), "every organ is counted exactly once");
        }

        {
            std::vector<int> verdict(1, fnx::nat::OUT_NONE);
            const std::vector<int> one = {0};
            const Plan pl = plan({organ(0, 0)}, full.seats(), 8);
            fold(verdict, one, pl.outcome);
            check(pl.held == 1 && pl.seated == 0 && pl.actions.empty(),
                  "an organ every card already seats is answered, not seated a second time");
            check(verdict[0] == fnx::nat::OUT_HELD, "its verdict says which one, so the log can name it once");
        }

        {
            std::vector<int> verdict(four.size(), fnx::nat::OUT_NONE);
            const Plan pl = plan(four, full.seats(), 2);
            fold(verdict, all, pl.outcome);
            const Tally t = tally(verdict);
            check(pl.seated == 2 && pl.cut == 2, "a quota of 2 lets two through and cuts two");
            check(pl.outcome[0] == fnx::nat::OUT_SEATED && pl.outcome[1] == fnx::nat::OUT_SEATED &&
                      pl.outcome[2] == fnx::nat::OUT_NONE && pl.outcome[3] == fnx::nat::OUT_NONE,
                  "the cut organs carry no verdict at all: no card was asked about them");
            check(t.seated == 2 && t.whole() == 2, "so a cut organ is never counted as held, refused or seated");
        }

        {
            // Run 5c's shape: one organ refused by the base digest before the cards were asked, three seated.
            std::vector<int> verdict(four.size(), fnx::nat::OUT_NONE);
            verdict[3] = fnx::nat::OUT_REFUSED;   // resolve(): "was learned on a base that folds ..."
            const std::vector<int> three = {0, 1, 2};
            const std::vector<Organ> ready = {four[0], four[1], four[2]};
            const Plan pl = plan(ready, full.seats(), 8);
            fold(verdict, three, pl.outcome);
            const Tally t = tally(verdict);
            check(pl.seated == 3 && pl.held == 0, "the three organs the cards were asked about all seat");
            check(t.seated == 3 && t.answered == 0 && t.noroom == 0 && t.refused == 1,
                  "and the run still closes with the refused one: three hold, one refused");
            check(t.whole() == (int) four.size(), "four records in, four counted once");
        }

        {
            const std::vector<Organ> mixed = {organ(0, 0), organ(0, 1), organ(0, 6), organ(0, 7)};
            std::vector<int> verdict(mixed.size(), fnx::nat::OUT_NONE);
            const Plan pl = plan(mixed, full.seats(), 8);
            fold(verdict, all, pl.outcome);
            const Tally t = tally(verdict);
            check(pl.held == 2 && pl.seated == 2, "two the cards answered themselves, two the ledger seats");
            check(t.answered == 2 && t.seated == 2 && t.noroom == 0 && t.refused == 0 && t.whole() == 4,
                  "and both halves reach the closing line, not only the one the last boundary filled");
        }

        {
            // A seat filled at an earlier boundary keeps its verdict while a later boundary plans around it: the
            // fold is sticky for a seat, which is the only way a graduation spread over three boundaries can close
            // with all of its seats and still name the organs the cards answered for themselves.
            Board open_board;
            open_board.pack(0, packed, 6);
            for (int e = 0; e < NL * NE; ++e) open_board.heat[(std::size_t) e] = 600 - 100 * e;
            std::vector<int> verdict(2, fnx::nat::OUT_NONE);
            const std::vector<Organ> first_ask = {organ(0, 6)};
            const std::vector<Organ> both_ask = {organ(0, 6), organ(0, 7)};
            const Plan first = plan(first_ask, open_board.seats(), 8);
            fold(verdict, std::vector<int>(1, 0), first.outcome);
            fnx::nat::apply(first, open_board.writer(), open_board.slots());
            const Plan next = plan(both_ask, open_board.seats(), 8);
            fold(verdict, all, next.outcome);
            const Tally t = tally(verdict);
            check(first.seated == 1, "the first boundary seats one organ");
            check(next.seated == 1 && next.held == 1, "the second seats the other and finds the first answered");
            check(t.seated == 2 && t.answered == 0 && t.whole() == 2,
                  "and the tally keeps the seat the run really filled instead of recounting it as the cards' own");
        }

        {
            // run/20261224-032246's Run 12a, reproduced.  A seat a graduation holds is an arena slot, and the arena
            // lends slots to K/V: the line naming the seat goes back (engine.cu's arena_set side), the card stops
            // holding the expert, and the next boundary's plan correctly asks for that organ again.  The bytes land
            // a second time; the seat is the one seat it already was.  The engine summed its landings, so a 48-record
            // ledger whose organs flapped closed as "48 of 48 seat(s) hold a graduation's organs, 33 organ(s)
            // already answered from one" -- 81 out of 48 -- and s4doff_seats / s4d_nat_equals_text went red.
            Board flap;
            const int packed_two[6] = {0, 1, 2, 3, 4, 5};
            flap.pack(0, packed_two, 6);
            for (int e = 0; e < NL * NE; ++e) flap.heat[(std::size_t) e] = 600 - 100 * e;
            const std::vector<Organ> two = {organ(0, 6), organ(0, 7)};
            const std::vector<int> both = {0, 1};
            std::vector<int> verdict(2, fnx::nat::OUT_NONE);
            std::vector<unsigned char> landed(2, 0);   // what engine.cu's NatState::landed_once carries
            const Plan first = plan(two, flap.seats(), 8);
            fold(verdict, both, first.outcome);
            fnx::nat::apply(first, flap.writer(), flap.slots());
            for (const Action& a : first.actions) landed[(std::size_t) a.organ] = 1;
            const Tally first_tally = tally(verdict, landed);
            check(first.actions.size() == 2 && first_tally.seated == 2 && first_tally.whole() == 2,
                  "the boundary that starts with both organs outside seats its two and counts two");
            // A slot lent to K/V takes expert 6 home: the owner column, and the slot the row answers from.
            for (int c = 0; c < NC; ++c) {
                flap.slot[(size_t) c][(size_t) (0 * NE + 6)] = EMPTY;
                for (int p = 0; p < NP; ++p)
                    for (int& v : flap.own[(size_t) (c * NP + p)])
                        if (v == 6) v = EMPTY;
            }
            const Plan next = plan(two, flap.seats(), 8);
            fold(verdict, both, next.outcome);
            fnx::nat::apply(next, flap.writer(), flap.slots());
            for (const Action& a : next.actions)
                if (!landed[(size_t) a.organ]) { landed[(size_t) a.organ] = 1; }
            const int copies = (int) first.actions.size() + (int) next.actions.size();
            const Tally truth = tally(verdict, landed);
            check(next.actions.size() == 1 && next.held == 1,
                  "the boundary after the lend seats the organ that lost its seat, and calls the other one answered");
            check(copies == 3, "three copies went across the two boundaries: the number the old sum printed");
            check(truth.seated == 2 && truth.answered == 0 && truth.noroom == 0 && truth.whole() == 2,
                  "the ledger the closing line prints is two seats and no more: a seat the run filled is its own "
                  "seat forever, never the cards' answer and never a second seat");
            // The proof that the run's own record, not the label a boundary left behind, is what keeps a filled
            // seat a seat.  A verdict that came back saying "the cards answer this one themselves" must not move an
            // organ the run landed out of the seats column -- that is the hole the copies fell into.
            std::vector<int> relabel = verdict;
            relabel[0] = fnx::nat::OUT_HELD;
            const Tally by_flag = tally(relabel, landed);
            check(by_flag.seated == 2 && by_flag.answered == 0 && by_flag.whole() == 2,
                  "the run's proof outranks a later label: an organ this run seated is its seat, not the cards'");
            // The proof the engine's clamp stops making copies: it asks for the quota that is left, and the quota it
            // has left is measured in seats, not in copies.
            const Plan third = plan(two, flap.seats(), 8 - truth.seated);
            check(third.seated == 0 && third.held == 2 && third.cut == 0,
                  "with both seats standing again the next boundary buys nothing, so the pass can finish");
        }

        verdict("one ledger closes with one tally: seats, the cards' own answers, and refusals, each counted once");
    }
    std::printf("l2_naturalize_test: %d check(s) failed\n", fails);
    return fails ? 1 : 0;
}
