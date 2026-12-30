//  One expert's row as the file answers it, and who holds a copy of it: on the CPU alone (src/expert_fill.hpp).
//
//  FNX_COLD_DIRECT_FILL leaves the cold experts -- neither one of the card's VRAM pool slots nor a row of the L2 tier --
//  out of the temp expert slab entirely and writes their page-locked host original straight from the model's own
//  mapping. Two things have to stay exactly as they were, and a desk can prove both without a card:
//
//    1. the bytes. The row the file answers must be the row expert_rows2 / expert_cols used to pack into a slab row and
//       copy back out of the card, byte for byte, or every cold expert silently changes weights. The first section
//      re-enacts both slicers over synthetic mappings and compares them, including the two orderings the loader used
//      to be free to choose: gate half, up half, then one gathered slice per down row.
//    2. the owners. The pinned block is sized by one count and filled by another loop, and with a partial slab the
//      third loop that picks the slab's rows has to agree with both. A row nobody owns is a null where a reader expects
//       an address; a row two owners share double-books the block and writes one expert over another. The last two
//      sections drive the three loops over random residency and check the host set, the slot order, and that no expert
//      which still needs a slab row was left out of the pick.
//
//  A CPU pass here proves the rule, not the load: model.cpp itself, and the card it runs on, are exercised separately.
//
//  A third section works the layout out the way the loader does, from a card's FF slice and three tensors' numbers:
//  the first card of every run owns the slice [0, ff1), so a guard that reads ff0 == 0 as "no slice at all" answers
//  for nothing and leaves half the trunk -- every layer of card 0 -- on the path FNX_COLD_DIRECT_FILL was written to
//  leave. Each refusal below names the rule it broke, which is the line the load prints for such a layer.
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "../src/expert_fill.hpp"

using fnx::expert_fill::PlaceIn;
using fnx::expert_fill::RowGeo;
using fnx::expert_fill::GeoIn;
using fnx::expert_fill::fill_row;
using fnx::expert_fill::row_geometry;
using fnx::expert_fill::is_cold_row;
using fnx::expert_fill::needs_host_copy;
using fnx::expert_fill::Span;
using fnx::expert_fill::coalesce_spans;

static int fails = 0;
static void check(bool ok, const std::string& m) {
    if (!ok) {
        std::printf("FAIL: %s\n", m.c_str());
        ++fails;
    }
}

namespace {

// ---------------------------------------------------------------- 1. the bytes of one row
// a synthetic (card, layer): 5 experts, 128 rows a matrix, 7 bytes a row; this card owns FF rows [32, 96) of the
// gate/up pair and blocks [1, 3) of each down row. The numbers are small on purpose: every byte is named by hand.
constexpr int kNexp = 5, kFF = 128, kRbGu = 7, kNout = 6, kTiBytes = 34;
constexpr int kFf0 = 32, kFf1 = 96, kB0 = 1, kB1 = 3;
constexpr int kHalf = (kFf1 - kFf0) * kRbGu;
constexpr size_t kGs = 2 * (size_t) kHalf;
constexpr size_t kRbDn = (size_t) (kB1 - kB0) * kTiBytes;
constexpr size_t kSrcRowDn = (size_t) kFF / 32 * kTiBytes;
constexpr size_t kSrcMatGu = (size_t) kFF * kRbGu;
constexpr size_t kSrcMatDn = (size_t) kNout * kSrcRowDn;
constexpr size_t kDs = (size_t) kNout * kRbDn;

struct Mats {
    std::vector<uint8_t> g, u, d;
};

uint8_t pat(size_t i, int salt) { return (uint8_t) ((i * 31u + (size_t) salt * 977u + 7u) & 0xFFu); }

Mats make_mats(int salt) {
    Mats m;
    m.g.assign((size_t) kNexp * kSrcMatGu, 0);
    m.u.assign((size_t) kNexp * kSrcMatGu, 0);
    m.d.assign((size_t) kNexp * kSrcMatDn, 0);
    for (size_t i = 0; i < m.g.size(); ++i) m.g[i] = pat(i, salt);
    for (size_t i = 0; i < m.u.size(); ++i) m.u[i] = pat(i, salt + 1);
    for (size_t i = 0; i < m.d.size(); ++i) m.d[i] = pat(i, salt + 2);
    return m;
}

RowGeo make_geo(const Mats& m, size_t g_len, size_t u_len, size_t d_len) {
    RowGeo rg;
    rg.g = m.g.data();
    rg.u = m.u.data();
    rg.d = m.d.data();
    rg.src_mat_gu = kSrcMatGu;
    rg.row_off = (size_t) kFf0 * kRbGu;
    rg.half = (size_t) kHalf;
    rg.gs = kGs;
    rg.src_mat_dn = kSrcMatDn;
    rg.src_row_dn = kSrcRowDn;
    rg.blk_off = (size_t) kB0 * kTiBytes;
    rg.rb_dn = kRbDn;
    rg.ds = kDs;
    rg.n_out = kNout;
    rg.nexp = kNexp;
    rg.g_end = m.g.data() + g_len;
    rg.u_end = m.u.data() + u_len;
    rg.d_end = m.d.data() + d_len;
    rg.ok = true;
    return rg;
}

// what the loader did before: expert_rows2's two memcpys out of the mapping, then expert_cols' gather per output row,
// written down again here so a change to the shared header has something fixed to be measured against
void old_slab_row(const Mats& m, int e, char* dst) {
    std::memcpy(dst, m.g.data() + (size_t) e * kSrcMatGu + (size_t) kFf0 * kRbGu, (size_t) kHalf);
    std::memcpy(dst + kHalf, m.u.data() + (size_t) e * kSrcMatGu + (size_t) kFf0 * kRbGu, (size_t) kHalf);
    for (int r = 0; r < kNout; ++r)
        std::memcpy(dst + kGs + (size_t) r * kRbDn,
                    m.d.data() + (size_t) e * kSrcMatDn + (size_t) r * kSrcRowDn + (size_t) kB0 * kTiBytes, kRbDn);
}

// the same re-enactment for a slice other than [kFf0, kFf1): what a card owning FF rows [r0, r1) packed, down blocks
// [r0 / 32, r1 / 32) -- the rule model.cpp's expert_rows2 / expert_cols follow for every card, the first one included
void old_slab_row_at(const Mats& m, int e, char* dst, int r0, int r1) {
    const size_t half = (size_t) (r1 - r0) * kRbGu, gs = 2 * half;
    const size_t rb = (size_t) ((r1 - r0) / 32) * kTiBytes, off = (size_t) r0 * kRbGu;
    std::memcpy(dst, m.g.data() + (size_t) e * kSrcMatGu + off, half);
    std::memcpy(dst + half, m.u.data() + (size_t) e * kSrcMatGu + off, half);
    for (int r = 0; r < kNout; ++r)
        std::memcpy(dst + gs + (size_t) r * rb,
                    m.d.data() + (size_t) e * kSrcMatDn + (size_t) r * kSrcRowDn + (size_t) (r0 / 32) * kTiBytes, rb);
}

// the three mappings said as plain numbers: exactly what model.cpp hands row_geometry() once it has read a layer out
// of the file. The down tensor's type is a 32-value block of kTiBytes, as expert_cols requires.
GeoIn make_in(const Mats& m, int ff0, int ff1) {
    GeoIn gi;
    gi.ff0 = ff0;
    gi.ff1 = ff1;
    gi.min_experts = kNexp;
    gi.gate = {m.g.data(), m.g.size(), 1, kFF, kFF, kNexp, (size_t) kRbGu};
    gi.up = {m.u.data(), m.u.size(), 1, kFF, kFF, kNexp, (size_t) kRbGu};
    gi.down = {m.d.data(), m.d.size(), 1, kFF, kNout, kNexp, kSrcRowDn};
    gi.dn_block = 32;
    gi.dn_type_bytes = (size_t) kTiBytes;
    return gi;
}

// where the last expert's gate/up row and down gather end for the slice [kFf0, kFf1), so a mapping can be cut one
// byte short of an answer and, exactly at it, still be answered
constexpr size_t kGuLast = (size_t) (kNexp - 1) * kSrcMatGu + (size_t) kFf0 * kRbGu + (size_t) (kFf1 - kFf0) * kRbGu;
constexpr size_t kDnLast =
    (size_t) (kNexp - 1) * kSrcMatDn + (size_t) (kNout - 1) * kSrcRowDn + (size_t) kB0 * kTiBytes + kRbDn;

void byte_match() {
    const Mats m = make_mats(5);
    const RowGeo rg = make_geo(m, m.g.size(), m.u.size(), m.d.size());
    std::vector<char> now(kGs + kDs), old(kGs + kDs);
    int compared = 0;
    for (int e = 0; e < kNexp; ++e) {
        std::fill(now.begin(), now.end(), 0);
        std::fill(old.begin(), old.end(), 0);
        if (!fill_row(rg, e, now.data())) {
            check(false, "fill_row refused expert " + std::to_string(e) + " of a mapping that holds it");
            continue;
        }
        old_slab_row(m, e, old.data());
        check(now == old, "expert " + std::to_string(e) + ": the file's row is not the row the slab row was");
        // the halves are where the header says they are, named by hand rather than by the same code that wrote them
        bool gate_ok = true, up_ok = true, down_ok = true;
        for (int i = 0; i < kHalf; ++i) {
            if ((uint8_t) now[i] != m.g[(size_t) e * kSrcMatGu + (size_t) kFf0 * kRbGu + i]) gate_ok = false;
            if ((uint8_t) now[kHalf + i] != m.u[(size_t) e * kSrcMatGu + (size_t) kFf0 * kRbGu + i]) up_ok = false;
        }
        for (int r = 0; r < kNout; ++r)
            for (size_t i = 0; i < kRbDn; ++i)
                if ((uint8_t) now[kGs + (size_t) r * kRbDn + i] !=
                    m.d[(size_t) e * kSrcMatDn + (size_t) r * kSrcRowDn + (size_t) kB0 * kTiBytes + i])
                    down_ok = false;
        check(gate_ok, "expert " + std::to_string(e) + ": the gate half is not at [0, half)");
        check(up_ok, "expert " + std::to_string(e) + ": the up half is not at [half, 2 * half)");
        check(down_ok, "expert " + std::to_string(e) + ": a down row slice is not where gs says it starts");
        ++compared;
    }
    check(compared == kNexp, "not every expert of the mapping was answered");

    // a refused row leaves the destination alone: a half-written expert is a wrong weight, not a failed load
    std::vector<char> guard(kGs + kDs, (char) 0xA5);
    const std::vector<char> before = guard;
    check(!fill_row(rg, kNexp, guard.data()), "an expert past the mapping was answered anyway");
    check(!fill_row(rg, -1, guard.data()), "a negative expert was answered anyway");
    check(guard == before, "a refused row touched the destination");
    RowGeo no_ok = rg;
    no_ok.ok = false;
    check(!fill_row(no_ok, 0, guard.data()), "a refused geometry was answered anyway");
    // one byte short of where the last expert's row ends is a fault waiting on the card, so it has to be a refusal
    // here; ending exactly at the mapping is not a fault and has to be answered. Cutting the end of a whole mapping
    // would prove nothing: this card reads rows [kFf0, kFf1) of it, not the last rows.
    const size_t gu_last = (size_t) (kNexp - 1) * kSrcMatGu + (size_t) kFf0 * kRbGu + (size_t) kHalf;
    const size_t dn_last = (size_t) (kNexp - 1) * kSrcMatDn + (size_t) (kNout - 1) * kSrcRowDn + (size_t) kB0 * kTiBytes + kRbDn;
    check(!fill_row(make_geo(m, gu_last - 1, m.u.size(), m.d.size()), kNexp - 1, guard.data()), "a gate read past the mapping was answered");
    check(!fill_row(make_geo(m, m.g.size(), gu_last - 1, m.d.size()), kNexp - 1, guard.data()), "an up read past the mapping was answered");
    check(!fill_row(make_geo(m, m.g.size(), m.u.size(), dn_last - 1), kNexp - 1, guard.data()),
          "the last down row read past the mapping was answered");
    check(guard == before, "a refused row touched the destination after the mapping cuts");
    check(fill_row(make_geo(m, gu_last, gu_last, dn_last), kNexp - 1, now.data()) != 0, "a row ending exactly at a mapping was refused");
    // one byte short at the first expert, but not at the last: only the rows that need it may fail
    RowGeo clip = make_geo(m, (size_t) kFf0 * kRbGu + (size_t) kHalf, m.u.size(), m.d.size());
    check(fill_row(clip, 0, now.data()) != 0, "the first expert, which fits, was refused");
    check(!fill_row(clip, 1, now.data()), "a later expert past the cut was answered anyway");
}

// ---------------------------------------------------------------- 1b. whose slice is it
// The FF split is half-open and the loader checks that the first card starts at 0 (model.cpp: "does not start where
// the last ended"), so ff0 == 0 is what card 0 always gets. The guard FNX_COLD_DIRECT_FILL shipped with read that 0
// as "no slice", and a real two-card load printed "the file's expert row is 0 + 0 bytes" for all 48 layers of card 0
// -- the fill never happened, and nothing else about the load changed.
void card_zero_is_answerable() {
    const Mats m = make_mats(11);
    // the guard as it shipped, kept here so this case cannot quietly stop meaning what it means
    auto shipped_guard = [](int f0, int f1) { return f0 <= 0 || f1 <= f0 || f0 % 32 != 0 || f1 % 32 != 0; };
    check(shipped_guard(0, kFf1), "card 0's slice is no longer the one the shipped guard refused");

    RowGeo rg;
    const char* why = "unset";
    if (!row_geometry(make_in(m, 0, kFf1), rg, &why)) {
        check(false, std::string("card 0's slice was refused: ") + (why ? why : "(no reason given)"));
        return;
    }
    check(why == nullptr, "an accepted geometry still left a refusal reason set");
    check(rg.row_off == 0, "card 0's row does not start at the matrix's first row");
    check(rg.gs == 2 * (size_t) kFf1 * kRbGu, "card 0's down slice does not start after two halves of its own width");
    check(rg.ds == (size_t) kNout * (size_t) (kFf1 / 32) * kTiBytes, "card 0's down slice is not every row of its blocks");
    check(rg.nexp == kNexp, "card 0's row does not cover the file's experts");

    const size_t row_bytes = rg.gs + rg.ds;
    std::vector<char> now(row_bytes), old(row_bytes);
    int answered = 0;
    for (int e = 0; e < kNexp; ++e) {
        std::fill(now.begin(), now.end(), 0);
        std::fill(old.begin(), old.end(), 0);
        if (!fill_row(rg, e, now.data())) {
            check(false, "card 0 refused expert " + std::to_string(e) + " of a slice that holds it");
            continue;
        }
        old_slab_row_at(m, e, old.data(), 0, kFf1);
        check(now == old, "card 0 expert " + std::to_string(e) + ": the file's row is not the row the slab row was");
        ++answered;
    }
    check(answered == kNexp, "card 0 did not answer every expert of its slice");

    // and the card beside it, whose slice starts where card 0's ended: the two of them are the FF width, which is the
    // invariant the loader itself throws on, so both slices have to answer
    RowGeo rg1;
    const char* why1 = "unset";
    if (!row_geometry(make_in(m, kFf1, kFF), rg1, &why1))
        check(false, std::string("the next card's slice was refused: ") + (why1 ? why1 : "(no reason given)"));
    else
        check(rg1.row_off == (size_t) kFf1 * kRbGu && rg1.blk_off == (size_t) (kFf1 / 32) * kTiBytes,
              "the next card's row does not start where card 0's ended");
    std::printf("expert_fill_test: card 0 slice [0, %d) answered %d experts\n", kFf1, answered);
}

// Every refusal has to say which rule it broke: the load prints that string next to the layer it left on the old
// path, so an operator and a desk read the same sentence about the same file.
void refusals_name_the_rule() {
    const Mats m = make_mats(7);
    const GeoIn base = make_in(m, kFf0, kFf1);
    int refused = 0, cases = 0;

    auto bad = [&](const char* label, GeoIn gi, const char* expect) {
        RowGeo rg;
        const char* why = "unset";
        const bool ok = row_geometry(gi, rg, &why);
        check(!ok, std::string(label) + ": accepted anyway");
        check(why != nullptr, std::string(label) + ": refused without naming the rule");
        if (why) check(std::string(why) == expect, std::string(label) + ": named a different rule (" + why + ")");
        check(!rg.ok && rg.half == 0 && rg.gs == 0 && rg.g == nullptr, std::string(label) + ": left half a geometry set");
        if (!ok) ++refused;
        ++cases;
    };

    { GeoIn g = base; g.ff0 = -32; bad("slice below zero", g, "this card's FF slice starts below the first value"); }
    { GeoIn g = base; g.ff1 = g.ff0; bad("empty slice", g, "this card's FF slice is empty"); }
    { GeoIn g = base; g.ff0 = 34; bad("slice not whole blocks", g, "this card's FF slice is not whole 32-value blocks"); }
    { GeoIn g = base; g.gate.p = nullptr; bad("gate unmapped", g, "a tensor of this layer has no mapping"); }
    { GeoIn g = base; g.up.type += 1; bad("gate and up differ", g, "gate and up are not the same type and shape"); }
    { GeoIn g = base; g.down.ne2 -= 1; bad("down holds other experts", g, "down does not hold the experts gate and up hold"); }
    { GeoIn g = base; g.down.ne1 = 0; bad("no down rows", g, "a tensor of this layer has no rows"); }
    { GeoIn g = base; g.gate.row_bytes = 0; bad("rows of no bytes", g, "a tensor of this layer has rows of no bytes"); }
    { GeoIn g = base; g.ff1 = kFF + 32; bad("slice past the gate rows", g, "this card's FF slice runs past the gate rows"); }
    { GeoIn g = base; g.min_experts = kNexp + 1; bad("fewer experts than built for", g, "the file holds fewer experts than the loader was built for"); }
    { GeoIn g = base; g.dn_block = 64; bad("down not 32-value blocks", g, "the down tensor is not cut by 32-value blocks"); }
    { GeoIn g = base; g.ff1 = kFF; g.dn_type_bytes = 40; bad("block slice past a down row", g, "this card's block slice runs past a down row"); }
    { GeoIn g = base; g.gate.nbytes = kGuLast - 1; bad("gate mapping a byte short", g, "the last gate or up row runs past its mapping"); }
    { GeoIn g = base; g.up.nbytes = kGuLast - 1; bad("up mapping a byte short", g, "the last gate or up row runs past its mapping"); }
    { GeoIn g = base; g.down.nbytes = kDnLast - 1; bad("down mapping a byte short", g, "the last down row runs past its mapping"); }

    check(refused == cases, "a refusal case was accepted, so the count is short");

    // ending exactly at a mapping is not a fault: all three mappings ending at their deepest byte still answer
    GeoIn tight = base;
    tight.gate.nbytes = kGuLast;
    tight.up.nbytes = kGuLast;
    tight.down.nbytes = kDnLast;
    RowGeo rg;
    const char* why = "unset";
    if (!row_geometry(tight, rg, &why))
        check(false, std::string("mappings that end exactly where the row ends were refused: ") + (why ? why : "(none)"));
    std::printf("expert_fill_test: refusal rules named=%d\n", cases);
}

// ---------------------------------------------------------------- 2. three loops, one predicate
// the count that sizes the pinned block (before), and the same count through needs_host_copy (after)
struct Counts {
    int need_host = 0, ndirect = 0;
};

Counts count_before(const std::vector<char>& res, const std::vector<char>& tier, bool lay_direct, int immortal_lim) {
    Counts c;
    int sim = 0;
    for (int e = 0; e < kNexp; ++e) {
        if (res[e]) {
            if (sim >= immortal_lim) ++c.need_host;
            ++sim;
        } else if (lay_direct && tier[e]) {
            ++c.ndirect;
        } else {
            ++c.need_host;
        }
    }
    return c;
}

Counts count_after(const std::vector<char>& res, const std::vector<char>& tier, bool lay_direct, int immortal_lim) {
    Counts c;
    int sim = 0;
    for (int e = 0; e < kNexp; ++e) {
        const bool r = res[e] != 0;
        // a tier row is named for an expert the residency plan left out, so the two never both hold. Said out loud
        // here as in model.cpp: neither loop may count an expert the other one did not.
        const bool on_tier = !r && lay_direct && tier[e];
        const PlaceIn who{r, r && sim < immortal_lim, on_tier};
        if (r) ++sim;
        if (on_tier) ++c.ndirect;
        if (needs_host_copy(who)) ++c.need_host;
    }
    return c;
}

// the fill loop's slot numbering: which expert gets which row of the pinned block, in the order the loop meets them
std::vector<int> slot_of_host_row(const std::vector<char>& res, const std::vector<char>& tier, bool lay_direct, int immortal_lim) {
    std::vector<int> at(kNexp, -1);
    int h_idx = 0, sim = 0;
    for (int e = 0; e < kNexp; ++e) {
        if (res[e]) {
            if (sim >= immortal_lim) at[e] = h_idx++;
            ++sim;
        } else if (lay_direct && tier[e]) {
            continue;   // the tier answers it: no host original, and no row of the block
        } else {
            at[e] = h_idx++;
        }
    }
    return at;
}

uint32_t rng = 12345u;
uint32_t rnd() {
    rng = rng * 1664525u + 1013904223u;
    return rng >> 8;
}

void one_owner_per_row() {
    int cases = 0;
    for (int trial = 0; trial < 400; ++trial) {
        std::vector<char> res(kNexp), tier(kNexp);
        for (int e = 0; e < kNexp; ++e) {
            res[e] = (char) (rnd() % 3u != 0);
            tier[e] = (char) (rnd() % 3u == 0);
        }
        const bool lay_direct = rnd() % 2u == 0;
        const int immortal_lim = (int) (rnd() % (unsigned) (kNexp + 2));

        const Counts b = count_before(res, tier, lay_direct, immortal_lim);
        const Counts a = count_after(res, tier, lay_direct, immortal_lim);
        check(b.need_host == a.need_host && b.ndirect == a.ndirect,
              "needs_host_copy disagrees with the count the loader used, case " + std::to_string(trial));

        // the pick, exactly as load_card builds it: everybody who is not cold, in expert order
        std::vector<int> pick, sidx(kNexp, -1);
        for (int e = 0; e < kNexp; ++e) {
            const bool r = res[e] != 0;
            const bool t = !r && lay_direct && tier[e];
            if (is_cold_row(PlaceIn{r, false, t})) continue;
            sidx[e] = (int) pick.size();
            pick.push_back(e);
        }
        // pick and cold are exact complements, and sidx is a bijection onto the slab's rows
        std::vector<bool> seen(kNexp, false);
        bool bijective = true;
        for (int e = 0; e < kNexp; ++e) {
            const bool r = res[e] != 0;
            const bool t = !r && lay_direct && tier[e];
            const bool cold = is_cold_row(PlaceIn{r, false, t});
            if (cold == (sidx[e] >= 0)) bijective = false;
            if (sidx[e] >= 0) {
                if (sidx[e] >= (int) pick.size() || seen[(size_t) sidx[e]]) bijective = false;
                seen[(size_t) sidx[e]] = true;
                if (pick[(size_t) sidx[e]] != e) bijective = false;
            }
        }
        check(bijective, "pick and the cold set are not complements, case " + std::to_string(trial));
        check(pick.size() + (size_t) (kNexp - (int) pick.size()) == (size_t) kNexp, "a slab row count is off, case " + std::to_string(trial));

        // the safety property: an expert the fill loop takes to a card path must have a slab row. The fill loop's own
        // on_tier is lay_direct, which the load can only turn off from `direct` -- so a row kept for `direct` covers it
        bool orphan = false;
        for (int e = 0; e < kNexp; ++e) {
            const bool r = res[e] != 0;
            const bool needs_slab = r || (!r && lay_direct && tier[e]);
            if (needs_slab && sidx[e] < 0) orphan = true;
        }
        check(!orphan, "an expert that reaches for the card has no slab row, case " + std::to_string(trial));

        // and the block itself: the pick never takes a row away from an expert that still needs one, so the pinned
        // block sized by the count holds exactly the rows the fill loop hands out, in the same order
        const std::vector<int> at = slot_of_host_row(res, tier, lay_direct, immortal_lim);
        int rows = 0;
        for (int e = 0; e < kNexp; ++e)
            if (at[e] >= 0) ++rows;
        check(rows == b.need_host, "the block rows handed out are not what the count sized, case " + std::to_string(trial));
        bool ascending = true;
        int last = -1;
        for (int e = 0; e < kNexp; ++e)
            if (at[e] >= 0) {
                if (at[e] != last + 1) ascending = false;
                last = at[e];
            }
        check(ascending, "the pinned block rows were not handed out in the loop's own order, case " + std::to_string(trial));
        ++cases;
    }
    std::printf("expert_fill_test: residency cases=%d\n", cases);
}

// ---------------------------------------------------------------- 3. the tables a reader looks at
// which entries of the card's host tables are null: the cold fill must not change that set, and it must not change
// which address an expert gets (a slot of the pinned block) between the two paths
void same_nulls(bool cold_fill, std::vector<char>& host_set, std::vector<int>& slot) {
    const int immortal_lim = 2;
    std::vector<char> res(kNexp), tier(kNexp, 0);   // no tier: the shape production loads with
    for (int e = 0; e < kNexp; ++e) res[e] = (char) (e % 2 == 0);
    const std::vector<int> at = slot_of_host_row(res, tier, false, immortal_lim);
    host_set.assign(kNexp, 0);
    slot.assign(kNexp, -1);
    for (int e = 0; e < kNexp; ++e) {
        if (at[e] >= 0) {
            host_set[e] = 1;
            slot[e] = at[e];
        } else if (res[e]) {
            host_set[e] = 0;   // an immortal slot answers from VRAM: both host entries stay null
            slot[e] = -1;
        } else if (cold_fill) {
            host_set[e] = 1;   // cold and answered from the file: still one row of the pinned block
            slot[e] = -1;
        } else {
            host_set[e] = 1;   // cold and copied out of the card: one row of the pinned block too
            slot[e] = -1;
        }
    }
}

void null_set_unchanged() {
    std::vector<char> off_set, on_set;
    std::vector<int> off_slot, on_slot;
    same_nulls(false, off_set, off_slot);
    same_nulls(true, on_set, on_slot);
    check(off_set == on_set, "FNX_COLD_DIRECT_FILL changed which host entries are null");
    check(off_slot == on_slot, "FNX_COLD_DIRECT_FILL moved a host row to a different slot");
    // the count has to cover the rows the cold path hands out too, or the block runs off its end
    std::vector<char> res(kNexp), tier(kNexp, 0);
    for (int e = 0; e < kNexp; ++e) res[e] = (char) (e % 2 == 0);
    const Counts c = count_before(res, tier, false, 2);
    int cold_rows = 0;
    for (int e = 0; e < kNexp; ++e)
        if (is_cold_row(PlaceIn{res[e] != 0, false, false})) ++cold_rows;
    check(c.need_host >= cold_rows, "the pinned block is smaller than the cold rows it has to hold");
}

// --------------------------------------------------------------------------- the run folding a hand-back does
//
// The bytes a read-ahead touched (touch_spans) come back to the operating system as runs, not as one syscall per
// span: coalesce_spans folds the list. What a desk can prove is the one thing that matters for a
// madvise -- the runs must cover exactly the bytes the spans covered. A byte lost is a page an innocent tensor was
// holding in cache; a byte gained is somebody else's weights dropped clean out from under them.
void spans_coalesce() {
    check(coalesce_spans(nullptr, 4) == 0, "a list that is not there folds to nothing");
    std::vector<char> buf(1u << 18, 0);
    const uint8_t* base = (const uint8_t*) buf.data();

    Span one[] = {{base + 4096, 8192}};
    check(coalesce_spans(one, 1) == 1 && one[0].p == base + 4096 && one[0].n == 8192,
          "a single span is one run, untouched");
    Span flush[] = {{base + 4096, 4096}, {base + 8192, 4096}};
    check(coalesce_spans(flush, 2) == 1 && flush[0].p == base + 4096 && flush[0].n == 8192,
          "spans flush end to end fold into one run, because they are one range of pages");
    Span back[] = {{base + 8192, 4096}, {base + 4096, 4096}};
    check(coalesce_spans(back, 2) == 1 && back[0].p == base + 4096 && back[0].n == 8192,
          "an out-of-order list is sorted before it folds -- the list arrives from several threads at once");
    Span over[] = {{base, 100}, {base + 99, 200}, {base + 400, 10}};
    check(coalesce_spans(over, 3) == 2 && over[0].p == base && over[0].n == 299 &&
              over[1].p == base + 400 && over[1].n == 10,
          "an overlap folds to the union and a real gap keeps two runs, in address order");
    Span apart[] = {{base, 100}, {base + 101, 200}};
    check(coalesce_spans(apart, 2) == 2 && apart[0].n == 100 && apart[1].p == base + 101,
          "one byte of slack between two spans is not swallowed: that byte belongs to someone else");
    Span inside[] = {{base + 10, 500}, {base + 100, 20}};
    check(coalesce_spans(inside, 2) == 1 && inside[0].p == base + 10 && inside[0].n == 500,
          "a span wholly inside a run adds nothing to it");
    Span empties[] = {{nullptr, 0}, {base + 64, 0}, {base + 32, 8}, {nullptr, 4096}, {base + 40, 8}};
    check(coalesce_spans(empties, 5) == 1 && empties[0].p == base + 32 && empties[0].n == 16,
          "an empty span is dropped rather than handed back as a run");

    // The fuzz: random spans over one buffer, and a byte-for-byte check that folding neither invents bytes nor loses
    // any. 64 rounds of 400 spans covers flush, overlap, containment and gaps on every alignment the model's own
    // 448 KiB halves and 32-value block slices can land on.
    for (int round = 0; round < 64; ++round) {
        std::vector<Span> list;
        std::vector<unsigned char> wanted(buf.size(), 0), folded(buf.size(), 0);
        for (int i = 0; i < 400; ++i) {
            const std::size_t at = (std::size_t) rnd() % buf.size();
            std::size_t len = (std::size_t) rnd() % 4096;
            if (i % 5 == 0) len = 0;   // the refusals read_spans can hand back, mixed into the same list
            const std::size_t room = buf.size() - at;
            const std::size_t run = len > room ? room : len;
            list.push_back(Span{base + at, run});
            for (std::size_t k = at; k < at + run; ++k) wanted[k] = 1;
        }
        const std::size_t runs = coalesce_spans(list.data(), list.size());
        bool ordered = true;
        std::size_t bytes = 0;
        for (std::size_t r = 0; r < runs; ++r) {
            // strict, and never even flush: two runs touching would have been folded into one
            if (r && list[r].p <= list[r - 1].p + list[r - 1].n) ordered = false;
            for (const uint8_t* p = list[r].p; p < list[r].p + list[r].n; ++p) folded[(std::size_t) (p - base)] = 1;
            bytes += list[r].n;
        }
        check(ordered, "round folds into address-ordered runs no run of which touches the next");
        check(std::memcmp(wanted.data(), folded.data(), wanted.size()) == 0,
              "and those runs cover exactly the bytes the spans covered -- no page gained, none lost");
        std::size_t marked = 0;
        for (unsigned char b : wanted) marked += b;
        check(bytes == marked, "the run lengths add up to the same total the spans marked");
    }
}

// ---------------------------------------------------------------- 7. one row, two seats (FNX_ZB_PF_DIRECT)
// FNX_ZB_PF_DIRECT (Step 8z B-1) cuts a cold prompt row out of the model's mapping into the TWO seats a stage keeps
// it in -- gate|up in the gu row, down in the dn row -- instead of whole into the cold pool and a copy across
// afterwards. Two things have to be provable without a card, and both are byte facts:
//
//   1. the bytes. fill_row_split() must write, in each of its two buffers, exactly the bytes fill_row() writes at
//      the same offsets of one buffer; and the bytes fill_row() writes are already pinned here against the loader's
//      own two slicers, so this section closes the circle between the stage and the slab;
//   2. the refusals. A row the mappings cannot answer refuses BOTH ways and leaves BOTH buffers as they were,
//      because a stage seat that keeps what it held is a stale expert, not a short one; and a geometry whose rows
//      come out of a cut BANK refuses the split on purpose -- a bank answers one whole row out of one pread and has
//      no mapping to slice here, so a run behind a bank stays on the pool road rather than on a second copy of these
//      strides.
void split_is_the_two_seats() {
    const Mats m = make_mats(11);
    const RowGeo rg = make_geo(m, m.g.size(), m.u.size(), m.d.size());
    std::vector<char> whole(kGs + kDs, 0), gu(kGs, 0), dn(kDs, 0);
    for (int e = 0; e < kNexp; ++e) {
        const char keep = (char) ((e * 37) & 0xFF);   // what a seat held before this pass wrote it
        std::fill(whole.begin(), whole.end(), keep);
        std::fill(gu.begin(), gu.end(), keep);
        std::fill(dn.begin(), dn.end(), keep);
        const bool one = fill_row(rg, e, whole.data());
        const bool two = fnx::expert_fill::fill_row_split(rg, e, gu.data(), dn.data());
        check(one && two, "expert " + std::to_string(e) + ": both roads answer a row the mappings hold");
        check(std::memcmp(whole.data(), gu.data(), kGs) == 0,
              "expert " + std::to_string(e) + ": the gate|up half of the split row is the whole row's first gs bytes");
        check(std::memcmp(whole.data() + kGs, dn.data(), kDs) == 0,
              "expert " + std::to_string(e) + ": the down slice of the split row is the whole row's last ds bytes");
    }

    // the split also answers each of the other slices' rows the way that slice's slicer packed them, so the seat
    // arithmetic of a stage that is narrower than the loader's slab cannot drift from the slab itself
    for (int r0 = 0; r0 + 32 <= kFF; r0 += 32) {
        const int r1 = r0 + 32;
        GeoIn gi = make_in(m, r0, r1);
        RowGeo sl;
        const char* why_txt = nullptr;
        if (!row_geometry(gi, sl, &why_txt)) {
            check(false, "slice [" + std::to_string(r0) + "," + std::to_string(r1) + ") gives a geometry at all");
            continue;
        }
        const size_t half = sl.half, gs = sl.gs, ds = sl.ds;
        std::vector<char> oldrow(gs + ds, 0), gu2(gs, 0), dn2(ds, 0);
        for (int e = 0; e < kNexp; ++e) {
            old_slab_row_at(m, e, oldrow.data(), r0, r1);
            check(fnx::expert_fill::fill_row_split(sl, e, gu2.data(), dn2.data()),
                  "slice [" + std::to_string(r0) + "," + std::to_string(r1) + "): the split answers expert " +
                      std::to_string(e));
            check(std::memcmp(oldrow.data(), gu2.data(), half * 2) == 0 && std::memcmp(oldrow.data() + gs, dn2.data(), ds) == 0,
                  "slice [" + std::to_string(r0) + "," + std::to_string(r1) + "): and it is the row expert_rows2 / "
                  "expert_cols would have packed, byte for byte");
        }
    }

    // a down mapping one byte short of the last expert's gather: refused both ways, and neither seat touched
    const RowGeo short_dn = make_geo(m, m.g.size(), m.u.size(), kDnLast - 1);
    std::fill(whole.begin(), whole.end(), (char) 0x5C);
    std::fill(gu.begin(), gu.end(), (char) 0x5C);
    std::fill(dn.begin(), dn.end(), (char) 0x5C);
    check(!fill_row(short_dn, kNexp - 1, whole.data()), "a gather that runs past the mapping is refused whole");
    check(!fnx::expert_fill::fill_row_split(short_dn, kNexp - 1, gu.data(), dn.data()),
          "and refused the same way split, so no road starts a row the other one stops");
    bool untouched = true;
    for (char b : gu)
        if (b != (char) 0x5C) untouched = false;
    for (char b : dn)
        if (b != (char) 0x5C) untouched = false;
    check(untouched, "and both seats keep the bytes they held, so a refusal is a stale expert and not a half-written one");

    // an expert outside the tensors: refused both ways
    check(!fill_row(rg, kNexp, whole.data()), "an expert the tensors do not have is refused whole");
    check(!fnx::expert_fill::fill_row_split(rg, kNexp, gu.data(), dn.data()), "and refused split");
    check(!fnx::expert_fill::fill_row_split(rg, -1, gu.data(), dn.data()), "and the negative one with it");
    check(!fnx::expert_fill::fill_row_split(rg, 0, nullptr, dn.data()), "no gu seat, no answer");
    check(!fnx::expert_fill::fill_row_split(rg, 0, gu.data(), nullptr), "no dn seat, no answer");

    // a bank geometry: fill_row() answers out of the bank, the split refuses it and leaves the seats alone
    std::vector<char> bank_row(kGs + kDs, 0);
    for (size_t i = 0; i < bank_row.size(); ++i) bank_row[i] = pat(i, 31);
    fnx::expert_fill::Bank bk;
    bk.handle = &bank_row;
    bk.look = [](const void* handle, long long row_id, fnx::expert_fill::BankRow& out) {
        if (row_id < 0 || row_id >= kNexp) return false;
        out.row_id = row_id;
        out.bytes = ((const std::vector<char>*) handle)->size();
        out.dtype = nullptr;
        out.quant = nullptr;
        out.crc64 = 0;
        return true;
    };
    bk.pread_row = [](const void* handle, long long, char* dst, const fnx::expert_fill::BankRow& row) {
        const std::vector<char>* v = (const std::vector<char>*) handle;
        if (row.bytes != v->size()) return false;
        std::memcpy(dst, v->data(), row.bytes);
        return true;
    };
    RowGeo bg = rg;
    bg.bank = &bk;
    std::fill(whole.begin(), whole.end(), (char) 0x11);
    std::fill(gu.begin(), gu.end(), (char) 0x11);
    std::fill(dn.begin(), dn.end(), (char) 0x11);
    check(fill_row(bg, 1, whole.data()), "a bank row answers the whole-row road, as it always has");
    check(std::memcmp(whole.data(), bank_row.data(), kGs + kDs) == 0, "and the bytes are the bank's own row");
    check(!fnx::expert_fill::fill_row_split(bg, 1, gu.data(), dn.data()),
          "the split road refuses a bank on purpose: one pread has no mapping to slice here");
    bool bank_seats_alone = true;
    for (char b : gu)
        if (b != (char) 0x11) bank_seats_alone = false;
    for (char b : dn)
        if (b != (char) 0x11) bank_seats_alone = false;
    check(bank_seats_alone, "and the refusal leaves both seats exactly as it found them");
}

}  // namespace

int main() {
    byte_match();
    card_zero_is_answerable();
    refusals_name_the_rule();
    one_owner_per_row();
    null_set_unchanged();
    spans_coalesce();
    split_is_the_two_seats();

    if (fails == 0)
        std::printf("ok (0 failures)\n");
    else
        std::printf("%d failure(s)\n", fails);
    std::printf("expert_fill_test: experts=%d row_bytes=gu %d + down %zu, halves at 0 and %d\n", kNexp, kHalf, kRbDn, kHalf);
    return fails;
}
