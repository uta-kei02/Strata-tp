// FNX_ZERO_BOOT: a card comes up with every routed expert's seat there and none of its bytes, and the bytes come when
// the expert first fires.
//
// Off is the default, and off means off: any value but exactly "1" leaves every phase of the load on the path it has
// always taken - the same tensors uploaded, the same page-locked block sized, the same expert in each pool slot, and
// the same address in every row of the published tables. These rules live in one header because three sites have to
// agree about them and nothing else: the loader's seat initialization (model.cpp's expert_cache), the arena's first
// fill and its refills (engine.cu), and a slot's publish when it is lent (kernels.cu's k_arena_slots).
//
// An empty seat is a seat with no expert in it, and the number that says so is the one the plan already answers with:
// a slot's owner of -1. The plan's own victim scan (moe.cuh) scores any owner below zero at -1, colder than the lowest
// freq an expert can carry, so the plan reaches for the empty seats first and needs no rule of its own to do it. The
// seat's memory is zeroed at load, so a row read out of an empty seat is a row of zeros, which adds nothing to the
// sum the layer is building. Nothing is subtracted either: an expert that has not come back yet is answered zero by
// every path that looks at it, and saying so out loud (rather than quietly) is the other half of that rule.
//
// The published tables never hold a null. The decode GEMM reads ep_gu / ep_dn with no null test at all (moe_w.cuh:9),
// so "the body is not here yet" has to be a real address - the seat's own zeroed row - and not the absence of one.
// The host-side tables keep null as their answer for "no body yet", which is what every host-side reader already
// means by it: l2_banks.cu:427, l2_pf.cu:891 and the tier's own miss list at l2_banks.cu:1461-1462 all read a null
// pair as "this expert is not answerable out of RAM". One table says where the bytes are, the other says whether they
// exist at all, and neither of them has to be looked at twice to know which is which.
//
// CPU only: no CUDA, no file, nothing that cannot run in a desk test without a card in sight.

#include <cstdlib>
#include <algorithm>
#include <vector>
#ifndef SPLIT_ZERO_BOOT_HPP
#define SPLIT_ZERO_BOOT_HPP

namespace fnx {

namespace zero_boot_detail {
// the switch's own answer, as a function a desk can hand any string: only exactly "1" means on, and that is the same
// rule every other FNX_* switch in this engine keeps (unset, "0", "1x", "" and "true" all mean off)
inline bool env_says(const char* v) { return v != nullptr && v[0] == '1' && v[1] == '\0'; }
}  // namespace zero_boot_detail

// Read once for the life of the process. The loader asks this once per expert per layer on two threads at once, and a
// getenv() in that loop would move the very seconds the start-up ruler (load_trace.hpp) is there to measure.
inline bool zero_boot() {
    static const bool on = zero_boot_detail::env_says(std::getenv("FNX_ZERO_BOOT"));
    return on;
}

namespace seat {

// a slot with nobody in it, in the slot table's own numbering
inline constexpr int EMPTY = -1;

// what one slot's owner says at load: the expert it holds, or an empty seat when the body is coming later
inline int owner_of(bool zb, int expert_id) { return zb ? EMPTY : expert_id; }

// is there an expert in this seat? every site that indexes an expert table by a slot's owner has to ask this first:
// an empty seat is not expert number -1, and reading a table at -1 is a heap fault, not a wrong number
inline bool has_owner(int owner) { return owner >= 0; }

// Which pool slot an expert's answer comes out of while its bytes are still in the file. An expert the residency plan
// gave a seat to answers out of that seat - the row its bytes land in when they arrive - and one with no seat of its
// own shares the pool's rows round robin, because it is absent either way and needs no row of its own to be answered
// safely. Both passes that publish these addresses (model.cpp's table pass and the arena's own fill) call this, so
// neither of them can hand the GEMM a different row for the same expert. pool_first_slot is the pool's own first
// global slot number, n_rows the number of slots in the pool, and expert the expert's number within its layer.
inline int row_of(int seat, int pool_first_slot, int n_rows, int expert) {
    if (seat >= 0) return seat;
    return pool_first_slot + (int) ((unsigned int) expert % (unsigned int) (n_rows > 0 ? n_rows : 1));
}

// the plan's victim scan (moe.cuh, the coldest seat in the pool). An empty seat is colder than any expert's score,
// which is exactly why a zero boot needs no eviction rule of its own: the seats it left empty are the first ones the
// existing plan fills. A desk test walks this over a pool of mixed seats and watches the order it comes out in.
inline int victim_score(int owner, int owner_freq) { return owner < 0 ? -1 : owner_freq; }

// Where an expert's two matrices get published. gate|up and down are always written as one pair by whoever owns them
// (model.cpp:1220-1221, model.cpp:1262-1263, l2_banks.cu:1576-1580), so a pair is either two addresses or two nulls.
// never_null says whether a null pair may go into a published table: off (the load as it has always been) writes
// whatever it was handed, null included; on leaves the entry where it already answered and writes only a real pair.
// Returns whether the entry was written, so a caller that wants to leave the seat empty can count what it left out.
inline bool publish_pair(bool never_null, const char* gu, const char* dn, const char*& out_gu, const char*& out_dn) {
    if (never_null && (gu == nullptr || dn == nullptr)) return false;
    out_gu = gu;
    out_dn = dn;
    return true;
}

// The idle refill (Engine::zero_hydrate): the seats the start-up left empty get filled when the engine has nothing
// else to do, in the order the residency profile says is hottest, so a run converges on its normal steady state
// instead of paying a cold miss for every expert it has not reached yet. Two rules say when a tick may run at all:
// it is at a quiet boundary (nothing queued, nothing decoding), and it seats a capped handful rather than the whole
// tier. Off answers false, which is how a run without FNX_ZERO_BOOT keeps exactly the loop it always had.
inline bool may_hydrate(bool quiet, int max_rows) { return quiet && max_rows > 0; }

// The seats of one card's window that nobody owns, in slot order, at most max_rows of them. The owner array is the
// pool's own, read back from the card: an entry below zero is one of the empty seats, and those are the only seats a
// refill may take -- a seat with an expert in it already has its bytes, and stealing it would evict a hot row.
inline std::vector<int> free_seats(const int* owner, int n_slots, int max_rows) {
    std::vector<int> out;
    if (!owner || max_rows <= 0) return out;
    for (int s = 0; s < n_slots && (int) out.size() < max_rows; ++s)
        if (!has_owner(owner[(size_t) s])) out.push_back(s);
    return out;
}

// Order a pool's unseated experts hottest first. `score[i]` is what the residency profile gave expert i -- the same
// per-byte heat the arena's own plan ranks by, and the order expert-routes.bin was read in -- so the refill fills
// empty seats in that order and a cold expert never takes a seat a hot one is still waiting for. Stable, so two
// experts the profile rates the same keep the order the scan found them in and the tick is reproducible.
inline void order_hot_first(std::vector<int>& items, const double* score) {
    if (!score) return;
    std::stable_sort(items.begin(), items.end(), [&](int a, int z) { return score[(size_t) a] > score[(size_t) z]; });
}

}  // namespace seat
}  // namespace fnx

#endif  // SPLIT_ZERO_BOOT_HPP
