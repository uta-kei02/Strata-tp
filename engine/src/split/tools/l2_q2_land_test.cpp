// The row ledger and the parked-row door of the 2Q policy (src/l2_q2_core.hpp), on the CPU alone:
//   1. hand_back_land() still adopts bytes the ledger has never seen, and sizes the spare to what they really hold;
//   2. bytes the bank lease holds for a parked row are NOT adopted: the lease releases them itself, so a ledger row
//      over them would lend memory it does not own - and the next demote hands the same address out again, which is
//      how a committed trade ended up unable to name the row it handed back ("2q: off" for the rest of the run);
//   3. that door is narrow: a row this ledger owns is spare exactly once, and lease_holds_scratch never excuses a
//      second hand-over of it;
//   4. select() will not name an expert the lease answers from RAM (the lease refills it into a free seat instead),
//      takes it the moment it stops being parked, and changes nothing with no bitmap or a bitmap nobody set;
//   5. the walk the 8002 run lost: demote parks rows, promote in "empty" mode leaves the seats mapped, the tier
//      fills those seats first and keeps trading once they are gone - 2q never falls off and residency comes back.
// Exit 0 when all pass; each failure printed.
#include <algorithm>
#include <atomic>
#include <cstdio>
#include <string>
#include <vector>

#include "../src/l2_q2_core.hpp"

static int fails = 0;
static void check(bool ok, const std::string& m) {
    if (!ok) {
        std::printf("FAIL: %s\n", m.c_str());
        ++fails;
    }
}

namespace {

// The ledger's row, as l2_offload.cu holds it: the host's name, the card's name, and what the bytes really are.
struct Land {
    char* raw = nullptr;
    char* cdev = nullptr;
    size_t cap = 0;
    int cls = -1;
};

// One card's worth of the pool arm() builds. Every row starts on the free list, exactly as arm() leaves it; a test
// that needs one borrowed says so by taking it.
struct Ledger {
    std::vector<std::vector<Land>> land;
    std::vector<std::vector<int>> free_land;
    std::vector<std::vector<unsigned char>> land_used;
    std::vector<std::vector<size_t>> shapes;
};

Ledger make_ledger(int rows, size_t cap, size_t shape) {
    Ledger g;
    g.land.resize(1);
    g.free_land.resize(1);
    g.land_used.resize(1);
    g.shapes.resize(1);
    g.shapes[0] = {shape};
    for (int i = 0; i < rows; ++i) {
        Land one;
        one.raw = (char*) (0x10000 + (size_t) (i + 1) * 0x4000);
        one.cdev = (char*) (0x900000 + (size_t) (i + 1) * 0x4000);
        one.cap = cap;
        one.cls = -1;
        g.land[0].push_back(one);
        g.land_used[0].push_back(0);
        g.free_land[0].push_back(i);
    }
    return g;
}

bool on_free_list(const Ledger& g, int i) {
    for (int f : g.free_land[0])
        if (f == i) return true;
    return false;
}

// A row somebody is reading: pick() borrows one to carry a victim down and it leaves the free list until the
// trade hands it back, so a test that stages a trade has to borrow the staged row first.
void borrow(Ledger& g, int i) {
    g.land_used[0][(size_t) i] = 1;
    for (size_t q = 0; q < g.free_land[0].size(); ++q)
        if (g.free_land[0][q] == i) {
            g.free_land[0][q] = g.free_land[0].back();
            g.free_land[0].pop_back();
            break;
        }
}

// The stage frames, so take_frame / give_frame get walked too: a hand-over only happens with a frame in hand.
struct Frames {
    std::vector<int> fr;
    std::vector<unsigned char> fr_used;
    std::vector<int> free_fr;
};

Frames make_frames(int n) {
    Frames f;
    for (int i = 0; i < n; ++i) {
        f.fr.push_back(i);
        f.fr_used.push_back(0);
        f.free_fr.push_back(i);
    }
    return f;
}

// Is this frame home? The question a hand-over has to answer exactly once, and the one a stale list entry gets
// wrong: a frame that goes back while a trade is still writing into it is a frame two trades will use at once.
bool frame_free(const Frames& f, int i) {
    return std::find(f.free_fr.begin(), f.free_fr.end(), i) != f.free_fr.end();
}

// The CUDA side's pend entry (l2_offload.cu:414), as far as prefill_begin() reads it: the newcomer's name and the
// frame that trade borrowed. drop_let_go() is the walk those lines run, so these two fields are all the host
// check needs to drive the same rule the cards run.
struct Live {
    int ni = 0;
    int frame = -1;
};

}   // namespace

int main() {
    using namespace fnx::l2::q2;

    // ---- 1. bytes the ledger has never seen are still adopted, cut to what they really hold
    {
        Ledger g = make_ledger(4, 4096, 2048);
        borrow(g, 1);   // the staged row: it carries the victim down, so it is borrowed before the commit
        const size_t before = g.land[0].size();
        char* fresh = (char*) 0x800000;
        char* fresh_dev = (char*) 0x810000;
        check(hand_back_land(g, 0, 1, fresh, fresh_dev, 2048, 3, false), "unknown bytes with no lease: adopted");
        check(g.land[0].size() == before + 1, "the adoption adds exactly one row");
        const int own = land_owner(g, 0, fresh);
        check(own >= 0 && own != 1, "and the ledger can name it afterwards");
        check(own >= 0 && g.land[0][(size_t) own].cap == 2048 && g.land[0][(size_t) own].cls == 3,
              "the spare claims only the bytes this trade really holds");
        check(on_free_list(g, own), "and it goes straight back on the free list");
        check(!on_free_list(g, 1), "the staged row does not: it is the victim's home now");
    }

    // ---- 2. the same unknown bytes, but the lease holds them for a parked row
    {
        Ledger g = make_ledger(4, 4096, 2048);
        borrow(g, 1);   // staged, as above
        const size_t before = g.land[0].size();
        const size_t free_before = g.free_land[0].size();
        char* scratch = (char*) 0x700000;
        char* scratch_dev = (char*) 0x710000;
        check(hand_back_land(g, 0, 1, scratch, scratch_dev, 2048, 3, true), "lease scratch: the hand-over succeeds");
        check(g.land[0].size() == before, "lease scratch: no row is added to the ledger");
        check(g.free_land[0].size() == free_before, "lease scratch: no spare row is invented");
        check(land_owner(g, 0, scratch) == -1, "lease scratch: the address stays unnamed, so the lease may release it");
        // the same parked expert on later boundaries: still unknown, and still never fatal
        for (int round = 0; round < 3; ++round)
            check(hand_back_land(g, 0, 1, scratch, scratch_dev, 2048, 3, true), "lease scratch: never 'could not name'");
        check(g.land[0].size() == before && land_owner(g, 0, scratch) == -1, "lease scratch: the pool never moves");
        // and a row of this ledger keeps working next to it
        borrow(g, 2);   // staged
        const size_t free_now = g.free_land[0].size();
        check(hand_back_land(g, 0, 2, (char*) 0x800000, (char*) 0x810000, 2048, 3, false), "a real vacated row is adopted");
        check(g.land[0].size() == before + 1 && g.free_land[0].size() == free_now + 1,
              "and joins the free list once");
    }

    // ---- 3. the door is narrow: what this ledger owns is spare exactly once, lease flag or not
    {
        Ledger g = make_ledger(3, 4096, 2048);
        borrow(g, 0);   // borrowed: somebody is reading these bytes
        check(hand_back_land(g, 0, 2, g.land[0][0].raw, g.land[0][0].cdev, 2048, 3, false), "a borrowed row goes back");
        check(g.land_used[0][0] == 0 && on_free_list(g, 0), "and lands on the free list");
        check(!hand_back_land(g, 0, 2, g.land[0][0].raw, g.land[0][0].cdev, 2048, 3, false),
              "a second hand-over of one row fails");
        Ledger h = make_ledger(3, 4096, 2048);
        borrow(h, 0);
        check(hand_back_land(h, 0, 2, h.land[0][0].raw, h.land[0][0].cdev, 2048, 3, false), "known borrowed row, no lease");
        check(!hand_back_land(h, 0, 1, h.land[0][0].raw, h.land[0][0].cdev, 2048, 3, true),
              "lease scratch never excuses a double hand-over of a row this ledger owns");
        Ledger f = make_ledger(3, 4096, 2048);
        check(!hand_back_land(f, 0, 1, f.land[0][1].raw, f.land[0][1].cdev, 2048, 3, true),
              "a staged row never hands itself back");
    }

    // ---- 4. frames: one frame, one borrower
    {
        Frames fr = make_frames(2);
        const int a = take_frame(fr);
        const int b = take_frame(fr);
        check(a >= 0 && b >= 0 && a != b, "two frames, two borrowers");
        check(take_frame(fr) == -1, "a third asks for a frame nobody has");
        give_frame(fr, a);
        give_frame(fr, a);
        check(fr.free_fr.size() == 1, "one frame never goes back twice");
    }

    // ---- 5. select(): an expert parked in RAM is not a newcomer, and a free one is
    {
        const size_t nidx = 8;
        Conf conf;
        conf.k = 4;
        conf.hys = 1.0;
        conf.min_heat = 1.0;
        conf.decay = 0.999;
        conf.min_obs = 2;
        conf.delay = 1;
        const std::vector<int> cls(nidx, 0);
        const std::vector<unsigned char> l1(nidx, 0);

        // 0..3 hold arena seats; 4 and 5 fell twice each (2Q cleared them to promote), 4 the hotter of the two
        auto place = []() {
            std::vector<long long> at(nidx, -1);
            for (size_t i = 0; i < 4; ++i) at[i] = (long long) (100 + i);
            return at;
        };
        auto warm = [&](Core& core) {
            const std::vector<long long> at = place();
            for (int round = 1; round <= 2; ++round) {
                core.note_entry(round, 4, at.data(), l1.data());
                core.note_entry(round, 5, at.data(), l1.data());
                core.end_window();
            }
            core.note_entry(3, 4, at.data(), l1.data());
            core.end_window();
            return at;
        };
        auto sane_victim = [&](const Pair& p) { return p.vi >= 0 && p.vi < 4; };
        auto same_trades = [](const std::vector<Pair>& a, const std::vector<Pair>& b) {
            if (a.size() != b.size()) return false;
            for (size_t q = 0; q < a.size(); ++q)
                if (a[q].ni != b[q].ni || a[q].vi != b[q].vi) return false;
            return true;
        };

        Core plain(nidx, conf);
        std::vector<long long> at = warm(plain);
        std::vector<Pair> pick;
        plain.select(4, at.data(), cls.data(), l1.data(), 2, nullptr, 0, pick);
        const std::vector<Pair> plain_pick = pick;
        // room is 2 and both 4 and 5 fell twice, so the tier names both: hottest first, each onto its own coldest seat
        check(plain_pick.size() == 2 && plain_pick[0].ni == 4 && plain_pick[1].ni == 5 &&
              sane_victim(plain_pick[0]) && sane_victim(plain_pick[1]),
              "with no bitmap the hottest newcomer is named first");

        Core parked_core(nidx, conf);
        at = warm(parked_core);
        std::atomic<unsigned long long> bits[1]{};
        bits[0].store((1ULL << 4) | (1ULL << 5), std::memory_order_release);
        pick.clear();
        parked_core.select(4, at.data(), cls.data(), l1.data(), 2, nullptr, 0, pick, bits, 1);
        check(pick.empty(), "an expert the lease answers from RAM is not traded in");
        check(parked_core.candidates() == 0, "and it leaves the observation list while it is parked");

        // 4 stays parked, 5 stops being parked and falls again: 5 is the newcomer now
        bits[0].store(1ULL << 4, std::memory_order_release);
        parked_core.note_entry(5, 5, at.data(), l1.data());
        parked_core.end_window();
        pick.clear();
        parked_core.select(6, at.data(), cls.data(), l1.data(), 2, nullptr, 0, pick, bits, 1);
        check(pick.size() == 1 && pick[0].ni == 5 && sane_victim(pick[0]), "the moment it is not parked it is a newcomer again");

        Core nobody(nidx, conf);
        at = warm(nobody);
        std::atomic<unsigned long long> clear_bits[1]{};
        pick.clear();
        nobody.select(4, at.data(), cls.data(), l1.data(), 2, nullptr, 0, pick, clear_bits, 1);
        check(same_trades(pick, plain_pick), "a bitmap nobody set changes nothing");

        // the victim hunt needs no such test: only at[i] >= 0 makes a seat, and a parked bit on one changes nothing
        Core resident_bit(nidx, conf);
        at = warm(resident_bit);
        std::atomic<unsigned long long> vbit[1]{};
        vbit[0].store(1ULL << 0, std::memory_order_release);
        pick.clear();
        resident_bit.select(4, at.data(), cls.data(), l1.data(), 2, nullptr, 0, pick, vbit, 1);
        check(same_trades(pick, plain_pick), "a parked bit on a seat holder does not stop the swap");
    }

    // ---- 6. the walk the 8002 run lost: demote -> promote(empty) -> fill the seats -> trade on.
    //      The order and the rules are boundary()'s: the seats a hand-back left go first, an expert the lease
    //      answers from RAM is never a newcomer, and a vacated row is handed back exactly as the ledger expects.
    //      "2q: off" is what the card reported, so this fails the moment a hand-over cannot be named.
    {
        constexpr int nidx = 32;
        constexpr int seats = 12;          // arena seats this tier held when the demote came
        constexpr int parked_rows = 8;     // what the demote parked, and what promote(mode="empty") left unmoved
        constexpr int first_free = seats + parked_rows;   // 20..31: answered from the file, so valid newcomers
        Conf conf;
        conf.k = 4;
        conf.hys = 1.0;
        conf.min_heat = 1.0;
        conf.decay = 0.999;
        conf.min_obs = 2;
        conf.delay = 1;

        Ledger ledger = make_ledger(24, 4096, 2048);
        Frames frames = make_frames(conf.k);
        Core core((size_t) nidx, conf);

        std::vector<long long> at((size_t) nidx, -1);
        for (int i = 0; i < seats; ++i) at[(size_t) i] = (long long) (1000 + i);
        std::vector<int> cls((size_t) nidx, 0);
        std::vector<unsigned char> l1((size_t) nidx, 0);
        std::atomic<unsigned long long> bits[1]{};
        std::vector<int> parked_ids;
        for (int i = seats; i < first_free; ++i) {
            bits[0].store(bits[0].load() | (1ULL << (unsigned) i), std::memory_order_release);
            parked_ids.push_back(i);
        }
        long long seats_free = parked_rows;   // mapped arena nobody claimed: the free_slots the API counts
        auto scratch = [](int i) { return (char*) (0x500000 + (size_t) i * 0x4000); };   // the lease's held block
        auto from_file = [](int i) { return (char*) (0x400000 + (size_t) i * 0x4000); };  // the file's own bytes

        // every parked row was hot enough that the demote cost the run something
        for (int i : parked_ids)
            for (int round = 1; round <= 3; ++round) core.note_entry(round, (size_t) i, at.data(), l1.data());
        core.end_window();

        // who owns each entry's host bytes: -1 means the file itself (never seen by the ledger), >= 0 a borrowed row
        std::vector<int> host_row((size_t) nidx, -1);

        struct Staged {
            Pair p;
            int frame = -1;
            int land_row = -1;
        };
        std::vector<Staged> staging;
        std::vector<int> recent;   // the victims of the last commits: they fell, so they are what 2Q wants back

        bool off = false;
        long long rounds = 0, fills_done = 0, suppressed = 0, committed = 0, first_trade = -1, freed_rows = 0;
        for (int round = 1; round <= 400; ++round) {
            ++rounds;
            // (a) the empty seats first: one bounded fill per boundary, the hottest row still parked
            long long filled = 0;
            if (seats_free > 0 && !parked_ids.empty()) {
                const int i = parked_ids.front();
                parked_ids.erase(parked_ids.begin());
                at[(size_t) i] = (long long) (2000 + i);
                bits[0].store(bits[0].load() & ~(1ULL << (unsigned) i), std::memory_order_release);
                --seats_free;
                filled = 1;
                ++fills_done;
            }

            // (b) what the cards finished writing: the hand-over, where the run used to fall off
            if (!staging.empty()) {
                std::vector<Staged> left;
                for (const Staged& s : staging) {
                    if (s.p.apply > round) {
                        left.push_back(s);
                        continue;
                    }
                    const int ni = s.p.ni, vi = s.p.vi;
                    char* vacated = nullptr;
                    char* vacated_dev = nullptr;
                    bool holds = false;
                    if (bits[0].load() & (1ULL << (unsigned) ni)) {
                        vacated = scratch(ni);   // the lease's held block: it releases it, this ledger must not name it
                        vacated_dev = (char*) (0x600000 + (size_t) ni * 0x4000);
                        holds = true;
                    } else if (host_row[(size_t) ni] >= 0) {
                        vacated = ledger.land[0][(size_t) host_row[(size_t) ni]].raw;
                        vacated_dev = ledger.land[0][(size_t) host_row[(size_t) ni]].cdev;
                    } else {
                        vacated = from_file(ni);
                        vacated_dev = (char*) (0x480000 + (size_t) ni * 0x4000);
                    }
                    if (!vacated) {
                        off = true;   // nothing names the newcomer's bytes: the trade was not describable
                        break;
                    }
                    const size_t pool_before = ledger.land[0].size();
                    const size_t free_before = ledger.free_land[0].size();
                    if (!hand_back_land(ledger, 0, s.land_row, vacated, vacated_dev, 2048, s.p.cls, holds)) {
                        off = true;
                        break;
                    }
                    if (holds && ledger.land[0].size() != pool_before) {
                        off = true;   // the lease's scratch got adopted after all: the fault this fix closes
                        break;
                    }
                    if (!holds && ledger.free_land[0].size() > free_before) ++freed_rows;
                    // the tables swap: the newcomer takes the seat, the staged row becomes the victim's home
                    const long long row = at[(size_t) vi];
                    at[(size_t) vi] = -1;
                    at[(size_t) ni] = row;
                    host_row[(size_t) vi] = s.land_row;
                    host_row[(size_t) ni] = -1;
                    give_frame(frames, s.frame);
                    core.promote(s.p, round);
                    recent.push_back(vi);
                    if (recent.size() > 2) recent.erase(recent.begin());
                    ++committed;
                    if (first_trade < 0) first_trade = round;
                }
                staging.swap(left);
            }
            if (off) break;

            // (c) the swap, held back only while this boundary filled a seat and more are still waiting
            if (!frames.free_fr.empty() && !(filled > 0 && seats_free > 0)) {
                std::vector<Pair> now;
                core.select(round, at.data(), cls.data(), l1.data(), (int) frames.free_fr.size(), nullptr, 0, now, bits,
                            1);
                for (Pair& p : now) {
                    if (bits[0].load() & (1ULL << (unsigned) p.ni)) {
                        off = true;   // select() named a parked expert: the door is open again
                        break;
                    }
                    Staged s;
                    s.p = p;
                    s.frame = take_frame(frames);
                    s.land_row = take_land(ledger, 0, p.cls, 2048);
                    if (s.frame < 0 || s.land_row < 0) {
                        if (s.frame >= 0) give_frame(frames, s.frame);
                        core.abandon(p);   // no scratch this round: the trade waits, the policy stays on
                        continue;
                    }
                    staging.push_back(s);
                }
            } else if (!frames.free_fr.empty()) {
                ++suppressed;
            }
            if (off) break;

            // the next window: whoever fell wants its seat back, and one file-resident expert is wanted per round
            for (int vi : recent) core.note_entry(round + 1, (size_t) vi, at.data(), l1.data());
            core.note_entry(round + 1, (size_t) (first_free + (round % (nidx - first_free))), at.data(), l1.data());
            core.end_window();
            if (parked_ids.empty() && seats_free == 0 && committed >= 3) break;
        }

        int resident = 0;
        for (size_t i = 0; i < at.size(); ++i)
            if (at[i] >= 0) ++resident;
        check(!off, "the tier never fell off after a promote in empty mode");
        check(fills_done == parked_rows, "every parked row was filled back in on demand");
        check(seats_free == 0, "the free seats went down to zero rather than stranding mapped VRAM");
        check(resident == seats + parked_rows, "residency came back up to every seat this tier owns");
        check(suppressed > 0, "the swap was held back while the seats were still waiting - empty seats first");
        check(committed >= 3, "the swap ran again once the seats were gone");
        check(first_trade > parked_rows, "and only after the last seat had been filled");
        check(freed_rows > 0, "a vacated row of this ledger still went back to the free list");
        std::printf("l2_q2_land_test: walk rounds=%lld fills=%lld suppressed=%lld committed=%lld first_trade=%lld "
                    "freed_rows=%lld resident=%d seats_free=%lld pool=%zu\n",
                    rounds, fills_done, suppressed, committed, first_trade, freed_rows, resident, seats_free,
                    ledger.land[0].size());
    }

    // ---- 6. best-fit compares the row it is holding, not the row its list position happens to be written in
    {
        // arm() sizes every row for the largest layer on the card, while the rows a committed trade hands back are
        // sized for the shape that just committed: a run leaves the free list holding several sizes, in whatever
        // order they came back. A pick for a small shape must spend the row that fits it tightest. Comparing the
        // candidate against v[best] - the pick's position in the free list, used as a row number - let the pick
        // walk past the row that fit and take the arm()-sized one, whose surplus then went out with the commit's
        // cut. The bigger shape class was left with free rows too small to fit and called every pick a failure:
        // that is the shape of the no_land count of 22,307 in 3,000 rounds, reported with the pool still holding
        // plenty of bytes (l2_q2_core.hpp, the take_land header).
        Ledger g = make_ledger(3, 4096, 1024);
        g.shapes[0] = {1024, 2048, 4096};     // three shapes this card is asked for
        g.land[0][0].cap = 1024;              // a row a small trade handed back
        g.land[0][1].cap = 4096;              // a full arm() row, still untouched
        g.land[0][2].cap = 2048;              // and one from a middling shape
        g.free_land[0] = {1, 2, 0};           // the order a run leaves them: mixed sizes, newest first

        const int small_pick = take_land(g, 0, -1, 1024);
        check(small_pick == 0, "the 1024 pick spends the 1024 row, not the arm()-sized one");
        check(small_pick >= 0 && g.land[0][(size_t) small_pick].cap == 1024,
              "and takes that row whole: no cut, so no bytes leave the ledger with it");
        const int big_pick = take_land(g, 0, -1, 4096);
        check(big_pick == 1, "the 4096 row is still on the ledger for the layer that needs 4096");
        size_t free_bytes = 0;
        for (size_t q = 0; q < g.free_land[0].size(); ++q) {
            const int i = g.free_land[0][q];
            if (i >= 0 && (size_t) i < g.land[0].size() && !g.land_used[0][(size_t) i])
                free_bytes += g.land[0][(size_t) i].cap;
        }
        check(free_bytes == 2048, "the free list still accounts for every byte the pool was given");
    }

    // ---- 7. the prefill hand-back releases every let-go pair once, and the survivors become the list
    {
        // A prefill re-plans the arena, so everything still crossing is dropped: clear_pending() reports the pairs
        // the core released and prefill_begin() hands their frames and rows back through drop_let_go
        // (l2_offload.cu:2216-2229). Two of the three entries share one newcomer name, which is exactly the case a
        // first-match walk got wrong, and the list must come out holding only the trade that never went out.
        Frames frames = make_frames(4);
        std::vector<Live> pend;
        pend.push_back(Live{0, take_frame(frames)});
        pend.push_back(Live{1, take_frame(frames)});
        pend.push_back(Live{0, take_frame(frames)});
        const int f0 = pend[0].frame, f2 = pend[2].frame;
        const int kept_frame = pend[1].frame;
        check(frames.free_fr.size() == 1, "three frames are out on trades, one is still free");

        std::vector<Pair> freed(2);       // the core let both of the trades named 0 go
        freed[0].ni = 0;
        freed[1].ni = 0;
        int releases = 0;
        drop_let_go(pend, freed, [&](const Live& pe) { give_frame(frames, pe.frame); ++releases; });
        check(releases == 2, "both entries that shared the name were handed back, not just the first of them");
        check(pend.size() == 1 && pend[0].ni == 1 && pend[0].frame == kept_frame,
              "and the list now holds only the pair that is still crossing");
        check(frames.free_fr.size() == 3, "the two released frames are back on the free list");
        check(frame_free(frames, f0) && frame_free(frames, f2) && !frame_free(frames, kept_frame),
              "the frame the survivor holds stays out, so the next trade cannot be handed it as well");

        // What a released entry left on the list cost, stated once so the mechanism is on the record: the frame it
        // freed goes straight into the next trade, and handing the stale entry back then puts that same frame on
        // the free list while the new trade is still writing into it - two trades over one stage frame.
        const int reused = take_frame(frames);
        check(reused == f0 || reused == f2, "a released frame is the first one the next trade takes");
        give_frame(frames, reused);
        check(frame_free(frames, reused), "a second hand-back of a stale entry frees it out from under that trade");
    }

    if (fails == 0)
        std::printf("ok (0 failures)\n");
    else
        std::printf("%d failure(s)\n", fails);
    return fails;
}
