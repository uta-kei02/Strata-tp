// The conversation cache's arithmetic, answered before a byte of host memory is asked for.
//
// A parked conversation is a whole sequence state. At 256k context it is a few GiB -- the running server's own park
// lines price one at 370.5 MiB for 7,856 tokens (out/logs/bench_8002.log:48727), and the state's cost grows with the
// rows in it -- so copying one costs real seconds, and the budget that bounds the cache is small next to it
// (--conversation-cache-mib 4096 on prod 8010).
//
// Until now park() asked for that memory first and only then let evict() hand room back: park_live_() saved the state
// and pushed it (session.cpp:377-383) while evict(0) ran afterwards (session.cpp:395). Two things followed. The held
// total climbed to old + new before anything left, so a 4,096 MiB budget was seen at 7.8 GiB and the kernel swapped
// the difference out (VmSwap 8.0 GiB on the running server, and a request that waited 10,984 ms to be enqueued). And
// the fresh arrival carried the read's own timestamp (session.cpp:382: c.used = live_.used), which is older than
// anything another client touched since, so the evict that followed picked the conversation that had just been
// copied -- a 4.2 GiB snapshot, ~0.8 s of host copy, thrown away one log line later. A conversation whose own size
// exceeded the budget went through the same motion every time.
//
// So the two questions the cache asks get answered here, in plain arithmetic, where a desk test can enumerate them:
//   1. decide() - can this conversation ever live in the cache? If its own size is over the budget the answer is no,
//      and nothing gets allocated: no aligned_alloc, no device-to-host copy, no eviction of a neighbour that was
//      doing fine.
//   2. pick_room() - which parked conversation has to leave for the park to fit? The least recently used, exactly the
//      one the evict that has always run would choose (session.cpp:419-433, the same strict-less walk and the same
//      tie on the earlier slot). The only thing that moves is the when: before the copy, so the held total never
//      climbs past the budget on its way through a park.
//
// Nothing else lives here: no engine, no card, no allocation, no thread, no printing. Session keeps the words and the
// containers; this keeps the numbers, which is how "peak held stays inside the budget" gets proven without borrowing
// a running engine.
#pragma once

#include <cstddef>
#include <cstdint>   // SIZE_MAX: the answer pick_room() gives when the cache already has room
#include <vector>

namespace fnx {
namespace convcache {

// What one parked conversation would cost, in two numbers, because they answer different questions.
struct Ask {
    size_t whole = 0;   // everything the parked conversation carries: its state plus the checkpoints it takes along
    size_t added = 0;   // the bytes that are genuinely new: the state itself. The checkpoints it inherits are already
                        // held by the lane that made them (park shares the shared_ptr, it does not copy the state), so
                        // a park adds its state and nothing else.
    size_t budget = 0;  // the cache's ceiling in bytes (--conversation-cache-mib; 0: the cache is off)
};

enum class Way {
    park,         // it fits: hand room back if that is what it takes, then copy
    no_cache,     // the budget is 0: nothing is ever parked
    over_budget,  // the conversation alone is bigger than the whole cache
};

// A conversation that cannot fit the budget on its own is not worth a byte of allocation: the copy would finish, the
// evict that enforces the budget would drop it again, and the neighbours that were parked would have been dropped for
// nothing. Answer it before allocating, not after.
inline Way decide(const Ask& a) {
    if (a.budget == 0) return Way::no_cache;
    if (a.whole > a.budget) return Way::over_budget;
    return Way::park;
}

// One parked conversation as the room check sees it: where it sits in the cache, what it costs, and when it was last
// reached for. The cache owns the container; a caller hands a copy of these three numbers, so the check cannot write
// into a parked conversation and the test can build a cache out of nothing.
struct Slot {
    size_t at = 0;
    size_t bytes = 0;
    long used = 0;
};

// The parked conversation to hand back before the park, its place in the caller's container, or SIZE_MAX when the
// cache already has room for `added` more bytes and `joining` more conversations.
//
// Least recently used, and deliberately so: the evict that has always run picks that one too (session.cpp:421-423),
// so moving the choice earlier changes no conversation's fate - only whether the memory for a new one is asked for
// while the old ones are still in the way. `joining` is 1 ahead of a park (the conversation on its way in has to be
// counted against --conversation-cache-slots too) and 0 for a plain evict.
inline size_t pick_room(const std::vector<Slot>& parked, size_t held, size_t added, size_t budget, size_t slots,
                        size_t joining = 1) {
    if (parked.empty()) return SIZE_MAX;
    const bool fits_bytes = held + added <= budget;
    const bool fits_slots = slots == 0 || parked.size() + joining <= slots;
    if (fits_bytes && fits_slots) return SIZE_MAX;
    size_t old = 0;
    for (size_t i = 1; i < parked.size(); ++i)
        if (parked[i].used < parked[old].used) old = i;
    return parked[old].at;
}

// Which of the two ceilings is being pressed, for the log the evict prints (session.cpp:426): "budget" when the bytes
// are the problem, "slots" when too many conversations are parked.
inline bool over_bytes(size_t held, size_t added, size_t budget) { return held + added > budget; }

}  // namespace convcache
}  // namespace fnx
