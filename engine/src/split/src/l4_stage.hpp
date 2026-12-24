//  Step 5b: the platter bank a hot route keeps asking for, brought onto the working drive while the engine
//  goes on answering tokens (docs/step5_dynamic_catalog_staging_design.md 4).
//
//  Step 4a decided that a hot route never reads a platter (src/tier_catalog.hpp:106's route table, spent at
//  src/l4_catalog.hpp's archive gate), and Step 5a made the seat table swappable while the rows are being read
//  (src/l4_reload.hpp). Step 5b joins the two: the refusal *is* the event, the copy and the check happen behind it
//  in one worker, the ledger is rewritten atomically, and the next window answers the same row out of a `.bank128`
//  on the working drive -- with no restart, no new kernel, and no byte of the platter ever read in front of a token.
//
//  Two doors, and neither is the interesting one:
//
//    FNX_L5_STAGE              the worker. Off -- the default -- nothing here runs: no thread, no job book, no stat,
//                              no copy, no word. The one residue in the hot path is the null hook this header binds
//                              (src/l4_catalog.hpp's refuse_hook_slot), and a run without the knob never binds it.
//    FNX_L4_CATALOG            the ledgers. Without them there is no tier to promote out of, so this header answers
//                              "off" on one test, whatever FNX_L5_STAGE says -- the same double door Step 4a, 4b
//                              and 5a keep.
//
//  FNX_L5_STAGE_MIN (default 3) is how many refusals one bank has to collect before waking the platter is worth
//  more than the rotation it costs; FNX_L5_STAGE_QUOTA_MIB (default 0 = no ceiling) is how much the worker may
//  leave on the working drive; FNX_L5_STAGE_KBPS (default 0 = unthrottled) is the copy's own ceiling;
//  FNX_L5_STAGE_FLOOR_MIB (default 512) is the free space the working drive always keeps, measured with statvfs
//  before a byte is written. None of them is read at all while the first door is shut.
//
//  The unit of work is a StageGroup, and the group is all-or-nothing (design 6-5): one bank is the normal case,
//  and the N in 1..N is what an expert larger than one 128 MiB bank costs -- the assets that share one `row_base`
//  in one ledger are exactly the banks that together answer one layer's rows. Room is reserved, the copy runs, the
//  check runs, the ledger is published, and the generation turns over. One member fails and every `.tmp` of the
//  group is unlinked, the ledger is not touched by one byte, and the generation does not move.
//
//  The order of a promotion, and why it is this order:
//
//    1  copy to `<target>.tmp.<pid>.<n>` -- 1 MiB at a time, folding CRC-64/XZ as the bytes go past;
//    2  write the retargeted index beside it (the index carries `tier_hint`, so a promoted bank has to say "nvme"
//       or src/tier_catalog.hpp:675 will refuse the pair as two witnesses telling different stories);
//    3  read the `.tmp` back and fold the check value a second time -- src/bank128.hpp:1906's `verify_bank`, the
//       same audit `bank_split` runs before it exposes a cut -- and read the index back through `load_idx` and
//       `tier::check_asset`, which is the ledger-against-index agreement the boot path insists on;
//    4  only now: rename, then fsync the directory;
//    5  the ledger under `<manifest>.lock` (design 6-4): flock, re-read what is on disk *now*, merge the promoted
//       assets by `path_knob`, `write_manifest` (tmp, fsync, rename), fsync the directory;
//    6  the generation, through the hook Step 5a left (src/l4_reload.hpp). A reader already inside the old
//       generation keeps reading it; the next window reads the new one.
//
//  A promotion never deletes the platter's copy. The archive is the model's last word, and `bank_split.hpp:864-866`
//  says so for the split; the same rule says so here, and it is what makes an eviction safe: putting an asset back
//  where it came from is one manifest write, not a restore.
//
//  The eviction clock belongs to this header alone. A hot path that stamped a row "last seen" would be a hot path
//  that writes, so the clock is the promotion time this worker remembers, falling back to the file's own stamp after
//  a restart, and a bank that is only evictable because it is not in the group being staged.
//
//  Fail-closed, and counted. A ledger with no `nvme` tier, a source whose size is not what the ledger wrote down, a
//  copy whose check value does not come back the same way twice, a working drive under its floor, a generation that
//  moved the asset out from under the job: every one is a refusal with a sentence, a bucket in the line, and the
//  table the engine is reading left exactly as it was. Nothing in this header can make a row answer worse than it
//  answered before the promotion, and off is zero thread, zero byte, zero word.
#pragma once

#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <algorithm>
#include <array>
#include <atomic>
#include <string>
#include <thread>
#include <vector>

#include <fcntl.h>
#include <sys/file.h>
#include <sys/stat.h>
#include <sys/statvfs.h>
#include <sys/types.h>
#include <unistd.h>

#include "bank128.hpp"
#include "l4_bank.hpp"
#include "l4_catalog.hpp"
#include "tier_catalog.hpp"

namespace fnx {
namespace l4stage {

namespace book = fnx::bank128;
namespace l4bank = fnx::l4bank;
namespace l4cat = fnx::l4cat;
namespace tier = fnx::tier;

// ------------------------------------------------------------------ the doors (design 2.1)
inline const char* stage_knob() {
    static const char* p = std::getenv("FNX_L5_STAGE");
    return p ? p : "";
}

// The double door. The second gate is Step 4a's: with no ledgers there is no tier to move, and this header has
// nothing to say to a run that has no table at all.
// The same question src/l4_catalog.hpp asks its readers (stage_armed() there is what lets a promotion publish a
// generation without FNX_L4_CATALOG_RELOAD), asked once here so one env read decides both halves.
inline bool stage_armed() { return l4cat::stage_armed(); }

// How hot a bank has to be before the platter is worth waking for. Read on every use rather than cached: an
// operator tightening the threshold mid-run means the next rows, and a desk run has to be able to ask for 1.
inline int min_asks() {
    const char* p = std::getenv("FNX_L5_STAGE_MIN");
    if (!p || !*p) return 3;
    char* end = nullptr;
    const long long v = std::strtoll(p, &end, 10);
    if (end == p || v < 1) return 3;
    return v > (1LL << 24) ? (1 << 24) : (int) v;
}

// What the worker may leave on the working drive. 0 is "no ceiling": the copy still stops at the drive's own floor.
inline unsigned long long quota_bytes() {
    const char* p = std::getenv("FNX_L5_STAGE_QUOTA_MIB");
    if (!p || !*p) return 0;
    char* end = nullptr;
    const long long v = std::strtoll(p, &end, 10);
    if (end == p || v < 0) return 0;
    return (unsigned long long) v * (1ULL << 20);
}

// The copy's own ceiling, in KiB/s, so a promotion cannot take the working drive out from under the run that is
// generating tokens with it. 0 is unthrottled, which still means one bank at a time in one thread.
inline long long kbytes_per_s() {
    const char* p = std::getenv("FNX_L5_STAGE_KBPS");
    if (!p || !*p) return 0;
    char* end = nullptr;
    const long long v = std::strtoll(p, &end, 10);
    if (end == p || v < 0) return 0;
    return v;
}

// The free space the working drive always keeps. A promotion that fills the drive the engine pages and spills onto
// is a promotion that cost a conversation, so the floor is checked with statvfs before the first byte is written.
inline unsigned long long floor_bytes() {
    const char* p = std::getenv("FNX_L5_STAGE_FLOOR_MIB");
    if (!p || !*p) return 512ULL * (1ULL << 20);
    char* end = nullptr;
    const long long v = std::strtoll(p, &end, 10);
    if (end == p || v < 0) return 512ULL * (1ULL << 20);
    return (unsigned long long) v * (1ULL << 20);
}

// The clock this header counts its own work in.
inline long long now_ms() {
    struct timespec ts;
    if (::clock_gettime(CLOCK_MONOTONIC, &ts) != 0) return 0;
    return (long long) ts.tv_sec * 1000 + ts.tv_nsec / 1000000;
}

// ------------------------------------------------------------------ the figures the one line prints
// Atomics rather than a mutex: the ear that fills them runs on the hot route, where a lock would be the very thing
// Step 5a removed from the reads. Nothing here is ever read by the engine's answer, only by the line and by a test.
struct Counters {
    std::atomic<int> asked{0};          // distinct banks the hot route asked for
    std::atomic<int> groups{0};         // promotions attempted (one group is 1..N banks)
    std::atomic<int> promoted{0};       // ... and exposed
    std::atomic<int> refused{0};        // ... and refused, in the three buckets below
    std::atomic<int> refused_crc{0};    // a check value, a size, or a seal that did not come back
    std::atomic<int> refused_disk{0};   // an open, a read, a write or a rename that the drive would not do
    std::atomic<int> refused_cap{0};    // no room: the quota, or the drive's own floor
    std::atomic<int> skipped{0};        // the job named a bank the table already answers off a platter
    std::atomic<int> retried{0};        // a key refused kMaxFails times: still asked, at the back of the queue
    std::atomic<int> dropped{0};        // the job book was full, and this key was the coldest in it
    std::atomic<int> evicted{0};        // banks put back onto the platter to make room
    std::atomic<int> republished{0};    // generations the promotions turned over
    std::atomic<unsigned long long> rows{0}, bytes{0}, evicted_bytes{0};
    std::atomic<unsigned long long> platter_banks{0}, platter_bytes{0};
    std::atomic<long long> ms{0};
    std::atomic<unsigned long long> from_gen{0}, to_gen{0};
};

inline Counters& c() {
    static Counters k;
    return k;
}

// ------------------------------------------------------------------ the job book
// Sixty-four records, fixed, and one key per record: a row that is refused twice is one bank asked twice, not two
// jobs (design 4.2). The key is (ledger, asset) as the seat table numbers them -- numbers the ear already holds --
// and the stamp is the asset's own size / mtime / crc folded down, so a job that outlives the asset it was asked
// for is recognised as stale rather than promoting a stranger into its place.
enum : unsigned char { Idle = 0, Waiting = 1, Taken = 2 };

inline constexpr int kJobs = 64;         // the book's capacity; the coldest key is the one that leaves
inline constexpr int kProbe = 16;        // how far an ask looks for its record before it calls the book full
inline constexpr int kGroupMax = 16;     // banks in one StageGroup ceiling
inline constexpr std::size_t kChunk = 1u << 20;   // 1 MiB: the copy's stride, and the crc fold's
inline constexpr long long kPollMs = 100;         // the worker's wait when the book holds nothing ready
inline constexpr long long kGapMs = 20;           // the pause between two groups, so the copy never hogs the drive
inline constexpr long long kCoolMs = 2000;        // how long a refused key waits before it is worth trying again
inline constexpr int kMaxFails = 5;      // refusals in a row before the key is parked
inline constexpr int kEvictMax = 16;     // banks one eviction pass may put back

struct Job {
    std::atomic<unsigned long long> key{0};     // 0 is the empty record
    std::atomic<unsigned long long> stamp{0};   // the asset's own fingerprint at ask time
    std::atomic<long long> first_ms{0};         // when the bank first went cold
    std::atomic<int> asks{0};                   // how many hot routes have refused it
    std::atomic<long long> cool_ms{0};          // not before this instant
    std::atomic<unsigned char> state{0};
    std::atomic<unsigned char> fails{0};        // in a row: kMaxFails parks it
};

inline std::array<Job, kJobs>& job_book() {
    // Touched for the first time by the first ask, which happens only behind the two doors: with FNX_L5_STAGE off
    // this storage is never constructed, which is the "no allocation" half of the OFF contract.
    static std::array<Job, kJobs> jb;
    return jb;
}

// The ear, hung on src/l4_catalog.hpp's archive refusal. It counts, and it does nothing else: no read, no wait,
// no word, no allocation. A row that is refused while its bank is on its way to the working drive lands in the same
// record and only makes the bank look hotter, which is the truth of it.
inline void ear(unsigned long long key, unsigned long long stamp, unsigned char route) {
    (void) route;
    if (!key) return;
    std::array<Job, kJobs>& jb = job_book();
    const std::size_t start = (std::size_t) (key % (unsigned long long) kJobs);
    int victim = -1;
    int victim_asks = 0;
    for (int tries = 0; tries < kProbe; ++tries) {
        const std::size_t at = (start + (std::size_t) tries) % (std::size_t) kJobs;
        Job& j = jb[at];
        const unsigned char state = j.state.load(std::memory_order_acquire);
        if (state == Idle) {
            unsigned long long expect = 0;
            if (j.key.compare_exchange_strong(expect, key, std::memory_order_acq_rel, std::memory_order_relaxed)) {
                j.stamp.store(stamp, std::memory_order_relaxed);
                j.first_ms.store(now_ms(), std::memory_order_relaxed);
                j.cool_ms.store(0, std::memory_order_relaxed);
                j.fails.store(0, std::memory_order_relaxed);
                j.asks.store(1, std::memory_order_relaxed);
                j.state.store(Waiting, std::memory_order_release);
                c().asked.fetch_add(1, std::memory_order_relaxed);
                return;
            }
            // Somebody else claimed the record between the load and the store. If it is the same key, the ask
            // belongs there; if it is another, keep walking.
            if (j.key.load(std::memory_order_relaxed) == key) {
                j.asks.fetch_add(1, std::memory_order_relaxed);
                return;
            }
            continue;
        }
        if (j.key.load(std::memory_order_relaxed) == key) {
            j.asks.fetch_add(1, std::memory_order_relaxed);
            return;
        }
        const int n = j.asks.load(std::memory_order_relaxed);
        if (victim < 0 || n < victim_asks) {
            victim = (int) at;
            victim_asks = n;
        }
    }
    // The window is full of other banks. The coldest of them leaves, and only a bank nobody is promoting leaves --
    // a Taken record is a group that is already copying, and dropping it would lose work that has already cost I/O.
    if (victim < 0) {
        c().dropped.fetch_add(1, std::memory_order_relaxed);
        return;
    }
    Job& j = jb[(std::size_t) victim];
    unsigned char expect = Waiting;
    if (!j.state.compare_exchange_strong(expect, Idle, std::memory_order_acq_rel, std::memory_order_relaxed)) {
        c().dropped.fetch_add(1, std::memory_order_relaxed);
        return;
    }
    const unsigned long long gone = j.key.exchange(0, std::memory_order_acq_rel);
    j.asks.store(0, std::memory_order_relaxed);
    j.stamp.store(0, std::memory_order_relaxed);
    if (gone) c().dropped.fetch_add(1, std::memory_order_relaxed);
    unsigned long long free_key = 0;
    if (j.key.compare_exchange_strong(free_key, key, std::memory_order_acq_rel, std::memory_order_relaxed)) {
        j.stamp.store(stamp, std::memory_order_relaxed);
        j.first_ms.store(now_ms(), std::memory_order_relaxed);
        j.cool_ms.store(0, std::memory_order_relaxed);
        j.fails.store(0, std::memory_order_relaxed);
        j.asks.store(1, std::memory_order_relaxed);
        j.state.store(Waiting, std::memory_order_release);
        c().asked.fetch_add(1, std::memory_order_relaxed);
    } else {
        c().dropped.fetch_add(1, std::memory_order_relaxed);
    }
}

// The coldest-hottest job: most asked wins, and a tie goes to the bank that has been cold longest (design 4.2's
// priority). Only the worker takes a record, so the claim is one CAS rather than a lock.
inline Job* pick_ready() {
    const long long now = now_ms();
    Job* best = nullptr;
    for (int k = 0; k < kJobs; ++k) {
        Job& j = job_book()[(std::size_t) k];
        if (j.state.load(std::memory_order_acquire) != Waiting) continue;
        if (j.asks.load(std::memory_order_relaxed) < min_asks()) continue;
        if (j.cool_ms.load(std::memory_order_relaxed) > now) continue;
        if (!best) {
            best = &j;
            continue;
        }
        const int was = best->asks.load(std::memory_order_relaxed);
        const int now_asks = j.asks.load(std::memory_order_relaxed);
        if (now_asks > was || (now_asks == was && j.first_ms.load(std::memory_order_relaxed) <
                                                       best->first_ms.load(std::memory_order_relaxed)))
            best = &j;
    }
    if (!best) return nullptr;
    unsigned char expect = Waiting;
    if (!best->state.compare_exchange_strong(expect, Taken, std::memory_order_acq_rel, std::memory_order_relaxed))
        return nullptr;
    return best;
}

// ------------------------------------------------------------------ the small filesystem parts
inline std::string leaf_of(const std::string& path) {
    const std::size_t sep = path.find_last_of('/');
    return sep == std::string::npos ? path : path.substr(sep + 1);
}

inline std::string dir_of(const std::string& path) {
    const std::size_t sep = path.find_last_of('/');
    return sep == std::string::npos ? std::string(".") : path.substr(0, sep);
}

inline bool mkdir_p(const std::string& path, std::string& err) {
    std::string built;
    std::size_t at = 0;
    while (at < path.size()) {
        const std::size_t sep = path.find('/', at);
        built = (sep == std::string::npos) ? path : path.substr(0, sep);
        if (built.empty()) built = "/";
        if (::mkdir(built.c_str(), 0755) != 0 && errno != EEXIST) {
            err = "cannot create the directory " + built;
            return false;
        }
        if (sep == std::string::npos) break;
        at = sep + 1;
    }
    return true;
}

// A rename is only durable once the directory that holds it has been flushed. The engine reads the file the rename
// named, so a promotion that skipped this could come back after a power loss as a ledger pointing at a bank the
// directory never learned about.
inline bool dir_fsync(const std::string& dir, std::string& err) {
    const int fd = ::open(dir.c_str(), O_RDONLY | O_CLOEXEC | O_DIRECTORY);
    if (fd < 0) {
        err = "cannot open the directory " + dir + " to flush it";
        return false;
    }
    const bool ok = (::fsync(fd) == 0);
    if (!ok) err = "cannot flush the directory " + dir;
    ::close(fd);
    return ok;
}

// The room the working drive has, from its own point of view. A drive that cannot answer the question is not a
// drive the worker refuses: the copy will fail on its own write and be counted there.
inline bool free_bytes(const std::string& dir, unsigned long long& out) {
    struct statvfs sv;
    if (::statvfs(dir.c_str(), &sv) != 0) return false;
    out = (unsigned long long) sv.f_bavail * (unsigned long long) sv.f_frsize;
    return true;
}

// The copy's own throttle: sleep after each chunk so a promotion cannot take the drive out from under the run that
// is generating tokens with it. 0 is unthrottled, and "unthrottled" here still means one bank in one thread.
inline void throttle(long long& since_pause, long long bytes) {
    const long long kbps = kbytes_per_s();
    if (kbps <= 0) return;
    since_pause += bytes;
    const long long need_ms = since_pause / 1024 / kbps;
    if (need_ms <= 0) return;
    std::this_thread::sleep_for(std::chrono::milliseconds(need_ms > 50 ? 50 : need_ms));
    since_pause -= need_ms * 1024 * kbps;
}

// ------------------------------------------------------------------ what one promotion is
enum Result { kOk = 0, kStale, kSkip, kCap, kDisk, kVerify };

inline const char* bucket_of(Result r) {
    switch (r) {
        case kCap: return "cap";
        case kDisk: return "disk";
        case kVerify: return "crc";
        default: return "cap";
    }
}

struct Member {
    std::string old_knob, new_knob, new_idx_knob;        // as the ledger names them, before and after
    std::string from_payload, from_idx, to_payload, to_idx, tmp_payload, tmp_idx;
    unsigned long long want_size = 0, crc = 0;
    int rows = 0;
    bool copied = false, renamed = false;
};

struct Group {
    int ledger = -1;
    long long row_base = 0;
    std::string manifest, dir, hdd_dir, names;
    std::vector<Member> m;
    unsigned long long bytes = 0;
    int rows = 0;
    int crc_reread = 0;
};

// The job's StageGroup: the banks this ledger holds at the asked asset's row_base, and only the ones still asleep on
// a platter. Assets that share a row_base are exactly the banks that together answer one layer's rows, which is the
// unit design 6-5 asked for -- one expert larger than one 128 MiB bank cannot be promoted in halves.
inline Result build_group(const l4cat::Ledger& L, unsigned long long key, unsigned long long stamp, Group& g,
                          std::string& why) {
    const int ledger = (int) (key >> 32);
    const int asset = (int) ((unsigned int) key) - 1;
    const tier::Entry* en = L.catalog().at((std::size_t) ledger);
    if (!en || asset < 0 || (std::size_t) asset >= en->manifest.assets.size()) {
        why = "the ledger and asset this job named are not in the table that answers now";
        return kStale;
    }
    const tier::Manifest& man = en->manifest;
    const tier::Asset& a = man.assets[(std::size_t) asset];
    if (l4cat::job_stamp(a) != stamp) {
        why = "the asset this job was asked for is not the asset the ledger line holds now";
        return kStale;
    }
    if (a.is_gguf()) {
        why = "the ask named an original, and an original has no bank to promote";
        return kSkip;
    }
    if (a.tier_hint != "hdd") {
        why = "the bank is already answered from the " + a.tier_hint + " tier";
        return kSkip;
    }
    if (man.nvme_knob.empty()) {
        why = man.model_id + " declares no nvme directory to promote a bank into";
        return kCap;
    }
    std::string err;
    if (!book::resolve_ref(man.nvme_knob, g.dir, err)) { why = err; return kDisk; }
    if (!book::resolve_ref(man.hdd_knob, g.hdd_dir, err)) { why = err; return kDisk; }
    g.manifest = en->path;
    g.ledger = ledger;
    g.row_base = a.row_base;
    for (std::size_t k = 0; k < man.assets.size() && (int) g.m.size() < kGroupMax; ++k) {
        const tier::Asset& x = man.assets[k];
        if (x.row_base != a.row_base || x.tier_hint != "hdd" || x.is_gguf()) continue;
        Member mem;
        mem.old_knob = x.path_knob;
        if (!x.bank_path(mem.from_payload, err) || !x.index_path(mem.from_idx, err)) { why = err; return kDisk; }
        const std::string leaf = leaf_of(mem.from_payload);
        mem.to_payload = g.dir + "/" + leaf;
        mem.to_idx = book::idx_path(mem.to_payload);
        mem.new_knob = man.nvme_knob + "/" + leaf;
        mem.new_idx_knob = mem.new_knob + book::IDX_SUFFIX;
        mem.want_size = x.size;
        mem.crc = x.payload_crc64;
        // The name the copy is written under before it is renamed: beside its target, tagged with this process and
        // this member, so two promotions in two processes never write one file and a discarded group leaves nothing
        // a reader could mistake for a bank.
        char tmp[48];
        std::snprintf(tmp, sizeof tmp, ".tmp.%ld.%d", (long) ::getpid(), (int) g.m.size());
        mem.tmp_payload = mem.to_payload + tmp;
        mem.tmp_idx = mem.to_idx + tmp;
        if (mem.to_payload == mem.from_payload) {
            why = "the bank is already where the promotion would put it";
            return kSkip;
        }
        // Two assets claiming one payload path is a ledger that would not survive its own check(); noticing it here
        // costs a scan, noticing it there costs the copy this group is about to make.
        for (std::size_t q = 0; q < man.assets.size(); ++q) {
            if ((int) q == (int) k || man.assets[q].path_knob != mem.new_knob) continue;
            why = mem.new_knob + " is already claimed by asset " + std::to_string(q) + " of " + g.manifest;
            return kCap;
        }
        if (g.names.empty()) g.names = leaf; else g.names += "," + leaf;
        g.bytes += x.size;
        g.m.push_back(std::move(mem));
    }
    if (g.m.empty()) {
        why = "no platter bank shares row_base " + std::to_string(g.row_base);
        return kSkip;
    }
    return kOk;
}

// The ledger's line for one asset, copied out so check_asset can be asked about the promoted shape without
// touching the table any reader is looking at.
inline bool find_asset(const tier::Manifest& man, const std::string& path_knob, tier::Asset& out) {
    for (std::size_t k = 0; k < man.assets.size(); ++k) {
        if (man.assets[k].path_knob != path_knob) continue;
        out = man.assets[k];
        return true;
    }
    return false;
}

// One bank: copy it, retarget the index beside it, and read both back before anything is exposed. The re-read is
// not a nicety -- bank_split audits a cut the same way before it names it in a ledger (src/bank128.hpp:1906), and a
// promotion that trusts a fresh write on a fresh drive is a promotion that has never met a drive.
inline Result copy_member(const tier::Manifest& man, Member& mem, std::string& why) {
    std::string err;
    const int fd = ::open(mem.from_payload.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) {
        why = "cannot open the platter's " + mem.from_payload;
        return kDisk;
    }
    struct stat st;
    if (::fstat(fd, &st) != 0 || !S_ISREG(st.st_mode)) {
        ::close(fd);
        why = "cannot size the platter's " + mem.from_payload;
        return kDisk;
    }
    if ((unsigned long long) st.st_size != mem.want_size) {
        ::close(fd);
        why = mem.from_payload + " is " + std::to_string((unsigned long long) st.st_size) +
              " bytes, and the ledger wrote " + std::to_string(mem.want_size);
        return kVerify;
    }
    // The index first, before a byte is written: an unreadable index is a bank nobody can use, and finding that out
    // after the copy means the copy was the expensive way of saying "refused".
    book::Idx ix;
    if (!book::load_idx(mem.from_idx, ix, err)) {
        ::close(fd);
        why = err;
        return kVerify;
    }
    if (!mkdir_p(dir_of(mem.tmp_payload), why)) { ::close(fd); return kDisk; }
    const int out = ::open(mem.tmp_payload.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0644);
    if (out < 0) {
        ::close(fd);
        why = "cannot write " + mem.tmp_payload;
        return kDisk;
    }
    std::vector<unsigned char> buf(kChunk);
    unsigned long long pos = 0, crc = 0;
    long long since_pause = 0;
    c().platter_banks.fetch_add(1, std::memory_order_relaxed);
    while (pos < mem.want_size) {
        const std::size_t want = (mem.want_size - pos < kChunk) ? (std::size_t) (mem.want_size - pos) : kChunk;
        const ssize_t got = ::pread(fd, buf.data(), want, (off_t) pos);
        if (got < 0) {
            if (errno == EINTR) continue;
            why = "cannot read " + mem.from_payload + " at byte " + std::to_string(pos);
            ::close(out);
            ::close(fd);
            ::unlink(mem.tmp_payload.c_str());
            return kDisk;
        }
        if (got == 0) break;
        crc = book::crc64_xz(buf.data(), (std::size_t) got, crc);
        if (!book::write_all(out, buf.data(), (std::size_t) got, mem.tmp_payload, err)) {
            why = err;
            ::close(out);
            ::close(fd);
            ::unlink(mem.tmp_payload.c_str());
            return kDisk;
        }
        pos += (unsigned long long) got;
        c().platter_bytes.fetch_add((unsigned long long) got, std::memory_order_relaxed);
        throttle(since_pause, (long long) got);
    }
    if (pos != mem.want_size) {
        why = mem.from_payload + " gave " + std::to_string(pos) + " of " + std::to_string(mem.want_size) +
              " bytes it had already promised";
        ::close(out);
        ::close(fd);
        ::unlink(mem.tmp_payload.c_str());
        return kDisk;
    }
    if (::fsync(out) != 0) {
        why = "cannot flush " + mem.tmp_payload;
        ::close(out);
        ::close(fd);
        ::unlink(mem.tmp_payload.c_str());
        return kDisk;
    }
    ::close(out);
    ::close(fd);
    // The index is the one field the promotion changes: a promoted bank that still says "hdd" in its own index is
    // the pair of witnesses tier_catalog.hpp:675 refuses, and the boot path would drop the asset on the next read.
    book::Idx outix = ix;
    outix.tier_hint = "nvme";
    outix.idx_crc64 = 0;   // write_idx seals what it is given
    if (!book::write_idx(mem.tmp_idx, outix, err)) {
        why = err;
        ::unlink(mem.tmp_payload.c_str());
        return kDisk;
    }
    book::Idx back;
    if (!book::load_idx(mem.tmp_idx, back, err)) {
        why = "the index this promotion wrote does not read back: " + err;
        return kVerify;
    }
    unsigned long long reread = 0;
    if (!book::verify_bank(mem.tmp_payload, back, err, &reread)) {
        why = "the copy does not verify: " + err;
        return kVerify;
    }
    if (reread != crc) {
        why = mem.tmp_payload + " folds as " + book::j_hex(reread) + " on the read-back and " + book::j_hex(crc) +
              " on the write";
        return kVerify;
    }
    // And the agreement the boot path insists on: the ledger's line against the index that came with it.
    tier::Asset as_after;
    if (!find_asset(man, mem.old_knob, as_after)) {
        why = "the ledger no longer lists " + mem.old_knob;
        return kVerify;
    }
    as_after.path_knob = mem.new_knob;
    as_after.idx_knob = mem.new_idx_knob;
    as_after.tier_hint = "nvme";
    struct stat written;
    if (::stat(mem.tmp_payload.c_str(), &written) != 0) {
        why = "cannot size the copy " + mem.tmp_payload;
        return kDisk;
    }
    as_after.size = (unsigned long long) written.st_size;
    as_after.mtime_ns = tier::stat_mtime_ns(written);
    as_after.payload_crc64 = back.payload_crc64;
    if (!tier::check_asset(man, as_after, back, err)) {
        why = "the promoted pair does not agree with the ledger: " + err;
        return kVerify;
    }
    mem.copied = true;
    mem.crc = back.payload_crc64;
    mem.rows = (int) back.rows.size();
    return kOk;
}

inline void discard_group(Group& g) {
    for (std::size_t k = 0; k < g.m.size(); ++k) {
        // A member already renamed is exposed and the ledger does not name it: that is a cost, and deleting it from
        // under a reader would be worse. Everything else this pass made -- a whole .tmp, a half .tmp, an index whose
        // payload never finished -- goes, whether or not the copy ran to the end of its own checks.
        if (g.m[k].renamed) continue;
        ::unlink(g.m[k].tmp_payload.c_str());
        ::unlink(g.m[k].tmp_idx.c_str());
    }
}

// ------------------------------------------------------------------ exposing a group, and the ledger that names it
// Renames last, and only once every member has come back through the check value: a half-promoted row span is the
// one thing the hot path must never be able to see, because half a layer is a set of experts with somebody else's
// neighbours. A rename that fails part-way leaves the extra copies on the drive and the ledger exactly where it was,
// which is a cost and not a wrong answer.
inline Result publish_group(Group& g, std::string& why) {
    std::string err;
    if (!mkdir_p(g.dir, why)) return kDisk;
    for (std::size_t k = 0; k < g.m.size(); ++k) {
        Member& mem = g.m[k];
        if (::rename(mem.tmp_payload.c_str(), mem.to_payload.c_str()) != 0) {
            why = "cannot move " + mem.tmp_payload + " onto " + mem.to_payload;
            return kDisk;
        }
        mem.renamed = true;
        if (::rename(mem.tmp_idx.c_str(), mem.to_idx.c_str()) != 0) {
            why = "cannot move " + mem.tmp_idx + " onto " + mem.to_idx;
            return kDisk;
        }
    }
    if (!dir_fsync(g.dir, why)) return kDisk;
    return kOk;
}

// One line of one ledger, changed. `old_knob` is how the promotion found it; the rest is what it becomes, and
// `stat_path` is the file whose size and stamp the ledger has to agree with afterwards.
struct Rewire {
    std::string old_knob, path_knob, idx_knob, tier_hint, stat_path;
    unsigned long long crc = 0;
};

// design 6-4, to the letter: writers of one ledger stand behind `<manifest>.lock`, and each one re-reads what is on
// disk *now* inside that lock rather than writing the copy it was holding when the queue formed. A promotion that
// wrote from its own stale copy would erase an asset another writer had meanwhile added -- and Step 6 will have
// several such writers. The reader pays nothing: it sees one rename or the other, never either in the middle.
inline Result update_manifest(const std::string& path, const std::vector<Rewire>& rew, std::string& why) {
    const std::string lock = path + ".lock";
    const int lfd = ::open(lock.c_str(), O_RDWR | O_CREAT | O_CLOEXEC, 0644);
    if (lfd < 0) {
        why = "cannot open " + lock;
        return kDisk;
    }
    if (::flock(lfd, LOCK_EX) != 0) {
        why = "cannot take the lock " + lock;
        ::close(lfd);
        return kDisk;
    }
    Result out = kOk;
    tier::Manifest man;
    std::string err;
    if (!tier::load_manifest(path, man, err)) {
        why = err;
        out = kVerify;
    }
    for (std::size_t q = 0; out == kOk && q < rew.size(); ++q) {
        const Rewire& r = rew[q];
        bool found = false;
        for (std::size_t k = 0; k < man.assets.size(); ++k) {
            if (man.assets[k].path_knob != r.old_knob) continue;
            tier::Asset& x = man.assets[k];
            x.path_knob = r.path_knob;
            x.idx_knob = r.idx_knob;
            x.tier_hint = r.tier_hint;
            x.payload_crc64 = r.crc;
            struct stat st;
            if (::stat(r.stat_path.c_str(), &st) != 0 || !S_ISREG(st.st_mode)) {
                why = "cannot size " + r.stat_path + " to write it into " + path;
                out = kDisk;
                break;
            }
            x.size = (unsigned long long) st.st_size;
            x.mtime_ns = tier::stat_mtime_ns(st);
            found = true;
            break;
        }
        if (out == kOk && !found) {
            why = path + " no longer lists " + r.old_knob + ": another writer was here first";
            out = kVerify;
        }
    }
    if (out == kOk && !tier::write_manifest(path, man, err)) {
        why = err;
        out = kVerify;   // write_manifest checks before it writes, so a refused merge left the file alone
    }
    if (out == kOk) {
        std::string err2;
        dir_fsync(dir_of(path), err2);   // a directory flush that failed costs a durability promise, not an answer
    }
    ::flock(lfd, LOCK_UN);
    ::close(lfd);
    return out;
}

// ------------------------------------------------------------------ room, and whose turn it is to go back
// The eviction clock belongs to this worker alone: a hot route that stamped "last seen" would be a hot route that
// writes. What it remembers is when it promoted a bank; after a restart the bank's own stamp stands in, and that is
// honest because the only thing a restart can lose is the promotions this process never made.
inline std::vector<std::pair<std::string, long long>>& clock_book() {
    static std::vector<std::pair<std::string, long long> > v;
    return v;
}

inline void clock_note(const std::string& path, long long ms) {
    std::vector<std::pair<std::string, long long> >& v = clock_book();
    for (std::size_t k = 0; k < v.size(); ++k)
        if (v[k].first == path) { v[k].second = ms; return; }
    v.push_back(std::make_pair(path, ms));
}

inline long long clock_of(const std::string& path, long long fallback_ms) {
    const std::vector<std::pair<std::string, long long> >& v = clock_book();
    for (std::size_t k = 0; k < v.size(); ++k)
        if (v[k].first == path) return v[k].second;
    return fallback_ms;
}

// A bank this worker put on the working drive, and the way back. "Ours" is decided by the drive rather than by
// memory: the platter still holds a file of this leaf's name, because a promotion never eats the archive.
struct Evict {
    std::string manifest, payload, idx, nvme_knob, hdd_knob, hdd_idx_knob, hdd_payload;
    int ledger = -1, asset = -1;
    unsigned long long bytes = 0, crc = 0;
    long long touch = 0;
};

inline unsigned long long collect_staged(const l4cat::Ledger& L, std::vector<Evict>& out, const Group* skip) {
    unsigned long long total = 0;
    for (std::size_t k = 0; k < L.catalog().size(); ++k) {
        const tier::Entry* en = L.catalog().at(k);
        if (!en) continue;
        const tier::Manifest& man = en->manifest;
        if (man.hdd_knob.empty()) continue;
        std::string hdd_dir, err;
        if (!book::resolve_ref(man.hdd_knob, hdd_dir, err)) continue;
        for (std::size_t q = 0; q < man.assets.size(); ++q) {
            const tier::Asset& x = man.assets[q];
            if (x.tier_hint != "nvme" || x.is_gguf()) continue;
            std::string payload, e2;
            if (!x.bank_path(payload, e2)) continue;
            const std::string twin = hdd_dir + "/" + leaf_of(payload);
            struct stat st;
            if (twin == payload || ::stat(twin.c_str(), &st) != 0) continue;   // nobody's staged copy of anything
            if (skip) {
                bool mine = false;
                for (std::size_t s = 0; s < skip->m.size(); ++s)
                    if (skip->m[s].to_payload == payload) mine = true;
                if (mine) continue;   // never evict what this very promotion is putting down
            }
            Evict e;
            e.manifest = en->path;
            e.payload = payload;
            e.idx = book::idx_path(payload);
            e.nvme_knob = x.path_knob;
            e.hdd_knob = man.hdd_knob + "/" + leaf_of(payload);
            e.hdd_idx_knob = e.hdd_knob + book::IDX_SUFFIX;
            e.hdd_payload = twin;
            e.crc = x.payload_crc64;
            e.ledger = (int) k;
            e.asset = (int) q;
            e.bytes = x.size;
            e.touch = clock_of(payload, (long long) st.st_mtime * 1000);
            total += x.size;
            out.push_back(std::move(e));
        }
    }
    return total;
}

// Room for one group: the quota says who leaves, and statvfs says whether there is a drive left to leave room on.
// An eviction is not a failure: the row it un-promotes answers exactly as it answered before the promotion, with the
// same refusal in the same column, which is what lets the worker hand bytes back without asking anybody.
inline Result make_room(const l4cat::Ledger& L, const Group& g, std::vector<Evict>& victims, std::string& why) {
    unsigned long long have = 0;
    if (free_bytes(g.dir, have) && have < g.bytes + floor_bytes()) {
        why = g.dir + " holds " + std::to_string(have >> 20) + " free MiB, and this bank wants " +
              std::to_string(g.bytes >> 20) + " of them on top of a " + std::to_string(floor_bytes() >> 20) +
              " MiB floor";
        return kCap;
    }
    const unsigned long long quota = quota_bytes();
    if (!quota) return kOk;
    std::vector<Evict> cands;
    const unsigned long long staged = collect_staged(L, cands, &g);
    if (staged + g.bytes <= quota) return kOk;
    std::sort(cands.begin(), cands.end(), [](const Evict& a, const Evict& b) {
        return a.touch < b.touch;
    });
    unsigned long long need = staged + g.bytes - quota;
    for (std::size_t k = 0; k < cands.size() && (int) victims.size() < kEvictMax; ++k) {
        if (!need) break;
        victims.push_back(cands[k]);
        need -= (need < cands[k].bytes) ? need : cands[k].bytes;
    }
    if (need) {
        why = "the working drive's ceiling is " + std::to_string(quota >> 20) +
              " MiB and this bank alone wants " + std::to_string(g.bytes >> 20) + " of them";
        victims.clear();
        return kCap;
    }
    return kOk;
}

// Put the chosen banks back. The files go first, then the ledger, so a reader still holding the old generation can
// name a bank whose inode it has open -- which is the case Step 5a's lease pool answers with a close at refs == 0
// rather than with a read that failed (src/l4_bank.hpp's adopt / sweep pair).
inline Result apply_evictions(const std::vector<Evict>& victims, std::string& why) {
    std::vector<std::pair<std::string, std::vector<Rewire> > > by_manifest;
    for (std::size_t k = 0; k < victims.size(); ++k) {
        const Evict& e = victims[k];
        ::unlink(e.payload.c_str());
        ::unlink(e.idx.c_str());
        Rewire r;
        r.old_knob = e.nvme_knob;
        r.path_knob = e.hdd_knob;
        r.idx_knob = e.hdd_idx_knob;
        r.tier_hint = "hdd";
        r.stat_path = e.hdd_payload;   // the archive copy the line is being put back onto, sized as it stands
        r.crc = e.crc;                 // the bytes did not move, so the check value the ledger sealed still stands
        bool found = false;
        for (std::size_t q = 0; q < by_manifest.size(); ++q) {
            if (by_manifest[q].first != e.manifest) continue;
            by_manifest[q].second.push_back(r);
            found = true;
            break;
        }
        if (!found) {
            std::vector<Rewire> one;
            one.push_back(r);
            by_manifest.push_back(std::make_pair(e.manifest, one));
        }
    }
    for (std::size_t q = 0; q < by_manifest.size(); ++q) {
        const Result out = update_manifest(by_manifest[q].first, by_manifest[q].second, why);
        if (out != kOk) return out;
        for (std::size_t v = 0; v < victims.size(); ++v) {
            if (victims[v].manifest != by_manifest[q].first) continue;
            c().evicted.fetch_add(1, std::memory_order_relaxed);
            c().evicted_bytes.fetch_add(victims[v].bytes, std::memory_order_relaxed);
        }
    }
    return kOk;
}

// ------------------------------------------------------------------ turning the generation over
// Step 5a's reload is the only way a new answer gets in front of the engine, and this header reaches it through one
// function pointer rather than an include: src/l4_reload.hpp reads src/l4_bank.hpp, and reaching back from there
// would turn the tier into one header. Whoever can see both -- tools/sfnx.cpp, and the desk test -- binds it.
using Republish = unsigned long long (*)(const char* at);

inline std::atomic<Republish>& republish_slot() {
    static std::atomic<Republish> f{nullptr};
    return f;
}

inline void bind_republish(Republish f) { republish_slot().store(f, std::memory_order_release); }

// Unbound is a legal answer: the ledger is written and flushed, and the engine's own next boundary re-reads it
// (engine.cu's l4_note through Ledger::refresh). Bound, the switch happens now, in one pointer store.
inline unsigned long long republish(const char* at) {
    const Republish f = republish_slot().load(std::memory_order_acquire);
    if (!f) return 0;
    c().republished.fetch_add(1, std::memory_order_relaxed);
    return f(at ? at : "stage");
}

inline unsigned long long current_gen() {
    const l4cat::Snapshot* snap = l4cat::current_slot().load(std::memory_order_acquire);
    return snap ? snap->gen : 0;
}

// ------------------------------------------------------------------ the one line (design 4.5)
// Same figures, same order, one line, and never one when the door is shut: the worker that prints it only exists
// behind both doors. The per-event detail goes in front of the totals so a Gate C can read "this bank moved, and
// here is what the run has done in total" out of one grep.
inline void say(const char* what, bool ok, const std::string& detail, const std::string& why, long long ms,
                unsigned long long from_gen, unsigned long long to_gen) {
    Counters& k = c();
    std::fprintf(stderr,
                 "fnx: l4stage: %s: ok=%d %s in %lld ms: gen %llu -> %llu; totals asked %d, groups %d, promoted "
                 "%d (%d row(s), %llu MiB), refused %d (crc %d, disk %d, cap %d), skipped %d, retried %d, evicted "
                 "%d (%llu MiB), dropped %d, republish %d, platter read %d bank(s) %llu MiB in %lld ms%s%s\n",
                 what ? what : "stage", ok ? 1 : 0, detail.empty() ? std::string("-").c_str() : detail.c_str(), ms,
                 from_gen, to_gen, (int) k.asked.load(std::memory_order_relaxed),
                 (int) k.groups.load(std::memory_order_relaxed), (int) k.promoted.load(std::memory_order_relaxed),
                 (int) k.rows.load(std::memory_order_relaxed),
                 (unsigned long long) (k.bytes.load(std::memory_order_relaxed) >> 20),
                 (int) k.refused.load(std::memory_order_relaxed),
                 (int) k.refused_crc.load(std::memory_order_relaxed),
                 (int) k.refused_disk.load(std::memory_order_relaxed),
                 (int) k.refused_cap.load(std::memory_order_relaxed),
                 (int) k.skipped.load(std::memory_order_relaxed),
                 (int) k.retried.load(std::memory_order_relaxed), (int) k.evicted.load(std::memory_order_relaxed),
                 (unsigned long long) (k.evicted_bytes.load(std::memory_order_relaxed) >> 20),
                 (int) k.dropped.load(std::memory_order_relaxed), (int) k.republished.load(std::memory_order_relaxed),
                 (int) k.platter_banks.load(std::memory_order_relaxed),
                 (unsigned long long) (k.platter_bytes.load(std::memory_order_relaxed) >> 20),
                 (long long) k.ms.load(std::memory_order_relaxed), why.empty() ? "" : " -- ", why.c_str());
    std::fflush(stderr);
}

inline std::string group_detail(const Group& g) {
    return "ledger " + std::to_string(g.ledger) + " row_base " + std::to_string(g.row_base) + ": " +
           std::to_string((int) g.m.size()) + " bank(s) [" + g.names + "] to nvme, " +
           std::to_string(g.rows) + " row(s), " + std::to_string(g.bytes >> 20) + " MiB, crc re-read " +
           std::to_string(g.crc_reread);
}

// The job's fate. Success empties the record; a refusal keeps the asks (the bank is still hot) and backs the retry
// off linearly, so a drive that is full or a source that is broken is asked about more slowly rather than more
// loudly. Sixty seconds is the ceiling: a platter bank nobody is waiting for is worth waiting for.
inline void finish_job(Job& j, bool done) {
    if (done) {
        j.asks.store(0, std::memory_order_relaxed);
        j.fails.store(0, std::memory_order_relaxed);
        j.cool_ms.store(0, std::memory_order_relaxed);
        j.stamp.store(0, std::memory_order_relaxed);
        j.key.store(0, std::memory_order_release);
        j.state.store(Idle, std::memory_order_release);
        return;
    }
    const int fails = (int) j.fails.load(std::memory_order_relaxed) + 1;
    j.fails.store((unsigned char) (fails > 250 ? 250 : fails), std::memory_order_relaxed);
    const long long back = kCoolMs * (long long) (fails > 30 ? 30 : fails);
    j.cool_ms.store(now_ms() + (back > 60000 ? 60000 : back), std::memory_order_relaxed);
    if (fails >= kMaxFails) c().retried.fetch_add(1, std::memory_order_relaxed);
    j.state.store(Waiting, std::memory_order_release);
}

inline void count_refusal(Result out) {
    c().refused.fetch_add(1, std::memory_order_relaxed);
    if (out == kCap) c().refused_cap.fetch_add(1, std::memory_order_relaxed);
    else if (out == kDisk) c().refused_disk.fetch_add(1, std::memory_order_relaxed);
    else c().refused_crc.fetch_add(1, std::memory_order_relaxed);
}

// One group, start to finish. Returns whether the pass did anything a reader can see; either way the job's record is
// left in the state its outcome earned.
inline bool run_group() {
    Job* j = pick_ready();
    if (!j) return false;
    const unsigned long long key = j->key.load(std::memory_order_relaxed);
    const unsigned long long stamp = j->stamp.load(std::memory_order_relaxed);
    Counters& k = c();
    k.groups.fetch_add(1, std::memory_order_relaxed);
    const long long t0 = now_ms();
    std::string why;

    // The table this bank belongs to is whatever answers *now*: a generation may have moved on since the row that
    // asked, and the asset's own stamp is what says whether "the same bank" still means the same bytes.
    l4cat::Guard tab;
    tab.take(l4bank::pointed_ledger());
    const l4cat::Ledger* L = tab.get();
    if (!L || !L->opened()) {
        k.skipped.fetch_add(1, std::memory_order_relaxed);
        finish_job(*j, true);
        return false;
    }
    Group g;
    Result out = build_group(*L, key, stamp, g, why);
    if (out == kStale || out == kSkip) {
        k.skipped.fetch_add(1, std::memory_order_relaxed);
        finish_job(*j, true);
        return false;
    }
    if (out != kOk) {
        count_refusal(out);
        finish_job(*j, false);
        say("refuse", false, "key " + std::to_string(key), why, now_ms() - t0, current_gen(), current_gen());
        return false;
    }

    // Room before the first byte: statvfs for the drive's own floor, the quota for the ceiling this header owns. A
    // refusal here costs nothing but the ask, which is the point of checking before the copy rather than after.
    std::vector<Evict> victims;
    out = make_room(*L, g, victims, why);
    if (out != kOk) {
        count_refusal(out);
        finish_job(*j, false);
        say("refuse", false, group_detail(g), why, now_ms() - t0, current_gen(), current_gen());
        return false;
    }
    // And the room the quota named is taken before the copy, not after it. make_room() has already said who leaves;
    // leaving them where they are would mean the promotion writes 128 MiB onto a drive that is about to be told it
    // holds too much, and the eviction this pass promised would only ever arrive in the next one. An eviction is not
    // a failure: the row it un-promotes answers exactly as it answered before it was promoted, with the same refusal
    // in the same column.
    if (!victims.empty()) {
        const unsigned long long ev_from = current_gen();
        std::string why_ev;
        const Result ev = apply_evictions(victims, why_ev);
        if (ev != kOk) {
            count_refusal(ev);
            finish_job(*j, false);
            say("refuse", false, group_detail(g), "cannot make room: " + why_ev, now_ms() - t0, current_gen(),
                current_gen());
            return false;
        }
        const unsigned long long ev_to = republish("evict");
        say("evict", true, "back to the platter", why_ev, 0, ev_from, ev_to ? ev_to : ev_from);
    }

    const tier::Entry* en = L->catalog().at((std::size_t) g.ledger);
    if (!en) {
        k.skipped.fetch_add(1, std::memory_order_relaxed);
        finish_job(*j, true);
        return false;
    }
    for (std::size_t q = 0; q < g.m.size(); ++q) {
        out = copy_member(en->manifest, g.m[q], why);
        if (out != kOk) break;
        g.rows += g.m[q].rows;
        g.crc_reread++;
    }
    if (out != kOk) {
        discard_group(g);
        count_refusal(out);
        finish_job(*j, false);
        say("refuse", false, group_detail(g), why, now_ms() - t0, current_gen(), current_gen());
        return false;
    }
    out = publish_group(g, why);
    if (out != kOk) {
        discard_group(g);   // whatever is still a .tmp goes; a renamed bank the ledger does not name is dead weight
        count_refusal(out);
        finish_job(*j, false);
        say("refuse", false, group_detail(g), why, now_ms() - t0, current_gen(), current_gen());
        return false;
    }

    std::vector<Rewire> rew;
    for (std::size_t q = 0; q < g.m.size(); ++q) {
        Rewire r;
        r.old_knob = g.m[q].old_knob;
        r.path_knob = g.m[q].new_knob;
        r.idx_knob = g.m[q].new_idx_knob;
        r.tier_hint = "nvme";
        r.stat_path = g.m[q].to_payload;
        r.crc = g.m[q].crc;
        rew.push_back(std::move(r));
    }
    out = update_manifest(g.manifest, rew, why);
    if (out != kOk) {
        count_refusal(out);
        finish_job(*j, false);
        say("refuse", false, group_detail(g), why, now_ms() - t0, current_gen(), current_gen());
        return false;
    }

    const unsigned long long from_gen = current_gen();
    const unsigned long long to_gen = republish("stage");
    const long long when = now_ms();
    for (std::size_t q = 0; q < g.m.size(); ++q) clock_note(g.m[q].to_payload, when);
    k.promoted.fetch_add(1, std::memory_order_relaxed);
    k.rows.fetch_add((unsigned long long) g.rows, std::memory_order_relaxed);
    k.bytes.fetch_add(g.bytes, std::memory_order_relaxed);
    const long long took = when - t0;
    k.ms.fetch_add(took, std::memory_order_relaxed);
    finish_job(*j, true);
    say("promote", true, group_detail(g), "", took, from_gen, to_gen ? to_gen : from_gen);

    // Room behind the promotion: the group is down, so anything the quota no longer fits goes back to the platter.
    // Eviction never touches the banks that just landed -- collect_staged is told to skip them by name.
    if (quota_bytes()) {
        l4cat::Guard again;
        again.take(l4bank::pointed_ledger());
        const l4cat::Ledger* now = again.get();
        if (now) {
            std::vector<Evict> over;
            collect_staged(*now, over, nullptr);
            unsigned long long held = 0;
            for (std::size_t q = 0; q < over.size(); ++q) held += over[q].bytes;
            if (held > quota_bytes()) {
                std::sort(over.begin(), over.end(), [](const Evict& a, const Evict& b) { return a.touch < b.touch; });
                std::vector<Evict> victims2;
                unsigned long long need = held - quota_bytes();
                for (std::size_t q = 0; q < over.size() && (int) victims2.size() < kEvictMax && need; ++q) {
                    victims2.push_back(over[q]);
                    need -= (need < over[q].bytes) ? need : over[q].bytes;
                }
                if (need) {
                    // Nothing left to give: say so once rather than promoting into a ceiling that cannot hold it.
                    say("refuse", false, "no room left under the quota",
                        "the working drive's ceiling is " + std::to_string(quota_bytes() >> 20) +
                            " MiB and " + std::to_string(held >> 20) + " of it is already staged",
                        0, current_gen(), current_gen());
                } else {
                    const unsigned long long ev_from = current_gen();
                    std::string why2;
                    const Result ev = apply_evictions(victims2, why2);
                    const unsigned long long ev_to = ev == kOk ? republish("evict") : ev_from;
                    say(ev == kOk ? "evict" : "refuse", ev == kOk, "back to the platter", why2, 0, ev_from, ev_to);
                }
            }
        }
    }
    return true;
}

// Drain what is ready, in the calling thread. A desk run drives promotions this way and stays deterministic; the
// worker below is the same call with a wait in front of it.
inline int run_pending() {
    int did = 0;
    for (int k = 0; k < kJobs; ++k) {
        if (!run_group()) break;
        ++did;
        std::this_thread::sleep_for(std::chrono::milliseconds(kGapMs));
    }
    return did;
}

// ------------------------------------------------------------------ the worker
inline std::atomic<bool>& worker_running() { static std::atomic<bool> v{false}; return v; }
inline std::atomic<bool>& worker_stop() { static std::atomic<bool> v{false}; return v; }
inline std::thread& worker_thread_slot() { static std::thread t; return t; }

inline void worker_loop() {
    while (!worker_stop().load(std::memory_order_acquire)) {
        int busy = 0;
        for (int slice = 0; slice < 4 && !worker_stop().load(std::memory_order_acquire); ++slice)
            busy += run_pending();
        if (busy) continue;
        for (int k = 0; k < (int) (kPollMs / 20) && !worker_stop().load(std::memory_order_acquire); ++k)
            std::this_thread::sleep_for(std::chrono::milliseconds(20));
    }
    run_pending();   // a job that was ready when the process started shutting down still gets its answer
}

inline void stop_worker() {
    bool expect = true;
    if (!worker_running().compare_exchange_strong(expect, false)) return;
    worker_stop().store(true, std::memory_order_release);
    std::thread& who = worker_thread_slot();
    if (who.joinable()) who.join();
}

// One thread, and only behind the two doors. A run without FNX_L5_STAGE -- every run that has ever booted, and every
// run a comparison is made against -- grows no thread, reserves no job book, stats no drive and says nothing.
inline void start() {
    if (!stage_armed()) return;
    // The ear goes up before the thread does: a promotion is only ever asked for by a row that was refused, and a
    // row can be refused the moment the ledger is open.
    l4cat::refuse_hook_slot().store(&ear, std::memory_order_release);
    bool expect = false;
    if (!worker_running().compare_exchange_strong(expect, true)) return;
    worker_stop().store(false, std::memory_order_release);
    // Constructed before the exit hook is registered, for the reason Step 5a wrote down (design 8.4): atexit
    // handlers and static destructors run in reverse order, and a joinable std::thread whose destructor runs first
    // takes the process down with std::terminate.
    std::thread& who = worker_thread_slot();
    static const bool hooked = (std::atexit(&stop_worker), true);
    (void) hooked;
    who = std::thread(worker_loop);
}

inline bool worker_live() { return worker_running().load(std::memory_order_acquire); }

// A desk run's reset, so one binary can ask the same questions twice on a different mount.
inline void reset_for_test() {
    stop_worker();
    Counters& k = c();
    k.asked.store(0); k.groups.store(0); k.promoted.store(0); k.refused.store(0); k.refused_crc.store(0);
    k.refused_disk.store(0); k.refused_cap.store(0); k.skipped.store(0); k.retried.store(0); k.evicted.store(0);
    k.dropped.store(0); k.republished.store(0); k.rows.store(0); k.bytes.store(0); k.evicted_bytes.store(0);
    k.platter_banks.store(0); k.platter_bytes.store(0); k.ms.store(0);
    for (int k2 = 0; k2 < kJobs; ++k2) {
        Job& j = job_book()[(std::size_t) k2];
        j.key.store(0); j.stamp.store(0); j.first_ms.store(0); j.asks.store(0); j.cool_ms.store(0);
        j.fails.store(0); j.state.store(Idle);
    }
    clock_book().clear();
    l4cat::refuse_hook_slot().store(nullptr, std::memory_order_release);
    republish_slot().store(nullptr, std::memory_order_release);
}

}  // namespace l4stage
}  // namespace fnx
