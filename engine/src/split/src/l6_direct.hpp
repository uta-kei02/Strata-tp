//  Step 6a: the mother ship's experts read where they actually sleep -- out of the GGUF that holds them, through a
//  virtual bank table built from its own header, with no 128 MiB copy made first
//  (docs/step6_idle_quant_and_heterogeneous_routing_design.md 3.3, 3.5, 4.1, 7.1).
//
//  Step 5 moved whole `.bank128` files between the platter and the working drive, and every one of those files was
//  cut by hand before the engine ever saw it. Step 6a is the same discipline applied to the bytes nobody has cut:
//
//    - a GGUF's expert row is three extents (a slice of gate, the same slice of up, a slice of down), so a bank of
//      experts is not one range of one file; the table resolves `(layer, expert) -> [(shard, offset, length)]` and
//      answers the bytes through lock-free `pread` exactly the way src/l4_bank.hpp answers a cut bank;
//    - a bank is still 128 MiB. The unit the tier was designed around does not change because the source is a GGUF:
//      experts are grouped into 128 MiB *virtual* banks, and those virtual banks -- not the file -- are what a
//      seat, a cut and a ledger entry name;
//    - an L3 seat pool holds the hottest of those banks in host RAM, one 128 MiB unit at a time, under a cap that is
//      never exceeded and never grown by waiting. A seat that is pushed out is *dropped*, not written back: the
//      original still holds every byte, which is what makes the pool cheap enough for a 16 GB host;
//    - a GGUF that sleeps on a platter is still refused on a decode (src/tier_catalog.hpp:116-126, unmodified), and
//      the refusal turns into a *cut*: 128 MiB of experts gathered into a real `.bank128` with a real `.idx` on the
//      working drive, the ledger rewritten behind its own `.lock`, and the generation turned over by Step 5a's
//      reload. From the next window on those rows answer off the fast tier.
//
//  Three doors, all of them shut by default (design 7.1), and the second one is Step 4a's:
//
//    FNX_L6_DIRECT           the virtual table, the seat pool and the read path.
//    FNX_L6_CUT              the platter -> working-drive cut behind a refusal.
//    FNX_L4_CATALOG          the ledgers. With no table of assets there is no GGUF asset to resolve, and this
//                            header has nothing to say to a run that has none.
//
//  Off -- and in every run that has ever booted -- this is zero thread, zero allocation, zero descriptor, zero
//  byte read off any drive and zero line printed. The three figures a Gate C can check that with are a thread
//  count, a directory listing and the absence of the word `l6direct:` in the engine's own log.
//
//  Two sub-knobs default to the shape Step 5c chose, and are unreachable behind a shut door: the platter side of a
//  read hands its pages straight back (`FNX_L6_DIRECT_DRAIN`, default 1) and the copy pauses at a chunk boundary
//  while a window is answering tokens (`FNX_L6_DIRECT_GATE_MAX_WAIT_MS`, default 20,000 ms). Neither invents a new
//  witness: the phase this header reads is the one src/l4_stage.hpp:328-339 publishes.
//
//  What Step 6a does *not* do, said plainly: it does not move the engine's own decode onto this road (that switch
//  is Step 6c, and it needs the memory figures measured first), it does not quantize anything (Step 6b), and it
//  does not touch a `.cu` file. The table answers, the seats hold, the cut lands a bank a ledger can name.
#pragma once

#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <algorithm>
#include <atomic>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include <fcntl.h>
#include <sys/file.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <unistd.h>

#include "bank128.hpp"
#include "l4_bank.hpp"
#include "l4_catalog.hpp"
#include "l4_stage.hpp"
#include "tier_catalog.hpp"

// The C library's own view of the environment, declared where the C library declares it: an `extern` written inside
// a namespace here would name a variable of this namespace's own, and the link would fail. This header is host-only
// and POSIX-only already -- pread, posix_fadvise and flock are all in it.
extern "C" {
extern char** environ;
}

namespace fnx {
namespace l6direct {

namespace book = fnx::bank128;
namespace l4bank = fnx::l4bank;
namespace l4cat = fnx::l4cat;
namespace l4stage = fnx::l4stage;
namespace tier = fnx::tier;

// ------------------------------------------------------------------ the doors (design 7.1)
// Pointers read once per process, the way src/l4_catalog.hpp:66 and src/l4_stage.hpp:100 hold theirs: an operator
// editing the environment mid-run is a restart, and a function-local std::string here would be a static with a
// destructor on a path the loader has opinions about.
inline const char* direct_knob() {
    static const char* p = std::getenv("FNX_L6_DIRECT");
    return p ? p : "";
}

inline const char* cut_knob() {
    static const char* p = std::getenv("FNX_L6_CUT");
    return p ? p : "";
}

// The double door. Without a ledger there is no asset to resolve, so both halves answer on one environment read.
inline bool direct_armed() {
    static const int v = l4cat::word_on(direct_knob()) ? 1 : 0;
    return v != 0 && l4cat::armed();
}

inline bool cut_armed() {
    static const int v = l4cat::word_on(cut_knob()) ? 1 : 0;
    return v != 0 && l4cat::armed();
}

// How much host RAM the seat pool may hold, in mebibytes. Zero -- the default -- means no seats at all: the read
// path still answers (a decode that wants one expert does not need a seat), and nothing is ever copied into RAM to
// keep. The cap is a ceiling and not a reservation: the pool allocates a seat when a bank is filled and frees it
// when the LRU pushes it out, so a run that never asks costs the pool nothing.
inline unsigned long long l3_cap_bytes() {
    const char* p = std::getenv("FNX_L6_DIRECT_L3_MIB");
    if (!p || !*p) return 0;
    char* end = nullptr;
    const long long v = std::strtoll(p, &end, 10);
    if (end == p || v <= 0) return 0;
    const long long mib = 1LL << 20;
    return (unsigned long long) v * mib;
}

// What one idle tick is allowed to move: mebibytes of gathered reads, seats filled and cuts. 128 MiB -- the default
// -- is one bank, which is the largest thing this header can do in one go anyway; a desk run that wants the idle
// window to fill faster asks for more and gets several banks per tick.
inline unsigned long long fill_cap_bytes() {
    const char* p = std::getenv("FNX_L6_DIRECT_FILL_MIB");
    if (!p || !*p) return 128ULL << 20;
    char* end = nullptr;
    const long long v = std::strtoll(p, &end, 10);
    if (end == p || v <= 0) return 128ULL << 20;
    const unsigned long long got = (unsigned long long) v * (1ULL << 20);
    return got > (16ULL << 30) ? (16ULL << 30) : got;
}

// The platter side hands its pages back as they go past, exactly the way Step 5c does for a promoted bank
// (src/l4_stage.hpp:379-388): one bank of gathered reads is 128 MiB of clean page cache that the kernel will only
// give up by taking something else's pages, and on this box "something else" is the engine's own resident weights.
// The working-drive side is never dropped here: those pages are the reason the read happened.
inline bool drain_armed() {
    const char* p = std::getenv("FNX_L6_DIRECT_DRAIN");
    if (!p) return true;   // absent means the design's default, and the default is the measured one
    return l4cat::word_on(p);
}

// The phase gate's ceiling. Same shape and same step as Step 5c's (src/l4_stage.hpp:353-379): a pause is 20 ms, the
// ceiling is per group rather than per chunk, and past the ceiling the copy goes on rather than starve.
inline long long gate_max_wait_ms() {
    const char* p = std::getenv("FNX_L6_DIRECT_GATE_MAX_WAIT_MS");
    if (!p || !*p) return 20000;
    char* end = nullptr;
    const long long v = std::strtoll(p, &end, 10);
    if (end == p || v < 0) return 20000;
    return v > 3600000 ? 3600000 : v;
}

// The gather's stride. 1 MiB is what Step 5b's copy uses (src/l4_stage.hpp:312) and what the phase gate steps on,
// so a 128 MiB bank crosses the gate a hundred and twenty-eight times and a pause is never longer than one piece.
inline constexpr std::size_t kPiece = 1u << 20;

// The drain's stride, and Step 5c's (src/l4_stage.hpp:11.2): an advise per 16 MiB is what the drive's own readahead
// is already batching, and an advise per 1 MiB is a syscall per piece on a path that is trying to be quick.
inline constexpr unsigned long long kDrainSlice = 16ULL << 20;

// How many banks it takes to seat before one `fill:` line is printed. The seat fills happen in the idle tick, which
// is also where a long quiet hour can gather a few dozen banks -- one line per bank would be 20 KiB of log an hour,
// and one line at the end of the walk would not say when the bytes moved. Four is the middle: one line per half
// GiB gathered. A runner that wants every bank asks for one.
inline int log_every_seatings() {
    const char* p = std::getenv("FNX_L6_DIRECT_LOG_EVERY");
    if (!p || !*p) return 4;
    char* end = nullptr;
    const long long v = std::strtoll(p, &end, 10);
    if (end == p || v <= 0) return 4;
    return v > 1000000 ? 1000000 : (int) v;
}

// ------------------------------------------------------------------ the counters
// One struct, one instance, all relaxed. The line below is the only reader that prints them; a test reads them
// directly. None of them is on the engine's answer path, and none of them exists at all while the door is shut.
struct Counters {
    std::atomic<int> tables{0};            // GGUF originals this process built a virtual table for
    std::atomic<int> experts{0};           // ... and the experts those tables resolve
    std::atomic<int> banks{0};             // ... and the 128 MiB virtual banks they are grouped into
    std::atomic<int> refused_shape{0};     // a header this build cannot turn into experts
    std::atomic<int> reads_expert{0};      // one expert answered by pread
    std::atomic<int> reads_bank{0};        // one whole virtual bank answered by pread
    std::atomic<unsigned long long> read_bytes{0};
    std::atomic<int> refused_route{0};     // a decode that asked for bytes sleeping on a platter
    std::atomic<int> seats_seated{0};      // banks that got a seat
    std::atomic<int> seats_freed{0};       // ... of which the pool gave back (writeback: never)
    std::atomic<int> seats_evicted{0};     // ... pushed out by a newer bank while refs had come down
    std::atomic<int> seats_pinned{0};      // a fill refused because every seat was still being read
    std::atomic<int> seats_oversized{0};   // a bank bigger than one seat, which is a refusal and not a split
    std::atomic<unsigned long long> seats_bytes{0};     // bytes charged against the cap right now
    std::atomic<unsigned long long> seat_copy_bytes{0};  // ... and the bytes it ever moved into RAM
    std::atomic<int> writebacks{0};        // 6a never writes a seat back; the number is the proof
    std::atomic<int> drained_calls{0};     // posix_fadvise(DONTNEED) against a source
    std::atomic<unsigned long long> drained_bytes{0};
    std::atomic<int> gated{0};             // piece boundaries held by the phase gate
    std::atomic<long long> gate_ms{0};     // ... and the milliseconds they slept
    std::atomic<int> cut_asked{0};         // refusals that became a cut ask
    std::atomic<int> cut_made{0};          // ... of which a bank and an index landed
    std::atomic<int> cut_refused{0};       // ... and which a drive or a check refused
    std::atomic<int> cut_dropped{0};       // the ask book was full and this key was the coldest in it
    std::atomic<int> cut_requeued{0};      // a key that failed and is worth asking again later
    std::atomic<unsigned long long> cut_bytes{0};
    std::atomic<int> republished{0};       // generations the cuts turned over
    std::atomic<long long> ms{0};          // milliseconds spent gathering, cutting and seating
};

inline Counters& c() {
    static Counters k;
    return k;
}

// The clock every cooldown and LRU figure is measured against. The engine has no other clock this header may touch,
// and a hot path that stamped "last seen" would be a hot path that writes, so what this file remembers is only when
// *this* process did the work -- the same concession src/l4_stage.hpp:1030 makes for its eviction clock.
inline long long now_ms() {
    return (long long) std::chrono::duration_cast<std::chrono::milliseconds>(
               std::chrono::steady_clock::now().time_since_epoch()).count();
}

// ------------------------------------------------------------------ the phase gate, on 5c's witness
// Not a second witness: this reads the one src/l4_stage.hpp:328-339 publishes and never writes it. -1 means nobody
// has told this process what phase it is in -- a desk run, a tool, a front end that is not tools/sfnx.cpp -- and an
// unknown phase is never waited on, because a copy that waits for a witness nobody publishes never finishes.
struct GateNote {
    unsigned long long pieces = 0;   // boundaries this gather has crossed
    long long spent_ms = 0;          // ... and the milliseconds the gate has taken on its behalf
};

inline long long gate_pause(GateNote& gn) {
    if (l4stage::phase_now() != l4stage::kPhaseHot) return 0;
    ++gn.pieces;
    if (gn.spent_ms >= gate_max_wait_ms()) return 0;   // late beats never
    std::this_thread::sleep_for(std::chrono::milliseconds(l4stage::kGateStepMs));
    gn.spent_ms += l4stage::kGateStepMs;
    c().gated.fetch_add(1, std::memory_order_relaxed);
    c().gate_ms.fetch_add(l4stage::kGateStepMs, std::memory_order_relaxed);
    return l4stage::kGateStepMs;
}

// ------------------------------------------------------------------ the ggml types a GGUF names
// The same (block, bytes) pairs src/gguf.cpp:49-73 spells out, kept here because this header must not need the
// loader: gguf.cpp throws on a type it does not know, and a table that throws on a drive answer is a table that
// answers nothing. tools/l6_direct_test.cpp pins every row of this table against the numbers in src/gguf.cpp, so
// a second opinion cannot drift. A type not listed is a refusal, not a guess.
inline bool ggml_shape(uint32_t t, int& block, int& bytes) {
    switch (t) {
        case 0: block = 1;   bytes = 4;   return true;   // F32
        case 1: block = 1;   bytes = 2;   return true;   // F16
        case 2: block = 32;  bytes = 18;  return true;   // Q4_0
        case 3: block = 32;  bytes = 20;  return true;   // Q4_1
        case 6: block = 32;  bytes = 22;  return true;   // Q5_0
        case 7: block = 32;  bytes = 24;  return true;   // Q5_1
        case 8: block = 32;  bytes = 34;  return true;   // Q8_0
        case 9: block = 32;  bytes = 36;  return true;   // Q8_1
        case 10: block = 256; bytes = 84; return true;   // Q2_K
        case 11: block = 256; bytes = 110; return true;  // Q3_K
        case 12: block = 256; bytes = 144; return true;  // Q4_K
        case 13: block = 256; bytes = 176; return true;  // Q5_K
        case 14: block = 256; bytes = 210; return true;  // Q6_K
        case 18: block = 256; bytes = 98;  return true;  // IQ3_XXS
        case 20: block = 32;  bytes = 18;  return true;  // IQ4_NL
        case 21: block = 256; bytes = 110; return true;  // IQ3_S
        case 22: block = 256; bytes = 82;  return true;  // IQ2_S
        case 23: block = 256; bytes = 136; return true;  // IQ4_XS
        case 30: block = 1;   bytes = 2;   return true;  // BF16
        case 42: block = 64;  bytes = 18;  return true;  // Q2_0 (Strata's own)
        default: return false;
    }
}

// The name a bank index's `dtype` / `quant` field carries (src/bank_split.hpp:2454 spells a row's dtype "f32" and
// its quant after the tensor type, and src/l5_stage fixtures use the same lowercase spelling).
inline std::string ggml_name(uint32_t t) {
    switch (t) {
        case 0: return "f32";
        case 1: return "f16";
        case 2: return "q4_0";
        case 3: return "q4_1";
        case 6: return "q5_0";
        case 7: return "q5_1";
        case 8: return "q8_0";
        case 9: return "q8_1";
        case 10: return "q2_k";
        case 11: return "q3_k";
        case 12: return "q4_k";
        case 13: return "q5_k";
        case 14: return "q6_k";
        case 18: return "iq3_xxs";
        case 20: return "iq4_nl";
        case 21: return "iq3_s";
        case 22: return "iq2_s";
        case 23: return "iq4_xs";
        case 30: return "bf16";
        case 42: return "q2_0";
        default: return "unknown";
    }
}

// A GGUF metadata value's width, by the same numbering src/gguf.cpp:100-108 uses.
inline int ggml_scalar_size(uint32_t t) {
    switch (t) {
        case 0: case 1: case 7: return 1;
        case 2: case 3: return 2;
        case 4: case 5: case 6: return 4;
        case 10: case 11: case 12: return 8;
        default: return -1;
    }
}

// ------------------------------------------------------------------ a cursor over bytes already read
// Answers bool plus a sentence, and says separately whether it ran out of buffer: a GGUF header is a few megabytes
// of a file nobody has measured yet, so "read me again with a bigger buffer" is a normal answer and not an error.
struct Cur {
    const unsigned char* p = nullptr;
    const unsigned char* end = nullptr;
    bool out_of_buffer = false;

    template <typename T>
    bool get(T& v) {
        if ((unsigned long long)(end - p) < sizeof(T)) { out_of_buffer = true; return false; }
        std::memcpy(&v, p, sizeof(T));
        p += sizeof(T);
        return true;
    }
    bool skip(unsigned long long n) {
        if ((unsigned long long)(end - p) < n) { out_of_buffer = true; return false; }
        p += n;
        return true;
    }
    bool str(std::string& out) {
        unsigned long long n = 0;
        if (!get<unsigned long long>(n)) return false;
        if ((unsigned long long)(end - p) < n) { out_of_buffer = true; return false; }
        out.assign((const char*) p, (std::size_t) n);
        p += (std::size_t) n;
        return true;
    }
};

// ------------------------------------------------------------------ one expert, as three extents
// The row the loader has always sliced (src/expert_fill.hpp:63-95 spells the same three spans for a mapping): one
// slice of gate, the same slice of up, and the down matrix's rows. This table names whole expert matrices, which is
// what a bank row is, so each extent is one contiguous range of one shard.
struct Extent {
    int shard = -1;
    unsigned long long off = 0;
    unsigned long long bytes = 0;
    uint32_t type = 0;
};

struct Expert {
    long long ordinal = -1;        // 0 .. experts-1, in (layer, expert) order
    long long row = -1;            // the absolute row this expert answers: layer * nexp + expert
    long long layer = 0;
    long long expert_in_layer = 0;
    Extent e[3];                   // gate, up, down
    unsigned long long bytes = 0;  // the three extents together, and one bank row's length
    uint32_t type = 0;             // the ggml type all three carry (a mismatch is a refusal)
};

struct VBank {
    long long index = -1;
    long long first_expert = -1;   // ordinal of the first expert in it
    int experts = 0;
    long long first_row = -1;      // and the absolute row that first expert answers
    unsigned long long payload = 0;  // the bytes the rows hold; the tail to 128 MiB is padding
};

// The tensor facts a GGUF header states, defined beside the header reader below. A member of the
// table's loader, and nothing else: after the experts are built, no name of a tensor is kept.
struct TensorInfo;

// The one line, defined below: cut_one() reports through it, and a header that defines its users
// before it is the kind of file a reader stops reading.
inline void say(const char* what, bool ok, const std::string& detail, const std::string& why,
                long long ms, unsigned long long from_gen, unsigned long long to_gen);

// ------------------------------------------------------------------ the virtual bank table
// Read-only after load(). Two things mutate afterwards, both atomic and both deliberate: the shard descriptors
// (opened once, on the first read that needs one) and the counters above. A reader needs no lock for either, which
// is the same reason src/l4_bank.hpp:1337-1393's adopt() and the fill's pread can run side by side.
class Table {
public:
    enum : int { kMaxShards = 16 };

    Table() {
        for (int k = 0; k < kMaxShards; ++k) fd_[k].store(-1);
    }
    Table(const Table&) = delete;
    Table& operator=(const Table&) = delete;
    ~Table() { close_fds(); }

    // Parse one GGUF (and its `-NNNNN-of-NNNNN` siblings, the way src/gguf.cpp:269 does for the loader) and build
    // the experts and the virtual banks. Everything it reads is header: the KV block and the tensor information,
    // 5.5-10.5 MiB on the three models this design was measured against (design 2.1). No tensor body is read here.
    bool load(const std::string& path, std::string& err);

    // The table's own loader half: what the headers said, turned into experts and virtual banks. Split out so
    // load() stays one story -- pieces, headers, experts -- and this half stays one arithmetic.
    bool build_experts(const std::map<std::string, long long>& ints, const std::map<std::string, std::string>& strs,
                       const std::map<std::string, TensorInfo>& by_name, std::string& err);

    bool ok() const { return ok_; }
    const std::string& why() const { return why_; }
    const std::string& model_id() const { return model_id_; }
    const std::string& path(int shard) const { return shards_[(std::size_t) shard].path; }
    int shard_count() const { return (int) shards_.size(); }
    long long nl() const { return nl_; }
    long long nexp() const { return nexp_; }
    long long expert_count() const { return (long long) ex_.size(); }
    long long bank_count() const { return (long long) bk_.size(); }
    unsigned long long stamp() const { return stamp_; }
    const Expert* expert(long long ordinal) const {
        if (ordinal < 0 || (std::size_t) ordinal >= ex_.size()) return nullptr;
        return &ex_[(std::size_t) ordinal];
    }
    const VBank* bank(long long index) const {
        if (index < 0 || (std::size_t) index >= bk_.size()) return nullptr;
        return &bk_[(std::size_t) index];
    }
    // The bank an expert sits in, and the expert a row answers. Both are numbers the table already holds.
    long long bank_of_expert(long long ordinal) const;
    long long expert_of_row(long long row) const;

    // One descriptor per shard, opened the first time a byte of it is wanted. A descriptor that cannot be opened is
    // a refusal the caller sees; it is not retried per byte, and it is never cached as "opened".
    int fd_of(int shard) const;
    void close_fds() const;

    // Answer one expert's bytes, or one whole virtual bank's. `dst` has to hold what the table says they are; the
    // read goes piece by piece so the phase gate can step between pieces, folds CRC-64/XZ on the way past, and
    // hands the source's pages back as it goes. Nothing here takes a lock: the kernel decides what concurrent
    // positional reads of one descriptor look like, and they are reads.
    bool read_expert(long long ordinal, unsigned char* dst, std::string& err,
                     unsigned long long* crc_out = nullptr) const;
    bool read_bank(long long index, unsigned char* dst, std::string& err,
                   unsigned long long* crc_out = nullptr) const;

    // The gather src/bank128.hpp:1662 asks for: build_bank() calls read() with a row id and exactly that row's
    // bytes, and the source record stays the original GGUF (invalidation is measured against the model, not against
    // whatever this file happened to stage).
    struct GatherCtx {
        const Table* table = nullptr;
        long long vbank = -1;
    };
    static bool gather_read(const void* handle, long long row_id, char* dst, std::size_t n);

private:
    struct ShardInfo {
        std::string path;
        unsigned long long size = 0;
    };
    bool refuse(const std::string& m);

    std::vector<ShardInfo> shards_;
    mutable std::atomic<int> fd_[kMaxShards];   // lazy descriptors: a const table may still open a shard it has not read
    std::vector<Expert> ex_;
    std::vector<VBank> bk_;
    std::string model_id_;
    std::string first_path_;
    long long nl_ = 0;
    long long nexp_ = 0;
    unsigned long long stamp_ = 0;
    bool ok_ = false;
    std::string why_;
};

inline bool phase_unknown_or_quiet() { return l4stage::phase_now() != l4stage::kPhaseHot; }

// ------------------------------------------------------------------ what a shard is worth to a read
inline int Table::fd_of(int shard) const {
    if (shard < 0 || shard >= kMaxShards || (std::size_t) shard >= shards_.size()) return -1;
    int got = fd_[shard].load(std::memory_order_acquire);
    if (got >= 0) return got;
    const int fresh = ::open(shards_[(std::size_t) shard].path.c_str(), O_RDONLY | O_CLOEXEC);
    if (fresh < 0) return -1;
    int expected = -1;
    if (fd_[shard].compare_exchange_strong(expected, fresh, std::memory_order_acq_rel)) return fresh;
    ::close(fresh);          // another thread got there first; its descriptor is the one every read uses
    return expected;
}

inline void Table::close_fds() const {
    for (int k = 0; k < kMaxShards; ++k) {
        const int got = fd_[k].exchange(-1, std::memory_order_acq_rel);
        if (got >= 0) ::close(got);
    }
}

// One contiguous extent, in pieces, with the phase gate stepping between them and the source's pages handed back as
// they go. `at` is the running byte within the extent, so a resume after a pause is a resume and not a restart.
inline bool read_extent(int fd, const Extent& ex, unsigned char* dst, unsigned long long* crc,
                        GateNote& gn, std::string& err) {
    unsigned long long done = 0;
    unsigned long long drained_from = 0;
    while (done < ex.bytes) {
        const std::size_t want = (std::size_t) ((ex.bytes - done < kPiece) ? (ex.bytes - done) : kPiece);
        unsigned char* at = dst + done;
        std::size_t got = 0;
        while (got < want) {
            const ssize_t r = ::pread(fd, at + got, want - got, (off_t) (ex.off + done + got));
            if (r < 0) {
                if (errno == EINTR) continue;
                err = "cannot read byte " + std::to_string(ex.off + done + got) + ": " + std::strerror(errno);
                return false;
            }
            if (r == 0) {
                err = "the source ran out at byte " + std::to_string(ex.off + done + got);
                return false;
            }
            got += (std::size_t) r;
        }
        if (crc) *crc = book::crc64_xz(at, want, *crc);
        done += want;
        // The platter (or the drive) gets its pages back in 16 MiB runs, not per piece: same stride Step 5c settled
        // on, for the same reason. Only whole runs are handed back, so the tail of a bank is advised once at the end.
        if (drain_armed() && ex.bytes - drained_from >= kDrainSlice) {
            const unsigned long long n = ex.bytes - drained_from;
            if (::posix_fadvise(fd, (off_t) (ex.off + drained_from), (off_t) n, POSIX_FADV_DONTNEED) == 0) {
                c().drained_calls.fetch_add(1, std::memory_order_relaxed);
                c().drained_bytes.fetch_add(n, std::memory_order_relaxed);
            }
            drained_from += n;
        }
        gate_pause(gn);
    }
    if (drain_armed() && ex.bytes > drained_from) {
        const unsigned long long n = ex.bytes - drained_from;
        if (::posix_fadvise(fd, (off_t) (ex.off + drained_from), (off_t) n, POSIX_FADV_DONTNEED) == 0) {
            c().drained_calls.fetch_add(1, std::memory_order_relaxed);
            c().drained_bytes.fetch_add(n, std::memory_order_relaxed);
        }
    }
    return true;
}

inline bool Table::read_expert(long long ordinal, unsigned char* dst, std::string& err,
                               unsigned long long* crc_out) const {
    err.clear();
    if (!ok_) {
        err = "this table is not open";
        return false;
    }
    const Expert* x = expert(ordinal);
    if (!x) {
        err = "expert " + std::to_string(ordinal) + " is not in this table";
        return false;
    }
    if (!dst) {
        err = "expert " + std::to_string(ordinal) + " has no buffer to answer into";
        return false;
    }
    unsigned long long crc = 0;
    unsigned long long* fold = crc_out ? &crc : nullptr;
    GateNote gn;
    const long long t0 = now_ms();
    for (int k = 0; k < 3; ++k) {
        const int fd = fd_of(x->e[k].shard);
        if (fd < 0) {
            err = "shard " + std::to_string(k) + " of expert " + std::to_string(ordinal) + " cannot be opened";
            return false;
        }
        if (!read_extent(fd, x->e[k], dst + (k == 0 ? 0 : (x->e[0].bytes + (k == 1 ? 0 : x->e[1].bytes))), fold, gn, err))
            return false;
    }
    if (crc_out) *crc_out = crc;
    c().reads_expert.fetch_add(1, std::memory_order_relaxed);
    c().read_bytes.fetch_add(x->bytes, std::memory_order_relaxed);
    c().ms.fetch_add(now_ms() - t0, std::memory_order_relaxed);
    return true;
}

inline bool Table::read_bank(long long index, unsigned char* dst, std::string& err,
                             unsigned long long* crc_out) const {
    err.clear();
    if (!ok_) {
        err = "this table is not open";
        return false;
    }
    const VBank* b = bank(index);
    if (!b) {
        err = "virtual bank " + std::to_string(index) + " is not in this table";
        return false;
    }
    if (!dst) {
        err = "virtual bank " + std::to_string(index) + " has no buffer to answer into";
        return false;
    }
    unsigned long long crc = 0;
    unsigned long long* fold = crc_out ? &crc : nullptr;
    GateNote gn;
    const long long t0 = now_ms();
    unsigned long long at = 0;
    for (int q = 0; q < b->experts; ++q) {
        const Expert* x = expert(b->first_expert + q);
        if (!x) {
            err = "virtual bank " + std::to_string(index) + " names an expert this table dropped";
            return false;
        }
        for (int k = 0; k < 3; ++k) {
            const int fd = fd_of(x->e[k].shard);
            if (fd < 0) {
                err = "shard " + std::to_string(k) + " of expert " + std::to_string(x->ordinal) + " cannot be opened";
                return false;
            }
            if (!read_extent(fd, x->e[k], dst + at, fold, gn, err)) return false;
            at += x->e[k].bytes;
        }
    }
    if (at != b->payload) {
        err = "virtual bank " + std::to_string(index) + " answered " + std::to_string(at) +
              " bytes and its table says " + std::to_string(b->payload);
        return false;
    }
    if (crc_out) *crc_out = crc;
    c().reads_bank.fetch_add(1, std::memory_order_relaxed);
    c().read_bytes.fetch_add(b->payload, std::memory_order_relaxed);
    c().ms.fetch_add(now_ms() - t0, std::memory_order_relaxed);
    return true;
}

inline long long Table::bank_of_expert(long long ordinal) const {
    const Expert* x = expert(ordinal);
    if (!x) return -1;
    for (std::size_t k = 0; k < bk_.size(); ++k) {
        const VBank& b = bk_[k];
        if (ordinal >= b.first_expert && ordinal < b.first_expert + b.experts) return (long long) k;
    }
    return -1;
}

inline long long Table::expert_of_row(long long row) const {
    if (row < 0) return -1;
    for (std::size_t k = 0; k < ex_.size(); ++k)
        if (ex_[k].row == row) return (long long) k;
    return -1;
}

inline bool Table::gather_read(const void* handle, long long row_id, char* dst, std::size_t n) {
    const GatherCtx* g = (const GatherCtx*) handle;
    if (!g || !g->table) return false;
    const VBank* b = g->table->bank(g->vbank);
    if (!b) return false;
    // The row id is the absolute row; the bank holds experts [first, first+experts) answering rows
    // [first_row, first_row+experts). One subtraction, and the rest is the ordinary three-extent read.
    const long long q = row_id - b->first_row;
    if (q < 0 || q >= b->experts) return false;
    const Expert* x = g->table->expert(b->first_expert + q);
    if (!x || x->bytes != n) return false;
    std::string err;
    return g->table->read_expert(x->ordinal, (unsigned char*) dst, err, nullptr);
}

// ------------------------------------------------------------------ the L3 seat pool
// A seat is one 128 MiB virtual bank held in host RAM. Three rules make it cheap enough for a 16 GB host, and all
// three are measured by tools/l6_direct_test.cpp rather than asserted:
//
//   1. the cap is a ceiling. A fill that would cross it pushes the coldest seat out first, and a fill that cannot
//      (every seat is being read right now) is a refusal, never a wait and never a growth;
//   2. an evicted seat is dropped, never written back. The bytes in a seat are a copy of a GGUF that still holds
//      them, so the writeback count is zero by construction -- and the counter is there so a Gate C can prove it;
//   3. a seat with a reader in it is not a candidate. The two-phase shape Step 5c uses for files (unseat first,
//      free when the last reference comes down) is used here for memory: `retired` is the unseating, and the free
//      happens in reap() when refs reaches zero. Nothing can pull the bytes out from under a read.
struct Seat {
    unsigned char* mem = nullptr;         // the bank's payload, allocated by the fill and freed by the reap
    long long table = -1;                 // which table it came from
    long long vbank = -1;                 // ... and which virtual bank of it; -1 is an empty seat
    unsigned long long stamp = 0;         // the table stamp the bytes were read under
    unsigned long long crc = 0;           // CRC-64/XZ of the payload, folded once, at the moment it landed
    unsigned long long payload = 0;
    long long filled_ms = 0;              // the LRU clock: when this process put these bytes here
    std::atomic<int> refs{0};             // readers inside
    std::atomic<bool> filling{false};     // bytes on their way, seat claimed but not yet answerable
    std::atomic<bool> retired{false};     // unseated: the next reader looks elsewhere, the reap waits for refs
};

// The guard a reader holds. Construction is under the pool's mutex by whoever looked the seat up; the destructor is
// the reference coming down, which is the only thing that decides when a retired seat may die.
struct Guard {
    Seat* s = nullptr;
    Guard() = default;
    explicit Guard(Seat* p) : s(p) {}
    Guard(const Guard&) = delete;
    Guard& operator=(const Guard&) = delete;
    Guard(Guard&& o) noexcept : s(o.s) { o.s = nullptr; }
    Guard& operator=(Guard&& o) noexcept {
        if (this != &o) { reset(); s = o.s; o.s = nullptr; }
        return *this;
    }
    ~Guard() { reset(); }
    void reset() {
        if (!s) return;
        s->refs.fetch_sub(1, std::memory_order_acq_rel);
        s = nullptr;
    }
    bool ok() const { return s != nullptr; }
    const unsigned char* data() const { return s ? s->mem : nullptr; }
    unsigned long long bytes() const { return s ? s->payload : 0; }
    unsigned long long crc() const { return s ? s->crc : 0; }
    long long vbank() const { return s ? s->vbank : -1; }
};

struct Pool {
    std::mutex mu;                     // the seat table only. Never held across a read or a malloc.
    std::unique_ptr<Seat[]> seats;
    int n_seats = 0;
    bool opened = false;
    unsigned long long cap = 0, charged = 0;
};

inline Pool& pool() {
    static Pool p;
    return p;
}

// The seat array, which is bookkeeping and not payload: cap / 128 MiB entries, no bank bytes yet. Called once, from
// boot_report(), behind the door. A cap that is not a whole multiple of 128 MiB floors down, because a seat that is
// half a bank is a second unit nobody named.
inline bool pool_open(std::string& err) {
    Pool& P = pool();
    std::lock_guard<std::mutex> g(P.mu);
    if (P.opened) return true;
    const unsigned long long cap = l3_cap_bytes();
    if (cap == 0) {
        err.clear();
        return true;    // no seats: the read path answers, and nothing is ever kept
    }
    const int n = (int) (cap / book::BANK_BYTES);
    if (n <= 0) {
        err = "FNX_L6_DIRECT_L3_MIB is below one 128 MiB seat";
        return false;
    }
    P.seats.reset(new Seat[n]);
    for (int k = 0; k < n; ++k) {
        P.seats[k].refs.store(0);
        P.seats[k].filling.store(false);
        P.seats[k].retired.store(false);
    }
    P.n_seats = n;
    P.cap = (unsigned long long) n * book::BANK_BYTES;
    P.opened = true;
    err.clear();
    return true;
}

inline int pool_seat_count() {
    Pool& P = pool();
    std::lock_guard<std::mutex> g(P.mu);
    int n = 0;
    for (int k = 0; k < P.n_seats; ++k)
        if (P.seats[k].mem && !P.seats[k].retired.load(std::memory_order_acquire)) ++n;
    return n;
}

// Free every retired seat whose references have come down. The free is a drop, and the writeback count stays where
// it was -- that is the whole point of the number.
inline int pool_reap() {
    Pool& P = pool();
    std::lock_guard<std::mutex> g(P.mu);
    int freed = 0;
    for (int k = 0; k < P.n_seats; ++k) {
        Seat& s = P.seats[k];
        if (!s.mem || !s.retired.load(std::memory_order_acquire)) continue;
        if (s.refs.load(std::memory_order_acquire) != 0) continue;
        std::free(s.mem);
        s.mem = nullptr;
        s.vbank = -1;
        s.table = -1;
        s.stamp = 0;
        s.crc = 0;
        P.charged -= s.payload;   // the ceiling is what is held, so the bytes come back with the seat
        s.payload = 0;
        s.filled_ms = 0;
        s.retired.store(false);
        ++freed;
    }
    if (freed) {
        c().seats_freed.fetch_add(freed, std::memory_order_relaxed);
        c().writebacks.fetch_add(0, std::memory_order_relaxed);   // never: the original still holds every byte
    }
    return freed;
}

// Take a bank out of service. The seat keeps its bytes until its last reader leaves, which is the same promise
// src/l4_bank.hpp:294-296 makes for a descriptor.
inline bool pool_retire(long long table, long long vbank) {
    Pool& P = pool();
    std::lock_guard<std::mutex> g(P.mu);
    for (int k = 0; k < P.n_seats; ++k) {
        Seat& s = P.seats[k];
        if (!s.mem || s.retired.load(std::memory_order_acquire)) continue;
        if (s.table != table || s.vbank != vbank) continue;
        s.retired.store(true, std::memory_order_release);
        return true;
    }
    return false;
}

// Look a bank up and hold it. A seat that is still filling answers "not there", which is the honest answer: the
// bytes are not readable yet, and a caller that wants them falls back to reading the original.
inline Guard pool_look(long long table, long long vbank) {
    Pool& P = pool();
    std::lock_guard<std::mutex> g(P.mu);
    for (int k = 0; k < P.n_seats; ++k) {
        Seat& s = P.seats[k];
        if (!s.mem || s.retired.load(std::memory_order_acquire)) continue;
        if (s.table != table || s.vbank != vbank) continue;
        if (s.filling.load(std::memory_order_acquire)) continue;
        s.refs.fetch_add(1, std::memory_order_acq_rel);
        return Guard(&s);
    }
    return Guard();
}

// Copy one virtual bank into a seat. The copy runs outside the mutex; the claim and the publish run inside it, so
// two threads cannot seat the same bank twice and no reader is ever held up by a drive.
inline bool pool_fill(long long table_idx, const Table& t, long long vbank, std::string& err) {
    err.clear();
    Pool& P = pool();
    const VBank* b = t.bank(vbank);
    if (!b) {
        err = "virtual bank " + std::to_string(vbank) + " is not in this table";
        return false;
    }
    if (b->payload > book::BANK_BYTES) {
        c().seats_oversized.fetch_add(1, std::memory_order_relaxed);
        err = "virtual bank " + std::to_string(vbank) + " is " + std::to_string(b->payload) +
              " bytes, which is more than one seat and cannot be split";
        return false;
    }
    Seat* mine = nullptr;
    {
        std::lock_guard<std::mutex> g(P.mu);
        if (!P.opened || P.n_seats <= 0) {
            err = "the seat pool is shut: FNX_L6_DIRECT_L3_MIB names no seats";
            return false;
        }
        for (int k = 0; k < P.n_seats; ++k) {
            const Seat& s = P.seats[k];
            if (s.retired.load(std::memory_order_acquire)) continue;
            if (s.table != table_idx || s.vbank != vbank) continue;
            // Claimed or seated, the answer is the same: this bank is in service in this pool. A seat whose bytes are
            // on their way carries no `mem` yet, and a scan that looked only at `mem` would hand the *same* seat to a
            // second filler -- two buffers in one seat, one of them never freed, and a charge counted twice.
            if (!s.mem && !s.filling.load(std::memory_order_acquire)) continue;
            return true;
        }
        // A free seat first -- one nobody has claimed either. `charged` is the pool's own figure, so the ceiling is
        // measured against what is really held rather than against what the cap suggested at boot.
        for (int k = 0; k < P.n_seats; ++k) {
            Seat& s = P.seats[k];
            if (s.mem) continue;
            if (s.filling.load(std::memory_order_acquire)) continue;   // claimed above, published below
            mine = &s;
            break;
        }
        if (!mine) {
            // Push the coldest seat that is neither read nor filling, and give its bytes back the moment it is empty.
            long long coldest = -1;
            for (int k = 0; k < P.n_seats; ++k) {
                Seat& s = P.seats[k];
                if (!s.mem) continue;
                if (s.refs.load(std::memory_order_acquire) != 0) continue;
                if (s.filling.load(std::memory_order_acquire)) continue;
                if (coldest < 0 || s.filled_ms < P.seats[coldest].filled_ms) coldest = k;
            }
            if (coldest < 0) {
                c().seats_pinned.fetch_add(1, std::memory_order_relaxed);
                err = "every seat is being read, and the cap does not allow another one";
                return false;
            }
            Seat& s = P.seats[coldest];
            s.retired.store(true, std::memory_order_release);
            if (s.refs.load(std::memory_order_acquire) == 0) {
                std::free(s.mem);
                s.mem = nullptr;
                s.vbank = -1;
                s.table = -1;
                P.charged -= s.payload;   // ... and the ceiling comes down with it, or the cap counts bytes nobody holds
                s.payload = 0;
                s.retired.store(false);
                c().seats_freed.fetch_add(1, std::memory_order_relaxed);
            }
            c().seats_evicted.fetch_add(1, std::memory_order_relaxed);
            for (int k = 0; k < P.n_seats; ++k) {
                Seat& q = P.seats[k];
                if (q.mem) continue;
                // A seat with no bytes in it is not a free seat if somebody is mid-gather: taking it would put two
                // fillers in one seat, one charge counted twice, and the earlier gather's bytes under the later
                // one's (path, bank) -- the answer a reader would take for the wrong bank.
                if (q.filling.load(std::memory_order_acquire)) continue;
                mine = &q;
                break;
            }
            if (!mine) {
                err = "the coldest seat is still being read, and the cap does not allow another one";
                return false;
            }
        }
        // The charge is taken with the claim, not with the publish: a ceiling that is only applied afterwards is a
        // ceiling that one in-flight fill can walk past.
        if (P.charged + b->payload > P.cap) {
            err = "one more bank of " + std::to_string(b->payload >> 20) + " MiB would put the pool at " +
                  std::to_string((P.charged + b->payload) >> 20) + " MiB over a cap of " + std::to_string(P.cap >> 20);
            mine = nullptr;
            c().seats_pinned.fetch_add(1, std::memory_order_relaxed);
            return false;
        }
        mine->table = table_idx;
        mine->vbank = vbank;
        mine->stamp = t.stamp();
        mine->payload = b->payload;
        mine->filling.store(true, std::memory_order_release);
        P.charged += b->payload;
    }

    // Outside the lock: the allocation and the read. A bank is at most 128 MiB, so this is one malloc and one
    // gather -- and a failure has to put back exactly what the claim took.
    unsigned char* buf = (unsigned char*) std::malloc((std::size_t) b->payload);
    if (!buf) {
        std::lock_guard<std::mutex> g(P.mu);
        mine->filling.store(false, std::memory_order_release);
        mine->vbank = -1;
        P.charged -= b->payload;
        err = "no room in RAM for one more seat of " + std::to_string(b->payload >> 20) + " MiB";
        return false;
    }
    unsigned long long crc = 0;
    std::string rerr;
    if (!t.read_bank(vbank, buf, rerr, &crc)) {
        std::free(buf);
        std::lock_guard<std::mutex> g(P.mu);
        mine->filling.store(false, std::memory_order_release);
        mine->vbank = -1;
        P.charged -= b->payload;
        err = rerr;
        return false;
    }
    {
        std::lock_guard<std::mutex> g(P.mu);
        // The claim has to still be this fill's. Every hand that takes a seat -- the free scan, the coldest scan,
        // the eviction and the reap -- passes on `filling`, so a seat that is on its way has exactly one owner;
        // if that ever stops being true, these bytes are the wrong answer for whoever owns the seat now, and the
        // honest move is to drop them instead of publishing them.
        if (!mine->filling.load(std::memory_order_acquire) || mine->table != table_idx || mine->vbank != vbank ||
            mine->payload != b->payload) {
            std::free(buf);
            err = "the seat this fill was gathering into changed hands: " + std::to_string(table_idx) + "." +
                  std::to_string(vbank);
            return false;
        }
        mine->mem = buf;
        mine->crc = crc;
        mine->filled_ms = now_ms();
        mine->filling.store(false, std::memory_order_release);
    }
    c().seats_seated.fetch_add(1, std::memory_order_relaxed);
    c().seat_copy_bytes.fetch_add(b->payload, std::memory_order_relaxed);
    return true;
}

// ------------------------------------------------------------------ the table book
// One table per GGUF asset the ledgers name, plus the three numbers a cut has to carry back into the ledger it came
// from. Built once, behind the door, in boot_report(); read by every later fill and cut.
struct SourceAsset {
    std::string manifest_path;    // the ledger file a cut has to rewrite
    std::string path_knob;        // the GGUF original's own line, as the ledger spells it (${DIR}/file.gguf)
    std::string src_knob;         // the same file as a bare ${NAME}, which is the only shape an index may record
    std::string nvme_knob;        // where a cut bank is allowed to land (empty = nowhere, and a cut is refused)
    std::string model_id, family;
    unsigned char payload_class = 0;
    bool resident_default = false;
    unsigned char src_tier = tier::TierNvme;   // where the original sleeps, as its own ledger line says
    int shard_count = 1;
};

// The name an index records for the file its bytes came from. src/bank128.hpp:859 refuses anything but a bare
// ${NAME} there -- an absolute path in a bank index is a machine nobody else can read -- and a ledger asset spells
// its original `${DIR_KNOB}/file.gguf`, which is a *reference*, not that name. The production ledgers this design
// was measured against already carry the name beside the same file (gatec-l47's banks record
// ${ZB128_SRC_MOTHER} while the model's own line is ${ZB128_NVME}/...gguf), so 6a recovers it the only two honest
// ways and never guesses:
//
//   1. a bank of the same ledger that was already cut out of this file names it -- one small index read, and the
//      answer is a name somebody else has already had checked;
//   2. failing that, an environment entry whose value is exactly this file.
//
// Neither is a refusal with the file in the sentence, which is what an operator needs to fix it: a cut that invented
// a knob name would land a bank whose own invalidation rule cannot be evaluated by the next run.
inline std::string src_knob_for(const std::string& gguf_path, const tier::Manifest& man) {
    for (std::size_t k = 0; k < man.assets.size() && k < 8; ++k) {
        const tier::Asset& a = man.assets[k];
        if (a.is_gguf()) continue;
        std::string ipath, e;
        if (!a.index_path(ipath, e)) continue;
        book::Idx ix;
        if (!book::load_idx(ipath, ix, e)) continue;
        if (ix.source.path_knob.empty()) continue;
        std::string file, e2;
        if (!book::resolve_ref(ix.source.path_knob, file, e2)) continue;
        if (file == gguf_path) return ix.source.path_knob;
    }
    for (char** it = ::environ; it && *it; ++it) {   // the C library's own view, read once per asset at boot
        const char* eq = std::strchr(*it, '=');
        if (!eq || eq == *it) continue;
        if (std::strcmp(eq + 1, gguf_path.c_str()) != 0) continue;
        bool shape = true;
        for (const char* p = *it; p != eq; ++p) {
            const unsigned char c = (unsigned char) *p;
            const bool ok = (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') || c == '_' ||
                            (p != *it && c >= '0' && c <= '9');
            if (!ok) { shape = false; break; }
        }
        if (!shape) continue;
        return "${" + std::string(*it, (std::size_t) (eq - *it)) + "}";
    }
    return std::string();
}

struct Book {
    std::mutex mu;                            // the book only: never held across a read, a cut or a hook
    std::vector<std::unique_ptr<Table> > tables;
    std::vector<SourceAsset> src;
    std::vector<long long> cursor;            // the next virtual bank each table has not yet seated
    bool booted = false;
    long long booted_ms = 0;
    int shape_refused = 0;
    std::string last_why;
};

inline Book& book_state() {
    static Book b;
    return b;
}

// ------------------------------------------------------------------ the cut book
// Thirty-two records, one key per record, and a cooldown after a refusal: the same shape src/l4_stage.hpp:304-316
// settled for staging, because the problem is the same problem -- a hot route that asks a hundred times a second for
// one bank owes that bank one job, not a hundred.
enum : int { kCutSlots = 32 };
inline constexpr long long kCutCoolMs = 2000;    // how long a refused key waits before it is worth trying again
inline constexpr int kCutMaxFails = 5;           // refusals in a row before the key is parked

struct CutAsk {
    bool used = false;
    bool parked = false;
    unsigned long long key = 0, stamp = 0;
    long long table = -1, vbank = -1;
    long long first_ms = 0, cool_ms = 0;
    int fails = 0;
};

struct CutBook {
    std::mutex mu;
    CutAsk asks[kCutSlots];
};

inline CutBook& cutbook() {
    static CutBook cb;
    return cb;
}

// The ask. `key` is the caller's own name for the thing it wants (a job key, a row number, whatever says "this one"),
// and a matching key already in the book is one job, not two. Returns false when the key is cooling down.
// One name for one virtual bank, so a hot route that asks a hundred times a second for one bank puts one record in
// the book. The multiplier is a large odd prime rather than a shift because vbank numbers are small and dense, and
// two tables' bank 0 must not collide.
inline unsigned long long cut_key(long long table, long long vbank) {
    return (unsigned long long) table * 0x9E3779B97F4A7C15ULL + (unsigned long long) vbank + 0x6c36637574ULL;
}

inline bool ask_cut(unsigned long long key, unsigned long long stamp, long long table, long long vbank) {
    CutBook& CB = cutbook();
    std::lock_guard<std::mutex> g(CB.mu);
    const long long now = now_ms();
    int coldest = -1;
    for (int k = 0; k < kCutSlots; ++k) {
        CutAsk& a = CB.asks[k];
        if (a.used && a.key == key) {
            if (a.parked) return false;
            if (now < a.cool_ms) return false;      // cooling: the ask is not lost, the next one lands
            a.stamp = stamp;
            a.table = table;
            a.vbank = vbank;
            return true;
        }
        if (!a.used && coldest < 0) coldest = k;
    }
    if (coldest < 0) {
        // Full. The coldest pending key leaves, which is what src/l4_stage.hpp:834 does for the same book: a newer
        // ask is more likely to be the one a window is actually waiting on.
        long long first = -1;
        for (int k = 0; k < kCutSlots; ++k) {
            const CutAsk& a = CB.asks[k];
            if (!a.used || a.parked) continue;
            if (first < 0 || a.first_ms < first) { first = a.first_ms; coldest = k; }
        }
        if (coldest < 0) return false;
        c().cut_dropped.fetch_add(1, std::memory_order_relaxed);
    }
    CutAsk& a = CB.asks[coldest];
    a.used = true;
    a.parked = false;
    a.key = key;
    a.stamp = stamp;
    a.table = table;
    a.vbank = vbank;
    a.first_ms = now;
    a.cool_ms = 0;
    a.fails = 0;
    c().cut_asked.fetch_add(1, std::memory_order_relaxed);
    return true;
}

// The ledger rewrite, design 6-4 again and for the same reason: writers of one ledger stand behind
// `<manifest>.lock`, and each one re-reads what is on disk *now* inside the lock rather than writing the copy it was
// holding when the queue formed. Appending from a stale copy would erase a Step 5b promotion that landed in between.
// The order every writer keeps: flock, then (through the hook) reload_mutex(), and neither Book::mu nor Pool::mu is
// ever held across this call, so no cycle exists between the four.
struct CutAsset {
    std::string path_knob, idx_knob;
    long long row_base = 0;
    unsigned long long crc = 0;
    bool resident_default = false;
    unsigned char payload_class = 0;
};

inline bool append_asset(const std::string& manifest_path, const std::string& expect_knob, const CutAsset& nw,
                         std::string& why) {
    const std::string lock = manifest_path + ".lock";
    const int lfd = ::open(lock.c_str(), O_RDWR | O_CREAT | O_CLOEXEC, 0644);
    if (lfd < 0) {
        why = "cannot open " + lock;
        return false;
    }
    if (::flock(lfd, LOCK_EX) != 0) {
        why = "cannot take the lock " + lock;
        ::close(lfd);
        return false;
    }
    bool ok = false;
    tier::Manifest man;
    std::string err;
    if (!tier::load_manifest(manifest_path, man, err)) {
        why = err;
    } else {
        bool gguf_there = false, already = false;
        for (std::size_t k = 0; k < man.assets.size(); ++k) {
            if (man.assets[k].path_knob == expect_knob) gguf_there = true;
            if (man.assets[k].path_knob == nw.path_knob) already = true;
        }
        if (!gguf_there) {
            why = manifest_path + " no longer lists " + expect_knob + ": another writer was here first";
        } else if (already) {
            ok = true;   // a previous run, or a previous ask, already landed this bank in this ledger
        } else {
            tier::Asset a;
            a.path_knob = nw.path_knob;
            a.idx_knob = nw.idx_knob;
            a.tier_hint = "nvme";
            a.payload_class = nw.payload_class;
            a.format_tag = "GGUF_ROW";
            a.payload_crc64 = nw.crc;
            a.resident_default = nw.resident_default;
            a.row_base = nw.row_base;
            struct stat st;
            std::string file, e2;
            if (!book::resolve_ref(nw.path_knob, file, e2)) {
                why = e2;
            } else if (::stat(file.c_str(), &st) != 0 || !S_ISREG(st.st_mode)) {
                why = "cannot size " + file + " to write it into " + manifest_path;
            } else {
                a.size = (unsigned long long) st.st_size;
                a.mtime_ns = tier::stat_mtime_ns(st);
                man.assets.push_back(a);
                if (!tier::write_manifest(manifest_path, man, err)) {
                    why = err;
                    man.assets.pop_back();
                } else {
                    ok = true;
                }
            }
        }
    }
    if (ok) {
        const std::size_t slash = manifest_path.find_last_of('/');
        const std::string dir = (slash == std::string::npos) ? std::string(".") : manifest_path.substr(0, slash);
        const int dfd = ::open(dir.c_str(), O_RDONLY | O_DIRECTORY | O_CLOEXEC);
        if (dfd >= 0) {
            ::fsync(dfd);
            ::close(dfd);
        }
    }
    ::flock(lfd, LOCK_UN);
    ::close(lfd);
    return ok;
}

// How the generation machinery is reached. src/l6_direct.hpp does not include src/l4_reload.hpp -- the reload header
// reads the lease pool, and reaching back from there is how a tier turns into one file -- so whoever can see both
// (tools/sfnx.cpp, exactly as for src/l4_stage.hpp:1342) hands the hook over. An unbound hook is an honest answer:
// the bank is on the drive, and the next reload or promotion picks it up.
using Republish = unsigned long long (*)(const char* at);

inline std::atomic<Republish>& republish_slot() {
    static std::atomic<Republish> f{nullptr};
    return f;
}

inline void bind_republish(Republish f) { republish_slot().store(f, std::memory_order_release); }

inline unsigned long long current_gen() {
    const l4cat::Snapshot* snap = l4cat::current_slot().load(std::memory_order_acquire);
    return snap ? snap->gen : 0;
}

// One cut. Reads a virtual bank out of a GGUF -- platter or not, and the platter side hands its pages back as it
// goes -- and writes it as a bank the tier already knows how to read: `<final>.tmp.<pid>.<n>`, the rows folded into
// CRC-64/XZ on the way past, the index beside it, a read-back that folds the check value a second time, fsync, and
// an atomic rename (all of that is src/bank128.hpp:1691's build_bank, not a second opinion on it). Only then the
// ledger, and only then the generation. One failure at any point and the ledger is not touched by one byte.
inline bool cut_one(long long table_idx, long long vbank, std::string& err, unsigned long long* gen_out = nullptr) {
    err.clear();
    Book& B = book_state();
    SourceAsset sa;
    const Table* t = nullptr;
    const VBank* b = nullptr;
    {
        std::lock_guard<std::mutex> g(B.mu);
        if (table_idx < 0 || (std::size_t) table_idx >= B.tables.size()) {
            err = "the table book has no entry " + std::to_string(table_idx);
            return false;
        }
        t = B.tables[(std::size_t) table_idx].get();
        sa = B.src[(std::size_t) table_idx];
        b = t->bank(vbank);
        if (!b) {
            err = "virtual bank " + std::to_string(vbank) + " is not in table " + std::to_string(table_idx);
            return false;
        }
    }
    const long long t0 = now_ms();
    const unsigned long long from_gen = current_gen();

    // A bank is one file, and the index that describes it names one source file. A GGUF in `N-of-M` pieces would
    // have an index sealed against one shard and read from all of them, which is an invalidation rule that misses.
    // Refusing is the fail-closed answer; a multi-shard cut is a later step with a source record to match.
    if (sa.shard_count > 1) {
        err = "a cut's index names one source file and this GGUF reads " + std::to_string(sa.shard_count) +
              " shards (" + sa.path_knob + ")";
        c().cut_refused.fetch_add(1, std::memory_order_relaxed);
        return false;
    }

    // Where it lands. The tier the ledger declares for nvme, never somewhere this header invented.
    std::string dir;
    if (sa.nvme_knob.empty()) {
        err = "the ledger " + sa.manifest_path + " declares no nvme tier, so a cut bank has nowhere to land";
        c().cut_refused.fetch_add(1, std::memory_order_relaxed);
        return false;
    }
    if (!book::resolve_ref(sa.nvme_knob, dir, err)) {
        c().cut_refused.fetch_add(1, std::memory_order_relaxed);
        return false;
    }
    const std::string leaf = "l6cut-" + std::to_string(vbank) + ".bank128";
    const std::string final_path = dir + "/" + leaf;
    const std::string knob = sa.nvme_knob + "/" + leaf;

    book::Idx sealed;
    bool have = false;
    {
        struct stat st;
        const bool exists = (::stat(final_path.c_str(), &st) == 0 && S_ISREG(st.st_mode));
        if (exists) {
            // The file is already there: either this run cut it a moment ago or a previous one did. Its own index is
            // the witness, and an index that does not verify is a stranger's file, not a bank to reuse.
            book::Idx old;
            std::string verr;
            if (book::load_idx(book::idx_path(final_path), old, verr) && book::verify_bank(final_path, old, verr)) {
                sealed = std::move(old);
                have = true;
            } else {
                err = final_path + " is already there and is not a bank this build can verify: " + verr;
                c().cut_refused.fetch_add(1, std::memory_order_relaxed);
                return false;
            }
        }
    }
    if (!have) {
        book::BuildIn in;
        in.family = sa.family;
        in.model_id = sa.model_id;
        in.bank_index = vbank;
        in.tag = book::TagGgufRow;
        in.payload_class = sa.payload_class;
        in.tier_hint = "nvme";
        in.dirty = false;
        if (sa.src_knob.empty()) {
            err = "no environment entry names " + sa.path_knob +
                  " as a bare ${NAME}, and a bank index has to record the file it was cut from in that shape "
                  "(src/bank128.hpp:859): set one, or cut this model with the tool that names it";
            c().cut_refused.fetch_add(1, std::memory_order_relaxed);
            return false;
        }
        in.source.file_format = "gguf";
        in.source.path_knob = sa.src_knob;
        // The source's dtype is the model's, not one row's: the rows below name their own quant, and a mixed layer
        // has no single answer to give here. Empty is allowed (src/bank128.hpp:876) and is the honest one then.
        in.source.dtype = "";
        {
            const Expert* x0 = t->expert(b->first_expert);
            bool same_everywhere = (x0 != nullptr);
            for (int q = 0; q < b->experts && same_everywhere; ++q) {
                const Expert* x = t->expert(b->first_expert + q);
                if (!x || x->e[0].type != x0->e[0].type || x->e[1].type != x0->e[1].type ||
                    x->e[2].type != x0->e[2].type)
                    same_everywhere = false;
            }
            if (same_everywhere && x0 && x0->e[0].type == x0->e[1].type && x0->e[1].type == x0->e[2].type)
                in.source.dtype = ggml_name(x0->e[0].type);
        }
        // The payload range the index bounds the cut with: the outer span of the extents this bank reads. A gathered
        // row is not one range, so build_bank() only asks whether the row could fit, and the gather range-checks each
        // of its three spans when it answers (src/bank128.hpp:1721-1729).
        unsigned long long lo = 0, hi = 0;
        bool first_span = true;
        for (int q = 0; q < b->experts; ++q) {
            const Expert* x = t->expert(b->first_expert + q);
            if (!x) {
                err = "virtual bank " + std::to_string(vbank) + " lost expert " + std::to_string(q);
                c().cut_refused.fetch_add(1, std::memory_order_relaxed);
                return false;
            }
            for (int k = 0; k < 3; ++k) {
                const unsigned long long s0 = x->e[k].off, s1 = x->e[k].off + x->e[k].bytes;
                if (first_span) { lo = s0; hi = s1; first_span = false; }
                if (s0 < lo) lo = s0;
                if (s1 > hi) hi = s1;
            }
        }
        in.source.payload_off = lo;
        in.source.payload_bytes = hi - lo;
        for (int q = 0; q < b->experts; ++q) {
            const Expert* x = t->expert(b->first_expert + q);
            if (!x) return false;
            book::Slice s;
            s.row_id = b->first_row + q;
            s.p = (std::size_t) x->e[0].off;
            s.n = (std::size_t) x->bytes;
            s.dtype = "f32";
            // One row, three extents. When all three carry the same ggml type the row can name it; when a layer is
            // mixed (the mother ship's graded schemes do exactly that, design 2.4) the row says so rather than
            // naming one of the three and implying the other two.
            const bool same_type = (x->e[0].type == x->e[1].type && x->e[1].type == x->e[2].type);
            s.quant = same_type ? ggml_name(x->e[0].type) : std::string("mixed");
            in.slices.push_back(s);
        }
        if (b->payload > book::BANK_BYTES) {
            c().seats_oversized.fetch_add(1, std::memory_order_relaxed);
            err = "virtual bank " + std::to_string(vbank) + " is " + std::to_string(b->payload) +
                  " bytes, more than one bank holds, and 6a does not split a bank across files";
            c().cut_refused.fetch_add(1, std::memory_order_relaxed);
            return false;
        }
        in.pad_bytes = (std::size_t) (book::BANK_BYTES - b->payload);
        Table::GatherCtx ctx;
        ctx.table = t;
        ctx.vbank = vbank;
        in.gather.handle = &ctx;
        in.gather.read = &Table::gather_read;
        std::string berr;
        if (!book::build_bank(final_path, in, berr, &sealed)) {
            // build_bank drops its own `.tmp` on every failure path, and never renames onto a file it did not
            // verify: the drive is left exactly as it was found, and the ledger below is not reached at all.
            err = berr;
            c().cut_refused.fetch_add(1, std::memory_order_relaxed);
            return false;
        }
        c().cut_made.fetch_add(1, std::memory_order_relaxed);
        c().cut_bytes.fetch_add(book::BANK_BYTES, std::memory_order_relaxed);
    }

    CutAsset nw;
    nw.path_knob = knob;
    nw.idx_knob = knob + book::IDX_SUFFIX;
    // The index numbers its rows absolutely (the slices above carry `first_row + q`), so the ledger's anchor is 0 and
    // not the first row again: src/tier_catalog.hpp:270 spells the rule -- global_row = row_base + row_id, and a cut
    // that numbered its rows absolutely leaves row_base at 0. Naming the first row here would land bank 1 of a model
    // on rows 20..25 instead of 10..15, which is a row the model does not have.
    nw.row_base = 0;
    nw.crc = sealed.payload_crc64;
    nw.payload_class = sa.payload_class;
    nw.resident_default = sa.resident_default;
    std::string why;
    if (!append_asset(sa.manifest_path, sa.path_knob, nw, why)) {
        // The bank is on the drive and the ledger does not name it: an orphan of exactly the kind Step 5c counts at
        // boot, recovered by the next ask (which finds the file, verifies it and only rewrites the ledger).
        err = "the bank landed but the ledger refused it: " + why;
        c().cut_refused.fetch_add(1, std::memory_order_relaxed);
        return false;
    }

    unsigned long long to_gen = from_gen;
    const Republish f = republish_slot().load(std::memory_order_acquire);
    if (f) {
        const unsigned long long got = f("l6direct");
        if (got != 0) {
            to_gen = got;
            c().republished.fetch_add(1, std::memory_order_relaxed);
        }
    }
    c().ms.fetch_add(now_ms() - t0, std::memory_order_relaxed);
    if (gen_out) *gen_out = to_gen;
    std::string detail = "bank " + std::to_string(vbank) + " of " + sa.path_knob + ": " +
                         std::to_string(b->payload >> 20) + " MiB / " + std::to_string(b->experts) +
                         " expert(s) -> " + leaf + "; rows " + std::to_string(b->first_row) + "+" +
                         std::to_string(b->experts);
    say("cut", true, detail, std::string(), now_ms() - t0, from_gen, to_gen);
    return true;
}

// The asks, one at a time, with the tick's budget spent on the first few rather than on all of them.
inline void run_cuts(unsigned long long budget_bytes) {
    CutBook& CB = cutbook();
    unsigned long long spent = 0;
    int rounds = 0;
    for (; rounds < kCutSlots + 1; ++rounds) {
        CutAsk pick;
        {
            std::lock_guard<std::mutex> g(CB.mu);
            const long long now = now_ms();
            bool found = false;
            for (int k = 0; k < kCutSlots; ++k) {
                CutAsk& a = CB.asks[k];
                if (!a.used || a.parked) continue;
                if (now < a.cool_ms) continue;
                if (!found || a.first_ms < pick.first_ms) { pick = a; found = true; }
            }
            if (!found) return;
        }
        std::string err;
        unsigned long long gen = 0;
        const bool ok = cut_one(pick.table, pick.vbank, err, &gen);
        std::lock_guard<std::mutex> g(CB.mu);
        bool hit = false;
        for (int k = 0; k < kCutSlots; ++k) {
            CutAsk& a = CB.asks[k];
            if (!a.used || a.key != pick.key) continue;
            hit = true;
            if (ok) {
                a.used = false;
                a.parked = false;
                a.fails = 0;
            } else {
                ++a.fails;
                if (a.fails >= kCutMaxFails) {
                    a.parked = true;   // five refusals: this key is somebody else's problem now
                } else {
                    a.cool_ms = now_ms() + kCutCoolMs;
                    c().cut_requeued.fetch_add(1, std::memory_order_relaxed);
                }
            }
            break;
        }
        if (!hit && !ok) { /* the record was rewritten while the cut ran: the next ask will find it */ }
        spent += book::BANK_BYTES;
        if (spent >= budget_bytes) return;
    }
}

// ------------------------------------------------------------------ the one line
// The same discipline as src/l4_stage.hpp:1461: the per-event detail first, then the running totals, one line, and
// never one while the door is shut. The key is `l6direct:` and nothing in Step 5a, 5b or 5c greps for it, so an
// existing log parser keeps exactly the fields it had -- this is a new line in the file, not a new field in theirs.
inline void say(const char* what, bool ok, const std::string& detail, const std::string& why, long long ms,
                unsigned long long from_gen, unsigned long long to_gen) {
    if (!direct_armed()) return;
    Counters& k = c();
    Pool& P = pool();
    unsigned long long charged = 0;
    int seated = 0, nseats = 0;
    {
        std::lock_guard<std::mutex> g(P.mu);
        charged = P.charged;
        nseats = P.n_seats;
        for (int q = 0; q < P.n_seats; ++q)
            if (P.seats[q].mem && !P.seats[q].retired.load(std::memory_order_acquire)) ++seated;
    }
    std::fprintf(stderr,
                 "fnx: l6direct: %s: ok=%d %s in %lld ms: gen %llu -> %llu; totals tables %d (refused %d), experts "
                 "%d, banks %d, reads %d expert / %d bank (%llu MiB), seats %d/%d held %llu MiB (seated %d, evicted "
                 "%d, pinned %d, freed %d, oversized %d, writeback %d), drains %d src call(s) %llu MiB, gated %d "
                 "(%lld ms paused), cut asked %d made %d refused %d dropped %d requeued %d (%llu MiB), republish %d, "
                 "route refusals %d%s%s\n",
                 what ? what : "l6direct", ok ? 1 : 0, detail.empty() ? std::string("-").c_str() : detail.c_str(), ms,
                 from_gen, to_gen, (int) k.tables.load(std::memory_order_relaxed),
                 (int) k.refused_shape.load(std::memory_order_relaxed),
                 (int) k.experts.load(std::memory_order_relaxed), (int) k.banks.load(std::memory_order_relaxed),
                 (int) k.reads_expert.load(std::memory_order_relaxed),
                 (int) k.reads_bank.load(std::memory_order_relaxed),
                 (unsigned long long) (k.read_bytes.load(std::memory_order_relaxed) >> 20),
                 seated, nseats, (unsigned long long) (charged >> 20),
                 (int) k.seats_seated.load(std::memory_order_relaxed),
                 (int) k.seats_evicted.load(std::memory_order_relaxed),
                 (int) k.seats_pinned.load(std::memory_order_relaxed),
                 (int) k.seats_freed.load(std::memory_order_relaxed),
                 (int) k.seats_oversized.load(std::memory_order_relaxed),
                 (int) k.writebacks.load(std::memory_order_relaxed),
                 (int) k.drained_calls.load(std::memory_order_relaxed),
                 (unsigned long long) (k.drained_bytes.load(std::memory_order_relaxed) >> 20),
                 (int) k.gated.load(std::memory_order_relaxed),
                 (long long) k.gate_ms.load(std::memory_order_relaxed),
                 (int) k.cut_asked.load(std::memory_order_relaxed),
                 (int) k.cut_made.load(std::memory_order_relaxed),
                 (int) k.cut_refused.load(std::memory_order_relaxed),
                 (int) k.cut_dropped.load(std::memory_order_relaxed),
                 (int) k.cut_requeued.load(std::memory_order_relaxed),
                 (unsigned long long) (k.cut_bytes.load(std::memory_order_relaxed) >> 20),
                 (int) k.republished.load(std::memory_order_relaxed),
                 (int) k.refused_route.load(std::memory_order_relaxed), why.empty() ? "" : " -- ", why.c_str());
    std::fflush(stderr);
}

// ------------------------------------------------------------------ the walk that builds the tables
// Read the header of every GGUF the ledgers name, turn it into experts and virtual banks, and remember where each
// asset lives. Header bytes only -- no tensor body, no thread -- and the walk is idempotent, so the second caller
// gets the tables the first one built instead of reading the same headers again.
//
// Step 6b's boot asks for exactly this walk (src/l6_idle.hpp:830): 6a and 6b are two doors onto one table, and a run
// that opens both must not pay for the headers twice. It returns -1 when the catalog is not open in this process,
// otherwise the number of tables built; `refused` counts the GGUFs this build cannot turn into experts, which are
// counted and skipped rather than fatal -- the engine reads such a model the way it always has.
inline int build_tables(int& refused, std::string& last_why) {
    refused = 0;
    last_why.clear();
    Book& B = book_state();
    {
        std::lock_guard<std::mutex> g(B.mu);
        if (B.booted) return (int) B.tables.size();
    }
    l4cat::Guard tab;
    tab.take(l4bank::pointed_ledger());
    const l4cat::Ledger* L = tab.get();
    if (!L || !L->opened()) {
        std::lock_guard<std::mutex> g(B.mu);
        B.booted = true;
        return -1;
    }
    int built = 0;
    for (std::size_t k = 0; k < L->catalog().size(); ++k) {
        const tier::Entry* en = L->catalog().at(k);
        if (!en) continue;
        const tier::Manifest& man = en->manifest;
        for (std::size_t q = 0; q < man.assets.size(); ++q) {
            const tier::Asset& a = man.assets[q];
            if (!a.is_gguf()) continue;      // a cut bank needs no virtual table: its own index already is one
            std::string file, err;
            if (!a.bank_path(file, err)) { ++refused; last_why = err; continue; }
            std::unique_ptr<Table> t(new Table());
            if (!t->load(file, err)) {
                ++refused;
                last_why = file + ": " + err;
                c().refused_shape.fetch_add(1, std::memory_order_relaxed);
                continue;
            }
            SourceAsset sa;
            sa.manifest_path = en->path;
            sa.path_knob = a.path_knob;
            sa.src_knob = src_knob_for(file, man);
            sa.nvme_knob = man.nvme_knob;
            sa.model_id = man.model_id;
            sa.family = man.family;
            sa.payload_class = a.payload_class;
            sa.resident_default = a.resident_default;
            if (!tier::tier_from_name(a.tier_hint, sa.src_tier)) sa.src_tier = tier::TierHdd;
            sa.shard_count = t->shard_count();
            std::lock_guard<std::mutex> g(B.mu);
            B.tables.push_back(std::move(t));
            B.src.push_back(sa);
            B.cursor.push_back(0);
            ++built;
        }
    }
    {
        std::lock_guard<std::mutex> g(B.mu);
        B.booted = true;
        B.shape_refused = refused;
        B.last_why = last_why;
    }
    c().tables.fetch_add(built, std::memory_order_relaxed);
    return built;
}

// ------------------------------------------------------------------ what the boot does
// The walk above, plus the seat pool. That is the whole cost, it happens once, and it is behind both doors: a run
// without FNX_L6_DIRECT never gets here, so the headers it reads stay at zero and the word `l6direct` never appears
// in its log.
inline void boot_report() {
    if (!direct_armed()) return;
    Book& B = book_state();
    {
        std::lock_guard<std::mutex> g(B.mu);
        if (B.booted) return;
    }
    const long long t0 = now_ms();
    std::string perr;
    if (!pool_open(perr)) say("boot", false, "the seat pool", perr, 0, 0, 0);
    int refused = 0;
    std::string last_why;
    const int built = build_tables(refused, last_why);
    if (built < 0) {
        std::lock_guard<std::mutex> g(B.mu);
        B.booted_ms = now_ms() - t0;
        say("boot", false, "no seat table to walk", "the catalog is not open in this process", now_ms() - t0, 0, 0);
        return;
    }
    {
        std::lock_guard<std::mutex> g(B.mu);
        B.booted_ms = now_ms() - t0;
    }
    say("boot", built > 0 || refused == 0,
        "tables " + std::to_string(built) + " of " + std::to_string(built + refused) + " GGUF asset(s)",
        last_why, now_ms() - t0, current_gen(), current_gen());
}

// ------------------------------------------------------------------ the idle tick
// sfnx's idle loop calls this between windows (tools/sfnx.cpp, beside the zero boot's own refill): the seat fills
// and the cuts run there, so Step 6a grows no thread at all and a request that lands still wins the boundary.
// Steady state -- every bank seated, or no seats to fill -- is one mutex, one compare against each table's cursor,
// and no I/O.
inline void fill_seats(unsigned long long budget_bytes) {
    Book& B = book_state();
    unsigned long long spent = 0;
    for (;;) {
        long long table_idx = -1, vbank = -1;
        const Table* t = nullptr;
        {
            std::lock_guard<std::mutex> g(B.mu);
            for (std::size_t k = 0; k < B.tables.size(); ++k) {
                if (B.cursor[k] >= (long long) B.tables[k]->bank_count()) continue;
                table_idx = (long long) k;
                vbank = B.cursor[k];
                t = B.tables[k].get();
                break;
            }
            if (table_idx < 0) return;
        }
        const VBank* b = t->bank(vbank);
        if (!b) {
            std::lock_guard<std::mutex> g(B.mu);
            ++B.cursor[(std::size_t) table_idx];
            continue;
        }
        if (spent > 0 && spent + b->payload > budget_bytes) return;  // the next bank does not fit in what this tick has left
        const long long t_fill = now_ms();
        std::string err;
        const bool ok = pool_fill(table_idx, *t, vbank, err);
        if (!ok) return;                                // full, pinned, oversized or shut: leave the cursor where it is
        {
            std::lock_guard<std::mutex> g(B.mu);
            B.cursor[(std::size_t) table_idx] = vbank + 1;
        }
        spent += b->payload;
        // The idle tick's own line. Everything the gathers moved -- bytes read, pages handed back, seats standing --
        // is only ever printed by say(), and a run that never cuts would otherwise move a hundred banks in silence
        // and leave a Gate C with a boot line full of zeroes. Throttled, because the idle tick is a quiet loop.
        const unsigned long long seated_now = c().seats_seated.load(std::memory_order_relaxed);
        if (seated_now > 0 && (seated_now - 1) % (unsigned long long) log_every_seatings() == 0) {
            say("fill", true, "virtual bank " + std::to_string(vbank) + " of " + t->model_id() + ": " +
                              std::to_string(b->payload >> 20) + " MiB / " + std::to_string(b->experts) +
                              " expert(s) seated", std::string(), now_ms() - t_fill, current_gen(), current_gen());
        }
    }
}

inline void pump() {
    if (!direct_armed()) return;
    Book& B = book_state();
    if (!B.booted) return;          // one bool load: a run that never booted the tables never touches a drive here
    if (cut_armed()) run_cuts(fill_cap_bytes());
    fill_seats(fill_cap_bytes());
}

// ------------------------------------------------------------------ the read the hot path would make
// The question a caller asks before it decides whether this step can answer it at all: a row that resolves to a
// virtual bank of a GGUF, plus the answer to 3.3's one absolute rule. An hdd original is refused here for the same
// reason src/tier_catalog.hpp:116-126 refuses it on the seat table, and the refusal is what queues the cut.
//
// Nothing in Step 6a switches the engine's own decode onto this road -- that is Step 6c, and it waits on the memory
// figures of design 3.2 -- so today this is the resolver a test drives and a tool can call, not the path a token
// takes. It is here because refusing correctly is the part that has to be right before anything moves.
inline bool resolve_row(long long row, unsigned char route, long long& table_out, long long& vbank_out,
                        std::string& err) {
    err.clear();
    table_out = -1;
    vbank_out = -1;
    if (!direct_armed()) {
        err = "Step 6a is off: no virtual bank table was built";
        return false;
    }
    // Which table and which virtual bank, out of the book. The book's mutex never spans a route ask, a seat look or
    // an ask_cut: the order this header keeps is Book::mu -> Pool::mu and nothing else, and neither of the two is
    // ever held across a drive.
    long long table_idx = -1, vbank = -1;
    unsigned long long stamp = 0;
    unsigned char src_tier = tier::TierNvme;
    {
        Book& B = book_state();
        std::lock_guard<std::mutex> g(B.mu);
        for (std::size_t k = 0; k < B.tables.size(); ++k) {
            const long long ordinal = B.tables[k]->expert_of_row(row);
            if (ordinal < 0) continue;
            const long long vb = B.tables[k]->bank_of_expert(ordinal);
            if (vb < 0) continue;
            table_idx = (long long) k;
            vbank = vb;
            stamp = B.tables[k]->stamp();
            src_tier = B.src[k].src_tier;
            break;
        }
    }
    if (table_idx < 0) {
        err = "no virtual bank in this build answers row " + std::to_string(row);
        return false;
    }
    table_out = table_idx;
    vbank_out = vbank;

    // 1. A row the seat table already puts inside a cut bank belongs to the tier, not to this header. The ledger is
    //    the authority on that, and Step 4a's own sentence -- src/l4_catalog.hpp:289, which also rings 5b's ear when
    //    it refuses -- decides whether *this* route may read it. Answering through it keeps one refusal, one counter
    //    and one archive gate for the whole tier.
    {
        l4cat::Guard tab;
        tab.take(l4bank::pointed_ledger());
        if (tab) {
            const l4cat::Answer* a = tab->answer(row);
            if (a && a->bank) {
                if (tab->route_ok(row, route, false, err)) return true;
                // The cut that would have lifted it is 5b's job, not a second one: the ear route_ok rang already put
                // the bank on that worker's book.
                return false;
            }
        }
    }

    // 2. Bytes that are already sitting in an L3 seat answer whatever the route is. Nothing reaches a drive, so the
    //    tier the original sleeps on has nothing left to say.
    {
        Guard held = pool_look(table_idx, vbank);
        if (held.ok()) return true;
    }

    // 3. Only now is the question "may this route read the original", and it is asked with Step 4a's words
    //    (src/tier_catalog.hpp:105-126) against the tier the ledger recorded. A platter original on a hot road is
    //    refused here and nowhere else in this header -- and the refusal is what queues the cut, so the next idle
    //    tick turns the same row into a bank on the working drive.
    if (!tier::route_allows(route, src_tier, false, err)) {
        c().refused_route.fetch_add(1, std::memory_order_relaxed);
        if (cut_armed()) ask_cut(cut_key(table_idx, vbank), stamp, table_idx, vbank);
        return false;
    }
    return true;
}

// A one-number summary for a test or a tool: what the book holds, without walking it from outside.
inline int table_count() {
    Book& B = book_state();
    std::lock_guard<std::mutex> g(B.mu);
    return (int) B.tables.size();
}

inline long long bank_count_of(int table_idx) {
    Book& B = book_state();
    std::lock_guard<std::mutex> g(B.mu);
    if (table_idx < 0 || (std::size_t) table_idx >= B.tables.size()) return -1;
    return (long long) B.tables[(std::size_t) table_idx]->bank_count();
}

// The table itself, for a caller that wants to read a bank or an expert. The pointer stays valid for the life of the
// process: the book only ever grows, and only at boot.
inline const Table* table_at(int table_idx) {
    Book& B = book_state();
    std::lock_guard<std::mutex> g(B.mu);
    if (table_idx < 0 || (std::size_t) table_idx >= B.tables.size()) return nullptr;
    return B.tables[(std::size_t) table_idx].get();
}

// Where a cut would land for one table, and what it would be called. A test and a Gate C both want to know the name
// before the file exists; neither wants to guess it.
inline bool cut_path_of(int table_idx, long long vbank, std::string& out) {
    Book& B = book_state();
    std::lock_guard<std::mutex> g(B.mu);
    if (table_idx < 0 || (std::size_t) table_idx >= B.src.size()) return false;
    const SourceAsset& sa = B.src[(std::size_t) table_idx];
    if (sa.nvme_knob.empty()) return false;
    std::string dir, err;
    if (!book::resolve_ref(sa.nvme_knob, dir, err)) return false;
    out = dir + "/l6cut-" + std::to_string(vbank) + ".bank128";
    return true;
}


// ------------------------------------------------------------------ reading a GGUF header
// One tensor as the header states it. Local to the loader: after the experts are built nothing keeps a tensor name,
// and a table that kept them would be RAM the engine pays for on a road it does not travel yet (design 7.1).
struct TensorInfo {
    std::string name;            // as the header spells it; kept only long enough to merge the pieces
    int shard = -1;
    unsigned long long off = 0;      // absolute inside the shard: data0 plus the header's own offset
    unsigned long long bytes = 0;
    uint32_t type = 0;
    unsigned long long ne[4] = {1, 1, 1, 1};
    int n_dims = 0;
};

// "blk.47.ffn_gate_exps.weight" -> layer 47 and "ffn_gate_exps.weight". Every expert tensor of every model this
// design was measured against is named that way (design 2.2); a name outside it is not an expert.
inline bool blk_split(const std::string& name, long long& layer, std::string& rest) {
    if (name.size() < 6 || name.compare(0, 4, "blk.") != 0) return false;
    std::size_t k = 4;
    long long v = 0;
    bool any = false;
    while (k < name.size() && name[k] >= '0' && name[k] <= '9') {
        v = v * 10 + (long long) (name[k] - '0');
        ++k;
        any = true;
    }
    if (!any || k >= name.size() || name[k] != '.') return false;
    layer = v;
    rest = name.substr(k + 1);
    return true;
}

// "ffn_gate.17.weight" -> "ffn_gate" and 17. The other way a MoE names its experts (one tensor each, which is how a
// shared-expert block and some DeepSeek cuts are written) resolves through this instead of the fused trios.
inline bool split_named_expert(const std::string& rest, std::string& which, long long& expert) {
    const std::size_t d1 = rest.find('.');
    if (d1 == std::string::npos || d1 == 0) return false;
    const std::size_t d2 = rest.find('.', d1 + 1);
    if (d2 == std::string::npos) return false;
    const std::string middle = rest.substr(d1 + 1, d2 - d1 - 1);
    if (middle.empty()) return false;
    long long v = 0;
    for (std::size_t k = 0; k < middle.size(); ++k) {
        if (middle[k] < '0' || middle[k] > '9') return false;
        v = v * 10 + (long long) (middle[k] - '0');
    }
    which = rest.substr(0, d1);
    expert = v;
    return true;
}

// "-00003-of-00007" off a leaf name: the stem, the piece this file is, and how many there are. The same naming
// src/gguf.cpp:269 uses for the loader, and for the same reason -- the name is the only place the count is written.
inline bool split_pieces(const std::string& leaf, std::string& stem, std::string& ext, long long& total) {
    const std::size_t dot = leaf.rfind('.');
    const std::string base = (dot == std::string::npos) ? leaf : leaf.substr(0, dot);
    ext = (dot == std::string::npos) ? std::string() : leaf.substr(dot);
    if (base.size() < 7) return false;
    const std::size_t of = base.rfind("-of-");
    if (of == std::string::npos || of < 5) return false;
    long long t = 0;
    std::size_t q = of + 4;
    if (q >= base.size()) return false;
    while (q < base.size()) {
        if (base[q] < '0' || base[q] > '9') return false;
        t = t * 10 + (long long) (base[q] - '0');
        ++q;
    }
    if (t < 1) return false;
    const std::size_t i0 = of - 5;
    for (std::size_t k = i0; k < of; ++k)
        if (base[k] < '0' || base[k] > '9') return false;
    if (i0 > 0 && base[i0 - 1] >= '0' && base[i0 - 1] <= '9') return false;   // the number has to start there
    stem = base.substr(0, i0);
    total = t;
    return true;
}

// One scalar, read and widened to something this header can hold. GGUF's own numbering (src/gguf.cpp:100-108).
inline bool read_scalar(Cur& c, unsigned int vt, long long& v) {
    switch (vt) {
        case 0: { unsigned char x; if (!c.get(x)) return false; v = x; return true; }
        case 1: { signed char x; if (!c.get(x)) return false; v = x; return true; }
        case 2: { unsigned short x; if (!c.get(x)) return false; v = x; return true; }
        case 3: { short x; if (!c.get(x)) return false; v = x; return true; }
        case 4: { unsigned int x; if (!c.get(x)) return false; v = x; return true; }
        case 5: { int x; if (!c.get(x)) return false; v = x; return true; }
        case 7: { unsigned char x; if (!c.get(x)) return false; v = x; return true; }   // BOOL, src/gguf.cpp:117
        case 10: { unsigned long long x; if (!c.get(x)) return false; v = (long long) x; return true; }
        case 11: { long long x; if (!c.get(x)) return false; v = x; return true; }
        default: return false;
    }
}

// One shard's header. `need_more` says the buffer ended inside the header -- a normal first answer on a model whose
// KV block is 10 MiB (design 2.1) -- and every other false is a sentence about the file. Values nobody here reads
// are skipped by width, never parsed, which is why a 250,000-entry token array costs a seek and not an allocation.
inline bool parse_shard_header(const unsigned char* base, unsigned long long have, unsigned long long file_size,
                               int shard_idx, std::vector<TensorInfo>& tensors,
                               std::map<std::string, long long>& ints, std::map<std::string, std::string>& strs,
                               bool& need_more, std::string& err) {
    need_more = false;
    tensors.clear();
    Cur c{ base, base + have, false };
    unsigned int magic = 0, version = 0;
    if (!c.get(magic)) { need_more = true; return true; }
    if (magic != 0x46554747u) {
        err = "is not a GGUF: magic reads 0x" + book::j_hex(magic);
        return false;
    }
    if (!c.get(version)) { need_more = true; return true; }
    if (version != 2 && version != 3) {
        err = "is GGUF version " + std::to_string(version) + ", which this build does not read";
        return false;
    }
    unsigned long long n_tensors = 0, n_kv = 0;
    if (!c.get(n_tensors) || !c.get(n_kv)) { need_more = true; return true; }

    unsigned long long align = 32;
    for (unsigned long long i = 0; i < n_kv; ++i) {
        std::string key;
        if (!c.str(key)) { need_more = true; return true; }
        unsigned int vt = 0;
        if (!c.get(vt)) { need_more = true; return true; }
        if (vt == 8) {
            std::string s;
            if (!c.str(s)) { need_more = true; return true; }
            strs[key] = s;
        } else if (vt == 9) {
            unsigned int et = 0;
            if (!c.get(et)) { need_more = true; return true; }
            unsigned long long n = 0;
            if (!c.get(n)) { need_more = true; return true; }
            if (et == 8) {
                for (unsigned long long k = 0; k < n; ++k) {
                    std::string s;
                    if (!c.str(s)) { need_more = true; return true; }
                }
            } else {
                const int sz = ggml_scalar_size(et);
                if (sz < 0) {
                    err = "metadata key " + key + " is an array of element type " + std::to_string(et) +
                          ", which is not a scalar type";
                    return false;
                }
                if (!c.skip(n * (unsigned long long) sz)) { need_more = true; return true; }
            }
        } else if (vt == 6) {
            float f = 0;
            if (!c.get(f)) { need_more = true; return true; }
        } else if (vt == 12) {
            double d = 0;
            if (!c.get(d)) { need_more = true; return true; }
        } else {
            long long v = 0;
            if (!read_scalar(c, vt, v)) {
                if (c.out_of_buffer) { need_more = true; return true; }
                err = "metadata key " + key + " has value type " + std::to_string(vt) + ", which is not a scalar";
                return false;
            }
            ints[key] = v;
            if (key == "general.alignment") {
                if (v < 1) {
                    err = "general.alignment is " + std::to_string(v);
                    return false;
                }
                align = (unsigned long long) v;
            }
        }
    }

    // The payload base is *not* taken here. A GGUF numbers its tensors from the aligned end of the whole header --
    // the KV block and the tensor information section together -- which is where src/gguf.cpp:348 puts it too, after
    // its own tensor loop. Anchoring at the KV block's end instead would slide every read a few hundred bytes early:
    // padding on a real file's first tensor, and the tail of the one before it on the rest. The offsets below stay
    // relative, and the section's length is added once the cursor has walked past it.
    for (unsigned long long i = 0; i < n_tensors; ++i) {
        TensorInfo ti;
        ti.shard = shard_idx;
        std::string name;
        if (!c.str(name)) { need_more = true; return true; }
        ti.name = name;
        unsigned int nd = 0;
        if (!c.get(nd)) { need_more = true; return true; }
        if (nd < 1 || nd > 4) {
            err = "tensor " + name + " has " + std::to_string(nd) + " dimensions (1 to 4 allowed)";
            return false;
        }
        ti.n_dims = (int) nd;
        for (int d = 0; d < (int) nd; ++d) {
            if (!c.get(ti.ne[d])) { need_more = true; return true; }
            if (ti.ne[d] < 1) {
                err = "tensor " + name + " has a dimension of zero";
                return false;
            }
        }
        if (!c.get(ti.type)) { need_more = true; return true; }
        unsigned long long rel = 0;
        if (!c.get(rel)) { need_more = true; return true; }
        int block = 0, tb = 0;
        if (!ggml_shape(ti.type, block, tb)) {
            err = "tensor " + name + " carries ggml type " + std::to_string(ti.type) +
                  ", which this build has no shape for";
            return false;
        }
        unsigned long long n_el = 1, nbytes = 0;
        for (int d = 0; d < 4; ++d) {
            if (__builtin_mul_overflow(n_el, ti.ne[d], &n_el)) {
                err = "tensor " + name + "'s element count overflows";
                return false;
            }
        }
        if (n_el % (unsigned long long) block != 0) {
            err = "tensor " + name + " holds " + std::to_string(n_el) + " values, not a whole number of " +
                  std::to_string(block) + "-value blocks";
            return false;
        }
        nbytes = (n_el / (unsigned long long) block) * (unsigned long long) tb;
        ti.off = rel;   // relative until the section's length is known; bounded against the file just below
        ti.bytes = nbytes;
        tensors.push_back(ti);
    }
    const unsigned long long header_end = (unsigned long long) (c.p - base);
    // The same rounding src/gguf.cpp:348 does: a GGUF may pad the section to general.alignment, and a tensor's
    // relative offset counts from *after* that pad. Read it unaligned and every expert starts a few bytes early.
    const unsigned long long data0 = (header_end + align - 1) / align * align;
    for (std::size_t i = 0; i < tensors.size(); ++i) {
        TensorInfo& ti = tensors[i];
        unsigned long long end = 0;
        if (__builtin_add_overflow(ti.off, data0, &ti.off) || __builtin_add_overflow(ti.off, ti.bytes, &end) ||
            end > file_size) {
            err = "tensor " + ti.name + " runs past the end of the shard";
            return false;
        }
    }
    err.clear();
    return true;
}

inline bool Table::refuse(const std::string& m) {
    ok_ = false;
    why_ = m;
    return false;
}

// The arithmetic half: what the headers said, turned into experts of three extents and 128 MiB virtual banks.
//
// An expert slice of a fused MoE tensor is one contiguous block of it. Which axis holds the experts is not
// guesswork: the GGUF states its expert count in metadata, one of the tensor's dimensions equals it, and the
// dimension that is left over is the model's embedding length. Where those three statements disagree the table
// refuses the file rather than picking an axis -- the same fail-closed shape src/tier_catalog.hpp:653 uses when a
// ledger and an index tell different stories about the same bank.
inline bool Table::build_experts(const std::map<std::string, long long>& ints,
                                 const std::map<std::string, std::string>& strs,
                                 const std::map<std::string, TensorInfo>& by_name, std::string& err) {
    // 1. what the file calls itself, and how many experts it says it has.
    std::string arch;
    std::map<std::string, std::string>::const_iterator sa = strs.find("general.architecture");
    if (sa != strs.end()) arch = sa->second;
    if (arch.empty()) {
        const std::string suf = ".expert_count";
        for (std::map<std::string, long long>::const_iterator it = ints.begin(); it != ints.end(); ++it)
            if (it->first.size() > suf.size() &&
                it->first.compare(it->first.size() - suf.size(), suf.size(), suf) == 0) {
                arch = it->first.substr(0, it->first.size() - suf.size());
                break;
            }
    }
    long long nexp = 0, hidden = 0, edff = 0;
    if (!arch.empty()) {
        std::map<std::string, long long>::const_iterator it = ints.find(arch + ".expert_count");
        if (it != ints.end()) nexp = it->second;
        it = ints.find(arch + ".embedding_length");
        if (it != ints.end()) hidden = it->second;
        // The width of one expert's matrix, which is a different number from the dense feed-forward width and from
        // the embedding: measured on the three GGUFs of design 2.1, qwen4exp stores gate/up as
        // [embedding, expert_ffn, experts] and down as [expert_ffn, embedding, experts]. Absent here means the file
        // does not state it, and a shape this table cannot name stays unchecked rather than guessed at.
        it = ints.find(arch + ".expert_feed_forward_length");
        if (it != ints.end()) edff = it->second;
    }
    if (nexp <= 0) {
        err = "no " + arch + ".expert_count to number the experts against";
        return refuse(err);
    }
    nexp_ = nexp;

    // What the file calls itself. A stamp has to change when the model behind it changes, and the architecture plus
    // two numbers on its own would keep a lease alive across a rename of the same shape.
    {
        std::map<std::string, std::string>::const_iterator gn = strs.find("general.name");
        if (gn != strs.end()) model_id_ = gn->second;
        if (model_id_.empty()) model_id_ = first_path_;
    }

    // 2. which layers this file has expert tensors for. Sparse on purpose in some architectures (an MTP block, a
    // layer somebody dropped), so the layers are read off the names rather than counted from block_count.
    std::vector<long long> layers;
    for (std::map<std::string, TensorInfo>::const_iterator it = by_name.begin(); it != by_name.end(); ++it) {
        long long L = 0;
        std::string rest;
        if (!blk_split(it->first, L, rest)) continue;
        if (rest == "ffn_gate_exps.weight" || rest == "ffn_up_exps.weight" || rest == "ffn_down_exps.weight") {
            layers.push_back(L);
            continue;
        }
        std::string which;
        long long e = 0;
        if (split_named_expert(rest, which, e) &&
            (which == "ffn_gate" || which == "ffn_up" || which == "ffn_down")) layers.push_back(L);
    }
    if (layers.empty()) {
        err = "holds no expert tensor of the shape this table reads (blk.<L>.ffn_gate_exps.weight, or blk.<L>.ffn_gate.<e>.weight)";
        return refuse(err);
    }
    std::sort(layers.begin(), layers.end());
    layers.erase(std::unique(layers.begin(), layers.end()), layers.end());
    nl_ = layers.back() + 1;

    // 3. one expert = gate ‖ up ‖ down. The fused trio answers it in one stride each; a file that names its experts
    // one tensor each answers it with three lookups and no stride at all.
    ex_.clear();
    for (std::size_t k = 0; k < layers.size(); ++k) {
        const long long L = layers[k];
        const std::string p = "blk." + std::to_string(L) + ".";
        std::map<std::string, TensorInfo>::const_iterator fg = by_name.find(p + "ffn_gate_exps.weight");
        std::map<std::string, TensorInfo>::const_iterator fu = by_name.find(p + "ffn_up_exps.weight");
        std::map<std::string, TensorInfo>::const_iterator fd = by_name.find(p + "ffn_down_exps.weight");
        const bool fused = (fg != by_name.end() && fu != by_name.end() && fd != by_name.end());
        for (long long e = 0; e < nexp; ++e) {
            TensorInfo t3[3];
            if (fused) {
                const TensorInfo* srcp[3] = {&fg->second, &fu->second, &fd->second};
                for (int j = 0; j < 3; ++j) {
                    const TensorInfo& ti = *srcp[j];
                    int experts_at = -1;
                    if (ti.n_dims >= 2 && ti.ne[1] == (unsigned long long) nexp) experts_at = 1;
                    else if (ti.n_dims >= 3 && ti.ne[2] == (unsigned long long) nexp) experts_at = 2;
                    if (experts_at < 0) {
                        err = "tensor " + p + (j == 0 ? "ffn_gate_exps" : (j == 1 ? "ffn_up_exps" : "ffn_down_exps")) +
                              " has no dimension of " + std::to_string(nexp) + " experts, and its expert count cannot "
                              "be read from a stride";
                        return refuse(err);
                    }
                    // ggml numbers a tensor's elements with ne[0] fastest, so only an experts dimension that is
                    // outermost leaves one expert one contiguous range of bytes -- which is the one thing an extent
                    // is allowed to be (3.4). Every fused MoE measured on this box numbers its experts last.
                    if (experts_at != (int) ti.n_dims - 1) {
                        err = "tensor " + p + (j == 0 ? "ffn_gate_exps" : (j == 1 ? "ffn_up_exps" : "ffn_down_exps")) +
                              " numbers its " + std::to_string(nexp) + " experts at dimension " +
                              std::to_string(experts_at) + " of " + std::to_string(ti.n_dims) +
                              ", which leaves an expert in " + std::to_string(ti.n_dims - experts_at - 1) +
                              " pieces rather than one";
                        return refuse(err);
                    }
                    // The two dimensions that are not the experts have to be the embedding and one expert's width.
                    // Which of them is stored first is the file's business -- gate/up quantize along the embedding
                    // and down along the expert width, so the order differs by direction and says nothing about
                    // whether these bytes are the right bytes.
                    if (hidden > 0 && edff > 0 && ti.n_dims >= 3) {
                        const unsigned long long side = (experts_at == 1) ? ti.ne[2] : ti.ne[1];
                        const bool fits = (ti.ne[0] == (unsigned long long) hidden && side == (unsigned long long) edff) ||
                                          (ti.ne[0] == (unsigned long long) edff && side == (unsigned long long) hidden);
                        if (!fits) {
                            err = "tensor " + p + (j == 0 ? "ffn_gate_exps" : (j == 1 ? "ffn_up_exps" : "ffn_down_exps")) +
                                  " is " + std::to_string(ti.ne[0]) + " by " + std::to_string(side) +
                                  " per expert and the file says an embedding of " + std::to_string(hidden) +
                                  " with " + std::to_string(edff) + " per expert";
                            return refuse(err);
                        }
                    }
                    if (ti.bytes % (unsigned long long) nexp != 0) {
                        err = "tensor " + p + " holds " + std::to_string(ti.bytes) + " bytes, which is not a whole "
                              "number of " + std::to_string(nexp) + " experts";
                        return refuse(err);
                    }
                    const unsigned long long stride = ti.bytes / (unsigned long long) nexp;
                    if (stride == 0) {
                        err = "tensor " + p + " has no bytes per expert";
                        return refuse(err);
                    }
                    t3[j] = ti;
                    t3[j].off = ti.off + (unsigned long long) e * stride;
                    t3[j].bytes = stride;
                }
            } else {
                const char* which[3] = {"ffn_gate", "ffn_up", "ffn_down"};
                for (int j = 0; j < 3; ++j) {
                    const std::string nm = p + which[j] + "." + std::to_string(e) + ".weight";
                    std::map<std::string, TensorInfo>::const_iterator it = by_name.find(nm);
                    if (it == by_name.end()) {
                        err = "layer " + std::to_string(L) + " has neither the fused trio nor " + nm;
                        return refuse(err);
                    }
                    t3[j] = it->second;
                }
            }
            Expert x;
            x.ordinal = (long long) ex_.size();
            x.layer = L;
            x.expert_in_layer = e;
            x.row = L * nexp + e;
            unsigned long long sum = 0;
            for (int j = 0; j < 3; ++j) {
                x.e[j].shard = t3[j].shard;
                x.e[j].off = t3[j].off;
                x.e[j].bytes = t3[j].bytes;
                x.e[j].type = t3[j].type;
                sum += t3[j].bytes;
            }
            x.bytes = sum;
            x.type = t3[0].type;
            if (sum == 0) {
                err = "expert " + std::to_string(L) + "." + std::to_string(e) + " answers no bytes";
                return refuse(err);
            }
            ex_.push_back(x);
        }
    }
    if (ex_.empty()) {
        err = "resolved no experts out of " + first_path_;
        return refuse(err);
    }

    // 4. 128 MiB virtual banks. A bank's rows are consecutive, because a bank index numbers its rows from its own
    // first one (src/bank_split.hpp:173's first_row, and the row_base anchor src/l4_catalog.hpp:21 adds to it) --
    // so a gap in the model's layers closes the bank instead of folding across it.
    bk_.clear();
    VBank cur;
    bool open_bank = false;
    for (std::size_t k = 0; k < ex_.size(); ++k) {
        const Expert& x = ex_[k];
        if (open_bank && (cur.payload + x.bytes > book::BANK_BYTES || x.row != cur.first_row + cur.experts)) {
            bk_.push_back(cur);
            cur = VBank();
            open_bank = false;
        }
        if (!open_bank) {
            cur.index = (long long) bk_.size();
            cur.first_expert = (long long) k;
            cur.first_row = x.row;
            cur.experts = 0;
            cur.payload = 0;
            open_bank = true;
        }
        cur.experts += 1;
        cur.payload += x.bytes;
    }
    if (open_bank) bk_.push_back(cur);

    // 5. the stamp. A lease continues on a bank whose table says the same thing afterwards (the same three-figure
    // idea src/l4_catalog.hpp:279 uses for an asset); a table that resolved differently is a new lease.
    unsigned long long fold = 0;
    {
        std::string seed = model_id_ + "|" + std::to_string(nexp_) + "|" + std::to_string(nl_);
        fold = book::crc64_xz(seed.data(), seed.size(), fold);
    }
    for (std::size_t k = 0; k < bk_.size(); ++k) {
        const unsigned long long f[4] = {(unsigned long long) bk_[k].index, (unsigned long long) bk_[k].first_expert,
                                         (unsigned long long) bk_[k].first_row, bk_[k].payload};
        fold = book::crc64_xz(f, sizeof f, fold);
    }
    stamp_ = fold;
    c().experts.fetch_add((int) ex_.size(), std::memory_order_relaxed);
    c().banks.fetch_add((int) bk_.size(), std::memory_order_relaxed);
    ok_ = true;
    err.clear();
    return true;
}

// The whole load: pieces, headers, experts. Everything is header bytes -- no tensor body is read here, which is the
// promise the GGUF inspection of design 2.1 was made on and the reason boot can do this at all.
inline bool Table::load(const std::string& path, std::string& err) {
    err.clear();
    ok_ = false;
    why_.clear();
    ex_.clear();
    bk_.clear();
    shards_.clear();
    first_path_ = path;

    // The pieces beside it. A name that says "N-of-M" is a promise that the other M-1 sit in the same directory,
    // and a missing piece is a refusal: a table that resolved half a model would answer half a model's rows.
    std::vector<std::string> paths;
    {
        const std::size_t slash = path.find_last_of('/');
        const std::string dir = (slash == std::string::npos) ? std::string(".") : path.substr(0, slash);
        const std::string leaf = (slash == std::string::npos) ? path : path.substr(slash + 1);
        std::string stem, ext;
        long long total = 0;
        if (split_pieces(leaf, stem, ext, total) && total > 1) {
            for (long long k = 1; k <= total; ++k) {
                // Built out of strings rather than a fixed buffer: a shard stem is however long the operator named
                // it, and a snprintf that truncated one would look like a missing piece.
                std::string ka = std::to_string(k), ta = std::to_string(total);
                while (ka.size() < 5) ka = "0" + ka;
                while (ta.size() < 5) ta = "0" + ta;
                // split_pieces cuts the stem *before* the digits, separator dash included -- the name llama.cpp and
                // src/gguf.cpp:269 use -- so the reconstruction adds no dash of its own.
                paths.push_back(dir + "/" + stem + ka + "-of-" + ta + ext);
            }
        } else {
            paths.push_back(path);
        }
    }
    if (paths.size() > (std::size_t) kMaxShards) {
        err = path + " is split into " + std::to_string(paths.size()) + " pieces, and this table holds at most " +
              std::to_string(kMaxShards);
        return refuse(err);
    }

    std::map<std::string, long long> ints;
    std::map<std::string, std::string> strs;
    std::map<std::string, TensorInfo> by_name;
    for (std::size_t s = 0; s < paths.size(); ++s) {
        const int fd = ::open(paths[s].c_str(), O_RDONLY | O_CLOEXEC);
        if (fd < 0) {
            err = "cannot open " + paths[s] + ": " + std::strerror(errno);
            return refuse(err);
        }
        struct stat st;
        if (::fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) || st.st_size <= 0) {
            ::close(fd);
            err = paths[s] + " is not a regular file with bytes in it";
            return refuse(err);
        }
        const unsigned long long fsize = (unsigned long long) st.st_size;
        ShardInfo si;
        si.path = paths[s];
        si.size = fsize;
        shards_.push_back(si);

        std::vector<TensorInfo> shard_tensors;
        bool parsed = false;
        std::string perr;
        for (unsigned long long want = 1ULL << 20; want <= (256ULL << 20); want *= 4) {
            const unsigned long long n = want < fsize ? want : fsize;
            std::vector<unsigned char> buf;
            buf.resize((std::size_t) n);
            unsigned long long got = 0;
            bool bad = false;
            while (got < n) {
                const ssize_t r = ::pread(fd, buf.data() + got, (std::size_t) (n - got), (off_t) got);
                if (r < 0) {
                    if (errno == EINTR) continue;
                    bad = true;
                    perr = "cannot read the header of " + paths[s] + ": " + std::strerror(errno);
                    break;
                }
                if (r == 0) break;
                got += (unsigned long long) r;
            }
            if (bad) break;
            bool need_more = false;
            if (!parse_shard_header(buf.data(), got, fsize, (int) s, shard_tensors, ints, strs, need_more, perr)) break;
            if (!need_more) { parsed = true; break; }
            if (got >= fsize) {
                perr = paths[s] + ": the header does not end inside the file";
                break;
            }
        }
        ::close(fd);
        if (!parsed) {
            err = perr.empty() ? (paths[s] + ": the header could not be read") : (paths[s] + ": " + perr);
            return refuse(err);
        }
        // Two pieces claiming one tensor name is a split nobody cut correctly. The first one keeps it, and the
        // second is named in the sentence that refuses the file.
        for (std::size_t k = 0; k < shard_tensors.size(); ++k) {
            const TensorInfo& ti = shard_tensors[k];
            if (by_name.count(ti.name) != 0) {
                err = paths[s] + ": tensor " + ti.name + " is also claimed by an earlier piece";
                return refuse(err);
            }
            by_name[ti.name] = ti;
        }
    }
    return build_experts(ints, strs, by_name, err);
}

}  // namespace l6direct
}  // namespace fnx
