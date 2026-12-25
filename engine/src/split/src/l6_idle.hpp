//  Step 6b: quantize in the quiet window and crystallize the bank a ledger can name
//  (docs/step6_idle_quant_and_heterogeneous_routing_design.md 5.2, 5.3, 5.4, 7.2, 8-3 案 A).
//
//  Step 6a learned to *read* a GGUF where its experts actually sleep, and Step 5 moved banks that somebody had
//  already cut by hand. Step 6b is the step that turns bytes into a bank: an expert row still sitting in a dtype
//  this build cannot compute on gets re-encoded and crystallized into a 128 MiB `.bank128` with a real `.idx`, and
//  the ledger that names it is rewritten behind its own `.lock` while the run keeps answering tokens.
//
//  Three things make that safe to do next to a live decode, and all three are the shape Step 5c settled:
//
//    - the pass runs on the serve loop's own idle tick and reads the one phase witness `src/l4_stage.hpp:328-339`
//      publishes. `0` (quiet) is the only phase it works in; a window that starts while it is encoding stops it at
//      the next chunk boundary, and the next quiet boundary continues from the byte it stopped at -- the workspace
//      stays where it is. No thread is started here: armed or not, this header adds zero threads to a process;
//    - one row that cannot be encoded honestly stops the whole bank. A bank is one file, so a bank is
//      all-or-nothing exactly the way Step 5b's `StageGroup` is: the builder's `.new` dropped, nothing renamed, the
//      ledger untouched by one byte, the generation unchanged;
//    - the workspace is host RAM and it is bounded: one job live at a time, one bank of source bytes plus one bank
//      of encoded bytes, freed when the bank lands or when the row turns out to be unencodable. Nothing here
//      mlocks and nothing pins (design 5.3).
//
//  Two doors, both shut by default (design 7.2), and the second one is Step 4a's:
//
//    FNX_L6_IDLE_QUANT       the quantizer and the crystallization.
//    FNX_L4_CATALOG          the ledgers. A bank nobody can name is a file, not a bank.
//
//  A third knob, added by Step 6c and off with the other two: `FNX_L6_IDLE_DRAIN_OUT` hands a bank this pass
//  crystallized back to the kernel once it has landed, so the 128 MiB it charged the cgroup comes back. Off, the two
//  files are not even opened and the line keeps the 23 fields Step 6b's parsers read.
//
//  Off -- and in every run that has ever booted -- this is zero thread, zero allocation, zero drive byte read, zero
//  `.bank128` written and zero line printed: `pump()` answers on one cached door test, `boot_report()` answers on
//  the same one, and the word `l6idle` never enters the log. The 18 keys of `/v1/l2/status` do not change (design
//  5.4), and neither does any Step 5a / 5b / 5c / 6a log line: `fnx: l6idle:` is a new key, not a new field.
//
//  What Step 6b does *not* do, said plainly:
//
//    - it does not replace `engine/src/split/src/engine.cu:3136-3185` (`stage_row()`), so Step 2b's "no bulk
//      expansion" contract at a graduation boundary is untouched;
//    - it does not move the engine's own decode onto a crystallized bank -- that switch is Step 6c and it waits on
//      the memory figures of design 3.2, exactly as 6a's did;
//    - it does not write the differential targets. `FNX_L6_QUANT_TARGET=delta` names Step 4d's shelf
//      (`LOWRANK_DELTA` / `ACTIVE_CHAN_DELTA` / `BITPLANE_SLICE`, `bank128.hpp:77-79`) and is answered with a
//      refusal that says so: those three tags are Step 7's difference-saving port, and 6b leaves them as they are.
#pragma once

#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <atomic>
#include <exception>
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
#include "l6_direct.hpp"
#include "tensor_convert.hpp"
#include "tier_catalog.hpp"

namespace fnx {
namespace l6idle {

namespace book = fnx::bank128;
namespace conv = fnx::conv;
namespace l4bank = fnx::l4bank;
namespace l4cat = fnx::l4cat;
namespace l4stage = fnx::l4stage;
namespace l6d = fnx::l6direct;
namespace tier = fnx::tier;

// ------------------------------------------------------------------ the doors (design 7.2)
// One environment read per process for the door, held the way src/l4_catalog.hpp:66 and src/l6_direct.hpp:90 hold
// theirs: an operator editing the environment mid-run means "restart", and a function-local std::string here would
// be a static with a destructor on a path the loader has opinions about.
inline const char* idle_knob() {
    static const char* p = std::getenv("FNX_L6_IDLE_QUANT");
    return p ? p : "";
}

// The double door, and the second half is Step 4a's: with no ledger there is no asset to crystallize and no reader
// made aware of generations to hand the new table to.
inline bool idle_armed() {
    static const int v = l4cat::word_on(idle_knob()) ? 1 : 0;
    return v != 0 && l4cat::armed();
}

// How much of a row the pass takes before it looks at the phase witness again. 16 MiB is Step 5c's drain stride
// (`l4_stage.hpp:11.2`) and Step 6a's (`l6_direct.hpp:165`), so all three steps stop on the same boundary; and it
// is a whole number of 32-value Q8_0 blocks for every element width this pass reads (16 MiB / 4 = 4,194,304
// values, 16 MiB / 2 = 8,388,608), which is what lets a job stop in the middle and continue without redoing half a
// block.
inline unsigned long long chunk_bytes() {
    const char* p = std::getenv("FNX_L6_QUANT_CHUNK_MIB");
    if (!p || !*p) return 16ULL << 20;
    char* end = nullptr;
    const long long v = std::strtoll(p, &end, 10);
    if (end == p || v <= 0) return 16ULL << 20;
    const unsigned long long got = (unsigned long long) v * (1ULL << 20);
    return got > (128ULL << 20) ? (128ULL << 20) : got;
}

// How long the gate may hold a chunk while a window is in flight -- the same number and the same meaning as Step
// 5c's `FNX_L5_STAGE_GATE_MAX_WAIT_MS` and Step 6a's `FNX_L6_DIRECT_GATE_MAX_WAIT_MS`. A *copy* past the ceiling
// goes on rather than starve (design 11.1); 6b has something 5c does not, a workspace it can keep, so past the
// ceiling it releases the job and the next quiet window continues from the byte it stopped at. Neither answer
// throws work away, and neither lets a long inference run starve the queue forever.
inline long long gate_max_wait_ms() {
    const char* p = std::getenv("FNX_L6_QUANT_MAX_WAIT_MS");
    if (!p || !*p) return 20000;
    char* end = nullptr;
    const long long v = std::strtoll(p, &end, 10);
    if (end == p || v < 0) return 20000;
    return v > 3600000 ? 3600000 : v;
}

// Which format the pass aims at (design 8-3, 案 A = `mother`). `delta` is Step 4d's shelf, which 6b deliberately
// does not write: the three difference tags are Step 7's saving port and their contract is already settled.
inline std::string target_mode() {
    const char* p = std::getenv("FNX_L6_QUANT_TARGET");
    if (!p || !*p) return "mother";
    return p;
}

// FNX_L6_IDLE_DRAIN_OUT (Step 6c, design 3.4-3): a crystallized bank is 128 MiB of bytes this process just wrote and
// will not look at again until a route asks for the row. Left alone, those pages stay charged to the process's own
// cgroup, and a cgroup is exactly what a 16 GB class run is bounded by -- measured on the working drive
// (logs/tmp/s6c_probe/cg_pressure.sh, 2026-12-25): a 256 MiB file has this group's memory.current at 273,371,136,
// and one posix_fadvise(POSIX_FADV_DONTNEED) after the fsync takes it to 6,742,016 with oom_kill 0. The ask is
// reversible by construction: the bytes are already on the drive -- build_bank fsyncs before it renames -- so the
// worst a hand-back costs a later reader is the re-read it would have paid anyway once the kernel wanted the pages.
// It is OFF by default, so a run that says nothing keeps every page the kernel gave it and asks no syscall.
inline bool out_drain_on() {
    static const int v = l4cat::word_on(std::getenv("FNX_L6_IDLE_DRAIN_OUT")) ? 1 : 0;
    return v != 0;
}

// ------------------------------------------------------------------ what the pass counts
// Atomics and nothing else, the shape src/l4_stage.hpp:1135 and src/l6_direct.hpp:183 settled on: the idle tick
// writes them, and a reader -- a test, or the line below -- may read them at any moment without a lock.
struct Counters {
    std::atomic<int> jobs{0};           // keys that ever entered the book
    std::atomic<int> claimed{0};        // ... of which a tick took ownership of
    std::atomic<int> landed{0};         // ... of which a bank and an index landed and a ledger names them
    std::atomic<int> refused{0};        // a step answered with a sentence and no bank
    std::atomic<int> skipped{0};        // nothing to do: the rows already live in a bank, or the bank vanished
    std::atomic<int> abandoned{0};      // a live job released at the gate ceiling, workspace kept for the next window
    std::atomic<int> parked{0};         // kMaxFails refusals in a row, after which the key stops asking
    std::atomic<int> rows_quant{0};     // rows this pass re-encoded into the target type
    std::atomic<int> rows_pass{0};      // rows that went through unchanged -- counted, because silence is a bug
    std::atomic<int> rows_refused{0};   // a row this build cannot encode (unknown type, partial block, NaN or Inf)
    std::atomic<unsigned long long> bytes_in{0};
    std::atomic<unsigned long long> bytes_out{0};
    std::atomic<int> src_reads{0};      // virtual banks gathered out of a GGUF for a crystallization
    std::atomic<unsigned long long> src_bytes{0};
    std::atomic<int> drain_calls{0};    // the posix_fadvise(DONTNEED) those reads caused (counted by 6a's path)
    std::atomic<unsigned long long> drain_bytes{0};
    std::atomic<int> gated{0};          // chunk boundaries held by the phase gate
    std::atomic<long long> gate_ms{0};  // ... and the milliseconds they slept
    std::atomic<int> republished{0};    // generations the landed banks turned over
    std::atomic<int> out_drain_calls{0};  // 6c: the DONTNEED asks that handed a freshly landed bank back
    std::atomic<unsigned long long> out_drain_bytes{0};
    std::atomic<long long> ms{0};       // milliseconds spent reading, encoding, landing and rewriting
};

inline Counters& c() {
    static Counters k;
    return k;
}

inline long long now_ms() {
    return (long long) std::chrono::duration_cast<std::chrono::milliseconds>(
               std::chrono::steady_clock::now().time_since_epoch()).count();
}

// ------------------------------------------------------------------ the per-layer target table (案 A)
// The mother ship carries a graded scheme, and what the engine actually computes on is decided per tensor name by
// `conv::wanted_type()` (`tensor_convert.hpp:243`, called from `gguf.cpp:190`): Q8_0 for the dense matrices, the
// shared experts, the embeddings and the projections, F32 for the routers and injections, and *left alone* for the
// routed experts -- which is why the working 8010 logs `676 dense/small tensors converted to Q8_0/F32 at load` and
// keeps every IQ and K-quant type it shipped with (design 2.4, measured).
//
// 6b crystallizes expert rows, whose source type is the model's, so the table can only answer:
//
//   - f32 / f16 / bf16 -> Q8_0: the one re-encode this host build can both do and check (`conv::quantize_q8_0`,
//     `tensor_convert.hpp:231`), and exactly what the engine does at load for the rows it converts;
//   - a type that is already an answer (q8_0 and friends) -> unchanged;
//   - a graded IQ or K-quant type -> unchanged, and counted. The host has readers for those (`dequantize`) but only
//     q8_0 for an encoder, and guessing a bytes-per-block layout for IQ3_S would land a bank whose payload means
//     something to nobody. A row that passes through is a row the next decode reads byte for byte as the model
//     wrote it, which is the only answer that cannot corrupt a token;
//   - a type not in the dictionary at all -> a refusal that names it.
inline uint32_t target_type_for(uint32_t src) {
    if (src == T_F32 || src == T_F16 || src == T_BF16) return T_Q8_0;
    return src;
}

inline bool encodable_from(uint32_t src) {
    return src == T_F32 || src == T_F16 || src == T_BF16;
}

// ------------------------------------------------------------------ the plan for one bank
// One row of a bank and the three extents it is cut out of. `out_start` is where the row's bytes sit inside the
// bank: src/bank128.hpp:1691's build_bank lays rows end to end from zero in row order and writes that position
// into the index, so planning the same way is not a second opinion -- it is the only layout the builder accepts.
struct ExtPlan {
    unsigned long long src_off = 0;      // absolute offset of the extent inside the shard it sleeps in
    std::size_t ws_off = 0;              // ... and where it sits inside the gathered workspace: not the same number
    unsigned long long src_bytes = 0;
    std::size_t out_off = 0;             // absolute offset of its encoded bytes inside the bank's payload
    std::size_t out_bytes = 0;
    uint32_t type = 0;                   // the ggml type the header stated
    bool encode = false;                 // false is a pass-through, and it is counted as one
};

struct RowPlan {
    long long row_id = -1;
    unsigned long long first_src_off = 0;   // the outer span the index bounds the cut with, low end
    std::size_t out_start = 0;              // where this row begins inside the bank
    std::size_t out_bytes = 0;              // ... and how long it is there
    uint32_t out_type = 0;                  // what the row's bytes mean after the pass (0xFFFFFFFF = mixed)
    bool same_type = false;                 // all three extents carry one ggml name
    std::string why;                        // the refusal's sentence, when this row has one
    ExtPlan e[3];
};

enum : int { kMaxRowsPerBank = 4096 };

// The pass's own phase, one field of one Job: the states of design 5.2. pump() is the only thing that moves between
// them, and it moves forward only -- a job that fails goes back to PhIdle with its workspace dropped.
enum Phase : int {
    PhIdle = 0,     // no workspace, nothing claimed
    PhRead,         // the source bank is being gathered (6a's read path, with its drain and its own gate)
    PhQuant,        // encoding chunk by chunk: the only state the phase witness can interrupt
    PhLand          // build_bank's verify / fsync / rename, then the ledger, then the generation
};

// One crystallization. Two buffers (the gathered source and the encoded bank), a position inside the plan, and the
// cooldown bookkeeping Step 5b's job table settled on (`l4_stage.hpp:304-316`) because the question is the same.
struct Job {
    bool used = false;
    bool parked = false;
    bool live = false;              // a tick owns this job right now, and a second pump() takes another
    unsigned long long key = 0, stamp = 0;
    long long table = -1, vbank = -1;
    long long first_ms = 0, cool_ms = 0, t0 = 0;
    int fails = 0;
    Phase phase = PhIdle;
    std::vector<RowPlan> plan;
    std::vector<unsigned char> src;    // the gathered bank, kept while the job is being worked
    std::vector<unsigned char> out;    // the encoded bank, filled chunk by chunk
    std::size_t seg = 0;               // row index * 3 + extent index of the chunk being encoded
    unsigned long long seg_done = 0;   // ... and how many source bytes of that extent are already encoded
};

enum : int { kSlots = 32 };
inline constexpr long long kCoolMs = 2000;     // how long a refused or paused key waits before it is worth a tick
inline constexpr int kMaxFails = 5;            // refusals in a row before the key is parked

struct IdleBook {
    std::mutex mu;                   // the book only: never held across a read, an encode, a write or a hook
    Job job_[kSlots];                // fixed, inline: an armed run allocates 32 records and no thread
    std::vector<long long> cursor;   // the next virtual bank per table this pass has not looked at
    bool booted = false;
    long long booted_ms = 0;
    int tables = 0;
    long long banks = 0;
    long long rows_answered = 0;     // rows that already live inside a bank at boot, so they are not work
    long long rows_left = 0;
    std::string last_why;
};

inline IdleBook& idle_book() {
    static IdleBook ib;
    return ib;
}

// One name for one virtual bank. The multiplier is a large odd prime for the same reason src/l6_direct.hpp:1076
// uses one: bank numbers are small and dense, and two tables' bank 0 must not collide.
inline unsigned long long job_key(long long table, long long vbank) {
    return (unsigned long long) table * 0x9E3779B97F4A7C15ULL + (unsigned long long) vbank + 0x6c366369ULL;
}

// The book's own question, answered under the mutex with a reason, because the caller has to do three different
// things with three different answers (src/l6_idle.hpp's next_work). A parked key is history the sweep may walk
// past; a live or cooling key is a bank the cursor should sit on until it is worth trying again. The caller holds
// Book::mu (the order this header keeps is Book::mu -> IdleBook::mu, never the other way, and never either across
// a drive).
enum : int { kClaimed = 0, kClaimParked = 1, kClaimCooling = 2, kClaimFull = 3 };

inline int claim_key_locked(unsigned long long key, unsigned long long stamp, long long table, long long vbank) {
    IdleBook& IB = idle_book();
    Job* cold = nullptr;
    Job* stale = nullptr;             // a parked record: the sweep has walked past it, so its slot is reusable
    for (int q = 0; q < kSlots; ++q) {
        Job& j = IB.job_[q];
        if (!j.used) {
            if (!cold) cold = &j;
            continue;
        }
        if (j.key != key) {
            if (j.parked && !stale) stale = &j;
            continue;
        }
        if (j.parked) return kClaimParked;
        if (j.live) return kClaimCooling;
        if (j.cool_ms > now_ms()) return kClaimCooling;
        j.stamp = stamp;
        return kClaimed;
    }
    if (!cold) cold = stale;
    if (!cold) return kClaimFull;     // a full book is a full queue: one bank of patience, not a stolen workspace
    cold->used = true;
    cold->parked = false;
    cold->live = false;
    cold->key = key;
    cold->stamp = stamp;
    cold->table = table;
    cold->vbank = vbank;
    cold->first_ms = now_ms();
    cold->cool_ms = 0;
    cold->fails = 0;
    cold->phase = PhIdle;
    cold->seg = 0;
    cold->seg_done = 0;
    c().jobs.fetch_add(1, std::memory_order_relaxed);
    return kClaimed;
}

inline Job* find_key_locked(long long table, long long vbank) {
    IdleBook& IB = idle_book();
    for (int q = 0; q < kSlots; ++q)
        if (IB.job_[q].used && IB.job_[q].table == table && IB.job_[q].vbank == vbank) return &IB.job_[q];
    return nullptr;
}

// The next virtual bank worth crystallizing, in table order and inside a table in bank order. Three answers move the
// cursor and one does not, and the one that does not is what makes the cooldown real:
//
//   - every row of the bank already answers out of a real bank -- after a cut, after a promotion, and after this
//     pass itself, which *is* the steady state -- counted as a skip, and the cursor walks past it;
//   - the key is parked, kMaxFails refusals in a row: the cursor walks past it too, because a bank this build has
//     given up on must not hold up the sweep behind it;
//   - the key is cooling: the cursor stays on this bank and the table answers "nothing yet", so the bank that failed
//     is the first thing tried once its cooldown has run rather than a bank the sweep walked past for good.
//
// release_failed() rewinds the cursor to the bank that failed, and a tick that finds that bank cooling costs one
// answer lookup per row and no drive byte -- which is the whole reason a steady armed run costs a compare and not a
// re-scan (design 5.2's "a tick that lands while a window is answering tokens costs one door test and nothing
// else"). Other tables are still walked, so one impossible bank never starves another model's queue.
inline bool next_work(long long& table_out, long long& vbank_out) {
    l6d::Book& B = l6d::book_state();
    IdleBook& IB = idle_book();
    std::lock_guard<std::mutex> gb(B.mu);
    for (std::size_t k = 0; k < B.tables.size() && k < IB.cursor.size(); ++k) {
        for (;;) {
            long long vb = -1;
            {
                std::lock_guard<std::mutex> gi(IB.mu);
                if (IB.cursor[k] >= (long long) B.tables[k]->bank_count()) break;
                vb = IB.cursor[k];
            }
            bool past = false;
            const l6d::VBank* b = B.tables[k]->bank(vb);
            if (!b || b->experts <= 0) {
                c().skipped.fetch_add(1, std::memory_order_relaxed);
                past = true;
            } else {
                bool all_in = true;
                {
                    l4cat::Guard tab;
                    tab.take(l4bank::pointed_ledger());
                    if (tab) {
                        for (int q = 0; q < b->experts; ++q) {
                            const l4cat::Answer* a = tab->answer(b->first_row + q);
                            if (!(a && a->bank)) { all_in = false; break; }
                        }
                    } else {
                        all_in = false;
                    }
                }
                if (all_in) {
                    c().skipped.fetch_add(1, std::memory_order_relaxed);
                    past = true;
                } else {
                    const int got = claim_key_locked(job_key((long long) k, vb), B.tables[k]->stamp(),
                                                     (long long) k, vb);
                    if (got == kClaimed) {
                        std::lock_guard<std::mutex> gi(IB.mu);
                        IB.cursor[k] = vb + 1;
                        table_out = (long long) k;
                        vbank_out = vb;
                        return true;
                    }
                    past = (got == kClaimParked);   // cooling: sit on this bank, and try the next table
                }
            }
            if (past) {
                std::lock_guard<std::mutex> gi(IB.mu);
                if (IB.cursor[k] <= vb) IB.cursor[k] = vb + 1;
            }
        }
    }
    return false;
}

// ------------------------------------------------------------------ the line
// One line, the way src/l4_stage.hpp:1461 and src/l6_direct.hpp:1485 do it: the event's own words first, then the
// running totals, and never one while the door is shut. The key is `l6idle:`; nothing in Step 5a, 5b, 5c or 6a
// greps for it, so every existing parser keeps exactly the fields it had -- this is a new line in the file, not a
// new field in theirs (design 5.4).
// The clause the drain adds, in the same shape as the source-side clause beside it. Built before the print so the
// fprintf's argument list stays a list. Empty when the knob has asked for nothing, which is how the line keeps the
// 23 fields every Step 6b parser reads (design 5.4).
inline std::string out_drain_text() {
    Counters& k = c();
    const int calls = (int) k.out_drain_calls.load(std::memory_order_relaxed);
    if (!calls) return std::string();
    return ", out drain " + std::to_string(calls) + " call(s) " +
           std::to_string((unsigned long long) (k.out_drain_bytes.load(std::memory_order_relaxed) >> 20)) + " MiB";
}

inline void say(const char* what, bool ok, const std::string& detail, const std::string& why, long long ms,
                unsigned long long from_gen, unsigned long long to_gen) {
    if (!idle_armed()) return;
    Counters& k = c();
    std::fprintf(stderr,
                 "fnx: l6idle: %s: ok=%d %s in %lld ms: gen %llu -> %llu; totals jobs %d (claimed %d, landed %d, "
                 "refused %d, skipped %d, abandoned %d, parked %d), rows %d quant / %d pass / %d refused, bytes "
                 "%llu MiB in -> %llu MiB out, reads %d bank %llu MiB, drains %d src call(s) %llu MiB, gated %d "
                 "(%lld ms paused), republish %d%s%s%s\n",
                 what ? what : "l6idle", ok ? 1 : 0, detail.empty() ? std::string("-").c_str() : detail.c_str(), ms,
                 from_gen, to_gen,
                 (int) k.jobs.load(std::memory_order_relaxed), (int) k.claimed.load(std::memory_order_relaxed),
                 (int) k.landed.load(std::memory_order_relaxed), (int) k.refused.load(std::memory_order_relaxed),
                 (int) k.skipped.load(std::memory_order_relaxed), (int) k.abandoned.load(std::memory_order_relaxed),
                 (int) k.parked.load(std::memory_order_relaxed),
                 (int) k.rows_quant.load(std::memory_order_relaxed), (int) k.rows_pass.load(std::memory_order_relaxed),
                 (int) k.rows_refused.load(std::memory_order_relaxed),
                 (unsigned long long) (k.bytes_in.load(std::memory_order_relaxed) >> 20),
                 (unsigned long long) (k.bytes_out.load(std::memory_order_relaxed) >> 20),
                 (int) k.src_reads.load(std::memory_order_relaxed),
                 (unsigned long long) (k.src_bytes.load(std::memory_order_relaxed) >> 20),
                 (int) k.drain_calls.load(std::memory_order_relaxed),
                 (unsigned long long) (k.drain_bytes.load(std::memory_order_relaxed) >> 20),
                 (int) k.gated.load(std::memory_order_relaxed), (long long) k.gate_ms.load(std::memory_order_relaxed),
                 (int) k.republished.load(std::memory_order_relaxed),
                 out_drain_on() ? out_drain_text().c_str() : "",
                 why.empty() ? "" : " -- ", why.c_str());
    std::fflush(stderr);
}

// ------------------------------------------------------------------ the plan, made once per job
// Three extents per row and one answer per extent from the table above. A refusal stops the bank, because a bank is
// one file: half a crystallized bank is a bank with a row nobody can compute on.
inline bool plan_bank(long long table_idx, long long vbank, std::vector<RowPlan>& plan, std::string& why) {
    plan.clear();
    why.clear();
    l6d::Book& B = l6d::book_state();
    const l6d::Table* t = nullptr;
    {
        std::lock_guard<std::mutex> g(B.mu);
        if (table_idx < 0 || (std::size_t) table_idx >= B.tables.size()) {
            why = "the table book has no entry " + std::to_string(table_idx);
            return false;
        }
        t = B.tables[(std::size_t) table_idx].get();
    }
    const l6d::VBank* b = t->bank(vbank);
    if (!b) {
        why = "virtual bank " + std::to_string(vbank) + " is not in table " + std::to_string(table_idx);
        return false;
    }
    if (b->experts <= 0 || b->experts > kMaxRowsPerBank) {
        why = "virtual bank " + std::to_string(vbank) + " holds " + std::to_string(b->experts) +
              " expert(s), outside the 1..4096 one crystallization plans";
        return false;
    }
    const std::string mode = target_mode();
    if (mode != "mother") {
        why = "FNX_L6_QUANT_TARGET=" + mode + " is Step 7's difference shelf (the three Step 4d tags of "
              "src/bank128.hpp:77-79); Step 6b writes the mother ship's own format (design 8-3, 案 A), so either "
              "set target=mother or land the difference with the tool that owns it";
        return false;
    }
    // Two addresses per extent, and mixing them up is the subtlest bug this header can have: `src_off` is where the
    // bytes sleep in the GGUF, which is what the index records and what invalidation is measured against, while
    // `ws_off` is where the gathered workspace holds them -- read_bank() lays the extents end to end from zero, so
    // after the first extent of the first row the two are never the same number again.
    std::size_t at = 0, ws_at = 0;
    for (int q = 0; q < b->experts; ++q) {
        const l6d::Expert* x = t->expert(b->first_expert + q);
        if (!x) {
            why = "virtual bank " + std::to_string(vbank) + " lost expert " + std::to_string(q);
            return false;
        }
        RowPlan rp;
        rp.row_id = b->first_row + q;
        rp.out_start = at;
        bool same = true;
        for (int k = 0; k < 3; ++k) {
            const l6d::Extent& en = x->e[k];
            int block = 0, bpr = 0;
            if (!l6d::ggml_shape(en.type, block, bpr)) {
                why = "expert " + std::to_string(x->ordinal) + " extent " + std::to_string(k) + " names ggml type " +
                      std::to_string(en.type) + ", which this build has no shape for";
                c().rows_refused.fetch_add(1, std::memory_order_relaxed);
                plan.clear();
                return false;
            }
            if (en.bytes == 0 || en.bytes % (unsigned long long) bpr != 0) {
                why = "expert " + std::to_string(x->ordinal) + " extent " + std::to_string(k) + " is " +
                      std::to_string(en.bytes) + " bytes, not a whole number of " + l6d::ggml_name(en.type) +
                      " values";
                c().rows_refused.fetch_add(1, std::memory_order_relaxed);
                plan.clear();
                return false;
            }
            ExtPlan ep;
            ep.src_off = en.off;
            ep.ws_off = ws_at;
            ep.src_bytes = en.bytes;
            ep.type = en.type;
            ep.out_off = at;
            if (encodable_from(en.type)) {
                const unsigned long long vals = en.bytes / (unsigned long long) bpr;
                if (vals % 32 != 0) {
                    why = "expert " + std::to_string(x->ordinal) + " extent " + std::to_string(k) + " holds " +
                          std::to_string(vals) + " values, not a whole number of 32-value Q8_0 blocks";
                    c().rows_refused.fetch_add(1, std::memory_order_relaxed);
                    plan.clear();
                    return false;
                }
                ep.encode = true;
                ep.out_bytes = (std::size_t) (vals / 32ULL * 34ULL);
            } else {
                ep.encode = false;
                ep.out_bytes = (std::size_t) en.bytes;
            }
            at += ep.out_bytes;
            ws_at += (std::size_t) en.bytes;
            rp.e[k] = ep;
            if (k == 0) rp.first_src_off = en.off;
            if (en.type != x->e[0].type) same = false;
        }
        rp.out_bytes = at - rp.out_start;
        rp.same_type = same;
        rp.out_type = same ? target_type_for(x->e[0].type) : 0xFFFFFFFFu;
        plan.push_back(rp);
    }
    if (at == 0 || at > book::BANK_BYTES) {
        why = "the crystallized bank would hold " + std::to_string(at) + " bytes of rows, outside 1.." +
              std::to_string(book::BANK_BYTES) + " (design 3.2's one bank, and 6b does not split one across files)";
        plan.clear();
        return false;
    }
    return true;
}

// ------------------------------------------------------------------ one chunk of the encode
// Answers 1 when a chunk went through, 0 when the gate is holding the job (the witness says hot and the ceiling has
// run out) and -1 with a sentence when the row cannot be encoded. `seg` / `seg_done` say exactly where the job is,
// so the next quiet window picks up at the byte this one stopped at -- and a chunk never splits a 32-value block,
// so "continue from here" never means "redo half a block".
inline int encode_chunk(Job& j, std::string& why) {
    const std::size_t nsegs = j.plan.size() * 3;
    if (j.seg >= nsegs) return 1;
    const RowPlan& rp = j.plan[j.seg / 3];
    const ExtPlan& ep = rp.e[j.seg % 3];
    if (j.seg_done >= ep.src_bytes) { ++j.seg; j.seg_done = 0; return 1; }

    // The gate, at a chunk boundary and nowhere else (design 5.2). -1 means nobody published a phase, and a pass
    // that waited for a witness nobody publishes is a pass that never finishes.
    if (l4stage::phase_now() == l4stage::kPhaseHot) {
        long long spent = 0;
        const long long ceiling = gate_max_wait_ms();
        while (l4stage::phase_now() == l4stage::kPhaseHot && spent < ceiling) {
            std::this_thread::sleep_for(std::chrono::milliseconds(l4stage::kGateStepMs));
            spent += l4stage::kGateStepMs;
            c().gated.fetch_add(1, std::memory_order_relaxed);
            c().gate_ms.fetch_add(l4stage::kGateStepMs, std::memory_order_relaxed);
        }
        if (l4stage::phase_now() == l4stage::kPhaseHot) return 0;
    }

    int block = 0, bpr = 0;
    if (!l6d::ggml_shape(ep.type, block, bpr)) {
        why = "row " + std::to_string(rp.row_id) + " lost its ggml shape in the middle of a pass";
        return -1;
    }
    const unsigned long long left = ep.src_bytes - j.seg_done;
    const unsigned long long take_bytes = (left < chunk_bytes()) ? left : chunk_bytes();
    if (ep.ws_off + j.seg_done + take_bytes > j.src.size() ||
        ep.out_off + (std::size_t) (ep.encode ? (take_bytes / (unsigned long long) bpr / 32ULL * 34ULL)
                                              : (std::size_t) take_bytes) > j.out.size()) {
        why = "row " + std::to_string(rp.row_id) + " would write outside the workspace this pass allocated";
        return -1;
    }
    const unsigned char* sp = j.src.data() + ep.ws_off + j.seg_done;

    if (!ep.encode) {
        unsigned char* dp = j.out.data() + ep.out_off + j.seg_done;
        std::memcpy(dp, sp, (std::size_t) take_bytes);
        j.seg_done += take_bytes;
        c().bytes_out.fetch_add(take_bytes, std::memory_order_relaxed);
        if (j.seg_done >= ep.src_bytes) { ++j.seg; j.seg_done = 0; }
        return 1;
    }

    const unsigned long long vals = take_bytes / (unsigned long long) bpr;
    if (vals % 32 != 0) {
        why = "row " + std::to_string(rp.row_id) + " would encode " + std::to_string(vals) +
              " values in one chunk, which is not a whole number of Q8_0 blocks (FNX_L6_QUANT_CHUNK_MIB has to be a "
              "whole number of mebibytes)";
        return -1;
    }
    std::vector<float> f((std::size_t) vals);
    try {
        conv::dequantize(ep.type, sp, (std::size_t) vals, f.data());
    } catch (const std::exception& ex) {
        why = "row " + std::to_string(rp.row_id) + " could not be read as " + l6d::ggml_name(ep.type) + ": " +
              ex.what();
        return -1;
    }
    for (std::size_t v = 0; v < f.size(); ++v) {
        if (!std::isfinite(f[v])) {
            why = "row " + std::to_string(rp.row_id) + " holds a value that is not a number, at value " +
                  std::to_string(j.seg_done + v) + " -- a bank of NaNs is not worth crystallizing";
            return -1;
        }
    }
    unsigned char* dp = j.out.data() + ep.out_off + (std::size_t) (j.seg_done / (unsigned long long) bpr / 32ULL * 34ULL);
    conv::quantize_q8_0(f.data(), (std::size_t) vals, dp);
    j.seg_done += take_bytes;
    c().bytes_out.fetch_add(vals / 32ULL * 34ULL, std::memory_order_relaxed);
    if (j.seg_done >= ep.src_bytes) { ++j.seg; j.seg_done = 0; }
    return 1;
}

// The three ways a job stops. A failure drops the workspace and cools the key down, past kMaxFails parking it: a
// bank this build cannot encode is a fact about the model, not something an hour of retrying fixes. A pause at the
// gate ceiling keeps the workspace, because the whole point of 6b's job table is that the next quiet window
// continues instead of starting over. A landed bank retires the slot: the cursor has moved past it and the rows
// answer from a bank now, so a fourth `quantize:` line for the same bank would be a tick burning 128 MiB for news.
inline void release_failed(Job& j, const std::string& why) {
    std::vector<unsigned char>().swap(j.src);
    std::vector<unsigned char>().swap(j.out);
    j.plan.clear();
    j.seg = 0;
    j.seg_done = 0;
    j.phase = PhIdle;
    j.live = false;
    ++j.fails;
    j.cool_ms = now_ms() + kCoolMs;
    IdleBook& IB = idle_book();
    std::lock_guard<std::mutex> g(IB.mu);
    // The cursor comes back to the bank that failed: without this the sweep would walk past a bank whose only
    // offence was one unreadable extent, and the cooldown below would never be consulted again.
    if (j.table >= 0 && (std::size_t) j.table < IB.cursor.size() && IB.cursor[(std::size_t) j.table] > j.vbank)
        IB.cursor[(std::size_t) j.table] = j.vbank;
    if (j.fails >= kMaxFails && !j.parked) {
        j.parked = true;
        c().parked.fetch_add(1, std::memory_order_relaxed);
    }
    if (!why.empty()) IB.last_why = why;
}

inline void release_paused(Job& j) {
    j.live = false;                       // the buffers and the position stay: this is a pause, not a start-over
    j.cool_ms = now_ms() + kCoolMs;
}

inline void release_done(Job& j) {
    std::vector<unsigned char>().swap(j.src);
    std::vector<unsigned char>().swap(j.out);
    j.plan.clear();
    j.seg = 0;
    j.seg_done = 0;
    j.phase = PhIdle;
    j.live = false;
    j.cool_ms = 0;
    IdleBook& IB = idle_book();
    std::lock_guard<std::mutex> g(IB.mu);
    j.used = false;                        // retired: the slot goes back to the queue
}

// ------------------------------------------------------------------ the three land steps
// build_bank() is the whole of `.tmp` -> verify -> fsync -> rename (src/bank128.hpp:1691); the gather hands it the
// encoded rows instead of pread'ing a file, and the index still names the GGUF original as its source with the
// outer span of the extents the bank was cut out of -- so invalidation is measured against the model and not
// against whatever workspace this pass happened to use (design 5.3).
struct MemGather {
    const Job* job = nullptr;
};

inline bool mem_gather_read(const void* handle, long long row_id, char* dst, std::size_t n) {
    const MemGather* g = (const MemGather*) handle;
    if (!g || !g->job) return false;
    const Job& j = *g->job;
    for (std::size_t k = 0; k < j.plan.size(); ++k) {
        const RowPlan& rp = j.plan[k];
        if (rp.row_id != row_id) continue;
        if (rp.out_bytes != n) return false;
        if (rp.out_start + n > j.out.size()) return false;
        std::memcpy(dst, j.out.data() + rp.out_start, n);
        return true;
    }
    return false;
}

// Does the ledger already name this bank? A pass that re-crystallizes what a previous run landed would rewrite an
// asset that is already there (append_asset answers "ok" for that) and turn the generation for nothing.
inline bool ledger_names_asset(const std::string& manifest_path, const std::string& knob) {
    tier::Manifest man;
    std::string err;
    if (!tier::load_manifest(manifest_path, man, err)) return false;
    for (std::size_t k = 0; k < man.assets.size(); ++k)
        if (man.assets[k].path_knob == knob) return true;
    return false;
}

// Two files, one ask each: the bank, and the index that names its rows. A file that is not there (an index the
// builder left behind, a drive that refused the rename) is skipped rather than an error -- a hand-back that did not
// happen is a page cache that stayed, never a failed job.
inline void drain_landed(const std::string& bank_path) {
    if (!out_drain_on()) return;
    const std::string paths[2] = {bank_path, book::idx_path(bank_path)};
    for (int i = 0; i < 2; ++i) {
        const int fd = ::open(paths[i].c_str(), O_RDONLY | O_CLOEXEC, 0644);
        if (fd < 0) continue;
        struct stat st;
        const unsigned long long n = (::fstat(fd, &st) == 0 && st.st_size > 0) ? (unsigned long long) st.st_size : 0;
        if (::posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED) == 0 && n != 0) {
            c().out_drain_calls.fetch_add(1, std::memory_order_relaxed);
            c().out_drain_bytes.fetch_add(n, std::memory_order_relaxed);
        }
        ::close(fd);
    }
}

inline bool land_job(Job& j, std::string& why, unsigned long long* gen_out = nullptr) {
    const long long t0 = now_ms();
    const unsigned long long from_gen = l6d::current_gen();
    l6d::Book& B = l6d::book_state();
    l6d::SourceAsset sa;
    {
        std::lock_guard<std::mutex> g(B.mu);
        if (j.table < 0 || (std::size_t) j.table >= B.src.size()) {
            why = "the table book has no source asset " + std::to_string(j.table);
            return false;
        }
        sa = B.src[(std::size_t) j.table];
    }
    if (sa.src_knob.empty()) {
        why = "no environment entry names " + sa.path_knob + " as a bare ${NAME}, and a bank index has to record the "
              "file it was crystallized from in that shape (src/bank128.hpp:859)";
        return false;
    }
    std::string dir;
    if (sa.nvme_knob.empty()) {
        why = "the ledger " + sa.manifest_path + " declares no nvme tier, so a crystallized bank has nowhere to land";
        return false;
    }
    if (!book::resolve_ref(sa.nvme_knob, dir, why)) return false;

    const std::string leaf = "l6idle-" + std::to_string(j.vbank) + ".bank128";
    const std::string final_path = dir + "/" + leaf;
    const std::string knob = sa.nvme_knob + "/" + leaf;

    std::size_t payload = 0;
    for (std::size_t k = 0; k < j.plan.size(); ++k) payload += j.plan[k].out_bytes;

    book::Idx sealed;
    bool have = false;
    {
        struct stat st;
        if (::stat(final_path.c_str(), &st) == 0 && S_ISREG(st.st_mode)) {
            book::Idx old;
            std::string verr;
            if (book::load_idx(book::idx_path(final_path), old, verr) && book::verify_bank(final_path, old, verr)) {
                sealed = std::move(old);
                have = true;
            } else {
                why = final_path + " is already there and is not a bank this build can verify: " + verr;
                return false;
            }
        }
    }
    if (!have) {
        book::BuildIn in;
        in.family = sa.family;
        in.model_id = sa.model_id;
        in.bank_index = j.vbank;
        in.tag = book::TagGgufRow;
        in.payload_class = sa.payload_class;
        in.tier_hint = "nvme";
        in.dirty = false;
        in.source.file_format = "gguf";
        in.source.path_knob = sa.src_knob;
        // The source record's dtype is the model's answer for the whole bank, and empty is the honest answer when a
        // bank does not have one (src/bank128.hpp:876 allows it; src/l6_direct.hpp:1318 does the same for a cut).
        bool one_name = true;
        std::string nm;
        for (std::size_t k = 0; k < j.plan.size() && one_name; ++k) {
            const RowPlan& rp = j.plan[k];
            if (!rp.same_type) { one_name = false; break; }
            const std::string s = l6d::ggml_name(rp.e[0].type);
            if (nm.empty()) nm = s;
            else if (nm != s) one_name = false;
        }
        in.source.dtype = one_name ? nm : std::string();
        unsigned long long lo = 0, hi = 0;
        bool first_span = true;
        for (std::size_t k = 0; k < j.plan.size(); ++k) {
            const RowPlan& rp = j.plan[k];
            for (int q = 0; q < 3; ++q) {
                const unsigned long long s0 = rp.e[q].src_off, s1 = rp.e[q].src_off + rp.e[q].src_bytes;
                if (first_span) { lo = s0; hi = s1; first_span = false; }
                if (s0 < lo) lo = s0;
                if (s1 > hi) hi = s1;
            }
        }
        in.source.payload_off = lo;
        in.source.payload_bytes = hi - lo;
        for (std::size_t k = 0; k < j.plan.size(); ++k) {
            const RowPlan& rp = j.plan[k];
            book::Slice s;
            s.row_id = rp.row_id;
            // Slice::p names where the row's first span sits inside the recorded payload range, so the range keeps
            // its meaning even though the bytes arrive through a gather (src/bank128.hpp:1675-1680).
            s.p = (std::size_t) (rp.first_src_off - lo);
            s.n = rp.out_bytes;
            s.dtype = "f32";
            // A row the pass re-encoded names the target; a row that came through unchanged names the model's own
            // type; and a row with more than one answer in it says "mixed" instead of naming one of the three
            // extents and implying the other two -- src/l6_direct.hpp:1364's rule, kept word for word so a reader of
            // one line can read the other.
            bool all_encode = true, all_pass = true;
            for (int q = 0; q < 3; ++q) {
                if (rp.e[q].encode) all_pass = false;
                else all_encode = false;
            }
            if (all_encode) s.quant = l6d::ggml_name(T_Q8_0);
            else if (all_pass) s.quant = rp.same_type ? l6d::ggml_name(rp.e[0].type) : std::string("mixed");
            else s.quant = std::string("mixed");
            in.slices.push_back(s);
        }
        in.pad_bytes = book::BANK_BYTES - payload;
        MemGather mg;
        mg.job = &j;
        in.gather.handle = &mg;
        in.gather.read = &mem_gather_read;
        std::string berr;
        if (!book::build_bank(final_path, in, berr, &sealed)) {
            // build_bank drops its own `.new` on every failure path and never renames a file it did not verify, so
            // the drive is exactly as it was found and the ledger below is not reached at all.
            why = berr;
            return false;
        }
    }

    l6d::CutAsset nw;
    nw.path_knob = knob;
    nw.idx_knob = knob + book::IDX_SUFFIX;
    // The rows are numbered absolutely (the slices above carry `first_row + q`), so the ledger's anchor stays 0: the
    // rule is src/tier_catalog.hpp:270, and naming the first row here would put bank 1 on rows 20..25.
    nw.row_base = 0;
    nw.crc = sealed.payload_crc64;
    nw.payload_class = sa.payload_class;
    nw.resident_default = sa.resident_default;
    const bool named = have && ledger_names_asset(sa.manifest_path, knob);
    if (!named && !l6d::append_asset(sa.manifest_path, sa.path_knob, nw, why)) {
        // The bank landed and the ledger refused it: an orphan of exactly the kind Step 5c counts at boot
        // (design 11.3), found and reused by the next pass rather than deleted.
        why = "the bank landed but the ledger refused it: " + why;
        return false;
    }

    unsigned long long to_gen = from_gen;
    if (!named) {
        const l6d::Republish f = l6d::republish_slot().load(std::memory_order_acquire);
        if (f) {
            const unsigned long long got = f("l6idle");
            if (got != 0) {
                to_gen = got;
                c().republished.fetch_add(1, std::memory_order_relaxed);
            }
        }
    }
    if (gen_out) *gen_out = to_gen;
    // Step 6c: this run wrote those bytes, and nobody has read them back yet. Handed back now they cost the drive
    // nothing (they are already on it) and stop costing the cgroup the 128 MiB they were charged for. Only a bank
    // this pass built: a bank that was already there was read by somebody else's decision, not written by this one.
    if (!have) drain_landed(final_path);
    c().landed.fetch_add(1, std::memory_order_relaxed);
    c().ms.fetch_add(now_ms() - t0, std::memory_order_relaxed);
    std::string detail = (have ? std::string("bank ") : std::string("crystallized bank ")) + std::to_string(j.vbank) +
                         " of " + sa.path_knob + ": " + std::to_string(j.src.size() >> 20) + " MiB read / " +
                         std::to_string(payload >> 20) + " MiB of rows / " + std::to_string(j.plan.size()) +
                         " row(s) -> " + leaf + (named ? " (the ledger already named it)" : std::string()) + "; rows " +
                         std::to_string(j.plan.empty() ? 0 : j.plan.front().row_id) + "+" +
                         std::to_string(j.plan.size());
    say("quantize", true, detail, std::string(), now_ms() - t0, from_gen, to_gen);
    return true;
}

// ------------------------------------------------------------------ what boot does
// Ask Step 6a's book for the virtual bank tables -- header bytes only, no tensor body, no thread, and the walk is
// src/l6_direct.hpp's own, so 6b adds nothing to it -- then count what is already inside a bank, which is the work
// that is *not* left. One line, once, and never at all behind a shut door.
inline void boot_report() {
    if (!idle_armed()) return;
    IdleBook& IB = idle_book();
    {
        std::lock_guard<std::mutex> g(IB.mu);
        if (IB.booted) return;
    }
    const long long t0 = now_ms();
    int refused = 0;
    std::string last_why;
    const int built = l6d::build_tables(refused, last_why);
    if (built < 0) {
        std::lock_guard<std::mutex> g(IB.mu);
        IB.booted = true;
        IB.booted_ms = now_ms() - t0;
        say("boot", false, "no seat table to walk", "the catalog is not open in this process", now_ms() - t0,
            l6d::current_gen(), l6d::current_gen());
        return;
    }
    l6d::Book& B = l6d::book_state();
    long long banks = 0, rows_in = 0, rows_all = 0;
    {
        std::lock_guard<std::mutex> gb(B.mu);
        std::lock_guard<std::mutex> gi(IB.mu);
        IB.tables = (int) B.tables.size();
        IB.cursor.assign(B.tables.size(), 0);
        for (std::size_t k = 0; k < B.tables.size(); ++k) banks += B.tables[k]->bank_count();
    }
    {
        l4cat::Guard tab;
        tab.take(l4bank::pointed_ledger());
        if (tab) {
            std::lock_guard<std::mutex> g(B.mu);
            for (std::size_t k = 0; k < B.tables.size(); ++k) {
                const l6d::Table* t = B.tables[k].get();
                for (long long vb = 0; vb < t->bank_count(); ++vb) {
                    const l6d::VBank* b = t->bank(vb);
                    if (!b) continue;
                    for (int q = 0; q < b->experts; ++q) {
                        ++rows_all;
                        const l4cat::Answer* a = tab->answer(b->first_row + q);
                        if (a && a->bank) ++rows_in;
                    }
                }
            }
        }
    }
    {
        std::lock_guard<std::mutex> g(IB.mu);
        IB.banks = banks;
        IB.rows_answered = rows_in;
        IB.rows_left = rows_all - rows_in;
        IB.booted = true;
        IB.booted_ms = now_ms() - t0;
        IB.last_why = last_why;
    }
    say("boot", built > 0 || refused == 0,
        "tables " + std::to_string(built) + " of " + std::to_string(built + refused) +
            " GGUF asset(s): " + std::to_string(banks) + " virtual bank(s), " + std::to_string(rows_in) + " of " +
            std::to_string(rows_all) + " row(s) already inside a bank, target " + target_mode() + ", chunk " +
            std::to_string(chunk_bytes() >> 20) + " MiB, gate ceiling " + std::to_string(gate_max_wait_ms()) + " ms",
        last_why, now_ms() - t0, l6d::current_gen(), l6d::current_gen());
}

// ------------------------------------------------------------------ the idle tick
// One crystallization per call, and the call comes from the serve loop's idle tick beside Step 6a's own pump
// (tools/sfnx.cpp:1346-1352): quiet windows are the only ones the encode works in, so a tick that lands while a
// window is answering tokens costs one door test and nothing else. Steady state -- every bank answered -- is one
// mutex, one compare against each table's cursor, and no I/O at all.
inline void pump() {
    if (!idle_armed()) return;
    IdleBook& IB = idle_book();
    if (!IB.booted) return;
    l6d::Book& B = l6d::book_state();
    if (!B.booted) return;

    // Ownership first: the one job that already has a workspace wins (a pause, continued), then a key that cooled
    // down and is worth asking again, and only then the next bank nobody has looked at.
    Job* j = nullptr;
    long long table = -1, vbank = -1;
    {
        std::lock_guard<std::mutex> g(IB.mu);
        for (int q = 0; q < kSlots && !j; ++q)
            if (IB.job_[q].used && IB.job_[q].live) { j = &IB.job_[q]; break; }
        if (!j) {
            const long long now = now_ms();
            for (int q = 0; q < kSlots && !j; ++q) {
                Job& cand = IB.job_[q];
                if (!cand.used || cand.live || cand.parked || cand.phase == PhIdle) continue;
                if (cand.cool_ms > now) continue;
                cand.live = true;
                cand.t0 = now;
                j = &cand;
                c().claimed.fetch_add(1, std::memory_order_relaxed);
            }
        }
        if (j) { table = j->table; vbank = j->vbank; }
    }
    if (!j) {
        if (!next_work(table, vbank)) return;
        std::lock_guard<std::mutex> g(IB.mu);
        j = find_key_locked(table, vbank);
        if (!j || j->live) return;
        j->live = true;
        j->t0 = now_ms();
        j->phase = PhRead;
        c().claimed.fetch_add(1, std::memory_order_relaxed);
    }

    std::string why;
    // PhRead: the source bank, gathered the way 6a gathers it -- piece by piece, the check value folded on the way
    // past, the platter's pages handed straight back, and 6a's own phase gate between pieces. The drain is counted
    // here because it is this pass that asked for the bytes.
    if (j->phase == PhRead && j->src.empty()) {
        const l6d::Table* t = nullptr;
        {
            std::lock_guard<std::mutex> g(B.mu);
            if (table >= 0 && (std::size_t) table < B.tables.size()) t = B.tables[(std::size_t) table].get();
        }
        if (!t) {
            why = "the table book has no entry " + std::to_string(table);
            c().refused.fetch_add(1, std::memory_order_relaxed);
            say("refuse", false, "virtual bank " + std::to_string(vbank), why, now_ms() - j->t0, l6d::current_gen(),
                l6d::current_gen());
            release_failed(*j, why);
            return;
        }
        const l6d::VBank* b = t->bank(vbank);
        if (!b) {
            c().skipped.fetch_add(1, std::memory_order_relaxed);
            release_done(*j);
            return;
        }
        if (!plan_bank(table, vbank, j->plan, why)) {
            c().refused.fetch_add(1, std::memory_order_relaxed);
            say("refuse", false, "virtual bank " + std::to_string(vbank) + " of " + t->model_id(), why,
                now_ms() - j->t0, l6d::current_gen(), l6d::current_gen());
            release_failed(*j, why);
            return;
        }
        std::size_t payload = 0;
        for (std::size_t k = 0; k < j->plan.size(); ++k) payload += j->plan[k].out_bytes;
        // The bank is 128 MiB whatever the rows weigh, so the workspace is one bank of source plus one bank of
        // output, and never more (design 3.2's ceiling on what the idle window may hold).
        j->out.assign(book::BANK_BYTES, 0);
        j->src.assign(b->payload, 0);
        c().bytes_in.fetch_add(b->payload, std::memory_order_relaxed);
        const int drains_before = (int) l6d::c().drained_calls.load(std::memory_order_relaxed);
        const unsigned long long dbytes_before = l6d::c().drained_bytes.load(std::memory_order_relaxed);
        // The read folds the bytes as it takes them, and the workspace is folded again below: two answers to the
        // same question, and a bank whose source bytes changed between them is refused rather than crystallized
        // (design 5.3's "a check value before the rename", applied to the one leg a GGUF cannot answer with its
        // own stored value -- a bank's index has a crc, a GGUF does not).
        std::string rerr;
        unsigned long long src_crc = 0;
        const bool got = t->read_bank(vbank, j->src.data(), rerr, &src_crc);
        c().drain_calls.fetch_add((int) l6d::c().drained_calls.load(std::memory_order_relaxed) - drains_before,
                                  std::memory_order_relaxed);
        c().drain_bytes.fetch_add(l6d::c().drained_bytes.load(std::memory_order_relaxed) - dbytes_before,
                                  std::memory_order_relaxed);
        if (!got) {
            c().refused.fetch_add(1, std::memory_order_relaxed);
            say("refuse", false, "virtual bank " + std::to_string(vbank) + " of " + t->model_id(), rerr,
                now_ms() - j->t0, l6d::current_gen(), l6d::current_gen());
            release_failed(*j, rerr);
            return;
        }
        const unsigned long long ws_crc = book::crc64_xz(j->src.data(), j->src.size(), 0);
        if (ws_crc != src_crc) {
            why = "the gathered source folded " + std::to_string(src_crc) + " on the way in and its workspace folds " +
                  std::to_string(ws_crc) + ": the bytes this pass would crystallize are not the bytes it read";
            c().refused.fetch_add(1, std::memory_order_relaxed);
            say("refuse", false, "virtual bank " + std::to_string(vbank) + " of " + t->model_id(), why,
                now_ms() - j->t0, l6d::current_gen(), l6d::current_gen());
            release_failed(*j, why);
            return;
        }
        c().src_reads.fetch_add(1, std::memory_order_relaxed);
        c().src_bytes.fetch_add(b->payload, std::memory_order_relaxed);
        j->phase = PhQuant;
    }

    // PhQuant: chunk by chunk, the gate at every boundary. `0` is the hot answer -- the workspace stays exactly
    // where it is, the job goes back on the book with a cooldown, and the next quiet window continues from there.
    if (j->phase == PhQuant) {
        for (;;) {
            const int r = encode_chunk(*j, why);
            if (r == 1) {
                if (j->seg >= j->plan.size() * 3) break;
                continue;
            }
            if (r == 0) {
                c().abandoned.fetch_add(1, std::memory_order_relaxed);
                say("skip", true, "virtual bank " + std::to_string(vbank) + ": a window came up at extent " +
                                  std::to_string(j->seg) + " byte " + std::to_string(j->seg_done) +
                                  ", the workspace is kept and the next quiet window continues from there",
                    std::string(), now_ms() - j->t0, l6d::current_gen(), l6d::current_gen());
                release_paused(*j);
                return;
            }
            c().refused.fetch_add(1, std::memory_order_relaxed);
            say("refuse", false, "virtual bank " + std::to_string(vbank), why, now_ms() - j->t0, l6d::current_gen(),
                l6d::current_gen());
            release_failed(*j, why);
            return;
        }
        for (std::size_t k = 0; k < j->plan.size(); ++k) {
            bool all_encode = true;
            for (int q = 0; q < 3; ++q)
                if (!j->plan[k].e[q].encode) all_encode = false;
            if (all_encode) c().rows_quant.fetch_add(1, std::memory_order_relaxed);
            else c().rows_pass.fetch_add(1, std::memory_order_relaxed);
        }
        j->phase = PhLand;
    }

    // PhLand: the bank, then the ledger, then the generation. Anywhere before the ledger a failure leaves the drive
    // exactly as it was; a ledger refusal leaves an orphan the next pass reuses, and the generation where it stood.
    if (j->phase == PhLand) {
        if (!land_job(*j, why)) {
            c().refused.fetch_add(1, std::memory_order_relaxed);
            say("refuse", false, "virtual bank " + std::to_string(vbank), why, now_ms() - j->t0, l6d::current_gen(),
                l6d::current_gen());
            release_failed(*j, why);
            return;
        }
        release_done(*j);
    }
}

// What a test or a control port may ask without walking the book from outside: how many jobs are being worked, and
// how many banks the cursor has not looked at yet.
inline int live_jobs() {
    IdleBook& IB = idle_book();
    std::lock_guard<std::mutex> g(IB.mu);
    int n = 0;
    for (int q = 0; q < kSlots; ++q)
        if (IB.job_[q].used && IB.job_[q].live) ++n;
    return n;
}

inline long long banks_left() {
    l6d::Book& B = l6d::book_state();
    IdleBook& IB = idle_book();
    std::lock_guard<std::mutex> gb(B.mu);
    std::lock_guard<std::mutex> gi(IB.mu);
    long long left = 0;
    for (std::size_t k = 0; k < IB.cursor.size() && k < B.tables.size(); ++k) {
        const long long n = (long long) B.tables[k]->bank_count();
        if (IB.cursor[k] < n) left += n - IB.cursor[k];
    }
    return left;
}

// The book, as a test sees it: parked keys are the ones this build has given up on, and a run that parked all of
// them quantized nothing while printing a line every tick.
inline int parked_keys() {
    IdleBook& IB = idle_book();
    std::lock_guard<std::mutex> g(IB.mu);
    int n = 0;
    for (int q = 0; q < kSlots; ++q)
        if (IB.job_[q].used && IB.job_[q].parked) ++n;
    return n;
}

}  // namespace l6idle
}  // namespace fnx
