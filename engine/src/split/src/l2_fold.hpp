#pragma once

// The two host-side folds the L2 tier checks its copies with, kept in a header with no CUDA in it so a CPU desk can
// drive them against the shape they used to have (src/l2_offload.cu's k_fold_one is the card's half of the pair).
//
// A fold is the pair the card comes up with too: every 4-byte little-endian word of a byte range added (mod 2^64) and
// xored, plus the bytes a whole word does not cover, each added and xored as itself. Both operations commute, so the
// host may walk a range in order over as many threads as it likes while the card strides its threads across it: the
// two land on the same pair as long as every byte is covered once. What they must not share is a running total.
//
// The first host_fold() kept one unsigned long long per thread in one vector and let each thread add and xor into its
// own element once per word. Eight threads' eight elements are 64 bytes -- exactly one cache line -- so the "private"
// slot was one line bounced between cores for every word of the load. Measured on this machine with the cards idle,
// 1 GiB cut into 1024 pieces, the same fold over identical bytes:
//
//     accumulators in the shared array   1 thread 2045.4 MB/s   2 threads 82.2   4 threads 85.7   8 threads 125.6
//     accumulators in the thread's own   1 thread 2044.9 MB/s                                        8 threads 37949.5
//
// with the same sum and the same xor out of every run. A load folded 5.62 GiB that way and paid 52560.9 ms for it,
// which is the single largest slice of a 149.9 s start. So the walk stays exactly as it was -- same per-thread range,
// same word order, same tail bytes -- and only the accumulator moves: a thread keeps its pair in its own two
// variables and writes the array once, when it has finished.
//
// host_fold_all() already handed each thread its own slice of one array, but a slice is nres * 2 words and nres is
// decided at call time -- two or three pairs for a checked trade -- so two to six threads still landed on one line.
// Its slots are padded to a cache line for the same reason, and that padding plus the alignment of the block's start
// is the only thing here which is not a straight lift of the code src/l2_offload.cu had.

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <thread>
#include <vector>

namespace fnx {
namespace l2 {
namespace fold {

// one card's slice of one expert, straight out of its page-locked copy. The host side of an expert is one contiguous
// [gate|up | down] block (model.cpp:971-974 writes it that way), so this is normally one DMA per card per expert.
struct Piece {
    const char* src;
    size_t len;
};

// One byte range as the fold walks it, and which result pair it belongs to. The host and the card get handed the
// same shape of list, which is the only way the two pairs can be expected to agree whatever the row strides are.
struct HostSeg {
    const char* p = nullptr;
    unsigned long long len = 0;
    int out = 0;
};

// A thread's accumulators, and the room between one thread's block and the next: a line, so neither shares the other's.
constexpr size_t kFoldLineBytes = 64;
constexpr size_t kFoldLineWords = kFoldLineBytes / sizeof(unsigned long long);

// Fold every piece the tier copied into its arena: one pass, one pool of threads, one pair out. Pieces are whole
// experts' card slices, so their count -- not their bytes -- decides the pool: 24,576 of them is 8 threads at work.
inline void host_fold(const std::vector<Piece>& pieces, unsigned long long& sum, unsigned long long& xr) {
    sum = 0;
    xr = 0;
    const int nth = std::min<int>(8, (int) pieces.size());
    if (nth <= 0) return;
    std::vector<unsigned long long> ps((size_t) nth, 0), px((size_t) nth, 0);
    std::vector<std::thread> th;
    for (int t = 0; t < nth; ++t)
        th.emplace_back([&, t] {
            // The pair lives here, in two registers, for the whole of this thread's range. The array below is touched
            // twice, both at the end, by the only thread that is allowed to read the line it sits on.
            unsigned long long s = 0, x = 0;
            const size_t a = pieces.size() * (size_t) t / (size_t) nth, b = pieces.size() * (size_t) (t + 1) / (size_t) nth;
            for (size_t k = a; k < b; ++k) {
                const unsigned char* p = (const unsigned char*) pieces[k].src;
                const size_t n = pieces[k].len, nw = n >> 2;
                for (size_t i = 0; i < nw; ++i) {
                    const unsigned long long w = (unsigned long long) p[4 * i] | ((unsigned long long) p[4 * i + 1] << 8) |
                                                 ((unsigned long long) p[4 * i + 2] << 16) | ((unsigned long long) p[4 * i + 3] << 24);
                    s += w;
                    x ^= w;
                }
                for (size_t i = 4 * nw; i < n; ++i) {
                    s += p[i];
                    x ^= (unsigned long long) p[i];
                }
            }
            ps[(size_t) t] = s;
            px[(size_t) t] = x;
        });
    for (std::thread& x : th) x.join();
    for (int t = 0; t < nth; ++t) {
        sum += ps[(size_t) t];
        xr ^= px[(size_t) t];
    }
}

// Fold every range of a commit on the host: one pass, one pool of threads, one pair per range. A range starts its
// 4-byte words at its own beginning, so it is only ever cut at a multiple of four - the same reason the card, which
// strides its threads over the range instead, comes up with the identical pair. One pool for the whole commit
// matters: eight threads per trade was most of what a checking run used to cost.
inline void host_fold_all(const std::vector<HostSeg>& segs, int nres, std::vector<unsigned long long>& out) {
    out.assign((size_t) nres * 2, 0ull);
    std::vector<HostSeg> part;
    for (const HostSeg& s : segs) {
        for (unsigned long long cut = 0; cut < s.len;) {
            unsigned long long take = s.len - cut;
            if (take > (256ull << 10)) take = 256ull << 10;
            if (take > 3ull) take &= ~3ull;      // multiples of four; what is left over stays with the last piece
            part.push_back({s.p + cut, take, s.out});
            cut += take;
        }
    }
    const int nth = std::min<int>(8, (int) part.size());
    if (nth <= 0) return;
    // One block per thread, a cache line apart, and each block starts on a line. nres -- the pairs a commit asks for
    // -- is two or three, so an unpadded block is 4 or 6 words and several threads write inside one line again.
    const size_t need = (size_t) nres * 2;
    const size_t stride = need <= kFoldLineWords ? kFoldLineWords
                                                  : ((need + kFoldLineWords - 1) / kFoldLineWords) * kFoldLineWords;
    std::vector<unsigned char> raw((size_t) nth * stride * sizeof(unsigned long long) + kFoldLineBytes, 0);
    const uintptr_t at = (uintptr_t) raw.data();
    unsigned long long* ps = (unsigned long long*) ((at + (kFoldLineBytes - 1)) & ~(uintptr_t) (kFoldLineBytes - 1));
    std::vector<std::thread> th;
    for (int t = 0; t < nth; ++t)
        th.emplace_back([&, t, stride] {
            const size_t a = part.size() * (size_t) t / (size_t) nth, b = part.size() * (size_t) (t + 1) / (size_t) nth;
            unsigned long long* mine = ps + (size_t) t * stride;
            for (size_t k = a; k < b; ++k) {
                const unsigned char* p = (const unsigned char*) part[k].p;
                const size_t n = (size_t) part[k].len, nw = n >> 2;
                for (size_t i = 0; i < nw; ++i) {
                    const unsigned long long w = (unsigned long long) p[4 * i] |
                                                 ((unsigned long long) p[4 * i + 1] << 8) |
                                                 ((unsigned long long) p[4 * i + 2] << 16) |
                                                 ((unsigned long long) p[4 * i + 3] << 24);
                    mine[(size_t) part[k].out * 2] += w;
                    mine[(size_t) part[k].out * 2 + 1] ^= w;
                }
                for (size_t i = 4 * nw; i < n; ++i) {
                    mine[(size_t) part[k].out * 2] += p[i];
                    mine[(size_t) part[k].out * 2 + 1] ^= (unsigned long long) p[i];
                }
            }
        });
    for (std::thread& x : th) x.join();
    for (int t = 0; t < nth; ++t)
        for (int r = 0; r < nres; ++r) {
            out[(size_t) r * 2] += ps[(size_t) t * stride + (size_t) r * 2];
            out[(size_t) r * 2 + 1] ^= ps[(size_t) t * stride + (size_t) r * 2 + 1];
        }
}

}  // namespace fold
}  // namespace l2
}  // namespace fnx
