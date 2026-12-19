// Is the process warming up right now?
//
// The warm-up has to touch the kernels, cuBLASLt's handles and every captured window once before the first request,
// and under FNX_ZERO_BOOT it does so with an arena that holds no expert bytes at all. There the pass is cheap and the
// answer it computes is worthless: nothing has been routed yet, no promotion should be spent on it (engine_common.cu
// holds the promotion word at 0 for exactly that reason), and a cold row cut out of the model's file to answer a
// throwaway token is a row the run then has to cut again when it means it.
//
// The flag exists so the workers that cut those rows can see the warm-up without being told about it. Engine has a
// member for the same question (warming_), but the host MoE worker threads are detached the moment the engine is
// built and read the boxes handed to them, not the engine, so a member they cannot reach is no use here. This is one
// process-wide counter they can all see, incremented for the span of one warm-up.
//
// Host-only and header-only: no CUDA, so a desk test can hold the guard and watch what its readers do.
#ifndef SPLIT_WARM_PASS_HPP
#define SPLIT_WARM_PASS_HPP

#include <atomic>

namespace fnx {
namespace warm_pass {

namespace detail {

// a depth, not a flag: warm-ups nest (a window helper inside a warm-up), and the outer one is what has to stay in
// force until the last of them is done
inline std::atomic<int>& depth() {
    static std::atomic<int> d{0};
    return d;
}

}  // namespace detail

// true for the whole span of a warm-up, false before the first and after the last
inline bool on() { return detail::depth().load(std::memory_order_acquire) > 0; }

// Hold it for as long as the warm-up lasts. Copying one would count the same span twice, so it cannot be copied.
class Guard {
  public:
    Guard() { detail::depth().fetch_add(1, std::memory_order_acq_rel); }
    ~Guard() { detail::depth().fetch_sub(1, std::memory_order_acq_rel); }
    Guard(const Guard&) = delete;
    Guard& operator=(const Guard&) = delete;
};

}  // namespace warm_pass
}  // namespace fnx

#endif  // SPLIT_WARM_PASS_HPP
