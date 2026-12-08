//  The card side of the prefill booster tap (src/tap.hpp). No kernel: rows cross with cudaMemcpyAsync on the stream that
//  wrote them and an event says when they landed, so adding this changes nothing about the split's device image.
#include "tap.hpp"

#include <cstring>
#include <mutex>

namespace fnx {
namespace tap {
namespace {

struct Ring {
    std::mutex mu;
    // kept between requests: a service that taps every turn should not pay cudaMallocHost for each one
    uint16_t* buf = nullptr;
    int held_dim = 0;
    cudaEvent_t ev = nullptr;
    // this request
    bool armed_ = false;
    bool broken = false;   // a copy or an event did not take: what landed is no longer a clean tail
    std::string dir_;
    int layer = -1, cold = 0, dim = 0;
    int last_layer = -1;
    long long rows_at_layer = 0;
    long long total = 0;   // rows the ring holds, in pass order (the tail is min(total, kMaxRows) of them)
};

Ring& ring() {
    static Ring r;
    return r;
}

size_t row_bytes(int dim) { return (size_t) dim * sizeof(uint16_t); }

// with the lock held: the newest tail, in prompt order, after the copies note() queued have landed
int collect_locked(Ring& r, std::vector<uint16_t>& out) {
    out.clear();
    if (r.broken || r.total <= 0 || r.buf == nullptr || r.dim <= 0) return 0;
    if (cudaEventSynchronize(r.ev) != cudaSuccess) return 0;
    const Tail t = tail_of(r.total);
    if (t.rows <= 0) return 0;
    out.resize((size_t) t.rows * (size_t) r.dim);
    uint16_t* dst = out.data();
    if (t.slot + t.rows <= kMaxRows) {
        std::memcpy(dst, r.buf + (size_t) t.slot * r.dim, (size_t) t.rows * row_bytes(r.dim));
    } else {
        const int first = kMaxRows - (int) t.slot;
        std::memcpy(dst, r.buf + (size_t) t.slot * r.dim, (size_t) first * row_bytes(r.dim));
        std::memcpy(dst + (size_t) first * r.dim, r.buf, (size_t) (t.rows - first) * row_bytes(r.dim));
    }
    return t.rows;
}

}   // namespace

void arm(const std::string& dir, int cold_k, int layer, int dim, std::string& err) {
    err.clear();
    if (!dir_ok(dir)) {
        err = "tap=: not one clean path";
        return;
    }
    if (dim <= 0) {
        err = "no row width to tap";
        return;
    }
    Ring& r = ring();
    std::lock_guard<std::mutex> lk(r.mu);
    if (r.buf == nullptr || r.held_dim != dim) {
        int was = -1;
        cudaGetDevice(&was);
        if (cudaSetDevice(0) != cudaSuccess) {
            err = "no card 0 to take the tap's page-locked rows from";
            if (was >= 0) cudaSetDevice(was);
            return;
        }
        if (r.buf) cudaFreeHost(r.buf);
        r.buf = nullptr;
        if (r.ev) cudaEventDestroy(r.ev);
        r.ev = nullptr;
        void* p = nullptr;
        const size_t bytes = (size_t) kMaxRows * (size_t) dim * sizeof(uint16_t);
        if (cudaMallocHost(&p, bytes) != cudaSuccess) {
            err = "cannot page-lock " + std::to_string(bytes / 1024) + " KiB for the tap";
            if (was >= 0) cudaSetDevice(was);
            return;
        }
        if (cudaEventCreateWithFlags(&r.ev, cudaEventDisableTiming) != cudaSuccess) {
            cudaFreeHost(p);
            err = "cannot make the tap's landing event";
            if (was >= 0) cudaSetDevice(was);
            return;
        }
        r.buf = (uint16_t*) p;
        r.held_dim = dim;
        if (was >= 0) cudaSetDevice(was);
    }
    r.armed_ = true;
    r.broken = false;
    r.dir_ = dir;
    r.layer = layer;
    r.cold = cold_k;
    r.dim = dim;
    r.last_layer = -1;
    r.rows_at_layer = 0;
    r.total = 0;
}

void disarm() {
    Ring& r = ring();
    std::lock_guard<std::mutex> lk(r.mu);
    r.armed_ = false;
    r.broken = false;
    r.dir_.clear();
    r.layer = -1;
    r.cold = 0;
    r.dim = 0;
    r.last_layer = -1;
    r.rows_at_layer = 0;
    r.total = 0;
}

bool armed() { return ring().armed_; }
const std::string& dir() { return ring().dir_; }
int layer() { return ring().layer; }
int dim() { return ring().dim; }
int cold_k() { return ring().cold; }

void note(int l, int C, const void* xh, cudaStream_t s) {
    Ring& r = ring();
    if (!r.armed_ || l != r.layer || C <= 0 || xh == nullptr) return;   // off, or not the tapped layer: no lock
    std::lock_guard<std::mutex> lk(r.mu);
    if (!r.armed_ || r.broken || r.buf == nullptr) return;
    if (l != r.last_layer) {
        r.last_layer = l;
        r.rows_at_layer = 0;
    }
    const long long end_after = r.rows_at_layer + C;
    r.rows_at_layer = end_after;
    const size_t rb = row_bytes(r.dim);
    bool ok = r.ev != nullptr;
    if (ok)
        for (const Range& g : note_rows(end_after, C))
            ok = cudaMemcpyAsync(r.buf + (size_t) g.slot * r.dim, (const char*) xh + (size_t) g.row * rb, (size_t) g.n * rb,
                                 cudaMemcpyDeviceToHost, s) == cudaSuccess;
    if (ok) ok = cudaEventRecord(r.ev, s) == cudaSuccess;
    if (!ok) {
        r.broken = true;   // a hole in the tail is not a tail: say so and hand back nothing rather than wrong rows
        return;
    }
    r.total = end_after;
}

int collect(std::vector<uint16_t>& out) {
    Ring& r = ring();
    std::lock_guard<std::mutex> lk(r.mu);
    return collect_locked(r, out);
}

std::string flush_pre(long long seq, int& rows, std::string& err) {
    rows = 0;
    Ring& r = ring();
    std::lock_guard<std::mutex> lk(r.mu);
    if (r.dir_.empty()) return "";
    std::vector<uint16_t> v;
    const int n = collect_locked(r, v);
    if (n <= 0) return "";
    const std::string path = r.dir_ + "/h_pre-" + std::to_string(seq) + ".npy";
    if (!write_npy_f16(path, v, n, r.dim, err)) return "";
    rows = n;
    return path;
}

std::string flush_post(long long seq, const float* rows_host, int n_rows, std::string& err) {
    if (rows_host == nullptr || n_rows <= 0) return "";
    Ring& r = ring();
    std::lock_guard<std::mutex> lk(r.mu);
    if (r.dir_.empty() || r.dim <= 0) return "";
    // the newest row of the window the engine last put through its head mixer
    const float* src = rows_host + (size_t) (n_rows - 1) * (size_t) r.dim;
    std::vector<uint16_t> v((size_t) r.dim);
    for (int i = 0; i < r.dim; ++i) v[(size_t) i] = f32_to_f16(src[i]);
    const std::string path = r.dir_ + "/h_post-" + std::to_string(seq) + ".npy";
    if (!write_npy_f16(path, v, 1, r.dim, err)) return "";
    return path;
}

}   // namespace tap
}   // namespace fnx
