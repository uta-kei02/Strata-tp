//  Prefill booster tap, the card side of src/tap_rules.hpp.
//
//  A request that names tap=<dir> gets a round buffer of kMaxRows rows of one late layer's FFN input: the very rows the
//  5070's prefill booster reads (prefill.cu hands l2::pf::step the same xh), copied to page-locked host memory as the
//  prompt path runs. Nothing is asked of the cards when no request names a directory: armed() is false, note() returns
//  before its lock, and no buffer exists.
//
//  There is no kernel here. The rows come across with cudaMemcpyAsync on the stream that wrote them, an event says when
//  they have landed, and the rules of which rows are the tail live in tap_rules.hpp where a test can reach them. So the
//  split's device image - every kernel, its registers, its stack - is exactly what it was before the tap existed.
#pragma once

#include <cuda_runtime.h>

#include <cstdint>
#include <string>
#include <vector>

#include "tap_rules.hpp"

namespace fnx {
namespace tap {

// A tap for one request. Nothing is allocated until somebody arms it, and arming again with the same dim reuses the
// buffer. On failure it says why and stays off: a tap is a favour, never a reason for a request to fail.
void arm(const std::string& dir, int cold_k, int layer, int dim, std::string& err);

// This request is over: the rows are forgotten and the next one starts clean. The page-locked buffer is kept (a service
// that taps every turn should not pay cudaMallocHost per turn); the driver takes it back when the process ends.
void disarm();

// Off unless a request armed it and has not finished. Cheap: read once per layer, not per row.
bool armed();
const std::string& dir();   // where the files go; "" when off
int layer();                // which layer's FFN input the rows are
int dim();                  // N, the row's width
int cold_k();               // how many (layer, expert) pairs the reply names

// C rows of layer l's FFN input (xh: C x dim float16, the buffer the tier reads), in the order the prompt path ran
// through the layer. Returns without touching a lock unless this is the tapped layer of an armed request.
void note(int l, int C, const void* xh, cudaStream_t s);

// The newest tail as float16: rows * dim halves in prompt order, waiting for the copies note() queued. 0 rows when
// nothing was tapped (off, a prompt that reused its whole cache, a card that would not answer).
int collect(std::vector<uint16_t>& out);

// h_pre: collect() and leave it at <dir>/h_pre-<seq>.npy as [rows, dim] float16. "" when there are no rows.
std::string flush_pre(long long seq, int& rows, std::string& err);

// h_post: the last row of a head mixer's read (host floats, n_rows x dim) at <dir>/h_post-<seq>.npy as [1, dim].
// "" when there is no row to give.
std::string flush_post(long long seq, const float* rows_host, int n_rows, std::string& err);

}   // namespace tap
}   // namespace fnx
