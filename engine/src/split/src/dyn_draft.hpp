// Phase 11 (a draft vocabulary the run chooses for itself): the settings, where the table of ids comes from, and the
// one kernel an in-place swap needs. dyn_draft_core.hpp holds the decision, and nothing there reads a card.
//
// WHAT THIS MAKES POSSIBLE. The draft head reads M_card rows of the model's own output.weight and never more, so the
// rows it holds are a choice - and the choice that pays is the one holding the ids this conversation produces. The
// frame is fixed in size at start-up: a swap moves the bytes those rows hold, inside the buffer the captured draft
// graph already reads. The graph, its key, the head's row count and every pointer the capture baked in stay as they
// were, so a swap recaptures nothing and costs one kernel plus one small upload a card.
//
// MODEL-FORM INDEPENDENCE (this is what goes back upstream). Nothing below names a vocabulary size, a hidden width
// or a language. The ids' scripts come from a meta file the server writes from whichever tokenizer it already has -
// GGUF, safetensors, a Strata pack: it reads tokenizer.json / vocab.json, not the weights - and the widths come from
// the DW the loader built. A run with FNX_DYN_DRAFT unset, which is every run today, changes nothing at all: no
// reservation, no branch beyond one null test, no byte of extra VRAM, and the draft head is the file it always used.
#pragma once

#include "dyn_draft_core.hpp"
#include "env.hpp"

#include <cuda_runtime.h>

#include <climits>
#include <stdexcept>
#include <string>

namespace fnx {
namespace dd {

// The frame's size, in rows over every card. Under the floor the head is smaller than the repacking it makes possible;
// over the ceiling a card's rows of output.weight cost more VRAM than a draft head is ever worth. 49,152 over two
// cards is 24,576 a card, which is what the box's draft head was already near with its fixed vocabulary file.
constexpr long long kMMin = 16384, kMMax = 131072;
constexpr long long kMDefault = 49152;

struct Knobs {
    bool on = false;      // FNX_DYN_DRAFT
    bool verify = false;  // FNX_DYN_DRAFT_VERIFY: read the bytes back at every swap
    long long M = kMDefault;
    std::string meta;     // FNX_DYN_DRAFT_META: the file the server wrote from its tokenizer; empty: find one
    std::string note;     // why a knob turned it off ("" when it did not)
};

// Read once per process, and it never throws: a value that is not a number, or a frame outside kMMin..kMMax, turns the
// whole thing off with the reason in `note` - a measuring knob must never be the reason a serving engine stopped. The
// off path is the one every run takes today, and it is the path the engine is required to be bit-identical on.
inline const Knobs& knobs() {
    static const Knobs k = [] {
        Knobs k;
        try {
            k.on = env_int("FNX_DYN_DRAFT", 0) != 0;
            k.verify = env_int("FNX_DYN_DRAFT_VERIFY", 0) != 0;
            k.M = env_int("FNX_DYN_DRAFT_M", kMDefault);
            if (const char* p = std::getenv("FNX_DYN_DRAFT_META")) k.meta = p;
        } catch (const std::exception& e) {
            k.on = k.verify = false;
            k.M = kMDefault;
            k.note = std::string("off: ") + e.what();
            return k;
        }
        if (k.on && (k.M < kMMin || k.M > kMMax)) {
            k.on = false;
            k.note = "FNX_DYN_DRAFT_M=" + std::to_string(k.M) + " is outside " + std::to_string(kMMin) + ".." + std::to_string(kMMax);
        }
        return k;
    }();
    return k;
}

// The three ways to a table of ids, in the order they are tried:
//   1. the file the server wrote from the tokenizer it had already loaded - the only one that knows what every id says;
//   2. the GGUF's own tokenizer.ggml.tokens, which the engine otherwise throws away (gguf.cpp keeps it only when asked);
//   3. the ids the run's startup draft vocabulary file lists. It carries no text, so nothing gets classified as a
//      script, but it is somebody's considered list of what is worth drafting and the planner keeps that order.
// None of the three: off, with the reason in `why` (fail-closed - a policy that guesses at scripts is worse than none).
// `tokens` may be null; `seed` is the startup vocabulary, `vocab` the model's own id count.
inline bool resolve_meta(const std::vector<std::string>* tokens, const std::vector<int>& seed, int vocab, Meta& out,
                         std::string& why) {
    const Knobs& k = knobs();
    why.clear();
    if (!k.on) return false;
    if (!k.meta.empty()) {
        if (!read_meta(k.meta, out, why)) return false;
    } else if (tokens && !tokens->empty()) {
        out = meta_from_tokens(*tokens, "tokenizer.ggml.tokens");
    } else if (!seed.empty() && vocab > 0) {
        out = meta_from_ids(seed, (uint32_t) vocab, "the startup draft vocabulary");
    } else {
        why = "no FNX_DYN_DRAFT_META, the file holds no tokenizer.ggml.tokens and the run has no startup draft vocabulary";
        return false;
    }
    // An id the model does not have cannot be gathered, and a table built for another model would gather the wrong
    // words with no way to notice. Same size, or no policy.
    if ((int) out.vocab != vocab) {
        why = out.src + " describes " + std::to_string(out.vocab) + " ids, this model has " + std::to_string(vocab);
        return false;
    }
    return true;
}

// One row of a Q8_0 matrix that is already in the split layout (Up::dense, model.cpp): the quantized values live in an
// int8 plane, 32 a block, and the scales in a uint16 plane, one a block, both row-major over output rows. So row r is
// two contiguous runs - q at r * (n_in/32) * 32 bytes, d at r * (n_in/32) values - and moving a row means copying
// those two runs. `n_in` is the matrix's own width, read off the DW; no model's hidden size appears here.
//
// `rows_dev` holds, for each of the n_rows destination rows, the source row to take: the destination is the draft
// head's own buffer, in frame order, and the source is the card's output.weight, which starts at that card's v0.
// The two buffers never overlap, so the copy needs no staging and no second allocation.
void gather_q8s_rows(const int8_t* q_src, const uint16_t* d_src, int8_t* q_dst, uint16_t* d_dst, const int* rows_dev,
                     int n_rows, int n_in, cudaStream_t st);

}  // namespace dd
}  // namespace fnx
