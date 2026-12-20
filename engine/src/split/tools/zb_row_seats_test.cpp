//  A zero boot promises a readable row for every expert of every layer, and the row it needs is a seat in a stage.
//  Two sites far apart in src/prefill.cu decide how many seats there are -- the buffer that sizes itself once per
//  card, and the table that counts seats expert by expert -- and they were not the same answer: the size skipped the
//  layer a prompt pass never reads while the promise did not, so the widest layer of the model ended a 99-token
//  request with "layer 47 expert 284 has no readable copy at a zero boot" (out/logs/boottrace/i_zb1). This desk puts
//  the measured model's row table on the table and asks both sites the same questions.
//
//    1. which layer a prompt pass reads. Its last layer folds that layer's attention write into the source it hands
//       the draft layer and never runs the FFN half (prefill.cu's two `l == NL - 1` continues, and its own comment
//       "the last layer's sum: unused"), so no kernel dereferences a pointer in that layer's table rows.
//    2. the reserve. It is the widest tail of the rows past a stage's seats, over the layers that get read -- and a
//       reserve that is the widest tail is by construction enough for every layer it was taken over.
//    3. the pairing. Reproduced with the measured row widths, the old pairing refuses exactly the row the measured
//       log named, at the measured expert number. The new pairing refuses nothing, at every stage we can measure.
//    4. what the fix does not cost. The reserve does not grow: the layers it is taken over are the layers it was
//       taken over before, said in one place instead of two.
//
//  The row widths are measured, not guessed: one (card, layer) row is the layer's file MiB times 1024, and each value
//  below is an exact byte count read out of the GGUF tensor table (logs recorded at the size audit: 48 layers, 512
//  experts, 512 x 1,331,200 B = 650.0 MiB for the widest layer per card and 368.8 MiB for the narrowest).
//  Nothing here reaches a GPU.
#include <cstdio>
#include <string>
#include <vector>

#include "../src/zero_boot.hpp"

static int fails = 0;
static int marked = 0;
static void verdict(const std::string& name) {
    std::printf("%s: %s\n", name.c_str(), fails > marked ? "FAIL" : "ok");
    marked = fails;
}
static void check(bool ok, const std::string& m) {
    if (!ok) {
        std::printf("FAIL: %s\n", m.c_str());
        ++fails;
    }
}

namespace {

constexpr int kNl = 48;          // block_count
constexpr long long kNexp = 512;  // expert_count

// One (card, layer) row = gu_e_stride + down_e_stride, in bytes, for the model as the size audit measured it.
const size_t kRow[kNl] = {
    1088000, 755200,  985600,  985600,  985600,  985600,  985600,  1088000, 755200,  985600,
    755200,  985600,  857600,  755200,  1088000, 985600,  1088000, 1164800, 1088000, 985600,
    857600,  934400,  1088000, 985600,  985600,  1164800, 985600,  1164800, 1164800, 1164800,
    857600,  1088000, 985600,  1088000, 985600,  1164800, 755200,  1088000, 1088000, 985600,
    1164800, 1088000, 1088000, 1088000, 1164800, 1164800, 1088000, 1331200,
};

// The stage the measured log implies. Its two printed numbers - 284 seats for a 1,331,200 B row, and an overflow
// buffer of 207 MiB - are both answered by 378,560,000 B and by nothing else: it is the smallest stage with 325
// seats for the widest row of the layers below the last one, which is what makes the printed reserve 187 rows.
constexpr size_t kMeasuredStage = 378560000;

std::vector<size_t> rows() { return std::vector<size_t>(kRow, kRow + kNl); }

// Seats a stage holds for a row of this width: whole rows, exactly as prefill.cu counts them.
size_t seats(size_t stage, size_t row) { return row ? stage / row : 0; }

// The first row a pass cannot answer, under the pairing we are testing. `all_layers_promise` is the old pairing:
// the table promised a row for the last layer too, and only the overflow branch knew the layer was not read.
struct Spot {
    int layer = -1;
    int expert = -1;
};

Spot first_refusal(size_t stage, bool old_pairing) {
    std::vector<size_t> r = rows();
    const size_t reserve = fnx::seat::overflow_reserve(stage, r, kNexp);
    for (int l = 0; l < kNl; ++l) {
        const size_t row = r[(size_t) l];
        if (old_pairing ? false : !fnx::seat::rows_read(l, kNl)) continue;   // a layer it never reads answers nothing
        const size_t in_stage = seats(stage, row);
        if (in_stage >= (size_t) kNexp) continue;                            // the stage answers this layer whole
        const size_t past = (old_pairing && l + 1 >= kNl) ? 0 : seats(reserve, row);
        if (in_stage + past < (size_t) kNexp) return {l, (int) in_stage};
    }
    return {};
}

}  // namespace

// 1. the layer a prompt pass reads, and the one it does not
static void t1_the_last_layer_is_never_read() {
    check(!fnx::seat::rows_read(kNl - 1, kNl), "1: the last layer is a layer the pass reads");
    check(fnx::seat::rows_read(kNl - 2, kNl), "1: the layer before the last is not read, and it is");
    for (int l = 0; l + 1 < kNl; ++l)
        if (!fnx::seat::rows_read(l, kNl)) {
            check(false, "1: a layer below the last answers false at " + std::to_string(l));
            break;
        }
    check(!fnx::seat::rows_read(0, 1), "1: a one-layer model reads its only layer, and it does not");
    check(!fnx::seat::rows_read(0, 0), "1: a model with no layer reads one");
    verdict("t1 the last layer is never read");
}

// 2. the reserve is the widest tail, and the widest tail is enough
static void t2_the_reserve_is_a_tail_that_covers() {
    const std::vector<size_t> r = rows();
    check(fnx::seat::overflow_reserve(0, r, kNexp) == 0, "2: no stage still reserves something");
    check(fnx::seat::overflow_reserve(kMeasuredStage, r, 0) == 0, "2: no experts still reserves something");
    check(fnx::seat::overflow_reserve(kMeasuredStage, std::vector<size_t>(kNl, 0), kNexp) == 0,
          "2: rows of no bytes still reserve something");

    const size_t got = fnx::seat::overflow_reserve(kMeasuredStage, r, kNexp);
    size_t widest = 0;
    for (int l = 0; l < kNl; ++l) {
        if (!fnx::seat::rows_read(l, kNl)) continue;
        const size_t s = seats(kMeasuredStage, r[(size_t) l]);
        if (s >= (size_t) kNexp) continue;
        const size_t tail = ((size_t) kNexp - s) * r[(size_t) l];
        if (tail > widest) widest = tail;
    }
    check(got == widest, "2: the reserve is not the widest tail of the layers a pass reads");

    // Enough for every layer it was taken over, by construction -- and said out loud so a future model with other
    // widths fails here instead of 82 s into a request.
    for (int l = 0; l < kNl; ++l) {
        if (!fnx::seat::rows_read(l, kNl)) continue;
        const size_t s = seats(kMeasuredStage, r[(size_t) l]) + seats(got, r[(size_t) l]);
        if (s < (size_t) kNexp) {
            check(false, "2: layer " + std::to_string(l) + " answers " + std::to_string(s) +
                             " of 512 rows with the reserve it got");
            break;
        }
    }
    verdict("t2 the reserve is a tail that covers");
}

// 3. the pairing. The old one reproduces the measured refusal; the new one has none.
static void t3_the_measured_refusal_and_none_after() {
    const Spot old = first_refusal(kMeasuredStage, true);
    check(old.layer == kNl - 1, "3: the old pairing refused a layer other than the last one");
    check(old.expert == 284, "3: the old pairing's first refusal is not expert 284, the number the measured log named");

    // the two numbers the measured log printed, out of the measured row table
    check(seats(kMeasuredStage, kRow[kNl - 1]) == 284, "3: the measured stage does not seat 284 rows of layer 47");
    const size_t reserve = fnx::seat::overflow_reserve(kMeasuredStage, rows(), kNexp);
    check(reserve >> 20 == 207, "3: the measured stage does not reserve the 207 MiB the measured log printed");

    const size_t stages[] = {kMeasuredStage, (size_t) 361 << 20, (size_t) 384 << 20, (size_t) 650 << 20,
                             (size_t) 128 << 20};
    for (size_t stage : stages) {
        const Spot now = first_refusal(stage, false);
        if (now.layer >= 0) {
            check(false, "3: the new pairing refuses layer " + std::to_string(now.layer) + " expert " +
                             std::to_string(now.expert) + " at a stage of " + std::to_string(stage >> 20) + " MiB");
        }
    }
    verdict("t3 the measured refusal and none after");
}

// 4. the fix costs nothing: the same layers, the same bytes, one place instead of two
static void t4_the_reserve_needs_no_extra_locked_memory() {
    const std::vector<size_t> r = rows();
    // the layers the old size arithmetic looped over are the layers the new one loops over
    size_t old_way = 0;
    for (int l = 0; l < kNl - 1; ++l) {
        const size_t row = r[(size_t) l];
        if (!row) continue;
        const size_t s = kMeasuredStage / row;
        if (s >= (size_t) kNexp) continue;
        const size_t tail = ((size_t) kNexp - s) * row;
        if (tail > old_way) old_way = tail;
    }
    check(fnx::seat::overflow_reserve(kMeasuredStage, r, kNexp) == old_way,
          "3: the shared arithmetic reserves other bytes than the two sites used to");

    // and the last layer is the only one the pass gives up on: the rows it answers are the layers below it
    size_t answered = 0;
    for (int l = 0; l < kNl; ++l)
        if (fnx::seat::rows_read(l, kNl)) answered += (size_t) kNexp;
    check(answered == (size_t) (kNl - 1) * (size_t) kNexp,
          "4: a pass answers a number of rows other than 47 x 512 per card");
    size_t skipped = 0;
    for (int l = 0; l < kNl; ++l)
        if (!fnx::seat::rows_read(l, kNl)) skipped += r[(size_t) l] * (size_t) kNexp;
    check(skipped == 650u * 1024u * 1024u, "4: the rows a pass skips are not the 650 MiB per card they are");
    verdict("t4 the reserve needs no extra locked memory");
}

int main() {
    t1_the_last_layer_is_never_read();
    t2_the_reserve_is_a_tail_that_covers();
    t3_the_measured_refusal_and_none_after();
    t4_the_reserve_needs_no_extra_locked_memory();
    if (fails) {
        std::printf("zb_row_seats_test: %d FAIL\n", fails);
        return 1;
    }
    std::printf("zb_row_seats_test: all cases ok\n");
    return 0;
}
