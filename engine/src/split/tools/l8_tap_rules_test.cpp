//  The rules behind Step 8b-2's minimal activation tap (src/l8_tap_rules.hpp), on the CPU alone - no card, no Engine:
//    1. parse_spec() reads "24:370,15:494" and refuses everything a run should not guess about (no colon, no expert,
//       a leading zero, a trailing comma, one seat named twice, a layer or expert outside the model, more than 64
//       seats), while an unset value is the switch being off rather than an error;
//    2. parse_max_samples() keeps a cap out of the range a tap can pay for, and defaults when the text is nonsense;
//    3. path_ok() / file_of() name one file per card out of a directory or a .bin prefix, and refuse the one word a
//       path cannot be;
//    4. the header and one record frame and unframe byte for byte, and a reader refuses a file whose width or card
//       count is not the one it asked for;
//    5. h_from_f32() is numpy's float16 - the table below was read out of numpy itself, from float32 bit patterns,
//       with the ties, the subnormals, the overflow and the NaN included - and h_sum2() is the same rounding over a
//       card pair's partial sum, which is what the engine's own f16 ring exchange held;
//    6. pick_pair_rows() finds a seat's pairs out of the engine's own topi table in pair order and stops at the cap,
//       seat_answers_on_card() refuses a seat the tier runs (whose part row is stale), and rows_to_take() takes the
//       smallest of the seat's budget, the per-note copy cap and the pairs this chunk really holds.
//  Exit 0 when all pass; each failure printed.
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "../src/l8_tap_rules.hpp"

static int fails = 0;
static void check(bool ok, const std::string& m) {
    if (!ok) {
        std::printf("FAIL: %s\n", m.c_str());
        ++fails;
    }
}

// A float32 out of its own bits, so the table below names the input exactly and no literal rounding is in the way.
static float f32_from_bits(unsigned int bits) {
    float v = 0.f;
    __builtin_memcpy(&v, &bits, sizeof v);
    return v;
}

int main() {
    using namespace fnx::l8tap;

    // ---- 1. the spec
    {
        std::vector<Seat> seats;
        std::string err;
        check(parse_spec(nullptr, 48, 512, seats, err) && seats.empty(), "an unset FNX_TAP_SPEC is the tap being off");
        check(parse_spec("", 48, 512, seats, err) && seats.empty(), "so is an empty one");
        check(parse_spec("24:370", 48, 512, seats, err) && seats.size() == 1 && seats[0].layer == 24 &&
              seats[0].expert == 370, "one seat, as the route tally spells it");
        check(parse_spec("24:370,15:494,0:0", 48, 512, seats, err) && seats.size() == 3 &&
              seats[1].layer == 15 && seats[1].expert == 494 && seats[2].layer == 0 && seats[2].expert == 0,
              "three seats in the order they were named");
        check(!parse_spec("24", 48, 512, seats, err) && err.find(':') != std::string::npos,
              "a seat with no colon is refused, and the message names the colon");
        check(!parse_spec("24:", 48, 512, seats, err), "a seat with no expert is refused");
        check(!parse_spec(":370", 48, 512, seats, err), "a seat with no layer is refused");
        check(!parse_spec("24 :370", 48, 512, seats, err), "a space inside a seat is refused");
        check(!parse_spec("024:370", 48, 512, seats, err), "a leading zero is refused rather than read as octal");
        check(!parse_spec("24:037", 48, 512, seats, err), "so is one on the expert side");
        check(!parse_spec("24:370,", 48, 512, seats, err), "a trailing separator names no seat");
        check(!parse_spec("24:370,,15:1", 48, 512, seats, err), "nor does an empty item between two seats");
        check(!parse_spec("24:370x", 48, 512, seats, err), "a seat followed by anything but a separator");
        check(!parse_spec("48:0", 48, 512, seats, err), "layer 48 is past this model's last layer");
        check(!parse_spec("47:512", 48, 512, seats, err), "expert 512 is past this model's last expert");
        check(parse_spec("47:511", 48, 512, seats, err), "47:511 is the last real seat");
        check(!parse_spec("24:370,24:370", 48, 512, seats, err), "one seat named twice is one budget asked twice");
        check(!parse_spec("24:370,24:370,0:0", 48, 512, seats, err), "and the refusal does not depend on the order");
        std::string wide = "0:0";
        for (int k = 1; k <= 64; ++k) wide += "," + std::to_string(k % 48) + ":" + std::to_string(k * 7 % 512);
        check(!parse_spec(wide.c_str(), 48, 512, seats, err), "65 seats is a sweep, not a diagnostic");
        std::string fits = "0:1";
        for (int k = 1; k < 64; ++k) fits += "," + std::to_string(k % 48) + ":" + std::to_string(1 + k * 7);
        check(parse_spec(fits.c_str(), 48, 512, seats, err) && seats.size() == 64, "64 of them fit");
        check(!parse_spec(std::string(5000, 'x').c_str(), 48, 512, seats, err),
              "and a 5000 character value is refused");
        check(!parse_spec("24:-1", 48, 512, seats, err), "a minus sign is not digits");
        check(!parse_spec("+24:1", 48, 512, seats, err), "nor is a plus");
    }

    // ---- 2. the cap
    check(parse_max_samples(nullptr) == 2048, "an unset cap is 2048 rows per seat");
    check(parse_max_samples("") == 2048, "so is an empty one");
    check(parse_max_samples("77") == 77, "a number is the cap");
    check(parse_max_samples("0") == 1, "zero would tap nothing, so the floor is one");
    check(parse_max_samples("-5") == 1, "and so is anything below it");
    check(parse_max_samples("90000") == 65536, "and the ceiling is 65536");
    check(parse_max_samples("2048x") == 2048, "text that is not a number is the default, not a refusal");
    check(parse_max_samples("abc") == 2048, "neither is a word");

    // ---- 3. where the files go
    check(path_ok("/some/where"), "a plain directory is fine");
    check(path_ok("/some/where/l8tap-run7.bin"), "so is a leaf with the punctuation a path may hold");
    check(!path_ok(""), "empty is not a path");
    check(!path_ok("/some where"), "a space would be a second word on a line");
    check(!path_ok("a\tb") && !path_ok("a\nb") && !path_ok("a\rb"), "so is a tab, a newline, a carriage return");
    check(!path_ok(std::string(4097, 'x')), "and a path past a line's worth is refused");
    check(file_of("/runs/r7", 2560, 0) == "/runs/r7/l8tap-dim2560-card0.bin", "a directory gets the tap's own leaf");
    check(file_of("/runs/r7/", 2560, 1) == "/runs/r7/l8tap-dim2560-card1.bin", "with or without the separator");
    check(file_of("/runs/r7/tap.bin", 2560, 1) == "/runs/r7/tap-card1.bin", "a .bin leaf keeps its name, plus the card");
    check(file_of("tap", 2560, 0) == "tap/l8tap-dim2560-card0.bin", "a bare word is a directory beside the run");

    // ---- 4. the framing
    {
        std::vector<Seat> seats(2);
        seats[0].layer = 24; seats[0].expert = 370;
        seats[1].layer = 15; seats[1].expert = 494;
        std::vector<unsigned char> head((size_t) kHeaderBytes, 0xA5);
        encode_header(head.data(), 2560, 2, 2048, seats);
        check(header_matches(head.data(), 2560, 2), "a writer and a reader that agree need no words");
        check(!header_matches(head.data(), 1024, 2), "a row of another width is refused, not read sideways");
        check(!header_matches(head.data(), 2560, 1), "so is a run with a different number of cards");
        check(head[24] == 2 && head[25] == 0, "the header says how many seats were named");
        check(head[28] == 24 && head[29] == 0 && head[30] == (370 & 0xFF) && head[31] == (370 >> 8),
              "and names the first one, so an empty seat is not read as a truncated file");
        check(head[32] == 15 && head[34] == (494 & 0xFF), "and the second");
        bool pad_zero = true;
        for (int k = 28 + (int) seats.size() * kSeatBytes; k < kHeaderBytes; ++k)
            if (head[(size_t) k] != 0) pad_zero = false;
        check(pad_zero, "the seat slots nobody filled, and the room past them, are zero, so a future field cannot "
                        "be read out of the 0xA5 a caller left behind");
        std::vector<unsigned char> rec((size_t) record_bytes(2), 0);
        encode_record(rec.data(), 24, 370, 1793, 41);
        const RecordHead r = decode_record(rec.data());
        check(r.layer == 24 && r.expert == 370 && r.token_pos == 1793 && r.seq == 41,
              "one record frames and unframes to the same four numbers");
        check(record_bytes(2560) == kRecordHeadBytes + 2560 * 4,
              "and its size is the head plus one row of halves for h_pre and one for h_post");
    }

    // ---- 5. float32 -> float16, against numpy
    {
        struct Row { unsigned int bits; unsigned short want; };
        static const Row kTable[] = {
    { 0x00000000u, 0x0000 },   /* 0.0 */
    { 0x80000000u, 0x8000 },   /* -0.0 */
    { 0x3F800000u, 0x3C00 },   /* 1.0 */
    { 0xBF800000u, 0xBC00 },   /* -1.0 */
    { 0x3F000000u, 0x3800 },   /* 0.5 */
    { 0xBF000000u, 0xB800 },   /* -0.5 */
    { 0x40000000u, 0x4000 },   /* 2.0 */
    { 0x477FE000u, 0x7BFF },   /* 65504.0 */
    { 0x477FEFE6u, 0x7BFF },   /* 65519.9 */
    { 0x477FF000u, 0x7C00 },   /* 65520.0 */
    { 0x477FF000u, 0x7C00 },   /* 65520.0001 */
    { 0x477FF100u, 0x7C00 },   /* 65521.0 */
    { 0x47800000u, 0x7C00 },   /* 65536.0 */
    { 0x7149F2CAu, 0x7C00 },   /* 1e+30 */
    { 0xF149F2CAu, 0xFC00 },   /* -1e+30 */
    { 0x7F800000u, 0x7C00 },   /* inf */
    { 0xFF800000u, 0xFC00 },   /* -inf */
    { 0x7FC00000u, 0x7E00 },   /* nan */
    { 0x38800000u, 0x0400 },   /* 6.103515625e-05 */
    { 0xB8800000u, 0x8400 },   /* -6.103515625e-05 */
    { 0x387FC000u, 0x03FF },   /* 6.097555160522461e-05 */
    { 0x33800000u, 0x0001 },   /* 5.960464477539063e-08 */
    { 0xB3800000u, 0x8001 },   /* -5.960464477539063e-08 */
    { 0x33000000u, 0x0000 },   /* 2.9802322387695312e-08 */
    { 0x33C00000u, 0x0002 },   /* 8.940696716308594e-08 */
    { 0x33C00000u, 0x0002 },   /* 8.940696716308594e-08 */
    { 0x34200000u, 0x0002 },   /* 1.4901161193847656e-07 */
    { 0x387FE000u, 0x0400 },   /* 6.1005353927612305e-05 */
    { 0x38801000u, 0x0400 },   /* 6.10649585723877e-05 */
    { 0x3EAAAAABu, 0x3555 },   /* 0.3333333333333333 */
    { 0x3DCCCCCDu, 0x2E66 },   /* 0.1 */
    { 0x3E99999Au, 0x34CD },   /* 0.3 */
    { 0xBDCCCCCDu, 0xAE66 },   /* -0.1 */
    { 0x449A5000u, 0x64D2 },   /* 1234.5 */
    { 0xC2AE8000u, 0xD574 },   /* -87.25 */
    { 0x38D1B717u, 0x068E },   /* 0.0001 */
    { 0x477FDFFDu, 0x7BFF },   /* 65503.99 */
    { 0xC77FF000u, 0xFC00 },   /* -65520.0 */
    { 0x00000001u, 0x0000 },   /* 1e-45 */
    { 0x003671F7u, 0x0000 },   /* 5e-39 */
    { 0x00000000u, 0x0000 },   /* 7.006492321624085e-46 */
    { 0x38000000u, 0x0200 },   /* 3.0517578125e-05 */
    { 0x38400000u, 0x0300 },   /* 4.57763671875e-05 */
    { 0x3F801000u, 0x3C00 },   /* 1.00048828125 */
    { 0x3F803000u, 0x3C02 },   /* 1.00146484375 */
    { 0x3F805000u, 0x3C02 },   /* 1.00244140625 */
    { 0x40490FDBu, 0x4248 },   /* 3.14159265358979 */
    { 0xBA83126Fu, 0x9419 },   /* -0.001 */
    { 0x44FFF800u, 0x6800 },   /* 2047.75 */
    { 0x4A800000u, 0x7C00 },   /* 4194304.0 */
    { 0x44800000u, 0x6400 },   /* 1024.0 */
    { 0x3E99999Au, 0x34CD },   /* 0.30000000000000004 */
    { 0x66FEF4F9u, 0x7C00 },   /* 6.02e+23 */
    { 0x00000001u, 0x0000 },   /* 7.6e-46 */
        };
        for (std::size_t k = 0; k < sizeof kTable / sizeof kTable[0]; ++k) {
            const float v = f32_from_bits(kTable[k].bits);
            const unsigned short got = h_from_f32(v);
            char msg[160];
            std::snprintf(msg, sizeof msg,
                          "half of float32 bits 0x%08X is 0x%04X (numpy), and this answered 0x%04X",
                          kTable[k].bits, (unsigned int) kTable[k].want, (unsigned int) got);
            check(got == kTable[k].want, msg);
        }
        check(h_sum2(1000.f, 24.f) == 0x6400, "a card pair's partials add to 1024, which is representable");
        check(h_sum2(65504.f, 65504.f) == 0x7C00, "and two largest-finite halves overflow, as the ring would");
        check(h_from_f32(-0.0f) == 0x8000, "a negative zero keeps its sign");
    }

    // ---- 6. which pairs belong to a seat
    {
        // 4 tokens, TOPK = 10 pairs each; expert 7 fires on tokens 0 and 2, expert 9 on token 3.
        std::vector<int> topi((size_t) 40, 3);
        for (int k = 0; k < 10; ++k) { topi[(size_t) k] = 7; topi[(size_t) 20 + k] = 7; topi[(size_t) 30 + k] = 9; }
        std::vector<int> pairs, tokens;
        pick_pair_rows(topi.data(), 40, 10, 7, 2048, pairs, tokens);
        check(pairs.size() == 20, "a seat with 20 pairs in the chunk keeps all 20");
        const bool tokens_ok = tokens.size() == 2 && tokens[0] == 0 && tokens[1] == 2;
        check(tokens_ok, "and the tokens they belong to are p / TOPK, in prompt order");
        bool pairs_ok = true;
        for (std::size_t k = 0; k < pairs.size(); ++k) {
            const int want = (k < 10) ? (int) k : (int) (20 + (int) k - 10);
            if (pairs[k] != want) pairs_ok = false;
        }
        check(pairs_ok, "the pair rows are the pairs whose topi names this expert, ascending");
        pick_pair_rows(topi.data(), 40, 10, 7, 5, pairs, tokens);
        check((int) pairs.size() == 5 && pairs[4] == 4, "the cap stops at the first rows it was allowed");
        pick_pair_rows(topi.data(), 40, 10, 8, 2048, pairs, tokens);
        check(pairs.empty() && tokens.empty(), "an expert that never fired answers no pair");
        pick_pair_rows(nullptr, 40, 10, 7, 2048, pairs, tokens);
        check(pairs.empty(), "and so does a missing table");
        pick_pair_rows(topi.data(), 40, 10, 7, 0, pairs, tokens);
        check(pairs.empty(), "and a seat whose budget is spent");

        int run[3] = { 0, 5, 1 };
        check(seat_answers_on_card(nullptr, 0), "no tier on this layer: the card computed all of it");
        check(!seat_answers_on_card(run, 0), "a seat the tier runs has no h_post on this card");
        check(seat_answers_on_card(run, 1) && seat_answers_on_card(run, 2), "a seat the card runs does");

        check(rows_to_take(0, 100) == 0, "a spent budget takes no rows");
        check(rows_to_take(2048, 20) == 20, "fewer pairs than the budget takes all of them");
        check(rows_to_take(7, 900) == 7, "a nearly spent budget takes what is left");
        check(rows_to_take(2048, 4096) == kRowsPerNote, "a full chunk is capped by the per-note copy cap, not the budget");
        check(rows_to_take(2048, 4096) == 512, "which is 512 rows: 5 MiB of float and 2.5 MiB of halves");
        check(rows_to_take(-1, 5) == 0, "and a negative figure answers zero rather than a huge size_t");
    }

    if (fails)
        std::printf("FAILED: %d l8 tap rule checks\n", fails);
    else
        std::printf("ok: all l8 tap rules hold\n");
    return fails ? 1 : 0;
}
