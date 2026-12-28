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
//       smallest of the seat's budget, the per-note copy cap and the pairs this chunk really holds;
//    7. the tier side of the same rules: seat_answers_on_tier() reads one run table the other way round, the two
//       readings claim a seat between them exactly once, the mirrored tables l2_pf.cu:1838 derives from one take[]
//       keep that true, and the records a tier step writes read back as the two cards' partials a distiller sums.
//  8. Step 8b-3's two answers for a tap that runs on a server which may not restart: `seat_records_on_card()` /
//     `seat_records_on_tier()` split "can this seat still produce a row" from "which side is it standing on this
//     pass", so a seat the dynamic tier moves keeps recording on whichever side it lands (a seat latched off once
//     ended the run at 3 rows per card - logs/work.log:20211-20215), and `file_of_window()` names one fresh leaf per
//     window while generation 0 keeps the leaf name every reader already knows.
//  Exit 0 when all pass; each failure printed.
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <unistd.h>
#include <vector>

#include "../src/l8_tap_rules.hpp"

static int fails = 0;
static void check(bool ok, const std::string& m) {
    if (!ok) {
        std::printf("FAIL: %s\n", m.c_str());
        ++fails;
    }
}

// A float16 back to the float it names, so the tier roundtrip below can add two cards' partials and say what the
// answer was. Exact for every half: the exponent is re-biased and a subnormal keeps its leading zeros.
static float half_to_f32(unsigned short h) {
    const unsigned int sign = (unsigned int) (h & 0x8000u) << 16;
    const unsigned int exp = (h >> 10) & 0x1Fu;   // five bits: a half's exponent field
    unsigned int mant = h & 0x3FFu;
    unsigned int bits = sign;
    if (exp == 0) {
        if (mant == 0) bits |= 0x00000000u;                       // zero, with its sign
        else {                                                    // subnormal: normalize it
            int e = -1;
            while ((mant & 0x400u) == 0) { mant <<= 1; --e; }
            mant &= 0x3FFu;
            bits |= (unsigned int) (127 - 15 + 1 + e) << 23 | mant << 13;
        }
    } else if (exp == 0x1F) {
        bits |= 0x7F800000u | (mant << 13);                       // inf, or a quiet NaN
    } else {
        bits |= (unsigned int) ((int) exp + 127 - 15) << 23 | (mant << 13);
    }
    float v = 0.f;
    __builtin_memcpy(&v, &bits, sizeof v);
    return v;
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

    // ---- 7. the tier side: one seat answered by one side, and the framing a tier step writes
    {
        // The tier runs expert 0 of this layer and a card answers 1 and 2 (run_card polarity: 0 = the tier).
        int run[3] = { 0, 5, 1 };
        check(!seat_answers_on_tier(nullptr, 0), "no tier on this layer: the tier has no row to give");
        check(seat_answers_on_tier(run, 0), "a seat the tier runs is recorded in its step, ahead of the fold");
        check(!seat_answers_on_tier(run, 1) && !seat_answers_on_tier(run, 2), "a seat a card runs stays on the card");
        bool one_side = true;
        for (int e = 0; e < 3; ++e)
            if (!answered_on_exactly_one_side(run, e)) one_side = false;
        check(answered_on_exactly_one_side(nullptr, 7) && one_side,
              "exactly one reading claims each expert, with a tier table and without one");

        // l2_pf.cu:1838 builds both run tables from one take[] with mirrored polarity, and the tap reads only the
        // cards' table. Read the tier's own copy with the cards' rule and it answers backwards: that is the trap.
        const int take[4] = { 1, 0, 1, 0 };
        bool mirrored = true;
        for (int e = 0; e < 4; ++e) {
            const int tier_table[1] = { take[e] };             // ht[i] = take[i]: 1 = the tier runs it
            const int cards_table[1] = { take[e] ? 0 : 1 };    // hc[i] = take[i] ? 0 : 1: 0 = the tier runs it
            if (seat_answers_on_tier(cards_table, 0) != (take[e] == 1)) mirrored = false;
            if (seat_answers_on_card(tier_table, 0) != (take[e] == 1)) mirrored = false;
            if (seat_answers_on_card(cards_table, 0) == seat_answers_on_tier(cards_table, 0)) mirrored = false;
        }
        check(mirrored, "the tier's table answers 1 where the cards' table answers 0, and the tap asks the cards' "
                        "table from both sides");

        // What a tier step writes is this framing and nothing else: one file per card, h_pre the same row of the
        // chunk's input on both (the tier copied one card's rows into s.xin), h_post that card's partial of the
        // seat's down product. Write two cards' rows and read them back the way tools/l8b2_distill.py does.
        std::vector<Seat> seats(1);
        seats[0].layer = 24; seats[0].expert = 370;
        const int dim = 4;
        const int tok[2] = { 0, 2 };
        const float post[2][2][4] = {
            { { 1.f, 2.f, 3.f, 4.f }, { 5.f, 6.f, 7.f, 8.f } },        // card 0's partials
            { { 0.5f, -2.f, 0.f, 1.f }, { -1.f, 1.f, -1.f, 1.f } },     // card 1's partials
        };
        char path[512];
        std::snprintf(path, sizeof path, "%s/l8tap-tier-%d.bin",
                      getenv("TMPDIR") ? getenv("TMPDIR") : ".", (int) getpid());
        FILE* w = std::fopen(path, "wb");
        check(w != nullptr, "a tier tap can be opened where the run put TMPDIR");
        if (w) {
            std::vector<unsigned char> head((size_t) kHeaderBytes, 0);
            encode_header(head.data(), dim, 2, 2048, seats);
            bool wrote = std::fwrite(head.data(), 1, (size_t) kHeaderBytes, w) == (size_t) kHeaderBytes;
            std::vector<unsigned char> rec((size_t) record_bytes(dim), 0);
            const uint16_t pre[4] = { 0x3C00, 0x4000, 0x3800, 0x0000 };   // 1, 2, 0.5, 0
            for (int c = 0; c < 2 && wrote; ++c) {
                for (int i = 0; i < 2; ++i) {
                    encode_record(rec.data(), 24, 370, tok[i], i);
                    uint16_t* halves = reinterpret_cast<uint16_t*>(rec.data() + kRecordHeadBytes);
                    for (int k = 0; k < dim; ++k) halves[k] = pre[k];
                    for (int k = 0; k < dim; ++k) halves[dim + k] = h_from_f32(post[c][i][k]);
                    if (std::fwrite(rec.data(), 1, (size_t) record_bytes(dim), w) != (size_t) record_bytes(dim))
                        wrote = false;
                }
            }
            std::fclose(w);
            check(wrote, "and a step can write a header plus two cards' rows through it");
            FILE* r = std::fopen(path, "rb");
            check(r != nullptr, "the file a tier step wrote can be read back");
            if (r) {
                const size_t want_bytes = (size_t) kHeaderBytes + 4 * (size_t) record_bytes(dim);
                std::vector<unsigned char> all(want_bytes);
                const size_t got = std::fread(all.data(), 1, want_bytes, r);
                std::fclose(r);
                check(got == want_bytes, "it holds a header and four records of 16 + dim*4 bytes, no more");
                check(header_matches(all.data(), dim, 2), "and a reader expecting two cards takes it");
                check(!header_matches(all.data(), dim, 1), "while a reader expecting one card refuses it, which is how "
                                                           "a missing partial is caught rather than half-summed");
                bool heads_ok = true, seq_ok = true;
                for (int i = 0; i < 4; ++i) {
                    const unsigned char* p = all.data() + kHeaderBytes + (size_t) i * (size_t) record_bytes(dim);
                    const RecordHead rh = decode_record(p);
                    if (rh.layer != 24 || rh.expert != 370 || rh.token_pos != tok[i % 2]) heads_ok = false;
                    if (rh.seq != i % 2) seq_ok = false;
                }
                check(heads_ok, "every record names the seat and the token its pair came from, on both cards");
                check(seq_ok, "and both cards number the seat's rows the same way, so a reader can join them");

                // the two cards' halves of token 2 (records 1 and 3) added the way the ring and the distiller add them
                const unsigned char* c0 = all.data() + kHeaderBytes + (size_t) 1 * (size_t) record_bytes(dim);
                const unsigned char* c1 = all.data() + kHeaderBytes + (size_t) 3 * (size_t) record_bytes(dim);
                const uint16_t* p0 = reinterpret_cast<const uint16_t*>(c0 + kRecordHeadBytes + dim * 2);
                const uint16_t* p1 = reinterpret_cast<const uint16_t*>(c1 + kRecordHeadBytes + dim * 2);
                const uint16_t* h0 = reinterpret_cast<const uint16_t*>(c0 + kRecordHeadBytes);
                const uint16_t* h1 = reinterpret_cast<const uint16_t*>(c1 + kRecordHeadBytes);
                const float answer[4] = { 4.f, 7.f, 6.f, 9.f };
                bool summed = true, pre_same = true;
                for (int k = 0; k < dim; ++k) {
                    if (half_to_f32(p0[k]) + half_to_f32(p1[k]) != answer[k]) summed = false;
                    if (h0[k] != h1[k]) pre_same = false;
                }
                check(summed, "card 0's partial plus card 1's partial is the seat's answer: 4, 7, 6, 9");
                check(pre_same, "and h_pre is one row both files carry the same, because the tier copied one card's rows");
                check(h_from_f32(5.f) == 0x4500 && half_to_f32(0x4500) == 5.f,
                      "the roundtrip is exact where a half can be exact, which is what a trained delta compares to");
            }
            std::remove(path);
        }
    }

    // ---- 8. Step 8b-3: a seat that moves keeps recording, and each window gets its own leaf
    {
        // One run table, read the two ways the two sides read it. The tier runs expert 0; a card answers 1 and 2.
        int run[3] = { 0, 5, 1 };

        // Which side, this pass. Both readings take the budget as their first argument now, and the same budget means
        // the same thing on both sides: spent is the only permanent no.
        check(seat_records_on_tier(4, run, 0) && !seat_records_on_tier(4, run, 1),
              "a budget with room left records the seat the tier runs, and not the one a card runs");
        check(seat_records_on_card(4, run, 1) && !seat_records_on_card(4, run, 0),
              "and the card side records the seats it runs, the same rule upside down");
        check(!seat_records_on_tier(0, run, 0) && !seat_records_on_card(0, run, 1),
              "a spent budget stops recording on both sides: that, and only that, is retirement");

        // The point of the split: `l2: dyn` moves the seat while the same process serves. Expert 370 of layer 24 sat
        // on the tier for a look, a swap put it back on a card, and the run of 2026-12-28 latched said_off on the way
        // and then recorded nothing for either side - 555 rows per card in one boot, 3 in the next
        // (logs/work.log:20211-20215). Walk the same seat over a move and it has to answer on whichever side lands.
        bool moved = true;
        for (int pass = 0; pass < 6; ++pass) {
            const bool on_tier = (pass % 2) == 0;          // what a swap would look like, per look
            const int cards[1] = { on_tier ? 0 : 1 };      // the cards' table: 0 = the tier runs it
            const bool card_side = seat_records_on_card(2048, cards, 0);
            const bool tier_side = seat_records_on_tier(2048, cards, 0);
            if (card_side == tier_side) moved = false;                 // both or neither: one seat, two writers
            if (card_side != !on_tier) moved = false;                  // recorded on the side it is not standing on
            if (!card_side && !tier_side) moved = false;               // the seat went silent mid-run
        }
        check(moved, "a seat that crosses between the tier and a card every look records on the side it is standing "
                     "on, every look, and never twice for one pass");
        // ... and the same walk with the budget running out: the last word is the cap, not the side it last saw.
        bool cap_wins = true;
        for (int left = 3; left >= 0; --left) {
            const int cards[1] = { 0 };                    // the tier runs it
            if (seat_records_on_card(left, cards, 0)) cap_wins = false;
            if (seat_records_on_tier(left, cards, 0) != (left > 0)) cap_wins = false;
        }
        check(cap_wins, "and the budget is still the only thing that ends a seat, whichever side it was standing on");

        // The budget asked a second time, because a tier step plans one note and then writes it once *per card*
        // (l8_tap.cpp:tier_close loops over the cards that saw the step). Two cards, one plan: window 2 of the desk
        // run closed at `24:370:2080:-32` -- 64 rows landed for a seat with 32 left, over a
        // FNX_TAP_MAX_SAMPLES of 2048 (logs/tmp/s8b3_online/run.json, tap windows).
        bool budget_holds = true;
        for (int left = 0; left <= 8; ++left) {
            int stays = left;
            for (int card = 0; card < 4; ++card) {            // more writers than this machine has cards
                const int take = rows_to_write(stays, 32);    // one note, planned at 32 rows
                if (take > stays || stays - take < 0) budget_holds = false;
                stays -= take;
            }
            if (left > 0 && stays != 0) budget_holds = false;   // 8 left buys 8 rows, not 32 and not 16
            if (left == 0 && stays != 0) budget_holds = false;  // a retired seat writes nothing, on either side
        }
        check(budget_holds, "a seat written by every card still spends exactly its budget, and `left` never reads "
                            "below zero: the desk run's -32 cannot come back");
        check(rows_to_write(32, 32) == 32 && rows_to_write(31, 32) == 31 && rows_to_write(32, 7) == 7,
              "the first writer takes the note, a second takes only what is left, a short note is not stretched");
        check(rows_to_write(0, 32) == 0 && rows_to_write(-5, 32) == 0 && rows_to_write(4, 0) == 0,
              "a spent budget or an empty note writes nothing at all");
        check(rows_to_take(2048, 4096) == kRowsPerNote && rows_to_write(2048, 4096) == 2048,
              "the plan's cap and the writer's cap are different questions, and neither one is the other's answer");

        // One leaf per window, and generation 0 is the name every reader already knows (a runner, the distiller and
        // the l8_bench reports all open `l8tap-dim2560-card0.bin`).
        const std::string g0 = file_of_window("/tap", 2560, 0, 0);
        check(g0 == file_of("/tap", 2560, 0), "window 0 names the leaf every reader has always opened");
        check(g0 == "/tap/l8tap-dim2560-card0.bin", "which is that name, byte for byte");
        check(file_of_window("/tap", 2560, 1, 0) == "/tap/l8tap-dim2560-card1.bin",
              "one per card, still");
        const std::string g1 = file_of_window("/tap", 2560, 0, 1);
        check(g1 == "/tap/l8tap-dim2560-g1-card0.bin",
              "the next window opens its own fresh leaf beside the closed one, so nothing reopens a file in \"wb\" "
              "under a reader that has not finished it");
        bool windowed = true;
        for (int gen = 0; gen < 8; ++gen)
            for (int c = 0; c < 2; ++c) {
                const std::string a = file_of_window("/tap", 2560, c, gen);
                if (a.empty() || a.find(".bin") == std::string::npos) windowed = false;
                for (int g2 = 0; g2 < gen; ++g2)
                    if (a == file_of_window("/tap", 2560, c, g2)) windowed = false;
            }
        check(windowed, "every window and every card has its own name, and no two of them collide");
        check(file_of_window("/tap", 2560, 0, -1) == file_of("/tap", 2560, 0),
              "a window number below zero is the boot's own window, not a name nobody asked for");
    }

    if (fails)
        std::printf("FAILED: %d l8 tap rule checks\n", fails);
    else
        std::printf("ok: all l8 tap rules hold\n");
    return fails ? 1 : 0;
}
