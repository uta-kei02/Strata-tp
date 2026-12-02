// Phase 11 (dyn draft vocabulary): the model-form-independent half of the dynamic draft head, with no CUDA in it so a
// host test can run the whole policy (out/_work/p11_dyn_draft/test_dyn_draft.cpp).
//
// WHAT IT DECIDES. The draft head reads M_card rows of the model's own output.weight, and a tensor parallel card holds
// only [v0, v1) of it. Every M_card rows of a card are therefore a choice, and the choice that pays is the one holding
// the ids this conversation actually produces: the ids seen in the prompt and the last window of generated tokens, then
// the bands of the scripts the same window shows, then this card's rows in the order the vocabulary file lists them
// (byte-level BPE ids: low id = early merge = common). Nothing here names a model: the row count, the card ranges and
// the hidden width come in as arguments, and scripts come from the meta file's table of ids, not from a word list.
//
// THE META FILE (dyn_draft.hpp spells out where it comes from) is two bytes an id: which script its text is in, and
// how common it is. A server that already has a tokenizer (GGUF, safetensors, a Strata pack: any of them) writes it
// once at startup; 248,320 ids is 497 KB.
#pragma once

#include <algorithm>
#include <climits>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <deque>
#include <fstream>
#include <string>
#include <vector>

namespace fnx {
namespace dd {

// ---------------------------------------------------------------- the scripts
// kCjkSymbol is CJK punctuation, which never stands up as a band of its own (a Japanese text's commas are not a
// language): it follows han and kana. kFrag is a token that is a piece of a UTF-8 sequence (byte-level BPE holds many,
// and they carry no text of their own to read a script from): no band, but the seen-id tier still reaches them.
enum Script : uint8_t {
    kArabic = 0, kBopomofo, kCjkSymbol, kControl, kCyrillic, kDigit, kFrag, kGreek, kHan, kHangul, kHebrew, kIndic,
    kKana, kLatin, kOther, kSpace, kSymbol, kThai, kNScript
};

inline const char* script_name(int s) {
    static const char* n[kNScript] = {"arabic", "bopomofo", "cjk_symbol", "control", "cyrillic", "digit", "frag_other",
                                      "greek", "han", "hangul", "hebrew", "indic", "kana", "latin", "other", "space",
                                      "symbol", "thai"};
    return s >= 0 && s < kNScript ? n[s] : "?";
}

// the base: the ids every draft vocabulary already holds (ASCII letters, digits, punctuation, spaces, controls) and
// CJK punctuation, which belongs to whichever of han / kana is up. None of them is ever counted as a language.
inline bool is_base(int s) { return s == kLatin || s == kSpace || s == kDigit || s == kSymbol || s == kControl || s == kCjkSymbol; }
// a band that may stand up on its own once its share of the window passes the threshold. Listed, not range-checked:
// kFrag and kOther sit inside the enum's span and are not languages, and kCjkSymbol is base (it follows han / kana).
inline bool is_bandable(int s) {
    switch (s) {
        case kArabic: case kBopomofo: case kCyrillic: case kGreek: case kHan: case kHangul: case kHebrew: case kIndic:
        case kKana: case kThai: return true;
        default: return false;
    }
}

// the order the bands are packed in: by name, so a run is reproducible whatever order the ids came in
inline const int* band_order(int& n) {
    static const int o[] = {kArabic, kBopomofo, kCjkSymbol, kCyrillic, kGreek, kHan, kHangul, kHebrew, kIndic, kKana,
                            kThai};
    n = (int) (sizeof(o) / sizeof(o[0]));
    return o;
}

// ---------------------------------------------------------------- the text of a token
// byte-level BPE: the vocabulary's characters stand for bytes. GPT-2's table, which the tokenizers this engine runs on
// all use: the 188 printable bytes stand for themselves and the 68 missing ones (0..32, 127..160, 173) get the code
// points U+0100 up, in byte order. A character outside the table is what the real tokenizer reads it as: '?'.
inline int byte_of(int cp) {
    if (cp >= 33 && cp <= 126) return cp;
    if (cp >= 161 && cp <= 172) return cp;
    if (cp >= 174 && cp <= 255) return cp;
    if (cp >= 0x100 && cp < 0x121) return cp - 0x100;
    if (cp >= 0x121 && cp < 0x143) return 127 + (cp - 0x121);
    if (cp == 0x143) return 173;
    return '?';
}
// does this code point stand for a byte, the way a byte-level BPE vocabulary writes one? The table's own code points
// are the only ones that mean a byte; anything else is a character of a real-text vocabulary, and reads as itself.
inline bool is_table_cp(int cp) {
    return (cp >= 33 && cp <= 126) || (cp >= 161 && cp <= 172) || (cp >= 174 && cp <= 255) || (cp >= 0x100 && cp <= 0x143);
}

// one code point of s[i..n); used carries its length. False when the bytes there are not one complete sequence:
// a fragment, an overlong form, a surrogate, or something past U+10FFFF is not a character.
inline bool decode_one(const uint8_t* s, size_t n, size_t i, size_t& used, int& cp) {
    if (i >= n) return false;
    const uint8_t c0 = s[i];
    if (c0 < 0x80) cp = c0, used = 1;
    else {
        int want = 0, val = 0;
        if ((c0 & 0xE0) == 0xC0) want = 1, val = c0 & 0x1F;
        else if ((c0 & 0xF0) == 0xE0) want = 2, val = c0 & 0x0F;
        else if ((c0 & 0xF0) == 0xF0) want = 3, val = c0 & 0x07;
        else return false;
        if (i + (size_t) want >= n) return false;
        for (int k = 1; k <= want; ++k) {
            const uint8_t ck = s[i + (size_t) k];
            if ((ck & 0xC0) != 0x80) return false;
            val = (val << 6) | (ck & 0x3F);
        }
        if ((want == 1 && val < 0x80) || (want == 2 && val < 0x800) || (want == 3 && val < 0x10000)) return false;
        if (val >= 0xD800 && val <= 0xDFFF) return false;   // a surrogate is never a character of its own
        if (val > 0x10FFFF) return false;
        cp = val, used = (size_t) want + 1;
    }
    return true;
}

inline bool decode_utf8(const std::vector<uint8_t>& s, size_t& i, int& cp) {
    size_t used = 0;
    if (!decode_one(s.data(), s.size(), i, used, cp)) return false;
    i += used;
    return true;
}

inline void encode_utf8(int cp, std::vector<uint8_t>& out) {
    if (cp < 0x80) out.push_back((uint8_t) cp);
    else if (cp < 0x800) out.push_back((uint8_t) (0xC0 | (cp >> 6))), out.push_back((uint8_t) (0x80 | (cp & 0x3F)));
    else if (cp < 0x10000) {
        out.push_back((uint8_t) (0xE0 | (cp >> 12))), out.push_back((uint8_t) (0x80 | ((cp >> 6) & 0x3F))),
            out.push_back((uint8_t) (0x80 | (cp & 0x3F)));
    } else {
        out.push_back((uint8_t) (0xF0 | (cp >> 18))), out.push_back((uint8_t) (0x80 | ((cp >> 12) & 0x3F))),
            out.push_back((uint8_t) (0x80 | ((cp >> 6) & 0x3F))), out.push_back((uint8_t) (0x80 | (cp & 0x3F)));
    }
}

// The token's text as bytes, whichever way a vocabulary spells it. A byte-level BPE (GPT-2, Qwen and the tokenizers
// this engine runs on) writes bytes with the table above, so every character of one of its tokens is a table
// character and comes back as the byte it stands for - byte 0xE6 plus 0xBC plus 0xA2, which is one han character.
// A vocabulary that writes text instead (SentencePiece, and the tokens a GGUF file lists for some models) holds code
// points the table has no byte for; those keep their own UTF-8, which decodes to the same characters. Neither form
// is a special case here, and neither one is what the other would read: this is what makes the same meta file work
// for a GGUF, a safetensors pack and a Strata pack without naming any of them.
inline void token_bytes(const std::string& tok, std::vector<uint8_t>& out) {
    out.clear();
    const std::vector<uint8_t> raw(tok.begin(), tok.end());
    size_t i = 0;
    while (i < raw.size()) {
        int cp = 0;
        if (!decode_utf8(raw, i, cp)) {
            out.push_back((uint8_t) '?'), ++i;
            continue;
        }
        if (is_table_cp(cp))
            out.push_back((uint8_t) byte_of(cp));
        else
            encode_utf8(cp, out);
    }
}
// ---------------------------------------------------------------- which script a character is in
// A range table, nothing else: no word list, no model's vocabulary. Three blocks, first match wins.
//
//   1. the exceptions, where reading the character with NFKC moves it out of the block its own code point sits in
//      (U+0374 is a Greek letter written as a Latin one, U+3038 is a CJK symbol that means a han character),
//   2. the blocks themselves,
//   3. the same exceptions on the other side: code points outside a block whose NFKC reading is inside one
//      (the CJK compatibility squares, halfwidth kana, the Arabic presentation forms in plane 1).
//
// A code point none of them mentions is kControl: unassigned, or a control, or a symbol like a currency sign.
// Which of those it is never changes what the planner does, because none of them is a language.
struct Range { uint32_t lo, hi; uint8_t g; };

inline const Range* ranges(int& n) {
    static const Range t[] = {
        // 1. NFKC moves these out of their own block
        {0x374, 0x374, kLatin}, {0x37A, 0x37A, kOther}, {0x37E, 0x37E, kSymbol}, {0x384, 0x385, kControl},
        {0x387, 0x387, kSymbol}, {0x3038, 0x303A, kHan}, {0x309B, 0x309C, kControl}, {0xFC5E, 0xFC63, kOther},
        {0xFE70, 0xFE70, kOther}, {0xFE72, 0xFE72, kOther}, {0xFE74, 0xFE74, kOther}, {0xFE76, 0xFE76, kOther},
        {0xFE78, 0xFE78, kOther}, {0xFE7A, 0xFE7A, kOther}, {0xFE7C, 0xFE7C, kOther}, {0xFE7E, 0xFE7E, kOther},
        // 2. the blocks
        {0x41, 0x5A, kLatin}, {0x61, 0x7A, kLatin}, {0xC0, 0x24F, kLatin}, {0x250, 0x2FF, kLatin},
        {0x1E00, 0x1EFF, kLatin}, {0x370, 0x3FF, kGreek}, {0x400, 0x52F, kCyrillic}, {0x530, 0x58F, kOther},
        {0x590, 0x5FF, kHebrew}, {0x600, 0x6FF, kArabic}, {0x750, 0x77F, kArabic}, {0x7C0, 0x8FF, kArabic},
        {0x900, 0xDFF, kIndic}, {0xE00, 0xEFF, kThai}, {0x1000, 0x109F, kOther}, {0x10A0, 0x10FF, kOther},
        {0x1100, 0x11FF, kHangul}, {0x1200, 0x137F, kOther}, {0x20000, 0x3134F, kHan}, {0x3000, 0x303F, kCjkSymbol},
        {0x3041, 0x309F, kKana}, {0x30A0, 0x30FF, kKana}, {0x3100, 0x312F, kBopomofo}, {0x3130, 0x318F, kHangul},
        {0x31F0, 0x31FF, kKana}, {0x3400, 0x4DBF, kHan}, {0x4E00, 0x9FFF, kHan}, {0xA960, 0xA97F, kHangul},
        {0xAC00, 0xD7AF, kHangul}, {0xD7B0, 0xD7FF, kHangul}, {0xF900, 0xFAFF, kHan}, {0xFB50, 0xFDFF, kArabic},
        {0xFE70, 0xFEFF, kArabic}, {0x1B000, 0x1B16F, kKana},
        // 3. NFKC reads these into a block
        {0xB5, 0xB5, kGreek}, {0x1D5D, 0x1D61, kGreek}, {0x1D66, 0x1D6A, kGreek}, {0x1D78, 0x1D78, kCyrillic},
        {0x1DBF, 0x1DBF, kGreek}, {0x1F71, 0x1F71, kGreek}, {0x1F73, 0x1F73, kGreek}, {0x1F75, 0x1F75, kGreek},
        {0x1F77, 0x1F77, kGreek}, {0x1F79, 0x1F79, kGreek}, {0x1F7B, 0x1F7B, kGreek}, {0x1F7D, 0x1F7D, kGreek},
        {0x1FBB, 0x1FBB, kGreek}, {0x1FBE, 0x1FBE, kGreek}, {0x1FC9, 0x1FC9, kGreek}, {0x1FCB, 0x1FCB, kGreek},
        {0x1FD3, 0x1FD3, kGreek}, {0x1FDB, 0x1FDB, kGreek}, {0x1FE3, 0x1FE3, kGreek}, {0x1FEB, 0x1FEB, kGreek},
        {0x1FF9, 0x1FF9, kGreek}, {0x1FFB, 0x1FFB, kGreek}, {0x2126, 0x2126, kGreek}, {0x2135, 0x2138, kHebrew},
        {0x213C, 0x213F, kGreek}, {0x2E9F, 0x2E9F, kHan}, {0x2EF3, 0x2EF3, kHan}, {0x2F00, 0x2FD5, kHan},
        {0x3192, 0x319F, kHan}, {0x3244, 0x3247, kHan}, {0x3260, 0x327E, kHangul}, {0x3280, 0x32B0, kHan},
        {0x32D0, 0x32FE, kKana}, {0x32FF, 0x32FF, kHan}, {0x3300, 0x3357, kKana}, {0x337B, 0x337F, kHan},
        {0x3382, 0x3382, kGreek}, {0x338C, 0x338D, kGreek}, {0x3395, 0x3395, kGreek}, {0x339B, 0x339B, kGreek},
        {0x33B2, 0x33B2, kGreek}, {0x33B6, 0x33B6, kGreek}, {0x33BC, 0x33BC, kGreek}, {0xA69C, 0xA69D, kCyrillic},
        {0xFB1D, 0xFB1D, kHebrew}, {0xFB1F, 0xFB28, kHebrew}, {0xFB2A, 0xFB36, kHebrew}, {0xFB38, 0xFB3C, kHebrew},
        {0xFB3E, 0xFB3E, kHebrew}, {0xFB40, 0xFB41, kHebrew}, {0xFB43, 0xFB44, kHebrew}, {0xFB46, 0xFB4F, kHebrew},
        {0xFF65, 0xFF9F, kKana}, {0xFFA0, 0xFFBE, kHangul}, {0xFFC2, 0xFFC7, kHangul}, {0xFFCA, 0xFFCF, kHangul},
        {0xFFD2, 0xFFD7, kHangul}, {0xFFDA, 0xFFDC, kHangul}, {0x1D6A8, 0x1D6C0, kGreek},
        {0x1D6C2, 0x1D6DA, kGreek}, {0x1D6DC, 0x1D6FA, kGreek}, {0x1D6FC, 0x1D714, kGreek},
        {0x1D716, 0x1D734, kGreek}, {0x1D736, 0x1D74E, kGreek}, {0x1D750, 0x1D76E, kGreek},
        {0x1D770, 0x1D788, kGreek}, {0x1D78A, 0x1D7A8, kGreek}, {0x1D7AA, 0x1D7C2, kGreek},
        {0x1D7C4, 0x1D7CB, kGreek}, {0x1E030, 0x1E049, kCyrillic}, {0x1E04B, 0x1E06B, kCyrillic},
        {0x1E06D, 0x1E06D, kCyrillic}, {0x1EE00, 0x1EE03, kArabic}, {0x1EE05, 0x1EE1F, kArabic},
        {0x1EE21, 0x1EE22, kArabic}, {0x1EE24, 0x1EE24, kArabic}, {0x1EE27, 0x1EE27, kArabic},
        {0x1EE29, 0x1EE32, kArabic}, {0x1EE34, 0x1EE37, kArabic}, {0x1EE39, 0x1EE39, kArabic},
        {0x1EE3B, 0x1EE3B, kArabic}, {0x1EE42, 0x1EE42, kArabic}, {0x1EE47, 0x1EE47, kArabic},
        {0x1EE49, 0x1EE49, kArabic}, {0x1EE4B, 0x1EE4B, kArabic}, {0x1EE4D, 0x1EE4F, kArabic},
        {0x1EE51, 0x1EE52, kArabic}, {0x1EE54, 0x1EE54, kArabic}, {0x1EE57, 0x1EE57, kArabic},
        {0x1EE59, 0x1EE59, kArabic}, {0x1EE5B, 0x1EE5B, kArabic}, {0x1EE5D, 0x1EE5D, kArabic},
        {0x1EE5F, 0x1EE5F, kArabic}, {0x1EE61, 0x1EE62, kArabic}, {0x1EE64, 0x1EE64, kArabic},
        {0x1EE67, 0x1EE6A, kArabic}, {0x1EE6C, 0x1EE72, kArabic}, {0x1EE74, 0x1EE77, kArabic},
        {0x1EE79, 0x1EE7C, kArabic}, {0x1EE7E, 0x1EE7E, kArabic}, {0x1EE80, 0x1EE89, kArabic},
        {0x1EE8B, 0x1EE9B, kArabic}, {0x1EEA1, 0x1EEA3, kArabic}, {0x1EEA5, 0x1EEA9, kArabic},
        {0x1EEAB, 0x1EEBB, kArabic}, {0x1F200, 0x1F202, kKana}, {0x1F210, 0x1F212, kHan},
        {0x1F213, 0x1F213, kKana}, {0x1F214, 0x1F23B, kHan}, {0x1F250, 0x1F251, kHan},
        // the ASCII and Latin-1 base, so a token of punctuation or digits reads as what it is
        {0x20, 0x20, kSpace}, {0x21, 0x23, kSymbol}, {0x25, 0x2B, kSymbol}, {0x2C, 0x2F, kSymbol},
        {0x30, 0x39, kDigit}, {0x3A, 0x3B, kSymbol}, {0x3F, 0x40, kSymbol}, {0x5B, 0x5D, kSymbol},
        {0x5F, 0x5F, kSymbol}, {0x7B, 0x7B, kSymbol}, {0x7D, 0x7D, kSymbol}, {0xA0, 0xA0, kSpace},
        {0xA1, 0xA1, kSymbol}, {0xA7, 0xA7, kSymbol}, {0xAA, 0xAA, kLatin}, {0xAB, 0xAB, kSymbol},
        {0xB2, 0xB3, kDigit}, {0xB6, 0xB7, kSymbol}, {0xB9, 0xB9, kDigit}, {0xBA, 0xBA, kLatin},
        {0xBB, 0xBB, kSymbol}, {0xBC, 0xBE, kDigit}, {0xBF, 0xBF, kSymbol}, {0x300, 0x36F, kSymbol},
        {0x1AB0, 0x1AFF, kSymbol}, {0x1DC0, 0x1DFF, kSymbol}, {0x2000, 0x200A, kSpace}, {0x2010, 0x2027, kSymbol},
        {0x2028, 0x2029, kSpace}, {0x202A, 0x202E, kControl}, {0x202F, 0x202F, kSpace},
        {0x2030, 0x205E, kSymbol}, {0x205F, 0x205F, kSpace}, {0x2060, 0x206F, kControl}, {0x20D0, 0x20F0, kSymbol},
        {0xFE20, 0xFE2F, kSymbol},
    };
    n = (int) (sizeof(t) / sizeof(t[0]));
    return t;
}

// what the real tokenizer reads a fullwidth or compatibility form as: U+FF01..U+FF5E are ASCII with a different
// code point. Everything else is itself; the table above already carries the rest of the compatibility readings.
inline int nfkc_lite(int cp) { return cp >= 0xFF01 && cp <= 0xFF5E ? cp - 0xFEE0 : cp; }

inline int char_group(int cp) {
    const int o = nfkc_lite(cp);
    int n = 0;
    const Range* t = ranges(n);
    for (int i = 0; i < n; ++i)
        if ((uint32_t) o >= t[i].lo && (uint32_t) o <= t[i].hi) return (int) t[i].g;
    return kControl;
}

// Python's str.isspace(): the separators plus the four controls that separate lines. A token of nothing but these
// carries no script of its own.
inline bool is_spaceish(int cp) {
    if (cp >= 0x09 && cp <= 0x0D) return true;
    if (cp >= 0x1C && cp <= 0x1F) return true;
    if (cp == 0x20 || cp == 0x85 || cp == 0xA0 || cp == 0x1680) return true;
    if (cp >= 0x2000 && cp <= 0x200A) return true;
    return cp == 0x2028 || cp == 0x2029 || cp == 0x202F || cp == 0x205F || cp == 0x3000;
}

// whole-slice UTF-8: the n bytes are a text only if they are one or more complete sequences end to end
inline bool decode_all(const uint8_t* b, size_t n, std::vector<int>& cps) {
    cps.clear();
    size_t i = 0;
    while (i < n) {
        size_t used = 0;
        int cp = 0;
        if (!decode_one(b, n, i, used, cp)) return false;
        cps.push_back(cp);
        i += used;
    }
    return true;
}

// a token that is a piece of a UTF-8 sequence: read the script off its leading byte. Only the unambiguous ones;
// anything else is kFrag, which no band can be built from but the seen-id tier still reaches.
inline int frag_group(const uint8_t* b, int n) {
    for (int i = 0; i < n; ++i) {
        const uint8_t x = b[i];
        if (x < 0xC0) continue;
        const int nxt = i + 1 < n ? (int) b[i + 1] : -1;
        if (x <= 0xC3) return kLatin;
        if (x == 0xCE || x == 0xCF) return kGreek;
        if (x == 0xD0 || x == 0xD1) return kCyrillic;
        if (x == 0xD8 || x == 0xD9) return kArabic;
        if (x == 0xE3) return nxt == 0x80 ? kCjkSymbol : kKana;
        if (x >= 0xE4 && x <= 0xE9) return kHan;
        if (x >= 0xEA && x <= 0xED) return kHangul;
        if (x >= 0xE0 && x <= 0xE2) return kIndic;
        return kOther;
    }
    return kFrag;
}

// ---------------------------------------------------------------- the script of a vocabulary id
// The token's characters stand for bytes; read the text those bytes make and take the script that has most of its
// characters (a tie goes to the one that appears first, which is what a stable sort of the counts gives). With
// nothing to read the script from, a partial sequence says which one by its leading byte; a token of spaces says
// nothing; the rest is kFrag. Same rule for every vocabulary in every model form.
inline int classify_token(const std::string& tok) {
    std::vector<uint8_t> b;
    std::vector<int> cps;
    token_bytes(tok, b);
    size_t cut = b.size();
    bool text = false;
    while (cut > 0) {
        if (decode_all(b.data(), cut, cps)) { text = true; break; }
        --cut;
    }
    if (!text) cps.clear();

    int counts[kNScript] = {0};
    int order[kNScript], n_order = 0;
    for (size_t i = 0; i < cps.size(); ++i) {
        const int g = char_group(cps[i]);
        if (is_base(g)) continue;
        if (counts[g]++ == 0) order[n_order++] = g;
    }
    if (n_order) {
        int best = order[0];
        for (int i = 1; i < n_order; ++i)
            if (counts[order[i]] > counts[best]) best = order[i];
        return best;
    }

    bool all_space = true;
    for (size_t i = 0; i < cps.size(); ++i)
        if (!is_spaceish(cps[i])) all_space = false;
    // Nothing decoded at all (cut == 0): the bytes are one bare fragment, which is kFrag - a leading byte on its own
    // says too little (0xD0 is a Cyrillic start two thirds of the time and something else the rest), and the sim that
    // priced this feature counted it the same way. The leading byte table only decides when some text did decode.
    if (!b.empty() && all_space && !cps.empty())
        return cut < b.size() ? frag_group(b.data(), (int) b.size()) : (!cps.empty() ? char_group(cps[0]) : kFrag);
    if (!cps.empty()) {
        for (size_t i = 0; i < cps.size(); ++i)
            if (!is_spaceish(cps[i])) return char_group(cps[i]);
        return kSpace;
    }
    if (b.empty()) return kFrag;
    return cut == 0 ? kFrag : frag_group(b.data(), (int) b.size());
}

// ---------------------------------------------------------------- the meta file
// Two bytes an id: its script, and how common it is. 248,320 ids is 497 KB; the server writes it once from whichever
// tokenizer it already has, so nothing below this line needs a weight file, a GGUF key, or a hidden width.
const uint32_t kMagic = 0x4D444E46u;   // "FNDM" little endian
const uint32_t kMetaVersion = 1;
const int kMetaHeader = 12;

struct Meta {
    uint32_t vocab = 0;
    std::vector<uint8_t> script, rank;
    std::string src;
};

// how common an id is, from the only order a byte-level BPE vocabulary gives away for free: its own number.
// Low id = an early merge = a common string. Quantised to a byte, it is a stable rank; nothing about a model is in it.
inline uint8_t rank_of(int id, uint32_t vocab) {
    const uint32_t r = vocab ? (uint32_t) id * 256u / vocab : 0;
    return (uint8_t) (r > 255 ? 255 : r);
}

inline Meta meta_from_tokens(const std::vector<std::string>& tokens, const std::string& src) {
    Meta m;
    m.vocab = (uint32_t) tokens.size();
    m.script.resize(m.vocab, (uint8_t) kFrag);
    m.rank.resize(m.vocab, 0);
    for (uint32_t i = 0; i < m.vocab; ++i) {
        m.script[i] = (uint8_t) classify_token(tokens[i]);
        m.rank[i] = rank_of((int) i, m.vocab);
    }
    m.src = src;
    return m;
}

// the fallback when no tokenizer is around: a draft vocabulary file is a list of ids, and the ids in it are the ones
// somebody already chose as worth drafting. Everything in it is "other" script-wise, and the planner keeps them in
// the order the file lists them, which is what a rank from the file position gives.
inline Meta meta_from_ids(const std::vector<int>& ids, uint32_t vocab, const std::string& src) {
    Meta m;
    m.vocab = vocab;
    m.script.assign(vocab, (uint8_t) kOther);
    m.rank.assign(vocab, 255);
    for (size_t i = 0; i < ids.size(); ++i) {
        if (ids[i] < 0 || (uint32_t) ids[i] >= vocab) continue;
        m.script[ids[i]] = (uint8_t) kOther;
        m.rank[ids[i]] = rank_of((int) i, (uint32_t) ids.size());
    }
    m.src = src;
    return m;
}

inline bool read_meta(const std::string& path, Meta& m, std::string& err) {
    std::ifstream f(path, std::ios::binary);
    if (!f) { err = "cannot open " + path; return false; }
    char h[kMetaHeader];
    f.read(h, kMetaHeader);
    if (f.gcount() != kMetaHeader) { err = "short header in " + path; return false; }
    const uint32_t magic = (uint8_t) h[0] | ((uint8_t) h[1] << 8) | ((uint8_t) h[2] << 16) | ((uint32_t) h[3] << 24);
    const uint32_t ver = (uint8_t) h[4] | ((uint8_t) h[5] << 8) | ((uint8_t) h[6] << 16) | ((uint8_t) h[7] << 24);
    const uint32_t vocab = (uint8_t) h[8] | ((uint8_t) h[9] << 8) | ((uint8_t) h[10] << 16) | ((uint8_t) h[11] << 24);
    if (magic != kMagic) { err = "not a draft vocabulary meta: " + path; return false; }
    if (ver != kMetaVersion) { err = "meta version " + std::to_string(ver) + " is not " + std::to_string(kMetaVersion); return false; }
    if (!vocab || vocab > (1u << 26)) { err = "implausible vocabulary size " + std::to_string(vocab); return false; }
    std::vector<uint8_t> pair((size_t) vocab * 2);
    f.read((char*) pair.data(), (std::streamsize) pair.size());
    if (f.gcount() != (std::streamsize) pair.size()) { err = "short body in " + path; return false; }
    m.vocab = vocab;
    m.script.resize(vocab);
    m.rank.resize(vocab);
    for (uint32_t i = 0; i < vocab; ++i) {
        m.script[i] = pair[(size_t) i * 2];
        m.rank[i] = pair[(size_t) i * 2 + 1];
        if (m.script[i] >= kNScript) { err = "script " + std::to_string((int) m.script[i]) + " at id " + std::to_string(i); return false; }
    }
    m.src = path;
    return true;
}

inline bool write_meta(const std::string& path, const Meta& m) {
    std::ofstream f(path, std::ios::binary | std::ios::trunc);
    if (!f) return false;
    char h[kMetaHeader];
    const uint32_t vals[3] = {kMagic, kMetaVersion, m.vocab};
    for (int i = 0; i < 3; ++i)
        for (int k = 0; k < 4; ++k) h[i * 4 + k] = (char) ((vals[i] >> (8 * k)) & 0xFF);
    f.write(h, kMetaHeader);
    std::vector<uint8_t> pair((size_t) m.vocab * 2);
    for (uint32_t i = 0; i < m.vocab; ++i) {
        pair[(size_t) i * 2] = m.script[i];
        pair[(size_t) i * 2 + 1] = m.rank[i];
    }
    f.write((const char*) pair.data(), (std::streamsize) pair.size());
    return (bool) f;
}

// ---------------------------------------------------------------- the frame
// The frame is the M rows the draft head holds at one moment, split over the cards. A tensor parallel card holds only
// [v0, v1) of the model's own output.weight and can gather nothing else, so each card's share is chosen on its own and
// is exactly m_card = min(ceil(M / ncard), v1 - v0) ids: a card whose range is narrower than that keeps all of it, and
// no card ever leaves a row of its share empty. The order a card fills its share in IS the order the draft head reads
// its rows, so it is the order the priorities below are worth, and nothing in them names a model: M, the ranges and
// the vocabulary size come in as arguments, and the scripts come from the meta file's table of ids.
//
//   1. the ids this conversation actually used: the generated ones newest first, then the prompt's by how often it
//      says them (ties keep the order they first appeared in), both cut to [v0, v1);
//   2. the ids of every script the same text shows often enough to stand up as a band, ascending: a byte-level BPE
//      vocabulary lists the common strings first, so ascending id is a script's own frequency order;
//   3. the ids the run's startup draft vocabulary named, ascending: what somebody already chose as worth drafting, so
//      a run that never leaves its own language keeps the frame it started with;
//   4. every other id of the card, ascending: the base (ASCII, digits, punctuation) carries the low ids, so the left
//      over rows go to whatever is commonest on that card rather than to nothing.
//
// Which scripts stand up is decided with a threshold in each direction (on going up, off coming down) so a band that
// flickers at the margin cannot make the frame flicker with it.
struct Cfg {
    int M = 49152;            // rows the draft head holds in all, over every card
    int window = 512;         // generated tokens the policy remembers
    int cool = 32;            // draft rounds between two in-place updates: the cooldown
    double on = 0.02;         // a script's share of the text that raises a band
    double off = 0.005;       // the lower share that lets one down again
    double cover_min = 0.90;  // a prompt's ids the standing frame must hold, or it is rebuilt before its first row
    double miss_max = 0.15;   // generated ids outside the frame that rebuild it mid-run
};

// The policy in one place: the meta's table of ids, the cards' ranges, what has been seen, and the frame that follows.
// The engine holds exactly one of these behind FNX_DYN_DRAFT and a host test holds one too, so the whole decision runs
// with no card under it. Nothing it does touches CUDA: it hands back, per card, the ids to keep and the rows of that
// card's own output slice they live at.
class Policy {
  public:
    // ranges[c] = {v0, v1}, the rows of output.weight card c holds; seed = the draft vocabulary the run started with.
    // False with a reason when the meta or the ranges make no frame at all.
    bool init(const Meta& meta, const Cfg& cfg, const std::vector<std::pair<int, int>>& ranges, const std::vector<int>& seed,
              std::string& why) {
        on_ = false;
        ncard_ = (int) ranges.size();
        if (meta.vocab == 0) { why = "the draft vocabulary meta is empty"; return false; }
        if (ncard_ < 1 || ncard_ > 64) { why = "the card count is outside 1..64"; return false; }
        if (cfg.M < 1 || cfg.window < 1) { why = "the frame and the window must both be at least 1"; return false; }
        const int m = (cfg.M + ncard_ - 1) / ncard_;
        meta_ = meta;
        cfg_ = cfg;
        v0_.resize(ncard_);
        v1_.resize(ncard_);
        mcard_.resize(ncard_);
        foff_.resize(ncard_ + 1);
        for (int c = 0; c < ncard_; ++c) {
            const int lo = ranges[(size_t) c].first, hi = ranges[(size_t) c].second;
            if (lo < 0 || hi > (int) meta_.vocab || lo > hi) {
                why = "card " + std::to_string(c) + " holds [" + std::to_string(lo) + ", " + std::to_string(hi) +
                      "), which is not inside a vocabulary of " + std::to_string(meta_.vocab);
                return false;
            }
            v0_[(size_t) c] = lo;
            v1_[(size_t) c] = hi;
            mcard_[(size_t) c] = std::min(m, hi - lo);
            foff_[(size_t) c + 1] = foff_[(size_t) c] + mcard_[(size_t) c];
        }
        const size_t hold = (size_t) meta_.vocab;
        fmark_.assign(hold, 0);
        taken_.assign(hold, 0);
        pmark_.assign(hold, 0);
        pcnt_.assign(hold, 0);
        by_script_.assign((size_t) ncard_, std::vector<std::vector<int32_t>>(kNScript));
        for (int c = 0; c < ncard_; ++c) {
            by_script_[(size_t) c].assign(kNScript, {});
            for (int id = v0_[(size_t) c]; id < v1_[(size_t) c]; ++id)
                by_script_[(size_t) c][meta_.script[(size_t) id]].push_back((int32_t) id);
        }
        seed_.reserve(seed.size());
        for (int id : seed)
            if (id >= 0 && id < (int) meta_.vocab) seed_.push_back(id);
        std::sort(seed_.begin(), seed_.end());
        seed_.erase(std::unique(seed_.begin(), seed_.end()), seed_.end());
        frame_.assign(foff_[(size_t) ncard_], 0);
        src_.assign(foff_[(size_t) ncard_], 0);
        next_.assign(foff_[(size_t) ncard_], 0);
        active_.assign(kNScript, 0);
        frame_active_.assign(kNScript, 0);
        win_.clear();
        pids_.clear();
        porder_.clear();
        fepoch_ = tepoch_ = pepoch_ = 1;
        tok_seen_ = tok_miss_ = 0;
        since_ = rounds_ = 0;
        swaps_ = 0;
        last_miss_ = last_cover_ = -1.0;
        on_ = true;
        return true;
    }

    bool ready() const { return on_; }
    const Cfg& cfg() const { return cfg_; }
    uint32_t meta_vocab() const { return meta_.vocab; }
    const std::string& meta_src() const { return meta_.src; }
    int ncard() const { return ncard_; }
    int m_card(int c) const { return c >= 0 && c < ncard_ ? mcard_[(size_t) c] : 0; }
    int v0(int c) const { return c >= 0 && c < ncard_ ? v0_[(size_t) c] : 0; }
    int v1(int c) const { return c >= 0 && c < ncard_ ? v1_[(size_t) c] : 0; }
    // the frame: ids in [v0, v1) for card c, and the row of that card's own output slice each one lives at
    const int32_t* frame(int c) const { return frame_.data() + foff_[(size_t) c]; }
    const int32_t* rows(int c) const { return src_.data() + foff_[(size_t) c]; }
    long long swaps() const { return swaps_; }
    double last_miss_rate() const { return last_miss_; }
    // the bands that stand up right now, in the order they are packed in: for one diagnostic line
    std::string active_names() const {
        std::string s;
        int n = 0;
        const int* o = band_order(n);
        for (int i = 0; i < n; ++i)
            if (active_[(size_t) o[i]]) { if (!s.empty()) s += "+"; s += script_name(o[i]); }
        return s.empty() ? std::string("none") : s;
    }
    // an id is in the frame the cards hold right now (the engine's draft_index_ and this must agree)
    bool covered(int id) const { return id >= 0 && id < (int) meta_.vocab && fmark_[(size_t) id] == fepoch_; }

    // A prompt arrives. `fresh` is a new conversation, which drops the generated window with it. Returns why an update
    // is wanted - "" (the frame stays), "scripts" (the shape of the text changed), "prompt" (its ids are not held
    // well enough) - and never rebuilds by itself.
    const char* set_prompt(const int* ids, int n, bool fresh) {
        if (!on_) return "";
        if (fresh) win_.clear();
        if (++pepoch_ == INT32_MAX) reset_marks();
        pids_.clear();
        for (int i = 0; i < n; ++i) {
            const int id = ids[i];
            if (id < 0 || id >= (int) meta_.vocab) continue;
            if (pmark_[(size_t) id] != pepoch_) {
                pmark_[(size_t) id] = pepoch_;
                pcnt_[(size_t) id] = 1;
                pids_.push_back(id);
            } else
                ++pcnt_[(size_t) id];
        }
        detect();
        tok_seen_ = tok_miss_ = 0;
        since_ = 0;
        last_cover_ = cover_watch();
        if (active_ != frame_active_) return "scripts";
        if (last_cover_ < cfg_.cover_min) return "prompt";
        return "";
    }
    // the same, for a run with no prompt to speak of (a batch of rows the caller already has)
    const char* set_prompt(const std::vector<int>& ids, bool fresh) { return set_prompt(ids.data(), (int) ids.size(), fresh); }

    // tokens the run committed, in order: the generated ones. Counted into the window and against the standing frame.
    void observe(const int* ids, int n) {
        if (!on_) return;
        for (int i = 0; i < n; ++i) {
            const int id = ids[i];
            if (id < 0 || id >= (int) meta_.vocab) continue;
            win_.push_back(id);
            while ((int) win_.size() > cfg_.window) win_.pop_front();
            ++tok_seen_;
            if (fmark_[(size_t) id] != fepoch_) ++tok_miss_;
        }
    }
    void observe(const std::vector<int>& ids) { observe(ids.data(), (int) ids.size()); }

    // one draft round done (the cooldown counts these, so a chatty run cannot repack every round)
    void round() { ++rounds_; ++since_; }

    // mid-run trigger: the ids since the last update fell out of the frame often enough, and the cooldown has passed
    bool decode_says_update() {
        if (!on_ || since_ < cfg_.cool || tok_seen_ < (long long) cfg_.cool) return false;
        last_miss_ = (double) tok_miss_ / (double) tok_seen_;
        return last_miss_ > cfg_.miss_max;
    }
    // how many rounds until the cooldown is over (0: an update may run now)
    int cool_left() const { return since_ >= cfg_.cool ? 0 : cfg_.cool - since_; }

    // Rebuild the frame from what is seen now. Reports the coverage of the watched ids (the prompt plus the generated
    // window) before and after, and returns true when a card's rows actually changed - the only case in which the
    // engine has anything to gather.
    bool rebuild(double& cover_before, double& cover_after) {
        cover_before = cover_after = -1.0;
        if (!on_) return false;
        cover_before = cover_watch();
        prompt_order();
        if (++tepoch_ == INT32_MAX) { std::fill(taken_.begin(), taken_.end(), 0); tepoch_ = 1; }
        bool changed = false;
        for (int c = 0; c < ncard_; ++c) {
            const int lo = v0_[(size_t) c], hi = v1_[(size_t) c], cap = mcard_[(size_t) c];
            int32_t* f = next_.data() + foff_[(size_t) c];
            int k = 0;
            // 1. seen ids, newest first, then the prompt's by frequency
            for (auto it = win_.rbegin(); it != win_.rend() && k < cap; ++it) k = put(f, k, cap, lo, hi, *it);
            for (int id : porder_) {
                if (k >= cap) break;
                k = put(f, k, cap, lo, hi, id);
            }
            // 2. the bands that stand up, in band order, ascending within a band
            int n = 0;
            const int* o = band_order(n);
            for (int i = 0; i < n && k < cap; ++i) {
                if (!active_[(size_t) o[i]]) continue;
                for (int32_t id : by_script_[(size_t) c][(size_t) o[i]]) {
                    if (k >= cap) break;
                    k = put(f, k, cap, lo, hi, id);
                }
            }
            // 3. the startup draft vocabulary, ascending
            for (int32_t id : seed_) {
                if (k >= cap) break;
                k = put(f, k, cap, lo, hi, id);
            }
            // 4. every id of the card left, ascending: the base first, because the base holds the low ids
            for (int id = lo; id < hi && k < cap; ++id) k = put(f, k, cap, lo, hi, id);
            if (k != cap) { cover_after = cover_before; return false; }   // cannot happen: tier 4 has hi - lo = cap ids
            if (std::memcmp(f, frame_.data() + foff_[(size_t) c], (size_t) cap * 4) != 0) changed = true;
        }
        std::swap(frame_, next_);
        for (int c = 0; c < ncard_; ++c) {
            const int32_t* f = frame_.data() + foff_[(size_t) c];
            const int base = v0_[(size_t) c];
            for (int i = 0; i < mcard_[(size_t) c]; ++i) src_[(size_t) foff_[(size_t) c] + i] = f[i] - base;
        }
        if (++fepoch_ == INT32_MAX) { std::fill(fmark_.begin(), fmark_.end(), 0); fepoch_ = 1; }
        for (int32_t id : frame_) fmark_[(size_t) id] = fepoch_;
        frame_active_ = active_;
        cover_after = cover_watch();
        tok_seen_ = tok_miss_ = 0;
        since_ = 0;
        if (changed) ++swaps_;   // the engine gathers only when a row moved, and the log line numbers those gathers
        return changed;
    }

    // the frame's ids, in one flat list (card after card) - what a host test compares draft_index_ against
    const std::vector<int32_t>& flat() const { return frame_; }
    size_t offset(int c) const { return (size_t) foff_[(size_t) c]; }

  private:
    int put(int32_t* f, int k, int cap, int lo, int hi, int id) {
        if (id < lo || id >= hi || taken_[(size_t) id] == tepoch_) return k;
        taken_[(size_t) id] = tepoch_;
        f[k++] = (int32_t) id;
        return k > cap ? cap : k;
    }
    void reset_marks() {
        std::fill(pmark_.begin(), pmark_.end(), 0);
        pepoch_ = 1;
    }
    // the prompt's distinct ids by how often it says them; ties keep the order they first appeared in
    void prompt_order() {
        porder_ = pids_;
        std::stable_sort(porder_.begin(), porder_.end(),
                         [&](int a, int b) { return pcnt_[(size_t) a] > pcnt_[(size_t) b]; });
    }
    // which bands stand up: the scripts of the prompt (with its counts) and of the generated window, each against its
    // own threshold, and CJK punctuation riding along with han / kana
    void detect() {
        int hist[kNScript] = {};
        long long total = 0;
        for (int id : pids_) {
            const int n = pcnt_[(size_t) id];
            hist[(size_t) meta_.script[(size_t) id]] += n;
            total += n;
        }
        for (int id : win_) ++hist[(size_t) meta_.script[(size_t) id]], ++total;
        std::vector<uint8_t> now(kNScript, 0);
        if (total > 0)
            for (int s = 0; s < kNScript; ++s) {
                if (!is_bandable(s)) continue;
                const double thr = active_[(size_t) s] ? cfg_.off : cfg_.on;
                if ((double) hist[(size_t) s] / (double) total >= thr) now[(size_t) s] = 1;
            }
        if (now[(size_t) kHan] || now[(size_t) kKana]) now[(size_t) kCjkSymbol] = 1;
        active_.swap(now);
    }
    // how much of the watched set (the prompt's ids plus the generated window) the standing frame holds
    double cover_watch() const {
        long long n = 0, hit = 0;
        std::vector<char> once;
        if (meta_.vocab == 0) return 0.0;
        once.assign((size_t) meta_.vocab, 0);
        auto count = [&](int id) {
            if (id < 0 || id >= (int) meta_.vocab || once[(size_t) id]) return;
            once[(size_t) id] = 1;
            ++n;
            if (fmark_[(size_t) id] == fepoch_) ++hit;
        };
        for (int id : pids_) count(id);
        for (int id : win_) count(id);
        return n ? (double) hit / (double) n : 1.0;
    }

    Meta meta_;
    Cfg cfg_;
    bool on_ = false;
    int ncard_ = 0;
    std::vector<int> v0_, v1_, mcard_, foff_;
    std::vector<std::vector<std::vector<int32_t>>> by_script_;   // [card][script] ids, ascending
    std::vector<int32_t> seed_;                                   // the startup draft vocabulary, ascending
    std::vector<int32_t> frame_, next_, src_;
    std::vector<int> fmark_, taken_, pmark_, pcnt_;
    std::deque<int32_t> win_;
    std::vector<int> pids_, porder_;
    std::vector<uint8_t> active_, frame_active_;
    int fepoch_ = 1, tepoch_ = 1, pepoch_ = 1;
    long long tok_seen_ = 0, tok_miss_ = 0;
    int rounds_ = 0, since_ = 0;
    long long swaps_ = 0;
    double last_miss_ = -1.0, last_cover_ = -1.0;
};
}  // namespace dd
}  // namespace fnx
