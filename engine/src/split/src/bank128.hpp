//  One bank of exactly 128 MiB, the small index that says what is inside it, and how both are checked before a lease
//  is granted (docs/step1_unified_128m_bank_design.md 3.1) -- on the CPU alone, with no CUDA anywhere.
//
//  A bank is payload and nothing else: no header, no footer, no padding taken out of the bytes. That is what keeps
//  bank_of() / bank_start() (src/l2_fill_order.hpp:62-63) and every arena offset in src/l2_banks.cu a straight
//  multiply, and what makes the bank % granule == 0 test (l2_banks.cu:1140) hold without anyone restating it. Every
//  fact about the contents lives beside the file, in <asset>.bank128.idx -- a JSON document small enough to re-read
//  on a stat pass and strict enough to refuse a bank it cannot describe. The per-model ledger that mixes these banks
//  with the model's own GGUF (3.2) is src/tier_catalog.hpp; this header is only the byte contract and its verifier.
//
//  Two rules come from the same sentence in 3.1 -- never guess:
//
//    - a format_tag outside the dictionary is a refusal, not a default. A bank whose tag was invented by a newer
//      tool (a low-rank delta, one plane of a bitplane split) holds bytes whose meaning a reader would have to make
//      up, and a made-up meaning is read as weights: a wrong number rather than an error. The reserved names are
//      refused exactly the same way, so a tool that reserved a tag and a reader that predates it fail loudly.
//    - a row does not cross a bank. The row table records whole rows, because only the split tool knows the row
//      geometry (row_geometry(), src/expert_fill.hpp:88); a reader that had to stitch two banks together would be
//      doing arithmetic the tier's arithmetic already decided.
//
//  Everything here answers through the same shape: bool + a one-line `err` the caller can print. A false return
//  leaves the output object exactly as it was found, so a caller can keep the last good index.
#pragma once

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cerrno>
#include <cmath>
#include <string>
#include <vector>

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include "l2_bank_class.hpp"
#include "expert_fill.hpp"

namespace fnx {
namespace bank128 {

// The payload classes are the tier's own dictionary (src/l2_bank_class.hpp:41), not a second one: a bank's class byte
// has to mean the same thing here as it does in a pick's comparator, or one file says one tenant and the arena
// evicts another.
namespace bankcls = fnx::l2::bankcls;

// one bank, in bytes. The arena's granule arithmetic multiplies by this number, so a bank one byte short is not a
// smaller bank -- it is a different file, and the index that claims it is wrong too.
inline constexpr std::size_t BANK_BYTES = 134217728;
inline constexpr int VERSION = 1;
inline constexpr const char* IDX_MAGIC = "FNBX";
inline constexpr const char* BANK_SUFFIX = ".bank128";
inline constexpr const char* IDX_SUFFIX = ".idx";

// ------------------------------------------------------------------ the format_tag dictionary (3.1)
// Plain numbers again, so a tag can travel in a header byte the way a payload class does (l2_bank_class.hpp:41).
// TagUnknown is never written: it is what a name that is not in the dictionary resolves to, and a refusal.
enum : unsigned char {
    TagUnknown = 0,
    TagRaw,                 // opaque bytes: no structure claimed, nothing reassembled out of them
    TagGgufRow,             // expert rows sliced whole out of a GGUF tensor (3.1's GGUF_ROW)
    TagSafetensorsTensor,   // a safetensors tensor, or one named slice of it
    TagLowrankDelta,        // reserved slot: a low-rank delta that needs its base to mean anything
    TagActiveChanDelta,     // reserved slot: a delta over the active channels
    TagBitplaneSlice,       // reserved slot: one plane of a hierarchical bitplane split
    TagAudioFrame,          // an audio model's frame-shaped payload
    TagCount
};

inline const char* tag_name(unsigned char t) {
    switch (t) {
        case TagRaw: return "RAW";
        case TagGgufRow: return "GGUF_ROW";
        case TagSafetensorsTensor: return "SAFETENSORS_TENSOR";
        case TagLowrankDelta: return "LOWRANK_DELTA";
        case TagActiveChanDelta: return "ACTIVE_CHAN_DELTA";
        case TagBitplaneSlice: return "BITPLANE_SLICE";
        case TagAudioFrame: return "AUDIO_FRAME";
        default: return "";
    }
}

inline bool tag_known(unsigned char t) { return t > TagUnknown && t < TagCount; }

// Exact match only. Anything else, including a name that differs by case, answers TagUnknown -- and the caller
// refuses rather than picking the nearest tag it likes.
inline unsigned char tag_from_name(const std::string& s) {
    for (unsigned char t = TagUnknown + 1; t < TagCount; ++t)
        if (s == tag_name(t)) return t;
    return TagUnknown;
}

// The three tags whose bytes are only half a story: they need a base to be added to, so the index has to carry the
// delta record (4.2's reservation). A delta bank is never clean-droppable on its own -- without the base digest
// there is nothing to rebuild it against.
inline bool delta_tag(unsigned char t) {
    return t == TagLowrankDelta || t == TagActiveChanDelta || t == TagBitplaneSlice;
}

// 3.1's reserved names: RESERVED_80 and up are slots the dictionary has not taken yet. Shaped like one, but not a
// tag this build can read -- worth naming in the refusal, because "unknown tag" reads like a typo.
inline bool tag_reserved_name(const std::string& s) {
    if (s.size() <= 9 || s.compare(0, 9, "RESERVED_") != 0) return false;
    for (std::size_t i = 9; i < s.size(); ++i)
        if (s[i] < '0' || s[i] > '9') return false;
    return true;
}

// The family dictionary, the five names xmoe_rw's slot_abi.py:17-22 uses for the same purpose. Exact match, because
// a family decides how a reader interprets a row table and there is no safe "close enough".
inline bool family_known(const std::string& s) {
    return s == "qwen" || s == "gpt_oss" || s == "dense" || s == "sdxl_core" || s == "unknown";
}

// The two original file formats a bank can be cut out of (l4_policy.py:78-100 accepts no third).
inline bool file_format_known(const std::string& s) { return s == "gguf" || s == "safetensors"; }

// 3.3's two tiers. The word is a promise about seek cost, and src/tier_catalog.hpp is what enforces it.
inline bool tier_hint_known(const std::string& s) { return s == "nvme" || s == "hdd"; }

// ------------------------------------------------------------------ CRC-64 in the XZ form
// Reflected polynomial 0xC96C5795D7870F42, with the XZ form's all-ones init and all-ones final xor -- which is what
// makes crc64_xz("123456789") the published
// 0x995DC9BBDF1939FA, which the unit test checks before it trusts anything else in this header. The split tool and
// this reader must land on the same number: a bank that moved past an uncorrected bit fails here instead of showing
// up as a wrong pixel two hours later.
struct Crc64Table {
    unsigned long long t[256];
    Crc64Table() {
        for (unsigned i = 0; i < 256; ++i) {
            unsigned long long c = i;
            for (int k = 0; k < 8; ++k) c = (c & 1ull) ? (0xC96C5795D7870F42ull ^ (c >> 1)) : (c >> 1);
            t[i] = c;
        }
    }
};

inline const Crc64Table& crc64_table() {
    static const Crc64Table table;
    return table;
}

// Running, so a 128 MiB bank is verified by streaming and never by holding it: `seed` is what the previous call
// returned, and the first call passes 0. The two inversions are the XZ form's init and final xor, and together they
// are the identity on no bytes -- so folding a bank in pieces answers exactly what one pass over the whole bank does.
inline unsigned long long crc64_xz(const void* p, std::size_t n, unsigned long long seed = 0) {
    const unsigned char* b = (const unsigned char*) p;
    const Crc64Table& table = crc64_table();
    unsigned long long c = ~seed;
    for (std::size_t i = 0; i < n; ++i) c = table.t[(unsigned) ((c ^ (unsigned long long) b[i]) & 0xffull)] ^ (c >> 8);
    return ~c;
}

inline unsigned long long crc64_of(const std::string& s) { return crc64_xz(s.data(), s.size()); }

// ------------------------------------------------------------------ the strict JSON reader and writer
// Small enough to audit, and strict on purpose. A ledger that is half-tolerant is a ledger that reads: a key nobody
// asked for, a duplicate key, a float where a byte count belongs, or a stray byte after the document each becomes a
// refusal here, because every one of them is what a half-written file looks like -- and a half-written index that
// loads is a bank of weights nobody asked for.
class Json {
public:
    enum Type { Null = 0, Bool = 1, Int = 2, Str = 3, Arr = 4, Obj = 5 };

    Type type = Null;
    bool b = false;
    long long i = 0;
    std::string s;
    std::vector<Json> arr;
    std::vector<std::pair<std::string, Json>> obj;

    const Json* member(const std::string& key) const {
        if (type != Obj) return nullptr;
        for (std::size_t k = 0; k < obj.size(); ++k)
            if (obj[k].first == key) return &obj[k].second;
        return nullptr;
    }
};

// Only integers, and only the range a long long holds: an index records byte counts, mtimes and crcs, and a value
// that arrived as a double has already lost the exactness the crc depends on.
struct JsonRead {
    const char* p = nullptr;
    const char* end = nullptr;
    int depth = 0;
    std::string& err;

    JsonRead(const std::string& text, std::string& e) : p(text.data()), end(text.data() + text.size()), err(e) {}

    bool bad(const std::string& what) {
        if (err.empty()) err = what;
        return false;
    }
    bool more() const { return p < end; }
    char peek() const { return p < end ? *p : '\0'; }
    void space() {
        while (p < end && (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r')) ++p;
    }

    bool utf8_lead_of(unsigned long long cp, std::string& out) {
        if (cp < 0x80ull) { out.push_back((char) cp); return true; }
        if (cp < 0x800ull) {
            out.push_back((char) (0xC0ull | (cp >> 6)));
            out.push_back((char) (0x80ull | (cp & 0x3FULL)));
            return true;
        }
        if (cp < 0x10000ull) {
            out.push_back((char) (0xE0ull | (cp >> 12)));
            out.push_back((char) (0x80ull | ((cp >> 6) & 0x3FULL)));
            out.push_back((char) (0x80ull | (cp & 0x3FULL)));
            return true;
        }
        // The ledgers are written by a tool and read by this build, and an emoji in a model_id is a typo: past the
        // last code point there is no utf-8 to write, so say so instead of pushing four bytes that mean nothing.
        if (cp > 0x10FFFFull) return bad("a \\u escape names a code point past the last one");
        out.push_back((char) (0xF0ull | (cp >> 18)));
        out.push_back((char) (0x80ull | ((cp >> 12) & 0x3FULL)));
        out.push_back((char) (0x80ull | ((cp >> 6) & 0x3FULL)));
        out.push_back((char) (0x80ull | (cp & 0x3FULL)));
        return true;
    }

    bool hex4(unsigned long long& out) {
        if (end - p < 4) return bad("a \\u escape is cut short");
        unsigned long long v = 0;
        for (int k = 0; k < 4; ++k) {
            const char c = p[k];
            unsigned long long d = 0;
            if (c >= '0' && c <= '9') d = (unsigned long long) (c - '0');
            else if (c >= 'a' && c <= 'f') d = (unsigned long long) (c - 'a' + 10);
            else if (c >= 'A' && c <= 'F') d = (unsigned long long) (c - 'A' + 10);
            else return bad("a \\u escape holds a character that is not a hex digit");
            v = (v << 4) | d;
        }
        p += 4;
        out = v;
        return true;
    }

    bool str_body(std::string& out) {
        const char quote = peek();
        if (quote != '"') return bad("a string was expected");
        ++p;
        while (more()) {
            const char c = *p++;
            if (c == '"') return true;
            if ((unsigned char) c < 0x20) return bad("a control character sits raw inside a string");
            if (c != '\\') { out.push_back(c); continue; }
            if (!more()) return bad("a string ends inside an escape");
            const char e = *p++;
            switch (e) {
                case '"': out.push_back('"'); break;
                case '\\': out.push_back('\\'); break;
                case '/': out.push_back('/'); break;
                case 'b': out.push_back('\b'); break;
                case 'f': out.push_back('\f'); break;
                case 'n': out.push_back('\n'); break;
                case 'r': out.push_back('\r'); break;
                case 't': out.push_back('\t'); break;
                case 'u': {
                    unsigned long long cp = 0;
                    if (!hex4(cp)) return false;
                    if (cp >= 0xD800ull && cp <= 0xDBFFull) {
                        if (!(more() && *p == '\\' && end - p > 1 && p[1] == 'u'))
                            return bad("a high surrogate has no pair");
                        p += 2;
                        unsigned long long lo = 0;
                        if (!hex4(lo)) return false;
                        if (lo < 0xDC00ull || lo > 0xDFFFull)
                            return bad("a surrogate pair's second half is not a low surrogate");
                        cp = 0x10000ull + ((cp - 0xD800ull) << 10) + (lo - 0xDC00ull);
                    } else if (cp >= 0xDC00ull && cp <= 0xDFFFull) {
                        return bad("a low surrogate arrives without a high one");
                    }
                    if (!utf8_lead_of(cp, out)) return false;
                    break;
                }
                default: return bad("a string uses an escape that JSON does not define");
            }
        }
        return bad("a string never closes");
    }

    bool number(Json& v) {
        bool neg = false;
        if (peek() == '-') { neg = true; ++p; }
        if (!more() || *p < '0' || *p > '9') return bad("a number has no digits");
        if (*p == '0' && end - p > 1 && p[1] >= '0' && p[1] <= '9') return bad("a number may not start with a zero");
        unsigned long long acc = 0;
        bool overflow = false;
        while (more() && *p >= '0' && *p <= '9') {
            const unsigned long long d = (unsigned long long) (*p - '0');
            if (acc > (0xFFFFFFFFFFFFFFFFull - d) / 10ull) overflow = true;
            acc = acc * 10ull + d;
            ++p;
        }
        if (more() && (*p == '.' || *p == 'e' || *p == 'E')) return bad("a fractional number cannot hold a byte count");
        const unsigned long long limit = neg ? 9223372036854775808ull : 9223372036854775807ull;
        if (overflow || acc > limit) return bad("a number does not fit the integers this format stores");
        v.type = Json::Int;
        v.i = neg ? (long long) (-(long long) (acc - 1) - 1) : (long long) acc;
        return true;
    }

    bool value(Json& v) {
        if (++depth > 32) return bad("the document nests deeper than an index is allowed to");
        struct Dec {
            int& d;
            ~Dec() { --d; }
        } dec{depth};
        space();
        const char c = peek();
        if (c == '{') return object(v);
        if (c == '[') return array(v);
        if (c == '"') {
            v.type = Json::Str;
            return str_body(v.s);
        }
        if (c == '-' || (c >= '0' && c <= '9')) return number(v);
        if (end - p >= 4 && std::memcmp(p, "true", 4) == 0) { p += 4; v.type = Json::Bool; v.b = true; return true; }
        if (end - p >= 5 && std::memcmp(p, "false", 5) == 0) { p += 5; v.type = Json::Bool; v.b = false; return true; }
        if (end - p >= 4 && std::memcmp(p, "null", 4) == 0) { p += 4; v.type = Json::Null; return true; }
        return bad("the document holds a value this reader does not know");
    }

    bool array(Json& v) {
        if (peek() != '[') return bad("an array was expected");
        ++p;
        v.type = Json::Arr;
        space();
        if (peek() == ']') { ++p; return true; }
        for (;;) {
            Json one;
            if (!value(one)) return false;
            v.arr.push_back(std::move(one));
            space();
            if (peek() == ',') { ++p; continue; }
            if (peek() == ']') { ++p; return true; }
            return bad("an array is missing a comma or its closing bracket");
        }
    }

    bool object(Json& v) {
        if (peek() != '{') return bad("an object was expected");
        ++p;
        v.type = Json::Obj;
        space();
        if (peek() == '}') { ++p; return true; }
        for (;;) {
            space();
            std::string key;
            if (!str_body(key)) return false;
            space();
            if (peek() != ':') return bad("an object member is missing its colon");
            ++p;
            for (std::size_t k = 0; k < v.obj.size(); ++k)
                if (v.obj[k].first == key) return bad("an object names the same key twice: " + key);
            Json one;
            if (!value(one)) return false;
            v.obj.push_back(std::make_pair(key, std::move(one)));
            space();
            if (peek() == ',') { ++p; continue; }
            if (peek() == '}') { ++p; return true; }
            return bad("an object is missing a comma or its closing brace");
        }
    }
};

// Whole document, no trailing bytes: a stray character after the last brace is how a truncated write reads.
inline bool json_parse(const std::string& text, Json& out, std::string& err) {
    err.clear();
    JsonRead r(text, err);
    Json v;
    if (!r.value(v)) return false;
    r.space();
    if (r.more()) {
        err = "the document holds bytes after its outer value";
        return false;
    }
    out = std::move(v);
    return true;
}

// ------------------------------------------------------------------ reading one field at a time
// A document lies to a reader in three ways: a key that is not there, a key of the wrong shape, and a key nobody
// recognised. Each helper names the field it tripped on, and none of them coerces a value into a type it does not
// have -- a byte count that arrived as a string is a bug in whoever wrote the file, not something to forgive.
inline const Json* want(const Json& o, const char* key, const char* what, std::string& err) {
    const Json* v = o.member(key);
    if (!v) {
        err = std::string(what) + " names no " + key;
        return nullptr;
    }
    return v;
}

inline bool as_int(const Json& o, const char* key, long long& out, const char* what, std::string& err) {
    const Json* v = want(o, key, what, err);
    if (!v) return false;
    if (v->type != Json::Int) {
        err = std::string(what) + " holds " + key + " as something other than a whole number";
        return false;
    }
    out = v->i;
    return true;
}

// A count of bytes or an index: whole, and not negative. A negative byte count is not a small file.
inline bool as_count(const Json& o, const char* key, std::size_t& out, const char* what, std::string& err) {
    long long v = 0;
    if (!as_int(o, key, v, what, err)) return false;
    if (v < 0) {
        err = std::string(what) + " holds a negative " + key;
        return false;
    }
    out = (std::size_t) v;
    return true;
}

inline bool as_str(const Json& o, const char* key, std::string& out, const char* what, std::string& err) {
    const Json* v = want(o, key, what, err);
    if (!v) return false;
    if (v->type != Json::Str) {
        err = std::string(what) + " holds " + key + " as something other than a string";
        return false;
    }
    out = v->s;
    return true;
}

inline bool as_bool(const Json& o, const char* key, bool& out, const char* what, std::string& err) {
    const Json* v = want(o, key, what, err);
    if (!v) return false;
    if (v->type != Json::Bool) {
        err = std::string(what) + " holds " + key + " as something other than true or false";
        return false;
    }
    out = v->b;
    return true;
}

inline const Json* as_obj(const Json& o, const char* key, const char* what, std::string& err) {
    const Json* v = want(o, key, what, err);
    if (!v) return nullptr;
    if (v->type != Json::Obj) {
        err = std::string(what) + " holds " + key + " as something other than an object";
        return nullptr;
    }
    return v;
}

inline const Json* as_arr(const Json& o, const char* key, const char* what, std::string& err) {
    const Json* v = want(o, key, what, err);
    if (!v) return nullptr;
    if (v->type != Json::Arr) {
        err = std::string(what) + " holds " + key + " as something other than a list";
        return nullptr;
    }
    return v;
}

// The keys a document is allowed to name. A key from a newer writer is refused rather than skipped: silently
// ignoring one is how a bank whose meaning changed reads as the old meaning.
inline bool only_keys(const Json& o, const char* const* keys, std::size_t n, const char* what, std::string& err) {
    for (std::size_t k = 0; k < o.obj.size(); ++k) {
        bool known_key = false;
        for (std::size_t j = 0; j < n; ++j)
            if (o.obj[k].first == keys[j]) {
                known_key = true;
                break;
            }
        if (!known_key) {
            err = std::string(what) + " names " + o.obj[k].first + ", which this format does not define";
            return false;
        }
    }
    return true;
}

// Every name an index carries is printable ASCII, so the same file reads the same way on the next machine and a
// path can be compared byte for byte. This is also what keeps a local directory out of a ledger by accident.
inline bool plain_ascii(const std::string& s, const char* what, std::string& err) {
    for (std::size_t i = 0; i < s.size(); ++i) {
        const unsigned char c = (unsigned char) s[i];
        if (c < 0x20 || c >= 0x7F) {
            err = std::string(what) + " holds a character outside printable ASCII";
            return false;
        }
    }
    return true;
}

// A digest is written as lowercase hex, because it travels in logs as often as in files.
inline bool hex_digest(const std::string& s, std::size_t min_chars, const char* what, std::string& err) {
    if (s.size() < min_chars || (s.size() % 2) != 0) {
        err = std::string(what) + " is not a hex digest of at least " + std::to_string(min_chars) + " characters";
        return false;
    }
    for (std::size_t i = 0; i < s.size(); ++i) {
        const char c = s[i];
        if (!((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f'))) {
            err = std::string(what) + " holds a digest character that is not lowercase hex";
            return false;
        }
    }
    return true;
}

// ------------------------------------------------------------------ the ${NAME} mask
// ${NAME} stands in for a real path inside a ledger, exactly the mask l4_policy.py:52 uses, so nothing local is ever
// written down. The whole value is one knob -- a path with a knob pasted into it could hide a home directory in the
// part that was not masked. Unset or empty is a refusal that names the knob; guessing a path would read the wrong
// model and report it as the right one.
inline bool knob_shape(const std::string& s) {
    if (s.size() < 4 || s.compare(0, 2, "${") != 0 || s[s.size() - 1] != '}') return false;
    const char first = s[2];
    if (!((first >= 'A' && first <= 'Z') || (first >= 'a' && first <= 'z') || first == '_')) return false;
    for (std::size_t i = 3; i + 1 < s.size(); ++i) {
        const char c = s[i];
        if (!((c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') || c == '_')) return false;
    }
    return true;
}

inline bool resolve_knob(const std::string& s, std::string& out, std::string& err) {
    if (!knob_shape(s)) {
        err = "a ledger path must be exactly ${NAME}, not " + s;
        return false;
    }
    const std::string name = s.substr(2, s.size() - 3);
    const char* got = std::getenv(name.c_str());
    if (!got || !*got) {
        err = "path knob ${" + name +
              "} is not set: pass the directory in the environment rather than baking a path in";
        return false;
    }
    out = got;
    return true;
}

// ------------------------------------------------------------------ stat, and the rule for re-reading
struct Stamp {
    unsigned long long size = 0;
    long long mtime = 0;
};

inline bool stamp_of(const std::string& path, Stamp& out, std::string& err) {
    struct stat st;
    if (::stat(path.c_str(), &st) != 0) {
        err = "cannot stat " + path;
        return false;
    }
    if (!S_ISREG(st.st_mode)) {
        err = path + " is not a regular file";
        return false;
    }
    out.size = (unsigned long long) st.st_size;
    out.mtime = (long long) st.st_mtime;
    return true;
}

// ------------------------------------------------------------------ the writer's one escaping rule
// The same function writes the crc's bytes and the file's bytes, so quoting can never be the reason an index stops
// verifying. Quotes, backslashes and control characters are the only things JSON needs escaped, and every string
// reaching here has already been checked for printable ASCII.
inline std::string j_esc(const std::string& s) {
    std::string out = "\"";
    for (std::size_t i = 0; i < s.size(); ++i) {
        const char c = s[i];
        if (c == '"' || c == '\\') {
            out.push_back('\\');
            out.push_back(c);
        } else if ((unsigned char) c < 0x20) {
            char hex[8];
            std::snprintf(hex, sizeof(hex), "\\u%04x", (unsigned) (unsigned char) c);
            out += hex;
        } else {
            out.push_back(c);
        }
    }
    out.push_back('"');
    return out;
}

// A 64-bit check value as exactly sixteen lowercase hex characters. Decimal would read better in a shell, but a crc
// is a full 64 bits and this document format keeps whole numbers in a long long -- half of all check values would
// land above its range and be refused as "does not fit", for no reason anyone could act on. Hex is also what a log
// line already shows for a digest, so the same shape appears in both.
inline std::string j_hex(unsigned long long v) {
    char buf[24];
    std::snprintf(buf, sizeof(buf), "\"%016llx\"", v);
    return std::string(buf);
}

// A float that travels in an index travels as text, and Step 3b' gives a bitplane slice two of them (its scale and
// its plane's unit). An index is a document somebody cats and diffs, and its crc covers the *text* of the body --
// `Idx::body()` rebuilds that text from the parsed values and compares. So there is exactly one spelling that can
// survive a read-and-rewrite, and it is the shortest decimal that reads back as the same float32: `%.9g`. A file
// that spells the same number a different way would seal for its writer and not for its reader, which is the kind of
// breakage an operator finds at three in the morning, so `check()` refuses the non-canonical spelling by name.
inline std::string j_float(float v) {
    char buf[40];
    std::snprintf(buf, sizeof(buf), "%.9g", (double) v);
    return std::string(buf);
}

// ... and back. The whole text has to be the number (no trailing words), the number has to be a finite float32, and
// the text has to be the spelling j_float() would have written for it. `nan` and `inf` parse on most hosts, so
// finiteness is said out loud rather than left to the parser's mood.
inline bool float_of_canonical_text(const std::string& t, float& out, const char* what, std::string& err) {
    if (t.empty()) {
        err = std::string(what) + " is empty";
        return false;
    }
    if (!plain_ascii(t, what, err)) return false;
    const char* p = t.c_str();
    char* end = nullptr;
    errno = 0;
    const float v = std::strtof(p, &end);
    if (end == p || *end != '\0' || errno == ERANGE || !std::isfinite((double) v)) {
        err = std::string(what) + " reads " + t + ", which is not a finite number this build can hold";
        return false;
    }
    if (j_float(v) != t) {
        err = std::string(what) + " is written " + t + " where " + j_float(v) +
              " is the only spelling that reads back the same number: the crc below it cannot follow two spellings";
        return false;
    }
    out = v;
    return true;
}

// ... and back. Exactly sixteen characters, no `0x`, no capitals: a crc that is one digit short is a different
// number, and a reader that padded it would pass a file the writer never wrote.
inline bool u64_from_hex(const std::string& s, unsigned long long& out) {
    if (s.size() != 16) return false;
    unsigned long long v = 0;
    for (std::size_t i = 0; i < 16; ++i) {
        const char c = s[i];
        int d = 0;
        if (c >= '0' && c <= '9') d = c - '0';
        else if (c >= 'a' && c <= 'f') d = 10 + (c - 'a');
        else return false;
        v = (v << 4) | (unsigned long long) d;
    }
    out = v;
    return true;
}

// ------------------------------------------------------------------ what one bank records
// One whole row of a model, exactly as the row table describes it. A row never crosses a bank, so `off_in_bank` and
// `bytes` name every one of its bytes inside this file and a reader needs no second file to find them.
struct Row {
    long long row_id = -1;
    std::size_t off_in_bank = 0;
    std::size_t bytes = 0;
    std::string dtype;
    std::string quant;
    unsigned long long crc64 = 0;
};

// Where the bytes came from, in the shape l4_policy.py:188 uses for the same job (file / format / absolute payload
// range / dtype), plus the two figures that decide whether that answer is still true: the source's size and mtime.
struct Source {
    std::string file_format;   // "gguf" | "safetensors"
    std::string path_knob;     // exactly "${NAME}"
    unsigned long long payload_off = 0;
    unsigned long long payload_bytes = 0;
    std::string dtype;
    unsigned long long size = 0;
    long long mtime = 0;
};

// The reserved differential slots (design 4.2). Only meaningful with a delta tag, and then never empty: a delta
// without its base digest cannot be rebuilt, so it cannot be clean-dropped.
struct Delta {
    std::string kind;            // must equal the format_tag name
    std::string base_digest;     // lowercase hex, the identity of the base this delta adds to
    long long rank = 0;          // LOWRANK_DELTA: the factorisation's rank
    std::size_t chan_mask_off = 0;   // ACTIVE_CHAN_DELTA: where the channel mask sits in this bank
    long long plane_index = 0;   // BITPLANE_SLICE: which plane this is
    // Step 3b': the two decimals a plane needs to be worth anything at an output. `scale` is the weight-unit
    // quantum the integer split was cut at (the encoder rounds the difference by it before it names a plane), and
    // `unit` is what one set bit of *this* plane adds, in the same weight units. Both are optional: an index
    // written before Step 3b' has neither, and the reader's answer for such a bank is the 2b convention -- scale
    // 1, unit 2^plane -- byte for byte. What they are never allowed to be is half present, non-finite, or spelled
    // in a way the crc cannot follow (check() refuses each of those by name).
    std::string scale;
    std::string unit;
};

struct Idx {
    std::string magic = IDX_MAGIC;
    int version = VERSION;
    std::size_t bank_bytes = BANK_BYTES;
    unsigned char payload_class = (unsigned char) bankcls::Free;   // never Free at rest: see check()
    unsigned char tag = TagUnknown;
    std::string family;
    std::string model_id;
    long long bank_index = -1;
    std::vector<Row> rows;
    Source source;
    bool dirty = false;
    std::string tier_hint = "nvme";
    unsigned long long payload_crc64 = 0;
    Delta delta;
    unsigned long long idx_crc64 = 0;

    // The member list, in the order 3.1 fixes it, without braces and without idx_crc64. This string -- not the file's
    // bytes -- is what the crc covers, so reformatting an index is safe while rewording one value is not.
    void body(std::string& out) const {
        out += "\"magic\":" + j_esc(magic);
        out += ",\"version\":" + std::to_string(version);
        out += ",\"bank_bytes\":" + std::to_string(bank_bytes);
        out += ",\"payload_class\":" + j_esc(bankcls::name_of(payload_class));
        out += ",\"format_tag\":" + j_esc(tag_name(tag));
        out += ",\"family\":" + j_esc(family);
        out += ",\"model_id\":" + j_esc(model_id);
        out += ",\"bank_index\":" + std::to_string(bank_index);
        out += ",\"rows\":[";
        for (std::size_t k = 0; k < rows.size(); ++k) {
            const Row& r = rows[k];
            if (k) out += ",";
            out += "{\"row_id\":" + std::to_string(r.row_id);
            out += ",\"off_in_bank\":" + std::to_string(r.off_in_bank);
            out += ",\"bytes\":" + std::to_string(r.bytes);
            out += ",\"dtype\":" + j_esc(r.dtype);
            out += ",\"quant\":" + j_esc(r.quant);
            out += ",\"crc64\":" + j_hex(r.crc64) + "}";
        }
        out += "]";
        out += ",\"source\":{\"file_format\":" + j_esc(source.file_format);
        out += ",\"path_knob\":" + j_esc(source.path_knob);
        out += ",\"payload_off\":" + std::to_string(source.payload_off);
        out += ",\"payload_bytes\":" + std::to_string(source.payload_bytes);
        out += ",\"dtype\":" + j_esc(source.dtype);
        out += ",\"size\":" + std::to_string(source.size);
        out += ",\"mtime\":" + std::to_string(source.mtime) + "}";
        out += ",\"dirty\":";
        out += (dirty ? "true" : "false");
        out += ",\"tier_hint\":" + j_esc(tier_hint);
        out += ",\"payload_crc64\":" + j_hex(payload_crc64);
        // A record is written whenever one is carried, not only when the tag says so: silently dropping a record the
        // reader would refuse is how an index written by hand turns into a different bank on its way to disk.
        if (delta_tag(tag) || !delta.kind.empty() || !delta.base_digest.empty() || delta.rank != 0 ||
            delta.plane_index != 0 || delta.chan_mask_off != 0 || !delta.scale.empty() || !delta.unit.empty()) {
            out += ",\"delta\":{\"kind\":" + j_esc(delta.kind);
            out += ",\"base_digest\":" + j_esc(delta.base_digest);
            out += ",\"rank\":" + std::to_string(delta.rank);
            out += ",\"chan_mask_off\":" + std::to_string(delta.chan_mask_off);
            out += ",\"plane_index\":" + std::to_string(delta.plane_index);
            // Written last and only when carried, so every index written before Step 3b' keeps the exact bytes --
            // and therefore the exact idx_crc64 -- it was sealed with.
            if (!delta.scale.empty()) out += ",\"scale\":" + j_esc(delta.scale);
            if (!delta.unit.empty()) out += ",\"unit\":" + j_esc(delta.unit);
            out += "}";
        }
    }

    std::string crc_text() const {
        std::string out = "{";
        body(out);
        out += "}";
        return out;
    }

    std::string text_with(unsigned long long crc) const {
        std::string out = "{";
        body(out);
        out += ",\"idx_crc64\":" + j_hex(crc) + "}";
        return out;
    }

    std::string text() const { return text_with(idx_crc64); }

    unsigned long long seal_crc() const { return crc64_of(crc_text()); }

    // The rules that hold a bank and its description together. Every message names the field and what was wrong, so
    // one line from an operator or a CLI tells them which file to look at.
    bool check(std::string& err) const {
        err.clear();
        if (magic != IDX_MAGIC) {
            err = "an index's magic is not FNBX";
            return false;
        }
        if (version != VERSION) {
            err = "an index was written by format version " + std::to_string(version) + ", this build reads " +
                  std::to_string(VERSION);
            return false;
        }
        if (bank_bytes != BANK_BYTES) {
            err = "an index claims a bank of " + std::to_string(bank_bytes) + " bytes, the tier's banks are " +
                  std::to_string(BANK_BYTES);
            return false;
        }
        if (!tag_known(tag)) {
            err = "a bank's format_tag is not one this build can read";
            return false;
        }
        if (!bankcls::known(payload_class) || payload_class == bankcls::Free) {
            err = "a bank's payload_class is not a tenant the tier knows";
            return false;
        }
        if (!family_known(family)) {
            err = "a bank's family is not one of the five names the row tables are written against";
            return false;
        }
        if (model_id.empty() || !plain_ascii(model_id, "a bank's model_id", err)) return false;
        if (bank_index < 0) {
            err = "a bank's bank_index is negative: which bank of the asset is this one?";
            return false;
        }
        if (!tier_hint_known(tier_hint)) {
            err = "a bank's tier_hint is neither nvme nor hdd";
            return false;
        }
        if (rows.empty()) {
            err = "a bank with no rows in it is an empty file, not an asset";
            return false;
        }
        std::size_t at = 0;
        for (std::size_t k = 0; k < rows.size(); ++k) {
            const Row& r = rows[k];
            const std::string what = "row " + std::to_string(k) + " of bank " + std::to_string(bank_index);
            if (r.row_id < 0) {
                err = what + " has no row id";
                return false;
            }
            if (k && r.row_id <= rows[k - 1].row_id) {
                err = what + " repeats or goes back on the row id: the table is written in row order";
                return false;
            }
            if (r.bytes == 0) {
                err = what + " holds a row of no bytes";
                return false;
            }
            if (r.off_in_bank < at) {
                err = what + " starts before the row before it ends: one row may not sit on top of another";
                return false;
            }
            if (r.off_in_bank + r.bytes > BANK_BYTES) {
                err = what + " runs past the end of the bank: a row does not cross a bank boundary";
                return false;
            }
            if (tag != TagRaw && r.dtype.empty()) {
                err = what + " names no dtype, and only a RAW bank may leave that blank";
                return false;
            }
            if (!plain_ascii(r.dtype, (what + " dtype").c_str(), err)) return false;
            if (!r.quant.empty() && !plain_ascii(r.quant, (what + " quant").c_str(), err)) return false;
            at = r.off_in_bank + r.bytes;
        }
        if (!file_format_known(source.file_format)) {
            err = "a bank's source names a file format this build cannot cut rows out of";
            return false;
        }
        if (!knob_shape(source.path_knob)) {
            err = "a bank's source path is not written as ${NAME}: an absolute path in a ledger is a machine nobody "
                  "else can read";
            return false;
        }
        if (source.payload_bytes == 0 || source.size == 0) {
            err = "a bank's source names an empty byte range";
            return false;
        }
        if (source.payload_off + source.payload_bytes > source.size) {
            err = "a bank's source range runs past the end of the file it points at";
            return false;
        }
        if (source.mtime < 0) {
            err = "a bank's source names a negative mtime: record the real one, or the invalidation cannot work";
            return false;
        }
        if (!source.dtype.empty() && !plain_ascii(source.dtype, "a bank's source dtype", err)) return false;
        if (delta_tag(tag)) {
            if (delta.kind != tag_name(tag)) {
                err = "a delta bank names a delta kind that is not its own format_tag";
                return false;
            }
            if (!hex_digest(delta.base_digest, 16, "a delta's base_digest", err)) return false;
            if (tag == TagLowrankDelta && delta.rank <= 0) {
                err = "a LOWRANK_DELTA bank records no rank";
                return false;
            }
            if (tag == TagBitplaneSlice && delta.plane_index < 0) {
                err = "a BITPLANE_SLICE bank records no plane";
                return false;
            }
            if (tag == TagActiveChanDelta && delta.chan_mask_off >= BANK_BYTES) {
                err = "an ACTIVE_CHAN_DELTA bank's channel mask sits outside the bank";
                return false;
            }
            // Step 3b''s two decimals. They belong to a plane and to nothing else: a low-rank coefficient and a
            // masked float are already weights, so a scale beside them would be a number waiting to be multiplied
            // by accident. Both are optional together and never one without the other -- a scale with no unit is
            // the half of a unit that got lost, and it is refused rather than guessed at.
            const bool has_sc = !delta.scale.empty(), has_un = !delta.unit.empty();
            if (has_sc || has_un) {
                if (tag != TagBitplaneSlice) {
                    err = std::string("a ") + tag_name(tag) + " bank carries the scale of a bitplane slice, and " +
                          "only a plane is cut out of an integer";
                    return false;
                }
                if (has_sc != has_un) {
                    err = std::string("a BITPLANE_SLICE bank carries ") +
                          (has_sc ? "a scale with no unit" : "a unit with no scale") +
                          ": one of the two is half a number";
                    return false;
                }
                float sc = 0.f, un = 0.f;
                if (!float_of_canonical_text(delta.scale, sc, "a delta's scale", err)) return false;
                if (!float_of_canonical_text(delta.unit, un, "a delta's unit", err)) return false;
                if (!(sc > 0.f)) {
                    err = "a BITPLANE_SLICE bank's scale is " + delta.scale + ", and a split by zero or by a negative"
                          " quantum has no planes at all";
                    return false;
                }
                if (un == 0.f) {
                    err = "a BITPLANE_SLICE bank's unit is " + delta.unit + ": a plane whose set bit adds nothing is"
                          " a plane that was never cut";
                    return false;
                }
                // The two have to be the same number seen twice. A bank whose unit is not its scale times its plane
                // is a bank somebody hand-edited, and the fold adds the unit while the decoder adds the scale --
                // agreeing here is what stops those two from drifting.
                if (delta.plane_index >= 0 && delta.plane_index < 32) {
                    const float expect = sc * ((delta.plane_index == 31) ? -2147483648.0f
                                                                         : (float) (1u << (unsigned) delta.plane_index));
                    if (!(expect == un)) {
                        err = "a BITPLANE_SLICE bank's unit " + delta.unit + " is not its scale " + delta.scale +
                              " times plane " + std::to_string(delta.plane_index) + " (" + j_float(expect) + ")";
                        return false;
                    }
                }
            }
        } else if (!delta.kind.empty() || !delta.base_digest.empty() || delta.rank != 0 || delta.plane_index != 0 ||
                   delta.chan_mask_off != 0 || !delta.scale.empty() || !delta.unit.empty()) {
            err = "a bank that is not a delta still carries a delta record: it would be read as one";
            return false;
        }
        return true;
    }

    bool crc_ok() const { return idx_crc64 == seal_crc(); }
};

// ------------------------------------------------------------------ the two files, whole, and one rename
// An index is a document an operator may cat and diff, so it travels as text and is read whole. Small by contract:
// an index past a megabyte is a row table that stopped describing one bank, and holding it would cost more than the
// bank's own bytes are worth on a stat pass.
inline bool read_small(const std::string& path, std::string& out, std::string& err,
                       std::size_t cap = (std::size_t) 1 << 20) {
    out.clear();
    const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) {
        err = "cannot open " + path;
        return false;
    }
    struct stat st;
    if (::fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) || st.st_size < 0) {
        err = path + " is not a regular file";
        ::close(fd);
        return false;
    }
    const std::size_t n = (std::size_t) st.st_size;
    if (n > cap) {
        err = path + " is " + std::to_string(n) + " bytes and an index is read whole, which stops at " +
              std::to_string(cap);
        ::close(fd);
        return false;
    }
    /* A one-argument resize hands off to the two-argument one, whose member libstdc++ keeps out of every archive
       here; asking for it would drag in one more module, and with it an empty device image, at link time. */
    out.assign(n, '\0');
    std::size_t got = 0;
    while (got < n) {
        const ssize_t r = ::read(fd, &out[got], n - got);
        if (r < 0) {
            if (errno == EINTR) continue;
            err = "cannot read " + path;
            out.clear();
            ::close(fd);
            return false;
        }
        if (r == 0) break;
        got += (std::size_t) r;
    }
    ::close(fd);
    if (got != n) {
        err = path + " answered " + std::to_string(got) + " of the " + std::to_string(n) + " bytes it claims";
        out.clear();
        return false;
    }
    return true;
}

// A short write is normal and a signal can interrupt one, so "wrote some of it" is not a finished write.
inline bool write_all(int fd, const void* p, std::size_t n, const std::string& path, std::string& err) {
    const unsigned char* b = (const unsigned char*) p;
    std::size_t put = 0;
    while (put < n) {
        const ssize_t w = ::write(fd, b + put, n - put);
        if (w < 0) {
            if (errno == EINTR) continue;
            err = "cannot write " + path;
            return false;
        }
        put += (std::size_t) w;
    }
    return true;
}

// A ledger's file is replaced, never edited where it lies. A reader that looked halfway through saw the old file
// complete, and a crash leaves a `*.new` nobody reads instead of a half-written description of a bank.
inline bool write_atomic(const std::string& path, const std::string& text, std::string& err) {
    const std::string tmp = path + ".new";
    const int fd = ::open(tmp.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0644);
    if (fd < 0) {
        err = "cannot open " + tmp + " to write it";
        return false;
    }
    if (!write_all(fd, text.data(), text.size(), tmp, err)) {
        ::close(fd);
        ::unlink(tmp.c_str());
        return false;
    }
    if (::fsync(fd) != 0) {
        err = "cannot flush " + tmp;
        ::close(fd);
        ::unlink(tmp.c_str());
        return false;
    }
    ::close(fd);
    if (::rename(tmp.c_str(), path.c_str()) != 0) {
        err = "cannot move " + tmp + " onto " + path;
        ::unlink(tmp.c_str());
        return false;
    }
    return true;
}

// The index's name is the bank's name with `.idx` behind it, so nothing has to record where a description lives.
inline std::string idx_path(const std::string& bank_path) { return bank_path + IDX_SUFFIX; }

// ------------------------------------------------------------------ the source's stamp, and whether it moved
// header_catalog.py:419-427's rule, kept exactly: only a file whose size or mtime moved is read again. A catalog of
// hundreds of banks costs one stat each, and a bank nobody touched costs nothing.
inline bool source_stamp(const Source& src, Stamp& out, std::string& err) {
    std::string file;
    if (!resolve_knob(src.path_knob, file, err)) return false;
    return stamp_of(file, out, err);
}

inline bool source_unchanged(const Source& src, bool& same, std::string& err) {
    same = false;
    Stamp now;
    if (!source_stamp(src, now, err)) return false;
    same = (now.size == src.size && now.mtime == src.mtime);
    return true;
}

// ------------------------------------------------------------------ ${NAME}, and the files under a directory
// knob_shape is for a value that *is* one file -- a bank's source, where guessing a directory would read the wrong
// model. An asset ledger points at hundreds of banks under one directory, and one environment entry per bank is not
// a contract anybody keeps, so a ledger entry may also be `${NAME}` followed by ordinary relative segments. Still no
// absolute path, still no `..`, still no knob the operator has not set.
inline bool knob_ref_shape(const std::string& s) {
    const std::size_t close = s.find('}');
    if (close == std::string::npos) return false;
    if (!knob_shape(s.substr(0, close + 1))) return false;
    if (close + 1 == s.size()) return true;
    if (s[close + 1] != '/') return false;
    std::size_t i = close + 2;
    if (i >= s.size()) return false;
    while (true) {
        const std::size_t slash = s.find('/', i);
        const std::size_t last = (slash == std::string::npos) ? s.size() : slash;
        const std::size_t len = last - i;
        if (len == 0) return false;
        if (s.compare(i, len, "..") == 0) return false;
        for (std::size_t k = i; k < last; ++k) {
            const unsigned char c = (unsigned char) s[k];
            if (c <= 0x20 || c >= 0x7F) return false;
        }
        if (slash == std::string::npos) break;
        i = slash + 1;
    }
    return true;
}

inline bool resolve_ref(const std::string& s, std::string& out, std::string& err) {
    if (!knob_ref_shape(s)) {
        err = "a ledger path must be ${NAME} or ${NAME}/a/relative/path, not " + s;
        return false;
    }
    const std::size_t close = s.find('}');
    const std::string name = s.substr(2, close - 2);
    const char* got = std::getenv(name.c_str());
    if (!got || !*got) {
        err = "path knob ${" + name +
              "} is not set: pass the directory in the environment rather than baking a path in";
        return false;
    }
    out = std::string(got) + s.substr(close + 1);
    return true;
}

// ------------------------------------------------------------------ one index, out of text
// A check value arrives as the hex string j_hex wrote. Same rule in both directions, and the message says which
// field and what it held, because "bad crc" alone does not tell an operator which of a hundred files to look at.
inline bool as_crc(const Json& o, const char* key, unsigned long long& out, const char* what, std::string& err) {
    std::string s;
    if (!as_str(o, key, s, what, err)) return false;
    if (!u64_from_hex(s, out)) {
        err = std::string(what) + " holds " + key + " as \"" + s + "\", which is not sixteen lowercase hex characters";
        return false;
    }
    return true;
}

inline bool row_from_json(const Json& j, Row& out, std::string& err) {
    static const char* const kKeys[] = {"row_id", "off_in_bank", "bytes", "dtype", "quant", "crc64"};
    const char* what = "a bank's row";
    if (j.type != Json::Obj) {
        err = "a bank's row is not an object";
        return false;
    }
    if (!only_keys(j, kKeys, sizeof(kKeys) / sizeof(kKeys[0]), what, err)) return false;
    Row r;
    if (!as_int(j, "row_id", r.row_id, what, err)) return false;
    if (!as_count(j, "off_in_bank", r.off_in_bank, what, err)) return false;
    if (!as_count(j, "bytes", r.bytes, what, err)) return false;
    if (!as_str(j, "dtype", r.dtype, what, err)) return false;
    if (!as_str(j, "quant", r.quant, what, err)) return false;
    if (!as_crc(j, "crc64", r.crc64, what, err)) return false;
    out = r;
    return true;
}

inline bool source_from_json(const Json& j, Source& out, std::string& err) {
    static const char* const kKeys[] = {"file_format", "path_knob", "payload_off", "payload_bytes", "dtype", "size",
                                        "mtime"};
    const char* what = "a bank's source";
    if (j.type != Json::Obj) {
        err = "a bank's source is not an object";
        return false;
    }
    if (!only_keys(j, kKeys, sizeof(kKeys) / sizeof(kKeys[0]), what, err)) return false;
    Source s;
    if (!as_str(j, "file_format", s.file_format, what, err)) return false;
    if (!as_str(j, "path_knob", s.path_knob, what, err)) return false;
    long long off = 0, bytes = 0, size = 0;
    if (!as_int(j, "payload_off", off, what, err)) return false;
    if (!as_int(j, "payload_bytes", bytes, what, err)) return false;
    if (!as_str(j, "dtype", s.dtype, what, err)) return false;
    if (!as_int(j, "size", size, what, err)) return false;
    if (!as_int(j, "mtime", s.mtime, what, err)) return false;
    if (off < 0 || bytes < 0 || size < 0) {
        err = "a bank's source names a negative offset, byte count or size";
        return false;
    }
    s.payload_off = (unsigned long long) off;
    s.payload_bytes = (unsigned long long) bytes;
    s.size = (unsigned long long) size;
    out = s;
    return true;
}

inline bool delta_from_json(const Json& j, Delta& out, std::string& err) {
    static const char* const kKeys[] = {"kind", "base_digest", "rank", "chan_mask_off", "plane_index", "scale",
                                        "unit"};
    const char* what = "a bank's delta record";
    if (j.type != Json::Obj) {
        err = "a bank's delta record is not an object";
        return false;
    }
    if (!only_keys(j, kKeys, sizeof(kKeys) / sizeof(kKeys[0]), what, err)) return false;
    Delta d;
    if (!as_str(j, "kind", d.kind, what, err)) return false;
    if (!as_str(j, "base_digest", d.base_digest, what, err)) return false;
    if (!as_int(j, "rank", d.rank, what, err)) return false;
    if (!as_count(j, "chan_mask_off", d.chan_mask_off, what, err)) return false;
    if (!as_int(j, "plane_index", d.plane_index, what, err)) return false;
    // Absent is the answer Step 1 and Step 2 wrote, so absent is a default and not a refusal; the meaning of a
    // *present* one is what check() makes sure cannot be a half-truth.
    if (j.member("scale") && !as_str(j, "scale", d.scale, what, err)) return false;
    if (j.member("unit") && !as_str(j, "unit", d.unit, what, err)) return false;
    out = d;
    return true;
}

// Parse, then the rules, then the crc -- in that order, so a document that is merely malformed never costs a crc pass
// and the message an operator reads is the first thing actually wrong with the file.
inline bool parse_idx(const std::string& text, Idx& out, std::string& err) {
    static const char* const kKeys[] = {"magic", "version", "bank_bytes", "payload_class", "format_tag", "family",
                                        "model_id", "bank_index", "rows", "source", "dirty", "tier_hint",
                                        "payload_crc64", "delta", "idx_crc64"};
    const char* what = "a bank index";
    Json doc;
    if (!json_parse(text, doc, err)) return false;
    if (doc.type != Json::Obj) {
        err = "a bank index is not one object";
        return false;
    }
    if (!only_keys(doc, kKeys, sizeof(kKeys) / sizeof(kKeys[0]), what, err)) return false;
    Idx idx;
    long long version = 0;
    std::string cls, tag;
    if (!as_str(doc, "magic", idx.magic, what, err)) return false;
    if (!as_int(doc, "version", version, what, err)) return false;
    if (!as_count(doc, "bank_bytes", idx.bank_bytes, what, err)) return false;
    if (!as_str(doc, "payload_class", cls, what, err)) return false;
    if (!bankcls::kind_from_name(cls, idx.payload_class)) {
        err = "a bank index claims payload_class " + cls + ", which is not a tenant this tier hands out";
        return false;
    }
    if (!as_str(doc, "format_tag", tag, what, err)) return false;
    idx.tag = tag_from_name(tag);
    if (idx.tag == TagUnknown) {
        err = "a bank index claims format_tag " + tag + ", which this build cannot read" +
              (tag_reserved_name(tag) ? " -- it is a slot the dictionary has reserved but not taken yet" : "");
        return false;
    }
    if (!as_str(doc, "family", idx.family, what, err)) return false;
    if (!as_str(doc, "model_id", idx.model_id, what, err)) return false;
    if (!as_int(doc, "bank_index", idx.bank_index, what, err)) return false;
    const Json* rows = as_arr(doc, "rows", what, err);
    if (!rows) return false;
    for (std::size_t k = 0; k < rows->arr.size(); ++k) {
        Row r;
        if (!row_from_json(rows->arr[k], r, err)) return false;
        idx.rows.push_back(r);
    }
    const Json* src = as_obj(doc, "source", what, err);
    if (!src) return false;
    if (!source_from_json(*src, idx.source, err)) return false;
    if (!as_bool(doc, "dirty", idx.dirty, what, err)) return false;
    if (!as_str(doc, "tier_hint", idx.tier_hint, what, err)) return false;
    if (!as_crc(doc, "payload_crc64", idx.payload_crc64, what, err)) return false;
    if (const Json* d = doc.member("delta")) {
        if (!delta_from_json(*d, idx.delta, err)) return false;
    }
    if (!as_crc(doc, "idx_crc64", idx.idx_crc64, what, err)) return false;
    idx.version = (int) version;
    if (!idx.check(err)) return false;
    const unsigned long long seal = idx.seal_crc();
    if (seal != idx.idx_crc64) {
        err = "a bank index's crc reads " + j_hex(idx.idx_crc64) + " and its body is " + j_hex(seal) +
              ": the file was edited after it was written, or two writers touched it";
        return false;
    }
    out = std::move(idx);
    return true;
}

// A bank's description, from beside the file. `out` keeps whatever it held when any part of this fails.
inline bool load_idx(const std::string& path, Idx& out, std::string& err) {
    std::string text;
    if (!read_small(path, text, err)) return false;
    return parse_idx(text, out, err);
}

// Write one index. A caller that does not know the crc leaves idx_crc64 at zero and the seal is computed here; a
// caller that brought a crc which does not match its own body is refused rather than quietly re-sealed, because that
// is exactly what an edited file looks like.
inline bool write_idx(const std::string& path, const Idx& in, std::string& err) {
    if (!in.check(err)) {
        err = "refusing to write " + path + ": " + err;
        return false;
    }
    const unsigned long long seal = in.seal_crc();
    Idx copy = in;
    if (copy.idx_crc64 != 0 && copy.idx_crc64 != seal) {
        err = "refusing to write " + path + ": its recorded crc is " + j_hex(copy.idx_crc64) + " and its body is " +
              j_hex(seal) + " -- leave idx_crc64 at zero to have it sealed";
        return false;
    }
    copy.idx_crc64 = seal;
    return write_atomic(path, copy.text() + "\n", err);
}

// ------------------------------------------------------------------ reading a row back out of a bank
// The point of the row table is that a reader can answer one expert without touching the rest of the model: one
// pread at the recorded offset, the recorded length, and the row is in the caller's buffer. That is the contract the
// tier leans on -- a lease holds a bank for the few rows a pass needs, not for the asset -- and it is why a row may
// not cross a bank boundary (3.1): a row that had to be stitched from two files would need a second lease, and a
// second lease is a second thing that can be dropped underneath it.
//
// Nothing here maps the bank into memory. A mapped bank is resident whether the pass wants it or not, and on a host
// whose ceiling is the point (56 GiB with a 27.5 GiB embedding table in it) the whole reason a bank exists is that
// its bytes can be asked for and handed straight back.

// The row table is written in row order and holds each id once -- check() refuses a repeat and a step back -- so a
// binary search answers it and a reader needs no map of its own. Null for a row this bank does not hold, which is a
// refusal the caller can see, not a row of zeros.
inline const Row* row_at(const Idx& idx, long long row_id) {
    const std::vector<Row>& rs = idx.rows;
    std::size_t lo = 0, hi = rs.size();
    while (lo < hi) {
        const std::size_t mid = lo + (hi - lo) / 2;
        if (rs[mid].row_id == row_id) return &rs[mid];
        if (rs[mid].row_id < row_id) lo = mid + 1;
        else hi = mid;
    }
    return nullptr;
}

// One open bank, and the index that says what is inside it.
//
// Open is where the cheap proofs are made: the index's own check value (so a hand-edited row table is caught before
// its offsets are trusted), and the bank's size (so a truncated download is not read as a bank with a short tail).
// The per-row check value is proved on the way out, unless the caller turns that off -- see verify_rows().
//
// A Reader is a lease, not a value: it holds a descriptor, it cannot be copied, and it closes itself. A RowGeo that
// points at source() must therefore not outlive it.
class Reader {
public:
    Reader() = default;
    Reader(const Reader&) = delete;
    Reader& operator=(const Reader&) = delete;
    ~Reader() { close(); }

    // Open a bank for reading. A bank cut out of the model's own file is only as good as that file still being the
    // one it was cut from, and a caller that can be wrong about that -- a bank on a mount an operator rotates -- asks
    // for check_src, which refuses an open whose source has moved. A caller that leaves it off has decided the bank
    // is its own copy of the truth (a distilled asset nobody re-cuts), and pays nothing on open for that decision.
    bool open(const std::string& bank_path, std::string& err, bool check_src = false) {
        close();
        err.clear();
        const std::string ip = idx_path(bank_path);
        Idx made;
        if (!load_idx(ip, made, err)) return false;
        Stamp istamp;
        if (!stamp_of(ip, istamp, err)) return false;
        const int fd = ::open(bank_path.c_str(), O_RDONLY | O_CLOEXEC);
        if (fd < 0) {
            err = "cannot open " + bank_path + " to read rows out of it";
            return false;
        }
        struct stat bs;
        if (::fstat(fd, &bs) != 0 || !S_ISREG(bs.st_mode)) {
            err = bank_path + " is not a regular file";
            ::close(fd);
            return false;
        }
        if ((unsigned long long) bs.st_size != BANK_BYTES) {
            err = bank_path + " is " + std::to_string(bs.st_size) + " bytes, and a bank is " +
                  std::to_string(BANK_BYTES);
            ::close(fd);
            return false;
        }
        if (check_src) {
            bool same = false;
            if (!source_unchanged(made.source, same, err)) {
                ::close(fd);
                return false;
            }
            if (!same) {
                err = bank_path + " was cut from " + made.source.path_knob + ", which has moved since it was cut";
                ::close(fd);
                return false;
            }
        }
        path_ = bank_path;
        idx_ = std::move(made);
        idx_size_ = istamp.size;
        idx_mtime_ = istamp.mtime;
        stamp_source_ = check_src;
        fd_ = fd;
        return true;
    }

    void close() {
        if (fd_ >= 0) ::close(fd_);
        fd_ = -1;
        path_.clear();
        idx_ = Idx{};
        idx_size_ = 0;
        idx_mtime_ = 0;
        stamp_source_ = false;
    }

    bool is_open() const { return fd_ >= 0; }
    const std::string& path() const { return path_; }
    const Idx& index() const { return idx_; }

    // Step 5a: the descriptor this lease holds, for a caller that has to ask *which file* it is. A reload compares
    // dev/ino/size/mtime before it carries a lease into the next generation (src/l4_bank.hpp), and an fstat of a fd
    // already open answers that without opening the path a second time. The lease keeps ownership: this is a look,
    // not a share, and a Reader still closes itself.
    int fd() const { return fd_; }

    // The row's span in this bank, for a caller that wants to ask the drive for it before it needs it. nullptr for a
    // row the index does not answer.
    const Row* row_span(long long row_id) const { return row_at(idx_, row_id); }

    // Step 4e: ask the kernel for the pages a row lives on and come straight back. A row here is one contiguous span,
    // so a read-ahead issued a row or two ahead is what turns one thread's serial walk into the drive's own queue
    // depth -- run/20261223-200751 restored 254 MiB of bank rows cold at 160 MiB/s because every read-ahead in the
    // tier skipped exactly the rows a bank was going to answer. A read-ahead nobody answered costs a re-read and
    // never a wrong byte, which is what makes it safe to issue from a burst before the copy that wants it.
    bool warm_row(long long row_id) const {
        const Row* r = row_at(idx_, row_id);
        if (!r || fd_ < 0) return false;
        return ::posix_fadvise(fd_, (off_t) r->off_in_bank, (off_t) r->bytes, POSIX_FADV_WILLNEED) == 0;
    }

    // The same span handed back once it has been used. A bank row is read once and then lives on the card, so the
    // pages behind it buy the tier nothing while the kernel evicts the engine's own tables to make room for them --
    // the argument src/zero_boot.hpp:424-445 makes for the model's own mapping, applied to the bytes this header
    // reads. Only ever clean pages of a read-only file, so handing one back costs a re-read at worst.
    bool cool_row(long long row_id) const {
        const Row* r = row_at(idx_, row_id);
        if (!r || fd_ < 0) return false;
        return ::posix_fadvise(fd_, (off_t) r->off_in_bank, (off_t) r->bytes, POSIX_FADV_DONTNEED) == 0;
    }

    // Step 4f: the same two asks over a span instead of over a row. A bank packs its rows back to back (the cut
    // writes one payload in row order), so a run of consecutive rows is one contiguous range of one file and one
    // fadvise, not one per row. That is not a micro-optimisation: run/20261223-210851's prefill prewarm spent 646 ms
    // of fadvise over 512 rows -- 1.26 ms a row, the whole of its +4.5 s -- and the desk bench
    // (logs/tmp/s4j_io_bench.txt) shows the read gain a per-row advise bought was about the same size as what it
    // cost, so the only way the read-ahead pays is to stop being asked once per row. A caller names the range; this
    // header keeps deciding which bytes a row actually is.
    bool warm_span(off_t off, std::size_t n) const {
        if (fd_ < 0 || n == 0) return false;
        return ::posix_fadvise(fd_, off, (off_t) n, POSIX_FADV_WILLNEED) == 0;
    }

    // The span handed back. Same rule as cool_row(): clean pages of a read-only file, so the worst a hand-back can
    // cost is a re-read, and a range that ends on a row boundary hands back exactly the bytes this run read.
    bool cool_span(off_t off, std::size_t n) const {
        if (fd_ < 0 || n == 0) return false;
        return ::posix_fadvise(fd_, off, (off_t) n, POSIX_FADV_DONTNEED) == 0;
    }

    // Should every row read out of this bank be checked against the value the index recorded for it? On by default,
    // and off is a decision the caller states: a caller that has just built the bank, or that wraps the read in an
    // outer check of its own, does not want a second pass over the bytes. A mismatch refuses the row and says which
    // row and both values, and the bytes stay in the caller's buffer -- the audit pass is what the tier needs to
    // trust a bank, and the bytes are what the model needs to run, and one printed line says both.
    void verify_rows(bool on) { crc_ = on; }

    // One row, in one pread (and the short reads a busy drive answers with, chased). `cap` is what dst holds: a row
    // that does not fit is a refusal rather than a truncation, because every caller's buffer is sized from the row
    // length it has already agreed with the index. `got` is the bytes read, and it is zero on every refusal that
    // could not complete.
    bool read_row(long long row_id, char* dst, std::size_t cap, std::size_t& got, std::string& err) const {
        // 4.2's reservation, kept honestly. A delta bank opens -- its header, its row table and its delta record are
        // all readable and checkable today, which is what lets a graduation write one now and a decoder arrive later
        // without either side inventing a format. What this build cannot do is hand back a delta's bytes as if they
        // were the row itself: that would seat wrong weights under a running graph. So the row is refused here, in
        // one place, before a byte is pread, and fill_row()'s BANK128 branch (src/expert_fill.hpp) refuses with it.
        if (delta_tag(idx_.tag)) {
            err = path_ + " holds " + std::string(tag_name(idx_.tag)) +
                  " bytes, which add onto a base: this build reads whole rows, and Step 2 decodes the deltas";
            return false;
        }
        return read_row_raw(row_id, dst, cap, got, err);
    }

    // The same read, without the whole-rows rule. Step 2's decoder (src/delta_decode.hpp) is the caller this was
    // reserved for: it knows a delta row is not a row of the model, and it wants exactly those bytes so it can add
    // them onto a base it read itself. Everything else is the same reader -- the same row table, the same one pread
    // per row, and the same per-row check value, which is what lets a decoder trust a basis vector it is about to
    // multiply into weights. read_row() above stays the only door a model walks through.
    bool read_row_raw(long long row_id, char* dst, std::size_t cap, std::size_t& got, std::string& err) const {
        got = 0;
        err.clear();
        if (!is_open()) {
            err = path_.empty() ? "no bank is open to read a row out of" : path_ + " is closed";
            return false;
        }
        if (!dst || !cap) {
            err = "a row of " + path_ + " was asked for with no room to put it";
            return false;
        }
        const Row* r = row_at(idx_, row_id);
        if (!r) {
            err = idx_path(path_) + " holds no row " + std::to_string(row_id);
            return false;
        }
        if (r->bytes > cap) {
            err = "row " + std::to_string(row_id) + " of " + path_ + " is " + std::to_string(r->bytes) +
                  " bytes and the buffer holds " + std::to_string(cap);
            return false;
        }
        std::size_t at = 0;
        while (at < r->bytes) {
            const ssize_t n = ::pread(fd_, dst + at, r->bytes - at, (off_t) (r->off_in_bank + at));
            if (n < 0) {
                if (errno == EINTR) continue;
                err = "cannot read " + path_ + " at byte " + std::to_string(r->off_in_bank + at);
                return false;
            }
            if (n == 0) {
                err = path_ + " ran out at byte " + std::to_string(r->off_in_bank + at);
                return false;
            }
            at += (std::size_t) n;
        }
        got = at;
        if (crc_) {
            const unsigned long long seen = crc64_xz(dst, at);
            if (seen != r->crc64) {
                err = path_ + " reads row " + std::to_string(row_id) + " as " + j_hex(seen) +
                      " and its index recorded " + j_hex(r->crc64);
                return false;
            }
        }
        return true;
    }

    // The same row into a buffer the reader sizes. dst is left alone unless the row came back whole and checked.
    bool read_row(long long row_id, std::vector<unsigned char>& dst, std::string& err) const {
        const Row* r = row_at(idx_, row_id);
        if (!r) {
            err = is_open() ? idx_path(path_) + " holds no row " + std::to_string(row_id)
                            : "no bank is open to read a row out of";
            return false;
        }
        std::vector<unsigned char> hold(r->bytes);
        std::size_t got = 0;
        if (!read_row(row_id, (char*) hold.data(), r->bytes, got, err)) return false;
        dst.swap(hold);
        return true;
    }

    // A delta's rows, and its meta row, into a buffer the reader sizes -- the raw door again, sized from the row
    // table rather than from what the caller thinks a row of the model is.
    bool read_row_raw(long long row_id, std::vector<unsigned char>& dst, std::string& err) const {
        const Row* r = row_at(idx_, row_id);
        if (!r) {
            err = is_open() ? idx_path(path_) + " holds no row " + std::to_string(row_id)
                            : "no bank is open to read a row out of";
            return false;
        }
        std::vector<unsigned char> hold(r->bytes);
        std::size_t got = 0;
        if (!read_row_raw(row_id, (char*) hold.data(), r->bytes, got, err)) return false;
        dst.swap(hold);
        return true;
    }

    // Is the open bank still the bank this lease was granted for? Three things can move under a lease: the bank file
    // (its size), the index's text, and -- only for a reader armed for it -- the source the bank was cut from. The
    // bank's size and the index's stamp are two stats; the index's text is read again only when its stamp moved, and
    // then the three figures that say what is inside (bank_index, model_id and the payload check value) decide
    // whether the lease continues. A re-cut of the same bank under the same name continues; a bank that turned into
    // somebody else's asset is a new lease, and the caller has to decide what to do with the rows it already read.
    bool fresh(bool& same, std::string& err) {
        same = false;
        err.clear();
        if (!is_open()) {
            err = "no bank is open to ask whether it is still the same one";
            return false;
        }
        struct stat bs;
        if (::fstat(fd_, &bs) != 0 || (unsigned long long) bs.st_size != BANK_BYTES) {
            err = path_ + " is no longer one bank of " + std::to_string(BANK_BYTES) + " bytes";
            return false;
        }
        const std::string ip = idx_path(path_);
        if (stamp_source_) {
            bool same_src = false;
            if (!source_unchanged(idx_.source, same_src, err)) return false;
            if (!same_src) {
                err = path_ + " was cut from " + idx_.source.path_knob + ", which has moved since it was cut";
                return false;
            }
        }
        Stamp now;
        if (!stamp_of(ip, now, err)) return false;
        if (now.size == idx_size_ && now.mtime == idx_mtime_) {
            same = true;
            return true;
        }
        Idx again;
        if (!load_idx(ip, again, err)) return false;
        if (again.bank_index != idx_.bank_index || again.model_id != idx_.model_id ||
            again.payload_crc64 != idx_.payload_crc64) {
            err = ip + " now describes bank " + std::to_string(again.bank_index) + " of " + again.model_id +
                  ", and this lease was granted for bank " + std::to_string(idx_.bank_index) + " of " +
                  idx_.model_id;
            return false;
        }
        idx_ = std::move(again);
        idx_size_ = now.size;
        idx_mtime_ = now.mtime;
        same = true;
        return true;
    }

    // The bank as a source of rows for fill_row(): put this in RowGeo::bank and an expert of this bank answers
    // wherever a mapping of the model's own file used to, with the row's length the only arithmetic left.
    const expert_fill::Bank* source() const { return &src_; }

private:
    static bool look_at(const void* handle, long long row_id, expert_fill::BankRow& out) {
        const Reader* self = (const Reader*) handle;
        if (!self) return false;
        const Row* r = row_at(self->idx_, row_id);
        if (!r) return false;
        out.row_id = r->row_id;
        out.bytes = r->bytes;
        out.dtype = r->dtype.empty() ? nullptr : r->dtype.c_str();
        out.quant = r->quant.empty() ? nullptr : r->quant.c_str();
        out.crc64 = r->crc64;
        return true;
    }

    static bool pread_one(const void* handle, long long row_id, char* dst, const expert_fill::BankRow& row) {
        const Reader* self = (const Reader*) handle;
        if (!self) return false;
        std::size_t got = 0;
        std::string err;
        if (!self->read_row(row_id, dst, row.bytes, got, err)) return false;
        return got == row.bytes;
    }

    int fd_ = -1;
    std::string path_;
    Idx idx_;
    unsigned long long idx_size_ = 0;
    long long idx_mtime_ = 0;
    bool stamp_source_ = false;
    bool crc_ = true;
    expert_fill::Bank src_ = {this, look_at, pread_one};
};

// One row of one bank, with no lease kept: open, read, close. A pass that wants a layer's rows keeps a Reader and its
// descriptor; this is for the caller that needs one row once, and wants the format's checks without ceremony.
inline bool read_bank_row(const std::string& bank_path, long long row_id, std::vector<unsigned char>& dst,
                          std::string& err) {
    Reader rd;
    if (!rd.open(bank_path, err)) return false;
    return rd.read_row(row_id, dst, err);
}

// ------------------------------------------------------------------ cutting a bank out of a source
// One row of a build. `p` is the row's offset inside the source's payload range and `n` its byte count, so the
// builder reads exactly the bytes that row is and nothing else; where they land inside the bank is the builder's to
// assign (rows laid end to end from zero, padding at the tail) and what it writes down is that position, which is
// how a reader finds the row without redoing the split's arithmetic.
struct Slice {
    long long row_id = -1;
    std::size_t p = 0;
    std::size_t n = 0;
    std::string dtype;
    std::string quant;
};

// Rows the builder cannot reach by one pread each. See BuildIn::gather: the gather is what a GGUF cut answers
// through, and it is deliberately two function pointers and a handle so bank128 stays free of the row geometry.
struct Gather {
    const void* handle = nullptr;
    bool (*read)(const void* handle, long long row_id, char* dst, std::size_t n) = nullptr;
};

struct BuildIn {
    std::string family;
    std::string model_id;
    long long bank_index = -1;
    unsigned char tag = TagRaw;
    unsigned char payload_class = 0;
    std::string tier_hint = "nvme";
    bool dirty = false;
    Source source;   // file_format / path_knob / payload range: size and mtime come from the file itself
    Delta delta;
    std::vector<Slice> slices;
    std::size_t pad_bytes = 0;   // the tail fill that lands the file on exactly 128 MiB
    // A row that is not one range of its source. A GGUF expert row is three spans -- one slice of gate, the same
    // slice of up, and a block slice of every output row of down -- so no single (offset, length) pair names its
    // bytes, and a tool that cuts banks out of a GGUF has to gather them the way the loader would. Setting both
    // fields makes build_bank() ask the gather for each row instead of pread'ing the source, and the source record
    // stays exactly what it was: invalidation is measured against the original file, not against whatever staging
    // the tool happened to use. read() answers one whole row -- exactly n bytes into dst, or false -- and Slice::p
    // still names where the row's first span sits, so the payload range keeps its meaning.
    Gather gather;
};

// The audit pass, defined below: the build reads the bank back before anybody is told the file exists.
inline bool verify_bank(const std::string& path, const Idx& idx, std::string& err,
                        unsigned long long* payload_crc_out = nullptr);

// A bank, its index, and then the index's own read-back -- all before the caller is told the file exists. The builder
// is the one place a source's size and mtime get written down: a ledger entry that recorded them by hand would be a
// figure nobody checked, and the invalidation rule depends on them being the truth at split time.
inline bool build_bank(const std::string& path, const BuildIn& in, std::string& err, Idx* idx_out = nullptr) {
    static const std::size_t kBuf = 1u << 16;
    // A gather is a handle plus a reader, or it is nothing: a build that set one and not the other would read its
    // rows from the file while the row table says otherwise.
    if ((in.gather.handle == nullptr) != (in.gather.read == nullptr)) {
        err = "refusing to build " + path + ": a gather is a handle and a reader together";
        return false;
    }
    const bool gathered = (in.gather.handle != nullptr);
    Idx idx;
    idx.family = in.family;
    idx.model_id = in.model_id;
    idx.bank_index = in.bank_index;
    idx.tag = in.tag;
    idx.payload_class = in.payload_class;
    idx.tier_hint = in.tier_hint;
    idx.dirty = in.dirty;
    idx.source = in.source;
    idx.delta = in.delta;
    std::size_t payload = 0;
    long long at_id = -1;
    for (std::size_t k = 0; k < in.slices.size(); ++k) {
        const Slice& s = in.slices[k];
        if (s.n == 0) {
            err = "refusing to build " + path + ": slice " + std::to_string(k) + " carries a row of no bytes";
            return false;
        }
        if (s.row_id <= at_id) {
            err = "refusing to build " + path + ": slice " + std::to_string(k) +
                  " is not ahead of the one before it in row id -- the rows are cut in row order";
            return false;
        }
        at_id = s.row_id;
        // The payload range bounds a straight cut: the bytes are a range of the file, so they have to sit inside it.
        // A gathered row is not one range -- it is three spans, and expert_fill's row geometry range-checks every one
        // of them when the row is answered -- so what is checkable here is only that the row has a chance to fit.
        if (gathered ? (s.n > in.source.payload_bytes)
                     : (s.p > in.source.payload_bytes || s.n > in.source.payload_bytes - s.p)) {
            err = "refusing to build " + path + ": row " + std::to_string(s.row_id) +
                  " reaches outside the source's payload range";
            return false;
        }
        Row r;
        r.row_id = s.row_id;
        r.off_in_bank = payload;
        r.bytes = s.n;
        r.dtype = s.dtype;
        r.quant = s.quant;
        idx.rows.push_back(r);
        payload += s.n;
    }
    if (payload + in.pad_bytes != BANK_BYTES) {
        err = "refusing to build " + path + ": " + std::to_string(payload) + " bytes of rows plus " +
              std::to_string(in.pad_bytes) + " of tail padding is not a bank of " + std::to_string(BANK_BYTES);
        return false;
    }

    std::string src_file;
    if (!resolve_knob(in.source.path_knob, src_file, err)) return false;
    Stamp stamp;
    if (!stamp_of(src_file, stamp, err)) return false;
    if (in.source.payload_off > stamp.size || in.source.payload_bytes > stamp.size - in.source.payload_off) {
        err = "refusing to build " + path + ": the source range ends at byte " +
              std::to_string(in.source.payload_off + in.source.payload_bytes) + " of a " + std::to_string(stamp.size) +
              " byte file";
        return false;
    }
    idx.source.size = stamp.size;
    idx.source.mtime = stamp.mtime;

    // Header, row table and the source's real size are known now: this is where a bank is held to the same rules a
    // reader will hold it to, and a refusal here still means no bank and no index were left behind.
    std::string why;
    if (!idx.check(why)) {
        err = "refusing to build " + path + ": " + why;
        return false;
    }

    struct Files {
        int sfd = -1;
        int dfd = -1;
        std::string tmp;
        ~Files() {
            if (sfd >= 0) ::close(sfd);
            if (dfd >= 0) ::close(dfd);
        }
        void drop_tmp() {
            if (!tmp.empty()) {
                ::unlink(tmp.c_str());
                tmp.clear();
            }
        }
    } f;
    // A gathered build never opens the original: its size and mtime were taken above, and its bytes come through the
    // gather. The stamp is what invalidation is measured against, so it is still the original file's.
    if (!gathered) {
        f.sfd = ::open(src_file.c_str(), O_RDONLY | O_CLOEXEC);
        if (f.sfd < 0) {
            err = "cannot open the source " + src_file + " to cut a bank out of it";
            return false;
        }
    }
    f.tmp = path + ".new";
    f.dfd = ::open(f.tmp.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0644);
    if (f.dfd < 0) {
        err = "cannot open " + f.tmp + " to write a bank into it";
        return false;
    }

    std::vector<unsigned char> buf(kBuf);
    unsigned long long bank_crc = 0;
    std::size_t off = 0;
    for (std::size_t k = 0; k < in.slices.size(); ++k) {
        const Slice& s = in.slices[k];
        // The gather answers a whole row, and the bytes it answers with are the bytes the loader would have packed.
        // The row is checked and folded here exactly as the pread path folds a range of the file, so a bank cut from
        // three spans and a bank cut from one carry the same two check values.
        if (gathered) {
            std::vector<unsigned char> hold(s.n);
            if (!in.gather.read(in.gather.handle, s.row_id, reinterpret_cast<char*>(hold.data()), s.n)) {
                err = "refusing to build " + path + ": row " + std::to_string(s.row_id) +
                      " was asked of a gather that could not answer the whole row";
                f.drop_tmp();
                return false;
            }
            const unsigned long long g_crc = crc64_xz(hold.data(), s.n);
            bank_crc = crc64_xz(hold.data(), s.n, bank_crc);
            if (!write_all(f.dfd, hold.data(), s.n, f.tmp, err)) {
                f.drop_tmp();
                return false;
            }
            idx.rows[k].crc64 = g_crc;
            off += s.n;
            continue;
        }
        const unsigned long long from = in.source.payload_off + s.p;
        unsigned long long row_crc = 0;
        std::size_t done = 0;
        while (done < s.n) {
            const std::size_t want = (s.n - done < kBuf) ? (s.n - done) : kBuf;
            ssize_t got = -1;
            while (got < 0) {
                const ssize_t r2 = ::pread(f.sfd, buf.data(), want, (off_t) (from + done));
                if (r2 < 0) {
                    if (errno == EINTR) continue;
                    err = "cannot read the source " + src_file + " at byte " + std::to_string(from + done);
                    f.drop_tmp();
                    return false;
                }
                got = r2;
            }
            if (got == 0) {
                err = "the source " + src_file + " ran out at byte " + std::to_string(from + done);
                f.drop_tmp();
                return false;
            }
            row_crc = crc64_xz(buf.data(), (std::size_t) got, row_crc);
            bank_crc = crc64_xz(buf.data(), (std::size_t) got, bank_crc);
            if (!write_all(f.dfd, buf.data(), (std::size_t) got, f.tmp, err)) {
                f.drop_tmp();
                return false;
            }
            done += (std::size_t) got;
        }
        idx.rows[k].crc64 = row_crc;
        off += s.n;
    }
    if (in.pad_bytes) {
        std::memset(buf.data(), 0, kBuf);
        std::size_t done = 0;
        while (done < in.pad_bytes) {
            const std::size_t want = (in.pad_bytes - done < kBuf) ? (in.pad_bytes - done) : kBuf;
            bank_crc = crc64_xz(buf.data(), want, bank_crc);
            if (!write_all(f.dfd, buf.data(), want, f.tmp, err)) {
                f.drop_tmp();
                return false;
            }
            done += want;
        }
    }
    ::close(f.sfd);
    f.sfd = -1;
    if (::fsync(f.dfd) != 0) {
        err = "cannot flush " + f.tmp;
        f.drop_tmp();
        return false;
    }
    ::close(f.dfd);
    f.dfd = -1;

    idx.payload_crc64 = bank_crc;
    idx.idx_crc64 = 0;
    if (!write_idx(idx_path(path), idx, err)) {
        f.drop_tmp();
        return false;
    }
    if (::rename(f.tmp.c_str(), path.c_str()) != 0) {
        err = "cannot move " + f.tmp + " onto " + path;
        f.drop_tmp();
        return false;
    }
    f.tmp.clear();

    Idx sealed = idx;
    sealed.idx_crc64 = sealed.seal_crc();
    if (!verify_bank(path, sealed, err)) return false;
    if (idx_out) *idx_out = std::move(sealed);
    return true;
}

// ------------------------------------------------------------------ the audit pass
// One read of the file, in one mebibyte pieces, answering "is every byte this index describes still the byte it
// was". The rows are recorded in offset order and never overlap (check() holds both), so one cursor folds the
// running bank crc and each row's own crc out of the same buffer and a bank is never held in memory whole. Rows are
// checked before the bank: the row is the thing that names itself, and "the whole file moved" is the weaker answer.
inline bool verify_bank(const std::string& path, const Idx& idx, std::string& err,
                        unsigned long long* payload_crc_out) {
    if (!idx.check(err)) return false;
    const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) {
        err = "cannot open " + path + " to verify it";
        return false;
    }
    struct stat st;
    if (::fstat(fd, &st) != 0 || !S_ISREG(st.st_mode)) {
        err = path + " is not a regular file";
        ::close(fd);
        return false;
    }
    if ((unsigned long long) st.st_size != BANK_BYTES) {
        err = path + " is " + std::to_string(st.st_size) + " bytes, and a bank is " + std::to_string(BANK_BYTES);
        ::close(fd);
        return false;
    }
    const std::size_t kBuf = 1u << 20;
    std::vector<unsigned char> chunk(kBuf);
    std::vector<unsigned long long> seen(idx.rows.size(), 0);
    unsigned long long bank_crc = 0;
    std::size_t pos = 0, next = 0;
    while (pos < BANK_BYTES) {
        const std::size_t want = (BANK_BYTES - pos < kBuf) ? (BANK_BYTES - pos) : kBuf;
        std::size_t got = 0;
        while (got < want) {
            const ssize_t r = ::read(fd, chunk.data() + got, want - got);
            if (r < 0) {
                if (errno == EINTR) continue;
                err = "cannot read " + path + " at byte " + std::to_string(pos + got);
                ::close(fd);
                return false;
            }
            if (r == 0) break;
            got += (std::size_t) r;
        }
        if (got != want) {
            err = path + " ran out at byte " + std::to_string(pos + got);
            ::close(fd);
            return false;
        }
        bank_crc = crc64_xz(chunk.data(), got, bank_crc);
        const std::size_t stop = pos + got;
        while (next < idx.rows.size() && idx.rows[next].off_in_bank < stop) {
            const Row& r = idx.rows[next];
            const std::size_t lo = (r.off_in_bank > pos) ? r.off_in_bank : pos;
            const std::size_t hi = (r.off_in_bank + r.bytes < stop) ? (r.off_in_bank + r.bytes) : stop;
            if (hi > lo) seen[next] = crc64_xz(chunk.data() + (lo - pos), hi - lo, seen[next]);
            if (r.off_in_bank + r.bytes <= stop) ++next;
            else break;
        }
        pos += got;
    }
    ::close(fd);
    if (payload_crc_out) *payload_crc_out = bank_crc;
    for (std::size_t k = 0; k < idx.rows.size(); ++k) {
        if (seen[k] != idx.rows[k].crc64) {
            err = path + " reads row " + std::to_string(idx.rows[k].row_id) + " as " + j_hex(seen[k]) +
                  " and its index recorded " + j_hex(idx.rows[k].crc64);
            return false;
        }
    }
    if (bank_crc != idx.payload_crc64) {
        err = path + " reads as " + j_hex(bank_crc) + " and its index recorded " + j_hex(idx.payload_crc64);
        return false;
    }
    return true;
}

}  // namespace bank128
}  // namespace fnx
