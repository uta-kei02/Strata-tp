//  The L4 / L5 catalog: one ledger that puts the mother ship's GGUF and every 128 MiB asset on the same page, and the
//  one rule that keeps a hard drive out of a decode (docs/step1_unified_128m_bank_design.md 3.2, 3.3, 3.4) -- on the
//  CPU alone, with no CUDA anywhere.
//
//  Two kinds of byte meet here that have never shared a scheduler. The mother ship's experts come out of a GGUF
//  through expert_fill::fill_row() (l2_banks.cu:351); an Illustrious core, a CLIP teacher, an audio model and a
//  distilled pass arrive as cut banks with an index beside them (src/bank128.hpp). A scheduler that has to work out
//  which kind a name is will get it wrong once, on the path that decides what the next token reads -- so a ledger
//  gives both the same record (Asset) and the engine sees one request shape (BankRequest, 3.4).
//
//  The tier word is a promise about seek cost, and this header is where the promise is kept:
//
//    - a decode miss may look at L1, L2, L3 and L4 and nowhere else (3.3's item 1). A decode's budget is milliseconds
//      and a platter's answer is a rotation, so tier_hint = hdd is refused on RouteDecodeHot rather than tried;
//    - a hard drive is read by three things -- an offline promote copy, a 128 MiB split, and a catalog pass
//      (3.3's item 2). A prefill may stream one batch off it as well (3.3's item 3), but only if it says so: the
//      batch has to hand its pages straight back, which is the drain discipline prefill.cu:1998-2011 and
//      l2_pf.cu:1361-1370 already keep. Without that promise the same request reads the platter twice;
//    - the promise is checked against the path, not against the claim. An asset's ${NAME} has to be the knob its
//      tier declares, so an "nvme" asset that is physically sitting on the platter is refused when the ledger loads
//      instead of being discovered as a stall halfway through a picture.
//
//  A ledger is re-read under the rule header_catalog.py:13, :399-400, :422 already runs on: a file whose size and
//  mtime have not moved is the file that was read last time, so a catalog of thousands of assets costs one stat per
//  ledger per pass, and the engine notices a new model without a rescan.
//
//  Like src/bank128.hpp, everything answers through bool plus a one-line err the caller can print, and a false return
//  leaves its output object exactly as it was found -- so a caller keeps the last ledger that was good.
#pragma once

#include <string>
#include <vector>

#include <sys/stat.h>

#include "bank128.hpp"

namespace fnx {
namespace tier {

// One dictionary for both kinds of byte, twice over: the payload classes are the tier's (src/l2_bank_class.hpp:41)
// and the bank contract is src/bank128.hpp's. A second copy of either is a second opinion, and the arena evicts
// whoever the two headers disagree about.
namespace book = fnx::bank128;
namespace bankcls = fnx::l2::bankcls;

// ------------------------------------------------------------------ the two tiers (3.3)
// Plain numbers, so a tier travels as one byte the way a payload class does. The names are the two words 3.3 uses,
// and there is no third: RAM is L3 and the cards are L1 / L2, so a ledger entry is always talking about where the
// original bytes sleep.
enum : unsigned char {
    TierNvme = 0,   // L4: the working drive, ~6.4 GB/s and no rotational latency
    TierHdd = 1,    // L5: the archive, cold originals and banks nobody has promoted yet
    TierCount = 2
};

inline const char* tier_name(unsigned char t) {
    switch (t) {
        case TierNvme: return "nvme";
        case TierHdd: return "hdd";
        default: return "";
    }
}

// Exact match only, and the check is bank128's own so a tier that reads here would otherwise read there too.
inline bool tier_from_name(const std::string& s, unsigned char& out) {
    if (!book::tier_hint_known(s)) return false;
    out = (s == "hdd") ? TierHdd : TierNvme;
    return true;
}

// ------------------------------------------------------------------ the five ways to reach an asset (3.3)
// The route is part of the request, not a property of the asset: the same cold GGUF is fine to promote overnight and
// fatal to reach for on a decode. Naming the five makes the one absolute rule a lookup instead of a comment.
enum : unsigned char {
    RouteCatalog = 0,       // reading a ledger and its indexes: the 3.3 item (c) way
    RouteSplit = 1,         // cutting 128 MiB banks out of an original: item (b)
    RoutePromote = 2,       // an offline copy up from the archive: item (a)
    RoutePrefillBatch = 3,  // one batch through the prompt path: nvme only, and its pages handed back after (3.3 (3))
    RouteDecodeHot = 4,     // the answer to a decode miss: L1 / L2 / L3 / L4, never a platter
    RouteCount = 5
};

inline const char* route_name(unsigned char r) {
    switch (r) {
        case RouteCatalog: return "catalog";
        case RouteSplit: return "split";
        case RoutePromote: return "promote";
        case RoutePrefillBatch: return "prefill_batch";
        case RouteDecodeHot: return "decode_hot";
        default: return "";
    }
}

inline bool route_from_name(const std::string& s, unsigned char& out) {
    for (unsigned char r = 0; r < RouteCount; ++r)
        if (s == route_name(r)) {
            out = r;
            return true;
        }
    return false;
}

// The hot-path gate. Nothing about this reads a file: it is the sentence 3.3 wrote, turned into something a desk test
// can enumerate route by route.
inline bool route_allows(unsigned char route, unsigned char tier, bool hand_back_pages, std::string& err) {
    if (route >= RouteCount) {
        err = "a request names a route this build does not know";
        return false;
    }
    if (tier >= TierCount) {
        err = "a request names a tier this build does not know";
        return false;
    }
    if (tier == TierNvme) return true;
    if (route == RouteDecodeHot) {
        err = "a decode miss may not reach for the archive: this asset is on hdd, and it has to be promoted "
              "to nvme first (design 3.3)";
        return false;
    }
    if (route == RoutePrefillBatch) {
        // Step 1c's boundary correction. The promise used to be the key that opened the archive for a batch, and that
        // was wrong twice over: a batch is where a seek hurts the wall clock the most, and no promise makes the seek
        // cheaper. Handing pages back is the discipline an nvme batch owes the page cache (3.3 item 3, and what
        // FNX_ZB_DRAIN does on the SSD side), so it stays part of the request -- it just does not license a platter.
        err = std::string("a prefill batch may not reach for the archive either: this asset is on hdd, and it has to "
                          "be promoted to nvme first (design 3.3). The pages-back promise is the discipline that "
                          "makes a batch on nvme safe (hand_back_pages is ")
              + (hand_back_pages ? "set" : "unset") + "), and it does not open the platter";
        return false;
    }
    return true;
}

// ------------------------------------------------------------------ where one read starts (3.4)
// A GGUF row and a bank row are the same shape: a file, an offset, a length, a dtype. Which of the two it is decides
// only how the caller fills the two extra fields -- a GGUF read names the payload range it slices rows out of, a
// bank read names the bank and the row the index recorded.
enum : unsigned char {
    SrcGgufRows = 0,   // slice expert rows out of a GGUF tensor (row_geometry(), src/expert_fill.hpp:88)
    SrcBank128 = 1,    // read one row out of a cut bank, by its .idx row table
    SrcCount = 2
};

inline const char* src_name(unsigned char k) {
    switch (k) {
        case SrcGgufRows: return "gguf_rows";
        case SrcBank128: return "bank128";
        default: return "";
    }
}

struct SourceRef {
    unsigned char kind = SrcGgufRows;
    std::string path_knob;   // ${NAME} or ${NAME}/a/relative/path: never absolute, never ".."
    std::string path;        // what the knob resolves to; filled in by resolve(), never stored in a file
    long long payload_off = 0;
    std::size_t payload_bytes = 0;
    std::string dtype;
    long long bank_index = -1;   // SrcBank128: which bank of the asset
    long long row_id = -1;       // SrcBank128: which row of that bank's table

    bool check(std::string& err) const {
        if (kind >= SrcCount) {
            err = "a source names a kind this build does not know";
            return false;
        }
        if (!book::plain_ascii(path_knob, "a source's path_knob", err)) return false;
        if (!book::knob_ref_shape(path_knob)) {
            err = "a source's path_knob has to be ${NAME} or ${NAME}/a/relative/path, and this one is " + path_knob;
            return false;
        }
        if (!book::plain_ascii(dtype, "a source's dtype", err)) return false;
        if (payload_off < 0) {
            err = "a source's payload_off is negative";
            return false;
        }
        if (kind == SrcGgufRows) {
            if (payload_bytes == 0) {
                err = "a source that reads GGUF rows names an empty payload range";
                return false;
            }
            if (bank_index >= 0 || row_id >= 0) {
                err = "a source that reads GGUF rows also names a bank and a row, which a GGUF does not have";
                return false;
            }
        } else {
            if (bank_index < 0 || row_id < 0) {
                err = "a source that reads a cut bank names neither the bank nor the row";
                return false;
            }
            if (payload_bytes > book::BANK_BYTES) {
                err = "a source that reads a cut bank wants more bytes than one bank holds";
                return false;
            }
        }
        return true;
    }

    // The knob has to be set by whoever runs the engine; a ledger that loads on a machine without the directory is
    // still a valid ledger, so this is a call the reader makes, not a rule the file has to pass.
    bool resolve(std::string& err) {
        std::string got;
        if (!book::resolve_ref(path_knob, got, err)) return false;
        path = got;
        return true;
    }
};

// ------------------------------------------------------------------ one request, whatever the bytes are (3.4)
struct BankRequest {
    SourceRef src;
    unsigned char cls = (unsigned char) bankcls::L2Cold;   // which tenant the bytes belong to (2.1)
    unsigned char tier_hint = TierNvme;                    // where the original actually sleeps
    int need_banks = 1;                                    // how wide a window (2.4)
    int priority = 0;                                      // feeds the pick's order key (2.3)
    bool must_answer = true;              // false: a caller that can live without these bytes never waits (3.4)
    bool hand_back_pages = false;   // the 3.3 item 3 promise an nvme batch owes the page cache; it never opens the hdd

    bool check(std::string& err) const {
        if (!src.check(err)) return false;
        if (!bankcls::known(cls) || cls == bankcls::Free) {
            err = "a request names a payload class that is not one the tier can hold a tenant on";
            return false;
        }
        if (tier_hint >= TierCount) {
            err = "a request names a tier this build does not know";
            return false;
        }
        if (need_banks < 1) {
            err = "a request asks for a window of fewer than one bank";
            return false;
        }
        return true;
    }

    // The only question the hot path asks before it spends a second on I/O.
    bool answerable(unsigned char route, std::string& err) const {
        return route_allows(route, tier_hint, hand_back_pages, err);
    }
};

// ------------------------------------------------------------------ one line of a ledger (3.2)
// The mother ship's GGUF and one cut bank are the same record. What separates them is the index: an entry with none
// beside it is an original (nothing indexes a whole GGUF), and every other entry is exactly one bank with exactly one
// index.

// st_mtim, in the one unit a ledger can compare, and the name inside ${NAME}. Both are one line, and both are used by
// the rules below, so they live where a reader will find them before the rule that needs them.
inline long long stat_mtime_ns(const struct stat& st) {
    return (long long) st.st_mtim.tv_sec * 1000000000ll + (long long) st.st_mtim.tv_nsec;
}

inline std::string bare_knob(const std::string& s) {
    const std::size_t close = s.find('}');
    if (s.compare(0, 2, "${") != 0 || close == std::string::npos) return std::string();
    return s.substr(2, close - 2);
}

struct Asset {
    std::string path_knob;         // ${ASSET_DIR}/name.bank128, or ${MODELS_DIR}/mothership.gguf
    std::string idx_knob;          // path_knob + ".idx"; empty for a GGUF entry
    std::string tier_hint = "nvme";
    unsigned char payload_class = (unsigned char) bankcls::L2Cold;
    std::string format_tag = "RAW";
    unsigned long long size = 0;   // the asset file's bytes, as they were when the ledger was written
    long long mtime_ns = 0;        // and its mtime, nanoseconds, for the same reason
    unsigned long long payload_crc64 = 0;   // 0 for a GGUF entry: no bank, so nothing was sealed
    bool resident_default = false; // 3.2: the mother ship's rows start resident, an outsider's do not
    // Step 4a's anchor (docs/step4_unified_bank_catalog_design.md 2.2). The engine's absolute row is
    // global_row = row_base + row_id, where row_id is the number this asset's own index carries (bank_split.hpp:173
    // writes first_row + k). A cut that numbered its rows absolutely leaves this at 0 -- a full-model cut, where
    // first_row already counts from layer * nexp -- and a cut made layer by layer from 0 names the layer it sits on
    // here. Both land in the same absolute space, which is the point: a delta bank and a plain bank for the same
    // organ have to be findable by one number (Step 2's ledgers spell it layer * NEXP + expert, engine.cu:2145).
    // Absent is 0, so a ledger written before Step 4a means exactly what it meant then.
    long long row_base = 0;

    // The entry with no index beside it is an original -- the mother ship's GGUF, or a cold original waiting on the
    // archive. Everything else is one cut bank, and a cut bank without an index is a pile of bytes nobody can read.
    // The tag says what the payload means (a bank of GGUF rows is tagged GGUF_ROW too); the index says what this
    // entry is, so the entry's shape comes from the index.
    bool is_gguf() const { return idx_knob.empty(); }

    bool check(std::string& err) const {
        if (!book::plain_ascii(path_knob, "an asset's path_knob", err)) return false;
        if (!book::plain_ascii(idx_knob, "an asset's idx_knob", err)) return false;
        if (!book::knob_ref_shape(path_knob)) {
            err = "an asset's path_knob has to be ${NAME} or ${NAME}/a/relative/path, and this one is " + path_knob;
            return false;
        }
        // A bare ${NAME} names a directory. An asset is one file -- a bank, or an original -- and a ledger line that
        // pointed at a directory would give every file under it the same name, the same stamp and the same seat.
        if (path_knob.find('/') == std::string::npos) {
            err = "an asset's path_knob names a directory, not a file: " + path_knob;
            return false;
        }
        if (!book::tier_hint_known(tier_hint)) {
            err = "an asset's tier_hint has to be nvme or hdd, and this one is " + tier_hint;
            return false;
        }
        if (row_base < 0) {
            err = "an asset's row_base is below zero, and a row number below the model's first row answers nothing";
            return false;
        }
        if (!bankcls::known(payload_class) || payload_class == bankcls::Free) {
            err = "an asset's payload_class has to name a tenant, not an empty seat";
            return false;
        }
        if (book::tag_from_name(format_tag) == book::TagUnknown) {
            err = "an asset's format_tag is not in the dictionary: " + format_tag;
            return false;
        }
        if (size == 0) {
            err = "an asset records no size for " + path_knob;
            return false;
        }
        if (mtime_ns <= 0) {
            err = "an asset records no mtime for " + path_knob;
            return false;
        }
        if (is_gguf()) {
            if (format_tag != "GGUF_ROW") {
                err = "an entry with no index is an original, and an original is a GGUF: " + path_knob + " is tagged " +
                      format_tag;
                return false;
            }
            if (payload_crc64 != 0) {
                err = "a GGUF entry carries a payload check value, and no bank was sealed out of it";
                return false;
            }
        } else {
            if (idx_knob != path_knob + book::IDX_SUFFIX) {
                err = "an asset's index has to sit beside it as <bank>.idx: " + path_knob + " says " + idx_knob;
                return false;
            }
            if (size != book::BANK_BYTES) {
                err = "a cut bank is exactly " + std::to_string(book::BANK_BYTES) + " bytes, and " + path_knob +
                      " records " + std::to_string(size);
                return false;
            }
        }
        return true;
    }

    // The knob this asset lives under, out of its own path. Empty when the path is malformed.
    std::string knob() const { return bare_knob(path_knob); }

    bool bank_path(std::string& out, std::string& err) const {
        return book::resolve_ref(path_knob, out, err);
    }

    bool index_path(std::string& out, std::string& err) const {
        if (is_gguf()) {
            err = "the mother ship's GGUF has no index beside it";
            return false;
        }
        return book::resolve_ref(idx_knob, out, err);
    }

    // The invalidation rule, per asset: a file that kept its size and mtime is the file the ledger describes.
    bool stamp_matches(bool& same, std::string& err) const {
        std::string p;
        if (!bank_path(p, err)) return false;
        struct stat st;
        if (::stat(p.c_str(), &st) != 0) {
            err = "cannot stat " + p;
            return false;
        }
        if (!S_ISREG(st.st_mode)) {
            err = p + " is not a regular file";
            return false;
        }
        same = (size == (unsigned long long) st.st_size) && (mtime_ns == stat_mtime_ns(st));
        return true;
    }
};

// ------------------------------------------------------------------ how the assets were cut (3.2)
struct Split {
    std::size_t bank_bytes = book::BANK_BYTES;
    int rows_per_bank_max = 0;
    std::string generated_at;
    std::string tool_version;
};

// ------------------------------------------------------------------ one model's ledger (3.2)
struct Manifest {
    std::string model_id;
    std::string family;
    std::string quant;
    std::string arch_note;
    std::vector<Asset> assets;
    std::string nvme_knob;   // tiers.nvme.path_knob; empty when that tier declares nothing
    std::string hdd_knob;    // tiers.hdd.path_knob
    Split split;

    // The member list 3.2 fixes, in order. A ledger has no check value of its own -- it is re-read by the size and
    // mtime rule -- so the order exists so two writers produce the same text and a diff stays readable.
    void body(std::string& out) const {
        out += "{\"model_id\":" + book::j_esc(model_id);
        out += ",\"family\":" + book::j_esc(family);
        out += ",\"quant\":" + book::j_esc(quant);
        out += ",\"arch_note\":" + book::j_esc(arch_note);
        out += ",\"assets\":[";
        for (std::size_t k = 0; k < assets.size(); ++k) {
            const Asset& a = assets[k];
            if (k) out += ",";
            out += "{\"path_knob\":" + book::j_esc(a.path_knob);
            out += ",\"idx_knob\":" + book::j_esc(a.idx_knob);
            out += ",\"tier_hint\":" + book::j_esc(a.tier_hint);
            out += ",\"payload_class\":" + book::j_esc(bankcls::name_of(a.payload_class));
            out += ",\"format_tag\":" + book::j_esc(a.format_tag);
            out += ",\"size\":" + std::to_string(a.size);
            out += ",\"mtime_ns\":" + std::to_string(a.mtime_ns);
            out += ",\"payload_crc64\":" + book::j_hex(a.payload_crc64);
            out += ",\"resident_default\":";
            out += (a.resident_default ? "true" : "false");
            // Written last, and only when it carries something, so a ledger whose assets need no anchor is the same
            // text -- and therefore the same stamp -- it was before this field existed.
            if (a.row_base != 0) out += ",\"row_base\":" + std::to_string(a.row_base);
            out += "}";
        }
        out += "]";
        out += ",\"tiers\":{";
        bool first = true;
        if (!nvme_knob.empty()) {
            out += "\"nvme\":{\"path_knob\":" + book::j_esc(nvme_knob) + "}";
            first = false;
        }
        if (!hdd_knob.empty()) {
            if (!first) out += ",";
            out += "\"hdd\":{\"path_knob\":" + book::j_esc(hdd_knob) + "}";
        }
        out += "}";
        out += ",\"split\":{\"bank_bytes\":" + std::to_string(split.bank_bytes);
        out += ",\"rows_per_bank_max\":" + std::to_string(split.rows_per_bank_max);
        out += ",\"generated_at\":" + book::j_esc(split.generated_at);
        out += ",\"tool_version\":" + book::j_esc(split.tool_version) + "}";
        out += "}";
    }

    std::string dump() const {
        std::string out;
        body(out);
        return out;
    }

    bool check(std::string& err) const {
        if (model_id.empty()) {
            err = "a ledger names no model";
            return false;
        }
        if (!book::plain_ascii(model_id, "a ledger's model_id", err)) return false;
        if (!book::family_known(family)) {
            err = "a ledger's family is not in the dictionary: " + family;
            return false;
        }
        if (!book::plain_ascii(quant, "a ledger's quant", err)) return false;
        if (!book::plain_ascii(arch_note, "a ledger's arch_note", err)) return false;
        if (!nvme_knob.empty() && !book::knob_shape(nvme_knob)) {
            err = "the nvme tier's directory has to be ${NAME}, and this one is " + nvme_knob;
            return false;
        }
        if (!hdd_knob.empty() && !book::knob_shape(hdd_knob)) {
            err = "the hdd tier's directory has to be ${NAME}, and this one is " + hdd_knob;
            return false;
        }
        if (assets.empty()) {
            err = "a ledger for " + model_id + " lists no assets at all";
            return false;
        }
        for (std::size_t k = 0; k < assets.size(); ++k) {
            if (!assets[k].check(err)) {
                err = "asset " + std::to_string(k) + " of " + model_id + ": " + err;
                return false;
            }
            // The tier has to be a directory that exists in this run, and the asset has to sit under it. Checking the
            // path rather than the word is what stops an "nvme" asset that is really on the platter.
            const std::string& knob = (assets[k].tier_hint == "hdd") ? hdd_knob : nvme_knob;
            if (knob.empty()) {
                err = "asset " + std::to_string(k) + " claims the " + assets[k].tier_hint +
                      " tier, which this ledger declares no directory for";
                return false;
            }
            if (assets[k].knob() != bare_knob(knob)) {
                err = "asset " + std::to_string(k) + " lives under ${" + assets[k].knob() + "}, but its " +
                      assets[k].tier_hint + " tier is ${" + bare_knob(knob) + "}";
                return false;
            }
            for (std::size_t j = 0; j < k; ++j) {
                if (assets[j].path_knob == assets[k].path_knob) {
                    err = "asset " + std::to_string(k) + " lists " + assets[k].path_knob +
                          " again, which would make the same bytes two tenants";
                    return false;
                }
            }
        }
        if (split.bank_bytes != book::BANK_BYTES) {
            err = "a ledger's split.bank_bytes is not " + std::to_string(book::BANK_BYTES) + ", and the arena's "
                  "offset arithmetic would be wrong by that much";
            return false;
        }
        if (split.rows_per_bank_max < 1) {
            err = "a ledger records no rows-per-bank ceiling";
            return false;
        }
        if (split.generated_at.empty() || !book::plain_ascii(split.generated_at, "split.generated_at", err))
            return false;
        if (split.tool_version.empty() || !book::plain_ascii(split.tool_version, "split.tool_version", err))
            return false;
        return true;
    }
};

// ------------------------------------------------------------------ reading one ledger
inline bool asset_from_json(const book::Json& j, Asset& out, std::string& err) {
    static const char* const kKeys[] = {"path_knob", "idx_knob", "tier_hint", "payload_class", "format_tag", "size",
                                        "mtime_ns", "payload_crc64", "resident_default", "row_base"};
    const char* what = "a ledger's asset";
    if (j.type != book::Json::Obj) {
        err = "a ledger's asset is not an object";
        return false;
    }
    if (!book::only_keys(j, kKeys, sizeof(kKeys) / sizeof(kKeys[0]), what, err)) return false;
    Asset a;
    if (!book::as_str(j, "path_knob", a.path_knob, what, err)) return false;
    if (!book::as_str(j, "idx_knob", a.idx_knob, what, err)) return false;
    if (!book::as_str(j, "tier_hint", a.tier_hint, what, err)) return false;
    std::string cls;
    if (!book::as_str(j, "payload_class", cls, what, err)) return false;
    if (!bankcls::kind_from_name(cls, a.payload_class)) {
        err = std::string(what) + " names " + cls + ", which is not a tenant the tier can hold";
        return false;
    }
    if (!book::as_str(j, "format_tag", a.format_tag, what, err)) return false;
    long long sz = 0;
    if (!book::as_int(j, "size", sz, what, err)) return false;
    if (sz < 0) {
        err = std::string(what) + " records a size below zero, which no file can hold";
        return false;
    }
    a.size = (unsigned long long) sz;
    if (!book::as_int(j, "mtime_ns", a.mtime_ns, what, err)) return false;
    if (!book::as_crc(j, "payload_crc64", a.payload_crc64, what, err)) return false;
    if (!book::as_bool(j, "resident_default", a.resident_default, what, err)) return false;
    // Optional, and absent means 0: every ledger written before Step 4a keeps parsing to the numbers it parsed to,
    // and keeps the bytes it was written with.
    if (j.member("row_base") && !book::as_int(j, "row_base", a.row_base, what, err)) return false;
    if (!a.check(err)) {
        err = std::string(what) + " under " + a.path_knob + ": " + err;
        return false;
    }
    out = a;
    return true;
}

inline bool parse_manifest(const std::string& text, Manifest& out, std::string& err) {
    book::Json root;
    if (!book::json_parse(text, root, err)) return false;
    static const char* const kKeys[] = {"model_id", "family", "quant", "arch_note", "assets", "tiers", "split"};
    const char* what = "a ledger";
    if (root.type != book::Json::Obj) {
        err = "a ledger is not an object";
        return false;
    }
    if (!book::only_keys(root, kKeys, sizeof(kKeys) / sizeof(kKeys[0]), what, err)) return false;
    Manifest m;
    if (!book::as_str(root, "model_id", m.model_id, what, err)) return false;
    if (!book::as_str(root, "family", m.family, what, err)) return false;
    if (!book::as_str(root, "quant", m.quant, what, err)) return false;
    if (!book::as_str(root, "arch_note", m.arch_note, what, err)) return false;

    const book::Json* assets = book::want(root, "assets", what, err);
    if (!assets) return false;
    if (assets->type != book::Json::Arr) {
        err = "a ledger's assets is not a list";
        return false;
    }
    std::vector<Asset> got;
    for (std::size_t k = 0; k < assets->arr.size(); ++k) {
        Asset a;
        if (!asset_from_json(assets->arr[k], a, err)) return false;
        got.push_back(a);
    }

    const book::Json* tiers = book::want(root, "tiers", what, err);
    if (!tiers) return false;
    static const char* const kTierKeys[] = {"nvme", "hdd"};
    if (tiers->type != book::Json::Obj) {
        err = "a ledger's tiers is not an object";
        return false;
    }
    if (!book::only_keys(*tiers, kTierKeys, sizeof(kTierKeys) / sizeof(kTierKeys[0]), "a ledger's tiers", err))
        return false;
    for (std::size_t k = 0; k < 2; ++k) {
        const char* name = (k == 0) ? "nvme" : "hdd";
        const book::Json* t = tiers->member(name);
        if (!t) continue;
        if (t->type != book::Json::Obj) {
            err = std::string("a ledger's ") + name + " tier is not an object";
            return false;
        }
        std::string knob;
        if (!book::as_str(*t, "path_knob", knob, "a ledger's tier", err)) return false;
        if (knob.empty()) {
            err = std::string("a ledger's ") + name + " tier declares an empty directory";
            return false;
        }
        if (k == 0) m.nvme_knob = knob; else m.hdd_knob = knob;
    }

    const book::Json* split = book::want(root, "split", what, err);
    if (!split) return false;
    static const char* const kSplitKeys[] = {"bank_bytes", "rows_per_bank_max", "generated_at", "tool_version"};
    if (split->type != book::Json::Obj) {
        err = "a ledger's split is not an object";
        return false;
    }
    if (!book::only_keys(*split, kSplitKeys, sizeof(kSplitKeys) / sizeof(kSplitKeys[0]), "a ledger's split", err))
        return false;
    if (!book::as_count(*split, "bank_bytes", m.split.bank_bytes, "a ledger's split", err)) return false;
    long long rpb = 0;
    if (!book::as_int(*split, "rows_per_bank_max", rpb, "a ledger's split", err)) return false;
    m.split.rows_per_bank_max = (int) rpb;
    if (!book::as_str(*split, "generated_at", m.split.generated_at, "a ledger's split", err)) return false;
    if (!book::as_str(*split, "tool_version", m.split.tool_version, "a ledger's split", err)) return false;

    m.assets = std::move(got);
    if (!m.check(err)) return false;
    out = std::move(m);
    return true;
}

inline bool load_manifest(const std::string& path, Manifest& out, std::string& err) {
    std::string text;
    if (!book::read_small(path, text, err)) return false;
    Manifest m;
    if (!parse_manifest(text, m, err)) {
        err = path + ": " + err;
        return false;
    }
    out = std::move(m);
    return true;
}

// One write, one rename: a ledger half-written is a ledger that does not exist yet, and the engine keeps the old one.
inline bool write_manifest(const std::string& path, const Manifest& in, std::string& err) {
    if (!in.check(err)) return false;
    return book::write_atomic(path, in.dump(), err);
}

// ------------------------------------------------------------------ an asset and the index beside it
// A ledger line and an index are two chances to be wrong about the same bytes, so both are read before a lease is
// granted. A mismatch here is not cosmetic: the ledger decided the tier and the class, and the pick evicts by class.
// The model and the family come from the ledger, because a ledger states them once for every asset it holds.
inline bool check_asset(const Manifest& m, const Asset& a, const book::Idx& idx, std::string& err) {
    if (a.is_gguf()) {
        err = "the mother ship's GGUF has no index, so there is nothing to check it against";
        return false;
    }
    if (idx.model_id != m.model_id) {
        err = a.path_knob + ": its index says the model is " + idx.model_id + ", and the ledger says " + m.model_id;
        return false;
    }
    if (idx.family != m.family) {
        err = a.path_knob + ": its index says the family is " + idx.family + ", and the ledger says " + m.family;
        return false;
    }
    if (idx.payload_class != a.payload_class) {
        err = a.path_knob + ": its index holds " + std::string(bankcls::name_of(idx.payload_class)) +
              ", and the ledger priced it as " + bankcls::name_of(a.payload_class);
        return false;
    }
    if (idx.tier_hint != a.tier_hint) {
        err = a.path_knob + ": its index says " + idx.tier_hint + ", and the ledger says " + a.tier_hint;
        return false;
    }
    if (book::tag_name(idx.tag) != a.format_tag) {
        err = a.path_knob + ": its index is tagged " + std::string(book::tag_name(idx.tag)) + ", and the ledger says " +
              a.format_tag;
        return false;
    }
    if (idx.payload_crc64 != a.payload_crc64) {
        err = a.path_knob + ": its index seals " + book::j_hex(idx.payload_crc64) + ", and the ledger recorded " +
              book::j_hex(a.payload_crc64);
        return false;
    }
    return true;
}

// ------------------------------------------------------------------ the catalog: one entry per ledger
// An entry is one ledger file, the stamp it had when it was read, and what it said. The engine holds one of these per
// model -- the mother ship and every outsider -- and asks it two questions: which assets belong to this model, and
// may a byte be reached on this route.
struct Entry {
    std::string path;      // the ledger file itself
    book::Stamp stamp;     // its size and mtime at the moment it was read
    Manifest manifest;
};

class Catalog {
public:
    // First read of one ledger. A ledger that will not parse is refused with its path, and the catalog is unchanged.
    bool add(const std::string& path, std::string& err) {
        book::Stamp st;
        if (!book::stamp_of(path, st, err)) {
            err = "the ledger " + path + ": " + err;
            return false;
        }
        Manifest m;
        if (!load_manifest(path, m, err)) return false;
        for (std::size_t k = 0; k < e_.size(); ++k) {
            if (e_[k].manifest.model_id == m.model_id) {
                err = "the ledger " + path + " describes " + m.model_id + ", which " + e_[k].path +
                      " already describes";
                return false;
            }
        }
        Entry en;
        en.path = path;
        en.stamp = st;
        en.manifest = std::move(m);
        e_.push_back(std::move(en));
        return true;
    }

    // The invalidation rule, applied to every ledger: only the files whose size or mtime moved are re-read, and the
    // pass commits nothing unless every moved file parsed. A half-updated catalog is how a model ends up with two
    // answers for the same expert. The answer is how many ledgers were re-read: 0 when nothing moved, -1 when a
    // moved ledger no longer parses, which is a different trouble from a quiet pass and leaves the last good answer
    // in place.
    int refresh(std::string& err) {
        std::vector<std::size_t> moved;
        for (std::size_t k = 0; k < e_.size(); ++k) {
            book::Stamp st;
            if (!book::stamp_of(e_[k].path, st, err)) {
                err = "the ledger " + e_[k].path + ": " + err;
                return -1;
            }
            if (st.size != e_[k].stamp.size || st.mtime != e_[k].stamp.mtime) moved.push_back(k);
        }
        if (moved.empty()) return 0;
        std::vector<Entry> fresh;
        for (std::size_t k = 0; k < moved.size(); ++k) {
            Entry en;
            en.path = e_[moved[k]].path;
            if (!load_manifest(en.path, en.manifest, err)) {
                err = "the ledger " + en.path + " moved and no longer parses: " + err;
                return -1;
            }
            if (!book::stamp_of(en.path, en.stamp, err)) {
                err = "the ledger " + en.path + ": " + err;
                return -1;
            }
            fresh.push_back(std::move(en));
        }
        for (std::size_t k = 0; k < moved.size(); ++k) e_[moved[k]] = std::move(fresh[k]);
        return (int) moved.size();
    }

    std::size_t size() const { return e_.size(); }
    const Entry* at(std::size_t k) const { return (k < e_.size()) ? &e_[k] : nullptr; }

    const Entry* find(const std::string& model_id) const {
        for (std::size_t k = 0; k < e_.size(); ++k)
            if (e_[k].manifest.model_id == model_id) return &e_[k];
        return nullptr;
    }

    // The one question the hot path asks about one asset.
    static bool allow(const Asset& a, unsigned char route, bool hand_back_pages, std::string& err) {
        unsigned char t = TierNvme;
        if (!tier_from_name(a.tier_hint, t)) {
            err = "an asset's tier_hint is not nvme or hdd: " + a.tier_hint;
            return false;
        }
        return route_allows(route, t, hand_back_pages, err);
    }

private:
    std::vector<Entry> e_;
};

}  // namespace tier
}  // namespace fnx
