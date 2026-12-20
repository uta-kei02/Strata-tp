// The 128 MiB bank and its index (src/bank128.hpp), on the CPU alone with no CUDA anywhere:
//   1. the check value - crc-64/XZ lands on the published number for the standard string, and running the same bytes
//      in two sittings answers the same;
//   2. the dictionaries - every format_tag round-trips through its name, the three reserved delta slots are the only
//      ones that need a base, and a family / file format / tier outside its table is a refusal;
//   3. the strict reader - a duplicate key, a fractional byte count, a stray byte after the document, a number above
//      a long long, a bad escape and a document that nests too deep are each refused, and a crc is sixteen lowercase
//      hex characters because half of all check values do not fit a signed 64-bit integer;
//   4. an index that keeps describing its bank - the sealed text parses back to the same object, adding whitespace
//      does not break it (the crc covers the body, not the bytes), and editing one value is caught;
//   5. the rules a bank is held to - rows in order, no row on top of another, no row across the end, a delta record
//      only with a delta tag and never half of one;
//   6. a real 128 MiB bank built from a real file - the rows land byte for byte at the offsets the index records, the
//      tail padding is zero, the audit pass agrees, an exact fit needs no padding, and a refusal publishes neither a
//      bank nor an index;
//   7. a byte moved in the file is named by row, and the source's stamp decides whether an index still stands.
// Exit 0 when all pass; each failure printed.
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cerrno>
#include <string>
#include <vector>

#include <fcntl.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <unistd.h>
#include <utime.h>

#include "../src/bank128.hpp"

using namespace fnx::bank128;
namespace bankcls = fnx::l2::bankcls;

static int fails = 0;
static void check(bool ok, const std::string& m) {
    if (!ok) {
        std::printf("FAIL: %s\n", m.c_str());
        ++fails;
    }
}

// A refusal has to be usable from one printed line, so the test asks for the words an operator would act on.
static void want_err(const std::string& err, const std::string& needle, const std::string& what) {
    if (err.find(needle) == std::string::npos) {
        std::printf("FAIL: %s refused with %s, which does not say \"%s\"\n", what.c_str(), err.c_str(), needle.c_str());
        ++fails;
    }
}

static const std::size_t kMiB = 1u << 20;
static const unsigned long long kGolden = 0x995DC9BBDF1939FAull;  // crc-64/XZ of "123456789"

// The fake model's bytes are a function of their absolute offset, so any test can regenerate the bytes a row should
// hold without keeping a copy of the file -- and no row is ever all zero, which would hide a bad copy.
static unsigned char src_byte(std::size_t off) {
    return (unsigned char) ((off * 7u + (off >> 20) * 131u + 11u) & 0xffu);
}

static std::string scratch() {
    const char* t = std::getenv("TMPDIR");
    std::string tmpl = std::string((t && *t) ? t : ".") + "/bank128_XXXXXX";
    std::vector<char> buf(tmpl.begin(), tmpl.end());
    buf.push_back('\0');
    char* made = ::mkdtemp(buf.data());
    return made ? std::string(made) : std::string();
}

// An index that describes itself: no file is needed to test the text and the rules.
static Idx make_good() {
    Idx idx;
    idx.payload_class = (unsigned char) bankcls::L2Cold;
    idx.tag = TagGgufRow;
    idx.family = "qwen";
    idx.model_id = "fake-7b";
    idx.bank_index = 0;
    idx.source.file_format = "gguf";
    idx.source.path_knob = "${BANK128_FAKE_GGUF}";
    idx.source.payload_off = kMiB;
    idx.source.payload_bytes = 3 * kMiB;
    idx.source.dtype = "q4_k";
    idx.source.size = 128 * kMiB;
    idx.source.mtime = 1700000000LL;
    idx.dirty = false;
    idx.tier_hint = "nvme";
    idx.payload_crc64 = 0x0123456789abcdefull;
    const std::size_t at[3] = {0, kMiB, 2 * kMiB};
    for (int k = 0; k < 3; ++k) {
        Row r;
        r.row_id = k;
        r.off_in_bank = at[k];
        r.bytes = kMiB;
        r.dtype = "q4_k";
        r.quant = "";
        r.crc64 = 0x1111111111111111ull + (unsigned long long) k;
        idx.rows.push_back(r);
    }
    idx.idx_crc64 = idx.seal_crc();
    return idx;
}

static bool parse_fails(const std::string& text, const std::string& needle, const std::string& what) {
    Idx out;
    std::string err;
    if (parse_idx(text, out, err)) {
        std::printf("FAIL: %s was accepted\n", what.c_str());
        ++fails;
        return false;
    }
    want_err(err, needle, what);
    return true;
}

static std::string text_of(Idx idx) {
    idx.idx_crc64 = idx.seal_crc();
    return idx.text();
}

static bool put_file(const std::string& path, std::size_t bytes) {
    const int fd = ::open(path.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0644);
    if (fd < 0) return false;
    std::vector<unsigned char> buf(kMiB);
    std::size_t off = 0;
    while (off < bytes) {
        const std::size_t want = (bytes - off < kMiB) ? (bytes - off) : kMiB;
        for (std::size_t k = 0; k < want; ++k) buf[k] = src_byte(off + k);
        ssize_t put = 0;
        while (put < (ssize_t) want) {
            const ssize_t w = ::pwrite(fd, buf.data() + put, want - put, (off_t) (off + put));
            if (w < 0) {
                if (errno == EINTR) continue;
                ::close(fd);
                return false;
            }
            put += w;
        }
        off += want;
    }
    ::close(fd);
    return true;
}

int main() {
    // ---------------------------------------------------------------- 1. the check value
    check(crc64_xz("123456789", 9) == kGolden, "crc-64/XZ of \"123456789\" is the published number");
    const std::string all = "123456789";
    check(crc64_xz(all.data() + 4, 5, crc64_xz(all.data(), 4)) == kGolden,
          "a running crc, folded in file order, answers the one-shot number");
    check(crc64_xz(all.data() + 1, 8, crc64_xz(all.data(), 1)) == kGolden,
          "and the split can fall anywhere in the middle of a byte");
    check(crc64_of("") == 0ull, "no bytes leaves the check value at zero");
    {
        unsigned long long v = 0;
        check(u64_from_hex("995dc9bbdf1939fa", v) && v == kGolden, "the same value reads back from hex");
        check(j_hex(kGolden) == "\"995dc9bbdf1939fa\"", "and writes back as sixteen lowercase hex characters");
        check(!u64_from_hex("995DC9BBDF1939FA", v), "capitals are not the shape a digest is written in");
        check(!u64_from_hex("995dc9bbdf1939f", v), "fifteen characters is a truncated crc, not a smaller one");
        check(!u64_from_hex("0x95dc9bbdf1939fa", v), "and no 0x prefix is forgiven");
    }

    // ---------------------------------------------------------------- 2. the dictionaries
    for (unsigned char t = TagUnknown + 1; t < TagCount; ++t) {
        check(tag_known(t) && tag_from_name(tag_name(t)) == t, std::string("a tag round-trips through its name: ") +
                                                                   tag_name(t));
    }
    check(tag_from_name("raw") == TagUnknown && tag_from_name("") == TagUnknown,
          "a tag that differs by case, or is missing, resolves to nothing rather than the nearest name");
    check(delta_tag(TagLowrankDelta) && delta_tag(TagActiveChanDelta) && delta_tag(TagBitplaneSlice) &&
              !delta_tag(TagRaw) && !delta_tag(TagGgufRow) && !delta_tag(TagAudioFrame),
          "exactly the three differential slots need a base");
    check(tag_reserved_name("RESERVED_80") && !tag_reserved_name("RESERVED") && !tag_reserved_name("RESERVED_8X") &&
              !tag_reserved_name("NOTRESERVED_8"),
          "a reserved slot reads as one, so the refusal can name it as one");
    {
        const char* const five[] = {"qwen", "gpt_oss", "dense", "sdxl_core", "unknown"};
        bool all_five = true;
        for (const char* f : five)
            if (!family_known(f)) all_five = false;
        check(all_five && !family_known("llama") && !family_known("QWEN"),
              "the family dictionary is the five names the row tables are written against");
        check(file_format_known("gguf") && file_format_known("safetensors") && !file_format_known("bin"),
              "and only the two formats anything here can cut rows out of");
        check(tier_hint_known("nvme") && tier_hint_known("hdd") && !tier_hint_known("nfs"),
              "the tier hint is the two-tier promise, not a mount type");
    }

    // ---------------------------------------------------------------- 3. the strict reader
    {
        Json v;
        std::string err;
        check(json_parse("{\"a\":1}", v, err) && v.type == Json::Obj, "a plain object parses");
        check(!json_parse("{\"a\":1,\"a\":2}", v, err) && !err.empty(), "one key named twice is a refusal");
        check(!json_parse("{\"a\":1.5}", v, err), "a fractional number cannot hold a byte count");
        check(!json_parse("{\"a\":1} x", v, err), "bytes after the outer value mean a truncated write");
        check(!json_parse("{\"a\":01}", v, err), "a number may not start with a zero");
        check(!json_parse("{\"a\":18446744073709551615}", v, err),
              "a whole number above a signed 64-bit integer is refused -- which is why a crc travels as hex");
        check(!json_parse("{\"s\":\"a\\q\"}", v, err), "an escape JSON does not define is refused");
        check(!json_parse("{\"s\":\"never ends}", v, err), "and so is a string that never closes");
        std::string deep(64, '[');
        deep += "]";
        deep += std::string(63, ']');
        check(!json_parse(deep, v, err), "a document that nests past an index is refused");
        check(json_parse("{\"s\":\"A\\u00e9\"}", v, err) && v.member("s") && v.member("s")->s == "A\xc3\xa9",
              "a basic escape becomes the utf-8 it names");
        err.clear();
        check(json_parse("{\"s\":\"\\ud83d\\ude00\"}", v, err) && v.member("s") &&
                  v.member("s")->s == "\xf0\x9f\x98\x80",
              "and a surrogate pair becomes the four bytes its code point needs");
    }

    // ---------------------------------------------------------------- 4. the ${NAME} mask
    check(knob_shape("${A}") && knob_shape("${model_gguf}") && knob_shape("${_x1}"),
          "a whole knob is a whole value");
    check(!knob_shape("$A") && !knob_shape("${A}B") && !knob_shape("${A}/x") && !knob_shape("${}") &&
              !knob_shape("x/${A}") && !knob_shape("${1A}"),
          "a knob pasted into a path could hide a home directory in the part that was not masked");
    check(knob_ref_shape("${A}") && knob_ref_shape("${A}/x") && knob_ref_shape("${A}/a/b-x.bank128"),
          "a ledger may reach into a directory the operator named");
    check(!knob_ref_shape("${A}/../x") && !knob_ref_shape("${A}//x") && !knob_ref_shape("${A}/") &&
              !knob_ref_shape("${A}x/y") && !knob_ref_shape("/srv/x"),
              "but it may not walk out of it, and it may not be absolute");
    {
        std::string out, err;
        check(!resolve_knob("${BANK128_UNSET_KNOB}", out, err), "a knob nobody set is not guessed");
        want_err(err, "BANK128_UNSET_KNOB", "an unset knob");
        check(!resolve_knob("/srv/models/fake.gguf", out, err), "an absolute path in a ledger is refused");
        check(!resolve_ref("${BANK128_UNSET_KNOB}/x", out, err), "and so is a file under a knob nobody set");
    }

    // ---------------------------------------------------------------- 5. the sealed text
    const Idx good = make_good();
    {
        Idx back;
        std::string err;
        check(parse_idx(good.text(), back, err), "the index a writer produced reads back");
        check(back.crc_ok() && back.rows.size() == good.rows.size() && back.tag == good.tag &&
                  back.payload_class == good.payload_class && back.source.path_knob == good.source.path_knob &&
                  back.source.size == good.source.size && back.source.mtime == good.source.mtime &&
                  back.payload_crc64 == good.payload_crc64 && back.bank_index == good.bank_index,
              "and every field the crc covers came back the same");
        std::string roomy;
        for (std::size_t k = 0; k < good.text().size(); ++k) {
            roomy.push_back(good.text()[k]);
            if (good.text()[k] == ':' || good.text()[k] == ',') roomy.push_back(' ');
        }
        err.clear();
        check(parse_idx(roomy, back, err), "whitespace between the fields changes nothing: the crc covers the body");
        // what an editor does to a value: the number is legal, and the crc is what catches it.
        std::string edited = good.text();
        const std::string needle = "\"payload_crc64\":\"0123456789abcdef\"";
        const std::size_t at = edited.find(needle);
        check(at != std::string::npos, "a sealed index carries its payload check value");
        if (at != std::string::npos) {
            edited.replace(at + needle.size() - 2, 1, "e");
            parse_fails(edited, "its body is", "an index with one value edited");
        }
        std::string wrong = good.text();
        const std::size_t crc_at = wrong.find("\"idx_crc64\":\"");
        check(crc_at != std::string::npos, "a sealed index carries its own crc");
        if (crc_at != std::string::npos) {
            wrong.replace(crc_at + 13, 1, "f");
            parse_fails(wrong, "reads", "an index whose crc was rewritten");
        }
        std::string loose = good.text();
        const std::size_t brace = loose.find('{');
        loose.insert(brace + 1, "\"extra\":1,");
        parse_fails(loose, "does not define", "an index with a key nobody defined");
        // A tag parked in a reserved slot is refused by name, before the crc is ever looked at: an operator reading
        // one line has to learn that the bank is newer than the build, not that its check value disagrees.
        std::string reserved = good.text();
        const std::string tag_key = "\"format_tag\":\"";
        const std::size_t tag_at = reserved.find(tag_key);
        check(tag_at != std::string::npos, "a sealed index says which kind of bytes it holds");
        if (tag_at != std::string::npos) {
            const std::size_t name_at = tag_at + tag_key.size();
            const std::size_t name_end = reserved.find('"', name_at);
            check(name_end != std::string::npos, "and the kind it names is readable");
            if (name_end != std::string::npos) {
                reserved.replace(name_at, name_end - name_at, "RESERVED_80");
                parse_fails(reserved, "RESERVED_80", "a bank parked in a slot the dictionary has not taken");
            }
        }
    }

    // ---------------------------------------------------------------- 6. the rules a bank is held to
    {
        Idx bad = good;
        std::string err;
        check(bad.check(err), "the index built by hand obeys every rule a bank is held to");
        bad = good;
        bad.magic = "FNBY";
        parse_fails(text_of(bad), "magic is not FNBX", "an index with the wrong magic");
        bad = good;
        bad.version = 2;
        parse_fails(text_of(bad), "format version", "an index from a newer writer");
        bad = good;
        bad.bank_bytes = 64 * kMiB;
        parse_fails(text_of(bad), "claims a bank of", "an index that claims a different bank size");
        bad = good;
        bad.tag = TagUnknown;
        parse_fails(text_of(bad), "format_tag", "an index whose tag could not be named");
        bad = good;
        bad.payload_class = (unsigned char) bankcls::Free;
        parse_fails(text_of(bad), "tenant", "an empty seat is not a tenant a bank belongs to");
        bad = good;
        bad.family = "llama";
        parse_fails(text_of(bad), "five names", "an index from an unknown family");
        bad = good;
        bad.bank_index = -1;
        parse_fails(text_of(bad), "negative", "an index that does not say which bank it is");
        bad = good;
        bad.tier_hint = "nfs";
        parse_fails(text_of(bad), "neither nvme nor hdd", "an index on a tier nobody promised");
        bad = good;
        bad.rows.clear();
        parse_fails(text_of(bad), "empty file", "a bank with no rows in it");
        bad = good;
        bad.rows[1].off_in_bank = 0;
        parse_fails(text_of(bad), "on top of another", "two rows sharing bytes");
        bad = good;
        bad.rows[2].off_in_bank = 127 * kMiB + 1;
        parse_fails(text_of(bad), "cross a bank boundary", "a row that crosses the end of a bank");
        bad = good;
        bad.rows[2].row_id = 1;
        parse_fails(text_of(bad), "repeats or goes back", "a row table that is not in row order");
        bad = good;
        bad.rows[0].bytes = 0;
        parse_fails(text_of(bad), "no bytes", "a row of no bytes");
        bad = good;
        bad.source.path_knob = "/srv/models/fake.gguf";
        parse_fails(text_of(bad), "written as ${NAME}", "an index that baked in a machine's path");
        bad = good;
        bad.source.payload_bytes = 200 * kMiB;
        parse_fails(text_of(bad), "runs past the end", "a source range that runs past its file");
        bad = good;
        bad.source.mtime = -5;
        parse_fails(text_of(bad), "negative mtime", "a source stamp nobody recorded");
        // the reserved differential slots, and the delta record they cannot do without
        bad = good;
        bad.tag = TagLowrankDelta;
        bad.delta.kind = "ACTIVE_CHAN_DELTA";
        bad.delta.base_digest = "0123456789abcdef";
        bad.delta.rank = 8;
        parse_fails(text_of(bad), "not its own format_tag", "a delta recorded under the wrong kind");
        bad = good;
        bad.tag = TagLowrankDelta;
        bad.delta.kind = "LOWRANK_DELTA";
        bad.delta.base_digest = "0123456789abcdef";
        parse_fails(text_of(bad), "records no rank", "a low-rank delta with no rank");
        bad = good;
        bad.tag = TagBitplaneSlice;
        bad.delta.kind = "BITPLANE_SLICE";
        bad.delta.base_digest = "0123456789abcdef";
        bad.delta.plane_index = -1;
        parse_fails(text_of(bad), "records no plane", "a bitplane slice that does not say which plane");
        bad = good;
        bad.tag = TagActiveChanDelta;
        bad.delta.kind = "ACTIVE_CHAN_DELTA";
        bad.delta.base_digest = "0123456789abcdef";
        bad.delta.chan_mask_off = BANK_BYTES;
        parse_fails(text_of(bad), "outside the bank", "a channel mask that sits outside the bank");
        bad = good;
        bad.tag = TagLowrankDelta;
        bad.delta.kind = "LOWRANK_DELTA";
        bad.delta.base_digest = "0123456789ABCDEF";
        bad.delta.rank = 8;
        parse_fails(text_of(bad), "lowercase hex", "a base digest that cannot be compared byte for byte");
        bad = good;
        bad.tag = TagLowrankDelta;
        bad.delta.kind = "LOWRANK_DELTA";
        bad.delta.rank = 8;
        parse_fails(text_of(bad), "base_digest", "a delta nobody can rebuild");
        bad = good;
        bad.delta.kind = "LOWRANK_DELTA";
        bad.delta.base_digest = "0123456789abcdef";
        parse_fails(text_of(bad), "still carries a delta record", "a plain bank wearing a delta record");
    }

    // ---------------------------------------------------------------- 7. a real bank, cut out of a real file
    const std::string dir = scratch();
    check(!dir.empty(), "the desk can make a scratch directory");
    if (dir.empty()) {
        std::printf("bank128_test: FAILED (no scratch directory)\n");
        return 1;
    }
    const std::string src = dir + "/fake.gguf";
    check(put_file(src, 128 * kMiB), "the fake model file is written");
    check(::setenv("BANK128_FAKE_GGUF", src.c_str(), 1) == 0, "and reachable through a knob");
    check(::setenv("BANK128_DIR", dir.c_str(), 1) == 0, "the ledger's directory knob too");
    {
        std::string out, err;
        check(resolve_ref("${BANK128_DIR}/x.bank128", out, err) && out == dir + "/x.bank128",
              "a ledger path resolves to the operator's directory and nothing else");
        check(resolve_knob("${BANK128_DIR}", out, err) && out == dir, "a knob on its own answers the directory");
    }

    BuildIn in;
    in.family = "qwen";
    in.model_id = "fake-7b";
    in.bank_index = 0;
    in.tag = TagGgufRow;
    in.payload_class = (unsigned char) bankcls::L2Cold;
    in.tier_hint = "nvme";
    in.source.file_format = "gguf";
    in.source.path_knob = "${BANK128_FAKE_GGUF}";
    in.source.payload_off = kMiB;
    in.source.payload_bytes = 3 * kMiB;
    in.source.dtype = "q4_k";
    for (int k = 0; k < 3; ++k) {
        Slice s;
        s.row_id = k;
        s.p = (std::size_t) k * kMiB;
        s.n = kMiB;
        s.dtype = "q4_k";
        in.slices.push_back(s);
    }
    in.pad_bytes = BANK_BYTES - 3 * kMiB;

    const std::string bank = dir + "/fake.bank128";
    Idx made;
    std::string err;
    check(build_bank(bank, in, err, &made), "three rows and a tail become a bank: " + err);
    check(made.rows.size() == 3 && made.rows[0].off_in_bank == 0 && made.rows[1].off_in_bank == kMiB &&
              made.rows[2].off_in_bank == 2 * kMiB,
          "and the index records where each row landed");
    check(made.source.size == 128 * kMiB && made.source.mtime > 0,
          "the builder wrote the source's size and mtime off the file itself");
    {
        struct stat st;
        check(::stat(bank.c_str(), &st) == 0 && (unsigned long long) st.st_size == BANK_BYTES,
              "the file is exactly one bank of bytes");
        check(verify_bank(bank, made, err), "the audit pass agrees with what was written: " + err);
        unsigned long long again = 0;
        check(verify_bank(bank, made, err, &again) && again == made.payload_crc64,
              "and reports the same check value the index carries");
        const int fd = ::open(bank.c_str(), O_RDONLY | O_CLOEXEC);
        check(fd >= 0, "the bank opens for reading");
        if (fd >= 0) {
            std::vector<unsigned char> buf(kMiB);
            for (std::size_t k = 0; k < made.rows.size(); ++k) {
                const Row& r = made.rows[k];
                std::size_t got = 0;
                while (got < r.bytes) {
                    const ssize_t one = ::pread(fd, buf.data() + got, r.bytes - got, (off_t) (r.off_in_bank + got));
                    if (one < 0) break;
                    if (one == 0) break;
                    got += (std::size_t) one;
                }
                bool same_bytes = (got == r.bytes);
                for (std::size_t j = 0; same_bytes && j < r.bytes; ++j)
                    if (buf[j] != src_byte((std::size_t) in.source.payload_off + (std::size_t) k * kMiB + j))
                        same_bytes = false;
                check(same_bytes, "row " + std::to_string((long long) k) +
                                      " holds its own bytes at the offset the index says, none shifted");
            }
            std::vector<unsigned char> tail(4096, 1);
            const ssize_t got = ::pread(fd, tail.data(), tail.size(), (off_t) (BANK_BYTES - tail.size()));
            bool zeros = (got == (ssize_t) tail.size());
            for (std::size_t j = 0; zeros && j < tail.size(); ++j)
                if (tail[j] != 0) zeros = false;
            check(zeros, "the tail padding is zero bytes, and the bank's check value still covers it");
            ::close(fd);
        }
        Idx side;
        check(load_idx(idx_path(bank), side, err) && side.crc_ok() && side.rows.size() == made.rows.size() &&
                  side.payload_crc64 == made.payload_crc64 && side.rows[1].crc64 == made.rows[1].crc64,
              "the index beside the file describes this same bank");
    }

    // ---------------------------------------------------------------- 8. what a build refuses and leaves behind
    {
        const std::string refused = dir + "/refused.bank128";
        BuildIn bad = in;
        bad.pad_bytes = in.pad_bytes + 1;
        err.clear();
        check(!build_bank(refused, bad, err), "rows plus padding that miss 128 MiB exactly are refused");
        want_err(err, "is not a bank of", "a mis-sized build");
        struct stat st;
        check(::stat(refused.c_str(), &st) != 0 && ::stat(idx_path(refused).c_str(), &st) != 0,
              "and a refused bank leaves no file and no index behind");
        bad = in;
        Slice tmp = bad.slices[0];
        bad.slices[0] = bad.slices[1];
        bad.slices[1] = tmp;
        err.clear();
        check(!build_bank(refused, bad, err), "slices that are not in row order are refused");
        want_err(err, "row order", "a build whose slices are out of order");
        bad = in;
        bad.slices[2].p = in.source.payload_bytes - 1;
        err.clear();
        check(!build_bank(refused, bad, err), "a row reaching outside the source's payload range is refused");
        want_err(err, "outside the source's payload range", "a row past the range");
        bad = in;
        bad.payload_class = (unsigned char) bankcls::Free;
        err.clear();
        check(!build_bank(refused, bad, err), "and a bank nobody owns is never written");
        want_err(err, "tenant", "a build with no tenant");
        bad = in;
        bad.source.path_knob = "${BANK128_UNSET_KNOB}";
        err.clear();
        check(!build_bank(refused, bad, err), "an unset source knob is a refusal, not a guess");
        want_err(err, "BANK128_UNSET_KNOB", "an unset knob at build time");
        check(::stat(refused.c_str(), &st) != 0, "none of them published a file");
    }

    // ---------------------------------------------------------------- 9. a bank that stopped being what it said
    {
        const std::string exact = dir + "/exact.bank128";
        BuildIn fit = in;
        fit.bank_index = 1;
        fit.slices.clear();
        fit.pad_bytes = 0;
        fit.source.payload_off = 0;
        fit.source.payload_bytes = BANK_BYTES;
        for (long long k = 0; k < 128; ++k) {
            Slice s;
            s.row_id = k;
            s.p = (std::size_t) k * kMiB;
            s.n = kMiB;
            s.dtype = "q4_k";
            fit.slices.push_back(s);
        }
        Idx full;
        err.clear();
        check(build_bank(exact, fit, err, &full), "a bank of 128 whole megabytes needs no padding at all: " + err);
        check(full.rows.size() == 128 && full.rows[127].off_in_bank + full.rows[127].bytes == BANK_BYTES,
              "and the last row ends exactly at the bank's end");
        check(verify_bank(exact, full, err), "the audit pass reads it the same way: " + err);

        const int fd = ::open(bank.c_str(), O_RDWR | O_CLOEXEC);
        check(fd >= 0, "the first bank opens for writing");
        if (fd >= 0) {
            const off_t spot = (off_t) (kMiB + 100);
            unsigned char old = 0, flip = 0;
            check(::pread(fd, &old, 1, spot) == 1, "the byte to move is read first");
            flip = (unsigned char) (old + 1);
            check(::pwrite(fd, &flip, 1, spot) == 1, "and one byte of it moved");
            Idx quiet = made;
            err.clear();
            check(!verify_bank(bank, quiet, err), "a moved byte does not verify");
            want_err(err, "row 1", "a byte moved inside row 1");
            check(::pwrite(fd, &old, 1, spot) == 1, "put back");
            err.clear();
            check(verify_bank(bank, quiet, err), "and the bank verifies again");

            const off_t tail = (off_t) (BANK_BYTES - 64);
            unsigned char was = 0;
            check(::pread(fd, &was, 1, tail) == 1 && was == 0, "the tail is where the padding lives");
            const unsigned char one = 1;
            check(::pwrite(fd, &one, 1, tail) == 1, "one padding byte moved");
            err.clear();
            check(!verify_bank(bank, made, err), "and the whole-bank check value catches it");
            want_err(err, "and its index recorded", "a byte moved in the padding");
            check(err.find("row ") == std::string::npos, "which names no row, because no row moved");
            check(::pwrite(fd, &was, 1, tail) == 1, "put back");
            err.clear();
            check(verify_bank(bank, made, err), "and the bank is whole again");
            ::close(fd);
        }
        const std::string short_bank = dir + "/short.bank128";
        check(put_file(short_bank, kMiB), "a truncated bank is written");
        err.clear();
        check(!verify_bank(short_bank, made, err), "a bank that is not 128 MiB is refused before a byte is read");
        want_err(err, "and a bank is", "a truncated bank");
        const std::string gone = idx_path(bank);
        const Idx keep = made;
        check(::unlink(gone.c_str()) == 0, "the index beside the bank is removed");
        Idx other = keep;
        err.clear();
        check(!load_idx(gone, other, err), "and loading it fails");
        check(other.crc_ok() && other.rows.size() == keep.rows.size(), "leaving the caller's index exactly as it was");
        check(write_idx(gone, keep, err) && load_idx(gone, other, err) && other.crc_ok(),
              "writing it again seals it, and it reads back");
        {
            Idx loose = keep;
            loose.idx_crc64 = 0;
            std::string why;
            check(write_idx(gone, loose, why), "a caller that does not know the crc has it sealed here");
            loose.idx_crc64 = 1;
            why.clear();
            check(!write_idx(gone, loose, why), "a caller that brought a wrong crc is refused, not quietly resealed");
            want_err(why, "leave idx_crc64 at zero", "an index with a crc that is not its body's");
        }
    }

    // ---------------------------------------------------------------- 10. the source's stamp
    {
        bool same = false;
        std::string why;
        check(source_unchanged(made.source, same, why) && same, "a source nobody touched still answers");
        const int fd = ::open(src.c_str(), O_WRONLY | O_APPEND | O_CLOEXEC);
        check(fd >= 0, "the fake model opens for appending");
        if (fd >= 0) {
            const unsigned char one = 7;
            check(::write(fd, &one, 1) == 1, "one byte grew it");
            ::close(fd);
        }
        same = true;
        why.clear();
        check(source_unchanged(made.source, same, why) && !same, "a source that grew invalidates what was cut from it");
        check(::truncate(src.c_str(), (off_t) (128 * kMiB)) == 0, "and the byte is taken back");
        struct utimbuf when;
        when.actime = 1700000000;
        when.modtime = 1700000010;
        check(::utime(src.c_str(), &when) == 0, "its mtime is moved on its own");
        Stamp now;
        check(stamp_of(src, now, why) && now.size == 128 * kMiB, "the size came back to what the index recorded");
        same = true;
        check(source_unchanged(made.source, same, why) && !same, "and mtime alone is enough to ask for a re-split");
        check(verify_bank(bank, made, err), "a bank is still readable when its source has moved on");
    }

    for (const char* name : {"fake.gguf", "fake.bank128", "fake.bank128.idx", "exact.bank128", "exact.bank128.idx",
                             "short.bank128"}) {
        const std::string victim = dir + "/" + name;
        ::unlink(victim.c_str());
    }
    ::rmdir(dir.c_str());

    std::printf("bank128_test: %s (%d failures)\n", fails ? "FAILED" : "ok", fails);
    return fails ? 1 : 0;
}
