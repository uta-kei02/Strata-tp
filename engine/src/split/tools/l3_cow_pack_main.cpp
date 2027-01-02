// split_l3_cow_pack -- the desk tool that turns a distilled expert into the two files src/l3_cow.hpp installs.
//
// Why a tool at all. An external distiller (Phase O3: a visual fork's SwiGLU, a projection-compressed DeepSeek
// expert) knows float32 matrices; the engine takes a manifest and a blob and refuses anything whose shape, type and
// checksum do not match the card's own row. This is the one place between them, so the arithmetic it uses is
// src/l3_cow_pack.hpp -- the same header the engine's unit test grades -- and the output is the same two files, in the
// same order, every time: the blob is each row's gate|up half then its down half, back to back, and the manifest is
// one line per row naming the same lengths and the same checksums.
//
//   split_l3_cow_pack mode=bake gu_in=2560 ff_width=10240 dn_out=2560 gu_type=20 dn_type=20
//       ncard=2 experts=1 layer=7 expert=100 gate=<path> up=<path> down=<path> manifest=<path> blob=<path>
//   the mother ship's own row, card 0 and card 1 half of the FF width each (n_ff 640, so 320 rows apiece):
//   split_l3_cow_pack mode=bake gu_in=2560 ff_width=640 dn_out=2560 gu_type=22 dn_type=20 ncard=2 experts=1
//       layer=7 expert=100 gate=<path> up=<path> down=<path> manifest=<path> blob=<path>
//   (one command line, keys in any order; the words are cut on spaces, so no path may hold one)
//
//   mode=bake         gate / up / down are raw little-endian float32: gate and up hold `experts` matrices of
//                     ff_width rows of gu_in values, down holds `experts` matrices of dn_out rows of ff_width values.
//   mode=pass_through the same three files, already native blocks of gu_type / dn_type. The slice is then a byte copy
//                     of the ranges the loader itself cuts -- which is how a row lifted out of another GGUF travels
//                     without being re-quantized (what has no float32 encoder -- Q4_1, Q5_0/1, Q8_1, Q*_K -- arrives
//                     this way; the mother ship's own IQ3_XXS / IQ3_S / IQ2_S / IQ4_XS have one since Phase O2-b).
//   mode=verify       manifest=<path> blob=<path> only: re-parse, re-measure every checksum, and say so.
//
// FF slices default to `ncard` equal parts cut at a 32-value boundary (card 0 first, exactly as src/model.cpp splits
// them); name `slice=<card>:<ff0>:<ff1>` to override one. `expert=` takes a comma list, and the rows land in the blob
// in card-major order within each expert, experts in the order named.
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <utility>
#include <vector>

#include "l3_cow_pack.hpp"

namespace {

struct Opts {
    std::string mode = "bake";
    long long gu_in = 0, ff_width = 0, dn_out = 0;
    int gu_type = -1, dn_type = -1;
    int ncard = 2;
    long long experts = 1;
    int layer = -1;
    std::vector<long long> expert;
    std::vector<std::pair<int, std::pair<int, int>>> slices;   // explicit (card, ff0, ff1)
    std::string gate, up, down, manifest, blob;
};

bool read_whole(const std::string& path, std::vector<uint8_t>& out, std::string& why) {
    std::ifstream f(path.c_str(), std::ios::binary | std::ios::ate);
    if (!f) { why = "cannot read " + path; return false; }
    const std::streamsize n = f.tellg();
    if (n <= 0) { why = path + " is empty"; return false; }
    out.resize((std::size_t) n);
    f.seekg(0, std::ios::beg);
    f.read((char*) out.data(), n);
    if (f.gcount() != n) { why = path + " is short of its own length"; return false; }
    return true;
}

bool write_whole(const std::string& path, const void* p, std::size_t n, std::string& why) {
    std::ofstream f(path.c_str(), std::ios::binary | std::ios::trunc);
    if (!f) { why = "cannot write " + path; return false; }
    f.write((const char*) p, (std::streamsize) n);
    f.flush();
    if (!f) { why = "the write of " + path + " did not finish"; return false; }
    return true;
}

// the default slices: `ncard` parts of ff_width, each a whole number of 32-value blocks, the remainder going to the
// earliest cards -- the same shape src/model.cpp hands the cards, cut at a block boundary rather than a value one.
void default_slices(const Opts& o, std::vector<std::pair<int, int>>& out) {
    out.clear();
    const long long blocks = o.ff_width / 32;
    const long long each = blocks / o.ncard;
    long long at = 0;
    for (int c = 0; c < o.ncard; ++c) {
        long long take = each + (c < blocks % o.ncard ? 1 : 0);
        const long long f0 = (int) (at * 32);
        at += take;
        const long long f1 = at * 32;
        out.push_back(std::make_pair((int) f0, (int) f1));
    }
}

long long word_ll(const std::string& v) { return std::strtoll(v.c_str(), nullptr, 0); }

bool parse(int argc, char** argv, Opts& o, std::string& why) {
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        const std::size_t eq = a.find('=');
        if (eq == std::string::npos) { why = "a word that is not key=value: " + a; return false; }
        const std::string k = a.substr(0, eq), v = a.substr(eq + 1);
        if (k == "mode") o.mode = v;
        else if (k == "gu_in") o.gu_in = word_ll(v);
        else if (k == "ff_width") o.ff_width = word_ll(v);
        else if (k == "dn_out") o.dn_out = word_ll(v);
        else if (k == "gu_type") o.gu_type = (int) word_ll(v);
        else if (k == "dn_type") o.dn_type = (int) word_ll(v);
        else if (k == "ncard") o.ncard = (int) word_ll(v);
        else if (k == "experts") o.experts = word_ll(v);
        else if (k == "layer") o.layer = (int) word_ll(v);
        else if (k == "expert") {
            std::size_t p = 0;
            while (p < v.size()) {
                const std::size_t c = v.find(',', p);
                o.expert.push_back(word_ll(v.substr(p, c == std::string::npos ? std::string::npos : c - p)));
                if (c == std::string::npos) break;
                p = c + 1;
            }
        } else if (k == "slice") {
            // slice=<card>:<ff0>:<ff1>
            const std::size_t c1 = v.find(':');
            const std::size_t c2 = c1 == std::string::npos ? std::string::npos : v.find(':', c1 + 1);
            if (c1 == std::string::npos || c2 == std::string::npos) { why = "slice wants card:ff0:ff1"; return false; }
            o.slices.push_back(std::make_pair(
                (int) word_ll(v.substr(0, c1)),
                std::make_pair((int) word_ll(v.substr(c1 + 1, c2 - c1 - 1)), (int) word_ll(v.substr(c2 + 1)))));
        } else if (k == "gate") o.gate = v;
        else if (k == "up") o.up = v;
        else if (k == "down") o.down = v;
        else if (k == "manifest") o.manifest = v;
        else if (k == "blob") o.blob = v;
        else { why = "this tool does not know the key " + k; return false; }
    }
    return true;
}

int do_pack(const Opts& o) {
    std::string why;
    if (o.layer < 0) { std::printf("PACK ok=0 why=no layer was named\n"); return 2; }
    if (o.expert.empty()) { std::printf("PACK ok=0 why=no expert was named\n"); return 2; }
    if (o.ncard <= 0) { std::printf("PACK ok=0 why=ncard is not a card count\n"); return 2; }
    if (o.experts <= 0) { std::printf("PACK ok=0 why=experts is not a matrix count\n"); return 2; }
    if (o.gate.empty() || o.up.empty() || o.down.empty()) {
        std::printf("PACK ok=0 why=gate, up and down are all wanted\n");
        return 2;
    }
    const bool native = (o.mode == "pass_through");
    if (!native && o.mode != "bake") {
        std::printf("PACK ok=0 why=mode must be bake, pass_through or verify (got '%s')\n", o.mode.c_str());
        return 2;
    }
    const fnx::cowpack::TypeFacts* gu = fnx::cowpack::type_facts(o.gu_type);
    const fnx::cowpack::TypeFacts* dn = fnx::cowpack::type_facts(o.dn_type);
    if (!gu || !dn) { std::printf("PACK ok=0 why=a type named is not one this tool has a block for\n"); return 2; }

    // the per-card geometries
    std::vector<std::pair<int, int>> slices((std::size_t) o.ncard);
    if (o.slices.empty()) {
        default_slices(o, slices);
    } else {
        for (int c = 0; c < o.ncard; ++c) slices[(std::size_t) c] = std::make_pair(0, 0);
        for (std::size_t k = 0; k < o.slices.size(); ++k) {
            const int c = o.slices[k].first;
            if (c < 0 || c >= o.ncard) {
                std::printf("PACK ok=0 why=slice names card %d of a %d-card tier\n", c, o.ncard);
                return 2;
            }
            slices[(std::size_t) c] = o.slices[k].second;
        }
        for (int c = 0; c < o.ncard; ++c)
            if (!slices[(std::size_t) c].second) {
                std::printf("PACK ok=0 why=card %d has no FF slice\n", c);
                return 2;
            }
    }

    std::vector<uint8_t> gate, up, down;
    if (!read_whole(o.gate, gate, why) || !read_whole(o.up, up, why) || !read_whole(o.down, down, why)) {
        std::printf("PACK ok=0 why=%s\n", why.c_str());
        return 2;
    }

    // one geometry per card, and the input files' own lengths checked against them before a byte is quantized. A
    // gate / up matrix is `ff_width` rows of the FULL gate row -- the same matrix the file holds -- and a down matrix
    // is `dn_out` rows of the full FF width: the card's slice is taken out of each row, never out of the file.
    std::vector<fnx::cowpack::Geom> geos((std::size_t) o.ncard);
    std::vector<fnx::cowpack::Sizes> szs((std::size_t) o.ncard);
    for (int c = 0; c < o.ncard; ++c) {
        fnx::cowpack::Geom g;
        g.gu_in = o.gu_in;
        g.ff_width = o.ff_width;
        g.dn_out = o.dn_out;
        g.ff0 = slices[(std::size_t) c].first;
        g.ff1 = slices[(std::size_t) c].second;
        g.gu_type = o.gu_type;
        g.dn_type = o.dn_type;
        g.experts = (long long) o.expert.size();
        g.n_cards = o.ncard;
        if (!fnx::cowpack::row_sizes(g, szs[(std::size_t) c], &why)) {
            std::printf("PACK ok=0 why=card %d: %s\n", c, why.c_str());
            return 2;
        }
        geos[(std::size_t) c] = g;
    }
    const std::size_t gu_row_native = szs[0].gu_row_bytes;   // every card's gate row is the whole row
    const std::size_t gate_stride = native ? (std::size_t) o.ff_width * gu_row_native
                                           : (std::size_t) o.ff_width * (std::size_t) o.gu_in * sizeof(float);
    const std::size_t dn_stride = native
        ? (std::size_t) o.dn_out * fnx::cowpack::blocks_of((std::size_t) o.ff_width, 32) * dn->bytes
        : (std::size_t) o.dn_out * (std::size_t) o.ff_width * sizeof(float);
    {
        const std::size_t want_gate = (std::size_t) o.experts * gate_stride;
        const std::size_t want_down = (std::size_t) o.experts * dn_stride;
        if (gate.size() != want_gate || up.size() != want_gate) {
            std::printf("PACK ok=0 why=gate|up are %llu and %llu bytes and %d matrices of %llu each were promised\n",
                        (unsigned long long) gate.size(), (unsigned long long) up.size(), (int) o.experts,
                        (unsigned long long) want_gate);
            return 2;
        }
        if (down.size() != want_down) {
            std::printf("PACK ok=0 why=down is %llu bytes and %d matrices of %llu each were promised\n",
                        (unsigned long long) down.size(), (int) o.experts, (unsigned long long) want_down);
            return 2;
        }
    }

    std::vector<fnx::cowpack::PackedRow> rows;
    for (std::size_t e = 0; e < o.expert.size(); ++e) {
        for (int c = 0; c < o.ncard; ++c) {
            fnx::cowpack::RowOut ro;
            if (!fnx::cowpack::pack_row(geos[(std::size_t) c], native, gate.data() + e * gate_stride,
                                        up.data() + e * gate_stride, down.data() + e * dn_stride, ro, why)) {
                std::printf("PACK ok=0 why=card %d expert %lld: %s\n", c, o.expert[e], why.c_str());
                return 2;
            }
            fnx::cowpack::PackedRow pr;
            pr.card = c;
            pr.layer = o.layer;
            pr.expert = o.expert[e];
            pr.gu = std::move(ro.gu);
            pr.dn = std::move(ro.dn);
            rows.push_back(std::move(pr));
        }
    }

    const std::vector<uint8_t> blob = fnx::cowpack::make_blob(rows);
    const std::vector<fnx::cow::ManRow> man = fnx::cowpack::manifest_rows(rows, o.gu_type, o.dn_type);
    const std::string text = fnx::cow::manifest_text(man);
    if (!o.manifest.empty() && !write_whole(o.manifest, text.data(), text.size(), why)) {
        std::printf("PACK ok=0 why=%s\n", why.c_str());
        return 2;
    }
    if (!o.blob.empty() && !write_whole(o.blob, blob.data(), blob.size(), why)) {
        std::printf("PACK ok=0 why=%s\n", why.c_str());
        return 2;
    }
    std::printf("PACK ok=1 mode=%s gu_type=%d(%s) dn_type=%d(%s) rows=%zu blob_bytes=%zu gs=%zu ds=%zu\n",
                o.mode.c_str(), o.gu_type, gu->name, o.dn_type, dn->name, rows.size(), blob.size(),
                szs[0].gs, szs[0].ds);
    for (std::size_t k = 0; k < rows.size(); ++k)
        std::printf("PACK row=%zu card=%d layer=%d expert=%lld gu_bytes=%llu dn_bytes=%llu gu_crc=%016llx"
                    " dn_crc=%016llx\n",
                    k, rows[k].card, rows[k].layer, rows[k].expert, (unsigned long long) rows[k].gu.size(),
                    (unsigned long long) rows[k].dn.size(), man[k].gu_crc, man[k].dn_crc);
    return 0;
}

// mode=verify: parse the manifest, re-measure every half against the blob, and report. Nothing is installed here --
// install() is the engine's job and re-measures the same checksums against the card's own row.
int do_verify(const Opts& o) {
    std::string why;
    std::vector<uint8_t> mbytes, blob;
    if (!read_whole(o.manifest, mbytes, why) || !read_whole(o.blob, blob, why)) {
        std::printf("VERIFY ok=0 why=%s\n", why.c_str());
        return 2;
    }
    const std::string text((const char*) mbytes.data(), mbytes.size());
    std::vector<fnx::cow::ManRow> rows;
    if (!fnx::cow::parse_manifest(text, rows, &why)) {
        std::printf("VERIFY ok=0 why=%s\n", why.c_str());
        return 2;
    }
    std::size_t off = 0, total = 0;
    for (std::size_t k = 0; k < rows.size(); ++k) {
        const fnx::cow::ManRow& m = rows[k];
        if (m.gu_bytes > blob.size() - off || m.dn_bytes > blob.size() - off - m.gu_bytes) {
            std::printf("VERIFY ok=0 why=row %zu runs past the blob\n", k);
            return 2;
        }
        const unsigned long long gu = fnx::bank128::crc64_xz(blob.data() + off, m.gu_bytes);
        const unsigned long long dn = fnx::bank128::crc64_xz(blob.data() + off + m.gu_bytes, m.dn_bytes);
        if (gu != m.gu_crc || dn != m.dn_crc) {
            std::printf("VERIFY ok=0 why=row %zu card %d layer %d expert %lld holds %016llx/%016llx and the manifest"
                        " promised %016llx/%016llx\n",
                        k, m.card, m.layer, m.expert, gu, dn, m.gu_crc, m.dn_crc);
            return 2;
        }
        off += m.gu_bytes + m.dn_bytes;
        total += m.gu_bytes + m.dn_bytes;
    }
    if (off != blob.size()) {
        std::printf("VERIFY ok=0 why=the blob is %llu bytes and the manifest fills %llu\n",
                    (unsigned long long) blob.size(), (unsigned long long) off);
        return 2;
    }
    std::printf("VERIFY ok=1 rows=%zu blob_bytes=%llu\n", rows.size(), (unsigned long long) total);
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    Opts o;
    std::string why;
    if (!parse(argc, argv, o, why)) {
        std::printf("PACK ok=0 why=%s\n", why.c_str());
        return 2;
    }
    if (o.mode == "verify") return do_verify(o);
    return do_pack(o);
}
