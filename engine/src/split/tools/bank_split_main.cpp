//  The tool that lays a model out on the working drive: src/bank_split.hpp, driven from a command line.
//
//  Five questions, and every one of them is a step the scheduler takes for granted later:
//
//    split <plan.json> [--dry-run]    pack the rows, cut the banks, write the ledger the banks deserve
//    encode-delta <plan.json> [--dry-run]  cut a difference onto a base: the same banks, one tag apart
//    promote <src> <dst-dir> [leaf]   one copy up from the archive, folded twice before anything trusts it
//    verify <manifest>                open every bank the ledger names and prove its bytes a second time
//    catalog <manifest>               what the catalogue holds, and what the hot path is allowed to touch
//
//  Nothing here belongs to the hot path. split, promote and catalog are the three routes the tier gate opens for a
//  platter (src/tier_catalog.hpp:106-133), and they are the only three: a decode or a prefill that ended up in this
//  file would be an operator asking a tool a question at the wrong moment, and the seek would land on the request.
//  encode-delta is a fourth desk route beside them: it reads the diff and the base the plan names, and it is never
//  the hot path either -- a delta that reached a card mid-request would be a synthesis asking the same question late.
//
//  split writes from the files that exist. The banks are cut first, the ledger is built out of the banks that were
//  actually written, and the ledger is read back and verified before the tool says a word about success -- a ledger
//  that only the writer can believe is how a scheduler ends up leasing a bank nobody can open.
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include <errno.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <unistd.h>

#include "../src/bank_split.hpp"
#include "../src/tier_catalog.hpp"

namespace book = fnx::bank128;
namespace tier = fnx::tier;
namespace cut128 = fnx::split128;
namespace bankcls = fnx::l2::bankcls;

namespace {

void say(const std::string& line) { std::printf("fnx bank_split: %s\n", line.c_str()); }

// A tool that printed an error nobody could act on is a tool that got in trouble.
int no(const std::string& what, const std::string& err, int code) {
    say(what + ": " + err);
    return code;
}

bool read_whole(const std::string& path, std::string& out, std::string& err) {
    std::FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) {
        err = "cannot read " + path;
        return false;
    }
    std::string got;
    char buf[65536];
    while (true) {
        const std::size_t n = std::fread(buf, 1, sizeof(buf), f);
        got.append(buf, n);
        if (n == 0) break;
    }
    const int bad = std::ferror(f);
    std::fclose(f);
    if (bad) {
        err = "cannot read " + path;
        return false;
    }
    out = std::move(got);
    return true;
}

// The directories a plan names are not promised to exist. mkdir -p, and an existing directory is not an error.
bool mkdir_p(const std::string& path, std::string& err) {
    if (path.empty()) {
        err = "no directory to make";
        return false;
    }
    std::string at;
    for (std::size_t k = 0; k <= path.size(); ++k) {
        if (k != path.size() && path[k] != '/') {
            at.push_back(path[k]);
            continue;
        }
        if (at.empty() || at == "/") continue;
        if (::mkdir(at.c_str(), 0775) != 0 && errno != EEXIST) {
            err = "cannot make " + at + ": " + std::strerror(errno);
            return false;
        }
    }
    return true;
}

bool mkdir_for(const std::string& file, std::string& err) {
    const std::size_t at = file.rfind('/');
    if (at == std::string::npos) return true;
    return mkdir_p(file.substr(0, at), err);
}

// One leaf of a path, for a promote that may be handed the archive's name and nothing else.
std::string leaf_of(const std::string& path) {
    const std::size_t at = path.rfind('/');
    return at == std::string::npos ? path : path.substr(at + 1);
}

// ------------------------------------------------------------------ split
int do_split(const std::string& path, bool dry) {
    std::string err, text;
    if (!read_whole(path, text, err)) return no("the plan cannot be read", err, 2);

    cut128::Plan plan;
    if (!plan.from_json(text, err)) return no("the plan is refused", err, 3);

    // The rows, from whichever road the plan chose. A flat range is arithmetic over the payload the source names; a
    // group is the loader's own three tensors, mapped and answered through expert_fill.
    std::vector<cut128::RowPlan> rows;
    cut128::GgufRows gr;
    book::Gather gather;
    if (plan.has_flat) {
        if (!plan.rows(rows, err)) return no("the plan's flat rows do not answer", err, 4);
    } else {
        std::string file;
        if (!book::resolve_knob(plan.source.path_knob, file, err)) return no("the plan's source knob", err, 4);
        if (!cut128::input_guard(file, "the model a split is cutting from", err))
            return no("the source is not ready to be cut", err, 4);
        if (!gr.open(file, err)) return no("the source will not map", err, 4);
        if (!plan.add_groups(gr, err)) return no("a group is not inside the mapped file", err, 4);
        if (!plan.gguf_rows(gr, rows, err)) return no("the plan's rows do not answer", err, 4);
        gather = gr.gather();
    }

    unsigned long long bytes = 0;
    for (std::size_t k = 0; k < rows.size(); ++k) bytes += (unsigned long long) rows[k].n;
    std::vector<std::vector<cut128::RowPlan>> packed;
    if (!cut128::pack_rows(rows, plan.rows_per_bank_max, packed, err)) return no("the rows will not pack", err, 5);

    say((dry ? "would cut " : "cutting ") + std::to_string(rows.size()) + " rows of " + plan.model_id + " into " +
        std::to_string(packed.size()) + " banks (" + std::to_string(bytes) + " bytes, " + plan.format_tag + " over " +
        plan.source.file_format + ", tenant " + plan.payload_class_name + ")");
    if (dry) return 0;

    std::string out_dir;
    if (!book::resolve_knob(plan.out_knob, out_dir, err)) return no("the plan's out knob", err, 5);
    if (!mkdir_p(out_dir, err)) return no("the bank directory", err, 5);

    // The original's line is asked before a single bank is written. A plan that cannot describe its original would
    // otherwise leave a pile of finished banks with no ledger to name them, which is the wreckage a lease cannot read.
    std::vector<tier::Asset> originals;
    if (plan.wants_original()) {
        tier::Asset orig;
        if (!plan.original_line(orig, err)) return no("the original is not a ledger line", err, 6);
        originals.push_back(orig);
    }

    cut128::CutIn in;
    if (!plan.cut_in(out_dir, gather, rows, in, err)) return no("the plan is not a cut", err, 5);
    std::vector<cut128::Bank> banks;
    if (!cut128::cut_banks(in, banks, err)) return no("the cut stopped", err, 6);
    tier::Manifest man;
    if (!plan.ledger(banks, originals, man, err)) return no("the ledger will not stand", err, 7);
    if (!mkdir_for(plan.manifest.path, err)) return no("the ledger directory", err, 7);
    if (!tier::write_manifest(plan.manifest.path, man, err)) return no("the ledger cannot be written", err, 7);

    // The proof, not the promise: read the ledger back and answer it the way a lease would.
    tier::Manifest back;
    if (!tier::load_manifest(plan.manifest.path, back, err)) return no("the ledger will not read back", err, 8);
    std::size_t seen_banks = 0, seen_rows = 0;
    if (!cut128::verify_ledger(back, &seen_banks, &seen_rows, err)) return no("the ledger does not answer", err, 8);

    say("the ledger answers at " + plan.manifest.path + ", " + std::to_string(seen_banks) + " banks and " +
        std::to_string(seen_rows) + " rows, the widest bank holds " +
        std::to_string(man.split.rows_per_bank_max) + " seats");
    return 0;
}

// ------------------------------------------------------------------ encode-delta
// A difference is cut the way a model is: one bank at a time, out of one block of the diff held in host memory, the
// ledger built from the banks that actually landed, and that ledger read back and verified before the tool says a
// word about success.  --dry-run answers with the shape and the base's digest and writes nothing, which is how a
// desk checks a plan before 128 MiB at a time of the working drive is spent on it.
int do_encode_delta(const std::string& path, bool dry) {
    std::string err, text;
    if (!read_whole(path, text, err)) return no("the plan cannot be read", err, 2);

    cut128::DeltaPlan plan;
    if (!plan.from_json(text, err)) return no("the delta plan is refused", err, 3);
    if (!plan.check(err)) return no("the delta plan is refused", err, 3);

    // The shape and the digest are asked before a byte is written: a plan that cannot say how wide its rows are, or
    // cannot find the base it adds onto, is refused while the desk is still whole.
    std::string diff_file;
    if (!book::resolve_knob(plan.diff.path_knob, diff_file, err)) return no("the plan's diff knob", err, 4);
    if (!cut128::input_guard(diff_file, "the diff a delta is cut from", err))
        return no("the diff is not ready to be cut", err, 4);
    cut128::DeltaShape shape;
    if (!cut128::delta_shape(plan, diff_file, shape, err)) return no("the delta does not fit one bank", err, 4);
    std::string digest;
    if (!cut128::base_digest(plan.base, digest, err)) return no("the base this delta adds onto", err, 4);

    if (dry) {
        say("would cut " + std::to_string(plan.diff.count) + " rows of " + plan.model_id + " into " +
            std::to_string(shape.banks) + " banks (" + std::to_string(shape.row_bytes) + " bytes a row, " +
            plan.format_tag + ", tenant " + plan.payload_class_name + ")");
        say("would write the banks under " + plan.out_knob + " and the ledger at " + plan.manifest.path);
        say("the base folds to " + digest);
        return 0;
    }

    std::string out_dir;
    if (!book::resolve_knob(plan.out_knob, out_dir, err)) return no("the plan's out knob", err, 5);
    if (!mkdir_p(out_dir, err)) return no("the bank directory", err, 5);

    say("cutting " + std::to_string(plan.diff.count) + " rows of " + plan.model_id + " into " +
        std::to_string(shape.banks) + " banks (" + std::to_string(shape.row_bytes) + " bytes a row, " +
        plan.format_tag + ", tenant " + plan.payload_class_name + ")");

    std::vector<cut128::Bank> banks;
    cut128::DeltaShape cut_shape;
    std::string cut_digest;
    if (!cut128::encode_delta(plan, out_dir, banks, cut_digest, cut_shape, err)) return no("the delta stopped", err, 6);
    if (cut_digest != digest) {
        return no("the base moved while the delta was cut: it said " + digest + " before and " + cut_digest + " now",
                  "", 6);
    }

    tier::Manifest man;
    if (!cut128::delta_ledger(plan, banks, man, err)) return no("the ledger will not stand", err, 7);
    if (!mkdir_for(plan.manifest.path, err)) return no("the ledger directory", err, 7);
    if (!tier::write_manifest(plan.manifest.path, man, err)) return no("the ledger cannot be written", err, 7);
    tier::Manifest back;
    if (!tier::load_manifest(plan.manifest.path, back, err)) return no("the ledger will not read back", err, 8);
    std::size_t seen_banks = 0, seen_rows = 0;
    if (!cut128::verify_ledger(back, &seen_banks, &seen_rows, err)) return no("the ledger does not answer", err, 8);

    say("the ledger answers at " + plan.manifest.path + ", " + std::to_string(seen_banks) + " banks and " +
        std::to_string(seen_rows) + " rows over the base " + digest);
    return 0;
}

// ------------------------------------------------------------------ promote
int do_promote(const std::string& src, const std::string& dst, const std::string& name,
              const std::string& tier_word) {
    unsigned char src_tier = (unsigned char) tier::TierHdd;
    if (!tier::tier_from_name(tier_word, src_tier)) {
        return no("a promote names the tier " + tier_word + ", and there are only hdd and nvme", "", 2);
    }
    std::string err;
    if (!mkdir_p(dst, err)) return no("the landing directory", err, 5);

    cut128::PromoteIn in;
    in.src_path = src;
    in.dst_dir = dst;
    in.name = name.empty() ? leaf_of(src) : name;
    in.src_tier = src_tier;

    cut128::Promoted got;
    if (!cut128::promote_copy(in, got, err)) return no("the copy did not land", err, 6);
    char crc[32] = {0};
    std::snprintf(crc, sizeof(crc), "0x%016llx", got.crc64);
    say("promoted " + src + " onto " + got.path + " (" + std::to_string(got.size) + " bytes, crc64 " + crc +
        " folded twice; the archive keeps its original)");
    return 0;
}

// ------------------------------------------------------------------ verify
int do_verify(const std::string& path) {
    std::string err;
    tier::Manifest man;
    if (!tier::load_manifest(path, man, err)) return no("the ledger will not read", err, 2);
    std::size_t banks = 0, rows = 0;
    if (!cut128::verify_ledger(man, &banks, &rows, err)) return no("the ledger does not answer", err, 6);
    say("the ledger at " + path + " answers: " + man.model_id + " (" + man.family + ", " + man.quant + "), " +
        std::to_string(banks) + " banks of " + std::to_string(rows) + " rows, cut " + man.split.generated_at +
        " by " + man.split.tool_version);
    return 0;
}

// ------------------------------------------------------------------ catalog
int do_catalog(const std::string& path) {
    std::string err;
    tier::Manifest man;
    if (!tier::load_manifest(path, man, err)) return no("the ledger will not read", err, 2);

    say("catalog of " + man.model_id + " (" + man.family + ", " + man.quant + "), " +
        std::to_string(man.assets.size()) + " lines under " + man.nvme_knob + " and " + man.hdd_knob);
    std::size_t on_nvme = 0, on_hdd = 0, originals = 0;
    for (std::size_t k = 0; k < man.assets.size(); ++k) {
        const tier::Asset& a = man.assets[k];
        const bool hdd = (a.tier_hint == "hdd");
        if (hdd) ++on_hdd; else ++on_nvme;
        if (a.is_gguf()) ++originals;

        // The two questions the hot path asks of this line, answered the way the gate answers them.
        std::string why;
        const bool decode = tier::route_allows(tier::RouteDecodeHot, hdd ? tier::TierHdd : tier::TierNvme, true, why);
        std::string blocked;
        if (!decode) blocked = " -- the hot path is refused until it is promoted";
        say("  " + a.tier_hint + " " + bankcls::name_of(a.payload_class) + " " + a.format_tag + " " +
            std::to_string(a.size) + " bytes " + (a.is_gguf() ? "original" : "bank") +
            (a.resident_default ? " resident" : " on demand") + " " + a.path_knob + blocked);
    }
    say(std::to_string(on_nvme) + " lines on the working drive, " + std::to_string(on_hdd) + " still on the archive, " +
        std::to_string(originals) + " of them originals an L5 -> L4 promote has not answered yet");
    return 0;
}

void usage() {
    std::printf(
        "fnx bank_split -- the L5 -> L4 tool for 128 MiB banks (src/bank_split.hpp)\n"
        "  split <plan.json> [--dry-run]   cut the banks and write + verify the ledger\n"
        "  encode-delta <plan.json> [--dry-run]  cut one bank of a difference onto the base it names\n"
        "  promote <src> <dst-dir> [leaf]  one copy up from the archive, folded twice (--tier hdd|nvme)\n"
        "  verify <manifest>               prove every bank the ledger names is still what it was\n"
        "  catalog <manifest>             list the catalogue and what the hot path may touch\n"
        "A plan's ${NAME} knobs and an asset's ${NAME}/relative paths are read from the environment.\n");
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        usage();
        return 2;
    }
    const std::string what = argv[1];
    if (what == "split") {
        bool dry = false;
        std::string plan_path;
        for (int k = 2; k < argc; ++k) {
            const std::string a = argv[k];
            if (a == "--dry-run")
                dry = true;
            else if (!plan_path.empty())
                return no("split takes one plan and one --dry-run, and a second " + a + " arrived", "", 2);
            else
                plan_path = a;
        }
        if (plan_path.empty()) {
            usage();
            return 2;
        }
        return do_split(plan_path, dry);
    }
    if (what == "encode-delta") {
        bool dry = false;
        std::string plan_path;
        for (int k = 2; k < argc; ++k) {
            const std::string a = argv[k];
            if (a == "--dry-run")
                dry = true;
            else if (!plan_path.empty())
                return no("encode-delta takes one plan and one --dry-run, and a second " + a + " arrived", "", 2);
            else
                plan_path = a;
        }
        if (plan_path.empty()) {
            usage();
            return 2;
        }
        return do_encode_delta(plan_path, dry);
    }
    if (what == "promote") {
        std::string tier_word = "hdd";
        std::vector<std::string> rest;
        for (int k = 2; k < argc; ++k) {
            const std::string a = argv[k];
            if (a == "--tier") {
                if (k + 1 >= argc) return no("--tier wants hdd or nvme", "", 2);
                tier_word = argv[++k];
            } else {
                rest.push_back(a);
            }
        }
        if (rest.empty() || rest.size() > 2 || rest[0].empty()) {
            usage();
            return 2;
        }
        std::string dst = ".";
        if (rest.size() == 2) {
            dst = rest[1];
        } else {
            // One argument means the destination directory is the caller's: say so rather than guessing.
            dst = ".";
        }
        if (rest.size() == 1) {
            std::printf("fnx bank_split: one argument names only the source, so the copy lands in ./%s\n",
                        leaf_of(rest[0]).c_str());
        }
        return do_promote(rest[0], dst, rest.size() == 2 ? "" : "", tier_word);
    }
    if (what == "verify" || what == "catalog") {
        if (argc != 3 || std::strlen(argv[2]) == 0) {
            usage();
            return 2;
        }
        return (what == "verify") ? do_verify(argv[2]) : do_catalog(argv[2]);
    }
    say("this tool does not answer to " + what);
    usage();
    return 2;
}
