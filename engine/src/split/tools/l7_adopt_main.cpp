//  l7_adopt: put a mother fingerprint and a bank's model_id through the Step 7a stamp contract.
//
//  A desk tool and a Gate C handle, not a ctest (the same seat tools/bank_split_main.cpp holds for Step 1): the
//  answer is `src/l7_adopt.hpp`'s, byte for byte, so a run that grades a stamp on the working drive grades the code
//  the engine will use rather than a Python paraphrase of it.
//
//      l7_adopt --mother-fp sha256:... --model-id X [--model-id Y:12+4] [--json-out f] [--shape 48 512]
//
//  Doors are the engine's: FNX_L7_ADOPT opens the one telemetry line this tool prints, FNX_L7_SIGNATURE_STRICT
//  decides whether an unreadable stamp is a refusal or a recorded pass, FNX_L7_MOTHER_FINGERPRINT is where the
//  mother comes from when --mother-fp is not given. Off is off: with the door shut the per-id answers still go to
//  stdout -- that is what a desk is for -- and the `fnx: l7adopt:` line does not exist.
//
//  A `:first+rows` suffix on an id grades the row claim beside it; without one, only the stamp is asked about.
//  Exit 0 when every asked bank was accepted, 1 when any was refused, 2 for a caller's own mistake.
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "../src/l7_adopt.hpp"

namespace l7 = fnx::l7adopt;

static void usage() {
    std::fprintf(stderr, "usage: l7_adopt --mother-fp FP | --no-mother [--shape NL NEXP] "
                         "[--model-id ID[:first+rows]]... [--json-out PATH]\n");
}

static std::string json_escape(const std::string& s) {
    std::string out;
    for (std::size_t i = 0; i < s.size(); ++i) {
        const char c = s[i];
        if (c == '"' || c == '\\') { out += '\\'; out += c; }
        else if (c == '\n') out += "\\n";
        else out += c;
    }
    return out;
}

int main(int argc, char** argv) {
    std::string mother, json_out;
    bool asked_no_mother = false;
    int nl = 0, nexp = 0;
    std::vector<std::string> ids;

    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--mother-fp" && i + 1 < argc) mother = argv[++i];
        else if (a == "--no-mother") asked_no_mother = true;
        else if (a == "--json-out" && i + 1 < argc) json_out = argv[++i];
        else if (a == "--shape" && i + 2 < argc) { nl = std::atoi(argv[++i]); nexp = std::atoi(argv[++i]); }
        else if (a == "--model-id" && i + 1 < argc) ids.push_back(argv[++i]);
        else if (a == "--help" || a == "-h") { usage(); return 0; }
        else { std::fprintf(stderr, "l7_adopt: I do not know the argument \"%s\"\n", a.c_str()); usage(); return 2; }
    }
    if (ids.empty()) {
        std::fprintf(stderr, "l7_adopt: nothing to ask: give me at least one --model-id\n");
        usage();
        return 2;
    }
    if (asked_no_mother && !mother.empty()) {
        std::fprintf(stderr, "l7_adopt: --no-mother and --mother-fp cannot both be true\n");
        return 2;
    }
    if (mother.empty() && !asked_no_mother) {
        if (const char* p = std::getenv("FNX_L7_MOTHER_FINGERPRINT")) mother = p;
    }

    const bool strict = l7::strict();
    const std::string mfp = mother;

    l7::Tally tally;
    int refused = 0;
    std::vector<std::string> lines;
    for (std::size_t k = 0; k < ids.size(); ++k) {
        std::string id = ids[k];
        unsigned long long first = 0, rows = 0;
        const std::size_t colon = id.rfind(':');
        if (colon != std::string::npos && colon + 1 < id.size()) {
            const std::string tail = id.substr(colon + 1);
            const std::size_t plus = tail.find('+');
            if (plus != std::string::npos) {
                const std::string fs = tail.substr(0, plus);
                const std::string rs = tail.substr(plus + 1);
                char* e1 = nullptr;
                char* e2 = nullptr;
                const long long f = std::strtoll(fs.c_str(), &e1, 10);
                const long long r = std::strtoll(rs.c_str(), &e2, 10);
                if (fs.empty() || rs.empty() || *e1 || *e2 || f < 0 || r <= 0) {
                    std::fprintf(stderr, "l7_adopt: \"%s\" is not a first+rows claim\n", tail.c_str());
                    return 2;
                }
                first = (unsigned long long) f;
                rows = (unsigned long long) r;
                id = id.substr(0, colon);
            }
        }
        const l7::Decision d = l7::verdict(id, mfp, strict, nl, nexp, first, rows);
        ++tally.seen;
        std::string line;
        if (d.accepted) {
            if (d.claim == l7::Native) ++tally.adopted_native;
            else ++tally.adopted_woven;
            if (d.loose) ++tally.recorded_loose;
            line = "accept " + id + " claim=" + l7::claim_word(d.claim) + " stamp=" +
                   (d.stamp.empty() ? std::string("none") : d.stamp) + (d.loose ? " loose=1" : "");
        } else {
            ++refused;
            if (d.claim == l7::WovenOther) ++tally.refused_other;
            else if (d.claim == l7::BadShape) ++tally.refused_shape;
            else if (d.claim == l7::Unsigned) ++tally.refused_unsigned;
            else if (!d.reason.empty() && d.reason.find("rows") != std::string::npos) ++tally.refused_rows;
            line = "refuse " + id + " claim=" + l7::claim_word(d.claim) + " reason=" + d.reason;
        }
        std::printf("%s\n", line.c_str());
        lines.push_back(line);
    }
    std::fflush(stdout);

    // The one line, and only the engine's door can open it.
    const std::string tele = l7::report(tally, "desk", mfp);
    if (!tele.empty()) {
        std::fprintf(stderr, "%s\n", tele.c_str());
        std::fflush(stderr);
    }

    if (!json_out.empty()) {
        std::string body = "{";
        body += "\"ok\":" + std::string(refused == 0 ? "true" : "false");
        body += ",\"armed\":" + std::string(l7::armed() ? "true" : "false");
        body += ",\"strict\":" + std::string(strict ? "true" : "false");
        std::string stamp, err;
        const bool have = l7::stamp_of(mfp, stamp, err);
        body += ",\"mother_stamp\":" + std::string(have ? "\"" + stamp + "\"" : "null");
        body += ",\"asked\":" + std::to_string(tally.seen);
        body += ",\"refused\":" + std::to_string(refused);
        body += ",\"tally\":{\"seen\":" + std::to_string(tally.seen) + ",\"adopted_native\":" +
                std::to_string(tally.adopted_native) + ",\"adopted_woven\":" + std::to_string(tally.adopted_woven) +
                ",\"refused_other\":" + std::to_string(tally.refused_other) + ",\"refused_shape\":" +
                std::to_string(tally.refused_shape) + ",\"refused_unsigned\":" +
                std::to_string(tally.refused_unsigned) + ",\"refused_rows\":" + std::to_string(tally.refused_rows) +
                ",\"recorded_loose\":" + std::to_string(tally.recorded_loose) + ",\"quarantined\":" +
                std::to_string(tally.quarantined) + "}";
        body += ",\"answers\":[";
        for (std::size_t k = 0; k < lines.size(); ++k) body += (k ? "," : "") + std::string("\"") +
                                                            json_escape(lines[k]) + "\"";
        body += "]}";
        std::FILE* fh = std::fopen(json_out.c_str(), "wb");
        if (!fh) {
            std::fprintf(stderr, "l7_adopt: cannot write %s\n", json_out.c_str());
            return 2;
        }
        std::fwrite(body.data(), 1, body.size(), fh);
        std::fputc('\n', fh);
        std::fclose(fh);
    }
    return refused == 0 ? 0 : 1;
}
