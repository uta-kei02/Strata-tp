#!/usr/bin/env python3
"""l8_contract.py -- the contracts Step 8b-1 has to land on, read off the code that enforces them.

Nothing here invents a format.  Each block says where the rule lives and refuses rather than guessing:

  * CRC-64 in the form the tier seals a bank with   `engine/src/split/src/bank128.hpp:124-155`
    (reflected polynomial 0xC96C5795D7870F42, with the XZ form's all-ones init and all-ones final xor).
    `crc64_xz(b"123456789")` answers the published 0x995dc9bbdf1939fa, which is what the C++ unit
    test checks before it trusts anything else in that header (`bank128.hpp:125-127`).
  * the `/api/expert-heat` answer                      `terminal/serve/expert_heat.py:24-41` (`parse`),
    `terminal/serve/server.py:10031-10037` (the route, and the 404 when the model saves no profile), and the
    same tally one write earlier for a split engine                `$FNX_ROUTE_FILE`
    (`engine/src/split/tools/sfnx.cpp:715-781`, `engine.cu:3500-3512`)
  * a naturalization ledger line                       `engine/src/split/src/l2_naturalize.hpp:131-158`
    (key whitelist, `(layer, expert)` twice refused) and the delta line beside it (`delta_fold.hpp:888`)
  * a plan / manifest / catalog vocabulary             `engine/src/split/src/bank_split.hpp` and
    `tier_catalog.hpp`, mirrored by the runner's own desk checker (`check_inputs.py:32-58`)
  * the seat name a crystal answers to                 `tools/l7_hints.py:1255-1425` (`weave_node`), which is
    `<base>-<node 16 hex>@mf<mother 16 hex>` (`tier_catalog.hpp:707-718` refuses a second ledger one name)
  * the reload the operator fires by hand              `engine/src/split/src/l4_reload.hpp:87-131` and
    `terminal/serve/server.py:10293-10320` (the `manifests` string, its 400, and the `:` separator)

Standard library only.  It never writes a file and never opens a socket.
"""
from __future__ import annotations

import json
import os
import re
import shlex
import struct

# ------------------------------------------------------------------ CRC-64 in the tier's form
#
# Reflected 0xC96C5795D7870F42, all-ones init, all-ones final xor (`bank128.hpp:134`), so folding a bank in
# pieces answers exactly what one pass over the whole bank does -- the streaming contract the 128 MiB reader
# relies on (`bank128.hpp:146-148`).  A wrong polynomial still "works" locally and disagrees with the ledger.
CRC64_POLY_REFLECTED = 0xC96C5795D7870F42
CRC64_CHECK_VALUE = "995dc9bbdf1939fa"      # crc64_xz(b"123456789"), bank128.hpp:125-127
_MASK64 = (1 << 64) - 1


def _crc64_table():
    table = []
    for i in range(256):
        c = i
        for _ in range(8):
            c = (CRC64_POLY_REFLECTED ^ (c >> 1)) if c & 1 else (c >> 1)
        table.append(c)
    return table


_CRC64_TABLE = _crc64_table()


def crc64_xz(data, seed=0):
    """The tier's running CRC-64: `seed` is what the previous call returned, and the first call passes 0.

    Byte for byte `bank128.hpp:150-155`: the two inversions are the init and the final xor, so a zero-length
    call hands back its seed unchanged."""
    crc = (~int(seed)) & _MASK64
    table = _CRC64_TABLE
    for b in data:
        crc = table[(crc ^ b) & 0xFF] ^ (crc >> 8)
    return (~crc) & _MASK64


def crc64_hex(data, seed=0):
    return "%016x" % crc64_xz(data, seed)


def crc64_file(path, chunk_bytes=1 << 20, limit=None):
    """A bank's CRC read in runs, never held: the same shape `bank128.hpp:146` promises for 128 MiB."""
    seed = 0
    seen = 0
    with open(path, "rb") as fh:
        while True:
            want = int(chunk_bytes)
            if limit is not None:
                want = min(want, int(limit) - seen)
                if want <= 0:
                    break
            block = fh.read(want)
            if not block:
                break
            seed = crc64_xz(block, seed)
            seen += len(block)
    return "%016x" % seed, seen


# ------------------------------------------------------------------ strict JSON, fail-closed
def load_json(path):
    """(document, reason).  A missing, unreadable or unparseable file is a reason, never a guess."""
    try:
        with open(path, encoding="utf-8") as fh:
            return json.load(fh), ""
    except OSError as exc:
        return None, "%s: cannot be read (%s)" % (path, exc.strerror or exc)
    except ValueError as exc:
        return None, "%s: not JSON (%s)" % (path, exc)


def dump_json(path, doc):
    """Write a small JSON document atomically, so a killed run never leaves a half ledger behind."""
    tmp = "%s.tmp.%d" % (path, os.getpid())
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(doc, fh, ensure_ascii=False, sort_keys=True)
        fh.write("\n")
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)
    return path


# ------------------------------------------------------------------ the ${NAME} mask
def expand_knob(value):
    """A ledger path with its `${NAME}` resolved the way the tier resolves it, and the reason it cannot be.

    `bank128.hpp:516-524` (`knob_shape`) accepts a value that is exactly `${NAME}`, and a ledger writes both that
    and `${NAME}/leaf` for a file inside a directory knob -- the mother's own asset is named that way in
    `plans/gatec-l47.manifest`.  Both spellings are read here.  An unset knob is a refusal, never a guess: guessing
    a path reads another model and reports it as this one (`bank128.hpp:527-546` `resolve_knob`)."""
    text = str(value or "")
    if not text:
        return None, "an empty path"
    if not text.startswith("${"):
        return text, ""
    end = text.find("}")
    if end <= 1:
        return None, "%s: a knob has to be ${NAME}, and this one names nothing" % text
    name = text[2:end]
    if not re.match(r"^[A-Za-z_][A-Za-z0-9_]*$", name):
        return None, "%s: a knob name is letters, digits and underscores only" % text
    rest = text[end + 1:]
    if rest and not rest.startswith("/"):
        return None, "%s: only a '/' may follow a ${NAME}" % text
    got = os.environ.get(name, "")
    if not got:
        return None, ("%s: ${%s} is not in the environment, and the tier reads a knob with getenv "
                      "(bank128.hpp:527-546)" % (text, name))
    return got + rest, ""


# ------------------------------------------------------------------ GET /api/expert-heat
HEAT_MAX_LAYERS = 512
HEAT_MAX_EXPERTS = 4096
HEAT_TOP_KEYS = ("layers", "experts", "ranked", "rank")


def parse_heat(doc):
    """(fields, reason) for one `/api/expert-heat` answer.

    The route answers 200 with `{configured, every_min, saved_at, layers, experts, ranked, rank}` once the model
    saves a profile, and 404 with `{error: {...}}` when it does not (`expert_heat.py:43-68`, `server.py:10031`).
    `rank` is `layers * experts` cells read row by row: the pair's place among the ranked pairs (0 = hottest) or
    -1 for a pair the file does not rank (`expert_heat.py:24-41`).  This reads the answer, not the `STRP` file:
    8b-1 asks the running engine and never re-derives a ranking of its own."""
    if not isinstance(doc, dict):
        return None, "the heat answer is not a JSON object"
    err = doc.get("error")
    if err:
        sentence = err.get("message") if isinstance(err, dict) else str(err)
        return None, "the engine refused the heat: %s" % (sentence or "no reason given")
    missing = [k for k in HEAT_TOP_KEYS if k not in doc]
    if missing:
        return None, "the heat answer has no %s key(s)" % ", ".join(missing)
    nl, ne, ranked, rank = doc["layers"], doc["experts"], doc["ranked"], doc["rank"]
    bad = []
    for name, val, ceiling in (("layers", nl, HEAT_MAX_LAYERS), ("experts", ne, HEAT_MAX_EXPERTS),
                               ("ranked", ranked, None)):
        if isinstance(val, bool) or not isinstance(val, int) or val <= 0:
            bad.append("%s=%r" % (name, val))
        elif ceiling is not None and val > ceiling:
            bad.append("%s=%r passes the %d ceiling (expert_heat.py:17-19)" % (name, val, ceiling))
    if not isinstance(rank, list) or len(rank) != (nl * ne if isinstance(nl, int) and isinstance(ne, int) else -1):
        bad.append("rank holds %s entries, not layers x experts"
                   % (len(rank) if isinstance(rank, list) else type(rank).__name__))
    if ranked is not None and isinstance(rank, list) and ranked > len(rank):
        bad.append("ranked=%r names more pairs than the answer carries" % (ranked,))
    if bad:
        return None, "the heat answer is not one this engine answered: " + "; ".join(bad)
    cells = []
    for idx, cell in enumerate(rank):
        if isinstance(cell, bool) or not isinstance(cell, int):
            return None, "rank[%d] is %r, not a rank" % (idx, cell)
        if cell < -1 or (ranked is not None and cell >= ranked):
            return None, "rank[%d]=%d is outside -1 .. ranked-1" % (idx, cell)
        cells.append(cell)
    return {"layers": nl, "experts": ne, "ranked": ranked, "rank": cells}, ""


def ranked_seats(fields):
    """Every ranked (layer, expert, rank) the answer carries, in the answer's own order."""
    nl, ne, rank = fields["layers"], fields["experts"], fields["rank"]
    out = []
    for layer in range(nl):
        for expert in range(ne):
            cell = rank[layer * ne + expert]
            if cell >= 0:
                out.append({"layer": layer, "expert": expert, "rank": cell})
    return out


# ------------------------------------------------------------------ FNX_ROUTE_FILE: the same tally, one step earlier
#
# The serve front end can answer `/api/expert-heat` only for a model that saves a placement profile, and a split
# engine has no such profile: `learned_profile_args` adds `--expert-profile-save` from the conf key alone
# (`terminal/serve/server_parts/engines.py:903-923`) while the split main's `parse_args` knows no such option
# (`engine/src/split/tools/sfnx.cpp:131-266`), so the engine dies at start instead of answering 404.  What the split
# engine does keep is the tally behind that profile: `Engine::route_counts()` answers
# `2 * block_count * expert_count` u32 cells laid out `[decode | prompt][layers][experts]`
# (`engine/src/split/src/engine.hpp:148`, `engine.cu:3500-3512`), and `save_routes()` writes exactly that vector to
# `$FNX_ROUTE_FILE` after every reply -- into `<path>.tmp` and then `rename`, so a reader between two replies never
# sees half a file (`sfnx.cpp:715-781`).  `FNX_ROUTE_ALPHA` defaults to 0, which leaves the file as this process's own
# tally (`sfnx.cpp:746-775`).  `check_route_env` refuses `FNX_ROUTE_COUNT=1` without a path before the model loads
# (`sfnx.cpp:1470-1474`).  So a routes file is the engine's own answer, one write before the profile would be.
ROUTE_PASS_BLOCK = 2          # decode, then prompt (engine.hpp:148)
ROUTE_ENTRY_BYTES = 4         # one u32 cell (sfnx.cpp:715-723 write_u32s)


def read_routes(path, layers, experts):
    """(cells, reason) for one `FNX_ROUTE_FILE`: layers x experts decode cells, then the same for prompt."""
    nl, ne = int(layers), int(experts)
    if not (0 < nl <= HEAT_MAX_LAYERS) or not (0 < ne <= HEAT_MAX_EXPERTS):
        return None, ("a routes tally needs a layer x expert shape inside 1..%d x 1..%d to be read at all, and this "
                      "asks for %r x %r" % (HEAT_MAX_LAYERS, HEAT_MAX_EXPERTS, layers, experts))
    want = ROUTE_PASS_BLOCK * nl * ne * ROUTE_ENTRY_BYTES
    try:
        with open(path, "rb") as fh:
            raw = fh.read()
    except OSError as exc:
        return None, "cannot read the routes tally %s: %s" % (path, exc.strerror or exc)
    if len(raw) != want:
        return None, ("%s holds %d bytes, not the %d a %d x %d model's tally is (%d passes x %d cells x %d bytes): "
                      "a tally of another shape is nobody's heat"
                      % (path, len(raw), want, nl, ne, ROUTE_PASS_BLOCK, nl * ne, ROUTE_ENTRY_BYTES))
    return list(struct.unpack("<%dI" % (ROUTE_PASS_BLOCK * nl * ne), raw)), ""


def heat_from_routes(cells, layers, experts, source=""):
    """The routes cells as an `/api/expert-heat` shaped answer, so one picker reads either.

    A decode pick and a prompt pick are the same row read, so they add up to one heat per pair.  The pairs with picks
    get ranks 0.. hottest first, and a tie falls on (layer, expert) so the same tally always answers the same ranks.
    A pair the router never picked stays -1, which is what `parse_heat` calls a pair the engine did not place -- and
    the tally itself rides along under `counts` so a before / after pair can report the numbers, not only the places."""
    nl, ne = int(layers), int(experts)
    if cells is None:
        return None, "there are no routes cells to rank"
    if len(cells) != ROUTE_PASS_BLOCK * nl * ne:
        return None, ("a routes tally has to carry %d cells for a %d x %d model and this carries %d"
                      % (ROUTE_PASS_BLOCK * nl * ne, nl, ne, len(cells)))
    picked = []
    for layer in range(nl):
        for expert in range(ne):
            here = int(cells[layer * ne + expert]) + int(cells[nl * ne + layer * ne + expert])
            if here > 0:
                picked.append((-here, layer, expert, here))
    if not picked:
        return None, ("the routes tally answers no pick at all: nothing has reached the router since the engine "
                      "started, so there is no heat to read")
    picked.sort()
    rank = [-1] * (nl * ne)
    counts = [0] * (nl * ne)
    for place, (_neg, layer, expert, here) in enumerate(picked):
        rank[layer * ne + expert] = place
        counts[layer * ne + expert] = here
    return {"configured": True, "source": source or "routes", "layers": nl, "experts": ne,
            "ranked": len(picked), "rank": rank, "counts": counts}, ""


# ------------------------------------------------------------------ (layer, expert) -> the mother's row
def row_of(layer, expert, experts_per_layer):
    """The mother's flat row for one seat: `layer * experts + expert` (`tools/l7_distill.py:1134`).

    A ledger that names a different row for the same seat does not describe this mother's payload, and
    `bank_split` would cut it onto somebody else's bytes."""
    nl_ne = int(experts_per_layer)
    if nl_ne <= 0:
        raise ValueError("experts per layer has to be positive to number a row")
    if int(layer) < 0:
        raise ValueError("a row cannot start below layer 0, and this one names layer %d" % int(layer))
    if not (0 <= int(expert) < nl_ne):
        raise ValueError("expert %d is not inside 0 .. %d of a layer with %d experts"
                         % (int(expert), nl_ne - 1, nl_ne))
    return int(layer) * nl_ne + int(expert)


# ------------------------------------------------------------------ the naturalization ledger
# l2_naturalize.hpp:143-158 accepts exactly these keys and refuses any other, and refuses one seat twice
# (:182-189).  The tag must be in the bank128 dictionary (bank128.hpp:71-79 -> check_inputs.py:56-57).
GRADUATES_KEYS = {"layer", "expert", "row", "gen", "crc64", "seat", "organ", "quant", "gate", "bank", "base", "tag"}
FORMAT_TAGS = {"RAW", "GGUF_ROW", "SAFETENSORS_TENSOR", "LOWRANK_DELTA", "ACTIVE_CHAN_DELTA",
               "BITPLANE_SLICE", "AUDIO_FRAME"}
DELTA_TAGS = {"LOWRANK_DELTA", "ACTIVE_CHAN_DELTA", "BITPLANE_SLICE"}


def graduates_line(row):
    """One ledger line for one seat, in the order the runner's own ledgers use.

    `bank=` and `row=` are required (`engine.cu:1981-1986`), `crc64=` is the `.idx` row's own value
    (`engine.cu:2024-2031`), and `quant=` is left out because a cut row carries no quant name
    (`engine.cu:2036-2041`, `make_graduates.py:4-5`)."""
    if row.get("quant") is None:
        row = dict(row)
        row.pop("quant", None)
    missing = [k for k in ("layer", "expert", "bank") if row.get(k) in (None, "")]
    if missing:
        raise ValueError("a naturalization record names no %s" % ", ".join(missing))
    parts = ["layer=%d" % int(row["layer"]), "expert=%d" % int(row["expert"])]
    for key, is_int in (("row", True), ("organ", False), ("gen", True), ("crc64", False),
                        ("seat", True), ("gate", False), ("bank", False), ("base", False), ("tag", False)):
        val = row.get(key)
        if val in (None, ""):
            continue
        parts.append("%s=%d" % (key, int(val)) if is_int else "%s=%s" % (key, val))
    return " ".join(parts)


def check_graduates(text, source="<ledger>"):
    """Read a ledger back with the engine's own whitelist.  (records, errors) -- errors never empty-safe."""
    records, errors, seen = [], [], set()
    for ln, raw in enumerate(str(text).splitlines(), 1):
        line = raw.split("#", 1)[0].strip()
        if not line:
            continue
        pairs = {}
        for kv in line.split():
            if "=" not in kv:
                errors.append("%s:%d is not key=value: %s" % (source, ln, kv))
                pairs = None
                break
            key, val = kv.split("=", 1)
            if key not in GRADUATES_KEYS:
                errors.append("%s:%d names a key the engine does not know: %s" % (source, ln, key))
                pairs = None
                break
            if key in pairs:
                errors.append("%s:%d names %s twice" % (source, ln, key))
                pairs = None
                break
            pairs[key] = val
        if pairs is None:
            continue
        if "layer" not in pairs or "expert" not in pairs:
            errors.append("%s:%d names no layer and expert" % (source, ln))
            continue
        try:
            seat = (int(pairs["layer"]), int(pairs["expert"]))
        except ValueError:
            errors.append("%s:%d names layer or expert as something not a number" % (source, ln))
            continue
        if seat in seen:
            errors.append("%s:%d is layer %d expert %d again" % (source, ln, seat[0], seat[1]))
            continue
        seen.add(seat)
        tag = pairs.get("tag")
        if tag and tag not in FORMAT_TAGS:
            errors.append("%s:%d names a format_tag outside the bank128 dictionary: %s" % (source, ln, tag))
            continue
        if tag in DELTA_TAGS and not pairs.get("base"):
            errors.append("%s:%d is a %s with no base= under it (engine.cu:2574 refuses an organ whose base is "
                          "empty)" % (source, ln, tag))
            continue
        records.append({"line": ln, "raw": line, "pairs": pairs, "layer": seat[0], "expert": seat[1]})
    return records, errors


# ------------------------------------------------------------------ the plan / ledger vocabulary
# Mirrors the runner's desk checker, which mirrors the C++ whitelist: check_inputs.py:32-58 against
# bank_split.hpp:1128-1130 / :1017 / :1063-1065 / :938 / :899 and tier_catalog.hpp:543 / :503-504.
PLAN_KEYS = {"model_id", "family", "payload_class", "format_tag", "dirty", "rows_per_bank_max",
             "first_bank_index", "out_knob", "asset_prefix", "source", "manifest", "flat", "groups", "row_base"}
SOURCE_KEYS = {"file_format", "path_knob", "payload_off", "payload_bytes", "dtype"}
MANIFEST_KEYS = {"path", "nvme_knob", "hdd_knob", "quant", "arch_note", "generated_at", "tool_version",
                 "include_original", "original_knob", "original_tier", "original_resident"}
GROUP_KEYS = {"first_row", "ff0", "ff1", "dn_block", "dn_type_bytes", "min_experts", "gate", "up", "down"}
TENSOR_KEYS = {"off", "bytes", "type", "ne0", "ne1", "ne2", "row_bytes"}
DELTA_PLAN_KEYS = {"model_id", "family", "payload_class", "format_tag", "dirty", "rows_per_bank_max",
                   "first_bank_index", "out_knob", "asset_prefix", "rank", "plane_index", "scale", "quant",
                   "base", "diff", "manifest", "row_base"}
LEDGER_KEYS = {"model_id", "family", "quant", "arch_note", "assets", "tiers", "split"}
ASSET_KEYS = {"path_knob", "idx_knob", "tier_hint", "payload_class", "format_tag", "size", "mtime_ns",
              "payload_crc64", "resident_default", "row_base"}
FAMILIES = {"qwen", "gpt_oss", "dense", "sdxl_core", "unknown"}
CLASSES = {"FREE", "TEACHER_RO", "IMG_CORE_RO", "AUDIO_CORE_RO", "DISTILL_RW", "COLD_STREAM", "L2_COLD", "L2_HOT"}
FILE_FORMATS = {"gguf", "safetensors"}
TIERS = {"nvme", "hdd"}


def _unknown(what, doc, allowed, errors):
    if not isinstance(doc, dict):
        errors.append("%s is not an object" % what)
        return
    extra = sorted(set(doc) - set(allowed))
    if extra:
        errors.append("%s names key(s) the implementation whitelist does not have: %s" % (what, ", ".join(extra)))


def check_plan(plan):
    """A cut plan against the plan whitelist.  [] means the vocabulary agrees; anything else is a refusal reason."""
    errors = []
    _unknown("plan", plan, PLAN_KEYS | DELTA_PLAN_KEYS, errors)
    if not isinstance(plan, dict):
        return ["plan is not an object"]
    if plan.get("family") not in FAMILIES:
        errors.append("family=%r is not one the tier names (%s)" % (plan.get("family"), ", ".join(sorted(FAMILIES))))
    if plan.get("payload_class") not in CLASSES:
        errors.append("payload_class=%r is not one the tier names" % (plan.get("payload_class"),))
    elif plan.get("payload_class") == "FREE":
        errors.append("payload_class=FREE is the seat an empty bank holds, not a tenant a cut may be sealed on "
                      "(bank_split.hpp:409-411)")
    if plan.get("format_tag") not in FORMAT_TAGS:
        errors.append("format_tag=%r is not one the bank128 dictionary has" % (plan.get("format_tag"),))
    if "source" in plan:
        _unknown("plan.source", plan["source"], SOURCE_KEYS, errors)
        src = plan["source"] or {}
        if src.get("file_format") not in FILE_FORMATS:
            errors.append("source.file_format=%r is not a framing the reader speaks" % (src.get("file_format"),))
        knob = str(src.get("path_knob") or "")
        if not (knob.startswith("${") and knob.endswith("}") and knob.count("${") == 1):
            errors.append("source.path_knob must be exactly one ${NAME} (bank128.hpp:516, bank_split.hpp:418): %r"
                          % knob)
    if "manifest" in plan:
        _unknown("plan.manifest", plan["manifest"], MANIFEST_KEYS, errors)
    for idx, group in enumerate(plan.get("groups") or []):
        _unknown("plan.groups[%d]" % idx, group, GROUP_KEYS, errors)
        if not isinstance(group, dict):
            continue
        for which in ("gate", "up", "down"):
            if which in group:
                _unknown("plan.groups[%d].%s" % (idx, which), group[which], TENSOR_KEYS, errors)
    if "diff" in plan:
        _unknown("plan.diff", plan["diff"], {"file_format", "path_knob", "payload_off", "first_row", "count",
                                             "elems_per_row"}, errors)
    if "base" in plan:
        _unknown("plan.base", plan["base"], {"path_knob", "idx_knob", "payload_off", "row_bytes", "first_row",
                                             "count", "dtype"}, errors)
    return errors


def check_ledger(ledger):
    """A written `.manifest` against the catalog whitelist (tier_catalog.hpp:503-504 / :543)."""
    if not isinstance(ledger, dict):
        return ["the ledger is not an object"]
    errors = []
    _unknown("ledger", ledger, LEDGER_KEYS, errors)
    for idx, asset in enumerate(ledger.get("assets") or []):
        _unknown("ledger.assets[%d]" % idx, asset, ASSET_KEYS, errors)
        if not isinstance(asset, dict):
            continue
        if asset.get("tier_hint") not in TIERS:
            errors.append("ledger.assets[%d].tier_hint=%r is not nvme or hdd" % (idx, asset.get("tier_hint")))
        if asset.get("payload_class") not in CLASSES:
            errors.append("ledger.assets[%d].payload_class=%r is not one the tier names"
                          % (idx, asset.get("payload_class")))
        if asset.get("format_tag") not in FORMAT_TAGS:
            errors.append("ledger.assets[%d].format_tag=%r is not one the bank128 dictionary has"
                          % (idx, asset.get("format_tag")))
    for name, tier in (ledger.get("tiers") or {}).items():
        if name not in TIERS:
            errors.append("ledger.tiers names a tier the reader does not have: %s" % name)
        _unknown("ledger.tiers.%s" % name, tier, {"path_knob"}, errors)
    return errors


# ------------------------------------------------------------------ the read-only promise
def snapshot_paths(paths):
    """(dev, ino, size, mtime_ns) for every path, read before a run touches anything.

    The mother's own file is never opened for writing by 8b-1, so an inode, size or mtime move is a bug in this
    tool rather than a fact about the drive -- and the way a Python paraphrase of a C++ writer usually shows up."""
    out = {}
    for path in paths:
        if not path:
            continue
        try:
            st = os.stat(path)
        except OSError as exc:
            out[str(path)] = None
            continue
        out[str(path)] = {"dev": st.st_dev, "ino": st.st_ino, "size": st.st_size, "mtime_ns": st.st_mtime_ns}
    return out


def verify_unchanged(before, after=None):
    """[] when every path still answers what it did.  Anything else says which fact moved."""
    after = snapshot_paths(list(before)) if after is None else after
    problems = []
    for path, was in before.items():
        now = after.get(path)
        if was is None and now is None:
            continue
        if was is None or now is None:
            problems.append("%s: %s -> %s" % (path, "absent" if was is None else "present",
                                              "absent" if now is None else "present"))
            continue
        for key in ("dev", "ino", "size", "mtime_ns"):
            if was[key] != now[key]:
                problems.append("%s: %s moved %s -> %s" % (path, key, was[key], now[key]))
    return problems


# ------------------------------------------------------------------ the answer's own health
_MOJIBAKE = "\ufffd"
_NAN_WORD = re.compile(r"\b(?:nan|inf|infinity)\b", re.I)


def text_health(text):
    """Counters the Gate C sanity line counts, in the same shape: mojibake, non-ASCII, control, NaN words.

    8b-1 re-reads these numbers rather than trusting a model's prose: a crystal that broke the decode shows up
    here before it shows up in a diff of wording.

    "the same shape" is the runner's own test, not a substring count: `run_gatec_step1.sh:1392` and `:1545` ask
    `re.search(r"\b(nan|inf|infinity)\b", ..., re.I)`.  Counting bare substrings called the ordinary English
    sentence "...a byte is a unit of digital **inf**ormation..." one NaN word, and the Gate refused a general
    conversation that had nothing wrong with it (run/20261228-104405: `s8b1_general_baseline` pass@1 1.0 / 破綻 0,
    gate refusal "mojibake 0, control 0, NaN words 1")."""
    body = text if isinstance(text, str) else ""
    control = sum(1 for ch in body if ord(ch) < 0x20 and ch not in "\t\n\r")
    non_ascii = sum(1 for ch in body if ord(ch) >= 0x80)
    return {"chars": len(body), "replacement": body.count(_MOJIBAKE), "non_ascii": non_ascii,
            "control": control, "nan_words": len(_NAN_WORD.findall(body))}


def first_primes(count):
    """The first `count` primes, ascending -- the same enumeration the runner's sanity prompt asks for
    (`logs/tmp/gatec_step1/run_gatec_step1.sh:451`)."""
    want, cand = [], 2
    while len(want) < int(count):
        if all(cand % p for p in range(2, int(cand ** 0.5) + 1)):
            want.append(cand)
        cand += 1
    return want


def is_prime_prefix(values, count):
    """True when `values` is the first `count` primes in order, from the very first number."""
    want = first_primes(count)
    got = [int(v) for v in values] if isinstance(values, list) else []
    return got == want


def number_list(text):
    """The integers an answer enumerates, in order.  Non-numbers end the run rather than being skipped."""
    out = []
    for token in re.split(r"[,\s;]+", str(text or "")):
        token = token.strip()
        if not token:
            continue
        if re.fullmatch(r"-?\d+", token):
            out.append(int(token))
            continue
        break
    return out


# ------------------------------------------------------------------ the reload the human fires
def reload_request(manifests, timeout_s=None):
    """The body `POST /v1/l4/catalog/reload` accepts, and the reason it would not.

    `manifests` is a `:`-separated list of ledger paths with no spaces, or null for "the ledgers this process
    started with" (`server.py:10295-10305`).  A different list only lands when the engine booted with
    `FNX_L4_CATALOG_RELOAD_ALLOW_LIST=1`; otherwise the reload is refused with both lists quoted
    (`l4_reload.hpp:126-131`)."""
    asked = "" if manifests is None else str(manifests).strip()
    if any(ch.isspace() for ch in asked):
        return None, "manifests: a ':' separated list of ledger paths, with no spaces"
    body = {"manifests": asked if asked else None}
    if timeout_s is not None:
        try:
            value = float(timeout_s)
        except (TypeError, ValueError):
            return None, "timeout_s: seconds, 0 or more, or null"
        if value < 0:
            return None, "timeout_s: seconds, 0 or more, or null"
        body["timeout_s"] = value
    return body, ""


def republish_command(base_url, manifests, timeout_s=None):
    """The one command a human runs by hand.  Nothing in 8b-1 fires it itself.

    The body is quoted for the shell: a ledger list is one long word, and `-d {"manifests": "a:b"}` survives a
    paste as `-d {manifests: a:b}`, which the reader refuses (`server.py:10293-10305`)."""
    body, why = reload_request(manifests, timeout_s)
    if body is None:
        raise ValueError(why)
    url = str(base_url or "").rstrip("/") + "/v1/l4/catalog/reload"
    return 'curl -sS -X POST "%s" -H "Content-Type: application/json" -d %s' % (
        url, shlex.quote(json.dumps(body, sort_keys=True)))


def read_catalog_list(path):
    """The `:`-separated ledger list a run boots with, or (None, reason)."""
    try:
        with open(path, encoding="utf-8") as fh:
            text = fh.read()
    except OSError as exc:
        return None, "%s: cannot be read (%s)" % (path, exc.strerror or exc)
    items = [one for one in text.strip().split(":") if one.strip()]
    return [one.strip() for one in items], ""
