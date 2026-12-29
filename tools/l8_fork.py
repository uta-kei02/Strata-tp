#!/usr/bin/env python3
"""l8_fork.py -- Stage 3 of Step 8b-1: fork one mother seat at alpha = 0 and crystallize it as the tier cuts.

    python3 tools/l8_fork.py --seats seats.json --mother-gguf M-00001-of-00002.gguf --mother-hint M.json \
            --out-dir DIR [--alpha 0] [--prior prior.jsonl] [--bank-split bank_split] [--l7-adopt l7_adopt] \
            [--out-knob '${DIR}'] [--staging-knob '${STAGING}'] [--nvme-knob '${DIR}'] [--hdd-knob '${HDD}'] \
            [--model-id-base l8fork] [--graduates-out grad.manifest] [--dry-run]

The rule this stage exists to keep is `cold_clone_rw.py:7-13`'s: a fork starts as an identity, `alpha = 0`, so
the first crystal answers exactly what the mother answered and the whole route -- staging GGUF, `bank_split
split`, `.bank128` + `.idx`, the naturalization line, the `@mf` seat, `l7_adopt`'s verdict -- can be proven
before anything is asked to learn.  With `--alpha 0` (the default) no arithmetic happens at all: the mother's
own expert bytes are copied, so the crystal row is byte-identical to the mother's row by construction, and
`identity_rows` says so after the cut by recomputing each row's CRC-64 and comparing it with the source bytes.

Reading the mother: the GGUF header once and one contiguous slice per expert block, the expert axis last
(`tools/l7_distill.py:706-711`), under a read budget.  The mother's file is never opened for writing, and its
inode, size and mtime are re-read after the cut -- a move there is a bug in this tool, not a fact about the
drive (`l8_contract.snapshot_paths`).

A mother split into shards is one mother: a `-NNNNN-of-NNNNN.gguf` leaf resolves every sibling that sits beside it
(`tools/l7_hints.py:148` `shard_set`), and each shard declares the tensors it holds at file-relative offsets --
measured on the mother this pilot forks (`...-IQ3_S-00001-of-00002.gguf`): shard 1 declares all 1,223 tensors,
including every `blk.0..47.ffn_gate_exps.weight`, and shard 2 declares only `per_layer_token_embd.weight`, and
neither carries a cumulative offset.  So a seat's home is the shard that names it, and heat does not ask which
shard that is.  A single-file mother answers exactly the bytes it always answered.

A blend (`--alpha` above zero) needs the prior the donor answered for that seat; without one this stage refuses
and names Stage 8b-2, because inventing floats here would put maths in the tool that no teacher signed.  What
the current engine cannot observe at all -- the `h_pre` / `h_post` taps `xmoe_rw` distills against -- is
recorded in the design (docs/step8_zeroboot_cluster_prefetch_and_coding_design.md 4.3 G1) and is the first
thing 8b-2 has to add; 8b-1 stays black-box.

Everything fails closed: no seat table, no mother, a shape that disagrees, a non-contiguous run named as one
group, a refused `bank_split`, or a row whose CRC moved, and no ledger line is written.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re
import hashlib
import shutil
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import l7_distill as ld  # noqa: E402
import l7_hints as lh  # noqa: E402
import l8_contract as kc  # noqa: E402

STAGE = "8b-1.fork"
DEFAULT_ROWS_PER_BANK = 50            # the gatec cut's own row count (plans/gatec-l47.manifest split.rows_per_bank_max)
SCRATCH_PREFIX = "l8fork-scratch-"   # where a --dry-run lays out a staging file it then removes
DEFAULT_TIMEOUT_S = 900.0
LEDGER_SUFFIX = ld.LEDGER_SUFFIX
TENSOR_WHICH = ("gate", "up", "down")


def require_exported(knob, what):
    """A `${NAME}` this tool writes into a document it does not itself resolve, like the plan's `hdd_knob`.

    `require_knob` insists a knob names the place the run is working; the HDD tier is not written here, it is only
    named -- and named to somebody who reads the ledger back at boot.  `check_inputs.py` refuses exactly this
    (`logs/tmp/gatec_step1/check_inputs.py`, "names a knob this run does not export"), so a run that left the HDD
    tier unanswered would hand the gate a document the harness cannot read."""
    import re
    knob = str(knob or "")
    if not re.match(r"^\$\{[A-Za-z_][A-Za-z0-9_]*\}$", knob):
        raise SystemExit("%s has to be exactly ${NAME}, and this one is %s" % (what, knob or "(empty)"))
    if not os.environ.get(knob[2:-1], ""):
        raise SystemExit("%s is ${%s}, which the environment does not answer: the tier reads a knob with getenv "
                         "(bank128.hpp:1093-1108), so a ledger written now could not be resolved later"
                         % (what, knob[2:-1]))
    return knob


def mother_arch_namespace(hint):
    return str(((hint or {}).get("identity") or {}).get("arch_namespace") or "")


SHARD_LEAF = re.compile(r"^(.*)-(\d+)-of-(\d+)\.gguf$", re.IGNORECASE)


def resolve_mother_shards(path):
    """Every shard of one mother, sorted, or the file itself when it is not a shard leaf.

    The name is the contract, exactly as `tools/l7_hints.py:148` treats it: `N-of-M` promises M leaves in the same
    directory, and `shard_set` refuses half a model rather than teach a bridge half a model.  Nothing is guessed
    from sizes -- a sibling the name promises and the drive does not answer is a refusal, not a fallback.
    """
    here = os.path.abspath(str(path))
    one = SHARD_LEAF.match(os.path.basename(here))
    if not one:
        return [here]
    prefix, index, total = one.group(1), one.group(2), one.group(3)
    pattern = os.path.join(os.path.dirname(here), "%s-*-of-%s.gguf" % (prefix, total))
    try:
        hits = [os.path.abspath(sibling) for sibling in lh.shard_set(pattern)]
    except (IOError, OSError) as exc:
        # `shard_set` says how many it found; name the leaves that are missing, because "half a model" is only
        # half the sentence an operator needs at 3 a.m.
        width = len(index)
        found = set(os.path.basename(one_hit) for one_hit in glob.glob(pattern))
        missing = ["%s-%0*d-of-%s.gguf" % (prefix, width, k, total) for k in range(1, int(total) + 1)
                   if "%s-%0*d-of-%s.gguf" % (prefix, width, k, total) not in found]
        raise IOError("%s: %s%s" % (path, exc, (" -- missing %s" % ", ".join(missing)) if missing else ""))
    if here not in hits:
        raise IOError("%s answers to %s but is not among the %d shard(s) it resolves to"
                      % (os.path.basename(here), pattern, len(hits)))
    return hits


class MotherSet(object):
    """The mother's shards opened together, so one seat may sit in any of them.

    Reads stay the tier's own: one header per shard, one contiguous slice per expert block, the page cache dropped
    after every slice (`tools/l7_distill.py:543-604`).  The read budget is the run's rather than one shard's, and
    the shard's own budget check keeps running under it.  Two shards naming one tensor is a refusal: that pair is
    not one model's payload, and picking a home for it here would be guessing.
    """

    def __init__(self, paths, max_read_bytes=ld.DEFAULT_MAX_READ_BYTES):
        self.max_read_bytes = int(max_read_bytes)
        self.readers = []
        self.byname = {}
        self.asked_bytes = 0
        self.asked_calls = 0
        try:
            for one_path in paths:
                reader = ld.open_donor(one_path, max_read_bytes=self.max_read_bytes)
                self.readers.append(reader)
                for name in reader.byname:
                    if name in self.byname:
                        raise IOError("%s and %s both declare %s: one mother, one tensor"
                                      % (os.path.basename(self.byname[name].path),
                                         os.path.basename(reader.path), name))
                    self.byname[name] = reader
        except Exception:
            self.close()
            raise
        self.paths = [one.path for one in self.readers]
        self.names = sorted(self.byname)

    def shard(self, name):
        reader = self.byname.get(name)
        if reader is None:
            raise IOError("this mother answers no tensor named %r (searched %s)"
                          % (name, " / ".join(os.path.basename(one.path) for one in self.readers)))
        return reader

    def tensor(self, name):
        return self.shard(name).tensor(name)

    def type_of(self, name):
        return self.shard(name).type_of(name)

    def payload_start_of(self, name):
        """Where this tensor's own shard begins its payload (`tools/l7_distill.py:122-136`), not the first's."""
        return int(self.shard(name).payload_start)

    def read_at(self, name, off, nbytes):
        if self.asked_bytes + int(nbytes) > self.max_read_bytes:
            raise IOError("this run's read budget of %d byte(s) is spent (asked for %d more)"
                          % (self.max_read_bytes, int(nbytes)))
        buf = self.shard(name).read_at(off, nbytes)
        self.asked_bytes += len(buf)
        self.asked_calls += 1
        return buf

    def close(self):
        for reader in reversed(getattr(self, "readers", []) or []):
            reader.close()

    def stats(self):
        """The tier's own counters, summed over the shards this run opened -- and per shard, so a report can say
        which leaf the seats actually sat in rather than leaving the reader to guess from the total."""
        out = {"shards": [os.path.basename(one.path) for one in self.readers], "bytes": 0, "calls": 0,
               "dropped_calls": 0, "dropped_bytes": 0, "budget": self.max_read_bytes, "per_shard": []}
        for reader in self.readers:
            one = {"shard": os.path.basename(reader.path),
                   "bytes": int(getattr(reader, "read_bytes", 0) or 0),
                   "calls": int(getattr(reader, "read_calls", 0) or 0),
                   "dropped_calls": int(getattr(reader, "dropped_calls", 0) or 0),
                   "dropped_bytes": int(getattr(reader, "dropped_bytes", 0) or 0)}
            out["per_shard"].append(one)
            for key in ("bytes", "calls", "dropped_calls", "dropped_bytes"):
                out[key] += one[key]
        return out


def mother_shape(hint):
    dims = (hint or {}).get("dims") or {}
    nl = int(dims.get("block_count") or 0)
    nexp = int(dims.get("expert_count") or 0)
    dff = int(dims.get("d_ff_expert") or 0)
    dmodel = int(dims.get("d_model") or 0)
    return nl, nexp, dmodel, dff


def load_seats(path):
    doc, why = kc.load_json(path)
    if doc is None:
        raise SystemExit("%s: %s" % (path, why))
    if not isinstance(doc, dict) or not isinstance(doc.get("seats"), list) or not doc["seats"]:
        raise SystemExit("%s: no seat table to fork (the file answers no seats list)" % path)
    seats = []
    for one in doc["seats"]:
        if not isinstance(one, dict) or "layer" not in one or "expert" not in one:
            raise SystemExit("%s: a seat names no layer and expert: %r" % (path, one))
        seats.append({"layer": int(one["layer"]), "expert": int(one["expert"]),
                      "rank": one.get("rank"), "est_kib": one.get("est_kib")})
    return doc, seats


def group_runs(seats, experts_per_layer):
    """One group per maximal run of neighbouring experts inside one layer.

    A group's `first_row` names the run's first absolute row, and `bank_split` reads the run as one block;
    naming two experts that are not neighbours inside one group would make the ledger's row_base lie, which is
    the same refusal `tools/l7_distill.py:974` makes for one layer."""
    by_layer = {}
    for one in seats:
        by_layer.setdefault(int(one["layer"]), []).append(int(one["expert"]))
    runs = []
    for layer in sorted(by_layer):
        experts = sorted(set(by_layer[layer]))
        start = experts[0]
        previous = experts[0]
        for expert in experts[1:]:
            if expert == previous + 1:
                previous = expert
                continue
            runs.append({"layer": layer, "experts": list(range(start, previous + 1)),
                         "first_row": kc.row_of(layer, start, experts_per_layer)})
            start = previous = expert
        runs.append({"layer": layer, "experts": list(range(start, previous + 1)),
                     "first_row": kc.row_of(layer, start, experts_per_layer)})
    return runs


def tensor_name(layer, which):
    return "blk.%d.ffn_%s_exps.weight" % (int(layer), which)


def read_expert_block(reader, layer, expert, which, expert_count):
    """One expert's block, as the file stores it: no decode, no re-quantize, no rounding.

    The expert axis is last (`tools/l7_distill.py:706-711`), so the stride is one row of values -- `row_bytes`
    of the tensor's own type -- and nothing guessed from a byte count.

    The offset belongs to the shard that declares the tensor: a `MotherSet` answers `payload_start_of(name)` and
    `read_at(name, ...)` because its payload start and its file are per shard, and a bare reader (one file, and
    every test that hands this function one) answers the way it always did, byte for byte."""
    name = tensor_name(layer, which)
    info = reader.tensor(name)
    file_type = reader.type_of(name)
    dims = [int(d) for d in info["dims"]]
    if len(dims) < 3:
        raise SystemExit("%s is not a three-axis expert tensor for this mother: %r" % (name, dims))
    axis = None
    for idx, val in enumerate(dims):
        if expert_count and val == expert_count:
            axis = idx
            break
    if axis is None:
        axis = len(dims) - 1
    per_values = 1
    for idx, val in enumerate(dims):
        if idx != axis:
            per_values *= val
    if not (0 <= int(expert) < dims[axis]):
        raise SystemExit("%s carries %d experts on axis %d and this run asked for number %d"
                         % (name, dims[axis], axis, expert))
    stride = ld.row_bytes(file_type, per_values)
    if hasattr(reader, "payload_start_of"):
        off = reader.payload_start_of(name) + int(info["offset"]) + int(expert) * stride
        buf = reader.read_at(name, off, stride)
        home = os.path.basename(reader.shard(name).path)
    else:
        off = reader.payload_start + int(info["offset"]) + int(expert) * stride
        buf = reader.read_at(off, stride)
        home = os.path.basename(str(getattr(reader, "path", "")))
    return {"name": name, "type": file_type, "bytes": buf, "per_values": per_values,
            "dims": [d for idx, d in enumerate(dims) if idx != axis], "offset": off, "shard": home}


def load_prior(path):
    """{(layer, expert, which): [floats]} for a blend, or {} when no prior was named."""
    if not path:
        return {}
    doc_rows, why = [], ""
    try:
        with open(path, encoding="utf-8") as fh:
            lines = fh.read().splitlines()
    except OSError as exc:
        raise SystemExit("%s: cannot be read (%s)" % (path, exc.strerror or exc))
    for ln, raw in enumerate(lines, 1):
        if not raw.strip():
            continue
        try:
            one = json.loads(raw)
        except ValueError as exc:
            raise SystemExit("%s:%d is not JSON (%s)" % (path, ln, exc))
        for key in ("layer", "expert", "which", "values"):
            if key not in one:
                raise SystemExit("%s:%d names no %s" % (path, ln, key))
        if one["which"] not in TENSOR_WHICH:
            raise SystemExit("%s:%d names a prior for %r, which is not %s"
                             % (path, ln, one["which"], " / ".join(TENSOR_WHICH)))
        doc_rows.append(((int(one["layer"]), int(one["expert"]), str(one["which"])),
                         [float(v) for v in one["values"]]))
    return dict(doc_rows)


def blend_block(base_block, prior_values, alpha):
    """`mother + alpha * (prior - mother)`, re-encoded with the tier's own quantizer.

    alpha = 0 returns the mother's bytes untouched, without touching numpy: the identity must be exact, and a
    round trip through a quantizer at alpha 0 would already be a claim about rounding."""
    if alpha == 0.0:
        return base_block["bytes"], "identity"
    if ld.np is None:
        raise SystemExit("a blend needs numpy, and this interpreter has none")
    values = ld.decode(base_block["type"], base_block["bytes"], base_block["per_values"])
    if len(prior_values) != len(values):
        raise SystemExit("the prior answers %d value(s) for a row of %d: one row, one length"
                         % (len(prior_values), len(values)))
    mother = ld.np.asarray(values, dtype=ld.np.float64)
    donor = ld.np.asarray(prior_values, dtype=ld.np.float64)
    mixed = mother + float(alpha) * (donor - mother)
    if not ld.np.isfinite(mixed).all():
        raise SystemExit("the blend left a NaN or an infinity behind, and a row cannot be sealed on one")
    packed = ld.quantize(mixed.reshape(1, -1), base_block["type"], base_block["per_values"])
    return packed, "blend"


def staging_tensors(reader, runs, expert_count, alpha, prior):
    """The staging tensors, one gate / up / down per layer, the run's experts laid end to end.

    A row of a cut bank is the expert's gate block, then its up block, then its down block, and that order is
    not a guess here: `gatec-l47-0000.bank128` row 0 is byte for byte the mother's layer 47 expert 0 gate
    (IQ4_XS, 870,400 B) then up (IQ4_XS, 870,400 B) then down (IQ4_NL, 921,600 B), and the CRC-64 of that
    concatenation is the `b8633b4885239f9e` its `.idx` row carries (`l8_contract.crc64_hex` ==
    `engine/src/split/src/bank128.hpp:150-155`).  A row may mix dtypes -- gate and up are IQ4_XS while down is
    IQ4_NL -- so the source line names the gate's own type, which is what a row's byte count is measured in.
    So the staging file writes the three tensors and the expected row digest is folded in the same order, which
    is what `cut_report` can then insist on seat by seat."""
    held = {}
    notes = []
    for run in runs:
        layer = run["layer"]
        for which in TENSOR_WHICH:
            payload = b""
            shape = None
            for expert in run["experts"]:
                block = read_expert_block(reader, layer, expert, which, expert_count)
                shape = (block["type"], block["dims"], len(block["bytes"]))
                packed, how = blend_block(block, prior.get((layer, expert, which), []) if prior else [], alpha)
                if how == "blend":
                    notes.append("%s expert %d: blended at alpha=%s" % (block["name"], expert, alpha))
                payload += packed
                held[(layer, expert, which)] = packed
            held[(layer, "_shape", which)] = shape

    tensors = []
    for run in runs:
        layer = run["layer"]
        for which in TENSOR_WHICH:
            file_type, dims, _row_len = held[(layer, "_shape", which)]
            payload = b"".join(held[(layer, expert, which)] for expert in run["experts"])
            tensors.append((tensor_name(layer, which), list(dims) + [len(run["experts"])], file_type, payload))

    expected = {}
    for run in runs:
        for offset, expert in enumerate(run["experts"]):
            parts = [held.get((run["layer"], expert, which)) for which in TENSOR_WHICH]
            if any(one is None for one in parts):
                continue
            row = b"".join(parts)
            expected[run["first_row"] + offset] = {"layer": run["layer"], "expert": expert,
                                                   "bytes": len(row), "crc64": kc.crc64_hex(row),
                                                   "sha256": _sha(row)}
    return tensors, notes, expected



def _sha(payload):
    return hashlib.sha256(payload).hexdigest()


def staging_path_for(out_dir, asset_prefix):
    """The one place the staging file's path is spelled, so the knob check and the write cannot drift."""
    return os.path.join(out_dir, "%s-staging.gguf" % asset_prefix)


def build_plan(report, out_dir, staging_path, data_start, runs, args, model_id, asset_prefix=None):
    """A cut plan in the tier's own words, one group per contiguous run."""
    prefix = str(asset_prefix or args.asset_prefix)
    by_layer_type = {}
    for name, dims, type_name, payload in report["staging_tensors"]:
        by_layer_type[_layer_of(name)] = (type_name, dims, len(payload))
    groups = []
    for run in runs:
        layer = run["layer"]
        type_name, dims, _ = by_layer_type[layer]
        gate = _tensor_obj(report, layer, "gate", data_start)
        up = _tensor_obj(report, layer, "up", data_start)
        down = _tensor_obj(report, layer, "down", data_start)
        if (up["plain"]["ne0"] != gate["plain"]["ne0"] or up["plain"]["ne1"] != gate["plain"]["ne1"]
                or up["type_name"] != gate["type_name"]):
            raise SystemExit("the staging gate and up are not one shape for layer %d, and the tier cuts them as one"
                             % layer)
        dn_bs, dn_tb = ld._TYPES[str(down["type_name"]).upper()]
        gate_p, down_p = gate["plain"], down["plain"]
        if int(gate_p["ne1"]) % 32:
            raise SystemExit("layer %d's FF width %d is not whole 32-value blocks, and the tier refuses such a "
                             "slice (expert_fill.hpp:156)" % (layer, int(gate_p["ne1"])))
        if int(dn_bs) != 32:
            # Two different facts, and only one of them is a width.  Nine of the 48 layers answer ggml type 42
            # (`Q2_0`, QK2_0 = 64) for `ffn_down_exps`: the FF width is a fine 640, and the slice is still impossible,
            # because the tier walks `down` in 32-value blocks (expert_fill.hpp:156).
            raise SystemExit("layer %d's ffn_down_exps is %s -- %d values in one block, not 32 -- and the tier slices "
                             "an expert in whole 32-value blocks (expert_fill.hpp:156), so no identity row can be cut "
                             "for it" % (layer, str(down["type_name"]).upper(), int(dn_bs)))
        planned = (2 * int(gate_p["ne1"]) * int(gate_p["row_bytes"])
                   + int(down_p["ne1"]) * (int(gate_p["ne1"]) // 32 * int(dn_tb)))
        for offset in range(len(run["experts"])):
            want = report["expected_rows"].get(int(run["first_row"]) + offset)
            if want and int(want["bytes"]) != planned:
                raise SystemExit("row %d is %d bytes here and the plan would cut %d: gate, up and down do not fold "
                                 "into one row the way the tier does"
                                 % (int(run["first_row"]) + offset, int(want["bytes"]), planned))
        groups.append({"first_row": int(run["first_row"]), "ff0": 0, "ff1": int(gate_p["ne1"]),
                       "dn_block": int(dn_bs), "dn_type_bytes": int(dn_tb),
                       "min_experts": int(gate_p["ne2"]), "gate": gate_p, "up": up["plain"],
                       "down": down_p})
    ledger_path = os.path.join(args.ledger_dir or out_dir, "%s%s" % (prefix, LEDGER_SUFFIX))
    os.makedirs(os.path.dirname(ledger_path) or out_dir, exist_ok=True)
    staging_leaf = os.path.basename(staging_path)
    plan = {
        "model_id": model_id,
        "family": args.family,
        "payload_class": args.payload_class,
        "format_tag": "GGUF_ROW",
        "dirty": False,
        "rows_per_bank_max": int(args.rows_per_bank_max),
        "first_bank_index": 0,
        "out_knob": ld.require_knob(args.out_knob, out_dir, "the bank directory (--out-knob)", is_dir=True),
        "asset_prefix": prefix,
        # No `row_base` here on purpose: the groups number their rows absolutely (`first_row` = layer * experts +
        # expert), and `bank_split.hpp:1269-1270` reads an absent `row_base` as 0.  Gate C's own whitelist reader
        # (`logs/tmp/gatec_step1/check_inputs.py:32-33`) does not list the key, so a plan that named it would pass
        # the engine and be refused by the harness -- and 8b-1 hands the same document to both.
        "source": {"file_format": "gguf", "path_knob": args.staging_knob,
                   "payload_off": data_start, "payload_bytes": os.path.getsize(staging_path) - data_start,
                   "dtype": str(groups_source_dtype(report)).lower()},
        "manifest": {
            "path": ledger_path,
            "nvme_knob": ld.require_knob(args.nvme_knob, out_dir, "--nvme-knob", is_dir=True),
            "hdd_knob": args.hdd_knob,
            "quant": str(groups_source_dtype(report)).lower(),
            "arch_note": ("8b-1 fork of %d seat(s) over %d layer(s) at alpha=%s, identity rows %d"
                          % (report["seats"], len(runs), report["alpha"], report["identity_rows"])),
            "include_original": True,
            "original_knob": "%s/%s" % (args.out_knob, staging_leaf),
            "original_tier": "nvme",
            "original_resident": False,
        },
        "groups": groups,
    }
    return plan, ledger_path


def _layer_of(name):
    return int(str(name).split(".")[1])


def groups_source_dtype(report):
    """The dtype the source line names: the gate's own type, which is what a row's byte count is measured in."""
    for name, dims, type_name, payload in report["staging_tensors"]:
        if str(name).endswith("ffn_gate_exps.weight"):
            return type_name
    raise SystemExit("the staging answers no gate tensor, so no source dtype can be named")


def _tensor_obj(report, layer, which, data_start):
    for name, dims, type_name, payload in report["staging_tensors"]:
        if name == tensor_name(layer, which):
            off = data_start + report["staging_offsets"][name]
            ne0, ne1, ne2 = [int(x) for x in dims[:3]]
            rb = ld.row_bytes(type_name, ne0)
            type_id = ld.TYPE_ID_BY_NAME.get(str(type_name).strip().upper())
            if type_id is None:
                raise SystemExit("%s has no ggml type id, and a plan's tensor type is a number "
                                 "(bank_split.hpp:1057)" % type_name)
            return {"plain": {"off": off, "bytes": rb * ne1 * ne2, "type": int(type_id),
                              "ne0": ne0, "ne1": ne1, "ne2": ne2, "row_bytes": rb},
                    "type_name": type_name}
    raise SystemExit("the staging answers no %s tensor for layer %d" % (which, layer))


def build(seats_doc, seats, mother_gguf, mother_hint, args):
    """(report, reason).  Nothing on disk is touched until the plan is known good."""
    if not (mother_hint or {}).get("dims"):
        return None, "the mother's portrait answers no dims, so no row can be shaped"
    nl, nexp, dmodel, dff = mother_shape(mother_hint)
    if nl <= 0 or nexp <= 0:
        return None, "the mother's portrait answers no block_count / expert_count"
    for one in seats:
        if not (0 <= one["layer"] < nl):
            return None, ("a seat names layer %d and this mother has %d layers: the seat table and the portrait "
                          "are not the same model" % (one["layer"], nl))
        if not (0 <= one["expert"] < nexp):
            return None, ("a seat names expert %d and this mother has %d experts per layer"
                          % (one["expert"], nexp))
    if args.alpha != 0.0 and not args.prior:
        return None, ("--alpha %s asks for a blend and no --prior was given: 8b-1 takes its numbers from a teacher "
                      "that answered, and inventing them here is Stage 8b-2's work" % args.alpha)
    runs = group_runs(seats, nexp)
    prior = load_prior(args.prior)
    try:
        shards = resolve_mother_shards(mother_gguf)
        reader = MotherSet(shards, max_read_bytes=args.max_read_bytes)
    except (IOError, OSError) as exc:
        return None, ("%s: %s" % (os.path.basename(str(mother_gguf)), exc.strerror or exc))
    try:
        tensors, notes, expected = staging_tensors(reader, runs, nexp, args.alpha, prior)
        read_stats = reader.stats()
    finally:
        reader.close()
    report = {"stage": STAGE, "ok": True, "alpha": float(args.alpha),
              "seats": len(seats), "runs": [{"layer": r["layer"], "first_row": r["first_row"],
                                             "first_expert": r["experts"][0], "experts": len(r["experts"])}
                                            for r in runs],
              "mother_fingerprint": lh.fingerprint_of(mother_hint),
              "mother_shards": shards,
              "mother_reads": read_stats,
              "arch_namespace": mother_arch_namespace(mother_hint),
              "shape": {"layers": nl, "experts_per_layer": nexp, "d_model": dmodel, "d_ff_expert": dff},
              "notes": notes, "identity_rows": len(expected) if args.alpha == 0.0 else 0,
              "expected_rows": expected,
              "staging_tensors": [(n, d, t, p) for n, d, t, p in tensors],
              "staging_bytes": sum(len(p) for _, _, _, p in tensors),
              "dry_run": bool(args.dry_run)}
    return report, ""


def set_asset_prefix(base_prefix, run):
    """One asset prefix per contiguous run, because one cut may not skip a row.

    `engine/src/split/src/bank_split.hpp:294` refuses a group that starts above the row the group before it ended:
    the rows of one cut run without a gap, or a lease cannot name the row in between.  Heat picks seats, and seats
    are rarely neighbours in the flat row space (`l8_contract.row_of`), so every run gets its own staging file, plan,
    ledger and `@mf` seat -- the same shape one `l7_distill` run already has, only repeated per run."""
    return "%s-l%02d-r%05d" % (base_prefix, int(run["layer"]), int(run["first_row"]))


def one_set_view(report, tensors, offsets, expected_rows):
    """A view of the report that speaks about one bank set, so one plan cannot borrow another layer's tensors."""
    one = dict(report)
    one["staging_tensors"] = tensors
    one["staging_offsets"] = offsets
    one["expected_rows"] = expected_rows
    one["staging_bytes"] = sum(len(payload) for _name, _dims, _type_name, payload in tensors)
    return one


def set_fingerprint(tensors, offsets):
    """The seat digest of one set: its own names, shapes, types, places and bytes.

    One staging GGUF holds every set of the run -- `bank_split.hpp:294` refuses a cut that skips a row, so the runs
    are cut apart from one file -- so a seat cannot be woven from the whole file's header: re-running one set of
    seats must land on the same name, and a set that staged one byte more must not.  This is the node's own bytes,
    in one order, and nothing else (`l7_hints.weave_node` cuts the seat tag out of it)."""
    digest = hashlib.sha256()
    for name, dims, type_name, payload in sorted(tensors, key=lambda one: str(one[0])):
        digest.update(("%s|%s|%s|%d|%d\n" % (name, ",".join(str(d) for d in dims), type_name,
                                             int(offsets.get(name, 0)), len(payload))).encode("utf-8"))
        digest.update(payload)
    return "sha256:" + digest.hexdigest()[:32]


def run_tensors_and_offsets(report, layout, run, order):
    """The tensors of one run and the places they really landed, taken by position.

    `staging_tensors` writes three tensors per run in run order, and `write_gguf` answers one placement per tensor
    in that same order -- so a run's slice is `order * 3 .. order * 3 + 3` of both lists.  Looking a placement up by
    *name* instead was the bug: heat picks scattered seats, so one layer splits into two runs, both write
    `blk.<layer>.ffn_gate_exps.weight`, and the name-keyed `offsets` dict kept only the last placement.  Every group
    of that layer then planned the same bytes, `bank_split` -- which cuts by the numbers in the plan, the row's place
    being `row_id - first_row` (`bank_split.hpp:330`) -- cut one of them from the other's offset, and the seat
    fingerprints came out identical, because both saw the same tensors and the same offsets.
    """
    block = len(TENSOR_WHICH)
    placed = list(layout.get("placed") or [])
    tensors = list(report["staging_tensors"])[order * block:(order + 1) * block]
    mine = placed[order * block:(order + 1) * block]
    if len(tensors) != block or len(mine) != block:
        raise SystemExit("run %d of layer %d staged %d tensor(s) and the staging file answers %d placement(s): "
                         "one run, three tensors" % (order + 1, int(run["layer"]), len(tensors), len(mine)))
    for name, _dims, _type_name, _payload in tensors:
        if _layer_of(name) != int(run["layer"]):
            raise SystemExit("run %d of layer %d holds %s, which belongs to another layer: the staging order and "
                             "the run order are not one list" % (order + 1, int(run["layer"]), name))
    for (name, _off), (tname, _dims, _t, _p) in zip(mine, tensors):
        if name != tname:
            raise SystemExit("the staging file placed %s where run %d of layer %d wrote %s: one tensor, one place"
                             % (name, order + 1, int(run["layer"]), tname))
    return tensors, dict(mine)


def crystallize_one(report, run, args, out_dir, layout, order=0):
    """One bank set: the plan, the tier's own cut, and the seat name that names it.

    The staging file of the run is already laid out (`crystallize`); a set names its own tensors inside it, because
    heat picks seats and seats are rarely neighbours in the flat row space.  A `--dry-run` laid that file out in a
    scratch it removed, so the plan, the seat name and the commands named here are all real while the output
    directory keeps no file of this run."""
    layer = int(run["layer"])
    first_row = int(run["first_row"])
    experts = [int(one) for one in run["experts"]]
    prefix = set_asset_prefix(args.asset_prefix, run)
    tensors, offsets = run_tensors_and_offsets(report, layout, run, order)
    if not tensors:
        raise SystemExit("layer %d answers no staging tensor, so row %d cannot be cut" % (layer, first_row))
    expected = dict((row_id, one) for row_id, one in report["expected_rows"].items()
                    if first_row <= int(row_id) < first_row + len(experts))
    if len(expected) != len(experts):
        raise SystemExit("row %d of layer %d staged %d of %d experts: one seat, one row"
                         % (first_row, layer, len(expected), len(experts)))
    view = one_set_view(report, tensors, offsets, expected)
    node_fp = set_fingerprint(tensors, offsets)
    model_id, why = lh.weave_node(args.model_id_base, node_fp, report["mother_fingerprint"])
    if not model_id:
        raise SystemExit("the seat name cannot be woven: %s" % why)
    plan, ledger_path = build_plan(view, out_dir, layout["written_path"], layout["data_start"], [run], args, model_id,
                                   prefix)
    problems = kc.check_plan(plan)
    if problems:
        raise SystemExit("the plan this run would hand to bank_split is not in the implementation whitelist: "
                         + " / ".join(problems))
    plan_path = os.path.join(out_dir, "%s-plan.json" % prefix)
    writer = args.bank_split or "bank_split"
    answer = {"stage": STAGE, "layer": layer, "first_row": first_row, "first_expert": experts[0],
              "experts": len(experts), "asset_prefix": prefix, "staging_path": layout["staging_path"],
              "plan_path": plan_path, "ledger_path": ledger_path, "model_id": model_id,
              "node_fingerprint": node_fp, "plan": plan, "rows": expected,
              "commands": [[writer, "split", plan_path], [writer, "verify", ledger_path],
                           [writer, "anchors", ledger_path]]}
    if args.dry_run:
        answer["written"] = []
        return answer
    kc.dump_json(plan_path, plan)
    answer["written"] = [plan_path]
    if args.bank_split:
        cut_out, rc = ld.run([args.bank_split, "split", plan_path], timeout=args.timeout)
        if rc != 0:
            raise SystemExit("bank_split split refused row %d of layer %d (%d): %s"
                             % (first_row, layer, rc, " / ".join(cut_out[-4:])))
        verify, rc_verify = ld.run([args.bank_split, "verify", ledger_path], timeout=args.timeout)
        if rc_verify != 0:
            raise SystemExit("bank_split verify refused the cut it just made at row %d (%d): %s"
                             % (first_row, rc_verify, " / ".join(verify[-4:])))
        answer["bank_split"] = {"rc": rc, "lines": cut_out[-4:]}
        answer["verify"] = {"rc": rc_verify, "lines": verify[-2:]}
        answer["cut"] = cut_report(ledger_path)
        answer["written"] += answer["cut"]["files"]
        if args.l7_adopt:
            answer["adopt"] = grade_seat(args.l7_adopt, view, model_id, run, out_dir, prefix)
    return answer


def crystallize(report, runs, args, out_dir, mother_paths):
    """Lay the run's staging GGUF out once, cut every run of seats from it, then write one seat ledger.

    The mother is snapshotted before the first write and re-read after the last: a fork never touches the file it
    forked from, and a tool that moved it is wrong about the model it claims to serve.  A `--dry-run` writes the
    staging file into a scratch directory it removes, so nothing of this run survives in the output directory."""
    before = kc.snapshot_paths(mother_paths)
    staging_path = staging_path_for(out_dir, args.asset_prefix)
    # A distinct word on purpose: whoever sweeps up afterwards looks for `l8fork-scratch-`, and a room named
    # for the dry run itself is not a stray this tool left behind.
    scratch = tempfile.mkdtemp(prefix=SCRATCH_PREFIX) if args.dry_run else ""
    written_path = os.path.join(scratch, os.path.basename(staging_path)) if scratch else staging_path
    try:
        info = ld.write_gguf(written_path, report["staging_tensors"])
        placed = [(one[0], one[1] - info["data_start"]) for one in info["placed"]]
        layout = {"staging_path": staging_path, "written_path": written_path, "data_start": info["data_start"],
                  "placed": placed,
                  "offsets": dict(placed)}
        report["staging_path"] = staging_path
        report["staging_offsets"] = layout["offsets"]
        # A second spelling on purpose: `staging_offsets` is keyed by name, so with one layer split into two runs it
        # answers one place for a name the staging file carries twice.  This list is the file's own order.
        report["staging_layout"] = [{"name": name, "off": off} for name, off in layout["placed"]]
        sets = [crystallize_one(report, run, args, out_dir, layout, order)
                for order, run in enumerate(runs)]
        report["sets"] = sets
        report["model_ids"] = sorted(set(one["model_id"] for one in sets))
        report["commands"] = [cmd for one in sets for cmd in one["commands"]]
        report["written"] = [staging_path] + [path for one in sets for path in one["written"]]
        if args.dry_run:
            report["written"] = []
            report["graduates"] = {"path": args.graduates_out, "written": False,
                                   "why": "a dry run cuts nothing, so no seat line can be sealed"}
        elif args.graduates_out:
            if not all(one.get("cut") for one in sets):
                report["graduates"] = {"path": args.graduates_out, "written": False,
                                       "why": "no bank_split cut these rows, so no seat line has a crc to seal"}
            else:
                text = graduates_text(report, args)
                with open(args.graduates_out, "w", encoding="utf-8") as fh:
                    fh.write(text)
                report["graduates"] = {"path": args.graduates_out, "written": True,
                                       "rows": sum(len(one["cut"]["ledger_rows"]) for one in sets)}
                report["written"].append(args.graduates_out)
        problems = kc.verify_unchanged(before)
        report["mother_unchanged"] = not problems
        if problems:
            raise SystemExit("the mother moved under this run: " + " / ".join(problems))
        return report
    finally:
        if scratch:
            shutil.rmtree(scratch, ignore_errors=True)
            # Say it out loud: a dry run that left its staging file behind would be a run that wrote something.
            report["staging_scratch"] = {"path": scratch, "removed": not os.path.exists(scratch)}


def cut_report(ledger_path):
    """Read the fresh ledger and every bank it names, and re-check every row against the bytes on disk."""
    ledger, why = kc.load_json(ledger_path)
    if ledger is None:
        raise SystemExit("%s: %s" % (ledger_path, why))
    problems = kc.check_ledger(ledger)
    if problems:
        raise SystemExit("the ledger bank_split wrote is not in the catalog whitelist: " + " / ".join(problems))
    rows, files, crc_problems = [], [], []
    for asset in ledger.get("assets") or []:
        has_rows = bool(asset.get("idx_knob"))
        path, why_knob = kc.expand_knob(str(asset.get("path_knob") or ""))
        if path is None:
            if has_rows:
                raise SystemExit("the ledger names a bank whose knob cannot be resolved: %s" % why_knob)
            continue
        if not os.path.isfile(path):
            if has_rows:
                raise SystemExit("the ledger names %s and the drive answers nothing for it" % path)
            continue
        files.append(path)
        if not asset.get("idx_knob"):
            continue          # the mother's own shard: sealed as a source, and it has no row table
        idx_path, why_idx = kc.expand_knob(str(asset.get("idx_knob") or ""))
        if idx_path is None or not os.path.isfile(idx_path):
            raise SystemExit("the ledger seals a bank whose row table is unreadable: %s"
                             % (why_idx or "%s is not there" % idx_path))
        idx_doc, why = kc.load_json(idx_path)
        if idx_doc is None:
            raise SystemExit("%s: %s" % (idx_path, why))
        seal = kc.crc64_file(path)[0]
        if seal != str(idx_doc.get("payload_crc64") or ""):
            crc_problems.append("%s: the ledger seals the bank %s and the bytes answer %s"
                                % (os.path.basename(path), idx_doc.get("payload_crc64"), seal))
        with open(path, "rb") as fh:
            for row in idx_doc.get("rows") or []:
                fh.seek(int(row["off_in_bank"]))
                payload = fh.read(int(row["bytes"]))
                mine = kc.crc64_hex(payload)
                if mine != str(row["crc64"]):
                    crc_problems.append("%s row %d: the .idx seals %s and the bytes answer %s"
                                        % (os.path.basename(path), row["row_id"], row["crc64"], mine))
                rows.append({"row_id": int(row["row_id"]), "bank": os.path.basename(path), "crc64": mine,
                             "bytes": int(row["bytes"]), "off_in_bank": int(row["off_in_bank"]),
                             "dtype": str(row.get("dtype") or ""), "model_id": str(idx_doc.get("model_id") or "")})
    return {"files": files, "ledger_rows": rows, "crc_problems": crc_problems,
            "model_id": str(ledger.get("model_id") or "")}


def knob_name(knob):
    return knob[2:-1] if knob.startswith("${") and knob.endswith("}") else knob


def graduates_text(report, args):
    """The naturalization ledger for the fresh cuts, one line per seat, in the engine's own whitelist.

    `row=` is the row inside the asset the organ lives in (`l2_naturalize.hpp:75`), `layer=` and `expert=` name the
    seat it feeds (`:173-176` refuses a line without both), `bank=` names the file (`engine.cu:1981-1986`) and
    `crc64=` is the `.idx` row's own value (`engine.cu:2024-2031`).  `quant=` is left out because a cut row carries
    no quant name of its own (`engine.cu:2036-2041`).  Nothing here names a delta: 8b-1 crystallizes whole rows, and
    the `LOWRANK_DELTA` line belongs with `bank_split encode-delta` once a rank basis exists to name (8b-2)."""
    experts_per_layer = int((report.get("shape") or {}).get("experts_per_layer") or 0)
    if experts_per_layer <= 0:
        raise SystemExit("no experts_per_layer in the report, so a row cannot be split back into a seat")
    lines = ["# Step 8b-1 naturalization ledger (tools/l8_fork.py, alpha=%s)" % report["alpha"],
             "# key=value only: l2_naturalize.hpp:131-158; layer= and expert= are required (:173-176),",
             "# row= is the row inside the bank (:75) and crc64= is that .idx row's own value.",
             "# quant= is left out: a cut row carries no quant name (engine.cu:2036-2041)."]
    for one in report.get("sets") or []:
        cut = one.get("cut") or {}
        if not cut.get("ledger_rows"):
            raise SystemExit("row %d of layer %d was never cut, so no seat line can be named for it"
                             % (one["first_row"], one["layer"]))
        lines.append("# seat %s" % one["model_id"])
        for held in cut["ledger_rows"]:
            row_id = int(held["row_id"])
            staged = (one.get("rows") or {}).get(row_id)
            if staged is None:
                raise SystemExit("the ledger cut row %d, which this stage never staged" % row_id)
            layer, expert = int(staged["layer"]), int(staged["expert"])
            if row_id != kc.row_of(layer, expert, experts_per_layer):
                raise SystemExit("row %d splits back to layer %d expert %d, which is not that row: the ledger's rows "
                                 "and the mother's shape are not one model" % (row_id, layer, expert))
            if held["crc64"] != staged["crc64"]:
                raise SystemExit("row %d came back as crc64 %s and this stage staged %s: the identity moved"
                                 % (row_id, held["crc64"], staged["crc64"]))
            lines.append(kc.graduates_line({"layer": layer, "expert": expert, "row": row_id,
                                            "organ": "%s-r%d" % (one["asset_prefix"], row_id),
                                            "gen": 1, "crc64": "0x" + held["crc64"],
                                            "bank": "${%s}/%s" % (knob_name(args.out_knob), held["bank"]),
                                            "tag": "GGUF_ROW"}))
    return "\n".join(lines) + "\n"


def grade_seat(l7_adopt, view, model_id, run, out_dir, prefix):
    """Ask the engine's own judge about the seat name and the rows the cut really holds."""
    claim = "%s:%d+%d" % (model_id, int(run["first_row"]), len(run["experts"]))
    cmd = [l7_adopt, "--mother-fp", view["mother_fingerprint"],
           "--shape", str(int(view["shape"]["layers"])), str(int(view["shape"]["experts_per_layer"])),
           "--model-id", claim, "--json-out", os.path.join(out_dir, "%s.adopt.json" % prefix)]
    out, rc = ld.run(cmd, timeout=120.0)
    return {"rc": rc, "claim": claim, "json_out": cmd[-1], "lines": out[-6:]}


def main(argv=None):
    ap = argparse.ArgumentParser(prog="l8_fork.py", description=__doc__.splitlines()[0])
    ap.add_argument("--seats", required=True, help="Stage 1's seat table")
    ap.add_argument("--mother-gguf", dest="mother_gguf", required=True,
                    help="the mother's own GGUF (read only): a -NNNNN-of-NNNNN leaf resolves every sibling beside "
                         "it, so seats may cross shards")
    ap.add_argument("--mother-hint", dest="mother_hint", required=True, help="her l7_hints portrait")
    ap.add_argument("--out-dir", dest="out_dir", required=True)
    ap.add_argument("--alpha", type=float, default=0.0, help="0 (default) is the identity fork and copies bytes")
    ap.add_argument("--prior", default="", help="a JSONL of prior rows, required when --alpha is above zero")
    ap.add_argument("--asset-prefix", dest="asset_prefix", default="l8fork")
    ap.add_argument("--model-id-base", dest="model_id_base", default="")
    ap.add_argument("--family", default="unknown")
    ap.add_argument("--payload-class", dest="payload_class", default="COLD_STREAM")
    ap.add_argument("--rows-per-bank-max", dest="rows_per_bank_max", type=int, default=DEFAULT_ROWS_PER_BANK)
    ap.add_argument("--out-knob", dest="out_knob", default="${ZB128_L8_OUT}")
    ap.add_argument("--staging-knob", dest="staging_knob", default="${ZB128_L8_STAGING}")
    ap.add_argument("--nvme-knob", dest="nvme_knob", default="${ZB128_L8_OUT}")
    ap.add_argument("--hdd-knob", dest="hdd_knob", default="${ZB128_HDD}",
                    help="the tier's own HDD knob; it is named in the plan, so it must be exported")
    ap.add_argument("--ledger-dir", dest="ledger_dir", default="")
    ap.add_argument("--graduates-out", dest="graduates_out", default="")
    ap.add_argument("--bank-split", dest="bank_split", default=os.environ.get("ZB128_BANK_SPLIT", ""))
    ap.add_argument("--l7-adopt", dest="l7_adopt", default=os.environ.get("ZB128_L7_ADOPT", ""))
    ap.add_argument("--max-read-bytes", dest="max_read_bytes", type=int, default=ld.DEFAULT_MAX_READ_BYTES)
    ap.add_argument("--timeout", type=float, default=DEFAULT_TIMEOUT_S)
    ap.add_argument("--meta-out", dest="meta_out", default="")
    ap.add_argument("--dry-run", dest="dry_run", action="store_true")
    args = ap.parse_args(argv)

    if args.alpha < 0.0 or args.alpha > 1.0:
        print(json.dumps({"stage": STAGE, "ok": False, "why": "--alpha has to sit between 0 and 1"}))
        return 2
    seats_doc, seats = load_seats(args.seats)
    hint, why = kc.load_json(args.mother_hint)
    if hint is None:
        print(json.dumps({"stage": STAGE, "ok": False, "why": why}))
        return 1
    if not os.path.isfile(args.mother_gguf):
        print(json.dumps({"stage": STAGE, "ok": False, "why": "%s: no such mother file" % args.mother_gguf}))
        return 1

    # The model is asked before the shell is: a seat table, a portrait or an alpha that does not add up is
    # refused with the reason that refusal belongs to, and not with a knob nobody exported.  Nothing is written
    # before the knob check, so a ledger still never names a path the environment cannot answer later.
    try:
        report, why = build(seats_doc, seats, args.mother_gguf, hint, args)
    except SystemExit as exc:
        print(json.dumps({"stage": STAGE, "ok": False, "why": str(exc)}, ensure_ascii=False))
        return 1
    if report is None:
        print(json.dumps({"stage": STAGE, "ok": False, "why": why}, ensure_ascii=False))
        return 1
    os.makedirs(args.out_dir, exist_ok=True)
    args.staging_knob = ld.require_knob(args.staging_knob, staging_path_for(args.out_dir, args.asset_prefix),
                                        "the staging file (--staging-knob)")
    require_exported(args.hdd_knob, "the plan's HDD tier (--hdd-knob)")
    mother_paths = list(report.get("mother_shards") or [args.mother_gguf])
    try:
        report = crystallize(report, group_runs(seats, report["shape"]["experts_per_layer"]), args,
                             args.out_dir, mother_paths)
    except SystemExit as exc:
        print(json.dumps({"stage": STAGE, "ok": False, "why": str(exc)}, ensure_ascii=False))
        return 1
    broken = [msg for one in report.get("sets") or [] for msg in ((one.get("cut") or {}).get("crc_problems") or [])]
    broken += ["%s: l7_adopt refused %s (%s)" % (one["model_id"], one["adopt"]["claim"], one["adopt"]["rc"])
               for one in report.get("sets") or [] if (one.get("adopt") or {}).get("rc") not in (0, None)]
    if broken:
        print(json.dumps({"stage": STAGE, "ok": False, "why": " / ".join(broken)}, ensure_ascii=False))
        return 1
    if not args.dry_run:
        report["written"] = sorted(set(report.get("written") or []))
    public = dict((k, v) for k, v in report.items() if k != "staging_tensors")
    public["seats_doc_top_k"] = seats_doc.get("top_k")
    if args.meta_out and not args.dry_run:
        kc.dump_json(args.meta_out, public)
    print(json.dumps(public, ensure_ascii=False, sort_keys=True, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
