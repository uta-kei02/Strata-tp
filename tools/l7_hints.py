#!/usr/bin/env python3
"""l7_hints.py -- the structure hint a mother LLM is shown about one GGUF, and nothing else (docs/step7_heterogeneous_distillation_and_naturalization_design.md 3, 4.1, 11.1).

    python3 tools/l7_hints.py --gguf 'DIR/MODEL-*.gguf' [--role mother] [--out hint.json]
    python3 tools/l7_hints.py --gguf GLOB --fingerprint-only
    python3 tools/l7_hints.py --pair MOTHER_GLOB DONOR_GLOB --out-dir DIR
    python3 tools/l7_hints.py --gguf GLOB --token-counter 'python3 counter.py'

A GGUF is read under one rule and one rule only: the KV metadata block and the
tensor-info array of every shard.  Tensor payload bytes read: 0.  A tensor's size
comes from primary evidence -- the delta between consecutive tensor offsets inside
one shard -- and only the last tensor of a shard falls back to the file tail.

Nothing in here names a model, an architecture, a tokenizer or a vendor.  `display_name`
and `arch_namespace` are data the prompt may read; neither is a branch key, and the
dispatch the Step 7 contract runs on (vocab equality, d_model, d_ff, block count,
ggml types) is derived from the file every time.  An axis this code has never met is
not dropped: it ships in `unknown_axes`, so a new architecture is a prompt problem
and not a code change (design 3.3).

Two things this module promises the cache key in tools/l7_scaffold.py relies on:

  * determinism -- the same shard set serializes byte for byte, keys sorted, no floats
    of unspecified width, so a re-run never re-solves a bridge that was already verified;
  * a name-independent fingerprint -- `header_fingerprint` hashes the shard sizes, the
    data start and the header bytes themselves (never a path, never tensor payload), so
    moving a model directory costs nothing and requantizing the mother costs everything.

Exit codes: 0 a hint was written, 2 a file could not be parsed, 3 the hint is over the
prompt budget, 4 a token counter was asked for and did not answer.
"""
import argparse
import collections
import glob
import hashlib
import json
import os
import re
import struct
import subprocess
import sys

GGUF_MAGIC = b"GGUF"
MiB = 1024 * 1024
KiB = 1024
GIB = 1024 ** 3

#: Bumping this is the same lever as ADAPTER_API_VERSION was in the CLIP-era runner
#: (xmoe_rw/src/xmoe_rw/adapter_synth.py:53): an old generated bridge stops matching the
#: cache key and is re-solved; it never silently mis-reads a file.
HINT_SCHEMA_VERSION = 1

#: Packaging and prose.  They describe how a file was made, not the maths inside it, so
#: they stay out of the prompt and burn no window.
HINT_SKIP_GENERAL = ("general.file_type", "general.quantization_version")

#: Axes the generic contract already knows how to react to.  Anything else is still
#: shipped: it lands in `unknown_axes`, so an architecture nobody has met yet is a prompt
#: problem, not a code change.  This list is a reaction table, not an allowlist.
KNOWN_AXES = (
    "architecture", "block_count", "embedding_length", "feed_forward_length", "vocab_size",
    "context_length", "expert_count", "expert_used_count", "expert_feed_forward_length",
    "expert_shared_feed_forward_length", "expert_shared_count", "attention.head_count",
    "attention.head_count_kv", "attention.key_length", "attention.value_length",
    "attention.type", "attention.output_group_count", "attention.layer_norm_rms_epsilon",
    "attention.sliding_window", "full_attention_interval", "rope.freq_base",
    "rope.dimension_count", "rope.scaling.type", "rope.scaling.factor", "ssm.group_count",
    "ssm.inner_size", "hyper_connection.count", "nextn_predict_layers",
)

#: (name, block, type_size), validated against the measured bits-per-weight of every
#: tensor this module reads (a type whose bpw disagrees comes back as `NAME?!`).  The
#: ids are the vendored ggml enum -- engine/third_party/strata-ggml/ggml/include/ggml.h
#: :389-432 -- and tools/test_l7_hints.py compares this table against that header, so a
#: re-vendor that adds a type fails a test instead of printing a wrong name.
TYPES = {
    0: ("F32", 1, 4), 1: ("F16", 1, 2), 2: ("Q4_0", 32, 12), 3: ("Q4_1", 32, 16),
    6: ("Q5_0", 32, 16), 7: ("Q5_1", 32, 20), 8: ("Q8_0", 32, 34), 9: ("Q8_1", 32, 36),
    10: ("Q2_K", 256, 84), 11: ("Q3_K", 256, 110), 12: ("Q4_K", 256, 144),
    13: ("Q5_K", 256, 176), 14: ("Q6_K", 256, 210), 15: ("Q8_K", 256, 292),
    16: ("IQ2_XXS", 256, 66), 17: ("IQ2_XS", 256, 73), 18: ("IQ3_XXS", 256, 98),
    19: ("IQ1_S", 256, 50), 20: ("IQ4_NL", 32, 18), 21: ("IQ3_S", 256, 110),
    22: ("IQ2_S", 256, 82), 23: ("IQ4_XS", 256, 136), 24: ("I8", 1, 1),
    25: ("I16", 1, 2), 26: ("I32", 1, 4), 27: ("I64", 1, 8), 28: ("F64", 1, 8),
    29: ("IQ1_M", 256, 68), 30: ("BF16", 1, 2), 41: ("Q1_0", 128, 16),
    42: ("Q2_0", 128, 36),
}

#: The four vocabulary arrays.  They live inside the KV block, so reading them in full is
#  still "header only" -- and a vocabulary comparison is the one thing no amount of
#: dimension metadata can stand in for (design 2.3).
FULL_ARRAYS = ("tokenizer.ggml.tokens", "tokenizer.ggml.merges",
               "tokenizer.ggml.token_type", "tokenizer.ggml.scores")

#: A hint over this many bytes has stopped being a hint.  Measured on the three GGUFs on
#: this box: 10.6 KiB / 9.7 KiB / 10.4 KiB, so the mother's 262,144-token window carries a
#: pair for about 2 % (design 3.2) and the budget below is a guard rail, not a target.
DEFAULT_MAX_HINT_BYTES = 65536

_SCALAR_FMT = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?",
               10: "<Q", 11: "<q", 12: "<d"}
_ARRAY_STEP = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
_G_MTP = re.compile(r"\.(nextn|mtp)\.")
_G_BLK = re.compile(r"^blk\.(\d+)\.(.+)$")
_G_EXPS = re.compile(r"^blk\.(\d+)\.ffn_(gate|up|down)_exps\.weight$")
_G_ROUTER = re.compile(r"^blk\.(\d+)\.(ffn_gate_inp|ffn_gate_inp_shexp)\.weight$")


def label(tid, measured_bpw):
    """A ggml type name, or NAME?! when the measured bits-per-weight disagrees."""
    if tid in TYPES:
        nm, blk, tsz = TYPES[tid]
        bpw = 8.0 * tsz / blk
        if measured_bpw is None or abs(bpw - measured_bpw) <= 0.02 * max(bpw, 0.1):
            return nm
        return "%s?!" % nm
    return "id%d" % tid


class Reader(object):
    """A bounded header reader: it only ever asks for a header-sized chunk."""

    def __init__(self, fh):
        self.fh = fh

    def read(self, n):
        b = self.fh.read(n)
        if len(b) != n:
            raise EOFError("short read of %d header bytes" % n)
        return b

    def string(self):
        (ln,) = struct.unpack("<Q", self.read(8))
        return self.read(ln).decode("utf-8", "replace")

    def scalar(self, t):
        if t in _SCALAR_FMT:
            fmt_ = _SCALAR_FMT[t]
            (v,) = struct.unpack(fmt_, self.read(struct.calcsize(fmt_)))
            return v
        if t == 8:
            return self.string()
        raise ValueError("metadata type %d" % t)


def shard_set(pattern):
    """One model = every shard that matches, sorted, never a subset.

    A `N-of-M` name is a promise that the rest sit beside it; finding half a model is a
    refusal, because a hint over half a model would teach a bridge half a model."""
    hits = sorted({p for p in glob.glob(pattern) if os.path.isfile(p)})
    if not hits and os.path.isfile(pattern):
        hits = [pattern]
    if not hits:
        raise IOError("no GGUF shard matches %r" % pattern)
    one = re.match(r"^(.*?)-(\d+)-of-(\d+)\.gguf$", os.path.basename(hits[0]))
    if one and len(hits) != int(one.group(3)):
        raise IOError("%s is shard %s-of-%s and this directory holds %d of them"
                      % (one.group(0), one.group(2), one.group(3), len(hits)))
    return hits


def parse_shard(path, full_array_keys=FULL_ARRAYS):
    """KV metadata + the tensor-info array of one shard.  Payload bytes read: 0."""
    with open(path, "rb") as fh:
        r = Reader(fh)
        if r.read(4) != GGUF_MAGIC:
            raise IOError("not GGUF: %s" % path)
        (version,) = struct.unpack("<I", r.read(4))
        if version >= 2:
            n_tensors, n_kv = struct.unpack("<QQ", r.read(16))
        else:
            n_tensors, n_kv = struct.unpack("<II", r.read(8))
        kvs = {}
        for _ in range(n_kv):
            key = r.string()
            (t,) = struct.unpack("<I", r.read(4))
            if t != 9:
                kvs[key] = r.scalar(t)
                continue
            (et,) = struct.unpack("<I", r.read(4))
            (en,) = struct.unpack("<Q", r.read(8))
            full = key in full_array_keys
            cap = en if full else min(en, 8)
            vals = []
            for _ in range(cap):
                vals.append(r.string() if et == 8 else r.scalar(et))
            step = _ARRAY_STEP.get(et)
            for _ in range(en - cap):          # skipping the array's tail is a seek, not a read
                if et == 8:
                    (ln,) = struct.unpack("<Q", r.read(8))
                    fh.seek(ln, os.SEEK_CUR)
                elif step is not None:
                    fh.seek(step, os.SEEK_CUR)
                else:
                    raise IOError("array element type %d in %s" % (et, path))
            kvs[key] = {"elem_type": et, "n": en, "vals": vals, "full": full}
        infos = []
        for _ in range(n_tensors):
            name = r.string()
            (nd,) = struct.unpack("<I", r.read(4))
            dims = list(struct.unpack("<%dQ" % nd, r.read(8 * nd)))
            (ttype,) = struct.unpack("<I", r.read(4))
            (off,) = struct.unpack("<Q", r.read(8))
            infos.append({"name": name, "dims": dims, "type_id": ttype, "offset": off})
        st = os.fstat(fh.fileno())
        return {"path": path, "version": version, "n_tensors": n_tensors, "n_kv": n_kv,
                "kvs": kvs, "tensors": infos, "data_start": fh.tell(),
                "file_bytes": st.st_size, "mtime": int(st.st_mtime)}


def media_of(path):
    """Which kind of drive this file sits on -- a fact, not a model name.

    The tier answer comes from the kernel's own rotational flag for the block device
    behind st_dev, so it survives a mount rename; a device the kernel does not describe
    says `unknown` rather than guessing SSD."""
    try:
        st = os.stat(path)
    except OSError:
        return "unknown"
    link = "/sys/dev/block/%d:%d" % (os.major(st.st_dev), os.minor(st.st_dev))
    try:
        node = os.path.realpath(link)
    except OSError:
        return "unknown"
    # A filesystem sits on a partition, and the rotational flag lives on the disk above it.
    val = ""
    for _ in range(8):
        cand = os.path.join(node, "queue", "rotational")
        try:
            with open(cand) as fh:
                val = fh.read().strip()
            break
        except OSError:
            node = os.path.dirname(node)
    name = os.path.basename(node)
    if val == "1":
        return "HDD"
    if val == "0":
        return "SSD"
    if name.startswith("nvme") or name.startswith("mmcblk"):
        return "SSD"
    if re.match(r"^hd[a-z]$", name):
        return "HDD"
    if name.startswith("md") or name.startswith("dm-") or name.startswith("loop"):
        return "array"
    return "unknown"


def header_fingerprint(parts):
    """One stable id for a GGUF set: shard sizes + data starts + the header bytes.

    The hash range stops at each shard's data start, so tensor payload bytes hashed: 0.
    The file name is deliberately outside the key -- moving a model directory must not
    re-solve a bridge that was already verified (design 3.4)."""
    h, hdr, tot = hashlib.sha256(), 0, 0
    for i, p in enumerate(parts):
        h.update(b"%d|%d|%d\n" % (i, p["file_bytes"], p["data_start"]))
        with open(p["path"], "rb") as fh:
            left = p["data_start"]
            while left > 0:
                chunk = fh.read(min(1 << 20, left))
                if not chunk:
                    break
                h.update(chunk)
                left -= len(chunk)
        hdr += p["data_start"]
        tot += p["file_bytes"]
    return {"fingerprint": "sha256:" + h.hexdigest()[:32], "header_bytes": hdr, "total_bytes": tot}


def arch_get(arch, suffix):
    """Metadata lookup by trailing key name only -- no architecture prefix is hardcoded."""
    hits = [(k, v) for k, v in arch.items() if k.endswith("." + suffix)]
    if not hits:
        return None, None
    hits.sort(key=lambda kv: len(kv[0]))
    return hits[0]


def axis(dims, want):
    for i, v in enumerate(dims):
        if v == want:
            return i
    return None


def sha_of_full(arch, key):
    v = arch.get(key)
    if not (isinstance(v, dict) and v.get("full")):
        return None
    blob = "\n".join(str(x) for x in v["vals"]).encode("utf-8", "replace")
    return {"n": v["n"], "sha256": hashlib.sha256(blob).hexdigest()}


def merge(shards):
    """Every shard's header, one merged KV view, and the tensor list with measured sizes."""
    parts = [parse_shard(p) for p in shards]
    arch = {}
    for p in parts:
        for k, v in p["kvs"].items():
            arch.setdefault(k, v)
    out = []
    for p in parts:
        ts = sorted(p["tensors"], key=lambda t: t["offset"])
        for i, t in enumerate(ts):
            if i + 1 < len(ts):
                nb, how = ts[i + 1]["offset"] - t["offset"], "delta"
            else:
                nb, how = max(0, p["file_bytes"] - p["data_start"] - t["offset"]), "file-tail"
            ne = 1
            for d in t["dims"]:
                ne *= d
            bpw = (8.0 * nb / ne) if ne else None
            out.append({"name": t["name"], "dims": t["dims"], "type_id": t["type_id"],
                        "type": label(t["type_id"], bpw), "bpw": bpw, "bytes": nb, "how": how,
                        "nelem": ne, "shard": os.path.basename(p["path"]),
                        "offset_MiB": round(t["offset"] / MiB, 2)})
    return parts, arch, out


def suffixes(infos):
    d, glob_ = collections.defaultdict(set), set()
    for t in infos:
        m = _G_BLK.match(t["name"])
        if m:
            d[m.group(2)].add(int(m.group(1)))
        else:
            glob_.add(t["name"])
    return d, glob_


def expert_layers(infos, ec, dff, dmodel):
    """Per layer, the three expert tensors: shape, ggml type, bytes per expert, axes."""
    lay = collections.defaultdict(dict)
    for t in infos:
        m = _G_EXPS.match(t["name"])
        if not m:
            continue
        L, w = int(m.group(1)), m.group(2)
        per = t["bytes"] // ec if ec and t["bytes"] % ec == 0 else None
        lay[L][w] = {"dims": t["dims"], "type": t["type"], "bpw": round(t["bpw"], 4) if t["bpw"] else None,
                     "KiB_per_expert": round(per / KiB, 1) if per else None,
                     "KiB_total": round(t["bytes"] / KiB, 1),
                     "nelem_per_expert": (t["nelem"] // ec) if per else None,
                     "expert_axis": axis(t["dims"], ec), "d_ff_axis": axis(t["dims"], dff),
                     "d_model_axis": axis(t["dims"], dmodel),
                     "shard": t["shard"], "offset_MiB": t["offset_MiB"]}
    for L, kinds in lay.items():
        offs = [k["offset_MiB"] for k in kinds.values() if isinstance(k, dict)]
        kinds["_span_MiB"] = round(max(offs) - min(offs), 2) if offs else 0
    return lay


def routers(infos, ec, dmodel):
    """Where the router matrices sit, and on which axes expert and d_model are."""
    r = collections.defaultdict(list)
    for t in infos:
        m = _G_ROUTER.match(t["name"])
        if not m:
            continue
        r[m.group(2)].append({"layer": int(m.group(1)), "dims": t["dims"], "type": t["type"],
                              "KiB": round(t["bytes"] / KiB, 1), "expert_axis": axis(t["dims"], ec),
                              "d_model_axis": axis(t["dims"], dmodel)})
    return r


def model_portrait(shards):
    """The header-only portrait of one GGUF set (design 3.1's input)."""
    parts, arch, infos = merge(shards)
    _ec_k, ec = arch_get(arch, "expert_count")
    _dm_k, dmodel = arch_get(arch, "embedding_length")
    _df_k, dff = arch_get(arch, "expert_feed_forward_length")
    suf, globs_ = suffixes(infos)
    lay = expert_layers(infos, ec, dff, dmodel)
    arch_vals, kv_shown = {}, {}
    for k in sorted(arch):
        v = arch[k]
        if isinstance(v, dict) and v.get("full"):
            kv_shown[k] = {"elem_type": v["elem_type"], "n": v["n"],
                           "sha256_full": (sha_of_full(arch, k) or {}).get("sha256")}
        else:
            kv_shown[k] = (v[:120] + "..." if isinstance(v, str) and len(v) > 120 else v)
    for s in sorted(set(KNOWN_AXES)):
        k, v = arch_get(arch, s)
        if k is not None:
            arch_vals[s] = {"key": k, "value": v}
    qdist = collections.defaultdict(lambda: {"tensors": 0, "MiB": 0.0, "bpw": set()})
    for L, kinds in lay.items():
        for w in ("gate", "up", "down"):
            k = kinds.get(w)
            if not k:
                continue
            q = qdist[k["type"]]
            q["tensors"] += 1
            q["MiB"] += k["KiB_total"] / 1024.0
            if k["bpw"]:
                q["bpw"].add(k["bpw"])
    per_exp = []
    for L, kinds in lay.items():
        tot = sum(kinds[w]["KiB_per_expert"] for w in ("gate", "up", "down")
                  if w in kinds and kinds[w]["KiB_per_expert"])
        nel = sum(kinds[w]["nelem_per_expert"] for w in ("gate", "up", "down")
                  if w in kinds and kinds[w]["nelem_per_expert"])
        per_exp.append((tot, nel, L))
    combos = collections.Counter()
    for L, kinds in lay.items():
        combos[tuple(kinds[w]["type"] for w in ("down", "gate", "up") if w in kinds)] += 1
    mtp = [t for t in infos if _G_MTP.search("." + t["name"])]
    fp = header_fingerprint(parts)
    return {
        "fingerprint": fp["fingerprint"], "header_bytes": fp["header_bytes"],
        "total_bytes": fp["total_bytes"], "n_tensors": len(infos), "arch": arch_vals,
        "kv_all": kv_shown,
        "shards": [{"file": os.path.basename(p["path"]), "bytes": p["file_bytes"],
                    "header_MiB": round(p["data_start"] / MiB, 2), "n_tensors": p["n_tensors"],
                    "n_kv": p["n_kv"], "media": media_of(p["path"])} for p in parts],
        "expert_layers": {str(L): v for L, v in sorted(lay.items())},
        "expert_quant_distribution": {k: {"tensors": v["tensors"], "MiB": round(v["MiB"], 1),
                                          "bpw": sorted(v["bpw"])} for k, v in sorted(qdist.items())},
        "expert_type_combos_per_layer": {" | ".join(k): n for k, n in combos.most_common()},
        "per_expert_KiB_min": round(min(x[0] for x in per_exp), 1) if per_exp else 0,
        "per_expert_KiB_max": round(max(x[0] for x in per_exp), 1) if per_exp else 0,
        "per_expert_KiB_mean": round(sum(x[0] for x in per_exp) / len(per_exp), 1) if per_exp else 0,
        "per_expert_nelem_mean": int(round(sum(x[1] for x in per_exp) / len(per_exp))) if per_exp else 0,
        "experts_per_128MiB_bank": int(128 * KiB / (sum(x[0] for x in per_exp) / len(per_exp))) if per_exp else 0,
        "expert_layer_span_MiB_min": min((v["_span_MiB"] for v in lay.values()), default=0),
        "expert_layer_span_MiB_max": max((v["_span_MiB"] for v in lay.values()), default=0),
        "router_tensors": routers(infos, ec, dmodel),
        "block_suffix_kinds": {k: {"blocks": len(v), "first": sorted(v)[:6], "last": sorted(v)[-3:]}
                               for k, v in sorted(suf.items())},
        "global_tensors": sorted(globs_),
        "mtp_tensors": [{"name": t["name"], "dims": t["dims"], "type": label(t["type_id"], None),
                         "KiB": round(t["bytes"] / KiB, 1)} for t in mtp][:12],
        "mtp_bytes_MiB": round(sum(t["bytes"] for t in mtp) / MiB, 2),
        "ple_monolith": [{"name": t["name"], "dims": t["dims"], "type": t["type"],
                          "MiB": round(t["bytes"] / MiB, 1), "bpw": round(t["bpw"], 4) if t["bpw"] else None,
                          "shard": t["shard"], "offset_MiB": t["offset_MiB"]}
                         for t in infos if t["name"].startswith("per_layer")],
        "embed_output": [{"name": t["name"], "dims": t["dims"], "type": t["type"],
                          "MiB": round(t["bytes"] / MiB, 1)} for t in infos
                         if t["name"] in ("token_embd.weight", "output.weight")],
    }


def hint_value(v):
    """Numbers and bools pass through; long text becomes a length plus a hash."""
    if isinstance(v, bool) or isinstance(v, int):
        return v
    if isinstance(v, float):
        return round(v, 6)
    s = "" if v is None else str(v)
    if len(s) <= 64:
        return s
    return {"len": len(s), "sha256": hashlib.sha256(s.encode("utf-8", "replace")).hexdigest()[:32]}


def runs(layers):
    """Run-length text for a layer list, so 48 ids cost one short string."""
    out, lo, prev = [], None, None
    for L in sorted(layers):
        if lo is None:
            lo = prev = L
        elif L == prev + 1:
            prev = L
        else:
            out.append("%d-%d" % (lo, prev) if prev != lo else "%d" % lo)
            lo = prev = L
    if lo is not None:
        out.append("%d-%d" % (lo, prev) if prev != lo else "%d" % lo)
    return ",".join(out)


def _sig_key(row):
    return json.dumps(dict((w, dict((k, row[w][k]) for k in
                                    ("dims", "type", "bpw", "KiB_per_expert", "nelem_per_expert")))
                           for w in ("down", "gate", "up") if w in row), sort_keys=True)


def hint_body(portrait, role="mother"):
    """The 18-key hint (design 3.1) for one portrait.  `role` is a label, never a branch."""
    kv = portrait["kv_all"]
    ns = str(kv.get("general.architecture", "") or "")
    axes, arrays = {}, {}
    for k in sorted(kv):
        v = kv[k]
        if isinstance(v, dict) and "n" in v:
            arrays[k] = {"n": v["n"], "sha256": (v.get("sha256_full") or "")[:32] or None}
            continue
        if k == "general.architecture" or k.startswith("tokenizer."):
            continue
        if k.startswith("general.") and k not in HINT_SKIP_GENERAL:
            continue
        axes[k[len(ns) + 1:] if ns and k.startswith(ns + ".") else k] = hint_value(v)

    def av(s):
        e = portrait["arch"].get(s)
        return e["value"] if e else None

    lay = dict((int(L), v) for L, v in portrait["expert_layers"].items())
    sig_id, sigs = {}, []
    for L in sorted(lay):
        row = lay[L]
        core = dict((w, dict((k, row[w][k]) for k in ("dims", "type", "bpw", "KiB_per_expert", "nelem_per_expert")))
                    for w in ("down", "gate", "up") if w in row)
        key = _sig_key(row)
        sid = sig_id.get(key)
        if sid is None:
            sid = "sig%d" % len(sigs)
            sig_id[key] = sid
            sigs.append(dict([("sig", sid)] + list(core.items()) +
                              [("n_layers", 0), ("layers", []), ("span_MiB", [])]))
        s = sigs[int(sid[3:])]
        s["n_layers"] += 1
        s["layers"].append(L)
        s["span_MiB"].append(round(row.get("_span_MiB", 0.0), 2))
    for s in sigs:
        s["layers"] = runs(s["layers"])
        s["span_MiB"] = {"min": min(s["span_MiB"]), "max": max(s["span_MiB"])}

    rts = {}
    for name, rows in (portrait["router_tensors"].items() if isinstance(portrait["router_tensors"], dict) else []):
        groups = {}
        for r in rows:
            g = groups.setdefault((json.dumps(r["dims"]), r["type"]),
                                  {"dims": r["dims"], "type": r["type"], "KiB_each": r["KiB"],
                                   "expert_axis": r.get("expert_axis"), "d_model_axis": r.get("d_model_axis"),
                                   "n_layers": 0, "layers": []})
            g["n_layers"] += 1
            g["layers"].append(r["layer"])
        rts[name] = [dict(g, layers=runs(g["layers"])) for g in groups.values()]

    tok = dict((k, v) for k, v in kv.items() if k.startswith("tokenizer."))

    def arr(k):
        v = tok.get(k)
        return {"n": v["n"], "sha256": (v.get("sha256_full") or "")[:32]} if isinstance(v, dict) else None

    tmpl = str(tok.get("tokenizer.chat_template", "") or "")
    body = {
        "hint_schema_version": HINT_SCHEMA_VERSION,
        "role": role,
        "identity": {
            "display_name": str(kv.get("general.name", "") or ""),
            "arch_namespace": ns,
            "fingerprint": portrait.get("fingerprint"),
            "total_bytes": portrait.get("total_bytes"),
            "header_bytes": portrait.get("header_bytes"),
            "n_tensors": portrait["n_tensors"],
            "shards": [{"name": s["file"], "bytes": s["bytes"], "media": s["media"],
                        "tensors": s["n_tensors"]} for s in portrait["shards"]],
        },
        "dims": {
            "d_model": av("embedding_length"), "d_ff_expert": av("expert_feed_forward_length"),
            "d_ff_shared_expert": av("expert_shared_feed_forward_length"),
            "d_ff_dense": av("feed_forward_length"),
            "expert_count": av("expert_count"), "expert_used_count": av("expert_used_count"),
            "shared_expert_count": av("expert_shared_count"), "block_count": av("block_count"),
            "vocab_size_arrays": (arr("tokenizer.ggml.tokens") or {}).get("n"),
        },
        "attention": {
            "head_count": av("attention.head_count"), "head_count_kv": av("attention.head_count_kv"),
            "key_length": av("attention.key_length"), "value_length": av("attention.value_length"),
            "output_group_count": av("attention.output_group_count"),
            "attention_type_key_present": "attention.type" in axes,
            "full_attention_interval": av("full_attention_interval"),
            "context_length": av("context_length"), "rope_freq_base": av("rope.freq_base"),
            "rope_dimension_count": av("rope.dimension_count"),
            "rms_epsilon": axes.get("attention.layer_norm_rms_epsilon"),
        },
        "recurrence_and_extras": {
            "ssm_group_count": av("ssm.group_count"), "ssm_inner_size": av("ssm.inner_size"),
            "hyper_connection_count": av("hyper_connection.count"),
            "nextn_predict_layers": av("nextn_predict_layers"),
        },
        "vocab": {
            "tokens": arr("tokenizer.ggml.tokens"), "merges": arr("tokenizer.ggml.merges"),
            "token_type": arr("tokenizer.ggml.token_type"), "scores": arr("tokenizer.ggml.scores"),
            "pre": hint_value(tok.get("tokenizer.ggml.pre")), "algo": hint_value(tok.get("tokenizer.ggml.model")),
            "bos_id": tok.get("tokenizer.ggml.bos_token_id"), "eos_id": tok.get("tokenizer.ggml.eos_token_id"),
            "pad_id": tok.get("tokenizer.ggml.padding_token_id"),
            "add_bos": tok.get("tokenizer.ggml.add_bos_token"),
            "chat_template_bytes": len(tmpl),
            "chat_template_sha256": hashlib.sha256(tmpl.encode("utf-8", "replace")).hexdigest()[:32],
        },
        "experts": {
            "signature_table": sigs,
            "signature_per_layer": dict((str(L), sig_id[_sig_key(lay[L])]) for L in sorted(lay)),
            "per_expert_KiB": {"min": portrait["per_expert_KiB_min"], "max": portrait["per_expert_KiB_max"],
                               "mean": portrait["per_expert_KiB_mean"]},
            "per_expert_nelem_mean": portrait["per_expert_nelem_mean"],
            "quant_type_combo_counts": portrait["expert_type_combos_per_layer"],
        },
        "banking": {
            "experts_per_128MiB_bank": portrait["experts_per_128MiB_bank"],
            "expert_layer_span_MiB": {"min": round(portrait["expert_layer_span_MiB_min"], 2),
                                      "max": round(portrait["expert_layer_span_MiB_max"], 2)},
            "note": "offsets are per shard; gate / up / down of one expert may sit far apart",
        },
        "router": rts,
        "block_tensor_suffixes": dict((k, {"blocks": v["blocks"], "sample_layers": ",".join(
            str(x) for x in v["first"][:3] + v["last"][-1:])}) for k, v in portrait["block_suffix_kinds"].items()),
        "global_tensors": portrait["global_tensors"],
        "embed_output": portrait["embed_output"],
        "ple": portrait["ple_monolith"],
        "mtp": {"tensors": portrait["mtp_tensors"], "bytes_MiB": portrait["mtp_bytes_MiB"]},
        "kv_axes": axes,
        "unknown_axes": sorted(k for k in axes if k not in KNOWN_AXES),
    }
    own = len(json.dumps(body, ensure_ascii=False, sort_keys=True,
                         separators=(",", ":")).encode("utf-8"))
    body["size"] = {"hint_bytes_compact": own,
                    "tokens_estimate": {"bytes_div_4": int(own / 4), "bytes_div_3": int(own / 3)},
                    "estimate_note": "ASCII JSON heuristic; the two size fields above add ~120 bytes"}
    return body


def hint_json(body, indent=None):
    """The one serialization the cache key was measured on: sorted keys, no drift."""
    return json.dumps(body, ensure_ascii=False, sort_keys=True, indent=indent,
                      separators=(",", ":") if indent is None else (", ", ": "))


def hint_for(pattern, role="mother"):
    """Shard set -> portrait -> hint body, in one call."""
    portrait = model_portrait(shard_set(pattern))
    return portrait, hint_body(portrait, role)


def measure_tokens(text, cmd, timeout=120):
    """Optional real-tokenizer hook: pipe the hint into *cmd*, read one integer back.

    The heuristic in `size.tokens_estimate` is a byte count divided by four; a run that
    wants the real number passes its own tokenizer (design 3.2), and this never guesses
    a count the counter did not print."""
    try:
        p = subprocess.run(cmd, shell=True, input=text.encode("utf-8"),
                           stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=timeout)
    except (OSError, subprocess.SubprocessError) as exc:
        raise IOError("the token counter could not run: %s" % exc)
    if p.returncode != 0:
        raise IOError("the token counter exited %d: %s"
                      % (p.returncode, p.stderr.decode("utf-8", "replace").strip()[:200]))
    out = p.stdout.decode("utf-8", "replace").strip().split()
    if not out:
        raise IOError("the token counter printed nothing on stdout")
    try:
        return int(out[-1])
    except ValueError:
        raise IOError("the token counter printed %r, which is not a token count" % out[-1])


# --------------------------------------------------------- artifact bundles (design 15.2, 15.3, 15.4)
#
# One external capability arrives as 1..N files: a single file that carries three components, four
# files that carry the same three plus a shared encoder, or two shards of one model.  The bundle
# contract is one shape for all of them, and the two numbers that decide everything come out of the
# header and nothing else:
#
#   * ``node_fingerprint``   -- which one component this is.  A path, a directory and an update time
#                              sit outside it, so a component shared by two bundles keeps one
#                              identity and is distilled once (design 15.6).  It is the donor half of
#                              the cache key in tools/l7_scaffold.py:153, exactly where a GGUF
#                              donor's header fingerprint sits today.
#   * ``bundle_fingerprint`` -- which set of components this is, sorted, so the same set assembled in
#                              another order is the same bundle.
#
# A GGUF member keeps the fingerprint this module has always answered and the full 18-key portrait,
# so a pair that went through Step 7b hits the same cache key through the bundle door.  A
# tensor-index member gets the same *skeleton* filled mechanically from its own index: the harness
# reads ``dims.block_count`` and ``dims.expert_count`` out of a donor hint and nothing else
# (tools/l7_scaffold.py:553, tools/l7_distill.py:617), so what lands there is measured, is labelled
# as mechanical, and is never a model word.
#
# Payload bytes read: 0.  A member that is not one of the two framings is refused after eight bytes.

ARTIFACT_SCHEMA_VERSION = 1

#: the window the mother is asked to write inside.  The runner passes it as --max-hint-bytes; it is
#  named here too so a bundle that would not fit is a refusal at extraction time, not a truncated
#  prompt at synthesis time (run/20261226-022024 is what the second one cost).
PROMPT_BUDGET_BYTES = 24576

NODE_TAG = b"artifact-node-v1"
BUNDLE_TAG = b"artifact-bundle-v1"
MEMBER_TAG = b"artifact-member-v1"

_ROOT_CLUSTER = "(root)"

#: how many shape classes and leaf suffixes one node carries in its hint.  A node with 1,680 tensors
#  still fits a window when it answers with its top classes; the full index is hashed into the
#  fingerprint either way, so trimming the prose never trims the identity.
NODE_SHAPE_CLASSES = 3
NODE_LEAF_SUFFIXES = 3
NODE_OVER_BANK_ROWS = 3

#: how many real tensor names one node hint carries.  A bridge is allowed to read only rows the hint
#  names, so this is the row vocabulary -- nine was the smallest set that covered the clusters measured
#  in design 15.1 (one leaf suffix per shape class, plus the widest rows).
NODE_NAME_SAMPLES = 9
#: A shape class also names two of the rows that carry it, spelled exactly as the donor spells them.
#: `leaf_suffixes` drop every number (`leaf_suffix_of`), so they label a shape but cannot be read;
#: run/20261226-192334 is what a bridge that read one as a row cost (staging refused before a byte).
NODE_NAME_EXAMPLES = 2


def _parts(name):
    return str(name or "").split(".")


def cluster_of(name):
    """The first name component, which is where components hide in every framing measured so far."""
    head = _parts(name)[0] if str(name or "") else ""
    return head or _ROOT_CLUSTER


def block_index_of(name):
    """The first bare integer component, or None.  Nothing here knows what a block is called."""
    for part in _parts(name):
        if part.isdigit():
            return int(part)
    return None


def leaf_suffix_of(name, cluster=None):
    """The name with the cluster prefix and any block number taken out -- one leaf suffix."""
    parts = _parts(name)
    if cluster and parts and parts[0] == cluster:
        parts = parts[1:]
    return ".".join(p for p in parts if not p.isdigit()) or _ROOT_CLUSTER


def _shard_tensor_bytes(parsed):
    """Exact bytes per GGUF tensor: the delta between consecutive offsets inside one shard."""
    infos = parsed["tensors"]
    if not infos:
        return []
    order = sorted(range(len(infos)), key=lambda i: int(infos[i]["offset"]))
    out = {}
    for pos, idx in enumerate(order):
        nxt = (int(infos[order[pos + 1]]["offset"]) if pos + 1 < len(order)
               else int(parsed["file_bytes"]) - int(parsed["data_start"]))
        out[idx] = max(nxt - int(infos[idx]["offset"]), 0)
    return [out[i] for i in range(len(infos))]


def member_tag_of(path, file_size, header_bytes):
    """One file's identity without its name: size plus where its header ends."""
    h = hashlib.sha256()
    h.update(b"%s|%d|%d" % (MEMBER_TAG, int(file_size), int(header_bytes)))
    return h.hexdigest()[:16]


def gguf_member(paths):
    """One GGUF model (all of its shards) as a bundle member: rows, fingerprint, full portrait."""
    parsed = [parse_shard(p) for p in paths]
    rows = []
    for info in parsed:
        sizes = _shard_tensor_bytes(info)
        tag = member_tag_of(info["path"], info["file_bytes"], info["data_start"])
        for i, t in enumerate(info["tensors"]):
            dtype = TYPES.get(int(t["type_id"]), ("NAME?!", 1, 4))[0]
            rows.append({"name": t["name"], "dtype": dtype, "shape": [int(x) for x in t["dims"]],
                         "off": int(info["data_start"]) + int(t["offset"]), "bytes": int(sizes[i]),
                         "member": tag})
    portrait = model_portrait(list(paths))
    fp = header_fingerprint([{"path": p["path"], "file_bytes": p["file_bytes"],
                              "data_start": p["data_start"]} for p in parsed])
    tags = sorted(set(r["member"] for r in rows))
    return {"kind": "model", "framing": "gguf", "paths": list(paths), "rows": rows,
            "member_tags": tags, "fingerprint": fp["fingerprint"],
            "total_bytes": fp["total_bytes"], "header_bytes": fp["header_bytes"],
            "n_tensors": len(rows), "portrait": portrait,
            "media": [media_of(p) for p in paths]}


def index_member(path):
    """One tensor-index file as a bundle member.  Header only; the payload is never opened here."""
    index = artifact_reader().read_index(path)
    tag = member_tag_of(path, index["file_size"], index["header_bytes"])
    rows = [{"name": r["name"], "dtype": r["dtype"], "shape": list(r["shape"]), "off": int(r["off"]),
             "bytes": int(r["bytes"]), "member": tag} for r in index["tensors"].values()]
    return {"kind": "model", "framing": "tensor-index", "paths": [path], "rows": rows,
            "member_tags": [tag], "fingerprint": "", "total_bytes": index["file_size"],
            "header_bytes": index["header_bytes"], "n_tensors": index["n_tensors"],
            "metadata_keys": index["metadata_keys"], "media": [media_of(path)]}


def artifact_reader():
    """The framing reader, imported late so this module stays importable without its neighbour."""
    global _ARTIFACT_READER
    try:
        _ARTIFACT_READER
    except NameError:
        _ARTIFACT_READER = None
    if _ARTIFACT_READER is None:
        try:
            import l7_artifact as la                        # tools/ on sys.path
        except ImportError:
            sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
            import l7_artifact as la
        _ARTIFACT_READER = la
    return _ARTIFACT_READER


_ARTIFACT_READER = None


def _shard_group_key(path):
    """Files that are shards of one model group together: the N-of-M number is replaced, not read."""
    d, leaf = os.path.split(os.path.abspath(path))
    return (d, re.sub(r"\d+-of-\d+", "*", leaf))


def bundle_members(paths):
    """1..N files -> members.  A split model is one member; a foreign container is refused."""
    la = artifact_reader()
    gguf_groups, singles, refused = {}, [], []
    for path in paths:
        got = la.sniff(path)
        if got["container"] == la.CONTAINER_GGUF:
            gguf_groups.setdefault(_shard_group_key(path), []).append(os.path.abspath(path))
        elif got["container"] == la.CONTAINER_INDEX:
            singles.append(os.path.abspath(path))
        else:
            refused.append({"path": os.path.abspath(path), "why": got["why"],
                            "bytes_read": got["bytes_read"]})
    members = []
    for key in sorted(gguf_groups):
        hits = sorted(gguf_groups[key])
        probe = os.path.basename(hits[0])
        want = re.match(r"^(.*?)-(\d+)-of-(\d+)\.gguf$", probe)
        if want and len(hits) != int(want.group(3)):
            raise IOError("%s is shard %s-of-%s and this bundle carries %d of them"
                          % (probe, want.group(2), want.group(3), len(hits)))
        members.append(gguf_member(hits))
    for path in singles:
        members.append(index_member(path))
    return members, refused


def node_fingerprint(rows, member_tags):
    """Which one component this is: sorted index rows plus the files they came from.

    A path, an update time and a packaging note are outside this hash, so moving a directory costs
    nothing and requantizing the weights costs everything -- the same rule header_fingerprint:251
    keeps for a GGUF, applied to a subset of one file's tensors."""
    h = hashlib.sha256()
    h.update(b"%s|%d\n" % (NODE_TAG, len(rows)))
    for tag in sorted(member_tags):
        h.update(b"member:%s\n" % str(tag).encode("ascii", "replace"))
    for row in sorted(rows, key=lambda r: (str(r["member"]), str(r["name"]))):
        h.update(b"%s|%s|%s|%d|%d\n" % (str(row["member"]).encode("ascii", "replace"),
                                        str(row["name"]).encode("utf-8", "replace"),
                                        str(row["dtype"]).encode("ascii", "replace"),
                                        int(row["off"]), int(row["bytes"])))
        h.update(b"shape:[%s]\n" % ",".join(str(int(x)) for x in row["shape"]).encode("ascii", "replace"))
    return "sha256:" + h.hexdigest()[:32]


def bundle_fingerprint(node_fps):
    h = hashlib.sha256()
    h.update(b"%s\n" % BUNDLE_TAG)
    for fp in sorted(str(x) for x in node_fps):
        h.update(fp.encode("ascii", "replace") + b"\n")
    return "sha256:" + h.hexdigest()[:32]


def _dim_mode(rows, axis=0):
    counts = {}
    for row in rows:
        shape = row.get("shape") or []
        if len(shape) <= int(axis):
            continue
        counts[int(shape[axis])] = counts.get(int(shape[axis]), 0) + 1
    if not counts:
        return None
    return sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))[0][0]


def _other_dim(rows, avoid=None):
    """The most common dim behind the first one -- a second mechanical width, never a guess about it."""
    counts = {}
    for row in rows:
        shape = row.get("shape") or []
        for axis in range(1, len(shape)):
            value = int(shape[axis])
            if avoid is not None and value == avoid:
                continue
            counts[value] = counts.get(value, 0) + 1
    if not counts:
        return None
    return sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))[0][0]


def _shape_classes(rows, keep=NODE_SHAPE_CLASSES):
    """The heaviest distinct (dtype, shape) pairs in a node, with the leaf suffixes that carry them."""
    table = {}
    for row in rows:
        key = (str(row["dtype"]), tuple(int(x) for x in (row["shape"] or [])))
        cell = table.setdefault(key, {"dtype": key[0], "shape": list(key[1]), "count": 0,
                                      "bytes": 0, "values": 0, "leaves": set(), "names": []})
        cell["count"] += 1
        cell["bytes"] += int(row["bytes"])
        cell["values"] += 1
        cell["leaves"].add(leaf_suffix_of(row["name"], cluster_of(row["name"])))
        cell["names"].append((int(row["bytes"]), str(row["name"])))
    out = []
    for cell in sorted(table.values(), key=lambda c: (-c["bytes"], str(c["dtype"]), list(c["shape"]))):
        nelem = 1
        for d in cell["shape"]:
            nelem *= max(int(d), 0)
        out.append({"dims": cell["shape"], "type": cell["dtype"],
                    "bpw": round((cell["bytes"] * 8.0) / (max(nelem, 1) * max(cell["count"], 1)), 4),
                    "KiB_per_expert": round(cell["bytes"] / 1024.0 / max(cell["count"], 1), 2),
                    "nelem_per_expert": nelem, "n_tensors": cell["count"],
                    "leaf_suffixes": sorted(cell["leaves"])[:NODE_LEAF_SUFFIXES],
                    # the same shape, spelled as a row the reader can actually open
                    "name_examples": [n for _b, n in
                                      sorted(cell["names"], key=lambda x: (-x[0], x[1]))
                                      [:NODE_NAME_EXAMPLES]]})
    return out


def member_nodes(member, la):
    """A member's components: mechanical clusters of its own tensor index, each with its own identity.

    Clustering is a *hint* about where the seams are, not a decision: the mother solves the stage
    graph from these rows (design 15.3), and any regrouping it answers is re-hashed from the rows it
    names, so a different partition is a different fingerprint rather than a special case."""
    per = {}
    for row in member["rows"]:
        per.setdefault(cluster_of(row["name"]), []).append(row)
    nodes = []
    for cluster in sorted(per):
        rows = per[cluster]
        tags = sorted(set(r["member"] for r in rows))
        tensor_bytes = sum(int(r["bytes"]) for r in rows)
        blocks = sorted(set(x for x in (block_index_of(r["name"]) for r in rows) if x is not None))
        classes = _shape_classes(rows)
        over = sorted((r for r in rows if int(r["bytes"]) > la.BANK_BYTES),
                      key=lambda r: -int(r["bytes"]))
        dtypes = {}
        for row in rows:
            dtypes[str(row["dtype"])] = dtypes.get(str(row["dtype"]), 0) + 1
        nodes.append({
            "cluster": cluster, "rows": rows, "member_tags": tags,
            "fingerprint": node_fingerprint(rows, tags),
            "n_tensors": len(rows), "bytes": int(tensor_bytes),
            "banks": (int(tensor_bytes) + la.BANK_BYTES - 1) // la.BANK_BYTES,
            "block_indices": (blocks[:1] + blocks[-1:]) if blocks else [],
            "block_count": len(blocks) if blocks else 1,
            "dtypes": dtypes,
            "unknown_dtypes": sorted(k for k in dtypes if not la.decodable(k)),
            "max_tensor_bytes": max((int(r["bytes"]) for r in rows), default=0),
            "over_bank_rows": [{"leaf": leaf_suffix_of(r["name"], cluster), "bytes": int(r["bytes"]),
                                "slices": len(la.slice_ranges(r["off"], r["bytes"])),
                                "dtype": str(r["dtype"])} for r in over[:NODE_OVER_BANK_ROWS]],
            "over_bank_count": len(over),
            "slices_total": sum(len(la.slice_ranges(r["off"], r["bytes"])) for r in rows),
            "shape_classes": classes,
            "d_model": _dim_mode([r for r in rows if len(r["shape"]) >= 2]),
            "d_ff_expert": _other_dim([r for r in rows if len(r["shape"]) >= 2],
                                      _dim_mode([r for r in rows if len(r["shape"]) >= 2])),
        })
    return nodes


#: A name index is the honest size for a real node: the widest specimen measured 112 skeletons
#: (7,502 B of JSON), so a node hint can name every row family it carries and still sit inside one
#: 24 KiB prompt budget.  Past the cap the index says so, and the sandbox falls back to the (always
#: complete) leaf suffixes instead of refusing a name it simply never saw.
NODE_NAME_SKELETONS = 256
NODE_LEAF_SUFFIXES = 256


def name_skeleton(name):
    """One row name with every numeric component folded to ``*`` and runs of ``*`` collapsed.

    A bridge writes one literal name and the reader looks that literal up, so the useful question is not
    "does this family exist" but "could a real row spell exactly this": ``blocks.7.attn.q.weight`` and
    ``blocks.*.attn.q.weight`` answer yes, ``blk.2.ffn_gate_exps.weight`` beside a donor that has never
    carried a ``blk.`` answers no.
    """
    out = []
    for part in _parts(name):
        folded = "*" if part.isdigit() else part
        if folded == "*" and out and out[-1] == "*":
            continue
        out.append(folded)
    return ".".join(out)


def _name_index(rows, cluster, cap=NODE_NAME_SKELETONS, suffix_cap=NODE_LEAF_SUFFIXES):
    """(skeletons, truncated, leaf_suffixes): every way a row of this node can be spelled.

    Both lists come out of the header index alone -- no platter, no tensor body -- so they are a fact
    about this donor rather than a guess about its architecture.
    """
    skels, suffixes = set(), set()
    for row in rows:
        name = str(row["name"])
        skels.add(name_skeleton(name))
        suffixes.add(leaf_suffix_of(name, cluster))
    skel_list = sorted(skels)
    truncated = len(skel_list) > int(cap)
    suffixed = sorted(suffixes)
    return (skel_list[:int(cap)], bool(truncated), suffixed[:int(suffix_cap)])


def _name_samples(rows, la, keep=NODE_NAME_SAMPLES):
    """The widest rows under one leaf suffix, named as the donor names them."""
    by = {}
    for row in sorted(rows, key=lambda r: (-int(r["bytes"]), str(r["name"]))):
        leaf = leaf_suffix_of(row["name"], cluster_of(row["name"]))
        if len(by.setdefault(leaf, [])) < 3:
            by[leaf].append(str(row["name"]))
    out = []
    for leaf in sorted(by, key=lambda k: (-len(by[k]), k)):
        out.extend(by[leaf])
    return sorted(set(out))[:int(keep)]


def node_hint(member, node, role="donor", summarize=False):
    """One component as a donor hint: the same skeleton a GGUF donor answers with, measured here."""
    la = artifact_reader()
    index = _name_index(node["rows"], node["cluster"])
    classes = node["shape_classes"][:1] if summarize else node["shape_classes"]
    named = ("gate", "up", "down")
    row = {}
    for key, cell in zip(named, classes):
        row[key] = dict(cell)
    sig = dict([("sig", "sig0"), ("n_layers", int(node["block_count"])),
                ("layers", [0] if node["block_indices"] else [])] + list(row.items()) +
               [("layers_seen", node["block_indices"]),
                ("span_MiB", {"min": round(node["bytes"] / float(GIB) / max(node["block_count"], 1), 3),
                              "max": round((node["max_tensor_bytes"]) / float(MiB), 3)})])
    unknown = sorted(set(["artifact.framing.%s" % member["framing"]] +
                         ["artifact.dtype.%s" % d for d in node["unknown_dtypes"]] +
                         (["artifact.tensor_wider_than_a_bank"] if node["over_bank_count"] else []) +
                         (["artifact.no_block_indices"] if not node["block_indices"] else [])))
    hint = {
        "artifact_schema_version": ARTIFACT_SCHEMA_VERSION,
        "hint_kind": "artifact-node",
        "role": role,
        "identity": {
            "display_name": "", "arch_namespace": "container/%s" % member["framing"],
            "fingerprint": node["fingerprint"], "total_bytes": int(member["total_bytes"]),
            "header_bytes": int(member["header_bytes"]), "n_tensors": int(node["n_tensors"]),
            "shards": [{"name": os.path.basename(p), "bytes": int(member["total_bytes"]),
                        "media": (member["media"] or ["unknown"]), "tensors": int(node["n_tensors"])}
                       for p in member["paths"]],
        },
        "dims": {"d_model": node["d_model"], "d_ff_expert": node["d_ff_expert"],
                 "d_ff_dense": None, "expert_count": 1, "expert_used_count": None,
                 "shared_expert_count": None, "block_count": int(node["block_count"]),
                 "vocab_size_arrays": None},
        "experts": {"signature_table": [sig],
                    "signature_per_layer": dict((str(i), "sig0") for i in (node["block_indices"] or [0])),
                    "note": "gate / up / down here are the heaviest shapes this node carries: read them "
                            "by the names in name_examples (and artifact.name_samples), because a "
                            "leaf_suffixes entry has its numbers removed and is a shape label, not a row; "
                            "which projection is a residual and which is a channel map is the mother's "
                            "decision, not a branch key"},
        "banking": {"unit_bytes": int(la.BANK_BYTES), "banks": int(node["banks"]),
                    "slices_total": int(node["slices_total"]),
                    "max_tensor_bytes": int(node["max_tensor_bytes"]),
                    "over_bank_tensors": int(node["over_bank_count"]),
                    "over_bank_rows": [] if summarize else node["over_bank_rows"],
                    "note": "one tensor can be wider than one bank, so the cut runs inside a tensor"},
        "artifact": {"framing": member["framing"], "member_tags": node["member_tags"],
                     "cluster": node["cluster"],
                     # the rows a bridge may ask for, spelled the way the donor spells them: a sandbox
                     # that answered any name at all let a bridge invent one and crash on the platter
                     "name_samples": ([] if summarize else
                                      _name_samples(node["rows"], la)),
                     # the whole name space, folded: the sandbox refuses a row this donor cannot spell,
                     # and an invented name costs a repair round here instead of a crash on the platter
                     "name_skeletons": ([] if summarize else index[0]),
                     "name_skeletons_truncated": bool(index[1]),
                     "leaf_suffixes": ([] if summarize else index[2]),
                     "dtype_counts": ({} if summarize else dict(sorted(node["dtypes"].items()))),
                     "leaf_suffix_count": len(set(leaf_suffix_of(r["name"], node["cluster"])
                                                  for r in node["rows"])),
                     "name_skeleton_count": len(set(name_skeleton(r["name"]) for r in node["rows"])),
                     "shape_class_count": len(_shape_classes(node["rows"])),
                     "metadata_keys": []},
        "unknown_axes": unknown,
    }
    blob = hint_json(hint)
    hint["size"] = {"hint_bytes_compact": len(blob.encode("utf-8")),
                    "tokens_estimate": {"bytes_div_4": len(blob) // 4, "bytes_div_3": len(blob) // 3}}
    return hint


def gguf_node_hint(member, role="donor"):
    """A GGUF member is its own node, with the 18-key portrait Step 7b was graded on: one door."""
    body = hint_body(member["portrait"], role)
    return body


def node_census(entry):
    """One node in the fewest bytes that still answer "what is this, how big, how many cuts".

    The stage graph is solved from these rows, and the per-node bridge is written from the node's own
    hint (written beside the census, one file per component).  A mother never reads seventeen full
    portraits in one prompt, and a bundle that would not fit a window is a census over a window
    rather than a truncated bridge (run/20261226-022024 is what the second one cost)."""
    hint = entry.get("hint") or {}
    dims = hint.get("dims") or {}
    # the census is the only thing a wide bundle can put in the window, and a component with no file
    # name beside it cannot be read: the shard names ride in the census row, not only in the hint
    names = [str(x) for x in (entry.get("member_names") or [])]
    bank = hint.get("banking") or {}
    art = hint.get("artifact") or {}
    if hint.get("hint_kind") == "artifact-node":
        return {"fingerprint": entry["fingerprint"], "framing": entry["framing"],
                "member_names": names,
                "cluster": entry["cluster"], "bytes": int(entry["bytes"]),
                "banks": int(entry["banks"]), "n_tensors": int(entry["n_tensors"]),
                "block_count": dims.get("block_count"), "d_model": dims.get("d_model"),
                "d_ff_expert": dims.get("d_ff_expert"),
                "dtype_names": sorted((art.get("dtype_counts") or {}).keys()) or ["(see hint)"],
                "max_tensor_bytes": int(bank.get("max_tensor_bytes") or 0),
                "over_bank_tensors": int(bank.get("over_bank_tensors") or 0),
                "slices_total": int(bank.get("slices_total") or 0),
                "leaf_suffix_count": int(art.get("leaf_suffix_count") or 0),
                "shape_class_count": int(art.get("shape_class_count") or 0),
                "unknown_axes": list(hint.get("unknown_axes") or [])}
    return {"fingerprint": entry["fingerprint"], "framing": entry["framing"],
            "member_names": names,
            "cluster": "(model)", "bytes": int(entry["bytes"]), "banks": int(entry["banks"]),
            "n_tensors": int(entry["n_tensors"]),
            "block_count": ((hint.get("dims") or {}).get("block_count")),
            "d_model": ((hint.get("dims") or {}).get("d_model")),
            "d_ff_expert": ((hint.get("dims") or {}).get("d_ff_expert")),
            "display_name": (hint.get("identity") or {}).get("display_name", ""),
            "shards": len(((hint.get("identity") or {}).get("shards")) or []),
            "unknown_axes": list(hint.get("unknown_axes") or [])[:8]}


def bundle_hint(paths, role="donor", max_hint_bytes=DEFAULT_MAX_HINT_BYTES, include_hints=True):
    """The bundle document: members, one fingerprint per component, and the hints beside them.

    `include_hints` carries the full portrait of every component inside the bundle document.  When
    that would not fit the window it is dropped, and the components are still written one file each
    by --node-out-dir: the bridge for one component is asked for with one node hint, and the stage
    graph is solved from the census.  Nothing is trimmed out of a fingerprint (design 15.2)."""
    la = artifact_reader()
    members, refused = bundle_members(paths)
    if not members:
        raise IOError("this bundle carries nothing readable: %s"
                      % "; ".join("%s (%s)" % (r["path"], r["why"]) for r in refused))
    entries = []
    for member in members:
        names = sorted(os.path.basename(str(p)) for p in member["paths"])
        if member["framing"] == "gguf":
            entries.append({"fingerprint": member["fingerprint"], "framing": "gguf",
                            "member_names": names,
                            "hint": gguf_node_hint(member, role),
                            "bytes": int(member["total_bytes"]),
                            "banks": (int(member["total_bytes"]) + la.BANK_BYTES - 1) // la.BANK_BYTES,
                            "n_tensors": int(member["n_tensors"]), "cluster": "(model)",
                            "member_tags": member["member_tags"]})
        else:
            for node in member_nodes(member, la):
                entries.append({"fingerprint": node["fingerprint"], "framing": member["framing"],
                                "member_names": names,
                                "hint": node_hint(member, node, role),
                                "bytes": int(node["bytes"]), "banks": int(node["banks"]),
                                "n_tensors": int(node["n_tensors"]), "cluster": node["cluster"],
                                "member_tags": node["member_tags"]})
    entries.sort(key=lambda e: str(e["fingerprint"]))
    node_fps = [e["fingerprint"] for e in entries]
    bundle_fp = bundle_fingerprint(node_fps)
    per_node_bytes = dict((str(e["fingerprint"]), len(hint_json(e["hint"]).encode("utf-8")))
                          for e in entries)

    def build(with_hints):
        rows = []
        for e in entries:
            row = node_census(e)
            if with_hints:
                row["hint"] = e["hint"]
            rows.append(row)
        doc = {
            "artifact_schema_version": ARTIFACT_SCHEMA_VERSION,
            "hint_kind": "artifact-bundle",
            "role": role,
            "bundle": {"files": len(paths), "members": len(members), "nodes": len(entries),
                       "total_bytes": sum(int(m["total_bytes"]) for m in members),
                       "banks_128MiB_total": sum(int(e["banks"]) for e in entries),
                       "bundle_fingerprint": bundle_fp,
                       "framing_counts": dict(sorted(_count_framings(members).items())),
                       "media_counts": dict(sorted(_count_media(members).items())),
                       "carries_hints": bool(with_hints),
                       "refused": refused},
            "identity": {"display_name": "", "arch_namespace": "bundle/members",
                         "fingerprint": bundle_fp,
                         "total_bytes": sum(int(m["total_bytes"]) for m in members),
                         "header_bytes": sum(int(m["header_bytes"]) for m in members),
                         "n_tensors": sum(int(m["n_tensors"]) for m in members),
                         "shards": [{"name": os.path.basename(p), "bytes": int(m["total_bytes"]),
                                     "media": (m["media"] or ["unknown"])[0],
                                     "tensors": int(m["n_tensors"])}
                                    for m in members for p in m["paths"]]},
            "nodes": rows,
            "unknown_axes": sorted(set(a for e in entries
                                       for a in (e["hint"].get("unknown_axes") or []))),
        }
        blob = hint_json(doc)
        doc["size"] = {"hint_bytes_compact": len(blob.encode("utf-8")),
                       "carries_hints": bool(with_hints),
                       "max_node_hint_bytes": max(per_node_bytes.values(), default=0),
                       "over_budget_nodes": sorted(k for k, v in per_node_bytes.items()
                                                   if max_hint_bytes and v > int(max_hint_bytes))}
        return doc

    doc = build(bool(include_hints))
    if max_hint_bytes and doc["size"]["hint_bytes_compact"] > int(max_hint_bytes) and include_hints:
        doc = build(False)
    doc["size"]["budget_bytes"] = int(max_hint_bytes or 0)
    doc["size"]["tokens_estimate"] = {
        "bytes_div_4": doc["size"]["hint_bytes_compact"] // 4,
        "bytes_div_3": doc["size"]["hint_bytes_compact"] // 3}
    return doc


def _count_framings(members):
    out = {}
    for m in members:
        out[m["framing"]] = out.get(m["framing"], 0) + 1
    return out


def _count_media(members):
    out = {}
    for m in members:
        for media in (m["media"] or ["unknown"]):
            out[media] = out.get(media, 0) + 1
    return out


# ------------------------------------------------------------------ the mother stamp (design 4.1, 8-4 案 A)
# The same 19 characters engine/src/split/src/l7_adopt.hpp reads and writes, mirrored here so the harness can weave a
# model_id, check one, and answer the "whose mother is this?" question without a compiler. It is a mirror, not a
# second authority: the vector table pinned inside that header is graded against these functions by
# tools/test_l7_hints.py, so the two cannot quietly start meaning different things.
#
# No model name, no architecture string, no vendor. Three inputs -- a model_id, a mother fingerprint, and (for a row
# claim) the model's shape -- and the answer is the same for a Qwen donor, a DeepSeek donor, a dense donor, or a
# model nobody has written yet.

STAMP_TAG = "@mf"
STAMP_HEX = 16                       # 64 bits of the header fingerprint, lowercase hex
STAMP_LEN = len(STAMP_TAG) + STAMP_HEX
MAX_MODEL_ID = 256                   # the ceiling the C++ side holds a model_id to

_HEX32_64 = re.compile(r"\A[0-9a-f]+\Z")


def fingerprint_of(hint):
    """The header fingerprint a portrait carries, wherever the schema wrote it.

    Schema v1 puts it at `identity.fingerprint` (`collect_shards` answers it bare, and the portrait line
    copies it at :547).  Both spellings are read here because one fact -- "which file is this" -- decides
    both a cache key and a stamp: a reader that missed one would re-ask the mother for a bridge it has
    already verified, and re-weave a name that is already woven."""
    doc = hint or {}
    ident = doc.get("identity") or {}
    return str(ident.get("fingerprint") or doc.get("fingerprint") or "")


def stamp_of(fingerprint):
    """The 16 hex digits a stamp carries, or None when that is not a mother fingerprint.

    `sha256:<hex>` (the shape header_fingerprint answers with) and a bare digest both work, upper or lower case; a
    full 64-character digest shortens to the same 16 the 32-character record gives."""
    hexs = (fingerprint or "").strip().lower()
    if hexs.startswith("sha256:") and len(hexs) > len("sha256:"):
        hexs = hexs[len("sha256:"):]
    if len(hexs) not in (32, 64) or not _HEX32_64.match(hexs):
        return None
    return hexs[:STAMP_HEX]


def unweave(model_id):
    """(base, stamp, readable) for a model_id.

    * no `@mf` at all, or `@mf` with something that is not a digest behind it -> (id, "", True): a mother-native name
    * `@mf` and exactly 16 lowercase hex at the tail -> (base, digest, True)
    * `@mf` and a digest-shaped tail of any other length -> (id, "", False): a stamp nobody can read

    The C++ side reads hex as lowercase only, so an uppercase tag (`@MF`) is a name here too."""
    mid = model_id or ""
    p = mid.rfind(STAMP_TAG)
    if p < 0:
        return mid, "", True
    tail = mid[p + len(STAMP_TAG):]
    if not tail:
        return mid, "", False                                  # the tag is the whole tail
    if not _HEX32_64.match(tail):
        return mid, "", True                                   # a name that never meant a stamp
    if len(tail) > 64:
        return mid, "", True                                   # too long to be a digest we would recognise
    if len(tail) == STAMP_HEX:
        return mid[:p], tail, True
    return mid, "", False                                      # an attempt at a stamp, badly formed


def classify(model_id, mother_fingerprint):
    """One of native / same / other / shape / unsigned -- never a guess between them."""
    _base, stamp, readable = unweave(model_id)
    if not readable:
        return "shape"
    if not stamp:
        return "native"
    want = stamp_of(mother_fingerprint)
    if not mother_fingerprint or want is None:
        return "unsigned"                                      # this run never declared a mother it could compare
    return "same" if want == stamp else "other"


def accept(claim, strict=True):
    """(accepted, reason). Another mother is a refusal at any strictness; an unreadable stamp is a refusal with
    strict on and a recorded pass with it off -- it cannot name another mother, so pretending it matched would be
    the lie, not the leniency."""
    if claim in ("native", "same"):
        return True, ""
    if claim == "other":
        return False, ("its stamp names a mother this engine is not running: a naturalized bank is only worth as "
                       "much as the mother it was distilled against")
    if not strict:
        return True, ""
    if claim == "shape":
        return False, ("it carries an %s stamp this engine cannot read: a truncated or non-hex digest is not a "
                       "mother, it is a typo" % STAMP_TAG)
    if claim == "unsigned":
        return False, ("it carries a stamp and this run never declared a mother fingerprint to compare it with, so "
                       "nobody can say whose expert this is")
    return False, "the claim came back as a word this code does not know"


def weave(base, fingerprint):
    """(model_id, reason). Re-stamping the mother already on the name answers that name back; stamping a bank that
    answers to another mother is refused rather than nested."""
    b = base or ""
    if not b:
        return "", "a stamp needs a name to sit on: an empty model_id would make a bank whose only content is a digest"
    if any(ord(c) < 0x20 or ord(c) >= 0x7F for c in b):
        return "", "the model_id a stamp is woven onto holds a character outside printable ASCII"
    stamp = stamp_of(fingerprint)
    if stamp is None:
        return "", "the mother fingerprint has to be sha256:<32 or 64 hex characters"
    _had, had_stamp, readable = unweave(b)
    if not readable:
        return "", "this name already carries a stamp nobody can read: %s" % b
    if had_stamp:
        if had_stamp == stamp:
            return b, ""                                       # the mother it already answers to: the name stays
        return "", ("this bank is already stamped for %s%s, and a bank cannot answer to two mothers (this run says "
                    "%s%s): %s" % (STAMP_TAG, had_stamp, STAMP_TAG, stamp, b))
    if len(b) + STAMP_LEN > MAX_MODEL_ID:
        return "", ("weaving a stamp onto %s would pass the %d character ceiling a model_id is held to"
                    % (b, MAX_MODEL_ID))
    return b + STAMP_TAG + stamp, ""


# ------------------------------------------------------------------ the node seat (design 15.8 point 1)
# A catalog entry is one model_id, and the engine says so in one line: `tier_catalog.hpp:707-718` refuses a second
# ledger "which <first> already describes". Step 7c crystallizes several nodes of one organ -- and one node shared
# between two bundles -- against one mother, so the mother's stamp alone is not enough to name a bank: three nodes
# woven onto one base are three ledgers answering to one name, and two of them cannot be read at the same time.
#
# The seat of the node goes in before the stamp, cut from the node's own header fingerprint:
#
#      <what the model calls itself>-<node 16 hex>@mf<mother 16 hex>
#
# Both 16 hex are digests, so nothing here learns a model name, a modality name, a container name or a tensor name.
# Two nodes of one mother get two names, the same node distilled twice gets one name, and a node two bundles share
# keeps the crystal it already earned.
NODE_TAG_SEP = "-"
NODE_TAG_HEX = STAMP_HEX

_SEAT_TAIL = re.compile(r"\A-[0-9a-f]{16}\Z")


def node_tag(fingerprint):
    """The 16 hex digits that seat one node next to another, or None when that is not a node fingerprint.

    The shortening rule is the mother stamp's rule (`stamp_of`), because the input is the same kind of fact: a header
    fingerprint the hint answered with. A path, an mtime or a prose string never becomes a seat."""
    return stamp_of(fingerprint)


def weave_node(base, node_fingerprint, mother_fingerprint):
    """(model_id, reason) for the crystal of one node, stamped for one mother.

    `weave` answers whose mother a bank was distilled against; this answers which node of that mother it holds. A
    name that already carries this node's seat is returned as it stands, so re-running a node re-lands on the same
    ledger instead of opening a second one the catalog would refuse. A name carrying a *different* node's seat is
    refused: a seat cannot sit on another seat."""
    b = base or ""
    if not b:
        return "", "a seat needs a name to sit on: an empty model_id would make a bank whose only content is a digest"
    if any(ord(c) < 0x20 or ord(c) >= 0x7F for c in b):
        return "", "the model_id a stamp is woven onto holds a character outside printable ASCII"
    seat_tag = node_tag(node_fingerprint)
    if seat_tag is None:
        return "", ("a node seat is cut from the node's own header fingerprint, and %r is not one: pass the "
                    "fingerprint the hint answered with" % (node_fingerprint or ""))
    mother_stamp = stamp_of(mother_fingerprint)
    if mother_stamp is None:
        return "", "the mother fingerprint has to be sha256:<32 or 64 hex characters"
    seat, stamp, readable = unweave(b)                          # a woven name is unwoven first: the seat goes under it
    if not readable:
        return "", "this name already carries a stamp nobody can read: %s" % b
    if stamp and stamp != mother_stamp:
        return "", ("this bank is already stamped for %s%s, and a bank cannot answer to two mothers (this run says "
                    "%s%s): %s" % (STAMP_TAG, stamp, STAMP_TAG, mother_stamp, b))
    tail = seat[-(len(NODE_TAG_SEP) + NODE_TAG_HEX):]
    if tail == NODE_TAG_SEP + seat_tag:
        seated = seat                                          # already seated here: the name stays
    elif _SEAT_TAIL.match(tail or ""):
        return "", ("%s already carries a node seat (%s%s), and a seat cannot sit on another seat: name the node's "
                    "base and let weave_node cut the seat" % (b, NODE_TAG_SEP, tail[1:]))
    else:
        seated = seat + NODE_TAG_SEP + seat_tag
    if len(seated) + STAMP_LEN > MAX_MODEL_ID:
        return "", ("weaving a node seat and a stamp onto %s would pass the %d character ceiling a model_id is held to"
                    % (b, MAX_MODEL_ID))
    return seated + STAMP_TAG + mother_stamp, ""


def stamp_verdict(model_id, mother_fingerprint, strict=True, nl=0, nexp=0, first_row=0, rows=0):
    """The whole decision as one answer, shaped like engine/src/split/src/l7_adopt.hpp's Decision."""
    claim = classify(model_id, mother_fingerprint)
    _base, stamp, _ok = unweave(model_id)
    ok, reason = accept(claim, strict)
    loose = ok and claim in ("shape", "unsigned")
    if ok and (first_row or rows):
        fits, why = rows_fit_model(nl, nexp, first_row, rows)
        if not fits:
            ok, reason = False, why
    return {"model_id": model_id, "claim": claim, "accepted": ok, "reason": reason, "loose": loose,
            "stamp": stamp or "", "strict": bool(strict)}


def rows_fit_model(nl, nexp, first_row, rows):
    """A naturalized bank's rows have to fit the mother's row space: first_row + rows <= nl * nexp."""
    if nl <= 0 or nexp <= 0:
        return False, "the model shape has to be known before a bank's rows can be"
    if rows <= 0:
        return False, "a naturalized bank with no rows in it is a file, not an expert"
    space = int(nl) * int(nexp)
    if first_row >= space:
        return False, "its first row %d is past the last row of this model (%d rows)" % (first_row, space)
    if rows > space - first_row:
        return False, "its rows %d+%d do not fit the %d rows this model has" % (first_row, rows, space)
    return True, ""


def _bundle_files(specs):
    """The files a bundle names: every argument may be a path or a glob, and nothing is guessed."""
    out = []
    for spec in specs:
        hits = sorted(p for p in glob.glob(spec) if os.path.isfile(p))
        if not hits and os.path.isfile(spec):
            hits = [spec]
        if not hits:
            raise IOError("no file matches %r" % spec)
        out.extend(os.path.abspath(p) for p in hits)
    seen, ordered = set(), []
    for path in out:
        if path not in seen:
            seen.add(path)
            ordered.append(path)
    return ordered


def _bundle_main(a, argv=None):
    """The bundle door: one document for 1..N files, and one hint file per readable component."""
    try:
        files = _bundle_files(a.bundle)
    except IOError as exc:
        sys.stderr.write("l7_hints: %s\n" % exc)
        return 2
    try:
        doc = bundle_hint(files, role=a.role, max_hint_bytes=a.max_hint_bytes)
    except (IOError, ValueError, struct.error) as exc:
        sys.stderr.write("l7_hints: %s\n" % exc)
        return 2
    blob = hint_json(doc, indent=2 if a.pretty else None)
    size = len(hint_json(doc).encode("utf-8"))
    if a.fingerprint_only:
        print(doc["bundle"]["bundle_fingerprint"])
        for entry in doc["nodes"]:
            print("%s\t%s\t%d B\t%d bank(s)\t%s" % (entry["fingerprint"], entry["framing"],
                                                      entry["bytes"], entry["banks"], entry["cluster"]))
        return 0
    rc = 0
    if size > a.max_hint_bytes:
        sys.stderr.write("l7_hints: bundle hint is %d B, over the %d B prompt budget (%d file(s), "
                         "%d node(s), %d unknown)\n"
                         % (size, a.max_hint_bytes, doc["bundle"]["files"], doc["bundle"]["nodes"],
                            len(doc["unknown_axes"])))
        rc = 3
    for node_fp in doc["size"].get("over_budget_nodes") or []:
        sys.stderr.write("l7_hints: node %s hint is %d B, over the %d B prompt budget\n"
                         % (node_fp[:16], doc["size"]["max_node_hint_bytes"], a.max_hint_bytes))
        rc = 3
    if a.token_counter:
        try:
            tok = measure_tokens(blob, a.token_counter)
        except IOError as exc:
            sys.stderr.write("l7_hints: %s\n" % exc)
            return 4
        sys.stderr.write("l7_hints: bundle real tokens %d (heuristic /4 %d, /3 %d)\n"
                         % (tok, size // 4, size // 3))
    if a.print_size:
        sys.stderr.write("l7_hints: bundle hint %d B (carries_hints=%s), est %d / %d tokens, "
                         "largest node hint %d B\n"
                         % (size, doc["size"].get("carries_hints"), size // 4, size // 3,
                            doc["size"].get("max_node_hint_bytes", 0)))
        for entry in doc["nodes"]:
            sys.stderr.write("l7_hints:   node %s %-13s %-18s %13d B %4d bank(s) %5d slice(s)  %s\n"
                             % (entry["fingerprint"][7:23], entry["framing"], entry["cluster"],
                                entry["bytes"], entry["banks"], entry.get("slices_total", 0),
                                entry.get("display_name", ""))[:160])
    dest = a.out or "-"
    if dest == "-":
        sys.stdout.write(blob + "\n")
    else:
        d = os.path.dirname(os.path.abspath(dest))
        if d and not os.path.isdir(d):
            os.makedirs(d)
        with open(dest, "w", encoding="utf-8") as fh:
            fh.write(blob + "\n")
        sys.stderr.write("l7_hints: wrote %s (%d B)\n" % (dest, size))
    if a.node_out_dir:
        full = doc if doc["size"].get("carries_hints") else bundle_hint(files, role=a.role,
                                                                       max_hint_bytes=0)
        os.makedirs(a.node_out_dir, exist_ok=True)
        for entry in full["nodes"]:
            short = entry["fingerprint"].split(":")[-1][:16]
            framing = entry["framing"]
            leaf = os.path.join(a.node_out_dir,
                                "%s-%s.json" % ("model" if framing == "gguf" else "node", short))
            blob = hint_json(entry["hint"])
            with open(leaf, "w", encoding="utf-8") as fh:
                fh.write(blob + "\n")
            sys.stderr.write("l7_hints: wrote %s (%d B)\n" % (leaf, len(blob.encode("utf-8"))))
    for row in doc["bundle"]["refused"]:
        sys.stderr.write("l7_hints: refused %s (%s, %d byte(s) read)\n"
                         % (row["path"], row["why"], row["bytes_read"]))
    return rc


def main(argv=None):
    ap = argparse.ArgumentParser(description="the structure hint of one GGUF set (header only)")
    ap.add_argument("--gguf", action="append", default=[], help="a model, as a path or a shard glob")
    ap.add_argument("--pair", nargs=2, metavar=("MOTHER", "DONOR"),
                    help="sugar for two --gguf: the mother hint first, then the donor")
    ap.add_argument("--role", default="mother", choices=["mother", "donor"],
                    help="a label for the prompt; it changes no computation")
    ap.add_argument("--out", help="write this one hint here (default: stdout)")
    ap.add_argument("--out-dir", help="write one hint per model here: <dir>/<role>.json, or hint-<n>.json when the roles repeat")
    ap.add_argument("--fingerprint-only", action="store_true",
                    help="print the fingerprint line and stop (no hint, no budget check)")
    ap.add_argument("--pretty", action="store_true", help="indent the JSON (the bytes are the same keys)")
    ap.add_argument("--max-hint-bytes", type=int, default=DEFAULT_MAX_HINT_BYTES,
                    help="refuse a hint over this size (default %d)" % DEFAULT_MAX_HINT_BYTES)
    ap.add_argument("--token-counter", metavar="CMD",
                    help="pipe the hint into CMD and report the token count it prints")
    ap.add_argument("--print-size", action="store_true", help="print bytes and token estimates to stderr")
    ap.add_argument("--bundle", nargs="+", metavar="FILE",
                    help="1..N files, one external capability: paths or globs, mixed framings")
    ap.add_argument("--node-out-dir",
                    help="with --bundle, write one donor hint per component here as node-<fp16>-<framing>.json")
    a = ap.parse_args(argv)

    if a.bundle:
        return _bundle_main(a, argv)

    want = list(a.gguf) + list(a.pair or [])
    if len(want) == 1 and not a.pair:
        roles = [a.role]
    elif len(want) == 2:
        roles = ["mother", "donor"] if a.pair else [a.role, a.role]
    else:
        ap.error("give one --gguf, or --pair MOTHER DONOR")

    outs = ["-"] * len(want)
    if a.out:
        outs[0] = a.out
    if a.out_dir:
        if len(want) == 2 and roles[0] != roles[1]:
            outs = [os.path.join(a.out_dir, r + ".json") for r in roles]
        else:
            outs = [os.path.join(a.out_dir, "hint-%d.json" % i) for i in range(len(want))]

    rc = 0
    for i, pat in enumerate(want):
        try:
            portrait, body = hint_for(pat, roles[i])
        except (IOError, EOFError, ValueError, struct.error) as exc:
            sys.stderr.write("l7_hints: %s\n" % exc)
            return 2
        text = hint_json(body, indent=2 if a.pretty else None)
        n = len(json.dumps(body, ensure_ascii=False, sort_keys=True,
                           separators=(",", ":")).encode("utf-8"))
        if a.fingerprint_only:
            print(portrait["fingerprint"])
            continue
        if n > a.max_hint_bytes:
            sys.stderr.write("l7_hints: %s hint is %d B, over the %d B prompt budget "
                             "(%d kv axes, %d unknown)\n"
                             % (body["identity"]["display_name"] or pat, n, a.max_hint_bytes,
                                len(body["kv_axes"]), len(body["unknown_axes"])))
            rc = 3
        if a.token_counter:
            try:
                tok = measure_tokens(text, a.token_counter)
            except IOError as exc:
                sys.stderr.write("l7_hints: %s\n" % exc)
                return 4
            sys.stderr.write("l7_hints: %s real tokens %d (heuristic /4 %d, /3 %d)\n"
                             % (body["identity"]["display_name"] or pat, tok, n // 4, n // 3))
        if a.print_size:
            sys.stderr.write("l7_hints: %s hint %d B, est %d / %d tokens\n"
                             % (body["identity"]["display_name"] or pat, n, n // 4, n // 3))
        dest = outs[i] if i < len(outs) else "-"
        if dest == "-":
            sys.stdout.write(text + "\n")
        else:
            d = os.path.dirname(os.path.abspath(dest))
            if d and not os.path.isdir(d):
                os.makedirs(d)
            with open(dest, "w", encoding="utf-8") as fh:
                fh.write(text + "\n")
            sys.stderr.write("l7_hints: wrote %s (%d B)\n" % (dest, n))
    return rc


if __name__ == "__main__":
    sys.exit(main())
