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
    a = ap.parse_args(argv)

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
