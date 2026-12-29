"""Step 8b-2: distill a real, non-zero LOWRANK_DELTA for one seat, inside the RTX 5070's 768 MiB frame.

8b-1 forked a seat at alpha = 0, so a republish moved bytes and changed no answer (tools/l8_fork.py:1-20).  This tool
closes the other half: it reads one seat's real `gate / up / down` weights out of a mother's shards, optimizes the
difference the tier will actually add -- the `LOWRANK_DELTA` the engine folds at inference -- against a pair of
activation rows, and crystallizes the result with the engine's own writer, `bank_split encode-delta`.

The contract it has to fit, all of it read out of the sources rather than assumed:

*   Method C, the output-side add: `out[p][r] = sum_c W_base[r][c] x[p][c] + sum_c (sum_j coef[j] basis[j][wide(r,c)])
    x[p][c]` (engine/src/split/src/delta_apply.hpp:1-30).  The base GEMM is untouched and the base is never
    re-quantized by this path.
*   A wide channel space of `2*FF*N + N*FF` floats per row -- gate's rows, then up's, then down's -- which is what
    `delta_fold.hpp:200-245` (band_geom) and `l2_naturalize.hpp:396-450` (wide_geometry) build, and what a diff file
    has to name as `elems_per_row` (bank_split.hpp:1663-1690).
*   rank <= 8 for the fold path (`DA_RANK_MAX`, delta_apply.hpp:44-45; `delta_fold.hpp:576-577` refuses above it),
    while the naturalize path and the encoder accept up to 64 (`DELTA_RANK_MAX`, delta_decode.hpp:62).  A delta bank
    stores `rank*4` bytes of coefficients per row and `rank*chans*4` bytes of shared basis as its meta row
    (delta_decode.hpp:160-176), so a rank term here costs 18.75 MiB of tier for this model, and the fold tier budget
    (`FNX_PF_DELTA_FOLD_MIB`, default 128 MiB, split between basis and coefficients) caps the default at rank 3.
*   The diff itself is plain f32 in weight units, one row of `elems_per_row` floats per seat row (bank_split.hpp:1662-1664),
    and `bank_split encode-delta` fits the rank-r coefficients and basis out of it itself (`lowrank_fit()`,
    bank_split.hpp:1775-).  So this tool hands over the difference it optimized and measures what comes back.

Three guards run before a byte of VRAM is asked for, and a fourth stops the drive from filling up: the 5070 alone by
UUID, 1536 MiB free or nothing, 6 % of the card as the allocator's ceiling, and one seat at a time.

Bundle N neighbours and the bank can carry rank N, up to `min(N, 8)` -- the fold's own ceiling
(`DA_RANK_MAX`, delta_apply.hpp:44): `--seat 24:370,24:371,24:372,24:373 --rank 4` forks the four rows into one
identity bank, distills each seat inside the same 768 MiB frame, and writes one difference of N rows plus one fold
ledger of N lines.  The tier pays the same either way (four rank-1 banks and one rank-4 bank each hold 75 MiB of
basis at this width), so a bundle is N differences sharing one basis -- exact at rank = N, a compression below it,
and every row's restoration error is measured back out of the bank.  The stage boots with
`FNX_PF_DELTA_FOLD_MIB=256` for rank 4: the default 128 splits into 64 + 64 and one rank term costs 18.75 MiB
(delta_fold.hpp:103-110).

Run on this box (the numbers it prints are the point, and `--dry-run` answers the whole plan first):

    cd /run/media/utamaru/SSD-PUTU3C/codex_debug
    CUDA_VISIBLE_DEVICES=GPU-c0281cc4-c3bb-ffe2-724c-25512b502892 \
      out/Strata/tools/l8b2_distill.py --seat 24:370 \
      --mother-gguf /run/media/utamaru/68B64B4FB64B1D46/AI/models/Qwen3.8-Flash-Next-GSQ-RCO-abliterated-GGUF/IQ3_S/Qwen3.8-Flash-Next-GSQ-RCO-abliterated-IQ3_S-00001-of-00002.gguf \
      --make-base --out-dir logs/tmp/s8b2_work --json-out logs/tmp/s8b2_distill_24_370.json
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import struct
import subprocess
import sys
import threading
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import l7_distill as ld          # noqa: E402
import l7_hints as lh            # noqa: E402
import l8_contract as kc         # noqa: E402
import l8_fork as lf             # noqa: E402

STAGE = "8b-2.distill"
GPU_UUID = "GPU-c0281cc4-c3bb-ffe2-724c-25512b502892"      # the RTX 5070, and nothing else (guard 1)
VRAM_FLOOR_MIB = 1536                                       # free or we do not allocate (guard 2)
MEM_FRACTION = 0.06                                         # ~730 MiB of a 12,227 MiB card (guard 3)
PEAK_BUDGET_MIB = 768                                       # the frame the run has to stay inside
RANK_MAX_FOLD = 8                                           # delta_apply.hpp:44 DA_RANK_MAX
RANK_MAX_ENCODE = 64                                        # delta_decode.hpp:62 DELTA_RANK_MAX
# Rank has two ceilings, and both come out of the engine rather than out of taste.  The fold reads a delta bank at
# `DA_RANK_MAX` = 8 (delta_apply.hpp:44-45, and delta_fold.hpp:576-577 refuses above it).  And `encode-delta` bounds a
# bank by `source.payload_bytes = count * diff row_bytes` (bank_split.hpp:2475) while the shared basis is that bank's
# meta row, `rank * chans * 4` bytes (bank_split.hpp:2442-2448 / :2459-2463), checked at bank128.hpp:1726-1731 -- so
# a bank needs at least `rank` seat rows before it can hold its own basis.  One seat is therefore a rank-1 delta: the
# difference of one seat is one wide row, and one wide row is one basis vector exactly.  A rank above 1 buys nothing
# until the bank carries several seats, which is what 8b-2's fork of 8 seats is for.
DEFAULT_RANK = 1
DEFAULT_SEAT = "24:370"                                     # Run 23's true top seat (design 4.8.1)
TOOLS_DIR = os.path.dirname(os.path.abspath(__file__))                   # out/Strata/tools
REPO_DIR = os.path.dirname(TOOLS_DIR)                                    # out/Strata
WORK_DIR = os.path.dirname(os.path.dirname(REPO_DIR))               # the work dir around out/
DEQ_ORACLE = os.path.join(WORK_DIR, "logs", "tmp", "s8b2_deq_pin")
BANK_SPLIT_DEFAULT = os.path.join(WORK_DIR, "logs", "tmp", "gatec_step1", "bank_split")
STAGE_BASE_URL = "http://127.0.0.1:8002"                   # the stage an 8b-2 pilot boots; 8010 is production


def log(line):
    sys.stderr.write("l8b2: %s\n" % line)
    sys.stderr.flush()


def parse_seat(text):
    """`24:370` -> (24, 370).  Anything else is a refusal: a seat guessed wrong is a delta learned on a stranger."""
    m = re.match(r"^(0|[1-9][0-9]*):(0|[1-9][0-9]*)$", str(text or ""))
    if not m:
        raise SystemExit("--seat has to be <layer>:<expert> with plain numbers, and this one is %r" % (text,))
    return int(m.group(1)), int(m.group(2))


def parse_seat_list(text):
    """`24:370` -> [(24, 370)], and `24:370,24:371` -> both, in the order asked.

    One seat stays one seat: a run that names a single seat answers exactly what it answered before Step 8b-5, and
    this function exists so the multi-seat branch can be taken *before* anything reads a byte.  A repeated seat is
    dropped rather than fitted twice -- two identical rows in one bank would ask the encoder for a rank the run
    never meant to buy."""
    out = []
    for one in str(text or "").split(","):
        one = one.strip()
        if not one:
            continue
        pair = parse_seat(one)
        if pair not in out:
            out.append(pair)
    if not out:
        raise SystemExit("--seat %r names no seat at all: give <layer>:<expert>, or a comma list of them" % (text,))
    return out


def mother_geometry(mother_gguf):
    """The mother's own shape from one shard's header: no expert bytes, so a seat table can be refused before a
    card is asked for anything.

    The three numbers the wide channel space is built from are the same three `read_seat` reads (`resolve_mother_
    shards` + `l7_hints.parse_shard`, whose docstring at tools/l7_hints.py:164 promises "Payload bytes read: 0"),
    and the row numbers the fork and the fold both count on come from `l8_contract.row_of`."""
    paths = lf.resolve_mother_shards(mother_gguf)
    kv = (lh.parse_shard(paths[0]) or {}).get("kvs") or {}
    arch = str(kv.get("general.architecture") or "")
    n_model = int(kv.get("%s.embedding_length" % arch) or 0)
    ff = int(kv.get("%s.expert_feed_forward_length" % arch) or 0)
    nexp = int(kv.get("%s.expert_count" % arch) or 0)
    if not (arch and n_model and ff and nexp):
        raise SystemExit("%s: no architecture / embedding_length / expert_feed_forward_length / expert_count in its "
                         "own KV, so neither the wide channel space nor a seat's row number can be named"
                         % os.path.basename(paths[0]))
    return {"shards": paths, "arch": arch, "n_model": n_model, "ff": ff, "experts": nexp,
            "chans": 2 * ff * n_model + n_model * ff}


#: The three FFN expert matrices of one layer, spelled the way the mother's own tensor-info array spells them
#: (`blk.<L>.ffn_gate_exps.weight` -- l8_fork.py:243 `tensor_name`).  The names carry the `ffn_` prefix, so a table
#: without it finds no matrix at all and every layer looks uncutable.
FFN_WHICH = ("ffn_gate_exps", "ffn_up_exps", "ffn_down_exps")


def expert_matrix_types(mother_gguf, layer):
    """One layer's three FFN expert matrices as the mother's own header names them, block sizes included.

    Header only -- `l7_hints.parse_shard` promises "Payload bytes read: 0" (l7_hints.py:164) -- so a seat table can be
    refused before a card, a fork or 90 seconds of fitting is asked for anything.  It answers the rule
    `tools/l8_fork.py:418` enforces when it cuts the identity base: the tier slices one expert in whole 32-value
    blocks (`expert_fill.hpp:156`), which needs `ffn_gate_exps`'s width to be whole 32s *and* `ffn_down_exps`'s
    block to be 32 values -- a 64-value block cannot be halved into a 32-value slice.

    Census of this mother, both shards, 48 layers x 3 = 144 expert matrices (2026-12-29, header only):
    `gate`/`up` are one shape per layer and answer `IQ3_XXS` 17 / `IQ2_S` 20 / `IQ3_S` 10 / `IQ4_XS` 1 layers;
    `down` answers `IQ4_NL` 39 (32 values in an 18-byte block) and ggml type 42 `Q2_0` 9 -- blocks 1, 8, 10, 12, 13,
    20, 21, 30 and 36.  `Q2_0` is `QK2_0 = 64` (engine/third_party/strata-ggml/ggml/src/ggml-common.h:187-192), so
    those nine layers are exactly the ones the fork will not cut.  Four neighbours inside one of them still fit on a
    card (2026-12-29: `8:370..373` took -62.58% .. -66.45% MSE at rank 4) and then die at the fork 90 seconds later,
    which is why the answer has to come before the fit.

    Note the block sizes come from `l7_distill._TYPES` (the table the tool decodes with, l7_distill.py:77-87), not
    from `l7_hints.TYPES`: that table's block/size columns are not checked against ggml.h -- its own test
    (test_l7_hints.py:147) compares only the id -> name mapping -- and its id 42 row says `128, 36`, which disagrees
    with `QK2_0 = 64` / `sizeof(block_q2_0) == 18`.
    """
    paths = lf.resolve_mother_shards(mother_gguf)
    found = {}
    for path in paths:
        for tensor in (lh.parse_shard(path) or {}).get("tensors") or []:
            parts = str(tensor.get("name") or "").split(".")
            if (len(parts) == 4 and parts[0] == "blk" and parts[1] == str(int(layer))
                    and parts[2] in FFN_WHICH):
                if parts[2] not in found:
                    found[parts[2]] = {"type_id": int(tensor.get("type_id", -1)),
                                       "dims": list(tensor.get("dims") or [])}
        if len(found) == len(FFN_WHICH):
            break
    out = {"layer": int(layer), "ff_width": 0, "types": {}, "cut_ok": False, "why": ""}
    for which in FFN_WHICH:
        if which not in found:
            out["why"] = ("%s.weight is in none of %s's tensor-info arrays, so neither the seat's row nor its slice "
                          "can be named" % (which, [os.path.basename(one) for one in paths]))
            return out
        type_id, dims = int(found[which]["type_id"]), found[which]["dims"]
        type_name = str(lh.TYPES.get(type_id, ("ggml type %d?" % type_id))[0])
        out["types"][which] = {"type": type_name, "type_id": type_id, "dims": dims,
                               "values_per_block": (ld._TYPES.get(type_name.upper()) or (None,))[0]}
    gate, down = out["types"]["ffn_gate_exps"], out["types"]["ffn_down_exps"]
    out["ff_width"] = int(list(gate["dims"])[1]) if len(list(gate["dims"])) > 1 else 0
    down_name = "blk.%d.ffn_down_exps" % int(layer)
    if int(down["values_per_block"] or 0) != 32:
        out["why"] = ("%s.weight is %s -- %s values in one block, not 32 -- and the tier slices an expert in whole "
                      "32-value blocks (expert_fill.hpp:156), so l8_fork.py:418 cannot cut an identity base for layer "
                      "%d and no difference can be crystallized onto it.  Bundle neighbours of a layer whose "
                      "ffn_down_exps is IQ4_NL (32 values), for example 24:370,24:371,24:372,24:373"
                      % (down_name, down["type"], down["values_per_block"], int(layer)))
    elif out["ff_width"] % 32:
        out["why"] = ("layer %d's FF width %d is not whole 32-value blocks, and the tier refuses such a slice "
                      "(expert_fill.hpp:156, l8_fork.py:418)" % (int(layer), out["ff_width"]))
    else:
        out["cut_ok"] = True
    return out


def bundle_cut_rules(mother_gguf, seats):
    """Every layer a seat table touches, answered by `expert_matrix_types` before anything expensive runs.

    A bundle lives inside one layer (l8_fork.py:218-241), so in practice this is one entry; asking for every layer
    keeps a scattered table honest and costs one header parse per layer.
    """
    rules = []
    for layer in sorted({int(one[0]) for one in seats}):
        rules.append(expert_matrix_types(mother_gguf, layer))
    return {"layers": rules, "ok": all(bool(one["cut_ok"]) for one in rules),
            "why": " / ".join(one["why"] for one in rules if one["why"])}


def cut_rules_or_none(mother_gguf, seats):
    """The same answer, and `None` when the mother will not answer it.

    A seat table asked against a path that is not a mother (`--mother-gguf /nope` in a test, an unmounted drive on a
    laptop) has no layer types to read, and that is not a verdict about the seat: the caller walks on and the fork
    that reads real bytes gives the verdict instead.  Only an answer -- not a read failure -- may refuse a run.
    """
    try:
        return bundle_cut_rules(mother_gguf, seats)
    except (OSError, IOError, ValueError, KeyError, struct.error):
        return None


def nv_query(uuid, key):
    """One nvidia-smi counter for one card by UUID, or None when it will not answer."""
    try:
        out = subprocess.run(["nvidia-smi", "--id=" + uuid, "--query-gpu=" + key,
                              "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.SubprocessError):
        return None
    if out.returncode != 0:
        return None
    try:
        return int(out.stdout.strip().splitlines()[0])
    except (ValueError, IndexError):
        return None


def free_vram_mib(uuid=GPU_UUID):
    """What the card says is free: the counter guard 2 fails closed on."""
    return nv_query(uuid, "memory.free")


def used_vram_mib(uuid=GPU_UUID):
    """What the card says is held by everybody: free's mirror, and what the peak of the run is measured against."""
    return nv_query(uuid, "memory.used")


def gpu_guards(device):
    """The three guards, in order, before torch is allowed to touch a card.  Fails closed."""
    report = {"device": device, "uuid": GPU_UUID, "free_mib_before": None, "fraction": MEM_FRACTION,
              "peak_budget_mib": PEAK_BUDGET_MIB}
    if device != "cuda":
        report["skipped"] = "--device cpu: the unit-test path, no card asked for and no delta shipped from it"
        return report
    got = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    if got != GPU_UUID:
        if got:
            raise SystemExit("CUDA_VISIBLE_DEVICES is %r and this run is bound to %s alone: the 2080 Ti pair is not "
                             "this experiment's card" % (got, GPU_UUID))
        os.environ["CUDA_VISIBLE_DEVICES"] = GPU_UUID          # guard 1, fixed by UUID
        report["uuid_set_by_tool"] = True
    free = free_vram_mib()
    report["free_mib_before"] = free
    if free is None:
        raise SystemExit("nvidia-smi --id=%s did not answer for free memory: guard 2 cannot be checked, so nothing "
                         "is allocated" % GPU_UUID)
    if free < VRAM_FLOOR_MIB:
        raise SystemExit("%s holds %d MiB free and the floor is %d: fail-closed, no allocation"
                         % (GPU_UUID, free, VRAM_FLOOR_MIB))
    return report


class VramSampler(threading.Thread):
    """What the card really held during the run, sampled beside the allocator's own counters."""

    def __init__(self, uuid=GPU_UUID, every_s=0.5):
        super().__init__(daemon=True)
        self.uuid, self.every_s = uuid, every_s
        self.baseline_mib = used_vram_mib(uuid)
        self.peak_mib = 0
        self.samples = 0
        self._stop = threading.Event()

    def run(self):
        while not self._stop.is_set():
            held = used_vram_mib(self.uuid)
            if held is not None:
                self.samples += 1
                self.peak_mib = max(self.peak_mib, held)
            self._stop.wait(self.every_s)

    def stop(self):
        self._stop.set()


# Q1_0 / Q2_0 are Strata's own ggml types 41 / 42 (engine/include/strata/quant/types.hpp:15-16, and
# engine/src/split/src/gguf.hpp:26 spells Q2_0 "Strata's 64-value 2-bit blocks, not in llama.cpp"), and the
# `gguf` python package on this box predates them: GGMLQuantizationType carries no Q2_0, so getattr(T, "Q2_0")
# died with AttributeError on the desk run of 2026-12-29 (`--seat 24:370,40:449,8:370,44:402` lost 8:370, whose
# ffn_down_exps.weight the mother stores in Q2_0 -- 9 of the 144 expert tensors: blk.1/8/10/12/13/20/21/30/36).
# The walk is dequantize_row_q1_0 / dequantize_row_q2_0 from the ggml the engine links, copied line by line
# (ggml-common.h:181-192 for the blocks, ggml-quants.c:419-464 for the loops):
#
#   Q1_0: 128 values / 18-byte block {ggml_half d; uint8_t qs[16]}; y = (qs[j/8] >> (j%8)) & 1 ? d : -d
#   Q2_0:  64 values / 18-byte block {ggml_half d; uint8_t qs[16]}; y = (((qs[j/4] >> ((j%4)*2)) & 3) - 1) * d
#
# It runs in 4096-block chunks on purpose.  The desk of 2026-12-29 watched one whole 25,600-block row through a
# single broadcast temporary stall for minutes under the live engine's memory pressure (/proc/vmstat compact_stall
# 107,899, pswpout 191M pages -- logs/tmp/s8b10_q2bit*.py), where the chunked walk answers in 0.15 s.  The chunk
# size changes no bit: the same block walk, just over 4096 blocks at a time.
SUB2_BLOCK_BYTES = 18


def sub2_flat(np, raw, type_name, chunk=4096):
    """Q1_0 / Q2_0 bytes -> float32, the vendored ggml walk, chunked so no wide temporary is ever asked for."""
    name = str(type_name).upper()
    qk = 64 if name == "Q2_0" else 128
    pairs = 4 if name == "Q2_0" else 8
    if len(raw) % SUB2_BLOCK_BYTES:
        raise SystemExit("a %s row is a whole number of %d-byte blocks and this one is %d bytes"
                         % (name, SUB2_BLOCK_BYTES, len(raw)))
    nb = len(raw) // SUB2_BLOCK_BYTES
    b = np.frombuffer(raw, np.uint8, count=nb * SUB2_BLOCK_BYTES).reshape(nb, SUB2_BLOCK_BYTES)
    out = np.empty(nb * qk, dtype=np.float32)
    shifts = (np.arange(pairs, dtype=np.uint32) * (2 if name == "Q2_0" else 1))[None, None, :]
    lo = 0
    while lo < nb:
        hi = min(lo + int(chunk), nb)
        blk = b[lo:hi]
        d = blk[:, 0:2].copy().view(np.float16).astype(np.float32).reshape(-1)
        qs = blk[:, 2:SUB2_BLOCK_BYTES].astype(np.uint32)
        codes = (qs[:, :, None] >> shifts) & (3 if name == "Q2_0" else 1)
        if name == "Q2_0":
            vals = (codes.astype(np.int32) - 1).astype(np.float32).reshape(hi - lo, qk)
        else:
            vals = np.where(codes == 1, 1.0, -1.0).astype(np.float32).reshape(hi - lo, qk)
        out[lo * qk:hi * qk] = (vals * d[:, None]).reshape(-1)
        lo = hi
    return out


def dequant_flat(raw, type_name):
    """One expert block's bytes -> float32 values, in ggml's own element order."""
    import numpy as np
    from gguf import quants
    from gguf.constants import GGMLQuantizationType as T
    name = str(type_name).upper()
    if name == "F32":
        return np.frombuffer(raw, dtype=np.float32).astype(np.float32, copy=True)
    if name == "F16":
        return np.frombuffer(raw, dtype=np.uint16).view(np.float16).astype(np.float32)
    if name == "BF16":
        u = np.frombuffer(raw, dtype=np.uint16).astype(np.uint32) << 16
        return u.view(np.float32).astype(np.float32)
    if name in ("Q1_0", "Q2_0"):
        return sub2_flat(np, raw, name)
    try:
        quant_type = getattr(T, name)
    except AttributeError:
        raise SystemExit("%s is no F32/F16/BF16, no Q1_0/Q2_0, and this python's gguf has no GGMLQuantizationType "
                         "by that name: guessing a byte layout for a quantized expert is how a bank full of noise "
                         "gets crystallized, so the run stops here" % (name or "(empty)"))
    return np.asarray(quants.dequantize(np.frombuffer(raw, dtype=np.uint8), quant_type),
                      dtype=np.float32).reshape(-1)


def oracle_check(oracle, type_name, values, raw, tmpdir):
    """The same bytes through the ggml the engine links (logs/tmp/s8b2_deq_pin.cpp), bit for bit."""
    import numpy as np
    if not oracle or not os.path.isfile(oracle):
        return {"asked": False, "why": "%s is not there" % (oracle or "(no --oracle given)")}
    leaf = "raw-%s-%d.bin" % (str(type_name).lower(), len(raw))
    rp, op = os.path.join(tmpdir, leaf), os.path.join(tmpdir, leaf + ".f32")
    with open(rp, "wb") as f:
        f.write(raw)
    out = subprocess.run([oracle, "deqbin", str(type_name).lower(), str(int(values)), rp, op],
                         capture_output=True, text=True, timeout=900)
    if out.returncode != 0:
        return {"asked": True, "ok": False, "why": (out.stderr or out.stdout).strip()[-300:]}
    ggml_vals = np.fromfile(op, dtype=np.float32)
    mine = dequant_flat(raw, type_name)
    same = ggml_vals.size == mine.size and bool((ggml_vals.view(np.uint32) == mine.view(np.uint32)).all())
    for p in (rp, op):
        try:
            os.unlink(p)
        except OSError:
            pass
    return {"asked": True, "ok": same, "type": str(type_name), "values": int(values),
            "worst_abs_diff": float(np.abs(ggml_vals - mine).max()) if ggml_vals.size == mine.size else None}


def read_seat(mother_gguf, layer, expert):
    """One seat's gate / up / down as float32 matrices, read read-only out of every shard the mother resolves to."""
    paths = lf.resolve_mother_shards(mother_gguf)
    reader = lf.MotherSet(paths)
    hint = lh.parse_shard(paths[0])
    kv = hint.get("kvs") or {}
    arch = str(kv.get("general.architecture") or "")
    n_model = int(kv.get("%s.embedding_length" % arch) or 0)
    n_experts = int(kv.get("%s.expert_count" % arch) or 0)
    ff = int(kv.get("%s.expert_feed_forward_length" % arch) or 0)
    if not (n_model and ff and n_experts):
        reader.close()
        raise SystemExit("%s: no embedding_length / expert_count / expert_feed_forward_length in its own KV, so "
                         "the wide channel space cannot be named" % os.path.basename(paths[0]))
    blocks = {}
    for which in lf.TENSOR_WHICH:
        got = lf.read_expert_block(reader, layer, expert, which, n_experts)
        vals = dequant_flat(got["bytes"], got["type"])
        per = int(got["per_values"])
        if vals.size != per:
            reader.close()
            raise SystemExit("%s answered %d values for %d: the block and its shape disagree" % (got["name"],
                                                                                                 vals.size, per))
        dims = [int(d) for d in got["dims"]]                     # gate/up [N, FF], down [FF, N] (expert axis dropped)
        rows = per // dims[1]
        blocks[which] = {"type": got["type"], "shard": got["shard"], "offset": int(got["offset"]),
                         "bytes": int(len(got["bytes"])), "raw": got["bytes"], "per_values": per, "dims": dims,
                         "values": vals.reshape(rows, dims[1])}
    stats = reader.stats()
    reader.close()
    chans = 2 * ff * n_model + n_model * ff
    return {"shards": paths, "arch": arch, "n_model": n_model, "ff": ff, "experts": n_experts,
            "chans": chans, "blocks": blocks, "read": stats}


def wide_pack(blocks):
    """gate rows, then up's, then down's: the wide channel space the tier folds a delta onto."""
    import numpy as np
    return np.concatenate([blocks["gate"]["values"].reshape(-1), blocks["up"]["values"].reshape(-1),
                           blocks["down"]["values"].reshape(-1)]).astype(np.float32)


def wide_split(vec, shapes):
    import numpy as np
    out = {}
    at = 0
    for which in lf.TENSOR_WHICH:
        rows, cols = shapes[which]
        n = rows * cols
        out[which] = np.asarray(vec[at:at + n], dtype=np.float32).reshape(rows, cols)
        at += n
    if at != int(vec.size):
        raise SystemExit("a wide vector of %d splits into %d: the channel count and the three matrices are not one "
                         "model" % (vec.size, at))
    return out


def ffn(x, w, d=None):
    """The expert's own FFN: down(silu(x @ gate) * (x @ up)), with the delta added onto the weights.

    The delta is the wide vector the bank stores; Method C adds it to the base weight before the row is read
    (delta_apply.hpp:1-30), so the add happens here at weight level and the base is never re-quantized.

    The matrices come out of the mother the way GGUF names them, which is [dim0, dim1] with dim0 the tensor's own
    first axis: for this mother's seat 24:370 the header says gate / up = [2560, 640] = [n_model, ff] and
    down = [640, 2560] = [ff, n_model] (logs/tmp/s8b2b_distill_synth.json's mother.weights).  So a row multiplied
    here takes NO transpose: the tier's GEMM reads x (n_model wide) against dim0 and answers ff wide, exactly as
    the tap records it (h_pre is one row of xh / xin, n_model wide, src/l8_tap.cpp:266-271).  Transposing asked a
    ff-wide vector for an n_model-wide one and the desk run of 2026-12-28 died on
    "mm: mat1 and mat2 shapes cannot be multiplied (48x2560 and 640x2560)".
    """
    import torch
    g = x @ (w["gate"] + (d["gate"] if d is not None else 0))
    u = x @ (w["up"] + (d["up"] if d is not None else 0))
    h = torch.nn.functional.silu(g) * u
    return h @ (w["down"] + (d["down"] if d is not None else 0))


def teacher_delta(chans, rank, seed, scale):
    """A known displacement of the shape a delta has: rank orthonormal directions, one coefficient each."""
    import numpy as np
    rng = np.random.default_rng(seed)
    basis = rng.standard_normal((rank, chans), dtype=np.float32)
    basis, _ = np.linalg.qr(basis.T.reshape(chans, rank))
    basis = np.ascontiguousarray(basis.T[:rank])                 # (rank, chans), orthonormal rows
    coef = (rng.standard_normal(rank) * scale).astype(np.float32)
    return basis, coef


def split_wide(vec, shapes):
    """One wide delta vector -> the three matrices it adds onto, in the order a tier row packs them."""
    out, at = {}, 0
    for which in lf.TENSOR_WHICH:
        r, c = int(shapes[which][0]), int(shapes[which][1])
        out[which] = vec[at:at + r * c].reshape(r, c)
        at += r * c
    if at != int(vec.numel()):
        raise SystemExit("a wide vector of %d splits into %d: the channel count and the three matrices are not one "
                         "model" % (int(vec.numel()), at))
    return out


def tap_files_for(spec):
    """Every tap leaf a run wrote: a directory, a glob, or one file."""
    import glob as _glob
    if not spec:
        return []
    if os.path.isdir(spec):
        return sorted(_glob.glob(os.path.join(spec, "l8tap-dim*-card*.bin")))
    if any(ch in spec for ch in "*?["):
        return sorted(_glob.glob(spec))
    return [spec] if os.path.isfile(spec) else []


def read_tap(spec, layer, expert, dim, what="the tap"):
    """One card-file map of `token_pos -> (h_pre, h_post_partial)`, read through the writer's own framing.

    The framing is `src/l8_tap_rules.hpp:43-52` (magic, version, dim, n_cards, cap, then up to nine (layer, expert)
    pairs), :184 (`record_bytes = 16 + dim * 4`) and :223-228 (`layer, expert, token_pos, seq` then h_pre's dim halves
    and h_post's dim halves, `src/l8_tap.cpp:266-271`).  A card's h_post is only that card's partial of the seat's
    down product -- `kernels.cu:901-907` adds the cards afterwards -- so the files are summed by the caller, and h_pre
    is the same row of `xh` on every card that carries the token."""
    import numpy as np
    files = tap_files_for(spec)
    if not files:
        raise SystemExit("%s names %r and no tap file is there: a run that recorded nothing cannot be distilled"
                         % (what, spec))
    per_file, report = {}, {"files": [], "dim": None, "n_cards": None, "cap": None, "seats": [],
                            "records_total": 0, "seat_records_total": 0, "truncated": [], "problems": []}
    for path in files:
        size = os.path.getsize(path)
        with open(path, "rb") as f:
            head = f.read(64)
            if len(head) != 64:
                raise SystemExit("%s: %d bytes and a tap header is 64, so the writer stopped before it started"
                                 % (path, len(head)))
            if head[:6] != b"L8TAP1" or head[6:8] != b"\0\0":
                raise SystemExit("%s: the header reads %r and this tool writes L8TAP1: not a tap of ours"
                                 % (path, head[:8]))
            version, fdim, n_cards, cap, n_seats = struct.unpack("<IIIII", head[8:28])
            if int(version) != 1:
                raise SystemExit("%s: tap format version %d, and only version 1 exists" % (path, version))
            if dim and int(fdim) != int(dim):
                raise SystemExit("%s recorded rows %d wide and this seat answers %d wide: the tap came from another "
                                 "model" % (path, fdim, dim))
            seats = []
            for k in range(min(int(n_seats), (64 - 28) // 4)):
                at = 28 + k * 4
                lay, exp = struct.unpack("<HH", head[at:at + 4])
                seats.append([int(lay), int(exp)])
            width = 16 + int(fdim) * 4
            rest = size - 64
            whole = rest // width
            if rest % width:
                report["truncated"].append("%s: %d bytes past %d whole records" % (path, rest % width, whole))
            body = f.read(whole * width)
        rows = {}
        for i in range(whole):
            piece = body[i * width:(i + 1) * width]
            rl, rexp, tok, seq = struct.unpack("<IIII", piece[:16])
            report["records_total"] += 1
            if (int(rl), int(rexp)) != (int(layer), int(expert)):
                continue
            halves = np.frombuffer(piece[16:16 + width - 16], dtype=np.float16)
            rows[int(tok)] = (halves[:int(fdim)].astype(np.float32), halves[int(fdim):].astype(np.float32))
            report["seat_records_total"] += 1
        per_file[os.path.basename(path)] = rows
        report["files"].append({"path": path, "bytes": size, "dim": int(fdim), "n_cards": int(n_cards),
                                "cap": int(cap), "seats": seats, "records": whole, "seat_rows": len(rows)})
        report["dim"], report["n_cards"], report["cap"] = int(fdim), int(n_cards), int(cap)
        if seats:
            report["seats"] = seats
    return per_file, report


def load_tap_pairs(pre_spec, target_spec, layer, expert, dim, max_rows):
    """(h_pre rows, h_post target rows) for one seat, joined across the card files on `token_pos`.

    `pre_spec` is where the untapped-hint run recorded and `target_spec` where the teacher-hint run did; one file
    naming both is the self-distillation case.  A token one card saw and another did not is dropped rather than
    half-summed, because a missing partial is a wrong teacher, not a smaller one."""
    import numpy as np
    pre_files, pre_report = read_tap(pre_spec, layer, expert, dim, "--tap")
    tgt_files, tgt_report = (pre_files, pre_report) if not target_spec or target_spec == pre_spec \
        else read_tap(target_spec, layer, expert, dim, "--tap-target")
    pre_cards = sorted([name for name, rows in pre_files.items() if rows])
    tgt_cards = sorted([name for name, rows in tgt_files.items() if rows])
    if not pre_cards:
        raise SystemExit("no tap file carries a row for layer %d expert %d: the seat never fired, so there is "
                         "nothing to distill onto" % (layer, expert))
    if not tgt_cards:
        raise SystemExit("--tap-target carries no row for layer %d expert %d: the teacher run never reached this "
                         "seat" % (layer, expert))
    keys = set.intersection(*[set(pre_files[n]) for n in pre_cards])
    keys &= set.intersection(*[set(tgt_files[n]) for n in tgt_cards])
    dropped = (sum(len(pre_files[n]) for n in pre_cards) - len(keys)) + \
        (sum(len(tgt_files[n]) for n in tgt_cards) - len(keys))
    xs, ys, tokens = [], [], sorted(keys)[:max(1, int(max_rows))]
    for tok in tokens:
        xs.append(pre_files[pre_cards[0]][tok][0])
        for name in pre_cards[1:]:
            other = pre_files[name][tok][0]
            if not np.array_equal(other, xs[-1]):
                pre_report["problems"].append("token %d: two cards disagree on h_pre in %s" % (tok, name))
        ys.append(sum(tgt_files[name][tok][1] for name in tgt_cards))
    if not tokens:
        raise SystemExit("the tap files name no token in common for layer %d expert %d: one run's rows cannot be "
                         "matched to the other's" % (layer, expert))
    report = {"pre_files": pre_report, "target_files": tgt_report, "pre_cards": pre_cards,
              "target_cards": tgt_cards, "rows_used": len(tokens), "tokens_dropped": int(dropped),
              "first_token": int(tokens[0]), "last_token": int(tokens[-1]),
              "problems": pre_report["problems"] + tgt_report["problems"] + pre_report["truncated"]
              + tgt_report["truncated"]}
    return np.ascontiguousarray(np.stack(xs)), np.ascontiguousarray(np.stack(ys)), report


def tap_input(pre_spec, target_spec, layer, expert, dim, max_rows):
    """((h_pre rows, h_post target rows), report) -- the shape `distill()` takes as `pairs`, spelled once.

    `load_tap_pairs` answers three things (its rows, its target rows, and its report); main used to unpack two and
    every `--tap` run died on "too many values to unpack" (the desk run of 2026-12-28, run B of
    logs/tmp/s8b2b_gpu.sh).  Pairing here means the arity is a single testable call rather than a line of main."""
    pre, post, report = load_tap_pairs(pre_spec, target_spec, layer, expert, dim, max_rows)
    return (pre, post), report


def distill(torch, seat, blocks, chans, rows, rank, seed, alpha_zero_only, fit_rounds, grid_points,
            refresh_rounds, pairs=None):
    """Optimize `sum_j coef[j] basis[j]` so the seat's own FFN answers the target rows.

    The model is exactly what a delta bank stores: `rank` shared basis vectors, one coefficient per row (one row here,
    because one seat is one row), and it starts at zero -- the `alpha = 0` identity 8b-1 crystallized.

    No learning rate is guessed anywhere.  The subspace comes from the residual gradient, orthogonalized one direction
    at a time, and the coefficients are fit by a compass search on a geometric grid that keeps the best iterate; the
    subspace is then rotated only when a refit proves the new direction is worth it, so the loss can only ever fall.
    """
    import numpy as np
    shapes = dict((k, (int(v["values"].shape[0]), int(v["values"].shape[1]))) for k, v in blocks.items())
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    base = dict((k, torch.as_tensor(np.ascontiguousarray(np.asarray(v["values"], dtype=np.float32)), device=dev))
                for k, v in blocks.items())

    wide_target = None
    if pairs is not None:
        pre, post = pairs
        x = torch.as_tensor(np.ascontiguousarray(np.asarray(pre, dtype=np.float32)), device=dev)
        y_target = torch.as_tensor(np.ascontiguousarray(np.asarray(post, dtype=np.float32)), device=dev)
        if int(x.shape[0]) != int(y_target.shape[0]) or int(x.shape[0]) < 1:
            raise SystemExit("a tap of %d rows against %d target rows is not a pair" % (x.shape[0], y_target.shape[0]))
        rows = int(x.shape[0])
        source = "tap: %d recorded (h_pre, h_post_target) rows" % rows
    else:
        rng = np.random.default_rng(seed)
        # a synthetic row is as wide as a recorded one: the tensor's own first axis, which is what x meets
        x = torch.as_tensor(rng.standard_normal((int(rows), shapes["gate"][0]), dtype=np.float32), device=dev)
        tb, tc = teacher_delta(chans, rank, seed + 1, 0.5)
        wide_target = torch.as_tensor(np.ascontiguousarray((tc[:, None] * tb).sum(axis=0)), device=dev)
        with torch.no_grad():
            y_target = ffn(x, base, split_wide(wide_target, shapes))
        source = "synthetic: a known rank-%d displacement of the same seat" % rank

    def split(dw):
        return split_wide(dw, shapes)

    def mse(dw):
        with torch.no_grad():
            return float(((ffn(x, base, split(dw)) - y_target) ** 2).mean().item())

    def wide_of(basis_cols, coef_vec):
        """sum_j coef[j] basis[j] for a basis held as (chans, rank): no transpose, no 78 MiB copy per probe."""
        return torch.mv(basis_cols, torch.as_tensor(np.asarray(coef_vec, dtype=np.float32),
                                                    device=dev)).detach().reshape(-1)

    def loss_of(coef_vec, basis_cols):
        return mse(wide_of(basis_cols, coef_vec))

    def gradient_at(dw):
        d = dw.detach().clone().requires_grad_(True)
        loss = ((ffn(x, base, split(d)) - y_target) ** 2).mean()
        return float(loss.item()), torch.autograd.grad(loss, [d])[0].detach()

    def probe_mem(where):
        """What the card holds for this run right now, at each phase the report names."""
        if dev != "cuda":
            return
        mem_phases.append({"where": where, "alloc_mib": round(torch.cuda.memory_allocated() / 2 ** 20, 1),
                           "reserved_mib": round(torch.cuda.memory_reserved() / 2 ** 20, 1),
                           "peak_alloc_mib": round(torch.cuda.max_memory_allocated() / 2 ** 20, 1)})

    mem_phases = []
    zero = torch.zeros(chans, device=dev)
    before = mse(zero)
    oracle = mse(wide_target) if wide_target is not None else None
    wide_target = None                                        # a teacher's wide vector is not the solver's business
    probe_mem("mother weights and %d rows loaded" % rows)
    curve = [[0, before]]
    best_seen = {"v": before}      # the curve is a history of the best answer, never of an exploration that failed
    t0 = time.time()
    if alpha_zero_only:
        return {"before_mse": before, "after_mse": before, "oracle_mse": oracle, "seconds": 0.0, "rank": rank,
                "coef": [0.0] * rank, "basis_norm": [0.0] * rank, "curve": curve, "dw": torch.zeros(1, chans),
                "device": dev, "rows": int(rows), "source": source, "fits": 0, "subspace_swaps": 0,
                "worst_abs_over_weights": 0.0, "note": "--alpha-zero-only"}

    def probe_scale(basis_cols):
        """The smallest step along a unit direction the loss visibly answers to: the grid's first width.

        The coefficient multiplies a unit-norm wide vector, so its natural size follows the seat's own weights and
        nothing else; a ladder probe reads that size off the loss instead of a learning rate somebody typed."""
        for step in (1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 0.1, 0.3, 1.0, 3.0):
            probe = np.zeros(basis_cols.shape[1], dtype=np.float64)
            probe[0] = step
            if loss_of(probe, basis_cols) < before:
                return step / 3.0
        return 0.01

    def fit_coef(basis_cols, rounds, grid):
        """Compass search over the rank coefficients: no step size to tune, best iterate always kept."""
        n_dir = int(basis_cols.shape[1])
        coef = np.zeros(n_dir, dtype=np.float64)
        best = loss_of(coef, basis_cols)
        scale = probe_scale(basis_cols)
        fits = 0
        for _ in range(int(rounds)):
            improved = False
            for j in range(n_dir):
                for mult in range(-int(grid), int(grid) + 1):
                    if mult == 0:
                        continue
                    trial = coef.copy()
                    trial[j] = coef[j] + mult * scale
                    got = loss_of(trial, basis_cols)
                    fits += 1
                    if got < best:
                        best, coef, improved = got, trial, True
            if best < best_seen["v"]:
                best_seen["v"] = best
            curve.append([len(curve), best_seen["v"]])
            scale *= 0.5
            if not improved and scale < 1e-6:
                break
        return coef, best, fits

    # 1. seed the rank-r subspace from the residual gradient, one orthogonal direction at a time, refitting between
    #    them so each new direction answers what the previous ones could not.
    basis_rows, cur = [], zero.clone()
    fits = 0
    for _ in range(rank):
        _, grad = gradient_at(cur)
        for b in basis_rows:
            grad = grad - (torch.dot(grad, b) / torch.dot(b, b)) * b
        norm = float(grad.norm().item())
        if norm <= 1e-12:
            break
        basis_rows.append((grad / norm).detach())
        mat = torch.stack(basis_rows, dim=1).contiguous()
        cf, best, did = fit_coef(mat, max(2, fit_rounds // 2), grid_points)
        fits += did
        cur = wide_of(mat, cf)
        mat = None
    guard = 0
    while len(basis_rows) < rank:
        guard += 1
        pad = torch.as_tensor(np.random.default_rng(seed + 7 * guard).standard_normal(chans, dtype=np.float32),
                              device=dev)
        for b in basis_rows:
            pad = pad - (torch.dot(pad, b) / torch.dot(b, b)) * b
        nrm = float(pad.norm().item())
        if nrm <= 1e-12:
            break
        basis_rows.append((pad / nrm).detach())
    basis = torch.stack(basis_rows, dim=1).contiguous()
    basis_rows, zero, cur = None, None, None          # stack copied them: one wide frame, not two
    coef, best, fits_now = fit_coef(basis, fit_rounds, grid_points)
    fits += fits_now
    probe_mem("rank-%d coefficients fit" % rank)

    # 2. rotate: the residual gradient outside the span replaces the weakest direction, and only when a refit says
    #    the swap actually lowered the loss -- so a rank-r fit can never end worse than it started.
    swaps = 0
    for rotation in range(int(refresh_rounds)):
        _, grad = gradient_at(wide_of(basis, coef))
        outside = grad.clone()
        for k in range(basis.shape[1]):
            outside = outside - (torch.dot(outside, basis[:, k]) / torch.dot(basis[:, k], basis[:, k])) * \
                basis[:, k]
        nrm = float(outside.norm().item())
        if nrm <= 1e-9 * max(1e-30, float(grad.norm().item())):
            break
        weakest = min(range(basis.shape[1]), key=lambda j: abs(coef[j]))
        kept = basis[:, weakest].clone()               # the one extra wide frame a rotation may cost
        basis[:, weakest] = outside / nrm              # in place: the frame never holds two bases
        cf, got, did = fit_coef(basis, fit_rounds, grid_points)
        fits += did
        if got < best - 1e-15:
            coef, best, swaps = cf, got, swaps + 1
        else:
            basis[:, weakest] = kept
        outside = grad = kept = None
        probe_mem("subspace rotated %d" % (rotation + 1))

    secs = time.time() - t0
    with torch.no_grad():
        dw = wide_of(basis, coef)
        after = mse(dw)
        norms = [float(basis[:, k].norm().item()) for k in range(basis.shape[1])]
    peak_alloc = float(torch.cuda.max_memory_allocated() / 2 ** 20) if dev == "cuda" else 0.0
    peak_resv = float(torch.cuda.max_memory_reserved() / 2 ** 20) if dev == "cuda" else 0.0
    return {"before_mse": before, "after_mse": after, "oracle_mse": oracle,
            "removed_pct": 100.0 * (1.0 - after / before) if before else 0.0,
            "seconds": secs, "rank": rank, "fit_rounds": int(fit_rounds), "grid_points": int(grid_points),
            "refresh_rounds": int(refresh_rounds), "curve": curve,
            "coef": [float(v) for v in np.asarray(coef, dtype=np.float64)], "basis_norm": norms,
            "peak_alloc_mib": peak_alloc, "peak_reserved_mib": peak_resv,
            "dw": dw.detach().cpu().reshape(1, chans), "device": dev, "rows": int(rows), "source": source,
            "fits": int(fits), "subspace_swaps": int(swaps), "memory_phases": mem_phases,
            "worst_abs_over_weights": float(dw.abs().max().item())}


SHIFT_SEARCH = 4                            # a hint prefix can gain or lose a token where it meets the task


def _seat_maps(spec, layer, expert, dim, what):
    """(file -> {token: (h_pre, h_post partial)}, the cards that carry the seat, the reader's report).

    `read_tap` already refuses a foreign header, a second format version and a width that belongs to another model;
    this only answers the two questions a pair needs: which leaves have a row for *this* seat, and what the framing
    said about them."""
    files, report = read_tap(spec, layer, expert, dim, what)
    cards = sorted([name for name, rows in files.items() if rows])
    return files, cards, report


def pair_rows(pre_files, pre_cards, tgt_files, tgt_cards, shift=0, question_tokens=0, search=SHIFT_SEARCH,
              same_files=False):
    """One pair's rows: the untapped pass on the left, the teacher-hinted pass on the right, matched *token for token of
    the same question*.

    The hint rides **in front of** the task (`l8b2_pilot.py:622` builds
    "Reference solution:\n...\n\n...\n\n<the task itself>"), and `l8_teacher.py` puts `--system` in front of that,
    so on both sides the task's own token column is the last `Q` positions of the prompt: positions `0..Q-1` for the
    plain pass and `H..H+Q-1` for the hinted one, `H` being the hint's own token count -- which the runner reads off
    the endpoint's two `prompt_tokens` answers rather than guessing it.  A bare `token_pos` join therefore did three
    wrong things at once, and the desk run of 2026-12-29 measured all three: 12 questions' positions pile onto the
    same `0..95` band, the hinted side's question has moved up by `H`, and its `0..H-1` band is the *teacher's text*.
    That run distilled 87..96 rows out of 1,136..1,334 recorded ones
    (`logs/tmp/s8b8_online/distill_24_370.json`: `first_token 1`, `last_token 95`, `tokens_dropped 814`) and the
    answers did not move.

    So a pair is joined at `target_token = plain_token + shift`, over `plain_token < question_tokens` only -- the
    hint's own rows are context, not a task the seat was asked to redo.  `shift` comes in as the endpoint's token
    difference; the +-`search` band exists because a tokeniser may glue the hint's last newline onto the task's first
    character, which moves the whole column by one.  It is only ever spent to get **more** rows: a shift that matches
    as many rows as the nominal one loses to it, and `same_files` (self-distillation, where there is no hint to
    shift) never searches at all.

    Returns (h_pre rows, h_post target rows, what the alignment answered).
    """
    import numpy as np
    nominal, bound = int(shift), int(question_tokens or 0)
    problems = []
    keys_pre = set.intersection(*[set(pre_files[name]) for name in pre_cards])
    keys_tgt = set.intersection(*[set(tgt_files[name]) for name in tgt_cards])
    if bound > 0:
        keys_pre = set(tok for tok in keys_pre if 0 <= tok < bound)
    moves = [0] if (same_files or int(search) <= 0) else list(range(-int(search), int(search) + 1))
    best = None
    for delta in moves:
        where = nominal + int(delta)
        toks = sorted(tok for tok in keys_pre if (tok + where) in keys_tgt)
        ranked = (-len(toks), abs(int(delta)))
        if best is None or ranked < best[0]:
            best = (ranked, where, toks)
    (_, chosen, tokens) = best
    xs, ys = [], []
    for tok in tokens:
        xs.append(pre_files[pre_cards[0]][tok][0])
        for name in pre_cards[1:]:
            other = pre_files[name][tok][0]
            if not np.array_equal(other, xs[-1]):
                problems.append("token %d: two cards disagree on h_pre in %s" % (tok, name))
        ys.append(sum(tgt_files[name][tok + chosen][1] for name in tgt_cards))
    return xs, ys, {"shift": int(chosen), "nominal_shift": int(nominal), "searched": int(search) if not same_files
                    else 0, "rows": len(tokens), "question_tokens": bound,
                    "plain_rows_recorded": len(keys_pre), "target_rows_recorded": len(keys_tgt),
                    "tokens_dropped": (len(keys_pre) - len(tokens)) + (len(keys_tgt) - len(tokens)),
                    "first_token": int(tokens[0]) if tokens else None,
                    "last_token": int(tokens[-1]) if tokens else None, "problems": problems}


def tap_pairs_input(manifest_path, layer, expert, dim, max_rows):
    """((h_pre rows, h_post target rows), report) from a per-question pair manifest -- the `--tap-pairs` path.

    The manifest is what the live cycle writes when it takes one question per window (`l8b2_online_idle.py`):
    `{"alignment_mode": "per_item_suffix", "pairs": [{"item", "plain", "target", "question_tokens", "shift"}, ...]}`.
    Each pair names a window of its own, so a token in it can only be that question's token; `pair_rows` then does the
    suffix shift.  Every pair's rows are concatenated into one fit -- one difference per seat, learned over all the
    failed questions at once, which is what the fold can carry (one ledger row per seat).  With more rows than
    `--rows` allows the rows are taken round-robin across questions, so a long question cannot spend the whole budget
    and a short one is not silently dropped.

    A pair this seat never fired in is *not* a failure: `l2: dyn` moves seats between the cards and the tier while the
    process runs, and the run that treats one empty window as fatal can never finish (the Step 8b-3 lesson).  It is
    listed under `skipped_pairs` with its row counts, and the pairs that did fire carry the fit."""
    import numpy as np
    with open(manifest_path, encoding="utf-8") as fh:
        try:
            doc = json.load(fh)
        except ValueError as exc:
            raise SystemExit("%s is not JSON (%s), and a pair manifest is what tells one question's rows from "
                             "another's" % (manifest_path, exc))
    mode = str(doc.get("alignment_mode") or "")
    if mode != "per_item_suffix":
        raise SystemExit("%s answers alignment_mode %r, and this tool only reads %r: per-question windows joined on "
                         "the task's shared token suffix (pair_rows)" % (manifest_path, mode, "per_item_suffix"))
    groups, per_item, skipped, problems = [], [], [], []
    dropped, cards_pre, cards_tgt = 0, [], []
    for pair in doc.get("pairs") or []:
        item = str(pair.get("item") or "?")
        plain, target = str(pair.get("plain") or ""), str(pair.get("target") or "")
        if not plain or not target:
            problems.append("pair %s names plain=%r target=%r: a pair is two closed windows, and one of them is "
                            "missing" % (item, plain, target))
            continue
        pre_files, pre_cards, pre_rep = _seat_maps(plain, layer, expert, dim, "pair %s plain window" % item)
        same = (target == plain)
        tgt_files, tgt_cards, tgt_rep = (pre_files, pre_cards, pre_rep) if same \
            else _seat_maps(target, layer, expert, dim, "pair %s hinted window" % item)
        problems.extend(pre_rep.get("truncated") or [])
        if not same:
            problems.extend(tgt_rep.get("truncated") or [])
        cards_pre.extend(pre_cards)
        cards_tgt.extend(tgt_cards)
        if not pre_cards or not tgt_cards:
            skipped.append({"item": item, "why": "%s carries no row for layer %d expert %d: the seat moved out from "
                                                 "under this window (l2: dyn), so there is nothing to pair"
                            % ("the plain window" if not pre_cards else "the hinted window", layer, expert),
                            "plain_rows": sum(len(v) for v in pre_files.values() if v),
                            "hinted_rows": sum(len(v) for v in tgt_files.values() if v)})
            continue
        xs, ys, info = pair_rows(pre_files, pre_cards, tgt_files, tgt_cards, shift=int(pair.get("shift") or 0),
                                 question_tokens=int(pair.get("question_tokens") or 0),
                                 search=int(pair.get("shift_search", SHIFT_SEARCH)), same_files=same)
        problems.extend(info["problems"])
        dropped += int(info["tokens_dropped"])
        one = {"item": item, "rows": int(info["rows"]), "shift": int(info["shift"]),
               "nominal_shift": int(info["nominal_shift"]), "question_tokens": int(info["question_tokens"]),
               "plain_rows_recorded": int(info["plain_rows_recorded"]),
               "hinted_rows_recorded": int(info["target_rows_recorded"]),
               "first_token": info["first_token"], "last_token": info["last_token"],
               "plain_window": plain, "hinted_window": target}
        per_item.append(one)
        if not xs:
            skipped.append({"item": item, "why": "no plain token of this question has a hinted row at shift %d "
                                                 "(nominal %d): the hint prefix moved the task by more than the "
                                                 "search covers, or the seat answered one pass and not the other"
                            % (info["shift"], info["nominal_shift"]),
                            "plain_rows": int(info["plain_rows_recorded"]),
                            "hinted_rows": int(info["target_rows_recorded"])})
            continue
        groups.append((xs, ys))
    take, cap = [], max(1, int(max_rows))
    for depth in range(max([len(one[0]) for one in groups], default=0)):
        for xs, ys in groups:
            if depth < len(xs):
                take.append((xs[depth], ys[depth]))
                if len(take) >= cap:
                    break
        if len(take) >= cap:
            break
    if not take:
        raise SystemExit("layer %d expert %d: no pair in %s hands this seat a matched token, so there is nothing to "
                         "fit (%d pair(s) asked, %d skipped)"
                         % (layer, expert, os.path.basename(manifest_path), len(per_item) + len(skipped),
                            len(skipped)))
    xs = np.stack([one[0] for one in take])
    ys = np.stack([one[1] for one in take])
    report = {"alignment_mode": "per_item_suffix", "manifest": manifest_path, "aligned_pairs": len(groups),
              "pairs_asked": len(per_item), "per_item_rows": per_item, "skipped_pairs": skipped,
              "rows_used": len(take), "tokens_dropped": int(dropped),
              "first_token": min([one["first_token"] for one in per_item if one["first_token"] is not None],
                                 default=None),
              "last_token": max([one["last_token"] for one in per_item if one["last_token"] is not None], default=None),
              "pre_cards": sorted(set(cards_pre)), "target_cards": sorted(set(cards_tgt)), "problems": problems}
    return (xs, ys), report


def refuse_mother_write(path, mother_leaves, what):
    """The absolute path of one of our own small files, or a refusal when it names a mother leaf.

    run/20261228-152000 paid for this: `kc.dump_json(cmd[5], hint)` wrote the fork's portrait onto `--mother-gguf`'s
    own 55,063,448,064 byte file, because `cmd[5]` is that flag's value and not the hint's path.  `kc.dump_json` is
    an `os.replace`, so the name is not a warning -- it is the file."""
    real = os.path.abspath(str(path))
    if real in set(os.path.abspath(str(one)) for one in mother_leaves):
        raise SystemExit("%s would be written onto %s, and a mother leaf is read-only to this tool" % (what, real))
    return real


def write_safetensors(path, tensor_name, arr):
    """One F32 tensor, written so `payload_off` names its first byte: the diff a delta is cut from is plain f32."""
    import numpy as np
    given = np.asarray(arr, dtype=np.float32)
    flat = np.ascontiguousarray(given.reshape(1, -1) if given.ndim == 1 else given)
    header = {tensor_name: {"dtype": "F32", "shape": [int(flat.shape[0]), int(flat.shape[1])],
                            "data_offsets": [0, int(flat.nbytes)]}}
    blob = json.dumps(header, separators=(",", ":")).encode("utf-8")
    blob += b" " * ((-len(blob)) % 8)
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(blob)))
        f.write(blob)
        f.write(flat.tobytes(order="C"))
    return 8 + len(blob), int(flat.nbytes)


def delta_plan(model_id, out_dir, args, base, diff_knob, diff_off, chans, rank, quant, ledger_path, arch_note):
    return {
        "model_id": model_id,
        "family": args.family,
        "payload_class": "DISTILL_RW",
        "format_tag": "LOWRANK_DELTA",
        "dirty": False,
        "rows_per_bank_max": 0,
        "first_bank_index": 0,
        "out_knob": ld.require_knob(args.out_knob, out_dir, "the delta bank directory (--out-knob)", is_dir=True),
        "asset_prefix": args.asset_prefix,
        "rank": int(rank),
        # Required by the parser, and pinned to 0 for a low-rank delta: `plane_index` is a BITPLANE_SLICE field, and
        # `bank_split.hpp:2143` refuses any other value once the tag is LOWRANK_DELTA.  `encode-delta` reads every key
        # of kKeys (bank_split.hpp:2028-2032 / :2060), so a plan that omits it is refused outright.
        "plane_index": 0,
        "quant": str(quant or "").lower(),
        "base": {
            "path_knob": base["path_knob"], "idx_knob": base["idx_knob"],
            "payload_off": int(base["payload_off"]), "row_bytes": int(base["row_bytes"]),
            "first_row": int(base["first_row"]), "count": int(base["count"]), "dtype": str(base["dtype"]).lower(),
        },
        "diff": {"file_format": "safetensors", "path_knob": diff_knob, "payload_off": int(diff_off),
                 "first_row": int(base["first_row"]), "count": int(base["count"]), "elems_per_row": int(chans)},
        "manifest": {"path": ledger_path, "nvme_knob": args.out_knob, "hdd_knob": args.hdd_knob,
                     "quant": str(quant or "").lower(), "arch_note": arch_note},
    }


def read_delta_bank(idx_path, bank_path, rank, chans):
    """Read a delta bank back: the coefficient rows and the shared basis its meta row carries."""
    import numpy as np
    doc, why = kc.load_json(idx_path)
    if doc is None:
        raise SystemExit("%s: %s" % (idx_path, why))
    rows = doc.get("rows") or []
    payload, meta, crc_problems, size_ok = [], [], [], True
    with open(bank_path, "rb") as f:
        for row in rows:
            rid, off, nb = int(row["row_id"]), int(row["off_in_bank"]), int(row["bytes"])
            f.seek(off)
            buf = f.read(nb)
            if len(buf) != nb:
                raise SystemExit("%s row %d: asked %d bytes at %d and the file answered %d" % (idx_path, rid, nb,
                                                                                               off, len(buf)))
            if kc.crc64_hex(buf) != str(row["crc64"]):
                crc_problems.append("row %d crc64 %s != the .idx's %s" % (rid, kc.crc64_hex(buf), row["crc64"]))
            if rid >= 10 ** 9:
                meta.append((rid, buf))
            else:
                payload.append((rid, buf))
    if not payload or not meta:
        raise SystemExit("%s names %d payload row(s) and %d meta row(s): a delta bank is one and the other"
                         % (idx_path, len(payload), len(meta)))
    basis = np.frombuffer(meta[0][1][:rank * chans * 4], dtype="<f4").astype(np.float32).reshape(rank, chans)
    per_row = []
    for rid, buf in payload:
        coef = np.frombuffer(buf[:rank * 4], dtype="<f4").astype(np.float32)
        per_row.append({"row_id": int(rid), "coef": coef, "restored": (coef[:, None] * basis).sum(axis=0)})
    # `row_id` / `coef` / `restored` keep naming the first payload row, which is what every single-seat caller and
    # every test written before Step 8b-5 reads.  `per_row` is what a bank of several seats has to answer with: the
    # basis is one shared meta row, and a seat that reads the first row's coefficients folds somebody else's expert.
    return {"row_id": per_row[0]["row_id"], "meta_row_id": int(meta[0][0]), "coef": per_row[0]["coef"],
            "basis": basis, "restored": per_row[0]["restored"], "per_row": per_row,
            "crc_problems": crc_problems, "rows": len(rows)}


def fold_ledger_line(layer, expert, row, bank_ref, base_ref, digest):
    """One `delta_fold::parse_src_line` row (engine/src/split/src/delta_fold.hpp:933-999).

    The parser whitelists keys and refuses a line that names anything else, so the line carries exactly
    `layer= expert= row= tag= bank= base= digest=`.  `quant=` is left out on purpose: it is optional
    (delta_fold.hpp:925, "compared and never interpreted") and the engine compares it against the base row's own
    quant name (engine.cu:2121) -- the one fact a solver cannot promise from outside the process.  Both hand-written
    fold ledgers this line copies leave it out.

    `bank=` and `base=` stay `${NAME}` refs: the tier resolves them through bank128::resolve_ref
    (engine/src/split/src/bank128.hpp:1093-1108), which refuses anything that is not `${NAME}` or
    `${NAME}/a/relative/path`.  The 2026-12-28 desk run wrote expanded absolute paths here, so the fold would have
    refused the ledger line by line (engine.cu:2067, :2097) whatever the reload endpoint answered."""
    for ref, what in ((bank_ref, "the delta bank"), (base_ref, "the identity base bank")):
        if not str(ref).startswith("${"):
            raise SystemExit("%s is named %r, and a fold ledger only carries ${NAME} or ${NAME}/a/relative/path: "
                             "bank128.hpp:1093-1097 refuses every other shape" % (what, ref))
    return ("layer=%d expert=%d row=%d tag=LOWRANK_DELTA bank=%s base=%s digest=%s\n"
            % (int(layer), int(expert), int(row), bank_ref, base_ref, digest))


def bundle_main(args, seats):
    """Several neighbouring seats of one layer, distilled in one pass and crystallized into ONE base bank.

    A rank above 1 can only be crystallized this way.  The low-rank basis of a delta bank *is* that bank's meta row,
    and `bank_split encode-delta` bounds a bank by `source.payload_bytes = count x the diff's row_bytes`
    (bank_split.hpp:2475) while the meta row has to sit inside that range (bank128.hpp:1726-1731, the refusal
    "row 1000000000 reaches outside the source's payload range").  A one-seat bank therefore carries rank 1 and a bank
    of N seat rows carries up to rank N -- and the only thing that cuts N rows into one bank is
    `tools/l8_fork.py --seats`, which lays out one bank per *maximal run of neighbouring experts inside one layer*
    (l8_fork.py:218-241).  Scattered seats split into several banks and buy no rank at all, which is why the seat
    table is refused here, before the card, rather than left for a reader of the JSON to notice afterwards.

    What a bundle costs the tier is the same either way and worth saying out loud: one rank term is
    `chans x 4` = 18.75 MiB of basis at this model (delta_fold.hpp:103-110), so four seats as four rank-1 banks and
    four seats as one rank-4 bank each hold 75 MiB of basis.  A bundle is not more capacity per seat; it is N seats'
    differences sharing one basis -- exact at rank = N, a compression below it.  So every row's restoration error is
    measured back out of the bank bytes below instead of being assumed.

    The tier budget has to be opened for it: `FNX_PF_DELTA_FOLD_MIB` is split in two by l2_pf.cu's fold_setup, and
    the default 128 leaves 64 MiB for basis -- three rank terms, not four.  A rank-4 bundle boots with 256.
    """
    import numpy as np
    geom = mother_geometry(args.mother_gguf)
    nexp, chans = int(geom["experts"]), int(geom["chans"])
    asked = ["%d:%d" % (layer, expert) for (layer, expert) in seats]
    ids = [kc.row_of(layer, expert, nexp) for (layer, expert) in seats]
    runs = lf.group_runs([{"layer": layer, "expert": expert} for (layer, expert) in seats], nexp)
    if len(runs) != 1 or len(runs[0]["experts"]) != len(seats):
        raise SystemExit("%s cannot be bundled: one bank is one run of neighbouring experts inside one layer "
                         "(l8_fork.py:218-241), and this seat table lays out as %d run(s) over rows %s.  Separate "
                         "banks each carry their own rank ceiling, so four scattered seats are still four rank-1 "
                         "deltas.  Distill these one at a time at --rank 1, or name a consecutive run inside one "
                         "layer (for example 24:370,24:371,24:372,24:373)" % (args.seat, len(runs), ids))

    rank, asked_rank = int(args.rank), int(args.rank)
    seat_cap = min(len(seats), RANK_MAX_FOLD)
    if rank > seat_cap:
        raise SystemExit("rank %d over %d seat row(s) is above what one bank can carry: the basis is the bank's meta "
                         "row and encode-delta bounds it by count x row_bytes (bank_split.hpp:2475 and "
                         "bank128.hpp:1726-1731), so N seats hold rank <= N; the fold's own ceiling is %d "
                         "(DA_RANK_MAX, delta_apply.hpp:44 / delta_fold.hpp:576-577).  Ask --rank <= %d, or name "
                         "%d neighbouring seats of one layer" % (rank, len(seats), RANK_MAX_FOLD, seat_cap, rank))
    if not args.make_base and not (args.base_bank and args.base_idx):
        raise SystemExit("a delta has to add itself onto whole rows: give --make-base, or --base-bank and --base-idx")

    # The third question the fork will ask, answered here because the fit cannot see it.  A bundle's base is cut by
    # `l8_fork.py`, which needs `ffn_down_exps` to come in 32-value blocks -- nine of this mother's 48 layers carry
    # `Q2_0` (64) and are uncutable at any rank, and a rank-4 bundle of four of them spends 90 seconds on the card
    # first (measured 2026-12-29: 8:370..373 fitted -62.58% .. -66.45% and then died at l8_fork.py:418).
    rules = bundle_cut_rules(args.mother_gguf, seats)
    if not rules["ok"]:
        raise SystemExit("%s cannot be crystallized at all: %s" % (args.seat, rules["why"]))

    report = {"stage": "8b-2.distill.bundle", "ok": True,
              "seats": [{"layer": seats[pos][0], "expert": seats[pos][1], "row": ids[pos]}
                        for pos in range(len(seats))],
              "bundle": {"how": "one l8_fork run, one base bank, one %d-row diff" % len(seats),
                         "run": runs[0], "rank_requested": asked_rank, "rank": rank,
                         "rank_cap_bundle": seat_cap, "rank_cap_fold": RANK_MAX_FOLD,
                         "fold_tier_note": "rank %d costs %d MiB of basis; FNX_PF_DELTA_FOLD_MIB has to be 256 for "
                                           "rank 4 (delta_fold.hpp:103-110)"
                                           % (rank, (chans * 4 * rank) // 2 ** 20)},
              "guards": gpu_guards(args.device),
              "mother": {"shards": [os.path.basename(p) for p in geom["shards"]], "arch": geom["arch"],
                         "n_model": geom["n_model"], "ff": geom["ff"], "experts": nexp, "chans": chans},
              "rank": rank, "rank_cap_fold": RANK_MAX_FOLD, "rows": args.rows, "seed": args.seed,
              "alpha_zero_only": bool(args.alpha_zero_only), "mother_ro": {}, "dequant_pinned": {},
              "skipped_seats": [], "distilled": None, "crystallized": None, "written": [],
              "commands": [], "tap": {}, "fork_block_rule": rules}

    mother_leaves = set(os.path.abspath(p) for p in geom["shards"])

    def write_small(path, doc, what):
        refuse_mother_write(path, mother_leaves, what)
        return kc.dump_json(path, doc)

    before_mother = kc.snapshot_paths(geom["shards"])
    if args.dry_run:
        report["dry_run"] = True
        report["would"] = {"seats": asked, "rows_of_one_bank": len(seats), "rank": rank,
                           "fit_rounds": args.fit_rounds, "grid_points": args.grid_points,
                           "refresh_rounds": args.refresh_rounds, "out_dir": args.out_dir,
                           "bank_split": args.bank_split, "diff_rows": [len(seats), chans],
                           "basis_bytes_per_rank_term": chans * 4,
                           "boot_env_note": "the stage has to boot with FNX_PF_DELTA_FOLD_MIB=256 for rank 4"}
        report["commands"] = [["python3", os.path.join(TOOLS_DIR, "l8_fork.py"), "--seats", "<%d seats>" % len(seats),
                               "--mother-gguf", args.mother_gguf, "--out-dir", args.out_dir],
                              ["%s" % args.bank_split, "encode-delta", "<delta plan.json>"]]
        report["mother_ro"] = kc.verify_unchanged(before_mother, kc.snapshot_paths(geom["shards"]))
        report["would"]["mother_ro_problems"] = report["mother_ro"]
        print(json.dumps(report, ensure_ascii=False, sort_keys=True, default=str))
        return 0

    tmp = os.path.join(args.out_dir, "work")
    os.makedirs(tmp, exist_ok=True)
    os.makedirs(args.out_dir, exist_ok=True)
    os.environ["L8B2_OUT"] = args.out_dir
    os.environ.setdefault("ZB128_HDD", args.out_dir)
    if args.hdd_knob == "${ZB128_HDD}":
        args.hdd_knob = ld.require_knob(args.hdd_knob, os.environ["ZB128_HDD"], "the plan's HDD tier (--hdd-knob)")

    if args.device == "cuda":
        os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    import torch
    if args.device == "cuda":
        torch.cuda.init()
        torch.cuda.set_per_process_memory_fraction(MEM_FRACTION, 0)      # guard 3
        torch.cuda.reset_peak_memory_stats()

    # One seat at a time, inside the same 768 MiB frame a single seat used: the difference is kept (it is the diff the
    # delta is cut from), the weights and the fit's frames are not.  `empty_cache` between seats is what keeps the
    # run's peak at one seat's peak instead of N of them, and the sampler runs across the whole bundle so the number
    # reported is the peak of the run rather than of one seat.
    sampler = VramSampler() if args.device == "cuda" else None
    if sampler:
        sampler.start()
    wide_all = np.empty((len(seats), chans), dtype=np.float32)
    detail = []
    for pos, (layer, expert) in enumerate(seats):
        seat = "%d:%d" % (layer, expert)
        report["dequant_pinned"][seat] = {}
        mother = read_seat(args.mother_gguf, layer, expert)
        if int(mother["chans"]) != chans:
            raise SystemExit("the wide channel count moved between seats: %d at the first and %d at %d"
                             % (chans, int(mother["chans"]), seat))
        for which in lf.TENSOR_WHICH:
            blk = mother["blocks"][which]
            report["dequant_pinned"][seat][which] = oracle_check(args.oracle, blk["type"], blk["per_values"],
                                                                 blk["raw"], tmp)
        pairs, tap_report, why = None, None, ""
        if args.tap_pairs:
            try:
                pairs, tap_report = tap_pairs_input(args.tap_pairs, layer, expert, mother["n_model"], args.rows)
            except SystemExit as exc:
                why = str(exc)
        elif args.tap:
            try:
                pairs, tap_report = tap_input(args.tap, args.tap_target, layer, expert, mother["n_model"], args.rows)
            except SystemExit as exc:
                why = str(exc)
        if why:
            # A seat the pass never fired in has no rows to fit.  That is the cycle's fact and not the solver's: the
            # seat is named and skipped, and the rows that *did* answer are still crystallized together.
            report["skipped_seats"].append({"seat": seat, "row": ids[pos], "why": why})
            report["tap"][seat] = None
            del mother
            if args.device == "cuda":
                torch.cuda.empty_cache()
            continue
        report["tap"][seat] = tap_report
        d = distill(torch, (layer, expert), mother["blocks"], chans, args.rows, rank, args.seed,
                    args.alpha_zero_only, args.fit_rounds, args.grid_points, args.refresh_rounds, pairs)
        wide_all[pos] = np.asarray(d["dw"], dtype=np.float32).reshape(-1)
        row_view = wide_all[pos]
        detail.append({"seat": seat, "row": ids[pos], "source": d["source"], "rows": int(d["rows"]),
                       "before_mse": d["before_mse"], "after_mse": d["after_mse"], "oracle_mse": d["oracle_mse"],
                       "removed_pct": d["removed_pct"], "seconds": d["seconds"], "fits": int(d["fits"]),
                       "subspace_swaps": int(d["subspace_swaps"]), "coef": d["coef"], "basis_norm": d["basis_norm"],
                       "peak_alloc_mib": d["peak_alloc_mib"], "peak_reserved_mib": d["peak_reserved_mib"],
                       "dw_absmax": float(np.abs(row_view).max()), "dw_l2": float(np.linalg.norm(row_view)),
                       "dw_nonzero": int((row_view != 0).sum()), "device": d["device"]})
        log("seat %s: MSE %s -> %s (%s%%), %s s, %d rows, %s"
            % (seat, d["before_mse"], d["after_mse"], ("%.2f" % d["removed_pct"]), round(d["seconds"], 2),
               d["rows"], d["source"]))
        del d, mother, pairs
        if args.device == "cuda":
            torch.cuda.empty_cache()
    if sampler:
        sampler.stop()
    if not detail:
        raise SystemExit("none of %s answered a single tap row, so a bundle has no difference to crystallize: %s"
                         % (asked, [one["why"] for one in report["skipped_seats"]]))
    skipped = set(one["seat"] for one in report["skipped_seats"])
    keep = [pos for pos, (layer, expert) in enumerate(seats) if "%d:%d" % (layer, expert) not in skipped]
    survivors = [seats[pos] for pos in keep]
    survivor_runs = lf.group_runs([{"layer": layer, "expert": expert} for (layer, expert) in survivors], nexp)
    if len(survivor_runs) != 1:
        raise SystemExit("the %d seat(s) that answered (%s) are no longer one run of neighbours -- %d run(s) -- so no "
                         "single bank can carry them together.  Distill the survivors one at a time at --rank 1"
                         % (len(survivors), ",".join("%d:%d" % one for one in survivors), len(survivor_runs)))
    wide = wide_all if len(keep) == len(seats) else np.ascontiguousarray(wide_all[keep])
    if rank > len(survivors):
        # encode-delta bounds the basis by the bank's own row count (bank_split.hpp:2475), so a cold seat does not
        # only cost a seat: it lowers the ceiling.  The run says which rank it actually crystallized.
        report["bundle"]["rank_reduced_to_survivors"] = len(survivors)
        rank = len(survivors)
        report["rank"] = rank
        report["bundle"]["rank"] = rank
    first_layer, first_expert = survivors[0]
    model_id = "%s-l%d-e%d-r%d" % (args.asset_prefix, first_layer, first_expert, rank)
    diff_path = os.path.join(tmp, "%s-diff.safetensors" % model_id)
    diff_off, diff_bytes = write_safetensors(diff_path, "delta_wide", wide)
    os.environ["L8B2_DIFF"] = diff_path

    want_ids = [kc.row_of(layer, expert, nexp) for (layer, expert) in survivors]
    base = {"path_knob": "", "idx_knob": "", "payload_off": 0, "row_bytes": 0, "first_row": int(want_ids[0]),
            "count": len(survivors), "dtype": ""}
    if args.make_base:
        fork_dir = os.path.join(args.out_dir, "base")
        os.makedirs(fork_dir, exist_ok=True)
        seats_doc = write_small(os.path.join(tmp, "%s-seats.json" % model_id),
                                {"stage": "8b-1.heat", "top_k": len(survivors),
                                 "seats": [{"layer": layer, "expert": expert} for (layer, expert) in survivors]},
                                "the seat table")
        os.environ["ZB128_L8_OUT"] = fork_dir
        os.environ["ZB128_L8_STAGING"] = lf.staging_path_for(fork_dir, "%s-id" % args.asset_prefix)
        hint_path = os.path.join(tmp, "%s-hint.json" % model_id)
        fork_meta = os.path.join(fork_dir, "%s-fork.json" % model_id)
        cmd = [sys.executable, os.path.join(TOOLS_DIR, "l8_fork.py"),
               "--seats", seats_doc, "--mother-gguf", args.mother_gguf, "--mother-hint", hint_path,
               "--out-dir", fork_dir, "--asset-prefix", "%s-id" % args.asset_prefix, "--alpha", "0",
               "--model-id-base", args.model_id_base,
               "--family", args.family, "--payload-class", "COLD_STREAM", "--out-knob", "${ZB128_L8_OUT}",
               "--staging-knob", "${ZB128_L8_STAGING}", "--nvme-knob", "${ZB128_L8_OUT}",
               "--hdd-knob", args.hdd_knob, "--bank-split", args.bank_split, "--meta-out", fork_meta]
        portrait = lh.model_portrait(geom["shards"])        # the shards this run resolved, never a re-glob
        write_small(hint_path, lh.hint_body(portrait, "mother"), "the mother's own portrait")
        report["commands"].append(cmd)
        out, rc = ld.run(cmd, timeout=1800.0)
        if rc != 0:
            raise SystemExit("the identity base for the bundle did not cut (rc=%d): %s" % (rc, out[-400:]))
        meta, why = kc.load_json(fork_meta)
        if meta is None:
            raise SystemExit("the fork's meta will not read: %s" % why)
        fork_sets = meta.get("sets") or []
        if len(fork_sets) != 1:
            raise SystemExit("the bundle asked for one run of seats and the fork answered %d set(s): %s"
                             % (len(fork_sets), [str(one.get("model_id")) for one in fork_sets]))
        fork_ledger = str(fork_sets[0].get("ledger_path") or "")
        man, why = kc.load_json(fork_ledger)
        if man is None:
            raise SystemExit("the fork's ledger will not read: %s" % (why or fork_ledger))
        bank_asset = next((one for one in (man.get("assets") or [])
                           if str(one.get("idx_knob") or "") and str(one.get("path_knob") or "").endswith(".bank128")),
                           None)
        if bank_asset is None:
            raise SystemExit("the fork's ledger at %s names no .bank128 with an .idx, so the delta has no base bank"
                             % fork_ledger)
        base["path_knob"], base["idx_knob"] = str(bank_asset.get("path_knob")), str(bank_asset.get("idx_knob"))
        bank_p, _ = kc.expand_knob(base["path_knob"])
        idx_p, _ = kc.expand_knob(base["idx_knob"])
        ix, _ = kc.load_json(idx_p)
        rows = ix.get("rows") or []
        base["payload_off"] = int((ix.get("source") or {}).get("payload_off") or 0)
        base["first_row"], base["count"], base["row_bytes"], base["dtype"] = int(rows[0]["row_id"]), len(rows), \
            int(rows[0]["bytes"]), str(rows[0].get("dtype") or "")
        got_ids = [int(one["row_id"]) for one in rows]
        if got_ids != want_ids:
            raise SystemExit("the bundle asked for rows %s and the fork cut %s: a delta adds itself onto the rows it "
                             "was measured on, and a row in between belongs to a seat nobody distilled "
                             "(l8_fork.py:218-241)" % (want_ids, got_ids))
        report["base"] = {"how": "l8_fork identity cut of %d seats" % len(survivors), "bank": bank_p, "idx": idx_p,
                          "rows": len(rows), "first_row": base["first_row"], "row_bytes": base["row_bytes"],
                          "dtype": base["dtype"], "row_ids": got_ids,
                          "model_id": str(fork_sets[0].get("model_id") or ""), "ledger": fork_ledger,
                          "identity_rows": meta.get("identity_rows"), "mother_reads": meta.get("mother_reads"),
                          "mother_unchanged": meta.get("mother_unchanged"),
                          "cut_crc_problems": (fork_sets[0].get("cut") or {}).get("crc_problems")}
    else:
        bank_p, _ = kc.expand_knob(args.base_bank) if args.base_bank.startswith("${") else (args.base_bank, "")
        idx_p, _ = kc.expand_knob(args.base_idx) if args.base_idx.startswith("${") else (args.base_idx, "")
        ix, why = kc.load_json(idx_p)
        if ix is None:
            raise SystemExit("%s: %s" % (idx_p, why))
        rows = ix.get("rows") or []
        base.update({"path_knob": args.base_bank, "idx_knob": args.base_idx, "count": len(rows),
                     "first_row": int(rows[0]["row_id"]), "row_bytes": int(rows[0]["bytes"]),
                     "payload_off": int((ix.get("source") or {}).get("payload_off") or 0),
                     "dtype": str(rows[0].get("dtype") or "")})
        report["base"] = {"how": "given", "bank": bank_p, "idx": idx_p, "rows": len(rows),
                          "first_row": base["first_row"], "row_bytes": base["row_bytes"], "dtype": base["dtype"],
                          "row_ids": [int(one["row_id"]) for one in rows]}
        base["path_knob"], base["idx_knob"] = args.base_bank, args.base_idx

    if int(rank) > int(base["count"]):
        raise SystemExit("rank %d cannot be cut into a delta bank of %d seat row(s): the basis is the bank's meta row "
                         "and encode-delta bounds it by count x the diff's row width (bank_split.hpp:2475 and "
                         "bank128.hpp:1726-1731).  Ask for rank <= %d" % (rank, base["count"], base["count"]))

    ledger_path = os.path.join(args.out_dir, "%s.manifest" % model_id)
    plan = delta_plan(model_id, args.out_dir, args, base, args.diff_knob, diff_off, chans, rank,
                      base["dtype"] or "f32", ledger_path,
                      "8b-2 bundle: rank-%d delta over %d seats (%s), %d activation rows, %d steps"
                      % (rank, len(survivors), ",".join("%d:%d" % one for one in survivors),
                         sum(int(one["rows"]) for one in detail), sum(int(one["fits"]) for one in detail)))
    plan_path = write_small(os.path.join(tmp, "%s-plan.json" % model_id), plan, "the delta plan")
    report["written"].append(plan_path)
    dry_cmd = [args.bank_split, "encode-delta", plan_path, "--dry-run"]
    run_cmd = [args.bank_split, "encode-delta", plan_path]
    report["commands"] += [dry_cmd, run_cmd]
    out, rc = ld.run(dry_cmd, timeout=600.0)
    if rc != 0:
        raise SystemExit("the bundle's delta plan is refused: %s" % out[-500:])
    report["crystallized"] = {"dry_run_lines": list(out)[-6:], "plan": plan_path, "diff_rows": list(wide.shape)}
    out, rc = ld.run(run_cmd, timeout=3600.0)
    report["crystallized"]["encode_rc"] = rc
    if rc != 0:
        raise SystemExit("bank_split encode-delta stopped on the bundle: %s" % out[-500:])
    man, why = kc.load_json(ledger_path)
    if man is None:
        raise SystemExit("the delta ledger will not read back: %s" % why)
    asset = (man.get("assets") or [{}])[0]
    rbank, _ = kc.expand_knob(str(asset.get("path_knob")))
    ridx, _ = kc.expand_knob(str(asset.get("idx_knob")))
    back = read_delta_bank(ridx, rbank, rank, chans)

    # Every row read back out of the bank, against the wide difference this run asked for.  At rank = N the fit is
    # exact to float rounding; below it this is the compression's price, said per seat and not hidden in an average.
    by_row = dict((int(one["row_id"]), one) for one in back["per_row"])
    crystal, worst_rel, worst_abs = [], 0.0, 0.0
    for pos, (layer, expert) in enumerate(survivors):
        rid = kc.row_of(layer, expert, nexp)
        got = by_row.get(rid)
        if got is None:
            raise SystemExit("the delta bank came back without row %d of %d: %s names %s"
                             % (rid, len(survivors), ridx, sorted(by_row)))
        intended = np.asarray(wide[pos], dtype=np.float64)
        err = np.asarray(got["restored"], dtype=np.float64) - intended
        denom = float(np.linalg.norm(intended)) or 1.0
        rel = float(np.linalg.norm(err) / denom)
        absmax = float(np.abs(err).max())
        worst_rel, worst_abs = max(worst_rel, rel), max(worst_abs, absmax)
        crystal.append({"seat": "%d:%d" % (layer, expert), "row": rid, "restoration_rel_l2": rel,
                        "restoration_worst_abs": absmax, "coef": [float(v) for v in got["coef"]]})
    report["crystallized"].update({
        "bank": rbank, "idx": ridx, "ledger": ledger_path, "rows": back["rows"],
        "payload_rows": len(back["per_row"]), "meta_row": back["meta_row_id"],
        "crc_problems": back["crc_problems"], "per_row": crystal,
        "restoration_rel_l2": worst_rel, "restoration_worst_abs": worst_abs})

    report["distilled"] = {"how": "bundle of %d seat(s): one fit each, one bank" % len(survivors),
                           "seats": len(detail), "rows": sum(int(one["rows"]) for one in detail),
                           "fits": sum(int(one["fits"]) for one in detail),
                           "before_mse": float(np.mean([one["before_mse"] for one in detail])),
                           "after_mse": float(np.mean([one["after_mse"] for one in detail])),
                           "removed_pct": float(np.mean([one["removed_pct"] for one in detail])),
                           "seconds": float(sum(float(one["seconds"]) for one in detail)),
                           "per_seat": detail}
    if sampler:
        delta_mib = (sampler.peak_mib - sampler.baseline_mib) \
            if (sampler.peak_mib and sampler.baseline_mib is not None) else None
        report["distilled"].update({"peak_alloc_mib": max(float(one["peak_alloc_mib"] or 0.0) for one in detail),
                                    "peak_reserved_mib": max(float(one["peak_reserved_mib"] or 0.0) for one in detail),
                                    "card_used_before_mib": sampler.baseline_mib,
                                    "card_used_peak_mib": sampler.peak_mib,
                                    "card_used_delta_mib": delta_mib, "vram_samples": sampler.samples,
                                    "inside_frame_budget": (delta_mib < PEAK_BUDGET_MIB)
                                    if delta_mib is not None else None})
    log("bundle: %d seat(s) into 1 bank at rank %d, mean MSE removed %.2f%%, worst restoration_rel_l2 %.3g"
        % (len(survivors), rank, report["distilled"]["removed_pct"], worst_rel))

    digest = ""
    for line in (report["crystallized"].get("dry_run_lines") or []):
        if "folds to" in line:
            digest = line.split()[-1]
    bank_ref, base_ref = str(asset.get("path_knob")), str(base["path_knob"])
    lines = [fold_ledger_line(layer, expert, kc.row_of(layer, expert, nexp), bank_ref, base_ref, digest)
             for (layer, expert) in survivors]
    graduates = args.delta_ledger or os.path.join(args.out_dir, "graduates_delta.txt")
    with open(graduates, "w", encoding="utf-8") as f:
        f.write("# Step 8b-2 delta ledger (tools/l8b2_distill.py, one bundle of %d seats): a fold source line per "
                "seat.\n" % len(survivors))
        f.write("# layer= / expert= / row= / tag= / bank= / base= / digest= is the grammar "
                "delta_fold.hpp:933 parse_src_line reads.\n")
        f.writelines(lines)
    report["written"].append(graduates)
    report["fold_ledger"] = {"path": graduates, "bank_ref": bank_ref, "base_ref": base_ref,
                             "lines": len(lines), "digest": digest,
                             "shared": "one delta bank, one base bank and one base digest carry every seat's row",
                             "exported_knobs": ["L8B2_OUT", "ZB128_L8_OUT"]}
    report["republish"] = {"once_by_a_human": True,
                           "command": kc.republish_command(args.base_url, ledger_path),
                           "env": "FNX_L4_CATALOG_RELOAD_ALLOW_LIST=1"}

    report["mother_ro"] = kc.verify_unchanged(before_mother, kc.snapshot_paths(geom["shards"]))
    report["model_id"] = model_id
    if not args.keep_work:
        shutil.rmtree(tmp, ignore_errors=True)
        shutil.rmtree(os.path.join(args.out_dir, "base"), ignore_errors=True)
        for leaf in (os.path.basename(rbank), os.path.basename(ridx)):
            try:
                os.unlink(os.path.join(args.out_dir, leaf))
            except OSError:
                pass
        report["cleaned"] = True
    if args.json_out:
        write_small(args.json_out, report, "this run's report")
    print(json.dumps(report, ensure_ascii=False, sort_keys=True, default=str))
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(prog="l8b2_distill.py", description=__doc__.splitlines()[0])
    ap.add_argument("--seat", default=DEFAULT_SEAT, help="the seat to distill, <layer>:<expert>.  A comma list of "
                         "neighbouring experts inside one layer bundles them into one base bank, which is the only "
                         "way a rank above 1 can be crystallized (l8_fork.py:218-241 cuts one bank per run of "
                         "neighbours, bank_split.hpp:2475 bounds that bank's meta row by its row count); scattered "
                         "seats are refused before the card")
    ap.add_argument("--mother-gguf", dest="mother_gguf", required=True,
                    help="the mother's own GGUF, read only; a -NNNNN-of-NNNNN leaf resolves every sibling")
    ap.add_argument("--out-dir", dest="out_dir", required=True, help="where the diff, banks and ledger go")
    ap.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    ap.add_argument("--rank", type=int, default=DEFAULT_RANK,
                    help="rank of the delta: <= %d for the fold path, <= %d for the encoder (default %d).  With "
                         "--make-base one seat carries rank 1 -- the basis is the delta bank's meta row, so rank N "
                         "needs a bank of N seat rows (bank_split.hpp:2475)"
                         % (RANK_MAX_FOLD, RANK_MAX_ENCODE, DEFAULT_RANK))
    ap.add_argument("--fit-rounds", dest="fit_rounds", type=int, default=12,
                    help="compass-search rounds per coefficient fit")
    ap.add_argument("--grid-points", dest="grid_points", type=int, default=9,
                    help="multiples of the current step tried per round and coefficient")
    ap.add_argument("--refresh-rounds", dest="refresh_rounds", type=int, default=3,
                    help="subspace rotations: the residual gradient replaces the weakest direction when a refit "
                         "proves it is worth it")
    ap.add_argument("--rows", type=int, default=64, help="activation rows (synthetic unless --tap names a tap file)")
    ap.add_argument("--seed", type=int, default=20261228)
    ap.add_argument("--tap", default="", help="where the run recorded this seat: a directory, a glob or one leaf "
                                             "(src/l8_tap_rules.hpp:43-52)")
    ap.add_argument("--tap-target", dest="tap_target", default="",
                    help="and where the teacher-hint run recorded it; empty means the same files, self-distillation")
    ap.add_argument("--tap-pairs", dest="tap_pairs", default="",
                    help="a per-question pair manifest (l8b2_online_idle.py writes it): one plain window and one "
                         "hinted window per failed question, joined on the task's shared token suffix "
                         "(pair_rows).  It wins over --tap / --tap-target, because joining two whole passes on a "
                         "bare token_pos is how 8b-4 distilled 12 questions against each other")
    ap.add_argument("--alpha-zero-only", dest="alpha_zero_only", action="store_true",
                    help="skip the optimization and crystallize the zero delta, the 8b-1 equivalence check")
    ap.add_argument("--make-base", dest="make_base", action="store_true",
                    help="cut the seat's identity bank with tools/l8_fork.py first and use it as the delta's base")
    ap.add_argument("--base-bank", dest="base_bank", default="", help="an existing identity .bank128 for this seat")
    ap.add_argument("--base-idx", dest="base_idx", default="", help="and its .idx")
    ap.add_argument("--bank-split", dest="bank_split", default=os.environ.get("ZB128_BANK_SPLIT") or BANK_SPLIT_DEFAULT)
    ap.add_argument("--base-url", dest="base_url", default=STAGE_BASE_URL,
                    help="the endpoint the human's one republish command points at (default: the 8b-2 stage)")
    ap.add_argument("--oracle", default=os.path.normpath(DEQ_ORACLE),
                    help="the ggml dequant oracle this run's python decode is pinned against")
    ap.add_argument("--out-knob", dest="out_knob", default="${L8B2_OUT}")
    ap.add_argument("--diff-knob", dest="diff_knob", default="${L8B2_DIFF}")
    ap.add_argument("--hdd-knob", dest="hdd_knob", default="${ZB128_HDD}")
    ap.add_argument("--asset-prefix", dest="asset_prefix", default="l8b2")
    ap.add_argument("--model-id-base", dest="model_id_base", default="l8b2-base",
                    help="the run name the mother stamp is woven onto for the identity base (not a model name)")
    ap.add_argument("--family", default="qwen")
    ap.add_argument("--json-out", dest="json_out", default="")
    ap.add_argument("--keep-work", dest="keep_work", action="store_true",
                    help="leave the diff, the banks and the base behind (they cost ~300 MiB)")
    ap.add_argument("--delta-ledger", dest="delta_ledger", default="",
                    help="where to write the fold ledger the stage boots with (default: <out-dir>/graduates_delta.txt;"
                         " a run that distills several seats names one per seat and joins them, because"
                         " FNX_PF_DELTA_FOLD_SRC reads one file)")
    ap.add_argument("--dry-run", dest="dry_run", action="store_true",
                    help="the guards, the geometry and the command list; no card, no write")
    args = ap.parse_args(argv)

    if not (1 <= args.rank <= RANK_MAX_ENCODE):
        raise SystemExit("--rank %d is outside 1..%d, and above %d the engine's own fold refuses it "
                         "(delta_fold.hpp:576-577)" % (args.rank, RANK_MAX_ENCODE, RANK_MAX_FOLD))
    seats = parse_seat_list(args.seat)
    if len(seats) > 1:
        return bundle_main(args, seats)
    layer, expert = seats[0]
    if not args.make_base and not (args.base_bank and args.base_idx):
        raise SystemExit("a delta has to add itself onto whole rows: give --make-base, or --base-bank and --base-idx")
    if args.make_base and int(args.rank) > 1:
        # `--make-base` cuts *this* seat's identity row, so the delta bank this run can cut carries one row -- and the
        # low-rank basis lives in that bank's meta row, which `encode-delta` bounds by count x the diff's row width
        # (bank_split.hpp:2475, bank128.hpp:1726-1731: "row 1000000000 reaches outside the source's payload range").
        # Refusing at the cut is what the RTX 5070 measured on the run's own activations
        # (logs/tmp/s8b9_gpu/summary_before_early_refusal.json): rank 1 crystallized (96 rows, 23.5% MSE removed,
        # 519 MiB, CRC clean), rank 4 and rank 8 fitted further (37.5% / 46.2%) and were then refused there, and
        # rank 8 also stepped outside the 768 MiB frame at 799 MiB.  Twenty-four seconds of fork and fit per seat,
        # for a bank that could not be written: say it before them, not after.
        raise SystemExit("--make-base cuts one identity row, so the delta bank of this run carries one seat row, and "
                         "rank %d asks that bank's meta for %d basis rows: only a fork of %d seats into one bank can "
                         "hold it (fork it with tools/l8_fork.py --seats and pass that bank with --base-bank / "
                         "--base-idx), name them together and this tool forks them itself (--seat "
                         "24:370,24:371,24:372,24:373 --rank 4), or ask for --rank 1 (bank_split.hpp:2475, "
                         "bank128.hpp:1726-1731)"
                         % (args.rank, args.rank, args.rank))

    if args.make_base:
        # Same reason as the bundle: `--make-base` runs the fork, and the fork cannot cut this layer at all.  A mother
        # this call cannot read answers `None` and walks on -- the refusal is for a fact, never for a failed probe.
        one = cut_rules_or_none(args.mother_gguf, seats)
        if one is not None and not one["ok"]:
            raise SystemExit("%d:%d cannot be crystallized at all: %s" % (layer, expert, one["why"]))

    guards = gpu_guards(args.device)
    mother = read_seat(args.mother_gguf, layer, expert)
    chans = int(mother["chans"])
    if chans != 2 * mother["ff"] * mother["n_model"] + mother["n_model"] * mother["ff"]:
        raise SystemExit("the wide channel count moved: %d" % chans)
    report = {"stage": STAGE, "ok": True, "seat": {"layer": layer, "expert": expert}, "guards": guards,
              "mother": {"shards": [os.path.basename(p) for p in mother["shards"]], "arch": mother["arch"],
                         "n_model": mother["n_model"], "ff": mother["ff"], "experts": mother["experts"],
                         "chans": chans, "read_calls": mother["read"].get("calls"),
                         "read_bytes": mother["read"].get("bytes"),
                         "weights": dict((k, {"type": v["type"], "shard": v["shard"], "bytes": v["bytes"],
                                              "shape": list(v["values"].shape), "offset": v["offset"]})
                                         for k, v in mother["blocks"].items())},
              "rank": args.rank, "rank_cap_fold": RANK_MAX_FOLD, "rows": args.rows, "seed": args.seed,
              "alpha_zero_only": bool(args.alpha_zero_only), "mother_ro": {}, "dequant_pinned": {},
              "distilled": None, "crystallized": None, "written": [], "commands": []}

    mother_leaves = set(os.path.abspath(p) for p in mother["shards"])

    def write_small(path, doc, what):
        """One small JSON of ours, and never onto a mother leaf: refuse the name before opening it."""
        refuse_mother_write(path, mother_leaves, what)
        return kc.dump_json(path, doc)

    before_mother = kc.snapshot_paths(mother["shards"])
    if args.dry_run:
        report["dry_run"] = True
        report["would"] = {"fit_rounds": args.fit_rounds, "grid_points": args.grid_points,
                           "refresh_rounds": args.refresh_rounds, "out_dir": args.out_dir,
                           "bank_split": args.bank_split, "diff_bytes_one_row": chans * 4,
                           "basis_bytes_per_rank_term": chans * 4,
                           "fold_tier_note": "rank %d costs %d MiB of basis (FNX_PF_DELTA_FOLD_MIB default 128 MiB "
                                             "halved caps the default fold at rank 3)"
                                             % (args.rank, (chans * 4 * args.rank) // 2 ** 20)}
        report["commands"] = [["python3", "out/Strata/tools/l8_fork.py", "--seats", "<seat table>",
                               "--mother-gguf", args.mother_gguf, "--out-dir", args.out_dir],
                              ["%s" % args.bank_split, "encode-delta", "<delta plan.json>"]]
        report["mother_ro"] = kc.verify_unchanged(before_mother, kc.snapshot_paths(mother["shards"]))
        report["would"]["mother_ro_problems"] = report["mother_ro"]
        print(json.dumps(report, ensure_ascii=False, sort_keys=True, default=str))
        return 0

    tmp = os.path.join(args.out_dir, "work")
    os.makedirs(tmp, exist_ok=True)
    os.makedirs(args.out_dir, exist_ok=True)
    # `${L8B2_DIFF}` names the diff *file*, not its directory: `bank_split encode-delta` stats the resolved knob
    # ("cannot stat the diff ... a delta is cut from"), exactly like the runner's `${ZB128_DIFF_RANK1}` leaf in
    # logs/tmp/gatec_step1/plans/delta/rank1.json.  It is exported below, once the leaf has a name.
    os.environ["L8B2_OUT"] = args.out_dir
    os.environ.setdefault("ZB128_HDD", args.out_dir)
    if args.hdd_knob == "${ZB128_HDD}":
        args.hdd_knob = ld.require_knob(args.hdd_knob, os.environ["ZB128_HDD"], "the plan's HDD tier (--hdd-knob)")

    for which in lf.TENSOR_WHICH:
        blk = mother["blocks"][which]
        report["dequant_pinned"][which] = oracle_check(args.oracle, blk["type"], blk["per_values"], blk["raw"], tmp)

    import numpy as np
    if args.device == "cuda":
        # the compass search asks for the same wide block thousands of times; expandable segments keeps the
        # reserved frame near what is live instead of near the largest fragmentation ever seen
        os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    import torch
    if args.device == "cuda":
        torch.cuda.init()
        torch.cuda.set_per_process_memory_fraction(MEM_FRACTION, 0)      # guard 3
        torch.cuda.reset_peak_memory_stats()
    pairs, tap_report = None, None
    if args.tap_pairs:
        pairs, tap_report = tap_pairs_input(args.tap_pairs, layer, expert, mother["n_model"], args.rows)
        log("pairs: %d of %d question pair(s) aligned on their shared task suffix, %d row(s) fitted, "
            "%d token(s) dropped"
            % (tap_report["aligned_pairs"], tap_report["pairs_asked"], tap_report["rows_used"],
               tap_report["tokens_dropped"]))
        for one in tap_report["skipped_pairs"]:
            log("pair %s: %s" % (one["item"], one["why"]))
    elif args.tap:
        pairs, tap_report = tap_input(args.tap, args.tap_target, layer, expert, mother["n_model"], args.rows)
        log("tap: %d rows over %d card file(s), %d token(s) dropped"
            % (tap_report["rows_used"], len(tap_report["pre_cards"]), tap_report["tokens_dropped"]))
    report["tap"] = tap_report

    sampler = VramSampler() if args.device == "cuda" else None
    if sampler:
        sampler.start()
    report["distilled"] = distill(torch, (layer, expert), mother["blocks"], chans, args.rows, args.rank,
                                  args.seed, args.alpha_zero_only, args.fit_rounds, args.grid_points,
                                  args.refresh_rounds, pairs)
    d = report["distilled"]
    if sampler:
        sampler.stop()
        d["card_used_before_mib"] = sampler.baseline_mib
        d["card_used_peak_mib"] = sampler.peak_mib
        d["card_used_delta_mib"] = (sampler.peak_mib - sampler.baseline_mib) \
            if (sampler.peak_mib and sampler.baseline_mib is not None) else None
        d["vram_samples"] = sampler.samples
        d["inside_frame_budget"] = (d["card_used_delta_mib"] < PEAK_BUDGET_MIB) \
            if d["card_used_delta_mib"] is not None else None
    for key in ("source", "rows", "before_mse", "after_mse", "oracle_mse", "removed_pct", "seconds",
                "peak_alloc_mib", "peak_reserved_mib", "card_used_delta_mib"):
        log("%s = %s" % (key, d.get(key)))

    wide = np.asarray(d["dw"], dtype=np.float32).reshape(-1)
    # 4.9M floats belong in the safetensors leaf, not in the JSON a person reads: `kc.dump_json` is strict, so a
    # tensor left in the report is also the reason the run died on its way out (TypeError: Tensor is not serializable).
    d["dw_rows"] = int(getattr(d["dw"], "shape", [0])[0])
    d["dw_absmax"] = float(np.abs(wide).max())
    d["dw_l2"] = float(np.linalg.norm(wide))
    d["dw_nonzero"] = int((wide != 0).sum())
    del d["dw"]
    model_id = "%s-l%d-e%d-r%d" % (args.asset_prefix, layer, expert, args.rank)
    diff_path = os.path.join(tmp, "%s-diff.safetensors" % model_id)
    diff_off, diff_bytes = write_safetensors(diff_path, "delta_wide", wide)
    os.environ["L8B2_DIFF"] = diff_path

    base = {"path_knob": "", "idx_knob": "", "payload_off": 0, "row_bytes": 0, "first_row": kc.row_of(layer, expert,
                                                                                                        mother["experts"]),
            "count": 1, "dtype": ""}
    if args.make_base:
        fork_dir = os.path.join(args.out_dir, "base")
        os.makedirs(fork_dir, exist_ok=True)
        seats_doc = write_small(os.path.join(tmp, "%s-seats.json" % model_id),
                                {"stage": "8b-1.heat", "top_k": 1,
                                 "seats": [{"layer": layer, "expert": expert}]}, "the seat table")
        # The fork spells its own staging leaf (`l8_fork.staging_path_for`, out/Strata/tools/l8_fork.py:394-396) and
        # then insists `${ZB128_L8_STAGING}` names exactly that file (`:883` -> `l7_distill.require_knob`).  An earlier
        # run pointed the knob at this tool's scratch directory instead and the identity cut refused: rc=1
        # "the staging file ... is logs/tmp/.../work/...-staging.gguf, and this run is working on .../base/...-id-
        # staging.gguf".  Ask the fork's own function, so the two cannot drift again; and assign, never setdefault --
        # an inherited `${ZB128_L8_OUT}` from another stage is not this run's bank directory.  The fork also refuses an
        # empty name to weave the mother stamp onto (l8_fork.py:629 -> l7_hints.weave_node:1406, "a seat needs a name
        # to sit on"), so --model-id-base rides along: a run name, never a model name, the same shape as the runner's
        # own `gatec-naturalized` / `gatec-organ` (logs/tmp/gatec_step1/run_gatec_step1.sh:386 / :414).
        os.environ["ZB128_L8_OUT"] = fork_dir
        os.environ["ZB128_L8_STAGING"] = lf.staging_path_for(fork_dir, "%s-id" % args.asset_prefix)
        hint_path = os.path.join(tmp, "%s-hint.json" % model_id)
        fork_meta = os.path.join(fork_dir, "%s-fork.json" % model_id)
        cmd = [sys.executable, os.path.join(TOOLS_DIR, "l8_fork.py"),
               "--seats", seats_doc, "--mother-gguf", args.mother_gguf, "--mother-hint", hint_path,
               "--out-dir", fork_dir, "--asset-prefix", "%s-id" % args.asset_prefix, "--alpha", "0",
               "--model-id-base", args.model_id_base,
               "--family", args.family, "--payload-class", "COLD_STREAM", "--out-knob", "${ZB128_L8_OUT}",
               "--staging-knob", "${ZB128_L8_STAGING}", "--nvme-knob", "${ZB128_L8_OUT}",
               "--hdd-knob", args.hdd_knob, "--bank-split", args.bank_split, "--meta-out", fork_meta]
        portrait = lh.model_portrait(mother["shards"])        # the shards this run resolved, never a re-glob
        write_small(hint_path, lh.hint_body(portrait, "mother"), "the mother's own portrait")
        report["commands"].append(cmd)
        out, rc = ld.run(cmd, timeout=900.0)
        if rc != 0:
            raise SystemExit("the identity base for the delta did not cut (rc=%d): %s" % (rc, out[-400:]))
        # The fork names its ledger after the woven model_id it just stamped, not after the asset prefix this tool
        # chose: for base `l8b2-base` the leaf came out `l8b2-id-l24-r12658.manifest` (`l8_fork.py:642` answers
        # `ledger_path` / `model_id` per set).  Guessing `<prefix>-id.manifest` read a file the fork never wrote.
        meta, why = kc.load_json(fork_meta)
        if meta is None:
            raise SystemExit("the fork's meta will not read: %s" % why)
        fork_sets = meta.get("sets") or []
        if not fork_sets:
            raise SystemExit("the fork answered no set, so the delta has no identity row to sit on")
        fork_ledger = str(fork_sets[0].get("ledger_path") or "")
        man, why = kc.load_json(fork_ledger)
        if man is None:
            raise SystemExit("the fork's ledger will not read: %s" % (why or fork_ledger))
        # A fork ledger lists two assets: the staging GGUF the cut read from (`idx_knob` empty, because a GGUF has no
        # `.idx`) and the `.bank128` it wrote.  Asset 0 is the staging file, so "assets[0]" is the base's *original*,
        # and a delta built on it resolves `idx_knob` to None.  Name the asset that actually carries an `.idx`.
        bank_asset = next((one for one in (man.get("assets") or [])
                           if str(one.get("idx_knob") or "") and str(one.get("path_knob") or "").endswith(".bank128")),
                           None)
        if bank_asset is None:
            raise SystemExit("the fork's ledger at %s names no .bank128 with an .idx, so the delta has no base bank"
                             % fork_ledger)
        base["path_knob"], base["idx_knob"] = str(bank_asset.get("path_knob")), str(bank_asset.get("idx_knob"))
        bank_p, _ = kc.expand_knob(base["path_knob"])
        idx_p, _ = kc.expand_knob(base["idx_knob"])
        ix, _ = kc.load_json(idx_p)
        rows = ix.get("rows") or []
        base["payload_off"] = int((ix.get("source") or {}).get("payload_off") or 0)
        base["first_row"], base["count"], base["row_bytes"], base["dtype"] = int(rows[0]["row_id"]), len(rows), \
            int(rows[0]["bytes"]), str(rows[0].get("dtype") or "")
        report["base"] = {"how": "l8_fork identity cut", "bank": bank_p, "idx": idx_p, "rows": len(rows),
                          "first_row": base["first_row"], "row_bytes": base["row_bytes"], "dtype": base["dtype"],
                          "model_id": str(fork_sets[0].get("model_id") or ""), "ledger": fork_ledger,
                          "identity_rows": meta.get("identity_rows"), "mother_reads": meta.get("mother_reads"),
                          "mother_unchanged": meta.get("mother_unchanged"),
                          "cut_crc_problems": (fork_sets[0].get("cut") or {}).get("crc_problems")}
    else:
        bank_p, _ = kc.expand_knob(args.base_bank) if args.base_bank.startswith("${") else (args.base_bank, "")
        idx_p, _ = kc.expand_knob(args.base_idx) if args.base_idx.startswith("${") else (args.base_idx, "")
        ix, why = kc.load_json(idx_p)
        if ix is None:
            raise SystemExit("%s: %s" % (idx_p, why))
        rows = ix.get("rows") or []
        base.update({"path_knob": args.base_bank, "idx_knob": args.base_idx, "count": len(rows),
                     "first_row": int(rows[0]["row_id"]), "row_bytes": int(rows[0]["bytes"]),
                     "payload_off": int((ix.get("source") or {}).get("payload_off") or 0),
                     "dtype": str(rows[0].get("dtype") or "")})
        report["base"] = {"how": "given", "bank": bank_p, "idx": idx_p, "rows": len(rows),
                          "first_row": base["first_row"], "row_bytes": base["row_bytes"], "dtype": base["dtype"]}
        base["path_knob"], base["idx_knob"] = args.base_bank, args.base_idx

    if int(args.rank) > int(base["count"]):
        raise SystemExit("rank %d cannot be cut into a delta bank of %d seat row(s): the basis is the bank's meta row "
                         "and encode-delta bounds it by count x the diff's row width (bank_split.hpp:2475 and "
                         "bank128.hpp:1726-1731, which is exactly the refusal 'row 1000000000 reaches outside the "
                         "source's payload range').  Ask for rank <= %d, or fork %d seats so the bank can carry a rank "
                         "%d basis" % (args.rank, base["count"], base["count"], args.rank, args.rank))

    ledger_path = os.path.join(args.out_dir, "%s.manifest" % model_id)
    plan = delta_plan(model_id, args.out_dir, args, base, args.diff_knob, diff_off, chans, args.rank,
                      base["dtype"] or "f32", ledger_path,
                      "8b-2 rank-%d delta for layer %d expert %d (%d activation rows, %d steps)"
                      % (args.rank, layer, expert, d["rows"], d["fits"]))
    plan_path = write_small(os.path.join(tmp, "%s-plan.json" % model_id), plan, "the delta plan")
    report["written"].append(plan_path)
    dry_cmd = [args.bank_split, "encode-delta", plan_path, "--dry-run"]
    run_cmd = [args.bank_split, "encode-delta", plan_path]
    report["commands"] += [dry_cmd, run_cmd]
    out, rc = ld.run(dry_cmd, timeout=600.0)
    if rc != 0:
        raise SystemExit("the delta plan is refused: %s" % out[-500:])
    # `l7_distill.run` answers (lines, rc), not one string (out/Strata/tools/l7_distill.py:1390-1397).
    report["crystallized"] = {"dry_run_lines": list(out)[-6:], "plan": plan_path}
    out, rc = ld.run(run_cmd, timeout=1800.0)
    report["crystallized"]["encode_rc"] = rc
    if rc != 0:
        raise SystemExit("bank_split encode-delta stopped: %s" % out[-500:])
    man, why = kc.load_json(ledger_path)
    if man is None:
        raise SystemExit("the delta ledger will not read back: %s" % why)
    asset = (man.get("assets") or [{}])[0]
    rbank, _ = kc.expand_knob(str(asset.get("path_knob")))
    ridx, _ = kc.expand_knob(str(asset.get("idx_knob")))
    back = read_delta_bank(ridx, rbank, args.rank, chans)
    err = np.asarray(back["restored"], dtype=np.float64) - np.asarray(wide, dtype=np.float64)
    denom = float(np.abs(np.asarray(wide, dtype=np.float64)).max()) or 1.0
    report["crystallized"].update({
        "bank": rbank, "idx": ridx, "ledger": ledger_path, "rows": back["rows"],
        "payload_row": back["row_id"], "meta_row": back["meta_row_id"], "crc_problems": back["crc_problems"],
        "coef": [float(v) for v in back["coef"]],
        "restoration_worst_abs": float(np.abs(err).max()), "restoration_worst_of_largest": float(np.abs(err).max() / denom),
        "restoration_rel_l2": float(np.linalg.norm(err) / (np.linalg.norm(np.asarray(wide, dtype=np.float64)) or 1.0))})

    # the naturalization line the fold reads (delta_fold.hpp:933 parse_src_line), and the reload a human runs once
    digest = ""
    for line in (report["crystallized"].get("dry_run_lines") or []):
        if "folds to" in line:
            digest = line.split()[-1]
    # A fold ledger names its banks by KNOB, never by an absolute path: the engine resolves `bank=` and `base=`
    # through bank128::resolve_ref (engine/src/split/src/bank128.hpp:1093-1108), which refuses anything that is not
    # `${NAME}` or `${NAME}/a/relative/path`.  So the line keeps the delta manifest's own `${L8B2_OUT}` and the
    # identity base's own `${ZB128_L8_OUT}` (both read off their ledgers at :935 and :934, unwoven), and the stage
    # that boots with this ledger exports them.  The 2026-12-28 desk run wrote the expanded absolute paths here:
    # the fold would have refused that ledger line by line (engine.cu:2067) whatever the reload answered.
    bank_ref, base_ref = str(asset.get("path_knob")), str(base["path_knob"])
    line = fold_ledger_line(layer, expert, back["row_id"], bank_ref, base_ref, digest)
    graduates = args.delta_ledger or os.path.join(args.out_dir, "graduates_delta.txt")
    with open(graduates, "w", encoding="utf-8") as f:
        f.write("# Step 8b-2 delta ledger (tools/l8b2_distill.py): one fold source line per seat.\n")
        f.write("# layer= / expert= / row= / tag= / bank= / base= / digest= is the grammar "
                "delta_fold.hpp:933 parse_src_line reads.\n")
        f.write(line)
    report["written"].append(graduates)
    report["fold_ledger"] = {"path": graduates, "bank_ref": bank_ref, "base_ref": base_ref,
                             "exported_knobs": ["L8B2_OUT", "ZB128_L8_OUT"]}
    # The human fires exactly one command, and the body is the engine's own: the key is `manifests`, a
    # ':' separated list, never a singular `manifest` (l8_contract.republish_command:578-591).
    report["republish"] = {"once_by_a_human": True,
                           "command": kc.republish_command(args.base_url, ledger_path),
                           "env": "FNX_L4_CATALOG_RELOAD_ALLOW_LIST=1"}

    report["mother_ro"] = kc.verify_unchanged(before_mother, kc.snapshot_paths(mother["shards"]))
    report["model_id"] = model_id
    if not args.keep_work:
        shutil.rmtree(tmp, ignore_errors=True)
        shutil.rmtree(os.path.join(args.out_dir, "base"), ignore_errors=True)
        for leaf in (os.path.basename(rbank), os.path.basename(ridx)):
            try:
                os.unlink(os.path.join(args.out_dir, leaf))
            except OSError:
                pass
        report["cleaned"] = True
    if args.json_out:
        write_small(args.json_out, report, "this run's report")
    print(json.dumps(report, ensure_ascii=False, sort_keys=True, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
