#!/usr/bin/env python3
"""l7_distill.py -- drive the verified bridge over a real pair, and hand the result to the tier (docs/step7_heterogeneous_distillation_and_naturalization_design.md 6, 7, 11.2).

    python3 tools/l7_distill.py --hint-mother M.json --hint-donor D.json --donor-gguf D-00001-of-00002.gguf \
            --state-dir DIR --layer 8 --experts 0-3 --out-dir DIR --bank-split bank_split \
            --meta-out distill.json [--dry-run]

What it does, in the order the contract says it:

  1. resolves the bridge `l7_synth.py` verified for this pair (a cached file, re-linted on the way
     out), and refuses to invent maths of its own;
  2. reads the donor's expert rows for the target layer through the bridge's own `expert_rows` hook,
     handing it a real reader -- header-only metadata, `pread` per row, `POSIX_FADV_DONTNEED` after
     every read, so a distillation never parks the platter's pages in RAM (design 7.4);
  3. folds them into the mother's shapes with `fold_expert`, measures them with the bridge's own
     `teacher_targets` (cosine, finiteness, magnitude sanity), and refuses a row that did not come
     out looking like weights before a single byte is written;
  4. re-encodes with the type the crystallizer itself answers for an f32 source
     (`scaffold.target_type_for("F32")`, the mirror of `l6_idle.hpp:206`) and writes the result as a
     staging GGUF whose tensor names and axis order are the mother's own;
  5. hands that file to `bank_split` -- the tier's own writer, not a python paraphrase -- with a plan
     whose `model_id` carries the node's seat and the mother's fingerprint (`<base>-<node 16 hex>@mf<mother 16 hex>`,
     design 12 point 4 and 15.8 point 1), so
     the banks, their `.idx` files and the ledger all carry the mother's signature and seal;
  6. verifies the cut with `bank_split verify` / `anchors` and grades the woven id with `l7_adopt`,
     then (only) merges the ledger into a catalog list under `.lock`.

Everything it writes is under the directories it was handed, and a refusal writes nothing at all.
Nothing here names a model, an architecture or a vendor: the shapes come from the two hint JSONs, and
the byte formats from the ggml struct layouts (`engine/third_party/strata-ggml/ggml/src/ggml-common.h`)
and their reference decoders (`.../ggml-quants.c:961` Q2_K, `:1529` Q4_K, `:1731` Q5_K, `:1939` Q6_K).
"""
import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import l7_artifact as artifact
import l7_hints as hints  # noqa: E402
import l7_scaffold as scaffold  # noqa: E402

try:
    import numpy as np
except ImportError:  # pragma: no cover
    np = None

STAGING_MAGIC = b"GGUF"
STAGING_VERSION = 3
STAGING_ALIGN = 32
#: A fold whose cosine with the bridge's own targets fell under this is not a bridge, it is noise.
DEFAULT_COS_FLOOR = 0.50
#: Weights are small numbers. A decode that read an int8 block as floats lands far outside this, so
#: one cheap range check catches a wrong byte order that finiteness alone would have waved through.
SANITY_ABS_MAX = 64.0
SANITY_STD_MAX = 16.0
DEFAULT_MAX_READ_BYTES = 4 * 1024 ** 3
DEFAULT_TIMEOUT_S = 900.0
LEDGER_SUFFIX = ".manifest"
#: The knob name this run exports its staging GGUF under, so the ledger can name its own source the way
#: the tier names every asset: `${NAME}` plus nothing else (bank128.hpp:1093-1108 resolves a knob with
#: getenv, and an absent env entry is a refusal, not a default).
DEFAULT_STAGING_KNOB = "${ZB128_L7_STAGING}"

# ---------------------------------------------------------------- the byte contract (ggml struct sizes)
# (values per block, bytes per block), read off the struct definitions and their static_asserts in
# engine/third_party/strata-ggml/ggml/src/ggml-common.h:184-370 -- Q4_1 is two halves plus 16 nibble
# bytes (20), Q5_0 is a half plus 4 qh bytes plus 16 nibble bytes (22), Q5_1 adds a second half (24),
# Q1_0 is a half plus 16 bit bytes (18), Q2_0 is a half plus 16 two-bit bytes (18) and Q3_K is 32 hmask
# + 64 qs + 12 packed scale bytes + a half (110).  `row_bytes()` below is `ggml_row_size()`:
# ceil(values / block) * bytes.

_TYPES = {
    "F32": (1, 4), "F16": (1, 2), "BF16": (1, 2), "I8": (1, 1), "I16": (1, 2), "I32": (1, 4),
    "I64": (1, 8), "F64": (1, 8),
    "Q1_0": (128, 18), "Q2_0": (64, 18), "Q4_0": (32, 18), "Q4_1": (32, 20), "Q5_0": (32, 22),
    "Q5_1": (32, 24), "Q8_0": (32, 34), "Q8_1": (32, 36),
    "Q2_K": (256, 84), "Q3_K": (256, 110), "Q4_K": (256, 144), "Q5_K": (256, 176), "Q6_K": (256, 210),
    "Q8_K": (256, 292),
    "IQ2_XXS": (256, 66), "IQ2_XS": (256, 74), "IQ3_XXS": (256, 98), "IQ1_S": (256, 50),
    "IQ4_NL": (32, 18), "IQ3_S": (256, 110), "IQ2_S": (256, 82), "IQ4_XS": (256, 136),
    "IQ1_M": (256, 56),
    "TQ1_0": (256, 54), "TQ2_0": (256, 66), "MXFP4": (32, 17), "NVFP4": (64, 36),
}

#: `logs/tmp/s7b_deq_pin types` prints the same numbers out of the ggml the engine links
#: (`ggml_blck_size` / `ggml_type_size`), and tools/test_l7_distill.py compares this table against it
#: whenever that desk binary is built.  tools/l7_hints.py:76-89 carries a copy of the same table with
#: nine rows that disagree (Q4_0 / Q4_1 / Q5_0 / Q5_1 / IQ2_XS / IQ1_M / Q1_0 / Q2_0) -- measured bpw
#: never caught them because no GGUF read so far uses one, and it is written down as a Step 7c to-do
#: rather than quietly inherited here.

#: The types this release can turn into numbers.  The mother contributes shapes and not bytes, so the
#: list is the plain types plus every K-quant and sub-4-bit type the two specimens on this box store
#: their experts in.  An IQ type is deliberately *not* in it: `l6_idle.hpp:206` passes a graded IQ row
#: through unchanged rather than guess a byte layout, and this tool refuses the same way -- a wrong
#: layout is worse than no layout, because it lands a bank whose payload means something to nobody.
DECODABLE = ("BF16", "F16", "F32", "I16", "I32", "I64", "I8", "F64",
             "Q2_K", "Q3_K", "Q4_0", "Q4_1", "Q4_K", "Q5_0", "Q5_1", "Q5_K", "Q6_K", "Q8_0")
READABLE = list(DECODABLE)

#: ggml type id by name, read out of the table tools/l7_hints.py:76-89 keeps (that table is pinned
#: against ggml.h:389-432 by tools/test_l7_hints.py, so an id written into a staging header here is the
#: id the engine's own reader would name).
TYPE_ID_BY_NAME = dict((tup[0], tid) for tid, tup in hints.TYPES.items())

def row_bytes(type_name, values):
    """`ggml_row_size()` for one run of `values` elements."""
    key = str(type_name or "").strip().upper()
    if key not in _TYPES:
        raise ValueError("%s is not a ggml type this reader knows" % (type_name or "(none)"))
    bs, tb = _TYPES[key]
    if values <= 0:
        return 0
    return ((int(values) + bs - 1) // bs) * tb


def payload_start(parsed):
    """Where a GGUF's tensor bytes really begin.

    `l7_hints.parse_shard` answers `data_start` as the first byte after the tensor-info array, and GGUF
    then pads to `general.alignment` (32 unless the file says otherwise) before the data section.  Reading
    a row at the unaligned number shifts every row by up to 31 bytes, and a shifted Q4_K block still looks
    like weights -- it just means something else, which is why this is a named rule and not an addition.
    Measured on the two GGUFs this box carries: `file_bytes - align_up(data_start, 32)` equals the last
    tensor's end exactly for both (off by 12 and 29 bytes if the padding is skipped), and the mother's
    aligned number 11024384 is the `payload_off` plans/plan_mother.json already cut with."""
    raw = int((parsed or {}).get("data_start") or 0)
    align = int(((parsed or {}).get("kvs") or {}).get("general.alignment") or STAGING_ALIGN)
    if align <= 0:
        align = STAGING_ALIGN
    return raw + (-raw) % align



def _half_bytes_to_float(arr_u16):
    """IEEE half -> float32 through the platform's own half dtype.

    ggml stores every block scale as a little-endian half (`ggml_half` in ggml-common.h), and numpy
    has carried float16 since 1.x, so a view is both the shortest and the exact answer -- denormals
    included.  The C++ side rebias by hand (`delta_apply.hpp:156-168`) only because it has no half."""
    a = np.ascontiguousarray(np.asarray(arr_u16, dtype=np.uint16))
    return a.view(np.float16).astype(np.float32)



def _decode_simple(name, buf, n):
    """The types whose blocks hold one row of 32 values (or one value each).

    The order inside a 32-value block is the order ggml's own dequantize writes: `q4_0` / `q4_1` /
    `q5_0` / `q5_1` answer the *low* nibble at value j and the *high* nibble at value j+16
    (ggml-quants.c:459-476, :479-497, :500-523, :526-550) -- not interleaved, which is the shape a
    reader who remembers a vector epilogue that pairs two values side by side gets wrong and never
    notices, because a permuted
    row still looks like weights."""
    if name == "F32":
        return np.frombuffer(buf, dtype="<f4", count=n).astype(np.float32)
    if name == "F16":
        return np.frombuffer(buf, dtype="<f2", count=n).astype(np.float32)
    if name == "BF16":
        bits = np.frombuffer(buf, dtype="<u2", count=n).astype(np.uint32) << 16
        return bits.view(np.float32).astype(np.float32)
    if name == "I8":
        return np.frombuffer(buf, dtype=np.int8, count=n).astype(np.float32)
    if name == "I16":
        return np.frombuffer(buf, dtype="<i2", count=n).astype(np.float32)
    if name == "I32":
        return np.frombuffer(buf, dtype="<i4", count=n).astype(np.float32)
    if name == "I64":
        return np.frombuffer(buf, dtype="<i8", count=n).astype(np.float32)
    if name == "F64":
        return np.frombuffer(buf, dtype="<f8", count=n).astype(np.float32)
    if name == "Q8_0":
        nb = n // 32
        raw = np.frombuffer(buf, dtype=np.uint8, count=nb * 34).reshape(nb, 34)
        d = _half_bytes_to_float(raw[:, 0:2].copy().view("<u2").reshape(nb))
        q = raw[:, 2:].astype(np.int8).astype(np.float32)
        return (q * d[:, None]).reshape(-1)
    if name == "Q4_0":
        nb = n // 32
        raw = np.frombuffer(buf, dtype=np.uint8, count=nb * 18).reshape(nb, 18)
        d = _half_bytes_to_float(raw[:, 0:2].copy().view("<u2").reshape(nb))
        qs = raw[:, 2:18]
        out = np.empty((nb, 32), dtype=np.float32)
        out[:, 0:16] = (qs & 0x0F).astype(np.float32) - 8.0
        out[:, 16:32] = (qs >> 4).astype(np.float32) - 8.0
        return (out * d[:, None]).reshape(-1)
    if name == "Q4_1":
        nb = n // 32
        raw = np.frombuffer(buf, dtype=np.uint8, count=nb * 20).reshape(nb, 20)
        d = _half_bytes_to_float(raw[:, 0:2].copy().view("<u2").reshape(nb))
        m = _half_bytes_to_float(raw[:, 2:4].copy().view("<u2").reshape(nb))
        qs = raw[:, 4:]
        out = np.empty((nb, 32), dtype=np.float32)
        out[:, 0:16] = (qs & 0x0F).astype(np.float32)
        out[:, 16:32] = (qs >> 4).astype(np.float32)
        return (out * d[:, None] + m[:, None]).reshape(-1)
    if name in ("Q5_0", "Q5_1"):
        # ggml-common.h:234-248: block_q5_0 is { d; qh[4]; qs[16] } and block_q5_1 is { d, m; qh[4];
        # qs[16] }.  The fifth bit of value j sits in bit j of qh for the low nibble and in bit j+16
        # for the high nibble -- that is what `(qh >> j) << 4` and `(qh >> (j + 12)) & 0x10` say
        # (ggml-quants.c:514-517 / :541-544).  qh is a little-endian 32-bit word, so bit b lives in
        # byte b // 8 at bit b % 8.
        step = 22 if name == "Q5_0" else 24
        nb = n // 32
        raw = np.frombuffer(buf, dtype=np.uint8, count=nb * step).reshape(nb, step)
        d = _half_bytes_to_float(raw[:, 0:2].copy().view("<u2").reshape(nb))
        qh_at, qs_at = (2, 6)
        m = None
        if name == "Q5_1":
            m = _half_bytes_to_float(raw[:, 2:4].copy().view("<u2").reshape(nb))
            qh_at, qs_at = (4, 8)
        qh = raw[:, qh_at:qh_at + 4].astype(np.uint32)
        qs = raw[:, qs_at:qs_at + 16]
        lane = np.arange(16)
        low_bits = lane.astype(np.uint32)
        high_bits = (lane + 16).astype(np.uint32)

        def fifth(bits):
            word = qh[:, (bits // np.uint32(8)).astype(int)] >> (bits % np.uint32(8))
            return ((word & np.uint32(1)).astype(np.uint8) * np.uint8(0x10))

        low = (qs & 0x0F) | fifth(low_bits)
        high = (qs >> 4) | fifth(high_bits)
        out = np.empty((nb, 32), dtype=np.float32)
        if name == "Q5_0":
            out[:, 0:16] = low.astype(np.float32) - 16.0
            out[:, 16:32] = high.astype(np.float32) - 16.0
            return (out * d[:, None]).reshape(-1)
        out[:, 0:16] = low.astype(np.float32)
        out[:, 16:32] = high.astype(np.float32)
        return (out * d[:, None] + m[:, None]).reshape(-1)
    raise ValueError("%s has no decoder here" % name)



# index tables for the k-quants: value index -> (byte, nibble/bit shift), all of length 256
def _q2k_tables():
    byte = np.zeros(256, dtype=np.int64)
    shift = np.zeros(256, dtype=np.int64)
    sub = np.zeros(256, dtype=np.int64)
    v = 0
    for n in (0, 128):
        qoff = 32 if n else 0
        for j in range(4):
            for half in (0, 1):
                sc_index = 2 * j + half + (8 if n else 0)
                for l in range(16):
                    byte[v] = qoff + (16 * half) + l
                    shift[v] = 2 * j
                    sub[v] = sc_index
                    v += 1
    return byte, shift, sub


_Q2K_BYTE, _Q2K_SHIFT, _Q2K_SUB = _q2k_tables()


def _q3k_tables():
    """`dequantize_row_q3_K` (ggml-quants.c:1305-1351) walked once, turned into index tables.

    Two 128-value halves; inside a half, four `j` rounds of shift 0/2/4/6, each answering two groups
    of 16 values out of `q[l]` and `q[l+16]` while one bit `m` walks 1..128 across the whole 256-value
    super-block and is never reset between halves (ggml-quants.c:1327 declares it outside both loops).
    So the group of 16 that starts at value v reads hmask byte `l` (v % 32 < 16) or `l+16`, at bit
    `4*(n/128) + j`, and its scale is the `(v // 16)`-th of the sixteen."""
    qbyte = np.zeros(256, dtype=np.int64)
    hbyte = np.zeros(256, dtype=np.int64)
    hbit = np.zeros(256, dtype=np.int64)
    shift = np.zeros(256, dtype=np.int64)
    sub = np.zeros(256, dtype=np.int64)
    v = 0
    for n in (0, 128):
        for j in range(4):
            for half in (0, 1):
                for l in range(16):
                    qbyte[v] = (32 * (n // 128)) + l + (16 if half else 0)
                    hbyte[v] = l + (16 if half else 0)
                    hbit[v] = 4 * (n // 128) + j
                    shift[v] = 2 * j
                    sub[v] = 8 * (n // 128) + 2 * j + half
                    v += 1
    return qbyte, hbyte, hbit, shift, sub


_Q3K_QBYTE, _Q3K_HBYTE, _Q3K_HBIT, _Q3K_SHIFT, _Q3K_SUB = _q3k_tables()


def _q3k_scales(packed):
    """Twelve packed 6-bit bytes -> the sixteen signed scales ggml reads.

    Transcribed line for line from ggml-quants.c:1318-1326: three uint32 words come out of the twelve
    bytes, the third is kept as `tmp`, kmask1/kmask2 spread its leftover bits across the four words,
    and the four words then read back as sixteen int8 scales."""
    b = np.asarray(packed, dtype=np.uint8)
    if b.ndim != 2 or b.shape[1] != 12:
        raise ValueError("a Q3_K scale block is twelve bytes, not %s" % (None if b.ndim != 2 else b.shape[1]))

    def word(i):
        return (b[:, 4 * i].astype(np.uint32) | (b[:, 4 * i + 1].astype(np.uint32) << np.uint32(8)) |
                (b[:, 4 * i + 2].astype(np.uint32) << np.uint32(16)) |
                (b[:, 4 * i + 3].astype(np.uint32) << np.uint32(24)))

    a0, a1, a2 = word(0), word(1), word(2)
    mask1 = np.uint32(0x03030303)
    mask2 = np.uint32(0x0F0F0F0F)
    n0 = (a0 & mask2) | (((a2 >> np.uint32(0)) & mask1) << np.uint32(4))
    n1 = (a1 & mask2) | (((a2 >> np.uint32(2)) & mask1) << np.uint32(4))
    n2 = ((a0 >> np.uint32(4)) & mask2) | (((a2 >> np.uint32(4)) & mask1) << np.uint32(4))
    n3 = ((a1 >> np.uint32(4)) & mask2) | (((a2 >> np.uint32(6)) & mask1) << np.uint32(4))
    out = np.zeros((b.shape[0], 16), dtype=np.uint8)
    for col, w in enumerate((n0, n1, n2, n3)):
        for k in range(4):
            out[:, 4 * col + k] = ((w >> np.uint32(8 * k)) & np.uint32(0xFF)).astype(np.uint8)
    return out.astype(np.int8)



def _q4k_tables():
    byte = np.zeros(256, dtype=np.int64)
    nib = np.zeros(256, dtype=np.int64)
    sub = np.zeros(256, dtype=np.int64)
    v = 0
    for k in range(4):                      # four chunks of 64 values
        for which in (0, 1):                # low nibbles, then high nibbles
            for l in range(32):
                byte[v] = k * 32 + l
                nib[v] = which
                sub[v] = 2 * k + which
                v += 1
    return byte, nib, sub


_Q4K_BYTE, _Q4K_NIB, _Q4K_SUB = _q4k_tables()


def _q5k_tables():
    byte = np.zeros(256, dtype=np.int64)
    qhbyte = np.zeros(256, dtype=np.int64)
    qhbit = np.zeros(256, dtype=np.int64)
    sub = np.zeros(256, dtype=np.int64)
    nib = np.zeros(256, dtype=np.int64)
    v = 0
    for k in range(4):
        for which in (0, 1):
            for l in range(32):
                byte[v] = k * 32 + l
                qhbyte[v] = l
                qhbit[v] = 2 * k + which
                sub[v] = 2 * k + which
                nib[v] = which
                v += 1
    return byte, nib, qhbyte, qhbit, sub


_Q5K_BYTE, _Q5K_NIB, _Q5K_QHB, _Q5K_QHBIT, _Q5K_SUB = _q5k_tables()


def _q6k_tables():
    """`dequantize_row_q6_K` (ggml-quants.c:1939-1970) walked once, turned into index tables.

    Two 128-value halves, and inside a half one `l` answers four lanes at once: the low nibble of
    `ql[l]` scaled by `sc[is+0]`, the low nibble of `ql[l+32]` by `sc[is+2]`, the *high* nibble of
    `ql[l]` by `sc[is+4]` and the high nibble of `ql[l+32]` by `sc[is+6]`, with `is = l / 16`.  The
    two bits on top of every nibble come from `qh[l]` at shift 0, 2, 4, 6 -- so the ql shift and the
    qh shift are different numbers, and one table for both is the bug this file had before it met a
    real Q6_K tensor."""
    byte = np.zeros(256, dtype=np.int64)
    qh = np.zeros(256, dtype=np.int64)
    qhshift = np.zeros(256, dtype=np.int64)
    qlshift = np.zeros(256, dtype=np.int64)
    scl = np.zeros(256, dtype=np.int64)
    for chunk in (0, 1):
        base_ql = 64 * chunk
        base_qh = 32 * chunk
        base_sc = 8 * chunk
        order = [(0, 0, 0), (32, 2, 2), (64, 4, 4), (96, 6, 6)]   # out slot, qh shift, scale offset
        for l in range(32):
            for lane, (slot, hsh, soff) in enumerate(order):
                idx = chunk * 128 + slot + l
                byte[idx] = base_ql + l + (32 if lane in (1, 3) else 0)
                qh[idx] = base_qh + l
                qhshift[idx] = hsh
                qlshift[idx] = 0 if lane in (0, 1) else 4
                scl[idx] = base_sc + (l // 16) + soff
    return byte, qh, qhshift, qlshift, scl


_Q6K_BYTE, _Q6K_QH, _Q6K_QHSHIFT, _Q6K_QLSHIFT, _Q6K_SCL = _q6k_tables()


def _decode_kq(name, buf, n):
    """The 256-value K-quants, block layout from ggml-common.h:296-370 and value order from the
    matching `dequantize_row_q*` in ggml-quants.c.  Where a struct puts its two half-word scales is
    part of the format (Q2_K keeps them at the tail, after the 16 scale bytes and the 64 qs bytes), so
    the offsets below are written next to the numbers they came from."""
    nb = n // 256
    if name == "Q2_K":
        # ggml-common.h:312-320: scales[16] at 0, qs[64] at 16, { d, dmin } at 80.
        raw = np.frombuffer(buf, dtype=np.uint8, count=nb * 84).reshape(nb, 84)
        d = _half_bytes_to_float(raw[:, 80:82].copy().view("<u2").reshape(nb))
        dmin = _half_bytes_to_float(raw[:, 82:84].copy().view("<u2").reshape(nb))
        qs = raw[:, 16:80]
        sc = raw[:, 0:16]
        vals = ((qs[:, _Q2K_BYTE] >> _Q2K_SHIFT[None, :]) & 0x03).astype(np.float32)
        scale = (sc[:, _Q2K_SUB] & 0x0F).astype(np.float32)
        mins = (sc[:, _Q2K_SUB] >> 4).astype(np.float32)
        return (vals * (d[:, None] * scale) - (dmin[:, None] * mins)).reshape(-1)
    if name == "Q3_K":
        # ggml-common.h:316-320: hmask[32] at 0, qs[64] at 32, twelve packed scales at 96, d at 108.
        # A value is `d * (scale - 32) * (q2 - (hmask bit set ? 0 : 4))`: the high bit of the three
        # lives in the hmask plane, not beside the two-bit code (ggml-quants.c:1337-1344).
        raw = np.frombuffer(buf, dtype=np.uint8, count=nb * 110).reshape(nb, 110)
        d_all = _half_bytes_to_float(raw[:, 108:110].copy().view("<u2").reshape(nb))
        hm = raw[:, 0:32]
        qs = raw[:, 32:96]
        sc = _q3k_scales(raw[:, 96:108]).astype(np.float64) - 32.0
        q2 = (qs[:, _Q3K_QBYTE] >> _Q3K_SHIFT[None, :]) & 0x03
        bit = (hm[:, _Q3K_HBYTE] >> _Q3K_HBIT[None, :]) & 0x01
        vals = (q2 - np.where(bit == 1, 0, 4)).astype(np.float32)
        return (vals * (d_all[:, None] * sc[:, _Q3K_SUB])).reshape(-1)
    if name in ("Q4_K", "Q5_K"):
        # ggml-common.h:333-355: { d, dmin } at 0, twelve 6-bit scale bytes at 4, then qh[32] for Q5_K
        # and qs at 48 / qs at 16 for Q4_K.  The 6-bit scale-and-min pair per group of 32 comes out of
        # `get_scale_min_k4` (ggml-quants.c:880-887), and value order is low nibbles for the first 32
        # values of a chunk and high nibbles for the second 32 (ggml-quants.c:1544-1547 / :1749-1752).
        stride = 144 if name == "Q4_K" else 176
        raw = np.frombuffer(buf, dtype=np.uint8, count=nb * stride).reshape(nb, stride)
        d = _half_bytes_to_float(raw[:, 0:2].copy().view("<u2").reshape(nb))
        dmin = _half_bytes_to_float(raw[:, 2:4].copy().view("<u2").reshape(nb))
        scales = raw[:, 4:16]
        # Eight (scale, min) pairs out of twelve bytes: `dequantize_row_q4_K` walks `is` over
        # 0,2,4,6 and asks for is+0 and is+1, so j never leaves 0..7 -- which is exactly what
        # `get_scale_min_k4` (ggml-quants.c:880-887) is written against (q[j+4] must stay inside the
        # twelve bytes).  A loop to 16 reads past the block and prints plausible noise.
        sc = np.empty((nb, 8), dtype=np.float32)
        mn = np.empty((nb, 8), dtype=np.float32)
        for j in range(4):
            sc[:, j] = scales[:, j] & 63
            mn[:, j] = scales[:, j + 4] & 63
        for j in range(4, 8):
            sc[:, j] = ((scales[:, j + 4] & 0x0F) | ((scales[:, j - 4] >> 6) << 4)).astype(np.float32)
            mn[:, j] = ((scales[:, j + 4] >> 4) | ((scales[:, j] >> 6) << 4)).astype(np.float32)
        if name == "Q4_K":
            qs = raw[:, 16:144]
            vals = (qs[:, _Q4K_BYTE] >> (4 * _Q4K_NIB[None, :])) & 0x0F
        else:
            qs = raw[:, 48:176]
            qh = raw[:, 16:48]
            low = (qs[:, _Q5K_BYTE] >> (4 * _Q5K_NIB[None, :])) & 0x0F
            extra = ((qh[:, _Q5K_QHB] >> _Q5K_QHBIT[None, :]) & 0x01).astype(np.uint8) * 16
            vals = low + extra
        vals = vals.astype(np.float32)
        return (vals * (d[:, None] * sc[:, _Q4K_SUB if name == "Q4_K" else _Q5K_SUB]) -
                (dmin[:, None] * mn[:, _Q4K_SUB if name == "Q4_K" else _Q5K_SUB])).reshape(-1)
    if name == "Q6_K":
        # ggml-common.h:361-367: ql[128] at 0, qh[64] at 128, sixteen int8 scales at 192, d at 208.
        raw = np.frombuffer(buf, dtype=np.uint8, count=nb * 210).reshape(nb, 210)
        d = _half_bytes_to_float(raw[:, 208:210].copy().view("<u2").reshape(nb))
        ql = raw[:, 0:128]
        qh = raw[:, 128:192]
        sc = raw[:, 192:208].astype(np.int8).astype(np.float32)
        low = (ql[:, _Q6K_BYTE] >> _Q6K_QLSHIFT[None, :]) & 0x0F
        high = ((qh[:, _Q6K_QH] >> _Q6K_QHSHIFT[None, :]) & 0x03).astype(np.uint8) << 4
        vals = (low + high).astype(np.float32) - 32.0
        return (vals * (d[:, None] * sc[:, _Q6K_SCL])).reshape(-1)
    raise ValueError("%s is not a k-quant this reader knows" % name)


def decode(type_name, buf, n_values):
    """One contiguous run of `n_values` elements -> float32, exactly as ggml's own dequantize answers it."""
    name = str(type_name or "").strip().upper()
    if name not in DECODABLE:
        raise IOError("%s cannot be read here.  This release decodes %s; an IQ type is refused for the reason "
                      "l6_idle.hpp:206 gives -- this host has readers for the graded schemes but only q8_0 for "
                      "an encoder, and guessing a byte layout is how a bank of meaningless bytes gets sealed"
                      % (type_name or "(none)", ", ".join(DECODABLE)))
    if n_values <= 0:
        return np.zeros(0, dtype=np.float32)
    bs, _tb = _TYPES[name]
    need = row_bytes(name, n_values)
    if len(buf) < need:
        raise IOError("%s: %d byte(s) for %d value(s) is short of the %d the block table needs"
                      % (name, len(buf), n_values, need))
    if bs == 1:
        return _decode_simple(name, buf, n_values)
    whole = (n_values // bs) * bs
    if whole != n_values:
        raise IOError("%s blocks %d values and %d is not a whole number of blocks" % (name, bs, n_values))
    if name in ("Q8_0", "Q4_0", "Q4_1", "Q5_0", "Q5_1"):
        return _decode_simple(name, buf, n_values)
    return _decode_kq(name, buf, n_values)


def quantize(rows, type_name, values_per_row):
    """A (count, values_per_row) matrix -> ggml block bytes, one ggml row at a time.

    `values_per_row` is the tensor's `ne0`: ggml blocks run along the fastest axis, and `quantize_row_q8_0_ref`
    (ggml-quants.c, mirrored by `conv::quantize_q8_0` in `tensor_convert.hpp:231`) takes `d = amax / 127`,
    stores that half, and rounds `x / d` -- so a zero row stores `d = 0` and every quant zero, which is what
    this does too rather than inventing a scale of one."""
    name = str(type_name or "").strip().upper()
    arr = np.asarray(rows, dtype=np.float32).reshape(-1, int(values_per_row))
    if name == "F32":
        return arr.astype("<f4").tobytes(), int(arr.size)
    if name != "Q8_0":
        raise ValueError("%s has no encoder here; the harness dictionary answers %s for an f32 source"
                         % (type_name or "(none)", scaffold.target_type_for("F32")))
    # A row shorter than a block still costs a whole block (`ggml_row_size` rounds up), and the unused
    # quant entries stay zero -- which is what ggml's own tail does.  The count the caller gets back is the
    # number of values it handed over, not the padded shape, or every row table check downstream lies.
    logical = int(arr.size)
    pad = (-arr.shape[1]) % 32
    if pad:
        arr = np.concatenate([arr, np.zeros((arr.shape[0], pad), dtype=np.float32)], axis=1)
    blocks = np.ascontiguousarray(arr).reshape(-1, 32)
    amax = np.max(np.abs(blocks), axis=1)
    scale = (amax / 127.0).astype(np.float32)
    inv = np.zeros(scale.shape, dtype=np.float32)
    np.divide(np.float32(1.0), scale, out=inv, where=scale > np.float32(0.0))
    q = np.clip(np.rint(blocks * inv[:, None]), -127, 127).astype(np.int8)
    out = np.empty((blocks.shape[0], 34), dtype=np.uint8)
    out[:, 2:] = q.view(np.uint8)
    out[:, 0:2] = np.ascontiguousarray(scale.astype(np.float16)).view(np.uint8).reshape(-1, 2)
    return out.tobytes(), logical



def float32_to_f16_bytes(values):
    """float32 -> the two little-endian bytes of an IEEE half (numpy's own round-to-nearest-even,
    which is the same rule `GGML_FP32_TO_F16` applies)."""
    half = np.asarray(values, dtype=np.float32).reshape(-1).astype(np.float16)
    return np.ascontiguousarray(half).view(np.uint8).tobytes()



# ---------------------------------------------------------------- the donor reader

class DonorFile(object):
    """A GGUF shard read the way the tier asks of it: metadata once, rows by pread, cache dropped."""

    def __init__(self, path, max_read_bytes=DEFAULT_MAX_READ_BYTES):
        self.path = os.path.abspath(path)
        if not os.path.isfile(self.path):
            raise IOError("no donor GGUF at %s" % self.path)
        self.parsed = hints.parse_shard(self.path)
        self.payload_start = payload_start(self.parsed)
        self.byname = dict((t["name"], t) for t in self.parsed["tensors"])
        self.type_names = dict((tid, tup[0]) for tid, tup in hints.TYPES.items())
        self.fh = open(self.path, "rb")
        self.max_read_bytes = int(max_read_bytes)
        self.read_bytes = 0
        self.read_calls = 0
        self.dropped_calls = 0
        self.dropped_bytes = 0
        self.inode = None
        self.source_size = self.parsed["file_bytes"]
        self.source_mtime = self.parsed["mtime"]
        st = os.fstat(self.fh.fileno())
        self.inode = st.st_ino

    def close(self):
        try:
            self.fh.close()
        except Exception:
            pass

    def tensor(self, name):
        t = self.byname.get(name)
        if t is None:
            raise IOError("%s has no tensor named %r" % (os.path.basename(self.path), name))
        return t

    def type_of(self, name):
        return self.type_names.get(int(self.tensor(name)["type_id"]), "")

    def read_at(self, off, nbytes):
        if self.read_bytes + nbytes > self.max_read_bytes:
            raise IOError("this run's read budget of %d byte(s) is spent (asked for %d more)"
                          % (self.max_read_bytes, nbytes))
        self.fh.seek(int(off))
        buf = self.fh.read(int(nbytes))
        if len(buf) != int(nbytes):
            raise IOError("short read of %d byte(s) at %d in %s" % (nbytes, off, os.path.basename(self.path)))
        self.read_bytes += len(buf)
        self.read_calls += 1
        try:
            self.fh.flush()
            os.posix_fadvise(self.fh.fileno(), int(off), len(buf), os.POSIX_FADV_DONTNEED)
            self.dropped_calls += 1
            self.dropped_bytes += len(buf)
        except (AttributeError, OSError):
            pass
        return buf

    def inode_now(self):
        st = os.stat(self.path)
        return st.st_ino


def open_donor(path, max_read_bytes=DEFAULT_MAX_READ_BYTES):
    """The donor is a file before it is a framing: the magic decides, and nothing else is asked.

    A GGUF shard opens the way it always did.  A tensor-index artifact opens through
    tools/l7_artifact.py, which walks it in runs of at most one 128 MiB bank and drops each run out of
    the page cache -- the same drain Step 6a and 6c keep, because one tensor is wider than one bank on
    a real artifact (docs/step7...design.md 15.1).  A bridge reads either through the same handle and
    is graded against the same numbers, so no capability needs its own reader.
    """
    sniffed = artifact.sniff(path)
    if sniffed["container"] == artifact.CONTAINER_INDEX:
        return artifact.ArtifactFile(path, max_read_bytes=max_read_bytes)
    if sniffed["container"] != artifact.CONTAINER_GGUF:
        raise SystemExit("%s: %s -- this run reads a GGUF shard or a tensor-index artifact, and this is "
                         "neither (the framing was decided from 8 bytes, not from the file name)"
                         % (os.path.basename(path), sniffed["why"] or "unknown framing"))
    return DonorFile(path, max_read_bytes=max_read_bytes)


class RowHandle(object):
    """What the bridge's `expert_rows` hook gets to read with.

    `read(name, dims, type_name)` answers the values of one expert's slice of that tensor: the axis
    the donor's own hint calls the expert axis picks the window, and the values come back in ggml's
    memory order (first axis fastest), which is what the bridge's fold then lays out."""

    def __init__(self, donor, hint, layer, expert):
        self.donor = donor
        self.hint = hint
        self.layer = int(layer)
        self.expert = int(expert)
        self.expert_count = int(((hint.get("dims") or {}).get("expert_count")) or 0)
        self.reads = 0
        self.notes = []

    def _window(self, tinfo):
        dims = [int(d) for d in tinfo["dims"]]
        if len(dims) <= 2:
            return 1, dims, 0
        axis = None
        for i, v in enumerate(dims):
            if self.expert_count and v == self.expert_count:
                axis = i
                break
        if axis is None:
            axis = len(dims) - 1
        per = 1
        for i, v in enumerate(dims):
            if i != axis:
                per *= v
        outer = dims[axis]
        return outer, [v for i, v in enumerate(dims) if i != axis], axis

    def read(self, name, dims, type_name="F32"):
        # Every refusal the row reader can hit -- a name the donor does not carry, an expert number it
        # does not have, a row over the read budget, a NaN on the platter -- is a contract refusal that
        # happens before staging.  Say so in one verdict line and write nothing; run/20261226-140441
        # proved an OSError here reaches the runner as a traceback instead of an answer.
        try:
            return self._read_row(name, dims, type_name)
        except (IOError, KeyError, ValueError) as exc:
            raise SystemExit("the donor cannot answer the row %r this run asked for (%s): staging, banks "
                             "and the ledger are untouched, and a bridge may only read rows the donor "
                             "hint offers it" % (name, exc))

    def _read_row(self, name, dims, type_name="F32"):
        self.reads += 1
        try:
            tinfo = self.donor.tensor(name)
            file_type = self.donor.type_of(name)
        except (IOError, KeyError, ValueError) as exc:
            # A bridge that invents a row name is a contract refusal, not a crash: it happens before
            # staging, so the fail-closed answer is one line naming the row and how the donor spells.
            raise SystemExit("the bridge asked for row %r and the donor cannot answer it (%s): name rows "
                             "the way the donor hint spells them, and read_handle.read cannot invent one"
                             % (name, exc))
        if str(type_name or "").upper() != file_type.upper():
            self.notes.append("%s: the bridge asked for %s and the file stores %s; the file wins"
                              % (name, type_name, file_type))
        asked = 1
        for d in (dims or []):
            asked *= int(d)
        outer, per_dims, axis = self._window(tinfo)
        if self.expert < 0 or self.expert >= outer:
            raise IOError("%s carries %d experts on axis %d and this run asked for number %d"
                          % (name, outer, axis, self.expert))
        per_values = 1
        for d in per_dims:
            per_values *= int(d)
        want_values = per_values if asked >= per_values else asked
        if asked < per_values:
            self.notes.append("%s: the bridge asked for %d of %d values in a row; the first %d answered"
                              % (name, asked, per_values, want_values))
        need = row_bytes(file_type, want_values)
        if need > self.donor.max_read_bytes:
            raise IOError("%s wants %d byte(s), over this run's budget" % (name, need))
        # A row of a 3-D [d_model, d_ff, n_experts] tensor is one expert's contiguous slice, and ggml
        # lays the expert axis last -- so the stride here is one row of values, not one row of bytes
        # times something guessed.
        off = self.donor.payload_start + int(tinfo["offset"]) + self.expert * row_bytes(
            file_type, per_values)
        buf = self.donor.read_at(off, need)
        values = decode(file_type, buf, want_values)
        if not np.isfinite(values).all():
            raise IOError("%s decoded with a NaN or an infinity" % name)
        # A plain list of Python floats, because that is exactly what the handle in the verification frame
        # answers (l7_scaffold.py:345-351).  A bridge is graded against that shape; handing it an ndarray
        # here would run code on a container the sandbox never tested -- and `values or []`, which reads a
        # list fine, raises "the truth value of an array is ambiguous" on a real donor.
        return values.tolist()

    def type_name(self, name):
        return self.donor.type_of(name)



# ---------------------------------------------------------------- the mother shapes

def sig_row(hint, layer):
    ex = hint.get("experts") or {}
    sid = (ex.get("signature_per_layer") or {}).get(str(int(layer)))
    table = ex.get("signature_table") or []
    for entry in table:
        if entry.get("sig") == sid:
            return entry
    return (table or [{}])[0] or {}


def drop_expert_axis(hint, dims):
    dims = [int(d) for d in (dims or [])]
    ec = int(((hint.get("dims") or {}).get("expert_count")) or 0)
    if len(dims) <= 2:
        return tuple(dims)
    for i, v in enumerate(dims):
        if ec and v == ec:
            return tuple(d for j, d in enumerate(dims) if j != i)
    return tuple(dims[-2:])


def mother_shapes(mother_hint, layer):
    row = sig_row(mother_hint, layer)
    out = {}
    for which in ("gate", "up", "down"):
        dims = drop_expert_axis(mother_hint, ((row.get(which) or {}).get("dims") or []))
        out[which] = dims
    if not all(out.values()):
        raise IOError("the mother hint names no expert shapes for layer %s" % layer)
    return out


# ---------------------------------------------------------------- the staging GGUF

def write_gguf(path, tensors, kv=None, align=STAGING_ALIGN):
    """A minimal GGUF v3: the KV block, the tensor-info array, and payload at `align`.

    `tensors` is a list of (name, dims, type_name, payload); `dims` is ggml's own order, fastest axis
    first, and the payload is taken to already be in that order.  The data section starts at the first
    `align` boundary after the last tensor-info record -- which is what the reader below (and
    `l7_hints.parse_shard`) has to agree on, so the length is computed from the bytes, never guessed."""
    kv = dict(kv or {})
    body = bytearray()

    def wstr(s):
        raw = str(s).encode("utf-8")
        body.extend(np.uint64(len(raw)).tobytes())
        body.extend(raw)

    def wkvi(key, kind, value):
        wstr(key)
        body.extend(np.uint32(kind).tobytes())
        if kind == 8:
            wstr(value)
        elif kind == 4:
            body.extend(np.int32(value).tobytes())
        elif kind == 7:
            body.extend(np.bool_(bool(value)).tobytes())
        else:
            raise ValueError("staging GGUF writes only strings, ints and bools")

    for key in sorted(kv):
        value = kv[key]
        if isinstance(value, bool):
            wkvi(key, 7, value)
        elif isinstance(value, int):
            wkvi(key, 4, value)
        else:
            wkvi(key, 8, value)

    at = 0
    placed = []
    for name, dims, type_name, payload in tensors:
        pad = (-at) % align
        at += pad
        placed.append((name, dims, type_name, payload, at, pad))
        at += len(payload)

    infos = _info_bytes(placed)
    head_len = len(STAGING_MAGIC) + 4 + 8 + 8 + len(body)
    data_start = head_len + len(infos)
    data_start += (-data_start) % align

    out = bytearray()
    out.extend(STAGING_MAGIC)
    out.extend(np.uint32(STAGING_VERSION).tobytes())
    out.extend(np.uint64(len(tensors)).tobytes())
    out.extend(np.uint64(len(kv)).tobytes())
    out.extend(body)
    out.extend(infos)
    out.extend(b"\x00" * (data_start - len(out)))
    for name, dims, type_name, payload, off, pad in placed:
        out.extend(b"\x00" * pad)
        out.extend(payload)
    tmp = "%s.tmp.%d" % (path, os.getpid())
    with open(tmp, "wb") as fh:
        fh.write(out)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)
    return {"data_start": data_start,
            "placed": [(n, data_start + o, len(p)) for n, d, t, p, o, pad in placed]}


def _info_bytes(placed):
    out = bytearray()

    def wstr(s):
        raw = str(s).encode("utf-8")
        out.extend(np.uint64(len(raw)).tobytes())
        out.extend(raw)

    for name, dims, type_name, payload, off, pad in placed:
        tid = TYPE_ID_BY_NAME.get(str(type_name).strip().upper())
        if tid is None:
            raise ValueError("%s is not a ggml type the header can name" % type_name)
        wstr(name)
        out.extend(np.uint32(len(dims)).tobytes())
        for d in dims:
            out.extend(np.uint64(int(d)).tobytes())
        out.extend(np.uint32(int(tid)).tobytes())
        out.extend(np.uint64(int(off)).tobytes())
    return bytes(out)



# ---------------------------------------------------------------- the loop

def load_bridge(state_dir, mother_fp, donor_fp, adapter_path=""):
    if adapter_path:
        with open(adapter_path, encoding="utf-8") as fh:
            source = fh.read()
        lint = scaffold.lint_source(source)
        if not lint["ok"]:
            return {"ok": False, "reason": "the bridge you handed over does not lint: " +
                    "; ".join(lint["errors"][:4]), "source": source}
        return {"ok": True, "source": source, "path": os.path.abspath(adapter_path), "cached": False,
                "record": {"source_sha256": hashlib.sha256(source.encode("utf-8")).hexdigest()}}
    answer = scaffold.load_entry(state_dir, mother_fp, donor_fp)
    if not answer["ok"]:
        return {"ok": False, "reason": "no verified bridge for this pair: %s" % answer["reason"]}
    answer["cached"] = True
    return answer


def load_module(source, workdir):
    import importlib.util
    tmp = os.path.join(workdir, "bridge.%d.py" % os.getpid())
    with open(tmp, "w", encoding="utf-8") as fh:
        fh.write(source)
    spec = importlib.util.spec_from_file_location("l7_bridge", tmp)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod, tmp


def _cos(a, b):
    a = np.asarray(a, dtype=np.float64).reshape(-1)
    b = np.asarray(b, dtype=np.float64).reshape(-1)
    n = min(a.size, b.size)
    if n == 0:
        return 0.0
    a, b = a[:n], b[:n]
    na = float(np.sqrt(np.dot(a, a)))
    nb = float(np.sqrt(np.dot(b, b)))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def as_array(x, who="the bridge answer"):
    """Whatever the bridge answered -> a float64 ndarray (torch tensors included, if it used them)."""
    if x is None:
        return np.zeros(0, dtype=np.float64)
    detach = getattr(x, "detach", None)
    if callable(detach):
        x = detach()
    cpu = getattr(x, "cpu", None)
    if callable(cpu):
        x = cpu()
    tolist = getattr(x, "tolist", None)
    if callable(tolist):
        x = tolist()
    try:
        return np.asarray(x, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        # rectangular() below is supposed to make this unreachable; if numpy still refuses the nest,
        # say what the bridge handed us instead of letting a traceback out of a fail-closed tool.
        raise SystemExit("the bridge answered %s in a shape numpy could not read (%s): the dry run "
                         "grades rectangular tensors, and so does this" % (who, exc))


def numbers_of(x):
    """Whatever the bridge answered -> a flat float64 array."""
    return as_array(x).reshape(-1)


def contract_flat(x, want, who):
    """One bridge answer -> a flat float64 array, under the shape rule the sandbox graded it with.

    The same rule on both sides is the point.  run/20261226-124813 sent a bridge through 18 checks
    that answered teacher_targets as three mother projections; numpy's flattening here refused the
    inhomogeneous nest (l7_distill.py:941), so the run died in a traceback instead of a contract
    refusal.  Grading the shape first, with the numbers in the message, keeps the failure honest and
    leaves nothing written: staging, banks and the ledger are still untouched at this point.
    """
    square, why = scaffold.rectangular(x)
    if not square:
        raise SystemExit("the bridge answered %s as a nest that is not a box (%s): the dry run grades "
                         "boxes and numpy flattens boxes, so the crystallizer never saw a row"
                         % (who, why))
    arr = as_array(x, who)
    if list(want) and list(arr.shape) != list(want):
        raise SystemExit("the bridge answered %s shaped %s for a mother row shaped %s: tools/"
                         "l7_scaffold.py pins that shape, so a row of another shape never belongs in "
                         "a bank" % (who, list(arr.shape), list(want)))
    if not np.isfinite(arr).all():
        raise SystemExit("the bridge answered %s with a NaN or an infinity in it" % who)
    return arr.reshape(-1)


def distill(args, meta):
    mother = json.load(open(args.hint_mother, encoding="utf-8"))
    donor = json.load(open(args.hint_donor, encoding="utf-8"))
    mother_fp = args.mother_fp or hints.fingerprint_of(mother)
    donor_fp = args.donor_fp or hints.fingerprint_of(donor)
    if not (mother_fp and donor_fp):
        raise SystemExit("a pair needs two fingerprints: give --mother-fp and --donor-fp, or hints that carry them")
    meta.update({"mother_fingerprint": mother_fp, "donor_fingerprint": donor_fp})

    # One seat, one name, one ledger -- asked here, before the bridge loads and before the staging file exists. The
    # engine only notices a duplicated name when the table is re-read (tier_catalog.hpp:707-718), and by then the
    # staging file, the banks and the manifest are already on disk under a name nobody can adopt.
    _pre, model_id, ledger_path = seat_of(args, donor_fp, mother_fp)
    taken = seat_clash(args.catalog_list, model_id, ledger_path)
    if taken:
        raise SystemExit("%s already answers to %s, and one model_id gets one ledger "
                         "(engine/src/split/src/tier_catalog.hpp:707-718 refuses a second ledger that describes a "
                         "name a ledger already describes): distil this node onto that ledger, or name a different "
                         "--model-id-base" % (taken, model_id))

    experts = parse_experts(args.experts)
    layer = int(args.layer)
    nl = int(((mother.get("dims") or {}).get("block_count")) or 0)
    nexp_m = int(((mother.get("dims") or {}).get("expert_count")) or 0)
    if not (0 <= layer < nl):
        raise SystemExit("the mother has %d blocks and this run wants layer %d" % (nl, layer))
    if nexp_m and experts and experts[-1] >= nexp_m:
        raise SystemExit("the mother has %d experts per block and this run asked for number %d"
                         % (nexp_m, experts[-1]))
    if experts and len(experts) > 1 and experts != list(range(experts[0], experts[-1] + 1)):
        raise SystemExit("the experts have to be one contiguous run, or the ledger's row_base would lie")

    bridge = load_bridge(args.state_dir, mother_fp, donor_fp, args.adapter)
    if not bridge["ok"]:
        raise SystemExit(bridge["reason"])
    # The bridge is loaded from a file, so it needs a directory -- but not the one the banks land in:
    # a run that leaves bridge.1234.py next to the assets teaches the next run's file census to lie.
    workdir = os.path.join(args.out_dir or os.getcwd(), ".l7bridge")
    os.makedirs(workdir, exist_ok=True)
    mod, bridge_path = load_module(bridge["source"], workdir)
    meta.update({"adapter": {"path": bridge.get("path"), "cached": bool(bridge.get("cached")),
                             "source_sha256": (bridge.get("record") or {}).get("source_sha256")}})

    pair = mod.pair_layers(mother, donor)
    donor_layer = None
    for row in pair:
        if int(row[0]) == layer:
            donor_layer = int(row[1])
            meta["paired"] = [int(row[0]), int(row[1]), str(row[2])[:200]]
            break
    if donor_layer is None:
        raise SystemExit("the bridge paired layers %s and this run wants mother layer %d: nothing to distill"
                         % (",".join(str(int(r[0])) for r in pair[:12]) + ("..." if len(pair) > 12 else ""), layer))
    maps = mod.residual_maps(mother, donor, pair)
    shapes = mother_shapes(mother, layer)
    meta.update({"layer": layer, "donor_layer": donor_layer, "mother_shapes": {k: list(v) for k, v in shapes.items()},
                 "experts": [experts[0], experts[-1]] if len(experts) > 1 else list(experts)})

    donor_leaf = os.path.abspath(args.donor_gguf)
    file_donor = open_donor(donor_leaf, max_read_bytes=args.max_read_bytes)
    src_inode = file_donor.inode
    meta["donor_file"] = {"path": donor_leaf, "inode": src_inode, "size": file_donor.source_size,
                          "mtime": file_donor.source_mtime, "tensors": file_donor.parsed["n_tensors"]}

    quant_answer = str(mod.quant_target_for(sig_row(mother, layer), "F32") or "").strip().upper()
    expected = scaffold.target_type_for("F32")
    if quant_answer != expected:
        raise SystemExit("the bridge answered %s for an f32 source and the crystallizer dictionary answers %s"
                         % (quant_answer or "(nothing)", expected))
    target_type = quant_answer
    meta["target_type"] = target_type

    rows = []
    cos_values = []
    started = time.time()
    for expert in experts:
        handle = RowHandle(file_donor, donor, donor_layer, expert)
        got = mod.expert_rows(donor, donor_layer, handle)
        folded = mod.fold_expert(got, maps, mother, layer)
        if not isinstance(folded, (list, tuple)) or len(folded) != 3:
            raise SystemExit("fold_expert answered %d tensors for layer %d and the contract is three"
                             % (len(folded) if isinstance(folded, (list, tuple)) else 1, layer))
        flat = [contract_flat(f, shapes[nm], "fold_expert's %s tensor for expert %d" % (nm, expert))
                for f, nm in zip(folded, ("gate", "up", "down"))]
        targets = contract_flat(mod.teacher_targets(mother, got, layer), shapes["gate"],
                                "teacher_targets for expert %d" % expert)
        row_cos = _cos(flat[0], targets)
        cos_values.append(row_cos)
        stats = []
        for which, name in zip(("gate", "up", "down"), ("gate", "up", "down")):
            want = shapes[which]
            n = 1
            for d in want:
                n *= int(d)
            vec = flat[("gate", "up", "down").index(which)]
            if vec.size != n:
                raise SystemExit("the bridge folded %s with %d values for a mother row of %d (%s)"
                                 % (which, vec.size, n, "x".join(str(d) for d in want)))
            if not np.isfinite(vec).all():
                raise SystemExit("the bridge folded a NaN or an infinity into %s of row %d" % (which, expert))
            if float(np.max(np.abs(vec))) > SANITY_ABS_MAX or float(np.std(vec)) > SANITY_STD_MAX:
                raise SystemExit("the folded %s of expert %d does not look like weights "
                                 "(max |v| %.4g, std %.4g): the decode or the fold is wrong, not the layer"
                                 % (which, expert, float(np.max(np.abs(vec))), float(np.std(vec))))
            if not np.any(vec):
                raise SystemExit("the folded %s of expert %d is all zeros: a row of nothing answers nothing"
                                 % (which, expert))
            stats.append({"n": int(vec.size), "absmax": float(np.max(np.abs(vec))), "std": float(np.std(vec))})
        # The bridge answers three mother-shaped tensors; the staging writer needs them as matrices, so
        # they are reshaped here under the bridge's own convention (first axis = the hint's dims[0], the
        # order DEMO_ADAPTER's fold lays out).  The transpose into ggml byte order happens once, below.
        matrices = [np.asarray(flat[k], dtype=np.float32).reshape(int(shapes[w][0]), int(shapes[w][1]))
                    for k, w in enumerate(("gate", "up", "down"))]
        rows.append({"expert": expert, "flat": flat, "matrix": matrices, "cos": row_cos, "stats": stats,
                     "handle_reads": handle.reads, "notes": handle.notes})

    cos_min, cos_max = (min(cos_values), max(cos_values)) if cos_values else (0.0, 0.0)
    meta["quality"] = {"cos_min": round(cos_min, 6), "cos_max": round(cos_max, 6),
                       "cos_floor": float(args.cos_floor),
                       "rows": [{"expert": r["expert"], "cos": round(r["cos"], 6),
                                 "handle_reads": r["handle_reads"], "stats": r["stats"],
                                 "notes": r["notes"][:2]} for r in rows]}
    if cos_min < float(args.cos_floor):
        raise SystemExit("the fold scored cos %.6f against the bridge's own targets, under the floor %.2f: "
                         "nothing was written" % (cos_min, args.cos_floor))

    if args.dry_run:
        meta.update({"stage": "dry-run", "ok": True, "wrote": [], "elapsed_sec": round(time.time() - started, 3),
                     "donor_reads": {"bytes": file_donor.read_bytes, "calls": file_donor.read_calls,
                                     "dontneed_calls": file_donor.dropped_calls,
                                     "dontneed_bytes": file_donor.dropped_bytes}})
        file_donor.close()
        return meta
    if not target_type_in(_TYPES, target_type):
        raise SystemExit("this release cannot encode %s; the tier's own writer would refuse the byte order anyway"
                         % target_type)
    if target_type not in ("F32", "Q8_0"):
        raise SystemExit("the only re-encode this host build both does and checks is Q8_0 for an f32 source "
                         "(l6_idle.hpp:206, conv::quantize_q8_0), and the bridge answered %s" % target_type)

    n_rows = len(rows)
    prefix = args.asset_prefix or "l7d"
    os.makedirs(args.out_dir, exist_ok=True)
    staging_path = os.path.join(args.out_dir, "%s.staging.gguf" % prefix)
    knob = staging_knob(args, staging_path)

    # The staging file is written the way the mother's own file lays the same organ out, because that is the
    # only geometry the engine will seat: blk.N.ffn_gate_exps.weight is [d_model, d_ff, n_experts] there
    # (plans/plan_mother.json says ne0=2560, ne1=640, ne2=512), and ggml's fastest axis is ne0.  The fold
    # answers a matrix whose *first* axis is ne0, so the byte order is its transpose -- and a row written in
    # the fold's own order would seat as a transposed expert, which is a wrong answer that still prints.
    per_matrix = {}
    tensor_dims = {}
    for idx, which in enumerate(("gate", "up", "down")):
        ne0, ne1 = int(shapes[which][0]), int(shapes[which][1])
        mats = np.stack([r["matrix"][idx] for r in rows])
        ordered = np.ascontiguousarray(mats.transpose(0, 2, 1)).reshape(-1, ne0)
        blob, nvals = quantize(ordered, target_type, ne0)
        want_bytes = row_bytes(target_type, ne0) * ne1 * n_rows
        if len(blob) != want_bytes or nvals != ne0 * ne1 * n_rows:
            raise SystemExit("the staged %s came out %d byte(s) for %d rows of %dx%d and the row table needs %d"
                             % (which, len(blob), n_rows, ne0, ne1, want_bytes))
        per_matrix[which] = (blob, nvals)
        tensor_dims[which] = [ne0, ne1, n_rows]

    tensors = []
    for which in ("gate", "up", "down"):
        blob, nvals = per_matrix[which]
        tensors.append(("blk.%d.ffn_%s_exps.weight" % (layer, which), tensor_dims[which], target_type, blob))
    written = write_gguf(staging_path, tensors, kv={
        "general.architecture": "l7staging",
        "general.name": (args.model_id_base or prefix),
        "general.alignment": STAGING_ALIGN,
        "l7.staging.align": STAGING_ALIGN,
        "l7.mother_fingerprint": mother_fp,
        "l7.donor_fingerprint": donor_fp,
        "l7.donor_layer": donor_layer,
        "l7.mother_layer": layer,
    })
    meta["staging"] = {"path": staging_path, "bytes": os.path.getsize(staging_path),
                       "data_start": written["data_start"], "source_knob": knob,
                       "tensors": [{"name": n, "offset": o, "bytes": b} for n, o, b in written["placed"]]}
    file_donor.close()
    if os.stat(donor_leaf).st_ino != src_inode:
        raise SystemExit("the donor's inode moved while this run read it")
    meta["donor_after"] = {"inode": os.stat(donor_leaf).st_ino, "mtime": int(os.stat(donor_leaf).st_mtime)}
    meta["donor_reads"] = {"bytes": file_donor.read_bytes, "calls": file_donor.read_calls,
                           "dontneed_calls": file_donor.dropped_calls, "dontneed_bytes": file_donor.dropped_bytes}

    # the tier's own writer cuts the banks and signs the ledger
    first_row = int(args.first_row) if int(args.first_row) >= 0 else (layer * (nexp_m or 1) + rows[0]["expert"])
    plan, ledger_path = build_plan(args, prefix, layer, mother, mother_fp, donor_fp, staging_path, tensor_dims,
                                   target_type, n_rows, first_row, nexp_m, knob)
    plan_path = os.path.join(args.plan_dir or args.out_dir, "%s.plan.json" % prefix)
    with open(plan_path, "w", encoding="utf-8") as fh:
        json.dump(plan, fh, sort_keys=True, indent=1)
        fh.write("\n")
    meta["plan"] = {"path": plan_path, "model_id": plan["model_id"], "row_base": plan["row_base"],
                    "asset_prefix": prefix}
    if not args.bank_split:
        raise SystemExit("--bank-split is what writes the banks and the ledger: give me the tool")

    out, rc = run([args.bank_split, "split", plan_path], timeout=args.timeout)
    meta["bank_split"] = {"rc": rc, "lines": out[-8:]}
    if rc != 0:
        raise SystemExit("bank_split split answered %d: %s" % (rc, " / ".join(out[-4:])))
    verify, rc_v = run([args.bank_split, "verify", ledger_path], timeout=args.timeout)
    meta["verify"] = {"rc": rc_v, "lines": verify[-4:]}
    if rc_v != 0:
        raise SystemExit("bank_split verify refused the cut it just made (%d): %s" % (rc_v, " / ".join(verify[-4:])))
    anchors, rc_a = run([args.bank_split, "anchors", ledger_path], timeout=args.timeout)
    meta["anchors"] = {"rc": rc_a, "lines": anchors[-4:]}

    banks = sorted(n for n in os.listdir(args.out_dir) if n.startswith(prefix) and n.endswith(".bank128"))
    idxs = sorted(n for n in os.listdir(args.out_dir) if n.startswith(prefix) and n.endswith(".bank128.idx"))
    woven = woven_from_ledger(ledger_path)
    meta["crystal"] = {"ledger": ledger_path, "model_id": woven, "banks": banks, "idx": idxs,
                       "rows": n_rows, "row_base": plan["row_base"],
                       "bank_bytes": sum(os.path.getsize(os.path.join(args.out_dir, b)) for b in banks)}

    if args.l7_adopt:
        # The claim carries the rows the ledger really cut, so a stamped id that pointed at rows this model
        # does not have would be graded on the stamp alone (l7_adopt.hpp:239 "the rows a bank claims").
        cmd = [args.l7_adopt, "--mother-fp", mother_fp, "--shape", str(nl), str(nexp_m), "--model-id",
               "%s:%d+%d" % (woven, first_row, n_rows),
               "--json-out", os.path.join(args.out_dir, "%s.adopt.json" % prefix)]
        out_adopt, rc_adopt = run(cmd, timeout=args.timeout)
        meta["l7_adopt"] = {"rc": rc_adopt, "lines": out_adopt[-4:]}
        if rc_adopt != 0:
            raise SystemExit("l7_adopt refused the model_id this run wrote (%d): %s"
                             % (rc_adopt, " / ".join(out_adopt[-4:])))

    if args.catalog_list:
        merged = merge_catalog(args.catalog_list, ledger_path, meta)
        meta["catalog"] = merged

    meta.update({"stage": "crystallized", "ok": True, "elapsed_sec": round(time.time() - started, 3),
                 "wrote": [staging_path, plan_path, ledger_path] +
                          [os.path.join(args.out_dir, n) for n in banks + idxs]})
    return meta


def target_type_in(table, name):
    return str(name or "").upper() in table


def seat_of(args, donor_fp, mother_fp):
    """(asset prefix, model_id, ledger path) for one node: the name it answers to and the ledger that holds it.

    The base is what the run named (`--model-id-base`, else the asset prefix); the seat is the node's own header
    fingerprint and nothing else (`l7_hints.weave_node`), and the stamp is the mother's. A prefix is where the bytes
    sit, not who they belong to: two nodes of one organ distil under one base into two seats, and one node shared by
    two bundles distils into the seat it already earned."""
    prefix = args.asset_prefix or "l7d"
    model_id, why = hints.weave_node(args.model_id_base or prefix, donor_fp, mother_fp)
    if not model_id:
        raise SystemExit("the ledger's model_id cannot be woven with the mother's stamp and the node's seat: %s" % why)
    ledger_dir = args.ledger_dir or args.out_dir
    return prefix, model_id, os.path.join(ledger_dir, "%s%s" % (prefix, LEDGER_SUFFIX))


def seat_clash(list_path, model_id, ledger_path):
    """Another ledger in this run's catalog list that already answers to `model_id`, or "".

    The engine refuses a duplicated name only when the table is re-read (`tier_catalog.hpp:707-718`), which is after
    the banks were cut and the staging file was written. Asking here costs one read of a few hundred bytes and keeps
    a run that would collide from leaving behind a bank nobody can adopt. A list that cannot be read is no answer at
    all, and the reload boundary reads it again anyway -- so it is passed over, not guessed at."""
    if not list_path or not os.path.isfile(list_path):
        return ""
    try:
        items = [p for p in open(list_path, encoding="utf-8").read().strip().split(":") if p]
    except OSError:
        return ""
    for one in items:
        if os.path.abspath(one) == os.path.abspath(ledger_path):
            continue
        try:
            doc = json.load(open(one, encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if str(doc.get("model_id") or "") == model_id:
            return one
    return ""


def woven_from_ledger(ledger_path):
    doc = json.load(open(ledger_path, encoding="utf-8"))
    return str(doc.get("model_id") or "")


def merge_catalog(path, ledger_path, meta):
    """flock, re-read, append, rename: the Step 5a/5b bargain for a list of ledgers."""
    import fcntl
    lock_path = path + ".lock"
    os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
    with open(lock_path, "w") as lf:
        fcntl.flock(lf.fileno(), fcntl.LOCK_EX)
        items = []
        if os.path.isfile(path):
            items = [p for p in open(path, encoding="utf-8").read().strip().split(":") if p]
        added = ledger_path not in items
        if added:
            items.append(ledger_path)
        tmp = "%s.tmp.%d" % (path, os.getpid())
        with open(tmp, "w", encoding="utf-8") as fh:
            fh.write(":".join(items) + "\n")
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
        fcntl.flock(lf.fileno(), fcntl.LOCK_UN)
    return {"path": path, "added": added, "ledgers": len(items)}


def require_knob(knob, want, what, is_dir=False):
    """Resolve a `${NAME}` the way the tier will (bank128.hpp:1093-1108: `getenv(NAME)`, and no env entry
    is a refusal) and insist it names the file or directory this run is actually working on.

    A ledger is read back by whoever comes next, and it names everything by knob only.  A run that wrote a
    bank into one place and wrote a knob pointing somewhere else leaves a ledger that verifies for nobody."""
    knob = str(knob or "")
    if not re.match(r"^\$\{[A-Za-z_][A-Za-z0-9_]*\}$", knob):
        raise SystemExit("%s has to be exactly ${NAME}, and this one is %s" % (what, knob or "(empty)"))
    name = knob[2:-1]
    got = os.environ.get(name, "")
    if not got:
        raise SystemExit("%s is ${%s}, which the environment does not answer: the tier reads a knob with "
                         "getenv (bank128.hpp:1093-1108), so a ledger written now could not be resolved later"
                         % (what, name))
    if os.path.abspath(got) != os.path.abspath(str(want)):
        raise SystemExit("%s is ${%s} = %s, and this run is working on %s: name one place in the ledger and "
                         "write in it" % (what, name, got, want))
    if is_dir and not os.path.isdir(got):
        raise SystemExit("${%s} = %s is not a directory, and %s has to be one" % (name, got, what))
    return knob


def build_plan(args, prefix, layer, mother, mother_fp, donor_fp, staging_path, tensor_dims, target_type, n_rows,
               first_row, nexp_m, knob):
    """The plan `bank_split` cuts from, in the tier's own words (bank_split.hpp:1301).

    Two numbers here are a contract rather than a detail:
      * `row_base` stays 0 and the group numbers its rows *absolutely* (`first_row` = the mother's row for
        this layer and expert), which is the rule `l6_idle.hpp:879-882` keeps for the same reason -- naming
        the first row twice would put the second bank on rows 20..25;
      * `source.path_knob` is exactly `${NAME}`, because a bank's source is one file and nothing else
        (`bank128.hpp:516` `knob_shape`, refused again at `bank_split.hpp:418`).
    """
    staging_bytes = os.path.getsize(staging_path)
    info = hints.parse_shard(staging_path)
    byname = dict((t["name"], t) for t in info["tensors"])
    data_start = payload_start(info)
    type_id = TYPE_ID_BY_NAME.get(str(target_type).upper())
    if type_id is None:
        raise SystemExit("%s has no ggml type id, and a plan's tensor type is a number "
                         "(bank_split.hpp:1057 -- compared, never interpreted)" % target_type)

    def tobj(which):
        t = byname["blk.%d.ffn_%s_exps.weight" % (layer, which)]
        ne0, ne1, ne2 = [int(x) for x in t["dims"][:3]]
        rb = row_bytes(target_type, ne0)
        return {"off": data_start + int(t["offset"]), "bytes": rb * ne1 * ne2, "type": int(type_id),
                "ne0": ne0, "ne1": ne1, "ne2": ne2, "row_bytes": rb}

    gate, up, down = tobj("gate"), tobj("up"), tobj("down")
    if up["ne0"] != gate["ne0"] or up["ne1"] != gate["ne1"]:
        raise SystemExit("the staging gate and up are not one shape, and the tier cuts them as one")
    for one, name in ((gate, "gate"), (up, "up"), (down, "down")):
        if one["off"] + one["bytes"] > staging_bytes:
            raise SystemExit("the staging %s runs to byte %d of a file of %d"
                             % (name, one["off"] + one["bytes"], staging_bytes))
    dn_bs, dn_tb = _TYPES[str(target_type).upper()]
    seat_prefix, model_id, ledger_path = seat_of(args, donor_fp, mother_fp)
    if seat_prefix != prefix:
        raise SystemExit("the plan was cut for prefix %s and the seat says %s: one run, one prefix"
                         % (prefix, seat_prefix))
    os.makedirs(os.path.dirname(ledger_path) or args.out_dir, exist_ok=True)
    out_knob = require_knob(args.out_knob, args.out_dir, "the bank directory (--out-knob)", is_dir=True)
    staging_leaf = os.path.basename(staging_path)
    plan = {
        "model_id": model_id,
        "family": args.family,
        "payload_class": args.payload_class,
        "format_tag": "GGUF_ROW",
        "dirty": False,
        "rows_per_bank_max": int(args.rows_per_bank_max),
        "first_bank_index": 0,
        "out_knob": out_knob,
        "asset_prefix": prefix,
        "row_base": 0,
        "source": {"file_format": "gguf", "path_knob": knob,
                   "payload_off": data_start, "payload_bytes": staging_bytes - data_start,
                   "dtype": str(target_type).lower()},
        "manifest": {
            "path": ledger_path,
            "nvme_knob": require_knob(args.nvme_knob, args.out_dir, "--nvme-knob", is_dir=True),
            "hdd_knob": args.hdd_knob,
            "quant": str(target_type).lower(),
            "arch_note": "naturalized layer %d, %d expert rows, folded from a donor and re-encoded %s"
                         % (layer, n_rows, target_type),
            "include_original": True,
            "original_knob": "%s/%s" % (out_knob, staging_leaf),
            "original_tier": "nvme",
            "original_resident": False,
        },
        "groups": [{
            "first_row": int(first_row),
            "ff0": 0,
            "ff1": int(gate["ne1"]),
            "dn_block": int(dn_bs),
            "dn_type_bytes": int(dn_tb),
            "min_experts": int(gate["ne2"]),
            "gate": gate, "up": up, "down": down,
        }],
    }
    return plan, ledger_path


def staging_knob(args, staging_path):
    """The `${NAME}` that names this run's staging GGUF -- checked before a byte is written.

    `--staging-knob` is not a directory: `source.path_knob` must resolve to exactly one file, so the runner
    exports the knob to the file this run is about to write (`${ZB128_L7_STAGING}`).  Deciding that after the
    banks landed would leave a sealed bank whose source nobody can find again."""
    knob = str(args.staging_knob or DEFAULT_STAGING_KNOB)
    return require_knob(knob, staging_path, "the staging file (--staging-knob)")



def parse_experts(spec):
    spec = str(spec or "0").strip()
    out = []
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            a, b = part.split("-", 1)
            out.extend(range(int(a), int(b) + 1))
        else:
            out.append(int(part))
    if not out:
        raise SystemExit("--experts answered nothing")
    return out


def run(cmd, timeout=DEFAULT_TIMEOUT_S):
    env = os.environ.copy()
    try:
        done = subprocess.run(cmd, capture_output=True, text=True, timeout=float(timeout), env=env)
    except subprocess.TimeoutExpired:
        return ["the tool did not answer within %s s" % timeout], 124
    lines = [l for l in ((done.stdout or "") + "\n" + (done.stderr or "")).splitlines() if l.strip()]
    return lines, int(done.returncode)


def main(argv=None):
    ap = argparse.ArgumentParser(description="distil a donor's experts into mother-shape banks, signed with the mother")
    ap.add_argument("--hint-mother", required=True)
    ap.add_argument("--hint-donor", required=True)
    ap.add_argument("--donor-gguf", required=True, help="the shard that holds the donor rows this run reads")
    ap.add_argument("--layer", required=True, type=int, help="the mother's layer to naturalize")
    ap.add_argument("--experts", default="0", help="expert numbers, one contiguous run: 0 or 0-3")
    ap.add_argument("--state-dir", default="", help="the scaffold cache l7_synth filled")
    ap.add_argument("--adapter", default="", help="or name one bridge file directly (it is still linted)")
    ap.add_argument("--out-dir", required=True, help="where the staging GGUF, the banks and the ledger go")
    ap.add_argument("--ledger-dir", default="")
    ap.add_argument("--plan-dir", default="")
    ap.add_argument("--asset-prefix", default="")
    ap.add_argument("--model-id-base", default="", help="the name the node seat and the mother's stamp are woven onto (the seat is cut from the node fingerprint, never from a model name)")
    ap.add_argument("--mother-fp", default="")
    ap.add_argument("--donor-fp", default="")
    ap.add_argument("--out-knob", default="${ZB128_NVME}")
    ap.add_argument("--staging-knob", default="", help="${NAME} the environment resolves to --donor-gguf's "
                                                        "staging file (default %s)" % DEFAULT_STAGING_KNOB)
    ap.add_argument("--nvme-knob", default="${ZB128_NVME}")
    ap.add_argument("--hdd-knob", default="${ZB128_HDD}")
    ap.add_argument("--family", default="unknown")
    ap.add_argument("--payload-class", default="COLD_STREAM")
    ap.add_argument("--rows-per-bank-max", type=int, default=0)
    ap.add_argument("--first-row", type=int, default=-1, help="the mother's row for the first distilled "
                                                             "expert (default: layer * experts per block)")
    ap.add_argument("--cos-floor", type=float, default=DEFAULT_COS_FLOOR)
    ap.add_argument("--max-read-bytes", type=int, default=DEFAULT_MAX_READ_BYTES)
    ap.add_argument("--bank-split", default=os.environ.get("ZB128_BANK_SPLIT", ""))
    ap.add_argument("--l7-adopt", default=os.environ.get("ZB128_L7_ADOPT", ""))
    ap.add_argument("--catalog-list", default="", help="merge the ledger into this list under .lock")
    ap.add_argument("--timeout", type=float, default=DEFAULT_TIMEOUT_S)
    ap.add_argument("--meta-out", default="")
    ap.add_argument("--dry-run", action="store_true", help="distil and measure, and write nothing")
    if not argv:
        argv = sys.argv[1:]
    args = ap.parse_args(argv)

    meta = {"ok": False, "stage": "start", "protocol": {"distill_release": 1,
                                                       "scaffold_version": list(scaffold.SCAFFOLD_VERSION),
                                                       "hint_schema_version": hints.HINT_SCHEMA_VERSION}}
    if np is None:
        raise SystemExit("numpy is what turns ggml blocks into numbers: this interpreter has none")
    try:
        distill(args, meta)
    except SystemExit as exc:
        meta["stage"] = meta.get("stage") or "refused"
        meta["errors"] = [str(exc)]
        if args.meta_out:
            _dump(args.meta_out, meta)
        code = int(exc.code) if isinstance(exc.code, int) else 1
        print(json.dumps({k: meta[k] for k in ("ok", "stage", "errors")}, sort_keys=True))
        return code
    if args.meta_out:
        _dump(args.meta_out, meta)
    print(json.dumps({k: v for k, v in meta.items() if k != "quality"}, sort_keys=True))
    return 0


def _dump(path, meta):
    tmp = "%s.tmp.%d" % (path, os.getpid())
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(meta, fh, sort_keys=True, indent=1, default=str)
        fh.write("\n")
    os.replace(tmp, path)


if __name__ == "__main__":
    sys.exit(main())
