#!/usr/bin/env python3
"""Step 8z Phase O3-B: one routed expert out of a split GGUF, without the model ever being loaded.

Phase O2-b left the desk one float32 -> native-quantization door (`tools/l3_cow_pack.py`), and Phase O3-A showed an
Illustrious fork walking through it.  The other distiller this roadmap promises is a model whose experts are a
different shape, live on a spinning disk, and quantized in the first place: `DeepSeek-V4.1-Flash-...-Q2_K-Fast` is
seven shards and 282.8 GiB, and reading it the ordinary way -- `gguf` library, whole tensors -- would cost more RAM
than the box has free beside the 8010 that is answering.

So this module reads three things and nothing else:

  * the header of every shard, which is where the whole model is written down.  GGUF v3 puts `n_tensors` and `n_kv`
    as u64 after the magic, then the KV pairs -- an array value is `elem_type` (u32) FIRST and `count` (u64) second,
    which is the order `tools/l7_hints.py:102` skips on and the order this box's own split file answers with (the
    measured `00001-of-00007` header says `n_tensors=0`, `n_kv=78`, `split.no=0`, `split.count=7`,
    `split.tensors.count=1043`: shard 1 is metadata and the tokenizer alone) -- and then, aligned to
    `general.alignment`, the tensor-info array: name, n_dims (u32), dims (u64 x n_dims), type (u32), offset (u64).
    Every array body is skipped with a seek, so a 129,280-token vocabulary costs no bytes.
  * one expert's byte range of the three routed tensors, which is a `seek` and one `read`.  The expert stride is
    `prod(dims[:-1]) / block_elems * block_bytes`, the same figure `engine/src/split/src/expert_fill.hpp:190` calls
    `src_mat_gu` (gate / up) and `src_mat_dn` (down), so what lands here is the same slab of bytes the card would
    have copied -- and `deepseek41` answers `block_count=40`, `embedding_length=5120`,
    `expert_feed_forward_length=2304`, `expert_count=384`, with `blk.N.ffn_gate_exps.weight` at `[5120,2304,384]` and
    `blk.N.ffn_down_exps.weight` at `[2304,5120,384]`.  The 103 GiB `per_layer_token_embd.weight` (shard 3, `[256,
    768022850]` in `IQ4_NL`) is never touched: it is indexed, and skipped.
  * the K-quant blocks inside that range, decoded to float32.  `Q2_K` (84 bytes for 256 values) and `Q3_K` (110 for
    256) are transcribed from main's own reference dequantizer -- `engine/metal/src/ref_quant.cpp:307` and `:327` --
    statement for statement, and `tools/test_gguf_expert_source.py` compiles that reference into a scratch binary and
    demands the two agree to the bit on random blocks AND on blocks read out of the real file.  `Q4_0`, `Q8_0` and
    `F32` come along for the tensors a routed expert sometimes is; anything else (this file really does hold one
    `ffn_down_exps` layer in `Q4_K`, and its attention in `Q5_K` / `Q8_0` / `BF16`) is a named refusal, because a
    guessed block layout is a wrong weight and a wrong weight is not an error.

Nothing here writes: every handle is opened `"rb"`, and a caller that wants a projection calls
`tools/swiglu_project_compress.py` and then `tools/l3_cow_pack.py`.
"""
from __future__ import annotations

import json
import os
import re
import struct
import sys
import time
from typing import Iterable, Sequence

import numpy as np

GGUF_MAGIC = b"GGUF"

#: Where the tensor-data section begins, if the file does not say otherwise. Every tensor offset in the info array is
#: measured from there, and the section itself is rounded up to it -- `gguf/gguf_reader.py:114` and `:181-184` do the
#: rounding, and llama.cpp's writer pads to it. A reader that takes the header's own end byte as the data start reads
#: every tensor a few dozen bytes early: an 84-byte `Q2_K` block is still 84 bytes, still answers 256 values, and
#: answers them as noise. That is a whole model of plausible-looking garbage, and nothing short of a magnitude check
#: or a NaN census says so.
DEFAULT_ALIGNMENT = 32

#: GGUF v3 metadata value types: how many bytes one scalar occupies (`tools/l7_hints.py:102` keeps the same table).
KV_STEP = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
KV_FMT = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d"}

#: type id -> (name, values per block, bytes per block), the five this module can decode back to float32.  The names
#: and sizes are the same figures `tools/l3_cow_pack.py:51 TYPE_FACTS` prices a CoW row with; they are repeated here
#: only because a reader must know a block's shape before it can ask for a row, and the packer is not always importable.
DECODABLE = {
    0: ("F32", 1, 4),
    2: ("Q4_0", 32, 18),
    8: ("Q8_0", 32, 34),
    10: ("Q2_K", 256, 84),
    11: ("Q3_K", 256, 110),
}

#: the three tensors one routed expert is made of, in the order a CoW row wants them
GU_TENSOR = "ffn_gate_exps.weight"
UP_TENSOR = "ffn_up_exps.weight"
DN_TENSOR = "ffn_down_exps.weight"

_SHARD_RE = re.compile(r"^(.*?)-(\d{5})-of-(\d{5})\.gguf$")


class GgufSourceError(RuntimeError):
    """A refusal that leaves the file exactly as it was: no such shard, no such tensor, no such block layout."""


# ------------------------------------------------------------------ the header, read once per shard
def _read_string(fh) -> str:
    raw = fh.read(8)
    if len(raw) != 8:
        raise GgufSourceError("a metadata key ended the header short")
    (n,) = struct.unpack("<Q", raw)
    body = fh.read(n)
    if len(body) != n:
        raise GgufSourceError("a metadata string of %d bytes ended the header short" % n)
    return body.decode("utf-8", "replace")


def _skip_value(fh, type_id: int, depth: int = 0) -> None:
    """Step over one metadata value. An array is `elem_type` (u32) then `count` (u64) then the elements -- skipped."""
    if type_id == 8:
        _read_string(fh)
        return
    if type_id == 9:
        if depth >= 4:
            raise GgufSourceError("a metadata array nests past four deep at offset %d" % fh.tell())
        raw = fh.read(12)
        if len(raw) != 12:
            raise GgufSourceError("an array's element type and count ended the header short")
        (elem, count) = struct.unpack("<IQ", raw)
        if elem == 8:                                   # strings: one length and one body each, so a loop it must be
            for _ in range(count):
                _read_string(fh)
        elif elem == 9:
            for _ in range(count):
                _skip_value(fh, 9, depth + 1)
        elif elem in KV_STEP:
            fh.seek(KV_STEP[elem] * count, os.SEEK_CUR)
        else:
            raise GgufSourceError("an array of element type %d cannot be stepped over at offset %d" % (elem, fh.tell()))
        return
    step = KV_STEP.get(int(type_id))
    if step is None:
        raise GgufSourceError("metadata value type %d at offset %d is not GGUF v3" % (type_id, fh.tell()))
    fh.seek(step, os.SEEK_CUR)


def _drop_cache(fh, off: int, nbytes: int) -> None:
    """Tell the kernel the bytes it just served may go straight back.

    A 282.8 GiB HDD model read through a page cache already 54 GiB deep is how a 30 MB indexing run turns into
    system-wide reclaim pressure, and reclaim pressure is how `systemd-oomd` shoots a distiller that never asked for
    the memory. `posix_fadvise(..., DONTNEED)` is an advisory, is absent on some platforms and can be refused, and the
    read is the fact while the advice is a favour -- so every failure here is swallowed."""
    if nbytes <= 0:
        return
    try:
        os.posix_fadvise(fh.fileno(), int(off), int(nbytes), os.POSIX_FADV_DONTNEED)
    except (AttributeError, OSError):
        pass


def _aligned_data_start(header_end: int, kvs: dict, path: str) -> tuple:
    """The first byte of tensor data, the header's end rounded up to `general.alignment`, and the padding that took it there."""
    raw = kvs.get("general.alignment", DEFAULT_ALIGNMENT)
    try:
        alignment = int(raw)
    except (TypeError, ValueError):
        raise GgufSourceError("%s: general.alignment of %r is not a byte count" % (path, raw))
    if alignment <= 0 or alignment & (alignment - 1):
        raise GgufSourceError("%s: general.alignment of %d is not a positive power of two, so no tensor offset in this "
                              "file can be trusted" % (path, alignment))
    padding = (-int(header_end)) % alignment
    return int(header_end) + padding, alignment, padding


def parse_header(path: str) -> dict:
    """Version, tensor-info array and the KV facts a distiller needs. Payload bytes read: only the header's own."""
    with open(path, "rb") as fh:
        if fh.read(4) != GGUF_MAGIC:
            raise GgufSourceError("%s does not begin with GGUF" % path)
        raw = fh.read(4)
        if len(raw) != 4:
            raise GgufSourceError("%s has no version" % path)
        (version,) = struct.unpack("<I", raw)
        if version < 2:
            raw = fh.read(8)
            n_tensors, n_kv = struct.unpack("<II", raw)
        else:
            raw = fh.read(16)
            n_tensors, n_kv = struct.unpack("<QQ", raw)
        kvs: dict = {}
        for _ in range(n_kv):
            key = _read_string(fh)
            raw = fh.read(4)
            if len(raw) != 4:
                raise GgufSourceError("%s: metadata type ended short" % path)
            (type_id,) = struct.unpack("<I", raw)
            if type_id == 8:
                kvs[key] = _read_string(fh)
            elif type_id == 9:
                raw = fh.read(12)
                if len(raw) != 12:
                    raise GgufSourceError("%s: an array header ended short" % path)
                (elem, count) = struct.unpack("<IQ", raw)
                _skip_array_body(fh, elem, count)
                kvs[key] = {"elem_type": int(elem), "count": int(count)}
            elif type_id == 7:
                kvs[key] = struct.unpack("<?", fh.read(1))[0]
            elif type_id in KV_FMT:
                step = KV_STEP[type_id]
                body = fh.read(step)
                if len(body) != step:
                    raise GgufSourceError("%s: a %d-byte metadata value ended short" % (path, step))
                kvs[key] = struct.unpack(KV_FMT[type_id], body)[0]
            else:
                raise GgufSourceError("%s: metadata value type %d is not GGUF v3" % (path, type_id))
        tensors = []
        for _ in range(n_tensors):
            name = _read_string(fh)
            raw = fh.read(4)
            if len(raw) != 4:
                raise GgufSourceError("%s: %s has no dimension count" % (path, name))
            (n_dims,) = struct.unpack("<I", raw)
            raw = fh.read(8 * n_dims)
            if len(raw) != 8 * n_dims:
                raise GgufSourceError("%s: %s names %d dimensions and hands over %d bytes"
                                     % (path, name, n_dims, len(raw)))
            dims = list(struct.unpack("<%dQ" % n_dims, raw)) if n_dims else []
            raw = fh.read(12)
            if len(raw) != 12:
                raise GgufSourceError("%s: %s has no type and offset" % (path, name))
            (type_id,) = struct.unpack("<I", raw[:4])
            (offset,) = struct.unpack("<Q", raw[4:12])
            tensors.append({"name": name, "dims": dims, "type": int(type_id), "offset": int(offset)})
        header_end = int(fh.tell())
        _drop_cache(fh, 0, header_end)            # a header walk must not leave pages behind on the HDD
        data_start, alignment, padding = _aligned_data_start(header_end, kvs, path)
        return {"path": os.path.abspath(path), "version": int(version), "n_tensors": int(n_tensors),
                "n_kv": int(n_kv), "kvs": kvs, "tensors": tensors, "header_end": header_end,
                "alignment": int(alignment), "data_padding": int(padding), "data_start": int(data_start)}


def _skip_array_body(fh, elem: int, count: int) -> None:
    if elem == 8:
        for _ in range(count):
            _read_string(fh)
    elif elem == 9:
        for _ in range(count):
            _skip_value(fh, 9, 1)
    elif elem in KV_STEP:
        fh.seek(KV_STEP[elem] * count, os.SEEK_CUR)
    else:
        raise GgufSourceError("an array of element type %d cannot be stepped over at offset %d" % (elem, fh.tell()))


def shard_group(path: str) -> list:
    """Every shard of the model named by `path`, in order -- or a refusal. A half-model is not a model.

    A `-NNNNN-of-NNNNN` name is a promise the rest sit beside it, so this counts them: 7 of 7, or it says which are
    missing rather than quietly distilling from four."""
    base = os.path.abspath(path)
    one = _SHARD_RE.match(os.path.basename(base))
    if not one:
        if not os.path.isfile(base):
            raise GgufSourceError("no GGUF at %s" % path)
        return [base]
    # a directory listing and the same regular expression, never a shell pattern: a model name carries dots, hyphens
    # and braces, and an escaping bug in a pattern is a half-model read as a whole one
    directory = os.path.dirname(base)
    prefix, want = one.group(1), int(one.group(3))
    try:
        names = os.listdir(directory)
    except OSError as exc:
        raise GgufSourceError("%s cannot be listed to find the other %d shards: %s" % (directory, want, exc)) from exc
    hits = sorted(os.path.join(directory, name) for name in names
                  if _SHARD_RE.match(name) and _SHARD_RE.match(name).group(1) == prefix
                  and int(_SHARD_RE.match(name).group(3)) == want and os.path.isfile(os.path.join(directory, name)))
    hits = [os.path.abspath(h) for h in hits]
    if len(hits) != want:
        raise GgufSourceError("%s is shard %s-of-%d and %s holds %d of them"
                              % (os.path.basename(base), one.group(2), want, os.path.dirname(base), len(hits)))
    return hits


# ------------------------------------------------------------------ the decoders (ref_quant.cpp, statement for statement)
def _f16_at(raw: np.ndarray, offset: int) -> np.ndarray:
    """The two f16 bytes of every block, as float32 -- `ref::f16_to_f32` is plain IEEE, so numpy's half is it."""
    return raw[:, offset:offset + 2].copy().view(np.float16).reshape(-1).astype(np.float32)


# (16 groups, 16 values) -> byte index inside the 2-bit weight region. A 1-D index of 16 integers would answer
# with 16 columns, not 16 x 16, and the multiply below would silently broadcast against the wrong axis.
_QSEL16 = np.array([[(g // 8) * 32 + (g % 2) * 16 + l for l in range(16)] for g in range(16)], dtype=np.int64)
_SHIFTS16 = np.array([((g % 8) // 2) * 2 for g in range(16)], dtype=np.uint8)
_HMASK_INDEX = (np.arange(16) % 2)[:, None] * 16 + np.arange(16)[None, :]
_HMASK_BITS = np.array([(g // 8) * 4 + (g % 8) // 2 for g in range(16)], dtype=np.uint8)


def decode_q2_k(raw: np.ndarray) -> np.ndarray:
    """(blocks, 84) -> (blocks, 256) float32, exactly `ref_quant.cpp:307`'s walk.

    d and min are the f16 pair at 80 / 82; bytes 0..15 are the per-16-value scale nibbles; bytes 16..79 are the
    2-bit weights. Value group `g` (16 values, g = 0..15) takes scale byte `g`, q byte `(g//8)*32 + (g%2)*16`, and
    the shift `(g%8 // 2) * 2` -- which is what the reference's `is++` / `shift += 2` / `q += 32` mean.
    """
    d = _f16_at(raw, 80)[:, None]
    mn = _f16_at(raw, 82)[:, None]
    scales = raw[:, 0:16]
    qs = raw[:, 16:80][:, _QSEL16]
    qv = ((qs >> _SHIFTS16[None, :, None]) & 3).astype(np.float32)
    with np.errstate(invalid="ignore"):
        # a NaN scale is a NaN weight: the C++ reference propagates it silently, numpy wants to shout about it, and
        # the bytes -- not the warning -- are the fact.
        dl = d * (scales & 0xF).astype(np.float32)
        ml = mn * (scales >> 4).astype(np.float32)
        return dl[:, :, None] * qv - ml[:, :, None]


def q3_k_scales(raw: np.ndarray) -> np.ndarray:
    """(blocks,110) -> (blocks,16) int8: the 12 scale bytes unpacked the way `ref_quant.cpp:330-336` does."""
    blocks = int(raw.shape[0])
    pad = np.zeros((blocks, 16), dtype=np.uint8)
    pad[:, :12] = raw[:, 96:108]
    aux = pad.view(np.uint32)
    a0, a1, a2 = aux[:, 0].copy(), aux[:, 1].copy(), aux[:, 2].copy()
    kmask1 = np.uint32(0x03030303)
    kmask2 = np.uint32(0x0f0f0f0f)
    n0 = (a0 & kmask2) | ((a2 & kmask1) << 4)
    n1 = (a1 & kmask2) | (((a2 >> 2) & kmask1) << 4)
    n2 = ((a0 >> 4) & kmask2) | (((a2 >> 4) & kmask1) << 4)
    n3 = ((a1 >> 4) & kmask2) | (((a2 >> 6) & kmask1) << 4)
    return np.stack([n0, n1, n2, n3], axis=1).view(np.int8)


def decode_q3_k(raw: np.ndarray) -> np.ndarray:
    """(blocks,110) -> (blocks,256) float32, exactly `ref_quant.cpp:327`'s walk.

    hmask 0..31, weights 32..95, the 12 scale bytes at 96, d the f16 at 108. Value group `g` takes scale `g`, weight
    byte `(g//8)*32 + (g%2)*16`, shift `(g%8 // 2) * 2`, and one min bit: the reference's `m` starts at 1 and
    doubles once per `j` ACROSS both 128-value halves, so bit `(g//8)*4 + (g%8)//2` of hmask byte `(g%2)*16 + l`."""
    d = _f16_at(raw, 108)[:, None]
    scales = q3_k_scales(raw).astype(np.float32)
    qs = raw[:, 32:96][:, _QSEL16]
    qv = ((qs >> _SHIFTS16[None, :, None]) & 3).astype(np.float32)
    hm = raw[:, 0:32][:, _HMASK_INDEX]
    bit = (hm >> _HMASK_BITS[None, :, None]).astype(np.uint8) & 1
    sub = np.where(bit.astype(bool), np.float32(0.0), np.float32(4.0))
    with np.errstate(invalid="ignore"):
        dl = d * (scales - np.float32(32.0))
        return dl[:, :, None] * (qv - sub)


def decode_q4_0(raw: np.ndarray) -> np.ndarray:
    """(blocks,18) -> (blocks,32): d the f16 at 0, the two nibbles of a byte the low-then-high pair ggml writes."""
    d = _f16_at(raw, 0)[:, None]
    qs = raw[:, 2:18]
    lo = (qs & 0xF).astype(np.float32) - np.float32(8.0)
    hi = (qs >> 4).astype(np.float32) - np.float32(8.0)
    out = np.empty((int(raw.shape[0]), 32), dtype=np.float32)
    with np.errstate(invalid="ignore"):
        # ggml writes the low nibbles into y[0..15] and the high nibbles into y[16..31] -- NOT interleaved pairs.
        out[:, 0:16] = d * lo
        out[:, 16:32] = d * hi
    return out


def decode_q8_0(raw: np.ndarray) -> np.ndarray:
    """(blocks,34) -> (blocks,32): d the f16 at 0, then 32 int8 weights (`ref_quant.cpp:161`)."""
    d = _f16_at(raw, 0)[:, None]
    w = raw[:, 2:34].copy().view(np.int8)
    with np.errstate(invalid="ignore"):
        return w.astype(np.float32) * d


def decode_f32(raw: np.ndarray) -> np.ndarray:
    """(blocks,4) -> (blocks,1): nothing to undo."""
    return raw.copy().view(np.float32).reshape(int(raw.shape[0]), 1)


DECODERS = {0: decode_f32, 2: decode_q4_0, 8: decode_q8_0, 10: decode_q2_k, 11: decode_q3_k}


def decode_span(raw: np.ndarray, type_id: int) -> np.ndarray:
    """Native bytes of any whole number of blocks -> flat float32. A type with no decoder here is a refusal."""
    type_id = int(type_id)
    facts = DECODABLE.get(type_id)
    if facts is None:
        raise GgufSourceError("this module has no block decoder for type %d: it would have to guess the layout, and a "
                              "guessed layout is a wrong weight" % type_id)
    name, block_values, block_bytes = facts
    arr = np.ascontiguousarray(np.asarray(raw, dtype=np.uint8))
    if arr.ndim == 1:
        if arr.size % block_bytes:
            raise GgufSourceError("%d bytes is not a whole number of %s blocks (%d each)"
                                  % (arr.size, name, block_bytes))
        arr = arr.reshape(-1, block_bytes)
    if arr.ndim != 2 or arr.shape[1] != block_bytes:
        raise GgufSourceError("a %s block is %d bytes, and these are %s" % (name, block_bytes, tuple(arr.shape)))
    flat = DECODERS[type_id](arr).reshape(-1)
    if flat.size != int(arr.shape[0]) * block_values:
        raise GgufSourceError("a %s decode answered %d values for %d blocks" % (name, flat.size, arr.shape[0]))
    return flat.astype(np.float32, copy=False)


# ------------------------------------------------------------------ the source
class ExpertSource:
    """One split GGUF, indexed once, read expert by expert.

    `open()` costs a header per shard and nothing else -- measured on the 282.8 GiB DeepSeek: 7 headers, 1,043
    tensors, and no byte of the 103 GiB `per_layer_token_embd.weight`.  From then on `read_expert(layer, expert)`
    seeks and reads the three slices it needs (about 3.7 MiB per tensor where the type is `Q2_K`, 4.8 MiB at `Q3_K`)
    and decodes them, so a peak stays at the size of one expert rather than one model."""

    def __init__(self, shard_paths: Sequence[str], *, headers: Sequence[dict] | None = None):
        self.shards: list = []
        self.index: dict = {}
        opened = headers if headers is not None else [parse_header(p) for p in shard_paths]
        for head in opened:
            size = os.path.getsize(head["path"])
            if size < head["data_start"]:
                raise GgufSourceError("%s is %d bytes, less than its own data start at %d"
                                      % (head["path"], size, head["data_start"]))
            if self.shards and int(head["alignment"]) != int(self.shards[0]["alignment"]):
                raise GgufSourceError("%s pads its data to %d bytes where %s pads to %d: one split must agree on where "
                                      "its tensors start" % (head["path"], head["alignment"], self.shards[0]["path"],
                                                             self.shards[0]["alignment"]))
            self.shards.append({"path": head["path"], "size": int(size), "data_start": int(head["data_start"]),
                                "alignment": int(head["alignment"]), "kvs": head["kvs"], "tensors": {},
                                "n_tensors": int(head["n_tensors"])})
            shard = self.shards[-1]
            span = []
            for t in head["tensors"]:
                facts = self._tensor_facts(t, shard)
                shard["tensors"][t["name"]] = facts
                if t["name"] in self.index:
                    raise GgufSourceError("%s is in two shards (%s and %s)"
                                          % (t["name"], self.index[t["name"]][0]["path"], shard["path"]))
                self.index[t["name"]] = (shard, facts)
                span.append((facts["offset"], facts["nbytes"], t["name"]))
            self._refuse_overlaps(shard["path"], span)
        self.kvs = dict()
        for shard in self.shards:                       # shard 1 carries the model; the rest carry only `split.*`
            for key, value in shard["kvs"].items():
                self.kvs.setdefault(key, value)
        self.arch = str(self.kvs.get("general.architecture") or "")
        self._handles: dict = {}

    # ---------------------------------------------------------------- geometry of one tensor
    @staticmethod
    def _tensor_facts(info: dict, shard: dict) -> dict:
        dims = [int(v) for v in info["dims"]]
        type_id = int(info["type"])
        facts = {"name": info["name"], "dims": dims, "type": type_id, "offset": int(info["offset"]),
                 "shard": shard["path"]}
        nelements = 1
        for d in dims:
            if d <= 0:
                raise GgufSourceError("%s: a dimension of %d is not a shape" % (info["name"], d))
            nelements *= d
        if nelements % 1:
            raise GgufSourceError("%s: no elements" % info["name"])
        if type_id in DECODABLE:
            _name, blck, bbytes = DECODABLE[type_id]
            facts["block_elems"] = int(blck)
            facts["block_bytes"] = int(bbytes)
            if dims and dims[0] % blck:
                raise GgufSourceError("%s: a %s row is %d values, which is not a whole number of %d-value blocks"
                                      % (info["name"], _name, dims[0], blck))
            row_bytes = (dims[0] // blck) * bbytes if dims else 0
            nbytes = (nelements // blck) * bbytes
            if nelements % blck:
                raise GgufSourceError("%s: %d values is not a whole number of %s blocks"
                                      % (info["name"], nelements, _name))
            facts["row_bytes"] = int(row_bytes)
            facts["nbytes"] = int(nbytes)
        else:
            facts["nbytes"] = None                     # a type this module cannot price: indexed, never read
        facts["end"] = (facts["offset"] + int(facts["nbytes"])) if facts["nbytes"] is not None else None
        if facts["end"] is not None and facts["end"] > shard["size"] - shard["data_start"]:
            raise GgufSourceError("%s of %s ends at %d, past the %d bytes this shard has after its header"
                                  % (info["name"], os.path.basename(shard["path"]), facts["end"],
                                     shard["size"] - shard["data_start"]))
        return facts

    @staticmethod
    def _refuse_overlaps(path: str, spans: Iterable[tuple]) -> None:
        rows = sorted([(a, a + n, name) for a, n, name in spans if n], key=lambda row: row[0])
        for prev, nxt in zip(rows, rows[1:]):
            if prev[1] > nxt[0]:
                raise GgufSourceError("%s: %s and %s claim overlapping bytes (%d..%d and %d)"
                                      % (os.path.basename(path), prev[2], nxt[2], prev[0], prev[1], nxt[0]))

    # ---------------------------------------------------------------- what the file says it holds
    def expert_layer_report(self, layer: int) -> dict:
        """The three routed tensors of one layer, as facts -- plus whether this module could ever read them."""
        prefix = "blk.%d." % int(layer)
        out = {"layer": int(layer), "ok": False, "why": "", "types": {}, "names": {}}
        found = {}
        for tail in (GU_TENSOR, UP_TENSOR, DN_TENSOR):
            key = prefix + tail
            if key not in self.index:
                out["why"] = "%s is not in this model" % key
                return out
            found[tail] = self.index[key]
        gate_s, gate = found[GU_TENSOR]
        up_s, up = found[UP_TENSOR]
        dn_s, dn = found[DN_TENSOR]
        if up["dims"] != gate["dims"]:
            out["why"] = ("ffn_up_exps is %s where ffn_gate_exps is %s" % (up["dims"], gate["dims"]))
            return out
        if len(gate["dims"]) != 3 or len(dn["dims"]) != 3:
            out["why"] = ("the routed tensors are %d- and %d-dimensional; an expert needs "
                          "[gu_in, ff, n_expert] and [ff, dn_out, n_expert]" % (len(gate["dims"]), len(dn["dims"])))
            return out
        gu_in, ff_width, n_experts = gate["dims"]
        dn_ff, dn_out, dn_experts = dn["dims"]
        if dn_ff != ff_width or dn_experts != n_experts:
            out["why"] = ("ffn_down_exps is %s, which does not share the gate's FF width or expert count (%s)"
                          % (dn["dims"], gate["dims"]))
            return out
        out["names"] = {GU_TENSOR: gate_s["path"], UP_TENSOR: up_s["path"], DN_TENSOR: dn_s["path"]}
        out["types"] = {GU_TENSOR: int(gate["type"]), UP_TENSOR: int(up["type"]), DN_TENSOR: int(dn["type"])}
        out["gu_in"], out["ff_width"], out["dn_out"], out["n_experts"] = gu_in, ff_width, dn_out, n_experts
        out["gu_type_name"] = DECODABLE.get(int(gate["type"]), ("type %d" % int(gate["type"]),))[0]
        out["dn_type_name"] = DECODABLE.get(int(dn["type"]), ("type %d" % int(dn["type"]),))[0]
        undecodable = sorted({out["types"][t] for t in (GU_TENSOR, UP_TENSOR, DN_TENSOR)
                              if out["types"][t] not in DECODERS})
        if undecodable:
            out["why"] = ("this module has no block decoder for type(s) %s, so layer %d stays unread"
                          % (", ".join(str(t) for t in undecodable), layer))
            return out
        out["gu_e_stride"] = int((gu_in * ff_width) // DECODABLE[int(gate["type"])][1]
                                 * DECODABLE[int(gate["type"])][2])
        out["dn_e_stride"] = int((ff_width * dn_out) // DECODABLE[int(dn["type"])][1]
                                 * DECODABLE[int(dn["type"])][2])
        out["slice_bytes"] = {"gate": out["gu_e_stride"], "up": out["gu_e_stride"], "down": out["dn_e_stride"]}
        out["ok"] = True
        return out

    def expert_layers(self) -> list:
        """Every layer the file holds as a routed expert, with its types and whether this module can read it."""
        layers = set()
        for name in self.index:
            match = re.match(r"^blk\.(\d+)\.ffn_gate_exps\.weight$", name)
            if match:
                layers.add(int(match.group(1)))
        return [self.expert_layer_report(layer) for layer in sorted(layers)]

    def ready_expert_layers(self) -> list:
        return [row for row in self.expert_layers() if row["ok"]]

    # ---------------------------------------------------------------- the reads
    def _handle(self, path: str):
        fh = self._handles.get(path)
        if fh is None:
            fh = open(path, "rb")
            self._handles[path] = fh
        return fh

    def read_tensor_slice(self, name: str, expert: int) -> dict:
        """One expert's bytes of one tensor: a seek, one read, and the bounds that prove both were legal."""
        shard, facts = self._tensor(name)
        if facts["nbytes"] is None:
            raise GgufSourceError("%s is a type this module cannot price, so no slice of it can be asked for" % name)
        if len(facts["dims"]) < 2:
            raise GgufSourceError("%s is not sliced by expert (it is %s)" % (name, facts["dims"]))
        n_experts = int(facts["dims"][-1])
        values_per_expert = int(np.prod([int(d) for d in facts["dims"][:-1]], dtype=np.int64))
        stride = (values_per_expert // int(facts["block_elems"])) * int(facts["block_bytes"])
        e = int(expert)
        if e < 0 or e >= n_experts:
            raise GgufSourceError("%s holds %d experts, so expert %d has no bytes" % (name, n_experts, e))
        start = e * stride
        if start + stride > facts["nbytes"]:
            raise GgufSourceError("%s's expert %d would read %d..%d of %d bytes"
                                  % (name, e, start, start + stride, facts["nbytes"]))
        # a tensor's bytes begin at the shard's aligned data start PLUS the offset this tensor was given in the info
        # array. There are hundreds of tensors per shard here, so a reader that drops that offset reads the neighbour:
        # right number of bytes, right block size, a decode that answers, and every value wrong.
        base = int(shard["data_start"]) + int(facts["offset"])
        if base + start + stride > int(shard["size"]):
            raise GgufSourceError("%s's expert %d would read to %d, and %s is only %d bytes"
                                  % (name, e, base + start + stride, os.path.basename(shard["path"]), shard["size"]))
        fh = self._handle(shard["path"])
        fh.seek(base + start)
        t0 = time.monotonic()
        raw = fh.read(stride)
        ms = (time.monotonic() - t0) * 1000.0
        if len(raw) != stride:
            raise GgufSourceError("%s: asked %s for %d bytes of expert %d and the file answered %d"
                                  % (name, os.path.basename(shard["path"]), stride, e, len(raw)))
        _drop_cache(fh, base + start, int(stride))                  # the slice is in hand; the cache can have it back
        return {"name": name, "expert": e, "bytes": int(stride), "raw": np.frombuffer(raw, dtype=np.uint8),
                "shard": shard["path"], "file_offset": int(base + start), "read_ms": round(ms, 3),
                "tensor_offset": int(facts["offset"]), "type": int(facts["type"]), "n_experts": n_experts}

    def _tensor(self, name: str):
        found = self.index.get(name)
        if not found:
            raise GgufSourceError("%s is not in this model" % name)
        return found

    def read_expert(self, layer: int, expert: int) -> dict:
        """One expert as float32: gate and up `(ff_width, gu_in)`, down `(dn_out, ff_width)`.

        The shapes are the ones `tools/l3_cow_pack.py:231 pack()` asks for, which is the whole point: a DeepSeek
        expert arrives at the packer in the same shape an Illustrious fork's does, after
        `tools/swiglu_project_compress.py` has changed its size.
        """
        report = self.expert_layer_report(layer)
        if not report["ok"]:
            raise GgufSourceError("layer %d cannot be read as an expert: %s" % (layer, report["why"]))
        prefix = "blk.%d." % int(layer)
        gu_in, ff_width, dn_out = report["gu_in"], report["ff_width"], report["dn_out"]
        out = {"layer": int(layer), "expert": int(expert), "reads": {}, "ms": 0.0}
        matrices = {}
        for tail, shape in ((GU_TENSOR, (ff_width, gu_in)), (UP_TENSOR, (ff_width, gu_in)),
                            (DN_TENSOR, (dn_out, ff_width))):
            got = self.read_tensor_slice(prefix + tail, expert)
            flat = decode_span(got["raw"], got["type"])
            if flat.size != int(np.prod(shape)):
                raise GgufSourceError("%s expert %d decoded to %d values, which is not %s"
                                      % (got["name"], expert, flat.size, tuple(shape)))
            matrices[tail] = flat.reshape(shape)
            out["reads"][tail] = {"bytes": got["bytes"], "ms": got["read_ms"], "type": got["type"],
                                  "file_offset": got["file_offset"], "shape": list(shape)}
            out["ms"] += got["read_ms"]
        for tail, matrix in matrices.items():
            if not np.all(np.isfinite(matrix)):
                bad = int(np.count_nonzero(~np.isfinite(matrix)))
                raise GgufSourceError("%s of layer %d expert %d decoded with %d non-finite values"
                                      % (tail, layer, expert, bad))
        out["gate"] = matrices[GU_TENSOR]
        out["up"] = matrices[UP_TENSOR]
        out["down"] = matrices[DN_TENSOR]
        out["gu_in"], out["ff_width"], out["dn_out"] = gu_in, ff_width, dn_out
        return out

    def close(self) -> None:
        for fh in self._handles.values():
            try:
                fh.close()
            except OSError:
                pass
        self._handles = {}

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()
        return False


def open_source(path: str, *, shards: Sequence[str] | None = None) -> ExpertSource:
    """Index every shard of the model at `path` (or exactly the `shards` named) and hand back a reader."""
    group = list(shards) if shards else shard_group(path)
    if not group:
        raise GgufSourceError("no shard to read for %s" % path)
    return ExpertSource(group)


# ------------------------------------------------------------------ the CLI: what an operator asks without writing a script
def _cli(argv: list) -> int:
    import argparse
    ap = argparse.ArgumentParser(prog="tools/gguf_expert_source.py",
                                 description="index a split GGUF and read one routed expert, read-only")
    ap.add_argument("--model", required=True, help="one shard of the model (its -N-of-M siblings must be beside it)")
    ap.add_argument("--list", action="store_true", help="answer the shard index and every routed expert layer")
    ap.add_argument("--layer", type=int)
    ap.add_argument("--expert", type=int)
    ap.add_argument("--dump-dir", help="write the three float32 matrices here (optional; a scratch a caller owns)")
    ap.add_argument("--json", action="store_true", default=True)
    args = ap.parse_args(argv)

    t0 = time.monotonic()
    source = open_source(args.model)
    index_ms = (time.monotonic() - t0) * 1000.0
    doc = {"step": "o3b.gguf_expert_source", "model": os.path.abspath(args.model), "architecture": source.arch,
           "shards": [{"path": s["path"], "bytes": s["size"], "data_start": s["data_start"],
                       "n_tensors": s["n_tensors"]} for s in source.shards],
           "index_ms": round(index_ms, 3),
           "dims": {"embedding_length": source.kvs.get("%s.embedding_length" % source.arch),
                    "expert_feed_forward_length": source.kvs.get("%s.expert_feed_forward_length" % source.arch),
                    "expert_count": source.kvs.get("%s.expert_count" % source.arch),
                    "block_count": source.kvs.get("%s.block_count" % source.arch)},
           "bytes_read_for_index": None, "network_calls": 0, "writes": 0}
    layers = source.expert_layers()
    kinds: dict = {}
    for row in layers:
        for tail, type_id in row["types"].items():
            kinds.setdefault((tail.split(".")[0], int(type_id)), 0)
            kinds[(tail.split(".")[0], int(type_id))] += 1
    doc["expert_layers"] = len(layers)
    doc["expert_layers_ready"] = sum(1 for row in layers if row["ok"])
    doc["expert_type_census"] = ["%s type %d x %d" % (tail, type_id, n)
                                 for (tail, type_id), n in sorted(kinds.items())]
    doc["unreadable_layers"] = [{"layer": row["layer"], "why": row["why"]} for row in layers if not row["ok"]]
    if args.layer is not None:
        if args.expert is None:
            raise SystemExit("--expert is asked for with --layer")
        got = source.read_expert(args.layer, args.expert)
        row = {"gate": got["gate"], "up": got["up"], "down": got["down"]}
        doc["expert"] = {"layer": got["layer"], "expert": got["expert"], "reads": got["reads"],
                         "read_ms": round(got["ms"], 3), "nonfinite": 0,
                         "shapes": {k: list(v.shape) for k, v in row.items()},
                         "finiteness": {k: bool(np.all(np.isfinite(v))) for k, v in row.items()}}
        if args.dump_dir:
            os.makedirs(args.dump_dir, exist_ok=True)
            doc["dumped"] = {}
            for key, matrix in row.items():
                target = os.path.join(args.dump_dir, "layer%02d_expert%04d_%s_f32.bin"
                                      % (int(args.layer), int(args.expert), key))
                matrix.astype(np.float32).tofile(target)
                doc["dumped"][key] = {"path": os.path.abspath(target), "bytes": int(matrix.size) * 4}
        else:
            doc["dumped"] = None
        source.close()
    print(json.dumps(doc, ensure_ascii=False, indent=1, sort_keys=True, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(_cli(sys.argv[1:]))
