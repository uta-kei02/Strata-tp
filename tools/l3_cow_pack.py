#!/usr/bin/env python3
"""Step 8z Phase O2-b: the one call an external distiller uses to land a float32 expert on a CoW seat.

Phase O2 gave the engine a copy-on-write revision shelf (`engine/src/split/src/l3_cow.hpp`) and the door to fill it
(`POST /v1/l3/cow`, `terminal/serve/server.py:10642`). What sat between a distiller and that door was arithmetic: the
shelf takes a manifest and a blob whose lengths, quantization type and checksums must match the card's own row, and a
fork's SwiGLU (Phase O3-A) or a projection-compressed DeepSeek expert (Phase O3-B) knows float32 matrices. The
arithmetic lives in one place - `engine/src/split/src/l3_cow_pack.hpp`, built as `split_l3_cow_pack` - and this module
is its Python face, so both distillers call the same contract:

    pack(gate, up, down, layer=7, expert=100, gu_in=2560, ff_width=640, dn_out=2560,
         gu_type=22, dn_type=20, n_cards=2, manifest_path=..., blob_path=...)
        -> {"ok": True, "rows": [{"card":0,"layer":7,"expert":100,"gu_bytes":524800,"dn_bytes":460800,
                                  "gu_crc":..., "dn_crc":...}, {...card 1...}], "blob_bytes": ..., ...}
    install(manifest_path, blob_path, base_url="http://127.0.0.1:8010")   # POST /v1/l3/cow action=install
    status(base_url=...)            # a poll: ceiling_mib / pinned_mib / rows / gen / storage
    revert(row="0:7:100", base_url=...)   /   revert_all(base_url=...)

Everything is fail-closed and leaves nothing behind: the float32 inputs are checked (dtype, shape, finite) before the
packer is called, the packer's own refusal is turned into a `CowPackError` with its sentence, and the manifest and blob
are written to a temporary name and `os.replace`d into place only once the packer said `PACK ok=1`. A caller that asks
for `expect_gu_bytes` / `expect_dn_bytes` gets them compared against the manifest, because a row that is one byte off
is a seat the card cannot hold.

The HTTP side keeps the server's own three answers apart, since they mean three different things to a growth loop:

    200  {"ok": True, ...}                                   the change landed (rows / gen / pinned_mib)
    409  model_busy      "not a quiet boundary ..."          a lease is still out: retryable, nothing moved
    400  invalid_request "FNX_L3_COW_MIB ... 0 is the switch being off"  this run has no such door: not retryable
    503  server_error    the engine's own refusal (a full ceiling, a torn payload) with the ledger columns in the body

`CowApiError` carries all of it (`status` / `code` / `message` / `retryable` / `unavailable` / `result`); pass
`raise_on_error=False` to get the dict back instead of an exception.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
import urllib.error
import urllib.request
from typing import Iterable, Sequence

# the packer's own type table (engine/src/split/src/l3_cow_pack.hpp:94), kept here only for the checks a caller asks
# for before a byte is written: values-per-block and bytes-per-block are what an expected length is computed from
TYPE_FACTS = {
    0:  ("F32", 1, 4),
    2:  ("Q4_0", 32, 18),
    3:  ("Q4_1", 32, 20),
    6:  ("Q5_0", 32, 22),
    7:  ("Q5_1", 32, 24),
    8:  ("Q8_0", 32, 34),
    9:  ("Q8_1", 32, 36),
    10: ("Q2_K", 256, 84),
    11: ("Q3_K", 256, 110),
    12: ("Q4_K", 256, 144),
    13: ("Q5_K", 256, 176),
    14: ("Q6_K", 256, 210),
    18: ("IQ3_XXS", 256, 98),
    20: ("IQ4_NL", 32, 18),
    21: ("IQ3_S", 256, 110),
    22: ("IQ2_S", 256, 82),
    23: ("IQ4_XS", 256, 136),
    30: ("BF16", 1, 2),
    42: ("Q2_0", 64, 18),
}
# the types with a float32 encoder on the desk side. Everything else the loader knows travels as pass_through.
BAKEABLE = {0, 2, 8, 18, 20, 21, 22, 23, 42}

# the mother ship, for the defaults: gu_in 2560 / n_ff 640 / dn_out 2560 (native_experts.txt's header, and the blob
# byte counts it answers: (18,20) 1,254,400 + 921,600 = 2,176,000, (22,20) 1,049,600 + 921,600 = 1,971,200)
MOTHER_SHIP = {"gu_in": 2560, "ff_width": 640, "dn_out": 2560, "n_cards": 2}


class CowPackError(RuntimeError):
    """A local refusal: the inputs, the packer, or the files. Nothing was written."""


class PackerNotFound(CowPackError):
    """No `split_l3_cow_pack` binary was found, and building it was not asked for."""


class CowApiError(RuntimeError):
    """The server answered, and the answer was not a landing. `result` carries the body it sent."""

    def __init__(self, message: str, *, status: int = 0, code: str = "", result: dict | None = None):
        super().__init__(message)
        self.status = status
        self.code = code
        self.message = message
        self.result = result or {}
        self.retryable = bool(self.result.get("retryable", status == 409))
        self.unavailable = bool(self.result.get("unavailable", False))


def repo_root() -> str:
    return os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def blocks_of(n_values: int, block: int) -> int:
    return (int(n_values) + int(block) - 1) // int(block)


def default_slices(ff_width: int, n_cards: int) -> list[tuple[int, int]]:
    """`n_cards` parts of the FF width cut at a 32-value boundary, remainder to the earliest cards -- the same cut
    `l3_cow_pack_main.cpp`'s `default_slices()` and `src/model.cpp` make."""
    blocks = int(ff_width) // 32
    each = blocks // int(n_cards)
    out, at = [], 0
    for c in range(int(n_cards)):
        take = each + (1 if c < blocks % int(n_cards) else 0)
        f0, f1 = at * 32, (at + take) * 32
        at += take
        out.append((f0, f1))
    return out


def expected_row_bytes(gu_in: int, ff_width: int, dn_out: int, gu_type: int, dn_type: int,
                       ff0: int = 0, ff1: int | None = None) -> dict:
    """One card's revised row, in bytes, as `l3_cow_pack.hpp:164 row_sizes()` computes it. Raises with the rule broken,
    including the loader's own: a down tensor is cut by 32-value blocks (`expert_fill.hpp:187`), so a down type whose
    block is not 32 values (Q2_0's 64 among them) has no named slice yet."""
    for name, v in (("gu_in", gu_in), ("ff_width", ff_width), ("dn_out", dn_out)):
        if int(v) <= 0:
            raise CowPackError(f"{name} is not a positive width")
    if ff1 is None:
        ff1 = int(ff_width)
    ff0, ff1 = int(ff0), int(ff1)
    if ff0 % 32 or ff1 % 32 or ff1 <= ff0:
        raise CowPackError("this card's FF slice is not whole 32-value blocks")
    if ff1 > int(ff_width):
        raise CowPackError("this card's FF slice runs past the FF width")
    if int(ff_width) % 32:
        raise CowPackError("the FF width is not a whole number of 32-value blocks")
    for kind, t in (("gu_type", gu_type), ("dn_type", dn_type)):
        if int(t) not in TYPE_FACTS:
            raise CowPackError(f"{kind} {t} is not one this packer has a block for")
    gu_name, gu_block, gu_bytes = TYPE_FACTS[int(gu_type)]
    dn_name, dn_block, dn_bytes = TYPE_FACTS[int(dn_type)]
    if dn_block != 32:
        raise CowPackError(f"the down tensor is not cut by 32-value blocks, so no card's slice of it can be named "
                           f"(dn_type {dn_name} blocks at {dn_block} values)")
    if int(gu_in) % gu_block:
        raise CowPackError(f"a gate row is not a whole number of gate blocks (gu_in {gu_in} vs {gu_name})")
    gu_row_bytes = blocks_of(gu_in, gu_block) * gu_bytes
    rows = ff1 - ff0
    gs = 2 * rows * gu_row_bytes
    rb_dn = blocks_of(rows, 32) * dn_bytes
    ds = int(dn_out) * rb_dn
    # what the producer has to hand over: ONE expert's whole matrices. In `bake` they are float32 of shape
    # (ff_width, gu_in) and (dn_out, ff_width); in `pass_through` they are the model's own native bytes, whose length
    # is one gate row of blocks times ff_width rows -- the same two strides src/l3_cow_pack.hpp:164 (row_sizes)
    # l3_cow_pack_main.cpp:202-206 check the input files against, stated once here so a caller can price its own call.
    return {"gu_name": gu_name, "dn_name": dn_name, "ff0": ff0, "ff1": ff1,
            "gu_row_bytes": gu_row_bytes, "gs": gs, "rb_dn": rb_dn, "ds": ds,
            "gate_bytes": int(ff_width) * gu_row_bytes, "up_bytes": int(ff_width) * gu_row_bytes,
            "down_bytes": int(dn_out) * blocks_of(ff_width, 32) * dn_bytes,
            "gate_f32_shape": (int(ff_width), int(gu_in)), "down_f32_shape": (int(dn_out), int(ff_width))}


# ------------------------------------------------------------------ the packer binary
def find_packer(packer: str | None = None) -> str:
    """Where the desk packer is: an explicit path, `STRATA_L3_COW_PACK`, or the build directories, in that order.
    `build_sm75` is configured with `STRATA_BUILD_TESTS=OFF`, so the target may simply not be built -- the message
    says how to build it rather than guessing."""
    for cand in (packer, os.environ.get("STRATA_L3_COW_PACK"),
                 os.path.join(repo_root(), "build_sm75", "src", "split", "split_l3_cow_pack"),
                 os.path.join(repo_root(), "build", "src", "split", "split_l3_cow_pack")):
        if cand and os.path.isfile(cand) and os.access(cand, os.X_OK):
            return os.path.abspath(cand)
    raise PackerNotFound(
        "no split_l3_cow_pack binary: build it with `ninja -C build_sm75 split_l3_cow_pack` (a tree configured with "
        "STRATA_BUILD_TESTS=ON), or pass build_packer=True / packer=<path> / STRATA_L3_COW_PACK=<path>")


def build_packer(out: str | None = None, *, nice: int = 19) -> str:
    """Compile the desk packer straight out of the tree, the way `engine/src/split/CMakeLists.txt:286-291` does it
    (same flags, `-ffp-contract=off` for act_ref.cpp's bit-for-bit claim). One process, no parallelism."""
    root = repo_root()
    sp = os.path.join(root, "engine", "src", "split")
    target = os.path.abspath(out or os.path.join(root, "build_sm75", "src", "split", "split_l3_cow_pack"))
    os.makedirs(os.path.dirname(target), exist_ok=True)
    cmd = ["g++", "-std=c++17", "-O2", "-pthread", "-ffp-contract=off", "-DFNX_NCARD=2", "-DFNX_27B=0",
           "-I", os.path.join(sp, "src"), "-I", os.path.join(sp, "tools"), "-I", os.path.join(root, "engine", "include")]
    if shutil.which("nice"):
        cmd = ["nice", "-n", str(int(nice))] + cmd
    cmd += [os.path.join(sp, "tools", "l3_cow_pack_main.cpp"), os.path.join(sp, "..", "quant", "act_ref.cpp"),
            "-o", target]
    try:
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=3600)
    except (OSError, subprocess.TimeoutExpired) as e:
        raise CowPackError(f"the packer build could not run: {e}") from e
    if res.returncode != 0:
        raise CowPackError("the packer build failed: " + (res.stderr or res.stdout or "no output")[-1200:])
    if not os.path.isfile(target):
        raise CowPackError(f"the packer build wrote no binary at {target}")
    return target


# ------------------------------------------------------------------ pack
def _check_bytes(arr, n_bytes: int, what: str):
    """A `pass_through` matrix is the model's own quantized blocks: opaque, so the only honest check is that it is
    exactly the number of bytes src/l3_cow_pack_main.cpp:208 will demand. Any dtype whose size says so is fine -- a
    caller that reads a GGUF tensor into uint8 and one that views it as float32 hand over the same tensor."""
    nbytes = int(getattr(arr, "nbytes", 0)) if hasattr(arr, "nbytes") else len(bytes(arr))
    if nbytes != int(n_bytes):
        raise CowPackError(f"{what} is {nbytes} bytes and {int(n_bytes)} of native blocks were promised")
    return arr


def _check_matrix(arr, shape: Sequence[int], what: str):
    import numpy as np
    if arr is None:
        raise CowPackError(f"{what} is missing")
    a = np.asarray(arr)
    if a.dtype != np.float32:
        raise CowPackError(f"{what} must be float32 little-endian, got {a.dtype}")
    if tuple(a.shape) != tuple(shape):
        raise CowPackError(f"{what} is shape {tuple(a.shape)} and {list(shape)} were promised")
    if not a.flags["C_CONTIGUOUS"]:
        raise CowPackError(f"{what} is not C-contiguous")
    if not bool(np.isfinite(a).all()):
        bad = int((~np.isfinite(a)).sum())
        raise CowPackError(f"{what} holds {bad} NaN or infinite weight(s)")
    return a


def pack(gate, up, down, *, layer: int, expert, gu_in: int = MOTHER_SHIP["gu_in"],
         ff_width: int = MOTHER_SHIP["ff_width"], dn_out: int = MOTHER_SHIP["dn_out"],
         gu_type: int, dn_type: int, n_cards: int = MOTHER_SHIP["n_cards"],
         slices: Iterable[tuple[int, int]] | None = None, mode: str = "bake",
         manifest_path: str, blob_path: str, packer: str | None = None, build_if_missing: bool = False,
         expect_gu_bytes: int | None = None, expect_dn_bytes: int | None = None,
         timeout_s: float = 3600.0) -> dict:
    """Quantize (or carry) one expert into the two files `POST /v1/l3/cow action=install` takes.

    `gate` / `up` are ONE expert's float32 `(ff_width, gu_in)` matrices (native blocks of `gu_type` for
    `mode="pass_through"`) and `down` is its `(dn_out, ff_width)`; `expert` is one id, because that is the unit a
    distiller works in and the unit the memory budget is stated in. The rows still land card-major in the blob, as
    `install` reads it. The manifest and the blob appear at the named paths only when the packer said ok; anything
    else raises `CowPackError` and leaves neither behind.
    """
    import numpy as np
    if mode not in ("bake", "pass_through"):
        raise CowPackError('mode is "bake" or "pass_through"')
    if mode == "bake" and (int(gu_type) not in BAKEABLE or int(dn_type) not in BAKEABLE):
        raise CowPackError(f'mode="bake" has no float32 encoder for '
                           f"{[t for t in (gu_type, dn_type) if t not in BAKEABLE]}: pass the bytes with "
                           f'mode="pass_through"')
    for name, path in (("manifest_path", manifest_path), ("blob_path", blob_path)):
        if not path:
            raise CowPackError(f"{name} is required")
        if any(ch.isspace() for ch in str(path)):
            raise CowPackError(f"{name} holds a space, and the engine's control line is cut on spaces")
    gu_in, ff_width, dn_out, n_cards = int(gu_in), int(ff_width), int(dn_out), int(n_cards)
    native = mode == "pass_through"
    gu_name, gu_block, gu_bytes = TYPE_FACTS[int(gu_type)]
    dn_name, dn_block, dn_bytes = TYPE_FACTS[int(dn_type)]

    try:
        expert_id = int(expert)
    except (TypeError, ValueError):
        raise CowPackError("expert is ONE expert id: a distiller packs one expert at a time, which is also what"
                           " keeps the float32 matrices small") from None
    experts = [expert_id]
    parts = default_slices(ff_width, n_cards) if slices is None else [(int(a), int(b)) for a, b in slices]
    if len(parts) != n_cards or any(b <= a for a, b in parts):
        raise CowPackError(f"the tier needs {n_cards} non-empty FF slices")
    # priced first, because the input matrices are checked against THESE strides and not against a guess at them
    want_gu = expected_row_bytes(gu_in, ff_width, dn_out, gu_type, dn_type, *parts[0])
    for f0, f1 in parts[1:]:
        other = expected_row_bytes(gu_in, ff_width, dn_out, gu_type, dn_type, f0, f1)
        if (other["gs"], other["ds"]) != (want_gu["gs"], want_gu["ds"]):
            raise CowPackError("the cards' slices price different rows, and one manifest cannot say two answers")

    if native:
        g = _check_bytes(gate, want_gu["gate_bytes"], "gate")
        u = _check_bytes(up, want_gu["up_bytes"], "up")
        d = _check_bytes(down, want_gu["down_bytes"], "down")
    else:
        g = _check_matrix(gate, (ff_width, gu_in), "gate")
        u = _check_matrix(up, (ff_width, gu_in), "up")
        d = _check_matrix(down, (dn_out, ff_width), "down")

    if packer is None:
        try:
            packer = find_packer()
        except PackerNotFound:
            if not build_if_missing:
                raise
            packer = build_packer()

    words = [f"mode={mode}", f"gu_in={gu_in}", f"ff_width={ff_width}", f"dn_out={dn_out}",
             f"gu_type={int(gu_type)}", f"dn_type={int(dn_type)}", f"ncard={n_cards}",
             "experts=1", f"layer={int(layer)}",
             "expert=" + ",".join(str(e) for e in experts)]
    for c, (f0, f1) in enumerate(parts):
        words.append(f"slice={c}:{f0}:{f1}")

    tmpdir = tempfile.mkdtemp(prefix="l3cowpack.", dir=os.path.dirname(os.path.abspath(manifest_path)) or ".")
    try:
        def put(name: str, arr) -> str:
            p = os.path.join(tmpdir, name)
            np.ascontiguousarray(arr).tofile(p)
            return p
        gp, upp, dp = put("gate.bin", g), put("up.bin", u), put("down.bin", d)
        man = os.path.join(tmpdir, "manifest.txt")
        blob = os.path.join(tmpdir, "blob.bin")
        words += [f"gate={gp}", f"up={upp}", f"down={dp}", f"manifest={man}", f"blob={blob}"]
        try:
            res = subprocess.run([packer] + words, capture_output=True, text=True, timeout=timeout_s)
        except (OSError, subprocess.TimeoutExpired) as e:
            raise CowPackError(f"the packer could not run: {e}") from e
        out = (res.stdout or "") + (res.stderr or "")
        parsed = _parse_pack_lines(out)
        if res.returncode != 0 or not parsed.get("ok"):
            why = parsed.get("why") or out.strip()[-400:] or f"exit {res.returncode}"
            raise CowPackError(f"the packer refused: {why}")
        rows = parsed["rows"]
        if len(rows) != n_cards * len(experts):
            raise CowPackError(f"the packer wrote {len(rows)} rows and {n_cards * len(experts)} were promised")
        if expect_gu_bytes is not None or expect_dn_bytes is not None:
            for r in rows:
                if expect_gu_bytes is not None and r["gu_bytes"] != int(expect_gu_bytes):
                    raise CowPackError(f"card {r['card']} expert {r['expert']} carries {r['gu_bytes']} gate|up bytes"
                                       f" and {int(expect_gu_bytes)} were promised")
                if expect_dn_bytes is not None and r["dn_bytes"] != int(expect_dn_bytes):
                    raise CowPackError(f"card {r['card']} expert {r['expert']} carries {r['dn_bytes']} down bytes"
                                       f" and {int(expect_dn_bytes)} were promised")
        for src, dst in ((man, manifest_path), (blob, blob_path)):
            blob_bytes = os.path.getsize(src)
            if not blob_bytes:
                raise CowPackError(f"{os.path.basename(src)} came back empty")
            _atomic_copy(src, dst)
        return {"ok": True, "mode": mode, "layer": int(layer), "experts": experts, "n_cards": n_cards,
                "gu_type": int(gu_type), "dn_type": int(dn_type),
                "gu_type_name": gu_name, "dn_type_name": dn_name,
                "rows": rows, "blob_bytes": int(parsed.get("blob_bytes") or os.path.getsize(blob_path)),
                "expected": want_gu, "manifest_path": os.path.abspath(manifest_path),
                "blob_path": os.path.abspath(blob_path), "packer": os.path.abspath(packer)}
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)


def _atomic_copy(src: str, dst: str) -> None:
    """Copy to a sibling temp name, fsync, then rename: a reader either sees the old file or the whole new one."""
    dst = os.path.abspath(dst)
    os.makedirs(os.path.dirname(dst) or ".", exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=os.path.basename(dst) + ".", dir=os.path.dirname(dst))
    try:
        with os.fdopen(fd, "wb") as out, open(src, "rb") as inp:
            shutil.copyfileobj(inp, out, 1024 * 1024)
            out.flush()
            os.fsync(out.fileno())
        os.replace(tmp, dst)
    except BaseException:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise


def _parse_pack_lines(text: str) -> dict:
    """The packer answers `PACK ok=1 ...` plus one `PACK row=...` per row, and verify answers `VERIFY ok=1 ...`; read
    those rather than trusting a count."""
    out: dict = {"ok": False, "rows": []}
    for line in text.splitlines():
        if not (line.startswith("PACK ") or line.startswith("VERIFY ")):
            continue
        fields = {}
        for word in line.split()[1:]:
            if "=" in word:
                k, v = word.split("=", 1)
                fields[k] = v
        if "ok" in fields:
            out["ok"] = fields["ok"] == "1"
            if not out["ok"]:
                # the refusal is a sentence, and a sentence has spaces: keep the whole tail of the line
                tail = line.split("why=", 1)
                out["why"] = tail[1].strip() if len(tail) == 2 else fields.get("why", "")
                return out
            # `rows=N` on the ok line is a count, not the row table: keep it under its own name, so the row lines
            # below still have the list to append into
            for k in ("blob_bytes", "gs", "ds"):
                if k in fields:
                    try:
                        out[k] = int(fields[k])
                    except ValueError:
                        pass
            if "rows" in fields:
                try:
                    out["rows_announced"] = int(fields["rows"])
                except ValueError:
                    pass
        if line.startswith("PACK row=") and "card" in fields:
            try:
                out["rows"].append({"card": int(fields["card"]), "layer": int(fields["layer"]),
                                    "expert": int(fields["expert"]), "gu_bytes": int(fields["gu_bytes"]),
                                    "dn_bytes": int(fields["dn_bytes"]),
                                    "gu_crc": int(fields.get("gu_crc", "0"), 16),
                                    "dn_crc": int(fields.get("dn_crc", "0"), 16)})
            except (KeyError, ValueError):
                raise CowPackError(f"the packer printed a row line that does not parse: {line}")
    return out


def verify(manifest_path: str, blob_path: str, *, packer: str | None = None, build_if_missing: bool = False,
           timeout_s: float = 600.0) -> dict:
    """Re-measure every checksum against the blob, the way `install` will. `ok=False` carries the packer's sentence."""
    if packer is None:
        try:
            packer = find_packer()
        except PackerNotFound:
            if not build_if_missing:
                raise
            packer = build_packer()
    try:
        res = subprocess.run([packer, "mode=verify", f"manifest={manifest_path}", f"blob={blob_path}"],
                             capture_output=True, text=True, timeout=timeout_s)
    except (OSError, subprocess.TimeoutExpired) as e:
        raise CowPackError(f"the packer could not run: {e}") from e
    parsed = _parse_pack_lines((res.stdout or "") + (res.stderr or ""))
    parsed.setdefault("why", "" if parsed.get("ok") else ((res.stdout or "") + (res.stderr or "")).strip()[-400:])
    return parsed


# ------------------------------------------------------------------ the HTTP door
def _post_cow(payload: dict, base_url: str, timeout_s: float, opener) -> dict:
    url = base_url.rstrip("/") + "/v1/l3/cow"
    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"}, method="POST")
    try:
        with (opener or urllib.request.urlopen)(req, timeout=timeout_s) as resp:
            raw = resp.read().decode("utf-8", "replace")
            status = int(getattr(resp, "status", None) or resp.getcode())
    except urllib.error.HTTPError as e:
        raw = e.read().decode("utf-8", "replace")
        status = int(e.code)
    except (urllib.error.URLError, TimeoutError, OSError) as e:
        raise CowApiError(f"/v1/l3/cow did not answer: {e}", status=0, code="timeout",
                          result={"ok": False, "retryable": True, "why": str(e)}) from e
    try:
        doc = json.loads(raw) if raw.strip() else {}
    except ValueError:
        doc = {"ok": False, "raw": raw[:400]}
    if not isinstance(doc, dict):
        doc = {"ok": False, "raw": str(doc)[:400]}
    err = doc.get("error") or {}
    if status == 200 and doc.get("ok"):
        return doc
    message = str(err.get("message") or doc.get("why") or f"HTTP {status}")
    code = str(err.get("type") or ("model_busy" if status == 409 else
                                   "invalid_request_error" if status == 400 else "server_error"))
    unavailable = status == 400 and ("L3_COW_MIB" in message or "pins no revised rows" in message)
    out = dict(doc)
    out.update({"ok": False, "http_status": status, "code": code, "why": message,
                "retryable": bool(status == 409 or status == 0), "unavailable": bool(unavailable)})
    return out


def _cow(action: str, *, base_url: str = "http://127.0.0.1:8010", timeout_s: float = 30.0, opener=None,
         raise_on_error: bool = True, **fields) -> dict:
    payload = {"action": action, "timeout_s": float(timeout_s)}
    payload.update({k: v for k, v in fields.items() if v is not None})
    doc = _post_cow(payload, base_url, float(timeout_s) + 5.0, opener)
    if raise_on_error and not doc.get("ok"):
        raise CowApiError(str(doc.get("why") or "the copy-on-write door refused"), status=int(doc.get("http_status", 0)),
                          code=str(doc.get("code", "")), result=doc)
    return doc


def status(*, base_url: str = "http://127.0.0.1:8010", timeout_s: float = 10.0, opener=None,
           raise_on_error: bool = True) -> dict:
    """`action=status`: a poll that takes no FIFO -- ceiling_mib / pinned_mib / rows / gen / storage."""
    return _cow("status", base_url=base_url, timeout_s=timeout_s, opener=opener, raise_on_error=raise_on_error)


def install(manifest_path: str, blob_path: str, *, base_url: str = "http://127.0.0.1:8010", timeout_s: float = 60.0,
            opener=None, raise_on_error: bool = True) -> dict:
    """`action=install`: the two files, applied as ONE change on a quiet boundary."""
    for name, path in (("manifest", manifest_path), ("blob", blob_path)):
        if not path:
            raise CowPackError(f"install wants {name}")
        if any(ch.isspace() for ch in str(path)):
            raise CowPackError(f"{name}: a value with no spaces")
    return _cow("install", base_url=base_url, timeout_s=timeout_s, opener=opener, raise_on_error=raise_on_error,
                manifest=str(manifest_path), blob=str(blob_path))


def revert(row: str, *, base_url: str = "http://127.0.0.1:8010", timeout_s: float = 60.0, opener=None,
           raise_on_error: bool = True) -> dict:
    """`action=revert row="card:layer:expert"`: one expert's original bytes and host pair, back."""
    parts = str(row or "").split(":")
    if len(parts) != 3 or not all(p.lstrip("-").isdigit() for p in parts):
        raise CowPackError('revert wants row="card:layer:expert"')
    return _cow("revert", base_url=base_url, timeout_s=timeout_s, opener=opener, raise_on_error=raise_on_error, row=row)


def revert_all(*, base_url: str = "http://127.0.0.1:8010", timeout_s: float = 60.0, opener=None,
               raise_on_error: bool = True) -> dict:
    return _cow("revert_all", base_url=base_url, timeout_s=timeout_s, opener=opener, raise_on_error=raise_on_error)


# ------------------------------------------------------------------ CLI
def _cli(argv: list[str]) -> int:
    import argparse
    ap = argparse.ArgumentParser(prog="tools/l3_cow_pack.py", description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)

    pp = sub.add_parser("pack", help="float32 (gate, up, down) -> the manifest and blob install takes")
    pp.add_argument("--gate", required=True)
    pp.add_argument("--up", required=True)
    pp.add_argument("--down", required=True)
    pp.add_argument("--layer", type=int, required=True)
    pp.add_argument("--expert", required=True, help="one expert id")
    pp.add_argument("--gu-in", type=int, default=MOTHER_SHIP["gu_in"])
    pp.add_argument("--ff-width", type=int, default=MOTHER_SHIP["ff_width"])
    pp.add_argument("--dn-out", type=int, default=MOTHER_SHIP["dn_out"])
    pp.add_argument("--gu-type", type=int, required=True)
    pp.add_argument("--dn-type", type=int, required=True)
    pp.add_argument("--n-cards", type=int, default=MOTHER_SHIP["n_cards"])
    pp.add_argument("--mode", default="bake", choices=("bake", "pass_through"))
    pp.add_argument("--manifest", required=True)
    pp.add_argument("--blob", required=True)
    pp.add_argument("--packer", default=None)
    pp.add_argument("--build-packer", action="store_true")
    pp.add_argument("--dtype", default="float32")

    for name in ("status", "revert_all"):
        sp = sub.add_parser(name)
        sp.add_argument("--base-url", default="http://127.0.0.1:8010")
        sp.add_argument("--timeout-s", type=float, default=10.0 if name == "status" else 60.0)
    ip = sub.add_parser("install")
    ip.add_argument("--manifest", required=True)
    ip.add_argument("--blob", required=True)
    ip.add_argument("--base-url", default="http://127.0.0.1:8010")
    ip.add_argument("--timeout-s", type=float, default=60.0)
    rp = sub.add_parser("revert")
    rp.add_argument("--row", required=True, help='"card:layer:expert"')
    rp.add_argument("--base-url", default="http://127.0.0.1:8010")
    rp.add_argument("--timeout-s", type=float, default=60.0)
    fp = sub.add_parser("facts", help="one card's revised row, in bytes, for a geometry")
    fp.add_argument("--gu-in", type=int, default=MOTHER_SHIP["gu_in"])
    fp.add_argument("--ff-width", type=int, default=MOTHER_SHIP["ff_width"])
    fp.add_argument("--dn-out", type=int, default=MOTHER_SHIP["dn_out"])
    fp.add_argument("--gu-type", type=int, required=True)
    fp.add_argument("--dn-type", type=int, required=True)
    fp.add_argument("--n-cards", type=int, default=MOTHER_SHIP["n_cards"])
    vp = sub.add_parser("verify", help="re-measure a manifest against its blob")
    vp.add_argument("--manifest", required=True)
    vp.add_argument("--blob", required=True)
    vp.add_argument("--packer", default=None)
    vp.add_argument("--build-packer", action="store_true")

    a = ap.parse_args(argv)
    try:
        if a.cmd == "pack":
            import numpy as np
            dtype = np.dtype(a.dtype)

            def load(path, shape):
                """A .bin off a distiller is flat. Put it back into the matrix the shape says, and leave it flat when
                the element count disagrees: pack() then refuses with both shapes in the sentence."""
                arr = np.fromfile(path, dtype=dtype)
                if shape is not None and arr.size == shape[0] * shape[1]:
                    arr = arr.reshape(shape)
                return arr

            shp_gu = None if a.mode == "pass_through" else (a.ff_width, a.gu_in)
            shp_dn = None if a.mode == "pass_through" else (a.dn_out, a.ff_width)
            res = pack(load(a.gate, shp_gu), load(a.up, shp_gu), load(a.down, shp_dn), layer=a.layer,
                       expert=a.expert, gu_in=a.gu_in, ff_width=a.ff_width, dn_out=a.dn_out, gu_type=a.gu_type,
                       dn_type=a.dn_type, n_cards=a.n_cards, mode=a.mode, manifest_path=a.manifest, blob_path=a.blob,
                       packer=a.packer, build_if_missing=a.build_packer)
        elif a.cmd == "verify":
            res = verify(a.manifest, a.blob, packer=a.packer, build_if_missing=a.build_packer)
        elif a.cmd == "facts":
            # the seat's size, not the teacher's: gs / ds answer the first of the n_cards FF slices (the tier cuts a
            # TP=2 pair in half at a 32-value boundary), and every slice is printed beside it
            parts = default_slices(a.ff_width, a.n_cards)
            res = expected_row_bytes(a.gu_in, a.ff_width, a.dn_out, a.gu_type, a.dn_type, *parts[0])
            res["slices"] = parts
            res["full_expert_bytes"] = res["gate_bytes"] + res["up_bytes"] + res["down_bytes"]
        elif a.cmd == "install":
            res = install(a.manifest, a.blob, base_url=a.base_url, timeout_s=a.timeout_s)
        elif a.cmd == "revert":
            res = revert(a.row, base_url=a.base_url, timeout_s=a.timeout_s)
        elif a.cmd == "revert_all":
            res = revert_all(base_url=a.base_url, timeout_s=a.timeout_s)
        else:
            res = status(base_url=a.base_url, timeout_s=a.timeout_s)
    except CowApiError as e:
        print("COWPACK ok=0 http=%d code=%s why=%s" % (e.status, e.code, e.message), file=sys.stderr)
        return 3
    except (CowPackError, ValueError) as e:
        print(f"COWPACK ok=0 why={e}", file=sys.stderr)
        return 2
    print(json.dumps(res, sort_keys=True))
    return 0 if res.get("ok", True) else 1


if __name__ == "__main__":
    sys.exit(_cli(sys.argv[1:]))
