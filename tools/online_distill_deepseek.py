#!/usr/bin/env python3
"""Step 8z Phase O3-B: bake a 282.8 GiB HDD teacher into a live tier, without ever being the reason a token is late.

This is the orchestrator: it takes the lock the 30-minute loop respects, asks the tier for a little room, reads ONE
expert's slices off a spinning disk, folds them into the mother ship's shape, has the engine's own packer quantize
them, measures the reconstruction, hands the bank back with ``promote(mode="empty")`` and only then -- in the
``lease_zero`` window -- offers the bytes to ``POST /v1/l3/cow``.  Every one of those steps can be refused, and a
refusal here is a structured record, never an exception that reaches an inference turn.

The order is the load-bearing part, so it is spelled out once here:

    1. ``distill.lock``        held for the whole write turn, released in ``finally``, never unlinked
    2. ``POST /v1/l2/demote``  {target_free_mib, release_mib, all=false, allow_pf_bypass, timeout_s}
                               (``server.py:10738``; a 503 or a timeout is an abort -- and nothing is written)
    3. read / fold / pack      ``tools/gguf_expert_source.py`` -> ``tools/swiglu_project_compress.py`` ->
                               ``tools/l3_cow_pack.py pack()`` + ``verify()``
    4. cosine gate             the blob dequantized back and compared with what went in; under the floor -> no offer
    5. ``POST /v1/l2/promote`` {"all": true, "mode": "empty"} in a ``finally``, with bounded retries: the demoted
                               pages come back as EMPTY seats (``server.py:10746-10757``), which is what a turn that
                               will never read those bytes again owes the tier
    6. ``POST /v1/l3/cow``     ``action=install`` ONLY after the promote came back ok, because while a demote lease
                               is open the door answers 409 (``l3_naturalize.hpp:602``); a 409 or an
                               ``FNX_L3_COW_MIB=0`` "unavailable" (400) is recorded and skipped
    7. ``action=revert``       an anomaly after the install (a failed post-check) puts the original bytes back

**Why ``distill.lock`` and not ``loop.lock``.**  ``tools/l8b2_idle_loop.py:146 LoopLock`` is taken once at start-up
(``:1013``) and held through ``run_forever``, sleep and cooldown included -- it is the guard against two loops in one
state directory, not a per-cycle lock.  A distiller that asked for that lock would be refused every time the loop was
alive.  So the loop keeps ``loop.lock`` for itself and both sides share a second, shorter lock (the loop takes it
only across a cycle's write half; see ``tools/l8b2_idle_loop.py:603``), which is also the lock the Illustrious side
of the house already names with ``XMOE_RW_DISTILL_LOCK_PATH``.

Nothing here knows where anybody's disk is.  The model, the ledger, the state directory and the lock path all come
from the command line or the environment.
"""

from __future__ import annotations

import errno
import fcntl
import json
import os
import sys
import time
from typing import Any, Callable, Optional, Sequence

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

STEP = "o3b.online_distill_deepseek"

#: the lock an online turn shares with the idle loop (`l8b2_idle_loop.py`'s `--distill-lock`, and xmoe_rw's
#: `XMOE_RW_DISTILL_LOCK_PATH`).  An empty value means no lock at all, which is the pre-O3-B behaviour.
DISTILL_LOCK_NAME = "distill.lock"
DISTILL_LOCK_ENV = "STRATA_DISTILL_LOCK_PATH"
#: where the mother ship writes down, layer by layer, which quantized type each expert row is.  It is the only place
#: this box learns that `ffn_down_exps` is `Q2_0` on nine layers -- see `engine/src/split/src/expert_fill.hpp:187`.
LEDGER_ENV = "STRATA_NATIVE_LEDGER"
STATE_NAME = "online_cow_state.json"

#: `Q2_0` is 64-value blocks and the loader's `fill_row` cut is by 32-value blocks, so a row whose down tensor is
#: `Q2_0` has no CoW seat to land in.  Refusing it here is cheaper than a packer that wrote bytes nobody can load.
Q2_0 = 42
UNBAKEABLE_DN = {Q2_0: "Q2_0 (64-value blocks; expert_fill.hpp:187 refuses a down row that is not cut by 32)"}

DEFAULT_MIN_COS = 0.90
DEFAULT_TARGET_FREE_MIB = 256          # one 128 MiB bank plus a margin: the smallest ask that can seat a row
DEFAULT_TIMEOUT_S = 30.0
PROMOTE_ATTEMPTS = 3
PROMOTE_BACKOFF_S = 0.5

_CONTENTION = {errno.EAGAIN, errno.EWOULDBLOCK, errno.EACCES}


class DistillError(RuntimeError):
    """A refusal in this turn.  The telemetry says which step, and the tier is left holding nothing extra."""


# ------------------------------------------------------------------ the lock the two loops share
class DistillLock:
    """`fcntl.flock(LOCK_EX | LOCK_NB)` on one path, taken for a write turn and handed back in a `finally`.

    Same contract as `tools/l8b2_idle_loop.py:146 LoopLock` and `xmoe_rw/src/xmoe_rw/distill_lock.py`, so all three
    can be pointed at one file.  A contended lock is an answer, not a failure: the turn is skipped and the inference
    server never notices.  The file is never unlinked -- deleting a lock another process is waiting on moves the
    inode underneath it, and then two holders exist.
    """

    def __init__(self, path: str):
        self.path = str(path or "")
        self.fd: Optional[int] = None

    @property
    def asked(self) -> bool:
        return bool(self.path.strip())

    def acquire(self) -> dict:
        if not self.asked:
            return {"ok": True, "path": "", "asked": False, "why": ""}
        parent = os.path.dirname(os.path.abspath(self.path))
        try:
            os.makedirs(parent, exist_ok=True)
        except OSError as exc:
            return {"ok": False, "path": self.path, "asked": True, "contended": False,
                    "why": "the lock's directory could not be made: %s" % exc}
        try:
            fd = os.open(self.path, os.O_CREAT | os.O_RDWR, 0o644)
        except OSError as exc:
            return {"ok": False, "path": self.path, "asked": True, "contended": False,
                    "why": "the lock could not be opened: %s" % exc}
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            os.close(fd)
            contended = int(getattr(exc, "errno", 0)) in _CONTENTION
            return {"ok": False, "path": self.path, "asked": True, "contended": contended,
                    "why": ("%s is held by the other side (the 30-minute loop or a distiller), so this turn stands "
                            "aside" % self.path) if contended else "the lock could not be taken: %s" % exc}
        try:
            os.ftruncate(fd, 0)
            os.write(fd, ("%d %s\n" % (os.getpid(), time.strftime("%Y-%m-%dT%H:%M:%S"))).encode())
        except OSError:
            pass
        self.fd = fd
        return {"ok": True, "path": self.path, "asked": True, "pid": os.getpid(), "why": ""}

    def release(self) -> None:
        if self.fd is None:
            return
        try:
            fcntl.flock(self.fd, fcntl.LOCK_UN)
        except OSError:
            pass
        try:
            os.close(self.fd)
        except OSError:
            pass
        self.fd = None


# ------------------------------------------------------------------ the shelf's own geometry
def native_row_types(ledger: str) -> dict:
    """``layer -> (gu_type, dn_type)`` from a `strata native experts v3` ledger, or ``{}`` when it is not there.

    Same columns `xmoe_rw/src/xmoe_rw/cow_bake.py:187 native_row_types` reads (`layer gu_type d_type offset
    blob_bytes gate_off up_off down_off [shard]`), read the same way: a file that is missing answers empty, and an
    empty answer is a reason to stop rather than a licence to guess a type.
    """
    path = str(ledger or "")
    out: dict = {}
    if not path or not os.path.isfile(path):
        return out
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as handle:
            lines = handle.read().splitlines()
    except OSError:
        return out
    for line in lines:
        text = line.strip()
        if not text or text.startswith("#"):
            continue
        fields = text.split()
        if len(fields) < 3:
            continue
        try:
            layer, gu_type, dn_type = int(fields[0]), int(fields[1]), int(fields[2])
        except ValueError:
            continue
        out[layer] = (gu_type, dn_type)
    return out


def parse_seats(spec: str) -> list:
    """``"12:7,30:100"`` to ``[(12, 7), (30, 100)]``; anything that is not two integers is a refusal."""
    out = []
    for chunk in str(spec or "").replace(";", ",").split(","):
        chunk = chunk.strip()
        if not chunk:
            continue
        parts = chunk.split(":")
        if len(parts) != 2 or not all(p.lstrip("-").isdigit() for p in parts):
            raise DistillError('a seat is "layer:expert"; %r is not' % chunk)
        out.append((int(parts[0]), int(parts[1])))
    return out


def seat_plan(*, source: Any, ledger_types: dict, seats: Sequence[tuple] = (), max_seats: int = 1,
              gu_type: Optional[int] = None, dn_type: Optional[int] = None) -> dict:
    """The seats this turn may bake, and every seat it may not -- with the reason for each refusal.

    A seat's quantized types are not a free choice: the engine validates a CoW row against the ORIGINAL row's
    geometry (`engine/src/split/src/l3_cow.hpp`, and a byte that disagrees is a refusal), so the types come from the
    ledger row.  Layers the ledger says are `dn=Q2_0` are filtered before a packer runs, and layers the file itself
    cannot decode (one `Q4_K` down tensor, for instance) are filtered too -- a refusal now is cheaper than a bake the
    loader would reject.
    """
    seats = parse_seats(seats) if isinstance(seats, str) else list(seats)
    max_seats = int(max_seats)
    if max_seats <= 0:
        raise DistillError("--max-seats is %d; a turn that bakes nothing should not take the lock" % max_seats)
    if not ledger_types:
        raise DistillError("the native ledger is the only place this box writes down each layer's quantized types, "
                           "and it was empty or missing -- so no seat can be called eligible")
    ready = {row["layer"]: row for row in source.expert_layers()}
    offered, refused = [], []
    wanted = list(seats)
    if not wanted:
        wanted = [(layer, 0) for layer in sorted(ready)]
    for layer, expert in wanted:
        row = ready.get(int(layer))
        why = ""
        if row is None:
            why = "layer %d has no routed expert in this file" % layer
        elif not row.get("ok"):
            why = "layer %d cannot be read here: %s" % (layer, row.get("why") or "unreadable")
        elif int(layer) not in ledger_types:
            why = "layer %d is not in the native ledger, so its seat has no known type" % layer
        else:
            row_gu, row_dn = ledger_types[int(layer)]
            if int(row_dn) in UNBAKEABLE_DN:
                why = ("layer %d's down row is %s, so there is no CoW seat to bake into"
                       % (layer, UNBAKEABLE_DN[int(row_dn)]))
            elif gu_type is not None and int(gu_type) != int(row_gu):
                why = ("layer %d's row is gu type %d, and --gu-type %d would bake a geometry the engine refuses"
                       % (layer, row_gu, int(gu_type)))
            elif dn_type is not None and int(dn_type) != int(row_dn):
                why = ("layer %d's row is dn type %d, and --dn-type %d would bake a geometry the engine refuses"
                       % (layer, row_dn, int(dn_type)))
        if why:
            refused.append({"layer": int(layer), "expert": int(expert), "why": why})
            continue
        row_gu, row_dn = ledger_types[int(layer)]
        offered.append({"layer": int(layer), "expert": int(expert), "gu_type": int(gu_type or row_gu),
                        "dn_type": int(dn_type or row_dn),
                        "source_types": {tail.split(".")[0]: int(one) for tail, one in row["types"].items()},
                        "src_gu_in": int(row["gu_in"]), "src_ff": int(row["ff_width"]),
                        "src_dn_out": int(row["dn_out"]), "n_experts": int(row["n_experts"])})
    chosen = offered[:max_seats]
    for extra in offered[max_seats:]:
        refused.append({"layer": extra["layer"], "expert": extra["expert"],
                        "why": "--max-seats %d is the budget for this turn" % max_seats})
    return {"ok": bool(chosen), "seats": chosen, "refused": refused, "max_seats": max_seats}


# ------------------------------------------------------------------ the two doors, and the answer they gave
def default_http(url: str, payload: dict, timeout_s: float) -> tuple:
    """`POST` a JSON body and hand back ``(http_status, decoded_body_or_none)``.  Never raises on a bad answer."""
    import urllib.error
    import urllib.request
    body = json.dumps(payload).encode("utf-8")
    request = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"}, method="POST")
    try:
        with urllib.request.urlopen(request, timeout=float(timeout_s)) as answer:
            raw = answer.read()
            status = int(answer.getcode() or 0)
    except urllib.error.HTTPError as exc:                     # a 4xx / 5xx still carries the engine's sentence
        raw = exc.read() or b""
        status = int(exc.code or 0)
    except (OSError, ValueError) as exc:                      # no answer at all: refused, not retried here
        return 0, {"ok": False, "why": "no answer from %s: %s" % (url, exc)}
    try:
        return status, json.loads(raw.decode("utf-8", "replace"))
    except ValueError:
        return status, {"ok": False, "why": "a body that is not JSON: %r" % (raw[:200].decode("latin-1", "replace"),)}


def default_http_get(url: str, _payload: Optional[dict] = None, timeout_s: float = 5.0) -> tuple:
    """`GET` a URL and hand back ``(http_status, decoded_body_or_none)``: the cheap look after an install.

    It takes the payload argument and ignores it, so one callable shape fits both doors and a test's fake."""
    import urllib.error
    import urllib.request
    try:
        with urllib.request.urlopen(urllib.request.Request(url, method="GET"), timeout=float(timeout_s)) as answer:
            raw = answer.read()
            status = int(answer.getcode() or 0)
    except urllib.error.HTTPError as exc:
        raw, status = (exc.read() or b""), int(exc.code or 0)
    except (OSError, ValueError) as exc:
        return 0, {"ok": False, "why": "no answer from %s: %s" % (url, exc)}
    try:
        return status, json.loads(raw.decode("utf-8", "replace"))
    except ValueError:
        return status, {"raw": raw[:200].decode("latin-1", "replace")}


def post_door(http: Callable[[str, dict, float], tuple], base_url: str, route: str, payload: dict,
              timeout_s: float) -> dict:
    status, doc = http("%s%s" % (str(base_url).rstrip("/"), route), dict(payload), float(timeout_s))
    doc = doc if isinstance(doc, dict) else {}
    doc.setdefault("ok", status == 200)
    doc["http_status"] = int(status)
    return doc


def demote_bank(http, base_url, *, target_free_mib=DEFAULT_TARGET_FREE_MIB, release_mib=None, all_banks=False,
                allow_pf_bypass=True, timeout_s=DEFAULT_TIMEOUT_S) -> dict:
    """`POST /v1/l2/demote` for the room this turn needs, and nothing more (`server.py:10738-10745`)."""
    payload = {"target_free_mib": int(target_free_mib), "all": bool(all_banks),
               "allow_pf_bypass": bool(allow_pf_bypass), "timeout_s": float(timeout_s)}
    if release_mib is not None:
        payload["release_mib"] = int(release_mib)
    got = post_door(http, base_url, "/v1/l2/demote", payload, timeout_s)
    got["requested"] = payload
    return got


def promote_empty(http, base_url, *, attempts=PROMOTE_ATTEMPTS, timeout_s=DEFAULT_TIMEOUT_S,
                  sleeper=time.sleep, backoff_s=PROMOTE_BACKOFF_S) -> dict:
    """`POST /v1/l2/promote {"all": true, "mode": "empty"}`, bounded retries, last answer wins.

    ``mode="empty"`` is the point: the banks come back remapped but not refilled with the bytes this turn demoted,
    which leaves empty seats the tier refills from whatever is hot now (`Phase O1`), instead of paying for a teacher
    the inference turn will never read again.
    """
    tried = 0
    got: dict = {"ok": False, "why": "not attempted", "http_status": 0}
    for attempt in range(max(1, int(attempts))):
        tried += 1
        got = post_door(http, base_url, "/v1/l2/promote", {"all": True, "mode": "empty"}, timeout_s)
        got["attempt"] = tried
        if got.get("ok"):
            break
        if attempt + 1 < max(1, int(attempts)):
            sleeper(backoff_s * (2 ** attempt))
    got["attempts"] = tried
    return got


# ------------------------------------------------------------------ the number the reconstruction really carries
def _dequant_flat(raw: bytes, type_id: int) -> Any:
    """Native bytes back to float32 through `gguf.quants`, or a `LookupError` that says this python cannot name it."""
    import numpy as np
    from l3_cow_pack import TYPE_FACTS
    type_id = int(type_id)
    if type_id == 0:
        return np.frombuffer(raw, dtype=np.float32).astype(np.float32, copy=True)
    name = TYPE_FACTS[type_id][0]
    try:
        from gguf.quants import dequantize
        from gguf.constants import GGMLQuantizationType as QuantType
    except ImportError as exc:
        raise LookupError("this python has no gguf.dequantize, so a %s reconstruction cannot be measured: %s"
                          % (name, exc)) from exc
    try:
        quant_type = getattr(QuantType, name)
    except AttributeError:
        raise LookupError("this python's gguf cannot name %s, so its reconstruction cannot be measured" % name)
    return np.asarray(dequantize(np.frombuffer(raw, dtype=np.uint8), quant_type), dtype=np.float32).reshape(-1)


def _cosine(left: Any, right: Any) -> Optional[float]:
    import numpy as np
    a = np.asarray(left, dtype=np.float64).reshape(-1)
    b = np.asarray(right, dtype=np.float64).reshape(-1)
    if a.size != b.size or a.size == 0:
        return None
    norm = float(np.linalg.norm(a) * np.linalg.norm(b))
    if not norm > 0.0:
        return 0.0
    return float(np.dot(a, b) / norm)


def reconstruction_cosine(*, blob_path: str, rows: Sequence[dict], weights: dict, gu_type: int, dn_type: int,
                          slices: Sequence[tuple]) -> dict:
    """The bytes about to be installed, read back and compared with the matrices that produced them.

    The blob is card-major, each row its ``gate|up`` half then its ``down`` half -- the walk `install` does -- so
    this measures exactly what the engine is about to read.  The number that decides is the WORST of the six, because
    one broken half is a broken expert.  A twin of `xmoe_rw/src/xmoe_rw/cow_bake.py:384`, kept here so the DeepSeek
    side of the house needs nothing but its own tools.
    """
    import numpy as np
    parts = [(int(a), int(b)) for a, b in slices]
    rows = list(rows)
    if len(rows) != len(parts):
        return {"ok": False, "why": "%d rows were written and %d cards have a slice" % (len(rows), len(parts))}
    measured = []
    try:
        with open(blob_path, "rb") as blob:
            for row, (ff0, ff1) in zip(rows, parts):
                gu_bytes, dn_bytes = int(row["gu_bytes"]), int(row["dn_bytes"])
                gu = blob.read(gu_bytes)
                dn = blob.read(dn_bytes)
                if len(gu) != gu_bytes or len(dn) != dn_bytes:
                    return {"ok": False, "why": "card %s's row runs past the blob" % row.get("card")}
                half = gu_bytes // 2
                if half * 2 != gu_bytes:
                    return {"ok": False, "why": "a gate|up half is not a whole number of bytes"}
                for name, raw, source in (("gate", gu[:half], weights["gate"][ff0:ff1, :]),
                                          ("up", gu[half:], weights["up"][ff0:ff1, :]),
                                          ("down", dn, weights["down"][:, ff0:ff1])):
                    values = _dequant_flat(raw, dn_type if name == "down" else gu_type)
                    flat = np.ascontiguousarray(source, dtype=np.float32).reshape(-1)
                    if values.size != flat.size:
                        return {"ok": False, "why": "card %s %s: %d reconstructed values for %d that went in"
                                % (row.get("card"), name, values.size, flat.size)}
                    bad = int(np.count_nonzero(~np.isfinite(values)))
                    if bad:
                        return {"ok": False, "why": "card %s %s: %d reconstructed values are not finite"
                                % (row.get("card"), name, bad)}
                    cos = _cosine(values, flat)
                    if cos is None:
                        return {"ok": False, "why": "card %s %s: nothing to compare" % (row.get("card"), name)}
                    measured.append({"card": int(row["card"]), "matrix": name, "cos": round(cos, 6)})
    except (LookupError, OSError) as exc:
        return {"ok": False, "why": str(exc)}
    if not measured:
        return {"ok": False, "why": "no row was measured"}
    worst = min(measured, key=lambda one: one["cos"])
    return {"ok": True, "cos": float(worst["cos"]), "worst": worst, "per_matrix": measured}


import urllib.error


class _Refused(urllib.error.HTTPError):
    """An `HTTPError` whose body this module made, and closes.

    `urllib.error.HTTPError` grew a temporary-file finalizer in this python, and an unclosed body is a
    `ResourceWarning` on the way out of every 409.  `_post_cow` reads the body and moves on; the object that OWNED
    the buffer closes it."""

    def __del__(self):
        try:
            self.close()
        except Exception:                                     # noqa: BLE001 - a finalizer may not raise
            pass


def _opener_from_http(http: Callable[..., tuple]):
    """Bridge this file's ``(url, payload, timeout) -> (status, body)`` shape onto the opener `l3_cow_pack` takes.

    A test that mocks the tier mocks one callable and sees all three doors -- ``/v1/l2/demote``, ``/v1/l2/promote``
    and ``/v1/l3/cow`` -- which is the only way to grade the answers a lease produces (a 409 to come back later, a
    400 that says the ceiling switch is off) without a running 8010."""
    import io
    import urllib.error

    def opener(req, timeout=None):
        payload = json.loads(req.data.decode("utf-8", "replace")) if req.data else {}
        status, body = http(req.full_url, payload, float(timeout or 30.0))
        status = int(status or 0)
        if status != 200:
            raise _Refused(req.full_url, status or 500, "refused", {},
                           io.BytesIO(json.dumps(body or {}).encode("utf-8")))

        class Resp(io.BytesIO):
            status = 200

            def __enter__(self):
                return self

            def __exit__(self, *exc):
                self.close()
                return False

        return Resp(json.dumps(body or {}).encode("utf-8"))

    return opener


# ------------------------------------------------------------------ the state the next turn reads
def write_state(path: str, doc: dict) -> dict:
    """``tmp`` then ``os.replace``: a reader either sees the last complete turn or the new one, never a half."""
    directory = os.path.dirname(os.path.abspath(path)) or "."
    try:
        os.makedirs(directory, exist_ok=True)
        tmp = "%s.%d.tmp" % (path, os.getpid())
        with open(tmp, "w", encoding="utf-8") as handle:
            json.dump(doc, handle, ensure_ascii=False, indent=1, sort_keys=True)
        os.replace(tmp, path)
    except OSError as exc:
        return {"ok": False, "path": os.path.abspath(path), "why": "the state could not be written: %s" % exc}
    return {"ok": True, "path": os.path.abspath(path)}


def read_state(path: str) -> dict:
    """The last turn's document.  No file is `fresh`; a file that does not parse is `unreadable` and says so."""
    try:
        with open(path, "r", encoding="utf-8") as handle:
            doc = json.load(handle)
    except FileNotFoundError:
        return {"step": STEP, "state": "fresh", "turns": []}
    except (OSError, ValueError):
        # a half-written or hand-edited state is a fact an operator needs: the turn still runs on no history, but it
        # does not get to pretend the history was never there
        return {"step": STEP, "state": "unreadable", "turns": []}
    return doc if isinstance(doc, dict) else {"step": STEP, "state": "unreadable", "turns": []}


# ------------------------------------------------------------------ the turn
def run(*, model: str, base_url: str = "", ledger: str = "", seats: str = "", max_seats: int = 1,
        gu_type: Optional[int] = None, dn_type: Optional[int] = None, min_cos: float = DEFAULT_MIN_COS,
        min_cos_by_type: Optional[dict] = None, lock_path: Optional[str] = None, state_dir: str = "",
        out_dir: str = "", target_free_mib: int = DEFAULT_TARGET_FREE_MIB, release_mib: Optional[int] = None,
        demote_all: bool = False, offline: bool = False, post_health: bool = False,
        http: Optional[Callable[[str, dict, float], tuple]] = None, source: Any = None,
        packer: Optional[str] = None, sleeper: Callable[[float], None] = time.sleep,
        keep_work: bool = False) -> dict:
    """One online bake, in the order the file's header states.  A refusal is a return value, never an exception."""
    import numpy as np
    import l3_cow_pack as cow
    import gguf_expert_source as gs
    import swiglu_project_compress as fold

    started = time.time()
    lock_path = (os.environ.get(DISTILL_LOCK_ENV, "") if lock_path is None else str(lock_path))
    ledger = ledger or os.environ.get(LEDGER_ENV, "")
    base_url = str(base_url or "").rstrip("/")
    ask_http = bool(base_url) and not offline
    door = http or default_http
    work = str(out_dir) or os.path.join(state_dir or ".", "o3b_work", "%d" % int(started))
    doc: dict = {"step": STEP, "ok": False, "action": "", "model": os.path.abspath(str(model)),
                 "base_url": base_url, "http": ask_http, "min_cos": float(min_cos),
                 "min_cos_by_type": dict(min_cos_by_type or {}), "steps": [], "problems": []}

    def step(name: str, answer: dict) -> dict:
        doc["steps"].append({name: answer})
        return answer

    lock = DistillLock(lock_path)
    held = lock.acquire()
    doc["distill_lock"] = held
    if not held["ok"]:
        doc["action"] = "skipped"
        doc["problems"].append(held["why"])
        doc["elapsed_ms"] = round((time.time() - started) * 1000.0, 3)
        return doc
    opened = None
    pending = None
    demote_sent = False
    cow_opener = _opener_from_http(http) if http is not None else None
    try:
        # 1. the teacher's own header, and the shelf's own types
        t0 = time.perf_counter()
        opened = source if source is not None else gs.open_source(model)
        doc["index_ms"] = round((time.perf_counter() - t0) * 1000.0, 3)
        ledger_types = native_row_types(ledger)
        doc["ledger"] = {"path": os.path.abspath(str(ledger)) if ledger else "", "layers": len(ledger_types),
                         "q2_0_layers": sorted(one for one, pair in ledger_types.items() if pair[1] in UNBAKEABLE_DN)}
        plan = seat_plan(source=opened, ledger_types=ledger_types, seats=seats, max_seats=max_seats,
                         gu_type=gu_type, dn_type=dn_type)
        step("seat_plan", plan)
        if not plan["ok"]:
            doc["action"] = "skipped"
            doc["problems"].append("no seat in this file is eligible to bake")
            return doc

        # 2. a little room in the tier, and nothing else
        if ask_http:
            demote_sent = True
            got = demote_bank(door, base_url, target_free_mib=target_free_mib, release_mib=release_mib,
                              all_banks=demote_all)
            step("demote", got)
            if not got.get("ok"):
                doc["action"] = "aborted"
                doc["problems"].append("POST /v1/l2/demote refused (http %s): %s -- nothing was written"
                                       % (got.get("http_status"), got.get("why") or got.get("error") or "no sentence"))
                return doc

        # 3./4. read one expert, fold it, pack it, and believe the number that comes back
        seat = plan["seats"][0]
        doc["seat"] = seat
        expert = opened.read_expert(seat["layer"], seat["expert"])
        doc["read"] = {"layer": seat["layer"], "expert": seat["expert"], "read_ms": round(float(expert["ms"]), 3),
                       "slices": {tail.split(".")[0]: one for tail, one in expert["reads"].items()}}
        folded = fold.compress(expert["gate"], expert["up"], expert["down"], anchor_dim=cow.MOTHER_SHIP["gu_in"],
                               anchor_ff=cow.MOTHER_SHIP["ff_width"], dn_out=expert["dn_out"])
        del expert
        step("fold", folded["facts"])
        weights = {"gate": folded["gate"], "up": folded["up"], "down": folded["down"]}

        os.makedirs(work, exist_ok=True)
        manifest = os.path.join(work, "cow_layer%02d_expert%04d.manifest.txt" % (seat["layer"], seat["expert"]))
        blob = os.path.join(work, "cow_layer%02d_expert%04d.bin" % (seat["layer"], seat["expert"]))
        # the card slices are named here rather than left to the packer's default, because the cosine walk below has
        # to read the SAME slices back: a default that moved would compare a card's bytes against another card's matrix
        parts = cow.default_slices(int(cow.MOTHER_SHIP["ff_width"]), int(cow.MOTHER_SHIP["n_cards"]))
        doc["slices"] = [[int(a), int(b)] for a, b in parts]
        packed = cow.pack(weights["gate"], weights["up"], weights["down"], layer=seat["layer"],
                          expert=seat["expert"], gu_type=seat["gu_type"], dn_type=seat["dn_type"],
                          mode="bake", slices=parts, manifest_path=manifest, blob_path=blob, packer=packer)
        step("pack", packed)
        checked = cow.verify(manifest, blob, packer=packer)
        step("verify", checked)
        if not checked.get("ok"):
            doc["action"] = "rejected"
            doc["problems"].append("the packer's own verify refused: %s" % checked.get("why") or "no sentence")
            return doc
        floor = float((min_cos_by_type or {}).get(int(seat["gu_type"]), min_cos))
        measured = reconstruction_cosine(blob_path=blob, rows=packed["rows"], weights=weights,
                                         gu_type=seat["gu_type"], dn_type=seat["dn_type"], slices=parts)
        measured["floor"] = floor
        step("cosine", measured)
        if not measured.get("ok") or float(measured.get("cos") or 0.0) < floor:
            doc["action"] = "rejected"
            doc["problems"].append("the reconstruction does not carry the teacher (cos %s under a floor of %s)"
                                   % (measured.get("cos", "unmeasured"), floor))
            return doc
        pending = {"manifest": manifest, "blob": blob, "seat": seat, "cos": measured["cos"],
                   "rows": packed["rows"], "blob_bytes": int(packed.get("blob_bytes") or 0)}
    except (gs.GgufSourceError, fold.SwiGluError, cow.CowPackError, DistillError) as exc:
        doc["action"] = "error"
        doc["problems"].append("%s: %s" % (type(exc).__name__, exc))
        return doc
    finally:
        # 5. the banks come back whatever happened above, or the tier keeps a lease it was never meant to hold
        if ask_http and demote_sent:
            doc["promote"] = promote_empty(door, base_url, sleeper=sleeper)
            step("promote", doc["promote"])
        if source is None and opened is not None:
            try:
                opened.close()
            except Exception:                                     # noqa: BLE001 - closing a read handle cannot fail a turn
                pass
        lock.release()

    # 6. only in the lease_zero window, and only with the bytes still standing
    if doc.get("action") == "" and pending is not None:
        seat = pending["seat"]
        if not ask_http:
            doc["action"] = "staged"
            doc["install"] = {"ok": True, "skipped": "no base-url (or --offline): the two files are staged, not offered"}
        elif not (doc.get("promote") or {}).get("ok"):
            doc["action"] = "skipped"
            doc["problems"].append("the promote did not come back ok (http %s), so the copy-on-write door is still "
                                   "behind a lease and the bytes stay on disk"
                                   % (doc.get("promote", {}).get("http_status")))
        else:
            try:
                got = cow.install(pending["manifest"], pending["blob"], base_url=base_url, opener=cow_opener)
                doc["install"] = {"ok": True, "answer": got, "rows": pending["rows"]}
                doc["action"] = "installed"
            except cow.CowApiError as exc:
                answer = exc.result or {}
                doc["install"] = {"ok": False, "http_status": int(exc.status or 0), "code": exc.code,
                                  "why": str(exc), "answer": answer}
                refused = (int(exc.status or 0) == 409 and "lease" in str(exc).lower())
                unavailable = int(exc.status or 0) == 400 and "FNX_L3_COW_MIB" in str(exc)
                doc["action"] = "skipped" if (refused or unavailable) else "rejected"
                doc["problems"].append("POST /v1/l3/cow refused (http %s%s): %s"
                                       % (exc.status, " unavailable" if unavailable else "", exc))
            except cow.CowPackError as exc:
                doc["install"] = {"ok": False, "why": str(exc)}
                doc["action"] = "rejected"
                doc["problems"].append(str(exc))

    # 7. a cheap look at the server, and the original bytes back if it did not like what it saw
    if doc.get("action") == "installed" and post_health and ask_http:
        status, body = (http or default_http_get)("%s/health" % base_url, {}, 5.0)
        if status != 200:
            try:
                back = [cow.revert("%d:%d:%d" % (row["card"], seat["layer"], seat["expert"]),
                                   base_url=base_url, opener=cow_opener)
                        for row in pending["rows"]]
            except cow.CowApiError as exc:
                back = [{"ok": False, "why": str(exc)}]
            doc["post_health"] = {"ok": False, "http_status": int(status), "body": body}
            doc["revert"] = back
            doc["action"] = "reverted"
            doc["problems"].append("the post-install health check answered %s, so the original bytes went back" % status)
        else:
            doc["post_health"] = {"ok": True, "http_status": 200}
    elif doc.get("action") == "installed":
        doc["post_health"] = {"ok": True, "skipped": "not asked for"}

    doc["ok"] = not doc["problems"]
    doc["elapsed_ms"] = round((time.time() - started) * 1000.0, 3)
    if not keep_work and work and os.path.isdir(work):
        import shutil
        try:
            shutil.rmtree(work)
            doc["work_dir"] = {"path": os.path.abspath(work), "removed": True}
        except OSError as exc:
            doc["work_dir"] = {"path": os.path.abspath(work), "removed": False, "why": str(exc)}
    else:
        doc["work_dir"] = {"path": os.path.abspath(work), "removed": False, "kept": bool(keep_work)}

    if state_dir:
        state_path = os.path.join(state_dir, STATE_NAME)
        prior = read_state(state_path)
        turns = list(prior.get("turns") or [])
        turns.append({"at": round(time.time(), 3), "action": doc.get("action"), "seat": doc.get("seat"),
                      "cos": (pending or {}).get("cos"), "source": {"model": doc["model"],
                                                                    "layer": (doc.get("seat") or {}).get("layer"),
                                                                    "expert": (doc.get("seat") or {}).get("expert")},
                      "rows": (pending or {}).get("rows"), "install": (doc.get("install") or {}).get("ok"),
                      "revert": doc.get("revert"), "problems": list(doc.get("problems") or [])})
        generation = int(prior.get("generation") or 0) + 1
        doc["state"] = write_state(state_path, {"step": STEP, "generation": generation, "turns": turns[-64:],
                                                "lock_path": lock_path, "last_action": doc.get("action")})
        doc["state"]["generation"] = generation
    return doc


# ------------------------------------------------------------------ the CLI an operator (or a test) calls
def _min_cos_by_type(pairs: Sequence[str]) -> dict:
    out: dict = {}
    for chunk in pairs or ():
        for one in str(chunk).replace(";", ",").split(","):
            one = one.strip()
            if not one:
                continue
            if "=" not in one:
                raise SystemExit('--min-cos-by-type wants "type=value"; %r is not' % one)
            key, value = one.split("=", 1)
            out[int(key)] = float(value)
    return out


def _cli(argv: Sequence[str]) -> int:
    import argparse
    ap = argparse.ArgumentParser(prog="tools/online_distill_deepseek.py",
                                 description="bake one HDD DeepSeek expert into a running tier, read-only on the disk")
    ap.add_argument("--model", required=True, help="one shard of the teacher GGUF (its siblings must be beside it)")
    ap.add_argument("--base-url", dest="base_url", default="", help="the live tier (no value with --offline means no HTTP)")
    ap.add_argument("--ledger", default="", help="the mother ship's native_experts.txt (env %s)" % LEDGER_ENV)
    ap.add_argument("--seats", default="", help='"layer:expert[,layer:expert]"; the first eligible one is baked')
    ap.add_argument("--max-seats", dest="max_seats", type=int, default=1)
    ap.add_argument("--gu-type", dest="gu_type", type=int, default=None)
    ap.add_argument("--dn-type", dest="dn_type", type=int, default=None)
    ap.add_argument("--min-cos", dest="min_cos", type=float, default=DEFAULT_MIN_COS)
    ap.add_argument("--min-cos-by-type", dest="min_cos_by_type", action="append", default=[],
                    help='"type=value", repeatable: a per-type floor above --min-cos')
    ap.add_argument("--lock-path", dest="lock_path", default=None, help="the distill.lock to share (env %s)"
                                                                                    % DISTILL_LOCK_ENV)
    ap.add_argument("--state-dir", dest="state_dir", default="", help="where online_cow_state.json lives")
    ap.add_argument("--out-dir", dest="out_dir", default="", help="where the staged manifest and blob live")
    ap.add_argument("--target-free-mib", dest="target_free_mib", type=int, default=DEFAULT_TARGET_FREE_MIB)
    ap.add_argument("--release-mib", dest="release_mib", type=int, default=None)
    ap.add_argument("--demote-all", dest="demote_all", action="store_true")
    ap.add_argument("--offline", action="store_true", help="read, fold, pack, measure: and stop (no door is called)")
    ap.add_argument("--post-health", dest="post_health", action="store_true",
                    help="after an install, ask GET /health and revert if it answers other than 200")
    ap.add_argument("--packer", default=None, help="the split_l3_cow_pack binary (default: found beside the engine)")
    ap.add_argument("--keep-work", dest="keep_work", action="store_true", help="leave the staged files behind")
    ap.add_argument("--json-out", dest="json_out", default="")
    args = ap.parse_args(list(argv))
    doc = run(model=args.model, base_url=args.base_url, ledger=args.ledger, seats=args.seats, max_seats=args.max_seats,
              gu_type=args.gu_type, dn_type=args.dn_type, min_cos=args.min_cos,
              min_cos_by_type=_min_cos_by_type(args.min_cos_by_type), lock_path=args.lock_path,
              state_dir=args.state_dir, out_dir=args.out_dir, target_free_mib=args.target_free_mib,
              release_mib=args.release_mib, demote_all=args.demote_all, offline=args.offline,
              post_health=args.post_health, packer=args.packer, keep_work=args.keep_work)
    if args.json_out:
        try:
            with open(args.json_out, "w", encoding="utf-8") as handle:
                json.dump(doc, handle, ensure_ascii=False, indent=1, sort_keys=True)
        except OSError:
            pass
    print(json.dumps(doc, ensure_ascii=False, indent=1, sort_keys=True))
    return 0 if doc.get("ok") else (2 if doc.get("action") in ("skipped", "aborted") else 1)


if __name__ == "__main__":
    sys.exit(_cli(sys.argv[1:]))
