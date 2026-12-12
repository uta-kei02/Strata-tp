"""One abstract connection contract, so an unseen model is a question and not a crash.

The existing adapter and recipe layers speak diffusion: ``describe_model`` names
planes, a VAE factor and a scheduler.  That vocabulary is exactly right for a
picture and exactly wrong for a speech codec nobody has bought yet.  This module
puts a thinner dialect in front of them -- three calls, no modality words -- so
the same closed loop (read the header, ask the reasoning model for glue, lint
it, *run* it in an isolated interpreter, repair, cache by structure) works for
any file that declares a tensor tree:

    inspect_match(header, intent)      -> is this the model that was asked for,
                                          and what shapes does the bridge need
    extract_teacher(model, request)    -> the conditioning the default encoder
                                          would have produced, once
    synthesize_output(model, cond, p)  -> the final artifact from a condition
                                          tensor and learned parameters

Nothing here names a picture, a waveform, an architecture or a vendor.  A
condition is a float tensor; an artifact is a float tensor.  What those *mean*
is decided by the header and by the caller's :class:`CapabilityIntent`, both of
which are data.

Verification is the part that earns trust.  A contract file that merely parses
is refused: a child interpreter with no CUDA fabricates random weights from the
header's own tensor table, calls the three hooks, and demands a finite condition
of the declared shape, a finite artifact of the declared shape, an artifact that
*changes* when the condition changes, and a gradient that actually arrives.
Pass once, cache under the structural fingerprint, and the next turn costs one
checksum and zero reasoning calls.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import re

from . import adapter_synth, header_catalog
from . import eval_trace
from .header_catalog import (
    CapabilityIntent,
    structural_fingerprint,
)

#: The dialect version a contract file signs itself with.
MODALITY_ADAPTER_API_VERSION = 1

#: Hooks a contract must define, and the arguments each one takes.  Adding a
#: modality means adding nothing here; adding a *capability* does.
CONTRACT_HOOKS: Dict[str, int] = {
    "inspect_match": 2,
    "extract_teacher": 2,
    "synthesize_output": 3,
}
#: Allowed but checked the same way when present.
OPTIONAL_CONTRACT_HOOKS: Tuple[str, ...] = ()

MODES = adapter_synth.MODES
MODE_OFF = adapter_synth.MODE_OFF
MODE_AUTO = adapter_synth.MODE_AUTO
MODE_REQUIRE = adapter_synth.MODE_REQUIRE
SOURCE_BUILTIN = adapter_synth.SOURCE_BUILTIN
SOURCE_SYNTHESIZED = adapter_synth.SOURCE_SYNTHESIZED
SOURCE_CACHE = adapter_synth.SOURCE_CACHE

#: Where a verified connection lives under a state directory.
CONTRACT_DIR_NAME = "modality_contracts"
CONTRACT_FILE = "contract.py"
META_FILE = adapter_synth.META_FILE

DEFAULT_MAX_REPAIR_ROUNDS = int(adapter_synth.DEFAULT_MAX_REPAIR_ROUNDS)
DEFAULT_VERIFY_TIMEOUT_S = 120.0
DEFAULT_LLM_TIMEOUT_S = adapter_synth.DEFAULT_LLM_TIMEOUT_S
DEFAULT_LLM_MAX_TOKENS = 4096
DEFAULT_LLM_TEMPERATURE = 0.2

#: The probe is small on purpose: it proves the wiring, not the accuracy.
PROBE_SEED = 20261213
PROBE_MAX_ELEMENTS = 200000
PROBE_MAX_TENSOR_ROWS = 64
PROBE_MIN_DIM = 4
PROBE_MAX_DIM = 256
#: How far a condition is nudged to prove the artifact actually depends on it.
PROBE_COND_PERTURB = 0.05
#: A gradient whose largest component is below this never really arrived.
PROBE_GRAD_FLOOR = 1e-9
PROBE_OPTIMIZER_STEPS = 6


class ContractSynthError(RuntimeError):
    """A connection contract could not be read, generated or verified."""


# --------------------------------------------------------------------------- #
# 1. the contract text the reasoning model is handed
# --------------------------------------------------------------------------- #
CONTRACT = '''\
You write ONE python file: the connection between an unknown model file and a
learner that has never seen it.  You may not assume the model is an image model,
an audio model or any particular architecture.  The only facts you get are the
tensor names, shapes and dtypes the file itself declares.

The file must contain, at module level and nothing else but defs and constants:

    MODALITY_ADAPTER_API_VERSION = 1

    def inspect_match(header, intent):
        # header: dict with "name", "format", "n_tensors", "dtypes",
        #         "prefixes" and "tensors" (a list of {"name","shape","dtype"}).
        # intent: dict with "modality", "task", "hints", "requirements".
        # Return a dict: {"ok": bool, "reasons": [str, ...], "spec": {...}}
        # "spec" MUST contain "cond_shape" and "output_shape" -- lists of
        # positive integers -- and MAY contain "input_shape" and "params"
        # (a dict of parameter name -> shape list).  Derive every number from
        # the header; never invent a size that the file does not imply.

    def extract_teacher(model, request):
        # model: dict {"tensors": {name: torch.Tensor}, "spec": <the spec you
        #        returned>, "header": the header dict}.  The tensors are real
        #        shapes with probe values, not the trained weights.
        # request: dict {"input_shape", "cond_shape", "output_shape", "seed",
        #               "batch", "input" (a tensor when input_shape was given)}.
        # Return ONE float tensor whose shape equals spec["cond_shape"].
        # This is the conditioning the model's own default encoder would have
        # handed over: pool, read or project from model["tensors"] and
        # request["input"].

    def synthesize_output(model, cond_tensor, params):
        # cond_tensor: float tensor of spec["cond_shape"].
        # params: dict name -> float tensor, for every name in spec["params"]
        #         (an empty dict when you declared none).
        # Return ONE float tensor whose shape equals spec["output_shape"].
        # It must DEPEND on cond_tensor: changing the condition must change the
        # answer.  It must stay finite, and a backward pass through it must
        # deliver a finite, non-zero gradient.

Hard rules, enforced before the file is ever imported:
  * imports only from: __future__, math, typing, torch, numpy, xmoe_rw.*
  * no open/exec/eval/compile/__import__/globals/locals/vars/getattr/setattr/
    delattr/super/type, no subprocess, no file or network access
  * nothing may run at import time except defs, constants and if/try blocks
  * every shape, dim and stride comes from the header or from a constant you
    derive from it -- no product name, no architecture name, no hard-coded
    number a different file could not also satisfy
  * float32 tensors only; never return a python number, a list or a tuple
'''

_TRUNCATION_NOTE = adapter_synth.TRUNCATION_NOTE


# --------------------------------------------------------------------------- #
# 2. what a header row says when a contract asks
# --------------------------------------------------------------------------- #
def _clamped_dim(value: Any, fallback: int) -> int:
    try:
        number = int(value)
    except Exception:  # pragma: no cover - exotic shape entry
        return int(fallback)
    if number <= 0:
        return int(fallback)
    return min(int(PROBE_MAX_DIM), number)


def _tensor_rows(header: Mapping[str, Any], *, limit: int = PROBE_MAX_TENSOR_ROWS) -> List[dict[str, Any]]:
    rows: List[dict[str, Any]] = []
    for row in list(dict(header or {}).get("tensors") or []):
        if not isinstance(row, Mapping):
            continue
        shape = [int(dim) for dim in list(row.get("shape") or []) if int(dim) > 0]
        if not shape:
            continue
        rows.append(
            {
                "name": str(row.get("name") or ""),
                "shape": shape,
                "dtype": str(row.get("dtype") or "F32"),
            }
        )
        if len(rows) >= int(limit):
            break
    return rows


def contract_header_summary(header_row: Mapping[str, Any]) -> dict[str, Any]:
    """The view of a catalogue row that a contract is allowed to reason over.

    A catalogue row deliberately has no shapes -- ``prefixes`` only counts
    elements -- so a caller that built one through :mod:`header_catalog` hands
    the shapes in separately under ``tensors``.  Base name, never a path.
    """
    given = dict(header_row or {})
    rows = _tensor_rows(given)
    out: dict[str, Any] = {
        "name": str(given.get("name") or ""),
        "format": str(given.get("format") or ""),
        "n_tensors": int(given.get("n_tensors") or len(rows)),
        "payload_bytes": int(given.get("payload_bytes") or 0),
        "dtypes": dict(given.get("dtypes") or {}),
        "prefixes": dict(given.get("prefixes") or {}),
        "architecture": str(given.get("architecture") or ""),
        "metadata_keys": [str(key) for key in list(given.get("metadata_keys") or [])],
        "tensors": rows,
    }
    return out


def _largest_matrix(rows: Sequence[Mapping[str, Any]]) -> Tuple[int, int, str]:
    """The widest 2-D declaration in the file, as ``(rows, cols, name)``.

    Two axes is the smallest thing both a weight matrix and a filter bank share,
    so it is the only honest place to take a probe width from.  Ranked by element
    count, ties by name, so the answer is stable across re-saves.
    """
    best = (0, 0, "")
    best_elements = 0
    for row in rows:
        shape = [int(dim) for dim in list(row.get("shape") or [])]
        if len(shape) < 2:
            continue
        elements = shape[-2] * shape[-1]
        if elements > best_elements:
            best_elements = elements
            best = (shape[-2], shape[-1], str(row.get("name") or ""))
    return best


def default_probe_spec(header_row: Mapping[str, Any]) -> dict[str, Any]:
    """A spec derived from structure alone, for a contract that declares none.

    Used by the probe when a generated :func:`inspect_match` answers ``ok`` but
    leaves a shape out, and by the builtin bridge.  Every number comes from the
    file: the widest pair of axes in the tensor table.  When the table holds no
    two axes at all, the fallback is a count of what *is* there -- never a
    remembered product size.
    """
    summary = contract_header_summary(header_row)
    rows = list(summary.get("tensors") or [])
    wide_rows, wide_cols, _name = _largest_matrix(rows)
    n_tensors = max(1, int(summary.get("n_tensors") or len(rows) or 1))
    if wide_rows <= 0 or wide_cols <= 0:
        wide_cols = min(PROBE_MAX_DIM, max(PROBE_MIN_DIM, n_tensors))
        wide_rows = min(PROBE_MAX_DIM, max(PROBE_MIN_DIM, n_tensors * 2))
    rows = _clamped_dim(wide_rows, PROBE_MIN_DIM)
    cols = _clamped_dim(wide_cols, PROBE_MIN_DIM)
    return {
        "input_shape": [1, rows],
        "cond_shape": [1, cols],
        "output_shape": [1, rows],
        "params": {"bridge": [cols, rows]},
    }


# --------------------------------------------------------------------------- #
# 3. lint, using the same blunt gate the adapters already pass
# --------------------------------------------------------------------------- #
def lint_contract(source: str) -> dict[str, Any]:
    """Refuse unsafe or non-conforming python *before* importing it.

    The rules are :mod:`adapter_synth`'s rules -- they were written for code the
    reasoning model produced about code it had never seen -- with the contract's
    own version constant and hook table.
    """
    return adapter_synth.lint_source(
        source,
        version_const="MODALITY_ADAPTER_API_VERSION",
        required_hooks=CONTRACT_HOOKS,
        optional_hooks=OPTIONAL_CONTRACT_HOOKS,
        filename=CONTRACT_FILE,
        kind="contract",
    )


def build_contract_messages(
    header_summary: Mapping[str, Any],
    intent: CapabilityIntent | Mapping[str, Any] | None,
    *,
    repair: Optional[Sequence[str]] = None,
) -> list[dict[str, str]]:
    """Ask for the glue.  The header is trimmed to what a bridge can use.

    The shortlist of tensor rows is capped: a 400-tensor file does not need 400
    lines of context to state its widest axis, and a long prompt is a slow
    answer, not a better one.
    """
    wanted = (
        intent
        if isinstance(intent, CapabilityIntent)
        else CapabilityIntent.from_mapping(intent)
    )
    summary = contract_header_summary(header_summary)
    rows = list(summary.get("tensors") or [])
    wide_rows, wide_cols, wide_name = _largest_matrix(rows)
    head = {
        "name": summary["name"],
        "format": summary["format"],
        "n_tensors": summary["n_tensors"],
        "dtypes": {
            str(dtype): {
                "count": int(dict(facts or {}).get("count") or 0),
                "bytes": int(dict(facts or {}).get("bytes") or 0),
            }
            for dtype, facts in sorted(dict(summary.get("dtypes") or {}).items())
        },
        "prefixes": {
            str(key): {
                "count": int(dict(facts or {}).get("count") or 0),
                "elements": int(dict(facts or {}).get("elements") or 0),
                "max_rank": int(dict(facts or {}).get("max_rank") or 0),
            }
            for key, facts in sorted(dict(summary.get("prefixes") or {}).items())[:24]
        },
        "metadata_keys": list(summary.get("metadata_keys") or [])[:24],
        "widest_matrix": {
            "name": wide_name,
            "shape": [wide_rows, wide_cols],
        },
        "tensors": rows[:PROBE_MAX_TENSOR_ROWS],
    }
    if repair:
        head["widest_matrix"]["shape"] = [
            _clamped_dim(wide_rows, PROBE_MIN_DIM),
            _clamped_dim(wide_cols, PROBE_MIN_DIM),
        ]
    user = (
        "Header facts:\n"
        + json.dumps(head, sort_keys=True, ensure_ascii=True)[: PROBE_MAX_TENSOR_ROWS * 120]
        + "\n\nRequested capability:\n"
        + json.dumps(wanted.as_dict(), sort_keys=True, ensure_ascii=True)
        + "\n\nReturn the whole file inside one python fence."
    )
    messages = [
        {"role": "system", "content": CONTRACT},
        {"role": "user", "content": user},
    ]
    if repair:
        messages.append(
            {
                "role": "user",
                "content": "Your previous file failed.  Problems:\n- "
                + "\n- ".join(str(row)[: 300] for row in list(repair)[: 8])
                + "\nReturn the whole corrected file inside one python fence.",
            }
        )
    return messages


# --------------------------------------------------------------------------- #
# 4. the builtin bridge: a contract that always runs, and says it is a fallback
# --------------------------------------------------------------------------- #
BUILTIN_CONTRACT = '''\
"""The fallback bridge.  It names no model, so it fits none of them exactly."""

from __future__ import annotations

import torch

MODALITY_ADAPTER_API_VERSION = 1

_MIN_DIM = 4
_MAX_DIM = 256


def _dim(value, fallback):
    try:
        number = int(value)
    except Exception:
        return int(fallback)
    if number <= 0:
        return int(fallback)
    if number > _MAX_DIM:
        return _MAX_DIM
    return number


def _widest(tensors):
    best = (0, 0)
    for row in list(tensors or []):
        shape = list(row.get("shape") or [])
        if len(shape) < 2:
            continue
        rows = int(shape[-2])
        cols = int(shape[-1])
        if rows * cols > best[0] * best[1]:
            best = (rows, cols)
    return best


def inspect_match(header, intent):
    tensors = list((header or {}).get("tensors") or [])
    reasons = []
    if not tensors:
        return {"ok": False, "reasons": ["the header declares no tensors"], "spec": {}}
    wide_rows, wide_cols = _widest(tensors)
    n_tensors = int((header or {}).get("n_tensors") or len(tensors))
    if wide_rows <= 0 or wide_cols <= 0:
        wide_cols = min(_MAX_DIM, max(_MIN_DIM, n_tensors))
        wide_rows = min(_MAX_DIM, max(_MIN_DIM, n_tensors * 2))
        reasons.append("no two-axis tensor, so the probe width is a count")
    else:
        reasons.append("width taken from the widest declared pair of axes")
    reasons.append("fallback bridge: structure only, no learned mapping")
    rows = _dim(wide_rows, _MIN_DIM)
    cols = _dim(wide_cols, _MIN_DIM)
    return {
        "ok": True,
        "reasons": reasons,
        "spec": {
            "input_shape": [1, rows],
            "cond_shape": [1, cols],
            "output_shape": [1, rows],
            "params": {"bridge": [cols, rows]},
        },
    }


def _matrix(model, cols, rows):
    tensors = dict((model or {}).get("tensors") or {})
    best = None
    best_elements = 0
    for name in sorted(tensors):
        value = tensors[name]
        if not isinstance(value, torch.Tensor):
            continue
        shape = list(value.shape)
        if len(shape) < 2:
            continue
        elements = int(shape[-2]) * int(shape[-1])
        if elements > best_elements:
            best_elements = elements
            best = value
    if best is None:
        return torch.zeros(1, cols, dtype=torch.float32).repeat(rows, 1).t()
    flat = best.reshape(-1).to(torch.float32)
    need = int(cols) * int(rows)
    if flat.numel() >= need:
        take = flat[:need]
    else:
        reps = int(need // max(1, flat.numel())) + 1
        take = flat.repeat(reps)[:need]
    return take.reshape(cols, rows)


def extract_teacher(model, request):
    spec = dict((model or {}).get("spec") or {})
    shape = [int(v) for v in list(spec.get("cond_shape") or [1, _MIN_DIM])]
    cols = _dim(shape[-1], _MIN_DIM)
    tensors = dict((model or {}).get("tensors") or {})
    pool = []
    for name in sorted(tensors):
        value = tensors[name]
        if not isinstance(value, torch.Tensor):
            continue
        flat = value.reshape(-1).to(torch.float32)
        if flat.numel() <= 0:
            continue
        pad = cols - int(flat.numel()) % cols
        if pad == cols:
            pad = 0
        if pad:
            flat = torch.cat([flat, torch.zeros(pad, dtype=torch.float32)])
        pool.append(flat.reshape(-1, cols).mean(dim=0))
    if pool:
        head = pool[0]
        while int(head.numel()) < cols:
            head = torch.cat([head, head])
        cond = head[:cols]
    else:
        cond = torch.ones(cols, dtype=torch.float32)
    extra = request.get("input") if isinstance(request, dict) else None
    if isinstance(extra, torch.Tensor) and extra.numel() > 0:
        edge = extra.reshape(-1).to(torch.float32)
        edge = edge[-cols:] if int(edge.numel()) >= cols else torch.cat(
            [torch.zeros(cols - int(edge.numel()), dtype=torch.float32), edge]
        )
        cond = cond + edge
    out = cond.reshape(1, cols)
    tail = [int(v) for v in shape[:-1]]
    if len(tail) == 1 and int(tail[0]) > 0:
        out = out.repeat(int(tail[0]), 1)
    return out.to(torch.float32)


def synthesize_output(model, cond_tensor, params):
    spec = dict((model or {}).get("spec") or {})
    shape = [int(v) for v in list(spec.get("output_shape") or [1, _MIN_DIM])]
    rows = _dim(shape[-1], _MIN_DIM)
    cols = int(cond_tensor.shape[-1]) if isinstance(cond_tensor, torch.Tensor) else rows
    table = dict(params or {})
    bridge = table.get("bridge")
    if not isinstance(bridge, torch.Tensor):
        bridge = _matrix(model, cols, rows)
    else:
        bridge = bridge.to(torch.float32)
        if list(bridge.shape) != [cols, rows]:
            bridge = bridge.reshape(-1)[: cols * rows]
            flat = bridge
            need = cols * rows
            if int(flat.numel()) < need:
                flat = torch.cat([flat, torch.zeros(need - int(flat.numel()), dtype=torch.float32)])
            bridge = flat[:need].reshape(cols, rows)
    cond = cond_tensor.to(torch.float32)
    if int(cond.shape[-1]) != cols:
        cond = cond.reshape(-1)
        pad = cols - int(cond.numel()) % cols
        if pad == cols:
            pad = 0
        if pad:
            cond = torch.cat([cond, torch.zeros(pad, dtype=torch.float32)])
        cond = cond.reshape(1, cols)
    out = cond.matmul(bridge)
    tail = [int(v) for v in shape[:-1]]
    if len(tail) == 1 and int(tail[0]) > 0 and int(out.shape[0]) != int(tail[0]):
        out = out.repeat(int(tail[0]), 1)
    return out.to(torch.float32)
'''


# --------------------------------------------------------------------------- #
# 5. the child interpreter that actually runs the three hooks
# --------------------------------------------------------------------------- #
_CONTRACT_HARNESS = r'''
"""Run one contract against fabricated weights, and grade what came back."""

import importlib.util
import json
import math
import sys
from pathlib import Path

import torch

import warnings

# A third-party deprecation note is not a contract failure; only the probe's
# own verdict is.  Without this, a UserWarning would veto a clean bridge.
warnings.filterwarnings("ignore")

out = {"ok": False, "checks": [], "spec": {}, "error": "", "elapsed_sec": 0.0}

# Fabricated probes stay small: no probe may dwarf the shapes it is grading.
PROBE_MAX_FABRICATED = 8192


def check(name, ok, detail=""):
    out["checks"].append({"name": str(name), "ok": bool(ok), "detail": str(detail)[:220]})


def emit():
    print(json.dumps(out, sort_keys=True))


def brief(text, limit=240):
    return str(text).replace("\n", " ").strip()[: int(limit)]


def crash(kind, value, tb):
    out["error"] = brief("%s: %s" % (kind, value))
    tail = [line.strip() for line in (tb or "").splitlines() if line.strip()][-3:]
    if tail:
        out["error"] = brief(out["error"] + " | " + " | ".join(tail))
    emit()
    raise SystemExit(0)


def shape_ok(shape, want):
    shape = [int(v) for v in list(shape)]
    want = [int(v) for v in list(want)]
    if len(shape) != len(want):
        return False
    for got, expected in zip(shape, want):
        if int(expected) > 0 and got != int(expected):
            return False
    return True


def sane_shape(shape, cap):
    if not shape or len(shape) > 4:
        return False
    total = 1
    for dim in shape:
        dim = int(dim)
        if dim <= 0 or dim > 4096:
            return False
        total *= dim
    return total <= int(cap)


def finite(value):
    if not isinstance(value, torch.Tensor):
        return False
    if not torch.is_floating_point(value):
        return False
    return bool(torch.isfinite(value).all().item())


def grad_arrived(value):
    grad = getattr(value, "grad", None)
    if grad is None or not isinstance(grad, torch.Tensor):
        return False
    if not bool(torch.isfinite(grad).all().item()):
        return False
    return bool(float(grad.abs().max().item()) > float(GRAD_FLOOR))


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, str(path))
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def read_tensor(row):
    return torch.randn([int(v) for v in list(row["shape"])]).to(torch.float32)


def main():
    global GRAD_FLOOR
    contract_path = Path(sys.argv[1])
    spec_path = Path(sys.argv[2])
    spec = json.loads(spec_path.read_text(encoding="utf-8"))
    GRAD_FLOOR = float(spec["probe"].get("grad_floor", 1e-9))
    header = dict(spec.get("header") or {})
    intent = dict(spec.get("intent") or {})
    max_elements = int(spec["probe"].get("max_elements", 200000))
    torch.manual_seed(int(spec["probe"].get("seed", 0)))

    module = load(contract_path, "xmoe_contract_under_test")
    check("api_version", int(getattr(module, "MODALITY_ADAPTER_API_VERSION", 0) or 0)
          == int(spec["api_version"]), getattr(module, "MODALITY_ADAPTER_API_VERSION", None))
    hooks = {}
    for name, arity in dict(spec["required"]).items():
        fn = getattr(module, name, None)
        hooks[name] = fn
        check("hook_" + name, callable(fn), type(fn).__name__ if fn else "missing")
    if not all(callable(fn) for fn in hooks.values()):
        out["error"] = "the contract does not define every required hook"
        emit()
        return

    matched = hooks["inspect_match"](header, intent)
    check("inspect_match_returns_object", isinstance(matched, dict), type(matched).__name__)
    if not isinstance(matched, dict):
        out["error"] = "inspect_match must return an object"
        emit()
        return
    check("inspect_match_ok", bool(matched.get("ok")), brief(matched.get("reasons")))
    declared = matched.get("spec")
    if not isinstance(declared, dict) or not declared:
        declared = dict(spec.get("fallback_spec") or {})
        check("spec_from_fallback", True, "inspect_match declared no spec")
    cond_shape = [int(v) for v in list(declared.get("cond_shape") or [])]
    out_shape = [int(v) for v in list(declared.get("output_shape") or [])]
    in_shape = [int(v) for v in list(declared.get("input_shape") or [])]
    params_declared = dict(declared.get("params") or {})
    check("cond_shape_declared", sane_shape(cond_shape, max_elements), cond_shape)
    check("output_shape_declared", sane_shape(out_shape, max_elements), out_shape)
    if not sane_shape(cond_shape, max_elements) or not sane_shape(out_shape, max_elements):
        out["error"] = "the declared shapes are unusable"
        emit()
        return
    out["spec"] = {
        "cond_shape": cond_shape,
        "output_shape": out_shape,
        "input_shape": in_shape,
        "params": {str(key): [int(v) for v in list(value)]
                   for key, value in params_declared.items()},
    }

    tensors = {}
    budget = int(max_elements)
    declared_rows = list(header.get("tensors") or [])
    for row in declared_rows:
        shape = [max(1, min(int(v), 24)) for v in list(row.get("shape") or [])[:4]]
        while len(shape) > 1:
            total = 1
            for dim in shape:
                total *= dim
            if total <= PROBE_MAX_FABRICATED:
                break
            top = max(range(len(shape)), key=lambda idx: shape[idx])
            shape[top] = max(1, shape[top] // 2)
        total = 1
        for dim in shape:
            total *= dim
        if total > budget:
            break
        budget -= total
        tensors[str(row.get("name") or ("t%d" % len(tensors)))] = read_tensor({"shape": shape})
    if not tensors:
        spare_rows = max(1, int(out_shape[-1])) if out_shape else 8
        spare_cols = max(1, int(cond_shape[-1])) if cond_shape else 8
        tensors["probe.matrix"] = read_tensor({"shape": [spare_rows, spare_cols]})
    check("fabricated_weights_present", bool(tensors), "%d rows declared" % len(declared_rows))

    request = {
        "input_shape": in_shape,
        "cond_shape": cond_shape,
        "output_shape": out_shape,
        "seed": int(spec["probe"].get("seed", 0)),
        "batch": int(in_shape[0]) if in_shape else 1,
        "intent": intent,
    }
    if in_shape and sane_shape(in_shape, max_elements):
        request["input"] = torch.randn(in_shape).to(torch.float32)
    model = {"tensors": tensors, "spec": declared, "header": header}

    cond = hooks["extract_teacher"](model, request)
    check("teacher_is_tensor", isinstance(cond, torch.Tensor), type(cond).__name__)
    check("teacher_finite", finite(cond), "" if not isinstance(cond, torch.Tensor) else list(cond.shape))
    check("teacher_shape_matches_spec", isinstance(cond, torch.Tensor)
          and shape_ok(cond.shape, cond_shape),
          "" if not isinstance(cond, torch.Tensor) else list(cond.shape))
    if not out["checks"][-1]["ok"]:
        out["error"] = "extract_teacher did not return the declared condition shape"
        emit()
        return

    params = {}
    for name, shape in out["spec"]["params"].items():
        if not sane_shape(shape, max_elements):
            continue
        leaf = torch.randn(shape).to(torch.float32)
        params[str(name)] = leaf.requires_grad_(True)
    if not params:
        spare = torch.randn([cond_shape[-1], out_shape[-1]]).to(torch.float32)
        params["bridge"] = spare.requires_grad_(True)

    produced = hooks["synthesize_output"](model, cond, params)
    check("artifact_is_tensor", isinstance(produced, torch.Tensor), type(produced).__name__)
    check("artifact_finite", finite(produced), "" if not isinstance(produced, torch.Tensor) else list(produced.shape))
    check("artifact_shape_matches_spec", isinstance(produced, torch.Tensor)
          and shape_ok(produced.shape, out_shape),
          "" if not isinstance(produced, torch.Tensor) else list(produced.shape))
    if not out["checks"][-1]["ok"]:
        out["error"] = "synthesize_output did not return the declared output shape"
        emit()
        return

    moved = torch.randn(cond.shape).mul(float(spec["probe"].get("perturb", 0.05)))
    other = hooks["synthesize_output"](model, cond + moved, params)
    delta = 0.0
    if isinstance(other, torch.Tensor) and tuple(other.shape) == tuple(produced.shape):
        delta = float((other - produced).abs().max().item())
    check("artifact_depends_on_condition", math.isfinite(delta) and delta > 1e-6, delta)

    leaf_cond = cond.detach().clone().requires_grad_(True)
    answer = hooks["synthesize_output"](model, leaf_cond, params)
    check("answer_finite_for_grad", finite(answer), "" if not isinstance(answer, torch.Tensor) else list(answer.shape))
    if isinstance(answer, torch.Tensor):
        loss = answer.reshape(-1).to(torch.float32).square().mean()
        check("loss_is_finite_scalar", bool(torch.isfinite(loss).item()), float(loss.detach()))
        if bool(torch.isfinite(loss).item()) and bool(loss.requires_grad):
            loss.backward()
            check("condition_grad_arrived", grad_arrived(leaf_cond),
                  None if leaf_cond.grad is None else float(leaf_cond.grad.abs().max()))
            best = 0.0
            for value in params.values():
                grad = getattr(value, "grad", None)
                if isinstance(grad, torch.Tensor) and bool(torch.isfinite(grad).all().item()):
                    best = max(best, float(grad.abs().max().item()))
            check("parameter_grad_arrived", best > float(GRAD_FLOOR), best)
        else:
            check("condition_grad_arrived", False, "the loss was detached from the condition")
            check("parameter_grad_arrived", False, "the loss was detached from the condition")

    learnable = {name: value for name, value in params.items()
                 if isinstance(value, torch.Tensor)}
    if learnable:
        solver = torch.optim.Adam(list(learnable.values()), lr=1e-2)
        goal = torch.randn(out_shape).to(torch.float32)
        first = 0.0
        last = 0.0
        for index in range(int(spec["probe"].get("optimizer_steps", 0))):
            guess = hooks["synthesize_output"](model, cond.detach(), learnable)
            if not finite(guess) or tuple(guess.shape) != tuple(goal.shape):
                break
            cost = (guess.reshape(-1).to(torch.float32) - goal.reshape(-1)).square().mean()
            if not bool(torch.isfinite(cost).item()):
                break
            if index == 0:
                first = float(cost)
            last = float(cost)
            solver.zero_grad(set_to_none=True)
            cost.backward()
            solver.step()
        ok_step = first > 0.0 and math.isfinite(last) and last <= (first * 2.0) + 1e-6
        check("optimizer_step_healthy", ok_step, "first=%.6g last=%.6g" % (first, last))

    bad = [row["name"] for row in out["checks"] if not row["ok"]]
    out["ok"] = not bad
    if bad:
        out["error"] = "failed checks: " + ", ".join(bad)
    emit()


if __name__ == "__main__":
    try:
        main()
    except SystemExit:
        raise
    except BaseException as exc:  # noqa: BLE001 - the child must always answer
        import traceback
        crash(type(exc).__name__, exc, traceback.format_exc())
'''


def _harness_python(python: Optional[str] = None) -> str:
    return str(python or adapter_synth._harness_python(None))


def _src_root() -> str:
    return str(Path(__file__).resolve().parent.parent)


def _failure_tail(text: Any, limit: int = 600) -> str:
    lines = [line.strip() for line in str(text or "").splitlines() if line.strip()]
    if not lines:
        return ""
    if any("Traceback (most recent call last)" in line for line in lines):
        page = [line for line in lines if CONTRACT_FILE in line]
        tail = lines[-4:]
        if page and not any(CONTRACT_FILE in line for line in tail):
            tail = [page[-1]] + tail
        lines = tail
    return " | ".join(lines)[: int(limit)]


def _looks_like_crash(text: Any) -> bool:
    """A note on stderr is noise until it carries a traceback."""
    return "Traceback (most recent call last)" in str(text or "")


def run_contract_isolated_checks(
    source: str,
    header_row: Mapping[str, Any],
    *,
    intent: CapabilityIntent | Mapping[str, Any] | None = None,
    timeout: float = DEFAULT_VERIFY_TIMEOUT_S,
    python: Optional[str] = None,
    max_elements: int = PROBE_MAX_ELEMENTS,
) -> dict[str, Any]:
    """Run one contract on a *separate interpreter* with no CUDA and fabricated weights.

    The child builds its stand-in tensors from the header's own declared shapes,
    so a glue file that invented a width gets a shape mismatch rather than a
    compliment.  It then requires: a finite condition, a finite artifact, an
    artifact that moves when the condition moves, a gradient that arrives at both
    the condition and the parameters, and six Adam steps that do not blow up.
    """
    if not str(source or "").strip():
        return {
            "ok": False,
            "errors": ["the contract is empty"],
            "checks": [],
            "spec": {},
            "elapsed_sec": 0.0,
            "returncode": None,
        }
    wanted = (
        intent
        if isinstance(intent, CapabilityIntent)
        else CapabilityIntent.from_mapping(intent)
    )
    summary = contract_header_summary(header_row)
    workdir = Path(tempfile.mkdtemp(prefix="xmoe-contract-verify-"))
    contract_path = workdir / CONTRACT_FILE
    spec_path = workdir / "spec.json"
    harness_path = workdir / "harness.py"
    try:
        contract_path.write_text(source, encoding="utf-8")
        harness_path.write_text(_CONTRACT_HARNESS, encoding="utf-8")
        spec = {
            "api_version": int(MODALITY_ADAPTER_API_VERSION),
            "required": dict(CONTRACT_HOOKS),
            "header": json.loads(json.dumps(summary, sort_keys=True, default=str)),
            "intent": json.loads(json.dumps(wanted.as_dict(), sort_keys=True, default=str)),
            "fallback_spec": default_probe_spec(summary),
            "probe": {
                "seed": int(PROBE_SEED),
                "max_elements": int(max_elements),
                "perturb": float(PROBE_COND_PERTURB),
                "grad_floor": float(PROBE_GRAD_FLOOR),
                "optimizer_steps": int(PROBE_OPTIMIZER_STEPS),
            },
        }
        spec_path.write_text(json.dumps(spec, sort_keys=True), encoding="utf-8")

        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = ""
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        existing = str(env.get("PYTHONPATH") or "")
        parts = [_src_root()] + ([existing] if existing else [])
        env["PYTHONPATH"] = os.pathsep.join(parts)
        started = time.perf_counter()
        try:
            completed = subprocess.run(
                [_harness_python(python), str(harness_path), str(contract_path), str(spec_path)],
                capture_output=True,
                text=True,
                timeout=float(timeout),
                env=env,
                cwd=str(workdir),
            )
        except subprocess.TimeoutExpired:
            return {
                "ok": False,
                "errors": [f"the contract did not answer within {float(timeout):.0f}s"],
                "checks": [],
                "spec": {},
                "elapsed_sec": round(time.perf_counter() - started, 3),
                "returncode": None,
            }
        except OSError as exc:
            return {
                "ok": False,
                "errors": [f"the verifier could not start: {exc}"],
                "checks": [],
                "spec": {},
                "elapsed_sec": round(time.perf_counter() - started, 3),
                "returncode": None,
            }
        elapsed = round(time.perf_counter() - started, 3)
        payload: dict[str, Any] = {}
        for line in reversed(str(completed.stdout or "").strip().splitlines()):
            try:
                parsed = json.loads(line)
            except ValueError:
                continue
            if isinstance(parsed, dict):
                payload = parsed
                break
        if not payload:
            return {
                "ok": False,
                "errors": [
                    _failure_tail(completed.stderr) or f"the verifier said nothing (rc={completed.returncode})"
                ],
                "checks": [],
                "spec": {},
                "elapsed_sec": elapsed,
                "returncode": completed.returncode,
            }
        checks = [row for row in list(payload.get("checks") or []) if isinstance(row, dict)]
        errors = []
        if not payload.get("ok"):
            named = [
                "%s%s" % (row.get("name"), (": " + str(row["detail"])) if row.get("detail") else "")
                for row in checks
                if not row.get("ok")
            ]
            errors = [str(payload.get("error") or "the contract failed its probe")]
            errors.extend(name for name in named if name)
        tail = _failure_tail(completed.stderr)
        if tail and not errors and _looks_like_crash(completed.stderr):
            errors.append("the child wrote to stderr: " + tail)
        return {
            "ok": bool(payload.get("ok")) and not errors,
            "errors": errors[: 12],
            "checks": checks,
            "spec": dict(payload.get("spec") or {}),
            "reasons": [str(row) for row in list(payload.get("reasons") or [])][: 12],
            "elapsed_sec": float(payload.get("elapsed_sec") or elapsed),
            "returncode": completed.returncode,
        }
    finally:
        for victim in (contract_path, spec_path, harness_path):
            try:
                victim.unlink()
            except OSError:
                pass
        try:
            workdir.rmdir()
        except OSError:
            pass


# --------------------------------------------------------------------------- #
# 6. reading a header the way a bridge needs it
# --------------------------------------------------------------------------- #
def header_tensor_rows(path: str | Path, *, limit: int = PROBE_MAX_TENSOR_ROWS) -> list[dict[str, Any]]:
    """``name`` / ``shape`` / ``dtype`` straight out of one file header.

    :func:`header_catalog.read_header_row` keeps its rows shape-free on purpose:
    a catalogue of hundreds of files stays small that way.  A bridge needs the
    widths, so this reads the same header a second time and returns the raw
    declarations.  Nothing is loaded but the header.
    """
    source = Path(str(path))
    rows: List[dict[str, Any]] = []
    suffix = source.suffix.lower().lstrip(".")
    try:
        if suffix == header_catalog.FORMAT_SAFETENSORS:
            header = header_catalog.read_safetensors_header(source)
            for entry in header.tensors:
                rows.append(
                    {
                        "name": str(entry.name),
                        "shape": [int(dim) for dim in list(entry.shape)],
                        "dtype": str(entry.dtype),
                    }
                )
                if len(rows) >= int(limit):
                    break
        elif suffix == header_catalog.FORMAT_GGUF:
            header = header_catalog.read_gguf_header(source)
            for info in header.tensors:
                rows.append(
                    {
                        "name": str(info.name),
                        "shape": [int(dim) for dim in list(info.dims)],
                        "dtype": str(info.type_name),
                    }
                )
                if len(rows) >= int(limit):
                    break
    except (header_catalog.SafetensorsError, header_catalog.GgufError, OSError) as exc:
        raise ContractSynthError(f"{source.name}: header read failed ({exc!r})") from exc
    return rows


def header_for_bridge(
    path: str | Path,
    *,
    tensors: Optional[Sequence[Mapping[str, Any]]] = None,
) -> dict[str, Any]:
    """A catalogue row plus the tensor declarations a contract can reason over."""
    source = Path(str(path))
    row = dict(header_catalog.read_header_row(source))
    if str(row.get("error") or ""):
        raise ContractSynthError(f"{source.name}: {row['error']}")
    row["tensors"] = list(tensors) if tensors is not None else header_tensor_rows(source)
    return row


def _as_summary(
    header: str | Path | Mapping[str, Any],
    *,
    tensors: Optional[Sequence[Mapping[str, Any]]] = None,
) -> dict[str, Any]:
    """Normalise a path, a catalogue row, or a row-plus-shapes into one summary."""
    if isinstance(header, (str, Path)):
        raw = header_for_bridge(header, tensors=tensors)
    else:
        raw = dict(header or {})
        if tensors is not None:
            raw = dict(raw)
            raw["tensors"] = list(tensors)
        elif not list(raw.get("tensors") or []):
            recorded = str(raw.get("path") or "")
            if recorded and Path(recorded).is_file():
                raw = dict(raw)
                raw["tensors"] = header_tensor_rows(recorded)
    return contract_header_summary(raw)


# --------------------------------------------------------------------------- #
# 7. grading a spec, so a happy answer cannot be an unusable one
# --------------------------------------------------------------------------- #
def _shape_list(value: Any) -> Optional[List[int]]:
    if not isinstance(value, (list, tuple)) or not value:
        return None
    out: List[int] = []
    for item in list(value):
        try:
            number = int(item)
        except Exception:
            return None
        if number <= 0:
            return None
        out.append(number)
    return out


def spec_problems(spec: Optional[Mapping[str, Any]]) -> List[str]:
    """Why a declared spec cannot drive a probe, or an empty list if it can."""
    table = dict(spec or {})
    problems: List[str] = []
    for key in ("cond_shape", "output_shape"):
        if _shape_list(table.get(key)) is None:
            problems.append(f"{key} must be a list of positive integers")
    params = table.get("params")
    if params is not None and not isinstance(params, Mapping):
        problems.append("params must map names to shapes")
    elif isinstance(params, Mapping):
        for name, shape in sorted(dict(params).items()):
            if _shape_list(shape) is None:
                problems.append(f"params.{name} must be a list of positive integers")
    return problems


def _shape_matches(shape: Sequence[int], want: Optional[Sequence[int]]) -> bool:
    wanted = _shape_list(want) if want is not None else None
    if not wanted:
        return True
    got = [int(v) for v in list(shape)]
    if len(got) != len(wanted):
        return False
    return all(int(w) <= 0 or int(g) == int(w) for g, w in zip(got, wanted))


def _graded_tensor(value: Any, want: Optional[Sequence[int]], who: str) -> Any:
    """One place where a contract's tensors are held to its own declaration."""
    import torch

    if not isinstance(value, torch.Tensor):
        raise ContractSynthError(f"{who} must return a tensor, got {type(value).__name__}")
    if not torch.is_floating_point(value):
        raise ContractSynthError(f"{who} must return a float tensor")
    if not bool(torch.isfinite(value).all().item()):
        raise ContractSynthError(f"{who} returned a non-finite tensor")
    if not _shape_matches(value.shape, want):
        raise ContractSynthError(
            f"{who} returned {list(value.shape)} but declared {list(_shape_list(want) or [])}"
        )
    return value


# --------------------------------------------------------------------------- #
# 8. the cache: one verified file per structural fingerprint
# --------------------------------------------------------------------------- #
def cache_dir_for(state_dir: str | Path, fingerprint: str) -> Path:
    return Path(str(state_dir)) / CONTRACT_DIR_NAME / str(fingerprint)


def cache_paths(state_dir: str | Path, fingerprint: str) -> dict[str, Path]:
    root = cache_dir_for(state_dir, fingerprint)
    return {"dir": root, "code": root / CONTRACT_FILE, "meta": root / META_FILE}


def commit_contract(
    state_dir: str | Path,
    fingerprint: str,
    code: str,
    *,
    model_name: str = "",
    llm_model: str = "",
    repair_rounds: int = 0,
    spec: Optional[Mapping[str, Any]] = None,
    checks: Optional[Sequence[Mapping[str, Any]]] = None,
) -> dict[str, Path]:
    """Publish a probe-passed contract plus the provenance a reader can audit."""
    paths = cache_paths(state_dir, fingerprint)
    declared = dict(spec or {})
    meta = {
        "fingerprint": str(fingerprint),
        "model_name": str(model_name),
        "llm_model": str(llm_model),
        "repair_rounds": int(repair_rounds),
        "verified_at": time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime()),
        "code_sha256": hashlib.sha256(code.encode("utf-8")).hexdigest(),
        "api_version": int(MODALITY_ADAPTER_API_VERSION),
        "spec": {
            str(key): _shape_list(value)
            for key, value in sorted(declared.items())
            if key == "params"
            or _shape_list(value) is not None
        },
        "checks": [
            {"name": str(row.get("name")), "ok": bool(row.get("ok"))}
            for row in list(checks or [])
            if isinstance(row, dict)
        ],
    }
    adapter_synth._atomic_write(paths["code"], code)
    adapter_synth._atomic_write(
        paths["meta"], json.dumps(meta, sort_keys=True, indent=2, default=str) + "\n"
    )
    return paths


def read_cached_contract(state_dir: str | Path, fingerprint: str) -> dict[str, Any]:
    """A cached contract is only as good as its checksum, lint and API version."""
    paths = cache_paths(state_dir, fingerprint)
    row: dict[str, Any] = {
        "ok": False,
        "code": "",
        "meta": {},
        "path": str(paths["code"]),
        "reason": "",
    }
    if not paths["code"].is_file():
        row["reason"] = "no cached contract for this structure"
        return row
    try:
        code = paths["code"].read_text(encoding="utf-8")
    except OSError as exc:
        row["reason"] = f"cached contract unreadable: {exc}"
        return row
    meta: dict[str, Any] = {}
    if paths["meta"].is_file():
        try:
            loaded = json.loads(paths["meta"].read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                meta = loaded
        except json.JSONDecodeError as exc:
            row["reason"] = f"cached meta.json is not valid JSON: {exc}"
            return row
    digest = hashlib.sha256(code.encode("utf-8")).hexdigest()
    stored = str(meta.get("code_sha256") or "")
    if not stored:
        row["reason"] = "the cached contract has no recorded checksum"
        return row
    if stored != digest:
        row["reason"] = "the cached file no longer matches its recorded checksum"
        return row
    lint = lint_contract(code)
    if not lint["ok"]:
        row["reason"] = "the cached file no longer passes the sandbox lint"
        row["errors"] = list(lint["errors"])
        return row
    if int(meta.get("api_version") or 0) != int(MODALITY_ADAPTER_API_VERSION):
        row["reason"] = (
            f"the cached contract was written for API v{meta.get('api_version')}, this "
            f"runtime is v{MODALITY_ADAPTER_API_VERSION}"
        )
        return row
    row.update({"ok": True, "code": code, "meta": meta, "code_sha256": digest})
    return row


def load_contract_module(path: str | Path, *, name_hint: str = "") -> Dict[str, Any]:
    """Import a linted, probe-passed file and hand back its hooks."""
    source = Path(path)
    code = source.read_text(encoding="utf-8")
    lint = lint_contract(code)
    if not lint["ok"]:
        raise ContractSynthError(
            f"{source.name} no longer passes the lint: " + "; ".join(lint["errors"])
        )
    module_name = "xmoe_contract_" + re.sub(r"[^0-9a-zA-Z]+", "_", str(name_hint or source.stem))
    namespace: Dict[str, Any] = {}
    try:
        exec(compile(code, str(source), "exec"), namespace)
    except Exception as exc:
        raise ContractSynthError(f"{source.name}: importing it raised {exc!r}") from exc
    found: Dict[str, Any] = {}
    for hook, arity in sorted(CONTRACT_HOOKS.items()):
        value = namespace.get(hook)
        if not callable(value):
            raise ContractSynthError(f"{source.name}: {hook} is not callable")
        found[hook] = value
        found[f"{hook}_arity"] = int(arity)
    found["MODULE_NAME"] = module_name
    found["MODALITY_ADAPTER_API_VERSION"] = namespace.get("MODALITY_ADAPTER_API_VERSION")
    return found


# --------------------------------------------------------------------------- #
# 9. the handle the caller drives
# --------------------------------------------------------------------------- #
class ContractHandle:
    """A verified contract, plus the guards a caller should not have to write.

    The file was graded once in a child process against fabricated weights.  The
    tensors it sees now are real ones, so every call out of here is re-checked
    against the shapes the contract itself declared.  A bridge that stops
    behaving raises here instead of shipping a silent artifact.
    """

    def __init__(self, hooks: Mapping[str, Any], row: Mapping[str, Any]) -> None:
        self._hooks = dict(hooks)
        self.row: dict[str, Any] = dict(row)
        declared = dict(self.row.get("spec") or {})
        if spec_problems(declared):
            declared = dict(default_probe_summary(self.row.get("header") or {}))
        self._spec = declared

    def __repr__(self) -> str:
        return "<ContractHandle %s source=%s>" % (
            self.row.get("fingerprint") or "?",
            self.row.get("source") or "?",
        )

    @property
    def source(self) -> str:
        return str(self.row.get("source") or SOURCE_BUILTIN)

    @property
    def fingerprint(self) -> str:
        return str(self.row.get("fingerprint") or "")

    @property
    def spec(self) -> dict[str, Any]:
        return dict(self._spec)

    def describe(self) -> dict[str, Any]:
        return {
            "source": self.source,
            "fingerprint": self.fingerprint,
            "api_version": int(MODALITY_ADAPTER_API_VERSION),
            "spec": dict(self._spec),
            "path": str(self.row.get("path") or ""),
        }

    def hook(self, name: str) -> Callable[..., Any]:
        fn = self._hooks.get(str(name))
        if not callable(fn):
            raise ContractSynthError(f"the contract defines no callable {name}")
        return fn

    def matches(
        self,
        header: str | Path | Mapping[str, Any],
        intent: CapabilityIntent | Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Ask the contract, again, whether this file is the one that was asked for."""
        summary = _as_summary(header)
        wanted = (
            intent
            if isinstance(intent, CapabilityIntent)
            else CapabilityIntent.from_mapping(intent)
        )
        answer = self.hook("inspect_match")(summary, wanted.as_dict())
        if not isinstance(answer, dict):
            raise ContractSynthError("inspect_match must return a dict")
        declared = dict(answer.get("spec") or {})
        problems = spec_problems(declared)
        if bool(answer.get("ok")) and problems:
            raise ContractSynthError(
                "inspect_match approved the file but its spec is unusable: "
                + "; ".join(problems[:3])
            )
        return {
            "ok": bool(answer.get("ok")),
            "reasons": [str(item) for item in list(answer.get("reasons") or [])][: 12],
            "spec": declared,
            "problems": problems,
        }

    def teacher(
        self,
        model: Mapping[str, Any],
        request: Optional[Mapping[str, Any]] = None,
    ) -> Any:
        return _graded_tensor(
            self.hook("extract_teacher")(model, dict(request or {})),
            self._spec.get("cond_shape"),
            "extract_teacher",
        )

    def artifact(
        self,
        model: Mapping[str, Any],
        cond_tensor: Any,
        params: Optional[Mapping[str, Any]] = None,
    ) -> Any:
        return _graded_tensor(
            self.hook("synthesize_output")(model, cond_tensor, dict(params or {})),
            self._spec.get("output_shape"),
            "synthesize_output",
        )


def default_probe_summary(header_row: Mapping[str, Any]) -> dict[str, Any]:
    """``default_probe_spec`` is already the right name; this is its alias.

    Kept because :class:`ContractHandle` falls back to it when a contract
    approves a file but forgets to declare shapes.
    """
    return default_probe_spec(header_row)


def _attempt_row(index: int, stage: str, errors: Sequence[str]) -> dict[str, Any]:
    return {
        "round": int(index),
        "stage": str(stage),
        "errors": [str(item)[: 400] for item in list(errors)[: 12] if str(item).strip()],
    }


def builtin_handle(
    summary: Mapping[str, Any],
    fingerprint: str,
    *,
    intent: CapabilityIntent | Mapping[str, Any] | None = None,
    verify: bool = True,
    verify_timeout: float = DEFAULT_VERIFY_TIMEOUT_S,
    python: Optional[str] = None,
    max_elements: int = PROBE_MAX_ELEMENTS,
) -> tuple[Optional[ContractHandle], dict[str, Any]]:
    """The fallback bridge, graded against *this* header before it is handed out."""
    row: dict[str, Any] = {"checks": [], "errors": [], "reasons": [], "spec": {}, "verified": False}
    lint = lint_contract(BUILTIN_CONTRACT)
    if not lint["ok"]:
        row["errors"] = list(lint["errors"])
        return None, row
    verdict = (
        run_contract_isolated_checks(
            BUILTIN_CONTRACT,
            summary,
            intent=intent,
            timeout=verify_timeout,
            python=python,
            max_elements=max_elements,
        )
        if verify
        else {"ok": True, "checks": [], "spec": default_probe_spec(summary), "reasons": [], "errors": []}
    )
    row["checks"] = list(verdict.get("checks") or [])
    row["spec"] = dict(verdict.get("spec") or default_probe_spec(summary))
    row["reasons"] = [str(item) for item in list(verdict.get("reasons") or [])]
    row["verified"] = bool(verdict.get("ok"))
    if not verdict["ok"]:
        row["errors"] = list(verdict.get("errors") or [])
        return None, row
    try:
        hooks = load_contract_source(BUILTIN_CONTRACT, name_hint="builtin_" + str(fingerprint))
    except ContractSynthError as exc:
        row["errors"] = [str(exc)]
        return None, row
    return (
        ContractHandle(
            hooks,
            {
                "source": SOURCE_BUILTIN,
                "fingerprint": str(fingerprint),
                "path": "",
                "header": summary,
                "spec": row["spec"],
                "llm_model": "",
                "repair_rounds": 0,
            },
        ),
        row,
    )


def load_contract_source(source: str, *, name_hint: str = "") -> Dict[str, Any]:
    """Compile a contract string the same way a cached file is imported."""
    lint = lint_contract(source)
    if not lint["ok"]:
        raise ContractSynthError("contract does not pass the lint: " + "; ".join(lint["errors"]))
    module_name = "xmoe_contract_" + re.sub(
        r"[^0-9a-zA-Z]+", "_", str(name_hint or "inline")
    )
    namespace: Dict[str, Any] = {}
    try:
        exec(compile(source, f"<{module_name}>", "exec"), namespace)
    except Exception as exc:
        raise ContractSynthError(f"importing the contract raised {exc!r}") from exc
    found: Dict[str, Any] = {}
    for hook, arity in sorted(CONTRACT_HOOKS.items()):
        value = namespace.get(hook)
        if not callable(value):
            raise ContractSynthError(f"the contract has no callable {hook}")
        found[hook] = value
        found[f"{hook}_arity"] = int(arity)
    found["MODULE_NAME"] = module_name
    found["MODALITY_ADAPTER_API_VERSION"] = namespace.get("MODALITY_ADAPTER_API_VERSION")
    return found


# --------------------------------------------------------------------------- #
# 10. the closed loop
# --------------------------------------------------------------------------- #
#: The phase word a connection solver announces itself under, so one grep finds
#: every header appraisal in a log that also carries the learner's own phases.
CONTRACT_PHASE = "contract"


def _base_label(value: Any) -> str:
    """A weight file's own name: no directory, no suffix, nothing to leak."""
    text = str(value or "").strip()
    if not text:
        return ""
    return str(Path(text).stem)


def _solution_event(row: Mapping[str, Any]) -> str:
    """What the solver ended up doing, as one short word."""
    if not row:
        return "refused"
    if row.get("used"):
        return str(row.get("source") or "solved")
    return "refused"


def _solve_contract_pass(
    header: str | Path | Mapping[str, Any],
    state_dir: str | Path,
    *,
    mode: str = MODE_AUTO,
    intent: CapabilityIntent | Mapping[str, Any] | None = None,
    llm_fn: Optional[Callable[..., str]] = None,
    base_url: str = "",
    model: str = "",
    temperature: float = DEFAULT_LLM_TEMPERATURE,
    max_tokens: int = DEFAULT_LLM_MAX_TOKENS,
    llm_timeout: float = DEFAULT_LLM_TIMEOUT_S,
    thinking_budget: Optional[int] = None,
    verify_timeout: float = DEFAULT_VERIFY_TIMEOUT_S,
    max_repair_rounds: int = DEFAULT_MAX_REPAIR_ROUNDS,
    ignore_cache: bool = False,
    python: Optional[str] = None,
    max_elements: int = PROBE_MAX_ELEMENTS,
) -> dict[str, Any]:
    """Header in, working bridge out: ``{"handle": ..., "row": {...}}``.

    The unspeaking half of :func:`solve_contract`; the public wrapper is what
    tells the operator which bridge won.

    The loop is the one the adapter layer already earns trust with, told in the
    thin dialect: look the structure up in the cache (one checksum, zero reasoning
    calls), otherwise ask, lint, *run* in a child interpreter, repair, and only
    then publish.  ``require`` raises on exhaustion; ``auto`` falls back to the
    builtin bridge and says so in ``row["source"]``.
    """
    mode = str(mode or MODE_OFF).strip().lower()
    if mode not in MODES:
        raise ContractSynthError(
            f"unknown contract mode {mode!r}, expected one of " + ", ".join(MODES)
        )
    row: dict[str, Any] = {
        "used": False,
        "source": SOURCE_BUILTIN,
        "fingerprint": "",
        "path": "",
        "repair_rounds": 0,
        "llm_calls": 0,
        "llm_model": str(model or ""),
        "model_name": "",
        "error": "",
        "notes": [],
        "attempts": [],
        "checks": [],
        "reasons": [],
        "spec": {},
    }
    if mode == MODE_OFF:
        return {"handle": None, "row": row}

    wanted = (
        intent
        if isinstance(intent, CapabilityIntent)
        else CapabilityIntent.from_mapping(intent)
    )
    try:
        summary = _as_summary(header)
    except ContractSynthError as exc:
        if mode == MODE_REQUIRE:
            raise
        row["error"] = str(exc)
        return {"handle": None, "row": row}
    row["model_name"] = str(summary.get("name") or "")
    if not list(summary.get("tensors") or []):
        reason = "the header declares no tensors, so there is nothing to bridge"
        row["error"] = reason
        row["notes"].append(reason)
        if mode == MODE_REQUIRE:
            raise ContractSynthError(reason)
        return {"handle": None, "row": row}

    fingerprint = structural_fingerprint(summary)
    row["fingerprint"] = fingerprint

    if ignore_cache:
        cached: dict[str, Any] = {"ok": False, "reason": "the cache was skipped on purpose"}
    else:
        cached = read_cached_contract(state_dir, fingerprint)
    row["attempts"].append(
        _attempt_row(
            -1,
            "cache",
            [] if cached["ok"] else [str(cached.get("reason") or "cache miss")],
        )
    )
    if cached["ok"]:
        try:
            hooks = load_contract_module(cached["path"], name_hint=fingerprint)
        except ContractSynthError as exc:
            cached = dict(cached)
            cached["ok"] = False
            cached["reason"] = str(exc)
            row["attempts"].append(_attempt_row(0, "cache import", [str(exc)]))
    if cached["ok"]:
        meta = dict(cached.get("meta") or {})
        spec = dict(meta.get("spec") or default_probe_spec(summary))
        handle = ContractHandle(
            hooks,
            {
                "source": SOURCE_CACHE,
                "fingerprint": fingerprint,
                "path": str(cached["path"]),
                "header": summary,
                "spec": spec,
                "llm_model": "",
                "repair_rounds": 0,
                "code_sha256": cached.get("code_sha256") or "",
            },
        )
        row.update(
            {
                "used": True,
                "source": SOURCE_CACHE,
                "path": str(cached["path"]),
                "spec": spec,
                "code_sha256": cached.get("code_sha256") or "",
                "notes": ["cache hit: no reasoning call"],
            }
        )
        return {"handle": handle, "row": row}

    fn = llm_fn or adapter_synth.default_llm_fn(
        base_url,
        model,
        temperature=temperature,
        max_tokens=max_tokens,
        timeout=llm_timeout,
        thinking_budget=thinking_budget,
    )
    wants_stats = adapter_synth._accepts_stats(fn)
    limit = max(1, int(max_repair_rounds) + 1)
    errors: List[str] = [item for item in [str(cached.get("reason") or "")] if item.strip()]
    for attempt in range(limit):
        stats: Dict[str, Any] = {}
        try:
            messages = build_contract_messages(summary, wanted, repair=errors)
            code = fn(messages, stats=stats) if wants_stats else fn(messages)
        except Exception as exc:  # the endpoint was wrong, not the answer
            errors = [f"{type(exc).__name__}: {exc}"]
            row["attempts"].append(_attempt_row(attempt, "llm", errors))
            if mode == MODE_REQUIRE:
                raise ContractSynthError("; ".join(errors[:2])) from exc
            break
        row["llm_calls"] = int(row["llm_calls"]) + 1
        code = adapter_synth.extract_python_code(code)
        cut = adapter_synth._answer_was_cut(stats, code)
        lint = lint_contract(code)
        if not lint["ok"]:
            errors = [str(item) for item in list(lint["errors"])]
            if cut:
                errors.insert(0, adapter_synth.TRUNCATION_NOTE)
            row["attempts"].append(_attempt_row(attempt, "lint", errors))
            continue
        verdict = run_contract_isolated_checks(
            code,
            summary,
            intent=wanted,
            timeout=verify_timeout,
            python=python,
            max_elements=max_elements,
        )
        if not verdict["ok"]:
            errors = [str(item) for item in list(verdict.get("errors") or [])] or [
                "the isolated probe refused the contract"
            ]
            row["attempts"].append(_attempt_row(attempt, "probe", errors))
            continue
        paths = commit_contract(
            state_dir,
            fingerprint,
            code,
            model_name=str(summary.get("name") or ""),
            llm_model=str(model or ""),
            repair_rounds=attempt,
            spec=verdict.get("spec"),
            checks=verdict.get("checks"),
        )
        try:
            hooks = load_contract_module(paths["code"], name_hint=fingerprint)
        except ContractSynthError as exc:
            errors = [str(exc)]
            row["attempts"].append(_attempt_row(attempt, "import", errors))
            continue
        spec = dict(verdict.get("spec") or default_probe_spec(summary))
        handle = ContractHandle(
            hooks,
            {
                "source": SOURCE_SYNTHESIZED,
                "fingerprint": fingerprint,
                "path": str(paths["code"]),
                "header": summary,
                "spec": spec,
                "llm_model": str(model or ""),
                "repair_rounds": int(attempt),
            },
        )
        row.update(
            {
                "used": True,
                "source": SOURCE_SYNTHESIZED,
                "path": str(paths["code"]),
                "repair_rounds": int(attempt),
                "checks": list(verdict.get("checks") or []),
                "reasons": [str(item) for item in list(verdict.get("reasons") or [])],
                "spec": spec,
                "elapsed_sec": float(verdict.get("elapsed_sec") or 0.0),
            }
        )
        return {"handle": handle, "row": row}

    if mode == MODE_REQUIRE:
        raise ContractSynthError(
            "no contract passed its probe: " + "; ".join(errors[:3] or ["no answer"])
        )
    handle, grade = builtin_handle(
        summary,
        fingerprint,
        intent=wanted,
        verify_timeout=verify_timeout,
        python=python,
        max_elements=max_elements,
    )
    row["attempts"].append(_attempt_row(limit, "builtin", list(grade.get("errors") or [])))
    row["checks"] = list(grade.get("checks") or [])
    row["reasons"] = [str(item) for item in list(grade.get("reasons") or [])]
    if handle is None:
        row["error"] = "; ".join(str(item) for item in list(grade.get("errors") or [])) or (
            "even the builtin bridge failed its probe"
        )
        return {"handle": None, "row": row}
    row.update(
        {
            "used": True,
            "source": SOURCE_BUILTIN,
            "spec": dict(handle.spec),
            "notes": ["fallback: the builtin bridge, verified against this header"],
        }
    )
    return {"handle": handle, "row": row}


def solve_contract(
    header: str | Path | Mapping[str, Any],
    state_dir: str | Path,
    *,
    progress: Optional[Callable[[Mapping[str, Any]], None]] = None,
    trail: Any = None,
    stream: Any = None,
    **kwargs: Any,
) -> dict[str, Any]:
    """Solve one header, then say out loud which bridge it solved to.

    Every keyword of :func:`_solve_contract_pass` is forwarded unchanged.  Two
    more are accepted here: ``progress`` receives the same row on a caller's own
    channel (the worker's NDJSON stream, say), and ``trail`` / ``stream`` point
    the announcement somewhere other than stderr.

    The line is spoken whenever a bridge was actually looked for -- ``mode="off"``
    stays silent, since nothing was asked -- because a turn that quietly loaded an
    unknown model cannot be argued about afterwards.  It carries the matched
    **base name only**, where the bridge came from (``cache`` / ``synthesized`` /
    ``builtin``), how many repair rounds and reasoning calls it cost, and the
    structural fingerprint that will find the same answer next time.  A path, a
    prompt or a long sentence is dropped by the telemetry gate rather than
    printed.  ``elapsed_s`` here is this solve's own wall time: no session clock
    is in hand at this layer, and "how long did the appraisal take" is the
    question worth answering.
    """
    started = time.monotonic()
    out = _solve_contract_pass(header, state_dir, **kwargs)
    if str(kwargs.get("mode") or MODE_AUTO).strip().lower() != MODE_OFF:
        row = dict(out.get("row") or {})
        eval_trace.announce(
            phase=CONTRACT_PHASE,
            kind=_solution_event(row),
            elapsed_s=max(0.0, round(time.monotonic() - started, 6)),
            model_base=_base_label(row.get("model_name")),
            adapter_source=str(row.get("source") or ""),
            verified=bool(row.get("used")),
            repair_rounds=int(row.get("repair_rounds") or 0),
            llm_calls=int(row.get("llm_calls") or 0),
            fingerprint=str(row.get("fingerprint") or ""),
            error=str(row.get("error") or ""),
            sink=progress,
            trail=trail,
            stream=stream,
        )
    return out


__all__ = [
    "MODALITY_ADAPTER_API_VERSION",
    "CONTRACT_PHASE",
    "CONTRACT_HOOKS",
    "OPTIONAL_CONTRACT_HOOKS",
    "MODES",
    "MODE_OFF",
    "MODE_AUTO",
    "MODE_REQUIRE",
    "SOURCE_BUILTIN",
    "SOURCE_SYNTHESIZED",
    "SOURCE_CACHE",
    "CONTRACT_DIR_NAME",
    "CONTRACT_FILE",
    "META_FILE",
    "DEFAULT_MAX_REPAIR_ROUNDS",
    "DEFAULT_VERIFY_TIMEOUT_S",
    "DEFAULT_LLM_TIMEOUT_S",
    "DEFAULT_LLM_MAX_TOKENS",
    "DEFAULT_LLM_TEMPERATURE",
    "PROBE_SEED",
    "PROBE_MAX_ELEMENTS",
    "PROBE_MAX_TENSOR_ROWS",
    "PROBE_MIN_DIM",
    "PROBE_MAX_DIM",
    "PROBE_COND_PERTURB",
    "PROBE_GRAD_FLOOR",
    "PROBE_OPTIMIZER_STEPS",
    "ContractSynthError",
    "CapabilityIntent",
    "CONTRACT",
    "contract_header_summary",
    "default_probe_spec",
    "spec_problems",
    "lint_contract",
    "build_contract_messages",
    "BUILTIN_CONTRACT",
    "run_contract_isolated_checks",
    "header_tensor_rows",
    "header_for_bridge",
    "cache_dir_for",
    "cache_paths",
    "commit_contract",
    "read_cached_contract",
    "load_contract_module",
    "load_contract_source",
    "ContractHandle",
    "builtin_handle",
    "solve_contract",
]
