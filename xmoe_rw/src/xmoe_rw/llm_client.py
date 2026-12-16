"""Minimal, never-raising HTTP client for the anchor LLM side of the engine.

The Strata production server exposes an OpenAI-compatible surface.  Only two
routes are actually usable for prompt work here:

* ``GET  /v1/models``           liveness + model discovery
* ``POST /v1/chat/completions`` text expansion / tagging

Plus the tier-control surface used to borrow the co-processor GPU:

* ``GET  /v1/l2/status``        read the L2 (5070) bank ledger
* ``POST /v1/l2/demote``        force cold L2 experts down to L3 (host RAM path)
* ``POST /v1/l2/promote``        bring them back once the GPU is free again

A drawing pass takes :class:`L2DemoteLease`, not the LLM: the experts step down
to the regular host-RAM MoE path, the conversation keeps answering, and the
lease hands the banks back on the way out -- including on exceptions,
``KeyboardInterrupt`` and ``SIGTERM``.

There is no ``/v1/embeddings`` route and no hidden-state endpoint, so feature
vector exchange has to happen out of band (teacher cache files).  The exact
route evidence lives in ``docs/architecture.md``.

Every public call returns a dict with an ``ok`` flag and never raises: an
unreachable server degrades into ``{"ok": False, "error": ...}`` so callers can
fall back to offline conditioning instead of crashing a generation run.
"""

from __future__ import annotations

import gc
import json
import math
import os
import signal
import sys
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence

__all__ = [
    "DEFAULT_BASE_URL_ENV",
    "DEFAULT_TIMEOUT",
    "DEFAULT_MAX_TOKENS",
    "TAG_LIMIT",
    "L2_STATUS_PATH",
    "L2_DEMOTE_PATH",
    "L2_PROMOTE_PATH",
    "L2_MODES",
    "L2_STATES",
    "DEFAULT_TARGET_FREE_MIB",
    "l2_status",
    "l2_demote",
    "l2_promote",
    "L2DemoteLease",
    "normalize_base_url",
    "endpoint",
    "probe",
    "resolve_model",
    "chat",
    "expand_prompt",
]

DEFAULT_BASE_URL_ENV = "XMOE_LLM_URL"
DEFAULT_TIMEOUT = 30.0
DEFAULT_MAX_TOKENS = 256
TAG_LIMIT = 48

#: statuses that mean "this server does not understand the field I sent", so the
#: request is retried exactly once without it
_BUDGET_REFUSAL_STATUSES = (400, 422)
#: statuses that mean "the handback mode I asked for is not a word this tier
#: knows", so a promote falls back to the plain request exactly once instead of
#: stranding the borrowed banks on a syntax the engine predates
_HANDBACK_REFUSAL_STATUSES = (400, 404, 405, 422, 501)


def normalize_base_url(value: Optional[str]) -> str:
    """Return a bare ``scheme://host[:port]`` base, or ``""`` for offline.

    A base that already carries the OpenAI version prefix is folded back to the
    bare origin: the real llama-side endpoint is handed over as
    ``http://127.0.0.1:8002/v1``, and every path in this module starts with
    ``/v1/``, so keeping the tail produced ``/v1/v1/chat/completions`` -- a 404
    on the box and a silent zero-trial fallback in ``adapter_synth`` and
    ``distill_synth``.  Only a real ``/v1`` *path segment* is dropped, never a
    host named ``v1``, and the result stays idempotent.
    """
    if value is None:
        return ""
    text = str(value).strip()
    if not text or text.lower() in {"none", "off", "offline", "disable", "disabled"}:
        return ""
    if "://" not in text:
        text = "http://" + text
    text = text.rstrip("/")
    # ``http://v1`` has no path (two slashes); ``http://h:1/v1`` has one (three).
    if text.endswith("/v1") and text.count("/") > 2:
        text = text[: -len("/v1")].rstrip("/")
    return text


def endpoint(base_url: str, path: str) -> str:
    """Join a base URL and an API path without ever doubling the version prefix."""
    base = normalize_base_url(base_url)
    if not path.startswith("/"):
        path = "/" + path
    return base + path


def _request(
    url: str,
    *,
    payload: Optional[Dict[str, Any]] = None,
    timeout: float = DEFAULT_TIMEOUT,
    method: Optional[str] = None,
) -> Dict[str, Any]:
    """One HTTP round trip.  Returns ``{ok, status, body, error, elapsed_ms}``."""
    started = time.monotonic()
    data = None
    headers = {"Accept": "application/json"}
    if payload is not None:
        data = json.dumps(payload).encode("utf-8")
        headers["Content-Type"] = "application/json"
    verb = method or ("POST" if payload is not None else "GET")
    try:
        req = urllib.request.Request(url, data=data, headers=headers, method=verb)
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read()
            status = int(resp.status)
        text = raw.decode("utf-8", "replace")
    except urllib.error.HTTPError as exc:  # server answered with an error status
        raw = b""
        try:
            raw = exc.read()
        except Exception:  # pragma: no cover - body is optional
            raw = b""
        finally:
            # An unread error response keeps the socket alive until GC, which can
            # make the server see a duplicate request on a later call.
            try:
                exc.close()
            except Exception:  # pragma: no cover - close is best effort
                pass
        status = int(exc.code)
        text = raw.decode("utf-8", "replace")
    except Exception as exc:
        return {
            "ok": False,
            "status": 0,
            "body": None,
            "error": f"{type(exc).__name__}: {exc}",
            "elapsed_ms": round((time.monotonic() - started) * 1000.0, 3),
        }
    parsed: Any = None
    try:
        parsed = json.loads(text) if text.strip() else None
    except json.JSONDecodeError:
        parsed = text
    return {
        "ok": 200 <= status < 300,
        "status": status,
        "body": parsed,
        "error": None if 200 <= status < 300 else f"HTTP {status}: {_brief(text)}",
        "elapsed_ms": round((time.monotonic() - started) * 1000.0, 3),
    }


def _brief(text: str, limit: int = 240) -> str:
    flat = " ".join(str(text).split())
    return flat if len(flat) <= limit else flat[:limit] + "..."


# ---------------------------------------------------------------------------
# discovery
# ---------------------------------------------------------------------------


def probe(base_url: str, *, timeout: float = DEFAULT_TIMEOUT) -> Dict[str, Any]:
    """``GET /v1/models``.  Reports reachability and the model list."""
    base = normalize_base_url(base_url)
    result: Dict[str, Any] = {
        "ok": False,
        "base_url": base,
        "status": 0,
        "n_models": 0,
        "models": [],
        "error": None,
        "elapsed_ms": 0.0,
    }
    if not base:
        result["error"] = "offline (no base url)"
        return result
    raw = _request(endpoint(base, "/v1/models"), timeout=timeout)
    result["status"] = raw["status"]
    result["elapsed_ms"] = raw["elapsed_ms"]
    result["error"] = raw["error"]
    body = raw["body"]
    if isinstance(body, dict):
        data = body.get("data")
        if isinstance(data, list):
            names = []
            for item in data:
                if isinstance(item, dict):
                    mid = item.get("id") or item.get("name") or item.get("model")
                    if mid:
                        names.append(str(mid))
                elif isinstance(item, str):
                    names.append(item)
            result["models"] = names
            result["n_models"] = len(names)
    result["ok"] = bool(raw["ok"])
    if not result["ok"] and not result["error"]:
        result["error"] = "no model list in response"
    return result


def resolve_model(base_url: str, *, timeout: float = DEFAULT_TIMEOUT) -> str:
    """First advertised model id, or ``""`` when unknown/offline."""
    found = probe(base_url, timeout=timeout)
    return found["models"][0] if found["models"] else ""


# ---------------------------------------------------------------------------
# chat
# ---------------------------------------------------------------------------


def _extract_content(body: Any) -> str:
    if not isinstance(body, dict):
        return ""
    choice = body.get("choices")
    if isinstance(choice, list) and choice:
        first = choice[0]
        if isinstance(first, dict):
            message = first.get("message")
            if isinstance(message, dict) and message.get("content") is not None:
                content = message["content"]
                if isinstance(content, list):  # content-part style
                    parts = []
                    for part in content:
                        if isinstance(part, dict) and part.get("type") in (None, "text"):
                            parts.append(str(part.get("text", "")))
                    return "\n".join(p for p in parts if p)
                return str(content)
            if first.get("text") is not None:
                return str(first["text"])
    for key in ("content", "output", "response", "result"):
        if isinstance(body.get(key), str):
            return str(body[key])
    return ""


def _thinking_budget_value(value: Any) -> Optional[int]:
    """A usable ``thinking_budget``, or ``None`` to send no such field at all.

    The Strata server caps the reasoning phase natively (``server.py:5054``);
    0 means "answer straight away".  Anything else -- ``None``, ``""``, a
    negative, a non-number -- means the caller has no opinion, so nothing leaves.
    """
    if value is None:
        return None
    if isinstance(value, bool):
        return None
    try:
        number = int(value)
    except (TypeError, ValueError):
        return None
    return number if number >= 0 else None


def chat(
    base_url: str,
    prompt: str,
    *,
    model: str = "",
    system: str = "",
    temperature: float = 0.7,
    max_tokens: int = DEFAULT_MAX_TOKENS,
    thinking_budget: Optional[int] = None,
    timeout: float = DEFAULT_TIMEOUT,
) -> Dict[str, Any]:
    """``POST /v1/chat/completions`` with a never-raising contract.

    ``thinking_budget`` caps the reasoning phase, which on the real 8002 box is
    the difference between an answer and nothing at all: an 8-bit vessel spent
    3,072 of its 4,096 tokens thinking and came back with
    ``finish_reason: "length"`` and a python file cut in half, every retry, so
    the code-writing callers now name a budget and leave the rest for the file.
    A server that does not know the field answers 400 / 422, and the request is
    then resent once without it rather than losing the turn.
    """
    base = normalize_base_url(base_url)
    messages: List[Dict[str, str]] = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": prompt})
    budget = _thinking_budget_value(thinking_budget)
    payload: Dict[str, Any] = {
        "messages": messages,
        "temperature": float(temperature),
        "max_tokens": int(max_tokens),
        "stream": False,
    }
    if budget is not None:
        payload["thinking_budget"] = budget
    result: Dict[str, Any] = {
        "ok": False,
        "base_url": base,
        "status": 0,
        "model": model,
        "content": "",
        "finish_reason": None,
        "usage": None,
        "error": None,
        "elapsed_ms": 0.0,
        "thinking_budget": budget,
        "thinking_budget_dropped": False,
        "retries": 0,
        "request": payload,
    }
    if not base:
        result["error"] = "offline (no base url)"
        return result
    if not model:
        model = resolve_model(base, timeout=timeout)
        if not model:
            result["error"] = "no model advertised by the server"
            return result
    payload["model"] = model
    url = endpoint(base, "/v1/chat/completions")
    raw = _request(url, payload=payload, timeout=timeout)
    if budget is not None and int(raw.get("status") or 0) in _BUDGET_REFUSAL_STATUSES:
        # An unknown-field refusal: give the server one clean chance.  A second
        # failure of the same kind is reported as-is -- this is a compatibility
        # shim, not a retry loop.
        payload = {key: value for key, value in payload.items() if key != "thinking_budget"}
        result["thinking_budget_dropped"] = True
        result["retries"] = 1
        result["request"] = payload
        raw = _request(url, payload=payload, timeout=timeout)
    result["status"] = raw["status"]
    result["elapsed_ms"] = raw["elapsed_ms"]
    result["error"] = raw["error"]
    result["model"] = model
    body = raw["body"]
    if isinstance(body, dict):
        if body.get("model"):
            result["model"] = str(body["model"])
        choices = body.get("choices")
        if isinstance(choices, list) and choices and isinstance(choices[0], dict):
            result["finish_reason"] = choices[0].get("finish_reason")
        if isinstance(body.get("usage"), dict):
            result["usage"] = body["usage"]
    result["content"] = _extract_content(body)
    result["ok"] = bool(raw["ok"] and result["content"])
    if not result["ok"] and not result["error"]:
        result["error"] = "empty completion content"
    return result


# ---------------------------------------------------------------------------
# prompt expansion
# ---------------------------------------------------------------------------

_SYSTEM_PROMPT = (
    "You rewrite a natural language description into a stable tag list for an "
    "image generator. Reply with comma separated tags only, no sentences, "
    "no markdown, no explanation."
)

_TAG_STOPWORDS = {"please", "thanks", "thank you", "n/a", "none"}


def _split_tags(text: str, *, limit: int = TAG_LIMIT) -> List[str]:
    raw: List[str] = []
    for chunk in str(text).replace("\r", "\n").split("\n"):
        for piece in chunk.split(","):
            tag = piece.strip().strip('"').strip("'")
            if not tag:
                continue
            if tag.lower() in _TAG_STOPWORDS:
                continue
            if len(tag) > 96:
                tag = tag[:96].rstrip()
            raw.append(tag)
    seen: set[str] = set()
    out: List[str] = []
    for tag in raw:
        key = tag.lower()
        if key in seen:
            continue
        seen.add(key)
        out.append(tag)
        if len(out) >= limit:
            break
    return out


def expand_prompt(
    base_url: str,
    prompt: str,
    *,
    model: str = "",
    timeout: float = DEFAULT_TIMEOUT,
    max_tokens: int = DEFAULT_MAX_TOKENS,
) -> Dict[str, Any]:
    """Turn a free-form prompt into ``(positive, tags)``.

    Falls back deterministically to the raw prompt whenever the LLM is offline
    or unhelpful, so ``source`` is the only field callers must inspect:

    ``llm``          server answered and tags parsed
    ``llm_fallback`` server answered but nothing usable came back
    ``offline``      no base url / server unreachable
    """
    text = str(prompt).strip()
    result: Dict[str, Any] = {
        "source": "offline",
        "positive": text,
        "tags": [],
        "log": [],
        "chat": None,
    }
    if not text:
        result["log"].append("empty prompt; nothing to expand")
        return result

    base = normalize_base_url(base_url)
    if not base:
        result["log"].append("no llm url; using the prompt as-is")
        return result

    checked = probe(base, timeout=min(timeout, 10.0))
    if not checked["ok"]:
        result["log"].append(
            f"llm unreachable at {base}: {checked['error']}; using the prompt as-is"
        )
        return result
    result["log"].append(
        f"llm reachable at {base}, models={checked['models']}"
    )
    used_model = model or (checked["models"][0] if checked["models"] else "")
    answered = chat(
        base,
        f"Expand this into image generation tags:\n{text}",
        model=used_model,
        system=_SYSTEM_PROMPT,
        temperature=0.3,
        max_tokens=max_tokens,
        timeout=timeout,
    )
    result["chat"] = {k: v for k, v in answered.items() if k != "request"}
    if not answered["ok"]:
        result["log"].append(
            f"chat failed: {answered['error']}; using the prompt as-is"
        )
        return result
    tags = _split_tags(answered["content"])
    if not tags:
        result["source"] = "llm_fallback"
        result["log"].append("chat returned no parseable tags; keeping the raw prompt")
        return result
    result["source"] = "llm"
    result["tags"] = tags
    result["positive"] = ", ".join(tags)
    result["log"].append(f"expanded into {len(tags)} tags")
    return result
# ---------------------------------------------------------------------------
# L2 (co-processor GPU) tier control
# ---------------------------------------------------------------------------

L2_STATUS_PATH = "/v1/l2/status"
L2_DEMOTE_PATH = "/v1/l2/demote"
L2_PROMOTE_PATH = "/v1/l2/promote"

#: how much free 5070 VRAM each borrowing mode asks for
DEFAULT_TARGET_FREE_MIB = {"partial": 4000, "full": 8000}
L2_MODES = ("off", "partial", "full")
L2_STATES = ("active", "partial_l3", "demoted_l3", "unavailable")


def whole_mib(value: Optional[float]) -> Optional[int]:
    """Round an amount of MiB up to a whole number for the wire.

    The tier only moves in whole banks, and the server takes these fields as
    strict integers -- a ``4500.0`` on the wire used to come back as a 400.
    ``None`` stays ``None``, which the server reads as "nothing asked".
    """
    if value is None:
        return None
    return int(math.ceil(float(value)))


def l2_status(
    base_url: str,
    *,
    timeout: float = DEFAULT_TIMEOUT,
    transport: Optional[Callable[..., Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """``GET /v1/l2/status`` -- the L2 bank ledger, never raising."""
    base = normalize_base_url(base_url)
    if not base:
        return {"ok": False, "status": 0, "body": None, "error": "llm url not set", "elapsed_ms": 0.0}
    call = transport or _request
    return call(endpoint(base, L2_STATUS_PATH), timeout=timeout, method="GET")


def l2_demote(
    base_url: str,
    *,
    target_free_mib: float = DEFAULT_TARGET_FREE_MIB["partial"],
    release_mib: Optional[float] = None,
    all: bool = False,
    allow_pf_bypass: bool = True,
    timeout: float = DEFAULT_TIMEOUT,
    transport: Optional[Callable[..., Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """``POST /v1/l2/demote`` -- evict the coldest L2 banks down to L3.

    The LLM keeps serving: the demoted experts fall back to the host-RAM MoE
    path on the very next token, so this is a tier change, not a restart.

    Every MiB figure leaves as a whole number; the tier validates them as
    strict integers and answers 400 for anything else.
    """
    base = normalize_base_url(base_url)
    if not base:
        return {"ok": False, "status": 0, "body": None, "error": "llm url not set", "elapsed_ms": 0.0}
    payload: Dict[str, Any] = {
        "target_free_mib": whole_mib(target_free_mib),
        "all": bool(all),
        "allow_pf_bypass": bool(allow_pf_bypass),
        "timeout_s": float(timeout),
    }
    if release_mib is not None:
        payload["release_mib"] = whole_mib(release_mib)
    call = transport or _request
    return call(endpoint(base, L2_DEMOTE_PATH), payload=payload, timeout=timeout)


def free_device_memory() -> Dict[str, Any]:
    """Give torch's cached blocks back, so a promote never races our own bytes.

    A promote is a ``cudaMalloc`` on the server side: it only succeeds once this
    process has actually let go of the card.  ``gc.collect()`` runs first because
    the traceback of the exception that ends a drawing pass keeps the frames --
    and every half-loaded core inside them -- alive, which is exactly how a real
    run lost its promote after an out-of-memory UNet load.  ``torch`` is only
    touched when it is already imported, so the LLM-only path stays import-free,
    and a failing hook never costs a promote.
    """
    gc.collect()
    cleared = False
    torch_module = sys.modules.get("torch")
    cuda = getattr(torch_module, "cuda", None) if torch_module is not None else None
    if cuda is not None:
        try:
            if bool(cuda.is_available()):
                cuda.empty_cache()
                cleared = True
        except Exception:  # pragma: no cover - defensive: the promote matters more
            cleared = False
    return {"collected": True, "empty_cache": bool(cleared)}


def l2_promote(
    base_url: str,
    *,
    restore_mib: Optional[float] = None,
    all: bool = True,
    mode: Optional[str] = None,
    attempts: int = 3,
    timeout: float = DEFAULT_TIMEOUT,
    retry_backoff: float = 0.5,
    transport: Optional[Callable[..., Dict[str, Any]]] = None,
    free_memory: Optional[Callable[[], Any]] = None,
) -> Dict[str, Any]:
    """``POST /v1/l2/promote`` with bounded retries; last answer wins.

    ``free_memory`` runs before the first attempt and again before every retry:
    a card that was still holding the pass that just failed is the common reason
    a first promote is refused, so retrying without letting go of it again would
    just fail the same way.

    ``mode`` asks the tier how to hand the banks back.  ``"empty"`` means
    "remap the banks but do not pour the demoted weights back": the slots come
    home ownerless and the tier refills them from whatever is hot now, which is
    what a turn that will never read those bytes again wants.  ``"restore"`` --
    or no ``mode`` at all -- is the byte-for-byte round trip of old.  A tier
    that has never heard the word answers with a refusal status, and the
    request is then made once more without it, so an older engine is never
    stranded by a newer caller; the answer records ``mode_fallback`` either way.
    """
    base = normalize_base_url(base_url)
    if not base:
        return {"ok": False, "status": 0, "body": None, "error": "llm url not set", "elapsed_ms": 0.0}
    payload = {"all": bool(all), "timeout_s": float(timeout)}
    if restore_mib is not None:
        payload["restore_mib"] = whole_mib(restore_mib)
    asked_mode = str(mode or "").strip().lower()
    if asked_mode:
        payload["mode"] = asked_mode
    call = transport or _request
    url = endpoint(base, L2_PROMOTE_PATH)
    tries = max(1, int(attempts))
    last: Dict[str, Any] = {
        "ok": False,
        "status": 0,
        "body": None,
        "error": "promote never attempted",
        "elapsed_ms": 0.0,
    }
    trail: List[Dict[str, Any]] = []
    free_calls = 0
    for attempt in range(1, tries + 1):
        if free_memory is not None:
            try:
                free_memory()
                free_calls += 1
            except Exception:  # pragma: no cover - a hook must not lose the promote
                pass
        last = call(url, payload=payload, timeout=timeout)
        trail.append(
            {
                "attempt": attempt,
                "ok": bool(last.get("ok")),
                "status": int(last.get("status") or 0),
                "error": last.get("error"),
                "elapsed_ms": last.get("elapsed_ms"),
                "mode": str(payload.get("mode") or ""),
            }
        )
        if last.get("ok"):
            break
        if attempt < tries and retry_backoff > 0:
            time.sleep(retry_backoff * attempt)
    handed_back = bool(asked_mode) and not bool(last.get("ok")) and int(
        last.get("status") or 0
    ) in _HANDBACK_REFUSAL_STATUSES
    if handed_back:
        plain = {key: value for key, value in payload.items() if key != "mode"}
        if free_memory is not None:
            try:
                free_memory()
                free_calls += 1
            except Exception:  # pragma: no cover - a hook must not lose the promote
                pass
        again = call(url, payload=plain, timeout=timeout)
        trail.append(
            {
                "attempt": len(trail) + 1,
                "ok": bool(again.get("ok")),
                "status": int(again.get("status") or 0),
                "error": again.get("error"),
                "elapsed_ms": again.get("elapsed_ms"),
                "mode": "",
            }
        )
        if bool(again.get("ok")):
            last = again
    last = dict(last)
    last["attempts"] = trail
    last["attempt_count"] = len(trail)
    last["free_memory_calls"] = int(free_calls)
    last["mode_requested"] = asked_mode
    last["mode_fallback"] = bool(handed_back)
    return last


def _status_view(body: Any) -> Dict[str, Any]:
    """Normalise whatever the server sent into the fields the lease cares about."""
    row = body if isinstance(body, dict) else {}
    free = row.get("tier_free_mib")
    try:
        free_mib = float(free) if free is not None else None
    except (TypeError, ValueError):
        free_mib = None
    state = str(row.get("state") or ("unknown" if row else "absent"))
    return {
        "state": state,
        "enabled": bool(row.get("enabled")) if row.get("enabled") is not None else None,
        "tier_free_mib": free_mib,
        "bank_mib": row.get("bank_mib"),
        "banks_total": row.get("banks_total"),
        "banks_active": row.get("banks_active"),
        "banks_demoted": row.get("banks_demoted"),
        "l2_pf_active": row.get("l2_pf_active"),
        "demoted_experts": row.get("demoted_experts"),
        "freed_vram_bytes": row.get("freed_vram_bytes"),
        "ram_delta_bytes": row.get("ram_delta_bytes"),
        "slots_free": row.get("slots_free"),
        "park_rows": row.get("park_rows"),
    }


@dataclass
class L2LeaseRecord:
    """Audit trail of one borrow of the co-processor GPU."""

    mode: str = "off"
    requested: bool = False
    acquired: bool = False
    released: bool = False
    target_free_mib: Optional[float] = None
    state_before: str = ""
    state_during: str = ""
    state_after: str = ""
    free_before_mib: Optional[float] = None
    free_after_demote_mib: Optional[float] = None
    free_after_promote_mib: Optional[float] = None
    banks_demoted: Optional[int] = None
    demote_ms: Optional[float] = None
    promote_ms: Optional[float] = None
    promote_attempts: int = 0
    chat_during_ok: Optional[bool] = None
    errors: List[str] = field(default_factory=list)
    vram_trace: List[Dict[str, Any]] = field(default_factory=list)

    def as_dict(self) -> Dict[str, Any]:
        return {
            "requested": bool(self.requested),
            "mode": self.mode,
            "acquired": bool(self.acquired),
            "released": bool(self.released),
            "target_free_mib": self.target_free_mib,
            "state_before": self.state_before,
            "state_during": self.state_during,
            "state_after": self.state_after,
            "free_before_mib": self.free_before_mib,
            "free_after_demote_mib": self.free_after_demote_mib,
            "free_after_promote_mib": self.free_after_promote_mib,
            "banks_demoted": self.banks_demoted,
            "demote_ms": self.demote_ms,
            "promote_ms": self.promote_ms,
            "promote_attempts": int(self.promote_attempts),
            "chat_during_ok": self.chat_during_ok,
            "errors": list(self.errors),
            "vram_trace": list(self.vram_trace),
            "ok": (not self.requested) or (bool(self.acquired) and bool(self.released) and not self.errors),
        }


class L2DemoteLease:
    """Context manager that frees L2 (5070) VRAM for a rendering / RW pass.

    ``__enter__`` reads the bank ledger and asks for the coldest banks to step
    down to L3; ``__exit__`` first runs ``release_hook`` (``del`` + ``gc`` +
    ``torch.cuda.empty_cache()`` on the caller's side) and then promotes, up to
    ``promote_attempts`` times.  The release runs on normal exit, on exceptions
    and on ``SIGINT`` / ``SIGTERM`` -- a drawing pass never leaves the LLM parked
    in L3 because the pass died.
    """

    def __init__(
        self,
        base_url: str,
        *,
        mode: str = "partial",
        target_free_mib: Optional[float] = None,
        allow_pf_bypass: bool = True,
        timeout: float = DEFAULT_TIMEOUT,
        promote_attempts: int = 3,
        release_hook: Optional[Callable[[], Any]] = None,
        transport: Optional[Callable[..., Dict[str, Any]]] = None,
        handle_signals: bool = True,
        verify_free: bool = True,
    ) -> None:
        mode_text = str(mode or "off").strip().lower()
        if mode_text not in L2_MODES:
            raise ValueError(f"l2 demote mode must be one of {L2_MODES}")
        self.base_url = normalize_base_url(base_url)
        self.mode = mode_text
        self.allow_pf_bypass = bool(allow_pf_bypass)
        self.timeout = float(timeout)
        self.promote_attempts = max(1, int(promote_attempts))
        self.release_hook = release_hook
        self.transport = transport
        self.handle_signals = bool(handle_signals)
        self.verify_free = bool(verify_free)
        default_target = float(DEFAULT_TARGET_FREE_MIB.get(self.mode, DEFAULT_TARGET_FREE_MIB["partial"]))
        self.target_free_mib = float(target_free_mib) if target_free_mib is not None else default_target
        self.record = L2LeaseRecord(
            mode=self.mode,
            requested=self.mode != "off",
            target_free_mib=self.target_free_mib if self.mode != "off" else None,
        )
        self._entered = False
        self._released = False
        self._lock = threading.Lock()
        self._prior_handlers: Dict[int, Any] = {}

    # ------------------------------------------------------------------ helpers
    def _status(self) -> Dict[str, Any]:
        return l2_status(self.base_url, timeout=self.timeout, transport=self.transport)

    def _note(self, label: str, view: Dict[str, Any]) -> None:
        self.record.vram_trace.append(
            {"when": label, "state": view.get("state"), "free_mib": view.get("tier_free_mib")}
        )

    # ------------------------------------------------------------------ acquire
    def acquire(self) -> "L2DemoteLease":
        rec = self.record
        if not rec.requested or self._entered:
            return self
        if not self.base_url:
            rec.errors.append("no llm url: L2 lease cannot be taken")
            return self
        self._entered = True
        before = self._status()
        view_before = _status_view(before.get("body"))
        rec.state_before = str(view_before["state"])
        rec.free_before_mib = view_before["tier_free_mib"]
        self._note("before_demote", view_before)
        if view_before["state"] == "unavailable":
            rec.errors.append("L2 tier reports 'unavailable'; nothing to demote")
            rec.state_during = "unavailable"
            return self
        started = time.monotonic()
        answer = l2_demote(
            self.base_url,
            target_free_mib=self.target_free_mib,
            all=self.mode == "full",
            allow_pf_bypass=self.allow_pf_bypass,
            timeout=self.timeout,
            transport=self.transport,
        )
        rec.demote_ms = round((time.monotonic() - started) * 1000.0, 3)
        if not answer.get("ok"):
            rec.errors.append(f"demote failed: {answer.get('error')}")
            rec.state_during = rec.state_before
            return self
        after = _status_view(answer.get("body"))
        if after["state"] not in ("partial_l3", "demoted_l3"):
            refreshed = _status_view(self._status().get("body"))
            after = refreshed if refreshed["state"] in ("partial_l3", "demoted_l3") else after
        rec.state_during = str(after["state"])
        rec.banks_demoted = after.get("banks_demoted")
        if after["tier_free_mib"] is not None:
            rec.free_after_demote_mib = after["tier_free_mib"]
        if rec.free_after_demote_mib is None:
            probe_row = _status_view(self._status().get("body"))
            rec.free_after_demote_mib = probe_row["tier_free_mib"]
            self._note("after_demote", probe_row)
        elif self.verify_free and rec.free_after_demote_mib < self.target_free_mib:
            rec.errors.append(
                f"demote left only {rec.free_after_demote_mib:.0f} MiB free "
                f"(target {self.target_free_mib:.0f} MiB)"
            )
        if self.handle_signals:
            self._install_signal_handlers()
        rec.acquired = not rec.errors
        return self

    def _install_signal_handlers(self) -> None:
        if self._prior_handlers:
            return
        try:
            for sig in (signal.SIGINT, signal.SIGTERM):
                self._prior_handlers[int(sig)] = signal.getsignal(sig)
                signal.signal(sig, self._on_signal)
        except (ValueError, OSError, RuntimeError, AttributeError):
            # not the main thread, or signals unavailable: the finally path still
            # promotes, so losing the handler is not fatal
            self._prior_handlers.clear()

    def _on_signal(self, signum: int, frame: Any) -> None:  # pragma: no cover - timing
        try:
            self.release()
        finally:
            prior = self._prior_handlers.pop(int(signum), None)
            try:
                signal.signal(int(signum), prior if prior is not None else signal.SIG_DFL)
            except (ValueError, OSError, RuntimeError):
                pass
            if int(signum) == int(signal.SIGINT):
                raise KeyboardInterrupt
            os.kill(os.getpid(), int(signum))

    # ------------------------------------------------------------------ release
    def release(self) -> Dict[str, Any]:
        """Run the GPU release hook and promote; safe to call more than once."""
        with self._lock:
            if self._released or not self.record.requested:
                return self.record.as_dict()
            self._released = True
        rec = self.record
        if self.release_hook is not None:
            try:
                self.release_hook()
            except Exception as exc:  # pragma: no cover - hook is caller's code
                rec.errors.append(f"release hook failed: {type(exc).__name__}: {exc}")
        if not self.base_url or not rec.acquired:
            if not rec.acquired and self.base_url and rec.state_during not in ("", "unavailable"):
                # banks were stepped down but the lease never counted as acquired:
                # still try to hand them back rather than strand the LLM in L3
                rec.acquired = True
            else:
                rec.released = True
                self._restore_signals()
                return self.record.as_dict()
        started = time.monotonic()
        answer = l2_promote(
            self.base_url,
            all=True,
            attempts=self.promote_attempts,
            timeout=self.timeout,
            transport=self.transport,
            free_memory=free_device_memory,
        )
        rec.promote_ms = round((time.monotonic() - started) * 1000.0, 3)
        rec.promote_attempts = int(answer.get("attempt_count") or 0)
        if not answer.get("ok"):
            rec.errors.append(f"promote failed after {rec.promote_attempts} attempts: {answer.get('error')}")
        view = _status_view(answer.get("body"))
        if view["tier_free_mib"] is None:
            view = _status_view(self._status().get("body"))
        rec.state_after = str(view["state"])
        rec.free_after_promote_mib = view["tier_free_mib"]
        self._note("after_promote", view)
        if answer.get("ok") and rec.state_after not in ("active",):
            rec.errors.append(f"L2 did not come back to 'active' (state={rec.state_after})")
        rec.released = True
        self._restore_signals()
        return self.record.as_dict()

    def _restore_signals(self) -> None:
        for num, prior in list(self._prior_handlers.items()):
            try:
                signal.signal(num, prior)
            except (ValueError, OSError, RuntimeError):
                pass
        self._prior_handlers.clear()

    # --------------------------------------------------------------- observations
    def chat_during(self, prompt: str, **kwargs: Any) -> Dict[str, Any]:
        """Ask the LLM something *while* L2 is demoted, and record the answer."""
        answer = chat(self.base_url, prompt, timeout=self.timeout, **kwargs)
        self.record.chat_during_ok = bool(answer.get("ok"))
        return answer

    def note_chat_during(self, answer: Dict[str, Any]) -> None:
        self.record.chat_during_ok = bool(answer.get("ok"))

    # ------------------------------------------------------------------ plumbing
    def __enter__(self) -> "L2DemoteLease":
        return self.acquire()

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> bool:
        self.release()
        return False

    def as_dict(self) -> Dict[str, Any]:
        return self.record.as_dict()

    @property
    def acquired(self) -> bool:
        return bool(self.record.acquired)

    @property
    def released(self) -> bool:
        return bool(self.record.released)

