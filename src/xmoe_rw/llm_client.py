"""Minimal, never-raising HTTP client for the anchor LLM side of the engine.

The Strata production server exposes an OpenAI-compatible surface.  Only two
routes are actually usable for prompt work here:

* ``GET  /v1/models``           liveness + model discovery
* ``POST /v1/chat/completions`` text expansion / tagging

There is no ``/v1/embeddings`` route and no hidden-state endpoint, so feature
vector exchange has to happen out of band (teacher cache files).  The exact
route evidence lives in ``docs/architecture.md``.

Every public call returns a dict with an ``ok`` flag and never raises: an
unreachable server degrades into ``{"ok": False, "error": ...}`` so callers can
fall back to offline conditioning instead of crashing a generation run.
"""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
from typing import Any, Dict, Iterable, List, Optional, Sequence

__all__ = [
    "DEFAULT_BASE_URL_ENV",
    "DEFAULT_TIMEOUT",
    "DEFAULT_MAX_TOKENS",
    "TAG_LIMIT",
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


def normalize_base_url(value: Optional[str]) -> str:
    """Return a bare ``scheme://host[:port]`` base, or ``""`` for offline."""
    if value is None:
        return ""
    text = str(value).strip()
    if not text or text.lower() in {"none", "off", "offline", "disable", "disabled"}:
        return ""
    if "://" not in text:
        text = "http://" + text
    return text.rstrip("/")


def endpoint(base_url: str, path: str) -> str:
    """Join a base URL and an API path."""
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


def chat(
    base_url: str,
    prompt: str,
    *,
    model: str = "",
    system: str = "",
    temperature: float = 0.7,
    max_tokens: int = DEFAULT_MAX_TOKENS,
    timeout: float = DEFAULT_TIMEOUT,
) -> Dict[str, Any]:
    """``POST /v1/chat/completions`` with a never-raising contract."""
    base = normalize_base_url(base_url)
    messages: List[Dict[str, str]] = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": prompt})
    payload: Dict[str, Any] = {
        "messages": messages,
        "temperature": float(temperature),
        "max_tokens": int(max_tokens),
        "stream": False,
    }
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
    raw = _request(endpoint(base, "/v1/chat/completions"), payload=payload, timeout=timeout)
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
