"""A written trail for one learning run, and the two numbers a paper needs.

A run that only prints a final score cannot be argued with.  This module keeps
every progress and switch event the learner already produces -- one JSON object
per line, appended, each carrying ``elapsed_s`` from the moment the session
started -- so the shape of a curriculum is readable after the fact without a
post-mortem instrument.

Two derived numbers are recorded because a cosine by itself proves nothing.  An
embedding space is rarely isotropic, so a retrieved condition that scores 0.82
against its own prompt may score 0.80 against somebody else's, and the honest
headline is the *gap*, not the level:

* :func:`baseline_unrelated_cos` -- the mean cosine between teacher conditions
  that belong to **different** prompts.  That is the floor an expert has to
  clear by accident-free retrieval alone.
* :func:`top1_retrieval_acc` -- how often the trained expert's own output picks
  its own teacher out of a candidate pool instead of another prompt's teacher.

Both are computed on the host from vectors that were already saved: no device,
no extra forward pass, nothing that could disturb a card that is drawing.

Everything written here passes a hygiene gate: absolute paths are refused,
strings longer than a telemetry label are refused (a raw prompt cannot leak),
non-ascii is refused, and non-finite floats become ``null``.  Only counts,
numbers, hashes and base names survive.
"""

from __future__ import annotations

import json
import math
import os
import re
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

#: Layout of one trace line.  A reader that was written for another layout
#: refuses the file rather than trusting half of it.
TRACE_API_VERSION = 1

#: Default file name inside a state directory.
TRACE_FILE_NAME = "eval_trace.jsonl"

#: A telemetry label is short by nature.  Anything longer is prose -- which, in
#: this codebase, means a prompt the caller should not have handed us.
MAX_STR_LEN = 48

#: Bounds so one pathological call cannot turn a trace line into a page.
MAX_LIST_LEN = 64
MAX_MAPPING_LEN = 48
MAX_DEPTH = 4
MAX_FLOAT_DIGITS = 6

#: Placeholder for a value that existed but could not survive the hygiene gate.
SKIPPED = "<skipped>"

#: Keys every line carries, in this order.
EVENT_KEY = "event"
VERSION_KEY = "v"
ELAPSED_KEY = "elapsed_s"

_NON_ASCII_RX = re.compile(r"[^\x20-\x7e]")
_KEY_RX = re.compile(r"[^0-9a-z_.-]")
_LEADING_NUM_RX = re.compile(r"^\d")
_MULTI_SLASH_RX = re.compile(r"//+")


# --------------------------------------------------------------------------- #
# 1. hygiene: what may be written down at all
# --------------------------------------------------------------------------- #
def _scrub_roots() -> Tuple[str, ...]:
    """Directories whose presence in a string means "a local path"."""
    roots: List[str] = []
    for name in ("HOME", "TMPDIR", "TEMP", "TMP"):
        value = str(os.environ.get(name) or "")
        if len(value) > 1:
            roots.append(value)
    try:
        cwd = str(Path.cwd())
    except Exception:  # pragma: no cover - a vanished cwd
        cwd = ""
    if len(cwd) > 1:
        roots.append(cwd)
    return tuple(sorted({row for row in roots if row.startswith("/") or ":" in row}))


def looks_like_path(text: str) -> bool:
    """True when *text* is a location rather than a label.

    A base name may hold dots, dashes and words; it may not hold a slash.  That
    single rule catches every absolute path, every repo-relative path and every
    cache key built from one, without naming a machine.
    """
    if not text:
        return False
    if "/" in text or "\\" in text:
        return True
    if re.match(r"^[A-Za-z]:[\\/]", text):
        return True
    return False


def _scrubbed_copy(text: str) -> Optional[str]:
    for root in _scrub_roots():
        if root and root in text:
            return None
    return text


def _plain_number(value: Any) -> Optional[float]:
    """One scalar from a tensor-like object, or None."""
    raw = value
    tolist = getattr(raw, "tolist", None)
    if callable(tolist):
        try:
            raw = tolist()
        except Exception:  # pragma: no cover - exotic object
            return None
    if isinstance(raw, list):
        if len(raw) != 1:
            return None
        raw = raw[0]
    if isinstance(raw, bool):
        return None
    if isinstance(raw, (int, float)):
        number = float(raw)
        return number if math.isfinite(number) else None
    return None


def _stringify_key(key: Any) -> str:
    label = str(key or "").strip().lower()
    if not label or _NON_ASCII_RX.search(label):
        return ""
    label = _KEY_RX.sub("_", label).strip("_")
    if not label:
        return ""
    if _LEADING_NUM_RX.match(label):
        label = "n_" + label
    return label[:MAX_STR_LEN]


def sanitize_value(value: Any, *, depth: int = 0) -> Tuple[bool, Any]:
    """Return ``(kept, value)`` for one telemetry value.

    ``kept`` is False when the value had to be dropped.  Numbers are rounded so
    a line stays readable and diff-stable; a non-finite float becomes ``None``
    rather than the invalid JSON token it would otherwise print as.
    """
    if value is None or isinstance(value, bool):
        return True, value
    if isinstance(value, int):
        return True, int(value)
    if isinstance(value, float):
        if not math.isfinite(value):
            return True, None
        return True, round(float(value), MAX_FLOAT_DIGITS)
    if isinstance(value, str):
        text = _MULTI_SLASH_RX.sub("/", str(value)).strip()
        if not text or len(text) > MAX_STR_LEN:
            return False, None
        if _NON_ASCII_RX.search(text):
            return False, None
        if looks_like_path(text):
            return False, None
        if _scrubbed_copy(text) is None:
            return False, None
        return True, text
    if isinstance(value, Mapping):
        if depth >= MAX_DEPTH:
            return False, None
        out: Dict[str, Any] = {}
        for key, item in value.items():
            label = _stringify_key(key)
            if not label or len(out) >= MAX_MAPPING_LEN:
                continue
            kept, clean = sanitize_value(item, depth=depth + 1)
            if kept:
                out[label] = clean
        return (True, out) if out else (False, None)
    if isinstance(value, (list, tuple, set)):
        if depth >= MAX_DEPTH:
            return False, None
        rows = []
        for item in list(value)[:MAX_LIST_LEN]:
            kept, clean = sanitize_value(item, depth=depth + 1)
            if not kept:
                return False, None
            rows.append(clean)
        return True, rows
    item = _plain_number(value)
    if item is not None:
        return True, item
    return False, None


def sanitize_row(row: Optional[Mapping[str, Any]]) -> Tuple[dict[str, Any], int]:
    """Sanitize one event payload, returning ``(clean, n_dropped)``."""
    clean: Dict[str, Any] = {}
    dropped = 0
    for key, value in dict(row or {}).items():
        label = _stringify_key(key)
        if not label or label in (VERSION_KEY, EVENT_KEY, ELAPSED_KEY):
            continue
        kept, value = sanitize_value(value)
        if kept:
            clean[label] = value
        else:
            dropped += 1
    return clean, dropped


# --------------------------------------------------------------------------- #
# 1b. the one line an operator watches while a turn is in flight
# --------------------------------------------------------------------------- #
#: What a stage transition leaves on stderr.  The mother vessel relays the line
#: verbatim as its own, so the shape is fixed here rather than guessed at by
#: whoever reads it: flat ``key=value``, ASCII only, numbers and base names --
#: never a path, never a prompt.
PROGRESS_PREFIX = "[xmoe] jit:"

#: Characters a value may contain without being quoted inside a progress line.
PROGRESS_BARE_CHARS = frozenset(
    "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_.:+-"
)

#: The fields that always head a progress line, so a grep has something fixed.
PROGRESS_HEAD_KEYS = ("phase", "kind", "elapsed_s", "event")


def _head_label(text: Any) -> str:
    """A phase or event word that is safe to print, or the empty string."""
    label = str(text or "")[:MAX_STR_LEN]
    if not label or _NON_ASCII_RX.search(label) or looks_like_path(label):
        return ""
    return label


def progress_value(value: Any) -> str:
    """Render one progress value for a flat log line, quoting only what needs it."""
    if value is None:
        return ""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, str):
        if value and all(ch in PROGRESS_BARE_CHARS for ch in value):
            return value
        return json.dumps(value, ensure_ascii=True)
    if isinstance(value, float):
        return f"{value:.6g}"
    if isinstance(value, (list, tuple)):
        return json.dumps(list(value), ensure_ascii=True)
    return str(value)


def progress_line(row: Mapping[str, Any], *, prefix: str = PROGRESS_PREFIX) -> str:
    """One flat ``key=value`` line for one progress row.

    ``kind`` is printed as ``event=`` because that is the word an operator
    greps for; whatever else the caller carried follows, in the order it was
    given.  Sanitizing is the caller's job -- see :func:`announce`.
    """
    given = dict(row or {})
    parts = [
        prefix,
        f"phase={progress_value(given.get('phase'))}",
        f"event={progress_value(given.get('kind'))}",
        f"elapsed_s={progress_value(given.get('elapsed_s'))}",
    ]
    for key, value in given.items():
        if key in PROGRESS_HEAD_KEYS or value is None:
            continue
        parts.append(f"{key}={progress_value(value)}")
    return " ".join(parts)


def announce(
    row: Optional[Mapping[str, Any]] = None,
    *,
    phase: str = "",
    kind: str = "",
    elapsed_s: Optional[float] = None,
    sink: Optional[Callable[[Mapping[str, Any]], None]] = None,
    trail: Any = None,
    stream: Any = None,
    prefix: str = PROGRESS_PREFIX,
    **extra: Any,
) -> dict[str, Any]:
    """Say one transition out loud, and never fail the run for saying it.

    The row goes three places: one flat line on ``stream`` (stderr by default),
    one copy to ``sink`` (a worker channel), and one line to ``trail`` (an
    :class:`EvalTracer`, or anything with an ``event()``).  Every field passes
    :func:`sanitize_row` first, so a path, a prompt or a non-ASCII blob costs
    itself a slot in the line instead of taking the picture with it.  A closed
    stderr, a raising sink or a read-only state dir is a lost announcement.
    """
    given = dict(row or {})
    given.update(extra)
    head_phase = _head_label(phase or given.get("phase"))
    head_kind = _head_label(kind or given.get("kind") or given.get("event"))
    stamp = given.get(ELAPSED_KEY) if elapsed_s is None else elapsed_s
    clean, _dropped = sanitize_row(given)
    full: dict[str, Any] = {
        EVENT_KEY: str(given.get(EVENT_KEY) or "progress"),
        "phase": head_phase,
        "kind": head_kind,
        ELAPSED_KEY: 0.0 if stamp is None else stamp,
    }
    full.update(clean)
    try:
        out = stream if stream is not None else sys.stderr
        out.write(progress_line(full, prefix=prefix) + "\n")
        flush = getattr(out, "flush", None)
        if callable(flush):
            flush()
    except Exception:  # a closed stderr must never stop a run
        pass
    if sink is not None:
        try:
            sink(dict(full))
        except Exception:  # the channel is not the lesson
            pass
    if trail is not None:
        try:
            record = getattr(trail, "event", None)
            if callable(record):
                record(head_kind or head_phase or "event", full)
        except Exception:  # paper never breaks a run
            pass
    return full


# --------------------------------------------------------------------------- #
# 2. vectors: cosine on the host, whatever produced them
# --------------------------------------------------------------------------- #
def as_vector(value: Any) -> Optional[List[float]]:
    """A flat list of finite floats, from a tensor / ndarray / sequence."""
    if value is None:
        return None
    raw = value
    tolist = getattr(raw, "tolist", None)
    if callable(tolist):
        try:
            raw = tolist()
        except Exception:  # pragma: no cover
            return None
    if isinstance(raw, (bool, int, float, str)):
        raw = [raw]
    flat: List[float] = []

    def walk(node: Any, depth: int = 0) -> bool:
        if depth > 4:
            return False
        if isinstance(node, (list, tuple)):
            for child in node:
                if not walk(child, depth + 1):
                    return False
            return True
        if isinstance(node, bool):
            return False
        if isinstance(node, (int, float)):
            number = float(node)
            if not math.isfinite(number):
                return False
            flat.append(number)
            return True
        number = _plain_number(node)
        if number is None:
            return False
        flat.append(number)
        return True

    if not walk(raw):
        return None
    return flat or None


def cosine(a: Any, b: Any) -> Optional[float]:
    """Dot-product cosine between two vectors, ``None`` if unusable."""
    left = as_vector(a)
    right = as_vector(b)
    if not left or not right or len(left) != len(right):
        return None
    dot = 0.0
    norm_a = 0.0
    norm_b = 0.0
    for x, y in zip(left, right):
        dot += x * y
        norm_a += x * x
        norm_b += y * y
    if norm_a <= 0.0 or norm_b <= 0.0:
        return None
    return dot / math.sqrt(norm_a * norm_b)


def _labeled_vectors(rows: Any) -> List[Tuple[str, List[float]]]:
    """Normalise ``{key: vector}`` / ``[(key, vector)]`` / ``[vector]``.

    A row without a label gets a positional one prefixed with ``@``, which
    keeps it distinct from a real prompt key: a pool of unlabelled rows then
    yields no metric rather than a flattering one.
    """
    out: List[Tuple[str, List[float]]] = []
    if rows is None:
        return out
    if isinstance(rows, Mapping):
        items: Iterable[Tuple[Any, Any]] = rows.items()
    else:
        items = enumerate(rows)
    for index, item in items:
        key: Any = None
        payload: Any = item
        if not isinstance(rows, Mapping) and isinstance(item, (tuple, list)) and len(item) == 2:
            key, payload = item
        if key is None:
            key = index
        label = str(key or "").strip()
        if not label:
            label = "@%d" % int(index)
        elif not isinstance(rows, Mapping) and label.isdigit():
            label = "@" + label
        vector = as_vector(payload)
        if vector:
            out.append((label, vector))
    return out


def baseline_unrelated_cos(groups: Any) -> Optional[float]:
    """Mean cosine between conditions that belong to *different* prompts.

    ``groups`` is ``{prompt_key: vector}``, ``[(prompt_key, vector)]`` or a
    sequence of vectors (in which case each is its own prompt).  Every vector
    of prompt A is compared with every vector of prompt B, the pair-mean is
    taken inside the prompt pair, and the prompt pairs are averaged evenly --
    so one prompt illustrated nine times cannot outvote four prompts once.
    ``None`` when fewer than two prompts are present: with nothing unrelated to
    compare against, the number would be a fiction.
    """
    rows = _labeled_vectors(groups)
    by_key: Dict[str, List[List[float]]] = {}
    for key, vector in rows:
        by_key.setdefault(key, []).append(vector)
    keys = sorted(by_key)
    if len(keys) < 2:
        return None
    totals: List[float] = []
    for i, key_a in enumerate(keys):
        for key_b in keys[i + 1:]:
            pair: List[float] = []
            for left in by_key[key_a]:
                for right in by_key[key_b]:
                    score = cosine(left, right)
                    if score is not None:
                        pair.append(score)
            if pair:
                totals.append(sum(pair) / len(pair))
    if not totals:
        return None
    return sum(totals) / len(totals)


def top1_retrieval_acc(queries: Any, candidates: Any) -> Optional[float]:
    """How often an expert output retrieves its *own* teacher as rank one.

    ``queries`` are the learned expert outputs and ``candidates`` the pool of
    teacher conditions, each keyed by prompt.  For every query the candidate
    pool is ranked by cosine; a hit is rank one landing on the same prompt key.
    A tie for first place is credited fractionally, so a degenerate pool of
    identical candidates scores ``1 / n_prompts`` instead of zero or one.
    ``None`` when fewer than two prompts are in play.
    """
    asked = _labeled_vectors(queries)
    pool = _labeled_vectors(candidates)
    if not asked or not pool:
        return None
    if len({key for key, _ in asked} | {key for key, _ in pool}) < 2:
        return None
    credit = 0.0
    counted = 0
    for key, vector in asked:
        scores: List[Tuple[float, str]] = []
        for ckey, cvector in pool:
            score = cosine(vector, cvector)
            if score is not None:
                scores.append((score, ckey))
        if not scores:
            continue
        best = max(score for score, _ in scores)
        tied = [ckey for score, ckey in scores if score >= best - 1e-12]
        own = sum(1 for ckey in tied if ckey == key)
        credit += own / len(tied)
        counted += 1
    if not counted:
        return None
    return credit / counted


def retrieval_metrics(
    teacher_groups: Any,
    expert_groups: Any = None,
    *,
    round_to: int = 6,
) -> dict[str, Any]:
    """The two headline numbers plus the sample sizes behind them.

    With no ``expert_groups`` the teachers retrieve themselves, which is the
    ceiling the distractors allow rather than a claim about the expert -- the
    row says so through ``retrieval_queries``.
    """
    teachers = _labeled_vectors(teacher_groups)
    asked = list(teachers) if expert_groups is None else _labeled_vectors(expert_groups)
    baseline = baseline_unrelated_cos(teachers)
    accuracy = top1_retrieval_acc(asked, teachers)

    def rounded(value: Optional[float]) -> Optional[float]:
        if value is None:
            return None
        return round(float(value), int(round_to))

    return {
        "baseline_unrelated_cos": rounded(baseline),
        "top1_retrieval_acc": rounded(accuracy),
        "n_teacher_vectors": len(teachers),
        "n_teacher_prompts": len({key for key, _ in teachers}),
        "n_retrieval_queries": len(asked),
        "retrieval_queries": "teacher_self" if expert_groups is None else "expert",
    }


# --------------------------------------------------------------------------- #
# 3. the trail itself
# --------------------------------------------------------------------------- #
def default_trace_path(state_dir: str | Path) -> str:
    root = str(state_dir or "").strip()
    if not root:
        return ""
    return str(Path(root) / TRACE_FILE_NAME)


def format_line(row: Mapping[str, Any]) -> str:
    return json.dumps(dict(row), ensure_ascii=True, sort_keys=False, separators=(",", ":"))


def events_from_file(path: str | Path, *, limit: int = 0) -> List[dict[str, Any]]:
    """Read back a trail.  A blank or unparsable line is skipped, not fatal."""
    rows: List[dict[str, Any]] = []
    target = Path(str(path))
    if not target.is_file():
        return rows
    with target.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            try:
                parsed = json.loads(line)
            except ValueError:
                continue
            if isinstance(parsed, dict):
                rows.append(parsed)
                if limit and len(rows) >= int(limit):
                    break
    return rows


class EvalTracer:
    """Append progress events to one JSONL file, cheap and non-failing.

    A telemetry sink must never be the reason a run died, so every write is
    wrapped: the first failure is remembered in :attr:`io_error` and the tracer
    goes quiet.  ``on_event`` lets the same row feed a second destination (the
    worker's NDJSON channel, a log line) without anyone rebuilding the payload.
    """

    def __init__(
        self,
        state_dir: str | Path = "",
        path: str | Path = "",
        *,
        enabled: bool = True,
        started_at: Optional[float] = None,
        clock: Optional[Callable[[], float]] = None,
        on_event: Optional[Callable[[Mapping[str, Any]], None]] = None,
    ) -> None:
        self.enabled = bool(enabled)
        self.path = str(path or default_trace_path(state_dir))
        self._clock = clock or time.monotonic
        self._started = float(started_at if started_at is not None else self._clock())
        self._on_event = on_event
        self.io_error = ""
        self.n_events = 0
        self.n_dropped_fields = 0

    # -- timing ------------------------------------------------------------ #
    @property
    def elapsed_s(self) -> float:
        return max(0.0, round(float(self._clock() - self._started), MAX_FLOAT_DIGITS))

    def reset_clock(self, started_at: Optional[float] = None) -> None:
        self._started = float(started_at if started_at is not None else self._clock())

    # -- writing ----------------------------------------------------------- #
    def build(
        self,
        event: str,
        fields: Optional[Mapping[str, Any]] = None,
        **extra: Any,
    ) -> dict[str, Any]:
        payload = dict(fields or {})
        payload.update(extra)
        clean, dropped = sanitize_row(payload)
        self.n_dropped_fields += dropped
        row: dict[str, Any] = {
            VERSION_KEY: int(TRACE_API_VERSION),
            EVENT_KEY: str(event or "")[:MAX_STR_LEN],
            ELAPSED_KEY: self.elapsed_s,
        }
        row.update(clean)
        return row

    def event(
        self,
        event: str,
        fields: Optional[Mapping[str, Any]] = None,
        *,
        sink: bool = True,
        **extra: Any,
    ) -> Optional[dict[str, Any]]:
        """Record one event.  Returns the row, or ``None`` when disabled."""
        if not self.enabled:
            return None
        name = str(event or "").strip()
        if not name:
            return None
        row = self.build(name, fields, **extra)
        if sink:
            self._write(row)
        if self._on_event is not None:
            try:
                self._on_event(row)
            except Exception:  # pragma: no cover - a listener never breaks a run
                pass
        return row

    def _write(self, row: Mapping[str, Any]) -> None:
        if self.io_error or not self.path:
            return
        try:
            target = Path(self.path)
            target.parent.mkdir(parents=True, exist_ok=True)
            with target.open("a", encoding="utf-8") as handle:
                handle.write(format_line(row) + "\n")
            self.n_events += 1
        except OSError as exc:  # pragma: no cover - a read-only state dir
            self.io_error = str(getattr(exc, "strerror", None) or type(exc).__name__)


__all__ = [
    "ELAPSED_KEY",
    "EVENT_KEY",
    "EvalTracer",
    "PROGRESS_BARE_CHARS",
    "PROGRESS_HEAD_KEYS",
    "PROGRESS_PREFIX",
    "MAX_FLOAT_DIGITS",
    "MAX_LIST_LEN",
    "MAX_STR_LEN",
    "SKIPPED",
    "TRACE_API_VERSION",
    "TRACE_FILE_NAME",
    "VERSION_KEY",
    "as_vector",
    "announce",
    "baseline_unrelated_cos",
    "cosine",
    "default_trace_path",
    "events_from_file",
    "format_line",
    "looks_like_path",
    "progress_line",
    "progress_value",
    "retrieval_metrics",
    "sanitize_row",
    "sanitize_value",
    "top1_retrieval_acc",
]
