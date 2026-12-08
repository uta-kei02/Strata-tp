"""Bidirectional NDJSON worker: JIT self-evolution plus a CLIP-free draw.

``out/Strata`` starts one worker per turn and talks to it over stdin / stdout,
one JSON object per line.  The point of the split is the think window: the
vessel sends ``pre_evolve`` the moment it has tapped ``h_pre``, so phase A
trains *while* the LLM is still writing the scene, and ``finalize_and_render``
lands the settled description right afterwards.  A worker that never hears
back -- ``draw: false``, a dropped socket -- is aborted, which frees CLIP and
writes nothing back.

Protocol (request ``cmd`` -> reply ``event``)::

    pre_evolve            -> pre_evolve_accepted, then pre_evolve_ready
    finalize_and_render   -> done            (phase A-2, free CLIP, draw)
    abort                 -> aborted        (nothing persisted)
    status                -> status          (no state change)
    oneshot               -> done            (all three stages, one request)
    stdin closes          -> eof + the abort report, because an unsettled turn
    idle past --idle-exit-s -> idle_timeout + the abort report

A dropped socket is a turn the vessel no longer wants: the teacher goes free
and nothing is written back, and the closing event carries that report so the
caller learns the outcome instead of reading a silent pipe.

Two clip flags travel in every report: ``clip_loaded`` says the teacher was
opened at some point in the turn, ``teacher_open`` says whether it is still
resident as the reply goes out -- an abort or a finish frees it, so the honest
reading of a closed turn is ``clip_loaded: true`` with ``teacher_open: false``.

Every closing row -- ``aborted``, ``eof``, ``idle_timeout`` -- carries a
``reason`` string, whether it came from the caller, from a closed pipe, or from
the idle timer, so the caller never has to guess which of the three ended it.

Replies never interleave: every line goes out through one lock, and stage A-1
progress is reported by the watcher thread while the main loop keeps reading
stdin.  Errors answer ``{"event": "error", ...}`` and a terminal stage still
gets its ``done`` line, so a caller never has to guess whether the turn ended.
"""

from __future__ import annotations

import argparse
import json
import os
import select
import sys
import threading
import time
from pathlib import Path
from typing import Any, Callable, Mapping

import numpy as np
import torch

from ..jit_synthesis import (
    JitSynthesisConfig,
    JitSynthesisError,
    JitSynthesisSession,
)

#: commands the worker understands
PRE_EVOLVE = "pre_evolve"
FINALIZE_AND_RENDER = "finalize_and_render"
ABORT = "abort"
STATUS = "status"
ONESHOT = "oneshot"
KNOWN_COMMANDS = (PRE_EVOLVE, FINALIZE_AND_RENDER, ABORT, STATUS, ONESHOT)

#: terminal events, and the marker the loop emits when stdin closes
ACCEPTED_EVENT = "pre_evolve_accepted"
READY_EVENT = "pre_evolve_ready"
DONE_EVENT = "done"
ABORTED_EVENT = "aborted"
STATUS_EVENT = "status"
ERROR_EVENT = "error"
EOF_EVENT = "eof"

#: request keys that steer the run but are not configuration fields
REQUEST_ONLY_KEYS = frozenset(
    {
        "cmd",
        "hidden_pre_path",
        "h_post_path",
        "hidden_post_path",
        "tap_key",
        "h_post_key",
        "bootstrap_prompts",
        "prompt",
        "negative_prompt",
        "reason",
        "threaded",
        "width",
        "height",
        "steps",
        "cfg_scale",
        "seed",
        "out_png",
    }
)

#: tap files the sequence hidden state may arrive in
TAP_SUFFIXES = (".npy", ".npz", ".pt", ".pth")

#: how long the loop blocks in one stdin poll, in seconds
POLL_S = 0.05


class JitWorkerError(RuntimeError):
    """A bad request, rather than a bug in the pipeline."""


# --------------------------------------------------------------------------- #
# request plumbing
# --------------------------------------------------------------------------- #
def _reject(path: Path, name: str, detail: str) -> JitWorkerError:
    return JitWorkerError(f"{name}={str(path)!r} {detail}")


def _pick_from_mapping(rows: Any, key: str | None, path: Path, name: str) -> Any:
    keys = [str(row) for row in getattr(rows, "files", []) or list(rows.keys())]
    if key:
        if key not in keys:
            raise _reject(path, name, f"holds no entry {key!r}; entries: " + ", ".join(keys))
        return rows[key]
    if len(keys) == 1:
        return rows[keys[0]]
    raise _reject(path, name, f"holds {len(keys)} entries, say which one via tap_key: " + ", ".join(keys))


def load_tap(path: Any, *, key: str | None = None, name: str = "hidden_pre_path") -> torch.Tensor:
    """Read a tapped hidden sequence from ``.npy`` / ``.npz`` / ``.pt`` / ``.pth``.

    The prefill booster hands over the whole token column, so ``[T, N]`` is the
    normal shape and ``[N]`` / ``[1, T, N]`` are accepted too; anything else is
    refused by :func:`xmoe_rw.cold_clone_rw.normalize_hidden` downstream.
    """
    if path is None or not str(path).strip():
        raise JitWorkerError(f"{name} is required (a .npy / .npz / .pt / .pth tap file)")
    source = Path(str(path))
    if not source.exists():
        raise _reject(source, name, "does not exist")
    suffix = source.suffix.lower()
    if suffix not in TAP_SUFFIXES:
        raise _reject(source, name, "must end in one of " + ", ".join(TAP_SUFFIXES))
    try:
        if suffix == ".npz":
            # Only an .npz is a container, and only it closes as a context manager.
            with np.load(source, allow_pickle=False) as rows:
                array = _pick_from_mapping(rows, key, source, name)
            tensor = torch.as_tensor(np.asarray(array))
        elif suffix == ".npy":
            tensor = torch.as_tensor(np.load(source, allow_pickle=False))
        else:
            payload = torch.load(source, map_location="cpu", weights_only=True)
            if isinstance(payload, Mapping):
                payload = _pick_from_mapping(payload, key, source, name)
            if isinstance(payload, (list, tuple)):
                payload = payload[0]
            tensor = payload if isinstance(payload, torch.Tensor) else torch.as_tensor(payload)
    except JitWorkerError:
        raise
    except Exception as exc:  # numpy / pickle / torch all report their own way
        raise _reject(source, name, f"is unreadable: {type(exc).__name__}: {exc}") from exc
    if tensor.dtype == torch.bfloat16:
        tensor = tensor.float()
    tensor = tensor.detach()
    while tensor.dim() > 2 and tensor.shape[0] == 1:
        tensor = tensor[0]
    if tensor.dim() > 3:
        raise _reject(source, name, f"has rank {tensor.dim()}, expected [N], [T,N] or [1,T,N]")
    return tensor


def _opt_int(value: Any, name: str) -> int | None:
    if value is None or (isinstance(value, str) and not value.strip()):
        return None
    try:
        return int(value)
    except (TypeError, ValueError) as exc:
        raise JitWorkerError(f"{name} must be a whole number, got {value!r}") from exc


def _opt_float(value: Any, name: str) -> float | None:
    if value is None or (isinstance(value, str) and not value.strip()):
        return None
    try:
        return float(value)
    except (TypeError, ValueError) as exc:
        raise JitWorkerError(f"{name} must be a number, got {value!r}") from exc


def config_from_request(row: Mapping[str, Any]) -> JitSynthesisConfig:
    """Configuration half of a request; every other key steers the run itself.

    An unknown key still fails loudly -- ``bootstap_steps`` drawing 32 steps
    instead of 120 is the kind of bug nobody notices in a picture.
    """
    given = {str(k): v for k, v in dict(row or {}).items() if str(k) not in REQUEST_ONLY_KEYS}
    return JitSynthesisConfig.from_mapping(given)


def build_session(
    row: Mapping[str, Any] | None = None,
    *,
    unet_loader: Callable[..., Any] | None = None,
    vae_loader: Callable[..., Any] | None = None,
    teacher_factory: Callable[[], Any] | None = None,
) -> JitSynthesisSession:
    """Open a session from a request, with the loaders a test wants to inject."""
    return JitSynthesisSession(
        config_from_request(row),
        unet_loader=unet_loader,
        vae_loader=vae_loader,
        teacher_factory=teacher_factory,
    )


def _prompt_of(row: Mapping[str, Any]) -> str:
    """A request carries its own prompt; the synthesis config never holds one."""
    return str(row.get("prompt") or "")


def run_oneshot(
    row: Mapping[str, Any],
    *,
    session: JitSynthesisSession | None = None,
    unet_loader: Callable[..., Any] | None = None,
    vae_loader: Callable[..., Any] | None = None,
    teacher_factory: Callable[[], Any] | None = None,
) -> dict[str, Any]:
    """All three stages back to back, on the main thread -- no streaming needed."""
    row = dict(row or {})
    session = session or build_session(
        row, unet_loader=unet_loader, vae_loader=vae_loader, teacher_factory=teacher_factory
    )
    h_pre = load_tap(row.get("hidden_pre_path"))
    session.start_pre_evolve(
        h_pre,
        _prompt_of(row),
        row.get("cold_experts") or None,
        row.get("bootstrap_prompts"),
        threaded=bool(row.get("threaded", False)),
    )
    h_post_path = row.get("h_post_path") or row.get("hidden_post_path")
    h_post = load_tap(h_post_path, key=row.get("h_post_key"), name="h_post_path") if h_post_path else None
    session.finish_evolve(h_post, str(row.get("prompt") or ""), str(row.get("negative_prompt") or ""))
    return session.render(
        width=_opt_int(row.get("width"), "width"),
        height=_opt_int(row.get("height"), "height"),
        steps=_opt_int(row.get("steps"), "steps"),
        cfg_scale=_opt_float(row.get("cfg_scale"), "cfg_scale"),
        seed=_opt_int(row.get("seed"), "seed"),
        out_png=None if row.get("out_png") is None else str(row.get("out_png")),
    )


def run_request(
    row: Mapping[str, Any],
    *,
    session: JitSynthesisSession | None = None,
    unet_loader: Callable[..., Any] | None = None,
    vae_loader: Callable[..., Any] | None = None,
    teacher_factory: Callable[[], Any] | None = None,
) -> dict[str, Any]:
    """One request in, one finished turn out -- the in-process form of ``oneshot``."""
    return run_oneshot(
        row,
        session=session,
        unet_loader=unet_loader,
        vae_loader=vae_loader,
        teacher_factory=teacher_factory,
    )


# --------------------------------------------------------------------------- #
# the NDJSON loop
# --------------------------------------------------------------------------- #
class _Emitter:
    """One stdout line at a time; a worker reply is never half-written."""

    def __init__(self, stream: Any) -> None:
        self._stream = stream
        self._lock = threading.Lock()

    def emit(self, row: Mapping[str, Any]) -> None:
        text = json.dumps(dict(row), ensure_ascii=True, sort_keys=False)
        with self._lock:
            try:
                self._stream.write(text + "\n")
                self._stream.flush()
            except Exception:  # pragma: no cover - a closed pipe ends the turn
                pass


def _watch_stage_a1(session: JitSynthesisSession, out: _Emitter, stop: threading.Event) -> None:
    """Tell the caller the moment phase A-1 stops, without blocking stdin."""
    while not stop.is_set():
        if not session.pre_running():
            out.emit({"event": READY_EVENT, **session.report()})
            return
        time.sleep(POLL_S)


def _finish_row(rep: Mapping[str, Any], cmd: str) -> dict[str, Any]:
    png = rep.get("png") or {}
    return {"event": DONE_EVENT, "cmd": cmd, "ok": bool(png.get("ok")), **rep}


def serve_ndjson(
    stdin: Any = None,
    stdout: Any = None,
    *,
    unet_loader: Callable[..., Any] | None = None,
    vae_loader: Callable[..., Any] | None = None,
    teacher_factory: Callable[[], Any] | None = None,
    poll_s: float = POLL_S,
    idle_exit_s: float = 0.0,
) -> int:
    """Read commands until a terminal one, or until stdin closes.

    Returns ``0`` after ``done`` / ``aborted`` (and after a clean EOF), ``1``
    when the terminal stage itself failed.
    """
    in_stream = stdin if stdin is not None else sys.stdin
    out = _Emitter(stdout if stdout is not None else sys.stdout)
    try:
        fd = int(in_stream.fileno())
    except (OSError, ValueError, AttributeError):
        fd = -1
    buffer = ""
    session: JitSynthesisSession | None = None
    stop_watch = threading.Event()
    watcher: threading.Thread | None = None
    exit_code = 0
    ended = False
    last_command = time.monotonic()

    def read_line() -> str | None:
        """One request line, or ``''`` at EOF; never blocks longer than poll_s."""
        nonlocal buffer
        while True:
            head, sep, rest = buffer.partition("\n")
            if sep:
                buffer = rest
                return head
            if fd >= 0:
                try:
                    ready, _, _ = select.select([fd], [], [], poll_s)
                except (ValueError, OSError):
                    ready = []
                if not ready:
                    return None
                try:
                    chunk = os.read(fd, 65536)
                except OSError:
                    return ""
                if not chunk:
                    return ""
                buffer += chunk.decode("utf-8", errors="replace")
            else:
                line = in_stream.readline()
                if not line:
                    return ""
                buffer += line

    def start_watcher() -> None:
        nonlocal watcher
        if session is not None and session.pre_running() and watcher is None:
            watcher = threading.Thread(
                target=_watch_stage_a1, args=(session, out, stop_watch),
                name="xmoe-jit-worker-ready", daemon=True,
            )
            watcher.start()

    while not ended:
        line = read_line()
        if line is None:
            if idle_exit_s > 0 and (time.monotonic() - last_command) > idle_exit_s:
                idle_reason = f"idle for more than {idle_exit_s} s"
                if session is not None and session.stage not in ("rendered", "finished", "aborted"):
                    out.emit({"event": "idle_timeout",
                              **session.abort(reason=idle_reason), "reason": idle_reason})
                else:
                    out.emit({"event": "idle_timeout",
                              "state": session.stage if session is not None else "new",
                              "reason": idle_reason})
                ended = True
            continue
        if line == "":
            eof_reason = "stdin closed before the turn was settled"
            if session is not None and session.stage not in ("rendered", "finished", "aborted"):
                out.emit({"event": EOF_EVENT,
                          **session.abort(reason=eof_reason), "reason": eof_reason})
            else:
                out.emit({"event": EOF_EVENT,
                          "state": session.stage if session is not None else "new",
                          "reason": eof_reason})
            ended = True
            break
        text = line.strip()
        if not text:
            continue
        last_command = time.monotonic()
        try:
            row = json.loads(text)
        except ValueError as exc:
            out.emit({"event": ERROR_EVENT, "error": f"malformed JSON: {exc}"})
            continue
        if not isinstance(row, dict):
            out.emit({"event": ERROR_EVENT, "error": f"a request must be a JSON object, got {type(row).__name__}"})
            continue
        cmd = str(row.get("cmd") or ONESHOT).strip().lower()
        try:
            if cmd == PRE_EVOLVE:
                session = build_session(row, unet_loader=unet_loader, vae_loader=vae_loader,
                                        teacher_factory=teacher_factory)
                rep = session.start_pre_evolve(
                    load_tap(row.get("hidden_pre_path")),
                    _prompt_of(row),
                    row.get("cold_experts") or None,
                    row.get("bootstrap_prompts"),
                    threaded=bool(row.get("threaded", True)),
                )
                out.emit({
                    "event": ACCEPTED_EVENT,
                    "mode": rep["mode"],
                    "state": rep["state"],
                    "clip_skipped": rep["clip_skipped"],
                    "sequence": rep["sequence"],
                    "decision": rep["decision"],
                })
                if session.pre_running():
                    start_watcher()
                else:
                    out.emit({"event": READY_EVENT, **rep})
            elif cmd == FINALIZE_AND_RENDER:
                if session is None:
                    session = build_session(row, unet_loader=unet_loader, vae_loader=vae_loader,
                                            teacher_factory=teacher_factory)
                    h_pre = load_tap(row.get("hidden_pre_path"))
                    session.start_pre_evolve(
                        h_pre, _prompt_of(row), row.get("cold_experts") or None,
                        row.get("bootstrap_prompts"), threaded=False,
                    )
                stop_watch.set()
                h_post_path = row.get("h_post_path") or row.get("hidden_post_path")
                h_post = (load_tap(h_post_path, key=row.get("h_post_key"), name="h_post_path")
                          if h_post_path else None)
                session.finish_evolve(h_post, str(row.get("prompt") or ""),
                                      str(row.get("negative_prompt") or ""))
                rep = session.render(
                    width=_opt_int(row.get("width"), "width"),
                    height=_opt_int(row.get("height"), "height"),
                    steps=_opt_int(row.get("steps"), "steps"),
                    cfg_scale=_opt_float(row.get("cfg_scale"), "cfg_scale"),
                    seed=_opt_int(row.get("seed"), "seed"),
                    out_png=None if row.get("out_png") is None else str(row.get("out_png")),
                )
                out.emit(_finish_row(rep, cmd))
                exit_code = 0 if rep.get("png") and rep["png"].get("ok") else 1
                ended = True
            elif cmd == ABORT:
                stop_watch.set()
                reason = str(row.get("reason") or "the caller no longer wants a picture")
                if session is None:
                    out.emit({"event": ABORTED_EVENT, "state": "new", "reason": reason,
                              "clip_loaded": False, "teacher_open": False})
                else:
                    # ``report()`` describes the turn; the reason the caller gave is
                    # echoed alongside it so every aborted row carries one.
                    out.emit({"event": ABORTED_EVENT, **session.abort(reason=reason),
                              "reason": reason})
                ended = True
            elif cmd == STATUS:
                out.emit({"event": STATUS_EVENT, **(session.report() if session else {"state": "new"})})
            elif cmd == ONESHOT:
                rep = run_request(row, unet_loader=unet_loader, vae_loader=vae_loader,
                                  teacher_factory=teacher_factory)
                out.emit(_finish_row(rep, cmd))
                exit_code = 0 if rep.get("png") and rep["png"].get("ok") else 1
                ended = True
            else:
                out.emit({"event": ERROR_EVENT, "cmd": cmd,
                          "error": "unknown command; valid: " + ", ".join(KNOWN_COMMANDS)})
        except (JitSynthesisError, JitWorkerError) as exc:
            out.emit({"event": ERROR_EVENT, "cmd": cmd,
                      "error": f"{cmd}: {type(exc).__name__}: {exc}"})
            if cmd in (FINALIZE_AND_RENDER, ONESHOT):
                out.emit({"event": DONE_EVENT, "cmd": cmd, "ok": False})
                exit_code = 1
                ended = True
        except Exception as exc:  # never die quietly on a worker pipe
            out.emit({"event": ERROR_EVENT, "cmd": cmd,
                      "error": f"{cmd}: {type(exc).__name__}: {exc}"})
            if cmd in (FINALIZE_AND_RENDER, ONESHOT):
                out.emit({"event": DONE_EVENT, "cmd": cmd, "ok": False})
                exit_code = 1
                ended = True
    stop_watch.set()
    if watcher is not None:
        watcher.join(timeout=2.0)
    return exit_code


def main(argv: list[str] | None = None) -> int:
    """CLI: ``--request`` for one shot, otherwise the NDJSON loop on stdin."""
    parser = argparse.ArgumentParser(
        prog="xmoe-jit-image-worker",
        description=(
            "JIT self-evolution and a CLIP-free SDXL draw, as NDJSON on stdin/stdout. "
            f"Commands: {', '.join(KNOWN_COMMANDS)}."
        ),
    )
    parser.add_argument("--request", "-r", help="run one turn from this JSON file and exit")
    parser.add_argument("--ndjson", action="store_true", help="drive the session over stdin/stdout")
    parser.add_argument("--idle-exit-s", type=float, default=0.0,
                        help="give up and free the card after this much silence (0 = wait forever)")
    parser.add_argument("--print-config", action="store_true",
                        help="print the resolved configuration for --request and exit")
    args = parser.parse_args(argv)

    if args.request:
        source = Path(args.request)
        try:
            row = json.loads(source.read_text(encoding="utf-8"))
        except OSError as exc:
            print(json.dumps({"event": ERROR_EVENT, "error": f"unreadable request file: {exc}"}))
            return 2
        except ValueError as exc:
            print(json.dumps({"event": ERROR_EVENT, "error": f"malformed request JSON: {exc}"}))
            return 2
        if args.print_config:
            try:
                print(json.dumps(config_from_request(row).to_mapping(), indent=2, sort_keys=True))
            except (JitSynthesisError, JitWorkerError) as exc:
                print(json.dumps({"event": ERROR_EVENT, "error": str(exc)}))
                return 2
            return 0
        out = _Emitter(sys.stdout)
        try:
            rep = run_request(row)
        except (JitSynthesisError, JitWorkerError) as exc:
            out.emit({"event": ERROR_EVENT, "cmd": ONESHOT, "error": f"{type(exc).__name__}: {exc}"})
            out.emit({"event": DONE_EVENT, "cmd": ONESHOT, "ok": False})
            return 1
        except Exception as exc:  # pragma: no cover - a real bug, reported not swallowed
            out.emit({"event": ERROR_EVENT, "cmd": ONESHOT, "error": f"{type(exc).__name__}: {exc}"})
            out.emit({"event": DONE_EVENT, "cmd": ONESHOT, "ok": False})
            return 1
        out.emit(_finish_row(rep, ONESHOT))
        return 0 if rep.get("png") and rep["png"].get("ok") else 1

    if not args.ndjson and sys.stdin.isatty():
        parser.print_help(sys.stderr)
        return 2
    return serve_ndjson(idle_exit_s=float(args.idle_exit_s))


if __name__ == "__main__":
    raise SystemExit(main())
