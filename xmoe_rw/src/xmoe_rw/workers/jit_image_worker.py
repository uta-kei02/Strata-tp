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
    fork_l2               -> fork_l2_ok      (book an L2 child in the learning pool)
    meta_map              -> meta_map_ok     (the weight-free brief for the thinker)
    linguistic_step       -> linguistic_step_ok (grow a read-back fork)
    pool_status           -> pool_status_ok  (the ledger, read only)
    bg_evolve_status      -> bg_evolve_status_ok (where the learner got to)
    rerender_chapters     -> rerender_chapters_ok (remembered scenes, newest weights)
    post_chapter_evolve   -> post_chapter_evolve_ok (teach on past the last chapter)
    stdin closes          -> eof + the abort report, because an unsettled turn
    idle past --idle-exit-s -> idle_timeout + the abort report

A dropped socket is a turn the vessel no longer wants: the teacher goes free
and nothing is written back, and the closing event carries that report so the
caller learns the outcome instead of reading a silent pipe.

The five pool commands answer ``<cmd>_ok`` and never end the turn, so a caller
that only wants the ledger -- or the fork book, or the thinker's brief -- can
ask without disturbing the draw.  ``keep_open: true`` on ``finalize_and_render``
/ ``oneshot`` / ``abort`` answers the closing event and stays resident: the
post-draw learner then keeps maturing the fork across the idle window, and an
arriving request takes it back at a step boundary.  ``--bg-grace-s`` caps that
window for a worker that is about to exit, so the newest weights are flushed
rather than lost.  Maturing never emits an extra line -- a strict reply parser
stays valid.

Under ``progressive_rerender`` a turn is one chapter of a longer walk: the tap,
prompt, seed and size of every chapter are booked as a re-drawable scene, the
picture ships from the trained expert alone (``teacher_blend: 0.0``) at its
deadline, and the vessel then asks for the chapters it already drew to be drawn
again from the newer weights.  A scene lives only as long as its tap file does,
so an accepted tap is copied into ``<state_dir>/progressive_taps/`` before the
next turn can overwrite it.  Off -- the default -- none of that happens and the
protocol is byte for byte what it always was.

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
import re
import shutil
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
    STAGE_PRE_DONE,
    STAGE_PRE_RUNNING,
    release_card,
)
from ..l2_fork_pool import (
    POOL_MANIFEST_FILENAME,
    TRACK_LINGUISTIC_RW,
    TRACK_MODALITY_GEN,
    TRACKS,
    L2ForkPool,
    L2ForkPoolError,
    key_from_tap,
    normalize_track,
)
from ..linguistic_rw import (
    DEFAULT_ANCHOR_DIM,
    DEFAULT_LINGUISTIC_LR,
    DEFAULT_RANK,
    LinguisticForkTrainer,
    LinguisticRwError,
    ResidualForkExpert,
    apply_meta_directives,
    build_meta_map,
)

#: commands the worker understands
PRE_EVOLVE = "pre_evolve"
FINALIZE_AND_RENDER = "finalize_and_render"
ABORT = "abort"
STATUS = "status"
ONESHOT = "oneshot"
#: pool-side commands: they answer ``<cmd>_ok`` and never end a turn
FORK_L2 = "fork_l2"
META_MAP = "meta_map"
LINGUISTIC_STEP = "linguistic_step"
POOL_STATUS = "pool_status"
BG_EVOLVE_STATUS = "bg_evolve_status"
#: progressive-schedule commands: they answer ``<cmd>_ok`` and never end a turn,
#: because a re-draw is one frame of a revision history rather than the picture
#: a turn ships.  ``rerender_chapters`` draws remembered scenes again from the
#: newest weights; ``post_chapter_evolve`` keeps teaching after the last chapter.
RERENDER_CHAPTERS = "rerender_chapters"
POST_CHAPTER_EVOLVE = "post_chapter_evolve"
KNOWN_COMMANDS = (
    PRE_EVOLVE,
    FINALIZE_AND_RENDER,
    ABORT,
    STATUS,
    ONESHOT,
    FORK_L2,
    META_MAP,
    LINGUISTIC_STEP,
    POOL_STATUS,
    BG_EVOLVE_STATUS,
    RERENDER_CHAPTERS,
    POST_CHAPTER_EVOLVE,
)
#: commands that close the turn unless the caller asked the worker to stay up
CLOSING_COMMANDS = (FINALIZE_AND_RENDER, ONESHOT, ABORT)
#: commands that only read: they answer, change nothing, and therefore must not
#: count as "the caller is still here".  A monitoring poll that kept resetting
#: the idle clock would make ``--idle-exit-s`` mean nothing, and a resident
#: worker holding a learner is exactly what that switch exists to stop.
READ_ONLY_COMMANDS = (STATUS, POOL_STATUS, BG_EVOLVE_STATUS)

#: a pool command replies ``<cmd>_ok``
OK_SUFFIX = "_ok"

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
        "warm_experts",
        "fired_experts",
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
        "keep_open",
        # the progressive schedule's own knobs: where each re-drawn chapter goes,
        # which chapters to re-draw, which revision the frames belong to, the tag a
        # scene is remembered under, and the caps of the after-chapters walk.  None
        # of them is a configuration field, so an old worker would reject them and
        # a new one must not.
        "renders",
        "tags",
        "revision",
        "scene_tag",
        "budget_s",
        "max_steps",
        "target_score",
        "rel_mse_ceiling",
    }
)

#: where the learning pool lives when a request does not name it
STATE_DIR_ENV = "XMOE_RW_STATE_DIR"

#: pool weight names -> the parameter names ``ResidualForkExpert.restore`` wants
DELTA_TO_PARAM = {
    "alpha": "alpha",
    "norm_weight": "norm.weight",
    "down": "down.weight",
    "up": "up.weight",
}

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
    progress_sink: Callable[[Mapping[str, Any]], Any] | None = None,
) -> JitSynthesisSession:
    """Open a session from a request, with the loaders a test wants to inject.

    ``progress_sink`` is this worker's NDJSON writer: a stage boundary the
    learner reaches becomes one more ``{"event": "progress", ...}`` line on the
    channel, which the mother vessel relays as its own log line and ignores when
    it is waiting for ``accepted`` / ``ready`` / ``done``.  A caller that never
    passes one still gets every line on stderr.
    """
    return JitSynthesisSession(
        config_from_request(row),
        unet_loader=unet_loader,
        vae_loader=vae_loader,
        teacher_factory=teacher_factory,
        progress_sink=progress_sink,
    )


def _prompt_of(row: Mapping[str, Any]) -> str:
    """A request carries its own prompt; the synthesis config never holds one."""
    return str(row.get("prompt") or "")


#: where an accepted tap is copied so a later chapter can still be re-drawn
PROGRESSIVE_TAP_DIRNAME = "progressive_taps"

#: a scene tag arrives from the caller and becomes a filename; nothing else survives
_TAG_UNSAFE = re.compile(r"[^A-Za-z0-9_.-]+")


def _safe_tag(value: Any, *, fallback: str = "scene") -> str:
    """One filename-safe scene tag, so a chapter name can never walk out of its dir."""
    text = _TAG_UNSAFE.sub("_", str(value or "").strip())[:64].strip("._")
    return text or str(fallback)


def _quiet_note(session: Any, text: str) -> None:
    """Hand a note to the session when it keeps notes; a note never breaks a turn."""
    writer = getattr(session, "_note", None)
    if callable(writer):
        try:
            writer(str(text))
        except Exception:  # pragma: no cover - the notes are not the lesson
            pass


def _archive_progressive_tap(session: Any, path: Any, tag: str) -> str:
    """Copy an accepted tap beside the bank and answer with the copy's path.

    A re-draw is only as good as the tap it re-routes, and the mother vessel writes
    its taps into a per-turn temporary place: by the time chapter four asks for
    chapter one again, that file is gone.  So the tap worth re-drawing from gets
    copied next to the bank, where the session's own state dir lives.  Best effort
    by design -- no state dir, a missing file or a read-only disk keeps the original
    path, and the worst case is that one chapter cannot be re-drawn later.
    """
    original = str(path or "").strip()
    if not original:
        return ""
    state_dir = getattr(session, "state_dir", None)
    source = Path(original)
    if state_dir is None or not source.exists():
        return original
    target_dir = Path(state_dir) / PROGRESSIVE_TAP_DIRNAME
    target = target_dir / (_safe_tag(tag) + (source.suffix.lower() or ".npy"))
    try:
        target_dir.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
    except OSError as exc:
        _quiet_note(
            session,
            f"progressive mode could not archive tap {original!r}: "
            f"{type(exc).__name__}: {exc}",
        )
        return original
    return str(target)


def _remember_scene(
    session: Any,
    row: Mapping[str, Any],
    *,
    tag: str = "",
    tap_path: Any = None,
) -> dict[str, Any]:
    """Book this chapter so the vessel can ask for it again later.

    Progressive mode ships each chapter at its deadline and then ships it again
    from newer weights as every later chapter arrives -- 1 picture, then 2, then 3,
    then 4 -- and a re-draw has to reproduce the chapter exactly: same tap, same
    prompt, same seed and size, only the weights allowed to change.  So the request
    that drew it is what gets recorded.  Off, and without a tap in hand, this
    records nothing at all and answers an empty row.
    """
    if session is None or not bool(getattr(session, "progressive", False)):
        return {}
    name = str(tag or row.get("scene_tag") or "").strip()
    if not name:
        # ``turn_index`` counts the turns that already *closed*, so chapter one is
        # standing on 0: the label is one ahead, and pre_evolve plus
        # finalize_and_render of one chapter land on the same tag and replace each
        # other instead of booking the chapter twice under two names.
        name = "turn%d" % (max(0, int(getattr(session, "turn_index", 0) or 0)) + 1)
    tap = str(tap_path or "").strip()
    if not tap:
        _quiet_note(session, f"scene {name!r} has no tap to re-draw from")
        return {}
    try:
        return dict(
            session.remember_progressive_scene(
                name,
                prompt=str(row.get("prompt") or ""),
                hidden_pre_path=_archive_progressive_tap(session, tap, name),
                seed=row.get("seed"),
                width=row.get("width"),
                height=row.get("height"),
                steps=row.get("steps"),
                cfg_scale=row.get("cfg_scale"),
            )
        )
    except (JitSynthesisError, JitWorkerError, TypeError, ValueError, OSError) as exc:
        _quiet_note(
            session,
            f"progressive mode could not book scene {name!r}: "
            f"{type(exc).__name__}: {exc}",
        )
        return {}


def _picture_row(rep: Mapping[str, Any], tag: str = "") -> dict[str, Any]:
    """One drawn chapter as the vessel wants it: file, seed, blend, scores, tag.

    ``render`` holds the draw's own facts -- where the PNG went, the seed it used,
    the blend that actually shipped -- while the cosines sit at the top of the
    report beside the fork the picture came from.  A revision frame needs both: the
    vessel shows the picture and the score that justified re-drawing it.
    """
    render = dict(rep.get("render") or {})
    png = dict(rep.get("png") or {})
    progressive = dict(rep.get("progressive") or {})
    return {
        "tag": str(tag or ""),
        "ok": bool(png.get("ok")),
        "path": str(render.get("path") or ""),
        "seed": render.get("seed"),
        "teacher_blend": render.get("teacher_blend"),
        "prompt": str(rep.get("prompt") or ""),
        "fork_id": str(progressive.get("fork_id") or rep.get("fork_id") or ""),
        "cold_slot_keys": [
            str(key)
            for key in (
                progressive.get("cold_slot_keys") or rep.get("cold_slot_keys") or ()
            )
        ],
        "cos_cond": rep.get("eval_cos"),
        "cos_pooled": rep.get("eval_cos_pooled"),
        "delta_cos_cond": rep.get("eval_delta_cos"),
        "delta_cos_pooled": rep.get("eval_delta_cos_pooled"),
        "delta_rel_mse_cond": rep.get("eval_delta_rel_mse_cond"),
        "png": png,
    }


def _out_png_map(value: Any) -> dict[str, str]:
    """``renders`` as a scene-tag -> output-path map, from either shape.

    The vessel has its own naming (``ch1_rev2.png``), so the caller names the files;
    a bare map is the natural shape and a list of ``{tag, out_png}`` rows is what a
    caller that already built a per-scene list has to hand.  Anything else is
    ignored, and a scene with no entry draws wherever the session would put it.
    """
    if isinstance(value, Mapping):
        return {str(key): str(path) for key, path in value.items() if path}
    if isinstance(value, (list, tuple)):
        rows: dict[str, str] = {}
        for item in value:
            if not isinstance(item, Mapping):
                continue
            path = item.get("out_png") or item.get("path")
            if not path:
                continue
            rows[str(item.get("tag") or "")] = str(path)
        return rows
    return {}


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
        warm_experts=row.get("warm_experts") or row.get("fired_experts"),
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
# the learning pool: fork book, meta map, read-back growth
# --------------------------------------------------------------------------- #
def _state_dir_of(row: Mapping[str, Any], *, name: str = "this command") -> Path:
    """The pool directory: the request first, then ``XMOE_RW_STATE_DIR``.

    Paths never come from the code, only from the caller or the environment --
    a worker checked into a repo has no business knowing where the SSD is.
    """
    raw = str(row.get("rw_state_dir") or os.environ.get(STATE_DIR_ENV) or "").strip()
    if not raw:
        raise JitWorkerError(
            f"{name} needs rw_state_dir (or {STATE_DIR_ENV}) to reach the learning pool"
        )
    return Path(raw)


def open_pool(row: Mapping[str, Any], *, name: str = "this command") -> L2ForkPool:
    """Load the persistent fork pool; a missing manifest is an empty pool.

    The pool is deliberately not held between commands: it is a small JSON
    ledger plus one weight file per fork, and re-reading it means a second
    writer -- the background learner, or another worker -- cannot be shadowed.
    """
    directory = _state_dir_of(row, name=name)
    return L2ForkPool.load(
        directory / POOL_MANIFEST_FILENAME,
        max_slots=_opt_int(row.get("max_slots"), "max_slots"),
    )


def _delta_of(expert: ResidualForkExpert) -> dict[str, torch.Tensor]:
    """The read-back fork as four tensors, the way a pool slot stores them."""
    return {
        "alpha": expert.alpha.detach().to("cpu").clone(),
        "norm_weight": expert.norm.weight.detach().to("cpu").clone(),
        "down": expert.down.weight.detach().to("cpu").clone(),
        "up": expert.up.weight.detach().to("cpu").clone(),
    }


def _params_of(stored: Mapping[str, Any], *, fork_id: str) -> dict[str, Any]:
    """Map a pool slot back onto ``ResidualForkExpert.restore`` parameter names.

    ``_delta_of`` writes flat names (``down``) while ``restore`` asks for the
    module's own (``down.weight``).  Guessing here would train a fork whose
    weights were silently left at init -- so an unrecognised slot is an error.
    """
    if not stored:
        raise JitWorkerError(f"fork {fork_id} has no stored weights to resume from")
    if "down.weight" in stored:
        return dict(stored)
    missing = [key for key in DELTA_TO_PARAM if key not in stored]
    if missing:
        raise JitWorkerError(
            f"fork {fork_id} slot is missing {', '.join(sorted(missing))}; "
            "expected alpha / norm_weight / down / up"
        )
    return {DELTA_TO_PARAM[key]: stored[key] for key in DELTA_TO_PARAM}


def run_fork_l2(row: Mapping[str, Any], pool: L2ForkPool) -> dict[str, Any]:
    """Book an L2 child as a learning fork; the parent keeps its host slot.

    ``l1_promoted`` is the caller's statement that the parent already went back
    to the 2080 Ti.  Recording it true does not move anything here, which is the
    whole point: the child is grown out of the inference cache entirely.

    The vessel repeats its cold list, so this command arrives with the same eight
    hosts every turn.  While the child it booked has earned nothing it is renewed
    rather than duplicated (``reuse_unstarted``): a twin of an unstarted fork has
    no weights to lose, but it does hold a pool slot, and 37 records out of 11
    hosts is how the 07:20 chapter cycle came to evict 21 of its own forks.
    """
    origin = str(row.get("origin_key") or "").strip()
    if not origin:
        raise JitWorkerError(
            'fork_l2 needs origin_key, the expert it was cloned from ("L12/E88")'
        )
    before = int(pool.reuses)
    record = pool.fork_from_l2(
        origin,
        prefill_weight=row.get("prefill_weight", 0.0),
        l1_promoted=bool(row.get("l1_promoted", True)),
        track=row.get("track", TRACK_MODALITY_GEN),
        seed_key=row.get("seed_key"),
        nearest_fork_id=row.get("nearest_fork_id"),
        reuse_unstarted=True,
    )
    reused = int(pool.reuses) > before
    if row.get("hidden_pre_path"):
        pool.set_key(
            record.fork_id,
            key_from_tap(load_tap(row.get("hidden_pre_path"), key=row.get("tap_key"))),
        )
    manifest = pool.save()
    return {
        "fork": record.as_dict(),
        "pool": pool.stats(),
        "manifest": str(manifest) if manifest is not None else "",
        "reused": reused,
    }


def run_meta_map(row: Mapping[str, Any], pool: L2ForkPool) -> dict[str, Any]:
    """The weight-free brief for the thinking model, plus any directive it sent.

    A directive can archive, note, mature or fork; it can never open a quality
    gate, and :func:`xmoe_rw.linguistic_rw.apply_meta_directive` is what enforces
    that rather than this wrapper.
    """
    h_pre = load_tap(row.get("hidden_pre_path"))
    top_k = _opt_int(row.get("top_k"), "top_k")
    out = build_meta_map(h_pre, pool, top_k=int(top_k) if top_k is not None else 4)
    directives = row.get("directives")
    if directives is not None:
        if not isinstance(directives, (list, tuple)):
            raise JitWorkerError(
                f"directives must be a list of JSON objects, got {type(directives).__name__}"
            )
        out["directives"] = apply_meta_directives(list(directives), pool)
        saved = pool.save()
        out["manifest"] = str(saved) if saved is not None else ""
    return out


def run_linguistic_step(row: Mapping[str, Any], pool: L2ForkPool) -> dict[str, Any]:
    """Grow one read-back fork against the vessel, and hand back the evidence.

    The fork is the pool's, so the trainer answers to the pool: the gate only
    opens on the judge's measurement, and a refused step leaves the pool exactly
    as it found it.  ``h_post`` is the target -- the point is to reproduce what
    the vessel thinks after thinking, not what a text encoder would say.
    """
    fork_id = str(row.get("fork_id") or "").strip()
    record = pool.get(fork_id) if fork_id else None
    if record is None:
        origin = str(row.get("origin_key") or "").strip()
        if not origin:
            raise JitWorkerError(
                "linguistic_step needs fork_id, or origin_key to fork a new one"
            )
        record = pool.fork_from_l2(
            origin,
            track=TRACK_LINGUISTIC_RW,
            prefill_weight=row.get("prefill_weight", 0.0),
            l1_promoted=bool(row.get("l1_promoted", True)),
            nearest_fork_id=row.get("nearest_fork_id"),
        )
        fork_id = record.fork_id
    elif record.track != TRACK_LINGUISTIC_RW:
        raise JitWorkerError(
            f"fork {fork_id} is on track {record.track!r}; "
            f"linguistic_step only grows {TRACK_LINGUISTIC_RW}"
        )

    h_post_path = row.get("h_post_path") or row.get("hidden_post_path")
    if not h_post_path:
        raise JitWorkerError(
            "linguistic_step needs h_post_path, the vessel hidden state to read back toward"
        )
    hidden = load_tap(row.get("hidden_pre_path"))
    target = load_tap(h_post_path, key=row.get("h_post_key"), name="h_post_path")

    # ``anchor_dim`` is the vessel hidden width this protocol already carries, so
    # a read-back fork built without an explicit ``dim`` matches the taps it is
    # handed; ``train_steps`` keeps the denoise ``steps`` key free of a clash.
    expert = ResidualForkExpert(
        dim=int(row.get("dim") or row.get("anchor_dim") or DEFAULT_ANCHOR_DIM),
        rank=int(row.get("rank") or DEFAULT_RANK),
        fork_id=fork_id,
        origin_key=record.origin_key,
        state=record.state,
    )
    if record.has_weights:
        expert.restore({"params": _params_of(pool.get_weights(fork_id), fork_id=fork_id),
                        "state": record.state})

    trainer = LinguisticForkTrainer(
        expert,
        lr=float(row.get("lr") or DEFAULT_LINGUISTIC_LR),
        pool=pool,
    )
    report = trainer.run(
        [(hidden, target)],
        steps=int(row.get("train_steps") or row.get("steps") or 4),
    )

    # the pool keeps the newest fork either way: an ungated fork is still the one
    # the next turn will carry on growing, and a gated one was written by the
    # trainer itself
    grew = pool.get(fork_id)
    if grew is not None:
        pool.put_weights(fork_id, _delta_of(expert))
        pool.touch(fork_id, steps=int(trainer.steps_kept))
        pool.save()
    return {
        "linguistic": report,
        "fork": (grew.as_dict() if grew is not None else record.as_dict()),
        "pool": pool.stats(),
    }


def run_pool_status(row: Mapping[str, Any], pool: L2ForkPool) -> dict[str, Any]:
    """The ledger as it stands: counts per track, and every fork's own record."""
    wanted = row.get("track")
    tracks = [normalize_track(wanted)] if wanted is not None else list(TRACKS)
    states = row.get("states")
    return {
        "pool": pool.stats(),
        "forks_by_track": {
            track: [rec.as_dict() for rec in pool.list_track(
                track,
                states=None if states is None else list(states),
            )]
            for track in tracks
        },
    }


#: the pool-side handlers, keyed by command
_POOL_COMMANDS = {
    FORK_L2: run_fork_l2,
    META_MAP: run_meta_map,
    LINGUISTIC_STEP: run_linguistic_step,
    POOL_STATUS: run_pool_status,
}


def _mature(
    session: JitSynthesisSession | None,
    *,
    bg_grace_s: float = 0.0,
    keep_open: bool = False,
) -> dict[str, Any]:
    """Start the post-draw learner, then hold or rein it in.

    Called *after* the ``done`` line went out, so the caller already has its
    picture: nothing here may raise, and nothing here emits a reply.  A resident
    worker (``keep_open``) goes straight back to the pipe: the learner keeps
    maturing the fork on its own thread and every ``bg_evolve_status`` is
    answered live.  Blocking here for ``bg_grace_s`` used to park the reader
    thread for the whole window, which is how a real 8002 run stopped answering
    ``bg_evolve_status`` for 20 s right after the first picture.  A worker that
    is about to exit gets its ``bg_grace_s`` window and is then paused at a step
    boundary, which flushes the newest weights and ledger to SSD.
    """
    if session is None:
        return {}
    try:
        status = session.start_background_evolve()
        if not status.get("running"):
            return status
        if keep_open:
            return status
        deadline = time.monotonic() + max(0.0, float(bg_grace_s))
        while time.monotonic() < deadline:
            time.sleep(POLL_S)
            status = session.bg_evolve_status()
            if not status.get("running"):
                break
        return session.yield_background()
    except Exception as exc:  # pragma: no cover - a learner never costs a picture
        return {"state": "error", "reason": f"{type(exc).__name__}: {exc}"}


def _quiet_learner(
    session: JitSynthesisSession | None,
    *,
    bg_grace_s: float = 0.0,
    poll_s: float = POLL_S,
) -> dict[str, Any]:
    """Give a running learner its grace window, then pause it at a boundary.

    Called only when the worker is about to walk away.  The learner may finish
    what it is inside of for ``bg_grace_s`` seconds; after that
    :meth:`yield_background` takes the weights at a step boundary.  Nothing here
    may raise: the shutdown line still has to go out.
    """
    if session is None:
        return {}
    try:
        status = session.bg_evolve_status()
        deadline = time.monotonic() + max(0.0, float(bg_grace_s))
        while status.get("running") and time.monotonic() < deadline:
            time.sleep(max(0.01, float(poll_s)))
            status = session.bg_evolve_status()
        if not status.get("running"):
            return status
        return session.yield_background()
    except Exception as exc:  # pragma: no cover - a learner never costs a shutdown
        return {"state": "error", "reason": f"{type(exc).__name__}: {exc}"}


def _learner_running(session: JitSynthesisSession | None) -> bool:
    """True while this worker's background learner is still moving weights.

    :meth:`JitSynthesisSession.bg_evolve_status` only reads a row the learner
    publishes at step boundaries, so asking it is cheap -- but a learner that has
    not graduated is the worker's own work in progress, and an idle timer that
    trips in the middle of it throws a graduation away between two chunks.
    """
    if session is None:
        return False
    try:
        return bool(session.bg_evolve_status().get("running"))
    except Exception:  # pragma: no cover - a watch probe never breaks a turn
        return False


def _bg_watch_row(status: Mapping[str, Any]) -> dict[str, Any]:
    """The learner's last known position, flattened onto somebody else's event.

    ``idle_timeout`` carries a ``state`` and a ``reason`` of its own, so the
    learner rides along under its own names instead of colliding with them.
    """
    return {
        "bg_evolve_state": str(status.get("state") or "unknown"),
        "bg_evolve_steps": int(status.get("steps") or 0),
        "bg_evolve_gated": bool(status.get("gated")),
    }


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
    bg_grace_s: float = 0.0,
) -> int:
    """Read commands until a terminal one, or until stdin closes.

    Returns ``0`` after ``done`` / ``aborted`` (and after a clean EOF), ``1``
    when the terminal stage itself failed.  The five pool commands never end
    the loop, and ``keep_open: true`` on a closing command keeps the worker --
    and its post-draw learner -- alive for the next turn; ``bg_grace_s`` caps
    that learner before the loop returns, so leaving never loses a chunk.

    ``status`` / ``pool_status`` / ``bg_evolve_status`` are reads, not visits:
    they never restart the idle window, so a monitor that polls forever still
    gets an exit and never keeps the card leased by watching it.  A background
    learner that is still maturing the fork is treated the same way -- it does
    not stop the exit, it delays it: the window reopens when the learner is
    done, so a graduation is never killed between two chunks.
    """
    in_stream = stdin if stdin is not None else sys.stdin
    out = _Emitter(stdout if stdout is not None else sys.stdout)
    try:
        fd = int(in_stream.fileno())
    except (OSError, ValueError, AttributeError):
        fd = -1
    buffer = ""
    session: JitSynthesisSession | None = None
    # the tap this worker last read: a kept-open worker answering a second same
    # family turn is not blind, and a follow up line may omit the tap on purpose
    last_tap: Any = None
    # ... and where it came from, because a progressive re-draw needs the file
    # itself hours later, not the tensor still sitting in this loop's locals
    last_tap_path: str = ""
    stop_watch = threading.Event()
    watcher: threading.Thread | None = None
    exit_code = 0
    ended = False
    last_command = time.monotonic()
    learner_running = False

    def idle_expired() -> bool:
        """True once the caller has stopped doing real work for ``idle_exit_s``.

        A learner still maturing the fork is work this worker is doing for the
        *next* turn: on the real box a ``finalize_and_render keep_open`` returned
        and the monitor's next read landed inside the maturation, which used to
        end the worker at ``idle_timeout`` with the lesson half-written.  While it
        runs the window stays shut; the moment it stops the clock restarts from
        there, so a worker that has nothing left to do still walks away.
        """
        nonlocal last_command, learner_running
        if idle_exit_s <= 0:
            return False
        if _learner_running(session):
            learner_running = True
            return False
        if learner_running:
            learner_running = False
            last_command = time.monotonic()
        return (time.monotonic() - last_command) > float(idle_exit_s)

    def walk_away_idle() -> None:
        """Close the loop on the idle window: learner first, then the turn.

        Emitted from two places -- stdin went quiet, or a monitor kept reading
        without ever asking for work.  Both mean nobody is coming back, so the
        learner gets its grace window and is then paused at a step boundary,
        which flushes its newest chunk: leaving loses maths but never a
        graduation, and never hangs.
        """
        nonlocal ended
        reason = f"idle for more than {idle_exit_s} s"
        bg_watch = _bg_watch_row(
            _quiet_learner(session, bg_grace_s=bg_grace_s, poll_s=poll_s)
        )
        if session is not None and session.stage not in ("rendered", "finished", "aborted"):
            out.emit({"event": "idle_timeout",
                      **session.abort(reason=reason), "reason": reason, **bg_watch})
        else:
            out.emit({"event": "idle_timeout",
                      "state": session.stage if session is not None else "new",
                      "reason": reason, **bg_watch})
        ended = True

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
            if idle_expired():
                walk_away_idle()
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
        try:
            row = json.loads(text)
        except ValueError as exc:
            out.emit({"event": ERROR_EVENT, "error": f"malformed JSON: {exc}"})
            continue
        if not isinstance(row, dict):
            out.emit({"event": ERROR_EVENT, "error": f"a request must be a JSON object, got {type(row).__name__}"})
            continue
        cmd = str(row.get("cmd") or ONESHOT).strip().lower()
        if cmd not in READ_ONLY_COMMANDS:
            # only real work restarts the idle clock
            last_command = time.monotonic()
        try:
            if cmd == PRE_EVOLVE:
                if session is not None:
                    # the learner is growing the previous turn's weights: it hands
                    # them back at a step boundary before this turn opens the bank
                    session.yield_background()
                session = build_session(row, unet_loader=unet_loader, vae_loader=vae_loader,
                                        teacher_factory=teacher_factory,
                                        progress_sink=out.emit)
                last_tap = load_tap(row.get("hidden_pre_path"))
                last_tap_path = str(row.get("hidden_pre_path") or "") or last_tap_path
                rep = session.start_pre_evolve(
                    last_tap,
                    _prompt_of(row),
                    row.get("cold_experts") or None,
                    row.get("bootstrap_prompts"),
                    threaded=bool(row.get("threaded", True)),
                    warm_experts=row.get("warm_experts") or row.get("fired_experts"),
                )
                out.emit({
                    "event": ACCEPTED_EVENT,
                    "mode": rep["mode"],
                    "state": rep["state"],
                    "clip_skipped": rep["clip_skipped"],
                    "sequence": rep["sequence"],
                    "decision": rep["decision"],
                })
                # the first chapter of a progressive walk is booked here, while the
                # tap the vessel wrote still exists: a re-draw hours later reads that
                # file back, and off the mode nothing is copied at all
                _remember_scene(session, row, tap_path=last_tap_path)
                if session.pre_running():
                    start_watcher()
                else:
                    out.emit({"event": READY_EVENT, **rep})
            elif cmd == FINALIZE_AND_RENDER:
                if session is not None and session.stage not in (STAGE_PRE_RUNNING, STAGE_PRE_DONE):
                    # ``keep_open`` retires a turn, not the worker: a settled
                    # session pre-evolved and rendered once already, so this line
                    # is a fresh turn.  Pause its learner at a step boundary -- the
                    # newest chunk is on SSD -- and open the next one from there.
                    session.yield_background()
                    session = None
                if session is None:
                    h_pre = load_tap(row.get("hidden_pre_path")) if row.get(
                        "hidden_pre_path"
                    ) else last_tap
                    if h_pre is None:
                        raise JitWorkerError(
                            "hidden_pre_path is required: this worker has no earlier "
                            "prefill tap to carry over into a new turn"
                        )
                    last_tap = h_pre
                    if row.get("hidden_pre_path"):
                        last_tap_path = str(row.get("hidden_pre_path"))
                    session = build_session(row, unet_loader=unet_loader, vae_loader=vae_loader,
                                            teacher_factory=teacher_factory,
                                            progress_sink=out.emit)
                    session.start_pre_evolve(
                        h_pre, _prompt_of(row), row.get("cold_experts") or None,
                        row.get("bootstrap_prompts"), threaded=False,
                        warm_experts=row.get("warm_experts") or row.get("fired_experts"),
                    )
                    # a vessel that skipped ``pre_evolve`` still gets its chapter
                    # booked: the tap it handed this line is the one to re-draw from
                    _remember_scene(session, row, tap_path=last_tap_path)
                stop_watch.set()
                if session is not None:
                    session.yield_background()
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
                # the caller has its picture: the learner may run on now, but it
                # must be off the card and on SSD before this worker is gone
                keep = bool(row.get("keep_open", False))
                _mature(session, bg_grace_s=bg_grace_s, keep_open=keep)
                ended = not keep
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
                ended = not bool(row.get("keep_open", False))
            elif cmd == STATUS:
                out.emit({"event": STATUS_EVENT, **(session.report() if session else {"state": "new"})})
            elif cmd == ONESHOT:
                one = build_session(row, unet_loader=unet_loader, vae_loader=vae_loader,
                                    teacher_factory=teacher_factory)
                rep = run_request(row, session=one, unet_loader=unet_loader,
                                  vae_loader=vae_loader, teacher_factory=teacher_factory)
                _remember_scene(
                    one, row,
                    tap_path=str(row.get("hidden_pre_path") or "") or last_tap_path,
                )
                out.emit(_finish_row(rep, cmd))
                exit_code = 0 if rep.get("png") and rep["png"].get("ok") else 1
                keep = bool(row.get("keep_open", False))
                _mature(one, bg_grace_s=bg_grace_s, keep_open=keep)
                ended = not keep
            elif cmd in _POOL_COMMANDS:
                if cmd != POOL_STATUS and session is not None:
                    # the ledger is about to be rewritten; two writers into the same
                    # manifest is how a graduation gets lost
                    session.yield_background()
                pool = open_pool(row, name=cmd)
                out.emit({"event": cmd + OK_SUFFIX, "cmd": cmd, "ok": True,
                          **_POOL_COMMANDS[cmd](row, pool)})
            elif cmd == BG_EVOLVE_STATUS:
                out.emit({
                    "event": cmd + OK_SUFFIX,
                    "cmd": cmd,
                    "ok": True,
                    **(session.bg_evolve_status() if session is not None
                       else {"state": "new", "running": False,
                             "reason": "no session in this worker"}),
                })
            elif cmd == RERENDER_CHAPTERS:
                if session is None:
                    raise JitWorkerError(
                        "rerender_chapters needs a session: this worker has not "
                        "tapped a chapter yet, so it has nothing to draw again"
                    )
                session.yield_background()
                scenes = session.progressive_scenes()
                wanted = row.get("tags")
                if wanted:
                    keep = (
                        {str(tag) for tag in wanted}
                        if isinstance(wanted, (list, tuple, set))
                        else {str(wanted)}
                    )
                    scenes = [
                        scene
                        for scene in scenes
                        if str(scene.get("tag") or "") in keep
                    ]
                outs = _out_png_map(row.get("renders"))
                images: list[dict[str, Any]] = []
                # A re-draw walks onto the card right after a chapter shipped one,
                # and the allocator still holds that chapter's blocks.  Four
                # chapters x one revision each is exactly where the 19:41 box ran
                # out ("Tried to allocate 14.00 MiB ... 132.12 MiB is free"), so the
                # cache is handed back once before the loop rather than paying for a
                # failed frame per chapter.  ``release_card`` is already safe on a
                # machine with no card at all, which is where this is tested.
                release_card()
                for scene in scenes:
                    tag = str(scene.get("tag") or "")
                    try:
                        tap = load_tap(
                            scene.get("hidden_pre_path"),
                            name="scene %r tap" % tag,
                        )
                    except JitWorkerError as exc:
                        # one chapter's tap can be gone while the rest are fine: the
                        # revision history ships the frames it can and names the one it
                        # could not, instead of failing the whole re-draw
                        images.append({"tag": tag, "ok": False, "error": str(exc)})
                        continue
                    images.append(
                        _picture_row(
                            session.rerender(
                                tap,
                                str(scene.get("prompt") or ""),
                                width=_opt_int(scene.get("width"), "width"),
                                height=_opt_int(scene.get("height"), "height"),
                                steps=_opt_int(scene.get("steps"), "steps"),
                                cfg_scale=_opt_float(
                                    scene.get("cfg_scale"), "cfg_scale"
                                ),
                                seed=_opt_int(scene.get("seed"), "seed"),
                                out_png=outs.get(tag),
                                tag=tag,
                            ),
                            tag,
                        )
                    )
                out.emit({
                    "event": cmd + OK_SUFFIX,
                    "cmd": cmd,
                    "ok": bool(images) and all(
                        bool(item.get("ok")) for item in images
                    ),
                    "revision": str(row.get("revision") or ""),
                    "images": images,
                    "progressive": session.progressive_status(),
                })
            elif cmd == POST_CHAPTER_EVOLVE:
                if session is None:
                    raise JitWorkerError(
                        "post_chapter_evolve needs a session: this worker has "
                        "nothing learned to keep teaching"
                    )
                session.yield_background()
                walk = session.post_chapter_evolve(
                    budget_s=_opt_float(row.get("budget_s"), "budget_s"),
                    max_steps=_opt_int(row.get("max_steps"), "max_steps"),
                    target_score=_opt_float(row.get("target_score"), "target_score"),
                    rel_mse_ceiling=_opt_float(
                        row.get("rel_mse_ceiling"), "rel_mse_ceiling"
                    ),
                )
                out.emit({
                    "event": cmd + OK_SUFFIX,
                    "cmd": cmd,
                    "ok": True,
                    "post_chapter": dict(walk),
                    "progressive": session.progressive_status(),
                })
            else:
                out.emit({"event": ERROR_EVENT, "cmd": cmd,
                          "error": "unknown command; valid: " + ", ".join(KNOWN_COMMANDS)})
        except (JitSynthesisError, JitWorkerError, L2ForkPoolError,
                LinguisticRwError) as exc:
            out.emit({"event": ERROR_EVENT, "cmd": cmd,
                      "error": f"{cmd}: {type(exc).__name__}: {exc}"})
            if cmd in CLOSING_COMMANDS:
                out.emit({"event": DONE_EVENT, "cmd": cmd, "ok": False})
                exit_code = 1
                ended = True
        except Exception as exc:  # never die quietly on a worker pipe
            out.emit({"event": ERROR_EVENT, "cmd": cmd,
                      "error": f"{cmd}: {type(exc).__name__}: {exc}"})
            if cmd in CLOSING_COMMANDS:
                out.emit({"event": DONE_EVENT, "cmd": cmd, "ok": False})
                exit_code = 1
                ended = True
        if not ended and cmd in READ_ONLY_COMMANDS and idle_expired():
            # a read is not a visit: the window runs from the last piece of real
            # work, so a monitor that polls forever still gets an exit instead of
            # buying the worker an endless extension of its lease
            walk_away_idle()
    stop_watch.set()
    if watcher is not None:
        watcher.join(timeout=2.0)
    # a learner still running when the pipe closes is paused, not dropped: the
    # pause flushes its newest chunk, so the next turn resumes where it stopped
    if session is not None:
        session.yield_background()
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
    parser.add_argument("--bg-grace-s", type=float, default=0.0,
                        help="after a draw, let the background learner mature the fork "
                             "for this long before pausing it (0 = one chunk, then pause)")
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
    return serve_ndjson(
        idle_exit_s=float(args.idle_exit_s),
        bg_grace_s=float(args.bg_grace_s),
    )


if __name__ == "__main__":
    raise SystemExit(main())
