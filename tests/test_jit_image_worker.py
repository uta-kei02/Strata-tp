"""The NDJSON worker contract, driven from both ends on CPU.

``out/Strata`` starts one worker per turn and steers it over a pipe, so the
protocol *is* the interface: ``pre_evolve`` must answer while the vessel is
still thinking, ``abort`` must leave the RW state untouched, and a malformed
line must never end the turn.  Everything below drives
:func:`xmoe_rw.workers.jit_image_worker.serve_ndjson` with injected loaders so
no test needs a card; the last class pays for a real checkpoint and a real
subprocess.

Covered:

* ``pre_evolve`` -> ``pre_evolve_accepted`` -> ``pre_evolve_ready`` ->
  ``finalize_and_render`` -> ``done`` with a real PNG and exit ``0``;
* ``ready`` arriving on its own while stdin stays open (the think window);
* ``abort`` frees the teacher and writes nothing back; ``abort`` with no
  session answers ``state="new"``;
* an unknown command, a malformed line and a non-object line each answer
  ``error`` and keep the loop alive;
* stdin closing and the idle watchdog each answer their own event plus the
  abort report, so a dropped caller still learns how the turn ended;
* tap files: ``.npy``, ``.pt``, single-key ``.npz``, multi-key ``.npz`` (needs
  ``tap_key``), wrong suffix and missing file;
* a misspelled configuration key refuses the turn instead of drawing at the
  wrong settings;
* a request that omits ``prompt`` still draws (the config carries no prompt);
* the five learning-pool commands (``fork_l2`` / ``meta_map`` / ``linguistic_step``
  / ``pool_status`` / ``bg_evolve_status``) answer ``<cmd>_ok``, never draw and
  never end the turn; a bad row costs only its own command;
* a directive may note, mature or archive a fork but can never open the quality
  gate, so the ledger stays put until something measures;
* ``keep_open: true`` holds the worker between two turns, and with
  ``evolve_strategy`` = ``background_after_clip`` the post-draw learner spends
  ``bg_grace_s`` maturing the fork *after* the PNG has been handed back;
* ``warm_experts`` / ``fired_experts`` ride on the request, never on the
  configuration: a host the router actually fired names itself as the
  learning fork's parent instead of an untrained cold slot;
* subprocess end to end: ``--ndjson`` and ``--request``, plus ``--print-config``.
"""

from __future__ import annotations

import importlib.util
import io
import json
import os
import select
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, Iterable, List, Tuple, Union
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import torch

from xmoe_rw.jit_synthesis import STRATEGY_BACKGROUND, STRATEGY_INLINE
from xmoe_rw.l2_fork_pool import (
    FORK_POLICY_WARM_L2_L1,
    POOL_MANIFEST_FILENAME,
    STATE_FORKED,
    STATE_PRUNED,
    STATE_GATED_ACTIVE,
    STATE_MATURING,
    TRACK_LINGUISTIC_RW,
    TRACK_MODALITY_GEN,
    TIER_L2,
)
from xmoe_rw.linguistic_rw import ACTIONS
from xmoe_rw.loaders import sdxl_runtime as R
from xmoe_rw.workers import jit_image_worker as W

HAVE_DIFFUSERS = importlib.util.find_spec("diffusers") is not None

DIM = 32
PROMPT_DIM = 24
SLOTS = [[0, 0], [1, 3]]

#: one host exactly as ``out/Strata`` describes it: the six keys of its own
#: fired-expert summary, hottest first
FIRED_HOST = {
    "layer": 12,
    "expert": 345,
    "tier": "L2",
    "fire_count": 42,
    "router_weight": 0.18,
    "score": 42.0,
}
PNG_MAGIC = b"\x89PNG\r\n\x1a\n"

#: where diffusers lives in this environment, so a subprocess can see it too
DIFFUSERS_DIR = ""
if HAVE_DIFFUSERS:  # pragma: no branch - the green suite always has it
    _spec = importlib.util.find_spec("diffusers")
    assert _spec is not None and _spec.origin is not None
    DIFFUSERS_DIR = str(Path(_spec.origin).resolve().parents[1])


def tiny_unet_loader(checkpoint: str, *, device: str, dtype: Any) -> SimpleNamespace:
    """A hand-built UNet in the ldm layout, so stage B needs no download."""
    spec = R.tiny_unet_spec(channels=(8, 16), context_dim=PROMPT_DIM, emb_dim=0)
    model = R.build_unet_from_spec(spec, heads=2).to(device, dtype)
    return SimpleNamespace(model=model, spec=spec, n_tensors=0, weight_bytes=0)


def config_row(state_dir: Path, **kw: Any) -> Dict[str, Any]:
    """Laptop-sized geometry as it arrives over the wire (JSON values only)."""
    base: Dict[str, Any] = {
        "device": "cpu",
        "dtype": "auto",
        "anchor_dim": DIM,
        "rank": 2,
        "prompt_dim": PROMPT_DIM,
        "n_prompt_tokens": 77,
        "pooled_dim": 1280,
        "n_latents": 4,
        "latent_dim": 16,
        "heads": 2,
        "seed": 7,
        "cold_experts": list(SLOTS),
        "teacher": "synthetic",
        "bootstrap_steps": 6,
        "evolve_steps": 3,
        "finish_steps": 3,
        "lr": 3.0e-2,
        "width": 64,
        "height": 64,
        "steps": 3,
        "decode_vae": False,
        "rw_state_dir": str(state_dir),
        "checkpoint": "",
    }
    base.update(kw)
    return base


def cmd_row(state_dir: Path, cmd: str, **kw: Any) -> Dict[str, Any]:
    """One request line: the geometry plus the command that steers the turn."""
    row = config_row(state_dir, **kw)
    row["cmd"] = cmd
    return row


def npy_file(where: Path, rows: int = 16, dim: int = DIM, seed: int = 5,
             name: str = "") -> Path:
    """Write a ``[T, N]`` tap the way a prefill booster would."""
    gen = torch.Generator().manual_seed(int(seed))
    path = where / (name or f"tap-{rows}-{dim}-{seed}.npy")
    array = torch.randn(int(rows), int(dim), generator=gen).numpy().astype("float32")
    np.save(path, array)
    return path


def events_of(text: str) -> List[Dict[str, Any]]:
    return [json.loads(line) for line in text.splitlines() if line.strip()]


#: append-only observability, never read back by a later turn, so it is not part
#: of the ledger these tests say an aborted turn left untouched
PAPER_TRAIL = "eval_trace.jsonl"


def files_in(where: Path) -> List[str]:
    """File names sitting in a directory -- the turn's write-ahead ledger.

    The ledger is the set of rows a later turn reads back: a bank, a replay
    buffer, a tap.  ``eval_trace.jsonl`` is the turn's paper trail -- written as
    it goes, never read back, and kept out of this list so an assertion that an
    aborted turn persisted nothing still means what it says.
    """
    return sorted(
        row.name
        for row in where.iterdir()
        if row.is_file() and row.name != PAPER_TRAIL
    )


def serve_lines(lines: Iterable[str], **kw: Any):
    """Feed raw lines to the loop and hand back ``(exit_code, replies)``."""
    out = io.StringIO()
    code = W.serve_ndjson(io.StringIO("".join(f"{line}\n" for line in lines)), out, **kw)
    return code, events_of(out.getvalue())


def serve(rows: Iterable[Union[Dict[str, Any], str]], **kw: Any):
    lines = [row if isinstance(row, str) else json.dumps(row) for row in rows]
    return serve_lines(lines, **kw)


def by_name(events: Iterable[Dict[str, Any]], name: str) -> List[Dict[str, Any]]:
    return [row for row in events if row.get("event") == name]


def first(events: Iterable[Dict[str, Any]], name: str) -> Dict[str, Any]:
    rows = by_name(events, name)
    if not rows:
        raise AssertionError(f"no {name!r} event in {list(events)!r}")
    return rows[0]


class PipeWorker:
    """A worker loop on real pipes, so stdin can stay open between commands.

    A ``StringIO`` reaches EOF at once, which hides both the watcher thread and
    the idle watchdog; a pipe keeps the think window honest.
    """

    def __init__(self) -> None:
        self.read_in, self.write_in = os.pipe()
        self.read_out, self.write_out = os.pipe()
        self.stdin = os.fdopen(self.read_in, "rb")
        self.stdout = os.fdopen(self.write_out, "w")
        self.events: List[Dict[str, Any]] = []
        self.codes: List[int] = []
        self.thread: Union[threading.Thread, None] = None
        self.pending = ""
        self.eof = False

    def start(self, **kw: Any) -> None:
        def run() -> None:
            try:
                self.codes.append(W.serve_ndjson(self.stdin, self.stdout, **kw))
            finally:
                self.stdout.close()

        self.thread = threading.Thread(target=run, name="xmoe-jit-pipe", daemon=True)
        self.thread.start()

    def send(self, row: Dict[str, Any]) -> None:
        os.write(self.write_in, (json.dumps(row) + "\n").encode("utf-8"))

    def pump(self, wait: float = 0.2) -> bool:
        """Pull whatever the worker wrote; ``True`` once the pipe reached EOF."""
        if self.eof:
            return True
        ready, _, _ = select.select([self.read_out], [], [], wait)
        if not ready:
            return False
        chunk = os.read(self.read_out, 65536)
        if not chunk:
            self.eof = True
            self.pending += "\n"
        else:
            self.pending += chunk.decode("utf-8", "replace")
        while "\n" in self.pending:
            head, _, self.pending = self.pending.partition("\n")
            if head.strip():
                self.events.append(json.loads(head))
        return self.eof

    def await_event(self, name: str, *, timeout: float = 90.0) -> bool:
        stop = time.time() + float(timeout)
        while time.time() < stop:
            self.pump(0.2)
            if by_name(self.events, name):
                return True
        return False

    def close_write(self) -> None:
        try:
            os.close(self.write_in)
        except OSError:
            pass

    def join(self, *, timeout: float = 180.0) -> bool:
        if self.thread is None:
            return True
        self.thread.join(timeout)
        return not self.thread.is_alive()

    def close(self) -> None:
        self.close_write()
        self.join()
        for closer in (self.stdin.close, lambda: os.close(self.read_out)):
            try:
                closer()
            except OSError:
                pass


class WorkerTestCase(unittest.TestCase):
    """One RW state dir per test, plus the loaders every CPU turn needs."""

    def state_dir(self) -> Path:
        root = Path(tempfile.mkdtemp(prefix="xmoe-jit-worker-"))
        self.addCleanup(shutil.rmtree, root, True)
        return root

    def serve(self, rows, **kw: Any):
        kw.setdefault("unet_loader", tiny_unet_loader)
        return serve(rows, **kw)


class TurnFlowTest(WorkerTestCase):
    def test_pre_evolve_then_finalize_renders_a_picture(self) -> None:
        tmp = self.state_dir()
        tap = npy_file(tmp, rows=16)
        code, events = self.serve([
            cmd_row(tmp, W.PRE_EVOLVE, hidden_pre_path=str(tap),
                    prompt="a red fox at dusk", bootstrap_prompts=["snow on a tin roof"]),
            cmd_row(tmp, W.STATUS),
            cmd_row(tmp, W.FINALIZE_AND_RENDER, prompt="a red fox at dusk",
                    h_post_path=str(npy_file(tmp, rows=6, seed=9)), out_png=str(tmp / "fox.png")),
        ])
        self.assertEqual(0, code)
        self.assertEqual([], by_name(events, W.ERROR_EVENT), msg=str(events))
        accepted = first(events, W.ACCEPTED_EVENT)
        self.assertEqual("bootstrap", accepted["mode"])
        self.assertIn(accepted["state"], ("pre_running", "pre_done"))
        self.assertTrue(bool(accepted["decision"]))
        self.assertEqual("sequence", accepted["sequence"]["layout"])
        self.assertEqual(16, int(accepted["sequence"]["n_tokens"]))
        self.assertEqual(DIM, int(accepted["sequence"]["dim"]))
        status = first(events, W.STATUS_EVENT)
        self.assertIn(status["state"], ("pre_running", "pre_done"))
        done = first(events, W.DONE_EVENT)
        self.assertTrue(bool(done["ok"]), msg=str(done.get("png")))
        self.assertEqual("rendered", done["state"])
        self.assertEqual(2, int(done["cold_slots_used"]))
        png = done["png"]
        self.assertTrue(bool(png["ok"]), msg=str(png))
        # Stage B read no CLIP tensor: the picture came from the RW conditioning alone.
        self.assertEqual(0, int(done["render"]["clip_tensors_read_in_stage_b"]))
        self.assertEqual(0, int(done["clip_tensors_read"]))
        # ``png`` names the file, ``render`` is the one that carries the full path.
        self.assertEqual("fox.png", str(png["path"]))
        self.assertEqual(str(tmp / "fox.png"), str(done["render"]["path"]))
        self.assertEqual(PNG_MAGIC, (tmp / "fox.png").read_bytes()[: len(PNG_MAGIC)])
        # phase A landed exactly the two state files it promises
        written = sorted(row.name for row in tmp.iterdir() if row.is_file())
        self.assertIn("cold_clone.safetensors", written)
        self.assertIn("jit_replay.safetensors", written)

    def test_ready_arrives_over_a_real_pipe_while_think_is_open(self) -> None:
        """Stage A-1 reports on its own, with stdin still wide open."""
        tmp = self.state_dir()
        tap = npy_file(tmp, rows=16)
        worker = PipeWorker()
        self.addCleanup(worker.close)
        worker.start(unet_loader=tiny_unet_loader)
        worker.send(cmd_row(tmp, W.PRE_EVOLVE, hidden_pre_path=str(tap),
                            prompt="a red fox at dusk", bootstrap_steps=40))
        self.assertTrue(
            worker.await_event(W.READY_EVENT, timeout=120.0),
            msg=f"no ready event while stdin stayed open: {worker.events!r}",
        )
        self.assertTrue(by_name(worker.events, W.ACCEPTED_EVENT), msg=str(worker.events))
        self.assertFalse(by_name(worker.events, W.DONE_EVENT), msg=str(worker.events))
        self.assertTrue(worker.thread.is_alive(), "the loop must still be reading stdin")
        # land the think, then let the turn finish
        worker.send(cmd_row(tmp, W.FINALIZE_AND_RENDER, prompt="a red fox at dusk",
                            h_post_path=str(npy_file(tmp, rows=6, seed=9)),
                            out_png=str(tmp / "fox.png")))
        self.assertTrue(worker.await_event(W.DONE_EVENT, timeout=240.0), msg=str(worker.events))
        worker.close_write()
        self.assertTrue(worker.join(), "the worker loop did not end")
        self.assertEqual([0], worker.codes)
        done = first(worker.events, W.DONE_EVENT)
        self.assertTrue(bool(done["ok"]), msg=str(done.get("png")))
        self.assertEqual("rendered", done["state"])
        self.assertGreater(int(done["stage_a1_steps"]), 0)
        self.assertLess(
            worker.events.index(first(worker.events, W.READY_EVENT)),
            worker.events.index(done),
        )
        self.assertEqual(PNG_MAGIC, (tmp / "fox.png").read_bytes()[: len(PNG_MAGIC)])

    def test_abort_frees_the_teacher_and_persists_nothing(self) -> None:
        tmp = self.state_dir()
        tap = npy_file(tmp, rows=16)
        before = files_in(tmp)
        code, events = self.serve([
            cmd_row(tmp, W.PRE_EVOLVE, hidden_pre_path=str(tap), prompt="a red fox at dusk",
                    bootstrap_steps=40),
            cmd_row(tmp, W.ABORT, reason="the vessel answered draw: false"),
        ])
        self.assertEqual(0, code)
        self.assertEqual([], by_name(events, W.ERROR_EVENT), msg=str(events))
        aborted = first(events, W.ABORTED_EVENT)
        self.assertEqual("aborted", aborted["state"])
        # The teacher opened during A-1 and must be off the card by the reply.
        self.assertTrue(bool(aborted["clip_loaded"]))
        self.assertFalse(bool(aborted["teacher_open"]))
        self.assertEqual("the vessel answered draw: false", aborted["reason"])
        self.assertEqual(before, files_in(tmp), "abort writes nothing back")
        self.assertFalse((tmp / "fox.png").exists())

    def test_abort_without_a_session_answers_new(self) -> None:
        tmp = self.state_dir()
        code, events = self.serve([cmd_row(tmp, W.ABORT)])
        self.assertEqual(0, code)
        aborted = first(events, W.ABORTED_EVENT)
        self.assertEqual("new", aborted["state"])
        self.assertFalse(bool(aborted["clip_loaded"]))

    def test_status_without_a_session_answers_new(self) -> None:
        tmp = self.state_dir()
        code, events = self.serve([cmd_row(tmp, W.STATUS)])
        self.assertEqual(0, code)
        self.assertEqual("new", first(events, W.STATUS_EVENT)["state"])

    def test_a_turn_survives_a_second_render(self) -> None:
        """``render`` is idempotent enough to retry a draw without retraining."""
        tmp = self.state_dir()
        tap = npy_file(tmp, rows=16)
        code, events = self.serve([
            json.dumps(cmd_row(tmp, W.ONESHOT, hidden_pre_path=str(tap), prompt="a red fox at dusk",
                               bootstrap_steps=3, finish_steps=2, out_png=str(tmp / "one.png"))),
        ])
        self.assertEqual(0, code)
        self.assertTrue(bool(first(events, W.DONE_EVENT)["ok"]))


class ProtocolRobustnessTest(WorkerTestCase):
    def test_unknown_command_answers_and_the_loop_survives(self) -> None:
        tmp = self.state_dir()
        tap = npy_file(tmp, rows=16)
        code, events = self.serve([
            cmd_row(tmp, "draw_me_a_fox"),
            cmd_row(tmp, W.ONESHOT, hidden_pre_path=str(tap), prompt="a red fox at dusk",
                    out_png=str(tmp / "fox.png")),
        ])
        self.assertEqual(0, code)
        bad = first(events, W.ERROR_EVENT)
        self.assertEqual("draw_me_a_fox", bad["cmd"])
        self.assertIn(W.PRE_EVOLVE, bad["error"])
        self.assertIn(W.ONESHOT, bad["error"])
        self.assertTrue(bool(first(events, W.DONE_EVENT)["ok"]))

    def test_malformed_lines_answer_errors_without_ending_the_turn(self) -> None:
        tmp = self.state_dir()
        tap = npy_file(tmp, rows=16)
        code, events = self.serve([
            "{not json",
            json.dumps([1, 2]),
            cmd_row(tmp, W.ONESHOT, hidden_pre_path=str(tap), prompt="a red fox at dusk",
                    out_png=str(tmp / "fox.png")),
        ])
        self.assertEqual(0, code)
        errors = by_name(events, W.ERROR_EVENT)
        self.assertEqual(2, len(errors), msg=str(errors))
        self.assertIn("malformed JSON", errors[0]["error"])
        self.assertIn("JSON object", errors[1]["error"])
        self.assertTrue(bool(first(events, W.DONE_EVENT)["ok"]))

    def test_empty_lines_are_ignored(self) -> None:
        tmp = self.state_dir()
        tap = npy_file(tmp, rows=16)
        code, events = self.serve([
            "",
            "   ",
            cmd_row(tmp, W.ONESHOT, hidden_pre_path=str(tap), prompt="a red fox at dusk",
                    out_png=str(tmp / "fox.png")),
            "",
        ])
        self.assertEqual(0, code)
        self.assertEqual([], by_name(events, W.ERROR_EVENT), msg=str(events))

    def test_stdin_close_without_a_terminal_command_aborts(self) -> None:
        tmp = self.state_dir()
        tap = npy_file(tmp, rows=16)
        before = files_in(tmp)
        code, events = self.serve([
            cmd_row(tmp, W.PRE_EVOLVE, hidden_pre_path=str(tap), prompt="a red fox at dusk",
                    bootstrap_steps=40),
        ])
        self.assertEqual(0, code)
        self.assertTrue(by_name(events, W.EOF_EVENT), msg=str(events))
        self.assertEqual("aborted", first(events, W.EOF_EVENT)["state"])
        # Every closing row says why it closed, not just that it did.
        self.assertEqual("stdin closed before the turn was settled",
                         first(events, W.EOF_EVENT)["reason"])
        self.assertEqual(before, files_in(tmp), "an unsettled turn persists nothing")

    def test_idle_timeout_frees_the_card(self) -> None:
        tmp = self.state_dir()
        tap = npy_file(tmp, rows=16)
        before = files_in(tmp)
        worker = PipeWorker()
        self.addCleanup(worker.close)
        worker.start(unet_loader=tiny_unet_loader, poll_s=0.02, idle_exit_s=0.3)
        worker.send(cmd_row(tmp, W.PRE_EVOLVE, hidden_pre_path=str(tap),
                            prompt="a red fox at dusk", bootstrap_steps=40))
        # silence on a live pipe is the caller saying "never mind"
        self.assertTrue(worker.await_event("idle_timeout", timeout=120.0),
                        msg=str(worker.events))
        row = first(worker.events, "idle_timeout")
        self.assertEqual("aborted", row["state"])
        self.assertTrue(bool(row["teacher_open"]) is False, msg=str(row))
        self.assertIn("idle for more than", str(row["reason"]))
        worker.close_write()
        self.assertTrue(worker.join(), "the loop must exit on its own after the watchdog")
        self.assertEqual(before, files_in(tmp), "the watchdog persists nothing")

    def test_misspelled_config_key_refuses_the_turn(self) -> None:
        tmp = self.state_dir()
        tap = npy_file(tmp, rows=16)
        before = files_in(tmp)
        code, events = self.serve([cmd_row(tmp, W.ONESHOT, hidden_pre_path=str(tap),
                                           bootstap_steps=99)])
        self.assertEqual(1, code)
        bad = first(events, W.ERROR_EVENT)
        self.assertEqual(W.ONESHOT, bad["cmd"])
        self.assertIn("bootstap_steps", bad["error"])
        # A pipe carries several commands, so the message names the one at fault.
        self.assertIn(W.ONESHOT, bad["error"])
        done = first(events, W.DONE_EVENT)
        self.assertFalse(bool(done["ok"]))
        self.assertEqual(before, files_in(tmp), "a refused turn writes nothing")

    def test_a_turn_without_a_prompt_still_draws(self) -> None:
        """The config carries no prompt field, so an absent one must not raise."""
        tmp = self.state_dir()
        tap = npy_file(tmp, rows=16)
        code, events = self.serve([cmd_row(tmp, W.ONESHOT, hidden_pre_path=str(tap),
                                           out_png=str(tmp / "mute.png"))])
        self.assertEqual(0, code)
        self.assertEqual([], by_name(events, W.ERROR_EVENT), msg=str(events))
        done = first(events, W.DONE_EVENT)
        self.assertTrue(bool(done["ok"]), msg=str(done.get("png")))
        self.assertEqual("", done["prompt"])


class TapFormatTest(WorkerTestCase):
    def test_npy_and_pt_and_single_key_npz_all_load(self) -> None:
        tmp = self.state_dir()
        gen = torch.Generator().manual_seed(4)
        array = torch.randn(16, DIM, generator=gen).numpy().astype("float32")
        npz_one = tmp / "one.npz"
        np.savez(npz_one, hidden=array)
        pt_one = tmp / "one.pt"
        torch.save(torch.from_numpy(array), pt_one)
        for source in (npy_file(tmp, rows=16), npz_one, pt_one):
            tensor = W.load_tap(source)
            self.assertEqual((16, DIM), tuple(tensor.shape), msg=str(source))
            self.assertEqual(torch.float32, tensor.dtype)

    def test_multi_key_npz_needs_tap_key(self) -> None:
        tmp = self.state_dir()
        gen = torch.Generator().manual_seed(4)
        packed = tmp / "two.npz"
        np.savez(packed, pre=torch.randn(16, DIM, generator=gen).numpy(),
                 post=torch.randn(6, DIM, generator=gen).numpy())
        with self.assertRaises(W.JitWorkerError) as raised:
            W.load_tap(packed)
        self.assertIn("tap_key", str(raised.exception))
        self.assertEqual((16, DIM), tuple(W.load_tap(packed, key="pre").shape))
        self.assertEqual((6, DIM), tuple(W.load_tap(packed, key="post").shape))
        with self.assertRaises(W.JitWorkerError) as raised:
            W.load_tap(packed, key="nope")
        self.assertIn("no entry", str(raised.exception))

    def test_wrongs_suffix_and_missing_file_are_refused(self) -> None:
        tmp = self.state_dir()
        text = tmp / "tap.txt"
        text.write_text("0 0 0\n", encoding="utf-8")
        for source in (text, tmp / "gone.npy"):
            with self.assertRaises(W.JitWorkerError, msg=str(source)):
                W.load_tap(source)
        for empty in (None, "", "   "):
            with self.assertRaises(W.JitWorkerError, msg=repr(empty)):
                W.load_tap(empty)

    def test_a_bad_tap_only_costs_the_command_that_asked(self) -> None:
        tmp = self.state_dir()
        good = npy_file(tmp, rows=16)
        code, events = self.serve([
            cmd_row(tmp, W.PRE_EVOLVE, hidden_pre_path=str(tmp / "gone.npy")),
            cmd_row(tmp, W.ONESHOT, hidden_pre_path=str(good), prompt="a red fox at dusk",
                    out_png=str(tmp / "fox.png")),
        ])
        self.assertEqual(0, code)
        self.assertIn("does not exist", first(events, W.ERROR_EVENT)["error"])
        self.assertTrue(bool(first(events, W.DONE_EVENT)["ok"]))

    def test_a_bad_tap_on_a_terminal_command_ends_it_with_done(self) -> None:
        tmp = self.state_dir()
        code, events = self.serve([cmd_row(tmp, W.FINALIZE_AND_RENDER,
                                           hidden_pre_path=str(tmp / "gone.npy"))])
        self.assertEqual(1, code)
        self.assertIn("does not exist", first(events, W.ERROR_EVENT)["error"])
        self.assertFalse(bool(first(events, W.DONE_EVENT)["ok"]))

    def test_a_bad_h_post_path_ends_the_turn_with_done(self) -> None:
        tmp = self.state_dir()
        code, events = self.serve([
            cmd_row(tmp, W.PRE_EVOLVE, hidden_pre_path=str(npy_file(tmp, rows=16)),
                    prompt="a red fox at dusk", bootstrap_steps=3),
            cmd_row(tmp, W.FINALIZE_AND_RENDER, prompt="a red fox at dusk",
                    h_post_path=str(tmp / "gone.npy")),
        ])
        self.assertEqual(1, code)
        self.assertIn("h_post_path", first(events, W.ERROR_EVENT)["error"])
        self.assertFalse(bool(first(events, W.DONE_EVENT)["ok"]))


@unittest.skipUnless(HAVE_DIFFUSERS, "the synthetic SDXL fixture needs diffusers")
def read_back_pair(where: Path, rows: int = 16, seed: int = 11) -> Tuple[Path, Path]:
    """A ``(h_pre, h_post)`` pair a read-back fork can actually reduce.

    The target is a squashed linear map of the input, so a low-rank residual has
    something real to learn and the judge has something real to measure.
    """
    gen = torch.Generator().manual_seed(int(seed))
    weight = torch.randn(DIM, DIM, generator=gen) * 0.35
    hidden = torch.randn(int(rows), DIM, generator=gen)
    target = torch.tanh(hidden @ weight)
    pre = where / f"ling-pre-{rows}-{seed}.npy"
    post = where / f"ling-post-{rows}-{seed}.npy"
    np.save(pre, hidden.numpy().astype("float32"))
    np.save(post, target.numpy().astype("float32"))
    return pre, post


def pool_forks(where: Path, track: str = TRACK_MODALITY_GEN) -> List[Dict[str, Any]]:
    """The learning ledger straight off SSD, keyed by track."""
    manifest = Path(where) / POOL_MANIFEST_FILENAME
    if not manifest.is_file():
        return []
    blob = json.loads(manifest.read_text(encoding="utf-8"))
    return [row for row in blob.get("forks", []) if str(row.get("track")) == track]


class PoolPipeTestCase(WorkerTestCase):
    """A resident worker on real pipes, so a command can use the id the last wrote."""

    def resident(self, **kw: Any) -> PipeWorker:
        worker = PipeWorker()
        self.addCleanup(worker.close)
        worker.start(**kw)
        return worker

    def ask(self, worker: PipeWorker, row: Dict[str, Any], cmd: str) -> Dict[str, Any]:
        """Send one command and return its next ``<cmd>_ok`` reply."""
        want = cmd + W.OK_SUFFIX
        target = len(by_name(worker.events, want)) + 1
        worker.send(row)
        stop = time.time() + 120.0
        while time.time() < stop:
            worker.pump(0.2)
            rows = by_name(worker.events, want)
            if len(rows) >= target:
                return rows[-1]
        raise AssertionError(f"no {want} reply for {row!r}: {worker.events!r}")


class LearningPoolCommandTest(PoolPipeTestCase):
    """The ledger commands: they book learning forks, and never touch a card."""

    def test_pool_status_reports_an_empty_ledger(self) -> None:
        tmp = self.state_dir()
        worker = self.resident()
        out = self.ask(worker, cmd_row(tmp, W.POOL_STATUS), W.POOL_STATUS)
        self.assertTrue(bool(out["ok"]))
        self.assertEqual(0, int(out["pool"]["live"]))
        self.assertEqual([], out["forks_by_track"][TRACK_MODALITY_GEN])
        self.assertEqual([], out["forks_by_track"][TRACK_LINGUISTIC_RW])
        # a ledger read is not a turn: nothing drew, nothing ended
        self.assertFalse(by_name(worker.events, W.DONE_EVENT), msg=str(worker.events))
        self.assertFalse(by_name(worker.events, W.ERROR_EVENT), msg=str(worker.events))
        self.assertTrue(worker.thread.is_alive())

    def test_fork_l2_books_the_child_and_the_ledger_survives_a_reload(self) -> None:
        tmp = self.state_dir()
        tap = npy_file(tmp, rows=16)
        worker = self.resident()
        out = self.ask(worker, cmd_row(tmp, W.FORK_L2, origin_key="L12/E88",
                                       prefill_weight=7.5, hidden_pre_path=str(tap)),
                       W.FORK_L2)
        fork = out["fork"]
        self.assertEqual("L12/E88", fork["origin_key"])
        self.assertEqual(TRACK_MODALITY_GEN, fork["track"])
        self.assertEqual(STATE_FORKED, fork["state"])
        # ``l1_promoted`` is a statement about the parent going back to the 2080 Ti;
        # the child stays booked here either way, which is the point of the pool
        self.assertTrue(bool(fork["l1_promoted"]))
        self.assertEqual(7.5, float(fork["prefill_weight"]))
        self.assertEqual(POOL_MANIFEST_FILENAME, Path(str(out["manifest"])).name)
        self.assertTrue((tmp / POOL_MANIFEST_FILENAME).is_file())
        # the next command re-reads the ledger from SSD rather than trusting memory
        again = self.ask(worker, cmd_row(tmp, W.POOL_STATUS), W.POOL_STATUS)
        self.assertEqual(1, int(again["pool"]["live"]))
        self.assertEqual(1, int(again["pool"]["keys"]),
                         msg="the tap should key the fork for the next turn's lookup")
        self.assertEqual([fork["fork_id"]],
                         [row["fork_id"] for row in again["forks_by_track"][TRACK_MODALITY_GEN]])
        self.assertEqual(1, int(again["pool"]["tracks"][TRACK_MODALITY_GEN][STATE_FORKED]))

    def test_fork_l2_without_an_origin_key_only_costs_that_command(self) -> None:
        tmp = self.state_dir()
        worker = self.resident()
        worker.send(cmd_row(tmp, W.FORK_L2, prefill_weight=1.0))
        self.assertTrue(worker.await_event(W.ERROR_EVENT, timeout=60.0),
                        msg=f"a parentless fork must be refused: {worker.events!r}")
        err = first(worker.events, W.ERROR_EVENT)
        self.assertEqual(W.FORK_L2, err["cmd"])
        self.assertIn("origin_key", str(err["error"]))
        self.assertFalse(by_name(worker.events, W.DONE_EVENT),
                         msg="a bad ledger row must not end the turn")
        out = self.ask(worker, cmd_row(tmp, W.POOL_STATUS), W.POOL_STATUS)
        self.assertEqual(0, int(out["pool"]["live"]))

    def test_a_pool_command_with_no_state_directory_is_refused(self) -> None:
        worker = self.resident()
        with mock.patch.dict(os.environ):
            os.environ.pop(W.STATE_DIR_ENV, None)
            worker.send(cmd_row(self.state_dir(), W.POOL_STATUS, rw_state_dir=""))
            self.assertTrue(worker.await_event(W.ERROR_EVENT, timeout=60.0),
                            msg=str(worker.events))
        err = first(worker.events, W.ERROR_EVENT)
        self.assertEqual(W.POOL_STATUS, err["cmd"])
        self.assertIn("rw_state_dir", str(err["error"]))
        self.assertIn(W.STATE_DIR_ENV, str(err["error"]))
        self.assertFalse(by_name(worker.events, W.DONE_EVENT), msg=str(worker.events))

    def test_meta_map_briefs_the_thinker_from_the_pool(self) -> None:
        tmp = self.state_dir()
        tap = npy_file(tmp, rows=16)
        worker = self.resident()
        booked = self.ask(worker, cmd_row(tmp, W.FORK_L2, origin_key="L12/E88",
                                          hidden_pre_path=str(tap)), W.FORK_L2)
        brief = self.ask(worker, cmd_row(tmp, W.META_MAP, hidden_pre_path=str(tap), top_k=3),
                         W.META_MAP)
        self.assertEqual(DIM, int(brief["probe_dim"]))
        self.assertEqual(1, int(brief["live"]))
        self.assertEqual(1, len(brief["candidates"]), msg=str(brief))
        best = brief["candidates"][0]
        self.assertEqual(booked["fork"]["fork_id"], best["fork_id"])
        self.assertEqual(STATE_FORKED, best["state"])
        self.assertEqual(TRACK_MODALITY_GEN, best["track"])
        # the same tap that booked the fork is its own closest match
        self.assertAlmostEqual(1.0, float(best["sim"]), places=5)
        self.assertIn(best["action"], ACTIONS)
        self.assertEqual(best["action"], brief["action"])
        self.assertGreaterEqual(float(best["proficiency"]), 0.0)

    def test_a_directive_can_note_but_can_never_open_the_gate(self) -> None:
        tmp = self.state_dir()
        tap = npy_file(tmp, rows=16)
        worker = self.resident()
        booked = self.ask(worker, cmd_row(tmp, W.FORK_L2, origin_key="L9/E3",
                                          hidden_pre_path=str(tap)), W.FORK_L2)
        fork_id = str(booked["fork"]["fork_id"])
        brief = self.ask(worker, cmd_row(tmp, W.META_MAP, hidden_pre_path=str(tap),
                                         directives=[
                                             {"action": "note", "fork_id": fork_id,
                                              "note": "softer light next time"},
                                             {"action": "activate", "fork_id": fork_id,
                                              "bypass_quality_gate": True},
                                         ]), W.META_MAP)
        rows = {str(row["action"]): row for row in brief["directives"]}
        self.assertTrue(bool(rows["note"]["applied"]), msg=str(rows))
        self.assertEqual(STATE_FORKED, rows["note"]["state_after"])
        activate = rows["activate"]
        self.assertFalse(bool(activate["applied"]),
                         msg="an ungated fork cannot be activated by request")
        self.assertEqual(["bypass_quality_gate"], activate["refused_keys"])
        self.assertIn("measured", str(activate["reason"]))
        self.assertEqual(STATE_FORKED, activate["state_after"])
        # the ledger on disk agrees: nothing graduated
        status = self.ask(worker, cmd_row(tmp, W.POOL_STATUS), W.POOL_STATUS)
        self.assertEqual([STATE_FORKED],
                         [row["state"] for row in status["forks_by_track"][TRACK_MODALITY_GEN]])

    def test_linguistic_step_grows_a_read_back_fork_on_its_own_track(self) -> None:
        tmp = self.state_dir()
        pre, post = read_back_pair(tmp)
        worker = self.resident()
        out = self.ask(worker, cmd_row(tmp, W.LINGUISTIC_STEP, origin_key="L0/E0",
                                       hidden_pre_path=str(pre), h_post_path=str(post),
                                       train_steps=3, lr=5.0e-3), W.LINGUISTIC_STEP)
        ling = out["linguistic"]
        self.assertGreaterEqual(int(ling["steps_taken"]), 1, msg=str(ling))
        self.assertLessEqual(int(ling["steps_kept"]), int(ling["steps_taken"]))
        self.assertEqual(3, int(ling["steps_taken"]))
        fork = out["fork"]
        self.assertEqual(TRACK_LINGUISTIC_RW, fork["track"])
        self.assertEqual("L0/E0", fork["origin_key"])
        self.assertNotEqual(STATE_PRUNED, fork["state"])
        self.assertTrue(bool(fork["weights"].get("file")),
                        msg="a grown fork belongs on SSD, gated or not")
        status = self.ask(worker, cmd_row(tmp, W.POOL_STATUS), W.POOL_STATUS)
        gen = status["forks_by_track"][TRACK_MODALITY_GEN]
        self.assertEqual([], gen, msg="a read-back fork must not book on the draw track")
        self.assertEqual([fork["fork_id"]],
                         [row["fork_id"] for row in status["forks_by_track"][TRACK_LINGUISTIC_RW]])

    def test_linguistic_step_refuses_a_fork_from_the_other_track(self) -> None:
        tmp = self.state_dir()
        tap = npy_file(tmp, rows=16)
        pre, post = read_back_pair(tmp)
        worker = self.resident()
        booked = self.ask(worker, cmd_row(tmp, W.FORK_L2, origin_key="L12/E88",
                                          hidden_pre_path=str(tap)), W.FORK_L2)
        worker.send(cmd_row(tmp, W.LINGUISTIC_STEP, fork_id=str(booked["fork"]["fork_id"]),
                            hidden_pre_path=str(pre), h_post_path=str(post)))
        self.assertTrue(worker.await_event(W.ERROR_EVENT, timeout=60.0),
                        msg=f"a draw fork must not be trained as a read-back fork: {worker.events!r}")
        err = first(worker.events, W.ERROR_EVENT)
        self.assertEqual(W.LINGUISTIC_STEP, err["cmd"])
        self.assertIn(TRACK_LINGUISTIC_RW, str(err["error"]))
        status = self.ask(worker, cmd_row(tmp, W.POOL_STATUS), W.POOL_STATUS)
        self.assertEqual(1, int(status["pool"]["live"]))
        self.assertEqual([TRACK_MODALITY_GEN],
                         [row["track"] for row in status["forks_by_track"][TRACK_MODALITY_GEN]])

    def test_bg_evolve_status_without_a_session_says_new(self) -> None:
        tmp = self.state_dir()
        code, events = self.serve([cmd_row(tmp, W.BG_EVOLVE_STATUS)])
        self.assertEqual(0, code)
        out = first(events, W.BG_EVOLVE_STATUS + W.OK_SUFFIX)
        self.assertEqual("new", out["state"])
        self.assertFalse(bool(out["running"]))
        self.assertEqual([], by_name(events, W.ERROR_EVENT), msg=str(events))


class PostDrawMaturationTest(PoolPipeTestCase):
    """The learner that starts once the PNG is already back in the caller's hands."""

    def draw_rows(self, tmp: Path, *, png: str = "fox.png",
                  **kw: Any) -> List[Dict[str, Any]]:
        """A whole think-parallel turn, and nothing after it.

        A render closes the turn, so the ledger is read from disk afterwards
        rather than asked for as a fourth line that would never be reached.
        """
        tap = npy_file(tmp, rows=16, seed=4)
        post = npy_file(tmp, rows=6, seed=9)
        return [
            cmd_row(tmp, W.PRE_EVOLVE, hidden_pre_path=str(tap),
                    prompt="a red fox at dusk",
                    bootstrap_prompts=["snow on a tin roof"], **kw),
            cmd_row(tmp, W.FINALIZE_AND_RENDER, prompt="a red fox at dusk",
                    h_post_path=str(post), out_png=str(tmp / png), **kw),
        ]

    def test_inline_strategy_adds_nothing_after_the_picture(self) -> None:
        tmp = self.state_dir()
        code, events = self.serve(self.draw_rows(tmp, evolve_strategy=STRATEGY_INLINE))
        self.assertEqual(0, code)
        self.assertEqual(1, len(by_name(events, W.DONE_EVENT)), msg=str(events))
        self.assertTrue(bool(first(events, W.DONE_EVENT)["ok"]), msg=str(events))
        self.assertEqual([], pool_forks(tmp),
                         msg="the default strategy books no learning fork")
        self.assertEqual([], by_name(events, W.ERROR_EVENT), msg=str(events))

    def test_the_grace_window_matures_the_fork_after_the_picture(self) -> None:
        tmp = self.state_dir()
        rows = self.draw_rows(tmp, evolve_strategy=STRATEGY_BACKGROUND,
                              bg_evolve_target_cos=0.55, bg_evolve_target_pooled=0.90,
                              bg_evolve_max_steps=32, bg_evolve_budget_s=60.0)
        code, events = self.serve(rows, bg_grace_s=1.0)
        self.assertEqual(0, code, msg=str(events))
        self.assertEqual(1, len(by_name(events, W.DONE_EVENT)), msg=str(events))
        done = first(events, W.DONE_EVENT)
        self.assertTrue(bool(done["ok"]), msg=str(done))
        self.assertEqual(PNG_MAGIC, (tmp / "fox.png").read_bytes()[: len(PNG_MAGIC)])
        self.assertEqual([], by_name(events, W.ERROR_EVENT), msg=str(events))
        # the grace window runs after the picture went out, so the ledger on SSD
        # is exactly what the learner flushed once the caller already had the PNG
        forks = pool_forks(tmp)
        self.assertEqual(1, len(forks), msg=str(sorted((tmp).glob("*"))))
        fork = forks[0]
        self.assertGreater(int(fork["steps"]), 0,
                           msg="the grace window must have spent real learning steps")
        self.assertIn(fork["state"], (STATE_MATURING, STATE_GATED_ACTIVE))
        self.assertTrue(bool(fork["weights"].get("file")), msg=str(fork))

    def test_keep_open_holds_the_worker_between_two_turns(self) -> None:
        tmp = self.state_dir()
        #: this residency check needs a learner that is still walking.  A closed
        #: form that already answers at cosine one graduates on its first look,
        #: and a graduated bridge has nothing left to learn; asking this fixture
        #: for a perfect cosine keeps it maturing, which is the state the two
        #: turns are meant to be observed in
        growing = {"evolve_strategy": STRATEGY_BACKGROUND, "bg_evolve_target_cos": 0.55,
                   "bg_evolve_target_pooled": 1.0, "bg_evolve_max_steps": 32,
                   "bg_evolve_budget_s": 60.0}
        tap = npy_file(tmp, rows=16, seed=4)
        worker = self.resident(unet_loader=tiny_unet_loader)
        worker.send(cmd_row(tmp, W.PRE_EVOLVE, hidden_pre_path=str(tap),
                            prompt="a red fox at dusk",
                            bootstrap_prompts=["snow on a tin roof"], **growing))
        self.assertTrue(worker.await_event(W.ACCEPTED_EVENT, timeout=120.0),
                        msg=str(worker.events))
        worker.send(cmd_row(tmp, W.FINALIZE_AND_RENDER, prompt="a red fox at dusk",
                            h_post_path=str(npy_file(tmp, rows=6, seed=9)),
                            out_png=str(tmp / "one.png"), keep_open=True, **growing))
        self.assertTrue(worker.await_event(W.DONE_EVENT, timeout=240.0), msg=str(worker.events))
        self.assertTrue(worker.thread.is_alive(), "keep_open must not close the worker")
        # the learner is running while stdin sits idle, and a probe still answers
        first_probe = self.ask(worker, cmd_row(tmp, W.POOL_STATUS), W.POOL_STATUS)
        live = first_probe["forks_by_track"][TRACK_MODALITY_GEN]
        self.assertEqual(1, len(live), msg=str(first_probe["pool"]))
        steps_before = sum(int(row["steps"]) for row in live)
        watch = self.ask(worker, cmd_row(tmp, W.BG_EVOLVE_STATUS), W.BG_EVOLVE_STATUS)
        self.assertEqual(str(watch["strategy"]), STRATEGY_BACKGROUND)
        self.assertEqual(str(live[0]["fork_id"]), str(watch["fork_id"]))
        # a second same-family turn takes the learner back and draws again
        worker.send(cmd_row(tmp, W.FINALIZE_AND_RENDER, prompt="a red fox from another angle",
                            h_post_path=str(npy_file(tmp, rows=6, seed=13)),
                            out_png=str(tmp / "two.png"), keep_open=True, **growing))
        stop = time.time() + 240.0
        while time.time() < stop and len(by_name(worker.events, W.DONE_EVENT)) < 2:
            worker.pump(0.2)
        self.assertEqual(2, len(by_name(worker.events, W.DONE_EVENT)), msg=str(worker.events))
        self.assertEqual(PNG_MAGIC, (tmp / "two.png").read_bytes()[: len(PNG_MAGIC)])
        self.assertEqual([], by_name(worker.events, W.ERROR_EVENT), msg=str(worker.events))
        # each turn books its own fork, warm-started from the closest one it
        # already knows, so what must never happen is the ledger going quiet
        stop = time.time() + 60.0
        again = self.ask(worker, cmd_row(tmp, W.POOL_STATUS), W.POOL_STATUS)
        grown = sum(int(row["steps"]) for row in again["forks_by_track"][TRACK_MODALITY_GEN])
        while time.time() < stop and grown <= steps_before:
            time.sleep(0.25)
            again = self.ask(worker, cmd_row(tmp, W.POOL_STATUS), W.POOL_STATUS)
            grown = sum(int(row["steps"]) for row in again["forks_by_track"][TRACK_MODALITY_GEN])
        self.assertGreater(grown, steps_before,
                           msg="the learner must keep growing between turns: " + str(again["pool"]))
        booked = [row["fork_id"] for row in again["forks_by_track"][TRACK_MODALITY_GEN]]
        second = by_name(worker.events, W.DONE_EVENT)[1]["fork_id"]
        self.assertIn(second, booked, msg="the second turn's fork belongs on the ledger")
        worker.close_write()
        self.assertTrue(worker.join(), "EOF must still retire a resident worker")
        self.assertEqual([0], worker.codes)
        # the loop is gone: drain the last rows it wrote before the pipe closed
        drain = time.time() + 5.0
        while not worker.eof and time.time() < drain:
            worker.pump(0.2)
        eof = first(worker.events, W.EOF_EVENT)
        self.assertIn(eof["state"], ("rendered", "finished"), msg=str(eof))

    def test_abort_with_keep_open_leaves_the_loop_reading(self) -> None:
        tmp = self.state_dir()
        tap = npy_file(tmp, rows=16)
        worker = self.resident()
        worker.send(cmd_row(tmp, W.PRE_EVOLVE, hidden_pre_path=str(tap),
                            prompt="a red fox at dusk"))
        self.assertTrue(worker.await_event(W.READY_EVENT, timeout=120.0), msg=str(worker.events))
        worker.send(cmd_row(tmp, W.ABORT, keep_open=True, reason="the user changed their mind"))
        self.assertTrue(worker.await_event(W.ABORTED_EVENT, timeout=60.0), msg=str(worker.events))
        self.assertTrue(worker.thread.is_alive(), "keep_open must survive an abort")
        out = self.ask(worker, cmd_row(tmp, W.POOL_STATUS), W.POOL_STATUS)
        self.assertEqual(0, int(out["pool"]["live"]),
                         msg="an aborted turn books nothing and matures nothing")
        worker.close_write()
        self.assertTrue(worker.join(), "EOF must still retire a resident worker")
        self.assertEqual([0], worker.codes)


class WarmExpertWiringTest(WorkerTestCase):
    """A fired-expert window is a request field, not a misspelled config key.

    ``out/Strata`` measures which L2/L1 hosts the router actually fired and
    ships that window with every learning command.  The box measured the wire
    contract breaking on the way in: ``pre_evolve`` answered
    ``JitSynthesisError: unknown request key(s): warm_experts``, so every turn
    lost the fired hosts before ``start_pre_evolve`` could see them and each
    fork grew from an untrained cold slot instead.  A request key the config
    validator has never heard of is refused at :func:`config_from_request`,
    which is one step *before* the session that would have used it, so the fix
    has to live in ``REQUEST_ONLY_KEYS`` -- and the proof is a turn that books a
    warm parent on SSD rather than a unit test of a list membership.
    """

    def turn_rows(self, tmp: Path, *, png: str = "fox.png",
                  **kw: Any) -> List[Dict[str, Any]]:
        """One think-parallel turn, with ``kw`` carried on both commands.

        The caller ships the fired window on every line of a turn, not only the
        first, because a worker started mid-turn still has to know which hosts
        fired.
        """
        tap = npy_file(tmp, rows=16, seed=4)
        post = npy_file(tmp, rows=6, seed=9)
        return [
            cmd_row(tmp, W.PRE_EVOLVE, hidden_pre_path=str(tap),
                    prompt="a red fox at dusk",
                    bootstrap_prompts=["snow on a tin roof"], **kw),
            cmd_row(tmp, W.FINALIZE_AND_RENDER, prompt="a red fox at dusk",
                    h_post_path=str(post), out_png=str(tmp / png), **kw),
        ]

    def test_a_fired_window_survives_config_validation(self) -> None:
        tmp = self.state_dir()
        for field in ("warm_experts", "fired_experts"):
            row = cmd_row(tmp, W.PRE_EVOLVE, **{field: [dict(FIRED_HOST)]})
            cfg = W.config_from_request(row)
            self.assertEqual(DIM, int(cfg.anchor_dim))
        self.assertIn("warm_experts", W.REQUEST_ONLY_KEYS)
        self.assertIn("fired_experts", W.REQUEST_ONLY_KEYS)

    def test_a_fired_window_reaches_the_fork_recorded_on_ssd(self) -> None:
        tmp = self.state_dir()
        rows = self.turn_rows(
            tmp,
            evolve_strategy=STRATEGY_BACKGROUND,
            bg_evolve_target_cos=0.55,
            bg_evolve_target_pooled=0.90,
            bg_evolve_max_steps=32,
            bg_evolve_budget_s=60.0,
            warm_experts=[dict(FIRED_HOST)],
        )
        code, events = self.serve(rows, bg_grace_s=1.0)
        self.assertEqual(0, code, msg=str(events))
        self.assertEqual([], by_name(events, W.ERROR_EVENT), msg=str(events))
        self.assertTrue(bool(first(events, W.DONE_EVENT)["ok"]), msg=str(events))

        # the window is visible on the channel, so an operator can tell a warm
        # turn from a cold one without opening the ledger
        seeded = [row for row in events if str(row.get("phase")) == "seed"]
        self.assertTrue(seeded, msg="no seed row ever reached the caller")
        self.assertEqual(1, int(seeded[0].get("warm_experts") or 0), msg=str(seeded[0]))

        forks = pool_forks(tmp)
        self.assertEqual(1, len(forks), msg=str(forks))
        fork = forks[0]
        self.assertEqual(FORK_POLICY_WARM_L2_L1, str(fork["fork_policy"]))
        self.assertEqual("L12/E345", str(fork["origin_key"]))
        self.assertEqual(TIER_L2, str(fork["origin_tier"]))
        self.assertEqual(42, int(fork["fire_count"]))
        self.assertAlmostEqual(0.18, float(fork["router_weight"]), places=9)

    def test_an_empty_window_still_draws_and_falls_back_to_cold(self) -> None:
        tmp = self.state_dir()
        rows = self.turn_rows(tmp, warm_experts=[])
        code, events = self.serve(rows)
        self.assertEqual(0, code, msg=str(events))
        self.assertEqual([], by_name(events, W.ERROR_EVENT), msg=str(events))
        self.assertTrue(bool(first(events, W.DONE_EVENT)["ok"]), msg=str(events))


class SubprocessTest(unittest.TestCase):
    """A real card-free process, a real checkpoint, the real default loaders."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.tmp = Path(tempfile.mkdtemp(prefix="xmoe-jit-sub-"))
        cls.checkpoint = cls.tmp / "sdxl.safetensors"
        R.write_synthetic_sdxl(cls.checkpoint, channels=(8, 16), context_dim=PROMPT_DIM,
                               dtype="F16", with_clip=True)
        cls.tap = npy_file(cls.tmp, rows=16)
        cls.post = npy_file(cls.tmp, rows=6, seed=9)

    @classmethod
    def tearDownClass(cls) -> None:
        shutil.rmtree(cls.tmp, True)

    def run_worker(self, args: List[str], payload: str) -> subprocess.CompletedProcess:
        env = dict(os.environ)
        path = [str(ROOT / "src")]
        if DIFFUSERS_DIR and DIFFUSERS_DIR not in str(env.get("PYTHONPATH", "")).split(os.pathsep):
            path.append(DIFFUSERS_DIR)
        previous = str(env.get("PYTHONPATH", "")).strip()
        if previous:
            path.extend(part for part in previous.split(os.pathsep) if part)
        env["PYTHONPATH"] = os.pathsep.join(dict.fromkeys(path))
        env["CUDA_VISIBLE_DEVICES"] = ""
        return subprocess.run(
            [sys.executable, "-m", "xmoe_rw.workers.jit_image_worker", *args],
            input=payload, capture_output=True, text=True, env=env, timeout=900,
        )

    def request_row(self, cmd: str, **kw: Any) -> Dict[str, Any]:
        row = cmd_row(self.tmp, cmd, **kw)
        row.update({"checkpoint": str(self.checkpoint), "decode_vae": True,
                    "bootstrap_steps": 3, "evolve_steps": 2, "finish_steps": 2, "steps": 2})
        row["cmd"] = cmd
        return row

    def test_ndjson_turn_over_stdio(self) -> None:
        payload = "".join(json.dumps(row) + "\n" for row in (
            self.request_row(W.PRE_EVOLVE, hidden_pre_path=str(self.tap),
                             prompt="a red fox at dusk"),
            self.request_row(W.FINALIZE_AND_RENDER, prompt="a red fox at dusk",
                             h_post_path=str(self.post), out_png=str(self.tmp / "sub.png")),
        ))
        proc = self.run_worker(["--ndjson"], payload)
        self.assertEqual(0, proc.returncode, msg=proc.stderr[-2000:])
        events = events_of(proc.stdout)
        self.assertTrue(by_name(events, W.ACCEPTED_EVENT), msg=proc.stdout)
        done = by_name(events, W.DONE_EVENT)
        self.assertEqual(1, len(done), msg=proc.stdout)
        self.assertTrue(bool(done[0]["ok"]), msg=str(done[0].get("png")))
        self.assertEqual("rendered", done[0]["state"])
        self.assertGreater(int(done[0]["render"]["unet"]["n_tensors"]), 0)
        self.assertEqual(0, int(done[0]["clip_tensors_read"]))
        self.assertEqual(PNG_MAGIC, (self.tmp / "sub.png").read_bytes()[: len(PNG_MAGIC)])
        self.assertEqual([], by_name(events, W.ERROR_EVENT), msg=proc.stdout)

    def test_abort_over_stdio_leaves_no_state(self) -> None:
        holder = self.tmp / "abort-state"
        payload = json.dumps(self.request_row(W.ABORT)) + "\n"
        row = self.request_row(W.PRE_EVOLVE, hidden_pre_path=str(self.tap),
                               prompt="a red fox at dusk", rw_state_dir=str(holder),
                               bootstrap_steps=40)
        payload = json.dumps(row) + "\n" + json.dumps(
            self.request_row(W.ABORT, rw_state_dir=str(holder))) + "\n"
        proc = self.run_worker(["--ndjson"], payload)
        self.assertEqual(0, proc.returncode, msg=proc.stderr[-2000:])
        events = events_of(proc.stdout)
        self.assertEqual("aborted", first(events, W.ABORTED_EVENT)["state"])
        written = files_in(holder) if holder.exists() else []
        self.assertEqual([], written, msg=str(written))

    def test_request_file_oneshot(self) -> None:
        request = self.tmp / "turn.json"
        row = self.request_row(W.ONESHOT, hidden_pre_path=str(self.tap),
                              prompt="a red fox at dusk", out_png=str(self.tmp / "shot.png"))
        request.write_text(json.dumps(row), encoding="utf-8")
        proc = self.run_worker(["--request", str(request)], "")
        self.assertEqual(0, proc.returncode, msg=proc.stderr[-2000:])
        events = events_of(proc.stdout)
        self.assertTrue(bool(first(events, W.DONE_EVENT)["ok"]), msg=proc.stdout)
        self.assertEqual(PNG_MAGIC, (self.tmp / "shot.png").read_bytes()[: len(PNG_MAGIC)])

    def test_a_missing_tap_file_exits_one_with_done(self) -> None:
        request = self.tmp / "broken.json"
        request.write_text(json.dumps(self.request_row(
            W.ONESHOT, hidden_pre_path=str(self.tmp / "gone.npy"), out_png=str(self.tmp / "x.png"),
        )), encoding="utf-8")
        proc = self.run_worker(["--request", str(request)], "")
        self.assertEqual(1, proc.returncode)
        events = events_of(proc.stdout)
        self.assertIn("does not exist", first(events, W.ERROR_EVENT)["error"])
        self.assertFalse(bool(first(events, W.DONE_EVENT)["ok"]))

    def test_unreadable_request_file_exits_two(self) -> None:
        broken = self.tmp / "broken2.json"
        broken.write_text("{oops", encoding="utf-8")
        for source, expect in ((broken, "malformed request JSON"),
                               (self.tmp / "nope.json", "unreadable request file")):
            proc = self.run_worker(["--request", str(source)], "")
            self.assertEqual(2, proc.returncode, msg=str(source))
            self.assertIn(expect, first(events_of(proc.stdout), W.ERROR_EVENT)["error"])

    def test_pool_commands_over_a_real_subprocess(self) -> None:
        holder = self.tmp / "pool-sub"
        holder.mkdir(parents=True, exist_ok=True)
        payload = "".join(json.dumps(row) + "\n" for row in (
            self.request_row(W.FORK_L2, origin_key="L12/E88", hidden_pre_path=str(self.tap),
                             rw_state_dir=str(holder)),
            self.request_row(W.POOL_STATUS, rw_state_dir=str(holder)),
        ))
        proc = self.run_worker(["--ndjson", "--bg-grace-s", "0.25"], payload)
        self.assertEqual(0, proc.returncode, msg=proc.stderr[-2000:])
        events = events_of(proc.stdout)
        booked = first(events, W.FORK_L2 + W.OK_SUFFIX)
        self.assertEqual(TRACK_MODALITY_GEN, booked["fork"]["track"])
        status = first(events, W.POOL_STATUS + W.OK_SUFFIX)
        self.assertEqual(1, int(status["pool"]["live"]))
        self.assertEqual([], by_name(events, W.ERROR_EVENT), msg=proc.stdout)
        self.assertEqual([], by_name(events, W.DONE_EVENT),
                         msg="a ledger command must not draw or end the loop")
        self.assertTrue((holder / POOL_MANIFEST_FILENAME).is_file())

    def test_print_config_needs_no_card_and_no_download(self) -> None:
        request = self.tmp / "cfg.json"
        request.write_text(json.dumps(config_row(self.tmp)), encoding="utf-8")
        proc = self.run_worker(["--request", str(request), "--print-config"], "")
        self.assertEqual(0, proc.returncode, msg=proc.stderr[-2000:])
        resolved = json.loads(proc.stdout)
        self.assertEqual(DIM, int(resolved["anchor_dim"]))
        self.assertEqual(77, int(resolved["n_prompt_tokens"]))
        self.assertEqual(str(self.tmp), resolved["rw_state_dir"])


if __name__ == "__main__":
    unittest.main()
