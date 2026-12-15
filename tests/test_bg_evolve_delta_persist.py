"""The number a background walk measured is the number the next chapter quotes.

The 20:59 box is the whole reason this file exists.  Chapter 0 taught the bridge
after the PNG: 48 steps in 8.6 s, ``cos_cond`` 0.9074 and ``delta_cos_cond``
0.9942, and the fork marked ``gated_active``.  Chapter 1 then threw a near
duplicate prompt at it (``nearest_sim`` 0.9339, quality already fine) and was
told "refused the shortcut to CLIP-free: delta 0.4063 under 0.75" -- the value
from *before* that walk, because the walk had only ever written its weights and
its own progress row.  Nothing fed the measured difference into the session
fields, into the replay ledger, or into the fork record, so the graduation was
invisible to the next turn and to the next process.

What is pinned here:

* a background chunk's delta lands in ``eval_delta_cos*`` and in the replay
  ledger file, while the per-row numbers stay exactly as stale as they were --
  the ledger-level field is the one that saves the next turn;
* a walk that *graduates* leaves the fork record carrying the delta it passed
  the gate on, and a fresh session in a fresh process reads that number and
  draws ``direct_clip_free``;
* a re-adopted fork is asked for its own graduation number before any single
  replay row is;
* and the ledger field round-trips through the file, while a file written
  before it existed still loads (as ``None``, not as a crash).

The two walks that *graduate* here run with ``generalisation_gate=False``.  This
teacher's closed form answers its own scenes at 0.99998 and a scene it was never
fitted on at 0.4375, which is the pathology the next file pins; these tests are
about where a measured number lands, so they stand on the bar they were written
against and ask the held-out question nowhere else.

CPU only: synthetic teacher, hand-built UNet, one torch thread, fixed seed.
"""

from __future__ import annotations

import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parents[1]
for _candidate in (ROOT / "src", ROOT / "tests"):
    if str(_candidate) not in sys.path:
        sys.path.insert(0, str(_candidate))

import torch
from safetensors.torch import save_file

from test_fork_swiglu_production_integration import (
    BOOTSTRAP_PROMPTS,
    BiasTeacher,
    DeterministicTestCase,
    PROMPT,
    SEED,
    bg_config,
    chunk_rows,
    turn_config,
)
from test_jit_synthesis_session import config, tap, tiny_unet_loader
from xmoe_rw.jit_replay import (
    JIT_REPLAY_FORMAT,
    JitReplayBuffer,
    JitReplayError,
    MODE_DIRECT,
    REPLAY_STATE_FILENAME,
    _K_REPLAY,
)
from xmoe_rw.jit_synthesis import DEFAULT_DELTA_GATE_COS, JitSynthesisSession
from xmoe_rw.l2_fork_pool import (
    POOL_MANIFEST_FILENAME,
    STATE_GATED_ACTIVE,
    TRACK_MODALITY_GEN,
)

#: the number the 20:59 ledger was holding while the card already answered at
#: 0.9942, so the fixture refuses on exactly the real value
STALE_DELTA_COS = 0.4063


def ledger_path(state_dir: Path) -> Path:
    return state_dir / REPLAY_STATE_FILENAME


def age_the_ledger(
    session: Any,
    state_dir: Path,
    *,
    stale: float = STALE_DELTA_COS,
) -> None:
    """Put this state back on the 20:59 footing: per-row numbers only.

    The box wrote one ``eval_delta_cos`` per replay row and no ledger-level
    number at all, which is the file shape from before this fix.  Both copies
    are aged -- the file, and the buffer this session still holds -- so the
    walk cannot pass by remembering a value from its own turn.
    """
    for item in session.replay.all():
        item.meta["eval_delta_cos"] = float(stale)
        item.meta["eval_delta_cos_pooled"] = float(stale)
        item.meta["eval_delta_rel_mse_cond"] = float(stale)
    session.replay._last_delta_cos = None
    session.replay._last_delta_cos_pooled = None
    session.replay._last_delta_rel_mse = None
    session.replay.save(ledger_path(state_dir))


def forks_on_ssd(state_dir: Path) -> List[Dict[str, Any]]:
    """The generation track of the fork ledger, exactly as it sits on disk."""
    manifest = state_dir / POOL_MANIFEST_FILENAME
    if not manifest.is_file():
        return []
    blob = json.loads(manifest.read_text(encoding="utf-8"))
    return [
        row for row in (blob.get("forks") or []) if row.get("track") == TRACK_MODALITY_GEN
    ]


def draw_a_turn(session: Any) -> None:
    """One bootstrap turn on the fixture: the scene is learned, the PNG ships."""
    session.start_pre_evolve(
        tap(16),
        PROMPT,
        bootstrap_prompts=list(BOOTSTRAP_PROMPTS),
        threaded=False,
    )
    session.finish_evolve(tap(6, seed=9), PROMPT, "blurry")


class BackgroundDeltaLedgerTest(DeterministicTestCase):
    def test_a_walk_without_graduation_still_teaches_the_next_chapter(self) -> None:
        tmp = self.state_dir()
        torch.manual_seed(SEED)
        session = JitSynthesisSession(
            bg_config(
                tmp,
                bootstrap_steps=24,
                evolve_steps=4,
                finish_steps=3,
                bg_evolve_max_steps=24,
                # a bar this fixture cannot quite touch, so the walk never
                # graduates and the ledger has to be flushed by the walk itself
                bg_evolve_target_cos=1.0,
                bg_evolve_target_pooled=1.0,
            ),
            teacher_factory=BiasTeacher,
            unet_loader=tiny_unet_loader,
        )
        draw_a_turn(session)
        age_the_ledger(session, tmp)
        self.assertIsNone(session.replay.last_delta_cos)

        status = session.start_background_evolve(threaded=False)
        self.assertTrue(bool(status.get("started")), msg=f"no walk ran: {status}")

        rows = chunk_rows(tmp)
        self.assertGreaterEqual(len(rows), 2, msg="the walk was too short to flush")
        last = float(rows[-1]["delta_cos_cond"])

        # The session now speaks with the voice of the model it just taught.
        self.assertIsNotNone(session.eval_delta_cos)
        self.assertAlmostEqual(float(session.eval_delta_cos), last, places=6)
        self.assertIsNotNone(session.eval_delta_cos_pooled)
        self.assertIsNotNone(session.eval_delta_rel_mse_cond)

        # ... and a fresh process reading the file gets the same number, while
        # every single row still quotes the stale one: before this fix the ledger
        # had nothing but those rows, so the next chapter refused on 0.4063.
        fresh = JitReplayBuffer.load(ledger_path(tmp))
        self.assertIsNotNone(fresh.last_delta_cos)
        self.assertAlmostEqual(float(fresh.last_delta_cos), last, places=6)
        self.assertGreater(float(fresh.last_delta_cos or 0.0), STALE_DELTA_COS)
        row_values = {
            float((item.meta or {}).get("eval_delta_cos")) for item in fresh.all()
        }
        self.assertEqual(row_values, {STALE_DELTA_COS})
        self.assertNotIn(last, row_values)

    def test_a_graduation_is_the_number_the_next_chapter_quotes(self) -> None:
        tmp = self.state_dir()
        torch.manual_seed(SEED)
        first = JitSynthesisSession(
            bg_config(
                tmp,
                bootstrap_steps=24,
                evolve_steps=4,
                finish_steps=3,
                bg_evolve_target_cos=0.90,
                bg_evolve_target_pooled=0.90,
                # this teacher's closed form memorises -- it answers a scene it was
                # not fitted on at 0.4375 -- so the held-out gate would rightly keep
                # this fork maturing and this test would measure nothing
                generalisation_gate=False,
            ),
            teacher_factory=BiasTeacher,
            unet_loader=tiny_unet_loader,
        )
        draw_a_turn(first)
        age_the_ledger(first, tmp)

        status = first.start_background_evolve(threaded=False)
        self.assertTrue(bool(status.get("started")), msg=f"no walk ran: {status}")

        graduated = [
            row
            for row in forks_on_ssd(tmp)
            if str(row.get("state")) == STATE_GATED_ACTIVE
        ]
        self.assertEqual(
            len(graduated),
            1,
            msg=f"the walk did not graduate its fork: {forks_on_ssd(tmp)}",
        )
        record = graduated[0]
        meta = dict(record.get("meta") or {})
        self.assertGreaterEqual(
            float(meta.get("delta_cos_cond") or 0.0),
            float(DEFAULT_DELTA_GATE_COS),
            msg="a gated fork was written without the delta that opened its gate",
        )
        self.assertIsNotNone(meta.get("delta_cos_pooled"))

        # A second chapter in a fresh process: no teacher to ask, only what this
        # state left on disk.  The 20:59 box drew here with CLIP loaded.
        calls: List[int] = []

        def boom() -> Any:
            calls.append(1)
            raise AssertionError("a graduated scene woke the teacher again")

        torch.manual_seed(SEED)
        second = JitSynthesisSession(
            config(tmp, teacher="synthetic"),
            teacher_factory=boom,
            unet_loader=tiny_unet_loader,
        )
        remembered = second._persisted_delta_cos()
        self.assertIsNotNone(remembered)
        self.assertGreaterEqual(
            float(remembered or 0.0),
            float(DEFAULT_DELTA_GATE_COS),
            msg="the next chapter still quoted a number from before the walk",
        )
        self.assertGreater(
            float(remembered or 0.0),
            STALE_DELTA_COS,
            msg="the refusal number survived the graduation",
        )

        pre = second.start_pre_evolve(tap(16), PROMPT, threaded=False)
        self.assertEqual(str(pre["mode"]), MODE_DIRECT)
        self.assertTrue(bool(pre["clip_skipped"]))
        self.assertEqual(float(pre["teacher_blend"]), 0.0)
        self.assertTrue(bool(dict(second.blend_gate.get("delta_gate") or {}).get("passed")))

        fin = second.finish_evolve(tap(6, seed=9), PROMPT, "blurry")
        self.assertEqual(float(fin["teacher_blend"]), 0.0)
        self.assertEqual(int(fin["clip_tensors_read"]), 0)
        self.assertEqual(calls, [], "a CLIP-free chapter opened the encoder anyway")

    def test_a_readopted_fork_is_asked_before_any_single_row(self) -> None:
        tmp = self.state_dir()
        torch.manual_seed(SEED)
        session = JitSynthesisSession(
            bg_config(
                tmp,
                bootstrap_steps=24,
                evolve_steps=4,
                finish_steps=3,
                bg_evolve_target_cos=0.90,
                bg_evolve_target_pooled=0.90,
                # this teacher's closed form memorises -- it answers a scene it was
                # not fitted on at 0.4375 -- so the held-out gate would rightly keep
                # this fork maturing and this test would measure nothing
                generalisation_gate=False,
            ),
            teacher_factory=BiasTeacher,
            unet_loader=tiny_unet_loader,
        )
        draw_a_turn(session)
        age_the_ledger(session, tmp)
        session.start_background_evolve(threaded=False)

        # Every reader but the fork record is pushed back to the stale number:
        # this is a turn that adopted a graduated fork whose own ledger row was
        # written in an older life.
        fork_id = str(session.fork_id or "")
        self.assertTrue(fork_id, msg="the turn never owned the graduated fork")
        record = session.pool.get(fork_id)
        self.assertIsNotNone(record)
        self.assertEqual(str(record.state), STATE_GATED_ACTIVE)
        session.eval_delta_cos = None
        session.replay._last_delta_cos = None
        for item in session.replay.all():
            item.meta["eval_delta_cos"] = float(STALE_DELTA_COS)
        self.assertAlmostEqual(
            float(session._persisted_delta_cos()),
            float(dict(record.meta).get("delta_cos_cond")),
            places=6,
            msg="a re-adopted fork quoted a row instead of its own graduation",
        )


class ReplayDeltaLedgerTest(unittest.TestCase):
    def test_record_delta_round_trips_and_an_older_file_still_loads(self) -> None:
        root = Path(tempfile.mkdtemp(prefix="xmoe-delta-ledger-"))
        self.addCleanup(shutil.rmtree, root, True)
        path = root / REPLAY_STATE_FILENAME

        buffer = JitReplayBuffer(4, seed=3)
        self.assertIsNone(buffer.last_delta_cos)
        self.assertEqual(
            buffer.delta(),
            {"delta_cos_cond": None, "delta_cos_pooled": None, "delta_rel_mse_cond": None},
        )
        buffer.record_delta(0.9942, 0.9901, 0.0102)
        buffer.save(path)

        reloaded = JitReplayBuffer.load(path)
        self.assertAlmostEqual(float(reloaded.last_delta_cos), 0.9942, places=6)
        self.assertAlmostEqual(float(reloaded.last_delta_cos_pooled), 0.9901, places=6)
        self.assertAlmostEqual(float(reloaded.last_delta_rel_mse), 0.0102, places=6)

        # A partial report keeps what is already known: a learner that only ever
        # measures cond must not erase the pooled half it measured earlier.
        reloaded.record_delta(0.80, None, None)
        self.assertAlmostEqual(float(reloaded.last_delta_cos), 0.80, places=6)
        self.assertAlmostEqual(float(reloaded.last_delta_cos_pooled), 0.9901, places=6)

        for bad in (float("nan"), float("inf")):
            with self.assertRaises(JitReplayError):
                reloaded.record_delta(bad)

        # A file from before this field existed loads as "never measured", which
        # is what keeps an old RW state usable instead of quarantined.
        legacy = root / "legacy.safetensors"
        blank = JitReplayBuffer(4, seed=3)
        payload, blob = blank._payload()
        self.assertEqual(str(blob.get("format")), JIT_REPLAY_FORMAT)
        for key in ("last_delta_cos", "last_delta_cos_pooled", "last_delta_rel_mse"):
            self.assertIn(key, blob)
            blob.pop(key)
        save_file(
            payload,
            str(legacy),
            metadata={_K_REPLAY: json.dumps(blob, sort_keys=True)},
        )
        old = JitReplayBuffer.load(legacy)
        self.assertIsNone(old.last_delta_cos)
        self.assertIsNone(old.last_delta_cos_pooled)
        self.assertIsNone(old.last_delta_rel_mse)


if __name__ == "__main__":
    unittest.main()
