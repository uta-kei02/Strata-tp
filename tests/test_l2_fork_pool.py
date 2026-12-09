"""The learning pool a forked L2 expert grows up in, never the cache.

The parent goes back to the 2080 Ti and rides the ordinary L1/L2 cycle; the
child is a ledger row here.  These tests hold that separation shut: the pool
must never answer for a host slot, must keep both tracks in one ledger, must
survive a save/load round trip (ledger, search keys, weight files, turn clock,
pruned history), and must evict the *safest* fork when it runs out of room.

Covered:

* ``fork_from_l2`` with ``l1_promoted=True`` registers a child only, so
  ``get("L12/E88")`` stays ``None`` while ``children_of`` finds the child;
* slot-shaped origins (``"L12/E88"`` / ``(12, 88)`` / a mapping) collapse to one
  key, and a non-slot linguistic tag is kept verbatim;
* both tracks share one capacity and one ledger;
* ``mark`` refuses an illegal lifecycle move and names the legal ones;
* ``nearest`` / ``find_active`` only see the states they asked for;
* capacity trim kills immature / low-score / long-idle forks first and a gated
  fork only when nothing else is left; ``prune`` deletes the weight file;
* save -> load reproduces records, keys, weights, turn, cap, evictions.
"""

from __future__ import annotations

import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

import torch

from xmoe_rw.l2_fork_pool import (
    DEFAULT_MAX_SLOTS,
    POOL_FORMAT,
    POOL_KEY_FILENAME,
    POOL_MANIFEST_FILENAME,
    STATE_ARCHIVED,
    STATE_FORKED,
    STATE_GATED_ACTIVE,
    STATE_MATURING,
    STATE_PRUNED,
    TRACK_LINGUISTIC_RW,
    TRACK_MODALITY_GEN,
    L2ForkPool,
    L2ForkPoolError,
    canonical_origin,
    key_from_tap,
    unit_norm_key,
)

KEY_DIM = 32


def probe(seed: int, *, dim: int = KEY_DIM) -> torch.Tensor:
    """A flat probe vector; the pool keys are pooled taps flattened once."""
    generator = torch.Generator().manual_seed(seed)
    return torch.randn(dim, generator=generator)


class PoolSandbox(unittest.TestCase):
    """A scratch state directory per test, cleaned without ``rm``."""

    def setUp(self) -> None:
        self.dir = Path(tempfile.mkdtemp(prefix="xmoe_pool_"))
        self.addCleanup(shutil.rmtree, str(self.dir), ignore_errors=True)

    def pool(self, **kwargs) -> L2ForkPool:
        kwargs.setdefault("max_slots", DEFAULT_MAX_SLOTS)
        return L2ForkPool(self.dir, key_dim=KEY_DIM, **kwargs)

    def fill(self, pool: L2ForkPool, count: int, **kwargs) -> list:
        return [pool.fork_from_l2(f"L{index}/E{index}", **kwargs) for index in range(count)]


class ForkRegistrationTest(PoolSandbox):
    def test_parent_l1_promotion_leaves_the_host_out_of_the_ledger(self) -> None:
        pool = self.pool()
        child = pool.fork_from_l2("L12/E88", prefill_weight=0.25, l1_promoted=True)
        self.assertEqual(child.origin_key, "L12/E88")
        self.assertTrue(child.l1_promoted)
        self.assertEqual(child.state, STATE_FORKED)
        self.assertEqual(child.track, TRACK_MODALITY_GEN)
        self.assertEqual(child.origin_slot, {"layer": 12, "expert_id": 88})
        # the pool is not a cache: the promoted parent is not a record
        self.assertIsNone(pool.get("L12/E88"))
        self.assertEqual([row.fork_id for row in pool.children_of("L12/E88")], [child.fork_id])
        self.assertEqual(len(pool), 1)
        # and an unrelated host has no children at all
        self.assertEqual(pool.children_of("L12/E89"), [])

    def test_mature_child_survives_after_the_parent_was_promoted(self) -> None:
        pool = self.pool()
        child = pool.fork_from_l2((12, 88), l1_promoted=True)
        pool.mark(child.fork_id, STATE_MATURING, steps=8)
        pool.mark(child.fork_id, STATE_GATED_ACTIVE, score=0.93, score_pooled=0.91, note="gate")
        self.assertEqual(pool.get(child.fork_id).state, STATE_GATED_ACTIVE)
        self.assertEqual(pool.get(child.fork_id).steps, 8)
        self.assertIsNone(pool.get("L12/E88"))

    def test_slot_shapes_collapse_and_free_tags_stay_verbatim(self) -> None:
        for raw in ("L12/E88", (12, 88), [12, 88], {"layer": 12, "expert_id": 88}):
            key, slot = canonical_origin(raw)
            self.assertEqual(key, "L12/E88", raw)
            self.assertEqual(slot, {"layer": 12, "expert_id": 88}, raw)
        key, slot = canonical_origin("vision-readback/region-3")
        self.assertEqual(key, "vision-readback/region-3")
        self.assertIsNone(slot)
        for bad in (None, "", "   "):
            with self.assertRaises(L2ForkPoolError):
                canonical_origin(bad)
        # three spellings of one host group their children together
        pool = self.pool()
        ids = [pool.fork_from_l2(raw).fork_id for raw in ("L12/E88", (12, 88), {"layer": 12, "expert_id": 88})]
        self.assertEqual(len(set(ids)), 3)
        self.assertEqual(len(pool.children_of("L12/E88")), 3)

    def test_unknown_track_or_bad_max_slots_is_refused(self) -> None:
        pool = self.pool()
        with self.assertRaises(L2ForkPoolError):
            pool.fork_from_l2("L1/E1", track="audio")
        with self.assertRaises(L2ForkPoolError):
            L2ForkPool(self.dir, max_slots=0)
        with self.assertRaises(L2ForkPoolError):
            pool.mark("F00001", "graduated")
        with self.assertRaises(L2ForkPoolError):
            pool._require("F99999")


class TrackLedgerTest(PoolSandbox):
    def test_both_tracks_live_in_one_ledger_and_one_capacity(self) -> None:
        pool = L2ForkPool(self.dir, max_slots=3, key_dim=KEY_DIM)
        gen = pool.fork_from_l2("L12/E88", track=TRACK_MODALITY_GEN)
        lin = pool.fork_from_l2("L3/E4", track=TRACK_LINGUISTIC_RW)
        self.assertEqual(len(pool), 2)
        self.assertEqual([row.fork_id for row in pool.list_track(TRACK_MODALITY_GEN)], [gen.fork_id])
        self.assertEqual([row.fork_id for row in pool.list_track(TRACK_LINGUISTIC_RW)], [lin.fork_id])
        stats = pool.stats()
        self.assertEqual(stats["tracks"][TRACK_MODALITY_GEN][STATE_FORKED], 1)
        self.assertEqual(stats["tracks"][TRACK_LINGUISTIC_RW][STATE_FORKED], 1)
        # a third slot forces the fourth over the cap, whatever the track
        third = pool.fork_from_l2("L9/E9", track=TRACK_LINGUISTIC_RW)
        fourth = pool.fork_from_l2("L7/E7", track=TRACK_MODALITY_GEN)
        self.assertEqual(len(pool), 3)
        alive = {gen.fork_id, lin.fork_id, third.fork_id, fourth.fork_id} - {
            row.fork_id for row in pool.list_track(TRACK_MODALITY_GEN)
        } - {row.fork_id for row in pool.list_track(TRACK_LINGUISTIC_RW)}
        self.assertEqual(len(alive), 1)
        self.assertEqual(pool.stats()["evictions"], 1)


class LifecycleTest(PoolSandbox):
    def test_illegal_move_raises_and_names_the_legal_ones(self) -> None:
        pool = self.pool()
        fork = pool.fork_from_l2("L12/E88")
        with self.assertRaises(L2ForkPoolError) as caught:
            pool.mark(fork.fork_id, STATE_GATED_ACTIVE)
        message = str(caught.exception)
        self.assertIn(f"{fork.fork_id} cannot go forked -> gated_active", message)
        self.assertIn(STATE_MATURING, message)
        self.assertEqual(pool.get(fork.fork_id).state, STATE_FORKED)
        # pruned is terminal
        pool.prune(fork.fork_id)
        with self.assertRaises(L2ForkPoolError):
            pool.mark(fork.fork_id, STATE_MATURING)

    def test_history_is_capped_and_scored(self) -> None:
        pool = self.pool()
        fork = pool.fork_from_l2("L12/E88")
        for step in range(30):
            pool.mark(fork.fork_id, STATE_MATURING if step % 2 else STATE_FORKED, note=f"n{step}")
        record = pool.get(fork.fork_id)
        self.assertLessEqual(len(record.history), 12)
        self.assertEqual(record.gate_note, "n29")


class NearestKeyTest(PoolSandbox):
    def test_nearest_respects_track_and_state_filters(self) -> None:
        pool = self.pool()
        gen = pool.fork_from_l2("L12/E88", track=TRACK_MODALITY_GEN)
        lin = pool.fork_from_l2("L12/E88", track=TRACK_LINGUISTIC_RW)
        vector = probe(7)
        pool.set_key(gen.fork_id, vector)
        pool.set_key(lin.fork_id, probe(11))
        sim, hit = pool.nearest(vector)
        self.assertEqual(hit.fork_id, gen.fork_id)
        self.assertAlmostEqual(sim, 1.0, places=5)
        sim, hit = pool.nearest(vector, track=TRACK_LINGUISTIC_RW)
        self.assertEqual(hit.fork_id, lin.fork_id)
        # nothing gated yet -> find_active declines
        sim, hit = pool.find_active(vector, threshold=0.5)
        self.assertIsNone(hit)
        pool.mark(gen.fork_id, STATE_MATURING)
        self.assertIsNone(pool.find_active(vector, threshold=0.5)[1])
        pool.mark(gen.fork_id, STATE_GATED_ACTIVE, score=0.95, score_pooled=0.95)
        sim, hit = pool.find_active(vector, threshold=0.9)
        self.assertEqual(hit.fork_id, gen.fork_id)
        self.assertGreaterEqual(sim, 0.9)
        # over the cap on similarity it still declines
        self.assertIsNone(pool.find_active(vector, threshold=1.0 + 1e-6)[1])

    def test_a_raw_sequence_tap_finds_the_fork_booked_with_its_pooled_key(self) -> None:
        """Book with a pooled key, probe with the raw ``[T, N]`` tap.

        That is exactly what a live turn does: the scene is filed as
        ``key_from_tap(h_pre)`` and the next ``start_pre_evolve`` probes with the
        sequence itself.  Pooling on only one side is not a wrong answer but no
        answer -- the widths differ, every row is skipped, and a graduated fork
        reads as unknown, which is how a CLIP-free turn quietly woke CLIP.
        """
        pool = self.pool()
        fork = pool.fork_from_l2("L12/E88", track=TRACK_MODALITY_GEN)
        sequence = torch.randn(1, 24, KEY_DIM)
        pool.set_key(fork.fork_id, key_from_tap(sequence))
        pool.mark(fork.fork_id, STATE_MATURING)
        pool.mark(fork.fork_id, STATE_GATED_ACTIVE, score=0.95, score_pooled=0.95)

        sim, hit = pool.find_active(sequence, threshold=0.9)
        self.assertIsNotNone(hit, "the raw sequence must still find its own fork")
        assert hit is not None
        self.assertEqual(hit.fork_id, fork.fork_id)
        self.assertAlmostEqual(sim, 1.0, places=5)

        # a shorter tap is the same width once pooled, so it is comparable too
        sim, hit = pool.nearest(sequence[:, :3, :])
        self.assertIsNotNone(hit)
        self.assertEqual(hit.fork_id, fork.fork_id)

        sim, hit = pool.find_active(torch.randn(1, 6, KEY_DIM), threshold=0.9)
        self.assertIsNone(hit, "an unrelated sequence must not be adopted")

        with self.assertRaises(L2ForkPoolError):
            pool.set_key(fork.fork_id, torch.full((1, 3, KEY_DIM), float("nan")))

    def test_empty_pool_answers_zero_and_shape_mismatch_is_skipped(self) -> None:
        pool = self.pool()
        sim, hit = pool.nearest(probe(3))
        self.assertEqual((sim, hit), (0.0, None))
        fork = pool.fork_from_l2("L12/E88")
        pool.set_key(fork.fork_id, probe(5))
        sim, hit = pool.nearest(torch.randn(9))
        self.assertEqual((sim, hit), (0.0, None))

    def test_keys_are_unit_norm_and_tap_pooling_works(self) -> None:
        raw = torch.tensor([[3.0, 4.0], [6.0, 8.0]])
        key = unit_norm_key(raw)
        self.assertAlmostEqual(float(key.norm().item()), 1.0, places=6)
        self.assertEqual(key.shape, torch.Size([4]))
        tap_key = key_from_tap(torch.randn(1, 7, 40))
        self.assertEqual(tap_key.shape, torch.Size([40]))
        self.assertAlmostEqual(float(tap_key.norm().item()), 1.0, places=5)
        for bad in (torch.zeros(3), torch.tensor([float("nan")]), 5, "x"):
            with self.assertRaises(L2ForkPoolError):
                unit_norm_key(bad)
        pool = self.pool()
        fork = pool.fork_from_l2("L12/E88")
        with self.assertRaises(L2ForkPoolError):
            pool.set_key(fork.fork_id, torch.randn(3))


class CapacityTest(PoolSandbox):
    def test_lowest_score_dies_first(self) -> None:
        pool = L2ForkPool(self.dir, max_slots=3, key_dim=KEY_DIM)
        rows = self.fill(pool, 3)
        for row, score in zip(rows, (0.1, 0.9, 0.5)):
            pool.mark(row.fork_id, STATE_MATURING, score=score)
        pool.max_slots = 2
        self.assertEqual(pool._enforce_capacity(), [rows[0].fork_id])
        alive = {row.fork_id for row in pool.list_track(TRACK_MODALITY_GEN)}
        self.assertEqual(alive, {rows[1].fork_id, rows[2].fork_id})
        self.assertIn(rows[0].fork_id, [row["fork_id"] for row in pool.stats()["pruned"]])

    def test_long_unused_dies_before_recently_used(self) -> None:
        pool = L2ForkPool(self.dir, max_slots=3, key_dim=KEY_DIM)
        old = pool.fork_from_l2("L1/E1")
        pool.mark(old.fork_id, STATE_MATURING, score=0.5)
        pool.bump_turn(step=10)
        mid = pool.fork_from_l2("L2/E2")
        pool.mark(mid.fork_id, STATE_MATURING, score=0.5)
        pool.bump_turn(step=10)
        fresh = pool.fork_from_l2("L3/E3")
        pool.mark(fresh.fork_id, STATE_MATURING, score=0.5)
        self.assertEqual(len(pool), 3)
        pool.max_slots = 2
        self.assertEqual(pool._enforce_capacity(), [old.fork_id])
        alive = {row.fork_id for row in pool.list_track(TRACK_MODALITY_GEN)}
        self.assertEqual(alive, {mid.fork_id, fresh.fork_id})
        # activity buys a fork its slot back
        pool.touch(mid.fork_id, steps=4)
        self.assertEqual(pool.get(mid.fork_id).steps, 4)
        self.assertEqual(pool.get(mid.fork_id).last_used_turn, pool.turn)

    def test_a_newcomer_dies_before_a_proven_fork(self) -> None:
        pool = L2ForkPool(self.dir, max_slots=2, key_dim=KEY_DIM)
        strong = pool.fork_from_l2("L1/E1")
        pool.mark(strong.fork_id, STATE_MATURING)
        pool.mark(strong.fork_id, STATE_GATED_ACTIVE, score=0.99)
        weak = pool.fork_from_l2("L2/E2")
        pool.mark(weak.fork_id, STATE_MATURING, score=0.01)
        extra = pool.fork_from_l2("L3/E3")
        alive = {row.fork_id for row in pool.list_track(TRACK_MODALITY_GEN)}
        self.assertEqual(alive, {strong.fork_id, weak.fork_id})
        self.assertEqual(len(pool), 2)
        self.assertEqual(pool.stats()["evictions"], 1)
        # the newcomer was dropped, so it holds no ledger row at all
        self.assertIsNone(pool.get(extra.fork_id))
        # its pruned summary is what the gate keeps for forensics
        pruned = pool.stats()["pruned"]
        self.assertEqual([row["fork_id"] for row in pruned], [extra.fork_id])
        self.assertEqual(pruned[0]["reason"], "over capacity")

    def test_gated_forks_are_dropped_by_score_when_nothing_immature_is_left(self) -> None:
        pool = L2ForkPool(self.dir, max_slots=3, key_dim=KEY_DIM)
        rows = []
        for index in range(3):
            row = pool.fork_from_l2(f"L{index + 1}/E{index + 1}")
            pool.mark(row.fork_id, STATE_MATURING)
            pool.mark(row.fork_id, STATE_GATED_ACTIVE, score=0.9 - index * 0.1)
            rows.append(row)
        self.assertEqual(len(pool), 3)
        # an added immature fork loses before a mature one, always
        self.assertIsNone(pool.get(pool.fork_from_l2("L4/E4").fork_id))
        # only a cap that shrinks underneath them reaches a gated fork
        pool.save()
        again = L2ForkPool.load(self.dir, max_slots=1)
        alive = {row.fork_id for row in again.list_track(TRACK_MODALITY_GEN)}
        self.assertEqual(alive, {rows[0].fork_id}, "the best-scoring gated fork survives")
        self.assertEqual(again.stats()["evictions"], 3)

    def test_archive_frees_a_slot_and_prune_deletes_the_weight_file(self) -> None:
        pool = L2ForkPool(self.dir, max_slots=1, key_dim=KEY_DIM)
        first = pool.fork_from_l2("L1/E1")
        pool.put_weights(first.fork_id, {"delta": torch.zeros(4, 4)})
        weight_file = pool.weights_path(first.fork_id)
        self.assertTrue(weight_file.is_file())
        pool.archive(first.fork_id)
        self.assertEqual(pool.get(first.fork_id).state, STATE_ARCHIVED)
        self.assertEqual(len(pool), 0, "an archived fork holds no slot")
        self.assertTrue(weight_file.is_file(), "archived weights stay on disk")
        second = pool.fork_from_l2("L2/E2")
        self.assertEqual(len(pool), 1)
        self.assertTrue(weight_file.is_file())
        summary = pool.prune(first.fork_id, note="manual")
        self.assertFalse(weight_file.is_file(), "pruning deletes the weight file")
        self.assertEqual(summary["state"], STATE_PRUNED)
        self.assertEqual(summary["pruned_reason"], "manual")

    def test_put_weights_needs_a_state_dir_and_tensors(self) -> None:
        pool = L2ForkPool(None, max_slots=2, key_dim=KEY_DIM)
        with self.assertRaises(L2ForkPoolError):
            pool.weights_path("F00001")
        ram = self.pool()
        fork = ram.fork_from_l2("L1/E1")
        self.assertEqual(ram.get_weights(fork.fork_id), {})
        with self.assertRaises(L2ForkPoolError):
            ram.put_weights(fork.fork_id, {})
        ram.put_weights(fork.fork_id, {"delta": torch.ones(3, 2, dtype=torch.bfloat16)})
        back = ram.get_weights(fork.fork_id)
        self.assertEqual(set(back), {"delta"})
        self.assertEqual(back["delta"].dtype, torch.bfloat16)
        self.assertTrue(bool((back["delta"] == 1).all()))
        ram_dir = ram.dir
        ram.prune(fork.fork_id)
        self.assertFalse(any(p.name.startswith("fork_") for p in ram_dir.iterdir()))

    def test_an_indexed_but_missing_weight_file_is_an_error(self) -> None:
        pool = self.pool()
        fork = pool.fork_from_l2("L1/E1")
        pool.put_weights(fork.fork_id, {"delta": torch.ones(2, 2)})
        pool.weights_path(fork.fork_id).unlink()
        with self.assertRaises(L2ForkPoolError) as caught:
            pool.get_weights(fork.fork_id)
        self.assertIn("that file is gone", str(caught.exception))


class PersistenceTest(PoolSandbox):
    def test_save_load_reproduces_everything(self) -> None:
        pool = L2ForkPool(self.dir, max_slots=4, key_dim=KEY_DIM)
        gen = pool.fork_from_l2("L12/E88", prefill_weight=0.4)
        lin = pool.fork_from_l2("region/read-back-2", track=TRACK_LINGUISTIC_RW, l1_promoted=False)
        pool.set_key(gen.fork_id, probe(7))
        pool.set_key(lin.fork_id, probe(11))
        pool.put_weights(gen.fork_id, {"a": torch.arange(6, dtype=torch.float32).reshape(2, 3)})
        pool.mark(gen.fork_id, STATE_MATURING, steps=12)
        pool.mark(gen.fork_id, STATE_GATED_ACTIVE, score=0.91, score_pooled=0.88, note="cos ok")
        pool.bump_turn(step=3)
        dead = pool.fork_from_l2("L5/E5")
        pool.prune(dead.fork_id, note="by hand")
        written = pool.save()
        self.assertEqual(written, self.dir / POOL_MANIFEST_FILENAME)
        self.assertTrue((self.dir / POOL_KEY_FILENAME).is_file())

        again = L2ForkPool.load(self.dir, max_slots=4)
        self.assertEqual(again.max_slots, 4)
        self.assertEqual(again.key_dim, KEY_DIM)
        self.assertEqual(again.turn, pool.turn)
        self.assertEqual(again.evictions, pool.evictions)
        left, right = pool.get(gen.fork_id).as_dict(), again.get(gen.fork_id).as_dict()
        self.assertEqual(left, right)
        self.assertEqual(pool.get(lin.fork_id).as_dict(), again.get(lin.fork_id).as_dict())
        self.assertTrue(torch.allclose(pool.key_for(gen.fork_id), again.key_for(gen.fork_id)))
        stored = again.get_weights(gen.fork_id)["a"]
        self.assertTrue(bool((stored == torch.arange(6, dtype=torch.float32).reshape(2, 3)).all()))
        self.assertEqual([row["fork_id"] for row in again.stats()["pruned"]], [dead.fork_id])
        # the reloaded pool still finds its gated domain
        sim, hit = again.find_active(probe(7), threshold=0.9)
        self.assertEqual(hit.fork_id, gen.fork_id)

    def test_load_of_a_shrunken_cap_trims_and_bad_format_is_refused(self) -> None:
        pool = L2ForkPool(self.dir, max_slots=4, key_dim=KEY_DIM)
        rows = self.fill(pool, 4)
        for row in rows:
            pool.mark(row.fork_id, STATE_MATURING, score=float(row.fork_id[1:]) / 100.0)
        pool.save()
        again = L2ForkPool.load(self.dir, max_slots=2)
        self.assertEqual(len(again), 2)
        self.assertEqual(again.max_slots, 2)
        manifest = self.dir / POOL_MANIFEST_FILENAME
        blob = json.loads(manifest.read_text(encoding="utf-8"))
        self.assertEqual(blob["format"], POOL_FORMAT)
        blob["format"] = "xmoe.l2_fork_pool.99"
        manifest.write_text(json.dumps(blob), encoding="utf-8")
        with self.assertRaises(L2ForkPoolError):
            L2ForkPool.load(self.dir)
        manifest.write_text("{not json", encoding="utf-8")
        with self.assertRaises(L2ForkPoolError):
            L2ForkPool.load(self.dir)

    def test_load_without_a_manifest_is_a_fresh_pool(self) -> None:
        pool = L2ForkPool.load(self.dir / "nothing", max_slots=3)
        self.assertEqual(len(pool), 0)
        self.assertEqual(pool.turn, 0)
        self.assertEqual(pool.max_slots, 3)
        self.assertEqual(pool.stats()["evictions"], 0)
        self.assertIsNone(L2ForkPool(None).manifest_path)


class TempResidueTest(PoolSandbox):
    def test_no_staging_files_are_left_behind(self) -> None:
        pool = L2ForkPool(self.dir, max_slots=2, key_dim=KEY_DIM)
        fork = pool.fork_from_l2("L1/E1")
        pool.set_key(fork.fork_id, probe(1))
        pool.put_weights(fork.fork_id, {"w": torch.ones(2, 2)})
        pool.mark(fork.fork_id, STATE_MATURING)
        pool.save()
        leftovers = [p.name for p in self.dir.iterdir() if p.name.startswith(".")]
        self.assertEqual(leftovers, [])
