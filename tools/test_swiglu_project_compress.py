"""Step 8z Phase O3-B: folding a guest expert into the mother ship's shape, and what must refuse.

Three questions, because a fold that only answers shapes is not a fold:

  * does the algebra hold?  the folded ``gate`` must answer an anchor activation with what the guest would have
    answered the activation the fitted projection predicts -- checked against the tap states, not against the code
    that produced the numbers;
  * does one SwiGLU channel move as one channel?  ``gate`` row, ``up`` row and ``down`` column share an index, always
    ascending, always the same answer for the same bytes;
  * does the guard actually refuse?  a NaN, a wrong width, a zero row among the SELECTED channels, or a guest whose
    three matrices disagree on the FF axis has to end the run with a refusal, not a silently resized matrix.

Small anchors on purpose (64 / 32): the numbers being graded are relationships, and a relationship is the same at
64 wide.  The real 2560 / 640 fold is measured against a real teacher slice in `logs/work.log`, not here.
"""
import os
import shutil
import sys
import tempfile
import unittest

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import swiglu_project_compress as S       # noqa: E402

_SCRATCH = []


def guest(src_embd=96, src_ff=48, src_dn_out=96, seed=11):
    """A dense guest expert with a per-channel energy spread, so a selection has something to rank."""
    rng = np.random.default_rng(seed)
    gain = (np.arange(src_ff, dtype=np.float32) + 1.0)[:, None]
    return (rng.normal(0, 1, (src_ff, src_embd)).astype(np.float32) * gain,
            rng.normal(0, 1, (src_ff, src_embd)).astype(np.float32) * gain,
            rng.normal(0, 1, (src_dn_out, src_ff)).astype(np.float32) * (gain.T * 0.5 + 1.0))


def tap_window(src_embd=96, anchor_dim=64, src_dn_out=96, rows=400, seed=17):
    """States both models were shown, built so the projections ARE recoverable: no noise, exact linear maps."""
    rng = np.random.default_rng(seed)
    pre = rng.normal(0, 1, (rows, anchor_dim)).astype(np.float32)
    post = rng.normal(0, 1, (rows, anchor_dim)).astype(np.float32)
    map_pre = rng.normal(0, 1, (anchor_dim, src_embd)).astype(np.float32)
    map_post = rng.normal(0, 1, (anchor_dim, src_dn_out)).astype(np.float32)
    taps = {"anchor_pre": pre, "src_pre": pre @ map_pre, "anchor_post": post, "src_post": post @ map_post}
    return taps, map_pre, map_post


class TheGuard(unittest.TestCase):
    def setUp(self):
        g, u, d = guest(src_embd=32, src_ff=16, src_dn_out=32)
        self.gate, self.up, self.down = g, u, d

    def test_it_answers_the_facts_a_bake_needs(self):
        facts = S.check_anchor_geometry(self.gate, self.up, self.down, anchor_dim=32, anchor_ff=16)
        self.assertTrue(facts["ok"])
        self.assertEqual(facts["shapes"]["gate"], [16, 32])
        self.assertEqual(facts["shapes"]["down"], [32, 16])
        self.assertEqual(facts["live_rows"], 16)
        for name in ("gate", "up", "down"):
            self.assertGreater(facts["%s_frobenius" % name], 0.0)

    def _refuses(self, want, *args, **kw):
        with self.assertRaises(S.SwiGluError) as caught:
            S.check_anchor_geometry(*args, **kw)
        self.assertIn(want, str(caught.exception))

    def test_a_wrong_width_is_a_refusal(self):
        wrong = np.vstack([self.gate, np.ones((1, 32), dtype=np.float32)])
        self._refuses("needs (16, 32)", wrong, self.up, self.down, anchor_dim=32, anchor_ff=16)

    def test_a_nan_is_a_refusal_not_a_bake(self):
        poisoned = self.gate.copy()
        poisoned[3, 4] = np.float32("nan")
        self._refuses("not finite", poisoned, self.up, self.down, anchor_dim=32, anchor_ff=16)

    def test_a_zero_matrix_is_a_refusal(self):
        self._refuses("all zeros", np.zeros_like(self.gate), self.up, self.down, anchor_dim=32, anchor_ff=16)

    def test_a_zero_SELECTED_row_is_a_refusal_but_a_padding_tail_is_not(self):
        half = self.gate.copy()
        half[2] = 0.0
        # selected (inside live_rows) -> refused
        self._refuses("selected rows at exactly zero", half, self.up, self.down, anchor_dim=32, anchor_ff=16)
        # the same zero row sitting in the padding tail -> allowed, that is what a short guest leaves
        short = np.zeros((16, 32), dtype=np.float32)
        short[:8] = self.gate[:8]
        short_d = np.zeros((32, 16), dtype=np.float32)
        short_d[:, :8] = self.down[:, :8]
        facts = S.check_anchor_geometry(short, short, short_d, anchor_dim=32, anchor_ff=16, padding_rows=8)
        self.assertTrue(facts["ok"])
        self.assertEqual(facts["live_rows"], 8)

    def test_down_moving_on_its_own_index_is_a_refusal(self):
        skewed = self.down.copy()
        skewed[:, 5] = 0.0
        self._refuses("did not move on one index", self.gate, self.up, skewed, anchor_dim=32, anchor_ff=16)

    def test_a_dimension_that_is_not_positive_refuses_before_anything_else(self):
        self._refuses("not", self.gate, self.up, self.down, anchor_dim=0, anchor_ff=16)


class SelectingTheChannels(unittest.TestCase):
    def test_one_index_moves_all_three_and_is_ascending(self):
        g, u, d = guest(src_embd=32, src_ff=48, src_dn_out=32)
        index, facts = S.select_ff_channels(g, u, d, 16)
        self.assertEqual(index.size, 16)
        kept = index[index >= 0]
        self.assertEqual(kept.size, 16)
        self.assertTrue((np.diff(kept) > 0).all(), "the kept channels must stay in the guest's own order")
        self.assertEqual(facts["mode"], "truncate")
        self.assertEqual(facts["padding_rows"], 0)
        self.assertGreaterEqual(facts["score_min_kept"], facts["score_max_dropped"],
                                "a truncation that keeps less than it drops has selected the wrong neurons")

    def test_the_loudest_channels_survive(self):
        g, u, d = guest(src_embd=32, src_ff=48, src_dn_out=32)
        index, _ = S.select_ff_channels(g, u, d, 16)
        kept = set(int(one) for one in index[index >= 0])
        energy = np.sqrt((g * g).sum(axis=1) + (u * u).sum(axis=1)) * np.sqrt((d * d).sum(axis=0))
        loudest = set(int(one) for one in np.argsort(-energy)[:16])
        self.assertEqual(kept, loudest)

    def test_the_same_bytes_always_answer_the_same_index(self):
        g, u, d = guest(src_embd=32, src_ff=48, src_dn_out=32, seed=23)
        first, facts_a = S.select_ff_channels(g, u, d, 16)
        second, facts_b = S.select_ff_channels(g, u, d, 16)
        self.assertTrue((first == second).all())
        self.assertEqual(facts_a, facts_b)

    def test_a_short_guest_is_zero_padded_and_an_equal_guest_is_left_alone(self):
        g, u, d = guest(src_embd=32, src_ff=8, src_dn_out=32)
        index, facts = S.select_ff_channels(g, u, d, 16)
        self.assertEqual(facts["mode"], "zero_pad")
        self.assertEqual(facts["padding_rows"], 8)
        self.assertEqual(list(index[:8]), list(range(8)))
        self.assertTrue((index[8:] == -1).all())
        g2, u2, d2 = guest(src_embd=32, src_ff=16, src_dn_out=32, seed=29)
        index, facts = S.select_ff_channels(g2, u2, d2, 16)
        self.assertEqual(facts["mode"], "equal")
        self.assertEqual(list(index), list(range(16)))

    def test_an_activity_weight_moves_the_choice(self):
        g, u, d = guest(src_embd=32, src_ff=48, src_dn_out=32, seed=31)
        loud, _ = S.select_ff_channels(g, u, d, 8)
        quiet = np.ones(48, dtype=np.float32)
        quiet[loud[index_slice := slice(None)]] = 0.0     # silence exactly the channels that would be kept
        chosen, facts = S.select_ff_channels(g, u, d, 8, activity=quiet)
        self.assertTrue(facts["activity_weighted"])
        self.assertEqual(len(set(int(one) for one in chosen[chosen >= 0])
                              & set(int(one) for one in loud[loud >= 0])), 0)

    def _refuses(self, want, *args, **kw):
        with self.assertRaises(S.SwiGluError) as caught:
            S.select_ff_channels(*args, **kw)
        self.assertIn(want, str(caught.exception))

    def test_three_matrices_that_disagree_on_the_ff_axis_refuse(self):
        g, u, d = guest(src_embd=32, src_ff=48, src_dn_out=32)
        self._refuses("one SwiGLU channel", g, u[:40], d, 16)
        self._refuses("one SwiGLU channel", g, u, d[:, :40], 16)

    def test_a_nonfinite_matrix_refuses_a_selection(self):
        g, u, d = guest(src_embd=32, src_ff=48, src_dn_out=32)
        g[0, 0] = np.float32("inf")
        self._refuses("not finite", g, u, d, 16)

    def test_activity_that_does_not_match_the_guest_refuses(self):
        g, u, d = guest(src_embd=32, src_ff=48, src_dn_out=32)
        self._refuses("names 40 channels", g, u, d, 16, np.ones(40, dtype=np.float32))
        self._refuses("non-negative", g, u, d, 16, -np.ones(48, dtype=np.float32))


class TheFold(unittest.TestCase):
    def test_no_taps_the_fold_is_a_slice_of_the_guest(self):
        # with an equal FF width and an identity-width projection the fold must answer the guest's own bytes
        g, u, d = guest(src_embd=32, src_ff=16, src_dn_out=32)
        out = S.compress(g, u, d, anchor_dim=32, anchor_ff=16)
        self.assertEqual(out["facts"]["projection"]["mode"], "truncated_identity")
        self.assertTrue((out["gate"] == g).all(), "an equal-size fold must not change a byte")
        self.assertTrue((out["up"] == u).all())
        self.assertTrue((out["down"] == d).all())

    def test_the_anchor_shapes_and_the_guard_agree_on_the_result(self):
        g, u, d = guest(src_embd=96, src_ff=48, src_dn_out=96)
        out = S.compress(g, u, d, anchor_dim=64, anchor_ff=16)
        self.assertEqual(out["gate"].shape, (16, 64))
        self.assertEqual(out["up"].shape, (16, 64))
        self.assertEqual(out["down"].shape, (64, 16))
        self.assertTrue(out["facts"]["ok"])
        self.assertEqual(out["facts"]["src"], {"gu_in": 96, "ff_width": 48, "dn_out": 96})
        for name in ("gate", "up", "down"):
            self.assertTrue(np.all(np.isfinite(out[name])))
        for name in ("selection", "projection", "anchor_dim", "anchor_ff", "live_rows"):
            self.assertIn(name, out["facts"])

    def test_the_folded_gate_answers_what_the_guest_would_answer_the_fitted_input(self):
        """The algebra, graded on tap states: folded_gate @ anchor_state == guest_gate @ predicted_guest_state."""
        g, u, d = guest(src_embd=96, src_ff=48, src_dn_out=96)
        taps, map_pre, map_post = tap_window(src_embd=96, anchor_dim=64, src_dn_out=96)
        out = S.compress(g, u, d, anchor_dim=64, anchor_ff=16, taps=taps)
        self.assertEqual(out["facts"]["projection"]["mode"], "ridge_taps")
        self.assertLess(out["facts"]["projection"]["input_fit_residual"], 1e-3 * np.sqrt(400 * 96))
        self.assertLess(out["facts"]["projection"]["output_fit_residual"], 1e-3 * np.sqrt(400 * 96))
        index, _ = S.select_ff_channels(g, u, d, 16)
        picked = index[index >= 0]
        self.assertEqual(picked.size, 16)
        picked = np.sort(np.argsort(-(np.sqrt((g * g).sum(axis=1) + (u * u).sum(axis=1))
                                      * np.sqrt((d * d).sum(axis=0))))[:16])
        # gate: an anchor state reaching the folded gate must equal the guest's answer for the state P predicts
        answer_guest = taps["src_pre"] @ g[picked].T          # (T, src_ff) rows kept
        answer_anchor = taps["anchor_pre"] @ out["gate"].T    # (T, anchor_ff), padding columns are the tail
        scale = float(np.max(np.abs(answer_guest)))
        diff = float(np.max(np.abs(answer_anchor - answer_guest)))
        self.assertLess(diff / scale, 1e-4,
                        "the folded gate is not the guest's gate on the projected input (%.4g on a %.4g answer)"
                        % (diff, scale))

    def test_the_folded_down_reads_the_guest_down_through_the_fitted_output(self):
        g, u, d = guest(src_embd=96, src_ff=48, src_dn_out=96)
        taps, _, map_post = tap_window(src_embd=96, anchor_dim=64, src_dn_out=96)
        out = S.compress(g, u, d, anchor_dim=64, anchor_ff=16, taps=taps)
        index, sel = S.select_ff_channels(g, u, d, 16)
        chosen = index[index >= 0]
        vector = np.zeros(16, dtype=np.float32)
        vector[:chosen.size] = np.arange(1, chosen.size + 1, dtype=np.float32)
        in_guest_space = np.zeros(48, dtype=np.float32)
        in_guest_space[chosen] = vector[:chosen.size]
        guest_exit = d @ in_guest_space                       # what the guest's down answers, (src_dn_out,)
        _, Q, _ = S.fit_projections(src_embd=96, src_dn_out=96, anchor_dim=64, taps=taps)
        self.assertLess(float(np.max(np.abs(out["down"] @ vector - Q @ guest_exit))), 1e-4,
                        "the folded down is not the guest's exit read back through the fitted output projection")
        self.assertEqual(sel["kept"], int(chosen.size))

    def test_a_shorter_guest_lands_its_channels_at_the_head_and_pads_the_tail(self):
        g, u, d = guest(src_embd=96, src_ff=8, src_dn_out=96)
        out = S.compress(g, u, d, anchor_dim=64, anchor_ff=16)
        self.assertEqual(out["facts"]["selection"]["mode"], "zero_pad")
        self.assertEqual(out["facts"]["padding_rows"], 8)
        self.assertTrue((out["gate"][8:] == 0).all())
        self.assertTrue((out["down"][:, 8:] == 0).all())
        self.assertTrue(out["facts"]["ok"])

    def test_a_tap_window_that_does_not_determine_the_projection_refuses(self):
        # rank 1 states: with the ridge switched off the fit is not determined, and a guessed width is a wrong width
        g, u, d = guest(src_embd=96, src_ff=48, src_dn_out=96)
        taps, _, _ = tap_window(src_embd=96, anchor_dim=64, src_dn_out=96, rows=400)
        flat = dict(taps, anchor_pre=np.ones_like(taps["anchor_pre"]))
        with self.assertRaises(S.SwiGluError) as caught:
            S.compress(g, u, d, anchor_dim=64, anchor_ff=16, taps=flat, ridge=0.0)
        self.assertIn("rank", str(caught.exception))
        thin, _, _ = tap_window(src_embd=96, anchor_dim=64, src_dn_out=96, rows=8)
        with self.assertRaises(S.SwiGluError) as caught:
            S.compress(g, u, d, anchor_dim=64, anchor_ff=16, taps=thin)
        self.assertIn("cannot fit", str(caught.exception))

    def _refuses(self, want, *args, **kw):
        with self.assertRaises(S.SwiGluError) as caught:
            S.compress(*args, **kw)
        self.assertIn(want, str(caught.exception))

    def test_matrices_that_are_not_a_swiglu_triplet_refuse(self):
        g, u, d = guest(src_embd=32, src_ff=16, src_dn_out=32)
        self._refuses("one expert's gate", g.reshape(-1), u, d, anchor_dim=32, anchor_ff=16)
        self._refuses("shares its input", g, np.zeros((4, 4), dtype=np.float32), d, anchor_dim=32, anchor_ff=16)
        self._refuses("one expert's down", g, u, d.reshape(-1), anchor_dim=32, anchor_ff=16)
        self._refuses("reads 40 FF channels", g, u, np.zeros((32, 40), dtype=np.float32), anchor_dim=32, anchor_ff=16)
        self._refuses("the caller said dn_out=8", g, u, d, anchor_dim=32, anchor_ff=16, dn_out=8)

    def test_a_nan_in_a_guest_matrix_refuses_the_fold(self):
        g, u, d = guest(src_embd=32, src_ff=16, src_dn_out=32)
        u[1, 1] = np.float32("nan")
        self._refuses("not finite", g, u, d, anchor_dim=32, anchor_ff=16)


class ThroughASource(unittest.TestCase):
    """`compress_expert` against the duck type a real `ExpertSource` is: read_expert / nothing else."""

    def test_one_expert_read_and_folded(self):
        g, u, d = guest(src_embd=96, src_ff=48, src_dn_out=96)

        class Fake:
            def read_expert(self, layer, expert):
                return {"gate": g, "up": u, "down": d, "dn_out": 96, "ms": 1.25,
                        "reads": {"ffn_gate_exps": {"bytes": 100}, "ffn_down_exps": {"bytes": 50}}}

        out = S.compress_expert(Fake(), 7, 3, anchor_dim=64, anchor_ff=16)
        self.assertEqual(out["gate"].shape, (16, 64))
        self.assertEqual(out["facts"]["source"]["layer"], 7)
        self.assertEqual(out["facts"]["source"]["expert"], 3)
        self.assertEqual(out["facts"]["source"]["read_ms"], 1.25)

    def test_the_anchor_the_module_ships_is_the_anchor_the_packer_uses(self):
        import l3_cow_pack as cow
        self.assertEqual(S.ANCHOR["anchor_dim"], int(cow.MOTHER_SHIP["gu_in"]))
        self.assertEqual(S.ANCHOR["anchor_ff"], int(cow.MOTHER_SHIP["ff_width"]))
        self.assertEqual(S.ANCHOR["anchor_ff"], 640)
        self.assertEqual(S.ANCHOR["anchor_dim"], 2560)


def tearDownModule():
    for one in _SCRATCH:
        shutil.rmtree(one, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
