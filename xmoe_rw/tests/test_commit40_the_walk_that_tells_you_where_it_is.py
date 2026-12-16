"""Say where the walk is while it is walking, and hand back the slots it is done with.

Three questions a turn could not answer from outside before this commit:

* **is the learner moving, or is it stuck?**  Maturation kept its numbers in a
  status dict only its own caller could read, so a turn that was teaching
  quietly looked exactly like a turn that had hung.  Every transition now leaves
  one flat line -- ``[xmoe] jit: phase=... event=... elapsed_s=...`` and the
  counters -- on stderr, on the worker's NDJSON channel and in
  ``eval_trace.jsonl``.  All three come out of one sanitized row, so what the
  operator watched live is the same evidence the paper quotes afterwards.
* **which bridge did an unknown model get solved to?**  A contract that
  synthesized, hit a cache or refused left nothing behind, so a rerun could not
  say why one turn spent seconds reasoning and the next spent none.
* **can the tier hand back only what a turn is finished with?**  ``promote`` put
  the demoted bytes back byte for byte even when the next chapter would never
  read them again; and a tier that has never heard the word ``mode`` must not be
  stranded by a caller that has.

Because the line is an operator's only window into a running turn, its hygiene
is part of the contract rather than a courtesy: no path, no prompt, no foreign
alphabet, numbers and base names only -- and a channel that raises, a stream
that is closed or a read-only state dir costs the announcement, never the walk.
The chunk boundary, not every step, is what gets shouted.
"""

from __future__ import annotations

import contextlib
import io
import re
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional

ROOT = Path(__file__).resolve().parents[1]
for _candidate in (ROOT / "src", ROOT / "tools", ROOT / "tests"):
    if str(_candidate) not in sys.path:
        sys.path.insert(0, str(_candidate))

from test_commit40_the_first_picture_drawn_from_the_walk import knob_free
from test_commit40_the_header_that_answers_before_the_weights import (
    IMAGE_NAME,
    build_tree,
    good_contract_llm,
)
from test_jit_background_evolve import BackgroundTestCase, bg_config
from test_jit_synthesis_session import tap, tiny_unet_loader
from test_l2_tier_lease import BASE, ScriptedTransport, resp
from xmoe_rw import eval_trace as T
from xmoe_rw import header_catalog as HC
from xmoe_rw import llm_client
from xmoe_rw import modality_contract as MC
from xmoe_rw.jit_synthesis import BG_CHUNK_STEPS, JitSynthesisSession

#: every progress line opens the same three fields, in the same order
LINE_SHAPE = re.compile(r"^\[xmoe\] jit: phase=\S+ event=\S+ elapsed_s=\S+")

#: one flat ``key=value`` pair, with a quoted value allowed to hold a space
PAIR_RX = re.compile(r"([A-Za-z0-9_]+)=(\"[^\"]*\"|[^ \t]+)")

#: words that belong to the fixture prompts and to nothing a walk should print
PROMPT_WORDS = ("fox", "dusk", "tin roof", "lighthouse", "blurry")

PROMOTE_ROUTE = "/v1/l2/promote"


def lines_of(text: str) -> List[str]:
    return [row for row in text.splitlines() if row.startswith(T.PROGRESS_PREFIX)]


def fields_of(line: str) -> Dict[str, str]:
    out: Dict[str, str] = {}
    for key, value in PAIR_RX.findall(line):
        out[key] = value[1:-1] if value.startswith('"') else value
    return out


class WalkProgressTest(BackgroundTestCase):
    """One walk, announced at its edges, three ways, and publishable."""

    CHUNKS = 3

    def setUp(self) -> None:
        knob_free(self)

    def walked(self, sink: Optional[Any] = None) -> Dict[str, Any]:
        """Turn one plus a capped maturation walk, capturing every copy."""
        tmp = self.state_dir()
        rows: List[Dict[str, Any]] = []
        session = JitSynthesisSession(
            bg_config(tmp, bg_evolve_max_steps=self.CHUNKS * BG_CHUNK_STEPS),
            unet_loader=tiny_unet_loader,
            progress_sink=sink if sink is not None else rows.append,
        )
        buf = io.StringIO()
        with contextlib.redirect_stderr(buf):
            report = self.draw_one(session)
            status = session.start_background_evolve(threaded=False)
        return {
            "dir": tmp,
            "rows": rows,
            "lines": lines_of(buf.getvalue()),
            "status": status,
            "session": session,
            "report": report,
        }

    def test_every_transition_is_said_on_the_channel_and_on_the_paper_too(self) -> None:
        run = self.walked()
        lines, rows = run["lines"], run["rows"]
        self.assertGreater(len(lines), 0, "the walk left the operator with nothing")
        paper = T.events_from_file(T.default_trace_path(run["dir"]))
        self.assertEqual(
            len(lines), len(rows),
            msg="what the operator saw and what the channel carried must be the same rows",
        )
        self.assertEqual(
            len(lines), len(paper),
            msg="what the channel carried must be exactly what the paper holds",
        )
        for index, row in enumerate(rows):
            self.assertEqual(T.progress_line(row), lines[index])
            self.assertEqual("progress", row.get("event"))
            self.assertTrue(str(row.get("phase") or ""))
            self.assertTrue(str(row.get("kind") or ""))
            self.assertIsInstance(row.get("elapsed_s"), (int, float))
        # the paper and the line agree on the order of the walk itself
        self.assertEqual(
            [(str(row["phase"]), str(row["kind"])) for row in rows],
            [(str(row.get("phase") or ""), str(row.get("kind") or "")) for row in paper],
        )

    def test_a_progress_line_leads_with_the_three_words_a_log_is_grepped_for(self) -> None:
        run = self.walked()
        previous = -1.0
        for line in run["lines"]:
            self.assertTrue(LINE_SHAPE.match(line), msg=line)
            given = fields_of(line)
            self.assertTrue(given["phase"], msg=line)
            self.assertTrue(given["event"], msg=line)
            elapsed = float(given["elapsed_s"])
            self.assertGreaterEqual(elapsed, 0.0)
            self.assertGreaterEqual(elapsed, previous, "the clock never runs backwards")
            previous = elapsed
        kinds = {fields_of(line)["event"] for line in run["lines"]}
        for expected in ("collected", "retrieval", "chunk", "cutoff"):
            self.assertIn(expected, kinds, msg=f"{expected} is a transition, not a step")

    def test_the_walk_never_lets_a_path_a_prompt_or_a_stranger_alphabet_out(self) -> None:
        run = self.walked()
        self.assertGreater(len(run["lines"]), 0)
        for line in run["lines"]:
            self.assertTrue(line.isascii(), msg=line)
            self.assertNotIn("/", line, msg="a location is not telemetry: " + line)
            self.assertNotIn("\\", line, msg=line)
            for word in PROMPT_WORDS:
                self.assertNotIn(word, line, msg="a prompt is not telemetry: " + line)
            self.assertNotIn(str(run["dir"]), line)
            self.assertNotIn(str(Path(__file__)), line)

    def test_the_walk_shouts_at_chunk_edges_and_not_at_every_step(self) -> None:
        run = self.walked()
        steps = int(run["status"]["steps"])
        self.assertEqual(self.CHUNKS * BG_CHUNK_STEPS, steps)
        chunks = [row for row in run["rows"] if str(row.get("kind")) == "chunk"]
        self.assertEqual(self.CHUNKS, len(chunks), "one shout per chunk, none per step")
        self.assertLess(len(chunks), steps)
        self.assertEqual(list(range(1, self.CHUNKS + 1)), [int(row["chunks"]) for row in chunks])
        self.assertEqual(
            [steps], [int(row["step"]) for row in chunks[-1:]],
            msg="the last shout carries the last step, not the first",
        )
        for row in chunks:
            for key in ("loss", "cos_cond", "cos_pooled", "device"):
                self.assertIn(key, row, msg="a chunk edge without its numbers proves nothing")
        tail = [str(row.get("kind")) for row in run["rows"]]
        self.assertEqual("cutoff", tail[-1], "the walk closes by saying why it stopped")
        self.assertIn("max_steps", tail)

    def test_a_channel_that_raises_costs_the_copy_not_the_walk(self) -> None:
        def boom(row: Mapping[str, Any]) -> None:
            raise RuntimeError("the channel is closed")

        run = self.walked(sink=boom)
        self.assertEqual(self.CHUNKS * BG_CHUNK_STEPS, int(run["status"]["steps"]))
        self.assertGreaterEqual(
            len(run["lines"]), self.CHUNKS + 1, "stderr carried the walk anyway"
        )
        paper = T.events_from_file(T.default_trace_path(run["dir"]))
        self.assertEqual(len(run["lines"]), len(paper))


class ContractAnnouncementTest(unittest.TestCase):
    """Which bridge an unknown model solved to is a thing the log must say."""

    def setUp(self) -> None:
        root = Path(tempfile.mkdtemp(prefix="xmoe-c40-walk-contract-"))
        self.addCleanup(shutil.rmtree, root, True)
        self.root = root
        self.files = build_tree(root)

    def solved_loudly(self, header: Any, state: Path, **kw: Any) -> Dict[str, Any]:
        buf = io.StringIO()
        rows: List[Dict[str, Any]] = []
        tracer = T.EvalTracer(state / "trail")
        solved = MC.solve_contract(
            header, state, progress=rows.append, trail=tracer, stream=buf, **kw
        )
        return {
            "solved": solved,
            "lines": lines_of(buf.getvalue()),
            "rows": rows,
            "paper": T.events_from_file(T.default_trace_path(state / "trail")),
        }

    def test_a_bridge_that_was_just_written_says_so_once(self) -> None:
        state = self.root / "state"
        run = self.solved_loudly(
            MC.header_for_bridge(self.files["image"]),
            state,
            mode=MC.MODE_AUTO,
            intent={"modality": "image", "task": "draft"},
            llm_fn=good_contract_llm,
        )
        row = run["solved"]["row"]
        self.assertEqual(1, len(run["lines"]), msg=run["lines"])
        given = fields_of(run["lines"][0])
        self.assertEqual(MC.CONTRACT_PHASE, given["phase"])
        self.assertEqual(MC.SOURCE_SYNTHESIZED, given["event"])
        self.assertEqual(Path(IMAGE_NAME).stem, given["model_base"])
        self.assertEqual(MC.SOURCE_SYNTHESIZED, given["adapter_source"])
        self.assertEqual("true", given["verified"])
        self.assertEqual("0", given["repair_rounds"])
        self.assertEqual("1", given["llm_calls"])
        self.assertEqual(str(row["fingerprint"]), given["fingerprint"])
        self.assertGreaterEqual(float(given["elapsed_s"]), 0.0)
        self.assertTrue(run["lines"][0].isascii())
        self.assertNotIn("/", run["lines"][0])
        self.assertNotIn(str(self.root), run["lines"][0])
        # the same row on the caller's own channel and on the paper
        self.assertEqual(1, len(run["rows"]))
        sent = run["rows"][0]
        self.assertEqual(MC.CONTRACT_PHASE, sent["phase"])
        self.assertEqual(MC.SOURCE_SYNTHESIZED, sent["kind"])
        self.assertEqual(Path(IMAGE_NAME).stem, sent["model_base"])
        self.assertIs(True, sent["verified"])
        self.assertEqual(1, len(run["paper"]))
        self.assertEqual(str(row["fingerprint"]), run["paper"][0]["fingerprint"])

    def test_the_second_look_says_cache_and_costs_no_reasoning(self) -> None:
        header = MC.header_for_bridge(self.files["image"])
        state = self.root / "state"
        intent = {"modality": "image", "task": "draft"}
        first = self.solved_loudly(header, state, mode=MC.MODE_AUTO, intent=intent,
                                   llm_fn=good_contract_llm)
        again = self.solved_loudly(header, state, mode=MC.MODE_AUTO, intent=intent)
        self.assertEqual(MC.SOURCE_SYNTHESIZED, fields_of(first["lines"][0])["event"])
        self.assertEqual(1, len(again["lines"]), "a cached answer is still worth one line")
        given = fields_of(again["lines"][0])
        self.assertEqual(MC.SOURCE_CACHE, given["event"])
        self.assertEqual(MC.SOURCE_CACHE, given["adapter_source"])
        self.assertEqual("0", given["llm_calls"])
        self.assertEqual(
            fields_of(first["lines"][0])["fingerprint"], given["fingerprint"],
            "the fingerprint is what found the cached bridge",
        )
        self.assertEqual(0, int(again["solved"]["row"]["llm_calls"]))

    def test_a_refusal_is_announced_as_a_refusal(self) -> None:
        header = {"format": HC.FORMAT_GGUF, "n_tensors": 0}
        run = self.solved_loudly(header, self.root / "state", mode=MC.MODE_AUTO)
        self.assertIsNone(run["solved"]["handle"])
        self.assertEqual(1, len(run["lines"]), "silence is how a refusal used to look")
        given = fields_of(run["lines"][0])
        self.assertEqual("refused", given["event"])
        self.assertEqual("false", given["verified"])
        self.assertNotIn("model_base", given)
        self.assertTrue(run["lines"][0].isascii())
        self.assertNotIn("/", run["lines"][0])
        if "error" in given:
            self.assertLessEqual(len(given["error"]), T.MAX_STR_LEN)
        self.assertIs(False, run["rows"][0]["verified"])

    def test_a_turn_that_asked_for_no_bridge_says_nothing(self) -> None:
        run = self.solved_loudly(
            MC.header_for_bridge(self.files["image"]),
            self.root / "state",
            mode=MC.MODE_OFF,
            llm_fn=good_contract_llm,
        )
        self.assertIsNone(run["solved"]["handle"])
        self.assertEqual([], run["lines"], msg="nothing was asked, so nothing is claimed")
        self.assertEqual([], run["rows"])
        self.assertEqual([], run["paper"])


class HandbackModeTest(unittest.TestCase):
    """``promote`` may hand back empty slots, and an older tier is never stranded."""

    def test_handing_back_empty_asks_the_tier_for_the_mode_it_understands(self) -> None:
        busy = ScriptedTransport({PROMOTE_ROUTE: [resp("active", 2100.0, banks_demoted=6)]})
        out = llm_client.l2_promote(BASE, mode="empty", attempts=1, transport=busy)
        self.assertTrue(out["ok"], msg=out)
        self.assertEqual([PROMOTE_ROUTE], busy.routes)
        self.assertEqual("empty", busy.calls[0]["payload"]["mode"])
        self.assertEqual("empty", out["mode_requested"])
        self.assertIs(False, out["mode_fallback"])
        self.assertEqual(1, int(out["attempt_count"]))

    def test_a_tier_that_never_heard_the_word_is_asked_once_more_without_it(self) -> None:
        self.assertIn(501, llm_client._HANDBACK_REFUSAL_STATUSES)
        busy = ScriptedTransport({
            PROMOTE_ROUTE: [
                resp("partial_l3", 220.0, banks_demoted=6, ok=False, status=501,
                     error="unknown mode"),
                resp("active", 2100.0, banks_demoted=0),
            ]
        })
        out = llm_client.l2_promote(BASE, mode="empty", attempts=1, transport=busy)
        self.assertTrue(out["ok"], msg="an old engine must still get its banks back")
        self.assertEqual(2, len(busy.calls))
        self.assertNotIn("mode", busy.calls[1]["payload"])
        self.assertIs(True, out["mode_fallback"])
        self.assertEqual(2, int(out["attempt_count"]))
        self.assertEqual("empty", out["attempts"][0]["mode"])
        self.assertEqual("", out["attempts"][1]["mode"])

    def test_a_call_that_never_mentioned_a_mode_sends_no_mode(self) -> None:
        busy = ScriptedTransport({PROMOTE_ROUTE: [resp("active", 2100.0)]})
        out = llm_client.l2_promote(BASE, attempts=1, transport=busy)
        self.assertTrue(out["ok"], msg=out)
        self.assertNotIn("mode", busy.calls[0]["payload"], "the round trip of old is unchanged")
        self.assertEqual("", out["mode_requested"])
        self.assertIs(False, out["mode_fallback"])

    def test_the_status_view_carries_the_free_slots_and_the_rows_still_parked(self) -> None:
        view = llm_client._status_view(
            {"state": "partial_l3", "tier_free_mib": 2100.0, "slots_free": 18, "park_rows": 12}
        )
        self.assertEqual(18, view["slots_free"])
        self.assertEqual(12, view["park_rows"])
        plain = llm_client._status_view({"state": "active", "tier_free_mib": 2100.0})
        self.assertIsNone(plain["slots_free"])
        self.assertIsNone(plain["park_rows"])


class AnnounceHygieneTest(unittest.TestCase):
    """The line is the contract: three copies, one gate, and it never raises."""

    def state_dir(self) -> Path:
        root = Path(tempfile.mkdtemp(prefix="xmoe-c40-announce-"))
        self.addCleanup(shutil.rmtree, root, True)
        return root

    def test_one_row_reaches_the_stream_the_channel_and_the_trail(self) -> None:
        buf = io.StringIO()
        rows: List[Dict[str, Any]] = []
        tracer = T.EvalTracer(self.state_dir())
        said = T.announce(
            phase="bg_evolve", kind="chunk", elapsed_s=1.5, step=8, cos_cond=0.41,
            stream=buf, sink=rows.append, trail=tracer,
        )
        self.assertEqual(T.progress_line(said) + "\n", buf.getvalue())
        self.assertEqual([said], rows)
        paper = T.events_from_file(tracer.path)
        self.assertEqual(1, len(paper))
        self.assertEqual("chunk", paper[0]["event"])
        self.assertEqual("bg_evolve", paper[0]["phase"])
        self.assertEqual(8, paper[0]["step"])
        self.assertGreaterEqual(float(paper[0]["elapsed_s"]), 0.0)

    def test_a_long_sentence_a_path_or_a_stranger_alphabet_costs_itself_a_slot(self) -> None:
        tmp = self.state_dir()
        buf = io.StringIO()
        said = T.announce(
            phase="seed", kind="collected", elapsed_s=0.25, step=3,
            note="a red fox at dusk on a tin roof with a lighthouse behind it",
            bank=str(tmp / "fork_keys.safetensors"),
            name="\u91ce\u826f\u72d0",
            nested={"inner": "x" * (T.MAX_STR_LEN + 1)},
            stream=buf,
        )
        line = buf.getvalue().strip()
        self.assertIn("step=3", line)
        self.assertTrue(line.isascii(), msg=line)
        self.assertNotIn("/", line, msg=line)
        for word in PROMPT_WORDS:
            self.assertNotIn(word, line, msg=line)
        stranger = T.announce(
            phase="seed", kind="collected", step=4, name="\u91ce\u826f\u72d0",
            stream=io.StringIO(),
        )
        self.assertNotIn("name", stranger, "a foreign alphabet costs itself the slot")
        for key in ("note", "bank", "name", "nested"):
            self.assertNotIn(key, fields_of(line), msg=line)
            self.assertNotIn(key, said, msg=f"{key} did not survive the gate")

    def test_a_channel_that_raises_or_a_stream_that_is_closed_still_leaves_the_line(self) -> None:
        class Deaf:
            def write(self, text: str) -> int:
                raise ValueError("I/O on closed stream")

        rows: List[Dict[str, Any]] = []

        def boom(row: Mapping[str, Any]) -> None:
            raise RuntimeError("gone")

        said = T.announce(phase="eval", kind="retrieval", elapsed_s=0.5,
                          n_teacher_prompts=2, stream=Deaf(), sink=boom)
        self.assertEqual("eval", said["phase"])
        self.assertEqual(2, said["n_teacher_prompts"])
        self.assertEqual([], rows)
        buf = io.StringIO()
        again = T.announce(phase="eval", kind="retrieval", elapsed_s=0.5, sink=boom, stream=buf)
        self.assertEqual(T.progress_line(again) + "\n", buf.getvalue())

    def test_a_phase_that_is_not_a_label_leaves_its_slot_empty(self) -> None:
        tmp = self.state_dir()
        buf = io.StringIO()
        said = T.announce(phase=str(tmp / "bg"), kind="chunk", step=1, stream=buf)
        line = buf.getvalue().strip()
        self.assertEqual('[xmoe] jit: phase="" event=chunk elapsed_s=0 step=1', line)
        self.assertEqual("", said["phase"])
        self.assertEqual(0.0, said["elapsed_s"])


if __name__ == "__main__":
    unittest.main()
