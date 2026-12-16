"""Who conditions a picture, which model a header names, and what a growing fork leaves in the log.

Three things decide whether a turn draws from the learned expert or from the model's own encoder, and none of them
is a default this server invented:

  * the switches.  ``use_default_encoder`` / ``apply_from_first`` are tri-state all the way from
    ``image_options`` and ``POST /v1/images/generations`` through the settings and the worker's environment, because
    "the client said nothing" and "the client said no" mean different things on the far side - xmoe_rw answers the
    first with the learned expert and the second with the model's own CLIP.  ``graduation_mode`` / ``promote_mode``
    are named words, checked against the names xmoe_rw actually has, here where a mistake names the settings.
  * the header.  A turn that named no model asks xmoe_rw's header catalogue which file on this box can do what the
    prompt asks - tensors names and dtypes only, no weights, no card.  A voice model appraises through the same call
    as an image model: an intent is a modality, a task and some words, never a branch in this file.
  * the trail.  The learner speaks NDJSON progress rows while it works; each one becomes exactly one
    ``[strata] jit: phase=... event=...`` line here, and the seed ask says both of its halves out loud.  Base names
    and numbers only - never a path, never the prompt, never a non-ascii byte.

    python -m unittest serve.test_images_jit_switches -v
"""
from __future__ import annotations

import contextlib
import io
import json
import os
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from serve import images as images_api                                        # noqa: E402
from serve.test_images_jit import install_worker, jit_cfg                     # noqa: E402

# every synthesis switch that a shell can set: a leftover name from somebody else's session must never be what a
# test read as "the settings said nothing"
SWITCH_ENV = ("XMOE_RW_USE_DEFAULT_ENCODER", "XMOE_RW_APPLY_FROM_FIRST", "XMOE_RW_GRADUATION_MODE",
              "XMOE_RW_L2_PROMOTE_MODE", "XMOE_RW_TIME_BUDGET_S", "XMOE_RW_ADAPTER_MODE",
              "XMOE_RW_DISTILL_MODE", "XMOE_RW_EVOLVE_STRATEGY", "XMOE_RW_DEMOTE_MODE",
              "XMOE_RW_DIR", "XMOE_RW_PYTHON", "XMOE_RW_STATE_DIR")


@contextlib.contextmanager
def clean_env(**over):
    """The environment of this machine with the synthesis switches taken out of it - then the few this test wants."""
    keep = {key: value for key, value in os.environ.items() if key not in SWITCH_ENV}
    keep.update({key: str(value) for key, value in over.items()})
    with mock.patch.dict(os.environ, keep, clear=True):
        yield


class Saying:
    """A stand-in for an ``ImageGen`` that only has to remember what it was told to print."""

    def __init__(self, jit=None, browser=None):
        self.lines: list = []
        self.jit = dict(jit or {})
        self.browser = browser
        self.jit_holder = None
        self.seed_ask = None

    def _say(self, text: str) -> None:
        self.lines.append(str(text))


class WhoseEncoderDraws(unittest.TestCase):
    """The switches: silence, an environment name, a settings file, a request - and who wins each time."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.d = Path(self.tmp.name)
        self.cfg = jit_cfg(self.d)

    def tearDown(self):
        self.tmp.cleanup()

    def test_silence_is_not_no(self):
        """A settings file that never heard of these switches leaves them unsaid, so xmoe_rw answers them."""
        with clean_env():
            s = images_api.jit_settings(self.cfg)
        self.assertIsNone(s["use_default_encoder"])
        self.assertIsNone(s["apply_from_first"])
        self.assertIsNone(s["graduation_mode"])
        self.assertIsNone(s["adapter_mode"])
        self.assertIsNone(s["distill_mode"])
        # the two words that do have a spelling of their own keep the historical one: the card comes back the way
        # an engine that never heard of "empty" expects, and no time budget cuts a distillation short
        self.assertEqual(s["promote_mode"], images_api.JIT_PROMOTE_RESTORE)
        self.assertEqual(s["time_budget_s"], 0.0)
        self.assertEqual(s["evolve_strategy"], images_api.JIT_STRATEGY_INLINE)

    def test_the_environment_names_the_same_switches(self):
        """The names xmoe_rw reads are the names this server reads, so a worker started by hand agrees."""
        with clean_env(XMOE_RW_USE_DEFAULT_ENCODER="1", XMOE_RW_APPLY_FROM_FIRST="false",
                       XMOE_RW_GRADUATION_MODE="ANYTIME", XMOE_RW_L2_PROMOTE_MODE="empty",
                       XMOE_RW_TIME_BUDGET_S="30"):
            s = images_api.jit_settings(self.cfg)
        self.assertIs(s["use_default_encoder"], True)
        self.assertIs(s["apply_from_first"], False)
        self.assertEqual(s["graduation_mode"], "anytime")
        self.assertEqual(s["promote_mode"], images_api.JIT_PROMOTE_EMPTY)
        self.assertEqual(s["time_budget_s"], 30.0)

    def test_the_settings_beat_the_environment(self):
        """A machine that exports a switch still loses to the images section that named the same one."""
        cfg = dict(self.cfg, xmoe_rw_use_default_encoder=False, xmoe_rw_graduation_mode="threshold")
        with clean_env(XMOE_RW_USE_DEFAULT_ENCODER="1", XMOE_RW_GRADUATION_MODE="anytime"):
            s = images_api.jit_settings(cfg)
        self.assertIs(s["use_default_encoder"], False)
        self.assertEqual(s["graduation_mode"], "threshold")

    def test_a_word_that_is_not_a_name_names_the_settings(self):
        """A typo is refused here, where it can point at the line, not three seconds later inside a torch."""
        with clean_env():
            with self.assertRaises(ValueError) as both:
                images_api.jit_settings(dict(self.cfg, xmoe_rw_graduation_mode="both"))
            self.assertIn("xmoe_rw_graduation_mode", str(both.exception))
            self.assertIn("threshold, anytime", str(both.exception))
            with self.assertRaises(ValueError) as sideways:
                images_api.jit_settings(dict(self.cfg, xmoe_rw_promote_mode="sideways"))
            self.assertIn("restore, empty", str(sideways.exception))
            with self.assertRaises(ValueError) as maybe:
                images_api.jit_settings(dict(self.cfg, xmoe_rw_apply_from_first="maybe"))
            self.assertIn("must be true or false", str(maybe.exception))

    def test_the_workers_environment_only_writes_what_was_said(self):
        """Unsaid means absent: a checkout keeps the answer it always had, and said means "1"/"0", never an empty."""
        with clean_env():
            silent = images_api.jit_settings(self.cfg)
            env = images_api.jit_env(self.cfg, silent)
            for name in ("XMOE_RW_USE_DEFAULT_ENCODER", "XMOE_RW_APPLY_FROM_FIRST", "XMOE_RW_GRADUATION_MODE",
                         "XMOE_RW_TIME_BUDGET_S", "XMOE_RW_ADAPTER_MODE", "XMOE_RW_DISTILL_MODE"):
                self.assertNotIn(name, env)
            # the one word that has a default of its own says it out loud - "restore" is exactly what an engine
            # that never heard of "empty" answers to, so the older command line is unchanged
            self.assertEqual(env["XMOE_RW_L2_PROMOTE_MODE"], images_api.JIT_PROMOTE_RESTORE)
            # xmoe_rw's own defaults would be read out of an empty string as junk, and the import root must lead
            self.assertNotEqual(env.get("XMOE_RW_USE_DEFAULT_ENCODER"), "")
            self.assertTrue(env["PYTHONPATH"].startswith(images_api.jit_src(silent)))
            loud = images_api.jit_settings(dict(
                self.cfg, xmoe_rw_use_default_encoder=True, xmoe_rw_apply_from_first=False,
                xmoe_rw_graduation_mode="anytime", xmoe_rw_promote_mode="empty", xmoe_rw_time_budget_s=30,
                xmoe_rw_adapter_mode="auto", xmoe_rw_distill_mode="require"))
            env = images_api.jit_env(self.cfg, loud)
        self.assertEqual(env["XMOE_RW_USE_DEFAULT_ENCODER"], "1")
        self.assertEqual(env["XMOE_RW_APPLY_FROM_FIRST"], "0")
        self.assertEqual(env["XMOE_RW_GRADUATION_MODE"], "anytime")
        self.assertEqual(env["XMOE_RW_L2_PROMOTE_MODE"], "empty")
        self.assertEqual(env["XMOE_RW_TIME_BUDGET_S"], "30")
        self.assertEqual(env["XMOE_RW_ADAPTER_MODE"], "auto")
        self.assertEqual(env["XMOE_RW_DISTILL_MODE"], "require")

    def test_the_request_answers_for_itself_before_the_settings(self):
        """A chat page asking for the model's own encoder is the client's business; unsaid, the key stays away."""
        with clean_env():
            s = images_api.jit_settings(dict(self.cfg, xmoe_rw_use_default_encoder=False,
                                             xmoe_rw_graduation_mode="anytime"))
            asked = images_api.jit_config(self.cfg, s, {"use_default_encoder": True})
            quiet = images_api.jit_config(self.cfg, s, {})
            direct = images_api.jit_config(dict(self.cfg, xmoe_rw_config={"promote_mode": "empty"}), s, {})
        self.assertIs(asked["use_default_encoder"], True)
        self.assertEqual(asked["graduation_mode"], "anytime")
        # what the operator named in "xmoe_rw_config" is left alone even though the settings have a default
        self.assertEqual(direct["promote_mode"], images_api.JIT_PROMOTE_EMPTY)
        # unsaid, and the worker's own default answers: no key at all, not a this-server-invented one
        self.assertNotIn("use_default_encoder", images_api.jit_config(self.cfg, images_api.jit_settings(self.cfg), {}))
        self.assertIs(quiet["use_default_encoder"], False)

    def test_the_images_endpoint_keeps_the_three_answers_apart(self):
        """absent / true / false on POST /v1/images/generations, and a 400 for a value that is none of them."""
        base = {"prompt": "a cat"}
        self.assertIsNone(images_api.parse_request(base, {})["use_default_encoder"])
        self.assertIs(images_api.parse_request(dict(base, use_default_encoder="true"), {})["use_default_encoder"],
                      True)
        self.assertIs(images_api.parse_request(dict(base, use_default_encoder=False), {})["use_default_encoder"],
                      False)
        with self.assertRaises(images_api.ImageRequestError):
            images_api.parse_request(dict(base, use_default_encoder="maybe"), {})

    def test_the_chat_page_only_forwards_what_it_actually_said(self):
        """A junk switch in "image_options" costs nothing (a chat answer is never refused over a picture field)."""
        self.assertNotIn("use_default_encoder", images_api.image_request({}, "a cat", size="1024x1024"))
        self.assertIs(images_api.image_request({"use_default_encoder": False}, "a cat",
                                               size="1024x1024")["use_default_encoder"], False)
        self.assertIs(images_api.image_request({"use_default_encoder": "true"}, "a cat",
                                               size="1024x1024")["use_default_encoder"], True)
        self.assertNotIn("use_default_encoder", images_api.image_request({"use_default_encoder": "maybe"}, "a cat",
                                                                        size="1024x1024"))

    def test_the_status_page_shows_the_switches(self):
        """An operator reading /v1/status sees which encoder path this server means and why no worker stands."""
        with clean_env(XMOE_RW_USE_DEFAULT_ENCODER="1", XMOE_RW_GRADUATION_MODE="anytime",
                       XMOE_RW_L2_PROMOTE_MODE="empty"):
            s = images_api.jit_settings(self.cfg)
        row = images_api.jit_status(Saying(jit=s), ask=0.5)
        self.assertTrue(row["ok"])
        self.assertTrue(row["enabled"])
        self.assertIs(row["use_default_encoder"], True)
        self.assertIsNone(row["apply_from_first"])
        self.assertEqual(row["graduation_mode"], "anytime")
        self.assertEqual(row["promote_mode"], images_api.JIT_PROMOTE_EMPTY)
        self.assertFalse(row["keep_open"])
        self.assertEqual(row["why"], 'evolve_strategy "inline" ends its worker with the turn')


class HeaderAppraisal(unittest.TestCase):
    """The header decides.  No weights, no card, no product names - an intent is a modality and some words."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.d = Path(self.tmp.name)
        self.cfg = jit_cfg(self.d)
        with clean_env():
            self.s = images_api.jit_settings(self.cfg)
        self.model_dir = self.d / "unmounted" / "models"
        self.found = {"ok": True, "n_rows": 3, "n_scored": 2,
                      "candidates": [{"path": str(self.model_dir / "deep-voice.gguf"),
                                      "name": "deep-voice.gguf", "score": 42}],
                      "notes": []}

    def tearDown(self):
        self.tmp.cleanup()

    def catalogue(self, found=None, raises=None, seen=None):
        """A stand-in for xmoe_rw's ``header_catalog``: it remembers what it was asked and answers with a row set."""
        def build_catalog(roots, state_dir=""):
            if seen is not None:
                seen["roots"] = list(roots)
                seen["state_dir"] = state_dir
            return {"rows": int(found.get("n_rows") if found else 0)}

        def match_models_by_header(catalog, intent, llm_fn=None, limit=5):
            if seen is not None:
                seen["intent"] = dict(intent)
                seen["limit"] = limit
                seen["llm"] = llm_fn is not None
            if raises is not None:
                raise raises
            return dict(found or self.found)

        return types.SimpleNamespace(build_catalog=build_catalog,
                                     match_models_by_header=match_models_by_header)

    def test_an_intent_is_a_modality_a_task_and_some_words(self):
        intent = images_api.jit_intent("Soft, Watercolor portrait", "Image", "ILLUSTRATION")
        self.assertEqual(intent["modality"], "image")
        self.assertEqual(intent["task"], "illustration")
        self.assertEqual(intent["hints"], ("soft", "watercolor", "portrait"))
        self.assertIsInstance(intent["hints"], tuple)
        # a repeat costs nothing, and a new modality is a new word rather than a new branch
        again = images_api.jit_intent("watercolor, soft, watercolor", "audio", "tts")
        self.assertEqual(again["hints"], ("watercolor", "soft"))
        self.assertEqual(again["modality"], "audio")

    def test_the_walkable_folders_are_the_browsers_own(self):
        """A model chosen from a header is a model a person could have picked by hand: same roots, same order."""
        browser = types.SimpleNamespace(roots={"ssd": {"path": str(self.d / "ssd")},
                                              "hdd": {"path": "   "},
                                              "gone": None,
                                              "odd": "not a folder record"},)
        s = dict(self.s, header_roots=f"{self.d / 'extra'}, {self.d / 'ssd'}")
        roots = images_api.jit_header_roots(s, browser)
        self.assertEqual([str(x) for x in roots], [str(self.d / "ssd"), str(self.d / "extra")])
        self.assertEqual(images_api.jit_header_roots(self.s, None), [])

    def test_a_matching_header_names_the_model(self):
        seen: dict = {}
        with mock.patch.object(images_api, "jit_header_api", lambda s: self.catalogue(seen=seen)):
            got = images_api.jit_header_match(self.s, images_api.jit_intent("a voice", "audio", "tts"),
                                              roots=[self.model_dir])
        self.assertTrue(got["ok"])
        self.assertEqual(got["model"], str(self.model_dir / "deep-voice.gguf"))
        self.assertEqual((got["name"], got["score"]), ("deep-voice.gguf", 42))
        self.assertEqual(got["roots"], 1)
        self.assertEqual(seen["roots"], [str(self.model_dir)])
        self.assertEqual(seen["state_dir"], str(self.s["state_dir"]))
        self.assertEqual(seen["intent"]["modality"], "audio")
        self.assertFalse(seen["llm"])        # deterministic first: nobody pays a reasoning call to pick a file

    def test_nothing_matching_is_an_answer_and_not_an_error(self):
        empty = {"ok": False, "n_rows": 4, "n_scored": 0, "candidates": [], "notes": ["no header matched audio"]}
        with mock.patch.object(images_api, "jit_header_api", lambda s: self.catalogue(found=empty)):
            got = images_api.jit_header_match(self.s, images_api.jit_intent(modality="audio"),
                                              roots=[self.model_dir])
        self.assertFalse(got["ok"])
        self.assertEqual(got["model"], "")
        self.assertEqual(got["n_rows"], 4)

    def test_a_walk_that_raises_leaves_a_note(self):
        """A corrupt header costs a match, never a turn: the exception comes back as one short note."""
        with mock.patch.object(images_api, "jit_header_api", lambda s: self.catalogue(raises=OSError("no read"))):
            got = images_api.jit_header_match(self.s, images_api.jit_intent(), roots=[self.model_dir])
        self.assertFalse(got["ok"])
        self.assertEqual(got["notes"], ["header catalogue: no read"])

    def test_no_catalogue_answers_empty(self):
        with mock.patch.object(images_api, "jit_header_api", lambda s: None):
            self.assertEqual(images_api.jit_header_match(self.s, images_api.jit_intent(), roots=["x"]), {})
        with mock.patch.object(images_api, "jit_header_api", lambda s: self.catalogue()):
            self.assertEqual(images_api.jit_header_match(self.s, images_api.jit_intent(), roots=[]), {})

    def test_a_turn_that_named_a_model_is_never_asked(self):
        """An explicit checkpoint still wins; the header only speaks for a turn that would draw blind."""
        gen = Saying(jit=self.s, browser=self.folders())
        asked: list = []
        api = self.catalogue(seen=None)
        with mock.patch.object(images_api, "jit_header_api",
                               lambda s: asked.append(1) or api):
            got = images_api.jit_header_choice(gen, dict(self.cfg, checkpoint=str(self.d / "known.safetensors")),
                                               self.s, {}, "a cat")
        self.assertEqual(got, {})
        self.assertEqual(gen.lines, [])
        self.assertEqual(asked, [])          # not even imported, let alone walked

    def folders(self):
        """Two browse folders of the kind ModelBrowser hands out, so a header walk has somewhere to look."""
        return types.SimpleNamespace(roots={"ssd": {"path": str(self.model_dir)},
                                            "hdd": {"path": str(self.d / "not-mounted")}})

    def test_a_match_prints_base_names_and_numbers(self):
        """The line is greppable and clean: no path, no prompt, no non-ascii - just what the header answered."""
        gen = Saying(jit=self.s, browser=self.folders())
        with mock.patch.object(images_api, "jit_header_api", lambda s: self.catalogue()):
            got = images_api.jit_header_choice(gen, self.cfg, self.s, {}, "a lighthouse keeper at dusk")
        self.assertTrue(got["ok"])
        self.assertEqual(len(gen.lines), 1)
        line = gen.lines[0]
        self.assertEqual(line, "jit: phase=header event=match model_base=deep-voice.gguf score=42 rows=3 "
                               "candidates=1")
        self.assertNotIn("/", line)
        self.assertNotIn("lighthouse", line)
        self.assertIsNone(images_api.NON_ASCII.search(line))

    def test_a_turn_without_a_match_says_so_cheaply(self):
        gen = Saying(jit=self.s, browser=self.folders())
        empty = {"ok": False, "roots": 2, "n_rows": 0, "n_scored": 0, "candidates": [], "notes": []}
        with mock.patch.object(images_api, "jit_header_api", lambda s: self.catalogue(found=empty)):
            got = images_api.jit_header_choice(gen, self.cfg, self.s, {}, "a cat")
        self.assertEqual(got, {})
        self.assertEqual(gen.lines, ["jit: phase=header event=nomatch rows=0 roots=2"])


class LearningLog(unittest.TestCase):
    """The learner's NDJSON becomes one log line each - and the seed ask reports both of its halves."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.d = Path(self.tmp.name)
        self.cfg = jit_cfg(self.d)
        with clean_env():
            self.s = images_api.jit_settings(self.cfg)

    def tearDown(self):
        self.tmp.cleanup()

    def test_a_progress_row_becomes_one_greppable_line(self):
        line = images_api.jit_progress_note({"event": "progress", "kind": "chunk", "phase": "bg_evolve",
                                            "step": 24, "cos_pooled": 0.83, "device": "cuda",
                                            "vram_mib": 2950.4, "l2_banks_active": 21, "note": "two words",
                                            "nothing": None})
        self.assertTrue(line.startswith("jit: phase=bg_evolve event=chunk elapsed_s=-"))
        self.assertIn("step=24", line)
        self.assertIn("cos_pooled=0.83", line)
        self.assertIn('note="two words"', line)
        self.assertNotIn("nothing", line)
        self.assertNotIn("event=progress", line)      # kind answers, so the row type is not printed twice
        self.assertEqual(line.count("phase="), 1)

    def test_a_ragged_row_still_prints_something(self):
        self.assertEqual(images_api.jit_progress_note("not a row"), "jit: phase=- event=- elapsed_s=-")
        self.assertEqual(images_api.jit_progress_note({}), "jit: phase=- event=- elapsed_s=-")

    def test_progress_relays_and_keeps_listening(self):
        """A progress row is not an answer anybody waits for: it is printed and the queue keeps the real ones."""
        gen = Saying(jit=self.s)
        worker = images_api.JitWorker(gen, self.cfg, self.s, self.d)
        worker._logf = io.StringIO()
        row = {"event": "progress", "phase": "stage_a2", "kind": "chunk", "step": 48, "cos_cond": 0.77,
               "elapsed_s": 12.5}
        worker._note(json.dumps(row) + "\n")
        self.assertEqual(gen.lines, [images_api.jit_progress_note(row)])
        self.assertEqual(gen.lines[0].split()[0], "jit:")
        self.assertIn("elapsed_s=12.5", gen.lines[0])
        self.assertEqual(worker.rows.qsize(), 1)
        self.assertEqual(worker.last, row)
        worker._note(json.dumps({"event": "done", "draw": True}) + "\n")
        self.assertEqual(gen.lines[1], "synthesis: done")
        worker._note("torch said something in plain text\n")
        self.assertEqual(gen.lines[2], "synthesis: torch said something in plain text")
        logged = worker._logf.getvalue()
        self.assertIn('"event": "progress"', logged)
        self.assertIn("plain text", logged)
        worker._logf.close()

    def test_the_seed_ask_reports_both_of_its_halves(self):
        """Asking the vessel for its own vocabulary takes seconds on the live box: say when it starts and ends."""
        gen = images_api.ImageGen(self.cfg)
        said: list = []
        gen._say = lambda text: said.append(str(text))
        gen.seed_ask = lambda: ("1. a rainy pier at dawn, tall ship\n"
                                "2. a desert caravan, dunes and a red moon\n")
        seeds = images_api.jit_seeds(gen, self.cfg, gen.jit)
        self.assertEqual(len(seeds), 2)
        self.assertEqual(said[0], "jit: phase=seed event=ask")
        self.assertRegex(said[1], r"^jit: phase=seed event=collected pairs=2 elapsed_s=\d+\.\d{3}$")
        self.assertEqual(len(said), 2)

    def test_a_failed_ask_costs_the_picture_nothing(self):
        gen = images_api.ImageGen(self.cfg)
        said: list = []
        gen._say = lambda text: said.append(str(text))

        def no_vocabulary():
            raise RuntimeError("the vessel would not answer")

        gen.seed_ask = no_vocabulary
        self.assertEqual(images_api.jit_seeds(gen, self.cfg, gen.jit), [])
        self.assertEqual(len(said), 2)
        self.assertRegex(said[1], r"^jit: phase=seed event=failed elapsed_s=\d+\.\d{3}$")

    def test_a_warm_state_directory_is_never_asked(self):
        state = Path(self.s["state_dir"])
        state.mkdir(parents=True, exist_ok=True)
        gen = images_api.ImageGen(self.cfg)
        said: list = []
        gen._say = lambda text: said.append(str(text))
        gen.seed_ask = lambda: "an onion market at six in the morning"
        self.assertEqual(images_api.jit_seeds(gen, self.cfg, gen.jit), [])
        self.assertEqual(said, [])

    def test_the_trail_carries_no_paths_and_no_prompts(self):
        """Nothing a person wrote, nothing where it lives: the log is safe to paste into a paper."""
        prompt = "a lighthouse keeper at dusk, salt and oil lamps"
        gen = images_api.ImageGen(self.cfg)
        said: list = []
        gen._say = lambda text: said.append(str(text))
        gen.seed_ask = lambda: prompt
        images_api.jit_seeds(gen, self.cfg, gen.jit)
        lines = list(said)
        worker = images_api.JitWorker(Saying(jit=self.s), self.cfg, self.s, self.d)
        worker._logf = io.StringIO()
        for row in ({"event": "progress", "phase": "bg_evolve", "kind": "chunk", "step": 8, "device": "cpu",
                     "elapsed_s": 3.25},
                    {"event": "progress", "phase": "bootstrap", "kind": "seed", "pairs": 2,
                     "seeded_from": "warm_fork", "cos": 0.91}):
            worker._note(json.dumps(row) + "\n")
            lines.append(images_api.jit_progress_note(row))
        for line in lines:
            self.assertIsNone(images_api.NON_ASCII.search(line), line)
            self.assertNotIn("/", line, line)
            self.assertNotIn("lighthouse", line, line)
            self.assertNotIn(str(self.d), line)
            self.assertTrue(line.startswith("jit:"))
