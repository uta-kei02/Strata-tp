"""Step 8z Phase O3-A: the guest that distills online is answered by THIS server, field for field.

Phase O1/O2/O2-b built the shelf, the refill and the packer inside this repository.  Phase O3-A bolts the *guest*
half onto them: `xmoe_rw` (a drawing turn running on the spare card) hands a revised expert row back through
``POST /v1/l2/promote {"mode":"empty"}`` and lands the distilled bytes through ``POST /v1/l3/cow``, sharing one
``loop.lock`` with the 30-minute growth loop so nobody writes the tier twice.  Nothing in that story is a new door --
every door was built here first -- so what this file owns is the *seam*, which is exactly where a phase like this one
breaks in the field:

``SettingsPassthrough``     the six names a settings file may now say (``xmoe_rw_cow_bake`` /
                            ``_max_seats`` / ``_cos_min`` / ``xmoe_rw_strata_tools_dir`` /
                            ``xmoe_rw_cow_bake_ledger`` / ``xmoe_rw_distill_lock_path``, plus the
                            ``promote_mode`` / ``adapter_mode`` /
                            ``distill_mode`` that already rode here) reach a worker under the very environment names
                            ``xmoe_rw/cow_bake.py`` and ``xmoe_rw/distill_lock.py`` read.  Silence is not "off said
                            out loud": the key is not written at all, so a checkout that has never heard of the shelf
                            answers with its own default and every byte of the turn it ran before.
``PromoteWordFromTheGuest`` the body ``xmoe_rw/llm_client.py:631-636`` builds --
                            ``{"all": true, "timeout_s": 30.0, "mode": "empty"}`` -- accepted by the real
                            ``POST /v1/l2/promote``, the engine asked with ``mode=empty``, and the seats (not the
                            weights) handed back.  A wordless body stays wordless on the engine's line, and a word
                            this server does not know is a 400 that never reaches the engine -- which is the status
                            ``llm_client.py:82`` treats as "ask again without the word".
``CowDoorFromThePacker``    the REAL client this repository ships (``tools/l3_cow_pack.py``'s
                            ``status`` / ``install`` / ``revert`` / ``revert_all`` -- what ``xmoe_rw/cow_bake.py``
                            imports and calls) driven against the real endpoint over a real socket: the 200 with its
                            ``rows`` / ``gen`` / ``pinned_mib`` / ``pairs`` / ``first_tier_seats``, the 409 that a
                            ``demote`` still in flight answers with the engine's own sentence (retryable, nothing
                            moved), and the ``FNX_L3_COW_MIB=0`` run that answers "this engine pins no revised rows"
                            as an *unavailable* rather than a crash.

No GPU, no model, no packer binary: the engine is the mock, and the packer is loaded as a module (only its HTTP half
runs here).

    python -m unittest serve.test_images_online_distill -v
"""
from __future__ import annotations

import importlib.util
import json
import os
import sys
import tempfile
import unittest
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]                       # out/Strata/terminal
STRATA = ROOT.parent                                             # out/Strata
sys.path.insert(0, str(ROOT))

from serve import images as images_api                           # noqa: E402
from serve.frontend import ChatTemplate                          # noqa: E402
from serve.server import ByteTokenizer, Service, serve           # noqa: E402
from serve.test_l2_tier import BankEngine                        # noqa: E402
from serve.test_l3_cow_api import CowEngine                      # noqa: E402

TEMPLATE = ROOT / "serve" / "chat_template.jinja"


def _load_packer():
    """tools/l3_cow_pack.py as a module: the same file xmoe_rw/cow_bake.py loads, and the one that answers
    ``POST /v1/l3/cow`` in the field.  Importing it starts nothing -- only ``pack()`` would look for a binary."""
    path = STRATA / "tools" / "l3_cow_pack.py"
    spec = importlib.util.spec_from_file_location("l3_cow_pack_under_test", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules["l3_cow_pack_under_test"] = module
    spec.loader.exec_module(module)
    return module


COW = _load_packer()

#: the six names a bake needs, in the spelling a worker reads (serve/images.py:3148-3161: the switch, the seat
#: cap, the reconstruction floor, and the three places it points at -- the packer's tools directory, the ledger that
#: names each layer's quantization type, and the growth loop's lock)
NEW_ENV = ("XMOE_RW_COW_BAKE", "XMOE_RW_COW_BAKE_MAX_SEATS", "XMOE_RW_COW_BAKE_COS_MIN",
           "XMOE_RW_STRATA_TOOLS_DIR", "XMOE_RW_COW_BAKE_LEDGER", "XMOE_RW_DISTILL_LOCK_PATH")
#: plus the three that already reached a worker before this phase, so one helper cleans the whole guest surface
GUEST_ENV = NEW_ENV + ("XMOE_RW_L2_PROMOTE_MODE", "XMOE_RW_ADAPTER_MODE", "XMOE_RW_DISTILL_MODE")
#: an "images" section with the synthesis backend and nothing else
BASE = {"exe": "/bin/true", "backend": "vulkan", "python": sys.executable, "xmoe_rw_dir": "/srv/xmoe_rw",
        "xmoe_rw_python": "/srv/python", "xmoe_rw_state_dir": "/srv/rw-state"}


class SettingsPassthrough(unittest.TestCase):
    """Six names, two spellings, and a silence that is not a word."""

    def setUp(self):
        self._saved = {name: os.environ.get(name) for name in GUEST_ENV}
        for name in GUEST_ENV:
            os.environ.pop(name, None)

    def tearDown(self):
        for name, value in self._saved.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value

    def test_silence_writes_no_bake_environment_at_all(self):
        s = images_api.jit_settings(dict(BASE))
        for key in ("cow_bake", "cow_bake_max_seats", "cow_bake_cos_min", "strata_tools_dir", "cow_bake_ledger",
                    "distill_lock_path"):
            self.assertIsNone(s.get(key), f'{key} answered without anybody naming it: {s.get(key)!r}')
        env = images_api.jit_env(dict(BASE), s)
        for name in NEW_ENV:
            self.assertNotIn(name, env, f"{name} reached a worker that nobody asked for")
        # the two knobs that predate the shelf answer the way they always did: a handback word said out loud
        # ("restore" -- which xmoe_rw/llm_client.py:857 turns back into the wordless promote of old), and the two
        # free-text modes unnamed until somebody names them
        self.assertEqual(s.get("promote_mode"), images_api.JIT_PROMOTE_RESTORE)
        self.assertIsNone(s.get("adapter_mode"))
        self.assertIsNone(s.get("distill_mode"))

    def test_a_settings_file_that_names_them_reaches_the_worker_under_those_names(self):
        cfg = dict(BASE, xmoe_rw_cow_bake=True, xmoe_rw_cow_bake_max_seats=2, xmoe_rw_cow_bake_cos_min=0.94,
                   xmoe_rw_strata_tools_dir="/srv/strata/tools",
                   xmoe_rw_cow_bake_ledger="/srv/packs/iq3_s/native_experts.txt",
                   xmoe_rw_distill_lock_path="/srv/grow_state_8010/loop.lock")
        s = images_api.jit_settings(cfg)
        self.assertEqual((s["cow_bake"], s["cow_bake_max_seats"], s["cow_bake_cos_min"]), (True, 2, 0.94))
        self.assertEqual((s["strata_tools_dir"], s["cow_bake_ledger"], s["distill_lock_path"]),
                         ("/srv/strata/tools", "/srv/packs/iq3_s/native_experts.txt",
                          "/srv/grow_state_8010/loop.lock"))
        env = images_api.jit_env(cfg, s)
        self.assertEqual(env["XMOE_RW_COW_BAKE"], "1")
        self.assertEqual(env["XMOE_RW_COW_BAKE_MAX_SEATS"], "2")
        self.assertEqual(env["XMOE_RW_COW_BAKE_COS_MIN"], "0.94")
        self.assertEqual(env["XMOE_RW_STRATA_TOOLS_DIR"], "/srv/strata/tools")
        self.assertEqual(env["XMOE_RW_COW_BAKE_LEDGER"], "/srv/packs/iq3_s/native_experts.txt",
                         "no ledger named means no layer type known, which is an honest skip and not a guess")
        self.assertEqual(env["XMOE_RW_DISTILL_LOCK_PATH"], "/srv/grow_state_8010/loop.lock")

    def test_a_considered_off_arrives_as_off_said_out_loud(self):
        cfg = dict(BASE, xmoe_rw_cow_bake=False)
        s = images_api.jit_settings(cfg)
        self.assertIs(s["cow_bake"], False)
        self.assertEqual(images_api.jit_env(cfg, s)["XMOE_RW_COW_BAKE"], "0",
                         "a settings file that turned the bake off must not leave a worker on its own default")

    def test_the_environment_alone_answers_when_the_settings_are_silent(self):
        os.environ["XMOE_RW_COW_BAKE"] = "1"
        os.environ["XMOE_RW_COW_BAKE_MAX_SEATS"] = "1"
        os.environ["XMOE_RW_COW_BAKE_COS_MIN"] = "0.9"
        os.environ["XMOE_RW_STRATA_TOOLS_DIR"] = "/opt/strata/out/Strata/tools"
        os.environ["XMOE_RW_COW_BAKE_LEDGER"] = "/opt/grow/packs/iq3_s/native_experts.txt"
        os.environ["XMOE_RW_DISTILL_LOCK_PATH"] = "/opt/grow/loop.lock"
        s = images_api.jit_settings(dict(BASE))
        self.assertEqual((s["cow_bake"], s["cow_bake_max_seats"], s["cow_bake_cos_min"]), (True, 1, 0.9))
        env = images_api.jit_env(dict(BASE), s)
        self.assertEqual(env["XMOE_RW_STRATA_TOOLS_DIR"], "/opt/strata/out/Strata/tools")
        self.assertEqual(env["XMOE_RW_COW_BAKE_LEDGER"], "/opt/grow/packs/iq3_s/native_experts.txt")
        self.assertEqual(env["XMOE_RW_DISTILL_LOCK_PATH"], "/opt/grow/loop.lock")
        self.assertEqual(env["XMOE_RW_COW_BAKE"], "1")

    def test_a_path_traverses_untouched(self):
        # a directory is a legal way to name the growth loop's lock, and unpacking it to <dir>/loop.lock is
        # xmoe_rw/distill_lock.py's job (resolve_lock_path), not this server's: one rule, on one side
        cfg = dict(BASE, xmoe_rw_distill_lock_path="/srv/grow_state_8010", xmoe_rw_strata_tools_dir="/srv/strata")
        s = images_api.jit_settings(cfg)
        env = images_api.jit_env(cfg, s)
        self.assertEqual(env["XMOE_RW_DISTILL_LOCK_PATH"], "/srv/grow_state_8010")
        self.assertEqual(env["XMOE_RW_STRATA_TOOLS_DIR"], "/srv/strata")

    def test_a_wrong_kind_is_refused_where_the_mistake_names_the_settings(self):
        for key, value in (("xmoe_rw_cow_bake", "maybe"), ("xmoe_rw_cow_bake_cos_min", "wide")):
            with self.assertRaises(ValueError) as raised:
                images_api.jit_settings(dict(BASE, **{key: value}))
            self.assertIn(key, str(raised.exception))

    def test_the_handback_word_and_the_two_free_text_modes_already_rode_here(self):
        # Phase O3-A needed no new wiring for these three; pinned so a later refactor cannot drop them quietly
        cfg = dict(BASE, xmoe_rw_promote_mode="empty", xmoe_rw_adapter_mode="lora", xmoe_rw_distill_mode="synth")
        s = images_api.jit_settings(cfg)
        env = images_api.jit_env(cfg, s)
        self.assertEqual(s["promote_mode"], "empty")
        self.assertEqual(env["XMOE_RW_L2_PROMOTE_MODE"], "empty")
        self.assertEqual(env["XMOE_RW_ADAPTER_MODE"], "lora")
        self.assertEqual(env["XMOE_RW_DISTILL_MODE"], "synth")
        with self.assertRaises(ValueError):
            images_api.jit_settings(dict(BASE, xmoe_rw_promote_mode="sideways"))


class _Http:
    """One mock engine, one real socket, one POST helper (the same harness serve/test_l2_tier.py runs)."""

    def _start(self, engine):
        tok = ByteTokenizer()
        self.engine = engine
        self.svc = Service(self.engine, tok, ChatTemplate(TEMPLATE))
        self.httpd = serve(self.svc, port=0)
        self.base = f"http://127.0.0.1:{self.httpd.server_address[1]}"
        self.engine.loaded = True

    def _stop(self):
        self.httpd.shutdown()
        self.httpd.server_close()
        self.engine.loaded = False

    def post(self, path, body=None):
        req = urllib.request.Request(self.base + path,
                                     data=json.dumps(body).encode() if body is not None else None,
                                     headers={"Content-Type": "application/json"})
        try:
            response = urllib.request.urlopen(req, timeout=30)
        except urllib.error.HTTPError as error:
            response = error
        with response:
            raw = response.read()
            return response.status, (json.loads(raw) if raw[:1] in (b"{", b"[") else raw)


class PromoteWordFromTheGuest(_Http, unittest.TestCase):
    """The body xmoe_rw builds, accepted by the door that was always here."""

    def setUp(self):
        self._start(BankEngine(ByteTokenizer()))

    def tearDown(self):
        self._stop()

    def test_the_exact_guest_body_hands_the_seats_back_not_the_weights(self):
        # xmoe_rw/llm_client.py:631-636 with mode="empty": all, timeout_s, mode -- and no restore_mib at all
        self.assertEqual(self.post("/v1/l2/demote", {"all": True})[0], 200)
        code, body = self.post("/v1/l2/promote", {"all": True, "timeout_s": 30.0, "mode": "empty"})
        self.assertEqual(code, 200, body)
        self.assertTrue(body["ok"])
        self.assertEqual(body["mode"], "empty", "the word the guest asked with is the word the engine answered with")
        self.assertEqual(self.engine.modes, ["empty"])
        self.assertEqual(body["state"], "active")
        self.assertEqual(body["free_slots"], self.engine.seats)
        self.assertGreater(body["free_slots"], 0, "an empty hand-back is a seat ledger, not a story about weights")
        self.assertEqual(body["experts"], 0, "not one demoted weight moved back onto the card")

    def test_a_wordless_body_is_still_the_wordless_promote_of_old(self):
        self.assertEqual(self.post("/v1/l2/demote", {"all": True})[0], 200)
        code, body = self.post("/v1/l2/promote", {"all": True, "timeout_s": 30.0})
        self.assertEqual(code, 200, body)
        self.assertEqual(self.engine.modes, [""], "a caller that never learned the word leaves no word on the line")
        self.assertEqual(body["mode"], "", 'the key the endpoint has always promised, answered empty: "" is the '
                                           "shape every caller used before the word existed (server.py:5854)")
        self.assertEqual(body["free_slots"], 0, "a restore fills its own seats: nothing is left ownerless")

    def test_restore_said_out_loud_moves_the_weights_and_offers_no_seats(self):
        # serve/images.py writes XMOE_RW_L2_PROMOTE_MODE=restore for a settings file that says nothing
        # (test_silence_writes_no_bake_environment_at_all).  xmoe_rw maps that word back to no field on the wire,
        # and this door answers it as the byte-for-byte round trip it always was
        self.assertEqual(self.post("/v1/l2/demote", {"all": True})[0], 200)
        code, body = self.post("/v1/l2/promote", {"all": True, "timeout_s": 30.0, "mode": "restore"})
        self.assertEqual(code, 200, body)
        self.assertEqual(self.engine.modes, ["restore"])
        self.assertEqual(body["mode"], "restore")
        self.assertEqual(body["free_slots"], 0)

    def test_a_word_this_server_does_not_know_is_a_400_that_never_reached_the_engine(self):
        # 400 is in xmoe_rw/llm_client.py:82 (_HANDBACK_REFUSAL_STATUSES): the client asks once more without the
        # word, so an engine too old for it is never stranded -- and nothing moved while it was refused
        code, body = self.post("/v1/l2/promote", {"all": True, "mode": "empty_ish"})
        self.assertEqual(code, 400, body)
        self.assertEqual(self.engine.modes, [])
        self.assertEqual(body["error"]["type"], "invalid_request_error")
        self.assertIn('mode: "restore" or "empty"', body["error"]["message"])


class CowDoorFromThePacker(_Http, unittest.TestCase):
    """tools/l3_cow_pack.py's own HTTP half against POST /v1/l3/cow -- the two files on either side of Phase O3-A."""

    def setUp(self):
        self._start(CowEngine(ByteTokenizer()))
        self._dir = tempfile.TemporaryDirectory(prefix="o3a-door-")
        self.manifest = str(Path(self._dir.name) / "seat.manifest")
        self.blob = str(Path(self._dir.name) / "seat.blob")
        Path(self.manifest).write_text("L3COWMANIFEST v1 rows=2\n", encoding="utf-8")
        Path(self.blob).write_bytes(b"\x00" * 512)

    def tearDown(self):
        self._stop()
        self._dir.cleanup()

    def _install(self, *, engine_refused=None, timeout_s=20.0):
        return COW.install(self.manifest, self.blob, base_url=self.base, timeout_s=timeout_s,
                           raise_on_error=False)

    def test_a_status_poll_answers_the_packer_with_the_ceiling_and_the_book(self):
        out = COW.status(base_url=self.base, timeout_s=5.0, raise_on_error=False)
        self.assertTrue(out["ok"], out)
        self.assertEqual((out["ceiling_mib"], out["pinned_mib"], out["rows"], out["gen"]), (4096, 0, 0, 0))
        self.assertEqual(out["storage"], "page_locked")
        ask = self.engine.asks[-1]
        self.assertEqual(ask[:5], ("cow", "status", "", "", ""))
        self.assertEqual(ask[5], 5.0, "the client's own wait reaches the engine, clamped by the door")

    def test_an_install_from_the_packer_lands_on_every_tier_and_says_which(self):
        out = self._install()
        self.assertTrue(out["ok"], out)
        self.assertEqual((out["rows"], out["gen"], out["pinned_mib"]), (2, 1, 12))
        self.assertEqual((out["pairs"], out["first_tier_seats"], out["arena_rows"]), (2, 1, 1),
                         "the host pair, the first tier and the arena: install is a lie if any of the three is missing")
        ask = self.engine.asks[-1]
        self.assertEqual(ask[1:5], ("install", self.manifest, self.blob, ""),
                         "the two files the packer wrote, and nothing else on the line")
        after = COW.status(base_url=self.base, timeout_s=5.0, raise_on_error=False)
        self.assertEqual((after["rows"], after["pinned_mib"]), (2, 12), "the same table, not a second story")

    def test_a_lease_still_held_is_a_retryable_409_that_moves_nothing(self):
        self.engine.lease = True                       # a demote in flight: l2_naturalize.hpp's lease_zero condition
        out = self._install()
        self.assertFalse(out["ok"])
        self.assertEqual(out["http_status"], 409)
        self.assertEqual(out["code"], "model_busy")
        self.assertTrue(out["retryable"], "come back after the lease is home -- which is exactly what "
                                          "xmoe_rw/cow_bake.py does, and never between a demote and its hand-back")
        self.assertFalse(out["unavailable"])
        self.assertIn("not a quiet boundary", out["why"])
        self.assertEqual((self.engine.rows, self.engine.installs, self.engine.refused), (0, 0, 1))

    def test_a_run_with_FNX_L3_COW_MIB_unset_answers_unavailable_rather_than_crashing(self):
        self._stop()
        self._start(CowEngine(ByteTokenizer(), door=False))
        out = self._install()
        self.assertFalse(out["ok"])
        self.assertEqual(out["http_status"], 400)
        self.assertTrue(out["unavailable"], "a ceiling of 0 is the switch being off: the bake skips and says so")
        self.assertIn("L3_COW_MIB", out["why"])
        with self.assertRaises(COW.CowApiError):
            COW.install(self.manifest, self.blob, base_url=self.base, timeout_s=5.0)

    def test_a_revert_hands_one_expert_its_original_bytes_back_and_revert_all_hands_every_one_back(self):
        self.assertTrue(self._install()["ok"])
        out = COW.revert("0:12:370", base_url=self.base, timeout_s=10.0, raise_on_error=False)
        self.assertTrue(out["ok"], out)
        self.assertEqual((out["rows"], self.engine.rows, self.engine.pinned_mib), (1, 1, 6))
        self.assertEqual(self.engine.asks[-1][4], "0:12:370")
        out = COW.revert_all(base_url=self.base, timeout_s=10.0, raise_on_error=False)
        self.assertTrue(out["ok"], out)
        self.assertEqual((self.engine.rows, self.engine.pinned_mib), (0, 0), "back to the model's own bytes")

    def test_a_body_this_door_will_not_take_is_refused_before_the_engine_hears_it(self):
        code, body = self.post("/v1/l3/cow", {"action": "istall", "manifest": self.manifest, "blob": self.blob})
        self.assertEqual(code, 400, body)
        self.assertEqual(body["error"]["type"], "invalid_request_error")
        self.assertEqual(self.engine.asks, [], "a malformed body never reaches a live tier")
        # ... and the packer refuses a path with a space in it on its own side, before a byte goes out
        with self.assertRaises(COW.CowPackError):
            COW.install("/run/two words.manifest", self.blob, base_url=self.base, timeout_s=1.0)


class CheckpointPathRidesConfig(unittest.TestCase):
    """The Illustrious checkpoint is a fact about the machine, so it never lives in a source file.

    Phase O3-A points a bake at a packer and at a lock, and a reader will reasonably ask whether the NVMe file the
    box actually draws from -- a single-file SDXL like ``waiIllustriousSDXL_v170.safetensors`` -- had to be written
    into ``serve/images.py`` to make the path work.  It did not, and this is the guard: a real file at a real path
    reaches the worker verbatim through the settings (or through the request, which beats the settings), and silence
    is silence rather than a folder somebody guessed.
    """

    NAME = "waiIllustriousSDXL_v170.safetensors"

    def setUp(self):
        self._dir = tempfile.TemporaryDirectory(prefix="o3a-ckpt-")
        self.file = Path(self._dir.name) / "checkpoints" / self.NAME
        self.file.parent.mkdir(parents=True, exist_ok=True)
        self.file.write_bytes(b"diffusers checkpoint, one file, weights and no vocabulary")

    def tearDown(self):
        self._dir.cleanup()

    def test_an_absolute_checkpoint_from_the_settings_reaches_the_worker_untouched(self):
        cfg = dict(BASE, xmoe_rw_checkpoint=str(self.file))
        self.assertEqual(images_api.jit_checkpoint(cfg), str(self.file))
        self.assertEqual(images_api.jit_config(cfg, images_api.jit_settings(cfg))["checkpoint"], str(self.file))

    def test_the_model_the_browser_chose_beats_the_settings(self):
        other = Path(self._dir.name) / "picked.safetensors"
        other.write_bytes(b"chosen on the request")
        cfg = dict(BASE, xmoe_rw_checkpoint=str(self.file), checkpoint=str(Path(self._dir.name) / "older.safetensors"))
        self.assertEqual(images_api.jit_checkpoint(cfg, {"model_path": str(other)}), str(other))

    def test_silence_is_no_checkpoint_rather_than_the_folder_the_process_happens_to_run_in(self):
        cfg = dict(BASE)
        self.assertEqual(images_api.jit_checkpoint(cfg), "")
        self.assertNotIn("checkpoint", images_api.jit_config(cfg, images_api.jit_settings(cfg)))

    def test_no_machine_path_is_written_into_this_file(self):
        # the rule Phase O3-A inherits and re-pins: a path belongs to a settings file or an environment name
        text = (ROOT / "serve" / "images.py").read_text(encoding="utf-8")
        for personal in ("/home/utamaru", "/run/media/"):
            self.assertNotIn(personal, text, f"{personal} leaked into serve/images.py")


if __name__ == "__main__":
    unittest.main(verbosity=2)
