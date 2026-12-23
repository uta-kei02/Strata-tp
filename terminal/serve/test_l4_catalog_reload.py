"""Step 5a - the seat table re-read while the engine serves.  The control line (L4RELOAD, src/l4_reload.hpp), the
shape POST /v1/l4/catalog/reload promises, and the OFF contract: a run that never opened the reload door answers with
its own sentence, moves nothing, and gets a 400 rather than a table that quietly changed.  A reload that *was*
attempted and refused - a manifest cut in half - is the other animal: the engine answers ok=0 with every column an
ok=1 carries, so the body can name the generation it left standing (gen == from_gen) and the ledger it refused, and
the endpoint answers 503.  Also what the door must not disturb: GET /v1/l2/status keeps exactly the keys it has
always had, and a reload waits for the window a request is decoding in.  No GPU, no pack: the catalog is a mock.

    python -m unittest serve.test_l4_catalog_reload -v
"""
from __future__ import annotations

import json
import sys
import threading
import unittest
import urllib.error
import urllib.request
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from serve.frontend import ChatTemplate  # noqa: E402
from serve.server import (ByteTokenizer, EngineDied, L4_ANSWER_PREFIXES, Service, StrataEngine,  # noqa: E402
                         serve)
from serve.test_lifecycle import ResidentEngine  # noqa: E402
from serve.test_l2_tier import PROMISED  # the 18 keys GET /v1/l2/status has always promised  # noqa: E402

# what tools/sfnx.cpp answers a reload that happened with, in the shape src/l4_reload.hpp's fields() builds.  Two
# banks joined: 100 rows answer from a cut bank where 99 did before. One descriptor carried across, and the bank that
# just joined still shut - a reload opens nothing it does not already have open, so it is counted in `deferred` and
# the first row that needs it opens it (src/l4_bank.hpp::adopt).
OK_LINE = ("L4RELOAD ok=1 gen=1 from_gen=0 took_ms=3 ledgers=1 assets=2 rows_total=24576 rows_bank=100 "
           "rows_present=100 prev_rows_bank=99 carried=1 opened=0 retired=0 closed=0 deferred=1 memo_reset=24576 "
           "generations_freed=0 generations_waiting=0 refused_ledgers=0 refused_assets=0 payload_missing=0 "
           "payload_stale=0\n")

OFF_LINE = "ERR L4RELOAD: FNX_L4_CATALOG_RELOAD is off, so no table was re-read\n"

# ... and what it answers a reload it attempted and refused. The door was open, so this is the command's own answer
# rather than ERR: ok=0 with every column, gen == from_gen to say the standing table did not move, and the ledger's
# sentence last (server.py's _l2_parse cuts " why=" off the tail, spaces and all).
REFUSED_LINE = ("L4RELOAD ok=0 gen=1 from_gen=1 took_ms=1 ledgers=0 assets=0 rows_total=0 rows_bank=0 rows_present=0 "
                "prev_rows_bank=99 carried=0 opened=0 retired=0 closed=0 deferred=0 memo_reset=0 generations_freed=0 "
                "generations_waiting=0 refused_ledgers=1 refused_assets=0 payload_missing=0 payload_stale=0 "
                "why=refused 1 ledger(s): /l4/grown.manifest: an array is missing a comma or its closing bracket\n")

# the columns POST /v1/l4/catalog/reload answers with, plus the three the endpoint adds of its own
PROMISED_RELOAD = ("gen", "from_gen", "took_ms", "ledgers", "assets", "rows_total", "rows_bank", "rows_present",
                   "prev_rows_bank", "carried", "opened", "retired", "closed", "deferred", "memo_reset",
                   "generations_freed", "generations_waiting", "refused_ledgers", "refused_assets", "payload_missing",
                   "payload_stale", "status", "ok")


class EngineLines(unittest.TestCase):
    """What StrataEngine writes for a reload, and how the answer - or the refusal - comes back."""

    def ask(self, call, reply=OK_LINE):
        e = StrataEngine("missing-executable", [], lazy=True)
        e.proc = mock.Mock()
        e.proc.poll.return_value = None
        e.ended = False
        e.wlock = threading.Lock()          # _send writes stdin under it, exactly as a started engine does
        sent: list = []

        def wire(text):
            sent.append(text)
            e._l2_queue().put(reply)        # the catalog's answer rides the tier's side queue, never the tokens

        e.proc.stdin = mock.Mock()
        e.proc.stdin.write.side_effect = wire
        out = call(e)
        return "".join(sent), out

    def test_the_plain_ask_re_reads_the_ledgers_the_engine_started_with(self):
        sent, out = self.ask(lambda e: e.l4_catalog_reload())
        self.assertEqual(sent, "L4RELOAD\n")        # no word at all: the byte an ALLOW_LIST-off run accepts
        self.assertTrue(out["ok"])
        self.assertEqual((out["from_gen"], out["gen"]), (0, 1))
        self.assertEqual((out["rows_bank"], out["prev_rows_bank"]), (100, 99))
        self.assertEqual((out["carried"], out["opened"], out["retired"], out["closed"]), (1, 0, 0, 0))
        self.assertEqual(out["deferred"], 1)          # the bank that joined opens when a row asks, not here
        self.assertEqual(out["memo_reset"], 24576)
        self.assertEqual(out["took_ms"], 3)
        self.assertNotIn("why", out)

    def test_a_named_list_is_written_as_one_word(self):
        sent, _ = self.ask(lambda e: e.l4_catalog_reload("/l4/grown.manifest:/l4/older.manifest"))
        self.assertEqual(sent, "L4RELOAD manifests=/l4/grown.manifest:/l4/older.manifest\n")

    def test_a_path_with_a_space_is_refused_before_the_engine_sees_a_half_name(self):
        """The engine cuts its line on spaces, so a list with one in it would open the wrong manifest."""
        with self.assertRaises(ValueError):
            self.ask(lambda e: e.l4_catalog_reload("/l4/my grown.manifest"))

    def test_a_refusal_comes_back_as_the_engines_own_sentence(self):
        with self.assertRaises(ValueError) as caught:
            self.ask(lambda e: e.l4_catalog_reload(), reply=OFF_LINE)
        # the command word stays on the front of the sentence, exactly as a refused L2DEMOTE keeps its own
        self.assertEqual(str(caught.exception), "L4RELOAD: FNX_L4_CATALOG_RELOAD is off, so no table was re-read")

    def test_a_reload_the_engine_attempted_and_refused_keeps_every_column(self):
        """A cut manifest is not a command the engine cannot take: it answered, refused, and left gen where it was."""
        _, out = self.ask(lambda e: e.l4_catalog_reload(), reply=REFUSED_LINE)
        self.assertFalse(out["ok"])
        self.assertEqual((out["from_gen"], out["gen"]), (1, 1))     # the standing table, one byte
        self.assertEqual(out["refused_ledgers"], 1)
        self.assertEqual(out["carried"], 0)
        self.assertIn("an array is missing a comma", out["why"])

    def test_the_answer_word_is_the_tiers_side_queue_and_never_a_token(self):
        self.assertEqual(L4_ANSWER_PREFIXES, ("L4RELOAD ", "ERR L4RELOAD:"))
        self.assertEqual(StrataEngine._l2_parse("L4RELOAD ok=1 gen=2\n", "L4RELOAD ")["gen"], 2)

    def test_an_engine_that_ends_mid_reload_is_an_engine_died(self):
        e = StrataEngine("missing-executable", [], lazy=True)
        e.proc = mock.Mock()
        e.proc.poll.return_value = None
        e.ended = False
        e.wlock = threading.Lock()
        e.proc.stdin = mock.Mock()
        e.proc.stdin.write.side_effect = lambda text: e._l2_queue().put(None)
        with self.assertRaises(EngineDied):
            e.l4_catalog_reload()


class CatalogEngine(ResidentEngine):
    """The resident test engine with a seat table it can swap.  `door` is FNX_L4_CATALOG_RELOAD: shut, the engine
    never hears a word (the endpoint refuses in front of it); open, the ask is recorded and the table turns over by
    `rows_per_join` rows, with the leases carried and opened counted the way src/l4_bank.hpp counts them."""

    def __init__(self, tok, door=True, rows_per_join=1, raise_why=""):
        super().__init__(tok)
        if door:
            self.info["l4_reload"] = 1                      # the INFO word sfnx says with the door open
        self.door = door
        self.raise_why = raise_why
        # A refusal the engine *answered* (ok=0 with its columns) rather than threw: a manifest it could not read,
        # a list the switch will not allow. The generation does not move, and the columns say so.
        self.refuse_why = ""
        self.rows_per_join = rows_per_join
        self.gen = 0
        self.rows_bank = 99
        self.asks: list[tuple] = []
        self.rows_at_ask: list[str] = []

    def l4_catalog_reload(self, manifests: str = "", timeout: float = 30.0) -> dict:
        self.asks.append((manifests, timeout))
        self.rows_at_ask.append(manifests)
        if not self.door:
            raise ValueError("FNX_L4_CATALOG_RELOAD is off, so no table was re-read")
        if self.raise_why:
            raise ValueError(self.raise_why)
        if self.refuse_why:
            return {"ok": False, "gen": self.gen, "from_gen": self.gen, "took_ms": 1, "ledgers": 0,
                    "assets": 0, "rows_total": 0, "rows_bank": 0, "rows_present": 0, "prev_rows_bank": self.rows_bank,
                    "carried": 0, "opened": 0, "retired": 0, "closed": 0, "deferred": 0, "memo_reset": 0,
                    "generations_freed": 0, "generations_waiting": 0, "refused_ledgers": 1, "refused_assets": 0,
                    "payload_missing": 0, "payload_stale": 0, "why": self.refuse_why}
        self.gen += 1
        joined = 0 if manifests == "" else self.rows_per_join
        before, self.rows_bank = self.rows_bank, self.rows_bank + joined
        return {"ok": True, "gen": self.gen, "from_gen": self.gen - 1, "took_ms": 3, "ledgers": 1,
                "assets": 2, "rows_total": 24576, "rows_bank": self.rows_bank, "rows_present": self.rows_bank,
                "prev_rows_bank": before, "carried": 1, "opened": joined, "retired": 0, "closed": 0,
                "deferred": 0, "memo_reset": 24576, "generations_freed": 0, "generations_waiting": 0,
                "refused_ledgers": 0, "refused_assets": 0, "payload_missing": 0, "payload_stale": 0}


class Http(unittest.TestCase):
    """POST /v1/l4/catalog/reload over the mock: the joined rows, the shut door, and the LLM beside it."""

    def setUp(self, engine=None):
        tok = ByteTokenizer()
        self.engine = engine if engine is not None else CatalogEngine(tok)
        self.svc = Service(self.engine, tok, ChatTemplate(ROOT / "serve" / "chat_template.jinja"))
        self.httpd = serve(self.svc, port=0)
        self.base = f"http://127.0.0.1:{self.httpd.server_address[1]}"
        self.engine.loaded = True

    def tearDown(self):
        self.httpd.shutdown()
        self.httpd.server_close()
        self.engine.loaded = False

    def request(self, path, body=None, headers=None):
        req = urllib.request.Request(self.base + path,
                                     data=json.dumps(body).encode() if body is not None else None,
                                     headers={"Content-Type": "application/json", **(headers or {})})
        try:
            response = urllib.request.urlopen(req, timeout=30)
        except urllib.error.HTTPError as error:
            response = error
        with response:
            raw = response.read()
            return response.status, (json.loads(raw) if raw[:1] in (b"{", b"[") else raw)

    def reload(self, **body):
        return self.request("/v1/l4/catalog/reload", body)

    # ------------------------------------------------------------------ the table turning over
    def test_a_reload_answers_with_the_columns_the_engine_counted(self):
        code, body = self.reload()
        self.assertEqual(code, 200)
        self.assertEqual(sorted(body), sorted(PROMISED_RELOAD))
        self.assertTrue(body["ok"])
        self.assertEqual(body["status"], "ok")
        self.assertEqual((body["from_gen"], body["gen"]), (0, 1))
        self.assertEqual((body["carried"], body["opened"], body["retired"], body["closed"]), (1, 0, 0, 0))
        self.assertEqual(self.engine.asks, [("", Service.l4_reload_wait_s)])

    def test_a_named_list_reaches_the_engine_when_the_ask_names_one(self):
        code, body = self.reload(manifests="/l4/grown.manifest:/l4/older.manifest")
        self.assertEqual(code, 200)
        self.assertEqual(self.engine.asks[-1][0], "/l4/grown.manifest:/l4/older.manifest")
        self.assertEqual(body["rows_bank"], 100)               # one bank joined, exactly as the table said
        self.assertEqual(body["prev_rows_bank"], 99)

    def test_null_manifests_is_the_plain_ask(self):
        code, _ = self.reload(manifests=None)
        self.assertEqual(code, 200)
        self.assertEqual(self.engine.asks[-1][0], "")

    def test_a_list_the_engine_cannot_write_is_a_400_and_never_reaches_the_engine(self):
        code, body = self.reload(manifests="/l4/my grown.manifest")
        self.assertEqual(code, 400)
        self.assertIn("no spaces", body["error"]["message"])
        self.assertEqual(self.engine.asks, [])

    # ------------------------------------------------------------------ the OFF contract
    def test_a_run_whose_engine_never_said_the_door_is_open_is_refused_in_front_of_it(self):
        """`l4_reload=1` is the engine's own INFO word (tools/sfnx.cpp).  Without it the endpoint refuses the ask
        before the engine hears a line it would only refuse again - a shut run never grows a control line."""
        self.engine.door = False
        self.engine.info.pop("l4_reload", None)
        code, body = self.reload()
        self.assertEqual(code, 400)
        self.assertIn("FNX_L4_CATALOG_RELOAD", body["error"]["message"])   # it names the switch to turn on
        self.assertEqual(self.engine.asks, [])                              # ... and the engine never heard the ask

    def test_a_shut_engine_answers_the_same_400_with_its_own_sentence(self):
        # The door closed after the INFO line (or an operator asked a run that booted without the catalog): the
        # engine's refusal is the answer, one sentence, and no generation was published.
        self.engine.door = False
        code, body = self.reload()
        self.assertEqual(code, 400)
        self.assertIn("FNX_L4_CATALOG_RELOAD is off", body["error"]["message"])
        self.assertEqual(self.engine.gen, 0)
        self.assertEqual(len(self.engine.asks), 1)

    def test_a_broken_manifest_refuses_the_reload_and_leaves_the_run_where_it_was(self):
        # The door was open and the engine answered: ok=0, refused_ledgers 1, gen == from_gen. That is a 503 with the
        # columns still on it - not the 400 a shut door gets - because the caller has to be able to see that the
        # standing table did not move by one byte (run/20261224-032246 saw "gen -1 -> -1" instead).
        self.engine.refuse_why = ("refused 1 ledger(s): /l4/grown.manifest: a manifest has to name its model: "
                                  "\"model_id\" is missing")
        code, body = self.reload()
        self.assertEqual(code, 503)
        self.assertIn("model_id", body["error"]["message"])
        self.assertEqual(self.engine.gen, 0)                    # no generation, no table moved
        self.assertFalse(body["ok"])
        self.assertEqual((body["from_gen"], body["gen"]), (0, 0))
        self.assertEqual(body["refused_ledgers"], 1)
        for key in PROMISED_RELOAD:
            if key != "status":
                self.assertIn(key, body)                        # every column survives the refusal, and "status" alone
                                                                # does not join a body that says error

    def test_an_unloaded_engine_reads_nothing(self):
        self.engine.loaded = False
        code, body = self.reload()
        self.assertEqual(code, 400)
        self.assertIn("not loaded", body["error"]["message"])
        self.assertEqual(self.engine.asks, [])

    def test_only_json_from_a_trusted_page_moves_the_table(self):
        self.assertEqual(self.request("/v1/l4/catalog/reload", {}, {"Origin": "https://other.example"})[0], 403)
        self.assertEqual(self.request("/v1/l4/catalog/reload", {}, {"Content-Type": "text/plain"})[0], 415)
        self.assertEqual(self.engine.asks, [])

    # ------------------------------------------------------------------ beside the LLM
    def test_a_request_that_is_decoding_gets_its_window_first(self):
        with self.svc.fifo:                                     # a request inside the engine
            self.assertEqual(self.reload(timeout_s=0)[0], 409)
        self.assertEqual(self.engine.asks, [])

    def test_the_tiers_status_keeps_exactly_the_keys_it_always_had(self):
        """The reload door is a new word on the engine's INFO line and nothing else: GET /v1/l2/status answers the
        same 18 keys it answers on a run without it, and a reload adds no key to that view."""
        code, body = self.request("/v1/l2/status")
        self.assertEqual(code, 200)
        self.assertEqual(sorted(body), sorted(PROMISED))
        self.reload()
        self.assertEqual(sorted(self.request("/v1/l2/status")[1]), sorted(PROMISED))


if __name__ == "__main__":
    unittest.main()
