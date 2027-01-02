"""Step 8z Phase O3-B: one online DeepSeek bake, driven against a tier that only answers on paper.

The turn this module grades is long and its order is the whole point:

    lock -> seat plan (the Q2_0 layers out) -> POST /v1/l2/demote -> read one HDD slice -> fold it to the
    mother ship's shape -> pack + verify + measure the reconstruction -> POST /v1/l2/promote {mode:"empty"}
    -> ONLY THEN POST /v1/l3/cow install -> a cheap health look -> revert if it frowned -> release the lock

So the tier here is one callable that answers all four doors (`/v1/l2/demote`, `/v1/l2/promote`, `/v1/l3/cow`,
`/health`) and records the order it was knocked on.  A test that cannot see the order cannot tell a bake from a
bake that left the tier holding a lease, and a lease left behind is an inference server that stops answering.

The packer is the real one (`tools/l3_cow_pack.py` compiled out of the tree, or `STRATA_L3_COW_PACK`), because a
mocked packer would only prove the mock works.  The teacher is a fake `ExpertSource` at the mother ship's own
geometry (2560 / 640 / 2560) -- the read from a 282.8 GiB HDD is `tools/gguf_expert_source.py`'s own test's
business, and it is measured against the real file in `logs/work.log`, not here.
"""
import errno
import fcntl
import json
import os
import shutil
import sys
import tempfile
import unittest

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import warnings

import numpy as np

warnings.simplefilter("ignore", ResourceWarning)   # urllib.error.HTTPError's body: read by `_post_cow`, owned by it

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import gguf_expert_source as gs          # noqa: E402
import l3_cow_pack as cow                # noqa: E402
import online_distill_deepseek as od     # noqa: E402

IQ3_XXS, IQ4_NL, Q2_K, Q3_K, Q2_0 = 18, 20, 10, 11, 42

#: the nine mother-ship layers `expert_fill.hpp:187` will not cut a 32-value row out of, from the box's own ledger
Q2_0_LAYERS = [1, 8, 10, 12, 13, 20, 21, 30, 36]

_SCRATCH = []
_PACKER = {"path": "", "why": ""}


def _tmp(tag):
    path = tempfile.mkdtemp(prefix="o3b-distill-%s-" % tag, dir="/tmp")
    _SCRATCH.append(path)
    return path


def setUpModule():
    try:
        _PACKER["path"] = cow.find_packer()
    except cow.PackerNotFound:
        try:
            _PACKER["path"] = cow.build_packer(out=os.path.join(_tmp("bin"), "split_l3_cow_pack"))
        except cow.CowPackError as exc:
            _PACKER["why"] = str(exc)


def tearDownModule():
    for one in _SCRATCH:
        shutil.rmtree(one, ignore_errors=True)


def packer_or_skip(case=None):
    if not _PACKER["path"]:
        if case is None:
            raise RuntimeError("no desk packer: %s" % _PACKER["why"])
        case.skipTest("no desk packer: %s" % _PACKER["why"])
    return _PACKER["path"]


# ------------------------------------------------------------------ the teacher, as a duck type
class Teacher:
    """The three duck-type methods a `gguf_expert_source.ExpertSource` offers to this module, and nothing else."""

    def __init__(self, rows, dims=(2560, 640, 2560), n_experts=8, seed=5):
        self.rows = [dict(one) for one in rows]
        self.gu_in, self.ff_width, self.dn_out = (int(v) for v in dims)
        self.n_experts = int(n_experts)
        self.seed = int(seed)
        self.reads = []
        self.closed = 0

    def expert_layers(self):
        out = []
        for row in sorted(self.rows, key=lambda one: int(one["layer"])):
            gu, dn = int(row.get("gu", Q2_K)), int(row.get("dn", Q3_K))
            out.append({"layer": int(row["layer"]), "ok": "why" not in row, "why": str(row.get("why", "")),
                        "types": {gs.GU_TENSOR: gu, gs.UP_TENSOR: gu, gs.DN_TENSOR: dn},
                        "names": {tail: "shard.gguf" for tail in (gs.GU_TENSOR, gs.UP_TENSOR, gs.DN_TENSOR)},
                        "gu_in": self.gu_in, "ff_width": self.ff_width, "dn_out": self.dn_out,
                        "n_experts": self.n_experts,
                        "gu_type_name": gs.DECODABLE.get(gu, ("type %d" % gu,))[0],
                        "dn_type_name": gs.DECODABLE.get(dn, ("type %d" % dn,))[0]})
        return out

    def read_expert(self, layer, expert):
        self.reads.append((int(layer), int(expert)))
        rng = np.random.default_rng(self.seed + 1000 * int(layer) + int(expert))
        shape_gu = (self.ff_width, self.gu_in)
        shape_dn = (self.dn_out, self.ff_width)
        return {"layer": int(layer), "expert": int(expert), "ms": 3.5,
                "gate": rng.normal(0, 0.02, shape_gu).astype(np.float32),
                "up": rng.normal(0, 0.02, shape_gu).astype(np.float32),
                "down": rng.normal(0, 0.02, shape_dn).astype(np.float32),
                "gu_in": self.gu_in, "ff_width": self.ff_width, "dn_out": self.dn_out,
                "reads": {tail: {"bytes": 1234, "ms": 1.1, "type": Q2_K, "file_offset": 0, "shape": []}
                          for tail in (gs.GU_TENSOR, gs.UP_TENSOR, gs.DN_TENSOR)}}

    def close(self):
        self.closed += 1


def ledger_text(pairs):
    """`layer gu_type d_type offset blob_bytes ...`, the way the box writes its native ledger."""
    return "".join("%d %d %d 0 4096 0 0 0\n" % (layer, gu, dn) for layer, gu, dn in pairs)


def write_ledger(root, pairs, name="native_experts.txt"):
    path = os.path.join(root, name)
    with open(path, "w", encoding="utf-8") as handle:
        handle.write(ledger_text(pairs))
    return path


# ------------------------------------------------------------------ the tier, on paper
class Tier:
    """One callable for all four doors, which is the only way to grade the ORDER they were knocked on."""

    def __init__(self, decide=None):
        self.calls = []
        self.decide = decide

    @property
    def order(self):
        return [one["route"] for one in self.calls]

    def payload(self, route):
        return [one["payload"] for one in self.calls if one["route"] == route]

    def __call__(self, url, payload, timeout_s):
        tail = str(url).split("8010", 1)[-1]
        route = {"v1/l2/demote": "demote", "v1/l2/promote": "promote", "v1/l3/cow": "cow:"
                 + str(dict(payload or {}).get("action", "")), "health": "health"}.get(tail.lstrip("/"), tail)
        self.calls.append({"route": route, "url": url, "payload": dict(payload or {}), "timeout_s": float(timeout_s)})
        if self.decide is not None:
            return self.decide(route, dict(payload or {}))
        return 200, {"ok": True, "route": route, "free_mib": 512, "rows": 0}


def step_of(doc, name):
    """One named step of the turn.  By NAME: a turn that aborted early has no demote step, so an index is a trap."""
    for one in doc["steps"]:
        if name in one:
            return one[name]
    raise KeyError("no %s step in %r" % (name, [list(one)[0] for one in doc["steps"]]))


def run_turn(**over):
    """One turn against a fake teacher and a paper tier, with the scratch and the sleeper under control."""
    root = over.pop("root") if "root" in over else _tmp("turn")
    tier = over.pop("tier", Tier())
    teacher = over.pop("teacher", None) or Teacher([{"layer": 27, "gu": Q2_K, "dn": Q3_K}])
    ledger = over.pop("ledger", write_ledger(root, [(27, IQ3_XXS, IQ4_NL)]))
    kwargs = dict(model="/nonexistent/teacher.gguf", base_url="http://127.0.0.1:8010", ledger=ledger,
                  seats="27:3", max_seats=1, gu_type=IQ3_XXS, dn_type=IQ4_NL, min_cos=0.90,
                  lock_path="", state_dir=os.path.join(root, "state"), out_dir=os.path.join(root, "work"),
                  http=tier, source=teacher, packer=packer_or_skip(), sleeper=lambda seconds: None)
    kwargs.update(over)
    return od.run(**kwargs), tier, teacher, root


class TheLock(unittest.TestCase):
    def test_an_unset_path_asks_for_nothing_and_leaves_no_file(self):
        root = _tmp("lock-off")
        lock = od.DistillLock("")
        self.assertFalse(lock.asked)
        answered = lock.acquire()
        self.assertTrue(answered["ok"])
        self.assertFalse(answered["asked"], "an unanswered lock is not a lock somebody else has to wait for")
        self.assertEqual(os.listdir(root), [])

    def test_the_other_side_holding_it_is_an_answer_and_the_file_stays_put(self):
        root = _tmp("lock-busy")
        path = os.path.join(root, "distill.lock")
        first, second = od.DistillLock(path), od.DistillLock(path)
        self.assertTrue(first.acquire()["ok"])
        refused = second.acquire()
        self.assertFalse(refused["ok"])
        self.assertTrue(refused["contended"], "the refusal has to say the window is busy, not that the tool broke")
        first.release()
        self.assertTrue(od.DistillLock(path).acquire()["ok"], "a released window has to be takeable again")
        self.assertTrue(os.path.isfile(path), "unlinking a lock file moves the inode under a waiter: two holders")
        self.assertFalse(od.DistillLock(path).fd, "the third holder should not need releasing twice")

    def test_the_environment_names_the_lock_the_cli_would_have_taken(self):
        root = _tmp("lock-env")
        path = os.path.join(root, "shared.lock")
        os.environ[od.DISTILL_LOCK_ENV] = path
        try:
            doc, tier, _teacher, _root = run_turn(lock_path=None)
        finally:
            del os.environ[od.DISTILL_LOCK_ENV]
        self.assertEqual(doc["distill_lock"]["path"], path)
        self.assertIn("demote", tier.order, "an env-named lock that was FREE must not stop the turn")


class TheSeatPlan(unittest.TestCase):
    def test_a_ledger_answers_layer_to_types_and_a_missing_one_answers_empty(self):
        root = _tmp("ledger")
        path = write_ledger(root, [(0, IQ3_XXS, IQ4_NL), (1, IQ3_XXS, Q2_0), (2, 10, 11)])
        with open(path, "a", encoding="utf-8") as handle:
            handle.write("# a comment\n\nnot a ledger line\n3\n")
        got = od.native_row_types(path)
        self.assertEqual(got[0], (IQ3_XXS, IQ4_NL))
        self.assertEqual(got[1], (IQ3_XXS, Q2_0))
        self.assertEqual(got[2], (Q2_K, Q3_K))
        self.assertNotIn(3, got, "a line with fewer than three numbers carries no seat")
        self.assertEqual(od.native_row_types(os.path.join(root, "not-there.txt")), {})
        self.assertEqual(od.native_row_types(""), {})

    def test_a_seat_that_is_not_layer_colon_expert_refuses(self):
        self.assertEqual(od.parse_seats("12:7,30:100"), [(12, 7), (30, 100)])
        self.assertEqual(od.parse_seats(" 27:3 ; 28:4 "), [(27, 3), (28, 4)])
        self.assertEqual(od.parse_seats(""), [])
        for bad in ("27", "27:", "layer:expert", "27:3:9"):
            with self.assertRaises(od.DistillError) as caught:
                od.parse_seats(bad)
            self.assertIn(bad.split(":")[0], str(caught.exception))

    def test_the_q2_0_layers_are_filtered_before_a_packer_is_paid_for(self):
        rows = [{"layer": one, "gu": Q2_K, "dn": Q3_K} for one in Q2_0_LAYERS + [27, 28]]
        ledger = {one: (IQ3_XXS, Q2_0) for one in Q2_0_LAYERS}
        ledger.update({27: (IQ3_XXS, IQ4_NL), 28: (IQ3_XXS, IQ4_NL)})
        plan = od.seat_plan(source=Teacher(rows), ledger_types=ledger, seats=(), max_seats=8)
        self.assertEqual([one["layer"] for one in plan["seats"]], [27, 28])
        refused = {one["layer"]: one["why"] for one in plan["refused"]}
        self.assertEqual(sorted(refused), sorted(Q2_0_LAYERS))
        for layer in Q2_0_LAYERS:
            self.assertIn("Q2_0", refused[layer])
            self.assertIn("expert_fill.hpp", refused[layer], "the refusal has to name the rule it is standing on")

    def test_a_layer_this_file_cannot_decode_is_refused_with_its_reason(self):
        teacher = Teacher([{"layer": 5, "why": "no block decoder for type(s) 12"}, {"layer": 6}])
        plan = od.seat_plan(source=teacher, ledger_types={5: (IQ3_XXS, IQ4_NL), 6: (IQ3_XXS, IQ4_NL)},
                            seats=(), max_seats=4)
        self.assertEqual([one["layer"] for one in plan["seats"]], [6])
        self.assertIn("type(s) 12", plan["refused"][0]["why"])

    def test_max_seats_is_a_budget_and_the_overflow_says_so(self):
        teacher = Teacher([{"layer": one} for one in (27, 28, 29)])
        ledger = {one: (IQ3_XXS, IQ4_NL) for one in (27, 28, 29)}
        plan = od.seat_plan(source=teacher, ledger_types=ledger, seats=(), max_seats=2)
        self.assertEqual([one["layer"] for one in plan["seats"]], [27, 28])
        self.assertIn("--max-seats 2", plan["refused"][0]["why"])
        with self.assertRaises(od.DistillError):
            od.seat_plan(source=teacher, ledger_types=ledger, seats=(), max_seats=0)

    def test_no_ledger_no_types_no_seat(self):
        teacher = Teacher([{"layer": 27}])
        for empty in ({}, None):
            with self.assertRaises(od.DistillError) as caught:
                od.seat_plan(source=teacher, ledger_types=empty or {}, seats="27:3")
            self.assertIn("ledger", str(caught.exception))
        plan = od.seat_plan(source=teacher, ledger_types={9: (IQ3_XXS, IQ4_NL)}, seats="27:3")
        self.assertFalse(plan["ok"])
        self.assertIn("not in the native ledger", plan["refused"][0]["why"])

    def test_a_type_the_ledger_disagrees_with_refuses_the_seat(self):
        teacher = Teacher([{"layer": 27, "gu": Q2_K, "dn": Q3_K}])
        ledger = {27: (Q2_K, Q3_K)}
        for flag, kw in (("--gu-type", {"gu_type": IQ3_XXS}), ("--dn-type", {"dn_type": IQ4_NL})):
            plan = od.seat_plan(source=teacher, ledger_types=ledger, seats="27:3", **kw)
            self.assertFalse(plan["ok"], "%s would bake a geometry the engine refuses" % flag)
            self.assertIn(flag, plan["refused"][0]["why"])


class TheTwoDoors(unittest.TestCase):
    def test_demote_asks_only_for_the_room_this_turn_needs(self):
        tier = Tier()
        got = od.demote_bank(tier, "http://127.0.0.1:8010")
        self.assertTrue(got["ok"])
        sent = tier.payload("demote")[0]
        self.assertEqual(sent["all"], False, "a blanket demote would cool banks this turn never needed")
        self.assertEqual(sent["target_free_mib"], od.DEFAULT_TARGET_FREE_MIB)
        self.assertNotIn("release_mib", sent)
        self.assertEqual(tier.calls[0]["url"], "http://127.0.0.1:8010/v1/l2/demote")
        od.demote_bank(Tier(), "http://x", release_mib=128)

    def test_promote_hands_the_banks_back_empty_and_retries_only_a_few_times(self):
        tried = []

        def decide(route, payload):
            if route == "promote":
                tried.append(payload)
                return (503, {"ok": False, "why": "in flight"}) if len(tried) < 3 else (200, {"ok": True})
            return 200, {"ok": True}

        tier = Tier(decide=decide)
        slept = []
        got = od.promote_empty(tier, "http://127.0.0.1:8010", sleeper=slept.append)
        self.assertTrue(got["ok"], got)
        self.assertEqual(got["attempts"], 3)
        self.assertEqual(len(slept), 2, "the retries have to be bounded AND spaced")
        self.assertEqual(tried[0], {"all": True, "mode": "empty"},
                         "mode=empty is the whole point: the seats come back empty, not refilled with the teacher")

    def test_a_door_that_never_answers_is_a_refusal_and_not_a_crash(self):
        tier = Tier(decide=lambda route, payload: (0, {"ok": False, "why": "connection refused"}))
        self.assertFalse(od.demote_bank(tier, "http://127.0.0.1:8010")["ok"])
        slept = []
        dead = od.promote_empty(tier, "http://127.0.0.1:8010", sleeper=slept.append)
        self.assertFalse(dead["ok"])
        self.assertEqual(dead["attempts"], od.PROMOTE_ATTEMPTS)


class OneBakeStartToEnd(unittest.TestCase):
    """The turn itself, in the order the roadmap states it.  Every one of these reads the CALL ORDER."""

    def test_the_order_is_demote_then_promote_then_the_door_then_health(self):
        doc, tier, teacher, root = run_turn()
        self.assertEqual(doc["action"], "installed", doc.get("problems"))
        self.assertTrue(doc["ok"], doc.get("problems"))
        self.assertEqual(tier.order, ["demote", "promote", "cow:install"],
                         "install must land only in the lease_zero window, after the promote")
        self.assertEqual(doc["post_health"], {"ok": True, "skipped": "not asked for"},
                         "the look after an install is an option, not a free hit on a live server")
        self.assertEqual(teacher.reads, [(27, 3)], "one expert read, not a layer walked")
        self.assertEqual(tier.payload("cow:install")[0]["action"], "install")
        self.assertTrue(tier.payload("cow:install")[0]["manifest"].endswith(".manifest.txt"))
        self.assertEqual(tier.payload("health"), [], "the health door is not knocked on unless it was asked for")
        # the work files are gone, the state is not
        self.assertTrue(doc["work_dir"]["removed"])
        self.assertFalse(os.path.isdir(os.path.join(root, "work")))
        state_path = os.path.join(os.path.join(root, "state"), od.STATE_NAME)
        with open(state_path, "r", encoding="utf-8") as handle:
            state = json.load(handle)
        self.assertEqual(state["generation"], 1)
        self.assertEqual(state["last_action"], "installed")
        self.assertEqual(state["turns"][0]["seat"]["layer"], 27)
        self.assertGreater(state["turns"][0]["cos"], 0.90)
        self.assertEqual(state["turns"][0]["rows"][0]["card"], 0)
        self.assertFalse([one for one in os.listdir(os.path.join(root, "state")) if one.endswith(".tmp")],
                         "a temp file beside the state means the replace never happened")

    def test_the_two_files_are_the_packer_s_own_and_the_seat_types_are_the_ledger_s(self):
        doc, tier, _teacher, root = run_turn(keep_work=True)
        self.assertEqual(doc["action"], "installed", doc.get("problems"))
        manifest = tier.payload("cow:install")[0]["manifest"]
        blob = tier.payload("cow:install")[0]["blob"]
        self.assertTrue(os.path.isfile(manifest) and os.path.isfile(blob))
        checked = cow.verify(manifest, blob, packer=packer_or_skip())
        self.assertTrue(checked["ok"], checked.get("why"))
        self.assertEqual(checked["rows_announced"], 2, "one row per card")
        self.assertEqual(os.path.getsize(blob), int(step_of(doc, "pack")["blob_bytes"]))
        self.assertEqual(doc["seat"]["gu_type"], IQ3_XXS)
        self.assertEqual(doc["seat"]["dn_type"], IQ4_NL)
        self.assertEqual(step_of(doc, "fold")["anchor_dim"], 2560)
        self.assertEqual(step_of(doc, "fold")["anchor_ff"], 640)
        self.assertTrue(step_of(doc, "verify")["ok"])
        self.assertGreater(step_of(doc, "cosine")["cos"], step_of(doc, "cosine")["floor"])

    def test_offline_stages_the_two_files_and_never_knocks_on_a_door(self):
        doc, tier, teacher, root = run_turn(base_url="", offline=True, keep_work=True)
        self.assertEqual(doc["action"], "staged", doc.get("problems"))
        self.assertEqual(tier.order, [], "an offline turn must not touch a live tier at all")
        self.assertEqual(len(teacher.reads), 1)
        self.assertEqual(doc["install"]["skipped"].startswith("no base-url"), True)
        self.assertTrue(os.path.isfile(os.path.join(os.path.join(root, "work"),
                                                    "cow_layer27_expert0003.manifest.txt")))

    def test_a_cos_under_the_floor_never_reaches_the_door(self):
        doc, tier, _teacher, _root = run_turn(min_cos=1.0000001)
        self.assertEqual(doc["action"], "rejected", doc)
        self.assertIn("cos", doc["problems"][0])
        self.assertEqual([one for one in tier.order if one.startswith("cow")], [],
                         "bytes nobody vouched for must not be offered")
        self.assertEqual(tier.order, ["demote", "promote"], "the banks still come back, even on a rejection")

    def test_a_demote_that_refuses_writes_nothing_but_still_hands_the_banks_back(self):
        def decide(route, payload):
            return (503, {"ok": False, "why": "no bank can be dropped right now"}) if route == "demote" \
                else (200, {"ok": True})

        doc, tier, teacher, _root = run_turn(tier=Tier(decide=decide))
        self.assertEqual(doc["action"], "aborted", doc)
        self.assertIn("nothing was written", doc["problems"][0])
        self.assertEqual(teacher.reads, [], "a turn with no room does not even read the HDD")
        self.assertEqual(tier.order, ["demote", "promote"], "the finally hands the banks back whatever happened")

    def test_a_lease_at_the_door_is_come_back_later_not_a_failure(self):
        def decide(route, payload):
            if route == "cow:install":
                return 409, {"ok": False, "error": {"type": "model_busy",
                                                    "message": "a demote lease is in flight (lease=1), try again"}}
            return 200, {"ok": True}

        doc, tier, _teacher, _root = run_turn(tier=Tier(decide=decide))
        self.assertEqual(doc["action"], "skipped", doc)
        self.assertEqual(doc["install"]["http_status"], 409)
        self.assertTrue(doc["install"]["answer"]["retryable"], "a lease has to read as 'come back later'")
        self.assertEqual(tier.order, ["demote", "promote", "cow:install"])
        self.assertIn("lease", doc["problems"][0].lower())

    def test_a_door_with_the_ceiling_switch_off_is_unavailable_not_rejected(self):
        def decide(route, payload):
            if route == "cow:install":
                return 400, {"ok": False, "error": {"type": "invalid_request_error",
                                                    "message": "FNX_L3_COW_MIB=0: the engine pins no revised rows"}}
            return 200, {"ok": True}

        doc, tier, _teacher, _root = run_turn(tier=Tier(decide=decide))
        self.assertEqual(doc["action"], "skipped", doc)
        self.assertTrue(doc["install"]["answer"]["unavailable"],
                        "a ceiling that is switched off is not a broken bake")
        self.assertEqual(doc["install"]["http_status"], 400)
        self.assertIn("unavailable", doc["problems"][0])

    def test_a_health_check_that_frowns_puts_the_original_bytes_back(self):
        def decide(route, payload):
            if route == "health":
                return 500, {"ok": False}
            return 200, {"ok": True}

        doc, tier, _teacher, _root = run_turn(post_health=True, tier=Tier(decide=decide))
        self.assertEqual(doc["action"], "reverted", doc.get("problems"))
        self.assertFalse(doc["post_health"]["ok"])
        self.assertEqual(tier.order, ["demote", "promote", "cow:install", "health", "cow:revert", "cow:revert"],
                         "the health look comes after the install, and the revert only after THAT")
        reverts = tier.payload("cow:revert")
        self.assertEqual(len(reverts), 2, "both cards' rows go back, not one")
        self.assertEqual(sorted(one["row"] for one in reverts), ["0:27:3", "1:27:3"])

    def test_a_turn_that_cannot_take_the_lock_knocks_on_no_door(self):
        root = _tmp("turn-lock")
        path = os.path.join(root, "distill.lock")
        held = od.DistillLock(path)
        self.assertTrue(held.acquire()["ok"])
        doc, tier, teacher, _root = run_turn(root=root, lock_path=path)
        self.assertEqual(doc["action"], "skipped")
        self.assertTrue(doc["distill_lock"]["contended"])
        self.assertEqual(tier.order, [], "a contended window means no demote, no promote, no door")
        self.assertEqual(teacher.reads, [])
        held.release()

    def test_no_eligible_seat_costs_no_http_call_and_writes_its_reason(self):
        teacher = Teacher([{"layer": one, "gu": Q2_K, "dn": Q3_K} for one in Q2_0_LAYERS])
        ledger = write_ledger(_tmp("turn-q2"), [(one, IQ3_XXS, Q2_0) for one in Q2_0_LAYERS])
        doc, tier, _teacher, _root = run_turn(teacher=teacher, ledger=ledger, seats="")
        self.assertEqual(doc["action"], "skipped", doc)
        self.assertEqual(tier.order, [])
        self.assertEqual(len(doc["ledger"]["q2_0_layers"]), 9)
        self.assertEqual(len(step_of(doc, "seat_plan")["refused"]), 9)


class TheReconstructionNumber(unittest.TestCase):
    """The floor is only worth having if the number under it is the bytes the engine will read."""

    def setUp(self):
        packer_or_skip(self)
        self.root = _tmp("cos")
        teacher = Teacher([{"layer": 27}])
        got = teacher.read_expert(27, 3)
        self.weights = {"gate": got["gate"], "up": got["up"], "down": got["down"]}
        self.slices = cow.default_slices(cow.MOTHER_SHIP["ff_width"], cow.MOTHER_SHIP["n_cards"])
        packed = cow.pack(got["gate"], got["up"], got["down"], layer=27, expert=3, gu_type=IQ3_XXS,
                          dn_type=IQ4_NL, mode="bake", slices=self.slices, packer=packer_or_skip(),
                          manifest_path=os.path.join(self.root, "m.manifest.txt"),
                          blob_path=os.path.join(self.root, "m.bin"))
        self.rows = packed["rows"]
        self.blob = os.path.join(self.root, "m.bin")

    def test_the_worst_of_the_six_is_what_the_floor_is_compared_against(self):
        measured = od.reconstruction_cosine(blob_path=self.blob, rows=self.rows, weights=self.weights,
                                            gu_type=IQ3_XXS, dn_type=IQ4_NL, slices=self.slices)
        self.assertTrue(measured["ok"], measured.get("why"))
        self.assertEqual(len(measured["per_matrix"]), 6, "two cards times gate, up, down")
        self.assertEqual(measured["cos"], min(one["cos"] for one in measured["per_matrix"]))
        self.assertEqual(measured["worst"], min(measured["per_matrix"], key=lambda one: one["cos"]))
        self.assertGreater(measured["cos"], 0.94, "IQ3_XXS of a dense expert rebuilds at better than 0.94")
        self.assertEqual({one["card"] for one in measured["per_matrix"]}, {0, 1})

    def test_bytes_walked_on_measure_worse_than_bytes_that_were_not(self):
        honest = od.reconstruction_cosine(blob_path=self.blob, rows=self.rows, weights=self.weights,
                                          gu_type=IQ3_XXS, dn_type=IQ4_NL, slices=self.slices)
        with open(self.blob, "rb") as handle:
            raw = bytearray(handle.read())
        gu_bytes, dn_bytes = int(self.rows[0]["gu_bytes"]), int(self.rows[0]["dn_bytes"])
        gate_bytes = gu_bytes // 2
        for row in range(len(self.rows)):
            start = row * (gu_bytes + dn_bytes) + gate_bytes // 2
            for where in range(start, start + 512):
                raw[where] ^= 0xFF           # both cards' gate, so whichever is the worst one has to move
        copy = os.path.join(self.root, "walked.bin")
        with open(copy, "wb") as handle:
            handle.write(bytes(raw))
        hurt = od.reconstruction_cosine(blob_path=copy, rows=self.rows, weights=self.weights,
                                        gu_type=IQ3_XXS, dn_type=IQ4_NL, slices=self.slices)
        self.assertTrue(hurt["ok"], hurt.get("why"))
        gate_of = lambda doc: {one["card"]: one["cos"] for one in doc["per_matrix"] if one["matrix"] == "gate"}
        honest_gate, hurt_gate = gate_of(honest), gate_of(hurt)
        for card in (0, 1):
            self.assertLess(hurt_gate[card], honest_gate[card] - 0.01,
                            "card %d's gate was walked on and the number did not move" % card)
        self.assertLessEqual(hurt["cos"], honest["cos"],
                             "a blob walked on has to measure worse, or the floor is decoration")

    def test_a_row_table_that_does_not_match_the_cards_refuses(self):
        refused = od.reconstruction_cosine(blob_path=self.blob, rows=self.rows[:1], weights=self.weights,
                                           gu_type=IQ3_XXS, dn_type=IQ4_NL, slices=self.slices)
        self.assertFalse(refused["ok"])
        self.assertIn("1 rows were written and 2 cards", refused["why"])

    def test_a_blob_that_ends_early_is_refused_rather_than_measured_as_zero(self):
        short = os.path.join(self.root, "short.bin")
        with open(self.blob, "rb") as handle:
            data = handle.read()
        with open(short, "wb") as handle:
            handle.write(data[:-16])
        refused = od.reconstruction_cosine(blob_path=short, rows=self.rows, weights=self.weights,
                                           gu_type=IQ3_XXS, dn_type=IQ4_NL, slices=self.slices)
        self.assertFalse(refused["ok"])
        self.assertIn("runs past the blob", refused["why"])


class TheStateFile(unittest.TestCase):
    def test_the_state_is_an_atomic_generation_that_remembers_the_previous_turns(self):
        root = _tmp("state")
        path = os.path.join(root, od.STATE_NAME)
        self.assertEqual(od.read_state(path)["state"], "fresh", "a first turn has no history to read")
        first = {"step": od.STEP, "generation": 1, "turns": [{"action": "installed"}]}
        self.assertTrue(od.write_state(path, first)["ok"])
        again = od.read_state(path)
        self.assertEqual(again["generation"], 1)
        self.assertEqual(again["turns"][0]["action"], "installed")
        self.assertTrue(od.write_state(path, {"generation": 2, "turns": []})["ok"])
        self.assertEqual(od.read_state(path)["generation"], 2)
        self.assertEqual([one for one in os.listdir(root) if one.endswith(".tmp")], [])
        with open(path, "w", encoding="utf-8") as handle:
            handle.write("{not json")
        self.assertEqual(od.read_state(path)["state"], "unreadable")

    def test_two_turns_bump_the_generation_and_keep_the_history(self):
        root = _tmp("state-two")
        first = run_turn(root=root)[0]
        self.assertEqual(first["state"]["generation"], 1)
        second = run_turn(root=root)[0]
        self.assertEqual(second["state"]["generation"], 2, "a distiller that cannot count turns cannot roll back")
        with open(os.path.join(os.path.join(root, "state"), od.STATE_NAME), "r", encoding="utf-8") as handle:
            state = json.load(handle)
        self.assertEqual([one["action"] for one in state["turns"]], ["installed", "installed"])


if __name__ == "__main__":
    unittest.main()
