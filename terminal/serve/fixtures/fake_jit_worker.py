"""A stand-in for xmoe_rw's synthesis worker (serve/test_images_jit.py).  It speaks the same NDJSON - pre_evolve /
finalize_and_render / abort / status down stdin, one json event per line up, the same event names as
xmoe_rw/src/xmoe_rw/workers/jit_image_worker.py - and writes the same small PNG finalize asks for, so a test can
watch a whole Think-parallel synthesis turn without torch, a checkpoint or a card.  The test lays it inside a
stand-in checkout at <checkout>/src/xmoe_rw/workers/jit_image_worker.py, beside the package's own __init__ files
and a sibling module, and starts it as `python -m xmoe_rw.workers.jit_image_worker`: like the real worker it reaches
that sibling by relative import, so nothing but the standard library is imported and the module form is the only
form that starts.  A file start - the form serve used before Commit 19 - dies on that import instead.

Every command it accepts carries the pid that accepted it, and STRATA_JIT_SPAWNS=<file> additionally records one
json per process started - its pid, its place in the order they started, and which form it was given ("request" or
"ndjson").  A turn is supposed to talk to one standing drawer over NDJSON and never to a one-shot `--request`
child: those two rows are how a test knows that, rather than guessing from a picture that happened to appear.

STRATA_JIT_CALLS=<file>: every command it accepted, one json per line, so a test can see what serve sent and when.
STRATA_JIT_MOCK=<json>, how the stand-in behaves:
  die_first         only the first process started exits before it read anything; the next one behaves (a drawer
                    that died, and the one serve had to start in its place)
  die_on_start      exits before it has said anything (a worker that never answers)
  die_after_pre     accepts pre_evolve and dies there (it died while it was growing)
  die_mid_render    takes the draw command and dies before the picture exists
  silent            accepts pre_evolve but never says it is ready (and stays alive)
  mute_status       answers every command except "status" (alive, but never able to say so - which is what serve's
                    own startup check has to catch, and the one thing waiting for a picture would not)
  no_png            finalize finishes without writing the picture
  sleep_pre=<s>     how long the grow takes, so a turn can be watched mid-Think
  bg_target_steps   how many learner steps graduation needs (3; a test may want it sooner or later)
  bg_target_cos /
  bg_target_pooled  the two cosines that learner is aiming at (0.9 each)
  bg_no_graduate    it keeps stepping and never opens the gate (a fork that stays immature)
  bg_strategy=<s>   what bg_evolve_status calls the strategy when the request named none
  metrics=<obj>     the self-evolution figures, over the ones its sibling module carries
  post_target_reached
                    whether the after-chapters walk cleared the bar (true) or ran out of its caps (false)
  post_steps /
  post_rolled_back /
  post_before /
  post_after        what that walk says it reached: steps taken, whether it shipped its opening weights, and the
                    two scored points around it
  post_reason       why it stopped

Beside the four draw commands it answers xmoe_rw's five learning-pool ones - fork_l2 / meta_map / pool_status /
bg_evolve_status / linguistic_step - and the two commands of a progressive chapter cycle, rerender_chapters /
post_chapter_evolve - from a ledger it keeps in its own memory, in the shapes the real pool hands
over (ForkRecord.as_dict, L2ForkPool.stats, build_meta_map, _blank_bg_row, _picture_row, post_chapter_evolve), so
serve's pool wiring, its progressive re-draw and its status page are watched against a protocol rather than against
something that only says ok.  A re-draw books nothing new: it paints each chapter the walk remembered, from the one
fork and slot set pinned on the first chapter, at the path the caller named.  Like the real worker it wants
rw_state_dir (or XMOE_RW_STATE_DIR) before it will reach that ledger, and refuses in the same words when neither
names one (xmoe_rw's error rows are "<cmd>: JitWorkerError: <why>", and a worker too old to know the command is
exactly what serve has to survive).  keep_open: true on finalize_and_render or abort means this drawer stays for the
next turn: the process neither exits nor hangs up, and the learner behind the picture starts - one step per
bg_evolve_status ask, which is the real thing seen from serve's side (it polls, it does not share a clock) and makes
graduation decidable instead of a race.  Once both cosines clear, the pool says gated_active and every later picture
comes out with no teacher at all: mode "direct_clip_free", clip_skipped true, teacher_blend 0.0.  A command that
opens a new turn while that learner is running carries the step it was yielded at ("_yielded_at"), because "the
weights were handed over at a step boundary" is the promise under test and must be readable rather than assumed."""
import json
import os
import select
import sys
import time
from pathlib import Path

# ... and the way the real worker reaches its own package: a sibling, by relative import.  The test's stand-in
# checkout puts fake_jit_helper.py there under the name `helper`, which is the whole reason it must be started as
# a module (jit_python) with <checkout>/src on PYTHONPATH (jit_env).
from ..helper import FIGURES, png

CALLS = "STRATA_JIT_CALLS"
SPAWNS = "STRATA_JIT_SPAWNS"
MOCK = "STRATA_JIT_MOCK"

# what this process has been asked to do so far, which is what a "status" answer reports: "new" until something was
# asked, then growing / grown / rendered.  The real worker answers the same question from its own session.
STATE = "new"
# What the learner behind the picture got to, and the forks this process booked.  The real worker keeps the first
# inside its session (jit_synthesis._blank_bg_row, plus the thread that fills it) and the second in
# pool_manifest.json on the SSD; a stand-in that never touches a card has no reason to touch a disk either, so both
# live here and nowhere else.  "graduated" is this file's own flag and is never handed over.
LEARN: dict = {"state": "new", "running": False, "steps": 0, "chunks": 0, "reason": "", "elapsed_sec": 0.0,
               "eval_cos": None, "eval_cos_pooled": None, "fork_id": "", "gated": False, "graduated": False,
               "strategy": ""}
POOL: dict = {}                                     # fork_id -> the record, as the pool would hand it over
BOOKED: list = []                                   # in booking order, which is how this ledger counts turns
T0 = time.monotonic()                               # when this process came up, for elapsed_sec
# The progressive walk, in two halves.  "scenes" is what a re-draw needs to reproduce a chapter - its own prompt,
# tap file, seed and size - and "fork_id" plus "cold_slot_keys" is the one thing that may not move while the walk
# goes on, because chapter two re-drawing chapter one "with what it has learned" is only a fact while the fork and
# the eight seats are the ones chapter one learned on.  The real worker keeps the pair in progressive_pin.json on
# the SSD and the book in jit_synthesis.remember_progressive_scene; this drawer *is* the session, so memory holds
# both for exactly as long as the session does.
PROGRESSIVE: dict = {"fork_id": "", "cold_slot_keys": [], "scenes": []}
# The commands that would open a new turn, and therefore make the learner hand its weights back first
# (jit_synthesis.yield_background).  "status" and the two read-only status commands are not among them: the real
# loop answers those without touching the session or the manifest at all.
# rerender_chapters and post_chapter_evolve are among them: xmoe_rw's own handlers call session.yield_background()
# before drawing a revision and before teaching past the last chapter, so a revision never reads weights that are
# mid-update and never writes a manifest behind a learner.
YIELDS = ("pre_evolve", "finalize_and_render", "abort", "fork_l2", "meta_map", "linguistic_step",
          "rerender_chapters", "post_chapter_evolve")


def settings() -> dict:
    """STRATA_JIT_MOCK as an object; something unreadable is simply no override at all."""
    try:
        got = json.loads(os.environ.get(MOCK) or "{}")
    except ValueError:
        return {}
    return got if isinstance(got, dict) else {}


def emit(row: dict) -> None:
    print(json.dumps(row, ensure_ascii=False), flush=True)


def record(row: dict) -> None:
    """Every accepted command, one line each, in the order it arrived."""
    where = os.environ.get(CALLS)
    if not where:
        return
    try:
        with open(where, "a", encoding="utf-8") as f:
            f.write(json.dumps({**row, "_pid": os.getpid()}, ensure_ascii=False) + "\n")
            f.flush()
    except OSError:
        pass


def spawn(argv: list) -> int:
    """That this process exists, which form it was started as, and which number it is.  The two forms are two
    different promises - a `--request` child answers one command and exits, a standing one is asked a whole turn
    over NDJSON - so "one drawer per turn, spoken to" is a fact read off these rows instead of guessed."""
    form = "request" if "--request" in argv else ("ndjson" if "--ndjson" in argv else "bare")
    where = os.environ.get(SPAWNS)
    if not where:
        return 1
    try:
        before = len(Path(where).read_text(encoding="utf-8", errors="replace").splitlines())
    except OSError:
        before = 0
    try:
        with open(where, "a", encoding="utf-8") as f:
            f.write(json.dumps({"pid": os.getpid(), "ordinal": before + 1, "form": form, "argv": list(argv)},
                               ensure_ascii=False) + "\n")
            f.flush()
    except OSError:
        pass
    return before + 1

def figures(mock: dict) -> dict:
    out = dict(FIGURES)
    if LEARN["graduated"]:
        # the gate opened, so this turn had no teacher to distil from: the real session says so in these three
        # fields, and a test watching for CLIP independence reads them off the "done" row
        out.update({"mode": "direct_clip_free", "clip_skipped": True, "teacher_blend": 0.0})
    over = mock.get("metrics")
    if isinstance(over, dict):
        out.update(over)
    return out


def there(value) -> bool:
    """Whether the file the request named really exists (a tap that never landed is worth reporting)."""
    return bool(value) and str(value) != "None" and Path(str(value)).is_file()


def paint(row: dict, mock: dict) -> bool:
    """finalize_and_render / oneshot: the picture at out_png, unless the mock says there is none.  -> landed?"""
    out = str(row.get("out_png") or "")
    if not out or out == "None" or mock.get("no_png"):
        return False
    try:
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        Path(out).write_bytes(png(int(row.get("width") or 1024), int(row.get("height") or 1024),
                                  int(row.get("seed") or 0), str(row.get("prompt") or "")))
        return True
    except (OSError, ValueError):
        return False


def slot_keys(row: dict) -> list:
    """The seats a fork was grown on, spelled the way a report spells them.

    A request hands them over as [layer, expert] pairs (serve/images.py parse_cold); a report hands them over as
    "L0/E13" strings.  A drawer handed neither pins the pair it has always drawn on: what a revision has to keep
    is the same eight seats across every chapter of one walk, not whichever spelling happened to arrive."""
    out: list = []
    for item in (row.get("cold_experts") or []):
        if isinstance(item, (list, tuple)) and len(item) >= 2:
            out.append(f"L{item[0]}/E{item[1]}")
        elif isinstance(item, dict) and "layer" in item and "expert" in item:
            out.append(f"L{item['layer']}/E{item['expert']}")
        elif isinstance(item, str) and item.strip():
            out.append(item.strip())
    return out or ["L0/E13", "L0/E59"]


def pin(row: dict) -> dict:
    """The one fork and the one slot set of this walk: taken on the first chapter, never moved after it."""
    if not PROGRESSIVE["fork_id"]:
        PROGRESSIVE["fork_id"] = str((BOOKED[-1] if BOOKED else {}).get("fork_id")
                                     or LEARN["fork_id"] or "F00001")
    if not PROGRESSIVE["cold_slot_keys"]:
        PROGRESSIVE["cold_slot_keys"] = slot_keys(row)
    return {"fork_id": PROGRESSIVE["fork_id"], "cold_slot_keys": list(PROGRESSIVE["cold_slot_keys"])}


def remember(row: dict) -> dict:
    """Book the chapter this command was drawing, so a later revision may ask for it again.

    Off the walk nothing is booked at all - xmoe_rw's _remember_scene opens with that same guard - and a command
    that named no scene names no chapter.  What gets kept is the request rather than a copy of the page: a re-draw
    has to reproduce the chapter apart from the weights, so the prompt, seed and size are the chapter's own.
    pre_evolve and finalize_and_render of one chapter land on the same tag; the fuller of the two replaces the
    other instead of booking the story twice, which is how the real one avoids a second entry per chapter."""
    if not bool(row.get("progressive_rerender")):
        return {}
    name = str(row.get("scene_tag") or "").strip()
    if not name:
        return {}
    out = str(row.get("out_png") or "")
    scene = {"tag": name, "prompt": str(row.get("prompt") or ""), "seed": row.get("seed"),
             "width": row.get("width"), "height": row.get("height"), "steps": row.get("steps"),
             "out_png": out if out and out != "None" else ""}
    for at, old in enumerate(PROGRESSIVE["scenes"]):
        if old["tag"] != name:
            continue
        if scene["out_png"] or not old["out_png"]:
            PROGRESSIVE["scenes"][at] = scene
        return dict(scene)
    PROGRESSIVE["scenes"].append(scene)
    return dict(scene)


def out_pngs(row: dict) -> dict:
    """`renders` as a scene-tag -> output-path map.  serve/images.py sends the bare map; the list of
    {tag, out_png} rows is the other shape xmoe_rw's worker accepts.  Neither at all means nowhere to draw."""
    if isinstance(row.get("renders"), dict):
        return {str(k): str(v) for k, v in row["renders"].items() if v}
    out: dict = {}
    for item in (row.get("renders") or []):
        if isinstance(item, dict) and item.get("tag") and (item.get("out_png") or item.get("path")):
            out[str(item["tag"])] = str(item.get("out_png") or item.get("path"))
    return out


def redraw(tag: str, row: dict, mock: dict) -> dict:
    """One remembered chapter, drawn again with the weights the walk has reached, in _picture_row's shape.

    teacher_blend is 0.0 by definition: progressive mode ships every frame from the expert alone, so a revision
    history is a history of one painter.  A scene whose file is gone answers ok=false with the reason, which is
    what keeps one lost chapter from failing the whole re-draw (xmoe_rw's loop does the same per scene)."""
    scene = next((s for s in PROGRESSIVE["scenes"] if s["tag"] == tag), None)
    if scene is None:
        return {"tag": tag, "ok": False, "error": f"this drawer has no scene {tag!r} to draw again"}
    where = str(out_pngs(row).get(tag) or "")
    if not where:
        return {"tag": tag, "ok": False, "error": f"no output path was named for {tag!r}"}
    landed = paint(dict(scene, out_png=where), mock)
    fig = figures(mock)
    return {"tag": tag, "ok": bool(landed), "path": where if landed else "",
            "seed": scene.get("seed"), "teacher_blend": 0.0, "prompt": scene["prompt"],
            "fork_id": pin(row)["fork_id"], "cold_slot_keys": list(pin(row)["cold_slot_keys"]),
            "cos_cond": fig.get("eval_cos"), "cos_pooled": fig.get("eval_cos_pooled", 0.8642),
            "delta_cos_cond": fig.get("eval_delta_cos", 0.9),
            "delta_cos_pooled": fig.get("eval_delta_cos_pooled", 0.85),
            "delta_rel_mse_cond": fig.get("eval_delta_rel_mse_cond", 0.12),
            "png": {"ok": bool(landed)}}


def walk(row: dict, mock: dict) -> dict:
    """What the after-chapters teaching pass reached, as jit_synthesis.post_chapter_evolve reports it.

    Whether the bar was cleared or the two caps ran out first is the branch serve has to tell apart, so
    STRATA_JIT_MOCK names it: post_target_reached, post_steps, post_rolled_back, and post_before / post_after
    rows of the six readings plus the quality the walk judged them by.  Untouched, this drawer clears the bar in
    forty steps - the shape a chapter cycle's final four pictures are drawn from."""
    reached = bool(mock.get("post_target_reached", True))
    wanted = num(row.get("target_score"), 0.90)
    limit = num(row.get("rel_mse_ceiling"), 0.25)
    cap = int(num(row.get("max_steps"), 800))
    steps = int(num(mock.get("post_steps"), 40 if reached else cap))
    after = {"loss": 0.021, "cos_cond": 0.9123, "cos_pooled": 0.8642, "delta_cos_cond": 0.9012,
             "delta_cos_pooled": 0.85, "delta_rel_mse_cond": 0.12}
    if not reached:
        after.update({"loss": 0.31, "cos_cond": 0.71, "cos_pooled": 0.69, "delta_cos_cond": 0.66,
                      "delta_cos_pooled": 0.61, "delta_rel_mse_cond": 0.44})
    for key in after:
        after[key] = round(float(after[key]), 6)
    before = {key: round(float(after[key]) - (0.2 if key.startswith("delta") or key.startswith("cos") else 0.3),
                         6) for key in after}
    over_before, over_after = mock.get("post_before"), mock.get("post_after")
    if isinstance(over_before, dict):
        before = dict(over_before)
    if isinstance(over_after, dict):
        after = dict(over_after)
    for row_, scenes in ((before, len(PROGRESSIVE["scenes"])), (after, len(PROGRESSIVE["scenes"]))):
        row_.setdefault("scenes", scenes)
        row_.setdefault("target", wanted)
        row_.setdefault("rel_mse_ceiling", limit)
        if row_.get("quality") is None:
            four = [row_.get(k) for k in ("cos_cond", "cos_pooled", "delta_cos_cond", "delta_cos_pooled")
                    if isinstance(row_.get(k), (int, float))]
            row_["quality"] = round(min(four), 6) if four else None
    reason = str(mock.get("post_reason") or ("all four cosines and the length term cleared the bar"
                                             if reached else f"out of room: {steps} steps"))
    return {"ran": True, "steps": steps, "before": before, "after": after,
            "final_target_reached": reached,
            "rolled_back": bool(mock.get("post_rolled_back", False)), "reason": reason,
            "target_score": wanted, "budget_s": num(row.get("budget_s"), 180.0),
            "max_steps": cap, "rel_mse_ceiling": limit}


def flags_of(argv: list) -> dict:
    """--flag and --flag <value>, the way the real worker reads them; anything else is ignored."""
    out: dict = {}
    i = 0
    while i < len(argv):
        if argv[i].startswith("--"):
            if i + 1 < len(argv) and not argv[i + 1].startswith("--"):
                out[argv[i]] = argv[i + 1]
                i += 2
            else:
                out[argv[i]] = True
                i += 1
        else:
            i += 1
    return out


def num(value, default: float = 0.0) -> float:
    """A float, or `default` when the caller sent something that is not one.  A ledger ask is never worth dying
    over: the real handlers read the same optional numbers the same forgiving way."""
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def keep_open(row: dict) -> bool:
    """keep_open, spelled either way (a bool, or the text a shell hands it)."""
    raw = row.get("keep_open")
    if isinstance(raw, str):
        return raw.strip().lower() in ("1", "true", "yes", "on")
    return bool(raw)


def state_dir(row: dict) -> str:
    """Where this worker's learning pool is: the request first, then XMOE_RW_STATE_DIR.  "" when neither names
    one, which is the real _state_dir_of's reason to refuse - paths come from the caller, never from this file."""
    return str(row.get("rw_state_dir") or os.environ.get("XMOE_RW_STATE_DIR") or "").strip()


def refuses(cmd: str, row: dict) -> str:
    """Why this pool command cannot reach the ledger, word for word as xmoe_rw's error rows give it; "" means go.
    The directory is checked before the request itself, exactly as open_pool() does it, so a caller that forgot
    rw_state_dir learns that first rather than that its origin_key was empty."""
    if cmd != "bg_evolve_status" and not state_dir(row):
        return (f"{cmd}: JitWorkerError: {cmd} needs rw_state_dir (or XMOE_RW_STATE_DIR) to reach the learning "
                "pool")
    if cmd == "fork_l2" and not str(row.get("origin_key") or "").strip():
        return ('fork_l2: JitWorkerError: fork_l2 needs origin_key, the expert it was cloned from ("L12/E88")')
    if cmd == "linguistic_step" and not (row.get("h_post_path") or row.get("hidden_post_path")):
        return ("linguistic_step: JitWorkerError: linguistic_step needs h_post_path, the vessel hidden state to "
                "read back toward")
    return ""


def booked(origin: str, row: dict) -> dict:
    """One fired host expert, booked as a learning fork - what pool.fork_from_l2 returns.  The child is its own
    slot: the parent's L1 promotion is recorded and changes nothing here, which is the whole design (a fork the
    inference cache no longer evicts).  A graduated learner books new forks already gated, because that is the
    state its own ledger reached."""
    fork_id = f"F{len(POOL) + 1:05d}"
    turn = len(BOOKED)
    rec = {"fork_id": fork_id, "origin_key": str(origin), "origin_slot": None,
           "track": str(row.get("track") or "modality_gen"),
           "state": "gated_active" if LEARN["graduated"] else "maturing",
           "prefill_weight": num(row.get("prefill_weight")), "l1_promoted": bool(row.get("l1_promoted", True)),
           "seed_key": str(row.get("seed_key") or ""), "nearest_fork_id": str(row.get("nearest_fork_id") or ""),
           "created_turn": turn, "last_used_turn": turn, "score": 0.0, "score_pooled": 0.0,
           "steps": int(LEARN["steps"]), "gate_note": "", "weights": {}, "history": [], "meta": {}}
    POOL[fork_id] = rec
    BOOKED.append(rec)
    return dict(rec)


def ledger(row: dict) -> dict:
    """The pool as pool.stats() hands it over, plus the per-track view run_pool_status asks for."""
    states = ("forked", "maturing", "gated_active", "archived", "pruned")
    tracks = ("modality_gen", "linguistic_rw")
    per = {track: {state: 0 for state in states} for track in tracks}
    for rec in POOL.values():
        if rec["state"] in per.setdefault(rec["track"], {}):
            per[rec["track"]][rec["state"]] += 1
    pool = {"format": "xmoe.l2_fork_pool.1", "dir": state_dir(row), "turn": len(BOOKED), "seq": len(POOL),
            "max_slots": 64, "live": len(POOL), "ledger": len(POOL), "keys": 0, "evictions": 0,
            "tracks": per,
            "forks": [{"fork_id": rec["fork_id"], "origin_key": rec["origin_key"], "track": rec["track"],
                       "state": rec["state"], "score": rec["score"], "score_pooled": rec["score_pooled"],
                       "steps": rec["steps"], "l1_promoted": rec["l1_promoted"], "has_weights": False,
                       "idle_turns": 0, "seeded_from": rec["nearest_fork_id"]} for rec in POOL.values()],
            "pruned": []}
    wanted = str(row.get("track") or "").strip()
    named = [wanted] if wanted in tracks else list(tracks)
    return {"pool": pool, "forks_by_track": {track: [dict(rec) for rec in POOL.values()
                                                     if rec["track"] == track] for track in named}}


def brief(row: dict) -> dict:
    """The weight-free brief build_meta_map writes for the thinker: which forks this family has, how good each is,
    and what to do with it.  No weights move, so this is safe to ask of a worker mid-draw."""
    top = max(1, int(num(row.get("top_k"), 4.0)))
    rows = []
    for rec in BOOKED[:top]:
        gated = rec["state"] == "gated_active"
        rows.append({"fork_id": rec["fork_id"], "track": rec["track"], "origin_key": rec["origin_key"],
                     "state": rec["state"], "sim": 0.91 if gated else 0.42,
                     "proficiency": 1.0 if gated else 0.5, "steps": rec["steps"], "idle_turns": 0,
                     "action": "activate" if gated else "mature"})
    return {"probe_dim": 2560, "turn": len(BOOKED), "live": len(POOL),
            "best_sim": rows[0]["sim"] if rows else 0.0, "action": rows[0]["action"] if rows else "fork",
            "candidates": rows,
            "thresholds": {"activate_cos": 0.88, "mature_cos": 0.75, "bypass_floor": 0.5},
            "hint": ("a graduated fork of this family can draw on its own" if rows and rows[0]["action"] ==
                     "activate" else "this family is still maturing; keep the teacher for now")}


def learner(mock: dict) -> dict:
    """One step of the learner that matures a fork after the picture went out.

    The real one runs on its own thread and is heard from by polling; this one steps when it is asked.  From serve's
    side that is the same observable thing - every bg_evolve_status ask finds the fork further along - and it makes
    graduation a fact a test can reach instead of a race against a machine's speed.  Both cosines clearing is what
    opens the gate: the row says graduated, the pool says gated_active for every fork this worker booked, and from
    there on a draw needs no teacher at all.
    """
    if not LEARN["running"]:
        return bg_row(mock)
    LEARN["steps"] += 1
    LEARN["chunks"] += 1
    want = max(1, int(num(mock.get("bg_target_steps"), 3.0)))
    target = num(mock.get("bg_target_cos"), 0.9)
    pooled = num(mock.get("bg_target_pooled"), 0.9)
    gone = LEARN["steps"] / want
    LEARN["eval_cos"] = round(0.5 + gone * (target - 0.5), 4)
    LEARN["eval_cos_pooled"] = round(0.45 + gone * (pooled - 0.45), 4)
    if LEARN["steps"] < want or mock.get("bg_no_graduate"):
        LEARN["state"] = "running"
        LEARN["reason"] = f"step {LEARN['steps']} of {want}: neither cosine has reached its target"
        return bg_row(mock)
    LEARN.update({"state": "graduated", "running": False, "gated": True, "graduated": True,
                  "reason": "both cosines cleared the gate; the fork draws without a teacher"})
    for rec in BOOKED:
        rec.update({"state": "gated_active", "score": LEARN["eval_cos"], "score_pooled": LEARN["eval_cos_pooled"],
                    "steps": LEARN["steps"], "gate_note": LEARN["reason"]})
    return bg_row(mock)


def bg_row(mock: dict) -> dict:
    """LEARN as jit_synthesis.bg_evolve_status() reports it: the blank progress row plus the strategy and the two
    targets.  "graduated" is this stand-in's own bookkeeping and never reaches the pipe."""
    row = {key: value for key, value in LEARN.items() if key != "graduated"}
    row["strategy"] = str(LEARN["strategy"] or mock.get("bg_strategy") or "background_after_clip")
    row["target_cos"] = num(mock.get("bg_target_cos"), 0.9)
    row["target_pooled"] = num(mock.get("bg_target_pooled"), 0.9)
    row["elapsed_sec"] = round(time.monotonic() - T0, 3)
    return row


def one_shot(row: dict, mock: dict) -> int:
    """--request <file>: the whole turn inside one process that exits, which is what a synthesis turn that started
    nothing early falls back to."""
    emit({"event": "pre_evolve_accepted", "cmd": "oneshot", "mode": figures(mock)["mode"], "state": "growing",
          "clip_skipped": False, "sequence": 1, "decision": {}})
    emit({"event": "pre_evolve_ready", "cmd": "oneshot", **figures(mock)})
    ok = paint(row, mock)
    emit({"event": "done", "cmd": "oneshot", "ok": ok, **figures(mock)})
    return 0 if ok else 1


def handle(line: str, mock: dict) -> int | None:
    """One command line.  None means keep reading; a number is how the worker ends, which is what --idle-exit-s and
    a closed stdin would otherwise have had to wait for."""
    try:
        row = json.loads(line)
    except ValueError:
        emit({"event": "error", "error": "the command is not json"})
        return 1
    if not isinstance(row, dict):
        emit({"event": "error", "error": "the command is not an object"})
        return 1
    cmd = str(row.get("cmd") or "")
    if LEARN["running"] and cmd in YIELDS:
        # somebody is still maturing a fork, and this command is about to use those weights: the learner hands them
        # back at a step boundary first (xmoe_rw's yield_background).  The step it stopped at rides along in the
        # recorded row, so "the handover was clean" is something a test can read instead of something it hopes.
        row["_yielded_at"] = int(LEARN["steps"])
    record(row)
    return dispatch(row, cmd, mock)


def dispatch(row: dict, cmd: str, mock: dict) -> int | None:
    """The command table.  The five pool commands answer and stay for the next line, as the real loop does; the draw
    commands end the worker unless keep_open says the learner behind the picture still has work to do."""
    global STATE
    if cmd == "status":
        # the real loop answers this without building or touching a session, which is why serve may ask it first
        if not mock.get("mute_status"):
            emit({"event": "status", "state": STATE})
    elif cmd in ("fork_l2", "meta_map", "pool_status", "bg_evolve_status", "linguistic_step"):
        # xmoe_rw's learning-pool side: answer, and never end the turn (jit_image_worker's own rule, and the reason
        # serve can ask for the ledger between two steps of one Think).  An unknown-to-the-checkout command comes
        # back as an error row with the same shape, which is what a turn has to survive.
        why = refuses(cmd, row)
        if why:
            emit({"event": "error", "cmd": cmd, "error": why})
        elif cmd == "fork_l2":
            emit({"event": "fork_l2_ok", "cmd": cmd, "ok": True, "fork": booked(str(row.get("origin_key")), row),
                  "pool": ledger(row)["pool"], "manifest": str(Path(state_dir(row)) / "pool_manifest.json")})
        elif cmd == "pool_status":
            emit({"event": "pool_status_ok", "cmd": cmd, "ok": True, **ledger(row)})
        elif cmd == "meta_map":
            emit({"event": "meta_map_ok", "cmd": cmd, "ok": True, **brief(row)})
        elif cmd == "bg_evolve_status":
            emit({"event": "bg_evolve_status_ok", "cmd": cmd, "ok": True, **learner(mock)})
        else:
            grew = booked(str(row.get("origin_key") or row.get("fork_id") or ""), dict(row, track="linguistic_rw"))
            emit({"event": "linguistic_step_ok", "cmd": cmd, "ok": True,
                  "linguistic": {"fork_id": grew["fork_id"], "alpha": 0.0, "gate": "held",
                                 "steps": int(LEARN["steps"]), "reason": "no card, no vessel: the gate stays shut"},
                  "fork": grew, "pool": ledger(row)["pool"]})
    elif cmd == "pre_evolve":
        STATE = "growing"
        emit({"event": "pre_evolve_accepted", "cmd": cmd, "mode": figures(mock)["mode"], "state": "growing",
              "clip_skipped": False, "sequence": 1, "decision": {},
              "hidden_pre_exists": there(row.get("hidden_pre_path")),
              "cold_experts": row.get("cold_experts") or [], "threaded": bool(row.get("threaded")),
              "bootstrap_prompts": len(row.get("bootstrap_prompts") or [])})
        # booked here, while the tap the vessel wrote is still in front of us: chapter four may ask for this
        # chapter by name hours later, and the pair that must not move is pinned on the way in
        remember(row)
        pin(row)
        if mock.get("die_after_pre"):                     # it died mid-grow, before anything was ready
            return 0
        time.sleep(float(mock.get("sleep_pre") or 0))
        if not mock.get("silent"):
            STATE = "grown"
            emit({"event": "pre_evolve_ready", "cmd": cmd, **figures(mock)})
    elif cmd == "finalize_and_render":
        if mock.get("die_mid_render"):                    # it died between the ask and the picture
            return 0
        remember(row)                                     # the fuller half of the same chapter, by the same tag
        ok = paint(row, mock)
        STATE = "rendered"
        emit({"event": "done", "cmd": cmd, "ok": ok,
              "h_post_exists": there(row.get("h_post_path")), **figures(mock)})
        if ok and keep_open(row):
            # the caller already has its picture.  The drawer stays, and the learner behind it starts: the idle
            # window between two requests is spent maturing the fork, which is the whole point of
            # background_after_clip (the real worker does this after done, so nothing here can cost the png)
            LEARN.update({"state": "running", "running": True, "steps": 0, "chunks": 0, "reason": "",
                          "strategy": str(row.get("evolve_strategy") or "background_after_clip"),
                          "fork_id": BOOKED[-1]["fork_id"] if BOOKED else str(LEARN["fork_id"])})
            return None
        return 0 if ok else 1
    elif cmd == "abort":
        emit({"event": "aborted", "cmd": cmd, "reason": str(row.get("reason") or ""), **figures(mock)})
        # even a turn that drew nothing leaves its learner running when asked: the forks it booked this turn are
        # still worth maturing, and the next request is the one that takes the weights back
        return None if keep_open(row) else 0
    elif cmd in ("rerender_chapters", "post_chapter_evolve"):
        # The progressive walk's two commands.  Like the pool commands they answer and stay: the drawer is still
        # standing on the same weights, the chapter cycle has more to ship after this answer, and neither command
        # may end the turn.  Both need a session - a drawer that never tapped a chapter has nothing to draw again
        # and nothing learned to keep teaching - and refuse in xmoe_rw's own words when asked too early, which is
        # the error row serve has to survive with its chapters already shipped.
        if STATE == "new":
            emit({"event": "error", "cmd": cmd,
                  "error": f"{cmd}: JitWorkerError: {cmd} needs a session: this worker has not drawn a chapter "
                           "yet, so it has nothing to continue from"})
        elif cmd == "rerender_chapters":
            wanted = row.get("tags") or [s["tag"] for s in PROGRESSIVE["scenes"]]
            if isinstance(wanted, str):
                wanted = [wanted]
            images = [redraw(str(tag), row, mock) for tag in wanted]
            emit({"event": "rerender_chapters_ok", "cmd": cmd,
                  "ok": bool(images) and all(bool(item.get("ok")) for item in images),
                  "revision": str(row.get("revision") or ""), "images": images,
                  "progressive": {"fork_id": PROGRESSIVE["fork_id"],
                                  "cold_slot_keys": list(PROGRESSIVE["cold_slot_keys"]),
                                  "scenes": [dict(s) for s in PROGRESSIVE["scenes"]]}})
        else:
            emit({"event": "post_chapter_evolve_ok", "cmd": cmd, "ok": True, "post_chapter": walk(row, mock),
                  "progressive": {"fork_id": PROGRESSIVE["fork_id"],
                                  "cold_slot_keys": list(PROGRESSIVE["cold_slot_keys"]),
                                  "scenes": [dict(s) for s in PROGRESSIVE["scenes"]]}})
    else:
        emit({"event": "error", "error": f"no such command: {cmd!r}"})
        return 1
    return None


def ndjson(mock: dict, idle: float = 0.0) -> int:
    """Commands until a terminal one, until stdin closes, or until `idle` seconds go by with nothing asked - the
    same three ways the real loop ends, and the reason it reads stdin by itself (select, then a raw read, then its
    own buffer) instead of through the text wrapper: only a reader that owns the wait can time out between
    commands and free the card without anybody telling it to."""
    global STATE
    if mock.get("die_on_start"):
        return 0
    buf, since = "", time.monotonic()
    while True:
        wait = 0.2
        if idle and idle > 0:
            left = idle - (time.monotonic() - since)
            if left <= 0:
                emit({"event": "idle_timeout", "state": STATE, "reason": f"idle for more than {idle:g} s"})
                return 0
            wait = min(wait, left)
        if not select.select([sys.stdin], [], [], wait)[0]:
            continue
        chunk = os.read(0, 65536)
        if not chunk:
            emit({"event": "eof", "state": STATE, "reason": "stdin closed before the turn was settled"})
            return 0
        buf += chunk.decode("utf-8", "replace")
        while "\n" in buf:
            line, _, buf = buf.partition("\n")
            if line.strip():
                since = time.monotonic()    # the real loop re-arms its idle timer on every command it reads
            code = handle(line, mock)
            if code is not None:
                return code


def main(argv: list) -> int:
    mock = settings()
    ordinal = spawn(argv)
    flags = flags_of(argv)
    if "--request" in flags:
        try:
            row = json.loads(Path(str(flags["--request"])).read_text(encoding="utf-8"))
        except (OSError, ValueError) as e:
            print(f"cannot read the request: {e}", file=sys.stderr, flush=True)
            return 2
        record(row)
        return one_shot(row if isinstance(row, dict) else {}, mock)
    if "--ndjson" not in flags:
        print(f"usage: {Path(sys.argv[0]).name} --ndjson [--idle-exit-s N] | --request <file>", file=sys.stderr)
        return 2
    if mock.get("die_first") and ordinal <= 1:
        # only the first drawer of a run walks away before it read a word; the one that replaces it behaves, so what
        # a test watches is whether serve noticed the first one was gone and asked the second the same questions
        return 0
    return ndjson(mock, float(flags.get("--idle-exit-s") or 0))


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
