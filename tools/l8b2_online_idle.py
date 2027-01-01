#!/usr/bin/env python3
"""Step 8b-3: one inference process, no restart - answer, distil in the idle window, hot-swap the delta back in.

Step 8b-2's pilot proved the parts and paid for each one with a boot: pass A on one process, pass B on a second, and
the delta folded by a third, because `FNX_PF_DELTA_FOLD_SRC` had exactly one reader per process - engine.cu's
`NatState::fold_src_done`.  The asset was ready at 20:31 and the engine that could use it had booted at 20:12
(logs/tmp/s8b2_pilot/strata-tp.log:2458).  What the operator asked for is the other order, and it is the point of the
step: keep the answers coming, learn from them while the card is idle, and let the *same* process fold what it
learned - in milliseconds, with no conversation thrown away.

So this runner talks to one live server and never stops it:

    door     GET  /health, POST /v1/l8/tap {action:status}     the tap must be armed (src/l8_tap.cpp)
    windows  POST /v1/l8/tap {action:rotate}                   hand a window over instead of rebooting for its rows
    forward  the coding set at temperature 0                   h_pre / h_post, and the before score
    hinted   the same prompts with a reference in front        h_post_target, still the same process
    idle     /health still 200, the fold door answers, the RTX 5070 has room   (l8b2_distill.py:112-140 owns the three
                                                                guards; the fold door takes the FIFO, so no window of
                                                                the LLM's was in flight when it answered)
    distil   tools/l8b2_distill.py inside the 768 MiB frame, one seat at a time
    swap     POST /v1/l2/fold {action:reload, ledger:..}       Engine::fold_source_reload, took_ms not a boot
    prove    the same prompts again: `fired` / `fired_rows` grown (a row registered and a difference added are two
                                                                different facts - logs/work.log:20217-20220 is why
                                                                those two columns exist), answers moved and not
                                                                regressed, and the process is the one we started with.
                                                                If `fired` stands still the answer says why:
                                                                `arena_seats` (0 without FNX_PF_DELTA_FOLD_SEAT, and a
                                                                short prompt streams no row to fold at all) and
                                                                `no_mirror` (streamed rows refused for want of a base
                                                                to check) -- sfnx.cpp:245-250, l2_pf.cu's fold_plan
    back     POST /v1/l2/fold {action:reload}                  no ledger: the boot's own answer, again live

`ok` is recomputed at the end from what actually happened (`judge`) and the exit code follows it.  Nothing here
replaces the shipping binary, starts production's 8010, or edits the frozen harness.
"""
from __future__ import annotations

import argparse
import glob as _glob
import json
import os
import sys
import time
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
WORK = os.path.dirname(os.path.dirname(REPO))
sys.path.insert(0, HERE)
import l8_contract as kc          # noqa: E402
import l8_fork as lf              # noqa: E402  (group_runs: exactly what one bank is allowed to hold)
import l8_teacher as lt           # noqa: E402  (the question sets, the prompt shape, and one ask)
import l8b2_distill as b2         # noqa: E402  (the card guards, and the solver this cycle calls)
import l8b2_pilot as pilot        # noqa: E402  (http / solver / tap / ledger helpers, reused verbatim)

# The build this cycle needs: L2FOLD and L8TAP are new words, and a server that never learned them answers 400
# rather than swapping.  The stage moved again for the seat door (FNX_PF_DELTA_FOLD_SEAT): 0837ca79 is 8fd3c579 plus
# that door and the two status figures that say why a `fired` stands still, and 1230bff3 is 0837ca79 plus the half
# that was still missing: the same LOWRANK_DELTA added onto a *decode* window too (src/l2_dec.cu's fold_window),
# counted apart from the prompt pass as `dec_fired` / `dec_fired_rows`.  Gate B: cuobjdump -arch sm_75 against
# logs/tmp/s3i_res.txt, 0 diff lines, 3,542 symbols unchanged, 0 added symbols, 0 new kernels and no new stream
# (logs/tmp/s8b12_gateB.txt).  04112f5a is that with the decode window armed from its three knobs rather than from
# the tier's own answer: the worker opens at engine.cu:888 while the tier is wired later (engine.cu:1107/1141 ->
# prefill.cu:1348), so 1230bff3 never allocated the window's tables and answered dec_fired 0 beside a prompt-side
# fired of 240 (logs/tmp/s8b12_online/run.json).  Gate B again 0 diff lines and 3,542 symbols unchanged
# (logs/tmp/s8b13_gateB.txt).  4d116f12 is that with the zero boot's two speed fixes: the page drain weighed as
# the swap growth since the last look rather than as VmSwap's level (src/zero_boot.hpp's parse_swap_gate and
# src/model.cpp's delta), and the tier's re-lay allowed to raise a newcomer out of the model's own file when no
# page-locked row backs it (src/l2_offload.cu, FNX_L2_DYN_FILE / FNX_L2_DYN_FILE_N).  Host side only -- Gate B
# again 0 diff lines against logs/tmp/s3i_res.txt, 3,542 symbols unchanged, added 0, and the sm_75 device SASS
# byte for byte what it was (logs/tmp/s8b23_gateB.txt).  5eeee89e is that with the re-lay's first-tier question asked
# of the CARDS' SEAT PLAN as well as of the loader's snapshot: under FNX_ZERO_BOOT that snapshot (model.hpp:242) is
# all -1 for the life of the run, so once the idle refill had seated every card seat it had both "l2: dyn" lines
# still counted 0 rows the 2080 Ti cards answer, and offered the hottest of them -- rows the first tier already
# answers -- as 5070 newcomers over a 2,970-seat arena (grow_state_8010/strata-tp.log, logs/tmp/s8b25_step2a_fullwarm_bench.log).
# src/l2_relay_undo.hpp's held_by_a_first_tier_seat, src/l2_offload.cu's l1_plan. Host side only -- Gate B again 0
# diff lines against logs/tmp/s3i_res.txt, 3,542 symbols unchanged, added 0, and the sm_75 device SASS byte for byte
# what it was (logs/tmp/s8z_b1b4_gateB.txt).  The shipping binary is 443db..., and this cycle never copies anything over it.
STAGE_MD5_WANTED = "4a37856c91c3dc789682304c18693ab1"   # Gate B of the Step 8z generalized M3c turn (logs/tmp/s8z_gen_m3c_gateB.txt)
SHIP_MD5_WANTED = "443db65350dbde071a851c9350f419be"
DEFAULT_SEATS = "24:370"
CODING_SET = os.path.join(HERE, "l8_bench_coding.jsonl")
CONFIRM_SET = os.path.join(HERE, "l8_bench_general.jsonl")
SEED = 20261228
ADOPTED_LEDGER_NAME = "fold_source_adopted.txt"


def log(line):
    sys.stderr.write("l8b2o: %s\n" % line)
    sys.stderr.flush()


class CycleAbort(Exception):
    """The caller asked this cycle to give the slot back where it stands -- a boundary, not a crash.

    A live cycle owns one inference slot for as long as it asks questions, and the *caller* (the idle loop, or the
    operator's SIGTERM) is the one that knows a real request is waiting.  It hands this run a callback that answers
    "" while the slot is still ours and a reason once it is not; every question boundary below asks it, and a reason
    raises this type.  The way-back reload at the end of main() is what the raise is for: an interrupted cycle lands
    the engine on the ledger it stood on before the cycle, in one `L2FOLD reload`, and writes `interrupted` so the
    loop can tell an unfinished measurement from a broken pipeline.  The loop's escalation alarm raises this same type
    when a cycle is stuck somewhere with no boundary at all (tools/l8b2_idle_loop.py), which is why it lives here."""


def check_abort(abort, where=""):
    """Ask the owner of the slot whether this cycle may keep going.  A reason raises CycleAbort."""
    if abort is None:
        return ""
    reason = str(abort() or "")
    if reason:
        raise CycleAbort("%s%s" % (reason, (" at %s" % where) if where else ""))
    return reason


class HandoverLost(Exception):
    """A window hand-over came back without naming the window it closed, and no number may be guessed for it.

    Every solver argument and every pair row this cycle builds is a GLOB made from one number - the generation the
    engine just closed (`window_glob` below) - so a hand-over that answers nothing is not an empty window: its bytes
    exist and nobody has their name.  The live grow run of 2027-01-01 is exactly this shape: the same door was
    answering `0: ...: timed out` all around the cycle (`grow_state_8010/grow_loop.log:3121-3131`), one rotate
    answered nothing, the cycle printed `window None ... closed with None row(s):` as if that were a normal close,
    and then died two lines later in `int(None)` - `TypeError: int() argument must be a string, a bytes-like object
    or a real number, not 'NoneType'` - which reached `state.json` as `"reason": ""`.  This type stops the same way
    and says the same fact in one readable sentence, with the door's own status in it and no traceback needed.
    """


# One hand-over at the engine's boundary closes a window, flushes two leaves and opens the next one, and on a busy
# box 45 s (the plain door timeout this cycle used) is not enough to wait for that: the grow run above lost gen_0006
# to it.  These three numbers are the door's patience - a longer wait, a small FINITE retry, and a backoff that
# leaves the engine's own queue room between attempts.  They are constants on purpose: an operator tunes them at the
# desk, and a cycle that retried forever would hold the inference slot past the idle loop's own alarm.
TAP_TURN_TIMEOUT_S = 180.0
TAP_TURN_TRIES = 3
TAP_TURN_BACKOFF_S = 2.0

# Worth a second attempt: nothing answered at all, or a front-end that failed on its own.  A 400 or a 503 that
# carried a sentence IS the diagnosis (l8b2_pilot.py:165-194), and asking again would only hear it twice.
TAP_TURN_RETRY_HTTP = (0, 408, 429, 500, 502, 503)


def port_of(base_url):
    """The port one base URL names - 8002 by default.  Production's 8010 is never booted or stopped here."""
    text = str(base_url or "").strip().rstrip("/")
    tail = text.split("//")[-1]
    if ":" in tail:
        try:
            return int(tail.rsplit(":", 1)[1].split("/")[0])
        except ValueError:
            return 0
    return 80


def fold_ask(action, ledger=""):
    """One POST /v1/l2/fold body: `status` reads the ledger's book, `reload` swaps it - and no ledger is the way back."""
    body = {"action": str(action)}
    if ledger:
        body["ledger"] = str(ledger)
    return body


def tap_ask(action):
    return {"action": str(action)}


def stop_ours(proc, port, run_json):
    """Hand back a stage this cycle started - always, and written down.

    `--boot` means this run owns the process, so owning it ends when the run does.  The desk run of 2026-12-29 died
    in a tuple unpack and left its own 8002 holding the GPU, because the stop lived at the end of a straight-line
    main() that the exception jumped over."""
    out = pilot.stop(proc, int(port), (run_json,) if run_json else ())
    out["problems"] = []
    if out.get("port_still_open"):
        out["problems"].append("port %s is still LISTEN %s s after the stop: the stage this run started is holding "
                               "the GPU (launcher pid %s)" % (port, out.get("waited_s"), out.get("launcher_pid")))
    log("stage %s: %s (port still open=%s, waited %s s)" % (out.get("launcher_pid"), out.get("how"),
                                                             out.get("port_still_open"), out.get("waited_s")))
    return out


def answer_at(base_url, path, body, timeout=45.0):
    """One POST to this server's own door, kept as an answer and never as an exception.

    A refusal is the diagnosis, and the desk learned that twice: `pilot.http_json` returns the status the server sent
    and the body with it (l8b2_pilot.py:147-181), but a front-end 400 carries only {"error": {"message": ...}} and no
    `why` at all (terminal/serve/server.py:10519), while a refused reload carries the engine's own `why` beside
    every column (server.py:10522-10526).  Reading only `why` is what turned a 400 into "answered 400: " with nothing
    after the colon."""
    code, answer, ms = pilot.http_json("%s%s" % (str(base_url).rstrip("/"), path), body, timeout=timeout)
    got = {"http": code, "took_ms": ms}
    if isinstance(answer, dict):
        got.update({k: v for k, v in answer.items() if k != "error"})
        why = str(answer.get("why") or "")
        if not why:
            err = answer.get("error")
            why = str((err or {}).get("message") if isinstance(err, dict) else (err or ""))
    else:
        got["answer_text"] = str(answer)[:900]
        why = str(answer)[:300]
    got["why"] = why[:400]
    got["ok"] = bool(got.get("ok"))
    got["problems"] = [] if got["ok"] else ["POST %s answered %s: %s" % (path, code, got["why"] or "nothing said")]
    return got


def whole_number(value):
    """The number a door answered, or None when it answered no number at all.

    `int(None)` raises TypeError, and TypeError carries nothing about the door that failed: that is how the live grow
    run of 2027-01-01 turned one slow hand-over into a crash with an empty reason (`grow_loop.log:3129-3131`).  Read
    the number here so the caller can name the door instead of the exception type."""
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, int):
        return int(value)
    if isinstance(value, float):
        return int(value) if float(value).is_integer() else None
    text = str(value).strip()
    if not text:
        return None
    try:
        return int(text)
    except ValueError:
        return None


def answer_turn(base_url, path, body, timeout=None, tries=None, backoff=None, abort=None):
    """`answer_at` with a finite patience for a door that is busy rather than refusing.

    A window hand-over is NOT idempotent: an attempt that was answered too late may have closed the window already,
    and the attempt that does answer names the one after it.  Retrying is still the right trade - the alternative is
    a whole cycle stopped by one slow flush - so the cost is written down rather than hidden: `turn_attempts` counts
    the attempts, `turn_notes` holds one line per failed attempt, and `needed_retries` is set the moment a second
    attempt was spent.  Every caller that asked rows into a window reads those fields and refuses to trust a glob it
    cannot account for.  Between attempts the cycle asks its guard, so a caller who wants the inference slot back is
    obeyed before the third timeout instead of after it."""
    limit = max(1, int(TAP_TURN_TRIES if tries is None else tries))
    nap = max(0.0, float(TAP_TURN_BACKOFF_S if backoff is None else backoff))
    wait_for = float(TAP_TURN_TIMEOUT_S if timeout is None else timeout)
    notes, got = [], {}
    for attempt in range(1, limit + 1):
        got = answer_at(base_url, path, body, timeout=wait_for)
        got["turn_attempts"] = attempt
        if got.get("ok") or int(got.get("http") or 0) not in TAP_TURN_RETRY_HTTP or attempt >= limit:
            break
        notes.append("attempt %d of %d answered http %s: %s"
                     % (attempt, limit, got.get("http"), got.get("why") or "nothing said"))
        check_abort(abort, "POST %s, between attempt %d and %d" % (path, attempt, attempt + 1))
        if nap > 0.0:
            time.sleep(nap)
            nap *= 2.0
    got["turn_notes"] = notes
    got["needed_retries"] = bool(notes)
    if notes and not got.get("ok"):
        got["problems"] = list(got.get("problems") or []) + [
            "POST %s never answered after %d attempt(s) - %s" % (path, limit, "; ".join(notes))]
    return got


def window_glob(out_dir, gen):
    """One window's leaves, named the way the writer names them (src/l8_tap_rules.hpp:file_of_window).

    Window 0 is the boot's own and keeps the old names (`l8tap-dim2560-card0.bin`); from window 1 the number sits in
    front of the card (`l8tap-dim2560-g1-card0.bin`).  Naming one generation is the difference between reading this
    cycle's rows and reading an hour of somebody else's: `l8b2_distill.py:309-316` gathers a whole directory, so a
    directory is never passed here."""
    number = whole_number(gen)
    if number is None:
        # The live grow run of 2027-01-01 died here with `int(None)`. Guessing 0 would have pointed the solver at
        # the BOOT's own leaves - somebody else's hour of rows - which is worse than stopping.
        raise HandoverLost("the tap leaves cannot be named: the hand-over answered generation %r, and only the "
                           "generation the engine closed tells this cycle's rows from an hour of somebody else's"
                           % (gen,))
    if number <= 0:
        return os.path.join(out_dir, "l8tap-dim*-card*.bin")
    return os.path.join(out_dir, "l8tap-dim*-g%s-card*.bin" % number)


def seat_counts(reply):
    """`seat_0=24:370:555:1493` from one L8TAP answer -> {`24:370`: rows}."""
    out = {}
    for key, value in sorted((reply or {}).items()):
        if not str(key).startswith("seat_"):
            continue
        parts = str(value).split(":")
        if len(parts) != 4:
            continue
        try:
            out["%d:%d" % (int(parts[0]), int(parts[1]))] = int(parts[2])
        except ValueError:
            continue
    return out


def window_leaves(reply, prefix="file_"):
    """The leaves one L8TAP answer names: `file_k=` the window it closed, `next_file_k=` the one it opened."""
    return sorted(str(value) for key, value in sorted((reply or {}).items())
                  if str(key).startswith(prefix) and str(value).strip())


def reference_answers(set_path):
    """{id: the solution an item carries} -- the corrections a live cycle learns from.

    `l8_teacher.py:57` accepts a `reference` key and the grader never reads it, so a set that carries one grades
    exactly as it did before Step 8b-4 while the hinted pass gets the fixed answer in front of it.  That is the shape
    of experience an online server actually collects: a user, or a test, correcting what the mother got wrong.
    `--allow-self-hint` cannot do this at all, because it only ever references an answer that already graded correct
    (l8b2_online_idle's own `ok_ids`), so it carries no correction and the difference has nothing new to fit."""
    out = {}
    for item in lt.load_items(set_path):
        text = str(item.get("reference") or "").strip()
        if text:
            out[str(item.get("id") or "")] = text
    return out


def seat_asset_prefix(seat):
    """The leaf name one seat's solver has to cut under, so N seats cannot write over each other.

    See `pilot.distill_argv`: the delta bank and the staging GGUF are both named by `--asset-prefix`, not by the seat
    (l8b2_distill.py:664, :921, :926 / l8_fork.py:394-396).  A per-seat prefix keeps the leaves apart while the ledger
    keeps referring to them through one `${L8B2_OUT}` / one `${ZB128_L8_OUT}` -- bank128.hpp:1069-1090 takes
    `${NAME}/leaf` and refuses `..`, and engine.cu's resolve_ref joins it onto the exported directory."""
    return "l8b2-%s" % str(seat).replace(":", "-")


def bundle_asset_prefix(seats):
    """The leaf name a *bundle* cuts under, so it cannot write over one seat's leaves in the same directory.

    Same rule as `seat_asset_prefix`: the delta bank and the identity staging leaf are both named from
    `--asset-prefix` (l8b2_distill.py's plan / l8_fork.staging_path_for, l8_fork.py:394-396), and one bundle of four
    seats writes one bank -- a shared prefix would put it on top of a single seat's bank from an earlier cycle."""
    return "l8b2b-%s" % str(seats[0]).replace(":", "-")


def bundle_ledger_path(out_dir, seats):
    """One fold ledger for one bundle: N lines over one delta bank and one base digest."""
    layer, expert = str(seats[0]).split(":")
    return os.path.join(out_dir, "graduates_bundle_%s_%s_x%d.txt" % (layer, expert, len(seats)))


def bundle_json_path(out_dir, seats):
    """The solver's own book for a bundle, named after the bundle rather than after one seat."""
    layer, expert = str(seats[0]).split(":")
    return os.path.join(out_dir, "distill_bundle_%s_%s_x%d.json" % (layer, expert, len(seats)))


def bundle_preflight(mother_gguf, seats, rank):
    """Whether these seats can share one bank at this rank, answered from the mother's header alone.

    `l8_fork.group_runs` (l8_fork.py:218-241) cuts one bank per maximal run of neighbouring experts inside one
    layer, and a bank's own row count is what bounds its rank (bank_split.hpp:2475).  A cycle that only learned that
    from the solver would have spent five minutes asking questions and rotating windows first, so the runner asks the
    same two questions here -- and the `--dry-run` plan answers them too."""
    geom = b2.mother_geometry(mother_gguf)
    nexp = int(geom["experts"])
    pairs = []
    for one in seats:
        layer, expert = str(one).split(":")
        pairs.append({"layer": int(layer), "expert": int(expert)})
    runs = lf.group_runs(pairs, nexp)
    why = ""
    if len(runs) != 1 or len(runs[0]["experts"]) != len(seats):
        why = ("%s lays out as %d run(s) of neighbouring experts inside one layer (l8_fork.py:218-241), and one bank "
               "is one run: a bundle needs consecutive experts of one layer, for example "
               "24:370,24:371,24:372,24:373 -- or keep --rank 1, and these seats each cut a bank of their own"
               % (",".join(seats), len(runs)))
    elif int(rank) > min(len(seats), int(b2.RANK_MAX_FOLD)):
        why = ("rank %d over %d seat row(s) is above what one bank can carry (rank <= min(N, %d): the basis is the "
               "bank's meta row, bank_split.hpp:2475; the fold's ceiling is DA_RANK_MAX, delta_apply.hpp:44)"
               % (int(rank), len(seats), int(b2.RANK_MAX_FOLD)))
    cut = b2.bundle_cut_rules(mother_gguf, [(one["layer"], one["expert"]) for one in pairs])
    if not why and not cut["ok"]:
        why = cut["why"]
    return {"can": not why, "why": why, "runs": len(runs), "experts_per_layer": nexp, "chans": int(geom["chans"]),
            "cut": cut, "rows": [kc.row_of(one["layer"], one["expert"], nexp) for one in pairs]}


def code_token_items(set_path, keep_ids, answers, out_path, max_new_tokens=1):
    """The question with the correct code pasted *after* it, and `max_tokens` pinned at one.

    `--distill-code-tokens` is the third pass on the same correction: instead of recording what the seat does while
    it reads the question, it records what the seat does while it reads the **answer** -- the tokens that write the
    code are the tokens an answer is made of.  Both sides of a pair carry the same code block in the same place (the
    end of the prompt) and the reference hint still rides in *front* of everything (`l8b2_pilot.py:622`), so the
    suffix `l8b2_distill.py:pair_rows` joins on runs through question and code together and `shift` stays the hint's
    own length: the alignment formula does not move.

    Nothing is generated.  `max_tokens` rides on the item because `ask_texts` prefers the item's own number
    (`l8b2_online_idle.py:434`), so the endpoint prefills the whole answer and answers one token: a pair costs two
    short round trips, and the one token it answers is not a gradeable answer -- `pass_hinted` says so."""
    keep = set(str(one) for one in keep_ids)
    out = []
    for row in pilot.read_jsonl(set_path):
        if str(row.get("id") or "") not in keep:
            continue
        one = dict(row)
        ref = str(((answers or {}).get(str(row.get("id") or "")) or "")).strip()
        one["prompt"] = "%s\n\nReference solution (write exactly this yourself):\n%s\n" % (
            str(row.get("prompt") or ""), ref)
        one["max_tokens"] = int(max_new_tokens)
        out.append(one)
    pilot.write_jsonl(out_path, out)
    return out_path, len(out)


SOLVER_BOOKS = {"mse_before": ("distilled", "before_mse"), "mse_after": ("distilled", "after_mse"),
                "removed_pct": ("distilled", "removed_pct"), "elapsed_s": ("distilled", "seconds"),
                "peak_alloc_mib": ("distilled", "peak_alloc_mib"),
                "peak_reserved_mib": ("distilled", "peak_reserved_mib"),
                "peak_vram_mib": ("distilled", "peak_alloc_mib"),
                "card_used_delta_mib": ("distilled", "card_used_delta_mib"),
                "encode_rc": ("crystallized", "encode_rc"), "crc_problems": ("crystallized", "crc_problems"),
                "restoration_rel_l2": ("crystallized", "restoration_rel_l2"),
                "delta_bank": ("crystallized", "bank"), "base_bank": ("base", "bank")}


def read_solver_books(got, one):
    """Copy the figures a solver run left in its JSON onto the row the reader sees -- one seat or a bundle of seats.

    `l8b2_distill.py` answers in its own books, `distilled` / `crystallized` / `base`, and a flat name read off the
    top level is None; the bundle writes the same three books with the aggregate figures, so one mapping serves
    both."""
    for name, (book, key) in SOLVER_BOOKS.items():
        where = (got or {}).get(book)
        if isinstance(where, dict) and key in where:
            one[name] = where[key]


def narrow_items(set_path, keep_ids, out_path):
    """The same questions, minus the ones a pass does not have to answer again.

    Every column the grader reads travels with the row (l8_teacher.py:74 `load_items`), so only the set of ids moves
    and `--focus-failed` cannot quietly change what "correct" means for the questions that stay."""
    keep = set(str(one) for one in keep_ids)
    out = [row for row in pilot.read_jsonl(set_path) if str(row.get("id") or "") in keep]
    pilot.write_jsonl(out_path, out)
    return out_path, len(out)


def leaf_name(item_id):
    """A question id as one safe file leaf: the ids are readable slugs, and a path must not read them back wrong."""
    cleaned = "".join(ch if (ch.isalnum() or ch in "-_.") else "-" for ch in str(item_id or "item"))
    return cleaned[:64] or "item"


def pair_manifest_path(out_dir):
    """Where one cycle's per-question pairs are written down, for `l8b2_distill.py --tap-pairs`."""
    return os.path.join(out_dir, "tap_pairs.json")


def merge_jsonl(paths, out_path):
    """Several single-question sets or responses as one file, in the order they were asked."""
    rows = []
    for one in paths or []:
        if os.path.exists(one):
            rows.extend(pilot.read_jsonl(one))
    pilot.write_jsonl(out_path, rows)
    return out_path, len(rows)


def pair_seat_totals(windows, key):
    """{seat: rows} summed over the pair windows.

    `l2: dyn` moves seats between the cards and the tier while the process runs, so a seat can answer three of six
    questions: the union is what the fit reads, and the number that gates a seat is that union, not one window."""
    out = {}
    for one in windows or []:
        for seat, rows in (one.get(key) or {}).items():
            out[str(seat)] = int(out.get(str(seat)) or 0) + int(rows or 0)
    return out


def keep_named_pair(win, item, where, pairs_doc):
    """True when a pair's window can be named; a hand-over that cannot name its own window stops the cycle.

    A manifest row is a pair of GLOBS, and a glob built from a window nobody named points either at nothing or at
    somebody else's rows -- the exact 8b-4 defect the per-question shape exists to avoid.  So an unnamed hand-over
    raises HandoverLost (fail-closed, carrying the door's own sentence), and a hand-over that only answered after a
    retry is LEFT OUT of the manifest: the attempt that timed out may have closed the window the question was asked
    into, and the attempt that answered may be naming the near-empty one that followed it.  Both facts go into
    `pairs.problems`, which `judge` reads, so a dropped pair is news and not a silence.
    """
    answer = win or {}
    if not answer.get("gen_named"):
        raise HandoverLost("%s: %s" % (where, (answer.get("problems") or ["the door answered nothing"])[0]))
    if answer.get("needed_retries"):
        why = ("%s needed %s attempt(s) to answer (%s), so the rows asked into it may sit in the window the first "
               "reply never named: this pair is left out of the manifest"
               % (where, answer.get("turn_attempts"),
                  "; ".join(str(one) for one in (answer.get("turn_notes") or []))))
        pairs_doc["problems"] = list(pairs_doc.get("problems") or []) + [why]
        pairs_doc.setdefault("dropped", []).append({"item": str(item), "where": where, "why": why})
        return False
    return True


def grade_only(port, set_path, responses, json_out, tag):
    """Grade answers that were already asked, in the shape `pilot.ask_grade` answers.

    The per-question hinted asks are taken by `ask_texts`, which writes the grader's own record shape (l8_teacher's
    `ask` plus the id), so the hinted side is still scored -- it is scored from the merged per-question files instead
    of from a second whole-set pass, which would open a thirteenth window and mix it the way 8b-4 did."""
    lines, rc = pilot.sh([sys.executable, os.path.join(HERE, "l8_teacher.py"), "grade", "--set", set_path,
                          "--responses", responses, "--json-out", json_out], timeout=900.0)
    doc = kc.load_json(json_out)[0] if os.path.exists(json_out) else None
    rows = (doc or {}).get("rows") or []
    return {"tag": tag, "collect_rc": 0, "grade_rc": rc, "responses": responses, "grade": json_out,
            "pass_at_1": (doc or {}).get("pass_at_1"), "passed": (doc or {}).get("passed"),
            "broken": (doc or {}).get("broken"), "answered": (doc or {}).get("answered"),
            "ok_ids": sorted(str(one.get("id") or "") for one in rows if one.get("ok")),
            "sha_responses": pilot.md5_of(responses) if os.path.exists(responses) else "",
            "tail": [str(one) for one in (lines or [])][-3:], "graded_from": "the per-question hinted windows"}


def shift_row(before, after, label, gate=False):
    """One side against the other, in one block a person can read: what moved, what fixed, what broke.

    `gate` is the difference between reporting a shift and certifying one.  An experience set that gains is the hope
    of the step; a held-out set that *loses* is the thing that has to fail the run, because a difference that only
    memorised the prompts it was fed is worse than no difference at all."""
    out = {"label": label, "before_pass_at_1": (before or {}).get("pass_at_1"),
           "after_pass_at_1": (after or {}).get("pass_at_1"), "before_sha": (before or {}).get("sha_responses"),
           "after_sha": (after or {}).get("sha_responses"), "before_broken": (before or {}).get("broken"),
           "after_broken": (after or {}).get("broken"), "fixed_ids": [], "broke_ids": [], "problems": []}
    try:
        hit, got = float(out["before_pass_at_1"]), float(out["after_pass_at_1"])
    except (TypeError, ValueError):
        out["problems"].append("%s: a pass@1 that is not a number (%s -> %s)"
                               % (label, out["before_pass_at_1"], out["after_pass_at_1"]))
        return out
    out["delta"] = round(got - hit, 6)
    out["fixed_ids"] = sorted(set(str(one) for one in ((after or {}).get("ok_ids") or []))
                              - set(str(one) for one in ((before or {}).get("ok_ids") or [])))
    out["broke_ids"] = sorted(set(str(one) for one in ((before or {}).get("ok_ids") or []))
                              - set(str(one) for one in ((after or {}).get("ok_ids") or [])))
    out["improved"] = got > hit + 1e-9
    out["regressed"] = got < hit - 1e-9
    if gate and out["regressed"]:
        out["problems"].append("%s went down: pass@1 %s -> %s (%s broke)"
                               % (label, out["before_pass_at_1"], out["after_pass_at_1"],
                                  ", ".join(out["broke_ids"]) or "nothing named"))
    if gate and int(out["after_broken"] or 0) > int(out["before_broken"] or 0):
        out["problems"].append("%s: more broken answers after the swap: %s -> %s"
                               % (label, out["before_broken"], out["after_broken"]))
    return out


def idle_proof(health_code, fold_reply, free_mib, floor=b2.VRAM_FLOOR_MIB):
    """Why the solver may start now, or what says it may not.

    The server is not stopped, so "idle" is the engine's own boundary: the fold door is an exchange that waits on the
    same FIFO a reload waits on (terminal/serve/server.py), so when it answers, no window was decoding.  The card is
    the other half - the solver fails closed below its floor (l8b2_distill.py:131-140), and saying so first is what
    keeps a full card from being a torch allocation crash three minutes later."""
    answered = fold_reply if isinstance(fold_reply, dict) else {}
    out = {"health": int(health_code), "server_up": int(health_code) == 200,
           "fold_door_ok": bool(answered.get("ok")), "fold_armed": answered.get("armed"),
           "free_mib": free_mib, "floor_mib": int(floor), "problems": []}
    if not out["server_up"]:
        out["problems"].append("the inference server answered /health %s, and this cycle may not stop it" % health_code)
    if not out["fold_door_ok"]:
        out["problems"].append("POST /v1/l2/fold {action:status} did not answer ok, so no quiet boundary was proven")
    # `armed` is the tier's own word (sfnx.cpp:229 `l2_num("armed", fold_armed())`, which is l2_pf.cu:2960's
    # s.fold_on), and it arrives as the number 1/0 - _l2_parse only turns ok / met / enabled / l2_pf_active /
    # pf_bypassed into booleans.  A process that booted without FNX_PF_DELTA_SWAP answers status ok=1 armed=0, and
    # then every reload is refused by engine.cu:2362 ("the tier is not folding"): a registry to swap, no tier to add
    # onto.  Asking it now is the difference between naming that here and losing the cycle to a fired counter.
    if "armed" in answered and not int(answered.get("armed") or 0):
        out["problems"].append("the fold door answers but armed=0: this process never wired a fold "
                               "(FNX_PF_DELTA_FOLD needs FNX_PF_DELTA_SWAP beside it), so a reload has nothing to "
                               "add an answer onto")
    if free_mib is None:
        out["problems"].append("nvidia-smi --id=%s did not answer for free memory, so the solver's floor cannot be "
                               "checked at all" % b2.GPU_UUID)
    elif int(free_mib) < int(floor):
        out["problems"].append("%s holds %s MiB free and the floor is %s: the idle window is not big enough to "
                               "distil in" % (b2.GPU_UUID, free_mib, floor))
    return out


def why_still_flat(answer):
    """The tier's own two words for a `fired` that will not move (sfnx.cpp:245-250).

    A plan used to fold only a row the pass *streams*, and a prompt shorter than the tier's stream floor streams
    nothing: the Step 3 run prints "3060 experts to card 2 (3060 resident, 0 streamed" beside its 4-row and 62-row
    passes (logs/tmp/gatec_step1/run/20261222-133005/s3bon/strata-tp.log:160,171).  The desk run of 2026-12-29 had a
    seat that answered on the tier 1,104 times in one window and a difference that rode 0 times, and nothing in the
    answer said which of the two reasons it was (logs/tmp/s8b3_online/run.json).  `arena_seats` is how many seats the
    last plan wired from the arena -- 0 unless the boot carried FNX_PF_DELTA_FOLD_SEAT=1 -- and `no_mirror` how many
    streamed rows it refused because no page-locked copy of their base could be checked.  A stage built before those
    two fields existed answers neither, and that in itself is an answer: it is the stage, not the ledger."""
    try:
        seats = int((answer or {}).get("arena_seats") or 0)
        nomirror = int((answer or {}).get("no_mirror") or 0)
    except (TypeError, ValueError):
        return ""
    if not seats and not nomirror:
        return (" (the last plan wired 0 arena seat(s) and refused 0 streamed row(s): a prompt that streams nothing "
                "needs FNX_PF_DELTA_FOLD_SEAT=1 in the boot, and a stage that answers neither predates it)")
    return " (the last plan wired %d arena seat(s) and refused %d streamed row(s) for want of a base mirror)" % (
        seats, nomirror)


def fired_delta(before, after):
    """How many times a difference really went onto an answer between two reads of the same process.

    Both counters live in the tier and only ever go up, which makes them two facts at once: whether the delta is
    riding on the answers, and whether the process under this port is still the process we started with."""
    out = {"before_fired": None, "after_fired": None, "before_fired_rows": None, "after_fired_rows": None,
           "delta": 0, "problems": [],
           # Step 8b-5 split one figure in two: `fired` counts the additions a *prompt* pass sent out and
           # `dec_fired` the additions a *decode* window sent out, so the two pairs sit side by side here and one
           # read of run.json says which half of an answer moved.  An engine older than those columns answers
           # without them, which is "not reported" - not a zero, and not a failure.
           "dec_reported": False, "before_dec_fired": None, "after_dec_fired": None,
           "after_dec_fired_rows": None, "dec_delta": None, "dec_problems": []}
    try:
        out["before_fired"] = int((before or {}).get("fired") or 0)
        out["after_fired"] = int((after or {}).get("fired") or 0)
        out["before_fired_rows"] = int((before or {}).get("fired_rows") or 0)
        out["after_fired_rows"] = int((after or {}).get("fired_rows") or 0)
    except (TypeError, ValueError):
        out["problems"].append("the fold status answer carries fired / fired_rows that are not numbers")
        return out
    if out["after_fired"] < out["before_fired"] or out["after_fired_rows"] < out["before_fired_rows"]:
        out["problems"].append("the tier's fold counters went backwards (%s -> %s additions): a live process counts "
                               "up, so one that reset is a different process" % (out["before_fired"],
                                                                                 out["after_fired"]))
        return out
    out["delta"] = out["after_fired"] - out["before_fired"]
    if out["delta"] <= 0:
        out["problems"].append("the ledger loaded and the tier added a difference 0 more times: nothing is riding on "
                               "the answers, whatever the reload answered (logs/work.log:20217-20220)"
                               + why_still_flat(after))
    if "dec_fired" in (after or {}):
        try:
            out["dec_reported"] = True
            out["before_dec_fired"] = int((before or {}).get("dec_fired") or 0)
            out["after_dec_fired"] = int(after.get("dec_fired") or 0)
            out["after_dec_fired_rows"] = int(after.get("dec_fired_rows") or 0)
        except (TypeError, ValueError):
            out["dec_problems"].append("the fold status answer carries dec_fired / dec_fired_rows that are not "
                                       "numbers")
            return out
        if out["after_dec_fired"] < out["before_dec_fired"]:
            out["dec_problems"].append("the tier's decode fold counters went backwards (%s -> %s additions): a live "
                                       "process counts up, so one that reset is a different process"
                                       % (out["before_dec_fired"], out["after_dec_fired"]))
            return out
        out["dec_delta"] = out["after_dec_fired"] - out["before_dec_fired"]
        if out["dec_delta"] <= 0:
            out["dec_problems"].append(
                "the prompt pass folded and the decode windows added a difference 0 more times, so the tokens of an "
                "answer are still the mother's own (FNX_PF_DELTA_FOLD_DEC=0 asks for that shape on purpose)"
                + why_still_flat(after))
    return out


def same_process(pid, pid_alive_end, fold_gen_before, fold_gen_after, tap_gen_before, tap_gen_after):
    """The no-restart proof.  A pid when we hold one, and the engine's own counters when we do not.

    Both generations live in the process and a restart sends them back to 0, so two counters moving forward across a
    cycle is a process that stayed up; the pid is stronger, and `--engine-pid` or `--boot` supplies one."""
    out = {"pid": int(pid or 0), "pid_alive_end": pid_alive_end, "fold_gen": [int(fold_gen_before),
                                                                              int(fold_gen_after)],
           "tap_gen": [int(tap_gen_before), int(tap_gen_after)], "restarts": 0, "problems": [], "evidence": []}
    if int(pid or 0) > 0:
        if pid_alive_end is False:
            out["restarts"] = 1
            out["problems"].append("pid %s is gone at the end: the process this cycle started is not the one that "
                                   "answered its reload" % pid)
        else:
            out["evidence"].append("pid %s answered at both ends of the cycle" % pid)
    if int(fold_gen_after) < int(fold_gen_before) or int(tap_gen_after) < int(tap_gen_before):
        out["restarts"] = max(1, out["restarts"])
        out["problems"].append("a counter inside the engine went down (fold %s -> %s, tap %s -> %s): only a new "
                               "process starts again at zero" % (fold_gen_before, fold_gen_after, tap_gen_before,
                                                                  tap_gen_after))
    if not out["evidence"]:
        out["evidence"].append("no pid was named, so the two generations are the proof: fold %s -> %s, tap %s -> %s"
                               % (fold_gen_before, fold_gen_after, tap_gen_before, tap_gen_after))
    return out


def outputs_changed(before_texts, after_texts):
    """Did the delta move an answer, and did anything come back empty?

    Read at temperature 0 (l8_teacher.ask sends the number it is given, :264), because five 8b-2 desk runs compared
    a `before` against a `before` and got a different sha every time: an unpinned ask is not a measurement."""
    ids = sorted(set(list(before_texts or {})) | set(list(after_texts or {})))
    changed = [one for one in ids if (before_texts or {}).get(one) != (after_texts or {}).get(one)]
    return {"asked": len(ids), "changed": len(changed), "changed_ids": changed,
            "empty_ids": [one for one in ids if not str((after_texts or {}).get(one) or "").strip()]}


def ask_texts(base_url, set_path, out_path, tag, temperature, max_tokens, reasoning="", timeout_s=600.0):
    """One pass of a question set, answered and written as a response JSONL: {id: text}, plus what it cost.

    Deliberately not `pilot.ask_grade`: the swap comparison needs the same questions, answered the same way, on both
    sides - and a grader is not what proves an answer moved.  The coding set is still graded, below."""
    items = lt.load_items(set_path)
    parent = os.path.dirname(os.path.abspath(out_path))
    if parent:
        os.makedirs(parent, exist_ok=True)
    rows, problems = [], []
    for item in items:
        got, why = lt.ask(base_url, item, temperature=float(temperature),
                          max_tokens=int(item.get("max_tokens") or max_tokens), reasoning_effort=reasoning,
                          timeout_s=float(timeout_s))
        if got is None:
            problems.append("%s: %s" % (item.get("id"), why))
            rows.append({"id": str(item.get("id") or ""), "content": "", "tag": tag})
            continue
        row = dict(got)
        row["id"] = str(item.get("id") or "")
        row["tag"] = tag
        rows.append(row)
    pilot.write_jsonl(out_path, rows)
    texts = {}
    for row in rows:
        body = str(row.get("content") or "")
        texts[row["id"]] = body if body.strip() else str(row.get("reasoning_content") or "")
    prompt_tokens = {}
    for row in rows:
        try:
            prompt_tokens[str(row.get("id") or "")] = int(row.get("prompt_tokens") or 0)
        except (TypeError, ValueError):
            prompt_tokens[str(row.get("id") or "")] = 0
    return texts, {"tag": tag, "responses": out_path, "asked": len(rows), "sha_responses": pilot.md5_of(out_path),
                   "out_tokens": sum(int(row.get("completion_tokens") or 0) for row in rows),
                   "prompt_tokens": prompt_tokens,
                   "elapsed_s": round(sum(float(row.get("elapsed_s") or 0) for row in rows), 1),
                   "problems": problems}


def window_problems(closed_rows, gen, label):
    """A window that hands the solver nothing is a failure, and not an empty pass.

    The offline pilot got away with asking because it rebooted for every window; a live cycle that rotates into a
    window the seat never fired in is holding a 64-byte header and calling it data (logs/work.log:20211-20215)."""
    try:
        rows = int(closed_rows or 0)
    except (TypeError, ValueError):
        return ["window %s (%s) answered %r rows, and a window either has a number or it has a problem"
                % (gen, label, closed_rows)]
    if rows <= 0:
        return ["window %s (%s) closed with 0 rows: the seat fired on none of this pass's prompts, so the solver "
                "would be handed a 64-byte header" % (gen, label)]
    return []


def judge(doc):
    """`ok` is what happened, not what was planned - and a plan that cannot name its own parts is not a plan."""
    problems = []
    if doc.get("dry_run"):
        problems.extend(doc.get("dry_run_problems") or [])
    else:
        for key in ("startup_problems", ):
            problems.extend(doc.get(key) or [])
        # every key here is one main() really writes.  `apply` and `rollback` used to be spelled here while the run
        # kept `apply_step` / `rollback` in locals, so a refused reload and a failed way back were problems nobody
        # collected; the two confirm asks keep theirs in *_meta, because ask_texts answers (texts, meta).
        for key in ("idle", "pairs", "distill", "apply", "decision", "rollback", "coding", "shift", "fired",
                    "same_process",
                    "confirm_before_meta", "confirm_after_meta", "final_health", "stage_stop"):
            problems.extend((doc.get(key) or {}).get("problems") or [])
        if doc.get("interrupted"):
            problems.append("the cycle was interrupted: %s" % doc["interrupted"])
        elif doc.get("aborted"):
            problems.append("the cycle raised %s" % doc["aborted"])
        if doc.get("tap_door"):
            problems.extend((doc.get("tap_door") or {}).get("problems") or [])
        for window in (doc.get("windows") or {}).values():
            problems.extend(window.get("problems") or [])
    # a fact can be seen twice on purpose - the difference never firing belongs to the apply step and to `fired` -
    # and a reader counting lines should not read one failure as two
    seen, ordered = set(), []
    for one in problems:
        if str(one) in seen:
            continue
        seen.add(str(one))
        ordered.append(one)
    doc["problems"] = ordered
    doc["ok"] = not ordered
    return doc


def solve_bundle(distill, args, seats, solver_ns, solver_python, tap_a, tap_b, tap_pairs):
    """One solver call for a bundle: N neighbouring seats, one base bank, one rank, one fold ledger.

    The per-seat loop distills each seat into a bank of its own, and a one-row bank carries rank 1 at most
    (bank_split.hpp:2475).  A bundle asks the solver to fork the seats together, which is what makes rank 2 / 4 legal
    -- the same tier basis MiB, one shared basis for N differences, exact while rank = N.

    The seat list is handed over *whole* and the solver decides which seats have rows to fit: a seat it skips lowers
    the bank's rank ceiling, and its JSON names that in `skipped_seats` / `rank_reduced_to_survivors`.  Filtering
    here would invent a second, weaker rule about `l2: dyn` placement and could cut a seat that did fire in one of
    the pair windows.
    """
    seat_arg = ",".join(seats)
    json_out = bundle_json_path(args.out_dir, seats)
    ledger = bundle_ledger_path(args.out_dir, seats)
    argv = pilot.distill_argv(seat_arg, solver_ns, tap_a, tap_b, json_out, solver_python,
                              asset_prefix=bundle_asset_prefix(seats), tap_pairs=tap_pairs, delta_ledger=ledger)
    argv += ["--rows", str(args.rows)]
    lines, rc = pilot.sh(argv, timeout=3600.0)
    one = {"seat": seat_arg, "bundle": True, "rc": rc, "json": json_out, "argv": argv, "ok": False,
           "tail": [str(last) for last in (lines or [])[-3:]]}
    got = kc.load_json(json_out)[0] if os.path.exists(json_out) else None
    if isinstance(got, dict):
        one["ok"] = bool(got.get("ok"))
        read_solver_books(got, one)
        for key in ("guards", "mother_ro", "rank", "bundle", "skipped_seats", "fold_ledger", "tap"):
            if key in got:
                one[key] = got[key]
        if not one["ok"]:
            distill["problems"].append("the solver answered ok=false for the bundle %s: read %s" % (seat_arg, json_out))
        if one.get("mother_ro"):
            distill["problems"].append("the bundle %s did not leave the mother read-only: %s" % (seat_arg,
                                                                                               one["mother_ro"]))
        if one.get("crc_problems"):
            distill["problems"].append("the bundle %s crystallized a bank whose rows fail their own crc: %s"
                                       % (seat_arg, one["crc_problems"]))
        book = got.get("bundle") if isinstance(got.get("bundle"), dict) else {}
        if book.get("rank_reduced_to_survivors"):
            distill["rank_note"] = ("rank %d was asked and rank %d crystallized: %d of the %d seats answered no tap "
                                    "rows, and a bank's rank ceiling is its own row count (bank_split.hpp:2475)"
                                    % (book.get("rank_requested"), book.get("rank"), len(seats) - int(book.get("rank")
                                                                                                    or 0), len(seats)))
    elif rc == 0:
        distill["problems"].append("the bundle %s came back rc=0 but wrote no %s, so there is no difference to swap"
                                   % (seat_arg, json_out))
    if rc != 0:
        distill["problems"].append("the solver refused the bundle %s (rc=%s): %s"
                                   % (seat_arg, rc, " / ".join(one["tail"])[:240]))
    return one


def plan_doc(args, seats, spec, port, base, solver):
    tap_dir = os.path.join(args.out_dir, "tap")
    return {
        "step": "8b-3.online_idle", "base_url": base, "port": port, "seats": seats, "tap_spec": spec,
        "tap_cap": int(args.tap_cap), "rank": int(args.rank), "rows": int(args.rows), "out_dir": args.out_dir,
        "tap_dir": tap_dir, "boot": bool(args.boot),
        "sampling": {"temperature": float(args.temperature), "seed": int(args.seed),
                     "note": "greedy: l8_teacher.py:264 sends the temperature it is given; the engine has no seed "
                             "field, so the seed is recorded and not sent"},
        "guards": {"uuid": b2.GPU_UUID, "free_mib_floor": b2.VRAM_FLOOR_MIB, "fraction": b2.MEM_FRACTION,
                   "peak_budget_mib": b2.PEAK_BUDGET_MIB},
        "sets": {"coding": args.coding_set, "confirm": args.confirm_set, "eval": args.eval_set,
                 "max_tokens_floor": int(args.coding_max_tokens or 0)},
        "adopt": {"keep_on_pass": bool(args.keep_on_pass or args.promote_dir),
                  "promote_dir": args.promote_dir or os.path.join(args.out_dir, "adopted"),
                  "rollback_ledger": args.rollback_ledger, "min_gain": float(args.min_gain)},
        "hint": {"teacher_cache": args.teacher_cache, "allow_self_hint": bool(args.self_hint),
                 "reference_teacher": bool(args.reference_teacher), "focus_failed": bool(args.focus_failed)},
        "distill_code_tokens": bool(args.code_tokens), "code_tokens_max_new": int(args.code_tokens_max_new),
        "bundle": {"asked": bool(len(seats) > 1 and int(args.rank) > 1), "seats": seats, "rank": int(args.rank)},
        "seat_asset_prefixes": {one: seat_asset_prefix(one) for one in seats},
        "solver_python": solver, "windows": {}, "dry_run": bool(args.dry_run),
    }


def build_parser():
    """The cycle's own command line, in one place: `l8b2_idle_loop.py` builds its cycles out of this, and a
    flag it hands over that the cycle does not know would otherwise only show up on a live engine.
    """
    ap = argparse.ArgumentParser(description="Step 8b-3: distil in the idle window and hot-swap the delta into the "
                                             "same inference process, with no restart.")
    ap.add_argument("--base-url", dest="base_url", default="http://127.0.0.1:8002",
                    help="the one inference server this cycle speaks to; production's 8010 is never touched")
    ap.add_argument("--seat", default=DEFAULT_SEATS, help="one seat, or a comma list; the tap takes them all")
    ap.add_argument("--mother-gguf", dest="mother_gguf", default=pilot.MOTHER_DEFAULT)
    ap.add_argument("--coding-set", dest="coding_set", default=CODING_SET,
                    help="the prompts that make the seat fire, and what before / after is graded on")
    ap.add_argument("--confirm-set", dest="confirm_set", default=CONFIRM_SET,
                    help="the short set asked on both sides of the swap, to read an answer move")
    ap.add_argument("--teacher-cache", dest="teacher_cache", default=os.environ.get("GATEC_S8B1_TEACHER_CACHE", ""),
                    help="a JSONL of teacher answers to put in front of the hinted pass")
    ap.add_argument("--allow-self-hint", dest="self_hint", action="store_true",
                    help="no teacher JSONL: reference the before-pass answers that actually graded correct")
    ap.add_argument("--use-reference-teacher", dest="reference_teacher", action="store_true",
                    help="the reference solution each item carries is the teacher -- the correction of a wrong answer, "
                         "which is the experience a live server really collects; a --teacher-cache line for the same "
                         "id wins over it")
    ap.add_argument("--focus-failed", dest="focus_failed", action="store_true",
                    help="with a teacher: hint only the questions the before pass got wrong, so the idle window "
                         "spends its rows on answers that carry a correction, instead of restating what was "
                         "already right")
    ap.add_argument("--align-per-item", dest="align_per_item", action="store_true",
                    help="take the teacher pairs one question per window -- plain window, rotate, hinted window, "
                         "rotate -- and hand the solver the pair manifest instead of two whole passes.  It is the "
                         "default with --focus-failed, because that is where the mix-up showed: 12 questions' "
                         "token_pos bands pile onto the same 0..95, and the hinted question has moved up behind the "
                         "teacher's own text (l8b2_pilot.py:622), so 8b-4 distilled 87..96 mixed rows out of "
                         "1,136..1,334 recorded ones (logs/tmp/s8b8_online/distill_24_370.json)")
    ap.add_argument("--no-align-per-item", dest="align_per_item_off", action="store_true",
                    help="keep the 8b-4 spelling: one plain pass, one hinted pass, joined on a bare token_pos")
    ap.add_argument("--per-item-cap", dest="per_item_cap", type=int, default=6,
                    help="how many failed questions get a pair of windows each (default 6; 0 or past the end takes "
                         "all of them).  A pair costs two asks and two 1-3 ms hand-overs")
    ap.add_argument("--eval-set", dest="eval_set", default="",
                    help="a held-out set graded before / after / rolled back beside the experience set: the only way "
                         "to read whether a distilled difference generalised (`--set online_heldout` in "
                         "tools/l8_teacher.py names the one this step ships)")
    ap.add_argument("--solver-python", dest="solver_python", default=os.environ.get(pilot.SOLVER_ENV, ""),
                    help="the interpreter carrying torch and gguf; empty probes for one without touching a card")
    ap.add_argument("--rank", type=int, default=1)
    ap.add_argument("--distill-code-tokens", dest="code_tokens", action="store_true",
                    help="with a teacher, take each pair a third way too: [question + the correct code] against "
                         "[hint + question + the same code], both prefilled and answered with one token, so the "
                         "tokens that write the code are the tokens the difference is fitted on. The same suffix "
                         "alignment as the question-only pairs; see code_token_items")
    ap.add_argument("--code-tokens-max-new", dest="code_tokens_max_new", type=int, default=1,
                    help="tokens the teacher-forced asks answer with (default 1: the prefill is the point, not the "
                         "answer)")
    ap.add_argument("--rows", type=int, default=256, help="activation rows the solver may fit")
    ap.add_argument("--tap-cap", dest="tap_cap", type=int, default=2048, help="rows per seat per window")
    ap.add_argument("--max-tokens", dest="max_tokens", type=int, default=512)
    ap.add_argument("--reasoning-effort", dest="reasoning", default="none")
    ap.add_argument("--temperature", dest="temperature", type=float, default=0.0,
                    help="greedy by default: an unpinned ask is not a comparison")
    ap.add_argument("--seed", type=int, default=SEED, help="recorded only; the engine takes no seed")
    ap.add_argument("--out-dir", dest="out_dir", default=os.path.join(WORK, "logs", "tmp", "s8b3_online"))
    ap.add_argument("--engine-pid", dest="engine_pid", type=int, default=0,
                    help="the engine pid the desk started by hand, so the no-restart proof is a pid and not a guess")
    ap.add_argument("--boot", action="store_true", help="start the stage here and keep it to the end")
    ap.add_argument("--conf", default=pilot.PROD_CONF, help="with --boot: copied, never edited")
    ap.add_argument("--catalog", default=os.environ.get("GATEC_S8B1_CATALOG", ""), help="with --boot: FNX_L4_CATALOG")
    ap.add_argument("--boot-wait", dest="boot_wait", type=int, default=1500)
    ap.add_argument("--install-stage", dest="install_stage", action="store_true",
                    help="with --boot: copy the Gate B stage over the stage copy first (never the shipping binary)")
    ap.add_argument("--keep", action="store_true", help="leave the banks, ledgers and tap leaves where they are")
    ap.add_argument("--coding-max-tokens", dest="coding_max_tokens", type=int, default=0,
                    help="a floor for the question sets' own max_tokens (0 keeps each item's number).  An answer "
                         "cut off inside a code block grades as a SyntaxError: 512 did that to seven questions on "
                         "2026-12-29 (logs/tmp/s8b15_hot6), so the online sets ship at 1024 and this raises them "
                         "again without editing a shipped set")
    ap.add_argument("--keep-on-pass", dest="keep_on_pass", action="store_true",
                    help="when the cycle passes its own gate (see `decision`), do NOT roll back: the difference "
                         "stays loaded and its banks and ledger are certified under --promote-dir.  Without this "
                         "flag the cycle behaves exactly as 8b-3 always did -- back to the mother, banks swept")
    ap.add_argument("--promote-dir", dest="promote_dir", default="",
                    help="where an adopted cycle's banks and ledger go (default <out-dir>/adopted).  It has to sit "
                         "under the boot's L8B2_OUT: a fold ledger names its banks ${L8B2_OUT}/... and "
                         "bank128.hpp's resolve_ref (:1093-1108) refuses an absolute path outright, so a copy "
                         "outside the run's own directory is a ledger nothing can reload")
    ap.add_argument("--rollback-ledger", dest="rollback_ledger", default="",
                    help="the ledger to reload when this cycle is rejected -- normally the last adopted one "
                         "(<state>/adopted/gen_NNNN/fold_source_adopted.txt).  Unset means the boot's own empty "
                         "ledger, which is the mother: 8b-3's behaviour, kept")
    ap.add_argument("--min-gain", dest="min_gain", type=float, default=0.0,
                    help="how much pass@1 has to move up for --keep-on-pass to adopt (default: any positive move)")
    ap.add_argument("--json-out", dest="json_out", default="")
    ap.add_argument("--dry-run", dest="dry_run", action="store_true")
    ap.add_argument("--repair-adopted", dest="repair_adopted", action="store_true",
                    help="run no cycle: walk <out-dir>/adopted/*/fold_source_adopted.txt and put every base= back "
                         "onto the leaf its digest was folded from.  An adopt that rebases base= changes the "
                         "reference STRING the fold seeds on (delta_decode.hpp:185-195 folds the ref, engine.cu:2838 "
                         "asks with it), and a generation written that way refuses all of its rows at the reload. "
                         "Reports what it would do unless --repair-apply is given as well")
    ap.add_argument("--repair-apply", dest="repair_apply", action="store_true",
                    help="with --repair-adopted: write the repaired ledger, and restore a base leaf the sweep has "
                         "taken back by copying it out of the generation's own base/adopted/<gen>/ copy")


    return ap


def main(argv=None, abort=None):
    """One live cycle.  `abort` is the slot's owner asking for it back (see CycleAbort); None means nobody can."""
    args = build_parser().parse_args(argv)
    if args.repair_adopted:
        # A desk command, not a cycle: no engine, no port, no tap -- the only thing it touches is the ledger text
        # and, with --repair-apply, the base leaf the ledger needs back.
        report = repair_adopted_ledgers(args.out_dir, apply_changes=bool(args.repair_apply))
        print(json.dumps(report, ensure_ascii=False, indent=1, sort_keys=True))
        return 0 if not report["problems"] and not report["missing"] else 1

    started = time.time()
    seats = [one.strip() for one in str(args.seat).split(",") if one.strip()]
    spec = ",".join(seats)
    port = port_of(args.base_url)
    base = str(args.base_url).strip().rstrip("/")
    solver = pilot.resolve_solver_python(args.solver_python)
    doc = plan_doc(args, seats, spec, port, base, solver)
    tap_dir = doc["tap_dir"]

    need = [("coding set", args.coding_set), ("confirm set", args.confirm_set), ("mother shard", args.mother_gguf)]
    if args.eval_set:
        need.append(("eval set", args.eval_set))
    if args.boot:
        need.append(("launcher", pilot.LAUNCHER))
    doc["missing"] = [label for label, path in need if not os.path.exists(path)]
    doc["binaries"] = {"stage_md5": pilot.md5_of(pilot.STAGE_BIN), "stage_md5_wanted": STAGE_MD5_WANTED,
                       "ship_md5": pilot.md5_of(pilot.SHIP_BIN), "ship_md5_wanted": SHIP_MD5_WANTED,
                       "gate_b_log": os.path.join(WORK, "logs", "tmp", "s8b13_gateB.txt")}
    if doc["binaries"]["ship_md5"] != SHIP_MD5_WANTED:
        doc["missing"].append("the shipping binary moved: %s, not %s"
                              % (doc["binaries"]["ship_md5"] or "?", SHIP_MD5_WANTED))
    doc["stage_action"] = "install -m 755 out/Strata/build_sm75/src/split/strata-split-2 " \
                          "logs/tmp/gatec_step1/stage_strata/engine/strata-split-2-sm75"
    if args.boot and doc["binaries"]["stage_md5"] != STAGE_MD5_WANTED:
        doc["missing"].append("--boot would start %s, which is not the reload build %s (or pass --install-stage)"
                              % (doc["binaries"]["stage_md5"] or "?", STAGE_MD5_WANTED))

    # The fork's block rule, asked once for every seat this cycle names.  `--make-base` is how every seat in this
    # runner gets its base (bundle or not), and `l8_fork.py:418` refuses nine of this mother's 48 layers outright --
    # the ones whose `ffn_down_exps` is `Q2_0` (64 values, not 32: ggml-common.h:187).  Layer 8 is seat 8:370, the one
    # the Phase A desk run lost.  A mother that will not answer answers `None` and says nothing.
    seats_cut = b2.cut_rules_or_none(args.mother_gguf, [(int(str(one).split(":")[0]), int(str(one).split(":")[1]))
                                                        for one in seats])
    doc["seats_cut"] = seats_cut
    uncuted = []
    if seats_cut is not None:
        uncuted = [one["layer"] for one in seats_cut["layers"] if not one["cut_ok"]]

    # A bundle (several seats, a rank above 1) is priced from the mother's header before a single question is asked.
    # The two questions are the solver's own -- one bank per run of neighbouring experts (l8_fork.py:218-241), rank
    # bounded by that bank's row count (bank_split.hpp:2475) -- and learning them at the solver would mean five
    # minutes of asking first.  A mother this run cannot read is `can: null`, not a refusal: the solver reads it
    # itself, and the desk would rather see the cycle than the probe.
    if doc["bundle"]["asked"]:
        try:
            doc["bundle"].update(bundle_preflight(args.mother_gguf, seats, int(args.rank)))
        except SystemExit as exc:
            doc["bundle"].update({"can": False, "why": str(exc)})
        except Exception as exc:                                  # noqa: BLE001 - a header is data, not a verdict
            doc["bundle"].update({"can": None, "why": "%s: %s" % (type(exc).__name__, exc),
                                  "note": "the header probe could not answer, so the solver will price the bundle "
                                          "itself (l8b2_distill.py bundle_main)"})
        if doc["bundle"].get("can"):
            doc["bundle"].update({"prefix": bundle_asset_prefix(seats),
                                  "ledger": bundle_ledger_path(args.out_dir, seats),
                                  "json": bundle_json_path(args.out_dir, seats),
                                  # the tier budget is no longer decided here: fold_mib_choice counts it once for
                                  # a bundle (rank terms) and for scattered seats (one term each) alike
                                  "fold_mib": pilot.fold_mib_for_terms(int(args.rank))})

    # The tier's basis budget, counted and not guessed.  A bundle costs its rank; M scattered seats cost M terms even
    # at rank 1, because every seat writes a bank of its own -- and the 128 MiB the engine reserves when the knob is
    # absent halves to 64 MiB of basis, which is three terms at 18.75 MiB a term (delta_fold.hpp:103-110,
    # l8b2_distill.py:34).  The 2026-12-29 desk cycle is exactly that shape: six scattered seats at rank 1
    # (logs/tmp/s8b15_hot6) asked for a difference four of them could not note, and only worked because somebody had
    # opened the knob by hand.  An explicit FNX_PF_DELTA_FOLD_MIB the operator exported still wins over the count.
    choice = pilot.fold_mib_choice(pilot.fold_rank_terms(seats, int(args.rank), bool(doc["bundle"].get("asked"))))
    doc["fold_mib"] = int(choice["mib"])
    doc["fold_mib_plan"] = choice
    if doc["bundle"].get("can"):
        doc["bundle"]["fold_mib"] = int(choice["mib"])

    align_plan = (not args.align_per_item_off) and (bool(args.align_per_item) or bool(args.focus_failed))
    doc["hint"]["align_per_item"] = align_plan
    if args.dry_run:
        doc["cycle"] = [
            "GET  %s/health                       the one process, already running" % base,
            "POST %s/v1/l8/tap {action:status}    armed=1, and out= is where its leaves go" % base,
            "POST %s/v1/l8/tap {action:rotate}    window 0 closed (the boot's own traffic), window 1 open" % base,
            "the coding set at temperature %s      window 1 taps h_pre / h_post, and grades `before`"
            % args.temperature,
            "POST .../rotate x2                    close window 1, then the hinted pass into window 2, then close it",
            "GET /health, and nvidia-smi --id=%s --query-gpu=memory.free: the idle window is the server answering "
            "200, the fold door answering on its own boundary, and the card holding >= %s MiB free"
            % (b2.GPU_UUID, b2.VRAM_FLOOR_MIB),
            "solver per seat: %s --tap <%s> --tap-target <%s> --make-base --rows %s --asset-prefix %s"
            % (solver.get("path") or "?", window_glob(tap_dir, 1), window_glob(tap_dir, 2), args.rows,
               " / ".join(seat_asset_prefix(one) for one in seats)),
            "per-seat leaves: %s (the delta bank and the staging GGUF are named by --asset-prefix, not by the seat: "
            "l8b2_distill.py:664, :921 / l8_fork.py:394, so %d seats on one shared prefix would write over each "
            "other)" % (" / ".join(sorted(set(seat_asset_prefix(one) for one in seats))), len(seats)),
            "teacher: %s%s   the reference each item carries is the correction of a wrong answer; --teacher-cache "
            "overrides it per id" % ("the items' own reference" if args.reference_teacher else
                                     ("teacher cache" if args.teacher_cache else
                                      ("self-hint (answers already correct)" if args.self_hint else "none")),
                                     ", only the questions the before pass failed" if args.focus_failed else ""),
            "held-out: %s   graded before / after / rolled back, so a difference that only memorised the experience "
            "set fails the run instead of passing it" % (args.eval_set or "not named"),
            "with --boot: FNX_PF_DELTA_FOLD=1, FNX_PF_DELTA_SWAP=1 and FNX_PF_DELTA_FOLD_SEAT=1 come up over an "
            "empty ledger (%s/fold_source_boot.txt), so the door is open at the first ask, fired starts at 0, and a "
            "seat the arena holds folds onto the base it is standing on (a short prompt streams no row at all)"
            % args.out_dir,
            "POST %s/v1/l2/fold {action:reload, ledger:%s/fold_source_online.txt}   hot swap, took_ms"
            % (base, args.out_dir),
            "the confirm set + the coding set again   fired / fired_rows must have grown, answers must move",
            "POST %s/v1/l2/fold {action:reload}   the way back, still without a restart" % base,
        ]
        if align_plan:
            doc["cycle"] = [(one.replace(" --tap <%s> --tap-target <%s>" % (window_glob(tap_dir, 1),
                                                                           window_glob(tap_dir, 2)),
                                         " --tap-pairs %s" % pair_manifest_path(args.out_dir))
                             if str(one).startswith("solver per seat:") else one) for one in doc["cycle"]]
            doc["cycle"].insert(5, "pairs, one question each (cap %s): ask plain -> rotate -> ask with the reference "
                                   "in front -> rotate, and the pair manifest carries shift = the endpoint's two "
                                   "prompt_tokens apart, so the fit reads the same task tokens on both sides instead "
                                   "of twelve questions piled onto token_pos" % args.per_item_cap)
        if bool(args.code_tokens):
            doc["cycle"].append("with --distill-code-tokens each pair is taken twice more: [question + the correct "
                                 "code] and [reference + question + the same code], both answered with %d token, so "
                                 "the suffix the solver joins on runs through the code the answer is made of "
                                 "(code_token_items)" % args.code_tokens_max_new)
        if doc["bundle"]["asked"]:
            doc["cycle"].append("bundle: one solver call for %d seats (--seat %s --rank %d), one forked base bank of "
                                 "%d rows and one fold ledger of %d lines at %s; one bank is one run of neighbouring "
                                 "experts (l8_fork.py:218-241) and that bank's row count bounds the rank "
                                 "(bank_split.hpp:2475)%s"
                                 % (len(seats), ",".join(seats), args.rank, len(seats), len(seats),
                                    bundle_ledger_path(args.out_dir, seats),
                                    (", so the boot carries %s=%d" % (pilot.FOLD_MIB_ENV, int(doc["fold_mib"])))
                                    if int(doc["fold_mib"]) else ""))
        dry = list(doc["missing"]) + list(solver.get("problems") or [])
        if not solver.get("path"):
            dry.append("no interpreter this run probed imports torch and gguf: name one with --solver-python")
        if doc["bundle"].get("can") is False:
            dry.append("the bundle is refused: %s" % doc["bundle"].get("why"))
        for layer in uncuted:
            rule = [one for one in (seats_cut or {}).get("layers", []) if int(one["layer"]) == int(layer)]
            dry.append("layer %s cannot be crystallized: %s"
                       % (layer, (rule[0]["why"] if rule else "the fork refuses it")))
        doc["dry_run_problems"] = dry
        judge(doc)
        if args.json_out:
            kc.dump_json(args.json_out, doc)
        for one in dry:
            log("dry-run problem: %s" % one)
        print(json.dumps(doc, ensure_ascii=False, indent=1, sort_keys=True))
        return 0 if doc["ok"] else 1

    # A code block cut off before its last line grades as a SyntaxError, and that measures the token cap rather
    # than the swap: logs/tmp/s8b15_hot6 lost four experience answers and three held-out ones to
    # finish_reason=length at 512 tokens (`resp_before.jsonl`, `resp_eval_before.jsonl`), which is why the two online
    # sets now ship at 1024 -- and why a desk can raise the floor again without editing a shipped set.
    if int(args.coding_max_tokens or 0) > 0:
        floors = []
        for which in ("coding_set", "eval_set"):
            named = str(getattr(args, which) or "")
            if not named:
                continue
            effective, meta = set_with_max_tokens(named, args.out_dir, int(args.coding_max_tokens))
            setattr(args, which, effective)
            floors.append(meta)
        doc["sets"]["floors"] = floors

    # ------------------------------------------------------------------ one process, start to finish
    os.makedirs(args.out_dir, exist_ok=True)      # a live run writes its answers, taps and banks here; a dry run
    startup, proc = [], None                      # never creates it (the plan is answered from the drive as it is)
    run_json, engine_pid = "", int(args.engine_pid or 0)
    apply_step = {"problems": [], "skipped": True}
    promoted = {}
    landed = False     # did this run hand the engine a ledger it stands on on purpose (rolled back, or adopted)?
    aborted = ""
    try:                                                # << 8b-3 hands the stage back either way
        if doc["bundle"].get("can") is False:
            startup.append("the bundle is refused before a single question is asked: %s" % doc["bundle"].get("why"))
        if args.boot:
            if args.install_stage:
                built = os.path.join(pilot.REPO, "build_sm75", "src", "split", "strata-split-2")
                lines, rc = pilot.sh(["install", "-m", "755", built, pilot.STAGE_BIN], timeout=600)
                if rc != 0:
                    startup.append("the Gate B stage would not install rc=%s: %s" % (rc, " / ".join(lines[-2:])))
            # The fold has to be armed *by the boot*, because its master switch is read once for the life of the
            # process (delta_fold.hpp:50-53 reads FNX_PF_DELTA_FOLD, and l2_pf.cu:850-856 turns the tier's half off
            # again unless FNX_PF_DELTA_SWAP stands beside it).  pilot.boot_env sets those two knobs only next to a
            # fold_src, so this run hands the boot a ledger of its own - an empty one, written here.  With no row
            # noted the pass answers exactly as an unwired run does and `fired` starts at 0 where a reader can see
            # it; what the leaf buys is the door.  Without it `fnx::deltafold::on()` is false, and every L2FOLD ask
            # comes back as a front-end 400 (sfnx.cpp:1511 says it folds nothing, server.py:10519 answers it) - which is the answer
            # idle_proof refuses.  Empty is also the way back: a reload with no ledger re-reads this same leaf
            # (engine.cu:2387), so the rollback restores the mother rather than the delta.
            run_json = os.path.join(args.out_dir, "run_online.json")
            boot_ledger = os.path.join(args.out_dir, "fold_source_boot.txt")
            with open(boot_ledger, "w", encoding="utf-8") as leaf:      # "w": this run's boot, never the last one's
                leaf.write("# 8b-3: the boot of this run notes no difference; a reload with no ledger means this file.\n")
            proc, env, problem = pilot.boot(port, args.conf, run_json, os.path.join(args.out_dir, "engine_online.log"),
                                            tap_dir, args.catalog, spec, args.tap_cap, out_dir=args.out_dir,
                                            fold_src=boot_ledger,
                                            fold_mib=int(doc.get("fold_mib") or 0))
            if problem:
                startup.append(problem)
            code, waited = pilot.wait_health(port, True, args.boot_wait, step=5)
            doc["booted"] = {"port": port, "health": code, "waited_s": int(waited),
                             "fold_ledger": boot_ledger,
                             "fold_mib": int(doc.get("fold_mib") or 0),
                             "fold_mib_source": str((doc.get("fold_mib_plan") or {}).get("source") or ""),
                             "pid": int(proc.pid) if proc else 0,
                             "env": sorted(k for k in (env or {}) if k.startswith(("FNX_", "L8B2_", "ZB128_", "STRATA_")))}
            if code != 200:
                startup.append("the stage this cycle started answers /health %s after %s s" % (code, int(waited)))
        elif pilot.health(port) != 200:
            startup.append("nothing answers /health on %s: this cycle speaks to a live server and does not start one "
                           "without --boot" % base)
        engine_pid = int(args.engine_pid or 0) or int((doc.get("booted") or {}).get("pid") or 0)

        def door(path, body, timeout=45.0):
            return answer_at(base, path, body, timeout=timeout)

        def ask_eval(tag):
            """The held-out set, answered and graded on one side of the swap - and an empty answer when no held-out
            set was named, which `shift_row` reads as "nothing was measured here" rather than as a zero."""
            return (pilot.ask_grade(port, args.eval_set, args.out_dir, tag, args.max_tokens, args.reasoning)
                    if args.eval_set else {})

        if not startup:
            tap_open = door("/v1/l8/tap", tap_ask("status"))
            doc["tap_door"] = tap_open
            if tap_open["problems"]:
                startup.extend(tap_open["problems"])
            elif not tap_open.get("armed"):
                startup.append("the tap answers armed=0: this server booted without FNX_TAP_SPEC=%s, so it records "
                               "nothing and has no window to hand over" % spec)
            else:
                tap_dir = str(tap_open.get("out") or tap_dir)      # the writer's own directory, whatever booted it
                doc["tap_dir"] = tap_dir

        def close_window(label, expect_rows=True):
            got = answer_turn(base, "/v1/l8/tap", tap_ask("rotate"), abort=abort)
            got["label"] = label
            got["closed_rows"] = got.get("closed")
            got["gen_number"] = whole_number(got.get("gen"))
            got["rows_number"] = whole_number(got.get("closed_rows"))
            got["leaves"] = window_leaves(got, "file_")
            got["next_leaves"] = window_leaves(got, "next_file_")
            got["seat_rows"] = seat_counts(got)
            got["expected_rows"] = bool(expect_rows)
            named = got["gen_number"] is not None
            got["gen_named"] = named
            if not named:
                # Not an empty window -- a window this cycle cannot name.  The door's own answer becomes the problem
                # line (judge() and the idle loop's reason both read it) instead of a normal-looking log line and an
                # int() crash two lines later, which is how the live grow run of 2027-01-01 lost gen_0006.
                got["problems"] = list(got["problems"]) + [
                    "the hand-over of %s answered no generation (http %s, %s attempt(s)): %s"
                    % (label, got.get("http"), got.get("turn_attempts"), got.get("why") or "nothing said")]
            elif expect_rows:
                got["problems"] = (list(got["problems"])
                                   + window_problems(got["closed_rows"], got["gen_number"], label))
                if got["needed_retries"]:
                    got["problems"] = list(got["problems"]) + [
                        "the hand-over of window %s (%s) needed %s attempt(s) (%s), so the leaves it names may not "
                        "be the ones this pass was asked into"
                        % (got["gen_number"], label, got["turn_attempts"],
                           "; ".join(str(one) for one in (got.get("turn_notes") or [])))]
            elif got["rows_number"] == 0:
                got["note"] = ("window %s handed over nothing, which is what it was asked to do"
                               % got["gen_number"])
            doc["windows"][str(got["gen_number"]) if named else "unnamed (%s)" % label] = got
            if named:
                log("window %s (%s) closed with %s row(s): %s" % (got["gen_number"], label, got["closed_rows"],
                                                                  " ".join(os.path.basename(one)
                                                                           for one in got["leaves"])))
            else:
                log("window (%s) closed with no generation to name: %s" % (label, got["problems"][-1]))
            return got

        forward, hinted_set_path, closed_a, closed_b = {}, "", {}, {}
        if not startup:
            # The boot's own window is thrown away on purpose: it holds whatever the server answered before this
            # cycle began (or nothing at all, when --boot started it a minute ago), so an empty hand-over there is a
            # fact and not a failure.  The two windows the solver is handed are the ones this cycle asks into.
            close_window("the boot's own window", expect_rows=False)
            forward = pilot.ask_grade(port, args.coding_set, args.out_dir, "before", args.max_tokens,
                                      args.reasoning)
            doc["pass_plain"] = forward
            closed_a = close_window("the forward pass")
            startup.extend(closed_a["problems"])

        # What the solver is handed: two whole passes (8b-4) or one pair of windows per failed question (8b-4b).
        # Both are reported; only the pair form cannot mix two questions' token columns.
        align = False
        pairs_doc = {"mode": "off", "manifest": pair_manifest_path(args.out_dir), "asked": 0, "ids": [],
                     "uncovered": [], "windows": [], "problems": []}
        if not startup:
            want = pilot.teacher_answers(args.teacher_cache) if args.teacher_cache else {}
            from_ref = {}
            if args.reference_teacher:
                from_ref = reference_answers(args.coding_set)
                merged = dict(from_ref)
                merged.update(want)       # a cache line for the same id is a correction that arrived later
                want = merged
                if not from_ref:
                    doc["hint"]["no_reference"] = ("%s carries no reference column, so --use-reference-teacher has "
                                                   "nothing to teach" % os.path.basename(args.coding_set))
            doc["hint"]["source"] = ("reference" if from_ref and not pilot.teacher_answers(args.teacher_cache)
                                     else ("reference+teacher-cache" if from_ref else
                                           ("teacher-cache" if want else
                                            ("self-hint" if args.self_hint else "none"))))
            if not want and args.self_hint:
                answers = pilot.teacher_answers(forward.get("responses") or "")
                want = {one: answers.get(one) for one in (forward.get("ok_ids") or []) if answers.get(one)}
            asked_set = args.coding_set
            if args.focus_failed and want:
                # The hints buy rows in the second window, and rows are the currency of the fit: spending them on a
                # question the mother already answered right restates the mother, while a failed one carries the
                # correction the difference is supposed to learn.
                every = [str(item.get("id") or "") for item in lt.load_items(args.coding_set)]
                failed = sorted(set(every) - set(str(one) for one in (forward.get("ok_ids") or [])))
                if failed:
                    asked_set, narrowed = narrow_items(args.coding_set, failed,
                                                       os.path.join(args.out_dir, "set_failed.jsonl"))
                    doc["hint"]["focus_failed"] = {"asked": int(narrowed), "ids": failed,
                                                   "covered": sum(1 for one in failed if want.get(one))}
                    if not doc["hint"]["focus_failed"]["covered"]:
                        doc["hint"]["focus_failed"]["warning"] = (
                            "the teacher covers none of these %s question(s), so the hinted pass carries no "
                            "correction at all: --allow-self-hint can only reference what was already right" % narrowed)
                else:
                    doc["hint"]["focus_failed"] = {"asked": 0, "ids": [], "covered": 0,
                                                   "note": "the before pass failed nothing, so every prompt carries a "
                                                           "hint anyway - a correction cycle with no corrections"}
            if want:
                hinted_set_path, carried = pilot.hinted_items(asked_set, want,
                                                              os.path.join(args.out_dir, "set_hinted.jsonl"))
                doc["hint"]["carried"] = int(carried)
            else:
                # no teacher and no self-hint: the second window is the same prompts, so the target is the mother's own
                # answer again - a self-distillation, and the document says so instead of hiding it
                hinted_set_path = args.coding_set
                doc["hint"]["self_only"] = True
            doc["hint"]["referenced"] = len(want)
            doc["hint"]["from_reference"] = len(from_ref)
            doc["hint"]["set"] = os.path.basename(str(hinted_set_path))
            align = bool(want) and not args.align_per_item_off and (bool(args.align_per_item)
                                                                    or bool(args.focus_failed))
            doc["hint"]["align_per_item"] = align
            pairs_doc = {"mode": "per_item_suffix" if align else "whole_pass",
                         "manifest": pair_manifest_path(args.out_dir), "asked": 0, "ids": [], "uncovered": [],
                         "windows": [], "problems": [], "code_tokens": bool(args.code_tokens)}
            doc["pairs"] = pairs_doc            # live from here: a hand-over lost INSIDE the loop still has to be
                                                # readable in the run document, and this dict is mutated in place
            if align:
                # One question per window on both sides.  Then a row in the plain window can only be that question's
                # token, the hinted window's same token sits `H` places higher (H = the endpoint's two prompt_tokens
                # apart), and the pair is joined there -- `l8b2_distill.py:pair_rows`.  Two whole passes joined on a
                # bare token_pos matched question A's token 3 against question B's token 3 *and* against the teacher's
                # own text at token 3, which is the 8b-4 row the answers could not learn from.
                every = [str(item.get("id") or "") for item in lt.load_items(args.coding_set)]
                failed_ids = sorted(set(every) - set(str(one) for one in (forward.get("ok_ids") or [])))
                covered = [one for one in failed_ids if str(want.get(one) or "").strip()]
                pairs_doc["uncovered"] = [one for one in failed_ids if one not in covered]
                cap = len(covered) if int(args.per_item_cap or 0) <= 0 else min(len(covered), int(args.per_item_cap))
                chosen = covered[:cap]
                # A window costs a hand-over at the engine's boundary and a question's worth of patience, so the cap
                # is real -- and a failure it leaves behind is still a failure nobody taught, which the JSON has to
                # name instead of letting it disappear between `asked` and `ids`.
                pairs_doc["over_cap"] = covered[cap:]
                pairs_doc["uncovered"] = [one for one in failed_ids if one not in set(chosen)]
                if not chosen:
                    # Nothing to pair is the shape of a cycle whose teacher covers none of the failures (or failed
                    # nothing at all).  That is the warning focus_failed already writes, not a dead run: the hinted
                    # side goes back to the one whole pass, the note says why, and the solver is handed windows 1
                    # and 2 exactly as 8b-4 handed them.
                    align = False
                    pairs_doc["mode"] = "whole_pass"
                    pairs_doc["note"] = ("nothing was left to pair: %d question(s) failed and %d of them carry a "
                                         "teacher answer, so the hinted side is one whole pass and the fit reads "
                                         "windows 1 and 2 as 8b-4 had them" % (len(failed_ids), len(covered)))
                manifest = []
                pair_dir = os.path.join(args.out_dir, "pairs")
                if chosen:
                    os.makedirs(pair_dir, exist_ok=True)
                for one in chosen:
                    check_abort(abort, "the pair window for %s" % one)
                    safe = leaf_name(one)
                    plain_leaf = os.path.join(args.out_dir, "pairs", "%s.plain.jsonl" % safe)
                    if args.code_tokens:
                        # both sides of the pair carry the same code block at the same end of the prompt, so the
                        # suffix the solver joins on runs through the answer's own tokens
                        single, _n = code_token_items(args.coding_set, [one], want, plain_leaf,
                                                      args.code_tokens_max_new)
                    else:
                        single, _n = narrow_items(args.coding_set, [one], plain_leaf)
                    _pt, plain_meta = ask_texts(base, single, os.path.join(args.out_dir, "pairs",
                                                                           "resp_%s_plain.jsonl" % safe),
                                                "pair_plain_%s" % safe, args.temperature, args.max_tokens,
                                                args.reasoning)
                    plain_win = close_window("the plain window for %s" % one, expect_rows=False)
                    if not keep_named_pair(plain_win, one, "the plain window for %s" % one, pairs_doc):
                        continue
                    hinted_single, _c = pilot.hinted_items(single, {one: str(want.get(one) or "")},
                                                           os.path.join(args.out_dir, "pairs",
                                                                       "%s.hinted.jsonl" % safe))
                    _ht, hinted_meta = ask_texts(base, hinted_single, os.path.join(args.out_dir, "pairs",
                                                                                   "resp_%s_hinted.jsonl" % safe),
                                                 "pair_hinted_%s" % safe, args.temperature, args.max_tokens,
                                                 args.reasoning)
                    hinted_win = close_window("the hinted window for %s" % one, expect_rows=False)
                    if not keep_named_pair(hinted_win, one, "the hinted window for %s" % one, pairs_doc):
                        continue
                    q = int((plain_meta.get("prompt_tokens") or {}).get(one) or 0)
                    qh = int((hinted_meta.get("prompt_tokens") or {}).get(one) or 0)
                    if q <= 0 or qh <= q:
                        pairs_doc["problems"].append(
                            "pair %s cannot be aligned: the endpoint answered prompt_tokens %s plain and %s hinted, "
                            "and the teacher's prefix has to add tokens in front of the same task "
                            "(l8b2_pilot.py:622)" % (one, q, qh))
                    manifest.append({"item": one, "plain": window_glob(tap_dir, plain_win.get("gen")),
                                     "target": window_glob(tap_dir, hinted_win.get("gen")),
                                     "question_tokens": q, "hinted_prompt_tokens": qh, "shift": int(qh) - int(q)})
                    pairs_doc["windows"].append({"item": one, "plain_gen": plain_win.get("gen"),
                                                 "hinted_gen": hinted_win.get("gen"), "question_tokens": q,
                                                 "hinted_prompt_tokens": qh, "shift": int(qh) - int(q),
                                                 "plain_rows": dict(plain_win.get("seat_rows") or {}),
                                                 "hinted_rows": dict(hinted_win.get("seat_rows") or {}),
                                                 "plain_problems": list(plain_meta.get("problems") or []),
                                                 "hinted_problems": list(hinted_meta.get("problems") or [])})
                pairs_doc["ids"] = [str(row.get("item") or "") for row in manifest]
                pairs_doc["asked"] = len(manifest)
                if chosen and not manifest:
                    # Every pair of this cycle is suspect: not one hand-over can account for the rows that were asked
                    # into it.  The manifest would then name nothing, and windows 1 and 2 are NOT a substitute here
                    # (in this shape window 1 is the forward pass), so the cycle stops with the reason instead.
                    raise HandoverLost("none of this cycle's %d pair window-pair(s) answered a window this cycle can "
                                       "name: %s" % (len(chosen),
                                                      "; ".join(str(one) for one in (pairs_doc["problems"][:3]))))
                if chosen:
                    kc.dump_json(pairs_doc["manifest"], {"stage": "8b-4.pairs", "seat_spec": spec,
                                                         "alignment_mode": "per_item_suffix", "pairs": manifest})
                    # the hinted side is still graded, from the merged per-question files
                    merged_set, _ns = merge_jsonl([os.path.join(pair_dir, "%s.hinted.jsonl" % leaf_name(one))
                                                   for one in chosen],
                                                  os.path.join(args.out_dir, "set_hinted.jsonl"))
                    merged_resp, _nr = merge_jsonl([os.path.join(pair_dir, "resp_%s_hinted.jsonl" % leaf_name(one))
                                                    for one in chosen],
                                                   os.path.join(args.out_dir, "resp_hinted.jsonl"))
                    doc["pass_hinted"] = grade_only(port, merged_set, merged_resp,
                                                    os.path.join(args.out_dir, "grade_hinted.json"), "hinted")
                    if args.code_tokens:
                        doc["pass_hinted"]["note"] = (
                            "the hinted pair asks are teacher-forced prefills answered with %d token "
                            "(--distill-code-tokens), so this score says nothing about the answer: the pairs exist to "
                            "record the tokens that write the code, and the coding set is graded before / after the "
                            "swap instead" % args.code_tokens_max_new)
                    doc["hint"]["set"] = "set_hinted.jsonl (merged from %d single-question pair(s))" % len(chosen)
                    closed_b = {}
            if not align:
                doc["pass_hinted"] = pilot.ask_grade(port, hinted_set_path, args.out_dir, "hinted", args.max_tokens,
                                                     args.reasoning)
                closed_b = close_window("the hinted pass")
                startup.extend(closed_b["problems"])
            doc["pairs"] = pairs_doc
            # rotate #3 above already opened a fresh window: a fourth hand-over would close a window nothing was
            # ever asked into, spend an exchange at the engine's boundary, and then report its own emptiness as a
            # problem (window_problems counts rows, and it cannot know the window was born empty).
            doc["idle"] = idle_proof(pilot.health(port), door("/v1/l2/fold", fold_ask("status")), b2.free_vram_mib())
            startup.extend(doc["idle"]["problems"])

        distill = {"problems": [], "seats": [], "skipped_seats": [], "skipped": bool(startup)}
        if not startup:
            solver_ns = _SolverArgs(args.mother_gguf, args.rank, args.out_dir, port)
            tap_a, tap_b = window_glob(tap_dir, 1), window_glob(tap_dir, 2)
            tap_pairs = str(pairs_doc.get("manifest") or "") if (align and (pairs_doc.get("ids") or [])) else ""
            gate_plain = pair_seat_totals(pairs_doc.get("windows"), "plain_rows") if tap_pairs else {}
            gate_hinted = pair_seat_totals(pairs_doc.get("windows"), "hinted_rows") if tap_pairs else {}
            distill["tap_source"] = ("the %d per-question pair window(s) in %s"
                                     % (pairs_doc.get("asked"), os.path.basename(tap_pairs)) if tap_pairs else
                                     "window 1 (plain) against window 2 (hinted)")
            ledgers = []
            # A dead run's per-seat ledgers must not ride into this cycle's swap: `combine_fold_ledgers` only takes
            # the ones named below, but a leaf left in the run directory is a row somebody could reload next time.
            for stale in _glob.glob(os.path.join(args.out_dir, "graduates_*.txt")):
                try:
                    os.remove(stale)
                except OSError:
                    pass
            bundle = bool(doc["bundle"].get("asked"))
            if bundle:
                # one call, one bank, one ledger of N lines: see solve_bundle
                ledgers.append(bundle_ledger_path(args.out_dir, seats))
                distill["seats"].append(solve_bundle(distill, args, seats, solver_ns, solver.get("path") or "",
                                                     tap_a, tap_b, tap_pairs))
            for seat in ([] if bundle else seats):
                check_abort(abort, "the crystallization of seat %s" % seat)
                json_out = os.path.join(args.out_dir, "distill_%s.json" % seat.replace(":", "_"))
                # A seat the pass never fired in has no rows to fit in either window, and the solver says so by
                # refusing a 64-byte header (l8b2_distill.py reads tap rows or dies).  `l2: dyn` moves seats between
                # the cards and the tier while the process runs, so a multi-seat cycle that treated that as fatal
                # could never finish; the skip is reported and the seats that did fire still get swapped.
                rows_a = int((gate_plain or ((closed_a or {}).get("seat_rows") or {})).get(seat) or 0)
                rows_b = int((gate_hinted or ((closed_b or {}).get("seat_rows") or {})).get(seat) or 0)
                if rows_a <= 0 or rows_b <= 0:
                    where = ("the pair windows" if tap_pairs else
                             "window %s" % ("1" if rows_a <= 0 else "2"))
                    why = ("the seat fired on none of this cycle's prompts in %s, so there is nothing for a "
                           "fit to read" % where)
                    # `L8TAP` answers at most eight of the named seats (src/l8_tap.hpp:81 kStatsSeats), so past eight
                    # a missing entry is "not reported", which is not the same fact as "fired 0 times".
                    reported = set(gate_plain or ((closed_a or {}).get("seat_rows") or {})) | set(
                        gate_hinted or ((closed_b or {}).get("seat_rows") or {}))
                    if seat not in reported and len(seats) > 8:
                        why = ("%s (or the tap simply did not report it: L8TAP answers the first %d of the seats it "
                               "was armed with, src/l8_tap.hpp:81, and this run named %d)"
                               % (why, 8, len(seats)))
                    distill["skipped_seats"].append({"seat": seat, "window_1_rows": rows_a, "window_2_rows": rows_b,
                                                     "why": why})
                    continue
                argv = pilot.distill_argv(seat, solver_ns, tap_a, tap_b, json_out, solver.get("path") or "",
                                          asset_prefix=seat_asset_prefix(seat), tap_pairs=tap_pairs)
                argv += ["--rows", str(args.rows)]
                lines, rc = pilot.sh(argv, timeout=3600.0)
                one = {"seat": seat, "rc": rc, "json": json_out, "argv": argv, "ok": False,
                       "tail": [str(last) for last in (lines or [])[-3:]]}
                if os.path.exists(json_out):
                    got = (kc.load_json(json_out)[0] or {})
                    if isinstance(got, dict):
                        one["ok"] = bool(got.get("ok"))
                        # l8b2_distill.py answers in its own books - distilled / crystallized / base - and a flat name
                        # read off the top level is None: `read_solver_books` knows where each figure lives, and the
                        # bundle writes the same three books with the aggregate figures.
                        read_solver_books(got, one)
                        for key in ("guards", "mother_ro", "rank", "tap"):
                            if key in got:
                                one[key] = got[key]
                        if not one["ok"]:
                            distill["problems"].append("the solver answered ok=false for seat %s: read %s"
                                                       % (seat, json_out))
                        if one.get("mother_ro"):
                            distill["problems"].append("seat %s did not leave the mother read-only: %s"
                                                       % (seat, one["mother_ro"]))
                        if one.get("crc_problems"):
                            distill["problems"].append("seat %s crystallized a bank whose rows fail their own crc: %s"
                                                       % (seat, one["crc_problems"]))
                elif rc == 0:
                    distill["problems"].append("seat %s came back rc=0 but wrote no %s, so there is no difference to swap"
                                               % (seat, json_out))
                if rc != 0:
                    distill["problems"].append("the solver refused seat %s (rc=%s): %s"
                                               % (seat, rc, " / ".join(one["tail"])[:240]))
                ledgers.append(pilot.fold_ledger_path(args.out_dir, seat))
                distill["seats"].append(one)
            combined, kept = pilot.combine_fold_ledgers(ledgers, os.path.join(args.out_dir, "fold_source_online.txt"))
            distill["ledger"], distill["ledger_lines_from"] = combined, [os.path.basename(one) for one in kept]
            if not kept:
                distill["problems"].append("no seat wrote a fold ledger, so a reload would be asked with nothing in it")
        doc["distill"] = distill

        apply_step = {"problems": [], "skipped": bool(startup)}
        eval_before, eval_after, eval_rolled = {}, {}, {}
        if not startup:
            fold_before = door("/v1/l2/fold", fold_ask("status"))
            doc["fold_before"] = fold_before
            gen_before = int(fold_before.get("gen") or 0)
            confirm_before, confirm_before_meta = ask_texts(base, args.confirm_set,
                                                            os.path.join(args.out_dir, "resp_confirm_before.jsonl"),
                                                            "confirm_before", args.temperature, args.max_tokens,
                                                            args.reasoning)
            doc["confirm_before"], doc["confirm_before_meta"] = confirm_before, confirm_before_meta
            check_abort(abort, "the before-side held-out pass")
            eval_before = ask_eval("eval_before")
            apply_step = door("/v1/l2/fold", fold_ask("reload", distill.get("ledger") or ""))
            apply_step["ledger"] = distill.get("ledger")
            if int(apply_step.get("rows") or 0) <= 0:
                apply_step["problems"] = list(apply_step["problems"]) + [
                    "the reload answered with 0 rows in the ledger: the tier was handed a ledger that notes nothing"]
            check_abort(abort, "the confirm pass on the difference")
            confirm_after, confirm_after_meta = ask_texts(base, args.confirm_set,
                                                          os.path.join(args.out_dir, "resp_confirm_after.jsonl"),
                                                          "confirm_after", args.temperature, args.max_tokens,
                                                          args.reasoning)
            doc["confirm_after"], doc["confirm_after_meta"] = confirm_after, confirm_after_meta
            doc["pass_coding_after"] = pilot.ask_grade(port, args.coding_set, args.out_dir, "coding_after",
                                                       args.max_tokens, args.reasoning)
            check_abort(abort, "the after-side held-out pass")
            eval_after = ask_eval("eval_after")
            fold_after = door("/v1/l2/fold", fold_ask("status"))
            doc["fold_after"] = fold_after
            doc["fired"] = fired_delta(fold_before, fold_after)
            apply_step["problems"] = list(apply_step["problems"]) + list(doc["fired"]["problems"])
            doc["changed"] = outputs_changed(confirm_before, confirm_after)
            grade_after = doc["pass_coding_after"]
            if not doc["changed"]["changed"] and grade_after.get("sha_responses") == forward.get("sha_responses"):
                problem = "nothing moved: the confirm answers and the coding answers are byte for byte what they were"
                doc["changed"]["problems"] = [problem]
                apply_step["problems"] = list(apply_step["problems"]) + [problem]
            else:
                doc["changed"]["problems"] = []
            coding = shift_row(forward, grade_after, "experience set (%s)"
                               % os.path.basename(args.coding_set), gate=True)
            doc["coding"] = coding
            # The held-out set is what makes this a learning result and not a rehearsal: it was never asked into the
            # tap, never hinted, never a row the difference was fitted on.  Only a loss there fails the run.
            doc["shift"] = {"experience": coding,
                            "held_out": (shift_row(eval_before, eval_after,
                                                   "held-out set (%s)" % os.path.basename(args.eval_set), gate=True)
                                         if args.eval_set else {"skipped": True, "problems": []}),
                            "held_out_rolled_back": {"pending": True}, "problems": []}
            doc["shift"]["improved"] = bool(coding.get("improved")) or \
                bool((doc["shift"]["held_out"] or {}).get("improved"))
            doc["shift"]["problems"] = list((doc["shift"]["held_out"] or {}).get("problems") or [])
            doc["reload_gen_after"] = int(apply_step.get("gen") or 0)
        doc["apply"] = apply_step

        # Keep it, or take it back.  8b-3 always went back to the mother, because a rehearsal has to be wiped;
        # 8b-6 opens the other door, because an idle loop that can never adopt anything only ever rehearses.  The
        # decision is made from figures the cycle already measured -- it does not re-grade anything.
        decision = promote_decision(doc, args.min_gain, bool(args.keep_on_pass or args.promote_dir))
        doc["decision"] = decision
        if decision["promote_asked"] and decision["action"] == "promote":
            # An adopt is only an adopt once the running engine is reading the *adopted* files: the temp banks under
            # out_dir keep exactly the names the next cycle writes over, so a difference left loaded from them is a
            # difference the next cycle invalidates without saying so.  Copy, write the rebased ledger, reload onto
            # it -- and anything that fails or raises falls through to the way back below, instead of leaving an
            # uncertified temporary difference loaded in a server nobody restarted.
            try:
                place = promote_place(args.out_dir, args.promote_dir)
                if not place.get("ok"):
                    decision["problems"].append(place.get("why") or "the promote directory was refused")
                    decision["action"] = "rollback"
                    decision["reason"] = "%s; and %s" % (decision["reason"], decision["problems"][-1])
                else:
                    promoted = promote_cycle(args.out_dir, place,
                                             str((doc.get("distill") or {}).get("ledger") or ""))
                    decision["promoted"] = promoted
                    decision["promoted_ledger"] = str(promoted.get("ledger") or "")
                    if promoted["problems"]:
                        decision["problems"].extend(promoted["problems"])
                        decision["action"] = "rollback"
                        decision["reason"] = "%s; and the adopt could not be written: %s" \
                            % (decision["reason"], "; ".join(promoted["problems"]))
                    else:
                        onto = door("/v1/l2/fold", fold_ask("reload", promoted["ledger"]))
                        decision["promoted_reload"] = onto
                        if not onto.get("ok"):
                            decision["problems"].append(
                                "the adopted ledger %s would not reload: %s"
                                % (promoted["ledger"],
                                   "; ".join(str(one) for one in (onto.get("problems") or []))
                                   or str(onto.get("why") or "")
                                   or "the front-end answered %s" % onto.get("http")))
                            decision["action"] = "rollback"
                            decision["reason"] = "%s; and the adopted ledger would not load: %s" \
                                % (decision["reason"], decision["problems"][-1])
                        else:
                            decision["reason"] = ("%s; the engine now runs %s (gen %s in %s ms), and that ledger is "
                                                  "the way back" % (decision["reason"], promoted["ledger"],
                                                                    onto.get("gen"), onto.get("took_ms")))
            except Exception as exc:                            # noqa: BLE001 - a raising adopt is a rejection
                # The live run of 2026-12-30 is this branch: the copy raised `NameError: name 'io' is not defined`
                # and the server was left at gen 1 -- the temp ledger -- with no rollback asked for at all.
                decision["promoted_raise"] = "%s: %s" % (type(exc).__name__, exc)
                decision["problems"].append("the adopt raised %s" % decision["promoted_raise"])
                decision["action"] = "rollback"
                decision["reason"] = "%s; and the adopt raised %s" % (decision["reason"],
                                                                      decision["promoted_raise"])
        doc["decision"] = decision

        # the way back, whatever the proof came to: a live engine is never left holding a delta this cycle decided not
        # to certify -- and when it did certify one, the way back is the adopted ledger rather than the mother
        # `decision` is the single arbiter: a copy that raised, or an adopted ledger the engine would not load, has
        # already moved the action back to `rollback` above, and this run owes the server the way back.
        keep_active = bool(promoted.get("ledger")) and not (promoted.get("problems") or []) \
            and decision.get("action") == "promote"
        rollback = {"problems": [], "skipped": True}
        if not startup and apply_step.get("ok") and not keep_active:
            way_back = str(args.rollback_ledger or "")
            if way_back and not os.path.exists(way_back):
                rollback["problems"].append(
                    "--rollback-ledger names %s, which is not on the drive: the boot's own empty ledger stands in, "
                    "and that is the mother rather than the last adopted difference" % way_back)
                way_back = ""
            back = door("/v1/l2/fold", fold_ask("reload", way_back))
            back["ledger"] = way_back or "(the boot's own fold source: the mother with nothing added)"
            back["rows_after"] = int(back.get("rows") or 0)
            rolled, rolled_meta = ask_texts(base, args.confirm_set, os.path.join(args.out_dir,
                                                                                "resp_confirm_rolledback.jsonl"),
                                            "confirm_rolledback", args.temperature, args.max_tokens, args.reasoning)
            doc["confirm_rolledback"], doc["confirm_rolledback_meta"] = rolled, rolled_meta
            eval_rolled = ask_eval("eval_rolled_back")
            doc["shift"]["held_out_rolled_back"] = shift_row(eval_before, eval_rolled, "held-out after the rollback")
            doc["shift"]["rolled_back_to_before"] = bool(eval_rolled) and \
                str(eval_rolled.get("sha_responses") or "") == str(eval_before.get("sha_responses") or "")
            held = doc.get("confirm_before") or {}
            back["restored"] = bool(held) and rolled == held
            if not back["restored"]:
                doc.setdefault("warnings", []).append(
                    "the rollback answered ok and the ledger is empty again, but the confirm answers are not byte for byte "
                    "what they were before the swap: read confirm_rolledback against confirm_before")
            rollback = back
            doc["reload_gen_final"] = int(rollback.get("gen") or 0)
            landed = True
        elif keep_active:
            # nothing went back, so there is nothing to compare against: say so in the two places a reader looks
            # instead of leaving a `pending` row that reads like a measurement
            doc["shift"]["held_out_rolled_back"] = {"skipped": True, "problems": [],
                                                    "reason": "the cycle adopted its difference"}
            rollback = {"problems": [], "skipped": True,
                        "reason": "promoted: the engine now reads the adopted ledger %s, so the temporary banks this "
                                  "cycle worked from can be overwritten by the next one without touching what is "
                                  "loaded" % str(promoted.get("ledger") or "")}
            landed = True
        doc["rollback"] = rollback

    except (Exception, SystemExit) as exc:                        # noqa: BLE001 - a crash still has to leave
        # its stage stopped and its JSON written: the desk of 2026-12-29 lost an 8002 exactly this way
        # A CycleAbort is not a crash: somebody asked for the slot back.  It gets the same landing (below) and no
        # traceback, and it is written as `interrupted` so the loop does not count an interrupted measurement as a
        # broken pipeline -- the live grow run of 2026-12-30 spent 41 minutes in a cycle a SIGTERM could not enter.
        if isinstance(exc, CycleAbort):
            aborted = "interrupted: %s" % exc
            doc["interrupted"] = str(exc)
        else:
            aborted = "%s: %s" % (type(exc).__name__, exc)
            doc["traceback"] = traceback.format_exc()[-1200:]
        log("aborted: %s" % aborted)
        # A lost hand-over leaves the tap holding the window it just opened, and the next cycle's first rotate closes
        # that window as "the boot's own" -- the one shape this cycle marks expect_rows=False, which is safe to
        # discard.  Ask the door once more, never raising, so the run document says where the tap stands instead of
        # leaving the reader to guess whether the server is holding an unnamed window right now.
        if isinstance(exc, HandoverLost) and doc.get("tap_door"):
            try:
                doc["tap_after_loss"] = door("/v1/l8/tap", tap_ask("status"), timeout=8.0)
            except Exception as inner:                            # noqa: BLE001 - the reason is already written
                doc["tap_after_loss"] = {
                    "problems": ["the tap status after the lost hand-over raised %s: %s"
                                 % (type(inner).__name__, inner)]}
        # And a crash after a successful apply has to leave the engine where the operator put it, not on a
        # difference this run never certified.  The live run of 2026-12-30 is exactly that: the adopt raised, the
        # way-back reload below was skipped, and 8002 went on serving with `gen 1` -- the temp ledger -- inside it.
        # No re-grading here: the run is already broken, and the answer of the door is the evidence.
        if apply_step.get("ok") and not landed:
            try:
                way = str(args.rollback_ledger or "")
                if way and not os.path.exists(way):
                    way = ""
                back = door("/v1/l2/fold", fold_ask("reload", way))
                back["ledger"] = way or "(the boot's own fold source: the mother with nothing added)"
                back["rows_after"] = int(back.get("rows") or 0)
                back["fail_closed"] = True
                back["reason"] = ("the cycle aborted at %s, so this run lands the engine on %s rather than leaving "
                                  "an uncertified difference loaded" % (aborted, back["ledger"]))
                doc["rollback"] = back
                doc["reload_gen_final"] = int(back.get("gen") or 0)
                if not back.get("ok"):
                    doc.setdefault("warnings", []).append(
                        "the fail-closed rollback did not answer ok: read %s against the engine's own log"
                        % back["ledger"])
                log("landed: %s -> gen %s" % (back["ledger"], back.get("gen")))
            except Exception as inner:                            # noqa: BLE001 - landing failure is reported, not raised
                doc["rollback"] = {"problems": ["the fail-closed rollback itself raised %s: %s"
                                                % (type(inner).__name__, inner)], "fail_closed": True, "ok": False}
                log("landing failed: %s" % doc["rollback"]["problems"][0])
    code_now = pilot.health(port)
    doc["final_health"] = {"health": code_now, "server_up": code_now == 200, "problems": []}
    if code_now != 200:
        doc["final_health"]["problems"].append("the inference server answers /health %s at the end of the cycle"
                                               % code_now)
    windows, last_tap_gen = doc.get("windows") or {}, 0
    for one in windows.values():
        try:
            last_tap_gen = max(last_tap_gen, int(one.get("gen") or 0))
        except (TypeError, ValueError):
            continue
    doc["same_process"] = same_process(engine_pid, _alive(engine_pid),
                                       int((doc.get("fold_before") or {}).get("gen") or 0),
                                       int(doc.get("reload_gen_final") or doc.get("reload_gen_after") or 0),
                                       int((doc.get("tap_door") or {}).get("gen") or 0), last_tap_gen)
    doc["startup_problems"] = list(startup)
    doc["aborted"] = aborted                                    # judge reads this one, so it cannot be missed
    if args.boot and proc is not None:
        try:
            doc["stage_stop"] = stop_ours(proc, port, run_json)  # --boot means this run owns the process
        except Exception as exc:                                 # noqa: BLE001 - the hand-back is the point
            doc["stage_stop"] = {"problems": ["handing the stage back raised %s: %s"
                                              % (type(exc).__name__, exc)], "port_still_open": True}
    judge(doc)
    doc["took_s"] = round(time.time() - started, 1)
    live = [one.get("from") for one in (promoted.get("copied") or []) if one.get("from")]
    # This cycle's own originals -- the banks it copied, and the base leaves its adopted ledger keeps naming -- go on
    # the protect list by hand.  Every path an ADOPTED ledger names is protected inside sweep() itself, so a rollback
    # to an older generation, or a plain engine restart reading that ledger, never reloads a file the sweep took back.
    live += [one.get("path") for one in (promoted.get("bases") or []) if one.get("path")]
    doc["sweep"] = {"kept": True} if args.keep else sweep(args.out_dir, tap_dir, protect=live)
    if args.json_out:
        kc.dump_json(args.json_out, doc)
    print(json.dumps(doc, ensure_ascii=False, indent=1, sort_keys=True))
    return 0 if doc["ok"] else 1


class _SolverArgs:
    """The four figures `pilot.distill_argv` reads, so the solver call is the pilots and not a copy of it."""

    def __init__(self, mother_gguf, rank, out_dir, port):
        self.mother_gguf = mother_gguf
        self.rank = int(rank)
        self.out_dir = out_dir
        self.port = int(port)


def _alive(pid):
    if not int(pid or 0):
        return None
    try:
        os.kill(int(pid), 0)
    except OSError:
        return False
    return True


# ---------------------------------------------------------------- keeping a cycle, or taking it back
def set_with_max_tokens(set_path, out_dir, floor):
    """A copy of a question set whose items may answer with at least `floor` tokens, or the set itself.

    `ask_texts` and `l8_teacher.py` both prefer the *item's* own number (l8b2_online_idle.py:563 / l8_teacher.py:264),
    so --max-tokens is only ever a fallback for items that name none: raising a cut-off has to touch the item.  The
    desk run of 2026-12-29 lost four experience answers and three held-out ones to `finish_reason=length` at 512
    tokens (logs/tmp/s8b15_hot6/resp_before.jsonl, resp_eval_before.jsonl), and a code block cut before its last line
    grades as a SyntaxError -- a measurement of the token cap, not of the swap.  Nothing here edits a shipped set: the
    copy lives under out_dir and is named for the floor it carries, so the same floor is written once per cycle."""
    try:
        need = int(floor or 0)
    except (TypeError, ValueError):
        need = 0
    if need <= 0:
        return set_path, {"set": set_path, "floor": 0, "raised": 0}
    items = lt.load_items(set_path)
    raised = []
    for one in items:
        have = 0
        try:
            have = int(one.get("max_tokens") or 0)
        except (TypeError, ValueError):
            have = 0
        if have < need:
            one["max_tokens"] = need
            raised.append(str(one.get("id") or ""))
    if not raised:
        return set_path, {"set": set_path, "original": set_path, "floor": need, "raised": 0}
    out_path = os.path.join(out_dir, "set_mt%d_%s" % (need, os.path.basename(set_path)))
    os.makedirs(out_dir, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as fh:
        for one in items:
            fh.write(json.dumps(one, ensure_ascii=False) + "\n")
    return out_path, {"set": out_path, "original": set_path, "floor": need, "raised": len(raised), "ids": raised}


def resolve_ledger_ref(ref, out_dir):
    """`${L8B2_OUT}/leaf` as the file it means to this run, or "" when it is not one of the two knobs.

    The engine resolves the same shape at bank128.hpp:1093-1108 and refuses anything else (`knob_ref_shape`), so this
    is deliberately as narrow as the engine is: an absolute path here would be a file we copy and no reload finds."""
    text = str(ref or "")
    if not text.startswith("${"):
        return ""
    close = text.find("}")
    if close < 0:
        return ""
    name, tail = text[2:close], text[close + 1:]
    roots = {"L8B2_OUT": str(out_dir), "ZB128_L8_OUT": os.path.join(str(out_dir), "base")}
    base = roots.get(name)
    if not base:
        return ""
    return os.path.normpath(os.path.join(base, tail.lstrip("/")))


def rebase_ledger_ref(ref, rel):
    """`${L8B2_OUT}/leaf` for the copy that now sits at `${L8B2_OUT}/<rel>/leaf`."""
    # Only the DELTA bank may travel through here.  A base reference must keep the exact string the encoder folded
    # (delta_decode.hpp:185-195 puts the reference text into the digest seed), so rebasing `base=` rewrites an
    # identity the bytes did not change and every row of the adopted ledger comes back refused.
    text = str(ref or "")
    close = text.find("}")
    if close < 0:
        return text
    return "%s/%s/%s" % (text[:close + 1], str(rel).strip("/"), text[close + 1:].lstrip("/"))


def next_generation_leaf(parent):
    """`gen_0001`, `gen_0002`, ... -- the next free number under `parent`, counted from what is on the drive."""
    highest = 0
    try:
        names = os.listdir(parent)
    except OSError:
        names = []
    for one in names:
        text = str(one)
        if text.startswith("gen_") and text[4:].isdigit():
            highest = max(highest, int(text[4:]))
    return "gen_%04d" % (highest + 1)


def promote_place(out_dir, requested=""):
    """Where an adopted cycle's weights go so that a later reload can still read them.

    A fold ledger names its banks `${L8B2_OUT}/...` and its identity bases `${ZB128_L8_OUT}/...`, and
    `resolve_ref` (bank128.hpp:1093-1108) joins those onto the directories the *running* engine was booted with -- an
    absolute path is refused before the join.  So an adopted set has to live under the boot's own `L8B2_OUT`: the
    delta banks at `<out_dir>/<rel>`, and the ledger rewrites `bank=` onto that sub-path.  The identity bases are
    NOT moved or rewritten: their `base=` keeps naming `<out_dir>/base/<leaf>`, because the digest a delta carries
    is folded from that reference string (delta_decode.hpp:185-195) and a rebase of it alone turns a certified row
    into a refusal (the grow run of 2026-12-31 lost all six rows of gen_0001 and gen_0002 that way).
    A directory outside the run's own is refused here rather than written and discovered unreadable at the next
    reload."""
    root = os.path.abspath(str(out_dir))
    want = os.path.abspath(str(requested or os.path.join(out_dir, "adopted")))
    rel = os.path.relpath(want, root)
    if os.path.isabs(rel) or rel.split(os.sep)[0] == "..":
        return {"ok": False, "dir": want,
                "why": "--promote-dir %s sits outside this run's own %s: a ledger names its banks ${L8B2_OUT}/... and "
                       "resolve_ref (bank128.hpp:1093-1108) joins that onto the directory the running engine was "
                       "booted with, so a copy out there is a ledger no later reload can read" % (want, root)}
    leaf = os.path.basename(want)
    if not (leaf.startswith("gen_") and leaf[4:].isdigit()):
        want = os.path.join(want, next_generation_leaf(want))
        rel = os.path.relpath(want, root)
    return {"ok": True, "dir": want, "base_dir": os.path.join(root, "base", rel), "rel": rel,
            "generation": os.path.basename(want),
            "note": "delta banks at ${L8B2_OUT}/%s, identity bases left naming their original ${ZB128_L8_OUT}/leaf" % rel}


def _copy_into(src_path, dst_path):
    """One file, byte for byte, into a directory that may not exist yet.  Answers the bytes copied."""
    parent = os.path.dirname(dst_path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    size = 0
    with open(src_path, "rb") as reader, open(dst_path, "wb") as writer:
        while True:
            chunk = reader.read(1024 * 1024)
            if not chunk:
                break
            writer.write(chunk)
            size += len(chunk)
    return size


def promote_cycle(out_dir, place, ledger_path):
    """Copy a certified cycle's banks under `${L8B2_OUT}` and write the ledger that names the copies.

    The originals stay where the running engine already resolved them: `fold_plan()` re-reads the ledger that is
    loaded (l2_pf.cu's arena_base_holds checks a bank's digest against the arena), so moving a bank out from under a
    live delta would turn an adopted difference into a silent refusal at the next plan.  `main` therefore protects the
    originals from the sweep for as long as this cycle's reload stands, and the adopted copies are what the *next*
    cycle's --rollback-ledger points at.

    Only the DELTA moves.  A base bank is a byte-for-byte copy of a row the model already has, and the engine decides
    whether a difference may be added by folding the base's OWN row table together with the `base=` reference that
    named it (delta_decode.hpp:185-195, asked with the ledger's own string at engine.cu:2838).  Copying the base and
    rewriting `base=` therefore broke an identity the bytes never changed -- every adopted row came back
    `refused` and the tier registry re-noted 0 rows (grow log 5777-5784) -- so an adopted ledger keeps naming the
    original base leaf, and `adopted_protected` is what keeps that leaf off the next cycle's sweep."""
    out = {"dir": place.get("dir", ""), "base_dir": place.get("base_dir", ""), "rel": place.get("rel", ""),
           "generation": place.get("generation", ""),
           "ledger": os.path.join(str(place.get("dir") or ""), ADOPTED_LEDGER_NAME),
           "copied": [], "bytes": 0, "problems": [], "bases": []}
    if not place.get("ok"):
        out["problems"].append(place.get("why") or "the promote directory was refused")
        return out
    if not ledger_path or not os.path.exists(ledger_path):
        out["problems"].append("there is no combined fold ledger (%s) to adopt" % (ledger_path or "nothing named"))
        return out
    rows = []
    # This file imports argparse / glob / json / os / sys / time / traceback, and `io` is not among them: the live
    # run of 2026-12-30 reached this line and died with `NameError: name 'io' is not defined`, four minutes and one
    # boot into its own adoption.  A plain `with open` needs no import and closes the handle on the way out.
    try:
        with open(ledger_path, encoding="utf-8") as reader:
            body = reader.read()
    except OSError as exc:
        out["problems"].append("the combined ledger %s could not be read: %s" % (ledger_path, exc))
        return out
    for text in body.splitlines():
        line = text.strip()
        if line and not line.startswith("#"):
            rows.append(line)
    if not rows:
        out["problems"].append("%s notes no row, so there is nothing worth adopting" % os.path.basename(ledger_path))
        return out
    rewritten = []
    for line in rows:
        tokens, broke = [], False
        for token in line.split():
            key, sep, value = token.partition("=")
            if sep and key in ("bank", "base"):
                src_path = resolve_ledger_ref(value, out_dir)
                if not src_path:
                    out["problems"].append("%s=%s is not a ${L8B2_OUT} / ${ZB128_L8_OUT} reference this run can copy"
                                           % (key, value))
                    broke = True
                    break
                if not os.path.exists(src_path):
                    out["problems"].append("%s=%s resolves to %s, which is not on the drive: the difference is loaded "
                                           "but its bank is gone" % (key, value, src_path))
                    broke = True
                    break
                if key == "base":
                    # The reference string, not a new copy: the digest is folded over it.  What has to survive is the
                    # FILE at that reference, which adopted_protected keeps away from the sweep.
                    out["bases"].append({"ref": value, "path": src_path,
                                         "idx": os.path.exists(src_path + ".idx")})
                    tokens.append(token)
                    continue
                dst = os.path.join(out["dir"], os.path.basename(src_path))
                try:
                    moved = _copy_into(src_path, dst)
                except OSError as exc:
                    out["problems"].append("the adopted copy of %s failed: %s" % (os.path.basename(src_path), exc))
                    broke = True
                    break
                out["copied"].append({"from": src_path, "to": dst, "bytes": moved})
                out["bytes"] += moved
                # a delta bank is nothing without the index that names its rows
                side = src_path + ".idx"
                if os.path.exists(side):
                    moved = _copy_into(side, dst + ".idx")
                    out["copied"].append({"from": side, "to": dst + ".idx", "bytes": moved})
                    out["bytes"] += moved
                tokens.append("%s=%s" % (key, rebase_ledger_ref(value, out["rel"])))
            else:
                tokens.append(token)
        if broke:
            continue
        rewritten.append(" ".join(tokens))
    # the manifest and the solver's per-seat ledgers are small, and they are what a reader of an adopted generation
    # needs to know which bank was fitted from which rows
    for pattern in ("*.manifest", "graduates_*.txt"):
        for leaf in sorted(_glob.glob(os.path.join(out_dir, pattern))):
            try:
                moved = _copy_into(leaf, os.path.join(out["dir"], os.path.basename(leaf)))
            except OSError:
                continue
            out["copied"].append({"from": leaf, "to": os.path.join(out["dir"], os.path.basename(leaf)),
                                  "bytes": moved, "kind": "book"})
            out["bytes"] += moved
    if not rewritten:
        out["problems"].append("every row of %s failed to copy, so no adopted ledger was written"
                               % os.path.basename(ledger_path))
        return out
    try:
        with open(out["ledger"], "w", encoding="utf-8") as fh:
            fh.write("# Step 8b-6: the difference this cycle certified, copied under ${L8B2_OUT} so a later reload\n")
            fh.write("# finds it at the same relative place.  Rows are the cycle's own, with bank= rebased onto %s\n" % out["rel"])
            fh.write("# and base= left naming the original leaf its digest was folded from (delta_decode.hpp:185-195).\n")
            fh.write("# The originals stay loaded until the next reload, and every path named here stays off the sweep.\n")
            fh.write("\n".join(rewritten) + "\n")
    except OSError as exc:
        out["problems"].append("the adopted ledger could not be written: %s" % exc)
        return out
    out["rows"] = len(rewritten)
    return out


def promote_decision(doc, min_gain=0.0, promote_asked=False):
    """Adopt what this cycle proved, or take it back -- from figures the cycle already measured.

    Three things have to hold at once, and none of them is re-graded here (the desk has one grader, l8_teacher.py):

      * the general confirm set still answers: nothing came back empty, the ask itself reported nothing, and the same
        number of questions were answered as before the swap -- a difference that stops an answer being an answer is
        a defect, not a regression (logs/tmp/s8b15_hot6 `confirm_after`);
      * neither the experience set nor the held-out set went *down* (`shift_row`'s own `regressed`, which also counts
        a question that broke);
      * at least one of them went *up* by more than --min-gain.

    The held-out side is the one that matters -- an experience set can be improved by rehearsal -- but it is optional,
    so a run without --eval-set decides on the experience side alone."""
    shift = doc.get("shift") or {}
    exp = shift.get("experience") or {}
    held = shift.get("held_out") or {}
    moved = doc.get("changed") or {}
    meta = doc.get("confirm_after_meta") or {}
    reasons = []
    if not (doc.get("apply") or {}).get("ok"):
        reasons.append("the reload did not answer ok, so there is no difference in the engine to keep")
    after = doc.get("confirm_after") or {}
    if not after:
        reasons.append("no confirm answers were taken after the swap, so nothing shows the mother still answers")
    empty = sorted(str(one) for one in (moved.get("empty_ids") or []))
    if empty:
        reasons.append("%d confirm answer(s) came back empty after the swap: %s" % (len(empty), ", ".join(empty)))
    if meta.get("problems"):
        reasons.append("the confirm pass after the swap reported %s" % "; ".join(meta.get("problems") or []))
    asked_after, asked_before = int(meta.get("asked") or 0), int((doc.get("confirm_before_meta") or {}).get("asked") or 0)
    if asked_after != asked_before:
        reasons.append("the confirm set answered %d question(s) after the swap and %d before it"
                       % (asked_after, asked_before))
    if exp.get("regressed"):
        reasons.append("the experience set went down: pass@1 %s -> %s (broke: %s)"
                       % (exp.get("before_pass_at_1"), exp.get("after_pass_at_1"),
                          ",".join(exp.get("broke_ids") or [])))
    if held.get("regressed"):
        reasons.append("the held-out set went down: pass@1 %s -> %s (broke: %s)"
                       % (held.get("before_pass_at_1"), held.get("after_pass_at_1"),
                          ",".join(held.get("broke_ids") or [])))
    deltas = [0.0]
    for one in (exp, held):
        try:
            deltas.append(float(one.get("delta") or 0.0))
        except (TypeError, ValueError):
            continue
    gain = max(deltas)
    floor = float(min_gain or 0.0)
    if not gain > floor:
        reasons.append("neither set moved up by more than %s: experience %s, held-out %s"
                       % (floor, exp.get("delta") if exp else "not asked", held.get("delta") if held else "not asked"))
    return {"action": ("promote" if (promote_asked and not reasons) else "rollback"),
            "promote_asked": bool(promote_asked),
            "reason": ("; ".join(reasons) if reasons else
                       "nothing regressed and at least one set moved up by more than %s" % floor),
            "reasons": reasons, "min_gain": floor, "gain": round(gain, 6),
            "experience_delta": (exp.get("delta") if exp else None),
            "held_out_delta": (held.get("delta") if held else None),
            "confirm_empty": empty, "promoted_ledger": "", "problems": []}


def sweep(out_dir, tap_dir, protect=()):
    """No disposable weight left on the working drive: the delta and base banks, and this cycle's tap leaves.

    `protect` names the files an adopted cycle is still running.  The engine resolved those paths when the reload
    landed and `fold_plan()` re-reads the ledger that is loaded, so deleting one under a live delta would show up as
    a refusal nobody asked for -- and an adopted generation is exactly the case where the originals are still live.
    Every path an adopted ledger names (`adopted_protected`) is protected by the rule itself, not only by the caller:
    the base leaf a delta folds its digest against sits in `<out>/base/`, which is the very directory the NEXT cycle
    sweeps, so a sweep that did not know about adoptions turns a certified difference into a missing file -- and an
    unrenamable reference string is why that leaf has to stay put in the first place."""
    keep = set()
    for one in list(protect or ()) + adopted_protected(out_dir):
        text = str(one or "").strip()
        if text:
            keep.add(os.path.abspath(text))
    patterns = [os.path.join(out_dir, "*.bank128"), os.path.join(out_dir, "*.bank128.idx"),
                os.path.join(out_dir, "base", "*.bank128"), os.path.join(out_dir, "base", "*.bank128.idx"),
                os.path.join(out_dir, "*.staging*"), os.path.join(out_dir, "base", "*staging*"),
                os.path.join(out_dir, "work", "*.safetensors"),
                os.path.join(tap_dir or "", "l8tap-dim*-card*.bin")]
    gone, size, guarded = [], 0, []
    for pattern in patterns:
        for path in _glob.glob(pattern):
            if os.path.abspath(path) in keep:
                guarded.append(os.path.basename(path))
                continue
            try:
                size += int(os.path.getsize(path))
                os.remove(path)
                gone.append(os.path.basename(path))
            except OSError:
                pass
    return {"removed": gone, "bytes": size, "patterns": patterns, "protected": guarded}


def ledger_rows(ledger_path):
    """The non-comment rows of a fold ledger, each as `{key: value}`, in file order (bad file answers [])."""
    try:
        with open(ledger_path, encoding="utf-8") as reader:
            body = reader.read()
    except OSError:
        return []
    rows = []
    for text in body.splitlines():
        line = text.strip()
        if not line or line.startswith("#"):
            continue
        rows.append(dict(one.split("=", 1) for one in line.split() if "=" in one))
    return rows


def ledger_named_paths(ledger_path, out_dir):
    """Every bank and base file a ledger resolves to, with the `.idx` sidecars a reload needs beside them."""
    paths = []
    for row in ledger_rows(ledger_path):
        for key in ("bank", "base"):
            path = resolve_ledger_ref(row.get(key) or "", out_dir)
            if not path:
                continue
            paths.append(path)
            paths.append(path + ".idx")
    return paths


def adopted_ledgers(out_dir):
    """`(generation_leaf, ledger_path)` for every adopted generation still on the drive, oldest leaf first."""
    root = os.path.join(str(out_dir), "adopted")
    try:
        names = sorted(one for one in os.listdir(root) if one.startswith("gen_") and one[4:].isdigit())
    except OSError:
        return []
    found = []
    for one in names:
        leaf = os.path.join(root, one, ADOPTED_LEDGER_NAME)
        if os.path.exists(leaf):
            found.append((one, leaf))
    return found


def adopted_protected(out_dir):
    """Every file an adopted generation still names, so the next cycle's sweep cannot make a difference unreadable.

    A delta bank is safe inside its own `adopted/gen_NNNN/` (the sweep's globs are not recursive), but the base leaf
    it folds its digest against sits at `<out>/base/<leaf>`, in the same directory the next cycle sweeps.  Without
    this, a rollback to an older generation -- or a plain engine restart reading the adopted ledger -- is a refusal."""
    paths = []
    for _gen, ledger in adopted_ledgers(out_dir):
        paths.extend(ledger_named_paths(ledger, out_dir))
    return paths


def un_rebase_base_ref(ref):
    """`${ZB128_L8_OUT}/adopted/gen_0002/leaf` back to `${ZB128_L8_OUT}/leaf`; anything else answers as-is."""
    text = str(ref or "")
    close = text.find("}")
    if close < 0:
        return text
    head, parts = text[:close + 1], text[close + 1:].lstrip("/").split("/")
    if len(parts) >= 3 and parts[0] == "adopted" and parts[1].startswith("gen_") and parts[1][4:].isdigit():
        return "%s/%s" % (head, "/".join(parts[2:]))
    return text


def repair_adopted_ledger(ledger_path, out_dir, apply_changes=False):
    """Put one adopted ledger's `base=` back onto the leaf its digest was folded from.

    Nothing is written unless `apply_changes`.  A base leaf a later sweep has already taken back comes out of the
    generation's own copy under `<out>/base/<gen_rel>/` -- byte for byte the row the encoder folded -- and the ledger
    is only rewritten once that file is where the reference says it is."""
    rep = {"ledger": str(ledger_path), "rows": 0, "refs_fixed": 0, "refs_ok": 0, "restored": [], "missing": [],
           "problems": [], "applied": bool(apply_changes), "backup": ""}
    try:
        with open(ledger_path, encoding="utf-8") as reader:
            body = reader.read()
    except OSError as exc:
        rep["problems"].append("%s could not be read: %s" % (ledger_path, exc))
        return rep
    root = os.path.abspath(str(out_dir))
    place = os.path.relpath(os.path.dirname(os.path.abspath(str(ledger_path))), root)
    gen_rel = place.replace(os.sep, "/")
    lines, changed = [], False
    for text in body.splitlines():
        line = text.strip()
        if not line or line.startswith("#"):
            lines.append(text)
            continue
        rep["rows"] += 1
        tokens = []
        for token in line.split():
            key, sep, value = token.partition("=")
            if not (sep and key == "base"):
                tokens.append(token)
                continue
            want = un_rebase_base_ref(value)
            path = resolve_ledger_ref(want, out_dir)
            if not path:
                rep["problems"].append("%s=%s is not a ${ZB128_L8_OUT} reference this run can name" % (key, value))
                tokens.append(token)
                continue
            if path and os.path.exists(path):
                if want == value:
                    rep["refs_ok"] += 1
                    tokens.append(token)
                else:
                    rep["refs_fixed"] += 1
                    changed = True
                    tokens.append("base=%s" % want)
                continue
            copy_src = os.path.join(str(out_dir), "base", gen_rel, os.path.basename(path))
            if not os.path.exists(copy_src):
                rep["missing"].append({"ref": want, "path": path, "copy": copy_src})
                tokens.append(token)
                continue
            if apply_changes:
                try:
                    _copy_into(copy_src, path)
                    if os.path.exists(copy_src + ".idx"):
                        _copy_into(copy_src + ".idx", path + ".idx")
                except OSError as exc:
                    rep["problems"].append("the base leaf %s could not be restored from %s: %s"
                                           % (path, copy_src, exc))
                    tokens.append(token)
                    continue
            rep["restored"].append({"from": copy_src, "to": path, "copied": bool(apply_changes)})
            if want != value:
                rep["refs_fixed"] += 1
                changed = True
            tokens.append("base=%s" % want)
        lines.append(" ".join(tokens))
    if not apply_changes:
        return rep
    if not (changed or rep["restored"]):
        return rep
    if rep["missing"]:
        rep["problems"].append("%s still names a base leaf nothing can answer (%d left), so the ledger was not rewritten"
                               % (ledger_path, len(rep["missing"])))
        return rep
    try:
        if changed:
            rep["backup"] = "%s.bak_base_ref" % ledger_path
            _copy_into(ledger_path, rep["backup"])
        with open(ledger_path, "w", encoding="utf-8") as fh:
            fh.write("\n".join(lines) + ("\n" if lines else ""))
    except OSError as exc:
        rep["problems"].append("the repaired ledger could not be written: %s" % exc)
    return rep


def repair_adopted_ledgers(out_dir, apply_changes=False):
    """Repair every adopted ledger under `<out>/adopted`, and name the base leaves nothing can answer."""
    report = {"out_dir": str(out_dir), "apply": bool(apply_changes), "ledgers": [], "missing": [], "problems": [],
              "stale_base_copies": []}
    for gen, ledger in adopted_ledgers(out_dir):
        one = repair_adopted_ledger(ledger, out_dir, apply_changes=apply_changes)
        one["generation"] = gen
        report["ledgers"].append(one)
        report["missing"].extend(one["missing"])
        report["problems"].extend(one["problems"])
    # the generation's own base copies, which a repaired ledger no longer names: dead weight, reported not deleted
    for gen, _ledger in adopted_ledgers(out_dir):
        root = os.path.join(str(out_dir), "base", "adopted", gen)
        try:
            names = sorted(one for one in os.listdir(root) if one.endswith(".bank128"))
        except OSError:
            continue
        size = 0
        for one in names:
            try:
                size += int(os.path.getsize(os.path.join(root, one)))
            except OSError:
                pass
        if names:
            report["stale_base_copies"].append({"generation": gen, "dir": root, "banks": len(names), "bytes": size})
    return report


if __name__ == "__main__":
    sys.exit(main())
