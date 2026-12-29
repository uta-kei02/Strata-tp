#!/usr/bin/env python3
"""l8_teacher.py -- Stage 2 of Step 8b-1: ask, cache, and grade; never read a donor weight.

    python3 tools/l8_teacher.py list   [--set coding|general]
    python3 tools/l8_teacher.py collect --set coding --role teacher --base-url http://127.0.0.1:8010 \
                                         [--model NAME] --cache FILE [--out FILE] [--dry-run]
    python3 tools/l8_teacher.py grade  --set coding --responses FILE [--json-out FILE]

Two JSONL sets ship with the tool and nothing in them names a model:

  * `l8_bench_coding.jsonl`   14 short questions a sandbox can grade without a human -- an algorithm, a data
                              structure, an edge case, a bug to fix.  Each item carries its own `check(ns)`, so
                              correctness is "the asserts pass", not "the prose looks right";
  * `l8_bench_general.jsonl`  the ordinary-conversation set the non-degradation gate re-reads (the same prime
                              enumeration the runner's sanity prompt asks, `logs/tmp/gatec_step1/run_gatec_step1.sh:451`,
                              plus short plain answers checked only for mojibake).

A role is only a name for whose answer is being recorded: `teacher` is any endpoint that answers well, `mother`
is the model being distilled into.  Neither role reads a weight, a tensor or a GGUF file: the whole stage is
text in, text out, so a donor can live on another machine, another mount, or be a file somebody dropped in.

Re-running re-asks nothing.  An answer is keyed by (item id, role, the sha256 of the messages that were sent),
so a cache entry under an older prompt is refused rather than quietly scored against a different question.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
import time
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import l8_contract as kc  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
CODING_SET = os.path.join(HERE, "l8_bench_coding.jsonl")
GENERAL_SET = os.path.join(HERE, "l8_bench_general.jsonl")
ONLINE_EXP_SET = os.path.join(HERE, "l8_bench_online_exp.jsonl")
ONLINE_HELDOUT_SET = os.path.join(HERE, "l8_bench_online_heldout.jsonl")
#  The two online sets are the ones an idle-window cycle can finish in minutes: 12 questions to gather experience
#  from, 12 other questions held out to read whether the distilled difference generalised (Step 8b-4).
SETS = {"coding": CODING_SET, "general": GENERAL_SET,
        "online_exp": ONLINE_EXP_SET, "online_heldout": ONLINE_HELDOUT_SET}
ROLES = ("teacher", "mother")
STAGE = "8b-1.teacher"
DEFAULT_MAX_TOKENS = 512
SANDBOX_TIMEOUT_S = 20.0
#  `reference` is the solution an online teacher pass puts in front of the mother (--use-reference-teacher in
#  tools/l8b2_online_idle.py): the correction of a failed answer, kept beside the question that asked for it.
#  The grader never reads it, so a set without one grades exactly as it did before Step 8b-4.
ITEM_KEYS = {"id", "kind", "prompt", "check", "test", "max_tokens", "primes", "note", "reference"}


def set_path(name):
    if name in SETS:
        return SETS[name]
    if os.path.isfile(name):
        return name
    raise SystemExit("--set names %r, which is neither %s nor a file" % (name, " / ".join(sorted(SETS))))


def _lines(path):
    """The lines of one file, handle closed -- an unclosed read is a warning a test run has to read past."""
    with open(path, encoding="utf-8") as fh:
        return fh.read().splitlines()


def load_items(path):
    """The questions, in file order, each validated.  A malformed line refuses the set."""
    items, errors, seen = [], [], set()
    try:
        with open(path, encoding="utf-8") as fh:
            lines = fh.read().splitlines()
    except OSError as exc:
        raise SystemExit("%s: cannot be read (%s)" % (path, exc.strerror or exc))
    for ln, raw in enumerate(lines, 1):
        if not raw.strip():
            continue
        try:
            doc = json.loads(raw)
        except ValueError as exc:
            errors.append("%s:%d is not JSON (%s)" % (path, ln, exc))
            continue
        if not isinstance(doc, dict):
            errors.append("%s:%d is not an object" % (path, ln))
            continue
        extra = sorted(set(doc) - ITEM_KEYS)
        if extra:
            errors.append("%s:%d names key(s) this harness does not have: %s" % (path, ln, ", ".join(extra)))
        for key in ("id", "prompt", "check"):
            if key not in doc:
                errors.append("%s:%d names no %s" % (path, ln, key))
        if doc.get("check") not in ("python", "primes", "plain"):
            errors.append("%s:%d check=%r is not python, primes or plain" % (path, ln, doc.get("check")))
        if doc.get("check") == "python" and not str(doc.get("prompt") or "").strip():
            errors.append("%s:%d asks for python with no prompt" % (path, ln))
        if doc.get("check") == "python" and "def check(" not in str(doc.get("test") or ""):
            errors.append("%s:%d asks for python but carries no check(ns) to grade it with" % (path, ln))
        if doc.get("check") == "primes" and not (isinstance(doc.get("primes"), int) and doc["primes"] > 0):
            errors.append("%s:%d checks primes but names no prime count" % (path, ln))
        if "reference" in doc and not str(doc.get("reference") or "").strip():
            errors.append("%s:%d names a reference that is not a solution to put in front of the mother" % (path, ln))
        ident = str(doc.get("id") or "")
        if not ident or not re.fullmatch(r"[A-Za-z0-9._-]+", ident):
            errors.append("%s:%d id=%r is not a single safe token" % (path, ln, ident))
        elif ident in seen:
            errors.append("%s:%d asks for %s twice" % (path, ln, ident))
        else:
            seen.add(ident)
        items.append(doc)
    if errors:
        raise SystemExit("%s: %s" % (path, " / ".join(errors)))
    if not items:
        raise SystemExit("%s: the set answers no questions" % path)
    return items


# ------------------------------------------------------------------ the answer, as code
_FENCE = re.compile(r"```(?:[A-Za-z0-9_+-]*)\n(.*?)```", re.S)


def extract_python(text):
    """The code an answer means.  Fenced blocks are concatenated; with no fence the whole answer is the source.

    A model that answers only prose still lands here -- and the sandbox fails it for having no definition, which
    is the honest answer, not a score of zero handed out for a formatting difference."""
    body = text if isinstance(text, str) else ""
    blocks = [m.group(1) for m in _FENCE.finditer(body)]
    return ("\n".join(blocks).strip() + "\n") if blocks else body.strip()


# ------------------------------------------------------------------ the sandbox
_DRIVER = r'''
import json
import sys

answer_path, item_path = sys.argv[1], sys.argv[2]
item = json.load(open(item_path, encoding="utf-8"))
try:
    source = open(answer_path, encoding="utf-8").read()
except OSError as exc:
    print(json.dumps({"ok": False, "why": "the answer could not be read: %s" % exc}))
    raise SystemExit(0)
namespace = {"__name__": "__answer__"}
try:
    exec(compile(source, "answer.py", "exec"), namespace)
except Exception as exc:                                            # noqa: BLE001 - the answer broke, not the harness
    print(json.dumps({"ok": False, "why": "%s: %s" % (type(exc).__name__, exc)}))
    raise SystemExit(0)
try:
    exec(compile(open(item_path + ".test", encoding="utf-8").read(), "check.py", "exec"), namespace)
    check = namespace.get("check")
    if check is None:
        print(json.dumps({"ok": False, "why": "the set carries no check() for this question"}))
        raise SystemExit(0)
    verdict = check(namespace)
except Exception as exc:                                            # noqa: BLE001
    print(json.dumps({"ok": False, "why": "%s: %s" % (type(exc).__name__, exc)}))
    raise SystemExit(0)
why = "" if verdict is True else (str(verdict) if verdict else "check() answered false")
print(json.dumps({"ok": not why, "why": why}))
'''


def run_python_sandbox(answer_text, item, timeout_s=SANDBOX_TIMEOUT_S):
    """(ok, reason) for one answer, in a throwaway directory that is gone when this returns.

    `-I` so a stray `import` cannot reach the repository, a wall-clock timeout so a wrong loop cannot hang the
    gate, and one tempfile root per call so two questions never see each other's files."""
    source = extract_python(answer_text)
    with tempfile.TemporaryDirectory(prefix="l8sandbox-") as tmp:
        answer = os.path.join(tmp, "answer.py")
        item_path = os.path.join(tmp, "item.json")
        test_path = item_path + ".test"
        driver = os.path.join(tmp, "driver.py")
        for path, text in ((answer, source), (item_path, json.dumps(item)),
                           (test_path, _check_body(item)), (driver, _DRIVER)):
            with open(path, "w", encoding="utf-8") as fh:
                fh.write(text)
        try:
            done = subprocess.run([sys.executable, "-I", driver, answer, item_path], cwd=tmp, timeout=timeout_s,
                                  capture_output=True, text=True)
        except subprocess.TimeoutExpired:
            return False, "the answer did not finish within %s s" % timeout_s
        out = (done.stdout or "").strip().splitlines()
        if not out:
            return False, "the sandbox answered nothing (rc=%d)%s" % (done.returncode,
                                                                     (" / " + (done.stderr or "").strip()[:200])
                                                                     if done.stderr else "")
        try:
            verdict = json.loads(out[-1])
        except ValueError:
            return False, "the sandbox answered something that is not a verdict: %s" % out[-1][:200]
        return bool(verdict.get("ok")), str(verdict.get("why") or "")


def _check_body(item):
    """The question's own `check(ns)`, stored beside the item so the sandbox execs it in the answer's namespace."""
    if item.get("check") != "python":
        return "def check(ns):\n    return True\n"
    return str(item.get("test") or "") + "\n"


REASON_CUT = "cut"


def grade_one(item, answer_text, finish=""):
    """(ok, reason) for one answer, whichever kind of check the question asked for.

    A primes answer that ran out of tokens (`finish_reason == "length`) while listing the primes in the right
    order from the very first one is not a broken answer -- it is the same shape the runner's own sanity gate
    treats as a normal cut-off (`logs/tmp/gatec_step1/run_gatec_step1.sh:1371`), and it comes back with the
    reason `cut` so a non-degradation gate can compare cuts with cuts instead of calling it a regression."""
    if not isinstance(answer_text, str) or not answer_text.strip():
        return False, "the answer is empty"
    kind = item.get("check")
    if kind == "python":
        return run_python_sandbox(answer_text, item)
    health = kc.text_health(answer_text)
    if health["replacement"] or health["control"]:
        return False, ("the answer holds %d replacement and %d control character(s)"
                       % (health["replacement"], health["control"]))
    if kind == "primes":
        want = int(item.get("primes") or 0)
        got = kc.number_list(answer_text)
        full = kc.first_primes(want)
        if got == full:
            return True, ""
        if str(finish) == "length" and got and got == full[:len(got)]:
            return False, REASON_CUT
        return False, ("the answer enumerates %r, not the first %d primes in order" % (got[:want + 2], want))
    if kind == "plain":
        return True, ""
    return False, "this question checks %r, which the harness does not know" % kind


# ------------------------------------------------------------------ asking somebody
def messages_for(item, system=""):
    msgs = []
    if system:
        msgs.append({"role": "system", "content": system})
    msgs.append({"role": "user", "content": str(item["prompt"])})
    return msgs


def prompt_sha(item, system="", reasoning_effort=""):
    """The cache key's hash.  A reasoning effort is part of the question: an answer taken with thinking on is not
    the same measurement as one taken with thinking off, so it must not be reused from the cache."""
    payload = {"messages": messages_for(item, system), "reasoning_effort": str(reasoning_effort or "")}
    return hashlib.sha256(json.dumps(payload, sort_keys=True, ensure_ascii=False)
                          .encode("utf-8")).hexdigest()


def ask(base_url, item, model="", system="", temperature=0.0, max_tokens=DEFAULT_MAX_TOKENS, timeout_s=600.0,
        reasoning_effort=""):
    """(record, reason) for one question against one OpenAI-compatible endpoint.

    `content` is the answer; when only `reasoning_content` came back the answer is empty and that is recorded as
    it is, because an answer that spent its whole budget thinking has not answered (`server.py` hands the same
    shape to the browser, and `tools/l7_synth.py:438-439` falls back there for prose).

    `reasoning_effort` is the client's own switch for that thinking (`terminal/serve/frontend.py:773-778` reads
    `reasoning_effort` / `reasoning.effort` and `effort_kwargs` turns "none" into the template's off kwargs), and
    the pilot asks both sides of a comparison with the same value.  What came back is recorded next to it --
    `reasoning_tokens` / `completion_tokens` / `elapsed_s` -- so a run shows whether thinking actually stopped
    instead of leaving the reader to guess it from a truncated answer (run/20261228-104405: 13 of 14 coding answers
    spent all 256 tokens thinking and never reached `content`)."""
    body = {"messages": messages_for(item, system), "temperature": float(temperature),
            "max_tokens": int(max_tokens)}
    if model:
        body["model"] = model
    if reasoning_effort:
        body["reasoning_effort"] = str(reasoning_effort)
    url = str(base_url).rstrip("/") + "/v1/chat/completions"
    req = urllib.request.Request(url, data=json.dumps(body).encode("utf-8"),
                                 headers={"Content-Type": "application/json"})
    started = time.time()
    try:
        with urllib.request.urlopen(req, timeout=float(timeout_s)) as done:
            doc = json.loads(done.read().decode("utf-8"))
    except Exception as exc:                                        # noqa: BLE001 - refused is an answer
        return None, "%s: %s" % (url, exc)
    elapsed = round(time.time() - started, 1)
    choices = doc.get("choices") or []
    if not choices:
        return None, "%s answered with no choice: %s" % (url, json.dumps(doc)[:200])
    message = choices[0].get("message") or {}
    content = message.get("content")
    reasoning = message.get("reasoning_content")
    if content is None and not reasoning:
        return None, "%s answered a message with neither content nor reasoning_content" % url
    usage = doc.get("usage") if isinstance(doc.get("usage"), dict) else {}
    detail = usage.get("completion_tokens_details")
    detail = detail if isinstance(detail, dict) else {}
    return {"content": content if isinstance(content, str) else "",
            "reasoning_content": reasoning if isinstance(reasoning, str) else "",
            "finish_reason": str(choices[0].get("finish_reason") or ""),
            "reasoning_effort": str(reasoning_effort or ""),
            "prompt_tokens": int(usage.get("prompt_tokens") or 0),
            "completion_tokens": int(usage.get("completion_tokens") or 0),
            "reasoning_tokens": int(detail.get("reasoning_tokens") or 0),
            "elapsed_s": elapsed}, ""


def load_cache(path):
    """The answers already taken, keyed by (item id, role, prompt sha).  A broken line refuses the cache."""
    cache = {}
    if not path or not os.path.isfile(path):
        return cache, ""
    for ln, raw in enumerate(_lines(path), 1):
        if not raw.strip():
            continue
        try:
            doc = json.loads(raw)
        except ValueError as exc:
            return cache, "%s:%d is not JSON (%s)" % (path, ln, exc)
        if not isinstance(doc, dict):
            return cache, "%s:%d is not a record" % (path, ln)
        for key in ("id", "role", "prompt_sha"):
            if key not in doc:
                return cache, "%s:%d names no %s" % (path, ln, key)
        if doc["role"] not in ROLES:
            return cache, "%s:%d records a role the harness does not have: %s" % (path, ln, doc["role"])
        cache[(str(doc["id"]), str(doc["role"]), str(doc["prompt_sha"]))] = doc
    return cache, ""


def write_cache(path, cache):
    """The cache as JSONL, sorted by key so two runs write byte-identical files."""
    tmp = "%s.tmp.%d" % (path, os.getpid())
    with open(tmp, "w", encoding="utf-8") as fh:
        for key in sorted(cache):
            fh.write(json.dumps(cache[key], ensure_ascii=False, sort_keys=True) + "\n")
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)
    return path


def collect(items, role="mother", base_url="", cache_path="", system="", model="", dry_run=False,
           max_tokens=DEFAULT_MAX_TOKENS, temperature=0.0, reasoning_effort=""):
    """(records, reason).  A cached answer is reused; an uncached one needs an endpoint, and `--dry-run` refuses to ask.

    A question that carries its own `max_tokens` is asked with that number, because the shipped sets price a greeting
    and a 30-prime list differently; `max_tokens` here is the fallback for the questions that name none."""
    cache, why = load_cache(cache_path)
    if why:
        return None, why
    records, asked = [], 0
    asked_tokens = thought_tokens = seconds = 0.0
    for item in items:
        sha = prompt_sha(item, system, reasoning_effort)
        key = (str(item["id"]), role, sha)
        if key in cache:
            records.append(cache[key])
            continue
        if dry_run:
            records.append({"id": item["id"], "role": role, "prompt_sha": sha, "content": "",
                            "reasoning_content": "", "finish_reason": "", "cached": False, "would_ask": True})
            continue
        if not base_url:
            return None, ("%s has no cached answer for %s and no --base-url to ask" % (role, item["id"]))
        got, why = ask(base_url, item, model=model, system=system, temperature=temperature,
                       max_tokens=int(item.get("max_tokens") or max_tokens), reasoning_effort=reasoning_effort)
        if got is None:
            return None, why
        asked += 1
        asked_tokens += int(got.get("completion_tokens") or 0)
        thought_tokens += int(got.get("reasoning_tokens") or 0)
        seconds += float(got.get("elapsed_s") or 0.0)
        record = {"id": str(item["id"]), "role": role, "prompt_sha": sha, "model": model or "",
                  "check": str(item.get("check") or ""), **got}
        cache[key] = record
        records.append(record)
    if cache_path and asked and not dry_run:
        write_cache(cache_path, cache)
    for one in records:
        one.setdefault("cached", True)
    return {"stage": STAGE, "role": role, "asked": asked, "reused": len(records) - asked,
            "reasoning_effort": str(reasoning_effort or ""), "asked_tokens": int(asked_tokens),
            "reasoning_tokens": int(thought_tokens), "elapsed_s": round(seconds, 1),
            "responses": records}, ""


def grade(items, responses):
    """Score one set of answers.  pass@1 is right-first-trial over the questions that were answered at all."""
    by_key = {}
    for rec in responses or []:
        if isinstance(rec, dict) and rec.get("id"):
            by_key.setdefault(str(rec["id"]), []).append(rec)
    rows, passed, empty, cut_rows = [], 0, 0, 0
    for item in items:
        recs = by_key.get(str(item["id"])) or []
        if not recs:
            rows.append({"id": item["id"], "ok": False, "why": "no answer was recorded for this question",
                         "answered": False, "cut": False, "broken": True})
            empty += 1
            continue
        rec = recs[-1]
        content = rec.get("content")
        reasoning = rec.get("reasoning_content") or ""
        text = content if isinstance(content, str) and content.strip() else ""
        finish = str(rec.get("finish_reason") or "")
        if text:
            ok, why = grade_one(item, text, finish)
        elif str(reasoning).strip():
            # An answer that never reached `content` is not prose to be exec'd: run/20261228-104405 read the
            # thinking block as the answer and scored 13 SyntaxErrors from ordinary English sentences.
            ok = False
            why = ("the answer stayed in reasoning_content (%d characters, finish=%s) and never reached content: "
                   "an answer that spends its whole budget thinking has not answered" % (len(reasoning),
                                                                                          finish or "?"))
        else:
            ok, why = False, "the answer is empty"
        cut = (why == REASON_CUT)
        if ok:
            passed += 1
        if cut:
            cut_rows += 1
        rows.append({"id": item["id"], "ok": ok, "why": why, "answered": True, "cut": cut,
                     "broken": (not ok) and not cut, "chars": len(text), "finish": finish,
                     "thinking_only": (not text) and bool(str(reasoning).strip()),
                     "reasoning_chars": len(reasoning),
                     "reasoning_tokens": int(rec.get("reasoning_tokens") or 0),
                     "completion_tokens": int(rec.get("completion_tokens") or 0),
                     "elapsed_s": rec.get("elapsed_s"),
                     "health": kc.text_health(text)})
    return {"stage": STAGE, "questions": len(items), "answered": len(items) - empty,
            "passed": passed, "cut": cut_rows, "broken": sum(1 for r in rows if r.get("broken")),
            "thinking_only": sum(1 for r in rows if r.get("thinking_only")),
            "pass_at_1": round(passed / float(len(items)), 6) if items else 0.0,
            "rows": rows}


def _read_jsonl(path):
    out = []
    for ln, raw in enumerate(_lines(path), 1):
        if not raw.strip():
            continue
        try:
            out.append(json.loads(raw))
        except ValueError as exc:
            raise SystemExit("%s:%d is not JSON (%s)" % (path, ln, exc))
    return out


def _write_jsonl(path, rows):
    tmp = "%s.tmp.%d" % (path, os.getpid())
    with open(tmp, "w", encoding="utf-8") as fh:
        for one in rows:
            fh.write(json.dumps(one, ensure_ascii=False, sort_keys=True) + "\n")
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)
    return path


def main(argv=None):
    ap = argparse.ArgumentParser(prog="l8_teacher.py", description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("list", "collect", "grade"):
        sp = sub.add_parser(name)
        sp.add_argument("--set", dest="set_name", default="coding")
        if name == "collect":
            sp.add_argument("--role", default="mother", choices=list(ROLES))
            sp.add_argument("--base-url", dest="base_url", default="")
            sp.add_argument("--model", default="")
            sp.add_argument("--system", default="")
            sp.add_argument("--cache", default="")
            sp.add_argument("--out", default="")
            sp.add_argument("--max-tokens", dest="max_tokens", type=int, default=DEFAULT_MAX_TOKENS)
            sp.add_argument("--reasoning-effort", dest="reasoning_effort", default="",
                            help="ask the endpoint with this reasoning effort (`none` turns the thinking block off;"
                                 " terminal/serve/frontend.py:773-778). Both sides of a comparison must use one value.")
            sp.add_argument("--dry-run", dest="dry_run", action="store_true")
        if name == "grade":
            sp.add_argument("--responses", required=True)
            sp.add_argument("--json-out", dest="json_out", default="")
    args = ap.parse_args(argv)

    items = load_items(set_path(args.set_name))
    if args.cmd == "list":
        print(json.dumps({"stage": STAGE, "ok": True, "set": args.set_name, "questions": len(items),
                          "ids": [one["id"] for one in items]}, ensure_ascii=False))
        return 0
    if args.cmd == "collect":
        out, why = collect(items, role=args.role, base_url=args.base_url, cache_path=args.cache,
                           system=args.system, model=args.model, dry_run=args.dry_run,
                           max_tokens=args.max_tokens, reasoning_effort=args.reasoning_effort)
        if out is None:
            print(json.dumps({"stage": STAGE, "ok": False, "why": why}, ensure_ascii=False))
            return 1
        out["ok"] = True
        if args.out and not args.dry_run:
            _write_jsonl(args.out, out["responses"])
            out["written"] = args.out
        print(json.dumps({k: v for k, v in out.items() if k != "responses"}, ensure_ascii=False, sort_keys=True))
        return 0
    rows = _read_jsonl(args.responses)
    report = grade(items, rows)
    report["ok"] = report["pass_at_1"] > 0.0
    if args.json_out:
        kc.dump_json(args.json_out, report)
    print(json.dumps({k: v for k, v in report.items() if k != "rows"}, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
