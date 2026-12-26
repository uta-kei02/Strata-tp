#!/usr/bin/env python3
"""l7_synth.py -- the mother writes the bridge between two portraits (docs/step7_heterogeneous_distillation_and_naturalization_design.md 5, 11.2).

    python3 tools/l7_synth.py version
    python3 tools/l7_synth.py prompt --hint-mother M.json --hint-donor D.json [--meta-out m.json]
    python3 tools/l7_synth.py synthesize --hint-mother M.json --hint-donor D.json \
            --state-dir DIR --base-url http://127.0.0.1:8099 [--model NAME] [--max-repair 3] \
            [--thinking-budget N] [--no-discover] \
            [--adapter-out bridge.py] [--meta-out synth.json] [--prose GUIDE]

The loop is the CLIP-era one (xmoe_rw/src/xmoe_rw/adapter_synth.py:19, :453, :477, :494, :638) wearing
this design's clothes: two JSON portraits and one fixed contract go to a chat endpoint that speaks the
OpenAI shape, one python file comes back, and the harness next door (`l7_scaffold.py`) decides whether
it is a bridge or a hallucination.  A refusal is fed back with the specific violation, up to
`--max-repair` rounds; past that nothing is written anywhere and the run says so.

Three things make this model-independent rather than pair-specific:

  * the request names no model, no architecture and no vendor -- it carries the two hint JSONs
    (`l7_hints.py`, header-only) and the contract rendered out of `l7_scaffold`'s own tables, so the
    sentences the mother reads are the same sentences for any (mother, donor) pair;
  * the answer is graded twice before it is kept -- lint (`scaffold.lint_source`) then a dry run in a
    separate interpreter on synthetic tensors (`scaffold.run_sandboxed`) -- and only a graded file is
    cached under `(mother fingerprint, donor fingerprint, scaffold version)`;
  * the cache key holds no prose, so rewording the reading guide below re-solves nothing.

Nothing here writes a bank, touches a GGUF or opens a manifest: the bridge is maths, and `l7_distill.py`
is the one that lands bytes.
"""
import argparse
import hashlib
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import l7_hints as hints  # noqa: E402
import l7_scaffold as scaffold  # noqa: E402

#: Bumped when the request's shape changes, so a run can tell two prompts apart. Not in the cache key:
#: a different sentence has to re-solve nothing that a verified bridge already answered.
SYNTH_PROTOCOL_VERSION = 2
#: The CLIP-era ceiling, kept at the same number (xmoe_rw/src/xmoe_rw/adapter_synth.py:77).
DEFAULT_MAX_REPAIR = 3
DEFAULT_TEMPERATURE = 0.0
DEFAULT_MAX_TOKENS = 8192
DEFAULT_ASK_TIMEOUT_S = 300.0
#: Reading the endpoint's own identity is one cheap GET; it must never become the slow part of a synthesis.
DEFAULT_DISCOVER_TIMEOUT_S = 20.0
#: A mother that thinks has to be left room to answer (terminal/serve/server.py: a reply that reaches
#: max_tokens while still thinking comes back with no content at all). The budget is a fraction of
#: max_tokens kept inside these two bounds; a request can hand the decision back with `--thinking-budget 0`.
THINKING_BUDGET_DIVISOR = 4
THINKING_BUDGET_MIN_TOKENS = 128
THINKING_BUDGET_MAX_TOKENS = 1024
#: A repair round reads the complaints, not a stack dump; the tail of a stderr is enough to fix a typo.
MAX_FEEDBACK_CHARS = 6000
#: A bridge that got cut mid-line parses but answers nothing, so one cheap look beats one repair round
#: (xmoe_rw/src/xmoe_rw/adapter_synth.py:530).
TRUNCATION_LOOKFOR = ("def ", "return ", "import ")
#: A cut answer is a property of the ceiling we asked for, not of the bridge. run/20261226-112525 burned 2 of
#: its 3 attempts on a 4,096 token ceiling (finish_reason=length -> "syntax error at line 1") while the same
#: mother finished the same bridge in 4,261 completion token(s) at 8,192. Growth is bounded by the endpoint's
#: own limit and by the ceiling below, so a cut costs one wider ask instead of a repair round.
TRUNCATION_TOKEN_GROWTH = 2
TRUNCATION_TOKEN_CEILING = 32768

#: What each hook owes the harness. The arity itself is `scaffold.REQUIRED_HOOKS`; this is the sentence
#: beside it, and it says nothing about which model either side of the bridge happens to be.
HOOK_NOTES = {
    "pair_layers": "(mother_hint, donor_hint) -> [(mother_layer, donor_layer, why)]  # every layer index "
                   "inside the hint that names it",
    "residual_maps": "(mother_hint, donor_hint, pair) -> per-layer maps  # how a donor coordinate becomes a "
                     "mother coordinate; identity-shaped maps are a fine answer",
    "expert_rows": "(donor_hint, layer, read_handle) -> (gate_rows, up_rows, down_rows)  # read the donor "
                   "through the handle only: read_handle.read(name, dims, type_name), and every name there "
                   "is one the donor index answers (copy it from artifact.name_samples or from a signature "
                   "row's name_examples); a folded skeleton or a number-stripped leaf suffix is refused",
    "fold_expert": "(rows, maps, mother_hint, layer) -> [gate, up, down]: three rectangular tensors, "
                   "each one exactly the mother's own shape for that projection (read it out of the "
                   "mother hint), every value finite",
    "teacher_targets": "(mother_hint, donor_rows, layer) -> ONE rectangular tensor in exactly the "
                       "shape fold_expert answers first (the mother's gate row), finite  # not the "
                       "three projections together: loss weighs one prediction against one target",
    "loss": "(prediction, target, weight, state) -> one finite scalar  # prediction and target arrive "
            "in the same shape, and weight carries one number per flat value",
    "quant_target_for": "(layer_hint, source_type_name) -> a ggml type name the crystallizer also answers",
    "calibrate_router": "(mother_hint, donor_hint, logits_sample) -> one or more strictly positive scalars",
}


def version_block():
    return {"synth_protocol_version": SYNTH_PROTOCOL_VERSION,
            "adapter_api_version": scaffold.ADAPTER_API_VERSION,
            "hint_schema_version": hints.HINT_SCHEMA_VERSION,
            "scaffold_version": list(scaffold.SCAFFOLD_VERSION),
            "scaffold_tag": scaffold.scaffold_version_tag()}


def contract_text():
    """The fixed contract, rendered from the harness's own tables so the two can never drift apart."""
    hooks = "\n".join("  %s%s" % (name, HOOK_NOTES.get(name, ""))
                      for name in sorted(scaffold.REQUIRED_HOOKS))
    arity = ", ".join("%s/%d" % (n, scaffold.REQUIRED_HOOKS[n]) for n in sorted(scaffold.REQUIRED_HOOKS))
    band = scaffold.ROUTER_BAND
    return "\n".join((
        "A bridge is one python module of pure functions. It is graded by a harness, not by a human.",
        "",
        "MUST define exactly these functions (name/argument count is the contract: %s):" % arity,
        hooks,
        "",
        "A returned nest MUST be a box: the harness and the crystallizer flatten answers with numpy, so",
        "siblings of different lengths (for instance the two gate rows beside one down row) are a",
        "contract violation and not a style. Answer one tensor where the note asks for one tensor.",
        "",
        "MUST declare ADAPTER_API_VERSION = %d at module level." % scaffold.ADAPTER_API_VERSION,
        "MAY import only: %s." % ", ".join(scaffold.ALLOWED_MODULES),
        "MUST NOT call any of: %s." % ", ".join(sorted(set(scaffold.FORBIDDEN_CALLS))),
        "MUST NOT touch a file, a socket, a subprocess, an environment variable or a dunder attribute.",
        "MUST NOT do work at import time: a module body is imports, defs, constants and guards only.",
        "",
        "A row name passed to read_handle.read MUST be one the donor can spell. When the donor hint",
        "names its rows, fold every number in the name you want to `*` and it has to appear in",
        "`artifact.name_skeletons` (that list is complete unless `name_skeletons_truncated` says",
        "otherwise). A name the donor cannot spell raises in the dry run, before any row is written.",
        "A name you ask for is a literal: substitute the number, never hand back a folded `*` name.",
        "The names a donor can actually open are spelled out for you: `artifact.name_samples`, and beside",
        "every shape in a signature row, `name_examples` -- whole names taken verbatim from the index, so",
        "copy one. A `leaf_suffixes` entry says which shape a family carries with its numbers REMOVED, and",
        "such a name cannot be read; a bridge that catches the handle's refusal and answers empty rows is",
        "refused here too, because the crystallizer would else fail on the platter with nothing written.",
        "quant_target_for MUST answer one of the type names the crystallizer itself answers: %s."
        % ", ".join(scaffold.QUANT_ANSWERS),
        "calibrate_router coefficients are expected inside the band (%.3g, %.3g); a coefficient outside it "
        "means the coordinate system is wrong, not the layer." % (band[0], band[1]),
        "",
        "",
        "A bridge over a BUNDLE of several components MAY define one extra function, and only this one:",
        '  stage_graph(mother_hint, bundle_hint) -> {"nodes": [{"id", "fingerprint", "deps",',
        '      "max_tier": "L2", "execution_class": co_run | after_decode | stream_only, "why"}]}',
        "  # the order the components of this bundle run in; deps name other node ids. The bundle reader",
        "  # checks every id and fingerprint against the components it measured, and refuses a ceiling",
        "  # above L2, so an invented component or tier costs a refusal rather than a wrong run.",
        "",
        "Answer with exactly one fenced python code block and nothing outside it.",
    ))


def prose_default():
    """The reading guide. Deliberately outside the cache key: re-teaching this must not re-solve a pair."""
    return "\n".join((
        "How to read the two portraits.",
        "",
        "- Both are JSON. `dims` carries d_model, the expert d_ff, the block count and the expert count; "
        "`experts.signature_table` carries, per layer signature, the tensor names, shapes and ggml types of "
        "gate, up and down. Read the numbers from there: do not assume a layout, an axis order or a name.",
        "- `vocab` says whether the two files share a tokenizer. A shared tokenizer is an opportunity to "
        "match rows by token; an unshared one means you match them by what the rows do, never by a name.",
        "- When the donor hint is a bundle (`hint_kind` says so), `nodes` lists the components it carries:",
        "  each with its own `fingerprint`, `cluster`, byte size, bank count and how many of its tensors are",
        "  wider than one bank. Read the order from that census in `stage_graph`, and keep every answer",
        "  honest about the numbers you were given: nothing there names a modality or an architecture.",
        "- A donor that is not a shard-set carries an `artifact` block instead of a tokenizer: `framing`",
        "  names the container it was read from, `name_skeletons` lists every way one of its rows can be",
        "  spelled (numbers folded to `*`), `name_samples` gives whole real names to read as they stand, and",
        "  `dims` / `experts.signature_table` carry the shapes the same way a GGUF portrait does -- every",
        "  shape row there also carries `name_examples`, two real rows of that exact shape. A node may be one",
        "  file of many components or several files read as one bundle; nothing in the bridge changes, and",
        "  one tensor can be wider than a bank.",
        "- `unknown_axes` lists what the header reader could not place. Treat every entry there as a question "
        "the bridge must answer defensively, not as a shape to guess at.",
        "- The donor may have more or fewer blocks, a wider or narrower expert, a different attention shape and "
        "a different quantization type than the mother. The mother's shapes are the only shapes the answer has "
        "to satisfy.",
        "- A bridge that pads, slices or projects to reach the mother's shapes is correct. A bridge that "
        "raises because one number is not the number it expected is a bug in the bridge.",
        "- Write the boring version that works for any pair before you write the clever version. The harness "
        "grades finite numbers, exact mother shapes and a loss that goes down.",
    ))


def _hint_blob(hint):
    return json.dumps(hint, sort_keys=True, separators=(",", ":"), default=hints.hint_value)


def build_messages(hint_mother, hint_donor, prose=None, errors=None, round_index=0):
    """The four-layer request design 5.1 fixes: role, contract, the pair, and (repair only) the complaints."""
    guide = prose if prose else prose_default()
    messages = [
        {"role": "system", "content": "You write small python bridges between two model portraits. You are "
                                      "graded by a machine that runs your file on synthetic tensors. You "
                                      "invent nothing you were not given, and you never name a model."},
        {"role": "user", "content": "The contract:\n\n%s\n\nA bridge that already answers it, so you can see "
                                    "the shape of a passing file (adapt it, do not copy it blindly):\n\n"
                                    "```python\n%s```\n\n%s" % (contract_text(), scaffold.DEMO_ADAPTER, guide)},
        {"role": "user", "content": "The mother portrait:\n\n%s\n\nThe donor portrait:\n\n%s\n\nWrite the "
                                    "bridge for exactly this pair, in one fenced python block."
                         % (_hint_blob(hint_mother), _hint_blob(hint_donor))},
    ]
    if errors:
        body = ["The previous attempt (round %d) was refused. Fix exactly this:" % int(round_index)]
        for line in errors[:12]:
            body.append("- %s" % str(line)[:400])
        body.append("")
        body.append("Answer with one fenced python block again, and do not repeat the refusal.")
        messages.append({"role": "user", "content": "\n".join(body)[:MAX_FEEDBACK_CHARS]})
    return messages


def looks_truncated(code):
    """A cut answer is a refusal we can name, not a syntax error to be discovered by the lint."""
    if not code.strip():
        return True
    tail = code.rstrip()
    if tail.endswith(":") or tail.endswith(",") or tail.endswith("\\"):
        return True
    if "\n" not in code and not any(t in code for t in TRUNCATION_LOOKFOR):
        return True
    try:
        compile(code, "bridge.py", "exec")
    except SyntaxError:
        return True
    return False


FENCE_OPEN = re.compile(r"```(?:python|py)?[ \t]*\r?\n", re.IGNORECASE)


def extract_source(text):
    """One fenced python block, or the whole answer when the answer is already python (adapter_synth.py:494).

    A fence that never closed is a cut answer, not prose: taking its tail is what lets the caller say the
    module stopped mid-line. Swallowing the prose instead hands the lint a sentence, and the lint reports a
    syntax error at line 1 (run/20261226-112525/s7b/synth_on.json attempts 1 and 3).
    """
    if not text:
        return "", "the endpoint answered with nothing"
    blocks = re.findall(r"```(?:python|py)?[ \t]*\r?\n(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    picked, why = None, ""
    for block in blocks:
        if "def " in block:
            picked = block
            break
    if picked is None and blocks:
        picked = blocks[0]
    if picked is None:
        opened = FENCE_OPEN.search(text)
        if opened is not None:
            tail = text[opened.end():]
            picked = tail if "def " in tail else text
            why = ("the fenced python block was never closed: the answer stopped mid-module at %d byte(s)"
                   % len(text.encode("utf-8")))
        elif "def " in text and "ADAPTER_API_VERSION" in text:
            picked = text
        else:
            return "", "the answer holds no python code block"
    if not why and "ADAPTER_API_VERSION" not in picked:
        return picked, "the answer forgot to sign itself with ADAPTER_API_VERSION"
    return picked, why


def chat_url(base_url):
    base = str(base_url or "").rstrip("/")
    if not base:
        return ""
    if base.endswith("/chat/completions"):
        return base
    if base.endswith("/v1"):
        return base + "/chat/completions"
    return base + "/v1/chat/completions"


def status_url(base_url):
    """The older shape of the same question: GET /v1/status, which names the loaded model."""
    models = models_url(base_url)
    return models[: -len("/models")] + "/status" if models else ""


def models_url(base_url):
    """Where the endpoint keeps its own identity: GET /v1/models."""
    base = str(base_url or "").rstrip("/")
    if not base:
        return ""
    for cut in ("/chat/completions", "/completions"):
        if base.endswith(cut):
            base = base[: -len(cut)]
            break
    if base.endswith("/v1"):
        return base + "/models"
    return base + "/v1/models"


def _http_json(url, timeout=DEFAULT_DISCOVER_TIMEOUT_S, api_key=""):
    """One GET that answers json, or None. A discovery request never raises and never decides an answer."""
    if not url:
        return None
    req = urllib.request.Request(url, method="GET")
    req.add_header("Accept", "application/json")
    key = api_key or os.environ.get("FNX_L7_API_KEY") or os.environ.get("STRATA_API_KEY") or ""
    if key:
        req.add_header("Authorization", "Bearer " + key)
    try:
        with urllib.request.urlopen(req, timeout=float(timeout)) as done:
            if int(getattr(done, "status", 200) or 200) != 200:
                return None
            body = done.read().decode("utf-8", "replace")
    except (urllib.error.HTTPError, urllib.error.URLError, OSError, ValueError):
        return None
    try:
        doc = json.loads(body)
    except ValueError:
        return None
    return doc if isinstance(doc, dict) else None


def discover_model(base_url, timeout=DEFAULT_DISCOVER_TIMEOUT_S, api_key=""):
    """Ask the endpoint which model it answers to, and how much room one answer gets there.

    Nothing in this file names a model: a deployment answers to whatever id it was started with, and a
    strata server turns away an id it is not running (`check_model` -> `model_not_found`, param `model`),
    so the routing key has to come back from the server. A hint's display name is a label for a human;
    sending it as the `model` field is what made three asks cost nothing and answer nothing."""
    found = {"ok": False, "model": "", "ids": [], "output_limit": 0, "source": "", "error": ""}
    if not str(base_url or ""):
        found["error"] = "no base url was given"
        return found
    doc = _http_json(models_url(base_url), timeout, api_key)
    rows = doc.get("data") if isinstance(doc, dict) else None
    if isinstance(rows, list):
        for row in rows:
            if isinstance(row, dict) and isinstance(row.get("id"), str) and row["id"].strip():
                found["ids"].append(row["id"].strip())
        chosen = None
        for row in rows:
            status = row.get("status") if isinstance(row, dict) else None
            value = status.get("value") if isinstance(status, dict) else status
            if str(value or "").lower() == "loaded":
                chosen = row
                break
        for row in rows:
            if chosen is None and isinstance(row, dict) and isinstance(row.get("id"), str):
                chosen = row
                break
        if isinstance(chosen, dict):
            limit = chosen.get("limit")
            for key in ("output", "max_tokens"):
                if isinstance(limit, dict) and isinstance(limit.get(key), int) and int(limit[key]) > 0:
                    found["output_limit"] = int(limit[key])
                    break
            if isinstance(chosen.get("id"), str) and chosen["id"].strip():
                found["model"] = chosen["id"].strip()
                found["source"] = "models"
    if not found["model"]:
        older = _http_json(status_url(base_url), timeout, api_key)
        if isinstance(older, dict) and isinstance(older.get("model"), str) and older["model"].strip():
            found["model"] = older["model"].strip()
            found["ids"] = found["ids"] or [found["model"]]
            found["source"] = "status"
    found["ok"] = bool(found["model"])
    if not found["ok"]:
        found["error"] = "%s named no loaded model" % models_url(base_url)
    return found


def thinking_budget_for(max_tokens, thinking_budget=-1):
    """The tokens a thinking mother may spend before it has to answer, or 0 to leave the choice to it."""
    asked = int(thinking_budget)
    if asked >= 0:
        return asked
    room = int(max_tokens) // max(1, THINKING_BUDGET_DIVISOR)
    return max(THINKING_BUDGET_MIN_TOKENS, min(THINKING_BUDGET_MAX_TOKENS, room))


def grow_after_cut(max_tokens, output_limit=0):
    """The next ceiling after an answer the endpoint cut: doubled, inside the room the endpoint has."""
    grown = min(int(max_tokens) * max(1, TRUNCATION_TOKEN_GROWTH), TRUNCATION_TOKEN_CEILING)
    if output_limit:
        grown = min(grown, int(output_limit))
    if grown <= int(max_tokens):
        return int(max_tokens), False
    return int(grown), True


def ask(base_url, model, messages, timeout=DEFAULT_ASK_TIMEOUT_S, api_key="", max_tokens=DEFAULT_MAX_TOKENS,
        temperature=DEFAULT_TEMPERATURE, reasoning_budget=None):
    """One /v1/chat/completions call, stdlib only, and every failure answered as a refusal instead of a stack."""
    url = chat_url(base_url)
    if not url:
        return {"ok": False, "text": "", "usage": {}, "error": "no base url was given"}
    payload = {"model": model or "default", "messages": messages, "temperature": float(temperature),
               "max_tokens": int(max_tokens), "stream": False}
    if isinstance(reasoning_budget, int) and not isinstance(reasoning_budget, bool):
        payload["reasoning_budget_tokens"] = int(reasoning_budget)
    raw = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=raw, method="POST")
    req.add_header("Content-Type", "application/json")
    key = api_key or os.environ.get("FNX_L7_API_KEY") or os.environ.get("STRATA_API_KEY") or ""
    if key:
        req.add_header("Authorization", "Bearer " + key)
    started = time.time()
    try:
        with urllib.request.urlopen(req, timeout=float(timeout)) as done:
            code = int(getattr(done, "status", 200) or 200)
            body = done.read().decode("utf-8", "replace")
    except urllib.error.HTTPError as exc:
        tail = b""
        try:
            tail = exc.read()[:400]
        except Exception:
            pass
        return {"ok": False, "text": "", "usage": {}, "elapsed_sec": round(time.time() - started, 3),
                "error": "HTTP %s from %s: %s" % (exc.code, url, tail.decode("utf-8", "replace").strip())}
    except (urllib.error.URLError, OSError) as exc:
        return {"ok": False, "text": "", "usage": {}, "elapsed_sec": round(time.time() - started, 3),
                "error": "cannot reach %s: %s" % (url, exc)}
    elapsed = round(time.time() - started, 3)
    if code != 200:
        return {"ok": False, "text": "", "usage": {}, "elapsed_sec": elapsed,
                "error": "HTTP %s from %s" % (code, url)}
    try:
        doc = json.loads(body)
    except ValueError:
        return {"ok": False, "text": "", "usage": {}, "elapsed_sec": elapsed,
                "error": "%s answered something that is not json" % url}
    if isinstance(doc, dict) and doc.get("error"):
        return {"ok": False, "text": "", "usage": {}, "elapsed_sec": elapsed,
                "error": "the endpoint answered with an error: %s" % str(doc["error"])[:400]}
    choices = (doc or {}).get("choices") or []
    if not choices:
        return {"ok": False, "text": "", "usage": {}, "elapsed_sec": elapsed,
                "error": "%s answered with no choices" % url}
    message = choices[0].get("message") or {}
    text = message.get("content") or ""
    if not text and isinstance(message.get("reasoning_content"), str):
        text = message.get("reasoning_content")
    return {"ok": bool(text), "text": text, "usage": (doc or {}).get("usage") or {},
            "finish": choices[0].get("finish_reason") or "", "elapsed_sec": elapsed,
            "error": "" if text else "%s answered with no content" % url}


def grade(source, hint_mother, hint_donor, timeout=scaffold.DEFAULT_VERIFY_TIMEOUT_S,
          max_rss_bytes=scaffold.DEFAULT_MAX_RSS_BYTES, cgroup_dir=None, require_cgroup=False):
    """lint, then the dry run. Returns a flat answer the repair loop and the metadata can both read."""
    lint = scaffold.lint_source(source)
    out = {"ok": False, "stage": "", "errors": [], "checks": [], "lint_errors": [], "verdict_errors": [],
           "peak_rss_bytes": 0, "elapsed_verify_sec": 0.0}
    if not lint["ok"]:
        out["stage"] = "lint"
        out["lint_errors"] = list(lint["errors"])
        out["errors"] = list(lint["errors"])
        return out
    verdict = scaffold.run_sandboxed(source, hint_mother, hint_donor, timeout=timeout,
                                     max_rss_bytes=max_rss_bytes, cgroup_dir=cgroup_dir,
                                     require_cgroup=require_cgroup, lint=lint)
    out["elapsed_verify_sec"] = float(verdict.get("elapsed_sec") or 0.0)
    out["checks"] = [{"name": c.get("name"), "ok": bool(c.get("ok")), "note": c.get("note", "")}
                     for c in (verdict.get("checks") or [])]
    out["peak_rss_bytes"] = int(verdict.get("peak_rss_bytes") or 0)
    if not verdict.get("ok"):
        out["stage"] = "sandbox"
        out["verdict_errors"] = list(verdict.get("errors") or [])
        tail = [str(l) for l in (verdict.get("stderr_tail") or [])]
        if tail:
            out["verdict_errors"] = out["verdict_errors"] + ["stderr: " + l for l in tail[-3:]]
        out["errors"] = out["verdict_errors"]
        return out
    out["ok"] = True
    out["stage"] = "passed"
    return out


def synthesize(hint_mother, hint_donor, state_dir, base_url="", model="", max_repair=DEFAULT_MAX_REPAIR,
               prose=None, api_key="", ask_timeout=DEFAULT_ASK_TIMEOUT_S, max_tokens=DEFAULT_MAX_TOKENS,
               temperature=DEFAULT_TEMPERATURE, timeout=scaffold.DEFAULT_VERIFY_TIMEOUT_S,
               max_rss_bytes=scaffold.DEFAULT_MAX_RSS_BYTES, cgroup_dir=None, require_cgroup=False,
               adapter_out="", meta_out="", mother_fp="", donor_fp="", allow_cached=True, ask_fn=None,
               thinking_budget=-1, discover=True):
    """The loop: cache, then at most 1 + max_repair rounds, then nothing at all.

    `ask_fn` is the seam the tests drive -- a callable(messages) -> the same shape `ask` returns -- so a
    Gate A run can hold a mother that answers badly on purpose without a GPU anywhere."""
    mother_fp = mother_fp or hints.fingerprint_of(hint_mother)
    donor_fp = donor_fp or hints.fingerprint_of(hint_donor)
    meta = {"ok": False, "stage": "", "refused_stage": "", "cache_hit": False, "attempts": 0,
            "max_repair": int(max_repair),
            "protocol": version_block(), "mother_fingerprint": mother_fp, "donor_fingerprint": donor_fp,
            "base_url": base_url, "model": model, "model_requested": model, "model_source": "requested",
            "model_ids": [], "output_limit": 0, "thinking_budget_tokens": 0, "max_tokens": int(max_tokens),
            "attempt_log": [], "ask_calls": 0,
            "prompt_bytes": 0, "reply_bytes_total": 0, "tokens": {"prompt": 0, "completion": 0, "total": 0},
            "elapsed_synth_sec": 0.0, "elapsed_verify_sec": 0.0, "path": None, "source_sha256": None,
            "checks": [], "errors": [], "wrote": []}
    started = time.time()

    if allow_cached and state_dir and mother_fp and donor_fp:
        cached = scaffold.load_entry(state_dir, mother_fp, donor_fp)
        if cached["ok"]:
            meta.update({"ok": True, "stage": "cached", "cache_hit": True, "path": cached["path"],
                         "source_sha256": (cached.get("record") or {}).get("source_sha256")})
            if adapter_out:
                with open(adapter_out, "w", encoding="utf-8") as fh:
                    fh.write(cached["source"])
                meta["wrote"].append(adapter_out)
            meta["elapsed_synth_sec"] = round(time.time() - started, 3)
            if meta_out:
                _write_meta(meta_out, meta)
            return meta

    if not ask_fn:
        url = chat_url(base_url)
        if not url:
            meta["stage"] = "no-endpoint"
            meta["errors"] = ["no bridge is cached and no base url was given: nothing was written"]
            meta["elapsed_synth_sec"] = round(time.time() - started, 3)
            if meta_out:
                _write_meta(meta_out, meta)
            return meta

    # Which id to route to, and how much thinking to allow, are read from the endpoint itself: neither is
    # a property of the pair, and a wrong id costs an ask without ever reaching the mother's inference.
    asked_model = str(model or "").strip()
    out_limit = 0
    meta["max_tokens"] = int(max_tokens)
    if not ask_fn and discover:
        found = discover_model(base_url, timeout=min(float(ask_timeout), DEFAULT_DISCOVER_TIMEOUT_S),
                               api_key=api_key)
        meta["model_ids"] = list(found["ids"])[:8]
        meta["output_limit"] = int(found["output_limit"])
        out_limit = int(found["output_limit"])
        if found["ok"]:
            served = {str(i).strip().lower() for i in found["ids"]}
            if asked_model and asked_model.lower() in served:
                meta["model_source"] = "requested (served)"
            else:
                asked_model, meta["model_source"] = found["model"], "discovered"
            if found["output_limit"] and int(max_tokens) > found["output_limit"]:
                max_tokens = found["output_limit"]
                meta["max_tokens"] = int(max_tokens)
                meta["max_tokens_clamped"] = True
        else:
            meta["model_source"] = "requested (discovery found nothing)"
            meta["discovery_error"] = found["error"]
        meta["model"] = asked_model

    feedback, source, graded = [], "", None
    for round_index in range(0, int(max_repair) + 1):
        # The room a thinking mother needs before she has to answer follows the ceiling we are about to ask
        # for, so it is resolved per attempt: a grown ceiling leaves the thinking budget alone.
        budget = thinking_budget_for(max_tokens, thinking_budget)
        meta["thinking_budget_tokens"] = int(budget)
        messages = build_messages(hint_mother, hint_donor, prose, feedback, round_index)
        meta["prompt_bytes"] = len(json.dumps(messages).encode("utf-8"))
        reply = (ask_fn(messages) if ask_fn else
                 ask(base_url, asked_model, messages, timeout=ask_timeout, api_key=api_key, max_tokens=max_tokens,
                     temperature=temperature, reasoning_budget=int(budget)))
        meta["ask_calls"] += 1
        usage = reply.get("usage") or {}
        for key in ("prompt_tokens", "completion_tokens", "total_tokens"):
            short = key.split("_")[0]
            try:
                meta["tokens"][short] += int(usage.get(key) or 0)
            except (TypeError, ValueError):
                pass
        text = reply.get("text") or ""
        meta["reply_bytes_total"] += len(text.encode("utf-8"))
        entry = {"attempt": round_index + 1, "ask_ok": bool(reply.get("ok")), "ask_error": reply.get("error", ""),
                 "finish": reply.get("finish", ""), "reply_bytes": len(text.encode("utf-8")),
                 "max_tokens": int(max_tokens),
                 "ask_elapsed_sec": reply.get("elapsed_sec", 0.0), "refused": "", "grade_stage": "",
                 "lint_errors": [],
                 "verdict_errors": [], "checks_ok": 0}
        meta["attempt_log"].append(entry)
        if not reply.get("ok"):
            feedback = [reply.get("error") or "the endpoint gave nothing"]
            continue
        source, why = extract_source(text)
        # An endpoint that says it ran out of tokens is telling us the ceiling was ours, not that the bridge
        # is wrong. Say which, and widen the ceiling: run/20261226-112525 spent 2 of its 3 attempts
        # discovering a 4,096 token cut as "syntax error at line 1".
        cut = str(reply.get("finish") or "").strip().lower() == "length"
        if cut:
            why = ("the endpoint ran out of the %d completion token(s) it was given (finish_reason=length) "
                   "before the bridge was complete" % int(max_tokens))
        if why and (cut or looks_truncated(source)):
            if round_index < int(max_repair):
                # The growth is for the ask that has not happened yet: after the last attempt there is
                # nothing left to widen, and a number nobody asked for would land in the meta record.
                max_tokens, grew = grow_after_cut(max_tokens, out_limit)
                if grew:
                    meta["max_tokens"] = int(max_tokens)
                    meta["max_tokens_grown"] = int(meta.get("max_tokens_grown", 0)) + 1
                    why += "; the next attempt asks for %d completion token(s) instead" % int(max_tokens)
            feedback = [why + " -- the module arrived cut off at %d byte(s) of python and nothing was "
                        "trimmed by us, so answer with the whole module inside one fenced block"
                        % len(source.encode("utf-8"))]
            entry["refused"] = feedback[0]
            entry["grade_stage"] = "truncated"
            meta["refused_stage"] = "truncated"
            continue
        if why:
            feedback = [why]
            entry["refused"] = why
            continue
        graded = grade(source, hint_mother, hint_donor, timeout=timeout, max_rss_bytes=max_rss_bytes,
                       cgroup_dir=cgroup_dir, require_cgroup=require_cgroup)
        meta["elapsed_verify_sec"] += graded["elapsed_verify_sec"]
        entry["grade_stage"] = graded["stage"]
        entry["lint_errors"] = graded["lint_errors"]
        entry["verdict_errors"] = graded["verdict_errors"]
        entry["checks_ok"] = sum(1 for c in graded["checks"] if c["ok"])
        if graded["ok"]:
            meta["attempts"] = round_index + 1
            meta["checks"] = graded["checks"]
            meta["peak_rss_bytes"] = graded["peak_rss_bytes"]
            meta["refused_stage"] = ""
            if state_dir and mother_fp and donor_fp:
                committed = scaffold.commit_entry(state_dir, mother_fp, donor_fp, source,
                                                  {"ok": True, "errors": [], "checks": graded["checks"],
                                                   "peak_rss_bytes": graded["peak_rss_bytes"]})
                if not committed["ok"]:
                    meta["stage"] = "cache-refused"
                    meta["errors"] = [committed["reason"]]
                    break
                meta["path"] = committed["path"]
            meta["source_sha256"] = hashlib.sha256(source.encode("utf-8")).hexdigest()
            meta["ok"] = True
            meta["stage"] = "synthesized"
            if adapter_out:
                with open(adapter_out, "w", encoding="utf-8") as fh:
                    fh.write(source)
                meta["wrote"].append(adapter_out)
            break
        # Which half of the harness said no is worth keeping: a lint refusal is a sentence the mother can
        # fix, a dry-run refusal is a number, and the loop record is what a human reads afterwards.
        meta["refused_stage"] = graded["stage"]
        feedback = graded["errors"] or ["the harness refused it without saying why"]

    if not meta["ok"] and not meta["stage"]:
        meta["stage"] = "fail-closed"
    if not meta["ok"]:
        last = meta["attempt_log"][-1] if meta["attempt_log"] else {}
        meta["errors"] = (last.get("lint_errors") or last.get("verdict_errors") or
                          [last.get("refused") or last.get("ask_error") or "no attempt was made"])
        if meta["stage"] == "fail-closed":
            meta["errors"] = list(meta["errors"]) + [
                "gave up after %d attempt(s) and %d repair round(s): nothing was cached and nothing was written"
                % (meta["ask_calls"], int(max_repair))]
    meta["attempts"] = meta["attempts"] or meta["ask_calls"]
    meta["elapsed_synth_sec"] = round(time.time() - started, 3)
    if meta_out:
        _write_meta(meta_out, meta)
    return meta


def _write_meta(path, meta):
    tmp = "%s.tmp.%d" % (path, os.getpid())
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(meta, fh, sort_keys=True, indent=1)
        fh.write("\n")
    os.replace(tmp, path)


def _read_hint(path):
    if not path:
        raise SystemExit("a hint json is required: --hint-mother and --hint-donor")
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def main(argv=None):
    ap = argparse.ArgumentParser(description="ask the mother to write the bridge, and grade what it wrote")
    sub = ap.add_subparsers(dest="cmd")

    def add_pair(p):
        p.add_argument("--hint-mother", required=True, help="the mother portrait from tools/l7_hints.py")
        p.add_argument("--hint-donor", required=True, help="the donor portrait from tools/l7_hints.py")

    v = sub.add_parser("version", help="the protocol and the scaffold this request is built against")

    p = sub.add_parser("prompt", help="print the request this pair would get, without asking anybody")
    add_pair(p)
    p.add_argument("--prose", help="replace the reading guide (never part of a cache key)")
    p.add_argument("--json", action="store_true", help="print the messages as json instead of text")
    p.add_argument("--meta-out", help="write the size accounting here")

    s = sub.add_parser("synthesize", help="ask, lint, dry-run, repair, cache")
    add_pair(s)
    s.add_argument("--state-dir", required=True, help="where the verified bridges live (scaffold cache)")
    s.add_argument("--base-url", default=os.environ.get("FNX_L7_LLM_BASE_URL", ""),
                   help="the endpoint to ask (a stage mother by default; design 12 point 3)")
    s.add_argument("--model", default=os.environ.get("FNX_L7_LLM_MODEL", ""),
                   help="a preferred model field; the endpoint's own id wins when this one is not served")
    s.add_argument("--api-key", default="", help="bearer token; FNX_L7_API_KEY / STRATA_API_KEY also work")
    s.add_argument("--max-repair", type=int, default=int(os.environ.get("FNX_L7_MAX_REPAIR", DEFAULT_MAX_REPAIR)))
    s.add_argument("--prose", help="replace the reading guide (never part of a cache key)")
    s.add_argument("--ask-timeout", type=float, default=DEFAULT_ASK_TIMEOUT_S)
    s.add_argument("--max-tokens", type=int, default=DEFAULT_MAX_TOKENS)
    s.add_argument("--thinking-budget", type=int, default=int(os.environ.get("FNX_L7_THINKING_BUDGET", "-1")),
                   help="tokens the mother may think before answering (-1: a quarter of --max-tokens, "
                        "0: leave it to the server)")
    s.add_argument("--no-discover", action="store_true",
                   help="send --model as given instead of reading the served id from /v1/models")
    s.add_argument("--temperature", type=float, default=DEFAULT_TEMPERATURE)
    s.add_argument("--timeout", type=float, default=scaffold.DEFAULT_VERIFY_TIMEOUT_S)
    s.add_argument("--memory-max-bytes", type=int, default=scaffold.DEFAULT_MAX_RSS_BYTES)
    s.add_argument("--cgroup", help="a delegated cgroup v2 directory to join for memory.max")
    s.add_argument("--require-cgroup", action="store_true", help="refuse the dry run when the frame is missing")
    s.add_argument("--no-cache", action="store_true", help="ask even when this pair is already answered")
    s.add_argument("--adapter-out", help="write the accepted bridge here")
    s.add_argument("--meta-out", help="write the machine-readable loop record here")

    r = sub.add_parser("resolve", help="is this pair already answered? (0 yes, 1 no)")
    r.add_argument("--state-dir", required=True)
    r.add_argument("--mother-fp", required=True)
    r.add_argument("--donor-fp", required=True)

    if not argv:
        argv = sys.argv[1:]
    if not argv:
        argv = ["version"]
    a = ap.parse_args(argv)

    if a.cmd in (None, "version"):
        print(json.dumps(dict(version_block(), required_hooks=dict(sorted(scaffold.REQUIRED_HOOKS.items())),
                              quant_answers=scaffold.QUANT_ANSWERS,
                              max_repair_default=DEFAULT_MAX_REPAIR), sort_keys=True))
        return 0
    if a.cmd == "resolve":
        answer = scaffold.load_entry(a.state_dir, a.mother_fp, a.donor_fp)
        print(json.dumps(dict((k, v) for k, v in answer.items() if k != "source"), sort_keys=True))
        return 0 if answer["ok"] else 1

    mother, donor = _read_hint(a.hint_mother), _read_hint(a.hint_donor)
    prose = None
    if a.prose:
        with open(a.prose, encoding="utf-8") as fh:
            prose = fh.read()

    if a.cmd == "prompt":
        messages = build_messages(mother, donor, prose)
        blob = json.dumps(messages, sort_keys=True, indent=1) if a.json else \
            "\n\n----\n\n".join("[%s]\n%s" % (m["role"], m["content"]) for m in messages)
        sys.stdout.write(blob + "\n")
        if a.meta_out:
            _write_meta(a.meta_out, {"protocol": version_block(), "prompt_bytes": len(blob.encode("utf-8")),
                                     "hint_mother_bytes": len(_hint_blob(mother).encode("utf-8")),
                                     "hint_donor_bytes": len(_hint_blob(donor).encode("utf-8")),
                                     "messages": len(messages)})
        return 0

    meta = synthesize(mother, donor, a.state_dir, base_url=a.base_url, model=a.model, max_repair=a.max_repair,
                      prose=prose, api_key=a.api_key, ask_timeout=a.ask_timeout, max_tokens=a.max_tokens,
                      temperature=a.temperature, timeout=a.timeout, max_rss_bytes=a.memory_max_bytes,
                      cgroup_dir=a.cgroup, require_cgroup=a.require_cgroup, adapter_out=a.adapter_out,
                      meta_out=a.meta_out, allow_cached=not a.no_cache, thinking_budget=a.thinking_budget,
                      discover=not a.no_discover)
    print(json.dumps(dict((k, v) for k, v in meta.items()
                          if k not in ("attempt_log", "checks")), sort_keys=True))
    return 0 if meta["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
