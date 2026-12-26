#!/usr/bin/env python3
"""l7_scaffold.py -- the fixed harness the Step 7 loop hangs a generated bridge on (docs/step7_heterogeneous_distillation_and_naturalization_design.md 4, 5, 11.1).

    python3 tools/l7_scaffold.py version
    python3 tools/l7_scaffold.py --demo > bridge.py            # a valid generic bridge, for a test or a run
    python3 tools/l7_scaffold.py lint  --adapter bridge.py
    python3 tools/l7_scaffold.py check --adapter bridge.py --hint-mother M.json --hint-donor D.json
    python3 tools/l7_scaffold.py cache --state-dir DIR --adapter bridge.py --mother-fp FP --donor-fp FP
    python3 tools/l7_scaffold.py resolve --state-dir DIR --mother-fp FP --donor-fp FP

There are exactly two python assets in this design: this file (the harness, one per
scaffold version, never per pair) and `l7_hints.py` (the header-only portrait).  The
maths that bridges *this* mother to *that* donor is a third thing, and it is written at
run time by the mother itself -- never added here.  So this file's job is to be a hard,
dumb, model-independent gate:

  1. lint before execution    -- imports, calls, attribute escapes, import-time work
  2. run it somewhere else    -- another interpreter, no CUDA, no file writes, a timeout,
                                 a memory ceiling (RLIMIT_AS always, a cgroup `memory.max`
                                 frame when one was delegated to us)
  3. grade it on synthetic data -- tensor bodies are made up here, so a bridge that only
                                   looks right against the real donor still fails loudly
  4. remember it or not       -- the cache key is (mother fingerprint, donor fingerprint,
                                 scaffold version); the prose that taught the mother is not
                                 in the key, and nothing is committed until every check
                                 passed.

Nothing here names a model, an architecture or a vendor.  The shape checks read the
mother hint (d_model, d_ff_expert, block_count) the same way the router does, and the
quantization answer is checked against a mirror of `target_type_for`
(engine/src/split/src/l6_idle.hpp:206) -- two independent spellings of one rule, so a
bridge cannot satisfy a Python check and then be refused by the crystallizer.
"""
import argparse
import ast
import hashlib
import inspect
import json
import os
import re
import shutil
import subprocess
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import l7_hints as hints  # noqa: E402

# ---------------------------------------------------------------- the versions that make a cache key

#: A bridge signs itself with this, and an old bridge simply stops matching.
ADAPTER_API_VERSION = 1
#: The rules a bridge is graded by: the AST lint below *and* the return shapes the dry run pins.
#: Bumped 1 -> 2 because the dry run now refuses a ragged nest and requires teacher_targets to
#: answer one tensor in fold_expert's first mother shape.  run/20261226-124813 let a mother-written
#: bridge answer the three projections at once, pass every check, and die inside the distiller
#: (tools/l7_distill.py:941 -> ValueError: inhomogeneous shape).  A cached bridge is re-graded
#: under the new rule instead of trusted by the verdict it earned under the old one.
#: Rule 3 adds the row-name gate: a bridge that swallows the handle's refusal (bridge_C in
#: run/20261226-192334 asked for `first_stage_model.decoder.up.block.conv1.weight`, a leaf suffix with
#: its numbers removed, caught the KeyError itself and passed the sandbox, then died in the crystallizer
#: before a byte was written). Names the donor cannot spell are now a sandbox refusal, so the mother
#: gets the complaint back as a repair round instead of a platter crash.
LINT_RULES_VERSION = 3
#: Bumped when the quantization mirror below changes its answer.
QUANT_DICTIONARY_VERSION = 1
#: The four numbers the cache directory name is made of.  Prose (the reading guide, the
#: prompt wording) is deliberately absent: teaching the mother a nicer sentence must not
#: re-solve a bridge that was already verified (xmoe_rw/src/xmoe_rw/reading_guide.py:1-24).
SCAFFOLD_VERSION = (int(ADAPTER_API_VERSION), int(hints.HINT_SCHEMA_VERSION),
                    int(LINT_RULES_VERSION), int(QUANT_DICTIONARY_VERSION))
VERDICT_MARK = "L7VERDICT"

# ---------------------------------------------------------------- what a bridge may and may not do

#: A generated bridge is a maths file.  Everything it needs arrives as an argument.
ALLOWED_MODULES = ("__future__", "math", "typing", "torch", "numpy")
ALLOWED_MODULE_PREFIXES = ("l7_scaffold",)
FORBIDDEN_MODULES = (
    "os", "sys", "subprocess", "pathlib", "shutil", "socket", "urllib", "http",
    "ctypes", "builtins", "importlib", "pickle", "tempfile", "threading",
    "multiprocessing", "signal", "platform", "resource", "asyncio", "fcntl",
    "mmap", "site", "glob", "csv", "sqlite3", "webbrowser", "json", "time",
)
#: A call to one of these names is refused at lint time, wherever it appears.
FORBIDDEN_CALLS = frozenset((
    "open", "exec", "eval", "compile", "__import__", "globals", "locals", "vars",
    "breakpoint", "input", "exit", "quit", "memoryview", "getattr", "setattr",
    "delattr", "super", "type", "vars", "dir", "help",
))
#: Attribute access that walks out of a sandbox by way of the interpreter's own bookkeeping.
FORBIDDEN_ATTRIBUTES = frozenset((
    "__class__", "__bases__", "__base__", "__mro__", "__subclasses__", "__globals__",
    "__dict__", "__code__", "__closure__", "__builtins__", "__reduce__", "__reduce_ex__",
    "__getattr__", "__setattr__", "__loader__", "__spec__", "__path__", "__file__",
    "__call__", "__frame__", "__traceback__",
))
#: A module body may consist of these, so importing a bridge does no work at all.
ALLOWED_TOP_LEVEL = (
    ast.Import, ast.ImportFrom, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef,
    ast.Assign, ast.AnnAssign, ast.Expr, ast.If, ast.Try,
)

#: Names a bridge must define, and how many arguments each must take.  The order and the
#: count are the contract; the CLIP-era runner fixed the same shape
#: (xmoe_rw/src/xmoe_rw/adapter_synth.py:226-234).
REQUIRED_HOOKS = {
    "pair_layers": 2,        # (mother_hint, donor_hint)                 -> [(layer, layer, why)]
    "residual_maps": 3,      # (mother_hint, donor_hint, pair)           -> per-layer maps
    "expert_rows": 3,        # (donor_hint, layer, read_handle)          -> gate / up / down rows
    "fold_expert": 4,        # (rows, maps, mother_hint, layer)          -> 3 mother-shape tensors
    "teacher_targets": 3,    # (mother_hint, donor_rows, layer)          -> ONE mother gate-row tensor
    "loss": 4,               # (prediction, target, weight, state)       -> one finite scalar
    "quant_target_for": 2,   # (layer_hint, source_type_name)            -> a ggml type name
    "calibrate_router": 3,   # (mother_hint, donor_hint, logits_sample)  -> one or more scalars
}
#: Hooks the harness will call when a bridge defines them, and ignore when it does not.  ``stage_graph``
#: is answered for a bundle of several components: the reader (tools/l7_bundle.py:validate_graph) grades
#: it against the components the bundle really carries, so a wrong order is a refusal there.
OPTIONAL_HOOKS = ("describe_pair", "prune_layers", "stage_graph")

#: The router band a coefficient may sit in before it means "this coordinate system is
#: wrong" rather than "this layer is a little off" (design 8.2).
ROUTER_BAND = (0.5, 2.0)

DEFAULT_VERIFY_TIMEOUT_S = 90.0
DEFAULT_MAX_RSS_BYTES = 2 * 1024 ** 3       # the frame design 5.4 asks a dry run to declare
#: RLIMIT_AS is never set below this, or the child dies before it can say why; the hard frame
#: a 16 GB class run really wants is a cgroup memory.max, which is design 12 point 2's answer.
AS_FLOOR_BYTES = 1024 * 1024 * 1024
DEFAULT_CPU_SECONDS = 120


def target_type_for(type_name):
    """The python spelling of engine/src/split/src/l6_idle.hpp:206.

    `f32` / `f16` / `bf16` become `Q8_0` (the one re-encode this host build can both do
    and check); every other ggml type is already an answer and passes through unchanged.
    A name outside the ggml table answers None, which is what makes a bridge that invents
    a type name fail before a single byte is written."""
    if not isinstance(type_name, str):
        return None
    up = type_name.strip().upper()
    if up in ("F32", "F16", "BF16"):
        return "Q8_0"
    names = set(v[0] for v in hints.TYPES.values())
    return up if up in names else None


QUANT_ANSWERS = sorted(set(x for x in (target_type_for(n) for n in
                                       (v[0] for v in hints.TYPES.values())) if x))

#: The four GGML types whose ids must survive for the mirror to mean anything.
QUANT_DICTIONARY = dict((v[0], target_type_for(v[0])) for v in hints.TYPES.values())


def scaffold_version_tag():
    return "v%d.%d.%d.%d" % SCAFFOLD_VERSION


def cache_key(mother_fingerprint, donor_fingerprint):
    """The one identity a cached bridge is looked up by.  Prose is not in it (design 5.5)."""
    return {"mother_fingerprint": mother_fingerprint, "donor_fingerprint": donor_fingerprint,
            "scaffold_version": list(SCAFFOLD_VERSION)}


def _short(fp):
    s = str(fp or "")
    m = re.search(r"([0-9a-f]{8,32})$", s)
    return (m.group(1)[:16] if m else hashlib.sha256(s.encode("utf-8")).hexdigest()[:16])


def entry_dirname(mother_fingerprint, donor_fingerprint):
    return "%s-%s-%s" % (_short(mother_fingerprint), _short(donor_fingerprint),
                         scaffold_version_tag())


def entry_dir(state_dir, mother_fingerprint, donor_fingerprint):
    return os.path.join(state_dir, "l7", "adapters",
                        entry_dirname(mother_fingerprint, donor_fingerprint))


# ---------------------------------------------------------------- lint (before any of it runs)

def _import_roots(node):
    if isinstance(node, ast.Import):
        return [(a.name or "").split(".")[0] for a in node.names]
    if isinstance(node, ast.ImportFrom):
        return [("<relative>" if not node.module else node.module.split(".")[0])]
    return []


def lint_source(source, required=None, kind="adapter", filename="adapter.py"):
    """Refuse unsafe or non-conforming python before executing it.

    Same order the CLIP-era gate used (xmoe_rw/src/xmoe_rw/adapter_synth.py:690-762):
    parse, then imports, then calls, then attribute escapes, then what the module body is
    allowed to consist of, then the hook signatures.  Every error names a line."""
    want = dict(required if required is not None else REQUIRED_HOOKS)
    errors, imports, hooks = [], [], {}
    try:
        tree = ast.parse(source, filename=filename)
    except SyntaxError as exc:
        return {"ok": False, "errors": ["syntax error at line %s: %s" % (exc.lineno, exc.msg)],
                "imports": [], "hooks": {}, "api_version": None}

    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            for root in _import_roots(node):
                full = (node.module or "") if isinstance(node, ast.ImportFrom) else root
                if root == "<relative>":
                    errors.append("line %d: relative import is not allowed in a %s file"
                                  % (node.lineno, kind))
                    imports.append("<relative>")
                    continue
                allowed = root in ALLOWED_MODULES or any(
                    full == p or full.startswith(p + ".") for p in ALLOWED_MODULE_PREFIXES)
                if not allowed:
                    detail = " (%s is a forbidden module)" % root if root in FORBIDDEN_MODULES else ""
                    errors.append("line %d: import %r is not allowed%s; only %s%s"
                                  % (node.lineno, full or root, detail, ", ".join(ALLOWED_MODULES),
                                     " and harness helpers" if ALLOWED_MODULE_PREFIXES else ""))
                imports.append(full or root)
            if isinstance(node, ast.ImportFrom) and any(a.name == "*" for a in node.names):
                errors.append("line %d: star import is not allowed" % node.lineno)
        elif isinstance(node, ast.Call):
            name = ""
            if isinstance(node.func, ast.Name):
                name = node.func.id
            elif isinstance(node.func, ast.Attribute):
                name = node.func.attr
            if name in FORBIDDEN_CALLS:
                errors.append("line %d: call to %s() is not allowed in a %s file"
                              % (node.lineno, name, kind))
        elif isinstance(node, ast.Attribute):
            if node.attr in FORBIDDEN_ATTRIBUTES:
                errors.append("line %d: attribute %s escapes the sandbox" % (node.lineno, node.attr))
        elif isinstance(node, ast.Name) and node.id == "__builtins__":
            errors.append("line %d: __builtins__ is not reachable here" % node.lineno)

    for node in tree.body:
        if not isinstance(node, ALLOWED_TOP_LEVEL):
            errors.append("line %d: a module body may not run %s at import time"
                          % (node.lineno, type(node).__name__))

    api = None
    for node in tree.body:
        if isinstance(node, (ast.Assign, ast.AnnAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            for t in targets:
                if isinstance(t, ast.Name) and t.id in ("ADAPTER_API_VERSION", "RECIPE_API_VERSION") \
                        and isinstance(node.value, ast.Constant) and isinstance(node.value.value, int):
                    api = int(node.value.value)
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name in want:
            args = node.args
            count = len(args.args) + len(args.posonlyargs) + len(args.kwonlyargs)
            if args.vararg:
                count += 1
            if args.kwarg:
                count += 1
            hooks[node.name] = count
            if count != want[node.name]:
                errors.append("line %d: %s takes %d arguments and the contract fixes %d"
                              % (node.lineno, node.name, count, want[node.name]))
    for name in sorted(set(want) - set(hooks)):
        errors.append("%s is not defined: the bridge must define every hook, even the boring ones"
                      % name)
    if api is None:
        errors.append("no ADAPTER_API_VERSION constant: a bridge signs itself (expected %d)"
                      % ADAPTER_API_VERSION)
    elif api != ADAPTER_API_VERSION:
        errors.append("ADAPTER_API_VERSION is %d and this harness speaks %d" % (api, ADAPTER_API_VERSION))

    return {"ok": not errors, "errors": errors, "imports": sorted(set(imports)),
            "hooks": hooks, "api_version": api}


def rectangular(x):
    """(ok, why): a nest a bridge answers has to be a box, not a staircase.

    The harness walks the first branch to name a shape, and the distiller flattens with numpy
    (tools/l7_distill.py:866), which refuses a nest whose siblings disagree with
    "inhomogeneous shape".  A bridge that hands back the three projections together -- two of
    (d_model, d_ff) and one of (d_ff, d_model) -- therefore looks fine to a walk and dies at the
    bank.  Grade it here, where a repair round can still fix it, instead of at the crystallizer.
    """
    ragged = []

    def walk(node, depth):
        if not isinstance(node, (list, tuple)):
            return
        sizes, mixed = {}, False
        for child in node:
            if isinstance(child, (list, tuple)):
                sizes[len(child)] = sizes.get(len(child), 0) + 1
            else:
                mixed = True
        if len(sizes) > 1:
            ragged.append("depth %d mixes children of lengths %s" % (depth, sorted(sizes)))
        elif sizes and mixed:
            ragged.append("depth %d holds a list beside a bare value" % depth)
        for child in node:
            walk(child, depth + 1)

    walk(x, 1)
    return (not ragged), ("; ".join(ragged[:3]) if ragged else "rectangular")


# --------------------------------------------------------------------------

DRIVER = r'''
import importlib.util
import inspect
import json
import math
import os
import sys


def fail(errors, checks, extra=None):
    out = {"ok": False, "errors": errors, "checks": checks}
    if extra:
        out.update(extra)
    sys.stdout.write("L7VERDICT " + json.dumps(out, sort_keys=True) + "\n")
    return 1


def shape_of(x):
    sh = getattr(x, "shape", None)
    if sh is not None:
        return tuple(int(v) for v in sh)
    out = []
    node = x
    while isinstance(node, (list, tuple)):
        out.append(len(node))
        if not node:
            break
        node = node[0]
    return tuple(out)


def flat_of(x):
    to_list = getattr(x, "tolist", None)
    if callable(to_list):
        x = to_list()

    def walk(node):
        if isinstance(node, (list, tuple)):
            for v in node:
                for w in walk(v):
                    yield w
            return
        yield node

    return list(walk(x))


__RECTANGULAR__


def finite(x):
    vals = [v for v in flat_of(x) if isinstance(v, (int, float)) or hasattr(v, "item")]
    nums = []
    for v in vals:
        try:
            nums.append(float(v.item()) if hasattr(v, "item") else float(v))
        except (TypeError, ValueError):
            return False, nums
    if not nums:
        return False, nums
    return all(math.isfinite(n) for n in nums), nums


def scalar(x):
    vals, _ = finite(x)
    nums = flat_of(x)
    if len(nums) != 1:
        return None
    try:
        v = nums[0]
        return float(v.item()) if hasattr(v, "item") else float(v)
    except (TypeError, ValueError):
        return None


def asked_names(rows):
    """The row names a bridge handed back, in the order it handed them (a bridge is free to name rows).

    Only strings count: a row of tensors without a name is read by the handle's own calls, and those are
    checked where the handle saw them (`unknown_names`)."""
    out = []
    for entry in (rows if isinstance(rows, (list, tuple)) else []):
        if isinstance(entry, str):
            out.append(entry)
        elif isinstance(entry, dict):
            for key in ("name", "n", "tensor", "row_name"):
                val = entry.get(key)
                if isinstance(val, str) and val:
                    out.append(val)
    return out


class SynthHandle(object):
    # The bridge reads donor rows through this; it never opens a file, and nothing here
    # touches a platter. Sizes come from the donor hint, bytes from a formula.
    #
    # A hint that names its rows names them back. An artifact node hint carries the whole folded name
    # space (`artifact.name_skeletons`, measured from the header index: blocks.7.attn.q.weight folds to
    # blocks.*.attn.q.weight), and a handle that answered every name let a bridge invent one, pass the
    # sandbox and then raise on the donor it was finally pointed at. A GGUF portrait names no rows, so
    # those bridges are graded exactly as they always were -- and stay cached under the same key.
    def __init__(self, spec, layer, donor_hint=None):
        self.spec = spec
        self.layer = layer
        self.reads = 0
        art = ((donor_hint or {}).get("artifact") or {})
        self.samples = sorted(set(str(x) for x in (art.get("name_samples") or [])))
        self.skeletons = set(str(x) for x in (art.get("name_skeletons") or []))
        self.suffixes = set(str(x) for x in (art.get("leaf_suffixes") or []))
        self.truncated = bool(art.get("name_skeletons_truncated"))
        self.unknown_names = []

    @staticmethod
    def _skeleton(name):
        out = []
        for part in str(name).split("."):
            folded = "*" if part.isdigit() else part
            if folded == "*" and out and out[-1] == "*":
                continue
            out.append(folded)
        return ".".join(out)

    def names_the_donor_carries(self, name):
        if not (self.skeletons or self.suffixes or self.samples):
            return True
        if "*" in str(name):
            # The index folds numbers to `*`; the reader looks a literal name up. A bridge that hands
            # back the folded form wrote a reference instead of a row, and would fail on the platter.
            return False
        want = self._skeleton(name)
        if want in self.skeletons:
            return True           # a row this donor can spell, whatever number it carries
        if not self.truncated and self.skeletons:
            return False          # the index is complete: a name outside it cannot exist
        # Past the cap the index is a sketch, so refuse only what is clearly another family.  A leaf
        # suffix carries no numbers at all (tools/l7_hints.py:leaf_suffix_of), so the folded name has to
        # be number-free too before the two can be compared.
        bare = ".".join(p for p in want.split(".") if p != "*")
        if self.suffixes and any(bare == suffix or bare.endswith("." + suffix)
                                 for suffix in self.suffixes):
            return True
        if self.samples:
            leaf = ".".join(p for p in want.split(".") if p != "*")
            for known in self.samples:
                if leaf and leaf == ".".join(p for p in self._skeleton(known).split(".") if p != "*"):
                    return True
        return False

    def read(self, name, dims, type_name="F32"):
        self.reads += 1
        if not self.names_the_donor_carries(name):
            self.unknown_names.append(str(name))
            spellbook = sorted(self.skeletons) or self.samples
            how = ("a folded name is the index, not a row: put the block number back"
                   if "*" in str(name) else "numbers fold, the rest has to match")
            raise KeyError("%s is not a row this donor can spell (%s). "
                           "It names rows like: %s" % (name, how, ", ".join(spellbook[:6])))
        n = 1
        for d in dims:
            n *= int(d)
        step = (1.0 / max(n, 1))
        return [(i * step - 0.5) for i in range(n)]


def main(argv):
    adapter_path, spec_path = argv[1], argv[2]
    spec = json.load(open(spec_path, encoding="utf-8"))
    checks, errors = [], []

    def book(name, ok, note=""):
        checks.append({"name": name, "ok": bool(ok), "note": str(note)[:300]})
        if not ok:
            errors.append("%s: %s" % (name, note))
        return bool(ok)

    cgroup = spec.get("cgroup_dir")
    if cgroup:
        try:
            with open(os.path.join(cgroup, "cgroup.procs"), "w") as fh:
                fh.write(str(os.getpid()))
            book("cgroup", True, "joined " + cgroup)
        except Exception as exc:
            book("cgroup", not bool(spec.get("require_cgroup")),
                 "could not join %s (%s)%s" % (cgroup, exc.__class__.__name__,
                                               "" if spec.get("require_cgroup") else "; not required"))

    try:
        mod = importlib.util.module_from_spec(
            importlib.util.spec_from_file_location("l7_adapter", adapter_path))
        importlib.util.spec_from_file_location("l7_adapter", adapter_path).loader.exec_module(mod)
    except Exception as exc:
        return fail(errors + ["importing the adapter raised %s: %s" % (exc.__class__.__name__, exc)],
                    checks)

    want = spec.get("required") or {}

    def arity(fn):
        # counted the way lint counts it: every named parameter, plus one for *args / **kw
        try:
            import inspect
            sig = inspect.signature(fn)
        except (TypeError, ValueError):
            return None
        n = 0
        for prm in sig.parameters.values():
            if prm.kind in (prm.POSITIONAL_ONLY, prm.POSITIONAL_OR_KEYWORD, prm.KEYWORD_ONLY,
                            prm.VAR_POSITIONAL, prm.VAR_KEYWORD):
                n += 1
        return n

    for name in sorted(want):
        fn = getattr(mod, name, None)
        if fn is None:
            book("hook:" + name, False, "not defined")
            continue
        got = arity(fn)
        if got is None:
            got = want[name]
        book("hook:" + name, got == want[name], "takes %s arguments, the contract fixes %d"
             % (got, want[name]))
    if errors:
        return fail(errors, checks)

    m_hint, d_hint = spec["mother_hint"], spec["donor_hint"]
    mdims, ddims = m_hint.get("dims") or {}, d_hint.get("dims") or {}
    d_model, dff_m = mdims.get("d_model"), mdims.get("d_ff_expert")
    blocks_m, blocks_d = mdims.get("block_count"), ddims.get("block_count")

    def sig_row(hint, layer):
        ex = hint.get("experts") or {}
        sid = (ex.get("signature_per_layer") or {}).get(str(layer))
        for entry in (ex.get("signature_table") or []):
            if entry.get("sig") == sid:
                return entry
        return (ex.get("signature_table") or [{}])[0] or {}

    def row_dims(hint, layer, which):
        # the mother's own file order, with the expert axis dropped -- no convention about
        # which way a gate matrix points is hardcoded here, and a 2-D (dense) donor works
        ec = (hint.get("dims") or {}).get("expert_count")
        dims = ((sig_row(hint, layer).get(which) or {}).get("dims")) or []
        dims = [int(d) for d in dims]
        if len(dims) <= 2:
            return tuple(dims)
        for i, v in enumerate(dims):
            if ec and v == int(ec):
                return tuple(d for j, d in enumerate(dims) if j != i)
        return tuple(dims[-2:])

    try:
        pair = mod.pair_layers(m_hint, d_hint)
    except Exception as exc:
        return fail(errors + ["pair_layers raised %s: %s" % (exc.__class__.__name__, exc)], checks)
    ok = isinstance(pair, (list, tuple)) and len(pair) >= 1
    for row in (pair or []):
        if not (isinstance(row, (list, tuple)) and len(row) == 3):
            ok = False
            break
        a, b = row[0], row[1]
        if not (isinstance(a, int) and isinstance(b, int)):
            ok = False
            break
        if blocks_m is not None and not (0 <= a < int(blocks_m)):
            ok = False
            break
        if blocks_d is not None and not (0 <= b < int(blocks_d)):
            ok = False
            break
    if not book("pair_layers", ok, "%d row(s), each (mother layer, donor layer, why)" % len(pair or [])):
        return fail(errors, checks)

    layer = pair[0][0]
    try:
        maps = mod.residual_maps(m_hint, d_hint, pair)
    except Exception as exc:
        return fail(errors + ["residual_maps raised %s: %s" % (exc.__class__.__name__, exc)], checks)
    book("residual_maps", maps is not None, "returned %s" % type(maps).__name__)

    handle = SynthHandle(spec, layer, d_hint)
    try:
        rows = mod.expert_rows(d_hint, layer, handle)
    except Exception as exc:
        return fail(errors + ["expert_rows raised %s: %s" % (exc.__class__.__name__, exc)], checks)
    # A name is a fact about the donor index, not a guess: a bridge that catches the handle's refusal and
    # answers a row of nothing passed the sandbox and crashed the crystallizer (run/20261226-192334).
    asked = list(handle.unknown_names) + asked_names(rows)
    invented = sorted(set(n for n in asked if not handle.names_the_donor_carries(n)))
    row_note = "%d row(s) through %d handle read(s)" % (len(rows or []), handle.reads)
    if invented:
        spell = sorted(handle.skeletons)[:3] or handle.samples[:3]
        row_note = ("%s: %s cannot be read from this donor. Copy a name out of artifact.name_samples or "
                    "out of a signature row's name_examples -- a folded `*` skeleton and a leaf suffix with "
                    "its numbers removed are labels, not rows%s"
                    % (row_note, ", ".join(invented[:2]),
                       (" (this donor spells rows like %s)" % ", ".join(spell)) if spell else ""))
    book("expert_rows", isinstance(rows, (list, tuple)) and len(rows) == 3 and handle.reads >= 1
         and not invented, row_note)

    try:
        folded = mod.fold_expert(rows, maps, m_hint, layer)
    except Exception as exc:
        return fail(errors + ["fold_expert raised %s: %s" % (exc.__class__.__name__, exc)], checks)
    want_shapes = [row_dims(m_hint, layer, w) for w in ("gate", "up", "down")]
    if not all(want_shapes):
        want_shapes = []        # a hint with no expert table cannot name a shape
    shape_ok = isinstance(folded, (list, tuple)) and len(folded) == 3
    fin_ok = True
    boxes = []
    for i, t in enumerate(folded if shape_ok else []):
        if want_shapes and shape_of(t) != want_shapes[i]:
            shape_ok = False
        good, _n = finite(t)
        fin_ok = fin_ok and good
        square, why_square = rectangular(t)
        if not square:
            boxes.append("fold_expert's tensor %d is not a box (%s)" % (i, why_square))
    fold_note = "three mother-shape tensors %s, finite=%s" % (list(want_shapes), fin_ok)
    if boxes:
        fold_note = "%s -- %s" % ("; ".join(boxes), fold_note)
    book("fold_expert", shape_ok and fin_ok and not boxes, fold_note)

    try:
        targets = mod.teacher_targets(m_hint, rows, layer)
    except Exception as exc:
        return fail(errors + ["teacher_targets raised %s: %s" % (exc.__class__.__name__, exc)], checks)
    # The measurement has one prediction and one target, so the target has one shape: the mother's
    # gate row, which is what fold_expert has to answer first.  Answering the three projections
    # together is a nest numpy refuses, and the distiller flattens with numpy.
    tnums = flat_of(targets)
    tshape = list(shape_of(targets))
    want_target = (list(want_shapes[0]) if want_shapes else
                   list(shape_of(folded[0])) if isinstance(folded, (list, tuple)) and folded else [])
    square, why_square = rectangular(targets)
    t_ok = bool(tnums) and bool(finite(targets)[0]) and bool(square)
    if not square:
        t_note = ("teacher_targets answered a nest that is not a box (%s, %d value(s)): the harness "
                  "flattens it the way tools/l7_distill.py does, and an inhomogeneous nest dies there "
                  "rather than here" % (why_square, len(tnums)))
        t_ok = False
    elif want_target and tshape != want_target:
        t_note = ("teacher_targets answered %d value(s) shaped %s; the contract is ONE rectangular "
                  "tensor shaped exactly like fold_expert's first mother row %s, because loss measures "
                  "one prediction against one target -- %d tensors in the three projection shapes are "
                  "an inhomogeneous nest, not a target"
                  % (len(tnums), tshape, want_target,
                     len(targets) if isinstance(targets, (list, tuple)) else 1))
        t_ok = False
    else:
        t_note = "%d value(s) shaped %s, the one shape fold_expert answers first" % (len(tnums), tshape)
    book("teacher_targets", t_ok, t_note)

    def loss_of(pred):
        try:
            return mod.loss(pred, targets, [1.0] * max(1, len(flat_of(pred))), {})
        except Exception as exc:
            return None

    pred = folded[0] if isinstance(folded, (list, tuple)) and folded else targets
    first = loss_of(pred)
    s0 = scalar(first)
    book("loss_scalar", s0 is not None, "loss returned %s" % ("a finite scalar" if s0 is not None else
                                                              "something that is not one number"))
    if s0 is None:
        return fail(errors, checks)

    # the descent is the harness's, not the bridge's: the adapter only owns the measure
    tgt = flat_of(targets)
    cur = [0.0] * len(tgt)            # a zero expert is the wrong answer the measure must see
    first = scalar(loss_of(cur))
    seen, rising = ([first] if first is not None else []), 0
    for _ in range(int(spec.get("descent_steps", 3))):
        nxt = [v + 0.4 * (t - v) for v, t in zip(cur, tgt)]
        cur = nxt
        s = scalar(loss_of(nxt))
        if s is None:
            rising = 1
            break
        seen.append(s)
        if s >= seen[-2] - 1e-12:
            rising = 1
    book("loss_decreases", (not rising) and seen and first is not None and len(seen) >= 2
         and seen[-1] < seen[0],
         "loss %s from a zero start, %s from the folded rows"
         % (", ".join("%.6g" % x for x in seen), "%.6g" % (s0 if s0 is not None else float("nan"))))

    src_type = ((sig_row(m_hint, layer).get("gate") or {}).get("type")) or "F32"
    try:
        qt = mod.quant_target_for(m_hint, src_type)
    except Exception as exc:
        return fail(errors + ["quant_target_for raised %s: %s" % (exc.__class__.__name__, exc)], checks)
    mirror = None
    up = str(qt or "").strip().upper()
    names = set()
    for tid, tup in spec.get("types", {}).items():
        names.add(tup[0])
    if up in names:
        mirror = "Q8_0" if up in ("F32", "F16", "BF16") else up
    book("quant_target_for", up in names and mirror is not None,
         "answered %r for source %r; the crystallizer dictionary answers %r"
         % (qt, src_type, mirror))

    try:
        cal = mod.calibrate_router(m_hint, d_hint, [1.0, 0.5, 0.25])
    except Exception as exc:
        return fail(errors + ["calibrate_router raised %s: %s" % (exc.__class__.__name__, exc)], checks)
    nums = [float(v.item()) if hasattr(v, "item") else float(v) for v in flat_of(cal)
            if isinstance(v, (int, float)) or hasattr(v, "item")]
    in_band = bool(nums) and all(math.isfinite(v) for v in nums) and all(v > 0.0 for v in nums)
    band = all(spec.get("router_band", [0.5, 2.0])[0] <= v <= spec.get("router_band", [0.5, 2.0])[1]
               for v in nums)
    book("calibrate_router", in_band, "%d coefficient(s)%s" % (len(nums),
         "" if band else " outside the (%s, %s) band design 8.2 quotes" % tuple(spec.get("router_band", [0.5, 2.0]))))

    rss = 0
    try:
        import resource
        rss = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) * 1024
    except Exception:
        pass
    cap = int(spec.get("max_rss_bytes", 0) or 0)
    book("budget", cap <= 0 or rss <= cap, "peak rss %d bytes against a %d byte frame" % (rss, cap))

    out = {"ok": not errors, "errors": errors, "checks": checks,
           "pair_rows": len(pair), "handle_reads": handle.reads, "peak_rss_bytes": rss}
    sys.stdout.write("L7VERDICT " + json.dumps(out, sort_keys=True) + "\n")
    return 0 if not errors else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv))
'''

# The box rule is pasted in rather than imported: the child runs in its own interpreter with no
# harness on its path, and it must disagree with tools/l7_distill.py about nothing
# (run/20261226-124813 is what that disagreement cost).
DRIVER = DRIVER.replace("__RECTANGULAR__", inspect.getsource(rectangular).strip("\n"))


def run_sandboxed(source, mother_hint=None, donor_hint=None, timeout=DEFAULT_VERIFY_TIMEOUT_S,
                  max_rss_bytes=DEFAULT_MAX_RSS_BYTES, cgroup_dir=None, require_cgroup=False,
                  python=None, workdir=None, lint=None):
    """Lint it, run it somewhere else, and read one verdict line back.

    The child gets no CUDA, no file writes (RLIMIT_FSIZE 0 -- a bridge has no business
    touching a platter), a CPU cap, a wall-clock timeout and an address-space ceiling.
    When a cgroup frame was delegated to this process it is joined too, so the kernel
    rather than good intentions owns the bound (design 12 judgment point 2)."""
    import tempfile

    lint = lint if lint is not None else lint_source(source)
    if not lint["ok"]:
        return {"ok": False, "errors": list(lint["errors"]), "checks": [], "ran": False,
                "lint": lint, "elapsed_sec": 0.0, "returncode": None, "stderr_tail": []}

    tmp = workdir or tempfile.mkdtemp(prefix="l7-scaffold-")
    made_dir = workdir is None
    adapter_path = os.path.join(tmp, "adapter.py")
    driver_path = os.path.join(tmp, "driver.py")
    spec_path = os.path.join(tmp, "spec.json")
    try:
        with open(adapter_path, "w", encoding="utf-8") as fh:
            fh.write(source)
        with open(driver_path, "w", encoding="utf-8") as fh:
            fh.write(DRIVER)
        spec = {"adapter_api_version": ADAPTER_API_VERSION, "required": dict(REQUIRED_HOOKS),
                "mother_hint": mother_hint or {}, "donor_hint": donor_hint or {},
                "types": dict((str(k), list(v)) for k, v in hints.TYPES.items()),
                "max_rss_bytes": int(max_rss_bytes), "cgroup_dir": cgroup_dir or "",
                "require_cgroup": bool(require_cgroup),
                "router_band": [ROUTER_BAND[0], ROUTER_BAND[1]]}
        with open(spec_path, "w", encoding="utf-8") as fh:
            json.dump(spec, fh, sort_keys=True)

        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = ""
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        env["L7_SANDBOX"] = "1"
        started = time.time()
        try:
            done = subprocess.run(
                [python or sys.executable, driver_path, adapter_path, spec_path],
                capture_output=True, text=True, timeout=float(timeout), env=env, cwd=tmp,
                close_fds=True, preexec_fn=_child_limits(max_rss_bytes, timeout))
        except subprocess.TimeoutExpired:
            return {"ok": False, "errors": ["the isolated check timed out after %s s" % timeout],
                    "checks": [], "ran": True, "lint": lint, "elapsed_sec": round(time.time() - started, 3),
                    "returncode": None, "stderr_tail": []}
        except OSError as exc:
            return {"ok": False, "errors": ["the sandbox could not start: %s" % exc], "checks": [],
                    "ran": False, "lint": lint, "elapsed_sec": round(time.time() - started, 3),
                    "returncode": None, "stderr_tail": []}
        elapsed = round(time.time() - started, 3)
        line = ""
        for ln in reversed((done.stdout or "").splitlines()):
            if ln.startswith(VERDICT_MARK):
                line = ln[len(VERDICT_MARK):].strip()
                break
        if not line:
            err = "the sandbox printed no verdict (exit %s)" % done.returncode
            tail = [l for l in (done.stderr or "").splitlines() if l.strip()][-6:]
            return {"ok": False, "errors": [err], "checks": [], "ran": True, "lint": lint,
                    "elapsed_sec": elapsed, "returncode": done.returncode, "stderr_tail": tail,
                    "stdout_tail": [l for l in (done.stdout or "").splitlines()][-6:]}
        try:
            verdict = json.loads(line)
        except ValueError as exc:
            return {"ok": False, "errors": ["the verdict line is not json: %s" % exc], "checks": [],
                    "ran": True, "lint": lint, "elapsed_sec": elapsed, "returncode": done.returncode,
                    "stderr_tail": []}
        verdict.setdefault("errors", [])
        verdict["ran"] = True
        verdict["lint"] = lint
        verdict["elapsed_sec"] = elapsed
        verdict["returncode"] = done.returncode
        verdict["stderr_tail"] = [l for l in (done.stderr or "").splitlines() if l.strip()][-6:]
        return verdict
    finally:
        if made_dir:
            shutil.rmtree(tmp, ignore_errors=True)


def _child_limits(max_rss_bytes, timeout):
    """The address-space, cpu, file-size and descriptor ceilings the child runs inside."""
    try:
        import resource
    except ImportError:
        return None

    def apply():
        want = [("RLIMIT_AS", "RLIMIT_AS", max(int(max_rss_bytes), AS_FLOOR_BYTES)),
                ("RLIMIT_CPU", "RLIMIT_CPU", int(DEFAULT_CPU_SECONDS)),
                ("RLIMIT_FSIZE", "RLIMIT_FSIZE", 0),
                ("RLIMIT_CORE", "RLIMIT_CORE", 0),
                ("RLIMIT_NOFILE", "RLIMIT_NOFILE", 64)]
        for label, attr, val in want:
            hard_attr = getattr(resource, attr, None)
            if hard_attr is None:
                continue
            try:
                soft, hard = resource.getrlimit(hard_attr)
                new = val if (hard in (resource.RLIM_INFINITY,) or val <= hard) else hard
                if soft not in (resource.RLIM_INFINITY,) and 0 < soft <= new:
                    new = soft
                resource.setrlimit(hard_attr, (new, hard))
            except (ValueError, OSError):
                pass
        del label, attr, val
    return apply


# ---------------------------------------------------------------- the cache (write nothing until it passed)

def commit_entry(state_dir, mother_fp, donor_fp, source, verdict, lint=None):
    """Put a verified bridge in the cache, or refuse and leave the tree as it was.

    One `.tmp.<pid>` directory, then one rename: a half-written bridge can never be
    resolved by the next run. Nothing at all lands unless lint and the dry run both said
    yes (design 5.2's fail-closed)."""
    lint = lint if lint is not None else lint_source(source)
    if not lint["ok"]:
        return {"ok": False, "reason": "lint refused it: " + "; ".join(lint["errors"][:3]),
                "path": None}
    if not (verdict or {}).get("ok"):
        return {"ok": False, "reason": "the dry run refused it: " +
                "; ".join((verdict or {}).get("errors", [])[:3]), "path": None}
    dst = entry_dir(state_dir, mother_fp, donor_fp)
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    tmp = dst + ".tmp.%d" % os.getpid()
    if os.path.isdir(tmp):
        shutil.rmtree(tmp, ignore_errors=True)
    os.makedirs(tmp)
    try:
        with open(os.path.join(tmp, "adapter.py"), "w", encoding="utf-8") as fh:
            fh.write(source)
        record = {"key": cache_key(mother_fp, donor_fp), "written_at": int(time.time()),
                  "source_sha256": hashlib.sha256(source.encode("utf-8")).hexdigest(),
                  "lint_rules_version": LINT_RULES_VERSION,
                  "quant_dictionary_version": QUANT_DICTIONARY_VERSION,
                  "checks": [c["name"] for c in (verdict.get("checks") or [])],
                  "peak_rss_bytes": verdict.get("peak_rss_bytes", 0)}
        with open(os.path.join(tmp, "entry.json"), "w", encoding="utf-8") as fh:
            json.dump(record, fh, sort_keys=True, indent=1)
        with open(os.path.join(tmp, "verdict.json"), "w", encoding="utf-8") as fh:
            json.dump(verdict, fh, sort_keys=True, indent=1)
        if os.path.isdir(dst):
            shutil.rmtree(dst, ignore_errors=True)
        os.rename(tmp, dst)
    except OSError as exc:
        if os.path.isdir(tmp):
            shutil.rmtree(tmp, ignore_errors=True)
        return {"ok": False, "reason": "the cache write failed: %s" % exc, "path": None}
    return {"ok": True, "reason": "", "path": dst, "record": record}


def load_entry(state_dir, mother_fp, donor_fp):
    """A cached bridge is re-linted on the way out, never trusted on sight.

    A lint rule that has since grown a refusal drops the entry (and says so) instead of
    handing a stale file to a run -- the same bargain the CLIP-era re-checks made
    (xmoe_rw/src/xmoe_rw/adapter_synth.py:1074 / :1353 / :1374)."""
    dst = entry_dir(state_dir, mother_fp, donor_fp)
    adapter = os.path.join(dst, "adapter.py")
    entry = os.path.join(dst, "entry.json")
    if not (os.path.isfile(adapter) and os.path.isfile(entry)):
        return {"ok": False, "reason": "no cached bridge for this pair", "path": None}
    try:
        with open(adapter, encoding="utf-8") as fh:
            source = fh.read()
        with open(entry, encoding="utf-8") as fh:
            record = json.load(fh)
    except (OSError, ValueError) as exc:
        shutil.rmtree(dst, ignore_errors=True)
        return {"ok": False, "reason": "the cached entry could not be read: %s" % exc, "path": None}
    if record.get("key") != cache_key(mother_fp, donor_fp):
        shutil.rmtree(dst, ignore_errors=True)
        return {"ok": False, "reason": "the cached entry names a different key", "path": None}
    if record.get("source_sha256") != hashlib.sha256(source.encode("utf-8")).hexdigest():
        shutil.rmtree(dst, ignore_errors=True)
        return {"ok": False, "reason": "the cached bridge changed on disk", "path": None}
    lint = lint_source(source)
    if not lint["ok"]:
        shutil.rmtree(dst, ignore_errors=True)
        return {"ok": False, "reason": "the lint rules no longer accept it: " +
                "; ".join(lint["errors"][:3]), "path": None}
    return {"ok": True, "reason": "", "path": dst, "source": source, "record": record, "lint": lint}


# ---------------------------------------------------------------- a bridge that already answers this contract

#: The smallest bridge that satisfies the eight hooks with no pair-specific maths: layers
#: are matched by index, the residual map is the identity plus the d_ff pad, and the fold
#: copies rows into mother shape.  Gate A and Run 19b drive this through the sandbox; the
#: real bridges are the ones the mother writes.
DEMO_ADAPTER = '''ADAPTER_API_VERSION = 1


def _nelem(dims):
    n = 1
    for d in dims:
        n *= int(d)
    return n


def _rows(dims, lo=-0.5, hi=0.5):
    n = _nelem(dims)
    step = (hi - lo) / max(n - 1, 1)
    return [lo + i * step for i in range(n)]


def pair_layers(mother_hint, donor_hint):
    md = (mother_hint.get("dims") or {})
    dd = (donor_hint.get("dims") or {})
    mb = int(md.get("block_count") or 0)
    db = int(dd.get("block_count") or mb)
    out = []
    for i in range(min(mb, db)):
        out.append((i, i, "index order: both files number their blocks from zero"))
    return out


def residual_maps(mother_hint, donor_hint, pair):
    md = (mother_hint.get("dims") or {})
    dd = (donor_hint.get("dims") or {})
    dm_m = int(md.get("d_model") or 0)
    dm_d = int(dd.get("d_model") or dm_m)
    df_m = int(md.get("d_ff_expert") or 0)
    df_d = int(dd.get("d_ff_expert") or df_m)
    pad = max(0, df_m - df_d)
    return {"d_model_mother": dm_m, "d_model_donor": dm_d, "d_ff_mother": df_m,
            "d_ff_donor": df_d, "d_ff_pad": pad, "layers": [p[0] for p in pair]}


def expert_rows(donor_hint, layer, read_handle):
    sig = ((donor_hint.get("experts") or {}).get("signature_per_layer") or {}).get(str(layer))
    table = ((donor_hint.get("experts") or {}).get("signature_table") or [])
    row = {}
    for entry in table:
        if entry.get("sig") == sig:
            row = entry
            break
    dims, type_name = [4, 4], "F32"
    for w in ("gate", "up", "down"):
        # the donor's own per-expert shape: the same drop-the-expert-axis rule the fold uses, so the
        # handle is asked for a whole row and never answers a truncation note
        got = _row_dims(donor_hint, layer, w)
        if got:
            dims = list(got)
            type_name = (row.get(w) or {}).get("type") or "F32"
            break
    out = []
    for w in ("gate", "up", "down"):
        name = "blk.%d.ffn_%s_exps.weight" % (layer, w)
        out.append({"name": name, "dims": dims, "type": type_name,
                    "values": read_handle.read(name, dims, type_name)})
    return out


def _row_dims(hint, layer, which):
    # the mother's own file order, with the expert axis dropped: nothing here assumes
    # which way a gate matrix points, and a donor with 2-D rows folds the same way
    ex = hint.get("experts") or {}
    sid = (ex.get("signature_per_layer") or {}).get(str(layer))
    table = ex.get("signature_table") or []
    row = table[0] if table else {}
    for entry in table:
        if entry.get("sig") == sid:
            row = entry
            break
    dims = [int(d) for d in ((row.get(which) or {}).get("dims") or [])]
    ec = int(((hint.get("dims") or {}).get("expert_count")) or 0)
    if len(dims) <= 2:
        return tuple(dims)
    for i, v in enumerate(dims):
        if ec and v == ec:
            return tuple(d for j, d in enumerate(dims) if j != i)
    return tuple(dims[-2:])


def _mother_rows(mother_hint, layer):
    dm = int(((mother_hint.get("dims") or {}).get("d_model")) or 4)
    df = int(((mother_hint.get("dims") or {}).get("d_ff_expert")) or 4)
    out = []
    for w in ("gate", "up", "down"):
        got = _row_dims(mother_hint, layer, w)
        if not got:
            got = (dm, df) if w in ("gate", "up") else (df, dm)
        out.append(got)
    return out


def fold_expert(rows, maps, mother_hint, layer):
    shapes = _mother_rows(mother_hint, layer)
    out = []
    for i, row in enumerate(rows[:3]):
        dims, vals = list(row.get("dims") or []), list(row.get("values") or [])
        rows_n, cols_n = (dims[-2], dims[-1]) if len(dims) >= 2 else shapes[i]
        want = shapes[i]
        flat = []
        for r in range(want[0]):
            for c in range(want[1]):
                src = (r % max(rows_n, 1)) * max(cols_n, 1) + (c % max(cols_n, 1))
                flat.append(vals[src] if src < len(vals) else 0.0)
        out.append(_nest(flat, [want[0], want[1]]))
    return out


def _nest(flat, shape):
    if len(shape) == 1:
        return list(flat)
    per = len(flat) // max(shape[0], 1)
    return [_nest(flat[i * per:(i + 1) * per], shape[1:]) for i in range(shape[0])]


def teacher_targets(mother_hint, donor_rows, layer):
    # A bridge that only re-arranges bytes measures itself against its own arrangement: the donor's
    # values in the mother's coordinates, placed straight from the rows (not through fold_expert).  A
    # fold that keeps every value scores 1.0; one that reads the wrong rows, reorders them or leaves
    # holes scores low.  A real bridge answers behaviour here instead -- the floor is the same rule.
    want = _mother_rows(mother_hint, layer)[0]
    first = donor_rows[0] if donor_rows else {}
    dims = [int(d) for d in (first.get("dims") or [])]
    src = list(first.get("values") or [])
    rows_n, cols_n = (dims[-2], dims[-1]) if len(dims) >= 2 else (want[0], want[1])
    out = []
    for r in range(want[0]):
        for c in range(want[1]):
            idx = (r % max(rows_n, 1)) * max(cols_n, 1) + (c % max(cols_n, 1))
            out.append(src[idx] if idx < len(src) else 0.0)
    return _nest(out, [want[0], want[1]])


def loss(prediction, target, weight, state):
    diff = 0.0
    tot = 0.0
    for p, t, w in zip(_flat(prediction), _flat(target), weight):
        diff += w * (p - t) * (p - t)
        tot += w
    return diff / max(tot, 1.0)


def _flat(node):
    if isinstance(node, (list, tuple)):
        for v in node:
            for x in _flat(v):
                yield x
        return
    yield node


def quant_target_for(layer_hint, source_type):
    up = str(source_type or "F32").strip().upper()
    if up in ("F32", "F16", "BF16"):
        return "Q8_0"
    return up


def calibrate_router(mother_hint, donor_hint, logits_sample):
    return 1.0
'''

#: Bridges that must be refused, each for exactly one reason.  These are the standing
#: mutations of this contract: a run that stops catching one of them has lost the gate
#: (design 5.3), and Run 19b asserts all of them still fail.
BAD_ADAPTERS = {
    "imports_os": "import os\nADAPTER_API_VERSION = 1\n",
    "writes_a_file": ("ADAPTER_API_VERSION = 1\n\n\ndef _peek():\n    return open('/etc/hostname').read()\n"),
    "getattr_escape": ("ADAPTER_API_VERSION = 1\n\n\ndef _who():\n    return getattr('', '__class__')\n"),
    "dunder_escape": ("ADAPTER_API_VERSION = 1\n\n\ndef _who(x):\n    return x.__class__.__mro__\n"),
    "work_at_import": ("ADAPTER_API_VERSION = 1\nfor i in range(3):\n    TOTAL = i\n"),
    "top_level_while": ("ADAPTER_API_VERSION = 1\nwhile TOTAL:\n    pass\n"),
    "nested_escape": ("ADAPTER_API_VERSION = 1\n\n\ndef _deep(x):\n    return x.__globals__['os']\n"),
    "star_import": ("from math import *\nADAPTER_API_VERSION = 1\n"),
    "wrong_arity": DEMO_ADAPTER.replace("def loss(prediction, target, weight, state):",
                                        "def loss(prediction, target, weight):"),
    "missing_hook": DEMO_ADAPTER.replace("def calibrate_router(mother_hint, donor_hint, logits_sample):\n    return 1.0\n",
                                         ""),
    "unsigned": DEMO_ADAPTER.replace("ADAPTER_API_VERSION = 1", "SOMETHING_ELSE = 1"),
    "infinite_numbers": DEMO_ADAPTER.replace("    return 1.0\n", "    return float('nan')\n"),
    "invented_quant_type": DEMO_ADAPTER.replace(
        '    if up in ("F32", "F16", "BF16"):\n        return "Q8_0"\n    return up\n',
        '    return "Q9_IMAGINARY"\n'),
    # The bridge the mother actually wrote in run/20261226-124813: three mother-shape projections
    # where the loss wants one target.  Every check that existed then said yes; the distiller's
    # numpy flattening said ValueError (tools/l7_distill.py:941).  It belongs to the standing set so
    # the mistake can never be graded as good again.
    "teacher_three_shapes": DEMO_ADAPTER.replace(
        "    return _nest(out, [want[0], want[1]])\n",
        "    one = _nest(out, [want[0], want[1]])\n"
        "    shapes = _mother_rows(mother_hint, layer)\n"
        "    third = _nest(out[:shapes[2][0] * shapes[2][1]], [shapes[2][0], shapes[2][1]])\n"
        "    return [one, one, third]\n"),
}


# ---------------------------------------------------------------- the command line

def _read_hint(path):
    if not path:
        return {}
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def main(argv=None):
    ap = argparse.ArgumentParser(description="the Step 7 harness: lint, sandbox, grade, cache")
    sub = ap.add_subparsers(dest="cmd")

    def add_adapter(p):
        p.add_argument("--adapter", required=True, help="the generated bridge")
        p.add_argument("--json-out", help="write the machine-readable answer here")

    l = sub.add_parser("lint", help="static refusal only (nothing is executed)")
    add_adapter(l)

    c = sub.add_parser("check", help="lint, then run it in a separate interpreter on synthetic data")
    add_adapter(c)
    c.add_argument("--hint-mother", help="the mother hint JSON from tools/l7_hints.py")
    c.add_argument("--hint-donor", help="the donor hint JSON from tools/l7_hints.py")
    c.add_argument("--timeout", type=float, default=DEFAULT_VERIFY_TIMEOUT_S)
    c.add_argument("--memory-max-bytes", type=int, default=DEFAULT_MAX_RSS_BYTES)
    c.add_argument("--cgroup", help="a delegated cgroup v2 directory to join for memory.max")
    c.add_argument("--require-cgroup", action="store_true", help="refuse the run when the frame cannot be joined")

    k = sub.add_parser("cache", help="commit a bridge that passed, and only then")
    k.add_argument("--state-dir", required=True)
    k.add_argument("--adapter", required=True)
    k.add_argument("--mother-fp", required=True)
    k.add_argument("--donor-fp", required=True)
    k.add_argument("--verdict-file", help="the check verdict to honour (default: run the check here)")

    r = sub.add_parser("resolve", help="look a bridge up, re-lint it, and drop it if the rules moved")
    r.add_argument("--state-dir", required=True)
    r.add_argument("--mother-fp", required=True)
    r.add_argument("--donor-fp", required=True)

    sub.add_parser("version", help="the four numbers a cache key is made of")

    d = sub.add_parser("demo", help="print the generic bridge (a fixture, not a maths answer)")
    d.add_argument("--bad", metavar="NAME", help="print one of the standing refusals instead")

    if not argv:
        argv = sys.argv[1:]
    if not argv:
        argv = ["version"]
    a = ap.parse_args(argv)

    if a.cmd in (None, "version"):
        print(json.dumps({"scaffold_version": list(SCAFFOLD_VERSION), "tag": scaffold_version_tag(),
                          "adapter_api_version": ADAPTER_API_VERSION,
                          "hint_schema_version": hints.HINT_SCHEMA_VERSION,
                          "lint_rules_version": LINT_RULES_VERSION,
                          "quant_dictionary_version": QUANT_DICTIONARY_VERSION,
                          "required_hooks": dict(sorted(REQUIRED_HOOKS.items())),
                          "quant_answers": QUANT_ANSWERS}, sort_keys=True))
        return 0
    if a.cmd == "demo":
        sys.stdout.write(BAD_ADAPTERS[a.bad] if a.bad else DEMO_ADAPTER)
        return 0 if (not a.bad or a.bad in BAD_ADAPTERS) else 2

    if a.cmd == "resolve":
        answer = load_entry(a.state_dir, a.mother_fp, a.donor_fp)
        print(json.dumps(dict((k, v) for k, v in answer.items() if k != "source"), sort_keys=True))
        return 0 if answer["ok"] else 1

    source = open(a.adapter, encoding="utf-8").read()
    lint = lint_source(source)
    if a.cmd == "lint":
        answer = dict(lint)
        if a.json_out:
            with open(a.json_out, "w", encoding="utf-8") as fh:
                json.dump(answer, fh, sort_keys=True, indent=1)
        print(json.dumps(answer, sort_keys=True))
        return 0 if lint["ok"] else 1

    if a.cmd == "check":
        verdict = run_sandboxed(source, _read_hint(a.hint_mother), _read_hint(a.hint_donor),
                                timeout=a.timeout, max_rss_bytes=a.memory_max_bytes,
                                cgroup_dir=a.cgroup, require_cgroup=a.require_cgroup, lint=lint)
        if a.json_out:
            with open(a.json_out, "w", encoding="utf-8") as fh:
                json.dump(verdict, fh, sort_keys=True, indent=1)
        print(json.dumps({k: verdict[k] for k in ("ok", "errors", "ran", "elapsed_sec", "returncode")},
                         sort_keys=True))
        return 0 if verdict["ok"] else 1

    if a.cmd == "cache":
        if a.verdict_file:
            with open(a.verdict_file, encoding="utf-8") as fh:
                verdict = json.load(fh)
        else:
            verdict = run_sandboxed(source, lint=lint)
        answer = commit_entry(a.state_dir, a.mother_fp, a.donor_fp, source, verdict, lint)
        print(json.dumps(answer, sort_keys=True))
        return 0 if answer["ok"] else 1

    ap.error("unknown command")


if __name__ == "__main__":
    sys.exit(main())
