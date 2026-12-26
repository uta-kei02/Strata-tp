#!/usr/bin/env python3
"""l7_bundle.py -- an external capability, naturalized a component at a time
(docs/step7_heterogeneous_distillation_and_naturalization_design.md 15.2, 15.3, 15.4, 15.7).

    python3 tools/l7_bundle.py graph  --bundle bundle.json [--bridge adapter.py --hint-mother m.json]
    python3 tools/l7_bundle.py status --bundle bundle.json --work-dir DIR
    python3 tools/l7_bundle.py plan   --bundle bundle.json --work-dir DIR [--threshold 0.90]
    python3 tools/l7_bundle.py stream --artifact FILE --cluster NAME [--work-dir DIR] [--decode]
    python3 tools/l7_bundle.py run    --bundle bundle.json --work-dir DIR [distill options]
    python3 tools/l7_bundle.py share  --bundle A.json --bundle B.json

Four things are decided here, and none of them is decided by a name:

  1. **Stage graph.**  The bundle carries 1..N files and one fingerprint per component.  How the
     components depend on each other is *solved by the mother* (the bridge's optional `stage_graph`
     hook, tools/l7_synth.py asked once per bundle), and what she answers is validated against the
     fingerprints this bundle really carries: an id she invented, a cycle, or a ceiling above L2 is a
     refusal, never a guess.  With no hook the graph is the mechanical one -- independent components
     -- so every step here runs on a CPU with no endpoint at all.
  2. **Three fallback branches** (design 15.4).  Everything naturalized: read the crystals from the
     Host-RAM seats.  Upstream naturalized, downstream not: run the upstream, borrow a temporary L2
     frame per node with `L2DEMOTE(tenant=<node fingerprint tag>)`, run the downstream inside it --
     or in 128 MiB streaming when the frame is refused -- and distill the downstream in the `quiet`
     window that follows.  Upstream missing or below 90 %: run the upstream in an isolated frame
     beside the decode, and distill it too, from wherever its checkpoint stopped.
  3. **The 128 MiB unit.**  A node is walked in units of one bank, and a unit may be a piece of one
     tensor: one measured tensor is 263,192,576 bytes wide (design 15.1), so the cut runs inside a
     tensor and every read is followed by `POSIX_FADV_DONTNEED` -- the same drain Step 6a and 6c use
     (`l6_direct.hpp:526`, `:536`).  Progress is a unit count, which is what makes an interrupt in
     `hot` cheap: the next `quiet` window picks up at the same cut.
  4. **Sharing.**  A component's identity is its fingerprint, so the encoder that sits in two bundles
     is synthesized once, distilled once, and reused by name (design 15.6).  A second bundle reports
     `ask_calls 0` for it rather than paying 90 seconds and 4.6 GiB again.

The tier side is not re-implemented here.  Folding and sealing stay with tools/l7_distill.py (the
staging GGUF, the plan, the `@mf` stamp, `bank_split verify`, `l7_adopt`), which now opens a
tensor-index artifact exactly as it opens a GGUF.  What this module owns is the order of work, the
frame handshake, and the checkpoint.

Nothing in this file names a model, a modality, an architecture, or a vendor.  `max_tier` is L2 and
no forced seat is ever asked for, so the L1 ledger stays closed (§15.8 判断点 1 and 2).
"""
import argparse
import hashlib
import json
import os
import subprocess
import sys
import time

_TOOLS = os.path.dirname(os.path.abspath(__file__))
if _TOOLS not in sys.path:
    sys.path.insert(0, _TOOLS)

import l7_artifact                                   # noqa: E402
import l7_hints as hints                             # noqa: E402

GRAPH_SCHEMA_VERSION = 1
CHECKPOINT_SUFFIX = ".units.json"
PLAN_NAME = "bundle_plan.json"

#: design 15.4: below this a component is still worth running beside the decode and distilling from
#  where it stopped; at or above it, the crystals are trusted and the platter is not read again.
DEFAULT_UPSTREAM_THRESHOLD = 0.90

#: the closed vocabulary of execution classes.  They describe *when* and *with how much room* a
#  component runs -- never what kind of thing it is.
EXEC_CLASSES = ("co_run", "after_decode", "stream_only")
MAX_TIER = "L2"
TIERS = ("L3", "L2")

#: `l2_bank_class.hpp:160 foreign_max_banks()` -- the ceiling one borrowing can hold, in banks.
DEFAULT_LEASE_BANKS = 4

BRANCHES = ("all_complete", "upstream_complete", "cold_start")

_STATE_COMPLETE = "complete"
_STATE_PARTIAL = "partial"
_STATE_EXTERNAL = "external_only"


# ---------------------------------------------------------------- the bundle and its components

def load_bundle(spec):
    """A bundle document, or the bundle of the files named -- one door for both."""
    if os.path.isfile(spec) and str(spec).endswith(".json"):
        with open(spec, encoding="utf-8") as fh:
            doc = json.load(fh)
        if doc.get("hint_kind") != "artifact-bundle":
            raise IOError("%s is not a bundle document (hint_kind=%r)" % (spec, doc.get("hint_kind")))
        return doc
    return hints.bundle_hint([spec], role="donor", max_hint_bytes=0)


def components(doc):
    """The components a bundle carries, each with its own fingerprint."""
    out = []
    for row in doc.get("nodes") or []:
        out.append({"fingerprint": str(row.get("fingerprint") or ""),
                    "framing": str(row.get("framing") or ""),
                    "cluster": str(row.get("cluster") or ""),
                    "bytes": int(row.get("bytes") or 0),
                    "banks": int(row.get("banks") or 0),
                    "slices_total": int(row.get("slices_total") or 0),
                    "member_names": [str(x) for x in (row.get("member_names") or [])],
                    "hint": row.get("hint") or {},
                    "display_name": str(row.get("display_name") or "")})
    out.sort(key=lambda c: str(c["fingerprint"]))
    return out


def component_paths(doc):
    """Which file each component came from (the census keeps the shard list in `identity`)."""
    out = {}
    for row in (doc.get("identity") or {}).get("shards") or []:
        out.setdefault(str(row.get("name") or ""), row)
    return out


def artifact_paths(doc, candidates=()):
    """Where each component's bytes live on this host.

    A hint never carries a path -- the same artifact moved to another knob has to keep the same
    fingerprint -- so the caller hands over the files it bundled and the shard name inside each
    component decides.  A component whose file was not handed over resolves to nothing, which is an
    honest "cannot read it here" rather than a guess."""
    by_name = {}
    for path in candidates:
        by_name.setdefault(os.path.basename(str(path)), str(path))
    out = {}
    for comp in components(doc):
        names = [str(row.get("name") or "")
                 for row in ((comp.get("hint") or {}).get("identity") or {}).get("shards") or []]
        names = names or list(comp.get("member_names") or [])
        hits = sorted(set(by_name[name] for name in names if name in by_name))
        if len(hits) == 1:
            out[comp["fingerprint"]] = hits[0]
    return out


# ---------------------------------------------------------------- the stage graph

def default_graph(doc, why="no bridge answered stage_graph"):
    """The mechanical graph: every component on its own, no edges, nothing invented."""
    nodes = []
    for comp in components(doc):
        nodes.append({"id": _short(comp["fingerprint"]), "fingerprint": comp["fingerprint"],
                      "deps": [], "execution_class": "after_decode", "max_tier": MAX_TIER,
                      "weight_banks": comp["banks"]})
    return {"graph_schema_version": GRAPH_SCHEMA_VERSION,
            "bundle_fingerprint": str((doc.get("bundle") or {}).get("bundle_fingerprint") or ""),
            "solved_by": "mechanical", "why": why, "nodes": nodes}


def _short(fp):
    s = str(fp or "")
    return s.split(":")[-1][:16] if s else "?"


def graph_from_bridge(module, mother_hint, doc):
    """Ask the bridge for the shape of this bundle, and grade the answer before believing it."""
    hook = getattr(module, "stage_graph", None) if module is not None else None
    if hook is None:
        return default_graph(doc)
    bundle_as_hint = dict(doc)
    bundle_as_hint.setdefault("identity", (doc.get("identity") or {}))
    bundle_as_hint.setdefault("dims", {})
    try:
        answer = hook(mother_hint, bundle_as_hint)
    except Exception as exc:                                  # noqa: BLE001
        raise IOError("stage_graph raised %s: %s" % (exc.__class__.__name__, exc))
    if isinstance(answer, dict):
        answer = dict(answer)
        answer.setdefault("graph_schema_version", GRAPH_SCHEMA_VERSION)
    elif isinstance(answer, (list, tuple)):
        answer = {"graph_schema_version": GRAPH_SCHEMA_VERSION, "nodes": list(answer)}
    else:
        raise IOError("stage_graph answered %s, which is neither a document nor a node list"
                      % type(answer).__name__)
    answer.setdefault("solved_by", "bridge")
    ok, why = validate_graph(answer, doc)
    if not ok:
        raise IOError("stage_graph refused: %s" % why)
    return answer


def validate_graph(graph, doc):
    """Every id is a component this bundle really carries, the edges run one way, and nothing rises
    above L2.  A graph that fails this is a refusal, not a plan."""
    known = dict((c["fingerprint"], c) for c in components(doc))
    known_short = dict((_short(k), k) for k in known)
    rows = (graph or {}).get("nodes") or []
    seen, ids = set(), set()
    id_of_short = {}
    for row in rows:
        if not isinstance(row, dict):
            return False, "a node is %s, not an object" % type(row).__name__
        node_id = str(row.get("id") or "")
        fp = str(row.get("fingerprint") or "")
        if not node_id or node_id in ids:
            return False, "node id %r is empty or repeated" % node_id
        ids.add(node_id)
        if fp and fp not in known:
            if _short(fp) in known_short:
                fp = known_short[_short(fp)]
                row["fingerprint"] = fp
            else:
                return False, "node %s names a component this bundle does not carry (%s)" % (node_id, fp)
        if not fp:
            matches = [k for k, c in known.items() if _short(k) == node_id]
            if len(matches) != 1:
                return False, "node %s cannot be tied to one component" % node_id
            fp = matches[0]
            row["fingerprint"] = fp
        if fp in seen:
            return False, "component %s is seated twice (nodes %s)" % (_short(fp), node_id)
        seen.add(fp)
        id_of_short[_short(fp)] = node_id
        tier = str(row.get("max_tier") or MAX_TIER)
        if tier not in TIERS:
            return False, "node %s asks for max_tier %r, and the tiers are %s" % (
                node_id, tier, " / ".join(TIERS))
        if tier != MAX_TIER:
            return False, ("node %s raises the ceiling to %s: an organ is never seated in L1 while the "
                           "naturalize ledger is closed (l2_naturalize.hpp:567)" % (node_id, tier))
        klass = str(row.get("execution_class") or "after_decode")
        if klass not in EXEC_CLASSES:
            return False, "node %s claims execution_class %r, outside %s" % (
                node_id, klass, " / ".join(EXEC_CLASSES))
    # An edge may be spelled with a node id or with the component fingerprint; both name the same seat,
    # so the answer is rewritten to the id before anything walks the graph.
    for row in rows:
        fixed = []
        for dep in (row.get("deps") or []):
            dep = str(dep)
            target = dep if dep in ids else id_of_short.get(_short(dep))
            if target not in ids:
                return False, "node %s depends on %s, which no node is" % (row.get("id"), dep)
            fixed.append(target)
        row["deps"] = fixed
    cycle = _first_cycle(rows)
    if cycle:
        return False, "the graph has a cycle: %s" % " -> ".join(cycle)
    return True, ""


def _first_cycle(rows):
    by = dict((str(r.get("id")), [str(x) for x in (r.get("deps") or [])]) for r in rows)
    stack, on_stack, done = [], set(), set()

    def walk(node):
        if node in done:
            return None
        if node in on_stack:
            return [node]
        on_stack.add(node)
        for dep in by.get(node, []):
            hit = walk(dep)
            if hit is not None:
                return [node] + hit
            if dep in on_stack:
                return [node, dep]
        on_stack.discard(node)
        done.add(node)
        return None

    for node in by:
        hit = walk(node)
        if hit:
            return hit
    return None


def topo_order(graph):
    """Producers first.  The order is deterministic, so a resumed plan is the same plan."""
    rows = list((graph or {}).get("nodes") or [])
    rows.sort(key=lambda r: str(r.get("id")))
    by = dict((str(r.get("id")), [str(x) for x in (r.get("deps") or [])]) for r in rows)
    out, placed = [], set()
    while len(out) < len(rows):
        progressed = False
        for row in rows:
            node_id = str(row.get("id"))
            if node_id in placed:
                continue
            if all(dep in placed or dep not in by for dep in by[node_id]):
                out.append(row)
                placed.add(node_id)
                progressed = True
        if not progressed:
            break
    return out


# ---------------------------------------------------------------- progress and state

def unit_table(artifact_path, cluster=None, unit_bytes=l7_artifact.BANK_BYTES):
    """A component walked in units of one bank, a unit allowed to be a piece of one tensor.

    The walk order is (offset, name), which is the order the platter is read in; the cut is by bytes,
    which is the only rule that survives a tensor wider than a bank (§15.1: 263,192,576 bytes in one
    tensor).  A resumed run asks for the same table and skips the units it already finished.

    ``read_calls`` is the number of reads a full walk makes -- one per unit piece -- so a walk that
    finishes reports the number the table promised.  The count of cuts *inside* one wider-than-a-bank
    tensor is a different number, and it lives in the hint as ``banking.slices_total`` (§15.2)."""
    index = l7_artifact.read_index(artifact_path)
    base = int(index["payload_start"])
    rows = [r for r in index["tensors"].values()
            if cluster is None or hints.cluster_of(r["name"]) == str(cluster)]
    rows.sort(key=lambda r: (int(r["off"]), str(r["name"])))
    unit_bytes = int(unit_bytes) if int(unit_bytes) > 0 else l7_artifact.BANK_BYTES
    units = []
    current, filled = [], 0
    for row in rows:
        left = int(row["bytes"])
        off = base + int(row["off"])            # the index is payload-relative; the platter is not
        while left > 0:
            take = min(unit_bytes - filled, left)
            if take <= 0:
                units.append(current)
                current, filled = [], 0
                continue
            current.append({"name": row["name"], "off": off, "bytes": take, "dtype": row["dtype"],
                            "whole_tensor_bytes": int(row["bytes"])})
            off += take
            left -= take
            filled += take
            if filled >= unit_bytes:
                units.append(current)
                current, filled = [], 0
    if current:
        units.append(current)
    total_bytes = sum(int(r["bytes"]) for r in rows)
    return {"artifact": os.path.abspath(artifact_path), "cluster": cluster or "(all)",
            "unit_bytes": unit_bytes, "units_total": len(units), "bytes": total_bytes,
            "banks": (total_bytes + unit_bytes - 1) // unit_bytes,
            "tensors": len(rows), "read_calls": sum(len(unit) for unit in units),
            "tensors_wider_than_a_unit": sum(1 for r in rows if int(r["bytes"]) > unit_bytes),
            "undecodable_dtypes": sorted(set(r["dtype"] for r in rows
                                             if not l7_artifact.decodable(r["dtype"]))),
            "units": units}


def checkpoint_name(artifact_path, cluster, total_bytes):
    """The name a component walked without a fingerprint resumes under."""
    return "sha256:" + hashlib.sha256(
        ("%s|%s|%d" % (os.path.basename(str(artifact_path)), cluster or "", int(total_bytes))).encode(
            "utf-8")).hexdigest()[:32]


def checkpoint_path(work_dir, node_fingerprint):
    return os.path.join(work_dir, "units-%s%s" % (_short(node_fingerprint), CHECKPOINT_SUFFIX))


def read_checkpoint(work_dir, node_fingerprint):
    path = checkpoint_path(work_dir, node_fingerprint)
    if not path or not os.path.isfile(path):
        return None
    try:
        with open(path, encoding="utf-8") as fh:
            doc = json.load(fh)
    except (IOError, ValueError):
        return {"corrupt": True, "path": path, "units_done": 0}
    if not isinstance(doc, dict):
        return {"corrupt": True, "path": path, "units_done": 0}
    doc.setdefault("units_done", 0)
    return doc


def write_checkpoint(work_dir, doc):
    os.makedirs(work_dir, exist_ok=True)
    path = checkpoint_path(work_dir, doc.get("fingerprint") or "")
    tmp = "%s.tmp.%d" % (path, os.getpid())
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(doc, fh, sort_keys=True, indent=1)
        fh.write("\n")
    os.replace(tmp, path)
    return path


def node_state(comp, work_dir="", crystals=None, artifact=""):
    """complete / partial(progress) / external_only -- a count of units, never a guess."""
    need = max(int(comp.get("banks") or 0), 0)
    ck = read_checkpoint(work_dir, comp["fingerprint"]) if work_dir else None
    done = int((ck or {}).get("units_done") or 0)
    sealed = int((ck or {}).get("crystals_sealed") or 0)
    have = len([x for x in (crystals or []) if _short(comp["fingerprint"]) in str(x)])
    if need == 0:
        state = _STATE_EXTERNAL if not sealed and not have else _STATE_COMPLETE
        return {"fingerprint": comp["fingerprint"], "state": state, "units_total": 0,
                "units_done": 0, "progress_pct": 1.0 if state == _STATE_COMPLETE else 0.0,
                "cluster": str(comp.get("cluster") or ""), "crystals": have, "sealed": sealed,
                "artifact": str(artifact or ""),
                "why": "no bytes to naturalize" if state == _STATE_EXTERNAL else "empty is complete"}
    if (sealed or have) and done >= need:
        state = _STATE_COMPLETE
    elif sealed or have or done:
        state = _STATE_PARTIAL
    else:
        state = _STATE_EXTERNAL
    return {"fingerprint": comp["fingerprint"], "state": state, "units_total": need,
            "units_done": min(done, need), "progress_pct": round(min(done, need) / float(need), 4),
            "cluster": str(comp.get("cluster") or ""), "artifact": str(artifact or ""),
            "crystals": have, "sealed": sealed, "why": ""}


def states_for(doc, work_dir="", crystals=None, paths=None):
    paths = paths or {}
    return dict((_short(c["fingerprint"]),
                 node_state(c, work_dir, crystals, paths.get(c["fingerprint"], "")))
                for c in components(doc))


# ---------------------------------------------------------------- the three branches

def choose_branch(graph, states, threshold=DEFAULT_UPSTREAM_THRESHOLD):
    """Design 15.4's three-way decision, in one place, over unit counts."""
    rows = topo_order(graph)
    if not rows:
        return {"branch": "all_complete", "threshold": float(threshold), "upstream": [],
                "usable": [], "not_usable": [], "incomplete": [],
                "why": "an empty graph has nothing to borrow a frame for"}
    upstream = [str(r.get("id")) for r in rows if not (r.get("deps") or [])]
    state_of = dict((str(row.get("id")),
                     states.get(_short(row.get("fingerprint"))) or states.get(str(row.get("id"))) or {})
                    for row in rows)
    usable, not_usable = [], []
    for row in rows:
        node_id = str(row.get("id"))
        st = state_of[node_id]
        if st.get("state") == _STATE_COMPLETE or float(st.get("progress_pct") or 0.0) >= float(threshold):
            usable.append(node_id)
        else:
            not_usable.append(node_id)
    incomplete = [i for i in usable + not_usable
                  if (state_of[i] or {}).get("state") != _STATE_COMPLETE]
    up_usable = [i for i in upstream if i in usable]
    if not incomplete:
        branch = "all_complete"
        why = "every component is naturalized: read the crystals, promote no higher than L2"
    elif len(up_usable) == len(upstream):
        branch = "upstream_complete"
        why = ("%d upstream component(s) are naturalized or at or over %.0f%%, %d component(s) are not: "
               "run the upstream from its seats, borrow a frame per remaining node, distill in the "
               "quiet window after" % (len(upstream), float(threshold) * 100.0, len(incomplete)))
    else:
        branch = "cold_start"
        why = ("%d of %d upstream components are below %.0f%%: run them beside the decode in an "
               "isolated frame and keep distilling them from their checkpoints"
               % (len(upstream) - len(up_usable), len(upstream), float(threshold) * 100.0))
    return {"branch": branch, "threshold": float(threshold), "upstream": upstream, "usable": usable,
            "not_usable": not_usable, "incomplete": incomplete, "why": why}


def plan_actions(graph, states, decision, lease_banks=DEFAULT_LEASE_BANKS):
    """What each component does, in the order the tier can do it.

    Every action carries the ceiling (L2) and the tenant tag (the component's own fingerprint), which
    is the unit the frame is promised and returned in (§15.8 判断点 2).  A component over the lease
    ceiling is not refused: it runs in 128 MiB streaming, because a wider ask is answered with a
    narrower window rather than a refusal (`l2_bank_class.hpp:152`)."""
    threshold = float(decision.get("threshold") or DEFAULT_UPSTREAM_THRESHOLD)
    branch = decision.get("branch")
    actions = []
    for row in topo_order(graph):
        node_id = str(row.get("id"))
        fp = str(row.get("fingerprint"))
        st = states.get(_short(fp)) or {}
        need_banks = int(st.get("units_total") or 0)
        want = min(need_banks, int(lease_banks))
        complete = st.get("state") == _STATE_COMPLETE
        usable = complete or float(st.get("progress_pct") or 0.0) >= threshold
        entry = {"id": node_id, "fingerprint": fp, "max_tier": MAX_TIER,
                 "tenant": _short(fp), "state": st.get("state"), "progress_pct": st.get("progress_pct"),
                 "cluster": str(st.get("cluster") or ""), "artifact": str(st.get("artifact") or ""),
                 "units_total": need_banks, "units_done": st.get("units_done")}
        if branch == "all_complete":
            entry.update({"frame": "l3_seats", "lease": None, "distill": None,
                          "execution_class": "after_decode",
                          "note": "naturalized already: nothing to borrow, nothing to distill"})
        elif branch == "upstream_complete":
            if complete:
                entry.update({"frame": "l3_to_l2", "lease": None, "distill": None,
                              "execution_class": "after_decode",
                              "ceiling_note": "promote to L2 and no higher"})
            else:
                entry.update({"frame": ("lease_then_l2" if want else "stream_only"),
                              "lease": ({"demote_mib": want * (l7_artifact.BANK_BYTES // (1024 * 1024)),
                                         "tenant": _short(fp)} if want else None),
                              "distill": {"units_from": int(st.get("units_done") or 0),
                                          "units_total": need_banks},
                              "execution_class": "after_decode",
                              "note": "distil the downstream after its frame is returned"})
        else:
            is_upstream = node_id in (decision.get("upstream") or [])
            if is_upstream and not usable:
                entry.update({"frame": "isolated_co_run",
                              "lease": ({"demote_mib": want * (l7_artifact.BANK_BYTES // (1024 * 1024)),
                                         "tenant": _short(fp)} if want else None),
                              "distill": {"units_from": int(st.get("units_done") or 0),
                                          "units_total": need_banks},
                              "execution_class": "co_run",
                              "note": "beside the decode; without a frame it answers stream_only"})
            elif complete:
                entry.update({"frame": "l3_to_l2", "lease": None, "distill": None,
                              "execution_class": "after_decode",
                              "ceiling_note": "promote to L2 and no higher"})
            else:
                entry.update({"frame": ("lease_then_l2" if want else "stream_only"),
                              "lease": ({"demote_mib": want * (l7_artifact.BANK_BYTES // (1024 * 1024)),
                                         "tenant": _short(fp)} if want else None),
                              "distill": {"units_from": int(st.get("units_done") or 0),
                                          "units_total": need_banks},
                              "execution_class": "after_decode",
                              "note": "distil the downstream after the decode settles"})
        actions.append(entry)
    return actions


def forced_ledger_writes(actions):
    """The count of L1 forced seats this plan asks for -- which has to stay zero (design 15.4)."""
    hits = []
    for row in actions:
        blob = json.dumps(row, sort_keys=True)
        if '"forced"' in blob or "seat_hint" in blob or '"L1"' in blob:
            hits.append(row.get("id"))
    return hits


# ---------------------------------------------------------------- the frame handshake

class NoEngineClient(object):
    """No engine is listening: every frame is refused, and a refusal is an answer, not a failure."""

    def __init__(self, ok=False, why="no engine was named for this run"):
        self.ok = bool(ok)
        self.why = why
        self.calls = []

    def demote(self, tenant, target_free_mib):
        self.calls.append({"verb": "L2DEMOTE", "tenant": tenant, "target_free_mib": int(target_free_mib)})
        return {"ok": self.ok, "why": "" if self.ok else self.why}

    def promote(self, tenant, restore_mib):
        self.calls.append({"verb": "L2PROMOTE", "tenant": tenant, "restore_mib": int(restore_mib)})
        return {"ok": self.ok, "why": "" if self.ok else self.why}


class CommandClient(object):
    """The runner's handshake: one command line per verb, with the tenant and the number as argv.

    ``--lease-cmd`` is a template holding ``{verb}``, ``{tenant}``, ``{mib}``; the answer is one JSON
    object with ``ok`` and, when the frame could not be given, ``why``.  The engine is never touched
    from here directly: this is the door ``sfnx.cpp:1365`` already answers on."""

    def __init__(self, template, timeout=60.0):
        self.template = str(template)
        self.timeout = float(timeout)
        self.calls = []

    def _ask(self, verb, tenant, mib):
        # replace, not str.format: the answer template carries JSON braces of its own
        cmd = (self.template.replace("{verb}", str(verb)).replace("{tenant}", str(tenant))
               .replace("{mib}", str(int(mib))))
        self.calls.append({"verb": verb, "tenant": str(tenant), "target_free_mib": int(mib),
                           "cmd": cmd[:400]})
        try:
            p = subprocess.run(cmd, shell=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                               timeout=self.timeout)
        except (OSError, subprocess.SubprocessError) as exc:
            return {"ok": False, "why": "%s could not run: %s" % (verb, exc.__class__.__name__)}
        out = p.stdout.decode("utf-8", "replace").strip().splitlines()
        try:
            doc = json.loads(out[-1]) if out else {}
        except ValueError:
            doc = {}
        if p.returncode != 0 and not doc:
            return {"ok": False, "why": "%s exited %d: %s"
                    % (verb, p.returncode, p.stderr.decode("utf-8", "replace").strip()[:200])}
        return {"ok": bool(doc.get("ok")), "why": str(doc.get("why") or "")}

    def demote(self, tenant, target_free_mib):
        return self._ask("L2DEMOTE", tenant, target_free_mib)

    def promote(self, tenant, restore_mib):
        return self._ask("L2PROMOTE", tenant, restore_mib)


def negotiate(client, action):
    """Ask for the frame, and answer what mode the component really runs in.

    ``ok=false`` is not an error: the component runs in 128 MiB streaming with the page cache dropped
    at every cut, which is the same thing the tier does when a window cannot be widened
    (`l2_banks.hpp:146-156`).  Nothing moves in that case, and the decode keeps running."""
    lease = (action or {}).get("lease")
    if not lease:
        return {"mode": ("l2_seats" if (action or {}).get("frame") in ("l3_seats", "l3_to_l2")
                         else "stream_only"), "asked": None, "demote": None, "promote": None}
    want = int(lease.get("demote_mib") or 0)
    got = client.demote(lease.get("tenant"), want) if want else {"ok": False, "why": "no room asked"}
    leased = "co_run_l2" if (action or {}).get("frame") == "isolated_co_run" else "l2_leased"
    answer = {"mode": leased if got.get("ok") else "stream_only",
              "asked": want, "demote": got, "promote": None,
              "fallback_reason": "" if got.get("ok") else (got.get("why") or "the frame was refused")}
    if got.get("ok"):
        back = client.promote(lease.get("tenant"), want)
        answer["promote"] = back
    return answer


# ---------------------------------------------------------------- streaming one component

def stream_component(artifact_path, comp_or_cluster, work_dir="", decode=False,
                     max_bytes=4 * 1024 ** 3, units_limit=0, windows=None, on_hot=None,
                     progress_hook=None):
    """Walk one component a bank at a time, dropping each run straight out of the page cache.

    ``windows`` is how the caller says "we are in the quiet window now": a callable asked before each
    unit that answers True to keep going.  ``on_hot`` is what a hot signal costs: the walk stops
    between units and the checkpoint names the cut it stopped at, so the next quiet window resumes
    from the same number.  Nothing is written to the artifact: the file is opened read-only and its
    inode, size and update time are re-read afterwards.
    """
    cluster = (comp_or_cluster.get("cluster") if isinstance(comp_or_cluster, dict)
               else str(comp_or_cluster or "")) or None
    fingerprint = (comp_or_cluster.get("fingerprint") if isinstance(comp_or_cluster, dict)
                   else None) or ""
    table = unit_table(artifact_path, cluster)
    if fingerprint:
        table["fingerprint"] = fingerprint
    else:
        # a component walked by cluster alone still has one name to resume under, or the second walk
        # would start from zero and read the platter twice
        fingerprint = checkpoint_name(artifact_path, cluster, table["bytes"])
    already = int((read_checkpoint(work_dir, fingerprint) or {}).get("units_done") or 0) if work_dir else 0
    art = l7_artifact.ArtifactFile(artifact_path, max_read_bytes=max_bytes)
    before = os.stat(artifact_path)
    started = time.time()
    read_units, bytes_read, reads, drops, drop_bytes = 0, 0, 0, 0, 0
    stopped_at, why_stopped = None, ""
    try:
        for index, unit in enumerate(table["units"]):
            if index < already:
                continue
            if units_limit and read_units >= int(units_limit):
                stopped_at, why_stopped = index, "the run's unit limit was reached"
                break
            if windows is not None and not windows(index):
                stopped_at, why_stopped = index, "the window closed (hot)"
                break
            for piece in unit:
                buf = art.read_at(piece["off"], piece["bytes"])
                bytes_read += len(buf)
                reads += len(l7_artifact.slice_ranges(piece["off"], piece["bytes"]))
                drops += 1
                drop_bytes += len(buf)
                if decode:
                    values = l7_artifact.decode(
                        piece["dtype"], buf,
                        len(buf) // l7_artifact.INDEX_TYPES[str(piece["dtype"])][1])
                    if not l7_artifact.is_finite(values):
                        raise IOError("%s decoded with a NaN or an infinity at unit %d"
                                      % (piece["name"], index))
            read_units += 1
            if progress_hook:
                progress_hook(index + 1, len(table["units"]))
            if on_hot is not None and on_hot():
                stopped_at, why_stopped = index + 1, "hot signal between units"
                break
        done = already + read_units
    finally:
        after = os.stat(artifact_path)
        facts = art.facts()
        art.close()
    answer = {"ok": True, "artifact": os.path.abspath(artifact_path), "cluster": cluster or "(all)",
              "fingerprint": fingerprint,
              "unit_bytes": table["unit_bytes"], "units_total": table["units_total"],
              "units_done": done, "units_read_this_run": read_units,
              "resumed_from": already, "stopped_at": stopped_at, "why_stopped": why_stopped,
              "bytes": table["bytes"], "bytes_read": bytes_read, "read_calls": reads,
              "read_calls_planned": table["read_calls"],
              "dropped_calls": drops, "dropped_bytes": drop_bytes,
              "tensors": table["tensors"], "tensors_wider_than_a_unit": table["tensors_wider_than_a_unit"],
              "undecodable_dtypes": table["undecodable_dtypes"],
              "decoded": bool(decode), "elapsed_s": round(time.time() - started, 3),
              "inode_unchanged": before.st_ino == after.st_ino,
              "size_unchanged": before.st_size == after.st_size,
              "mtime_unchanged": int(before.st_mtime) == int(after.st_mtime),
              "artifact_read_bytes": facts["read_bytes"], "max_tier": MAX_TIER}
    if work_dir:
        doc = {"fingerprint": answer["fingerprint"], "cluster": answer["cluster"],
               "artifact": answer["artifact"], "unit_bytes": answer["unit_bytes"],
               "units_total": answer["units_total"], "units_done": answer["units_done"],
               "bytes_read": answer["bytes_read"], "dropped_bytes": answer["dropped_bytes"],
               "read_calls": answer["read_calls"], "stopped_at": answer["stopped_at"],
               "why_stopped": answer["why_stopped"], "max_tier": MAX_TIER}
        previous = read_checkpoint(work_dir, answer["fingerprint"]) or {}
        doc["crystals_sealed"] = int(previous.get("crystals_sealed") or 0)
        write_checkpoint(work_dir, doc)
    return answer


# ---------------------------------------------------------------- the run

def run_bundle(doc, work_dir, graph=None, states=None, threshold=DEFAULT_UPSTREAM_THRESHOLD,
               client=None, distill_cmd=None, crystals=None, dry_run=True, log=None,
               artifacts=()):
    """Graph -> states -> branch -> per-component frame and distillation, in one report."""
    graph = graph or default_graph(doc)
    ok, why = validate_graph(graph, doc)
    if not ok:
        raise IOError("the stage graph does not hold: %s" % why)
    states = states if states is not None else states_for(
        doc, work_dir, crystals, artifact_paths(doc, artifacts))
    decision = choose_branch(graph, states, threshold)
    actions = plan_actions(graph, states, decision)
    client = client or NoEngineClient()
    forced = forced_ledger_writes(actions)
    report = {"ok": True, "stage": "planned", "work_dir": work_dir,
              "bundle_fingerprint": str((doc.get("bundle") or {}).get("bundle_fingerprint") or ""),
              "components": len(components(doc)), "solved_by": graph.get("solved_by"),
              "branch": decision["branch"], "branch_why": decision["why"],
              "threshold": float(threshold), "max_tier": MAX_TIER,
              "forced_ledger_writes": len(forced), "forced_ids": forced,
              "actions": actions, "handshakes": [], "distill": [], "dry_run": bool(dry_run)}
    for action in actions:
        got = negotiate(client, action)
        report["handshakes"].append({"id": action["id"], "tenant": action["tenant"], **got})
        action["frame_mode"] = got["mode"]
        if action.get("distill") and not got.get("promote") and got.get("mode") == "l2_leased":
            action["restore_pending"] = True
        if action.get("distill") and not dry_run and distill_cmd:
            argv = distill_cmd(action) if callable(distill_cmd) else list(distill_cmd)
            try:
                p = subprocess.run([str(x) for x in argv], stdout=subprocess.PIPE,
                                   stderr=subprocess.PIPE, timeout=1800)
            except (OSError, subprocess.SubprocessError) as exc:
                report["distill"].append({"id": action["id"], "ok": False,
                                          "why": "could not run: %s" % exc.__class__.__name__})
                report["ok"] = False
                continue
            out = p.stdout.decode("utf-8", "replace").strip().splitlines()
            try:
                answer = json.loads(out[-1]) if out else {}
            except ValueError:
                answer = {}
            good = p.returncode == 0 and bool(answer.get("ok"))
            report["distill"].append({"id": action["id"], "ok": good, "rc": p.returncode,
                                      "stage": answer.get("stage"),
                                      "why": "" if good else (answer.get("errors") or
                                                              p.stderr.decode("utf-8", "replace")[:200])})
            if not good:
                report["ok"] = False
        elif action.get("distill") and dry_run:
            report["distill"].append({"id": action["id"], "ok": True, "stage": "planned",
                                      "units_from": action["distill"]["units_from"],
                                      "units_total": action["distill"]["units_total"]})
    report["handshake_calls"] = len(getattr(client, "calls", []))
    return report


def share_report(docs):
    """Which components two or more bundles already agree about -- and what that saves."""
    per = {}
    for doc in docs:
        label = str((doc.get("bundle") or {}).get("bundle_fingerprint") or "?")
        for comp in components(doc):
            per.setdefault(comp["fingerprint"], {"bytes": comp["bytes"], "banks": comp["banks"],
                                                 "cluster": comp["cluster"], "bundles": []})["bundles"].append(label)
    shared = dict((fp, cell) for fp, cell in per.items() if len(set(cell["bundles"])) > 1)
    saved_bytes = sum(int(cell["bytes"]) for fp, cell in shared.items()
                      if len(set(cell["bundles"])) > 1)
    return {"bundles": len(docs), "components": len(per), "shared_components": len(shared),
            "shared": dict(sorted(shared.items())), "bytes_shared": int(saved_bytes),
            "note": "a shared component is synthesized once, distilled once, and read by name after that"}


# ---------------------------------------------------------------- the command line

def _print(doc_obj, want_json=True):
    print(json.dumps(doc_obj, sort_keys=True, indent=1 if want_json else None))


def main(argv=None):
    ap = argparse.ArgumentParser(description="one external capability, naturalized a component at a time")
    sub = ap.add_subparsers(dest="cmd")

    def common(p):
        p.add_argument("--bundle", action="append", default=[], metavar="FILE_OR_FILE",
                       help="a bundle document, or one file to bundle")
        p.add_argument("--artifact", action="append", default=[], metavar="PATH",
                       help="the files this bundle was made from, so a component can be tied to one")
        p.add_argument("--work-dir", default="", help="where checkpoints and the plan live")
        p.add_argument("--json", action="store_true", help="indent the JSON")

    g = sub.add_parser("graph", help="the stage graph (mechanical, or solved by a bridge)")
    common(g)
    g.add_argument("--bridge", default="", help="a verified bridge that answers stage_graph")
    g.add_argument("--hint-mother", default="", help="the mother hint the bridge is solved against")
    g.add_argument("--out", default="", help="write the graph here")

    s = sub.add_parser("status", help="per-component state and progress")
    common(s)

    p = sub.add_parser("plan", help="the branch decision and the per-component actions")
    common(p)
    p.add_argument("--threshold", type=float, default=DEFAULT_UPSTREAM_THRESHOLD)
    p.add_argument("--lease-banks", type=int, default=DEFAULT_LEASE_BANKS)
    p.add_argument("--bridge", default="", help="solve the graph with this bridge first")
    p.add_argument("--hint-mother", default="", help="the mother hint the bridge is solved against")

    st = sub.add_parser("stream", help="walk one component a 128 MiB unit at a time")
    st.add_argument("--artifact", required=True)
    st.add_argument("--cluster", default="", help="the component to walk (default: the whole file)")
    st.add_argument("--fingerprint", default="", help="the component fingerprint, for the checkpoint")
    st.add_argument("--work-dir", default="")
    st.add_argument("--unit-bytes", type=int, default=l7_artifact.BANK_BYTES)
    st.add_argument("--units", type=int, default=0, help="stop after this many units (0: all)")
    st.add_argument("--max-read-bytes", type=int, default=4 * 1024 ** 3)
    st.add_argument("--decode", action="store_true", help="decode each run (refuses an unknown dtype)")
    st.add_argument("--limit", type=int, default=0, help="alias of --units")
    st.add_argument("--json", action="store_true")
    st.add_argument("--out", default="")

    r = sub.add_parser("run", help="graph -> state -> branch -> frame -> distill")
    common(r)
    r.add_argument("--threshold", type=float, default=DEFAULT_UPSTREAM_THRESHOLD)
    r.add_argument("--lease-banks", type=int, default=DEFAULT_LEASE_BANKS)
    r.add_argument("--bridge", default="", help="solve the graph with this bridge first")
    r.add_argument("--hint-mother", default="", help="the mother hint the bridge is solved against")
    r.add_argument("--lease-cmd", default="", help="a {verb} {tenant} {mib} template for the frame")
    r.add_argument("--engine-ok", action="store_true",
                   help="with no --lease-cmd, answer every frame request with ok (a desk run)")
    r.add_argument("--distill-cmd", default="",
                   help="a command template holding {fingerprint} {cluster} {artifact} {action} for one "
                        "component; a component with no named file is skipped, not guessed")
    r.add_argument("--dry-run", action="store_true", help="plan and handshake only, write no banks")

    sh = sub.add_parser("share", help="what two or more bundles already agree about")
    sh.add_argument("--bundle", action="append", default=[], required=True)
    sh.add_argument("--json", action="store_true")

    v = sub.add_parser("version", help="the contract numbers")
    v.add_argument("--json", action="store_true")

    if not argv:
        argv = sys.argv[1:]
    if not argv:
        argv = ["version"]
    a = ap.parse_args(argv)

    if a.cmd in (None, "version"):
        _print({"bundle_schema_version": GRAPH_SCHEMA_VERSION, "unit_bytes": l7_artifact.BANK_BYTES,
                "branches": list(BRANCHES), "execution_classes": list(EXEC_CLASSES),
                "max_tier": MAX_TIER, "tiers": list(TIERS),
                "upstream_threshold_default": DEFAULT_UPSTREAM_THRESHOLD,
                "lease_banks_default": DEFAULT_LEASE_BANKS,
                "checkpoint_suffix": CHECKPOINT_SUFFIX,
                "framings": [l7_artifact.CONTAINER_GGUF, l7_artifact.CONTAINER_INDEX]}, a.json)
        return 0

    if a.cmd == "share":
        docs = [load_bundle(spec) for spec in a.bundle]
        answer = share_report(docs)
        _print(answer, True)
        return 0

    if a.cmd == "stream":
        answer = stream_component(a.artifact, {"cluster": a.cluster, "fingerprint": a.fingerprint},
                                  work_dir=a.work_dir, decode=a.decode, max_bytes=a.max_read_bytes,
                                  units_limit=int(a.units or a.limit or 0))
        blob = json.dumps(answer, sort_keys=True, indent=1 if a.json else None)
        if a.out:
            with open(a.out, "w", encoding="utf-8") as fh:
                fh.write(blob + "\n")
        print(blob)
        return 0 if answer["inode_unchanged"] and answer["size_unchanged"] else 3

    if not a.bundle:
        ap.error("%s needs --bundle" % a.cmd)
    doc = load_bundle(a.bundle[0])

    bridge = None
    if getattr(a, "bridge", ""):
        sys.path.insert(0, os.path.dirname(os.path.abspath(a.bridge)))
        import importlib.util
        spec = importlib.util.spec_from_file_location("l7_bridge", a.bridge)
        bridge = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(bridge)
    mother_hint = {}
    if getattr(a, "hint_mother", ""):
        with open(a.hint_mother, encoding="utf-8") as fh:
            mother_hint = json.load(fh)

    if a.cmd == "graph":
        graph = graph_from_bridge(bridge, mother_hint, doc)
        blob = json.dumps(graph, sort_keys=True, indent=1 if a.json else None)
        if a.out:
            with open(a.out, "w", encoding="utf-8") as fh:
                fh.write(blob + "\n")
        print(blob)
        return 0

    graph = graph_from_bridge(bridge, mother_hint, doc) if getattr(a, "bridge", "") else default_graph(doc)
    crystals = []
    if a.work_dir and os.path.isdir(a.work_dir):
        for leaf in sorted(os.listdir(a.work_dir)):
            if leaf.endswith(".bank128"):
                crystals.append(leaf)
    paths = artifact_paths(doc, getattr(a, "artifact", []))
    states = states_for(doc, a.work_dir, crystals, paths)

    if a.cmd == "status":
        answer = {"bundle_fingerprint": str((doc.get("bundle") or {}).get("bundle_fingerprint") or ""),
                  "components": components_count(doc), "states": states}
        _print(answer, True)
        return 0

    decision = choose_branch(graph, states, a.threshold)
    actions = plan_actions(graph, states, decision, a.lease_banks)

    if a.cmd == "plan":
        answer = {"bundle_fingerprint": str((doc.get("bundle") or {}).get("bundle_fingerprint") or ""),
                  "solved_by": graph.get("solved_by"), "decision": decision, "actions": actions,
                  "max_tier": MAX_TIER, "forced_ledger_writes": forced_ledger_writes(actions)}
        blob = json.dumps(answer, sort_keys=True, indent=1 if a.json else None)
        if a.work_dir:
            os.makedirs(a.work_dir, exist_ok=True)
            with open(os.path.join(a.work_dir, PLAN_NAME), "w", encoding="utf-8") as fh:
                fh.write(blob + "\n")
        print(blob)
        return 0

    client = (CommandClient(a.lease_cmd) if a.lease_cmd
              else NoEngineClient(ok=bool(a.engine_ok)))
    distill_cmd = None
    if a.distill_cmd:
        def distill_cmd(action, template=a.distill_cmd):
            filled = (template.replace("{fingerprint}", action["fingerprint"])
                      .replace("{cluster}", action.get("cluster") or "")
                      .replace("{artifact}", action.get("artifact") or "")
                      .replace("{action}", action.get("frame_mode") or ""))
            return filled.split()
    answer = run_bundle(doc, a.work_dir, graph=graph, states=states, threshold=a.threshold,
                        client=client, distill_cmd=distill_cmd, crystals=crystals,
                        dry_run=bool(a.dry_run) or not a.distill_cmd,
                        artifacts=getattr(a, "artifact", []))
    if a.work_dir:
        os.makedirs(a.work_dir, exist_ok=True)
        with open(os.path.join(a.work_dir, PLAN_NAME), "w", encoding="utf-8") as fh:
            json.dump(answer, fh, sort_keys=True, indent=1)
            fh.write("\n")
    _print(answer, True)
    return 0 if answer["ok"] and not answer["forced_ledger_writes"] else 1


def components_count(doc):
    return len(components(doc))


if __name__ == "__main__":
    sys.exit(main())
