#!/usr/bin/env python3
"""Step 8z Phase O3-B: a guest expert in the mother ship's shape, or a refusal that says which number was wrong.

A DeepSeek routed expert is ``5120 -> 2304 -> 5120`` and the mother ship's CoW shelf takes ``2560 -> 640 -> 2560``
(`tools/l3_cow_pack.py:75 MOTHER_SHIP`), so its bytes cannot be baked until somebody has changed their shape.  This
module is that somebody, and it is deliberately algebra and geometry rather than a DeepSeek driver: an Illustrious
fork, a DeepSeek slice and any future teacher all arrive as three float32 matrices, and all three leave at the
anchor's width or not at all.

**The folding is done on the weights, not on the activations.**  With an input embedding ``P`` and an output
projection ``Q`` (``ggml`` convention: a matrix is ``(out_features, in_features)``, rows are outputs):

    W'_gate = W_gate @ P        (src_ff, src_embd) @ (src_embd, anchor_dim)  -> (src_ff, anchor_dim)
    W'_up   = W_up   @ P
    W'_down = Q @ W_down        (anchor_dim, src_dn_out) @ (src_dn_out, src_ff) -> (anchor_dim, src_ff)

so a mother-ship activation walking through ``W'`` is the guest's SwiGLU evaluated on an embedded input and read back
through ``Q``.  With no taps to fit against, ``P`` and ``Q`` are the truncated identity -- the leading ``anchor_dim``
guest dimensions, which is what a reader means by "take the front of the width" and is exactly a slice, so the cost
of the no-tap path is one matrix multiply and nothing else.  With taps (the hidden states both models were shown),
``P`` and ``Q`` are ridge regressions between the two sets of states, which is the least-assumption fit available:
``P`` is whatever makes the anchor's pre-FF states predict the guest's, and ``Q`` whatever makes the anchor's
post-FF states.

**The FF width is a SwiGLU channel, so it moves as one channel.**  ``gate``'s row ``c``, ``up``'s row ``c`` and
``down``'s column ``c`` are the same neuron: SiLU is applied per row of ``gate`` and multiplied into ``up`` before
``down`` reads it, so a selection that moved one of the three on its own would mix one neuron's gate with another's
value and the result would be a matrix of the right shape and no meaning.  One index therefore moves all three, and
a shortage is zero padding (a zero channel contributes nothing) rather than a resize.

**Nothing is written to the engine from here.**  The guard is `check_anchor_geometry`: positive integer dimensions
that match the anchor exactly, every value finite, and no zero collapse.  `tools/../xmoe_rw/src/xmoe_rw/
fork_swiglu_bridge.py:1051 check_anchor_geometry` is the same rule on the guest side of this pipeline; a DeepSeek
slice that arrives at the packer without passing it here is a slice that silently changed width.
"""

from __future__ import annotations

import os
import sys
from typing import Any, Optional, Sequence

import numpy as np

# the mother ship's own expert geometry; the packer is the authority and is asked, not assumed
try:
    from tools.l3_cow_pack import MOTHER_SHIP as _PACKER_ANCHOR          # when imported as a package
except ImportError:                                                      # a script run from out/Strata
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    try:
        from l3_cow_pack import MOTHER_SHIP as _PACKER_ANCHOR            # type: ignore
    except ImportError:
        _PACKER_ANCHOR = {"gu_in": 2560, "ff_width": 640, "dn_out": 2560}

ANCHOR = {"anchor_dim": int(_PACKER_ANCHOR["gu_in"]), "anchor_ff": int(_PACKER_ANCHOR["ff_width"]),
          "dn_out": int(_PACKER_ANCHOR["dn_out"])}

#: what a tap window has to hold before a projection can be fitted from it: two float32 matrices, one per side.
TAP_KEYS = ("src_pre", "anchor_pre", "src_post", "anchor_post")


class SwiGluError(RuntimeError):
    """A refusal that changed nothing: the shapes, the numbers, or the taps were not what the fold needs."""


# ------------------------------------------------------------------ the guard (fail closed, and say which number)
def _matrix(value: Any, shape: Sequence[int], what: str) -> np.ndarray:
    arr = np.asarray(value, dtype=np.float32)
    want = tuple(int(s) for s in shape)
    if arr.ndim != len(want) or tuple(arr.shape) != want:
        raise SwiGluError("%s is %s, and this fold needs %s" % (what, tuple(arr.shape), want))
    return arr


def check_anchor_geometry(gate: Any, up: Any, down: Any, *, anchor_dim: int, anchor_ff: int,
                          padding_rows: int = 0) -> dict:
    """The three matrices as the shelf wants them, or a `SwiGluError` naming the number that is wrong.

    ``gate`` / ``up`` are ``(anchor_ff, anchor_dim)`` and ``down`` is ``(anchor_dim, anchor_ff)`` -- the shapes
    `tools/l3_cow_pack.py:231 pack()` asks for, which is the only shape the engine's CoW row can hold.  A dimension
    has to be a positive integer, every value finite (a NaN reaching the packer is a NaN landing on a live expert
    row), and the matrices must not have collapsed to zero.  ``padding_rows`` rows at the END of the FF axis may be
    zero, because that is what a short guest leaves behind; a zero row anywhere else was selected, and a selected
    channel that carries nothing means the guest had nothing to give.
    """
    anchor_dim, anchor_ff, padding = int(anchor_dim), int(anchor_ff), int(padding_rows)
    for name, value in (("anchor_dim", anchor_dim), ("anchor_ff", anchor_ff)):
        if value <= 0:
            raise SwiGluError("%s is %d, and an expert row is not %d wide" % (name, value, value))
    if not 0 <= padding <= anchor_ff:
        raise SwiGluError("padding_rows is %d, which is not between 0 and anchor_ff=%d" % (padding, anchor_ff))
    g = _matrix(gate, (anchor_ff, anchor_dim), "gate")
    u = _matrix(up, (anchor_ff, anchor_dim), "up")
    d = _matrix(down, (anchor_dim, anchor_ff), "down")
    out = {"anchor_dim": anchor_dim, "anchor_ff": anchor_ff, "padding_rows": padding,
           "shapes": {"gate": list(g.shape), "up": list(u.shape), "down": list(d.shape)}}
    for name, arr in (("gate", g), ("up", u), ("down", d)):
        bad = int(np.count_nonzero(~np.isfinite(arr)))
        if bad:
            raise SwiGluError("%s carries %d values that are not finite (NaN or inf); the fold would bake them into "
                              "an expert row that the engine reads on the next token" % (name, bad))
        fro = float(np.linalg.norm(arr))
        if not fro > 0.0:
            raise SwiGluError("%s is all zeros: the fold answered a shape, not a teacher" % name)
        out["%s_frobenius" % name] = round(fro, 6)
        out["%s_absmax" % name] = round(float(np.max(np.abs(arr))), 8)
    live = anchor_ff - padding
    out["live_rows"] = int(live)
    for name, arr in (("gate", g), ("up", u)):
        rows = np.abs(arr[:live]).sum(axis=1) if live > 0 else np.zeros(0, dtype=np.float32)
        dead = int(np.count_nonzero(rows == 0.0))
        if dead:
            raise SwiGluError("%s has %d of its %d selected rows at exactly zero: those channels' energy lives in "
                              "guest dimensions the projection dropped, so the fold kept a channel's id and lost its "
                              "contribution (a wider --anchor-dim, or --projection taps, is the answer)" % (name, dead, live))
    cols = np.abs(d[:, :live]).sum(axis=0) if live > 0 else np.zeros(0, dtype=np.float32)
    dead_cols = int(np.count_nonzero(cols == 0.0))
    if dead_cols:
        raise SwiGluError("down has %d of its %d selected columns at exactly zero, where gate and up kept them: the "
                          "three matrices did not move on one index" % (dead_cols, live))
    out["ok"] = True
    return out


# ------------------------------------------------------------------ the two projections
def _ridge_fit(basis: Any, target: Any, ridge: float, what: str) -> np.ndarray:
    """`basis @ X ~= target`, ridge-stabilised, and every non-finite answer is a refusal."""
    B = np.asarray(basis, dtype=np.float32)
    A = np.asarray(target, dtype=np.float32)
    if B.ndim != 2 or A.ndim != 2 or B.shape[0] != A.shape[0]:
        raise SwiGluError("%s: %d tap rows on one side and %d on the other" % (what, B.shape[0], A.shape[0]))
    if B.shape[0] < B.shape[1]:
        raise SwiGluError("%s: %d tap rows cannot fit %d columns; the fit would answer whatever it liked"
                          % (what, B.shape[0], B.shape[1]))
    if not np.all(np.isfinite(B)) or not np.all(np.isfinite(A)):
        raise SwiGluError("%s: a tap state is not finite, so the projection fitted to it is not either" % what)
    kick = float(ridge)
    if kick > 0.0:
        B = np.vstack([B, np.sqrt(kick) * np.eye(B.shape[1], dtype=np.float32)])
        A = np.vstack([A, np.zeros((B.shape[1], A.shape[1]), dtype=np.float32)])
    X, _, rank, _ = np.linalg.lstsq(B, A, rcond=None)
    if rank < B.shape[1]:
        raise SwiGluError("%s: the tap states are rank %d across %d columns, so the projection is not determined "
                          "and would bake an arbitrary width" % (what, int(rank), B.shape[1]))
    if not np.all(np.isfinite(X)):
        raise SwiGluError("%s: the fit answered values that are not finite" % what)
    return np.asarray(X, dtype=np.float32)


def fit_projections(*, src_embd: int, src_dn_out: int, anchor_dim: int, taps: Optional[dict] = None,
                    ridge: float = 1e-3) -> tuple:
    """``(P, Q, facts)``: P embeds an anchor activation into the guest's input width, Q reads the guest's output back.

    No taps means the truncated identity, which keeps the leading ``anchor_dim`` guest dimensions and costs one
    slice each.  Taps are four float32 state matrices that both models were shown through -- ``src_pre``
    ``(T, src_embd)`` against ``anchor_pre`` ``(T, anchor_dim)`` for the input side, ``src_post`` ``(T, src_dn_out)``
    against ``anchor_post`` ``(T, anchor_dim)`` for the output side -- and each side is a ridge least squares fit.
    """
    src_embd, src_dn_out, anchor_dim = int(src_embd), int(src_dn_out), int(anchor_dim)
    for name, value in (("src_embd", src_embd), ("src_dn_out", src_dn_out), ("anchor_dim", anchor_dim)):
        if value <= 0:
            raise SwiGluError("%s is %d, which is not a width" % (name, value))
    if taps is None:
        keep = min(src_embd, anchor_dim)
        P = np.zeros((src_embd, anchor_dim), dtype=np.float32)
        Q = np.zeros((anchor_dim, src_dn_out), dtype=np.float32)
        head = np.eye(keep, dtype=np.float32)
        P[:keep, :keep] = head
        Q[:keep, :keep] = head
        return P, Q, {"mode": "truncated_identity", "keep_dims": int(keep), "src_embd": src_embd,
                      "src_dn_out": src_dn_out, "anchor_dim": anchor_dim, "ridge": None,
                      "note": "no tap states were offered, so the fold keeps the leading %d guest dimensions" % keep}
    for key in TAP_KEYS:
        if taps.get(key) is None:
            raise SwiGluError("a tap fit needs all four of %s; %s is missing" % (list(TAP_KEYS), key))
    want = {"src_pre": (None, src_embd), "anchor_pre": (None, anchor_dim),
            "src_post": (None, src_dn_out), "anchor_post": (None, anchor_dim)}
    for key, (_, cols) in want.items():
        arr = np.asarray(taps[key], dtype=np.float32)
        if arr.ndim != 2 or arr.shape[1] != cols:
            raise SwiGluError("tap %s is %s and has to be (T, %d) for this geometry" % (key, arr.shape, cols))
    rows = {key: int(np.asarray(taps[key]).shape[0]) for key in TAP_KEYS}
    if len(set(rows.values())) != 1:
        raise SwiGluError("the tap window is %s rows on one side and %s on the other: the same states have to be "
                          "shown to both models" % (sorted(set(rows.values()))[0], sorted(set(rows.values()))[-1]))
    X_pre = _ridge_fit(taps["anchor_pre"], taps["src_pre"], ridge, "input projection")     # (anchor_dim, src_embd)
    X_post = _ridge_fit(taps["src_post"], taps["anchor_post"], ridge, "output projection")  # (src_dn_out, anchor_dim)
    P = np.ascontiguousarray(X_pre.T, dtype=np.float32)     # (src_embd, anchor_dim)
    Q = np.ascontiguousarray(X_post.T, dtype=np.float32)    # (anchor_dim, src_dn_out)
    return P, Q, {"mode": "ridge_taps", "tap_rows": rows[TAP_KEYS[0]], "ridge": float(ridge),
                  "src_embd": src_embd, "src_dn_out": src_dn_out, "anchor_dim": anchor_dim,
                  "input_fit_residual": float(np.linalg.norm(np.asarray(taps["anchor_pre"], dtype=np.float32)
                                                             @ X_pre - np.asarray(taps["src_pre"], dtype=np.float32))),
                  "output_fit_residual": float(np.linalg.norm(np.asarray(taps["src_post"], dtype=np.float32)
                                                              @ X_post - np.asarray(taps["anchor_post"], dtype=np.float32)))}


# ------------------------------------------------------------------ the SwiGLU channel selection
def select_ff_channels(gate: Any, up: Any, down: Any, anchor_ff: int, activity: Any = None) -> tuple:
    """``(index, facts)``: the ``anchor_ff`` middle neurons worth keeping, as ONE index for all three matrices.

    A channel's worth is how much signal it carries: the energy of its ``gate`` and ``up`` rows, times the energy of
    its ``down`` column -- a channel with a loud middle and a silent exit reaches no residual, and the product says
    so.  ``activity`` (a per-channel float, e.g. how often a tap pass fired it) multiplies in when offered.  Ties
    break on the channel id, ascending, so the same bytes always answer the same index; the kept index list itself
    stays ascending, because the anchor's channel order is the guest's channel order and reordering rows without
    reordering anything else is a permutation nobody asked for.
    """
    g = np.asarray(gate, dtype=np.float32)
    u = np.asarray(up, dtype=np.float32)
    d = np.asarray(down, dtype=np.float32)
    anchor_ff = int(anchor_ff)
    if anchor_ff <= 0:
        raise SwiGluError("anchor_ff is %d" % anchor_ff)
    src_ff = int(g.shape[0])
    if u.shape[0] != src_ff or d.shape[1] != src_ff:
        raise SwiGluError("the FF axis is %d rows in gate, %d in up and %d columns in down; one SwiGLU channel is "
                          "one row of each, so they have to agree" % (src_ff, u.shape[0], d.shape[1]))
    for name, arr in (("gate", g), ("up", u), ("down", d)):
        if not np.all(np.isfinite(arr)):
            raise SwiGluError("%s carries %d values that are not finite, so no channel score can be trusted"
                              % (name, int(np.count_nonzero(~np.isfinite(arr)))))
    energy = np.sqrt((g * g).sum(axis=1) + (u * u).sum(axis=1)) * np.sqrt((d * d).sum(axis=0))
    weights = None
    if activity is not None:
        weights = np.asarray(activity, dtype=np.float32).reshape(-1)
        if weights.size != src_ff:
            raise SwiGluError("activity names %d channels and this guest has %d" % (weights.size, src_ff))
        if not np.all(np.isfinite(weights)) or np.any(weights < 0):
            raise SwiGluError("activity has to be finite and non-negative per channel")
        energy = energy * weights
    order = np.lexsort((np.arange(src_ff), -energy))
    if src_ff == anchor_ff:
        chosen = np.arange(src_ff)
    elif src_ff > anchor_ff:
        chosen = np.sort(order[:anchor_ff])
    else:
        chosen = np.arange(src_ff)
    padding = max(0, anchor_ff - src_ff)
    index = np.full(anchor_ff, -1, dtype=np.int64)
    index[:chosen.size] = chosen
    facts = {"src_ff": src_ff, "anchor_ff": anchor_ff, "kept": int(chosen.size), "padding_rows": int(padding),
             "mode": "truncate" if src_ff > anchor_ff else ("equal" if src_ff == anchor_ff else "zero_pad"),
             "score_min_kept": float(energy[chosen].min()) if chosen.size else 0.0,
             "score_max_dropped": float(energy[np.setdiff1d(np.arange(src_ff), chosen)].max())
             if chosen.size < src_ff else 0.0}
    if weights is not None:
        facts["activity_weighted"] = True
    return index, facts


# ------------------------------------------------------------------ the fold
def compress(gate: Any, up: Any, down: Any, *, anchor_dim: Optional[int] = None, anchor_ff: Optional[int] = None,
             dn_out: Optional[int] = None, taps: Optional[dict] = None, ridge: float = 1e-3,
             activity: Any = None) -> dict:
    """Three guest matrices in, the mother ship's three matrices out -- or a `SwiGluError` and nothing written.

    The order is deliberate: the FF channel index is applied while the matrices are still at the guest's input width
    (so a ``down`` never gets bigger than it arrived), the input projection then narrows the columns, and the output
    projection turns ``down`` into the anchor's residual width.  Every step is float32.
    """
    anchor_dim = ANCHOR["anchor_dim"] if anchor_dim is None else int(anchor_dim)
    anchor_ff = ANCHOR["anchor_ff"] if anchor_ff is None else int(anchor_ff)
    g = np.asarray(gate, dtype=np.float32)
    u = np.asarray(up, dtype=np.float32)
    d = np.asarray(down, dtype=np.float32)
    if g.ndim != 2:
        raise SwiGluError("gate is %s; one expert's gate is (ff_width, gu_in)" % (g.shape,))
    src_ff, src_embd = int(g.shape[0]), int(g.shape[1])
    if tuple(u.shape) != (src_ff, src_embd):
        raise SwiGluError("up is %s where gate is %s: a SwiGLU fork shares its input and its middle" %
                          (tuple(u.shape), (src_ff, src_embd)))
    if d.ndim != 2:
        raise SwiGluError("down is %s; one expert's down is (dn_out, ff_width)" % (d.shape,))
    src_dn_out, dn_ff = int(d.shape[0]), int(d.shape[1])
    if dn_ff != src_ff:
        raise SwiGluError("down is %s and reads %d FF channels, while gate and up have %d"
                          % (tuple(d.shape), dn_ff, src_ff))
    if dn_out is not None and int(dn_out) != src_dn_out:
        raise SwiGluError("the caller said dn_out=%d and the matrix is %d rows" % (int(dn_out), src_dn_out))

    index, sel = select_ff_channels(g, u, d, anchor_ff, activity=activity)
    P, Q, proj = fit_projections(src_embd=src_embd, src_dn_out=src_dn_out, anchor_dim=anchor_dim, taps=taps,
                                 ridge=ridge)
    out_g = np.zeros((anchor_ff, anchor_dim), dtype=np.float32)
    out_u = np.zeros((anchor_ff, anchor_dim), dtype=np.float32)
    out_d = np.zeros((anchor_dim, anchor_ff), dtype=np.float32)
    chosen = [int(one) for one in index[index >= 0]]
    if not chosen:
        raise SwiGluError("no FF channel survived the selection, so there is no expert to bake")
    rows = np.asarray(chosen, dtype=np.int64)
    cols = np.asarray(chosen, dtype=np.int64)
    picked_g = g[rows, :] @ P
    picked_u = u[rows, :] @ P
    if not (np.all(np.isfinite(picked_g)) and np.all(np.isfinite(picked_u))):
        raise SwiGluError("the input projection answered non-finite values: the guest's width times P is not a number")
    out_g[:rows.size] = picked_g
    out_u[:rows.size] = picked_u
    projected_d = Q @ d[:, cols]
    if not np.all(np.isfinite(projected_d)):
        raise SwiGluError("the output projection answered non-finite values")
    out_d[:, :cols.size] = projected_d
    # `chosen` is ascending, so the selected channels land in the anchor's first `len(chosen)` slots and the padding
    # is the tail. State that to the guard: a zero tail row is padding, a zero head row was a mistake.
    facts = check_anchor_geometry(out_g, out_u, out_d, anchor_dim=anchor_dim, anchor_ff=anchor_ff,
                                  padding_rows=int(sel["padding_rows"]))
    facts = {"step": "o3b.swiglu_project_compress", "src": {"gu_in": src_embd, "ff_width": src_ff,
                                                            "dn_out": src_dn_out}, "selection": sel,
             "projection": proj, **facts}
    return {"gate": out_g, "up": out_u, "down": out_d, "facts": facts}


def compress_expert(source: Any, layer: int, expert: int, *, anchor_dim: Optional[int] = None,
                    anchor_ff: Optional[int] = None, taps: Optional[dict] = None,
                    activity: Any = None) -> dict:
    """One `tools/gguf_expert_source.py` expert, read and folded.  The source stays open; the read is one expert."""
    got = source.read_expert(layer, expert)
    out = compress(got["gate"], got["up"], got["down"], anchor_dim=anchor_dim, anchor_ff=anchor_ff,
                   dn_out=got["dn_out"], taps=taps, activity=activity)
    out["facts"]["source"] = {"layer": int(layer), "expert": int(expert), "read_ms": round(float(got["ms"]), 3),
                              "reads": {tail.split(".")[0]: one for tail, one in got["reads"].items()}}
    return out


# ------------------------------------------------------------------ the CLI: one expert, folded, printed
def _cli(argv: Sequence[str]) -> int:
    import argparse
    ap = argparse.ArgumentParser(prog="tools/swiglu_project_compress.py",
                                 description="fold one routed expert into the mother ship's shape, read-only")
    ap.add_argument("--model", help="a GGUF shard to read the expert from (needs gguf_expert_source beside it)")
    ap.add_argument("--layer", type=int)
    ap.add_argument("--expert", type=int)
    ap.add_argument("--anchor-dim", dest="anchor_dim", type=int, default=ANCHOR["anchor_dim"])
    ap.add_argument("--anchor-ff", dest="anchor_ff", type=int, default=ANCHOR["anchor_ff"])
    ap.add_argument("--dump-dir", dest="dump_dir", help="write the three float32 matrices here (scratch the caller owns)")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args(list(argv))
    if args.model is None or args.layer is None or args.expert is None:
        raise SystemExit("--model, --layer and --expert go together")
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import gguf_expert_source as gs
    import time
    t0 = time.perf_counter()
    with gs.open_source(args.model) as source:
        out = compress_expert(source, args.layer, args.expert, anchor_dim=args.anchor_dim,
                              anchor_ff=args.anchor_ff)
    fold_ms = (time.perf_counter() - t0) * 1000.0
    facts = dict(out["facts"])
    facts["total_ms"] = round(fold_ms, 3)
    facts["dumped"] = {}
    if args.dump_dir:
        os.makedirs(args.dump_dir, exist_ok=True)
        for key in ("gate", "up", "down"):
            target = os.path.join(args.dump_dir, "layer%02d_expert%04d_%s_anchor_f32.bin"
                                  % (int(args.layer), int(args.expert), key))
            out[key].astype(np.float32).tofile(target)
            facts["dumped"][key] = {"path": target, "bytes": int(out[key].size) * 4}
    print(__import__("json").dumps(facts, ensure_ascii=False, indent=1, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(_cli(sys.argv[1:]))
