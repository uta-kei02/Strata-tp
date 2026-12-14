"""Four ways to fit a conditioning bridge inside one fixed wall-clock budget.

The 8002 box settled *what* a bridge has to reproduce and left *how fast* it can
be taught open.  Two different chapter prompts drew the same fixed sepia line
art while the scorecard read ``cos_cond 0.777`` / ``cos_pooled 0.99``: a real
teacher row carries a large component every prompt shares -- the BOS row, the
padding rows, a high-norm half of the feature axis -- so fitting only that
constant measures a healthy cosine and teaches the picture nothing.  Every
method here is therefore graded on ``delta_cos_*`` (the cosine of
``T - T_empty``), which is the part of the teacher tensor only the prompt
explains, and every fit answers the production gate through
``jit_synthesis.delta_gate_verdict``.

One interface -- ``fit(pairs, baseline, *, budget_s, device)`` and
``predict(hidden_pre, baseline)`` -- and four answers:

``residual_ridge``
    anchor on the encoder's own answer for the empty prompt and fit only the
    *difference*, in closed form: a dual-form ridge
    ``X^T (X X^T + lambda I)^-1 Y`` (the FAAST-shaped solve, because the number
    of remembered scenes is far smaller than the width of a teacher row), over a
    log grid of ``lambda`` with the grid point picked by leave-one-out error.
    Nothing iterative runs, so the budget it is handed stays mostly unspent.
``ridge_plus_residual_mlp``
    keep that closed form and put a zero-initialised two-layer residual MLP on
    top of it, trained with the production distill loss plus an in-batch
    contrastive term.  Zero init means step zero *is* the ridge, so the walk can
    only add what the closed form could not express.
``ridge_plus_fork_swiglu``
    the same residual with a SwiGLU feed-forward block (gate / up / down, down
    zero-initialised) instead of an MLP -- the shape a fork of ``l2_fork_pool``
    would eventually carry, measured side by side rather than assumed.
``current_bridge_baseline``
    the bridge this repository ships today -- the Perceiver conditioning bridge
    of ``interface_lora``, gated at ``alpha == 0`` -- trained by the production
    loss on the same pairs for the same budget, so "is the new idea better?" is
    answered against the thing it would replace and not against nothing.

Nothing here names a vessel or a modality: the tap width, the teacher's token
count and both output widths are read off the pairs handed in, taps of
``[D]`` / ``[1, D]`` / ``[T, D]`` / ``[B, T, D]`` all land on the same footing,
and the only numbers in this file are knobs the caller may override.  ``fit()``
returns inside ``budget_s`` whatever else is happening; a method that ran out of
room reports the fit it reached instead of overrunning the turn.
"""

from __future__ import annotations

import math
import time
import inspect
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import torch
import torch.nn as nn

from .fork_swiglu_bridge import (
    DEFAULT_OUTPUT_RANK_MAX,
    DEFAULT_RESIDUAL_EVAL_EVERY,
    DEFAULT_RESIDUAL_HIDDEN,
    DEFAULT_RESIDUAL_LR,
    DEFAULT_RESIDUAL_WEIGHT_DECAY,
    DEFAULT_RIDGE_LAMBDA_GRID,
    RESIDUAL_MLP,
    RESIDUAL_SWIGLU,
    block_output_basis,
    column_scale,
    feature_row,
    resample_tokens,
    residual_block,
    ridge_dirs,
    ridge_dual_solve,
    scale_output_basis,
    standardize,
)
from .interface_lora import SdxlCondBridge
from .jit_synthesis import (
    DEFAULT_DELTA_GATE_COS,
    DEFAULT_DISTILL_BALANCE_WEIGHT,
    DEFAULT_LR,
    DEFAULT_MAX_GRAD_NORM,
    DEFAULT_TEACHER_SAMPLE_MIN,
    ScenePair,
    clip_distill_loss,
    clip_grads_,
    delta_gate_verdict,
)

#: the seed every method draws from, so two runs of one bench agree
DEFAULT_SEED = 20261214

#: the step ceiling, the contrastive term, and how often a step is scored.  All
#: three are knobs, not measurements of any model: the ceiling exists so a small
#: box stays inside the budget it was promised even when a step is cheap, and the
#: cadence exists because reading a loss back to the host every step costs more
#: than the step does.  The lambda grid, the block width and its learning rate
#: are imported from ``fork_swiglu_bridge``, because that is the path these arms
#: exist to predict and one number for both keeps the comparison honest.
DEFAULT_RESIDUAL_STEPS = 4000
DEFAULT_CONTRAST_TEMPERATURE = 0.07
DEFAULT_CONTRAST_WEIGHT = 0.5

#: how many closed-form directions a residual block may look at.  The closed
#: form already answers from the span of the remembered taps, so a residual that
#: reads more of them than there are scenes buys nothing.
DEFAULT_BASIS_MAX = 64

#: how much of a budget the two anchored methods may spend on the closed form
#: before their residual starts; the solve itself is milliseconds.
DEFAULT_CLOSED_FORM_SHARE = 0.25

#: how the two anchored arms choose which weights to ship.  Reading one half of
#: the answer alone is how a run shipped a bridge that nailed ``cond`` and handed
#: ``pooled`` back at three quarters of what it had already reached: the picture is
#: drawn from both at once, so the pick is the weighted mean of the two honest
#: cosines, charged for whichever half sits below the floor.  A mean of two equal
#: weights cannot be won by trading one half away for the other.
DEFAULT_SELECT_COND_WEIGHT = 1.0
DEFAULT_SELECT_POOLED_WEIGHT = 1.0
#: the floor the softer half is asked for, and what a miss costs the mean.  Below
#: it a candidate pays, so a peak on one half with a hole on the other loses to a
#: run that carries both.
DEFAULT_SELECT_FLOOR = 0.6
DEFAULT_SELECT_FLOOR_PENALTY = 2.0

#: the shape of the fixture that stands in for a real teacher tensor when there is
#: no replay buffer on hand: one position worth ``bias_gain`` times the rest, a
#: shared padding tail, and a feature axis whose first half sits ``band_gain``
#: times the second.  These are the three measured properties of a real row that
#: let a bridge score ``cos_cond`` 0.777 while drawing nothing.
DEFAULT_FIXTURE_PAIRS = 6
DEFAULT_FIXTURE_D_IN = 64
DEFAULT_FIXTURE_TOKENS = 12
DEFAULT_FIXTURE_COND_DIM = 48
DEFAULT_FIXTURE_POOLED_DIM = 16
DEFAULT_FIXTURE_BIAS_GAIN = 7.0
DEFAULT_FIXTURE_BAND_GAIN = 1.5
DEFAULT_FIXTURE_PAD_TOKENS = 3
DEFAULT_FIXTURE_SIGNAL_GAIN = 0.35

METHOD_NAMES: tuple[str, ...] = (
    "residual_ridge",
    "ridge_plus_residual_mlp",
    "ridge_plus_fork_swiglu",
    "current_bridge_baseline",
)

_METRIC_KEYS = (
    "loss",
    "cos_cond",
    "cos_pooled",
    "delta_cos_cond",
    "delta_cos_pooled",
    "delta_rel_mse_cond",
    "loss_balance",
)


# --------------------------------------------------------------------------- #
# the empty-condition baseline T_empty
# --------------------------------------------------------------------------- #
@dataclass
class ConditionBaseline:
    """``T_empty`` -- what the teacher answers for the empty prompt.

    The distill loss, the ``delta_cos_*`` metrics and the gate want it; the two
    tensors are read straight out of the ``empty_baseline`` file, whose keys are
    ``cond`` and ``pooled``.  Either half may be absent, and a method with no
    baseline keeps the behaviour it had before the baseline existed: it fits and
    scores the raw row, and reports the delta metrics as ``None`` rather than
    inventing a zero that the loss would then call a measurement.
    """

    cond: torch.Tensor | None = None
    pooled: torch.Tensor | None = None

    @classmethod
    def from_mapping(cls, raw: Mapping[str, Any] | None) -> "ConditionBaseline":
        if not raw:
            return cls()
        cond = raw.get("cond")
        pooled = raw.get("pooled")
        return cls(
            cond=cond if isinstance(cond, torch.Tensor) else None,
            pooled=pooled if isinstance(pooled, torch.Tensor) else None,
        )

    @property
    def present(self) -> bool:
        return self.cond is not None or self.pooled is not None


# --------------------------------------------------------------------------- #
# shape plumbing: every width comes off the data
# --------------------------------------------------------------------------- #
def _sequence(tap: Any, *, name: str = "hidden_pre") -> torch.Tensor:
    """A tap, as ``[L, D]`` float32, whatever layout it arrived in."""
    tensor = tap if isinstance(tap, torch.Tensor) else torch.as_tensor(tap)
    if not torch.is_tensor(tensor) or tensor.numel() == 0:
        raise ValueError(f"{name} needs at least one value")
    tensor = tensor.detach().to(torch.float32).cpu().contiguous()
    if tensor.dim() == 1:
        return tensor.reshape(1, int(tensor.shape[0]))
    if tensor.dim() == 2:
        return tensor
    if int(tensor.shape[0]) != 1:
        raise ValueError(f"{name} carries {int(tensor.shape[0])} rows, this bench fits one at a time")
    return tensor.reshape(int(tensor.shape[1]), int(tensor.shape[-1]))


def _cond_matrix(raw: Any, n_tokens: int) -> torch.Tensor:
    """A teacher ``prompt_embeds`` row as ``[n_tokens, D]``."""
    if raw is None:
        raise ValueError("a training pair needs a conditioning target")
    tensor = raw if isinstance(raw, torch.Tensor) else torch.as_tensor(raw)
    tensor = tensor.detach().to(torch.float32).cpu()
    while tensor.dim() > 3:
        tensor = tensor.reshape(int(tensor.shape[0]), int(tensor.shape[1]), -1)
    if tensor.dim() == 2:
        tensor = tensor.unsqueeze(0)
    if int(tensor.shape[0]) != 1:
        raise ValueError(f"a conditioning target carries {int(tensor.shape[0])} rows, one is expected")
    if int(tensor.shape[1]) != n_tokens:
        tensor = resample_tokens(tensor.reshape(1, int(tensor.shape[1]), -1), n_tokens)
    return tensor.reshape(n_tokens, int(tensor.shape[-1]))


def _pooled_vector(raw: Any) -> torch.Tensor:
    """A teacher ``pooled`` row as ``[D]``."""
    if raw is None:
        raise ValueError("a training pair needs a pooled target")
    tensor = raw if isinstance(raw, torch.Tensor) else torch.as_tensor(raw)
    tensor = tensor.detach().to(torch.float32).cpu()
    return tensor.reshape(-1)


def read_geometry(pairs: Sequence[ScenePair]) -> dict[str, Any]:
    """The four numbers a method has to match, taken from the first pair."""
    if not pairs:
        raise ValueError("at least one training pair is needed")
    first = pairs[0]
    seq = _sequence(first.tap)
    cond = first.cond if isinstance(first.cond, torch.Tensor) else torch.as_tensor(first.cond)
    pooled = first.pooled if isinstance(first.pooled, torch.Tensor) else torch.as_tensor(first.pooled)
    cond3 = cond.reshape(1, -1, int(cond.shape[-1])) if cond.dim() >= 2 else cond.reshape(1, 1, -1)
    return {
        "d_in": int(seq.shape[-1]),
        "n_tokens": int(cond3.shape[1]),
        "cond_dim": int(cond3.shape[-1]),
        "pooled_dim": int(pooled.reshape(-1).shape[0]),
    }


def teacher_rows(
    pairs: Sequence[ScenePair], geometry: "Mapping[str, Any] | None" = None
) -> "tuple[dict[str, Any], list[dict[str, Any]]]":
    """The geometry that was matched, plus ``{"seq", "cond", "pooled", "prompt"}`` per pair."""
    if not pairs:
        raise ValueError("at least one pair is needed")
    geo = dict(geometry) if geometry else read_geometry(pairs)
    rows: list[dict[str, Any]] = []
    for pair in pairs:
        seq = _sequence(pair.tap)
        if int(seq.shape[-1]) != int(geo["d_in"]):
            raise ValueError(f"a tap carries {int(seq.shape[-1])} features, the geometry says {geo['d_in']}")
        cond = _cond_matrix(pair.cond, int(geo["n_tokens"]))
        if int(cond.shape[-1]) != int(geo["cond_dim"]):
            raise ValueError(
                f"a conditioning target carries {int(cond.shape[-1])} features, the geometry says {geo['cond_dim']}"
            )
        pooled = _pooled_vector(pair.pooled)
        if int(pooled.shape[0]) != int(geo["pooled_dim"]):
            raise ValueError(
                f"a pooled target carries {int(pooled.shape[0])} features, the geometry says {geo['pooled_dim']}"
            )
        rows.append(
            {
                "seq": seq,
                "cond": cond,
                "pooled": pooled,
                "prompt": str(getattr(pair, "prompt", "") or ""),
            }
        )
    return geo, rows


def baseline_matrices(
    baseline: ConditionBaseline, geometry: "Mapping[str, Any]"
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    """``T_empty`` at the geometry the prediction has to match, or ``None``."""
    cond = None
    pooled = None
    if isinstance(baseline.cond, torch.Tensor):
        cond = _cond_matrix(baseline.cond, int(geometry["n_tokens"]))
        if int(cond.shape[-1]) != int(geometry["cond_dim"]):
            cond = None
    if isinstance(baseline.pooled, torch.Tensor):
        candidate = _pooled_vector(baseline.pooled)
        pooled = candidate if int(candidate.shape[0]) == int(geometry["pooled_dim"]) else None
    return cond, pooled


# --------------------------------------------------------------------------- #
# the method base
# --------------------------------------------------------------------------- #
class BenchMethod:
    """Everything a method owes the bench: ``fit`` inside a budget, ``predict``."""

    name = "bench"

    def __init__(self, *, seed: int = DEFAULT_SEED) -> None:
        self.seed = int(seed)
        self.geometry: dict[str, Any] = {}
        self.baseline = ConditionBaseline()
        self.fit_report: dict[str, Any] = {"method": self.name, "fit_s": 0.0, "steps": 0}

    def fit(
        self,
        train_pairs: Sequence[ScenePair],
        baseline: "ConditionBaseline | Mapping[str, Any] | None" = None,
        *,
        budget_s: float = 10.0,
        device: Any = "cpu",
    ) -> dict[str, Any]:
        raise NotImplementedError

    def predict(
        self, hidden: Any, baseline: "ConditionBaseline | Mapping[str, Any] | None" = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        raise NotImplementedError

    # -- shared steps ----------------------------------------------------
    def _adopt_baseline(
        self, baseline: "ConditionBaseline | Mapping[str, Any] | None"
    ) -> ConditionBaseline:
        if isinstance(baseline, ConditionBaseline):
            return baseline
        return ConditionBaseline.from_mapping(baseline)

    def _start(
        self,
        train_pairs: Sequence[ScenePair],
        baseline: "ConditionBaseline | Mapping[str, Any] | None",
        budget_s: float,
    ) -> tuple[float, dict[str, Any], list[dict[str, Any]]]:
        if not train_pairs:
            raise ValueError("a method needs at least one training pair")
        self.baseline = self._adopt_baseline(baseline)
        self.geometry, rows = teacher_rows(train_pairs)  # type: ignore[assignment]
        budget = max(0.05, float(budget_s))
        return time.monotonic() + budget, self.geometry, rows

    def _resolve_baseline(
        self, baseline: "ConditionBaseline | Mapping[str, Any] | None"
    ) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        chosen = baseline if isinstance(baseline, ConditionBaseline) else ConditionBaseline.from_mapping(baseline)
        if not chosen.present:
            chosen = self.baseline
        return baseline_matrices(chosen, self.geometry)

    @property
    def trained(self) -> bool:
        return bool(self.geometry)


def _flatten(cond: torch.Tensor, pooled: torch.Tensor) -> torch.Tensor:
    return torch.cat((cond.reshape(-1), pooled.reshape(-1)), dim=0)


def _split(flat: torch.Tensor, geometry: "Mapping[str, Any]") -> tuple[torch.Tensor, torch.Tensor]:
    cond_width = int(geometry["n_tokens"]) * int(geometry["cond_dim"])
    leading = tuple(int(size) for size in flat.shape[:-1])
    return (
        flat[..., :cond_width].reshape(*leading, int(geometry["n_tokens"]), int(geometry["cond_dim"])),
        flat[..., cond_width:].reshape(*leading, int(geometry["pooled_dim"])),
    )


def _anchored(
    delta_cond: torch.Tensor,
    delta_pooled: torch.Tensor,
    base: tuple[torch.Tensor | None, torch.Tensor | None],
) -> tuple[torch.Tensor, torch.Tensor]:
    """``T_empty + delta T``, in the ``[1, S, D]`` / ``[1, D_p]`` pair layout."""
    cond_out = delta_cond if base[0] is None else base[0] + delta_cond
    pooled_out = delta_pooled if base[1] is None else base[1] + delta_pooled
    if int(cond_out.dim()) == 2:
        cond_out = cond_out.unsqueeze(0)
    if int(pooled_out.dim()) == 1:
        pooled_out = pooled_out.unsqueeze(0)
    return cond_out, pooled_out


def _device_of(device: Any) -> torch.device:
    """The place to keep tensors; a CUDA request demotes itself when there is no card."""
    try:
        wanted = torch.device(str(device))
    except (RuntimeError, TypeError, ValueError):
        wanted = torch.device("cpu")
    if str(wanted.type) == "cuda" and not torch.cuda.is_available():
        return torch.device("cpu")
    return wanted


# --------------------------------------------------------------------------- #
# method 1: the closed form
# --------------------------------------------------------------------------- #
class ResidualRidge(BenchMethod):
    """``T_empty`` plus a dual-form ridge on the empty-condition difference."""

    name = "residual_ridge"

    def __init__(
        self,
        *,
        lambdas: Sequence[float] = DEFAULT_RIDGE_LAMBDA_GRID,
        seed: int = DEFAULT_SEED,
    ) -> None:
        super().__init__(seed=seed)
        grid = [float(value) for value in lambdas if isinstance(value, (int, float))]
        self.lambdas = tuple(value for value in grid if value > 0.0) or DEFAULT_RIDGE_LAMBDA_GRID
        self.coef: torch.Tensor | None = None
        self.feature_mean: torch.Tensor | None = None
        self.feature_inv_scale: torch.Tensor | None = None
        self.target_scale: torch.Tensor | None = None
        self.design: torch.Tensor | None = None
        self.dirs: torch.Tensor | None = None
        self.chosen_lambda: float | None = None
        self.loo_error: float | None = None

    def fit(
        self,
        train_pairs: Sequence[ScenePair],
        baseline: "ConditionBaseline | Mapping[str, Any] | None" = None,
        *,
        budget_s: float = 10.0,
        device: Any = "cpu",
    ) -> dict[str, Any]:
        started = time.monotonic()
        deadline, geo, rows = self._start(train_pairs, baseline, budget_s)
        base_cond, base_pooled = baseline_matrices(self.baseline, geo)
        features = torch.stack(
            [feature_row(row["seq"], int(geo["n_tokens"])) for row in rows], dim=0
        )
        targets = torch.stack(
            [
                _flatten(
                    row["cond"] if base_cond is None else row["cond"] - base_cond,
                    row["pooled"] if base_pooled is None else row["pooled"] - base_pooled,
                )
                for row in rows
            ],
            dim=0,
        )
        # One standardisation, one solve, for every arm of this bench: both live
        # in ``fork_swiglu_bridge``, which is the production path these arms are
        # meant to predict.  Standardising every column and then dividing by the
        # square root of the width puts the design diagonal near 1, which is what
        # lets one lambda grid mean the same thing for a 40-feature toy tap and a
        # 197k-feature real one.
        self.feature_mean, self.feature_inv_scale, design = standardize(features)
        self.target_scale = column_scale(targets)
        solved = ridge_dual_solve(design, targets / self.target_scale, self.lambdas)
        self.coef = solved["coef"]
        self.design = design
        # The span the residual arms read, kept in dual coordinates on purpose:
        # a primal basis would be one tensor per feature, and on a real tap that
        # is 197k x 64 numbers to allocate for a space of at most N directions.
        self.dirs = ridge_dirs(design, DEFAULT_BASIS_MAX)
        self.chosen_lambda = solved["lambda"]
        self.loo_error = solved["loo_error"]
        self.fit_report = {
            "method": self.name,
            "fit_s": round(time.monotonic() - started, 4),
            "steps": len(self.lambdas) if not solved["degenerate"] else 0,
            "lambda": solved["lambda"],
            "loo_relative_error": solved["loo_error"],
            "n_pairs": int(design.shape[0]),
            "feature_count": int(features.shape[-1]),
            "degenerate": bool(solved["degenerate"]),
        }
        return self.fit_report

    def _closed_flat(self, design: torch.Tensor) -> torch.Tensor:
        """The solve's answer for design rows: kernel against the remembered taps."""
        if self.coef is None or self.design is None:
            raise ValueError(f"{self.name} was never fit")
        kernel = design @ self.design.transpose(0, 1)
        return (kernel @ self.coef) * self.target_scale

    def _features(self, hidden: Any) -> torch.Tensor:
        seq = _sequence(hidden)
        if int(seq.shape[-1]) != int(self.geometry["d_in"]):
            raise ValueError(f"a tap carries {int(seq.shape[-1])} features, the fit saw {self.geometry['d_in']}")
        row = feature_row(seq, int(self.geometry["n_tokens"]))
        return (row - self.feature_mean) * self.feature_inv_scale

    def predict(
        self, hidden: Any, baseline: "ConditionBaseline | Mapping[str, Any] | None" = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if self.coef is None:
            raise ValueError(f"{self.name} was never fit")
        flat = self._closed_flat(self._features(hidden))
        delta_cond, delta_pooled = _split(flat, self.geometry)
        return _anchored(delta_cond, delta_pooled, self._resolve_baseline(baseline))


# --------------------------------------------------------------------------- #
# methods 2 and 3: the closed form plus a zero-initialised residual
# --------------------------------------------------------------------------- #
class _RidgeAnchored(BenchMethod):
    """Closed form first, then a residual that starts at exactly zero.

    Everything a step needs is stacked once, before the loop: one feature matrix,
    one target matrix, one span to answer inside.  A step is then two small
    matmuls plus the production loss, which is what turned 15 seconds of learning
    on a real card from ~100 steps into thousands -- the dense output layer this
    replaced carried ~20M parameters for a nine-scene replay, and stepping it cost
    far more than the arithmetic did.

    The residual answers as coefficients against a stored basis built from the
    remembered answers themselves.  That basis holds the whole span of those
    answers as long as the rank ceiling is not the binding constraint, which every
    replay this bench has seen satisfies, and the closed form lives inside it too:
    zero init therefore means step zero *is* the ridge, exactly, so the walk can
    only add what the solve could not express and a step that buys nothing costs
    nothing.
    """

    name = "ridge_plus_residual"
    residual_kind = RESIDUAL_MLP

    def __init__(
        self,
        *,
        hidden_width: int = DEFAULT_RESIDUAL_HIDDEN,
        learn_rate: float = DEFAULT_RESIDUAL_LR,
        max_steps: int = DEFAULT_RESIDUAL_STEPS,
        weight_decay: float = DEFAULT_RESIDUAL_WEIGHT_DECAY,
        eval_every: int = DEFAULT_RESIDUAL_EVAL_EVERY,
        output_rank: int = DEFAULT_OUTPUT_RANK_MAX,
        contrast_weight: float = DEFAULT_CONTRAST_WEIGHT,
        contrast_temperature: float = DEFAULT_CONTRAST_TEMPERATURE,
        lambdas: Sequence[float] = DEFAULT_RIDGE_LAMBDA_GRID,
        select_cond_weight: float = DEFAULT_SELECT_COND_WEIGHT,
        select_pooled_weight: float = DEFAULT_SELECT_POOLED_WEIGHT,
        select_floor: float = DEFAULT_SELECT_FLOOR,
        select_floor_penalty: float = DEFAULT_SELECT_FLOOR_PENALTY,
        seed: int = DEFAULT_SEED,
    ) -> None:
        super().__init__(seed=seed)
        self.hidden_width = max(1, int(hidden_width))
        self.learn_rate = float(learn_rate)
        self.max_steps = max(1, int(max_steps))
        self.weight_decay = max(0.0, float(weight_decay))
        self.eval_every = max(1, int(eval_every))
        self.output_rank = max(1, int(output_rank))
        self.contrast_weight = float(contrast_weight)
        self.contrast_temperature = max(1e-3, float(contrast_temperature))
        self.select_cond_weight = float(select_cond_weight)
        self.select_pooled_weight = float(select_pooled_weight)
        self.select_floor = float(select_floor)
        self.select_floor_penalty = max(0.0, float(select_floor_penalty))
        self.ridge = ResidualRidge(lambdas=lambdas, seed=seed)
        self.residual: nn.Module | None = None
        self.place = torch.device("cpu")
        self.dirs: torch.Tensor | None = None
        self.out_basis: torch.Tensor | None = None

    def _residual(self, width_in: int, width_out: int) -> nn.Module:
        return residual_block(self.residual_kind, width_in, width_out, self.hidden_width)

    def _selection_score(self, marks: "Mapping[str, Any]") -> "float | None":
        """One number for which weights to ship: both honest cosines, at once.

        The loss is the cheapest thing to grade a checkpoint by, and it is the
        number that lied: it mixes the constant every prompt shares into the raw
        cosine, and it prices ``cond`` and ``pooled`` together, so a walk can pay
        for a peak on one half with a hole on the other.  The picture is drawn
        from both halves at once, so the pick is the weighted mean of the two
        empty-condition cosines, charged for whichever half sits under the floor.
        Fewer than two halves to average -- no ``T_empty`` on hand, say -- and
        there is nothing to balance, so ``None`` hands the choice back to the loss.
        Negated, because the loop keeps the smallest grade.
        """
        halves: "list[tuple[float, float]]" = []
        for key, weight in (
            ("delta_cos_cond", self.select_cond_weight),
            ("delta_cos_pooled", self.select_pooled_weight),
        ):
            value = marks.get(key)
            if value is None:
                continue
            try:
                number = float(value)
                factor = float(weight)
            except (TypeError, ValueError):
                continue
            if not math.isfinite(number) or factor <= 0.0:
                continue
            halves.append((number, factor))
        if not halves:
            return None
        total = sum(factor for _, factor in halves)
        mean = sum(number * factor for number, factor in halves) / total
        if self.select_floor > 0.0:
            weakest = min(number for number, _ in halves)
            if weakest < self.select_floor:
                mean -= self.select_floor_penalty * (self.select_floor - weakest)
        return -mean

    # --------------------------------------------------------------- one tap in
    def _answer_span(self, design: torch.Tensor) -> "tuple[torch.Tensor, torch.Tensor]":
        """Where design rows sit among the scenes, and what the closed form answers.

        A training batch and a held-out batch go through these same two matmuls,
        so a held-out number is never measured on a definition of its own.
        """
        if self.coef is None or self.design is None or self.dirs is None:
            raise ValueError(f"{self.name} was never fit")
        kernel = design @ self.design.transpose(0, 1)
        span = (kernel @ self.dirs).detach()
        closed = ((kernel @ self.coef) * self.target_scale).detach()
        return span, closed

    def _batch(self, pairs: Sequence[ScenePair], geo: "Mapping[str, Any]") -> dict[str, Any]:
        """One stacked batch: span rows, the closed answer, and both target halves."""
        _, rows = teacher_rows(pairs, geo)
        features = torch.stack(
            [feature_row(row["seq"], int(geo["n_tokens"])) for row in rows], dim=0
        )
        design = (features - self.ridge.feature_mean) * self.ridge.feature_inv_scale
        span, closed = self._answer_span(design.to(self.place))
        return {
            "span": span,
            "closed": closed,
            "cond": torch.stack([row["cond"] for row in rows], dim=0).to(self.place),
            "pooled": torch.stack([row["pooled"] for row in rows], dim=0).to(self.place),
        }

    def fit(
        self,
        train_pairs: Sequence[ScenePair],
        baseline: "ConditionBaseline | Mapping[str, Any] | None" = None,
        *,
        budget_s: float = 10.0,
        device: Any = "cpu",
        holdout: "Sequence[ScenePair] | None" = None,
    ) -> dict[str, Any]:
        started = time.monotonic()
        deadline, geo, _ = self._start(train_pairs, baseline, budget_s)
        self.place = _device_of(device)
        share = max(0.05, min(0.9, float(DEFAULT_CLOSED_FORM_SHARE)))
        closed = self.ridge.fit(
            train_pairs,
            self.baseline,
            budget_s=(deadline - started) * share,
            device=self.place,
        )
        # The solve stays reachable -- predict() has to answer from it whatever the
        # residual does next -- and every tensor the loop reads lives on one place,
        # so a step never moves a matrix to find the next number.
        self.feature_mean = self.ridge.feature_mean
        self.feature_inv_scale = self.ridge.feature_inv_scale
        self.coef = self.ridge.coef.to(self.place)
        self.design = self.ridge.design.to(self.place)
        self.dirs = self.ridge.dirs.to(self.place)
        self.target_scale = self.ridge.target_scale.to(self.place)
        base_cond, base_pooled = baseline_matrices(self.baseline, geo)
        base_cond = None if base_cond is None else base_cond.to(self.place)
        base_pooled = None if base_pooled is None else base_pooled.to(self.place)
        batch = self._batch(train_pairs, geo)
        # The contrastive term is told the prompt's own share of the row, with the
        # constant every scene shares taken out: a shared offset is no scene's
        # identity, and asking an answer to recognise it is what let a constant pass.
        batch["anchor"] = batch["cond"] if base_cond is None else batch["cond"] - base_cond
        # The pooled half is asked in the same units as the conditioning half:
        # what a prompt adds to ``T_empty``.  The row scale this is divided by
        # comes from the ridge, whose target is that same difference, so a basis
        # built from the raw pooled row would price the shared constant at the
        # price of a difference and spend the pooled share of the rank ceiling on
        # an offset the anchor already carries.
        batch["anchor_pooled"] = (
            batch["pooled"] if base_pooled is None else batch["pooled"] - base_pooled
        )
        flat_target = torch.stack(
            [_flatten(a, b) for a, b in zip(batch["anchor"], batch["anchor_pooled"])], dim=0
        )
        basis = block_output_basis(
            flat_target / self.target_scale,
            int(geo["n_tokens"]) * int(geo["cond_dim"]),
            self.output_rank,
        )
        rank = max(1, min(int(basis.shape[1]), self.output_rank))
        # Restated in units of a row's own amplitude: a coefficient then moves the
        # picture as fast as a dense head's weight does, which is the only reason
        # trading that head for a rank ceiling buys anything at all.  The closed
        # form here divides by its own scale on the way out, so it needs no factor.
        self.out_basis = scale_output_basis(basis[:, :rank], self.target_scale)[0].detach()
        val = self._batch(holdout, geo) if holdout else None
        module = self._residual(int(batch["span"].shape[-1]), rank).to(self.place)
        self.residual = module
        params = [param for param in module.parameters() if param.requires_grad]
        optimizer = torch.optim.AdamW(params, lr=self.learn_rate, weight_decay=self.weight_decay)
        graded = val if val is not None else batch

        def marks_of(
            block: nn.Module, pack: "Mapping[str, Any]"
        ) -> "tuple[dict[str, Any], torch.Tensor]":
            flat = pack["closed"] + block(pack["span"]) @ self.out_basis.transpose(0, 1)
            delta_cond, delta_pooled = _split(flat, geo)
            pred_cond = delta_cond if base_cond is None else base_cond + delta_cond
            pred_pooled = delta_pooled if base_pooled is None else base_pooled + delta_pooled
            marks = clip_distill_loss(
                pred_cond,
                pack["cond"],
                pred_pooled,
                pack["pooled"],
                baseline_cond=base_cond,
                baseline_pooled=base_pooled,
                balance_weight=DEFAULT_DISTILL_BALANCE_WEIGHT,
            )
            return marks, delta_cond

        def steer(block: nn.Module, pack: "Mapping[str, Any]") -> torch.Tensor:
            marks, delta_cond = marks_of(block, pack)
            if not self.contrast_weight:
                return marks["loss"]
            count = int(delta_cond.shape[0])
            return marks["loss"] + self.contrast_weight * _contrastive_loss(
                delta_cond.reshape(count, -1),
                pack["anchor"].reshape(count, -1),
                temperature=self.contrast_temperature,
            )

        def pick(
            block: nn.Module, pack: "Mapping[str, Any]"
        ) -> "tuple[float | None, dict[str, Any]]":
            # A checkpoint is only as good as both halves of the answer it would
            # ship, so the grade is the balanced score and the loss rides along
            # for the readers that still ask for it.  Nothing is scored on the
            # batch the step just walked unless no holdout was named, exactly as
            # before; only the ruler changed.
            with torch.no_grad():
                marks, _ = marks_of(block, pack)
            row = {
                "loss": float(marks["loss"].detach().item()),
                "delta_cos_cond": marks.get("delta_cos_cond"),
                "delta_cos_pooled": marks.get("delta_cos_pooled"),
            }
            combined = self._selection_score(marks)
            value = row["loss"] if combined is None else combined
            if not math.isfinite(value):
                return None, row
            return value, row

        best_grade: "float | None" = None
        best_row: "dict[str, Any] | None" = None
        best_state: "dict[str, Any] | None" = None
        steps = 0
        opening, first = pick(module, graded)
        if opening is not None:
            best_grade = opening
            best_row = first
            best_state = {key: value.detach().clone() for key, value in module.state_dict().items()}
        while steps < self.max_steps and time.monotonic() < deadline:
            optimizer.zero_grad(set_to_none=True)
            steer(module, batch).backward()
            clip_grads_(params, DEFAULT_MAX_GRAD_NORM)
            optimizer.step()
            steps += 1
            # Reading a number back to the host is a synchronisation, so it happens
            # on a cadence rather than once per step, and the best weights seen --
            # the held-out ones when a caller named them -- are the ones shipped.
            if steps % self.eval_every:
                continue
            grade, row = pick(module, graded)
            if grade is not None and (best_grade is None or grade < best_grade):
                best_grade = grade
                best_row = row
                best_state = {key: value.detach().clone() for key, value in module.state_dict().items()}
        if best_state is not None:
            module.load_state_dict(best_state)
        self.fit_report = {
            "method": self.name,
            "fit_s": round(time.monotonic() - started, 4),
            "steps": steps,
            "lambda": self.ridge.chosen_lambda,
            "loo_relative_error": self.ridge.loo_error,
            "closed_form_fit_s": closed.get("fit_s"),
            "loss_best": None if best_row is None else best_row.get("loss"),
            "select_best": best_grade,
            "delta_cos_cond_best": None if best_row is None else best_row.get("delta_cos_cond"),
            "delta_cos_pooled_best": None if best_row is None else best_row.get("delta_cos_pooled"),
            "select_cond_weight": self.select_cond_weight,
            "select_pooled_weight": self.select_pooled_weight,
            "holdout_used": val is not None,
            "n_pairs": int(batch["cond"].shape[0]),
            "n_holdout": int(val["cond"].shape[0]) if val is not None else 0,
            "span_width": int(batch["span"].shape[-1]),
            "output_rank": rank,
            "residual_hidden": self.hidden_width,
            "residual_kind": self.residual_kind,
            "residual_parameters": int(sum(int(param.numel()) for param in params)),
        }
        return self.fit_report

    def predict(
        self, hidden: Any, baseline: "ConditionBaseline | Mapping[str, Any] | None" = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if self.ridge.coef is None:
            raise ValueError(f"{self.name} was never fit")
        design = self.ridge._features(hidden).to(self.place)
        span, flat_closed = self._answer_span(design)
        if self.residual is not None and self.out_basis is not None:
            with torch.no_grad():
                flat_closed = flat_closed + self.residual(span) @ self.out_basis.transpose(0, 1)
        delta_cond, delta_pooled = _split(flat_closed.cpu(), self.geometry)
        return _anchored(delta_cond, delta_pooled, self._resolve_baseline(baseline))


class RidgePlusResidualMlp(_RidgeAnchored):
    """Closed form, then a zero-initialised two-layer residual MLP."""

    name = "ridge_plus_residual_mlp"
    residual_kind = RESIDUAL_MLP


class RidgePlusForkSwiglu(_RidgeAnchored):
    """Closed form, then a SwiGLU block of the shape a fork would carry."""

    name = "ridge_plus_fork_swiglu"
    residual_kind = RESIDUAL_SWIGLU


def _contrastive_loss(
    predicted: torch.Tensor, target: torch.Tensor, *, temperature: float = DEFAULT_CONTRAST_TEMPERATURE
) -> torch.Tensor:
    """InfoNCE across the batch: every scene should recognise its own answer.

    One scene alone has nobody to be told apart from, so the term is a shaped
    zero and the loss keeps the value it had without it.
    """
    if int(predicted.shape[0]) < 2:
        return predicted.sum() * 0.0
    left = nn.functional.normalize(predicted, dim=-1)
    right = nn.functional.normalize(target.detach(), dim=-1)
    logits = left @ right.transpose(0, 1) / max(1e-3, float(temperature))
    labels = torch.arange(int(left.shape[0]), dtype=torch.long, device=left.device)
    return nn.functional.cross_entropy(logits, labels)


# --------------------------------------------------------------------------- #
# method 4: the bridge this repository ships today
# --------------------------------------------------------------------------- #
def _compatible_heads(width: int) -> int:
    """The widest head count, out of four, that splits this width evenly."""
    for heads in (4, 2, 1):
        if int(width) % heads == 0:
            return heads
    return 1


class CurrentBridgeBaseline(BenchMethod):
    """The Perceiver conditioning bridge of ``interface_lora``, freshly taught.

    This is the path a live turn walks today: ``alpha == 0`` at the start, the
    production distill loss, and the production global-norm clip.  A tap keeps
    its own token length, so one scene is fed per step rather than a padded
    batch -- the same thing ``_train`` does when the remembered taps disagree on
    length.
    """

    name = "current_bridge_baseline"

    def __init__(
        self,
        *,
        learn_rate: float = DEFAULT_LR,
        max_grad_norm: float = DEFAULT_MAX_GRAD_NORM,
        max_steps: int = DEFAULT_RESIDUAL_STEPS,
        seed: int = DEFAULT_SEED,
    ) -> None:
        super().__init__(seed=seed)
        self.learn_rate = float(learn_rate)
        self.max_grad_norm = float(max_grad_norm)
        self.max_steps = max(1, int(max_steps))
        self.bridge: SdxlCondBridge | None = None

    def fit(
        self,
        train_pairs: Sequence[ScenePair],
        baseline: "ConditionBaseline | Mapping[str, Any] | None" = None,
        *,
        budget_s: float = 10.0,
        device: Any = "cpu",
    ) -> dict[str, Any]:
        started = time.monotonic()
        deadline, geo, rows = self._start(train_pairs, baseline, budget_s)
        base_cond, base_pooled = baseline_matrices(self.baseline, geo)
        torch.manual_seed(self.seed)
        self.bridge = SdxlCondBridge(
            int(geo["d_in"]),
            n_prompt_tokens=int(geo["n_tokens"]),
            prompt_dim=int(geo["cond_dim"]),
            pooled_dim=int(geo["pooled_dim"]),
            alpha=0.0,
            heads=_compatible_heads(int(geo["cond_dim"])),
        )
        params = [param for param in self.bridge.parameters() if param.requires_grad]
        optimizer = torch.optim.AdamW(params, lr=self.learn_rate)
        order = torch.randperm(len(rows), generator=torch.Generator().manual_seed(self.seed))
        best_loss: float | None = None
        best_state: "dict[str, Any] | None" = None
        steps = 0
        while steps < self.max_steps and time.monotonic() < deadline:
            row = rows[int(order[steps % len(order)])]
            feed = row["seq"].unsqueeze(0)
            target_cond = row["cond"].unsqueeze(0)
            target_pooled = row["pooled"].unsqueeze(0)
            answer = self.bridge(
                feed,
                base=None
                if base_cond is None
                else (base_cond.unsqueeze(0), base_pooled.unsqueeze(0) if base_pooled is not None else None),
            )
            optimizer.zero_grad(set_to_none=True)
            graded = clip_distill_loss(
                answer["prompt_embeds"],
                target_cond,
                answer["pooled"],
                target_pooled,
                baseline_cond=base_cond,
                baseline_pooled=base_pooled,
                balance_weight=DEFAULT_DISTILL_BALANCE_WEIGHT,
            )
            graded["loss"].backward()
            clip_grads_(params, self.max_grad_norm)
            optimizer.step()
            steps += 1
            score = float(graded["loss"].detach().item())
            if math.isfinite(score) and (best_loss is None or score < best_loss):
                best_loss = score
                best_state = {key: value.detach().clone() for key, value in self.bridge.state_dict().items()}
        if best_state is not None:
            self.bridge.load_state_dict(best_state)
        self.fit_report = {
            "method": self.name,
            "fit_s": round(time.monotonic() - started, 4),
            "steps": steps,
            "loss_best": best_loss,
            "n_pairs": len(rows),
            "parameters": int(sum(int(param.numel()) for param in params)),
            "heads": _compatible_heads(int(geo["cond_dim"])),
        }
        return self.fit_report

    def predict(
        self, hidden: Any, baseline: "ConditionBaseline | Mapping[str, Any] | None" = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if self.bridge is None:
            raise ValueError(f"{self.name} was never fit")
        base_cond, base_pooled = self._resolve_baseline(baseline)
        feed = _sequence(hidden).unsqueeze(0)
        with torch.no_grad():
            answer = self.bridge(
                feed,
                base=None
                if base_cond is None
                else (base_cond.unsqueeze(0), base_pooled.unsqueeze(0) if base_pooled is not None else None),
            )
        return answer["prompt_embeds"], answer["pooled"]


def build_method(name: str, **kwargs: Any) -> BenchMethod:
    """One of the four by name, with any knob overridden."""
    wanted = str(name).strip()
    for kind in (ResidualRidge, RidgePlusResidualMlp, RidgePlusForkSwiglu, CurrentBridgeBaseline):
        if kind.name == wanted:
            accepted = {
                key: value for key, value in kwargs.items() if key in inspect_signature(kind)
            }
            return kind(**accepted)
    raise ValueError(f"unknown method {name!r}; pick one of {', '.join(METHOD_NAMES)}")


def inspect_signature(kind: Any) -> set[str]:
    """The knobs one method actually accepts, so a caller can pass them all."""
    seen: set[str] = set()
    for klass in kind.__mro__:
        init = klass.__dict__.get("__init__")
        if init is None:
            continue
        seen.update(set(inspect_parameters(init)))
    return seen


def inspect_parameters(init: Any) -> list[str]:
    """The named knobs one ``__init__`` accepts, keyword form only."""
    try:
        return [
            name
            for name, param in inspect.signature(init).parameters.items()
            if name != "self"
            and param.kind
            in (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY)
        ]
    except (TypeError, ValueError):
        return []


# --------------------------------------------------------------------------- #
# scoring: the production loss, read back as a scorecard
# --------------------------------------------------------------------------- #
def evaluate(
    method_or_predictions: Any,
    pairs: Sequence[ScenePair],
    *,
    baseline: "ConditionBaseline | Mapping[str, Any] | None" = None,
) -> dict[str, Any]:
    """Mean ``cos_*`` / ``delta_cos_*`` / retrieval, exactly as production scores.

    The metrics come out of ``jit_synthesis.clip_distill_loss`` itself, so a
    ``delta_cos_cond`` printed here is the same number the live turn prints; a
    method cannot win the bench on a definition it invented.
    """
    if not pairs:
        raise ValueError("scoring needs at least one pair")
    geometry = read_geometry(pairs)
    rows = teacher_rows(pairs, geometry)[1]
    chosen = baseline if isinstance(baseline, ConditionBaseline) else ConditionBaseline.from_mapping(baseline)
    if not chosen.present:
        chosen = getattr(method_or_predictions, "baseline", ConditionBaseline())
    base_cond, base_pooled = baseline_matrices(chosen, geometry)
    predictions = (
        predictions_of(method_or_predictions, pairs, chosen)
        if hasattr(method_or_predictions, "predict")
        else list(method_or_predictions)
    )
    if len(predictions) != len(rows):
        raise ValueError(f"{len(predictions)} predictions for {len(rows)} pairs")
    totals: dict[str, float] = {key: 0.0 for key in _METRIC_KEYS}
    seen: dict[str, int] = {key: 0 for key in _METRIC_KEYS}
    predicted_deltas: list[torch.Tensor] = []
    target_deltas: list[torch.Tensor] = []
    for (pred_cond, pred_pooled), row in zip(predictions, rows):
        graded = clip_distill_loss(
            pred_cond.reshape(1, *pred_cond.shape[-2:]) if pred_cond.dim() > 2 else pred_cond,
            row["cond"].unsqueeze(0),
            pred_pooled.reshape(1, -1),
            row["pooled"].unsqueeze(0),
            baseline_cond=base_cond,
            baseline_pooled=base_pooled,
            balance_weight=DEFAULT_DISTILL_BALANCE_WEIGHT,
        )
        for key in _METRIC_KEYS:
            value = graded.get(key)
            if value is None:
                continue
            number = float(value)
            if not math.isfinite(number):
                continue
            totals[key] += number
            seen[key] += 1
        answered_cond = (
            pred_cond if base_cond is None else pred_cond.reshape(
                int(geometry["n_tokens"]), int(geometry["cond_dim"])
            ) - base_cond
        )
        answered_pooled = (
            pred_pooled if base_pooled is None else pred_pooled.reshape(-1) - base_pooled
        )
        asked_cond = row["cond"] if base_cond is None else row["cond"] - base_cond
        asked_pooled = row["pooled"] if base_pooled is None else row["pooled"] - base_pooled
        pred_flat = _flatten(answered_cond, answered_pooled)
        target_flat = _flatten(asked_cond, asked_pooled)
        predicted_deltas.append(pred_flat)
        target_deltas.append(target_flat)
    out = {key: None for key in _METRIC_KEYS}
    for key in _METRIC_KEYS:
        out[key] = round(totals[key] / seen[key], 6) if seen[key] else None
    out["n_pairs"] = len(rows)
    out["top1_retrieval_acc"] = _top1_retrieval(predicted_deltas, target_deltas)
    return out


def predictions_of(
    method: Any, pairs: Sequence[ScenePair], baseline: ConditionBaseline
) -> "list[tuple[torch.Tensor, torch.Tensor]]":
    out: list[tuple[torch.Tensor, torch.Tensor]] = []
    for pair in pairs:
        answer = method.predict(pair.tap, baseline)
        out.append((answer[0], answer[1]))
    return out


def _top1_retrieval(predicted: Sequence[torch.Tensor], target: Sequence[torch.Tensor]) -> float | None:
    """Would each answer pick its own prompt out of the ones on the bench?

    A bridge that collapses every scene onto one vector retrieves its own row
    for several questions at once, so this fails loudly where a mean cosine of
    0.99 does not.
    """
    if len(predicted) < 2 or len(target) < 2:
        return None
    left = nn.functional.normalize(torch.stack(list(predicted), dim=0), dim=-1)
    right = nn.functional.normalize(torch.stack(list(target), dim=0), dim=-1)
    sims = left @ right.transpose(0, 1)
    picks = torch.argmax(sims, dim=1)
    labels = torch.arange(int(left.shape[0]), dtype=torch.long)
    return round(float((picks == labels).float().mean().item()), 6)


def distinct_prompts(pairs: Sequence[ScenePair]) -> int:
    """How many different questions the teacher was actually asked."""
    seen = {str(getattr(pair, "prompt", "") or "") for pair in pairs}
    seen.discard("")
    return len(seen)


def gate_for(score: "Mapping[str, Any]", prompts: int, **kwargs: Any) -> dict[str, Any]:
    """The production CLIP-free gate, asked of one method's own scorecard."""
    return delta_gate_verdict(
        score.get("delta_cos_cond"),
        int(prompts),
        delta_gate_cos=kwargs.get("delta_gate_cos", DEFAULT_DELTA_GATE_COS),
        teacher_sample_min=kwargs.get("teacher_sample_min", DEFAULT_TEACHER_SAMPLE_MIN),
    )


# --------------------------------------------------------------------------- #
# a host fixture with the three measured pathologies of a real teacher row
# --------------------------------------------------------------------------- #
#: short model-agnostic questions, so a bridge that answers every question with
#: the same vector cannot pass ``top1_retrieval_acc`` by luck.
_FIXTURE_PROMPTS: tuple[str, ...] = (
    "a quiet harbor before sunrise",
    "an empty corridor after the rain",
    "three lanterns over a stone bridge",
    "a field of wheat under low cloud",
    "a paper boat on a slow canal",
    "a train window at night",
    "a garden gate left open",
    "an owl above a frozen lake",
    "a market street at first light",
    "a lighthouse in a slow storm",
    "a bench beneath a plane tree",
    "a kite above the dunes",
)


def _fixture_prompt(index: int) -> str:
    """One unique ASCII question per fixture pair."""
    phrase = _FIXTURE_PROMPTS[int(index) % len(_FIXTURE_PROMPTS)]
    return f"{phrase} {int(index) // len(_FIXTURE_PROMPTS)}"


def _band_mask(width: int, gain: float) -> torch.Tensor:
    """Ones with the first half of a feature axis lifted to ``gain``.

    The measured real row had the two halves of its feature axis sitting 1.5x
    apart in RMS, which is enough for a fit that only chases norm to look
    healthy.  The split is ``width // 2``, the same way ``_band_rms_ratio``
    reads it back, and neither half is a named size.
    """
    mask = torch.ones(int(width), dtype=torch.float32)
    half = max(1, int(width) // 2)
    mask[:half] = float(gain)
    return mask


def synthetic_bias_pairs(
    *,
    n_pairs: int = DEFAULT_FIXTURE_PAIRS,
    d_in: int = DEFAULT_FIXTURE_D_IN,
    n_tokens: int = DEFAULT_FIXTURE_TOKENS,
    cond_dim: int = DEFAULT_FIXTURE_COND_DIM,
    pooled_dim: int = DEFAULT_FIXTURE_POOLED_DIM,
    seed: int = DEFAULT_SEED,
    bias_gain: float = DEFAULT_FIXTURE_BIAS_GAIN,
    band_gain: float = DEFAULT_FIXTURE_BAND_GAIN,
    pad_tokens: int = DEFAULT_FIXTURE_PAD_TOKENS,
    signal_gain: float = DEFAULT_FIXTURE_SIGNAL_GAIN,
) -> "tuple[list[ScenePair], ConditionBaseline]":
    """Pairs plus their ``T_empty``, built to fail the way the 8002 box failed.

    Three properties of a measured teacher row are reproduced, all of them on
    knobs a caller may override, none of them a named model dimension:

    * one slot -- the BOS row -- worth ``bias_gain`` times every other slot;
    * a padding tail whose rows are byte-identical for every prompt, so the
      difference against ``T_empty`` is exactly zero there;
    * a feature axis whose first half sits ``band_gain`` times the second.

    Everything shared sits in ``T_empty``, so the raw ``cos_cond`` of an answer
    that only returns the mean of the buffer reads high, while
    ``delta_cos_cond`` of that same answer reads what it is.  What a prompt adds
    is ``signal_gain`` RMS of a rank-limited linear map of the tap mean: exactly
    linear in the features a closed form can read, so a method that scores badly
    is a method that failed, not a method the data never allowed.

    The tap mean deviations are centred over the fixture, which is what
    "the empty prompt is the average of no instruction" means; the difference of
    the buffer mean against ``T_empty`` is therefore ~0 and the collapse of a
    constant answer is visible instead of hidden by one shared direction.
    """
    count = int(n_pairs)
    if count < 2:
        raise ValueError("the fixture needs at least two pairs")
    for name, value in (
        ("d_in", d_in),
        ("n_tokens", n_tokens),
        ("cond_dim", cond_dim),
        ("pooled_dim", pooled_dim),
    ):
        if int(value) < 2:
            raise ValueError(f"{name} needs at least two features")
    tokens = int(n_tokens)
    width = int(cond_dim)
    pooled_width = int(pooled_dim)
    padding = max(0, min(int(pad_tokens), tokens - 2))
    generator = torch.Generator()
    generator.manual_seed(int(seed))

    def draw(*shape: int) -> torch.Tensor:
        return torch.randn(*shape, generator=generator, dtype=torch.float32)

    rank = max(1, min(4, int(d_in), width, pooled_width, count))
    cond_band = _band_mask(width, band_gain)
    pooled_band = _band_mask(pooled_width, band_gain)

    # what every prompt shares, which is what T_empty is: a flat constant per
    # slot, a BOS slot lifted bias_gain times the rest, one identical pad row.
    shared = draw(tokens, width)
    shared[0] = shared[0] + float(bias_gain) * draw(width)
    pad_row = draw(width)
    for slot in range(tokens - padding, tokens):
        shared[slot] = pad_row
    base_pooled = draw(pooled_width)

    # what a prompt adds, kept exactly linear in the tap so a closed form can
    # reach it and a bad score means the method failed.
    mixing = draw(rank, int(d_in)) / math.sqrt(float(rank))
    cond_map = draw(rank, tokens * width) / math.sqrt(float(rank))
    pooled_map = draw(rank, pooled_width) / math.sqrt(float(rank))

    taps: list[torch.Tensor] = []
    keys: list[torch.Tensor] = []
    for index in range(count):
        length = tokens + 1 + (index % 4)
        seq = draw(length, int(d_in))
        taps.append(seq)
        keys.append(seq.mean(dim=0))
    key_rows = torch.stack(keys, dim=0)
    key_rows = key_rows - key_rows.mean(dim=0, keepdim=True)
    coef = key_rows @ mixing.transpose(0, 1)

    cond_delta = (coef @ cond_map).reshape(count, tokens, width) * cond_band
    pooled_delta = (coef @ pooled_map) * pooled_band
    for slot in range(tokens - padding, tokens):
        cond_delta[:, slot, :] = 0.0
    for delta in (cond_delta, pooled_delta):
        reached = float(delta.pow(2).mean().sqrt().item())
        if reached > 0.0:
            delta.mul_(float(signal_gain) / reached)

    pairs: list[ScenePair] = []
    for index, seq in enumerate(taps):
        cond = (shared + cond_delta[index]).unsqueeze(0)
        pooled = (base_pooled + pooled_delta[index]).unsqueeze(0)
        pairs.append(
            ScenePair(
                tap=seq,
                cond=cond,
                pooled=pooled,
                source="fixture",
                prompt=_fixture_prompt(index),
            )
        )
    baseline = ConditionBaseline(cond=shared.unsqueeze(0), pooled=base_pooled.unsqueeze(0))
    return pairs, baseline


# --------------------------------------------------------------------------- #
# what the data looks like before anybody fits anything
# --------------------------------------------------------------------------- #
def summarise_pairs(
    pairs: Sequence[ScenePair], baseline: "ConditionBaseline | Mapping[str, Any] | None" = None
) -> dict[str, Any]:
    """Diagnostics for one replay buffer: no prompt text, only measurements."""
    geometry = read_geometry(pairs)
    rows = teacher_rows(pairs, geometry)[1]
    chosen = baseline if isinstance(baseline, ConditionBaseline) else ConditionBaseline.from_mapping(baseline)
    base_cond, base_pooled = baseline_matrices(chosen, geometry)
    lengths = [int(row["seq"].shape[0]) for row in rows]
    keys = nn.functional.normalize(torch.stack([row["seq"].mean(dim=0) for row in rows], dim=0), dim=-1)
    tap_sims = keys @ keys.transpose(0, 1)
    cond = torch.stack([row["cond"] for row in rows], dim=0)
    pooled = torch.stack([row["pooled"] for row in rows], dim=0)
    delta_cond = cond if base_cond is None else cond - base_cond.unsqueeze(0)
    delta_pooled = pooled if base_pooled is None else pooled - base_pooled.unsqueeze(0)
    pooled_norm = nn.functional.normalize(delta_pooled, dim=-1)
    pooled_sims = pooled_norm @ pooled_norm.transpose(0, 1)
    off = _off_diagonal(tap_sims), _off_diagonal(pooled_sims)
    ratio_raw = _position_energy(cond)
    ratio_delta = _position_energy(delta_cond)
    band = _band_rms_ratio(delta_cond)
    return {
        "n_pairs": len(rows),
        "distinct_prompts": distinct_prompts(pairs),
        "d_in": int(geometry["d_in"]),
        "n_tokens": int(geometry["n_tokens"]),
        "cond_dim": int(geometry["cond_dim"]),
        "pooled_dim": int(geometry["pooled_dim"]),
        "tap_length_min": int(min(lengths)),
        "tap_length_max": int(max(lengths)),
        "tap_length_mean": round(sum(lengths) / len(lengths), 3),
        "tap_key_pairwise_cos_mean": off[0],
        "target_pooled_pairwise_cos_mean": off[1],
        "target_cond_delta_cos_mean": _pairwise_cos_mean(delta_cond.reshape(int(delta_cond.shape[0]), -1)),
        "first_position_energy_ratio_raw": ratio_raw,
        "first_position_energy_ratio_delta": ratio_delta,
        "cond_band_rms_ratio": band,
        "baseline_present": bool(base_cond is not None and base_pooled is not None),
        "target_cond_rms": round(float(cond.pow(2).mean().sqrt().item()), 6),
        "delta_cond_rms": round(float(delta_cond.pow(2).mean().sqrt().item()), 6),
    }


def _off_diagonal(matrix: torch.Tensor) -> float | None:
    size = int(matrix.shape[0])
    if size < 2:
        return None
    mask = ~torch.eye(size, dtype=torch.bool)
    return round(float(matrix[mask].mean().item()), 6)


def _pairwise_cos_mean(rows: torch.Tensor) -> float | None:
    if int(rows.shape[0]) < 2:
        return None
    norm = nn.functional.normalize(rows, dim=-1)
    return _off_diagonal(norm @ norm.transpose(0, 1))


def _position_energy(rows: torch.Tensor) -> float | None:
    """Energy of the first token against the mean of every other token.

    Both halves are reported: the raw row is where a BOS constant shows up in a
    teacher tensor, the difference is where it should have cancelled out.
    """
    if int(rows.shape[1]) < 2:
        return None
    per_token = rows.pow(2).mean(dim=-1)
    first = per_token[:, 0]
    rest = per_token[:, 1:]
    head = float((first.mean() / rest.mean().clamp_min(1e-12)).sqrt().item())
    return round(head, 6)


def _band_rms_ratio(delta_cond: torch.Tensor) -> float | None:
    """RMS of the first half of the feature axis over the second half."""
    width = int(delta_cond.shape[-1])
    if width < 2:
        return None
    half = width // 2
    left = float(delta_cond[..., :half].pow(2).mean().sqrt().item())
    right = float(delta_cond[..., half:].pow(2).mean().sqrt().item())
    low = min(left, right)
    high = max(left, right)
    return round(high / max(low, 1e-12), 6)


__all__ = [
    "BenchMethod",
    "ConditionBaseline",
    "CurrentBridgeBaseline",
    "ResidualRidge",
    "RidgePlusForkSwiglu",
    "RidgePlusResidualMlp",
    "METHOD_NAMES",
    "build_method",
    "distinct_prompts",
    "evaluate",
    "gate_for",
    "read_geometry",
    "summarise_pairs",
    "synthetic_bias_pairs",
    "teacher_rows",
]
