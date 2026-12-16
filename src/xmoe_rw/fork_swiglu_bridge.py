"""A conditioning bridge whose answer is what a prompt adds to nothing.

The 8002 box measured why the Perceiver bridge stalls: a real teacher row carries
a large part every prompt shares -- the BOS row, the padding rows, a high-norm
half of the feature axis -- so a bridge can sit at ``cos_cond 0.777`` while the
part of the tensor that carries the picture learns nothing.  This bridge answers
the question the gate actually asks.  Its output is

    T_hat = T_empty + delta_T_hat

with ``T_empty`` the encoder's own answer for ``""`` and ``delta_T_hat`` fitted in
two stages, both of which start where the previous one finished:

closed form
    a dual-form ridge ``X^T (X X^T + lambda I)^-1 Y`` over the *difference* from
    the empty condition, on a log grid of ``lambda`` with the grid point chosen by
    leave-one-out error.  ``N`` remembered scenes is always far smaller than the
    width of a teacher row, so the dual solve is milliseconds and step zero of
    the walk is already an answer that follows the prompt.  The design is
    centred, so a coefficient row can only describe how the remembered scenes
    *differ*; the answer they share is carried beside the coefficients as an
    intercept and added back on the way out.
zero-initialised residual
    a small feed-forward block reading the closed form's own span -- the kernel
    row against the remembered taps -- added on top.  Zero init means step zero
    *is* the ridge, so the walk can only add what the closed form could not
    express, and a step that buys nothing costs nothing.

The residual answers inside the span of the remembered rows, which is why its
output is a narrow coefficient vector against a stored basis rather than a full
teacher row: a dense output layer here is ~20M parameters, and stepping it is
what made 15 seconds of learning fit only ~100 steps.  The basis is derived from
the solved rows, so the closed form stays representable exactly whatever the
rank happens to be.

Nothing here names a vessel, a modality or a checkpoint: every width is derived
from the geometry the caller already handed the bank, and every number in this
file is a knob the caller may override.
"""

from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

import torch
import torch.nn as nn

#: the value ``bridge_kind`` carries in an interface header for this module
BRIDGE_KIND = "fork_swiglu_cond"

#: ``lambda`` for the closed form, one decade and a half of it (1e-2 .. 1e4).
#: Features are standardised and divided by the square root of their own width,
#: so the diagonal of the system sits at 1 and this range really does straddle
#: "no regularisation at all" and "answer almost nothing".
DEFAULT_RIDGE_LAMBDA_GRID: tuple[float, ...] = tuple(
    float(10.0 ** (-2.0 + 6.0 * index / 12.0)) for index in range(13)
)

#: how many remembered scenes the closed form may keep.  The dual solve costs
#: nothing at this size; the stored design rows are the price, and they are paid
#: once per interface and written to the same file as its weights.
DEFAULT_CLOSED_FORM_MAX_ROWS = 12

#: how many directions a residual answer may point in.  The closed form already
#: lives inside the span of the remembered rows, so a rank at or above the row
#: ceiling above reproduces it exactly and only the residual is clipped.
DEFAULT_OUTPUT_RANK_MAX = 24

#: the residual block.  Width, learning rate, weight decay and how often the
#: held-out answer is scored are knobs, not measurements of any model.
DEFAULT_RESIDUAL_HIDDEN = 128
DEFAULT_RESIDUAL_LR = 3.0e-3
DEFAULT_RESIDUAL_WEIGHT_DECAY = 1.0e-3
DEFAULT_RESIDUAL_EVAL_EVERY = 8

#: how far one adaptive step may move the answer, as a fraction of a teacher row.
#: A knob, not a measurement of any model: see :func:`residual_step_gain`.
DEFAULT_RESIDUAL_STEP_FRACTION = 0.1

#: the two kinds of residual block, so the production path and the bench compare
#: them side by side instead of one of them being assumed better
RESIDUAL_SWIGLU = "swiglu"
RESIDUAL_MLP = "mlp"


# --------------------------------------------------------------------------- #
# shared maths: one feature row, one standardisation, one solve
# --------------------------------------------------------------------------- #
def resample_tokens(rows: torch.Tensor, n_out: int) -> torch.Tensor:
    """Move the token axis of ``[n, L, D]`` to ``n_out`` slots, linearly."""
    if int(rows.shape[1]) == int(n_out):
        return rows.contiguous()
    moved = rows.permute(0, 2, 1).contiguous()
    out = nn.functional.interpolate(
        moved, size=int(n_out), mode="linear", align_corners=False
    )
    return out.permute(0, 2, 1).contiguous()


def feature_rows(sequences: torch.Tensor, n_tokens: int) -> torch.Tensor:
    """One ridge feature row per tap: resampled slots, mean and last token.

    The slots carry the sequence, the two pooled rows carry the summary a
    conditioning vector is mostly made of.  The width is ``(n_tokens + 2) * D``,
    derived from what was handed in, so the same rows describe a 32-wide fixture
    and a 2560-wide tap without either one being declared anywhere.
    """
    seq = sequences if int(sequences.dim()) == 3 else sequences.reshape(1, -1, int(sequences.shape[-1]))
    seq = seq.to(torch.float32)
    slots = resample_tokens(seq, int(n_tokens)).reshape(int(seq.shape[0]), -1)
    return torch.cat((slots, seq.mean(dim=1), seq[:, -1]), dim=1)


def feature_row(sequence: torch.Tensor, n_tokens: int) -> torch.Tensor:
    """:func:`feature_rows` for a single ``[L, D]`` tap."""
    return feature_rows(sequence.unsqueeze(0), int(n_tokens))[0]


def standardize(features: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Centre every column, then divide by its spread and the square root of the width.

    The design Gram matrix then sits with a diagonal near 1, which is what lets
    one ``lambda`` grid mean the same thing for a 40-feature toy tap and a 197k
    -feature real one.
    """
    mean = features.mean(dim=0)
    spread = features.std(dim=0, unbiased=False)
    inv_scale = (1.0 / spread.clamp_min(1e-6)) / (float(features.shape[-1]) ** 0.5)
    return mean, inv_scale, (features - mean) * inv_scale


def column_scale(targets: torch.Tensor) -> torch.Tensor:
    """One scale per answer column, so no wide-output half drowns the rest."""
    return targets.detach().pow(2).mean(dim=0).sqrt().clamp_min(1e-6)


def loo_reference(answers: torch.Tensor) -> float:
    """What "answer with nothing at all" costs, in a leave-one-out score's units.

    A leave-one-out number on its own cannot be read.  The dual solve answers a
    centred design whose columns have each been divided by their own amplitude,
    so one solved row is worth whatever one answer row happens to be worth --
    and the 07:52 box showed a ``loo_relative_error`` of 213.89 on a replay whose
    answers were large enough that the same arithmetic reads as honest two
    chapters later.  Dividing by the cost of replying with zero turns it into a
    ratio: under one means the solve travels, above one means a stranger gets
    answered worse than by saying nothing at all.
    """
    try:
        value = float(answers.detach().to(torch.float32).pow(2).mean().item())
    except (RuntimeError, TypeError, ValueError):  # pragma: no cover - no tensor
        return 0.0
    return value if math.isfinite(value) and value > 0.0 else 0.0


def loo_over_reference(loo: Any, reference: Any) -> "float | None":
    """A leave-one-out error restated against answering with nothing."""
    try:
        score = float(loo)
        floor = float(reference)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(score) or not math.isfinite(floor) or floor <= 0.0:
        return None
    return score / floor


def ridge_dual_solve(
    design: torch.Tensor,
    scaled: torch.Tensor,
    lambdas: Sequence[float] = DEFAULT_RIDGE_LAMBDA_GRID,
    loo_ceiling: "float | None" = None,
) -> dict[str, Any]:
    """``(X X^T + lambda I)^-1 Y`` over a log grid, the grid point by leave-one-out.

    The hat matrix of a ridge is ``X (X^T X + lambda I)^-1 X^T`` and its diagonal
    is exactly what one remembered scene contributes to its own answer, so the
    leave-one-out error falls out of the same solve instead of a refit per row.

    ``loo_ceiling`` is how far that score may run past "answer with nothing"
    before the solve counts as memory rather than generalisation.  It changes no
    choice -- the cheapest leave-one-out grid point is still the one taken, and a
    caller that never names a ceiling gets the numbers it always got -- it only
    reports ``overfit``, so a caller may refuse to draw with a solve that answers
    a stranger worse than a blank sheet would.
    """
    gram = design @ design.transpose(0, 1)
    identity = torch.eye(int(gram.shape[0]), dtype=torch.float32, device=gram.device)
    best: tuple[float, float, torch.Tensor] | None = None
    reference = loo_reference(scaled)
    for value in lambdas:
        try:
            inverse = torch.linalg.inv(gram + float(value) * identity)
        except Exception:
            continue
        coef = inverse @ scaled
        residual = scaled - gram @ coef
        if int(gram.shape[0]) > 1:
            hat = (gram @ inverse).diagonal()
            score = float(
                ((residual / (1.0 - hat.unsqueeze(-1)).clamp_min(1e-3)).pow(2).mean()).item()
            )
        else:
            score = float(residual.pow(2).mean().item())
        if not math.isfinite(score):
            continue
        if best is None or score < best[1]:
            best = (float(value), score, coef)
    if best is None:
        rows, cols = int(design.shape[0]), int(scaled.shape[1])
        return {
            "coef": torch.zeros((rows, cols), dtype=torch.float32, device=scaled.device),
            "lambda": float(lambdas[-1]) if lambdas else 0.0,
            "loo_error": None,
            "degenerate": True,
            "loo_reference": reference or None,
            "loo_ratio": None,
            "overfit": False,
        }
    ratio = loo_over_reference(best[1], reference)
    try:
        ceiling = None if loo_ceiling is None else float(loo_ceiling)
    except (TypeError, ValueError):
        ceiling = None
    if ceiling is not None and not math.isfinite(ceiling):
        ceiling = None
    overfit = bool(
        ratio is not None and ceiling is not None and ceiling >= 0.0 and ratio > ceiling
    )
    return {
        "coef": best[2],
        "lambda": best[0],
        "loo_error": best[1],
        "degenerate": False,
        "loo_reference": reference or None,
        "loo_ratio": ratio,
        "overfit": overfit,
    }


def ridge_dirs(design: torch.Tensor, max_dirs: int = DEFAULT_CLOSED_FORM_MAX_ROWS) -> torch.Tensor:
    """Dual coordinates of the remembered span, most explained first.

    A residual only needs to speak where the closed form could not, and the
    closed form can only ever speak inside the span of the remembered taps.  The
    rows are kept in dual form on purpose: a tap reads that span as
    ``kernel @ dirs`` with ``kernel = design @ design^T``, so no ``[F, B]`` basis
    has to exist anywhere but in the matmul.
    """
    gram = design @ design.transpose(0, 1)
    try:
        values, vectors = torch.linalg.eigh(gram)
    except Exception:
        return torch.zeros((int(gram.shape[0]), 1), dtype=torch.float32)
    order = torch.argsort(values, descending=True)
    values = values[order].clamp_min(1e-8)
    vectors = vectors[:, order]
    rows = int(design.shape[0])
    keep = max(1, min(rows - 1 if rows > 1 else 1, int(max_dirs)))
    return (vectors[:, :keep] / values[:keep].sqrt()).contiguous()


def output_basis(scaled_targets: torch.Tensor) -> torch.Tensor:
    """Orthonormal directions of the solved answers, widest first.

    ``min(N, T)`` columns at most, so the span of the rows is kept whole: the
    closed form answers every new tap as a combination of those same rows, which
    means this basis describes it exactly while a residual is free to add to it.
    """
    try:
        _, _, rows_v = torch.linalg.svd(scaled_targets, full_matrices=False)
    except Exception:
        return torch.zeros((int(scaled_targets.shape[-1]), 0), dtype=torch.float32)
    return rows_v.transpose(0, 1).contiguous()


def scale_output_basis(
    basis: torch.Tensor,
    target_scale: torch.Tensor,
) -> "tuple[torch.Tensor, torch.Tensor]":
    """Teacher-unit directions, re-stated so one unit is one RMS of a row.

    A residual that answers as coefficients against an orthonormal basis can
    express every remembered answer, yet an adaptive optimiser moves a coefficient
    about one learning rate per step no matter how wide that coefficient's
    direction is: spread over a hundred thousand coordinates, a column carries a
    few thousandths of itself per coordinate, so the walk advances a few
    thousandths of the answer per step and a fit that *could* learn in fifty steps
    spends four hundred saying nothing (measured on a nine-scene replay: 79 batched
    steps reached ``delta_cos_cond`` 0.55 where the dense head it replaced reached
    0.83 in 25).

    Dividing each column by its own RMS puts a coefficient in units of the
    teacher row's amplitude, which is the same speed a dense head had and names no
    width.  The paired gains are what a closed-form coefficient has to be
    multiplied by to answer identically through the re-stated basis; a caller that
    keeps its own closed form ignores them.
    """
    flat = int(basis.shape[0])
    width = int(basis.shape[1])
    if flat <= 0 or width <= 0:
        return basis, torch.ones((1, max(0, width)), dtype=torch.float32)
    scaled = basis * target_scale.reshape(-1, 1).to(basis.dtype)
    gains = scaled.pow(2).mean(dim=0, keepdim=True).sqrt()
    live = gains > 0
    safe = torch.where(live, gains, torch.ones_like(gains))
    return (torch.where(live, scaled / safe, torch.zeros_like(scaled)).contiguous(), gains)


def half_cosines(
    answers: torch.Tensor,
    targets: torch.Tensor,
    cond_width: int,
) -> "tuple[float, float]":
    """Mean row cosine for each half of a flat answer, scored apart.

    The two halves of a conditioning row are wildly different sizes, so a single
    cosine over the whole flat row is decided by whichever half is wider and the
    narrower answer is never asked at all.  Scoring them apart is how a solve
    that only moved the wide half is caught.  An absent half scores zero, which
    leaves any comparison between two answers of the same shape unchanged.
    """
    def score(part: torch.Tensor, whole: torch.Tensor) -> float:
        if int(part.shape[-1]) < 1 or int(part.shape[0]) < 1:
            return 0.0
        values = torch.nn.functional.cosine_similarity(part, whole, dim=-1)
        if not bool(torch.isfinite(values).all()):
            return float("nan")
        return float(values.mean().item())

    flat = int(answers.shape[-1])
    edge = max(0, min(int(cond_width), flat))
    if not (0 < edge < flat):
        return (score(answers, targets), 0.0)
    return (
        score(answers[:, :edge], targets[:, :edge]),
        score(answers[:, edge:], targets[:, edge:]),
    )


def block_output_basis(
    scaled_targets: torch.Tensor,
    cond_width: int,
    rank_ceiling: int,
) -> torch.Tensor:
    """One half's directions at a time, pasted back at the offset they belong to.

    A single sweep over a whole flat answer finds the directions carrying the
    most energy anywhere in the row, and a conditioning half far wider than the
    pooled half owns that energy: on a twelve-scene replay every column of a
    joint sweep came out of the conditioning half, so a rank-limited residual
    could only guess at the pooled answer it shares the same coefficients with
    (measured -- a dense residual reached ``delta_cos_pooled`` 0.77 on those
    pairs, the joint sweep 0.43).  Sweeping each half alone and pasting the
    directions where they belong keeps both halves answerable at one rank.  A
    half nobody filled, or a half with no room left in the ceiling, contributes
    no column, and no width of any model is named.
    """
    flat_total = int(scaled_targets.shape[-1])
    ceiling = max(0, int(rank_ceiling))
    if flat_total <= 0 or ceiling <= 0:
        return torch.zeros((flat_total, 0), dtype=torch.float32)
    edge = max(0, min(int(cond_width), flat_total))
    halves = [(0, edge), (edge, flat_total)] if 0 < edge < flat_total else [(0, flat_total)]
    share = max(1, ceiling // len(halves))
    columns: list[torch.Tensor] = []
    for start, stop in halves:
        if stop <= start:
            continue
        piece = output_basis(scaled_targets[:, start:stop])
        keep = min(int(piece.shape[1]), share)
        if keep <= 0:
            continue
        padded = torch.zeros(
            (flat_total, keep), dtype=torch.float32, device=scaled_targets.device
        )
        padded[start:stop, :keep] = piece[:, :keep]
        columns.append(padded)
    if not columns:
        return torch.zeros((flat_total, 0), dtype=torch.float32)
    return torch.cat(columns, dim=1).contiguous()


# --------------------------------------------------------------------------- #
# the residual blocks
# --------------------------------------------------------------------------- #
class ResidualMlp(nn.Module):
    """LayerNorm -> Linear -> SiLU -> Linear, the last layer zero."""

    def __init__(self, width_in: int, width_out: int, hidden: int) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(int(width_in))
        self.down = nn.Linear(int(width_in), int(hidden))
        self.up = nn.Linear(int(hidden), int(width_out))
        nn.init.zeros_(self.up.weight)
        nn.init.zeros_(self.up.bias)

    def opening(self, features: torch.Tensor) -> torch.Tensor:
        """What the closing layer reads, so its width can be measured."""
        return nn.functional.silu(self.down(self.norm(features)))

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.up(self.opening(features))


class ResidualSwiglu(nn.Module):
    """The same block as a SwiGLU feed-forward: gate and up open, down zero."""

    def __init__(self, width_in: int, width_out: int, hidden: int) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(int(width_in))
        self.gate = nn.Linear(int(width_in), int(hidden))
        self.up = nn.Linear(int(width_in), int(hidden))
        self.down = nn.Linear(int(hidden), int(width_out))
        nn.init.zeros_(self.down.weight)
        nn.init.zeros_(self.down.bias)

    def opening(self, features: torch.Tensor) -> torch.Tensor:
        normed = self.norm(features)
        return nn.functional.silu(self.gate(normed)) * self.up(normed)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.down(self.opening(features))


def residual_block(kind: str, width_in: int, width_out: int, hidden: int) -> nn.Module:
    if str(kind) == RESIDUAL_MLP:
        return ResidualMlp(width_in, width_out, hidden)
    return ResidualSwiglu(width_in, width_out, hidden)


def block_hidden_width(block: nn.Module) -> int:
    """How many numbers one answer is a dot product over.

    The closing matrix is the one that was zeroed, so its input width is the fan
    the first adaptive step inflates against -- and the two blocks spell it
    differently, which is the only thing either of them is asked here.
    """
    for name in ("down", "up"):
        layer = getattr(block, name, None)
        weight = getattr(layer, "weight", None)
        if weight is not None and int(weight.dim()) == 2:
            return int(weight.shape[1])
    return 1


def residual_step_gain(
    block: nn.Module,
    features: torch.Tensor,
    row_unit: torch.Tensor,
    basis: torch.Tensor,
    step_rate: Any,
    fraction: float = DEFAULT_RESIDUAL_STEP_FRACTION,
) -> float:
    """Turn a zero-initialised residual down until one step is a row-sized nudge.

    An adaptive optimiser moves a weight one learning rate whatever the gradient
    says -- bias correction makes the very first step exactly ``rate`` on every
    coordinate -- so the answer a closing layer writes jumps by
    ``rate * sqrt(hidden * rank) * rms(opening) * column_rms`` in one go.  A
    dense head pays that against the rows it produces; a residual pays it into a
    basis already restated to a teacher row's amplitude, so the same number is a
    different multiple of the answer every time the teacher moves.

    The session fixture measured what that costs: teacher rows of RMS 0.030, a
    first step that answered 0.636, and ``loss_clip`` climbing 2.9 -> 468 -> 3739
    while the raw cosine looked busy.  Twenty row amplitudes per step is not a
    descent, and no single learning rate fixes it either, because the loss is
    scale-free in exactly the half that a fixed step is not.

    Dividing that reach out of the branch costs one float and puts a step at
    ``fraction`` of a teacher row at any width, at any rate and at any answer
    scale.  Nothing to divide by -- no rate, no row scale, a dead opening --
    leaves the branch exactly as it was, which is what an unsolved bridge knows.
    """
    try:
        rate = float(step_rate)
        want = float(fraction)
    except (TypeError, ValueError):
        return 1.0
    if not (math.isfinite(rate) and rate > 0.0 and math.isfinite(want) and want > 0.0):
        return 1.0
    unit = float(row_unit.reshape(-1).mean().item()) if int(row_unit.numel()) else 0.0
    if not (math.isfinite(unit) and unit > 0.0):
        return 1.0
    columns = basis.detach().pow(2).mean(dim=0).sqrt()
    alive = columns[columns > 0.0]
    column_rms = float(alive.mean().item()) if int(alive.numel()) else 0.0
    if not (math.isfinite(column_rms) and column_rms > 0.0):
        return 1.0
    try:
        plane = next(block.parameters()).dtype
        with torch.no_grad():
            opened = block.opening(features.detach().to(plane))
        reach = float(opened.pow(2).mean().sqrt().item())
    except Exception:
        return 1.0
    fan = (max(1, int(block_hidden_width(block))) * max(1, int(basis.shape[1]))) ** 0.5
    sensitivity = rate * fan * reach * column_rms
    if not (math.isfinite(sensitivity) and sensitivity > 0.0):
        return 1.0
    gain = want * unit / sensitivity
    return gain if (math.isfinite(gain) and gain > 0.0) else 1.0


# --------------------------------------------------------------------------- #
# the bridge
# --------------------------------------------------------------------------- #
class ForkSwigluCondBridge(nn.Module):
    """``T_empty`` plus a closed-form ridge plus a zero-initialised residual.

    The public face is the one :class:`~xmoe_rw.interface_lora.SdxlCondBridge`
    already has -- ``deltas`` / ``forward(hidden, base) -> prompt_embeds, pooled``
    / ``alpha`` / ``off`` -- so the RW bank, the distill loss, the guard and the
    fork pool all keep working without knowing which bridge they are holding.
    ``alpha == 0`` gives strictly zero output, which is what "CLIP removed, the
    interface has not been taught yet" looks like downstream.

    Every closed-form tensor is a *buffer* of a fixed capacity shape, so one
    turn's solve can be copied into another bank through
    ``ColdExpertCloneBank.apply_tensor_payload`` whatever the number of scenes
    solved from was: rows that were never solved stay zero and answer nothing.
    """

    cond_bridge_marker = True

    def __init__(
        self,
        dim_anchor: int,
        *,
        n_prompt_tokens: int = 77,
        prompt_dim: int = 2048,
        pooled_dim: int = 1280,
        n_latents: int = 64,
        latent_dim: int = 256,
        heads: int = 4,
        alpha: float = 0.0,
        ridge_rows: int = DEFAULT_CLOSED_FORM_MAX_ROWS,
        output_rank: int = DEFAULT_OUTPUT_RANK_MAX,
        residual_hidden: int = DEFAULT_RESIDUAL_HIDDEN,
        residual_kind: str = RESIDUAL_SWIGLU,
    ) -> None:
        super().__init__()
        if int(dim_anchor) <= 0 or int(n_prompt_tokens) <= 0:
            raise ValueError("dim_anchor and n_prompt_tokens must be positive")
        self.dim_anchor = int(dim_anchor)
        self.n_prompt_tokens = int(n_prompt_tokens)
        self.prompt_dim = int(prompt_dim)
        self.pooled_dim = int(pooled_dim)
        self.n_latents = int(n_latents)
        self.latent_dim = int(latent_dim)
        self.heads = int(heads)
        self.ridge_rows = max(1, int(ridge_rows))
        self.output_rank = max(1, int(output_rank))
        self.residual_hidden = max(1, int(residual_hidden))
        self.residual_kind = str(residual_kind)
        self.feature_count = (self.n_prompt_tokens + 2) * self.dim_anchor
        self.cond_width = self.n_prompt_tokens * self.prompt_dim
        self.flat_width = self.cond_width + self.pooled_dim

        # ``deform`` / ``deform_gain`` keep the names the procrustes initialiser
        # reaches for, and are the identity while the gain sits at zero.
        self.deform = nn.Linear(self.dim_anchor, self.dim_anchor, bias=False)
        nn.init.zeros_(self.deform.weight)
        self.deform_gain = nn.Parameter(torch.tensor(0.0))
        self.alpha = nn.Parameter(torch.tensor(float(alpha)))
        self.residual = residual_block(
            self.residual_kind, self.ridge_rows, self.output_rank, self.residual_hidden
        )

        self.register_buffer("anchor_cond", torch.zeros(self.n_prompt_tokens, self.prompt_dim))
        self.register_buffer("anchor_pooled", torch.zeros(self.pooled_dim))
        self.register_buffer("ridge_feature_mean", torch.zeros(self.feature_count))
        self.register_buffer("ridge_feature_inv_scale", torch.ones(self.feature_count))
        self.register_buffer("ridge_design", torch.zeros(self.ridge_rows, self.feature_count))
        self.register_buffer("ridge_coef", torch.zeros(self.ridge_rows, self.output_rank))
        #: What the remembered scenes share, in the units ``ridge_coef`` answers
        #: in.  The design is centred, so the coefficients only describe how the
        #: scenes differ; every prompt's common half of a teacher row lives here.
        self.register_buffer("ridge_answer_mean", torch.zeros(self.output_rank))
        self.register_buffer("ridge_dirs", torch.zeros(self.ridge_rows, self.ridge_rows))
        self.register_buffer("out_basis", torch.zeros(self.flat_width, self.output_rank))
        self.register_buffer("ridge_n_rows", torch.zeros((), dtype=torch.int64))
        self.register_buffer("ridge_solved", torch.zeros((), dtype=torch.bool))
        #: The residual's amplitude dial, set with the closed form: see
        #: :func:`residual_step_gain`.  1.0 is a branch never solved.
        self.register_buffer("residual_gain", torch.ones(()))

    # ------------------------------------------------------------------ hygiene
    def _apply(self, fn: Any, recurse: bool = True) -> torch.Tensor:
        """Move buffers by device only; their precision is the answer itself.

        A bank gets cast to the half the card likes, and a 200k-wide design row
        stored in half precision loses the very kernel the solve just computed.
        Parameters follow the plane as always; buffers keep the dtype they were
        made with.
        """
        wanted = {name: buffer.dtype for name, buffer in self.named_buffers()}
        module = super()._apply(fn, recurse=recurse)
        # ``copy_`` only ever casts into whatever the destination already is, so
        # keeping precision means putting a fresh tensor back into the slot.
        for name, buffer in list(self._buffers.items()):
            keep = wanted.get(name)
            if buffer is not None and keep is not None and buffer.dtype is not keep:
                self._buffers[name] = buffer.to(keep)
        return module

    @property
    def plane_dtype(self) -> torch.dtype:
        return self.deform.weight.dtype

    @property
    def solved(self) -> bool:
        return bool(self.ridge_solved.item())

    def off(self) -> None:
        self.alpha.data.fill_(0.0)

    def deform_context(self, hidden: torch.Tensor) -> torch.Tensor:
        """Upstream residual deformation; identity while ``deform_gain == 0``."""
        plane = self.deform.weight.dtype
        if hidden.dtype is not plane:
            hidden = hidden.to(plane)
        return hidden + torch.tanh(self.deform_gain) * self.deform(hidden)

    # ------------------------------------------------------------- closed form
    def set_anchor(
        self,
        cond: torch.Tensor | None,
        pooled: torch.Tensor | None,
    ) -> dict[str, bool]:
        """Remember what the encoder answers for nothing, at this geometry."""
        set_rows = {"cond": False, "pooled": False}
        with torch.no_grad():
            if isinstance(cond, torch.Tensor):
                moved = cond.detach().to(torch.float32).reshape(
                    self.n_prompt_tokens, self.prompt_dim
                )
                self.anchor_cond.copy_(moved)
                set_rows["cond"] = True
            if isinstance(pooled, torch.Tensor):
                moved = pooled.detach().to(torch.float32).reshape(self.pooled_dim)
                self.anchor_pooled.copy_(moved)
                set_rows["pooled"] = True
        return set_rows

    def fit_closed_form(
        self,
        features: torch.Tensor,
        targets: torch.Tensor,
        *,
        baseline: "tuple[torch.Tensor | None, torch.Tensor | None] | None" = None,
        lambdas: Sequence[float] = DEFAULT_RIDGE_LAMBDA_GRID,
        max_rows: int | None = None,
        step_rate: Any = None,
        loo_ceiling: "float | None" = None,
    ) -> dict[str, Any]:
        """Solve the ridge for these rows and install it, in place.

        ``features`` is ``[N, feature_count]`` and ``targets`` is
        ``[N, flat_width]`` holding the *difference from the empty condition*,
        which is the only part a prompt explains; ``baseline`` is the empty
        condition itself and lands on the anchor buffers the output is built on.

        The solved coefficients carry only the difference *between* scenes; the
        mean of the answers is installed beside them as ``ridge_answer_mean`` so
        the shared half of a teacher row survives a centred design.  A solve that
        answers its own rows worse than that shared answer is dropped in favour of
        it, which is why an over-fitted lambda can no longer open the gate on
        scatter.
        """
        if baseline is not None:
            self.set_anchor(baseline[0], baseline[1])
        empty_report = {
            "solved": False,
            "rows": 0,
            "lambda": None,
            "loo_relative_error": None,
            "loo_relative_ratio": None,
            #: every path reports the same keys, so a caller can read the numbers
            #: it starts from whether or not this solve happened
            "flat_cos_cond": None,
            "flat_cos_pooled": None,
            "mean_floor": False,
            "overfit_skipped": False,
            "reason": "",
        }
        feats = features.detach().to(torch.float32)
        tgts = targets.detach().to(torch.float32)
        if int(feats.dim()) != 2 or int(tgts.dim()) != 2:
            return dict(empty_report, reason="rows must be matrices")
        if int(feats.shape[0]) < 1 or int(feats.shape[0]) != int(tgts.shape[0]):
            return dict(empty_report, reason="feature and target counts disagree")
        if int(feats.shape[1]) != self.feature_count:
            return dict(empty_report, reason="a feature row is not this bridge's width")
        if int(tgts.shape[1]) != self.flat_width:
            return dict(empty_report, reason="an answer row is not this bridge's width")
        ceiling = self.ridge_rows if max_rows is None else max(1, min(int(max_rows), self.ridge_rows))
        rows = min(int(feats.shape[0]), ceiling)
        feats, tgts = feats[:rows], tgts[:rows]
        if not bool(torch.isfinite(feats).all()) or not bool(torch.isfinite(tgts).all()):
            return dict(empty_report, rows=rows, reason="a row is not finite")
        mean, inv_scale, design = standardize(feats)
        scale = column_scale(tgts)
        scaled = tgts / scale
        basis = block_output_basis(scaled, self.cond_width, self.output_rank)
        width = min(int(basis.shape[1]), self.output_rank)
        basis = basis[:, :width]
        if int(basis.shape[1]) < 1:
            return dict(empty_report, rows=rows, reason="the answers have no direction")
        # The residual and the closed form share these columns, so the pair is
        # installed together: directions restated in units of a row's amplitude,
        # and the coefficients re-stated to answer the same thing through them.
        normalised, gains = scale_output_basis(basis, scale)
        # Centring one remembered scene, or N copies of one scene, leaves every
        # design row at zero, and a zero design answers the same thing for every
        # tap: the closed form has no direction to follow, so it is not solved.
        # Its answer *space* is still installed below, because that is what the
        # residual reads -- without a basis the gate would sit at zero forever
        # (alpha multiplies a delta that is itself exactly zero, so neither the
        # gate nor the walk has anywhere to step out from).
        follows = rows >= 2 and bool(design.any())
        # The design is centred, so its coefficients can only ever answer what
        # these scenes *differ* in: the part every prompt shares -- the anchor
        # slot, the padding rows, the loud half of the feature axis -- sits in
        # the mean of the answers, and a centred solve throws that mean away.
        # The 20:59 box measured the cost of throwing it away: the installed
        # solve answered its own twelve scenes at ``delta_cos_cond`` 0.379 where
        # simply replying with the mean of those scenes reached 0.664, and the
        # pre-draw walk then spent 331 steps climbing out of a hole the solve had
        # dug for it.  Keeping that mean as an intercept puts the shared half back
        # inside the gate, where a tap that explains nothing still costs nothing.
        answer_rows = scaled @ basis
        mean_answer = (
            answer_rows.mean(dim=0, keepdim=True)
            if follows
            else torch.zeros((1, width), dtype=torch.float32, device=design.device)
        )
        if follows:
            # The ceiling has to reach the solver: it changes no choice of lambda,
            # it only reports ``overfit``, and a report nobody forwards is a guard
            # that never fired -- which is how the 07:20 solve, leave-one-out
            # 7475.53 over the cost of silence, was installed and graduated.
            solved = ridge_dual_solve(
                design,
                answer_rows - mean_answer,
                lambdas,
                loo_ceiling=loo_ceiling,
            )
        else:
            solved = {
                "coef": torch.zeros((rows, width), dtype=torch.float32, device=design.device),
                "lambda": None,
                "loo_error": None,
                "degenerate": True,
                "loo_reference": None,
                "loo_ratio": None,
                "overfit": False,
            }
        coef = solved["coef"]
        #: The leave-one-out ratio says this solve only remembered its own rows.
        #  Dropping the coefficients -- but keeping the answer space and the mean
        #  this solve was built around -- is the same move the intercept floor
        #  below makes on a solve that scatters its rows, and for the same price:
        #  a tap gets the answer every scene shares instead of a guess that costs
        #  more than silence, which is what the 07:52 fork drew for three
        #  chapters on the strength of a ``loo_relative_error`` of 7475.53.
        overfit_skipped = bool(solved.get("overfit"))
        if overfit_skipped:
            coef = torch.zeros_like(coef)
        # A solve that answers the very rows it was fitted on worse than "reply
        # with what the scenes share" is scattering them, not following them:
        # near-duplicate taps under a small lambda do exactly that, and the gate
        # would open on the scatter.  Falling back to the intercept costs nothing,
        # because the intercept is this solve's own constant term.
        flat_cos_cond: float | None = None
        flat_cos_pooled: float | None = None
        mean_floor = False
        if follows:
            scale_row = scale.reshape(1, -1)

            def restated(answer_basis: torch.Tensor) -> torch.Tensor:
                return (answer_basis @ basis.transpose(0, 1)) * scale_row

            graded = half_cosines(
                restated((design @ design.transpose(0, 1)) @ coef + mean_answer),
                tgts,
                self.cond_width,
            )
            constant = half_cosines(
                restated(mean_answer).expand(rows, int(tgts.shape[1])),
                tgts,
                self.cond_width,
            )
            flat_cos_cond, flat_cos_pooled = graded
            if (
                math.isfinite(graded[0] + graded[1])
                and math.isfinite(constant[0] + constant[1])
                and (graded[0] + graded[1]) < (constant[0] + constant[1])
            ):
                coef = torch.zeros_like(coef)
                mean_floor = True
                flat_cos_cond, flat_cos_pooled = constant
        with torch.no_grad():
            self.ridge_feature_mean.copy_(mean)
            self.ridge_feature_inv_scale.copy_(inv_scale)
            self.ridge_design.zero_()
            self.ridge_coef.zero_()
            self.ridge_answer_mean.zero_()
            self.ridge_dirs.zero_()
            self.out_basis.zero_()
            if follows:
                self.ridge_design[:rows].copy_(design)
                self.ridge_coef[:rows, :width].copy_(coef * gains)
                self.ridge_answer_mean[:width].copy_((mean_answer * gains).reshape(-1))
                dirs = ridge_dirs(design, self.ridge_rows)
                self.ridge_dirs[: int(dirs.shape[0]), : int(dirs.shape[1])].copy_(dirs)
            self.out_basis[:, :width].copy_(normalised)
            self.ridge_n_rows.fill_(rows)
            self.ridge_solved.fill_(follows and not bool(solved["degenerate"]))
            #: Bake the dial while the solve is known.  The residual reads the
            #: same span, so its first step is measured against the rows this
            #: solve just installed -- one row's worth of change, whatever the
            #: rate, the width or the teacher's amplitude happens to be.
            self.residual_gain.fill_(
                residual_step_gain(
                    self.residual,
                    (design @ self.ridge_design.transpose(0, 1)) @ self.ridge_dirs,
                    scale,
                    self.out_basis,
                    step_rate,
                )
            )
        solved_fit = follows and not bool(solved["degenerate"])
        gain = float(self.residual_gain.detach().item())
        if solved_fit:
            reason = (
                "leave-one-out says this solve only remembered its own rows"
                if overfit_skipped
                else ""
            )
        elif rows < 2:
            reason = "one scene cannot say what a prompt adds"
        elif not bool(design.any()):
            reason = "the scenes do not differ"
        else:
            reason = "degenerate"
        return {
            "solved": solved_fit,
            "rows": int(rows),
            "lambda": solved["lambda"],
            "loo_relative_error": solved["loo_error"],
            "loo_relative_ratio": solved.get("loo_ratio"),
            "feature_count": int(self.feature_count),
            "output_rank": int(width),
            "residual_gain": gain,
            #: what the installed closed form answers on the rows it was just
            #: fitted on, half by half -- the number the walk starts from
            "flat_cos_cond": flat_cos_cond,
            "flat_cos_pooled": flat_cos_pooled,
            "mean_floor": mean_floor,
            "overfit_skipped": overfit_skipped,
            "reason": reason,
        }

    # ---------------------------------------------------------------- forwards
    def kernel(self, hidden: torch.Tensor) -> torch.Tensor:
        """A tap against the remembered scenes, in the span of the solve."""
        context = self.deform_context(hidden)
        if int(context.dim()) == 2:
            context = context.unsqueeze(0)
        features = feature_rows(context, self.n_prompt_tokens)
        design = (features - self.ridge_feature_mean) * self.ridge_feature_inv_scale
        return design @ self.ridge_design.transpose(0, 1)

    def delta_parts(self, hidden: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """What the prompt adds to ``T_empty``, before the gate and the anchor.

        Split out because the gate has to buy *this* half.  The empty answer is
        an amplitude the encoder already pays for every prompt, and a gate that
        scales it as well leaves the difference ``out - T_empty`` holding a mix
        of the anchor and the delta -- the 8002 box measured a solved ridge
        (in-sample ``delta_cos_cond`` 0.92) reporting ``delta_cos_cond`` of
        ``-0.09`` for exactly that reason, while its raw cosine stayed at 0.94.
        """
        rows_like = self.kernel(hidden)
        batch = int(rows_like.shape[0])
        # The closed form lives in float32 buffers; the residual is a parameter
        # and follows the plane, which on a half-precision card is not float32.
        plane = self.plane_dtype
        span = (rows_like @ self.ridge_dirs).to(plane)
        residual = self.residual(span).to(torch.float32) * self.residual_gain
        # The shared half of the answer belongs to the delta, not to the anchor:
        # it is what these prompts add to nothing on average, which the gate is
        # free to scale down, while the anchor is the amplitude the encoder pays
        # for even an empty prompt.
        flat_coef = (
            rows_like @ self.ridge_coef
            + self.ridge_answer_mean.unsqueeze(0)
            + residual
        )
        flat = flat_coef @ self.out_basis.transpose(0, 1)
        return (
            flat[:, : self.cond_width].reshape(batch, self.n_prompt_tokens, self.prompt_dim),
            flat[:, self.cond_width :].reshape(batch, self.pooled_dim),
        )

    def deltas(self, hidden: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """``T_empty + delta`` without the gate, in the ``[B, S, D]`` layout."""
        delta_cond, delta_pooled = self.delta_parts(hidden)
        dtype = self.plane_dtype
        cond_out = (self.anchor_cond.unsqueeze(0) + delta_cond).to(dtype)
        pooled_out = (self.anchor_pooled.unsqueeze(0) + delta_pooled).to(dtype)
        return cond_out, pooled_out

    def forward(
        self,
        hidden: torch.Tensor,
        base: "tuple[torch.Tensor, torch.Tensor] | None" = None,
    ) -> dict[str, Any]:
        delta_cond, delta_pooled = self.delta_parts(hidden)
        gate = self.alpha
        # The anchor rides outside the gate: an answer scaled by a gate is a
        # conditioning vector whose *empty-condition difference* is no longer
        # the part a prompt explains, and the graduation gate reads that
        # difference.  At a closed form that already answers, keeping the
        # anchor un-scaled is what lets step zero be measured honestly.
        pe = self.anchor_cond.unsqueeze(0) + gate * delta_cond
        pooled = self.anchor_pooled.unsqueeze(0) + gate * delta_pooled
        if base is not None:
            pe = base[0] + pe
            pooled = base[1] + pooled
        plane = self.plane_dtype
        return {
            "prompt_embeds": pe.to(plane),
            "pooled": pooled.to(plane),
            "prompt_embeds_delta": (gate * delta_cond).to(plane),
            "pooled_delta": (gate * delta_pooled).to(plane),
        }

    # --------------------------------------------------------------- geometry
    def bridge_geometry(self) -> dict[str, int]:
        """Everything ``load`` needs to rebuild this bridge without guessing."""
        return {
            "n_prompt_tokens": int(self.n_prompt_tokens),
            "prompt_dim": int(self.prompt_dim),
            "pooled_dim": int(self.pooled_dim),
            "n_latents": int(self.n_latents),
            "latent_dim": int(self.latent_dim),
            "heads": int(self.heads),
            "ridge_rows": int(self.ridge_rows),
            "output_rank": int(self.output_rank),
            "residual_hidden": int(self.residual_hidden),
            "feature_count": int(self.feature_count),
            "flat_width": int(self.flat_width),
        }


def geometry_from_tensors(tensors: Mapping[str, torch.Tensor]) -> dict[str, int]:
    """Recover this bridge's geometry from its own tensor table.

    A file describes the module it came from exactly, so an older or hand-written
    one with no geometry in the header still rebuilds the same shape: the anchor
    rows give both output widths, a design row gives the feature width, and the
    residual's down matrix gives its hidden width.

    Table keys arrive either bare or behind the ``bridge.`` region prefix a
    container gives them, and both spellings are looked for, so this works on a
    saved interface file and on a pool slot's weight table alike.
    """
    found: dict[str, int] = {}

    def shape_of(name: str) -> tuple[int, ...] | None:
        tensor = tensors.get(name)
        if tensor is None:
            tensor = tensors.get(f"bridge.{name}")
        return tuple(int(size) for size in tensor.shape) if tensor is not None else None

    if (sh := shape_of("anchor_cond")) and len(sh) == 2:
        found["n_prompt_tokens"], found["prompt_dim"] = sh[0], sh[1]
    if (sh := shape_of("anchor_pooled")) and len(sh) == 1:
        found["pooled_dim"] = int(sh[0])
    if (sh := shape_of("ridge_coef")) and len(sh) == 2:
        found["ridge_rows"], found["output_rank"] = sh[0], sh[1]
    if (sh := shape_of("ridge_design")) and len(sh) == 2 and found.get("n_prompt_tokens"):
        slots = int(found["n_prompt_tokens"]) + 2
        if slots and int(sh[1]) % slots == 0:
            found["dim_anchor"] = int(sh[1]) // slots
    if (sh := shape_of("residual.gate.weight")) and len(sh) == 2:
        # A SwiGLU block carries its width on the opening side; the closing
        # matrix there holds the answer width, so the gate is the witness.
        found["residual_kind"] = RESIDUAL_SWIGLU
        found["residual_hidden"] = int(sh[0])
    elif (sh := shape_of("residual.down.weight")) and len(sh) == 2:
        found["residual_hidden"] = int(sh[0])
    return found


def bridge_from_row(
    row: Mapping[str, Any], tensors: Mapping[str, torch.Tensor]
) -> ForkSwigluCondBridge:
    """Rebuild one bridge from a stored header plus its tensor table."""
    extra = row.get("extra") or {}
    found = geometry_from_tensors(tensors)

    def pick(key: str, default: int) -> int:
        for source in (extra, found):
            raw = source.get(key)
            if isinstance(raw, (int, float)):
                return int(raw)
        return int(default)

    anchor = pick("dim_anchor", int(row.get("anchor_dim", 0)))
    stored = extra.get("residual_kind", found.get("residual_kind", RESIDUAL_SWIGLU))
    kind = str(stored or RESIDUAL_SWIGLU)
    return ForkSwigluCondBridge(
        anchor,
        n_prompt_tokens=pick("n_prompt_tokens", 77),
        prompt_dim=pick("prompt_dim", 2048),
        pooled_dim=pick("pooled_dim", 1280),
        n_latents=pick("n_latents", 64),
        latent_dim=pick("latent_dim", 256),
        heads=pick("heads", 4),
        ridge_rows=pick("ridge_rows", DEFAULT_CLOSED_FORM_MAX_ROWS),
        output_rank=pick("output_rank", DEFAULT_OUTPUT_RANK_MAX),
        residual_hidden=pick("residual_hidden", DEFAULT_RESIDUAL_HIDDEN),
        residual_kind=kind,
    )


__all__ = [
    "BRIDGE_KIND",
    "DEFAULT_CLOSED_FORM_MAX_ROWS",
    "DEFAULT_OUTPUT_RANK_MAX",
    "DEFAULT_RESIDUAL_EVAL_EVERY",
    "DEFAULT_RESIDUAL_HIDDEN",
    "DEFAULT_RESIDUAL_LR",
    "DEFAULT_RESIDUAL_WEIGHT_DECAY",
    "DEFAULT_RESIDUAL_STEP_FRACTION",
    "DEFAULT_RIDGE_LAMBDA_GRID",
    "ForkSwigluCondBridge",
    "RESIDUAL_MLP",
    "RESIDUAL_SWIGLU",
    "ResidualMlp",
    "ResidualSwiglu",
    "block_output_basis",
    "block_hidden_width",
    "bridge_from_row",
    "column_scale",
    "feature_row",
    "feature_rows",
    "geometry_from_tensors",
    "half_cosines",
    "output_basis",
    "scale_output_basis",
    "resample_tokens",
    "residual_block",
    "residual_step_gain",
    "ridge_dirs",
    "ridge_dual_solve",
    "standardize",
]
