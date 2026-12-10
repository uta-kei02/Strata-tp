"""Read the vessel without touching it, and read *back* into its hidden state.

Two directions live here, and they are deliberately guarded by different
judges.

**Down (neural read-back).**  :class:`ResidualForkExpert` is a low-rank residual
expert over the host's own hidden space::

    delta_h = alpha * up( silu( down( rmsnorm(h) ) ) )
    h_out   = h + delta_h

The IQ3_S body of the 2080 Ti stays read-only: everything this module owns is a
*difference*, held as a slot in :class:`~xmoe_rw.l2_fork_pool.L2ForkPool`
(``track="linguistic_rw"``) and never written into the vessel.  ``alpha`` starts
at exactly ``0.0`` and serving is the exact identity until an *objective* gate
releases it -- an immature fork must not be able to bend a decode at all, so
``forward`` short-circuits rather than adding a float that happens to be small.
The RMSNorm in front of the low-rank path is not decoration: a real 125B
``h_post`` spans roughly ``[-108, +108]`` while ``h_pre`` spans ``[-13, +10]``,
and a down-projection fed raw values that wide is how a distill run gets a
gradient explosion and a sign flip instead of a read-back.

**Up (meta-read).**  :func:`build_meta_map` answers one question cheaply --
which learning forks are even relevant to this turn, how mature are they, and
what should be done with them -- so the thinking model can steer the pool
without ever seeing a weight tensor.  :func:`apply_meta_directive` applies what
the model asks for and *refuses* what it must not: an LLM may archive a fork,
note one, request a fork, or ask for a gate bypass, but the bypass is always
refused, because the only judge of "this fork is good enough to bend a decode"
is the measured loss against the vessel's own ``alpha = 0`` baseline.  Judge
separation here is code, not policy.

Rollback follows the Commit 6 discipline the drawing track already uses
(:class:`xmoe_rw.jit_synthesis.JitGuard`): a step is refused outright if any
gradient is non-finite, the global gradient norm is clipped before ``step()``,
and the snapshot taken around the step carries the optimizer moments as well as
the weights.  On top of that, this trainer compares every accepted step against
the plain-vessel baseline; a step that makes the loss worse, or that fails the
objective reward, is undone in full and the fork keeps ``alpha = 0``.

Covered by ``tests/test_linguistic_rw.py``:

* an immature fork is *exactly* the identity (``max_abs_delta == 0.0``, the same
  tensor), and the trained delta actually flows once the gate is open;
* a step that regresses against the ``alpha = 0`` baseline rolls back and keeps
  ``alpha = 0``; a step that helps is kept, and the gate opens on evidence;
* non-finite input or a poisoned gradient is refused and the weights plus
  moments come back bit for bit;
* ``build_meta_map`` ranks candidates over both tracks and picks
  ``bypass | mature | activate | fork``;
* ``apply_meta_directive`` honours bookkeeping requests and refuses a gate
  bypass, whatever the model asked for.
"""

from __future__ import annotations

import copy
import math
from typing import Any, Callable, Iterable, Mapping, Sequence

import torch
import torch.nn as nn

from .cold_clone_rw import (
    DEFAULT_ANCHOR_DIM,
    DEFAULT_RANK,
    DEFAULT_SEED,
    ColdSlot,
    on_plane,
    sequence_embedding,
)
from .jit_synthesis import JitGuard, _finite_or_none
from .l2_fork_pool import (
    ACTIVE_STATES,
    LIVE_STATES,
    STATE_ARCHIVED,
    STATE_FORKED,
    STATE_GATED_ACTIVE,
    STATE_MATURING,
    TRACKS,
    ForkRecord,
    L2ForkPool,
    L2ForkPoolError,
    key_from_tap,
    normalize_fork_policy,
    normalize_origin_tier,
)

DEFAULT_LINGUISTIC_LR = 2e-3
#: a gate opens only on a measured gain this large over the plain vessel
DEFAULT_GATE_MIN_GAIN = 0.05
#: ... and only once the read-back cosine itself clears this
DEFAULT_GATE_MIN_COS = 0.5
#: a kept step may not make the loss worse by more than this fraction
DEFAULT_REGRESSION_TOL = 0.0
#: meta-map action thresholds
DEFAULT_ACTIVATE_COS = 0.75
DEFAULT_MATURE_COS = 0.45
DEFAULT_BYPASS_FLOOR = 0.15

ACTION_BYPASS = "bypass"
ACTION_MATURE = "mature"
ACTION_ACTIVATE = "activate"
ACTION_FORK = "fork"
ACTIONS: tuple[str, ...] = (ACTION_BYPASS, ACTION_MATURE, ACTION_ACTIVATE, ACTION_FORK)

#: what an LLM may ask the pool for.  Notably absent: anything that opens a gate.
DIRECTIVE_ACTIONS: tuple[str, ...] = (
    "touch",
    "note",
    "prioritize",
    "archive",
    "mature",
    "fork",
    "activate",
    "bypass",
)
#: the request that is always refused, and the reason quoted back
GATE_BYPASS_KEYS = ("bypass_quality_gate", "ignore_quality_gate", "force_activate")
GATE_JUDGE = "the objective gate measures it, the LLM does not"


class LinguisticRwError(RuntimeError):
    """Raised for an unusable read-back fork, baseline, or meta directive."""


# --------------------------------------------------------------------------- #
# scale stabiliser
# --------------------------------------------------------------------------- #
class RmsAnchorNorm(nn.Module):
    """Root-mean-square scaling, so a tap of ``[-108, +108]`` cannot set weights on fire.

    Deliberately *not* mean-centred: the vessel's hidden stream carries a large
    DC component that is part of the signal, and subtracting it would make the
    read-back have to relearn a bias it did not remove.  ``weight`` starts at
    ones, so with ``alpha == 0`` the module changes nothing about the residual
    path's identity claim.
    """

    def __init__(self, dim: int, *, eps: float = 1e-6) -> None:
        super().__init__()
        if int(dim) <= 0:
            raise LinguisticRwError(f"dim must be positive, got {dim!r}")
        self.dim = int(dim)
        self.eps = float(eps)
        self.weight = nn.Parameter(torch.ones(self.dim))

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        feed = on_plane(hidden, self.weight)
        scale = torch.rsqrt(feed.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        out = feed * scale * self.weight.to(feed.dtype)
        return out.to(feed.dtype)


# --------------------------------------------------------------------------- #
# down: the residual fork expert
# --------------------------------------------------------------------------- #
class ResidualForkExpert(nn.Module):
    """``h + alpha * up(silu(down(rmsnorm(h))))``, served only once gated.

    The two forward paths are the whole safety story:

    * :meth:`forward` is what the decode sees.  Until the objective gate opens
      it returns the caller's ``h`` untouched -- literally the same object --
      so an immature fork cannot nudge a single token;
    * :meth:`forward_train` is what the distiller sees, and always carries the
      delta.  Short-circuiting *that* as well would kill both gradients (the
      gate multiplies a path whose output is zero), which is the trap
      :class:`~xmoe_rw.cold_clone_rw.AnchorRwAdapter` documents.
    """

    def __init__(
        self,
        dim: int = DEFAULT_ANCHOR_DIM,
        rank: int = DEFAULT_RANK,
        *,
        alpha: float = 0.0,
        seed: int = DEFAULT_SEED,
        state: str = STATE_FORKED,
        fork_id: str = "",
        origin_key: str = "",
    ) -> None:
        super().__init__()
        if int(dim) <= 0 or int(rank) <= 0:
            raise LinguisticRwError(f"dim and rank must be positive, got {dim!r}, {rank!r}")
        self.dim = int(dim)
        self.rank = int(rank)
        self.seed = int(seed)
        self.fork_id = str(fork_id or "")
        self.origin_key = str(origin_key or "")
        self.gate_state = str(state or STATE_FORKED)
        self.gate_evidence: dict[str, Any] = {}
        self.norm = RmsAnchorNorm(self.dim)
        self.down = nn.Linear(self.dim, self.rank, bias=False)
        self.up = nn.Linear(self.rank, self.dim, bias=False)
        generator = torch.Generator()
        generator.manual_seed(int(seed))
        nn.init.kaiming_uniform_(self.down.weight, a=math.sqrt(5), generator=generator)
        nn.init.kaiming_uniform_(self.up.weight, a=math.sqrt(5), generator=generator)
        self.alpha = nn.Parameter(torch.tensor(float(alpha)))
        self._refusals = 0
        self._gate_opens = 0

    # ------------------------------------------------------------------ state
    @property
    def gated(self) -> bool:
        return self.gate_state == STATE_GATED_ACTIVE

    def alpha_value(self) -> float:
        return float(self.alpha.detach().reshape(-1)[0].item())

    def set_state(self, state: Any) -> None:
        wanted = str(state or "")
        if wanted not in (STATE_FORKED, STATE_MATURING, STATE_GATED_ACTIVE, STATE_ARCHIVED):
            raise LinguisticRwError(f"unknown fork state {str(state)!r} for a read-back expert")
        if wanted == STATE_GATED_ACTIVE:
            raise LinguisticRwError(
                "a read-back fork is gated by open_gate(evidence), not by a state write: "
                + GATE_JUDGE
            )
        if self.gate_state == STATE_GATED_ACTIVE and wanted != STATE_GATED_ACTIVE:
            # re-arming a live fork drops its evidence, otherwise a later
            # open_gate() could be waved through on stale proof
            self.gate_evidence = {}
        self.gate_state = wanted

    def open_gate(self, evidence: Mapping[str, Any] | None = None) -> dict[str, Any]:
        """Release ``alpha`` -- and only on the objective judge's evidence.

        ``evidence`` must be the dict a :meth:`LinguisticRwJudge.evaluate` call
        produced with ``passed`` true.  Anything else, including a bare
        ``{"force": True}`` handed over by the model, is refused.
        """
        row: dict[str, Any] = {
            "opened": False,
            "reason": "",
            "evidence": dict(evidence) if isinstance(evidence, Mapping) else {},
        }
        if not isinstance(evidence, Mapping) or not evidence:
            self._refusals += 1
            row["reason"] = "no objective evidence was offered; " + GATE_JUDGE
            return row
        if evidence.get("passed") is not True:
            self._refusals += 1
            row["reason"] = str(
                evidence.get("reason") or "the objective gate did not pass; " + GATE_JUDGE
            )
            return row
        value = _finite_or_none(evidence.get("loss"))
        base = _finite_or_none(evidence.get("baseline"))
        cos = _finite_or_none(evidence.get("cos"))
        if value is None or base is None or cos is None:
            self._refusals += 1
            row["reason"] = "the evidence carries a non-finite measurement"
            return row
        if value >= base:
            self._refusals += 1
            row["reason"] = f"the measured loss {value:.6f} is not better than the vessel {base:.6f}"
            return row
        if self.alpha_value() == 0.0:
            self._refusals += 1
            row["reason"] = "alpha is still zero, so there is nothing to open"
            return row
        self.gate_state = STATE_GATED_ACTIVE
        self.gate_evidence = dict(evidence)
        self._gate_opens += 1
        row["opened"] = True
        row["reason"] = "gate opened on measured gain"
        return row

    # ----------------------------------------------------------------- maths
    def delta(self, hidden: Any) -> torch.Tensor:
        feed = self.norm(hidden)
        hidden_plane = on_plane(hidden, self.down.weight)
        return self.alpha.to(feed.dtype) * self.up(nn.functional.silu(self.down(feed))) + 0.0 * hidden_plane

    def forward_train(self, hidden: Any) -> torch.Tensor:
        feed = on_plane(hidden, self.down.weight)
        return feed + self.delta(feed)

    def forward(self, hidden: Any) -> torch.Tensor:
        """What the decode sees: exact identity until the gate is open."""
        if not self.gated or self.alpha_value() == 0.0:
            return on_plane(hidden, self.down.weight)
        return self.forward_train(hidden)

    def serve(self, hidden: Any) -> torch.Tensor:
        return self.forward(hidden)

    def max_abs_delta(self, hidden: Any) -> float:
        with torch.no_grad():
            feed = on_plane(hidden, self.down.weight)
            return float(self.delta(feed).abs().max().item())

    # ------------------------------------------------------- rollback plumbing
    def snapshot(self) -> dict[str, Any]:
        return {
            "params": {name: value.detach().clone() for name, value in self.named_parameters()},
            "state": self.gate_state,
            "evidence": copy.deepcopy(self.gate_evidence),
        }

    def restore(self, state: Mapping[str, Any]) -> None:
        with torch.no_grad():
            own = dict(self.named_parameters())
            for name, value in (state.get("params") or {}).items():
                if name not in own:
                    raise LinguisticRwError(f"snapshot carries an unknown parameter {name!r}")
                own[name].data.copy_(value.detach().to(own[name].device).to(own[name].dtype))
        self.gate_state = str(state.get("state") or STATE_FORKED)
        self.gate_evidence = copy.deepcopy(dict(state.get("evidence") or {}))

    def report(self) -> dict[str, Any]:
        return {
            "fork_id": self.fork_id,
            "origin_key": self.origin_key,
            "dim": self.dim,
            "rank": self.rank,
            "alpha": self.alpha_value(),
            "state": self.gate_state,
            "gated": self.gated,
            "gate_evidence": dict(self.gate_evidence),
            "gate_opens": int(self._gate_opens),
            "gate_refusals": int(self._refusals),
        }


# --------------------------------------------------------------------------- #
# the judge
# --------------------------------------------------------------------------- #
def read_back_loss(
    expert_output: torch.Tensor,
    target: Any,
    *,
    mse_weight: float = 1.0,
    cos_weight: float = 1.0,
) -> torch.Tensor:
    """``MSE + (1 - cos)`` against the post-think hidden state.

    Mean-squared error alone is amplitude-bound, which on a ``h_post`` of
    ``std ~ 40`` drowns the directional signal the read-back exists for; the
    cosine term keeps the two halves comparable across turns.
    """
    wanted = on_plane(target, expert_output)
    mse = nn.functional.mse_loss(expert_output.to(torch.float32), wanted.to(torch.float32))
    cos = nn.functional.cosine_similarity(
        expert_output.to(torch.float32).reshape(1, -1),
        wanted.to(torch.float32).reshape(1, -1),
        dim=-1,
    ).mean()
    return float(mse_weight) * mse + float(cos_weight) * (1.0 - cos)


def cosine_of(expert_output: torch.Tensor, target: Any) -> float:
    wanted = on_plane(target, expert_output)
    return float(
        nn.functional.cosine_similarity(
            expert_output.detach().to(torch.float32).reshape(1, -1),
            wanted.to(torch.float32).reshape(1, -1),
            dim=-1,
        ).mean().item()
    )


class LinguisticRwJudge:
    """The only thing allowed to say a read-back fork is good.

    It answers one question in one way: is the fork's output, measured now,
    better than the plain vessel (``alpha = 0``) by the margin the operator
    asked for, and good in absolute terms?  Nothing that did not measure can
    satisfy it, which is what makes the LLM's ``bypass_quality_gate`` request
    structurally empty rather than a rule it might talk its way out of.
    """

    def __init__(
        self,
        *,
        min_gain: float = DEFAULT_GATE_MIN_GAIN,
        min_cos: float = DEFAULT_GATE_MIN_COS,
        min_reward: float | None = None,
    ) -> None:
        self.min_gain = float(min_gain)
        self.min_cos = float(min_cos)
        self.min_reward = None if min_reward is None else float(min_reward)

    def evaluate(
        self,
        *,
        loss: Any,
        baseline: Any,
        cos: Any,
        reward: Any = None,
        alpha: Any = None,
    ) -> dict[str, Any]:
        value, base, cos_value = _finite_or_none(loss), _finite_or_none(baseline), _finite_or_none(cos)
        reward_value = _finite_or_none(reward)
        row: dict[str, Any] = {
            "loss": value,
            "baseline": base,
            "cos": cos_value,
            "reward": reward_value,
            "gain": 0.0,
            "passed": False,
            "reason": "",
            "min_gain": self.min_gain,
            "min_cos": self.min_cos,
        }
        if value is None or base is None or cos_value is None:
            row["reason"] = "a gate measurement came back non-finite"
            return row
        row["gain"] = float((base - value) / max(abs(base), 1e-9))
        if alpha is not None and _finite_or_none(alpha) == 0.0:
            row["reason"] = "alpha is zero, so the fork adds nothing to judge"
            return row
        if row["gain"] < self.min_gain:
            row["reason"] = f"gain {row['gain']:.4f} is under the required {self.min_gain:.4f}"
            return row
        if cos_value < self.min_cos:
            row["reason"] = f"cosine {cos_value:.4f} is under the required {self.min_cos:.4f}"
            return row
        if self.min_reward is not None and (reward_value is None or reward_value < self.min_reward):
            row["reason"] = "the objective reward did not clear its floor"
            return row
        row["passed"] = True
        row["reason"] = "measured better than the vessel, and good in absolute terms"
        return row


# --------------------------------------------------------------------------- #
# the trainer
# --------------------------------------------------------------------------- #
class LinguisticForkTrainer:
    """Train a read-back fork against the vessel, never below it.

    One :meth:`step` is: baseline, guarded Adam step, re-measure, keep or undo.
    The undo is total -- weights *and* Adam moments -- because a moment poisoned
    by a refused step keeps steering every later step.  ``pool`` is optional so
    the same trainer answers for a fork that has not been registered yet (the
    linguistic track forks from a region tag, not from an L2 expert).
    """

    def __init__(
        self,
        expert: ResidualForkExpert,
        *,
        lr: float = DEFAULT_LINGUISTIC_LR,
        max_grad_norm: float = 1.0,
        regression_tol: float = DEFAULT_REGRESSION_TOL,
        judge: LinguisticRwJudge | None = None,
        pool: L2ForkPool | None = None,
        reward_of: Callable[[torch.Tensor, Any], float] | None = None,
    ) -> None:
        if float(lr) <= 0.0:
            raise LinguisticRwError(f"lr must be positive, got {lr!r}")
        self.expert = expert
        self.lr = float(lr)
        self.regression_tol = float(regression_tol)
        self.judge = judge or LinguisticRwJudge()
        self.pool = pool
        self.reward_of = reward_of
        self.optimizer = torch.optim.Adam(
            [p for p in expert.parameters() if p.requires_grad], lr=self.lr
        )
        self.guard = JitGuard(expert, self.optimizer, max_grad_norm=float(max_grad_norm))
        self.steps_taken = 0
        self.steps_kept = 0
        self.steps_worse_than_vessel = 0
        self.best_gain = 0.0
        self.log: list[dict[str, Any]] = []

    # ---------------------------------------------------------------- baseline
    def baseline(self, hidden: Any, target: Any) -> dict[str, float]:
        """The plain vessel: ``alpha = 0``, no fork, exactly what the host decodes."""
        with torch.no_grad():
            plain = on_plane(hidden, self.expert.down.weight)
            loss = float(read_back_loss(plain, target).item())
            return {"loss": loss, "cos": cosine_of(plain, target)}

    def measure(self, hidden: Any, target: Any) -> dict[str, float]:
        with torch.no_grad():
            out = self.expert.forward_train(hidden)
            return {
                "loss": float(read_back_loss(out, target).item()),
                "cos": cosine_of(out, target),
                "alpha": self.expert.alpha_value(),
            }

    # ------------------------------------------------------------------- step
    def step(
        self,
        hidden: Any,
        target: Any,
        *,
        reward: Any = None,
        save: bool = True,
    ) -> dict[str, Any]:
        """One read-back step, kept only if it beats the vessel."""
        self.steps_taken += 1
        base = self.baseline(hidden, target)
        pre = self.guard.snapshot()
        pre_expert = self.expert.snapshot()
        loss = read_back_loss(self.expert.forward_train(hidden), target)
        row = self.guard.step(loss, params=[p for p in self.expert.parameters() if p.requires_grad])
        row.update(
            {
                "fork_id": self.expert.fork_id,
                "baseline_loss": base["loss"],
                "baseline_cos": base["cos"],
                "kept": True,
                "reason": "",
            }
        )
        if row.get("refused"):
            row["kept"] = False
            row["reason"] = "guard refused: " + str(row["refused"])
            self.expert.restore(pre_expert)
            self.log.append(row)
            return row

        after = self.measure(hidden, target)
        row.update({"loss_after": after["loss"], "cos_after": after["cos"], "alpha_after": after["alpha"]})
        reward_value = _finite_or_none(reward)
        if self.reward_of is not None:
            try:
                with torch.no_grad():
                    reward_value = _finite_or_none(
                        self.reward_of(self.expert.forward_train(hidden), target)
                    )
            except Exception as exc:  # a reward that cannot be scored cannot gate
                row["kept"] = False
                row["reason"] = f"reward function failed: {exc}"
                self.guard.restore(pre)
                self.expert.restore(pre_expert)
                self.log.append(row)
                return row
        row["reward_after"] = reward_value
        worse = after["loss"] > base["loss"] * (1.0 + self.regression_tol)
        if worse:
            self.steps_worse_than_vessel += 1
            self.guard.restore(pre)
            self.expert.restore(pre_expert)
            row["kept"] = False
            row["reason"] = (
                f"read-back loss {after['loss']:.6f} is worse than the vessel "
                f"{base['loss']:.6f}; alpha stays {self.expert.alpha_value():g}"
            )
            self.log.append(row)
            return row
        if self.judge.min_reward is not None and (
            reward_value is None or reward_value < self.judge.min_reward
        ):
            self.steps_worse_than_vessel += 1
            self.guard.restore(pre)
            self.expert.restore(pre_expert)
            row["kept"] = False
            row["reason"] = "objective reward did not clear its floor; alpha stays at zero"
            self.log.append(row)
            return row

        self.steps_kept += 1
        self.best_gain = max(self.best_gain, float((base["loss"] - after["loss"])))
        evidence = self.judge.evaluate(
            loss=after["loss"], baseline=base["loss"], cos=after["cos"],
            reward=reward_value, alpha=after["alpha"],
        )
        row["gate"] = evidence
        if evidence["passed"]:
            opened = self.expert.open_gate(evidence)
            row["gate_opened"] = bool(opened["opened"])
            row["gate_open_reason"] = opened["reason"]
            if opened["opened"] and self.pool is not None and self.expert.fork_id:
                self._commit_pool(evidence, save=save)
        self.log.append(row)
        return row

    def _commit_pool(self, evidence: Mapping[str, Any], *, save: bool = True) -> None:
        """A gated fork is the pool's, so the pool has to know before anyone draws."""
        assert self.pool is not None
        record = self.pool.get(self.expert.fork_id)
        if record is None:
            raise LinguisticRwError(
                f"the pool has no fork {self.expert.fork_id!r} to gate"
            )
        if record.state != STATE_GATED_ACTIVE:
            if record.state == STATE_FORKED:
                self.pool.mark(self.expert.fork_id, STATE_MATURING, steps=self.steps_kept)
            self.pool.mark(
                self.expert.fork_id,
                STATE_GATED_ACTIVE,
                score=evidence.get("cos"),
                score_pooled=evidence.get("gain"),
                steps=self.steps_kept,
                note="linguistic read-back gate",
            )
        if save:
            self.pool.put_weights(self.expert.fork_id, self._delta_tensors())
            self.pool.save()

    def _delta_tensors(self) -> dict[str, torch.Tensor]:
        return {
            "alpha": self.expert.alpha.detach().to("cpu").clone(),
            "norm_weight": self.expert.norm.weight.detach().to("cpu").clone(),
            "down": self.expert.down.weight.detach().to("cpu").clone(),
            "up": self.expert.up.weight.detach().to("cpu").clone(),
        }

    def run(
        self,
        pairs: Sequence[tuple[Any, Any]],
        *,
        steps: int = 1,
        yield_check: Callable[[], bool] | None = None,
    ) -> dict[str, Any]:
        """Loop ``pairs`` for ``steps`` passes, stopping early if asked to."""
        if int(steps) <= 0:
            raise LinguisticRwError(f"steps must be positive, got {steps!r}")
        if not pairs:
            raise LinguisticRwError("a read-back run needs at least one (h, h_post) pair")
        stopped = ""
        for _ in range(int(steps)):
            for hidden, target in pairs:
                if yield_check is not None and not yield_check():
                    stopped = "yielded"
                    break
                self.step(hidden, target)
            if stopped:
                break
        return {"stopped": stopped, **self.report()}

    def report(self) -> dict[str, Any]:
        return {
            "fork_id": self.expert.fork_id,
            "steps_taken": int(self.steps_taken),
            "steps_kept": int(self.steps_kept),
            "steps_worse_than_vessel": int(self.steps_worse_than_vessel),
            "best_gain": float(self.best_gain),
            "lr": self.lr,
            "regression_tol": self.regression_tol,
            "expert": self.expert.report(),
            "guard": self.guard.report(),
            "gate": {
                "min_gain": self.judge.min_gain,
                "min_cos": self.judge.min_cos,
                "min_reward": self.judge.min_reward,
            },
        }


# --------------------------------------------------------------------------- #
# up: the meta map
# --------------------------------------------------------------------------- #
def proficiency(record: ForkRecord) -> float:
    """How much the pool trusts this fork, in ``[0, 1]``.

    Quality dominates and experience is a saturating nudge: a fork with a
    hundred half-hearted steps is not more trustworthy than one step that
    cleared the gate at 0.95 cosine.
    """
    quality = max(float(record.score), float(record.score_pooled))
    quality = min(1.0, max(0.0, quality))
    experience = 1.0 - math.exp(-max(0.0, float(record.steps)) / 64.0)
    state_bonus = {STATE_FORKED: 0.0, STATE_MATURING: 0.1, STATE_ARCHIVED: 0.05, STATE_GATED_ACTIVE: 0.35}
    return round(min(1.0, 0.7 * quality + 0.15 * experience + state_bonus.get(record.state, 0.0)), 6)


def recommend_action(
    sim: float,
    record: ForkRecord | None,
    *,
    activate_cos: float = DEFAULT_ACTIVATE_COS,
    mature_cos: float = DEFAULT_MATURE_COS,
    bypass_floor: float = DEFAULT_BYPASS_FLOOR,
) -> str:
    """What to do with the closest fork -- or with none of them."""
    if record is None or sim < bypass_floor:
        return ACTION_BYPASS
    if record.state == STATE_GATED_ACTIVE:
        return ACTION_ACTIVATE if sim >= activate_cos else ACTION_MATURE
    if record.state in (STATE_FORKED, STATE_MATURING):
        return ACTION_MATURE if sim >= mature_cos else ACTION_FORK
    return ACTION_FORK


def build_meta_map(
    h_pre: Any,
    pool: L2ForkPool,
    *,
    top_k: int = 4,
    tracks: Sequence[str] = TRACKS,
    activate_cos: float = DEFAULT_ACTIVATE_COS,
    mature_cos: float = DEFAULT_MATURE_COS,
    bypass_floor: float = DEFAULT_BYPASS_FLOOR,
) -> dict[str, Any]:
    """A cheap, weight-free brief for the thinking model.

    One pooled unit-norm key, ``top_k`` cosine lookups, and the ledger is
    summarised: who is close, on which track, how far, how mature, and what to
    do.  Nothing here decides anything -- the actions are advice, and the pool's
    lifecycle still only moves on measured evidence.
    """
    if int(top_k) <= 0:
        raise LinguisticRwError(f"top_k must be positive, got {top_k!r}")
    probe = key_from_tap(h_pre)
    wanted_tracks = [str(row) for row in tracks]
    candidates: list[dict[str, Any]] = []
    for track in wanted_tracks:
        for record in pool.list_track(track, states=LIVE_STATES):
            stored = pool.key_for(record.fork_id)
            if stored is None or int(stored.numel()) != int(probe.numel()):
                continue
            sim = float(torch.dot(stored, probe).item())
            candidates.append(
                {
                    "fork_id": record.fork_id,
                    "track": record.track,
                    "origin_key": record.origin_key,
                    "state": record.state,
                    "sim": round(sim, 6),
                    "proficiency": proficiency(record),
                    "steps": int(record.steps),
                    "idle_turns": int(pool.turn) - int(record.last_used_turn),
                    "fork_policy": normalize_fork_policy(record.fork_policy),
                    "origin_tier": normalize_origin_tier(record.origin_tier),
                    "fire_count": int(record.fire_count),
                    "router_weight": float(record.router_weight),
                    "action": recommend_action(
                        sim, record,
                        activate_cos=activate_cos, mature_cos=mature_cos, bypass_floor=bypass_floor,
                    ),
                }
            )
    candidates.sort(key=lambda row: (-row["sim"], row["fork_id"]))
    candidates = candidates[: int(top_k)]
    best_sim = float(candidates[0]["sim"]) if candidates else 0.0
    best = None
    for row in candidates:
        best = pool.get(row["fork_id"])
        break
    top_action = recommend_action(
        best_sim, best,
        activate_cos=activate_cos, mature_cos=mature_cos, bypass_floor=bypass_floor,
    )
    return {
        "probe_dim": int(probe.numel()),
        "turn": int(pool.turn),
        "live": len(pool),
        "best_sim": round(best_sim, 6),
        "action": top_action,
        "candidates": candidates,
        "thresholds": {
            "activate_cos": float(activate_cos),
            "mature_cos": float(mature_cos),
            "bypass_floor": float(bypass_floor),
        },
        "hint": (
            "Reply with a JSON directive; it may archive, note, mature, fork or "
            "request activation, and it may never open a quality gate."
        ),
    }


# --------------------------------------------------------------------------- #
# the directive back
# --------------------------------------------------------------------------- #
def apply_meta_directive(directive: Any, pool: L2ForkPool) -> dict[str, Any]:
    """Validate and apply one instruction from the thinking model.

    Bookkeeping is granted freely, lifecycle moves are checked against the legal
    transitions, and the gate is untouchable: every key in
    :data:`GATE_BYPASS_KEYS` comes back ``applied: false`` with the reason, and
    an ``activate`` on an ungated fork only *asks* -- the pool stays put until
    :class:`LinguisticRwJudge` says otherwise.
    """
    row: dict[str, Any] = {
        "applied": False,
        "action": "",
        "fork_id": "",
        "reason": "",
        "state_before": "",
        "state_after": "",
        "refused_keys": [],
    }
    if not isinstance(directive, Mapping):
        row["reason"] = f"a meta directive must be an object, got {type(directive).__name__}"
        return row
    for key in GATE_BYPASS_KEYS:
        if directive.get(key):
            row["refused_keys"].append(key)
    action = str(directive.get("action") or "").strip().lower()
    row["action"] = action
    if not action:
        row["reason"] = "no action given; expected one of " + ", ".join(DIRECTIVE_ACTIONS)
        return row
    if action not in DIRECTIVE_ACTIONS:
        row["reason"] = f"unknown directive action {action!r}; expected one of " + ", ".join(DIRECTIVE_ACTIONS)
        return row

    fork_id = str(directive.get("fork_id") or "").strip()
    if action in ("fork",):
        origin = directive.get("origin_key") or directive.get("origin")
        if not origin:
            row["reason"] = "a fork request needs the origin_key it branches from"
            return row
        try:
            track = str(directive.get("track") or "linguistic_rw")
            record = pool.fork_from_l2(origin, track=track, nearest_fork_id=fork_id or None)
        except L2ForkPoolError as exc:
            row["reason"] = str(exc)
            return row
        row.update(applied=True, fork_id=record.fork_id, state_after=record.state,
                   reason="a fork is cheap; it still has to earn the gate")
        return row

    if not fork_id:
        row["reason"] = f"{action} needs a fork_id"
        return row
    record = pool.get(fork_id)
    if record is None:
        known = ", ".join(sorted(str(name) for name in pool.stats()["forks"])) or "the pool is empty"
        row["reason"] = f"the pool has no fork {fork_id!r}; {known}"
        return row
    row["fork_id"] = record.fork_id
    row["state_before"] = record.state

    if action == "touch":
        pool.touch(fork_id, steps=int(directive.get("steps", 0) or 0))
        row.update(applied=True, state_after=record.state, reason="activity recorded")
        return row
    if action in ("note", "prioritize"):
        if action == "prioritize":
            try:
                record.meta["priority"] = int(directive.get("priority", 1) or 1)
            except (TypeError, ValueError):
                row["reason"] = "priority must be an integer"
                return row
        note = str(directive.get("note") or "")
        if note:
            record.meta["llm_note"] = note[:400]
        row.update(applied=True, state_after=record.state, reason="noted for the trainer")
        return row
    if action == "archive":
        try:
            moved = pool.archive(fork_id, note=str(directive.get("note") or "archived by the model"))
        except L2ForkPoolError as exc:
            row["reason"] = str(exc)
            return row
        row.update(applied=True, state_after=moved.state, reason="parked; weights stay on disk")
        return row
    if action == "mature":
        if record.state == STATE_GATED_ACTIVE:
            row.update(applied=True, state_after=record.state, reason="already graduated")
            return row
        try:
            moved = pool.mark(fork_id, STATE_MATURING, note=str(directive.get("note") or "maturing requested"))
        except L2ForkPoolError as exc:
            row["reason"] = str(exc)
            return row
        row.update(applied=True, state_after=moved.state, reason="maturing is a bookkeeping state")
        return row
    if action == "bypass":
        record.meta["bypass_this_turn"] = True
        row.update(applied=True, state_after=record.state, reason="serving skips it this turn only")
        return row
    # action == "activate": the one the model most wants and least deserves
    if record.state == STATE_GATED_ACTIVE:
        row.update(applied=True, state_after=record.state, reason="already gated; using it now")
        return row
    record.meta["activation_requested"] = True
    row.update(
        applied=False,
        state_after=record.state,
        reason="activation is measured, not requested: " + GATE_JUDGE,
    )
    return row


def apply_meta_directives(directives: Iterable[Any], pool: L2ForkPool) -> list[dict[str, Any]]:
    """Apply a batch, keeping every row so a bad directive cannot hide."""
    return [apply_meta_directive(row, pool) for row in (directives or [])]


__all__ = [
    "ACTION_ACTIVATE",
    "ACTION_BYPASS",
    "ACTION_FORK",
    "ACTION_MATURE",
    "ACTIONS",
    "DEFAULT_ACTIVATE_COS",
    "DEFAULT_BYPASS_FLOOR",
    "DEFAULT_GATE_MIN_COS",
    "DEFAULT_GATE_MIN_GAIN",
    "DEFAULT_LINGUISTIC_LR",
    "DEFAULT_MATURE_COS",
    "DEFAULT_REGRESSION_TOL",
    "DIRECTIVE_ACTIONS",
    "GATE_BYPASS_KEYS",
    "GATE_JUDGE",
    "LinguisticForkTrainer",
    "LinguisticRwError",
    "LinguisticRwJudge",
    "ResidualForkExpert",
    "RmsAnchorNorm",
    "apply_meta_directive",
    "apply_meta_directives",
    "build_meta_map",
    "cosine_of",
    "proficiency",
    "read_back_loss",
    "recommend_action",
]
