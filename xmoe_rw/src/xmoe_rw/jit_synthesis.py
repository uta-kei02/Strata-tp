"""Think-concurrent JIT self-evolution plus a CLIP-free UNet render.

The pipeline this module owns is the *model-level* synthesis path, not a
tool call: the vessel's own hidden state drives a drawing.  It is split into
three stages so one RTX 5070 (roughly 8 GiB free after a Strata
``l2_demote``) can hold CLIP *or* the UNet, never both at once:

* **Stage A-1 -- pre-evolve while the LLM thinks.**  ``start_pre_evolve``
  takes the ``h_pre`` tap (``[N]`` / ``[1, N]`` / ``[T, N]`` / ``[B, T, N]``,
  see :mod:`xmoe_rw.cold_clone_rw`) and runs the CLIP distillation in a
  background thread, so the worker trains while the mother-vessel LLM is
  still
  producing its answer.  It polls for a cancel / ``h_post``-arrived signal at
  every step boundary, so a short think cuts it off cleanly mid-loop.
  Skipped whole (0 s, no CLIP load at all) when the replay buffer decides the
  scene is already known: ``direct_clip_free``.
* **Stage A-2 -- finishing right after the think.**  ``finish_evolve`` takes
  the settled ``h_post`` and the final prompt, runs a light finishing pass
  under ``L_think + L_clip``, releases CLIP immediately, then persists the RW
  state (one ``cold_clone.safetensors`` + one ``jit_replay.safetensors``,
  temp -> ``os.replace``) and records the distill quality.
* **Stage B -- draw without CLIP.**  ``render`` loads only the CLIP-free UNet
  (:func:`xmoe_rw.loaders.sdxl_runtime.load_sdxl_unet_only`, which reads
  ``classify_component(name) == "unet"`` names, so the 587 CLIP tensors are
  never touched) plus the VAE, denoises from the RW slots' own conditioning
  and writes a PNG.

``teacher_blend`` is the first-draft safety valve: right after a fresh
distillation the RW conditioning may still be poor, so the render blends
toward the remembered CLIP target by an amount derived from
``cos(c_hat, c_clip)``.  Once that cosine clears ``blend_high`` (default
0.88) -- or the run is ``direct_clip_free`` -- the blend is exactly ``0.0``
and the drawing is 100 % CLIP-free.

Everything here inherits the Commit 6 write discipline: ``bfloat16`` auto
selection (``resolve_core_dtype``), an immediate refusal of any step whose
gradients hold a non-finite value, a global-norm clip before the write, and a
**full** rollback -- weights *and* Adam moments -- whenever a step regresses.
See :class:`JitGuard`, and
``src/xmoe_rw/loaders/sdxl_runtime.py:2269`` (``non_finite_grads``),
``src/xmoe_rw/loaders/sdxl_runtime.py:2285`` (``clip_grads_``),
``src/xmoe_rw/loaders/sdxl_runtime.py:2329`` (``guarded_adam_writes``).
"""

from __future__ import annotations

import copy
import gc
import hashlib
import json
import math
import os
import re
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

import torch
import torch.nn.functional as F

from . import adapter_synth
from . import distill_synth
from . import eval_trace
from . import llm_client
from .cold_clone_rw import (
    DEFAULT_ANCHOR_DIM,
    DEFAULT_RANK,
    DEFAULT_SEED,
    R_STATE_FILENAME,
    ColdCloneError,
    ColdExpertCloneBank,
    ColdSlot,
    normalize_hidden,
    sequence_embedding,
    sequence_shapes,
)
from .fork_swiglu_bridge import BRIDGE_KIND as FORK_BRIDGE_KIND
from .fork_swiglu_bridge import DEFAULT_RIDGE_LAMBDA_GRID
from .fork_swiglu_bridge import RESIDUAL_MLP
from .fork_swiglu_bridge import RESIDUAL_SWIGLU
from .fork_swiglu_bridge import feature_rows as cond_bridge_feature_rows
from .fork_swiglu_bridge import block_output_basis as cond_bridge_block_basis
from .fork_swiglu_bridge import column_scale as cond_bridge_column_scale
from .fork_swiglu_bridge import half_cosines as cond_bridge_half_cosines
from .fork_swiglu_bridge import loo_over_reference as cond_bridge_loo_ratio
from .fork_swiglu_bridge import loo_reference as cond_bridge_loo_reference
from .fork_swiglu_bridge import ridge_dual_solve as cond_bridge_ridge_solve
from .fork_swiglu_bridge import standardize as cond_bridge_standardize
from .interface_lora import SDXL_COND_BRIDGE
from .jit_replay import (
    DEFAULT_CAPACITY,
    DEFAULT_QUALITY_THRESHOLD,
    DEFAULT_SKIP_THRESHOLD,
    MODE_BOOTSTRAP,
    MODE_DIRECT,
    MODE_EVOLVE,
    REPLAY_BATCH_MAX,
    REPLAY_BATCH_MIN,
    REPLAY_STATE_FILENAME,
    JitDecision,
    JitExperience,
    JitReplayBuffer,
    JitReplayError,
    prompt_hash,
)
from .l2_fork_pool import (
    FORK_POLICY_COLD_LEGACY,
    FORK_POLICY_WARM_L2_L1,
    POOL_MANIFEST_FILENAME,
    STATE_GATED_ACTIVE,
    STATE_MATURING,
    TRACK_MODALITY_GEN,
    L2ForkPool,
    L2ForkPoolError,
    key_from_tap,
    normalize_fork_policy,
    rank_warm_experts,
    warm_experts_from_rows,
)
from .loaders import sdxl_runtime as R
from . import png_io
from . import sampler as sampler_mod

#: 5070 residency goals for the two stages, in GiB (reported, not enforced on CPU)
PHASE_A_BUDGET_GIB = 2.8
PHASE_B_BUDGET_GIB = 6.5

#: default step counts per stage
DEFAULT_BOOTSTRAP_STEPS = 120
DEFAULT_EVOLVE_STEPS = 32
DEFAULT_FINISH_STEPS = 16

#: defaults for the learning-rate / trust-region envelope
DEFAULT_LR = 1.0e-2
DEFAULT_MAX_GRAD_NORM = 1.0

#: loss weights
DEFAULT_CLIP_WEIGHT = 1.0
DEFAULT_THINK_WEIGHT = 1.0
DEFAULT_ROUTER_WEIGHT = 0.1
DEFAULT_ROUTER_OBSERVE_RATE = 0.25

#: cosine band that decides how much remembered CLIP conditioning to mix in
BLEND_LOW_COS = 0.75
BLEND_HIGH_COS = 0.88

#: how much remembered CLIP to mix in, indexed by completed turns (draw 1 .. 6+)
DEFAULT_BLEND_CURVE: tuple[float, ...] = (0.50, 0.20, 0.10, 0.05, 0.02, 0.00)

#: stage A-2 keeps stepping until the cosine or the wall clock says stop
DEFAULT_STAGE_A2_BUDGET_S = 45.0
DEFAULT_STAGE_A2_TARGET_COS = 0.90
#: 0 means "use finish_steps as the cap", so the knob never silently lengthens a turn
DEFAULT_STAGE_A2_MAX_STEPS = 0

#: remembered scenes mixed into one finish step; 0 turns replay off
DEFAULT_REPLAY_BATCH = 4

#: finish steps that fail to beat the best cosine before stage A-2 gives up
DEFAULT_STAGE_A2_QUALITY_PATIENCE = 3
#: a cosine must clear the best one by this much to count as progress; below it
#: the difference is bf16 noise, not a better picture
DEFAULT_QUALITY_EPS = 1e-6

#: how a learning fork is matured relative to the picture that ships.
#: ``inline`` distills inside the turn (the historical behaviour).  The two
#: background strategies never hold draw one waiting for a student: the first
#: picture leaves on pure teacher conditioning and the fork grows afterwards,
#: so "never worse than plain CLIP" stops being a hope and becomes a fact.
STRATEGY_INLINE = "inline"
STRATEGY_BACKGROUND = "background_after_clip"
STRATEGY_SILENT_MATURATION = "silent_maturation"
STRATEGIES: tuple[str, ...] = (
    STRATEGY_INLINE,
    STRATEGY_BACKGROUND,
    STRATEGY_SILENT_MATURATION,
)

#: ceilings on the learner that runs behind the render
DEFAULT_BG_EVOLVE_MAX_STEPS = 400
DEFAULT_BG_EVOLVE_BUDGET_S = 120.0
#: both cosines must clear these before a fork may graduate and CLIP may go
DEFAULT_BG_EVOLVE_TARGET_COS = 0.90
DEFAULT_BG_EVOLVE_TARGET_POOLED = 0.90
#: the after-hours learner never teaches hotter than this.  ``lr`` tunes a
#: turn, which spends a handful of steps on the card; the learner runs the
#: same Perceiver for hundreds of steps on the host, where that rate
#: overshoots.  Measured on the real SDXL CLIP target (tap [1,110,2560] ->
#: cond [1,77,2048], CPU float32): 1e-2 stalled at cos_cond 0.3407 after 240
#: steps with eight negative spikes (worst -0.37), 3e-3 crawled to 0.7656,
#: and 3e-4 walked to 0.9174 with pooled 0.9919 in 88 steps and no spike.
DEFAULT_BG_LEARN_RATE = 3.0e-4
#: the learner's guard ceiling, read per trainable element.  A global-norm clip
#: hands *one* budget to every trainable element of the bridge at once, so a
#: flat number is not a flat rule: the same ceiling that is barely felt by a
#: small probe crushes a full cross-attention bridge, because the budget it
#: shares out shrinks with the parameter count.  Growing the ceiling with the
#: square root of that count is the size-independent reading of "clip the
#: update" -- the bite per element stops depending on how big the bridge is.
#: Measured on a 125B-shaped tap -> CLIP-width cond (CPU float32, 16,286,983
#: trainable elements, so a ceiling of about 40): the hard target -- a wide
#: 40-direction spectrum -- stops at cos_cond 0.882 and 0.795 after 120 steps
#: under the flat 1.0 without clearing the bar, with *every* one of those steps
#: clipped (the card itself logged 111 of 120), and graduates at 104 and 96
#: steps once the ceiling scales, pooled above 0.99 throughout and no sign flip
#: anywhere.
DEFAULT_BG_GRAD_CLIP_ROOT = 0.01
#: steps per background chunk; a chunk boundary is where the weights hit SSD,
#: so it is also the only place an arriving request may take the learner over
BG_CHUNK_STEPS = 8
#: how many chunks in a row may pass without either cosine moving before the
#: learner admits it is walking into a wall.  The real box spent the rest of its
#: 120 s budget pasting the same 0.440 into the progress row from step 32 on:
#: a bar it was never going to reach, at the price of a resident worker and a
#: busy host.  Four chunks is long enough to be sure the walk really stopped --
#: a healthy pass gains a few thousandths every chunk -- and short enough to
#: hand most of the budget back to the turn that comes next.
DEFAULT_BG_STALL_CHUNKS = 4
#: the smallest gain in either cosine that still counts as progress.
DEFAULT_BG_STALL_EPS = 1.0e-3
#: how many chunks in a row may move *both* scores backwards before the walk is
#: put back on the best it ever scored and handed the built-in loss.  The 11:39 box
#: was taught by its own lesson and got worse the whole way.  Over its twelve
#: chunks the referee's loss climbed 3.1006 -> 3.7229, ``cos_cond`` fell 0.7689
#: -> 0.7096 and ``delta_cos_cond`` fell 0.6977 -> 0.6126; a lesson revision cost
#: 95 s between chunks 5 and 6, and the walk only stopped at step 96 -- every
#: chunk of that had already been written to SSD.  The stall watch cannot see it,
#: because it asks whether *anything* moved rather than whether the walk is
#: retreating.  Three chunks is the shortest run that is a trend rather than one
#: noisy step, and it hands the rest of the budget back to a loss that can teach.
DEFAULT_BG_REGRESSION_CHUNKS = 3
#: how many clone slots one background step may teach at a time.  The real box
#: taught all eight on every step of every chunk: 112 steps cost 896 slot-steps
#: and 124 s of host time, and the cosine was still climbing when the budget
#: closed.  A step does not need all of them -- the loss is a sum of independent
#: per-slot terms, and Adam keeps the state of every parameter it did not touch
#: this step -- so a rotating window teaches the same slots more often per second
#: of card or host time.  The slot being drawn against is always in the window,
#: because that is the slot the progress probe scores.  Inline stages still teach
#: every slot at once, byte for byte as before.
DEFAULT_BG_SLOT_WINDOW = 4
#: how many steps in a row a self-written lesson may poison before it is set
#: aside.  The real box wrote its roots with the ``+ eps`` outside --
#: ``pred.pow(2).mean().sqrt()`` -- so every step of the zero-initialized bridge
#: came back with 264 NaN gradients: the guard refused and rolled back all 40,
#: the progress row pasted the same ``accepted = 0`` / cosine 0.0 for the whole
#: budget, and the pass ended stalled without a single taught step.  One full
#: chunk of poisoned refusals is proof the page -- not the schedule -- is at
#: fault, which is exactly the point at which carrying on costs another 32 steps.
RECIPE_GRAD_FAULT_STEPS = 8
#: The absolute loss a self-written lesson may reach before the walk stops
#: trusting it.  The 22:13 box cached a page that passed every sandbox gate and
#: then reported ``loss=15816392704.0`` with ``cos_pooled=-0.094`` and
#: ``delta_rel_mse_cond=4.12e9`` on its first real chunk (`server_8002.log:1147`)
#: -- its ``init_bridge_from_pair`` had multiplied every trainable tensor by up
#: to 4x, which a multi-layer body turns into an exponential.  Every built-in
#: term of this pipeline is a floored relative error around O(1), so a lesson
#: that arrives four orders of magnitude louder is not learning a harder scale:
#: it is describing a different picture.
RECIPE_LOSS_EXPLOSION_ABS = 1.0e4
#: ... and how far above the first step it *did* accept the same lesson may go.
#: An absolute number alone is blind to a lesson that legitimately prices the
#: scene higher, so the ceiling is the roomier of the two.
RECIPE_LOSS_EXPLOSION_RATIO = 10.0
#: closest remembered fork worth copying weights out of when a new scene forks
WARM_FORK_MIN_SIM = 0.35

TEACHER_SYNTHETIC = "synthetic"
TEACHER_CLIP_L = "clip_l"
TEACHER_OPEN_CLIP_G = "open_clip_g"
#: the two text encoders that really live inside a single-file SDXL checkpoint
TEACHER_CLIP_DUAL = "clip_dual"
TEACHER_SDXL_CKPT = "sdxl_ckpt"
#: "use the real encoders when this checkpoint can carry one, else synthetic"
TEACHER_AUTO = "auto"
TEACHER_BACKENDS = (
    TEACHER_AUTO,
    TEACHER_SYNTHETIC,
    TEACHER_CLIP_L,
    TEACHER_OPEN_CLIP_G,
    TEACHER_CLIP_DUAL,
    TEACHER_SDXL_CKPT,
)

#: teacher kwargs only the real CLIP wrappers understand; a synthetic stand-in
#: must never be handed a tokenizer it has no use for
_CLIP_TEACHER_ONLY_KWARGS = (
    "tokenize_fn",
    "tokenize_fn_g",
    "tokenizer_dir",
    "clip_l_width",
    "clip_g_width",
    "activation",
    "head_dim",
    "eot_token_id",
)

#: ``auto`` becomes cuda when the driver answers, cpu when it does not
DEVICE_AUTO = "auto"

STAGE_NEW = "new"
STAGE_PRE_RUNNING = "pre_running"
STAGE_PRE_DONE = "pre_done"
STAGE_FINISHED = "finished"
STAGE_RENDERED = "rendered"
STAGE_ABORTED = "aborted"

#: environment variables a default is read from (never a hardcoded path)
CHECKPOINT_ENV = "JFL_SUBMODEL_PATH"
STATE_DIR_ENV = "XMOE_RW_STATE_DIR"

#: where an autonomous per-checkpoint adapter comes from: the mode, and the two
#: settings the in-vessel LLM is reached through (never a hardcoded path)
ADAPTER_MODE_ENV = "XMOE_RW_ADAPTER_MODE"
LLM_BASE_URL_ENV = "XMOE_RW_LLM_BASE_URL"
LLM_MODEL_ENV = "XMOE_RW_LLM_MODEL"
ADAPTER_MODE_OFF = adapter_synth.MODE_OFF
ADAPTER_MODE_AUTO = adapter_synth.MODE_AUTO
ADAPTER_MODE_REQUIRE = adapter_synth.MODE_REQUIRE
ADAPTER_MODES = adapter_synth.MODES
DEFAULT_ADAPTER_MAX_REPAIRS = int(adapter_synth.DEFAULT_MAX_REPAIR_ROUNDS)
DISTILL_MODE_ENV = "XMOE_RW_DISTILL_MODE"
FORK_POLICY_ENV = "XMOE_RW_FORK_POLICY"
DISTILL_MODES = distill_synth.MODES
DISTILL_MODE_AUTO = distill_synth.MODE_AUTO
DISTILL_MODE_OFF = distill_synth.MODE_OFF
DISTILL_MODE_REQUIRE = distill_synth.MODE_REQUIRE
DEFAULT_DISTILL_MAX_REPAIRS = int(distill_synth.DEFAULT_MAX_REPAIR_ROUNDS)
#: How long one turn may wait for a lesson at all, in wall-clock seconds.  The
#: 22:13 run spent 355-535 s per chapter on synthesis and self-repair, then ran
#: out of ``bg_evolve_budget_s`` (120 s) before the maturation walk could take a
#: single step: every chapter logged ``step=0``.  The first draft is always
#: allowed to start -- it is the only attempt that can produce a lesson at all --
#: and it is the *repair* rounds that this ceiling cuts, which is what turned
#: 535 s (three repairs, four model calls) back into a draft plus the walk.
#: Zero disables the ceiling and restores the old unbounded wait.
DEFAULT_DISTILL_SYNTH_BUDGET_S = 90.0

#: The learner's very first act is a chat call, and on the real 8002 box that
#: call landed while the caller was still running ``l2_promote``: the promote
#: parked on the engine lock for 103 s waiting for the chat to finish, and the
#: lesson itself then ran on L3 -- measured 9.4x slower than the same maths on
#: the card.  The learner therefore waits, briefly and only when it is about to
#: pay for an LLM call, until the co-processor banks are home again.  Tunable by
#: environment; deliberately *not* a config key, so no caller's config surface
#: has to grow to carry it.
BG_L2_WAIT_MAX_ENV = "XMOE_RW_BG_L2_WAIT_MAX_S"
BG_L2_WAIT_POLL_ENV = "XMOE_RW_BG_L2_WAIT_POLL_S"
#: measured on 8002: ``l2_promote`` itself takes 7.3 s, and while it runs the
#: server answers late -- an earlier 10 s ceiling was fine, but it only holds if
#: a quiet socket is read as "still promoting" rather than "nothing to wait for".
DEFAULT_BG_L2_WAIT_MAX_S = 15.0
DEFAULT_BG_L2_WAIT_POLL_S = 0.25
#: the ledger read is a poll, not a request: it must never look like real traffic
BG_L2_STATUS_TIMEOUT_S = 2.0
#: the one ledger state worth waiting for
L2_STATE_ACTIVE = "active"

#: Where the after-hours learner runs.  On 8002 the same maths that the card can
#: do ran on the host: 112 steps of an eight-slot fork took 124 s of CPU and the
#: cosine was still climbing when the budget closed (0.387 -> 0.517).  The card
#: is free for a few seconds after a draw, but the engine's L2 banks are sitting
#: on it, so the learner now sizes its own request from the lesson it wrote and
#: asks the engine, for exactly that much room, to park cold banks out of L2 --
#: then gives them straight back.  ``cpu`` and ``cuda`` pin the answer; ``auto``
#: takes the card when the room is already there and the host when it is not.
BG_DEVICE_AUTO = "auto"
BG_DEVICE_CUDA = "cuda"
BG_DEVICE_CPU = "cpu"
BG_DEVICES = (BG_DEVICE_AUTO, BG_DEVICE_CUDA, BG_DEVICE_CPU)
BG_DEVICE_ENV = "XMOE_RW_BG_DEVICE"
#: demote rounds are one HTTP call each way; a lease that cannot be granted in a
#: couple of heartbeats is not worth taking the card for
BG_L2_LEASE_TIMEOUT_S = 6.0
#: how long to wait before the one allowed retry of a refused promote.  A promote
#: is a cudaMalloc on the engine, and the bytes we just let go of reach the driver
#: a beat after ``empty_cache`` returns -- the real box was refused six banks for
#: memory that was already doomed.
BG_PROMOTE_RETRY_WAIT_S = 0.4
#: The page a lesson is written from is settled when stage A-2 closes, and
#: writing it needs neither the card nor the bank it will teach.  On 8002 that
#: draft, grading and one self-repair took 117 s while two 2080 Ti's waited out
#: a 66 s draw, so the solve is started on its own thread the moment the
#: conditioning is cached -- and adopted, never repeated, by the learner.
BG_RECIPE_PRESYNTH_CEILING_S = 600.0
BG_RECIPE_PRESYNTH_POLL_S = 0.25

#: Whether the vessel's own text encoder may stay at home.  The name reads like a
#: switch that is turned *on*, and the meaning is deliberately inverted: nothing
#: set means ``False``, i.e. from the second look at a domain the graduated expert
#: drives the draw and the encoder is never mounted at all.  An operator who wants
#: the plain encoder path -- the A/B half of "did the expert really beat the
#: teacher at this very seed" -- sets it to ``1``, and the turn then reads the real
#: encoder and draws from it.  Nothing here names a model: an encoder is whatever
#: the checkpoint's own upstream branch is, image or audio alike.
USE_DEFAULT_ENCODER_ENV = "XMOE_RW_USE_DEFAULT_ENCODER"
#: How a walk decides it is finished.  ``threshold`` is the old contract: wait
#: until both cosines clear the bar, and never ship an unproven expert.
#: ``anytime`` is the anytime contract: when the clock or the arriving draw says
#: stop, take the best weights the walk ever scored and ship from those, even at a
#: cosine under the bar -- which is how a short window buys an expert instead of a
#: refusal.  A walk that never got worth shipping still falls back to the teacher
#: and says why.
GRADUATION_MODE_ENV = "XMOE_RW_GRADUATION_MODE"
GRADUATION_MODE_THRESHOLD = "threshold"
GRADUATION_MODE_ANYTIME = "anytime"
GRADUATION_MODES = (GRADUATION_MODE_THRESHOLD, GRADUATION_MODE_ANYTIME)
#: Ship the very first picture of a domain from the expert: read the teacher's
#: conditioning once, put the default encoder straight back down, and distill into
#: whatever time the vessel still has before it asks for the draw.
APPLY_FROM_FIRST_ENV = "XMOE_RW_APPLY_FROM_FIRST"
#: Wall-clock ceiling on that pre-draw bootstrap.  ``0`` means ask the environment,
#: and no answer means :data:`DEFAULT_APPLY_BUDGET_S` -- a window, not a licence to
#: hold the card until the lesson is perfect.
TIME_BUDGET_S_ENV = "XMOE_RW_TIME_BUDGET_S"
DEFAULT_APPLY_BUDGET_S = 20.0
#: why a walk stopped teaching and shipped what it had
CUTOFF_GATED = "gated"
CUTOFF_TIME_BUDGET = "time_budget"
CUTOFF_RENDER_ARRIVED = "render_arrived"
CUTOFF_STALLED = "stalled"
CUTOFF_IDLE = "idle"
CUTOFF_REASONS = (
    CUTOFF_GATED,
    CUTOFF_TIME_BUDGET,
    CUTOFF_RENDER_ARRIVED,
    CUTOFF_STALLED,
    CUTOFF_IDLE,
)
#: The learner state a cutoff hands over at, so ``stalled`` and ``budget`` never
#: silently read back as a plain ``idle`` with no reason attached.
CUTOFF_BY_STATE = {
    "gated": CUTOFF_GATED,
    "max_steps": CUTOFF_TIME_BUDGET,
    "budget": CUTOFF_TIME_BUDGET,
    "stalled": CUTOFF_STALLED,
    "yielded": CUTOFF_RENDER_ARRIVED,
    "stopped": CUTOFF_RENDER_ARRIVED,
}
#: How borrowed banks are handed back to the tier.  ``empty`` means "remap the
#: banks, but do not pour the old weights back" -- the engine refills the freed
#: slots from whatever is hot now, which is what a turn that will never need those
#: bytes again wants.  ``restore`` is the old behaviour and stays the default, so
#: an engine or a caller that never opted in sees exactly the turn it saw before.
#: A tier that does not know the word is answered by a plain promote.
PROMOTE_MODE_ENV = "XMOE_RW_L2_PROMOTE_MODE"
PROMOTE_MODE_RESTORE = "restore"
PROMOTE_MODE_EMPTY = "empty"
PROMOTE_MODES = (PROMOTE_MODE_RESTORE, PROMOTE_MODE_EMPTY)

#: Where the encoder's own answer for "" is kept, next to the bank and the replay.
#: A real CLIP hands back a strong constant component -- the BOS row alone sits at
#: several times the RMS of a meaningful row -- and the classifier-free branch is
#: ``uncond + cfg * (cond - uncond)``.  With ``uncond`` all zeros that subtraction
#: amplifies the constant instead of the scene, so a run whose expert never
#: learned the difference draws the *same* fixed line art for every prompt.  The
#: encoder's own empty row is what a turn that never loaded CLIP can push away.
EMPTY_BASELINE_FILENAME = "empty_baseline.safetensors"
#: Whether stage B may push *away* from that cached row.  Off by default, and the
#: real box is why: handing the encoder's own empty row to the classifier-free
#: branch burned every picture of a turn, even the one drawn with the teacher
#: itself (final image rms 1.18 -> 2.02, clipped low pixels 295k -> 1.28M).  The
#: renderer was never trained to subtract a constant text-tower row; a negative
#: has to look like "nothing at all" to it.  So the cached row stays what it
#: always was -- a measuring stick for distillation, the empty-condition
#: difference and the gate -- and only an explicit opt-in makes it a negative.
UNCOND_EMPTY_BASELINE_ENV = "XMOE_RW_UNCOND_EMPTY_BASELINE"
#: Which conditioning bridge a freshly built bank answers with.  The Perceiver
#: only ever answers by descent, and the box measured what that costs: a val
#: ``delta_cos_cond`` of 0.002 after a whole turn, because thousands of steps of
#: a cross-attention stack had to grow the difference from nothing one gradient
#: at a time.  The fork bridge instead *solves* that difference in closed form
#: the moment a teacher row exists -- a dual ridge on the empty-condition
#: residual, ``lambda`` chosen by leave-one-out error -- and puts a
#: zero-initialised residual on top, so step zero already follows the prompt and
#: learning can only add to it.  ``perceiver`` asks for the old answer by name.
COND_BRIDGE_ENV = "XMOE_RW_JIT_COND_BRIDGE"
COND_BRIDGE_FORK = "fork_swiglu"
COND_BRIDGE_PERCEIVER = "perceiver"
COND_BRIDGE_MODES = (COND_BRIDGE_FORK, COND_BRIDGE_PERCEIVER)
#: The name a caller uses -> the kind written into an interface header.  Both
#: spellings of each backend resolve, so a request may say either the knob name
#: or the kind a saved file already carries.
COND_BRIDGE_KINDS: "dict[str, str]" = {
    COND_BRIDGE_FORK: FORK_BRIDGE_KIND,
    "fork": FORK_BRIDGE_KIND,
    "swiglu": FORK_BRIDGE_KIND,
    FORK_BRIDGE_KIND: FORK_BRIDGE_KIND,
    COND_BRIDGE_PERCEIVER: SDXL_COND_BRIDGE,
    "sdxl": SDXL_COND_BRIDGE,
    SDXL_COND_BRIDGE: SDXL_COND_BRIDGE,
}
#: The fork is the default; an unknown name resolves to it rather than ending a
#: turn, and the report always says which bridge actually answered.
DEFAULT_COND_BRIDGE = COND_BRIDGE_FORK
#: How closely two different probe taps must agree on "" before the answer is
#: called the encoder's own rather than one more scene code.  A teacher that reads
#: its handed hidden state answers a different "" for every tap; a real text tower
#: answers the same bytes twice, and only those bytes are worth caching.
EMPTY_BASELINE_STABLE_COS = 0.999
#: How much of the *empty-condition difference* a scene must carry before the
#: pipeline may drop CLIP at all.  A raw cosine of 0.78 is reachable by matching
#: one shared bias, and a bridge that learned nothing else draws every prompt the
#: same way -- the collapse seen on the real box.  The gate therefore reads
#: ``delta_cos_cond`` and never the raw cosine alone.
DELTA_GATE_COS_ENV = "XMOE_RW_DELTA_GATE_COS"
DEFAULT_DELTA_GATE_COS = BLEND_LOW_COS
#: How many *different* prompts the teacher must have taught before a CLIP-free
#: draw is trusted.  One or two rows let a bridge memorise an average vector and
#: call it a style; the collapse only shows up against a prompt it has never seen.
TEACHER_SAMPLE_MIN_ENV = "XMOE_RW_TEACHER_SAMPLE_MIN"
DEFAULT_TEACHER_SAMPLE_MIN = 4
#: Whether a graduation may trust a number measured on the very scenes the solve
#: was fitted on.  A closed-form ridge over a handful of rows is the easiest
#: overfit in this pipeline: the 07:52 box fitted twelve scenes into a rank-
#: limited answer span, read ``delta_cos_cond`` 0.999977 back off its own rows,
#: promoted the fork at step eight and drew the next chapter at 0.437.  So
#: graduation refits on the scenes it set aside and reads *that* instead, and the
#: in-sample number stays where it belongs -- in the progress row.
GENERALISATION_GATE_ENV = "XMOE_RW_GENERALISATION_GATE"
#: Whether a background walk that only goes backwards may be cut short.  The
#: guard is a safety net under a self-written lesson: it moves the walk back onto
#: the weights it scored best and drops to the built-in loss, it never refuses a
#: graduation and it never touches a walk that is improving.  A walk that keeps
#: walking backwards on the built-in loss still stops on the existing stall rule.
BG_REGRESSION_GUARD_ENV = "XMOE_RW_BG_REGRESSION_GUARD"
#: How many of the distinct scenes a solve saw are held back from it.  One row in
#: four is the smallest slice that still leaves a twelve-scene replay nine rows to
#: fit on, and the split is by index rather than by chance so the same ledger
#: always produces the same held-out score.
DEFAULT_GENERALISATION_HOLDOUT = 0.25
#: How far a closed-form solve's leave-one-out error may run past "answer with
#: nothing at all" before that solve counts as memory instead of travel.  A bare
#: leave-one-out number cannot be read: the dual solve works on answers whose
#: columns have each been divided by their own amplitude, so the same arithmetic
#: reads 3.35 on a healthy twelve-row replay and 7475.53 on the fork that drew
#: three chapters of fog.  The *ratio* against replying with zero is what the
#: gate reads, and a solve that answers a stranger worse than a blank sheet does
#: falls back to the answer every scene shares.
CLOSED_FORM_LOO_CEILING_ENV = "XMOE_RW_CLOSED_FORM_LOO_CEILING"
DEFAULT_CLOSED_FORM_LOO_CEILING = 2.0
#: What a graduation has to clear besides the empty-condition difference.  The
#: 07:20 fork cleared ``delta_cos_cond`` 0.79707 on held-out scenes while its
#: pooled delta sat at 0.80283, its relative error at 0.29240 and its
#: leave-one-out ratio in the thousands -- and the picture the next chapter drew
#: against a real teacher scored ``cos_cond`` 0.0703.  Every number that was
#: measured is checked; one that was never measured stays no objection, exactly
#: as the cond gate already behaves.
GRADUATION_POOLED_GATE_ENV = "XMOE_RW_GRADUATION_POOLED_GATE"
DEFAULT_GRADUATION_POOLED_GATE = 0.80
GRADUATION_REL_MSE_GATE_ENV = "XMOE_RW_GRADUATION_REL_MSE_GATE"
DEFAULT_GRADUATION_REL_MSE_GATE = 0.45
#: How much worse a chunk's loss may end than the loss it started from before the
#: walk is put back on its own best.  The per-step guard refuses a forward value
#: above ``max(1e4, first * 10)``, so a lesson that ran 0.797917 -> 48.195941
#: across eight steps was accepted eight times and then graduated.  The ratio is
#: paired with an absolute term so a walk starting from a tiny loss is not
#: stopped for growing out of the noise floor.
BG_DIVERGENCE_LOSS_RATIO_ENV = "XMOE_RW_BG_DIVERGENCE_LOSS_RATIO"
DEFAULT_BG_DIVERGENCE_LOSS_RATIO = 4.0
#: How far a chunk's largest gradient may run past the ceiling it was handed
#: before that chunk counts as diverged.  A lesson that asks for room and then
#: steps 200x past it is not learning, and the referee's own ``diverged`` verdict
#: was already on the record for exactly such a chunk.
BG_DIVERGENCE_GRAD_RATIO_ENV = "XMOE_RW_BG_DIVERGENCE_GRAD_RATIO"
DEFAULT_BG_DIVERGENCE_GRAD_RATIO = 200.0
#: What a graduated fork's own measurement has to stay above before the word
#: ``gated_active`` is taken back off it.  The 11:41 box let F00002 keep its
#: graduation through a chapter that measured ``delta_cos_cond`` -0.121185 and
#: ``delta_rel_mse_cond`` 172.508 against a real teacher, and the chapters after
#: it asked that same broken fork to justify skipping CLIP.  A number this far
#: under the graduation bars is not a bad day, it is a bridge answering a
#: different question -- so the fork goes back to ``maturing`` and the teacher
#: comes back on the card until the fork earns the word again.
FORK_DEMOTE_DELTA_FLOOR_ENV = "XMOE_RW_FORK_DEMOTE_DELTA_FLOOR"
DEFAULT_FORK_DEMOTE_DELTA_FLOOR = 0.50
FORK_DEMOTE_REL_MSE_CEILING_ENV = "XMOE_RW_FORK_DEMOTE_REL_MSE_CEILING"
DEFAULT_FORK_DEMOTE_REL_MSE_CEILING = 2.0
#: How many of stage A-1's first steps ramp the learning rate in after the
#: closed form has already landed the answer.  The 11:41 solve parked the bridge
#: at ``loss=0.147633`` and the very next AdamW step asked for a gradient of
#: 4395 and left at ``loss=26.676556``: Adam's first step is ``lr`` in whatever
#: direction the gradient points, so a rate tuned for a walk starting from zero
#: is a shove from a point that was already standing.  The ramp is the ordinary
#: answer, and it only ever applies behind a solve -- a bridge that still has
#: nothing on it keeps the whole rate it has always had.
STAGE_A1_WARMUP_STEPS_ENV = "XMOE_RW_STAGE_A1_WARMUP_STEPS"
DEFAULT_STAGE_A1_WARMUP_STEPS = 32
#: How many chunks in a row may be refused as diverged before stage A-1 stops
#: walking at all.  The same pass threw its best edge away at step 8 and then
#: spent 112 more steps -- every one of them refused, none of them banked --
#: before handing the render the weights of the last one.
STAGE_A1_DIVERGENCE_STREAK_ENV = "XMOE_RW_STAGE_A1_DIVERGENCE_STREAK"
DEFAULT_STAGE_A1_DIVERGENCE_STREAK = 2
#: Whether a turn whose cold slots moved under the bank may still drop the
#: teacher.  LLM hidden states sit close together -- an unrelated English prompt
#: measured ``nearest_sim`` 0.9265 against a Japanese chapter summary -- so a
#: similarity score alone does not say this turn is asking the thing the fork was
#: taught on.  Seven of eight slots retargeted, on top of a teacher that was
#: never consulted, drew three chapters of fog; so a retargeted turn goes back to
#: the teacher unless an operator says otherwise.
DIRECT_REQUIRES_SLOT_MATCH_ENV = "XMOE_RW_DIRECT_REQUIRES_SLOT_MATCH"
#: Whether a session runs the progressive schedule: every picture goes out at its
#: deadline from the expert alone, the distill keeps running underneath the next
#: chapter, and every chapter already drawn is drawn again from the same fork on
#: the newest weights.  The 07:20 box shipped three chapters of fog because one
#: graduation decision at the start of a chapter was read as the end of learning;
#: this switch makes learning continuous and makes the picture a snapshot of
#: wherever the walk had got to.  Off by default, and off is every byte of the old
#: behaviour: one blend decision, one teacher-or-expert call, one picture.
PROGRESSIVE_RERENDER_ENV = "XMOE_RW_PROGRESSIVE_RERENDER"
#: Whether the vessel keeps distilling after the last chapter, and re-draws the
#: whole set when it stops.  Unset means on whenever progressive mode is on: the
#: last chapter is the least-trained one of the run, and calling it a finish is how
#: a session with another minute of card available ships the weights it had at
#: step zero.
POST_CHAPTER_CONTINUE_ENV = "XMOE_RW_POST_CHAPTER_CONTINUE"
#: What "finished" means for a progressive run: the smallest of ``cos_cond``,
#: ``cos_pooled``, ``delta_cos_cond`` and ``delta_cos_pooled`` measured across every
#: scene the session collected.  One in-sample cosine of 0.9994 bought three broken
#: chapters, so four scores have to agree before a walk may call its result
#: finished.
FINAL_TARGET_SCORE_ENV = "XMOE_RW_FINAL_TARGET_SCORE"
DEFAULT_FINAL_TARGET_SCORE = 0.90
#: Wall-clock ceiling for the after-chapters walk, so a slow card still hands the
#: vessel its last picture instead of distilling into next week.
POST_CHAPTER_BUDGET_S_ENV = "XMOE_RW_POST_CHAPTER_BUDGET_S"
DEFAULT_POST_CHAPTER_BUDGET_S = 180.0
#: Step ceiling for the same walk: the clock is kind to a small synthetic bank and
#: unkind to a real UNet, and an operator who asked for 180 s should not get 600
#: steps either.
POST_CHAPTER_MAX_STEPS_ENV = "XMOE_RW_POST_CHAPTER_MAX_STEPS"
DEFAULT_POST_CHAPTER_MAX_STEPS = 800
#: How much relative cond error the final bar tolerates beside the four cosines.
#: A bridge can clear 0.90 on all four and still answer a hundred times off in
#: length -- the shape of every blown-out picture this pipeline has produced -- so
#: the distance is part of the bar and not a footnote to it.
POST_CHAPTER_REL_MSE_CEILING_ENV = "XMOE_RW_POST_CHAPTER_REL_MSE_CEILING"
DEFAULT_POST_CHAPTER_REL_MSE_CEILING = 0.25
#: How many scenes a progressive session remembers for its re-draws.  Twelve draws
#: of one chapter summary are one lesson, and a re-draw list that runs past a
#: handful of chapters costs the vessel a minute it never asked for.
PROGRESSIVE_SCENE_LIMIT = 24
#: The floor a relative cond error is divided by when it is folded into one
#: quality number.  A bridge that answers the teacher exactly leaves 0.0 behind,
#: and a score built by dividing by that would be infinite rather than perfect.
PROGRESSIVE_REL_MSE_FLOOR = 1e-9
#: Where a progressive session pins the fork and the cold slot set it must not
#: change between chapters, together with the scenes it collected for re-draws.  A
#: chapter cycle builds a fresh session per chapter, so anything that has to
#: survive from chapter one to the last re-draw has to live in a file.
PROGRESSIVE_PIN_FILENAME = "progressive_pin.json"
#: Every tensor of a fork bridge that can carry an answer: the amplitude the
#: encoder pays for every prompt, the directions the answers span, the
#: coefficients that walk them, and the one layer of the residual branch that was
#: zeroed at build time.  All of them start at exactly zero, so a clone where all
#: of them are *still* zero answers every tap with nothing at all -- and that is
#: the state a ``direct_clip_free`` turn must never be allowed to draw from.
BRIDGE_ANSWER_KEYS: "tuple[str, ...]" = (
    "anchor_cond",
    "anchor_pooled",
    "ridge_coef",
    "ridge_answer_mean",
    "out_basis",
)
#: Which leg of a residual block closes it, by block shape rather than by name:
#: the SwiGLU block carries its width on the gate, the plain MLP on its up leg.
BRIDGE_RESIDUAL_CLOSING: "dict[str, str]" = {
    RESIDUAL_MLP: "residual.up",
    RESIDUAL_SWIGLU: "residual.down",
}
#: How loudly the position / feature-block balance term speaks.  A row-mean MSE
#: lets one position -- the BOS row -- take most of the squared error, and one half
#: of the feature axis take most of the rest, so a bridge can clear a 0.78 cosine
#: while the tokens that carry the picture learn nothing.  The term only ever
#: speaks about the *empty-condition difference*: a state that has never met a
#: teacher has no way to tell a fixed bias from a loud word, so it keeps the loss
#: it has always descended and these weights stay silent.
DISTILL_BALANCE_ENV = "XMOE_RW_DISTILL_BALANCE_WEIGHT"
DEFAULT_DISTILL_BALANCE_WEIGHT = 1.0
#: How a feature axis is cut for the balance term.  Both numbers are requests and
#: never geometry: a narrow vessel answers with the blocks it can afford, a wide
#: one with more, and nothing here has to know either width in advance.
DEFAULT_FEATURE_BLOCKS = 8
DEFAULT_FEATURE_BLOCK_UNIT = 256
#: The least energy a position or block may claim before it stops being able to
#: carry a relative error.  Padding rows sit near zero, and an unguarded divide
#: turns one quiet band into the loudest term in the loss.  The floor is a
#: fraction of the *whole* target's own energy and it is **added** to each band
#: rather than taken as a maximum, so a quiet band is worth a bounded few times a
#: loud one and never a hundred.  Measured on a CLIP-shaped target whose second
#: half sits at a fifth of the amplitude: a bare divide amplified the quiet blocks
#: by up to 78x, and the walk ran backwards (loss 5.92 -> 31.7) with the cosine
#: frozen at 0.61 -- the balance term had become the problem it was written for.
DEFAULT_BALANCE_ENERGY_FLOOR = 0.25
#: How many seed prompts one first teacher window may spend.  The chance opens
#: once -- CLIP is on the card and the chapter text is in hand -- and paying for a
#: dozen short encodes now is what stops the bridge learning the average of a
#: single sentence and shipping that as a style for the rest of the book.
BOOTSTRAP_SEED_MAX_ENV = "XMOE_RW_BOOTSTRAP_SEED_MAX"
DEFAULT_BOOTSTRAP_SEED_MAX = 12
#: Short general sentences used when the chapter text alone does not carry enough
#: variety.  They name no model and no modality; they are the contrast rows that
#: keep a bridge from answering every prompt with one averaged vector.
BOOTSTRAP_CONTRAST_PHRASES: tuple[str, ...] = (
    "a stone on white sand",
    "rain against a window",
    "a lamp lit at midnight",
    "two birds over a lake",
    "an empty chair by a fire",
    "salt wind on a deck",
    "a road bending into fog",
    "one apple on a blue cloth",
)


def _env_seconds(name: str, default: float, *, floor: float, ceiling: float) -> float:
    """Read one tunable from the environment, clamped and never raising."""
    try:
        value = float(str(os.environ.get(name, "")).strip())
    except (TypeError, ValueError):
        return default
    if value != value:
        return default
    return max(floor, min(ceiling, value))


def _env_flag(name: str, default: bool = False) -> bool:
    """Read one on/off switch from the environment without inventing an answer.

    Only the ordinary spellings count.  Anything else -- a typo, a stray ``2``, an
    empty string -- keeps the default, because a silently inverted switch is worse
    than an ignored one: this one decides whether a picture is drawn by a learned
    expert or by the checkpoint's own encoder.
    """
    raw = str(os.environ.get(name, "")).strip().lower()
    if raw in ("1", "true", "yes", "on"):
        return True
    if raw in ("0", "false", "no", "off"):
        return False
    return bool(default)


class JitSynthesisError(RuntimeError):
    """Raised for an unusable stage request or a broken teacher backend."""


# --------------------------------------------------------------------------- #
# loss helpers
# --------------------------------------------------------------------------- #
def _mse(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Mirror of ``src/xmoe_rw/evolution.py:542`` -- kept local so the JIT loss
    reads the same way as the arena loss it was modelled on."""
    return (pred - target).pow(2).mean()


def _relative_mse(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Squared error measured against **the target's own RMS**, per row.

    The absolute form ``_mse`` is unusable on a real vessel: an ``h_post`` tap
    from the 125B runs carries values in ``[-108, +108]``, so ``(pred-target)^2``
    alone is ``O(400)`` and buries the cosine term (bounded by 2) that is the
    only part carrying scene meaning.  Measured that way the guard refused every
    step -- ``loss_think`` sat flat at 423.65 across three steps while
    ``eval_cos`` walked *down* from -0.55 to -0.73.

    Dividing by ``rms(target)`` (detached, so it is a constant scale and not a
    second gradient path) makes each term O(1) whatever amplitude the vessel
    ships, which is what lets the CLIP term, the Think term and the router term
    share one weighted sum at all.  A target of all zeros keeps its own
    amplitude: ``clamp_min`` stops the divide, and the residual stays zero.
    """
    rows_p = pred.reshape(1, -1) if pred.dim() <= 1 else pred.reshape(pred.shape[0], -1)
    rows_t = target.reshape(1, -1) if target.dim() <= 1 else target.reshape(target.shape[0], -1)
    scale = rows_t.detach().pow(2).mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-6)
    return ((rows_p - rows_t) / scale).pow(2).mean()


def _cosine(pred: torch.Tensor, target: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Differentiable ``(loss, cosine)``, flattened per row like ``_cos_loss``."""
    if pred.dim() <= 1:
        pred = pred.reshape(1, -1)
        target = target.reshape(1, -1)
    else:
        pred = pred.reshape(pred.shape[0], -1)
        target = target.reshape(target.shape[0], -1)
    sims = F.cosine_similarity(pred, target, dim=-1)
    return 1.0 - sims.mean(), sims


def align_pair(
    pred: torch.Tensor, target: torch.Tensor, *, name: str = "target"
) -> tuple[torch.Tensor, torch.Tensor]:
    """Make ``pred`` / ``target`` comparable, pooling tokens when lengths differ.

    A ``[1, 77, 2048]`` prediction against a ``[1, 64, 2048]`` remembered target
    is a *token count* difference, not a width one, so both sides pool to one
    vector per row instead of raising.  A width difference has no sensible
    interpretation and is refused.
    """
    if pred.device != target.device:
        # A remembered teacher row read back off disk arrives on the host while
        # the prediction that has to match it lives on the card.  Every loss
        # below is a binary op across exactly this pair, so unifying the device
        # once here is what keeps ``clip_distill_loss`` / ``think_distill_loss``
        # from raising.  Width and length are still judged on the original
        # shapes, which is why this sits above the shape checks.
        target = target.to(device=pred.device)
    if tuple(pred.shape) == tuple(target.shape):
        return pred, target
    if int(pred.shape[0]) != int(target.shape[0]):
        raise JitSynthesisError(
            f"{name} has {int(target.shape[0])} rows, the prediction has "
            f"{int(pred.shape[0])}; shapes {tuple(pred.shape)} vs {tuple(target.shape)}"
        )
    if int(pred.shape[-1]) != int(target.shape[-1]):
        raise JitSynthesisError(
            f"{name} carries {int(target.shape[-1])} features, the prediction carries "
            f"{int(pred.shape[-1])}; shapes {tuple(pred.shape)} vs {tuple(target.shape)}"
        )
    return row_form(pred), row_form(target)


def row_form(tensor: torch.Tensor) -> torch.Tensor:
    """One row per batch item, mean-pooling every token axis away.

    Folding a token axis into the feature axis (``[1, 77, N]`` -> ``[1, 77*N]``)
    would make a 77-token prediction incomparable with a 64-token memory, so the
    axes are pooled, never flattened.  ``[T, N]`` and ``[N]`` both become one row.
    """
    if tensor.dim() <= 2:
        return tensor.reshape(1, -1) if tensor.dim() <= 1 else tensor
    pooled = tensor
    while pooled.dim() > 2:
        pooled = pooled.mean(dim=1)
    return pooled


def feature_block_bounds(
    width: int,
    requested: int = DEFAULT_FEATURE_BLOCKS,
    unit: int = DEFAULT_FEATURE_BLOCK_UNIT,
) -> list[tuple[int, int]]:
    """Cut a feature axis into ``[start, stop)`` blocks without knowing its width.

    ``requested`` and ``unit`` are wishes, never geometry: a wide axis takes the
    blocks its amplitude can afford, a narrow one takes fewer, and a tiny one
    takes a single block and therefore no block term at all.  Nothing here names
    a hidden size, which is the point -- the balance term has to work on whatever
    vessel the engine happens to be holding.
    """
    total = max(0, int(width))
    if total <= 0:
        return []
    blocks = max(1, int(requested))
    unit = max(1, int(unit))
    if total >= unit:
        blocks = max(1, min(blocks, total // unit))
    span = -(-total // blocks)
    bounds: list[tuple[int, int]] = []
    start = 0
    while start < total:
        stop = min(total, start + span)
        bounds.append((start, stop))
        start = stop
    return bounds


def _flat_rows(tensor: torch.Tensor) -> torch.Tensor:
    """One row per batch item, folding every other axis into the feature axis."""
    if tensor.dim() <= 1:
        return tensor.reshape(1, -1)
    return tensor.reshape(int(tensor.shape[0]), -1)


def _zero_term(tensor: torch.Tensor) -> torch.Tensor:
    """A differentiable zero that still hangs off ``tensor``'s graph."""
    return tensor.sum() * 0.0


def _wider_than(tensor: torch.Tensor) -> torch.Tensor:
    """The same numbers at a precision able to see a prompt-sized difference.

    Half precision carries about three decimal digits, and a teacher row's fixed
    part sits several times above the part one sentence explains.  Ask for that
    difference in float32 and it survives the subtraction; ask for it in the
    plane's own dtype and it is rounded away before the loss ever sees it.  The
    cast is one autograd flows back through by itself, so the walk keeps training
    exactly the weights it always trained.
    """
    if tensor.dtype in (torch.bfloat16, torch.float16):
        return tensor.float()
    return tensor


def _scale_free_mse(
    pred_rows: torch.Tensor,
    target_rows: torch.Tensor,
    *,
    floor_ref: torch.Tensor | None = None,
) -> torch.Tensor:
    """Squared error divided by each row's own amplitude.

    ``floor_ref`` widens that divisor with a slice of the *whole* target, which
    is what keeps a quiet band -- a padding position, a low-norm feature block --
    from turning a residual of nothing into the loudest term in the loss.
    """
    target_energy = target_rows.detach().pow(2).mean(dim=-1, keepdim=True)
    if floor_ref is not None:
        target_energy = target_energy + DEFAULT_BALANCE_ENERGY_FLOOR * (
            _flat_rows(floor_ref).detach().pow(2).mean()
        )
    error = (pred_rows - target_rows).pow(2).mean(dim=-1, keepdim=True)
    return (error / target_energy.clamp_min(1e-12)).mean()


def _delta_frames(
    pred: torch.Tensor, target: torch.Tensor, baseline: Any
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Subtract the encoder's own empty answer from both sides of a comparison.

    ``None`` whenever the baseline does not fit, on purpose: a turn that has
    never been handed a real ``""`` row keeps the old loss and the old metric,
    so the difference changes behaviour only where it can actually be measured.
    A baseline holding a single row broadcasts against a batch of N for free.

    The subtraction is taken one precision wider than the plane it came from, and
    that is not decoration.  A card runs bf16, where a number near 0.4 is spaced
    by 1/512: what a prompt adds to nothing is smaller than that, so the box
    reported a single frozen ``delta_cos_cond`` for fourteen chunks straight while
    the raw cosine next to it ran from -0.24 up to 0.48.  Every reader of this
    pair -- the loss, the balance term, the progress row, the stall watch -- is
    only as sharp as this subtraction.
    """
    if not isinstance(baseline, torch.Tensor):
        return None
    if baseline.device != pred.device:
        baseline = baseline.to(device=pred.device)
    if tuple(pred.shape) != tuple(target.shape):
        pred = row_form(pred)
        target = row_form(target)
    if tuple(pred.shape) != tuple(target.shape):
        return None
    if int(pred.shape[-1]) != int(baseline.shape[-1]):
        return None
    try:
        delta_pred = _wider_than(pred) - _wider_than(baseline)
        delta_target = _wider_than(target) - _wider_than(baseline)
    except RuntimeError:
        return None
    if tuple(delta_pred.shape) != tuple(delta_target.shape):
        return None
    return delta_pred, delta_target


def _band_scale(energy: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, float] | None:
    """Divisor and relevance weight for a set of bands priced the same way.

    ``energy`` is each band's own target energy -- one number per token position
    or per feature block.  Dividing a band by ``own + floor * mean`` equalizes the
    price without letting a silent band scream, and the same ratio kept as a
    relevance weight tells the cosine half which bands a prompt actually moved.
    The third slot is the floor a cosine may safely divide by: the same fraction
    of the mean band power, in the same units as a band's own squared amplitude.
    ``None`` comes back when the target *is* the empty answer everywhere: nothing
    moved, so there is no band to price and a bare divide would turn a residual of
    nothing into a loss of billions.
    """
    detached = energy.detach()
    base = float(detached.mean().item())
    if not base > 0.0:
        return None
    floor = DEFAULT_BALANCE_ENERGY_FLOOR * base
    scale = (detached + floor).clamp_min(1e-12)
    return scale, detached / scale, floor


def _band_cosine(pred: torch.Tensor, target: torch.Tensor, floor: float) -> torch.Tensor:
    """``1 - cos`` of one band, with the divisor floored by the target's size.

    A plain cosine divides by the prediction's norm, so a band the bridge has not
    grown yet hands back a gradient of ``1 / 1e-8``.  Adam parks on top of that
    number: on a synthetic CLIP-shaped scene starting from zero weights, the very
    first step measured a ``1.2e8`` gradient, the second moment swallowed it, and
    the walk sat 6 loss units above the minimum for the next 400 steps.  Adding a
    fraction of the *target* band power to the divisor changes nothing once a
    prediction exists and keeps the gradient finite while it does not.
    """
    left = pred
    right = target.detach()
    dot = (left * right).sum(dim=-1)
    divisor = (
        pred.pow(2).sum(dim=-1).add(floor).clamp_min(1e-12).sqrt()
        * right.pow(2).sum(dim=-1).clamp_min(1e-12).sqrt()
    )
    return 1.0 - dot / divisor


def _position_balance(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Charge every token position by its own energy instead of by its size.

    A plain mean over ``[B, S, D]`` hands the squared error to whichever position
    is loudest, and on a real text tower that is the BOS row: several times the
    RMS of a row that carries a word.  A bridge can therefore drive the summed
    loss almost to zero by fitting the constant every prompt shares while the
    tokens that decide the picture learn nothing at all.  Dividing each position
    by its own amplitude -- with a floor, so padding rows cannot scream -- makes
    one position worth the same as any other, whatever the sequence length is.
    The cosine half is priced by that same ratio, so a padding row the empty
    answer already covers cannot be asked for a direction it never had.
    """
    if pred.dim() < 3:
        return _zero_term(pred)
    if tuple(pred.shape[-2:]) != tuple(target.shape[-2:]):
        return _zero_term(pred)
    power = target.detach().pow(2).sum(dim=-1)
    tuned = _band_scale(power.mean(dim=0))
    if tuned is None:
        return _zero_term(pred)
    scale, relevance, floor = tuned
    error = (pred - target).pow(2).sum(dim=-1)
    relative = (error / scale).mean()
    cosine = (_band_cosine(pred, target, floor) * relevance).mean()
    return relative + cosine


def _block_balance(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Charge every slice of the feature axis the same price.

    Teacher rows come with loud halves and quiet ones -- a measured 1.5x RMS gap
    between the first and last part of the very same tensor -- and one relMSE
    across the whole row belongs to the loud part.  The axis is cut by
    :func:`feature_block_bounds`, which asks the tensor how wide it is rather
    than assuming an answer, and each block is scored relative to itself.
    """
    pred_rows = _flat_rows(pred)
    target_rows = _flat_rows(target)
    if tuple(pred_rows.shape) != tuple(target_rows.shape):
        return _zero_term(pred)
    bounds = feature_block_bounds(int(pred_rows.shape[-1]))
    if len(bounds) < 2:
        return _zero_term(pred)
    powers = torch.stack(
        [target_rows[:, start:stop].detach().pow(2).sum(dim=-1).mean() for start, stop in bounds]
    )
    tuned = _band_scale(powers)
    if tuned is None:
        return _zero_term(pred)
    _, relevance, floor = tuned
    total = _zero_term(pred)
    for index, (start, stop) in enumerate(bounds):
        block_pred = pred_rows[:, start:stop]
        block_target = target_rows[:, start:stop]
        weight = relevance[index]
        total = (
            total
            + weight
            * (
                _scale_free_mse(block_pred, block_target, floor_ref=target_rows)
                + _band_cosine(block_pred, block_target, floor).mean()
            )
        )
    return total / float(len(bounds))


def clip_distill_loss(
    pred_cond: torch.Tensor,
    target_cond: torch.Tensor,
    pred_pooled: torch.Tensor,
    target_pooled: torch.Tensor,
    *,
    baseline_cond: Any = None,
    baseline_pooled: Any = None,
    balance_weight: Any = DEFAULT_DISTILL_BALANCE_WEIGHT,
) -> dict[str, Any]:
    """``L_clip = relMSE(c) + (1-cos(c)) + relMSE(p) + (1-cos(p))``.

    Both SDXL conditioning outputs are distilled: ``prompt_embeds`` is what the
    UNet cross-attends to, ``pooled`` is what its ADM input consumes, and a
    bridge that nails one while ignoring the other still draws nothing.

    The MSE halves are scale-free (:func:`_relative_mse`), so a teacher whose
    embeds sit at amplitude 0.25 and one at amplitude 40 -- real SDXL embeds are
    nearer the latter -- train the same bridge at the same learning rate.

    Handed the encoder's own answer for ``""``, the loss gains the same cosine
    and scale-free MSE recomputed on the *difference* from that baseline, plus a
    balance term that charges every token position and every feature block of
    that difference the same price.  Both aim at one measured failure: a bridge that fits only the
    constant the text tower adds to every prompt scores ``cos_cond`` near 0.78
    and ``cos_pooled`` near 0.99 while the part of the tensor that carries the
    scene learns nothing, and every prompt then draws the same fixed line art.
    The raw cosines stay in the row for the old readers; ``delta_cos_*`` is the
    part that can no longer be fooled by a shared bias.
    """
    cond_pred, cond_target = align_pair(pred_cond, target_cond, name="clip prompt_embeds")
    pooled_pred, pooled_target = align_pair(pred_pooled, target_pooled, name="clip pooled")
    cond_cos_loss, cond_sims = _cosine(cond_pred, cond_target)
    pooled_cos_loss, pooled_sims = _cosine(pooled_pred, pooled_target)
    loss_cond = _relative_mse(cond_pred, cond_target) + cond_cos_loss
    loss_pooled = _relative_mse(pooled_pred, pooled_target) + pooled_cos_loss
    loss = loss_cond + loss_pooled
    delta_cond = _delta_frames(cond_pred, cond_target, baseline_cond)
    delta_pooled = _delta_frames(pooled_pred, pooled_target, baseline_pooled)
    delta_cos_cond: float | None = None
    delta_cos_pooled: float | None = None
    delta_rel_mse_cond: float | None = None
    if delta_cond is not None:
        delta_pred, delta_target = delta_cond
        delta_cond_loss, delta_cond_sims = _cosine(delta_pred, delta_target)
        delta_cond_mse = _scale_free_mse(delta_pred, delta_target, floor_ref=cond_target)
        delta_cos_cond = float(delta_cond_sims.mean().detach().item())
        delta_rel_mse_cond = float(delta_cond_mse.detach().item())
        loss = loss + delta_cond_loss + delta_cond_mse
    if delta_pooled is not None:
        delta_pred, delta_target = delta_pooled
        delta_pooled_loss, delta_pooled_sims = _cosine(delta_pred, delta_target)
        delta_pooled_mse = _scale_free_mse(delta_pred, delta_target, floor_ref=pooled_target)
        delta_cos_pooled = float(delta_pooled_sims.mean().detach().item())
        loss = loss + delta_pooled_loss + delta_pooled_mse
    try:
        weight = float(balance_weight)
    except (TypeError, ValueError):
        weight = DEFAULT_DISTILL_BALANCE_WEIGHT
    if weight != weight or weight < 0.0:
        weight = DEFAULT_DISTILL_BALANCE_WEIGHT
    balance = _zero_term(cond_pred)
    if delta_cond is not None:
        # The bands to price are the ones the prompt moved, never the ones the
        # encoder adds to every prompt: with no empty answer there is no way to
        # tell the two apart, and a reweighting guessed from the raw rows can slow
        # a walk that was already heading the right way.
        balance_pred, balance_target = delta_cond
        balance = _position_balance(balance_pred, balance_target) + _block_balance(
            balance_pred, balance_target
        )
    loss = loss + weight * balance
    return {
        "loss": loss,
        "loss_cond": loss_cond,
        "loss_pooled": loss_pooled,
        "cos_cond": float(cond_sims.mean().detach().item()),
        "cos_pooled": float(pooled_sims.mean().detach().item()),
        "delta_cos_cond": delta_cos_cond,
        "delta_cos_pooled": delta_cos_pooled,
        "delta_rel_mse_cond": delta_rel_mse_cond,
        "loss_balance": float(balance.detach().item()),
    }


def walk_improving(
    probe: "Mapping[str, Any]",
    held: "Mapping[str, Any]",
    *,
    loss_held: "float | None" = None,
    eps: float = DEFAULT_BG_STALL_EPS,
) -> bool:
    """Did this chunk teach the walk anything, on any of the honest measures?

    ``held`` is the best the walk has banked so far and ``probe`` is where it
    stands now; ``loss_held`` is the previous chunk's loss.  The raw cosine floor
    is the promise a step may never fall through, but it is also the one measure a
    bridge can pay for with a constant every prompt shares -- and the number that
    dips on the way up.  The empty-condition difference says what a prompt adds to
    nothing, and a falling loss says the walk is still climbing at all.  A chunk
    that is improving on *any* of the three is not a stalled one: the box closed a
    pre-draw walk ``stalled`` at step 88 while its loss ran 11.0 -> 8.625 and its
    ``delta_cos_cond`` ran 0.418 -> 0.463, on four chunks in which the raw cosine
    dipped and the clock still had eighteen seconds on it.
    """
    quality = probe.get("quality")
    if quality is None:
        return False
    before = held.get("quality")
    if before is None or float(quality) > float(before):
        return True
    delta = probe.get("delta_cos_cond")
    if delta is not None:
        remembered = held.get("delta_cos_cond")
        if remembered is None or float(delta) > float(remembered) + eps:
            return True
    loss = probe.get("loss")
    return bool(
        loss is not None
        and loss_held is not None
        and float(loss) < float(loss_held) - eps
    )


def unit_rms(tensor: torch.Tensor) -> torch.Tensor:
    """Divide every row by its own RMS (an RMSNorm without the affine part)."""
    rows = tensor.reshape(1, -1) if tensor.dim() <= 1 else tensor.reshape(tensor.shape[0], -1)
    scale = rows.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-6)
    return (rows / scale).reshape(tensor.shape)


def think_distill_loss(
    hidden_tilde: torch.Tensor, hidden_post: torch.Tensor
) -> dict[str, Any]:
    """``L_think = MSE(rms(h~), rms(h_post)) + (1 - cos(h~, h_post))``.

    Grows the RW slot in the direction of "what the vessel made of this scene
    after thinking", from the pre-think tap it was fed.

    Both sides are RMS-normalised before the MSE, i.e. the term distills
    *direction* and nothing else, and that is load-bearing twice over:

    * An absolute ``MSE(h~, h_post)`` is unusable -- a real post-Think tap
      swings to ``[-108, +108]``, so the term alone is ``O(400)``.  It drowned
      the CLIP term (bounded by 4), stopped every other term from moving the
      sum, and the measured symptom was ``eval_cos`` walking *down* from
      -0.55 to -0.73 with ``loss_think`` pinned at 423.65.
    * Even divided by the target's RMS, the amplitude half still asks
      ``hidden_tilde`` to reach ``rms 18`` from a ``rms 1`` pre-think tap.  The
      only way to get there is to inflate the RW gate, and ``hidden_tilde`` is
      also the bridge's input -- so the CLIP conditioning gets dragged along.
      Measured on a 125B-shaped tap: stage A-1 lifted ``cos_cond`` to
      ``+0.781``, then six Think steps with the target-scaled MSE took it back
      to ``-0.476``, while the direction-only form held ``+0.729``.

    A vessel's hidden-state amplitude is a property of the layer, not of the
    scene; what has to be reproduced is what the layer *pointed at*.
    """
    pred, target = align_pair(hidden_tilde, hidden_post, name="hidden_post")
    cos_loss, sims = _cosine(pred, target)
    loss_mse = _mse(unit_rms(pred), unit_rms(target))
    return {
        "loss": loss_mse + cos_loss,
        "loss_mse": loss_mse,
        "cos": float(sims.mean().detach().item()),
    }


def _shown(value: Any, *, digits: int = 4) -> str:
    """A number for a note, or the plain word that says it was never measured."""
    number = _finite_or_none(value)
    if number is None:
        return "unmeasured"
    return f"{number:.{max(0, int(digits))}f}"


def bridge_carries_an_answer(bridge: Any) -> bool:
    """False only when every tensor that could answer a tap is still exactly zero.

    This is the question a ``direct_clip_free`` turn has to be able to ask: it
    opens no encoder, so it cannot measure what it is about to draw, and the
    07:52 box drew two chapters off a rebuilt clone whose answer tensors were all
    still zero -- the same picture twice, one byte apart from itself.  ``solved``
    is a different question: a teacher that never reads the tap leaves a learned
    basis with no coefficients to drive it, and that clone was still taught
    something, so its turn keeps the shortcut it always had.
    """
    try:
        state = bridge.state_dict()
    except (AttributeError, RuntimeError, TypeError):
        return True
    closing = BRIDGE_RESIDUAL_CLOSING.get(str(getattr(bridge, "residual_kind", "")))
    names = list(BRIDGE_ANSWER_KEYS)
    if closing:
        names.append(closing + ".weight")
        names.append(closing + ".bias")
    for name in names:
        tensor = state.get(name)
        if tensor is None:
            continue
        try:
            energy = float(tensor.detach().abs().amax())
        except (RuntimeError, ValueError, TypeError):
            continue
        if energy > 0.0:
            return True
    return False


def closed_form_generalisation(
    features: torch.Tensor,
    answers: torch.Tensor,
    *,
    cond_width: int,
    output_rank: int,
    holdout: Any = DEFAULT_GENERALISATION_HOLDOUT,
    lambdas: "Sequence[float] | None" = None,
    predict_held: "Callable[[Sequence[int]], torch.Tensor] | None" = None,
) -> dict[str, Any]:
    """Refit the closed form on some scenes and score it on the ones it did not see.

    A dual ridge over a dozen scenes answers *its own* rows almost for free: the
    answer span is rank-limited, the design is centred, and the intercept carries
    whatever every prompt shares, so an in-sample ``delta_cos_cond`` of 0.999977
    only proves the solve remembered twelve rows.  The 07:52 box graduated a fork
    on exactly that number -- twelve scenes, eight steps -- and the next chapter
    scored the same scene at 0.437, so a gate that reads a fitted number is a gate
    that opens on memorisation.  This asks the one question a solve cannot answer
    about itself: what does it say about a scene it was never shown?

    ``features`` is ``[N, feature_count]`` and ``answers`` is ``[N, flat_width]``
    holding the *difference from the empty condition* -- the same rows, with the
    same subtraction, that ``fit_closed_form`` is handed.  Rows are split by index
    and never by chance, so one ledger always yields one score.  The fit is the
    arithmetic of ``fit_closed_form`` (centred design, one scale per answer column,
    a per-half output basis, a lambda picked by leave-one-out) run on the kept rows
    alone, and the score is that refit read against the held rows: a rank-limited
    basis that caught the picture keeps its cosine, and a solve that only caught
    the shared constant falls to whatever a stranger is worth.

    Fewer than three scenes means there is nothing to hold out; every score then
    comes back ``None`` with a reason, so a small state keeps the decision it used
    to make instead of being refused by arithmetic.

    ``predict_held`` is the second half of the question.  A refit closed form is
    not what a chapter draws with: the fork that graduates carries the live
    bridge, residual and all, and the 07:20 box proved the two can disagree --
    a held-out refit scored 0.79707 while the weights actually shipped scored
    0.085305 against a real teacher.  When a caller hands in a callable that
    answers the held rows *with the weights that will be saved*, those numbers
    are reported alongside the refit as ``model_delta_cos_*``, and a graduation
    gate may read the stricter pair.  Unusable or absent, the model scores come
    back ``None`` and the refit stays the whole story.
    """
    unmeasured: dict[str, Any] = {
        "delta_cos_cond": None,
        "delta_cos_pooled": None,
        "delta_rel_mse_cond": None,
        "model_delta_cos_cond": None,
        "model_delta_cos_pooled": None,
        "model_delta_rel_mse_cond": None,
        "model_measured": False,
        "seen_cos_cond": None,
        "seen_cos_pooled": None,
        "rows": 0,
        "fitted_rows": 0,
        "held_rows": 0,
        "lambda": None,
        "loo_relative_error": None,
        "loo_relative_ratio": None,
        "reason": "",
    }
    feats = features.detach().to(torch.float32)
    tgts = answers.detach().to(torch.float32)
    if int(feats.dim()) != 2 or int(tgts.dim()) != 2:
        return dict(unmeasured, reason="rows must be matrices")
    rows = int(feats.shape[0])
    if rows < 1 or rows != int(tgts.shape[0]):
        return dict(unmeasured, rows=rows, reason="feature and answer counts disagree")
    if int(feats.shape[1]) < 1 or int(tgts.shape[1]) < 1:
        return dict(unmeasured, rows=rows, reason="there is nothing to follow")
    if not bool(torch.isfinite(feats).all()) or not bool(torch.isfinite(tgts).all()):
        return dict(unmeasured, rows=rows, reason="a row is not finite")
    share = _finite_or_none(holdout)
    if share is None or not (0.0 < share < 1.0):
        share = float(DEFAULT_GENERALISATION_HOLDOUT)
    ceiling = max(2, int(round(1.0 / share)))
    held = [index for index in range(rows) if (index + 1) % ceiling == 0]
    if not held:
        held = [rows - 1]
    picked = set(held)
    kept = [index for index in range(rows) if index not in picked]
    if rows < 3 or len(kept) < 2:
        return dict(
            unmeasured,
            rows=rows,
            fitted_rows=len(kept),
            held_rows=len(held),
            reason="too few distinct scenes to hold one out",
        )
    train_features, train_answers = feats[kept], tgts[kept]
    mean, inv_scale, design = cond_bridge_standardize(train_features)
    if not bool(design.any()):
        return dict(
            unmeasured,
            rows=rows,
            fitted_rows=len(kept),
            held_rows=len(held),
            reason="the fitted scenes do not differ",
        )
    scale = cond_bridge_column_scale(train_answers)
    scaled = train_answers / scale
    rank = max(1, int(output_rank))
    basis = cond_bridge_block_basis(scaled, int(cond_width), rank)
    width = min(int(basis.shape[1]), rank)
    basis = basis[:, :width]
    if width < 1:
        return dict(
            unmeasured,
            rows=rows,
            fitted_rows=len(kept),
            held_rows=len(held),
            reason="the answers have no direction",
        )
    answer_rows = scaled @ basis
    mean_answer = answer_rows.mean(dim=0, keepdim=True)
    grid = tuple(DEFAULT_RIDGE_LAMBDA_GRID) if lambdas is None else tuple(lambdas)
    solved = cond_bridge_ridge_solve(design, answer_rows - mean_answer, grid)
    coef = solved["coef"]
    scale_row = scale.reshape(1, -1)
    gram = design @ design.transpose(0, 1)

    def restated(rows_like: torch.Tensor) -> torch.Tensor:
        """A row read against the fitted scenes, in the teacher's own units.

        The bridge answers a tap the same way (``fork_swiglu_bridge.kernel``
        then ``delta_parts``): a row becomes its inner products with the
        *fitted* design, and the closed form reads those products.  A held
        scene is therefore not a dual row -- it is a stranger, and it has to be
        read through the fitted rows exactly as a live tap is.
        """
        return (rows_like @ coef + mean_answer) @ basis.transpose(0, 1) * scale_row

    stranger = (feats[held] - mean) * inv_scale
    unseen = restated(stranger @ design.transpose(0, 1))
    seen = restated(gram)
    held_answers = tgts[held]
    delta_cos_cond, delta_cos_pooled = cond_bridge_half_cosines(
        unseen, held_answers, int(cond_width)
    )
    seen_cos_cond, seen_cos_pooled = cond_bridge_half_cosines(
        seen, train_answers, int(cond_width)
    )
    edge = max(0, min(int(cond_width), int(tgts.shape[1])))
    rel_mse: float | None = None
    if edge > 0:
        rel_mse = float(
            _scale_free_mse(
                unseen[:, :edge],
                held_answers[:, :edge],
                floor_ref=held_answers[:, :edge],
            )
            .detach()
            .item()
        )
    #: What this solve's own leave-one-out costs against "answer with nothing".
    #  The bare number travels with the scale of the answers it was fitted on, so
    #  213.89 on one replay and 7475.53 on another say nothing on their own; the
    #  ratio says whether a stranger is answered worse than by silence.
    loo_ratio = cond_bridge_loo_ratio(
        solved.get("loo_error"),
        cond_bridge_loo_reference(answer_rows - mean_answer),
    )
    #: The same held scenes asked of the weights that will actually be saved.
    model_cos_cond: float | None = None
    model_cos_pooled: float | None = None
    model_rel_mse: float | None = None
    model_measured = False
    if predict_held is not None:
        try:
            live = predict_held(held)
        except (ColdCloneError, RuntimeError, TypeError, ValueError):
            live = None
        if (
            isinstance(live, torch.Tensor)
            and int(live.dim()) == 2
            and int(live.shape[0]) == int(held_answers.shape[0])
            and int(live.shape[1]) >= 1
            and bool(torch.isfinite(live).all())
        ):
            live = live.to(torch.float32)[:, : int(held_answers.shape[1])]
            if int(live.shape[1]) == int(held_answers.shape[1]):
                model_cos_cond, model_cos_pooled = cond_bridge_half_cosines(
                    live, held_answers, int(cond_width)
                )
                if edge > 0:
                    model_rel_mse = float(
                        _scale_free_mse(
                            live[:, :edge],
                            held_answers[:, :edge],
                            floor_ref=held_answers[:, :edge],
                        )
                        .detach()
                        .item()
                    )
                model_measured = True
    return {
        #: the number the gate reads: this solve, refit without these scenes,
        #  answering scenes it has never been asked about
        "delta_cos_cond": _finite_or_none(delta_cos_cond),
        "delta_cos_pooled": _finite_or_none(delta_cos_pooled),
        "delta_rel_mse_cond": _finite_or_none(rel_mse),
        #: the same held scenes answered by the live bridge, residual and all --
        #  the weights ``put_weights`` is about to write into ``fork_F*.safetensors``
        "model_delta_cos_cond": _finite_or_none(model_cos_cond),
        "model_delta_cos_pooled": _finite_or_none(model_cos_pooled),
        "model_delta_rel_mse_cond": _finite_or_none(model_rel_mse),
        "model_measured": bool(model_measured),
        #: the same solve read back on the rows it *was* fitted on, for the note
        "seen_cos_cond": _finite_or_none(seen_cos_cond),
        "seen_cos_pooled": _finite_or_none(seen_cos_pooled),
        "rows": int(rows),
        "fitted_rows": int(len(kept)),
        "held_rows": int(len(held)),
        "lambda": _finite_or_none(solved.get("lambda")),
        #: the dual solve's own leave-one-out score, in units of a normalised
        #  answer: a second, independent reading of the same overfit
        "loo_relative_error": _finite_or_none(solved.get("loo_error")),
        #: ... and the same score against "reply with nothing at all", which is
        #  the only reading that carries across replays of different amplitude
        "loo_relative_ratio": _finite_or_none(loo_ratio),
        "reason": "" if not bool(solved.get("degenerate")) else "degenerate solve",
    }


def delta_gate_verdict(
    delta_cos: Any,
    distinct_prompts: Any,
    *,
    delta_gate_cos: Any = DEFAULT_DELTA_GATE_COS,
    teacher_sample_min: Any = DEFAULT_TEACHER_SAMPLE_MIN,
) -> dict[str, Any]:
    """May this scene be drawn with no remembered teacher at all?

    A raw ``cos_cond`` of 0.78 is not the evidence it looks like.  Real teacher
    rows carry a large component that *every* prompt shares -- the BOS row, the
    padding rows, a high-norm half of the feature axis -- so a bridge that
    reproduces only that constant measures a healthy cosine while the part of
    the tensor that carries the picture learns nothing.  Measured on the box:
    ``cos_cond`` 0.777, ``cos_pooled`` 0.99, ``teacher_blend`` 0.0, and two
    different prompts drew the same fixed sepia line art.

    So the gate reads ``delta_cos_cond`` -- the cosine of ``T - T_empty``, the
    part of the answer that only the prompt explains -- and how many *different*
    prompts the teacher was actually asked about.  Both bars are configurable,
    and either one that was never measured counts as no objection rather than as
    a failure: a vessel with no empty baseline keeps the decision it made before.
    """
    try:
        bar = float(delta_gate_cos)
    except (TypeError, ValueError):
        bar = float(DEFAULT_DELTA_GATE_COS)
    if not math.isfinite(bar):
        bar = float(DEFAULT_DELTA_GATE_COS)
    try:
        need = max(1, int(teacher_sample_min))
    except (TypeError, ValueError):
        need = max(1, int(DEFAULT_TEACHER_SAMPLE_MIN))
    measured = delta_cos is not None and math.isfinite(float(delta_cos))
    counted = distinct_prompts is not None
    reasons: list[str] = []
    if measured and bar > 0.0 and float(delta_cos) < bar:
        reasons.append(
            f"delta {round(float(delta_cos), 4)} under {round(bar, 4)}"
        )
    if counted and int(distinct_prompts) < need:
        reasons.append(f"{int(distinct_prompts)} prompts, need {need}")
    # How much of a CLIP-free draw the evidence supports.  Nothing objected, so
    # the answer is the one this function always gave.  The learned half of the
    # tensor is missing, so no amount of raw cosine buys the teacher out.  The
    # delta itself looks fine but was only ever measured on a couple of prompts,
    # so the teacher is held back in proportion to the missing evidence.
    if not reasons:
        trust = 1.0
    elif measured and bar > 0.0 and float(delta_cos) < bar:
        trust = 0.0
    else:
        trust = (
            0.0
            if not counted
            else max(0.0, min(1.0, int(distinct_prompts) / float(need)))
        )
    return {
        "delta_cos_cond": None if not measured else round(float(delta_cos), 6),
        "delta_gate_cos": round(bar, 6),
        "distinct_prompts": None if not counted else int(distinct_prompts),
        "teacher_sample_min": need,
        "trust": round(trust, 6),
        "passed": not reasons,
        "reason": "; ".join(reasons),
    }


def graduation_quality_verdict(
    report: "Mapping[str, Any] | None",
    *,
    cond_gate: Any = DEFAULT_DELTA_GATE_COS,
    pooled_gate: Any = DEFAULT_GRADUATION_POOLED_GATE,
    rel_mse_gate: Any = DEFAULT_GRADUATION_REL_MSE_GATE,
    loo_gate: Any = DEFAULT_CLOSED_FORM_LOO_CEILING,
) -> dict[str, Any]:
    """Is every number this graduation carries strong enough to draw with?

    One cosine is not a graduation.  The 07:20 box promoted a fork whose held-out
    ``delta_cos_cond`` was 0.79707 -- a pass by any reading -- and three chapters
    of fog came out of it, because the four other numbers on the same row were
    never asked: the pooled half (0.80283), the relative error (0.29240), the
    leave-one-out ratio (in the thousands), and the score of the weights that
    were actually shipped (``delta_cos_cond`` 0.085305 against a real teacher).

    So every bar is asked of every number that was measured, and where two
    readings of the same quantity exist -- the refit closed form and the live
    bridge -- the *stricter* one is the one the verdict stands on.  A number this
    state has never measured counts as no objection rather than as a failure, the
    same way :func:`delta_gate_verdict` has always behaved: a vessel with no
    cached empty answer is not being refused by arithmetic, it is being judged on
    what it can actually see.
    """

    def bar(value: Any, fallback: float) -> float:
        try:
            number = float(value)
        except (TypeError, ValueError):
            number = float(fallback)
        return number if math.isfinite(number) else float(fallback)

    def read(key: str) -> "float | None":
        try:
            number = float(row.get(key))
        except (TypeError, ValueError):
            return None
        return number if math.isfinite(number) else None

    row = dict(report or {})
    checks: list[dict[str, Any]] = []
    reasons: list[str] = []

    def judged(
        label: str,
        keys: "Sequence[str]",
        ceiling_or_floor: float,
        at_least: bool,
    ) -> None:
        """One bar, asked of the strictest measured reading of it."""
        values = [value for value in (read(key) for key in keys) if value is not None]
        if not values:
            #: nothing measured: no objection, but the row says so explicitly
            checks.append(
                {"check": label, "measured": False, "bar": round(ceiling_or_floor, 6)}
            )
            return
        value = min(values) if at_least else max(values)
        if at_least:
            ok = ceiling_or_floor <= 0.0 or value >= ceiling_or_floor
        else:
            ok = ceiling_or_floor < 0.0 or value <= ceiling_or_floor
        checks.append(
            {
                "check": label,
                "measured": True,
                "value": round(value, 6),
                "bar": round(ceiling_or_floor, 6),
                "passed": bool(ok),
            }
        )
        if not ok:
            reasons.append(
                f"{label} {round(value, 4)} "
                + (
                    f"under {round(ceiling_or_floor, 4)}"
                    if at_least
                    else f"over {round(ceiling_or_floor, 4)}"
                )
            )

    judged(
        "delta_cos_cond",
        ("model_delta_cos_cond", "delta_cos_cond"),
        bar(cond_gate, DEFAULT_DELTA_GATE_COS),
        True,
    )
    judged(
        "delta_cos_pooled",
        ("model_delta_cos_pooled", "delta_cos_pooled"),
        bar(pooled_gate, DEFAULT_GRADUATION_POOLED_GATE),
        True,
    )
    judged(
        "delta_rel_mse_cond",
        ("model_delta_rel_mse_cond", "delta_rel_mse_cond"),
        bar(rel_mse_gate, DEFAULT_GRADUATION_REL_MSE_GATE),
        False,
    )
    judged(
        "loo_relative_ratio",
        ("loo_relative_ratio",),
        bar(loo_gate, DEFAULT_CLOSED_FORM_LOO_CEILING),
        False,
    )
    return {
        "passed": not reasons,
        "reason": "; ".join(reasons),
        "checks": checks,
    }


def chunk_divergence_verdict(
    *,
    loss_before: Any = None,
    loss_now: Any = None,
    grad_norm_max: Any = None,
    max_grad_norm: Any = None,
    diagnosis_status: Any = "",
    diagnosis_action: Any = "",
    loss_ratio: Any = DEFAULT_BG_DIVERGENCE_LOSS_RATIO,
    loss_floor: float = 1.0,
    grad_ratio: Any = DEFAULT_BG_DIVERGENCE_GRAD_RATIO,
) -> dict[str, Any]:
    """Did this chunk of the walk blow up, rather than merely cost more?

    The per-step guard refuses a forward value above ``max(1e4, first * 10)``, so
    the 07:20 lesson crept ``0.797917 -> 48.195941`` across eight steps, was
    accepted eight times, and graduated on the in-sample cosine it left behind --
    the referee itself had already written ``{"status": "diverged", "action":
    "rollback", "reason": "loss rising"}`` for that very chunk and nothing read
    it.  Three readings count: the lesson's own diagnosis, a chunk loss that ran
    away from the loss it started on, and a gradient that stepped far past the
    ceiling the walk was handed.  The ratio comes with an absolute term so a walk
    climbing out of a near-zero loss is not called diverged for leaving the noise
    floor.
    """
    reasons: list[str] = []
    status = str(diagnosis_status or "").strip().lower()
    action = str(diagnosis_action or "").strip().lower()
    if status == "diverged" or action == "rollback":
        reasons.append(
            "the lesson diagnosed this chunk as "
            f"{status or 'unknown'}"
            + (f"/{action}" if action and action != status else "")
        )
    try:
        before = float(loss_before)
        now = float(loss_now)
    except (TypeError, ValueError):
        before = now = float("nan")
    try:
        ratio = float(loss_ratio)
    except (TypeError, ValueError):
        ratio = float(DEFAULT_BG_DIVERGENCE_LOSS_RATIO)
    if (
        math.isfinite(before)
        and math.isfinite(now)
        and before > 0.0
        and ratio > 0.0
        and now >= before * ratio
        and (now - before) >= float(loss_floor)
    ):
        reasons.append(
            f"loss ran {round(before, 6)} -> {round(now, 6)} "
            f"({round(now / before, 2)}x) across one chunk"
        )
    try:
        loudest = float(grad_norm_max)
        ceiling = float(max_grad_norm)
        step_ratio = float(grad_ratio)
    except (TypeError, ValueError):
        loudest = ceiling = step_ratio = float("nan")
    if (
        math.isfinite(loudest)
        and math.isfinite(ceiling)
        and math.isfinite(step_ratio)
        and ceiling > 0.0
        and step_ratio > 0.0
        and loudest > ceiling * step_ratio
    ):
        reasons.append(
            f"gradient norm {round(loudest, 4)} is {round(loudest / ceiling, 2)}x "
            f"the {round(ceiling, 4)} it was handed"
        )
    return {"diverged": bool(reasons), "reason": "; ".join(reasons)}

def _last_accepted_loss(rows: "Sequence[Mapping[str, Any]]") -> "float | None":
    """The CLIP term the last accepted step of a chunk actually landed on.

    Refused steps are skipped: the guard rolled each of them straight back, so
    their loss never described the weights that survived.  ``loss_clip`` and not
    the weighted sum is what a cross-chunk progress number may be measured on --
    the think term only exists once an ``h_post`` is in hand (see
    :meth:`JitSynthesisSession._loss_span`).
    """
    loss: "float | None" = None
    for row in rows or ():
        if str(row.get("refused") or "") != "":
            continue
        measured = _finite_or_none(row.get("loss_clip"))
        if measured is not None:
            loss = measured
    return loss


def probe_supersedes(
    candidate: "Mapping[str, Any]",
    banked: "Mapping[str, Any]",
) -> bool:
    """May a freshly measured probe retire the weight snapshot banked so far?

    The raw floor -- the worse of the two cosines -- is the number a step may
    never fall through, but it is also the one a constant every prompt shares can
    pay for, and it dips on the way up: a walk on the real box kept banking a
    snapshot four chunks behind its own learner because the newest chunk scored a
    hair under the held ``cos_cond`` while its ``delta_cos_cond`` ran up behind
    it.  So a dead heat on the floor only retires the older snapshot when what a
    prompt adds to nothing also ran up, and a difference neither probe can read
    is not an argument.
    """
    quality = (candidate or {}).get("quality")
    if quality is None:
        return False
    held = (banked or {}).get("quality")
    if held is None:
        return True
    gap = float(quality) - float(held)
    if gap < -DEFAULT_BG_STALL_EPS:
        return False
    if gap <= DEFAULT_BG_STALL_EPS:
        was = _finite_or_none((banked or {}).get("delta_cos_cond"))
        now = _finite_or_none((candidate or {}).get("delta_cos_cond"))
        if was is None or now is None:
            return False
        return float(now) > float(was) + DEFAULT_BG_STALL_EPS
    return True


def teacher_blend_for(
    eval_cos: float | None,
    mode: str,
    *,
    blend_low: float = BLEND_LOW_COS,
    blend_high: float = BLEND_HIGH_COS,
    delta_cos: float | None = None,
) -> float:
    """How much remembered CLIP conditioning stage B should still mix in.

    ``direct_clip_free`` and a cosine at or above ``blend_high`` give an exact
    ``0.0`` (pure RW conditioning); below ``blend_low`` the render is still
    mostly the teacher's.  Linear in between, so a run that improved by a few
    steps improves the picture smoothly rather than in one cliff.

    ``delta_cos`` -- the empty-condition difference -- rides the same ramp as
    ``eval_cos`` and wins whenever it is lower, because the weaker half is the
    one a CLIP-free draw actually leans on.  It is folded in rather than
    replacing the raw cosine so an existing caller that never heard of a
    baseline asks the same question and gets the same answer.
    """
    if mode == MODE_DIRECT:
        return 0.0
    high, low = float(blend_high), float(blend_low)
    measured = [
        float(value)
        for value in (eval_cos, delta_cos)
        if value is not None and math.isfinite(float(value))
    ]
    if not measured:
        return 1.0
    governing = min(measured)
    if governing >= high:
        return 0.0
    span = max(high - low, 1e-6)
    return max(0.0, min(1.0, (high - governing) / span))


def resolve_device(value: Any = DEVICE_AUTO) -> str:
    """Turn a device request into one the runtime accepts.

    ``""`` and ``auto`` mean "the card if the driver answers, otherwise the
    CPU".  The default used to be a literal ``"cpu"``, which silently put a
    10 GiB FP32 UNet plus its activations into host RAM for a 1024x1024 x 30
    draw -- a 22 GiB RSS spike, a swap storm and a 900 s worker timeout.  A
    device the caller *named* is never downshifted implicitly: if ``cuda:1``
    is missing that is a configuration mistake, and hiding it behind a CPU
    fallback is what turned the mistake into an OOM in the first place.
    """
    text = str(value if value is not None else "").strip().lower()
    if text in ("", DEVICE_AUTO):
        return "cuda" if bool(torch.cuda.is_available()) else "cpu"
    if text == "cpu":
        return "cpu"
    if text == "cuda":
        return "cuda"
    if text.startswith("cuda:") and text[5:].isdigit():
        return text
    raise JitSynthesisError(
        f"unknown device {value!r}; expected {DEVICE_AUTO}, cpu, cuda or cuda:<index>"
    )


def normalize_blend_curve(curve: Any = None) -> tuple[float, ...]:
    """Validate a CLIP-decay curve: finite ratios in ``[0, 1]``, at least one."""
    rows = DEFAULT_BLEND_CURVE if curve is None else curve
    if isinstance(rows, (str, bytes)) or not isinstance(rows, Sequence):
        raise JitSynthesisError(f"blend_curve must be a list of numbers, got {curve!r}")
    out: list[float] = []
    for index, raw in enumerate(rows):
        if isinstance(raw, bool):
            raise JitSynthesisError(
                f"blend_curve[{index}] must be a number between 0 and 1, got a bool"
            )
        try:
            value = float(raw)
        except (TypeError, ValueError) as exc:
            raise JitSynthesisError(
                f"blend_curve[{index}] must be a number between 0 and 1, got {raw!r}"
            ) from exc
        if not math.isfinite(value) or not (0.0 <= value <= 1.0):
            raise JitSynthesisError(
                f"blend_curve[{index}] must be a finite ratio in [0, 1], got {raw!r}"
            )
        out.append(value)
    if not out:
        raise JitSynthesisError("blend_curve needs at least one ratio")
    return tuple(out)


def turn_blend_target(
    completed_turns: int, curve: Sequence[float] = DEFAULT_BLEND_CURVE
) -> float:
    """The curve's ask for a turn: the first draw walks row 0, draw 7 row -1.

    Counting *completed* turns (0 for the very first draw) keeps the curve
    honest across restarts -- the counter lives in the replay buffer on SSD,
    so "the sixth drawing" means the sixth the vessel actually finished, not
    the sixth time a worker happened to start.
    """
    rows = normalize_blend_curve(curve)
    index = max(0, int(completed_turns))
    if index >= len(rows):
        index = len(rows) - 1
    return float(rows[index])


def blend_for_turn(
    completed_turns: int,
    *,
    curve: Sequence[float] = DEFAULT_BLEND_CURVE,
    eval_cos: float | None = None,
    eval_cos_pooled: float | None = None,
    mode: str = "",
    blend_low: float = BLEND_LOW_COS,
    blend_high: float = BLEND_HIGH_COS,
    delta_cos_cond: float | None = None,
    distinct_prompts: int | None = None,
    delta_gate_cos: Any = DEFAULT_DELTA_GATE_COS,
    teacher_sample_min: Any = DEFAULT_TEACHER_SAMPLE_MIN,
) -> tuple[float, dict[str, Any]]:
    """Curve target and quality floor together -- the floor always wins.

    The curve is a *plan*, not a promise: it says "by draw six you should be
    able to render with no CLIP at all".  Dropping the remembered-teacher
    share below what the measured conditioning can support is exactly how a
    self-evolving pipeline ends up drawing **worse** than plain CLIP, which
    this pipeline may not do even once.  So the two cosines stage B actually
    consumes (the cross-attention embeds and the pooled ADM input) set a
    floor via :func:`teacher_blend_for`, and what ships is
    ``max(curve_target, floor)``: a turn that clears the bar follows the
    curve, a turn that does not is held at a CLIP share it can match.

    ``direct_clip_free`` used to be trusted on its own -- the mode said the
    last distill cleared the bar, so the floor was skipped entirely.  It is no
    longer enough to be asked: the scene must still clear :func:`delta_gate_verdict`,
    which only a bridge that learned the *prompt-dependent* part of the teacher
    can do.  A mode that fails the gate falls through to the ordinary floor,
    where a ``delta_cos_cond`` near zero pushes the remembered-teacher share
    back to 1.0 instead of shipping an averaged vector as a style.
    """
    gate = delta_gate_verdict(
        delta_cos_cond,
        distinct_prompts,
        delta_gate_cos=delta_gate_cos,
        teacher_sample_min=teacher_sample_min,
    )
    if str(mode or "") == MODE_DIRECT and bool(gate["passed"]):
        # The scene is already known and the last distill cleared the bar, which
        # is the one state the pipeline is *allowed* to render CLIP-free at any
        # point on the curve.  Short-circuiting here -- instead of letting a
        # stale ``eval_cos`` of an earlier turn lift the floor back up -- is what
        # keeps ``direct_clip_free`` at an exact ``0.0`` and stops the renderer
        # asking the teacher for bytes this turn promised never to read.
        return 0.0, {
            "completed_turns": int(max(0, int(completed_turns))),
            "curve_target": 0.0,
            "quality_floor": 0.0,
            "governing_cos": None,
            "eval_cos": None,
            "eval_cos_pooled": None,
            "delta_cos_cond": gate["delta_cos_cond"],
            "mode": MODE_DIRECT,
            "blend": 0.0,
            "raised_by_quality_gate": False,
            "skipped_by_direct_mode": True,
            "delta_gate": gate,
        }
    target = turn_blend_target(completed_turns, curve)
    measured = [
        float(value)
        for value in (eval_cos, eval_cos_pooled, delta_cos_cond)
        if value is not None and math.isfinite(float(value))
    ]
    governing = min(measured) if measured else None
    # A refused ``direct_clip_free`` must not keep its own privilege: the mode
    # word is dropped here so the floor is computed like everyone else's, and
    # the delta -- when it exists -- is already inside ``governing``.
    blend_mode = "" if str(mode or "") == MODE_DIRECT else str(mode or "")
    floor = teacher_blend_for(governing, blend_mode, blend_low=blend_low, blend_high=blend_high)
    if not bool(gate["passed"]):
        # The measured cosines may both sit above the high bar and still describe
        # a bridge that repeats one constant, or a bridge proven on two prompts
        # out of the quota.  Either way the CLIP-free claim is only partly paid
        # for, so the unpaid share of the teacher stays on the card.
        trust = max(0.0, min(1.0, float(gate.get("trust", 0.0) or 0.0)))
        floor = max(float(floor), 1.0 - trust)
    blend = max(float(target), float(floor))
    return float(blend), {
        "completed_turns": int(completed_turns),
        "curve_target": round(float(target), 6),
        "quality_floor": round(float(floor), 6),
        "governing_cos": None if governing is None else round(float(governing), 6),
        "eval_cos": None if eval_cos is None else round(float(eval_cos), 6),
        "eval_cos_pooled": (
            None if eval_cos_pooled is None else round(float(eval_cos_pooled), 6)
        ),
        "delta_cos_cond": gate["delta_cos_cond"],
        "mode": str(mode or ""),
        "blend": round(float(blend), 6),
        "raised_by_quality_gate": float(blend) > float(target) + 1e-9,
        "delta_gate": gate,
    }


def norm_preserving_blend(
    pred: torch.Tensor, teacher: torch.Tensor, blend: float
) -> torch.Tensor:
    """Mix two conditioning tensors by *direction*, keeping the magnitude intact.

    A plain ``(1 - b) * pred + b * teacher`` shrinks the norm whenever the two
    vectors are not parallel, and SDXL conditioning is amplitude-sensitive: a
    shrunken ``prompt_embeds`` is the thin, washed-out picture that reads as
    "the self-evolved model is worse than CLIP" while every cosine in the
    report looks fine.  Slerp interpolates the direction at constant angular
    speed, then hands the result the interpolated magnitude, so the blend
    changes *which* scene is described and never how strongly.
    """
    ratio = float(blend)
    if not math.isfinite(ratio):
        ratio = 0.0
    if ratio <= 0.0:
        return pred
    if teacher.device != pred.device:
        teacher = teacher.to(device=pred.device)
    if ratio >= 1.0:
        return teacher.to(pred.dtype)
    if tuple(pred.shape) != tuple(teacher.shape):
        raise JitSynthesisError(
            "norm-preserving blend needs matching shapes, got "
            f"{list(pred.shape)} and {list(teacher.shape)}"
        )
    last = int(pred.shape[-1])
    flat_p = pred.reshape(-1, last).to(torch.float32)
    flat_t = teacher.reshape(-1, last).to(torch.float32)
    norm_p = flat_p.norm(dim=-1, keepdim=True)
    norm_t = flat_t.norm(dim=-1, keepdim=True)
    unit_p = flat_p / norm_p.clamp_min(1e-12)
    unit_t = flat_t / norm_t.clamp_min(1e-12)
    cos = (unit_p * unit_t).sum(dim=-1, keepdim=True).clamp(-1.0, 1.0)
    omega = torch.acos(cos)
    sin_omega = omega.sin()
    # Parallel, anti-parallel and zero rows are the slerp limits; a lerp of the
    # two directions is the mathematically correct answer there.
    near = sin_omega < 1e-6
    w_p = torch.where(near, 1.0 - ratio, torch.sin((1.0 - ratio) * omega) / sin_omega)
    w_t = torch.where(near, ratio, torch.sin(ratio * omega) / sin_omega)
    direction = w_p * unit_p + w_t * unit_t
    target_norm = (1.0 - ratio) * norm_p + ratio * norm_t
    mixed = direction / direction.norm(dim=-1, keepdim=True).clamp_min(1e-12) * target_norm
    return mixed.reshape(pred.shape).to(pred.dtype)


def _finite_or_none(value: Any) -> float | None:
    """A plain finite float, or ``None`` -- never a NaN that could *win* a gate."""
    if value is None:
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def non_finite_parameters(module: torch.nn.Module) -> dict[str, int]:
    """``{parameter: count}`` over live non-finite gradients.

    The same question ``Fp32MasterWeights.non_finite_grads`` asks, applied to a
    plain module: run it right after ``backward()`` and before any write.
    """
    bad: dict[str, int] = {}
    for name, param in module.named_parameters():
        grad = param.grad
        if grad is None:
            continue
        count = int((~torch.isfinite(grad.detach())).sum().item())
        if count:
            bad[name] = count
    return bad


def clip_grads_(params: Sequence[torch.Tensor], max_norm: float = 1.0) -> dict[str, Any]:
    """Global-norm clip in place, matching ``sdxl_runtime.py:2285``.

    A non-finite gradient is reported and left alone -- scaling NaN is
    pointless and the caller is expected to refuse the write instead.
    """
    row: dict[str, Any] = {"total_norm": 0.0, "coef": 1.0, "clipped": False, "n_non_finite": 0}
    limit = float(max_norm)
    grads = [param.grad for param in params if param.grad is not None]
    total_sq = 0.0
    non_finite = 0
    for grad in grads:
        detached = grad.detach().float()
        non_finite += int((~torch.isfinite(detached)).sum().item())
        total_sq += float(torch.linalg.vector_norm(detached).item()) ** 2
    total = float(total_sq**0.5)
    row["total_norm"] = total
    row["n_non_finite"] = non_finite
    if non_finite or not math.isfinite(total) or limit <= 0.0 or total <= limit:
        return row
    coef = limit / (total + 1e-6)
    for grad in grads:
        grad.detach().mul_(coef)
    row["coef"] = float(coef)
    row["clipped"] = True
    return row


# --------------------------------------------------------------------------- #
# write guard (Commit 6 inheritance)
# --------------------------------------------------------------------------- #
class JitGuard:
    """Adam writes that can never commit a broken plane -- weights *or* moments.

    One ``step()`` wraps a single ``backward()`` -> ``optimizer.step()``:

    1. snapshot the module state **and** ``optimizer.state_dict()`` (a moment
       poisoned by one NaN keeps poisoning every later write, so an accepted
       boundary must be restorable in full);
    2. refuse immediately if any live gradient holds a non-finite value;
    3. clip the global gradient norm to ``max_grad_norm``;
    4. step, then refuse if the loss or any weight went non-finite.

    A refusal restores the snapshot; nothing short of that counts as progress.

    A step can be perfectly finite and still make the *picture* worse, so the
    guard also carries an optional quality channel: :meth:`prime_quality`
    remembers the best conditioning cosine ever reached (weights and moments
    included) and :meth:`check_quality` rewinds to it whenever a numerically
    clean step failed to move the two cosines stage B actually consumes.  That
    is the difference between "self-evolve and never draw worse than CLIP" and
    "self-evolve, and quietly drift".
    """

    def __init__(
        self,
        module: torch.nn.Module,
        optimizer: torch.optim.Optimizer,
        *,
        max_grad_norm: float = DEFAULT_MAX_GRAD_NORM,
        quality_eps: float = DEFAULT_QUALITY_EPS,
    ) -> None:
        self.module = module
        self.optimizer = optimizer
        self.max_grad_norm = float(max_grad_norm)
        self.quality_eps = float(quality_eps)
        self.attempts = 0
        self.accepted = 0
        self.refused_non_finite_grads = 0
        self.rolled_back = 0
        self.clipped = 0
        self.peak_non_finite_grad_params = 0
        self.last_grad_norm = 0.0
        #: best quality ever reached, and the state that produced it
        self.best_score: float | None = None
        self.best_state: dict[str, Any] | None = None
        self.refused_quality_regression = 0
        self.consecutive_quality_refusals = 0

    # ------------------------------------------------------------------ quality
    def prime_quality(self, score: Any) -> dict[str, Any]:
        """Set the bar a finish step has to beat, snapshot included.

        Called once before the loop with the conditioning measured at the state
        stage A-1 left behind.  Priming *saves the state* is the whole point:
        without it a regressing step would rewind to the start of the turn and
        throw away the pre-think distill that was already good.
        """
        value = _finite_or_none(score)
        self.best_state = self.snapshot()
        self.best_score = value
        self.consecutive_quality_refusals = 0
        return {"primed": value is not None, "baseline": value}

    def check_quality(self, score: Any) -> dict[str, Any]:
        """Keep an accepted step only if the picture it produces got better.

        A step that does not clear ``best + quality_eps`` is undone: the
        snapshot from :meth:`prime_quality` (or from the last improvement) goes
        back into the module *and* the optimizer, exactly as a non-finite step
        would be.  Without that rewind the Adam moments of the wasted step keep
        steering every later step off the same cliff.
        """
        value = _finite_or_none(score)
        row: dict[str, Any] = {
            "score": value,
            "best": self.best_score,
            "accepted": True,
            "reason": "",
        }
        if self.best_score is None or self.best_state is None:
            # Nothing to compare against: the gate abstains rather than
            # silently blocking every step of the turn.
            row["reason"] = "ungated"
            return row
        if value is None or value <= self.best_score + self.quality_eps:
            self.refused_quality_regression += 1
            self.rolled_back += 1
            self.accepted -= 1
            self.consecutive_quality_refusals += 1
            self.optimizer.zero_grad(set_to_none=True)
            self.restore(self.best_state)
            row.update(accepted=False, reason="quality_regression")
            return row
        self.best_score = value
        self.best_state = self.snapshot()
        self.consecutive_quality_refusals = 0
        return row

    def snapshot(self) -> dict[str, Any]:
        model = {name: value.detach().clone() for name, value in self.module.state_dict().items()}
        optim = copy.deepcopy(self.optimizer.state_dict())
        return {"model": model, "optimizer": optim}

    def restore(self, state: Mapping[str, Any]) -> None:
        self.module.load_state_dict(state["model"])
        self.optimizer.load_state_dict(copy.deepcopy(state["optimizer"]))

    def non_finite_weights(self) -> list[str]:
        bad: list[str] = []
        for name, value in self.module.state_dict().items():
            if value.is_floating_point() and not bool(torch.isfinite(value).all()):
                bad.append(name)
        return bad

    def step(
        self,
        loss: torch.Tensor,
        *,
        params: Sequence[torch.Tensor] | None = None,
        refuse_above: float | None = None,
    ) -> dict[str, Any]:
        """Backward, guard, step.  Returns a row for the run log."""
        self.attempts += 1
        wanted = list(params) if params is not None else [
            p for p in self.module.parameters() if p.requires_grad
        ]
        state = self.snapshot()
        value = float(loss.detach().reshape(-1)[0].item())
        row: dict[str, Any] = {
            "attempt": self.attempts,
            "loss": value,
            "refused": "",
            "clipped": False,
            "grad_norm": 0.0,
            "n_non_finite_grad_params": 0,
        }
        if not math.isfinite(value):
            self.rolled_back += 1
            self.restore(state)
            row["refused"] = "non_finite_loss"
            return row
        if refuse_above is not None and value > float(refuse_above):
            # Finite is not the same as sane.  A page that prices the scene four
            # orders of magnitude above the ceiling has already left the room the
            # scene is in, and a backward through it costs the card a chunk to
            # learn that -- so the step is refused before the graph is walked, and
            # the weights go straight back to the last step that made sense.
            self.rolled_back += 1
            self.restore(state)
            row["refused"] = "loss_explosion"
            row["refuse_above"] = float(refuse_above)
            return row
        loss.backward()
        bad = non_finite_parameters(self.module)
        row["n_non_finite_grad_params"] = len(bad)
        if bad:
            self.refused_non_finite_grads += 1
            self.peak_non_finite_grad_params = max(self.peak_non_finite_grad_params, len(bad))
            self.optimizer.zero_grad(set_to_none=True)
            self.restore(state)
            row["refused"] = "non_finite_grads"
            row["non_finite_grad_params"] = sorted(bad)[:8]
            return row
        clip = clip_grads_(wanted, self.max_grad_norm)
        row["grad_norm"] = float(clip["total_norm"])
        row["clipped"] = bool(clip["clipped"])
        self.last_grad_norm = float(clip["total_norm"])
        if clip["clipped"]:
            self.clipped += 1
        self.optimizer.step()
        broken = self.non_finite_weights()
        if broken:
            self.rolled_back += 1
            self.restore(state)
            row["refused"] = "non_finite_weights"
            row["non_finite_weight_params"] = broken[:8]
            return row
        self.optimizer.zero_grad(set_to_none=True)
        self.accepted += 1
        return row

    def report(self) -> dict[str, Any]:
        return {
            "attempts": self.attempts,
            "accepted": self.accepted,
            "refused_non_finite_grads": self.refused_non_finite_grads,
            "refused_quality_regression": self.refused_quality_regression,
            "rolled_back": self.rolled_back,
            "clipped": self.clipped,
            "peak_non_finite_grad_params": self.peak_non_finite_grad_params,
            "max_grad_norm": self.max_grad_norm,
            "last_grad_norm": self.last_grad_norm,
            "quality_eps": self.quality_eps,
            "best_quality": self.best_score,
            "consecutive_quality_refusals": int(self.consecutive_quality_refusals),
        }

    def retire(self) -> dict[str, Any]:
        """Give back every byte this guard is still holding on the card.

        :meth:`snapshot` clones the whole module and deep-copies the optimizer,
        so a stage that is over keeps standing on the card with a *second* copy
        of the bank plus two Adam moments on top.  Nothing rewinds to that copy
        once the stage closed, and ``l2_promote`` asks for those blocks back a
        heartbeat after the PNG lands.  The ledger stays -- attempts, accepted
        steps, the best quality ever reached -- because :meth:`report` still has
        to describe the turn that just happened.
        """
        self.optimizer.zero_grad(set_to_none=True)
        self.optimizer.state.clear()
        self.best_state = None
        return self.report()


# --------------------------------------------------------------------------- #
# teacher backends
# --------------------------------------------------------------------------- #
def _text_seed(text: str, *, salt: str = "") -> int:
    digest = hashlib.sha256(f"{salt}|{text}".encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big")


class SyntheticCondTeacher:
    """CLIP as a fixed linear readout of the scene code the anchor tapped.

    The teacher must be a *function of the same information* the RW slots get,
    otherwise "does the distillation loss fall" measures the fixture rather
    than the bridge.  So: pool the tap to a unit key, project it into a small
    latent code, and map that code into ``prompt_embeds`` / ``pooled`` with
    fixed random matrices -- one fixed per seed, exactly like frozen CLIP
    weights.  Zero checkpoint bytes are read, which is why ``tensors_read``
    stays ``0`` while ``loaded`` still flips to prove a CLIP window opened.

    ``text_gain`` adds a prompt-derived term the bridge cannot predict; it is
    ``0.0`` by default so a CPU run measures learnability, not noise.

    ``device`` / ``dtype`` name the plane the readout lives on, the way the real
    ``clip_dual`` teacher is handed ``resolve_device(cfg.device)`` and ``cfg.dtype``
    (:func:`build_teacher`).  A tap arrives on whatever card the engine parked it
    on, and torch casts a dtype but never a device, so a host-resident weight
    multiplied against a card-resident tap is a hard error and not a slow path.
    The default stays the host, so every CPU fixture reads the numbers it always
    read.
    """

    def __init__(
        self,
        *,
        checkpoint: str = "",
        anchor_dim: int = DEFAULT_ANCHOR_DIM,
        n_prompt_tokens: int = 77,
        prompt_dim: int = 2048,
        pooled_dim: int = 1280,
        latent_dim: int = 16,
        seed: int = DEFAULT_SEED,
        target_scale: float = 0.25,
        text_gain: float = 0.0,
        n_clip_tensors: int = 0,
        pool_mode: str = "mean",
        device: str = "cpu",
        dtype: Any = "auto",
    ) -> None:
        if anchor_dim <= 0 or latent_dim <= 0 or prompt_dim <= 0:
            raise JitSynthesisError("teacher geometry must be positive")
        self.checkpoint = str(checkpoint)
        self.anchor_dim = int(anchor_dim)
        self.n_prompt_tokens = int(n_prompt_tokens)
        self.prompt_dim = int(prompt_dim)
        self.pooled_dim = int(pooled_dim)
        self.latent_dim = int(latent_dim)
        self.seed = int(seed)
        self.target_scale = float(target_scale)
        self.text_gain = float(text_gain)
        self.pool_mode = str(pool_mode)
        self.tensors_read = 0
        self.loaded = True
        self.encode_calls = 0
        self.backend = TEACHER_SYNTHETIC
        self.n_clip_tensors = int(n_clip_tensors)
        # resolved the way ``clip_teacher._teacher_dtype`` resolves it, through the
        # same ``resolve_core_dtype`` the core uses: ``auto`` is bf16 on a card and
        # fp32 on the host, and asking about a non-CUDA device never touches the
        # driver.  ``clip_teacher`` itself is optional here (see :2521), so the rule
        # comes from the runtime module rather than from the teacher that fell back.
        self.device = torch.device(str(device))
        self.dtype, _ = R.resolve_core_dtype(str(self.device), dtype)
        gain = 1.0 / math.sqrt(self.latent_dim)
        gen = torch.Generator()
        gen.manual_seed(self.seed)
        self.W_down = torch.randn(self.anchor_dim, self.latent_dim, generator=gen) * (
            1.0 / math.sqrt(self.anchor_dim)
        )
        self.W_pe = torch.randn(self.latent_dim, self.prompt_dim, generator=gen) * gain
        self.W_pool = torch.randn(self.latent_dim, self.pooled_dim, generator=gen) * gain
        slots = torch.arange(self.n_prompt_tokens, dtype=torch.float32)
        self.token_gain = (torch.exp(-slots / max(1.0, self.n_prompt_tokens / 3.0)) * 0.9 + 0.1) * (
            self.target_scale
        )
        self.token_bias = torch.randn(self.n_prompt_tokens, self.prompt_dim, generator=gen) * (
            gain * 0.25 * self.target_scale
        )
        # drawn on the host with its own generator, exactly as ``synthetic_tap``
        # does, so one seed is one teacher whatever card it is headed for; only the
        # finished set is handed to the plane it will be multiplied on.
        for name in ("W_down", "W_pe", "W_pool", "token_gain", "token_bias"):
            setattr(self, name, getattr(self, name).to(device=self.device, dtype=self.dtype))

    def encode(self, text: str, hidden: Any) -> tuple[torch.Tensor, torch.Tensor]:
        self.encode_calls += 1
        key = sequence_embedding(hidden, mode=self.pool_mode, dim=self.anchor_dim)
        if key.dim() == 1:
            key = key.unsqueeze(0)
        # the tap rides the card the engine parked it on and the readout rides the
        # plane this teacher was built for; both have to travel before the multiply,
        # because ``to(dtype=...)`` alone leaves the tap where it is.
        z = key.to(device=self.W_down.device, dtype=self.W_down.dtype) @ self.W_down
        z = z / z.norm(dim=-1, keepdim=True).clamp_min(1e-9)
        cond = z @ self.W_pe
        pooled = (z @ self.W_pool) * self.target_scale
        # the per-token ramp rides the token axis, so it needs a trailing 1 to
        # broadcast across prompt_dim rather than collide with it
        cond = cond.unsqueeze(1) * self.token_gain.to(cond).view(1, -1, 1)
        cond = cond + self.token_bias.to(cond).unsqueeze(0)
        if self.text_gain and text:
            noise = torch.randn(
                self.n_prompt_tokens,
                self.prompt_dim,
                generator=torch.Generator().manual_seed(_text_seed(text, salt="teacher_text")),
            )
            cond = cond + self.text_gain * noise.to(cond).unsqueeze(0)
        return cond, pooled

    def close(self) -> None:
        self.loaded = False


class ExternalClipTeacher:
    """Real CLIP (``clip_l`` / ``open_clip_g``) behind an injected encoder.

    A single-file SDXL checkpoint holds 587 CLIP tensors, and pulling them onto
    the card is phase A's whole budget; the loader side is deliberately not
    reimplemented here.  What *is* checked here is the contract the rest of the
    pipeline depends on: the header is opened (bytes untouched) to count the
    CLIP tensors, and an encoder callable must be supplied or the backend
    refuses loudly instead of silently drawing on a placeholder.
    """

    def __init__(
        self,
        *,
        backend: str,
        checkpoint: str = "",
        encode_fn: Callable[[str], tuple[torch.Tensor, torch.Tensor]] | None = None,
        n_clip_tensors: int | None = None,
    ) -> None:
        if backend not in (TEACHER_CLIP_L, TEACHER_OPEN_CLIP_G):
            raise JitSynthesisError(f"{backend!r} is not a real CLIP backend")
        if encode_fn is None:
            raise JitSynthesisError(
                f"the {backend} teacher needs an encode_fn (a loaded clip_l / open_clip_g "
                "text encoder); pass one via teacher_kwargs, otherwise phase A would draw "
                "on a placeholder and the distill cosine would be meaningless"
            )
        self.backend = str(backend)
        self.checkpoint = str(checkpoint)
        self._encode = encode_fn
        self.tensors_read = 0
        self.loaded = True
        self.encode_calls = 0
        self.n_clip_tensors = (
            int(n_clip_tensors) if n_clip_tensors is not None else count_clip_tensors(checkpoint)
        )

    def encode(self, text: str, hidden: Any) -> tuple[torch.Tensor, torch.Tensor]:
        self.encode_calls += 1
        pair = self._encode(str(text))
        if not isinstance(pair, (tuple, list)) or len(pair) != 2:
            raise JitSynthesisError(
                f"the {self.backend} encoder must return (prompt_embeds, pooled), got {pair!r}"
            )
        self.tensors_read += 1
        return pair[0], pair[1]

    def close(self) -> None:
        self.loaded = False


def count_clip_tensors(checkpoint: str | Path) -> int:
    """CLIP tensor count in a checkpoint, from the header alone (no weight bytes)."""
    source = Path(checkpoint) if str(checkpoint) else None
    if source is None or not source.exists():
        return 0
    try:
        header = R.open_header(source)
    except Exception:  # pragma: no cover - unreadable checkpoint is not fatal here
        return 0
    buckets = R.component_buckets(header)
    return len(buckets["clip_l"]) + len(buckets["clip_open_clip"])


def build_teacher(
    backend: str,
    *,
    checkpoint: str = "",
    config: "JitSynthesisConfig | None" = None,
    **kwargs: Any,
) -> Any:
    """Factory the session calls when phase A really needs a text encoder."""
    name = str(backend or TEACHER_SYNTHETIC)
    cfg = config or JitSynthesisConfig()
    # ``teacher_kwargs_resolved`` always carries a seed; the teacher that wants
    # it consumes it, the real CLIP wrappers do not and must not choke on it.
    seed = kwargs.pop("seed", None)
    n_clip = kwargs.pop("n_clip_tensors", None)
    # Only the real CLIP wrappers understand these; a synthetic teacher must not
    # be handed a tokenizer it has no use for.
    clip_only = {key: kwargs.pop(key) for key in _CLIP_TEACHER_ONLY_KWARGS if key in kwargs}
    if name == TEACHER_AUTO:
        # The header answers this for free, so "auto" is a cheap decision, not a
        # gamble: teach from the CLIP that is really inside this file, and only
        # fall back to the synthetic stand-in when it genuinely cannot.
        try:
            from . import clip_teacher as real
        except Exception as exc:  # pragma: no cover - a checkout without the deps
            ok, why = False, f"clip_teacher unavailable: {type(exc).__name__}: {exc}"
        else:
            ok, why = real.usable_checkpoint(
                checkpoint,
                tokenize_fn=clip_only.get("tokenize_fn"),
                tokenizer_dir=clip_only.get("tokenizer_dir"),
            )
        if ok:
            return build_teacher(
                TEACHER_CLIP_DUAL, checkpoint=checkpoint, config=config, **kwargs, **clip_only
            )
        teacher = build_teacher(
            TEACHER_SYNTHETIC, checkpoint=checkpoint, config=config, seed=seed,
            n_clip_tensors=n_clip, **kwargs
        )
        teacher.auto_note = (
            f"teacher auto -> synthetic: {why or 'this checkpoint carries no usable CLIP pair'}"
        )
        return teacher
    if name in (TEACHER_CLIP_DUAL, TEACHER_SDXL_CKPT):
        from . import clip_teacher as real

        kwargs.setdefault("n_prompt_tokens", cfg.n_prompt_tokens)
        kwargs.setdefault("prompt_dim", cfg.prompt_dim)
        kwargs.setdefault("pooled_dim", cfg.pooled_dim)
        return real.SdxlClipTeacher(
            checkpoint=str(checkpoint),
            backend=name,
            device=resolve_device(cfg.device),
            dtype=str(cfg.dtype),
            **kwargs,
            **clip_only,
        )
    if name == TEACHER_SYNTHETIC:
        if seed is None:
            seed = cfg.teacher_seed if cfg.teacher_seed is not None else cfg.seed
        return SyntheticCondTeacher(
            checkpoint=str(checkpoint),
            anchor_dim=cfg.anchor_dim,
            n_prompt_tokens=cfg.n_prompt_tokens,
            prompt_dim=cfg.prompt_dim,
            pooled_dim=cfg.pooled_dim,
            latent_dim=cfg.teacher_latent_dim,
            seed=int(seed),
            pool_mode=cfg.pool_mode,
            n_clip_tensors=int(n_clip) if n_clip is not None else count_clip_tensors(checkpoint),
            device=resolve_device(cfg.device),
            dtype=str(cfg.dtype),
            **kwargs,
        )
    if name in (TEACHER_CLIP_L, TEACHER_OPEN_CLIP_G):
        return ExternalClipTeacher(
            backend=name,
            checkpoint=str(checkpoint),
            n_clip_tensors=n_clip,
            **kwargs,
        )
    raise JitSynthesisError(
        f"unknown teacher backend {name!r}; expected one of " + ", ".join(TEACHER_BACKENDS)
    )


# --------------------------------------------------------------------------- #
# configuration
# --------------------------------------------------------------------------- #
MIB = 1024 * 1024


def _int_field(value: Any, name: str) -> int:
    """Whole-number JSON tolerance: ``4500.0`` is a fine int, ``4500.5`` is not."""
    if isinstance(value, bool):
        raise JitSynthesisError(f"{name} must be a number, got a bool")
    if isinstance(value, int):
        return int(value)
    if isinstance(value, float):
        if not math.isfinite(value) or float(int(value)) != value:
            raise JitSynthesisError(f"{name} must be a whole number, got {value!r}")
        return int(value)
    raise JitSynthesisError(f"{name} must be a number, got {value!r}")


def _float_field(value: Any, name: str) -> float:
    """Finite-only float: an ``inf`` step count silently means "never stop"."""
    if isinstance(value, bool):
        raise JitSynthesisError(f"{name} must be a number, got a bool")
    if isinstance(value, (int, float)):
        out = float(value)
        if not math.isfinite(out):
            raise JitSynthesisError(f"{name} must be finite, got {value!r}")
        return out
    raise JitSynthesisError(f"{name} must be a number, got {value!r}")


def _bool_field(value: Any, name: str) -> bool:
    if isinstance(value, bool):
        return True if value else False
    raise JitSynthesisError(f"{name} must be true or false, got {value!r}")


def _tri_field(value: Any, name: str) -> "bool | None":
    """Read one optional switch, where ``None`` means *ask the environment*.

    A plain ``bool`` field cannot tell "the caller said false" from "nobody said
    anything", and that difference decides whether an exported ``XMOE_RW_*`` knob
    is honoured or silently stepped on by a request that always sends a default.
    So these two switches are three-valued, exactly like the string knobs whose
    empty value means *ask the environment*: an explicit answer wins in both
    directions, and only a missing answer inherits.
    """
    if value is None:
        return None
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        raw = value.strip().lower()
        if raw in ("", "auto", "none", "null"):
            return None
        if raw in ("1", "true", "yes", "on"):
            return True
        if raw in ("0", "false", "no", "off"):
            return False
        raise JitSynthesisError(
            f"{name} must be true, false, or null to ask the environment; "
            f"got {value!r}"
        )
    return bool(value)


def _coerce(name: str, value: Any, kind: str) -> Any:
    """Apply one ``_CONFIG_KINDS`` entry to one JSON value."""
    if value is None:
        if kind.endswith("?"):
            return None
        raise JitSynthesisError(f"{name} may not be null")
    if kind.startswith("int"):
        return _int_field(value, name)
    if kind.startswith("float"):
        return _float_field(value, name)
    if kind.startswith("bool"):
        return _bool_field(value, name)
    if kind == "str":
        return str(value)
    if kind == "seq":
        if isinstance(value, (list, tuple)):
            return tuple(value)
        raise JitSynthesisError(f"{name} must be a list, got {value!r}")
    if kind == "map":
        if isinstance(value, Mapping):
            return dict(value)
        raise JitSynthesisError(f"{name} must be an object, got {value!r}")
    raise JitSynthesisError(f"no coercion table entry {kind!r} for {name}")  # pragma: no cover


#: how every config field is read out of a worker request
_CONFIG_KINDS: dict[str, str] = {
    "device": "str",
    "dtype": "str",
    "checkpoint": "str",
    "rw_state_dir": "str",
    "out_png": "str",
    "pool_mode": "str",
    "teacher": "str",
    "sampler": "str",
    "anchor_dim": "int",
    "rank": "int",
    "n_prompt_tokens": "int",
    "prompt_dim": "int",
    "pooled_dim": "int",
    "n_latents": "int",
    "latent_dim": "int",
    "heads": "int",
    "seed": "int",
    "bootstrap_steps": "int",
    "evolve_steps": "int",
    "finish_steps": "int",
    "replay_capacity": "int",
    "replay_batch": "int",
    "blend_curve": "seq",
    "stage_a2_budget_s": "float",
    "stage_a2_target_cos": "float",
    "stage_a2_max_steps": "int",
    "stage_a2_quality_patience": "int",
    "evolve_strategy": "str",
    "bg_evolve_max_steps": "int",
    "bg_evolve_budget_s": "float",
    "bg_evolve_target_cos": "float",
    "bg_evolve_target_pooled": "float",
    "bg_evolve_device": "str",
    "bg_l2_auto_demote": "bool",
    "width": "int",
    "height": "int",
    "steps": "int",
    "teacher_latent_dim": "int",
    "lora_rank": "int?",
    "max_pre_tap_tokens": "int?",
    "teacher_seed": "int?",
    "latent_side": "int?",
    "lr": "float",
    "max_grad_norm": "float",
    "skip_threshold": "float",
    "quality_threshold": "float",
    "blend_low": "float",
    "blend_high": "float",
    "clip_weight": "float",
    "think_weight": "float",
    "router_weight": "float",
    "router_observe_rate": "float",
    "cfg_scale": "float",
    "decode_vae": "bool",
    "persist": "bool",
    "cold_experts": "seq",
    "teacher_kwargs": "map",
    "adapter_mode": "str",
    "llm_base_url": "str",
    "llm_model": "str",
    "adapter_max_repairs": "int",
    "distill_mode": "str",
    "distill_max_repairs": "int",
    "distill_synth_budget_s": "float",
    "fork_source_policy": "str",
    "use_default_encoder": "bool?",
    "graduation_mode": "str",
    "apply_from_first": "bool?",
    "time_budget_s": "float",
    "promote_mode": "str",
    "delta_gate_cos": "float?",
    "teacher_sample_min": "int?",
    "generalisation_gate": "bool?",
    "bg_regression_guard": "bool?",
    "closed_form_loo_ceiling": "float?",
    "graduation_pooled_gate": "float?",
    "graduation_rel_mse_gate": "float?",
    "direct_clip_free_requires_slot_match": "bool?",
    "bg_divergence_loss_ratio": "float?",
    "bg_divergence_grad_ratio": "float?",
    "fork_demote_delta_floor": "float?",
    "fork_demote_rel_mse_ceiling": "float?",
    "stage_a1_warmup_steps": "int?",
    "stage_a1_divergence_streak": "int?",
    "progressive_rerender": "bool?",
    "post_chapter_continue": "bool?",
    "final_target_score": "float",
    "post_chapter_budget_s": "float",
    "post_chapter_max_steps": "int",
    "post_chapter_rel_mse_ceiling": "float",
    "distill_balance_weight": "float?",
    "bootstrap_seed_max": "int?",
    "uncond_empty_baseline": "bool?",
    "cond_bridge_backend": "str",
}


@dataclass
class JitSynthesisConfig:
    """One synthesis turn, end to end, as plain JSON-safe data.

    No default here is a local path: ``checkpoint`` and ``rw_state_dir`` fall
    back to ``JFL_SUBMODEL_PATH`` / ``XMOE_RW_STATE_DIR``, so a request written
    on one machine still means the same thing on another.

    ``device`` defaults to ``auto`` rather than ``cpu``.  Pinning it to the CPU
    silently unfolded a 10 GiB FP32 UNet plus its activations into host RAM for
    one 1024x1024 x 30 draw -- a 22 GiB RSS spike, a swap storm and a 900 s
    worker timeout -- while the 5070 sat idle at 4.5 GiB free under an
    ``l2_demote``.  ``auto`` means the card when the driver answers.
    """

    device: str = DEVICE_AUTO
    dtype: str = "auto"
    anchor_dim: int = DEFAULT_ANCHOR_DIM
    rank: int = DEFAULT_RANK
    lora_rank: int | None = None
    n_prompt_tokens: int = 77
    prompt_dim: int = 2048
    pooled_dim: int = R.POOLED_DIM
    n_latents: int = 64
    latent_dim: int = 256
    heads: int = 4
    seed: int = DEFAULT_SEED
    checkpoint: str = ""
    rw_state_dir: str = ""
    out_png: str = "out.png"
    cold_experts: tuple[Any, ...] = ()
    bootstrap_steps: int = DEFAULT_BOOTSTRAP_STEPS
    evolve_steps: int = DEFAULT_EVOLVE_STEPS
    finish_steps: int = DEFAULT_FINISH_STEPS
    #: ceiling on finish steps; 0 reuses ``finish_steps``, so the adaptive loop
    #: can only ever cut a turn, never lengthen one past what was asked for
    stage_a2_max_steps: int = DEFAULT_STAGE_A2_MAX_STEPS
    #: wall-clock ceiling on stage A-2 -- the answer is already written, and the
    #: vessel is waiting on the card, so the finish step buys time and no more
    stage_a2_budget_s: float = DEFAULT_STAGE_A2_BUDGET_S
    #: stage A-2 stops early once both cosines clear this
    stage_a2_target_cos: float = DEFAULT_STAGE_A2_TARGET_COS
    #: give up on the finish step after this many attempts that did not improve
    #: the conditioning, rather than burning budget on a plateau
    stage_a2_quality_patience: int = DEFAULT_STAGE_A2_QUALITY_PATIENCE
    #: ``inline`` keeps every step inside the turn; ``background_after_clip``
    #: ships draw one on the teacher and matures the fork behind it; the silent
    #: variant keeps maturing past the first graduation until a ceiling says stop
    evolve_strategy: str = STRATEGY_INLINE
    #: step ceiling on the learner that runs after the picture was returned
    bg_evolve_max_steps: int = DEFAULT_BG_EVOLVE_MAX_STEPS
    #: wall-clock ceiling on one run of that learner; 0 means no ceiling
    bg_evolve_budget_s: float = DEFAULT_BG_EVOLVE_BUDGET_S
    #: the gate a fork must clear before the pipeline may draw without CLIP
    bg_evolve_target_cos: float = DEFAULT_BG_EVOLVE_TARGET_COS
    bg_evolve_target_pooled: float = DEFAULT_BG_EVOLVE_TARGET_POOLED
    #: where that learner runs: ``auto`` takes the card when there is room and
    #: the host when there is not; ``cuda`` / ``cpu`` pin the answer.  Empty
    #: means ask ``XMOE_RW_BG_DEVICE``, and no answer means ``auto``.
    bg_evolve_device: str = ""
    #: may the learner borrow room -- one partial ``l2_demote`` sized to its own
    #: estimate -- when the card is full?  ``False`` keeps the host and never
    #: touches the engine's tiers.
    bg_l2_auto_demote: bool = True
    lr: float = DEFAULT_LR
    max_grad_norm: float = DEFAULT_MAX_GRAD_NORM
    skip_threshold: float = DEFAULT_SKIP_THRESHOLD
    quality_threshold: float = DEFAULT_QUALITY_THRESHOLD
    blend_low: float = BLEND_LOW_COS
    blend_high: float = BLEND_HIGH_COS
    #: remembered-CLIP share aimed for at draw 1, 2, ... 6+; the quality floor
    #: in :func:`blend_for_turn` always wins over it
    blend_curve: tuple[float, ...] = DEFAULT_BLEND_CURVE
    replay_capacity: int = DEFAULT_CAPACITY
    #: memories mixed into one step, so a distill that specialises on tonight's
    #: scene does not forget the five that taught it to draw without CLIP
    replay_batch: int = DEFAULT_REPLAY_BATCH
    pool_mode: str = "mean"
    max_pre_tap_tokens: int | None = None
    clip_weight: float = DEFAULT_CLIP_WEIGHT
    think_weight: float = DEFAULT_THINK_WEIGHT
    router_weight: float = DEFAULT_ROUTER_WEIGHT
    router_observe_rate: float = DEFAULT_ROUTER_OBSERVE_RATE
    teacher: str = TEACHER_SYNTHETIC
    teacher_seed: int | None = None
    teacher_latent_dim: int = 16
    teacher_kwargs: dict[str, Any] = field(default_factory=dict)
    width: int = 1024
    height: int = 1024
    steps: int = 20
    cfg_scale: float = 5.0
    sampler: str = "euler"
    latent_side: int | None = None
    decode_vae: bool = True
    persist: bool = True
    #: ``""`` asks ``XMOE_RW_ADAPTER_MODE`` and finally falls back to off, so a
    #: default install keeps drawing exactly the way it did before
    adapter_mode: str = ""
    llm_base_url: str = ""
    llm_model: str = ""
    adapter_max_repairs: int = DEFAULT_ADAPTER_MAX_REPAIRS
    #: empty asks ``XMOE_RW_DISTILL_MODE`` and finally falls back to off, so an
    #: install that never opted in is still taught by the built-in losses
    distill_mode: str = ""
    distill_max_repairs: int = DEFAULT_DISTILL_MAX_REPAIRS
    #: seconds a turn may spend drafting a lesson before the built-in losses carry
    #: the walk; see :data:`DEFAULT_DISTILL_SYNTH_BUDGET_S`
    distill_synth_budget_s: float = DEFAULT_DISTILL_SYNTH_BUDGET_S
    #: empty asks ``XMOE_RW_FORK_POLICY``; the answer defaults to the warm L2/L1
    #: experts that actually fired and falls back to the cold slots when none did
    fork_source_policy: str = ""
    #: Leave the vessel's own text encoder in charge.  The name reads like a
    #: switch turned *on*, and the meaning is deliberately inverted: no answer
    #: at all (``None``) asks the environment and finally means
    #: ``False``, i.e. from the second look at a domain the graduated expert
    #: drives the draw and the encoder is never mounted at all.  ``True`` is the
    #: A/B half -- the same seed drawn by the plain encoder -- and nothing here
    #: names a model: an encoder is whatever the checkpoint's upstream branch is.
    use_default_encoder: bool | None = None
    #: How this turn decides it is finished.  ``""`` asks
    #: ``XMOE_RW_GRADUATION_MODE`` and finally means ``threshold``, the old
    #: contract of waiting for both cosines.  ``anytime`` ships the best weights
    #: the walk ever scored once the clock or the arriving draw says stop.
    graduation_mode: str = ""
    #: Ship the very first picture of a domain from the expert: read the
    #: teacher's conditioning once, put the default encoder straight back down,
    #: and distill into whatever time the vessel still has before it draws.
    apply_from_first: bool | None = None
    #: Wall-clock ceiling on that pre-draw bootstrap.  ``0`` asks the
    #: environment and finally means :data:`DEFAULT_APPLY_BUDGET_S` -- a window,
    #: not a licence to hold the card until the lesson is perfect.
    time_budget_s: float = 0.0
    #: How borrowed banks go back to the tier.  ``empty`` remaps the banks
    #: without pouring the old weights back so the engine refills them from
    #: whatever is hot now; ``restore`` is the old behaviour and stays default.
    promote_mode: str = ""
    #: What the empty-condition difference must reach before CLIP may be
    #: dropped at all.  A raw cosine is reach-able by fitting one shared bias;
    #: this is the part of the teacher only the prompt explains.  ``0`` disables
    #: the bar, ``None`` asks :data:`DELTA_GATE_COS_ENV`.
    delta_gate_cos: float | None = None
    #: How many *different* prompts the teacher must have taught before a
    #: CLIP-free draw is trusted.  ``None`` asks :data:`TEACHER_SAMPLE_MIN_ENV`.
    teacher_sample_min: int | None = None
    #: How loudly the position / feature-block balance term speaks in the
    #: built-in distillation loss.  ``None`` asks :data:`DISTILL_BALANCE_ENV`.
    distill_balance_weight: float | None = None
    #: How many seed prompts one first teacher window may spend.  ``None`` asks
    #: :data:`BOOTSTRAP_SEED_MAX_ENV`.
    bootstrap_seed_max: int | None = None
    #: Whether stage B may aim its classifier-free negative at the cached empty
    #: answer instead of at zeros.  ``None`` asks
    #: :data:`UNCOND_EMPTY_BASELINE_ENV` and finally means off: that row is a
    #: constant the renderer was never trained to subtract, and the burn-in behind
    #: that constant decided it.  It stays a measuring stick for distillation.
    uncond_empty_baseline: bool | None = None
    #: Whether a graduation may only be trusted on a score measured on scenes the
    #: solve never saw.  ``None`` asks :data:`GENERALISATION_GATE_ENV` and finally
    #: means on: an in-sample ridge number is a memory test, not evidence, and the
    #: 07:52 box promoted a fork on one.  Turning it off puts the old, much easier
    #: bar back for anyone comparing the two on a real box.
    generalisation_gate: bool | None = None
    #: Whether a walk that retreats on both scores is put back on its own best and
    #: handed the built-in loss.  ``None`` asks :data:`BG_REGRESSION_GUARD_ENV` and
    #: finally means on: a lesson that makes the model worse is not a schedule worth
    #: 96 steps, and the 11:39 box paid for exactly that.
    bg_regression_guard: bool | None = None
    #: How far a closed-form solve may run past "answer with nothing" on scenes
    #: it was never shown before the solve counts as memory.  ``None`` asks
    #: :data:`CLOSED_FORM_LOO_CEILING_ENV` and finally means
    #: :data:`DEFAULT_CLOSED_FORM_LOO_CEILING`: the 07:20 solve answered nine
    #: rows at ``flat_cos_cond`` 0.9992 and a stranger at 0.085, and the only
    #: number on the record that said so was a leave-one-out of 213.89.
    closed_form_loo_ceiling: float | None = None
    #: What ``delta_cos_pooled`` a graduation has to reach.  ``None`` asks
    #: :data:`GRADUATION_POOLED_GATE_ENV`.  The pooled half is what the ADM
    #: conditioning reads, and a fork that only matched the shared constant in the
    #: cond half still measured 0.99 there.
    graduation_pooled_gate: float | None = None
    #: How much relative error the cond half may carry at graduation.  ``None``
    #: asks :data:`GRADUATION_REL_MSE_GATE_ENV`.  A cosine is blind to scale: the
    #: 07:20 fork measured a respectable delta and a ``delta_rel_mse_cond`` of
    #: 61.40 against the real teacher, which is what a blown-up latent looks like.
    graduation_rel_mse_gate: float | None = None
    #: Whether a turn whose cold slot set moved may draw with no teacher at all.
    #: ``None`` asks :data:`DIRECT_REQUIRES_SLOT_MATCH_ENV` and finally means on:
    #: the bank's rows are addressed by slot index, so a retarget keeps the learned
    #: weights and their slot *positions*, but nothing proves the new routing puts
    #: the same prompt through the same experts.
    direct_clip_free_requires_slot_match: bool | None = None
    #: How much worse a chunk's loss may end than the loss it started on before
    #: the walk is put back on its own best.  ``None`` asks
    #: :data:`BG_DIVERGENCE_LOSS_RATIO_ENV` and finally means
    #: :data:`DEFAULT_BG_DIVERGENCE_LOSS_RATIO`.
    bg_divergence_loss_ratio: float | None = None
    #: How far a chunk's largest gradient may run past the ceiling it was handed.
    #: ``None`` asks :data:`BG_DIVERGENCE_GRAD_RATIO_ENV` and finally means
    #: :data:`DEFAULT_BG_DIVERGENCE_GRAD_RATIO`.
    bg_divergence_grad_ratio: float | None = None
    #: How far below its graduation bars a ``gated_active`` fork's own measured
    #: difference may fall before the word is taken back off it.  ``None`` asks
    #: :data:`FORK_DEMOTE_DELTA_FLOOR_ENV` and finally means
    #: :data:`DEFAULT_FORK_DEMOTE_DELTA_FLOOR`.
    fork_demote_delta_floor: float | None = None
    #: The other half of the same demote: how much relative cond error a
    #: graduated fork may carry against a real teacher before it goes back to
    #: ``maturing``.  ``None`` asks :data:`FORK_DEMOTE_REL_MSE_CEILING_ENV` and
    #: finally means :data:`DEFAULT_FORK_DEMOTE_REL_MSE_CEILING`.
    fork_demote_rel_mse_ceiling: float | None = None
    #: How many of stage A-1's first steps ramp the rate in behind a closed-form
    #: solve.  ``None`` asks :data:`STAGE_A1_WARMUP_STEPS_ENV` and finally means
    #: :data:`DEFAULT_STAGE_A1_WARMUP_STEPS`; zero or one keeps the whole rate.
    stage_a1_warmup_steps: int | None = None
    #: How many chunks in a row stage A-1 may have refused as diverged before it
    #: stops walking and ships its best.  ``None`` asks
    #: :data:`STAGE_A1_DIVERGENCE_STREAK_ENV` and finally means
    #: :data:`DEFAULT_STAGE_A1_DIVERGENCE_STREAK`.
    stage_a1_divergence_streak: int | None = None
    #: Whether this session runs the progressive schedule.  ``None`` asks
    #: :data:`PROGRESSIVE_RERENDER_ENV` and finally means off, which is every byte
    #: of the behaviour the pictures were made with until now.
    progressive_rerender: bool | None = None
    #: Whether the walk keeps going after the last chapter.  ``None`` asks
    #: :data:`POST_CHAPTER_CONTINUE_ENV`, and unset now means *on whenever
    #: progressive mode is on*: a run that stopped at the least-trained chapter had
    #: a card under it and did not use it.
    post_chapter_continue: bool | None = None
    #: The bar every one of the four cosines has to clear before a progressive run
    #: calls itself finished.  ``None`` asks :data:`FINAL_TARGET_SCORE_ENV` and
    #: finally means :data:`DEFAULT_FINAL_TARGET_SCORE`.
    final_target_score: float = DEFAULT_FINAL_TARGET_SCORE
    #: Seconds the after-chapters walk may spend before it ships what it scored.
    post_chapter_budget_s: float = DEFAULT_POST_CHAPTER_BUDGET_S
    #: Steps the same walk may take, so a fast synthetic bank cannot spend an hour
    #: that a slow real card would have run out of minutes ago.
    post_chapter_max_steps: int = DEFAULT_POST_CHAPTER_MAX_STEPS
    #: The relative cond error the final bar will accept beside the four cosines.
    post_chapter_rel_mse_ceiling: float = DEFAULT_POST_CHAPTER_REL_MSE_CEILING
    #: Which conditioning backend a bank is built with: ``"fork_swiglu"`` (the
    #: closed-form ridge on the empty-condition difference plus a zero-init
    #: residual) or ``"perceiver"``.  Empty asks :data:`COND_BRIDGE_ENV` and
    #: finally means the fork.  A bank already on disk keeps the bridge it was
    #: built with until this asks for a different one.
    cond_bridge_backend: str = ""

    def __post_init__(self) -> None:
        mode = str(self.adapter_mode or "").strip().lower()
        if mode and mode not in adapter_synth.MODES:
            raise JitSynthesisError(
                f"adapter_mode must be one of {', '.join(adapter_synth.MODES)}, or empty "
                f"to ask {ADAPTER_MODE_ENV}; got {self.adapter_mode!r}"
            )
        self.adapter_mode = mode
        if int(self.adapter_max_repairs) < 0:
            raise JitSynthesisError(
                f"adapter_max_repairs may not be negative, got {self.adapter_max_repairs}"
            )
        self.adapter_max_repairs = int(self.adapter_max_repairs)
        lesson = str(self.distill_mode or "").strip().lower()
        if lesson and lesson not in distill_synth.MODES:
            raise JitSynthesisError(
                f"distill_mode must be one of {', '.join(distill_synth.MODES)}, or empty "
                f"to ask {DISTILL_MODE_ENV}; got {self.distill_mode!r}"
            )
        self.distill_mode = lesson
        if int(self.distill_max_repairs) < 0:
            raise JitSynthesisError(
                f"distill_max_repairs may not be negative, got {self.distill_max_repairs}"
            )
        self.distill_max_repairs = int(self.distill_max_repairs)
        if float(self.distill_synth_budget_s) < 0.0:
            raise JitSynthesisError(
                "distill_synth_budget_s may not be negative, got "
                f"{self.distill_synth_budget_s}"
            )
        self.distill_synth_budget_s = float(self.distill_synth_budget_s)
        policy = str(self.fork_source_policy or "").strip().lower()
        if policy:
            try:
                policy = normalize_fork_policy(policy)
            except L2ForkPoolError as exc:
                raise JitSynthesisError(str(exc)) from exc
        self.fork_source_policy = policy
        graduation = str(self.graduation_mode or "").strip().lower()
        if graduation and graduation not in GRADUATION_MODES:
            raise JitSynthesisError(
                f"graduation_mode must be one of {', '.join(GRADUATION_MODES)}, or "
                f"empty to ask {GRADUATION_MODE_ENV}; got {self.graduation_mode!r}"
            )
        self.graduation_mode = graduation
        handback = str(self.promote_mode or "").strip().lower()
        if handback and handback not in PROMOTE_MODES:
            raise JitSynthesisError(
                f"promote_mode must be one of {', '.join(PROMOTE_MODES)}, or empty "
                f"to ask {PROMOTE_MODE_ENV}; got {self.promote_mode!r}"
            )
        self.promote_mode = handback
        self.use_default_encoder = _tri_field(
            self.use_default_encoder, "use_default_encoder"
        )
        self.apply_from_first = _tri_field(self.apply_from_first, "apply_from_first")
        self.progressive_rerender = _tri_field(
            self.progressive_rerender, "progressive_rerender"
        )
        self.post_chapter_continue = _tri_field(
            self.post_chapter_continue, "post_chapter_continue"
        )
        if not -1.0 <= float(self.final_target_score) <= 1.0:
            raise JitSynthesisError(
                f"final_target_score must be a cosine in [-1, 1], got "
                f"{self.final_target_score}"
            )
        for knob in (
            "post_chapter_budget_s",
            "post_chapter_max_steps",
            "post_chapter_rel_mse_ceiling",
        ):
            if float(getattr(self, knob)) < 0.0:
                raise JitSynthesisError(
                    f"{knob} may not be negative, got {getattr(self, knob)}"
                )
        if float(self.time_budget_s) < 0.0:
            raise JitSynthesisError(
                f"time_budget_s may not be negative, got {self.time_budget_s}"
            )
        self.time_budget_s = float(self.time_budget_s)
        if self.pooled_dim != int(R.POOLED_DIM):
            raise JitSynthesisError(
                f"pooled conditioning must be {R.POOLED_DIM} wide (the UNet ADM input is "
                f"{R.ADM_IN_CHANNELS if hasattr(R, 'ADM_IN_CHANNELS') else 'pooled+time'} "
                f"by construction), got {self.pooled_dim}"
            )
        if self.blend_low >= self.blend_high:
            raise JitSynthesisError(
                f"blend_low {self.blend_low} must sit below blend_high {self.blend_high}"
            )
        self.blend_curve = normalize_blend_curve(self.blend_curve)
        if self.stage_a2_budget_s < 0.0:
            raise JitSynthesisError(
                f"stage_a2_budget_s may not be negative, got {self.stage_a2_budget_s}"
            )
        if not -1.0 <= float(self.stage_a2_target_cos) <= 1.0:
            raise JitSynthesisError(
                f"stage_a2_target_cos must be a cosine in [-1, 1], got {self.stage_a2_target_cos}"
            )
        if self.stage_a2_max_steps < 0:
            raise JitSynthesisError(
                f"stage_a2_max_steps may not be negative, got {self.stage_a2_max_steps}"
            )
        if self.stage_a2_quality_patience < 1:
            raise JitSynthesisError(
                "stage_a2_quality_patience must be at least 1, got "
                f"{self.stage_a2_quality_patience}"
            )
        if self.replay_batch < 0:
            raise JitSynthesisError(
                f"replay_batch may not be negative, got {self.replay_batch}"
            )
        if self.evolve_strategy not in STRATEGIES:
            raise JitSynthesisError(
                f"unknown evolve_strategy {self.evolve_strategy!r}; expected one of "
                + ", ".join(STRATEGIES)
            )
        if self.bg_evolve_max_steps < 0:
            raise JitSynthesisError(
                f"bg_evolve_max_steps may not be negative, got {self.bg_evolve_max_steps}"
            )
        if self.bg_evolve_budget_s < 0.0:
            raise JitSynthesisError(
                f"bg_evolve_budget_s may not be negative, got {self.bg_evolve_budget_s}"
            )
        self.bg_evolve_device = str(self.bg_evolve_device or "").strip().lower()
        if self.bg_evolve_device and self.bg_evolve_device not in BG_DEVICES:
            raise JitSynthesisError(
                f"unknown bg_evolve_device {self.bg_evolve_device!r}; expected one of "
                + ", ".join(BG_DEVICES)
            )
        for name in ("bg_evolve_target_cos", "bg_evolve_target_pooled"):
            value = getattr(self, name)
            if not -1.0 <= float(value) <= 1.0:
                raise JitSynthesisError(
                    f"{name} must be a cosine in [-1, 1], got {value}"
                )
        if self.teacher not in TEACHER_BACKENDS:
            raise JitSynthesisError(
                f"unknown teacher {self.teacher!r}; expected one of "
                + ", ".join(TEACHER_BACKENDS)
            )
        for name in ("bootstrap_steps", "evolve_steps", "finish_steps", "steps"):
            if getattr(self, name) < 0:
                raise JitSynthesisError(f"{name} may not be negative")
        if self.lr <= 0.0:
            raise JitSynthesisError(f"lr must be positive, got {self.lr}")
        if self.width <= 0 or self.height <= 0:
            raise JitSynthesisError(f"width/height must be positive, got {self.width}x{self.height}")
        gate = self.delta_gate_cos
        if gate is not None:
            gate = float(gate)
            if not math.isfinite(gate) or not -1.0 <= gate <= 1.0:
                raise JitSynthesisError(
                    f"delta_gate_cos must be a cosine in [-1, 1] or null, got {gate}"
                )
        samples = self.teacher_sample_min
        if samples is not None and int(samples) < 0:
            raise JitSynthesisError(
                f"teacher_sample_min may not be negative, got {samples}"
            )
        balance = self.distill_balance_weight
        if balance is not None:
            balance = float(balance)
            if not math.isfinite(balance) or balance < 0.0:
                raise JitSynthesisError(
                    f"distill_balance_weight must be a finite ratio at or above 0, "
                    f"got {balance}"
                )
        seeds = self.bootstrap_seed_max
        if seeds is not None and int(seeds) < 0:
            raise JitSynthesisError(f"bootstrap_seed_max may not be negative, got {seeds}")

    @classmethod
    def from_mapping(cls, row: Mapping[str, Any] | None) -> "JitSynthesisConfig":
        """Build from a request object, refusing an unknown key instead of ignoring it.

        A misspelled knob drawing at the wrong resolution is the worst possible
        failure mode for an unattended worker, so nothing here passes silently.
        """
        given = dict(row or {})
        known = set(cls.__dataclass_fields__)
        extra = sorted(set(given) - known)
        if extra:
            raise JitSynthesisError(
                "unknown request key(s): " + ", ".join(extra) + "; valid keys: "
                + ", ".join(sorted(known))
            )
        clean: dict[str, Any] = {}
        for key, value in given.items():
            kind = _CONFIG_KINDS.get(key)
            clean[key] = _coerce(key, value, kind) if kind else value
        return cls(**clean)

    def to_mapping(self) -> dict[str, Any]:
        row: dict[str, Any] = {}
        for name in self.__dataclass_fields__:
            value = getattr(self, name)
            if isinstance(value, tuple):
                value = [list(v) if isinstance(v, tuple) else v for v in value]
            elif isinstance(value, dict):
                value = dict(value)
            row[name] = value
        return row

    def resolved(self) -> "JitSynthesisConfig":
        """Take the checkpoint / RW directory from the environment when unset."""
        row = self.to_mapping()
        for key, env in (
            ("checkpoint", CHECKPOINT_ENV),
            ("rw_state_dir", STATE_DIR_ENV),
            ("llm_base_url", LLM_BASE_URL_ENV),
            ("llm_model", LLM_MODEL_ENV),
        ):
            if not str(row.get(key) or "").strip():
                row[key] = str(os.environ.get(env, "")).strip()
        return type(self).from_mapping(row)

    def adapter_mode_choice(self) -> str:
        """The adapter mode for this turn: the field, else the environment.

        An empty field is not ``"off"`` -- it means *ask the environment*, so one
        exported ``XMOE_RW_ADAPTER_MODE=auto`` turns every deployment on without a
        request that has to know about it.
        """
        mode = str(self.adapter_mode or "").strip().lower()
        if not mode:
            mode = str(os.environ.get(ADAPTER_MODE_ENV, "")).strip().lower()
        mode = mode or adapter_synth.MODE_OFF
        if mode not in adapter_synth.MODES:
            raise JitSynthesisError(
                f"{ADAPTER_MODE_ENV} must be one of "
                + ", ".join(adapter_synth.MODES)
                + f", got {mode!r}"
            )
        return mode

    def distill_mode_choice(self) -> str:
        """The lesson mode for this turn: the field, else the environment.

        Same contract as :meth:`adapter_mode_choice`: an empty field means *ask
        ``XMOE_RW_DISTILL_MODE``,* and no answer at all means the built-in losses
        still do the teaching.
        """
        mode = str(self.distill_mode or "").strip().lower()
        if not mode:
            mode = str(os.environ.get(DISTILL_MODE_ENV, "")).strip().lower()
        mode = mode or distill_synth.MODE_OFF
        if mode not in distill_synth.MODES:
            raise JitSynthesisError(
                f"{DISTILL_MODE_ENV} must be one of "
                + ", ".join(distill_synth.MODES)
                + f", got {mode!r}"
            )
        return mode

    def fork_policy_choice(self) -> str:
        """Where a fork may be grown from: the field, else the environment.

        The default is ``warm_l2_l1`` because a fork grown from an expert the
        vessel actually fired inherits the shape of the very signal that made it
        fire, while a cold slot is a guess.  Nothing here reads a weight: a
        request that names no fired expert still lands on the cold slots, exactly
        as it did before this policy existed.
        """
        policy = str(self.fork_source_policy or "").strip().lower()
        if not policy:
            policy = str(os.environ.get(FORK_POLICY_ENV, "")).strip().lower()
        policy = policy or FORK_POLICY_WARM_L2_L1
        try:
            return normalize_fork_policy(policy)
        except L2ForkPoolError as exc:
            raise JitSynthesisError(str(exc)) from exc

    def bg_evolve_device_choice(self) -> str:
        """Where the after-hours learner runs: the field, else the environment.

        The same contract as :meth:`adapter_mode_choice` -- an empty field asks
        ``XMOE_RW_BG_DEVICE``, and no answer at all means ``auto``: teach on the
        card when the room is already there, on the host when it is not.  ``cpu``
        is an operator saying "never touch the card" and is honoured even when
        the card sits empty; ``cuda`` says "try the card", and a card it cannot
        make room on still ends on the host rather than in an exception.
        """
        device = str(self.bg_evolve_device or "").strip().lower()
        if not device:
            device = str(os.environ.get(BG_DEVICE_ENV, "")).strip().lower()
        device = device or BG_DEVICE_AUTO
        if device not in BG_DEVICES:
            raise JitSynthesisError(
                f"{BG_DEVICE_ENV} must be one of " + ", ".join(BG_DEVICES)
                + f", got {device!r}"
            )
        return device

    def use_default_encoder_choice(self) -> bool:
        """Whether the checkpoint's own encoder drives this turn.

        Deliberately inverted, and inherited from the environment only when the
        field says nothing: an unset field asks ``XMOE_RW_USE_DEFAULT_ENCODER``.
        ``None`` -- nobody said anything -- asks ``XMOE_RW_USE_DEFAULT_ENCODER``
        and finally means ``False``: the ambitious reading, "let the learned
        expert take over once it has earned it".  ``True`` is the honest control
        leg, "ignore the expert and read the encoder", which is what lets the
        very same seed be drawn both ways.  An explicit ``False`` is an answer,
        not an absence: it outranks the environment, so a mother vessel that
        really means "expert please" can say so even under an exported ``=1``.
        """
        if self.use_default_encoder is None:
            return _env_flag(USE_DEFAULT_ENCODER_ENV, False)
        return bool(self.use_default_encoder)

    def graduation_mode_choice(self) -> str:
        """How this walk decides it is finished: field, else environment.

        The same contract as :meth:`adapter_mode_choice`.  The default stays
        ``threshold`` so an install that never opted in refuses to ship an
        unproven expert, exactly as it always did; ``anytime`` is the window
        that buys an expert out of a short turn instead of a refusal.
        """
        mode = str(self.graduation_mode or "").strip().lower()
        if not mode:
            mode = str(os.environ.get(GRADUATION_MODE_ENV, "")).strip().lower()
        mode = mode or GRADUATION_MODE_THRESHOLD
        if mode not in GRADUATION_MODES:
            raise JitSynthesisError(
                f"{GRADUATION_MODE_ENV} must be one of "
                + ", ".join(GRADUATION_MODES)
                + f", got {mode!r}"
            )
        return mode

    def apply_from_first_choice(self) -> bool:
        """Ship the first picture of a domain from the expert.

        ``None`` asks ``XMOE_RW_APPLY_FROM_FIRST`` and finally means off: the
        teacher still teaches the first draw unless someone asks for the
        expert's own hand at it.  An explicit ``False`` is an answer and beats
        the environment in that direction too, which is what keeps a request
        that says "teacher" from being out-voted by a stray shell export.
        """
        if self.apply_from_first is None:
            return _env_flag(APPLY_FROM_FIRST_ENV, False)
        return bool(self.apply_from_first)

    def uncond_empty_baseline_choice(self) -> bool:
        """What stage B pushes away from: zeros (off) or the cached empty row (on).

        ``None`` asks :data:`UNCOND_EMPTY_BASELINE_ENV` and finally means off, so a
        turn that never opted in draws with the zeros every renderer was shaped on.
        An explicit ``True`` is the opt-in for anyone who wants to measure the
        alternative on a real box rather than argue about it.
        """
        if self.uncond_empty_baseline is None:
            return _env_flag(UNCOND_EMPTY_BASELINE_ENV, False)
        return bool(self.uncond_empty_baseline)

    def generalisation_gate_choice(self) -> bool:
        """Whether a graduation has to survive a held-out scene to count.

        ``None`` asks :data:`GENERALISATION_GATE_ENV` and finally means on.  A
        state with fewer than three distinct scenes cannot be scored this way at
        all, and :func:`closed_form_generalisation` says so rather than refusing;
        so this switch only ever changes the judgement on a run that genuinely has
        scenes to spare, which is exactly the run the collapse was measured on.
        """
        if self.generalisation_gate is None:
            return _env_flag(GENERALISATION_GATE_ENV, True)
        return bool(self.generalisation_gate)

    def bg_regression_guard_choice(self) -> bool:
        """Whether a retreating background walk may be cut short.

        ``None`` asks :data:`BG_REGRESSION_GUARD_ENV` and finally means on.  The
        watch only ever speaks for a chunk a self-written lesson actually taught,
        only once the walk has reached its named rate, and only when both the raw
        quality floor and the empty-condition difference fell together -- a walk
        climbing toward its answer dips the raw cosine on the way up all the time,
        and that walk is left exactly as it was.
        """
        if self.bg_regression_guard is None:
            return _env_flag(BG_REGRESSION_GUARD_ENV, True)
        return bool(self.bg_regression_guard)

    def closed_form_loo_ceiling_choice(self) -> float:
        """How far a solve's leave-one-out may run past replying with nothing.

        Field, else environment, else :data:`DEFAULT_CLOSED_FORM_LOO_CEILING`.
        The number is a ratio, not a probability, so it is only bounded from
        below: zero keeps every solve that is worse than a blank sheet off the
        picture, and a very large ceiling puts the old, unconditional trust back
        for anyone comparing the two on a real box.
        """
        field = self.closed_form_loo_ceiling
        if field is not None:
            measured = _finite_or_none(field)
            if measured is not None and measured >= 0.0:
                return measured
        return float(
            _env_seconds(CLOSED_FORM_LOO_CEILING_ENV,
                         DEFAULT_CLOSED_FORM_LOO_CEILING,
                         floor=0.0, ceiling=1e9)
        )

    def graduation_pooled_gate_choice(self) -> float:
        """What ``delta_cos_pooled`` a graduation has to reach."""
        field = self.graduation_pooled_gate
        if field is not None:
            return max(0.0, float(field))
        return _env_seconds(GRADUATION_POOLED_GATE_ENV,
                            float(DEFAULT_GRADUATION_POOLED_GATE),
                            floor=0.0, ceiling=1.0)

    def graduation_rel_mse_gate_choice(self) -> float:
        """How much relative cond error a graduation may carry."""
        field = self.graduation_rel_mse_gate
        if field is not None:
            return max(0.0, float(field))
        return _env_seconds(GRADUATION_REL_MSE_GATE_ENV,
                            float(DEFAULT_GRADUATION_REL_MSE_GATE),
                            floor=0.0, ceiling=1e9)

    def direct_slot_match_required_choice(self) -> bool:
        """Whether a turn that retargeted its bank may still skip CLIP.

        ``None`` asks :data:`DIRECT_REQUIRES_SLOT_MATCH_ENV` and finally means on.
        This is the one switch that decides between the two ways the 07:20 box
        could have ended: keep the teacher on a chapter whose experts all moved,
        or ship fog three chapters running.
        """
        if self.direct_clip_free_requires_slot_match is None:
            return _env_flag(DIRECT_REQUIRES_SLOT_MATCH_ENV, True)
        return bool(self.direct_clip_free_requires_slot_match)

    def bg_divergence_loss_ratio_choice(self) -> float:
        """How much a chunk's loss may grow over the loss it started from."""
        field = self.bg_divergence_loss_ratio
        if field is not None:
            return max(0.0, float(field))
        return _env_seconds(BG_DIVERGENCE_LOSS_RATIO_ENV,
                            float(DEFAULT_BG_DIVERGENCE_LOSS_RATIO),
                            floor=0.0, ceiling=1e9)

    def bg_divergence_grad_ratio_choice(self) -> float:
        """How far past its ceiling a chunk's loudest gradient may run."""
        field = self.bg_divergence_grad_ratio
        if field is not None:
            return max(0.0, float(field))
        return _env_seconds(BG_DIVERGENCE_GRAD_RATIO_ENV,
                            float(DEFAULT_BG_DIVERGENCE_GRAD_RATIO),
                            floor=0.0, ceiling=1e9)

    def fork_demote_delta_floor_choice(self) -> float:
        """How low a graduated fork's measured difference may go before demote."""
        field = self.fork_demote_delta_floor
        if field is not None:
            return max(0.0, float(field))
        return _env_seconds(FORK_DEMOTE_DELTA_FLOOR_ENV,
                            float(DEFAULT_FORK_DEMOTE_DELTA_FLOOR),
                            floor=0.0, ceiling=1.0)

    def fork_demote_rel_mse_ceiling_choice(self) -> float:
        """How much relative cond error a graduated fork may carry."""
        field = self.fork_demote_rel_mse_ceiling
        if field is not None:
            return max(0.0, float(field))
        return _env_seconds(FORK_DEMOTE_REL_MSE_CEILING_ENV,
                            float(DEFAULT_FORK_DEMOTE_REL_MSE_CEILING),
                            floor=0.0, ceiling=1e9)

    def stage_a1_warmup_steps_choice(self) -> int:
        """How many of stage A-1's steps come in at a gentler rate."""
        field = self.stage_a1_warmup_steps
        if field is not None:
            return max(0, int(field))
        return int(
            _env_seconds(STAGE_A1_WARMUP_STEPS_ENV,
                         float(DEFAULT_STAGE_A1_WARMUP_STEPS),
                         floor=0.0, ceiling=4096.0)
        )

    def stage_a1_divergence_streak_choice(self) -> int:
        """How many refused chunks in a row end stage A-1."""
        field = self.stage_a1_divergence_streak
        if field is not None:
            return max(1, int(field))
        return int(
            _env_seconds(STAGE_A1_DIVERGENCE_STREAK_ENV,
                         float(DEFAULT_STAGE_A1_DIVERGENCE_STREAK),
                         floor=1.0, ceiling=64.0)
        )

    def progressive_rerender_choice(self) -> bool:
        """Whether the progressive schedule runs at all.

        ``None`` asks :data:`PROGRESSIVE_RERENDER_ENV` and finally means off.  Off
        is not a degraded mode, it is the old mode: one graduation decision per
        chapter, one blend, one picture, and nothing written that a chapter had to
        re-draw.
        """
        if self.progressive_rerender is None:
            return _env_flag(PROGRESSIVE_RERENDER_ENV, False)
        return bool(self.progressive_rerender)

    def post_chapter_continue_choice(self) -> bool:
        """Whether the walk keeps going after the last chapter of a run.

        An explicit answer wins in both directions.  Otherwise it follows
        progressive mode: outside the progressive schedule there is no
        after-chapters walk to have an opinion about, and inside it the last
        chapter is the least-trained picture of the set, so continuing is the
        default the 07:20 fog argues for.
        """
        if self.post_chapter_continue is not None:
            return bool(self.post_chapter_continue)
        return _env_flag(POST_CHAPTER_CONTINUE_ENV, self.progressive_rerender_choice())

    def final_target_score_choice(self) -> float:
        """The cosine each of the four scores has to clear before a run is done."""
        return _env_seconds(
            FINAL_TARGET_SCORE_ENV,
            float(self.final_target_score),
            floor=-1.0,
            ceiling=1.0,
        )

    def post_chapter_budget_s_choice(self) -> float:
        """Seconds the after-chapters walk may spend before it has to ship."""
        return _env_seconds(
            POST_CHAPTER_BUDGET_S_ENV,
            float(self.post_chapter_budget_s),
            floor=0.0,
            ceiling=86400.0,
        )

    def post_chapter_max_steps_choice(self) -> int:
        """Steps the after-chapters walk may take before it has to ship."""
        return int(
            _env_seconds(
                POST_CHAPTER_MAX_STEPS_ENV,
                float(self.post_chapter_max_steps),
                floor=0.0,
                ceiling=1e6,
            )
        )

    def post_chapter_rel_mse_ceiling_choice(self) -> float:
        """How far off in length the final bar still accepts beside the cosines."""
        return _env_seconds(
            POST_CHAPTER_REL_MSE_CEILING_ENV,
            float(self.post_chapter_rel_mse_ceiling),
            floor=0.0,
            ceiling=1e9,
        )

    def cond_bridge_backend_choice(self) -> str:
        """Which conditioning bridge to build, as the kind its header will carry.

        Blank asks :data:`COND_BRIDGE_ENV`, and a name that means nothing falls
        back to :data:`DEFAULT_COND_BRIDGE` instead of refusing the turn: the
        vessel sends this field over a wire, and a typo is worth a note in the
        report rather than a lost picture.
        """
        raw = str(self.cond_bridge_backend or "").strip().lower()
        if not raw:
            raw = str(os.environ.get(COND_BRIDGE_ENV, "") or "").strip().lower()
        return COND_BRIDGE_KINDS.get(raw, COND_BRIDGE_KINDS[DEFAULT_COND_BRIDGE])

    def promote_mode_choice(self) -> str:
        """How borrowed banks are handed back: field, else environment.

        ``restore`` is the answer when nothing was said, so a caller that never
        heard of ``empty`` gets the byte-for-byte round trip it always got.
        """
        mode = str(self.promote_mode or "").strip().lower()
        if not mode:
            mode = str(os.environ.get(PROMOTE_MODE_ENV, "")).strip().lower()
        mode = mode or PROMOTE_MODE_RESTORE
        if mode not in PROMOTE_MODES:
            raise JitSynthesisError(
                f"{PROMOTE_MODE_ENV} must be one of "
                + ", ".join(PROMOTE_MODES)
                + f", got {mode!r}"
            )
        return mode

    def apply_budget_s(self) -> float:
        """The window a pre-draw bootstrap may take: field, else environment."""
        budget = float(self.time_budget_s or 0.0)
        if budget > 0.0:
            return budget
        return _env_seconds(TIME_BUDGET_S_ENV, DEFAULT_APPLY_BUDGET_S,
                            floor=0.0, ceiling=600.0)

    def delta_gate_cos_choice(self) -> float:
        """How much prompt-meaning a CLIP-free draw has to carry."""
        field = self.delta_gate_cos
        if field is not None:
            return max(0.0, float(field))
        return _env_seconds(DELTA_GATE_COS_ENV, float(DEFAULT_DELTA_GATE_COS),
                            floor=0.0, ceiling=1.0)

    def teacher_sample_min_choice(self) -> int:
        """How many different prompts a CLIP-free draw has to have been taught."""
        field = self.teacher_sample_min
        if field is not None:
            return max(1, int(field))
        return int(
            _env_seconds(TEACHER_SAMPLE_MIN_ENV, float(DEFAULT_TEACHER_SAMPLE_MIN),
                         floor=1.0, ceiling=64.0)
        )

    def distill_balance_weight_choice(self) -> float:
        """How much the position / block balance term is worth in the loss."""
        field = self.distill_balance_weight
        if field is not None:
            return max(0.0, float(field))
        return _env_seconds(DISTILL_BALANCE_ENV, float(DEFAULT_DISTILL_BALANCE_WEIGHT),
                            floor=0.0, ceiling=8.0)

    def bootstrap_seed_max_choice(self) -> int:
        """How many short rows one first teacher window may spend encoding."""
        field = self.bootstrap_seed_max
        if field is not None:
            return max(1, int(field))
        return int(
            _env_seconds(BOOTSTRAP_SEED_MAX_ENV, float(DEFAULT_BOOTSTRAP_SEED_MAX),
                         floor=1.0, ceiling=64.0)
        )

    def teacher_kwargs_resolved(self) -> dict[str, Any]:
        """Teacher kwargs with the seed defaulted from the turn seed."""
        kwargs = dict(self.teacher_kwargs or {})
        kwargs.setdefault("seed", int(self.teacher_seed if self.teacher_seed is not None
                                       else self.seed))
        return kwargs


# --------------------------------------------------------------------------- #
# small stage helpers
# --------------------------------------------------------------------------- #
def cuda_mem_mib() -> dict[str, float]:
    """CUDA allocator counters -- and never wakes the driver to read them."""
    if not torch.cuda.is_initialized():
        return {"allocated_mib": 0.0, "reserved_mib": 0.0, "cuda": False}
    return {
        "allocated_mib": round(float(torch.cuda.memory_allocated()) / MIB, 3),
        "reserved_mib": round(float(torch.cuda.memory_reserved()) / MIB, 3),
        "cuda": True,
    }


def release_card(*, synchronize: bool = False) -> None:
    """Hand the card back to the allocator the moment a model is retired.

    Stage B carries two models a 12 GiB card cannot hold next to a live L2
    cache: a ~5.1 GiB UNet and a VAE whose decode activations stack on top of
    it.  Dropping the last Python reference is not enough, because the torch
    caching allocator keeps those blocks *reserved*, and ``l2_promote`` asks
    for them back a heartbeat after the PNG lands.  So every stage-B handover,
    clean or blown up, ends here.

    ``synchronize`` is the stricter form a lease needs before it hands the tier
    its banks back.  ``empty_cache`` releases the blocks the driver has already
    finished with; a kernel still in flight keeps its block pinned, so a promote
    issued the moment a trained pass ends can be refused for bytes that were
    already doomed.  The real box answered exactly that way -- ``banks 38/44
    active, 220 MiB free`` -- because the release never waited for the card to
    notice.  Waiting stays optional because the stage-B handover is not on the
    render's critical path either; a lease is.
    """
    gc.collect()
    if torch.cuda.is_available() and torch.cuda.is_initialized():
        if synchronize:
            try:
                torch.cuda.synchronize()
            except Exception:  # pragma: no cover - a card that will not sync
                pass
        torch.cuda.empty_cache()


def synthetic_tap(
    prompt: str,
    *,
    dim: int,
    salt: str = "bootstrap",
    device: Any = None,
    dtype: Any = None,
) -> torch.Tensor:
    """A deterministic stand-in ``h_pre`` for a bootstrap seed prompt.

    A bootstrap pair has no prefill tap to read yet, so the scene code is drawn
    from the sentence itself -- one fixed draw per sentence, exactly like a
    remembered teacher row.  Unit norm keeps it in the same band as a real tap.

    The draw itself is always made on the host with its own generator, so the
    scene code is reproducible whatever card it is then handed to; ``device``
    only moves the finished row, which is what a bootstrap pair needs when the
    bank it feeds is parked on the GPU.
    """
    if dim <= 0:
        raise JitSynthesisError(f"tap dim must be positive, got {dim}")
    gen = torch.Generator()
    gen.manual_seed(_text_seed(str(prompt), salt=salt))
    row = torch.randn(int(dim), generator=gen)
    row = row / row.norm().clamp_min(1e-9)
    if device is not None or dtype is not None:
        row = row.to(device=device, dtype=dtype)
    return row


def router_distill_loss(
    bank: ColdExpertCloneBank,
    tap: Any,
    slots: Sequence[int],
    *,
    weight: float = DEFAULT_ROUTER_WEIGHT,
) -> torch.Tensor:
    """Open the gate of the clones that served this scene, keep the others shut.

    A one-hot BCE on the sigmoid gate -- not a softmax -- because "no clone
    should fire" is a legal answer for an unrelated topic.
    """
    if weight <= 0.0 or not slots:
        # A zero that has to be added to a card-resident loss sum is not a
        # scalar: put it where the sum lives.
        return torch.zeros((), device=bank.plane_device, dtype=bank.plane_dtype)
    gates = bank.router.scores(tap)["gates"][0]
    picked = torch.zeros_like(gates)
    for index in slots:
        picked[int(index)] = 1.0
    eps = 1e-6
    positive = -(torch.log(gates.clamp_min(eps)) * picked).sum() / max(1, len(slots))
    n_other = int(gates.numel()) - len(slots)
    if n_other > 0:
        negative = -(
            torch.log((1.0 - gates).clamp_min(eps)) * (1.0 - picked)
        ).sum() / n_other
    else:
        negative = torch.zeros((), device=gates.device, dtype=gates.dtype)
    return positive + negative


# --------------------------------------------------------------------------- #
# one training scene
# --------------------------------------------------------------------------- #
@dataclass
class ScenePair:
    """A tap and the conditioning it is asked to reproduce.

    ``tap`` keeps whatever layout it arrived in (``[N]`` / ``[1, N]`` /
    ``[T, N]``); the bridge resamples the whole token axis itself, so nothing
    is pooled here.

    ``prompt`` is the bytes the teacher was actually asked about, kept so a
    later turn can tell how many *different* scenes a bridge was taught rather
    than how many rows happen to sit in the buffer -- two draws of one chapter
    summary are one lesson, not two, and counting them as two is what let a
    pair of prompts promote a run to CLIP-free.
    """

    tap: torch.Tensor
    cond: torch.Tensor
    pooled: torch.Tensor
    h_post: torch.Tensor | None = None
    source: str = "current"
    prompt: str = ""


#: the plane a retired learner trains on.  Maturing a fork happens after the
#: picture shipped and after ``l2_promote`` gave the card back to the vessel, so
#: the learner runs on the host -- and on a CPU ``float32`` is the layout that is
#: both correct and quick, where half precision is partial and slow.
LEARNER_HOST_DTYPE = torch.float32


def _host_row(value: Any) -> Any:
    """A remembered tensor, brought home to ``cpu`` as ``float32``.

    Anything the learner reads back later -- a tap, a teacher row, a pooled ADM
    input -- has to survive a restart on a machine with no card at all, so it is
    parked as a plain host tensor instead of a reference into the allocator.
    """
    if not isinstance(value, torch.Tensor):
        return value
    return value.detach().to(device="cpu", dtype=LEARNER_HOST_DTYPE)


def _host_pair(pair: ScenePair) -> ScenePair:
    """One teacher pair rebuilt on the learner host plane, provenance kept."""
    return ScenePair(
        tap=_host_row(pair.tap),
        cond=_host_row(pair.cond),
        pooled=_host_row(pair.pooled),
        h_post=_host_row(pair.h_post),
        source=str(pair.source),
        prompt=str(pair.prompt or ""),
    )


#: A lesson may name a rate curve; only these two spellings change anything.
BG_RATE_CURVES = ("cosine", "warmup_cosine")
#: how much of a short walk a warmup may eat at most: the real box crawled out of
#: the gate because its plan asked for a ramp and nothing capped it -- and the
#: lesson that asked for eighty steps of ramp on a walk of a hundred and twelve
#: was still barely moving when the probe called it stalled.
BG_WARMUP_MAX_STEPS = 16
#: how late a self-written lesson may be rewritten, in steps.  The rate curve is
#: deliberately tiny for the first ``ramp`` steps, so a lesson judged inside its
#: own warmup has not been tested yet: the real box spent 200 seconds on a rewrite
#: triggered at step 24 of a walk that had not reached its named rate once.
BG_REVISION_MIN_STEPS = 32
#: how many steps past the warmup a rewrite must still wait for
BG_REVISION_MIN_PAD = 16


def _bg_warmup_span(schedule: Any, warmup_steps: Any, horizon: Any) -> int:
    """How many steps a lesson's ramp may really eat, capped to the walk it runs.

    Zero for a lesson that named no ramp.  The cap is the smaller of an eighth of
    the horizon and :data:`BG_WARMUP_MAX_STEPS`, so a warmup sized for a thousand
    steps becomes a handful on a budget of a few dozen.
    """
    if str(schedule or "").strip().lower() != "warmup_cosine":
        return 0
    try:
        asked = int(warmup_steps or 0)
    except (TypeError, ValueError):
        asked = 0
    try:
        span = max(1, int(horizon or 1))
    except (TypeError, ValueError):
        span = 1
    return min(max(asked, 0), max(1, min(BG_WARMUP_MAX_STEPS, span // 8)))


def _bg_lr_shape(
    rate: float,
    schedule: str,
    warmup_steps: Any,
    horizon: Any,
) -> "Callable[[int], float] | None":
    """The rate curve a lesson named, capped so a short walk still leaves the gate.

    ``None`` -- built-in maths, or a lesson that named no curve or named
    ``"constant"`` -- means the flat rate this pass always used, byte for byte.
    Otherwise the function maps a step index to a rate: a linear ramp over the
    first ``warmup_steps`` steps, then a cosine down to half the rate across
    ``horizon`` steps.  The cap is the whole point -- a ramp sized for a thousand
    steps is a stall when the budget is a few dozen -- so the ramp is trimmed to an
    eighth of the horizon and never past :data:`BG_WARMUP_MAX_STEPS`.
    """
    named = str(schedule or "").strip().lower()
    if named not in BG_RATE_CURVES:
        return None
    base = float(rate)
    if base <= 0.0:
        return None
    span = max(1, int(horizon or 1))
    ramp = _bg_warmup_span(named, warmup_steps, span)

    def shape(step: int) -> float:
        at = max(0, int(step))
        if ramp and at < ramp:
            return base * (float(at + 1) / float(ramp))
        progress = min(1.0, float(at) / float(span))
        # the curve ends at half the rate, not at zero: a walk that reached the
        # horizon without graduating must keep taking real steps, and a rate of
        # zero would freeze it in place while the budget still burns
        glide = 0.5 * (1.0 + math.cos(math.pi * progress))
        return base * (0.5 + 0.5 * glide)

    return shape


#: Where the after-hours learner taught, and what it borrowed to do it.  The
#: fields are the ones an operator reads off ``bg_evolve_status``; the bookkeeping
#: the lease itself needs rides beside them and is never reported.
def _blank_card() -> dict[str, Any]:
    """No card yet, no room borrowed, nothing owed back."""
    return {
        "device": "",
        "mounted": False,
        "borrowed": False,
        "promote_attempted": False,
        "promoted_after": False,
        "promote_skipped": "",
        "target_free_mib": 0.0,
        "estimated_vram_mib": None,
        "gpu_free_before_mib": None,
        "gpu_free_after_mib": None,
        "gpu_peak_mib": None,
        "demote_requested": False,
        "banks_demoted": 0,
        "demote_status": 0,
        "fallback_reason": "",
        "promote_error": "",
        "oom_error": "",
        "unmount_error": "",
        # what the 90% cap plan decided, in the tier's own units.  ``basis`` says
        # whether the ask came from the device total or from the sizing alone;
        # ``decision`` is run / ask / refuse; the ``k_*`` counts are the banks the
        # shortfall works out to, and the rate that learned from the last pass's
        # measured peak is ``safety_factor``.
        "room_basis": "",
        "room_decision": "",
        "room_reason": "",
        "safety_factor": 1.0,
        "used_mib": None,
        "safety_margin_mib": None,
        "k_demote": None,
        "k_retain": None,
        "k_park": None,
        "k_clean": None,
        "bank_mib": None,
        "banks_active": None,
        "ram_available_mib": None,
        "ram_floor_mib": None,
        "strand_cap_mib": None,
        # what the tier said when this pass first looked, and whether it was
        # still parked when the look ended.  The engine steps its own banks down
        # for a draw and promotes them when the draw ends; a pass that read the
        # card in between inherited a park it did not ask for, and the promote
        # the engine tried while that pass stood on the card was refused.
        "l2_wait": {},
        "owe_back": False,
        "promote_attempts": 0,
        # which word this pass asked the tier to hand the banks back with, and
        # whether the tier did not know it and took the plain promote instead
        "promote_mode": "",
        "promote_fallback": False,
    }


#: The one line a stage transition leaves behind on stderr.  The mother vessel
#: relays it verbatim as its own ``[strata] jit:`` line, so the shape is fixed
#: in one place -- :mod:`xmoe_rw.eval_trace` -- rather than guessed at by
#: whoever reads it: flat ``key=value``, ASCII, numbers and base names only,
#: never a path, never a prompt.  Anything that watches the same walk from a
#: second seat (a connection solver, a future worker) prints the same shape.
PROGRESS_PREFIX = eval_trace.PROGRESS_PREFIX
PROGRESS_BARE_CHARS = eval_trace.PROGRESS_BARE_CHARS


def _progress_value(value: Any) -> str:
    """Render one progress value; see :func:`xmoe_rw.eval_trace.progress_value`."""
    return eval_trace.progress_value(value)


def _progress_line(row: "Mapping[str, Any]", *, prefix: str = PROGRESS_PREFIX) -> str:
    """One flat ``key=value`` line; see :func:`xmoe_rw.eval_trace.progress_line`."""
    return eval_trace.progress_line(row, prefix=prefix)


def _card_telemetry(card: "Mapping[str, Any]") -> dict[str, Any]:
    """The ten progress-row fields that describe this pass's card."""
    return {
        "device": str(card.get("device") or ""),
        "estimated_vram_mib": card.get("estimated_vram_mib"),
        "target_free_mib": card.get("target_free_mib"),
        "gpu_free_before_mib": card.get("gpu_free_before_mib"),
        "gpu_free_after_mib": card.get("gpu_free_after_mib"),
        "gpu_peak_mib": card.get("gpu_peak_mib"),
        "l2_demote_requested": bool(card.get("demote_requested")),
        "l2_banks_demoted": int(card.get("banks_demoted") or 0),
        "l2_promoted_after": bool(card.get("promoted_after")),
        "device_fallback_reason": str(card.get("fallback_reason") or ""),
        # the two numbers an operator wants beside the lease: how many banks the
        # plan worked the shortfall out to, and what it decided to do about them
        "k_demote": card.get("k_demote"),
        "room_decision": str(card.get("room_decision") or ""),
        # how the banks were promised back and whether the tier understood the
        # word: ``empty`` leaves the slots ownerless for the tier to refill
        "l2_promote_mode": str(card.get("promote_mode") or ""),
        "l2_promote_fallback": bool(card.get("promote_fallback")),
        # why the walk left the banks where they were: ``render_arrived`` means a
        # draw is standing in the room and the hand-back is that job's to make
        "l2_promote_skipped": str(card.get("promote_skipped") or ""),
    }


def _l2_still_parked(held: "Mapping[str, Any]") -> bool:
    """Did the last look at the tier leave its banks off the card?

    Only a real reading counts.  A server that never had a ledger at all -- not a
    Strata engine, or nobody listening -- parked nothing, so there is nothing to
    wait for and nothing to hand back.  A tier that said ``demoted_l3`` and never
    followed it with ``active`` is a different animal: on the real box that
    silence *is* the promote, and the promote is exactly what a pass that then
    mounts the card is standing on.
    """
    states = [str(state) for state in (held.get("states") or []) if str(state)]
    if not states or states[-1] == L2_STATE_ACTIVE:
        return False
    return str(held.get("outcome") or "") in ("timeout", "probe_failed")


def estimate_bg_vram_mib(
    plan: "Mapping[str, Any] | None" = None,
    *,
    snapshot: "Mapping[str, Any] | None" = None,
    params: Any = None,
    headroom_mib: "float | None" = None,
) -> dict[str, Any]:
    """Size the card the after-hours learner needs, from its own lesson.

    Nothing here is a guess about one architecture: the optimizer the lesson
    asked for, the element count it will step, and the scene it grades are all
    facts the engine already holds, and
    :func:`xmoe_rw.distill_synth.estimate_vram_mib` turns them into
    ``estimated_vram_mib`` / ``target_free_mib``.  The learner then asks the
    tier for exactly that much and no more, so a big model keeps its L2 banks
    when a small fork already fits the room that is free.
    """
    return distill_synth.estimate_vram_mib(
        plan, snapshot=snapshot, params=params, headroom_mib=headroom_mib
    )


#: how full a card a background pass may leave itself, counted from the whole
#: device rather than from its own sizing.  The real box asked for exactly what
#: its sizing said -- 2,702 MiB against 1,647 free -- and died 26 MiB short,
#: because no term in that number described what else was breathing on the card
#: at the same time.  Nine tenths of the device is the line it never crossed.
BG_ROOM_CAP_RATIO = 0.90
#: how far a measured overshoot may inflate the next ask.  The safety factor is
#: learned from a pass whose peak beat its own estimate, and capped, because one
#: unlucky pass must not turn into a permanent claim on the vessel's banks.
BG_ROOM_SAFETY_CEIL = 4.0
#: how much of the tier one lesson may park at once, measured in the decode tax
#: it costs every routed token afterwards.  Parking is not free: the co-processor
#: answers a parked expert several times slower, so a lesson worth minutes must
#: not buy its room with a toll the vessel pays all day.  The tier walk measured
#: this budget at roughly twenty-five banks of the co-processor's bank size.
BG_STRAND_CAP_DEFAULT_MIB = 3200.0
BG_STRAND_CAP_MIB_ENV = "XMOE_RW_BG_STRAND_CAP_MIB"
#: how much host RAM must stay standing after parked banks land in it.  The same
#: floor the engine itself refuses a demote on -- asking past it is a refusal that
#: arrives slower than a plan that never asked.
BG_RAM_FLOOR_DEFAULT_MIB = 2048.0
BG_RAM_FLOOR_MIB_ENV = "XMOE_RW_BG_RAM_FLOOR_MIB"


def _room_mib(value: Any) -> "float | None":
    """A MiB reading that means something, or ``None`` for anything that does not.

    A lease is measured in bytes, so a missing, negative or non-finite reading has
    to stay missing: a plausible zero read as free space is how a pass ends up
    asking the engine for nothing and then dying on the first allocation.
    """
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(number) or number < 0.0:
        return None
    return number


def _env_mib(name: str, default: float) -> float:
    """One MiB tunable read from the environment; a bad reading keeps the default."""
    try:
        value = float(str(os.environ.get(name, "")).strip())
    except (TypeError, ValueError):
        return default
    if not math.isfinite(value) or value < 0.0:
        return default
    return value


def _bank_count(value: Any) -> "int | None":
    """A bank count that means something; ``None`` for anything that does not.

    A tier that publishes no bank size cannot answer how many banks to park, and
    inventing one would turn a host pass into a lease the engine never granted.
    """
    try:
        count = int(value)
    except (TypeError, ValueError):
        return None
    return count if count >= 0 else None


def host_ram_available_mib() -> "float | None":
    """How much host RAM a parked bank may land in, or ``None`` if it will not say.

    ``MemAvailable`` rather than free pages: that is the number the vessel's own
    tier refuses a demote against, and a plan measured against a different one
    would ask for banks the engine is about to say no to.
    """
    try:
        return _room_mib(R.mem_available_mib())
    except Exception:  # pragma: no cover - a reader off Linux answers nothing
        return None


def plan_bg_room_mib(
    estimated_vram_mib: Any,
    *,
    total_mib: Any = None,
    free_mib: Any = None,
    cap_ratio: float = BG_ROOM_CAP_RATIO,
    safety_factor: float = 1.0,
    fallback_target_mib: Any = None,
    bank_mib: Any = None,
    banks_active: Any = None,
    banks_total: Any = None,
    ram_available_mib: Any = None,
    ram_floor_mib: Any = None,
    strand_cap_mib: Any = None,
) -> dict[str, Any]:
    """What free MiB the tier must make so this pass fits inside the cap.

    The sizing alone answers "what will I hold".  This answers the question the
    allocator actually asks -- "will I still fit beside what is already held" --
    by asking for the estimate plus a margin that is a fixed fraction of the
    *device*:

    ``safety_margin_mib = total_mib * (1 - cap_ratio)`` and
    ``target_free_mib = estimated_vram_mib * safety_factor + safety_margin_mib``,
    so "what is used now plus what this pass plans to use" never crosses
    ``cap_ratio`` of the card.  On a 11,776 MiB card at a 0.90 cap the margin is
    1,177.6 MiB, and a pass sized at 2,980 MiB asks for 4,157.6 MiB free.

    Nothing is invented when the driver will not say the totals: the ask falls
    back to the sizing's own ``target_free_mib``, which is what this pass asked
    before it knew the size of the card at all.  ``needs_room`` is the only
    field the lease branches on -- a card that is already roomy never reaches
    ``demote``, and a card that is not gets asked for exactly the room it lacks.

    The tier's side of the same question is answered here too, because a MiB
    figure the engine has to translate back into banks is a figure it can refuse
    for reasons this plan already knows.  ``k_demote`` banks of ``bank_mib`` cover
    the shortfall, the rest of the active banks stay where they are (``k_retain``),
    and the parked ones land in host RAM (``k_park``) unless there is nowhere for
    them (``k_clean``).  ``decision`` is the verdict the lease acts on: ``"run"``
    takes the card as it is, ``"ask"`` borrows exactly the shortfall, and
    ``"refuse"`` stays on the host -- because the toll those banks would cost the
    vessel after the lesson, or the RAM they would land on, is not worth a few
    minutes of learning.  Every figure is a property of the tier's own ledger,
    never of one architecture.
    """
    measured = _room_mib(estimated_vram_mib)
    estimated = measured or 0.0
    ratio = _room_mib(cap_ratio)
    if ratio is None or ratio <= 0.0 or ratio > 1.0:
        ratio = BG_ROOM_CAP_RATIO
    factor = _room_mib(safety_factor)
    if factor is None or factor < 1.0:
        factor = 1.0
    factor = min(factor, BG_ROOM_SAFETY_CEIL)
    total = _room_mib(total_mib)
    free = _room_mib(free_mib)
    if total is None or total <= 0.0:
        basis = "sizing"
        margin = 0.0
        fallback = _room_mib(fallback_target_mib)
        target = fallback if fallback is not None else estimated * factor
    else:
        basis = "cap"
        margin = total * (1.0 - ratio)
        target = estimated * factor + margin
    used = None
    if total is not None and free is not None:
        used = round(max(0.0, total - free), 3)
    shortfall = 0.0 if free is None else max(0.0, target - free)
    needs_room = bool(free is None or free < target)
    decision, reason = ("run", "") if not needs_room else (
        "ask", "the card is short of the room this pass needs")
    sheet = _room_mib(bank_mib)
    active = _bank_count(banks_active)
    if active is None:
        active = _bank_count(banks_total)
    ram = _room_mib(ram_available_mib)
    floor = _env_mib(BG_RAM_FLOOR_MIB_ENV, BG_RAM_FLOOR_DEFAULT_MIB)
    pinned_floor = _room_mib(ram_floor_mib)
    if pinned_floor is not None:
        floor = pinned_floor
    strand = _env_mib(BG_STRAND_CAP_MIB_ENV, BG_STRAND_CAP_DEFAULT_MIB)
    pinned_strand = _room_mib(strand_cap_mib)
    if pinned_strand is not None:
        strand = pinned_strand
    k_demote: "int | None" = None
    k_retain: "int | None" = None
    k_park: "int | None" = None
    k_clean: "int | None" = None
    ram_after: "float | None" = None
    if sheet is not None and sheet > 0.0 and active is not None and free is not None:
        wanted = 0 if not needs_room else int(math.ceil(shortfall / sheet))
        k_demote = min(max(0, wanted), int(active))
        k_retain = max(0, int(active) - k_demote)
        if ram is None:
            # a host that will not say what it holds is not refused: the engine is
            # the one that answers 503 when its floor is spent, and it answers
            # faster than a plan that guessed wrong
            k_park = k_demote
            k_clean = 0
        else:
            spare = max(0.0, ram - floor)
            k_park = min(k_demote, int(spare // sheet))
            k_clean = k_demote - k_park
            ram_after = round(ram - (k_park * sheet), 3)
        parked = k_demote * sheet
        if needs_room and k_demote <= 0:
            decision, reason = "refuse", (
                "every bank is already parked and the card is still short")
        elif parked > strand:
            decision, reason = "refuse", (
                f"parking {k_demote} bank(s) costs {round(parked, 3)} MiB of the "
                f"tier at once, past the {round(strand, 3)} MiB of decode headroom "
                "this lesson is worth"
            )
        elif k_clean > 0:
            decision, reason = "refuse", (
                f"{k_clean} bank(s) have nowhere to land in host RAM, so they would "
                f"be dropped rather than lent ({round(ram or 0.0, 3)} MiB available, "
                f"{round(floor, 3)} MiB must stay standing)"
            )
        elif needs_room:
            decision, reason = "ask", (
                f"{k_demote} cold bank(s) cover the {round(shortfall, 3)} MiB gap")
    return {
        "ok": True,
        "basis": basis,
        "cap_ratio": round(ratio, 6),
        "total_mib": None if total is None else round(total, 3),
        "free_mib": None if free is None else round(free, 3),
        "used_mib": used,
        "safety_margin_mib": round(margin, 3),
        "safety_factor": round(factor, 6),
        "estimated_vram_mib": None if measured is None else round(measured, 3),
        "target_free_mib": round(target, 3),
        "needs_room": needs_room,
        "shortfall_mib": round(shortfall, 3),
        "bank_mib": None if sheet is None else round(sheet, 3),
        "banks_active": active,
        "banks_total": _bank_count(banks_total),
        "k_demote": k_demote,
        "k_retain": k_retain,
        "k_park": k_park,
        "k_clean": k_clean,
        "strand_cap_mib": round(strand, 3),
        "ram_available_mib": None if ram is None else round(ram, 3),
        "ram_floor_mib": round(floor, 3),
        "ram_after_mib": ram_after,
        "decision": decision,
        "reason": reason,
    }


def _card_row(value: Any, device: str) -> Any:
    """A remembered tensor, moved onto ``device`` in the learner's layout."""
    if not isinstance(value, torch.Tensor):
        return value
    return value.detach().to(device=device, dtype=LEARNER_HOST_DTYPE)


def _card_pair(pair: ScenePair, device: str) -> ScenePair:
    """One teacher pair rebuilt on the card, provenance kept.

    ``bank.condition`` follows the bank's own plane, but ``cond`` and ``pooled``
    are read straight out of the pair -- leaving them on the host makes the step
    die on a device mismatch, so the whole pair rides along.
    """
    return ScenePair(
        tap=_card_row(pair.tap, device),
        cond=_card_row(pair.cond, device),
        pooled=_card_row(pair.pooled, device),
        h_post=_card_row(pair.h_post, device),
        source=str(pair.source),
        prompt=str(pair.prompt or ""),
    )


#: how long stage A-2 waits for a still-running stage A-1 thread
JOIN_TIMEOUT_S = 60.0


def _blank_bg_row() -> dict[str, Any]:
    """A fresh progress row for the learner that runs behind the render."""
    return {
        "state": "idle",
        "running": False,
        "steps": 0,
        "chunks": 0,
        "reason": "",
        "elapsed_sec": 0.0,
        "recipe_sec": 0.0,
        # how much of this pass the self-written lesson actually taught, and how
        # often it had to step aside -- zero until a lesson is in play
        "recipe_loss_steps": 0,
        "recipe_loss_faults": 0,
        "eval_cos": None,
        "eval_cos_pooled": None,
        # where this pass taught and what the card was asked to make room for.
        # ``estimated_vram_mib`` / ``target_free_mib`` come from the lesson's own
        # plan, ``gpu_*`` from the driver, and the ``l2_*`` pair from the engine:
        # a lease that is taken must be reported as returned, every exit path.
        "device": "",
        "estimated_vram_mib": None,
        "target_free_mib": None,
        "gpu_free_before_mib": None,
        "gpu_free_after_mib": None,
        "gpu_peak_mib": None,
        "l2_demote_requested": False,
        "l2_banks_demoted": 0,
        "l2_promoted_after": False,
        "device_fallback_reason": "",
        # how many banks the 90% cap plan wanted, and which way it decided; the
        # progress row reports these so a lease can be read off without the log
        "k_demote": None,
        "room_decision": "",
        "fork_id": "",
        "gated": False,
        # how this walk decided it was finished, and what it shipped when it did.
        # ``anytime`` walks stop at a clock or an arriving draw and hand over the
        # best weights they ever scored, which is why the best pair and the reason
        # for stopping are reported even when the bar was never cleared.
        "graduation_mode": "",
        "applied_from_first": False,
        "encoder_skipped": False,
        "cutoff_reason": "",
        "best_cos_at_cutoff": None,
        "best_pooled_at_cutoff": None,
        "train_elapsed_s": None,
        "gated_anytime": False,
    }


# --------------------------------------------------------------------------- #
# the session
# --------------------------------------------------------------------------- #
class JitSynthesisSession:
    """One drawing turn: pre-evolve during the think, finish, then draw.

    The stages are separate calls because the mother-vessel LLM drives them
    from its own timeline::

        s = JitSynthesisSession(cfg)
        s.start_pre_evolve(h_pre, user_prompt)   # returns at once, A-1 runs
        answer = llm.think(...)                  # the vessel is talking
        s.finish_evolve(h_post, final_prompt)    # lands A-2, drops CLIP
        s.render(out_png="scene.png")            # CLIP-free UNet + VAE

    ``start_pre_evolve`` decides the mode from the replay buffer first; a
    ``direct_clip_free`` verdict never opens the teacher at all, so phase A
    costs nothing.  Everything else is guarded by :class:`JitGuard`, which
    restores weights *and* Adam optimizer moments whenever a step regresses.
    """

    def __init__(
        self,
        config: JitSynthesisConfig | Mapping[str, Any] | None = None,
        *,
        bank: ColdExpertCloneBank | None = None,
        replay: JitReplayBuffer | None = None,
        teacher_factory: Callable[[], Any] | None = None,
        unet_loader: Callable[..., Any] | None = None,
        vae_loader: Callable[..., Any] | None = None,
        adapter_llm_fn: Callable[[Sequence[Mapping[str, str]]], str] | None = None,
        distill_llm_fn: Callable[[Sequence[Mapping[str, str]]], str] | None = None,
        progress_sink: Callable[[Mapping[str, Any]], Any] | None = None,
    ) -> None:
        base = (
            config
            if isinstance(config, JitSynthesisConfig)
            else JitSynthesisConfig.from_mapping(config)
        )
        self.config = base.resolved()
        cfg = self.config
        self.notes: list[str] = []
        self.state_dir = Path(cfg.rw_state_dir) if str(cfg.rw_state_dir or "").strip() else None
        self.bank_path = self.state_dir / R_STATE_FILENAME if self.state_dir is not None else None
        self.replay_path = (
            self.state_dir / REPLAY_STATE_FILENAME if self.state_dir is not None else None
        )
        self.unet_loader = unet_loader
        self.vae_loader = vae_loader
        self._teacher_factory = teacher_factory or (
            lambda: build_teacher(
                cfg.teacher,
                checkpoint=cfg.checkpoint,
                config=cfg,
                **cfg.teacher_kwargs_resolved(),
            )
        )
        #: one resolved device for the whole turn.  ``"auto"`` is a *request*, and
        #: handing it straight to ``torch.device()`` -- or to a loader -- is how a
        #: stage B draw ends up half on the card and half nowhere.
        self.device = resolve_device(cfg.device)
        self.core_dtype, self.core_dtype_selection = R.resolve_core_dtype(
            self.device, cfg.dtype
        )
        #: whether this turn's clone came off the SSD rather than out of a
        #: generator.  A ``direct_clip_free`` draw has no teacher to catch it, so
        #: it is the one mode that must never start from a blank bank -- and the
        #: 07:52 box proved a blank bank really did answer for one, twice, with
        #: byte-identical pictures.  Opening the bank is what decides this, so
        #: the flag has to exist before that call rather than be reset after it.
        self._bank_remembered = False
        #: whether the cold slot set this turn moved the saved bank onto new
        #: experts.  A rename keeps every learned weight -- the rows are addressed
        #: by slot index -- but it says nothing at all about whether the new
        #: routing answers the same question, and the 07:20 box retargeted seven
        #: of eight slots and then drew three chapters with no teacher to notice.
        self._bank_retargeted = False
        #: the ``gated_active`` forks this turn lifted its clone from.  A
        #  graduation is a promise, and the only thing that can prove the promise
        #  still stands is a later turn that opened the teacher and measured.  The
        #  11:41 box did exactly that -- F00002 came back at ``delta_cos_cond``
        #  -0.121185 and ``delta_rel_mse_cond`` 172.508 -- and then kept its word
        #  anyway, so the chapters behind it went on skipping CLIP on a bridge that
        #  was answering a different question.  Tracking which graduated forks a
        #  turn actually drew through is what lets the next measurement take the
        #  word back off them.
        self._gated_adopted_forks: list[str] = []
        #: progressive mode's carry-on bag: the fork, the cold slot set and the
        #: scenes a chapter cycle has to hand from one session to the next.  The
        #  cycle builds a fresh session per chapter (the worker rebuilds it on
        #  every ``pre_evolve`` line), so nothing that lives only in RAM survives
        #  from chapter one to the last re-draw -- these fields are loaded from
        #  :data:`PROGRESSIVE_PIN_FILENAME` and written back at every persist.
        self._progressive_fork_id = ""
        self._progressive_pinned = False
        self._progressive_scenes: list[dict[str, Any]] = []
        #: what a chapter's own ``cold_experts`` asked for versus the pinned set,
        #: so the row can say out loud that the request was re-aimed (and never
        #: quietly trains a different eight experts than the bank was taught on).
        self._progressive_slot_rewrite: dict[str, Any] = {}
        self._post_chapter_row: dict[str, Any] = {}
        #: the Adam and guard the after-chapters walk owns across its chunks, kept
        #: beside the other two so :meth:`_retire_to_host` finds and releases them.
        self.guard_post: "JitGuard | None" = None
        if cfg.progressive_rerender_choice():
            # Read before the bank opens on purpose: ``_open_bank`` builds its
            # slots from ``cfg.cold_experts``, so a set that has to stay fixed
            # from chapter one has to be in the config before the first clone is
            # named.  A retarget mid-cycle is what moved 7 of 8 slots under a
            # taught bridge and shipped three chapters of fog.
            self._apply_progressive_pin()
        #: one bank, one plane.  A bank handed in by a caller sits wherever its
        #: owner parked it, while every tensor this turn produces is asked for by
        #: ``_plane()`` -- so an injected bank is pulled onto the resolved device
        #: here instead of being left to meet a card-resident tap in the middle of
        #: a distill step.
        self.bank = bank if bank is not None else self._open_bank()
        self.bank = self.bank.to(self.device, self.core_dtype)
        self.replay = replay if replay is not None else self._open_replay()
        #: the learning-fork ledger.  A fork's parent goes back to the L1 cache
        #: cycle and keeps swapping there; the child lives here, off the inference
        #: cache entirely, and is trained, gated and pruned on its own schedule.
        self.pool = self._open_pool()
        self.fork_id = ""
        self.warm_from = ""
        # what the seed pass cost and how many pairs it landed, and whether the
        # default encoder was named into the turn at all
        self.seed_sec = 0.0
        self.seed_pairs = 0
        self._default_encoder_forced = False
        self.fork_sim: float | None = None
        #: what decided this turn's mode: the replay buffer, or a graduated fork
        self.decision_source = "replay"
        self.guard_bg: JitGuard | None = None

        self.stage = STAGE_NEW
        self.mode = ""
        self.decision: JitDecision | None = None
        self.h_pre: torch.Tensor | None = None
        self.h_post: torch.Tensor | None = None
        #: how the prefill tap arrived ([N] / [1,N] / [T,N] / [B,T,N]), before batching
        self.tap_provenance: dict[str, Any] = {}
        self.prompt = ""
        self.negative_prompt = ""
        self.train_slots: list[int] = []
        self.train_keys: list[str] = []
        self.primary = 0
        self.teacher: Any = None
        self.teacher_backend = ""
        self.teacher_target: tuple[torch.Tensor, torch.Tensor] | None = None
        self.loss_curve: list[dict[str, Any]] = []
        self.guard_a1: JitGuard | None = None
        self.guard_a2: JitGuard | None = None
        self.clip_loaded = False
        self.clip_skipped = False
        self.clip_tensors_read = 0
        self.n_clip_in_checkpoint = 0
        self.eval_cos: float | None = None
        self.eval_cos_pooled: float | None = None
        self.teacher_blend = 1.0
        #: why that blend is what it is: curve target, quality floor, governing cosine
        self.blend_gate: dict[str, Any] = {}
        #: the unconditional branch, encoded by the real teacher while it was still up
        self.neg_target: tuple[torch.Tensor, torch.Tensor] | None = None
        #: what the encoder itself answers for ``""`` -- the component every prompt
        #: shares, and the only thing a CLIP-free turn can push *away* from.  A
        #: block of zeros there does not push away nothing; it pushes away the
        #: scene, and every chapter then draws the same fixed line art.
        self.empty_baseline: "tuple[torch.Tensor, torch.Tensor] | None" = None
        #: how that answer arrived: ``""`` / ``"teacher"`` / ``"disk"``
        self.empty_baseline_source = ""
        #: what the two-tap probe said about it, as bare numbers
        self.empty_baseline_probe: dict[str, Any] = {}
        #: plane copies of the baseline, keyed by ``"<device>|<dtype>"``
        self._empty_baseline_plane: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
        #: the scenes the closed form was last solved from, so the background
        #: walk does not re-solve the same ridge at every chunk edge and hand
        #: the loss curve a free win each time
        self._cond_bridge_prime: dict[str, str] = {}
        #: what the last closed-form solve answered, as bare numbers
        self._cond_bridge_solve: dict[str, Any] = {}
        #: what the last held-out scoring said about this state's closed form, as
        #: bare numbers.  Empty until a graduation is judged, and the reason a
        #: ``gated_active`` claim in the fork ledger is no longer just the number
        #: the solve read back off its own rows.
        self._generalisation_report: dict[str, Any] = {}
        #: which branch the last stage B draw actually subtracted
        self.uncond_source = ""
        #: the empty-condition difference of the last probe that could measure one
        self.eval_delta_cos: float | None = None
        self.eval_delta_cos_pooled: float | None = None
        self.eval_delta_rel_mse_cond: float | None = None
        #: completed turns at open, i.e. which row of the CLIP-decay curve this draw is
        self.turn_index = int(self.replay.turns)
        self.stage_a1_steps = 0
        self.stage_a1_sec = 0.0
        #: steps already banked toward ``stage_a1_steps`` by finished chunks, so
        #: the counter a worker polls keeps climbing across chunk edges
        self._a1_step_base = 0
        #: the best-scoring chunk edge this stage has measured, host-side
        self._a1_best: dict[str, Any] = {}
        #: whether the tail of stage A-1 was worse than its own best chunk
        self.stage_a1_rolled_back = False
        #: whether the lesson term ran away inside stage A-1
        self._a1_diverged = False
        self.stage_a2_steps = 0
        self.stage_a2_sec = 0.0
        self.stage_b_sec = 0.0
        self.think_window_sec = 0.0
        self.persisted: dict[str, Any] = {}
        self.png: dict[str, Any] | None = None
        self.render_row: dict[str, Any] | None = None
        self._pre_pairs: list[ScenePair] = []
        self._thread: threading.Thread | None = None
        self._threaded = False
        self._a1_open = 0.0
        self._a1_steps = 0
        self._a1_error = ""
        self._cancel = threading.Event()
        self._think_done = threading.Event()
        self._lock = threading.RLock()
        self._bg_thread: threading.Thread | None = None
        self._bg_pairs: list[ScenePair] = []
        self._bg_yield = threading.Event()
        self._bg_stop = threading.Event()
        self._bg_row: dict[str, Any] = _blank_bg_row()
        #: the card this pass is teaching on and the tier room it borrowed, if any
        self._bg_card: dict[str, Any] = _blank_card()
        #: how much a measured peak overshot its own sizing on the last pass.  The
        #: cap plan multiplies the next estimate by this, capped at
        #: :data:`BG_ROOM_SAFETY_CEIL`, so a card that was underestimated once is
        #: asked for the room it actually took -- and no further.
        self._bg_room_safety = 1.0
        #: the optimizer and guard of the pass currently on the card.  A lease may
        #: only be handed back once these have let go of their CUDA blocks, so the
        #: cleanup needs them even when the failure arrived inside a chunk.
        self._bg_optimizer: Any = None
        self._bg_guard: Any = None
        #: a lesson synthesized while the picture was still being drawn, if any.
        #: The background pass adopts it rather than paying for the same call twice.
        self._recipe_pre: "dict[str, Any] | None" = None
        self._adapter_llm_fn = adapter_llm_fn
        self._adapter: adapter_synth.AdapterHandle | None = None
        self._adapter_solved = False
        self._adapter_retried = False
        self._adapter_row: dict[str, Any] = {}
        self._distill_llm_fn = distill_llm_fn
        self._recipe: distill_synth.RecipeHandle | None = None
        self._recipe_solved = False
        #: the draft-behind-the-draw thread and the learner both reach
        #: ``resolve_recipe``; this lock is what keeps that a single solve, since
        #: the memo flag only goes up once a grading pass has actually finished
        self._recipe_lock = threading.Lock()
        self._recipe_row: dict[str, Any] = {}
        self._recipe_snapshot: dict[str, Any] = {}
        #: how many CLIP terms the self-written lesson actually scored, the faults
        #: that made it step aside, and the counters as they stood when the current
        #: background pass began -- the progress rows report from these
        self._recipe_loss_steps = 0
        self._recipe_loss_faults: list[str] = []
        self._lesson_dropped: "distill_synth.RecipeHandle | None" = None
        self._bg_lesson_baseline: tuple[int, int] = (0, 0)
        #: the lesson whose backward pass is under watch, and how many steps in a
        #: row its gradients have poisoned.  A page is watched one step at a time
        #: because a fresh page -- the one a revision hands over -- deserves its own
        #: window, so the count restarts the moment the handle changes.
        self._lesson_watched: "distill_synth.RecipeHandle | None" = None
        #: why this turn stepped over the lesson's requested head start, once.
        #: An alignment is a starting position, and a bank that arrived already
        #: taught is not at a starting position -- see :meth:`_recipe_align`.
        self._align_skipped = ""
        self._lesson_grad_refusals = 0
        self._header_summary: dict[str, Any] | None = None
        #: the experts this turn watched the router fire, and the policy that
        #: decided which of them a fork may be grown from
        self.warm_experts: list[Any] = []
        self.fork_policy = ""
        #: a listener for stage transitions.  The worker forwards these onto its
        #: NDJSON channel as ``{"event": "progress", ...}``, which is how a seed
        #: being taken shows up while the mother vessel is still thinking.  A
        #: sink that raises is noticed once and dropped: telemetry may describe a
        #: failure, it may never cause one.
        self._progress_sink = progress_sink
        #: one clock for the whole turn, so the log line and the paper trail agree
        #: about how far into the turn any given event was written
        self._turn_clock = time.perf_counter()
        self._trace = self._open_trace()
        #: the best weights a walk ever scored, copied to the host the moment they
        #: beat their own record -- an anytime cutoff ships from these without
        #: touching the card again, and a walk that never improved ships nothing
        self._bg_best: dict[str, Any] = {}
        #: whether the last background walk was caught diverging.  A walk that
        #: blew its own loss may get its snapshot back, but it may not graduate on
        #: the in-sample cosine that blow-up left behind, and the flag has to
        #: outlive the loop so ``_graduate_fork`` can see it from either caller.
        self._bg_diverged = False
        #: a measured empty-condition difference that has not reached the
        #: ledger file yet -- a background chunk teaches, and the next process
        #: has to be able to read what it learned
        self._delta_ledger_dirty = False
        #: whether this turn shipped its very first picture from the expert, the
        #: reason the teaching stopped, and the host-side retrieval numbers
        self._apply_row: dict[str, Any] = {}
        self._cutoff_reason = ""
        self._eval_row: dict[str, Any] | None = None

    # ------------------------------------------------------------------ plumbing
    def _note(self, text: str) -> None:
        if text and text not in self.notes:
            self.notes.append(text)

    def _open_trace(self) -> eval_trace.EvalTracer | None:
        """Open this turn's paper trail, or ``None`` when there is no state dir."""
        if self.state_dir is None:
            return None
        try:
            return eval_trace.EvalTracer(self.state_dir)
        except Exception:  # pragma: no cover - a paper trail never breaks a run
            return None

    def _elapsed_s(self) -> float:
        """Seconds since this session opened, to the microsecond."""
        return max(0.0, round(time.perf_counter() - self._turn_clock, 6))

    def _progress(
        self,
        phase: str,
        event: str,
        *,
        fields: "Mapping[str, Any] | None" = None,
        **extra: Any,
    ) -> dict[str, Any]:
        """Announce one transition three ways, and never fail for it.

        A stage boundary is the only thing an operator can watch while a turn is
        in flight, so it goes out as one flat stderr line, one ``progress`` row on
        the worker's NDJSON channel, and one line of ``eval_trace.jsonl``.  The
        payload passes through :func:`xmoe_rw.eval_trace.sanitize_row` first: a
        path, a prompt, or a non-ASCII blob is dropped there rather than printed,
        which is what keeps the paper trail publishable.  Nothing here raises --
        a dead sink or a read-only state dir costs the announcement, not the
        picture.
        """
        given = dict(fields or {})
        given.update(extra)
        clean, _dropped = eval_trace.sanitize_row(given)
        row: dict[str, Any] = {
            "event": "progress",
            "phase": str(phase or "")[:32],
            "kind": str(event or "")[:32],
            "elapsed_s": self._elapsed_s(),
        }
        row.update(clean)
        try:
            sys.stderr.write(_progress_line(row) + "\n")
            sys.stderr.flush()
        except Exception:  # pragma: no cover - a closed stderr must not stop a run
            pass
        sink = self._progress_sink
        if sink is not None:
            try:
                sink(dict(row))
            except Exception:  # pragma: no cover - the channel is not the lesson
                self._note("progress sink failed; telemetry continued on stderr")
        if self._trace is not None:
            try:
                self._trace.event(str(event or phase or "event"), row)
            except Exception:  # pragma: no cover - paper never breaks a run
                pass
        return row

    # ------------------------------------------- progressive schedule machinery
    @property
    def progressive(self) -> bool:
        """Whether this session runs the progressive schedule.

        One call, one answer, read from the resolved config, so every part that
        has to agree -- the pin, the blend, the re-draw list, the after-chapters
        walk -- sees the same decision an operator made in a field or in
        :data:`PROGRESSIVE_RERENDER_ENV`.  Off is not a degraded mode: off is the
        old mode, one graduation per chapter, one blend, one picture.
        """
        return bool(self.config.progressive_rerender_choice())

    def _progressive_pin_path(self) -> "Path | None":
        """Where the pinned fork, slot set and scenes live, or ``None``.

        The mother-vessel cycle builds a fresh session for every chapter, so a
        fork and a cold slot set that must not move between chapters cannot live
        in RAM: they sit beside the bank, in one small JSON file.
        """
        if self.state_dir is None:
            return None
        return self.state_dir / PROGRESSIVE_PIN_FILENAME

    def _read_progressive_pin(self) -> "dict[str, Any]":
        """The pin as a dict; anything unreadable degrades to "no pin"."""
        path = self._progressive_pin_path()
        if path is None or not Path(path).exists():
            return {}
        try:
            raw = json.loads(Path(path).read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            self._note(
                f"the progressive pin was unreadable and was ignored: "
                f"{type(exc).__name__}: {exc}"
            )
            return {}
        if not isinstance(raw, dict):
            self._note(
                f"the progressive pin is a {type(raw).__name__}, not an object; "
                "ignoring it"
            )
            return {}
        return raw

    @staticmethod
    def _pin_slot_key(raw: Any) -> str:
        """One canonical ``L<layer>/E<expert>`` name, or "" when it cannot be read.

        The same slot reaches a chapter cycle in two spellings: the engine names
        what it fired as ``L0/E86``, while a pin or a hand-written config carries
        ``[0, 86]``.  Comparing those as strings said "different sets" and let the
        request's own names through to a bank cloned for the pin, which is the
        ``ColdCloneError: slot L0/E86 is not cloned by this bank`` that killed
        chapters two, three and four of the 19:41 box.  One reader, one spelling.
        """
        try:
            return ColdSlot.from_any(raw).key
        except (ColdCloneError, TypeError, ValueError):
            return ""

    def _pin_slot_keys(self, rows: Any) -> list[str]:
        """Canonical, de-duplicated slot names from any spelling of any length.

        An entry nothing can read is dropped with a note: a pin that names one
        impossible expert still keeps the seven it can, rather than losing the
        fixed set -- and with it the fork -- for the whole story.
        """
        keys: list[str] = []
        seen: set[str] = set()
        for entry in list(rows or ()):
            key = self._pin_slot_key(entry)
            if not key:
                self._note(f"progressive pin: {entry!r} is not a cold slot, dropping it")
                continue
            if key in seen:
                continue
            seen.add(key)
            keys.append(key)
        return keys

    def _apply_progressive_pin(self) -> "dict[str, Any]":
        """Restore the pinned slot set, fork and scenes before the bank opens.

        Called once from ``__init__``, ahead of :meth:`_open_bank`: that ordering
        is the whole point.  A chapter cycle that let each chapter keep whatever
        experts tonight's prefill happened to fire moved 7 of 8 slots under a
        bridge taught on the previous set, then wrote the retargeted answer over
        the learned file, and the chapter after that read matching slot names and
        skipped CLIP on weights nobody had measured.  Pinning makes "the same
        fork on the same experts, every chapter" a fact instead of a hope.
        """
        row: "dict[str, Any]" = {
            "applied": False,
            "slots": 0,
            "scenes": 0,
            "fork_id": "",
        }
        raw = self._read_progressive_pin()
        if not raw:
            return row
        scenes = raw.get("scenes")
        if isinstance(scenes, list):
            for scene in scenes:
                if isinstance(scene, dict) and str(scene.get("tag") or "").strip():
                    self._progressive_scenes.append(dict(scene))
        row["scenes"] = len(self._progressive_scenes)
        fork_id = str(raw.get("fork_id") or "").strip()
        if fork_id:
            self._progressive_fork_id = fork_id
            row["fork_id"] = fork_id
        slots = raw.get("cold_experts")
        if isinstance(slots, list):
            pinned = self._pin_slot_keys(slots)
            if pinned:
                self.config.cold_experts = tuple(pinned)
                self._progressive_pinned = True
                row["applied"] = True
                row["slots"] = len(pinned)
                shown = ", ".join(pinned[:3])
                if len(pinned) > 3:
                    shown = f"{shown}, ... ({len(pinned)} total)"
                self._note(
                    "progressive mode: every chapter keeps the cold slots at "
                    f"{shown} and continues fork {fork_id or '(unbound)'}"
                )
        return row

    def _write_progressive_pin(self) -> "dict[str, Any]":
        """Atomically rewrite the pin: temp file, then ``os.replace``.

        A re-draw list written by a torn process is a chapter cycle that fails at
        chapter four, so the write is one rename.  Nothing here may raise: a pin
        that cannot be written costs the run its re-draws, never its picture.
        """
        row: "dict[str, Any]" = {
            "written": False,
            "scenes": len(self._progressive_scenes),
            "path": "",
        }
        path = self._progressive_pin_path()
        if path is None:
            row["reason"] = "no rw_state_dir to pin into"
            return row
        slots = self._pin_slot_keys(self.train_keys)
        if not slots:
            slots = self._pin_slot_keys(tuple(self.config.cold_experts or ()))
        pinned = str(self._progressive_fork_id or "")
        if pinned and pinned != str(self.fork_id or "") and self._pool_ready():
            if self.pool.get(pinned) is None:
                # A fork that left the pool cannot be the walk any more.  The one
                # this session is standing on takes the pin over, so the rest of
                # the book keeps one fork instead of chasing a ghost and growing a
                # new child every chapter.
                self._note(
                    f"pinned fork {pinned} has left the pool: the walk now follows "
                    f"fork {self.fork_id or '(none)'}"
                )
                self._progressive_fork_id = str(self.fork_id or "")
                pinned = self._progressive_fork_id
        payload = {
            "cold_experts": slots,
            "fork_id": pinned or str(self.fork_id or ""),
            "turn": int(self.turn_index),
            "scenes": [dict(scene) for scene in self._progressive_scenes],
        }
        try:
            Path(path).parent.mkdir(parents=True, exist_ok=True)
            temp = Path(f"{path}.tmp")
            temp.write_text(
                json.dumps(payload, ensure_ascii=True, sort_keys=True),
                encoding="utf-8",
            )
            os.replace(temp, path)
            row["written"] = True
            row["path"] = Path(path).name
        except OSError as exc:
            self._note(f"the progressive pin could not be written: {exc}")
            row["reason"] = str(exc)
        return row

    def _resume_progressive_fork(self) -> "dict[str, Any]":
        """Put the pinned fork back on the bank, in every chapter of the run.

        The mother vessel builds a fresh session per chapter, and a fresh session
        otherwise picks its fork by nearest neighbour.  With a pinned slot set that
        lookup usually lands on the right fork anyway -- "usually" is what let a
        retarget walk in at the 11:41 box.  Asking for the pinned id by name makes
        it a fact, and a pin whose fork has left the pool degrades to the ordinary
        lookup rather than losing the chapter.
        """
        row: "dict[str, Any]" = {"resumed": False, "fork_id": "", "reason": ""}
        fork_id = str(self._progressive_fork_id or "")
        row["fork_id"] = fork_id
        if not fork_id:
            row["reason"] = "no fork is pinned yet"
            return row
        if str(self.fork_id or "") == fork_id:
            row.update({"resumed": True, "reason": "already standing"})
            return row
        if not self._pool_ready():
            row["reason"] = "the fork pool is not open in this session"
            return row
        try:
            record = self.pool.get(fork_id)
        except (L2ForkPoolError, TypeError, ValueError) as exc:
            row["reason"] = f"fork {fork_id} unreadable: {type(exc).__name__}: {exc}"
            self._note(
                f"progressive mode could not reopen fork {fork_id}: this session keeps "
                "the weights it already holds"
            )
            return row
        if record is None:
            row["reason"] = f"fork {fork_id} is not in this pool"
            self._note(
                f"progressive mode lost fork {fork_id} from the pool: the chapter "
                "continues from the saved bank instead"
            )
            return row
        counts = self._adopt_fork(record, quiet=True)
        row["resumed"] = bool(str(self.fork_id or "") == fork_id)
        row["loaded"] = {str(key): int(value or 0) for key, value in dict(counts).items()}
        row["reason"] = (
            "the pinned fork is back on the bank"
            if row["resumed"]
            else f"fork {fork_id} carries no weights to resume"
        )
        return row

    def _aim_cold_experts_at_pin(self, cold_experts: Any) -> "list[Any] | Any":
        """Re-aim a chapter's own fired experts at the pinned slot set, or change nothing.

        Pinning the bank is only half of a fixed walk.  Every chapter hands over
        the experts its own prefill happened to fire, and a standing worker hands
        those straight to ``bank.slots_for`` -- which knows exactly the eight clones
        the pin named and answers "slot L0/E86 is not cloned by this bank" for the
        nine the engine fired tonight.  The 19:41 box lost chapters two, three and
        four that way, and with them every re-draw.  Asked before the train slots
        are resolved, this covers ``pre_evolve``, ``finalize_and_render``, a fresh
        ``oneshot``, ``rerender_chapters`` and the after-chapters walk alike,
        because all five resolve their slots here.

        A walk that is not progressive, a session nobody pinned, and a chapter that
        asked for the pinned set anyway are all untouched, byte for byte.
        """
        if not (self.progressive and self._progressive_pinned):
            return cold_experts
        pinned = self._pin_slot_keys(tuple(self.config.cold_experts or ()))
        if not pinned:
            return cold_experts
        asked = self._pin_slot_keys(list(cold_experts or ()))
        if not asked or asked == pinned:
            return cold_experts
        self._progressive_slot_rewrite = {
            "asked": asked,
            "used": pinned,
            "reason": "progressive mode keeps one slot set from the first chapter "
                      "to the last re-draw",
        }
        self._note(
            "progressive mode: this chapter fired %s; the walk keeps its pinned "
            "slots %s, so the trained bank and fork stay intact"
            % (", ".join(asked[:3]) + ("" if len(asked) <= 3 else ", ..."),
               ", ".join(pinned[:3]) + ("" if len(pinned) <= 3 else ", ..."))
        )
        return list(pinned)

    def progressive_scenes(self) -> "list[dict[str, Any]]":
        """Every chapter this run can draw again, oldest first.

        The vessel asks for re-draws by tag, so it needs the list the session is
        holding -- including the tap each scene was drawn from, which is the only
        way a later chapter can be re-drawn without the vessel keeping every
        prefill activation of the run alive itself.
        """
        return [dict(scene) for scene in self._progressive_scenes]

    def progressive_status(self) -> "dict[str, Any]":
        """The progressive schedule as one JSON-ready row, for the vessel."""
        return self._progressive_row()

    def remember_progressive_scene(
        self,
        tag: str,
        *,
        prompt: str = "",
        hidden_pre_path: str = "",
        seed: "int | None" = None,
        width: "int | None" = None,
        height: "int | None" = None,
        steps: "int | None" = None,
        cfg_scale: "float | None" = None,
    ) -> "dict[str, Any]":
        """Book one chapter's tap, prompt and draw settings for later re-draws.

        Progressive mode ships each chapter at its deadline and then ships it
        again from newer weights as each later chapter arrives -- 1 picture, then
        2, then 3, then 4.  A re-draw has to reproduce the chapter exactly: the
        same prefill tap, the same prompt, the same seed and size, and only the
        weights allowed to differ.  Off, this records nothing at all.
        """
        row: "dict[str, Any]" = {
            "remembered": False,
            "scenes": len(self._progressive_scenes),
            "tag": str(tag or ""),
        }
        if not self.progressive:
            row["reason"] = "progressive_rerender is off; nothing is re-drawn"
            return row
        name = str(tag or "").strip()
        if not name:
            row["reason"] = "a re-draw scene needs a tag"
            return row
        tap = str(hidden_pre_path or "").strip()
        if not tap:
            row["reason"] = (
                f"scene {name!r} needs its prefill tap on disk to be re-drawable"
            )
            return row
        scene: "dict[str, Any]" = {
            "tag": name,
            "prompt": str(prompt or ""),
            "hidden_pre_path": tap,
        }
        for knob, value in (
            ("seed", seed),
            ("width", width),
            ("height", height),
            ("steps", steps),
        ):
            if value is not None:
                try:
                    scene[knob] = int(value)
                except (TypeError, ValueError):
                    self._note(f"scene {name!r} ignored a non-integer {knob}")
        if cfg_scale is not None:
            try:
                scene["cfg_scale"] = float(cfg_scale)
            except (TypeError, ValueError):
                self._note(f"scene {name!r} ignored a non-numeric cfg_scale")
        for index, existing in enumerate(self._progressive_scenes):
            if str(existing.get("tag") or "") == name:
                self._progressive_scenes[index] = scene
                break
        else:
            self._progressive_scenes.append(scene)
        if len(self._progressive_scenes) > int(PROGRESSIVE_SCENE_LIMIT):
            self._progressive_scenes = self._progressive_scenes[
                -int(PROGRESSIVE_SCENE_LIMIT):
            ]
        self._write_progressive_pin()
        row["remembered"] = True
        row["scenes"] = len(self._progressive_scenes)
        return row

    def _progressive_pairs(self) -> "list[ScenePair]":
        """Every distinct scene this run has taught on, newest first.

        :meth:`_generalisation_rows` already de-duplicates by the sentence the
        teacher was asked and puts this turn's lessons before the ledger's, which
        is exactly the scene set a progressive bar should be measured on; the only
        thing it needs is a ceiling that does not clip the run.
        """
        room = max(
            3,
            len(self._bg_pairs) + len(self._pre_pairs) + len(self.replay.all()),
        )
        return list(self._generalisation_rows(room))

    def _progressive_score(
        self,
        pairs: "Sequence[ScenePair]",
        *,
        ceiling: "float | None" = None,
        target: "float | None" = None,
    ) -> "dict[str, Any]":
        """One bar for the whole scene set, read through the drawing path.

        Every scene is probed on its own and the six readings averaged, but the
        verdict is the *smallest* cosine in the set rather than the prettiest: the
        box that shipped three chapters of fog was carried by an in-sample
        ``cos_cond`` of 0.9994 while its ``cos_pooled`` sat at -0.166, and the
        relative error was 61.  So all four cosines have to clear the bar, and a
        bridge that answers two hundred times off in length -- the shape of every
        blown-out picture this pipeline has produced -- has not answered at all.
        """
        cfg = self.config
        wanted = float(cfg.final_target_score_choice() if target is None else target)
        limit = float(
            cfg.post_chapter_rel_mse_ceiling_choice() if ceiling is None else ceiling
        )
        keys = (
            "loss",
            "cos_cond",
            "cos_pooled",
            "delta_cos_cond",
            "delta_cos_pooled",
            "delta_rel_mse_cond",
        )
        sums = {key: 0.0 for key in keys}
        seen = {key: 0 for key in keys}
        for pair in pairs:
            probe = self._probe_from_pairs([pair])
            for key in keys:
                value = probe.get(key)
                if value is None:
                    continue
                try:
                    number = float(value)
                except (TypeError, ValueError):  # pragma: no cover - a probe lied
                    continue
                if number != number or number in (float("inf"), float("-inf")):
                    continue
                sums[key] += number
                seen[key] += 1
        means = {
            key: (round(sums[key] / seen[key], 6) if seen[key] else None)
            for key in keys
        }
        worst: "float | None" = None
        for key in (
            "cos_cond",
            "cos_pooled",
            "delta_cos_cond",
            "delta_cos_pooled",
        ):
            value = means[key]
            if value is None:
                continue
            worst = value if worst is None else min(worst, value)
        rel = means["delta_rel_mse_cond"]
        if rel is None:
            rel_score = wanted
        else:
            rel_score = min(
                wanted, wanted * limit / max(float(rel), PROGRESSIVE_REL_MSE_FLOOR)
            )
        quality = None if worst is None else min(worst, rel_score)
        row = dict(means)
        row.update(
            {
                "quality": quality,
                "scenes": len(list(pairs)),
                "target": wanted,
                "rel_mse_ceiling": limit,
            }
        )
        return row

    def rerender(
        self,
        h_pre: Any,
        prompt: str = "",
        *,
        width: "int | None" = None,
        height: "int | None" = None,
        steps: "int | None" = None,
        cfg_scale: "float | None" = None,
        seed: "int | None" = None,
        out_png: "str | None" = None,
        tag: str = "",
    ) -> "dict[str, Any]":
        """Draw one remembered chapter again, with the newest weights.

        The same turn machinery as :meth:`render`, aimed at a scene that was drawn
        earlier: the tap, prompt and routing are re-pointed at that chapter, then
        the draw runs.  Nothing here writes the bank -- ``render`` never calls
        :meth:`_persist` -- so re-drawing a chapter cannot corrupt the weights the
        next chapter trains on, which is what "non-destructive" has to mean.
        """
        cfg = self.config
        batched, provenance = normalize_hidden(h_pre, dim=cfg.anchor_dim)
        limit = cfg.max_pre_tap_tokens
        if limit is not None and int(batched.shape[1]) > int(limit):
            batched = batched[:, -int(limit) :, :]
        with self._lock:
            self.h_pre = self._cast(batched)
            self.tap_provenance = provenance
            self.prompt = str(prompt or "")
            self.primary = int(self.bank.route(self.h_pre)["primary"])
            if self.progressive and not self._default_encoder_forced:
                # A re-draw is a shipped picture, not a measurement: it goes out from
                # the expert alone, exactly like the chapter's own deadline draw, so a
                # revision history never mixes teacher and expert between frames.
                self.teacher_blend = 0.0
            row = self.render(
                width=width,
                height=height,
                steps=steps,
                cfg_scale=cfg_scale,
                seed=seed,
                out_png=out_png,
            )
            row["tag"] = str(tag or "")
            row["progressive"] = self._progressive_row()
            return row

    def post_chapter_evolve(
        self,
        *,
        budget_s: "float | None" = None,
        max_steps: "int | None" = None,
        target_score: "float | None" = None,
        rel_mse_ceiling: "float | None" = None,
    ) -> "dict[str, Any]":
        """Keep distilling after the last chapter, then say what it reached.

        The last chapter of a run is the least-trained picture in it, and the
        07:20 box proved what happens when that is treated as finished: a
        graduation decision taken at the start of chapter one was read as the end
        of learning, and three chapters of fog shipped on it.  So the walk keeps
        going on every scene the run collected, on the host, until the four
        cosines and the length term all clear :data:`DEFAULT_FINAL_TARGET_SCORE`
        -- or until its seconds or steps run out, whichever is first, because a
        vessel owed a card still gets its card.  The weights it ships are the
        best it scored, never the last ones it touched: a walk that ends by
        falling off a cliff ships the flat ground behind it.
        """
        cfg = self.config
        row: "dict[str, Any]" = {
            "ran": False,
            "steps": 0,
            "before": {},
            "after": {},
            "final_target_reached": False,
            "rolled_back": False,
            "reason": "",
            "target_score": float(
                cfg.final_target_score_choice()
                if target_score is None
                else target_score
            ),
        }
        if not self.progressive:
            row["reason"] = "progressive_rerender is off; nothing continues after a chapter"
            return row
        if not cfg.post_chapter_continue_choice():
            row["reason"] = "post_chapter_continue is off"
            return row
        pairs = self._progressive_pairs()
        if not pairs:
            row["reason"] = "no scenes were collected to continue on"
            return row
        seconds = float(
            cfg.post_chapter_budget_s_choice() if budget_s is None else budget_s
        )
        ceiling = int(
            cfg.post_chapter_max_steps_choice() if max_steps is None else max_steps
        )
        wanted = float(row["target_score"])
        limit = float(
            cfg.post_chapter_rel_mse_ceiling_choice()
            if rel_mse_ceiling is None
            else rel_mse_ceiling
        )
        row["budget_s"] = seconds
        row["max_steps"] = ceiling
        row["rel_mse_ceiling"] = limit
        with self._lock:
            # Off the card and on SSD: the vessel is done drawing, so this walk
            # teaches the way the after-hours learner always has.
            self._retire_to_host(reason="the after-chapters walk continues on the host")
            opening = self._host_weights()
            before = self._progressive_score(pairs, ceiling=limit, target=wanted)
            row["before"] = before
            optimizer = torch.optim.Adam(
                self.bank.trainable_parameters(self.train_keys), lr=float(cfg.lr)
            )
            guard = JitGuard(
                self.bank, optimizer, max_grad_norm=cfg.max_grad_norm
            )
            rows = self._train(
                ceiling,
                pairs,
                stage="post_chapter",
                score_fn=lambda: self._progressive_score(
                    pairs, ceiling=limit, target=wanted
                ),
                until_cos=wanted,
                budget_s=seconds,
                optimizer=optimizer,
                guard=guard,
            )
            after = self._progressive_score(pairs, ceiling=limit, target=wanted)
            best_quality = before.get("quality")
            if after.get("quality") is None or (
                best_quality is not None
                and float(after["quality"]) < float(best_quality)
                and opening
            ):
                try:
                    self.bank.apply_tensor_payload(opening)
                    row["rolled_back"] = True
                    self._note(
                        "the after-chapters walk ended below the weights it started "
                        f"with (quality {float(after.get('quality') or 0.0):.4f} vs "
                        f"{float(best_quality or 0.0):.4f}); it ships the opening "
                        "weights instead"
                    )
                except (ColdCloneError, RuntimeError) as exc:
                    self._note(
                        f"the after-chapters walk could not restore its opening "
                        f"weights: {type(exc).__name__}: {exc}"
                    )
            row["steps"] = len(rows)
            row["after"] = after
            row["ran"] = True
            row["final_target_reached"] = bool(
                after.get("quality") is not None
                and float(after["quality"]) >= wanted
            )
            row["reason"] = (
                "the four cosines and the length term all cleared the bar"
                if row["final_target_reached"]
                else (
                    f"stopped after {len(rows)} steps with quality "
                    f"{float(after.get('quality') or 0.0):.4f} under {wanted:.2f}"
                )
            )
        if int(row["steps"]) > 0:
            # The walk either climbed or was rolled back to where it started, and in
            # both cases the weights on disk should now match the weights it ships.
            # ``_persist_background`` is the flush the idle learner already uses: bank
            # file, fork slot and the delta ledger, without pretending a teaching walk
            # was one more drawn turn.
            self._persist_background(int(row["steps"]))
        self._post_chapter_row = dict(row)
        return row

    def _progressive_row(self) -> "dict[str, Any]":
        """What progressive mode is doing, for ``report()`` and the vessel."""
        cfg = self.config
        return {
            "on": bool(cfg.progressive_rerender_choice()),
            "pinned": bool(self._progressive_pinned),
            "pin_file": (
                ""
                if self._progressive_pin_path() is None
                else Path(self._progressive_pin_path()).name
            ),
            "pin_cold_experts": [
                str(key) for key in (tuple(cfg.cold_experts or ()))
            ],
            "pin_fork_id": str(self._progressive_fork_id or ""),
            "fork_id": str(self.fork_id or ""),
            "cold_slot_keys": [str(key) for key in (self.train_keys or ())],
            "retargeted": bool(self._bank_retargeted),
            "request_slot_rewrite": dict(self._progressive_slot_rewrite),
            "scenes": len(self._progressive_scenes),
            "scene_tags": [
                str(scene.get("tag") or "") for scene in self._progressive_scenes
            ],
            "post_chapter_continue": bool(cfg.post_chapter_continue_choice()),
            "final_target_score": float(cfg.final_target_score_choice()),
            "post_chapter_budget_s": float(cfg.post_chapter_budget_s_choice()),
            "post_chapter_max_steps": int(cfg.post_chapter_max_steps_choice()),
            "post_chapter_rel_mse_ceiling": float(
                cfg.post_chapter_rel_mse_ceiling_choice()
            ),
            "post_chapter": dict(self._post_chapter_row),
        }

    def _open_bank(self) -> ColdExpertCloneBank:
        """Reuse the saved RW bank when it still fits this request."""
        cfg = self.config
        slots = tuple(cfg.cold_experts) or ((0, 0),)
        if self.bank_path is not None and Path(self.bank_path).exists():
            try:
                saved = ColdExpertCloneBank.load(
                    self.bank_path,
                    expect={"anchor_dim": cfg.anchor_dim, "rank": cfg.rank},
                )
            except (ColdCloneError, OSError) as exc:
                self._note(f"saved RW bank unreadable, rebuilding: {exc}")
                saved = None
            if saved is not None:
                asked = cfg.cond_bridge_backend_choice()
                remembered = str(getattr(saved, "cond_bridge", "") or "")
                if remembered != asked:
                    # Two bridges answer through the same face but carry
                    # different weights, so a saved bank cannot be bent into
                    # the other backend -- it is rebuilt and the note says so.
                    self._note(
                        "saved RW bank answers with %s and this turn asked for "
                        "%s; rebuilding it" % (remembered or "unknown", asked)
                    )
                else:
                    missing = [
                        ColdSlot.from_any(slot).key
                        for slot in slots
                        if not saved.has_slot(slot)
                    ]
                    if not missing:
                        self._bank_remembered = True
                        return saved
                    # The vessel hands out a different cold slot set per chapter,
                    # and that used to be reason enough to throw the bank away:
                    # the 07:52 box renamed L0/E13..E59 to L0/E86..E413, rebuilt a
                    # brand-new blank clone, drew two chapters with it while the
                    # teacher was off, and wrote the blanks back over the learned
                    # file.  A row is addressed by *slot index*, not by name, so
                    # the same weights fit a bank built for tonight's names --
                    # which is exactly what a warmed fork already does through
                    # ``apply_tensor_payload``.
                    bank = self._fresh_bank(slots)
                    try:
                        counts = bank.apply_tensor_payload(saved.tensor_payload())
                    except (ColdCloneError, RuntimeError) as exc:
                        self._note(
                            "saved RW weights do not fit this slot set, starting "
                            f"blank: {type(exc).__name__}: {exc}"
                        )
                        return bank
                    # Learning is measured in saved versions, and a rename is not
                    # a restart: the ledger keeps counting from where it was.
                    bank.bump_version(step=int(saved.rw_version))
                    self._bank_remembered = True
                    self._bank_retargeted = True
                    self._note(
                        "saved RW bank lacks "
                        + ", ".join(missing)
                        + "; retargeted it onto this turn's slots instead of "
                        "rebuilding it (%d anchor rows, %d interface rows, %d "
                        "rows the new bank has no place for)"
                        % (
                            int(counts.get("anchor_rw") or 0),
                            int(counts.get("iface") or 0),
                            int(counts.get("ignored") or 0),
                        )
                    )
                    return bank
        return self._fresh_bank(slots)

    def _fresh_bank(self, slots: "tuple[Any, ...] | list[Any]") -> ColdExpertCloneBank:
        """Build an untrained bank for exactly these cold slots."""
        cfg = self.config
        return ColdExpertCloneBank(
            tuple(slots) or ((0, 0),),
            anchor_dim=cfg.anchor_dim,
            rank=cfg.rank,
            lora_rank=cfg.lora_rank,
            n_prompt_tokens=cfg.n_prompt_tokens,
            prompt_dim=cfg.prompt_dim,
            pooled_dim=cfg.pooled_dim,
            n_latents=cfg.n_latents,
            latent_dim=cfg.latent_dim,
            heads=cfg.heads,
            seed=cfg.seed,
            cond_bridge=cfg.cond_bridge_backend_choice(),
        )

    def _open_replay(self) -> JitReplayBuffer:
        """Load the experience buffer, or open an empty one in memory."""
        cfg = self.config
        if self.replay_path is not None and Path(self.replay_path).exists():
            try:
                buffer = JitReplayBuffer.load(self.replay_path, capacity=cfg.replay_capacity)
            except (ColdCloneError, OSError, RuntimeError) as exc:
                self._note(f"saved replay buffer unreadable, starting empty: {exc}")
                buffer = None
            if buffer is not None:
                buffer.skip_threshold = float(cfg.skip_threshold)
                buffer.quality_threshold = float(cfg.quality_threshold)
                buffer.pool_mode = str(cfg.pool_mode)
                return buffer
        return JitReplayBuffer(
            cfg.replay_capacity,
            seed=cfg.seed,
            skip_threshold=cfg.skip_threshold,
            quality_threshold=cfg.quality_threshold,
            pool_mode=cfg.pool_mode,
            path=self.replay_path,
        )

    def _open_pool(self) -> L2ForkPool:
        """Open the learning-fork ledger beside the RW state, or hold one in RAM."""
        where = (
            self.state_dir / POOL_MANIFEST_FILENAME
            if self.state_dir is not None
            else None
        )
        if where is None:
            return L2ForkPool(None)
        try:
            return L2ForkPool.load(where)
        except (L2ForkPoolError, OSError) as exc:
            self._note(f"fork pool unreadable, starting an empty one: {exc}")
            return L2ForkPool(where)

    def _pool_ready(self) -> bool:
        """A fork is only worth registering when its weights have somewhere to go."""
        return bool(self.config.persist and self.state_dir is not None)

    def _gated_match(self, remembered: Any) -> tuple[float, Any]:
        """A gate-open fork close enough to this scene to draw without a teacher."""
        if not self._pool_ready():
            return 0.0, None
        try:
            return self.pool.find_active(
                remembered,
                track=TRACK_MODALITY_GEN,
                threshold=float(self.config.skip_threshold),
            )
        except L2ForkPoolError as exc:  # pragma: no cover - a bad key, not a crash
            self._note(f"gated fork lookup failed: {exc}")
            return 0.0, None

    def _adopt_fork(self, record: Any, *, quiet: bool = False) -> dict[str, int]:
        """Start tonight's clone from a remembered fork's weights.

        Copying through :meth:`ColdExpertCloneBank.apply_tensor_payload` keeps
        the live slot set and the plane this bank already sits on -- rebuilding
        the bank from a file would drop both and drag a card-resident clone back
        to the host.
        """
        try:
            weights = self.pool.get_weights(record.fork_id)
        except (L2ForkPoolError, ColdCloneError, OSError) as exc:
            if not quiet:
                self._note(f"fork {record.fork_id} weights unreadable: {exc}")
            weights = {}
        if not weights:
            if not quiet:
                self._note(f"fork {record.fork_id} carries no weights yet")
            return {"anchor_rw": 0, "iface": 0, "router": 0, "ignored": 0}
        counts = self.bank.apply_tensor_payload(weights)
        self.fork_id = str(record.fork_id)
        if any(int(value or 0) > 0 for value in counts.values()):
            # A fork borrowed from the pool is remembered state by definition,
            # even when this turn built the bank itself: what matters to the
            # CLIP-free invariants below is that the clone was taught something.
            self._bank_remembered = True
        try:
            if str(getattr(record, "state", "")) == STATE_GATED_ACTIVE:
                borrowed = str(record.fork_id)
                if borrowed not in self._gated_adopted_forks:
                    self._gated_adopted_forks.append(borrowed)
        except (L2ForkPoolError, TypeError, ValueError):  # pragma: no cover
            pass
        return counts

    def _fork_is_gated(self) -> bool:
        """True when this turn's fork already proved it can draw without CLIP."""
        record = self.pool.get(self.fork_id) if self.fork_id else None
        return bool(record is not None and record.state == STATE_GATED_ACTIVE)

    def _bank_is_blank(self) -> bool:
        """True when this turn's clone has nothing on it to draw with.

        A ``direct_clip_free`` turn opens no encoder, so it has no way to notice
        that the clone in front of it is brand new: every tap gets the same fixed
        vector, the ledger still says the scene is graduated, and the 07:52 box
        drew two chapters that were one byte apart from each other.  The question
        is asked of the answer-carrying tensors themselves, so a bank a *previous*
        build already overwrote with blanks is caught too.  A Perceiver bank
        answers through other weights entirely, and it is the answer this
        pipeline shipped with for a year, so it is not called blank.
        """
        try:
            bridge = self._fork_bridge(int(self.primary))
        except (ColdCloneError, RuntimeError, TypeError, ValueError):
            return False
        if bridge is None:
            return False
        return not bridge_carries_an_answer(bridge)

    def _may_write_the_bank_file(self) -> bool:
        """Whether this turn holds weights worth putting on the SSD.

        A CLIP-free turn teaches nothing, so its bank is either remembered state
        or a blank sheet -- and the blank sheet used to be written back over the
        learned file, which is how one bad rename cost every chapter after it.
        """
        if not (bool(self.clip_skipped) or str(self.mode) == MODE_DIRECT):
            return True
        return bool(self._bank_remembered)

    def _plane(self) -> tuple[torch.device, torch.dtype]:
        return self.bank.plane_device, self.bank.plane_dtype

    def _cast(self, tensor: torch.Tensor) -> torch.Tensor:
        device, dtype = self._plane()
        return tensor.detach().to(device=device, dtype=dtype)

    def _host(self, tensor: Any) -> Any:
        """A CPU copy of anything that is *remembered* rather than computed.

        The replay buffer and its ``.safetensors`` file are host artefacts: they
        outlive the turn, have to survive a restart in a machine with no card at
        all, and are compared row against row with the rows ``load`` reads back.
        A card-resident tap therefore goes home before it is memorised, while the
        tensor the distill step trains on keeps its plane.
        """
        if not isinstance(tensor, torch.Tensor):
            return tensor
        return tensor.detach().to(device="cpu")

    def _matures_after_the_draw(self) -> bool:
        """True when this config keeps teaching after the picture shipped."""
        return str(self.config.evolve_strategy) != STRATEGY_INLINE

    def _retire_to_host(self, *, reason: str = "", release: bool = True) -> dict[str, Any]:
        """Walk the learner off the card: weights, remembered rows, memory.

        ``background_after_clip`` hands the 5070 back to the vessel the moment
        the PNG is away and then *keeps* training, with the L2 cache already
        refilled.  Both halves need the same thing -- a bank that lives on the
        host, because from then on the L2 cache is what owns the card.  So the
        clone bank, every tap and teacher row the learner will read, and the two
        Adam ledgers are put onto ``cpu``/``float32``, and the guards hand back
        the snapshots they were pinning.

        Hauling the bank back for the *next* draw is not needed: conditioning is
        computed on whatever plane the bank sits on, and ``on_plane`` carries
        only the ~630 KB of ``[1, 77, 2048]`` embeds to the UNet.  The sampler
        therefore runs with the whole card to itself, at the price of one short
        host-side projection.

        An ``inline`` turn never asks for any of this and is left byte for byte
        as it was.
        """
        if not self._matures_after_the_draw():
            return {"retired": False, "reason": "inline strategy keeps the plane as it is"}
        moved = {"retired": False, "bank": False, "pairs": 0, "guards": 0}
        try:
            if str(self.bank.plane_device) != "cpu" or self.bank.plane_dtype != LEARNER_HOST_DTYPE:
                self.bank.to(device="cpu", dtype=LEARNER_HOST_DTYPE)
                moved["bank"] = True
            for name in ("_pre_pairs", "_bg_pairs"):
                rows = [_host_pair(pair) for pair in list(getattr(self, name))]
                setattr(self, name, rows)
                moved["pairs"] += len(rows)
            self.h_pre = _host_row(self.h_pre)
            self.h_post = _host_row(self.h_post)
            if self.teacher_target is not None:
                self.teacher_target = (
                    _host_row(self.teacher_target[0]),
                    _host_row(self.teacher_target[1]),
                )
            if self.neg_target is not None:
                self.neg_target = (
                    _host_row(self.neg_target[0]),
                    _host_row(self.neg_target[1]),
                )
            for guard in (self.guard_a1, self.guard_a2, self.guard_bg):
                if guard is not None:
                    guard.retire()
                    moved["guards"] += 1
            moved["retired"] = True
        except (ColdCloneError, RuntimeError, OSError, MemoryError) as exc:
            # a learner that stayed on the card is slow, not broken: the draw and
            # the reply stand either way, so this is a note and never a raise
            self._note(f"host retirement incomplete: {type(exc).__name__}: {exc}")
        finally:
            if release:
                release_card()
        moved["reason"] = str(reason)
        return moved

    def _target_for(
        self, text: str, tap: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Ask the teacher what this scene should condition to, in bank plane."""
        if self.teacher is None:
            raise JitSynthesisError("no teacher is loaded, so there is nothing to distill toward")
        cond, pooled = self.teacher.encode(str(text), tap)
        return self._cast(cond), self._cast(pooled)

    def _build_pairs(
        self, bootstrap_prompts: Iterable[Any] | None = None
    ) -> list[ScenePair]:
        """Current scene first, then remembered rows (or bootstrap seed prompts)."""
        cfg = self.config
        assert self.h_pre is not None
        cond, pooled = self._target_for(self.prompt, self.h_pre)
        self.teacher_target = (cond, pooled)
        pairs = [
            ScenePair(
                tap=self.h_pre, cond=cond, pooled=pooled, prompt=str(self.prompt or "")
            )
        ]
        if self.mode == MODE_BOOTSTRAP:
            plane_device, plane_dtype = self._plane()
            for raw in bootstrap_prompts or ():
                sentence = str(raw)
                seed_tap = synthetic_tap(
                    sentence,
                    dim=cfg.anchor_dim,
                    device=plane_device,
                    dtype=plane_dtype,
                )
                seed_cond, seed_pooled = self._target_for(sentence, seed_tap)
                pairs.append(
                    ScenePair(
                        tap=seed_tap,
                        cond=seed_cond,
                        pooled=seed_pooled,
                        source="bootstrap",
                        prompt=sentence,
                    )
                )
        elif self.mode == MODE_EVOLVE:
            for item in self.replay.replay_batch(cfg.replay_batch):
                # A remembered row comes off the replay file on the host; the
                # bank asked to reproduce it may be sitting on the card.
                tap = self._cast(item.hidden_pre)
                if (
                    isinstance(item.target_prompt_embeds, torch.Tensor)
                    and isinstance(item.target_pooled, torch.Tensor)
                ):
                    pair_cond, pair_pooled = self._cast(item.target_prompt_embeds), self._cast(
                        item.target_pooled
                    )
                else:
                    pair_cond, pair_pooled = self._target_for(item.prompt, tap)
                pairs.append(
                    ScenePair(
                        tap=tap,
                        cond=pair_cond,
                        pooled=pair_pooled,
                        h_post=self._cast(item.hidden_post)
                        if isinstance(item.hidden_post, torch.Tensor)
                        else item.hidden_post,
                        source="replay",
                        prompt=str(getattr(item, "prompt", "") or ""),
                    )
                )
        return pairs

    @staticmethod
    def _step_batch(pairs: Sequence[ScenePair], step: int) -> list[ScenePair]:
        """Current scene plus one rotating extra, so a step stays bounded."""
        head = pairs[0]
        if len(pairs) < 2:
            return [head]
        return [head, pairs[1 + (int(step) % (len(pairs) - 1))]]

    def _slot_window(self, stage: str, step: int) -> list[int]:
        """Which clones a step distills: all of them inline, a rotating few after hours.

        The real box spent 112 steps on 8 slots and reported 896 graded combos for
        a cosine that had barely left 0.38, because the after-hours pass replayed
        *every* slot on *every* step while each fork is scored as one surface.  A
        rotating window of :data:`DEFAULT_BG_SLOT_WINDOW` still touches every slot
        within a lap of it and costs a fraction of the wall clock, which is what a
        120 s budget on a CPU needs to reach the graduation bar at all.

        The primary is always in the window: it is the surface :meth:`_bg_probe`
        grades, so a pass that skipped it could improve the other forks and still
        report a frozen cosine.
        """
        slots = [int(slot) for slot in self.train_slots]
        if stage != "background" or len(slots) <= DEFAULT_BG_SLOT_WINDOW:
            return slots
        offset = int(step) % len(slots)
        window = [
            slots[(offset + at) % len(slots)] for at in range(DEFAULT_BG_SLOT_WINDOW)
        ]
        primary = int(self.primary)
        if primary in slots and primary not in window:
            window[-1] = primary
        return window

    @staticmethod
    def _optimizer_sees(
        optimizer: "torch.optim.Optimizer", params: Sequence[torch.Tensor]
    ) -> bool:
        """True when ``optimizer`` steps exactly ``params`` and nothing else."""
        owned = {
            id(value)
            for group in optimizer.param_groups
            for value in group.get("params", ())
        }
        return owned == {id(value) for value in params}

    def _lesson_clip_loss(
        self,
        recipe: "distill_synth.RecipeHandle",
        recipe_snapshot: "Mapping[str, Any] | None",
        pred_cond: torch.Tensor,
        target_cond: torch.Tensor,
        pred_pooled: torch.Tensor,
        target_pooled: torch.Tensor,
        *,
        stage: str,
        step: int,
        baseline_cond: Any = None,
        baseline_pooled: Any = None,
        balance_weight: Any = DEFAULT_DISTILL_BALANCE_WEIGHT,
    ) -> dict[str, Any]:
        """One CLIP term from a self-written lesson, with a net under it.

        The lesson was graded in a child against a shrunken scene; the tensors it
        meets here are the real ones, so between two pictures it can still raise,
        hand back a loss that sits off the gradient path, or go non-finite on a
        step nobody foresaw.  ``require`` lets that through -- a run that insisted
        on a self-written loss must say out loud that it broke.  ``auto`` retires
        that page once, finishes the step on the built-in loss, and writes the
        reason into ``notes`` and the recipe ledger: a learner running behind a
        rendered picture has no one to catch an exception, so it may stop early
        but it may not die quietly.

        The referee stays separate either way.  :meth:`_bg_probe` scores the
        graduation bar with the built-in cosine no matter whose loss was being
        descended, so a lesson can never mark its own homework.
        """
        if self._lesson_dropped is recipe:
            # Already retired: a bad page is not read twice, and every later step
            # of this pass keeps learning on the built-in maths at the same rate.
            return clip_distill_loss(
                pred_cond,
                target_cond,
                pred_pooled,
                target_pooled,
                baseline_cond=baseline_cond,
                baseline_pooled=baseline_pooled,
                balance_weight=balance_weight,
            )
        strict = self.config.distill_mode_choice() == distill_synth.MODE_REQUIRE
        try:
            row = recipe.loss(
                pred_cond,
                target_cond,
                pred_pooled,
                target_pooled,
                {
                    "snapshot": dict(recipe_snapshot or {}),
                    "plan": recipe.plan(recipe_snapshot),
                    "stage": str(stage),
                    "step": int(step),
                    # The lesson may use them and may ignore them; both are the
                    # encoder's own ``""``, so a self-written objective that
                    # scores the prompt-dependent half has the same baseline the
                    # built-in loss scores against.
                    "baseline_cond": baseline_cond,
                    "baseline_pooled": baseline_pooled,
                },
            )
            if not bool(row["loss"].requires_grad):
                raise distill_synth.DistillSynthError(
                    "compute_distill_loss handed back a loss with no grad path"
                )
        except Exception as exc:
            fault = f"{type(exc).__name__}: {exc}"
            if strict:
                self._record_lesson_fault(fault, stage=stage, step=step, fell_back=False)
                raise
            self._lesson_dropped = recipe
            self._record_lesson_fault(fault, stage=stage, step=step, fell_back=True)
            self._note(
                f"stage {stage} set the self-written lesson aside at step {int(step)} "
                f"and finished on the built-in loss: {fault}"
            )
            return clip_distill_loss(
                pred_cond,
                target_cond,
                pred_pooled,
                target_pooled,
                baseline_cond=baseline_cond,
                baseline_pooled=baseline_pooled,
                balance_weight=balance_weight,
            )
        self._recipe_loss_steps += 1
        self._record_lesson_progress()
        return row

    def _record_lesson_fault(
        self, fault: str, *, stage: str, step: int, fell_back: bool
    ) -> None:
        """Bank why a lesson stopped teaching, where a reader can find it."""
        entry = f"step {int(step)} of {stage}: {fault}"
        entry += " -> built-in loss" if fell_back else " -> held to require"
        if entry not in self._recipe_loss_faults:
            self._recipe_loss_faults.append(entry)
        self._record_lesson_progress()

    def _record_lesson_progress(self) -> None:
        """Which maths actually taught the fork, in keys that did not exist before.

        ``loss_steps`` / ``loss_faults`` on the recipe ledger count the whole turn;
        the two ``recipe_loss_*`` fields on the learner's progress row count only
        the pass in flight, because a worker polls that row per request and wants
        to know what *this* maturation did.  No existing key changed meaning.
        """
        faults = list(self._recipe_loss_faults)
        if self._recipe_row:
            self._recipe_row["loss_steps"] = int(self._recipe_loss_steps)
            self._recipe_row["loss_faults"] = faults[:12]
            if self._recipe_loss_steps and faults:
                source = "recipe_then_builtin"
            elif self._recipe_loss_steps:
                source = "recipe"
            elif faults:
                source = "builtin_after_fault"
            else:
                source = "builtin"
            self._recipe_row["loss_source"] = source
        if self._bg_row.get("state") == "running":
            steps_open, faults_open = self._bg_lesson_baseline
            self._bg_row["recipe_loss_steps"] = max(
                0, int(self._recipe_loss_steps) - int(steps_open)
            )
            self._bg_row["recipe_loss_faults"] = max(0, len(faults) - int(faults_open))

    def _watch_backward_fault(
        self,
        recipe: "distill_synth.RecipeHandle",
        row: Mapping[str, Any],
        guard: JitGuard,
        *,
        stage: str,
        step: int,
    ) -> None:
        """Set a lesson aside when its own backward poisons every step.

        A finite forward loss is only half a teacher.  A root written with its
        ``+ eps`` left outside -- ``pred.pow(2).mean().sqrt()``, the answer the
        real box gave -- keeps a perfectly finite value at the all-zero
        prediction a fresh bridge starts from and an *infinite* slope: the
        gradients come back NaN, :class:`JitGuard` refuses each step and rolls
        weights and Adam moments straight back, and the pass burns its whole
        budget at ``accepted = 0`` and cosine 0.0.  Rewriting the schedule cannot
        mend that and waiting out the budget only pays for it, so after one full
        chunk of poisoned refusals ``auto`` retires the page exactly as
        :meth:`_lesson_clip_loss` retires one that raises, and the rest of the
        walk learns on the built-in maths.  ``require`` is held to its bargain:
        it keeps the page and keeps refusing.

        The counter keys on the handle, so a revision starts a fresh window and a
        page that ever accepts a step gets its refusals forgiven.
        """
        if self._lesson_watched is not recipe:
            self._lesson_watched = recipe
            self._lesson_grad_refusals = 0
        if str(row.get("refused") or "") != "non_finite_grads":
            self._lesson_grad_refusals = 0
            return
        self._lesson_grad_refusals += 1
        if self._lesson_grad_refusals < int(RECIPE_GRAD_FAULT_STEPS):
            return
        self._lesson_grad_refusals = 0
        if self._lesson_dropped is recipe:
            # Already retired: a bad page is not written off twice.
            return
        if self.config.distill_mode_choice() == distill_synth.MODE_REQUIRE:
            return
        fault = (
            f"{int(RECIPE_GRAD_FAULT_STEPS)} steps in a row came back with "
            "non-finite gradients from the self-written loss and none of them "
            f"was accepted ({int(guard.peak_non_finite_grad_params)} parameters "
            "poisoned at the worst step)"
        )
        self._lesson_dropped = recipe
        self._record_lesson_fault(fault, stage=stage, step=step, fell_back=True)
        self._note(
            f"stage {stage} set the self-written lesson aside at step {int(step)}: "
            "its backward pass poisoned every step it tried, so the built-in loss "
            f"carried the rest of the walk ({fault})"
        )
        if self._recipe_row:
            self._recipe_row["backward_fallback"] = {
                "reason": fault,
                "refusal_streak": int(RECIPE_GRAD_FAULT_STEPS),
                "refused_non_finite_grads": int(guard.refused_non_finite_grads),
                "peak_non_finite_grad_params": int(guard.peak_non_finite_grad_params),
                "accepted_before_fallback": int(guard.accepted),
            }

    def _watch_loss_explosion(
        self,
        recipe: "distill_synth.RecipeHandle",
        row: Mapping[str, Any],
        guard: JitGuard,
        *,
        stage: str,
        step: int,
    ) -> None:
        """Write a lesson off the moment it prices the scene out of the room.

        The 22:13 box cached a page that passed every sandbox gate and then ran
        ``loss=15816392704.0`` with ``cos_pooled=-0.094`` and
        ``delta_rel_mse_cond=4.12e9`` on its first live chunk
        (`server_8002.log:1147`): its ``init_bridge_from_pair`` had multiplied
        every trainable tensor by up to 4x, which a multi-layer body turns into
        an exponential.  The number was finite, so :class:`JitGuard` accepted
        all 96 steps of it and the maturation walk spent its whole budget
        teaching a picture that had nothing to do with the one on disk.

        Finite is not sane, so the ceiling lives next to the guard: once a step
        is refused for price, the page is retired on the spot -- the walk keeps
        going on the built-in maths instead of grinding to ``step=0`` -- and the
        cache entry is quarantined so the *next* turn does not re-adopt the same
        hurt.  The 11:39 run lost 96 steps to a slower version of this same
        mistake (a monotone retreat it never noticed); a price tripwire stops it
        at step one.

        ``require`` keeps its bargain: the page stays, the fault is recorded,
        and nothing is written off behind the operator's back.
        """
        if str(row.get("refused") or "") != "loss_explosion":
            return
        if self._lesson_dropped is recipe:
            # Already retired: a bad page is not written off twice.
            return
        loss_value = _finite_or_none(row.get("loss"))
        ceiling = _finite_or_none(row.get("refuse_above"))
        measured = "not a number" if loss_value is None else format(loss_value, ".6g")
        asked_for = "no ceiling" if ceiling is None else format(ceiling, ".6g")
        fault = (
            f"the self-written loss reached {measured} against a ceiling of "
            f"{asked_for}, which is "
            f"{RECIPE_LOSS_EXPLOSION_ABS:.6g} absolutely and "
            f"{RECIPE_LOSS_EXPLOSION_RATIO:.6g} x the first step it accepted"
        )
        if self.config.distill_mode_choice() == distill_synth.MODE_REQUIRE:
            self._record_lesson_fault(fault, stage=stage, step=step, fell_back=False)
            self._note(
                f"stage {stage} priced a require step out at {int(step)}: {fault}, "
                "and the page is held because this run asked to be held to it"
            )
            return
        self._lesson_dropped = recipe
        self._record_lesson_fault(fault, stage=stage, step=step, fell_back=True)
        self._note(
            f"stage {stage} set the self-written lesson aside at step {int(step)}: "
            f"{fault}, so the built-in loss carries the rest of the walk"
        )
        if self._recipe_row:
            self._recipe_row["loss_explosion_fallback"] = {
                "reason": fault,
                "loss": loss_value,
                "ceiling": ceiling,
                "abs_ceiling": float(RECIPE_LOSS_EXPLOSION_ABS),
                "ratio_ceiling": float(RECIPE_LOSS_EXPLOSION_RATIO),
                "refused_above_step": int(step),
                "accepted_before_fallback": int(guard.accepted),
            }
        state_dir = str(self.state_dir or self.config.rw_state_dir or "")
        fingerprint = str(self._recipe_row.get("fingerprint") or "")
        if state_dir and fingerprint:
            sealed = distill_synth.quarantine_recipe(state_dir, fingerprint, fault)
            if sealed and self._recipe_row:
                self._recipe_row["quarantined"] = sealed

    def _train(
        self,
        steps: int,
        pairs: Sequence[ScenePair],
        *,
        stage: str,
        h_post: torch.Tensor | None = None,
        score_fn: Callable[[], Mapping[str, Any]] | None = None,
        until_cos: float | None = None,
        budget_s: float = 0.0,
        yield_check: Callable[[], bool] | None = None,
        optimizer: "torch.optim.Adam | None" = None,
        guard: "JitGuard | None" = None,
        recipe: "distill_synth.RecipeHandle | None" = None,
        recipe_snapshot: "Mapping[str, Any] | None" = None,
    ) -> list[dict[str, Any]]:
        """``L_clip`` + optional ``L_think`` + router distill, one guarded step N times.

        ``steps`` is a ceiling, not a promise: stage A-2 hands in ``score_fn`` /
        ``until_cos`` / ``budget_s`` and the loop stops the moment the
        conditioning clears the bar, the wall clock runs out, or
        ``stage_a2_quality_patience`` steps in a row failed to improve it.
        ``steps`` may only ever shorten that, never lengthen a turn past what
        the caller asked for.

        ``yield_check`` is for the background learner only: it is polled at every
        step boundary so an arriving request can take the weights over without
        racing a half-applied step.  ``None`` -- every caller that exists today --
        leaves the loop byte for byte what it was.

        ``optimizer`` / ``guard`` may be handed in by a caller that owns them
        across several calls.  The background learner does exactly that: it runs
        a single Adam + :class:`JitGuard` for the whole session instead of
        rebuilding them per chunk, because a fresh Adam throws away its first and
        second moments at every chunk edge, and that amnesia is what made
        ``cos_cond`` swing +0.55 / -0.37 instead of climbing.  Omitted -- every
        inline stage -- the step machinery is built here exactly as before.

        ``recipe`` is a self-written lesson, and it replaces only the CLIP term --
        the think and router terms stay built-in, so a lesson cannot quietly drop
        a whole objective.  It is graded through :meth:`_lesson_clip_loss`, which
        retires a lesson that breaks mid-run when the mode is ``auto`` and lets it
        raise when the mode is ``require``.  Omitted, as every inline stage does,
        and the maths here is the built-in one byte for byte.
        """
        cfg = self.config
        if int(steps) <= 0 or not pairs:
            return []
        # ``train_slots`` already holds clone indices; the bank re-resolves its
        # argument as a slot spec, so hand it the unambiguous slot keys instead.
        params = self.bank.trainable_parameters(self.train_keys)
        if not params:
            self._note(f"nothing trainable for stage {stage}")
            return []
        if optimizer is None:
            optimizer = torch.optim.Adam(params, lr=float(cfg.lr))
            guard = JitGuard(
                self.bank, optimizer, max_grad_norm=cfg.max_grad_norm
            )
        elif guard is None:
            guard = JitGuard(
                self.bank, optimizer, max_grad_norm=cfg.max_grad_norm
            )
        elif not self._optimizer_sees(optimizer, params):
            # A borrowed pair whose trainable set moved under it: rebuild both so
            # Adam never keeps stepping a stale parameter list while the guard
            # restores moments for parameters that are no longer trained.
            optimizer = torch.optim.Adam(params, lr=float(cfg.lr))
            guard = JitGuard(
                self.bank, optimizer, max_grad_norm=cfg.max_grad_norm
            )
        if stage == "stage_a1":
            self.guard_a1 = guard
        elif stage == "background":
            self.guard_bg = guard
        else:
            self.guard_a2 = guard
        # The quality gate belongs to the finish step only.  Stage A-1 is
        # measured by its own accepted-step counter -- gating it would make
        # ``stage_a1_steps`` and the guard's ledger disagree while the vessel is
        # still mid-think and nobody is watching.
        gate = score_fn is not None and stage == "stage_a2"
        if gate:
            with torch.no_grad():
                probe = dict(score_fn() or {})  # type: ignore[misc]
            guard.prime_quality(probe.get("quality"))
            if (
                until_cos is not None
                and guard.best_score is not None
                and float(guard.best_score) >= float(until_cos)
            ):
                self._note(
                    f"stage A-2 spent zero steps: the conditioning already clears "
                    f"{float(until_cos):.3f} (measured {float(guard.best_score):.3f})"
                )
                return []
        opened = time.perf_counter()
        rows: list[dict[str, Any]] = []
        # What the encoder answers for nothing, resolved once per pass: the loss
        # that follows scores the part of each row only the prompt explains, and
        # charges every token position and feature block the same price.  Both
        # are no-ops when the state has never met a real teacher.
        baseline_pair = self._empty_baseline_pair()
        baseline_cond = None if baseline_pair is None else baseline_pair[0]
        baseline_pooled = None if baseline_pair is None else baseline_pair[1]
        balance_weight = float(self.config.distill_balance_weight_choice())
        # A fork bridge starts every pass already following the prompt: the ridge
        # is solved from the scenes about to be trained on, before step zero, so
        # the walk descends from an answer instead of from silence.  It is a
        # no-op for the Perceiver, and a no-op once the same scenes are in hand.
        self._prime_cond_bridge_closed_form(pairs)
        # What a self-written lesson may cost is measured against that lesson,
        # not against a magic number: the first step it accepts sets the scale,
        # and the absolute floor is there for a page that is loud from step zero.
        first_accepted_loss: float | None = None
        for step in range(int(steps)):
            # A step boundary is where the cut lands, and step zero is not one:
            # a stage A-1 that stopped before its first step has done no work at
            # all, so ``stage_a1_steps`` -- what the caller reads back as "the
            # distill ran during the think" -- would sit at zero for a think that
            # happened to answer first.  The box proved the race is real: the same
            # turn cut at step 0 depending on nothing but thread order.
            if step and stage == "stage_a1" and (
                self._cancel.is_set() or self._think_done.is_set()
            ):
                self._note(f"stage A-1 cut short at step {step} of {int(steps)}")
                break
            if yield_check is not None and bool(yield_check()):
                self._note(f"stage {stage} yielded at step {step} of {int(steps)}")
                break
            batch = self._step_batch(pairs, step)
            total: torch.Tensor | None = None
            terms = 0
            cos_cond = cos_pooled = 0.0
            delta_cond_sum = delta_pooled_sum = delta_mse_sum = 0.0
            delta_terms = 0
            clip_sum = think_sum = router_sum = 0.0
            balance_sum = 0.0
            for index, pair in enumerate(batch):
                feed_post = h_post if (index == 0 and h_post is not None) else pair.h_post
                # The router term belongs to the pair, not to each clone: the real
                # box rebuilt it once per (pair, clone) -- eight times for one
                # scene -- for a gradient that does not depend on which clone is
                # being distilled.  Building it once and sharing it keeps
                # ``loss_router`` and the router gradient exactly as they were,
                # because the shared term is added once per clone in the window
                # and the step divides by that same window size.
                router_term = router_distill_loss(self.bank, pair.tap, self.train_slots)
                router_share = float(cfg.router_weight) * router_term
                window = self._slot_window(stage, step)
                for clone in window:
                    out = self.bank.condition(clone, pair.tap)
                    if recipe is not None:
                        # A self-written lesson replaces only the CLIP term; the
                        # think and router terms stay built-in, so a lesson can
                        # never quietly drop a whole objective.
                        clip_row = self._lesson_clip_loss(
                            recipe,
                            recipe_snapshot,
                            out["prompt_embeds"],
                            pair.cond,
                            out["pooled"],
                            pair.pooled,
                            stage=stage,
                            step=step,
                            baseline_cond=baseline_cond,
                            baseline_pooled=baseline_pooled,
                            balance_weight=balance_weight,
                        )
                    else:
                        clip_row = clip_distill_loss(
                            out["prompt_embeds"],
                            pair.cond,
                            out["pooled"],
                            pair.pooled,
                            baseline_cond=baseline_cond,
                            baseline_pooled=baseline_pooled,
                            balance_weight=balance_weight,
                        )
                    term = float(cfg.clip_weight) * clip_row["loss"]
                    clip_sum += float(cfg.clip_weight) * float(clip_row["loss"].detach().item())
                    cos_cond += clip_row["cos_cond"]
                    cos_pooled += clip_row["cos_pooled"]
                    balance_sum += float(clip_row.get("loss_balance") or 0.0)
                    step_delta = [
                        _finite_or_none(clip_row.get(key))
                        for key in (
                            "delta_cos_cond",
                            "delta_cos_pooled",
                            "delta_rel_mse_cond",
                        )
                    ]
                    if all(value is not None for value in step_delta):
                        delta_cond_sum += float(step_delta[0])
                        delta_pooled_sum += float(step_delta[1])
                        delta_mse_sum += float(step_delta[2])
                        delta_terms += 1
                    if feed_post is not None and float(cfg.think_weight) > 0.0:
                        think_row = think_distill_loss(out["hidden_tilde_batched"], feed_post)
                        term = term + float(cfg.think_weight) * think_row["loss"]
                        think_sum += float(cfg.think_weight) * float(
                            think_row["loss"].detach().item()
                        )
                    term = term + router_share
                    router_sum += float(len(window)) * float(router_term.detach().item())
                    total = term if total is None else total + term
                    terms += 1
            if total is None:
                break
            refuse_above: float | None = None
            if recipe is not None and self._lesson_dropped is not recipe:
                refuse_above = RECIPE_LOSS_EXPLOSION_ABS
                if first_accepted_loss is not None:
                    refuse_above = max(
                        refuse_above,
                        float(first_accepted_loss) * RECIPE_LOSS_EXPLOSION_RATIO,
                    )
            row = guard.step(total / max(1, terms), refuse_above=refuse_above)
            n = max(1, terms)
            row.update(
                {
                    "stage": stage,
                    "step": int(step),
                    "cos_cond": round(cos_cond / n, 6),
                    "cos_pooled": round(cos_pooled / n, 6),
                    # every term of the weighted sum, reported apart: the CLIP
                    # half is the only part present in *every* step of both
                    # stages, so it is what a cross-stage progress number can
                    # honestly be measured on (see ``_loss_span``)
                    "loss_clip": round(clip_sum / n, 6),
                    "loss_think": round(think_sum / n, 6),
                    "loss_router": round(router_sum / n, 6),
                    "n_slots": len(self.train_slots),
                    "loss_balance": round(balance_sum / n, 6),
                    # the same cosines with the encoder's own ``""`` taken out:
                    # the only pair of numbers that separates a bridge that
                    # learned the scene from one that learned the constant
                    "delta_cos_cond": (
                        None if not delta_terms else round(delta_cond_sum / delta_terms, 6)
                    ),
                    "delta_cos_pooled": (
                        None if not delta_terms else round(delta_pooled_sum / delta_terms, 6)
                    ),
                    "delta_rel_mse_cond": (
                        None if not delta_terms else round(delta_mse_sum / delta_terms, 6)
                    ),
                }
            )
            if gate and row["refused"] == "":
                # The step is finite, so now ask the only question that matters
                # for a picture: did the conditioning stage B is about to feed
                # the UNet actually get better?
                with torch.no_grad():
                    probe = dict(score_fn() or {})  # type: ignore[misc]
                verdict = guard.check_quality(probe.get("quality"))
                for key in ("cos_cond", "cos_pooled", "quality"):
                    value = _finite_or_none(probe.get(key))
                    row[f"quality_{key}"] = None if value is None else round(value, 6)
                if not verdict["accepted"]:
                    row["refused"] = "quality_regression"
            rows.append(row)
            self.loss_curve.append(row)
            if first_accepted_loss is None and str(row["refused"] or "") == "":
                measured = _finite_or_none(row.get("loss"))
                if measured is not None:
                    first_accepted_loss = measured
            if recipe is not None:
                # The forward value passed, so ask the question the guard alone
                # can answer: did this lesson's backward teach anything at all?
                self._watch_backward_fault(
                    recipe, row, guard, stage=stage, step=step
                )
                self._watch_loss_explosion(recipe, row, guard, stage=stage, step=step)
            if stage == "stage_a1":
                # a worker polls this while the vessel is still thinking, so the
                # counter has to move with every accepted step, not at the end.
                # ``_a1_step_base`` carries the chunks that already finished:
                # without it a chunked walk would report the last chunk's count
                # and the caller would read a 59-step think as 8.
                self.stage_a1_steps = self._a1_step_base + len(rows)
            if gate:
                quality = row.get("quality_quality")
                if (
                    until_cos is not None
                    and quality is not None
                    and float(quality) >= float(until_cos)
                ):
                    self._note(
                        f"stage A-2 stopped early at step {int(step)}: conditioning "
                        f"{float(quality):.3f} clears target {float(until_cos):.3f}"
                    )
                    break
                if guard.consecutive_quality_refusals >= int(cfg.stage_a2_quality_patience):
                    self._note(
                        f"stage A-2 gave up after {int(guard.consecutive_quality_refusals)} "
                        "steps that did not improve the conditioning"
                    )
                    break
            if float(budget_s) > 0.0 and (time.perf_counter() - opened) > float(budget_s):
                self._note(
                    f"stage A-2 stopped at step {int(step)} on its {float(budget_s):g} s "
                    "budget -- the answer is already written and the card is owed"
                )
                break
        return rows

    # ------------------------------------------------------- stage A-1 (think)
    def _stage_a1(self) -> None:
        """Run the pre-think distill; a worker thread must never die silently.

        The walk is cut into :data:`BG_CHUNK_STEPS` chunks that share one Adam and
        one guard -- the same reason the background learner shares them, a fresh
        Adam throws away its moments at every edge -- and every edge is scored
        teacher-free.  The 07:20 box ran this as one long pass and shipped whatever
        its last step left behind: the lesson term climbed 0.147676 -> 1.876302
        (+1,170%) over 59 steps, and every degraded step was still inside the
        weights the render read.  Banking the best edge and putting it back when the
        tail went backwards is what "keep the checkpoint, discard the steps" means
        here; a walk that finished on its best chunk is left byte for byte alone.
        """
        started = time.perf_counter()
        try:
            self._a1_step_base = 0
            self._a1_best = {}
            self._a1_diverged = False
            self.stage_a1_rolled_back = False
            params = self.bank.trainable_parameters(self.train_keys)
            optimizer: "torch.optim.Adam | None" = None
            guard: "JitGuard | None" = None
            if params:
                optimizer = torch.optim.Adam(params, lr=float(self.config.lr))
                guard = JitGuard(
                    self.bank, optimizer, max_grad_norm=self.config.max_grad_norm
                )
            #: Step zero is a best candidate like any other.  The 11:41 box banked
            #  nothing at all on its first pass: the closed form had parked the
            #  bridge at ``loss=0.147633`` and the first chunk threw it to
            #  ``loss=26.676556``, so every edge was refused, there was no snapshot
            #  to ship, and the render got the weights of step 120 with
            #  ``stage_a1_best_step=0`` next to a ``rolled_back=false``.  Seeding
            #  the opening weights is what makes "put the best back" mean something
            #  when the best really was the point the solve landed on.
            opening = self._probe_from_pairs(self._pre_pairs)
            opening_weights = self._host_weights()
            if opening_weights and opening.get("quality") is not None:
                self._a1_best = {
                    "weights": opening_weights,
                    "probe": dict(opening),
                    "steps": 0,
                    "loss": opening.get("loss"),
                }
            #: a solve is a shove, not a start line: Adam's first step moves ``lr``
            #  in whatever direction the gradient points, so a rate tuned for a walk
            #  beginning from nothing is a 4395-norm kick from a point that was
            #  already standing on its answer.  The ramp applies behind a solve and
            #  nowhere else.
            base_lr = float(self.config.lr)
            warmup = int(self.config.stage_a1_warmup_steps_choice())
            behind_solve = bool(self._cond_bridge_solve.get("solved"))
            if behind_solve and warmup > 1 and params:
                self._note(
                    f"stage A-1 comes in over {warmup} steps at {base_lr:.6g}, the "
                    "closed form already landed this bridge once"
                )
            refused_chunks = 0
            streak = int(self.config.stage_a1_divergence_streak_choice())
            remaining = int(self._a1_steps)
            floor_loss: float | None = None
            while remaining > 0:
                chunk = min(BG_CHUNK_STEPS, remaining)
                if optimizer is not None and behind_solve and warmup > 1:
                    reached = int(self._a1_step_base) + int(chunk)
                    ramp = min(1.0, float(reached) / float(warmup))
                    for group in optimizer.param_groups:
                        group["lr"] = base_lr * ramp
                rows = self._train(
                    chunk,
                    self._pre_pairs,
                    stage="stage_a1",
                    optimizer=optimizer,
                    guard=guard,
                )
                remaining -= chunk
                self._a1_step_base += len(rows)
                if not rows:
                    break
                if floor_loss is None:
                    for row in rows:
                        if str(row.get("refused") or "") != "":
                            continue
                        measured = _finite_or_none(row.get("loss_clip"))
                        if measured is not None and measured > 0.0:
                            floor_loss = measured
                            break
                refused = self._a1_note_best(
                    self._probe_from_pairs(self._pre_pairs),
                    steps=int(self._a1_step_base),
                    loss=_last_accepted_loss(rows),
                    floor_loss=floor_loss,
                )
                if refused:
                    refused_chunks += 1
                else:
                    refused_chunks = 0
                # Two chunks in a row that the walk itself refused is not a dip on
                # the way up: the 11:41 pass threw its edge away at step 8 and then
                # spent 112 more steps inside the same hole, every one of them
                # refused and none of them banked, before handing the render the
                # weights of the last.  Stop, and let the best -- which a seeded
                # step zero now always is -- go back out.
                if refused_chunks >= streak:
                    self._note(
                        f"stage A-1 stopped after {int(self._a1_step_base)} steps: "
                        f"{refused_chunks} chunks in a row ran away from their loss, "
                        f"the best edge at step {int((self._a1_best or {}).get('steps') or 0)} "
                        "keeps the draw"
                    )
                    break
                # the answer may have landed while this chunk was training; the
                # cut has to be honoured at the edge as well as inside the walk
                if self._cancel.is_set() or self._think_done.is_set():
                    break
            self.stage_a1_steps = int(self._a1_step_base)
            self._a1_ship_best()
        except Exception as exc:  # pragma: no cover - only a real bug reaches here
            self._a1_error = f"{type(exc).__name__}: {exc}"
            self._note(f"stage A-1 stopped early: {self._a1_error}")
        finally:
            self.stage_a1_sec = round(time.perf_counter() - started, 6)

    def _a1_note_best(
        self,
        probe: "Mapping[str, Any]",
        *,
        steps: int,
        loss: "float | None",
        floor_loss: "float | None",
    ) -> bool:
        """Bank the best-scoring chunk edge of the think-parallel distill.

        The answer is whether this edge was refused as diverged, so the walk can
        count its holes: one refused chunk is a dip, two in a row is a slide, and
        the 11:41 pass ran 14 of them in a row without ever noticing.

        The same host-side discipline as :meth:`_bg_note_best` -- an edge is the
        only place a copy is both cheap and safe, and a card-resident best is gone
        the moment the L2 demote hands the 5070 back -- plus one refusal the walk
        does not need: a chunk whose lesson term has run away from the loss step
        zero accepted is not a candidate best no matter what the raw cosine says,
        because from the floor alone a climb and a blow-up look identical.

        The refusal is the same reading the background walk already uses
        (:func:`chunk_divergence_verdict`), ratio *and* absolute jump, and that is
        not a detail: a fixture bridge opens at a lesson term of 0.000262, so a
        plain ratio judged its first chunk to have run 137x away and banked
        nothing at all for the whole pass, even though the same walk later fell
        back to 0.001242.  What the 07:20 box actually did -- 0.147676 ->
        1.876302 -- clears both terms, so the only thing the absolute term lets
        through is a walk leaving the noise floor.
        """
        try:
            ratio = float(self.config.bg_divergence_loss_ratio_choice())
        except Exception:  # pragma: no cover - a bad knob must not bite
            ratio = float(DEFAULT_BG_DIVERGENCE_LOSS_RATIO)
        blow_up = chunk_divergence_verdict(
            loss_before=floor_loss,
            loss_now=loss,
            loss_ratio=ratio,
        )
        if bool(blow_up["diverged"]):
            self._a1_diverged = True
            self._note(
                f"stage A-1 {blow_up['reason']} after {int(steps)} steps: the best "
                "edge so far keeps the draw"
            )
            return True
        banked = self._a1_best.get("probe") or {}
        if banked and not probe_supersedes(probe, banked):
            return False
        weights = self._host_weights()
        if not weights:
            return False
        self._a1_best = {
            "weights": weights,
            "probe": dict(probe),
            "steps": int(steps),
            "loss": loss,
        }
        return False

    def _a1_ship_best(self) -> None:
        """Put the best chunk edge back when the tail of stage A-1 went backwards.

        The steps that cost more than the banked edge are discarded -- not from the
        loss curve, which stays an honest record of what was measured, but from the
        weights the render and the background learner inherit.  Nothing is judged
        when the banked edge IS the tail: a walk still standing on its best chunk
        pays no re-probe.
        """
        best = self._a1_best or {}
        weights = dict(best.get("weights") or {})
        if not weights:
            return
        probe = dict(best.get("probe") or {})
        if int(best.get("steps") or 0) >= int(self.stage_a1_steps) and not self._a1_diverged:
            return
        try:
            with self._lock:
                self.bank.apply_tensor_payload(weights)
        except (ColdCloneError, RuntimeError) as exc:
            self._note(
                "stage A-1 could not put its best chunk back: "
                f"{type(exc).__name__}: {exc}"
            )
            return
        # the bridge moved back under the identification numbers
        self._eval_row = None
        self.stage_a1_rolled_back = True
        measured = self._probe_from_pairs(self._pre_pairs)
        self._progress(
            "stage_a1",
            "best_chunk",
            fields={
                "rolled_back": True,
                "best_step": int(best.get("steps") or 0),
                "steps": int(self.stage_a1_steps),
                "best_cos_cond": probe.get("cos_cond"),
                "best_delta_cos_cond": probe.get("delta_cos_cond"),
                "best_loss": best.get("loss"),
                "restored_cos_cond": measured.get("cos_cond"),
                "restored_delta_cos_cond": measured.get("delta_cos_cond"),
                "diverged": bool(self._a1_diverged),
            },
        )
        self._note(
            f"stage A-1 discarded the {int(self.stage_a1_steps) - int(best.get('steps') or 0)} "
            f"steps past its best chunk at step {int(best.get('steps') or 0)} "
            f"(cos_cond={float(probe.get('cos_cond') or 0.0):.4f}, "
            f"delta_cos_cond={float(probe.get('delta_cos_cond') or 0.0):.4f})"
        )

    def start_pre_evolve(
        self,
        h_pre: Any,
        user_prompt: str,
        cold_experts: Iterable[Any] | None = None,
        bootstrap_prompts: Iterable[Any] | None = None,
        *,
        threaded: bool = True,
        force_mode: str | None = None,
        warm_experts: Iterable[Any] | None = None,
    ) -> dict[str, Any]:
        """Open phase A and start training while the LLM is still thinking.

        Returns as soon as the mode is decided and (for ``bootstrap`` /
        ``evolve``) the teacher is on the card; the distill itself then runs in
        a daemon thread that re-checks the cancel / ``h_post`` flags at every
        step boundary, so a short think trims it instead of killing it.
        """
        if self.stage != STAGE_NEW:
            raise JitSynthesisError(
                f"a session pre-evolves exactly once, it is already {self.stage!r}"
            )
        cfg = self.config
        batched, provenance = normalize_hidden(h_pre, dim=cfg.anchor_dim)
        limit = cfg.max_pre_tap_tokens
        if limit is not None and int(batched.shape[1]) > int(limit):
            batched = batched[:, -int(limit) :, :]
            self._note(f"prefill tap trimmed to its last {int(limit)} tokens")
        with self._lock:
            # Two copies of the same tap, on purpose.  ``h_pre`` is the tensor
            # the bank trains and conditions on, so it goes to the plane; the
            # nearest-neighbour search reads it back off disk next turn, so it
            # gets the host copy.  Feeding the plane tensor straight to
            # ``bank.route`` from a ``.npy`` on the host is the exact
            # ``mat2 is on cuda:0`` crash this whole pass is fixing.
            self.h_pre = self._cast(batched)
            remembered = self._host(batched)
            self.tap_provenance = provenance
            self.prompt = str(user_prompt or "")
            # A pinned walk re-aims the chapter here, before a single slot name is
            # resolved: the bank knows the eight clones it was taught on, and the
            # experts tonight's prefill fired are somebody else's lesson.
            self.train_slots = self.bank.slots_for(self._aim_cold_experts_at_pin(cold_experts))
            self.train_keys = [self.bank.slots[i].key for i in self.train_slots]
            # The fired experts are a *reference*, never a copy: reading their
            # shape and counts is how a fork gets a parent, and the 125B keeps
            # decoding with the very same bytes.  A row that names no slot
            # degrades to the cold path rather than losing a picture.
            try:
                self.warm_experts = warm_experts_from_rows(warm_experts)
            except L2ForkPoolError as exc:
                self.warm_experts = []
                self._note(f"warm_experts unusable, growing from cold slots: {exc}")
            self.fork_policy = cfg.fork_policy_choice()
            self.decision = self.replay.decide(
                remembered, skip_threshold=cfg.skip_threshold, force=force_mode
            )
            self.mode = str(self.decision.mode)
            self.primary = int(self.bank.route(self.h_pre)["primary"])
            #: one pre-evolve, one set of borrowed graduations
            self._gated_adopted_forks = []
            if self.progressive:
                # The walk belongs to one fork from the first chapter to the last
                # re-draw.  Whatever tonight's prefill happened to fire, the pinned
                # fork goes back on the bank here, before any gate reads it.
                self._resume_progressive_fork()
            background = str(cfg.evolve_strategy) != STRATEGY_INLINE
            pool_ready = self._pool_ready()
            if background and pool_ready and force_mode is None:
                # A fork that already cleared both cosines needs no teacher at
                # all.  This is the second way into ``direct_clip_free``: the
                # replay buffer may still call the scene new, but the pool
                # remembers teaching this domain and graduating it.  A turn the
                # replay already called direct asks the same question, because
                # the fork it needs to draw with is the one that earned the word
                # -- an empty ``fork_id`` here is how a graduated scene ends up
                # drawing from whatever the bank happened to be holding.
                sim, gated = self._gated_match(remembered)
                if gated is not None:
                    self._adopt_fork(gated)
                    self.fork_sim = round(float(sim), 6)
                    self.decision_source = "pool"
                    self.mode = str(MODE_DIRECT)
                    self.decision.mode = str(MODE_DIRECT)
                    self.decision.reasons.append(
                        f"fork {gated.fork_id} is gated_active at cosine "
                        f"{float(sim):.4f}, so phase A and CLIP are both skipped"
                    )
        forced_encoder = bool(cfg.use_default_encoder_choice())
        if self.mode == MODE_DIRECT and not forced_encoder:
            # Nothing will be encoded this turn, so whatever it draws with has to
            # be picked up now: the cached ``""`` is the stick every later delta
            # is measured against, and a blank clone is the one thing a turn with
            # no teacher may never answer with.
            self._empty_baseline_pair()
            blank = self._bank_is_blank()
            #: A rename moved the bank's rows onto tonight's experts.  The weights
            #  came with them -- that part is pinned elsewhere, on purpose -- but
            #  no measurement on this turn says the new routing answers what the
            #  fork was taught on, and 7 of 8 slots moving was exactly how the
            #  07:20 box shipped three chapters of fog.  So this refusal survives
            #  ``force_mode``: an operator forcing the mode forces the draw, not
            #  the evidence.
            retargeted = bool(
                self._bank_retargeted and cfg.direct_slot_match_required_choice()
            )
            #: The adopted fork may carry its own verdict.  A graduation recorded
            #  under the held-out bars that says ``passed: false`` is no evidence
            #  for dropping CLIP; a fork saved before those bars existed carries
            #  no verdict at all and keeps the decision it always got.
            ungraduated = bool(
                cfg.direct_slot_match_required_choice()
                and self._adopted_graduation_doubt()
            )
            #: A graduation belongs to the routing it was measured on.  The 11:41
            #  box graduated F00002 on ``L0/E13..E78``, retargeted the bank onto
            #  ``L0/E86..E413`` a chapter later, wrote that retargeted answer over
            #  the learned file, and so the chapter after it saw matching slot names
            #  and skipped the teacher on a bridge nobody had ever measured.  The
            #  fork itself now carries the slot set it graduated on, and a mismatch
            #  is a refusal no saved file can talk its way out of.
            misbound = bool(
                cfg.direct_slot_match_required_choice()
                and not self._adopted_fork_matches_these_slots()
            )
            #: And the last real measurement wins over any word in the pool.  Turn 3
            #  of that run read ``quality_ok=false`` from its own ledger --
            #  ``nearest_sim 0.9981 >= 0.9200 but distill quality not ok`` -- and a
            #  ``gated_active`` fork name appended after it outvoted the measurement.
            quality_failed = self._measured_quality_failed()
            remembered_delta = self._persisted_delta_cos()
            self.teacher_blend, self.blend_gate = blend_for_turn(
                self.turn_index,
                curve=cfg.blend_curve,
                eval_cos=self.eval_cos,
                eval_cos_pooled=self.eval_cos_pooled,
                mode=self.mode,
                blend_low=cfg.blend_low,
                blend_high=cfg.blend_high,
                delta_cos_cond=remembered_delta,
                delta_gate_cos=cfg.delta_gate_cos_choice(),
                teacher_sample_min=cfg.teacher_sample_min_choice(),
            )
            verdict = dict(self.blend_gate.get("delta_gate") or {})
            if blank:
                # An untrained clone answers with the anchor alone, so a
                # ``teacher_blend`` of 0.0 on top of it is not a CLIP-free draw
                # but a fixed vector: the 07:52 box shipped two chapters of it
                # under two different prompts, byte for byte the same picture.
                verdict = {
                    "delta_cos_cond": verdict.get("delta_cos_cond"),
                    "delta_gate_cos": verdict.get("delta_gate_cos"),
                    "distinct_prompts": verdict.get("distinct_prompts"),
                    "teacher_sample_min": verdict.get("teacher_sample_min"),
                    "trust": 0.0,
                    "passed": False,
                    "blank_bank": True,
                    "reason": (
                        "the RW bank this turn would draw with holds no learned "
                        "conditioning, so dropping the teacher is refused"
                    ),
                }
                self.blend_gate = dict(self.blend_gate)
                self.blend_gate["delta_gate"] = verdict
            elif retargeted:
                verdict = {
                    "delta_cos_cond": verdict.get("delta_cos_cond"),
                    "delta_gate_cos": verdict.get("delta_gate_cos"),
                    "distinct_prompts": verdict.get("distinct_prompts"),
                    "teacher_sample_min": verdict.get("teacher_sample_min"),
                    "trust": 0.0,
                    "passed": False,
                    "slots_retargeted": True,
                    "reason": (
                        "this turn's cold slots moved onto different experts, so "
                        "this bank's answer has never been measured on the routing "
                        "it is about to draw through, and dropping the teacher is "
                        "refused"
                    ),
                }
                self.blend_gate = dict(self.blend_gate)
                self.blend_gate["delta_gate"] = verdict
            elif ungraduated:
                verdict = {
                    "delta_cos_cond": verdict.get("delta_cos_cond"),
                    "delta_gate_cos": verdict.get("delta_gate_cos"),
                    "distinct_prompts": verdict.get("distinct_prompts"),
                    "teacher_sample_min": verdict.get("teacher_sample_min"),
                    "trust": 0.0,
                    "passed": False,
                    "graduation_unproven": True,
                    "reason": (
                        "the fork this turn adopted records a graduation whose "
                        "held-out quality bars were never met, so dropping the "
                        "teacher is refused"
                    ),
                }
                self.blend_gate = dict(self.blend_gate)
                self.blend_gate["delta_gate"] = verdict
            elif misbound:
                verdict = {
                    "delta_cos_cond": verdict.get("delta_cos_cond"),
                    "delta_gate_cos": verdict.get("delta_gate_cos"),
                    "distinct_prompts": verdict.get("distinct_prompts"),
                    "teacher_sample_min": verdict.get("teacher_sample_min"),
                    "trust": 0.0,
                    "passed": False,
                    "graduation_slots_moved": True,
                    "trained_slot_keys": list(self._adopted_trained_slot_keys() or []),
                    "turn_slot_keys": [str(key) for key in self.train_keys],
                    "reason": (
                        "the fork this turn adopted graduated on a different set of "
                        "experts than the ones this turn routes through, so nothing "
                        "it ever measured applies to the answer it is about to draw "
                        "with, and dropping the teacher is refused"
                    ),
                }
                self.blend_gate = dict(self.blend_gate)
                self.blend_gate["delta_gate"] = verdict
            elif quality_failed:
                verdict = {
                    "delta_cos_cond": verdict.get("delta_cos_cond"),
                    "delta_gate_cos": verdict.get("delta_gate_cos"),
                    "distinct_prompts": verdict.get("distinct_prompts"),
                    "teacher_sample_min": verdict.get("teacher_sample_min"),
                    "trust": 0.0,
                    "passed": False,
                    "measured_quality_failed": True,
                    "last_eval_cos": self._last_measured_eval_cos(),
                    "reason": (
                        "the last turn that actually opened the teacher measured this "
                        "state under the distill quality bar, so the CLIP-free word a "
                        "graduated fork holds is worth less than the measurement on "
                        "the ledger and the teacher goes back on the card"
                    ),
                }
                self.blend_gate = dict(self.blend_gate)
                self.blend_gate["delta_gate"] = verdict
            progressive_walk = self.progressive
            if progressive_walk and not (
                blank or retargeted or ungraduated or misbound or quality_failed
            ):
                # Nothing is wrong with this state: a graduated fork would normally
                # close phase A here and draw CLIP-free.  Progressive mode refuses
                # that stop, because the point of the mode is that no single
                # graduation ends the walk -- the picture goes out at the deadline
                # from whatever the walk has reached, and the walk goes on.
                verdict = {
                    **dict(verdict),
                    "trust": 1.0,
                    "passed": bool(verdict.get("passed", True)),
                    "progressive_continues": True,
                    "reason": (
                        "progressive mode keeps phase A open: this chapter ships from "
                        "the newest weights at its deadline and the fork keeps "
                        "teaching underneath, so the first graduation is not the end"
                    ),
                }
                self.blend_gate = dict(self.blend_gate)
                self.blend_gate["delta_gate"] = verdict
            if (
                not blank
                and not retargeted
                and not ungraduated
                and not misbound
                and not quality_failed
                and not progressive_walk
                and (bool(verdict.get("passed", True)) or force_mode is not None)
            ):
                self.clip_skipped = True
                self.stage = STAGE_PRE_DONE
                self._note(
                    "scene already known and the last distill cleared the bar: "
                    "phase A skipped"
                )
                self._progress(
                    "pre_evolve",
                    "encoder_skipped",
                    fields={
                        "fork_id": self.fork_id,
                        "mode": self.mode,
                        "turn": int(self.turn_index),
                        "cos_cond": self.eval_cos,
                        "cos_pooled": self.eval_cos_pooled,
                        "delta_cos_cond": self.blend_gate.get("delta_cos_cond"),
                    },
                )
                return self.report()
            # The mode word claims the last distill cleared the bar, but the bar
            # it cleared was the raw cosine: a bridge that only matched the
            # constant every prompt shares measures 0.78 and draws the same
            # picture for every chapter.  Refuse the shortcut and put the
            # teacher back on the card, which is the only way to measure the
            # empty-condition difference this turn has to stand on.
            self.mode = str(MODE_EVOLVE)
            self.decision.mode = str(MODE_EVOLVE)
            self.decision.reasons.append(
                "refused the shortcut to CLIP-free: "
                f"{str(verdict.get('reason') or 'delta gate failed')}"
            )
            self._note(
                "direct_clip_free refused: %s, so this turn teaches instead of "
                "drawing blind"
                % (
                    "this state's clone was never trained"
                    if blank
                    else (
                        "this turn's cold slots moved onto other experts"
                        if retargeted
                        else (
                            "the fork it adopted graduated on other experts"
                            if misbound
                            else (
                                "the last teacher-backed measurement of this state "
                                "failed its quality bar"
                                if quality_failed
                                else (
                                    "the fork it adopted never passed its held-out "
                                    "graduation bars"
                                    if ungraduated
                                    else (
                                        "this run walks every chapter on one fork and "
                                        "never closes phase A at the first graduation"
                                        if progressive_walk
                                        else "the remembered scoring only matches "
                                        "what every prompt shares"
                                    )
                                )
                            )
                        )
                    )
                )
            )
        if forced_encoder:
            # The flag reads inverted on purpose: asking for the default encoder
            # on a scene the bridge already knows puts the teacher back on the
            # card, which is the control half of the same-seed A/B run.
            self._default_encoder_forced = True
            self._note(
                "the default encoder was asked for by name: this turn draws on the "
                "teacher even where a graduated fork would have skipped it"
            )
        elif self.progressive:
            # The teacher stays on the card underneath -- it collects and scores the
            # pairs the walk needs -- but no CLIP vector is mixed into a picture this
            # mode ships.  An explicit default-encoder request still wins: that flag
            # is an operator's control arm, not an accident of the schedule.
            self.teacher_blend = 0.0
            self.blend_gate = dict(self.blend_gate)
            self.blend_gate["progressive_expert_only"] = True
            self.blend_gate["blend"] = 0.0
            self._note(
                "progressive mode: the picture ships from the expert alone "
                "(teacher_blend 0.0); CLIP keeps teaching underneath"
            )
        steps = int(cfg.bootstrap_steps if self.mode == MODE_BOOTSTRAP else cfg.evolve_steps)
        # Whether the first picture of this scene ships from the expert or from
        # the teacher decides what stage A-1 exists for.  A teacher draw needs no
        # learned weights yet, so the pre-think window may stay empty; an expert
        # draw is standing on exactly those weights, so the same window has to
        # distil while the vessel is still writing.
        try:
            ship_from_expert = bool(cfg.apply_from_first_choice())
        except Exception as exc:  # pragma: no cover - a bad knob must not bite
            self._note(f"apply settings unreadable: {type(exc).__name__}: {exc}")
            ship_from_expert = False
        self.teacher = self._teacher_factory()
        self.teacher_backend = str(getattr(self.teacher, "backend", cfg.teacher))
        # an ``auto`` backend says out loud which teacher it picked and why, so a
        # report never leaves the reader guessing whether CLIP was real
        self._note(getattr(self.teacher, "auto_note", ""))
        self.clip_loaded = True
        self.clip_tensors_read = int(getattr(self.teacher, "tensors_read", 0) or 0)
        self.n_clip_in_checkpoint = int(getattr(self.teacher, "n_clip_tensors", 0) or 0)
        with self._lock:
            seed_started = time.perf_counter()
            # The one window that has a teacher on the card is also the only one
            # that can ask it what nothing means, so the question is put before
            # the lessons are gathered: the pairs behind it are scored against
            # the encoder's own empty answer from the first step.
            self._capture_empty_baseline()
            self._pre_pairs = self._build_pairs(
                self._bootstrap_seed_prompts(bootstrap_prompts)
            )
            self.seed_sec = round(time.perf_counter() - seed_started, 6)
            self.seed_pairs = len(self._pre_pairs)
            self._progress(
                "seed",
                "collected" if self._pre_pairs else "empty",
                fields={
                    "pairs": int(self.seed_pairs),
                    "seed_sec": float(self.seed_sec),
                    "mode": self.mode,
                    "fork_id": self.fork_id,
                    "seeded_from": str(self.warm_from or ""),
                    "warm_experts": len(self.warm_experts),
                    "teacher_backend": self.teacher_backend,
                    "strategy": str(cfg.evolve_strategy),
                    "empty_baseline": str(self.empty_baseline_source or ""),
                },
            )
            if background and pool_ready:
                # Teach afterwards, ship now.  The teacher's own conditioning for
                # this scene (and every bootstrap variation) is parked here so the
                # learner can keep going once the card is free, and the fork that
                # owns that teaching is booked while the encoders are still up.
                self._bg_pairs = list(self._pre_pairs)
                self._register_fork(remembered)
                if ship_from_expert:
                    # The card this turn draws with is the learner's own hand, so
                    # the walk keeps its steps and runs beside the think: every
                    # accepted step lands in the same bank the render reads, and
                    # stage A-2 continues from there instead of starting cold.
                    self._note(
                        f"{cfg.evolve_strategy}: draw one ships from the expert, so "
                        "stage A-1 distils beside the think and the render inherits it"
                    )
                else:
                    steps = 0
                    self._note(
                        f"{cfg.evolve_strategy}: draw one ships on the teacher, "
                        "the fork matures after the render"
                    )
        self._a1_steps = steps
        self._a1_open = time.perf_counter()
        if steps <= 0:
            self.stage = STAGE_PRE_DONE
            self._note("stage A-1 asked for zero steps")
            return self.report()
        if threaded:
            self._threaded = True
            self._thread = threading.Thread(
                target=self._stage_a1, name="xmoe-jit-stage-a1", daemon=True
            )
            self.stage = STAGE_PRE_RUNNING
            self._thread.start()
        else:
            self._stage_a1()
            self.stage = STAGE_PRE_DONE
        return self.report()

    def pre_running(self) -> bool:
        """True while the stage A-1 thread is still distilling."""
        return self.stage == STAGE_PRE_RUNNING and bool(
            self._thread is not None and self._thread.is_alive()
        )

    def notify_think_done(self, h_post: Any = None) -> dict[str, Any]:
        """Tell a running stage A-1 that the vessel settled; it stops at the
        next step boundary."""
        if h_post is not None:
            self.h_post = self._cast(
                normalize_hidden(h_post, dim=self.config.anchor_dim)[0]
            )
        self._think_done.set()
        return {"stage": self.stage, "think_done": True, "stage_a1_steps": self.stage_a1_steps}

    # ------------------------------------------------------ stage A-2 (finish)
    def _release_teacher(self) -> float:
        """Drop CLIP right now -- phase B must never share the card with it."""
        started = time.perf_counter()
        if self.teacher is not None:
            try:
                self.teacher.close()
            except Exception as exc:  # pragma: no cover - close must not block
                self._note(f"teacher close() raised: {exc}")
            self.clip_tensors_read = int(getattr(self.teacher, "tensors_read", 0) or 0)
            self.teacher = None
        release_card()
        return round(time.perf_counter() - started, 6)

    def _probe_quality(self) -> dict[str, Any]:
        """Score the conditioning stage B is about to feed the UNet, right now.

        The gate has to measure what the renderer consumes -- the cross-attention
        embeds and the pooled ADM input -- and nothing else.  A step that lowers
        the weighted loss while sliding either cosine down is a step that would
        have drawn a worse picture, and "never worse than plain CLIP" is the one
        promise this pipeline is not allowed to break.  ``quality`` is the worse
        of the two, so it cannot be carried by a strong embeds half alone.

        The empty-condition difference rides along as a *reported* number rather
        than a gate here: a step accepted on the raw cosines is still a step that
        cannot make a picture worse, while the question "is any of this worth
        drawing without CLIP at all" is asked once per turn, where dropping the
        teacher is the actual decision (see :meth:`_capture_empty_baseline`).
        """
        if self.h_pre is None or self.teacher_target is None:
            return {"loss": None, "cos_cond": None, "cos_pooled": None, "quality": None}
        out = self.bank.condition(self.primary, self.h_pre)
        baseline = self._empty_baseline_pair()
        measured = clip_distill_loss(
            out["prompt_embeds"],
            self.teacher_target[0],
            out["pooled"],
            self.teacher_target[1],
            baseline_cond=None if baseline is None else baseline[0],
            baseline_pooled=None if baseline is None else baseline[1],
            balance_weight=self.config.distill_balance_weight_choice(),
        )
        cos_cond = _finite_or_none(measured["cos_cond"])
        cos_pooled = _finite_or_none(measured["cos_pooled"])
        delta_cos_cond = measured.get("delta_cos_cond")
        delta_cos_pooled = measured.get("delta_cos_pooled")
        delta_rel_mse_cond = measured.get("delta_rel_mse_cond")
        quality = None
        if cos_cond is not None and cos_pooled is not None:
            quality = min(float(cos_cond), float(cos_pooled))
        return {
            "loss": _finite_or_none(measured["loss"].detach().item()),
            "cos_cond": cos_cond,
            "cos_pooled": cos_pooled,
            "delta_cos_cond": _finite_or_none(delta_cos_cond),
            "delta_cos_pooled": _finite_or_none(delta_cos_pooled),
            "delta_rel_mse_cond": _finite_or_none(delta_rel_mse_cond),
            "quality": quality,
        }

    def _capture_negative(self) -> None:
        """Encode the negative prompt while the teacher can still see it.

        Stage B draws without CLIP, so its CFG branch would otherwise fall back
        to zero-filled embeds forever.  The one turn that had a teacher on the
        card is the only chance to ask it what "not this" looks like.
        """
        if self.teacher is None or not str(self.negative_prompt or "").strip():
            return
        encode = getattr(self.teacher, "encode_negative", None)
        if encode is None:
            return
        try:
            with torch.no_grad():
                cond, pooled = encode(str(self.negative_prompt))
            self.neg_target = (self._cast(cond), self._cast(pooled))
        except Exception as exc:  # pragma: no cover - a real encoder, a real hiccup
            self._note(
                f"negative prompt conditioning unavailable: {type(exc).__name__}: {exc}"
            )

    # --------------------------------- the encoder's own answer for nothing
    def _empty_baseline_file(self) -> Path | None:
        """Where the encoder's own ``""`` lives, beside the bank and the replay."""
        if self.state_dir is None:
            return None
        return self.state_dir / EMPTY_BASELINE_FILENAME

    def _empty_baseline_from_disk(self) -> tuple[torch.Tensor, torch.Tensor] | None:
        """Read a cached ``""`` back, or ``None`` when this state never cached one."""
        where = self._empty_baseline_file()
        if where is None or not Path(where).exists():
            return None
        try:
            from safetensors.torch import load_file

            payload = load_file(str(where))
        except Exception as exc:  # pragma: no cover - a corrupt cache is not fatal
            self._note(f"saved empty baseline unreadable: {type(exc).__name__}: {exc}")
            return None
        cond = payload.get("cond")
        pooled = payload.get("pooled")
        if not isinstance(cond, torch.Tensor) or not isinstance(pooled, torch.Tensor):
            self._note("saved empty baseline holds no cond / pooled pair")
            return None
        return cond, pooled

    def _empty_baseline_is_cached(self) -> bool:
        """Whether an empty-condition row exists for this state, in memory or on disk.

        The row is a measuring stick -- the loss, the difference, the gate -- and a
        draw that pushed against plain zeros is the healthy case.  Saying so out
        loud in the render row is what lets a reader tell "this state never cached
        one" from "one exists and the branch still declined it", which is exactly
        the question the burned images of the 8002 rerun asked.
        """
        if self.empty_baseline is not None:
            return True
        where = self._empty_baseline_file()
        return bool(where is not None and Path(where).is_file())

    def _write_empty_baseline(self) -> bool:
        """Park the captured ``""`` on disk, once, temp -> ``os.replace``.

        The turn that needs it is the turn that never opens the encoder, so the
        answer has to outlive the turn that asked for it.  Nothing is written for
        a teacher that has no such answer: a synthetic stand-in reads the hidden
        state it was handed, so its ``""`` is one more scene code and caching it
        would be caching a prompt under another name.
        """
        where = self._empty_baseline_file()
        if where is None or self.empty_baseline is None:
            return False
        try:
            from safetensors.torch import save_file

            payload = {
                "cond": self._host(self.empty_baseline[0]).to(torch.float32).contiguous(),
                "pooled": (
                    self._host(self.empty_baseline[1]).to(torch.float32).contiguous()
                ),
            }
            staging = Path(f"{where}.tmp")
            save_file(payload, str(staging), metadata={"format": "pt"})
            os.replace(staging, where)
        except Exception as exc:  # pragma: no cover - a lost cache costs the next turn
            self._note(f"empty baseline could not be saved: {type(exc).__name__}: {exc}")
            return False
        return True

    @staticmethod
    def _taps_agree(
        first: tuple[torch.Tensor, torch.Tensor] | None,
        second: tuple[torch.Tensor, torch.Tensor] | None,
    ) -> float | None:
        """The worse cosine between two encodings of the very same bytes.

        ``None`` means the two cannot be compared at all, which is a polite way
        of saying "this teacher cannot be asked the same question twice".
        """
        if first is None or second is None:
            return None
        worst: float | None = None
        for left, right in zip(first, second):
            if not isinstance(left, torch.Tensor) or not isinstance(right, torch.Tensor):
                return None
            if tuple(left.shape) != tuple(right.shape) or int(left.shape[-1]) < 2:
                return None
            sims = F.cosine_similarity(left.float(), right.float(), dim=-1)
            value = float(sims.mean().detach().item())
            if not math.isfinite(value):
                return None
            worst = value if worst is None else min(worst, value)
        return worst

    def _capture_empty_baseline(self) -> None:
        """Ask the teacher -- once, while it is on the card -- what nothing means.

        Classifier-free guidance is a subtraction: ``uncond + cfg * (cond -
        uncond)``.  Hand it zeros for ``uncond`` and the amplification lands on
        whatever every prompt already shares.  On a real text tower that is a
        large part of the tensor -- the BOS row alone sits at several times the
        RMS of a row carrying a word -- so a bridge that learned the constant and
        nothing else draws every chapter with the same fixed line art, which is
        exactly what the box measured (``cos_cond`` 0.777, ``teacher_blend`` 0.0,
        two prompts, one picture).  The encoder's own answer for ``""`` is the
        honest constant, and this turn -- the one with the teacher up -- is the
        only turn that can ask for it.

        So the question is put twice, under two different scene codes.  A text
        tower reads bytes and answers twice with the same rows, and those rows
        are worth caching; a teacher that reads the hidden state it was handed
        answers a different question every time, and nothing is cached.  Either
        way the cost is two encodes inside a window that already had a teacher
        open, never a second load.
        """
        if self.teacher is None or self.empty_baseline is not None:
            return
        cfg = self.config
        device, dtype = self._plane()
        try:
            with torch.no_grad():
                first = self._target_for(
                    "",
                    synthetic_tap("", dim=cfg.anchor_dim, device=device, dtype=dtype),
                )
                second = self._target_for(
                    "",
                    synthetic_tap(
                        "",
                        dim=cfg.anchor_dim,
                        salt="empty_probe",
                        device=device,
                        dtype=dtype,
                    ),
                )
        except Exception as exc:  # pragma: no cover - a teacher hiccup is not fatal
            self._note(
                "the empty-condition baseline is unavailable: "
                f"{type(exc).__name__}: {exc}"
            )
            self.empty_baseline_probe = {"measured": False, "stable": False}
            return
        agreement = self._taps_agree(first, second)
        stable = agreement is not None and float(agreement) >= float(
            EMPTY_BASELINE_STABLE_COS
        )
        self.empty_baseline_probe = {
            "measured": agreement is not None,
            "agreement": None if agreement is None else round(float(agreement), 6),
            "stable": bool(stable),
            "bar": round(float(EMPTY_BASELINE_STABLE_COS), 6),
        }
        if not stable:
            self._note(
                "this teacher answers a different question per scene code, so it has "
                "no empty-condition baseline to hand a CLIP-free draw"
            )
            return
        self.empty_baseline = first
        self.empty_baseline_source = "teacher"

    def _adopted_graduation_doubt(self) -> bool:
        """Did the fork this turn adopted write down a failed graduation verdict?

        ``direct_clip_free`` trusts a ``gated_active`` word that was written on an
        earlier turn, possibly by a build whose gate read one in-sample cosine.  A
        fork graduated under the held-out bars carries the whole verdict in its
        metadata, so a recorded ``passed: false`` is read back here and the teacher
        goes on the card; a fork with no verdict recorded -- born before those bars
        -- is answered exactly as it always was.
        """
        if not self.fork_id:
            return False
        try:
            record = self.pool.get(str(self.fork_id))
        except (L2ForkPoolError, ColdCloneError):
            return False
        meta = getattr(record, "meta", None)
        if not isinstance(meta, dict):
            return False
        verdict = meta.get("graduation_quality")
        return isinstance(verdict, dict) and verdict.get("passed") is False

    def _adopted_trained_slot_keys(self) -> "tuple[str, ...] | None":
        """The experts the fork this turn adopted was actually graduated on.

        ``None`` means the fork was booked before slot binding was recorded at all
        -- a fork written by an older build -- and the answer is the one that run
        always got: no opinion, no refusal.  An empty list is different and means
        something: the fork recorded a graduation with no routing at all.
        """
        if not self.fork_id:
            return None
        try:
            record = self.pool.get(str(self.fork_id))
        except (L2ForkPoolError, ColdCloneError):
            return None
        meta = getattr(record, "meta", None)
        if not isinstance(meta, dict) or "trained_slot_keys" not in meta:
            return None
        rows = meta.get("trained_slot_keys")
        if not isinstance(rows, (list, tuple)):
            return None
        return tuple(sorted(str(value) for value in rows))

    def _adopted_fork_matches_these_slots(self) -> bool:
        """Is this turn's routing the routing the adopted fork was graduated on?

        Slot names are how a clone's rows are addressed, so a graduation is only
        evidence about the answer that routes through them.  The comparison is a
        set, not a count: eight slots moving to eight different experts still
        "looks like eight slots", which is exactly how the 11:41 run read as fine.
        """
        trained = self._adopted_trained_slot_keys()
        if trained is None:
            return True
        return set(trained) == {str(key) for key in self.train_keys}

    def _last_measured_eval_cos(self) -> "float | None":
        """The last cosine a teacher-backed turn actually recorded, or ``None``."""
        try:
            ledger = self.replay.quality()
        except (ColdCloneError, OSError, RuntimeError, TypeError, ValueError):
            return None
        if not isinstance(ledger, dict):
            return None
        return _finite_or_none(ledger.get("last_eval_cos"))

    def _measured_quality_failed(self) -> bool:
        """Did the most recent real measurement of this state fail its bar?

        ``direct_clip_free`` is a claim about tomorrow made out of yesterday's
        teacher run, and the ledger is where that run wrote its answer.  A ledger
        with no measurement yet has no opinion -- the first turn of a scene is not
        refused for want of evidence it could not have had -- but a measurement
        that came in under the bar outranks any ``gated_active`` word the pool
        still happens to hold for the same cosine.
        """
        try:
            ledger = self.replay.quality()
        except (ColdCloneError, OSError, RuntimeError, TypeError, ValueError):
            return False
        if not isinstance(ledger, dict):
            return False
        return (
            _finite_or_none(ledger.get("last_eval_cos")) is not None
            and not bool(ledger.get("quality_ok"))
        )

    def _demote_broken_graduations(self) -> dict[str, Any]:
        """Take the CLIP-free word back off a fork reality just contradicted.

        Graduation is a promise about the next draw; the only thing that can keep
        the promise honest is the next draw that opens the teacher.  When that
        measurement comes in far under the bars the fork passed to graduate -- the
        11:41 box measured ``delta_cos_cond`` -0.121185 and
        ``delta_rel_mse_cond`` 172.508 on a fork that had graduated at 0.99 -- the
        fork goes back to ``maturing`` and stays in the pool, so the chapters
        behind it teach again instead of queueing behind a broken bridge that keeps
        vouching for itself.
        """
        if not self._gated_adopted_forks or self.eval_cos is None:
            return {"demoted": [], "reason": ""}
        floor = self.config.fork_demote_delta_floor_choice()
        ceiling = self.config.fork_demote_rel_mse_ceiling_choice()
        delta = _finite_or_none(self.eval_delta_cos)
        rel_mse = _finite_or_none(self.eval_delta_rel_mse_cond)
        reasons = []
        if delta is not None and delta < floor:
            reasons.append(f"delta_cos_cond {round(delta, 6)} is under {round(floor, 6)}")
        if rel_mse is not None and rel_mse > ceiling:
            reasons.append(
                f"delta_rel_mse_cond {round(rel_mse, 6)} is over {round(ceiling, 6)}"
            )
        if not reasons:
            return {"demoted": [], "reason": ""}
        why = "; ".join(reasons)
        demoted: list[str] = []
        for fork_id in list(self._gated_adopted_forks):
            try:
                record = self.pool.get(fork_id)
                if record is None or record.state != STATE_GATED_ACTIVE:
                    continue
                self.pool.mark(
                    fork_id,
                    STATE_MATURING,
                    note=f"measured against the teacher and broke: {why}",
                )
                demoted.append(fork_id)
            except (L2ForkPoolError, ColdCloneError, OSError) as exc:
                self._note(f"fork {fork_id} could not be demoted: {exc}")
                continue
        if not demoted:
            return {"demoted": [], "reason": why}
        try:
            self.pool.save()
        except (L2ForkPoolError, ColdCloneError, OSError) as exc:
            self._note(f"the demote of {', '.join(demoted)} could not be persisted: {exc}")
        self._progress(
            "finalize",
            "fork_demoted",
            fields={
                "fork_ids": demoted,
                "from": STATE_GATED_ACTIVE,
                "to": STATE_MATURING,
                "eval_cos": self.eval_cos,
                "delta_cos_cond": delta,
                "delta_rel_mse_cond": rel_mse,
                "delta_floor": floor,
                "rel_mse_ceiling": ceiling,
                "reason": why,
            },
        )
        self._note(
            f"fork {', '.join(demoted)} goes back to maturing: {why}, so the next "
            "chapter teaches rather than trusting it to skip CLIP"
        )
        return {"demoted": demoted, "reason": why}

    def _empty_baseline_pair(self) -> tuple[torch.Tensor, torch.Tensor] | None:
        """The cached ``""``, lifted onto whatever plane the bridge trains on.

        Read lazily so a ``direct_clip_free`` turn -- which never opens an encoder
        at all -- still gets a real unconditional branch.  The plane can move
        between turns, so the host original is kept and one copy per plane is
        cached beside it.
        """
        if self.empty_baseline is None:
            loaded = self._empty_baseline_from_disk()
            if loaded is None:
                return None
            self.empty_baseline = loaded
            if not self.empty_baseline_source:
                self.empty_baseline_source = "disk"
        key = "%s|%s" % self._plane()
        cached = self._empty_baseline_plane.get(key)
        if cached is not None:
            return cached
        try:
            moved = (self._cast(self.empty_baseline[0]), self._cast(self.empty_baseline[1]))
        except (RuntimeError, ValueError) as exc:  # pragma: no cover - a lost plane
            self._note(f"empty baseline cannot reach the training plane: {exc}")
            return None
        self._empty_baseline_plane[key] = moved
        return moved

    # ---------------------------------------------- closed-form bridge priming
    def _fork_bridge(self, clone: int) -> Any:
        """The bridge behind one clone, when it is the closed-form kind."""
        bridge = getattr(self.bank.interfaces[int(clone)], "bridge", None)
        if bridge is None or not hasattr(bridge, "fit_closed_form"):
            return None
        return bridge

    def _cond_bridge_rows(
        self,
        clone: int,
        pairs: Sequence[ScenePair],
        bridge: Any,
        baseline: "tuple[Any, Any] | None",
    ) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
        """Feature rows and answer rows for the same scenes, in step with each other.

        The feature is the exact tensor the bridge is about to be handed -- the
        tap after the anchor adapter and its LoRA -- so what the ridge fits is
        what a draw will feed it, not a guess made from the raw tap.  The answer
        is ``T - T_empty``, the same subtraction the loss and the gate read; a
        row whose teacher does not already carry this bridge's widths is dropped
        rather than stretched, because a token count that moved is a question
        nobody asked.
        """
        bank = self.bank
        device = bank.anchor_rw[int(clone)].down.weight.device
        features: list[torch.Tensor] = []
        answers: list[torch.Tensor] = []
        for pair in pairs:
            teacher_cond, teacher_pooled = pair.cond, pair.pooled
            if not isinstance(teacher_cond, torch.Tensor):
                continue
            if not isinstance(teacher_pooled, torch.Tensor):
                continue
            if int(teacher_cond.numel()) != int(bridge.cond_width):
                continue
            if int(teacher_pooled.numel()) != int(bridge.pooled_dim):
                continue
            batched, _ = normalize_hidden(pair.tap, dim=bank.anchor_dim)
            batched = batched.to(bank.anchor_rw[int(clone)].down.weight)
            hidden_tilde, _ = bank.anchor_rw[int(clone)](batched)
            feed, _ = bank.interfaces[int(clone)].apply_anchor(hidden_tilde)
            features.append(
                cond_bridge_feature_rows(feed, int(bridge.n_prompt_tokens))[0].to(device)
            )
            head = teacher_cond.detach().to(device=device, dtype=torch.float32).reshape(-1)
            tail = teacher_pooled.detach().to(device=device, dtype=torch.float32).reshape(-1)
            if baseline is not None:
                head = head - baseline[0].detach().to(
                    device=device, dtype=torch.float32
                ).reshape(-1)
                tail = tail - baseline[1].detach().to(
                    device=device, dtype=torch.float32
                ).reshape(-1)
            answers.append(torch.cat((head, tail), dim=0))
        return features, answers

    def _prime_cond_bridge_closed_form(self, pairs: Sequence[ScenePair]) -> dict[str, Any]:
        """Solve the ridge a fork bridge answers from, once per set of scenes.

        Both learners reach this through :meth:`_train`, and both would otherwise
        spend their budget climbing out of a zero output: the box measured a
        ``val delta_cos_cond`` of 0.002 after a whole turn of descent.  A dual
        ridge over the empty-condition difference is milliseconds and is already
        an answer, so step zero starts there and learning only adds what the
        closed form could not express.

        Scenes are taken with each *distinct prompt* first.  Twelve draws of one
        chapter summary teach a ridge one question, and the collapse this is
        written against was always the question nobody had asked yet.  The solve
        runs under ``no_grad`` -- it is an initial answer, not a step -- and it
        can never end a turn: whatever it cannot do it declines and notes.
        """
        report: dict[str, Any] = {"primed": 0, "reason": ""}
        forks = {
            int(clone): self._fork_bridge(int(clone)) for clone in self.train_slots
        }
        forks = {
            clone: bridge for clone, bridge in forks.items() if bridge is not None
        }
        if not forks:
            report["reason"] = "no closed-form bridge"
            return report
        # A closed form that is already installed is the ground the walk is
        # standing on: re-solving it moves the answer basis out from under a
        # residual trained against the old one, which rebuilds the turn instead
        # of stepping it, so only a bridge still waiting for an answer is solved.
        clones = sorted(
            clone for clone, bridge in forks.items() if not bool(bridge.solved)
        )
        if not clones:
            report["reason"] = "closed form already installed"
            return report
        if not pairs:
            report["reason"] = "no scenes"
            return report
        fingerprint = hashlib.sha1(
            ("%s|%s" % (
                "|".join(str(pair.prompt or "") for pair in pairs),
                self._empty_baseline_pair() is not None,
            )).encode("utf-8")
        ).hexdigest()[:16]
        if self._cond_bridge_prime.get("fingerprint") == fingerprint:
            report["reason"] = "scenes unchanged"
            return report
        self._cond_bridge_prime["fingerprint"] = fingerprint
        baseline = self._empty_baseline_pair()
        if baseline is not None:
            probe = forks[clones[0]]
            if int(baseline[0].numel()) != int(probe.cond_width) or int(
                baseline[1].numel()
            ) != int(probe.pooled_dim):
                self._note(
                    "the cached empty answer does not fit this bridge geometry; "
                    "solving the ridge against the raw rows"
                )
                baseline = None
        ordered: list[ScenePair] = []
        seen: set[str] = set()
        for distinct_first in (True, False):
            for pair in pairs:
                key = str(pair.prompt or "")
                if key and key in seen:
                    continue
                if distinct_first and not key:
                    continue
                if key:
                    seen.add(key)
                ordered.append(pair)
        if not ordered:
            ordered = list(pairs)
        with torch.no_grad():
            for clone in clones:
                bridge = forks[clone]
                features, answers = self._cond_bridge_rows(
                    clone, ordered, bridge, baseline
                )
                if not features:
                    report["reason"] = "no row at this geometry"
                    continue
                solved = bridge.fit_closed_form(
                    torch.stack(features),
                    torch.stack(answers),
                    baseline=baseline,
                    step_rate=self.config.lr,
                    loo_ceiling=self.config.closed_form_loo_ceiling_choice(),
                )
                if float(bridge.alpha.detach().item()) == 0.0:
                    # Open the gate.  A fork bridge multiplies an answer that is
                    # exactly zero until the ridge or the walk fills it, so a
                    # gate parked at zero is a double zero: the gradient of the
                    # gate is proportional to a delta of zero, the residual
                    # cannot move the loss while the gate is shut, every step is
                    # refused and the turn ends with ``cos_cond = 0`` -- what the
                    # 8002 box measured for a Perceiver that had nothing to say.
                    # Opening it costs nothing, because the delta is still zero,
                    # so the conditioning is still the anchor; where the ridge
                    # solved it is already the answer the walk would in the end
                    # learn, which makes every measured step an improvement on
                    # something instead of on silence.
                    bridge.alpha.data.fill_(1.0)
                self._cond_bridge_solve = dict(solved, clone=int(clone))
                report["primed"] += 1
                self._note(
                    "closed form primed from %d scenes: %s" % (
                        int(solved.get("rows") or 0),
                        json.dumps(
                            {
                                key: solved.get(key)
                                for key in (
                                    "solved",
                                    "lambda",
                                    "output_rank",
                                    "flat_cos_cond",
                                    "flat_cos_pooled",
                                    "mean_floor",
                                    "loo_relative_error",
                                    "loo_relative_ratio",
                                    "overfit_skipped",
                                    "reason",
                                )
                            }
                        ),
                    )
                )
        return report

    def _distinct_teacher_prompts(self) -> int:
        """How many *different* scenes the teacher was actually asked about.

        Two draws of one chapter summary are one lesson, not two.  Counting rows
        instead of questions is what let a pair of prompts promote a run to
        CLIP-free and then collapse on the first chapter it had never been taught.

        The ledger counts as much as this turn's own pairs do.  A bridge trained
        on nine questions in chapter one has learned nine scenes even when chapter
        two only re-asks one of them, and the replay file is what carries that
        fact across a turn boundary -- without it the sample bar fell back to
        however many sentences the *current* chapter happened to repeat, so a run
        that had been taught nine times starved at ``2 prompts, need 4`` forever.
        A turn with an empty ledger answers exactly the count it always answered.
        """
        seen: set[str] = set()
        for source in (self._pre_pairs, self._bg_pairs):
            for pair in source:
                text = str(getattr(pair, "prompt", "") or "").strip()
                if text:
                    seen.add(text.lower())
        for item in self.replay.all():
            text = str(getattr(item, "prompt", "") or "").strip()
            if text:
                seen.add(text.lower())
        return len(seen)

    def _remember_delta(self, probe: "Mapping[str, Any] | None") -> dict[str, Any]:
        """Carry a measured empty-condition difference to every later reader.

        ``delta_cos_cond`` is the number a later turn quotes when it decides
        whether a draw may skip the teacher.  Only stage A-2 and the pre-draw
        apply used to be allowed to say it, so a background chunk could measure
        it, watch it clear the bar and graduate the bridge while the ledger went
        on holding the value from before that walk: the next chapter then refused
        ``direct_clip_free`` on a stale number while the weights on disk already
        answered.  Every measurement now lands in the session fields and in the
        replay ledger, and graduation carries it into the fork as well, so the
        value survives a chunk, a turn and a process.
        """
        measured = {
            "delta_cos_cond": _finite_or_none((probe or {}).get("delta_cos_cond")),
            "delta_cos_pooled": _finite_or_none((probe or {}).get("delta_cos_pooled")),
            "delta_rel_mse_cond": _finite_or_none((probe or {}).get("delta_rel_mse_cond")),
        }
        if all(value is None for value in measured.values()):
            return measured
        self._delta_ledger_dirty = True
        if measured["delta_cos_cond"] is not None:
            self.eval_delta_cos = measured["delta_cos_cond"]
        if measured["delta_cos_pooled"] is not None:
            self.eval_delta_cos_pooled = measured["delta_cos_pooled"]
        if measured["delta_rel_mse_cond"] is not None:
            self.eval_delta_rel_mse_cond = measured["delta_rel_mse_cond"]
        try:
            self.replay.record_delta(
                measured["delta_cos_cond"],
                measured["delta_cos_pooled"],
                measured["delta_rel_mse_cond"],
            )
        except JitReplayError as exc:
            self._note(
                f"the empty-condition difference could not join the ledger: {exc}"
            )
        return measured

    def _persisted_delta_cos(self) -> float | None:
        """The newest empty-condition difference this state ever measured.

        A ``direct_clip_free`` draw has no teacher and therefore no probe of its
        own, yet it is the draw that dropped the teacher entirely.  The replay
        ledger carries the last measurement made while a baseline existed, and
        that is the number the drop has to stand on.  The ledger's own newest
        word comes before any single row: a row remembers the turn it was added
        in, while the ledger remembers the last walk of any kind, including a
        background graduation that never added a row of its own.
        """
        candidates: list[Any] = [self.eval_delta_cos, self.replay.last_delta_cos]
        graduated = self.pool.get(self.fork_id)
        if graduated is not None and isinstance(graduated.meta, dict):
            # a fork adopted from the pool remembers the difference it graduated
            # on, which is the number this turn stands on even when every replay
            # row was written before that graduation
            candidates.append(graduated.meta.get("delta_cos_cond"))
        candidates.extend(
            (getattr(item, "meta", None) or {}).get("eval_delta_cos")
            for item in reversed(self.replay.all())
        )
        for value in candidates:
            if value is None:
                continue
            try:
                number = float(value)
            except (TypeError, ValueError):
                continue
            if math.isfinite(number):
                return number
        return None

    def _delta_gate(self, delta_cos: float | None = None) -> dict[str, Any]:
        """The verdict for this turn's delta, with the counts read from the turn.

        A turn that measured no delta gets no objection -- the bar only bites
        where the baseline exists, which is precisely where the old raw cosine
        could lie.
        """
        value = self.eval_delta_cos if delta_cos is None else delta_cos
        counted = None if value is None else self._distinct_teacher_prompts()
        return delta_gate_verdict(
            value,
            counted,
            delta_gate_cos=self.config.delta_gate_cos_choice(),
            teacher_sample_min=self.config.teacher_sample_min_choice(),
        )

    def _uncond_branch(
        self, cond: torch.Tensor, pooled: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """What stage B pushes *away* from, in order of who knows best.

        A remembered negative prompt is the most specific answer there is, and the
        only one a renderer can be held to.  Failing that, the answer is zeros:
        what an unconditional branch has always been here, and what every picture
        this pipeline ever drew was graded against.  The encoder's own ``""`` is
        *not* in that branch by default -- it is a constant of the text tower, not
        a picture, and handing it over burned every image of a turn on the real box
        (final image rms 1.18 -> 2.02, clipped low pixels 295k -> 1.28M, on a draw
        that used the teacher itself).  It measures: the empty-condition difference,
        the distilled loss and the gate that decides whether CLIP may be dropped at
        all.  :meth:`JitSynthesisConfig.uncond_empty_baseline_choice` is the opt-in
        for a turn that wants it in the branch as well.
        """
        uncond_cond = torch.zeros_like(cond)
        uncond_pooled = torch.zeros_like(pooled)
        self.uncond_source = "zeros"
        remembered = (
            self._empty_baseline_pair()
            if self.config.uncond_empty_baseline_choice()
            else None
        )
        for source, pair in (("negative", self.neg_target), ("empty_baseline", remembered)):
            if pair is None:
                continue
            try:
                fitted_cond = self._fit_like(pair[0], cond)
                fitted_pooled = self._fit_like(pair[1], pooled)
            except (RuntimeError, ValueError) as exc:  # pragma: no cover - resample
                self._note(
                    f"{source} conditioning unusable: {type(exc).__name__}: {exc}"
                )
                continue
            if fitted_cond is not None and fitted_pooled is not None:
                uncond_cond, uncond_pooled = fitted_cond, fitted_pooled
                self.uncond_source = source
                break
        return uncond_cond, uncond_pooled

    @staticmethod
    def _prompt_phrases(text: str) -> list[str]:
        """Phrases worth asking a teacher about, cut from the text in hand.

        No model, no modality, no vocabulary: the split is on ordinary sentence
        punctuation and a row survives only when it is a phrase rather than a
        paragraph.  A chapter brief therefore seeds a dozen one-line questions for
        free, which is the whole point of opening an encoder once instead of twice.
        """
        rows: list[str] = []
        for chunk in re.split(r"[.!?\n;:]+", str(text or "")):
            piece = " ".join(str(chunk or "").split())
            if not piece or len(piece) > 80:
                continue
            if not 1 <= len(piece.split()) <= 7:
                continue
            rows.append(piece)
        return rows

    def _bootstrap_seed_prompts(self, given: Iterable[Any] | None) -> list[str]:
        """Fill the one teacher window a turn gets with the variety it was handed.

        The rows the caller named keep their order and are never trimmed -- three
        named prompts stay three, and a turn that named none names none.  Behind
        them come phrases cut from the prompt itself, then a fixed set of general
        contrast rows, up to ``bootstrap_seed_max`` of them in total.  Nothing is
        loaded to do it: the teacher this turn already opened, and paying for a
        dozen short encodes now is what stops the bridge memorising one averaged
        vector and shipping that as a style for the rest of the book.

        The extras are only asked for when an empty-condition baseline exists,
        because that is the only state in which the extra rows change a decision.
        A teacher with no baseline keeps exactly the pairs it always kept.
        """
        rows = [str(raw) for raw in (given or ())]
        if self.mode != MODE_BOOTSTRAP or self.empty_baseline is None:
            return rows
        seen = {" ".join(str(row or "").split()).lower() for row in rows}
        seen.add(" ".join(str(self.prompt or "").split()).lower())
        want = max(len(rows), max(1, int(self.config.bootstrap_seed_max_choice())))
        for piece in self._prompt_phrases(self.prompt) + list(BOOTSTRAP_CONTRAST_PHRASES):
            if len(rows) >= want:
                break
            marker = " ".join(piece.split()).lower()
            if marker in seen:
                continue
            seen.add(marker)
            rows.append(piece)
        return rows

    # ------------------------------------------------ learning-fork bookkeeping
    def _register_fork(self, remembered: Any) -> str:
        """Book this scene as a child of the clone the prefill just fired.

        The parent goes back to the 2080 Ti (``l1_promoted``) and rejoins the
        ordinary L1/L2 swap cycle; the child is filed here, and nothing in this
        ledger ever touches a host slot again.  A new theme starts from its
        closest remembered fork rather than from zero, which is what turns the
        second and third same-series request into minutes instead of a repeat of
        the first one.
        """
        if not self._pool_ready():
            return ""
        if self.progressive:
            # One fork owns the whole walk.  A chapter that put the pinned fork
            # back on the bank must not book a second child for its own scene:
            # that is how the 11:41 box grew a fresh fork per chapter, evicted
            # itself out of the pool and then skipped CLIP on whichever weights
            # the pool still happened to name.
            held = str(self.fork_id or "")
            if held and self.pool.get(held) is not None:
                self._note(
                    f"progressive mode keeps fork {held} for this scene instead of "
                    "growing another one"
                )
                return held
        cfg = self.config
        try:
            sim, near = self.pool.nearest(
                remembered,
                track=TRACK_MODALITY_GEN,
                states=(STATE_GATED_ACTIVE, STATE_MATURING),
            )
            if near is not None and sim >= WARM_FORK_MIN_SIM and near.fork_id != self.fork_id:
                self._adopt_fork(near, quiet=True)
                self.warm_from = str(near.fork_id)
                self.fork_sim = round(float(sim), 6)
                self._note(
                    f"warm fork: starting from {near.fork_id} at cosine "
                    f"{float(sim):.4f} instead of an untrained clone"
                )
            origin = "unknown"
            if self.train_keys and 0 <= int(self.primary) < len(self.bank.slots):
                origin = str(self.bank.slots[self.primary].key)
            weight = 0.0
            if self.h_pre is not None:
                weight = float(self.bank.route(self.h_pre).get("max_gate") or 0.0)
            policy = FORK_POLICY_COLD_LEGACY
            tier = ""
            fire_count = 0
            router_weight = 0.0
            if (self.fork_policy or cfg.fork_policy_choice()) == FORK_POLICY_WARM_L2_L1:
                fired = rank_warm_experts(self.warm_experts, top_k=1)
                if fired:
                    host = fired[0]
                    origin = str(host.key)
                    tier = str(host.tier)
                    fire_count = int(host.fire_count)
                    router_weight = float(host.router_weight)
                    if not weight:
                        weight = router_weight
                    policy = FORK_POLICY_WARM_L2_L1
                    self._note(
                        f"growing the fork from fired expert {origin} ({tier}, fired "
                        f"{fire_count} times, gate {router_weight:.4f})"
                    )
                else:
                    self._note(
                        "warm fork policy asked for fired experts and got none, "
                        "growing from the cold slot instead"
                    )
            record = self.pool.fork_from_l2(
                origin,
                prefill_weight=weight,
                l1_promoted=True,
                track=TRACK_MODALITY_GEN,
                nearest_fork_id=self.warm_from or "",
                fork_policy=policy,
                origin_tier=tier,
                fire_count=fire_count,
                router_weight=router_weight,
            )
            self.pool.set_key(record.fork_id, key_from_tap(remembered))
            self.pool.mark(
                record.fork_id,
                STATE_MATURING,
                note=f"{cfg.evolve_strategy}: draw one on the teacher",
            )
            self.fork_id = str(record.fork_id)
            self.pool.save()
            return self.fork_id
        except (L2ForkPoolError, ColdCloneError) as exc:
            self._note(f"no learning fork was booked for this scene: {exc}")
            return ""

    def finish_evolve(
        self,
        h_post: Any = None,
        final_prompt: str = "",
        negative_prompt: str = "",
    ) -> dict[str, Any]:
        """Stop A-1, land the settled scene, free CLIP, persist the RW state."""
        if self.stage not in (STAGE_PRE_RUNNING, STAGE_PRE_DONE):
            raise JitSynthesisError(
                f"finish_evolve needs a pre-evolved session, it is {self.stage!r}"
            )
        cfg = self.config
        background_strategy = str(cfg.evolve_strategy) != STRATEGY_INLINE
        try:
            apply_first = bool(cfg.apply_from_first_choice())
            forced_default_encoder = bool(cfg.use_default_encoder_choice())
        except Exception as exc:  # pragma: no cover - a bad knob must not bite
            self._note(f"apply settings unreadable: {type(exc).__name__}: {exc}")
            apply_first = False
            forced_default_encoder = False
        if self._thread is not None:
            self._cancel.set()
            self._thread.join(timeout=JOIN_TIMEOUT_S)
            if self._thread.is_alive():
                self._note("stage A-1 outlived the join timeout, its last accepted step stands")
            else:
                self.stage = STAGE_PRE_DONE
            if self._a1_open:
                self.think_window_sec = round(time.perf_counter() - self._a1_open, 6)
        a2_started = time.perf_counter()
        if self._a1_error:
            self._note(f"stage A-1 ended with an error: {self._a1_error}")
        if h_post is not None:
            self.h_post = self._cast(normalize_hidden(h_post, dim=cfg.anchor_dim)[0])
        self._think_done.set()
        if self.negative_prompt or negative_prompt:
            self.negative_prompt = str(negative_prompt or self.negative_prompt)

        if self.teacher is None:
            self.stage_a2_steps = 0
            self._note("no teacher was ever loaded, so stage A-2 has nothing to finish")
        else:
            settled = str(final_prompt or "").strip()
            if settled and settled != self.prompt:
                self._note(f"prompt settled from {self.prompt!r} to {settled!r}")
                self.prompt = settled
            pairs = self._build_pairs(None)
            # Adaptive: buy as many finish steps as the conditioning is still
            # improving, and no more.  ``stage_a2_max_steps`` only ever lowers
            # that ceiling, so a turn can never end up longer than the
            # ``finish_steps`` the caller asked for.
            if background_strategy:
                # Nothing here is on the critical path any more.  The picture is
                # about to be drawn from the teacher's own conditioning, so the
                # finish step is handed to the learner behind the render rather
                # than making the user watch a student learn on the card.
                rows: list[dict[str, Any]] = []
                self._note(
                    "stage A-2 handed to the background learner: this draw ships on "
                    "unblended teacher conditioning"
                )
            else:
                rows = self._train(
                    int(cfg.stage_a2_max_steps or cfg.finish_steps),
                    pairs,
                    stage="stage_a2",
                    h_post=self.h_post,
                    score_fn=self._probe_quality,
                    until_cos=float(cfg.stage_a2_target_cos),
                    budget_s=float(cfg.stage_a2_budget_s),
                )
            self.stage_a2_steps = len(rows)
            with torch.no_grad():
                probe = self._probe_quality()
            self.eval_cos = _finite_or_none(probe.get("cos_cond"))
            self.eval_cos_pooled = _finite_or_none(probe.get("cos_pooled"))
            self.eval_delta_cos = _finite_or_none(probe.get("delta_cos_cond"))
            self.eval_delta_cos_pooled = _finite_or_none(probe.get("delta_cos_pooled"))
            self.eval_delta_rel_mse_cond = _finite_or_none(probe.get("delta_rel_mse_cond"))
            self._progress(
                "evolve",
                "quality",
                fields={
                    "cos_cond": self.eval_cos,
                    "cos_pooled": self.eval_cos_pooled,
                    # what is left once the encoder's own ``""`` is subtracted
                    # from both sides: the score a CLIP-free draw has to stand on
                    "delta_cos_cond": self.eval_delta_cos,
                    "delta_cos_pooled": self.eval_delta_cos_pooled,
                    "delta_rel_mse_cond": self.eval_delta_rel_mse_cond,
                    "distinct_teacher_prompts": (
                        self._distinct_teacher_prompts()
                        if self.eval_delta_cos is not None
                        else None
                    ),
                },
            )
            self._capture_negative()
            self._release_teacher()
        self.teacher_blend, self.blend_gate = blend_for_turn(
            self.turn_index,
            curve=cfg.blend_curve,
            eval_cos=self.eval_cos,
            eval_cos_pooled=self.eval_cos_pooled,
            mode=self.mode,
            blend_low=cfg.blend_low,
            blend_high=cfg.blend_high,
            delta_cos_cond=self.eval_delta_cos,
            distinct_prompts=(
                self._distinct_teacher_prompts()
                if self.eval_delta_cos is not None
                else None
            ),
            delta_gate_cos=cfg.delta_gate_cos_choice(),
            teacher_sample_min=cfg.teacher_sample_min_choice(),
        )
        if forced_default_encoder:
            # The control half of the A/B pair: every step the bridge took still
            # counts, but the picture is drawn through the default encoder.
            self.teacher_blend = 1.0
            self.blend_gate["forced_by_default_encoder"] = True
            self.blend_gate["blend"] = 1.0
        if apply_first and self.teacher_target is not None:
            # Seed in hand, CLIP gone: the walk that follows is the writing
            # window, and whatever it scores by the deadline is what picture one
            # draws with.  A floor it cannot clear is reported, not hidden.
            self._apply_row = self.bootstrap_apply(reason=CUTOFF_RENDER_ARRIVED)
            if bool(self._apply_row.get("applied")):
                self.teacher_blend = 0.0
                self.blend_gate["applied_from_first"] = True
                self.blend_gate["blend"] = 0.0
            else:
                self.teacher_blend = 1.0
                self.blend_gate["applied_from_first"] = False
                self.blend_gate["apply_refused"] = str(
                    self._apply_row.get("reason") or ""
                )
        if (
            background_strategy
            and self.teacher_target is not None
            and not self._fork_is_gated()
            and not bool(self._apply_row.get("applied"))
        ):
            # Draw one is plain CLIP, not an approximation of it:
            # ``norm_preserving_blend`` returns the teacher untouched at ratio
            # 1.0, so the first picture of a new domain is bit for bit what the
            # unmodified pipeline would have drawn.
            self.teacher_blend = 1.0
            self.blend_gate["forced_by_strategy"] = True
            self.blend_gate["strategy"] = str(cfg.evolve_strategy)
            self.blend_gate["blend"] = 1.0
        if self.progressive and not forced_default_encoder:
            # Deadline semantics: whatever the walk has reached is what the chapter
            # ships with, unblended.  The teacher's job in this mode is the pair it
            # collects and the score it measures, never the picture itself.
            self.teacher_blend = 0.0
            self.blend_gate = dict(self.blend_gate)
            self.blend_gate["progressive_expert_only"] = True
            self.blend_gate["blend"] = 0.0
        for clone in self.train_slots:
            self.bank.observe(clone, self.h_pre, rate=cfg.router_observe_rate)
        self.persisted = self._persist()
        # The conditioning the learner will teach from is cached and the bank is
        # written: the lesson can be drafted now, behind the draw, instead of in
        # front of the learner that needs it.
        self._start_recipe_presynth()
        self.stage = STAGE_FINISHED
        self.stage_a2_sec = round(time.perf_counter() - a2_started, 6)
        return self.report()

    def bootstrap_apply(
        self,
        *,
        budget_s: "float | None" = None,
        reason: str = CUTOFF_RENDER_ARRIVED,
    ) -> dict[str, Any]:
        """Teach a bounded window now and ship what it scored, for picture one.

        The historic contract is that picture one always ships on the teacher and
        the fork matures behind the render.  ``apply_from_first`` changes only the
        order of one thing: the seed conditioning is taken, the default encoder is
        released immediately, and the walk that follows happens *before* the first
        draw -- inside the think and writing window the vessel was going to spend
        anyway.  Whatever is the best walk when the clock or the draw arrives is
        what the first picture is conditioned with, at ``teacher_blend = 0.0``.

        A walk that cannot reach :attr:`JitSynthesisConfig.blend_low` is refused
        and reported rather than hidden: the turn then draws on the teacher exactly
        as it did before, and ``reason`` says which floor it missed.  The
        inverted ``use_default_encoder`` flag refuses on principle, which is the
        control half of the same-seed A/B comparison.

        The walk is chunked with one shared Adam and one guard, the same rule the
        background learner follows: a fresh optimizer at every chunk edge forgets
        its moments and oscillates instead of climbing.
        """
        cfg = self.config
        row: dict[str, Any] = {
            "applied": False,
            "teacher_blend": 1.0,
            "cos_cond": None,
            "cos_pooled": None,
            "encoder_skipped": False,
            "cutoff_reason": str(reason),
            "elapsed_s": 0.0,
            "steps": 0,
            "best_cos_at_cutoff": None,
            "best_pooled_at_cutoff": None,
            "reason": "",
        }
        pairs = list(self._bg_pairs) or list(self._pre_pairs)
        if self.teacher_target is None or not pairs:
            row["reason"] = "no teacher conditioning exists to distil against"
            return row
        if bool(cfg.use_default_encoder_choice()):
            row["reason"] = "the default encoder was asked for by name"
            row["teacher_blend"] = 1.0
            self._progress("apply", "refused", fields=dict(row))
            return row
        if self._fork_is_gated():
            row.update(
                applied=True,
                teacher_blend=0.0,
                encoder_skipped=True,
                cutoff_reason=CUTOFF_GATED,
                reason="this fork had already graduated",
                cos_cond=self.eval_cos,
                cos_pooled=self.eval_cos_pooled,
            )
            self._apply_row = dict(row)
            return row
        budget = float(budget_s) if budget_s else float(cfg.apply_budget_s())
        if budget <= 0.0:
            row["reason"] = "the apply window was asked to be zero seconds"
            return row
        params = list(self.bank.trainable_parameters(self.train_keys))
        if not params:
            row["reason"] = "nothing trainable for this turn"
            return row
        # CLIP off the card before the walk, not after: the window is the walk,
        # and an encoder parked on the card is room the bridge cannot use.
        if self.teacher is not None:
            self._release_teacher()
        with self._lock:
            optimizer = self._bg_optimizer
            guard = self._bg_guard
            if optimizer is None or not self._optimizer_sees(optimizer, params):
                optimizer = torch.optim.Adam(params, lr=self._bg_learn_rate())
                guard = JitGuard(
                    self.bank,
                    optimizer,
                    max_grad_norm=self._bg_grad_clip(params),
                )
                self._bg_optimizer = optimizer
                self._bg_guard = guard
        target = min(
            float(cfg.bg_evolve_target_cos), float(cfg.bg_evolve_target_pooled)
        )
        opened = time.perf_counter()
        flat = 0
        # the loss the previous chunk scored: a walk that is still paying down its
        # own error is not a stalled one, whatever one cosine did this chunk
        last_loss: "float | None" = None
        state = str(reason or CUTOFF_RENDER_ARRIVED)
        while True:
            remaining = budget - (time.perf_counter() - opened)
            if remaining <= 0.0:
                state = CUTOFF_TIME_BUDGET
                break
            try:
                rows = self._train(
                    BG_CHUNK_STEPS,
                    pairs,
                    stage="background",
                    h_post=self.h_post,
                    budget_s=remaining,
                    optimizer=optimizer,
                    guard=guard,
                )
            except Exception as exc:  # pragma: no cover - the walk must not bite
                self._note(
                    f"the apply window walk stopped: {type(exc).__name__}: {exc}"
                )
                row["reason"] = f"{type(exc).__name__}: {exc}"
                state = CUTOFF_STALLED
                break
            row["steps"] = int(row["steps"]) + len(rows)
            with torch.no_grad():
                probe = dict(self._probe_quality() or {})
            quality = probe.get("quality")
            moved = walk_improving(
                probe, self._bg_best.get("probe") or {}, loss_held=last_loss
            )
            if probe.get("loss") is not None:
                last_loss = probe.get("loss")
            self._bg_note_best(probe, steps=int(row["steps"]))
            cleared = (
                quality is not None
                and float(quality) >= float(target)
            )
            self._progress(
                "apply",
                "chunk",
                fields={
                    "step": int(row["steps"]),
                    "loss": probe.get("loss"),
                    "cos_cond": probe.get("cos_cond"),
                    "cos_pooled": probe.get("cos_pooled"),
                    "delta_cos_cond": probe.get("delta_cos_cond"),
                    "delta_cos_pooled": probe.get("delta_cos_pooled"),
                    "delta_rel_mse_cond": probe.get("delta_rel_mse_cond"),
                    "budget_left_s": round(
                        max(0.0, budget - (time.perf_counter() - opened)), 6
                    ),
                },
            )
            if cleared:
                state = CUTOFF_GATED
                break
            flat = 0 if (cleared or moved or not rows) else flat + 1
            if not rows:
                # a chunk that graded nothing is a walk that stopped breathing --
                # nothing trainable, a refused batch.  Flat scores are NOT that:
                # an untrained bridge scores exactly zero (the residual is scaled
                # by an alpha that starts at zero), so the ramp always begins on a
                # plateau, and a window that fled the first plateau would never
                # leave it.  The clock, not the plateau, owns this deadline.
                state = CUTOFF_STALLED
                break
            if flat >= DEFAULT_BG_STALL_CHUNKS and float(
                (self._bg_best.get("probe") or {}).get("quality") or 0.0
            ) > 0.0:
                state = CUTOFF_STALLED
                break
        row["elapsed_s"] = round(time.perf_counter() - opened, 6)
        row["cutoff_reason"] = str(state)
        best = self._bg_best or {}
        best_probe = dict(best.get("probe") or {})
        row["best_cos_at_cutoff"] = best_probe.get("cos_cond")
        row["best_pooled_at_cutoff"] = best_probe.get("cos_pooled")
        row["cos_cond"] = best_probe.get("cos_cond")
        row["cos_pooled"] = best_probe.get("cos_pooled")
        row["delta_cos_cond"] = best_probe.get("delta_cos_cond")
        row["delta_cos_pooled"] = best_probe.get("delta_cos_pooled")
        row["delta_rel_mse_cond"] = best_probe.get("delta_rel_mse_cond")
        quality = best_probe.get("quality")
        if quality is None:
            row["reason"] = "the walk never scored a usable pair"
            self._apply_row = dict(row)
            return row
        if float(quality) < float(cfg.blend_low):
            row["reason"] = (
                f"best walk {float(quality):.4f} is under the blend floor "
                f"{float(cfg.blend_low):.4f}; the teacher draws this one"
            )
            self._apply_row = dict(row)
            self._progress("apply", "refused", fields=dict(row))
            return row
        # The floor above measures both cosines together, and both of them can
        # be paid for by the constant one teacher row shares with every other.
        # Shipping at blend 0.0 on that score is the collapse: a bridge that
        # learned the BOS row draws the same picture for the next chapter.  So
        # the walk's best is asked the harder question before it is allowed to
        # replace the teacher, and the count of *different* prompts it was
        # taught is part of the answer.
        walk_gate = delta_gate_verdict(
            best_probe.get("delta_cos_cond"),
            (
                self._distinct_teacher_prompts()
                if best_probe.get("delta_cos_cond") is not None
                else None
            ),
            delta_gate_cos=cfg.delta_gate_cos_choice(),
            teacher_sample_min=cfg.teacher_sample_min_choice(),
        )
        row["delta_gate"] = walk_gate
        if not bool(walk_gate["passed"]):
            row["reason"] = (
                "the walk never learned the part of the row only the prompt "
                f"explains: {str(walk_gate['reason'] or 'delta gate failed')}"
            )
            self._apply_row = dict(row)
            self._progress("apply", "refused", fields=dict(row))
            return row
        outcome = self._bg_ship_best(reason=str(state))
        if not outcome["shipped"]:
            row["reason"] = str(outcome.get("reason") or "the best weights lost")
            self._apply_row = dict(row)
            self._progress("apply", "refused", fields=dict(row))
            return row
        self.eval_cos = best_probe.get("cos_cond")
        self.eval_cos_pooled = best_probe.get("cos_pooled")
        self.eval_delta_cos = _finite_or_none(best_probe.get("delta_cos_cond"))
        self.eval_delta_cos_pooled = _finite_or_none(best_probe.get("delta_cos_pooled"))
        self.eval_delta_rel_mse_cond = _finite_or_none(
            best_probe.get("delta_rel_mse_cond")
        )
        self._remember_delta(best_probe)
        row.update(
            applied=True,
            teacher_blend=0.0,
            encoder_skipped=True,
            reason=str(outcome.get("reason") or ""),
        )
        self._apply_row = dict(row)
        self._progress("apply", "applied_from_first", fields=dict(row))
        self._note(
            "picture one draws on the walk: cos_cond="
            f"{float(self.eval_cos or 0.0):.4f} cos_pooled="
            f"{float(self.eval_cos_pooled or 0.0):.4f} after "
            f"{int(row['steps'])} steps in {float(row['elapsed_s']):.3f}s "
            f"({state})"
        )
        return dict(row)

    # ------------------------------------------- post-render background learner
    def _bg_learn_rate(self) -> float:
        """The learner's rate: the turn's ``lr`` capped at the host ceiling.

        Lowering ``lr`` lowers the learner along with the turn; nothing may
        push the hundreds-of-steps pass back up past the ceiling, because the
        overshoot it prevents is a property of the long walk, not of the
        request that asked for a hot rate.
        """
        return min(float(self.config.lr), DEFAULT_BG_LEARN_RATE)

    def _bg_grad_clip(
        self,
        params: Sequence[torch.Tensor],
        requested: float | None = None,
    ) -> float:
        """The learner's guard ceiling: never tighter than the bridge can bear.

        ``requested`` is what the turn (``max_grad_norm``) or a self-written
        lesson asked for, and it is honoured as a *floor*: an operator who
        named 3.0 must not be silently relaxed.  Above the floor sits the
        bridge's own budget -- :data:`DEFAULT_BG_GRAD_CLIP_ROOT` times the root
        of the trainable element count -- because a global-norm clip divides
        one number across every trainable element, so a ceiling tuned on a
        small probe becomes a crawl on a full bridge.  That is the mechanism the
        real box measured as 111 of 120 steps clipped with ``eval_cos`` frozen
        at 0.440: not too hot, too *strangled*.
        """
        elements = sum(int(param.numel()) for param in params)
        wanted = float(self.config.max_grad_norm) if requested is None else float(requested)
        if elements <= 0:
            return wanted
        return max(wanted, DEFAULT_BG_GRAD_CLIP_ROOT * float(math.sqrt(elements)))

    # ------------------------------------------------- the card it borrows to teach
    @staticmethod
    def _is_cuda_memory_error(exc: BaseException) -> bool:
        """True for an allocator refusal, however torch happened to spell it."""
        oom = getattr(torch.cuda, "OutOfMemoryError", ())
        if isinstance(oom, type) and isinstance(exc, oom):
            return True
        return "out of memory" in str(exc).lower()

    @staticmethod
    def _bg_free_card_mib() -> "float | None":
        """Free VRAM as the driver reports it, or ``None`` when it will not say."""
        free, _total = JitSynthesisSession._bg_card_mib()
        return free

    @staticmethod
    def _bg_card_mib() -> "tuple[float | None, float | None]":
        """Free and total VRAM from one driver read, either half ``None``.

        Both numbers come from the same ``mem_get_info`` call on purpose.  A cap
        is a fraction of the *device*, so a free reading paired with a total read
        at some other moment -- after another job had grown, say -- would move the
        line the pass is meant not to cross.
        """
        try:
            if not torch.cuda.is_available():
                return (None, None)
            free, total = torch.cuda.mem_get_info()
            return (round(float(free) / MIB, 3), round(float(total) / MIB, 3))
        except Exception:
            return (None, None)

    @staticmethod
    def _bg_card_present() -> bool:
        """Is there a card at all?  A host-only box owes the tier no patience.

        The wait in front of the card exists only because a card is about to be
        taken; a learner that will teach in host RAM has nothing to de-conflict
        with the engine's promote and must not spend a ceiling waiting for one.
        """
        try:
            return bool(torch.cuda.is_available())
        except Exception:  # pragma: no cover - a driver that will not answer
            return False

    def _bg_room_ledger(self, base_url: str) -> dict[str, Any]:
        """One raw ledger read, for the two numbers a lease is measured in.

        Deliberately not :meth:`_l2_ledger_row`: that one polls a *state* to wait
        for, while a lease needs free MiB and the count of parked banks -- and a
        field the engine does not publish must answer ``None``, never a plausible
        zero that makes a real borrowing look like nothing happened.
        """
        row: dict[str, Any] = {
            "state": "",
            "free_mib": None,
            "banks_demoted": None,
            "bank_mib": None,
            "banks_total": None,
            "banks_active": None,
        }
        if not base_url:
            return row
        try:
            raw = llm_client.l2_status(base_url, timeout=BG_L2_STATUS_TIMEOUT_S)
        except Exception:
            return row
        body = raw.get("body") if isinstance(raw, Mapping) else None
        if not isinstance(body, Mapping):
            return row
        row["state"] = str(body.get("state") or "")
        row["free_mib"] = _finite_or_none(body.get("tier_free_mib"))
        try:
            row["banks_demoted"] = int(body.get("banks_demoted"))
        except (TypeError, ValueError):
            row["banks_demoted"] = None
        # The three fields a lease is measured in banks.  A tier that publishes
        # no bank size cannot say how many of its own banks a request would move,
        # and a plan that invented one would ask for room the engine never had.
        row["bank_mib"] = _room_mib(body.get("bank_mib"))
        row["banks_total"] = _bank_count(body.get("banks_total"))
        row["banks_active"] = _bank_count(body.get("banks_active"))
        return row

    def _bg_room_plan(
        self,
        estimated_vram_mib: "float | None",
        *,
        target_free_mib: float,
        free_mib: "float | None",
        total_mib: "float | None",
        ledger: "Mapping[str, Any] | None" = None,
    ) -> dict[str, Any]:
        """One reading of the 90% cap plan, in the tier's own units.

        Called twice at most: first with nothing but what the driver said, so a
        card that is already roomy decides without touching the network, then --
        only if room is short -- again with the bank ledger, which is what turns
        the MiB shortfall into bank counts and decides whether those banks are
        worth parking at all.
        """
        read = ledger or {}
        return plan_bg_room_mib(
            estimated_vram_mib,
            total_mib=total_mib,
            free_mib=free_mib,
            safety_factor=self._bg_room_safety,
            fallback_target_mib=target_free_mib,
            bank_mib=read.get("bank_mib"),
            banks_active=read.get("banks_active"),
            banks_total=read.get("banks_total"),
            ram_available_mib=host_ram_available_mib(),
        )

    def _bg_ask_room(self, target_free_mib: float) -> dict[str, Any]:
        """Ask the engine for exactly this much room, cold banks down to L3 first.

        Can never raise, and calls the lease *borrowed* only when the engine both
        said yes and reached the target: a refusal is reported by Strata as
        ``ok=false`` with HTTP 503, and a bank parked anyway on a failed lease
        would slow the vessel for a pass that never ran on the card.
        """
        base = str(getattr(self.config, "llm_base_url", "") or "").strip()
        row: dict[str, Any] = {
            "requested": False,
            "ok": False,
            "borrowed": False,
            "banks_demoted": 0,
            "http_status": 0,
            "free_before_mib": None,
            "free_after_mib": None,
            "reason": "",
        }
        if not base:
            row["reason"] = "no llm endpoint to ask for room"
            return row
        before = self._bg_room_ledger(base)
        row["free_before_mib"] = before.get("free_mib")
        row["requested"] = True
        try:
            answer = llm_client.l2_demote(
                base,
                target_free_mib=float(target_free_mib),
                all=False,
                timeout=BG_L2_LEASE_TIMEOUT_S,
            )
        except Exception as exc:
            row["reason"] = f"{type(exc).__name__}: {exc}"
            return row
        if not isinstance(answer, Mapping):
            row["reason"] = "no demote answer at all"
            return row
        body = answer.get("body")
        body = body if isinstance(body, Mapping) else {}
        try:
            row["http_status"] = int(answer.get("status") or 0)
        except (TypeError, ValueError):
            row["http_status"] = 0
        granted = (
            bool(answer.get("ok")) and bool(body.get("ok")) and bool(body.get("met_target"))
        )
        row["ok"] = bool(granted)
        after = self._bg_room_ledger(base)
        free = _finite_or_none(body.get("free_after_mib"))
        row["free_after_mib"] = free if free is not None else after.get("free_mib")
        demoted = None
        if before.get("banks_demoted") is not None and after.get("banks_demoted") is not None:
            demoted = max(0, int(after["banks_demoted"]) - int(before["banks_demoted"]))
        if demoted is None:
            try:
                demoted = max(0, int(body.get("banks_demoted")))
            except (TypeError, ValueError):
                demoted = 0
        row["banks_demoted"] = int(demoted)
        row["borrowed"] = bool(granted)
        if not granted:
            why = str(body.get("why") or "") or str(answer.get("error") or "")
            row["reason"] = why or (
                f"the engine made no room (HTTP {row['http_status'] or 'unreachable'})"
            )
        return row

    def _bg_release_card_memory(self, exc: "BaseException | None" = None) -> None:
        """Let go of every CUDA reference this pass still holds, in one order.

        The order is the whole point, and the real box paid for learning it: a
        promote issued before the last of these were dropped was answered
        ``banks 38/44 active, 220 MiB free`` and six banks stayed stranded.

        1. ``exc.__traceback__ = None`` -- an allocator refusal carries frames
           whose locals are the tensors that were live when it happened, so the
           blocks survive the ``except`` clause itself;
        2. the optimizer's ``state``, which holds an Adam moment per trained
           parameter on the card -- a second full copy of the bank;
        3. the bank and the cached tap / cond / pooled / h_post rows, back to the
           host, with the card copies dropped;
        4. :func:`release_card`, which is ``gc.collect()`` and ``empty_cache``.

        Only then is there anything for the driver to hand to somebody else.
        """
        if exc is not None:
            try:
                exc.__traceback__ = None
            except Exception:  # pragma: no cover - a frame that will not let go
                pass
        optimizer = self._bg_optimizer
        self._bg_optimizer = None
        if optimizer is not None:
            try:
                optimizer.state.clear()
            except Exception:  # pragma: no cover - an optimizer with no state
                pass
        self._bg_guard = None
        # the bank and the rows, then gc and empty_cache -- give_card_back ends in
        # release_card itself and is idempotent, so a repeat visit costs nothing
        self._bg_give_card_back()

    @staticmethod
    def _promote_answer_ok(answer: Any) -> "tuple[bool, str]":
        """Did the engine hand the banks back?  Its body answers, not the HTTP line.

        Strata replies 200 with ``ok=false`` and a ``why`` when it restored some of
        the banks and not the rest, so trusting the transport alone would report a
        stranded tier as a clean return.
        """
        if not isinstance(answer, Mapping):
            return (False, "no promote answer at all")
        why = ""
        body = answer.get("body")
        if isinstance(body, Mapping):
            why = str(body.get("why") or "")
            ok = bool(body.get("ok")) if "ok" in body else bool(answer.get("ok"))
        else:
            ok = bool(answer.get("ok"))
        if not why:
            why = str(answer.get("error") or "")
        return (bool(ok), why)

    def _bg_promote_once(
        self,
        base: str,
        wanted: float,
        *,
        whole: bool = False,
        mode: "str | None" = None,
    ) -> Any:
        """One promote call, made only after this pass holds nothing on the card.

        A lease this pass took is handed back sized: ``restore_mib`` is exactly
        what was asked for and ``all`` stays false, so the engine cannot pull
        back onto the card banks some other job claimed in the meantime.  A park
        this pass merely walked into -- banks the engine stepped down for its own
        draw and could not collect -- is not ours to size, so that ask names no
        amount and invites the whole tier home.
        """
        return llm_client.l2_promote(
            base,
            restore_mib=None if whole else (wanted if wanted > 0.0 else None),
            all=True if whole else False,
            # an empty handback is a claim about *our* lease only -- the turn that
            # ships from its own expert will never read those bytes again -- so a
            # whole-tier ask for someone else's park never names a mode
            mode=None if whole else (str(mode or "").strip() or None),
            # the client re-runs this before every attempt of its own, so a retry
            # on a transport failure also lets go of the card again
            free_memory=lambda: release_card(synchronize=True),
        )

    def _bg_give_room_back(self) -> None:
        """Hand the parked banks back -- once, on every way out of the pass.

        The flag goes up *before* the call, so a crash between asking and giving
        cannot be talked into a second promote by the next cleanup: a double
        promote is worse than none, because the engine would pull back onto the
        card banks some other job has claimed in the meantime.  Nothing of ours
        may still sit on the card when the ask goes out, so the full release runs
        first and the driver is given a beat to notice before the one allowed
        retry.

        Two kinds of room are owed back.  A lease this pass asked for is the
        obvious one; the other is a tier the pass found already parked and waited
        out -- the engine stepped down for the draw, tried to promote when the
        draw ended, and was refused because this pass was holding the card.  On
        8002 that refusal was the last anyone said about six banks.  So a pass
        that took the card while the ledger still said demoted asks for the whole
        tier on the way out, and one that found the banks at home asks for
        nothing.

        One way out asks for nothing at all: ``cutoff_reason == "render_arrived"``,
        a walk that gave the card to a draw.  Every caller of
        :meth:`yield_background` is a draw about to open the bank, render, rewrite
        the pool, or close the pipe (workers/jit_image_worker.py), and the first
        three are a Strata job that either stepped the tier down for itself -- and
        therefore promotes it back on its own way out -- or found it at home and
        parked nothing.  A shutdown is the one case that can leave the tier where
        the draw left it, and the next turn reads the ledger before it takes the
        card (:meth:`_wait_for_l2_active`) and asks again then, so the cost of the
        skip is one beat of patience and the cost of not skipping was an out-of-
        memory picture.
        """
        card = self._bg_card
        borrowed = bool(card.get("borrowed"))
        if not (borrowed or card.get("owe_back")) or card.get("promote_attempted"):
            return
        if str(self._bg_row.get("cutoff_reason") or "") == CUTOFF_RENDER_ARRIVED:
            # A walk that let go because a draw arrived is standing in somebody
            # else's room, and the room is no longer its answer to give.  On 8002
            # the pass yielded at the moment chapter 2's picture had stepped the
            # tier down to 2 of 43 banks (8,596 MiB free), and this cleanup's
            # whole-tier ask poured 41 banks back onto the card -- the draw's own
            # promote had not been asked yet -- so pre_evolve met a card already
            # holding 7.46 GiB and died at 400 MiB.  The draw that made this pass
            # yield owns the lease now and hands it back itself, exactly once
            # (serve/images.py _l2_step_up / GpuLease.release), and the tier's own
            # promote runs on the request's way out.  Saying so here is not
            # "handing it home late": it is somebody else's ask to make.
            card["promote_attempted"] = True
            card["promote_skipped"] = CUTOFF_RENDER_ARRIVED
            card["promoted_after"] = False
            return
        card["promote_attempted"] = True
        base = str(getattr(self.config, "llm_base_url", "") or "").strip()
        if not base:
            card["promote_error"] = "no llm endpoint to hand the room back to"
            return
        self._bg_release_card_memory()
        release_card(synchronize=True)
        wanted = float(card.get("target_free_mib") or 0.0)
        whole = not borrowed
        handback = str(card.get("promote_mode") or "").strip() or None
        if whole:
            handback = None
        for attempt in range(2):
            if attempt:
                time.sleep(BG_PROMOTE_RETRY_WAIT_S)
            try:
                answer = self._bg_promote_once(base, wanted, whole=whole, mode=handback)
            except Exception as exc:
                card["promote_attempts"] = int(card.get("promote_attempts") or 0) + 1
                card["promoted_after"] = False
                card["promote_error"] = f"{type(exc).__name__}: {exc}"
                continue
            card["promote_attempts"] = int(card.get("promote_attempts") or 0) + 1
            card["promote_fallback"] = bool(answer.get("mode_fallback"))
            ok, why = self._promote_answer_ok(answer)
            card["promoted_after"] = bool(ok)
            card["promote_error"] = "" if ok else (why or "the engine refused the banks back")
            if ok:
                return

    def _bg_mount_card(self, device: str) -> str:
        """Put the RW bank and the remembered teacher rows onto ``device``.

        ``""`` means it is up; anything else is the reason it is not, after
        putting everything back on the host -- a card that will not take the bank
        must leave the pass exactly where it would have been with no card at all.

        The high-water mark is cleared on the way in.  The draw that ran in front
        of the learner left the allocator's peak several GiB taller than any
        learner step -- 8002 reported a 5,392 MiB peak for a walk that fitted
        inside 4,385 MiB -- and that stale mark inflated the safety factor the
        next ask is built from, so the pass went on asking for room it never used.
        """
        try:
            if torch.cuda.is_available():
                torch.cuda.reset_peak_memory_stats()
        except Exception:  # pragma: no cover - a counter that will not reset
            pass
        try:
            self.bank.to(device)
            self._bg_pairs = [_card_pair(pair, device) for pair in self._bg_pairs]
        except Exception as exc:
            reason = f"{type(exc).__name__}: {exc}"
            try:
                self.bank.to("cpu")
                self._bg_pairs = [_host_pair(pair) for pair in self._bg_pairs]
            except Exception:
                pass
            release_card()
            return reason
        return ""

    def _bg_give_card_back(self) -> None:
        """Write the trained weights home and let the allocator have the card.

        Idempotent, because the out-of-memory rescue and the ``finally`` of the
        pass both call it, and the second visit must cost nothing.
        """
        card = self._bg_card
        if not card.get("mounted"):
            return
        card["mounted"] = False
        try:
            self._bg_pairs = [_host_pair(pair) for pair in self._bg_pairs]
            self.bank.to("cpu")
        except Exception as exc:
            card["unmount_error"] = f"{type(exc).__name__}: {exc}"
        release_card()

    def _bg_open_card(
        self,
        *,
        plan_row: "Mapping[str, Any] | None" = None,
        snapshot: "Mapping[str, Any] | None" = None,
    ) -> dict[str, Any]:
        """Choose where this pass teaches, borrowing room only when it must.

        Returns the ten telemetry fields and can never raise -- the card is a
        bonus, the lesson is the promise.  The order is deliberate: pin first,
        let the tier say whether its banks are home, then ask the driver what is
        already free, and only then trouble the engine.  On 8002 the card is
        empty for a few seconds after every draw, so the common case is a GPU
        pass that never calls ``demote`` at all.

        The tier is asked *before* the driver because a free number read during a
        promote is not a reading of anything real.  Turn 1 of the 8002 rerun ran
        the built-in lesson, so the chat-call wait skipped itself, the card was
        read at 7,033 MiB while the engine's own promote was still queued, and the
        pass mounted 5 GiB beside it: the card spiked to 94.59% and the tier
        settled at 25 of 43 banks with nobody left to ask.  A built-in lesson
        occupies the card exactly as a self-written one does, so this wait is paid
        whichever maths is doing the teaching.
        """
        card = _blank_card()
        self._bg_card = card
        cfg = self.config
        try:
            params = list(self.bank.trainable_parameters(self.train_keys))
        except Exception:
            params = []
        sizing = estimate_bg_vram_mib(plan_row, params=params or None, snapshot=snapshot)
        target = float(sizing.get("target_free_mib") or 0.0)
        card["estimated_vram_mib"] = sizing.get("estimated_vram_mib")
        card["target_free_mib"] = round(target, 3)
        # which word this pass will leave with.  "empty" is a promise that it
        # will never read the demoted weights, which lets the tier refill the
        # slots from whatever is hot instead of pouring stale bytes back; the
        # client drops the word automatically for an engine that has not heard it
        try:
            card["promote_mode"] = cfg.promote_mode_choice()
        except JitSynthesisError as exc:
            card["promote_mode"] = PROMOTE_MODE_RESTORE
            self._note(f"handback word reset to restore: {exc}")
        try:
            wanted = cfg.bg_evolve_device_choice()
        except JitSynthesisError as exc:
            card["device"] = BG_DEVICE_CPU
            card["fallback_reason"] = str(exc)
            return _card_telemetry(card)
        if wanted == BG_DEVICE_CPU:
            card["device"] = BG_DEVICE_CPU
            card["fallback_reason"] = "bg_evolve_device pins the learner to the host"
            return _card_telemetry(card)
        if self._bg_card_present():
            held = self._wait_for_l2_active(for_card=True)
            card["l2_wait"] = dict(held)
            if float(held.get("waited_ms") or 0.0) > 0.0:
                self._note(
                    "the card was read only after the learner let the L2 banks "
                    f"come home: {held.get('waited_ms')}ms ({held.get('outcome')})"
                )
        free, total = self._bg_card_mib()
        card["gpu_free_before_mib"] = free
        if free is None:
            card["device"] = BG_DEVICE_CPU
            card["fallback_reason"] = "no cuda card to teach on"
            return _card_telemetry(card)
        # The sizing answers "what will this pass hold".  The plan answers what the
        # allocator actually asks: will it still fit beside everything the vessel is
        # already holding, inside nine tenths of the device.  On 8002 that is nearly
        # always yes -- the card is empty for a few seconds after every draw -- and
        # a roomy card decides here, without ever troubling the engine.
        estimate = _room_mib(sizing.get("estimated_vram_mib")) or target
        plan = self._bg_room_plan(
            estimate, target_free_mib=target, free_mib=free, total_mib=total
        )
        if plan.get("needs_room"):
            base = str(getattr(cfg, "llm_base_url", "") or "").strip()
            plan = self._bg_room_plan(
                estimate,
                target_free_mib=target,
                free_mib=free,
                total_mib=total,
                ledger=self._bg_room_ledger(base) if base else None,
            )
        target = float(plan.get("target_free_mib") or target)
        card["target_free_mib"] = round(target, 3)
        card["room_basis"] = str(plan.get("basis") or "")
        card["room_decision"] = str(plan.get("decision") or "")
        card["room_reason"] = str(plan.get("reason") or "")
        card["safety_factor"] = plan.get("safety_factor")
        card["used_mib"] = plan.get("used_mib")
        card["safety_margin_mib"] = plan.get("safety_margin_mib")
        card["bank_mib"] = plan.get("bank_mib")
        card["banks_active"] = plan.get("banks_active")
        card["ram_available_mib"] = plan.get("ram_available_mib")
        card["ram_floor_mib"] = plan.get("ram_floor_mib")
        card["strand_cap_mib"] = plan.get("strand_cap_mib")
        for named in ("k_demote", "k_retain", "k_park", "k_clean"):
            card[named] = plan.get(named)
        if plan.get("decision") == "refuse":
            # The room exists but is not worth taking: banks that would be dropped
            # rather than lent, or a toll on every routed token that outlasts the
            # few minutes this lesson is worth.  The host teaches instead.
            card["device"] = BG_DEVICE_CPU
            card["fallback_reason"] = str(
                plan.get("reason") or "the room this pass needs is not worth borrowing"
            )
            return _card_telemetry(card)
        if not plan.get("needs_room"):
            card["device"] = BG_DEVICE_CUDA
        elif not bool(cfg.bg_l2_auto_demote):
            card["device"] = BG_DEVICE_CPU
            card["fallback_reason"] = (
                f"only {free:g} MiB free and bg_l2_auto_demote is off"
            )
            return _card_telemetry(card)
        else:
            asked = self._bg_ask_room(target)
            card["demote_requested"] = bool(asked.get("requested"))
            card["demote_status"] = int(asked.get("http_status") or 0)
            card["borrowed"] = bool(asked.get("borrowed"))
            card["banks_demoted"] = int(asked.get("banks_demoted") or 0)
            card["gpu_free_after_mib"] = self._bg_free_card_mib()
            if not card["borrowed"]:
                card["device"] = BG_DEVICE_CPU
                card["fallback_reason"] = str(
                    asked.get("reason") or "the engine made no room"
                )
                return _card_telemetry(card)
            card["device"] = BG_DEVICE_CUDA
        refused = self._bg_mount_card(BG_DEVICE_CUDA)
        if refused:
            card["device"] = BG_DEVICE_CPU
            card["fallback_reason"] = f"the card refused the bank: {refused}"
        else:
            card["mounted"] = True
            if _l2_still_parked(card["l2_wait"]):
                # The tier is parked, the walk is on the card, and the engine's
                # own promote cannot land until the walk ends.  Hand it home from
                # here rather than leave the banks stranded on a ledger nobody
                # will visit again.
                card["owe_back"] = True
        return _card_telemetry(card)

    def _bg_close_card(self) -> None:
        """Free the card, hand the borrowed room back, and say where it taught.

        Every exit path ends here -- ``gated``, ``budget``, ``stalled``,
        ``stopped``, ``error`` -- because a pass that died with the bank still on
        the GPU would leave the vessel's own ``l2_promote`` racing our bytes.
        """
        card = self._bg_card
        # A pass that died before it ever chose a card -- a lesson that could not
        # plan in "require" mode, say -- owes nothing and has nothing to report.
        chose = bool(str(card.get("device") or ""))
        try:
            if torch.cuda.is_initialized():
                peak = float(torch.cuda.max_memory_allocated()) / MIB
                card["gpu_peak_mib"] = round(peak, 3)
                torch.cuda.reset_peak_memory_stats()
                # The sizing is arithmetic; the card is not.  When a pass that
                # really ran on the GPU held more than it predicted, the gap is a
                # property of this vessel and this lesson, so the next ask is
                # inflated by exactly that ratio -- bounded, so one unlucky pass
                # cannot claim the whole tier forever.
                sized = _room_mib(card.get("estimated_vram_mib"))
                if peak > 0.0 and sized and peak > sized:
                    self._bg_room_safety = min(
                        BG_ROOM_SAFETY_CEIL, peak / sized
                    )
                    card["safety_factor"] = round(self._bg_room_safety, 6)
        except Exception:
            pass
        self._bg_give_card_back()
        self._bg_give_room_back()
        row = _card_telemetry(card)
        self._bg_row.update(row)
        if not chose:
            return
        line = (
            f"background learner taught on {row['device']}: estimated "
            f"{row['estimated_vram_mib']} MiB, asked for {row['target_free_mib']} MiB "
            f"(demote requested={row['l2_demote_requested']}, banks="
            f"{row['l2_banks_demoted']}, returned={row['l2_promoted_after']}), free "
            f"before={row['gpu_free_before_mib']} MiB, peak={row['gpu_peak_mib']} MiB"
        )
        if row["device_fallback_reason"]:
            line += f" -- on the host because {row['device_fallback_reason']}"
        if card.get("owe_back"):
            line += (
                ", the tier was still parked when the card was taken so the whole "
                "tier was asked for on the way out"
            )
        if card.get("promote_skipped"):
            line += (
                f", promote skipped: the walk gave the card to a draw "
                f"({card['promote_skipped']}), so the draw hands the tier home"
            )
        if card.get("promote_error"):
            line += f", promote error={card['promote_error']}"
        if card.get("unmount_error"):
            line += f", unmount error={card['unmount_error']}"
        self._note(line)

    def _bg_oom_rescue(self, exc: BaseException) -> bool:
        """Step off the card in the middle of a chunk and keep teaching at home.

        ``False`` means this is not our kind of failure and the caller must let it
        through.  Otherwise the bank and the rows are already back on the host and
        the borrowed room already returned, so the same chunk can be run again --
        once -- with the maths intact.  The optimizer goes with the card, not
        because it must but because torch moves a parameter and not its Adam
        moments, and a rebuilt Adam costs a fraction of a step.
        """
        card = self._bg_card
        if not card.get("mounted") or not self._is_cuda_memory_error(exc):
            return False
        card["oom_error"] = f"{type(exc).__name__}: {exc}"
        # the exception the caller is holding is the largest CUDA reference in the
        # process right now -- its frames point straight at the tensors that did
        # not fit -- so it is dropped before the optimizer and before the ask
        self._bg_release_card_memory(exc)
        self._bg_give_room_back()
        card["device"] = BG_DEVICE_CPU
        card["gpu_free_after_mib"] = self._bg_free_card_mib()
        card["fallback_reason"] = (
            f"the card refused a step ({card['oom_error']}); the rest of the pass "
            "teaches on the host"
        )
        return True

    def _bg_plan_row(
        self,
        recipe: "distill_synth.RecipeHandle | None",
        snapshot: "Mapping[str, Any] | None",
    ) -> dict[str, Any]:
        """The lesson's own sizing and rate curve, read once before the first step.

        A lesson that cannot answer here has not lost anything: the plan is a
        reading of the page, and :meth:`_background_loop` still asks it for rate
        and grouping inside the lock, where ``require`` mode may let it fail loud.
        """
        if recipe is None:
            return {}
        try:
            return dict(recipe.plan(snapshot) or {})
        except Exception:
            return {}

    def bg_evolve_status(self) -> dict[str, Any]:
        """Where the learner that matures a fork after the draw has got to.

        Reporting must never be the thing that breaks a turn, so this reads
        plain state and cannot raise.
        """
        row = dict(self._bg_row)
        row["running"] = bool(self._bg_thread is not None and self._bg_thread.is_alive())
        row["fork_id"] = str(self.fork_id or row.get("fork_id") or "")
        row["strategy"] = str(self.config.evolve_strategy)
        row["target_cos"] = float(self.config.bg_evolve_target_cos)
        row["target_pooled"] = float(self.config.bg_evolve_target_pooled)
        row["learn_rate"] = self._bg_learn_rate()
        return row

    def _recipe_presynth_wanted(self) -> bool:
        """True when a lesson may be drafted now, behind the draw.

        Only the background strategies qualify -- inline still teaches inside the
        turn -- and only when a lesson is actually asked for.  A fork that has
        already graduated learns nothing, and a turn with no cached conditioning
        has no page to write from.  Asking twice is a bug rather than a choice, so
        a solve that has happened or is in flight answers *no*.
        """
        cfg = self.config
        if str(cfg.evolve_strategy) == STRATEGY_INLINE:
            return False
        if cfg.distill_mode_choice() not in (
            distill_synth.MODE_AUTO,
            distill_synth.MODE_REQUIRE,
        ):
            return False
        if self._fork_is_gated() or not self._bg_pairs:
            return False
        return not self._recipe_solved and self._recipe_pre is None

    def _start_recipe_presynth(self) -> "dict[str, Any] | None":
        """Draft and grade the lesson while stage B is still drawing.

        Returns the in-flight box, or ``None`` when nothing qualifies.  The thread
        is a daemon and never raises: its whole job is to leave ``resolve_recipe``
        memoised, and every failure is remembered so the learner solves the page
        inline the way it always did.
        """
        if not self._recipe_presynth_wanted():
            return None
        box: dict[str, Any] = {
            "event": threading.Event(),
            "thread": None,
            "l2_wait": {},
            "recipe_sec": 0.0,
            "failed": False,
            "error": "",
        }
        self._recipe_pre = box

        def draft() -> None:
            started = time.perf_counter()
            try:
                held = self._wait_for_l2_active()
                box["l2_wait"] = dict(held)
                self.resolve_recipe_pair()
            except Exception as exc:  # pragma: no cover - the learner retries inline
                box["failed"] = True
                box["error"] = f"{type(exc).__name__}: {exc}"
            finally:
                box["recipe_sec"] = round(time.perf_counter() - started, 6)
                box["event"].set()

        thread = threading.Thread(target=draft, name="xmoe-jit-recipe-presynth", daemon=True)
        box["thread"] = thread
        thread.start()
        return box

    def _await_recipe_presynth(self) -> "dict[str, Any] | None":
        """Take the lesson drafted behind the draw, or ``None`` to solve inline.

        The draft is waited for rather than duplicated: one solve per turn is the
        whole point, so the only exits are the box finishing, the caller having
        asked this pass to stop, and a ceiling that only a wedged vessel can hit.
        A finished draft leaves :meth:`resolve_recipe` memoised, so the pair the
        learner reads back costs zero model calls.
        """
        box = self._recipe_pre
        if box is None:
            return None
        self._recipe_pre = None
        deadline = time.perf_counter() + BG_RECIPE_PRESYNTH_CEILING_S
        while not box["event"].wait(timeout=BG_RECIPE_PRESYNTH_POLL_S):
            if self._bg_stop.is_set() or time.perf_counter() >= deadline:
                break
        thread = box.get("thread")
        if isinstance(thread, threading.Thread) and thread.is_alive():
            # the draft is still drafting: adopting it would mean two solves, and a
            # pass that was asked to stop has no use for either one
            if self._bg_stop.is_set():
                self._note("the lesson drafted behind the draw was left to finish itself")
                return None
            thread.join(timeout=JOIN_TIMEOUT_S)
        if box.get("failed"):
            self._note(
                "the lesson drafted behind the draw did not land, solving it again: "
                + str(box.get("error") or "")
            )
            return None
        held = dict(box.get("l2_wait") or {})
        if self._recipe_row:
            self._recipe_row["solved_behind_the_draw"] = True
        return held

    def start_background_evolve(
        self,
        *,
        pairs: Sequence[ScenePair] | None = None,
        threaded: bool = True,
    ) -> dict[str, Any]:
        """Mature the fork behind the scenes, once the picture is on its way.

        Called after :meth:`render` (or :meth:`finish_evolve`) returned, when the
        UNet and the teacher are off the card.  A caller that wants the learning
        to happen on its own clock -- a worker that stays resident between turns
        -- passes ``threaded=True`` and polls :meth:`bg_evolve_status`.
        """
        cfg = self.config
        status = self.bg_evolve_status()
        if str(cfg.evolve_strategy) == STRATEGY_INLINE:
            status["reason"] = "evolve_strategy is inline; nothing matures in the background"
            return status
        if self.stage not in (STAGE_FINISHED, STAGE_RENDERED):
            status["reason"] = f"the turn is {self.stage!r}; nothing has shipped yet"
            return status
        if not self.fork_id:
            status["reason"] = "no learning fork belongs to this turn"
            return status
        record = self.pool.get(self.fork_id)
        if record is None:
            status["reason"] = f"fork {self.fork_id} is no longer in the pool"
            return status
        if record.state == STATE_GATED_ACTIVE and not self.progressive:
            status["gated"] = True
            status["reason"] = "this fork already graduated; CLIP is optional for it"
            return status
        if record.state == STATE_GATED_ACTIVE:
            # A graduated fork is a graduated *picture*, not the end of the lesson.
            # The 19:41 walk opened its gate at the first chunk and every chapter
            # after it had nothing left to learn from, so a walk that finds its own
            # fork already gated keeps going here: the word stays in the pool, the
            # steps keep accumulating on the scenes this chapter added.
            self._note(
                f"fork {self.fork_id} is already gated_active; progressive mode "
                "keeps maturing it on every scene the story adds"
            )
        chosen = list(self._bg_pairs) if pairs is None else list(pairs)
        if not chosen:
            status["reason"] = "no teacher conditioning was cached for this scene"
            return status
        if status["running"]:
            status["reason"] = "a background learner is already running"
            return status
        # After-hours teaching happens while the vessel owns this card again, so
        # it teaches from the host: park the bank and the cached teacher rows
        # before the first step, and pairs a caller handed in from the card come
        # home along with everything else.
        self._retire_to_host(reason="the learner matures behind the L2 cache")
        self._bg_pairs = [_host_pair(pair) for pair in chosen]
        self._bg_yield.clear()
        self._bg_stop.clear()
        self._bg_row = _blank_bg_row()
        self._bg_row["state"] = "running"
        self._bg_row["fork_id"] = str(self.fork_id)
        if threaded:
            self._bg_thread = threading.Thread(
                target=self._background_loop, name="xmoe-jit-bg-evolve", daemon=True
            )
            self._bg_thread.start()
        else:
            self._bg_thread = None
            self._background_loop()
        status = self.bg_evolve_status()
        status["started"] = True
        return status

    def _l2_ledger_row(self, base_url: str) -> dict[str, Any]:
        """One read of the co-processor ledger, reduced to what the wait needs.

        ``reachable`` is the important field: a server that does not answer, or
        answers 404 because it is not a Strata engine at all, must not make the
        learner hold still -- the wait exists only for an engine that is genuinely
        mid-promote.
        """
        row: dict[str, Any] = {"state": "", "reachable": False, "reason": ""}
        if not base_url:
            row["reason"] = "no llm endpoint"
            return row
        try:
            raw = llm_client.l2_status(base_url, timeout=BG_L2_STATUS_TIMEOUT_S)
        except Exception as exc:  # pragma: no cover - a ledger read never raises
            row["reason"] = f"{type(exc).__name__}: {exc}"
            return row
        if not isinstance(raw, Mapping):
            row["reason"] = "no ledger answer"
            return row
        status = 0
        try:
            status = int(raw.get("status") or 0)
        except (TypeError, ValueError):
            status = 0
        body = raw.get("body")
        if status == 404 or not isinstance(body, Mapping):
            row["reason"] = f"no /v1/l2/status ledger (HTTP {status or 'unreachable'})"
            return row
        row["state"] = str(body.get("state") or "unknown")
        row["reachable"] = True
        return row

    def _wait_for_l2_active(self, *, for_card: bool = False) -> dict[str, Any]:
        """Hold the learner's first chat call until the banks are home.

        Returns a small observation row (``outcome`` / ``waited_ms`` / ``states``)
        and can never raise: the wait is a courtesy to the engine, not a
        precondition, so anything unexpected lets the lesson start at once.

        ``states`` records every ledger answer that actually arrived and
        ``blips`` counts the reads that did not.  A server that never answered at
        all -- a 404, or an endpoint that is not a Strata engine -- is no reason to
        hold still.  A server that answered once and then went quiet is a different
        animal: on 8002 the promote that follows a demoted reading takes 7.3 s, and
        during those seconds its socket starves, so the first unread read after a
        real state is waited out rather than called "nothing to wait for".

        ``for_card`` is the same patience paid by a pass that is about to sit on
        the GPU rather than about to spend a chat call.  The thing being dodged is
        the engine's promote, not the question, so a turn running the built-in
        lesson still owes it: on 8002 that turn read 7,033 MiB of room that only
        existed while the promote was queued, mounted beside it, and left the tier
        at 25 of 43 banks.
        """
        row: dict[str, Any] = {
            "outcome": "",
            "waited_ms": 0.0,
            "states": [],
            "blips": 0,
            "max_s": 0.0,
            "reason": "",
        }
        try:
            cfg = self.config
            base = str(getattr(cfg, "llm_base_url", "") or "").strip()
            if not base:
                row["outcome"] = "no_llm_endpoint"
                return row
            if cfg.distill_mode_choice() == DISTILL_MODE_OFF and not for_card:
                # Nothing is about to be asked of the vessel, so there is nothing
                # to de-conflict about a chat call.  A pass reaching for the card
                # pays the wait regardless: the card is what the promote needs.
                row["outcome"] = "distill_off"
                return row
            ceiling = _env_seconds(BG_L2_WAIT_MAX_ENV, DEFAULT_BG_L2_WAIT_MAX_S,
                                   floor=0.0, ceiling=60.0)
            step = _env_seconds(BG_L2_WAIT_POLL_ENV, DEFAULT_BG_L2_WAIT_POLL_S,
                                floor=0.05, ceiling=5.0)
            row["max_s"] = ceiling
            started = time.monotonic()
            while True:
                info = self._l2_ledger_row(base)
                if not info.get("reachable"):
                    if not row["states"]:
                        # nobody was ever home: one read is enough to know there is
                        # no promote to dodge, exactly as before.
                        row["outcome"] = "not_waiting"
                        row["reason"] = str(info.get("reason") or "")
                        row["waited_ms"] = round((time.monotonic() - started) * 1000.0, 3)
                        return row
                    left = ceiling - (time.monotonic() - started)
                    row["blips"] = int(row["blips"]) + 1
                    if left <= 0.0:
                        row["outcome"] = "timeout"
                        row["reason"] = (
                            f"the ledger went quiet after {str(row['states'][-1])!r} "
                            f"({int(row['blips'])} unread reads inside {ceiling}s)"
                        )
                        row["waited_ms"] = round((time.monotonic() - started) * 1000.0, 3)
                        return row
                    time.sleep(min(step, left))
                    continue
                state = str(info.get("state") or "")
                row["states"].append(state)
                if state == L2_STATE_ACTIVE:
                    row["outcome"] = "active" if row["states"][:-1] else "already_active"
                    row["waited_ms"] = round((time.monotonic() - started) * 1000.0, 3)
                    return row
                left = ceiling - (time.monotonic() - started)
                if left <= 0.0:
                    row["outcome"] = "timeout"
                    row["reason"] = f"the ledger still said {state!r} after {ceiling}s"
                    row["waited_ms"] = round((time.monotonic() - started) * 1000.0, 3)
                    return row
                time.sleep(min(step, left))
        except Exception as exc:  # pragma: no cover - a courtesy wait never bites
            row["outcome"] = "probe_failed"
            row["reason"] = f"{type(exc).__name__}: {exc}"
            return row

    def _background_loop(self) -> None:
        """Chunked distill a new request can take over at a step boundary.

        Every chunk ends by writing the weights and the ledger to SSD, so an
        interruption -- or a crash -- loses at most ``BG_CHUNK_STEPS`` steps of
        maths and never a graduation.  The whole chunk runs under ``self._lock``,
        which is exactly why :meth:`yield_background` must never take it.

        Adam and its guard are built once for the session and handed into every
        chunk.  Rebuilding them per chunk reset the first and second moments at
        each chunk edge, and on the real 2560 -> 2048 Perceiver that amnesia is
        what made ``cos_cond`` oscillate (measured +0.55 then -0.37) instead of
        climbing to the graduation bar.

        The lesson is handed into every chunk as well: a self-written
        ``compute_distill_loss`` that was only ever asked for a plan and a
        diagnosis never actually taught a single step, which is what the real box
        measured (8 steps to ``budget``, and the maths was still the built-in one).
        A lesson that lies mid-run is retired once and the pass continues on the
        built-in loss -- see :meth:`_lesson_clip_loss`.

        The rate is held at :meth:`_bg_learn_rate`, i.e. at most
        :data:`DEFAULT_BG_LEARN_RATE`, for the same reason: one calm walk beats
        a hot one that overshoots the bar every few dozen steps.  The guard
        ceiling is :meth:`_bg_grad_clip` rather than ``max_grad_norm`` read
        flat, because a global-norm clip hands one number to every trainable
        element at once and so squeezes a big bridge harder than a small one
        for no reason but its size -- the flat reading is what the real box
        measured as 111 of 120 steps clipped with ``eval_cos`` frozen at 0.440.

        A walk that has stopped is ended early.  Once
        :data:`DEFAULT_BG_STALL_CHUNKS` chunks in a row have improved neither
        cosine by :data:`DEFAULT_BG_STALL_EPS`, the pass reports ``stalled``
        rather than spending the rest of the budget reproducing the same
        number: the real box pasted 0.440 into the progress row from step 32
        through step 120 for want of this rule.  A self-written lesson with its
        one revision still unspent gets that revision *first*, because a stuck
        walk may be the lesson's fault rather than the problem's.

        A walk that is going *backwards* is cut short sooner.  Once
        :data:`DEFAULT_BG_REGRESSION_CHUNKS` chunks in a row have each lost both
        the quality floor and the empty-condition difference while the lesson was
        doing the teaching, the walk is put back on the best weights it ever
        banked and handed the built-in loss: the 11:39 box retreated for 96 steps
        on its own lesson -- ``delta_cos_cond`` 0.6977 down to 0.6126, every
        degraded chunk written to SSD on the way -- and neither the stall rule nor
        the one revision noticed, because both of them only ask whether anything
        moved.  Requiring *both* scores to fall is what keeps a healthy walk alone:
        one climbing toward its answer dips the raw cosine while the difference
        runs up behind it.

        The maturation budget counts maths, not waiting.  Solving the lesson --
        the hold for the L2 banks, the vessel call, the isolated grading, and any
        one-shot revision -- is banked in ``setup_sec`` and reported as
        ``recipe_sec``, so a 117 s first draft on the real box cannot eat a 120 s
        learning budget and end the pass as ``budget`` after eight steps.

        Borrowing the card is waiting too.  Sizing the pass, reading what the
        driver already has free, asking the engine to park cold banks, and the
        mount itself all happen before step one and land in the same
        ``setup_sec`` -- and every exit path hands the room straight back, so a
        pass that matured on the GPU leaves the vessel's ``l2_promote`` with
        exactly the banks it had before we asked.
        """
        cfg = self.config
        row = self._bg_row
        opened = time.perf_counter()
        # the progress row answers "what did *this* pass teach", so the turn-wide
        # lesson counters are banked here and reported as a delta
        self._bg_lesson_baseline = (
            int(self._recipe_loss_steps),
            len(self._recipe_loss_faults),
        )
        setup_sec = 0.0
        optimizer: "torch.optim.Adam | None" = None
        guard: "JitGuard | None" = None
        recipe: "distill_synth.RecipeHandle | None" = None
        snapshot: dict[str, Any] = {}
        history: list[dict[str, Any]] = []
        revised = False
        # the stall watch: the best each score has reached so far, the loss the
        # last chunk scored, and how many chunks in a row have improved on none of
        # them -- raw cosines, empty-condition difference, loss
        best_cos = float("-inf")
        best_pooled = float("-inf")
        best_delta = float("-inf")
        last_loss: "float | None" = None
        flat_chunks = 0
        # the regression watch: what the previous chunk measured, how many chunks
        # in a row both scores have fallen on, which lesson this chunk was taught
        # by, and whether the walk has already been put back on its best
        prev_quality: "float | None" = None
        prev_delta: "float | None" = None
        slip_chunks = 0
        lesson_id = 0
        rolled_back = False
        # a new walk gets its own verdict: the ban below is per walk, not per
        # session, so a maturation that diverged at 07:20 does not silence the
        # next chapter's clean walk
        self._bg_diverged = False

        def learning_time() -> float:
            """Seconds spent on steps: the wall clock minus the lesson's own time."""
            return (time.perf_counter() - opened) - setup_sec

        def note_state(state: str, reason: str) -> None:
            if row.get("state") == "running":
                row["state"] = str(state)
            if reason:
                row["reason"] = str(reason)
            self._progress(
                "bg_evolve",
                str(state),
                fields={
                    "step": int(row["steps"]),
                    "cos_cond": row.get("eval_cos"),
                    "cos_pooled": row.get("eval_cos_pooled"),
                    "device": str(self._bg_card.get("device") or ""),
                    "reason": str(reason),
                },
            )

        def revise_lesson(
            trigger: str,
            diagnosis: Mapping[str, Any],
            *,
            allowed: bool = True,
        ) -> bool:
            """Hand the trace back to the vessel once and rewrite the lesson.

            One chance per pass, shared by the two ways trouble shows itself: the
            lesson reporting it, and the probe showing that nothing moves any
            more.  A lesson that keeps failing is a bad lesson rather than a
            schedule, so the rewrite is spent once and never banked twice.

            ``allowed`` is the patience gate.  A rewrite costs a full vessel call --
            around 200 seconds on the real box -- and during a warmup the rate is
            deliberately a fraction of what it will be, so trouble reported inside
            the ramp says nothing about the lesson.  A refusal must not spend the
            chance: the pass keeps it for the chunk where the walk has really run.
            """
            nonlocal recipe, snapshot, optimizer, guard, setup_sec, revised
            if revised or recipe is None:
                return False
            if cfg.distill_mode_choice() != distill_synth.MODE_AUTO:
                return False
            if not allowed:
                return False
            revised = True
            started = time.perf_counter()
            fresh, fresh_page = self.resolve_recipe_pair(
                ignore_cache=True, telemetry=self._bg_telemetry(history, diagnosis)
            )
            setup_sec += time.perf_counter() - started
            rewrote = fresh is not None and fresh is not recipe
            if self._recipe_row:
                self._recipe_row["recipe_sec"] = round(setup_sec, 6)
                self._recipe_row["revision"] = {
                    "trigger": str(trigger),
                    "reason": str(diagnosis.get("reason") or ""),
                    "rewritten": bool(rewrote),
                }
            if not rewrote:
                return False
            recipe = fresh
            snapshot = fresh_page
            optimizer = None
            guard = None
            self._bg_optimizer = None
            self._bg_guard = None
            self._note(
                f"the background learner rewrote its lesson ({trigger}): "
                f"{str(diagnosis.get('reason') or diagnosis.get('status') or '')}"
            )
            return True

        try:
            # The lesson is solved *before* step one: an unverified file never
            # reaches this process, so a self-written loss cannot burn a chunk of
            # the maturation budget before anyone notices.
            setup_started = time.perf_counter()
            pre = self._await_recipe_presynth()
            if pre is not None:
                held = pre
                self._note(
                    "the lesson was already drafted and graded behind the draw, "
                    f"the learner paid {round(time.perf_counter() - setup_started, 3)}s for it"
                )
            else:
                held = self._wait_for_l2_active()
                if held.get("waited_ms"):
                    self._note(
                        "the background learner held its first lesson call "
                        f"{held.get('waited_ms')}ms for the L2 banks ({held.get('outcome')})"
                    )
            recipe, snapshot = self.resolve_recipe_pair()
            setup_sec += time.perf_counter() - setup_started
            # "require" means the operator asked for the self-written lesson and
            # nothing else, so a lesson that cannot plan is reported as a failure;
            # "auto" means the pass must mature whichever maths gets it there.
            strict_setup = cfg.distill_mode_choice() == distill_synth.MODE_REQUIRE
            if self._recipe_row:
                self._recipe_row["l2_wait"] = dict(held)
                self._recipe_row["recipe_sec"] = round(setup_sec, 6)
            # Where this pass teaches is decided once, before step one, from the
            # lesson's own page: the size it implies, what the driver has free,
            # and only if that is not enough how many cold banks to park.
            plan_row = self._bg_plan_row(recipe, snapshot)
            card_opened = time.perf_counter()
            row.update(self._bg_open_card(plan_row=plan_row, snapshot=snapshot))
            setup_sec += time.perf_counter() - card_opened
            # A lesson may name a rate curve; the cap inside keeps a ramp sized
            # for a thousand steps from stalling a walk of a few dozen.
            shape = _bg_lr_shape(
                self._bg_learn_rate(),
                plan_row.get("schedule"),
                plan_row.get("warmup_steps"),
                cfg.bg_evolve_max_steps,
            )
            # the same span the rate curve capped its ramp to, so the patience
            # gate below knows when the walk has actually reached its named rate
            ramp = _bg_warmup_span(
                plan_row.get("schedule"),
                plan_row.get("warmup_steps"),
                cfg.bg_evolve_max_steps,
            )
            # the rate each param group was built with, so a curve scales the
            # lesson's per-surface rates instead of flattening them
            group_rates: list[float] = []
            anchor = 0.0
            while True:
                if int(row["steps"]) >= int(cfg.bg_evolve_max_steps):
                    note_state(
                        "max_steps",
                        f"spent bg_evolve_max_steps {int(cfg.bg_evolve_max_steps)}",
                    )
                    break
                if self._bg_stop.is_set():
                    note_state("stopped", "the caller stopped the learner")
                    break
                if self._bg_yield.is_set():
                    note_state(
                        "yielded", "a new request arrived; the newest weights are on SSD"
                    )
                    break
                with self._lock:
                    if optimizer is None:
                        params = self.bank.trainable_parameters(self.train_keys)
                        if not params:
                            note_state("no_params", "nothing trainable in the bank")
                            break
                        ceiling = self._bg_learn_rate()
                        fair_clip = self._bg_grad_clip(params)
                        if recipe is None:
                            rate = ceiling
                            clip_to = fair_clip
                            trainable = params
                        else:
                            # A lesson may ask for any rate it can justify, but
                            # never hotter than the ceiling the oscillation was
                            # measured against, and it may split that rate per
                            # named surface -- the thing a hand-written loop
                            # never managed for a Perceiver beside a LoRA.
                            #
                            # Planning is the lesson reading its snapshot, and a
                            # self-written reader can look at the wrong shelf: on
                            # the real box a plan that reached for a key the page
                            # does carry in a different place raised KeyError and
                            # the whole maturation died at step zero.  The lesson
                            # is still a good *loss*, so outside strict mode the
                            # plan alone is set aside and the built-in rate keeps
                            # the pass running.
                            try:
                                rate = recipe.learn_rate(ceiling, ceiling=ceiling)
                                # A lesson may ask for more room than the bridge
                                # owns, never for less: the size budget is a floor
                                # here too, or a plan that copies the familiar flat
                                # 1.0 rebuilds the strangulation the 0.440 plateau
                                # came from.  An *explicit* ceiling is a different
                                # animal: the 07:20 lesson named 1.0, the floor
                                # raised it to 73.0879, and the walk stepped at
                                # 850.399 -- a guard that reports a number nobody
                                # chose is a guard that is not guarding.  So a
                                # named value stands as given, and only an
                                # unnamed one takes the size budget.
                                asked = None
                                try:
                                    asked = recipe.max_grad_norm_requested()
                                except Exception as exc:  # pragma: no cover
                                    self._note(
                                        "the lesson's gradient ceiling was "
                                        f"unreadable: {type(exc).__name__}: {exc}"
                                    )
                                if asked is not None and float(asked) > 0.0:
                                    clip_to = float(asked)
                                    if clip_to < fair_clip:
                                        self._note(
                                            "the lesson named a gradient ceiling of "
                                            f"{clip_to:g}, tighter than this bridge's "
                                            f"own budget of {fair_clip:g}, and the "
                                            "named value is the one being enforced"
                                        )
                                else:
                                    clip_to = max(
                                        recipe.max_grad_norm(fair_clip), fair_clip
                                    )
                                trainable = recipe.param_groups(
                                    self._named_trainable_parameters(),
                                    rate,
                                    recipe.weight_decay(0.0),
                                )
                                stats = self._recipe_align(recipe, snapshot)
                            except Exception as exc:
                                if strict_setup:
                                    raise
                                fault = f"{type(exc).__name__}: {exc}"
                                rate = ceiling
                                clip_to = fair_clip
                                trainable = params
                                self._note(
                                    "the self-written lesson could not plan this pass, "
                                    "so the built-in rate and grouping carried it: "
                                    f"{fault}"
                                )
                                if self._recipe_row:
                                    self._recipe_row["plan_fallback"] = {
                                        "reason": fault,
                                        "rate": float(ceiling),
                                        "max_grad_norm": float(fair_clip),
                                    }
                            else:
                                if stats and self._recipe_row:
                                    self._recipe_row["recipe_init"] = stats
                        optimizer = torch.optim.Adam(trainable, lr=rate)
                        guard = JitGuard(
                            self.bank,
                            optimizer,
                            max_grad_norm=clip_to,
                        )
                        # a lease may only be handed back once the optimizer's
                        # moments have let go of the card, so the cleanup has to be
                        # able to find them from outside this lock
                        self._bg_optimizer = optimizer
                        self._bg_guard = guard
                        group_rates = [
                            float(group["lr"]) for group in optimizer.param_groups
                        ]
                        anchor = max(1e-12, float(rate))
                    if shape is not None and optimizer is not None and group_rates:
                        # the curve is a shape on the rate, so it scales every
                        # group the lesson sized rather than overwriting them
                        factor = float(shape(int(row["steps"]))) / anchor
                        for group, base_lr in zip(optimizer.param_groups, group_rates):
                            group["lr"] = base_lr * factor
                    # One out-of-memory on the card is not a failed turn.  Step off
                    # the GPU, hand the room back, and let the lock rebuild the
                    # optimiser for the host: torch moves a parameter and not its
                    # Adam moments, so the moments must be thrown away rather than
                    # dragged -- and rebuilding them costs a fraction of one step.
                    # ``_bg_oom_rescue`` is the only thing that may swallow this:
                    # it says no for any other failure, and it says no twice, so
                    # the chunk is retried on the host exactly once.
                    # what the lesson had taught before this chunk, and which
                    # lesson it was, so the chunk can say whether the lesson moved
                    # the model at all -- and whether a rewrite just landed
                    lesson_steps_before = int(self._recipe_loss_steps)
                    lesson_id_now = id(recipe)
                    try:
                        rows = self._train(
                            BG_CHUNK_STEPS,
                            self._bg_pairs,
                            stage="background",
                            yield_check=lambda: self._bg_yield.is_set()
                            or self._bg_stop.is_set(),
                            optimizer=optimizer,
                            guard=guard,
                            recipe=recipe,
                            recipe_snapshot=snapshot,
                        )
                    except Exception as exc:
                        if not self._bg_oom_rescue(exc):
                            raise
                        optimizer = None
                        guard = None
                        row.update(_card_telemetry(self._bg_card))
                        continue
                    row["steps"] = int(row["steps"]) + len(rows)
                    row["chunks"] = int(row["chunks"]) + 1
                    probe = self._bg_probe()
                    row["eval_cos"] = probe.get("cos_cond")
                    row["eval_cos_pooled"] = probe.get("cos_pooled")
                    self._persist_background(len(rows))
                    self._bg_note_best(probe, steps=int(row["steps"]))
                    # a chunk that measured a better difference says so where the
                    # next turn will read it, not only in this chunk's progress
                    self._remember_delta(probe)
                    self._progress(
                        "bg_evolve",
                        "chunk",
                        fields={
                            "step": int(row["steps"]),
                            "chunks": int(row["chunks"]),
                            "loss": probe.get("loss"),
                            "cos_cond": probe.get("cos_cond"),
                            "cos_pooled": probe.get("cos_pooled"),
                            "delta_cos_cond": probe.get("delta_cos_cond"),
                            "delta_cos_pooled": probe.get("delta_cos_pooled"),
                            "delta_rel_mse_cond": probe.get("delta_rel_mse_cond"),
                            "device": str(self._bg_card.get("device") or ""),
                            "vram_mib": self._bg_card.get("gpu_peak_mib"),
                            "l2_banks_active": self._bg_banks_active(),
                        },
                    )
                    history.extend(
                        {
                            "step": int(row["steps"]) - len(rows) + index + 1,
                            "loss": entry.get("loss_clip"),
                            "cos_cond": entry.get("cos_cond"),
                            "cos_pooled": entry.get("cos_pooled"),
                            "grad_norm": entry.get("grad_norm"),
                            "refused": str(entry.get("refused") or ""),
                        }
                        for index, entry in enumerate(rows)
                    )
                    if len(history) > 400:
                        del history[: len(history) - 300]
                    cos_cond = probe.get("cos_cond")
                    cos_pooled = probe.get("cos_pooled")
                    # ---- stall watch: read what the walk did before anything is
                    # judged on it.  The first chunk always counts as the gain,
                    # because it improves on nothing at all.
                    delta_now = probe.get("delta_cos_cond")
                    loss_now = probe.get("loss")
                    gained = (
                        cos_cond is not None
                        and float(cos_cond) > best_cos + DEFAULT_BG_STALL_EPS
                    ) or (
                        cos_pooled is not None
                        and float(cos_pooled) > best_pooled + DEFAULT_BG_STALL_EPS
                    ) or (
                        delta_now is not None
                        and float(delta_now) > best_delta + DEFAULT_BG_STALL_EPS
                    ) or (
                        loss_now is not None
                        and last_loss is not None
                        and float(loss_now) < float(last_loss) - DEFAULT_BG_STALL_EPS
                    )
                    if cos_cond is not None:
                        best_cos = max(best_cos, float(cos_cond))
                    if cos_pooled is not None:
                        best_pooled = max(best_pooled, float(cos_pooled))
                    if delta_now is not None:
                        best_delta = max(best_delta, float(delta_now))
                    if loss_now is not None:
                        last_loss = loss_now
                    # ---- the patience gate for a rewrite.  A rewrite is a full
                    # vessel call -- 180 to 200 seconds on the real box -- and
                    # inside a warmup the rate is a deliberate fraction of the
                    # named one, so trouble reported there has no evidence behind
                    # it: the box rewrote at step 24 of a walk capped to a
                    # fifteen-step ramp and lost the rest of the budget to the ask.
                    allowed = (not gained) and int(row["steps"]) >= max(
                        ramp + BG_REVISION_MIN_PAD, BG_REVISION_MIN_STEPS
                    )
                    diagnosis: "dict[str, Any] | None" = None
                    if recipe is not None:
                        diagnosis = recipe.diagnose(history, snapshot)
                        diagnoses = self._recipe_row.setdefault("diagnoses", [])
                        if len(diagnoses) < 96:
                            diagnoses.append(diagnosis)
                        if (
                            str(diagnosis.get("status") or "")
                            in distill_synth.REVISION_STATUSES
                            and revise_lesson(
                                str(diagnosis.get("status") or ""),
                                diagnosis,
                                allowed=allowed,
                            )
                        ):
                            # The lesson itself reported trouble, and a fresh
                            # page means fresh maths: start the stall watch over
                            # so the new lesson gets its own patience window.
                            flat_chunks = 0
                    cleared = (
                        cos_cond is not None
                        and cos_pooled is not None
                        and float(cos_cond) >= float(cfg.bg_evolve_target_cos)
                        and float(cos_pooled) >= float(cfg.bg_evolve_target_pooled)
                    )
                    #: ---- divergence watch.  A chunk that blows up is not a
                    #  chunk that got worse: the 07:20 lesson ran 0.797917 ->
                    #  48.195941 inside its first eight steps, the referee wrote
                    #  {"status": "diverged", "action": "rollback", "reason": "loss
                    #  rising"} for that very chunk, and the walk still accepted all
                    #  eight steps, banked them as its best and graduated on the
                    #  in-sample 0.999357 they left behind.  Three readings are
                    #  asked, and any one of them is enough: the lesson's own
                    #  verdict, a loss that ran away from the loss this chunk
                    #  started on, and a gradient far past the ceiling the walk was
                    #  handed.  The per-step refusal cannot see this -- it only
                    #  rejects values above ``max(1e4, first * 10)`` -- and the
                    #  regression watch cannot either, because it wants two
                    #  *degraded* chunks in a row before it acts.
                    loudest: "float | None" = None
                    for entry in rows:
                        value = _finite_or_none(entry.get("grad_norm"))
                        if value is not None and (
                            loudest is None or float(value) > float(loudest)
                        ):
                            loudest = float(value)
                    blowup = chunk_divergence_verdict(
                        loss_before=(
                            rows[0].get("loss_clip") if rows else None
                        ),
                        loss_now=loss_now,
                        grad_norm_max=loudest,
                        max_grad_norm=(
                            None if guard is None else float(guard.max_grad_norm)
                        ),
                        diagnosis_status=(diagnosis or {}).get("status"),
                        diagnosis_action=(diagnosis or {}).get("action"),
                        loss_ratio=cfg.bg_divergence_loss_ratio_choice(),
                        grad_ratio=cfg.bg_divergence_grad_ratio_choice(),
                    )
                    if bool(blowup["diverged"]):
                        self._bg_diverged = True
                        blowing = str(blowup["reason"] or "this chunk diverged")
                        outcome = self._bg_rollback_to_best(reason=blowing)
                        restored = dict(outcome.get("probe") or {})
                        # the lesson has just been shown blowing the model up; the
                        # built-in loss carries the rest of the walk, and the
                        # watches start over under it
                        recipe = None
                        flat_chunks = 0
                        # and this chunk may not graduate however high it scored,
                        # because the number it scored is the number it blew up on
                        cleared = False
                        if restored:
                            cos_cond = restored.get("cos_cond")
                            cos_pooled = restored.get("cos_pooled")
                        self._progress(
                            "bg_evolve",
                            "diverged",
                            fields={
                                "step": int(row["steps"]),
                                "chunks": int(row["chunks"]),
                                "loss_first_chunk": _finite_or_none(
                                    rows[0].get("loss_clip") if rows else None
                                ),
                                "loss_last_chunk": loss_now,
                                "grad_norm_max": loudest,
                                "max_grad_norm": (
                                    None
                                    if guard is None
                                    else float(guard.max_grad_norm)
                                ),
                                "diagnosis_status": (diagnosis or {}).get("status"),
                                "rolled_back_to_step": int(
                                    outcome.get("steps") or 0
                                ),
                                "restored": bool(outcome.get("rolled_back")),
                                "cos_cond": row.get("eval_cos"),
                                "cos_pooled": row.get("eval_cos_pooled"),
                                "delta_cos_cond": restored.get("delta_cos_cond"),
                                "loss_source": "builtin",
                                "device": str(self._bg_card.get("device") or ""),
                                "l2_banks_active": self._bg_banks_active(),
                            },
                        )
                        self._note(f"background walk diverged: {blowing}")
                    if cleared:
                        if not row["gated"] and self._graduate_fork(
                            probe, steps=int(row["steps"])
                        ):
                            row["gated"] = True
                        row["reason"] = (
                            f"both cosines cleared the bar "
                            f"(cos_cond={float(cos_cond):.4f}, "
                            f"cos_pooled={float(cos_pooled):.4f})"
                        )
                        self._progress(
                            "bg_evolve",
                            "gated_active" if row["gated"] else "gate_refused",
                            fields={
                                "step": int(row["steps"]),
                                "cos_cond": cos_cond,
                                "cos_pooled": cos_pooled,
                                "graduation_mode": cfg.graduation_mode_choice(),
                                "progressive": bool(self.progressive),
                                "device": str(self._bg_card.get("device") or ""),
                                "l2_banks_active": self._bg_banks_active(),
                            },
                        )
                        if self.progressive:
                            # A walking story books the graduation and keeps the
                            # lesson running.  Chapter one of the 19:41 box cleared
                            # both cosines at step 1 of 120, wrote cutoff_reason
                            # "gated", and every chapter after it was drawn from the
                            # same one step -- the walk had ended because a gate
                            # opened, which is exactly what progressive mode exists
                            # to stop.  The graduation stays recorded (the fork is
                            # gated_active in the pool, the ledger holds the delta);
                            # only the state stops saying "over", so the reason this
                            # walk really stopped -- the next chapter arriving, its
                            # steps or its seconds -- is the reason written.
                            row["state"] = "running"
                            if row["gated"]:
                                self._note(
                                    f"fork {self.fork_id} is gated_active at step "
                                    f"{int(row['steps'])}; progressive mode keeps "
                                    "learning until the next chapter needs the card"
                                )
                        else:
                            # The old contract: one graduation closes phase A, and the
                            # row says so -- off stays every byte of what it always was.
                            row["state"] = "gated" if row["gated"] else "gate_refused"
                            if str(cfg.evolve_strategy) == STRATEGY_BACKGROUND:
                                break
                    # ---- a wall is a wall, however much budget is left
                    if gained or cleared:
                        flat_chunks = 0
                    else:
                        flat_chunks += 1
                    # ---- regression watch.  A lesson can be well-behaved and
                    # still teach the wrong thing, and then the walk simply
                    # retreats: the 11:39 box lost quality AND the empty-condition
                    # difference on every chunk after the first: over twelve chunks
                    # the referee's loss climbed 3.1006 -> 3.7229 while the
                    # difference fell 0.6977 -> 0.6126, and 95 s went on a lesson
                    # rewrite between chunks 5 and 6.  It stopped only at step 96,
                    # and every chunk of that retreat was already written to SSD.
                    # The stall watch cannot see a retreat,
                    # because it only asks whether anything moved.  Both halves have
                    # to fall together for a chunk to count: a walk climbing toward
                    # its answer routinely dips ``cos_cond`` while
                    # ``delta_cos_cond`` runs up behind it, and that walk is exactly
                    # what this guard must never touch.  Only a chunk the lesson
                    # itself taught counts, so a walk already running on the
                    # built-in loss keeps the patience it has always had, and
                    # nothing is judged before the walk has reached its named rate.
                    taught_by_lesson = (
                        int(self._recipe_loss_steps) - lesson_steps_before > 0
                    )
                    quality_now = _finite_or_none(probe.get("quality"))
                    if lesson_id_now != lesson_id:
                        # a rewritten lesson gets its own patience window, exactly
                        # the way the stall watch does one chunk up
                        lesson_id = lesson_id_now
                        slip_chunks = 0
                        prev_quality, prev_delta = None, None
                    quality_was, delta_was = prev_quality, prev_delta
                    prev_quality, prev_delta = quality_now, delta_now
                    if (
                        taught_by_lesson
                        and quality_now is not None
                        and delta_now is not None
                        and quality_was is not None
                        and delta_was is not None
                        and float(quality_now)
                        < float(quality_was) - DEFAULT_BG_STALL_EPS
                        and float(delta_now) < float(delta_was) - DEFAULT_BG_STALL_EPS
                        and int(row["steps"])
                        >= max(ramp + BG_REVISION_MIN_PAD, BG_REVISION_MIN_STEPS)
                    ):
                        slip_chunks += 1
                    else:
                        slip_chunks = 0
                    if (
                        slip_chunks >= DEFAULT_BG_REGRESSION_CHUNKS
                        and not rolled_back
                        and cfg.bg_regression_guard_choice()
                    ):
                        loss_txt = "n/a" if loss_now is None else f"{float(loss_now):.4f}"
                        retreating = (
                            f"the self-written lesson moved the walk backwards on "
                            f"{slip_chunks} chunks in a row: quality "
                            f"{float(quality_was):.4f} -> {float(quality_now):.4f} "
                            f"and delta_cos_cond {float(delta_was):.4f} -> "
                            f"{float(delta_now):.4f}, loss {loss_txt} at step "
                            f"{int(row['steps'])}"
                        )
                        outcome = self._bg_rollback_to_best(reason=retreating)
                        rolled_back = True
                        slip_chunks = 0
                        # the lesson has been shown making this model worse, over
                        # and over; the built-in loss carries the rest of the walk
                        recipe = None
                        # the walk starts again from the weights it was just handed
                        # back, under a loss it has not been judged on yet
                        flat_chunks = 0
                        restored = dict(outcome.get("probe") or {})
                        self._progress(
                            "bg_evolve",
                            "regressed",
                            fields={
                                "step": int(row["steps"]),
                                "chunks": int(row["chunks"]),
                                "rolled_back_to_step": int(outcome.get("steps") or 0),
                                "restored": bool(outcome.get("rolled_back")),
                                "cos_cond": row.get("eval_cos"),
                                "cos_pooled": row.get("eval_cos_pooled"),
                                "delta_cos_cond": restored.get("delta_cos_cond"),
                                "loss": restored.get("loss"),
                                "loss_source": "builtin",
                                "device": str(self._bg_card.get("device") or ""),
                                "l2_banks_active": self._bg_banks_active(),
                            },
                        )
                        self._note(f"background learner cut its own lesson: {retreating}")
                    if flat_chunks >= DEFAULT_BG_STALL_CHUNKS and not cleared:
                        cos_now = "n/a" if cos_cond is None else f"{float(cos_cond):.4f}"
                        pooled_now = (
                            "n/a" if cos_pooled is None else f"{float(cos_pooled):.4f}"
                        )
                        delta_txt = (
                            "n/a" if delta_now is None else f"{float(delta_now):.4f}"
                        )
                        loss_txt = "n/a" if loss_now is None else f"{float(loss_now):.4f}"
                        stuck = {
                            "status": "stalled",
                            "reason": (
                                f"neither cosine, the empty-condition difference nor "
                                f"the loss gained {DEFAULT_BG_STALL_EPS:g} across "
                                f"{DEFAULT_BG_STALL_CHUNKS} chunks (cos_cond={cos_now}, "
                                f"cos_pooled={pooled_now}, "
                                f"delta_cos_cond={delta_txt}, loss={loss_txt} at step "
                                f"{int(row['steps'])})"
                            ),
                        }
                        # A self-written lesson still has its one revision
                        # unspent?  Ask for it before stepping off the clock --
                        # the walk that is stuck may be the lesson's walk, not
                        # the problem's.
                        if revise_lesson("stalled", stuck, allowed=allowed):
                            flat_chunks = 0
                        else:
                            note_state("stalled", stuck["reason"])
                            break
                if self._bg_yield.is_set():
                    note_state(
                        "yielded", "a new request arrived; the newest weights are on SSD"
                    )
                    break
                budget = float(cfg.bg_evolve_budget_s)
                if budget > 0.0 and learning_time() >= budget:
                    note_state(
                        "budget",
                        f"bg_evolve_budget_s {budget:g}s spent at step "
                        f"{int(row['steps'])}",
                    )
                    break
        except Exception as exc:  # pragma: no cover - a learner must not die silent
            row["state"] = "error"
            row["reason"] = f"{type(exc).__name__}: {exc}"
            self._note(f"background learner died: {row['reason']}")
        finally:
            taught_for = learning_time()
            # the walk is over: say why it stopped, and under ``anytime`` put the
            # best it ever scored back on the bridge before the card goes home
            self._bg_anytime_cutoff(row, taught_for=taught_for)
            self._bg_close_card()
            # Each chunk wrote the difference it measured on the scenes the closed
            # form was fitted on -- the honest number for a progress row, and the
            # one a memorising ridge is best at.  A refusal on unseen scenes
            # followed by one more chunk therefore put the memorised 0.999977 back
            # where the next chapter reads it, reopening the very shortcut the gate
            # had just closed.  A walk the gate turned away therefore ends by
            # writing its held-out score, so the ledger's last word is the one an
            # unseen chapter can stand on.
            self._remember_generalisation_in_ledger()
            # The walk's last chunk measured a difference the ledger file has not
            # seen yet: only a graduation or a following chunk writes it, so a walk
            # that ran out of clock on its best chunk left the next chapter reading
            # the number from before that walk.
            self._persist_delta_ledger()
            row["elapsed_sec"] = round(taught_for, 6)
            row["recipe_sec"] = round(setup_sec, 6)
            if row.get("state") == "running":
                row["state"] = "idle"

    def _remember_generalisation_in_ledger(self) -> None:
        """Give the held-out score the last word in the ledger, when there is one.

        Graduation already writes the score it passed, so this only speaks for a
        walk the gate turned away: its fork stays ``maturing``, the teacher stays
        on the card, and the number the next chapter has to quote is the one
        measured on scenes the solve was never shown.  A state with nothing to
        say -- no closed form, no cached ``""``, or a walk that never reached the
        gate -- leaves the ledger exactly where the walk left it.
        """
        report = dict(self._generalisation_report or {})
        if report.get("delta_cos_cond") is None:
            return
        record = self.pool.get(str(self.fork_id)) if self.fork_id else None
        if record is not None and str(record.state) == STATE_GATED_ACTIVE:
            # a graduation already wrote this number, from this measurement
            return
        self._remember_delta(report)

    def _persist_delta_ledger(self) -> None:
        """Write the newest difference the learners measured, once per need.

        ``record_quality`` and graduation already write this file, so the flag
        only exists for the walk between those two points: a background chunk
        that taught the bridge without graduating it still taught the next
        chapter something, and a ledger left on disk at the number from before
        that walk refuses a graduation already earned.
        """
        if not self._delta_ledger_dirty:
            return
        if self.replay_path is None or not self.config.persist:
            return
        try:
            self.replay.save(self.replay_path)
            self._delta_ledger_dirty = False
        except (ColdCloneError, OSError, RuntimeError, JitReplayError) as exc:
            self._note(f"the delta ledger could not be written: {exc}")

    def _persist_background(self, chunk_steps: int) -> None:
        """Push the newest weights into both the bank file and the fork slot."""
        if self.bank_path is None or not self.config.persist:
            return
        if not self._may_write_the_bank_file():
            # A walk that never taught anything must not become the file the next
            # chapter trains from; the delta it measured still belongs in the
            # ledger, because a measurement is not a weight.
            self._note(
                "background save of the RW bank skipped: this turn draws CLIP-free "
                "from a bank it never trained"
            )
            self._persist_delta_ledger()
            return
        try:
            self.bank.save(self.bank_path)
        except (ColdCloneError, OSError) as exc:
            self._note(f"background save of the RW bank failed: {exc}")
            return
        self._persist_delta_ledger()
        if self.pool.get(self.fork_id) is None:
            return
        try:
            self.pool.put_weights(self.fork_id, self.bank.tensor_payload())
            self.pool.touch(self.fork_id, steps=int(chunk_steps))
            self.pool.save()
        except (L2ForkPoolError, ColdCloneError, OSError) as exc:
            self._note(f"background save of fork {self.fork_id} failed: {exc}")

    def _host_weights(self) -> "dict[str, torch.Tensor]":
        """Copy the live bridge weights onto the host, so a cutoff can ship them.

        The snapshot lives on the host on purpose: an ``anytime`` cutoff fires
        after the card has been handed back -- or, on the real box, after an
        out-of-memory walked the learner off the GPU -- and a best kept in card
        memory is simply gone by then.  What is copied is one small bridge per
        chunk boundary, not the vessel.
        """
        try:
            payload = self.bank.tensor_payload()
        except (ColdCloneError, RuntimeError) as exc:  # pragma: no cover
            self._note(
                f"host weight snapshot unavailable: {type(exc).__name__}: {exc}"
            )
            return {}
        try:
            return {
                str(name): value.detach().to("cpu").clone()
                for name, value in payload.items()
            }
        except (RuntimeError, TypeError) as exc:  # pragma: no cover
            self._note(f"host weight snapshot failed: {type(exc).__name__}: {exc}")
            return {}

    def _bg_banks_active(self) -> "int | None":
        """How many L2 banks the engine still holds while this pass runs."""
        card = self._bg_card or {}
        active = card.get("banks_active")
        if active is None:
            return None
        try:
            return max(0, int(active) - int(card.get("banks_demoted") or 0))
        except (TypeError, ValueError):  # pragma: no cover - a plan said nothing
            return None

    def _bg_note_best(self, probe: "Mapping[str, Any]", *, steps: int) -> None:
        """Bank the best weights this walk has ever measured, host-side.

        A chunk edge is the only place a snapshot is both cheap and safe: the
        guard has let the step land, the ledger has been written, and no half
        applied optimiser state is in the way.  Equal scores keep the older
        snapshot, so a walk that plateaus ships the weights it reached first --
        unless the empty-condition difference says the newer chunk knows what a
        prompt adds and the banked one does not.  The raw cosine is the floor a
        step may never fall through, but it is also the one measure a constant
        every prompt shares can pay for, and it is the number that dips on the
        way up: a walk on the real box kept banking a snapshot four chunks
        behind its own learner because the newest chunk scored a hair under the
        held ``cos_cond`` while its ``delta_cos_cond`` ran up behind it.
        """
        banked = self._bg_best.get("probe") or {}
        if banked and not probe_supersedes(probe, banked):
            return
        weights = self._host_weights()
        if not weights:
            return
        self._bg_best = {
            "weights": weights,
            "probe": dict(probe),
            "steps": int(steps),
        }

    def _bg_ship_best(self, *, reason: str) -> "dict[str, Any]":
        """Put the banked best back on the bridge and graduate the fork on it.

        Returns what it did rather than raising: a cutoff that cannot ship is a
        cutoff that draws with the teacher again, which has to be reported and
        never has to be an exception on a turn that is already ending.
        """
        row: "dict[str, Any]" = {
            "shipped": False,
            "gated": False,
            "reason": "",
            "steps": 0,
        }
        best = self._bg_best or {}
        probe = dict(best.get("probe") or {})
        weights = dict(best.get("weights") or {})
        row["steps"] = int(best.get("steps") or 0)
        if not weights or probe.get("quality") is None:
            row["reason"] = "no scored weights were banked"
            return row
        try:
            with self._lock:
                self.bank.apply_tensor_payload(weights)
                gated = self._graduate_fork(probe, steps=int(row["steps"]))
        except (ColdCloneError, RuntimeError) as exc:
            self._note(
                "cutoff could not ship the best weights: "
                f"{type(exc).__name__}: {exc}"
            )
            row["reason"] = type(exc).__name__
            return row
        row["shipped"] = True
        row["gated"] = bool(gated)
        row["reason"] = f"shipped the best walk it scored ({reason})"
        # The bridge just changed under the identification numbers: a row frozen
        # before this moment describes an expert that emitted exact zeros, and the
        # whole point of ``top1_retrieval_acc`` is the expert after the walk.
        self._eval_row = None
        return row

    def _bg_rollback_to_best(self, *, reason: str) -> "dict[str, Any]":
        """Put a retreating walk back on the best weights it ever banked.

        :meth:`_bg_ship_best` is the same move at the end of a walk, and it
        graduates on the way: this one is the mid-walk version, which must not
        promote anything, because a walk that has just been shown going
        backwards has earned its snapshot back and nothing else.  The SSD copy is
        rewritten from the restored weights too -- a chunk edge is exactly where
        the file gets written, so without this the degraded walk would sit there
        and be the weights the next chapter trains from.

        Like the cutoff, it reports what it managed instead of raising: a walk
        that cannot be rolled back carries on, and the turn still has to render.
        """
        outcome: "dict[str, Any]" = {
            "rolled_back": False,
            "reason": "",
            "steps": 0,
            "probe": {},
        }
        best = self._bg_best or {}
        probe = dict(best.get("probe") or {})
        weights = dict(best.get("weights") or {})
        outcome["steps"] = int(best.get("steps") or 0)
        if not weights or probe.get("quality") is None:
            outcome["reason"] = "no scored weights were banked"
            return outcome
        try:
            with self._lock:
                self.bank.apply_tensor_payload(weights)
        except (ColdCloneError, RuntimeError) as exc:
            self._note(
                "the regression guard could not restore the best weights: "
                f"{type(exc).__name__}: {exc}"
            )
            outcome["reason"] = type(exc).__name__
            return outcome
        # The bridge moved back under the identification numbers, and the walk is
        # standing where it scored best again: the score it just measured on the
        # worse weights is not the number the next chapter may be told.
        self._eval_row = None
        measured = self._bg_probe()
        row = self._bg_row
        row["eval_cos"] = measured.get("cos_cond")
        row["eval_cos_pooled"] = measured.get("cos_pooled")
        self._remember_delta(measured)
        self._persist_background(0)
        outcome["rolled_back"] = True
        outcome["reason"] = str(reason)
        outcome["probe"] = measured
        return outcome

    def _bg_anytime_cutoff(self, row: "dict[str, Any]", *, taught_for: float) -> None:
        """Say how this walk ended -- and, under ``anytime``, ship its best.

        ``threshold`` graduation is the historic behaviour: the gate opens only
        when both cosines clear it, so a walk that ran out of clock at 0.84 drew
        with the default encoder all over again.  ``anytime`` makes the deadline
        itself the decision -- the best snapshot banked at any chunk edge is put
        back on the bridge, forked, and reported with ``cutoff_reason`` so a
        reader can tell a graduation from a cutoff.  The inverted
        ``use_default_encoder`` flag turns the substitution off entirely, which
        is exactly the A/B half of the same-seed comparison.
        """
        cfg = self.config
        state = str(row.get("state") or "")
        reason = CUTOFF_BY_STATE.get(state, CUTOFF_IDLE)
        try:
            mode = str(cfg.graduation_mode_choice())
            forced = bool(cfg.use_default_encoder_choice())
        except Exception as exc:  # pragma: no cover - a bad knob must not bite
            self._note(f"graduation settings unreadable: {type(exc).__name__}: {exc}")
            mode = GRADUATION_MODE_THRESHOLD
            forced = True
        best = self._bg_best or {}
        probe = dict(best.get("probe") or {})
        row["graduation_mode"] = mode
        row["train_elapsed_s"] = round(float(taught_for), 6)
        row["applied_from_first"] = bool(self._apply_row.get("applied"))
        row["cutoff_reason"] = str(reason)
        row["encoder_skipped"] = bool(self.clip_skipped)
        if probe:
            row["best_cos_at_cutoff"] = probe.get("cos_cond")
            row["best_pooled_at_cutoff"] = probe.get("cos_pooled")
        shipped = False
        quality = probe.get("quality")
        if (
            state != "gated"
            and mode == GRADUATION_MODE_ANYTIME
            and not forced
            and quality is not None
            and float(quality) >= float(cfg.blend_low)
        ):
            outcome = self._bg_ship_best(reason=str(reason))
            if outcome["shipped"]:
                shipped = True
                row["gated_anytime"] = True
                row["gated"] = bool(outcome["gated"])
                row["eval_cos"] = probe.get("cos_cond")
                row["eval_cos_pooled"] = probe.get("cos_pooled")
                row["encoder_skipped"] = True
                row["reason"] = str(outcome.get("reason") or "")
                if self.stage != STAGE_RENDERED:
                    self.teacher_blend = 0.0
                self._note(
                    "anytime graduation shipped the best walk it scored: "
                    f"cos_cond={float(probe.get('cos_cond') or 0.0):.4f} "
                    f"cos_pooled={float(probe.get('cos_pooled') or 0.0):.4f} "
                    f"at step {int(best.get('steps') or 0)} ({reason})"
                )
        elif (
            mode == GRADUATION_MODE_ANYTIME
            and state != "gated"
            and quality is not None
            and float(quality) < float(cfg.blend_low)
        ):
            row["reason"] = (
                f"{reason}; the best walk it scored "
                f"({float(quality):.4f}) was under the blend floor "
                f"({float(cfg.blend_low):.4f}), so the teacher drew"
            )
        self._progress(
            "bg_evolve",
            "cutoff",
            fields={
                "state": state,
                "cutoff_reason": reason,
                "graduation_mode": mode,
                "step": int(row.get("steps") or 0),
                "best_cos_at_cutoff": row.get("best_cos_at_cutoff"),
                "best_pooled_at_cutoff": row.get("best_pooled_at_cutoff"),
                "shipped": bool(shipped),
                "encoder_skipped": bool(row.get("encoder_skipped")),
                "train_elapsed_s": row.get("train_elapsed_s"),
                "device": str(self._bg_card.get("device") or ""),
                "l2_banks_active": self._bg_banks_active(),
            },
        )

    def _probe_from_pairs(self, pairs: Sequence[ScenePair]) -> dict[str, Any]:
        """Read the live bridge on one scene, teacher-free, and touch nothing else.

        The background walk and stage A-1 need the identical teacher-free reading
        of the same weights; only the walk may move ``eval_cos`` under it.  Stage
        A-1 runs on its own thread while the answer is still being written, and a
        probe there that rewrote the turn's ledger would race the finish step.
        """
        empty = {
            "loss": None,
            "cos_cond": None,
            "cos_pooled": None,
            "delta_cos_cond": None,
            "delta_cos_pooled": None,
            "delta_rel_mse_cond": None,
            "quality": None,
        }
        if not pairs:
            return empty
        pair = pairs[0]
        try:
            with torch.no_grad():
                out = self.bank.condition(self.primary, pair.tap)
                remembered = self._empty_baseline_pair()
                measured = clip_distill_loss(
                    out["prompt_embeds"],
                    pair.cond,
                    out["pooled"],
                    pair.pooled,
                    baseline_cond=None if remembered is None else remembered[0],
                    baseline_pooled=None if remembered is None else remembered[1],
                    balance_weight=self.config.distill_balance_weight_choice(),
                )
        except (ColdCloneError, RuntimeError) as exc:
            self._note(
                f"background probe unavailable: {type(exc).__name__}: {exc}"
            )
            return empty
        cos_cond = _finite_or_none(measured["cos_cond"])
        cos_pooled = _finite_or_none(measured["cos_pooled"])
        quality = None
        if cos_cond is not None and cos_pooled is not None:
            quality = min(float(cos_cond), float(cos_pooled))
        return {
            "loss": _finite_or_none(measured["loss"].detach().item()),
            "cos_cond": cos_cond,
            "cos_pooled": cos_pooled,
            "delta_cos_cond": _finite_or_none(measured.get("delta_cos_cond")),
            "delta_cos_pooled": _finite_or_none(measured.get("delta_cos_pooled")),
            "delta_rel_mse_cond": _finite_or_none(measured.get("delta_rel_mse_cond")),
            "quality": quality,
        }

    def _bg_probe(self) -> dict[str, Any]:
        """Score what the grown clone would draw with, and ledger what it found.

        :meth:`_probe_from_pairs` is the reading; this is the reading plus the
        ``eval_cos`` / ``eval_cos_pooled`` bookkeeping the walk has always done.
        """
        measured = self._probe_from_pairs(self._bg_pairs)
        cos_cond = measured.get("cos_cond")
        cos_pooled = measured.get("cos_pooled")
        if cos_cond is not None:
            self.eval_cos = cos_cond
        if cos_pooled is not None:
            self.eval_cos_pooled = cos_pooled
        return measured

    def _generalisation_rows(self, ceiling: int) -> list[ScenePair]:
        """The distinct scenes a solve may be scored on, this turn's lessons first.

        Twelve draws of one chapter summary are one lesson, so holding one of them
        out proves nothing about a stranger: rows are keyed by the sentence the
        teacher was actually asked, and what is held out is therefore a *scene*.
        The pairs this turn walked on come first because those are the rows a solve
        was really fitted on; the ledger fills in whatever the turn has since let
        go, and the ceiling is the bridge's own row count because that is how many
        rows a solve can use at all.
        """
        limit = max(3, int(ceiling))
        rows: list[ScenePair] = []
        seen: set[str] = set()

        def offer(pair: Any) -> None:
            if len(rows) >= limit:
                return
            tap = getattr(pair, "tap", None)
            cond = getattr(pair, "cond", None)
            pooled = getattr(pair, "pooled", None)
            if not isinstance(tap, torch.Tensor) or not isinstance(cond, torch.Tensor):
                return
            if not isinstance(pooled, torch.Tensor):
                return
            marker = " ".join(str(getattr(pair, "prompt", "") or "").split()).lower()
            if not marker or marker in seen:
                return
            seen.add(marker)
            rows.append(pair)

        for source in (self._bg_pairs, self._pre_pairs):
            for pair in source:
                offer(pair)
        for item in self.replay.all():
            if len(rows) >= limit:
                break
            offer(
                ScenePair(
                    tap=item.hidden_pre,
                    cond=item.target_prompt_embeds,
                    pooled=item.target_pooled,
                    prompt=str(getattr(item, "prompt", "") or ""),
                )
            )
        return rows

    def _live_bridge_rows(
        self,
        clone: int,
        pairs: Sequence[ScenePair],
        baseline: "tuple[Any, Any]",
    ) -> "Callable[[Sequence[int]], torch.Tensor]":
        """A caller that answers held scenes with the weights about to be saved.

        ``closed_form_generalisation`` refits the ridge without some scenes, which
        is the right question for a solve -- but a chapter does not draw with a
        refit.  It draws with the bridge that is standing in the fork, residual
        included, and the 07:20 box proved the two disagree by an order of
        magnitude: a refit scored ``delta_cos_cond`` 0.79707 while the shipped
        weights scored 0.085305 against a real teacher.  This is that other half,
        scored row by row through the same ``condition`` path a draw uses, with
        the same subtraction of the remembered ``""`` the teacher rows carry.

        Row layout is ``_cond_bridge_rows``' own -- the conditional half first, the
        pooled half after -- because the cosine is cut in half by ``cond_width``
        downstream.
        """
        device = self.bank.anchor_rw[int(clone)].down.weight.device

        def answer(indices: Sequence[int]) -> torch.Tensor:
            rows: list[torch.Tensor] = []
            with torch.no_grad():
                for index in indices:
                    pair = pairs[int(index)]
                    out = self.bank.condition(int(clone), pair.tap)
                    head = out["prompt_embeds"].detach().to(
                        device=device, dtype=torch.float32
                    ).reshape(-1)
                    tail = out["pooled"].detach().to(
                        device=device, dtype=torch.float32
                    ).reshape(-1)
                    base_head = baseline[0].detach().to(
                        device=device, dtype=torch.float32
                    ).reshape(-1)
                    base_tail = baseline[1].detach().to(
                        device=device, dtype=torch.float32
                    ).reshape(-1)
                    if int(head.numel()) != int(base_head.numel()):
                        raise RuntimeError(
                            f"live conditional width {int(head.numel())} is not "
                            f"{int(base_head.numel())}"
                        )
                    if int(tail.numel()) != int(base_tail.numel()):
                        raise RuntimeError(
                            f"live pooled width {int(tail.numel())} is not "
                            f"{int(base_tail.numel())}"
                        )
                    rows.append(
                        torch.cat(
                            (head - base_head, tail - base_tail), dim=0
                        )
                    )
            if not rows:
                raise RuntimeError("no held scenes to ask the live bridge")
            return torch.stack(rows, dim=0)

        return answer

    def _generalisation_probe(self) -> dict[str, Any] | None:
        """Refit the closed form without some scenes, then ask it about those scenes.

        Only the closed form is asked.  Its residual starts at zero and is grown by
        the walk, so a held-out score that mixed the two would credit the walk with
        what the solve memorised and blame it the other way round; the walk keeps
        its own per-chunk number, and this is the half that says whether any of it
        travels.  A Perceiver bridge has no closed form to refit and a state with no
        cached ``""`` has no difference to score, so both answer ``None`` and the
        graduation keeps the bar it has always stood on.
        """
        try:
            bridge = self._fork_bridge(int(self.primary))
            if bridge is None:
                return None
            baseline = self._empty_baseline_pair()
            if baseline is None:
                return None
            rows = self._generalisation_rows(int(bridge.ridge_rows))
            if len(rows) < 3:
                return None
            features, answers = self._cond_bridge_rows(
                int(self.primary), rows, bridge, baseline
            )
            if len(features) < 3 or len(features) != len(answers):
                return None
            #: The live bridge answers the same scenes, in the same row order, so
            #  the gate can compare a refit solve with the weights about to ship.
            #  ``_cond_bridge_rows`` drops a row whose teacher does not already
            #  carry this bridge's widths, so the held-out caller is handed only
            #  the scenes that survived that filter; if the two counts ever
            #  disagree the model scores are simply not measured.
            usable = [
                pair
                for pair in rows
                if isinstance(getattr(pair, "cond", None), torch.Tensor)
                and isinstance(getattr(pair, "pooled", None), torch.Tensor)
                and int(pair.cond.numel()) == int(bridge.cond_width)
                and int(pair.pooled.numel()) == int(bridge.pooled_dim)
            ]
            predict_held = None
            if len(usable) == len(features):
                predict_held = self._live_bridge_rows(
                    int(self.primary), usable, baseline
                )
            report = closed_form_generalisation(
                torch.stack(features, dim=0),
                torch.stack(answers, dim=0),
                cond_width=int(bridge.cond_width),
                output_rank=int(bridge.output_rank),
                predict_held=predict_held,
            )
        except (ColdCloneError, RuntimeError, TypeError, ValueError) as exc:
            self._note(
                f"held-out scoring unavailable: {type(exc).__name__}: {exc}"
            )
            return None
        self._generalisation_report = dict(report)
        return self._generalisation_report

    def _graduate_fork(self, probe: Mapping[str, Any], *, steps: int) -> bool:
        """Open the gate: this fork has proven it can draw without CLIP.

        Weights land on SSD before the ledger says "gated", never the other way
        round -- a manifest claiming a graduation whose weights were never written
        would hand the next turn an untrained clone and call it CLIP-free.
        """
        quality = probe.get("quality")
        if quality is None:
            return False
        # A walk that blew up does not graduate on the cosine it left behind.  The
        # 07:20 lesson ran 0.797917 -> 48.195941 in eight steps, its own referee
        # wrote {"status": "diverged", "action": "rollback", "reason": "loss
        # rising"}, the walk accepted all eight steps, and the gate promoted it on
        # the in-sample 0.999357 -- three chapters of fog followed.  The weights
        # were already put back on the best checkpoint by the divergence path; the
        # verdict here is that a blown walk proved nothing, so the fork keeps
        # maturing under whatever loss takes over the rest of the budget.
        if self._bg_diverged:
            self._note(
                f"fork {self.fork_id} stays maturing: this background walk "
                "diverged, so nothing it measured can open the gate"
            )
            return False
        # Both cosines cleared, which is the historic bar -- and on a real text
        # tower it is not enough.  A fork that matched only the constant every
        # prompt shares marks itself gated, the next turn reads that word and
        # skips CLIP, and every chapter after it draws the same fixed line art.
        # So graduation is refused while the empty-condition difference says the
        # scene was never actually learned, which keeps the fork maturing and the
        # teacher on the card instead.
        # Even that difference is not enough on its own when the gate is a closed
        # form: a ridge fitted on a dozen scenes answers those dozen scenes at
        # 0.999977 whatever it says about the thirteenth, which is the number the
        # 07:52 box graduated on and the 0.437 it drew next.  So the number this
        # gate reads is the one measured on the scenes the solve was *not* fitted
        # on, whenever they can be measured at all; the fitted number stays in the
        # progress row, where it was always the honest thing to watch.
        scored: Mapping[str, Any] = probe
        generalisation = (
            self._generalisation_probe()
            if self.config.generalisation_gate_choice()
            else None
        )
        if generalisation is not None and generalisation.get("delta_cos_cond") is not None:
            scored = generalisation
        gate = delta_gate_verdict(
            scored.get("delta_cos_cond"),
            (
                self._distinct_teacher_prompts()
                if scored.get("delta_cos_cond") is not None
                else None
            ),
            delta_gate_cos=self.config.delta_gate_cos_choice(),
            teacher_sample_min=self.config.teacher_sample_min_choice(),
        )
        if not bool(gate["passed"]):
            # A refusal has to be quoted back, too.  Every chunk wrote the number
            # it walked on into the ledger, so a fork the gate turned away still
            # left the next chapter reading 0.999977 -- the same memorised figure
            # that opened this gate a chapter too early -- and it dropped CLIP on
            # the strength of a solve answering its own rows.  The held-out score
            # is the newest honest word this state has, so it is the word written.
            self._remember_delta(generalisation)
            self._note(
                f"fork {self.fork_id} stays maturing: "
                f"{str(gate['reason'] or 'delta gate failed')}"
                + (
                    ""
                    if generalisation is None
                    else " -- answering %d scene(s) it was fitted on: %s, and %d it "
                    "was never shown: %s"
                    % (
                        int(generalisation.get("fitted_rows") or 0),
                        _shown(probe.get("delta_cos_cond")),
                        int(generalisation.get("held_rows") or 0),
                        _shown(generalisation.get("delta_cos_cond")),
                    )
                )
            )
            return False
        # One cosine is not a graduation.  The row that opened this gate at 07:20
        # read delta_cos_cond 0.79707 -- a pass by every reading of the gate above
        # -- while the pooled half, the relative error, the leave-one-out ratio and
        # the score of the weights that actually shipped were all never asked; a
        # real teacher later measured that same fork at 0.085305.  So every number
        # this state measured is asked now, and where a quantity has two readings
        # (the refit solve and the live bridge) the stricter one stands.
        quality_verdict = graduation_quality_verdict(
            generalisation,
            cond_gate=self.config.delta_gate_cos_choice(),
            pooled_gate=self.config.graduation_pooled_gate_choice(),
            rel_mse_gate=self.config.graduation_rel_mse_gate_choice(),
            loo_gate=self.config.closed_form_loo_ceiling_choice(),
        )
        if not bool(quality_verdict["passed"]):
            self._remember_delta(generalisation)
            self._progress(
                "bg_evolve",
                "quality_gate",
                fields={
                    "steps": int(steps),
                    "fork_id": self.fork_id,
                    "passed": False,
                    "checks": [dict(row) for row in quality_verdict["checks"]],
                },
            )
            self._note(
                f"fork {self.fork_id} stays maturing: "
                + str(quality_verdict["reason"] or "graduation quality gate failed")
            )
            return False
        cos_cond = probe.get("cos_cond")
        cos_pooled = probe.get("cos_pooled")
        # the graduation gate is a delta verdict, so the delta it passed is part of
        # the graduation: the ledger is written a few lines below and the next
        # chapter reads that, not a number from before this walk.  ``scored`` and
        # not ``probe``: the ledger is quoted by a chapter the walk has never been
        # shown, so the number written into it is the one measured on unseen scenes
        # when such a measurement exists.
        measured = self._remember_delta(scored)
        self.bank.bump_version()
        if self.bank_path is not None:
            try:
                self.bank.save(self.bank_path)
            except (ColdCloneError, OSError) as exc:
                self._note(f"graduation could not save the RW bank: {exc}")
                return False
        if self.replay_path is not None:
            try:
                self.replay.record_quality(float(quality))
                self.replay.save(self.replay_path)
                self._delta_ledger_dirty = False
            except (ColdCloneError, OSError, RuntimeError) as exc:
                self._note(f"graduation could not update the replay ledger: {exc}")
        record = self.pool.get(self.fork_id)
        if record is None:
            return False
        if record.state == STATE_GATED_ACTIVE:
            return True
        try:
            self.pool.put_weights(self.fork_id, self.bank.tensor_payload())
            self.pool.mark(
                self.fork_id,
                STATE_GATED_ACTIVE,
                score=cos_cond,
                score_pooled=cos_pooled,
                steps=int(steps),
                note=(
                    "background learner cleared cos_cond="
                    f"{float(cos_cond or 0.0):.4f} cos_pooled={float(cos_pooled or 0.0):.4f}"
                ),
            )
            fresh = self.pool.get(self.fork_id)
            if fresh is not None and isinstance(fresh.meta, dict):
                # a re-adopted fork carries the difference it graduated on, so the
                # gate a later turn runs sees this graduation and not the one the
                # fork was born with
                fresh.meta.update(
                    {
                        "delta_cos_cond": measured["delta_cos_cond"],
                        "delta_cos_pooled": measured["delta_cos_pooled"],
                        "delta_rel_mse_cond": measured["delta_rel_mse_cond"],
                        # ... and the routing that graduation was measured through.
                        #  A clone's rows are addressed by slot, so a fork is only
                        #  evidence about the experts it was taught on; the 11:41 box
                        #  retargeted eight slots, wrote the retargeted bank over the
                        #  learned file, and the chapter behind it read matching slot
                        #  names and skipped the teacher.
                        "trained_slot_keys": sorted(
                            str(key) for key in (self.train_keys or [])
                        ),
                        # ... and the whole quality verdict behind this graduation,
                        # so a turn that re-adopts this fork can see whether the
                        # bars it passed were the held-out ones
                        "graduation_quality": dict(quality_verdict),
                    }
                )
            self.pool.save()
        except (L2ForkPoolError, ColdCloneError, OSError) as exc:
            self._note(f"fork {self.fork_id} could not graduate: {exc}")
            return False
        self._note(
            f"fork {self.fork_id} graduated to gated_active: CLIP is now optional for it"
        )
        # The turn that graduates is one of the last turns this state may still
        # have had a teacher for; the answer it holds for ``""`` is worth more to
        # the next draw than to this one.
        self._write_empty_baseline()
        return True

    def yield_background(self, *, timeout: float = JOIN_TIMEOUT_S) -> dict[str, Any]:
        """Pause the learner so an arriving request can take the weights safely.

        The join deliberately happens *outside* ``self._lock``: the learner holds
        that lock for a whole chunk, and taking it here would make an arriving
        request wait out the very chunk it is trying to cut short.
        """
        thread = self._bg_thread
        if thread is None or not thread.is_alive():
            self._bg_thread = None
            return self.bg_evolve_status()
        self._bg_yield.set()
        thread.join(timeout=float(timeout))
        if thread.is_alive():
            self._note(
                "background learner outlived the yield timeout; its last saved chunk stands"
            )
        else:
            self._bg_thread = None
            self._bg_yield.clear()
        return self.bg_evolve_status()

    def _persist_seed_pairs(self) -> None:
        """Hand the seeds of the one teacher window to the replay ledger.

        The bootstrap window asks a dozen questions because one sentence is not a
        lesson, and the walk trains on every one of them.  Until now only the row
        this turn *drew* was written out, so chapter two opened a fresh ledger
        holding two prompts and every later chapter failed the sample gate for the
        rest of the book.  The seed rows go in as ordinary memories -- host-side,
        keyed by their own sentence, scored with what this turn measured -- so the
        next chapter can both train on them and count them.

        Only rows the bootstrap invented are parked here.  The sentence this turn
        drew is added by :meth:`_persist` itself, and a sentence the ledger already
        holds is not a new lesson, so repeating a turn never grows the file.
        """
        source = list(self._bg_pairs) or list(self._pre_pairs)
        if not source:
            return
        seen = {
            " ".join(str(getattr(item, "prompt", "") or "").split()).lower()
            for item in self.replay.all()
        }
        seen.add(" ".join(str(self.prompt or "").split()).lower())
        rows: list[JitExperience] = []
        for pair in source:
            if str(getattr(pair, "source", "") or "") != "bootstrap":
                continue
            sentence = str(getattr(pair, "prompt", "") or "").strip()
            marker = " ".join(sentence.split()).lower()
            if not marker or marker in seen:
                continue
            seen.add(marker)
            rows.append(
                JitExperience(
                    hidden_pre=self._host(pair.tap),
                    target_prompt_embeds=self._host(pair.cond),
                    target_pooled=self._host(pair.pooled),
                    prompt=sentence,
                    meta={
                        "mode": self.mode,
                        # whose lesson this row is: a remembered scene the teacher
                        # was asked about directly, not one the caller drew with
                        "seed": "bootstrap",
                        "eval_cos": self.eval_cos,
                        "eval_delta_cos": self.eval_delta_cos,
                        "prompt_hash": prompt_hash(sentence),
                    },
                )
            )
        if not rows:
            return
        try:
            self.replay.add(rows)
        except JitReplayError as exc:
            self._note(f"bootstrap seeds could not join the replay ledger: {exc}")

    def _persist(self) -> dict[str, Any]:
        """Save RW bank + replay buffer atomically; never a partial file."""
        cfg = self.config
        if not cfg.persist:
            return {"written": False, "reason": "persist is off"}
        if self.state_dir is None:
            return {"written": False, "reason": f"no {STATE_DIR_ENV} or rw_state_dir given"}
        assert self.h_pre is not None
        self.bank.bump_version()
        demoted: dict[str, Any] = {"demoted": [], "reason": ""}
        if self.eval_cos is not None:
            # Only a turn that actually distilled against CLIP may move the
            # quality ledger.  A ``direct_clip_free`` draw has no cosine to
            # report, and clearing the streak there would push the pipeline back
            # to square one and break the sixth-turn independence for good.
            self.replay.record_quality(self.eval_cos)
            # ... and the same turn is the one entitled to take a graduation away.
            demoted = self._demote_broken_graduations()
        target_cond, target_pooled = (
            self.teacher_target if self.teacher_target is not None else (None, None)
        )
        remembered_pre = self._host(self.h_pre)
        self.replay.add(
            JitExperience(
                hidden_pre=remembered_pre,
                target_prompt_embeds=self._host(target_cond),
                target_pooled=self._host(target_pooled),
                hidden_post=self._host(self.h_post),
                prompt=self.prompt,
                cold_ids=list(self.train_keys),
                meta={
                    "mode": self.mode,
                    "eval_cos": self.eval_cos,
                    # the same score with the encoder's own ``""`` taken out, so
                    # a later turn that never opens CLIP still knows what the
                    # last teacher-backed walk really learned -- the raw cosine
                    # alone is what let a shared constant buy a CLIP-free draw
                    "eval_delta_cos": self.eval_delta_cos,
                    "rw_version": int(self.bank.rw_version),
                    "prompt_hash": prompt_hash(self.prompt),
                },
            )
        )
        # the questions this turn asked but never drew with are lessons too, and
        # the file written a few lines below is the only place they can survive
        self._persist_seed_pairs()
        self.turn_index = int(self.replay.bump_turn())
        # The learned file is only ever replaced by a bank that is learned.  A
        # CLIP-free turn that came in blank -- refused or not, it still persists
        # its experience row -- used to write its blanks straight over the rows a
        # whole chapter had cost seconds to grow.
        bank_file = (
            self.bank.save(self.bank_path) if self._may_write_the_bank_file() else None
        )
        if bank_file is None:
            self._note(
                "cold_clone write skipped: this turn drew CLIP-free from a bank it "
                "never trained, so the learned rows on disk stay as they are"
            )
        replay_file = self.replay.save(self.replay_path)
        # The bank and the replay are the files a turn is allowed to leave behind;
        # the encoder's answer for nothing belongs with them, and only here and at
        # graduation -- an aborted turn writes nothing at all.
        self._write_empty_baseline()
        pin: dict[str, Any] = {}
        if self.progressive:
            # One turn writes the two things that must never move again: the fork the
            # walk belongs to, and the cold slot set every chapter has to re-use.  The
            # id is bound here rather than at booking time so a turn that adopted a
            # fork, refused it and grew another pins the one it actually keeps.
            if not self._progressive_fork_id and self.fork_id:
                self._progressive_fork_id = str(self.fork_id)
            pin = self._write_progressive_pin()
        return {
            "written": True,
            "rw_version": int(self.bank.rw_version),
            "completed_turns": int(self.replay.turns),
            "forks_demoted": list(demoted.get("demoted") or []),
            "bank_bytes": (
                0 if bank_file is None else int(Path(bank_file).stat().st_size)
            ),
            "replay_bytes": int(Path(replay_file).stat().st_size),
            "bank": (
                bank_file.name
                if bank_file is not None
                else str(Path(self.bank_path).name)
            ),
            "bank_save_skipped": bool(bank_file is None),
            "replay": replay_file.name,
            "progressive_pin": pin,
        }

    # ---------------------------------------------------------------- abort
    def abort(self, *, reason: str = "") -> dict[str, Any]:
        """Drop everything the draw will not need; nothing is written back."""
        if self.stage in (STAGE_RENDERED, STAGE_FINISHED):
            raise JitSynthesisError(
                f"the turn already reached {self.stage!r}, there is nothing to abort"
            )
        self._cancel.set()
        if self._thread is not None:
            self._thread.join(timeout=JOIN_TIMEOUT_S)
        # A learner left running after an abort would keep writing weights for a
        # turn the caller just threw away.  Stopping it here, after the stage
        # guard, is what keeps "abort after a render" legal while still reaping a
        # learner that outlived the picture.
        self._bg_stop.set()
        if self._bg_thread is not None and self._bg_thread.is_alive():
            self._bg_thread.join(timeout=JOIN_TIMEOUT_S)
        self._bg_thread = None
        # a draft paid for a turn that is being thrown away: let it close, so no
        # thread is left writing lesson rows after the abort has reported
        pre = self._recipe_pre
        self._recipe_pre = None
        if isinstance(pre, Mapping):
            pre_thread = pre.get("thread")
            if isinstance(pre_thread, threading.Thread) and pre_thread.is_alive():
                pre_thread.join(timeout=JOIN_TIMEOUT_S)
        self._release_teacher()
        if reason:
            self._note(f"aborted: {reason}")
        else:
            self._note("aborted by the caller")
        self.stage = STAGE_ABORTED
        return self.report()

    # ------------------------------------------------------- stage B (the draw)
    @staticmethod
    def _factor_from_config(config: Any) -> int:
        blocks = config.get("block_out_channels") if isinstance(config, Mapping) else None
        if blocks:
            return 2 ** (len(blocks) - 1)
        return 8

    def _vae_down_factor(self, vae: Any) -> int:
        return self._factor_from_config(getattr(vae, "config", None) or {})

    def _planned_vae_down_factor(self, checkpoint: str) -> int:
        """The stride the VAE *will* decode at, read from the header alone.

        The latent grid has to exist before the sampler runs, but the whole
        point of the two-model handover is that the VAE stays off the card
        until the UNet is gone.  ``derive_vae_config`` answers from tensor
        shapes -- zero payload bytes -- so planning costs one header read
        instead of 160 MiB of weights, and it agrees with what
        ``load_sdxl_vae_only`` will report because that loader derives its own
        config the same way.
        """
        try:
            derived = R.derive_vae_config(R.open_header(str(checkpoint)))
        except Exception as exc:  # pragma: no cover - a VAE-less file is a note
            self._note(f"the header holds no VAE geometry, planning an 8x latent: {exc}")
            return 8
        return self._factor_from_config(derived)

    def _fit_like(self, tensor: Any, like: torch.Tensor) -> torch.Tensor | None:
        """Line a remembered teacher tensor up with the RW conditioning shape.

        A real SDXL text encoder answers ``[1, 77, 2048]``, but a bridge trained
        on a short tap can emit fewer tokens, and a mini test checkpoint can emit
        a narrower width.  The norm-preserving blend needs both operands to line
        up exactly, so resample the token axis rather than give up on the blend.
        """
        if tensor is None:
            return None
        source = torch.as_tensor(tensor).to(device=like.device, dtype=like.dtype)
        if tuple(source.shape) == tuple(like.shape):
            return source
        if int(source.numel()) == int(like.numel()):
            return source.reshape(like.shape)
        if (
            source.dim() == 3
            and like.dim() == 3
            and int(source.shape[0]) == int(like.shape[0])
            and int(source.shape[2]) == int(like.shape[2])
        ):
            try:
                return F.interpolate(
                    source,
                    size=int(like.shape[1]),
                    mode="linear",
                    align_corners=False,
                )
            except Exception as exc:  # pragma: no cover - a real resample hiccup
                self._note(
                    f"teacher conditioning could not be resampled to "
                    f"{int(like.shape[1])} tokens: {type(exc).__name__}: {exc}"
                )
                return None
        self._note(
            f"teacher conditioning shape {tuple(source.shape)} cannot describe "
            f"{tuple(like.shape)}; drawing on the RW conditioning alone"
        )
        return None

    def resolve_adapter(self) -> adapter_synth.AdapterHandle | None:
        """Solve -- or reuse -- the per-checkpoint adapter this turn draws with.

        The whole closed loop (header read, LLM call, AST gate, isolated child
        process, self-repair, cache commit) runs *before* any model touches the
        card: reading a safetensors header costs metadata bytes only, and the
        grading happens in a child, so a self-written adapter that misbehaves
        never punches a hole in the 5070 the vessel still needs for its own L2.
        ``off`` never reaches the LLM at all; ``auto`` falls back to the built-in
        SDXL answers and says so in ``notes``; ``require`` raises instead.
        """
        if self._adapter_solved:
            return self._adapter
        cfg = self.config
        mode = cfg.adapter_mode_choice()
        self._adapter_solved = True
        if mode == adapter_synth.MODE_OFF:
            self._adapter_row = dict(
                adapter_synth.solve_adapter("", "", mode=adapter_synth.MODE_OFF)["row"]
            )
            return None
        try:
            answer = adapter_synth.solve_adapter(
                cfg.checkpoint,
                self.state_dir or cfg.rw_state_dir,
                mode=mode,
                llm_fn=self._adapter_llm_fn,
                base_url=cfg.llm_base_url,
                model=cfg.llm_model,
                max_repair_rounds=int(cfg.adapter_max_repairs),
            )
        except adapter_synth.AdapterSynthError as exc:
            self._note(f"the adapter loop refused this checkpoint: {exc}")
            raise
        handle = answer["handle"]
        self._adapter_row = dict(answer["row"])
        self._adapter = handle
        if handle is None:
            self._note(
                "no verified adapter, drawing with the built-in SDXL answers: "
                + str(self._adapter_row.get("error") or "the loop gave no reason")
            )
        return handle

    # ------------------------------------------------------------------ the lesson
    def _named_trainable_parameters(self) -> list[tuple[str, Any]]:
        """The parameters this turn may move, with the names a plan can target.

        ``ColdExpertCloneBank.trainable_parameters`` answers with bare tensors,
        but a self-written lesson scales a learning rate per *name* prefix, so the
        same subset is walked by name here.  Nothing outside the trained clones is
        ever offered to the optimizer: the vessel weights stay exactly as they are.
        """
        owned = {id(value) for value in self.bank.trainable_parameters(self.train_keys)}
        return [
            (str(name), param)
            for name, param in self.bank.named_parameters()
            if id(param) in owned
        ]

    def _checkpoint_header_summary(self) -> dict[str, Any]:
        """The checkpoint portrait, read from its header once per session."""
        if self._header_summary is not None:
            return dict(self._header_summary)
        carried = self._adapter_row.get("header_summary") if self._adapter_row else None
        if isinstance(carried, Mapping) and carried:
            self._header_summary = dict(carried)
            return dict(self._header_summary)
        name = str(self.config.checkpoint or "")
        if not name:
            self._header_summary = {}
            return {}
        try:
            self._header_summary = dict(adapter_synth.inspect_checkpoint_summary(name))
        except adapter_synth.AdapterSynthError as exc:
            self._note(f"the checkpoint header cannot be read for the lesson: {exc}")
            self._header_summary = {}
        return dict(self._header_summary)

    def _distill_snapshot(
        self,
        *,
        telemetry: "Mapping[str, Any] | None" = None,
    ) -> dict[str, Any]:
        """One page: who fired, what the outside model looks like, what last try did.

        No value here costs a card -- every tensor is reduced on the host, and no
        machine-local path is kept but the checkpoint basename.
        """
        cfg = self.config
        pairs = list(self._bg_pairs or ())
        target_cond = getattr(pairs[0], "cond", None) if pairs else None
        target_pooled = getattr(pairs[0], "pooled", None) if pairs else None
        return distill_synth.build_distill_snapshot(
            bank=self.bank,
            warm_experts=self.warm_experts,
            h_pre=self.h_pre,
            h_post=self.h_post,
            target_cond=target_cond,
            target_pooled=target_pooled,
            checkpoint=str(cfg.checkpoint or ""),
            header_summary=self._checkpoint_header_summary(),
            config=cfg,
            telemetry=telemetry,
        )

    def resolve_recipe(
        self,
        *,
        ignore_cache: bool = False,
        telemetry: "Mapping[str, Any] | None" = None,
    ) -> "distill_synth.RecipeHandle | None":
        """Solve -- or reuse -- the distill lesson this run learns with.

        ``off`` never reaches the vessel's chat endpoint: it still reports a
        not-used row so a reader knows why nothing was self-written.  The whole
        grading pass (AST gate, isolated child, self-repair, cache commit) runs
        before a single training step, and an unverified file is never imported
        here.  ``auto`` falls back to the built-in losses and says so in
        ``notes``; ``require`` raises rather than learn from an ungraded lesson.
        """
        if not ignore_cache and self._recipe_solved:
            return self._recipe
        with self._recipe_lock:
            # Read the memo again now that the lock is held.  A lesson drafted
            # behind the draw raises this flag a moment before the learner wakes
            # up, and the contract is one solve per turn -- never two model calls
            # for the same page.
            if not ignore_cache and self._recipe_solved:
                return self._recipe
            return self._solve_recipe_locked(
                ignore_cache=bool(ignore_cache), telemetry=telemetry
            )

    @staticmethod
    def _recipe_telemetry(row: "Mapping[str, Any]", *, mode: str) -> dict[str, Any]:
        """What the lesson cost to write, in four numbers and no paths.

        ``source`` is the one an operator reads first: ``cache`` means this turn
        paid nothing for the lesson, ``synthesized`` means the 125B wrote it, and
        ``builtin`` means it learned from the stock losses.  The repair count and
        the call count say what that cost; a model name never appears here, so
        the same line is honest for every vessel.
        """
        return {
            "mode": str(mode or ""),
            "recipe_source": str(row.get("source") or ""),
            "repair_rounds": int(row.get("repair_rounds") or 0),
            "llm_calls": int(row.get("llm_calls") or 0),
            "verified": bool(row.get("verified")) if row.get("verified") is not None else None,
        }

    def _solve_recipe_locked(
        self,
        *,
        ignore_cache: bool,
        telemetry: "Mapping[str, Any] | None" = None,
    ) -> "distill_synth.RecipeHandle | None":
        """The solve itself, always reached with :attr:`_recipe_lock` held."""
        cfg = self.config
        mode = cfg.distill_mode_choice()
        if mode == distill_synth.MODE_OFF:
            if not self._recipe_solved:
                self._recipe_solved = True
                self._recipe_row = dict(
                    distill_synth.solve_recipe({}, "", mode=distill_synth.MODE_OFF)["row"]
                )
            self._progress(
                "recipe",
                "builtin",
                fields=self._recipe_telemetry(self._recipe_row, mode=mode),
            )
            return None
        try:
            page = self._distill_snapshot(telemetry=telemetry)
            self._recipe_snapshot = page
            answer = distill_synth.solve_recipe(
                page,
                self.state_dir or cfg.rw_state_dir,
                mode=mode,
                llm_fn=self._distill_llm_fn,
                base_url=cfg.llm_base_url,
                model=cfg.llm_model,
                max_repair_rounds=int(cfg.distill_max_repairs),
                wall_budget_s=float(cfg.distill_synth_budget_s),
                ignore_cache=bool(ignore_cache),
            )
        except distill_synth.DistillSynthError as exc:
            self._note(f"the distill lesson loop refused this run: {exc}")
            raise
        handle = answer["handle"]
        row = dict(answer["row"])
        if ignore_cache and self._recipe_row:
            self._recipe_row["revision"] = row
        else:
            self._recipe_row = row
        if not ignore_cache:
            self._recipe_solved = True
        if handle is not None:
            self._recipe = handle
        if handle is None:
            self._note(
                "no verified distill recipe, learning with the built-in losses: "
                + str(row.get("error") or "the loop gave no reason")
            )
        self._progress(
            "recipe",
            "solved" if handle is not None else "builtin",
            fields=self._recipe_telemetry(row, mode=mode),
        )
        return handle

    def resolve_recipe_pair(
        self,
        *,
        ignore_cache: bool = False,
        telemetry: "Mapping[str, Any] | None" = None,
    ) -> tuple["distill_synth.RecipeHandle | None", dict[str, Any]]:
        """The lesson and the page it was written for, exactly as the learner wants."""
        handle = self.resolve_recipe(ignore_cache=ignore_cache, telemetry=telemetry)
        return handle, dict(self._recipe_snapshot)

    def _recipe_align(
        self,
        recipe: "distill_synth.RecipeHandle",
        snapshot: "Mapping[str, Any]",
    ) -> dict[str, Any]:
        """The head start the lesson asked for -- closed form, no gradients.

        Alignment is a starting position, not a promise: a bridge that cannot be
        aligned still trains, so a failure here is reported and stepped over.

        And it is a *starting* position only.  The 22:13 box reopened a maturing
        fork for its next chapter, ran the lesson's ``init_bridge_from_pair`` over
        weights that had already been taught for a chunk, and the walk spent its
        budget un-winding the head start: a page that scales what it was handed
        cannot tell a blank sheet from a trained one, but the session can.  A bank
        that came off the SSD, a fork adopted from the pool, or a fork that has
        already graduated therefore keeps its weights and says so, and only a
        genuinely fresh bridge takes the alignment.
        """
        if not self._bg_pairs:
            return {}
        if self._fork_is_gated():
            reason = "this fork has already graduated, its weights are the answer"
        elif self._bank_remembered and not self._bank_is_blank():
            reason = "this turn inherited taught weights from the state directory"
        else:
            reason = ""
        if reason:
            if not self._align_skipped:
                self._align_skipped = reason
                self._note(
                    "the self-written lesson asked for a head start and was told no: "
                    + reason + ", so the alignment was stepped over and the learned "
                    "weights kept"
                )
            return {"skipped": reason}
        pair = self._bg_pairs[0]
        try:
            with torch.no_grad():
                stats = recipe.init_bridge(
                    self.bank,
                    self.train_slots,
                    pair.tap,
                    pair.cond,
                    pair.pooled,
                    snapshot,
                )
        except Exception as exc:  # pragma: no cover - the handle already shims this
            return {"error": f"{type(exc).__name__}: {exc}"}
        return dict(stats or {})

    def _bg_telemetry(
        self,
        history: Sequence[Mapping[str, Any]],
        diagnosis: Mapping[str, Any],
    ) -> dict[str, Any]:
        """What the learner hands back when a lesson reports its own trouble."""
        rows = [dict(entry) for entry in list(history)]
        status = str(diagnosis.get("status") or "")
        return {
            "steps": len(rows),
            "loss": [entry.get("loss") for entry in rows],
            "cos_cond": [entry.get("cos_cond") for entry in rows],
            "cos_pooled": [entry.get("cos_pooled") for entry in rows],
            "grad_norm": [entry.get("grad_norm") for entry in rows],
            "flags": {
                "oscillating": status == "oscillating",
                "stalled": status == "stalled",
                "nan": any(
                    str(entry.get("refused") or "").startswith("non_finite")
                    for entry in rows
                ),
            },
            "status": status,
            "reason": str(diagnosis.get("reason") or ""),
        }

    def _adapter_can_take_the_blame(self) -> bool:
        """May this turn be drawn again without the adapter it just used?

        Only a turn that actually drew through a self-written adapter, only in
        ``"auto"``, and only once: a second attempt is not a second experiment.
        Once the adapter has been stepped aside it stays aside for the session,
        so the turns after the misread cost nothing and draw the built-in way.
        """
        if self._adapter_retried or self._adapter is None:
            return False
        return self.config.adapter_mode_choice() == adapter_synth.MODE_AUTO

    def render(
        self,
        width: int | None = None,
        height: int | None = None,
        steps: int | None = None,
        cfg_scale: float | None = None,
        seed: int | None = None,
        out_png: str | None = None,
    ) -> dict[str, Any]:
        """Draw, and if the self-written adapter broke the draw, draw once more.

        An adapter that cleared the AST gate, the child interpreter and every
        re-grade can still misread something the header genuinely does not say --
        the real box was handed a convolution kernel width for a spatial factor,
        and the UNet then refused ``skip resolution (171, 171) != hidden
        (172, 172)``.  In ``"auto"`` that is not the picture's problem: the vessel
        promised a drawing, so the turn is retried once without the adapter and
        the reason is written into ``notes`` and ``render["adapter"]`` where an
        operator looks.  ``"require"`` asked for the adapter by name, so a wrong
        adapter stays a failure; ``JitSynthesisError`` is this session refusing a
        call, never the adapter, so it is never retried.
        """
        while True:
            try:
                return self._draw_turn(
                    width, height=height, steps=steps, cfg_scale=cfg_scale,
                    seed=seed, out_png=out_png,
                )
            except JitSynthesisError:
                raise
            except (ValueError, RuntimeError) as exc:
                if not self._adapter_can_take_the_blame():
                    raise
                reason = f"{type(exc).__name__}: {exc}"
                self._adapter_retried = True
                self._adapter = None
                row = self._adapter_row
                row["used"] = False
                row["source"] = adapter_synth.SOURCE_BUILTIN
                row["error"] = reason[:600]
                self._note(
                    "the self-written adapter broke the draw ("
                    + reason[:300]
                    + "); this turn retries without it and draws the built-in way"
                )

    def _draw_turn(
        self,
        width: int | None = None,
        height: int | None = None,
        steps: int | None = None,
        cfg_scale: float | None = None,
        seed: int | None = None,
        out_png: str | None = None,
    ) -> dict[str, Any]:
        """Draw with the RW conditioning alone -- no CLIP tensor is read here."""
        if self.stage not in (STAGE_FINISHED, STAGE_RENDERED):
            raise JitSynthesisError(
                f"render needs a finished phase A, the session is {self.stage!r}"
            )
        cfg = self.config
        if self.teacher is not None:
            # Belt and braces for a caller that renders straight after
            # ``start_pre_evolve``: phase B must never share the card with CLIP.
            self._note("stage B reached while CLIP was still loaded; releasing it first")
            self._release_teacher()
        started = time.perf_counter()
        side_px = int(width if width is not None else cfg.width)
        side_h = int(height if height is not None else cfg.height)
        n_steps = int(steps if steps is not None else cfg.steps)
        guidance = float(cfg_scale if cfg_scale is not None else cfg.cfg_scale)
        turn_seed = int(seed if seed is not None else cfg.seed)
        target = Path(out_png if out_png else cfg.out_png)

        # Solved before the first weight is read: the answer is memoised per
        # session, and a cache hit costs one checksum, so the second turn on the
        # same checkpoint asks the model nothing at all.  The noise table is read
        # here too, so a schedule the generated file got wrong fails while the
        # card still holds nothing of ours, not half way through the denoise.
        adapter = self.resolve_adapter()
        draw_schedule = adapter.schedule(n_steps) if adapter is not None else None

        loader = self.unet_loader or R.load_sdxl_unet_only
        handle = loader(cfg.checkpoint, device=self.device, dtype=self.core_dtype)
        spec = handle.spec
        if int(spec.ctx_dim) != int(cfg.prompt_dim):
            raise JitSynthesisError(
                f"the RW bridge emits {cfg.prompt_dim}-wide conditioning but this UNet "
                f"cross-attends to {spec.ctx_dim}; set prompt_dim to match the checkpoint"
            )
        # How much room the ADM branch really has beside the pooled embed.  Only
        # a number outlives the block below -- the ``spec`` is dropped before the
        # VAE is loaded -- and it is what a generated six-number time_ids row gets
        # projected onto.
        adm_extra_width = max(0, int(spec.adm_in_channels) - int(R.POOLED_DIM))
        # Stage B computes where the UNet lives, not where the session was told
        # to run.  A block-streamed checkpoint keeps its non-resident blocks on
        # ``meta``, so the device is taken from the first parameter that really
        # has bytes and only falls back to the session plane when the module is
        # entirely a placeholder.  Everything the draw hands over -- conditioning,
        # pooled ADM input, latents, timesteps -- is then asked to follow that
        # plane, which is what a card-resident bank meeting a remembered host row
        # needs in order not to raise.
        draw_model = getattr(handle, "model", None)
        unet_plane = (
            R.module_plane(draw_model, device=self.device, dtype=self.core_dtype)
            if draw_model is not None
            else (self.device, self.core_dtype)
        )

        def on_draw_plane(tensor: torch.Tensor) -> torch.Tensor:
            return R.on_plane(tensor, unet_plane)

        # One model at a time on the card.  A 5070 with the L2 cache demoted has
        # ~7.4 GiB free, which does not cover a ~5.1 GiB UNet plus the ~1.7 GiB
        # a full-size VAE decode lights up, so the latent grid is planned from
        # the checkpoint header, the sampler runs, the UNet is dropped, and only
        # then is the VAE brought up for a single decode.  A caller that
        # injected its own ``vae_loader`` is still probed first, because only
        # that loader knows the stride it means to answer with.
        vae = None
        probed = False
        planned_factor = 8
        if cfg.decode_vae and self.vae_loader is not None:
            try:
                vae = self.vae_loader(
                    cfg.checkpoint, device=self.device, dtype=self.core_dtype
                )
            except (R.RuntimeLoadError, OSError, RuntimeError) as exc:
                self._note(f"VAE unavailable, the PNG will be the latent plane: {exc}")
                vae = None
            planned_factor = self._vae_down_factor(vae) if vae is not None else 8
            probed = True
        elif cfg.decode_vae:
            planned_factor = (
                adapter.vae_down_factor(8)
                if adapter is not None
                else self._planned_vae_down_factor(cfg.checkpoint)
            )
        latent_side = int(cfg.latent_side) if cfg.latent_side else max(1, side_px // planned_factor)

        assert self.h_pre is not None
        latents = None
        trace: dict[str, Any] = {}
        try:
            with torch.no_grad():
                out = self.bank.condition(self.primary, self.h_pre)
                cond = out["prompt_embeds"]
                pooled = out["pooled"]
                blend = float(self.teacher_blend)
                if blend > 0.0 and self.teacher_target is not None:
                    t_cond = self._fit_like(self.teacher_target[0], cond)
                    t_pooled = self._fit_like(self.teacher_target[1], pooled)
                    if t_cond is not None and t_pooled is not None:
                        cond = norm_preserving_blend(cond, t_cond, blend)
                        pooled = norm_preserving_blend(pooled, t_pooled, blend)
                # What the draw pushes *away* from.  Zeros used to be the answer
                # whenever this turn never encoded a negative prompt, which is
                # every CLIP-free turn: the subtraction then amplified whatever
                # the text tower adds to every prompt instead of the scene, and
                # two different chapters came out as the same fixed line art.
                # The remembered negative still wins; failing that the encoder's
                # own answer for ``""`` is the honest constant.
                uncond = self._uncond_branch(cond, pooled)
                cond, pooled = on_draw_plane(cond), on_draw_plane(pooled)
                uncond = (on_draw_plane(uncond[0]), on_draw_plane(uncond[1]))

                # SDXL's ADM branch reads six real numbers -- original height and
                # width, the two crop offsets, then target height and width -- each
                # expanded by the same projector the timestep uses.  A random row of
                # the right shape draws *a* picture, but not the one CLIP was asked
                # for: those six numbers are how big the canvas is.
                if adapter is not None:
                    # The generated file owns the ADM branch now.  It answers the
                    # honest six pixel numbers (or a projected row) plus the pooled
                    # embed, and the handle re-validates every tensor onto the plane
                    # the UNet lives on -- a self-written adapter can only ever say
                    # what a checkpoint means, never where it runs.
                    added = adapter.extra_cond(
                        side_px, side_h, pooled, time_ids_dim=adm_extra_width
                    )
                    uncond_added = adapter.extra_cond(
                        side_px, side_h, uncond[1], time_ids_dim=adm_extra_width
                    )
                    time_ids = added.get("time_ids")
                else:
                    time_ids = R.sdxl_time_ids(
                        [
                            float(side_h),
                            float(side_px),
                            0.0,
                            0.0,
                            float(side_h),
                            float(side_px),
                        ],
                        device=pooled.device,
                        dtype=pooled.dtype,
                    )
                    added = {"text_embeds": pooled, "time_ids": time_ids}
                    uncond_added = {"text_embeds": uncond[1], "time_ids": time_ids}

                def model_fn(
                    sample: torch.Tensor, timestep: torch.Tensor, index: int
                ) -> torch.Tensor:
                    return handle.model(sample, timestep, cond, added)

                def uncond_fn(
                    sample: torch.Tensor, timestep: torch.Tensor, index: int
                ) -> torch.Tensor:
                    return handle.model(sample, timestep, uncond[0], uncond_added)

                latents, trace = sampler_mod.run_sampler(
                    model_fn,
                    shape=(1, int(spec.in_channels), latent_side, latent_side),
                    uncond_fn=uncond_fn if guidance != 1.0 else None,
                    guidance_scale=guidance,
                    num_steps=n_steps,
                    schedule=draw_schedule,
                    sampler=cfg.sampler,
                    seed=turn_seed,
                    device=unet_plane[0],
                    dtype=unet_plane[1],
                )
        finally:
            # Conditioning plus denoising is everything the UNet is needed for, so
            # this guard covers the whole on-card half: a blowup while the
            # conditioning is being built hands the card back exactly like one in
            # the sampler does.  Only the UNet's identity -- plain numbers, no
            # bytes -- outlives the block, because the closures above hold the
            # module and the allocator will not free a single block while any of
            # them is still reachable.
            unet_row = {
                "n_tensors": int(handle.n_tensors),
                "weight_bytes": int(handle.weight_bytes),
                "in_channels": int(spec.in_channels),
                "ctx_dim": int(spec.ctx_dim),
            }
            model_fn = uncond_fn = None
            handle = draw_model = spec = None
            cond = pooled = uncond = added = uncond_added = time_ids = None
            out = uncond_cond = uncond_pooled = None
            t_cond = t_pooled = n_cond = n_pooled = None
            # The clone bank is the last thing of ours still standing on the
            # card, and from here the card belongs to the VAE and then, a
            # heartbeat later, to ``l2_promote``.  Retiring it *inside* this
            # guard -- before the handover call below -- is what turns those
            # blocks into freed blocks rather than merely unreachable ones, and
            # it is why an OOM part-way through the draw still leaves the vessel
            # a whole card.  ``release=False`` because the line after it already
            # hands the card back exactly once.
            self._retire_to_host(reason="stage B is off the card", release=False)
            release_card()

        if cfg.decode_vae and not probed:
            try:
                vae = R.load_sdxl_vae_only(
                    cfg.checkpoint, device=self.device, dtype=self.core_dtype
                )
            except (R.RuntimeLoadError, OSError, RuntimeError) as exc:
                self._note(f"VAE unavailable, the PNG will be the latent plane: {exc}")
                vae = None
            if vae is not None:
                actual = self._vae_down_factor(vae)
                if actual != planned_factor:
                    self._note(
                        f"the VAE decodes at {actual}x but the latent grid was "
                        f"planned at {planned_factor}x"
                    )

        decoded = vae is not None
        image = None
        latent_norm = "builtin"
        try:
            with torch.no_grad():
                if vae is None:
                    plane = latents
                elif adapter is not None:
                    # The adapter already undid the checkpoint's scaling factor, so
                    # the decoder must not undo it a second time -- a double divide
                    # is a washed-out picture, not an error.
                    latent_norm = "adapter"
                    plane = vae.decode(adapter.normalize_latents(latents), rescale=False)
                else:
                    plane = vae.decode(latents, rescale=True)
                image = plane.detach().to("cpu")
        finally:
            # The picture is off the card before the file is opened, so the PNG
            # write -- and the ``l2_promote`` that follows the turn -- never
            # queue behind a VAE that has nothing left to do.
            plane = vae = latents = None
            release_card()
        row = png_io.write_png(
            target,
            image,
            value_range=(adapter.value_range() if adapter is not None else "tanh"),
        )
        self.png = row
        self.render_row = {
            "ok": bool(row.get("ok")),
            "path": str(target),
            "draw_size": [side_px, side_h],
            "latent_side": int(latent_side),
            "vae_down_factor": int(planned_factor),
            "steps": n_steps,
            "cfg_scale": guidance,
            "sampler": cfg.sampler,
            "seed": turn_seed,
            "decode_vae": decoded,
            "teacher_blend": blend,
            "uncond_source": str(self.uncond_source or ""),
            "empty_baseline_available": self._empty_baseline_is_cached(),
            "clip_tensors_read_in_stage_b": int(getattr(self.teacher, "tensors_read", 0) or 0)
            if self.teacher is not None
            else 0,
            "unet": unet_row,
            "vae_latent_norm": latent_norm,
            "adapter": {
                key: self._adapter_row.get(key)
                for key in (
                    "used",
                    "source",
                    "fingerprint",
                    "path",
                    "repair_rounds",
                    "architecture",
                    "error",
                )
            },
            "trace": {
                key: value
                for key, value in dict(trace).items()
                if isinstance(value, (int, float, str, bool))
            },
        }
        self.stage = STAGE_RENDERED
        self.stage_b_sec = round(time.perf_counter() - started, 6)
        return self.report()

    # ------------------------------------------------------------------ report
    def _loss_span(self) -> dict[str, tuple[float | None, float | None, float | None]]:
        """First / last loss and the fall, in percent, on one honest term.

        ``row["loss"]`` is the weighted sum of CLIP distill + think distill +
        router distill, and the think term only exists on the steps that already
        had an ``h_post`` in hand.  A cross-stage progress number built on that
        sum compares two different functions and can rise even while the
        conditioning improves.  ``row["loss_clip"]`` is the CLIP distill term --
        the only term present in every accepted step of both stages, and the
        term that decides the picture -- so it is what ``loss_first`` /
        ``loss_last`` are honestly measured on.  Refused steps do not count: a
        refused step was rolled straight back, so its loss never described the
        weights that survived to draw.
        """

        def pick(rows: Sequence[Mapping[str, Any]], key: str):
            seen: list[float] = []
            for row in rows:
                value = _finite_or_none(row.get(key))
                if row.get("refused", "") == "" and value is not None:
                    seen.append(float(value))
            if not seen:
                return None, None, None
            first, last = seen[0], seen[-1]
            drop = round(100.0 * (first - last) / first, 3) if first > 0.0 else None
            return round(first, 6), round(last, 6), drop

        spans = {}
        for stage in ("stage_a1", "stage_a2", "background"):
            spans[stage] = pick(
                [row for row in self.loss_curve if row.get("stage") == stage], "loss_clip"
            )
        spans["whole"] = pick(self.loss_curve, "loss_clip")
        return spans

    def _bank_on_card(self) -> bool:
        """Whether the RW bank is standing somewhere other than the host."""
        try:
            params = list(self.bank.trainable_parameters(self.train_keys))
        except Exception:  # pragma: no cover - a bank that will not speak is host-side
            return False
        for tensor in params:
            try:
                if str(tensor.device.type) != "cpu":
                    return True
            except Exception:
                continue
        return False

    def _retrieval_metrics(self) -> dict[str, Any]:
        """The identification numbers a paper needs, computed without a card.

        Two numbers come out of the teacher rows this turn already holds:

        ``baseline_unrelated_cos`` -- what two *different* prompts score against
        each other in this conditioning space.  Without it a cosine of 0.84 is
        meaningless, because an anisotropic embedding hands out 0.8 to strangers.

        ``top1_retrieval_acc`` -- how often the trained expert's own conditioning
        picks *its* teacher out of all the other prompts' teachers.  That is a
        claim about identity, not about averaging the space.

        Nothing here asks a card for anything: the vectors come home first, and a
        bank still standing on the GPU leaves the experts out and reports the
        teachers identifying themselves -- the ceiling the distractors allow,
        labelled as such by ``retrieval_queries``.
        """
        if self._eval_row is not None:
            return dict(self._eval_row)
        row: dict[str, Any] = {}
        pairs = list(self._bg_pairs) or list(self._pre_pairs)
        if len(pairs) >= 2:
            teachers: list[tuple[str, Any]] = []
            experts: list[tuple[str, Any]] = []
            on_card = self._bank_on_card()
            try:
                for index, pair in enumerate(pairs):
                    label = "p%d" % int(index)
                    cond = _host_row(pair.cond)
                    if not isinstance(cond, torch.Tensor):
                        continue
                    teachers.append((label, cond))
                    if on_card:
                        continue
                    with torch.no_grad():
                        out = self.bank.condition(self.primary, _host_row(pair.tap))
                    embed = out.get("prompt_embeds") if isinstance(out, Mapping) else None
                    embed = _host_row(embed)
                    if isinstance(embed, torch.Tensor):
                        experts.append((label, embed))
                if len(teachers) >= 2:
                    row = dict(eval_trace.retrieval_metrics(teachers, experts or None))
            except (ColdCloneError, RuntimeError, ValueError) as exc:
                self._note(f"retrieval metrics unavailable: {type(exc).__name__}: {exc}")
                row = {}
            if row and not on_card and row.get("top1_retrieval_acc") is None:
                # An untrained bridge scores exactly zero (its residual is scaled
                # by an alpha that starts at zero), so no candidate can rank above
                # the noise and the accuracy stays null.  Say which case this is
                # rather than leave a bare null that reads as a failed claim; a
                # shipped walk clears the cache and asks again.
                if experts:
                    row["retrieval_note"] = (
                        "the expert emitted no signal yet, so it cannot identify "
                        "itself; this row is the pre-walk ceiling"
                    )
            if row and not on_card:
                # one line of the paper trail per turn, not one per status poll
                self._eval_row = row
                self._progress("eval", "retrieval", fields=dict(row))
        return dict(row)

    def _policy_row(self) -> dict[str, Any]:
        """The four switches this turn actually learned under -- never a raise."""
        cfg = self.config
        row = {
            "use_default_encoder": False,
            "graduation_mode": "",
            "apply_from_first": False,
            "promote_mode": "",
        }
        for name, getter in (
            ("use_default_encoder", cfg.use_default_encoder_choice),
            ("graduation_mode", cfg.graduation_mode_choice),
            ("apply_from_first", cfg.apply_from_first_choice),
            ("promote_mode", cfg.promote_mode_choice),
        ):
            try:
                row[name] = getter()
            except JitSynthesisError as exc:  # pragma: no cover - a report never raises
                self._note(f"{name} missing from the report: {exc}")
        return row

    def report(self) -> dict[str, Any]:
        """The whole turn as one JSON-ready row, metrics the caller must see."""
        cfg = self.config
        span = self._loss_span()
        first, last, drop = span["whole"]
        a1_first, a1_last, a1_drop = span["stage_a1"]
        a2_first, a2_last, a2_drop = span["stage_a2"]
        bg_first, bg_last, bg_drop = span["background"]
        fork_row = {}
        if self.fork_id:
            record = self.pool.get(self.fork_id)
            if record is not None:
                fork_row = record.as_dict()
        # A [T, N] tap is stored batched, so the shape summary is re-labelled with
        # the layout the vessel actually sent -- the caller wants to know its own
        # sequence survived, not what the bank padded it to.
        sequence = {}
        if self.h_pre is not None:
            sequence = sequence_shapes(self.h_pre, dim=cfg.anchor_dim)
            if self.tap_provenance:
                sequence["layout"] = str(self.tap_provenance.get("layout", sequence["layout"]))
                sequence["input_shape"] = list(
                    self.tap_provenance.get("input_shape", sequence["input_shape"])
                )
        router_now = {}
        if self.h_pre is not None:
            try:
                row = self.bank.route(self.h_pre)
                router_now = {
                    "primary": row["primary"],
                    "primary_slot": row["primary_slot"],
                    "active": row["active"],
                    "n_active": row["n_active"],
                    "max_gate": row["max_gate"],
                }
            except ColdCloneError as exc:  # pragma: no cover - report must not raise
                router_now = {"error": str(exc)}
        apply_row = dict(self._apply_row)
        return {
            "mode": self.mode,
            "state": self.stage,
            "device": self.device,
            "device_requested": str(cfg.device),
            "completed_turns": int(self.turn_index),
            "blend_gate": dict(self.blend_gate),
            "clip_loaded": bool(self.clip_loaded),
            "clip_skipped": bool(self.clip_skipped),
            "clip_tensors_read": int(self.clip_tensors_read),
            "n_clip_in_checkpoint": int(self.n_clip_in_checkpoint),
            "teacher_backend": self.teacher_backend or cfg.teacher,
            "teacher_open": self.teacher is not None,
            "teacher_blend": float(self.teacher_blend),
            "eval_cos": self.eval_cos,
            "eval_cos_pooled": self.eval_cos_pooled,
            # the two cosines with the encoder's own ``""`` subtracted from both
            # sides.  ``eval_cos`` can be paid for by the constant one teacher
            # row shares with every other -- measured on the box: 0.777 raw, one
            # fixed picture for two chapters -- and these are the numbers that
            # say whether the scene itself was ever learned.
            "eval_delta_cos": self.eval_delta_cos,
            "eval_delta_cos_pooled": self.eval_delta_cos_pooled,
            "eval_delta_rel_mse_cond": self.eval_delta_rel_mse_cond,
            # the same difference scored on scenes the closed form was *not* fitted
            # on, which is the reading that says whether any of it travels.  Empty
            # until a graduation is judged: nothing here was measured otherwise.
            "generalisation": dict(self._generalisation_report),
            # which unconditional branch the draw actually pushed against
            "uncond_source": str(self.uncond_source or ""),
            # how many *different* prompts the teacher was asked about, which is
            # the other half of the bar for dropping the teacher at all
            "distinct_teacher_prompts": (
                self._distinct_teacher_prompts()
                if self.eval_delta_cos is not None
                else None
            ),
            "empty_baseline": {
                "present": self.empty_baseline is not None,
                "source": str(self.empty_baseline_source or ""),
                "probe": dict(self.empty_baseline_probe),
            },
            "rw_version": int(self.bank.rw_version),
            "cold_slots_used": len(self.train_keys),
            "cold_slot_keys": list(self.train_keys),
            "primary_slot": self.bank.slots[self.primary].key if self.train_slots else "",
            # which conditioning bridge answered, and what the closed form solved
            # from: the fork answers ``T_empty + delta`` in one solve at step
            # zero, the Perceiver answers only by descent, and the difference is
            # the whole reason the box stalled at ``delta_cos_cond`` 0.002
            "cond_bridge": {
                "backend": str(getattr(self.bank, "cond_bridge", "") or ""),
                "requested": str(cfg.cond_bridge_backend_choice()),
                "solve": dict(self._cond_bridge_solve),
            },
            "evolve_strategy": str(cfg.evolve_strategy),
            "decision_source": self.decision_source,
            "fork_id": str(self.fork_id),
            "warm_from": str(self.warm_from),
            "fork_sim": self.fork_sim,
            "stage_a1_steps": int(self.stage_a1_steps),
            "stage_a1_sec": float(self.stage_a1_sec),
            # which chunk edge the draw actually stands on: on the 07:20 box these
            # two numbers differed by 51 steps, the walk ran 51 steps past the
            # best weights it ever scored and nobody could see it from the report
            "stage_a1_best_step": int((self._a1_best or {}).get("steps") or 0),
            "stage_a1_rolled_back": bool(self.stage_a1_rolled_back),
            "stage_a1_diverged": bool(self._a1_diverged),
            "stage_a2_steps": int(self.stage_a2_steps),
            "stage_a2_sec": float(self.stage_a2_sec),
            "stage_b_sec": float(self.stage_b_sec),
            "phase_a_sec": round(float(self.stage_a1_sec) + float(self.stage_a2_sec), 6),
            "phase_b_sec": float(self.stage_b_sec),
            "think_window_sec": float(self.think_window_sec),
            "overlapped_with_think": bool(
                self._threaded and self.stage_a1_steps > 0 and self.think_window_sec > 0.0
            ),
            "sequence": sequence,
            "decision": self.decision.as_dict() if self.decision is not None else None,
            "replay": self.replay.stats(),
            "router": router_now,
            "guard_stage_a1": self.guard_a1.report() if self.guard_a1 else {},
            "guard_stage_a2": self.guard_a2.report() if self.guard_a2 else {},
            "guard_background": self.guard_bg.report() if self.guard_bg else {},
            "fork": fork_row,
            "pool": self.pool.stats(),
            "bg_evolve": self.bg_evolve_status(),
            # the switches this turn learned under, and what the walk shipped with:
            # an anytime cutoff reports its own best weights and the reason it
            # stopped, so a reviewer can tell a graduated turn from a cutoff one
            "policy": self._policy_row(),
            # what the progressive schedule is standing on: the pinned fork and slot
            # set, the chapters it may re-draw, and where the after-chapters walk got
            # to.  Off, every field reads back the idle answer.
            "progressive": self._progressive_row(),
            "applied_from_first": bool(apply_row.get("applied")),
            "teacher_blend_from_first": apply_row.get("teacher_blend"),
            "cutoff_reason": str(
                apply_row.get("cutoff_reason") or self._bg_row.get("cutoff_reason") or ""
            ),
            "best_cos_at_cutoff": apply_row.get("best_cos_at_cutoff"),
            "best_pooled_at_cutoff": apply_row.get("best_pooled_at_cutoff"),
            "apply_steps": apply_row.get("steps"),
            "apply_elapsed_s": apply_row.get("elapsed_s"),
            "encoder_skipped": bool(
                not self.progressive
                and (
                    apply_row.get("encoder_skipped")
                    or self._bg_row.get("encoder_skipped")
                    # a turn that skipped phase A outright never reaches either row:
                    # ``direct_clip_free`` sets ``clip_skipped`` in pre_evolve and
                    # ships on the grown clone, so the flag the caller reads has to
                    # come from the session too.  The 07:20 box drew three CLIP-free
                    # pictures while this key stayed False.
                    or bool(self.clip_skipped)
                )
                # progressive mode never reports a skipped encoder: the teacher is
                # loaded on purpose there, to collect and score the pairs the walk
                # keeps teaching on, whatever the ship-best rows say.
            ),
            "default_encoder_forced": bool(self._default_encoder_forced),
            "seed_sec": float(self.seed_sec),
            "seed_pairs": int(self.seed_pairs),
            "eval": self._retrieval_metrics(),
            "warm_experts": [item.as_dict() for item in self.warm_experts],
            "fork_policy": str(self.fork_policy or ""),
            "distill_recipe": dict(self._recipe_row),
            "loss_first": first,
            "loss_last": last,
            "loss_drop_pct": drop,
            "loss_first_a1": a1_first,
            "loss_last_a1": a1_last,
            "loss_drop_pct_a1": a1_drop,
            "loss_first_a2": a2_first,
            "loss_last_a2": a2_last,
            "loss_drop_pct_a2": a2_drop,
            "loss_first_background": bg_first,
            "loss_last_background": bg_last,
            "loss_drop_pct_background": bg_drop,
            "loss_span_basis": "clip_distill_term",
            "n_loss_rows": len(self.loss_curve),
            "stage_a1_error": self._a1_error,
            "png": self.png,
            "render": self.render_row,
            "prompt": self.prompt,
            "negative_prompt": self.negative_prompt,
            "phase_a_budget_gib": PHASE_A_BUDGET_GIB,
            "phase_b_budget_gib": PHASE_B_BUDGET_GIB,
            "cuda_mem": cuda_mem_mib(),
            "core_dtype": str(self.core_dtype),
            "core_dtype_selection": self.core_dtype_selection,
            "persisted": dict(self.persisted),
            "bank_file": self.bank_path.name if self.bank_path is not None else "",
            "checkpoint": Path(cfg.checkpoint).name if str(cfg.checkpoint or "") else "",
            "notes": list(self.notes),
        }


__all__ = [
    "ADAPTER_MODES",
    "APPLY_FROM_FIRST_ENV",
    "CUTOFF_BY_STATE",
    "CUTOFF_GATED",
    "CUTOFF_IDLE",
    "CUTOFF_RENDER_ARRIVED",
    "CUTOFF_STALLED",
    "CUTOFF_TIME_BUDGET",
    "ADAPTER_MODE_AUTO",
    "ADAPTER_MODE_ENV",
    "ADAPTER_MODE_OFF",
    "ADAPTER_MODE_REQUIRE",
    "BG_CHUNK_STEPS",
    "BG_DEVICE_AUTO",
    "BG_DEVICE_CPU",
    "BG_DEVICE_CUDA",
    "BG_DEVICE_ENV",
    "BG_DEVICES",
    "BG_RATE_CURVES",
    "BG_WARMUP_MAX_STEPS",
    "BOOTSTRAP_CONTRAST_PHRASES",
    "BOOTSTRAP_SEED_MAX_ENV",
    "BLEND_HIGH_COS",
    "BLEND_LOW_COS",
    "CHECKPOINT_ENV",
    "COND_BRIDGE_ENV",
    "BRIDGE_ANSWER_KEYS",
    "BRIDGE_RESIDUAL_CLOSING",
    "COND_BRIDGE_FORK",
    "COND_BRIDGE_KINDS",
    "COND_BRIDGE_MODES",
    "COND_BRIDGE_PERCEIVER",
    "DEFAULT_COND_BRIDGE",
    "DEFAULT_ADAPTER_MAX_REPAIRS",
    "DEFAULT_APPLY_BUDGET_S",
    "DEFAULT_BG_EVOLVE_BUDGET_S",
    "DEFAULT_BG_EVOLVE_MAX_STEPS",
    "DEFAULT_BG_EVOLVE_TARGET_COS",
    "DEFAULT_BG_EVOLVE_TARGET_POOLED",
    "DEFAULT_BG_GRAD_CLIP_ROOT",
    "DEFAULT_BG_LEARN_RATE",
    "DEFAULT_BG_SLOT_WINDOW",
    "DEFAULT_BG_STALL_CHUNKS",
    "DEFAULT_BG_STALL_EPS",
    "DEFAULT_BALANCE_ENERGY_FLOOR",
    "DEFAULT_BOOTSTRAP_SEED_MAX",
    "DEFAULT_BOOTSTRAP_STEPS",
    "DEFAULT_BLEND_CURVE",
    "DEFAULT_CLIP_WEIGHT",
    "DEFAULT_DELTA_GATE_COS",
    "DEFAULT_DISTILL_BALANCE_WEIGHT",
    "DEFAULT_DISTILL_MAX_REPAIRS",
    "DEFAULT_DISTILL_SYNTH_BUDGET_S",
    "DEFAULT_EVOLVE_STEPS",
    "DEFAULT_FEATURE_BLOCK_UNIT",
    "DEFAULT_FEATURE_BLOCKS",
    "DEFAULT_FINISH_STEPS",
    "DEFAULT_GENERALISATION_HOLDOUT",
    "DEFAULT_CLOSED_FORM_LOO_CEILING",
    "DEFAULT_GRADUATION_POOLED_GATE",
    "DEFAULT_GRADUATION_REL_MSE_GATE",
    "DEFAULT_BG_DIVERGENCE_LOSS_RATIO",
    "DEFAULT_BG_DIVERGENCE_GRAD_RATIO",
    "DEFAULT_FORK_DEMOTE_DELTA_FLOOR",
    "DEFAULT_FORK_DEMOTE_REL_MSE_CEILING",
    "DEFAULT_STAGE_A1_WARMUP_STEPS",
    "DEFAULT_STAGE_A1_DIVERGENCE_STREAK",
    "DEFAULT_LR",
    "DEFAULT_MAX_GRAD_NORM",
    "DEFAULT_QUALITY_EPS",
    "DEFAULT_REPLAY_BATCH",
    "DEFAULT_ROUTER_OBSERVE_RATE",
    "DEFAULT_ROUTER_WEIGHT",
    "DEFAULT_STAGE_A2_BUDGET_S",
    "DEFAULT_STAGE_A2_MAX_STEPS",
    "DEFAULT_STAGE_A2_QUALITY_PATIENCE",
    "DEFAULT_STAGE_A2_TARGET_COS",
    "DEVICE_AUTO",
    "DEFAULT_THINK_WEIGHT",
    "DELTA_GATE_COS_ENV",
    "DISTILL_BALANCE_ENV",
    "DISTILL_MODES",
    "DISTILL_MODE_AUTO",
    "DISTILL_MODE_ENV",
    "DISTILL_MODE_OFF",
    "DISTILL_MODE_REQUIRE",
    "EMPTY_BASELINE_FILENAME",
    "EMPTY_BASELINE_STABLE_COS",
    "FORK_POLICY_ENV",
    "GENERALISATION_GATE_ENV",
    "BG_REGRESSION_GUARD_ENV",
    "CLOSED_FORM_LOO_CEILING_ENV",
    "GRADUATION_POOLED_GATE_ENV",
    "GRADUATION_REL_MSE_GATE_ENV",
    "BG_DIVERGENCE_LOSS_RATIO_ENV",
    "BG_DIVERGENCE_GRAD_RATIO_ENV",
    "FORK_DEMOTE_DELTA_FLOOR_ENV",
    "FORK_DEMOTE_REL_MSE_CEILING_ENV",
    "STAGE_A1_WARMUP_STEPS_ENV",
    "STAGE_A1_DIVERGENCE_STREAK_ENV",
    "DIRECT_REQUIRES_SLOT_MATCH_ENV",
    "GRADUATION_MODE_ANYTIME",
    "GRADUATION_MODE_ENV",
    "GRADUATION_MODE_THRESHOLD",
    "GRADUATION_MODES",
    "JOIN_TIMEOUT_S",
    "LLM_BASE_URL_ENV",
    "LLM_MODEL_ENV",
    "JitGuard",
    "JitSynthesisConfig",
    "JitSynthesisError",
    "JitSynthesisSession",
    "PROGRESS_PREFIX",
    "PROMOTE_MODE_EMPTY",
    "PROMOTE_MODE_ENV",
    "PROMOTE_MODE_RESTORE",
    "PROMOTE_MODES",
    "MODE_BOOTSTRAP",
    "MODE_DIRECT",
    "MODE_EVOLVE",
    "PHASE_A_BUDGET_GIB",
    "PHASE_B_BUDGET_GIB",
    "R_STATE_FILENAME",
    "RECIPE_LOSS_EXPLOSION_ABS",
    "RECIPE_LOSS_EXPLOSION_RATIO",
    "REPLAY_STATE_FILENAME",
    "STAGE_ABORTED",
    "STAGE_FINISHED",
    "STAGE_NEW",
    "STAGE_PRE_DONE",
    "STAGE_PRE_RUNNING",
    "STAGE_RENDERED",
    "STATE_DIR_ENV",
    "STRATEGIES",
    "STRATEGY_BACKGROUND",
    "STRATEGY_INLINE",
    "STRATEGY_SILENT_MATURATION",
    "ScenePair",
    "TEACHER_BACKENDS",
    "TEACHER_AUTO",
    "TEACHER_CLIP_DUAL",
    "TEACHER_CLIP_L",
    "TEACHER_OPEN_CLIP_G",
    "TEACHER_SAMPLE_MIN_ENV",
    "TEACHER_SDXL_CKPT",
    "TEACHER_SYNTHETIC",
    "TIME_BUDGET_S_ENV",
    "UNCOND_EMPTY_BASELINE_ENV",
    "USE_DEFAULT_ENCODER_ENV",
    "ExternalClipTeacher",
    "SyntheticCondTeacher",
    "align_pair",
    "bridge_carries_an_answer",
    "build_teacher",
    "clip_distill_loss",
    "clip_grads_",
    "closed_form_generalisation",
    "count_clip_tensors",
    "cuda_mem_mib",
    "delta_gate_verdict",
    "graduation_quality_verdict",
    "chunk_divergence_verdict",
    "probe_supersedes",
    "estimate_bg_vram_mib",
    "feature_block_bounds",
    "blend_for_turn",
    "non_finite_parameters",
    "normalize_hidden",
    "norm_preserving_blend",
    "normalize_blend_curve",
    "prompt_hash",
    "router_distill_loss",
    "row_form",
    "sequence_embedding",
    "sequence_shapes",
    "synthetic_tap",
    "resolve_device",
    "turn_blend_target",
    "unit_rms",
    "walk_improving",
    "teacher_blend_for",
    "think_distill_loss",
    "WARM_FORK_MIN_SIM",
]
