"""The two reading guides the self-written files are taught with.

Both loops -- :mod:`xmoe_rw.adapter_synth` (an inference adapter for an unknown
checkpoint) and :mod:`xmoe_rw.distill_synth` (a partial-optimisation lesson for
a fork) -- ask a running model to write python from a portrait alone.  The
portrait says what the tensors are called and how big they are; it does not say
what the architecture is.  What a small vessel needs, then, is not the answer
but the *method*: how a shape is read, and which reading is a trap.

These guides are prose, not policy.  They are spliced into the prompt only, so
:func:`xmoe_rw.distill_synth.recipe_fingerprint` and
:func:`xmoe_rw.adapter_synth.checkpoint_fingerprint` stay exactly as they were
-- editing a sentence here re-teaches, it does not re-key a cache.

Two rules hold every line here:

* **Nothing is named.**  No architecture, no family, no endpoint constant, no
  dimension of any particular checkpoint.  A guide that quotes the answer has
  stopped teaching and started cheating: the model then copies the number in
  instead of reading it out of the portrait, and the next checkpoint is blind
  again.
* **Nothing is wasted.**  The vessel that reads this may be small, and its
  thinking budget is shared with the file it must write.  Each guide is a
  handful of plain sentences, so the prompt leaves the window to the answer.
"""

from __future__ import annotations

__all__ = ["ADAPTER_READING_GUIDE", "DISTILL_READING_GUIDE"]

#: How the portrait of a checkpoint is turned into a working adapter.
ADAPTER_READING_GUIDE = """\
How to read a portrait -- general rules, no architecture named, no constant given:
- A 4-D conv weight is [out_ch, in_ch, kH, kW]. kH and kW (1, 3, ...) are kernel
  spans: they say how far a filter reaches, and are NEVER a spatial factor.
- Read in_channels from shape[1] of the backbone's first input conv or proj.
- Read a spatial downsample factor as 2 ** num_down_stages: count the stages the
  autoencoder prefix halves (or doubles) resolution across. A kernel span is not
  a stage count, so a factor that is not a whole power of two is a misread.
- Read the conditioning width from what the cross-attention consumes: the width
  a to_k / to_v projection maps in from is the context width. A pooled or other
  auxiliary conditioning projection gives the pooled width.
- A cumulative diffusion table is one running product over every index of
  total_timesteps: never a single (1 - beta) per step, never a short run padded
  out to length at the end.
- The decoder wants unscaled latents: divide by a factor between zero and one,
  never multiply by it.
- Where the portrait truly cannot settle a choice, take the plainest reading
  that keeps every shape consistent, and note it in one short comment.
- Keep the file compact: 60-120 lines, the contract hooks only, no unused helper
  and no comment that repeats the line above it.
"""

#: How the snapshot of a fork and a target is turned into a distillation lesson.
DISTILL_READING_GUIDE = """\
How to read a snapshot -- no architecture named, no constant given:
- Compare the RMS of what the fork sees (h_pre / h_post) with the RMS of what it
  must answer (cond / pooled), and make the loss scale-aware: relative squared
  error plus cosine plus an RMS match. On a wide gap a raw squared error is
  dominated by scale, so its gradient explodes or flatlines.
- Never cut the autograd graph inside compute_distill_loss: no .detach() and no
  .item() before the returned scalar loss exists.
- Size the plan from the page, not from habit: a per-surface lr multiplier and a
  max_grad_norm keep a fresh bridge from diverging, and one optimizer carried
  across chunks converges where a new one restarts.
- Keep init_bridge_from_pair minimal: an empty dict is a complete answer, a real
  alignment at most ten lines.
- init_bridge_from_pair needs no named_parameters() walk of the bank: {} answers it.
- The whole file is 80-140 lines: the contract functions and nothing else.
"""
