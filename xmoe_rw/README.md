# xmoe_rw

A cross-model, self-evolving MoE engine built on **random-access read/write VRAM**.

Inference VRAM has always been treated as read-only: weights stream in once and
never change again.  `xmoe_rw` makes the hot weight regions writable at byte
granularity, with generation counters and commit boundaries, so the engine can
keep rewriting the *interface* between its anchor model and everything else —
while serving.  The anchor stays frozen; the interface evolves.

**Inside Strata-tp this package is a bundled component, not a second clone.**  It rides in the
Strata-tp monorepo under `xmoe_rw/` by `git subtree`, and `terminal/serve` drives it over one NDJSON
pipe - the HTTP server never imports `torch`, and a machine without this directory simply stops
offering the Read-Write backend.  The vessel side of the story (the L2 lease, the chapter cycle, the
progressive re-draw walk and its WebUI toggle) lives one level up in
[`../README.md`](../README.md); everything below is the engine's own contract.

- **Anchor:** a Qwen-family LLM (language, long context, Japanese).
- **Guests:** fragments of other models — `gpt-oss` MoE experts, Dense FFNs, a
  CLIP-free SDXL/Illustrious rendering core — pulled from an NVMe warehouse (JFL)
  on demand.
- **Trigger:** whatever the anchor actually fires.  An IDF-weighted associative
  table propagates those firings into hit scores for guests, and the league
  promotes the winners into RAM (J3) and into the 5070's RW-VRAM (J2).
- **Output:** exactly one `.safetensors` file per interface — anchor-side LoRA +
  bridge + guest-side LoRA + associative weights + compatibility metadata.
  No sidecars, ever.
- **Zero stall:** nothing on the SSD warehouse path may ever block a token.
  Promotion out of JFL is an asynchronous queue, background learning runs in the
  idle gap between turns, and only a big generative core may borrow the whole
  card for a moment.
- **The vessel is replaceable.**  A seed core is pure data; what it grew
  (ingested models, naturalised slots, the interface file, firing locality) is a
  separate portable asset, so many independently evolved seeds can share one code
  path.

ComfyUI / image generation is not the goal; it is Experiment #1 — a visible,
cheap way to prove the RW-VRAM + firing-promotion + single-file interface
mechanism before pointing it at `Qwen x gpt-oss`.

## Layout

```
src/xmoe_rw/
  coactivation.py    firing events, IDF-weighted W_assoc, reward reinforcement
  league.py          J1 / J2 / J3 / JFL tiers, decay, promotion, afterglow, licence-based J1 contest
  rw_arena.py        random-access byte arena, generations, commit/abort, write budget
  scheduler.py       RTX 5070 J2 coprocessor: 3 modes, resident workspace cap, zero-stall guard
  compressor.py      re-training-free fold of a guest expert (+IF) into an anchor-format expert
  interface_lora.py  single-file bidirectional interface-LoRA, zero-init, Procrustes seeding
  evolution.py       experience replay, confidence gate, online self-evolution trainer
  slot_abi.py        CrossModelSlot ABI, source families, slot kinds, layer maps
  seed_profile.py    seed cores (the vessel) vs. personal evolution state (the grown asset)
  loaders/           SSD random-read extractors: gguf_slice, safetensors_slice, sdxl_core
  loaders/sdxl_runtime.py  header-driven real-core loader, fp32-master Adam, boundary commits
  cli.py             inspect-sdxl / inspect-gguf / inspect-safetensors / inspect-iflora / doctor
  audit.py           read-only SSD warehouse forensics (safetensors header, gguf index)
  l4_policy.py       one L4 page table: original-file refs, clean drop, unified demand-load
  cold_clone_rw.py   writable clones of cold MoE slots: RW delta, router bias, one file
  jit_replay.py      remembered drawing scenes -> bootstrap / evolve / direct_clip_free
  jit_synthesis.py   distil while the LLM thinks, then draw with no CLIP tensor resident
  workers/jit_image_worker.py  bidirectional NDJSON worker, one process per drawing turn
  sampler.py         Euler / Euler-ancestral multistep sampler with CFG, seeded generators
  png_io.py          dependency-light PNG writer for generated frames
  llm_client.py      OpenAI-compatible text-side client (chat completions only)
  simulate_firing_promotion.py   firing -> JFL->J3->J2 promotion -> 5070 mode transitions demo
  extract_teacher.py             anchor hidden states + teacher conditioning into one replay cache
  train_stage_a.py               Stage A distillation into a single interface file
  verify_illustrious_unit.py         real core on the aux GPU while production keeps serving
  verify_illustrious_integration.py  full CLIP-free UNet + VAE coupling, stopped-service window
  audit_ssd_index.py             whole-warehouse index audit for safetensors + gguf targets
  verify_rw_pipeline.py          audit -> zero diff -> RW writes -> reload -> rollback
  generate_e2e_image.py          text -> conditioning -> multistep denoise -> PNG
  l2_tier_cli.py                 shared L2 lease + block-streaming flags for those two CLIs
comfy_nodes/xmoe_rw_node/        ComfyUI custom node (works without ComfyUI installed)
docs/architecture.md             full design, data flow, phase gates
tests/                           570 offline tests (CPU only)
```

## Requirements

Python >= 3.11.  The control plane (arena, league, coactivation, scheduler,
loaders, CLI) is pure standard library.  The tensor plane needs `torch` and, for
checkpoint work, `safetensors`.  Phase 1 tests run on CPU only — no CUDA device
is touched, and no model body is ever loaded (checkpoints are read as headers and
byte ranges only).

Paths are always passed in, never stored in the repository:

| Input | How |
| --- | --- |
| SDXL / Illustrious core | `--checkpoint` or `JFL_SUBMODEL_PATH` |
| anchor GGUF | `--checkpoint` or `JFL_ANCHOR_GGUF` |
| guest safetensors | `--checkpoint` or `JFL_GUEST_SAFETENSORS` |
| interface file | `--checkpoint` or `JFL_IF_LORA` |

`torch` with a CUDA build is needed only by the Phase 2 verification CLIs; the VAE
loader uses `diffusers` when asked to fill an `AutoencoderKL` and needs nothing
otherwise (the UNet is rebuilt from its own header, because this checkpoint is not
a stock SDXL UNet).

## Tests

```
python -m unittest discover -s tests -p 'test_*.py'
```

All temporary files are created under a scratch directory and removed on exit.

## Quick tour

```
# what is inside an SDXL checkpoint once CLIP is cut away, and does it fit the 5070?
python -m xmoe_rw.cli inspect-sdxl --checkpoint "$JFL_SUBMODEL_PATH" --json

# which bytes would one MoE expert cost, and read exactly them
python -m xmoe_rw.cli inspect-gguf --checkpoint "$JFL_ANCHOR_GGUF" --layer 10 --expert 3 --read

# watch firings fish guests up through the league and drive the 5070 scheduler
python experiments/comfy_bridge/simulate_firing_promotion.py

# Stage A: distill the conditioning bridge, emit ONE interface file
python experiments/comfy_bridge/extract_teacher.py --out cache.safetensors --json
python experiments/comfy_bridge/train_stage_a.py --cache cache.safetensors --out-dir if --align --json
python -m xmoe_rw.cli inspect-iflora --checkpoint if/if_lora.safetensors

# Phase 2a, production still running: stream-verify the real core, train a few real
# cross-attention blocks on the auxiliary GPU, decode one tiny VAE latent -- the
# free-VRAM gate refuses before any weight is loaded if the card is too tight
python experiments/comfy_bridge/verify_illustrious_unit.py --device cuda --cleanup

# Phase 2b, production stopped: one full CLIP-free UNet timestep + one VAE forward
python experiments/comfy_bridge/verify_illustrious_integration.py --dry-run   # CPU, no CUDA query
# resident core dtype defaults to auto: bfloat16 where the driver supports it, because
# a frozen fp16 UNet forward is finite but its backward is not (65504 ceiling)
python experiments/comfy_bridge/verify_illustrious_integration.py --allow-full-gpu --dtype auto

# Commit 7: audit the whole SSD warehouse (headers only, no load, no GPU), then prove
# the self-rewrite end to end, then draw -- sentence -> conditioning -> 20 steps -> PNG
python experiments/comfy_bridge/audit_ssd_index.py \
    --checkpoint "$JFL_SUBMODEL_PATH" --extra-models "$JFL_ANCHOR_GGUF" --json-out audit.json
python experiments/comfy_bridge/verify_rw_pipeline.py --dry-run --json-out rw.json
python experiments/comfy_bridge/generate_e2e_image.py --dry-run --json-out draw.json
# real draw (production stopped, 5070 free >= 8000 MiB): the text side is plain HTTP,
# so it may point at the other card while the image side keeps the 5070
STRATA_LLM_URL=http://127.0.0.1:8002 python experiments/comfy_bridge/generate_e2e_image.py \
    --allow-full-gpu --device cuda --dtype auto --cond-mode bridge_rw \
    --checkpoint "$JFL_SUBMODEL_PATH" --iface "$JFL_IF_LORA" --steps 20 \
    --out-dir logs/e2e --json-out logs/e2e/report.json

# Commit 8: free the 5070's L2 banks into L3 while the LLM keeps serving (L1 + L3),
# draw out of a sliding block window, and let passed blocks vanish instead of being
# parked in RAM -- they come back by reading their own bytes out of the original file
python experiments/comfy_bridge/verify_rw_pipeline.py --dry-run \
    --l2-demote partial --l4-clean-drop --block-streaming --json-out rw_tier.json
python experiments/comfy_bridge/generate_e2e_image.py --dry-run \
    --l2-demote full --l4-clean-drop --block-streaming --json-out draw_tier.json

# Commit 16: the model-level path -- no text tool call.  A cold MoE slot grows an RW
# twin that is trained *while the LLM is still writing the scene*, then the draw runs
# after CLIP is released and reads zero CLIP tensors.  One process per turn, NDJSON
# over stdin / stdout, so the vessel can steer it mid-think or abort it on draw:false.
python -m xmoe_rw.workers.jit_image_worker --print-config --request turn.json
python -m xmoe_rw.workers.jit_image_worker --request turn.json           # one shot
python -m xmoe_rw.workers.jit_image_worker --ndjson --idle-exit-s 120    # think-steered
# the same three entry points are installed as `xmoe-jit-image ...` once the package
# is pip-installed; from a checkout, `python -m` above needs no install
# turn.json carries the taps as file paths (hidden_pre_path / h_post_path, and a
# [T, N] prefill sequence is normal); the protocol table is section 19 of
# docs/architecture.md
```

Pin the GPU deliberately: query `nvidia-smi` for the intended card's index first and
export `CUDA_DEVICE_ORDER=PCI_BUS_ID` plus `CUDA_VISIBLE_DEVICES=<that index>`,
because PyTorch device numbering does not always match `nvidia-smi` order.

## Progressive re-render (the walk the vessel asks for)

Off by default, and off is every byte of the previous behaviour.  With `progressive_rerender` the
chapter cycle stops treating one graduation as the end of learning: each chapter ships at its own
deadline **from the expert alone** (`teacher_blend 0.0`, CLIP never loaded), the distillation keeps
running under the next chapter, and every chapter already drawn is drawn again from the same fork on
the newest weights - `rev1` after one chapter, `rev2` after two, `rev3` after three, `rev4` after
four, then `final` after the extra teaching that follows the last chapter.  A complete story is
**18 frames: 4 untouched originals plus 14 revisions**.

- Six keys, three faces (config `images.xmoe_rw_*` / env `XMOE_RW_*` / a request's `image_options`),
  each with its own default: `progressive_rerender` (false), `post_chapter_continue` (on exactly when
  the walk is on), `final_target_score` (0.90), `post_chapter_budget_s` (180.0),
  `post_chapter_max_steps` (800), `post_chapter_rel_mse_ceiling` (0.25).
- Two commands the vessel may call, and neither closes the turn: `rerender_chapters` draws one frame
  per remembered scene into its own `out_png` and answers `{revision, images[], progressive}`;
  `post_chapter_evolve` teaches on the accumulated scenes until the four cosines and the relative cond
  error clear the bar (or the seconds / step cap runs out) and answers
  `{ran, steps, before, after, final_target_reached, rolled_back, reason}`.
- One fork and one expert-seat list, pinned for the whole story: `progressive_pin.json` carries the
  pair, and the request's slot names are re-aimed onto the pinned seats before a single slot is
  resolved - the 19:41 box lost chapters two to four to exactly that mismatch
  (`ColdCloneError: slot L0/E86 is not cloned by this bank`).  A re-draw never calls `_persist`, so
  revisiting a scene cannot corrupt the weights the next chapter trains on.
- The scenes a re-draw needs are booked, not held in RAM: each turn's prefill tap is archived into
  `progressive_taps/`, so chapter four can re-draw chapter one without the vessel keeping a single
  activation alive.
- Measured on CPU (no CUDA device, no API key): `tests/test_progressive_rerender_continuous_walk`
  11 OK and `tests/test_progressive_pin_slot_rewrite` 11 OK, the 17-module related suite 264 OK in
  213.242 s, and the walking story's own log closed at `frames total = 18` with every re-draw at
  `teacher_blend 0.0` on one fork.

## The rules that make it safe

- **Zero-init.**  A new interface changes nothing: `B = 0`, `alpha = 0`, output
  delta exactly `0.0` on both the anchor and the guest side.
- **Anchor bytes are pinned.**  No guest, and no background evolution job, may
  expand into the anchor's resident region.
- **Write budget.**  Background learning is metered per window; over budget means
  refusal, not a thrash.
- **Commit boundaries.**  Readers see a generation, never a half-written patch.
- **L2 protection lines.**  Resident guests share one small workspace cap, decode
  outranks background learning, and a micro-step budget bounds every idle job.
- **Merit, not origin.**  A cross-model guest starts unlicensed; once the
  compressor has folded it into anchor format it earns a J1 licence and may bump a
  colder naturalised expert out of its seat.  Generative cores stay on J2 by kind.
- **One file.**  Any artifact that cannot be described by one `.safetensors` file
  and its `__metadata__` is not a valid interface.
- **L4 is the original, never a backup.**  An immutable block that leaves L2 or L3
  is erased outright (clean drop: zero disk bytes, zero stash) and comes back by
  reading its own byte range out of the `.safetensors` / `.gguf` it came from.  Only
  RW deltas are sticky: they stay in L3 and must flush to the one interface file, so
  no anonymous swap and no spill file is ever written.
- **One card, two tenants.**  Rendering blocks share the 5070's banks with the LLM's
  L2 experts, and may *never* enter L1 -- the cap is structural (`max_tier`), not a
  tie-break -- while a wave-scored, fast-decaying boost keeps only the block under
  execution and its small lookahead resident.
- **The anchor is never the thing being trained.**  A cold MoE slot is *cloned* and
  the clone's delta is what learns (`alpha` starts at `0`, so an untouched turn draws
  exactly what the vessel used to draw).  One turn writes back exactly two files --
  `cold_clone.safetensors` and `jit_replay.safetensors` -- through temp + `os.replace`,
  and an aborted turn writes nothing at all.
- **CLIP-free is earned, never assumed.**  A blend curve hands the drawing over to the
  RW slots turn by turn, but a quality gate holds the floor: a finish step that does
  not beat the best accepted `eval_cos` / `eval_cos_pooled` is rewound, and a turn
  whose cosine is still weak is raised *above* the curve instead of shipping a weaker
  picture.  `teacher_blend = 0.0` with `clip_loaded = false` therefore happens only
  once the clone measurably matches the teacher it stopped reading.

Status: Phase 1 (offline skeleton) complete, plus the pre-Phase-2 design update
(L2 protection lines, the zero-stall rule, the re-training-free fusion compressor,
the licence-based J1 contest, the seed/asset split).  Phase 2a: the real Illustrious
core streams, rebuilds structurally, lives on the auxiliary GPU and trains through
boundary-committed writes without disturbing a running service.

Phase 2b is **measured and passing on the real card** (`--dtype auto` ->
`torch.bfloat16`, one stopped-service run): the coupling micro-update lowers the loss
from `0.580` to `0.276` with `accepted_writes = 2`, `clipped_writes = 10` and
**`refused_writes = 0`**; finite non-zero gradients reach all three interface regions
(`anchor_lora` peak 2.29, `bridge` 7041.13, `guest_lora` 46.99); the ON output leaves
the OFF output by a controlled max-abs offset of `14.68`; and the run-wide peak stays
at **6,159.5 MiB allocated / 6,174.0 MiB reserved**, inside the 9.0 GiB budget, with a
clean VAE decode (`ok = true`).

Commit 7 adds the read-only SSD warehouse audit, the end-to-end RW pass-through
verification, and the `8002`-coupled text -> PNG pipeline (`generate_e2e_image.py`).

Commit 8 unifies the cold tier: every managed block now carries an `L4SourceRef`
into its original file, eviction is a clean drop (`disk_write_bytes = 0`) and firing
is a demand-load from that same original, whether the block is a base-vessel GGUF
expert or an SDXL UNet block.  On top of it sit the sliding-window block streaming
(`--block-streaming` / `--window-mib`), the two-tenant L2 scoring with a structural
L1 ban for rendering blocks, and `L2DemoteLease`, which steps the co-processor card
down to L3 and always brings it back -- even if the draw raised.  Measured offline:
`clean_drops = 510`, `l3_stash_moves = 0`, `l4_disk_write_bytes = 0`,
`l1_intrusions = 0`, `within_window = true`, 482 tests OK.

Commit 16 adds the model-level synthesis path: remembered drawing scenes decide
`bootstrap` / `evolve` / `direct_clip_free`, stage A-1 distils CLIP conditioning
**beside the LLM's think** and is cut off cleanly at a step boundary when the think
ends early, stage A-2 finishes on the settled scene and frees CLIP before the draw,
and stage B renders with the checkpoint's 587 CLIP tensors left unread
(`clip_tensors_read_in_stage_b = 0`), blended back toward the teacher only while the
distill cosine is still weak.  Measured offline: `loss 2.44182 -> 0.26957`
(`loss_drop_pct 88.96`), `eval_cos 0.8763` -> `teacher_blend 0.0286`,
`overlapped_with_think = true`, `refused_non_finite_grads = 0`, **570 tests OK**.

Commit 20 makes that handover survive the real card.  `device` now defaults to `auto`
-- `cuda` with `bf16` when the driver answers, and a 10 GiB-class UNet is never
silently unpacked as fp32 on the host again -- and the teacher may be the CLIP pair
that already lives inside the checkpoint being drawn from: `clip_l` and OpenCLIP-bigG
are read out of that same `.safetensors` (`teacher = "auto"`, falling back to the
synthetic teacher only when the file carries no usable pair), and stage A unloads the
teacher before stage B opens the UNet.  A per-turn blend curve
(`0.50 / 0.20 / 0.10 / 0.05 / 0.02 / 0.00`) hands the sixth drawing to the RW slots
alone, while a quality floor outranks the curve and a wall-clock budget
(`stage_a2_budget_s = 45.0`, target `eval_cos 0.90`, `replay_batch = 4`) bounds the
finish -- so CLIP-free is reached by measurement, not by calendar.  Two-sided RMS
normalisation plus a target-RMS-relative MSE keeps the vessel's own taps (`h_pre`
`std 1.1` clipped to `[-13, +10]`, `h_post` swinging `[-108, +108]`) from flipping
sign: measured offline on that distribution `eval_cos 0.7416` /
`eval_cos_pooled 0.9424` in 8 steps (loss `4.0 -> 1.150`) and `0.7615` / `0.9985` in
40 (`4.0 -> 0.736`), with `refused_non_finite_grads = 0` and
`refused_quality_regression = 3`, **618 tests OK**.

The first real image is one command away in the next stopped-service window; see
`docs/architecture.md` sections 8, 14, 16, 17, 18 and 19.
