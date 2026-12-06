# xmoe_rw

A cross-model, self-evolving MoE engine built on **random-access read/write VRAM**.

Inference VRAM has always been treated as read-only: weights stream in once and
never change again.  `xmoe_rw` makes the hot weight regions writable at byte
granularity, with generation counters and commit boundaries, so the engine can
keep rewriting the *interface* between its anchor model and everything else —
while serving.  The anchor stays frozen; the interface evolves.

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
comfy_nodes/xmoe_rw_node/        ComfyUI custom node (works without ComfyUI installed)
docs/architecture.md             full design, data flow, phase gates
tests/                           420 offline tests (CPU only)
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
```

Pin the GPU deliberately: query `nvidia-smi` for the intended card's index first and
export `CUDA_DEVICE_ORDER=PCI_BUS_ID` plus `CUDA_VISIBLE_DEVICES=<that index>`,
because PyTorch device numbering does not always match `nvidia-smi` order.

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
The first real image is one command away in the next stopped-service window; see
`docs/architecture.md` sections 8, 14, 16 and 17.
