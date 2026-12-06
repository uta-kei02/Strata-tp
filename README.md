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
  cli.py             inspect-sdxl / inspect-gguf / inspect-safetensors / inspect-iflora / doctor
experiments/comfy_bridge/
  simulate_firing_promotion.py   firing -> JFL->J3->J2 promotion -> 5070 mode transitions demo
  extract_teacher.py             anchor hidden states + teacher conditioning into one replay cache
  train_stage_a.py               Stage A distillation into a single interface file
comfy_nodes/xmoe_rw_node/        ComfyUI custom node (works without ComfyUI installed)
docs/architecture.md             full design, data flow, phase gates
tests/                           255 offline tests (CPU only)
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
```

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

Status: Phase 1 (offline skeleton) complete, plus the pre-Phase-2 design
update (L2 protection lines, the zero-stall rule, the re-training-free fusion
compressor, the licence-based J1 contest, the seed/asset split).  See
`docs/architecture.md` for the Phase 2 / Phase 3 Go–No-Go criteria.
