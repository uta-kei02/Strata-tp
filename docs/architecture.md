# xmoe_rw — Architecture

## 0. The premise: inference VRAM used to be read-only

Conventional MoE inference treats weights as immutable.  Weights are streamed in
once, `cudaMemcpy`'d into a reservation, and from that moment the GPU memory is a
ROM: nothing written back, nothing re-placed, nothing learned while serving.

`xmoe_rw` inverts that.  Every hot weight region lives in a **random-access
read/write arena** that can be patched at byte granularity, at any moment, with a
generation counter that makes readers and writers agree on which revision they
saw.  Because the placement itself is writable, the set of experts and guest
modules that are *resident* is a runtime decision that the engine keeps editing
under load — and the edits come from the engine's own experience.  That is what
"self-evolving" means here: not retraining the anchor, but continuously
re-writing the interface layer that connects the anchor to everything else.

```
   read-only VRAM            read/write VRAM (this project)
   ----------------          ---------------------------------
   weights = ROM             weights = random-access memory
   placement = install time  placement = per-step decision
   adaptation = offline      adaptation = online, in the idle slice
   forget = retrain          forget = replay-mixed in-place patch
```

## 1. Roles

| Role | Hardware in the reference build | Job |
| --- | --- | --- |
| Anchor (J1) | Qwen-family LLM, the language backbone | Runs the conversation; keeps all of its own language experts resident. |
| J2 coprocessor | RTX 5070 (~95 % idle during ordinary chat) | Hosts the RW arena for guest fragments + background self-evolution + direct rendering. |
| J3 | system RAM | Trial slot for modules that earned a hit but have not earned VRAM yet. |
| JFL | NVMe SSD warehouse | Every cross-family candidate: other MoE experts, Dense FFNs, CLIP-free SDXL cores. |

The anchor is never demoted.  Cross-model guests are capped at J2 (licence
ceiling), so the anchor's own stack can never be polluted by a borrowed module.

## 2. Firing-coupled promotion ("fished up")

Promotion is not driven by a static config file.  It is driven by *which anchor
experts actually fire* while the user talks.

```
  user prompt
      |
      v
  Qwen anchor  --fires-->  [(layer, expert_id, router_weight), ...]
      |                         |
      |                         v
      |                 CoactivationIndex  (IDF-weighted sparse W_assoc)
      |                         |
      |        hit score per guest candidate (gpt-oss expert / Dense FFN / SDXL core)
      |                         v
      +--> LeagueManager  -->  PROMOTE_JFL_TO_J3 | PROMOTE_J3_TO_J2 |
                               PROMOTE_JFL_TO_J2 | DEMOTE_TO_J3 | EVICT_TO_JFL
                                     |
                                     v
                               TieredArena (J3 RAM / J2 RW-VRAM)
```

Concrete rules, as implemented in `src/xmoe_rw/coactivation.py` and
`src/xmoe_rw/league.py`:

- **IDF weighting.**  An anchor key that fires for many guests carries less
  evidence per hit than a rare key: `idf = log((N+1)/(df+1)) + 1`.  Generic
  firing does not promote anything; specific co-firing does.
- **Natural decay** of `7/8` per league tick on every non-J1 score.
- **`T_J3` (default 1.0)** — ordinary promotion `JFL -> J3`.
- **`T_J2` (default 4.0)** — both the `J3 -> J2` bar and the **one-shot jump**
  bar: a candidate that instantly scores past `T_J2` skips the trial tier
  entirely (`PROMOTE_JFL_TO_J2`).
- **Contribution bonus** (`+contribution_gain`, default 1.5) when a resident
  guest actually improved a round, association gain (`+assoc_gain`, default 1.0).
- **Promotion protection** (`protect_ticks`) and **demotion afterglow**
  (`cooldown_ticks`, `reheat_margin`, `demote_floor_ratio`): a module that just
  moved cannot oscillate back on the very next tick — this is the anti-pinball
  mechanism.
- **Licence ceiling.**  Anchor-family entries may reach J1; any cross-model guest
  is capped at J2 and a request above the ceiling raises `LicenseError`.
- **Reward feedback.**  `CoactivationIndex.reinforce(fired_anchors, guest_id,
  reward)` strengthens the links that paid off and *decays the whiffs*, so the
  associative table itself evolves in the same loop as the weights.

## 3. Random-access RW arena (`src/xmoe_rw/rw_arena.py`)

`RwArena` = byte-addressable pool + buddy allocator + slot records.

- `alloc_slot` / `write_slot` / `patch_weights(offset, data)` / `read_slot` /
  `evict_slot` — random read *and* random write into fixed slots.
- **Generation counter per slot.**  A write stages a revision; `commit` flips it
  visible and bumps the generation.  `read_committed` returns `(bytes, gen)`, and
  a patch that passes `expect_gen` against a stale generation raises
  `StaleGenerationError`.  Readers therefore never observe a half-written weight.
- **`abort`** discards a staged revision so an in-flight evolution step can be
  thrown away without corrupting the live weights.
- **Buddy allocator** (power-of-two orders) plus `assert_no_fragmentation()`:
  long-lived slots cannot shred the arena into unusable holes.
- **Write budget.**  A per-window byte budget (`WriteBudget.charge`) caps how much
  may be written per scheduling window; over-budget requests raise
  `BudgetExceededError` instead of silently thrashing the device.  This is what
  keeps "learn while serving" from becoming "destroy the serving path".
- **`TieredArena`** wraps two arenas: `ram` (J3) and `vram` (J2), with
  `admit_j3` / `promote_to_j2` / `demote_to_j3` / `evict_to_jfl`, `location()`
  and `generation()`.  Promotion is atomic — the payload is placed in the target
  tier before the source tier is released — so a J2 capacity shortfall cannot
  lose a slot.
- Backends are swappable.  Phase 1 runs `ByteArrayBackend` and
  `TorchTensorBackend` on CPU; Phase 2/3 plug a pinned-host / device-VRAM
  backend into the same `ArenaBackend` interface without touching a caller.

## 4. RTX 5070 J2 coprocessor: three modes (`src/xmoe_rw/scheduler.py`)

```
            +---------------------------+
   idle --> | CO_EVOLVE_IDLE            |  background evolution inside the idle
            | (idle_share default 0.95) |  slice, charged against the J2 write budget
            +---------------------------+
                     |  guest fragment fished up
                     v
            +---------------------------+
            | CROSS_MOE_EXEC            |  run a guest MoE / Dense FFN slice
            +---------------------------+
                     |  a rendering request arrives
                     v
            +---------------------------+
            | DIRECT_MULTIMODAL_GEN     |  render on J2 *without* evicting any
            | (highest priority)        |  anchor language expert; return at once
            +---------------------------+
```

- Priority order is `DIRECT_MULTIMODAL_GEN` > `CROSS_MOE_EXEC` >
  `CO_EVOLVE_IDLE`; evolution is best-effort and always yields.
- **`anchor_pinned_bytes`** is reserved first and no job may expand into it.  The
  125 B anchor's language experts stay put while the 5070 draws a picture — the
  picture is the interruption, not the model swap.
- Preemption happens only on step boundaries, so a weight payload is never read
  mid-write.
- Evolution jobs are additionally throttled by `idle_step_bytes` so background
  learning can never eat the whole idle slice.

## 5. Single-file bidirectional interface-LoRA (`src/xmoe_rw/interface_lora.py`)

The unit of progress the engine produces, consumes and rewrites is **exactly one
`.safetensors` file**.  Sidecar `.json` files are forbidden: an interface that
drifts out of sync with its own metadata is not an interface.

```
if_lora.safetensors
├── __metadata__  format_version, anchor_family, anchor_dim, guest_family,
│                 guest_kind, guest_dim, lora_rank, bridge_kind,
│                 evolution_step, compat_hash
├── anchor_lora.*   A matrix / B matrix (B == 0 at init)   -> interferes with Qwen
├── bridge.*        P, Q, alpha (alpha == 0 at init), Perceiver latents for
│                   the SDXL conditioning variant
├── guest_lora.*    A / B (B == 0 at init)                  -> interferes with the guest
└── coactivation.*  W_assoc rows / cols, IDF vector, vocab index
```

- **Zero-init guarantee.**  With `B = 0` and `alpha = 0`, both the anchor path and
  the guest path are the exact identity: output delta `0.0` on *both* sides.  A
  freshly created interface can be mounted into a live system with no behavioural
  risk, and evolution starts from a measured baseline instead of a guess.
- **Three-way co-adaptation.**  `anchor_lora`, `bridge` and `guest_lora` all
  receive gradients in the same online update, so neither side has to be
  retrained alone: the anchor learns to *ask* the guest, the guest learns to
  *answer*, and the bridge learns the space between.
- **`compat_hash`** is derived from the compatibility fields; `load(...,
  expect=...)` refuses a mismatched pair before any tensor is read, which is what
  the ComfyUI guard uses to fail a wrong `model x if_lora` combination instantly.
- **`procrustes_initialize`** gives the bridge a non-random start: a
  Kabsch/Procrustes or ridge-least-squares fit between sampled anchor features
  and guest features, so the first step is already roughly aligned.  It never
  breaks the zero-init gate.
- **Bridge variants.**  `ZeroInitCrossBridge` (generic `D_anchor <-> D_guest`
  residual for text MoE / Dense FFN) and `SdxlCondBridge` (variable-length anchor
  hidden states -> SDXL `prompt_embeds [B, 77, 2048]` + `pooled [B, 1280]` via a
  Perceiver cross-attention plus an upstream residual deformation block).

## 6. Self-evolution loop (`src/xmoe_rw/evolution.py`)

```
 inference round
      |
      +-- reward signal (entropy improvement / task correctness / user rating)
      |            |
      |            v
      |     ExperienceReplay.mix(fresh, ratio)   <- SSD-persisted past samples
      |            |                                 (catastrophic forgetting control)
      |            v
      |     SelfEvolutionTrainer.train_step
      |        - patch bridge (P, Q, alpha) in place  -> arena generation++
      |        - patch anchor_lora / guest_lora       -> arena generation++
      |        - reinforce_firing() -> W_assoc evolves with the weights
      |            |
      v            v
 ConfidenceGate  <-- final single .safetensors (evolution_step++)
```

- **`ConfidenceGate`** measures the distance from the current prompt embedding to
  the nearest registered one.  Far = *first sight* → look for a teacher and
  learn; near = *known* → drive the interface directly.  The threshold
  (`calibrated_tau`) is derived from the registered distribution, not hand-tuned.
- **`ExperienceReplay`** stores samples as `.safetensors` (`save` / `load`) and
  mixes old with new each step, which is the difference between "adapting" and
  "overwriting what the system already knew".
- Every evolution step ends by writing **one** file, so the file *is* the
  checkpoint, the ABI and the audit trail.

## 7. SSD random-access extractors (`src/xmoe_rw/loaders/`)

The JFL warehouse is only useful if a guest can be materialised without reading
the whole file.

- **`gguf_slice.py`** parses GGUF magic/version/KV metadata/tensor index only,
  then resolves `(layer, expert_id)` to byte ranges and `pread`s exactly those
  bytes.  `PATTERN_TABLE` covers packed MoE, per-expert and shared-FFN naming for
  the `qwen` (`blk.N.ffn_*_exps.weight`, `blk.N.ffn.<e>.<proj>.weight`) and
  `gpt_oss` (`model.layers.N.mlp.experts.<proj>_proj.weight`,
  `...experts.<e>.<proj>.weight`, `...mlp.shared.<proj>_proj.weight`) families.
- **`safetensors_slice.py`** the same idea for HF checkpoints: index the header,
  then extract one layer's FFN / one expert slice (optionally along one axis) —
  no full-model load, and no `torch.load` of an unrelated 30 GB blob.
- **`sdxl_core.py`** reads the safetensors header, classifies every tensor into
  `unet / vae / clip_l / clip_open_clip / other`, and reports the byte totals.
  CLIP-L and OpenCLIP-bigG are dropped **100 %** (a name that merely *smells*
  like a text encoder is also cut), so the JFL part is the rendering core alone.
  `inspect_sdxl_checkpoint` additionally returns an fp16-resident + activation
  VRAM estimate against a `budget_gib` (default 9.0 GiB, i.e. a 5070 with the
  desktop attached), and `SdxlCoreSlot` refuses to `load_slice` a CLIP tensor.

## 8. Phase roadmap and Go / No-Go gates

### Phase 1 — offline skeleton (this commit)
Control plane and tensor plane implemented; everything runs on CPU with synthetic
tensors; no CUDA, no model body loaded; headers and byte ranges only.

**Go when:** all four suites pass; the interface file round-trips bit-for-bit
including `W_assoc`; zero-init delta is exactly 0.0 on both sides; the JFL
extractors provably read only the requested byte ranges; one evolution pass
lowers loss while advancing arena generations.  *(Measured: 136 tests OK.)*

**No-Go signals:** a promotion path that can write into anchor-pinned bytes; a
single-file writer that emits sidecars; loss that improves only by unfreezing the
anchor.

### Phase 2 — two real model families, real alignment, real draw
1. Distill `SdxlCondBridge` from real Qwen hidden states against the real
   Illustrious teacher (`--anchor-backend qwen --teacher-backend clip
   --allow-model-load`), then draw with CLIP completely absent.
2. In parallel, align one Dense FFN / one `gpt-oss` expert into a Qwen layer and
   show a task-metric gain that disappears when `alpha` is pinned to 0.

**Go when:** (a) CLIP-free draw produces recognisable output conditioned on the
anchor's hidden state alone; (b) enabling the interface improves a task metric
versus the anchor alone and the delta vanishes with `alpha = 0`; (c) a resident
J2 slot survives a full conversation without a page fault; (d) `--check`-style
pre-flight reports show no VRAM overrun.

**No-Go signals:** drawing only works while CLIP is still loaded; the gain only
appears when the anchor is fine-tuned (then it is not an interface); arena
writes visible in the decode latency budget.

### Phase 3 — real NVMe + real RW-VRAM + online evolution
Random reads from the JFL warehouse on demand, J2 resident on the 5070,
`SelfEvolutionTrainer` running in the idle slice, ComfyUI node in production use.

**Go when:** NVMe random-read latency per expert stays inside the decode budget;
promotion/eviction is stable over hours (no pinball, no leak); the interface
file measurably improves across sessions and remains reload-compatible.

**No-Go signals:** SSD random reads dominate token latency; the league thrashes;
evolution degrades previously good prompts (replay mixing insufficient).

## 9. Entry points

```
python -m xmoe_rw.cli inspect-sdxl       --checkpoint "$JFL_SUBMODEL_PATH" --json
python -m xmoe_rw.cli inspect-gguf      --checkpoint "$JFL_ANCHOR_GGUF" --layer 10 --expert 3 --read
python -m xmoe_rw.cli inspect-safetensors --checkpoint "$JFL_GUEST_SAFETENSORS" --layer 0
python -m xmoe_rw.cli inspect-iflora    --checkpoint "$JFL_IF_LORA"
python -m xmoe_rw.cli doctor

python experiments/comfy_bridge/simulate_firing_promotion.py --json
python experiments/comfy_bridge/extract_teacher.py --out cache.safetensors --dry-run --json
python experiments/comfy_bridge/train_stage_a.py --cache cache.safetensors --out-dir if --align --json
```

Every model path arrives as a CLI argument or an environment variable; the
repository never stores a local path.
