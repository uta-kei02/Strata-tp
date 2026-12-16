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
- **Licence ceiling.**  A cross-model guest sits at J2 unless it has been fused
  into the anchor's own expert format and granted a J1 licence (section 11);
  `SlotKind.ITERATIVE_GEN` cores stay J2-only.  A request beyond the licence
  raises `LicenseError`.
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

Landed before Phase 2 (sections 9-13, still CPU only: no CUDA, no model body,
byte accounting and synthetic tensors): the L2 protection lines plus the
zero-stall queue, the re-training-free fusion compressor, the licence-based
J2 -> J1 contest, and the seed / asset split.  *(Measured: 255 tests OK.)*

**No-Go signals:** a promotion path that can write into anchor-pinned bytes; a
single-file writer that emits sidecars; loss that improves only by unfreezing the
anchor.

### Phase 2 — two real model families, real alignment, real draw

Landed first, still without a draw loop (section 14): the real Illustrious core
is now provably streamable, rebuildable, resident and trainable on the
auxiliary GPU while production keeps serving.  *(Measured: 279 tests OK, one
live-service GPU run inside a 600 MiB reserved budget.)*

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

## 9. L2 protection lines and zero-stall (`src/xmoe_rw/scheduler.py`)

Normal token speed is the thing being defended: an L1 miss must never turn into
a token stall because the coprocessor is busy evolving itself.  Four explicit
protection lines make that a property of the scheduler instead of a hope.

- **`resident_workspace_cap_bytes`** (default 1.5 GiB) — the resident workspace
  inside J2 for compressed cross-model text parts plus the single
  `.safetensors` IF-LoRA.  `reserve_workspace()` / `release_workspace()` keep
  the books, `free_bytes()` subtracts the reservation, and
  `headroom_for(CROSS_MOE_EXEC)` is clamped by the *remaining* workspace rather
  than by raw free VRAM, so a resident tenant cannot squeeze the decode frame.
- **`decode_priority_guard`** — `l2_dec` inference owns the card.  While a
  decode window is open (`begin_decode()` / `decode_window()`), `step()` drops
  `EVOLVE` candidates (note `decode_priority_guard`, counter `evolve_defers`),
  so self-evolution and compression only run in a **turn-idle gap** or inside a
  **microstep budget** of `microstep_budget_ms` (default 2.0 ms), which
  `evolve_microstep()` refuses to exceed.
- **`exclusive_multimodal_swap`** — only a heavy `ITERATIVE_GEN` payload (a
  ~4.9 GiB SDXL-class core, threshold `gen_exclusive_threshold_bytes`) may take
  J2 exclusively: the scheduler evicts the resident workspace for the duration
  of the job (note `workspace_swapped_out:<bytes>`, then
  `workspace_restored:<bytes>` on `complete()`).  Time-sharing, not migration.
- **Zero-stall queue** — a JFL (SSD) read never sits on the token critical
  path.  `request_async_promotion()` enqueues, `drain_promotions(max_bytes,
  max_items)` spends only the idle allowance, and a *synchronous* wait for a
  promotion raises `ZeroStallViolationError`.  `note_critical_read()` is the
  same guard seen from the reader: only `source="J2"` may block, a blocking JFL
  read is refused (counter `zero_stall_refusals`).

## 10. Re-training-free fusion of a guest into the anchor (`src/xmoe_rw/compressor.py`)

A guest that wins a J1 seat must stop being a guest: it has to speak the
anchor's own expert format.  `FusedExpertCompressor` folds the interface into
the weights at the instant of promotion, with no gradient step at all.

```
  separated (guest space)                    fused (anchor format)
  y = Q . alpha . FFN_guest(P . x)     ==>   y = FFN_fused(x)

  W'_gate = (W_gate + dW_gate) . P            [d_ff_anchor, d_anchor]
  W'_up   = (W_up   + dW_up  ) . P            [d_ff_anchor, d_anchor]
  W'_down = (alpha . Q) . (W_down + dW_down)  [d_anchor, d_ff_anchor]
```

- `dW_*` come from the `guest_lora` region (`LowRankDelta` -> `GuestDeltaSet`)
  and `P` / `Q` / `alpha` from the `bridge` region (`BridgeAbsorption`) of the
  *same* single interface file, so the promotion input is one `.safetensors`
  plus the two guest weight slices.
- **Exactness.**  For `d_ff <= d_ff_anchor` the fold is algebraically exact; the
  suite proves separated-vs-fused agreement at `atol=1e-5` (measured ~1e-15 in
  float64), with and without a `guest_lora` delta.
- **Channel pruning.**  When `d_ff > d_ff_anchor`, the compressor keeps the top
  `d_ff_anchor` channels by importance -- measured for free while the guest is
  still a J3 trial: `NeuronImportance.record()` accumulates mean |activation|
  per channel, `topk()` picks the survivors, and the statistics ship as
  `importance.*` tensors.  A prune request with no statistics raises
  `ImportanceError` instead of silently truncating.
- **Identity survives compression:** `alpha == 0` fuses to an all-zero expert,
  so an untrained bridge still changes nothing (section 5).
- `FusionReport` records `exact`, `pruned`, `dropped_channels`, byte and
  workspace accounting (`WorkspaceBudgetError` when the fold does not fit) and
  `j1_eligible`, which is the trigger for the licence of section 11.

## 11. J2 -> J1: a licence, not a ceiling (`src/xmoe_rw/league.py`)

The Phase 1 rule "every cross-model guest is permanently capped at J2" was a
safety placeholder.  The real rule is meritocratic:

- The compressor grants the capability, `grant_j1_license()` grants the seat
  (`j1_licensed=True`); a licence requested for a module that is not in anchor
  format is refused.
- `SlotKind.ITERATIVE_GEN` (image / video generation cores) stays **J2-only**:
  it never fits an L1 expert slot, and `grant_j1_license()` raises
  `LicenseError`.
- `MOE_EXPERT` / `DENSE_FFN` licensed entrants compete for real.  Once a J2
  battle score beats the weakest J1 incumbent by `j1_swap_margin`, the
  controller emits the pair `PROMOTE_J2_TO_J1` / `DEMOTE_J1_TO_J2` -- a
  swap-out of a cooled native expert, not an unconditional addition.
- The anchor backbone never leaves J1 and never decays; demoting an unlicensed
  resident raises `LicenseError`.
- J1 capacity comes from the seed profile (`capacity_j1` <- `l1_slots`), so the
  number of contested seats is a property of the vessel, not of the controller.

## 12. The vessel and the acquired mind (`src/xmoe_rw/seed_profile.py`)

Nothing in the control plane hard-codes "Qwen".  The hardware vessel and the
intelligence grown on top of it are separate objects:

| object | meaning | changes when |
| --- | --- | --- |
| `SeedCoreProfile` | the vessel: hidden / layer / expert counts, FFN slot width, L1 seats, J2 resident cap, J3 bytes, accepted guest kinds, promotion thresholds | the base model is swapped (125 B -> 6 B) |
| `PersonalEvolutionState` | what the user grew: ingested-model history, naturalized (fused) slots, the single IF-LoRA reference and digest, effective total knowledge parameters, L1 hit-locality metrics | every evolution step |

Two pure-data profiles prove that one code path serves both:

- `qwen_125b_anchor` -- hidden 5120, 48 layers, 64 experts, FFN 1408, 4 L1
  seats, about 73 B anchor parameters.
- `active_6b_ja_cs_seed` -- hidden 3584, 28 layers, 128 experts, FFN 768, 8 L1
  seats, about 32 B anchor parameters, tighter thresholds (`T_J3 0.8`,
  `T_J2 3.2`, `T_J1 5.0`).

`profile.league_config()` and `profile.scheduler_config()` feed the *same*
controller classes, so swapping the seed is a `from_dict()` round-trip rather
than a fork.  `effective_knowledge_params()` adds anchor parameters to the
ingested and naturalized guest parameters -- the "total knowledge" figure grows
with every successful cross-model graft even while the vessel stays fixed.
`hit_locality_metrics()` reports Gini and top-k concentration over anchor
firing: a sharper distribution means the personal interface is specialising
instead of smearing.

`CoactivationIndex` carries the matching growth hook: normalised semantic keys
(`set_guest_key()` / `key_neighbors()`, serialised as `coactivation.key_dim`
and `coactivation.key_vectors` inside the same single file) let an unseen guest
be scouted by *meaning*, before any firing history exists -- the light seam
towards an open-ended `+infinity` candidate population.

## 13. Later phase: automatic scouting catalogue from the HDD (regional league)

Planned and **not implemented in this commit** (no code, no test).  JFL is
NVMe: a hot warehouse whose random-read latency sits on the promotion path.
The HDD shelf holds the whole model archive -- hundreds of checkpoints too cold
to register as guests one at a time -- and becomes a *regional league* beneath
JFL:

- A background cataloguer walks the HDD tree and reads **headers only**
  (safetensors JSON header / GGUF tensor index), emitting one row per candidate:
  family, slot kind, hidden / FFN dims, dtype, tensor count, byte size, tag
  guesses.
- Each row gets one cheap, normalised semantic key (section 12) computed once
  from tags plus header statistics.
- `key_neighbors()` pre-scouts from that catalogue; only the top few candidates
  are copied up into JFL on demand, after which ordinary firing-coupled
  promotion takes over unchanged.
- Nothing above JFL changes: promotion, licensing, fusion and evolution stay as
  specified in sections 2, 10 and 11.

Landing point: Experiment #2 (`Qwen x gpt-oss` / Dense FFN cross-wiring), where
the candidate population stops being hand-curated.

## 14. Phase 2a / 2b: the real core, inside a live-service budget (`src/xmoe_rw/loaders/sdxl_runtime.py`)

Phase 2a answers one question only: *can the real rendering core be read, rebuilt,
resided on the auxiliary GPU and micro-trained while the production service keeps
serving?*  No image is drawn there -- drawing lives in Commit 7's
`generate_e2e_image.py` (section 17), which rides on the same runtime layer.

**The runtime loader layer.**  Everything is header-driven and streaming; the
4.9 GiB body is never held at once:

- `stream_verify_sdxl_core(path)` reads **one tensor at a time** through the
  safetensors mmap and checks shape / dtype / finiteness / byte totals against
  the `SdxlCoreSlot` index.  CLIP keys are dropped before the read, so
  `n_clip_read` is provably `0`.
- `derive_unet_spec(header)` + `LiteSdxlUnet` rebuild the UNet *from the header*
  and `structural_check_unet` proves the module state table equals the key table
  exactly.  `diffusers.UNet2DConditionModel` cannot do this for this checkpoint:
  the file is not a stock SDXL UNet (1680 keys, GEGLU feed-forward, no `qkv` bias,
  zero-conv `proj` stored as a 2-D `[d, d]` matrix, an extra dropout slot in
  `out_layers`, and per-level depths that do not follow the SDXL pattern).  The
  VAE, by contrast, maps 1:1 into `AutoencoderKL`.
- `load_sdxl_attn2_subset(path, max_blocks=N)` lifts a handful of real
  cross-attention blocks (`to_q/to_k/to_v/to_out.0`) into a trainable
  `Attn2Stack`; `load_sdxl_vae_only` / `load_sdxl_unet_only` do the same for the
  VAE and for the whole UNet (Phase 2b).
- `Fp32MasterWeights` + `guarded_adam_writes` are the RW-arena write path: Adam on
  fp32 masters while the resident weights stay fp16.

**Dtype policy (revised after Phase 2b).**  Trainable plane = fp32 masters, cast into
the resident core tensors **only at a commit boundary**; the coupling CLIs normalise the
trainable plane to fp32 regardless of the core (`verify_illustrious_unit.py:61`
`TRAIN_DTYPE`), so master weights and Adam state are never half precision.  What the
first version of this paragraph got wrong is the *frozen* half: the core's activations
**and its gradients** are computed in the core dtype, so an fp16 core back-propagates
through fp16 numbers, and fp32 Adam state only protects the step, not the chain rule.
The core dtype is therefore an explicit choice -- `--dtype {auto,bf16,fp16,fp32}` via
`resolve_core_dtype` -- where `auto` means `bfloat16` on a CUDA device that reports
`is_bf16_supported()` and `float16` otherwise; on CPU `auto` resolves to `float32`,
because the offline suite proves exactness at `atol=1e-5` and a CPU fp16 core would
change every one of those numbers.  `torch.cuda.is_bf16_supported()` is asked only for
a CUDA device, so `--dry-run` never touches the driver.

**Phase 2b post-mortem: 14 refused writes, reported as `bridge = 0.0`.**  The retry of
the coupling step cleared the memory gate (128x128 peak `reserved` 6,174.0 MiB, VAE ok)
but committed nothing: `write_attempts = 14`, `accepted_writes = 0`,
`rejected_scores = [nan] * 14`, unchanged from `lr = 5e-3` down to `1e-6`, with
`grad_report` showing `anchor_lora 0.0 / bridge 0.0 / guest_lora 169.674`.  Three
independent facts, each now pinned by a test:

* **The report itself lied.**  The per-area figure was folded with
  `max(row, float(grad.abs().max()))`, and `max(0.0, nan) == 0.0` -- a NaN compares as
  neither greater nor less, so it collapses into whatever it meets.  `bridge` was not
  gradient-starved, its gradients were NaN, and a NaN sitting behind `guest_lora`'s
  finite 169.674 hid exactly the same way.  `grad_report` now separates the two:
  `max_abs_grad` is a max over *finite* values only, and the non-finite facts are their
  own columns (`n_grad_params_non_finite`, `n_grad_elements_non_finite`,
  `n_update_params_non_finite`), with `non_finite_grads()` naming the parameters.
* **fp16 has the wrong exponent range for a backward pass.**  Forward stays finite --
  every norm upcasts internally, which is why `unet_output_finite` was `true` -- but the
  intermediate *gradient* of a frozen fp16 weight on this core does not fit in 65504.
  That NaN lodges in `moment_two` (`0.999*v + nan = nan`), the master and the resident
  tensor inherit it, and every later accept/reject score is NaN.  Learning rate is
  irrelevant because Adam normalises the magnitude away, which is exactly why `1e-6`
  changed nothing.  `bfloat16` costs the same 2 bytes per element (VRAM unchanged) with an
  fp32-width exponent, and the same run then trains: bf16 delivers finite non-zero
  gradients into all three areas and lowers the loss, while the fp16 twin underflows the
  same path to a hard `0.0`.  A toy chain (feed `1e-4`, seven x10 stages, `sum().backward()`)
  reproduces both failure directions: fp16 forward finite with gradient `inf`, bf16
  forward finite with gradient ~1e7, fp32 exactly `1e7`.
* **A zero-init gate is a legitimate zero gradient.**  `SdxlCondBridge` multiplies the
  conditioning delta by `alpha` (`interface_lora.py:269`) and both deformation blocks by a
  zero-init `up` behind a gate (`interface_lora.py:77`, `interface_lora.py:119`), so on the
  very first attempt only `bridge.alpha` and `guest_lora.up.weight` *can* receive gradient;
  `anchor_lora` joins once `alpha` has been committed.  Per-area numbers are maxima over
  attempts, so arrival still shows at area level -- a flat `0.0` at area level is a real
  defect, a flat `0.0` for one attempt is not.

**The write path refuses instead of poisoning.**  `guarded_adam_writes` inspects
`non_finite_grads()` immediately after `backward()`: on any non-finite gradient it skips
both the Adam step and the scoring forward, records the offending parameter names in
`grad_refusals`, and stops the loop.  `refused_writes` is part of the accounting, so
`write_attempts == accepted_writes + rolled_back_writes + refused_writes` holds even when
nothing was ever written, and no forward is paid for a write that never landed.  Before a
step, `clip_grads_(max_norm=1.0)` rescales the whole trainable plane by its global norm
in place -- the grad buffer keeps its arena address -- which turns a first-step 169.674
into a bounded move; a gradient already inside the limit is left byte-identical and a
non-finite one is left untouched rather than silently scaled.  `Fp32MasterWeights.step()`
repeats the check per parameter for callers outside the guarded loop.  Rollback already
mirrored all four state groups (`master`, `moment_one`, `moment_two`, `last_write`), which
the new tests re-prove: after a refused step the plane, both moments and the generation
counter are exactly the boundary, and the next finite gradient trains normally.

**Peak memory is counted across the whole run.**  `verify_illustrious_unit.py`'s
`release()` calls `torch.cuda.reset_peak_memory_stats()`, so a single read at the end of a
run reported only the post-VAE window (64.0 / 100.0 MiB) while the 6,174.0 MiB UNet peak
was measured and then dropped.  The integration CLI samples `step_peak()` after every
stage, accumulates them in `step_peaks`, and derives `max_allocated_mib` /
`max_reserved_mib` / `peak_mib` as the run-wide maximum -- the number
`within_budget` / `within_target` are judged on.

**Phase 2b measured on the real card -- pass.**  In a stopped-service window with
9,429 MiB free on the auxiliary GPU, one `--allow-full-gpu --dtype auto` run against
the real Illustrious core passed end to end (`exit_code = 0`, `ok = true`).  Facts, not
inference: `resolve_core_dtype` picked `torch.bfloat16`; the coupling micro-update moved
the loss `0.579945 -> 0.275725` with `accepted_writes = 2`, `clipped_writes = 10` and
**`refused_writes = 0`**; the peak-gradient table shows all three interface regions
alive and finite (`anchor_lora 2.29`, `bridge 7041.13`, `guest_lora 46.99`); the ON
output leaves the OFF output by a controlled max-abs offset of `14.68` where the initial
bit-identical offset was exactly `0.0`; and the run-wide peak stayed at
**6,159.5 MiB allocated / 6,174.0 MiB reserved**, inside the 9.0 GiB fatal budget and
inside the 7.0-7.5 GiB target, with the VAE stage clean.  The fp16 twin of this same
core is what produced the `NaN` loop above -- which is exactly why `auto` resolves to
`bfloat16` -- and lightweight proxy models (3B / 4B) were skipped as unnecessary.

**Every write is a boundary commit.**  A random-access write into live weights is
metered exactly like an arena commit: the write lands, the loss is re-scored, and a
write that did not lower it is rolled back to the previous boundary and retried at
half the rate (down to a floor, then the slot is skipped).  This is not defensive
decoration: with **real** checkpoint weights the same nominal rate behaves nothing
like it does on a synthetic fixture.  Measured on the real core, the first write at
`5e-3` scored 0.520 against a 0.0470 starting loss (an ~11x regression), and later
attempts at reduced rates still overshot 7 times before settling -- so an unguarded
write during serving would have moved a live block well away from its trained
optimum.  The same run, guarded: `5e-3 -> 3.9e-5`, 2 committed writes out of 9
attempts, 1 slot skipped at the floor, and a commit curve that never rises
(0.04702 -> 0.04633 -> 0.04560).

**The boundary itself must not cost VRAM.**  Kept per-tensor on the device, a
snapshot of the 30-tensor trainable plane (197.7 MiB of Adam state) cost that much
live VRAM in 150 allocator fragments and blew the budget on its own.  `snapshot()` therefore mirrors
each Adam state group as **one flat buffer in host RAM** (the J3 tier: exactly where
J2 is allowed to spill a rollback), and `step()` keeps every Adam intermediate in
an already-allocated buffer, so the write path allocates nothing at all.  Measured
peak `reserved` on the auxiliary GPU fell from 828 MiB to 454 MiB for the attention
step (536 MiB overall, budget 600 MiB); the price is one PCIe round trip (~20 ms)
per rejected write, which never sits on a token path.

**Activation memory, measured the hard way.**  The first *real* coupling attempt got
the whole 4.78 GiB UNet resident and then died inside `attn1` at a 64x64 latent: the
naive `softmax(q @ k.T * scale) @ v` materialised 671,088,640 B -- **640.00 MiB for a
single layer** (N=4096, 10 heads, fp32 upcast) -- with 7.60 GiB already allocated and
8.48 GiB reserved.  Three fixes, each proven offline on CPU:

* `LdmAttention` (and `Attn2Layer` through it) calls
  `F.scaled_dot_product_attention(q, k, v, scale=self.scale)`, so the score matrix is
  never materialised and a layer costs O(N) instead of O(N^2).  The fused kernel
  matches the textbook reference to ~1e-7 and still back-propagates into
  `to_q/to_k/to_v/to_out.0`; the test patches `torch.softmax` and `Tensor.__matmul__`
  so that they raise, which proves "never asked for" rather than "probably cheaper".
* Only the call that can be undone builds a graph.  The opening loss and every
  accept/reject probe of `guarded_adam_writes` run under `torch.no_grad()`, and the
  writing step releases its graph right after `backward()`.  On a full UNet a scored
  forward that *did* build a graph pinned several GiB of activations which
  `.item()` discarded a microsecond later -- the second half of that OOM.
* `LiteSdxlUnet` accepts `gradient_checkpointing` (`enable_gradient_checkpointing`
  too), and the coupling CLI runs with it **on**: while a graph is live each block is
  wrapped in non-reentrant `checkpoint`.  Recomputation is exact -- the output and the
  conditioning gradient come out bit-identical to the unwrapped run, silently, one
  wrap per block -- and under `torch.no_grad()` the flag is inert, so the OFF/ON
  comparison pays nothing for it.  The reported envelope for a 128x128 coupling step
  is 7.0-7.5 GiB of the 9.4 GiB free (`--peak-target-gib`, mirrored as
  `within_target`); `--budget-gib` stays the fatal limit.

**The two verification CLIs, and when to run them.**

| | `verify_illustrious_unit.py` | `verify_illustrious_integration.py` |
| --- | --- | --- |
| when | production **running** (`8010` live) | production **stopped** |
| gate | free VRAM >= `--min-free-mib 1400`, then refuses before loading | `--allow-full-gpu` required, free VRAM >= `--min-free-mib 8000` |
| budget | torch reserved <= `--max-reserved-mib 600` | <= 9.0 GiB is fatal; a 7.0-7.5 GiB target is reported as `within_target` |
| scope | stream-verify, 4 real `attn2` blocks + interface, VAE decode of one tiny latent | full CLIP-free UNet forward for one timestep + one VAE forward |
| CPU mode | `--device cpu` | `--dry-run` (synthetic core, and it issues no CUDA query at all) |

Both exit non-zero with an explicit safety message rather than loading anything,
which is what makes the 5070 usable as a background slot next to a live service.

**Header-invisible choices, and how each is settled.**  A tensor table cannot
carry these, so they are explicit and listed rather than silently baked in:

* **Attention head split -- settled by the SDXL rule.**  The header stores one
  fused `[d, d]` projection and no head count, so `resolve_head_layout` now
  splits every width that is a multiple of 64 at `head_dim = 64`: 320 -> 5 heads,
  **640 -> 10**, **1280 -> 20**.  The old fixed `heads = 8` was wrong for a real
  core (it made `head_dim` 80 / 160 and moved the softmax scale).  The same
  helper decides `attn1`, `attn2`, `load_sdxl_attn2_subset` and the full
  `load_sdxl_unet_only` rebuild, and an explicit `head_dim=` / `heads=` argument
  still overrides it; only the sub-64 widths of synthetic fixtures fall back.
* **`GEGLU` gate -- settled as the exact `erf` GELU.**  `approximate="none"`,
  matching the SDXL / diffusers reference; `tanh` stays opt-in per module.
* **Still assumptions:** `num_groups = 32` for every `GroupNorm` (metadata, and
  it divides 320 / 640 / 1280 exactly -- what every SDXL-family release uses), VAE
  `scaling_factor = 0.13025` (the SDXL constant, absent from the file), and
  `anchor_dim = 2048`, which in Phase 2a is a **placeholder** -- the anchor is not
  loaded yet, so the bridge input is a dummy hidden state.

## 15. Entry points

```
python -m xmoe_rw.cli inspect-sdxl       --checkpoint "$JFL_SUBMODEL_PATH" --json
python -m xmoe_rw.cli inspect-gguf      --checkpoint "$JFL_ANCHOR_GGUF" --layer 10 --expert 3 --read
python -m xmoe_rw.cli inspect-safetensors --checkpoint "$JFL_GUEST_SAFETENSORS" --layer 0
python -m xmoe_rw.cli inspect-iflora    --checkpoint "$JFL_IF_LORA"
python -m xmoe_rw.cli doctor

python experiments/comfy_bridge/simulate_firing_promotion.py --json
python experiments/comfy_bridge/extract_teacher.py --out cache.safetensors --dry-run --json
python experiments/comfy_bridge/train_stage_a.py --cache cache.safetensors --out-dir if --align --json

python experiments/comfy_bridge/verify_illustrious_unit.py --device cuda --cleanup
python experiments/comfy_bridge/verify_illustrious_integration.py --dry-run
python experiments/comfy_bridge/verify_illustrious_integration.py \
    --allow-full-gpu --device cuda --latent-side 128 --min-free-mib 8000 --dtype auto

python experiments/comfy_bridge/audit_ssd_index.py \
    --checkpoint "$JFL_SUBMODEL_PATH" --extra-models "$JFL_ANCHOR_GGUF" --json-out audit.json
python experiments/comfy_bridge/verify_rw_pipeline.py --dry-run --json-out rw.json
python experiments/comfy_bridge/generate_e2e_image.py --dry-run --json-out draw.json
python experiments/comfy_bridge/generate_e2e_image.py \
    --allow-full-gpu --device cuda --dtype auto --llm-url "$STRATA_LLM_URL" \
    --cond-mode bridge_rw --checkpoint "$JFL_SUBMODEL_PATH" --iface "$JFL_IF_LORA" \
    --steps 20 --out-dir logs/e2e --json-out logs/e2e/report.json

python experiments/comfy_bridge/l2_tier_cli.py --help
python experiments/comfy_bridge/verify_rw_pipeline.py --dry-run \
    --l2-demote partial --l4-clean-drop --block-streaming --json-out rw_tier.json
python experiments/comfy_bridge/generate_e2e_image.py --dry-run \
    --l2-demote full --l4-clean-drop --block-streaming --json-out draw_tier.json

# Commit 16, the model-level path (section 19): one drawing turn per process, driven
# by NDJSON on stdin / stdout so phase A trains beside the LLM think
python -m xmoe_rw.workers.jit_image_worker --print-config --request turn.json
python -m xmoe_rw.workers.jit_image_worker --request turn.json
python -m xmoe_rw.workers.jit_image_worker --ndjson --idle-exit-s 120
# installed packages expose the same worker as the `xmoe-jit-image` console script
# (`pyproject.toml`, `[project.scripts]`)
```

The tier flags come from `experiments/comfy_bridge/l2_tier_cli.py:68`
(`add_tier_args`), shared by the RW and drawing CLIs; every one of them defaults to
the pre-Commit-8 behaviour (section 18).

Every model path arrives as a CLI argument or an environment variable; the
repository never stores a local path.

The unit CLI keeps its fp16 resident core (validated on the real card in Phase 2a, on a
4-block `attn2` subset); the exponent range only bit the *full-UNet* coupling step, so
`--dtype` lives on the integration CLI.  Widening the unit path to `resolve_core_dtype`
is a follow-up, not part of Phase 2b.

**What the text side really exposes (`8002`).**  Read-only survey of the Strata host
server (`app/host/server/index.mjs`, not edited):

| Route | Where | Verdict |
| --- | --- | --- |
| `GET /v1/models` | `app/host/server/index.mjs:2835`, `:2840` | list of served model ids |
| `POST /v1/chat/completions` | `app/host/server/index.mjs:2836`, `:2845` | the only inference path; also `/v1/messages` (Anthropic shape) and `/v1/responses` |
| `POST /v1/responses` | `app/host/server/index.mjs:2836`, `:2838` | `501` / `503` when the native install lacks the capability |
| anything else | `app/host/server/index.mjs:2809`, `:2968` | `404 No route for METHOD PATH` |

* **There is no `/v1/embeddings` route and no hidden-state endpoint.**  The word
  `embeddings` appears in `app/host/server/inference.mjs:29` only as a class of
  non-chat models that must never be picked for a chat.  Confirmed live: `POST
  /v1/embeddings` returns `404 {"error":{"message":"not found"}}`, `GET /v1/models`
  returns `200`, `/health` returns `200`.  As of this survey the production `8010`
  listener is a `python3` process, and `8002` is not listening at all.
* **Consequence for the pipeline.**  The text side can only hand over *text* (prompt
  expansion / tag extraction through `chat completions`), never a vector.  So
  `llm_client.py` speaks chat-completions only, and `generate_e2e_image.py` treats the
  reply as conditioning *input text*, which the bridge turns into `prompt_embeds` +
  `pooled`.  A hidden-state tap on the anchor stays an Experiment #2 item, unverified here.

## 16. SSD warehouse audit (`src/xmoe_rw/audit.py`, `experiments/comfy_bridge/audit_ssd_index.py`)

Before anything is fished up from JFL, the warehouse itself is auditable -- read-only,
header / mmap only, no model body load, no GPU allocation.

* **`audit_safetensors_index(path)`.**  Parses the header JSON without the tensor
  library, then proves the physical contract: offset ascending, no overlap, no
  overhang past the data region, `data_end` consistent with the file size, dtype
  vocabulary legal, component split (UNet / VAE / CLIP-L / OpenCLIP-bigG / other),
  the SDXL core fingerprint (`1680` UNet + `248` VAE keys) and `n_clip_excluded`.
  `stream_finite_scan` optionally walks the mmap one tensor at a time (peak RAM = a
  single tensor) and reports NaN / Inf counts.
* **`audit_gguf_header(path)`.**  Reads magic, version, the KV metadata table and the
  tensor-info table only; it checks that every tensor's offset+len lies inside the
  file and that the alignment padding is respected, and lifts the architecture facts a
  cross-model slot needs first: `embedding_length`, `block_count`, `expert_count`
  (plus the quantisation histogram, so a `Q8_0` vs `F16` expert slot cost is known
  before any promotion is considered).
* **`audit_many(paths)`.**  Takes `--checkpoint` plus any number of `--extra-models`,
  de-duplicates, and emits one JSON document with per-target verdicts, `n_ok` /
  `n_failed`, and GiB totals (`total_gib`, `core_gib`, `clip_gib_excluded`).  A
  corrupted header, a truncated file, an out-of-range offset or an unknown dtype is a
  named `problems[]` entry, never an exception leaking out of the CLI.
* **The SDXL layout expectation is part of the verdict.**  A `--dry-run` audit of the
  synthetic fixtures therefore exits non-zero (measured: `n_ok = 1`, `n_failed = 1` with
  `UNet tensor count 230 != expected 1680` and `VAE tensor count 124 != expected 248`,
  exit code `5`); a fixture audit should pass `--no-expect-sdxl`, which returns exit
  code `0`.  This is a deliberate gate, not a false alarm: silently accepting a file
  whose core shape differs from Experiment #1's layout is how a wrong checkpoint would
  ever reach a draw.

This is the read-only half of "the SSD is a league": the promotion machinery consumes
exactly these facts (`estimate_vram_bytes`, family, dims) and nothing else.

## 17. RW pass-through and the first real drawing path (`verify_rw_pipeline.py`, `generate_e2e_image.py`)

**The pass-through (`src/xmoe_rw/rw_arena.py` + `loaders/sdxl_runtime.py` in one
story).**  `verify_rw_pipeline.py` runs the self-modification loop as a single
sequence, because each stage alone has already been tested -- what has never been
tested is the *handover* between them:

1. audit the checkpoint and the interface file (section 16 gates, both must pass);
2. prove the initial state is an exact identity (guest delta and anchor delta both
   `0.0`, bit-for-bit);
3. run `guarded_adam_writes` and require `loss` non-increasing, gradients finite in
   all three regions, `refused_writes == 0`, and
   `write_attempts == accepted + rolled_back + refused`;
4. write the artifact as **one** `iface.safetensors` (no sidecar) and re-read it;
5. rebuild a *clean* model and load that file into it, requiring the trained delta to
   survive byte-exactly (`guest_delta_max_abs > 0`, `W_assoc` included);
6. force a deliberately regressing update and check the rollback restores the boundary
   -- weights, both Adam moments and the generation counter.

Measured offline (`--dry-run`, CPU, fp32 core): all six stages report `ok`, and the
numbers are these --

* rw: `write_attempts = 4` = **4 accepted + 0 rolled back + 0 refused**, `skipped_slots
  = 0`, `grad_refusals = []`, every one of the 30 trainable parameters carrying a finite
  gradient in all three regions, loss `4.29e-09 -> 2.94e-09`, `loss_curve` length exactly
  `accepted_writes + 1`, arena `rw_version` advanced to 4.
* save: **one** file (`n_sidecars = 0`), 35 tensors across the four regions
  `anchor_lora` / `bridge` / `guest_lora` / `coactivation`, `compat_hash` written.
* reload into a *cleanly rebuilt* model: `unet_and_context_bit_identical = true` and
  `flat_vector_bit_identical = true` at `tolerance = 0.0`, while the trained delta is
  still visible (`guest_delta_max_abs = 8.2e-4`) -- i.e. the file round-trips and is not
  being served from the process that wrote it.
* regression: a forced damaging update (`damage_scale = 2.0`) changes the weights
  (max-abs `1.2e-3`), and the rollback restores boundary weights, boundary output and
  the generation counter exactly (`loop_plane_restored_exact = true`,
  `loss_after_restore == loss_before`).

**Drawing (`src/xmoe_rw/sampler.py`, `png_io.py`, `experiments/comfy_bridge/generate_e2e_image.py`).**
One command: text in, PNG out.

```
prompt --(+ --llm-url expansion)--> conditioning (two modes) --> multistep sampler
       --> real VAE decode --> PNG + JSON report
```

* `--cond-mode clip_baseline` drives the rebuilt core with the checkpoint's own
  conditioning (or a deterministic placeholder) to judge the *core + sampler + VAE*
  path on its own.  Note it is a CLIP **substitute**: the 587 CLIP tensors are never
  loaded, so this measures our rebuilt core, not reference-CLIP fidelity, which stays unverified.
* `--cond-mode bridge_rw` uses no CLIP at all: `SdxlCondBridge` turns anchor hidden
  states into `prompt_embeds [B, 77, 2048]` + `pooled [B, 1280]`, drawn twice from the
  same latent with the interface OFF and ON, so the RW effect is directly comparable.
* Sampler: `euler` / `euler_a`, CFG (`--cfg-scale`), `--steps` (default 20),
  `--width` / `--height`, `--seed`, `--dtype auto` (`bf16` on a CUDA card), everything
  under `torch.no_grad()`.  Each generator is now explicitly `manual_seed`-ed, which
  makes the run reproducible: the same `--seed` + same prompt in two separate processes
  produced **byte-identical** PNGs; a different seed changed them (max byte delta 255).
  Reproducibility holds because the placeholder conditioning is itself seeded from the
  prompt text (`generate_e2e_image.py:93` `text_seed`), so prompt is part of the seed
  contract.
* **Known placeholder, unverified.**  SDXL's `added_cond_kwargs` wants *pre-embedded*
  `text_embeds` (1280) and `time_ids` (1536): the six `Embedder(2 -> 256)` front-ends
  that turn raw `time_ids` into that vector do not live under `model.diffusion_model.*`
  in this checkpoint, so they are not part of the rebuilt core.  Until real CLIP-
  pooled / embedder vectors are supplied (teacher cache or a loaded text encoder), the
  CLI feeds a deterministic placeholder `time_ids`; the loop, shapes, finiteness and
  RW coupling are what this proves, photorealistic prompt-fidelity is not.
* Device separation: the text side is an HTTP client (it can point at the 2080 Ti box),
  the image side holds the 5070 and keeps the same hard guards as the coupling CLI
  (`--allow-full-gpu` required for a real run, `--min-free-mib 8000`, refusal before
  any load), and each stage releases before the next.

## 18. One L4 page table: clean drop on eviction, demand-load on firing (`src/xmoe_rw/l4_policy.py`)

L4 (the NVMe warehouse, JFL) is treated as **the original**, never as a backup
target.  Dropping a block to L4 therefore means *erasing* it, and firing a block
means *reading the original bytes back*.  The same mechanism serves the anchor's
own GGUF experts and a foreign `safetensors` part, which is what makes Experiment
#1 (SDXL) and Experiment #2 (`gpt-oss`) one code path.

* **`L4SourceRef` (`src/xmoe_rw/l4_policy.py:188`)** is the shared original
  descriptor every managed block carries: file path, `format` (`gguf` |
  `safetensors`), byte `offset` / `nbytes`, dtype / quantization, `role`, and
  `dirty`.  `as_dict` / `from_dict` round-trip it, and `redacted_path` prints it
  through the CLI knob so no local absolute path ever reaches a report.
* **`L4PageTable` (`src/xmoe_rw/l4_policy.py:412`)** maps `block_id -> refs`,
  tracks `tier`, `dirty`, `l3_resident`, load / drop counts and the byte
  arithmetic.  Two operations, and only two:
  * **`drop_to_l4` (`:567`) — Clean Drop.**  No stash copy is made: the caller's
    `release_callback` performs the real `cudaFree` / buffer release and reports
    the freed VRAM and RAM, and the table records `disk_write_bytes = 0`.  The
    bytes come back from the original on the next fire.
  * **`demand_read` / `fire` (`:512`, `:541`) — unified demand-load.**  One mmap
    handle per path (`MmapSource:260`), one `memoryview` per ref, straight into an
    L2 bank or L3; with the page cache still warm this is effectively RAM speed.
    Base-vessel expert returning after its bank was freed, and a foreign module
    named by an associative hit, take *the same* path.
* **`dirty` is the whole contract.**
  * `dirty = False` (immutable weights: anchor LLM experts, SDXL UNet / VAE
    blocks, any future foreign part) -> clean drop is mandatory and free.
  * `dirty = True` (RW deltas: `SdxlCondBridge`, the bidirectional LoRA regions)
    -> **clean drop is refused** (`CleanDropRefusedError:136`): the block stays
    resident in L3 and must go out through `flush_dirty` (`:623`), which accepts
    exactly one `.safetensors` target and runs the registered flush hook.
    `invariants` (`:649`) fails loudly on a dirty-but-not-resident block, on a
    dirty block with no flush hook, and on *any* spill-file write -- the last one
    being the mechanical guarantee that this engine never quietly invents an
    anonymous swap file.
* **No anonymous swap, no spill file.**  `l4_policy` writes nothing to disk
  except the single interface artifact.  There is no analogue of a
  "yield directory" here: the host-RAM pressure safety valve that a serving
  runtime needs (temporarily unlocking or file-backing its own tables) belongs to
  the engine that owns the resident LLM, not to this repository, and is measured
  separately.
* **Feeding the table from the audit (`src/xmoe_rw/audit.py` -> `l4_policy`).**
  `refs_from_safetensors_header:702` and `refs_from_gguf_header:743` build refs
  straight out of a header; `l4_refs_from_audit_report:777` takes the JSON that
  `experiments/comfy_bridge/audit_ssd_index.py` already emits (audited tensor
  index: name, offset, length, dtype, component) and converts it into
  `L4SourceRef` rows; `page_table_from_refs:804` assembles them into a table.  So
  the read-only warehouse audit of section 16 is literally the page-table
  supplier: audit -> page table -> demand-load, with no intermediate copy step.
* **The 5070 hosts two tenants at once (`src/xmoe_rw/league.py`).**
  `TierAffinity` (`:84`) gives every block `max_tier` / `allowed_tiers`; a
  rendering block (`role="vision_block"`, `VISION_ROLE:78`) is capped at `Tier.L2`
  by construction, so the J1 promotion review scores it `-inf` no matter how hot
  it is.  Inside L2 the shared banks are allocated by
  `WaveScoredL2Policy` (`:752`): `score_l2(b, t) = ema_heat + beta_active *
  wave_boost(cursor window) - gamma * size_penalty`, where the boost exists only
  for the running block and its small lookahead, dies instantly behind the cursor,
  and where rendering blocks decay on a much shorter half-life
  (`vision_half_life` 1.0 vs `llm_half_life` 12.0) so the LLM's own L2 experts
  reclaim the banks as soon as the pass ends.
* **Block streaming on the real core (`src/xmoe_rw/loaders/sdxl_runtime.py`).**
  `VisionBlockDescriptor:2749` / `vision_block_descriptors:2861` split the UNet
  into run-ordered blocks with their byte sizes and `max_tier = L2`;
  `enable_block_streaming:3341` (method `:930`) then keeps only the running block
  plus `--prefetch` upcoming ones inside `--window-mib`, retiring passed blocks
  either into L3 or, with `--l4-clean-drop`, straight out of memory.
* **Found and fixed while wiring this up:** `block_id_for_key` (`sdxl_runtime.py:2836`)
  resolved `middle_block` names by the *second* number in the tensor name.  A
  middle block has no group, so that number belongs to the tensor inside it:
  `middle_block.1` / `.2` ended up with **zero** source refs (and `middle_block.0`
  collected every foreign key beside it), which made those three blocks
  un-clean-droppable.  It now takes the first number, and a dry-run streaming pass
  went from `l3_stash_moves = 75` to **`0`** -- every passed block, including the
  three middle ones, is released outright.
* **Measured offline** (CPU, `--dry-run --l2-demote full --l4-clean-drop
  --block-streaming`): `drop_mode = l4_clean_drop`, `clean_drops = 510`,
  **`l3_stash_moves = 0`**, `demand_loads = 453` / `demand_load_bytes = 5,222,040`,
  **`l4_disk_write_bytes = 0`**, `l4_spill_file_writes = 0`,
  `l4_invariants_ok = true`, `l1_intrusions = 0`, `violations = []`,
  `inference_peak_bytes = 371,840` inside `window_bytes = 370,176`
  (`within_window = true`).  The transient `peak_resident_bytes = 574,448` is
  larger than the window by design: admission happens one step before the retire,
  and the window check is a steady-state check (`sdxl_runtime.py:3199`).

**Lease against the serving engine (`src/xmoe_rw/llm_client.py`).**
`l2_status:418` reads the co-processor tier, and `L2DemoteLease:582` is a context
manager that steps the LLM's L2 down to L3 (`partial` / `full`, defaults 4000 /
8000 MiB free, `DEFAULT_TARGET_FREE_MIB:413`), proves the LLM still answers while
demoted, and on exit -- normal, exception, `KeyboardInterrupt` or `SIGTERM` --
releases PyTorch's memory *first* and then promotes, retrying up to
`promote_attempts` (default 3).  The CLIs expose it through
`experiments/comfy_bridge/l2_tier_cli.py`: `--l2-demote {off,partial,full}`,
`--target-free-mib`, `--no-pf-bypass`, `--promote-attempts`,
`--lease-chat-prompt`, `--block-streaming` / `--window-mib` / `--prefetch`,
`--l4-clean-drop`; every flag defaults to the pre-Commit-8 behaviour, so an
untouched run is bit-for-bit the old run.

The HDD auto-scout that would *populate* more of this page table from the regional
league stays an Experiment #2-and-later item (section 13).

## 19. Growing the picture into the model: JIT self-evolution, then a draw with no CLIP

(`src/xmoe_rw/cold_clone_rw.py`, `src/xmoe_rw/jit_replay.py`,
`src/xmoe_rw/jit_synthesis.py`, `src/xmoe_rw/workers/jit_image_worker.py`)

Sections 17 and 18 draw *from text*.  This section is the model-level path: the
vessel's own hidden state becomes the conditioning, and the weights that turn it
into conditioning are trained **in the same turn, while the LLM is still
thinking**.  Three stages, so one RTX 5070 with ~8 GiB free after a Strata
`l2_demote` holds CLIP *or* the UNet, never both.

* **Cold clones, never the anchor (`cold_clone_rw.py`).**  The IQ3_S body of the
  base vessel stays read-only forever.  What this bank owns is a virtual clone of
  each rarely-firing slot (`(layer, expert_id)`), and each clone holds three
  trainable parts: `AnchorRwAdapter` (`:284`, low-rank residual
  `h~ = h_pre + alpha * up(down(h_pre))`, `up` zero-init and `alpha` starting at
  `0`, so an untrained clone is the **strict identity** -- proven by
  `initial_identity:631`, not asserted), `RouterBiasAdapter` (`:343`, one
  normalised semantic key per clone and a cosine bias, because a real router
  never sees a clone), and a per-clone `SdxlCondBridge` inside a
  `BidirectionalInterfaceLoRA` (section 5) that resamples the whole corrected
  sequence into `prompt_embeds [B, 77, 2048]` + `pooled [B, 1280]`.  One whole
  bank is `save:762` -> exactly one `cold_clone.safetensors`, temp then
  `os.replace`; a half-precision plane rides out as `float32` plus a dtype tag
  (bf16 -> f32 is exact) and comes back as the tagged dtype (`load:804`).
* **The tap is a sequence, not a vector.**  A prefill booster hands over the
  token column, so `normalize_hidden:106` accepts `[N]`, `[1, N]`, `[T, N]` and
  `[B, T, N]`, always normalising to `[B, T, N]` and handing **all** of `T` to
  the bridge (its latent queries do the `T -> 77` resample); only the router key
  and the replay nearest neighbour pool (`sequence_embedding:157`, mean or
  attention-weighted, L2-normalised).  `anchor_dim` defaults to 2560 but is never
  assumed (`DEFAULT_ANCHOR_DIM:67`), and the layout the caller actually sent
  survives into the report (`sequence_shapes:187` re-labelled by arrival,
  `jit_synthesis.py:2356`).
* **Three modes, decided before anything loads (`jit_replay.py`).**  One memory
  is `(h_pre, h_post, c_CLIP, p_CLIP, prompt_hash, cold_ids)` (`JitExperience:72`)
  in a fixed-capacity ring, persisted as one `jit_replay.safetensors`
  (`save:384`, temp -> `os.replace`).  `decide:297` reads `nearest:287`:
  `bootstrap` (empty buffer -- train hard, 120 steps, plus the caller's seed
  prompts), `evolve` (`nearest_sim < 0.92` -- this turn mixed with 16..32
  remembered ones, 32 steps), `direct_clip_free` (a known scene *and* the last
  distill cosine at or above `0.88` -- **stage A is skipped whole, 0 s, CLIP is
  never opened**, and the render is 100 % RW conditioning).
* **Stage A-1 runs beside the think (`jit_synthesis.py:1821`).**  The worker
  starts it the moment `h_pre` exists; it trains on the user instruction plus
  replay (bootstrap seeds on the first turn) in a background thread and re-checks
  the cancel / `h_post`-arrived event at every step boundary, so a think that
  finishes early cuts it off cleanly mid-loop (`notes: stage A-1 cut short at step
  5 of 12`, measured).  `pre_running:1902` is what the worker's watcher polls, so
  stdin keeps answering `status` / `abort` while training holds the card.
* **Stage A-2 finishes and hands the card back (`finish_evolve:1984`).**  The
  settled `h_post` and the final prompt get a light finishing pass (16 steps)
  under `clip_distill_loss:265` (MSE + cosine on both `c` and `p`) and
  `think_distill_loss:303` (reproduce the post-think reading of the scene from
  the pre-think tap), with `router_distill_loss:1349` opening the served clone's
  gate and leaving the others shut (one-hot BCE, not softmax -- "no clone fires"
  is a legal answer).  CLIP is then released **immediately**
  (`_release_teacher:1917`: `del` + `gc.collect()` + `empty_cache`), the RW state
  and the ring are persisted (`_persist:2059`), and the distill quality is
  recorded.  `abort:2107` does the same release for a turn the vessel decided
  against (`draw: false`), writing nothing back.
* **Stage B draws without CLIP (`render:2172`).**  Only the CLIP-free UNet loader
  (`loaders/sdxl_runtime.py`, name-driven: `classify_component(name) == "unet"`,
  so the checkpoint's 587 CLIP tensors are never read) plus the VAE and the guest
  LoRA are loaded, and `sampler.py` denoises from the
  clone's own conditioning (`bank.condition`, `:2224`) -- the session hands stage B
  no teacher at all, which is why `clip_tensors_read_in_stage_b` (`:2289`) is `0`
  and why `clip_tensors_read` (`:1925`, frozen when the teacher is released) stays a
  phase-A-only count.  `count_clip_tensors:935` reports how many CLIP tensors the
  checkpoint holds in the first place, so the "read none of them" claim is auditable
  rather than hopeful.
* **The decay curve, and the floor that outranks it.**  `teacher_blend_for:340`
  still maps a cosine onto a CLIP share -- `0.0` at or above `blend_high` (0.88),
  `1.0` below `blend_low` (0.75), linear in between -- but the share stage B asks
  for is now aimed per drawing: `DEFAULT_BLEND_CURVE` (`:117`) plans
  `0.50 / 0.20 / 0.10 / 0.05 / 0.02 / 0.00` for draws 1..6+ (`turn_blend_target:419`)
  and `blend_for_turn:436` lifts it back up whenever the measured conditioning
  cannot carry the drop.  The floor is the **weaker** of `eval_cos` and
  `eval_cos_pooled`, because stage B feeds the UNet both of them, and the whole
  decision travels in the report (`blend_gate`: `curve_target`, `quality_floor`,
  `governing_cos`, `raised_by_quality_gate`) so "never worse than CLIP" is
  auditable rather than hopeful.  A `direct_clip_free` turn short-circuits the
  curve at `0.0` -- but only while the gate below still vouches for it.
* **The difference from nothing is the lesson.**  On the box two chapters with
  different prompts came out as the *same* fixed line art while both scores said
  they had earned it: matching the constant a text tower adds to every row buys
  `cos_cond` around 0.78 with no scene learned, and `direct_clip_free` opens no
  encoder, so the classifier-free branch pushed away `torch.zeros_like` -- a
  subtraction, `uncond + cfg * (cond - uncond)`, that then amplified exactly that
  constant.  Four changes follow, none of which names a width or a modality.
  (1) `_capture_empty_baseline:4626` asks the teacher what `""` means inside the
  one window that has it on the card, keeps the answer only when two probe taps
  agree (`EMPTY_BASELINE_STABLE_COS`), and `_write_empty_baseline:4572` caches it
  as `empty_baseline.safetensors` beside the bank and the ring;
  `_uncond_branch:4775` now pushes away a remembered negative, else that cached
  row, and only then zeros.  (2) `clip_distill_loss:802` scores *and reports*
  `delta_cos_cond`, `delta_cos_pooled` and `delta_rel_mse_cond` against
  `T - T_empty` (`_delta_frames:661`); the raw cosines stay in the same row for
  old readers, and both families land in `eval_trace.jsonl`.  (3)
  `_position_balance:735` and `_block_balance:763` charge every token position and
  every `feature_block_bounds:598` block of the feature axis the same price on
  that difference, each divisor floored by a fraction of the whole target's own
  energy so a padding row cannot scream; the terms stay silent wherever no
  baseline exists, and `LESSON_SPEC_VERSION = 2` (`distill_synth.py:61`, part of
  the recipe fingerprint at `:677`) regenerates a cached lesson written against
  the old spec.  (4) `delta_gate_verdict:931` -- `XMOE_RW_DELTA_GATE_COS` (0.75)
  and `XMOE_RW_TEACHER_SAMPLE_MIN` (4 *different* prompts, counted by
  `_distinct_teacher_prompts:4720`) -- decides whether CLIP may leave at all:
  `blend_for_turn:1106` keeps `1 - trust` of the teacher on the card when the gate
  refuses, and a `direct_clip_free` turn that cannot stand on the remembered
  `delta_cos_cond` (`_persisted_delta_cos:4735`) teaches instead of drawing blind.
  The window that opens a teacher also seeds it: `_bootstrap_seed_prompts:4827`
  cuts phrases out of the brief and tops them up with `BOOTSTRAP_CONTRAST_PHRASES`
  up to `XMOE_RW_BOOTSTRAP_SEED_MAX` (12 rows) as one batch of encodes, with no
  second load and no change to a turn that has no baseline.
* **A blend that cannot thin the picture.**  `norm_preserving_blend:501`
  interpolates the *direction* between the clone's conditioning and the remembered
  CLIP target, then restores the magnitude to the same interpolation of the two
  magnitudes.  A plain lerp shrinks every row at every interior ratio -- the washed
  out, low-contrast draft that showed up on the card -- and the test measures the
  shrink row by row.
* **The teacher can be the real one.**  `src/xmoe_rw/clip_teacher.py` opens a real
  SDXL `.safetensors` with `safe_open` and reads only
  `conditioner.embedders.0.*` (CLIP-L) and `conditioner.embedders.1.*` (OpenCLIP
  bigG), rebuilding both text towers in torch because the served venv carries no
  `open_clip`; it returns SDXL conditioning exactly as the UNet wants it --
  `prompt_embeds [1, 77, 2048]` from the concatenated penultimate hidden states,
  `pooled [1, 1280]` as `ln_final(last block)[EOT] @ text_projection`.
  `build_teacher:948` answers `teacher="auto"` from the file header
  (`usable_checkpoint:861`), so real operation teaches from the CLIP that actually
  lives in this checkpoint while `synthetic` stays the default the offline suite
  trains against.
* **One device decision per turn, and no silent CPU fallback.**
  `resolve_device:367` resolves `device="auto"` -- now the config default -- once
  per turn: the card when `torch.cuda.is_available()` answers, the CPU only when it
  does not.  A device the caller *named* comes back as named, because the silent
  `cuda -> cpu` downshift is what unfolded a 10 GiB FP32 UNet into 22 GiB of host
  RAM and swapped the box into a 900 s timeout.  `dtype="auto"` is bf16 on a CUDA
  device that reports `is_bf16_supported()` and fp32 on the CPU, the same policy as
  the core dtype rule in section 14 (`loaders/sdxl_runtime.py:1356`), and stage A
  closes the teacher (`_release_teacher:1917`, `del` + `gc.collect()` +
  `empty_cache`) before stage B asks for a single UNet byte.
* **Commit 6 discipline, inherited whole -- plus a quality channel.**
  `resolve_core_dtype` bf16 auto-selection, a step refused the moment any gradient
  is non-finite, a global-norm clip before the write, and a rollback that restores
  weights **and** Adam moments (`JitGuard:606`, `non_finite_grads` in
  `loaders/sdxl_runtime.py:2269`).  On top of that, stage A-2 now primes the bar
  with the conditioning stage A-1 left behind (`prime_quality:655`) and rewinds any
  numerically clean step that failed to move it (`check_quality:669`, weights and
  moments together) -- the only way a huge-amplitude `h_post` (`[-103, +108]` on
  the real 125B) stopped driving `eval_cos` from `-0.55` down to `-0.73`.  The
  finish pass is bounded by wall clock and patience rather than a fixed step count
  (`stage_a2_budget_s` 45 s, `stage_a2_target_cos` 0.90, `stage_a2_quality_patience`
  3) and mixes `replay_batch` 4 older memories into each step, so draw six is not
  trained on tonight's scene alone.
* **The 5070 budget, measured offline** (CPU, synthetic teacher, 3 cold slots,
  one process per turn).  A-1 keeps training until the think closes, so its step
  count -- and therefore `eval_cos` and the blend it implies -- is a range, not a
  constant; two real runs of the same script, in order:
  `loss 2.44182 -> 0.26957` (`loss_drop_pct 88.96`) with `eval_cos 0.8763` ->
  `teacher_blend 0.0286`, and `loss 2.44182 -> 1.43895` (`loss_drop_pct 41.07`)
  with `eval_cos 0.7967` / `eval_cos_pooled 0.9953` -> `teacher_blend 0.6410`,
  the second one cutting A-1 off at step 5 of 12 inside a 1.05 s think window
  (`overlapped_with_think = true` both times).  Stage A-2 accepted 10 of 10
  attempts in both runs, stage B drew with `clip_tensors_read_in_stage_b = 0` and
  PNG `ok = true`, the router held `max_gate ~= 0.989` on the served slot and
  `refused_non_finite_grads = 0` / `rolled_back = 0` throughout -- the guard
  never had to fire, and one `cold_clone.safetensors` (576,644 B) plus one
  `jit_replay.safetensors` (33,456 B) came out of the turn.

  Those two rows were measured before the span rule below, so read them on the old
  weighted-sum basis: `loss_drop_pct` now means the fall of **one** term --
  `row["loss_clip"]`, the CLIP distill term, the only term present in every
  accepted step of both stages -- across **accepted** steps only (`_loss_span:2309`).
  A refused step is rolled straight back, so its loss never described the model and
  does not count; `loss_first_a1` / `loss_drop_pct_a1` and the A-2 pair are reported
  per stage, and an A-2 whose every step was rewound honestly reports `null` instead
  of an improvement nobody earned.

**Worker protocol (`workers/jit_image_worker.py:309`, one process per turn).**
`out/Strata` starts the worker and drives it over stdin / stdout, one JSON object
per line; `python -m xmoe_rw.workers.jit_image_worker --ndjson`, or
`--request FILE` for a single turn.

| request `cmd` | replies | what happens on the card |
| --- | --- | --- |
| `pre_evolve` | `pre_evolve_accepted`, then `pre_evolve_ready` | stage A-1 in a thread, CLIP resident only |
| `finalize_and_render` | `done` | stage A-2 -> CLIP freed -> stage B draw -> PNG |
| `abort` | `aborted` | teacher freed at once, **nothing persisted** |
| `status` | `status` | no state change, safe while A-1 trains |
| `oneshot` | `done` | all three stages from one request |
| stdin closes | `eof` + the abort report | an unsettled turn is a turn nobody wants |
| idle past `--idle-exit-s` | `idle_timeout` + the abort report | same, watchdog-driven |

* every closing row (`aborted` / `eof` / `idle_timeout`) carries a `reason`;
* two CLIP flags travel in every report: `clip_loaded` (the teacher was opened at
  some point in the turn) and `teacher_open` (it is still resident as the reply
  goes out), so an honest closed turn reads `clip_loaded: true` with
  `teacher_open: false`;
* taps arrive as file paths only (`hidden_pre_path` / `h_post_path`, `.npy` /
  `.npz` / `.pt` / `.pth`, `load_tap:130`) -- no base64 across the pipe;
* malformed JSON and unknown commands answer `{"event": "error", "cmd": ...,
  "error": ...}` and the loop **stays alive**, so one typo cannot kill a turn;
* all lines go out through one lock (`_Emitter`), so a reply is never interleaved
  by the watcher thread.

**Measured offline:** 618 tests OK on CPU (`CUDA_VISIBLE_DEVICES=""`), including
the identity / one-file round-trip / router-suppression suite
(`tests/test_jit_cold_clone_and_replay.py`, 26), the two-stage session suite
(`tests/test_jit_synthesis_session.py`, 11), the NDJSON suite
(`tests/test_jit_image_worker.py`, 25, real subprocess pipes), the real-teacher suite
(`tests/test_clip_teacher.py`, 19 -- a mini SDXL `.safetensors` whose
`conditioner.embedders.0.*` and `conditioner.embedders.1.*` weights are opened
straight out of the file, plus the header probe that decides `teacher = "auto"`), and
the CLIP-free handover suite (`tests/test_jit_clip_free_curve.py`, 29: device `auto`,
the teacher released between the two stages, the turn 1 .. 6 blend curve under the
quality gate, the norm-preserving blend, and taps shaped like the vessel's own 125 B
hidden states).
