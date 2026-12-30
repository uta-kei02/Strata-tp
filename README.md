# Strata-TP

**Transformer Parallel & Read-Write (RW) - a local Read-Write AI runtime: five tiers of memory under one
128 MiB bank discipline, a weight catalogue that keeps moving while the model is answering, and a model
it has never met absorbed by a bridge the mother writes for itself.**

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-green" alt="MIT license"></a>
  <img src="https://img.shields.io/badge/platform-Linux%20%C2%B7%20NVIDIA%20CUDA-76B9A4" alt="Linux with NVIDIA CUDA">
  <img src="https://img.shields.io/badge/engine-strata--split--2%20%C2%B7%20sm__75%20%C2%B7%20sm__120-0769AD" alt="engine target">
  <img src="https://img.shields.io/badge/xmoe__rw-bundled%20(git%20subtree)-6F42C1" alt="xmoe_rw bundled">
  <a href="https://github.com/uta-kei02/Strata-tp"><img src="https://img.shields.io/badge/repo-uta--kei02%2FStrata--tp-181717" alt="uta-kei02/Strata-tp"></a>
</p>

<p align="center"><b>English</b> | <a href="README.ja.md"><b>日本語</b></a></p>

<p align="center"><sub>Every added behaviour sits behind a switch that is <b>off</b> by default, so a run nothing asks<br>
for is the run the engine has always made. Deleting <code>strata-tp.conf</code> is a complete uninstall.</sub></p>

Strata-TP began life as a **tensor-parallel extension for heterogeneous GPUs** - two or more cards of
different generations working on one model. It has grown well past that phrase, and past "offloader":

- **five tiers, one contract** - L1 resident in VRAM, L2 the dynamic expert tier on a spare card, L3 Host
  RAM, L4 the NVMe warehouse of `.bank128` banks each carrying a CRC-64/XZ check value, L5 the archive
  platter. Every hand between them moves in **128 MiB virtual banks**, and the hot roles are placed from
  **measured wiring**, never from a model name.
- **a catalogue that moves under a running engine** - `POST /v1/l4/catalog/reload` puts a new generation
  of the 24,576-row seat table in place in **4 ms**, carrying the L4 leases that are already open, with
  the generated answer unchanged byte for byte.
- **any external capability, naturalised** (Step 7) - the running mother reads another container's
  **header only**, writes the distillation bridge herself, has it linted and then run in a **separate
  process inside a cgroup**, and lets the crystals it produces be adopted through that same reload door -
  **0 lines of model-specific C++**, whether the body is one GGUF, one `.safetensors`, or a bundle
  spread over N files.
- **live Read-Write distillation** - `xmoe_rw`, bundled in this repository, grows a new expert *beside*
  the token stream and eventually draws pictures with it and no teacher at all.
- **growth that runs while the box is idle** (Step 8) - a handful of named seats tapped out of the running
  engine, distilled into a low-rank difference on the spare card, adopted through `L2FOLD reload` on the
  **Prefill and the decode path both**, and taken back in **1 ms** when a held-out grade says it did not
  help - run by a resident loop that starts only when nothing is being served and gives the slot back at a
  window boundary.

The anchor weights stay read-only and protected. **What evolves is the interface between the anchor
and everything else** - and it evolves while the model is serving.

## At a glance - measured on this box

Reference box: modded RTX 2080 Ti 22 GB x2 (`sm_75`, Gen3 x4, NVLinked) + RTX 5070 12 GB (`sm_120`),
TP on the 2080 Ti pair and the L2 arena on the 5070, 64 GB of Host RAM (`/proc/meminfo` answers
`MemTotal = 61.52 GiB`). Everything below was measured here; a different box gives different numbers.

| What | Measured |
|---|---|
| Decode, generation only, mean of 6 runs | **84.11 tok/s** (best 89.5) |
| Prefill, 10K-class cold | **1,432.3 tok/s** |
| Boot with every expert seat empty (`FNX_ZERO_BOOT=1`) | **27.5 s**, plus **5.14 - 5.26 GiB** of Host pinned copies handed back per run |
| 2Q expert swap | `commit_us = 0.28 ms`, `bad = 0` |
| Catalogue re-read while the engine serves | **4 ms** - `gen 1 -> 2`, `ledgers 1 -> 4`, `assets 12 -> 18`, `516 of 24,576` rows answered from banks, `carried 9`, `refused_ledgers 0` |
| A difference adopted and taken back while the engine answers (Step 8b) | `L2FOLD reload` apply `took_ms 393`, **roll-back 1.0 ms** (3.0 ms measured by hand on production 8010), with `fired 732` prefill and `dec_fired 24,350` decode out of six seats |
| A zero boot that keeps its speed (Step 8z) | streamed page hand-back **4,912.0 GiB -> 32.0 GiB**, `loaded in` **48.6 s**, short prompts **2.16 - 2.22 s**, decode **27.32 ms a round** against `classic` **26.25 ms** on the same box |
| A container the engine has no code for | **0 lines of model-specific C++**: four specimens - two LLMs with different vocabularies and expert geometry, one all-in-one `.safetensors`, one bundle of 4 and 9 files - each on a bridge the mother wrote and a cgroup verified, all at `scaffold_version 1.1.3.1` |
| The same component inside two bundles | **9 nodes / 12,245,547,256 bytes** reused with **0 re-syntheses and 0 re-distillations**; a second call on a known node answers with `ask_calls 0` in **0.004 s** |
| What the naturalised body may touch | `max_tier = L2` held across **42** real `L2DEMOTE` / `L2PROMOTE` handshakes, with **0 writes to an L1 forced ledger** |
| One tensor larger than a bank | `263,192,576 B` read as **2 units**, interrupted after unit 1 and resumed from `resumed_from 1`; a container nobody speaks is refused after **8 bytes** |
| Stability | Xid / segfault / OOM **0 / 0 / 0**; the real-machine gates of Steps 5a through 7c all closed with **`FAIL 0`**, and Step 8a closed its own real-machine gate at **PASS 76 / WARN 7 / FAIL 0** (`run/20261228-012514`); the shipped binary gained **0 translation units** and `cuobjdump --dump-resource-usage -arch sm_75` still shows **0 diff lines** through Step 8z |
| Posture | every added behaviour is **off** by default; `install.sh --check` diagnoses the box before a byte is written |

```mermaid
flowchart LR
  TOK["Token stream<br/>decode + prefill"] --> L1
  subgraph L1["L1 - VRAM resident: dense weights, attention, router<br/>tensor parallel over a high-capacity link (NVLink)"]
    DENSE["Dense weights + attention"]
  end
  subgraph L2["L2 - expert tier on a card of a different generation"]
    EXP["Expert arena: 2Q swap 0.28 ms<br/>lends its room 128 MiB at a time"]
    RWG["RW workspace<br/>grown by xmoe_rw"]
  end
  subgraph L3["L3 - Host RAM"]
    PIN["Fixed-seat pool, read straight off the SSD<br/>pinned copies handed back after load"]
  end
  subgraph L4["L4 - NVMe warehouse"]
    BANK[".bank128 + .idx<br/>CRC-64/XZ on every bank"]
  end
  subgraph L5["L5 - archive platter"]
    PLAT["Cold rows; a hot route is refused here"]
  end
  DENSE -- route --> EXP
  EXP <-. "L2DEMOTE / L2PROMOTE, ok or stream_only" .-> PIN
  PIN --> BANK
  BANK <-. "firing-driven staging (L5 to L4)" .-> PLAT
  TOK -. "tap: h_pre / h_post" .-> RWG
  RWG <-. "promote(mode=empty)" .-> EXP
  CAT["tier_catalog - where all 24,576 rows sleep"] -. "read once at boot" .-> BANK
  CAT == "POST /v1/l4/catalog/reload - 4 ms, leases carried, no restart" ==> EXP
  NEW["an unknown model or container<br/>header-only hints -> a bridge the mother writes<br/>cgroup-verified -> .bank128 crystals"] -. "Step 7: adopted by that same door" .-> CAT
  GROW["Step 8b: online distillation on the 5070<br/>L8TAP rows -> a rank-N crystal + a fold ledger<br/>the idle loop grades twice, then promotes or rolls back"]
  TOK -. "Step 8b: L8TAP on six named seats" .-> GROW
  GROW <-. "L2FOLD reload - decode side too, 1.0 ms back, no restart" .-> EXP
```

## Why Strata-TP, and not another tiered offloader

A read-only three-tier engine (GPU / RAM / SSD) answers one question: *how do I fit a model that is
bigger than my cards*. Strata-TP answers that one and three more, and answers them while serving.

| | Read-only tiered offload | **Strata-TP** |
|---|---|---|
| Where weights live | three tiers, mirrored down, immutable | **five tiers (L1 - L5) under one 128 MiB bank contract**: every bank carries a CRC-64/XZ check value and an `.idx` naming its payload, and a mismatch falls back to the original file instead of degrading |
| What the cards are | one kind of card, assumed interchangeable | **different generations, placed by measurement**: each card's PCIe ceiling and VRAM bandwidth feed a five-axis role solver, so a spare card of another architecture becomes an expert tier instead of a second copy |
| Adding a model nobody wrote code for | a dedicated implementation, a rebuild, a restart | **the mother reads the header, writes the bridge, a cgroup verifies it, and a 4 ms reload adopts the crystals**; a component already naturalised in another bundle is reused, not re-synthesised |
| The model after install | fixed at release | **`xmoe_rw` distils a new expert while the answer is still being decoded**, an idle window re-quantises rows into `.bank128` crystals, and the grown expert then draws the picture itself at `teacher_blend = 0.0` |
| Installing it safely | trust the release notes | `install.sh --check` prints which card does which job and what the box can afford before anything is written; every added behaviour is off by default, and deleting `strata-tp.conf` is a complete uninstall |

### 1. Heterogeneous Transformer Parallel - the L1 / L2 / L3 roles

The tiers are not copies of the same thing; each does what its hardware is actually good at. These three
hot roles came first; the L4 warehouse and the L5 platter that grew around them are in section 5.

- **L1** - dense weights, attention and the router, tensor-parallel across a group of like cards on
  an older but **high-capacity** link (direct NVLink exchange, RCCL, or a `futex park` CPU hybrid that
  stops spinning on the GPU).
- **L2** - a spare card of a **different generation** cut off for experts only: the decode arena, a
  Prefill addend stream that uses that card's own instruction width (`sm_120` runs `HMMA.16816.F32`),
  a **2Q** second swap queue, and the **learning workbench** below. Since Step 8 it is also a **dynamic
  arena**: rows are promoted in and evicted at a tier boundary (`FNX_L2_DYN`, and out of the model's own
  file when the run is a zero boot), and a difference table capped by `FNX_PF_DELTA_FOLD_MIB` - **256 MiB**
  on the production route - rides over the seats it covers.
- **L3** - Host RAM; the NVMe warehouse and the archive platter that grew out of it are L4 and L5, in
  section 5. Since `FNX_L2_DROP_HOST` the page-locked Host copies of
  the experts already resident in the tier are **handed back after load**, one layer at a time, so
  peak RAM stays flat and a 10 GiB-class model fits inside 64 GB.
  A **zero boot** (`FNX_ZERO_BOOT`) promises none of that pinning from the start: the originals stream out
  of the file, the cold pools are bounded by `FNX_L3_CAP_MIB`, and the streamed page cache is handed back
  only when `VmSwap` actually grew or the `FNX_ZB_DRAIN_FLOOR_MIB` room floor is reached.

Roles are chosen from **measured** wiring, never from a model name: the PCIe ceiling of each card
(`gen.max` x `width.max`, minimised per field against the bridge above it) and its VRAM bandwidth
(`cuDeviceGetAttribute`, zero bytes allocated) feed a five-axis solver, so the same script plans a
two-card TP box and a three-card L1-plus-booster box. `install.sh --check` prints the whole decision
without touching the disk.

### 2. Live Read-Write distillation (`xmoe_rw`, built in)

This is the part no read-only tier has. A picture request does not hand its words to a fixed
text-to-image model; it asks the LLM vessel to **teach one**, in the gap between tokens:

- The engine leaves a **tap** on disk for the turn that opted in: `h_pre` (the rows the prompt pushed
  through a late layer) and `h_post` (the row that ended the answer), together with the tier's own
  fired-expert list - a fork can start **warm** (`warm_experts`, ranked and capped at 16) instead of
  cold.
- While the answer is still decoding, **Stage A-1** distils the SDXL conditioning translation into
  cloned cold MoE slots on the spare card. The card is borrowed by **`L2 demote`** and returned by
  **`promote(mode="empty")`** - remap the banks without pouring the old weights back - and the walk
  only ever asks for a re-draw **while the tier is down**.
- The anchor stays read-only. A **fork pool** keeps each grown expert, and a quality gate - held-out,
  not memorised, cosine plus a divergence rollback to the best checkpoint - decides whether a fork
  graduates.
- Once it has, the next chapter draws with **`teacher_blend = 0.0`** and **CLIP never loaded**: the
  expert alone, measured against the teacher it stopped reading.

### 3. Progressive re-render - an evolution timelapse (off by default)

`progressive_rerender` turns a chapter cycle into a visible timelapse of that learning:

- each chapter ships **at its deadline from the expert alone**, and every chapter already drawn is
  drawn again from the weights reached by now - `rev1` after one chapter, `rev2` after two, `rev3`
  after three, `rev4` after four;
- after the last chapter the walk keeps teaching until four cosines reach the bar (or the seconds
  budget / step cap runs out) and then draws all four again as `final`;
- one fork and one expert-seat list are **pinned for the whole story**, so a retarget between
  chapters cannot reset what the walk built;
- originals are never replaced: a complete story is **18 frames - 4 untouched originals plus 14
  revisions**. Toggle it in the WebUI (all ten locales), in the settings file, or per request.

### 4. One catalogue for every expert (off by default, measured on this box)

Until now the engine asked an expert two different questions: *is it resident*, and *which bytes of the
original GGUF do I cut*. Behind `FNX_L4_CATALOG` it can ask one. A **`tier_catalog` manifest** says where
every row sleeps - a **128 MiB `.bank128` bank** on NVMe (L4), a platter (L5), or the original file - and one
table resolves all **24,576** rows of a 48-layer mother model at boot. A row the table answers from a bank is
read with **one `pread`** instead of a strided walk, and `route_allows()` refuses, fail-closed, to let a hot
route (decode, or a prefill batch) reach for a platter.

- **The bank contract** (`engine/src/split/src/bank128.hpp`): 128 MiB is invariant, every bank carries a
  CRC-64/XZ check value, and the `.idx` names the payload (`GGUF_ROW`, or one of the three delta tags). A
  size, dtype, quant, `crc` or geometry mismatch does not degrade - it falls back to the original GGUF and
  counts the refusal.
- **The difference shelf as a ledger entry** (`FNX_DELTA_FROM_CATALOG`): `LOWRANK_DELTA`, `ACTIVE_CHAN_DELTA`
  and `BITPLANE_SLICE` live in their own self-contained assets, registered in the same manifest as
  first-class entries, so a delta and a whole-row bank can share one `global_row` without either owning it.
  Bit-plane assets carry their own units through a backward-compatible `.idx` extension (`delta.scale` /
  `delta.unit`, `bank128.hpp:748-914`); missing or non-finite metadata falls back to the whole row.
- **What reads banks today:** the L2 arena when it hands room back and takes it back again
  (`FNX_L4_BANK_FILL`), the Prefill stream slots of a zero boot (`FNX_ZERO_BOOT=1` + `FNX_L4_PF_BANK`), the
  seat a graduation is written into (`FNX_L2_NATURALIZE` / `FNX_L2_NAT_DELTA`), and the rows a prompt pass
  streams as a base plus a difference (`FNX_PF_DELTA_FOLD` / `FNX_PF_DELTA_SWAP`).
- **The discipline these steps were built to:** off means byte-for-byte the shipped behaviour (no allocation,
  no `stat`, no print line), no new pinned block, no new mlock, no new CUDA stream or event, CUDA Graph
  untouched, and `/v1/l2/status` keeps the key set it always had until a bank is actually named.

### 5. Five tiers, and a catalogue re-read while the answer is still coming

The ladder grew from three tiers to five, and the table that says where every row sleeps stopped being a
boot-time fact.

- **L1** dense weights, attention and the router stay resident. **L2** is the expert arena on the spare card,
  lent out and reclaimed in 128 MiB banks (`POST /v1/l2/demote` / `POST /v1/l2/promote`). **L3** is Host RAM
  plus a fixed-seat pool that copies a 128 MiB run straight off the SSD and drops the seat it pushed out with
  zero writeback (`FNX_L6_DIRECT`, `FNX_L6_DIRECT_L3_MIB`, `FNX_L6_CUT`). **L4** is the NVMe warehouse of
  `.bank128` banks carrying a CRC-64/XZ check value and an `.idx` that names the payload. **L5** is the
  archive platter - and a hot route is still refused there.
- **The seat table moves under a running engine** (`FNX_L4_CATALOG_RELOAD`): `POST /v1/l4/catalog/reload`
  swaps a new generation of it between the quiet windows **carrying the L4 leases that are already open** -
  measured as `gen 1 -> 2`, `ledgers 1 -> 4`, `assets 12 -> 18`, `516 of 24,576` rows answered from banks,
  `carried 9`, `refused_ledgers 0`, in **4 ms**, with the generated answer unchanged byte for byte
  (`logs/tmp/gatec_step1/run/20261226-220811`).
- **Cold rows climb on their own** (`FNX_L5_STAGE`, with its quota / floor / rate / gate children): what fired
  queues a 128 MiB `.bank128` cut-up from the platter up to the warehouse, under a quota and an LRU evacuation,
  and the reload above is what turns that arrival into a fast tier.
- **Idle time is spent quantising** (`FNX_L6_IDLE_QUANT`, `FNX_L6_QUANT_CHUNK_MIB`, `FNX_L6_QUANT_TARGET`):
  the idle window re-quantises rows and crystallises them as `.bank128` assets, then hands the manifest to the
  same reload door instead of waiting for a restart.

None of it is theory: Step 5a / 5b / 5c closed their real-machine gates with `FAIL 0`
(`run/20261224-085704`, `run/20261224-130203`, `run/20261224-211049`), and Step 6a / 6b / 6c did the same
(`PASS 45 / WARN 0 / FAIL 0`, `PASS 47 / WARN 1 / FAIL 0`, `PASS 57 / WARN 1 / FAIL 0`).

### 6. Any external capability, naturalised by a bridge the mother writes itself

Step 7 is where "offloader" stops describing this engine: a model it has never met - a second LLM, or a weight
container it has no dedicated code for at all - is distilled into banks the ladder above already understands,
**with no model-specific C++ and no new kernel**.

- **Header-only portraits.** [`tools/l7_hints.py`](tools/l7_hints.py) reads a GGUF KV block, or a
  `.safetensors` tensor index, and stops: **0 tensor payload bytes**, plus a deterministic fingerprint over the
  size and the header's index bytes. A container it does not speak is refused after **8 bytes**, before a
  pickle or a large read can happen, and any axis outside the closed known-axis dictionary ships in
  `unknown_axes` - an architecture nobody has met stays a prompt problem instead of a code change.
- **A bundle, not a file.** An outside capability arrives as **1..N files** - one all-in-one checkpoint, or a
  set spread over several, GGUF and `.safetensors` mixed - described in one schema. Each cluster of names
  inside it becomes a **node** with a fingerprint of its own, so two different bundles carrying the same
  component land on the same node: measured on this box, a 4-file bundle (9 nodes) and a 9-file bundle
  (22 nodes) shared **9 nodes / 12,245,547,256 bytes**, and the second bundle re-synthesised **0** times and
  re-distilled **0** times.
- **The mother writes the bridge.** [`tools/l7_synth.py`](tools/l7_synth.py) puts the two portraits and the
  fixed harness contract (eight hooks, a closed import set, the type names the engine can seat) into one prompt
  and asks the running mother - the same engine, a stage of it, over `/v1/chat/completions`; the production
  port only if you opt in - for the adapter Python. The answer has to clear an AST lint
  ([`tools/l7_scaffold.py`](tools/l7_scaffold.py): allowed imports, forbidden attributes, nothing executed at
  import time) and then a **separate process inside a cgroup** - 2 GiB, 90 s - that runs an 18-check dry run on
  tiny tensors. A failure is fed back as the concrete violation, **at most three rounds**, after which the pair
  is refused and nothing is written anywhere. The shelf is keyed by `(mother fingerprint, node fingerprint,
  scaffold version)`, so rewording the teaching prose costs no inference: a second call measures
  **`ask_calls 0`** in 0.004 s.
- **A stamped crystal, adopted while the engine serves.** [`tools/l7_distill.py`](tools/l7_distill.py) folds
  the donor into the mother's own expert geometry, re-quantises, and lands `.bank128` plus `.idx` atomically.
  Its `model_id` carries the mother's digest (`@mf<16 hex>`, `engine/src/split/src/l7_adopt.hpp:66`) **and** the
  node's own seat (`<base>-<node 16 hex>@mf<mother 16 hex>`, `tools/l7_distill.py:1190`), which is what lets
  **four catalogues load in one reload with `refused_ledgers 0`**; a bank stamped for a different mother is
  refused fail-closed.
- **Held to the same 128 MiB discipline.** [`tools/l7_bundle.py`](tools/l7_bundle.py) resolves a bundle's
  dependencies into a DAG and takes one of three branches - everything naturalised, upstream naturalised, or a
  cold start (`tools/l7_bundle.py:75`). `max_tier` is **L2**, so a naturalised organ never writes an L1 forced
  ledger (measured across **42** real demote / promote handshakes: **L1 forced writes 0**); a node bigger than
  the room the ladder can lend streams in 128 MiB runs with the page cache dropped straight after each, a single
  tensor over that size sliced inside itself (**263,192,576 B read as two units**, interrupted and resumed from
  unit 1), and a pass below 90 % progress checkpoints and picks the work up in the next quiet window.

Three sub-steps, each behind its own runner mode, each put through the real-machine gate on this box:

| Step | Gate C run | Verdict | Engine diff |
|---|---|---|---|
| 7a - the contract, the sandbox, the receiving door | `run/20261225-230800` | **PASS 51 / WARN 0 / FAIL 0** | `l7_adopt.hpp` (470 lines) plus a host-only desk tool and 12 tests, wired at `engine/src/split/CMakeLists.txt:241` and `:266`; **0 translation units added to `strata-split-2`** |
| 7b - the mother synthesises, distils, crystallises | `run/20261226-140441` | **PASS 66 / WARN 3 / FAIL 0** | none: 0 diff lines |
| 7c - four specimens through one harness | `run/20261226-220811` | **PASS 87 / WARN 5 / FAIL 0** | none: 0 diff lines |

`cuobjdump --dump-resource-usage -arch sm_75` is still **0 diff lines** against the reference, and the shipped
`engine/strata-split-2-sm75` is still `443db65350dbde071a851c9350f419be`.

### 7. A zero boot that stays fast, and growth that runs while the box is idle (Steps 8a, 8b, 8z)

Steps 0 - 7 made the ladder able to move under a running engine. Step 8 moved it on purpose: it read the
cold paths in parallel, distilled *behaviour* rather than geometry, and then paid for the cheapest boot.
All of it is recorded with line-numbered sources in
[`docs/step8_zeroboot_cluster_prefetch_and_coding_design.md`](docs/step8_zeroboot_cluster_prefetch_and_coding_design.md);
the numbers below come from that record and from the operational logs this project keeps outside the
repository under `logs/tmp/`.

- **8a - the cold fill reads in runs, not rows.** A zero boot used to cut every expert row on one thread.
  The fill now runs the existing `fan_out` / `cut_threads()` pool outside the mutex, merges consecutive rows
  into one range and pre-warms the next layer as a non-blocking hint
  (`engine/src/split/src/zero_boot.hpp`, `expert_fill.hpp`, `l2_pf.cu`, `prefill.cu`). Gate C
  `run/20261228-012514` closed at **PASS 76 / WARN 7 / FAIL 0**; the same-condition cold pair measured
  `cut` **-16.1%**, `prewarm + cut` **-10.1%**, `loaded in` **-8.5%** and a long prompt's `prompt_ms`
  **-6.7%**. Two knobs ride on the production route (`FNX_ZB_CUT_PARALLEL`, `FNX_ZB_LOOKAHEAD`);
  `FNX_ZB_CLUSTER_MIN_ROWS` ships **off by default**, because on this mother the wide read never once passed
  its 5-of-4 gate, and `FNX_ZB_BANK_COOL` was dropped as counter-productive.
- **8b - behaviour distilled into the mother's own space, without a restart.** A minimal live tap
  (`FNX_TAP_SPEC` = `layer:expert` pairs) writes `h_pre` / `h_post` rows; a rank-N crystal is distilled from
  them on the 5070 under three VRAM guards (fixed UUID, `>= 1536 MiB` free, a `0.06` fraction); the result
  lands as a `.bank128` plus a fold ledger and is put in place through `L2FOLD reload` - the same door the
  catalogue uses. The difference is added both where a Prefill pass writes its answer and, since Step 8b-5,
  on the **decode** side, with `dec_fired` / `dec_fired_rows` counted apart from prefill's `fired`. Measured:
  four seats at `rank 4` gave MSE **-49.01%** with `fired 240` / `dec_fired 5,844`; six scattered seats at
  `rank 1` gave MSE **-19.86% to -42.54%** with `fired 720` / `dec_fired 18,332` and a **1.0 ms** roll-back.
- **8b, run by itself.** [`tools/l8b2_idle_loop.py`](tools/l8b2_idle_loop.py) watches six gates before it
  touches a serving engine - `/health`, `L2FOLD armed`, `L8TAP armed`, free VRAM on the 5070, a cooldown, and
  "nothing is being served" read from `GET /metrics` **`live.state` / `live.queued`** (that endpoint carries
  no `activity` block at all). It then grades twelve coding questions twice, against a teaching set and a
  held-out set, and writes a `decision`: promote only when neither regressed and the gain clears
  `--min-gain`, otherwise it reloads the previous ledger - or the empty one - without stopping the server.
  A `flock` refuses a second copy, `state.json` is written atomically, generations live under
  `adopted/gen_NNNN`, and a circuit breaker stops the loop after `--max-consecutive-errors`.
- **8z - the first production zero boot taught two lessons.** The same route that measures well cold ran at
  30 - 50 tok/s in production, with a steady stream of disk reads. Three fixes landed, and each one is a
  guard rather than a policy: the swap floor now fires on **`VmSwap` growth** instead of on a level an old
  eviction left behind (`engine/src/split/src/zero_boot.hpp:478-530`; a number still means the old absolute
  floor, `-1` turns only that half off, and the `MemAvailable` floor of
  `FNX_ZB_DRAIN_FLOOR_MIB` = 4,096 MiB still protects the box); a zero boot's arena may promote a row
  straight out of the model's own file and **drops the victim clean**, since it is a copy of read-only weight
  (`FNX_L2_DYN_FILE`); and rows the two 2080 Ti cards already seat are excluded from that promotion through
  one helper asked the same way in three places (`engine/src/split/src/l2_relay_undo.hpp:145-147`) - before
  the fix the counter printed `0 held by a first-tier slot for good` while all 24,456 seats were full, and
  the hottest experts were being paid for twice. `classic` asks the old table and is unchanged byte for byte.

**What has not happened yet, stated plainly.** Production 8010 runs `zeroboot-grow` today and has run a real
cycle - twelve tap windows closed, six distillation JSONs written, the slot handed back at a boundary when a
human request came in - but `state.json` still reads `promotes: 0` and `adopted/` is empty: **the first
adopted generation has not been produced on production**. Decode on the zero boot is about **4%** behind
`classic` (27.32 against 26.25 ms a round). The grown seats are **six fixed seats**
(`24:370,40:449,27:311,44:402,3:78,15:494`) and the teaching material is **two fixed 12-question sets**;
neither has been widened yet. And one question, `anagram-biggest-group`, moves ±1 between TP2 runs, which is
exactly the width of the gate (`1/12 = 0.0833`) - the reason `--min-gain` is `0.08` and not smaller.

## One repository, every layer

```text
Strata-tp/
  engine/          C++ / CUDA - the five-tier engine under one 128 MiB bank discipline
                   (L1 TP, L2 arena, L3 host + SSD-direct seats, L4 .bank128 warehouse, L5 platter)
  terminal/serve/  HTTP + SSE server, the L2 lease control, the catalogue reload door, the WebUI (10 locales)
  xmoe_rw/         the Read-Write side, bundled by git subtree: distillation, fork pool, re-draw walk
  tools/           the Step 7 base - l7_hints, l7_artifact, l7_scaffold, l7_synth, l7_distill, l7_bundle -
                   the Step 8b base - l8_tap, l8_fork, l8_gate, l8b2_distill, l8b2_pilot, l8b2_online_idle and
                   the resident l8b2_idle_loop - plus the checkers that keep the published pages, manifest and
                   capability table honest
  scripts/tp/      generic installer, launcher and the placement solver (no machine name baked in)
  scripts/         the two production-8010 route scripts: deploy_prod_8010_grow.sh, prod_8010_ctl.sh
  docs/            guides, hardware notes, the Step 0 - 8 design records, and the archived previous
                   cover (docs/UPSTREAM_README.md)
```

Nothing has to be cloned twice. `xmoe_rw` ships inside this tree, and the serve layer talks to it over
one NDJSON pipe, so this server never imports `torch` and a machine without the RW backend simply does
not offer it.

The Step 7 base lives beside it in `tools/` as plain Python - header-only hints, the artifact reader with
its 128 MiB streaming slices, the lint and cgroup sandbox, the synthesis loop, distillation and the bundle
scheduler - and its tests run on CPU with `CUDA_VISIBLE_DEVICES=""`.

## Measured highlights

Every number below was measured on this project's own hardware and is reproduced from the repository's
own documents and commit messages; a different box gives different numbers. Full tables:
[`README_tp_opt.en.md`](README_tp_opt.en.md) / [`README_tp_opt.md`](README_tp_opt.md).

**Reference box: modded RTX 2080 Ti 22 GB x2 (`sm_75`, Gen3 x4, NVLinked) + RTX 5070 12 GB (`sm_120`),
TP on the 2080 Ti pair, L2 on the 5070.**

| Measurement | Value |
|---|---|
| Decode, generation only, mean of 6 runs | **84.11 tok/s** (best 89.5) |
| Prefill, 10K-class cold | **1,432.3 tok/s** |
| Prefill fixed overhead, a 5-token round trip | 259.0 ms |
| 2Q expert swap | `commit_us = 0.28 ms`, `bad = 0`; `wait_l3` 1.96-2.90 ms -> **0.85-1.31 ms** |
| One dynamic draft-vocabulary swap | `gather_us = 0.43 ms`, zero CUDA Graph recaptures |
| Host pinned copies handed back (`L2_DROP_HOST`) | **5.14-5.26 GiB** returned per run |
| Prefill tier width picked by arch | `tier compute` about 1,912 ms -> **279 ms** |
| Re-measured after hardening (`9a6c44e88`) | **81.28 tok/s** recommended / 81.45 with `L2_2Q=1`; Xid / segfault / OOM **0 / 0 / 0** |

**The Read-Write side**, all measured on CPU (`CUDA_VISIBLE_DEVICES` empty, no API key):

| What | Result |
|---|---|
| Xid 13 root fix, both 2080 Ti faulting on one dead UVA (`3e77df812`) | desk test 10 sections, `-Wall -Wextra` clean, `healed_total = 21`, `unnameable_total = 0`; `cuobjdump --dump-resource-usage -arch sm_75` **byte-identical**, no decode kernel moved a register |
| Hand-back mode `promote(mode="empty")` (`67115c5a2`) | covered end to end by `terminal/serve/test_l2_tier.py`, both hand-back modes |
| A walking story, end to end (`83bfaeeb7`) | `frames total=18`, originals 4, revisions 14; every re-draw at `teacher_blend 0.0` on one fork, and **every** tier hand-back in the ledger is `mode="empty"` |
| Re-draws asked while the tier is down (`fd8c55dff`) | six-module serve suite **208 OK** (1 skipped) in 69.458 s; five balanced demote / promote pairs for a four-chapter walk |
| A pinned walk across a slot retarget (`2e852d341`) | 17-module `xmoe_rw` suite **264 OK** in 213.242 s |

## Opt-in tier controls - implemented, measured, still off by default

Three layers are kept apart on purpose. **(1)** With nothing set, the engine does what it has always done;
every variable below is off and the `/v1/l2/status` contract, the kernel set and the shipped binary are
unchanged. **(2)** What the opt-in tier path does is measured on this box and recorded in
[`docs/step0_to_step4_commit_report.md`](docs/step0_to_step4_commit_report.md), and for Steps 5 to 7 in the
design records linked under *Documentation*. **(3)** What is only a plan lives under *Planned / Roadmap*
and is not implemented. The `logs/tmp/...` names below spell out
verification runs this project keeps outside the repository; every figure they carry is transcribed into
the report linked above.

| Knob | Default | What it turns on |
|---|---|---|
| `FNX_LOAD_TRACE` | off | the start-up ruler: `fnx: loadtrace: <phase> <ms> ms (cumulative <ms> ms)`, 17 points |
| `FNX_ZERO_BOOT` | off | boot with empty expert seats; the bodies arrive from the file when something first asks |
| `FNX_L4_CATALOG` | unset | read `tier_catalog` manifests at boot: a 24,576-row resolution table, L5 (hdd) refused on both hot routes |
| `FNX_L4_BANK_FILL` | off | the L2 arena reads a resolved row out of `.bank128` - one `pread`, run off the mutex |
| `FNX_L4_PF_BANK` | off | a Prefill pass' stream slots read out of `.bank128` instead of the mother GGUF |
| `FNX_DELTA_FROM_CATALOG` | off | the delta shelf (three tags) resolves naturalize and Prefill fold from the manifest, not from hand-written ledgers |
| `FNX_L2_NATURALIZE`, `FNX_L2_NAT_DELTA` | off | a graduation writes into an L1 seat; a graduated row may be rebuilt from a base plus a difference |
| `FNX_PF_DELTA_FOLD`, `FNX_PF_DELTA_SWAP` | off | a streamed row travels as a base plus a difference and adds itself where the answer is written |
| `FNX_L4_CATALOG_RELOAD` | off | the seat table read again between the quiet windows (`POST /v1/l4/catalog/reload`), the L4 leases that are already open carried into the new generation |
| `FNX_L5_STAGE` (plus `_QUOTA_MIB`, `_FLOOR_MIB`, `_KBPS`, `_GATE`) | off | firing-driven 128 MiB `.bank128` cut-ups from the platter (L5) to the warehouse (L4), under a quota with an LRU evacuation |
| `FNX_L6_DIRECT`, `FNX_L6_DIRECT_L3_MIB`, `FNX_L6_CUT` | off | an SSD original answered by 128 MiB virtual banks read straight out of the file, a fixed L3 seat pool (`0` = no pool), and a platter cut into banks |
| `FNX_L6_IDLE_QUANT` (plus `_QUANT_CHUNK_MIB`, `_QUANT_TARGET`) | off | the idle window re-quantises rows and crystallises them as `.bank128`; `target=delta` is still refused |
| `FNX_L7_ADOPT`, `FNX_L7_MOTHER_FINGERPRINT`, `FNX_L7_SIGNATURE_STRICT`, `FNX_L7_MAX_BANKS_PER_TICK` | off | the receiving door for a naturalised bank: it has to carry the mother stamp this run declares, and one quiet tick takes at most 2 crystals |
| `FNX_ZB_CUT_PARALLEL`, `FNX_ZB_LOOKAHEAD` | off | a zero boot's cold fill cut outside the mutex, and the next layer asked for as a non-blocking hint (never a wait) |
| `FNX_ZB_CLUSTER_MIN_ROWS` | off | consecutive rows read as one run - on this mother the wide read never cleared its gate, so it stays off and the production route does not set it |
| `FNX_ZB_SWAP_FLOOR_MIB`, `FNX_ZB_DRAIN_FLOOR_MIB` | unset = judge `VmSwap` by **growth** / **4,096 MiB** | when a zero boot hands its streamed page cache back: growth by default, the old absolute level when a number is named, `-1` turns only the swap half off; the RAM floor weighs `MemAvailable` against the cgroup's own limit |
| `FNX_ZERO_BOOT_HYDRATE`, `FNX_ZERO_BOOT_HYDRATE_ROWS`, `FNX_L3_CAP_MIB` | on when the zero boot is / **64 seats** / **4,096 MiB** | the idle refill that seats the hottest rows at a quiet boundary, and the bound those cold pools may hold |
| `FNX_L2_DYN_FILE`, `FNX_L2_DYN_FILE_N` | **1** (under `FNX_ZERO_BOOT` only) / **16 rows** | the arena re-lays a hot row straight out of the model's own file; the row it evicts is a copy of read-only weight, so it is dropped clean and never written back |
| `FNX_PF_DELTA_FOLD_DEC`, `FNX_PF_DELTA_FOLD_MIB`, `FNX_PF_DELTA_FOLD_SRC` | 1 (inside `FNX_PF_DELTA_FOLD`) / 128 MiB (clamped at 256) / unset | the fold difference added on the decode side too, the room it may hold, and the ledger `L2FOLD reload` puts in place - an empty one is the mother |
| `FNX_TAP_SPEC`, `FNX_TAP_OUT`, `FNX_TAP_MAX_SAMPLES` | unset = off | the minimal live tap: `layer:expert` pairs, where their `h_pre` / `h_post` rows are written, and the cap on rows per seat |
| `L8B2_OUT` | unset | the one directory the online distiller and the engine agree on - a fold ledger names its banks `${L8B2_OUT}/...` |

Every one of these is a single variable: `0`, junk, or an unset name all leave the previous behaviour
standing. The tier path never allocates pinned RAM, never adds an mlock, never opens a CUDA stream or event,
and never rewrites a CUDA Graph.

| Gate | What was measured |
|---|---|
| Gate A (desk, `CUDA_VISIBLE_DEVICES=""`) | 45 C++ test binaries, **44 pass** (`card_check_test` alone needs a card), `build_diag_total=0`; python 9 suites / 302 tests rc=0; the Gate C runner's own `mock/mock_check.sh` agrees on **261** verdicts |
| Gate B (shipped binary untouched) | incremental `build_sm75` rc=0 with **0 warnings**; `cuobjdump --dump-resource-usage -arch sm_75` **0 diff lines over all 3,542 symbols**; ELF `sm_75 34 / sm_120 35 / sm_120a 1`; the only differential kernels in the tree are `k_delta_apply`, `k_delta_apply_chan` and `k_delta_apply_plane` |
| Gate C (real machine, `logs/tmp/gatec_step1/run/20261223-210851`) | **PASS 107 / WARN 16 / FAIL 0**, `Xid 0`, `48/48` banks active, production `8010 /health=200`, shipping binary `7eb606540e4b51cf0e62c7dc9229582f` untouched |

| Measurement (opt-in) | Value |
|---|---|
| Arena rows answered by `.bank128` | 2-bank `promote` median **724.6 ms -> 672.3 ms**; a full 47-bank hand-restore 14,775.1 ms off vs 16,840.0 ms on, of which **1,799 ms** is bank work the engine itself printed |
| Prefill stream slots answered by `.bank128` (`FNX_ZERO_BOOT=1`) | **1,015 rows / 2,030 slices / 2,577.15 MiB out of 11 bank files**, 0 hard refusals, `rows + GGUF == streamed` exactly, `VmSwap` **5,385,968 kB -> 2,436,008 kB**; a 1,794-token prompt still costs **+9,962.7 ms** (WARN) because that fill loop is single-threaded |
| The delta shelf read from the manifest | 18 ledger fields identical to the hand-written ledger, naturalize `held / already / no_room / refused = 15 / 33 / 0 / 0`, a steady pass travelling **21,188 MiB where the plain path travels 21,242 MiB**, and 12 delta rows on a platter refused on both hot routes |
| The bank read moved off the mutex | desk bench over the eleven real banks: **415 MiB/s with a mutex at 8 threads vs 2,643 MiB/s without one**, and 202.7 MiB/s cold on one thread vs 373.8 cold on four (`logs/tmp/s4j_io_bench.txt`) |
| Boot with `FNX_ZERO_BOOT=1` | **27.5 s** to a booted engine on this box, against a full-expert load; the price is a cold decode path that reads the file per fired expert until those banks exist |


## Quick start (one clone)

```bash
git clone https://github.com/uta-kei02/Strata-tp.git && cd Strata-tp
./scripts/tp/install.sh     # diagnose the box -> write strata-tp.conf -> build the engine -> make a venv
nano strata-tp.conf         # point MODEL / MTP / TOKENIZER / PACK at your own paths
./scripts/tp/run.sh         # preflight -> put limits on the process group -> start the server
```

Look before you build: `./scripts/tp/install.sh --check` answers *which cards do which job* and *what
this box can afford* without writing anything, and `./scripts/tp/run.sh --dry-run` prints the exact run
config the server will read.

### Turning on the Read-Write side

All three faces - settings file, environment, and a request's `image_options` - resolve to the same
answer, and **all of them are off until you say otherwise**.

```jsonc
// "images" section of the run config
{
  "xmoe_rw_dir": "auto",          // the bundled ./xmoe_rw; or an absolute checkout of your own
  "runner": "xmoe_rw_jit",        // the run config spells it "runner"; a request may ask per call with "backend"
  "xmoe_rw_use_default_encoder": false,   // let the grown expert condition the picture
  "xmoe_rw_progressive_rerender": true    // the timelapse walk; default false
}
```

The same as environment variables:

```bash
export XMOE_RW_DIR=auto                        # auto resolves the ./xmoe_rw inside this checkout
export XMOE_RW_USE_DEFAULT_ENCODER=0
export XMOE_RW_PROGRESSIVE_RERENDER=1          # also: XMOE_RW_POST_CHAPTER_CONTINUE=1
```

Or in the WebUI: open the image settings and use the **progressive re-render** toggle beside the
encoder row - remembered in the browser, sent only when it is on, and every revision is appended
under the original instead of replacing it.

The schedule keys, and what each one answers for:

| Key (config `xmoe_rw_*`, env `XMOE_RW_*`) | Default | Meaning |
|---|---|---|
| `progressive_rerender` | `false` | continuous distillation on a time slice, re-drawing every past chapter non-destructively |
| `post_chapter_continue` | `true` when the walk is on | keep teaching after the last chapter |
| `final_target_score` | `0.90` | the four cosines the walk aims at before it calls the story final |
| `post_chapter_budget_s` | `180.0` | wall-clock ceiling on that extra teaching |
| `post_chapter_max_steps` | `800` | step ceiling on the same |
| `post_chapter_rel_mse_ceiling` | `0.25` | the relative-cond-error ceiling that must also hold |

The worker's own documented defaults decide those figures; this server forwards what it was given and
stays silent otherwise. Worker commands worth knowing: `rerender_chapters` (redraw remembered scenes
with the newest weights) and `post_chapter_evolve` (teach on the accumulated scenes, then redraw).

## Production port 8010 - two routes, and two ways back

`scripts/prod_8010_ctl.sh` keeps **one port and two engines**: the shape this box has served with for months,
and the growing shape. The chosen route lives in `strata-tp/prod_8010.route`, so switching is one command and
needs no edit anywhere.

| Route | What starts | What is on | Growth loop |
|---|---|---|---|
| **`zeroboot-grow`** (default) | `scripts/deploy_prod_8010_grow.sh` first puts a **real copy** - not a symlink - of the proven stage binary (MD5 `5eeee89ebaa46d46dc92db01224f4a9b`) and `draft_vocab_en.bin` (`f674c9341b56f3f8c495f67daac6fd7c`) into `strata-tp/Strata-grow`, next to an untouched production home | zero boot plus difference growth: `FNX_ZERO_BOOT`, `FNX_PF_DELTA_SWAP` / `_FOLD` / `_FOLD_SEAT` / `_FOLD_DEC`, `FNX_PF_DELTA_FOLD_MIB=256`, `FNX_TAP_SPEC` on six seats, and three measured defaults - `FNX_ZERO_BOOT_HYDRATE_ROWS=1024`, `FNX_L3_CAP_MIB=8192`, `FNX_L2_DYN_FILE_N=64` | yes, under `--idle-settle-s 600 --max-cycle-s 1800 --min-gain 0.08` |
| **`classic`** (the old shape) | the untouched `out/run_strata_prod_8010.sh --daemon`, home `strata-tp/Strata`, conf `strata_tp.prod.conf` | the whole `GROW_KNOBS` list (31 names, `scripts/prod_8010_ctl.sh:87-95`) `env -u`'d off the child: the mother with every expert expanded and no difference loaded | no |

The three grow defaults were chosen by measurement on this host, not derived from the model: pass the same
name in the operator's environment and that value wins, name it empty and the engine default stands.

```bash
scripts/deploy_prod_8010_grow.sh                     # verify MD5s, copy real files, keep state.json and adopted/
scripts/prod_8010_ctl.sh status                      # saved route, live PID/PGID and binary MD5, /health, L2FOLD, L8TAP, loop, state.json
scripts/prod_8010_ctl.sh start zeroboot-grow         # or: start classic --no-loop
scripts/prod_8010_ctl.sh loop status|start|stop|once # the growth loop, without touching the server
scripts/prod_8010_ctl.sh rollback-delta empty        # way back (1) - no restart, 1 - 3 ms
scripts/prod_8010_ctl.sh switch classic              # way back (2) - the whole route
```

**Two ways back, in the order to try them.**

1. **`rollback-delta [empty|gen_NNNN]` - no restart.** `L2FOLD reload` swaps which fold ledger is in place
   while the engine keeps answering, so growth can be undone - or moved back to an older adopted generation -
   in the **1.0 ms** measured on the box and the **3.0 ms** recorded by hand on production 8010. A rolled-back
   run was re-graded and answered at the mother's score again.
2. **`switch classic` - the whole route.** Stop (growth loop first, then the server - by the PID file's PGID
   and the port's owner, never `pkill`), start the old launcher, wait for `/health=200`, rewrite the route.
   If `zeroboot-grow` fails to start or fails its health check, the controller **falls back to `classic` by
   default** and leaves 8010 serving; `--no-auto-fallback` turns that off.

The rules both scripts keep: `set -euo pipefail`; `CUDA_LAUNCH_BLOCKING` refused and stripped from the child
(it hangs the tensor-parallel handshake here); the growth loop always stopped before the server, because a
loop in mid-cycle cannot remember what it had loaded; a `start` onto a port that is already occupied refused
by naming the owner (`rc=64`) instead of counting someone else's running server as a success of its own.
Exit codes: **0** ok / **1** a start or health check failed / **60** a launcher is missing / **62** the grow
deployment is unverified / **64** an unknown argument, or `start` onto a busy port / **66** an operator knob
that is not a number. Everything above can be rehearsed with `--dry-run`, which touches no port and writes
no file.

## Planned / Roadmap

Not implemented yet - stated here so it is not mistaken for shipped behaviour.

- **Ship the grown experts as data (whole rows are on; the difference shelf is still refused).** A graduation
  writes into an L1 seat (`FNX_L2_NATURALIZE`), a row can travel as a base plus a difference
  (`FNX_PF_DELTA_FOLD`, `FNX_DELTA_FROM_CATALOG`), an idle window re-quantises rows and crystallises them as a
  `.bank128` on the NVMe warehouse (`FNX_L6_IDLE_QUANT`), and a running engine adopts a manifest entry that
  appeared while it was serving (`FNX_L4_CATALOG_RELOAD`). Not built: `FNX_L6_QUANT_TARGET=delta`, refused on
  purpose by 6b (`engine/src/split/src/l6_idle.hpp:42`), and LoRA-folding an expert *after* it has been used.
- **Let the mother MoE dismantle itself (a zero boot, a moving catalogue and staged arrival exist; the
  dismantling does not).** `FNX_ZERO_BOOT` boots this box in **27.5 s** with every expert seat empty, what
  fires stages platter rows onto the SSD as banks (`FNX_L5_STAGE`), and the seat table is re-read without
  restarting anything (`POST /v1/l4/catalog/reload`). Not built: retiring the mother model one expert at a
  time. The bulk-read cluster switch that used to sit in this list exists now as `FNX_ZB_CLUSTER_MIN_ROWS`,
  and stays **off** because on this mother the wide read never once cleared its gate.
- **Widen what grows (the loop runs in production; the first adoption has not landed).** Six fixed seats
  (`24:370,40:449,27:311,44:402,3:78,15:494`) and two fixed 12-question sets (`tools/l8_bench_online_exp.jsonl`,
  `tools/l8_bench_online_heldout.jsonl`) are what the idle loop distills and grades today; `state.json` on
  production still reads `promotes: 0` and `adopted/` is empty. Not built / not measured: a seat set chosen
  from the firing counters instead of a fixed list, a teaching set that moves, one adopted generation produced
  on production and then rolled onto it (`--rollback-to gen_NNNN`), and closing the last **4%** between the
  zero boot's decode (`27.32 ms` a round) and `classic` (`26.25 ms`).
- **Fold the dense image core in (the receiving contract is general; the fold is not started).** Step 7c
  hinted a single-file multi-component container, wrote a bridge for one of its nodes and crystallised it, so
  the path that receives a foreign body never asks what kind of model it is. Not built: the staged
  quantisation of that core and its partial MoE conversion, so the drawing core is still a separate frozen
  blob.

## Documentation

| Topic | Where |
|---|---|
| Tensor parallel, L2 tier, switches, measured history | [`README_tp_opt.en.md`](README_tp_opt.en.md) / [`README_tp_opt.md`](README_tp_opt.md) |
| `xmoe_rw` - the Read-Write engine | [`xmoe_rw/README.md`](xmoe_rw/README.md), [`xmoe_rw/docs/`](xmoe_rw/docs) |
| Step 0 - 4e, commit by commit (what landed, what was measured) | [`docs/step0_to_step4_commit_report.md`](docs/step0_to_step4_commit_report.md) |
| Tier designs - unified bank, delta shelf, catalogue | [`docs/step1_unified_128m_bank_design.md`](docs/step1_unified_128m_bank_design.md), [`docs/step2_delta_naturalize_design.md`](docs/step2_delta_naturalize_design.md), [`docs/step3_delta_fold_design.md`](docs/step3_delta_fold_design.md), [`docs/step4_unified_bank_catalog_design.md`](docs/step4_unified_bank_catalog_design.md) |
| Step 5 - 7 designs - catalogue reload and staging, idle crystallisation, naturalising an outside capability | [`docs/step5_dynamic_catalog_staging_design.md`](docs/step5_dynamic_catalog_staging_design.md), [`docs/step6_idle_quant_and_heterogeneous_routing_design.md`](docs/step6_idle_quant_and_heterogeneous_routing_design.md), [`docs/step7_heterogeneous_distillation_and_naturalization_design.md`](docs/step7_heterogeneous_distillation_and_naturalization_design.md) |
| Step 8 record - zero-boot cluster prefetch, non-stop online distillation, the idle loop and Step 8z | [`docs/step8_zeroboot_cluster_prefetch_and_coding_design.md`](docs/step8_zeroboot_cluster_prefetch_and_coding_design.md) |
| Running production 8010 - deploy, controller and the growth loop | [`scripts/deploy_prod_8010_grow.sh`](scripts/deploy_prod_8010_grow.sh), [`scripts/prod_8010_ctl.sh`](scripts/prod_8010_ctl.sh), [`tools/l8b2_idle_loop.py`](tools/l8b2_idle_loop.py) |
| Upstream guides (models, hardware, install) | [`docs/`](docs), [`docs/MODELS.md`](docs/MODELS.md) |
| The cover this repository shipped before | [`docs/UPSTREAM_README.md`](docs/UPSTREAM_README.md) |
| Machine-readable technical reference | [`AGENTS.md`](AGENTS.md) |

## Credits & License

Strata-TP is a fork of **[Niko1221/Strata](https://github.com/Niko1221/Strata)** - an upstream merge,
not a reimplementation, so `git log` carries both histories and every fork change sits on top of it.
Thanks to the upstream authors and community for the engine this grew from; the wording upstream
shipped is preserved in [`docs/UPSTREAM_README.md`](docs/UPSTREAM_README.md), and upstream's own
sponsor and supporter pages remain in [SUPPORTERS.md](SUPPORTERS.md).

Everything added here - the engine diff, the installer, the check scripts, `xmoe_rw` and this
README - is written by AI; what a human did was run the commands and collect the measured numbers.

[MIT license](LICENSE).
