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

The anchor weights stay read-only and protected. **What evolves is the interface between the anchor
and everything else** - and it evolves while the model is serving.

## At a glance - measured on this box

Reference box: modded RTX 2080 Ti 22 GB x2 (`sm_75`, Gen3 x4, NVLinked) + RTX 5070 12 GB (`sm_120`),
TP on the 2080 Ti pair and the L2 arena on the 5070, 64 GB of Host RAM (`/proc/meminfo` answers
`MemTotal = 61.52 GiB`). Everything below was measured here; a different box gives different numbers.

| What | Measured |
|---|---|
| Decode, generation only, mean of 6 runs | **84.11 tok/s** (best 89.5) |
| Zero boot that sizes itself (`FNX_ZERO_BOOT=1`, Step 8z) | three turns 77.75 s -> **64.39 s**; a live `zeroboot-grow` turn **82.8 - 87.0 tok/s**; `answered zero` **0**; `sm_75` SASS **0 diff lines**
| Prefill, 10K-class cold | **1,432.3 tok/s** |
| Boot with every expert seat empty (`FNX_ZERO_BOOT=1`) | **27.5 s**, plus **5.14 - 5.26 GiB** of Host pinned copies handed back per run |
| 2Q expert swap | `commit_us = 0.28 ms`, `bad = 0` |
| Catalogue re-read while the engine serves | **4 ms** - `gen 1 -> 2`, `ledgers 1 -> 4`, `assets 12 -> 18`, `516 of 24,576` rows answered from banks, `carried 9`, `refused_ledgers 0` |
| A container the engine has no code for | **0 lines of model-specific C++**: four specimens - two LLMs with different vocabularies and expert geometry, one all-in-one `.safetensors`, one bundle of 4 and 9 files - each on a bridge the mother wrote and a cgroup verified, all at `scaffold_version 1.1.3.1` |
| The same component inside two bundles | **9 nodes / 12,245,547,256 bytes** reused with **0 re-syntheses and 0 re-distillations**; a second call on a known node answers with `ask_calls 0` in **0.004 s** |
| What the naturalised body may touch | `max_tier = L2` held across **42** real `L2DEMOTE` / `L2PROMOTE` handshakes, with **0 writes to an L1 forced ledger** |
| One tensor larger than a bank | `263,192,576 B` read as **2 units**, interrupted after unit 1 and resumed from `resumed_from 1`; a container nobody speaks is refused after **8 bytes** |
| Stability | Xid / segfault / OOM **0 / 0 / 0**; the real-machine gates of Steps 5a through 7c all closed with **`FAIL 0`**; the shipped binary gained **0 translation units** and `cuobjdump --dump-resource-usage -arch sm_75` still shows **0 diff lines** |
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
  a **2Q** second swap queue, and the **learning workbench** below.
- **L3** - Host RAM; the NVMe warehouse and the archive platter that grew out of it are L4 and L5, in
  section 5. Since `FNX_L2_DROP_HOST` the page-locked Host copies of
  the experts already resident in the tier are **handed back after load**, one layer at a time, so
  peak RAM stays flat and a 10 GiB-class model fits inside 64 GB.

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

## One repository, every layer

```text
Strata-tp/
  engine/          C++ / CUDA - the five-tier engine under one 128 MiB bank discipline
                   (L1 TP, L2 arena, L3 host + SSD-direct seats, L4 .bank128 warehouse, L5 platter)
  terminal/serve/  HTTP + SSE server, the L2 lease control, the catalogue reload door, the WebUI (10 locales)
  xmoe_rw/         the Read-Write side, bundled by git subtree: distillation, fork pool, re-draw walk
  tools/           the Step 7 base - l7_hints, l7_artifact, l7_scaffold, l7_synth, l7_distill, l7_bundle -
                   plus the checkers that keep the published pages, manifest and capability table honest
  scripts/tp/      generic installer, launcher and the placement solver (no machine name baked in)
  docs/            guides, hardware notes, the Step 0 - 7 design records, and the archived previous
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

## Step 8z - a zero boot that sizes itself

An empty-seat boot (`FNX_ZERO_BOOT=1`) used to carry numbers one person had tuned on one machine: a fixed
`MLOCK`, a 256-row short-pass threshold, a 2.0 GiB reservation "because the 5070 wants it", and 256 tier
pairs re-laid whatever the turn looked like. **Step 8z (M1 / M2 / M3, commit `427880934`)** replaced each
of those with a formula that reads the box and the model: `auto` (or nothing set) computes, a named number
wins, and the boot prints the arithmetic in one line before it uses it. Host C++ and the ops scripts only -
**0 new CUDA kernels**, and the linked `sm_75` SASS is byte for byte what it was (`c900ea9d9ceede5adeee41a814250396`,
14,410,335 lines, **0 diff lines**, 3,542 symbols unchanged, `logs/tmp/s8z_gen_m3_resfix2_gateB.txt`). `classic`
(`FNX_ZERO_BOOT=0`) runs none of it, and `CLASSIC_STRIP` (`scripts/prod_8010_ctl.sh:178`) `env -u`s the
grow-side variables on both an explicit `switch classic` and an automatic fallback.

The one line it answers here: `fnx: plan: cap 56.0 GiB hard 56.0 self 36.0 others 3.0 room 53.0 |
tables 27.45 lock 27.45 | l3 12.8 total = 6.39/card (auto) grew-with-room anon 2.2 | need 42.5 left 10.5 -> ok`.
`self` is `VmLck + RssAnon + RssShmem` (`engine/src/tpopt/tp_opt.hpp:441`), so the engine is never billed its own
page-lock twice and never pays for a clean page cache; 10.5 GiB is kept for the cache before the cold pools
get anything (`:499`); `CPU_PCT=auto` reserves OS 2 + one manager a card + `max(2, n/8)` for file I/O and
page-cache reclaim, which is 75% of 32 logical CPUs here (`:877`).

| Knob - `auto` by default, every one a single-variable retreat | What it decides |
|---|---|
| `STRATA_TP_MLOCK_MAX_GIB` | what the boot may page-lock: `tok_embd` gets its floor first, the PLE table the remainder (`engine/src/tpopt/tp_opt.hpp:618`, `src/split/src/memlock.hpp:163`) |
| `FNX_L3_CAP_MIB` | the cold pools' bound in MiB, after the page-cache reservation; a named number is neither raised nor cut |
| `FNX_L2_PF_MIN_ROWS` | a short pass streams nothing: the threshold comes out of `NEXP`, `TOPK` and the measured `p_cold` (`engine/src/split/src/l2_pf.cu:1741`), and a start-up warm pass at `p_cold = 1.000` is neither bypassed nor frozen |
| `FNX_ZB_PF_CUT_HOST` | a card-side cut lands in a pinned host seat, not in `cudaMalloc` memory - the fix for the `SIGSEGV` that followed the first bypass (`engine/src/split/src/prefill.cu:1378`) |
| `FNX_ZB_FILL_SCRATCH` | hydrate and refill write into a per-card pinned ring with a documented DMA lifetime, not into the pool (`engine/src/split/src/fill_arena.hpp`, `engine.cu:1663` / `:1820`) |
| `FNX_ZB_PF_SEED`, `FNX_L3_DROP_PROMOTED` | rows already cut from the file seed the pool in a free slot - never by eviction (`engine/src/split/src/l3_pool.hpp:468`) - and frames a higher tier now holds come back without ever releasing a pinned seat (`:549`) |
| `FNX_L2_RESERVE_GIB`, `FNX_L2_EXTERNAL_RESERVE_GIB` | one formula for a tier card's reservation: unset keeps `classic`'s 2.0 GiB, `auto` asks `clamp(max(1.0, 10 %, external), 0.5, 25 %)`, a number means that number (`engine/src/split/src/l2_reserve.hpp:55-96`) |
| `FNX_L2_DEFER_CONTRACT`, `FNX_L2_DEFER_MARGIN_GIB` | a reservation is a promise for the life of the process, not the moment it was printed: the tier holds its own later asks (fold, expert tables, decode windows, probe, **and one prompt chunk**) out of its arena's envelope, keeps a runtime margin of `clamp(max(0.20, 2 %), 0.20, 0.75)` GiB, and asks a slot widening only for what fits above the floor **with the old envelope still held** (`engine/src/split/src/l2_defer.hpp:162` / `:185` / `:205`, `src/split/src/l2_pf.cu:550` / `:697`) |
| `FNX_L2_DYN_SHAPE` | the re-lay is sized by the turn: `ref_picks = ref_tokens x TOPK x NL`, so a 70-token turn asks 57 of 256 pairs and a long turn asks the full 256 (`engine/src/split/src/l2_dyn_shape.hpp:106`, `:135`) |
| `FNX_L3_COW_MIB` | **0 = off**: the pinned ceiling of the L3 copy-on-write table, in MiB. A revised `(card, layer, expert)` row then answers from `expert_fill` in every tier; off allocates nothing and moves no branch (`engine/src/split/src/l3_cow.hpp:60-91`, Phase O2) |

| Gate | What was measured |
|---|---|
| Gate S-v2 (desk, `CUDA_VISIBLE_DEVICES=""`) | `engine/src/split/tools/lifecycle_sim_test.cpp`: **17 / 17 phases** - boot plan to real pool sizes on four boxes, a cold-start warm pass not bypassed, the ring byte-exact at `slots=1`, a 6,144-row streaming pass, a 69-row bypass writing 108 and 400 rows, `classic` unchanged, cut volumes and bounds, empty pool to seeded pool to 50 decode windows, the tier's own seeding, four-box calibration, 8 / 12 / 16 / 24 GiB tier cards with the tier's own later asks subtracted (the 5070's measured 481 MiB) **plus the boot that died at `hc read` replayed** (chunk 0.163 GiB reserved, 0.230 GiB of headroom above the floor, no doomed widening, and the reservation receipt read back LABEL by LABEL so a number cannot stand under its neighbour's name), and the re-lay at the real picks scale, plus Phase O1's lane order and 128 MiB banks kept inside the two-tier contract with the unowned seats closing by themselves (phases 14 / 15), plus Phase O2's copy-on-write overlay - off is the boot that was, on and every tier answers the revised row, a lying manifest / a type the card does not have / a torn payload refused with the table unmoved, and a revert back to the original bytes and the original host pair with no leak - and the pinned ceiling inside the host RAM plan on four boxes (phases 16 / 17) - plain plus **ASan+UBSan x3** and **TSan x3** all clean, and the **three-layer contract** (`prod_8010_ctl.sh --dry-run` through the real `out/run_strata_tp.sh` into the C++ parsers) **6 / 6** |
| Gate A (desk) | 57 C++ units, **56 pass** (`card_check_test` alone needs a card), build diagnostics **0**; ASan 18 units x3 and TSan 5 units x3 clean - LeakSanitizer inside `l3_cow_test` is what caught the re-bake leak |
| Gate B (linked stage) | incremental `build_sm75` rc=0, resource table **0 diff lines**, 3,542 symbols unchanged and added 0, SASS md5 `c900ea9d9ceede5adeee41a814250396` **0 diff lines** over 14,410,335 lines; stage `91bec11109cec7b02d9b9dcc45bd2594`; shipping binary `443db65350dbde071a851c9350f419be` untouched |

| Three turns, same prompts, instrumentation on | M2 `auto` | M3 `auto` |
|---|---|---|
| Total elapsed | 77.75 s | **64.39 s** |
| `long-A` (17,445 tok) prefill / decode | 24.248 s / 31.4 tok/s | 23.374 s / **59.3 tok/s** |
| `short-warm` (70 tok) prefill / decode | 4.803 s / 37.9 tok/s | 4.890 s / **78.9 tok/s** |
| `long-B-warm` (22,389 tok) prefill / decode | 24.504 s / 66.8 tok/s | **19.777 s** / **77.3 tok/s** |
| Cold pools: rows already there | 24,678 / 223,304 = 11.1% | **72,164 / 218,248 = 33.1%** |
| `refused since boot` | 71,066 | **45,906** |
| Page-cache refaults in the run's cgroup | 20,003,035 | **8,865,213** |
| 5070 arena (and the reserve it was given) | 5.88 GiB (2.00) | **6.50 GiB** (1.50; 7.50 GiB when the card is emptier at boot) |

Figures: `logs/tmp/s8z_gen_m1m2_live_ab_v3.txt` (M2), `logs/tmp/s8z_gen_m3_live_ab.txt` (M3) and the production
`grow_state_8010/strata-tp.log` blocks they name (`:35144` and `:40341` and so on). `answered zero` is **0** in
both M3 boots, and no `SIGSEGV` / `abort` / `watchdog` line exists anywhere in that log (42,181 lines at the time of reading).

The live box then caught one more seam. The boot printed `reserve 1.50 GiB` and took `arena 7.50 GiB ... slots
1098 MiB x2`, and everything the tier wires *after* that line asked the same card without looking at it - so a
session later `nvidia-smi` read **1,174 MiB** free, 362 MiB under the floor the growth loop will not distil below
(`docs/step8z_generalized_tier_autotuning.md` sec. 2.4.1). `FNX_L2_DEFER_CONTRACT=1` is now a grow default: the
envelope is cut after the tier's own later asks are held back, a chunk that would cross the floor answers smaller
instead of eating it, and the boot prints `two-tier contract` and `settled` so a promise and a measurement can be
compared instead of inferred. On the 5070's own numbers Gate S proves **1,536 MiB still free** after every ask
lands, where the old arithmetic answers 1,055 MiB.

That contract then failed on the box it was written for, twice over, and **M3b-2** is the fix (`16b5332d3` → here). The
boot it bought printed `settled: ... 1.66 GiB ... kept` and died four lines later in the 64-token warm with
`prefill: hc read: out of memory` (`grow_state_8010/strata-tp.log:44736` / `:44745`): the 0.43 GiB between the arena line
and that receipt was fold 0.253 + tables 0.003 + decode 0.007 + **one prompt chunk 0.167**, and the chunk had been left
*outside* the reservation - so the receipt was true for one instant and false for the next pass, which had 0.16 GiB above
the floor and wanted 0.17 (M3b-2 moves `chunk_bytes()` - `engine/src/split/src/l2_defer.hpp:162`, the same shape
`l2_pf.cu:541` allocates - into `demand()` `:205`). The ask that actually crossed the floor was a streamed-slot widening
measured against its DELTA while `cudaMalloc` is handed the WHOLE replacement envelope: `room = free - keep` asked a card
with 1.66 GiB free for 2.33 GiB, the driver said no, and a refused `cudaMalloc` leaves `cudaErrorMemoryAllocation` in the
thread - which `pf_hc_read()` (`engine/src/split/src/prefill.cu:687-:735`, which allocates nothing) signed as its own at
`:735`. So a widening is now priced by `widen_room_bytes()` (`l2_defer.hpp:185`, `l2_pf.cu:697`: on this box it asks for
nothing, and says so once), and **every ask the engine has decided to live with drains `cudaGetLastError()`**
(`l2_pf.cu:594 / :624 / :634 / :715 / :816 / :919 / :951 / :1268 / :1277 / :1289 / :2655`, `prefill.cu:697`) - a tier that
cannot stream can no longer take the server down with someone else's error number.

**M3b-2 held on the box it was written for.** The next `zeroboot-grow` boot ran the whole contract: `reserve: settled:
every byte this tier asked for has landed, 1.77 GiB of 11.5 is free and 1.50 GiB was promised ... -- kept`
(`grow_state_8010/strata-tp.log:44789`), the 64-token warm pass with it (`:44794` -> `:44809`), `nvidia-smi` answering
**1,778 MiB** free on the 5070 against the growth loop's 1,536 MiB floor, `arena 6.88 GiB` with **3,476 experts** resident
(`:44769` / `:45073`), live turns at **68.5 -> 89.4 tok/s** (`grow_8010.log:27272` / `:27853`), `answered zero` **0**, and
the loop's `the floor is 1536` refusal gone from `grow_loop.log` after line 2768. One defect survived, and it was only ever
about reading the receipt: `line()` printed its numbers **one label to the left** of where they belong - `one prompt chunk
0.23 GiB, runtime margin 9.11 GiB ... 9.76 of the 1.50 GiB envelope and 0.16 GiB is still free` (`:44767`, where the chunk
is 0.16, the margin 0.23, the envelope 9.11 and the kept room 1.50) - because `snprintf` counts placeholders, not labels,
and twelve doubles of the same type cannot tell it otherwise. `gib_of(d.rows_b)` now sits in its own slot
(`engine/src/split/src/l2_defer.hpp:247-:263`, the argument list at `:256-:258`), and Gate S phase 12 grades the number that stands under each label.

Two things were measured to death rather than shipped. Cutting only the experts the router picked cannot be done
from the host: the picks live on the device (`p.topi`, written at `engine/src/split/src/prefill.cu:2641`) while
`stage_in(l + 1)` runs before layer `l` finishes (`:2481`), so the most it could save - 25.6% of a 3,342 ms cut,
an estimate - would sit on every layer's critical path. And `.bank128` for Prefill slots (`FNX_L4_PF_BANK`) never
showed a `slot fills` gain worth 48.8 GiB of NVMe. Both stay unimplemented. The full record, including the live
`zeroboot-grow` audit and what is still unproven:
[`docs/step8z_generalized_tier_autotuning.md`](docs/step8z_generalized_tier_autotuning.md).

Phase O1 (online distill, part 1) wired the two roads a `FNX_L2_BANK_MIB=128` tier needs before anybody can
borrow 128 MiB mid-run and give it back. A zero boot had been paying a *parked* copy of bytes the model's own
GGUF answers a moment later, because `demote()` priced the park lane first; the order is now a pure function
(`engine/src/split/src/l2_bank_pick.hpp:473`, `:488`) that defaults to the boot, so a rebuildable row goes
**clean** - `Lane.blk_bytes == 0`, nothing malloced, Host RAM delta 0 - and only an unrebuildable one is ever
parked. Bank rounding moved into `bank_logical_bytes()` (`:452`) and rounds **down**, so a bank can never take
the first byte of the room the two-tier contract promised the growth loop. What a hand-back leaves behind is
worse than empty seats: `refill_parked()` only returns rows *this* lease parked, so the arena tail and every
span whose record went stale owned nobody, and a point policy would evict a colder expert to move a hotter one
into a seat that was already free. `banks::fill_seats()` (`engine/src/split/src/l2_banks.cu:2613`) fills exactly
those - hottest first, smallest seat that fits, supplied by an `l3_pool::peek()` (zero extra page-locked bytes)
or the same file road the refill walks, `cudaMemcpy` only because the arena is device-only access - from the four
standstills (`engine/src/split/src/l2_offload.cu:4126` before the 1-for-1 trade, `:2228`, `:4888`, `:5108`),
evicting and parking nothing, and it closes by itself: each round lands a bounded handful until no seat a row
fits into is left. Four knobs, all defaulting to the boot and all stripped for classic:
`FNX_L2_BANK_CLEAN_FIRST`, `FNX_L2_SEAT_FILL`, `FNX_L2_BANK_SEAT_FILL_ROWS` (8) and `..._MIB` (256). With
`FNX_L2_BANK_MIB=0` - what production runs today - there is no banked arena, so none of this code runs, and
**the road has therefore not been exercised on the card yet**: Gate S's two new phases (14: lane order, and 128
MiB banks inside the two-tier contract on four card sizes plus this box's 5070; 15: clean drop ->
`promote(mode="empty")` -> 123 parked plus 369 unowned seats closing with zero overlap and zero eviction, refused
while a lease is held) are the proof until a banked boot is switched on.

Phase O2 (online distill, part 2) is where a weight that was never in the GGUF gets to stand. One pinned table
(`engine/src/split/src/l3_cow.hpp`) keeps a TP-sliced native quantized row for one `(card, layer, expert)`, and
`expert_fill` answers it *before* the file does (`engine/src/split/src/expert_fill.hpp:243`, asked at the head of
`fill_row` `:262` and `fill_row_split` `:301`) - so the cold pools, the banked arena's `fill_seats()`, the prompt
stage and the engine's own row read start reading the revision without anybody wiring them to it. The geometry has
to carry the card with it for that (`engine/src/split/src/model.cpp:1039`, `engine/src/split/src/l2_banks.cu:359`):
the same expert is a different half of the row on the other card. The memory is page-locked because the first tier
is DMA'd out of `cpu_host_gu` / `cpu_host_dn` (`engine/src/split/src/moe.cuh:110-113`); the ceiling is
`FNX_L3_COW_MIB` (**default 0 = off**: no allocation, not one branch of the old path moved), the allocator arrives
by hook - the engine binds `cudaHostAlloc` (`engine/src/split/src/engine.cu:1471-1480`), a desk test binds the
heap, and a run whose allocator never bound *refuses* an install instead of quietly handing over pageable bytes.
The host RAM plan is told up front: `fnx::mem::note_cow_reserve()` (`engine/src/tpopt/tp_opt.hpp:833`) bills the
ceiling **minus** what already stands, because standing bytes are inside `self_nonreclaimable_bytes()` already -
so `L3_CAP_MIB=auto` leaves the cold pools the room a later install would otherwise need (this 56 GiB box:
`l3_cap 4,875 -> 4,300 MiB/card` at a 4 GiB ceiling, `plan_ok` still 1). Every write lands on the same quiet
boundary the tier's own seats move on (`engine/src/split/src/l2_naturalize.hpp:602-617`), so a `demote` with a
lease out is a refusal, and `promote(mode="empty")` is what opens the door again. Two doors read and rewrite the
table: the engine's `L3COW action=status|install|revert|revert_all` (`engine/src/split/tools/sfnx.cpp:1599`) and
`POST /v1/l3/cow` (`terminal/serve/server.py:10642`), which answers 400 when the run has no door, 409 when this is
not the moment, and 503 with the ledger when the ceiling is full - `status` polls without taking the FIFO, the
three writes take it. A shared packer (`engine/src/split/src/l3_cow_pack.hpp`, built as `split_l3_cow_pack`) turns
float32 `(gate, up, down)` into that TP-sliced row plus a manifest: F32 / Q8_0 / Q4_0 / IQ4_NL / Q2_0 get baked -
Q8_0 and Q4_0 through the engine's own reference quantizers (`engine/src/quant/act_ref.cpp`), so the bytes are
bit-for-bit what the shipped layer would have written - and every other type the loader knows is carried as a
byte-exact pass-through. Round trip, measured through the engine's real decoders
(`engine/include/strata/artifact/dequant.hpp`): worst error 0.5408 |d| for Q8_0 (format bound 0.6), 0.6038 for
Q4_0 (1.0), 11.997 for IQ4_NL (12.5), 0.5000 for Q2_0 (0.55). Phase O2-b added the four super-codebook types the
mother ship's `gu` side actually ships - `IQ3_XXS` / `IQ3_S` / `IQ2_S` / `IQ4_XS` (`l3_cow_pack.hpp:197-712`, with
the shipped grids read from `strata/quant/strata-quant-common.h`) - and graded every one of them against an
*independent* decoder as well as the packer's own: `engine/metal/src/ref_quant.cpp` is ggml-quants.c transcribed at
3cf03257, and on 2,048 random valid blocks per type and on one mother-ship expert's real packed rows the two
decoders agree block for block (0 differences). Rebuilt at the model's own geometry (`gu_in 2560`, `n_ff 640`,
`dn_out 2560`, both TP=2 cards), one expert costs 677 ms for `IQ3_XXS+IQ4_NL` and 2,936 ms for `IQ2_S+IQ4_NL`, and
rebuilds at cosine 0.9715 / 0.9694 / 0.9910 / 0.9969 (`IQ3_XXS` / `IQ2_S` / `IQ3_S` / `IQ4_XS` gate side, against
float32 drawn at a SwiGLU matrix's own scale); the byte counts come out the same as the shipped ledger's lines -
2,176,000 / 1,971,200 / 2,329,600 / 2,662,400 per expert, 627,200 + 460,800 per card seat
(`strata_env/Strata-data/packs/iq3_s/native_experts.txt`). Both distillers call it through one face:
`out/Strata/tools/l3_cow_pack.py` (pack / verify / facts over the packer binary, and install / status / revert
against `POST /v1/l3/cow`, atomic tmp-then-rename, every refusal named and leaving nothing behind). Gate S grew to 17 phases (16: off is the boot that
was, and on, every tier answers the revised row - a lying manifest, a type the card does not have, a row the seat
cannot hold and a torn payload are all refused with the table unmoved, and a revert hands back the original bytes
and the original host pair; 17: the ceiling inside the host RAM plan, four boxes), and a new unit
(`engine/src/split/tools/l3_cow_test.cpp`) grades the packer and the rules. ASan's LeakSanitizer caught the one
real bug in the draft: a re-bake gave back the incumbent's pinned frames but left its 128-byte record standing, so
a seat re-baked *n* times leaked *n* records - `publish()` frees it now (`engine/src/split/src/l3_cow.hpp:452`).
Two things are still deliberately not done here. Nothing is open on the card: production stays at
`FNX_L3_COW_MIB=0`, so the running 8010 sees none of this until an operator names a ceiling. And 9 of the model's
48 layers cut their `down` tensor at `Q2_0`'s 64-value blocks, which `engine/src/split/src/expert_fill.hpp:187`
has no rule for - a `Q2_0` down still bakes and round-trips as a span, but no card's *slice* of it can be named, so
those 9 layers cannot hold a revised row until Phase O3-A decides whether to teach the loader that cut or fold those
layers onto `IQ4_NL`.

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
  time, and the dynamic threshold of 3 that switches whole clusters to a bulk read.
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
| Step 8 design - zero-boot parallel filling and functional distillation | [`docs/step8_zeroboot_cluster_prefetch_and_coding_design.md`](docs/step8_zeroboot_cluster_prefetch_and_coding_design.md) |
| Step 8z - auto-tuned zero boot: the box and the model decide (knobs, gates, live audit) | [`docs/step8z_generalized_tier_autotuning.md`](docs/step8z_generalized_tier_autotuning.md) |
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
