# Strata-TP

**Transformer Parallel & Read-Write (RW) - a local AI engine that keeps rewriting its own interface while it answers.**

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

Strata-TP began life as a **tensor-parallel extension for heterogeneous GPUs** - put two or more
cards of different generations to work on one model. It has since grown into something the phrase
"multi-GPU" no longer describes: an **asymmetric three-tier runtime (L1 / L2 / L3)** whose spare card
is no longer a passive cache but a **writable workspace**, plus a **live Read-Write distillation
loop (`xmoe_rw`, bundled in this repository)** that grows a new expert *beside* the token stream and
eventually draws pictures with it and no teacher at all.

The anchor weights stay read-only and protected. **What evolves is the interface between the anchor
and everything else** - and it evolves while the model is serving.

```mermaid
flowchart LR
  TOK["Token stream<br/>decode + prefill"] --> L1
  subgraph L1["L1 - dense core, attention, router<br/>old-generation high-capacity link (NVLink)"]
    DENSE["Dense weights, tensor parallel"]
  end
  subgraph L2["L2 - expert tier on a newer PCIe card"]
    EXP["Resident expert slots<br/>2Q swap, point-scored refill"]
    RWG["RW workspace<br/>grown by xmoe_rw"]
  end
  subgraph L3["L3 - Host RAM + NVMe warehouse"]
    PIN["Pinned rows<br/>(handed back after load)"]
    DISK["Original files, demand-loaded"]
  end
  DENSE -- route --> EXP
  EXP <-. "2Q: commit_us 0.28 ms, bad = 0" .-> PIN
  PIN --> DISK
  TOK -. "tap: h_pre / h_post" .-> RWG
  RWG <-. "L2 demote / promote mode=empty" .-> EXP
```

## Why Strata-TP, and not another three-tier offloader

A read-only three-tier engine (GPU / RAM / SSD) answers one question: *how do I fit a model that is
bigger than my cards*. Strata-TP answers that one and two more.

| | Read-only tiered offload | **Strata-TP** |
|---|---|---|
| Where weights live | mirrored down a hierarchy, immutable | **L1 / L2 / L3 with different jobs**, plus one tier whose bytes are writable |
| What the spare card does | waits, or serves cold experts | serves experts **and** lends its arena, per millisecond, to distillation |
| Learning after install | none; the model is fixed | **distils new experts while the answer is still being decoded** |
| Who draws the picture | a separate, frozen text-to-image stack | the grown expert itself, at `teacher_blend = 0.0` |

### 1. Heterogeneous Transformer Parallel (L1 / L2 / L3)

The tiers are not three copies of the same thing; each does what its hardware is actually good at.

- **L1** - dense weights, attention and the router, tensor-parallel across a group of like cards on
  an older but **high-capacity** link (direct NVLink exchange, RCCL, or a `futex park` CPU hybrid that
  stops spinning on the GPU).
- **L2** - a spare card of a **different generation** cut off for experts only: the decode arena, a
  Prefill addend stream that uses that card's own instruction width (`sm_120` runs `HMMA.16816.F32`),
  a **2Q** second swap queue, and the **learning workbench** below.
- **L3** - Host RAM plus the NVMe warehouse. Since `FNX_L2_DROP_HOST` the page-locked Host copies of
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

## One repository, four layers

```text
Strata-tp/
  engine/          C++ / CUDA - the asymmetric three-tier engine (L1 TP, L2 tier, L3 host + NVMe)
  terminal/serve/  HTTP + SSE server, the L2 lease control, the WebUI (10 locales)
  xmoe_rw/         the Read-Write side, bundled by git subtree: distillation, fork pool, re-draw walk
  scripts/tp/      generic installer, launcher and the placement solver (no machine name baked in)
  docs/            guides, hardware notes, and the archived previous cover (docs/UPSTREAM_README.md)
```

Nothing has to be cloned twice. `xmoe_rw` ships inside this tree, and the serve layer talks to it over
one NDJSON pipe, so this server never imports `torch` and a machine without the RW backend simply does
not offer it.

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
[`docs/step0_to_step4_commit_report.md`](docs/step0_to_step4_commit_report.md). **(3)** What is only a plan
lives under *Planned / Roadmap* and is not implemented. The `logs/tmp/...` names below spell out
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

- **Ship the grown experts as data (partly on behind a switch, the rest unbuilt).** A graduation can
  already write a grown expert into an L1 seat (`FNX_L2_NATURALIZE`), and a row can travel as a base plus
  a difference instead of a re-quantised body (`FNX_PF_DELTA_FOLD`, `FNX_DELTA_FROM_CATALOG`). Not built:
  INT4 / INT8 quantisation and LoRA-folding of an expert *after* it has been used, in another inference
  window or in idle time, stored as a `.bank128` on the NVMe warehouse, and a running engine adopting a
  manifest entry that appeared while it was serving. Until then a quantised seat is still written at
  promotion time, and the ledgers a graduation or a fold reads are chosen at boot.
- **Let the mother MoE dismantle itself (a zero boot exists, the dismantling does not).**
  `FNX_ZERO_BOOT` boots this box in **27.5 s** with every expert seat empty, and a fired row arrives from
  an L4 bank or the original GGUF as soon as something asks for it, with a platter (L5) refused on both
  hot routes. Not built: retiring the mother model one expert at a time, the dynamic threshold of 3 that
  switches whole clusters to a bulk read, automatic L5 (HDD) to L4 (SSD) staging driven by what is
  firing, and a hot reload of the catalogue while the engine serves.
- **Fold the dense image core in (not started).** Staged quantisation of an SDXL-class UNet and a
  partial MoE conversion of it, so the drawing core stops being a separate frozen blob.

## Documentation

| Topic | Where |
|---|---|
| Tensor parallel, L2 tier, switches, measured history | [`README_tp_opt.en.md`](README_tp_opt.en.md) / [`README_tp_opt.md`](README_tp_opt.md) |
| `xmoe_rw` - the Read-Write engine | [`xmoe_rw/README.md`](xmoe_rw/README.md), [`xmoe_rw/docs/`](xmoe_rw/docs) |
| Step 0 - 4e, commit by commit (what landed, what was measured) | [`docs/step0_to_step4_commit_report.md`](docs/step0_to_step4_commit_report.md) |
| Tier designs - unified bank, delta shelf, catalogue | [`docs/step1_unified_128m_bank_design.md`](docs/step1_unified_128m_bank_design.md), [`docs/step2_delta_naturalize_design.md`](docs/step2_delta_naturalize_design.md), [`docs/step3_delta_fold_design.md`](docs/step3_delta_fold_design.md), [`docs/step4_unified_bank_catalog_design.md`](docs/step4_unified_bank_catalog_design.md) |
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
