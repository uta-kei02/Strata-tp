# Strata tensor-parallel extension (multi-GPU / mixed-GPU)

> **The cover of Strata-TP is [`README.md`](README.md) / [`README.ja.md`](README.ja.md).**
> This repository started as a tensor-parallel extension and has grown into one **Transformer Parallel &
> Read-Write engine**: the ladder of five tiers over mixed GPUs - L1 resident in VRAM, L2 the dynamic
> expert arena on a spare card, L3 Host RAM, L4 the NVMe `.bank128` warehouse, L5 the archive platter -
> all of it under one 128 MiB bank discipline, plus a catalogue that is re-read while the engine answers
> (Step 5), an idle window that re-quantises rows into crystals (Step 6), a bridge the running mother
> writes for a container it has no code for (Step 7), and a live Read-Write distillation loop (the
> bundled `xmoe_rw`) that grows a new expert beside the answer. **What follows here is the engine side**:
> the TP / L2 tier implementation, its switches and its measured history. The RW side lives in
> [`xmoe_rw/README.md`](xmoe_rw/README.md), and the Step 5 - 8 work - with the Gate A / B / C numbers
> each stage measured on a real machine - lives in
> [`docs/step5_dynamic_catalog_staging_design.md`](docs/step5_dynamic_catalog_staging_design.md),
> [`docs/step6_idle_quant_and_heterogeneous_routing_design.md`](docs/step6_idle_quant_and_heterogeneous_routing_design.md),
> [`docs/step7_heterogeneous_distillation_and_naturalization_design.md`](docs/step7_heterogeneous_distillation_and_naturalization_design.md),
> the Step 8 record - zero-boot cluster prefetch, non-stop online distillation, the idle loop and the
> Step 8z speed fixes - in [`docs/step8_zeroboot_cluster_prefetch_and_coding_design.md`](docs/step8_zeroboot_cluster_prefetch_and_coding_design.md),
> and the Python base for Steps 7 and 8 in [`tools/`](tools).

This fork adds **tensor parallelism (TP)** across two or more GPUs, and lets a spare third GPU
join as an **L2 = expert-only tier**, without changing upstream Strata's default behaviour by a
single byte. Every added behaviour sits behind a switch that is off by default, so a run that
nothing asks for is the same run upstream makes.

Machine names, fixed ports and one particular folder are not baked in. After `git clone`, one
`./scripts/tp/install.sh` run inspects the box (GPUs, CUDA, RAM, memlock limit) and decides the
build target and the config file for you. The whole procedure lives inside
[`scripts/tp/install.sh`](scripts/tp/install.sh) and [`scripts/tp/run.sh`](scripts/tp/run.sh).
The Japanese original is [`README_tp_opt.md`](README_tp_opt.md).

> **Note**: this strata-tp (strata fork) is **100 % written by AI** - the engine diff, the
> installer, the check scripts and this README included. What a human did was run the commands
> and collect the measured numbers.

| Item | Value |
|---|---|
| Upstream base SHA | `03bb4f48b` (upstream/main, **0.2.24 / engine 0.1.72**). The 308 commits past `24dfc5ed1` on `origin/main` were merged with `--no-ff` |
| Work branch | `feat/tp-0172-split1-installer` (the 0.1.72 merge, one-card L1, generic installer). The engine side of Phase 9-11 and its hardening (the strict `audit_tables`, the `dyn_draft` continuation-turn reset fix) is final on `feat/tp-p10-p11-hardening`, integrated into main through PR #5; the L2 tier line came in through `feat/m3-2-dynamic-l2` (rev.15-M3-2 step 1), whose previous step was `feat/m3-1-l2-host-dedup` |
| Push remote (origin) | https://github.com/uta-kei02/Strata-tp.git |
| Upstream | push disabled (`git remote set-url --push upstream DISABLED`) |
| Diff | `git diff --binary 03bb4f48b` |

## Quick start (three commands)

```bash
git clone https://github.com/uta-kei02/Strata-tp.git && cd Strata-tp
./scripts/tp/install.sh        # diagnose the box -> write strata-tp.conf -> build engine -> make a venv
nano strata-tp.conf            # point MODEL / MTP / TOKENIZER / PACK at your own paths
./scripts/tp/run.sh            # preflight -> put limits on the process group -> start the server
```

Loading the model takes a few minutes. Once the port starts answering 200, it is ready.

```bash
curl -s -o /dev/null -w '%{http_code}\n' http://127.0.0.1:8080/health
```

The usual pair for looking before building or starting anything:

```bash
./scripts/tp/install.sh --check     # diagnosis only: writes nothing, builds nothing
./scripts/tp/install.sh --dry-run   # diagnosis + the exact cmake / venv commands, printed only (always exits 0)
./scripts/tp/run.sh --check         # resolve the conf, then check GPU / VRAM / RAM / memlock / port and stop
./scripts/tp/run.sh --dry-run       # same ground work, but the run config that server.py reads goes to stdout
```

Main `install.sh` flags: `--no-build` / `--sm "75;120"` / `--cards "2;3"` / `--jobs N` /
`--build-dir DIR` / `--deploy` / `--config PATH` / `--force` / `--skip-venv` / `--python PATH` /
`--mode <auto|tp|tp+booster|l1+booster|single>` / `--preset <recommended|upstream>` / `--yes`.
Main `run.sh` flags: `--model` / `--mtp` / `--tokenizer` / `--pack` / `--draft-vocab` / `--gpus` /
`--l2-gpu` / `--l2-pf` / `--l2-dec` / `--l2-drop-host` / `--moe-wshare` / `--l2-2q` / `--l2-2q-k` /
`--dyn-draft` / `--dyn-draft-m` / `--dyn-draft-meta` / `--port` / `--host` / `--max-context` /
`--config` / `--check` / `--dry-run` / `--write-config` / `--print-systemd` / `--no-server` / `--wait` /
`--exe` / `--host-ram-bw`. `--model` also takes a directory: a `*-00001-of-*.gguf` split set inside it is resolved
automatically. Leaving out `--mtp` skips MTP and `dyn_draft` safely and starts anyway.

## Supported hardware and recommended shapes

The GPU list (index, model name, VRAM, compute capability) comes from `nvidia-smi`, the link
topology from `nvidia-smi topo -m`, and the link and memory bandwidth as the next section
explains. No model name appears in the code, so all four shapes below work as they are:

| Shape | `GPUS` | `L2_GPU` | What it does |
|---|---|---|---|
| (1) two like GPUs, symmetric TP | `0,1` | unset | the weights are split over the two cards and card-to-card exchange runs on direct exchange / RCCL / CPU hybrid TP; the L2 switches are not exported at all |
| (4) two unlike GPUs, one L1 card + booster | the one card that can hold the model incl. its MTP head inside the VRAM it really has free (usually the wider memory bus; it falls back to the roomier card only when the fast one cannot fit) | the spare card | `strata-split-1` (`NCARD=1`) runs the whole width on one card while the other holds the expert tier. There is no collective at all, so **no `libnccl.so` is needed** (`NCCL_LIB = none` starts). When the booster's PCIe is **narrower than or equal to** L1's, nothing streams to it: `L2_PF = 2`, resident-only, and the L1 card reads the weights over its own wider link. The usual answer for an upgrade box where neither card can hold the model on its own |
| (2) two big like GPUs + one of another generation | the two like GPUs | the spare card | L1 = the 2-card TP, L2 = the third card cut off for experts only; the Prefill addends and the Decode arena share are computed there |
| (3) three like GPUs, symmetric TP | `0,1,2` | unset | TP widened to three cards (`strata-split-3`); experts are split three ways, so the resident share per card shrinks |

`install.sh` solves this decision with a 4-axis solver (`scripts/tp/tp_solver.py`, next section):
two or three like GPUs -> (1) or (3); two like GPUs plus a different one -> (2); two cards of
different families -> (4). `--mode` forces a shape, and an interactive install offers the ones this
box can serve as a numbered choice. Where `nvidia-smi topo -m` shows `NVLink` it is used as is, and
**`PIX` (both cards under one PEX switch) now counts as a link TP may be built on**; on
`PXB` / `PHB` / `SYS` no TP group is formed and the CPU hybrid TP waiting path is what pays
(`--dry-run` prints the measured link in its `p2p:` line).

## Automatic role placement (`--mode`) and how bandwidth is measured

`install.sh` measures two kinds of bandwidth before it assigns roles, without touching GPU memory
(reading `nvidia-smi` and `/sys`, and CUDA device attributes only):

| What | Where it comes from | Formula |
|---|---|---|
| Effective PCIe ceiling per card | `nvidia-smi --query-gpu=pcie.link.gen.max,pcie.link.width.max`; a card that does not answer is filled from `/sys/bus/pci/devices/<bdf>/max_link_speed` and `max_link_width`. The **bridge or root port above the card is read as well**, because a wide card wired into a narrow slot only ever gets the slot | one-way GB/s = lanes x per-generation coefficient (Gen1 `0.25` / Gen2 `0.50` / Gen3 `0.985` / Gen4 `1.97` / Gen5 `3.94` / Gen6 `7.56`). **Generation and lane count are minimised separately**, so a card answering x16 behind a x4 slot is scored at x4. `--check` prints `PCIe Gen5x16 (~63.0 GB/s)`, adds `running Gen4x16 (...)` when the link currently sits lower, and `, slot-limited Gen3x4 (~3.9 GB/s)` when the wiring behind the card is narrower than the card |
| VRAM memory bandwidth per card | `python3` + `ctypes` on `libcuda.so.1`, `cuDeviceGetAttribute` (`MEMORY_CLOCK_RATE` = 36, `GLOBAL_MEMORY_BUS_WIDTH` = 37). Zero bytes allocated, no context created | GB/s = effective clock x bus width / 8 x 2. A card that answers nothing stays blank, and **the planner fills it with the mean of the others** so an unknown never quietly loses |

Overrides: `STRATA_TP_MEM_BW="0:616.0,1:448.0"` (supply the numbers directly) and
`STRATA_TP_NO_CUDA_PROBE=1` (skip the CUDA probe), and `STRATA_TP_PCI_SYSFS=<dir>` (read the PCI tree
somewhere else). Mock environments and a missing driver fall back on their own.

**`pcie.link.gen.current` does not feed the plan** (`scripts/tp/tp_common.sh:650`). A driver parks an idle card in a
low power state, so on a real box a Gen5 x16 answers `Gen2` and a Gen3 x4 answers `Gen1` until something puts traffic
on it. Folding that in meant two `--check` runs of the same machine could pick a different prefill target and a
different L1. The plan is built on what the wiring can carry: `min(gen.max, the slot's max_link_speed)` and
`min(width.max, the slot's max_link_width)`. The current pair is only printed as `running Gen2x16 (8.0 GB/s)`; a card
answers with the current pair on its own only when neither `gen.max` nor the slot answered, plus one narrow case where
the slot width never answered while the card itself reports a narrower running width.

**How `auto` decides: a five-axis solver** (`scripts/tp/tp_solver.py`, standard library only, up to eight cards):

The placement decision moved out of the plain shell rules into an exhaustive Python solve. `install.sh`
and `run.sh` call the solver by default (`scripts/tp/tp_common.sh:1514`); only a box without `python3`
falls back to the old rules under `STRATA_TP_SOLVER=0`. The candidates are every
`(L1 group, tier card, L2_PF)` the box could physically serve: eight identical cards is 1,031 candidates
and finishes in 23.9 ms. `run.sh` hands the solver the model's real size - the GGUF summed across its
parts - and the context length (`scripts/tp/run.sh:395`), so a plan is never built on the 78 GB default
when your own file says otherwise.

**① Hard constraints** (a candidate that fails one is dropped before it is ever scored, and the reason
comes out as a `skipped:` line):

| Constraint | Rule |
|---|---|
| Toolkit generation | CUDA 13 and newer cannot build `sm_70`, so a candidate holding one is dropped with its reason and the best answer is chosen among the buildable cards (2080 Ti x2 + 5070, say). If nothing builds at all, it stops with a diagnosis (`scripts/tp/tp_solver.py:123`, the `skipped:` reason is at `:634`) |
| What may form an L1 group | 1, 2, 3, 4, 6 or 8 cards (the same list the engine accepts, `engine/src/split/CMakeLists.txt:140`), same architecture with VRAM within 15 %, and every pair on `NV#` or **`PIX`** (directly under one PCIe switch). A `SYS` / `PHB` hop across the chipset is not TP; `--mode tp` or `--force` lets it through with a warning (`scripts/tp/tp_solver.py:425`) |
| Free VRAM with the MTP head required | The test runs against `free_gib`, not the catalogue size. A one-card pool must keep **12.90 GiB** (an automatic 10.00 reserve plus a 2.90 expert floor) for the dense weights, the **MTP head** and the KV cache; a two-card pool keeps **9.55 GiB** (8.10 + 1.45). A display-attached card (its own `display_active`, or 0.8 GiB already taken) loses another 1.0 GiB (`scripts/tp/tp_solver.py:291`, `:334`). The reserve grows with the room a card really has, so the threshold rises by that tenth too (21.00 GiB usable on a 22 GB card means 13.55 GiB; section below). When no card can hold it, MTP is **not** switched off on the side: the answer names the reason and the ways out (a roomier card, a lighter model, or `--drafting off`) |
| No double-booking on UMA (DGX Spark GB10, Jetson AGX Thor and friends) | An integrated-memory card is dropped as soon as "its own L1/L2 share + the expert remainder on RAM + the vocab tables + a 6.0 GiB margin" exceeds `ram_avail_gib` (`scripts/tp/tp_solver.py:345`). When such a card becomes the tier, `L2_DIRECT_LOAD = 1` is forced so the host keeps no second copy (`scripts/tp/tp_solver.py:893`). Its `host_link` is the physical direct connection, so it counts as its own memory bandwidth. GB10 (`sm_121`) and Jetson AGX Thor (`sm_110`) are registered as 273 GB/s shared memory, and on the real boxes where `nvidia-smi` answers `memory.total` / `memory.free` with `[N/A]` the probe falls back on `MemTotal` / `MemAvailable` from `/proc/meminfo`, so reading such a card never fails (`scripts/tp/tp_common.sh:67`, the integrated-memory name test is at `:39`) |

**② The five scored axes** (every surviving candidate is priced as one decode round, and the cheapest
placement wins):

| Axis | What it measures |
|---|---|
| Pooled memory bandwidth and TP sync | The sum of `mem_bw`, times a per-link factor (`N` 1.00 / `NV` 0.98 / `PIX` 0.94 / `PXB` 0.90 / `PHB` and `SYS` 0.85) and 1.5 % per extra card of synchronisation (`scripts/tp/tp_solver.py:86`, `:88`). Decoding reads the weights out once per token, so this is what the token rate really is. A pool of UMA alone is credited with 45 % of the shared memory (`:89`) |
| The tier's own VRAM and its link quality | An arena-resident expert is read at the **tier's own** memory bandwidth; only the window's activations and the answer rows cross the link, so the tier is scored at `mem_bw x link quality` (0.85 at 8 GB/s, 0.97 at 30 GB/s) (`scripts/tp/tp_solver.py:152`, `:496`). **A shared PCIe-switch uplink is divided between the cards under it**, so two cards behind one switch never count the upstream wire twice (`scripts/tp/tp_solver.py:452`) |
| The host remainder and the Prefill correction | The experts that miss the arena become a hit rate through the heat curve (a power of 0.34 fitted to two measured points: 27.5 GiB answers 86 % of the reads, the next 5.5 GiB adds about five points), and the weight that stands outside the arena carries a Prefill correction of 0.05x (`scripts/tp/tp_solver.py:145`, `:496`) |
| The fifth axis: how fast the box reads its own RAM | The experts that land on neither card (the L3 share) are priced as reads at `min(host_ram_bw_gbs, the pool's own links)` (`scripts/tp/tp_solver.py:482`, `:531`). Two-channel DDR4 (about 35 GB/s) burns **about twice** this slice of a round compared with two-channel DDR5 (about 70 GB/s), so on a DDR4 box the solver leans harder on what the cards can hold and on `L2_DIRECT_LOAD = 1` (`scripts/tp/tp_solver.py:891`, `:893`). When a shared-memory card is in the plan, `UMA_L3_SHARE = 0.5` applies on top of that: the GPU there shares the very memory bus, which is why an external dGPU as L1 with the UMA body as tier comes out best on its own (`scripts/tp/tp_solver.py:94`, `:535`). `--host-ram-bw` / `STRATA_TP_HOST_RAM_BW` / the conf's `HOST_RAM_BW` override the number, which otherwise falls through the DIMM table -> the SoC name -> `uname -m` (`scripts/tp/tp_common.sh:893`). A plan that still leaves an L3 remainder on `aarch64` carries a note about the CPU hybrid TP path (`scripts/tp/tp_solver.py:915`) |
| What is left over | Cards that did not make the plan come back as `spare:` (leave them idle or serve a second port) and `tier next time:` (the order they would be worth adding once the engine can drive more than one tier) (`scripts/tp/tp_solver.py:914`) |

**③ The switches that come out of the solve** (`--check` prints one line of reason each):

| Knob | How it is set |
|---|---|
| `L2_PF` | `1` when the tier's effective link is at least 1.5x the pool's, or wider than the pool's links put together (the full booster, with its streamed slots). Otherwise `2`: resident-only, where the tier takes not one byte of weights from the host and **computes only the experts resident in its own arena**, while the pool reads the rest over its own links; the streamed slots cost 0 B, so that room goes back to the arena. A UMA tier is `1` (`scripts/tp/tp_solver.py:564`) |
| `L2_DIRECT_LOAD` | `1` for `L2_PF = 2`, for a UMA tier, or when the host RAM is tight (`ram_pressure`): the arena's experts then never enter page-locked RAM (`scripts/tp/tp_solver.py:893`) |
| `L2_DYN` / `L2_2Q` | When the pool plus the tier answer 99 % or more of the expert reads, both go to `0`: nothing is left to swap. A tier link of 15 GB/s or more gets `L2_DYN=2`, with a note that `L2_2Q=1` (`K=8`, `HYS=2.0`, `MIN_HEAT=4.0`) pays once it has been measured. At 8 GB/s or less the swaps stay at the path boundaries (`L2_DYN=2`, `L2_2Q=0`) so a busy second queue cannot fight for the same wire. **`L2_2Q` stays off by default** (opt-in) (`scripts/tp/tp_solver.py:586`) |
| `L2_GIB` | Written only when the estimate beats 8 GiB: `0.8 x GiB - 2` for `L2_PF = 1` (room for the four streamed slots) and `0.9 x GiB` for `L2_PF = 2` (no slots, so the room is arena). A 22 GB card gets 15 or 19; a 12 GB card stays at the engine's own 8.0 GiB (`scripts/tp/tp_solver.py:470`, `:910`) |
| What lands in the conf | `--preset recommended` (the default) fills `L2_PF=<auto>` / `L2_DEC=1` / `L2_DROP_HOST=2` / `L2_DYN=<auto>` / `MOE_WSHARE=1` / `DYN_DRAFT=1` / `DYN_DRAFT_M = 49152 x cards` (16384..131072). `--preset upstream` fills nothing, which is exactly upstream behaviour |

**④ Representative boxes** (the eleven placements the solver test asserts):

| Box | The placement it picks |
|---|---|
| DGX Spark GB10 128 GB UMA (273 GB/s) + an external RTX 5060 Ti 16 GB (448 GB/s / USB4 x4) | L1 = the 5060 Ti 16 GB (with MTP), tier = the Spark UMA (`L2_PF=1`, `L2_DIRECT_LOAD=1`, `L2_2Q=0`). Spark alone as L1 is dropped by the shared-RAM budget, so host memory is never booked twice |
| RTX 5060 Ti 16 GB (Gen5 x8, display attached, 14 GiB free) + RTX 3060 12 GB (x4) | L1 = the 5060 Ti, tier = the 3060 (`L2_PF=2`, `L2_DIRECT_LOAD=1`, conservative back channel) |
| RTX 5060 8 GB (7 GiB free) + RTX 3060 12 GB (11.5 GiB free) | The 8 GiB card cannot keep what a lone decoder needs - 12.90 GiB for the 78 GB model at 64K, 9.05 GiB even for the 48 GB class at 32K the test asserts - so it is dropped -> L1 = the 3060 12 GB, tier = the 5060 (`L2_PF=1`, so it pulls the Prefill). Left on the 78 GB default at 64K the 12 GiB card falls short of 12.90 GiB too, and the solver fails closed instead of promising an OOM. No slot swap needed |
| RTX 5070 12 GB (Gen5x16, display attached, 9.1 GiB free) + RTX 2080 Ti 22 GB (Gen3x4, 21.3 GiB free) | The display-attached 5070 does not fit with MTP and is avoided -> L1 = the 2080 Ti 22 GB, tier = the 5070 (`L2_PF=1`) |
| RTX 2080 Ti 22 GB x2 (Gen3x4 + NVLink) + RTX 5070 12 GB (Gen5x16) | `tp+booster` (`GPUS=1,2`, `L2_GPU=0`, `L2_PF=1`, `L2_DROP_HOST=2`) - the same shape as the production box |
| Seven cards: V100 16 GB x4 (`sm_70`, NVLink) + 2080 Ti 22 GB x2 + 5070 12 GB | On CUDA 12.8: L1 = V100 x4 (TP=4), tier = the 5070. On CUDA 13.1 the four Volta cards are dropped by the toolchain and it falls back, with a warning, to L1 = 2080 Ti x2 + tier = 5070; the 2080 Ti pair stays listed under `tier next time:` |
| Two RTX 3060 12 GB under a PEX88048 switch (`PIX`, Gen4x16, one shared Gen4x16 uplink) | `PIX` unlocks TP=2 (`GPUS=0,1`). The shared uplink is divided - 15.75 GB/s per card - and the L3 reads are priced at 31.5 GB/s, never twice |
| Eight identical cards | Eight-way TP is solvable, and the answer arrives inside 50 ms |
| A lone RTX 5060 8 GB (the 78 GB class, MTP required) | Nothing fits -> fail closed with the reason, and MTP stays on |
| Jetson AGX Thor 128 GB (`sm_110`, 273 GB/s UMA, `aarch64`) + an external RTX 5070 Ti 16 GB (896 GB/s, M.2 PCIe Gen5 x4) | L1 = the 5070 Ti (with MTP), tier = the Thor UMA (`L2_PF=1`, `L2_DIRECT_LOAD=1`, `L2_2Q=0`, no L3 remainder). The external dGPU on L1 beats a one-card Thor pool, and because nothing falls to RAM the `aarch64` CPU hybrid TP note does not appear |
| Two-channel DDR4 (35 GB/s, 64 GB RAM) + RTX 5060 Ti 16 GB + RTX 3060 12 GB (x4) | On the same box with DDR5 (70 GB/s) the L3 share costs about half as much (8.44 ms at 35 GB/s against 4.69 ms at 70 GB/s). On DDR4 the cards' own coverage and `L2_DIRECT_LOAD = 1` win harder; the answer is L1 = the 5060 Ti, tier = the 3060, `L2_PF=2`, and `VRAM_RESERVE` comes out at 8.4 GiB or more |

**How it stops**: `install.sh` stops with **`rc 3`** when a `--mode` you named cannot be served by this
card count (`scripts/tp/install.sh:334`, `:345`); `--mode auto`, the default, only warns and still runs
the toolchain diagnosis and writes the config. `run.sh` stops **before starting** with **`rc 63`** when
cards you named with `--gpus` / `--l2-gpu` cannot hold the model with its MTP head
(`scripts/tp/run.sh:799`; the rc list is at `scripts/tp/run.sh:54`), and stays at a warning under
`--check` / `--dry-run` (`scripts/tp/run.sh:818`). `--force` relaxes the soft rules such as `SYS` / `PHB`
TP; it does not wave away the MTP capacity check.

**Two boxes measured** (what `--check` actually printed here, with no GPU memory taken; the output is one
line per item, wrapped below to read):

```text
# three cards (5070 12 GB / 672 GB/s / Gen5x16 plus 2080 Ti 22 GB x2 / 616 GB/s each / NVLink, Gen3x4 slots)
$ ./scripts/tp/install.sh --check
  mode: tp+booster, recommended preset
  why:  pool[1,2] score 1189 GB/s combined VRAM bandwidth, NVLink link, reserve 8.94 GiB per card
  why:  card 1 keeps 21.00 GiB usable, 12.06 GiB free for experts, reads host RAM at 3.9 GB/s
  why:  booster[0] rtx 5070 (11.94 GiB, 672 GB/s VRAM, 63.0 GB/s to host RAM), arena 8.00 GiB,
        652 GB/s of VRAM answered over a 63.0 GB/s link
  why:  machine RAM answers 45.0 GB/s, so the reads that fell out of both cards cost 11.85 ms of a round,
        reached through 7.9 GB/s of pool link
  L2_PF would be 1: the booster card 0 link is 16.0x wider than the decode pool (3.9 GB/s), so prefill flows to it
  L2_DIRECT_LOAD would be 1: the tier's experts go straight into its arena, they never enter page-locked RAM
  back channel: the tier link is 63.0 GB/s, so the hot experts move in on their own: L2_DYN=2; ...
  fit:    pool 0.823 tier 0.084 host 0.093, about 31.203 ms per decode round
  room:   nothing on this box had enough VRAM free while the rest of it runs, so the cards were planned
          against their installed VRAM; free the desktop or add a card before trusting a tight fit
  note:   host RAM is tight for this plan: the 16.7 GiB that stays on RAM plus the tables needs 29.4 GiB
          and only 15.0 GiB is free, so the loader goes straight to the arena
  -> GPUS = 1,2   L2_GPU = 0   L2_PF = 1   L2_DYN = 2   L2_DROP_HOST = 2   L2_DIRECT_LOAD = 1   VRAM_RESERVE = 8.94

# the same box, asked for the one-card-L1 shape by name
$ ./scripts/tp/install.sh --mode l1+booster --check
  mode: l1+booster, recommended preset
  why:  pool[1] score 616 GB/s combined VRAM bandwidth, one card link, reserve 10.65 GiB per card
  why:  card 1 keeps 21.00 GiB usable, 10.35 GiB free for experts, reads host RAM at 3.9 GB/s
  fit:    pool 0.617 tier 0.133 host 0.251, about 98.621 ms per decode round
  spare:  card 2 is not in this plan: leave it idle or serve a second port with it
[warn]   skipped: card 0 (rtx 5070) has 0.82 GiB usable while the rest of the box runs; a 1-card pool must
         keep 12.90 GiB of that for the dense weights, the MTP head and the KV cache, which leaves less than
         the 2.90 GiB an expert pool needs
  -> GPUS = 1   L2_GPU = 0   L2_PF = 1   L2_DIRECT_LOAD = 1   VRAM_RESERVE = 10.65
```

Both runs landed on the installed VRAM: while the desktop held the 5070 there were only 0.82 GiB free, and the
running server left the two 2080 Ti cards with 0.15 and 0.17 GiB, so nothing passed on free VRAM and the `room:`
line says the plan is the one for the box with the server stopped (the second run writes all three cards into
its warn lines after `spare:`). The display-attached 5070 with 9.1 GiB free being dropped by the MTP floor is
the fourth row of the table above (mock). The `reserve 10.65 GiB per card` of the second run is **the very same
number** as the `VRAM_RESERVE = 10.65` written into the conf: it is the 9.50 GiB one-card frame plus the tenth
of the room left over (1.15 GiB). The solver decides the reserve in one place and both `install.sh` and
`run.sh` write that value unchanged, so what the diagnosis prints and what the config holds cannot drift apart.

The shape does not care which way the architectures fall. Those runs put the **older architecture on the
pool (`sm_75`) and the newer one on the tier (`sm_120`)**, and the other way round solves the same way. The
engine reads the tier capability but never branches on it: `engine/src/split/src/l2_offload.cu:2024`
records it and `engine/src/split/src/l2_offload.cu:2315` only prints it, and `l2_offload.cu`, `l2_dec.cu`,
`l2_pf.cu` and `l2_q2_core.hpp` hold no `FNX_ARCH` branch at all - the arena budget comes from the tier's
own free VRAM. The build floors at the **oldest** capability the run touches while shipping the newer one
as real SASS, so neither card needs a JIT (`--check` says so on its `build targets:` and
`plus real SASS for ...` lines). Flooring at `sm_75` does mean the optimisations gated on `sm_80` or newer
(`engine/src/split/src/kernels.cu:1496`, `attn_prompt_i8.cuh:17`, `gdn_tc_prompt.cuh:12`) stay off on the
5070 too: keeping the old card is the safe side of that trade, and a run that leaves the old card at home
(`--mode single`) gets them back.

Numbered choice appears in a TTY only, with Enter taking the recommendation; `--yes`, `--check`,
`--dry-run` and piped runs never wait.

`run.sh` uses the same planner: one `GPUS` entry plus an `L2_GPU` resolves `strata-split-1`, and
`--check` / `--dry-run` / a real start all work on a box with no `libnccl.so`.

For a box that should start this at boot, `run.sh --print-systemd` prints a `systemd --user` unit
to stdout (it registers nothing, starts nothing and writes no file).

What is needed:

- **To build**: `nvcc` (CUDA Toolkit), `cmake` 3.24 or newer, `ninja` or `make`, `g++`. If
  anything is missing `install.sh` prints the install command and only the build step exits
  `rc 61`; without CUDA at all, `--no-build` still writes the config.
- **To run**: a working CUDA driver and **NCCL**. `libnccl.so.2` is found automatically on
  standard paths, in conda, in pip's `nvidia-nccl-cu*` and via `ldconfig`; if it is not found the
  engine dlopens it itself at startup (`engine/src/split/src/hip/rccl_dl.hpp`). A missing NCCL is
  never a reason to stop the build.
- **Memory**: `MEM_CAP_GIB` and `MLOCK_MAX_GIB` are computed from RAM and `ulimit -l`. A low
  `memlock` limit means more major faults and a slower Decode (see troubleshooting).
- **Python**: the interpreter for `terminal/serve/server.py`. `install.sh` creates `.venv-tp`
  (not tracked by git). An existing environment can be used with `--skip-venv` or
  `STRATA_TP_PYTHON`.

## What install.sh decides for you

| What it decides | Input | Output (written into `strata-tp.conf`) |
|---|---|---|
| the role of every card (`GPUS` / `L2_GPU` / mode) | index, model, VRAM, arch and PCIe from `nvidia-smi`, memory bandwidth from `libcuda.so.1`, `nvidia-smi topo -m`, scored as the section above explains | `GPUS = 1,2` with `L2_GPU = 0`, or one L1 card as `GPUS = 1` with `L2_GPU = 0` |
| which arch to build | the **oldest** capability among the cards it will touch | `-DSTRATA_SPLIT_ARCH`, the rest shipped as real SASS in `STRATA_SPLIT_FAT_ARCHS` (no PTX JIT) |
| which executables to build | how many cards the placement gives the pool | `-DSTRATA_SPLIT_CARDS=2`; one L1 card gives `=1` and `strata-split-1` (combine with `--cards "1;2"`) |
| how many jobs | `MemAvailable` (one nvcc / g++ process peaks near 3 GiB) and `nproc` | `--jobs = min(MemAvailable/3, nproc/2)`. Free RAM decides, not total RAM, so the desktop and a running server keep breathing; an explicit `--jobs N` always wins |
| memory limits | total RAM, current available, `ulimit -l` | `MEM_CAP_GIB` / `MLOCK_MAX_GIB` / `MEM_SWAP_MAX`. The cap is not a demand, so `--check` also prints what the cap really leaves the engine (the `allowance` line, section below) |
| VRAM reserve | what one card of the pool must keep back for the KV cache and the runtime, and **the real size of the smallest card of that pool**: only the `GPUS` pool pays a reserve, which is the same loop the engine uses (`engine/src/split/src/model.cpp:1888`) | The solver's `reserve_per_card` is the single source of this number (`scripts/tp/tp_solver.py:291`). Two cards or more: `max(8.2, 15.2) / cards` (**7.60** with two 22 GB cards / 5.07 with 3 / 3.80 with 4), clamped to 40 % of the smallest pool card with a 2 GiB floor. **One card has nothing to split**: all 48 layers of dense weights, the draft head, the KV cache and the workspace land on it alone, so the frame there is **9.50 GiB** (the number still alive after the load at 64K context with MTP on), kept under 11.50 GiB and under 60 % of the card, never under the 8.2 GiB the weights themselves cost (that floor is what bites on a 12 GB or 8 GB card, at 8.20). The automatic number then adds back a tenth of the room the fixed cost leaves, never less than 0.5 GiB (section below, `scripts/tp/tp_solver.py:318`): **10.65** for one 22 GB card, **8.94** for two, 10.05 for 16 GB, 8.70 for 12 GB, 5.42 for two 12 GB cards. `install.sh` and `run.sh` write that number straight into `VRAM_RESERVE`, so the `reserve ... per card` of the `why:` line and the value in the conf always agree. The old 6.80 overflowed a 12 GB one-card L1 part way through the load, and the pool's 7.60 was being pulled down to 4.78 by the 12 GB card sitting beside it as the tier |
| machine RAM bandwidth | the DIMM table from `dmidecode` (only on boxes where it can be read) -> the SoC name (GB10 / DGX Spark / Thor = 273, Grace = 500, Orin = 205) -> `uname -m` (`aarch64` 200, anything else 45) | kept in the conf as `HOST_RAM_BW`, which is a number for the launcher and the solver and never an engine env. `--host-ram-bw` / `STRATA_TP_HOST_RAM_BW` come first. It drives the fifth axis' L3 cost and the automatic `L2_DIRECT_LOAD`, and `--check` prints the real figure on the `ram_bw` line with its reason |
| expert tier `L2_GIB` | the booster's VRAM **and** which `L2_PF` the placement picked: `0.8 x GiB - 2` for `L2_PF = 1` (four streamed slots stay free), `0.9 x GiB` for `L2_PF = 2` (there are no slots), floor 8 GiB | written only when it beats 8 GiB (a 22 GB card -> `L2_GIB = 15` with `L2_PF = 1`, `19` with `L2_PF = 2`); otherwise the engine default of 8.0 GiB stands, and the engine's own free-VRAM maths narrows whatever is written from there |
| how the arena-resident experts get loaded | the same material as the `L2_PF` decision (effective PCIe) | written into the conf only for that shape (the feature itself is off by default); `--l2-direct-load 1` also turns it on by hand |
| CPU limits | thread count and whether cgroup works | `CPU_PCT`, `USE_CGROUP = auto` |

### The automatic reserve keeps the last tenth of a card

An automatic reserve sized to "exactly what fits" passes the load and then dies **after** it: on a 22 GB
one-card L1 at 64K with MTP on, `VRAM_RESERVE = 8.50` bought 12.82 GiB of experts and left 2,071 MiB standing
once the dense set was in, and the first prefill buffer (24 MiB) died with 3 MiB to spare right after the KV
cache had taken its 940 MiB. So the one-card fixed cost is 9.3 to 9.5 GiB (`scripts/tp/tp_solver.py:64`), and
whatever it leaves over is promised to the experts only to nine tenths: the tenth, never under 0.5 GiB, goes
back into the reserve, because that is where the prefill buffers and the CUDA graphs get allocated
(`scripts/tp/tp_solver.py:318`). The room is measured against the tightest card of the pool
(`scripts/tp/tp_solver.py:283`), so a roomier card pushes its own numbers up as well:

| pool | fixed cost | automatic `VRAM_RESERVE` | room left for experts |
|---|---|---|---|
| 22 GB x1 | 9.50 | **10.65** | 10.35 GiB of 21.00 usable |
| 16 GB x1 | 9.50 | 10.05 | |
| 12 GB / 8 GB x1 | 8.20 (the weight floor) | 8.70 | |
| 22 GB x2 | 7.60 | **8.94** | 12.06 GiB of 21.00 usable |
| 12 GB x2 | 4.80 | 5.42 | |

The free-VRAM gate is `the automatic reserve + the expert floor` (2.90 GiB for one card, divided over the pool
otherwise), so a card must show at least **12.90 GiB** free to be a one-card pool and **9.55 GiB** to join a
two-card one. An explicit number never goes through that formula: conf `VRAM_RESERVE` or
`--vram-reserve-gib 7.60` overwrites the automatic value for anyone who wants the tight fit. The tier card
carries no dense weights, so it is in neither the reserve nor its clamp, and `run.sh` checks its free VRAM
against `L2_RESERVE_GIB` plus a 0.5 GiB arena margin (2.5 GiB when nothing was named) **on its own**
(`scripts/tp/run.sh:723`).

### The memory cap is a ceiling, not a demand

`MEM_CAP_GIB` becomes the scope's `MemoryMax`, which only bites once the process group crosses it, so a cap
between what is free right now and what the box has is normal and must start. The launcher therefore judges
exactly the number the engine judges before it plans a byte of host RAM: `ram_allowance_gib()`
(`engine/src/tpopt/tp_opt.hpp:102-107`) takes the cap minus whatever the rest of the box is already holding
(`MemTotal - MemAvailable`; the kernel counts clean page cache as available, so a warm GGUF cache does not
show up there) and never more than `MemAvailable` itself - the **allowance that is really free for the
engine**. `tp_ram_allowance_gib()` is the launcher's copy of it, and only two stops remain:

1. the cap above the installed RAM -> `rc 62` (no cgroup can honour it, so it is treated as a typo);
2. the allowance under 8 GiB once `RESERVE` is off it -> `rc 62` (the host expert tables have to sit above the
   `FNX_RAM_MIN_GIB` 6.0 floor (`model.cpp:2034`) and still fit the `FNX_RAM_MARGIN_GIB` 4.0 margin
   (`model.cpp:2035`)).

On a 61 GiB box with `MemAvailable = 51 GiB`, a cap of 55 leaves 45 and starts without `--force`.
`install.sh --check` prints the same allowance as its `allowance` line, and `run.sh` notes
`[mem] ceiling 55 GiB of 61 GiB RAM: 45 GiB free for the engine` before it starts. It stops when the
allowance falls short, not merely when `MemAvailable < MEM_CAP_GIB` - so a default cap that stops while a
production server holds the RAM is behaving correctly (that one can be downgraded with `--force`).

The `MISSING` lines of `--check` say in one line what is absent and which command installs it.
Exit codes:

| rc | install.sh | run.sh |
|---|---|---|
| 0 | diagnosis clean / `--dry-run` done / install done | started, or `--check` passed on every item |
| 2 | bad argument | bad argument, or a card count the engine has no build for |
| 3 | no placement: nothing answered from `nvidia-smi`, or a `--mode` named explicitly that this card count cannot serve (`tp` on one card, `tp+booster` with no spare). `--mode auto` only warns and still runs the diagnosis and writes the config. The same stop happens when no card can carry the MTP head, and MTP is never switched off on its own | no split engine binary (run `install.sh` or point at one with `--exe`) |
| 4 | - | `USE_CGROUP=on` but no `systemd-run --user` scope could be made |
| 5 | - | no python for `terminal/serve/server.py` (`--no-server` runs the engine alone) |
| 6 | - | `--model` / `--mtp` / `--tokenizer` / `--pack` points at nothing |
| 61 | a CUDA build was asked for but the toolchain is short | a TP card's free VRAM is under the reserved floor |
| 62 | - | the memory cap does not fit this box: it is above the installed RAM, or the allowance it leaves the engine is under 8 GiB |
| 63 | - | a card named by `--gpus` / `--l2-gpu` cannot hold the model incl. its MTP head in the VRAM that is actually free (`--check` and `--dry-run` only warn) |
| 64 | - | the port already answers, or `--l2-gpu` names a card that TP already owns |
| 65 | - | `CUDA_LAUNCH_BLOCKING` is set (this engine's collective setup hangs with it) |
| 66 | - | the switches contradict each other: the host MoE worker is closed, yet the tier was asked to compute Decode and to hold experts with no host original left |

`CUDA_LAUNCH_BLOCKING` is refused even with `--force` (it is the safety-side absolute condition).
Everything else can be downgraded to a warning with `--force`.

## How run.sh resolves values, and the config file

Priority is **argument > `STRATA_TP_*` environment > `strata-tp.conf` > default**. A value nobody
set is **never exported**. So "unset" does not mean "turned off", it means "the engine's own
default", and a run with no conf and no arguments reaches the same environment level as an
upstream run.

`strata-tp.conf` holds one `KEY = VALUE` per line; the template is
[`scripts/tp/strata-tp.conf.example`](scripts/tp/strata-tp.conf.example). A commented-out value
means "unset". A key the conf does not know gets one warning line and is ignored. It is written to
the repository root by default, `--config` moves it, and it is already in `.gitignore`.

Conf keys are the engine env names without `FNX_`, with these exceptions only.

| conf / `STRATA_TP_*` | what the engine reads |
|---|---|
| `VRAM_RESERVE` | `FNX_VRAM_RESERVE_GIB` |
| `HOST_RAM_BW` | nothing: it is not an engine env. The launcher and the solver read it (`--host-ram-bw`), and it only changes how the reads that fell to RAM are priced |
| `HOST_RAM_GIB` | `FNX_EXPERT_RAM_GIB` |
| `MAX_CTX` (`MAX_CONTEXT` also works) | `FNX_MAX_CTX` |
| `MEM_CAP_GIB` | `FNX_RAM_LIMIT_GB` (charged together with the cgroup `MemoryMax`) |
| `CPU_PCT` | `FNX_CPU_PCT` (and `FNX_CPU_THREADS` when there is no cgroup) |
| `NCCL_LIB` | `FNX_RCCL_LIB` (`none` = do not look) |
| `WAIT_MODE` / `HOT_US` / `PARK_MS` / `IDLE_US` / `SPIN_PAUSES` / `SPIN_SLEEP_MS` / `WATCHDOG_S` | the matching `FNX_TP_*` |
| `LOG` / `EXE` / `BUILD_DIR` / `RUN_JSON` / `DRAFTING` / `LAYER_SPLIT` / `VISION` | used by the launcher or the run config (not engine env) |

As a way out, the `env` block of the run config keeps `FNX_*` and `STRATA_TP_*` as they are, so a
new `FNX_*` variable that is not in this docs still reaches the engine once you export it.

cgroup limits are charged on a `systemd-run --user` scope: `MemoryMax` / `CPUQuota` /
`MemorySwapMax`. On boxes without user systemd, on cgroup v1, or inside a container, it
**falls back to a soft cap automatically** (only the engine's own limits apply). Setting
`USE_CGROUP = on` refuses to start when no scope can be made, which is what an audit wants.

## Features and tuning

Everything below is off by default, and with no `L2_GPU` in the config `run.sh` does not export
`FNX_L2_*` at all.

### The mix that has been running longest (recommended)

| knob | value | how it is set |
|---|---|---|
| Phase 9 expert weight sharing | `MOE_WSHARE = 1` | the config file, or `--moe-wshare 1` |
| arena re-lay on the L2 tier | `FNX_L2_DYN = 2` | there is no conf key: `export FNX_L2_DYN=2` in the shell that starts `run.sh` |
| dynamic draft vocabulary | `DYN_DRAFT = 1`, `DYN_DRAFT_M = 98304` | the config file, or `--dyn-draft 1 --dyn-draft-m 98304` |
| the second queue (2Q) | `L2_2Q = 0` (default) | opt-in only; see the Phase 10 section |

`FNX_L2_DYN` has neither a conf key nor a `run.sh` flag (unset = the engine's own 0). To turn it on, export
`FNX_L2_DYN=2` in the shell that starts `run.sh`: the launcher does not scrub the environment before it execs,
so it reaches the engine. `2` swaps the arena one seat for one seat at the L2 pass boundary, and with
`L2_DROP_HOST = 2` it is what carries a 131K context inside the frame.

Verify `L2_2Q` only when you turn it on (`--l2-2q 1 --l2-2q-verify 1`); the measured caveat sits in the
Phase 10 section below.

### L2 tier (the expert slot on a third card)

| What it does | env | default |
|---|---|---|
| make the third card the L2 tier (a `nvidia-smi` index) | `FNX_L2_GPU` | unset = no L2 |
| thickness of the L2 arena / desktop reserve | `FNX_L2_GIB` / `FNX_L2_RESERVE_GIB` | 8.0 / 2.0 GiB |
| L2 selftest / fill size | `FNX_L2_SELFTEST` / `FNX_L2_FILL_MIB` | on / automatic |
| compute the Prefill addends on L2 | `FNX_L2_PF` / `FNX_L2_PF_STREAM` | 1 (when L2 is on) / 1. `FNX_L2_PF` takes `0` = off, `1` = full booster, **`2` = resident-only** (the Host streaming slots cost 0 B and only the arena-resident experts are computed); with `2` the streaming sub-switch is forced off instead of read (`l2_offload.hpp:40`) |
| reach the arena-resident experts without Host RAM | `FNX_L2_DIRECT_LOAD` | 0 (1 sizes the arena and fixes the residency plan **before** any page-locked RAM is taken, then writes each expert straight into the arena through a reusable pinned bounce; `ec_host_gu/dn` and `cpu_host_gu/dn` stay `nullptr`. A broken precondition prints one line and loads the usual way) |
| how many streamed slots (overlap) | `FNX_L2_PF_PIPE` | 4 (0 or 1 = two slots) |
| thickness of one slot (floor) | `FNX_L2_PF_STAGE_MIB` | 320 MiB (raised automatically from free VRAM) |
| addend ring depth / max rows per tier job | `FNX_L2_PF_RING` / `FNX_L2_PF_ROWS` | 2 / 0 = no limit |
| rows per chunk / chunks per pass | `FNX_PF_ROWS` / `FNX_PF_PASS` | 1024 / 2 (the adopted shape is 2048 x 2 = 4,096 rows) |
| addends come back as f16 rows (0 = fp32) | `FNX_L2_PF_FP16` | 1 |
| card 0 marks its rows before the router | `FNX_L2_PF_EARLY_IN` | 1 |
| compute the Decode arena share on L2 | `FNX_L2_DEC` | 1 (when L2 is on) / never exported with L2 off |
| the host MoE worker the tier's decode worker opens inside | `FNX_CPU_MOE` / `--cpu-moe` | unset = the upstream default (off). The tier's own decode worker opens **within** that gate (`engine/src/split/src/engine.cu:434`, and `engine/src/split/src/engine.cu:657` sits inside it), so `--l2-gpu` together with `--l2-dec 1` makes `run.sh` export `1` on its own (`scripts/tp/run.sh:836`, and the plan line says so). Saying `--cpu-moe 0` leaves the arena share answering nothing in silence |
| Decode L2 hit statistics | `FNX_L2_DEC_STATS` | 0 |
| picks one window may send to L2 (retreat knob) | `FNX_L2_DEC_MAX` | 0 = no limit |
| hand back the Host original of an expert resident in the arena | `FNX_L2_DROP_HOST` | 0 (1 hands back the page-locked originals of the arena-resident experts after load, 2 also hands back the resident experts that keep a first-tier swap slot; it warns and stays off unless the arena, `FNX_L2_PF`, `FNX_L2_DEC` and both cards' tables are all in place) |
| moving the L2 arena around | `FNX_L2_DYN` / `FNX_L2_DYN_N` / `FNX_L2_DYN_MIN_PICKS` / `FNX_L2_DYN_VERIFY` | 0 / 64 / 16384 / 0 |
| the L2-side breakdown, one line a pass | `FNX_L2_PF_TIMING` | 0 (no instrumentation overhead while off) |

### Step 8: a zero boot that stays fast, and the growth switches (off by default, measured on `zeroboot-grow`)

What Steps 8a and 8z added. **The engine default is off or conservative**, and a `classic` start strips every
one of them with the `GROW_KNOBS` list (`scripts/prod_8010_ctl.sh:87-95`), so nothing here reaches a run that
did not ask for it. The design, the line numbers and the measurements live in
[`docs/step8_zeroboot_cluster_prefetch_and_coding_design.md`](docs/step8_zeroboot_cluster_prefetch_and_coding_design.md)
(sections 3 and 5.5).

| Purpose | env | Engine default | What the production `zeroboot-grow` route sets |
|---|---|---|---|
| When a zero boot hands its streamed page cache back | `FNX_ZB_SWAP_FLOOR_MIB` | unset = judge on **`VmSwap` growth** (a number = the old absolute level, `-1` = that half off) | unset |
| The Host room floor that guards against OOM | `FNX_ZB_DRAIN_FLOOR_MIB` | **4,096 MiB** (the narrower of `MemAvailable` and the cgroup limit) | same |
| Seats per quiet boundary in the idle refill | `FNX_ZERO_BOOT_HYDRATE_ROWS` | **64** (`sfnx.cpp:1396`) | **1,024** |
| The bound on the cold pools | `FNX_L3_CAP_MIB` | **4,096 MiB** (`zero_boot.hpp:196-208`) | **8,192 MiB** |
| Promoting a row out of the model's own file under a zero boot | `FNX_L2_DYN_FILE` / `FNX_L2_DYN_FILE_N` | **1** (only consulted under `FNX_ZERO_BOOT`) / **16 rows** | 1 / **64 rows** |
| Whole clusters read as one run | `FNX_ZB_CLUSTER_MIN_ROWS` | off | not set - on this mother the wide read never clears its gate |
| The room a fold may hold / adding it on decode / which ledger | `FNX_PF_DELTA_FOLD_MIB` / `FNX_PF_DELTA_FOLD_DEC` / `FNX_PF_DELTA_FOLD_SRC` | 128 MiB (clamped at 256) / 1 (inside `FNX_PF_DELTA_FOLD`) / unset | **256** / 1 / the adopted generation, or the empty ledger |
| The minimal live tap | `FNX_TAP_SPEC` / `FNX_TAP_OUT` / `FNX_TAP_MAX_SAMPLES` | unset = off | the six seats that actually fired / the state's `live/` / **2,048** |

Measured on the same box against `classic` (`logs/tmp/s8b26_step2b_defaults_bench.log`, an operational log this
project keeps outside the repository): page hand-back **4,912.0 GiB -> 32.0 GiB**, `loaded in` **48.6 s**, short
prompts **2.16 - 2.22 s**, decode **27.32 ms a round** against `classic` **26.25 ms**, and the arena hit rate in
`l2: dyn` moved off its 9.6% plateau to **10.1 - 15.2%**, swapping `64 pairs (0 with a first-tier slot, 64 out of
the model's file) in 7.5 ms` at each boundary. Rows the first tier already seats are now counted - **9,306**
`held by a first-tier slot for good` - and stay out of the promotion candidates.

### `L2_PF = 2` (resident-only Prefill) and `L2_DIRECT_LOAD`

**Who they are for.** When the booster's PCIe is narrower than L1's (a 5070 L1 on Gen5x16 beside a 2080 Ti L2 on Gen3x4, say), the round trip that carries the Prefill weights from the Host to the booster costs more than the compute it saves. `FNX_L2_PF=2` is the mode that sets that streaming side to 0 B from the start.

- the booster **computes only the experts resident in its own arena** and returns the addends, and it keeps using the resident-only plan on every pass - long context, short context, and the ragged tail (`engine/src/split/src/prefill.cu:1537`, with the replan under `dropped` at `engine/src/split/src/prefill.cu:1542` as the entry point)
- the addends of the experts left on the Host are computed by **the L1 cards, which `stage_in` over their own links**
- the streamed slots (the frame that used to be 320 MiB x 4) are never allocated, so that room becomes arena experts instead (`engine/src/split/src/l2_offload.cu:1921-1930`)

The accidents - one expert added twice, an expert nobody adds, an uninitialised addend read - are prevented at layer x expert granularity, where every expert belongs to exactly one of "resident on L1", "resident on L2 (the arena)", "staged from the Host by L1". That the L1 side never misreads an expert with no Host original is backed by the `gone` table of `FNX_L2_DROP_HOST` (`engine/src/split/src/l2_offload.cu:2457-2467`).

**`FNX_L2_DIRECT_LOAD=1` (off by default).** The arena-resident experts are written straight into the L2 arena while loading, **never passing through page-locked Host RAM**, through a reusable pinned bounce the size of one expert of that layer (`engine/src/split/src/model.cpp:1042-1049` and `engine/src/split/src/model.cpp:1078-1092`). It is the switch that lets a 78 GB-class MoE sit inside a 61 GiB RAM box: the arena and the residency plan are both settled **before any Host pinned memory is taken** (`engine/src/split/src/l2_offload.cu:1812`, called from `engine/src/split/src/model.cpp:2002-2017`), and the Host RAM estimate drops that share from the first line, with the split printed:

```
fnx: l2: FNX_L2_DIRECT_LOAD: VRAM L1 = 4.34 GiB, VRAM L2 (direct) = 18.20 GiB on card 1 (NVIDIA GeForce RTX 2080 Ti), Host_RAM_experts = 26.28 GiB (6144 experts never page-locked, 17024 still in RAM)
```

When a precondition does not hold (the L2 tier cannot initialise, no plan can be built, the file's sizes disagree with the plan) it prints one line and falls back to the usual load. `L2_PF = 1` (streaming) really does read the Host originals during Prefill, so **combined with it only the resident share** goes direct and the streaming share stays page-locked as before. With `L2_PF = 2` plus `L2_DEC = 1` the resident share's Host original is read by neither Prefill nor Decode, which is exactly the precondition `L2_DROP_HOST=1|2` asks for.

`L2_DYN = 2` and `L2_2Q` move **only what is left on the Host**, so they carry on as they did with the directly placed rows (`ec_host_* = nullptr`) left out of their reach. Returned Host originals are never revived again (`engine/src/split/src/l2_offload.cu:2590-2598`).

**And `FNX_CPU_MOE`, the worker the tier answers through.** `FNX_L2_DEC=1` hands the arena share of a Decode
round to the tier, but the tier's worker starts **inside** the gate that opens the host-side MoE worker: the gate
is `engine/src/split/src/engine.cu:434` and `engine/src/split/src/engine.cu:657` sits within it. So without
`FNX_CPU_MOE` set, `--l2-dec 1` leaves the arena share answering nothing, round after round, silently - and with
`FNX_L2_DIRECT_LOAD=1` those experts have no host original to fall back on, so the first window that reads one
takes an `illegal memory access` instead of an answer. `run.sh` therefore exports `FNX_CPU_MOE=1` whenever a tier
was named and asked to decode (the plan line prints why, which is where the difference from the engine default is
readable), and a run that insists on `--cpu-moe 0` beside a direct load stops **before starting** with **`rc 66`**
(with `--force` the direct load is turned off and the decode-side contradiction only warns). A plain run with no
`L2_GPU` still exports `FNX_CPU_MOE` not at all, so the upstream default stays untouched.

### Phase 9: kernel-side sharing

| What it does | env | default |
|---|---|---|
| expand an expert weight block once per window and share it | `FNX_MOE_WSHARE` | 0 |
| read the hyper-connection down weights as 16-byte words | `FNX_HC_W16` | 0 |
| fold q / k / v of one window into a single launch | `FNX_ATTN_QKV_FUSE` | 0 |

### Phase 10: 2Q (a second queue on the L2 arena)

| What it does | env | default |
|---|---|---|
| stage the next expert swap into the free window of the round | `FNX_L2_2Q` | 0 (**opt-in**; off is one branch, no extra memory) |
| rounds in flight at once (frame depth K, 1..16) | `FNX_L2_2Q_K` | 8 |
| temperature ratio a newcomer must beat to take an old seat | `FNX_L2_2Q_HYS` | 2.0 |
| absolute heat needed to be promoted (never move an expert named once) | `FNX_L2_2Q_MIN_HEAT` | 4.0 |
| check that the bytes that reached the arena are the bytes that were sent, and audit the pointer tables a card reads (mismatch = permanent stop) | `FNX_L2_2Q_VERIFY` | 0 (diagnostics; **start it at 1 whenever you enable 2Q**) |
| interpolate the route ledger towards recent rounds | `FNX_ROUTE_ALPHA` | 0.0 |

With no `L2_GPU` in the config, `FNX_L2_2Q` does nothing (`run.sh` warns once and drops it).

**`L2_2Q` is an opt-in experiment.** The recommendation is to leave it off, and when you do turn it on, run
`--l2-2q 1 --l2-2q-verify 1` first and check that the periodic line reports `bad=0` with `commit_us < 1 ms`
and that the audit line reports `new_bad=0` / `overlap=0` / `bad_size=0` / `free_list_bad=0` (see the
"Reading the diagnostics" section below).

Here is what one box measured. Under production-like settings (`L2_DROP_HOST=2` / `FNX_SWAP_SLOTS=256` / 131K
context / `FNX_L2_2Q_K=8` / `VERIFY=0`), a long run with 2Q on hit `Xid 13 (Out Of Range Address)` **once**, during
Decode after 3,000 rounds (`committed=1016`, `no_land=22307`). After switching the same box back to
`L2_2Q=0` (`FNX_L2_DYN=2` only) it produced 11,732 tokens in a row with no Xid at all. The flood of `no_land`
had a real cause in the pinned-row ledger: spare rows that should have gone back to a large class were handed
to a small one, trimmed, and appended again under another name, so the large class starved for the rest of the
run and one address could carry two free entries. The allocator now takes best fit and hands every row back at
the size that lent it, and with `VERIFY=1` the audit walks every pointer a card reads (layer x expert: 48 x 512
= 24,576 entries per card in the default build). `Xid 13` itself is printed by the driver, so all the engine
can do is find an address it cannot explain **before publishing** and stand 2Q down. Judge a long run with 2Q
on only after this audit has been seen printing zeros.

### Phase 11: dynamic draft vocabulary (`dyn_draft`)

The draft head reads `M_card` rows out of the model's own `output.weight`. Changing **which rows**
those are, **in place inside the GPU**, while inference runs, is `dyn_draft`. The frame size is
fixed at startup, so the CUDA Graph, its `graph_key`, the row count `M` of the head and the
captured pointer all stay as they are: zero recaptures.

| What it does | env | default |
|---|---|---|
| adapt to the language and the conversation automatically | `FNX_DYN_DRAFT` | 0 (off is one null check, 0 B extra VRAM, bit-identical) |
| total rows in the frame (16384..131072; each card takes `ceil(M / cards)` from its own id range) | `FNX_DYN_DRAFT_M` | 49152 |
| cross-check the swapped rows against the vocabulary ledger | `FNX_DYN_DRAFT_VERIFY` | 0 |
| name the vocabulary classification meta file explicitly | `FNX_DYN_DRAFT_META` | unset = server.py builds it from the tokenizer |

VRAM is `M_card x the bytes of one draft head row`. The row width is set by the quantization
format and the engine reads the real size at load time (no hidden size or vocabulary count is
hardcoded). For reference: with a ~2.7 KB row, `M = 98304` is 49,152 rows per card, about 130 MiB
per card. **On a 22 GiB class card `M = 98304` pays off; on smaller cards drop to 49152 or
below.** A request above the 131072 ceiling is fail-closed and turns the feature off.

The model format does not matter (GGUF / safetensors / Strata pack). The vocabulary
classification behind the script detection is written once at startup by
`terminal/serve/server.py`, from **the tokenizer it has already loaded**
(`tokenizer.json` / `vocab.json`), next to the engine log - never in `/tmp`. When `FNX_DYN_DRAFT`
is unset or 0, server.py does not touch the environment at all.

### Instrumentation (quiet, only when asked)

| What it does | env | default |
|---|---|---|
| the L1 / L2 / L3 split of Decode | `FNX_DEC_STATS` / `FNX_DEC_STATS_EVERY` | 0 / 2048 |
| the GPU breakdown of one Decode window | `FNX_DEC_PROF` | 0 |
| dump the expert picks of one round | `FNX_ROUTE_TRACE` | 0 |
| the cost of each Prefill phase and of the conversation cache | `FNX_PF_TIMING` | 0 |
| GDN numeric compare / timing | `FNX_PF_GDN_CHECK` / `FNX_GDN_TIME` | 0 |
| extra printing when Prefill fails | `FNX_PF_ERRDBG` | 0 |

The listener and thread knobs (`FNX_TP_WAIT_MODE` / `FNX_TP_HOT_US` / `FNX_TP_PARK_MS` /
`FNX_TP_IDLE_US` / `FNX_TP_SPIN_PAUSES` / `FNX_TP_SLEEP_MS` / `FNX_TP_WATCHDOG_S`) are the
engine defaults when unset. The default `futex park` listener does not spin the GPU, so it lives
happily beside a desktop.

## Measured benchmark (reference environment)

The reference box is **modded RTX 2080 Ti 22 GB x2 (`sm_75`, OCuLink / PCIe Gen3 x4) + RTX 5070
12 GB (`sm_120`)**, TP on the two 2080 Ti cards, L2 on the 5070, with
`FNX_L2_PF=1 FNX_L2_DEC=1 FNX_L2_2Q=1 FNX_DYN_DRAFT=1` combined. The numbers are what one human's
box measured; a different box gives different numbers.

| Measurement | Value | Detail |
|---|---|---|
| Decode (generation only, mean of 6) | **84.11 tok/s** (78.1 / 81.3 / 80.1 / 88.1 / 88.5 / **89.5**) | 3,021 tok in 35.917 s; no prompt read, no HTTP round trip |
| Decode per prompt length | 1.67-1.81 tok / round | 513 tok over 283 rounds at 342 tok, 494 tok over 296 rounds at 872 tok |
| The same bench over HTTP (3 runs) | 81.21 tok/s (min 80.21 / max 81.78) | 3,072 tok in 37.830 s, round trip included |
| Prefill (10K-class cold) | **1,432.3 tok/s** | 30,685 read tok in 21,423 ms |
| Prefill fixed overhead | 259.0 ms | a short round trip that reads 5 tok |
| 2Q commit | `commit_us = 0.28 ms`, `bad = 0` | the publish path with `FNX_L2_2Q_VERIFY=0` only (`verify_us` is separate) |
| one dyn_draft swap | `gather_us = 0.43 ms` | every row `verify=ok`, zero CUDA Graph recaptures |

`wait_l3` (the card-to-card exchange wait) halved with 2Q: 1.96-2.90 ms -> 0.85-1.31 ms. The
84.11 tok/s above is what the 2Q + dyn_draft combination produced.

The 84.11 tok/s above came from the first run with 2Q and dyn_draft combined. The same fixed six-slot
Japanese bench, re-measured on `9a6c44e88` with the hardening in (a 131K context, `MOE_WSHARE=1`,
`DYN_DRAFT=1` with `DYN_DRAFT_M=98304`, `L2_DROP_HOST=2`, `FNX_L2_2Q_VERIFY=0` and `FNX_DEC_PROF=0`):

| Measurement | Recommended `L2_2Q=0` (`FNX_L2_DYN=2`) | Opt-in `L2_2Q=1` (`K=8`) |
|---|---|---|
| Decode (generation only, mean of 6) | **81.28 tok/s** (fastest slot **87.4**) | **81.45 tok/s** |
| Decode, one round | 1.75 tok / **21.49 ms** | 1.78 tok / 21.85 ms |
| Prefill (10K-class cold) | **1,431.5 tok/s** | **1,449.1 tok/s** |
| Prefill fixed overhead (5 read) | **277.0 ms** | **249.0 ms** |
| 2Q commit | not engaged (no trades) | `bad = 0`, `commit_us = 233 µs` |
| engine major faults | `+236` | `+1,869` |
| `Xid` / segfault / OOM | 0 / 0 / 0 | 0 / 0 / 0 |

The two Decode means differ by 0.17 tok/s. `L2_2Q=1` turns a page-locked row over on every publish, so it
carries nearly eight times the major faults (236 -> 1,869), and the 28 ms it wins on the fixed Prefill part
does not make Decode faster. The recommendation stands: **run `L2_2Q=0`, and switch `L2_2Q=1` on only after
`--l2-2q-verify 1` passes on your own box**. `run.sh --dry-run` prints the env each shape expands to.

### The full audit after the fixes (`L2_2Q=1` + `FNX_L2_2Q_VERIFY=1` + `FNX_DEC_PROF=1`)

- Ten audits from `at arm` through `1800R`, both cards, every one of them **`exempt = 0 / new_bad = 0 /
  overlap = 0 / bad_size = 0 / free_list_bad = 0`**: the `rules=4` false positive is gone, so a fresh
  first-tier promotion is no longer retired.
- `committed = 579`, `bad = 0`, `commit_us = 260 µs`.
- `dyn_draft`: no reset on a reused conversation turn (swaps 7 -> 4), and the CJK vocabulary frame stayed.
- **76.59 tok/s** with the audit and the instrumentation in place; 81.0 tok/s over the later runs.

## How the measurement progressed (rev.15 / L2 tier)

| Phase | 10K-class cold Prefill | Decode | Content |
|---|---|---|---|
| rev.15-M1b (2 cards) | 360.7 tok/s | 28.6 ms a round | instrumentation only. Of 5,250 ms per pass, 4,255 ms `enqueued` = waiting on the OCuLink copy of 10,938 MiB x 2 Host-spilled experts |
| rev.15-M2a | - | 56.51 tok/s / 28.79 ms | the third card reserved as the L2 tier (arena 7.88 GiB / selftest ok / pinned H2D 37.70 GB/s) |
| rev.15-M2b-1 | 426.0 tok/s (+18.1 %) | 55.00 tok/s / 29.59 ms | Prefill computed on the third card (reuses the existing IQ3_S kernels / 2 pinned streaming slots) |
| rev.15-M2b-1 (zero-streamed fix) | 729.6 tok/s (+71.3 %) | 55.00 tok/s / 29.59 ms | card 0/1 experts **0 MiB copied in** / 10,938 MiB on the tier |
| rev.15-M2b-1t | 832.7 tok/s (+14.1 %) | - | four streamed slots with a 2-layer lookahead / the 16-column chunked GDN variant / a 4,096-row pass checked to fit |
| rev.15-M2b-1u | 832.2 tok/s | 54.31 tok/s | streamed slots split by what one layer needs / a dedicated addend lane / the `FNX_L2_PF_TIMING` breakdown |
| rev.15-M2b-1v | 988.1 tok/s (+18.7 %) | 54.62 tok/s | chunk rows moved onto a third-card-only lane / a per-card addend event / the two GPU generations run overlapped |
| rev.15-M2b-1w | **1,099.4 tok/s (+11.3 %)** | 55.04 tok/s / 28.82 ms | addends come back as f16 rows (Host relay 1,920 -> 960 MiB per card and pass) / card 0 marks its rows before the router |
| rev.15-M2b-2 (measured) | 895.1 tok/s (`FNX_L2_DEC=1`) | **55.46 tok/s / 28.42 ms** | 5 of 5 passes, no Xid, no ring error; the third card answered 82,252 of 82,432 requests (card 0 / card 1 symmetric), 0 retires |
| rev.15-M2c-arch | **1,410.3 tok/s (+71 %)** | - | the MoE MMA picks its instruction width by device arch (`sm_120` uses `HMMA.16816.F32`); `tier compute` about 1,912 -> 279 ms |
| rev.15-M3-1 (three measured runs) | 1,419.4 / 1,432.3 / 1,418.3 tok/s | 50.15 / 51.99 / **51.48 tok/s** | the page-locked Host originals of the experts resident in the arena are handed back one layer at a time (1,713 / 3.38 GiB, 2,622 / 5.26 GiB, 2,563 / 5.14 GiB); major faults 454.5 -> 344.0 per s |
| rev.15-M3-1b (production server) | - | short round trips ok | a tail pass shorter than `MAXT` = 16 rows also falls back onto the tier instead of reading a handed-back original; 2,620 experts / 5.25 GiB returned alongside `MLOCK_MAX_GIB=10` |
| rev.15-M3-2 step 1 (three measured runs) | **1,445.4 tok/s (+2.5 %)** | **52.25 tok/s / 30.24 ms** | at the pass boundary the most-routed experts are swapped one-for-one with the arena; coverage in the 10K prefill band **15.0 % -> 23.4 %** and in the decode band **12.7 % -> 16.4 %**, `5 tok fixed` 293.0 -> 248.0 ms, major faults 411.2 -> 399.3 per s; `VERIFY=1` matched 640 pairs across 10 of 10 boundaries (0 mismatch) |
| Phase 9 (through `cd0d903c6`) | - | - | share one expansion of an expert weight block, 16-byte word reads, the q/k/v gate; the bodies of the existing kernels were left untouched, only new code was added |
| Phase 10 (2Q) | contributes to the 84.11 tok/s side | `wait_l3` halved | `commit_us = 0.28 ms`, `bad = 0`; the periodic line separates `no_frame` / `no_piece` / `no_post` / `verify_us` |
| Phase 11 (`dyn_draft`) | as above | follows the language as it turns | first swap `29.3 % -> 100.0 %`, `gather_us = 0.43 ms`, every row `verify=ok`, zero recaptures |
| Hardening (`9a6c44e88`) | 1,431.5 tok/s (recommended `L2_2Q=0`) | **81.28 tok/s / 21.49 ms** | the slot-table audit reads the one row a slot owns, a page-locked row goes back at the size that lent it, a reused read keeps its language; full audit `exempt=0 / new_bad=0`, `bad=0`, Xid 0 |

## What landed after Commit 46 (`xmoe_rw` integration and the RW walk)

`git log` is the timeline; this section only pulls out the progress that touches the RW side, each line
quoting what that commit message measured. Everything sits behind a switch that is off by default, and
off is still every byte of the previous behaviour. The cover summary is
[`README.md`](README.md); the RW implementation detail is [`xmoe_rw/README.md`](xmoe_rw/README.md).

| Commit | Added / fixed | Measured (as recorded in that commit message) |
|---|---|---|
| `67115c5a2` | The tier keeps trading while its card is lent out; `L2PROMOTE` and `POST /v1/l2/promote` gained `mode=empty`, a hand-back that remaps the banks without pouring the old weights back | `terminal/serve/test_l2_tier.py` covers both hand-back modes end to end |
| `9e7acb61a` | Only the draw that stepped the tier down may hand it back (a stranger's promote is refused with one `L2 promote: refused` line); a chapter cycle steps down after its outline and returns `mode=empty` the moment its picture is out | 33 tests added to `serve/test_images_chapter_jit.py`; the whole serve suite **3229 PASS** (24 skipped) on CPU, no CUDA device, the running server untouched |
| `ba780a1d2` | The tier names the experts it just fired (`warm_experts`, `JIT_WARM_CAP 16`), so a fork can start warm instead of cold | `warm_experts` / `fired_experts` are accepted as request-only keys, never configuration |
| `3e77df812` | Xid 13, step one - the drop kills the alias it freed; both 2080 Ti were reading one dead UVA | CPU desk test 10 sections, `-Wall -Wextra` with no warnings, `healed_total = 21` / `unnameable_total = 0`, and `cuobjdump --dump-resource-usage -arch sm_75` **byte-identical** to `ba780a1d2` |
| `9a0d0e955` | Xid 13, step two - 2Q stands down while the arena is out, the card streams are joined before a page-locked pair is written to nullptr, and an L1 seat whose copy was skipped is never published | `cuobjdump` still 7516 lines, **0 diff lines** across every `k_moe_*` / gemv / gemm; only the four guarded kernels moved, and only registers (`k_dmz_commit` 25 -> 26, `k_dmz_commit_tail` 24 -> 28; `k_cache_copy` 34 and `k_cache_copy_tail` 42 unchanged). Three serve modules 94 tests OK; ten loops plus the full 8002 run finished with no Xid and no NVRM line |
| `5d350a5ad` | Xid 13, step three - a released pick handed its stage frame back twice (a ghost stayed on `g.pend`), and `take_land()` compared a free-list position against a row cap (22,307 `no_land` answers in 3,000 rounds) | the host-only walk of the policy failed 3 times (exit 3) before the fix and prints ok after it; `l2_table_guard_test`, `l2_bank_pick_test` and `expert_residency_test` pass with 0 failures; `cuobjdump` **0 differing lines of 7516**; `FNX_L2_2Q=1` over ten loops and the full 8002 run finish with no Xid and no NVRM error |
| `83bfaeeb7` | `progressive_rerender` - six knobs resolved through three faces (config / env / API), the two worker commands `rerender_chapters` and `post_chapter_evolve`, and a shipped picture that is always `teacher_blend 0.0` | a walking story logged `frames total = 18` (4 originals, 14 revisions), every re-draw at `teacher_blend 0.0` on the single fork `F00002`, and **every** tier hand-back in the ledger `mode="empty"`; `test_web_inline_pictures` 33 tests OK, including a node run of the real `app.js` |
| `fd8c55dff` | A re-draw is only ever asked while the tier is down (the lease order had handed revisions a 5070 with 132 MiB free, which answered `OutOfMemoryError`) | six-module serve suite **208 OK** (1 skipped) in 69.458 s, five balanced demote / promote pairs for a four-chapter walk |
| `2e852d341` | One reader for a slot name (the engine's `"L0/E86"` against a pin's `"[0, 86]"`); each chapter is re-aimed at the eight pinned seats, and a graduation no longer ends the walk | `tests/test_progressive_pin_slot_rewrite` 11 OK; the 17-module related suite **264 OK** in 213.242 s (CPU) |
| `94c1cdbe9` | `xmoe_rw` bundled by `git subtree`, so engine / serve / RW / installer live in one monorepo | the serve layer talks to it over one NDJSON pipe, so this server never imports `torch` |

## Reading the diagnostics

The 2Q periodic line (`engine/src/split/src/l2_offload.cu:488-491`):

```
fnx: l2: 2q: rounds=600 staged=2140 committed=2096 deferred=44 no_land=38 no_frame=12 no_piece=4 no_post=0 bad=0 commit_us=0/1 verify_us=3/9 verify=off
```

- `no_frame` / `no_land` / `no_piece` / `no_post` split up why an offer did not become a trade
  (`engine/src/split/src/l2_offload.cu:414-418`): `no_frame` is the share that found the K frames
  full (with delay 1 that is at most 2K over two rounds), `no_land` is missing pinned rows,
  `no_piece` is the host side failing to describe an expert, `no_post` is a copy that failed.
- `commit_us` is **the publish path with no verification in it**, and `verify_us` is the
  `FNX_L2_2Q_VERIFY` folding alone (`engine/src/split/src/l2_offload.cu:419-420`). Both print as
  `avg/max`, so the pure cost in production (`VERIFY=0`) is just `commit_us`.
- Once `bad` is 1 or more, the mismatched bytes are reported on one line and 2Q is given up for
  the rest of the run (`fnx: l2: 2q: off: ...`).

With `FNX_L2_2Q_VERIFY=1` there is also an audit of **the pointer tables a card reads**, once at `arm()` and
then every 200 rounds. It waits for the card at a standstill, so it lands in `verify_us` and never in
`commit_us` (`engine/src/split/src/l2_offload.cu:955-958` and `engine/src/split/src/l2_offload.cu:1737-1742`;
the audit itself is `engine/src/split/src/l2_offload.cu:542`).

```
fnx: l2: 2q: audit: card 0 entries=8192 free=256 bytes=96.5 MiB overlap=0 bad_size=0 free_list_bad=0 exempt=0 new_bad=0 audit_us=1180 (at arm)
fnx: l2: 2q: audit: card 0 entries=8192 free=312 bytes=96.5 MiB overlap=0 bad_size=0 free_list_bad=0 exempt=0 new_bad=0 audit_us=1204
```

- `entries` / `free` / `bytes` size the pinned-row ledger. `overlap` counts addresses claimed by two entries,
  `bad_size` counts entries whose size is not one a layer of this model could have asked for, and
  `free_list_bad` sums a double-registered, missing or already-used index in the free list
  (`engine/src/split/src/l2_offload.cu:601-636`).
- The tables are checked against four rules (`engine/src/split/src/l2_offload.cu:523-535`): gate/up and down
  may not name a place on one side and nothing on the other; an expert holding a first-tier slot must be read
  from **the row that slot owns**; the down slice must begin at its defined offset after the gate/up slice; and
  no expert may be homeless (no slot, no arena seat, no page-locked row). Slot numbers count over every pool at
  once while `pool[p]` is one separate array per pool, so the only address a table may hold is
  `pool[p] + (slot - s0[p]) * slot_bytes[p]` - the place `engine/src/split/src/kernels.cu:1868` reads from.
  Another row inside the same pool is a different expert's slot, so it is rejected.
- `exempt` is what the first audit at `arm()` (the line ending ` (at arm)`) already found: that is the model's
  own arrangement, so later audits do not count it (`engine/src/split/src/l2_offload.cu:537-541`). A check that
  works leaves it at 0; a non-zero count means the audit was reading the wrong window, so suspect it before
  believing `new_bad`. A `new_bad` above zero means an address nobody can explain appeared after arm: one line
  is printed and 2Q stands down
  before publishing anything
  (`fnx: l2: 2q: off: an audit of the tables a card reads found a pointer it cannot explain`).

The `dyn_draft` startup and swap lines (`engine/src/split/src/engine_common.cu:1535` and
`engine/src/split/src/engine_common.cu:1752-1754`):

```
fnx: mtp: dyn_draft: on M=98304 M_card=49152+49152 meta=server-tokens vocab=248320 cards=2 verify=on
fnx: mtp: dyn_draft: swap #3 M_card=49152+49152 scripts=cjk_symbol+han+kana cover_before=29.3% -> after=100.0% reason=scripts miss=n/a gather_us=432 verify=ok
```

- `reason=scripts | prompt | decode` says which of these fired: a change in the script mix, the
  prompt coverage, or the miss rate during Decode. `miss` carries a number only when Decode
  triggered it; otherwise it is `n/a`.
- `meta=...` is where the vocabulary classification came from (`server-tokens` = server.py built
  it from the tokenizer, `gguf` = the tokenizer inside the GGUF, `seed` = the draft vocab at
  startup). With none of the three it is fail-closed and stays `off`
  (`engine/src/split/src/dyn_draft.hpp:74-79`).
- A verification mismatch prints one `fnx: mtp: dyn_draft: off: swap #N verify=bad: ...` line and
  steps down after putting the diff back.

## Troubleshooting

- **It stops during the collective setup**: with `CUDA_LAUNCH_BLOCKING=1` set, the NCCL setup
  hangs (measured waits over 210 s). `run.sh` refuses it with `rc 65`, and `--force` does not let
  it through. Check the shell with `env | grep CUDA_LAUNCH_BLOCKING`.
- **It says there is no NCCL**: `pip install nvidia-nccl-cu12`, or conda's `nccl`, or point your
  own library at it with `STRATA_TP_NCCL_LIB=/path/to/libnccl.so.2`. To stop the search entirely,
  `NCCL_LIB = none` (the engine dlopens it itself).
- **Not enough VRAM (`rc 61`)**: the two promises are checked on their own. The `GPUS` pool cards are held to
  `VRAM_RESERVE`, the tier card to `L2_RESERVE_GIB` plus a 0.5 GiB arena margin (2.5 GiB when nothing was
  named), so a 12 GB tier beside a one-card L1 with a reserve above 10 GiB no longer fails a promise it was
  never the subject of (`scripts/tp/run.sh:723`). If it still stops: lower `VRAM_RESERVE`, or drop
  `DYN_DRAFT_M` to 49152 / 32768. `L2_GIB` / `L2_RESERVE_GIB` also adjust what the third card takes, and
  `run.sh --check` measures the free VRAM per card and prints one line.
- **The memory cap stops it (`rc 62`)**: what is judged is the **allowance the cap leaves the engine**
  (`min(MemAvailable, MEM_CAP_GIB - (MemTotal - MemAvailable))`), not whether free RAM is under the cap. On a
  61 GiB box with `MemAvailable = 51 GiB`, a cap of 55 leaves 45 and starts as is; only a cap above what is
  installed, such as 64, stops as a typo. A default cap that stops while a production server holds the RAM is
  correct - free some or raise it, then read the `allowance` line of `run.sh --check`.
- **`Xid 13 (Out Of Range Address)`**: this is printed by the driver, and it was seen once in a long production
  run with 2Q on (measured note in the Phase 10 section). First move: drop `L2_2Q` (back to the default). To
  tell the two shapes apart while keeping it on, add `--l2-2q-verify 1` and watch for `bad=0` and
  `commit_us < 1 ms`, and for the audit line keeping `new_bad` / `overlap` / `bad_size` / `free_list_bad` at
  zero. While the audit prints zeros the host-side ledger is fully explained; a driver-side fault is not
  something the host can see.
- **A box where no cgroup can be made**: leave `USE_CGROUP = auto` and it falls back to a soft cap
  by itself. With no `systemd-run --user` (container, cgroup v1, no user systemd) setting `on`
  stops it with `rc 4`.
- **memlock limit and major faults**: with a low `ulimit -l` the expert ledger cannot be
  page-locked, major faults pile up and Decode slows down. `MLOCK_MAX_GIB` is chosen inside that
  limit, and `install.sh` reads `ulimit -l` to compute it. Raising `memlock` in
  `/etc/security/limits.conf` is the real fix.
- **The port is taken (`rc 64`)**: move with `--port` or `PORT`. Measuring beside a running server,
  without dropping it, is how this fork is operated.
- **No split engine found (`rc 3`)**: `install.sh` builds into `build-tp/src/split/`. To place the
  binaries under `engine/`, use `install.sh --deploy` (atomic temp -> mv). Replacing an existing
  binary there needs `--force`.

## Uninstall / going back to upstream behaviour

Every added feature is off by default, so **deleting the config returns the upstream run**.

```bash
rm -f strata-tp.conf strata-tp.run.json strata-tp.log   # what the launcher made (all untracked)
rm -rf .venv-tp build-tp                                # the venv and the build tree
```

If `engine/strata-split-*-sm<arch>` was placed with `--deploy`, `git clean` or a rebuild removes
it (an upstream build overwrites it and you are exactly upstream). The engine source diff stays,
but a run that sets no `FNX_*` at all keeps zero extra reservations, zero extra branches and zero
extra VRAM.

## Rebuilding

This is the command `install.sh` assembles (`--dry-run` prints it verbatim; adding `--deploy`
places the result into `engine/strata-split-N-sm<SM>` with an atomic temp -> mv).

```bash
cmake -S engine -B build-tp -G Ninja -DCMAKE_BUILD_TYPE=Release \
  "-DCMAKE_CUDA_ARCHITECTURES=75;120" \
  -DSTRATA_ENABLE_CUDA=ON -DSTRATA_BUILD_SPLIT=ON -DSTRATA_SPLIT_CARDS=2 \
  -DSTRATA_SPLIT_ARCH=75 -DSTRATA_SPLIT_FAT_ARCHS=120 -DSTRATA_BUILD_TESTS=OFF \
  -DSTRATA_SPLIT_PF_JOB=64 -DCMAKE_CUDA_RUNTIME_LIBRARY=Shared
cmake --build build-tp --target strata-split-2 -j 12
```

On a box without `ninja` the generator falls back to `Unix Makefiles` automatically.
`STRATA_SPLIT_ARCH` is the **oldest** capability among the cards it will touch and
`STRATA_SPLIT_FAT_ARCHS` the rest, so one single binary runs natively on every card (no PTX JIT).
`STRATA_SPLIT_CARDS` is one of 1 / 2 / 3 / 4 / 6 / 8. The `1` build is `strata-split-1` (one L1 card
plus a booster): no ring and no collective are compiled in at all. A one-card-L1 box therefore
builds `-DSTRATA_SPLIT_CARDS=1` with `--target strata-split-1`, which `install.sh --mode l1+booster`
assembles for you.

`engine/strata-split-*-sm75` (116 MB each) exceed GitHub's 100 MB limit and are therefore **not
tracked by git** (`.gitignore`). They are absent from a fresh tree, so the build or `--deploy` of
`install.sh` is what puts them there.

## Where the changes are

- `scripts/tp/tp_common.sh` - shared GPU / NCCL / cgroup / memory resolution (`tp_find_nccl()` stops looking when `NCCL_LIB=none`)
  - bandwidth and roles: `tp_pcie_chain()` / `tp_pcie_eff()` (the card's own `max_link_*` minimised, per field, against the bridge above it -> effective PCIe), `tp_pcie_rows()` / `tp_pcie_sysfix()` / `tp_pcie_label()` (generation and width -> GB/s, plus the `slot-limited` label), `tp_mem_bw_rows()` (VRAM bandwidth from CUDA attributes only), `tp_role_rows()` / `tp_role_units()` / `tp_score_of()` / `tp_pick()` / `tp_role_plan()` (**memory-bandwidth-first** group scoring, mode choice, automatic `L2_PF`, the capacity floor), `tp_vram_reserve_gib()` (the reserve from the card count and the smallest card **of the decode pool**, so it agrees with the solver), `tp_sys_mem_mib()` (the `/proc/meminfo` answer a UMA card with `[N/A]` memory falls back on), `tp_host_ram_bw_gbs()` / `tp_host_ram_bw_dimm()` (machine RAM bandwidth from the DIMM table, the SoC name or `uname -m`), `tp_jobs_auto()` (jobs from free RAM), `tp_resolve_model()` (a split GGUF set inside `--model <dir>`)
- `scripts/tp/install.sh` - diagnosis, `strata-tp.conf` generation, cmake assembly, venv, `--deploy`
- `scripts/tp/run.sh` - priority resolution, preflight, cgroup, run config generation, starting the server
- `scripts/tp/run.sh --print-systemd` - a `systemd --user` unit on stdout (registers nothing, starts nothing, writes no file)
- `scripts/tp/strata-tp.conf.example` - annotated template with every knob
- `engine/src/split/src/l2_offload.{hpp,cu}` - the L2 arena, pinned staging, selftest, the Phase 10 2Q (`q2` namespace)
- `engine/src/split/src/l2_pf.{hpp,cu}` - Prefill on L2 (resident / streamed tier, slot overlap and its ordering invariants)
- `engine/src/split/src/l2_dec.{hpp,cu}` - the Decode merge onto L2 (exclusive 3-way routing, per-card slices, running beside the host worker)
- `engine/src/split/src/dyn_draft{_core.hpp,.hpp,.cu}` - the determinism of Phase 11 and the one lightweight gather kernel used for the in-place swap
- `engine/src/split/src/engine_common.cu` - building `dyn_draft` at startup and swapping at the quiescent boundary
- `engine/src/split/src/prefill.cu` - zero-weight masking, the addend hand-off, pass progress, prompt shape observation
- `engine/src/split/src/moe.cuh` / `hc.cuh` / `kernels.cu` - the Phase 9 sharing, 16-byte words, the q/k/v gate (existing bodies untouched)
  - one card: the allow-list and `strata-split-1` target in `engine/src/split/CMakeLists.txt`, `k_att_own` / `k_ring_local` in `kernels.cu` (generated only under `#if FNX_NCARD == 1`; the code and register counts of the two-or-more-card builds do not change by one bit), the ring wiring in `engine.cu` behind `if constexpr (NCARD > 1)`, and the budgets, indices and `Pend` initialisation in `card_split.hpp` / `model.hpp` / `card_check.hpp` / `prefill.cu` / `l2_dec.cu` / `l2_offload.cu` measured against a single card
- `engine/src/tpopt/` - the wait guard (`WaitGuard`) and peer synchronization
- `engine/src/split/src/hip/rccl_dl.hpp` - dlopen candidates reduced to generic names (a local NCCL comes from `FNX_RCCL_LIB`)
- `terminal/serve/server.py` and `terminal/tools/dyn_draft_meta.py` - write the vocabulary classification from the tokenizer once (`FNX_DYN_DRAFT` = 0 leaves the environment alone)
- `terminal/serve/images.py` - the RW side of request resolution (the three faces of `xmoe_rw_*` keys and `XMOE_RW_*` variables, `xmoe_rw_dir` = `auto` resolving the bundled `<repo>/xmoe_rw`, the L2 step down and the `mode=empty` hand-back, the chapter cycle's progressive re-draw and revision billing)
- `terminal/serve/web/` - the image-settings toggles (progressive re-render among them, ten locales); `xmoe_rw/` ships by `git subtree`, so nothing has to be cloned twice
- Checks: `tools/check --only docs` (relative links inside the repository) plus the bundled source guard and shutdown-protocol checks

## Operational rules

- Never drop a running server (measurement binds another port, and `run.sh` only stops the tree it started itself).
- Do not run GPU-occupying experiments (builds run under `nice`; the on-hardware bench is run by a human).
- No personal environment paths (a user's home directory and the like) inside `engine/src`.
