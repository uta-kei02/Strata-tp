# Strata guides

**New here? Start with [Install Strata](INSTALL.md).** Download the one installer for your system (Windows, Linux or Mac), or install the Terminal with one line. Both use released engine packages. This documentation is for version 0.2.29.

**This repository is the Strata-TP fork of Strata.** Everything below still describes how a user installs and
runs Strata. What the fork adds on top - five tiers of memory under one 128 MiB bank discipline, a weight
catalogue re-read while the engine answers, an idle window that re-quantises rows into crystals, and a model
the engine has never met absorbed by a bridge the running mother writes for itself - is opt-in, off by
default, and described in [the project readme](../README.md) and the design records listed under
[Developers and contributors](#developers-and-contributors).

## Use Strata

| I want to… | Guide |
| --- | --- |
| Install or update | [Desktop app and Terminal](INSTALL.md) |
| Choose a model and check memory | [Models and quantizations](MODELS.md) |
| See which model runs on which hardware | [Model and hardware table](CAPABILITIES.md) |
| Start from the command line | [Terminal launch](TERMINAL_LAUNCH.md) |
| Connect a coding tool | [Tool connections](TERMINAL_LAUNCH.md#connect-your-apps-strata-connect) |
| Fix an install or startup problem | [Troubleshooting](TROUBLESHOOTING.md) |
| Check privacy, downloads and network access | [Safety and privacy](SAFETY.md) |

## Hardware

Use the guide for your GPU and operating system. Model and feature support can differ between backends.

| Hardware | Guide |
| --- | --- |
| NVIDIA RTX 20 / 30 / 40 / 50 | [Install](INSTALL.md#what-you-need) |
| AMD Radeon (RX and AI PRO R9700) | [AMD / HIP](AMD_HIP.md) |
| AMD Ryzen AI Max / Strix Halo | [Strix Halo](STRIX_HALO.md), [on Windows](STRIX_HALO_WINDOWS.md) |
| Intel Arc on Linux | [Intel Arc](INTEL_ARC.md) |
| Apple Silicon | [Mac / Metal](MAC.md) |
| More than one GPU | [Multiple GPUs](MULTI_GPU.md) |
| Two cards: one reads the prompt, one makes the answer (opt-in) | [Split serving](SPLIT_SERVE.md) |
| Older GPUs | [Experimental hardware](OLDER_GPUS.md) |

## Developers and contributors

- Fork engine work: the design records for [Step 5 - catalogue reload and staging](step5_dynamic_catalog_staging_design.md), [Step 6 - idle crystallisation and heterogeneous routing](step6_idle_quant_and_heterogeneous_routing_design.md) and [Step 7 - naturalising an outside capability](step7_heterogeneous_distillation_and_naturalization_design.md), the base in [`tools/`](../tools), and the stage-by-stage measurements in [the Step 0 - 4 report](step0_to_step4_commit_report.md)
- Step 8: [zero-boot cluster prefetch, non-stop online distillation and the two production routes](step8_zeroboot_cluster_prefetch_and_coding_design.md) - the Gate C runs, the measured `L2FOLD` / `L8TAP` hand-backs, and how port 8010 is run as `zeroboot-grow` with a 3 ms way back
- [Build or run from a source checkout](SOURCE_INSTALL.md)
- [Docker](DOCKER.md)
- [Contribution rules](../.github/CONTRIBUTING.md)
- [Community benchmarks](COMMUNITY_BENCHMARKS.md) and the [standard benchmark protocol](BENCHMARK_PROTOCOL.md)
- [How the engine works](HOW_IT_WORKS.md), [technical reference](DETAILS.md) and [Terminal reference](TERMINAL.md)
- [KVA: approximate prompt processing for the late layers (experimental, opt-in)](KVA.md)
- [App development](../app/host/README.md) and [packaging](../tools/packaging/README.md)

## AI tools and media

- [Install for a user](AI_SETUP.md)
- [Verified facts, model availability and API reference](AI_REFERENCE.md)
- [Articles and videos](MEDIA_KIT.md)
- [Repository instructions for agents](../AGENTS.md)

## Which instructions apply?

`strata launch` belongs to the installed Terminal. `START-HERE.bat`, `SETUP.bat`, `UPDATE.bat` and `setup.sh`
belong to a **source checkout**. Raw engine commands are a third interface. Their flags are not interchangeable:
Terminal launch uses `--gpu` and `--vision on|off`; source setup uses `--gpus` and `--vision yes|no`.

Release notes, design proposals and benchmark reports describe their named versions and machines. They remain
available as historical evidence; use the guides above for a new installation. A published result on one GPU
does not establish support or speed on every GPU.

## Writing a guide page

- Installation steps live in [INSTALL.md](INSTALL.md), source steps in [SOURCE_INSTALL.md](SOURCE_INSTALL.md). The public READMEs stay short.
- Check command examples against the parser and filenames against the release assets.
- A guide describes the current release. Version history, fixed bugs and superseded settings go in a closing
  **History / older measurements** section, in `docs/bench-results`, or in the release notes. Do not mix them into instructions.

Every guide page has this shape:

| Part | Content |
| --- | --- |
| Title | `# Name of the task or topic` |
| Purpose | One to three lines: what the page is for and who it is for |
| Quick start or Steps | The shortest working path, commands in code blocks |
| Details | `##` sections; option and flag lists as tables; short paragraphs |
| History / older measurements | Optional, last. Dated numbers only |

Label every measurement the same way, directly above the number or table:

> **Measured on:** hardware (GPU, CPU, RAM), model or set, Strata version, workload.
