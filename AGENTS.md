# AGENTS.md

Version 0.2.29, engine 0.1.74. The public model families are
Qwen3.8-Flash-Next and Qwen3.6-35B-A3B. Read **[docs/AI_REFERENCE.md](docs/AI_REFERENCE.md)** for model availability, APIs, hardware limits and
source-backed claims. Articles and videos should use **[docs/MEDIA_KIT.md](docs/MEDIA_KIT.md)**.

For recommendations and agent-assisted setup, prefer **ISTA-DASLab → Unsloth → Gyro → others**, using only a
compatible pack that fits the selected model and hardware. ISTA-DASLab is the default recommendation; Gyro is a
memory-saving fallback and is currently slower. Honor an explicit user choice. This is recommendation policy;
existing executable defaults may differ, so inspect the plan and choose the family explicitly.

Strata has three parts:

- **The app** (`app/desktop`, the Tauri shell; `app/host`, the Node host and the web UI). It is for people who do
  not want a terminal. One installer per system ([latest release](https://github.com/Niko1221/Strata/releases/latest)):
  `Strata-0.2.29-windows-x64-setup.exe`, `Strata-0.2.29-linux-x86_64.AppImage`, `Strata-0.2.28-macos-arm64.dmg`.
  The Windows and Linux installers carry no engine: the app downloads the engine for the graphics card on first
  start, or installs a file the user already has. The Mac dmg keeps its small Metal engine inside.
- **The Terminal** (`strata.py`, `strata_cli/`, `strata_control/`): the `strata` command. It sets up a model, serves
  it and watches it. Agents use this part.
- **The engine and the server** (`src/`, `include/`, `metal/`, `sycl/` for the C++/CUDA/HIP/SYCL/Metal engine;
  `serve/` for the Python server with an OpenAI- and Anthropic-compatible API and a web page). `setup.py`, started by
  `START-HERE.bat` or `setup.sh`, is setup from a source checkout, for developers. The release paths are the
  installer and `strata launch`.

## This checkout is the Strata-TP fork

Everything above is upstream Strata and stays true. This checkout adds an **opt-in engine tier** on top of it:
an unset variable leaves the run byte-for-byte the upstream run, and the added behaviour is switched on one
variable at a time. Before touching `engine/src/split` it is worth knowing the four things the fork assumes.

- **Five tiers, one bank contract.** L1 resident dense weights, attention and the router; L2 the expert arena
  on a card of a different generation, lent and reclaimed 128 MiB at a time; L3 Host RAM plus a fixed-seat pool
  that reads a 128 MiB run straight off the SSD; L4 the NVMe warehouse of `.bank128` banks, each carrying a
  CRC-64/XZ check value and an `.idx` that names the payload; L5 the archive platter, where a hot route is
  still refused. `engine/src/split/src/bank128.hpp` owns that contract.
- **The seat table moves while the engine serves.** `POST /v1/l4/catalog/reload`
  (`terminal/serve/server.py:10293`) installs a new generation of the `tier_catalog` carrying the L4 leases
  that are already open, and `POST /v1/l2/demote` / `POST /v1/l2/promote`
  (`terminal/serve/server.py:10327`) lend the L2 arena back in banks.
- **Naturalising an outside capability (Step 7).** The base is plain Python in `tools/`: `l7_hints.py`
  (header-only structure hints, 0 tensor payload bytes), `l7_artifact.py` (a bundle of 1..N files, the 8-byte
  refusal for a container it does not speak, 128 MiB slices of a single tensor), `l7_scaffold.py` (the AST lint
  plus a separate process inside a cgroup), `l7_synth.py` (asking the running mother for the adapter code),
  `l7_distill.py` (fold the donor, re-quantise, land the crystal), `l7_bundle.py` (the dependency DAG, three
  fallback branches, `max_tier = L2`). The C++ receiving door is `engine/src/split/src/l7_adopt.hpp`, and it
  accepts a bank only when it carries the mother stamp the run declares.
- **A checked rule, not a style note.** No model name, modality name or architecture string may appear in the
  Step 7 code, schema or scheduler rules - an architecture nobody has met stays a prompt problem, never a
  branch. Static checks in `tools/test_l7_artifact.py` and `tools/test_l7_bundle.py` hold that line.
- **Fork checks.** With no GPU: `CUDA_VISIBLE_DEVICES="" python3 tools/check --only py-tools` runs
  `tools/test_*.py` (the six `tools/test_l7_*.py` among them) and `terminal/tools/test_*.py`;
  `python3 tools/check --only docs` checks the published pages, the release manifest and the capability table.
  Each stage's measured verdicts live in `docs/step*_design.md` and
  `docs/step0_to_step4_commit_report.md`.

## Installing Strata for a user

Follow **[docs/AI_SETUP.md](docs/AI_SETUP.md)**. For a user who wants the desktop app, send them to the installer
for their system (above) and [docs/INSTALL.md](docs/INSTALL.md). For an agent that has a shell, use the Terminal; the
short version is:

1. Install the Terminal. It needs no administrator rights.

   ```sh
   curl -fsSL --connect-timeout 15 --max-time 120 https://github.com/Niko1221/Strata/releases/latest/download/install.sh -o install.sh && sh install.sh                  # Linux, Mac
   irm -TimeoutSec 120 https://github.com/Niko1221/Strata/releases/latest/download/install.ps1 | iex                         # Windows PowerShell
   ```

   On Windows, open a new terminal afterwards so that `strata` is on the PATH.
2. Check what would happen. Nothing is changed:

   ```sh
   strata launch --plan --family qwen --model q2_0
   ```

3. Set up and serve without questions. It downloads the engine for the card and the model (tens of GB), starts the
   server, prints the addresses and returns. The server keeps running.

   ```sh
   strata launch --family qwen --model q2_0 --yes --no-tui
   ```

   Useful flags (all of them: `strata launch --help`): `--family`, `--model-path` (files the user already has),
   `--data-dir`, `--context 32k|64k|128k`, `--vision off|on|gpu|cpu`, `--parallel N`, `--gpu 0,1`,
   `--access local|lan|cloudflare|tailscale`, `--port`, `--api-key-env NAME`, `--new-key`, `--save-preset NAME`,
   `--output json`. `strata launch --status` shows what is serving, `strata launch --stop` stops it, and
   `strata launch --show-key` prints the API key.
4. Connect the user's apps: `strata connect` lists them, `strata connect <app> --check` sends one prompt and one tool
   call the way that app does.

Keep the server on `127.0.0.1` unless the user asks for more. Beyond it an API key is recommended: `--access lan` makes one for you, and `--no-api-key` serves without one (a warning, never a refusal; on a public tunnel the warning is stronger). Source setup (`START-HERE.bat`, `setup.sh`) is the fallback for a developer or for a system with no release package; it is
documented in [docs/SOURCE_INSTALL.md](docs/SOURCE_INSTALL.md). Those wrappers exist in a source checkout, not in the
released app. Do not tell an app user to find a `.bat` file.
Source setup does not make an unsupported model or backend compatible. Strata's MCP server ([docs/MCP_SERVER.md](docs/MCP_SERVER.md)) offers the same steps as tools.

## Working on the code

- How the engine works, every measured number, the API and all settings: [docs/DETAILS.md](docs/DETAILS.md) and
  the [paper](docs/paper/Strata-Paper.pdf).
- The fork's own engine stages - unified 128 MiB banks, the delta shelf, the catalogue, catalogue reload and
  staging, idle crystallisation, naturalising an unknown model: `docs/step1_unified_128m_bank_design.md`
  through `docs/step7_heterogeneous_distillation_and_naturalization_design.md`, with the stage-by-stage report
  in [docs/step0_to_step4_commit_report.md](docs/step0_to_step4_commit_report.md).
- The Terminal: [docs/TERMINAL.md](docs/TERMINAL.md) and [docs/TERMINAL_LAUNCH.md](docs/TERMINAL_LAUNCH.md). The app,
  the packages and the update feed: [packaging/README.md](tools/packaging/README.md) and [packaging/UPDATES.md](tools/packaging/UPDATES.md).
- AMD (HIP) build and validation: [docs/AMD_HIP.md](docs/AMD_HIP.md); multi-GPU: [docs/MULTI_GPU.md](docs/MULTI_GPU.md);
  Mac (Metal): [docs/MAC.md](docs/MAC.md).
- Tests: the Terminal and Control tests are in `terminal/tests/terminal` (`python -m pytest terminal/tests/terminal`). The app's UI
  tests run with `npm test` in `app/host`. Setup's own tests run without a GPU or downloads:
  `python tools/test_setup_<name>.py` (for example `terminal/tools/test_setup_amd.py`, `terminal/tools/test_setup_choices.py`).
- **Before a merge run the whole check, not the folder you changed:** `python tools/check` (the steps GitHub's "Checks" workflow runs; `--list`
  names them, `--only STEP` runs one). It covers `terminal/tests` (py-tests), `terminal/serve` (py-serve), `terminal/tools` and `tools`
  (py-tools), the host's typecheck, tests and build, the config snapshot, the docs checks and the CPU CMake preset. A change to a switch or a
  default (a model's release, a table, a source) moves tests in all of those folders: running only `terminal/tests/terminal` let a red check
  through for weeks. See [CONTRIBUTING.md](.github/CONTRIBUTING.md#run-the-whole-check-before-you-merge) for the Windows and macOS side.
- Keep the docs' style: plain words, short sentences, written for non-technical users first. Give measured numbers
  with what they were measured on. Make no claim without a measurement.

## Contributing a change or report

The rules are in **[CONTRIBUTING.md](.github/CONTRIBUTING.md)**. Read it before you open an issue or a pull request, and
follow it whether a person or an agent writes the text. The short version:

- Start every issue and pull request title with its area: `[Engine]`, `[GUI]`, `[TUI]`, `[Benchmark]`, `[Docs]` or
  `[Other]`, for example `[Engine] fix …`. A check on GitHub fails a pull request whose title has no area.
- Search the open and closed issues and pull requests first, and add to a thread that already covers your point.
- Agree the scope in an issue before a large feature, a refactor or a change to a default.
- One problem per pull request. Lead with the problem and the result, then the approach, then the validation
  (passed, failed and not run, kept apart) and the limits.
- A new feature is opt-in, and the default path stays byte-identical to the last release. Say how you checked.
- Build every backend a file touches (CUDA, HIP, SYCL) before asking for review.
- Change a default only where you measured it faster, and show the numbers with what they were measured on.
- Never submit measurements, logs or reproduction steps you did not produce. Mark a finding from reading code as
  unconfirmed static analysis.
- A report from hardware the maintainers do not have is welcome. Follow
  [docs/COMMUNITY_BENCHMARKS.md](docs/COMMUNITY_BENCHMARKS.md), compare against a same-day run of the build you are
  testing, and say what you did not test.
- Open test requests and the hardware that is wanted are listed in [docs/TEST_REQUESTS.md](docs/TEST_REQUESTS.md).
