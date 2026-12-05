#!/usr/bin/env bash
# scripts/tp/install.sh - build and set up the tensor-parallel split engine on any Linux + NVIDIA box.
#
# Run it from the repository root, straight after git clone:
#
#   ./scripts/tp/install.sh            # diagnose the box, write strata-tp.conf, build the engine, make a venv
#   ./scripts/tp/install.sh --check    # diagnose only: nothing is written, nothing is built
#   ./scripts/tp/install.sh --dry-run  # diagnose, then print the build and venv commands without running them
#   ./scripts/tp/install.sh --no-build # the setup (conf and venv) with no CUDA compile
#
# Options:
#   --check            report the box and the verdict, write and build nothing
#   --dry-run          the same report plus the exact commands, running none of them (always exits 0)
#   --no-build         skip the CUDA compile; the command it would run is printed so you can run it later
#   --sm <list>        compute capabilities to build for, oldest first ("75;120"). Default: this box, read from
#                      nvidia-smi. The oldest one becomes STRATA_SPLIT_ARCH and the rest become real SASS beside
#                      it through STRATA_SPLIT_FAT_ARCHS, which is how a box of two sm_75 cards plus one sm_120
#                      card gets a single executable every card runs natively.
#   --cards <list>     card counts to build executables for ("1", "2", "2;3"). Default: the placement this box
#                      gets, so a box of one decoding card plus one booster asks for strata-split-1 by itself.
#   --jobs <N>         parallel compile jobs. Default: what this box's RAM can afford, so a 128-thread box with
#                      16 GiB free does not launch 128 nvcc processes. The RAM free *right now* decides, not the
#                      RAM the box has: a server already using half of it halves the job count too.
#   --build-dir <dir>  the cmake build directory (default: build-tp, git-ignored, found by scripts/tp/run.sh)
#   --deploy           also copy each built engine to engine/strata-split-N-sm<SM>, atomically (temp then mv)
#   --config <path>    where strata-tp.conf goes (default: the repository root)
#   --force            overwrite an existing strata-tp.conf, and an existing engine a --deploy would replace
#   --skip-venv        do not make a venv; run.sh then uses the python3 on PATH (or STRATA_TP_PYTHON)
#   --python <path>    which interpreter makes the venv
#   --mode <m>         which role each card gets: auto (default), tp, tp+booster, l1+booster, single.
#                      auto tries every placement the cards could serve and keeps only the ones that pass the
#                      hard constraints (a toolkit that cannot build a card's architecture, a pool that has to be
#                      joined by NVLink or a shared switch, and enough VRAM free right now to hold the dense
#                      weights plus a required MTP head). What is left is scored on five axes: the pool's combined
#                      VRAM bandwidth and its link, the tier card's link, how the dynamic back channel behaves
#                      over it, how much of the model lands on cards instead of host RAM, and how fast that RAM
#                      reads. The cards worth decoding with get the decode pool; the card with the widest link
#                      gets the L2 expert tier and the Prefill traffic.
#                      An interactive run then offers the placements this box can actually serve, with its own
#                      recommendation on Enter; --yes, --check, --dry-run and a pipe never wait for an answer.
#   --preset <p>       recommended (default) also fills the performance switches this fork measured into the conf
#                      it writes; upstream leaves every one of them commented out: the same box, either run.
#   --model <path>     the model to put into the conf. A file, or a folder: a folder holding a split GGUF resolves
#                      to its first part (-00001-of-NNNNN), which is the file the engine opens.
#   --mtp <dir>        the MTP draft layer folder to put into the conf. Optional: without it the engine starts
#                      with drafting off, and DYN_DRAFT then has nothing to swap.
#   --host-ram-bw <GB/s> how fast this box reads its own RAM. The placement scores that as a fifth axis: every
#                      expert that fits on no card is streamed from host RAM once per decode round, so a narrow
#                      board (2-channel DDR4) is planned to keep more of the model on the cards than a wide one
#                      would. Read from the DIMM table when it can be; this is how to say so when it cannot, or
#                      when a stream benchmark knows better than any table.
#   --yes              ask nothing, wait for nothing: take the placement auto recommends.
#   --no-config        write no conf file at all (a build-only run, or a box configured by environment instead)
#
# What it works out on its own: the cards (index, model, VRAM, compute capability) come from nvidia-smi and their
# link situation from "nvidia-smi topo -m". Each card's PCIe path comes from pcie.link.gen.max and width.max
# (with sysfs behind them when that query withholds the numbers) and becomes a real bandwidth; each card's memory
# bandwidth comes from cuDeviceGetAttribute through ctypes, which allocates nothing and so is safe beside a
# server that is already answering. Two or three equivalent cards become a symmetric tensor-parallel pool; the
# roomiest group plus a card of another kind becomes a pool plus an L2 expert tier; two unlike cards, neither of
# which holds the model by itself, become one card that decodes and one booster beside it (strata-split-1).
# The memory ceilings come from this box's RAM and RLIMIT_MEMLOCK, the CUDA architecture from the oldest card the
# run will touch. Nothing is named after one particular machine: no product name, no fixed port, no folder path.
#
# Exit codes:
#   0   --check agrees that this box can build and run it, or --dry-run finished printing, or a real install worked
#   2   a bad argument
#   3   no placement: nvidia-smi answered nothing, or the cards this box has cannot serve the --mode that was
#       asked for, and --sm / --cards did not name a build target anyway
#   61  a CUDA build was asked for and the toolchain cannot do it (no nvcc, no cmake 3.24 or newer, no ninja and
#       no make, no g++)
#
# A missing NCCL is never a stop: strata-split loads libnccl.so.2 by itself when it starts
# (engine/src/split/src/hip/rccl_dl.hpp), so install.sh looks for one in the usual places and prints the command
# that gets one when it finds nothing. A CUDA toolkit AND NCCL are what a run needs; a compiler alone is enough
# to build.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
STRATA_HOME="${STRATA_TP_HOME:-$(cd "$HERE/../.." && pwd)}"

# shellcheck source=scripts/tp/tp_common.sh
. "$HERE/tp_common.sh"

die() { printf 'install.sh: %s\n' "$1" >&2; exit "${2:-2}"; }
note() { printf '%s\n' "$*"; }   # install.sh reports on stdout; only a warning goes to stderr
warn() { printf '[warn] %s\n' "$*" >&2; }
step() { printf '\n== %s\n' "$*"; }
# printed exactly as it would run, so a line block can be copied into a shell: an argument with anything a
# shell would take seriously (a ";" in an architecture list, a space in a generator name) comes out quoted.
cmd_line() {
    printf '    %s \\\n' "$1"
    shift
    local a i=0 n=$#
    for a in "$@"; do
        i=$((i + 1))
        case "$a" in
        *[!A-Za-z0-9_./=+:-]*)
            if [ "$i" -lt "$n" ]; then printf '      "%s" \\\n' "$a"; else printf '      "%s"\n' "$a"; fi
            ;;
        *)
            if [ "$i" -lt "$n" ]; then printf '      %s \\\n' "$a"; else printf '      %s\n' "$a"; fi
            ;;
        esac
    done
}
need_arg() {
    local target="$1" name="$2"
    shift 2
    if [ $# -lt 1 ] || [ -z "${1:-}" ]; then die "$name needs a value"; fi
    printf -v "$target" '%s' "$1"
}
usage() { sed -n '1,/^set -euo pipefail$/p' "$0"; }

CHECK=0; DRY=0; NO_BUILD=0; DEPLOY=0; SKIP_VENV=0; FORCE=0
SM_LIST=""; CARDS_LIST=""; JOBS=""; BUILD_DIR="build-tp"; CONF_OUT=""; PY=""
MODE="auto"; PRESET="recommended"; YES=0; NO_CONFIG=0; MODEL_IN=""; MTP_IN=""
RAM_BW_IN=""; SOLVER_RESERVE=""

while [ $# -gt 0 ]; do
    case "$1" in
    -h | --help) usage; exit 0 ;;
    --check) CHECK=1 ;;
    --dry-run) DRY=1 ;;
    --no-build) NO_BUILD=1 ;;
    --sm) shift; need_arg SM_LIST --sm "$@" ;;
    --cards) shift; need_arg CARDS_LIST --cards "$@" ;;
    --jobs) shift; need_arg JOBS --jobs "$@" ;;
    --build-dir) shift; need_arg BUILD_DIR --build-dir "$@" ;;
    --deploy) DEPLOY=1 ;;
    --config) shift; need_arg CONF_OUT --config "$@" ;;
    --force) FORCE=1 ;;
    --skip-venv) SKIP_VENV=1 ;;
    --python) shift; need_arg PY --python "$@" ;;
    --mode) shift; need_arg MODE --mode "$@" ;;
    --preset) shift; need_arg PRESET --preset "$@" ;;
    --model) shift; need_arg MODEL_IN --model "$@" ;;
    --mtp) shift; need_arg MTP_IN --mtp "$@" ;;
    --host-ram-bw) shift; need_arg RAM_BW_IN --host-ram-bw "$@" ;;
    --yes) YES=1 ;;
    --no-config) NO_CONFIG=1 ;;
    *) die "unknown argument \"$1\" (see --help)" ;;
    esac
    shift
done

case "$MODE" in
auto | tp | tp+booster | l1+booster | single) ;;
*) die "--mode takes auto, tp, tp+booster, l1+booster or single, not \"$MODE\"" ;;
esac
case "$PRESET" in
recommended | upstream) ;;
*) die "--preset takes recommended or upstream, not \"$PRESET\"" ;;
esac

# What the box reads its own RAM at is a placement input, not a display detail: hand it to every probe and to the
# solver through the same variable they already read, and refuse a value that is not a number so a typo cannot
# silently fall back to a guess while looking like a measurement.
if [ -n "$RAM_BW_IN" ]; then
    case "$(printf '%s' "$RAM_BW_IN" | tr -dc '0-9.')" in
    "" | .) die "--host-ram-bw wants a number of GB/s, not \"$RAM_BW_IN\"" ;;
    esac
    STRATA_TP_HOST_RAM_BW="$(printf '%s' "$RAM_BW_IN" | tr -dc '0-9.')"
    export STRATA_TP_HOST_RAM_BW
fi

[ "$CHECK" = 1 ] && [ "$DRY" = 1 ] && DRY=0
[ -n "$PY" ] && [ ! -x "$PY" ] && die "--python is not executable: $PY"

STOP=""   # the code --check reports: the first thing that would stop a real install

# ------------------------------------------------------------------- 1) the cards
# The card list, the sizes and the architecture all come from nvidia-smi; nothing here knows a product name. The
# P2P table is advice, not a gate: without NVLink the engine keeps working over its CPU hybrid TP path.
# The two bandwidth columns are what the placement is scored on, so they are printed next to the card they belong
# to: the PCIe number is the capable link (the running one when it is narrower), the VRAM number is the theoretical
# memory bandwidth the CUDA driver reports for that card. A probe that answers nothing prints "unknown" instead of
# a zero, because an unknown must never quietly lose a comparison to a card that happened to answer.
PCI_ROWS="$(tp_pcie_rows || true)"
MBW_ROWS="$(tp_mem_bw_rows || true)"
pcie_for() {
    local want="$1" i b gen wid cgen cwid egen ewid
    while IFS='|' read -r i b gen wid cgen cwid egen ewid; do
        [ "$i" = "$want" ] || continue
        tp_pcie_label "$gen" "$wid" "$cgen" "$cwid" "$egen" "$ewid"
        return 0
    done <<<"${PCI_ROWS:-}"
    printf 'PCIe unknown'
}
mem_for() {
    local want="$1" i clk bits gbps
    while IFS='|' read -r i clk bits gbps; do
        [ "$i" = "$want" ] || continue
        if [ -n "$gbps" ]; then printf '%s GB/s VRAM' "$gbps"; return 0; fi
    done <<<"${MBW_ROWS:-}"
    printf 'VRAM bandwidth unknown'
}
step "the cards on this box"
ROWS="$(tp_gpu_rows || true)"
if [ -n "$ROWS" ]; then
    printf '  %-6s %-34s %10s %6s  %-52s %s\n' index model "VRAM_MiB" arch \
        "PCIe (capable, running, or capped by its slot)" "memory"
    while IFS='|' read -r g nm mem sm; do
        printf '  %-6s %-34s %10s %6s  %-60s %s\n' "$g" "$nm" "$mem" "sm_$sm" "$(pcie_for "$g")" "$(mem_for "$g")"
    done <<<"$ROWS"
    PAIRS="$(tp_p2p_pairs || true)"
    if [ -n "$PAIRS" ]; then
        note "  p2p: $(printf '%s' "$PAIRS" | tr '\n' ' ') (a direct card-to-card link; NV18 is the widest)"
    else
        warn "  p2p: no NVLink between the cards. The run still works over the CPU hybrid TP path, it is just slower"
    fi
else
    warn "  nvidia-smi answered nothing: no driver, or no CUDA card the driver knows"
fi

# What the placement decision cost, in the machine's own numbers: the score of the pool that won, the link of the
# card that got the booster role, how much of the expert traffic each tier is expected to answer, and which cards
# the solver looked at and rejected. All of it comes out so a person can disagree with the machine about which card
# should decode - and then say so with --mode. The lines the shell planner cannot fill are simply not printed, so
# STRATA_TP_SOLVER=0 changes the answer without leaving blanks behind.
each_line() { # each_line <prefix> <multiline-value>
    local pre="$1" body="$2" ln
    [ -n "$body" ] || return 0
    while IFS= read -r ln; do
        [ -n "$ln" ] && note "$pre$ln"
    done <<<"$body"
}
report_plan() {
    note "  mode: $TP_REC_MODE, $PRESET preset"
    note "  plan: $TP_REC_WHY"
    printf '%s' "$TP_REC_SCORES" | tr ';' '\n' | while IFS= read -r s; do
        [ -n "$s" ] && note "  why:  $s"
    done
    if [ "$POOL_L2" = none ]; then
        note "  no expert tier: every visible card does tensor parallel (L2_GPU in strata-tp.conf adds one)"
    else
        note "  L2_PF would be $TP_REC_L2_PF: $TP_REC_L2PF_WHY"
        # The resident-only tier is the one case where the loader can skip host RAM entirely, and it matters on
        # exactly the box this plan is for: a small L1 beside a big warehouse. Say so, so the RAM number in the
        # next section is not a mystery.
        if [ "$TP_REC_L2_DIRECT" = 1 ]; then
            note "  L2_DIRECT_LOAD would be 1: the tier's experts go straight into its arena, they never enter \
page-locked RAM"
        fi
        [ -n "$TP_REC_BACKCHANNEL" ] && note "  back channel: $TP_REC_BACKCHANNEL"
    fi
    if [ -n "$TP_REC_COVERAGE" ]; then
        note "  fit:    $TP_REC_COVERAGE, about ${TP_REC_TROUND:-?} ms per decode round"
    fi
    if [ -n "$TP_REC_BASIS" ]; then
        if [ "$TP_REC_BASIS" = installed ]; then
            note "  room:   nothing on this box had enough VRAM free while the rest of it runs, so the cards were planned against their installed VRAM; free the desktop or add a card before trusting a tight fit"
        else
            note "  room:   every card was planned against the VRAM actually free right now${TP_REC_RESERVE:+ \
(${TP_REC_RESERVE} GiB kept per L1 card for weights, MTP head and KV)}"
        fi
    fi
    [ -n "$TP_REC_SPARE" ] && note "  spare:  card $TP_REC_SPARE is not in this plan: leave it idle or serve a second port with it"
    [ -n "$TP_REC_POOL_RANKED" ] && note "  tier next time: $TP_REC_POOL_RANKED, in the order they would be worth adding to the tier once the engine can use more than one"
    if [ -n "$TP_REC_EXCLUDED" ]; then
        local ex_i ex_why
        while IFS='|' read -r ex_i ex_why; do
            [ -n "$ex_i" ] && warn "  skipped: $ex_why"
        done <<<"$TP_REC_EXCLUDED"
    fi
    each_line "  note:   " "$TP_REC_NOTES"
    each_line "[warn] " "$TP_REC_WARNS"
    return 0
}
take_plan() {
    if tp_role_plan "$MODE"; then
        POOL="$TP_REC_GPUS"; POOL_L2="$TP_REC_L2"; POOL_CARDS="$TP_REC_CARDS"
        POOL_SM="$TP_REC_SM"; POOL_FAT="$TP_REC_FAT"
        # How much of each card has to be kept out of the expert arena is a promise about the model, not about the
        # shape of the run. The solver sized it from the weights, the required MTP head and the context asked for;
        # the shell rule behind it only knows how many cards there are. One number has to be the answer, and it is
        # the one that knows what is being loaded - so the solver's reserve is what the conf gets, and the shell
        # keeps its own number only for the boxes the solver could not speak for.
        if [ "$TP_REC_PLAN_SRC" = solver ] && [ -n "$TP_REC_RESERVE" ]; then
            SOLVER_RESERVE="$(awk -v v="$TP_REC_RESERVE" 'BEGIN { printf "%.2f", v + 0 }')"
        else
            SOLVER_RESERVE=""
        fi
        REC_OK=1
        return 0
    fi
    POOL=""; POOL_L2="none"; POOL_CARDS=""; POOL_SM=""; POOL_FAT=""
    SOLVER_RESERVE=""
    REC_OK=0
    return 1
}

# The interactive choice, and only when a person is actually watching: --yes, --check, --dry-run and anything
# piped or scripted never wait. The recommended placement is the first line and lands on Enter, and the list only
# ever offers the placements the cards on this box could really serve.
ask_mode() {
    local ans n=0 k why
    note ""
    note "  how should these cards be used?"
    while IFS='|' read -r k why; do
        [ -n "$k" ] || continue
        n=$((n + 1))
        if [ "$n" -eq 1 ]; then
            printf '    [%d] %-12s %s\n' "$n" "$k (Enter)" "$why"
        else
            printf '    [%d] %-12s %s\n' "$n" "$k" "$why"
        fi
    done <<<"$TP_REC_CHOICES"
    printf '  choice [Enter = %s]: ' "$TP_REC_MODE"
    read -r ans || return 0
    ans="${ans//$'\r'/}"
    [ -z "$ans" ] && return 0
    case "$ans" in *[!0-9]*) die "--mode wants a number from that list, not \"$ans\"" ;; esac
    n=0
    while IFS='|' read -r k why; do
        [ -n "$k" ] || continue
        n=$((n + 1))
        if [ "$n" = "$ans" ]; then MODE="$k"; return 0; fi
    done <<<"$TP_REC_CHOICES"
    die "there is no choice number $ans on this box"
}

POOL=""; POOL_L2="none"; POOL_CARDS=""; POOL_SM=""; POOL_FAT=""; REC_OK=0
TP_PRESET="$PRESET"
if take_plan; then
    report_plan
    if [ "$MODE" = auto ] && [ "$YES" = 0 ] && [ "$CHECK" = 0 ] && [ "$DRY" = 0 ] && [ -t 0 ] && [ -t 1 ]; then
        wanted="$TP_REC_MODE"
        ask_mode
        if [ "$MODE" != auto ] && [ "$MODE" != "$wanted" ]; then
            if take_plan; then
                report_plan
            else
                die "  no card plan: ${TP_REC_WHY:-that placement needs cards this box does not have}" 3
            fi
        fi
    fi
else
    # auto means "use whatever these cards can do", so a box that answers nothing is a warning and the plain
    # upstream defaults stay in charge. A named --mode is a promise: when the cards cannot keep it, say so and
    # stop (rc 3) instead of quietly serving a placement nobody asked for.
    if [ "$MODE" = auto ]; then
        warn "  no card plan: ${TP_REC_WHY:-nvidia-smi answered nothing}"
    else
        die "  no card plan: ${TP_REC_WHY:-nvidia-smi answered nothing}" 3
    fi
fi

# arch list: oldest first, so the base architecture is the one every card the run touches can execute natively.
norm_archs() {
    printf '%s' "$1" | tr ',' ';' | tr -s ';' '\n' | grep -E '^[0-9]+$' | sort -n -u | paste -sd';' - || true
}
SM_ALL=""
if [ -n "$SM_LIST" ]; then
    SM_ALL="$(norm_archs "$SM_LIST")"
    [ -n "$SM_ALL" ] || die "--sm wants compute capabilities, for example --sm \"75;120\""
elif [ "$REC_OK" = 1 ]; then
    SM_ALL="$POOL_SM"
    [ -n "$POOL_FAT" ] && SM_ALL="$SM_ALL;$POOL_FAT"
    SM_ALL="$(norm_archs "$SM_ALL")"
fi
SM_BASE=""; SM_FAT=""
if [ -n "$SM_ALL" ]; then
    SM_BASE="${SM_ALL%%;*}"
    case "$SM_ALL" in
    *";"*) SM_FAT="$(printf '%s' "$SM_ALL" | cut -d';' -f2-)" ;;
    esac
fi

# card counts: 1 / 2 / 3 / 4 / 6 / 8 is what the engine has targets for (engine/src/split/CMakeLists.txt:140 refuses
# anything else), so a typo here is a stop rather than a cmake FATAL_ERROR minutes later. 1 is the single decoding
# card of a l1+booster box: no collective at all, the second card holds the expert tier and prefills it.
norm_cards() {
    printf '%s' "$1" | tr ',' ';' | tr -s ';' '\n' | grep -E '^[0-9]+$' | sort -n -u | paste -sd';' - || true
}
CARDS=""
if [ -n "$CARDS_LIST" ]; then
    CARDS="$(norm_cards "$CARDS_LIST")"
    [ -n "$CARDS" ] || die "--cards wants card counts, for example --cards \"2\" or --cards \"2;3\""
    for n in $(printf '%s' "$CARDS" | tr ';' ' '); do
        case "$n" in 1 | 2 | 3 | 4 | 6 | 8) ;; *) die "--cards takes 1, 2, 3, 4, 6 or 8, not $n" ;; esac
    done
elif [ "$REC_OK" = 1 ]; then
    CARDS="$POOL_CARDS"
elif [ -n "$SM_BASE" ]; then
    CARDS="2"
fi
TARGETS=""
if [ -n "$CARDS" ]; then
    for n in $(printf '%s' "$CARDS" | tr ';' ' '); do TARGETS="$TARGETS strata-split-$n"; done
    note "  build targets:$TARGETS for sm_$SM_BASE, the oldest architecture the cards on this box run"
    if [ -n "$SM_FAT" ]; then
        note "  plus real SASS for sm_$(printf '%s' "$SM_FAT" | tr ';' ' ' | tr -s ' ' ';'): a card of that"
        note "    architecture then runs the same program natively, with no PTX JIT at load"
    fi
fi

if [ -z "$SM_BASE" ]; then
    STOP=3
    note "  no build target: CUDA cards or an explicit --sm \"75\" are needed to know what to compile for"
fi

# ---------------------------------------------------------------- 2) the toolchain
# A build needs four things and a run needs two more (the driver, and a collective library). Each one is reported
# with the command that puts it there, so --check on a box that cannot build yet says what to install rather than
# just failing. cmake has a floor because the project's own CMakeLists sets one.
step "the toolchain"
CMAKE_MIN="3.24"

ver_ge() {
    awk -v a="$1" -v b="$2" 'BEGIN { na = split(a, x, "."); nb = split(b, y, ".")
        n = (na > nb ? na : nb)
        for (i = 1; i <= n; i++) { p = (i <= na ? x[i] + 0 : 0); q = (i <= nb ? y[i] + 0 : 0)
            if (p != q) exit !(p > q) }
        exit 0 }'
}

CUDA_V="$(tp_cuda_version || true)"
CMAKE_V="$(tp_cmake_version || true)"
GXX_V="$(tp_gxx_version || true)"
GEN=""
if tp_have ninja; then
    GEN=Ninja
elif tp_have make; then
    GEN="Unix Makefiles"
fi
if [ -n "$PY" ]; then
    PYV="$("$PY" -c 'import sys; print(".".join(map(str, sys.version_info[:3])))' 2>/dev/null || true)"
else
    PYV="$(tp_py_version || true)"
    PY="$(command -v python3 || true)"
fi

MISSING=""
if [ -n "$CUDA_V" ]; then
    printf '  %-12s nvcc CUDA %s\n' cuda "$CUDA_V"
else
    printf '  %-12s MISSING: no nvcc on PATH\n' cuda
    warn "    install the CUDA Toolkit that your driver supports (apt install nvidia-cuda-toolkit, or the runfile"
    warn "    from developer.nvidia.com/cuda-toolkit), then put nvcc on PATH or set CUDA_HOME"
    MISSING="$MISSING nvcc"
fi
if [ -n "$CMAKE_V" ]; then
    if ver_ge "$CMAKE_V" "$CMAKE_MIN"; then
        printf '  %-12s cmake %s\n' cmake "$CMAKE_V"
    else
        printf '  %-12s cmake %s is older than %s\n' cmake "$CMAKE_V" "$CMAKE_MIN"
        warn "    the project needs cmake $CMAKE_MIN or newer (engine/CMakeLists.txt:12);"
        warn "    the venv step below installs one from terminal/requirements-build.txt"
        MISSING="$MISSING cmake"
    fi
else
    printf '  %-12s MISSING: no cmake\n' cmake
    warn "    the venv step below installs one from terminal/requirements-build.txt, or apt install cmake"
    MISSING="$MISSING cmake"
fi
if [ -n "$GEN" ]; then
    printf '  %-12s generator %s\n' build "$GEN"
else
    printf '  %-12s MISSING: neither ninja nor make\n' build
    warn "    apt install ninja-build (or make), or the venv step installs ninja from requirements-build.txt"
    MISSING="$MISSING ninja-or-make"
fi
if [ -n "$GXX_V" ]; then
    printf '  %-12s g++ %s\n' host "$GXX_V"
else
    printf '  %-12s MISSING: no g++ for nvcc to call\n' host
    warn "    apt install g++ (nvcc compiles the host side with it)"
    MISSING="$MISSING g++"
fi
if [ -n "$PYV" ]; then
    if ver_ge "$PYV" 3.10; then
        printf '  %-12s python %s (%s)\n' python "$PYV" "${PY:-python3}"
    else
        printf '  %-12s python %s is older than 3.10\n' python "$PYV"
        warn "    the server needs Python 3.10 or newer; point --python at one, or install it"
        MISSING="$MISSING python"
    fi
else
    printf '  %-12s MISSING: no python3\n' python
    warn "    terminal/serve/server.py is Python; --no-server runs the engine on its own, but --skip-venv needs"
    warn "    a python3 for the server anyway"
    MISSING="$MISSING python"
fi
if tp_have git; then
    printf '  %-12s git %s\n' tools "present"
fi

NCCL=""
NCCL="$(tp_find_nccl || true)"
if [ -n "$NCCL" ]; then
    printf '  %-12s %s\n' collective "$NCCL"
else
    printf '  %-12s none found (system paths, conda, a pip nvidia-nccl-cu* wheel)\n' collective
    if printf '%s' ";$CARDS;" | grep -q ';1;'; then
        note "    strata-split-1 needs none of it: one card runs the model alone and talks to no peer, so this"
        note "    build starts and answers with no libnccl anywhere on the box"
    fi
    if printf '%s' ";$CARDS;" | grep -qE ';(2|3|4|6|8);'; then
        warn "    a multi-card run needs libnccl.so.2, which the engine loads by itself when it starts"
        warn "    (engine/src/split/src/hip/rccl_dl.hpp). Get one with: pip install nvidia-nccl-cu12"
        warn "    (or the distro package libnccl2), or point STRATA_TP_NCCL_LIB / FNX_RCCL_LIB at a file you have."
        warn "    Building does not need it, so this is advice, not a stop."
    fi
fi

# --------------------------------------------------------- 3) the ceilings this box gets
# 85 % of RAM with 8 GiB kept for the OS, a table-lock ceiling that never asks for more than RLIMIT_MEMLOCK allows,
# and half the CPUs so a desktop or a second server keeps its share. These become strata-tp.conf lines.
step "the ceilings this box gets"
MEM_TOTAL="$(tp_mem_total_gib)"
MEM_AVAIL="$(tp_mem_avail_gib)"
MLIMIT="$(tp_ulimit_l_gib)"
# The per-card reserve is a promise the cards that carry the tensor parallel have to keep: the engine reads it once
# and charges it to each of its NCARD cards (engine/src/split/src/model.cpp:1888), which are the pool cards and
# never the booster. So the smallest card that sizes the promise is the pool's own smallest - the tier card beside
# it is not asked to keep anything, and a 12 GB booster pulling a 22 GB pair's 7.60 down to 4.78 is how a 128K
# context with the MTP head on OOMed on cards that had the room for it. For ONE card it is different in kind: the
# number is that card's envelope for every dense tensor, and letting a small booster beside it shrink that envelope
# puts the card back into the overflow the envelope exists to prevent.
#
# The number itself comes from the placement solver, which sized it against the model this run is about to serve.
# tp_vram_reserve_gib is only the floor underneath it - the same shape, the same two clamps and the same tenth kept
# out of the room, for a box with no python3 or no solver - so the two can never disagree about what a run means.
POOL_VIEW="$POOL"
POOL_MIN_MIB="$(printf '%s\n' "${ROWS:-}" | awk -F'|' -v list="$POOL_VIEW" '
    BEGIN { n = split(list, w, ","); for (i = 1; i <= n; i++) want[w[i]] = 1 }
    want[$1] && ($3 + 0 > 0) { if (m == 0 || $3 + 0 < m) m = $3 + 0 }
    END { print m + 0 }')"
POOL_MIN_FREE_MIB="$({ tp_gpu_free_rows 2>/dev/null || true; } | awk -F'|' -v list="$POOL_VIEW" '
    BEGIN { n = split(list, w, ","); for (i = 1; i <= n; i++) want[w[i]] = 1 }
    want[$1] { if (m == 0 || $2 + 0 < m) m = $2 + 0 }
    END { print m + 0 }')"
CAP_SUG="$(tp_suggest_caps "${POOL_CARDS:-2}" "${POOL_MIN_MIB:-0}" "${SOLVER_RESERVE:-}" "${POOL_MIN_FREE_MIB:-0}")"
SUG_MEM_CAP=""; SUG_MLOCK=""; SUG_VRAM_RES=""; SUG_CPU_PCT=""
while IFS='=' read -r k v; do
    case "$k" in
    MEM_CAP_GIB) SUG_MEM_CAP="$v" ;;
    MLOCK_MAX_GIB) SUG_MLOCK="$v" ;;
    VRAM_RESERVE) SUG_VRAM_RES="$v" ;;
    CPU_PCT) SUG_CPU_PCT="$v" ;;
    esac
done <<EOF
$CAP_SUG
EOF
printf '  %-16s %s GiB total, %s GiB available now\n' ram "$MEM_TOTAL" "$MEM_AVAIL"
# The fifth axis, and the only one no card probe can see: an expert that lands on neither the pool nor the tier is
# streamed out of host RAM once per decode round, so this number is the speed the model falls back at. Printed with
# the basis it came from, because a guess and a DIMM table should not look the same to the person reading the plan.
RAMBW_OUT="$(tp_host_ram_bw_gbs 2>/dev/null)"
RAMBW_GBS="$(printf '%s\n' "$RAMBW_OUT" | sed -n 's/^gbs=//p')"
RAMBW_BASIS="$(printf '%s\n' "$RAMBW_OUT" | sed -n 's/^basis=//p')"
if [ -n "$RAMBW_GBS" ]; then
    printf '  %-16s %s GB/s to the experts that land on no card (%s)\n' ram_bw "$RAMBW_GBS" "$RAMBW_BASIS"
    if awk -v v="$RAMBW_GBS" 'BEGIN { exit !(v + 0 > 0 && v + 0 <= 40) }'; then
        note "    a narrow board is what a fall to host RAM is paid at, so this plan weights the cards harder to"
        note "    keep the model on them, and prefers a tier it can fill while loading (L2_DIRECT_LOAD)"
    fi
fi
if [ "$MLIMIT" = "-1" ]; then
    printf '  %-16s unlimited\n' memlock
else
    printf '  %-16s %s GiB (ulimit -l); the table-lock ceiling is kept at or under it\n' memlock "$MLIMIT"
fi
printf '  %-16s MEM_CAP_GIB=%s MLOCK_MAX_GIB=%s VRAM_RESERVE=%s CPU_PCT=%s\n' proposed \
    "$SUG_MEM_CAP" "$SUG_MLOCK" "$SUG_VRAM_RES" "$SUG_CPU_PCT"
# How much of that ceiling is actually still the engine's to use, printed next to it: the ceiling is a cap and not
# a demand, so what matters is the same allowance the engine works from (engine/src/tpopt/tp_opt.hpp:102-107) -
# ceiling minus what the rest of the box is holding, bounded by MemAvailable. A ceiling above what is free right
# now is fine as long as this allowance is big; only an allowance under 8 GiB is what makes run.sh stop at rc 62.
SUG_ALLOW="$(tp_ram_allowance_gib "${SUG_MEM_CAP:-0}")"
if [ "$SUG_ALLOW" = "-1" ]; then
    printf '  %-16s meminfo unreadable here, so run.sh checks the ceiling when it starts\n' allowance
else
    printf '  %-16s %s GiB of the %s GiB ceiling is free for the engine right now, the rest of the box is in use\n' \
        allowance "$SUG_ALLOW" "$SUG_MEM_CAP"
    if [ "$SUG_ALLOW" -lt 8 ]; then
        warn "    run.sh stops at rc 62 as things stand: ${SUG_ALLOW} GiB of the ${SUG_MEM_CAP} GiB ceiling is free"
        warn "    and the host tables need 8. Free RAM, raise MEM_CAP_GIB if the box can carry more of it, or start"
        warn "    with --force when something is loading that you know will finish first"
    fi
fi
if [ "${POOL_CARDS:-2}" = 1 ]; then
    note "    one card carries every resident dense tensor, the MTP head, the KV cache and the workspace by itself,"
    note "    so its reserve is that card's whole envelope (${SUG_VRAM_RES:-?} GiB) and not a share of 15.2 GiB -"
    note "    on 12 GB a share was 4.78, the dense set overflowed the card and the load died part way through"
    if [ -n "$SUG_VRAM_RES" ] && awk -v a="$SUG_VRAM_RES" 'BEGIN { exit !(a + 0 < 9.5) }'; then
        note "    even that is kept under 60 % of the card itself (${POOL_MIN_MIB:-0} MiB) here, so the"
        note "    card still has somewhere to put the experts it is being asked to hold"
    fi
elif [ -n "$SUG_VRAM_RES" ] && awk -v a="$SUG_VRAM_RES" -v c="${POOL_CARDS:-2}" \
    'BEGIN { full = 15.2 / (c + 0 < 1 ? 1 : c); exit !(a + 0 < full + 0) }'; then
    note "    the reserve is capped by the smallest card of the decode pool (${POOL_MIN_MIB:-0} MiB): a promise a"
    note "    card cannot keep stops the run at the pre-flight and empties the engine's expert budget, so the"
    note "    smaller number wins. The tier card beside the pool is never asked to keep any of this."
fi
CGSTATE="$(tp_cgroup_state)"
printf '  %-16s %s\n' cgroup "$CGSTATE"
if [ "$CGSTATE" != ok ]; then
    warn "    no systemd-run --user scope here: run.sh falls back to the engine's own soft caps, which is the same"
    warn "    thing USE_CGROUP=auto does (USE_CGROUP=on is what refuses to start without one)"
fi

SUG_SWAP=8
if [ "${SUG_MEM_CAP:-0}" -lt 24 ]; then SUG_SWAP=2; fi
printf '  %-16s MEM_SWAP_MAX=%s (a per-swap ceiling; 0 disables swap for the group)\n' swap "$SUG_SWAP"

if [ "$NO_BUILD" = 0 ] && [ -n "$MISSING" ]; then
    [ -z "$STOP" ] && STOP=61
    note "  a build needs:${MISSING} (see the lines above)"
elif [ -n "$MISSING" ]; then
    note "  a build would need:${MISSING} (--no-build was asked for, so this is not a stop)"
fi

# ------------------------------------------------- 4) strata-tp.conf for this box
# The template stays a template. What gets written is a copy of it with the numbers this box was measured with.
# TOKENIZER and PACK are left as they are, because only you know where the weights live; MODEL and MTP are filled
# when --model / --mtp named them (a folder for --model resolves to the split GGUF head file it holds). A line the
# template comments out stays commented unless this run has a value for it, which is how L2_GPU and VRAM_RESERVE
# appear only when this box actually has an expert tier, and how --preset upstream changes nothing at all.
step "the config file"
TPL="$HERE/strata-tp.conf.example"
[ -f "$TPL" ] || die "missing template scripts/tp/strata-tp.conf.example"
[ -n "$CONF_OUT" ] || CONF_OUT="$STRATA_HOME/strata-tp.conf"

FILL=""
add_fill() {   # KEY VALUE: an empty value means "leave the template line as it is"
    [ -n "${2:-}" ] || return 0
    FILL="${FILL}${1}=${2}
"
}
if [ "$REC_OK" = 1 ]; then
    add_fill GPUS "$POOL"
    if [ "$POOL_L2" != none ]; then add_fill L2_GPU "$POOL_L2"; fi
    # The mix this fork measured, in the machine's own numbers: an L2 tier gets the prefill choice the link width
    # decided, the decode pool gets the sharing and the draft-frame switches. --preset upstream leaves this empty,
    # and then every one of these lines stays commented out in the file it writes, so an unset knob stays the
    # engine's own default and the run is the upstream run. L2_2Q is never in here: it stays opt-in.
    if [ -n "$TP_REC_EXTRA" ]; then
        while IFS='=' read -r ek ev; do
            [ -n "$ek" ] || continue
            add_fill "$ek" "$ev"
        done <<<"$(printf '%s' "$TP_REC_EXTRA" | tr ';' '\n')"
    fi
fi
# The shape this run settled on is recorded beside the indexes it chose, so a later run.sh re-checks its cards
# against the same promise instead of re-deriving one. auto stays auto: nothing is promised then.
add_fill MODE "$MODE"
add_fill MEM_CAP_GIB "$SUG_MEM_CAP"
add_fill MLOCK_MAX_GIB "$SUG_MLOCK"
add_fill VRAM_RESERVE "$SUG_VRAM_RES"
add_fill CPU_PCT "$SUG_CPU_PCT"
add_fill MEM_SWAP_MAX "$SUG_SWAP"

# A folder is a legitimate thing to point at: a split GGUF set is one folder full of parts, and the engine opens
# the first part and finds the rest beside it. Ambiguity is a stop, not a guess - serving the wrong model because
# a glob matched two of them is the kind of mistake nobody notices until the answers look odd.
if [ -n "$MODEL_IN" ]; then
    resolved_model="$(tp_resolve_model "$MODEL_IN")" ||
        die "cannot work out which model --model \"$MODEL_IN\" means (the candidates are above)"
    add_fill MODEL "$resolved_model"
fi
if [ -n "$MTP_IN" ]; then
    [ -d "$MTP_IN" ] || die "--mtp wants the folder that holds the draft layer, and \"$MTP_IN\" is not a folder"
    add_fill MTP "$MTP_IN"
fi

show_fill() {
    local l
    while IFS= read -r l; do
        [ -n "$l" ] || continue
        printf '    %s = %s\n' "${l%%=*}" "${l#*=}"
    done <<EOFFILL
$FILL
EOFFILL
}

# Only the value on a "KEY = value" line changes; the alignment and the comment at the end of the line are kept,
# so the file that comes out is still the file a person reads. Uncommenting a line hands its "#" column to a
# space, which is what keeps the comments of the neighbours lined up.
render_conf() {
    TP_FILL="$FILL" awk '
        BEGIN {
            nf = split(ENVIRON["TP_FILL"], L, "\n")
            for (i = 1; i <= nf; i++) {
                e = index(L[i], "=")
                if (e > 1) F[substr(L[i], 1, e - 1)] = substr(L[i], e + 1)
            }
        }
        {
            line = $0
            if (!match(line, /^[ \t]*#?[A-Z][A-Z0-9_]*[ \t]*=/)) { print line; next }
            hl = RLENGTH
            k = substr(line, RSTART, hl); gsub(/[^A-Z0-9_]/, "", k)
            if (!(k in F) || F[k] == "") { print line; next }
            was = (index(substr(line, 1, hl), "#") > 0)
            head = substr(line, 1, hl)
            if (was) head = substr(line, 2, hl - 1) " "
            rest = substr(line, hl + 1)
            ci = index(rest, "#")
            if (ci == 0) { print head " " F[k]; next }
            out = head " " F[k]
            while (length(out) < hl + ci - 1) out = out " "
            if (length(out) > hl + ci - 1) out = out " "
            print out substr(rest, ci)
        }' "$TPL"
}

printf '  %-16s %s\n' template "$TPL"
if [ "$NO_CONFIG" = 1 ]; then
    printf '  %-16s %s (untouched: --no-config)\n' target "$CONF_OUT"
    note "  what that file would have held:"
    show_fill
elif [ -f "$CONF_OUT" ] && [ "$FORCE" = 0 ]; then
    printf '  %-16s %s\n' target "$CONF_OUT"
    note "  kept: that file already exists and --force was not asked for. What this box would get:"
    show_fill
elif [ "$CHECK" = 1 ] || [ "$DRY" = 1 ]; then
    printf '  %-16s %s\n' target "$CONF_OUT"
    note "  not written (--check / --dry-run). What it would contain:"
    show_fill
else
    printf '  %-16s %s\n' target "$CONF_OUT"
    tmp="$CONF_OUT.tp-new.$$"
    mkdir -p "$(dirname "$CONF_OUT")"
    if render_conf > "$tmp"; then
        mv "$tmp" "$CONF_OUT"
        note "  written. Fill in MODEL / MTP / TOKENIZER / PACK, then: ./scripts/tp/run.sh --check"
        note "  what the cards and the switches were set to:"
        show_fill
    else
        rm -f "$tmp"
        die "could not render $CONF_OUT"
    fi
fi

# --------------------------------------------------------------------- 5) the build
# The two variables the split engine is picky about are STRATA_SPLIT_ARCH (the one compute capability its kernels
# are compiled for; a card of any other architecture is refused at start-up) and STRATA_SPLIT_CARDS (2 / 3 / 4 /
# 6 / 8, engine/src/split/CMakeLists.txt:126). CMAKE_CUDA_ARCHITECTURES carries the same numbers so the toolkit
# agrees, and STRATA_SPLIT_FAT_ARCHS adds real SASS for a second architecture in the same executable.
step "the build"
case "$BUILD_DIR" in
    /*) BUILD_ABS="$BUILD_DIR" ;;
    *) BUILD_ABS="$STRATA_HOME/$BUILD_DIR" ;;
esac
case "$JOBS" in
'' | *[!0-9]*) JOBS="" ;;
esac

NCPU="$( { nproc 2>/dev/null || grep -c ^processor /proc/cpuinfo; } 2>/dev/null || echo 4)"
if [ -z "$JOBS" ]; then
    JOBS="$(tp_jobs_auto)"
    note "  jobs $JOBS: one nvcc of this tree costs about 3 GiB, so the memory free right now decides, not the"
    note "    thread count: MemAvailable ${MEM_AVAIL} GiB / 3, and never more than half of the ${NCPU} threads."
    note "    Building the box's whole 16 GiB at once is what makes a kernel OOM while a server is loading."
    note "    --jobs N overrides both limits."
fi

CFG=(-S "$STRATA_HOME/engine" -B "$BUILD_ABS" -G "$GEN" -DCMAKE_BUILD_TYPE=Release)
CFG+=("-DCMAKE_CUDA_ARCHITECTURES=$SM_ALL")
CFG+=(-DSTRATA_ENABLE_CUDA=ON -DSTRATA_BUILD_SPLIT=ON "-DSTRATA_SPLIT_CARDS=$CARDS")
CFG+=("-DSTRATA_SPLIT_ARCH=$SM_BASE" -DSTRATA_BUILD_TESTS=OFF -DCMAKE_CUDA_RUNTIME_LIBRARY=Shared)
if [ -n "$SM_FAT" ]; then CFG+=("-DSTRATA_SPLIT_FAT_ARCHS=$SM_FAT"); fi

note "  build directory $BUILD_ABS (git-ignored; scripts/tp/run.sh looks here when engine/ has nothing)"
note "  configure"
cmd_line cmake "${CFG[@]}"
for n in $(printf '%s' "$CARDS" | tr ';' ' '); do
    note "  compile"
    cmd_line cmake --build "$BUILD_ABS" --target "strata-split-$n" --parallel "$JOBS"
done

BUILT=0
if [ -z "$SM_BASE" ]; then
    note "  skipped: there is no architecture to compile for (see the card lines above)"
elif [ "$CHECK" = 1 ]; then
    note "  skipped (--check compiles nothing)"
elif [ "$NO_BUILD" = 1 ]; then
    note "  skipped (--no-build): the two command blocks above are the build, run them any time"
elif [ -n "$MISSING" ]; then
    note "  skipped: the toolchain is missing${MISSING}; install what the lines above say and re-run"
elif [ "$DRY" = 1 ]; then
    note "  not run (--dry-run prints the commands and touches nothing, so an installed engine stays installed)"
else
    note "  compiling: a first build of this tree takes a while, and a good share of RAM"
    cmake "${CFG[@]}" || die "cmake configure failed in $BUILD_ABS (the error is above)" 61
    for n in $(printf '%s' "$CARDS" | tr ';' ' '); do
        cmake --build "$BUILD_ABS" --target "strata-split-$n" --parallel "$JOBS" ||
            die "building strata-split-$n failed (the error is above)" 61
    done
    BUILT=1
fi

# ------------------------------------------------------- 5b) engine/ (only with --deploy)
# engine/ is where a binary that "everyone on this machine should use" lives, and it is what run.sh looks for
# first. It is deliberately left alone by default: run.sh finds the freshly built binary in the build directory
# without anything being copied over anything.
if [ "$DEPLOY" = 1 ]; then
    step "deploying into engine/"
    for n in $(printf '%s' "$CARDS" | tr ';' ' '); do
        src="$BUILD_ABS/src/split/strata-split-$n"
        dst="$STRATA_HOME/engine/strata-split-$n-sm$SM_BASE"
        if [ "$BUILT" = 0 ]; then
            note "  skipped: nothing was compiled"
            break
        fi
        if [ ! -x "$src" ]; then
            warn "  no $src: the build did not produce it"
            continue
        fi
        if [ -e "$dst" ] && [ "$FORCE" = 0 ]; then
            warn "  kept: $dst already exists (--force replaces it, atomically)"
            continue
        fi
        tmp="$dst.tp-new.$$"
        cp "$src" "$tmp" && mv "$tmp" "$dst" || die "could not deploy $src to $dst"
        note "  deployed $dst"
    done
fi

# ------------------------------------------------------- 5c) the python environment
# terminal/serve/server.py is what answers the HTTP port; the engine itself is a separate binary. A venv keeps
# the interpreter honest about its packages on a box that may have a system python other programs depend on.
step "the python environment"
VENV="${STRATA_TP_VENV:-$STRATA_HOME/.venv-tp}"
REQ_RUN="$STRATA_HOME/terminal/requirements.txt"
REQ_BUILD="$STRATA_HOME/terminal/requirements-build.txt"
HAVE_PY=0
if [ -n "$PY" ] && [ -n "$PYV" ] && ver_ge "$PYV" 3.10; then HAVE_PY=1; fi

if [ "$SKIP_VENV" = 1 ]; then
    note "  skipped (--skip-venv): server.py will use ${PY:-the python3 on PATH}"
    note "    point it somewhere else with STRATA_TP_PYTHON, or run.sh --python"
elif [ "$HAVE_PY" = 0 ]; then
    note "  skipped: no python 3.10 or newer to make one with (see the toolchain lines above)"
elif [ "$CHECK" = 1 ]; then
    note "  skipped (--check installs nothing)"
else
    note "  venv $VENV"
    note "  run.sh uses it automatically when it exists; STRATA_TP_PYTHON or --python overrides it"
    PIP=("$VENV/bin/python" -m pip)
    if [ -x "$VENV/bin/python" ]; then
        note "  reused: that venv already exists, its packages are refreshed below"
    elif [ "$DRY" = 1 ]; then
        cmd_line "$PY" -m venv "$VENV"
    else
        cmd_line "$PY" -m venv "$VENV"
        "$PY" -m venv "$VENV" ||
            die "python3 -m venv failed. On Debian/Ubuntu: apt install python3-venv (it is a separate package)"
    fi
    if [ "$DRY" = 1 ]; then
        cmd_line "${PIP[@]}" install -r "$REQ_RUN"
        case "$MISSING" in
        *" cmake"* | *" ninja-or-make"*) cmd_line "${PIP[@]}" install -r "$REQ_BUILD" ;;
        esac
    elif [ -x "$VENV/bin/python" ]; then
        if "${PIP[@]}" --version >/dev/null 2>&1; then
            "${PIP[@]}" install -r "$REQ_RUN" ||
                warn "  the serve packages did not install: server.py needs numpy, jinja2, regex and pyyaml"
            case "$MISSING" in
            *" cmake"* | *" ninja-or-make"*)
                note "  cmake and ninja are also available as python wheels"
                cmd_line "${PIP[@]}" install -r "$REQ_BUILD"
                "${PIP[@]}" install -r "$REQ_BUILD" ||
                    warn "  the build wheels did not install: a cmake $CMAKE_MIN and ninja are needed to compile"
                ;;
            esac
        else
            warn "  that venv has no pip: apt install python3-venv and re-run, or use --skip-venv"
        fi
    fi
fi

# ------------------------------------------------------------- 6) verdict and next steps
step "what to do next"
note "  1  one path is needed before anything starts, and it is the model:"
if [ -n "${resolved_model:-}" ]; then
    note "       MODEL = $resolved_model (already filled into ${CONF_OUT})"
elif [ -f "$CONF_OUT" ] && grep -qE '^[[:space:]]*MODEL[[:space:]]*=[[:space:]]*[^[:space:]#]' "$CONF_OUT"; then
    note "       MODEL = (set in ${CONF_OUT})"
else
    note "       MODEL = /path/to/model.gguf        # required: a single GGUF, or a folder holding a split set"
    note "                                          # a folder resolves to its -00001-of-NNNNN part, which is"
    note "                                          # the file the engine opens; or pass --model once and install"
    note "                                          # fills it for you"
fi
note "     everything else is optional, and the engine says so out loud when a path is missing:"
note "       MTP        the draft-layer folder. Without it drafting stays off, so DYN_DRAFT has nothing to swap"
note "       TOKENIZER  the folder with tokenizer.json / vocab.json. It also lets the server build the draft"
note "                  vocabulary map on its own, which is what makes DYN_DRAFT work from a plain safetensors"
note "                  model with no GGUF anywhere"
note "       PACK       the Strata pack directory. Without it the engine reads the GGUF directly"
note "       DRAFT_VOCAB an initial draft vocabulary. MTP covers this, so it is rarely needed"
note "  2  ./scripts/tp/run.sh --check     # resolves the conf, then checks the cards, VRAM, RAM, memlock and the port"
note "  3  ./scripts/tp/run.sh             # starts it, on the port strata-tp.conf names (8080 in the template)"
note "     ./scripts/tp/run.sh --print-systemd  # a unit file for a box that should start this at boot; it prints"
note "                                          # the unit and registers nothing, so nothing is surprised later"
note ""
note "  Every performance switch this fork adds is off until a conf line or an argument turns it on, so a plain"
note "  run.sh is the upstream run. The switches and the measured numbers are in README_tp_opt.en.md (and"
note "  README_tp_opt.md); a run that behaves oddly usually has an answer in its troubleshooting section."

if [ "$CHECK" = 1 ]; then
    if [ -n "$STOP" ]; then
        note ""
        note "verdict: this box cannot build and run it yet (exit $STOP): the MISSING lines above say what is absent"
        exit "$STOP"
    fi
    note ""
    note "verdict: this box can build and run it"
    exit 0
fi
if [ "$DRY" = 1 ]; then
    exit 0
fi
if [ -n "$STOP" ]; then
    die "this box is not ready (exit $STOP): run install.sh --check and read the MISSING lines" "$STOP"
fi
note ""
note "done."
