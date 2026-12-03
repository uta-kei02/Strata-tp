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
#   --cards <list>     card counts to build executables for ("2", "2;3"). Default: the pool this box has.
#   --jobs <N>         parallel compile jobs. Default: what this box's RAM can afford, so a 128-thread box with
#                      16 GiB of RAM does not launch 128 nvcc processes.
#   --build-dir <dir>  the cmake build directory (default: build-tp, git-ignored, found by scripts/tp/run.sh)
#   --deploy           also copy each built engine to engine/strata-split-N-sm<SM>, atomically (temp then mv)
#   --config <path>    where strata-tp.conf goes (default: the repository root)
#   --force            overwrite an existing strata-tp.conf, and an existing engine a --deploy would replace
#   --skip-venv        do not make a venv; run.sh then uses the python3 on PATH (or STRATA_TP_PYTHON)
#   --python <path>    which interpreter makes the venv
#
# What it works out on its own: the cards (index, model, VRAM, compute capability) come from nvidia-smi and their
# link situation from "nvidia-smi topo -m". Two or three equivalent cards become a symmetric tensor-parallel pool;
# a roomiest identical pair plus a card of a different kind becomes a tensor-parallel pool plus an L2 expert tier.
# The memory ceilings come from this box's RAM and RLIMIT_MEMLOCK, the CUDA architecture from the oldest card the
# run will touch. Nothing is named after one particular machine: no product name, no fixed port, no folder path.
#
# Exit codes:
#   0   --check agrees that this box can build and run it, or --dry-run finished printing, or a real install worked
#   2   a bad argument
#   3   no tensor-parallel pool: nvidia-smi answered nothing, or there is less than one card pair, and --sm /
#       --cards did not name a target to build anyway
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
    local a
    for a in "$@"; do
        case "$a" in
            *[!A-Za-z0-9_./=+:-]*) printf '      "%s"\n' "$a" ;;
            *) printf '      %s\n' "$a" ;;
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
    *) die "unknown argument \"$1\" (see --help)" ;;
    esac
    shift
done

[ "$CHECK" = 1 ] && [ "$DRY" = 1 ] && DRY=0
[ -n "$PY" ] && [ ! -x "$PY" ] && die "--python is not executable: $PY"

STOP=""   # the code --check reports: the first thing that would stop a real install

# ------------------------------------------------------------------- 1) the cards
# The card list, the sizes and the architecture all come from nvidia-smi; nothing here knows a product name. The
# P2P table is advice, not a gate: without NVLink the engine keeps working over its CPU hybrid TP path.
step "the cards on this box"
ROWS="$(tp_gpu_rows || true)"
if [ -n "$ROWS" ]; then
    printf '  %-6s %-36s %10s %6s\n' index model "VRAM_MiB" arch
    while IFS='|' read -r g nm mem sm; do
        printf '  %-6s %-36s %10s %6s\n' "$g" "$nm" "$mem" "sm_$sm"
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

POOL=""; POOL_L2="none"; POOL_CARDS=""; POOL_SM=""; POOL_FAT=""; REC_OK=0
if tp_recommend; then
    REC_OK=1
    POOL="$TP_REC_GPUS"; POOL_L2="$TP_REC_L2"; POOL_CARDS="$TP_REC_CARDS"
    POOL_SM="$TP_REC_SM"; POOL_FAT="$TP_REC_FAT"
    note "  plan: $TP_REC_WHY"
    if [ "$POOL_L2" = "none" ]; then
        note "  tensor parallel over cards $POOL, no expert tier (set L2_GPU in strata-tp.conf to add one)"
    else
        note "  tensor parallel over cards $POOL, L2 expert tier on card $POOL_L2"
    fi
else
    warn "  no card pool: ${TP_REC_WHY:-nvidia-smi answered nothing}"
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

# card counts: 2 / 3 / 4 / 6 / 8 is what the engine has targets for (engine/src/split/CMakeLists.txt:132 refuses
# anything else), so a typo here is a stop rather than a cmake FATAL_ERROR minutes later.
norm_cards() {
    printf '%s' "$1" | tr ',' ';' | tr -s ';' '\n' | grep -E '^[0-9]+$' | sort -n -u | paste -sd';' - || true
}
CARDS=""
if [ -n "$CARDS_LIST" ]; then
    CARDS="$(norm_cards "$CARDS_LIST")"
    [ -n "$CARDS" ] || die "--cards wants card counts, for example --cards \"2\" or --cards \"2;3\""
    for n in $(printf '%s' "$CARDS" | tr ';' ' '); do
        case "$n" in 2 | 3 | 4 | 6 | 8) ;; *) die "--cards takes 2, 3, 4, 6 or 8, not $n" ;; esac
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
    note "  no build target: two CUDA cards or an explicit --sm \"75\" are needed to know what to compile for"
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
    warn "    a run needs libnccl.so.2, which the engine loads by itself when it starts"
    warn "    (engine/src/split/src/hip/rccl_dl.hpp). Get one with: pip install nvidia-nccl-cu12"
    warn "    (or the distro package libnccl2), or point STRATA_TP_NCCL_LIB / FNX_RCCL_LIB at a file you have."
    warn "    Building does not need it, so this is advice, not a stop."
fi

# --------------------------------------------------------- 3) the ceilings this box gets
# 85 % of RAM with 8 GiB kept for the OS, a table-lock ceiling that never asks for more than RLIMIT_MEMLOCK allows,
# and half the CPUs so a desktop or a second server keeps its share. These become strata-tp.conf lines.
step "the ceilings this box gets"
MEM_TOTAL="$(tp_mem_total_gib)"
MEM_AVAIL="$(tp_mem_avail_gib)"
MLIMIT="$(tp_ulimit_l_gib)"
CAP_SUG="$(tp_suggest_caps "${POOL_CARDS:-2}")"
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
if [ "$MLIMIT" = "-1" ]; then
    printf '  %-16s unlimited\n' memlock
else
    printf '  %-16s %s GiB (ulimit -l); the table-lock ceiling is kept at or under it\n' memlock "$MLIMIT"
fi
printf '  %-16s MEM_CAP_GIB=%s MLOCK_MAX_GIB=%s VRAM_RESERVE=%s CPU_PCT=%s\n' proposed \
    "$SUG_MEM_CAP" "$SUG_MLOCK" "$SUG_VRAM_RES" "$SUG_CPU_PCT"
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
# The template stays a template. What gets written is a copy of it with the numbers this box was measured with,
# and the four path lines (MODEL / MTP / TOKENIZER / PACK) are left exactly as they are, because only you know
# where the weights live. A line that the template comments out stays commented unless this run has a value for
# it, which is how L2_GPU and VRAM_RESERVE appear only when this box actually has an expert tier.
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
fi
add_fill MEM_CAP_GIB "$SUG_MEM_CAP"
add_fill MLOCK_MAX_GIB "$SUG_MLOCK"
add_fill VRAM_RESERVE "$SUG_VRAM_RES"
add_fill CPU_PCT "$SUG_CPU_PCT"
add_fill MEM_SWAP_MAX "$SUG_SWAP"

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
printf '  %-16s %s\n' target "$CONF_OUT"
if [ -f "$CONF_OUT" ] && [ "$FORCE" = 0 ]; then
    note "  kept: that file already exists and --force was not asked for. What this box would get:"
    show_fill
elif [ "$CHECK" = 1 ] || [ "$DRY" = 1 ]; then
    note "  not written (--check / --dry-run). What it would contain:"
    show_fill
else
    tmp="$CONF_OUT.tp-new.$$"
    mkdir -p "$(dirname "$CONF_OUT")"
    if render_conf > "$tmp"; then
        mv "$tmp" "$CONF_OUT"
        note "  written. Fill in MODEL / MTP / TOKENIZER / PACK, then: ./scripts/tp/run.sh --check"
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
    JOBS="$(awk -v t="$MEM_TOTAL" -v n="$NCPU" 'BEGIN { j = int(t / 3); if (j > 16) j = 16
        if (j > n) j = n; if (j < 1) j = 1; print j }')"
    note "  jobs $JOBS: one nvcc of this tree costs about 3 GiB of RAM, so RAM decides, not the thread count"
    note "    (this box has $NCPU threads and $MEM_TOTAL GiB; --jobs N overrides)"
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
if [ -f "$CONF_OUT" ]; then
    note "  1  the model paths live in $CONF_OUT: MODEL (for a split GGUF, the first part), MTP, TOKENIZER, PACK"
else
    note "  1  put the model paths into $CONF_OUT: MODEL (for a split GGUF, the first part), MTP, TOKENIZER, PACK"
fi
note "  2  ./scripts/tp/run.sh --check     # resolves the conf, then checks the cards, VRAM, RAM, memlock and the port"
note "  3  ./scripts/tp/run.sh             # starts it, on the port strata-tp.conf names (8080 in the template)"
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
