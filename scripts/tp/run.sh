#!/usr/bin/env bash
# scripts/tp/run.sh - start the tensor-parallel split engine on any Linux + NVIDIA box.
#
# Nothing about one particular computer is baked in here: the cards, their sizes and their architecture come from
# nvidia-smi, the model paths come from a file you edit, and every knob can be set the same three ways -
#
#   precedence:  argument  >  environment (STRATA_TP_*)  >  strata-tp.conf  >  built-in default
#
#   ./scripts/tp/run.sh --model /models/flash-next-00001-of-00002.gguf --mtp /models/mtp --tokenizer /models/tokenizer
#   ./scripts/tp/run.sh --gpus 0,1 --l2-gpu 2 --l2-pf 1 --l2-dec 1 --dyn-draft 1 --dyn-draft-m 98304
#   ./scripts/tp/run.sh --gpus 1 --l2-gpu 0            # one decoding card plus one booster beside it: that is
#                                                       # strata-split-1, which talks to no peer at all, so a box
#                                                       # with no libnccl anywhere still starts
#   ./scripts/tp/run.sh --gpus 0 --l2-gpu 1 --l2-pf 2 --l2-direct-load 1
#                                                       # the booster hangs off a thinner slot: it then computes only
#                                                       # the experts already resident in its own arena (L2_PF=2) and
#                                                       # they are loaded straight into it, so those bytes never enter
#                                                       # page-locked host RAM on the way to the smaller card
#   ./scripts/tp/run.sh --gpus 1 --l2-gpu 0 --l2-dec 1  # the tier answers the arena half of a Decode round, and the
#                                                      # host worker that worker lives inside is gated by
#                                                      # FNX_CPU_MOE - so that switch follows --l2-dec on its own,
#                                                      # and --cpu-moe 0 is the run saying "leave it silent"
#   ./scripts/tp/run.sh --mode l1+booster              # when nobody names cards, ask the planner for one shape;
#                                                      # auto, tp, tp+booster, l1+booster and single are the shapes
#                                                      # this box may or may not be able to serve
#   ./scripts/tp/run.sh --host-ram-bw 35               # how fast this box reads its OWN memory. The placement
#                                                       # scores that as a fifth axis: an expert that lands on no
#                                                       # card is streamed out of RAM once per decode round, so a
#                                                       # narrow board is planned to keep more of the model on the
#                                                       # cards than a wide one would need to
#   ./scripts/tp/run.sh --check        # resolve everything, run the pre-flight checks, start nothing
#   ./scripts/tp/run.sh --dry-run      # the same, plus the generated run config on stdout
#   ./scripts/tp/run.sh --write-config # write the run config and stop (no engine, no server)
#   ./scripts/tp/run.sh --wait         # stay attached to the server instead of detaching it
#   ./scripts/tp/run.sh --print-systemd # print a systemd --user unit for this box; registers and starts nothing
#
# A knob nobody set is never exported, so an unset switch is not "off by us" but "the engine's own default": a plain
# run with no conf and no arguments is the upstream run, down to the environment the engine sees.
#
# What it does, in order: read strata-tp.conf, take the arguments, pick the cards (asking nvidia-smi when nobody
# named them), check the box BEFORE starting anything, cap the process group with a systemd-run --user scope and
# fall back to the engine's own soft caps when a box cannot make one (no user systemd, cgroup v1, a container),
# write the run config terminal/serve/server.py needs, and start the server - or the engine alone with --no-server.
#
# Exit codes (the numbers are part of the contract; --force turns the ones marked safe into a warning):
#   2   a bad argument, or no card count that the engine has a build for
#   3   no split engine binary (run scripts/tp/install.sh, or name one with --exe / STRATA_TP_EXE)
#   4   USE_CGROUP=on but no systemd-run scope can be made
#   5   no python3 for terminal/serve/server.py (--no-server runs the engine on its own)
#   6   a model asset path does not exist (--model / --mtp / --tokenizer / --pack)
#   61  a decoding card has less free VRAM than its reserve, or the expert tier card less than its own
#       (L2_RESERVE_GIB plus the arena margin); the two promises are checked separately, on purpose
#   62  the memory ceiling does not fit this box: it is above the installed RAM, or too little of it is still free
#   63  the cards that were named cannot hold the model, with its MTP head, in the VRAM that is free
#   64  the port is already answering, or --l2-gpu names a card that is already doing tensor parallel
#   65  CUDA_LAUNCH_BLOCKING is set: the collective setup of this engine hangs with it on
#   66  the switches contradict each other: no host MoE worker, yet the tier was asked to answer Decode and to
#       hold experts that have no host copy left to fall back on
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
STRATA_HOME="${STRATA_TP_HOME:-$(cd "$HERE/../.." && pwd)}"
CONF="${STRATA_TP_CONF:-$STRATA_HOME/strata-tp.conf}"

# shellcheck source=scripts/tp/tp_common.sh
. "$HERE/tp_common.sh"

# The interpreter for terminal/serve/server.py: an explicit STRATA_TP_PYTHON / --python wins, then the venv
# install.sh made (.venv-tp), then the python3 on PATH. Nothing here assumes a venv exists.
PY="${STRATA_TP_PYTHON:-}"
if [ -z "$PY" ] && [ -x "$STRATA_HOME/.venv-tp/bin/python" ]; then PY="$STRATA_HOME/.venv-tp/bin/python"; fi
[ -n "$PY" ] || PY="$(command -v python3 || true)"

die() { printf 'run.sh: %s\n' "$1" >&2; exit "${2:-2}"; }
note() { printf '%s\n' "$*" >&2; }
warn() { printf '[warn] %s\n' "$*" >&2; }

# ------------------------------------------------------------------ defaults
# The core numbers have a default so a first start does something sensible on an unknown box. Everything else is
# empty until a conf line, an environment variable or an argument sets it, and empty means "not exported".
MODEL="${STRATA_TP_MODEL:-}";          MTP="${STRATA_TP_MTP:-}"
TOKENIZER="${STRATA_TP_TOKENIZER:-}"; PACK="${STRATA_TP_PACK:-}"
MODEL_NAME="${STRATA_TP_MODEL_NAME:-}"; DRAFT_VOCAB_REQ="${STRATA_TP_DRAFT_VOCAB:-}"
GPUS="${STRATA_TP_GPUS:-}";            CARDS="${STRATA_TP_CARDS:-}"
MODE="${STRATA_TP_MODE:-auto}"
L2_GPU="${STRATA_TP_L2_GPU:-}";        L2_GIB="${STRATA_TP_L2_GIB:-}"
L2_RESERVE_GIB="${STRATA_TP_L2_RESERVE_GIB:-}"
# The arena margin. The tier card is checked against its own reserve, never against the decoder's, but the
# engine builds that arena inside the free VRAM it is handed and never lets it go under 2 GiB of its own
# (engine/src/split/src/l2_offload.cu:1829,1980) - so the pre-flight asks for the reserve plus this half GiB.
ARENA_MARGIN_GIB=0.5
PORT="${STRATA_TP_PORT:-8080}";        HOST="${STRATA_TP_HOST:-127.0.0.1}"
MEM_CAP_GIB="${STRATA_TP_MEM_CAP_GIB:-32}"; CPU_PCT="${STRATA_TP_CPU_PCT:-50}"
VRAM_PCT="${STRATA_TP_VRAM_PCT:-100}"; VRAM_RESERVE="${STRATA_TP_VRAM_RESERVE_GIB:-}"
HOST_RAM_GIB="${STRATA_TP_HOST_RAM_GIB:-}"; CPU_THREADS="${STRATA_TP_CPU_THREADS:-}"
HOST_RAM_BW="${STRATA_TP_HOST_RAM_BW:-}"
MLOCK_MAX_GIB="${STRATA_TP_MLOCK_MAX_GIB:-8}"; MEM_SWAP_MAX="${STRATA_TP_MEM_SWAP_MAX:-8}"
OOMD_PREF="${STRATA_TP_OOMD_PREF:-avoid}"; RESERVE="${STRATA_TP_RESERVE:-0}"
USE_CGROUP="${STRATA_TP_CGROUP:-auto}"
MAX_CTX="${STRATA_TP_MAX_CTX:-}";      SPEC="${STRATA_TP_SPEC:-}";          LOOKUP="${STRATA_TP_LOOKUP:-}"
CACHE_MIB="${STRATA_TP_CONVERSATION_CACHE_MIB:-}"; CACHE_SLOTS="${STRATA_TP_CONVERSATION_CACHE_SLOTS:-}"
DRAFTING="${STRATA_TP_DRAFTING:-mtp}"; LAYER_SPLIT="${STRATA_TP_LAYER_SPLIT:-auto}"; VISION="${STRATA_TP_VISION:-0}"
NCCL_LIB="${STRATA_TP_NCCL_LIB:-}";    EXE="${STRATA_TP_EXE:-}";            BUILD_DIR="${STRATA_TP_BUILD_DIR:-build-tp}"
RUN_JSON="${STRATA_TP_RUN_JSON:-$STRATA_HOME/strata-tp.run.json}"
LOG_PATH="${STRATA_TP_LOG:-$STRATA_HOME/strata-tp.log}"
# measurement and waiting: unset = the engine's own default, so an ordinary run is not perturbed by this launcher
WAIT_MODE="${STRATA_TP_WAIT_MODE:-}";  HOT_US="${STRATA_TP_HOT_US:-}";      PARK_MS="${STRATA_TP_PARK_MS:-}"
IDLE_US="${STRATA_TP_IDLE_US:-}";      SPIN_PAUSES="${STRATA_TP_SPIN_PAUSES:-}"
SPIN_SLEEP_MS="${STRATA_TP_SPIN_SLEEP_MS:-}"
WATCHDOG_S="${STRATA_TP_WATCHDOG_S:-}"
L2_PF="${STRATA_TP_L2_PF:-}";          L2_DEC="${STRATA_TP_L2_DEC:-}";      L2_DROP_HOST="${STRATA_TP_L2_DROP_HOST:-}"
L2_PF_TIMING="${STRATA_TP_L2_PF_TIMING:-}"
L2_DIRECT_LOAD="${STRATA_TP_L2_DIRECT_LOAD:-}"
L2_DYN="${STRATA_TP_L2_DYN:-}"
# The host MoE worker. The tier's own decode worker opens inside this same gate, so an L2 tier asked to answer
# Decode implies this switch (see the resolution below); empty means "not exported", which is the engine default.
CPU_MOE="${STRATA_TP_CPU_MOE:-}"
MOE_WSHARE="${STRATA_TP_MOE_WSHARE:-}"; HC_W16="${STRATA_TP_HC_W16:-}";     ATTN_QKV_FUSE="${STRATA_TP_ATTN_QKV_FUSE:-}"
L2_2Q="${STRATA_TP_L2_2Q:-}";          L2_2Q_K="${STRATA_TP_L2_2Q_K:-}";    L2_2Q_HYS="${STRATA_TP_L2_2Q_HYS:-}"
L2_2Q_MIN_HEAT="${STRATA_TP_L2_2Q_MIN_HEAT:-}"; L2_2Q_VERIFY="${STRATA_TP_L2_2Q_VERIFY:-}"
ROUTE_ALPHA="${STRATA_TP_ROUTE_ALPHA:-}"
DYN_DRAFT="${STRATA_TP_DYN_DRAFT:-}";  DYN_DRAFT_M="${STRATA_TP_DYN_DRAFT_M:-}"
DYN_DRAFT_VERIFY="${STRATA_TP_DYN_DRAFT_VERIFY:-}"; DYN_DRAFT_META="${STRATA_TP_DYN_DRAFT_META:-}"
DEC_STATS="${STRATA_TP_DEC_STATS:-}";  DEC_PROF="${STRATA_TP_DEC_PROF:-}"
ROUTE_TRACE="${STRATA_TP_ROUTE_TRACE:-}"; PF_TIMING="${STRATA_TP_PF_TIMING:-}"
FORCE=0; DRY_RUN=0; WRITE_CONFIG=0; CHECK_ONLY=0; SERVER=1; WAIT=0; PRINT_SYSTEMD=0

# --------------------------------------------------------------- the conf file
# Precedence is argument > environment > file > built-in, so a line of strata-tp.conf is only taken when the
# environment left the matching STRATA_TP_... variable empty. The argument pass below simply overwrites whatever
# this pass left behind, which is how a one-off run beats a checked-in setting without editing the file.
CONF_KEYS='MODEL MTP TOKENIZER PACK DRAFT_VOCAB MODEL_NAME MODE GPUS L2_GPU L2_GIB L2_RESERVE_GIB'
CONF_KEYS="$CONF_KEYS PORT HOST USE_CGROUP MEM_CAP_GIB CPU_PCT VRAM_PCT VRAM_RESERVE HOST_RAM_GIB"
CONF_KEYS="$CONF_KEYS HOST_RAM_BW"
CONF_KEYS="$CONF_KEYS MLOCK_MAX_GIB MEM_SWAP_MAX OOMD_PREF RESERVE MAX_CTX MAX_CONTEXT SPEC LOOKUP"
CONF_KEYS="$CONF_KEYS CONVERSATION_CACHE_MIB CONVERSATION_CACHE_SLOTS DRAFTING LAYER_SPLIT VISION"
CONF_KEYS="$CONF_KEYS CPU_THREADS WAIT_MODE HOT_US PARK_MS IDLE_US SPIN_PAUSES SPIN_SLEEP_MS WATCHDOG_S"
CONF_KEYS="$CONF_KEYS L2_PF L2_DEC L2_DROP_HOST L2_PF_TIMING L2_DIRECT_LOAD CPU_MOE MOE_WSHARE HC_W16 ATTN_QKV_FUSE"
CONF_KEYS="$CONF_KEYS L2_DYN"
CONF_KEYS="$CONF_KEYS L2_2Q L2_2Q_K L2_2Q_HYS L2_2Q_MIN_HEAT L2_2Q_VERIFY ROUTE_ALPHA"
CONF_KEYS="$CONF_KEYS DYN_DRAFT DYN_DRAFT_M DYN_DRAFT_VERIFY DYN_DRAFT_META"
CONF_KEYS="$CONF_KEYS DEC_STATS DEC_PROF ROUTE_TRACE PF_TIMING NCCL_LIB EXE BUILD_DIR RUN_JSON LOG"

conf_env_name() {
    case "$1" in
    VRAM_RESERVE) printf 'STRATA_TP_VRAM_RESERVE_GIB' ;;
    USE_CGROUP) printf 'STRATA_TP_CGROUP' ;;
    MAX_CONTEXT) printf 'STRATA_TP_MAX_CTX' ;;
    LOG) printf 'STRATA_TP_LOG' ;;
    *) printf 'STRATA_TP_%s' "$1" ;;
    esac
}

conf_target_var() {
    case "$1" in
    LOG) printf 'LOG_PATH' ;;
    MAX_CONTEXT) printf 'MAX_CTX' ;;
    DRAFT_VOCAB) printf 'DRAFT_VOCAB_REQ' ;;
    *) printf '%s' "$1" ;;
    esac
}

# --config names the file, so it is picked up here, before the file is read.
argp=1
while [ "$argp" -le "$#" ]; do
    if [ "${!argp}" = "--config" ]; then
        nxt=$((argp + 1))
        if [ "$nxt" -le "$#" ] && [ -n "${!nxt}" ]; then CONF="${!nxt}"; fi
        break
    fi
    argp=$((argp + 1))
done

if [ -f "$CONF" ]; then
    cline=0
    while IFS='=' read -r raw_key raw_val; do
        cline=$((cline + 1))
        ck="$(printf '%s' "$raw_key" | tr -d '[:space:]')"
        case "$ck" in '' | '#'*) continue ;; esac
        case "$ck" in *[!A-Z0-9_]*) continue ;; esac
        ae="$(conf_env_name "$ck")"
        if [ -n "${!ae:-}" ]; then continue; fi
        case " $CONF_KEYS " in
        *" $ck "*) ;;
        *)
            warn "$CONF:$cline: unknown key \"$ck\" (ignored)"
            continue
            ;;
        esac
        cv="$raw_val"
        cv="${cv%%[[:space:]]#*}"
        cv="${cv#"${cv%%[![:space:]]*}"}"
        case "$cv" in "#"*) cv="" ;; esac
        cv="${cv%"${cv##*[![:space:]]}"}"
        tv="$(conf_target_var "$ck")"
        printf -v "$tv" '%s' "$cv"
    done < <(tr -d '\r' < "$CONF")
fi

# --------------------------------------------------------------------- arguments
need_arg() {
    local target="$1" name="$2"
    shift 2
    if [ $# -lt 1 ] || [ -z "${1:-}" ]; then die "$name needs a value"; fi
    printf -v "$target" '%s' "$1"
}

usage() { sed -n '1,/^set -euo pipefail$/p' "$0"; }

while [ $# -gt 0 ]; do
    case "$1" in
    -h | --help) usage; exit 0 ;;
    --model) shift; need_arg MODEL --model "$@" ;;
    --mtp) shift; need_arg MTP --mtp "$@" ;;
    --draft-vocab) shift; need_arg DRAFT_VOCAB_REQ --draft-vocab "$@" ;;
    --tokenizer) shift; need_arg TOKENIZER --tokenizer "$@" ;;
    --pack) shift; need_arg PACK --pack "$@" ;;
    --model-name) shift; need_arg MODEL_NAME --model-name "$@" ;;
    --gpus) shift; need_arg GPUS --gpus "$@" ;;
    --cards) shift; need_arg CARDS --cards "$@" ;;
    --mode) shift; need_arg MODE --mode "$@" ;;
    --l2-gpu) shift; need_arg L2_GPU --l2-gpu "$@" ;;
    --l2-gib) shift; need_arg L2_GIB --l2-gib "$@" ;;
    --l2-reserve-gib) shift; need_arg L2_RESERVE_GIB --l2-reserve-gib "$@" ;;
    --port) shift; need_arg PORT --port "$@" ;;
    --host) shift; need_arg HOST --host "$@" ;;
    --max-context) shift; need_arg MAX_CTX --max-context "$@" ;;
    --spec) shift; need_arg SPEC --spec "$@" ;;
    --lookup) shift; need_arg LOOKUP --lookup "$@" ;;
    --cache-mib) shift; need_arg CACHE_MIB --cache-mib "$@" ;;
    --cache-slots) shift; need_arg CACHE_SLOTS --cache-slots "$@" ;;
    --drafting) shift; need_arg DRAFTING --drafting "$@" ;;
    --layer-split) shift; need_arg LAYER_SPLIT --layer-split "$@" ;;
    --vision) VISION=1 ;;
    --mem-cap-gib) shift; need_arg MEM_CAP_GIB --mem-cap-gib "$@" ;;
    --cpu-pct) shift; need_arg CPU_PCT --cpu-pct "$@" ;;
    --vram-pct) shift; need_arg VRAM_PCT --vram-pct "$@" ;;
    --vram-reserve-gib) shift; need_arg VRAM_RESERVE --vram-reserve-gib "$@" ;;
    --host-ram-gib) shift; need_arg HOST_RAM_GIB --host-ram-gib "$@" ;;
    --host-ram-bw) shift; need_arg HOST_RAM_BW --host-ram-bw "$@" ;;
    --cpu-threads) shift; need_arg CPU_THREADS --cpu-threads "$@" ;;
    --mlock-max-gib) shift; need_arg MLOCK_MAX_GIB --mlock-max-gib "$@" ;;
    --mem-swap-max) shift; need_arg MEM_SWAP_MAX --mem-swap-max "$@" ;;
    --oomd-pref) shift; need_arg OOMD_PREF --oomd-pref "$@" ;;
    --reserve) shift; need_arg RESERVE --reserve "$@" ;;
    --cgroup) USE_CGROUP=on ;;
    --no-cgroup) USE_CGROUP=off ;;
    --wait-mode) shift; need_arg WAIT_MODE --wait-mode "$@" ;;
    --hot-us) shift; need_arg HOT_US --hot-us "$@" ;;
    --park-ms) shift; need_arg PARK_MS --park-ms "$@" ;;
    --idle-us) shift; need_arg IDLE_US --idle-us "$@" ;;
    --spin-pauses) shift; need_arg SPIN_PAUSES --spin-pauses "$@" ;;
    --spin-sleep-ms) shift; need_arg SPIN_SLEEP_MS --spin-sleep-ms "$@" ;;
    --watchdog-s) shift; need_arg WATCHDOG_S --watchdog-s "$@" ;;
    --l2-pf) shift; need_arg L2_PF --l2-pf "$@" ;;
    --l2-dec) shift; need_arg L2_DEC --l2-dec "$@" ;;
    --l2-drop-host) shift; need_arg L2_DROP_HOST --l2-drop-host "$@" ;;
    --l2-pf-timing) shift; need_arg L2_PF_TIMING --l2-pf-timing "$@" ;;
    --l2-direct-load) shift; need_arg L2_DIRECT_LOAD --l2-direct-load "$@" ;;
    --cpu-moe) shift; need_arg CPU_MOE --cpu-moe "$@" ;;
    --l2-dyn) shift; need_arg L2_DYN --l2-dyn "$@" ;;
    --moe-wshare) shift; need_arg MOE_WSHARE --moe-wshare "$@" ;;
    --hc-w16) shift; need_arg HC_W16 --hc-w16 "$@" ;;
    --attn-qkv-fuse) shift; need_arg ATTN_QKV_FUSE --attn-qkv-fuse "$@" ;;
    --l2-2q) shift; need_arg L2_2Q --l2-2q "$@" ;;
    --l2-2q-k) shift; need_arg L2_2Q_K --l2-2q-k "$@" ;;
    --l2-2q-hys) shift; need_arg L2_2Q_HYS --l2-2q-hys "$@" ;;
    --l2-2q-min-heat) shift; need_arg L2_2Q_MIN_HEAT --l2-2q-min-heat "$@" ;;
    --l2-2q-verify) shift; need_arg L2_2Q_VERIFY --l2-2q-verify "$@" ;;
    --route-alpha) shift; need_arg ROUTE_ALPHA --route-alpha "$@" ;;
    --dyn-draft) shift; need_arg DYN_DRAFT --dyn-draft "$@" ;;
    --dyn-draft-m) shift; need_arg DYN_DRAFT_M --dyn-draft-m "$@" ;;
    --dyn-draft-verify) shift; need_arg DYN_DRAFT_VERIFY --dyn-draft-verify "$@" ;;
    --dyn-draft-meta) shift; need_arg DYN_DRAFT_META --dyn-draft-meta "$@" ;;
    --dec-stats) shift; need_arg DEC_STATS --dec-stats "$@" ;;
    --dec-prof) shift; need_arg DEC_PROF --dec-prof "$@" ;;
    --route-trace) shift; need_arg ROUTE_TRACE --route-trace "$@" ;;
    --pf-timing) shift; need_arg PF_TIMING --pf-timing "$@" ;;
    --nccl-lib) shift; need_arg NCCL_LIB --nccl-lib "$@" ;;
    --exe) shift; need_arg EXE --exe "$@" ;;
    --build-dir) shift; need_arg BUILD_DIR --build-dir "$@" ;;
    --run-json) shift; need_arg RUN_JSON --run-json "$@" ;;
    --log) shift; need_arg LOG_PATH --log "$@" ;;
    --config) shift; need_arg CONF --config "$@" ;;
    --dry-run) DRY_RUN=1 ;;
    --write-config) WRITE_CONFIG=1 ;;
    --check) CHECK_ONLY=1 ;;
    --wait) WAIT=1 ;;
    --print-systemd) PRINT_SYSTEMD=1 ;;
    --no-server) SERVER=0 ;;
    --force) FORCE=1 ;;
    *) die "unknown argument \"$1\" (see --help)" ;;
    esac
    shift
done

# ---------------------------------------------------------------- guards, numbers
# CUDA_LAUNCH_BLOCKING serialises every launch, and the collective start-up of this engine does not survive that
# (measured on a two-card run: the second card sticks at 100 % inside ncclCommInitAll for more than 210 s). No
# setting here repairs it, so refuse before anything is allocated. This one is fatal even with --force.
LB="${CUDA_LAUNCH_BLOCKING:-}"
if [ -n "$LB" ] && [ "$LB" != "0" ] && [ "$LB" != "off" ] && [ "$LB" != "false" ]; then
    die "CUDA_LAUNCH_BLOCKING=$LB is set, and this engine hangs in its collective start-up with it on.
       Unset it for this run: env -u CUDA_LAUNCH_BLOCKING $0 ..." 65
fi

need_num() {
    local name="$1" v="$2" lo="$3" hi="$4"
    case "$v" in
    '' | *[!0-9]*) die "$name must be a whole number between $lo and $hi (got \"$v\")" ;;
    esac
    if [ "$v" -lt "$lo" ] || [ "$v" -gt "$hi" ]; then die "$name must be between $lo and $hi (got $v)"; fi
}

need_num PORT "$PORT" 1 65535
need_num MEM_CAP_GIB "$MEM_CAP_GIB" 1 4096
need_num CPU_PCT "$CPU_PCT" 1 100
need_num VRAM_PCT "$VRAM_PCT" 1 100
need_num MLOCK_MAX_GIB "$MLOCK_MAX_GIB" 0 4096
need_num MEM_SWAP_MAX "$MEM_SWAP_MAX" 0 4096
need_num RESERVE "$RESERVE" 0 1024
case "$USE_CGROUP" in auto | on | off) ;; *) die "USE_CGROUP wants auto, on or off (got \"$USE_CGROUP\")" ;; esac
case "$DRAFTING" in mtp | dflash2 | auto | off) ;; *) die "DRAFTING wants mtp, dflash2, auto or off" ;; esac
case "$MODE" in
auto | tp | tp+booster | l1+booster | single) ;;
*) die "MODE wants auto, tp, tp+booster, l1+booster or single (got \"$MODE\")" ;;
esac
# The L2 tiering knobs are small enums the engine reads directly, and a typo here is expensive to find later: 2 means
# "the booster computes its resident experts only", while any other non-zero value streams weights as well. Say so
# before the model is loaded rather than letting the engine guess. Empty means "not set", which stays the engine's
# own default.
if [ -n "$L2_PF" ]; then case "$L2_PF" in 0 | 1 | 2) ;; *) die "L2_PF wants 0, 1 or 2 (got \"$L2_PF\")" ;; esac; fi
if [ -n "$L2_DIRECT_LOAD" ]; then
    case "$L2_DIRECT_LOAD" in 0 | 1) ;; *) die "L2_DIRECT_LOAD wants 0 or 1 (got \"$L2_DIRECT_LOAD\")" ;; esac
fi
# The host MoE worker is a plain on/off and the resolution below only ever derives 1 from it, so anything other
# than 0 or 1 is a typo - and a typo here is a tier that answers nothing for the length of the run.
if [ -n "$CPU_MOE" ]; then
    case "$CPU_MOE" in 0 | 1) ;; *) die "CPU_MOE wants 0 or 1 (got \"$CPU_MOE\")" ;; esac
fi
# The fifth axis of the placement: how fast this box reads its own RAM. It is not an engine knob - the engine never
# sees it - it is how the planner prices an expert that landed on no card, so it is handed over as the environment
# variable tp_common.sh and tp_solver.py read. A number with a decimal point is fine ("62.5"), anything else is a
# typo that would otherwise quietly switch the axis off.
if [ -n "$HOST_RAM_BW" ]; then
    case "$HOST_RAM_BW" in
    '' | . | *[!0-9.]* | *.*.*) die "HOST_RAM_BW wants GB/s as a number, not \"$HOST_RAM_BW\"" ;;
    esac
    STRATA_TP_HOST_RAM_BW="$HOST_RAM_BW"
    export STRATA_TP_HOST_RAM_BW
fi

# ------------------------------------------------------------------- which cards
# Cards are named the way nvidia-smi numbers them. Nothing in this launcher assumes two of them, a certain model
# name, or that every card is the same: the only hard rule is a card count the split engine is built for.
# Empty in, empty out: pipefail makes the grep below fail the whole pipeline when the list has no numbers in it, and
# under set -e that would end the run at an ordinary "nobody named any card".
norm_list() {
    printf '%s\n' "$1" | tr ',' '\n' | tr -d ' \t' | grep -E '^[0-9]+$' | paste -sd, - || true;
}

# What the plan measured, in the few lines that change what a person does next: the cards that were thrown out and
# why, whether the fit was judged against free VRAM or only installed VRAM, and what the solver itself flagged.
# install.sh carries the long version of this; run.sh keeps it short because a launcher that explains itself for
# thirty lines every start stops being a launcher. A box planned by the shell rules (no python3, or
# STRATA_TP_SOLVER=0) fills none of these fields, and then nothing at all is printed - no empty headings.
plan_notes() {
    local pn_i pn_why ln
    if [ -n "${TP_REC_EXCLUDED:-}" ]; then
        while IFS='|' read -r pn_i pn_why; do
            [ -n "$pn_why" ] && warn "[plan] $pn_why"
        done <<<"$TP_REC_EXCLUDED"
    fi
    while IFS= read -r ln; do
        [ -n "$ln" ] && note "[plan] $ln"
    done <<<"${TP_REC_NOTES:-}"
    while IFS= read -r ln; do
        [ -n "$ln" ] && warn "[plan] $ln"
    done <<<"${TP_REC_WARNS:-}"
    if [ "${TP_REC_BASIS:-}" = installed ]; then
        warn "[plan] no card here had enough VRAM free while the rest of the box runs, so this fit was measured"
        warn "[plan]   against installed VRAM: free the desktop, or the plan is a wish"
    fi
}

L2_GIVEN=1
if [ -z "$L2_GPU" ]; then L2_GIVEN=0; fi
GPUS_GIVEN=1
if [ -z "$GPUS" ]; then GPUS_GIVEN=0; fi
GPUS="$(norm_list "$GPUS")"
# How big the model is decides how much of a card a plan has to leave for weights, so the planner is asked with the
# real number instead of the 78 GB class default it ships with: a split GGUF adds up across its parts, and a folder
# resolves to the head part of one. Not knowing the model is not an error - rc 1 leaves the defaults standing, which
# is what --help or --print-systemd on a fresh clone needs.
MODEL_GIB="$(tp_model_gib "$MODEL" 2>/dev/null)" || MODEL_GIB=""
# The draft head is the part that has to live inside VRAM beside the dense weights, so whether this run gets one
# changes which cards fit at all. --drafting off and dflash2 say so by name, and a run whose --mtp folder is not on
# disk gets no head either: the asset pass below turns that into drafting off, so the plan should match it instead of
# refusing a placement this run really can serve.
MTP_NEEDED=1
case "$DRAFTING" in off | dflash2) MTP_NEEDED=0 ;; esac
if [ "$MTP_NEEDED" = 1 ] && { [ -z "$MTP" ] || [ ! -d "$MTP" ]; }; then MTP_NEEDED=0; fi
# What the placement decided to keep back on each decoding card, in GiB. The solver sizes that promise against the
# model this run is about to carry - the resident dense set, the draft head it really has, the context it was asked
# for - while the shell rule below only knows how many cards there are. One number has to be the answer, and it is
# the one that knows what is being loaded: the conf install.sh writes and this launcher both take the solver's
# figure as-is, so a box can never read 7.60 from its file and 4.78 from the launcher that starts it. The shell
# number stays as the floor underneath, for a box with no python3, with STRATA_TP_SOLVER=0, or with a hand-named
# placement the solver would not judge at all.
SOLVER_RESERVE=""
take_solver_reserve() {
    if [ "${TP_REC_PLAN_SRC:-}" = solver ] && [ -n "${TP_REC_RESERVE:-}" ]; then
        SOLVER_RESERVE="$(awk -v v="$TP_REC_RESERVE" 'BEGIN { printf "%.2f", v + 0 }')"
    fi
}
if [ -z "$GPUS" ]; then
    if ! STRATA_TP_MODEL_GIB="$MODEL_GIB" STRATA_TP_MAX_CTX="$MAX_CTX" STRATA_TP_MTP_REQ="$MTP_NEEDED" \
        tp_role_plan "$MODE"; then
        die "no card placement fits this box: ${TP_REC_WHY:-nvidia-smi answered nothing}. Name them with --gpus, or ask for another shape with --mode" 2
    fi
    take_solver_reserve
    GPUS="$TP_REC_GPUS"
    if [ "$L2_GIVEN" = 0 ]; then L2_GPU="$TP_REC_L2"; fi
    plan_notes
    # What the placement would read best with. Named here, not exported: an unset FNX_* knob stays the engine's own
    # default, and a launcher that quietly turns on tiering knobs nobody asked for is how a "same machine" run stops
    # being reproducible. install.sh writes these into the conf it generates, so a normal install does get them.
    if [ -n "${TP_REC_EXTRA:-}" ]; then
        note "[plan] reads best with ${TP_REC_EXTRA//;/, }; not applied unless you name them (--l2-pf, --l2-dec, ...)"
    fi
    note "[auto] ${TP_REC_WHY}"
fi
dups="$(printf '%s' "$GPUS" | tr ',' '\n' | grep -v '^$' | sort | uniq -d | head -n1)"
if [ -n "$dups" ]; then die "GPUS names card $dups more than once"; fi
NCOUNT="$(printf '%s' "$GPUS" | tr ',' '\n' | grep -c .)"
if [ -z "$CARDS" ]; then CARDS="$NCOUNT"; fi
need_num CARDS "$CARDS" 1 8
case "$CARDS" in
1 | 2 | 3 | 4 | 6 | 8) ;;
*) die "the split engine is built for 1, 2, 3, 4, 6 or 8 cards (CARDS=$CARDS)" ;;
esac
if [ "$CARDS" = 1 ]; then
    # One card carries the whole model, so there is no collective to set up and no libnccl to load. The second card
    # of a l1+booster box is not a peer: it is ordinal 1 in the visible list and holds the expert tier (FNX_L2_GPU).
    note "[cards] 1 card does the tensor parallel by itself: strata-split-1 runs with no ring and no NCCL"
fi
if [ "$CARDS" != "$NCOUNT" ]; then
    die "GPUS=$GPUS names $NCOUNT cards but CARDS=$CARDS; they must agree"
fi

case "$L2_GPU" in none | NONE) L2_GPU="" ;; esac
L2_GPU="$(norm_list "$L2_GPU")"
L2_CARD=""
GPUS_EFF="$GPUS"
if [ -n "$L2_GPU" ]; then
    case ",$GPUS," in
    *",$L2_GPU,"*) die "card $L2_GPU already carries tensor parallel; --l2-gpu wants a card of its own (or none)" 64 ;;
    esac
    # FNX_L2_GPU is the ordinal inside CUDA_VISIBLE_DEVICES, not the nvidia-smi index: the L2 tier is always the
    # card after the tensor-parallel ones in the order this launcher hands over.
    L2_CARD="$CARDS"
    GPUS_EFF="$GPUS,$L2_GPU"
fi

# Cards named by hand are named for a reason - but the reason is often "this worked last week", on a box where a
# browser now holds 3 GiB of one card. The solver that would have picked the cards is asked whether the placement
# somebody already picked can still carry this model, draft head included, inside the VRAM that is actually free:
# a load that takes five minutes and then dies deserves to be refused in the first second. Only the capacity answers
# are acted on - a shape the rules refuse over a missing card or a link that is too far may be exactly what was
# decided on purpose, and the CARDS check above and the pre-flight below each have their own words for that.
PIN_BAD=""; PIN_TIGHT=""
if [ "$GPUS_GIVEN" = 1 ] && [ "${STRATA_TP_SOLVER:-1}" != 0 ] && tp_have python3; then
    pin_shape="$MODE"
    if [ "$pin_shape" = auto ]; then
        if [ "$NCOUNT" -ge 2 ]; then
            if [ -n "$L2_GPU" ]; then pin_shape="tp+booster"; else pin_shape="tp"; fi
        else
            if [ -n "$L2_GPU" ]; then pin_shape="l1+booster"; else pin_shape="single"; fi
        fi
    fi
    pin_l2=""
    case "$pin_shape" in tp+booster | l1+booster) pin_l2="$L2_GPU" ;; esac
    if ! STRATA_TP_MODEL_GIB="$MODEL_GIB" STRATA_TP_MAX_CTX="$MAX_CTX" STRATA_TP_MTP_REQ="$MTP_NEEDED" \
        STRATA_TP_FORCE_GPUS="$GPUS" STRATA_TP_FORCE_L2="$pin_l2" tp_role_plan "$pin_shape"; then
        case "${TP_REC_WHY:-}" in
        *"GiB usable"* | *"no room left for an expert arena"* | *"MTP was not switched off"*)
            PIN_BAD="${TP_REC_WHY}" ;;
        esac
    else
        take_solver_reserve
        if [ "${TP_REC_BASIS:-}" = installed ]; then
            # Legal, but only against the VRAM the card has once nothing else runs on it. One warning, never a stop:
            # closing the desktop is the whole fix, and stopping a server that would have started is its own bug.
            PIN_TIGHT=1
        fi
    fi
fi

# SM = the oldest architecture among the cards this run touches; FAT = the newer ones, built alongside it.
SM="${STRATA_TP_SM:-}"
if [ -z "$SM" ]; then
    TP_REC_GPUS="$GPUS"
    TP_REC_L2="none"
    if [ -n "$L2_GPU" ]; then TP_REC_L2="$L2_GPU"; fi
    tp_rec_arch || true
    SM="$TP_REC_SM"
fi

# ---------------------------------------------------------------- derived limits
# HOST_RAM_GIB and VRAM_RESERVE are the engine's own budget knobs; both have a code default inside the engine, so
# this launcher only fills in a value when it can derive a better one from the box it is running on.
TOTAL_CPUS="$(grep -c ^processor /proc/cpuinfo 2>/dev/null || nproc 2>/dev/null || echo 1)"
if [ "$TOTAL_CPUS" -lt 1 ]; then TOTAL_CPUS=1; fi
if [ -z "$HOST_RAM_GIB" ]; then
    HOST_RAM_GIB=$((MEM_CAP_GIB - 24))
    if [ "$HOST_RAM_GIB" -lt 6 ]; then HOST_RAM_GIB=6; fi
fi
if [ -z "$VRAM_RESERVE" ]; then
    if [ -n "$SOLVER_RESERVE" ]; then
        VRAM_RESERVE="$SOLVER_RESERVE"
    else
        # The floor, from the shape alone: 15.2 GiB split over a tensor-parallel pool, or the single-card envelope
        # (9.5 GiB) when one card carries every dense tensor by itself. Either way the smallest card OF THE DECODE
        # POOL caps the promise - 40 % of it for a pool, 60 % for one card, floor 2 GiB - because a promise the
        # card cannot keep hurts twice: the pre-flight below stops a run that would have fit (rc 61), and the
        # engine's own expert budget, free VRAM minus this reserve (engine/src/split/src/model.cpp:1780-1793),
        # lands at zero. Neither number spends the card's last GiB either: of whatever that fixed cost leaves
        # over, only nine tenths goes to the experts and the tenth (floor half a GiB) stays with the card, since
        # prefill buffers and CUDA graphs are what die in that room - 8.50 was measured to be 3 MiB too tight on
        # a 22 GB card at 64K with the MTP head on. The card list here is GPUS and not the visible list: the
        # engine charges this to each of its NCARD cards (engine/src/split/src/model.cpp:1888), which are the
        # decoding pool, and the tier card beside them answers experts only - letting a 12 GB booster pull a
        # 22 GB pair's 7.60 down to 4.78 is how a 128K context with the MTP head on OOMed on cards that had the
        # room for it.
        MIN_VRAM_MIB="$(tp_gpu_rows 2>/dev/null | awk -F'|' -v list="$GPUS" '
            BEGIN { n = split(list, w, ","); for (i = 1; i <= n; i++) want[w[i]] = 1 }
            want[$1] && ($3 + 0 > 0) { if (m == 0 || $3 + 0 < m) m = $3 + 0 }
            END { print m + 0 }')"
        MIN_FREE_MIB="$({ tp_gpu_free_rows 2>/dev/null || true; } | awk -F'|' -v list="$GPUS" '
            BEGIN { n = split(list, w, ","); for (i = 1; i <= n; i++) want[w[i]] = 1 }
            want[$1] { if (m == 0 || $2 + 0 < m) m = $2 + 0 }
            END { print m + 0 }')"
        VRAM_RESERVE="$(tp_vram_reserve_gib "$CARDS" "${MIN_VRAM_MIB:-0}" "${MIN_FREE_MIB:-0}")"
    fi
fi
# The worker budget keeps CARDS + 2 CPUs away from the quota: the barrier-synced workers, one manager thread per card
# and the CUDA/server threads all live inside the same ceiling, and a worker count that fills the quota exactly ends
# up throttled. A cgroup that is in charge enforces the percent itself, so the engine must not multiply it again.
RESERVE_CPUS=$((CARDS + 2))
CG_LIKELY=0
if [ "$USE_CGROUP" != "off" ] && tp_have systemd-run && systemd-run --user --version >/dev/null 2>&1; then
    CG_LIKELY=1
fi
if [ -z "$CPU_THREADS" ]; then
    if [ "$CG_LIKELY" = 1 ]; then
        CPU_THREADS="$(awk -v t="$TOTAL_CPUS" -v p="$CPU_PCT" -v r="$RESERVE_CPUS" \
            'BEGIN { n = int(t * p / 100) - r; if (n < 1) n = 1; print n }')"
    else
        CPU_THREADS="$(awk -v t="$TOTAL_CPUS" -v p="$CPU_PCT" \
            'BEGIN { n = int(t * p / 100); if (n < 1) n = 1; print n }')"
    fi
fi

# ---------------------------------------------------------------------- the assets
# Paths only. The engine reads the model, the MTP draft layer and the tokenizer from here; nothing about which model
# this is, how big its vocabulary is or how many hidden layers it has is written into the launcher or the engine.
STOP=""
stop() {
    local reason="$1" code="${2:-2}"
    if [ "$FORCE" = 1 ]; then warn "$reason (starting anyway because of --force)"; return 0; fi
    printf '%s\n' "$reason" >&2
    printf 'run.sh: --force starts despite this, --help explains every knob\n' >&2
    exit "$code"
}

if [ -z "$MODEL" ]; then
    if [ "$PRINT_SYSTEMD" = 1 ]; then
        # A unit file is only a wrapper around this same command line, so printing it works on a fresh clone where
        # the model has not been chosen yet. Starting without one stays a stop.
        note "[systemd] no model yet: the unit below starts whatever MODEL= in $CONF points at later"
    else
        stop "no model to serve: --model /path/to/model.gguf (or the folder of a split set), or MODEL= in $CONF" 6
    fi
else
    # A folder is a legitimate thing to point at: a split GGUF set is one folder of parts, and the engine opens the
    # first part and finds the rest beside it. Ambiguity is a stop rather than a guess, because serving the wrong
    # model because a glob matched two of them is a mistake nobody notices until the answers look odd.
    if [ -d "$MODEL" ]; then
        if resolved_model="$(tp_resolve_model "$MODEL")"; then
            MODEL="$resolved_model"
        else
            stop "--model \"$MODEL\" is a folder and none of what it holds is obviously the model" 6
        fi
    fi
    case "$MODEL" in
    /*) ;;
    *) MODEL="$(cd "$(dirname "$MODEL")" 2>/dev/null && printf '%s/%s' "$(pwd)" "$(basename "$MODEL")")" ;;
    esac
    if [ ! -f "$MODEL" ]; then stop "the model file does not exist: $MODEL" 6; fi
fi
if [ -z "$PACK" ]; then
    if [ -n "$MODEL" ]; then PACK="$(dirname "$MODEL")"; fi
fi
if [ -n "$PACK" ] && [ ! -d "$PACK" ]; then stop "the model folder does not exist: $PACK" 6; fi
if [ -z "$TOKENIZER" ]; then
    if [ -n "$PACK" ]; then
        if [ -d "$PACK/tokenizer" ]; then TOKENIZER="$PACK/tokenizer"; else TOKENIZER="$PACK"; fi
    fi
fi
if [ -n "$TOKENIZER" ] && [ ! -d "$TOKENIZER" ]; then stop "the tokenizer folder does not exist: $TOKENIZER" 6; fi
if [ -z "$MODEL_NAME" ]; then
    if [ -n "$PACK" ]; then MODEL_NAME="$(basename "$PACK")"; else MODEL_NAME="strata"; fi
fi

# A model without its MTP draft layer is the one asset a first install often does not have, so it is handled as a
# skip rather than a wall - but the skip has to be honest about what stops working. A strata-split build refuses to
# start without --mtp (engine/src/split/tools/sfnx.cpp:129), while server.py has a way round it: when the split
# engine refuses, start_engine_or_fallback serves the same model over the normal layer split with one plain line
# (terminal/serve/test_split_fallback.py). So the server path continues with drafting off, and only the path that
# execs the split binary by itself --no-server, where the exit is immediate and nothing falls back - stops.
if [ -n "$MTP" ] && [ ! -d "$MTP" ]; then stop "the MTP draft directory does not exist: $MTP" 6; fi
if [ -z "$MTP" ] || [ ! -d "$MTP" ]; then
    MTP=""
    if [ "$DRAFTING" != "off" ]; then DRAFTING="off"; fi
    # The dynamic draft vocabulary re-seats rows of the draft head, so with no draft layer it has nothing to
    # re-seat: saying so here is the difference between a silent no-op and a switch people believe is on.
    if [ -n "$DYN_DRAFT" ] && [ "$DYN_DRAFT" != 0 ]; then
        warn "no MTP draft layer: FNX_DYN_DRAFT=$DYN_DRAFT changes nothing, because there is no draft head to swap"
    fi
    # Someone who names an --exe decides: a non-split engine may draft another way, so only a strata-split binary
    # (or no --exe at all, which means this launcher's own search for engine/strata-split-N) is held to --mtp.
    if [ -z "$EXE" ] || printf '%s\n' "$EXE" | grep -Eq 'strata-split'; then
        why="no MTP draft layer: a strata-split build needs --mtp to draft (engine/src/split/tools/sfnx.cpp:129)"
        if [ "$SERVER" = 0 ]; then
            stop "$why, and nothing falls back here because the engine runs alone. --mtp, or --force" 6
            warn "  running a split engine with no draft layer is what --force buys here: it starts anyway"
        else
            warn "$why. Continuing with drafting off: server.py serves this model over the normal layer split."
            warn "  --mtp, the folder that holds the draft layer, is what turns the split engine on"
        fi
    fi
fi

# The draft vocabulary. "en" is the vocabulary this tree ships, "rt" is the one inside the MTP directory, anything
# else is a path. A named vocabulary that is not on disk does not stop the run: the argument is dropped and the
# engine drafts over its whole vocabulary instead, which is what it did before this knob existed.
DRAFT_VOCAB=""
case "${DRAFT_VOCAB_REQ:-}" in
en)
    for cand in "$STRATA_HOME/engine/draft_vocab_en.bin" "$STRATA_HOME/engine/src/split/data/draft_vocab_en.bin" \
                "$STRATA_HOME/terminal/data/draft_vocab_en.bin"; do
        if [ -f "$cand" ]; then DRAFT_VOCAB="$cand"; break; fi
    done
    ;;
rt)
    if [ -n "$MTP" ]; then DRAFT_VOCAB="$MTP/draft_vocab.bin"; fi
    ;;
'') ;;
*) DRAFT_VOCAB="$DRAFT_VOCAB_REQ" ;;
esac
if [ -n "$DRAFT_VOCAB_REQ" ] && [ ! -f "$DRAFT_VOCAB" ]; then
    warn "no draft vocabulary at \"$DRAFT_VOCAB_REQ\" (${DRAFT_VOCAB:-not found}); starting without --draft-vocab"
    DRAFT_VOCAB=""
fi

# --------------------------------------------------------------- the engine binary
# Built by scripts/tp/install.sh, or named with --exe / STRATA_TP_EXE. The name carries the card count and the
# architecture because the engine refuses a card whose compute capability it was not built for (CMakeLists:17).
SPLIT_EXE=""
if [ -n "$EXE" ]; then
    if [ -x "$EXE" ]; then SPLIT_EXE="$EXE"; fi
else
    for cand in "$STRATA_HOME/engine/strata-split-$CARDS-sm$SM" "$STRATA_HOME/engine/strata-split-$CARDS"; do
        if [ -x "$cand" ]; then SPLIT_EXE="$cand"; break; fi
    done
fi
if [ -z "$SPLIT_EXE" ]; then
    for bd in "$BUILD_DIR"; do
        case "$bd" in /*) ;; *) bd="$STRATA_HOME/$bd" ;; esac
        if [ -x "$bd/src/split/strata-split-$CARDS" ]; then SPLIT_EXE="$bd/src/split/strata-split-$CARDS"; break; fi
    done
fi
if [ -z "$SPLIT_EXE" ]; then
    why="no engine binary for $CARDS cards. Build one with scripts/tp/install.sh,"
    why="$why or name one with --exe / STRATA_TP_EXE"
    stop "$why" 3
fi

# ----------------------------------------------------------------- pre-flight stops
# Every one of these is a stop, not a warning: this launcher is used to bring up a shared machine, and a run that
# starts while its port is taken or its cards are already full wastes minutes of load time to fail later.
port_busy() {
    local p="$1"
    if tp_have ss; then
        ss -ltn 2>/dev/null | awk '{print $4}' | grep -Eq "[:.]$p\$" && return 0
        return 1
    fi
    if [ -n "$PY" ]; then
        "$PY" - "$p" <<'PYPORT' && return 0
import socket, sys
s = socket.socket()
try:
    s.bind(("127.0.0.1", int(sys.argv[1])))
except OSError:
    sys.exit(0)
finally:
    s.close()
sys.exit(1)
PYPORT
    fi
    hexp="$(printf '%04X' "$p")"
    awk -v h=":$hexp" '$4 ~ h"$" { found = 1 } END { exit found ? 0 : 1 }' /proc/net/tcp 2>/dev/null && return 0
    return 1
}

# VRAM_RESERVE is what a DECODING card has to keep for the dense set, its MTP head, the KV cache and the runtime.
# The expert tier card keeps none of those things: it answers experts in an arena it sizes for itself, and the
# engine never lets that arena fall below 2 GiB (engine/src/split/src/l2_offload.cu:1829,1980). Checking the
# tier against the decoder's promise is what stopped a working field placement - a 22 GiB decoder next to a
# 12 GiB tier with 9.1 GiB free, where VRAM_RESERVE had grown past 10 GiB and the tier "failed" a promise it
# was never the subject of. Each card is now held to the number that belongs to its job: GPUS to VRAM_RESERVE,
# and L2_GPU to L2_RESERVE_GIB plus the half GiB of arena margin (2.5 GiB when nothing was named).
check_gpu_free() {
    local rows want_mib l2_want_gib l2_want l2_bad="" have idx bad=""
    rows="$(nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits 2>/dev/null | tr -d ' ')"
    want_mib="$(awk -v g="$VRAM_RESERVE" 'BEGIN { printf "%d", g * 1024 }')"
    while IFS='|' read -r idx have; do
        [ -n "$idx" ] || continue
        if [ "${have:-0}" -lt "$want_mib" ]; then bad="$bad $idx(${have}MiB)"; fi
    done < <(printf '%s\n' "$rows" | awk -F',' -v list="$GPUS" '
        BEGIN { n = split(list, w, ","); for (i = 1; i <= n; i++) seen[w[i]] = 1 }
        { if (seen[$1]) printf "%s|%s\n", $1, $2 }')
    if [ -n "$bad" ]; then
        stop "decoding cards with less free VRAM than the $VRAM_RESERVE GiB they were promised:$bad" 61
        return 1
    fi
    [ -n "$L2_GPU" ] || return 0
    l2_want_gib="$(awk -v g="$L2_RESERVE_GIB" -v m="$ARENA_MARGIN_GIB" '
        BEGIN { g = g + 0; if (g <= 0) g = 2; printf "%.2f", g + m }')"
    l2_want="$(awk -v g="$l2_want_gib" 'BEGIN { printf "%d", g * 1024 }')"
    while IFS='|' read -r idx have; do
        [ -n "$idx" ] || continue
        if [ "${have:-0}" -lt "$l2_want" ]; then l2_bad="$l2_bad $idx(${have}MiB)"; fi
    done < <(printf '%s\n' "$rows" | awk -F',' -v list="$L2_GPU" '
        BEGIN { n = split(list, w, ","); for (i = 1; i <= n; i++) seen[w[i]] = 1 }
        { if (seen[$1]) printf "%s|%s\n", $1, $2 }')
    if [ -n "$l2_bad" ]; then
        stop "the expert tier card has less free VRAM than the ${l2_want_gib} GiB its arena was promised:$l2_bad" 61
        return 1
    fi
    return 0
}

# -------------------------------------------------------------- the pre-flight stops
# A load takes minutes, so anything that would make it useless is checked before the first byte is read. Each stop
# names the rc it exits with and the way out; --force turns them into warnings for someone who knows better.
preflight() {
    if port_busy "$PORT"; then
        stop "port $PORT is already answering on this machine. Use --port / PORT, or stop the server that owns it" 64
    fi
    # The ceiling is not a demand, it is a cap: MemoryMax only bites when the group crosses it, so a ceiling
    # between what is free right now and what the box has is normal and must start. What has to be judged is the
    # same number the engine judges before it plans a byte of host RAM - ram_allowance_gib(),
    # engine/src/tpopt/tp_opt.hpp:102-107, copied as tp_ram_allowance_gib() - the ceiling minus whatever the rest
    # of the box is already holding, bounded by MemAvailable. Two stops, and only two:
    #   1. a ceiling above the installed RAM is a typo, not a cap, and no cgroup can honour it;
    #   2. an allowance that cannot hold the plan, once RESERVE is taken off it, is the real failure - the engine
    #      needs the host expert tables plus FNX_RAM_MARGIN_GIB (4.0 by default, model.cpp:2035) on top of the
    #      FNX_RAM_MIN_GIB floor (6.0, model.cpp:2034), so 8 GiB is the smallest thing that can be worth loading.
    # RESERVE comes off the allowance rather than the ceiling, because it is RAM this run promises somebody else.
    local total avail allow usable
    total="$(tp_mem_total_gib)"; avail="$(tp_mem_avail_gib)"
    if [ "$total" -gt 0 ] && [ "$MEM_CAP_GIB" -gt "$total" ]; then
        stop "MEM_CAP_GIB is ${MEM_CAP_GIB} GiB but this box only has ${total} GiB of RAM installed. Lower --mem-cap-gib / MEM_CAP_GIB" 62
    fi
    allow="$(tp_ram_allowance_gib "$MEM_CAP_GIB")"
    usable=$((allow - RESERVE))
    if [ "$allow" = "-1" ]; then
        warn "cannot read MemTotal / MemAvailable here, so the ${MEM_CAP_GIB} GiB ceiling goes unchecked"
    elif [ "$usable" -lt 8 ]; then
        stop "MemAvailable is ${avail} GiB of ${total} GiB and the rest of this box is already holding $((total - avail)) GiB, so the ${MEM_CAP_GIB} GiB ceiling leaves ${allow} GiB for the engine, ${usable} GiB once RESERVE ${RESERVE} is off that - under the 8 GiB the tables need. Free RAM, raise the ceiling if the box really has more, or --force to start anyway" 62
    else
        note "[mem] ceiling ${MEM_CAP_GIB} GiB of ${total} GiB RAM: ${allow} GiB free for the engine, ${usable} GiB after RESERVE ${RESERVE} (floor 8 GiB)"
    fi
    if [ "$SERVER" = 1 ] && [ -z "$PY" ]; then
        stop "python3 is needed for terminal/serve/server.py. Use --no-server to run the engine on its own" 5
    fi
    if [ "$USE_CGROUP" = "on" ] && [ "$CG_LIKELY" != 1 ]; then
        stop "USE_CGROUP=on but no systemd-run --user scope can be made here. USE_CGROUP=auto falls back to soft caps" 4
    fi
    # The card-capacity verdict was worked out next to the card list, where the reason is still obvious; it fires
    # here because a stop is not a function this early in the script has yet. rc 63: the engine would have found
    # the same thing out by failing to allocate, after reading tens of gigabytes of weights.
    if [ -n "$PIN_TIGHT" ]; then
        warn "the cards that were named fit only because the plan counted their installed VRAM - what is free on them"
        warn "  right now may not be. Close what is using the card, or name others with --gpus / --l2-gpu"
    fi
    if [ -n "$PIN_BAD" ]; then
        stop "the cards that were named cannot carry this model with its MTP head: $PIN_BAD" 63
    fi
    if tp_have nvidia-smi; then check_gpu_free; fi
}

if [ "$DRY_RUN" = 1 ] || [ "$CHECK_ONLY" = 1 ] || [ "$PRINT_SYSTEMD" = 1 ]; then
    # a dry run judges the plan, not the machine: no port bind, no VRAM read, so it works next to a running server
    if [ "$SERVER" = 1 ] && [ -z "$PY" ]; then
        stop "python3 is needed for terminal/serve/server.py. Use --no-server to run the engine on its own" 5
    fi
    if [ "$USE_CGROUP" = "on" ] && [ "$CG_LIKELY" != 1 ]; then
        stop "USE_CGROUP=on but no systemd-run --user scope can be made here" 4
    fi
    # The capacity verdict is the one machine-shaped thing worth reporting here, because it was already worked out
    # from the card list: warn, but do not stop, so --check next to a running server still describes the plan.
    if [ -n "$PIN_TIGHT" ]; then
        warn "[plan] those cards fit only against installed VRAM; what is free right now may not be enough"
    fi
    if [ -n "$PIN_BAD" ]; then
        warn "[plan] the cards that were named cannot carry this model with its MTP head:"
        warn "[plan]   $PIN_BAD"
        warn "[plan] a real start stops here (rc 63): --gpus / --l2-gpu names other cards, --force starts anyway"
    fi
else
    preflight
fi

# ------------------------------------------------- the host worker the tier answers through
# FNX_CPU_MOE opens the host MoE worker, and the tier's own decode worker opens inside that same gate: the gate is
# engine/src/split/src/engine.cu:434, and engine/src/split/src/engine.cu:657 is the l2::dec::open() sitting within
# it. Ask for FNX_L2_DEC=1 without the worker and the arena half of every Decode round answers nothing in silence -
# and with FNX_L2_DIRECT_LOAD=1 those experts hold no host copy to fall back on either, so the first window that
# reads one takes an illegal memory access instead of an answer. Hence the derivation: a tier asked to decode
# implies the worker, and a run that insists on --cpu-moe 0 has its contradiction reported in the first second
# rather than five minutes of weights later.
CPU_MOE_EFF="$CPU_MOE"
CPU_MOE_AUTO=0
if [ -n "$L2_CARD" ] && [ "$L2_DEC" = 1 ] && [ "$CPU_MOE" != 0 ]; then
    CPU_MOE_EFF=1
    [ -n "$CPU_MOE" ] || CPU_MOE_AUTO=1
fi
if [ -n "$L2_CARD" ] && [ "$CPU_MOE" = 0 ]; then
    if [ "$L2_DIRECT_LOAD" = 1 ]; then
        stop "CPU_MOE=0 closes the host MoE worker, and the tier's own decode worker opens inside it: FNX_L2_DEC=1 would answer nothing for the arena, while FNX_L2_DIRECT_LOAD=1 left those experts with no host copy to read back. --cpu-moe 1 is what a tier that decodes gets by itself, --l2-direct-load 0 keeps the host originals, or --force starts with the direct load turned off" 66
        L2_DIRECT_LOAD=0
    elif [ "$L2_DEC" = 1 ]; then
        warn "CPU_MOE=0 closes the host MoE worker, and the tier's own decode worker opens inside it: FNX_L2_DEC=1 will answer nothing on tier card $L2_GPU"
    fi
fi

# ------------------------------------------------------------------------ exports
# An unset knob is not exported at all, which is what keeps a plain run identical to an upstream one: the engine
# then reads its own code default instead of a value this launcher invented. Anything the engine understands but
# this script does not name can still be put in the environment by hand - the run config copies every FNX_* and
# STRATA_TP_* variable it sees, so a hand-set knob reaches the engine through the server too.
xrt() {
    if [ -n "${2:-}" ]; then export "$1=$2"; fi
}

# cpu_allow() reads STRATA_TP_CPU_PCT before FNX_CPU_PCT (engine/src/tpopt/tp_opt.hpp:126), so both must carry the
# same number: a cgroup that enforces the quota already IS the percentage, and the engine must not multiply it again.
ENGINE_CPU_PCT="$CPU_PCT"
if [ "$CG_LIKELY" = 1 ]; then ENGINE_CPU_PCT=100; fi
export STRATA_TP_CPU_PCT="$ENGINE_CPU_PCT" FNX_CPU_PCT="$ENGINE_CPU_PCT"
export STRATA_TP_MEM_CAP_GIB="$MEM_CAP_GIB" FNX_RAM_LIMIT_GB="$MEM_CAP_GIB"
export STRATA_TP_VRAM_PCT="$VRAM_PCT" FNX_VRAM_PCT="$VRAM_PCT"
xrt FNX_VRAM_RESERVE_GIB "$VRAM_RESERVE"
xrt FNX_EXPERT_RAM_GIB "$HOST_RAM_GIB"
xrt FNX_CPU_THREADS "$CPU_THREADS"
xrt FNX_CPU_MOE "$CPU_MOE_EFF"
xrt STRATA_TP_MLOCK_MAX_GIB "$MLOCK_MAX_GIB"
xrt FNX_MAX_CTX "$MAX_CTX"
xrt FNX_TP_WAIT_MODE "$WAIT_MODE"
xrt FNX_TP_HOT_US "$HOT_US"
xrt FNX_TP_PARK_MS "$PARK_MS"
xrt FNX_TP_IDLE_US "$IDLE_US"
xrt FNX_TP_SPIN_PAUSES "$SPIN_PAUSES"
xrt FNX_TP_SLEEP_MS "$SPIN_SLEEP_MS"
xrt FNX_TP_WATCHDOG_S "$WATCHDOG_S"

# the L2 tier: read only when a card of its own was named, and addressed by the ordinal it gets in the visible list
if [ -n "$L2_CARD" ]; then
    export FNX_L2_GPU="$L2_CARD"
    xrt FNX_L2_GIB "$L2_GIB"
    xrt FNX_L2_RESERVE_GIB "$L2_RESERVE_GIB"
    xrt FNX_L2_PF "$L2_PF"
    xrt FNX_L2_DIRECT_LOAD "$L2_DIRECT_LOAD"
    xrt FNX_L2_DEC "$L2_DEC"
    xrt FNX_L2_DROP_HOST "$L2_DROP_HOST"
    xrt FNX_L2_PF_TIMING "$L2_PF_TIMING"
    xrt FNX_L2_DYN "$L2_DYN"
    xrt FNX_L2_2Q "$L2_2Q"
    xrt FNX_L2_2Q_K "$L2_2Q_K"
    xrt FNX_L2_2Q_HYS "$L2_2Q_HYS"
    xrt FNX_L2_2Q_MIN_HEAT "$L2_2Q_MIN_HEAT"
    xrt FNX_L2_2Q_VERIFY "$L2_2Q_VERIFY"
else
    # The engine only reads FNX_L2_* when it was given an L2 card, so a knob named without one would reach nothing.
    # Say so once instead of dropping it in silence: this is the trap that makes people think a switch is on.
    l2loose=""
    for kv in L2_GIB L2_RESERVE_GIB L2_PF L2_DEC L2_DROP_HOST L2_PF_TIMING L2_DYN L2_2Q L2_2Q_K L2_2Q_HYS \
              L2_2Q_MIN_HEAT L2_2Q_VERIFY L2_DIRECT_LOAD; do
        if [ -n "${!kv}" ]; then l2loose="$l2loose $kv"; fi
    done
    if [ -n "$l2loose" ]; then
        warn "no L2 tier: FNX_L2_* stays unset, so these L2 knobs change nothing:$l2loose"
    fi
fi
xrt FNX_MOE_WSHARE "$MOE_WSHARE"
xrt FNX_HC_W16 "$HC_W16"
xrt FNX_ATTN_QKV_FUSE "$ATTN_QKV_FUSE"
xrt FNX_ROUTE_ALPHA "$ROUTE_ALPHA"
xrt FNX_DYN_DRAFT "$DYN_DRAFT"
xrt FNX_DYN_DRAFT_M "$DYN_DRAFT_M"
xrt FNX_DYN_DRAFT_VERIFY "$DYN_DRAFT_VERIFY"
xrt FNX_DYN_DRAFT_META "$DYN_DRAFT_META"
xrt FNX_DEC_STATS "$DEC_STATS"
xrt FNX_DEC_PROF "$DEC_PROF"
xrt FNX_ROUTE_TRACE "$ROUTE_TRACE"
xrt FNX_PF_TIMING "$PF_TIMING"

# the collective library: prefer an explicit file, and let the engine dlopen libnccl.so.2 when nothing was found
# One card talks to nobody: the ring is compiled out of strata-split-1 (engine/src/split/src/engine.cu gates it on
# NCARD > 1), so a single-card run does not go looking for a collective library at all. A box with no libnccl
# anywhere then starts, which is the whole point of the one-decoding-card-plus-a-booster placement.
# An explicit FNX_RCCL_LIB counts as an explicit choice too: going looking for a system libnccl would overwrite it.
if [ -z "$NCCL_LIB" ] && [ -n "${FNX_RCCL_LIB:-}" ]; then NCCL_LIB="$FNX_RCCL_LIB"; fi
if [ -z "$NCCL_LIB" ] && [ "$CARDS" != 1 ]; then NCCL_LIB="$(tp_find_nccl || true)"; fi
if [ -n "$NCCL_LIB" ] && [ -e "$NCCL_LIB" ]; then
    export FNX_RCCL_LIB="$NCCL_LIB"
    nccl_dir="$(dirname "$NCCL_LIB")"
    case ":${LD_LIBRARY_PATH:-}:" in
    *":$nccl_dir:"*) ;;
    *) export LD_LIBRARY_PATH="$nccl_dir${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" ;;
    esac
fi

# ----------------------------------------------------------------- engine arguments
# Only the arguments the engine itself defines, and only the ones that have a value. The split engine is sFNX: it
# always runs as a server process and always drafts (engine/src/split/tools/sfnx.cpp:129), and server.py adds
# --serve / the layer split / the drafter choice itself on top of these.
ENGINE_ARGS=(--native "$MODEL")
if [ -n "$MTP" ]; then ENGINE_ARGS+=(--mtp "$MTP"); fi
if [ -n "$DRAFT_VOCAB" ]; then ENGINE_ARGS+=(--draft-vocab "$DRAFT_VOCAB"); fi
if [ -n "$MAX_CTX" ]; then ENGINE_ARGS+=(--max-context "$MAX_CTX"); fi
if [ -n "$SPEC" ]; then ENGINE_ARGS+=(--spec "$SPEC"); fi
if [ -n "$LOOKUP" ]; then ENGINE_ARGS+=(--lookup "$LOOKUP"); fi
if [ -n "$CACHE_MIB" ]; then ENGINE_ARGS+=(--conversation-cache-mib "$CACHE_MIB"); fi
if [ -n "$CACHE_SLOTS" ] && [ "$CACHE_SLOTS" != 0 ]; then
    ENGINE_ARGS+=(--conversation-cache-slots "$CACHE_SLOTS")
fi
if [ "$VISION" = 1 ]; then ENGINE_ARGS+=(--vision); fi

# ------------------------------------------------------------------- the run config
# terminal/serve/server.py builds the engine's command line from this file. "args" is the base of that command line
# (server.py only adds --serve, the layer split and the drafter flags to it), "gpu" is the nvidia-smi order, and
# "env" is the knob set the engine starts with, taken from what this script exported just above.
write_run_config() {
    local target="$1"
    if [ -z "$PY" ]; then die "python3 is needed to write the run config (--no-server skips it)" 5; fi
    "$PY" - "$target" "$STRATA_HOME" "$SPLIT_EXE" "$PORT" "$HOST" "$GPUS_EFF" "$TOKENIZER" "$MODEL_NAME" \
             "$LOG_PATH" "$DRAFTING" "$LAYER_SPLIT" "${ENGINE_ARGS[@]}" <<'PYCFG'
import json, os, sys

(tgt, home, exe, port, host, gpus, tok, name, log, drafting, layer_split) = sys.argv[1:12]
args = list(sys.argv[12:])
cfg = {
    # cwd is the engine's working directory. Pin it to the repository: deriving it from the binary's location would
    # follow the build tree when the binary came from one, and the engine reads its data files relative to here.
    "cwd": home,
    "tokenizer": tok,
    "model_name": name,
    "log": log,
    "port": int(port),
    "host": host,
    "gpu": [int(g) for g in gpus.split(",") if g.strip()],
    "gpus_asked": True,
    "split_engine": "on",
    "parallel": 1,
    "exe": exe,
    "args": args,
    "drafting": drafting,
    "layer_split": layer_split,
    "env": {k: v for k, v in os.environ.items() if k.startswith(("STRATA_TP_", "FNX_"))},
}
# ordered_gpus() reorders the visible cards by speed when the order is left to "auto", which would move the ordinal
# the L2 tier is addressed by. With a tier named, the order this launcher chose is the order the run config keeps.
if os.environ.get("FNX_L2_GPU", "") != "":
    cfg["gpu_order"] = "as_given"
text = json.dumps(cfg, indent=2, ensure_ascii=False)
if tgt == "-":
    sys.stdout.write(text + "\n")
else:
    with open(tgt, "w", encoding="utf-8") as f:
        f.write(text + "\n")
PYCFG
}

# ------------------------------------------------------------- the table-lock ceiling
# The engine raises the soft limit to the hard one and then locks weight tables inside what is left, so lowering
# hard is the only way to give it a ceiling (engine/src/split/src/memlock.hpp). Soft has to go first: dropping hard
# below the current soft makes the next setrlimit fail with EINVAL and nothing can be lowered at all afterwards.
apply_mlock_cap() {
    local cur_h cur_s target
    if [ "$MLOCK_MAX_GIB" = "0" ]; then
        note "[mlock] RLIMIT_MEMLOCK left as it is (MLOCK_MAX_GIB=0)"
        return 0
    fi
    cur_h="$(ulimit -Hl 2>/dev/null || echo unknown)"
    cur_s="$(ulimit -Sl 2>/dev/null || echo unknown)"
    target="$(awk -v w="$MLOCK_MAX_GIB" -v h="$cur_h" 'BEGIN { want = int(w * 1048576 + 0.5); if (want < 1) want = 1
        if (h !~ /^[0-9]+$/) { print want; exit }
        print (h + 0 < want ? h + 0 : want) }')"
    ulimit -Sl "$target" 2>/dev/null ||
        warn "cannot set the RLIMIT_MEMLOCK soft limit to ${target} KiB (staying at ${cur_s})"
    if [ "$cur_h" = "unlimited" ] || { [ "$cur_h" != "unknown" ] && [ "$cur_h" != "$target" ]; }; then
        ulimit -Hl "$target" 2>/dev/null ||
            warn "cannot lower the RLIMIT_MEMLOCK hard limit to ${target} KiB (staying at ${cur_h})"
    fi
    note "[mlock] RLIMIT_MEMLOCK soft ${cur_s} / hard ${cur_h} -> soft $(ulimit -Sl 2>/dev/null || echo '?') KiB," \
        "ceiling ${MLOCK_MAX_GIB} GiB"
}

# ------------------------------------------------------------------------- the cgroup
# A systemd-run --user scope is the ceiling that actually holds: the engine's own caps are only as good as its
# willingness to look. Two probes, because a property this systemd does not know is not the same thing as no
# cgroup v2 at all, and a box without user systemd (a container, cgroup v1) still gets a working soft-cap start.
soft_cap() {
    CG=()
    local n
    n="$(awk -v t="$TOTAL_CPUS" -v p="$CPU_PCT" 'BEGIN { n = int(t * p / 100); if (n < 1) n = 1; print n }')"
    CPU_THREADS="$n"
    export STRATA_TP_CPU_PCT="$CPU_PCT" FNX_CPU_PCT="$CPU_PCT" FNX_CPU_THREADS="$CPU_THREADS"
}

cg_probe() {
    local out
    if out="$("$@" /bin/true 2>&1)"; then
        CG_REASON=""
        return 0
    fi
    CG_REASON="$(printf '%s' "$out" | tr '\n\r' '  ' | cut -c1-200)"
    return 1
}

build_cgroup() {
    CG=()
    CG_REASON=""
    if [ "$USE_CGROUP" = "off" ] || ! tp_have systemd-run; then
        if [ "$USE_CGROUP" = "on" ]; then die "USE_CGROUP=on but systemd-run cannot make a scope here" 4; fi
        soft_cap
        return 0
    fi
    local swap_prop
    swap_prop="$MEM_SWAP_MAX"
    if [ "$MEM_SWAP_MAX" != "0" ]; then swap_prop="${MEM_SWAP_MAX}G"; fi
    local base=()
    base=(systemd-run --user --scope --property="MemoryMax=${MEM_CAP_GIB}G"
          --property="MemorySwapMax=${swap_prop}" --property="CPUQuota=$((CPU_PCT * TOTAL_CPUS))%")
    if [ "$OOMD_PREF" != "none" ] && cg_probe "${base[@]}" --property="ManagedOOMPreference=${OOMD_PREF}"; then
        CG=("${base[@]}" --property="ManagedOOMPreference=${OOMD_PREF}")
        note "[cgroup] scope: MemoryMax=${MEM_CAP_GIB}G MemorySwapMax=${swap_prop}" \
            "CPUQuota=$((CPU_PCT * TOTAL_CPUS))% ManagedOOMPreference=${OOMD_PREF}"
    elif cg_probe "${base[@]}"; then
        CG=("${base[@]}")
        if [ "$OOMD_PREF" != "none" ]; then
            warn "this systemd does not take ManagedOOMPreference=$OOMD_PREF; the scope was made without it"
        fi
        note "[cgroup] scope: MemoryMax=${MEM_CAP_GIB}G MemorySwapMax=${swap_prop} CPUQuota=$((CPU_PCT * TOTAL_CPUS))%"
    else
        if [ "$USE_CGROUP" = "on" ]; then die "no systemd-run --user scope can be made: $CG_REASON" 4; fi
        warn "no cgroup v2 scope here (${CG_REASON}); starting with the engine's own caps instead"
        soft_cap
    fi
}

# ------------------------------------------------------------------ the plan, printed
# One screen that answers "what would start here, and with which numbers on this box". The plan and every
# diagnostic go to stderr; only the --dry-run run config goes to stdout, so stdout stays pipeable. A switch
# prints nothing when nobody set it, and that absence is the point: not exported means the engine reads its own
# code default, which is what makes a plain run of this launcher identical to an upstream one.
prow() { printf '  %-17s %s\n' "$1" "$2"; }

kset() {
    local label="$1" name="$2" value
    value="${!name:-}"
    [ -n "$value" ] || return 0
    printf '  %-17s %s=%s\n' "$label" "$name" "$value"
}

plan() {
    local a allow
    printf 'run.sh: what would start on this box\n'
    prow repository "$STRATA_HOME"
    if [ -f "$CONF" ]; then prow conf "$CONF"; else prow conf "$CONF (absent: built-ins and the environment only)"; fi
    prow model "$MODEL"
    prow "mtp layer" "${MTP:-absent, so drafting falls back to off}"
    prow "draft vocab" "${DRAFT_VOCAB:-none}"
    prow tokenizer "$TOKENIZER"
    prow "model name" "$MODEL_NAME"
    prow engine "$SPLIT_EXE"
    if [ "$CARDS" = 1 ]; then
        prow cards "visible ${GPUS_EFF}: card ${GPUS} carries the model alone (no ring, no collective library)"
    else
        prow cards "visible ${GPUS_EFF}: tensor parallel over ${GPUS} (${CARDS} cards)"
    fi
    prow arch "sm_${SM:-unknown} (the oldest architecture among the cards this run touches)"
    l2shown="none (every visible card does tensor parallel)"
    if [ -n "$L2_GPU" ]; then l2shown="nvidia-smi card $L2_GPU, which is ordinal $L2_CARD"; fi
    prow "l2 tier" "$l2shown"
    prow service "$HOST:$PORT"
    prow "run config" "$RUN_JSON"
    prow log "$LOG_PATH"
    printf '\n  the limits this box gets\n'
    allow="$(tp_ram_allowance_gib "$MEM_CAP_GIB")"
    [ "$allow" = "-1" ] && allow="unknown"
    prow memory "${MEM_CAP_GIB} GiB process ceiling, ${HOST_RAM_GIB} GiB of it for the expert tables"
    prow "memory now" "$(tp_mem_avail_gib) GiB available of $(tp_mem_total_gib) GiB - the ${MEM_CAP_GIB} GiB ceiling leaves ${allow} GiB for the engine"
    prow vram "${VRAM_PCT} % of each card, ${VRAM_RESERVE} GiB per card kept back"
    prow mlock "${MLOCK_MAX_GIB} GiB of table locks (RLIMIT_MEMLOCK soft $(ulimit -Sl 2>/dev/null || echo '?') KiB now)"
    prow cpu "${CPU_PCT} % of ${TOTAL_CPUS} CPUs -> ${CPU_THREADS} worker threads, ${RESERVE_CPUS} kept for the barrier"
    prow swap "MemorySwapMax ${MEM_SWAP_MAX} GiB, ManagedOOMPreference ${OOMD_PREF}"
    prow cgroup "USE_CGROUP=${USE_CGROUP}: a systemd-run --user scope when one can be made, the engine's caps otherwise"
    printf '\n  engine command line (server.py adds --serve, the layer split and the drafter flags)\n'
    printf '    %s\n' "$SPLIT_EXE"
    for a in "${ENGINE_ARGS[@]}"; do printf '      %s\n' "$a"; done
    if [ "$SERVER" = 1 ]; then
        printf '\n  how it starts\n'
        printf '    %s %s/terminal/serve/server.py --engine strata --config\n' "$PY" "$STRATA_HOME"
        printf '      %s --host %s --port %s\n' "$RUN_JSON" "$HOST" "$PORT"
    else
        printf '\n  how it starts\n    the engine alone (--no-server): the line protocol on stdin, no HTTP port\n'
    fi
    printf '\n  switches this launcher exports (an unlisted one is unset: the engine keeps its own default)\n'
    prow drafting "$DRAFTING"
    prow "layer split" "$LAYER_SPLIT"
    prow vision "$VISION"
    kset "memory" STRATA_TP_MEM_CAP_GIB
    kset "memory" FNX_RAM_LIMIT_GB
    kset "memory" FNX_VRAM_PCT
    kset "memory" FNX_VRAM_RESERVE_GIB
    kset "memory" FNX_EXPERT_RAM_GIB
    kset "cpu" STRATA_TP_CPU_PCT
    kset "cpu" FNX_CPU_THREADS
    kset "context" FNX_MAX_CTX
    kset "collective lib" FNX_RCCL_LIB
    kset "waiting" FNX_TP_WAIT_MODE
    kset "waiting" FNX_TP_HOT_US
    kset "waiting" FNX_TP_PARK_MS
    kset "waiting" FNX_TP_IDLE_US
    kset "waiting" FNX_TP_SPIN_PAUSES
    kset "waiting" FNX_TP_SLEEP_MS
    kset "waiting" FNX_TP_WATCHDOG_S
    kset "l2 tier" FNX_L2_GPU
    kset "l2 tier" FNX_L2_GIB
    kset "l2 tier" FNX_L2_RESERVE_GIB
    kset "l2 prefill" FNX_L2_PF
    kset "l2 load path" FNX_L2_DIRECT_LOAD
    kset "l2 decode" FNX_L2_DEC
    # The worker the tier answers through, shown beside the tier switch that implies it: an implied 1 says so,
    # because the difference between "on beside a tier" and "the engine default" is exactly what a reader is here
    # to check.
    if [ "$CPU_MOE_AUTO" = 1 ]; then
        prow "host moe" "FNX_CPU_MOE=1, implied by FNX_L2_DEC=1 (the tier's worker opens inside the host one) - --cpu-moe 0 opts out"
    else
        kset "host moe" FNX_CPU_MOE
    fi
    kset "l2 host tier" FNX_L2_DROP_HOST
    kset "l2 timing" FNX_L2_PF_TIMING
    kset "l2 arena" FNX_L2_DYN
    kset "l2 2 queues" FNX_L2_2Q
    kset "l2 2 queues" FNX_L2_2Q_K
    kset "l2 2 queues" FNX_L2_2Q_HYS
    kset "l2 2 queues" FNX_L2_2Q_MIN_HEAT
    kset "l2 verify" FNX_L2_2Q_VERIFY
    kset "phase 9" FNX_MOE_WSHARE
    kset "phase 9" FNX_HC_W16
    kset "phase 9" FNX_ATTN_QKV_FUSE
    kset "routing" FNX_ROUTE_ALPHA
    kset "draft vocab swap" FNX_DYN_DRAFT
    kset "draft vocab swap" FNX_DYN_DRAFT_M
    kset "draft vocab swap" FNX_DYN_DRAFT_VERIFY
    kset "draft vocab swap" FNX_DYN_DRAFT_META
    kset "measurement" FNX_DEC_STATS
    kset "measurement" FNX_DEC_PROF
    kset "measurement" FNX_ROUTE_TRACE
    kset "measurement" FNX_PF_TIMING
}

# ------------------------------------------------------------------ a systemd unit
# The unit is printed, never installed: registering a service and starting it are decisions a person makes about
# their own machine, and this launcher has no business making them on a box it was only asked to describe. The
# numbers in it are the ones just resolved from the conf, so the file that lands in ~/.config/systemd/user enforces
# the same ceiling run.sh would have asked a systemd-run scope for.
print_systemd_unit() {
    local mlock
    if [ "$MLOCK_MAX_GIB" = 0 ]; then mlock="infinity"; else mlock="$((MLOCK_MAX_GIB * 1073741824))"; fi
    printf '# strata-tp.service - the Strata tensor-parallel engine of this box, started at login\n'
    printf '#\n'
    printf '# Written by scripts/tp/run.sh --print-systemd. That flag prints this and touches nothing: installing\n'
    printf '# it is your decision, and the user instance needs no root:\n'
    printf '#\n'
    printf '#     mkdir -p ~/.config/systemd/user\n'
    printf '#     ./scripts/tp/run.sh --print-systemd > ~/.config/systemd/user/strata-tp.service\n'
    printf '#     systemctl --user daemon-reload && systemctl --user start strata-tp\n'
    printf '#     curl -s -o /dev/null -w \"%%{http_code}\\n\" http://%s:%s/health\n' "$HOST" "$PORT"
    printf '#\n'
    printf '# --no-cgroup, because the systemd-run scope this script would make is a second ceiling nested inside\n'
    printf '# the one systemd already gives the service; the three properties below are that ceiling instead, so the\n'
    printf '# numbers are set in exactly one place. --wait keeps the service attached, which is what makes\n'
    printf '# "systemctl stop" actually stop the engine rather than orphan it. The engine writes its own output to\n'
    printf '# %s; journalctl --user -u strata-tp shows the launcher lines.\n' "$LOG_PATH"
    printf '[Unit]\n'
    printf 'Description=Strata inference server (tensor parallel over %s, port %s)\n' "$GPUS_EFF" "$PORT"
    printf 'Documentation=file://%s/README_tp_opt.en.md\n' "$STRATA_HOME"
    printf 'After=network-online.target\n'
    printf 'Wants=network-online.target\n'
    printf '\n'
    printf '[Service]\n'
    printf 'Type=simple\n'
    printf 'WorkingDirectory=%s\n' "$STRATA_HOME"
    printf 'ExecStart=%s/scripts/tp/run.sh --config %s --no-cgroup --wait\n' "$STRATA_HOME" "$CONF"
    printf 'Restart=on-failure\n'
    printf 'RestartSec=5\n'
    printf 'MemoryMax=%sG\n' "$MEM_CAP_GIB"
    if [ "$MEM_SWAP_MAX" = 0 ]; then
        printf 'MemorySwapMax=0\n'
    else
        printf 'MemorySwapMax=%sG\n' "$MEM_SWAP_MAX"
    fi
    printf 'CPUQuota=%s%%\n' "$((CPU_PCT * TOTAL_CPUS))"
    printf 'LimitMEMLOCK=%s\n' "$mlock"
    printf '\n'
    printf '[Install]\n'
    printf 'WantedBy=default.target\n'
}

# --------------------------------------------------------------------------- dispatch
# --check judges the box and the plan without starting anything and without binding the port, so it is safe next to
# a running server. --dry-run is the same plus the run config on stdout. --write-config is what a systemd unit or a
# container entrypoint uses when the process is started somewhere else.
if [ "$CHECK_ONLY" = 1 ]; then
    plan >&2
    note "[cgroup] $(tp_cgroup_state)"
    note "[check] every check passed; nothing was started"
    exit 0
fi

if [ "$DRY_RUN" = 1 ]; then
    plan >&2
    write_run_config -
    exit 0
fi

if [ "$WRITE_CONFIG" = 1 ]; then
    build_cgroup
    mkdir -p -- "$(dirname "$RUN_JSON")"
    write_run_config "$RUN_JSON"
    note "[write-config] wrote $RUN_JSON (no engine, no server)"
    exit 0
fi

if [ "$PRINT_SYSTEMD" = 1 ]; then
    plan >&2
    print_systemd_unit
    note "[systemd] the unit above is only printed: nothing was written, enabled or started"
    if [ "$MLOCK_MAX_GIB" = 0 ]; then mlock_note="unlimited"; else mlock_note="${MLOCK_MAX_GIB} GiB"; fi
    note "[systemd] its ceiling is the one this box resolved: MemoryMax ${MEM_CAP_GIB}G," \
        "CPUQuota $((CPU_PCT * TOTAL_CPUS)) percent, LimitMEMLOCK ${mlock_note}"
    exit 0
fi

# ----------------------------------------------------------------------------- start
# The ceiling has to be in place before the load starts, so the mlock cap and the scope wrap the process from its
# first byte. The engine reads its data files relative to its own cwd, which the run config pins to the repository.
apply_mlock_cap
build_cgroup
mkdir -p -- "$(dirname "$RUN_JSON")" "$(dirname "$LOG_PATH")"
write_run_config "$RUN_JSON"

if [ "$SERVER" = 0 ]; then
    note "[start] the engine alone on stdin: $SPLIT_EXE"
    export CUDA_VISIBLE_DEVICES="$GPUS_EFF"
    exec "${CG[@]}" "$SPLIT_EXE" "${ENGINE_ARGS[@]}"
fi

note "[start] terminal/serve/server.py --engine strata --config $RUN_JSON --host $HOST --port $PORT"
note "[start] the model takes minutes to load; the port answers only once it has"
setsid "${CG[@]}" "$PY" "$STRATA_HOME/terminal/serve/server.py" --engine strata --config "$RUN_JSON" \
    --host "$HOST" --port "$PORT" >>"$LOG_PATH" 2>&1 &
SRV=$!
if [ "$WAIT" = 1 ]; then
    note "[start] waiting on pid $SRV (Ctrl-C stops the launcher and, with it, the scope)"
    wait "$SRV"
    exit $?
fi
note "[start] pid $SRV, log $LOG_PATH"
note "[start] ready when this answers 200: curl -s -o /dev/null -w '%{http_code}\n' http://$HOST:$PORT/health"
note "[start] to stop it: kill $SRV (only this launcher's own process tree; a server you did not start here is safe)"
