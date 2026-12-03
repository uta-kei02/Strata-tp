# shellcheck shell=bash
# scripts/tp/tp_common.sh - the probes install.sh and run.sh share.
#
# Everything here reads the box through a command on PATH, so a mock nvidia-smi in front of PATH is enough to
# exercise every branch on a machine with no GPU at all. Nothing in this file names a product: the cards are
# read from nvidia-smi, the sizes come from that same output, and a missing tool is a line of advice rather
# than a hard stop. Sourced by scripts/tp/install.sh and scripts/tp/run.sh; it defines functions only.

TP_COMMON_LOADED=1

tp_have() { command -v "$1" >/dev/null 2>&1; }

# tp_warn / tp_note: diagnostics go to stderr, so stdout stays machine-readable (--dry-run, --write-config).
tp_warn() { printf '[warn] %s\n' "$*" >&2; }
tp_note() { printf '%s\n' "$*" >&2; }

# ------------------------------------------------------------------ GPUs
# tp_gpu_rows: one line per card as "index|name|memory_mib|sm". sm is compute_cap folded into an int (12.0 -> 120).
# Empty output (or rc 1) means "no nvidia-smi, or no card behind it" - the callers decide what that costs them.
tp_gpu_rows() {
    tp_have nvidia-smi || return 1
    nvidia-smi --query-gpu=index,name,memory.total,compute_cap --format=csv,noheader,nounits 2>/dev/null |
        awk -F',' 'NF >= 4 {
            gsub(/^ +| +$/, "", $1); gsub(/^ +| +$/, "", $2); gsub(/^ +| +$/, "", $3); gsub(/^ +| +$/, "", $4)
            if ($1 == "" || $3 + 0 <= 0) next
            cc = $4; gsub(/[^0-9]/, "", cc)
            if (cc == "") next
            if (cc < 10) cc = cc "0"
            printf "%s|%s|%s|%s\n", $1, $2, $3, cc + 0
        }'
}

# tp_norm_name: fold a marketing name into a family key. "NVIDIA GeForce RTX 2080 Ti" and "GeForce RTX 2080 Ti"
# are the same card; "RTX 5070" is not. Only vendor and interface noise is dropped, so a model suffix (Ti, Super)
# still counts as a different card, which is what the resident plan cares about.
tp_norm_name() {
    printf '%s\n' "$1" | tr 'A-Z' 'a-z' |
        sed -e 's/nvidia//g' -e 's/geforce//g' -e 's/graphics//g' -e 's/oc//g' -e 's/  */ /g' -e 's/^ //' -e 's/ $//'
}

# tp_p2p_pairs: the NVLink pairs among the cards, read from "nvidia-smi topo -m". Empty when there is none
# (a PCIe-only box still works: the engine falls back to its CPU hybrid TP path, so this is advice, not a gate).
tp_p2p_pairs() {
    tp_have nvidia-smi || return 1
    nvidia-smi topo -m 2>/dev/null | awk -v esc="$(printf '\033')" '
        { s = $0; if (esc != "") gsub(esc "\\[[0-9;]*m", "", s); $0 = s }
        !hdr && NF > 2 {
            for (i = 1; i <= NF; i++) if ($i ~ /^GPU[0-9]+$/) { c = substr($i, 4); sub(/\.0$/, "", c)
                ncol++; col[ncol] = c + 0 }
            hdr = 1; next
        }
        $1 ~ /^GPU[0-9]+$/ {
            me = substr($1, 4); sub(/\.0$/, "", me); me = me + 0
            for (j = 1; j <= ncol; j++) { v = $(j + 1)
                if (col[j] > me && v ~ /^NV/) printf "%d-%d:%s\n", me, col[j], v }
        }' | sort -t- -k1,1n
}

# tp_recommend: read the cards and set TP_REC_* (GPUS / L2_GPU / CARDS / SM / FAT_SM / WHY).
#
# Two shapes, both from the sizes nvidia-smi reports:
#   * two or three equivalent cards  -> symmetric tensor parallel, no L2 tier
#   * two large identical cards plus a different one -> the pair carries TP, the odd card becomes the L2 expert tier
# The split engine refuses an arch older than it was compiled for, so SM is the oldest card the run will touch
# and every other arch of that run goes into the fatbin list.
tp_recommend() {
    local rows n names distinct best_name best_count best_mem g i nm mem sm
    TP_REC_GPUS=""; TP_REC_L2="none"; TP_REC_CARDS=""; TP_REC_SM=""; TP_REC_FAT=""; TP_REC_WHY=""
    rows="$(tp_gpu_rows)" || return 1
    [ -n "$rows" ] || return 1
    n="$(printf '%s\n' "$rows" | grep -c .)"
    if [ "$n" -lt 2 ]; then
        TP_REC_WHY="only $n CUDA card is visible; the split engine needs at least 2 for tensor parallel"
        return 1
    fi

    names="$(printf '%s\n' "$rows" | while IFS='|' read -r g nm mem sm; do tp_norm_name "$nm"; done | sort -u)"
    distinct="$(printf '%s\n' "$names" | grep -c .)"

    local all=() big=()
    while IFS='|' read -r g nm mem sm; do all+=("$g"); done <<< "$rows"

    if [ "$distinct" -eq 1 ]; then
        TP_REC_CARDS="$(tp_largest_valid "$n")"
        TP_REC_GPUS="$(printf '%s\n' "${all[@]}" | sort -n | head -n "$TP_REC_CARDS" | paste -sd, -)"
        TP_REC_WHY="$n equivalent cards: symmetric tensor parallel over $TP_REC_CARDS of them"
        if [ "$TP_REC_CARDS" != "$n" ]; then
            TP_REC_WHY="$TP_REC_WHY (a card count of $n is not one the engine builds for, so $TP_REC_CARDS are used)"
        fi
    else
        best_name="$(printf '%s\n' "$rows" |
            while IFS='|' read -r g nm mem sm; do printf '%s|%s\n' "$(tp_norm_name "$nm")" "$mem"; done |
            awk -F'|' '{ c[$1]++; m[$1] += $2 }
                 END { for (k in c) printf "%s|%s|%s\n", (c[k] >= 2 ? 1 : 0), m[k], k }' |
            sort -t'|' -k1,1nr -k2,2nr | head -n1 | cut -d'|' -f3)"
        best_count="$(printf '%s\n' "$rows" | while IFS='|' read -r g nm mem sm; do tp_norm_name "$nm"; done |
            grep -cFx "$best_name" 2>/dev/null || echo 0)"
        if [ "${best_count:-0}" -ge 2 ]; then
            # the two roomiest cards of the identical family carry TP; the roomiest of the rest is the L2 tier
            while IFS='|' read -r g nm mem sm; do
                [ "$(tp_norm_name "$nm")" = "$best_name" ] && big+=("$g")
            done <<< "$(printf '%s\n' "$rows" | sort -t'|' -k3,3nr)"
            TP_REC_GPUS="$(printf '%s\n' "${big[@]}" | head -n 2 | paste -sd, -)"
            TP_REC_L2="$(printf '%s\n' "$rows" | sort -t'|' -k3,3nr |
                while IFS='|' read -r g nm mem sm; do
                    case ",$TP_REC_GPUS," in *",$g,"*) continue ;; esac
                    printf '%s\n' "$g"
                done | head -n1)"
            [ -n "$TP_REC_L2" ] || TP_REC_L2="none"
            TP_REC_WHY="identical cards x${best_count} carry tensor parallel, the other card becomes the L2 expert tier"
        else
            TP_REC_GPUS="$(printf '%s\n' "$rows" | sort -t'|' -k3,3nr | head -n 2 | cut -d'|' -f1 | paste -sd, -)"
            TP_REC_L2="$(printf '%s\n' "$rows" | sort -t'|' -k3,3nr | cut -d'|' -f1 | sed -n '3p')"
            [ -n "$TP_REC_L2" ] || TP_REC_L2="none"
            TP_REC_WHY="no two cards of the same family; the two largest carry tensor parallel"
        fi
        [ "$TP_REC_L2" = "none" ] || TP_REC_CARDS="$(printf '%s' "$TP_REC_GPUS" | awk -F',' '{print NF}')"
        [ -n "$TP_REC_CARDS" ] || TP_REC_CARDS=2
    fi

    tp_rec_arch
    return 0
}

# tp_largest_valid N: the biggest card count the split engine has a target for (2 / 3 / 4 / 6 / 8) that is <= N.
tp_largest_valid() {
    local n="$1" c
    for c in 8 6 4 3 2; do
        [ "$n" -ge "$c" ] && { echo "$c"; return 0; }
    done
    echo 2
}

# tp_rec_arch: SM = the oldest arch among the cards this run will touch, FAT = the other archs of that run.
tp_rec_arch() {
    local rows g nm mem sm chosen archs
    rows="$(tp_gpu_rows)" || return 1
    chosen="$TP_REC_GPUS"
    [ "$TP_REC_L2" = "none" ] || chosen="$chosen,$TP_REC_L2"
    archs="$(printf '%s\n' "$rows" | while IFS='|' read -r g nm mem sm; do
        case ",$chosen," in *",$g,"*) printf '%s\n' "$sm" ;; esac
    done | sort -n -u)"
    TP_REC_SM="$(printf '%s\n' "$archs" | head -n1)"
    TP_REC_FAT="$(printf '%s\n' "$archs" | tail -n +2 | paste -sd';' - | sed 's/^$//')"
}

# ------------------------------------------------------------------ host limits
tp_mem_total_gib() {
    awk '/^MemTotal:/{ printf "%d", $2 / 1048576 }' /proc/meminfo 2>/dev/null || echo 0
}

tp_mem_avail_gib() {
    awk '/^MemAvailable:/{ printf "%d", $2 / 1048576 }' /proc/meminfo 2>/dev/null || echo 0
}

# tp_ulimit_l_gib: RLIMIT_MEMLOCK in GiB. "unlimited" prints -1, which callers read as "leave it alone".
tp_ulimit_l_gib() {
    local v
    v="$(ulimit -l 2>/dev/null || echo unknown)"
    case "$v" in
        unlimited) echo -1 ;;
        ''|*[!0-9]*) echo 0 ;;
        *) awk -v k="$v" 'BEGIN { printf "%d", k / 1048576 }' ;;
    esac
}

# tp_cgroup_state: "ok" when a systemd-run --user scope can be made, else "no <reason>". Two probes, because a
# property this systemd does not know is not the same as no cgroup v2 at all.
tp_cgroup_state() {
    local out
    tp_have systemd-run || { echo "no systemd-run (soft caps only)"; return 0; }
    systemd-run --user --version >/dev/null 2>&1 || { echo "no user systemd instance (soft caps only)"; return 0; }
    if out="$(systemd-run --user --scope --property=MemoryMax=999G --property=CPUQuota=99% /bin/true 2>&1)"; then
        echo ok
    else
        printf 'no %s\n' "$(printf '%s' "$out" | tr '\n\r' '  ' | cut -c1-160)"
    fi
}

# tp_suggest_caps CARDS: safe numbers for this box, printed as KEY=value lines.
#   MEM_CAP_GIB    - 85 % of RAM with 8 GiB kept for the OS, floored at 16
#   MLOCK_MAX_GIB  - 8 GiB of table locking, shrunk when the box is small or RLIMIT_MEMLOCK is below it
#   VRAM_RESERVE   - 15.2 GiB of per-card headroom in total, split over the cards (the engine's own budget rule)
#   CPU_PCT        - half the box, so the running desktop and a second server keep their share
tp_suggest_caps() {
    local cards="${1:-2}" total mlock avail
    total="$(tp_mem_total_gib)"; avail="$(tp_mem_avail_gib)"; mlock="$(tp_ulimit_l_gib)"
    awk -v t="$total" -v a="$avail" -v c="$cards" -v m="$mlock" 'BEGIN {
        cap = t * 0.85; if (t - cap < 8) cap = t - 8; if (cap < 16) cap = 16; if (cap < 1) cap = 1
        ml = 8; if (t < 32) ml = 4
        if (m >= 0 && m < ml) ml = (m < 1 ? 0 : m)
        printf "MEM_CAP_GIB=%d\n", cap
        printf "MLOCK_MAX_GIB=%d\n", ml
        printf "VRAM_RESERVE=%.2f\n", 15.2 / c
        printf "CPU_PCT=50\n"
        printf "MEM_AVAILABLE_GIB=%d\n", a
    }'
}

# ------------------------------------------------------------------ toolchain
# tp_find_nccl: the first libnccl that exists, or rc 1. Checked in order: an explicit override, the conda env,
# a pip nvidia-nccl-cu* wheel, ldconfig, then the usual system directories. The engine dlopens libnccl.so.2 by
# itself when nothing is exported, so "not found" here is a hint to install one, not a reason to stop.
# NCCL_LIB=none (or STRATA_TP_NCCL_LIB=none) means "do not look at all": it forces the not-found path, which is
# how a box with an odd install, or a test, checks that the launcher still runs without a located library.
tp_find_nccl() {
    local cand pydir
    if [ "${NCCL_LIB:-}" = none ] || [ "${STRATA_TP_NCCL_LIB:-}" = none ]; then return 1; fi
    for cand in "${NCCL_LIB:-}" "${STRATA_TP_NCCL_LIB:-}"; do
        [ -n "$cand" ] && [ -e "$cand" ] && { printf '%s\n' "$cand"; return 0; }
    done
    if [ -n "${CONDA_PREFIX:-}" ]; then
        for cand in "$CONDA_PREFIX/lib/libnccl.so" "$CONDA_PREFIX/lib/libnccl.so.2"; do
            [ -e "$cand" ] && { printf '%s\n' "$cand"; return 0; }
        done
    fi
    if tp_have python3; then
        pydir="$(python3 - <<'PYNCCL' 2>/dev/null
import os, sys
try:
    import nvidia.nccl as m
    print(os.path.join(os.path.dirname(m.__file__), "lib"))
except Exception:
    pass
PYNCCL
)"
        for cand in "$pydir/libnccl.so.2" "$pydir/libnccl.so"; do
            [ -n "$pydir" ] && [ -e "$cand" ] && { printf '%s\n' "$cand"; return 0; }
        done
    fi
    if tp_have ldconfig; then
        cand="$(ldconfig -p 2>/dev/null | awk '/libnccl\.so/{ sub(/^[^>]*=> */, ""); print; exit }')"
        [ -n "$cand" ] && [ -e "$cand" ] && { printf '%s\n' "$cand"; return 0; }
    fi
    for cand in /usr/local/cuda/lib64/libnccl.so.2 /usr/lib/x86_64-linux-gnu/libnccl.so.2 \
                /usr/lib64/libnccl.so.2 /opt/cuda/lib64/libnccl.so.2; do
        [ -e "$cand" ] && { printf '%s\n' "$cand"; return 0; }
    done
    return 1
}

# tp_cuda_version: "12.6" style from nvcc, empty when nvcc is not there.
tp_cuda_version() {
    tp_have nvcc || return 1
    nvcc --version 2>/dev/null | awk '/release/ {
        for (i = 1; i < NF; i++) if ($i == "release") { v = $(i + 1); sub(/[^0-9.].*$/, "", v); print v; exit }
    }'
}

# tp_py_version / tp_cmake_version / tp_gxx_version: short version strings, empty when missing.
tp_py_version() {
    tp_have python3 || return 0
    python3 -c 'import sys; print(".".join(map(str, sys.version_info[:3])))' 2>/dev/null
}
tp_cmake_version() { tp_have cmake && cmake --version 2>/dev/null | head -n1 | awk '{print $3}'; }
tp_gxx_version() { tp_have g++ && g++ -dumpversion 2>/dev/null; }
