# shellcheck shell=bash
# scripts/tp/tp_common.sh - the probes install.sh and run.sh share.
#
# Everything here reads the box through a command on PATH, so a mock nvidia-smi in front of PATH is enough to
# exercise every branch on a machine with no GPU at all. Nothing in this file names a product: the cards are
# read from nvidia-smi, the sizes come from that same output, and a missing tool is a line of advice rather
# than a hard stop. Sourced by scripts/tp/install.sh and scripts/tp/run.sh; it defines functions only.

TP_COMMON_LOADED=1
# Where this file lives. tp_plan_for needs tp_solver.py, which sits right beside it, and a caller that sourced
# this from another directory should not have to know the install path.
TP_COMMON_DIR="${TP_COMMON_DIR:-${BASH_SOURCE[0]%/*}}"

tp_have() { command -v "$1" >/dev/null 2>&1; }

# tp_warn / tp_note: diagnostics go to stderr, so stdout stays machine-readable (--dry-run, --write-config).
tp_warn() { printf '[warn] %s\n' "$*" >&2; }
tp_note() { printf '%s\n' "$*" >&2; }

# ------------------------------------------------------------------ GPUs
# tp_gpu_rows: one line per card as "index|name|memory_mib|sm". sm is compute_cap folded into an int (12.0 -> 120).
# Empty output (or rc 1) means "no nvidia-smi, or no card behind it" - the callers decide what that costs them.
#
# Two things a card that owns no VRAM does to this reader, both seen on a real GB10 box:
#   * memory.total answers "[N/A]" (or nothing at all), because the memory it holds is the system's. Dropping the
#     row there is what made a 128 GB box with the widest memory on it fail to place at all, so the shared pool
#     from /proc/meminfo is used for that card instead - the same bytes, seen from the other side.
#   * compute_cap is withheld as well, so an integrated design falls back to the architecture its name names
#     (GB10 and DGX Spark are sm_121, Jetson AGX Thor sm_110, Orin sm_87, Xavier sm_72). A card that answers
#     neither is dropped, exactly as before: guessing an architecture is how a binary gets built that no card loads.
# The pattern below is tp_uma_name's list in awk form; add a design to both, or to neither.
tp_gpu_rows() {
    tp_have nvidia-smi || return 1
    nvidia-smi --query-gpu=index,name,memory.total,compute_cap --format=csv,noheader,nounits 2>/dev/null |
        awk -F',' -v totm="$(tp_sys_mem_mib total)" 'NF >= 3 {
            gsub(/^ +| +$/, "", $1); gsub(/^ +| +$/, "", $2); gsub(/^ +| +$/, "", $3); gsub(/^ +| +$/, "", $4)
            if ($1 == "") next
            low = tolower($2)
            uma = (low ~ /gb10|dgx spark|grace|tegra|integrated|igraph|jetson|thor|orin|xavier/)
            if ($3 + 0 <= 0) {
                if (!uma || totm + 0 <= 0) next
                $3 = totm
                if (!told) {
                    print "[note]   a card reported no memory of its own: it shares system RAM, so its size came " \
                        "from /proc/meminfo (" totm " MiB)" > "/dev/stderr"
                    told = 1
                }
            }
            cc = $4; gsub(/[^0-9]/, "", cc)
            if (cc == "" && uma) {
                if (low ~ /gb10|dgx spark/) cc = "121"
                else if (low ~ /thor/) cc = "110"
                else if (low ~ /orin/) cc = "87"
                else if (low ~ /xavier/) cc = "72"
            }
            if (cc == "") next
            if (cc < 10) cc = cc "0"
            printf "%s|%s|%s|%s\n", $1, $2, $3, cc + 0
        }'
}

# tp_sys_mem_mib WHICH: MemTotal (WHICH=total) or MemAvailable (WHICH=avail) in whole MiB, rc 1 when nothing
# answered. tp_mem_total_gib / tp_mem_avail_gib round the same numbers down to whole GiB, which is right for a
# ceiling and wrong for a card size; this one keeps the MiB. TP_MEMINFO points at another meminfo-shaped file and
# TP_MEM_TOTAL_MIB / TP_MEM_AVAIL_MIB state a number outright, which is how the mock suite describes a machine
# whose shared pool it does not have to be.
tp_sys_mem_mib() {
    local want="${1:-total}" over digits
    case "$want" in
        avail) over="${TP_MEM_AVAIL_MIB:-}" ;;
        *) want=total; over="${TP_MEM_TOTAL_MIB:-}" ;;
    esac
    digits="$(printf '%s' "$over" | tr -dc '0-9')"
    if [ -n "$digits" ] && awk -v v="$digits" 'BEGIN { exit !(v + 0 > 0) }'; then
        printf '%s\n' "$digits"
        return 0
    fi
    digits="$(awk -v w="$want" '
        w == "avail" && $1 == "MemAvailable:" { gsub(/[^0-9]/, "", $2); if ($2 + 0 > 0) { print $2 + 0; exit } }
        w == "total" && $1 == "MemTotal:" { gsub(/[^0-9]/, "", $2); if ($2 + 0 > 0) { print $2 + 0; exit } }
    ' "${TP_MEMINFO:-/proc/meminfo}" 2>/dev/null)"
    [ -n "$digits" ] || return 1
    printf '%s\n' "$digits"
}

# tp_gpu_free_rows: one line per card as "index|free_mib" - the VRAM nobody is holding right now. The catalogue
# size is not enough to place a model on: a card driving a monitor, or one already carrying the server that is
# running, has real GiB less to give than "memory.total" claims. STRATA_TP_FREE="0:11000,1:21000" injects known
# numbers, so a box with no GPU at all can still exercise the same arithmetic in a test.
#
# A card that shares system RAM answers memory.free the same way it answers memory.total - with nothing - so the
# pool's MemAvailable is its share: what the rest of the box is not holding at this moment. That is lower than the
# total, which is exactly the trap an integrated design sets for a placement that reads sizes and never reads frees.
tp_gpu_free_rows() {
    local out
    if [ -n "${STRATA_TP_FREE:-}" ]; then
        printf '%s\n' "$STRATA_TP_FREE" | tr ',' '\n' |
            awk -F: 'NF == 2 && $2 + 0 > 0 { printf "%s|%d\n", $1, $2 }'
        return 0
    fi
    tp_have nvidia-smi || return 1
    out="$(nvidia-smi --query-gpu=index,name,memory.free --format=csv,noheader,nounits 2>/dev/null |
        awk -F',' -v avm="$(tp_sys_mem_mib avail)" 'NF >= 2 {
            gsub(/^ +| +$/, "", $1); gsub(/^ +| +$/, "", $2); gsub(/^ +| +$/, "", $3)
            if ($1 == "") next
            if ($3 ~ /^[0-9]+$/ && $3 + 0 > 0) { printf "%s|%d\n", $1, $3; next }
            if (avm + 0 > 0 &&
                tolower($2) ~ /gb10|dgx spark|grace|tegra|integrated|igraph|jetson|thor|orin|xavier/)
                printf "%s|%d\n", $1, avm
        }')"
    [ -n "$out" ] || return 1
    printf '%s\n' "$out"
}

# tp_display_rows: one line per card as "index|0|1" - 1 when a screen hangs off that card. A display takes about
# a GiB of VRAM and a share of the memory bandwidth, and neither of those facts shows up in memory.total, so it
# gets its own column and its own margin in the placement. A driver that does not know the field answers 0.
tp_display_rows() {
    local out
    if [ -n "${STRATA_TP_DISPLAY:-}" ]; then
        printf '%s\n' "$STRATA_TP_DISPLAY" | tr ',' '\n' |
            awk -F: '$1 != "" { printf "%s|%s\n", $1,
                (tolower($2) ~ /^(enabled|active|1)$/ ? 1 : 0) }'
        return 0
    fi
    tp_have nvidia-smi || return 1
    out="$(nvidia-smi --query-gpu=index,display_active --format=csv,noheader,nounits 2>/dev/null |
        awk -F',' 'NF >= 2 { gsub(/^ +| +$/, "", $1); gsub(/^ +| +$/, "", $2)
            if ($1 != "") printf "%s|%s\n", $1, (tolower($2) ~ /^(enabled|active|1)$/ ? 1 : 0) }')"
    [ -n "$out" ] || return 1
    printf '%s\n' "$out"
}

# tp_norm_name: fold a marketing name into a family key. "NVIDIA GeForce RTX 2080 Ti" and "GeForce RTX 2080 Ti"
# are the same card; "RTX 5070" is not. Only vendor and interface noise is dropped, so a model suffix (Ti, Super)
# still counts as a different card, which is what the resident plan cares about.
tp_norm_name() {
    printf '%s\n' "$1" | tr 'A-Z' 'a-z' |
        sed -e 's/nvidia//g' -e 's/geforce//g' -e 's/graphics//g' -e 's/oc//g' -e 's/  */ /g' -e 's/^ //' -e 's/ $//'
}

# tp_topo_table: the whole "nvidia-smi topo -m" matrix, one line per pair as "a-b:KIND" with a < b. KIND is
# whatever the driver reported - NV4, PIX, PXB, PHB, SYS - and "X" (a card with itself), "NA" and blank are
# dropped. Placement needs every link type, not just NVLink: two cards under the same PCIe switch (PIX) reach
# each other P2P without crossing the chipset, which is exactly the difference between a tensor-parallel pool
# that pays for a round and one that pays for three.
tp_topo_table() {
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
            for (j = 1; j <= ncol; j++) { v = toupper($(j + 1))
                if (col[j] > me && v != "" && v != "X" && v != "NA" && v != "N/A")
                    printf "%d-%d:%s\n", me, col[j], v }
        }' | sort -t- -k1,1n
}

# tp_p2p_pairs: just the NVLink pairs, still in the "1-2:NV2" shape the older callers read. Empty when there is
# none (a PCIe-only box works: the engine falls back to its CPU hybrid TP path, so this is advice, not a gate).
tp_p2p_pairs() {
    tp_have nvidia-smi || return 1
    tp_topo_table | awk -F: '$2 ~ /^NV/'
}

# tp_uma_name NAME: rc 0 when the marketing name says this is an integrated memory design - DGX Spark's GB10,
# Grace, a Tegra part (Jetson AGX Thor, Orin, Xavier), an iGPU. Such a card owns no VRAM at all: every GiB it
# holds comes out of the same system RAM the host-resident experts live in, so the placement has to add a
# shared-memory ceiling for it instead of treating it as a free-standing card. The Jetson families are listed by
# name because that is all nvidia-smi gives: a Thor answers "NVIDIA Jetson AGX Thor" and nothing about its memory.
# tp_gpu_rows carries the same list in awk form; add a design to both, or to neither.
tp_uma_name() {
    local n
    n="$(printf '%s' "${1:-}" | tr 'A-Z' 'a-z')"
    case "$n" in
        *gb10*|*"dgx spark"*|*grace*|*tegra*|*integrated*|*igraph*) return 0 ;;
        *jetson*|*thor*|*orin*|*xavier*) return 0 ;;
    esac
    return 1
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

# tp_largest_valid N: the biggest card count the split engine has a target for (1 / 2 / 3 / 4 / 6 / 8) that is <= N.
tp_largest_valid() {
    local n="$1" c
    for c in 8 6 4 3 2 1; do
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
# TP_MEMINFO points the two readers at another meminfo-shaped file. It exists for the mock test suite, which has
# to ask about a box with 7 GiB free without finding one; nothing sets it in a normal run.
tp_mem_total_gib() {
    awk '/^MemTotal:/{ printf "%d", $2 / 1048576 }' "${TP_MEMINFO:-/proc/meminfo}" 2>/dev/null || echo 0
}

tp_mem_avail_gib() {
    awk '/^MemAvailable:/{ printf "%d", $2 / 1048576 }' "${TP_MEMINFO:-/proc/meminfo}" 2>/dev/null || echo 0
}

# tp_ram_allowance_gib CAP: how much RAM is still free for the engine under a ceiling of CAP GiB, in whole GiB
# (-1 = this box cannot be asked). It is the launcher's copy of ram_allowance_gib() in the engine
# (engine/src/tpopt/tp_opt.hpp:102-107) and has to stay identical to it, because a launcher that judges the same
# number a different way stops runs the engine would have loaded, or the other way round. Two bounds, same reason:
# the ceiling covers the whole process group, so what the rest of the box is holding (MemTotal - MemAvailable,
# clean page cache excluded by the kernel) is already spent out of it; and MemAvailable itself is the second bound,
# so a ceiling above what the machine has cannot hand out RAM that is not there. A ceiling between what is
# available and what is installed is therefore normal, not a reason to stop.
tp_ram_allowance_gib() {
    local cap="${1:-0}" total avail
    total="$(tp_mem_total_gib)"; avail="$(tp_mem_avail_gib)"
    awk -v cap="$cap" -v t="$total" -v a="$avail" 'BEGIN {
        if (t + 0 <= 0) { print -1; exit }
        room = (cap + 0) - (t - a)
        printf "%d\n", int(a < room ? a : room)
    }'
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

# tp_vram_reserve_gib CARDS [MIN_VRAM_MIB] [MIN_FREE_MIB]: the headroom to promise each card, in GiB.
#
# The engine keeps this much VRAM free on every card before it budgets anything else (model.cpp:1886 reads it as
# FNX_VRAM_RESERVE_GIB, and what is left over is the expert budget). What "free headroom" has to cover is not the
# same thing for every shape of run:
#
#   CARDS >= 2 - a tensor-parallel pool carrying a long context wants 15.2 GiB of KV cache and workspace, and
#     every card holds its slice of it: 15.2 / cards. Splitting is the symmetric answer, and it is capped at 40 %
#     of the smallest card in view (floor 2 GiB), because a promise a card cannot keep stops the pre-flight at rc 61
#     and empties that card's expert budget.
#   CARDS == 1 - one card is not a slice, it is the whole machine: every resident dense tensor of all 48 layers,
#     the MTP head, the KV cache and the workspace all live on it alone. 15.2 / 1 was therefore too small, not too
#     big - on a 12 GB card it promised 4.78 GiB, the dense set overflowed it during the load and the run died part
#     way through the layers. 6.8 GiB, the engine's own default, was measured to be short of that too once an MTP
#     head is required: what a 12 GB card needs through all 48 layers is 8.5 GiB - but that prices the wrong card.
#     On a 22 GB card at 64K with an MTP head, an 8.50 reserve bought 12.82 GiB of experts and left 2,071 MiB
#     standing after the dense set; 940 MiB then went to the KV cache and the first prefill buffer died 3 MiB wide.
#     That fixed cost is 9.3 to 9.5 GiB, so 9.5 is the single-card envelope now. Even that is too much for a
#     smaller card, so the same 60 %
#     of the card clamp applies with a floor of 2 GiB - below 60 % there is still a place for the expert arena, and
#     under 2 GiB a reserve stops meaning anything.
#
# MIN_FREE_MIB is what the pool's tightest card really has free right now. Neither number spends the last of a
# card: of whatever the fixed cost above leaves over, only nine tenths is promised to experts and the tenth -
# never under half a GiB - is added back to the reserve, because prefill buffers and CUDA graphs live in that
# room. With no free figure in view the room is taken against the card itself less 1 GiB, so a box that cannot
# answer its own usage still gets the margin rather than the bare worst case.
#
# MIN_VRAM_MIB is the smallest card that CARRIES the run - the pool's own smallest, never the booster beside it.
# The tier card does not pay this promise at all, and letting a 12 GB booster pull a 2080 Ti pair's 7.60 down to
# 4.78 is how a 128K context with MTP OOMed on cards that had the room.
#
# Unknown card size keeps the shape's own unclamped number (15.2 / cards, or 9.5 for one card), so a box that
# cannot answer still gets a working default rather than a guess.
#
# This is the floor, not the answer: when the placement solver ran it already worked the same job out from the
# model it is about to serve (dense weights, required MTP head, KV for the context asked for, per card) and
# install.sh / run.sh take that number. What is kept here is what a box with no python3, or no solver, falls back
# on - the same shape and the same two clamps, so the two can never disagree about what a run means.
tp_vram_reserve_gib() {
    awk -v c="${1:-2}" -v v="${2:-0}" -v f="${3:-0}" 'BEGIN {
        if (c + 0 < 1) c = 1
        if (c + 0 == 1) {
            r = 9.5
            if (v + 0 > 0) {
                card = v / 1024
                cap = card * 0.60
                if (cap > r) cap = r
                r = cap
                if (r < 2 && card >= 4) r = 2
            }
        } else {
            r = 15.2 / c
            if (v + 0 > 0) {
                cap = (v / 1024) * 0.40
                if (cap < 2) cap = 2
                if (r > cap) r = cap
            }
        }
        # Nine tenths of the room, never the last of it: whatever the fixed cost above leaves over is what the
        # experts may be promised, and a tenth of it - never under half a GiB - stays with the card. Prefill
        # buffers and CUDA graphs are the ones that die in that room.
        usable = 0
        if (f + 0 > 0) usable = f / 1024
        else if (v + 0 > 0) usable = v / 1024 - 1
        if (usable > 0) {
            room = usable - r; if (room < 0) room = 0
            add = room * 0.10; if (add < 0.5) add = 0.5
            r = r + add
        }
        printf "%.2f\n", r
    }'
}

# tp_suggest_caps CARDS [MIN_VRAM_MIB] [RESERVE_OVERRIDE] [MIN_FREE_MIB]: numbers for this box, KEY=value lines.
#   MEM_CAP_GIB    - 85 % of RAM with 8 GiB kept for the OS, floored at 16
#   MLOCK_MAX_GIB  - 8 GiB of table locking, shrunk when the box is small or RLIMIT_MEMLOCK is below it
#   VRAM_RESERVE   - the per-card headroom: RESERVE_OVERRIDE when the caller already has one (the placement
#                    solver's reserve_per_card, which is measured against the model being served), otherwise
#                    tp_vram_reserve_gib's shape number for the same card count, priced against the pool's own
#                    smallest card and that card's own free VRAM
#   CPU_PCT        - half the box, so the running desktop and a second server keep their share
tp_suggest_caps() {
    local cards="${1:-2}" minvram="${2:-0}" override="${3:-}" minfree="${4:-0}"
    local total mlock avail reserve
    total="$(tp_mem_total_gib)"; avail="$(tp_mem_avail_gib)"; mlock="$(tp_ulimit_l_gib)"
    override="$(printf '%s' "$override" | tr -dc '0-9.')"
    if [ -n "$override" ] && awk -v v="$override" 'BEGIN { exit !(v + 0 > 0) }'; then
        reserve="$(awk -v v="$override" 'BEGIN { printf "%.2f", v + 0 }')"
    else
        reserve="$(tp_vram_reserve_gib "$cards" "$minvram" "$minfree")"
    fi
    awk -v t="$total" -v a="$avail" -v c="$cards" -v m="$mlock" -v r="$reserve" 'BEGIN {
        cap = t * 0.85; if (t - cap < 8) cap = t - 8; if (cap < 16) cap = 16; if (cap < 1) cap = 1
        ml = 8; if (t < 32) ml = 4
        if (m >= 0 && m < ml) ml = (m < 1 ? 0 : m)
        printf "MEM_CAP_GIB=%d\n", cap
        printf "MLOCK_MAX_GIB=%d\n", ml
        printf "VRAM_RESERVE=%s\n", r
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

# ------------------------------------------------------------------ link and memory bandwidth
# The role planner wants two numbers per card: how wide its PCIe path is, and how fast its own VRAM is. Both
# are read without ever allocating device memory, so running them next to a live server costs nothing.

# tp_gt2gen SPEED: a PCIe link speed string ("8.0 GT/s PCIe", from nvidia-smi or sysfs) folded into a generation
# number. The rate doubles every generation, so the midpoint between two rates is the natural cut. Anything
# unreadable is 0, which callers read as "unknown" rather than as Gen 0.
tp_gt2gen() {
    awk -v s="${1:-}" 'BEGIN {
        if (match(s, /[0-9]+(\.[0-9]+)?/) == 0) { print 0; exit }
        v = substr(s, RSTART, RLENGTH) + 0
        if (v < 3.5) print 1
        else if (v < 6.5) print 2
        else if (v < 12) print 3
        else if (v < 24) print 4
        else if (v < 48) print 5
        else print 6
    }'
}

# tp_pcie_gbps GEN WIDTH: the usable one-way bandwidth of a link, in GB/s. The per-lane coefficients are the
# raw rate minus the encoding overhead (128b/130b from Gen3 on), which is the number a bulk copy actually
# reaches. rc 1 when either input is not a real gen/width, so the caller prints "unknown" instead of a lie.
tp_pcie_gbps() {
    awk -v g="${1:-0}" -v w="${2:-0}" 'BEGIN {
        split(".25 .5 .985 1.97 3.94 7.56", co, " ")
        g = g + 0; w = w + 0
        if (g < 1 || g > 6 || w <= 0) exit 1
        printf "%.2f\n", w * co[g]
    }'
}

# tp_pci_root: where the PCI sysfs tree lives. STRATA_TP_PCI_SYSFS points it somewhere else - a test with a
# synthetic tree, or a box that mounts sysfs oddly - and the default is the usual place. Listing it is not a GPU
# access, so it stays safe beside a running server.
tp_pci_root() { printf '%s\n' "${STRATA_TP_PCI_SYSFS:-/sys/bus/pci/devices}"; }

# tp_pci_dir BDF: the device directory behind a bus id, whichever way the driver spelled the id. Some stacks
# answer "00000000:01:00.0", others "0000:03:00.0", and sysfs keys every device on a four digit domain, so the
# plain id, both domain forms and the id with the domain stripped are all tried. rc 1 when none exists.
tp_pci_dir() {
    local bdf root cand
    bdf="$(printf '%s' "${1:-}" | tr 'A-F' 'a-f')"
    [ -n "$bdf" ] || return 1
    root="$(tp_pci_root)"
    for cand in "$bdf" "0000:$bdf" "00000000:$bdf" "${bdf#0000:}" "${bdf#00000000:}" \
                "0000:${bdf#00000000:}"; do
        [ -n "$cand" ] || continue
        if [ -d "$root/$cand" ]; then printf '%s\n' "$root/$cand"; return 0; fi
    done
    return 1
}

# tp_pci_walk BDF: the card's own directory and every PCI device directory above it, one line per directory,
# innermost first. Both ways a parent gets spelled: a "parent" sidecar file when the tree carries one (a test
# tree, or any layout without symlinks), otherwise the sysfs symlink's own parent, which already points at the
# upstream bridge. The walk stops as soon as the parent is not another PCI device directory.
tp_pci_walk() {
    local root dir hop=0 sidecar up
    root="$(tp_pci_root)"
    dir="$(tp_pci_dir "${1:-}")" || return 1
    while [ -n "$dir" ] && [ "$hop" -le 10 ]; do
        printf '%s\n' "$dir"
        hop=$((hop + 1))
        sidecar=""
        if [ -r "$dir/parent" ]; then sidecar="$(cat "$dir/parent" 2>/dev/null | tr -d '\n\r')"; fi
        if [ -n "$sidecar" ]; then
            case "$sidecar" in
                /*) up="$sidecar" ;;
                *) up="$root/$sidecar" ;;
            esac
        else
            up="$(readlink -f "$dir" 2>/dev/null)" || up=""
            up="${up%/*}"
            if [ -n "$up" ] &&
               ! printf '%s' "$(basename "$up")" | grep -Eq '^[0-9a-f]{4,8}:[0-9a-f]{2}:[0-9a-f]{2}\.[0-7]$'; then
                up=""
            fi
        fi
        if [ -z "$up" ] || [ ! -d "$up" ]; then break; fi
        dir="$up"
    done
    return 0
}

# tp_pci_top BDF: the highest PCI device directory above a card - the root port, or the upstream switch port,
# that its link really terminates in. Two cards behind one PEX88048-style switch land on the same directory
# here, which is how a shared uplink gets recognised as one wire instead of two slots.
tp_pci_top() {
    local last="" dir
    while IFS= read -r dir; do
        if [ -n "$dir" ]; then last="$dir"; fi
    done <<<"$(tp_pci_walk "${1:-}" 2>/dev/null)"
    [ -n "$last" ] || return 1
    printf '%s\n' "$last"
}

# tp_pcie_chain BDF: what the slot allows, which is the weakest link on the whole path - the card plus every
# bridge above it. A x16 card wired into a x4 slot answers x4 here while its own max_link_width proudly keeps
# saying 16, and the x4 is the number a prefill decision has to respect. Prints "egen|ewid"; either half is
# empty when that half never answered. The walk itself is tp_pci_walk; this only folds the minima.
tp_pcie_chain() {
    local dir egen="" ewid="" sp wd gt n
    tp_pci_dir "${1:-}" >/dev/null || return 1
    while IFS= read -r dir; do
        if [ -n "$dir" ] && [ -r "$dir/max_link_speed" ]; then
            sp="$(cat "$dir/max_link_speed" 2>/dev/null)" || sp=""
            gt="$(tp_gt2gen "$sp")"
            if [ "${gt:-0}" -ge 1 ] && { [ -z "$egen" ] || [ "$gt" -lt "$egen" ]; }; then egen="$gt"; fi
        fi
        if [ -r "$dir/max_link_width" ]; then
            wd="$(cat "$dir/max_link_width" 2>/dev/null)" || wd=""
            n="$(printf '%s' "$wd" | tr -dc '0-9')"
            if [ "${n:-0}" -gt 0 ] && { [ -z "$ewid" ] || [ "$n" -lt "$ewid" ]; }; then ewid="$n"; fi
        fi
    done <<<"$(tp_pci_walk "${1:-}")"
    printf '%s|%s\n' "$egen" "$ewid"
}

# tp_upstream_rows: stdin is the eight column tp_pcie_rows output, stdout is "index|group|gbps" - the switch or
# root port each card's link ends in, and what that link can carry. Cards in the same group share the wire, so
# "three x16 cards on their own root complex" and "three x16 cards behind one x16 uplink" read differently here;
# only the second reading is honest, and the solver divides the number by the cards this plan actually drives.
# A blank group or bandwidth is simply "sysfs did not answer". STRATA_TP_UPSTREAM="0:0000:00:01.0:63.0" injects
# both halves, which is how a test box without a real sysfs tree still exercises the shared-uplink rule.
tp_upstream_rows() {
    local idx bdf gen wid cgen cwid gsl wsl top gbps sp wd gt nw
    if [ -n "${STRATA_TP_UPSTREAM:-}" ]; then
        printf '%s\n' "$STRATA_TP_UPSTREAM" | tr ',' '\n' |
            awk -F: '$1 != "" { printf "%s|%s|%s\n", $1, $2, ($3 ~ /^[0-9]+(\.[0-9]+)?$/ ? $3 : "") }'
        return 0
    fi
    while IFS='|' read -r idx bdf gen wid cgen cwid gsl wsl; do
        [ -n "$idx" ] || continue
        top="$(tp_pci_top "$bdf" 2>/dev/null)" || top=""
        gbps=""
        if [ -n "$top" ] && [ -r "$top/max_link_speed" ]; then
            sp="$(cat "$top/max_link_speed" 2>/dev/null)" || sp=""
            wd="$(cat "$top/max_link_width" 2>/dev/null)" || wd=""
            gt="$(tp_gt2gen "$sp")"
            nw="$(printf '%s' "$wd" | tr -dc '0-9')"
            if [ "${gt:-0}" -ge 1 ] && [ "${nw:-0}" -gt 0 ]; then
                gbps="$(tp_pcie_gbps "$gt" "$nw" 2>/dev/null)" || gbps=""
            fi
        fi
        printf '%s|%s|%s\n' "$idx" "${top:+$(basename "$top")}" "$gbps"
    done
}

# tp_pcie_eff GEN WIDTH CGEN CWID EGEN EWID: the number to plan around, printed as "gen|width|gbps". Two
# physical facts describe a path - what the card is capable of, and what the slot above it allows - and the
# bandwidth a transfer really gets is set by the narrower of them. gen and width are folded independently
# because they arrive as pairs and usually only one half of one pair is missing.
# What the card is running at this second (CGEN/CWID) is NOT part of that minimum. A driver parks an idle card
# in a low power state, so a real Gen5 x16 answers Gen2 and a real Gen3 x4 answers Gen1 until something puts
# traffic on it; folding that in made the plan read a 63 GB/s card as 8 GB/s depending on the minute the probe
# ran, which is the wrong basis for deciding where a prefill should live. The running pair is used only when
# neither physical answer arrived, plus one narrow exception: a slot width that never answered while the card
# itself is running narrower than it is capable of, where the running width is the only evidence of the wiring.
# rc 1 when nothing answered at all.
tp_pcie_eff() {
    local gen wid cgen cwid egen ewid g w b
    gen="$(printf '%s' "${1:-0}" | tr -dc '0-9')"; gen="${gen:-0}"
    wid="$(printf '%s' "${2:-0}" | tr -dc '0-9')"; wid="${wid:-0}"
    cgen="$(printf '%s' "${3:-0}" | tr -dc '0-9')"; cgen="${cgen:-0}"
    cwid="$(printf '%s' "${4:-0}" | tr -dc '0-9')"; cwid="${cwid:-0}"
    egen="$(printf '%s' "${5:-0}" | tr -dc '0-9')"; egen="${egen:-0}"
    ewid="$(printf '%s' "${6:-0}" | tr -dc '0-9')"; ewid="${ewid:-0}"
    g=0; w=0
    if [ "$gen" -ge 1 ]; then g="$gen"; fi
    if [ "$egen" -ge 1 ] && { [ "$g" = 0 ] || [ "$egen" -lt "$g" ]; }; then g="$egen"; fi
    if [ "$g" = 0 ] && [ "$cgen" -ge 1 ]; then g="$cgen"; fi
    if [ "$wid" -gt 0 ]; then w="$wid"; fi
    if [ "$ewid" -gt 0 ] && { [ "$w" = 0 ] || [ "$ewid" -lt "$w" ]; }; then w="$ewid"; fi
    if [ "$ewid" = 0 ] && [ "$cwid" -gt 0 ] && { [ "$w" = 0 ] || [ "$cwid" -lt "$w" ]; }; then w="$cwid"; fi
    if [ "$g" -lt 1 ] || [ "$w" -le 0 ]; then return 1; fi
    b="$(tp_pcie_gbps "$g" "$w")" || return 1
    printf '%s|%s|%s\n' "$g" "$w" "$b"
}

# tp_pcie_label GEN WIDTH [CGEN CWID [EGEN EWID]]: the human form, "PCIe Gen5x16 (~63.0 GB/s)". A card that is
# capable but currently running narrower says so, and a card the slot above caps says that too. Both gaps are
# worth seeing before blaming the engine for a slow prefill. The slot note appears whenever the number the plan
# actually uses (tp_pcie_eff) sits below the headline, whether or not a running line was printed: a driver parks
# an idle card far below its wiring, so the running line alone would leave a reader comparing 63.0 GB/s on
# screen against a plan built on 3.9 GB/s and blaming the plan.
tp_pcie_label() {
    local gen="${1:-0}" wid="${2:-0}" cgen="${3:-}" cwid="${4:-}" egen="${5:-}" ewid="${6:-}"
    local b cb eb egw eg ew rest
    b="$(tp_pcie_gbps "$gen" "$wid")" || { printf 'PCIe unknown\n'; return 0; }
    printf 'PCIe Gen%dx%d (~%s GB/s)' "$gen" "$wid" "$(awk -v b="$b" 'BEGIN { printf "%.1f", b }')"
    cb=""
    if [ -n "$cgen" ] && [ -n "$cwid" ]; then
        cb="$(tp_pcie_gbps "$cgen" "$cwid" 2>/dev/null)" || cb=""
        if [ -n "$cb" ] && { [ "$cgen" != "$gen" ] || [ "$cwid" != "$wid" ]; }; then
            printf ', running Gen%dx%d (%s GB/s)' "$cgen" "$cwid" "$(awk -v b="$cb" 'BEGIN { printf "%.1f", b }')"
        fi
    fi
    eb=""
    if egw="$(tp_pcie_eff "$gen" "$wid" "$cgen" "$cwid" "$egen" "$ewid")"; then
        eg="${egw%%|*}"; rest="${egw#*|}"; ew="${rest%%|*}"; eb="${rest#*|}"
    fi
    if [ -n "$eb" ] && awk -v a="$eb" -v c="$b" 'BEGIN { exit !(a + 0 < c + 0) }'; then
        printf ', slot-limited Gen%dx%d (~%s GB/s)' "$eg" "$ew" "$(awk -v b="$eb" 'BEGIN { printf "%.1f", b }')"
    fi
    printf '\n'
}

# tp_pcie_sysfix: fill the holes nvidia-smi left, and add what the slot itself allows. Input is the six column
# row "index|bus_id|gen|width|gen_cur|width_cur", output is eight: the capable pair, the running pair, and the
# narrowest point of the path above the card (tp_pcie_chain). Only a blank column is filled; a row that already
# has an answer keeps it. Reading /sys/bus/pci is not a GPU access.
tp_pcie_sysfix() {
    local idx bdf gen wid cgen cwid chain eg ew d sp wd
    while IFS='|' read -r idx bdf gen wid cgen cwid; do
        [ -n "$idx" ] || continue
        bdf="$(printf '%s' "$bdf" | tr 'A-F' 'a-f')"
        case "$gen$wid" in
            *[1-9]*) : ;;                                  # nvidia-smi already answered
            *)
                gen=""; wid=""
                if d="$(tp_pci_dir "$bdf")"; then
                    if [ -r "$d/max_link_speed" ]; then
                        sp="$(cat "$d/max_link_speed" 2>/dev/null)" || sp=""
                        wd="$(cat "$d/max_link_width" 2>/dev/null)" || wd=""
                        gen="$(tp_gt2gen "$sp")"
                        wid="$(printf '%s' "$wd" | tr -dc '0-9')"
                        if [ "${gen:-0}" -lt 1 ] || [ -z "$wid" ]; then gen=""; wid=""; fi
                    fi
                fi
                ;;
        esac
        chain="$(tp_pcie_chain "$bdf" 2>/dev/null)" || chain="|"
        eg="${chain%%|*}"; ew="${chain#*|}"
        printf '%s|%s|%s|%s|%s|%s|%s|%s\n' "$idx" "$bdf" "$gen" "$wid" "$cgen" "$cwid" "$eg" "$ew"
    done
}

# tp_pcie_rows: one line per card as "index|bus_id|gen|width|gen_cur|width_cur|gen_slot|width_slot", blank where
# nothing answered. The last two columns come from sysfs alone and say what the physical wiring allows - on a x4
# slot under a x16 card that is the only number that has ever been honest about that card.
# The six-field query is what a current driver serves; an older one that does not know pci.bus_id or the pcie
# fields gets a second, smaller query, and then sysfs. Never a hard failure on its own - unknown bandwidth only
# means the planner cannot tell the booster from the pool.
tp_pcie_rows() {
    tp_have nvidia-smi || return 1
    local out q
    q='index,pci.bus_id,pcie.link.gen.max,pcie.link.width.max,pcie.link.gen.current,pcie.link.width.current'
    out="$(nvidia-smi --query-gpu="$q" --format=csv,noheader,nounits 2>/dev/null |
        awk -F',' 'NF >= 2 {
            for (i = 1; i <= NF; i++) gsub(/^ +| +$/, "", $i)
            num = ""
            for (i = 3; i <= 6; i++) num = num $i
            if ($1 == "" && num == "") next
            printf "%s|%s|%s|%s|%s|%s\n", $1, $2,
                ($3 ~ /^[0-9]+$/ ? $3 : ""), ($4 ~ /^[0-9]+$/ ? $4 : ""),
                ($5 ~ /^[0-9]+$/ ? $5 : ""), ($6 ~ /^[0-9]+$/ ? $6 : "")
        }' | grep -v '^||')"
    if [ -z "$out" ]; then
        out="$(nvidia-smi --query-gpu=index,pci.bus_id --format=csv,noheader,nounits 2>/dev/null |
            awk -F',' 'NF >= 2 { for (i = 1; i <= NF; i++) gsub(/^ +| +$/, "", $i)
                if ($1 != "") printf "%s|%s||||\n", $1, $2 }' | grep -v '^||')"
    fi
    [ -n "$out" ] || return 1
    printf '%s\n' "$out" | tp_pcie_sysfix
}

# tp_mem_bw_rows: one line per CUDA device as "index|clock_khz|bus_bits|gbps", the VRAM-side bandwidth.
#
# The clock and the bus width come from cuDeviceGetAttribute through ctypes: cuInit + an attribute read touches
# no allocation, so this is safe beside a running server. The result is a theoretical upper bound - a GDDR7 card
# reports a data rate that beats its own marketing figure - so it is only ever used to compare two cards in the
# same box, never as an absolute. CUDA ordinal == nvidia-smi index holds while CUDA_VISIBLE_DEVICES is unset,
# which is the case here (the launcher sets it after these probes).
#   gbps = clock_kHz / 1000 * bits / 8 * 2 / 1000     (MHz x bytes/clk x DDR x 1/1000)
# STRATA_TP_MEM_BW="0:616.0,1:672.0" injects known numbers and skips the probe; STRATA_TP_NO_CUDA_PROBE=1 skips
# it entirely (a mock box, or a driver that should not be touched).
tp_mem_bw_rows() {
    local out
    if [ -n "${STRATA_TP_MEM_BW:-}" ]; then
        printf '%s\n' "$STRATA_TP_MEM_BW" | tr ',' '\n' |
            awk -F: 'NF == 2 && $2 + 0 > 0 { printf "%s|||%s\n", $1, $2 }'
        return 0
    fi
    [ "${STRATA_TP_NO_CUDA_PROBE:-0}" = 1 ] && return 1
    tp_have python3 || return 1
    out="$(python3 - <<'PYMEMBW' 2>/dev/null
import ctypes

MEMORY_CLOCK_RATE = 36
GLOBAL_MEMORY_BUS_WIDTH = 37

def main():
    lib = None
    for name in ("libcuda.so.1", "libcuda.so"):
        try:
            lib = ctypes.CDLL(name)
            break
        except OSError:
            continue
    if lib is None:
        return
    if lib.cuInit(0) != 0:
        return
    count = ctypes.c_int(0)
    if lib.cuDeviceGetCount(ctypes.byref(count)) != 0:
        return
    lib.cuDeviceGet.argtypes = [ctypes.POINTER(ctypes.c_int), ctypes.c_int]
    lib.cuDeviceGetAttribute.argtypes = [ctypes.POINTER(ctypes.c_int), ctypes.c_int, ctypes.c_int]
    for i in range(count.value):
        dev = ctypes.c_int(0)
        if lib.cuDeviceGet(ctypes.byref(dev), i) != 0:
            print("%d|||" % i)
            continue
        clk = ctypes.c_int(0)
        bits = ctypes.c_int(0)
        lib.cuDeviceGetAttribute(ctypes.byref(clk), MEMORY_CLOCK_RATE, dev)
        lib.cuDeviceGetAttribute(ctypes.byref(bits), GLOBAL_MEMORY_BUS_WIDTH, dev)
        if clk.value > 0 and bits.value > 0:
            print("%d|%d|%d|%.1f" % (i, clk.value, bits.value,
                                     clk.value / 1000.0 * bits.value / 8.0 * 2.0 / 1000.0))
        else:
            print("%d|||" % i)

main()
PYMEMBW
)"
    [ -n "$out" ] || return 1
    printf '%s\n' "$out"
}

# tp_mem_bw_guess NAME VRAM_MIB SM: the VRAM bandwidth this model of card is published at, in GB/s. Used only
# where the CUDA attribute probe was blocked - no libcuda, a mock box, a driver that should not be touched - so
# the placement still ranks cards by the thing decode actually consumes instead of by size. A measurement always
# wins: tp_role_rows keeps the probe in column 5 and this guess in column 20, and the JSON hands the solver
# whichever of the two answered. An unknown name falls back to the architecture class, then to the size, then to
# a deliberately boring 400 - so a card that never answered is never treated as infinitely fast.
tp_mem_bw_guess() {
    awk -v n="$(printf '%s' "${1:-}" | tr 'A-Z' 'a-z')" -v mib="${2:-0}" -v sm="${3:-0}" 'BEGIN {
        v = 0
        if (n ~ /gb10/ || n ~ /dgx spark/) v = 273
        else if (n ~ /thor/) v = 273
        else if (n ~ /grace/) v = 500
        else if (n ~ /jetson/) v = 205
        else if (n ~ /tegra/) v = 205
        else if (n ~ /5090/) v = 1792
        else if (n ~ /5080/) v = 960
        else if (n ~ /5070 ti/) v = 896
        else if (n ~ /5070/) v = 672
        else if (n ~ /5060/) v = 448
        else if (n ~ /4090/) v = 1008
        else if (n ~ /4080/) v = 717
        else if (n ~ /4070/) v = 504
        else if (n ~ /4060 ti/) v = 288
        else if (n ~ /4060/) v = 272
        else if (n ~ /3090 ti/) v = 1008
        else if (n ~ /3090/) v = 936
        else if (n ~ /3080/) v = 717
        else if (n ~ /3070/) v = 448
        else if (n ~ /3060 ti/) v = 560
        else if (n ~ /3060/) v = 360
        else if (n ~ /2080 ti/) v = 616
        else if (n ~ /2080/) v = 448
        else if (n ~ /2070/) v = 448
        else if (n ~ /1660/) v = 192
        else if (n ~ /1080/) v = 320
        else if (n ~ /v100/) v = 900
        else if (n ~ /a100 80/) v = 2039
        else if (n ~ /a100/) v = 1555
        else if (n ~ /a6000/) v = 768
        else if (n ~ /ada/) v = 700
        if (v == 0) {
            if (sm + 0 >= 121 || (sm + 0 >= 110 && sm + 0 < 120)) v = 273
            else if (sm + 0 >= 120) v = 450
            else if (sm + 0 >= 90) v = 1000
            else if (sm + 0 >= 89) v = 700
            else if (sm + 0 >= 86) v = 700
            else if (sm + 0 >= 75) v = 600
            else if (sm + 0 >= 70) v = 900
            else if (mib + 0 >= 20000) v = 700
            else v = 400
        }
        printf "%.1f\n", v
    }'
}

# ------------------------------------------------------------------ host RAM bandwidth
# tp_host_ram_bw_gbs: how fast this box reads its OWN memory, in GB/s, printed as two KEY=value lines
# ("gbs=..." and "basis=..."). This is the fifth axis the placement scores on, and the one a card probe cannot
# see: every GiB of experts that fits on neither a card nor the tier is streamed from host RAM once per decode
# round, so the same cards on a 2-channel DDR4-3200 board (~35 GB/s) lose about twice as much to a fall as they
# do on a 2-channel DDR5-5600 board (~63 GB/s). A narrow board therefore has to push harder at keeping the model
# on the cards (a bigger pool, a tier, a direct load that never stages through page-locked RAM), and the reason
# line has to say so instead of quietly ranking by VRAM alone.
#
# In order of trust:
#   STRATA_TP_HOST_RAM_BW   a person who measured it, or who knows what is under the box. install.sh and run.sh
#                           pass it through --host-ram-bw, which is also the only way to describe a machine this
#                           probe has never seen (a stream benchmark number beats any table).
#   an integrated design    GB10 / DGX Spark and Jetson AGX Thor are on the board's own LPDDR5X (273 GB/s published),
#                           Grace on its HBM (500), an older Tegra on 205, Xavier on 137. There are no DIMMs to
#                           read there, and treating the CPU's access to that memory as ordinary host RAM is what
#                           makes a Spark look fast at exactly the thing it is slow at.
#   dmidecode -t 17         every populated DIMM's configured speed times its data width, summed, times 0.70. The
#                           multiplier is not decoration: refresh and read-modify-write are the part the chips never
#                           bill you for, and it is what makes the sum agree with a stream benchmark (2 x DDR4-3200
#                           -> 35.8, 2 x DDR5-5600 -> 62.7). The table needs root on most boxes, so this branch is
#                           only taken when dmidecode actually answers.
#   the machine class       x86_64 gets 45.0 (a 2-channel DDR4 board: the boring middle of the market, and the
#                           wrong end to guess high from), an arm host gets 200.0 (an Arm server: eight channels
#                           and a wide bus). Both are labelled as guesses in the basis line.
tp_host_ram_bw_gbs() {
    local ask mach soc
    ask="$(printf '%s' "${STRATA_TP_HOST_RAM_BW:-}" | tr -dc '0-9.')"
    mach="$(uname -m 2>/dev/null | tr 'A-Z' 'a-z')"
    mach="${mach:-unknown}"
    if [ -n "$ask" ] && awk -v v="$ask" 'BEGIN { exit !(v + 0 > 0) }'; then
        printf 'gbs=%s\nbasis=stated with --host-ram-bw / STRATA_TP_HOST_RAM_BW\n' "$ask"
        return 0
    fi
    if tp_have nvidia-smi; then
        soc="$(nvidia-smi --query-gpu=name --format=csv,noheader,nounits 2>/dev/null |
            awk '{ n = tolower($0)
                v = 0
                if (n ~ /gb10|dgx spark|thor/) v = 273
                else if (n ~ /grace/) v = 500
                else if (n ~ /orin/) v = 205
                else if (n ~ /xavier/) v = 137
                else if (n ~ /jetson|tegra/) v = 205
                if (v > top) top = v }
            END { if (top > 0) printf "%.1f\n", top }')"
        if [ -n "$soc" ]; then
            printf 'gbs=%s\nbasis=the board memory an integrated design shares with this host\n' "$soc"
            return 0
        fi
    fi
    tp_host_ram_bw_dimm && return 0
    case "$mach" in
        aarch64|arm64)
            printf 'gbs=200.0\nbasis=guessed: no DIMM table here, so an arm server class\n'; return 0 ;;
        *)
            printf 'gbs=45.0\nbasis=guessed: no DIMM table here, so a 2-channel DDR4 board\n'; return 0 ;;
    esac
}

# tp_host_ram_bw_dimm: the DIMM half of the probe on its own, so the trust order above stays readable. Same two
# KEY=value lines; rc 1 when dmidecode is missing, is not allowed to read the table, or names no populated DIMM.
# A configured speed is used rather than the max each chip could reach, because the memory controller is what
# actually caps a mixed set of modules.
tp_host_ram_bw_dimm() {
    local out sum
    tp_have dmidecode || return 1
    out="$(dmidecode -t 17 2>/dev/null)" || return 1
    case "$out" in
        *ermission*|*Not\ found*|*'No SMBIOS'*) return 1 ;;
    esac
    [ -n "$out" ] || return 1
    sum="$(printf '%s\n' "$out" | awk '
        function flush() { if (speed > 0 && bits > 0) { tot += speed * bits / 8.0; n++ } speed = 0; bits = 0 }
        /^Memory Device/ { flush() }
        /Configured (Memory|Clock) Speed:/ {
            for (i = 1; i < NF; i++)
                if ($i ~ /^[0-9]+(\.[0-9]+)?$/ && ($(i + 1) == "MT/s" || $(i + 1) == "MHz")) { speed = $i + 0; break }
        }
        /^[ \t]*Data Width:/ {
            for (i = 1; i < NF; i++) if ($i ~ /^[0-9]+$/ && $(i + 1) == "bits") { bits = $i + 0; break }
        }
        END { flush(); if (n > 0 && tot > 0) printf "%.1f|%d\n", tot / 1000.0 * 0.70, n }')"
    [ -n "$sum" ] || return 1
    printf 'gbs=%s\nbasis=%s populated DIMM(s) at their configured speed, x0.70 for what the chips never bill\n' \
        "${sum%|*}" "${sum#*|}"
    return 0
}

# ------------------------------------------------------------------ role planning
# tp_role_rows: every card with everything the planner needs, one line each as
#   index|family|vram_mib|sm|mem_gbps|pcie_gbps|gen|width|gen_cur|width_cur|nvlink_peers|nvlink_list|gen_slot|width_slot|free_mib|display|upstream_group|upstream_gbps|is_uma|mem_gbps_guess
# Columns 1-14 are what the shell planner reads and are unchanged. Columns 15-20 are what the placement solver
# additionally needs: the VRAM free right now, whether a screen is attached, the switch the link ends in and what
# that switch can carry, whether the card shares system memory, and the published bandwidth used when the CUDA
# probe stayed quiet.
# pcie_gbps is the usable link: the narrower of what the card is capable of and what the slot above it allows
# (gen and width folded independently, because they arrive as pairs). What the card runs at right now is left out
# on purpose - a driver parks an idle card at Gen1/Gen2 on a x4 lane, so folding the running pair in made a
# Gen5 x16 read 8 GB/s and a Gen3 x4 read 1 GB/s depending on when the probe asked, and the booster choice then
# changed between two runs of the same box. Columns 7-10 and 13-14 keep the separate answers so the log can
# still show the difference (tp_pcie_eff). mem_gbps is empty when the
# CUDA probe was skipped or refused; the scoring step substitutes a mean rather than a zero, so "unknown" never
# quietly loses to a card that happened to answer.
tp_role_rows() {
    local gpuroles gpufam pcierows membwrows nvrows freerows disprows uprows umain guessrows
    gpuroles="$(tp_gpu_rows)" || return 1
    [ -n "$gpuroles" ] || return 1
    gpufam="$(printf '%s\n' "$gpuroles" | while IFS='|' read -r g nm mem sm; do
        printf '%s|%s|%s|%s\n' "$g" "$(tp_norm_name "$nm")" "$mem" "$sm"
    done)"
    pcierows="$(tp_pcie_rows 2>/dev/null)"
    membwrows="$(tp_mem_bw_rows 2>/dev/null)"
    nvrows="$(tp_p2p_pairs 2>/dev/null)"
    freerows="$(tp_gpu_free_rows 2>/dev/null)"
    disprows="$(tp_display_rows 2>/dev/null)"
    uprows="$(printf '%s\n' "$pcierows" | tp_upstream_rows 2>/dev/null)"
    # The integrated-memory cards, from an explicit list (a mock, or a box whose name says nothing) plus a scan
    # of the names nvidia-smi gave back. Both feed one set, because "GB10" and "dgx spark" mean the same thing.
    umain="$(printf '%s' "${STRATA_TP_UMA:-}" | tr -d ' ')"
    while IFS='|' read -r g nm mem sm; do
        [ -n "$g" ] || continue
        case ",$umain," in *",$g,"*) continue ;; esac
        if tp_uma_name "$nm"; then
            if [ -n "$umain" ]; then umain="$umain,$g"; else umain="$g"; fi
        fi
    done <<<"$gpufam"
    guessrows="$(printf '%s\n' "$gpufam" | while IFS='|' read -r g nm mem sm; do
        [ -n "$g" ] || continue
        printf '%s|%s\n' "$g" "$(tp_mem_bw_guess "$nm" "$mem" "$sm")"
    done)"
    TP_IN_GPU="$gpufam" TP_IN_PCIE="$pcierows" TP_IN_MEM="$membwrows" TP_IN_NV="$nvrows" \
    TP_IN_FREE="$freerows" TP_IN_DISP="$disprows" TP_IN_UP="$uprows" TP_IN_UMA="$umain" \
    TP_IN_GUESS="$guessrows" \
    awk 'BEGIN {
        split(".25 .5 .985 1.97 3.94 7.56", co, " ")
        split(ENVIRON["TP_IN_PCIE"], R, "\n")
        for (i in R) {
            split(R[i], f, "|")
            if (f[1] == "") continue
            if (f[3] + 0 >= 1 && f[4] + 0 > 0) { pg[f[1]] = f[3] + 0; pw[f[1]] = f[4] + 0 }
            if (f[5] + 0 >= 1 && f[6] + 0 > 0) { cg[f[1]] = f[5] + 0; cw[f[1]] = f[6] + 0 }
            if (NF >= 8) {
                if (f[7] + 0 >= 1) { sg[f[1]] = f[7] + 0 }
                if (f[8] + 0 > 0) { sw[f[1]] = f[8] + 0 }
            }
        }
        split(ENVIRON["TP_IN_MEM"], R, "\n")
        for (i in R) {
            split(R[i], f, "|")
            if (f[1] != "" && f[4] + 0 > 0) mb[f[1]] = f[4] + 0
        }
        split(ENVIRON["TP_IN_NV"], R, "\n")
        for (i in R) {
            if (R[i] !~ /^[0-9]+-[0-9]+:/) continue
            split(R[i], a, ":")
            split(a[1], e, "-")
            nvp[e[1] " " e[2]] = 1
            nvp[e[2] " " e[1]] = 1
        }
        split(ENVIRON["TP_IN_FREE"], R, "\n")
        for (i in R) {
            split(R[i], f, "|")
            gsub(/^ +| +$/, "", f[1])
            if (f[1] != "" && f[2] + 0 > 0) fr[f[1]] = f[2] + 0
        }
        split(ENVIRON["TP_IN_DISP"], R, "\n")
        for (i in R) {
            split(R[i], f, "|")
            if (f[1] != "") dsp[f[1]] = (f[2] + 0 == 1 ? 1 : 0)
        }
        split(ENVIRON["TP_IN_UP"], R, "\n")
        for (i in R) {
            split(R[i], f, "|")
            if (f[1] == "") continue
            if (f[2] != "") ug[f[1]] = f[2]
            if (f[3] + 0 > 0) ub[f[1]] = f[3]
        }
        split(ENVIRON["TP_IN_UMA"], R, ",")
        for (i in R) if (R[i] != "") uma[R[i]] = 1
        split(ENVIRON["TP_IN_GUESS"], R, "\n")
        for (i in R) {
            split(R[i], f, "|")
            if (f[1] != "" && f[2] + 0 > 0) gs[f[1]] = f[2] + 0
        }
        split(ENVIRON["TP_IN_GPU"], R, "\n")
        for (i = 1; (i in R); i++) {
            split(R[i], f, "|")
            if (f[1] == "") continue
            g = f[1]
            ord[++n] = g
            fam[g] = f[2]
            vram[g] = f[3] + 0
            sm[g] = f[4] + 0
        }
        for (i = 1; i <= n; i++) {
            g = ord[i]
            gen = (g in pg ? pg[g] : (g in cg ? cg[g] : 0))
            wid = (g in pg ? pw[g] : (g in cw ? cw[g] : 0))
            cgen = (g in cg ? cg[g] : 0); cwid = (g in cw ? cw[g] : 0)
            egen = (g in sg ? sg[g] : 0); ewid = (g in sw ? sw[g] : 0)
            bw = 0
            if (g in mb) bw = mb[g]
            pgen = 0; pwid = 0
            if (g in pg) { pgen = pg[g] + 0; pwid = pw[g] + 0 }
            sgen = 0; swid = 0
            if (g in sg) sgen = sg[g] + 0
            if (g in sw) swid = sw[g] + 0
            agen = 0
            if (pgen >= 1) agen = pgen
            if (sgen >= 1 && (agen == 0 || sgen < agen)) agen = sgen
            if (agen < 1 && cgen >= 1) agen = cgen
            awid = 0
            if (pwid >= 1) awid = pwid
            if (swid >= 1 && (awid == 0 || swid < awid)) awid = swid
            if (swid < 1 && cwid >= 1 && (awid == 0 || cwid < awid)) awid = cwid
            gbps = 0
            if (agen >= 1 && agen <= 6 && awid > 0) gbps = awid * co[agen]
            peers = ""
            cnt = 0
            for (j = 1; j <= n; j++) {
                o = ord[j]
                if (o != g && (g " " o) in nvp) {
                    cnt++
                    peers = (peers == "" ? o : peers "," o)
                }
            }
            printf "%s|%s|%d|%s|%s|%.2f|%d|%d|%s|%s|%d|%s|%s|%s|%d|%s|%s|%s|%s|%s\n", g, fam[g], vram[g], sm[g],
                (bw > 0 ? sprintf("%.1f", bw) : ""), gbps, gen, wid,
                (g in cg ? cg[g] : ""), (g in cw ? cw[g] : ""), cnt, peers,
                (g in sg ? sg[g] : ""), (g in sw ? sw[g] : ""),
                (g in fr && fr[g] > 0 ? fr[g] : vram[g]), (g in dsp ? dsp[g] : 0),
                (g in ug ? ug[g] : ""), (g in ub ? ub[g] : ""),
                (g in uma ? 1 : 0), (g in gs ? gs[g] : "")
        }
    }' | awk -F'|' 'NF >= 4 && $1 != ""'
}

# tp_role_units: turn the per-card rows into two ranked tables.
#   TP_ROWS_UNIT  "U|score|index,index|family|vram_total_mib|bw_total_gbps|nvlink_all"  (groups of 2 or more)
#   TP_ROWS_CARD  "C|score|index|family|vram_mib|mem_gbps|pcie_gbps"                    (every card)
#
# The score is the VRAM memory bandwidth a decode actually moves: the total across the group, in GB/s, with a
# 25 % bump when every pair in the group is NVLinked. Bandwidth is the thing being compared because decode is a
# stream of expert and weight reads - a card that holds more but reads it slower loses rounds, not GiB. Total
# VRAM is the tie-break, not the score: it decides between two groups that read equally fast, and tp_pick has a
# separate guard for the one case bandwidth gets wrong (a very fast card too small to hold the dense weights
# plus the KV cache on its own). Cards of one family form a group while they are within 15 % of each other by
# VRAM; a runt far below its siblings stands alone, because pairing it would cap the whole pool at the runt's size.
#
# A card whose VRAM bandwidth could not be read is scored with the box average instead of zero, so "the probe was
# blocked" never silently loses to "the driver happened to answer".
tp_role_units() {
    local rows="${1:-${TP_ROWS_ROLE:-}}" both
    [ -n "$rows" ] || return 1
    both="$(TP_IN_ROLE="$rows" awk 'BEGIN {
        split(ENVIRON["TP_IN_ROLE"], R, "\n")
        for (i = 1; (i in R); i++) { split(R[i], f, "|")
            if (f[1] == "") continue
            g = f[1]; ord[++n] = g; fam[g] = f[2]; vram[g] = f[3] + 0
            mem[g] = (f[5] + 0 > 0 ? f[5] + 0 : -1); pci[g] = (f[6] + 0 > 0 ? f[6] + 0 : 0)
            split((NF >= 12 ? f[12] : ""), pe, ",")
            for (k in pe) if (pe[k] != "") nvset[g " " pe[k]] = 1
            if (mem[g] > 0) { known++; totalbw += mem[g] }
            if (vram[g] > fmax[f[2]]) fmax[f[2]] = vram[g] }
        fill = (known > 0 ? totalbw / known : 1)
        for (i = 1; i <= n; i++) { g = ord[i]; k = fam[g]
            if (vram[g] + 0.5 >= 0.85 * fmax[k]) {
                if (!(k in gnum)) { gnum[k] = ++ng; fname[ng] = k }
                gu[g] = gnum[k]
            } else { gu[g] = ++ng; fname[ng] = "(odd card)" } }
        for (i = 1; i <= n; i++) { g = ord[i]; u = gu[g]
            gsize[u]++; gv[u] += vram[g]; gb[u] += (mem[g] > 0 ? mem[g] : fill)
            glist[u] = (glist[u] == "" ? g : glist[u] "," g) }
        for (u = 1; u <= ng; u++) {
            allnv = 0
            if (gsize[u] >= 2) { split(glist[u], q, ","); allnv = 1
                for (a = 1; a <= gsize[u]; a++)
                    for (b = 1; b <= gsize[u]; b++)
                        if (a != b && !((q[a] " " q[b]) in nvset)) allnv = 0 }
            sc = gb[u]
            if (allnv) sc = sc * 1.25
            if (gsize[u] >= 2) printf "U|%.0f|%s|%s|%.0f|%.1f|%d\n", sc, glist[u], fname[u], gv[u], gb[u], allnv
        }
        for (i = 1; i <= n; i++) { g = ord[i]
            printf "C|%.0f|%s|%s|%.0f|%s|%.2f\n", (mem[g] > 0 ? mem[g] : fill),
                g, fam[g], vram[g], (mem[g] > 0 ? sprintf("%.1f", mem[g]) : ""), pci[g] }
    }')"
    TP_ROWS_UNIT="$(printf '%s\n' "$both" | grep '^U|' | sort -t'|' -k2,2nr -k5,5nr -k3,3)"
    TP_ROWS_CARD="$(printf '%s\n' "$both" | grep '^C|' | sort -t'|' -k2,2nr -k5,5nr -k3,3n)"
    [ -n "$TP_ROWS_CARD" ] || return 1
    return 0
}

# tp_role_field IDX FIELD: one column of the role table for one card, empty when the card or the column is missing.
tp_role_field() {
    awk -F'|' -v g="$1" -v f="$2" '$1 == g { print $f; exit }' <<<"${TP_ROWS_ROLE:-}"
}

# tp_link_label / tp_mem_label: the two bandwidth figures for one card, in the form the log should show.
tp_link_label() {
    local g="${1:-}"
    tp_pcie_label "$(tp_role_field "$g" 7)" "$(tp_role_field "$g" 8)" "$(tp_role_field "$g" 9)" \
        "$(tp_role_field "$g" 10)" "$(tp_role_field "$g" 13)" "$(tp_role_field "$g" 14)"
}
tp_mem_label() {
    local v
    v="$(tp_role_field "${1:-}" 5)"
    if [ -n "$v" ]; then printf '%s GB/s VRAM\n' "$v"; else printf 'VRAM bandwidth unknown\n'; fi
}

# tp_best_link LIST: out of a comma list of cards, the one with the widest PCIe path (VRAM bandwidth, then index,
# break ties). This is the card worth telling prefill to run on.
tp_best_link() {
    awk -F'|' -v list="${1:-}" '
        BEGIN { n = split(list, q, ","); for (i = 1; i <= n; i++) inp[q[i]] = 1 }
        inp[$1] { if (best == "" || $6 + 0 > bp || ($6 + 0 == bp && $5 + 0 > bm)) {
                best = $1; bp = $6 + 0; bm = $5 + 0 } }
        END { if (best != "") print best }' <<<"${TP_ROWS_ROLE:-}"
}

# tp_score_of GPUS: the same score tp_role_units ranks by - summed VRAM bandwidth, NVLink bump included -
# recomputed for one chosen pool so the plan can show how it was reached. "score|vram_gib|bw_total_gbps|nvlink_all".
tp_score_of() {
    awk -F'|' -v list="${1:-}" '
        BEGIN { n = split(list, q, ","); for (i = 1; i <= n; i++) inp[q[i]] = 1 }
        { if ($1 == "") next
          idx[NR] = $1; vram[NR] = $3 + 0
          if ($5 + 0 > 0) { mem[NR] = $5 + 0; known++; tot += $5 + 0 } else mem[NR] = -1
          split((NF >= 12 ? $12 : ""), pe, ",")
          for (k in pe) if (pe[k] != "") nvset[$1 " " pe[k]] = 1 }
        END {
            fill = (known > 0 ? tot / known : 1)
            gv = 0; gb = 0; m = 0; allnv = 1
            for (i = 1; i <= NR; i++) if (inp[idx[i]]) { m++; gv += vram[i]; gb += (mem[i] > 0 ? mem[i] : fill) }
            if (m < 2) allnv = 0
            for (i = 1; i <= NR && allnv; i++) { a = idx[i]; if (!inp[a]) continue
                for (j = 1; j <= NR; j++) { b = idx[j]
                    if (b == a || !inp[b]) continue
                    if (!((a " " b) in nvset)) { allnv = 0; break } } }
            sc = gb; if (allnv) sc = sc * 1.25
            printf "%.0f|%.1f|%.1f|%d\n", sc, gv / 1024, gb, allnv
        }' <<<"${TP_ROWS_ROLE:-}"
}

# tp_pick MODE: decide one placement and print it as KEY=value lines (one key per line, no newlines in a value).
#
#   mode=tp|tp+booster|l1+booster|single   gpus=<list>   l2=<index|none>   cards=<engine target>
#   l2pf=<1|0>  l2pfwhy=<sentence>  why=<sentence>  scores=<breakdown>  extra=<K=V;K=V for the conf>
#
# The modes, and what they are for:
#   tp          the pool alone, symmetric tensor parallel - no expert tier, nothing crosses the PCIe link
#   tp+booster  the same pool plus a spare card that holds the overflow experts and runs prefill
#   l1+booster  one card runs the model alone, the other holds the experts and prefills it: two unlike cards,
#               neither of which can hold the model, still serve it. Needs strata-split-1.
#   single      one card, everything on it, for a box where the split buys nothing
# auto picks the pool it can trust: a same-family group carries tensor parallel (tp), and a spare card beside it
# becomes the expert/prefill tier (tp+booster). Two cards that share no family - the 24 GB next to the 12 GB, the
# usual heterogeneous laptop or upgrade box - cannot be forced into a pool that halves both of them, so one card
# decodes alone and the other boosts: l1+booster.
#
# L2_PF follows the shape of the machine. Streaming Prefill weights to the booster is worth it only while its link is
# as fat as the pool's; behind a narrower slot - or exactly as wide a one, which buys nothing but adds a hop - the
# traffic costs more than the compute it saves. Such a booster keeps the resident-only path instead of no path at all
# (FNX_L2_PF=2): it touches no host RAM, computes only the experts already standing in its own arena, and the L1
# cards stream the rest and prefill. Every number here is the usable link: card, running speed and slot folded in.
tp_pick() {
    local want="${1:-auto}" rows n uline pool usize grouped rest gpus l2 cards l2pf l2pfwhy why extra scores
    local sc bb pb ratio dmm preset l2direct
    rows="${TP_ROWS_ROLE:-}"
    if [ -z "$rows" ]; then printf 'err=no CUDA card is visible through nvidia-smi\n'; return 1; fi
    n="$(printf '%s\n' "$rows" | grep -c .)"
    tp_role_units || { printf 'err=cannot score the visible cards\n'; return 1; }
    case "$want" in
        auto|tp|tp+booster|l1+booster|single) ;;
        *) printf 'err=unknown mode "%s" (auto, tp, tp+booster, l1+booster, single)\n' "$want"; return 1 ;;
    esac
    if [ "$n" -lt 2 ] && [ "$want" != single ]; then
        printf 'err=only %s CUDA card is visible; this mode needs at least 2\n' "$n"; return 1
    fi

    # the decode pool: the best group of two or more cards, else the two best cards taken individually.
    # "grouped" remembers which of the two it was, because that is the difference between a pool and two strangers
    # sharing a job: only a real group (same card family, VRAM within 15 %) may carry tensor parallel by default.
    pool=""; usize=0; grouped=0
    uline="$(printf '%s\n' "$TP_ROWS_UNIT" | head -n1)"
    if [ -n "$uline" ]; then
        pool="$(printf '%s' "$uline" | cut -d'|' -f3)"
        usize="$(printf '%s' "$pool" | awk -F',' '{ print NF }')"
        [ "$usize" -ge 2 ] && grouped=1
    fi
    if [ "$usize" -lt 2 ]; then
        pool="$(printf '%s\n' "$TP_ROWS_CARD" | head -n2 | cut -d'|' -f3 | sort -n | paste -sd, -)"
        usize="$(printf '%s' "$pool" | awk -F',' '{ print NF }')"
    fi
    rest="$(printf '%s\n' "$rows" | cut -d'|' -f1 | sort -n | while read -r i; do
        case ",$pool," in *",$i,"*) ;; *) printf '%s\n' "$i" ;; esac
    done | paste -sd, -)"

    if [ "$want" = auto ]; then
        if [ "$grouped" = 1 ] && [ -n "$rest" ]; then want="tp+booster"
        elif [ "$grouped" = 1 ]; then want="tp"
        elif [ "$n" -eq 2 ]; then want="l1+booster"
        else want="tp+booster"; fi
    fi

    l2="none"
    case "$want" in
        tp) gpus="$pool"; cards="$(tp_largest_valid "$usize")" ;;
        tp+booster)
            [ -n "$rest" ] || { printf 'err=mode tp+booster needs a spare card beside the tensor pool\n'; return 1; }
            gpus="$pool"; cards="$(tp_largest_valid "$usize")" ;;
        l1+booster)
            gpus="$(printf '%s\n' "$TP_ROWS_CARD" | head -n1 | cut -d'|' -f3)"
            cards=1 ;;
        single)
            gpus="$(printf '%s\n' "$TP_ROWS_CARD" | head -n1 | cut -d'|' -f3)"
            cards=1 ;;
    esac
    # The one case where bandwidth on its own reads the machine wrong. In l1+booster a single card holds the
    # dense weights and the KV cache by itself, so a very fast card that is also very small cannot decode the
    # model the way the score claims. Only a genuinely tiny winner gives way, and only to a genuinely big card
    # (under 8 GiB against at least 16 GiB), so a 12 GB card beside a 22 GB one still trusts the bandwidth.
    guardwhy=""
    if [ "$want" = l1+booster ]; then
        fast="$gpus"
        dec="$(printf '%s\n' "$TP_ROWS_CARD" | awk -F'|' -v fast="$fast" '
            $3 == fast { fv = $5 + 0 }
            { if ($5 + 0 >= 16384 && $5 + 0 > bv) { bv = $5 + 0; bi = $3 } }
            END { if (fv > 0 && fv < 8192 && bi != "" && bi != fast) printf "%s|%.0f|%.0f\n", bi, bv / 1024, fv / 1024 }')"
        if [ -n "$dec" ]; then
            gpus="${dec%%|*}"; guardrest="${dec#*|}"; biggib="${guardrest%%|*}"; fastgib="${guardrest#*|}"
            guardwhy="the fastest memory on this box is card $fast (${fastgib} GiB), but in this mode one card \
alone holds the dense weights plus the KV cache, so card $gpus (${biggib} GiB) decodes instead"
        fi
    fi
    gpus="$(printf '%s\n' "$gpus" | tr ',' '\n' | sort -n | head -n "$cards" | paste -sd, -)"
    rest="$(printf '%s\n' "$rows" | cut -d'|' -f1 | sort -n | while read -r i; do
        case ",$gpus," in *",$i,"*) ;; *) printf '%s\n' "$i" ;; esac
    done | paste -sd, -)"
    case "$want" in
        tp+booster|l1+booster)
            l2="$(tp_best_link "$rest")"
            [ -n "$l2" ] || { printf 'err=no spare card is left to run the L2 / prefill tier\n'; return 1; } ;;
    esac

    l2pf=1; l2pfwhy=""; l2direct=0
    if [ "$l2" != "none" ]; then
        bb="$(awk -v x="$(tp_role_field "$l2" 6)" 'BEGIN { printf "%.2f", x + 0 }')"
        pb="$(awk -F'|' -v list="$gpus" '
            BEGIN { n = split(list, q, ","); for (i = 1; i <= n; i++) inp[q[i]] = 1 }
            inp[$1] && $6 + 0 > 0 { s += $6; c++ }
            END { if (c) printf "%.2f", s / c }' <<<"$rows")"
        if [ -n "$pb" ] && awk -v a="$bb" 'BEGIN { exit !(a > 0) }'; then
            if awk -v a="$bb" -v b="$pb" 'BEGIN { exit !(a < b) }'; then
                l2pf=2
                l2pfwhy="the booster card $l2 link ($bb GB/s) is narrower than the decode pool ($pb GB/s), so it \
streams no weights: card $l2 computes only the experts resident in its own arena, and the L1 cards stream the rest"
            elif awk -v a="$bb" -v b="$pb" 'BEGIN { exit !(a == b) }'; then
                l2pf=2
                l2pfwhy="the booster card $l2 link ($bb GB/s) is no wider than the decode pool ($pb GB/s), so it \
streams no weights: card $l2 computes only the experts resident in its own arena, and the L1 cards stream the rest"
            else
                l2pf=1
                ratio="$(awk -v a="$bb" -v b="$pb" 'BEGIN { printf "%.1f", a / b }')"
                if awk -v a="$bb" -v b="$pb" 'BEGIN { exit !(a >= 1.5 * b) }'; then
                    l2pfwhy="the booster card $l2 link is ${ratio}x wider than the decode pool ($pb GB/s), \
so prefill flows to it"
                else
                    l2pfwhy="the booster card $l2 link is wider than the decode pool ($pb GB/s), \
so the L2 prefill path stays on"
                fi
            fi
        else
            l2pf=1
            l2pfwhy="the PCIe width of one side is unreadable, so the L2 prefill path stays on"
        fi
    fi

    why=""
    case "$want" in
        tp) why="$cards equivalent cards carry tensor parallel; no L2 expert tier" ;;
        tp+booster) why="$cards cards carry tensor parallel, card $l2 ($(tp_link_label "$l2")) holds the expert tier"
            case "$l2pf" in
                1) why="$why and prefills" ;;
                2) why="$why, arena-resident experts only" ;;
                *) why="$why while the tensor pool keeps prefill" ;;
            esac ;;
        l1+booster) why="card $gpus ($(tp_mem_label "$gpus")) decodes alone, card $l2 \
($(tp_link_label "$l2")) holds the expert tier"
            case "$l2pf" in
                1) why="$why and prefills" ;;
                2) why="$why, arena-resident experts only" ;;
                *) why="$why while card $gpus keeps prefill" ;;
            esac ;;
        single) why="card $gpus runs the model alone; the split and the L2 tier buy nothing here" ;;
    esac
    if [ -n "$guardwhy" ]; then why="$why ($guardwhy)"; fi

    preset="${TP_PRESET:-recommended}"
    dmm="$(awk -v c="$cards" 'BEGIN { m = 49152 * c; if (m < 16384) m = 16384; if (m > 131072) m = 131072; print m }')"
    extra=""
    if [ "$preset" = recommended ]; then
        if [ "$l2" != "none" ]; then
            extra="L2_PF=$l2pf;L2_DEC=1;L2_DROP_HOST=2;L2_DYN=2;MOE_WSHARE=1;DYN_DRAFT=1;DYN_DRAFT_M=$dmm"
            # A resident-only tier never reads a resident expert's host copy: Prefill runs on the L1 cards and Decode
            # answers out of the arena. Page-locking those bytes on the way in is therefore pure waste on exactly the
            # box that needs the RAM most - a small L1 next to a big warehouse - so the plan asks the loader to put
            # them straight into the arena. A streaming tier (L2_PF=1) really does read host RAM while it prefills,
            # so it keeps the ordinary load path and this switch stays out of the mix.
            [ "$l2pf" = 2 ] && extra="$extra;L2_DIRECT_LOAD=1"
        else
            extra="MOE_WSHARE=1;DYN_DRAFT=1;DYN_DRAFT_M=$dmm"
        fi
        # The engine keeps the expert tier at 8 GiB unless it is told otherwise (FNX_L2_GIB), which leaves a 22 GB
        # booster a third full. Ask for the tier the card can actually hold, and only say anything when that beats
        # the default. A streaming tier must keep room for its Prefill slots too (four of them, 320 MiB each), so
        # the ask there is 80 % of the card minus 2 GiB. A resident-only tier has no slots at all - that envelope
        # becomes arena - so the ask goes to 90 % of the card, which the engine then trims to the free VRAM it finds.
        l2gib="$(awk -v v="$(tp_role_field "$l2" 3)" -v pf="$l2pf" 'BEGIN {
            g = v / 1024
            if (g <= 0) { print 8; exit }
            n = (pf == 2) ? int(g * 0.9) : int(g * 0.8 - 2)
            if (n < 8) n = 8; print n }')"
        if [ "${l2gib:-8}" -gt 8 ]; then extra="$extra;L2_GIB=$l2gib"; fi
    fi

    sc="$(tp_score_of "$gpus")"
    scores="pool[$gpus] $(awk -F'|' '{ printf "score %s = %s GB/s VRAM bandwidth%s, %s GiB", $1, $3, \
        ($4 == 1 ? " with +25% NVLink" : ""), $2 }' <<<"$sc")"
    if [ "$l2" != "none" ]; then
        scores="$scores;booster[$l2] $(tp_link_label "$l2"), $(tp_mem_label "$l2")"
    fi

    printf 'mode=%s\n' "$want"
    printf 'gpus=%s\n' "$gpus"
    printf 'l2=%s\n' "$l2"
    printf 'cards=%s\n' "$cards"
    printf 'l2pf=%s\n' "$l2pf"
    printf 'l2pfwhy=%s\n' "$l2pfwhy"
    printf 'l2direct=%s\n' "$l2direct"
    printf 'why=%s\n' "$why"
    printf 'scores=%s\n' "$scores"
    printf 'extra=%s\n' "$extra"
    return 0
}

# tp_plan_json [MODE]: one JSON line that describes this box the way tp_solver.py wants it.
#
# The cards come out of TP_ROWS_ROLE (the twenty columns tp_role_rows assembles), the links out of the whole
# "nvidia-smi topo -m" matrix, the RAM out of /proc/meminfo, the toolchain out of nvcc. TP_PROBED=1 together
# with TP_TOPO_CACHE / TP_CUDA_CACHE lets tp_role_plan pay for those two probes once, not once per mode.
# Four variables let the caller state what no probe can know: STRATA_TP_MODEL_GIB (the real size of the GGUF set
# about to be served), STRATA_TP_MAX_CTX, STRATA_TP_MTP_REQ=0 for "this run has no MTP head, and I mean it", and
# STRATA_TP_FORCE_GPUS / STRATA_TP_FORCE_L2 to pin a placement somebody already chose so the solver can be asked
# whether it is actually sound. Every one of them is scrubbed down to digits before it goes near the JSON,
# because it may have been typed into a conf file by hand.
tp_plan_json() {
    local mode="${1:-auto}" rows cuda topo host model gib ctx force fgp fl2 ramwb mach
    local TP_JSON_ROWS TP_JSON_TOPO TP_JSON_MODE TP_JSON_HOST TP_JSON_MODEL
    rows="${TP_ROWS_ROLE:-}"
    if [ -z "$rows" ]; then
        rows="$(tp_role_rows 2>/dev/null)" || rows=""
    fi
    [ -n "$rows" ] || return 1
    if [ "${TP_PROBED:-0}" = 1 ]; then
        cuda="${TP_CUDA_CACHE:-}"
        topo="${TP_TOPO_CACHE:-}"
    else
        cuda="$(tp_cuda_version 2>/dev/null)" || cuda=""
        topo="$(tp_topo_table 2>/dev/null)"
    fi
    # What no card probe knows: how fast this box reads its own RAM (the fifth axis, and the speed every expert
    # that fell off both tiers is streamed at) and what kind of machine it is (an arm host has no CPU Hybrid TP
    # path to fall back on). Both are optional: the solver keeps its own default when a probe answers nothing.
    ramwb="$(tp_host_ram_bw_gbs 2>/dev/null | sed -n 's/^gbs=//p')"
    ramwb="$(printf '%s' "${ramwb:-}" | tr -dc '0-9.')"
    mach="$(printf '%s' "$(uname -m 2>/dev/null)" | tr -dc 'a-z0-9_-')"
    mach="${mach:-unknown}"
    host='{"ram_total_gib": '$(tp_mem_total_gib)', "ram_avail_gib": '$(tp_mem_avail_gib)
    if [ -n "$cuda" ]; then
        host="$host, \"cuda_version\": \"$cuda\""
    else
        host="$host, \"cuda_version\": null"
    fi
    if [ -n "$ramwb" ]; then
        host="$host, \"host_ram_bw_gbs\": $ramwb"
    else
        host="$host, \"host_ram_bw_gbs\": null"
    fi
    host="$host, \"machine\": \"$mach\"}"
    model=""
    gib="$(printf '%s' "${STRATA_TP_MODEL_GIB:-}" | tr -dc '0-9.')"
    if [ -n "$gib" ]; then model='{"model_gib": '$gib; fi
    ctx="$(printf '%s' "${STRATA_TP_MAX_CTX:-}" | tr -dc '0-9')"
    if [ -n "$ctx" ]; then
        if [ -n "$model" ]; then model="$model, "; else model="{"; fi
        model="$model\"max_ctx\": $ctx"
    fi
    if [ "${STRATA_TP_MTP_REQ:-1}" = 0 ]; then
        if [ -n "$model" ]; then model="$model, "; else model="{"; fi
        model="$model\"mtp_required\": false"
    fi
    if [ -n "$model" ]; then model="$model}"; else model="{}"; fi
    force=""
    fgp="$(printf '%s' "${STRATA_TP_FORCE_GPUS:-}" | tr -dc '0-9,')"
    fl2="$(printf '%s' "${STRATA_TP_FORCE_L2:-}" | tr -dc '0-9')"
    if [ -n "$fgp" ]; then force="$force, \"forced_gpus\": \"$fgp\""; fi
    if [ -n "$fl2" ]; then force="$force, \"forced_l2_gpu\": \"$fl2\""; fi
    TP_JSON_ROWS="$rows" TP_JSON_TOPO="$topo" TP_JSON_MODE="$mode"
    TP_JSON_HOST="$host" TP_JSON_MODEL="$model" TP_JSON_FORCE="$force"
    export TP_JSON_ROWS TP_JSON_TOPO TP_JSON_MODE TP_JSON_HOST TP_JSON_MODEL TP_JSON_FORCE
    awk 'function q(s) { gsub(/\\/, "\\\\", s); gsub(/"/, "\\\"", s); return "\"" s "\"" }
function num(s) { return (s ~ /^-?[0-9]+(\.[0-9]+)?$/ ? s : "null") }
BEGIN {
    nr = split(ENVIRON["TP_JSON_ROWS"], R, "\n")
    nt = split(ENVIRON["TP_JSON_TOPO"], T, "\n")
    topo = ""
    for (i = 1; i <= nt; i++) {
        if (T[i] !~ /^[0-9]+-[0-9]+:/) continue
        k = T[i]
        sub(/:.*/, "", k)
        v = substr(T[i], length(k) + 2)
        if (topo != "") topo = topo ","
        topo = topo q(k) ":" q(v)
    }
    g = ""
    for (i = 1; i <= nr; i++) {
        if (R[i] == "") continue
        split(R[i], f, "|")
        if (f[1] == "") continue
        free = (f[15] + 0 > 0 ? f[15] + 0 : f[3] + 0)
        bw = (f[5] + 0 > 0 ? f[5] + 0 : (f[20] + 0 > 0 ? f[20] + 0 : 0))
        one = "{"
        one = one q("index") ":" (f[1] + 0)
        one = one "," q("name") ":" q(f[2])
        one = one "," q("arch") ":" (f[4] + 0)
        one = one "," q("total_gib") ":" sprintf("%.2f", (f[3] + 0) / 1024)
        one = one "," q("free_gib") ":" sprintf("%.2f", free / 1024)
        one = one "," q("display_active") ":" (f[16] + 0 == 1 ? "true" : "false")
        one = one "," q("mem_bw_gbs") ":" sprintf("%.1f", bw)
        one = one "," q("host_link_gbs") ":" sprintf("%.2f", f[6] + 0)
        one = one "," q("pcie_upstream_group") ":" (f[17] == "" ? "null" : q(f[17]))
        one = one "," q("pcie_upstream_gbs") ":" num(f[18])
        one = one "," q("is_uma") ":" (f[19] + 0 == 1 ? "true" : "false")
        one = one "}"
        if (g != "") g = g ","
        g = g one
    }
    printf "{\"gpus\":[%s],\"topo\":{%s},\"host\":%s,\"model\":%s,\"mode\":%s%s}\n",
        g, topo, ENVIRON["TP_JSON_HOST"], ENVIRON["TP_JSON_MODEL"], q(ENVIRON["TP_JSON_MODE"]),
        ENVIRON["TP_JSON_FORCE"]
}'
}

# tp_plan_for MODE: decide one placement, with the solver on top and the shell rules as the floor under it.
#
# tp_solver.py is the real answer: it enumerates every pool/tier split this box could serve, applies the hard
# rules before anything is chosen (a toolchain generation that cannot build an architecture, an MTP head that has
# to fit inside VRAM that is actually free, two cards sharing one PCIe uplink, a UMA card whose memory IS the
# host's RAM), and then keeps the split whose decode round is shortest. The shell planner stays as the floor: no
# python3, no solver file, STRATA_TP_SOLVER=0, or a box that cannot be described at all, and the rules that have
# always placed these machines place it. One difference is deliberate: when the solver answers "nothing fits",
# that answer is printed as it stands instead of falling back, because it names the card that was too small and
# what it was too small for - which is the one thing a rule of thumb can never tell you.
tp_plan_for() {
    local want="${1:-auto}" solver="${TP_COMMON_DIR}/tp_solver.py" json out rc
    if [ "${STRATA_TP_SOLVER:-1}" = 0 ] || ! tp_have python3 || [ ! -r "$solver" ]; then
        rc=0
        tp_pick "$want" || rc=$?
        return $rc
    fi
    json="$(tp_plan_json "$want" 2>/dev/null)" || json=""
    if [ -z "$json" ]; then
        rc=0
        tp_pick "$want" || rc=$?
        return $rc
    fi
    rc=0
    out="$(printf '%s\n' "$json" | python3 "$solver" --shell --preset "${TP_PRESET:-recommended}" 2>/dev/null)" || rc=$?
    if [ "$rc" = 1 ] && [ -n "$out" ]; then
        printf '%s\n' "$out"
        return 1
    fi
    if [ "$rc" != 0 ] || [ -z "$out" ]; then
        rc=0
        tp_pick "$want" || rc=$?
        return $rc
    fi
    printf '%s\nsolver=solved\n' "$out"
    return 0
}

# tp_role_plan [MODE]: the entry point install.sh and run.sh use.
#
# Every mode is evaluated (tp_plan_for runs in its own subshell, so the tables are recomputed rather than shared
# by accident), the requested one lands in TP_REC_*, and TP_REC_CHOICES lists the modes this machine can actually
# serve - requested/recommended first - so an interactive install can offer them without re-deriving anything.
# The cards are probed and the toolchain versioned once, before the loop, and handed to every evaluation through
# TP_PROBED. TP_PRESET=upstream leaves TP_REC_EXTRA empty, which is how "behave exactly like upstream" is kept
# one flag away.
#
# What lands in TP_REC_* is whatever the solver answered, so the fields that only the solver fills (basis,
# reserve, t_round, coverage, backchannel, spare, pool_ranked) stay empty on the shell floor. Everything the
# launcher actually acts on - gpus, l2, cards, sm, l2pf, l2direct, extra - is filled either way.
tp_role_plan() {
    local want="${1:-auto}" k out line k2 order
    TP_MODE_IN="$want"
    TP_REC_MODE=""; TP_REC_GPUS=""; TP_REC_L2="none"; TP_REC_CARDS=""; TP_REC_SM=""; TP_REC_FAT=""
    TP_REC_WHY=""; TP_REC_L2_PF=""; TP_REC_L2PF_WHY=""; TP_REC_EXTRA=""; TP_REC_SCORES=""
    TP_REC_L2_DIRECT=""
    TP_REC_L2_DYN=""; TP_REC_L2_2Q=""; TP_REC_BASIS=""; TP_REC_RESERVE=""; TP_REC_TROUND=""
    TP_REC_COVERAGE=""; TP_REC_BACKCHANNEL=""; TP_REC_SPARE=""; TP_REC_POOL_RANKED=""
    TP_REC_EXCLUDED=""; TP_REC_NOTES=""; TP_REC_WARNS=""; TP_REC_SOLVER=""
    TP_REC_RAM_BW=""
    TP_REC_PLAN_SRC="shell"
    TP_REC_CHOICES=""; TP_ROWS_ROLE=""; TP_ROWS_UNIT=""; TP_ROWS_CARD=""
    TP_PROBED=""; TP_TOPO_CACHE=""; TP_CUDA_CACHE=""
    TP_PRESET="${TP_PRESET:-recommended}"
    case "$want" in
        auto|tp|tp+booster|l1+booster|single) ;;
        *) TP_REC_WHY="unknown mode \"$want\" (auto, tp, tp+booster, l1+booster, single)"; return 1 ;;
    esac
    TP_ROWS_ROLE="$(tp_role_rows)" || { TP_REC_WHY="no CUDA card is visible through nvidia-smi"; return 1; }
    [ -n "$TP_ROWS_ROLE" ] || { TP_REC_WHY="no CUDA card is visible through nvidia-smi"; return 1; }

    TP_TOPO_CACHE="$(tp_topo_table 2>/dev/null)"
    TP_CUDA_CACHE="$(tp_cuda_version 2>/dev/null)"
    TP_PROBED=1

    local -A plans=()
    for k in auto tp tp+booster l1+booster single; do
        out="$(tp_plan_for "$k" 2>/dev/null)" || true
        plans[$k]="$out"
    done
    out="${plans[$want]}"
    if [ -z "$out" ] || printf '%s\n' "$out" | grep -q '^err='; then
        TP_REC_WHY="$(printf '%s\n' "$out" | sed -n 's/^err=//p')"
        [ -n "$TP_REC_WHY" ] || TP_REC_WHY="mode $want cannot be built on this machine"
        return 1
    fi
    while IFS='=' read -r k line; do
        case "$k" in
            mode) TP_REC_MODE="$line" ;;
            gpus) TP_REC_GPUS="$line" ;;
            l2) TP_REC_L2="$line" ;;
            cards) TP_REC_CARDS="$line" ;;
            l2pf) TP_REC_L2_PF="$line" ;;
            l2pfwhy) TP_REC_L2PF_WHY="$line" ;;
            l2direct) TP_REC_L2_DIRECT="$line" ;;
            l2dyn) TP_REC_L2_DYN="$line" ;;
            l2q) TP_REC_L2_2Q="$line" ;;
            basis) TP_REC_BASIS="$line" ;;
            reserve) TP_REC_RESERVE="$line" ;;
            t_round) TP_REC_TROUND="$line" ;;
            coverage) TP_REC_COVERAGE="$line" ;;
            backchannel) TP_REC_BACKCHANNEL="$line" ;;
            ram_bw) TP_REC_RAM_BW="$line" ;;
            spare) TP_REC_SPARE="$line" ;;
            pool_ranked) TP_REC_POOL_RANKED="$line" ;;
            solver) if [ "$line" = solved ]; then TP_REC_PLAN_SRC="solver"; fi ;;
            why) TP_REC_WHY="$line" ;;
            scores) TP_REC_SCORES="$line" ;;
            extra) TP_REC_EXTRA="$line" ;;
            excluded) TP_REC_EXCLUDED="$TP_REC_EXCLUDED
$line" ;;
            note) TP_REC_NOTES="$TP_REC_NOTES
$line" ;;
            warn) TP_REC_WARNS="$TP_REC_WARNS
$line" ;;
        esac
    done <<<"$out"

    order="$TP_REC_MODE"
    for k2 in tp+booster l1+booster tp single; do
        [ "$k2" = "$order" ] && continue
        if [ -n "${plans[$k2]}" ] && ! printf '%s\n' "${plans[$k2]}" | grep -q '^err='; then
            order="$order $k2"
        fi
    done
    for k2 in $order; do
        case "
$TP_REC_CHOICES
" in *"
$k2|"*) continue ;; esac
        line="$(printf '%s\n' "${plans[$k2]}" | sed -n 's/^why=//p')"
        if [ -n "$TP_REC_CHOICES" ]; then
            TP_REC_CHOICES="$TP_REC_CHOICES
$k2|$line"
        else
            TP_REC_CHOICES="$k2|$line"
        fi
    done

    tp_rec_arch
    return 0
}

# tp_model_gib PATH: how big the model behind PATH actually is, in GiB with two decimals - a split set added up,
# because the placement has to hold all of its experts either in VRAM or in page-locked RAM. The solver ships
# defaults for a 78 GB class MoE; this is what makes those defaults the right ones for a 30 B dense pack or a
# 120 B one instead of a guess. Empty (rc 1) when PATH is not a model, and the defaults then stand.
tp_model_gib() {
    local p="${1:-}" dir pat f total n
    [ -n "$p" ] || return 1
    if [ -d "$p" ]; then
        p="$(tp_resolve_model "$p" 2>/dev/null)" || return 1
    fi
    [ -f "$p" ] || return 1
    dir="$(dirname "$p")"
    pat="$(basename "$p")"
    case "$pat" in
        *-00001-of-*.gguf) pat="${pat%%-00001-of-*}-*-of-*.gguf" ;;
    esac
    total=0
    for f in "$dir/$pat"; do
        [ -f "$f" ] || continue
        n="$(wc -c <"$f" 2>/dev/null | tr -dc '0-9')"
        [ -n "$n" ] || n=0
        total=$((total + n))
    done
    [ "$total" -gt 0 ] || return 1
    awk -v t="$total" 'BEGIN { printf "%.2f", t / 1073741824 }'
}

# tp_resolve_model PATH: the file to hand the engine, resolved from what the user actually had.
#
# A plain .gguf is itself. A directory means a split GGUF set: the head file (*-00001-of-*.gguf) is what the
# engine opens, and it finds the rest of the set beside it, so that is preferred; a directory holding exactly one
# .gguf works too. Anything ambiguous prints the candidates and fails, because guessing which model was meant is
# how people end up serving the wrong one.
tp_resolve_model() {
    local p="${1:-}" hits saved h
    if [ -z "$p" ]; then
        printf 'tp_resolve_model: no path given\n' >&2
        return 1
    fi
    if [ -f "$p" ]; then printf '%s\n' "$p"; return 0; fi
    if [ ! -d "$p" ]; then
        printf 'tp_resolve_model: %s is neither a file nor a directory\n' "$p" >&2
        return 1
    fi
    # `shopt -p` exits 1 when the option is off, which under `set -e` would abort the function right here.
    saved="$(shopt -p nullglob || true)"
    shopt -s nullglob
    hits=("$p"/*-00001-of-*.gguf)
    if [ "${#hits[@]}" -eq 1 ]; then
        printf '%s\n' "${hits[0]}"
        eval "$saved"
        return 0
    fi
    if [ "${#hits[@]}" -gt 1 ]; then
        printf 'tp_resolve_model: %s holds more than one split GGUF set:\n' "$p" >&2
        for h in "${hits[@]}"; do printf '  %s\n' "$h" >&2; done
        eval "$saved"
        return 1
    fi
    hits=("$p"/*.gguf)
    if [ "${#hits[@]}" -eq 1 ]; then
        printf '%s\n' "${hits[0]}"
        eval "$saved"
        return 0
    fi
    printf 'tp_resolve_model: %s holds %d .gguf files, so none of them is obviously the model:\n' \
        "$p" "${#hits[@]}" >&2
    for h in "${hits[@]}"; do printf '  %s\n' "$h" >&2; done
    eval "$saved"
    return 1
}

# tp_jobs_auto: a parallel build that fits in the memory that is actually free.
#
# A CUDA or C++ translation unit here peaks around 3 GiB, so MemAvailable / 3 is the real ceiling; half the CPUs
# keeps the desktop and a running server responsive. The smaller of the two wins, and an explicit --jobs on the
# command line overrides this entirely.
tp_jobs_auto() {
    local avail cpus
    avail="$(tp_mem_avail_gib)"
    cpus="$(nproc 2>/dev/null || echo 2)"
    awk -v a="${avail:-0}" -v c="${cpus:-2}" 'BEGIN {
        j = int(a / 3); h = int(c / 2); if (h < 1) h = 1
        if (j < 1) j = 1
        if (h < j) j = h
        printf "%d\n", j
    }'
}
