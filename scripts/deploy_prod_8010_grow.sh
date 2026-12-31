#!/usr/bin/env bash
# out/Strata/scripts/deploy_prod_8010_grow.sh - 本番 8010 の 2 ルート運用のうち、「ゼロブート成長型」を別ツリーへ置く。
#
#   ./out/Strata/scripts/deploy_prod_8010_grow.sh                    # 既定: strata-tp/Strata-grow + strata-tp/grow_state_8010
#   ./out/Strata/scripts/deploy_prod_8010_grow.sh --dry-run          # 予定の表示のみ。mkdir もコピーもしない（どこにも書かない）
#   ./out/Strata/scripts/deploy_prod_8010_grow.sh --dest /tmp/grow --state /tmp/grow_state    # テスト用（一時ディレクトリ）
#   GROW_DIR=/somewhere STATE_DIR=/elsewhere ./out/Strata/scripts/deploy_prod_8010_grow.sh   # env でも差し替え可
#
#   置くもの（すべて実体コピー。logs/tmp/ への symlink にしない - logs/tmp/ は掃除される箱だから）:
#     <dest>/engine/strata-split-2-sm75   実証済み stage バイナリ。既定元 = logs/tmp/gatec_step1/stage_strata/engine/
#                                         strata-split-2-sm75、期待 MD5 = 851946bd55599dfc41fe8256a2d81256
#     <dest>/engine/draft_vocab_en.bin    f674c9341b56f3f8c495f67daac6fd7c。launcher は engine/ を最初に読む（out/run_strata_tp.sh:635）
#     <dest>/engine/strata-split-2        strata-split-2-sm75 への symlink（本番 home と同じ形。launcher は -sm75 を先に選ぶ）
#     <dest>/terminal|scripts|tools       リポジトリ out/Strata から。terminal/engine（1.2 GB のビルド残骸）・logs・
#                                         tmp・__pycache__・.pytest_cache・tmpl* 残骸は入れない
#     <state>/live/{tap,base,adopted}     タップ窓、身分基底、採用世代
#     <state>/live/fold_source_boot.txt   空台帳（母艦）。無い時だけ作る。エンジン側はこれを「names no row」と読む（logs/tmp/s8b18_loop/live/engine_online.log）
#
#   既存本番 strata-tp/Strata には一切触れない。配置の前後で (a) 本番バイナリの MD5、(b) 配置中に作成・更新された
#   path 数（find "$CLASSIC_DIR" -newer <marker>）が 0 件であることを検査する。state.json と adopted/gen_* は
#   既存があれば温存する（このスクリプトは破壊しない）。
#
#   終了コード: 0 配置した（または dry-run）/ 60 配置元が無い / 62 MD5 が期待値と違う / 63 配置先が本番 home と重なる
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"          # .../out/Strata/scripts
REPO="$(cd "$HERE/.." && pwd)"                               # .../out/Strata
WORK="$(cd "$REPO/../.." && pwd)"                            # .../codex_debug（tools/ が logs/tmp を解く基準）

PROD_ROOT="${PROD_ROOT:-/run/media/utamaru/SSD-PUTU3C/strata-tp}"
GROW_DIR="${GROW_DIR:-$PROD_ROOT/Strata-grow}"
STATE_DIR="${STATE_DIR:-$PROD_ROOT/grow_state_8010}"
CLASSIC_DIR="${CLASSIC_DIR:-$PROD_ROOT/Strata}"

BIN_SRC="${BIN_SRC:-$WORK/logs/tmp/gatec_step1/stage_strata/engine/strata-split-2-sm75}"
BIN_MD5="${BIN_MD5:-851946bd55599dfc41fe8256a2d81256}"   # logs/tmp/s8z_gen_m2bugfix_gateB.txt（Step 8z 汎用化 M2-bugfix の host 側だけ。SASS は 0 行差分）
VOCAB_SRC="${VOCAB_SRC:-$REPO/engine/draft_vocab_en.bin}"
VOCAB_MD5="${VOCAB_MD5:-f674c9341b56f3f8c495f67daac6fd7c}"

DRY=0
usage() { sed -n '1,/^set -euo pipefail$/p' "$0"; }
while [ $# -gt 0 ]; do
    case "$1" in
        --dry-run)   DRY=1; shift ;;
        --dest)      GROW_DIR="${2:?--dest: ディレクトリ}"; shift 2 ;;
        --state)     STATE_DIR="${2:?--state: ディレクトリ}"; shift 2 ;;
        --prod-root) PROD_ROOT="${2:?--prod-root: ディレクトリ}"; shift 2 ;;
        --bin-src)   BIN_SRC="${2:?--bin-src: ファイル}"; shift 2 ;;
        --bin-md5)   BIN_MD5="${2:?--bin-md5: MD5}"; shift 2 ;;
        --vocab-src) VOCAB_SRC="${2:?--vocab-src: ファイル}"; shift 2 ;;
        --vocab-md5) VOCAB_MD5="${2:?--vocab-md5: MD5}"; shift 2 ;;
        -h|--help)   usage; exit 0 ;;
        *) echo "deploy_prod_8010_grow.sh: 知らない引数: $1" >&2; exit 64 ;;
    esac
done

say() { printf '[deploy8010grow] %s\n' "$*"; }
die() { printf 'deploy_prod_8010_grow.sh: %s\n' "$*" >&2; exit "${2:-1}"; }

md5_of() { [ -f "$1" ] && md5sum "$1" 2>/dev/null | awk '{print $1}' || printf ''; }
inside() { case "$1" in "$2"/*) return 0 ;; *) return 1 ;; esac; }

# ---------------------------------------------------------------- 1) 配置元の検分（読み取りだけ）
[ -f "$BIN_SRC" ]  || die "stage バイナリがありません: $BIN_SRC" 60
[ -f "$VOCAB_SRC" ] || die "draft_vocab_en.bin がありません: $VOCAB_SRC" 60
[ -d "$REPO/terminal" ] && [ -d "$REPO/tools" ] || die "リポジトリツリーが解けません: $REPO" 60

BIN_HAVE="$(md5_of "$BIN_SRC")"
VOCAB_HAVE="$(md5_of "$VOCAB_SRC")"
[ "$BIN_HAVE" = "$BIN_MD5" ] || die "stage バイナリの MD5 が期待値と違います: $BIN_HAVE（期待 $BIN_MD5）/ 元: $BIN_SRC" 62
[ "$VOCAB_HAVE" = "$VOCAB_MD5" ] || die "draft_vocab_en.bin の MD5 が期待値と違います: $VOCAB_HAVE（期待 $VOCAB_MD5）" 62

# 配置先が本番 home の中（または同じ）なら、そもそも別ルートにならない。
inside "$GROW_DIR" "$CLASSIC_DIR" && die "配置先 $GROW_DIR が本番 home $CLASSIC_DIR の中です" 63
[ "$GROW_DIR" = "$CLASSIC_DIR" ] && die "配置先と本番 home が同じです: $GROW_DIR" 63
# state を grow の中へ入れるのも、別の箱へ分けるのもどちらでもよい（どちらも本番 home でなければ）。

say "配置元    : bin=$BIN_SRC"
say "            ($BIN_HAVE / ${BIN_MD5})  vocab=$VOCAB_SRC ($VOCAB_HAVE)"
say "配置先    : grow=$GROW_DIR  state=$STATE_DIR"
say "本番 home : $CLASSIC_DIR（読むだけ）"

# ---------------------------------------------------------------- 2) 計画表示（dry-run はここで終わる：どこにも書かない）
if [ "$DRY" = 0 ]; then
    mkdir -p "$GROW_DIR/engine" \
             "$STATE_DIR/live/tap" "$STATE_DIR/live/base" "$STATE_DIR/live/adopted"
fi
say "作る dir  : $GROW_DIR/engine, $STATE_DIR/live/{tap,base,adopted}"
say "置く file : engine/strata-split-2-sm75 (実体), engine/draft_vocab_en.bin (実体), engine/strata-split-2 -> strata-split-2-sm75"
say "複製 tree : terminal/ scripts/ tools/（terminal/engine・logs・tmp・__pycache__・.pytest_cache・tmpl* を除く）"
if [ -s "$STATE_DIR/live/fold_source_boot.txt" ] || [ -f "$STATE_DIR/live/fold_source_boot.txt" ]; then
    say "台帳      : $STATE_DIR/live/fold_source_boot.txt は既にあるので触らない"
else
    say "台帳      : $STATE_DIR/live/fold_source_boot.txt（空＝母艦）を新規に作る"
fi
for keep in "$STATE_DIR/state.json" "$STATE_DIR/live/adopted"; do
    [ -e "$keep" ] && say "温存      : $keep は既存（このスクリプトは消しません）"
done
[ -x "$GROW_DIR/engine/strata-split-2-sm75" ] && say "上書き    : $GROW_DIR/engine/strata-split-2-sm75（実体コピーで更新）"

if [ "$DRY" = 1 ]; then
    say "DRY-RUN: 書いていません（mkdir・コピー・symlink・本番 $CLASSIC_DIR への書き込みすべて 0 回）"
    exit 0
fi

# ---------------------------------------------------------------- 3) 本番非接触の証（配置前の指紋）
# 目印は自分の state dir の中へ置く（/tmp だと、rm が止まる環境で 0 バイトの残骸を置き忘れる）。
# 同じ名前で上書きするので残骸は増えず、それでも消えなければ state dir の方が気づける場所にある。
MARK="$STATE_DIR/.deploy_marker.$$"
: > "$MARK" 2>/dev/null || MARK="$(mktemp "${TMPDIR:-/tmp}/deploy8010grow.XXXXXX")"
trap 'rm -f "$MARK" 2>/dev/null || true' EXIT
CLASSIC_MD5_BEFORE="$(md5_of "$CLASSIC_DIR/engine/strata-split-2-sm75")"

# ---------------------------------------------------------------- 4) 配置（すべて実体コピー）
install -m 755 "$BIN_SRC" "$GROW_DIR/engine/strata-split-2-sm75"
install -m 644 "$VOCAB_SRC" "$GROW_DIR/engine/draft_vocab_en.bin"
ln -sfn strata-split-2-sm75 "$GROW_DIR/engine/strata-split-2"

copy_tree() {   # 木を 1 本コピーする。ビルド残骸・ログ・テスト残骸は載せない。
    local src="$1" dst="$2" name
    name="$(basename "$src")"
    mkdir -p "$dst/$name"
    tar -cf - -C "$src" \
        --exclude='./engine' --exclude='./logs' --exclude='./tmp' \
        --exclude='__pycache__' --exclude='.pytest_cache' --exclude='*.pyc' \
        --exclude='./tmpl*' --exclude='./strata-tp.run.json*' --exclude='./strata-tp.log' \
        . | tar -xf - -C "$dst/$name"
    say "複製完了  : $name -> $dst/$name"
}
copy_tree "$REPO/terminal" "$GROW_DIR"
copy_tree "$REPO/scripts"  "$GROW_DIR"
copy_tree "$REPO/tools"    "$GROW_DIR"

# 空台帳（母艦）。既にあるなら触らない - 採用済みの運用で boot を書き換えると rollback の基準が動く。
[ -f "$STATE_DIR/live/fold_source_boot.txt" ] || : > "$STATE_DIR/live/fold_source_boot.txt"
[ -d "$STATE_DIR/live/tap" ] && [ -d "$STATE_DIR/live/base" ] && [ -d "$STATE_DIR/live/adopted" ] || {
    say "警告      : live/{tap,base,adopted} のいずれかが作れていません"; exit 1; }

# ---------------------------------------------------------------- 5) 配置後の検分（書き込み先に置いたものが本物か）
[ "$(md5_of "$GROW_DIR/engine/strata-split-2-sm75")" = "$BIN_MD5" ] || die "配置したバイナリの MD5 が違います" 62
[ "$(md5_of "$GROW_DIR/engine/draft_vocab_en.bin")" = "$VOCAB_MD5" ] || die "配置した draft_vocab_en.bin の MD5 が違います" 62
[ -L "$GROW_DIR/engine/strata-split-2" ] || die "engine/strata-split-2 の symlink がありません" 1
[ -f "$GROW_DIR/terminal/serve/server.py" ] || die "terminal/serve/server.py が配置されていません（launcher は $GROW_DIR/terminal/serve/server.py を起動します）" 1
[ -f "$GROW_DIR/tools/l8b2_online_idle.py" ] || die "tools/ が配置されていません" 1
test "$(readlink "$GROW_DIR/engine/strata-split-2")" = "strata-split-2-sm75"

# 本番 home が生きたか: 配置中に 1 つでも作成・更新されていたら fail-closed。
# （pipefail 下で find の 1 をそのまま拾うと、本番 home が無い新規環境で静かに落ちる。dir 検査と || true で守る。）
TOUCHED=""
if [ -d "$CLASSIC_DIR" ]; then
    TOUCHED="$(find "$CLASSIC_DIR" -newer "$MARK" 2>/dev/null | head -20 || true)"
fi
rm -f "$MARK" 2>/dev/null || true
if [ -n "$TOUCHED" ]; then
    printf '%s\n' "$TOUCHED" >&2
    die "配置中に本番 home $CLASSIC_DIR 配下が生きました（上の path）。本番非接触の約束と違います" 1
fi
[ "$(md5_of "$CLASSIC_DIR/engine/strata-split-2-sm75")" = "$CLASSIC_MD5_BEFORE" ] || \
    die "本番バイナリの MD5 が配置中に変化しました（before=$CLASSIC_MD5_BEFORE）" 1
if [ -d "$CLASSIC_DIR" ]; then
    say "本番非接触: $CLASSIC_DIR は 0 path も生かず、バイナリ MD5 ${CLASSIC_MD5_BEFORE:-（読み取れず）} のまま"
else
    say "本番非接触: $CLASSIC_DIR はまだ無い新規環境です（本番 home を作らずに grow だけ置きました）"
fi

# ---------------------------------------------------------------- 6) 受領証
{
    printf '{\n'
    printf ' "step": "8b-7.deploy_grow",\n'
    printf ' "grown_at": "%s",\n' "$(date '+%Y-%m-%dT%H:%M:%S')"
    printf ' "grow_dir": "%s",\n' "$GROW_DIR"
    printf ' "state_dir": "%s",\n' "$STATE_DIR"
    printf ' "bin_src": "%s",\n' "$BIN_SRC"
    printf ' "bin_md5": "%s",\n' "$BIN_MD5"
    printf ' "vocab_src": "%s",\n' "$VOCAB_SRC"
    printf ' "vocab_md5": "%s",\n' "$VOCAB_MD5"
    printf ' "classic_dir": "%s",\n' "$CLASSIC_DIR"
    printf ' "classic_bin_md5": "%s",\n' "$CLASSIC_MD5_BEFORE"
    printf ' "boot_ledger": "%s",\n' "$STATE_DIR/live/fold_source_boot.txt"
    printf ' "git_head": "%s"\n' "$(git -C "$REPO" rev-parse HEAD 2>/dev/null || true)"
    printf '}\n'
} > "$STATE_DIR/deploy.json"
say "配置完了  : $GROW_DIR / 受領証 -> $STATE_DIR/deploy.json"
say "次の 1 発 : out/Strata/scripts/prod_8010_ctl.sh start zeroboot-grow"
