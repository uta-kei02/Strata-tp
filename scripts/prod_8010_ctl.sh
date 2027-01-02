#!/usr/bin/env bash
# out/Strata/scripts/prod_8010_ctl.sh - 本番 8010 を 2 つのルートで起こし、いつでも切り替え、いつでも 1 ms で差分だけ戻す。
#
#   ./out/Strata/scripts/prod_8010_ctl.sh status                       # 保存ルート・稼働状況・台帳・採用世代を一括表示
#   ./out/Strata/scripts/prod_8010_ctl.sh start                        # 既定ルート（zeroboot-grow）で起動
#   ./out/Strata/scripts/prod_8010_ctl.sh start classic --no-loop      # 旧・Qwen 全モデル展開型を、差分なしで起動
#   ./out/Strata/scripts/prod_8010_ctl.sh switch classic               # stop -> classic start（即戻し。サーバを差し替える）
#   ./out/Strata/scripts/prod_8010_ctl.sh rollback-delta gen_0001      # 8010 を止めず、載った差分だけ 1 ms で差し替える
#   ./out/Strata/scripts/prod_8010_ctl.sh loop start|stop|status|once  # 8010 を止めず、成長ループだけ制御する
#   ... --dry-run を付けると実行予定の env と引数だけ印刷し、ポートにもファイルにも触れない
#
#   ルート:
#     zeroboot-grow（既定）  strata-tp/Strata-grow に置いた stage バイナリ（MD5 5eeee89e...）で、ゼロブート + 差分成長。
#                            FNX_ZERO_BOOT / FNX_ZB_* / FNX_PF_DELTA_* / FNX_TAP_* / L8B2_OUT / ZB128_* を立て、
#                            直前に採用した世代の台帳があればそれを FNX_PF_DELTA_FOLD_SRC へ自動で引き継ぐ。
#     classic               既存の out/run_strata_prod_8010.sh を無改変で使い、上記ノブをすべて env -u して落とす。
#                            本番 home は strata-tp/Strata、conf は strata_tp.prod.conf のまま（このスクリプトは conf を書かない）。
#   選択ルートは strata-tp/prod_8010.route に保存する。switch は zeroboot-grow の起動 / ヘルスチェックに失敗すると、
#   既定で classic へ自動フォールバックして 8010 を復旧させる（--no-auto-fallback で止められる）。
#
#   安全:
#     * set -euo pipefail。pkill は使わない - PID ファイルが指す PGID と、ポート 8010 の所有者（コマンドライン照合付き）だけを止める。
#     * CUDA_LAUNCH_BLOCKING は起動前に拒否し、子の環境からも必ず消す（TP が ncclCommInitAll 付近でハングする実事故）。
#     * 成長ループは 8010 を止める前に必ず止める（ループがサイクルの最中にサーバを失うと、載った差分を憶えられない）。start は空いたポートにだけ効く - 8010 が埋まっていれば所有者 PID を名指しして rc=64 で拒否する（已在るルートが /health 200 を返し続けるので、放置すると自分の成功でないものを自分の成功に数えて route だけ書き換わる。切り替えは switch、停止は stop）。
#   成長ループの既定は 10 分連続で無操作（--idle-settle-s 600）で蒸留を始め、1 サイクル 30 分（--max-cycle-s 1800）で
#   窓境界から自発的にスロットを返す。実測ノブは、環境変数で名前を渡したときだけ zeroboot-grow の起動環境へ立てる
#   （未設定ならエンジンの既定のまま。classic では必ず env -u で消える）:
#     ZB_SWAP_FLOOR_MIB -> FNX_ZB_SWAP_FLOOR_MIB     （grow でも未設定。-1 は SWAP 節を止め、数値は絶対レベル判定へ戻る）
#     ZB_HYDRATE_ROWS   -> FNX_ZERO_BOOT_HYDRATE_ROWS（grow 既定 1024 席 / quiet boundary。エンジン既定は 64、sfnx.cpp:1396）
#     L3_CAP_MIB        -> FNX_L3_CAP_MIB            （grow 既定 auto = fnx::mem::plan() の解（tp_opt.hpp の統一
#                                                       プランナが、実効 ceiling から self_nonreclaimable とページ
#                                                       キャッシュ余白 kPlanCacheKeepGiB=10.5 を引いて残った額を
#                                                       l3_auto / ncard へ配る）。B-1 後の 8192 MiB / 1 カードという固定値は
#                                                       56 GiB 枠の実測専用で、大容量機では枠を持て余し省 RAM 機では
#                                                       起動ガードに弾かれた（実測 13 MiB 単位バグは
#                                                       logs/tmp/s8z_gen_m2bugfix_gateS.txt）。auto / 整数、不正値 rc=66。
#                                                       実既定の代入行は :551、数値撤退は L3_CAP_MIB=8192 / =4096）
#     L2_DYN_FILE       -> FNX_L2_DYN_FILE           （grow でも未設定 = エンジン既定 1。0 にすると Step 2A のファイル昇格だけ止まる）
#     L2_DYN_FILE_N     -> FNX_L2_DYN_FILE_N         （grow 既定 256 行 / 1 回。エンジン既定は 16 行。64 pairs の swap 実測 p50
#                                                       7.7 ms なので 4 倍でも境界停止は約 31 ms、需要への追従を 4 倍化する）
#     L2_DYN_N          -> FNX_L2_DYN_N              （grow 既定 256 pairs / 1 回。エンジン既定は 64 pairs（l2_offload.hpp:75-79）。
#                                                       FILE_N を 256 に上げても swap が「64 pairs」で止まり続けた実測がこれ
#                                                       （logs/tmp/s8z_b1bd1_bench.log:72 他、PLAN には FNX_L2_DYN_FILE_N=256 が
#                                                       载っているのに 64 pairs 止まり）。総枠が FILE_N を食う側なので、両方を
#                                                       256 に揃えて初めて 256 行が動く。64 pairs の実測 p50 7.4-8.5 ms なので
#                                                       4 倍でも境界停止は約 31-34 ms = round 単価と同オーダー）
#                                                       注意（2026-12-31 実測）: このノブは環境変数だけでは本番へ届かない。
#                                                       out/run_strata_tp.sh は env（:167）→ strata_tp.prod.conf（:388 が
#                                                       conf の `L2_DYN_N = 64`（:99）で env を上書き）→ CLI 引数
#                                                       （:472）の順で値を決めるため、FNX_L2_DYN_N=256 を渡しても 64 に
#                                                       戻された。conf には触れないので、grow 起動では start_grow() が
#                                                       --l2-dyn-n で同じ値を CLI からも渡す。明示空のときは CLI も
#                                                       env も送らず、conf / エンジン既定へ従う。
#   Step 8z B-1 / B-4 で増えたノブと同じ流儀で、内訳測定用も名前を渡したときだけ載せる（未設定 = エンジン既定不変）:
#     ZB_PF_DIRECT      -> FNX_ZB_PF_DIRECT          （grow でも未設定 = エンジン既定 1。0 で Prefill を従来の cold pool 経由へ即戻し）
#     L3_FAST_PIN       -> FNX_L3_FAST_PIN           （grow でも未設定 = エンジン既定 1。0 で l3_pool の lock-free pin /
#                                                       lock-free keep=false を止め、毎参考の clock read-modify-write と
#                                                       毎返却の mutex 取得へ戻す（B-1b / D-1 の撤退ノブ）
#     L2_INIT_HOT       -> FNX_L2_INIT_HOT           （grow でも未設定 = エンジン既定 1。0 で idle refill を plain seat 順へ戻す）
#     L2_DYN_WARMUP     -> FNX_L2_DYN_WARMUP         （grow でも未設定 = エンジン既定 1。0 で初回ウォーム窓を閉じて MIN_PICKS のまま）
#     PF_ROWS           -> FNX_PF_ROWS               （grow でも未設定。エンジン既定は 1,024 行 / 2 chunk、engine.cu:321-322 が自動選定を上書き中。
#                                                       16 の倍数で 16..8192 で無い値は engine が起動時に throw する）
#     L3_CHUNK_MIB      -> FNX_L3_CHUNK_MIB          （grow でも未設定 = エンジン既定 64 MiB / chunk。l3_pool.hpp:234 の床ジャスト判定を左右する）
#     PF_TIMING         -> FNX_PF_TIMING             （1 で pass 末に Prefill 内訳。grow 既定 off）
#     LOAD_TRACE        -> FNX_LOAD_TRACE            （1 で起動・cold 行切断の計測。grow 既定 off）
#     PF_PASS           -> FNX_PF_PASS               （grow 既定 4。cold 行の段 read を 1 pass に束ねる数で、実測が
#                                                       long-A 38.18 -> 29.59 s / long-B 30.20 -> 25.82 s（Prefill 22.88 s =
#                                                       1.05 s / 1024 new tok）と -16〜25% 速く、2080 Ti 空き 736 / 754 MiB・
#                                                       5070 空き 1,565 MiB で OOM なし（logs/tmp/s8z_b1bd1_bench.log の pass2 と
#                                                       pass4 を同長で比較）。未設定ならラッパ既定 2（run_strata_tp.sh:319）。
#                                                       engine は 1..8 以外を throw する（prefill.cu:1147）ので範囲ごとここで絞る）
#     L2_GIB            -> FNX_L2_GIB                （grow でも未設定 = ラッパ既定 8.0（run_strata_tp.sh:130）。5070 アレーナの
#                                                       上限 GiB で小数可（l2_offload.cu:2275/:2438 の env_num）。C++ 側は読めない値
#                                                       で例外を投げ 5070 ティアその物が消える（同 :2450-2452 の "l2: card off"）
#                                                       ので、数と範囲だけ通す）
#     L2_PF_MIN_ROWS    -> FNX_L2_PF_MIN_ROWS        （grow 既定 auto。5070 ストリームは routing を追わず slot を流すため、
#                                                       短文 pass は自分の取り分を稼げないまま 19 GiB を通す（実測:
#                                                       69 tok の pass 5 で slot fills 6,200.3 ms / 7,368 行に対して card
#                                                       側の切断は 3,528.0 ms / 3,084 行 = 92% が無駄。logs/tmp/
#                                                       s8z_tier1_ple_oculink_probe.txt:14 / :19）。auto はしきい値を
#                                                       NEXP / TOPK / 実測 p_cold から決める（l2_pf_min_rows.hpp §3.2）で、
#                                                       0 = 無効（従来の MAXT 下限のみ）、正整数 = 手動固定。エンジン側は
#                                                       classic（FNX_ZERO_BOOT=0）では auto にしないので既定でも 1 バイト
#                                                       も変わらない。auto / -1 / 0..8192 以外（rc=66）
#     ZB_FILL_SCRATCH   -> FNX_ZB_FILL_SCRATCH      （grow 既定 1（汎用化 M2・対策 A）。cold 行を l3_pool 経由でなく
#                                                       card 専用の pinned fill scratch へ直接切るスイッチ。0 = その場で
#                                                       従来（pool の ensure 路）へ撤退。engine 側は zero boot のときだけ
#                                                       読む（engine.cu の zb_fill_scratch_on）ので classic は無影響）
#     ZB_FILL_SCRATCH_MIB -> FNX_ZB_FILL_SCRATCH_MIB（grow 既定 auto = 実効 ceiling から fnx::fill::scratch_mib_auto()
#                                                       が決める（56 GiB で 128 MiB・1 GiB 上限・行サイズはカード実値）。
#                                                       auto / 16..1024、それ以外（rc=66）
#     MLOCK_MAX_GIB     -> STRATA_TP_MLOCK_MAX_GIB  （grow 既定 auto。ラッパが RLIMIT_MEMLOCK として与える上限だけで、
#                                                       auto は fnx::mem::plan の形（ceiling - pool 15% 上限 24 GiB -
#                                                       anon 4% - 余裕 4 GiB）から bash が決める。実際にロックする量は
#                                                       memlock.hpp:144-157 が RLIMIT と MemAvailable から決めるので、
#                                                       上限を大きくしても枠より多くはロックしない（本機 41 GiB 上限に
#                                                       実ロック 27.14 GiB）。MLOCK_MAX_GIB="" はラッパ既定 8 へ戻る）
#     MEM_SWAP_MAX      -> STRATA_TP_MEM_SWAP_MAX    （grow 既定 auto = max(16, ceiling/2) を SwapTotal まで。実測の
#                                                       8 GiB 枠は 1 マシンの推定で、probe では swap.current 7.85〜10.65
#                                                       GiB がその枠に張り付いた（logs/tmp/
#                                                       s8z_tier1_ple_oculink_probe.txt）。0 = swap 不可（ラッパ既定の
#                                                       逃げ口を閉じる意味はそのままだから、明示 0 だけを尊重する））
#     CPU_PCT           -> STRATA_TP_CPU_PCT        （grow 既定 auto = allowed CPUs から OS 2 本と card あたり 1 本の
#                                                       manager を空けた値（50..95 へ clamp、run_strata_tp.sh §5.2）。
#                                                       実測アンカーは 75%（allowed 26.67 の 20 本）で wait_l3 が
#                                                       6.14 -> 2.31 ms（logs/tmp/s8z_tier1_bench.txt）。A/B は 75/85/95。
#                                                       数値を渡せば auto を完全に無視する）
#     L2_DEFER_CONTRACT -> FNX_L2_DEFER_CONTRACT     （grow 既定 1。tier の予約を「確保した瞬間」ではなく「稼働中
#                                                       ずっと」の約束にする 2 段契約（src/l2_defer.hpp）。1 にすると
#                                                       arena とその stream slot の envelope から、tier が AFTER に自分で
#                                                       買う分（差分 fold / run table・expert maps / decode 窓 / probe /
#                                                       runtime margin）を先に控除し、1 prompt chunk の行バッファは
#                                                       l2_pf.cu の TierRoom が床を割らないよう bounded にする。
#                                                       0 = 即従来（envelope は budget と同一・ログ 2 行も出ない）。
#                                                       classic は contract_on() が false なのでこの節を通らなくても
#                                                       1 バイトも変わらない）
#     L2_DEFER_MARGIN_GIB -> FNX_L2_DEFER_MARGIN_GIB  （grow 既定 auto = clamp(max(0.20, 2% card), 0.20, 0.75)。
#                                                       cublasLt の handle と algorithm cache、graph pool など、
#                                                       「エンジンの計算が始まった後」に伸びる分の実測余白。
#                                                       5070 で 481 MiB あった後続確保のうち名前の付いた部分以外を
#                                                       この枠が受け持つ（logs/tmp/s8z_gen_m3_systest_report.md §6-2）。
#                                                       auto / 0..8 の小数、それ以外 rc=66）
#     L3_COW_MIB        -> FNX_L3_COW_MIB             （grow でも未設定 = 0 = 無効。Phase O2 の L3 CoW オーバーレイが
#                                                       pinned へ置ける上限 MiB（src/l3_cow.hpp、上限 65,536 MiB）。
#                                                       0 は「テーブルを作らない」で、確保 0 B・供給経路は原本 GGUF のまま
#                                                       = 1 バイトも従来と変わらず、POST /v1/l3/cow は unavailable を返す。
#                                                       数値は ceiling であって予約ではない（載せた行だけが used に数えられ、
#                                                       fnx::mem::plan() は使った分だけを L3_CAP_MIB=auto から引く:
#                                                       tp_opt.hpp::note_cow_reserve）。auto という一語は意味を持たせず、
#                                                       0 / 0..65536 の整数以外は rc=66。実機 8010 ではまだ 0 のまま
#                                                       （未検証）で、書き換わるのは quiet 窓 = l2_naturalize.hpp::may_write
#                                                       が成立した静止点だけ）
#   C++ 側は読めない値を黙って既定へ戻す（env_int）か例外でティアを閉じる（env_num）ので、数で無い値はここで rc=66 ではねる。
#   終了コード: 0 ok / 1 起動・検診の失敗 / 60 ラッパが無い / 62 grow 配置が未検証 / 64 知らない引数・start でポートが已在る / 66 実測ノブ（ZB_SWAP_FLOOR_MIB など）が数値・範囲で無い
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"          # .../out/Strata/scripts
REPO="$(cd "$HERE/.." && pwd)"                               # .../out/Strata
WORK="$(cd "$REPO/../.." && pwd)"                            # .../codex_debug

PROD_DIR="${PROD_DIR:-${PROD_ROOT:-/run/media/utamaru/SSD-PUTU3C/strata-tp}}"
ROUTE_FILE="${ROUTE_FILE:-$PROD_DIR/prod_8010.route}"
GROW_DIR="${GROW_DIR:-$PROD_DIR/Strata-grow}"
STATE_DIR="${STATE_DIR:-$PROD_DIR/grow_state_8010}"
CLASSIC_HOME="${CLASSIC_HOME:-$PROD_DIR/Strata}"
CLASSIC_CONF="${CLASSIC_CONF:-$PROD_DIR/strata_tp.prod.conf}"
PROD_PORT="${PROD_PORT:-8010}"

LAUNCHER="$WORK/out/run_strata_tp.sh"                        # grow はこれを常駐起動する
PROD_LAUNCHER="$WORK/out/run_strata_prod_8010.sh"            # classic はこれ自体が --daemon を持つ
PROD_PID="$WORK/out/logs/prod_8010.pid"                      # classic が残す pidfile
GROW_PID="$STATE_DIR/prod_8010_grow.pid"                     # grow の launcher PGID の親 pid
LOOP_PID="$STATE_DIR/loop.pid"                               # 成長ループの pid
GROW_LOG="${GROW_LOG:-$STATE_DIR/grow_8010.log}"
LOOP_LOG="${LOOP_LOG:-$STATE_DIR/grow_loop.log}"
TOOLS="$REPO/tools"
PY="${STRATA_TP_PYTHON:-/run/media/utamaru/SSD-PUTU3C/strata_env/venv/bin/python3}"

GROW_BIN_MD5="${GROW_BIN_MD5:-019853e0f2928d32675a90a6eb3d7623}"  # logs/tmp/s8z_o2b_gateB.txt（Step 8z Phase O2-b の host 側だけ。SASS は 0 行差分）
GROW_SEATS="${GROW_SEATS:-24:370,40:449,27:311,44:402,3:78,15:494}" # logs/tmp/s8b18_loop/live/engine_online.log で実発火
GROW_RANK="${GROW_RANK:-1}"
# FNX_ZB_SWAP_FLOOR_MIB の C++ 既定は Step 2A-1 で「増分判定」になった（zero_boot.hpp:478-530 の parse_swap_gate:
# 未設定なら floor 0 ＋ VmSwap 増分、数値を名乗れば絶対レベル、負ならこの半分は発火しない）。ROOM 床は別ノブの
# FNX_ZB_DRAIN_FLOOR_MIB（既定 4,096 MiB）が MemAvailable と cgroup 空き の狭い方を見て決める。
ZERO_BOOT_SWAP_DEFAULT=0                                       # parse_swap_gate が未設定で返す floor（0）
ZERO_BOOT_ROOM_FLOOR_MIB=4096                                  # FNX_ZB_DRAIN_FLOOR_MIB の既定（ROOM 床）
GROW_ROWS="${GROW_ROWS:-256}"
GROW_TAP_CAP="${GROW_TAP_CAP:-2048}"
GROW_FOLD_MIB="${GROW_FOLD_MIB:-256}"                       # 6 rank 項を収容する上限（delta_fold.hpp:126 の clamp）
GROW_FREE_MIB_FLOOR="${GROW_FREE_MIB_FLOOR:-1536}"
GROW_HEALTH_WAIT_S="${GROW_HEALTH_WAIT_S:-900}"
GROW_STOP_WAIT_S="${GROW_STOP_WAIT_S:-90}"
GROW_PORT_WAIT_S="${GROW_PORT_WAIT_S:-20}"      # ポートが空くまで 2 段で待つ秒数（テストは短くできる）
LOOP_POLL_S="${LOOP_POLL_S:-60}"
LOOP_BASE_COOLDOWN_S="${LOOP_BASE_COOLDOWN_S:-1800}"
LOOP_MAX_COOLDOWN_S="${LOOP_MAX_COOLDOWN_S:-21600}"
LOOP_IDLE_SETTLE_S="${LOOP_IDLE_SETTLE_S:-600}"  # 10 分ずっと無操作の状態が続いたときだけ蒸留を始める
LOOP_MAX_CYCLE_S="${LOOP_MAX_CYCLE_S:-1800}"     # 1 サイクル 30 分を超えたら窓境界で自発的にスロットを返す
LOOP_MIN_GAIN="${LOOP_MIN_GAIN:-0.08}"
LOOP_MAX_ERRORS="${LOOP_MAX_ERRORS:-3}"
LOOP_KEEP_GENS="${LOOP_KEEP_GENS:-3}"
CODING_SET="${CODING_SET:-$TOOLS/l8_bench_online_exp.jsonl}"
EVAL_SET="${EVAL_SET:-$TOOLS/l8_bench_online_heldout.jsonl}"

# classic へ切り替えるとき落とすノブ。1 つでも残ると「その値を知らない本番」が起動しない（run_strata_prod_8010.sh:34-38 の実事故と同じ理屈）。
GROW_KNOBS=(FNX_ZERO_BOOT FNX_ZERO_BOOT_HYDRATE FNX_ZERO_BOOT_HYDRATE_ROWS FNX_ZB_CUT_PARALLEL
            FNX_ZB_LOOKAHEAD FNX_ZB_CLUSTER_MIN_ROWS
            FNX_ZB_BANK_COOL FNX_ZB_SWAP_FLOOR_MIB FNX_L3_CAP_MIB FNX_ZB_PF_DIRECT FNX_L3_FAST_PIN
            FNX_L2_DYN_FILE FNX_L2_DYN_FILE_N FNX_L2_DYN_N FNX_L2_INIT_HOT FNX_L2_DYN_WARMUP
            FNX_L2_DYN_WARMUP_LOOKS
            FNX_PF_DELTA_SWAP FNX_PF_DELTA_FOLD FNX_PF_DELTA_FOLD_SEAT FNX_PF_DELTA_FOLD_DEC
            FNX_PF_DELTA_FOLD_MIB FNX_PF_DELTA_FOLD_SRC
            FNX_TAP_SPEC FNX_TAP_OUT FNX_TAP_MAX_SAMPLES
            FNX_L4_CATALOG FNX_L4_CATALOG_RELOAD FNX_L4_CATALOG_RELOAD_ALLOW_LIST
            L8B2_OUT ZB128_L8_OUT ZB128_HDD ZB128_BANK_SPLIT ZB128_L7_ADOPT
            FNX_PF_TIMING FNX_PF_ROWS FNX_LOAD_TRACE FNX_L3_CHUNK_MIB FNX_PF_PASS FNX_L2_GIB
            # 汎用化 M3（レビュー前ドラフト）: 4 本柱のうち l3_pool 両端・5070 reserve・L2 動的入替保護の名前。
            # grow 専用なのでここへ載せる = switch classic と自動フォールバックの両方で必ず env -u される。
            FNX_ZB_PF_SEED FNX_L3_DROP_PROMOTED FNX_L2_DYN_SHAPE FNX_L2_DYN_MIN_GAIN_PT
            FNX_L2_DYN_SHAPE_REF_TOKENS FNX_L2_EXTERNAL_RESERVE_GIB FNX_L2_RESERVE_GIB
            FNX_L2_DEFER_CONTRACT FNX_L2_DEFER_MARGIN_GIB
            # Phase O1（オンライン蒸留 1 段目）: clean レーン先行と非 park 空席リフィル。既定は fnx::zero_boot と同一
            # なので grow 専用。運用者が shell へ置いたままフォールバックすると classic が「classic が知らない
            # ゼロブートの約束」で走るため、名前ごと消す（FNX_L2_BANK_MIB 自体は classic も読むので据え置き）。
            FNX_L2_BANK_CLEAN_FIRST FNX_L2_SEAT_FILL FNX_L2_BANK_SEAT_FILL_ROWS FNX_L2_BANK_SEAT_FILL_MIB
            # Phase O2（オンライン蒸留 2 段目）: L3 CoW オーバーレイの pinned 上限。grow の専有名前なので
            # switch classic と自動フォールバックの両方で必ず env -u される（classic は fnx::cow を読まない）。
            # 既定 0 = 確保 0 B で、grow 側も既定を立てない = 未検証のまま実機へ出ない。
            FNX_L3_COW_MIB
            STRATA_SOLVER_PYTHON CUDA_LAUNCH_BLOCKING)

# classic へ渡さない物は GROW_KNOBS では足りない（2026-12-31 の Step 1 実測で、grow 起動の 11.5 s 失敗から自動
# フォールバックした 8010 が、同じ環境変数を道連れにしてもう一度落ちた: logs/tmp/
# s8z_tier1_ple_oculink_probe.txt:35 の exit=1 と :49 のフォールバック失敗）。計装ノブ（内訳を出すと Prefill が
# 暗くなる）と、ラッパ側が同名 env で読む実測値（MLOCK / SWAP / CPU 配分）まで同じ账号で消す。switch classic と
# 自動フォールバックは start_classic() の 1 本を通るので、ここが 1 箇所であれば両方に効く。
CLASSIC_STRIP=("${GROW_KNOBS[@]}"
                FNX_ZB_DRAIN FNX_ZB_DRAIN_FLOOR_MIB FNX_L2_PF_TIMING FNX_L2_PF_MIN_ROWS
                FNX_ZB_FILL_SCRATCH FNX_ZB_FILL_SCRATCH_MIB FNX_ZB_SEAT_SLACK_ROWS FNX_ZB_PF_CUT_HOST
                FNX_MLOCK_ORDER FNX_MLOCK_TOK_MIN_MIB
                FNX_DEC_PROF FNX_DEC_PROF_EVERY FNX_DEC_STATS FNX_DEC_STATS_EVERY
                STRATA_TP_MLOCK_MAX_GIB FNX_MLOCK_MAX_GIB STRATA_TP_MEM_SWAP_MAX STRATA_TP_MEM_CAP_GIB
                STRATA_TP_HOST_RAM_GIB STRATA_TP_CPU_PCT FNX_CPU_PCT STRATA_TP_L2_PF_TIMING
                STRATA_TP_DEC_PROF STRATA_TP_DEC_PROF_EVERY STRATA_TP_DEC_STATS STRATA_TP_DEC_STATS_EVERY
                # Gate S (S-2) が 3 層契約テストで検えた漏れ。grow のランチャーは conf の MEM_CAP_GIB を自分で解決して
                # FNX_RAM_LIMIT_GB / FNX_RAM_MARGIN_GIB / FNX_RAM_MIN_GIB を export する（out/run_strata_tp.sh:720 / :743）
                # が、classic のランチャーは RAM 系を一切設定しない（out/run_strata_prod_8010.sh にその名前が無い）。
                # つまりフォールバックが grow の解決値を連れて行くと、classic は conf と違う上限で起動する。大容量機で
                # auto が 112 を解いた日にそれが起こる。現行 conf は 56 / 4.0 / 6.0 で、それは engine 既定と同一の値
                # （model.cpp:2402 / :2425 / :2426）なので、strip しても本番 classic の起動は 1 バイトも変わらない。
                FNX_RAM_LIMIT_GB FNX_RAM_MARGIN_GIB FNX_RAM_MIN_GIB
                STRATA_TP_RAM_MARGIN_GIB STRATA_TP_RAM_MIN_GIB)

DRY=0
SAY_PREFIX="[ctl8010]"
say() { printf '%s %s\n' "$SAY_PREFIX" "$*"; }
die() { printf 'prod_8010_ctl.sh: %s\n' "$*" >&2; exit "${2:-1}"; }
usage() { sed -n '1,/^set -euo pipefail$/p' "$0"; }

md5_of() { [ -f "$1" ] && md5sum "$1" 2>/dev/null | awk '{print $1}' || printf ''; }
port_listening() { ss -ltnH "sport = :${1}" 2>/dev/null | grep -q .; }
port_pids() {   # 所有者 pid。ss / grep が「居ない」で 1 を返すので pipefail 用に || true で閉じる\
    ss -ltnpH "sport = :${1}" 2>/dev/null | grep -o 'pid=[0-9]*' | cut -d= -f2 | sort -u || true
}
pgid_of() { ps -o pgid= -p "$1" 2>/dev/null | tr -d ' ' | head -1; }
alive() { [ -n "${1:-}" ] && [ -d "/proc/$1" ]; }
pid_from_file() { local f="${1:-}"; [ -f "$f" ] || return 1; tr -dc '0-9' <"$f" 2>/dev/null | head -c 16; }

json_field() {   # json_field <json-text> <key> -> 値（文字列 or 数）を 1 行で。jq が無ければ venv python。
    local text="$1" key="$2"
    if [ "${CTL_USE_JQ:-1}" != "0" ] && command -v jq >/dev/null 2>&1; then
        printf '%s' "$text" | jq -r --arg k "$key" 'if . == null then "" elif .[$k] == null then "" else (.[$k]|tostring) end' 2>/dev/null || printf ''
    elif [ -x "$PY" ]; then
        printf '%s' "$text" | "$PY" -c 'import json,sys
try:
    doc = json.loads(sys.stdin.read())
except Exception:
    print(""); raise SystemExit(0)
v = doc.get(sys.argv[1], "") if isinstance(doc, dict) else ""
print("" if v is None else v)' "$key" 2>/dev/null || printf ''
    else
        printf ''
    fi
}

health_code() { curl -s -m 5 -o /dev/null -w '%{http_code}' "http://127.0.0.1:$PROD_PORT/health" 2>/dev/null || printf '000'; }
post_status() {   # post_status <path> -> JSON 1 行
    curl -s -m 20 -X POST -H 'content-type: application/json' -d '{"action":"status"}' \
        "http://127.0.0.1:$PROD_PORT$1" 2>/dev/null || printf '{}'
}
# wait_health <limit_s> [watch_pid] -> 200 なら 0。第 2 引数を渡すと、その pid が消えた時点で待打ちにする。
# 待打ち無しの待ち切りは Step 1 実測で露呈した: launcher は 11.5 s で exit=1 に死んだのに wait_health は
# GROW_HEALTH_WAIT_S の 900 s を待ち切り（logs/tmp/s8z_tier1_ple_oculink_probe.txt:35）、その 15 分あいだ 8010 は
# 止まったまま、自動フォールバックも同じ環境変数で道連れに失敗した（同 :49）。/proc から居なくなっている pid の
# 返事を health に聞いても無駄なので、健康確認の上限（limit）はそのままに、死ぬ方はすぐに返す。
wait_health() {
    local limit="$1" watch="${2:-}" t0 now code tries=0
    t0="$(date +%s)"
    while :; do
        code="$(health_code)"
        [ "$code" = "200" ] && return 0
        if [ -n "$watch" ] && ! alive "$watch"; then
            say "health: ${code} / 起動した pid=$watch はもう居ません（${tries} 回の検査で打ち切り）"
            return 1
        fi
        now="$(date +%s)"
        [ $((now - t0)) -ge "$limit" ] && { say "health: ${code}（${limit} s 待った）"; return 1; }
        tries=$((tries + 1))
        sleep 5
    done
}

saved_route() { [ -f "$ROUTE_FILE" ] && tr -d ' \t\n\r' <"$ROUTE_FILE" || printf ''; }
valid_route() { [ "${1:-}" = "classic" ] || [ "${1:-}" = "zeroboot-grow" ]; }
route_or_default() { local r; r="$(saved_route)"; valid_route "$r" && printf '%s' "$r" || printf 'zeroboot-grow'; }
save_route() {
    if [ "$DRY" = 1 ]; then say "PLAN: printf '%s\\n' > $ROUTE_FILE"; return 0; fi
    mkdir -p "$(dirname "$ROUTE_FILE")" && printf '%s\n' "$1" >"$ROUTE_FILE"
}

# ---------------------------------------------------------------- 停止（pkill 不使用 / PGID とポート所有者だけ）
looks_like_ours() {   # その pid が「この運用が起動したサーバ」かどうか、コマンドラインで確かめる
    local pid="$1" cmd
    [ -r "/proc/$pid/cmdline" ] || return 1
    cmd="$(tr '\0' ' ' <"/proc/$pid/cmdline" 2>/dev/null || true)"
    case "$cmd" in
        *serve/server.py*|*strata-split*|*run_strata_tp.sh*|*run_strata_prod_8010.sh*) return 0 ;;
        *) return 1 ;;
    esac
}

term_pgid() {   # term_pgid <pgid> [except_pid]
    local pgid="$1" mine="${2:-}"
    [ -n "$pgid" ] || return 0
    [ "$pgid" = "$mine" ] && return 0
    if [ "$DRY" = 1 ]; then say "PLAN: kill -TERM -$pgid"; return 0; fi
    kill -TERM -"$pgid" 2>/dev/null || true
}
kill_pgid() {
    local pgid="$1"
    [ -n "$pgid" ] || return 0
    kill -KILL -"$pgid" 2>/dev/null || true
}

stop_pidfile_process() {   # stop_pidfile_process <file> <label> -> 止めたら 0
    local f="$1" label="$2" pid pgid waited
    pid="$(pid_from_file "$f" || true)"
    if [ -z "$pid" ]; then say "$label: pidfile $f に読むべき pid が無い（起動していない）"; return 1; fi
    if ! alive "$pid"; then say "$label: pid=$pid はすでに居ない（pidfile は残骸）"; return 1; fi
    pgid="$(pgid_of "$pid" || true)"
    say "$label: pid=$pid / pgid=${pgid:-?} へ TERM"
    term_pgid "${pgid:-}" "$$"
    [ "$DRY" = 1 ] && return 0
    waited=0
    while alive "$pid" && [ "$waited" -lt "$GROW_STOP_WAIT_S" ]; do sleep 2; waited=$((waited + 2)); done
    if alive "$pid"; then
        say "$label: ${GROW_STOP_WAIT_S} s 生き残ったので KILL"
        kill_pgid "${pgid:-}"
        waited=0
        while alive "$pid" && [ "$waited" -lt 20 ]; do sleep 1; waited=$((waited + 1)); done
    fi
    if alive "$pid"; then say "$label: pid=$pid が止まりません"; return 1; fi
    say "$label: 停止確認"
    return 0
}

stop_loop() {
    local pid
    pid="$(pid_from_file "$LOOP_PID" || true)"
    if [ -z "$pid" ] || ! alive "$pid"; then say "loop: 稼働していません"; return 0; fi
    stop_pidfile_process "$LOOP_PID" "loop" || true
    [ "$DRY" = 1 ] || { rm -f "$LOOP_PID" 2>/dev/null || true; }
}

stop_server() {
    local pids p stopped=0
    if [ "$DRY" = 1 ]; then
        say "PLAN: loop.pid があれば止め、次に grow / classic の pidfile、最後にポート $PROD_PORT の所有者を止めます"
        return 0
    fi
    stop_loop
    for f in "$GROW_PID" "$PROD_PID"; do
        if stop_pidfile_process "$f" "server($(basename "$f"))"; then stopped=1; fi
    done
    # pidfile が無かった・残骸だったときのため、ポートの所有者を名前で照合して止める
    if port_listening "$PROD_PORT"; then
        pids="$(port_pids "$PROD_PORT" || true)"
        for p in $pids; do
            if looks_like_ours "$p"; then
                say "port: $PROD_PORT の所有者 pid=$p（コマンドライン照合済み）を止めます"
                term_pgid "$(pgid_of "$p" || true)" "$$"
                break
            else
                say "port: $PROD_PORT の pid=$p はこの運用のコマンドラインではないので触れません"
            fi
        done
        local waited=0
        while port_listening "$PROD_PORT" && [ "$waited" -lt "$GROW_STOP_WAIT_S" ]; do sleep 2; waited=$((waited + 2)); done
        if port_listening "$PROD_PORT"; then
            say "port: まだ LISTEN 中です。コマンドラインを照合した所有者にだけ KILL を送ります"
            for p in $(port_pids "$PROD_PORT" || true); do looks_like_ours "$p" && kill_pgid "$(pgid_of "$p" || true)"; done
            waited=0
            while port_listening "$PROD_PORT" && [ "$waited" -lt "$GROW_PORT_WAIT_S" ]; do sleep 1; waited=$((waited + 1)); done
        fi
        port_listening "$PROD_PORT" && { say "port: $PROD_PORT が解放されません"; return 1; }
        stopped=1
    fi
    # rm が止まる環境でも stop は成立している（pidfile 残骸より、ポートが空いた事実が正しい）
    [ "$DRY" = 1 ] || { rm -f "$GROW_PID" 2>/dev/null || true; }
    say "stop: ポート $PROD_PORT は空きました（停止対象 $([ "$stopped" = 1 ] && echo あり || echo なし)）"
    return 0
}

# ---------------------------------------------------------------- grow の環境
active_ledger() {   # state.json の active_ledger が実在するときだけそれを返す（無ければ空 = 母艦）
    local f="$STATE_DIR/state.json" text led
    [ -f "$f" ] || return 1
    text="$(cat "$f" 2>/dev/null || printf '{}')"
    led="$(json_field "$text" active_ledger)"
    [ -n "$led" ] && [ -f "$led" ] || return 1
    printf '%s' "$led"
}

grow_fold_src() {
    local led
    if led="$(active_ledger)"; then
        printf '%s\t%s' "$led" "state.json の採用世代（active_ledger）"
    else
        printf '%s\t%s' "$STATE_DIR/live/fold_source_boot.txt" "空台帳（母艦）"
    fi
}

# 実測ノブは 1 対 1 で名前を写すだけ（運用者名前 -> engine 名前）で、未設定ならエンジンの既定に触れない。
# 数で無い値は C++ 側が黙って既定へ戻す（zero_boot.hpp:196-208 の env_int と同じ理屈）ので、typo が実測へ
# 混ざらないようここで fail-closed に拒否する。bit は 0 / 1 のスイッチ専用（2 以上の値も拒否する）。
bench_knob() {   # bench_knob <運用者名前> <engine 名前> <int|bit|num|numauto> [下限] [上限]
    local op="$1" eng="$2" mode="${3:-int}" lo="${4:-}" hi="${5:-}" raw bad
    raw="${!op-}"
    [ -n "$raw" ] || return 1
    # numauto（レビュー 4）: 小数を許したまま `auto` を通す mode。FNX_L2_RESERVE_GIB は engine 側が env_num で読む
    # 小数ノブなので、既存の autoword（整数しか通さない）へ載せると `1.5` という正当な宣言を 66 で弾く。
    # `auto` は即通し、数値は下の num 検査（10 進・範囲）へそのまま落ちる。0 は「宣言なし」の意味には使わない
    # （宣言なしは auto の一語。C++ 側 l2_reserve.hpp の三状態と同じ契約）。
    if [ "$mode" = numauto ]; then
        case "$raw" in
            auto|AUTO) GROW_ENV+=("$eng=$raw")
                       say "grow bench knob: $eng=$raw（$op で設定済み = 宣言なし、式がカードと床から決める）"
                       return 0 ;;
        esac
        mode=num
    fi
    if [ "$mode" = num ]; then
        # 小数ノブ（FNX_L2_GIB）。C++ 側は env_num で読めない値を例外にし、その例外がティアごと閉じる
        # （l2_offload.cu:2436-2452）ので、ここで 10 進の形だけ通す。符号なし = 正の量という意味。
        case "$raw" in
            *[!0-9.]*|''|.*|*.*.*) die "$op=$raw は正の数値（8 もしくは 8.5）でありません" 66 ;;
        esac
        case "$raw" in
            *.*) : ;;
            *) : ;;                                              # 整数形も数値として認める（8 = 8.0）
        esac
    else
        # auto 系（FNX_L2_PF_MIN_ROWS）: "auto" / "-1" は「エンジンがモデル実測から決める」という意味の文字列なので、
        # 数値扱いする前に通す。数値を渡したときは通常の int として下の範囲検査へ落ちる（0 = 無効、正整数 = 手動固定、
        # C++ 側は読めない値を auto へ倒して 1 行言うが、typo はここで止めるのがこの運用の流儀）。
        if [ "$mode" = auto ]; then
            case "$raw" in
                auto|AUTO|-1) GROW_ENV+=("$eng=$raw")
                              say "grow bench knob: $eng=$raw（$op で設定済み）"
                              return 0 ;;
            esac
        fi
        # 汎用化 M2 の auto 系（STRATA_TP_MLOCK_MAX_GIB / MEM_SWAP_MAX / CPU_PCT / FNX_ZB_FILL_SCRATCH_MIB）は
        # 「機械に聞く」が auto の一語だけ。-1 はラッパ側（run_strata_tp.sh:593 以降）で数値検査に落ちる無意味な
        # 形なので、ここではめずに 66 で返す（int の撤退意味は上の mode=auto 側に残してある）。
        if [ "$mode" = autoword ]; then
            case "$raw" in
                auto|AUTO) GROW_ENV+=("$eng=$raw")
                           say "grow bench knob: $eng=$raw（$op で設定済み）"
                           return 0 ;;
            esac
        fi
        case "$raw" in
            ''|*[!0-9-]*) die "$op=$raw は整数でありません" 66 ;;
        esac
        case "$raw" in
            -[0-9]*|[0-9]*) : ;;                                  # 0 以上、または符号付き整数（負は撤退の意味）
            *) die "$op=$raw は整数でありません" 66 ;;
        esac
        if [ "$mode" = bit ]; then
            case "$raw" in
                0|1) : ;;
                *) die "$op=$raw は 0 か 1 でありません" 66 ;;
            esac
        fi
    fi
    # 範囲はエンジンが throw する側（prefill.cu:1147 は 1..8 以外を起動失敗に変える）を待たず、66 で返す。
    if [ -n "$lo" ] || [ -n "$hi" ]; then
        bad="$(awk -v v="$raw" -v lo="$lo" -v hi="$hi" 'BEGIN {
            if (lo != "" && v + 0 < lo + 0) { printf "が下限 %s を下回っています", lo; exit }
            if (hi != "" && v + 0 > hi + 0) { printf "が上限 %s を超えています", hi; exit }
        }')"
        [ -z "$bad" ] || die "$op=$raw $bad" 66
    fi
    GROW_ENV+=("$eng=$raw")
    say "grow bench knob: $eng=$raw（$op で設定済み）"
    return 0
}

# 運用者は短縮名（MLOCK_MAX_GIB 等）ではなく、ラッパが読む正式名 STRATA_TP_* / FNX_* の方で先に値を渡すことがある。
# 2026-12-31 の実機 A/B がそれを実測した: STRATA_TP_MLOCK_MAX_GIB=24 / STRATA_TP_CPU_PCT=75 で起動した
# m1m2_24_6144 が、短縮名が未設定というだけで grow 既定の auto を同じ名前にもう一度載せて上書きした
# （logs/tmp/s8z_gen_m1m2_live_ab.txt の PLAN 行に MLOCK=auto / CPU_PCT=auto）。短縮名が未設定のときだけ、
# 既に環境へ在る正式名を継承して auto を出さない。短縮名を明示的に空にしたときは従来どおり非載のまま。
prefer_named() {   # prefer_named <短縮名> <launcher / engine が読む名前>
    local short="$1" eng="$2" have
    [ -z "${!short+x}" ] || return 0                          # 短縮名が在る（空も含む）-> そのままが正
    have="${!eng-}"
    [ -n "$have" ] || return 0                                # 正式名も未設定 -> 呼び出し側の既定へ
    printf -v "$short" '%s' "$have"
    defaulted+=("$short<=$eng=$have（正式名を継承）")
}

grow_env() {   # 計画にも実起動にも同じ 1 本を使う（計画と実行がズレてはいけない）
    local led why defaulted=()
    led="$(grow_fold_src | cut -f1)"; why="$(grow_fold_src | cut -f2)"
    GROW_ENV=(STRATA_TP_HOME="$GROW_DIR"
              STRATA_TP_CONF="$CLASSIC_CONF"
              STRATA_TP_RUN_JSON="$STATE_DIR/grow_8010.run.json"
              FNX_ZERO_BOOT=1 FNX_ZB_CUT_PARALLEL=1 FNX_ZB_LOOKAHEAD=1
              FNX_PF_DELTA_SWAP=1 FNX_PF_DELTA_FOLD=1 FNX_PF_DELTA_FOLD_SEAT=1 FNX_PF_DELTA_FOLD_DEC=1
              FNX_PF_DELTA_FOLD_MIB="$GROW_FOLD_MIB" FNX_PF_DELTA_FOLD_SRC="$led"
              FNX_TAP_SPEC="$GROW_SEATS" FNX_TAP_OUT="$STATE_DIR/live/tap" FNX_TAP_MAX_SAMPLES="$GROW_TAP_CAP"
              FNX_L4_CATALOG_RELOAD=1 FNX_L4_CATALOG_RELOAD_ALLOW_LIST=1
              L8B2_OUT="$STATE_DIR/live" ZB128_L8_OUT="$STATE_DIR/live/base" ZB128_HDD="$STATE_DIR/live"
              STRATA_SOLVER_PYTHON="$PY")
    say "grow fold 台帳: $led（$why）"
    # Step 1 の実測ノブ。FNX_ZB_SWAP_FLOOR_MIB は既定 0 = 「このプロセスのスワップが 1 KiB でもあれば、毎層の
    # streamed ページを返す」（engine/src/split/src/zero_boot.hpp:376 と :456-467）。2026-12-30 の grow 実走では
    # MemAvailable 28 GiB でも VmSwap 6.7 GiB が常時成立して 4,912 GiB を返し、母艦のページキャッシュを捨て続けた
    # （strata-tp/grow_state_8010/strata-tp.log、logs/tmp/s8b21_zb_perf_audit.md）。ここでは設定時のだけ追加し、
    # 数値で無いものは fail-closed で拒否する（C++ 側は読めない値を黙って既定に戻すので、typo が実測に混ざる）。
    if [ -n "${ZB_SWAP_FLOOR_MIB:-}" ]; then
        case "$ZB_SWAP_FLOOR_MIB" in
            ''|*[!0-9-]*) die "ZB_SWAP_FLOOR_MIB=$ZB_SWAP_FLOOR_MIB は整数でありません" 66 ;;
        esac
        case "$ZB_SWAP_FLOOR_MIB" in
            -[0-9]*|[0-9]*) : ;;                                  # 0 以上、または符号付き整数（負はいずれも「この半分を発火させない」）
            *) die "ZB_SWAP_FLOOR_MIB=$ZB_SWAP_FLOOR_MIB は整数でありません" 66 ;;
        esac
        GROW_ENV+=(FNX_ZB_SWAP_FLOOR_MIB="$ZB_SWAP_FLOOR_MIB")
        say "grow swap floor: FNX_ZB_SWAP_FLOOR_MIB=$ZB_SWAP_FLOOR_MIB（設定済み）"
    else
        say "grow swap floor: 未設定（C++ 既定: VmSwap 増分判定＋ROOM ${ZERO_BOOT_ROOM_FLOOR_MIB} MiB 保護）"
    fi
    # Step 2 の実測ノブ。2A が足した「原本からの昇格」と、2B が触る cold pool / idle refill の上限を、
    # 運用者が名前を渡したときだけ起動環境へ載せる（載ったものは run.json の "env" にも写る）。
    # s8b25 の実測で決まった grow 既定（full-warm 1 走で round 単価 27.66 ms、classic 26.25 ms まで 1.4 ms、空き RAM
    # 26 GiB、64 pairs のスワップ 7.4〜9.3 ms）。grow ではこの 3 つを既定で立てる - 未設定のときだけ - が、運用者が
    # 同じ名前を渡せばそれが優先し、明示的に空にすればエンジン既定へ戻る（bench_knob は空を「未設定」として 1 を返す）。
    # classic へ switch すると GROW_KNOBS（83-85 行目）がこれらを必ず env -u で消す。
    if [ -z "${ZB_HYDRATE_ROWS+x}" ]; then ZB_HYDRATE_ROWS=1024; defaulted+=(ZB_HYDRATE_ROWS=1024); fi   # エンジン既定 64 席 -> 1,024 席 / quiet boundary
    # FNX_L3_CAP_MIB: grow 既定は 8,192 MiB / 1 カード（B-1 後の実測で 4,096 が Decode に足りないことが決まった）。
    #   * Step 8z B-1（engine/src/split/src/prefill.cu の FNX_ZB_PF_DIRECT）で Prefill の cold 行は原本マッピングから
    #     stage へ直接切られるので、この pinned プールを要求するのは Decode だけになった。8,192 は「Prefill が膨らませる
    #     プールの床」として上げた値で、その需要が無くなった。
    #   * 2026-12-30 の grow 実測: CAP を 4096 -> 8192 -> 12288 と上げると `shared` が 9.1 -> 17 -> 25 GiB に線形で膨らみ
    #     （= 2 カード × CAP + 常駐 pinned 1.5 GiB。pinned は tmpfs/shmem で model.cpp:2291-2293 の計上）、61 GiB RAM から
    #     GGUF 原本のページキャッシュを押し出して長文 Prefill 中の SSD 再読みが増えた（logs/tmp/s8z_prefill_and_tier_fill_audit.md sec.2）。
    #   * 8,192 に戻す根拠は B-1 後の実測その物（logs/tmp/s8z_post_b1b4_gap_audit.md）。4,096 MiB / 48 層 = 1 層 85.33 MiB
    #     = 83 行/層/card（l3_pool.hpp:236 の self.cap_rows）で、Decode の実需要は推定 92 行/層/card（1 round あたり
    #     コールド行 180.9 / 48 層 / 2 card）。枠が常時満タンのため l3_pool.hpp:343-353 の evict-one/build-one が一周し、
    #     README 実戦 230 ターンの窓内で built 1,389,651 / dropped 1,389,651（ready は 8,006 固定 = 枠の全行数）。
    #     その 26.21 行/round × 0.204 ms が 5.35 ms/round（grow 37.07 vs classic 29.74 ms/round の 73%）で、長文 70 tok/s の
    #     主因。8,192 なら 1 層 170.67 MiB = 166 行/層/card で需要の約 1.8 倍。
    #   * RAM 収支: pinned は tmpfs/shmem なので shared = 2 card × CAP + 常駐 1.5 GiB -> 9.8 GiB 約 17 GiB。実測
    #     `available 34 GiB` / `RssFile 35.4 GB` に対し +8 GiB で約 51.4 GiB、62 GiB 枠に収まる（実ロック 10.6 GiB は
    #     RLIMIT_MEMLOCK 56 GiB の内、memlock.hpp:150-152）。12,288 は shared 25 GiB で available が 20 GiB まで
    #     詰まり、GGUF 側のページキャッシュを押し出した（logs/tmp/s8z_prefill_and_tier_fill_audit.md sec.2）ので採らない。
    #   * 運用者は同名 env で上書き可（`L3_CAP_MIB=4096` で B-1 直後の値へ）、明示的に空にすればエンジン既定（4,096、
    #     zero_boot.hpp:196-209）へ戻る。
    # grow 既定を auto にするのは、この数を机が答えられるようになったから（汎用化 M2: engine 側の
    # fnx::cold_budget_mib() が未設定 / auto で fnx::mem::plan() の l3_auto / ncard を返す。
    # engine/src/split/src/zero_boot.hpp:198-221）。8,192 は 2026-12-31 の実測で「4,096 では Decode に足りない」と
    # 決まった後の手で決めた数で、61 GiB 机の 56 GiB 枠では planner が同じ 12 GiB total（6 GiB/card）を答える
    # （logs/tmp/s8z_gen_m1m2_live_ab.txt の m1m2_24_6144 起動の plan 行 "l3 12.0 total = 6.00/card"）。
    # 撤退は同名で数値を渡す（`L3_CAP_MIB=8192` で B-1 後の値へ、`L3_CAP_MIB=4096` でさらに一格）。
    prefer_named L3_CAP_MIB FNX_L3_CAP_MIB
    if [ -z "${L3_CAP_MIB+x}" ]; then L3_CAP_MIB=auto; defaulted+=(L3_CAP_MIB=auto); fi
    # FNX_L2_DYN_FILE_N: 64 行 -> 256 行 / 1 回。L1 の 12,228 席を除外した 5070 昇格候補は約 9,258 行/card あり、64 行/look
    # （FNX_L2_DYN_MIN_PICKS = 16,384 picks）ではドメイン適応が一周しないまま cover% p50 16.8% で張り付いた
    # （logs/tmp/s8z_post_b1b4_gap_audit.md 3: 31,318 decode round を走って其の侭）。swap 1 件の実測 p50 は 7.7 ms
    # （grow log 4697-4699 の 64 pairs）なので、4 倍の 256 pairs でも quiet boundary 停止は約 31 ms = round 単価と同オーダー。
    # 枠を 4 倍して需要への追従を速くする（エンジン既定は 16 行 / 1 回）。
    if [ -z "${L2_DYN_FILE_N+x}" ]; then L2_DYN_FILE_N=256; defaulted+=(L2_DYN_FILE_N=256); fi   # エンジン既定 16 行 -> 256 行 / 1 回のファイル昇格
    # FNX_L2_DYN_N: 64 pairs -> 256 pairs / 1 回の総入替枠。FILE_N を 256 に上げた 2026-12-31 の 8010 でも swap は
    # 「l2: dyn: swap: 64 pairs」で止まり続けた（logs/tmp/s8z_b1bd1_bench.log:72 / :80 / :87 / :94、PLAN には
    # FNX_L2_DYN_FILE_N=256 が载っている）。総枠 dyn_swap_n()（engine/src/split/src/l2_offload.hpp:75-79）が
    # ファイル昇格の行数を内側から食うので、需要 9,258 行/card へ 64 行/look で一周しないまま cover% で張り付く
    # のと同じ構図が swap 側に残っていた。64 pairs の実測は 7.4-8.5 ms / 45.0 ms（cold 初回）で、4 倍でも quiet
    # boundary 停止は約 31-34 ms = round 単価と同オーダー。 FILE_N と同じ 256 に揃えて、初めて 256 行が動く。
    if [ -z "${L2_DYN_N+x}" ]; then L2_DYN_N=256; defaulted+=(L2_DYN_N=256); fi   # エンジン既定 64 pairs -> 256 pairs / 1 回
    bench_knob ZB_HYDRATE_ROWS FNX_ZERO_BOOT_HYDRATE_ROWS int || true
    # autoword: "auto" は上の通り planner へ渡す正当な語。数値は範囲を切らない（エンジン側が負を「枠なし」に読む
    # zero_boot.hpp:220 の意味を保つためで、読めない語は従来の int 検査と同じ 66 で返る）。
    bench_knob L3_CAP_MIB FNX_L3_CAP_MIB autoword || true
    bench_knob L2_DYN_FILE FNX_L2_DYN_FILE bit || true
    bench_knob L2_DYN_FILE_N FNX_L2_DYN_FILE_N int || true
    bench_knob L2_DYN_N FNX_L2_DYN_N int || true
    # Step 8z B-1 / B-4 の撤退ノブと内訳測定ノブ。grow では既定で何も立てない（= エンジン既定がそのまま B-1/B-4 の ON 値）。
    # 0 を渡すとそれぞれの撤退経路（Prefill を pool 経由へ戻す / refill を seat 順へ戻す / 初回ウォーム窓を閉じる）に入り、
    # classic へ switch すると GROW_KNOBS が必ず env -u で消す。
    bench_knob ZB_PF_DIRECT FNX_ZB_PF_DIRECT bit || true
    # Step 8z B-1b / D-1 の撤退ノブ（engine/src/split/src/l3_pool.hpp の fnx::l3::fast_pin）。0 は二つを同時に止める:
    # 既載行への参考が共有ラインの read-modify-write で LRU 時計を進め直す道、と keep=false の返却が枠未満で mutex を
    # 取らずに return する道。1 のままでも枠が満タンの時の返却は従来どおり lock を取って drop する（l3_pool.hpp の
    # mapped_at_ は mapped_bytes_ の鏡像で、mu_ 下でしか更新されず、プールが生きている間下がらないので、鏡が低い方へ
    # 遅れる事はあっても高い方へずれる事はない = 誰も追い込まない drop が一回晚れるだけ）。grow では既定で立てない。
    bench_knob L3_FAST_PIN FNX_L3_FAST_PIN bit || true
    bench_knob L2_INIT_HOT FNX_L2_INIT_HOT bit || true
    bench_knob L2_DYN_WARMUP FNX_L2_DYN_WARMUP bit || true
    bench_knob PF_ROWS FNX_PF_ROWS int || true
    bench_knob L3_CHUNK_MIB FNX_L3_CHUNK_MIB int || true
    bench_knob LOAD_TRACE FNX_LOAD_TRACE bit || true
    bench_knob PF_TIMING FNX_PF_TIMING bit || true
    # 速度ギャップの実測に使う 2 本（2026-12-31 の logs/tmp/s8z_post_b1b4_gap_audit.md で決まった）。
    # PF_PASS: grow 既定は 4。cold 行の段 read を 1 pass に束ねる数で、同一マシンの同長比較の実測が
    # long-A（17,445 tok / 0 reused）38.18 -> 29.59 s、long-B（22,386 tok）30.20 -> 25.82 s = Prefill 22.88 s
    # （1.05 s / 1024 new tok）と -16〜25%（logs/tmp/s8z_b1bd1_bench.log の b1bd1_pass2 と b1bd1_pass4）。VRAM は
    # 2080 Ti 空き 736 / 754 MiB、5070 空き 1,565 MiB で OOM なし完走。PF_PASS は engine が 1..8 以外を throw して
    # 起動を止める（prefill.cu:1147）ので範囲ごとここで絞り、未設定なら従来どおりラッパ既定 2（run_strata_tp.sh:319、
    # `${STRATA_TP_PF_PASS:-${FNX_PF_PASS:-2}}` なのでここで export した値がそのまま载る）。
    # L2_GIB は grow では依然既定に触れない（ラッパ既定 8.0、run_strata_tp.sh:130）。小数を通すのは
    # l2_offload.cu:2275 / :2438 の env_num で、読めない値は例外になって 5070 ティアその物が消えるため数値のみ。
    if [ -z "${PF_PASS+x}" ]; then PF_PASS=4; defaulted+=(PF_PASS=4); fi   # ラッパ既定 2 -> 4 pass / Prefill（実測比 -16〜25%）
    bench_knob PF_PASS FNX_PF_PASS int 1 8 || true
    bench_knob L2_GIB FNX_L2_GIB num 1 16 || true
    # FNX_L2_PF_MIN_ROWS（Step 8z 汎用化 M1）: pass が短すぎると 5070 が自分で流す分を稼げないので、その線を
    # モデル実測（NEXP / TOPK と、この run の p_cold）から引く。grow 既定は auto で、0 にすると従来の MAXT 下限
    # だけ、正整数で手動固定。しきい値の根拠その物は l2_pf_min_rows.hpp と engine の 1 行ログが出す
    # （"fnx: l2pf: short-pass gate auto: rows<102 streams nothing (...)"）。classic はこのノブを auto にしない
    # （FNX_ZERO_BOOT=0 では gate 0）ので、switch classic では CLASSIC_STRIP が必ず env -u で消す。
    if [ -z "${L2_PF_MIN_ROWS+x}" ]; then L2_PF_MIN_ROWS=auto; defaulted+=(L2_PF_MIN_ROWS=auto); fi
    bench_knob L2_PF_MIN_ROWS FNX_L2_PF_MIN_ROWS auto 0 8192 || true
    # ---------------------------------------------------------------- Step 8z 汎用化 M2（RAM 系・自動配分）
    # FNX_ZB_FILL_SCRATCH（対策 A）: cold 行を l3_pool の ensure() ででなく card 専用の pinned ring へ直接切る。
    # grow 起動の実測が 27,942 built / 73,999 refused(building) で、その大半が「座らせた行の host 複製」だった
    # （logs/tmp/s8z_tier1_ple_oculink_probe.txt）。ring の寿命保証（未完了 DMA を fence/settle で見分ける）は
    # engine/src/split/src/fill_arena.hpp に実装し、Gate A で TSan 0・同期版/非同期版のバイト一致を検証済み。
    # 0 はその場で pool 路へ戻る撤退スイッチ（classic はもともと pool 路なので無影響）。
    if [ -z "${ZB_FILL_SCRATCH+x}" ]; then ZB_FILL_SCRATCH=1; defaulted+=(ZB_FILL_SCRATCH=1); fi
    bench_knob ZB_FILL_SCRATCH FNX_ZB_FILL_SCRATCH bit || true
    # 枠の大きさは auto（= scratch_mib_auto(ceiling)：56 GiB で 128 MiB）。行サイズはカード実値から取る
    # （gu_e_stride + down_e_stride）ので、スロット数は 128 MiB / 1,086,208 B = 123 を hydrate 1 バッチの
    # FNX_ZERO_BOOT_HYDRATE_ROWS（既定 64、sfnx.cpp:1396）で頭打ちにした 64 になる = 1 バッチでは空が回らない。
    if [ -z "${ZB_FILL_SCRATCH_MIB+x}" ]; then ZB_FILL_SCRATCH_MIB=auto; defaulted+=(ZB_FILL_SCRATCH_MIB=auto); fi
    bench_knob ZB_FILL_SCRATCH_MIB FNX_ZB_FILL_SCRATCH_MIB autoword 16 1024 || true
    # 机の RAM 配分 3 本（auto は run_strata_tp.sh §5.2 の式で機械が答え、数値を渡せば auto は消える）。
    # grow 既定を auto にするのは、この 3 つが「設定」ではなく「机の実測値」だから（MLOCK 8 / SWAP 8 / CPU 50 は
    # 2026-12 の 1 台の machine が欲しがった数字）。実ロックは engine 側 fnx::mem::plan() が table 実測から決める
    # （logs/tmp/s8z_generalized_design_spec.md 改訂 2）で、ここが渡すのは RLIMIT_MEMLOCK の上限だけ。
    prefer_named MLOCK_MAX_GIB STRATA_TP_MLOCK_MAX_GIB
    if [ -z "${MLOCK_MAX_GIB+x}" ]; then MLOCK_MAX_GIB=auto; defaulted+=(MLOCK_MAX_GIB=auto); fi
    bench_knob MLOCK_MAX_GIB STRATA_TP_MLOCK_MAX_GIB autoword 0 512 || true
    prefer_named MEM_SWAP_MAX STRATA_TP_MEM_SWAP_MAX
    if [ -z "${MEM_SWAP_MAX+x}" ]; then MEM_SWAP_MAX=auto; defaulted+=(MEM_SWAP_MAX=auto); fi
    bench_knob MEM_SWAP_MAX STRATA_TP_MEM_SWAP_MAX autoword 0 512 || true
    # CPU_PCT の auto は 87（allowed 32 から OS 2 + manager 2 を空けた値）。75% 実測（wait_l3 6.14 -> 2.31 ms）の
    # 形をそのまま一般化したものなので、A/B を戻したいときは CPU_PCT=75 と同名 env で渡す。
    prefer_named CPU_PCT STRATA_TP_CPU_PCT
    if [ -z "${CPU_PCT+x}" ]; then CPU_PCT=auto; defaulted+=(CPU_PCT=auto); fi
    bench_knob CPU_PCT STRATA_TP_CPU_PCT autoword 10 100 || true
    # ceiling 自体は触らない（auto にすると 92% MemTotal = 本機 56 GiB で現値と同額になるが、本番の枠は運用者の
    # 宣言なので既定では立てず、明示されたときだけ通す）。
    prefer_named MEM_CAP_GIB STRATA_TP_MEM_CAP_GIB
    bench_knob MEM_CAP_GIB STRATA_TP_MEM_CAP_GIB autoword 1 4096 || true
    # FNX_ZB_SEAT_SLACK_ROWS（M2-fix）: stage / overflow の席約束の先に行何個分だけマッピングを残すか。既定は
    # エンジン側 1 行（zero_boot.hpp の seat_slack_bytes）。0 が「制約と同一のバイト数」への撤退で、64 まで。
    # grow 既定では立てない（エンジン既定が既に安全側）ので、明示されたときだけ 0..66 の fail-closed で通す。
    bench_knob ZB_SEAT_SLACK_ROWS FNX_ZB_SEAT_SLACK_ROWS int 0 64 || true
    # FNX_ZB_PF_CUT_HOST（汎用化 M2-bugfix・Bug B）: FNX_ZB_PF_DIRECT の host 切断が「どこへ」席を置くか。
    # 既定 1（エンジン側 zero_boot.hpp:zb_pf_cut_host）= stage を page-locked + mapped の host RAM に置く。
    # host が書けるのは host RAM だけなのに、stage は palloc<char>() = cudaMalloc の device 席だった
    # （engine/src/split/src/prefill.cu:1354 / pf_common.cuh:46-65）。p.cold[l] が初めて非空になった
    # 2027-01-01 の 8010 は pass 5（69 rows・layer 0 が 108 行 hand-back）の直後に
    # "killed by signal 11" で死んだ（grow_8010.log:22413 / strata-tp.log:34246-34251）。
    # 0 にすると device stage + 冷 pool 路（= FNX_ZB_PF_DIRECT 導入前そのままの道）への 1 秒撤退。
    # grow 既定では立てない（エンジン既定が既に 1）ので、明示されたときだけ 0/1 の fail-closed で通す。
    bench_knob ZB_PF_CUT_HOST FNX_ZB_PF_CUT_HOST bit || true
    # ---------------------------------------------------------------- Step 8z 汎用化 M3（レビュー前ドラフト）
    # FNX_ZB_PF_SEED（柱 2）: pass がもう読み終えた cold 行を、空き枠があるときだけ l3_pool へ植え付ける
    # （l3_pool.hpp::seed_if_room。追い出しは絶対にしないので dropped は増えない）。汎用化 M2 の FillArena
    # 分離で built 32,680 -> 7,142 / dropped 25,314 -> 0 は Achieve したが、そのせいで Decode 開始時の
    # pool が 0 ready の空になった（v3 実測: 初回窓 wait_l3 17.06 ms・温窓 10.16 ms、
    # logs/tmp/s8z_gen_m1m2_live_ab_v3.txt の decprof）。0 が 1 秒撤退（M2 のまま）。
    if [ -z "${ZB_PF_SEED+x}" ]; then ZB_PF_SEED=1; defaulted+=(ZB_PF_SEED=1); fi
    bench_knob ZB_PF_SEED FNX_ZB_PF_SEED bit || true
    # FNX_L3_DROP_PROMOTED（柱 2 の逆側）: VRAM L1 や 5070 の resident へ昇格した行の host 複製を、pin 中席を
    # 絶対に離さず枠だけ回収する（l3_pool.hpp::drop_if_unpinned -> drop_locked の Dekker 対で再検査）。
    # 昇格行の pool 複製は「誰も頼めない行にlocked RAM を食わせる」状態なので、枠は次の cold 行へ返す。
    if [ -z "${L3_DROP_PROMOTED+x}" ]; then L3_DROP_PROMOTED=1; defaulted+=(L3_DROP_PROMOTED=1); fi
    bench_knob L3_DROP_PROMOTED FNX_L3_DROP_PROMOTED bit || true
    # FNX_L2_DYN_SHAPE（柱 4）: 1 look の re-lay を「その look が実際に持つ証拠量」で絞る
    # （l2_dyn_shape.hpp: pairs = DYN_N * min(1, picks / FNX_L2_DYN_MIN_PICKS)、cover 改善が
    # FNX_L2_DYN_MIN_GAIN_PT（既定 0.5 pt）に届かない look は発車前に取りやめ）。v3 実測で 70 token の
    # 短文プローブが 249 pairs を動かして直後の長文 Codex の L2 ヒットを 10.1% まで落とした
    # （同ログ :132-:133 前後の l2: dyn: swap 行）。純長文（証拠 100%）では従来と同一、0 が撤退。
    if [ -z "${L2_DYN_SHAPE+x}" ]; then L2_DYN_SHAPE=1; defaulted+=(L2_DYN_SHAPE=1); fi
    bench_knob L2_DYN_SHAPE FNX_L2_DYN_SHAPE bit || true
    bench_knob L2_DYN_MIN_GAIN_PT FNX_L2_DYN_MIN_GAIN_PT num 0 25 || true
    # 証拠量の基準になる「長いターン」の行数（既定 2048）。picks は rows x TOPK x NL で数えられる
    # （l2_offload.cu:3852-3856）ので、この 1 本の行数からモデルごとに自動スケールする。未宣言 = エンジン既定。
    bench_knob L2_DYN_SHAPE_REF_TOKENS FNX_L2_DYN_SHAPE_REF_TOKENS int 1 4194304 || true
    # 5070 の reserve（柱 4 の SSOT）。engine 側は l2_reserve.hpp の 1 本の式で決める:
    #   reserve = clamp(max(1.0, 10% total, external, named), 0.5, 25% total)
    # named = FNX_L2_RESERVE_GIB（運用者の宣言、縮小はされない）、external = FNX_L2_EXTERNAL_RESERVE_GIB。
    # external は未指定なら GROW_FREE_MIB_FLOOR（オンライン成長ループ l8b2_idle_loop.py --free-mib-floor 1536）
    # から 1 本化する。これまで l2_pf.cu:613 は 2.0 GiB をハードコードで上書きしていたので、運用者の
    # FNX_L2_RESERVE_GIB は効いていなかった（v3 実測: 5070 空き 1,699 MiB が tier に届かなかった）。
    # FNX_L2_RESERVE_GIB の grow 既定は auto（レビュー 4 の正式契約）。「誰も number を宣言していない」という意味を
    # 0 に担わせないので、運用者が 0 と書いたときはそれ自体が宣言として通る（engine 側 l2_reserve.hpp::named_gib が
    # auto / 未設定 / 数値の三状態を区別し、classic の未設定は従来の 2.0 のまま）。12 GiB の 5070 では
    # max(1.0, 1.2, 1.5) = 1.5 GiB になり、成長ループの床 1,536 MiB とエンジン予約が同じ 1 本になる
    # （従来は engine 既定 2.0 GiB が external より常に大きく、5070 の空き 1,699 MiB に tier が手を伸ばせなかった）。
    # classic はこの節を通らないのでエンジン既定 2.0 のまま = 1 バイトも変わらない。
    if [ -z "${L2_RESERVE_GIB+x}" ]; then L2_RESERVE_GIB=auto; defaulted+=(L2_RESERVE_GIB=auto); fi
    bench_knob L2_RESERVE_GIB FNX_L2_RESERVE_GIB numauto 0 16 || true
    bench_knob L2_EXTERNAL_RESERVE_GIB FNX_L2_EXTERNAL_RESERVE_GIB num 0 16 || true
    if [ -z "${L2_EXTERNAL_RESERVE_GIB+x}" ] || [ -z "${L2_EXTERNAL_RESERVE_GIB}" ]; then
        # 1,536 MiB -> 1.500 GiB（l2_reserve.hpp の gib_from_mib と同じ割り算）。成長ループの「空いていなければならない
        # 床」と engine の「空けておく予約」が 2 個の別数であることが、予約が予約でなくなる原因だった。
        _ext_res="$(awk -v m="${GROW_FREE_MIB_FLOOR:-0}" 'BEGIN { printf "%.3f", (m+0 > 0) ? m / 1024.0 : 0 }')"
        GROW_ENV+=("FNX_L2_EXTERNAL_RESERVE_GIB=${_ext_res}")
        defaulted+=("L2_EXTERNAL_RESERVE_GIB=${_ext_res}（GROW_FREE_MIB_FLOOR=${GROW_FREE_MIB_FLOOR} から）")
    fi
    # ---------------------------------------------------------------- Step 8z M3b（実戦システムテスト §6-2 の根治）
    # tier の「予約」は確保した瞬間の事実ではなく、稼働し続けている間の約束でなければならない。8010 は
    # 起動ログで reserve 1.50 GiB（:41899）と arena 6.50 GiB（:41901）を宣言した後に、自分の run table・expert
    # maps・差分 fold・decode 窓・probe を同じカードへ順に載せ、稼働後の実空きは 1,174 MiB になった
    # （床 1,536 MiB より 362 MiB 少ない）。成長ループ（l8b2_idle_loop.py --free-mib-floor 1536）はその床を
    # 見るので、以後蒸留を断り続けた。内訳は src/l2_defer.hpp の先頭に一次行番号で書いてある。
    # FNX_L2_DEFER_CONTRACT=1 は arena と stream slot の envelope からその後続確保を先に控除する（交渉できない分）。
    # 1 prompt chunk の行バッファだけは「小さくても動く」ので予約せず、l2_pf.cu の TierRoom が床を割る ask を
    # 拒否する（小さい chunk が答える = 稼働中の観測が止まるよりマシ）。0 にした瞬間に envelope は budget と
    # 同一になり、ログ 2 行（two-tier contract / settled）も消える = 1 秒撤退。classic は zero_boot() が off なので
    # contract_on() が false、このノブが載っていても載っていなくても挙動・バイト・ログとも従来と同一。
    if [ -z "${L2_DEFER_CONTRACT+x}" ]; then L2_DEFER_CONTRACT=1; defaulted+=(L2_DEFER_CONTRACT=1); fi
    bench_knob L2_DEFER_CONTRACT FNX_L2_DEFER_CONTRACT bit || true
    bench_knob L2_DEFER_MARGIN_GIB FNX_L2_DEFER_MARGIN_GIB numauto 0 8 || true
    # ---------------------------------------------------------------- Step 8z Phase O2（L3 CoW オーバーレイ）
    # FNX_L3_COW_MIB は pinned オーバーレイの ceiling で、既定は 0 = 無効（src/l3_cow.hpp::on() は mib > 0）。
    # grow で既定を立てないのは実機未検証だからで、運用者が L3_COW_MIB=4096 と書いた瞬間だけ効く。0 は
    # 「テーブル自体を作らない」なので供給経路（expert_fill.hpp の fill_row / model.cpp の cpu_host_gu・host_dn /
    # l2_banks.cu の fill_seats）は原本 GGUF と同一バイトを返し続ける。Ceiling は予約ではなく上限: 載せた行だけが
    # used に数えられ、その分だけを fnx::mem::plan() が L3_CAP_MIB=auto から差し引く（56 GiB 枠の自己非回収 RAM として
    # tp_opt.hpp::note_cow_reserve が 1 行印字する）。auto は意味を持たせず、C++ 側 parse_mib と同じ形だけ通して
    # 範囲外は rc=66。classic はこの節を通らず GROW_KNOBS が env -u するので 1 バイトも変わらない。
    bench_knob L3_COW_MIB FNX_L3_COW_MIB int 0 65536 || true
    if [ ${#defaulted[@]} -gt 0 ]; then
        say "grow 既定（運用者の同名 env で上書き、明示的に空にすればエンジン既定へ戻る）: ${defaulted[*]}"
    fi
    # ${L8B2_OUT} 相対参照を解くのはエンジン側（bank128.hpp:1093-1108）。boot の L8B2_OUT とサイクルの --out-dir が
    # 同じ 1 本であることをここで担保する（ループは --out-dir に STATE_DIR/live を渡す）。
    say "grow out-dir  : L8B2_OUT=$STATE_DIR/live（ループの --out-dir と同一）"
}

check_grow_deploy() {
    local ok=1 why=""
    [ -x "$GROW_DIR/engine/strata-split-2-sm75" ] || { why="$GROW_DIR/engine/strata-split-2-sm75 が無い"; ok=0; }
    [ -f "$GROW_DIR/terminal/serve/server.py" ] || { why="$GROW_DIR/terminal/serve/server.py が無い"; ok=0; }
    if [ "$ok" = 1 ]; then
        local have; have="$(md5_of "$GROW_DIR/engine/strata-split-2-sm75")"
        [ "$have" = "$GROW_BIN_MD5" ] || { why="配置バイナリが $have で、実証済み $GROW_BIN_MD5 ではない"; ok=0; }
    fi
    if [ "$ok" = 0 ]; then
        if [ "$DRY" = 1 ]; then say "[warn] grow 配置が未検証: $why（デプロイ後にもう一度 --dry-run してください）"; return 0; fi
        die "grow 配置が未検証: $why / まず out/Strata/scripts/deploy_prod_8010_grow.sh" 62
    fi
    say "grow 配置検証済: bin=$GROW_BIN_MD5 / home=$GROW_DIR"
}

# ---------------------------------------------------------------- 起動
launch_plan() {   # 実行予定を 1 行で印字する（dry-run でも同じ行が見える）
    say "PLAN: $*"
}

start_grow() {
    local no_loop="$1" extra=()
    check_grow_deploy
    grow_env
    [ -n "${GROW_PF_STAGE_MIB:-}" ] && extra+=(--pf-stage-mib "$GROW_PF_STAGE_MIB")
    # FNX_L2_DYN_N を CLI でも渡す（上の doc と同じ理由）。conf の 64 が env に勝つので、env だけの起動では
    # 「PLAN には 256、実機は 64 pairs」のままになる。数値（0 以上）だけ CLI へ出し、符号つき（撤退の流儀で
    # -1 を渡す運用者向け）は run_strata_tp.sh:428 の need_int が弾くため env のままにして事実を残す。
    # 明示空（L2_DYN_N=""）は grow_env が FNX_* を出さないのと同じで、CLI も送らない。
    case "${L2_DYN_N:-}" in
        ''|*[!0-9]*)
            if [ -n "${L2_DYN_N:-}" ]; then
                say "[note] L2_DYN_N=${L2_DYN_N} は --l2-dyn-n で送れない値です（run_strata_tp.sh:428 が符号を弾く）: FNX_L2_DYN_N だけで起動します"
            fi ;;
        *) extra+=(--l2-dyn-n "$L2_DYN_N") ;;
    esac
    say "PLAN: setsid nohup env -u CUDA_LAUNCH_BLOCKING ${GROW_ENV[*]} $LAUNCHER --port $PROD_PORT --l2-gpu 0 --l2-pf 1 --l2-dec 1 ${extra[*]-} >> $GROW_LOG 2>&1 &"
    if [ "$DRY" = 1 ]; then
        say "PLAN: /health=200 -> L2FOLD armed=1 -> L8TAP armed=1 を確認（$_GROW_HEALTH_WAIT_S_DESC）"
        [ "$no_loop" = 1 ] || say "PLAN: loop を常駐起動（poll ${LOOP_POLL_S}s / cooldown ${LOOP_BASE_COOLDOWN_S}s / min-gain ${LOOP_MIN_GAIN}）"
        return 0
    fi
    mkdir -p "$STATE_DIR" "$STATE_DIR/live/tap" "$STATE_DIR/live/base" "$STATE_DIR/live/adopted"
    [ -f "$STATE_DIR/live/fold_source_boot.txt" ] || : > "$STATE_DIR/live/fold_source_boot.txt"
    setsid nohup env -u CUDA_LAUNCH_BLOCKING "${GROW_ENV[@]}" "$LAUNCHER" --port "$PROD_PORT" \
        --l2-gpu 0 --l2-pf 1 --l2-dec 1 \
        ${extra[@]+"${extra[@]}"} >>"$GROW_LOG" 2>&1 &
    local pid="$!"; printf '%s\n' "$pid" >"$GROW_PID"
    say "grow 起動: launcher pid=$pid / ログ -> $GROW_LOG"
    if ! wait_health "$GROW_HEALTH_WAIT_S" "$pid"; then
        say "grow 起動失敗: 直後のログ末尾"
        tail -n 12 "$GROW_LOG" 2>/dev/null | sed 's/^/    | /' || true
        return 1
    fi
    say "health: 200"
    local fold tap
    fold="$(post_status /v1/l2/fold)"; tap="$(post_status /v1/l8/tap)"
    local fa ta; fa="$(json_field "$fold" armed)"; ta="$(json_field "$tap" armed)"
    say "L2FOLD armed=${fa:-?} / L8TAP armed=${ta:-?}"
    if [ "${fa:-}" != "1" ] || [ "${ta:-}" != "1" ]; then
        say "grow のドアが開いていません（armed は fold=$fa tap=$ta）。差分もタップも無い 8010 です"
        return 1
    fi
    save_route zeroboot-grow
    [ "$no_loop" = 1 ] || start_loop_only || say "警告: 8010 は生きているが成長ループを起動できませんでした"
    return 0
}
_GROW_HEALTH_WAIT_S_DESC="最大 ${GROW_HEALTH_WAIT_S}s"

start_classic() {
    local no_loop="$1" port_arg=(--port "$PROD_PORT")
    [ "$PROD_PORT" = "8010" ] && port_arg=()          # 既定のときは logs/prod_8010.opts の復旧慣例を生かす
    local strip=() k
    for k in "${CLASSIC_STRIP[@]}"; do strip+=(-u "$k"); done
    say "classic: $CLASSIC_HOME / conf $CLASSIC_CONF"
    say "PLAN: env ${strip[*]} STRATA_TP_HOME=$CLASSIC_HOME STRATA_TP_CONF=$CLASSIC_CONF $PROD_LAUNCHER --daemon ${port_arg[*]-}"
    if [ "$DRY" = 1 ]; then
        say "PLAN: /health=200 まで待機（最大 ${GROW_HEALTH_WAIT_S}s）"
        if [ "$no_loop" = 1 ]; then say "PLAN: 成長ループは付けません"; else say "PLAN: classic では成長ループを起動しません"; fi
        return 0
    fi
    [ -x "$PROD_LAUNCHER" ] || die "ラッパがありません: $PROD_LAUNCHER" 60
    # 起動に成功したときだけ pidfile が書き換わるので、「前回の pid」と比べられるあいだだけ wait_health に渡す。
    # 書き換えられていないなら（wrapper が自前の子を残して抜けた等）従来どおり待ち切りだけに頼る。
    local old_cpid="" new_cpid="" cpid=""
    old_cpid="$(pid_from_file "$PROD_PID" 2>/dev/null || true)"
    env "${strip[@]}" STRATA_TP_HOME="$CLASSIC_HOME" STRATA_TP_CONF="$CLASSIC_CONF" \
        "$PROD_LAUNCHER" --daemon ${port_arg[@]+"${port_arg[@]}"}
    say "classic 起動: $(cat "$PROD_PID" 2>/dev/null || echo pidfile 未読)"
    new_cpid="$(pid_from_file "$PROD_PID" 2>/dev/null || true)"
    if [ -n "$new_cpid" ] && [ "$new_cpid" != "$old_cpid" ]; then cpid="$new_cpid"; fi
    if ! wait_health "$GROW_HEALTH_WAIT_S" "$cpid"; then return 1; fi
    say "health: 200"
    save_route classic
    [ "$no_loop" = 1 ] || say "classic では成長ループを起動しません（差分のない母艦だから）"
    return 0
}

start_route() {
    local route="$1" no_loop="$2"
    [ "$DRY" = 1 ] || { [ -z "${CUDA_LAUNCH_BLOCKING:-}" ] || [ "${CUDA_LAUNCH_BLOCKING:-}" = 0 ] || \
        die "CUDA_LAUNCH_BLOCKING=${CUDA_LAUNCH_BLOCKING} が set 済みです（env -u で消してください）" 65; }
    # start が「すでに立っている 8010」の /health 200 を自分のものとして数えると、classic が動き続けているのに
    # ルートだけ zeroboot-grow と記録される（fail-open）。switch は stop を通るのでここを通らない。
    if [ "$DRY" = 0 ] && port_listening "$PROD_PORT"; then
        die "port $PROD_PORT は既に $(port_pids "$PROD_PORT" | head -1 || true) が持っています。start は空いたポートにだけ効きます（切り替えは switch、停止は stop）" 64
    fi
    if [ "$route" = "classic" ]; then start_classic "$no_loop"; else start_grow "$no_loop"; fi
}

# ---------------------------------------------------------------- 成長ループ
loop_argv() {
    LOOP_ARGV=(--base-url "http://127.0.0.1:$PROD_PORT"
               --state-dir "$STATE_DIR" --out-dir "$STATE_DIR/live"
               --seat "$GROW_SEATS" --rank "$GROW_RANK" --rows "$GROW_ROWS" --tap-cap "$GROW_TAP_CAP"
               --coding-set "$CODING_SET" --eval-set "$EVAL_SET"
               --free-mib-floor "$GROW_FREE_MIB_FLOOR" --idle-settle-s "$LOOP_IDLE_SETTLE_S"
               --max-cycle-s "$LOOP_MAX_CYCLE_S"
               --poll-s "$LOOP_POLL_S" --base-cooldown-s "$LOOP_BASE_COOLDOWN_S" --max-cooldown-s "$LOOP_MAX_COOLDOWN_S"
               --min-gain "$LOOP_MIN_GAIN" --max-consecutive-errors "$LOOP_MAX_ERRORS"
               --keep-generations "$LOOP_KEEP_GENS" --solver-python "$PY"
               --distill-code-tokens --use-reference-teacher --focus-failed)
}

start_loop_only() {
    loop_argv
    local pid
    pid="$(pid_from_file "$LOOP_PID" || true)"
    if [ -n "$pid" ] && alive "$pid"; then say "loop: すでに稼働中（pid=$pid）"; return 0; fi
    say "PLAN: setsid nohup $PY $TOOLS/l8b2_idle_loop.py ${LOOP_ARGV[*]} >> $LOOP_LOG 2>&1 &"
    [ "$DRY" = 1 ] && return 0
    mkdir -p "$STATE_DIR"
    setsid nohup "$PY" "$TOOLS/l8b2_idle_loop.py" "${LOOP_ARGV[@]}" >>"$LOOP_LOG" 2>&1 &
    pid="$!"; printf '%s\n' "$pid" >"$LOOP_PID"
    sleep 3
    if ! alive "$pid"; then say "loop: 起動直後に死にました（ログ末尾）"; tail -n 12 "$LOOP_LOG" 2>/dev/null | sed 's/^/    | /' || true; return 1; fi
    say "loop 起動: pid=$pid / ログ -> $LOOP_LOG"
    return 0
}

loop_status_only() {
    local pid code
    pid="$(pid_from_file "$LOOP_PID" || true)"
    if [ -n "$pid" ] && alive "$pid"; then say "loop: 稼働中 pid=$pid pgid=$(pgid_of "$pid" || echo ?)"; else say "loop: 停止中"; fi
    [ "$DRY" = 1 ] && return 0
    [ -x "$PY" ] || { say "loop: python がありません: $PY"; return 1; }
    "$PY" "$TOOLS/l8b2_idle_loop.py" --state-dir "$STATE_DIR" --status 2>/dev/null | tail -n 200 || true
}

loop_once_only() {
    loop_argv
    say "PLAN: $PY $TOOLS/l8b2_idle_loop.py ${LOOP_ARGV[*]} --once --json-out $STATE_DIR/loop_once.json"
    [ "$DRY" = 1 ] && return 0
    "$PY" "$TOOLS/l8b2_idle_loop.py" "${LOOP_ARGV[@]}" --once --json-out "$STATE_DIR/loop_once.json"
}

# ---------------------------------------------------------------- サブコマンド
cmd_status() {
    local route code fold tap pid pgid
    route="$(route_or_default)"
    say "保存ルート  : ${route}（$ROUTE_FILE）"
    local gb cb
    gb="$(md5_of "$GROW_DIR/engine/strata-split-2-sm75")"
    cb="$(md5_of "$CLASSIC_HOME/engine/strata-split-2-sm75")"
    say "grow home   : $GROW_DIR  bin md5=${gb:-（無し）}"
    say "classic home: $CLASSIC_HOME  bin md5=${cb:-（無し）}"
    say "state dir   : $STATE_DIR"
    if port_listening "$PROD_PORT"; then
        pid="$(port_pids "$PROD_PORT" | head -1 || true)"; pgid="$(pgid_of "${pid:-0}" || true)"
        say "port $PROD_PORT : LISTEN pid=${pid:-?} pgid=${pgid:-?}"
    else
        say "port $PROD_PORT : 待受なし"
    fi
    for f in "$GROW_PID" "$PROD_PID" "$LOOP_PID"; do
        local p; p="$(pid_from_file "$f" || true)"
        [ -z "$p" ] && continue
        say "pidfile $(basename "$f"): pid=$p $([ -d "/proc/$p" ] && echo 稼働中 || echo 残骸)"
    done
    [ "$DRY" = 1 ] && { say "status: dry-run なので HTTP・状態ファイル読み取り只做（書き込み 0）"; return 0; }
    code="$(health_code)"; say "health    : $code"
    if [ "$code" = "200" ]; then
        fold="$(post_status /v1/l2/fold)"
        say "L2FOLD    : armed=$(json_field "$fold" armed) gen=$(json_field "$fold" gen) noted=$(json_field "$fold" noted) arena_seats=$(json_field "$fold" arena_seats) fired=$(json_field "$fold" fired) dec_fired=$(json_field "$fold" dec_fired) no_mirror=$(json_field "$fold" no_mirror)"
        tap="$(post_status /v1/l8/tap)"
        say "L8TAP     : armed=$(json_field "$tap" armed) gen=$(json_field "$tap" gen) cap=$(json_field "$tap" cap) out=$(json_field "$tap" out)"
    fi
    if [ -f "$STATE_DIR/state.json" ]; then
        local st; st="$(cat "$STATE_DIR/state.json" 2>/dev/null || printf '{}')"
        say "state.json: active_generation=$(json_field "$st" active_generation) promotes=$(json_field "$st" promotes) streak_no_promote=$(json_field "$st" streak_no_promote) streak_errors=$(json_field "$st" streak_errors) halted=$(json_field "$st" halted)"
        say "            active_ledger=$(json_field "$st" active_ledger)"
    else
        say "state.json: まだありません（この 8010 は一度も採用していません）"
    fi
    return 0
}

cmd_rollback_delta() {
    local target="${1:-empty}"
    say "PLAN: $PY $TOOLS/l8b2_idle_loop.py --base-url http://127.0.0.1:$PROD_PORT --state-dir $STATE_DIR --out-dir $STATE_DIR/live --rollback-to $target"
    [ "$DRY" = 1 ] && return 0
    [ "$(health_code)" = "200" ] || die "8010 が /health 200 でありません（無停止復帰は稼働中のサーバにしかできません）" 1
    [ -x "$PY" ] || die "python がありません: $PY" 60
    "$PY" "$TOOLS/l8b2_idle_loop.py" --base-url "http://127.0.0.1:$PROD_PORT" --state-dir "$STATE_DIR" \
        --out-dir "$STATE_DIR/live" --rollback-to "$target"
}

# ---------------------------------------------------------------- main
SUB="${1:-status}"; shift || true
NO_LOOP=0
NO_FALLBACK=0
TARGET=""
while [ $# -gt 0 ]; do
    case "$1" in
        --dry-run)          DRY=1; shift ;;
        --no-loop)          NO_LOOP=1; shift ;;
        --no-auto-fallback) NO_FALLBACK=1; shift ;;
        -h|--help)          usage; exit 0 ;;
        -*)                 die "知らないオプション: $1" 64 ;;
        *)                  [ -z "$TARGET" ] && TARGET="$1" || die "引数が多すぎます: $1" 64; shift ;;
    esac
done

case "$SUB" in
    status)
        cmd_status ;;
    start)
        route="${TARGET:-$(route_or_default)}"
        valid_route "$route" || die "知らないルート: $route（zeroboot-grow か classic）" 64
        say "起動ルート: $route"
        start_route "$route" "$NO_LOOP" ;;
    stop)
        stop_server ;;
    switch)
        route="${TARGET:-}"
        valid_route "$route" || die "switch はルートを 1 つ指定します（switch zeroboot-grow | switch classic）" 64
        say "切替先    : $route（現在の保存ルート: $(route_or_default)）"
        stop_server || say "警告: stop でポートが解放されませんでした"
        if start_route "$route" "$NO_LOOP"; then
            say "switch 完了: $route"
        else
            say "switch 失敗: $route が起動 / 検診に落ちました"
            if [ "$route" = "zeroboot-grow" ] && [ "$NO_FALLBACK" = 0 ]; then
                say "自動フォールバック: classic へ戻します"
                stop_server || true
                if start_route classic "$NO_LOOP"; then
                    say "自動フォールバック成功: 8010 は classic で復旧しました"
                    exit 1
                fi
                say "自動フォールバックも失敗しました: 8010 が立っていません"
            fi
            exit 1
        fi ;;
    rollback-delta)
        cmd_rollback_delta "${TARGET:-empty}" ;;
    loop)
        case "${TARGET:-status}" in
            start) start_loop_only ;;
            stop)  stop_loop ;;
            status) loop_status_only ;;
            once)  loop_once_only ;;
            *) die "loop は start | stop | status | once" 64 ;;
        esac ;;
    *) die "知らないサブコマンド: $SUB（status | start | stop | switch | rollback-delta | loop）" 64 ;;
esac
