# Step 0 〜 Step 4e コミット別開発レポート（`9cfdf7478` → `70b180fb0`）

対象: `out/Strata`（branch `feat/step4-unified-bank-catalog`）／ HEAD `70b180fb0`（2026-12-23 21:03）
記載範囲: Step 0 の起点コミットから現行 HEAD までの **76 コミット全件**（1 件も省略しない）
最終実測: `logs/tmp/gatec_step1/run/20261223-210851`（Gate C `PASS 107 / WARN 16 / FAIL 0`、Stage ビルド MD5 `854c52ce53377c7e9b2355154c45f907`）
記録日: 2026-12-23（このレポートは一次事実のみを書く。推測は「推測」と明記し、確認できなかったものは「未記録」と書く）

## 0. Step 0 起点の特定（推測禁止・根拠付き）

### 0.1 結論
- **Step 0 の起点コミットは `9cfdf7478`**（通し番号 **#11532**／`2026-12-18 23:33:33 +0900`／`feat(engine): a start-up ruler prints where the load spent its seconds`）。
- 直前の履歴（#11531 まで）はすべて upstream 史および Step 系列前の機能追加で、Step 0 の設計・実装とは無関係。

### 0.2 根拠（実際に実行して得た値）
- `git rev-list --count HEAD` = **11,604**。通し番号は `git log --reverse --oneline` の順序（最古 = #1、最新 = #11604）で付与した。以降の #N はすべてこの定義。
- `9cfdf7478` は `engine/src/split/src/load_trace.hpp` を **`--diff-filter=A` で初めて追加した唯一のコミット**（`git log --reverse --diff-filter=A -- engine/src/split/src/load_trace.hpp` の最初が `9cfdf7478|2026-12-18T23:33:33+09:00`）。`load_trace.hpp` = Step 0 の実体（`FNX_LOAD_TRACE` 計装）そのもの。
- `logs/work.log:9023` に「推奨: Step 0 = FNX_LOAD_TRACE（17 点計装, 既定 OFF）→ Step 1 = cold expert を VRAM 経由にせず GGUF mapping から pinned へ直接 fill」、`logs/work.log:9026-9031` に一括承認と「新ブランチ `feat/boot-speed-trace-and-direct-fill`（`a2e49f7fc` 起点）／2 コミット分離」が記録されている。`a2e49f7fc` の直後に積まれた最初のコミットが `9cfdf7478`（2 件目が `120ff1016` = 直接充填）で、この 2 件分離が承認記録と一致する。

### 0.3 「#65〜#85 付近」と「短縮ハッシュ 72」の検証結果
- **通し番号 #65〜#85 は upstream 史だった**（すべて 2026-09-28 前後。#65 `ffcdcb437b Linux setup fixes`、**#72 `d7a66bd33 generate: say which expert kernels an AVX2-only CPU gets`**、#73 `f4820f507 generate: probe the real host->device bandwidth…`、#85 `97ae3b241 Merge remote-tracking branch 'origin/main'…`）。11,604 件の先頭側なので Step 0 とは無関係。→ 「72 くらい」を**リポジトリ全体の通し番号**として読むと説明がつかない。
- **短縮ハッシュが `72` で始まるコミット**は HEAD 履歴に 20 件あり、Step 系列内で該当するのは `72444e058`（#11574、2026-12-21 00:38、Step 1 の最終コミット）のみ。Step 0 起点ではない。
- **整合する説明（一次根拠）**: この協働作業には separate な「CommitNN」連番があり、`logs/commitNN_report.md` が **Commit 71 で終了**している（`logs/commit71_report.md:1-3` = 対象 out/Strata `fd8c55dff83483f91fdbf48118bba39b3bc19571`／2026-12-16 22:09:14 +0900／branch `feat/tp-0172-split1-installer`）。`logs/commit72_report.md` 以降は**存在しない**（`ls logs/` で確認）。したがって「Step 0 は 72 くらいから」は、**Commit 71（2026-12-16 22:09）まででレポート連番が切れ、2 日後の 2026-12-18 23:33 に Step 0 として再開した**という事実と符合する。
- **参考（推測）**: HEAD を 1 件目として後方へ数えると、Step 0 計装系の `ab589ab91`（2026-12-19 02:37）がちょうど 72 件目、Step 0 起点 `9cfdf7478` は 76 件目になる（`git rev-list --count ab589ab91..HEAD` = 71、`git rev-list --count 9cfdf7478..HEAD` = 75）。「72 くらい」はこの数え方の記憶也可能是あるが、上記 Commit 71 終了の方が根拠は強い。

### 0.4 名前の衝突について（誤読防止）
- 2026-12-18〜19 の Step 0/1 は **起動速度調査用の Step**（`FNX_LOAD_TRACE`／`FNX_COLD_DIRECT_FILL`、branch `feat/boot-speed-trace-and-direct-fill`）。
- 2026-12-20 以降の Step 1/2/3/4 は **統一 128 MiB バンク系列の Step**（`docs/step1_unified_128m_bank_design.md`／`docs/step2_delta_naturalize_design.md`／`docs/step3_delta_fold_design.md`／`docs/step4_unified_bank_catalog_design.md`）。
- 本レポートの台帳では起動側を **S0/S1-boot**、バンク系列を **S1 / S2 / S3 / S4** と区別して表記する。

## 1. 全体タイムライン要約

### 1.1 各 Step の目的と追加ノブ（すべて既定 OFF）
| Step | 期間（コミット日時） | 目的 | 追加した主要ノブ（既定値） | 実測の要旨 |
|---|---|---|---|---|
| **Step 0** | 12-18 23:33（`9cfdf7478`） | 起動 130〜156 s のうち名前が付いていない 84.3 s を 1 ms 単位で割当てる | `FNX_LOAD_TRACE`（OFF・`--load-trace` CLI 併設） | `loadtrace: <phase> <ms> ms (cumulative …)` 17 点計装。以後のすべての Step で「どの line が秒を食ったか」を実測可能にした |
| **Step 1-boot** | 12-19 00:09〜12-20 05:23（22 件） | 昇格しない cold expert を card 経由でなく **file → pinned 直接充填**、さらに空席起動（zero boot） | `FNX_COLD_DIRECT_FILL`（OFF）、`FNX_ZERO_BOOT`（OFF）、`FNX_ZERO_BOOT_HYDRATE`（zero boot 時 ON）、`FNX_ZERO_BOOT_WARM_TOKENS`、`FNX_ZB_DRAIN`／`FNX_ZB_DRAIN_FLOOR_MIB`、`FNX_ZB_CUT_THREADS`（既定 8・1..16）、`FNX_ZB_SWAP_FLOOR_MIB`、`FNX_L2_BANK_MIB` | 起動 27.5〜27.9 s（zero boot）を達成。代償として decode 17.4 tok/s（78.1 tok/s に対し）と swap 7.40 GiB を `bfd10748f` で実測し、`fnx: loadtrace:` の内訳で切り分け |
| **Step 1** | 12-20 07:13〜12-21 00:38（21 件） | 128 MiB バンクの**クラス台帳**＋退避メタブック、`.bank128`/`.idx`/`.manifest` 分解フォーマット、L4/L5 統一カタログ（`tier_catalog`）、128 MiB スライディングウィンドウ、帰化（naturalize）席の確保 | `FNX_L2_BANK_CLASS`（OFF）、`FNX_L2_BANK_HOT_MIB`、`FNX_L2_WINDOW_BANKS`（既定 2）、`FNX_L2_FOREIGN_MAX_BANKS`（既定 4）、`FNX_L2_BOOK`（OFF）、`FNX_L2_BURST_THREADS`、`FNX_L2_NATURALIZE`（OFF）／`FNX_L2_NATURALIZE_SRC`／`FNX_L2_NATURALIZE_QUOTA`（0） | 借用ピーク 22 バンク級 → window lease で 4 バンク以下（`docs/step1_unified_128m_bank_design.md` §5 の 1c 期待値どおり）。CRC-64/XZ 往復と L5 hot path 拒否はこの段で契約化 |
| **Step 2** | 12-21 09:32〜12-21 19:03（5 件） | 差分バンク（`LOWRANK_DELTA` / `ACTIVE_CHAN_DELTA` / `BITPLANE_SLICE`）を**切れる・載せられる・運べる**ようにする | `FNX_L2_NAT_DELTA`（OFF）、`FNX_PF_DELTA_SWAP`（OFF・`l2_evac_book.hpp:813`）／`FNX_PF_DELTA_SWAP_ROWS`／`FNX_PF_DELTA_SWAP_MIB` | 帰化席への 1 行ずつの delta 着席、広い行の 3 分節読込、基底＋差分での OCuLink 差分スワップ会計 |
| **Step 3** | 12-22 00:39〜12-22 18:33（14 件） | Prefill 側で**基底＋差分を出力点で加算**（方式 C）。非着席 streamed 行へ拡張し、3 タグをそろえる | `FNX_PF_DELTA_FOLD`（OFF）、`FNX_PF_DELTA_FOLD_MIB`／`FNX_PF_DELTA_FOLD_RANK`／`FNX_PF_DELTA_FOLD_SRC` | `run/20261222-164200`（3b-3）で 8 pass 完全一致、`run/20261222-184232`（3b′・PR #13 統合前）で **PASS 92 / WARN 17 / FAIL 0**、`travels 21224 < plain 21242 MiB`。ビルド MD5 `7eb606540e4b51cf0e62c7dc9229582f`（のち本番へ昇格） |
| **Step 4a** | 12-22 21:21（`ce33da9bf`） | `tier_catalog` を**エンジン起動側へ接続**（24,576 行の `global_row → Asset / BankRef` 解決表・L5 hot path 拒否） | `FNX_L4_CATALOG=<manifest 群>`（未設定で OFF・`engine/src/split/src/l4_catalog.hpp:64`） | `run/20261223-070657` でエンジン動作は正常（`l4cat: load:` 516 行解決・L5 拒否 1）。FAIL 2 件はランナー期待値側の誤判定で、次ターンで根治 |
| **Step 4b** | 12-23 10:25〜13:33（3 件） | L2 arena の demote→promote 復元を **`.bank128` 1 発 `pread`** へ切り替え | `FNX_L4_BANK_FILL`（OFF・`l4_bank.hpp:74`、`FNX_L4_CATALOG` 有効時のみ動く二重門） | `run/20261223-210851`：2 枚 promote **724.6 ms（OFF）→ 672.3 ms（ON）**、全枚 promote OFF 14,775.1 → ON 16,840.0 ms（差 +2,064.9 ms・うち bank 計上 1,799 ms） |
| **Step 4c** | 12-23 15:02〜16:55（3 件） | Prefill の stream slot を **`.bank128` から 1 発 `pread`**（ゼロブートの GGUF 直読 48 GiB/pass を置換） | `FNX_L4_PF_BANK`（OFF・`l4_bank.hpp:92`） | `run/20261223-210851`：`l4fill: prefill:` **1,015 行 / 2,030 slice / 2,577.15 MiB / 11 枚**、硬い拒否 0、会計 `rows + GGUF == streamed` 一致、VmSwap 5,385,968 kB → 2,436,008 kB。代償は §1.2 |
| **Step 4d** | 12-23 20:03（`fccda301c`） | 差分バンク 3 タグを **同一 `tier_catalog` の第一級エントリ**化（手編集台帳なしで解決） | `FNX_DELTA_FROM_CATALOG`（OFF・`l4_catalog.hpp:81`） | `run/20261223-210851`：`l4delta:` 3 門（load 12 / fold 9 / naturalize 7 フィールド）が期待値と完全一致、手編集と **18 フィールド一致＋帰化 `15/33/0/0` 一致**、定常 `travels 21,188 < plain 21,242 MiB`、`prompt_ms 1,545.7 → 1,564.4 ms` |
| **Step 4e** | 12-23 21:03（`70b180fb0`） | `.bank128` 読込を **mutex の外**へ、drive に複数リクエストを見せる（`pread` 185 MiB/s 頭の対策） | 新規ノブなし（既存 3 ノブの動作域のみ拡張） | CPU ベンチ（`logs/tmp/s4j_io_bench.txt`）: mutex 8t 415 MiB/s → lock-free 8t **2,643 MiB/s**、cold 1t 202.7 → cold 4t 373.8 MiB/s。新規カーネル 0・`cuobjdump` 差分 0 行 |

### 1.2 最新実測 `logs/tmp/gatec_step1/run/20261223-210851` の一次値（`s4poff` / `s4pon` 等で裏取り済み）
- 判定: **PASS 107 / WARN 16 / FAIL 0**（`logs/tmp/gatec_step1/summary.txt` 最終行、および `logs/work.log` 末尾 `[GATEC] 完走`）。
- ビルド: Stage `854c52ce53377c7e9b2355154c45f907`／出荷 `7eb606540e4b51cf0e62c7dc9229582f`（`summary.txt` の `PASS ship_binary` / `PASS stage_binary`）。
- **Step 4b（`summary.txt:127` `PASS s4b_promote_ms`）**: promote 中央値 2 枚 **OFF 724.6 ms → ON 672.3 ms**。全枚 demote/promote は **OFF 14,775.1 ms → ON 16,840.0 ms**。ON 側の bank 計上は `s4bon/strata-tp.log:158-162` の集計で **17 ms + 1,782 ms = 1,799 ms**（100 行 / 253.91 MiB / 9 枚 open）。残差 +2,064.9 ms のうち 1,799 ms は bank 実測であり、4e 前の +2,019 ms（GGUF 側 566→476 MiB/s の追い出し）と較べて bank 外の過分は約 266 ms まで縮んだ。
- **Step 4d（`summary.txt:187-213`）**: 全項目 PASS。`l4delta: load:` 60 行（24 / 24 / 12）登録・**L5 delta 12 行を両 hot route で拒否**、`fold:` 48 行提示（`priced no smaller than their whole row` = 12 行を `not_worth` で自動辞退）、`naturalize:` 48 organ 解決、手編集台帳と **18 フィールド完全一致**、帰化内訳 `held/already/no_room/refused = 15/33/0/0` が 12a と 12b で同一、定常 pass `travels 21,188 < plain 21,242 MiB`（54 MiB 削減）、3 カーネル実発火（`k_delta_apply` 6 / `k_delta_apply_chan` 9 / `k_delta_apply_plane` 10・`not_worth 7`）、`VmSwap` 実質不変（5,942,736 kB → 5,942,052 kB）、`48/48 active`。
- **Step 4c**: `PASS s4c_bank_rows` / `PASS s4c_vmswap`。**`WARN s4c_prompt_ms`** が残る（`summary.txt:158`）。
  - `prompt_ms` 1,794 tok: **OFF 17,164.0 ms → ON 27,126.7 ms（+9,962.7 ms）**（`det_s4plongoff.stats` / `det_s4plongon.stats`）。
  - 内訳（Pass 2・`s4poff/strata-tp.log:182-183` vs `s4pon/strata-tp.log:186-187`）: `l2pf: slot rows prewarmed from the file` **7,161.1 → 11,714.3 ms（+4,553.2）**、`l2pf: slot rows cut and copied` **5,577.2 → 11,679.0 ms（+6,101.8）**。`cut and copied` 増分は `s4pon/strata-tp.log:174` の `l4fill: prefill: 503 row(s) and 1277.15 MiB … in 6173 ms` と符合（**約 207 MiB/s**）。
  - VmSwap は **5,385,968 kB → 2,436,008 kB（−2,949,960 kB）** で大幅改善（`POSIX_FADV_DONTNEED` 排出が効いている）。
  - **残課題（確定）**: `l2_pf.cu` の充填ループは 1 スレッドのまま（`l2_pf.cu:2085` の fan-out は `warm_row()` の WILLNEED を呼ぶが、行の cut & copy 自体は直列）。`drain_row()` が pass ごとに `.bank128` のページを回収するため、Pass 2 / Pass 3 も cold の単一スレッド帯域（約 200 MiB/s）に落ちる。`WILLNEED` の効果は desk ベンチで read 部 +22%（`logs/tmp/s4j_io_bench.txt`）にとどまり、advise 自体に 1.26 ms/row のコストがある。
- 安全: `Xid 0`（`run/20261223-210851/xid.txt`）、`47/47`〜`48/48 active`、本番 `8010 /health=200`、出荷バイナリ無傷。

## 2. コミット別詳細台帳（76 件・省略なし）

通し番号 `#N` は §0 で定義した順序（`git log --reverse` の oldest=1、total 11,604、HEAD = #11604）。`変更` 行は `git show --numstat -M` の実測（ファイル数・追加行・削除行）と、そのコミットが触ったディレクトリの内訳（上位 3 階層・件数）。`Gate` 行はコミットメッセージに記録された値のみを写し、記録がないものは「記録なし」と書く。

- 内訳: Step 0 / Step 1-boot = 22 件、Step 1 = 20 件、Step 2 = 5 件、Step 3 = 11 件、Step 4a〜4e = 9 件、main 側統合マージと Step 系列外取り込み = 9 件（合計 76 件）

### 2.1 Step 0 / Step 1-boot（起動計装・直接充填・zero boot）

**#11532 `9cfdf7478`** ／ 2026-12-18 23:33
- 件名: `feat(engine): a start-up ruler prints where the load spent its seconds`
- 変更: 6 files / +233 −0（engine/src/split/src(5) ・ engine/src/split/tools(1)）
- 要点: Step 0。`src/load_trace.hpp` を新規追加し、`FNX_LOAD_TRACE`（既定 OFF・`--load-trace` CLI）で 17 点の起動計装。`fnx: loadtrace: <phase> <ms> ms (cumulative <ms> ms)` を位相ごとに印字し、1 行に出来ない小計は名前で積み上げて stage 末で dump するため、位相行とカウンタ行が ms 単位で一致する。
- Gate: `cuobjdump --dump-resource-usage -arch sm_75` = 7,516 行ベースラインと差分 0 行、ELF sm_75 33 / sm_120 34 不変。このコミット自体のビルド MD5 記録はメッセージになし（次 `120ff1016` に 81b259c2d61c6c8afe683e182711861e）。

**#11533 `120ff1016`** ／ 2026-12-19 00:09
- 件名: `feat(engine): an expert the cards never wanted is filled from the file, not through a card`
- 変更: 5 files / +668 −46（engine/src/split/src(3) ・ engine/src/split/CMakeLists.txt(1) ・ engine/src/split/tools(1)）
- 要点: Step 1-boot。`src/expert_fill.hpp` を新規追加し、カードが要求しなかった cold expert を GGUF mapping から page-locked 領域名へ直接充填（`FNX_COLD_DIRECT_FILL` 既定 OFF）。VRAM 往復で二重に運ばない。
- Gate: 新ビルド MD5 `81b259c2d61c6c8afe683e182711861e`（出荷 `be010722c61204a23465535f3016114b` は無傷）。Gate A 18 本中 17 PASS（`card_check_test` のみ既存・GPU 要り）。

**#11534 `2d276b5a1`** ／ 2026-12-19 00:46
- 件名: `fix(engine): the first card's FF slice starts at 0, and a guard that read that 0 as nothing left every layer of it`
- 変更: 3 files / +251 −40（engine/src/split/src(2) ・ engine/src/split/tools(1)）
- 要点: `FNX_COLD_DIRECT_FILL=1` の 2 card 起動で card 0 の 48 層すべてがこぼれていた真因（最初の card の FF slice 起点が 0）を修正し、0 を「残り無し」と読んでいた番人を是正。
- Gate: コミットメッセージにビルド MD5 の記録なし。

**#11535 `fd4a9c3ba`** ／ 2026-12-19 00:59
- 件名: `feat(engine): the start-up ruler cuts the tier's setup into the parts that spent its seconds`
- 変更: 2 files / +50 −0（engine/src/split/src(2)）
- 要点: `FNX_LOAD_TRACE=1` の実測で 1 行の中に 33.9 s（比較対象 0.17 s）が隠れていた `l2::setup` を、arena 確保 / 充填 / selftest の 4 分部へ分解して印字。
- Gate: 新ビルド MD5 `66cf7dc09573e42c4aff8692b861c053`（基準 `da9d050a95a382be44a7a7c1355e04a3` と差分 0 行、ELF sm_75 33 / sm_120 34 不変）。

**#11536 `ab589ab91`** ／ 2026-12-19 02:37
- 件名: `feat(engine): the start-up ruler cuts the selftest into the four parts of its wait`
- 変更: 2 files / +27 −0（engine/src/split/src(2)）
- 要点: selftest（host fold / device fold / compare）へ計装を追加。同一 5.62 GiB で 52,560.9 ms と 29,862.1 ms が 1 行に閉じていた実測を分部化。
- Gate: 新ビルド MD5 `dd932ea8415dabf75de53155722210a6`（基準 `da9d050a95a382be44a7a7c1355e04a3` 差分 0 行）。

**#11537 `bacde06d0`** ／ 2026-12-19 02:51
- 件名: `fix(engine): the fold keeps its running pair to itself, and a load stops paying a cache line for it`
- 変更: 4 files / +429 −98（engine/src/split/src(2) ・ engine/src/split/CMakeLists.txt(1) ・ engine/src/split/tools(1)）
- 要点: 5.62 GiB の fold に 109〜190 MB/s（同じ link を host→card なら 165.2/169.3 ms = 36.81/35.92 GB/s）しか出ていなかった原因を、running pair を共有していた畳み側の cache line 支払いと特定して是正。
- Gate: 新ビルド MD5 `0b56ee4dc01d009b41758d33e8be3a5e`（基準差分 0 行）。

**#11538 `cb769eafa`** ／ 2026-12-19 04:39
- 件名: `feat(engine): a tier may open with empty seats, and an empty seat never hands out a null`
- 変更: 8 files / +613 −30（engine/src/split/src(6) ・ engine/src/split/CMakeLists.txt(1) ・ engine/src/split/tools(1)）
- 要点: `FNX_ZERO_BOOT`（既定 OFF）導入。ルーティング済み expert の実体を読まずに L1/L2/L3 の VRAM・VA・meta 表だけ作り、空席は null を配らない契約で開く。
- Gate: コミットメッセージにビルド MD5 の記録なし（`cuobjdump` 差分 0 行の記載あり）。

**#11539 `cef5076ce`** ／ 2026-12-19 05:21
- 件名: `feat(engine): a cold expert is cut from the file into page-locked room the first time anything asks for it`
- 変更: 6 files / +923 −34（engine/src/split/src(4) ・ engine/src/split/CMakeLists.txt(1) ・ engine/src/split/tools(1)）
- 要点: zero boot の空席へ、実行時に初めて要求された時点で file から実体を cut して page-locked 領域へ入れる経路（`Engine::arena_refill` 経由）を追加。
- Gate: コミットメッセージにビルド MD5 の記録なし。

**#11540 `76e08c775`** ／ 2026-12-19 11:03
- 件名: `feat(engine): a reader with no other answer waits for its row, and a cold row is cut for the stage that needs it`
- 変更: 11 files / +1088 −43（engine/src/split/src(6) ・ engine/src/split/tools(4) ・ engine/src/split/CMakeLists.txt(1)）
- 要点: cold pool が「他の thread が同じ行を充填中」に Later を返す挙動を、席を空で残せる refill とは逆に、待たなければならない読者側では待機へ変えた（`FNX_ZERO_BOOT_HYDRATE` 系）。
- Gate: コミットメッセージにビルド MD5 の記録なし。

**#11541 `bfe1b3220`** ／ 2026-12-19 11:46
- 件名: `feat(engine): a zero boot keeps the model's pages, locks its whole allowance at once, and warms on whole windows`
- 変更: 5 files / +198 −18（engine/src/split/src(4) ・ engine/src/split/tools(1)）
- 要点: zero boot の起動が、捨てることが確定している重みコピーを買うやめ、allowance を一括 lock し、window 単位で warm するようにした（`FNX_ZERO_BOOT_WARM_TOKENS`）。
- Gate: コミットメッセージにビルド MD5 の記録なし。

**#11542 `a677ef00c`** ／ 2026-12-19 14:10
- 件名: `fix(engine): a tier with nothing of the model in host RAM still comes up when a zero boot put it there`
- 変更: 1 files / +20 −6（engine/src/split/src(1)）
- 要点: `l2_offload.cu:2667` が候補リストへ「tier に用があるか」を訊き、zero boot は意図的に空リストで答えるため tier が起き上がらなかった件を修正。
- Gate: コミットメッセージにビルド MD5 の記録なし。

**#11543 `ac8be5adb`** ／ 2026-12-19 14:11
- 件名: `fix(engine): a zero boot warms without buying rows it throws away, and stages every pass it has to answer`
- 変更: 6 files / +547 −21（engine/src/split/src(5) ・ engine/src/split/tools(1)）
- 要点: 空席起動で生じた 2 件（warm-up が捨てる行を買っていた / 短い pass が答えるべき pass を stage に載せていない）を実測に対して修正。
- Gate: コミットメッセージにビルド MD5 の記録なし。

**#11544 `d24280b6c`** ／ 2026-12-19 17:49
- 件名: `fix(engine): a wide layer streams in more than one slot instead of being dropped`
- 変更: 5 files / +594 −33（engine/src/split/src(3) ・ engine/src/split/CMakeLists.txt(1) ・ engine/src/split/tools(1)）
- 要点: zero boot Gate C の論点 1。`l2pf` pass が 1 層を丸ごと諦め、card 側 stage が行き先の無い行を拒否していたため、広い層を複数 slot で stream するようにした。
- Gate: 新ビルド MD5 `6e3aaa056b7c1abc7c14928b2a86cb6b`（ELF sm_75 33 / sm_120 34 不変）。

**#11545 `8affc51a5`** ／ 2026-12-19 18:19
- 件名: `fix(engine): a zero boot warms without buying rows it throws away, and refills its tier while idle`
- 変更: 8 files / +560 −10（engine/src/split/src(6) ・ engine/src/split/CMakeLists.txt(1) ・ engine/src/split/tools(1)）
- 要点: zero boot の取りこぼし 2 件（実行してみないと見えないもの）を修正。`FNX_L2_BANK_MIB` をこの段で導入。
- Gate: コミットメッセージにビルド MD5 の記録なし。

**#11546 `4b074a523`** ／ 2026-12-19 20:20
- 件名: `fix(engine): a zero boot sizes its overflow for the rows it actually reads`
- 変更: 4 files / +241 −13（engine/src/split/src(2) ・ engine/src/split/CMakeLists.txt(1) ・ engine/src/split/tools(1)）
- 要点: zero boot Gate C の 400 番はノブ不足ではなく 2 つのカウントの不一致だと特定。prompt pass が最終層の routed expert を読まない前提で overfulow を実際の行数でサイズした。
- Gate: コミットメッセージにビルド MD5 の記録なし。

**#11547 `3253fc362`** ／ 2026-12-19 21:32
- 件名: `fix(engine): a zero boot hands the pages it streamed back, and comes back for its empty seats`
- 変更: 10 files / +720 −12（engine/src/split/src(7) ・ engine/src/split/tools(2) ・ engine/src/split/CMakeLists.txt(1)）
- 要点: zero boot は page-locked な原本を持たないので、pass ごとに 46.84 GiB を model の GGUF mapping から読み直していた。読んだページを返す `FNX_ZB_DRAIN`（`FNX_ZB_DRAIN_FLOOR_MIB`）と空席回収を追加。
- Gate: コミットメッセージにビルド MD5 の記録なし。

**#11548 `5b82ef88d`** ／ 2026-12-19 23:40
- 件名: `fix(engine): a zero boot refills every pool on both cards, and hands back what it read`
- 変更: 4 files / +311 −59（engine/src/split/src(2) ・ engine/src/split/tools(2)）
- 要点: 直前の idle refill が L1 席を 1 つも配置していせず、decode が全 expert で file へ逆戻りしていた。両 card の全 pool を refill し、読んだページを返すようにした。
- Gate: コミットメッセージにビルド MD5 の記録なし。

**#11549 `c90b52cdb`** ／ 2026-12-20 00:44
- 件名: `fix(engine): a zero boot reads its rows in parallel and hands pages back`
- 変更: 11 files / +573 −49（engine/src/split/src(7) ・ engine/src/split/tools(3) ・ engine/src/split/CMakeLists.txt(1)）
- 要点: zero boot の pass が 48 層で 85〜90 s（99 tok = 179.6 s、pf10k は 300 s timeout）かかっていたのを、行読みを並列化（`FNX_ZB_CUT_THREADS` 既定 8・1..16）して_page 返却と併せて短縮。
- Gate: コミットメッセージにビルド MD5 の記録なし。

**#11550 `660b93fd0`** ／ 2026-12-20 01:09
- 件名: `style(engine): keep one zero_boot.hpp comment inside the file's width`
- 変更: 1 files / +4 −3（engine/src/split/src(1)）
- 要点: zero_boot.hpp のコメント 1 行をファイル幅へ収める style 修正のみ。
- Gate: ビルド非対象（コメントのみ）。

**#11551 `49e9ee67c`** ／ 2026-12-20 02:39
- 件名: `fix(engine): a zero boot splits its tiers and reads what neither holds`
- 変更: 12 files / +449 −29（engine/src/split/src(9) ・ engine/src/split/tools(2) ・ engine/src/split/CMakeLists.txt(1)）
- 要点: `k_zb1` が 27.9 s 起動・17.4 tok/s（全 expert ロード済みの対走 78.1 tok/s）で、99 tok が 69.19 GiB を読んでいた実測を受け、tier 分割と「どちらにも無い」行の読み方を修正。
- Gate: コミットメッセージにビルド MD5 の記録なし。

**#11552 `bfd10748f`** ／ 2026-12-20 04:57
- 件名: `fix(engine): a zero boot reads its tail once and hands pages back on swap`
- 変更: 7 files / +574 −44（engine/src/split/src(4) ・ engine/src/split/tools(2) ・ engine/src/split/CMakeLists.txt(1)）
- 要点: `l_zb1` は 27.5 s 起動でも 99 tok に 12.99 s（`l_zb0` は 3.85 s）払い、swap 7.40 GiB・major fault 1.77 M で終わっていた。tail を 1 回だけ読み、swap が出たらページを返す（`FNX_ZB_SWAP_FLOOR_MIB`）。
- Gate: コミットメッセージにビルド MD5 の記録なし。

**#11553 `00cb89e86`** ／ 2026-12-20 05:23
- 件名: `docs(engine): point the zero_boot tail note at the lines it means`
- 変更: 1 files / +2 −2（engine/src/split/src(1)）
- 要点: zero_boot の tail note が指していた `l2_pf.cu:921` / `prefill.cu:1419` が現行では `l2_pf.cu:916` と staging test であるため、行番号を実ソースへ合わせた（docs only）。
- Gate: ビルド非対象（コメントのみ）。出荷は `ece65b410c61389b9ebd60f27138be17`（メッセージ記載）。

（22 件）

### 2.2 Step 1 統一 128 MiB バンク（1a / 1b / 1c / 1d）

**#11554 `8703fdc53`** ／ 2026-12-20 07:13
- 件名: `docs: a unified 128 MiB bank manager for the five tiers`
- 変更: 1 files / +316 −0（docs/step1_unified_128m_bank_design.md(1)）
- 要点: `docs/step1_unified_128m_bank_design.md`（316 行）を新規追加。5 階層（L1/L2/L3/L4/L5）を 128 MiB バンクで統一する設計と Gate A/B/C 基準を確定。
- Gate: 設計書のみ（ビルド非対象）。

**#11555 `022f45bd4`** ／ 2026-12-20 10:37
- 件名: `feat(l2): name the banks so the coldest class leaves first`
- 変更: 6 files / +640 −11（engine/src/split/src(3) ・ docs/step1_unified_128m_bank_design.md(1) ・ engine/src/split/CMakeLists.txt(1)）
- 要点: Step 1a-i。バン クラス台帳と `pick_banks()` の追い出し順序を導入（`FNX_L2_BANK_CLASS` 既定 OFF・`FNX_L2_BANK_HOT_MIB`／`FNX_L2_WINDOW_BANKS` 既定 2／`FNX_L2_FOREIGN_MAX_BANKS` 既定 4）。クラス OFF では台帳に触れない。
- Gate: コミットメッセージにビルド MD5 の記録なし（Gate A 相当のデスクテスト追加）。

**#11556 `d869efea0`** ／ 2026-12-20 11:03
- 件名: `feat(l2): write down where an evacuated row can come back from`
- 変更: 4 files / +813 −1（engine/src/split/src(2) ・ engine/src/split/CMakeLists.txt(1) ・ engine/src/split/tools(1)）
- 要点: Step 1a-ii。退避した行の復元元を書き置く退避メタブック（`FNX_L2_BOOK`・`src/l2_evac_book.hpp`）と、home 別に束ねた復元バースト（`FNX_L2_BURST_THREADS`）を追加。
- Gate: コミットメッセージにビルド MD5 の記録なし。

**#11557 `78e7f1c80`** ／ 2026-12-20 11:15
- 件名: `docs: the evacuation book as it was built, and the gates the numbers belong to`
- 変更: 1 files / +9 −0（docs/step1_unified_128m_bank_design.md(1)）
- 要点: 退避メタブックを as-built で設計書へ書き戻し、数値が属する Gate を明記。
- Gate: 設計書のみ。

**#11558 `ff895a335`** ／ 2026-12-20 14:01
- 件名: `feat(l2): hand the read-ahead's pages back, and say which class holds which bank`
- 変更: 9 files / +365 −16（engine/src/split/src(4) ・ engine/src/split/tools(3) ・ terminal/serve/server.py(1)）
- 要点: Step 1b 後続。`burst_warm()` が promote で切る前の GGUF ページに触れたまま返さなかった問題を是正し、どのクラスがどのバンクを持つかが `L2STATUS` に出るようにした。
- Gate: 新ビルド MD5 `201626db75ef59a4050fda317d469855`（記録のみ・出荷 `ece65b410c61389b9ebd60f27138be17` は不変）。

**#11559 `b7299b9fe`** ／ 2026-12-20 14:07
- 件名: `feat(split): a 128 MiB bank that says what it is, and an index that can be checked`
- 変更: 3 files / +2092 −1（engine/src/split/CMakeLists.txt(1) ・ engine/src/split/src(1) ・ engine/src/split/tools(1)）
- 要点: Step 1b-i。`src/bank128.hpp` 新規（2,092 行）。128 MiB バンク自身が何を載せるかを言い、`.idx` が検証できる契約（CRC-64/XZ・`format_tag`・行 geo）を定義。
- Gate: コミットメッセージにビルド MD5 の記録なし。

**#11560 `412b1e0f5`** ／ 2026-12-20 14:52
- 件名: `feat(split): one ledger for both drives, and the one question the hot path asks`
- 変更: 4 files / +1475 −4（docs/step1_unified_128m_bank_design.md(1) ・ engine/src/split/CMakeLists.txt(1) ・ engine/src/split/src(1)）
- 要点: Step 1b-iii。`src/tier_catalog.hpp` 新規。NVMe/HDD を 1 つの台帳へまとめ、hot path が訊く 1 問（この行を今の席から出せるか）と `route_allows()` の L5 拒否を定義。
- Gate: 新ビルド MD5 `9858649e8248d9be5cee019c7c939024`。出荷 `ece65b410c61389b9ebd60f27138be17` は運用者が昇格するまで据え置き。

**#11561 `411af0cf5`** ／ 2026-12-20 15:19
- 件名: `fix(split): the archive answers to three ways, and a promise is not a fourth`
- 変更: 3 files / +52 −22（docs/step1_unified_128m_bank_design.md(1) ・ engine/src/split/src(1) ・ engine/src/split/tools(1)）
- 要点: Step 1c 境界修正（運用者要求）。prefill batch が「hand すれば読める」と約束すれば HDD 資産を読める唯一の route のまま残っていたため、3 通りの答えに整え、約束を 4 番目の答えにしない。
- Gate: コミットメッセージにビルド MD5 の記録なし。

**#11562 `6245e1e8c`** ／ 2026-12-20 16:25
- 件名: `feat(split): one pread answers a row the file already cut`
- 変更: 4 files / +978 −6（engine/src/split/src(2) ・ engine/src/split/CMakeLists.txt(1) ・ engine/src/split/tools(1)）
- 要点: Step 1c-i。`.idx` 実リーダーと `fill_row()` の `BANK128` 分岐を追加。切済み 128 MiB 資産の行を 1 発 `pread` で答える。
- Gate: 新ビルド MD5 `f8e70cd5489ff1ef8606a34d0778f4d8`（出荷 `ece65b410c61389b9ebd60f27138be17` は無傷）。

**#11563 `c2cdd794c`** ／ 2026-12-20 17:03
- 件名: `feat(split): a tool cuts the banks, and the ledger is written out of the banks`
- 変更: 4 files / +2859 −1（engine/src/split/tools(2) ・ engine/src/split/CMakeLists.txt(1) ・ engine/src/split/src(1)）
- 要点: Step 1c-ii。`src/bank_split.hpp` + `tools/bank_split_main.cpp`（2,859 行）で 128 MiB 分解 CLI と L5→L4 昇格を追加し、台帳をバンク側から書き出す。
- Gate: 新ビルド MD5 `d230e042099ef6524663f4fdd25b0705`。デプロイはしていない（出荷 `ece65b4…`）。

**#11564 `375a3fd4a`** ／ 2026-12-20 17:17
- 件名: `feat(split): the arena remembers whose banks it lent, and says so on one value`
- 変更: 7 files / +266 −11（engine/src/split/src(3) ・ engine/src/split/tools(2) ・ terminal/serve/server.py(1)）
- 要点: Step 1c-iii。`L2STATUS` に tenant を露出し、arena が「誰のバンクを貸したか」を 1 つの値で答えるようにした。
- Gate: ビルド MD5 `cd0f4f88c67dcd67221277e557fc9c42`（出荷 `ece65b4…` は不変）。

**#11565 `bd9447b07`** ／ 2026-12-20 17:36
- 件名: `feat(split): a window borrows two banks at a time and hands them back`
- 変更: 4 files / +716 −14（terminal/serve/images.py(1) ・ terminal/serve/l2_window.py(1) ・ terminal/serve/server.py(1)）
- 要点: Step 1c-iv。Illustrious コア／教師（CLIP）の 128 MiB スライディングウィンドウ。1 語で部屋を訊いていた外部コアへ、2 枚ずつ借りて返す window lease を渡した。
- Gate: ビルド MD5 `cd0f4f88c67dcd67221277e557fc9c42`（出荷不変）。

**#11566 `01d01b559`** ／ 2026-12-20 17:44
- 件名: `docs(step1): the design reads back what the four steps built`
- 変更: 1 files / +33 −1（docs/step1_unified_128m_bank_design.md(1)）
- 要点: Step 1 の 4 手順が作ったものを設計書が as-built で読み返し、Gate C の事実を補正。
- Gate: 設計書のみ。実測値として ELF 33/34・ビルド MD5 `cd0f4f88c67dcd67221277e557fc9c42` を記録（出荷 `ece65b4…` は昇格しない）。

**#11567 `cdc7455dc`** ／ 2026-12-20 18:22
- 件名: `feat(serve): a voice walks the two banks a picture already borrows`
- 変更: 3 files / +665 −6（terminal/serve/audio.py(1) ・ terminal/serve/l2_window.py(1) ・ terminal/serve/test_audio_window.py(1)）
- 要点: Step 1d 音声側。絵がすでに借りている 2 バンクを音声も歩く、というwindow 共有を `terminal/serve/audio.py` 側へ接続。
- Gate: ビルド MD5 `cd0f4f88c67dcd67221277e557fc9c42`（出荷不変）。

**#11568 `7fff01ecf`** ／ 2026-12-20 18:50
- 件名: `feat(split): a graduated organ buys a seat in the cards' own cache`
- 変更: 3 files / +1223 −1（engine/src/split/CMakeLists.txt(1) ・ engine/src/split/src(1) ・ engine/src/split/tools(1)）
- 要点: Step 1d 帰化の入口。卒業した organ（1 expert 分の重み）が card 自身の cache の席を買えるようにした（`FNX_L2_NATURALIZE`／`FNX_L2_NATURALIZE_SRC`／`FNX_L2_NATURALIZE_QUOTA` 既定 0）。
- Gate: コミットメッセージにビルド MD5 の記録なし。

**#11569 `e71bb62b3`** ／ 2026-12-20 19:01
- 件名: `feat(split): a delta bank may be written today and read in Step 2`
- 変更: 4 files / +227 −2（engine/src/split/src(2) ・ engine/src/split/tools(2)）
- 要点: Step 1d 予約口。`.idx` の `format_tag` に差分バンク 3 タグ用の枠を開け、「今日書いて Step 2 で読む」契約を確定。
- Gate: コミットメッセージにビルド MD5 の記録なし（host only・resource/ELF 不変と記載）。

**#11570 `37b3011f5`** ／ 2026-12-20 19:10
- 件名: `feat(split): a ledger's organs take the coldest seat, and the row they cost falls to the tier`
- 変更: 3 files / +188 −10（engine/src/split/src(2) ・ engine/src/split/tools(1)）
- 要点: 帰化 organ に最も冷たい席を与え、その代価で行を tier へ落とす順序を決めた（席は card のもの、という前提の_KEEP）。
- Gate: コミットメッセージにビルド MD5 の記録なし。

**#11571 `b49f4fc40`** ／ 2026-12-20 20:56
- 件名: `feat(split): a graduation's bytes land in the seat, at one boundary where nothing moves`
- 変更: 6 files / +784 −8（engine/src/split/src(4) ・ engine/src/split/tools(2)）
- 要点: 帰化の「バイトを席へ載せる」半分。`naturalize_seats()` を queue が空で最後の window が返った後の upkeep loop から走らせ、何も動かない 1 つの境界で 1 行ずつ書き込む（`FNX_L2_NATURALIZE_ROWS`）。
- Gate: コミットメッセージにビルド MD5 の記録なし。

**#11572 `3ee6f9bd0`** ／ 2026-12-20 20:56
- 件名: `docs(step1): the book reads back 1d, and Gate C gets one pass for the whole step`
- 変更: 1 files / +33 −0（docs/step1_unified_128m_bank_design.md(1)）
- 要点: 設計書 4.1 が設計のまま残っていた帰化契約を as-built に更新し、Gate C に Step 全体を通す 1 pass を追加。
- Gate: 設計書のみ。

**#11574 `72444e058`** ／ 2026-12-21 00:38
- 件名: `fix(serve): a tier whose banks were never named keeps the keys it always had`
- 変更: 2 files / +52 −24（terminal/serve/server.py(1) ・ terminal/serve/test_l2_tier.py(1)）
- 要点: Gate C Run 1 で `FNX_L2_BANK_CLASS` OFF（既定）なのに本番 8010 が答えない 2 keys（`bank_cls` = off、`bank_cls_hot_banks` = 0）を返していた。key 集合を diff する呼び出し側を壊さないよう、バンクが一度も名付けられた tier は従来の keys を保つ。
- Gate: コミットメッセージにビルド MD5 の記録なし（serve 側テスト）。

（20 件）

### 2.3 Step 2 差分バンクと帰化（2a / 2b / 2c）

**#11576 `b0d9546ab`** ／ 2026-12-21 09:32
- 件名: `feat(split): a delta bank says which rows it adds onto, and how they rebuild`
- 変更: 5 files / +2745 −2（engine/src/split/tools(2) ・ docs/step2_delta_naturalize_design.md(1) ・ engine/src/split/CMakeLists.txt(1)）
- 要点: Step 2a。差分バンクが「どの行へ加算するのか」「どう再構成するのか」を語れるようにする（`delta_decode.hpp` 等 2,745 行の新規契約と `docs/step2_delta_naturalize_design.md`）。
- Gate: コミットメッセージにビルド MD5 の記録なし。

**#11577 `37a3b61b7`** ／ 2026-12-21 13:28
- 件名: `feat(split): a delta lands in its seat -- one row at a time, on a quiet boundary`
- 変更: 10 files / +2079 −119（engine/src/split/src(5) ・ engine/src/split/tools(2) ・ docs/step2_delta_naturalize_design.md(1)）
- 要点: Step 2b。差分を席へ載せる（host 逐次・1 行ずつ・静かな境界）。`FNX_L2_NAT_DELTA`（既定 OFF）で、広い行の read と再量子化を着席へ接続。
- Gate: コミットメッセージにビルド MD5 の記録なし（resource 差分 0 行・7,516 行ベースラインと記載）。

**#11578 `c8bf29977`** ／ 2026-12-21 16:52
- 件名: `fix(split): a wide row is read as three segments, and a refusal speaks`
- 変更: 5 files / +1041 −84（engine/src/split/src(2) ・ engine/src/split/tools(2) ・ docs/step2_delta_naturalize_design.md(1)）
- 要点: Step 2b 実測修正。`run/20261221-134316` の Gate C で、広い行を 3 分節で読む必要と、拒否が黙っていたことを修正。
- Gate: 新ビルド MD5 `ed93f8fb17f6138288a849df4bf903d5`（記録のみ・出荷 `e6006de07384b49e83aeda803f49d3b0`）、ELF sm_75 33 / sm_120 34 / sm_120a 1 不変。

**#11579 `8cac61f29`** ／ 2026-12-21 18:12
- 件名: `feat(split): a row travels as a delta when its base is already home`
- 変更: 7 files / +1216 −21（engine/src/split/src(4) ・ docs/step2_delta_naturalize_design.md(1) ・ engine/src/split/CMakeLists.txt(1)）
- 要点: Step 2c。基底がすでに home にある行は差分で運ぶ（OCuLink 差分スワップ `FNX_PF_DELTA_SWAP` 既定 OFF・`l2_evac_book.hpp:813`）。
- Gate: 新ビルド MD5 `f1d7ec3181e2295a8e9f822ca0f5202c`（記録のみ・出荷 `e6006de…` 不変・8010 `/health=200`）。

**#11580 `c3ea7fa21`** ／ 2026-12-21 19:03
- 件名: `fix(split): a seat given back gives the ledger its word back too`
- 変更: 5 files / +240 −10（engine/src/split/src(3) ・ docs/step2_delta_naturalize_design.md(1) ・ engine/src/split/tools(1)）
- 要点: 返した席は差分台帳の言葉も返す（席の返却時に delta 台帳のエントリを整合させる）。
- Gate: コミットメッセージにビルド MD5 の記録なし。

（5 件）

### 2.4 Step 3 Prefill 方式 C（3a / 3b-1 / 3b-2 / 3b-3 / 3b′）

**#11584 `cc09279f0`** ／ 2026-12-22 00:39
- 件名: `feat(split): a difference is added where the answer is written, not carried across the link`
- 変更: 9 files / +2383 −6（engine/src/split/src(6) ・ docs/step3_delta_fold_design.md(1) ・ engine/src/split/CMakeLists.txt(1)）
- 要点: Step 3a。差分は link を越えて運ぶのでなく、**答が書かれる地点で加算**する（方式 C）。`FNX_PF_DELTA_FOLD`（既定 OFF）／`FNX_PF_DELTA_FOLD_MIB`／`FNX_PF_DELTA_FOLD_RANK` を導入。
- Gate: 新ビルド MD5 `7c8c39ae1a615a1476bcb09028c049a9`（記録のみ・出荷 `34b605623a3de9ec38cbdb20fc682acf` 不変・8010 `/health=200`）。`cuobjdump` は既存シンボル 0 行変更。

**#11585 `178f1e526`** ／ 2026-12-22 02:20
- 件名: `fix(split): a plan asks a row table it never sized, and a base is named by 16 digits`
- 変更: 6 files / +221 −56（engine/src/split/src(4) ・ docs/step3_delta_fold_design.md(1) ・ engine/src/split/tools(1)）
- 要点: `--step3a` 実機 1 巡目（`run/20261222-013741`）の FAIL 7 件をログから特定。行規模を測っていない行表を plan が訊いていた／基底は 16 hex で名乗る、の 2 点を根治。
- Gate: run `run/20261222-013741`（メッセージに記載）。

**#11586 `9fa205376`** ／ 2026-12-22 04:06
- 件名: `fix(split): a boot writes its first delta row before anybody sized the ledger`
- 変更: 5 files / +197 −25（engine/src/split/src(3) ・ docs/step3_delta_fold_design.md(1) ・ engine/src/split/tools(1)）
- 要点: 起動直後、台帳を誰 also サイズする前に最初の差分行を書いていた順序を修正。
- Gate: run `run/20261222-022247`。出荷 `6c8f612c3a638e9d2a78ba11ceab5890` は nothing placed（新ビルド MD5 はメッセージに判読不能な位置に 1 値のみ・未記録扱い）。

**#11587 `45d976599`** ／ 2026-12-22 04:09
- 件名: `docs(split): the fold design's line references follow the code it describes`
- 変更: 1 files / +6 −3（docs/step3_delta_fold_design.md(1)）
- 要点: 設計書の行参照を、コードを動かした後に実測し直して追従（`delta_fold.hpp` の `note_row:476` / `get_row:554` / `forget_row:564` / `mark_unusable:577` など）。
- Gate: docs のみ。

**#11588 `5515b4623`** ／ 2026-12-22 05:34
- 件名: `feat(split): a streamed row nobody seats can still travel as a base plus a difference`
- 変更: 6 files / +889 −31（engine/src/split/src(3) ・ engine/src/split/tools(2) ・ docs/step3_delta_fold_design.md(1)）
- 要点: Step 3b-1。誰も着席させない streamed 行も、基底＋差分で運べるようにする（`FNX_PF_DELTA_FOLD_SRC`）。
- Gate: 新ビルド MD5 `4ce2e03b537c0843dc8c6bc29a4619ba`（STAGE_MD5）／出荷 `6c8f612c…` 不変。run `run/20261222-041141`。

**#11589 `2ecd2ebed`** ／ 2026-12-22 08:37
- 件名: `fix(split): a ledger is read before the first prompt, and a pass says only its own numbers`
- 変更: 8 files / +332 −117（engine/src/split/src(5) ・ engine/src/split/tools(2) ・ docs/step3_delta_fold_design.md(1)）
- 要点: Step 3b-1 実測修正。台帳を最初の prompt の前に読み、pass は自分の数だけを出すようにした。
- Gate: 新ビルド MD5 `3c1f911353c3c3f5a98380226af60182`／出荷 `6c8f612c…` は読んで動かさず。run `run/20261222-074007`。ELF sm_75 34 / sm_120 35 / sm_120a 1。

**#11590 `3135244f7`** ／ 2026-12-22 08:38
- 件名: `docs(split): three words in the fold design were left in the wrong script`
- 変更: 1 files / +3 −3（docs/step3_delta_fold_design.md(1)）
- 要点: 設計書に残っていた日本語表記の誤記 3 ヶ所（ローマ字交じりの用語 2 と漢字 1）を日本語へ統一。コード変更なし・Gate なし。
- Gate: docs のみ。

**#11591 `56dcea35e`** ／ 2026-12-22 12:49
- 件名: `fix(split): one pass says its own numbers, and a masked difference adds itself too`
- 変更: 10 files / +1418 −83（engine/src/split/src(7) ・ engine/src/split/tools(2) ・ docs/step3_delta_fold_design.md(1)）
- 要点: Step 3b-2。① `naturalize` が `swap` 台帳へ載せた `fold` 未対応タグを `delta` 計上していた会計ズレを、同一 pass の `fold_plan()` を唯一の真実源として根治 ② `ACTIVE_CHAN_DELTA` を tier Prefill の streamed 行へ疎適用。
- Gate: 新ビルド MD5 `258048f4a8c7c67f50bbf070c20cc181`（出荷 `strata-split-2-sm75` 不変）。Gate A `cpp_tests=42 pass=41`、Gate B は `logs/tmp/s2b3_res` を改訂基準に既存シンボル差分 0 行。

**#11592 `de5b02fc5`** ／ 2026-12-22 16:17
- 件名: `fix(split): this pass's fold answers for the row, and a steady pass gets asked for`
- 変更: 4 files / +167 −16（engine/src/split/src(3) ・ engine/src/split/tools(1)）
- 要点: Step 3b-3。`swap 8 delta` と `fold: 7` が食い違った pass（`run/20261222-133005/s3bon:157-158`）を、この pass の畳みがその行に答える形へ同期し、定常 pass を尋ねるようにした。
- Gate: run `run/20261222-133005`。`cuobjdump -arch sm_75` 差分 0 行（`logs/tmp/s2b3_res` 比）。

**#11593 `9e1ece7c9`** ／ 2026-12-22 16:17
- 件名: `docs(split): the fold of a pass is the answer for that pass, and a steady pass is named`
- 変更: 1 files / +59 −0（docs/step3_delta_fold_design.md(1)）
- 要点: 設計書 §12 として、`run/20261222-133005` が実際に印字した値と「1 つの pass について 2 人の書き手が食い違う理由」を記録。
- Gate: ビルド `f2f1d7f01696db2f7e40c3bce18b0c47`（変更なし）、出荷 `6c8f612c…`。

**#11594 `5df5600c6`** ／ 2026-12-22 18:33
- 件名: `feat(split): a plane names what its bits are worth, and a pass prints its declines`
- 変更: 12 files / +1447 −68（engine/src/split/src(9) ・ engine/src/split/tools(2) ・ docs/step3_delta_fold_design.md(1)）
- 要点: Step 3b′。`BITPLANE_SLICE` に `.idx` 後方互換の `delta.scale` / `delta.unit` を与え、単位を名乗らせて 3 タグをそろえた。`fold_declined` の印字とパーサも同期。
- Gate: 新ビルド MD5 `7eb606540e4b51cf0e62c7dc9229582f`（出荷 `6c8f612c…` はまだ不変）。run `run/20261222-164200`。`mock_check.sh` 98 verdicts（6 件新規）。

（11 件）

### 2.5 Step 4a 〜 4e（catalog 接続・bank 実読み・差分棚・並列 read）

**#11596 `ce33da9bf`** ／ 2026-12-22 21:21
- 件名: `feat(split): a ledger says where a row sleeps, and the engine asks before it seats`
- 変更: 7 files / +1629 −4（engine/src/split/src(4) ・ docs/step4_unified_bank_catalog_design.md(1) ・ engine/src/split/CMakeLists.txt(1)）
- 要点: Step 4a。`tier_catalog.hpp` をエンジン起動へ接続。`FNX_L4_CATALOG`（`l4_catalog.hpp:64`・`static const char*` 規律）で manifest を読み、24,576 行の `global_row → Asset / BankRef` 解決表と `route_allows()` の L5（HDD）hot path 拒否を組み込み、壊れ台帳は fail-closed で GGUF 原本へ戻る。
- Gate: 新ビルド MD5 `d2aaeaa24a728aa1154371979face223`（出荷 `7eb60654…` 不変）。Gate A `cpp_tests=43 pass=42`・`build_diag_total 0`、Gate B は新規カーネル 0 で `cuobjdump` 差分 0 行。

**#11597 `78a6798c3`** ／ 2026-12-23 10:25
- 件名: `feat(split): the arena asks its ledger for a row, and one pread answers where a walk used to`
- 変更: 10 files / +2090 −20（engine/src/split/src(5) ・ engine/src/split/tools(3) ・ docs/step4_unified_bank_catalog_design.md(1)）
- 要点: Step 4b。L2 arena の充填・refill が台帳へ行を訊き、`BANK128`（L4 NVMe）を返す行は `expert_fill::fill_row_from_bank()` の 1 発 `pread` で戻す（`FNX_L4_BANK_FILL` 既定 OFF・`l4_bank.hpp:74`・catalog 有効時の二重門）。
- Gate: 新ビルド MD5 `cfa3feb56fefcf83ae9d1d102b432540`（出荷 `7eb60654…` 不変）。`--step4a --dry-run` 18 pass / 0 fail。

**#11598 `cd17bd155`** ／ 2026-12-23 12:51
- 件名: `fix(split): card zero always had a slice, and the arena asks its banks before the platter`
- 変更: 6 files / +337 −11（engine/src/split/src(3) ・ engine/src/split/tools(2) ・ docs/step4_unified_bank_catalog_design.md(1)）
- 要点: `run/20261223-104743` の FAIL 2 件を根治。card 0 は常に slice を持っていた（0 行扱いの誤り）ことと、arena が platter へ走る前にバンクへ訊いていないことを修正。`0 clean to the original file` の真因を file lane 判定側に特定。
- Gate: 新ビルド MD5 `10c8591c5b4536543b102aaf1429d208`（出荷 `7eb60654…` 不変）。run `run/20261223-104743`。

**#11599 `b15a348b0`** ／ 2026-12-23 13:33
- 件名: `fix(split): a promote says how many rows it brought home, and the answer names them`
- 変更: 5 files / +262 −9（engine/src/split/src(2) ・ docs/step4_unified_bank_catalog_design.md(1) ・ engine/src/split/tools(1)）
- 要点: `promote(mode=restore)` が何行を home へ帰したかを言い、答がそれを実名する（`l4fill: promote:` の集計印字と promote 応答の行数一致）。`--room-demote-all` の `all=true` と JSON フィールド名も統一。
- Gate: 新ビルド MD5 `6b413ea9d07f552a12ce9ae02f23d8af`（出荷 `7eb60654…` 不変）。run `run/20261223-125426`。Gate A 44 本中 43 pass。

**#11600 `d10131d6a`** ／ 2026-12-23 15:02
- 件名: `feat(split): a prompt pass asks its own banks, and a row is counted in one column`
- 変更: 4 files / +640 −44（engine/src/split/src(2) ・ docs/step4_unified_bank_catalog_design.md(1) ・ engine/src/split/tools(1)）
- 要点: Step 4c。Prefill pass が自分のバンクに訊く（`FNX_L4_PF_BANK` 既定 OFF・`l4_bank.hpp:92`）。streamed 行は 1 列で数える（`rows + gguf == streamed` / `reasons == gguf`）会計に変更。
- Gate: 新ビルド MD5 `da91c38c7d46ff8d0da0811960c331c2`。run `run/20261223-134504`。Gate A 44 本中 43 pass。

**#11601 `199244457`** ／ 2026-12-23 15:59
- 件名: `fix(split): the prompt's own door gets the table, and gate C boots where a file is read`
- 変更: 4 files / +201 −7（engine/src/split/src(2) ・ docs/step4_unified_bank_catalog_design.md(1) ・ engine/src/split/tools(1)）
- 要点: `run/20261223-151018` の FAIL 3 件を根治。prompt 自身の door に台帳を渡し、Gate C が「ファイルを読む状態」で boot するようにした（`FNX_ZERO_BOOT=1` 構成の選定と根拠を設計書へ記録）。
- Gate: 新ビルド MD5 `ba940afcbfe8a0747c4ae24931177d29`。出荷 `7eb60654…` 不変・8010 `/health 200`。run `run/20261223-151018`。

**#11602 `b7eaa1057`** ／ 2026-12-23 16:55
- 件名: `fix(split): a streamed slot says which card it fills, and a refusal stops being silent`
- 変更: 4 files / +282 −3（engine/src/split/src(2) ・ docs/step4_unified_bank_catalog_design.md(1) ・ engine/src/split/tools(1)）
- 要点: `run/20261223-160836` の「49,016 行が `0 row(s)`」の真因（streamed slot が埋める card を言わない `Piece` の `card`）を根治し、拒否が黙らなくなった。
- Gate: 新ビルド MD5 `3985b5d4b48f0b9b2907b69050677a77`。出荷 `7eb60654…` 不変。run `run/20261223-160836`。ELF sm_75 34 / sm_120 35 / sm_120a 1。

**#11603 `fccda301c`** ／ 2026-12-23 20:03
- 件名: `feat(split): the difference shelf is a ledger entry, and three tags answer from it`
- 変更: 9 files / +1479 −25（engine/src/split/src(5) ・ engine/src/split/tools(2) ・ docs/step4_unified_bank_catalog_design.md(1)）
- 要点: Step 4d。差分バンク 3 タグを同一 `tier_catalog` の第一級エントリ（独立 delta asset・`payload_class = DISTILL_RW`）へ昇格。`FNX_DELTA_FROM_CATALOG`（`l4_catalog.hpp:81`）で帰化台帳と fold 台帳を棚から解き、`l4delta:` 3 門を印字。
- Gate: 新ビルド MD5 `40679928747b5a907046242ba4891679`（出荷 `7eb60654…` 不変）。run `run/20261223-171244` で **PASS 68 / FAIL 0**。`mock_check.sh` 68 helper / 253 verdicts。

**#11604 `70b180fb0`** ／ 2026-12-23 21:03
- 件名: `perf(split): a bank row is read off the lock, and the drive sees more than one request`
- 変更: 6 files / +624 −107（engine/src/split/src(4) ・ docs/step4_unified_bank_catalog_design.md(1) ・ engine/src/split/tools(1)）
- 要点: Step 4e。`l4_bank.hpp` の 1 本の mutex が `decide()`・`pread`・CRC・gather を握っていたため全 thread で直列になっていた読みを、短い lease（memo 参照と 6 値の copy）→ lock 外 `pread`・gather（16 scratch bucket）→ 短い lease（加算）へ分割。memo は `std::atomic` span へ移し、`warm_row()` / `drain_row()` / `burst_warm()` / `burst_handback()` で page-cache を制御。
- Gate: 新ビルド MD5 `854c52ce53377c7e9b2355154c45f907`（出荷 `7eb60654…` 不変）。Gate A `cpp_tests=45 pass=44`・`build_diag_total=0`・python 9 suite 302 tests rc=0、Gate B `cuobjdump` 3,542 シンボル差分 0 行・新規カーネル 0。dry-run `--step4a/4b/4c` PASS 20 / `--step4d` PASS 28（WARN 0・FAIL 0）。CPU ベンチ `logs/tmp/s4j_io_bench.txt`。

（9 件）

### 2.6 main 側の統合マージと Step 系列外の取り込み

**#10942 `90313b11f`** ／ 2026-12-06 08:36
- 件名: `Merge pull request #6 from uta-kei02/feat/tp-0172-split1-installer`
- 変更: 1851 files / +179056 −500411（engine/third_party/strata-llama/ggml(587) ・ engine/third_party/strata-llama/src(223) ・ engine/tests/data/clean_p2(69)）
- 要点: Step 系列前の main 側取り込み（PR #6）。strata-split-1 対応・5 軸配置ソルバ・安全ランチャ番人を同梱。
- Gate: コミットメッセージにビルド MD5 の記録なし（upstream 由来の変更）。

**#11526 `61539d29c`** ／ 2026-12-17 03:31
- 件名: `Merge pull request #7 from uta-kei02/feat/integrate-xmoe-rw`
- 変更: 2222 files / +603012 −31535（docs/bench-results/2026-12-06-community-r9700-qwen4-35b-a3b-ista-gsq-rco/mtp(68) ・ engine/src/ling32/metal(68) ・ docs/bench-results/2026-12-05-community-rx-9070-xt-linux-hip/standard-v1(56)）
- 要点: Step 系列前の main 側取り込み（PR #7）。`xmoe_rw` を git subtree で同梱し、Strata-TP 独自の表紙を付与（追加機能はすべて既定 OFF）。
- Gate: コミットメッセージにビルド MD5 の記録なし。

**#11531 `43cf6cb40`** ／ 2026-12-17 21:31
- 件名: `Merge pull request #8 from uta-kei02/fix/l2-relay-undo-and-park-release`
- 変更: 16 files / +1655 −121（engine/src/split/src(8) ・ engine/src/split/tools(2) ・ engine/src/split/CMakeLists.txt(1)）
- 要点: Step 系列前の main 側取り込み（PR #8）。L2 `relay_picks` undo の SIGSEGV 修正と park block 解放の強化。
- Gate: コミットメッセージにビルド MD5 の記録なし。

**#11573 `3f55c1fed`** ／ 2026-12-20 22:00
- 件名: `Merge pull request #9 from uta-kei02/feat/boot-speed-trace-and-direct-fill`
- 変更: 38 files / +8713 −228（engine/src/split/src(22) ・ engine/src/split/tools(15) ・ engine/src/split/CMakeLists.txt(1)）
- 要点: PR #9 を main へ統合（Step 0 と Step 1-boot、22 コミット）。
- Gate: 統合コミット（メッセージにビルド MD5 の記録なし）。

**#11575 `96371d5c8`** ／ 2026-12-21 02:21
- 件名: `Merge pull request #10 from uta-kei02/feat/step1-unified-128m-banks`
- 変更: 34 files / +13695 −48（engine/src/split/src(14) ・ engine/src/split/tools(11) ・ docs/step1_unified_128m_bank_design.md(1)）
- 要点: PR #10 を main へ統合（Step 1 統一 128 MiB バンク、21 コミット）。
- Gate: 統合コミット（メッセージにビルド MD5 の記録なし）。

**#11581 `88099fb46`** ／ 2026-12-21 21:24
- 件名: `Merge pull request #11 from uta-kei02/feat/step2-delta-naturalize`
- 変更: 16 files / +7174 −89（engine/src/split/src(8) ・ engine/src/split/tools(4) ・ docs/step2_delta_naturalize_design.md(1)）
- 要点: PR #11 を main へ統合（Step 2 差分バンクと帰化、5 コミット）。
- Gate: 統合コミット（メッセージにビルド MD5 の記録なし）。

**#11582 `18e6f9b92`** ／ 2026-12-22 03:09
- 件名: `fix(split): a parked conversation takes the room before it takes the memory`
- 変更: 8 files / +611 −35（engine/src/split/src(5) ・ README_tp_opt.md(1) ・ engine/src/split/CMakeLists.txt(1)）
- 要点: Step 系列外の main 側修正（`fix/conv-cache-budget-order`）。park する会話数 GiB を、 allocator へ訊く前に部屋（L2 lease）から確保する順序へ是正。
- Gate: コミットメッセージにビルド MD5 の記録なし。

**#11583 `c69508c96`** ／ 2026-12-22 03:36
- 件名: `Merge pull request #12 from uta-kei02/fix/conv-cache-budget-order`
- 変更: 8 files / +611 −35（engine/src/split/src(5) ・ README_tp_opt.md(1) ・ engine/src/split/CMakeLists.txt(1)）
- 要点: PR #12 を main へ統合（park の部屋確保順序の修正）。
- Gate: 統合コミット。

**#11595 `a8990d9fe`** ／ 2026-12-22 19:08
- 件名: `Merge pull request #13 from uta-kei02/feat/step3-delta-fold`
- 変更: 18 files / +6788 −74（engine/src/split/src(12) ・ engine/src/split/tools(4) ・ docs/step3_delta_fold_design.md(1)）
- 要点: PR #13 を main へ統合（Step 3 方式 C 差分合成、14 コミット）。`origin` 上の `main` はこの SHA。
- Gate: 統合コミット。のち `7eb606540e4b51cf0e62c7dc9229582f` が本番 8010 へ昇格。

（9 件）

## 3. 追加した環境変数ノブ一覧（既定値・導入コミット・読み取り箇所）

読み取り箇所はこのリポジトリの現行ソース（`engine/src/split/`）を実際に grep して特定したものだけを載せる。すべて `static const char*` / `static const bool` / `env_safe()` のいずれかで 1 回だけ読み、不正値は既定へ倒す（`= 0` ではなく `= 1` ではない値はすべて OFF 扱い、`knob_says()` / `env_says()` は `"1"` 完全一致のみ ON）。

| ノブ | 既定値 | 導入コミット | 読み取り箇所 | OFF の契約 |
|---|---|---|---|---|
| `FNX_LOAD_TRACE` | OFF（`"1"` のみ ON） | #11532 `9cfdf7478` | `engine/src/split/src/load_trace.hpp:57` | 計測も印字もしない（呼び出し側に 1 分岐だけ残る） |
| `FNX_COLD_DIRECT_FILL` | OFF（既定 0） | #11533 `120ff1016` | `engine/src/split/src/model.cpp:941` | 従来どおり card 経由の充填 |
| `FNX_ZERO_BOOT` | OFF（`"1"` のみ ON） | #11538 `cb769eafa` | `engine/src/split/src/zero_boot.hpp:49` | 起動時に routed expert を読む（現行本番） |
| `FNX_ZERO_BOOT_HYDRATE` | 1（`FNX_ZERO_BOOT` の門の内側で有効） | #11540 `76e08c775` | `engine/src/split/src/engine.cu:1463`、`src/l2_offload.cu:4265` | zero boot 側 idle refill が走らない |
| `FNX_ZERO_BOOT_WARM_TOKENS` | 64（`warm_rows` 経由、上限 1100 / MAXT） | #11541 `bfe1b3220` | `engine/src/split/src/engine_common.cu:372` | warm prompt の大きさだけ従来 |
| `FNX_ZB_DRAIN` | 1（zero boot のページ返却） | #11547 `3253fc362` | `engine/src/split/src/zero_boot.hpp:432`（唯一の読み手は `src/model.cpp:2642`） | 0 にすると「read した page を常に返す」旧挙動 |
| `FNX_ZB_DRAIN_FLOOR_MIB` | 4096 | #11547 `3253fc362` | `zero_boot.hpp:443` | 0 で gate 無し（1 syscall も払わない） |
| `FNX_ZB_SWAP_FLOOR_MIB` | 0 | #11552 `bfd10748f` | `zero_boot.hpp:460` | VmSwap 側の条件を足さない |
| `FNX_ZB_CUT_THREADS` | 8（1..16 に clamp） | #11549 `c90b52cdb` | `zero_boot.hpp:480` | 行読みを並列化しない |
| `FNX_L2_BANK_CLASS` | OFF（既定 0） | #11555 `022f45bd4` | `engine/src/split/src/l2_bank_class.hpp:139` | クラス台帳に触れない（`l2_banks.cu:659` のコメントどおり） |
| `FNX_L2_BANK_HOT_MIB` | 0 | #11555 `022f45bd4` | `l2_bank_class.hpp:145` | hot クラスを作らない |
| `FNX_L2_WINDOW_BANKS` | 2 | #11555 `022f45bd4` | `l2_bank_class.hpp:152` | window lease の 1 回の借用枚数 |
| `FNX_L2_FOREIGN_MAX_BANKS` | 4 | #11555 `022f45bd4` | `l2_bank_class.hpp:160` | 外部コアの借用上限 |
| `FNX_L2_BOOK` | OFF（既定 0） | #11556 `d869efea0` | `engine/src/split/src/l2_evac_book.hpp:798` | 退避メタブックが空のまま＝burst 自体が動かない |
| `FNX_L2_BURST_THREADS` | 4 | #11556 `d869efea0` | `l2_evac_book.hpp:803` | burst の復元並列度 |
| `FNX_L2_NATURALIZE` | OFF（`"1"` のみ ON） | #11568 `7fff01ecf` | `engine/src/split/src/l2_naturalize.hpp:567` | 帰化（L1 着席）を行わない |
| `FNX_L2_NATURALIZE_SRC` | 未設定 | #11568 `7fff01ecf` | `l2_naturalize.hpp`（台帳パス） | catalog 未使用時の後方互換入口 |
| `FNX_L2_NATURALIZE_QUOTA` | 0（clamp あり） | #11568 `7fff01ecf` | `l2_naturalize.hpp:586` | 帰化席の定量枠を開かない |
| `FNX_L2_NAT_DELTA` | OFF（`"1"` のみ ON） | #11577 `37a3b61b7` | `l2_naturalize.hpp:577` | 帰化で差分合成しない |
| `FNX_PF_DELTA_SWAP` | OFF（既定 0） | #11579 `8cac61f29` | `engine/src/split/src/l2_evac_book.hpp:813` | 差分での運びをしない |
| `FNX_PF_DELTA_SWAP_ROWS` | 32 | #11579 `8cac61f29` | `l2_evac_book.hpp:829` | 1 pass の差分見込行数 |
| `FNX_PF_DELTA_SWAP_MIB` | 64 | #11579 `8cac61f29` | `l2_evac_book.hpp:839` | 差分予算 MiB |
| `FNX_PF_DELTA_FOLD` | OFF（`"1"` のみ ON） | #11584 `cc09279f0` | `engine/src/split/src/delta_fold.hpp:51` | 確保 0・登録 0・launch 0・印字 0 |
| `FNX_PF_DELTA_FOLD_RANK` | 既定値あり（`delta_fold.hpp:60` で読む） | #11584 `cc09279f0` | `delta_fold.hpp:60` | rank 上限を変えない |
| `FNX_PF_DELTA_FOLD_MIB` | `delta_fold.hpp:86` で読む | #11584 `cc09279f0` | `delta_fold.hpp:86` | fold の pinned 予算 |
| `FNX_PF_DELTA_FOLD_SRC` | 未設定 | #11588 `5515b4623` | `delta_fold.hpp:901` | catalog 未使用時の fold 台帳入口 |
| `FNX_L4_CATALOG` | 未設定で OFF（`:` 区切り manifest 複数） | #11596 `ce33da9bf` | `engine/src/split/src/l4_catalog.hpp:64` | 確保 0・stat 0・印字 0・挙動不変 |
| `FNX_L4_BANK_FILL` | OFF（catalog 有効時の二重門） | #11597 `78a6798c3` | `engine/src/split/src/l4_bank.hpp:74` | 確保 0・open 0・印字 0・GGUF 経路 1 バイト不変 |
| `FNX_L4_PF_BANK` | OFF（catalog 有効時の二重門） | #11600 `d10131d6a` | `l4_bank.hpp:92` | 上記と同様（prefill 側） |
| `FNX_DELTA_FROM_CATALOG` | OFF（catalog 有効時の二重門） | #11603 `fccda301c` | `l4_catalog.hpp:81` | 手編集 `graduates*.txt` / `fold_source*.txt` 経路が無傷のまま |

注: 同じ Step 系列で使った補助ノブ（`FNX_PF_TIMING`／`FNX_L2_PF_TIMING`、`FNX_L2_DEMOTE_RAM_FLOOR_MIB` など）は Step 0 以前から存在する既存ノブで、Gate C ランナーが実行条件として立てているものだけを上表から参照した。

## 4. 最終目標と Step 5〜7 への引き継ぎ

### 4.1 最終目標（このプロジェクトが到達しようとしている地点）
1. **ゼロブート**: 母艦 MoE は骨格（dense / attention / router とメタ表）だけをロードして起動する。
2. **発火駆動ロード**: 入力プロンプトの発火に応じて L4（SSD）／L5（HDD）の GGUF からエキスパートを直接読む。母艦と同一 GGUF 由来ならそのまま、別 GGUF 由来なら蒸留してから読む。
3. **L1 昇格時量子化の廃止**: 従来 L1 へ昇格する瞬間にやっていた量子化をやめ、**使った後の別推論時間・アイドル時間**に量子化＋LoRA 化して L4（SSD）へ保管する。
4. **ネイティブ復帰**: 次回以降はその行を「母艦と同 GGUF」として SSD からネイティブロードする。

### 4.2 Step 0〜4e で完成した基盤
- 計装（Step 0）: 起動と pass の秒を 1 ms 分解できる（以後の全 Step の判断根拠）。
- 空席起動と file 直読（Step 1-boot）: `FNX_ZERO_BOOT` で 27 秒台起動、cold 行は file → pinned 直接。
- バンク契約と目録（Step 1）: 128 MiB `.bank128` / `.idx` / `.manifest`、CRC-64/XZ、`tier_catalog`、L5（HDD）hot path fail-closed 拒否、128 MiB スライディングウィンドウ。
- 差分バンク（Step 2）: 3 タグ（`LOWRANK_DELTA` / `ACTIVE_CHAN_DELTA` / `BITPLANE_SLICE`）を切る・載せる・運ぶ。
- 方式 C（Step 3）: 基底＋差分を答の書かれる地点で加算。`travels` 会計と `swap delta == folded` の双方向一致。
- catalog 統一（Step 4a〜4d）: 24,576 行の `global_row → Asset` 解決表、L2 arena と Prefill stream slot の `.bank128` 実読み、差分バンクの catalog 第一級化（同一 `global_row` に通常と差分が共存）。
- I/O 規律（Step 4e）: `pread` を lock の外へ、16 scratch bucket、atomic memo、`WILLNEED` / `DONTNEED` の行単位制御。CPU ベンチで 8 thread 2,643 MiB/s（mutex 版 415 MiB/s）。

### 4.3 残課題（次ターン以降が引き受けるもの）
- **4c の充填並列化**: `l2_pf.cu:2085` 前後の prewarm fan-out は bank 行へ `warm_row()`（WILLNEED）を出すようになったが、行の cut & copy 自体は単一スレッド。`drain_row()` が pass ごとにページを回収するため Pass 2 / Pass 3 も cold 単一直列（約 200 MiB/s）に落ち、`prompt_ms +9,962.7 ms`（`run/20261223-210851`）が残る。`WILLNEED` 自体に 1.26 ms/row のコストがあるため、advise 粒度と `DONTNEED` のタイミングの調整が要る。
- **`docs/step4_unified_bank_catalog_design.md` §4 の 4d（未実施）**: 母艦全 48 層（397 banks）の `.bank128` 実 cut と NVMe/HDD 配置。現状 cut 済みなのは層 47（11 banks・512 行）のみ。
- **同 §4 の 4e（未実施）**: Decode / L1 側の方式 C（`FNX_DEC_DELTA_FOLD` 予定）。既存 `sm_75` decode カーネルの REG/STACK 差分 0 行と CUDA Graph 非破壊が条件で、新規独立 kernel のみ追加する形をとる。
- **名称のズレ（要注意）**: §4 の計画表では 4c = 差分 catalog、4d = 全 48 層 cut、4e = Decode 方式 C だったが、as-built では 4c = Prefill stream slot、4d = 差分 catalog、4e = I/O 最適化になった（§17 の見出しが as-built の 4e を示す）。§4 の 4d・4e はまだ手付かず。

### 4.4 Step 5〜7 の境界
| Step | 責務 | 必要なもの | 完了の定義 |
|---|---|---|---|
| **Step 5** | 動的カタログ（エンジン無停止の hot reload）＋ 発火駆動の L5（HDD）→ L4（SSD）ステージング | manifest 生成側（`bank_split`・`make_*_assets.py`）の世代更新と、`Catalog::refresh()`（`size + mtime` 1 stat/asset）の再実行口、昇格 queue | 稼働中に asset を追加・世代更新しても decode / prefill が止まらず、HDD 行は hot path で読まないまま SSD へ移動する |
| **Step 6** | 使用後・アイドル時間の非同期量子化＆LoRA（`.bank128`）結晶化ワーカー | 母艦と同 GGUF 化するための asset 生成（`delta.scale` / `delta.unit` を含む `.idx`）、L4 保管、catalog 編入 | L1 昇格時に量子化しない運用で、成長した expert が次回起動から SSD ネイティブロードになる |
| **Step 7** | 異 GGUF 発火ルーティング＋蒸留パイプライン統合 | 蒸留後ロードの契約（`xmoe_rw` 側の世代と base_digest 対応）、母艦解体のしきい値（threshold=3 級）とクラスタ一括読込 | 別 GGUF 由来の expert が発火時にだけ読み込まれ、母艦側の席が段階的に空く |

## 5. 未記録・要確認一覧（このレポートで埋められなかった一次値）

- 起動 Step 0 の実測 `84.3 s` という数字は `logs/work.log:9020-9023` と `9cfdf7478` のコミットメッセージ（"the lines between them are 84.3 s nobody can name"）由来。実測ログファイルそのものは `logs/tmp/boot_*` 系に散在しており、**どの 1 本のログのどの行かは一義的には未特定**（要確認）。
- 起動 Step 1-boot の最終実測（zero boot 27 秒台）はコミットメッセージ内の `k_zb1` / `l_zb1` 実測文（`49e9ee67c`、`bfd10748f`）由来で、対応する run ディレクトリ名はコミットメッセージに書かれていない。**run 名は未記録**。
- `9fa205376` の新ビルド MD5 はコミットメッセージ内での位置が判読しづらく（出荷 `6c8f612c3a638e9d2a78ba11ceab5890` と "nothing placed" の間に 1 値）、**新ビルドか出荷値かを確定できないため未記録**扱いにした。
- Step 1 の 1c / 1d で導入した serve 側 window（`terminal/serve/l2_window.py`）の実測ピーク値（22.4〜32 バンク → 4 バンク）は `docs/step1_unified_128m_bank_design.md` §5 の期待値記載どおりで、**実測 run 名は design doc 側にのみ存在**（本レポートでは期待値として引用した）。
- 4e 以降の Gate C（`run/20261223-210851`）はユーザーが実行したもので、Codex 側は GPU を占有していない。**本番 8010 への 4e 昇格は未実施**（稼働 MD5 は `7eb606540e4b51cf0e62c7dc9229582f` のまま）。
- 通し番号 #65〜#85 が upstream 史であること、短縮ハッシュ `72` 系の 20 件の中に Step 0 起点が無いことは実測で確認済み。「ユーザー記憶の 72」の最終的な出所は **推測**（§0.3 の 2 案）のまま。
