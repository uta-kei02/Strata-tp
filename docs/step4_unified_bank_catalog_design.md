# Step 4 設計書: 全エキスパートを 128 MiB バンクと `tier_catalog` で統一する

対象: `feat/step4-unified-bank-catalog`（基点 `main a8990d9fe`）。
前提: Step 1（統一 128 MiB バンク・退避メタブック）・Step 2（差分エンコーダとホスト復号）・
Step 3（方式 C の fold: `LOWRANK_DELTA` / `ACTIVE_CHAN_DELTA` / `BITPLANE_SLICE`）は `main` へ
マージ済みで、本設計はその上にのみ載る。Step 1/2/3 の挙動は変えない。
本ファイルの行番号は 4a 実装時点の実測（`rg -n` で機械確認）をそのまま書く。

## 0. 確定方針（ユーザー回答 5 点）

### 0.1 順序 — catalog を先に通し、全層 cut は 4b 以降

`tier_catalog` をエンジン起動へ接続し、24,576 行の解決表と原本 GGUF / 分解済み `.bank128` の
混在解決を先に成立させる（4a）。母艦全 48 層（397 banks / 46.84 GiB、3 節の実測）の実 cut は
4b 以降で進める。**catalog なしの cut は無い**順で積み、cut の前に「引ける台帳」を置く。

### 0.2 row 空間の正典 — `global_row = layer * NEXP + expert`

- エンジン内部の絶対座標は **`global_row = layer * NEXP + expert`（`0 .. 24,575`、`model.hpp:43`
  の `NL = 48` / `NEXP = 512`）を唯一の正典**とする。
- asset 単位は **1 層 1 asset（既存の層 47 展開 11 banks 等）と多層/全層 asset の両方**を受理する。
  ただし manifest / `.idx` の対応規則は次の 2 とおりを 1 つに絞らない:
  - asset が自前の `.idx` を **0 起点の層内 row 番号**で持つ場合 → `Asset::row_base`（新規フィールド、
    省略は 0）がその asset の第一行の `global_row` を宣言する。既存の `gatec-l47` 台帳は row 番号を
    `0..511` で書いており（`logs/tmp/gatec_step1/plans/gatec-l47.manifest`）、`row_base = 24064`
    を持つようになったときだけ同じ数字が絶対行になる。
  - asset がすでに **絶対 row 番号**で `.idx` を持つ場合 → `row_base` を書かない（= 0）。
- 解決式は **`global_row = asset.row_base + idx.row_id`**（`l4_catalog.hpp:20`）。4d の差分照合と
  二重管理にはしない（差分 asset も同じ絶対行空間に載る。5 点の 5 参照）。

### 0.3 帰化時の L1 定員・追い出し — 二段構えを維持

帰化（`DISTILL_RW`）で席を書くとき的顺序は変えない: **hot 順の末尾との交換**（Step 1 設計）＋
**`DISTILL_RW` 占有上限の明示 clamp**（`l2_bank_class.hpp` の tenant 枠）の二段構えを維持する。
4a はこのどちらのルールも触らず、**席を書く前にその行の home を問う**だけを追加する（2.7）。

### 0.4 Decode の正典 — 4a〜4d は Step 2b の再量子化席

- 4a〜4d では **Step 2b の「1 回だけ再量子化して L1 席へ着席」が Decode の正典**のまま。
  優先するのは **L2/L3 の読み出し元をバンクへ統一**すること（catalog が行ける行を `fill_row()` の
  bank seam 経由で読む）であり、Decode の算術ではない。
- Decode / L1 側の方式 C（Step 3 §7 の 3c 論点）は **4e として分離**して維持する。既存 `sm_75`
  Decode カーネルの REG/STACK 0 差分制約と CUDA Graph 非破壊は 4e まで持ち越す。

### 0.5 差分バンクの catalog 表現 — 独立 asset・同一マニフェスト第一級

- 差分バンクは通常バンクと**同居させない**。自己完結の **delta asset**（`payload_class = DISTILL_RW`、
  `format_tag = LOWRANK_DELTA | ACTIVE_CHAN_DELTA | BITPLANE_SLICE`）のまま、**通常エキスパートと
  同一个の `tier_catalog` マニフェストへ第一級エントリとして載せる**。
- これで `graduates.txt` / `FNX_PF_DELTA_FOLD_SRC` という**特例の手編集台帳**は、catalog を読む
  ための引数へ縮まる（4c で本来の第一級経路へ移す。それまで 4a は両方読める状態を保つ）。
- **不変バンクの clean drop**（`xmoe_rw` 側 `2e852d3` の `clean_droppable`）と **`DISTILL_RW` の
  世代更新**は分離して維持する。世代更新中の delta asset を clean drop 対象にしない。

## 1. 現況の残存境界（生 GGUF 直読と `.bank128` / `tier_catalog`）

Step 4 着手時の read-only 棚卸しで確定した事実（`logs/work.log` の STEP4-AUDIT と同じ）。

- **(A) hot path は `.bank128` を 1 行も読んでいない。** 4a の作業ツリーでも `expert_fill::RowGeo::bank`
  を代入している箇所は **0 件**（`grep -rn '\.bank\b *=' src/` の答えは `delta_fold.hpp:952` /
  `engine.cu:2676` / `l2_banks.cu:1088` / `l2_evac_book.hpp:111` / `l2_naturalize.hpp:148` /
  `l4_catalog.hpp:305` だけで、いずれも別 struct の field 名が同じだけ）。bank seam を使う本番経路は
  無く、呼び手はすべて GGUF 幾何:
  `model.cpp:955 / 1056 / 1132 / 1352 / 2446 / 2502 / 2518`（初期ロードと L1/L2/L3 配置）、
  `l2_banks.cu:353 / 958 / 965`（demote/promote と `fill_from_file`）、
  `l2_offload.cu:4300-4320`（2Q 補充）、`l2_pf.cu:2050-2069`（stream slot 充填の `touch_row` /
  `fill_row`）、`prefill.cu:1912 / 1975`。
- **(B) `tier_catalog.hpp` は CLI 専用だった。** Step 4a まで engine 側の include は 0
  （`src/` で `tier_catalog.hpp` を読むのは `bank_split.hpp:50` と `bank128.hpp` 経由のみ）。
  `Catalog::add / refresh / find` は `tier_catalog.hpp:705 / 733 / 765`、route 表は
  `route_allows()` `tier_catalog.hpp:106-133`（`hdd` は `decode_hot` で常時拒否 `:116-119`、
  `prefill_batch` は pages-back の約束でも開かない `:121-130`）。**4a はこの 2 つ
  （`Catalog::refresh` の 1 stat/ledger と `route_allows`）を engine へ初めて接続する。**
- **(C) 差分バンクは operator の手編集 2 台帳。** `FNX_L2_NATURALIZE_SRC`
  （`l2_naturalize.hpp:525`、未知 key 即拒否 `:97-103`）と `FNX_PF_DELTA_FOLD_SRC`
  （`delta_fold.hpp:898`）。`Home::GgufSpan`（`l2_evac_book.hpp:34-45`）が GGUF 直結の核で、
  `l2_banks.cu:1100/1104/1111/1166-1168` が使う。`l2_offload.cu` / `l2_pf.cu` / `l2_dec.cu` は
  `Home` を 1 回も参照しない。`l2_evac_book.hpp:282` に
  「until a catalog step gives a GGUF row a key of its own」と残してあった钩が、まさに 4a の 2 節。
- **(D) Decode は arena 専用。** `l2_dec.cu:585`（arena 無しなら従来）、`:590` `FNX_L2_DEC`、
  `:594/:596-598` の Q8_0 拒否。bank 参照・差分参照は 0 → Step 3 の方式 C は Prefill にしか届いて
  いない（0.4 の 4e がここを埋める）。
- **(E) 統一の土台はすでにある。** `expert_fill.hpp` の `Bank`（`:55`）/ `BankRow`（`:43`）/
  `RowGeo::bank`（`:93-95`）/ `fill_row()`（`:200` が bank を优先）/
  `fill_row_from_bank()`（`:186` で `row_id`・`bytes`・`dtype`・`quant` を照合）/
  `read_spans()`（`:242`、**bank 幾何は span を返さない**＝ページ返却の約束が無い）。
  `bank128::Reader`（`open` / `index` / `verify_rows` / `read_row`）を 1 bank 1 本で使い回す実装
  （多重 lease 禁止）は `engine.cu:1756` の `NatBank::rd`、open が `engine.cu:1936`、読みが
  `engine.cu:2115 / 2135 / 2875`。ただしこれは**帰化と差分 note のために開く Reader**で、4b が欲しいのは
  これを層単位・catalog 起点へ拡張すること。
  → **4b/4c で新しく書くべき算術は 0 に近い。足りないのは「どの asset を引くか」だけ**だった。
  それが 4a の解決表である。

## 2. Step 4a の設計（`FNX_L4_CATALOG` 既定 OFF・非侵襲）

### 2.1 ノブ契約

| ノブ | 既定 | 意味 |
| --- | --- | --- |
| `FNX_L4_CATALOG` | 空（未設定＝OFF） | `:` 区切りで manifest（ledger）パスを並べる。読み込みは 1 度、その後は size/mtime が動いた台帳だけ再読（2.4） |

- **OFF 契約:** 未設定か空文字のとき、`l4cat::armed()` は `l4_catalog.hpp:65` の 1 回のポインタ
  検査で false を返す。`l4_note()` は最初の 1 行で return し、**台帳を開かない・stat しない・
  解表を確保しない・印字 0 バイト**。`l4_route_ok()` は何も尋ねずに `true`（＝従来の GGUF 読み）。
  確保されるもの 0、`mlock` 増 0、`cudaStreamCreate` 増 0。
- ON のときの確保は **解表 `rows_` 1 本だけ**: `NL * NEXP = 24,576` 個 × `sizeof(Answer) = 24 B`
  ＝ **589,824 B（0.56 MiB）**、heap の anonymous。pinned ではない。
- 1 つの台帳が壊れても run は落ちない（fail-closed は「行」ではなく「台帳」に対して働く、2.4）。

### 2.2 24,576 行の解決表（`l4_catalog.hpp`）

- 台帳を 1 本ずつ `tier::load_manifest` で読み（別 model_id の台帳は catalog に入れない）、
  asset ごとに `path_knob` / `idx_knob` を解決 → `stat` 1 回 → 記録 size と実 size を比べ →
  `load_idx` → `tier::check_asset`（`payload_crc64` 一致・index と ledger の対応）を通過したものだけ
  行を張る。
- 行の主張は `global_row = asset.row_base + idx.rows[k].row_id`。**先に named った ledger が勝つ**
  （second claim は `rows_conflict` に計上して行を取らない）。
- model の行数を超える row 番号は `rows_range` に計上（`rows_[24576]` は存在しない、`answer()` は
  nullptr）。ファイルが未マウントの asset は `payload_missing`（行は張る、`present = false`）。
  記録 size と実 size が食い違った asset は **drop**（`payload_stale`）で、その行は原本 GGUF に戻る。
- 集計は `Counts`（`l4_catalog.hpp:80-96`）の 15 項目。Gate C の 1 行はこの数値をそのまま印字する。

### 2.3 route gate — L5（HDD）を hot path から閉じる

`Ledger::route_ok(global_row, route, hand_back_pages, err)`（`l4_catalog.hpp:160-175`）は
`tier::Catalog::allow()` → `route_allows()`（`tier_catalog.hpp:106-133`）へそのまま落ちる。

| 状況 | 返答 |
| --- | --- |
| 表がその行を知らない（`bank == false`） | **allow**。従来の GGUF 読みそのもの |
| model に無い行番号 | **allow**。gate は byte を拒否するのであって arithmetic を拒否しない |
| nvme asset + どの route | allow |
| hdd asset + `RouteDecodeHot` | **refuse**（platter を decode miss で触らない） |
| hdd asset + `RoutePrefillBatch` | **refuse**。`hand_back_pages = true` でも開かない（`:121-130`） |
| hdd asset + `RoutePromote` / `RouteSplit` / `RouteCatalog` | allow（offline の読みは許されている） |

### 2.4 fail-closed と invalidation

- 台帳が読めん／壊れてる場合は **理由 1 行**（`fnx: l4cat: <boundary>: <why> -- every row keeps
  answering from the original`）を出して従来の GGUF 経路へフォールバックする。catalog が refused の対象であって、row は refused しない。
- `refresh()` は **ledger 1 本につき stat 1 回**（`tier_catalog.hpp:733`、size と second 精度の
  mtime を比べる）。動いた台帳だけ再読し、**1 本でも parse できなかったら commit しない**（`-1`）。
  parse できなかった pass は stamp を更新せず、次の boundary で再び `-1`（壊れた台帳が黙って
  正典へ昇格しない）。`-1` の間、engine の手前には**last good table** がそのまま残る。
- 印字は `say()`（`l4_catalog.hpp:344-354`）で **1 行＋initial refusal があるときだけ 2 行目**。
  OFF ではこの関数へ届かない。

### 2.5 engine 側の接线（`engine.cu`）

- `#include "l4_catalog.hpp"`（`engine.cu:20`）。
- `l4_state()` / `l4_note(at)` / `l4_route_ok(row, route, err)`（`engine.cu:186-226`）。
  `at` を渡すのは「load の line」と「naturalize の line」を分けるため。
- **load の末尾**（`engine.cu:1235-1236`）: `l4_note("load")`。`load_phase` の計測は armed のときだけ
  （OFF では trace の line 自体が増えん）。
- `Engine::fold_source_note()` → `l4_note("load hook")`、`Engine::naturalize_seats()` →
  `l4_note("naturalize")`。いずれも OFF では 1 test で return。
- naturalize の arm ループ（`engine.cu:2332-2360`）: 席を動かす前に
  `l4_route_ok(layer * NEXP + expert, RouteDecodeHot)` を尋ね、refuse された organ は
  `OUT_REFUSED`（`st.rows[k].why` に理由、`said = true` で二重印字なし）＋ `unplugged` 計数。
  印字は 16 件まで、残りは 1 行に集約。

### 2.6 Gate B の罠を踏まん規律

- `l4_catalog.hpp:60-63` の knob は **`static const char*`**。function-local の
  `static std::string` や `std::string::resize(n)` を `.cu` 側の TU に置くと、その TU が
  fatbin pull を増やす（`docs/step1_unified_128m_bank_design.md` §5、
  `docs/step3_delta_fold_design.md` §10.8 の既知罠）。`l4cat::Ledger` は members を持つクラスで、
  その members は engine TU で instantiate される（undefined symbol が link line を上らへん）ため、
  `l4_state()` の function-local static で置く。
- 4a は **新規 `__global__` を 1 つも追加せんの**で、Gate B は「既存 3,542 シンボル差分 0 行・
  追加 0 行」で合格となる（5 節）。

### 2.7 4a が「使う」答えと「使わん」答え

- 4a が実際に判断へ使うのは **route gate（2.3）だけ**（naturalize の席）。
- 解決表の残りの数（rows_bank / rows_present / stale ...）は **印字して観測させるだけ**。
  4b で `fill_row()` の bank seam をこの表へつなぎ、4c で catalog から差分バンクを引く。
  だから 4a の run は「何を言ったか」以外は何も変えん。

### 2.8 Gate C 資産（`logs/tmp/gatec_step1/make_l4a_assets.py`）

- Run 9b がエンジンへ渡すのは `:` 区切りで **2 枚だけ**。
  - `plans/l4a/l4a_anchored.manifest`: 既存 layer 47 のバンク 11 枚へ `row_base = 47 * 512 = 24064` を
    与えた版。エンジン絶対行は `row_base + .idx の row_id`（`tier_catalog.hpp:271-277`）。
    `row_base` を省いた旧台帳は 0 を意味したまま 1 バイトも変わらん（後方互換）。
  - うちバンク 1 枚（`0008`）だけを platter へ写す。payload は元と同一 crc のまま
    `${ZB128_HDD}/gatec-l4a/gatec-l47-0008.bank128` へ置き、`.idx` の `tier_hint` だけ `hdd` へ
    書き直して `idx_crc64` を封り直す（封い方は `bank128.hpp:778` の `seal_crc()`、エンジンの検査は
    `bank128.hpp:1248-1250`）。**書き場所も hdd ノブ配下でないと台帳が立たん**（`tier_catalog.hpp:486-490`
    は tier の言葉ではなく env knob の一致を見る）。
  - `plans/l4a/l4a_twin.manifest`: 「1 model 1 台帳」規則（`tier_catalog.hpp:713-718`）の実演用。
    **エンジンへは渡さん**（渡すと `already describes` で台帳ごと拒否され、`s4a_counts` の期待と衝突する）。
    `check_inputs.py` の語彙検査にだけ出す。
- 期待値は python が計算して 13 フィールドで印字し、runner が `say()` の 15 フィールド順へ写す。
  - python: `2 14 2 12 516 516 0 0 0 0 1 1 1`
  - engine 15 フィールド（`l4_catalog.hpp:344-357` の順）:
    `ledgers 2 / assets 14 / rows_bank 516 / rows_total 24576 / rows_present 516 / originals 2 /`
    `ledgers_refused 0 / assets_refused 0 / rows_range 0 / rows_conflict 0 / payload_missing 0 /`
    `payload_stale 0 / decode_refused 1 / prefill_refused 1 / stats 12`
  - `rows_total` は**モデルの行数**（`model.hpp:43` の `NL = 48` / `NEXP = 512`）で、台帳が知る行数では無い。
  - `stats 12` は `.idx` を持つ asset 12 枚だけ stat する勘（原本 GGUF 2 枚は表が number を持つので stat せんの）。
- veto は **1 席**。platter が答える行のうち expert 448（layer 47 → 絶対行 `47 * 512 + 448 = 24512`）を
  `plans/graduates.txt` が帰化 organ として要求するので、naturalize の arm が
  `l4_route_ok(row, RouteDecodeHot)` に拒否されて `OUT_REFUSED` になる（`engine.cu:2332-2360`）。
  実際にエンジンと同じ読み方をした probe（`logs/tmp/s4a_probe/l4_counts_probe.cpp`）は
  `row 24512` で `decode_ok = 0`、`decode refuses 1 / prompt batch 1` を返し、python の期待と
  1 フィールドもズレんかった（`run_gatec_step1.sh` の `s4a_veto` が同じ 1 席を見る）。
- runner パーサの落とし穴 2 つ（実装済み・`mock/mock_check.sh` に回帰ケースあり）。
  - 印字語 `l4cat` に **数字の 4** が含まれるので、`sed 's/.*l4cat: load: //'` で接頭辞ごと落としてから読む。
  - loadtrace のミリ秒は `engine: l4 catalog (...)` の **`)` の後**に続く。regex は
    `engine: l4 catalog[^)]*\)[^0-9]*[0-9]+\.[0-9]+`。
- **4b で直す残題**: Gate C の cut CLI（`logs/tmp/gatec_step1/bank_split` = Step 1、
  `bank_split_step2` = Step 3b′）は `row_base` を白名单外として拒否する
  （`"which this format does not define"`）。だから l4a の 2 枚は `plans/l4a/` へ別置きして、
  `step_1b` の `plans/*.manifest` を歩く verify / catalog ループの外に置いてある（6 節）。

## 3. 棚卸し §5 の未確認事項 — 一次ソース裏取り結果

`logs/tmp/s4a_gguf_layers.txt`（母艦 shard 2 本の GGUF header を read-only で歩いた実測、
`logs/tmp/gatec_step1/gguf_scan.py` 系）から確定した数。

- **全 48 層が MoE / 512 experts**（`layers found: 48`）。expert tensor は每層
  `blk.L.ffn_gate_exps.weight [2560, 640, 512]` と `blk.L.ffn_down_exps.weight [640, 2560, 512]`。
- gate の量子化: **`IQ2_S` 20 層 / `IQ3_XXS` 17 層 / `IQ3_S` 10 層 / `IQ4_XS` 1 層（layer 47）**。
  down: **`IQ4_NL` 39 層 / `Q2_0` 9 層**。→ 母艦は**層ごとに量子化形式が違うheterogeneous** model。
- その結果、**wide 1 行の byte 数は 7 通り**:
  `1,510,400`（5 層）/ `1,715,200`（3）/ `1,868,800`（1）/ `1,971,200`（15）/ `2,176,000`（14）/
  `2,329,600`（9）/ `2,662,400`（1 = layer 47）。
- 母艦 expert 実量 = **50,292,326,400 B = 46.84 GiB**（24,576 行の合計）。
  128 MiB バンクへ cut すると **397 banks**（6 banks × 5 層 / 7 × 3 / 8 × 16 / 9 × 23 / 11 × 1）。
  - Step 4 棚卸しで暫定見積もった **528 banks / 60.94 GiB（65,431,142,400 B）は過大**。
    これは**全層を layer 47 の 1 行 2,662,400 B で uniform と仮定した数**で、実際は 397 banks /
    49.63 GiB（bank space）に収まる。4b の disk 見積もりはこの 397 を使う。
- **`plans/geometry.json` の `row_wide_bytes = 2,662,400` は layer 47 の行幅**であり、全層の定数
  では無い（`step2_delta_naturalize_design.md:247` の 3 段構造＝ gate 512 行 → up 512 行 → down 全幅
  の合計が layer 47 で 2,662,400 B）。
- 実ログの「1 行あたり 2.05 MiB」の正体: `s3bon/strata-tp.log` の `streamed 10310 / 21115 MiB` は
  `21115 / 10310 = 2.048 MiB/行`。**stream された行は複数層の混在**なので、これは層 47 の 2.54 MiB
  とは最初から別の数。母艦全体の平均は `46.84 GiB / 24,576 = 1.951 MiB/行`で、2.048 は
  「stream 対象が 2.08 / 2.22 / 2.54 MiB 層へ偏った平均」として整合する（層別内訳の実測 print は
  無いので、偏りの正確な内訳は要確認のまま）。
- **帰結（4b への制約）**: 行幅は層の関数。`fill_row()` の bank 照合
  （`expert_fill.hpp:191` の `br.bytes == fg.gs + fg.ds`）は**層ごとに違う正しい width**を要求する。
  全層を 1 つの `row_wide_bytes` で cut した台帳は layer 47 以外で reject される（＝それが正しい）。

## 4. 段階分割（4b 〜 4e）

| tag | 責務 | 変更ファイル | 新規ノブ | Gate | 最大のリスク |
| --- | --- | --- | --- | --- | --- |
| 4b | 解決表を **`fill_row()` の bank seam へ接続**（demote/promote/refill の読み出し元を catalog 経由に。行幅は層ごと） | `engine.cu`、`l2_banks.cu`、`expert_fill.hpp`（呼び出し側のみ）、`l2_offload.cu` | `FNX_L4_ROWS=0`（既定 OFF） | A: bank / GGUF 同一 bytes 一致・stale/dtype/width 不一致拒否。B: 既存 3,542 シンボル差分 0 行（新規 kernel 0 のまま）。C: `VmSwap` 非増・`decode tok/s` 非劣化 | bank geometry の page-return 欠落（`expert_fill.hpp:242-247`）で burst hand-back が空振りしない保証 |
| 4c | 差分バンクを **catalog の第一級 entry** から引く（`graduates.txt` / `FNX_PF_DELTA_FOLD_SRC` を catalog 経由に縮める） | `engine.cu`、`delta_fold.hpp`、`l2_naturalize.hpp`、`bank_split.hpp`（delta ledger の `row_base` 運用） | `FNX_L4_DELTA=0`（既定 OFF） | A: 3 タグ対応・base_digest 16 hex・row_base の绝对対応。B: 同上（`k_delta_apply*` の 3 kernel は不変）。C: 3 タグ全発火・`travels < plain` 維持 | 世代更新中の delta asset を clean drop して base が消える race（0.5 の分離） |
| 4d | 母艦**全 48 層の `.bank128` 実 cut**（397 banks）と NVMe/HDD 配置・`mark_l1_owned`（`l2_fill_order.hpp:107`）運用 | tool 側（`bank_split`）＋ operator 台帳 | 既存の plan JSON の `row_base` を全層分書く | A: 全 48 層の解表が 24,576 行すべて埋まる・行幅一致。B: kernel 不変。C: 起動秒・`fill` 実測 | HDD 配置層を decode が引く運用ミス（gate が閉じる＝fail-closed で助かる） |
| 4e | **Decode / L1 側 方式 C（3c）**。arena 行の差分参照と出力側加算 | `l2_dec.cu`、`delta_apply.cu`（kernel 追加）、`l2_evac_book.hpp` | `FNX_DEC_DELTA_FOLD=0` | B: **新規独立 kernel のみ追加**・既存 decode カーネル REG/STACK 差分 0 行・CUDA Graph 非破壊 | 既存 decode 席との数値分岐（0.4 の正典を割らんこと） |

## 5. Gate A / B / C 合格基準（4a 実測値つき）

- **Gate A（CPU）:** `engine/src/split/tools/l4_catalog_engine_test.cpp`（新規・CMake の test list 登録
  済み）が 5 節を検証する。
  1. **anchor:** `Asset::row_base` は省略 0・後方互換（anchor 無し台帳の dump は Step 4a 前の byte と
     同一）、`row_base` を書いた台帳は round trip で byte-identical、非数値 / 負数は field 名付きで拒否。
     `Plan::row_base` / `DeltaPlan::row_base` は cut の全 asset へ伝搬（delta cut は base と同一絶対行へ）。
  2. **解表:** 3 ledgers / 8 assets / 1 original / 24,576 rows に対し **`rows_bank 27`**（層 47 の
     10+3、絶対 cut 3、archive 3、clone の空き 2、over の 6）、**`rows_present 24`**、
     `payload_missing 1`、**`rows_conflict 3`**（先に named った者が勝つ）、`rows_range 2`
     （model に無い行）、archive asset は `decode_refused 1 / prefill_refused 1`。
  3. **route gate:** 層 47 の nvme bank は allow、archive 行は decode miss / prompt batch 拒否
     （pages-back の約束でも開かない）、promote / split / catalog は allow、**表の知らない行と model の
     外の行は allow**。
  4. **動く台帳:** 壊台帳は counted して表は減らさん。**file が台帳の記録 size から動いた bank は
     drop**（`payload_stale 1`）→ その行は原本へ戻り、空き行は 2 番目 ledger が取る（再構築であって
     boot の真実ではない）。heal すれば `refresh 1` で戻る。台帳が動かんで parse できないなくなると
     **`-1` で last good table を保持**、次の boundary でも `-1`（stamp は parse 出来た pass しか
     commit せんの）、repair されれば `refresh 1` と count 0。
  5. **ノブ 2 位置:** `fork` した child で stderr を file へ `freopen` し、OFF は **0 byte**＋解表 0、
     ON は `fnx: l4cat: load:` / `of 24576 rows` / `decode refuses 1` を言う。
   6. **1 model 1 台帳:** 同じ model を 2 枚で named った場合は **2 枚目が `already describes` で拒否**
      （`tier_catalog.hpp:713-718`）され、`ledgers_refused 1` に計上される。そのときの解表は 1 枚だけで
      読んだ場合と行数・asset 数とも同一（＝拒否は「黙って無視」ではなく「数えて前の表を保つ」）。
   7. **stat は 1 asset 1 回:** `.idx` を持つ asset の数だけ `stats` が増える（`l4_catalog.hpp:257`）。
      印字の `(N stat)` はこの数で、`Counts::stats` を `build()` の tail で写さんかった時代は
      `(0 stat)` と噓を言っていた（`l4_catalog.hpp:328` で是正・この check で固定）。
  - **Gate A 実測**（`logs/tmp/s4a_cpp.sh` → `logs/tmp/s4a_gateA_cpp.txt`）:
    `cpp_tests=43 pass=42 fail=1 build_diag_total=0`、fail は `card_check_test`（GPU 要り・既知）のみ、
    新規 `l4_catalog_engine_test: ok (0 failures)`。
    Python は `logs/tmp/s4a_py.sh` → `logs/tmp/s4a_gateA_py.txt` で
    `suites=9 suites_failed=0 / tests_ran=302`（9 モジュールすべて `rc=0`）。
- **Gate B（改訂基準・新規 kernel 0）:** `build_sm75` 増分 build RC=0・warning 0。
  `cuobjdump --dump-resource-usage -arch sm_75` を **Step 3 merge 済み `main` 基準
  `logs/tmp/s3i_res.txt`（7,533 行 / 3,542 symbols）** と機械比較し、**既存全シンボル差分 0 行・
  追加 0 行**、ELF `sm_75 34 / sm_120 35 / sm_120a 1` 不変、new build MD5 を記録。
  出荷 `engine/strata-split-2-sm75 = 7eb606540e4b51cf0e62c7dc9229582f` は不変。
  - **Gate B 実測**（`logs/tmp/s4a_gateB.sh` → `logs/tmp/s4a_gateB.txt`）: `build_rc=0`、
    `build_warning_lines=0`（新規 warning 0）、`res_lines=7533`、**`raw_diff_lines=0`**、
    `sym_records 3542 -> 3542`（`existing_symbol_changed_or_gone=0`・`added_symbol_records=0`）、
    ELF `sm_75 34 / sm_120 35 / sm_120a 1`、**new build MD5
    `d2aaeaa24a728aa1154371979face223`**、出荷 `7eb606540e4b51cf0e62c7dc9229582f` 不変。
    ランナーの `--step4a` はこの MD5 を `STAGE_MD5` として要求する。
- **Gate C（`--step4a`・GPU 実機）:** Run 9a = `FNX_L4_CATALOG` 未設定、Run 9b = 既存層 47
  manifest ＋ L5（HDD）manifest を込めて起動。判定は
  **起動秒差（99 percentile ではなく same-phase 比較）**・**行解決件数（`of 24576 rows` と
  `answer from a cut bank` の数が 9b での増減）**・**L5 拒否件数（`decode refuses` /
  `naturalize:` の refuse 行）**・`det_sanity`・`VmSwap` 非増（`smaps_rollup`）・全バンク active 復帰・
  `Xid 0`・`8010 /health=200` 自動復旧。`SHIP_MD5 = 7eb606540e4b51cf0e62c7dc9229582f`。
  - 判定名は `s4aoff_quiet`（9a が `l4cat:` を 0 行）、`s4a_counts`（15 フィールドが 2.8 の期待と一致）、
    `s4a_rows`（516 / 24,576 と 516 present）、`s4a_l5_gate`（decode 1 / prefill 1）、`s4a_veto`
    （row 24512 の 1 席が `OUT_REFUSED` で `done:` の refused に 1）、`s4a_boot`（loadtrace の実 ms）、
    `det_soft_cmp det_s4aon_vs_s4aoff`（4a は配送も席も変えんので同一答え）、`s4a_banks_home`、
    `s4a_vmswap`（解決表 24,576 × `sizeof(Answer)` 24 = 589,824 B を上限勘定にする）。
  - GPU 非接触の確認: `bash -n run_gatec_step1.sh`、`bash run_gatec_step1.sh --step4a --dry-run`、
    `bash mock/mock_check.sh`。mock は `l4_*` 11 系の判定向きを含む。

## 6. 4b で決める残論点

- `RowGeo::bank` をどの boundary で立てるか（load 時に 1 層 1 Reader か、必要時に open して lease を
  返すか）。`engine.cu:1863-1874` の「1 bank 1 Reader」を層単位へ広げると Reader が 48 本になる。
- bank geometry の **page hand-back が 0 span**（`expert_fill.hpp:242-247`）であることを、
  `l2_banks.cu` の burst hand-back 側どう扱うか（空 list で正しく「返さん」と分かる形にしたい）。
- catalog に原本 GGUF 行の key を与える形（`l2_evac_book.hpp:282` の钩）。`Home::GgufSpan` を
  catalog 経由へ置き換えるのは 4c か 4d か。
- 帰化 asset の `resident_default` と `DISTILL_RW` 枠の clamp 値（0.3 の二段構えの実数）。
- HDD 配置の層（L5）を **decode が永遠に引かんと保証**する運用側契約（`xmoe_rw` `2e852d3` の
  `l4_policy.py` との接合）。
- ~~**cut CLI が `row_base` を知らん**（2.8）~~ → **4b で解決**（8.4: `split --row-base` / `anchor` / `anchors`、
  `check_inputs.py` の語彙にも 4a すで昇格済み）。
- **cut CLI が `row_base` を知らん**（2.8）。`logs/tmp/gatec_step1/bank_split`（Step 1）と
  `bank_split_step2`（Step 3b′）は manifest の語彙を白名单で検査し、`row_base` を
  `"which this format does not define"` で落とす。4b で全層 cut を書くとき、この 2 つの CLI が
  `row_base` を**書いて also 通す**側へ直し、`check_inputs.py` の語彙にも正式な field として昇格させる
  （4a は読み側だけ実装済みで、書き側は l4a 台帳を `plans/l4a/` へ別置きして回避している）。

---

## 7. Step 4a 実測（`logs/tmp/gatec_step1/run/20261223-070657`）

### 7.1 引擎の答え — 15 フィールドも 1 席の拒否も設計どおり

- Run 9a（`FNX_L4_CATALOG` 未指定）は `fnx: l4cat:` が **0 行**で、`loadtrace` にも `engine: l4 catalog` 節が
  出ない。`naturalize: done: 1 of 8 seat(s) hold a graduation's organs, 7 organ(s) already answered from one,
  0 no card can hold, 0 refused by this build`（`run/20261223-070657/s4aoff/strata-tp.log:145-154`）。
  2.1 の既定 OFF 契約（確保 0・stat 0・印字 0）は守られている。
- Run 9b（層 47 台帳 + L5 sample 台帳）の `l4cat: load:` は 15 フィールド

  `2 14 516 24576 516 2 0 0 0 0 0 0 1 1 12`

  = `ledgers 2 / assets 14 / rows_bank 516 / rows_total 24576 / rows_present 516 / originals 2 /
  ledgers_refused 0 / assets_refused 0 / rows_range 0 / rows_conflict 0 / payload_missing 0 / payload_stale 0 /
  decode_refused 1 / prefill_refused 1 / stats 12`（`run/20261223-070657/s4aon/strata-tp.log:115`）。
  2.8 の期待値と 1 フィールド違わず一致した。
- 同じ run で `l4cat: naturalize:` が 1 行出る。platter（HDD）に座った `r448` = 絶対行 **24512** が
  `a decode miss may not reach for the archive: this asset is on hdd, and it has to be promoted to nvme first (design 3.3)`
  で named 拒否され、`done:` の refused 欄に 1 が乗った（`s4aon/strata-tp.log:115, 149-158`）。
  2.3 の route gate は **decode 欠席の L1 着席側でも**効いていることが実機で確認できた。

### 7.2 FAIL 2 件は引擎でなくランナーの目 — `held` だけ数えていた

- `s4aoff_quiet` / `s4a_veto` の 2 件が FAIL になったが、7.1 のとおり引擎側は契約どおり。真因は
  **通常起動で L1 に常駐済みの席（`already answered`）を数えず、`held` が organ 数（8）と一致することを期待していた**こと。
  実機の 9a/9b は `held 1 + already 7` / `held 1 + already 6 + refused 1` で、いずれも 8 席の契約を満たしている。
- 是正後の判定（`logs/tmp/gatec_step1/run_gatec_step1.sh`）:
  - `s4aoff_quiet`（`:2591-2593`）は「`l4cat:` 印字 0 行 + `loadtrace` に `l4 catalog` 節なし + `done:` の refused 0」で PASS。
  - `s4a_veto`（`:2642-2644`）は `nat_seat_verdict HELD ALREADY NO_ROOM REFUSED TOTAL VETO`
    （`:1389-1400`）に替え、**`held + already == total - veto` かつ `refused == veto` かつ `no_room == 0`** を見る。
  - `mock/mock_check.sh` は実関数で `1 7 0 0 8 0`（9a）と `1 6 0 1 8 1`（9b）を PASS、`already` を落とした
    `1 6 0 1 8 0` を FAIL にする検査を `s4aoff_real_seats` / `s4aon_real_seats` / `s4aon_veto_blind` として固定した。

## 8. Step 4b as-built（`FNX_L4_BANK_FILL` — arena 行を 1 発 pread で）

### 8.1 ノブは二重門（`src/l4_bank.hpp:73-79`）

- `FNX_L4_BANK_FILL=1|true|yes` でも `l4cat::armed()`（= `FNX_L4_CATALOG` が立っている）でなければ `on()` は false。
  **catalog なしの bank fill は存在しない**。4a の run は `FNX_L4_BANK_FILL` を立てても何も読まない。
- OFF のとき `note_layer()`（`:335-336`）・`decide()`（`:541-542` 経由）・`say()`（`:361`）は全部 1 行目で return。
  確保 0・open 0・印字 0で、`fill_from_file()` の答えは 4a までと 1 バイト違わない。

### 8.2 接线（呼び点は 3 ファイル・新規 kernel 0）

- `src/engine.cu:202` — `l4_note()` の中で `if (l4bank::on()) l4bank::use_ledger(&L);`。エンジンが自分で開いた台帳だけを
  渡す（関数内 static のアドレスなので process 生涯生きている）。4a はここへ誰も来ない。
- `src/l2_banks.cu:361-364` `note_bank_layers(m)` を **demote `:1616` / promote `:2233` / refill_parked `:2392`** の 1 回ずつ。
  層の幾何が既に作られている場所なので、bank 判定の下準備は 1 層 1 回で行ごとではない。
- `src/l2_banks.cu:976` `refill_card()` — `fill_card()` が false を返した行だけ従来どおり `fill_from_file()`（= GGUF 原本）。
- `src/l2_banks.cu:1001` `fill_row()` の末で `say_if_moved("refill")` — 5 秒に 1 行、動くが無ければ印字なし。
- `src/l2_banks.cu:1197` burst の read-ahead は `decided_bank()` が true の行を `bank_rows` に数えて読み飛ばす
  （**bank から読む行に page cache を積まない**。page cache は model の table が生きるのと同じ RAM）。
- `src/l2_offload.cu:4322` idle_fill の層ループで `note_layer()`、`:4454` で card slice ごとに `fill_card()` → 従来 cold pool、
  `:4505` で `say_if_moved("idle fill")`。
- 新規 `.cu` は 0、新規 `__global__` は 0（Gate B は差分 0 行・追加 0 行で判定する。8.6）。

### 8.3 fail-closed の理由 — 印字 1 行がそのまま Gate C の台帳

`src/l4_bank.hpp:360-371` の `say()` が 1 行出す。13 数値のうち MiB だけ `%.2f` なので、読む側は MiB を落として 12 フィールドで取る
（`run_gatec_step1.sh:1404-1419`）。落ちた理由の内訳は次のとおりで、**どれに落ちても GGUF が同じ bytes を答える**。

| フィールド | 意味 | 決定箇所 |
|---|---|---|
| `rows` / MiB / `pread_ms` / `banks` / `slices` | bank から 1 発 pread で集めた行数・bytes・実 ms・開いた bank file 数・gather 数 | `:568-589` |
| `gguf` | 結果的に GGUF が答えた行数（fallback そのもの） | `:548-552` |
| `no_entry` | 台帳が行を知らない / payload が記録サイズに居ない / 台帳が渡っていない | `:436-450` |
| `archive` | route gate が閉じた（asset が HDD）= 読みでなく rotation | `:452-458` |
| `width` | 記録行長がこの層の行でない / 行が無い / slice より短い buffer を渡された | `:423-431`, `:489-509`, `:553-558` |
| `names` | payload を ggml が別の型名で呼ぶ（= 別モデルの重み） | `:510-518` |
| `open` | bank も index も開けない / asset が catalog から消えた | `:460-477` |
| `delta` | delta bank（LOWRANK 等）は base に足す重みで、arena は全行を埋める | `:479-486` |
| `crc` | payload が cut が封じた CRC-64/XZ と違う / 返った長さが足りない | `:568-583` |

- 層の側で先に断った場合は 1 層 1 文（`layer_why`）を覚え、行ごとに同じ文を繰り返さない。
- 一度決めた行は 2 度と聞かない（`Ent::state` `:133-142`）。mount を変える運用は restart という前提。
- **HDD（archive）資産は絶対に読まない**（`:452-458` が false を返して GGUF 側へ落ちる）。

### 8.4 `row_base` を CLI へ昇格 — ついでに実データで初めて出た実バグ

- `bank_split split <plan> [--row-base N]` / `bank_split anchor <manifest> <row-base> <out>` /
  `bank_split anchors <manifest>`（`tools/bank_split_main.cpp`）。`anchor` は **bank 行にだけ**書き、original 行には
  書かない（original は 1 file 全体が 1 台帳なので、1 行の anchor は誤りになる）。
- `anchors` は engine の読み方そのもので検算する（各行が claim する絶対行を全部数え、duplicate を named、
  未読 index を number で数える）。層 47 の 11 枚は `512 absolute rows over 11 bank line(s), from row 24064 to row 24575`。
  4a で `plans/l4a/l4a_anchored.manifest` に手置きした anchor はこれで機械生成・機械検証になる。
- **実バグ根治（真因 3 件目・`src/bank_split.hpp:779-786`）**: `shard_set_complete()` が兄弟 leaf を
  `...-IQ3_S--00002-of-00002.gguf`（**dash 2 本**）で探していた。`shard_leaf()` が stem を index の数字の手前で切るため、
  数字の前の dash は既に stem 側に入っている。正しくは `%0*d-of-%0*d` を直接足す（dash 1 本）。
  この検査は Step 2 に入ったもので、**Step 4b で `row_base` 付き CLI が初めて実データを走らせるまで誰も実装と突き合わせていなかった**。
  実害は逆向きで、揃っている shard set を「incomplete」と呼んで cut を断る（`split --dry-run` が rc=4）。
  回帰は `tools/bank_split_test.cpp` の `shard_names`（complete set / 欠番は単一 dash の leaf 名 / `-1-of-1` は
  "a set of one or fewer" / `wide-1-of-100` の兄弟名）で固定した。
- ゲージ側は `logs/tmp/gatec_step1/run_gatec_step1.sh` の `shard_siblings()` / `shard_sets()`（`:305-352`）が分解元の兄弟 leaf を
  **link だけ**して揃える（platter へは何も書かない・copy しない）。揃わなければ `step_1b` は fail-closed で中止する。
  `shard_sets()` の stdout は `<link 追加数> <欠番数>` の 1 行だけという契約（log は stderr へ逃がす）。
  `mock/mock_check.sh` の `shard_sib_*` / `shard_sets_*` で、兄弟名の規則・幅の 0 埋め・冪等・欠番・
  `$HERE` の外へ書かないことを検査した。

### 8.5 Reader とメモリ規律

- **1 bank file = 1 Reader**、lazy open・開き直しなし（`src/l4_bank.hpp:388-411`）。refusal にも slot を残すので
  Reader は動かず、同じ path を 2 度開かない（`engine.cu:1925` の graduation と同じ型）。
- scratch は **1 行ぶんだけ**（`State::wide` / `held`）。grow は 1 回、再利用、pinned 0・mlock 0
  （この header から `cudaHostRegister` も `mlock` も呼ばない）。
- lock は `State::mu` の 1 本だけ。`fill_card()` は lease の内側では呼ばれず、`lease -> table` の順序を変えない。
- `static const char*`（`:69`）と関数内 `static` の規律で静的 `std::string` を持たず、`.cu.o` の fatbin pull 増を防ぐ
  （`docs/step1_unified_128m_bank_design.md` §5 / `docs/step3_delta_fold_design.md` §10.8 の既知罠）。

### 8.6 検証台帳（2026-12-23・GPU 非接触）

| 検査 | 実測 | 記録 |
|---|---|---|
| Gate A（C++ 44 本） | `cpp_tests=44 pass=43 fail=1 build_diag_total=0`。fail は GPU 要りの `card_check_test` 1 本のみ（既知） | `logs/tmp/s4b_gateA_cpp.txt` |
| 新規 `l4_bank_fill_test` | `l4_bank_fill_test ok: 0 failure(s)`（`off_is_nothing` / `no_table_is_nothing` / `road_parity` / `refusals` / `geometry_refusals`） | `logs/tmp/s4b_tests/results.txt` |
| `bank_split_test` | `ok (0 failures)` — `shard_names` の dash 1 本規則と、bank + 原本混在台帳（`row_base` は bank 行のみ）を含む | 同上 |
| Gate A（Python） | `python_unittest_suites=9 suites_failed=0` / `python_modules_ran=9 tests_ran=302` / `python_failed_lines=0` | `logs/tmp/s4b_gateA_py.txt` |
| Gate B（増分ビルド） | `build_rc=0` / `build_warning_lines=0` / `new_only_warn=0` / `build_error_lines=0` | `logs/tmp/s4b_gateB.txt` |
| Gate B（resource usage） | 基準 `logs/tmp/s3i_res.txt`（7,533 行 / 3,542 シンボル）に対し `raw_diff_lines=0`・`existing_symbol_changed_or_gone=0`・`added_symbol_records=0`（**新規カーネル 0**） | `logs/tmp/s4b_res.txt` / `s4b_res_diff.txt` |
| ELF 構成 | `sm_75 34 / sm_120 35 / sm_120a 1`（不変） | `logs/tmp/s4b_gateB.txt` |
| 新ビルド MD5 | `cfa3feb56fefcf83ae9d1d102b432540`（`build_sm75/src/split/strata-split-2`） | 同上 |
| 出荷バイナリ | `7eb606540e4b51cf0e62c7dc9229582f`（本番稼働のまま・無傷） | 同上 |
| ランナー構文 | `bash -n run_gatec_step1.sh` RC=0 | — |
| `--step4a --dry-run` | `PASS 18 / WARN 1 / FAIL 0` | `logs/tmp/s4b_dry4a.log` |
| `--step4b --dry-run` | `PASS 19 / WARN 0 / FAIL 0`（`shard_sets PASS` / `l4a_ledger_pair PASS` / `stage_binary PASS`） | `logs/tmp/s4b_dry4b.log` |
| mock ハーネス | `MOCK: PASS（45 関数を実呼び / 未定義変数 0 件 / 判定向き 142 件すべて一致）`。`shard_sib_*`（兄弟名 dash 1 本・幅 0 埋め・非 shard で 0 行）と `shard_sets_*`（link 1 本 / 冪等 / 欠番 / `$HERE` の外へ書かない）を新規追加 | `logs/tmp/s4b_mock.log` |
| 配置 CLI | `logs/tmp/gatec_step1/bank_split` を再 build（`04a2377abe559c2d0dd8042c4da70ca9`）。`split --row-base` / `anchor` / `anchors` / `verify` が rc=0 | — |

**ゲージ資産の注意**: `logs/tmp/gatec_step1/l4/` は分解元 shard set の 2 枚目を **symlink** で置く（`shard_sets` が自動でやる / platter へは書かない）。
`l4/` の bank と manifest を消すと `step_1b` が実分解（1.3 GiB 書き込み）をやり直すので、dry-run だけの運用では消さない。

## 9. Step 4b 実測 `run/20261223-104743` — FAIL 2 件の真因と根治

`PASS 50 / WARN 6 / FAIL 2`。FAIL は `s4b_bank_rows`（`l4fill` 印字 0 行）と `det_sanity_s4aon`。
一次ログは `run/20261223-104743/{room_s4bon2,room_s4bon4,det_s4aon}.json` と `s4bon/strata-tp.log` で、
エンジン側の真因は **3 件**、ゲージ側は **2 件**だった。

### 9.1 真因 1 — card 0 の slice を「slice なし」と読んでいた（`0 clean` 2,934 行）

```
room_s4bon4.json  demote.why: "... (0 of 47 resident banks pinned by a row with no L3 answer; rows: 2934 resident
  (0 unmeasurable), 2934 would park 6016 MiB of host RAM, 0 clean to the original file,
  6015 MiB of rows priced with the L4 lane open; MemAvailable 20008 MiB against a floor of 55307 MiB)"
```

- `src/l2_banks.cu:272-280` の `file_geo()` が `cw.ff0 <= 0` を「slice が無い」と解釈していた。2 枚 TP の **card 0 の
  slice は 0 から始まる**（`ff0 = 0`）ので、**全層 × card 0** の geometry が不成立 → 1 枚でも host copy 無く
  file でも復元できない行は clean になれない（`row_answer()` は全 card に帰り道が無いと clean を出さない）→
  2,934 行すべてが park 行き → RAM floor（MemAvailable より上）で全面拒否（503 / `banks_demoted 0`）。
- 同じ規則は `src/expert_fill.hpp:121-127` の `row_geometry()` が昔から `ff0 >= 0` で持っていて、**l2_banks.cu 側だけ
  `> 0` をコピーし続けていた**（二重に書いた規則の drift）。根治は規則を `expert_fill::slice_shape_ok()`（`:127`）
  一本に統一し、`l2_banks.cu:280` がそれを呼ぶ形。`ff0 = ff1 = 0`（未設定の CardW）は従来どおり不成立。
- 回帰: `tools/l4_bank_fill_test.cpp` の `slice_shape_rule`（card 0 / card 1 / 空 / 負 / 中途）と、
  `tools/l2_bank_pick_test.cpp` の「lane が開いていても 1 card でも file が復元できない行は clean でない」2 検査。

### 9.2 真因 2 — `refill_card()` が bank を後に聞いていた（GGUF geometry の無い層で bank が永遠に呼ばれない）

- down が `Q2_0` の層（本モデル 9 層）は `type_info(T_Q2_0).block = 64`（`src/gguf.cpp:70`）なので
  `src/l2_banks.cu:297` の `ti_block != 32` で `file_geo()` が不成立。`IQ4_NL`（39 層）は block 32 で通る。
- 修正前は `!fg.ok` で即 false、bank は `fill_from_file()` の代替として**後ろ**に居た（`git show 78a6798c3` の
  `refill_card()`）。bank が答えるべき行こそが GGUF geometry を持たない層にいるので、順序そのものが逆だった。
- 現在 `src/l2_banks.cu:988-1000`: **bank を先に**聞き、答えない行だけ `fg.ok` を見て GGUF strided walk へ落ちる。
  どちらも無い行は従来どおり false。

### 9.3 真因 3 — demote の pricing（`row_lane()`）が `.bank128` を知らなかった

- clean 判定は GGUF geometry 一本でしたた `src/l2_banks.cu:437-462`。bank が 1 発 pread で答えられる行は
  「host copy 無し・GGUF geometry 無し」の形Exactly なので、**clean として降ろせるのに park 扱い**だった。
- 修正: card ごとに host copy も file 帰り道も無い行があるときだけ、lane が開いている条件下で
  `l4bank::answers(layer, expert)`（`src/l4_bank.hpp:551-560`）を聞く。true なら全 card の帰り道が立った扱いになり、
  同じ pass の `refill_card()` が実際に bank から読む（**pricing と fill が同じ台帳を同じ規則で見る**）。
- `answers()` は**数えない**。`say()` の 12 フィールドは「bytes を動かした台帳」であり、2,934 行の pricing walk が
  拒否を数えると Gate C の 1 行が意味を失う。例外は実際に開いた bank file 数（`Counts::banks`）だけで、
  それは run が払った資源なので戻さない。回帰は `l4_bank_fill_test` の `pricing_asks_quietly`
  （12 行を walk して `rows/bytes/slices` と 8 種の拒否が増えないこと、開いた枚数だけが動くこと、
  埋め合わせた拒否は fill の側で数えること）。

### 9.4 ゲージ側の真因 — promote が `mode=empty` / demote が `allow_pf_bypass=1`

- `room_probe()` は従来 `mode="empty"` で返していた。empty は `src/l2_banks.cu:2233` で `o.experts = 0`（席だけ戻す）で
  `fill_row()` / `refill_card()` を歩かないので、**file も bank も 1 回も読まない**。Step 4b の測定土台にならない。
- 2 枚枠は `allow_pf_bypass=1` のままだと `l2_pf` の streamed slot 解放（1,770 MiB）で足り、`banks_demoted 0`
  （`room_s4bon2.json`）。バン クを unmap した秒数を測るなら `allow_pf_bypass=0` が要る。
- 现在 Run 10a / 10b は 1 Run に 2 本立てる:
  **probe A** = 2 枚 / `promote(mode=restore)` / `allow_pf_bypass=0`、**probe B** = `all=true`（= この run が file lane で
  降ろせるだけの枚数）/ `promote(all, mode=restore)`。判定は `room_probe_facts`（`room_<tag>.json` から
  `banks_gave` / `N rows with no host copy were dropped clean|went clean`（`src/l2_banks.cu:2088-2092`）/
  拒否時の `N clean to the original file`（`:1716`）/ `promote.experts`）を読み、
  `s4b_probe_off2` / `s4b_probe_offall` / `s4b_probe_on2` / `s4b_probe_onall` として
  (1) 1 枚も unmap していない、(2) demote が `0 clean` と明言した、(3) restore が 1 行も書き戻していない —
  のどれでも FAIL にする。`drive_window.py` には `--room-demote-all` を追加し、all=true の期待範囲を
  「ceiling 枚」ではなく「この run の全枚数」へ直した（`src/l2_banks.cu:2078` の `met_target = unmapped == best.freed_bytes`）。
- `all=true` の promote は arena 全席ぶん（最大 ~6 GiB）を file から読み戻すので、door 側 HTTP timeout を
  `ROOM_ALL_TIMEOUT_S`（既定 900 s）へ伸ばす。

### 9.5 arena の席配置の裏取り — 層 47 は何席・どのバン クに入るか

- arena の候補は **host RAM に残った行を hot 順**に並べたもの（`src/l2_offload.cu:2639-2666`。
  `score` は `src/model.cpp:2800-2810` の per-byte heat）。demote は cold 順に降ろす
  （`src/l2_banks.cu:1794` の `pick_banks(..., cold, ...)` / `terminal/serve/server.py:5799` "the coldest banks go to L3"）。
- 本番同等起動の実測値（`s4bon/strata-tp.log:8,13,79,158`）:
  `0 of 24576 routed experts (0.0 GiB) in RAM`（= `FNX_EXPERT_RAM_GIB=0` で residency は全行 resident）、
  `Auto-offloaded 12346 experts -> VRAM_experts=24.25 GiB (12.13 GiB/card), Host_RAM_experts=24.57 GiB [pools: 4279, 5321, 2294, 336]`、
  `experts 2934 (5.87 GiB, 10436 left in RAM)`、`2934 experts resident ... 867 of them still with a first-tier slot`。
- `engine/src/split/data/expert-routes.bin`（49,152 tallies = 2×48×512）と層別行幅
  （1,510,400..2,662,400 B / 層 47 は 2,662,400 B・`docs` §3 実測）で再現すると、host 残りの hot 側から
  47×128 MiB に 3,070 席（実機 2,934 席）入り、**層 47 の行は 53 席**、hot 順の bank index で 1..46、
  **cold 側から先に降ろす順序では bank 45・46（= 最初）に層 47 の行が入る**。
  ただし席数は per-pool の window floor（`EXPERT_WINDOW_SLOTS = 2×16×10`）と L1 VRAM の自動 offload 幅で動くので
  実機と完全一致ではない。**2 枚枠が層 47 の行を含むかを運に賭けない**ため probe B（all=true）を併走させる。
- 再現台帳: `python3` で `expert-routes.bin` + `logs/tmp/s4a_gguf_layers.txt` の層別 row_full を読む
  （本節の数字はその出力。エンジン側の席順を再現した推定であって実測ではない、という印）。

### 9.6 `det_sanity` — `finish_reason="length"` の末尾途中トークン

- 実測 `det_s4aon.json`: content `2,3,5,7,11,13,17,19,23,29,3` / `finish_reason="length"`。31 へ向かう途中の
  `3` を非昇順と読んで `FAIL det_sanity_s4aon` になっていた（生成品質の異常ではなく max_tokens の切断副作用）。
- 免除は **末尾 1 トークンだけ**・**`finish_reason == "length"` のときだけ**・**次の素数の 10 進表記の接頭辞であること**
  （`...,29,3` → next prime 31 → `31`.startswith(`3`) ✓）。それ以外（途中の逆転・重複・非素数・`finish=stop` 時の
  途中数字）は従来どおり FAIL。免除したときは DETAIL へ `末尾 1 トークン 3 は 31 の途中（finish=length）` を出す。
- 回帰 5 本を `mock/mock_check.sh` へ追加: `sanity_trunc`（WARN / 10 個）, `sanity_trunc_full`（21 個目を切り末尾
  `7` は 73 の途中 → PASS）, `sanity_reversal`（途中逆転 → FAIL）, `sanity_tail_reverse`（`...,5,4` は 7 の接頭辞で
  ない → FAIL）, `sanity_stopped_partial`（`finish=stop` → FAIL）。

### 9.7 検証台帳（2026-12-23 12:50 JST・GPU 非接触）

| 検査 | 実測 | 記録 |
|---|---|---|
| Gate A（C++ 44 本） | `cpp_tests=44 pass=43 fail=1 build_diag_total=0`。fail は GPU 要りの `card_check_test` 1 本のみ（既知） | `logs/tmp/s4b_gateA_cpp.txt` |
| 新規 `l4_bank_fill_test` | `l4_bank_fill_test ok: 0 failure(s)` — `off_is_nothing` / `no_table_is_nothing` / `road_parity` / `refusals` / `geometry_refusals` に加え **`pricing_asks_quietly`**（開いた bank file だけ数え、拒否は台帳へ残さない）と **`slice_shape_rule`**（card 0 の `ff0 = 0` を slice 扱い / `ff1 <= ff0`・非 32 境界は拒否）の 7 本 | `logs/tmp/s4b_tests/results.txt` |
| `l2_bank_pick_test` | `ok (0 failures)` — 「lane が開いていても 1 card でも file が重建できんなら行は全部 park」（= `0 clean` の形）を card 0 / card 1 の両側 + 両 card 重建可の clean の 3 検査で固定 | 同上 |
| 既存の近縁テスト | `bank128_delta_test ok` / `l2_swap_plan_test ok` / `delta_fold_parity: 400 checks, 0 failures` / `conv_budget_test ok` / `l4_catalog_engine_test ok` | 同上 |
| Gate A（Python） | `python_unittest_suites=9 suites_failed=0` / `python_modules_ran=9 tests_ran=302` / `python_failed_lines=0` | `logs/tmp/s4b_gateA_py.txt` |
| Gate B（増分ビルド） | `build_rc=0` / `build_log_lines=21433` / `build_warning_lines=0` / `new_only_warn=0` / `build_error_lines=0` | `logs/tmp/s4b_gateB.txt` |
| Gate B（resource usage） | 基準 `logs/tmp/s3i_res.txt`（7,533 行 / 3,542 シンボル）に対し `res_lines=7533`・`raw_diff_lines=0`・`existing_symbol_changed_or_gone=0`・`added_symbol_records=0`（**新規カーネル 0**） | `logs/tmp/s4b_res.txt` / `s4b_res_diff.txt` |
| ELF 構成 | `sm_75 34 / sm_120 35 / sm_120a 1`（不変） | `logs/tmp/s4b_gateB.txt` |
| 新ビルド MD5 | `10c8591c5b4536543b102aaf1429d208`（`build_sm75/src/split/strata-split-2`） | 同上 |
| 出荷バイナリ | `7eb606540e4b51cf0e62c7dc9229582f`（本番稼働のまま・無傷） | 同上 |
| ランナー構文 | `bash -n run_gatec_step1.sh` RC=0 | — |
| `--step4a --dry-run` | `PASS 18 / WARN 1 / FAIL 0`（rc=0） | `logs/tmp/s4b2_dry4a.log` |
| `--step4b --dry-run` | `PASS 19 / WARN 0 / FAIL 0`（`stage_binary PASS` = stage MD5 `10c8591c…` 同期済み） | `logs/tmp/s4b2_dry4b.log` |
| mock ハーネス | `MOCK: PASS（48 関数を実呼び / 未定義変数 0 件 / 判定向き 153 件すべて一致）`。rec 内訳 `PASS 131 / WARN 6 / FAIL 19`（FAIL は期待値）。det 5 本（`sanity_trunc` / `sanity_trunc_full` / `sanity_reversal` / `sanity_tail_reverse` / `sanity_stopped_partial`）と room probe 6 本（`rpf_banks2_rows` / `probe_off2_ok` / `probe_all_wired` PASS、`probe_zero_banks` / `probe_zero_clean` / `probe_no_restore` FAIL）を含む | `logs/tmp/s4b2_mock.log` |

**実機 `--step4b` の見かた**: `bash logs/tmp/gatec_step1/run_gatec_step1.sh --step4b`。
Run 10a / 10b は probe A（2 枚・`promote mode=restore`・`allow_pf_bypass=0`）と probe B（`all=true`＝降ろせる枚数だけ降ろす、
HTTP タイムアウト `GATEC_ROOM_ALL_TIMEOUT_S` 既定 900 s）を併走させる。`s4b_probe_onall` が
`banks_gave > 0`・clean 行数 > 0・`promote.experts > 0`、かつ `l4fill` の `bank_rows > 0`（硬い拒否 0）なら
`.bank128` の 1 発 `pread` が実機で走った証拠になる。

## 10. Step 4b 実測 `run/20261223-125426` — FAIL 5 件の真因 3 点と根治

`0 clean` は直っていた（実機で 127 行 / 254 行の clean drop と `promote(mode=restore)` 741〜911 ms が完走し、
Step 4a 系と `det_sanity` は全通過）。残った 5 件（`s4b_bank_rows` / `s4b_probe_{off2,offall,on2,onall}`）は
エンジン 1 点とゲージ 2 点で、うち 1 点はサーバーの転記漏れだった。

### 10.1 真因 1 — promote に自分の集計が無かった（`s4b_bank_rows`）

- 実測: `s4bon/launcher.log:82-85` は `demote 2 枚 → promote 795 ms` / `demote 4 枚 → promote 808 ms` を記録し、
  `room_s4bon2.json` / `room_s4bonall.json` の demote は `127 rows with no host copy were dropped clean` /
  `254 rows ... were dropped clean`。ところが `s4bon/strata-tp.log:157` には
  `l4fill: refill: 0 row(s) ... GGUF answered 2, refused no entry 1` の 1 行だけ。
- 真因は印字の側。`fill_row()`（`src/l2_banks.cu:1023`）が呼ぶ `l4bank::say_if_moved()` は
  **「5 秒に 1 回・動きが変わったときだけ」の累積カウンタ**で、promote は 1 秒足らずで終わるため
  印字されるのは先頭行ぶんの読みだけ。その後の 506 スライスぶんは誰にも読まれず、`refill_parked()` が
  次に 5 秒を越えて動かない限り 2 行目すら出ない（`l4fill: promote:` は 0 行 = 元から存在しない語）。
- 根治: `src/l4_bank.hpp` に `snapshot()`（ロック下の複写）・`since()`（台帳差分）・`moved()`（律速が見る和）、
  および差分を 1 行出す `say_since()` を追加した（12 フィールドは `say_fields()` 1 箇所で綴るので、running 台帳と
  1 コールの差分は絶対に二通りへ綴れない）。`promote()` は復元ループの直前に読みを取り（`src/l2_banks.cu:2288`）、
  ループ直後に `say_since("promote", ...)`（`:2305`）で自分の行数を出す。`FNX_L4_BANK_FILL` がoffなら
  `say_since()` は先頭で戻るので **OFF は印字 0 行のまま**（`l4_bank_fill_test` の `off_is_nothing` が
  `say_since` も足して 0 バイトを証明）。
- 読み方（ゲージ C）: `l4fill: promote:` 行の **合計**がその Run の実充填。最後の 1 行を読む旧読みは
  promote の後に走った `refill:` 行に上書きされる（`mock_check.sh` の `promote_lastline_trap` が FAIL 側で固定）。
  なお **host RAM にコピーがある card はそのまま RAM から戻る**（`src/l2_banks.cu:963` の `!v.miss[t]` 枝）ため、
  bank / GGUF の枝へ進むのは「host copy の無い card」ぶんだけ。層 47 以外の行が `gguf` / `no_entry` に並ぶのは
  この設計で、`no_entry` は拒否ではなく cut の外側の正当な GGUF 読み（8 章と同じ）。

### 10.2 真因 2 — `all=true` が engine まで届いていなかった（`room_s4b*all` が 4 枚止まり）

- 実測: `room_s4boffall.json` / `room_s4bonall.json` とも `want_banks: 4 / banks_gave: 4 / demote_all: false`。
  `drive_window.py` 側は `--room-demote-all` を受理して demote 本文へ `all=true` を入れる準備があった
  （`logs/tmp/gatec_step1/drive_window.py:285` の受理、`:347` で `demote_all=a.room_demote_all`）が、
  ランナーの `room_run` が `extra` へその旗を入れていなかった（`run_gatec_step1.sh:1097` に追加）。
  結果、probe B は「枠の 4 枚」を降りただけで、**cut の 11 枚（層 47）を確実に跨ぐ**ための発火にならなかった。
- 席の裏取り（§9.5）どおり層 47 は cold 側の bank 45・46 から降りはじめるが、席数は per-pool の window floor と
  L1 自動 offload 幅で動くので **4 枚枠に入るかどうかは運**。`all=true` は「file lane が降ろせるだけ降ろす」
  （engine 側は `src/l2_banks.cu:2148` の `all || restore_mib <= 0` で全 down を望む）ので、こちらを正典にする。
- 回帰: probe verdict が第 2 引数に「all=true を届けられたこと」を取る（`demote_all` は drive_window が json へ
  書く）。mock は `probe_all_wired`（届けられた / PASS）と `probe_all_unwired`（届かず / FAIL）の両方を持つ。

### 10.3 真因 3 — `promote` 応答の `experts` をサーバーが落としていた（4 件の誤 FAIL）

- 実測: 4 本とも `promote.ok=True / took_ms=741..911 / why="the arena is whole again mode=restore"` なのに
  `experts` キー自体が無い。engine は `tools/sfnx.cpp:178`（`l2_outcome_line`）で `experts=` を出しており、
  promote 側も `src/l2_banks.cu:2340` で `o.experts = restored` を埋めている。消していたのは
  `terminal/serve/server.py` の `_l2_view`（`5762-5766` の転写表が status 専用の 17 キーしか写さず、
  move 専用の `banks` / `experts` / `freed_mib` / `ram_mib` / `pf_bypassed` を捨てていた）。
- 根治: 同じ表の後に **move 専用 5 フィールドを「engine の行が named したときだけ」写す**ループを追加
  （`terminal/serve/server.py:5775-5778`）。`GET /v1/l2/status` はこれらのキーを出さない（`sfnx.cpp:132` の
  `l2_status_fields` に無い）ので **status 応答の形は 1 キーも増えない**。absent は今でも
  「この行は move ではなかった」という答えで、値があれば engine の実数。
- 判定は **「0 行も戻らなかった」と「読み取れない」を分ける**（`room_probe_facts` は experts 不在で -1 を返し、
  verdict はそれを別の FAIL 文言にする）。mock に `probe_no_experts_key`（FAIL）を追加。

### 10.4 ゲージ C の見え方（`--step4b`）

| 検査 | 読み |
|---|---|
| `s4b_probe_off2 / on2` | probe A（2 枚 / `promote mode=restore` / `allow_pf_bypass=0`）。`banks_gave >= 1`・clean 行数 > 0・`promote.experts` があり 1 以上・`demote_all == 0` |
| `s4b_probe_offall / onall` | probe B（`--room-demote-all` = demote 本文 `all=true` / promote も `all` + `restore`）。同じ 4 項 + `demote_all == 1` |
| `s4b_bank_rows` | `fnx: l4fill: promote:` 行の 12 フィールド合計。`rows >= GATEC_S4B_BANK_ROWS`（既定 1）で PASS、硬い拒否（archive / width / names / open / delta / crc）が 1 でもあれば FAIL、`promote` 印字 0 行は FAIL（= engine が自分の集計を言っていない） |
| `s4boff_quiet` | 既定 OFF Run で `fnx: l4fill:` 印字 0 行（say_since も含まない） |
| `s4b_promote_ms` | 10a（GGUF strided walk）vs 10b（bank 1 発 pread）の promote 中央値。2 枚枠と all=true 枠の両方を転記 |

### 10.5 検証台帳（2026-12-23 13:25 JST・GPU 非接触）

| 検査 | 実測 | 記録 |
|---|---|---|
| Gate A（C++ 44 本） | `cpp_tests=44 pass=43 fail=1 build_diag_total=0`。fail は GPU 要りの `card_check_test` 1 本のみ（既知） | `logs/tmp/s4c_gateA_cpp.txt` |
| `l4_bank_fill_test` | `ok: 0 failure(s)` — 8 本。**新規 `promote_says_its_own_line`**（別のコールの行を先に積んでから 3 行 x 2 card + 拒否 1 件の差分が `rows 3 / slices 6 / gguf 1 / width 1`、印字は 1 行で `l4fill: promote: 3 row(s)`、Run 総計 4 行は出ない）と `off_is_nothing` の `say_since` 沈黙追加 | `logs/tmp/s4c_tests/results.txt` |
| 近縁テスト | `l2_bank_pick_test ok` / `bank128_delta_test ok` / `l2_swap_plan_test ok` / `delta_fold_parity: 400 checks, 0 failures` / `conv_budget_test ok` / `l4_catalog_engine_test ok` / `bank_split_test ok` | 同上 |
| Gate A（Python） | `python_unittest_suites=9 suites_failed=0` / `python_modules_ran=9 tests_ran=302` / `python_failed_lines=0`（`_l2_view` の 5 フィールド追加で 9 スイート不変） | `logs/tmp/s4c_gateA_py.txt` |
| Gate B（増分ビルド） | `build_rc=0` / `build_warning_lines=0` / `new_only_warn=0` / `build_error_lines=0` | `logs/tmp/s4c_gateB.txt` |
| Gate B（resource usage） | 基準 `logs/tmp/s3i_res.txt`（7,533 行 / 3,542 シンボル）に対し `res_lines=7533`・`raw_diff_lines=0`・`existing_symbol_changed_or_gone=0`・`added_symbol_records=0`（**新規カーネル 0**） | `logs/tmp/s4c_res.txt` / `s4c_res_diff.txt` |
| ELF 構成 | `sm_75 34 / sm_120 35 / sm_120a 1`（不変） | `logs/tmp/s4c_gateB.txt` |
| 新ビルド MD5 | `6b413ea9d07f552a12ce9ae02f23d8af`（`build_sm75/src/split/strata-split-2`） | 同上 |
| 出荷バイナリ | `7eb606540e4b51cf0e62c7dc9229582f`（本番稼働のまま・無傷） | 同上 |
| ランナー構文 | `bash -n run_gatec_step1.sh` RC=0 | — |
| `--step4a --dry-run` | `PASS 18 / WARN 1 / FAIL 0`（rc=0） | `logs/s4c_dry4a.log` |
| `--step4b --dry-run` | `PASS 19 / WARN 0 / FAIL 0`（`stage_binary PASS` = stage MD5 `6b413ea9…` 同期済み） | `logs/s4c_dry4b.log` |
| mock ハーネス | `MOCK: PASS（51 関数を実呼び / 未定義変数 0 件 / 判定向き 162 件すべて一致）`。新規: `promote_lines_two` / `promote_fields_sum` / `promote_mib_sum` / `promote_sum_engaged` / `promote_lastline_trap`（FAIL）/ `promote_lines_none` / `probe_all_wired` / `probe_all_unwired`（FAIL）/ `probe_no_experts_key`（FAIL） | `logs/s4c_mock.log` |

**実機の次の一手**: `bash logs/tmp/gatec_step1/run_gatec_step1.sh --step4b`。
`l4fill: promote:` 行数 0 / `experts` 欠落 / `demote_all` 不一致は、いずれも**別々の文言**で FAIL になる。

## 11. Step 4b 実測 `run/20261223-134504` — 126 行の正体と Run 10 の台帳分離

Gate C（`--step4b`）は **`PASS 58 / WARN 5 / FAIL 1`**（`47/47 active`・`Xid 0`・`8010 /health=200`・出荷 MD5
`7eb606540e4b51cf0e62c7dc9229582f` 無傷）。`s4b_probe_{off2,offall,on2,onall}`・Step 4a 系は全通過。

### 11.1 エンジン本線は実充填を完走している（`s4bon/strata-tp.log:157-162`）

| probe | 降格 | `.bank128` 側 | GGUF 側 | 拒否 |
|---|---|---|---|---|
| A（2 枚） | 127 行 | **1 行 / 2.54 MiB / 2 slice / 17 ms / 1 file** | 252 slice（126 行 × 2 card） | 0 |
| B（全 47 枚） | 2,934 行 | **85 行 / 215.82 MiB / 170 slice / 1,488 ms / 計 9 file** | 5,698 slice | `archive 14` / `width 1` |

スライス合計は `170 + 5,698 = 5,868 = 2,934 × 2` で完全一致。promote（`mode=restore`）は 741〜911 ms で完走。

### 11.2 唯一の FAIL は fail-closed の正常発火（`s4b_bank_rows` = `archive=14 width=1`）

Run 10a / 10b が Step 4a 用の**トラップ台帳**（層 47 のバンク 1 枚を `${ZB128_HDD}/gatec-l4a/` へ写し `tier_hint=hdd`
へ封り直したもの ＋ 別モデル `l5sample` の `row 0..3`）を使いまわしていたため、L5 拒否と幅不一致が正しく発火した。
4a の L5 検証にはあの台帳が必要で、4b の実充填には不要。**役割で分ける**のが解。

- `logs/tmp/gatec_step1/make_l4a_assets.py` に **`plans/l4a/l4a_clean.manifest`** を追加（platter 書き込みの**前**の
  `anchored` をスナップショット → 11 枚すべて NVMe・`row_base 24064`・archive 行なし・`l5sample` なし）。
- `run_gatec_step1.sh` の Run 10a / 10b・Run 11a / 11b は `$L4CAT_CLEAN`、Run 9b は `$L4CAT`（トラップ）のまま。
  クリーン台帳では帰化拒否 **0 席**が期待値（`S4B_VETO=0`）。`rec l4a_clean` を追加。
- `L4FILL_MIN_ROWS`（`GATEC_S4B_BANK_ROWS`）を `1 → 50` へ。層 47 の arena 席は 2,934 行中 **約 99 行**
  （run/20261223-134504 の `85 + 14 + 1` がその全量）なので、50 行下限は「層 47 を跨いでいない demote」を FAIL にする。

### 11.3 行数カウンタ 126 行の行方不明 — 2 つの数え方ズレ（`l4_bank.hpp`）

`85（rows） + 2,708（no_entry） + 14（archive） + 1（width） = 2,808` で 2,934 に 126 足りない。真因は 2 件、**どちらも会計ではなく数え方**。

1. **`gguf` 列が card slice 数だった。** `5,698 = 2,849 行 × 2 card`。`Counts` のコメント（`l4_bank.hpp:134`）は
   rows を says していた。rows 列（85）と gguf 列（slice）を足していたので、单位が混ざっていた。
2. **拒否理由は「初めて拒否を決めた call」しかカウンタを動かさなかった。** 行の判定は per-row memo
   （`detail::Ent::state = 2`）に永久に残り、memo hit の行は理由列を動かさずに `gguf` だけ加算した。
   126 行 = 先行する call（demote の pricing walk / 前回の `refill:` 境界）が既に拒否を決めていた行。

**根治**（`engine/src/split/src/l4_bank.hpp`）:

- 拒否列名を決定の瞬間に保存する: `enum WhyNone..WhyCrc` と `bump()`（`:146-161`）、`Ent::why`（`:173`）。
  memo hit でも `if (count) bump(s.c, e.why)`（`decide()` は `:517`）で計上するので、**拒否した行は必ず理由列に入る**。
- 同一行の 2 枚（card 0/1）は 1 行として数える: `State::last_asked`（`:192`）と `fill_into()` の
  `fresh = (s.last_asked != g)`（`:710-718`）。同一行の 2 card は連続して聞かれる
  （`l2_banks.cu:1016` の `refill_card` ループ → `:996`、`l2_offload.cu:4443-4456`、`l2_pf.cu:2090` の piece 順）ことが前提。
- `gguf` は rows 基準（1 行 1 回）。`slices` が 2 倍の値として残るので gather 量は失わない。
- 公開道路を 2 本に分離: `fill_card()` = `fill_into(..., RouteDecodeHot, on())`（`:766`）、
  `fill_pf_row()` = `fill_into(..., RoutePrefillBatch, pf_on())`（`:775`）。

**不変条件（テストで固定）**: 同一 call の印字について `rows + gguf == 見た行数`、`no_entry + archive + width +
name + open + delta + crc == gguf`。例外は「誰にも describe されていない層」の行だけ（理由列なし・by design）。

### 11.4 回帰テスト（`engine/src/split/tools/l4_bank_fill_test.cpp`、12 scenario）

- `reasons_answer_twice` — 5 行 × 2 card を 2 回聞く（promote 相当）。2 回目は memo hit なので
  `rows 2 / slices 4 / gguf 3 / no_entry 1 / width 1 / archive 1` が**同じ値で再計上**され、
  `rows + gguf == 5` と `reasons == gguf` を検査。
- `pricing_asks_quietly` — walk が巻き戻した拒否は byte を落とした call が報告する（`last.width == mid.width + 1`）。
- promote 系の既存ケース（`promote_says_its_own_line`）は say_since の集計印字を維持。

---

## 12. Step 4c as-built（`FNX_L4_PF_BANK` — Prefill の stream slot を `.bank128` から）

### 12.1 第 3 の扉（既定 OFF・catalog 二重門）

| 位置 | 実装 |
|---|---|
| `l4_bank.hpp:86` | `pf_knob()` — `static const char*` 規律（fatbin pull 増なし） |
| `l4_bank.hpp:91` | `pf_on()` — `FNX_L4_PF_BANK=1/true/yes` かつ `l4cat::armed()`。OFF は台帳を開かない |
| `l2_pf.cu:2096` | slot 充填で `fill_pf_row(q, expert, card, room, len, why)` を先に聞く。false なら従来どおり `expert_fill::fill_row()` |
| `l2_pf.cu:2078` | prewarm の `touch_row()` は `pf_decided_bank()` が真の行で**呼びません**（ページキャッシュ汚染止め） |
| `l2_pf.cu:200, :1534-1536` | pass 開始時に `s.pf_base = snapshot()` と `note_layer()` で層 geometry を準備 |
| `l2_pf.cu:2437` | `end_pass()` が `say_since("prefill", s.pf_base, pf_on())` |

`fill_pf_row()` は `fill_into(..., (unsigned char) tier::RoutePrefillBatch, pf_on())`（`l4_bank.hpp:775`）。
拒否はすべて fail-closed で `GGUF` 列へ落ち、**答えの小ささで破損することは構造上ない**。

- **L5（HDD）絶対拒否**: `route_allows()` は `TierHdd` を `RouteDecodeHot` と `RoutePrefillBatch` の**両方**で拒否
  （`tier_catalog.hpp:106-134`）。だから read-ahead の memo は 1 本で足りる（`memo_answers()` `:649`）。
  ただし**門自体は 2 つ**別々に立てる: `decided_bank() = on() && memo_answers()`（`:661`）と
  `pf_decided_bank() = pf_on() && memo_answers()`（`:669`）。片方の扉がもう片方の page-cache 戦略を冷やさない。
- `bytes` / `dtype` / `quant` / `crc` / delta tag 不一致 → 拒否列へ計上して GGUF（`l4_bank.hpp` の `decide()`）。
- **メモリ・スレッド・ストリーム**: 宛先は slot 充填が既に使っている page-locked line（`zb_room()` →
  `l2_pf.cu:2088-2097`）。新規 pinned 0・mlock 増 0・`cudaStreamCreate` 0・event 0。wide scratch は 1 行ぶん
  （`State::wide` / `held`、`l4_bank.hpp:190-191`）を再利用し、Reader は 1 bank file = 1 個の lazy open 固定プール
  （`:487-508`、`engine.cu:1863-1874` 準拠）。CUDA Graph は非接触。

### 12.2 印字の門を呼び出し側へ渡した（`say_since` の第三引数）

`say_since(at, base)` は従来 `on()`（arena の扉）で無音に戻っていた。`FNX_L4_BANK_FILL` 未指定・
`FNX_L4_PF_BANK=1` の Run では **bank から読んだのに 1 行も印字されない** = 監査不能になる。

```
l4_bank.hpp:476   inline void say_since(const char* at, const Counts& base, bool asked = on())
l2_pf.cu:2437     say_since("prefill", s.pf_base, pf_on())   // prompt は自分の門で言う
l2_banks.cu:2305  say_since("promote", l4_base)              // 既定 = on() のまま（挙動不変）
l2_banks.cu:1023 / l2_offload.cu:4505  say_if_moved(...)     // on() のまま
```

`l4fill: prefill:` は pass ごとに 1 行（0 streamed の pass も 0 行ぶんとして出す）。12 フィールドは 4b と同一
（`rows pread_ms banks slices gguf no_entry archive width name open delta crc` + `%.2f MiB`）。

### 12.3 fold（Step 3 方式 C）との境界

fold は**差分を足して**重みを作る経路（`FNX_PF_DELTA_FOLD`）、bank は**同じ行の原本を 1 発 pread で読む**経路。
fold 対象行が bank でも答えられる場合、slot に入る値は bank の原本 gather → fold の addend 加算という
順で決まり、4c はその順序を変えない（fold の解は不変）。`travels`（転送 MiB）自体は減らない ——
4c は **I/O 形状の改善**（strided walk → 1 発 pread、page cache 非汚染）で、削減量の改善は Step 3 の fold が担う。

### 12.4 期待値（実機 Run 11 の前に）

1,100 token 級 prompt の streamed 行は過去実測 **10,310 行**（`run/20261222-074007/s3bon:132-134`）。そのうち
層 47 の非 arena 席（2,934 席配置の arena から外れた分）は **概算 400 行 / 約 1.0 GiB**。層 47 の 1 行は
**2.54 MiB**（11 bank 枚・`row_base 24064`）。だから Run 11b の `l4fill: prefill:` は

- `rows > 0`（期待 ≥ 1、`GATEC_S4C_BANK_ROWS`。実測は数百行を期待）
- `archive / width / names / open / delta / crc == 0`（クリーン台帳なので 0 が正常）
- `rows + gguf == その pass の streamed 行数`、`reasons == gguf`

### 12.5 Gate A / B / ランナー（GPU 非接触）

| 項目 | 結果 | 記録 |
|---|---|---|
| Gate A（C++ 44 本） | `cpp_tests=44 pass=43 fail=1 build_diag_total=0`（fail は GPU 要りの `card_check_test`） | `logs/tmp/s4d_gateA_cpp.txt` / `logs/tmp/s4d_tests/results.txt` |
| Gate A（Python 9 suite） | `suites_failed=0` / `tests_ran=302` | `logs/tmp/s4d_gateA_py.txt` |
| Gate B（増分ビルド） | `build_rc=0` / `build_warning_lines=0` / `new_only_warn=0` / `build_error_lines=0` | `logs/tmp/s4d_gateB.txt` |
| Gate B（resource usage） | 基準 `logs/tmp/s3i_res.txt`（7,533 行 / 3,542 シンボル）に対し `res_lines=7533`・**`raw_diff_lines=0`**・変更/削除 0・追加 0（**新規カーネル 0**） | `logs/tmp/s4d_res.txt` / `s4d_res_diff.txt` |
| ELF 構成 | `sm_75 34 / sm_120 35 / sm_120a 1`（不変） | `logs/tmp/s4d_gateB.txt` |
| 新ビルド MD5 | `da91c38c7d46ff8d0da0811960c331c2`（`build_sm75/src/split/strata-split-2`） | 同上 |
| 出荷バイナリ | `7eb606540e4b51cf0e62c7dc9229582f`（本番稼働のまま） | 同上 |
| `--step4a --dry-run` | `PASS 19 / WARN 1 / FAIL 0` | `logs/s4d_dry_step4a.log` |
| `--step4b --dry-run` | `PASS 20 / WARN 0 / FAIL 0` | `logs/s4d_dry_step4b.log` |
| `--step4c --dry-run` | `PASS 20 / WARN 0 / FAIL 0`（Run 11a / 11b 予定表示・`l4a_clean` 表示込み） | `logs/s4d_dry_step4c.log` |
| mock ハーネス | `MOCK: PASS（53 関数を実呼び / 未定義変数 0 件 / 判定向き 188 件すべて一致）` | `logs/s4d_mock.log` |

新規 mock 判定: `clean_promote_{lines_two,fields_sum,mib_sum,rows_plus_gguf,reasons_eq_gguf,slices_are_double,engaged}` /
`trap_promote_refusals`（FAIL）/ `trap_old_gguf_is_slices` / `trap_column_sum_short`（`2808`）/
`s4b_bank_rows_thin`（既定下限 50 行で FAIL）/ `l4fill_min_rows_default` /
`prefill_{lines_two,fields_sum,mib_sum,rows_plus_gguf,reasons_eq_gguf,rows_engaged,rows_not_promote}` /
`prefill_refusal_crc`（FAIL）/ `prefill_rows_zero`（FAIL）/ `prefill_no_print`（FAIL）/
`prefill_rows_loose`（WARN）/ `s4c_off_quiet_ok` / `s4c_off_quiet_bad`（FAIL）。

**実機の次の一手**: `bash logs/tmp/gatec_step1/run_gatec_step1.sh --step4c`
（Run 9a / 9b → Run 10a / 10b（クリーン台帳）→ Run 11a / 11b）。

## 13. Step 4c 実測 `run/20261223-151018` — FAIL 3 件の真因と `arm()` の根治

`--step4c` は **`PASS 68 / WARN 10 / FAIL 3`**（`48/48 active`・`Xid 0`・`8010 /health=200`・出荷 MD5
`7eb606540e4b51cf0e62c7dc9229582f` 無傷）。**Step 4a / Step 4b は完全 PASS** で、4b は `.bank128` から
**100 行 / 200 スライス / 253.91 MiB / 9 ファイル open**、硬い拒否 0、会計 `100 + 2,961 = 3,061` 完全一致、
2 枚 promote `839.2 → 707.6 ms`。FAIL は 4c の 3 件だけ。

### 13.1 真因 1 — `l2pf: pass` の印字門を渡していなかった（ランナー）

| 観測 | 事実 |
|---|---|
| Run 11a / 11b の env | `FNX_L4_CATALOG` + 帰化のみ（`FNX_PF_TIMING` 未渡与） |
| `s4pon/strata-tp.log` の `l2pf: pass` 行数 | **0 本**（実 Prefill は `prompt 1794 tokens … in 1600 ms` で完走） |
| pass 行の印字門 | `l2_pf.cu:1947` の `if (env_flag("FNX_PF_TIMING"))` |
| `FNX_L2_PF_TIMING` の実体 | `l2_pf.cu:757` で読む `s.timing`。2,425 行の breakdown 1 行専用で、pass 行は出さない |
| swap 節 | `l2_pf.cu:1957` の側は `evac::pf_delta_swap()`（`FNX_PF_DELTA_SWAP=1`）のときだけ付く |

Run 11 は `FNX_PF_DELTA_SWAP` を立てないので pass 行は「素の格式」になる。旧判定の `swap_totals_live` は
swap 節込みの正規表現（`l2_pf.cu:1957` 側）しか見ないので、`FNX_PF_TIMING=1` を渡しても 0 本のままだった。
→ **`pf_pass_totals()`**（前置き `N streamed M MiB into S MiB xP, ring R` だけを見る両格式共通の読み方）を
新設し、Run 11a / 11b へ `FNX_PF_TIMING=1` を明示した。

### 13.2 真因 2 — ファイル読み枝はゼロブート以外で 1 回も通らない（測定設計）

`l4bank::fill_pf_row()` は `l2_pf.cu:2096` のファイル読み枝（`pc.geo` を持つ片）からしか呼ばれない。

- 片は `l2_pf.cu:1903` で `cpu_host_gu[i] && cpu_host_dn[i]` が揃えば **RAM 原本から**（`geo` 無し）で終わる。
  通常起動の L1/L2 外の行は host RAM コピーを持つ（実ログ `2997 experts resident, 7789 outside with a RAM copy`）。
- `geo` 片は `l2_pf.cu:1915-1918` で `cold_pool[l]` から作る。`cold_pool` は **`model.cpp:2376-2379` で
  `fnx::zero_boot()` のときにだけ** `prepare_cold_pools()` が立てる。
- したがって `FNX_ZERO_BOOT=1` でない Run は ON でも OFF でも `pc.geo` 片が 0 本で、`l4fill: prefill:` は
  `0 row(s) … GGUF answered 0`（実ログ `s4pon/strata-tp.log:159-160`）になる。**エンジンの不具合ではない。**

候補 B（通常起動で `demote(all, clean drop)` → `promote(mode=empty)`）は `l2_bank_pick.hpp:212-233` の
`row_answer()` が `clean = missing && allow_file && file_all` —— **host コピーが 1 枚でも残る行は clean に
ならない** —— なので、clean で降りるのは host コピーの無い行だけ。長文 Prefill が会う行の大半は RAM コピー側
で、層 47 を確実に踏めない。**採用は候補 A（`FNX_ZERO_BOOT=1`）**: Step 1 実測で起動 27.5 s・`VmSwap ≈ 0`・
majflt 非爆増（`docs/step1_unified_128m_bank_design.md:390`）が確定済みで、`FNX_ZB_DRAIN=1`（既定）が
読んだ page を返す。OFF 側も同じゼロブート位相で GGUF strided walk を読むので比較がクリーン。

### 13.3 真因 3 — PF だけの扉には台帳も層記述も渡っていなかった（引擎・ latent）

`l2_pf.cu:1534-1536` は `pf_on()` のときだけ `snapshot()` と `note_layer()` を呼ぶが、

- `l4_bank.hpp::note_layer()` の門が `if (!on()) return;`（**arena の扉**）だったため層記述が 0 層。
  `decide()` は `l4_bank.hpp` の `s.layers.empty()` 検査で**計上せずに** `nullptr` を返す。
- `engine.cu` の `l4_note()` が `if (l4bank::on()) l4bank::use_ledger(&L);` だったので、PF だけの Run は
  台帳ポインタも `nullptr` のまま（`"no ledger was handed to the arena fill"` の枝にすら届かない）。

151018 の Run 11b は真因 2 で ask が 0 件だったので症状は「全列 0」だったが、ゼロブートで測っていた場合は
`GGUF answered <streamed 行数>` / `rows 0`（層未記述なので理由列も 0）になっていた。**どちらの門も 2 つの
扉の共通項**なので `armed()` / `layers_wanted()` / `arm()` として集約した。

| 修正 | 位置 |
|---|---|
| `armed()`（= `on() \|\| pf_on()`）新設 | `engine/src/split/src/l4_bank.hpp:106` |
| `layers_wanted()`（= `armed()`）新設 | `engine/src/split/src/l4_bank.hpp:110` |
| `note_layer()` の門を `layers_wanted()` へ | `engine/src/split/src/l4_bank.hpp:391` |
| `arm(L)`（`armed()` のときだけ `use_ledger`）新設 | `engine/src/split/src/l4_bank.hpp:411` |
| 起動境界を `l4bank::arm(&L)` へ | `engine/src/split/src/engine.cu:206` |

既定 OFF 契約は不変: 両扉 closed → `armed()` false → 台帳ポインタ無し・層記述無し・open 0・印字 0。

### 13.4 テスト（`l4_bank_fill_test.cpp`）

- `open_ledger()` を `l4bank::use_ledger()` ではなく **`l4bank::arm()` 経由**へ変更
  （`engine/src/split/tools/l4_bank_fill_test.cpp:568-576`）。 desk run が自分で台帳を差し込む形だと、
  起動が台帳を渡すかどうかの契約が 12 本すべてから隠れていた。
- 新規 case:
  - `arm_one_door`（`FNX_L4_PF_BANK=1` / FILL 未指定）: `armed()` / `layers_wanted()` / `has_ledger()` が
    すべて true になり、`fill_pf_row()` が bank から 1 行を返し `no_entry == 0`。
  - `arm_off_is_nothing`（両扉 closed）: `armed()` / `layers_wanted()` false、`arm()` は台帳を渡さない
    （`has_ledger()` false）、`fill_pf_row()` は false、12 列すべて 0。
- **変異確認**（回帰が実際に効くことの証拠）: `arm()` の門を `if (on())` へ戻すと
  `pf_two_doors FAILED (4)` / `arm_one_door FAILED (3)` / 合計 7 failures。元へ戻すと 14 case すべて ok。

### 13.5 ランナー（`--step4c`）

- Run 11a / 11b の env へ **`FNX_ZERO_BOOT=1 FNX_PF_TIMING=1`**（11b だけ `+ FNX_L4_PF_BANK=1`）。
- `pf_pass_totals()`（pass 行の streamed 行数・MiB・streamed>0 pass 行数）を新設し、
  `s4c_long_streams_{off,on}` をそれへ切り替え（swap 節の有無に依存しない）。
- `l4fill_pf_line_identity()` / `l4fill_pf_account()` を新設し、Run 11b だけ **`s4c_pf_account`** を追加:
  pass ごとの `GGUF == 理由列 7 種合計`（割れたら FAIL）と、`rows + GGUF == pass 行の streamed 行数合計`
  （超過は FAIL、不足は WARN＝plan 後に席へ載った行が file 枝を通らないケース）。
- `L4FILL_PF_MIN_ROWS` の既定を `1 → 100`（ゼロブートの長文 pass で cut の層 47 = 512 行が bank から返る）。
  0 で WARN へ緩められる（`GATEC_S4C_BANK_ROWS`）。
- `STAGE_MD5` を `--step4b` / `--step4c` とも新ビルドへ同期。

期待値（実機）: Run 11b で `rows >= 100`（層 47 の streamed 席ぶん）、`no_entry` は cut 外 47 層ぶん、
硬い拒否（archive / width / name / open / delta / crc）0、`rows + GGUF == streamed 合計`、
`prompt_ms` は OFF 以下＋15% まで、`VmSwap` 非増、`Xid 0`、`8010` 自動復旧。

### 13.6 Gate A / B / ランナー（GPU 非接触）

| 項目 | 結果 | 記録 |
|---|---|---|
| Gate A（C++ 44 本） | `cpp_tests=44 pass=43 fail=1 build_diag_total=0`（fail は GPU 要りの `card_check_test`。`l4_bank_fill_test` は 14 case すべて ok） | `logs/tmp/s4e_gateA_cpp.txt` / `logs/tmp/s4e_tests/results.txt` |
| Gate A（Python 9 suite） | `suites_failed=0` / `tests_ran=302` | `logs/tmp/s4e_gateA_py.txt` |
| Gate B（増分ビルド） | `build_rc=0` / `build_warning_lines=0` / `new_only_warn=0` / `build_error_lines=0` | `logs/tmp/s4e_gateB.txt` |
| Gate B（resource usage） | 基準 `logs/tmp/s3i_res.txt`（7,533 行 / 3,542 シンボル）に対し `res_lines=7533`・**`raw_diff_lines=0`**・変更/削除 0・追加 0（**新規カーネル 0**） | `logs/tmp/s4e_res.txt` / `s4e_res_diff.txt` |
| ELF 構成 | `sm_75 34 / sm_120 35 / sm_120a 1`（不変） | `logs/tmp/s4e_gateB.txt` |
| 新ビルド MD5 | `ba940afcbfe8a0747c4ae24931177d29`（`build_sm75/src/split/strata-split-2`） | 同上 |
| 出荷バイナリ | `7eb606540e4b51cf0e62c7dc9229582f`（本番稼働のまま） | 同上 |
| `--step4a --dry-run` | `PASS 19 / WARN 1 / FAIL 0` | `logs/s4e_dry_step4a.log` |
| `--step4b --dry-run` | `PASS 20 / WARN 0 / FAIL 0` | `logs/s4e_dry_step4b.log` |
| `--step4c --dry-run` | `PASS 20 / WARN 0 / FAIL 0`（Run 11a / 11b はゼロブート + `FNX_PF_TIMING=1` の予定表示） | `logs/s4e_dry_step4c.log` |
| mock ハーネス | `MOCK: PASS（56 関数を実呼び / 未定義変数 0 件 / 判定向き 201 件すべて一致）` | `logs/s4e_mock.log` |

新規 mock 判定: `pf_plain_{streamed_rows,streamed_mib,pass_lines}` /
`long_pf_plain_verdict` / `long_pf_plain_no_pass` / `pf_swap_streamed_rows`（swap 節付きも同じ前置きで読める）/
`zb_identity_five`（`3 0 515 10307 10307`）/ `pf_account_{exact,reason_split,over,short,no_rows,no_print}`。

**実機の次の一手**: `bash logs/tmp/gatec_step1/run_gatec_step1.sh --step4c`
（Run 9a / 9b → Run 10a / 10b（クリーン台帳）→ Run 11a / 11b（ゼロブート + `FNX_PF_TIMING=1`））。

## 14. Step 4c 実測 `run/20261223-160836` — 49,016 行が `0 row(s)` だった真因（`Piece` の `card`）

`--step4c` は **`PASS 69 / WARN 11 / FAIL 2`**（`s4c_bank_rows` / `s4c_pf_account`）。Step 4a / Step 4b は継続
完全 PASS で、`s4c_prompt_ms` は OFF `19,672.6 ms → ON 19,414.8 ms`、生成 1 バイト一致、`44/44 active`・
`Xid 0`・`8010 /health=200`・出荷 MD5 `7eb606540e4b51cf0e62c7dc9229582f` 無傷。

### 14.1 実ログが示していたこと（エンジン側は走っていた）

| 実ログ（`s4pon/strata-tp.log`） | 実測 |
|---|---|
| `:114` | `l4cat: load: 1 ledger(s) and 12 asset(s) read, 512 of 24576 rows answer from a cut bank`（台帳は積めている） |
| `:130` / `:167` / `:188` | pass 1 `24576 streamed 49987 MiB` / pass 2 `24440 streamed 49710 MiB` / pass 3 `24312 streamed 49452 MiB` |
| `:155-156` ほか | `l2pf: slot rows prewarmed from the file 9337.1 ms in 48 call(s), 48.55 GiB` / `l2pf: slot rows cut and copied 5805.7 ms in 48 call(s), 48.55 GiB` |
| `:139` / `:173` / `:194` | `l4fill: prefill: 0 row(s) and 0.00 MiB … GGUF answered 0, refused no entry 0, archive 0, width 0, names 0, open 0, delta 0, crc 0`（3 回とも 12 列すべて 0） |

prewarm と cut & copy が 48 層ぶん走っている = `pc.geo` 片は実在し、`l2_pf.cu:2109` の `fill_pf_row()` は
pass ごとに数万回呼ばれていた。なのに 12 列が全部 0 だったのは、**呼び出しが `l4_bank.hpp` の 2 行目で
カウンタに触れず戻っていた**ため。

### 14.2 真因 — geo 片が `card` を載せておらず、受け手は無言で断っていた

- 片の構築は `l2_pf.cu:1890-1931`。カード `t`（`for (int t = 0; t < NCARD; ++t)`）ごとに
  `pv.push_back({nullptr, dst, gs + ds, e, &cp->geo})` としており、`Piece::card`（`l2_pf.cu:73`）は
  **aggregate 初期化の省略で既定値 `-1`** のままだった。Step 4c 初版はここで 5 つまで書いていた。
- 受け手 `l4_bank.hpp::fill_into()`（`:733`）は改修前 `if (!dst || card < 0 || card >= NCARD) return false;`
  を**ロック前・カウンタ前**で置いていた。ページングされたバンクでも `decide()` でもない、理由文すらない
  無言 false。→ 49,016 行すべてが GGUF strided walk へ落ち、`l4fill: prefill:` は全列 0。
- desk テストが捕まえられなかった理由: `prefill_parity` も `arm_one_door` も**実在するカード番号**で
  `fill_pf_row()` を呼んでいた。壊れていたのは呼び出し側だけで、呼び出し側は `.cu` の中にいる。

### 14.3 根治

| 箇所 | 修正 |
|---|---|
| `l2_pf.cu:1931` | `pv.push_back({nullptr, dst, gs + ds, e, &cp->geo, t});` —— カードを片に載せる（1 発 pread の共有行からこのカード分だけを gather する） |
| `l2_pf.cu:69-73` | `Piece::card` の注記を「geo 片は必ず載せる / 未載せは count 付き拒否」に更新 |
| `l4_bank.hpp:746-755` | `card` 範囲外・`dst` 無しを **GGUF + width** に計上し、理由文を返す。`!gate`（扉が閉じている）は無計上・無印字の契約のまま |
| `l2_pf.cu:1543` / `:2110` | pass ごとに「断られた最初の理由文」を 1 本だけ控える（hot loop に印字は無い。最初の 1 回だけ文字列を写す） |
| `l2_pf.cu:2453-2458`（`end_pass()`） | その pass が `rows == 0 && gguf > 0` だったときだけ `fnx: l4fill: why: <文>` を 1 行出す。別ラベルなので `l4fill: prefill:` の 12 フィールドパーサは 1 列も食わない |

`width` はランナーの硬い拒否列（`L4FILL_HARD="7 8 9 10 11 12"`）に入った。同じ regression が再発すると
Run 11b の `s4c_bank_rows` は `width > 0` で即 FAIL するので、「音なしで 0 行に戻る」状態は消えた。

### 14.4 無言 return の点検（毎行印字は足さない）

| 箇所 | 条件 | 計上 | 結論 |
|---|---|---|---|
| `l4_bank.hpp::fill_into()` `!gate` | 扉が閉じている | 0（印字 0） | 契約どおり。`FNX_L4_PF_BANK=0` / `FNX_L4_BANK_FILL=0` は 1 バイト不変のまま |
| 同 `card` 範囲外・`dst` 無し | 呼び出し側が配置を言えない | **GGUF + width**（本次） | 是正。`decide()` の memo は触らないので、同じ行を正しいカードで再依頼すればその後 bank から答える |
| `decide()` 層未記述 | まだ誰もその層の幾何を作っていない | GGUF のみ（理由列は動かさない） | 両扉は依頼する前に全層を記述する（`l2_pf.cu:1544` / `l2_banks.cu:367` / `l2_offload.cu:4322`）ので到達不能。到達した場合は理由列合計 != GGUF として pass 単位の突合が音を出す |
| `decide()` memo `state == 2` | 先に断われた行 | `count == fresh` のときだけ（同一行の 2 枚目は数えない） | 1 行 1 計上（`reasons_answer_twice` が固定） |
| `answers()`（demote の価格付け） | 照会のみ | 巻き戻し（実際に open したバンクファイルだけ計上） | 価格付けが会計を汚さない（`pricing_asks_quietly`） |

### 14.5 `s4c_pf_account` の窓の点検 — `streamed 49016` の正体

`--step4c` の `s4c_pf_account` は **`long_run` 直後・`det_run` 前**（`run_gatec_step1.sh:3255-3262`）で評価される。
Run 11b の 3 pass のうち窓に入るのは pass 1（`24,576 streamed`）と pass 2（`24,440 streamed`）だけで、
合計は **`24,576 + 24,440 = 49,016`**。pass 3（`24,312 streamed` / 全 3 pass 合計 73,328）は判定後の
`det_run` ぶん。`pf_pass_totals()` は pass 行（`l2_pf.cu:1965`）から **`s.n_stream` = "streamed" の数値**を
読むので窓と一致している（先頭の `24504 experts to card 2` のような「依頼総数」とは混同しない。pass 3 は
`24440 experts / 24312 streamed` で、`resident 128` を引いた値が streamed）。

合計だけの突合では 1 pass の過大計上が別 pass の過小を打ち消すため、**`l4fill_pf_pair()`**
（`run_gatec_step1.sh:1735-1752`）を新設して、pass 行と `l4fill: prefill:` 印字行を出順に 1 組ずつ照合する
（`end_pass()` は pass ごとに必ず 1 行出す）。

- `streamed > 0` の pass → 対応する印字行の `rows + GGUF == streamed`（完全一致でなければ FAIL）
- `streamed == 0` の pass → 対応する印字行も `0 行`（前回 pass の残留なら FAIL）
- 本数が合わない（pass 行 without 印字行 / 印字行 without pass 行）も割れとして FAIL

`l4fill_pf_account` は 3 引数目にこの 5 フィールドを受け取り、合計検査の前に照合する。

### 14.6 Gate A

`l4_bank_fill_test` へ **`pf_piece_names_its_card`** を追加（`FNX_L4_BANK_FILL` 未指定・
`FNX_L4_PF_BANK=1`・catalog 有効という Run 11b と同一の扉で、`l2_pf.cu` と同一 arity の `SlotPiece` を使う）:

- `card` を省略した片 → 拒否、`gguf +1` かつ `width +1`（同一行の 2 枚目を再依頼しても 1 行 1 計上）、
  理由文は `the ask named card -1, and this run has 2`、`pf_decided_bank()` は何も約束しない
- `card` を載せた片 → bank から答え、カード 2 枚ぶん**ファイルの strided walk と 1 バイト一致**
- 台帳がモデル側へ残す行 → `no_entry`。`rows > 0 && gguf > 0 && no_entry > 0`（実機同一組み合わせの要求）
- 会計 `rows + gguf == 3`・`reasons == gguf`・`slices == NCARD`、印字行は 12 フィールドの同一フォーマット

変異確認: `fill_into()` の計上を外すと `pf_piece_names_its_card FAILED (3)`（7 failure）。

- C++ 全 44 テスト（`logs/tmp/s4f_cpp.sh`）: `cpp_tests=44 pass=43 fail=1`（fail は GPU 要りの既知
  `card_check_test`）/ `build_diag_total=0`（`logs/tmp/s4f_gateA_cpp.txt`）。`l4_bank_fill_test ok: 0 failure(s)`、
  `delta_fold_parity: 400 checks, 0 failures`、`bank128_delta_test` / `l2_swap_plan_test` / `conv_budget_test` /
  `l4_catalog_engine_test` すべて ok。
- Python 9 スイート: `python_modules_ran=9 tests_ran=302`・`suites_failed=0`（`logs/tmp/s4f_gateA_py.txt`）。

### 14.7 Gate B（新規カーネル 0）

`build_rc=0`・`build_warning_lines=0`・`build_error_lines=0`・`new_only_warn=0`。
`cuobjdump --dump-resource-usage -arch sm_75` を `logs/tmp/s3i_res.txt`（7,533 行 / 3,542 シンボル）と比較して
**`raw_diff_lines=0`**・既存シンボル変更/削除 0・新規追加 0、ELF `sm_75 34 / sm_120 35 / sm_120a 1` 不変。
新ビルド MD5 **`3985b5d4b48f0b9b2907b69050677a77`**（`logs/tmp/s4f_gateB.txt`。
`run_gatec_step1.sh` の `--step4c` / `--step4b` の `STAGE_MD5` を同期済み）。出荷
`out/Strata/engine/strata-split-2-sm75` は `7eb606540e4b51cf0e62c7dc9229582f` のまま（未昇格）。

### 14.8 ランナー / mock

- `l4fill_pf_pair()` 新設（`run_gatec_step1.sh:1735`）と `l4fill_pf_account` の 3 引目化（`:1754`）、
  Run 11b の呼び出しで窓を明示（`:3260-3262`）+ summary へ突合 1 行。
- `mock/mock_check.sh` へ fixture 4 本・case 14 件（`pf_pair_{ok,quiet,short,resid}` と
  `l4fill_why_label` / `why_label_*`）。実機 `-160836` 同型の `quiet` は `3 3 73328 0 3` → FAIL、
  修正後期待の `ok` は `3 0 49016 49016 3` → PASS。`fnx: l4fill: why:` が `l4fill: prefill:` の 12 フィールドへ
  1 列も混入しないことを `why_label_prefill_fields` で固定（文中の "has 2" が混入したら即化ける）。

### 14.9 次の実機 Run 11b に期待する数値

層 47 の `.bank128` が答える行は 512（`l4cat: load` の `512 of 24576`）。帰化で L1 へ移った行は streamed から
外れるので、pass あたりの期待は **`rows ≒ 448〜512`**、`GGUF = streamed − rows`、
`archive / width / names / open / delta / crc = 0`、pass ごとに `rows + GGUF == streamed`（1 対 1 突合）、
`l4fill: why:` 印字 0 行、`prompt_ms` は OFF 側 +15% 以内、`VmSwap` 非増・`Xid 0`。

---

## 15. Step 4c 実測 `run/20261223-171244` — 完走の確定値と `pread 185 MiB/s` の原因切り分け（Read-Only）

本節はコードを 1 行も変えていない。`--step4c` が `PASS 68 / WARN 14 / FAIL 0` で完走した実測を確定値として残し、
WARN に落ちた 2 件（`s4c_prompt_ms` と Step 4b promote の遅延）を一次ログと再測だけで切り分ける。

### 15.1 確定値

| 観点 | 実測 | 一次証拠 |
| --- | --- | --- |
| Gate C 総計 | `PASS 68 / WARN 14 / FAIL 0` | `run/20261223-171244`（runner stdout） |
| Step 4a | 継続 PASS（`l4cat: load:` 15 フィールド / 帰化拒否 1 席 = platter の `r448`） | `s4aon/strata-tp.log` |
| Step 4b | `.bank128` **100 行 / 200 slice / 253.91 MiB / 9 枚**・硬い拒否 0 | `s4bon/strata-tp.log:158`（1 行 / 23 ms）、`:162`（99 行 / 1,609 ms） |
| Step 4c Run 11b | `.bank128` **1,015 行 / 2,030 slice / 2,577.15 MiB / 11 枚**・硬い拒否 0 | `s4pon/strata-tp.log:137`、`:172` |
| Prefill 会計 | `1,015 + 47,745 = 48,760`（`rows + GGUF == streamed`・`reasons == GGUF`・2 pass 1 対 1 突合） | `s4c_pf_account` |
| 健全性 | `44/44 active`・`Xid 0`・`8010 /health=200`・出荷 MD5 `7eb606540e4b51cf0e62c7dc9229582f` 無傷 | 同 run |

### 15.2 `l4fill: prefill:` が 3 pass で見せた速度

| pass | 印字行 | rows | MiB | ms | MiB/s | open | slices | GGUF answered |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | `s4pon/strata-tp.log:137` | 512 | 1,300.00 | 6,979 | 186 | 11 | 1,024 | 24,064 |
| 2 | `:172` | 503 | 1,277.15 | 6,919 | 185 | 0 | 1,006 | 23,681 |
| 3 | `:192` | 503 | 1,277.15 | 3,063 | **417** | 0 | 1,006 | 23,553 |

- runner の集計（1,015 行 / 2,577.15 MiB / 13,898 ms）は **pass 1 + pass 2** の和。pass 3 は 1 対 1 突合の窓の外。
- **pass 3 だけ 2.3 倍速い**（417 vs 185 MiB/s）。同一行幅（2,662,400 B）・同一件数（1,015 行）を単一スレッドで
  読み回した再測 `logs/tmp/s4i_crc_bench.txt`（warm）が **425 MiB/s** なので、**定常状態は既に単一スレッド read の
  上限に張り付いている**。ここから速くするには「並列化」か「そもそも読まない」しかない。
- `open` は pass 1 の 11 枚だけで pass 2 以降 0。Reader プール（`l4_bank.hpp:662` で同一 path を引き当てる）は
  生きているので、初回 open は 1 回分しかない。

### 15.3 `prompt_ms 17,533.2 → 21,125.8 ms`（+3,592.6 ms / +20.5%）の切り分け

| 実測 | OFF | ON | 証拠 |
| --- | --- | --- | --- |
| long prompt_ms | 17,533.2 ms | 21,125.8 ms | `det_s4plongoff.stats:5` / `det_s4plongon.stats:5`（PROMPT_N=1794 同一） |
| prewarm 合計（loadtrace・48 呼出） | 12,697.8 ms / 48.82 GiB = 3,938 MiB/s | 12,070.0 ms / 48.82 GiB = 4,143 MiB/s | `s4poff/strata-tp.log:153` / `s4pon/strata-tp.log:153` |
| bank pread 計上 | 印字 0 行 | 13,898 ms（pass 1+2）／3 pass 計 16,961 ms | `:137` `:172` `:192` |
| long 応答本文 | `finish=length`・48 tok・SHA `c823bc2c…` | `finish=length`・48 tok・SHA `3d6ed386…` | 両 json（本文は不一致 / `det_soft_cmp` の near-tie で non-FAIL・`run_gatec_step1.sh:3733`） |

`prompt_ms` へ直接乗ったのは +3.6 s で、bank pread の 13.9 s は起動直後の 2 pass 側に計上されている。
主因の候補を、証拠が強い順に置く（**確定していない項目は 要確認 と明記する**）:

1. **[High] cold page cache。** ON は pass 1/2 で 11 枚 1.4 GiB に対して 2,577 MiB を `.bank128` から読み、
   OFF は同じ Run で 48.82 GiB を GGUF strided walk で読む（`l2_pf.cu:2091` の prewarm は prewarm 側で別窓）。
   pass 3 の warm 417 MiB/s ≒ 再測の 425 MiB/s は「cold のときだけ 185 MiB/s」の裏返しで、この説明と整合する。
   **long request の span 読みが cold 側へ回った**という壁時計の直接計測は取れていないので 要確認。
2. **[Medium] 単一スレッド直列。** bank 充填は 1 行ずつ（`l2_pf.cu:2100-2108`）で、prewarm の並列 span read
   （4 GiB/s 級）の外側を走る。bank が約束した行は prewarm から除外されている（`l2_pf.cu:2088-2091`）ため、
   bank 分だけ直列になる。ここは設計どおりだが、速度の面ではそのまま置けない。
3. **[Low] global mutex。** `l4_bank.hpp:736` で取って pread（`:779`）まで同じスコープで保持する。単一スレッドの
   再測が同じ warm 速度を出しているので、この Run で律速ではない可能性が高い。2 カード同時の競合は 要確認。
4. **[Low] 行 CRC の再計算ではない。** 再測は crc のみ 447 MiB/s / pread のみ 425 / pread+crc 424-425 MiB/s で、
   CRC は上加算にならない（`bank128.hpp:1856-1930` の byte 毎ループは read に隠れる）。
5. **[Low] `open` / stat。** pass 1 の 11 枚のみ。13.9 s に対する説明量は小さい。

次段候補（**本ターン未適用**。4d の変更面を最小に保つため切り分けたまま置く）:
(a) bank 約束行を prewarm の並列 span へ載せ直す（`l2_pf.cu:2091` の除外を外し、fill 側は hit させる）、
(b) mutex を per-asset 化して pread をロックの外へ出す、(c) 行 CRC を 1 回だけ計算して cache する、
(d) cold span の readahead 枚数を増やす。

### 15.4 Step 4b promote の `13,057 ms → 18,154 ms`

| 実測 | OFF | ON |
| --- | --- | --- |
| promote（全 47 枚 restore） | 13,057 ms（`s4boff/launcher.log:80`） | 18,154 ms（`s4bon/launcher.log:82`） |
| bank として計上された時間 | 0 | 23 ms（`s4bon/strata-tp.log:158`）+ 1,609 ms（`:162`）= **1,632 ms** |

+5,097 ms のうち bank 読みとして数えているのは 1,632 ms だけで、**残り 3,465 ms は説明が立っていない（要確認）**。
候補は (1) 9 枚の初回 open + `.idx` parse（`:162` の `9 bank file(s) opened` は promote 内だが、その ms は
`pread_ms` の外）、(2) ON が読んだ cold が GGUF page cache を圧して restore 側の GGUF 読みを cold にした、
(3) `l4_bank.hpp:736` の mutex、(4) restore が 1 行直列（`l2_banks.cu:2289-2303`）。
restore の実行数は OFF/ON で同じ（2,934 行）ので、比較は同一位相で取れている。

### 15.5 本節の範囲

- コード変更 0。4c の実測ビルドは `3985b5d4b48f0b9b2907b69050677a77`（§14 までを内包）。
- 速度最適化は 4d の後段（4e 相当）へ回し、§16 の 4d は catalog 配線だけに変更を留める。

---

## 16. Step 4d as-built（`FNX_DELTA_FROM_CATALOG` — 差分バンクを `tier_catalog` の第一級エントリへ）

### 16.1 5 点の確定方針と実装の対応

| 方針 | 実装 | 根拠 |
| --- | --- | --- |
| 独立 delta asset（通常バンクと同居させない） | 差分は別配列 `delta_` に保持し、通常バンクの `global_row -> Asset` 解決表 `answer_` を上書きしない | `l4_catalog.hpp:80-92`（型）、`:398-455`（差分の読込） |
| 行空間の正典 `global_row = layer * NEXP + expert` | `.idx` の `row_id` に `Asset::row_base` を足して絶対行へ（4a と同一規則） | `l4_catalog.hpp:425`、`bank_split.hpp:1494` / `:2536`、CLI `--row-base` は `tools/bank_split_main.cpp:112-122` |
| 帰化 L1 定員・追い出し | 席の定員（hot 末尾交換）と QUOTA は 4a まで 그대로。棚から organ を解決する入口だけ差し替え | `l2_naturalize.hpp:228-235`（扉）、`:239-284`（organ 解決） |
| Decode 正典は Step 2b（再量子化席） | 4d は Prefill（fold）と naturalize の入口のみ。Decode kernel は新規 0 | Gate B §16.7（`cuobjdump` 差分 0 行） |
| 同一 manifest への第一級登録 | 基底 43 枚と差分 5 枚を `:` 区切り 1 本として読む（4a の 2 台帳運用から拡張なし） | `FNX_L4_CATALOG=<banks>:<delta>`（§16.6 の実行例） |

### 16.2 二重門と印字（既定 OFF 契約）

- 扉は 2 重: `FNX_L4_CATALOG` が有効 **AND** `FNX_DELTA_FROM_CATALOG=1`。判定は `delta_armed()` の 1 本だけ。
- 引擎は catalog が読めた Run で `L.say()` に続けて `L.say_delta(at)` を呼ぶ（`engine.cu:220`、`:225`）。
  `say_delta()` の先頭は `if (!opened_ || !delta_armed()) return;`（`l4_catalog.hpp:562`）で、**扉が閉じていれば
  表を読まず 1 バイトも印字しない**。
- 印字は 3 種。フィールド順は `plans/l4d/expected.json` と 1:1（runner は `l4delta_line_fields` でフィールドごとに比べる）:
  - `fnx: l4delta: load:` 12 フィールド（`l4_catalog.hpp:561-572`）= assets / rows / lowrank / chan / plane / paired /
    meta / range / conflict / hdd / no_digest / unbuilt
  - `fnx: l4delta: fold:` 9 フィールド（`engine.cu:2282`）
  - `fnx: l4delta: naturalize:` 7 フィールド（`engine.cu:2378`）

### 16.3 fold（Prefill 方式 C）と naturalize の入口

- `delta_fold.hpp:1093-1130` `load_src_from_catalog()`: 24,576 行を 1 行ずつ棚で照会する。
  `:1100` `L.delta_answer(g)` で差分を引き、tag が build に無い行は `no_tag`（`:1102`）、
  `:1105` `L.delta_route_ok(g, RoutePrefillBatch)` が落ちた行は `route`（platter の 12 行がここ）、
  `:1106` `L.answer(g)` に下敷き（通常バンク）が無い行は `no_base`。
  その先（幅・`base_digest`・`not_worth`・NaN ガード）は手編集台帳 `load_src()` と**同じ函数**を通るので、
  Step 3b-3 の双方向会計（`swap delta == folded`）は 1 文字も変わらない。
- `delta_fold.hpp:904-913` は catalog 専用のカウンタ（`CatalogCounts`）、`:1074-1082` は `parse_src_line()` の
  後方互換（catalog 未指定時は `fold_source_step3b.txt` がそのまま効く）。
- `l2_naturalize.hpp:239-284` は棚から帰化 organ（`base_digest` 照合・`FNX_L2_NAT_DELTA` 門・L1 定員）を組み立てる。
  `graduates*.txt` は catalog 未指定時／扉が閉じた時の後方互換フォールバックとして無傷。

### 16.4 先に割れていた 3 点（latent）と根治

1. **`bank_split` が差分の basis 行を重複と誤判定**（`verify` / `anchors` が multi-delta 台帳を不当拒否）。
   basis / mask 行は `row_id >= DELTA_META_ROW_ID0`（`delta_decode.hpp:61`）で、モデルの絶対行ではない。
   引擎は `l4_catalog.hpp:420-423` でスキップしていたが、`verify_ledger`（`bank_split.hpp:636-712`）と
   `do_anchors()`（`tools/bank_split_main.cpp:364-`）が同じ行を 2 度数えて「one expert, two seats」で落としていた。
   → 両側へ basis skip を追加。Gate A 回帰は `tools/l4_delta_catalog_test.cpp` の block 7（basis 共有 2 枚で
   `verify_ledger` true / `delta_rows 4` / `delta_meta 2` / `delta_conflict 0`）。skip を 1 行消すと 2 failures
   （変異確認済）。**引擎の翻訳単位は `bank_split.hpp` を通さないので Gate B の差分は 0 のまま**。
2. **差分 5 asset の `.idx` が別モデルを名乗っていた**。`make_l4d_assets.py` が asset ごとに
   `gatec-s4d-<name>` を `model_id` へ書いていたため、`tier_catalog.hpp:662-665`（`l4_catalog.hpp:388` の
   `check_asset` 経由）が 5 本とも拒否し、棚が空になっていた（引擎は fail-closed で正しい / 作った側が誤り）。
   → generator を `gatec-s4d` へ統一し、5 本を `encode-delta` で再エンコード（`logs/tmp/s4i_l4d_reencode2.log`
   rc=0、`verify plans/l4d/gatec-s4d.manifest` rc=0、`expected.json` の期待値は不変）。
3. **基底 43 枚が無錨だった**（4b で昇格した `row_base` を 4d の plan が使っていなかった）。差分棚
   `24064+480..491` と下敷き `480..491` が違う行になり、`delta_paired 0`・fold `no_base 48`。
   → `make_l4d_assets.py` へ `anchor_ledger()`（`bank_split_step4d anchor`）と `geo_plan["row_base"]` を入れて
   再生成。錨は `anchors` で機械検証する（§16.7 の read-back）。

### 16.5 資産台帳 `plans/l4d/` と期待値

| asset | tag | tier | rows | first_row | payload/row | `base_digest` | 乗る基底 bank |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `gatec-s4d-rank-0000` | `LOWRANK_DELTA` | nvme | 12 | 480 | 8 B | `2ce31c0f08d92629` | `gatec-s4d-l47-0040` |
| `gatec-s4d-thin-0000` | `ACTIVE_CHAN_DELTA` | nvme | 12 | 468 | 307,200 B | `c4c100d4776f0ca6` | `gatec-s4d-l47-0039` |
| `gatec-s4d-plane-0000` | `BITPLANE_SLICE` | nvme | 12 | 456 | 614,400 B | `a22904a87d6020b0` | `gatec-s4d-l47-0038` |
| `gatec-s4d-dense-0000` | `ACTIVE_CHAN_DELTA` | nvme | 12 | 444 | 2,808,688 B（> 全行 2,662,400 B → `not_worth` 12 行） | `9f7362eac0755938` | `gatec-s4d-l47-0037` |
| `gatec-s4d-hdd-0000` | `LOWRANK_DELTA` | hdd | 12 | 432 | 8 B | `0b14cf48e791d858` | `gatec-s4d-l47-0036` |

- 基底台帳 `plans/l4d/gatec-s4d-l47.manifest` は **12 行バンク 43 枚**（`row_base 24064`）で層 47 の 512 行
  （`24064..24575`）を覆う。1 枚 12 行にしたのは「1 差分 asset = 1 基底 bank の digest を名乗る」対応を 3 tag で
  素に保つため（`delta.base_digest` は基底 bank の digest。差分が差分を足し込めない制約は
  `bank_split.hpp:1914-1916`、delta plan の妥当性は `:2044-2046` / `:2103-2105`）。
- 差分 5 枚が占める絶対行は `24496..24555`（60 行・互いに素なので `delta_conflict 0`）。
- `plans/l4d/expected.json`（実 `.idx` から生成）: delta 60 行（lowrank 24 / chan 24 / plane 12 / meta 4）、
  platter 12 行は route 拒否、fold 48 行（lowrank 12 / chan 24 / plane 12）+ `not_worth` 12、帰化 organ 48。

### 16.6 Run 12a / 12b の判定（`--step4d`）

| record | 期待 |
| --- | --- |
| `s4d_off_quiet` | Run 12a（`FNX_DELTA_FROM_CATALOG=0`）で `fnx: l4delta:` 印字 0 行 |
| `l4d_anchors` | 基底 43 枚と差分 5 枚が同一 `row_base 24064`（`l4d_anchor_cmp` + `anchors` が両台帳 rc=0） |
| `l4d_models` | 差分 5 asset の `.idx` がすべて台帳と同じ model を名乗る |
| `s4d_fold_catalog` | Run 12b の `load` / `fold` / `naturalize` 印字を expected.json と 1 フィールドずつ照合 |
| `l4d_ledger_cmp` | 12a（hand 編集 `plans/l4d/fold_source_s4d.txt`）と 12b（棚）の swap / fold 会計 18 フィールドが完全一致 |
| `nat_seat_verdict_4d` | 帰化 organ 48 席（`held + already + no_room == 48` かつ `refused 0`） |
| 4a / 4b / 4c の全 record | 継続（4d は 4c までを内包したビルドで走る） |

### 16.7 Gate A / B / ランナー（GPU 非接触）

- **Gate A（C++）**: 45 本（新規 `engine/src/split/tools/l4_delta_catalog_test.cpp`）→ **44 pass**、fail は
  `card_check_test`（GPU 要りの既知 1 本）・`build_diag_total=0`（`logs/tmp/s4i_gateA_cpp.txt`）。
- **Gate A（Python）**: 9スイート 302 tests、`suites_failed=0`（`logs/tmp/s4i_gateA_py.txt`）。
- **Gate B（新規カーネル 0）**: `build_rc=0`・警告 0・error 0。`cuobjdump --dump-resource-usage -arch sm_75` は
  7,533 行 / 3,542 records で `logs/tmp/s3i_res.txt` と **差分 0 行（追加 0・変更 0・削除 0）**、ELF
  `sm_75 34 / sm_120 35 / sm_120a 1` 不変。引擎 `40679928747b5a907046242ba4891679`、出荷
  `7eb606540e4b51cf0e62c7dc9229582f` 不変（`logs/tmp/s4i_gateB.txt`）。
- **desk tool**: `bank_split_step4d`（`tools/bank_split_main.cpp` を standalone g++ / 警告 0）MD5
  `29c44e164a0305a718bdebb1c11f6182`。`anchors` の read-back は基底 **512 rows / 43 lines / 24064..24575**、
  差分 **60 rows / 5 lines / 24496..24555**（payload は読まない / rc 0）。
- **mock**: 68 関数を実呼び・判定向き 253 件すべて一致・RC=0。新規 fixture は `mock/run/4d/`
  （`banks_ok` / `banks_unanchored` / `ledger_ok` / `ledger_unanchored` / `ledger_wrongmodel` + `.idx` 2 本）、
  新規判定は `l4d_anchor_v_{ok,base_unanchored,delta_unanchored,other_base,anchors_rc,unreadable}` と
  `l4d_models_v_{ok,wrong,unreadable}`（fixture → 事实抽出 → 判定 の 3 段を実コードでなぞる）。
- **dry-run**: `--step4a` PASS 20 / `--step4b` PASS 20 / `--step4c` PASS 20 / `--step4d` PASS 28、
  **WARN 0 / FAIL 0**（`logs/tmp/s4i_dry_step4*.log`）。`STAGE_MD5 = 40679928747b5a907046242ba4891679` 同期済。

### 16.8 実機 Run 12a / 12b に期待する数値

- 12a: `fnx: l4delta:` 印字 **0 行**、`fnx: l4cat: load:` は 4a と同じ 15 フィールド、挙動は 4c までと 1 バイト一致。
- 12b: `l4delta: load: 5 60 24 24 12 60 4 0 0 12 0 0` / `l4delta: fold: 48 12 24 12 0 12 0 0 12` /
  `l4delta: naturalize: 48 12 24 12 0 12 0`、`l4d_ledger_cmp` が 12a と 18 フィールド一致、`swap delta == folded`
  （双方向）、定常 pass で `new 0`・`landing 0 MiB`・`travels < plain`、`Xid 0`・全バンク active・`8010 /health=200`。
- 実行: `bash logs/tmp/gatec_step1/run_gatec_step1.sh --step4d`

## 17. Step 4e as-built（`.bank128` の read を lock の外へ — drive の queue depth を戻す）

Step 4a〜4d で「bank が答える行」は機能として完全に通った。通ったが、**遅かった**。Step 4e は
new ノブを 1 つも増やさず、`l4_bank.hpp` の read 経路を 3 分割して、drive にもう 1 本以上のリクエスト
を同時に見せるターン。新規カーネル 0・新規 pinned 0・新規 stream / event 0・CUDA Graph 非接触。

### 17.1 Step 4d 実測 `run/20261223-200751` の確定値（`--step4d`）

- Gate C 判定: **PASS 106 / WARN 17 / FAIL 0**。4a / 4b / 4c も継続で全 PASS。
- 4c の Prefill 会計: `l4fill: prefill:` の **1,016 行 + GGUF 47,872 = 48,888**（pass 側の streamed 数と 1 対 1 で完全一致）。
- 4b の promote: **100 行 / 200 slice / 253.91 MiB / 8 枚**、硬い拒否 0。
- 4d: `fnx: l4delta:` が 3 門（`load:` 12 フィールド / `fold:` 9 フィールド / `naturalize:` 7 フィールド）で期待フィールド完全一致。
  手編集 `graduates_delta.txt` / `fold_source_step3b.txt` と **18 フィールド一致**、帰化は `15/33/0/0` 一致。
  定常 pass `travels 21,188 < plain 21,242 MiB`、3 カーネル実発火 + `not_worth 7`、L5 delta 12 行拒否、
  `prompt_ms 1,671.6 → 1,625.4 ms`。
- 保護: `48/48 active`・`Xid 0`・`8010 /health=200`・出荷バイナリ `7eb606540e4b51cf0e62c7dc9229582f` 無傷。

### 17.2 4b `promote` 残差（OFF → ON の +3.6 s）の正体

5 回の実機 Run すべてで、全 48 枚 demote からの `promote(mode=restore)` は ON が遅い（同一マシン・同一資産）。

| Run (`logs/tmp/gatec_step1/run/`) | OFF `promote` | ON `promote` | 差 |
| --- | --- | --- | --- |
| `20261223-134504` | 14,767 ms | 16,166 ms | +1,399 ms |
| `20261223-151018` | 15,747 ms | 16,297 ms | +550 ms |
| `20261223-160836` | 15,931 ms | 17,056 ms | +1,125 ms |
| `20261223-171244` | 13,057 ms | 18,154 ms | +5,097 ms |
| `20261223-200751` | 13,454 ms | 17,056 ms | **+3,602 ms** |

`20261223-200751` の内訳（`s4bon/launcher.log:82` と `s4bon/strata-tp.log:158,162`）:

- bank 台帳が実際に計上した pread: `refill/promote` の 22 ms（1 行）+ `promote:` の 1,561 ms（100 行 /
  253.91 MiB / 8 枚）= **1,583 ms**。
- 残り **2,019 ms は GGUF 側の遅化**。OFF 側の GGUF 7,614 MiB/13,454 ms = 566 MiB/s に対して、
  ON 側は GGUF 7,358 MiB/15,473 ms = **476 MiB/s（-16%）**。

一次ソースで特定できた原因は 4 つ、全部 `l4_bank.hpp` と read-ahead の 2 門にある。

1. **pread が全部 1 本の mutex の中**（Step 4e 前の `src/l4_bank.hpp:736` の `std::lock_guard`）。
   `decide()` → `book::Reader::read_row()`（`src/bank128.hpp:1425`、pread は `:1467`、CRC は `:1481`）→
   `gather_into()` までを全部ロック下で実行していた。bank I/O が全スレッド直列で、drive には常に 1 リクエスト。
2. **scratch が process で 1 本**（旧 `State::wide` / `State::held`）。行 1 本ぶんしか持てないから、
   2 行を同時に読むこと自体ができない。
3. **`memo_answers()` が同じ mutex を取っていた**（旧 `src/l4_bank.hpp:714-721`）。
   prewarm の fan_out（`src/l2_pf.cu:2085-2091`）と burst（`src/l2_banks.cu:1219`）は 8 本で走るが、
   判定 1 回ごとに refill の pread を待って直列化していた。
4. **read-ahead が bank 行を丸ごと skip**（`src/l2_banks.cu:1219` の `continue`）。
   Step 4c で「GGUF のページを無駄に温めない」ために入れたスキップで、bank 側の span を誰も要求しなかった。
   つまり bank 行は **cold + 単一スレッド直列**で届く。実測 cold 単直列は 202.7 MiB/s（§17.4）、
   エンジン実測の 163〜185 MiB/s（`:162` の 1,561 ms / 253.91 MiB、および §15 の 185 MiB/s）と同じ形。

`open` / `fstat` / 拒否 3,022 行の `why` 文字列は残差の説明にならない（§17.4 で実測: bank open は
11 枚で 14.8 ms、memo lookup は mutex を握ったままでも 0.7 ns/row）。**差は I/O の直列そのもの**だった。

### 17.3 Step 4e の実装（変更したのは 3 ファイル＋テスト 1 本）

| 場所 | 変更 |
| --- | --- |
| `src/bank128.hpp:1389-1412` | `Reader::row_span()` / `warm_row()`（`POSIX_FADV_WILLNEED`）/ `cool_row()`（`POSIX_FADV_DONTNEED`）。行は 1 本の連続 span なので advise は 1 発。`read_row_raw()` は const + `::pread(fd_, …, off)` でスレッドセーフ（`:1444-1489`）。 |
| `src/l4_bank.hpp:205-215` | `detail::SLOTS = 16` と `Slot { mutex, wide, held }`。16 行ぶんの scratch（1 行 × 16、heap、page-lock しない・mlock しない）。同一行の 2 cards は同じ bucket → 1 pread のまま、別行は同時に読める。 |
| `src/l4_bank.hpp:216-274` | `State` の memo を **payload（`Ent`）と state（`std::atomic<unsigned char>[24,576]`）へ分離**。`ensure_rows()` は `arm()` が 1 回だけ確保。`detail::memo()` は acquire load のみ（lock 無し）。 |
| `src/l4_bank.hpp:587-721` | `decide()` は refuse 時に `e.why` を先に書き、state を `store(2, release)`。答えられる行は `rd` / `row_id` / `bytes` を書いた **最後に `store(1, release)`**。以後その行の payload は書かれないので、acquire した reader は lock 無しで読める。`Ent.reader`（index）は `Ent.rd`（lease の pointer）に置換。 |
| `src/l4_bank.hpp:806-950` | `fill_into()` を 3 段分割:（1）短い lock で `fresh` 判定・`decide()`・読むために必要な 6 つの値だけコピー、（2）**lock の外**で bucket 内 `read_row` + `gather_into`、（3）短い lock でカウンタ加算。 |
| `src/l4_bank.hpp:730-757` | `warm_row()` / `drain_row()` を公開。`published()`（acquire のみ）で lease を取り、fadvise は lock の外。`armed()` で無い者は最初の 1 行で return。 |
| `src/l2_pf.cu:2091-2100` | prewarm の fan_out 内で、bank 確定行は GGUF の `touch_row()` の代わりに **bank の span を `warm_row()`**（同じ 8 本並列の中）。 |
| `src/l2_pf.cu:2163-2171` | `FNX_ZB_DRAIN` が「足りない」と答えた時だけ、この pass が読んだ **bank 行のページを `drain_row()` で返す**（`Model::zb_drain_wanted` の同じ門。`FNX_L4_PF_BANK` が閉じていると 1 行も advise しない）。 |
| `src/l2_banks.cu:1228-1237` | burst は bank 確定行を read-ahead から落とすのではなく **bank 側へ先読み**（`warm_row`）し、`Burst::bank_ask` / `bank_warms` に数える。 |
| `src/l2_banks.cu:1348-1370` | `burst_handback()` は GGUF span の hand-back と同じ判定で **bank ページも返す**。返した時は 1 行だけ印字（`fnx: l2: %s burst hand-back: %d bank row(s) …`）。 |

**会計の据え置き（重要）**: `rows` は「scratch line がその行を忘れた時」ではなく **`fresh`（その行の最初の ask）**
に 1 加算するようになった。bucket 状態と独立に `rows + 理由列 == この call が見た行数` が保たれ、
2 回目に同じ行を戻す promote では `pread_ms` が 0 ms になる（= drive はその行を再び読まない）。
`slices` / `bytes` は ask の回数どおり。Gate C が読む 14 フィールド（`say_fields()`）は一切変えていない。

**既定 OFF 契約**: `FNX_L4_BANK_FILL=0` / `FNX_L4_PF_BANK=0` / `FNX_DELTA_FROM_CATALOG=0` の任一でも
`armed()` が false なので、`fill_into()` は 2 行目で return、`warm_row()` / `drain_row()` も table を読まず、
`ensure_rows()` も呼ばれない（`arm()` は `armed()` の時だけ通す）。確保 0・open 0・印字 0・fadvise 0。
新規 pinned 0・mlock 増 0・`cudaStreamCreate` 0・新規 event 0・CUDA Graph 非接触・L5（hdd）絶対拒否・
CRC 検証（`src/bank128.hpp:1479-1487`）維持。

### 17.4 CPU マイクロベンチ実測（`logs/tmp/s4j_io_bench.txt`、GPU 非接触）

実資産 `logs/tmp/gatec_step1/l4/gatec-l47-0000..0010.bank128`（**11 枚 / 512 行 / 1,300.00 MiB**）を、
tier と同じ `book::Reader`（1 行 1 pread + 切り出し時に封印した CRC）で読んだ数値。

| shape | threads | 状態 | MiB/s（read 部） | total MiB/s |
| --- | --- | --- | --- | --- |
| serial（4d と同じ形・read-ahead 無し） | 1 | cold | **202.7** | 202.7 |
| mutexed（1 本の mutex で read+gather を直列化＝4d の形） | 8 | warm | **415.3** | 415.3 |
| parallel（Step 4e） | 1 | warm | 416.6 | 416.6 |
| parallel | 2 | warm | 812.5 | 812.5 |
| parallel | 4 | warm | 1,578.8 | 1,578.8 |
| parallel | 8 | warm | **2,643.3** | 2,643.3 |
| parallel | 4 | cold | 373.8 | 373.8 |
| parallel + `WILLNEED`（burst 相当の先読み） | 4 | cold | 456.8 | 372.2（advise 646 ms / 512 本） |
| parallel + `WILLNEED` | 8 | cold | 434.7 | 357.4（advise 646 ms / 512 本） |

- **mutex の代価**: warm で 8 本にすると 4d の形は 415 MiB/s で止まり、1 本（416 MiB/s）と同一。
  Step 4e の 8 本は 2,643 MiB/s（**6.4 倍**）。cold でも 1 本 202.7 → 4 本 373.8 MiB/s（1.84 倍）。
- **bank open は残差の説明にならない**: 11 枚で 14.8 ms（1.34 ms/枚）。`fstat` も `.idx` read も入ってこの程度。
- **memo lookup**: 24,576 行 walk を 8 本で 400 回。atomic load **0.1 ns/row**（walk 2.4 µs）に対し、
  mutex を握ったまま **0.7 ns/row**（walk 17.2 µs）。CPU 原価そのものは小さく、 mutex の害は
  握っている間に pread を直列にすること（上の 415 MiB/s）で出る。
- **per-row `WILLNEED` は万能でない**: read 部は 373.8 → 456.8 MiB/s（+22%）だが、advise 自体が
  1.26 ms/row（512 本で 646 ms）かかり、全面 sweep では total はほぼ中立（3,492 vs 3,478 ms）。
  得るものは「fetch が copy の critical path から外れる」こと（H2D と重なる。このベンチには H2D が無い）と、
  burst のように **散らばった plan** を先に名前を-known 順に読む場合の効果。実機で逆転が出ない場合は
  advise 粒度（行おき → span まとめ）を 4f で検討する。
- `DONTNEED` は `FNX_ZB_DRAIN` の門（`Model::zb_drain_wanted()`）が「足りない」と言った時だけ。
  read-only ファイルの clean page なので、返しても worst case は re-read で失われる byte は無い。

### 17.5 Gate A / Gate B / ランナー

- **Gate A（C++）**: `cpp_tests=45 pass=44 fail=1 build_diag_total=0`。fail は `card_check_test`（GPU 要り・既知）。
  `tools/l4_bank_fill_test.cpp` に **`parallel_fills`** を追加（16 场景目）: 8 本 × 12 周 × 3 順序で
  同一 rows を `fill_card()` し、単一スレッド基準と **1 byte 一致**、`slices == fill 数`、
  `bytes == seat 合計`、`rows` は「distinct rows 数以上・fill 数以下」、拒否列は全 0、
  `warm_row` / `drain_row` / `memo_answers` を同時に呼んでも台帳は 1 列も動かさないこと、
  archive 行（memo==2）は warm も drain も false。既存 `reasons_answer_twice`（2 回目 call の rows 計上）も
  新しい bucket 設計でそのまま PASS。
- **Gate B（`logs/tmp/s4j_gateB.txt`）**: `build_rc=0`、警告 0、エラー 0。
  `cuobjdump --dump-resource-usage -arch sm_75` は基準 `logs/tmp/s3i_res.txt` と **差分 0 行**
  （`res_lines=7533`、`sym_records_base=3542 == sym_records_new=3542`、変更・削除 0、追加 0）、
  ELF は `sm_75 34 / sm_120 35 / sm_120a 1` 不変。新規カーネル 0。
- **新ビルド MD5**: `854c52ce53377c7e9b2355154c45f907`（`build_sm75/src/split/strata-split-2`）。
  `run_gatec_step1.sh` の `STAGE_MD5` 4 箇所（4a/4b/4c/4d）を同値へ同期。
  出荷バイナリ `engine/strata-split-2-sm75` は `7eb606540e4b51cf0e62c7dc9229582f` のまま（非接触）。
- **Gate A（python）**: 9 suite / 302 tests / 全 rc=0（`suites_failed=0`）。
- **ランナー（GPU 非接触）**: `bash -n` RC=0、`--step4a` / `--step4b` / `--step4c` / `--step4d` の
  `--dry-run` がすべて **WARN 0 / FAIL 0**（`logs/tmp/s4j_dry_step4*.log`）。
- **mock（`mock/mock_check.sh`）**: **RC=0 / 68 関数実呼び / 判定向き 261 件すべて一致**。
  追加した 8 件は Step 4e の形そのもの: `in 0 ms` でも `rows > 0` なら `s4b_bank_rows` PASS、
  `rows 0 / in 0 ms` は FAIL のまま（warm bucket を口実に silent drop を通さない）、
  および burst の `bank … handed back` 行が `l4fill:` 集計へ 1 行も混ざらないこと（列ズレ再発の回帰）。

### 17.6 実機で確認すること（次ターン）と要確認

- 実行: `bash logs/tmp/gatec_step1/run_gatec_step1.sh --step4d`（4a + 4b + 4c + 4d の通し。Run 10a/10b の
  `promote` が Step 4e の read を踏む）。
- 期待: Run 10b の `fnx: l4fill: promote:` が **前回より小さい `pread_ms`**（1,561 ms → 数百 ms 级）、
  `promote` 実時間が OFF 側と同等以下へ戻る、`s4b_bank_rows`（100 行 / 硬い拒否 0）と会計
  `rows + gguf == 見た行数` はそのまま、`Xid 0`・全バンク active・`8010 /health=200`。
  Run 11b（`FNX_ZERO_BOOT=1` の Prefill）でも `l4fill: prefill:` の `rows > 0` と `pread_ms` 短縮、
  `prompt_ms` が OFF 側以下になること。
- **要確認 1**: `warm_row` の per-row fadvise が実機の burst で Positive に効くか（§17.4 では全面 sweep では中立、
  read 部は +22%）。効かなければ advise 粒度（行 → span）と `POSIX_FADV_SEQUENTIAL` の使い分けを 4f で決める。
- **要確認 2**: scratch 16 bucket の heap（16 × 最大行 2,662,400 B ≒ 40.6 MiB を 1 回だけ grown）。
  既存の単一 line（2.5 MiB）比で resident が増えるが pinned でも mlock でもない。`VmSwap` 非増と
  `MemAvailable` の実測で許容を確認する（設計 7 のメモリ規律の拡張なので、実測が許さなければ SLOTS を減らす）。
- **要確認 3**: 2 回目 promote の `l4fill: promote: N row(s) … in 0 ms` を Gate C がどう読むか。
  mock では PASS を固定済み（`s4b_bank_rows_warm_0ms`）。

## 18. Step 4f as-built（Prefill の窓を複数スレッドで読み、advise は run 単位 1 発）

### 18.1 何を根治するのか（`run/20261223-210851` の WARN の内訳）

- Run 11b（`FNX_ZERO_BOOT=1`）の Pass 2 で `prompt_ms` が `17,164 -> 27,127 ms`（**+9,962.7 ms**）。
  §17 で切り分けた内訳は `prewarm +4,553 ms`（`7,161 -> 11,714 ms`）と `cut & copy +6,102 ms`
  （`5,577 -> 11,679 ms`、うち `l4fill: prefill:` が `6,173 ms` ≒ **207 MiB/s**）。
- `prewarm` 側は 4e の `warm_row()` が 1 行 1 発の `posix_fadvise(WILLNEED)` だったこと（desk では 512 行に
  646 ms = **1.26 ms/行**、`logs/tmp/s4j_io_bench.txt`）と、`.bank128` 側へ読んだページが GGUF 側の
  マッピングを押し出して `touch_row()` まで遅くなること。
- `cut & copy` 側は `l4_bank.hpp` の read が 4e で 16 bucket・lock-free になったのに、**頼む側
  （`l2_pf.cu` の充填ループ）が 1 行ずつしか聞いていなかった**こと。drive には常に 1 リクエストしか
  届かず、cold の単一スレッド帯域（~200 MiB/s）で止まっていた。
- pass ごとの `drain_row()`（`POSIX_FADV_DONTNEED`）も 1 行 1 発で、Pass 2/3 を cold に戻していた。

### 18.2 as-built（変更した場所と、そこで決めた規則）

1. `engine/src/split/src/bank128.hpp:1421` / `:1428` — `Reader::warm_span(off, n)` / `cool_span(off, n)`。
   `posix_fadvise` の WILLNEED / DONTNEED を range 一発。`fd < 0` と `n == 0` では false を返して何もしない。
2. `engine/src/split/src/l4_bank.hpp:769` `RunAdvice{calls, rows, bytes}`、`:783` `advise_run()`、
   `:826` `warm_run()`、`:830` `cool_run()`。**解決済み（published memo）の行だけ**を、同一 Reader かつ
   `off + len == 次の行の off` のあいだ span として伸ばす。穴（原本側へ残した行）・ファイル境界で flush するので、
   advise はこの run が read する権利のある byte 以外を名乗らない。advise は 12 列の台帳を 1 文字も動かさない。
3. `engine/src/split/src/l4_bank.hpp:224` `layer_bank`（0 未確認 / 1 行なし / 2 あり）と `:862`
   `layer_has_banks()`。armed 時に `l4cat::Ledger::answer()` を 512 行なぞって 1 バイトへ記憶する。
   open・stat・計上はゼロ。解決表は起動後不変なので、この答えも不変（48 層のうち 47 層は「行なし」）。
4. `engine/src/split/src/l4_bank.hpp:953` `fill_slices()` — 本体の単位を **行**にした。`row_unit` が真の
   call はそれ自体が「その行の唯一の ask」なので `last_asked`（`:978`）に手をつけない。単一 slice の door
   （`fill_card` / `fill_pf_row`）は従来の「直前に別の行を聞いたか」判定をそのまま使う。
   `:1097` `fill_pf_row_slices()` が Prefill 側の行 door（`RoutePrefillBatch`・`pf_on()` の二重門）。
5. `engine/src/split/src/l2_pf.cu:2006` `for_each_streamed_row_run()` — streamed piece の列から連続行の run を
   `(first, cnt)` で取り出す。**expert 単位**でグループ化し、`geo` の pointer 比較はしない（カードごとに ColdPool の
   `RowGeo` が別物なので pointer では同じ行をまとめられない）。
6. `engine/src/split/src/l2_pf.cu:2122-2125` — prewarm は `layer_has_banks(q)` が真の層だけ、run 単位で
   `warm_run()`。`:2127` の fan_out は `.bank128` が答えると決まった行の `touch_row()` を呼ばない（`:2140`）。
   GGUF 側の page cache を無駄に汚さないという 4c の方針はそのまま、先読みだけが bank 側へ移った。
7. `engine/src/split/src/l2_pf.cu:2179-2323` — 充填窓。**1 窓 = scratch ring の 1 line**
   （`win = ZB_SCRATCH_ROWS * NCARD` slice = このモデルで 8 行）。claim は行単位（`:2187-2245`）で、
   行全体が line に乗らないならそこで窓を閉じる（`:2211`）。
   **なぜ 1 line だけか**: `zb_room()` は「次の line を claim した瞬間」に前の line を閉じ、その line を読んだ
   copy に対して `cudaEventRecord` する（`:2072`）。窓が 2 line 以上を先に claim すると、その record は
   1 line 目の copy が発行される**前**に積まれ、次の窓の `cudaEventSynchronize()` は自分の copy をまたがないまま
   走ってしまい、書き換え済みの line を copy が読む。claim を 1 line に張り付ければ record は必ず
   「その line を読んだ copy を全部 issued した後」になるので、ring の約束は 1 ミリも動かない。
8. `engine/src/split/src/l2_pf.cu:2246-2269` — 窓の `.bank128` 行を `fnx::seat::fan_out(ngroup,
   cut_threads())` で `fill_pf_row_slices()`（行 1 発 pread + gather、bucket 16 分割で lock-free）。
   fan-out は **行の prefix**（`whole_end`）に対してだけ走る。行の形が崩れた末尾は 1 piece ずつ claim して
   従来の per-slice door に渡すので、`win_room` の並びと行の境界がズレることはない。
9. `engine/src/split/src/l2_pf.cu:2270-2323` — copy は従来どおり単一スレッド・同一 piece 順・同一 stream
   （`s.sc`）・同一 event。bank 行は claim 済みの line へ書き込まれた値を `cudaMemcpyAsync` するだけ。
   `cudaMemcpyAsync` 失敗時にも `stop` を立てる（従来の break と同じ意味で、窓の外側は読まれない）。
10. `engine/src/split/src/l2_pf.cu:2356-2359` — hand-back は run 単位 `cool_run()`。`FNX_ZB_DRAIN` の規律
   （read した page は pass が使い終わったら返す）はそのまま、呼数だけが 1 行 1 発 → 1 run 1 発になった。

### 18.3 4f で踏み直した穴（テストが先に気づいた 1 件）

- `fill_slices()` を n 本ループにしたとき、bad card 判定を `int bad_card = -1` のまま `bad_card >= 0` で
  見ていたため、**`card == -1` の unplaceable ask が素通りして `decide()` まで進む**形になった
  （`engine/src/split/src/l4_bank.hpp:985-1008`）。4c の根治（`l2_pf.cu` が `card` を埋め忘れたとき
  GGUF 列 + width 列へ 1 行計上し、文言に `card -1` を出す）が 4f で消えかける形で、既存の
  `pf_piece_names_its_card` が即座に `!pf_decided_bank(...)` を FAIL として拾った。
  判定を `bool bad_card` + `int lost_card` に変えて解決（文言は従来同型）。
- 台帳の単位を row にしたことで、**2 回目以降の pass は拒否の文言を print しない**（`decide()` は
  記憶した reason を列へ加算するだけで、`why` を埋めない。`l4_bank.hpp:600-607`）。テスト側は
  文言を「その call が聞いた順」で読む設計に直し、列の会計（`rows + gguf == 見た行数`、
  `reasons == gguf`）は 2 回目でも同じ数であることを別 check で固定した。

### 18.4 CPU マイクロベンチ実測（GPU 非接触）

`logs/tmp/s4f_io_bench.cpp`（実層 47 の 11 バンク / 512 行 / 1,300.00 MiB、`bank128.hpp` の Reader 実物、
read_row = 1 発 pread + seal した check value、gather は半行 memcpy）。実測は `logs/tmp/s4f_io_bench.txt`。

| 形 | 状態 | prewarm ms | read ms | MiB/s | fadvise 呼数 | 合計 ms | 合計 MiB/s |
|---|---|---|---|---|---|---|---|
| 4e 相当（1t / 先読みなし） | cold | 0.0 | 6,596.5 | 197.1 | 0 | 6,596.5 | 197.1 |
| 4e 相当（1t / per-row prewarm） | cold | 662.2 | 7,072.8 | 183.8 | 512 | 7,734.9 | 168.1 |
| 4f span prewarm（2t） | cold | 319.7 | 3,753.1 | 346.4 | 256 | 4,072.8 | 319.2 |
| **4f span prewarm（4t）** | cold | 321.8 | 3,130.9 | **415.2** | 256 | **3,452.7** | **376.5** |
| 4f span prewarm（8t） | cold | 322.7 | 3,144.8 | 413.4 | 256 | 3,467.5 | 374.9 |
| 4f inline span（4t・advise は窓の内側） | cold | 0.0 | 3,441.5 | 377.7 | 256 | 3,441.5 | 377.7 |
| 4e 相当（1t / 先読みなし） | warm | 0.0 | 3,145.8 | 413.3 | 0 | 3,145.8 | 413.3 |
| **4f span prewarm（4t）** | warm | 0.5 | 854.9 | **1,520.7** | 256 | 855.4 | **1,519.7** |

- 4e の cold 単一スレッド **197.1 MiB/s** は `run/20261223-210851` の 207 MiB/s と一致し、per-row prewarm の
  **662 ms（1.29 ms/行）**は §15 の 646 ms（1.26 ms/行）と一致する。
- 4f（4t）で cold は **376.5 MiB/s（2.24x）**、warm は **1,519.7 MiB/s（3.7x）**。cold の利得は 2t で大半に
  達し（346 MiB/s）、4t 以降は drive 側で頭打ち（8t でも 413 MiB/s）なので、エンジンの窓（8 行）で十分。
- **`posix_fadvise` のコストは advise した byte 数ではなく呼数に比例する**（span でも 1 呼 1.26 ms で、
  span を 64 行へ広げても 1 呼のコストは変わらなかった）。エンジンは `warm_run()` を層あたり 1 run で
  呼ぶので実機では **11 呼 ≒ 14 ms**（bench の 256 呼はスレッドごとに窓を切った上の上限値）。
  prewarm の +4,553 ms は「advise 自体 0.7 s + GGUF 側の page cache 押し出し」の和なので、
  押し出し側の実残りは実機で測る（§18.6 要確認）。
- hand-back: 行単位 512 呼で 82.0 ms → run 単位（bench では 256 呼）で 0.0 ms。エンジンでは 11 呼 ≒ 1 ms 未満。
- `no_entry` の高速判定: 24,576 行の解決表を 8 スレッドで読んでも **0.7 ns/行**（lock を張る形は 0.9 ns/行）。
  `layer_has_banks()` は 1 層 1 バイトの記憶なので、窓の判定コストは 1 層 1 回だけ。

### 18.5 Gate A / Gate B / ランナー（GPU 非接触）

- **Gate A（C++）**: `logs/tmp/s4f_cpp.sh` → `cpp_tests=45 pass=44 fail=1 build_diag_total=0`。
  fail は `card_check_test`（GPU 要り・既知）のみ。`l4_bank_fill_test` は 21 シナリオ全 ok。
  新規 4 シナリオ（`engine/src/split/tools/l4_bank_fill_test.cpp`）:
  - `advise_runs`（`:1792`）— run が **1 呼**になる／穴とファイル境界で span が閉じる／platter（L5）行には
    warm も cool も 1 呼も出ない／advise を 64 回繰り返しても 12 列が 1 つも動かない。
  - `row_slices_one_ask`（`:1888`）— 4 スレッド × 6 行（bank 4・原本 1・platter 1）で rows/slice/列の会計が
    1 つも崩れない（`rows + gguf == 6`、`reasons == gguf`）／1 スレッドで読み直した数と完全一致／
    拒否の文言は piece 順の最初の 1 行に載る。
  - `row_slices_one_door`（`:2065`）— `FNX_L4_BANK_FILL=0` + `FNX_L4_PF_BANK=1` でも行 door は走り（1 行
    2 slice）、arena 側の door は 1 文字も書かない。
  - `row_slices_off`（`:2110`）— 両扉 OFF では解決表を積んでも `layer_has_banks` / `warm_run` / `cool_run` /
    `fill_pf_row_slices` が全部 0 で、fd も列も scratch も動かない。
- **Gate A（python）**: `logs/tmp/s4f_py.sh` → 9 suite / 302 tests / **suites_failed=0**（`python_failed_lines=0`）。
- **Gate B**: `logs/tmp/s4f_gateB.sh` → `build_rc=0`・警告 0（`new_only_warn=0`）・
  `cuobjdump --dump-resource-usage -arch sm_75` は基準 `logs/tmp/s3i_res.txt` と **差分 0 行**
  （`res_lines=7533`、`sym_records_base=3542 == sym_records_new=3542`、変更・削除 0、追加 0）、
  ELF は `sm_75 34 / sm_120 35 / sm_120a 1` 不変。新規カーネル 0。再コンパイルされた翻訳単位は
  `l2_pf.cu` / `l2_banks.cu` / `l2_offload.cu` / `engine.cu`（`logs/tmp/s4f_build.log`）。
- **新ビルド MD5**: `73532cf91649399dc1872e2f4c769553`（`build_sm75/src/split/strata-split-2`）。
  `run_gatec_step1.sh` の `STAGE_MD5` 4 箇所（4a/4b/4c/4d）を同値へ同期。出荷バイナリ
  `engine/strata-split-2-sm75` は `7eb606540e4b51cf0e62c7dc9229582f` のまま（非接触）。
- **ランナー**: `bash -n` RC=0、`--step4a` / `--step4b` / `--step4c` の `--dry-run` が **PASS 20 / WARN 0 /
  FAIL 0**、`--step4d` が **PASS 28 / WARN 0 / FAIL 0**（`logs/tmp/s4f_dry_step4*.log`）。
- **mock（`mock/mock_check.sh`）**: **RC=0 / 68 関数実呼び / 判定向き 261 件すべて一致**。
  4f は `l4fill:` の印字形を変えていないので new mock 関数は不要（回帰は Gate A の `row_slices_one_ask`
  と、既存 `s4c_pf_account` の 1 対 1 突合で固定される）。

### 18.6 実機で確認すること（次ターン）と要確認

- 実行: `bash logs/tmp/gatec_step1/run_gatec_step1.sh --step4d`（4a + 4b + 4c + 4d の通し。Run 11b の
  `FNX_ZERO_BOOT=1` が 4f の窓を読む）。
- 期待: Run 11b の `cut & copy` が **OFF 側と同等以下**（desk 比で cold 197 → 415 MiB/s なので
  `l4fill: prefill:` の `pread_ms` 半分以下）、`prewarm` の +4.5 s が解消、会計
  `rows + gguf == streamed`（`1,016 + 47,872 = 48,888` の同型）と `reasons == gguf` はそのまま、
  `VmSwap` は 4e の実測（`5.39 -> 2.44 GiB`）より悪化しない、`Xid 0`・全バンク active・`8010 /health=200`。
- **要確認 1**: run 単位 span の `WILLNEED` が実機で Positive か。desk では cold の read 自体が
  2t で 346 MiB/s まで上がるので、advise の寄与は小さい（4f の read 並列度が主因）。advise が邪魔なら
  prewarm の bank span 先読みだけを切る（`layer_has_banks` の枝 1 本で切れる形にしてある）。
- **要確認 2**: GGUF 側の page cache と `.bank128` の押し出し競合（+4,553 ms の残り半分と仮定した分）。
  実機で `prewarm` 実時間が OFF 側より大きくなるなら、`FNX_ZB_DRAIN` の `DONTNEED` 粒度
  （pass 末 → run 末）と bank 側の `cool_run` のタイミングを 4g で決める。
- **要確認 3**: 窓 8 行（`ZB_SCRATCH_ROWS`）での queue depth。desk は 4t で頭打ちなので、実機でも
  `pread_ms` が OFF 比 2x 未満しか縮まないなら窓ではなく **pass 跨ぎの先読み**（次 pass の run を
  現 pass の末尾で advise する）が次の手。そのとき ring は 1 line 規則のまま、claim だけ超前へ出す。

### 18.7 実機 Gate C 実測（`run/20261224-000726` / `--step4d` 通し / 2026-12-24）

- **完走**: **PASS 105 / WARN 18 / FAIL 0**（`logs/work.log:12799`）。4a / 4b / 4c / 4d の全 Run が
  FAIL 0 で、`Xid 0`・全バンク active・`8010 /health=200`・出荷バイナリ非接触。
- **4b（Run 10a / 10b / `FNX_L4_BANK_FILL`）**: 実 demote 2 枚の `promote(mode=restore)` が
  **OFF 996.2 ms -> ON 694.3 ms**（`run/20261224-000726/room_s4boff2.log` / `room_s4bon2.log`）。
  4e まで OFF 比で負けていた 2 枚枠が **PASS へ復帰**（bank の 1 発 `pread` が GGUF の strided walk
  より速い）。`all=true` の全枚側は OFF 15,061.6 ms -> ON 16,095.0 ms（+1,033.4 ms）で、ここだけが
  まだ残差（WARN 18 のうち `s4b_promote_ms` 側）。
- **4c（Run 11a / 11b / `FNX_ZERO_BOOT=1` + `FNX_L4_PF_BANK`）**: ON 側の長文 prompt が
  **27,126.7 ms（4e `run/20261223-210851`）-> 21,870.5 ms** で **-5,256.2 ms**
  （`run/20261224-000726/det_s4plongon.stats`）。OFF 側は 17,230.9 ms
  （`run/20261224-000726/det_s4plongoff.stats`）なので、**still +4,639.6 ms（+26.9%）**が
  `s4c_prompt_ms` の WARN として残る（§18.6 の期待「OFF 側と同等以下」には未達）。生成は
  greedy 比較側（`det_soft_cmp`）で FAIL 0。
- **会計は 4f でも 1 対 1**: `l4fill: prefill: 504 row(s) and 1,279.69 MiB gathered out of .bank128 in
  29,514 ms (0 bank file(s) opened, 1008 slice(s)); GGUF answered 23,808, refused no entry 23,808,
  archive 0, width 0, names 0, open 0, delta 0, crc 0`（`run/20261224-000726/s4pon/strata-tp.log`）。
  `rows + gguf == streamed` と `reasons == gguf` は pass ごとに一致している。

> **`in <N> ms` の読み方（4f 以降の仕様）**: 4f で Prefill の slot 充填を複数スレッドへ広げたため、
> `l4fill:` の `in N ms` は **スレッド数のぶん累計した時間**になった（上の行は 1,279.69 MiB /
> 29,514 ms で見かけ 43.4 MiB/s だが、これは wall clock ではなく per-thread 消費の合計）。
> 実時間の比較は `prompt_ms` 側（Run 11a vs 11b）で読むこと。Gate C の
> `l4fill_pf_verdict` / `s4c_pf_account` は行数と拒否の内訳だけを見ており、秒数は判定に使っていない。
> 4b の `promote` 秒数（`drive_window.py` の median）は 1 回の API 呼びの実時間なので、今までどおり
> そのまま比較できる。

## 19. 帰化 done 行の会計（`run/20261224-032246` の Run 12a で割れた `81 / 48`）

`--step5a` 通しの Gate C で、Step 4d の Run 12a（`FNX_DELTA_FROM_CATALOG` 未設定）だけが
`done: 48 of 48 seat(s) hold a graduation's organs, 33 organ(s) already answered from one`
（`s4doff/strata-tp.log:177`）を出し、**held 48 + already 33 = 81** が organ 48 と割れた
（`s4doff_seats` / `s4d_nat_equals_text` FAIL）。Run 12b と 4f の `run/20261224-000726`
（`15 of 48 ... 33 already` = 48）は無傷で、env・引数・資産は完全一致。

- 正体は差分棚ではなく **帰化の会計そのもの**。`st.seated += landed` は境界ごとの **land 回数**で、
  arena が K/V へ席を貸している間に `every_card_holds` が反転した organ が再 land しても加算された
  （`held` 印字 14 → 境界定員 `min(FNX_L2_NATURALIZE_ROWS=16, quota - st.seated)` で 14+16+16+2 = 48 頭打ち）。
- 修正は **organ 単位会計**（`l2_naturalize.hpp:695` の `Tally` / `:719` の `tally(verdict, landed)` と
  `engine.cu:3325`、progress 印字と終了判定は「新しい席を増やしたか」基準 `engine.cu:3337`）。
  done 行の文言・列順は 1 バイトも変えていないので `nat_done_counts` はそのまま読める。
- ランナーの契約 `held + already + no_room == organ 数`（`nat_seat_verdict_4d`）は Step 2b の時点から
  正しく、**実装のほうが壊れていた**。mock へ実測形 `48/33/0/0`（FAIL）と修正後 `15/33/0/0`（PASS）を
  回帰として固定した。詳細と一次証拠は `docs/step5_dynamic_catalog_staging_design.md` §9.4。
