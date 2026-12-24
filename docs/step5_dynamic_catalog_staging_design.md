# Step 5 設計書 — 動的カタログ・ホットリロード と 発火駆動 L5 → L4 ステージング

- 対象ブランチ: `feat/step5-dynamic-catalog-staging`（Step 4f 反映後の現行ソースを一次照合してある）。
- 本設計書で引用する行番号はすべて本ターンの実測（`wc -l` と `grep -n`）にもとづく。
  用語は「バンク」「解決」「フィールド」で統一し、ストレージ bank の漢字直訳や旧来の漢字表記は使わない。
- Step 4a〜4f の as-built は `docs/step4_unified_bank_catalog_design.md`（§1〜§18）に既有。
  ここでは **Step 5 が足すもの**と、**Step 5 が触らないもの**だけを書く。

## 1. 目的と、最終目標（Step 6〜7）との接続

### 1.1 最終目標（変わらない）

ゼロブートで母艦の MoE 骨格だけを積み、プロンプトの発火に応じて L4（SSD）/ L5（HDD）の GGUF から
エキスパートを直接ロードする（母艦と同 GGUF はそのまま、異 GGUF は蒸留してから）。L1 昇格時の量子化は
廃止し、使用後の別推論時・アイドル時間に量子化＋LoRA 化して L4（SSD）へ保管する。次回からは母艦と
同 GGUF 扱いで SSD からネイティブロードする。

### 1.2 Step 5 の責務（そこで止める境界）

| 責務 | Step 5 がやる | やらない（次ステップ） |
|---|---|---|
| 5a 動的カタログ | エンジン無停止で `tier_catalog` マニフェストを再読みし、解決表と差分索引を**原子的に差し替える** | 新しいバンクを作る（6）／発火ルーティングの方針を変える（7） |
| 5b L5 → L4 昇格 | 発火イベント／L5 拒否をきっかけに、裏ワーカーで `.bank128` を L4 へ**コピーして台帳へ編入**する | 量子化・LoRA（差分バンク）生成は Step 2b の帰化経路がすでにやるので、5b は「置き場所を変える」だけ |

- 5a が解決するのは「エンジンが起動した後に台帳が変わる」こと只有一个。4a の解決表は
  `engine/src/split/src/l4_catalog.hpp:163` の `Ledger` が起動時に 1 度組み、以降は
  `engine/src/split/src/engine.cu:196` の `l4_note()` が呼ぶ `Ledger::refresh()`
  （`engine/src/split/src/l4_catalog.hpp:526`）で**同じ表をその場で作り替える**形になっている。
  つまり today、更新は「ロード境界・帰化境界で呼ばれたときだけ」で、しかも**読み手がいる場で
  `rows_` を書き換えている**（§3.2）。Step 5a はそこを世代差し替えにする。
- 5b が解決するのは「hot path が触れない L5 の byte を、hot path の外で L4 へ移す」こと只有一个。
  移動の部品（`.part` → `fsync` → `rename` → 読み直して check value を二度畳む）は desk ツール
  `bank_split promote` として完成している（`engine/src/split/src/bank_split.hpp:861-880`、
  `:965` の `fsync`、`:970` の `rename`。CLI 名は `tools/bank_split_main.cpp:413-426` の usage に
  `promote <src> <dst-dir> [leaf]` として出ている）。5b は**同じ手順をエンジンの中で、アイドル時に、
  quota と帯域制限つきで**やる。

### 1.3 すでに在る足場（新設部品はここへ乗せる）

- 解決表そのもの: `l4_catalog.hpp:163-247`（`cat_` / `rows_` / `delta_` / `counts_`）。
  読み手の口は `answer()`（`:182`）と `delta_answer()`（`:190`）だけで、**どちらもロック-free**
  （境界検査＋配列 index）。`asset_of()`（`:212`/`:198`）は `Catalog` の entry を跨いで index を
  保持する（`:212` のコメントが「refresh をまたいでも index は有効」と約束している）。
- 解決表を使う側: `l4_bank.hpp:564` `bank_open()`（1 bank file = 1 Reader のプール
  `State::banks`、`:233`）、`l4_bank.hpp:953` `fill_slices()`、`l2_pf.cu:2166`/`:2248`（Step 4f の窓）、
  `l2_banks.cu:1714` `price_rows()` と `:1006` `fill_row()`（arena の demote / promote）、
  `l2_naturalize.hpp:245`（帰化が差分索引を読む口）、`delta_fold.hpp:1099`（Prefill の fold が差分索引を読む口）。
- ゲート: `tier_catalog.hpp:106-131` `route_allows()`。L5（`hdd`）は `RouteDecodeHot` と
  `RoutePrefillBatch` の両方で **byte を 1 バイトも読まずに拒否**する。この不変は Step 5 でも動かさない。
- ノブ解決: `bank128.hpp:1093` `resolve_ref()`（`${NAME}` を env から引く）。マニフェストの
  `path_knob` / `idx_knob` はこの形のままなので、**ステージングが新しい NVMe パスを作っても env を
  書き換えない**（5b は `${ZB128_NVME}` の中のファイルを置くだけで、台帳の書き方は不変）。
- 制御口: `engine/src/split/tools/sfnx.cpp:1333` の制御ループ（`L2STATUS` / `L2DEMOTE` / `L2PROMOTE`）。
  「窓と窓のあいだでだけ効く」形がすでに実装済み（同所のコメント）。HTTP 側は
  `terminal/serve/server.py:10194` の route、`server.py:5807` の `l2_demote`、`server.py:1576` の
  `L2DEMOTE ...` 行組み立て。**5a の reload はこの形をそのまま借りる**。
- アイドル窓: `zero_boot.hpp:98` `may_hydrate(quiet, max_rows)`（`sfnx.cpp:1322-1325` で
  `naturalize_seats()` / `zero_hydrate()` を呼ぶのと同じ窓）と `l2_offload.cu:4264` `idle_fill()`。
  5b のワーカーは「窓のあいだで呼ばれる」形に寄せる。

## 2. 不変契約と既定 OFF 原則

### 2.1 新設ノブ（すべて既定 OFF。既定値で 1 バイトも挙動が変わらない）

| ノブ | 既定 | ON の意味 | OFF のとき |
|---|---|---|---|
| `FNX_L4_CATALOG_RELOAD` | 空（OFF） | `l4_note()` 以外の場所（制御口・アイドル窓）でも refresh を許す | refresh は従来どおりの境界のみ。新規 code path は 1 回も呼ばれない |
| `FNX_L4_CATALOG_RELOAD_ALLOW_LIST` | 空（OFF） | reload が **起動 list と違う manifest list** を受理する（5a 実装） | 起動 list 固定。違う list を頼んだ reload は `l4_reload.hpp:100` が両方を引用して拒否し、世代は動かない |
| `FNX_L4_READER_IDLE_TTL_S` | `60` | 参照から外れた Reader の fd を idle プールで保持する秒数（5a 実装 / `l4_bank.hpp:129`） | reload 門が閉じているかぎり監視 thread 自体が 0 本なので、この値も読まれない |
| `FNX_L4_CATALOG_WATCH_S` | `0` | **5a では未実装（計画上のトリガー）**。指定秒ごとに manifest 群の size / mtime を見て自動 reload | 5a のトリガーは `POST /v1/l4/catalog/reload` の 1 本だけ。timer も thread も増えない |
| `FNX_L5_STAGE` | 空（OFF） | 発火駆動の L5 → L4 昇格を裏ワーカーで許す | ジョブ台帳は確保されず、`l4stage:` は 1 行も出ず、platter を 1 バイトも読まない |
| `FNX_L5_STAGE_MIN` | `3` | 同じ行 span（1 asset = 1 key）の拒否が this 回を越えたときだけ昇格要求を出す（5b 実装 / `l4_stage.hpp:107`） | — （`FNX_L5_STAGE` が OFF なら読まれない） |
| `FNX_L5_STAGE_QUOTA_MIB` | `0` | L4 側のステージ領域の上限。0 は「quota なし」。超過は LRU で退避（5b 実装 / `l4_stage.hpp:117`） | 0 のままなら退避も計上だけ |
| `FNX_L5_STAGE_KBPS` | `0` | 昇格ワーカーの read / write 帯域上限（0 = 無制限 / 5b 実装 `l4_stage.hpp:128`、1 MiB 刻みの `throttle()` `:371`） | 無制限でも、1 枚ずつの逐次コピー＋group の間 `kGapMs = 20 ms`（`:194`）で drive を占有しない |
| `FNX_L5_STAGE_FLOOR_MIB` | `512` | **5b 実装で追加**。working drive（`nvme_knob` の dir）が書き込み前に必ず残す空き容量。`statvfs` で測り、割っていたら copy を始める前に拒否（`l4_stage.hpp:139` / `make_room()` `:816`） | — （`FNX_L5_STAGE` が OFF なら `statvfs` 自体を 1 回も呼ばない。Gate C の `--step5b` は `GATEC_S5B_FLOOR_MIB=2048` で回す） |

- 数値ノブの解析は `tier_catalog.hpp` の既存ノブと同じ `static const char*` 規律（関数内 `static`、
  `std::string` を作らない）で読む。Step 1 §5 / Step 3 §10.8 の「`.cu.o` の fatbin を余計に引く」罠を
  再度踏まないこと（`l4_bank.hpp` の door はすべて `static const char*` の比較で閉じている）。

### 2.2 動かさない不変

- **既定 OFF 契約**: `FNX_L4_CATALOG` / `FNX_L4_BANK_FILL` / `FNX_L4_PF_BANK` /
  `FNX_DELTA_FROM_CATALOG` / `FNX_L5_STAGE` / `FNX_L4_CATALOG_RELOAD` が全部 OFF のとき、
  確保 0・open 0・印字 0・既存 GGUF 経路と 1 バイト不変（4a〜4d の契約の延長）。
- **GPU 側**: 新規 pinned 0・mlock 増 0・新規 `cudaStreamCreate` / `cudaEventCreate` 0・CUDA Graph
  非接触。5a/5b は純 CPU・file I/O の仕事だけをする（`l2_pf.cu` の窓のように device 側の order に
  触らない）。
- **カーネル**: `cuobjdump --dump-resource-usage -arch sm_75` が基準 `logs/tmp/s3i_res.txt`
  （7,533 行 / 3,542 シンボル）と**差分 0 行**・ELF `sm_75 34 / sm_120 35 / sm_120a 1` 不変のまま。
  新規カーネル 0（5a/5b は kernel を増やさない）。
- **L5（HDD）絶対拒否**: hot path（decode miss / prefill batch）が platter を読むことは 5a/5b でも
  起きない。昇格は裏側だけで、昇格が済むまで hot path は同じ拒否を同じ列に計上し続ける。
- **会計**: `l4fill:` の 12 列、`l4cat:` / `l4delta:` のフィールド、`rows + gguf == streamed` と
  `reasons == gguf` の 1 対 1 突合（Gate C `s4c_pf_account`）は reload の前後で崩れないこと。
- **CRC**: `.bank128` の行 CRC-64/XZ（`bank128.hpp:148`）と index の seal（`bank128.hpp:778` /
  `:946`）を踏んだ行だけ「read 済み」と数える規律はそのまま。ステージングは**書き込み側でも seal を
  計算し、書き終わったファイルを読み直して二度畳む**（`bank_split.hpp:861-880` と同じ規律）。

## 3. Step 5a — 動的カタログ・ホットリロード

### 3.1 現状（一次照合）

- `l4_note()`（`engine.cu:196`）は (a) `l4bank::arm(&L)`（`:206`）、(b) 未 open なら `L.open(NL, NEXP, ...)`
  ＋ `L.say()` / `L.say_delta()`、(c) 已 open なら `L.refresh(err)`（`:222`）して動いたら印字、という順。
  呼ばれる場所は load 境界・naturalize 境界など「窓と窓のあいだ」に寄っている。
- `Ledger::refresh()`（`l4_catalog.hpp:526`）は `cat_.refresh()`（`tier_catalog.hpp:733`、
  asset ごとに 1 stat で size/mtime を比べる）を呼び、**1 つでも動いた ledger があれば `build()` で
  `rows_` と `delta_` をその場で作り替える**。壊れていたら `-1` を返し、`remember()` で理由を残して
  **直前の表をそのまま前において**いく（`tier_catalog.hpp` の invalidation rule、`:361-3374` の
  per-asset 規則と同型）。
- `build()` は `rows_`（24,576 個の `Answer`）と `delta_`（同数の `DeltaAnswer`、`:116`。`std::string
  digest` を 1 つ持つ）を書き換える。`answer()` は `&rows_[g]` を返すので、**refresh の最中に
  他の thread が pointer を握っていたらその中身が入れ替わる**。Step 4 では「refresh は読み手の少ない
  境界でしか起きない」ことで成立していた。5a はこれを**世代**で解決する。

### 3.2 世代管理（読み手 lock-free を崩さない）

設計（採用案: **epoch + 二重 buffer**。引用 count リストは持たない）:

1. `Ledger` は `rows_` / `delta_` を **不変の `Tables` オブジェクト**（`std::shared_ptr` ではなく
   自作の `Tables*`）として持ち、公開ポインタを `std::atomic<Tables*>` 1 本で出す。
   `answer()` / `delta_answer()` は (a) atomic load で現世代を取り、(b) その中を読むだけで、
   **現世代の object は二度と書かれない**。
2. refresh は新しい `Tables` を組み、`old = exchange(new)` する。**old は即時 delete しない**。
3. 回収は epoch で行う: 「reload 可能な窓」は `l4_note()` が呼ばれる場所＝窓と窓のあいだ
   （`sfnx.cpp:1333` の約束と同じ）に限定されるので、**reload から 1 回の窓経過之后**であれば
   誰も old を握っていない。窓番号（`pass` / `window` counter、engine 側に既有）を
   `Tables::retire_at` に書いておき、**retire 条件を満たした次の reload 時にだけ delete** する
   （2 世代ぶんを残so old の read が走っている間に 2 回 reload しても安全）。
4. `asset_of()` は `Catalog` の entry index を返す（`l4_catalog.hpp:212`）ので、entry 側の
   **再生成は index を壊さない**（`tier_catalog.hpp` が entry を in-place に保つ約束を既に持つ）。
   refresh が entry を delete する場合（ledger ごと消えた）は、`at()` が null を返すので
   `asset_of()` は null になる＝「この行は原本が答える」に倒れる。fail-open ではなく fail-closed
   （読まない）の方で揃う。
5. `Catalog` 側の manifest list（env の `FNX_L4_CATALOG`）は **process 生存中は固定**のまま
   （`l4_catalog.hpp` のコメント「a test that setenvs after the first armed() call would be testing a
   pointer that was already read」）。5a が差し替えるのは**ファイルの中身**で、list 自体ではない。
   list まで換える必要があれば 5a の範囲外（要確認 §6-1）。

### 3.3 `l4bank` の Reader プール・16 bucket・memo との整合

- `l4_bank.hpp` の決定事項は 3 箇所ある: `State::rows`（`Ent` の解決済み payload、`:186`）、
  `State::row_state`（memo の atomic 表、`:232`）、`State::banks`（1 file = 1 Reader のプール、`:233`）。
  ここに **解決表の世代番号**を添える:
  - `Ent` に `gen`（解決したときの解決表世代）を持たせ、`published()` / `memo()`（`:274`）が
    **世代が違います** を無効として扱う（`memo == 1 && ent.gen == current_gen` のときだけ bank と答える）。
  - reload は memo を**消さない**。世代が違えば「まだ誰も聞いていない」のと同じ 0 答えになり、
    次に聞いたとき新しい表で `decide()` が走り直す（`decide()` は `:595` から memo を見る）。
    ただし `row_state` の atomic 配列を世代で割るのは 24,576 byte を 2 本持つことなので、
    **1 本の `atomic<unsigned>` に「世代 tag × 3 状態」を詰める**（tag は 8 bit で足りる。wrap したら
    その場で memo を 0 に戻す＝再決まり直しで、正しさは lost しない）。
  - `banks` の Reader は**新旧世代で共有**してよい（同一 path・同一 content の lease）。ただし
    **reload で path が変わった asset**（昇格後に `${ZB128_NVME}` へ移った）は、旧 Reader が
    旧 path の fd を握ったまま残る。これは「fd が 1 本無駄に残る」だけで、正しさには効かない
    （`Ent` が新しい Reader を指す）。退避・close は §6 の要確認（close する時機を誤ると
    走っている pread を踏む）。
  - bucket（`l4_bank.hpp:210` `Slot`）の `held` は **global_row** なので世代をまたいだ取り違えは
    「行の byte が同じ行番号についている」限り無害。ただし**昇格で同じ行番号の中身が変わる**ことは
    ありえる（L5 原本 → L4 `.bank128` の byte は同じ tensor のはず）。bucket を世代で無効化するのは
    cheap（`held` を `-1` にするだけ、16 回）なので **reload 時に bucket を flush** する。
  - `layer_bank`（`:224`）と `Wide`（層 geometry）は** reload で消す**（新しい表で 1 層 1 回 決まり直す）。
    `note_layer()` は層ごとに 1 回しか走らないのでコストは無視できる。

### 3.4 壊れ manifest・書きかけ `.bank128` に対する fail-closed

- 書き込み側は原子性を持つ: `tier_catalog.hpp:647-651` `write_manifest()` は `book::write_atomic()`
  （`bank128.hpp`）で「1 write + 1 rename」。`.bank128` 側も `bank_split.hpp:970` の rename で
  完成品だけを露出させる。**rename 以前は engine から見え so ない**。
- それでも壊れ（JSON が途中・`.idx` の seal が合わない・payload が recorded size と違う）を引いた場合:
  - `refresh()` は `-1` を返し、**現世代を 1 バイトも壊さない**（`l4_catalog.hpp:528-535` が既にそう。
    5a では「新しい `Tables` を組み上げきったときだけ exchange する」ことで guarantee を強める）。
  - 計上は `Counts.ledgers_refused` / `assets_refused` / `payload_missing` / `payload_stale`
    （`l4_catalog.hpp:128` の `Counts`）に乗り、`l4cat: reload:` の 1 行から読める（§3.6）。
  - **行は元どおり原本 GGUF が答える**。カタログが読めないことは拒否ではなく fallback である、という
    4a の約束（`engine.cu:210-215` の fail-closed 文）を reload でも同じにする。

### 3.5 トリガー経路

1. **HTTP 管理 API**: `POST /v1/l4/catalog/reload`（`server.py:10194` の route block と同じ形）。
   body は無しでもよい（`{}`）。実装は `Service` 側に `l4_catalog_reload(timeout)` を増やし、
   `_exclusive_control()` の下で `L4CATALOG reload` 行を engine へ渡す（`server.py:1576` の
   `l2_demote` と同じ組み立て）。engine 側は `sfnx.cpp:1333` のループに `L4CATALOG` を足し、
   `l4_note("reload")` を呼ぶ。**窓と窓のあいだでだけ効く**（decode worker が走っていても、
   §3.2 の世代で安全）。
2. **任意の更新検知（watcher）**: `FNX_L4_CATALOG_WATCH_S>0` のとき、**既存のアイドル窓**
   （`sfnx.cpp:1322` の `may_hydrate()` が立つ場所、`l2_offload.cu:4264` `idle_fill()` と同じ呼び口）で
   `Catalog::refresh()` の 1 stat/asset を走らせる。thread・timer fd・新規 lock は作らない。
   動いていなければ 0 を返して何もせず、動いていれば §3.2 の世代切替に入り、§3.6 の 1 行を出す。
3. **5b が昇格を終わらせたとき**: 5b は manifest を `write_manifest()` で原子更新したあと、同じ
   アイドル窓で `l4_note("stage")` を呼ぶ（外部 API を待たない）。

### 3.6 観測ログ仕様（機械検証対象）

- `fnx: l4cat: reload: <n> ledger(s) and <a> asset(s) read, <r> of <t> rows answer from a cut bank,
  <o> original(s) carry the rest; swapped in window <w> (+<d> rows, -<d2> rows); refused <l> ledger(s),
  <a2> asset(s); <ms> ms (<k> stat)`
- 既存の `l4cat: load:`（起動時）とは prefix を分ける（`load:` は 1 回だけ、`reload:` は 2 回目以降）。
  Gate C は「`load:` は 1 行、`reload:` は要求回数ぶん、壊れ manifest では `reload:` が
  `swapped` 0 行で refused を出す」を機械照合する。
- 差分索引が変わったときは `l4delta: reload:` を 1 行足す（4d の `say_delta()` と同じ約束:
  扉が閉じていれば 1 行も出さない）。
- reload は**既存の 12 列台帳（`l4fill:`）を 1 文字も動かさない**（§3.3 の memo 消去は計上ではない）。

## 4. Step 5b — 発火駆動の L5 (HDD) → L4 (SSD) 自動ステージング

### 4.1 現状（一次照合）

- hot path は L5 を読まない: `tier_catalog.hpp:106-131`。拒否は `Ledger::route_ok()`
  （`l4_catalog.hpp:250`）を通した行に載り、`l4cat: ... decode refuses N and a prompt batch M`
  （`l4_catalog.hpp:544` の say 文）と `l4fill:` の `archive` 列に現れる。
- 5b の移動部品は desk に在る: `bank_split.hpp:861-880`（`.part` へ 1 pass、`fsync`、`rename`、
  読み直して check value を再度畳む）と `.idx` 生成（`bank128.hpp:1265` 以降、seal は `:778` / `:946`）。
  **platter は消さない**（`:864-866` のコメントが「archive は original を喰わない」と決めている）。
- 解決表への編入は manifest 書き込み 1 回: `tier_catalog.hpp:647`。`row_base` の anchor は
  `bank_split.hpp:380`（`CutIn::row_base`）／`tier_catalog.hpp:277`（`Asset::row_base`）で既に絶対行番号を
  載せられる（`tools/bank_split_main.cpp` の `anchor` 操作）。

### 4.2 発火イベント → 昇格ジョブ

- きっかけは hot path 側が置く「昇格要求」の 1 レコードだけ。置く場所:
  - `l4_bank.hpp` の `decide()` が `WhyArchive` を返したとき（`:642-648`）、
  - `Ledger::route_ok()` が prefill で拒否したとき（`l4_catalog.hpp:250` 経由、`engine.cu:233` の
    `l4_route_ok()`）。
- 要求は `(layer, expert span) / asset path_knob / reason`。ジョブ台帳は **1 レコード 1 key**
  （key は `path_knob + "#" + row_base 単位の span id`）で、同一 key の再要求は `asks` を加えるだけ
  （dup 作成しない）。`FNX_L5_STAGE_MIN` を超えた key だけが待ち行列に入る（既定 3。しきい値の意味は
  「1 回の miss で platter を起こさない」）。
- 優先度: `asks`（hot さ）→ その key の待ち時間 → span が大きい順（1 回の seek で多く運ぶ）。
- 待ち行列の上限は固定（既定 64 レコード）。満ちたら最も `asks` の小さい key を落として計上
  （`l4stage: ... dropped <n>`）。**落としても hot path の挙動は 1 バイトも変わらない**。

### 4.3 バックグラウンド昇格手順（1 ワーカー・1 行逐次）

1. L5 の asset を開き、要求 span の行を **`pread` 1 行ずつ**読む（`expert_fill` の GGUF 解決ではなく
   `l4cat::answer()` の source range を読む。`.bank128` の行は `bank128.hpp:1444` の read_row、
   原本 GGUF は `expert_fill::fill_row()` の形）。
2. L4 へ `.part` に書き、`fsync` → `rename`（`bank_split.hpp:965` / `:970` と同じ順）。
3. `.idx` を書く（seal 付き、`bank128.hpp:1265`）→ **書き終わりのファイルを読み直して CRC-64/XZ を
   二度畳む**（`:861-880` の audit と同じ規律）。合わなければ **昇格失敗**として計上し、
   完成品を露出させない（rename 前に捨てる）。
4. manifest を `write_manifest()`（`tier_catalog.hpp:647`）で原子更新（`path_knob` は `${ZB128_NVME}` のまま、
   `tier_hint` を `nvme` に変え、size / mtime / payload_crc64 を書き換える）。
5. §3.5-3 で `l4_note("stage")` を呼ぶ → §3.2 で解決表が世代差し替え → 次の窓から hot path が
   `.bank128` を答える（4b/4c の経路で）。**エンジン無停止**、**GPU 側は 1 命令も増えない**。
- 読み規律: 1 行ずつ・pinned 0・`cudaMalloc` 0・`cudaStreamCreate` 0。read した page は
  `POSIX_FADV_DONTNEED` で返す（`FNX_ZB_DRAIN` と同じ規律で `VmSwap` を押上げない。4f の
  `cool_run()` の形がそのまま使える）。
- 帯域・並列度: `FNX_L5_STAGE_KBPS` で sleep して出す（既定 0 = 無制限だが 1 行逐次なので cold でも
  単一スレッド帯域 ≒ 185〜200 MiB/s 以下）。**昇格は hot path と同じ NVMe を共有する**ので、
  hot path が走っているあいだ（`may_hydrate()` が立たないあいだ）は走らない。

### 4.4 容量（quota）と LRU 退避

- quota は「5b が L4 へ置いてよい byte 総量」。超過分は**最も長く touch されていない昇格 asset** を
  L4 から消し、manifest を `tier_hint: hdd` の元へ**戻す**（`write_manifest` で原子更新 → §3.2 の reload）。
  戻した行は hot path から見てまた L5 になるので、`route_allows()` が同じ拒否を同じ列に出す
  （＝退避は hot path にとって「元の挙動に戻った」ことであり、新しい失敗ではない）。
- LRU の clock は昇格ワーカーだけが持つ（hot path に timestamp を足さない）。
- 盤の実容量が尽きそう（`statvfs` で既知の floor を割った）ときは**ジョブを積まない**（書けない
  ジョブ待ち行列を持たない）し、走っている昇格は `.part` を捨てて止める。

### 4.5 観測ログ仕様

- `fnx: l4stage: <j> job(s) asked, <g> promoted (<r> row(s), <m> MiB, <ms> ms, crc re-read <g2>),
  <f> refused (crc <c>, disk <d>, cap <p>), <e> evicted (<m2> MiB), <k> platter read(s) <kb> KiB`
- 1 行。ON でなければ 0 行。hot path が platter を 1 バイトも読まないことは
  `l4stage:` の `platter read` 列ではなく **`l4fill:` の `archive` 列が減ること**で Gate C が読む
  （§5.3）。

### 4.6 計画と as-built の差分（実装でこうなった / 詳細は §10）

§4 は設計当時の計画のまま残す（読む人が「なぜこの順なのか」を失わないため）。5b を載せた結果、
計画から動いた点は下の 8 件だけで、いずれも **fail-closed と all-or-nothing を弱めていない**。

| §4 の計画 | as-built | 動かした理由 |
---|---|---|
| ジョブ key = `path_knob + "#" + span id`（§4.2） | key は `(ledger << 32) \| (asset + 1)`（`l4_catalog.hpp:276`）＋ stamp は `crc64_xz(size, mtime_ns, payload_crc64)`（`:282`） | 文字列 key は hot path の拒否 1 回で `std::string` を作ってしまう（Step 1 §5 の fatbin 規律）。stamp が違う = 台帳行が別 asset へ動いた合図なので `kStale` で捨てられる（`l4_stage.hpp:425-427`） |
| 優先度 = `asks` → 待ち時間 → span が大きい順（§4.2） | `pick_ready()`（`:292`）は `asks` 降順 → `first_ms` 昇順。span 順は無い | 同じ `row_base` の hdd asset を 16 枚まで集めて group にするので（`build_group()` `:447-452`）、1 pass で運ぶ枚数は group が決める。span を比べる余地がない |
| `.part` へ書いて rename（§4.3-2） | `<target>.tmp.<pid>.<n>`（`:463-466`） | 別プロセスの昇格・同一 group の複数枚が同じ `.part` で潰れない。破棄は `discard_group()`（`:634`）が group の全 `.tmp` を消す |
| L5 asset を要求 span の行だけ 1 行ずつ `pread`（§4.3-1） | **バンク 1 枚ぶんを 1 MiB 逐次**（`kChunk` `:192` / `copy_member()` `:503-560`） | 昇格の単位は asset（＝ `.bank128` 1 枚）。行単位では要求のたびに同一 bank を起こすことになり、platter の seek がむしろ増える。CRC も同じ 1 pass で畳む |
| `.idx` を seal 付きで書き、読み直して audit（§4.3-3） | 同じ。加えて **index の `tier_hint` を `nvme` へ書き換えて** から `write_idx` → `load_idx` → `verify_bank` → `tier::check_asset`（`:581-628`） | `tier_catalog.hpp:675` が「index が `hdd` を答えるのに台帳が `nvme` を答える pair」を拒否する。書き換えないと次の世代が昇格した asset を落とす（変異チェック `m_idx_tier_stale` / §10.8） |
| `l4_note("stage")` を呼ぶ（§4.3-5） | 関数ポインタ 1 本（`bind_republish()` `:899` / `republish()` `:903`）。`l4_stage.hpp` は `l4_reload.hpp` を **include しない** | §8 と同じ依存方向（`l4_reload.hpp` は `l4_bank.hpp` を読むので、逆方向を結ぶと循環）。両方を知っているのは `tools/sfnx.cpp:1644-1646` |
| hot path が走っているあいだ（`may_hydrate()` が立たないあいだ）は昇格しない（§4.3 末尾） | **未実装**。代償として group 間 `kGapMs = 20 ms`（`:194`）、1 pass 4 slice まで（`run_pending()` `:1145`）、空ぶら polls は `kPollMs = 100 ms`（`:193`）、`FNX_L5_STAGE_KBPS` で sleep（`throttle()` `:371`） | `may_hydrate()` は窓側の話で、昇格ワーカーから窓の位相を読む口を 5b は持たない。実機 Gate C の `s5b_vmswap` / `s4c_prompt_ms` をもって干渉の上限を見る（Step 5c で位相ゲートを入れる余地 / §10.10） |
| 退避は manifest を `tier_hint: hdd` へ戻すだけ（§4.4） | 同じ。加えて working drive の payload と `.idx` を `unlink`（`apply_evictions()` `:850-860`） | manifest だけ戻すと NVMe の容量が返らない。`unlink` 済みの fd は Step 5a の §6-3（`refs == 0` で即 `close()`）そのままに載る |

読み規律（pinned 0・`cudaMalloc` 0・`cudaStreamCreate` 0）と「platter 原本を消さない」は計画どおり実装した。
`POSIX_FADV_DONTNEED` による drain は 5b では入れていない（§10.10 の残課題）。

## 5. Gate A / Gate B / Gate C の検証計画

### 5.1 Gate A（CPU 単体・GPU 非接触）

| ケース | 何を確かめるか | 置き場所（予定） |
|---|---|---|
| 並列 read 中の連続 reload | 8 スレッドが `fill_slices()` を読む横で 20 回 reload しても、1 行も 1 バイトも壊れず、`rows + gguf` が pass ごと同じ | `tools/l4_catalog_reload_test.cpp` |
| 破れ manifest | 書きかけ JSON / seal 不一致 `.idx` / size 違い payload で `refresh()` が -1、**現世代の答えが reload 前と 1 バイト一致**、refused 列が動く | 同上 |
| reload 後の door | reload で path が変わった asset を次の窓で bank から読み、bucket flush が旧 byte を答えないこと | 同上 |
| 昇格の模擬（L5 → L4） | `.part` → `fsync` → `rename` → 読み直し audit まで通った資産だけを manifest が指す。audit 失敗では manifest が 1 バイトも変わらない | `tools/l5_stage_test.cpp` |
| LRU / quota | 退避後は同じ行が `archive` 拒否に戻る（fail-closed）。hot path は platter を読まない | 同上 |
| OFF 契約 | 新ノブが全部 OFF では `reload:` / `stage:` が 0 行、ジョブ台帳も epoch counter も確保されない | 同上 |
| 4f の回帰 | Step 4f の窓（`row_slices_one_ask`）と advise span（`advise_runs`）が reload と同居しても壊れない | `tools/l4_bank_fill_test.cpp` |

### 5.2 Gate B（カーネル差分 0）

- `build_rc=0`・警告 0・`cuobjdump --dump-resource-usage -arch sm_75` が `logs/tmp/s3i_res.txt` と
  **差分 0 行**・ELF `sm_75 34 / sm_120 35 / sm_120a 1` 不変（4f までと同じ基準）。
- `memlock_test` が existing のまま通ること（pinned / mlock 増 0）。新規 `cudaStreamCreate` / event 増 0 は
  `l2_pf.cu` 側の event 生成箇所が変わっていないことで担保する（レビュー＋ `grep`）。

### 5.3 Gate C（実機・`run_gatec_step1.sh --step5a` / `--step5b`）

- `--step5a`: Run 13a（reload なし）→ Run 13b（`bank_split` で作って載せた別 manifest へ
  `POST /v1/l4/catalog/reload` を 3 回）で、`l4cat: reload:` 3 行・`load:` 1 行・reload 後の
  「cut bank から答える行」数の変化・reload 前後の `det_sanity` 一致・`8010 /health=200`・`Xid 0`・
  `VmSwap` 非増を機械判定。破れ manifest（途中 JSON）を 1 回混ぜ、**エンジンが 1 行も fallback を
  言い換えない**（表がそのまま残る）ことを見る。
- `--step5b`: Run 14a（`FNX_L5_STAGE=0`）→ Run 14b（`=1`）で、L5 配置の 2 バンク分を発火させて
  `l4stage: ... promoted` 1 行 → その後の pass で `l4fill: promote:` / `l4fill: prefill:` の
  `archive` 列が減り `.bank128` の `rows` が増えること（＝ hot path が platter を読まずに bank を
  読むようになった）を機械判定。quota 超過時は `evicted` が出て、その行が `archive` へ戻ることを見る。
- 共通: 出荷バイナリ `engine/strata-split-2-sm75`（この計画時点は `7eb606540e4b51cf0e62c7dc9229582f`、
  現在は hotfix 適用後の **`443db65350dbde071a851c9350f419be`** / §10.9）非接触、
  stage へ上げた新ビルドの MD5 一致、`xmoe_rw` 非接触。

## 6. 確定した 5 点（2026-12-24 の承認で仕様確定 / 5a はこのとおり実装した）

1. **`FNX_L4_CATALOG` の list は換えない（既定）**: reload が読むのは **起動時と同じ list** で、
   変わるのはその **中身**だけ。別の list を渡せるようにするのは
   `FNX_L4_CATALOG_RELOAD_ALLOW_LIST=1`（既定 OFF）を付けた Run だけ。実装は
   `l4_reload.hpp:100` が要求 list と `l4cat::knob()` を `strcmp` して、違う場合は両方を引用した
   1 行で拒否する（`l4_catalog.hpp:614` / `:628` が同じ `static const char*` 規律で読む）。
   list 変更を既定で許さないと決めた理由は、`l4_catalog.hpp::knob()` がすでに
   「`FNX_L4_CATALOG` が唯一の入口」を守っており、env を触らず list だけ換われると
   Gate C の期待値（15 フィールド / 12 フィールド）が Run の途中で意味を失ってしまうこと。不正パス・破損は
   どちらの門でも fail-closed（下の 3 点と同じ）。
2. **epoch 回収は世代ごとの atomic in-flight 参照カウント（RAII ガード）**: 2 世代固定も
   「窓番号 + 1 pass 経過」も**不採用**。`Snapshot` は `std::atomic<int> refs`
   （`l4_catalog.hpp:640`）を持ち、読み手は `hold()`（`:664`）で +1 した pointer を snapshot ごと
   抱える。差し替え側は `publish()`（`:705`）で `current_slot()`（`:646`）を 1 度
   `exchange` するだけ。回収は `refs` を CAS で 0 から -1 へ倒せた者だけが取りに行く（`:674`）ので、
   回収と read の間に新しい参照が滑り込む隙がない。`reclaim()`（`:732`）が本当に delete し、
   `pending()`（`:752`）が「まだ参照されている世代数」を印字列へ出す。
   画像 draw が 10 分走っても old を踏まない（§6-2 の元懸案は window 数ではなく参照で解ける）。
3. **Reader の fd close 時機**:
   - リロード前後で `(path, dev, ino, size, mtime)` が一致する asset は **fd を閉じずに新世代へ
     引き継ぐ**（`pread` は offset 指定なので、走っている読み取りをそのまま並列で続けられる）。
     引き継いだ本数は `l4cat: reload:` の `leases carried` 列に出る。
   - 参照から外れた旧 Reader は、`dev/ino` が差し替え済み・または `unlink` 済みなら
     **`refs == 0` になった時点で即 `close()`**（NVMe 容量解放を妨げない）。
   - 実体がディスクへ残っている場合だけ idle プールで保持し、既定 **60 秒**
     （`FNX_L4_READER_IDLE_TTL_S` / `l4_bank.hpp:129`）で監視 thread が確実に閉じる。
     再ヒットすれば即再利用（Gate A case 7）。
   - **reload 門が閉じている Run は監視 thread を 1 本も起こさない**（`l4_bank.hpp:1490` は
     `reload_armed()` の内側でしか呼ばれず、`start_watchdog` を呼ぶまで thread object も
     生成されない）。終了時は `std::atexit` で join する（順序の罠は §8.4）。
4. **manifest の read-modify-write**: 同一 manifest への書き手同士は `<manifest>.lock`
   （`flock(LOCK_EX)`）で直列化し、ロック内で最新を read してマージし、`.tmp.<pid>.<tid>` へ
   書いて `fsync` → 原子的 `rename` → 親 directory を `fsync`。読み手はロック不要
   （rename 済みの inode だけを見る）。将来のマルチ蒸留（Step 6/7）に備え、複数のワーカーが
   独立した shard / drop-in manifest へ書き、読む側が list ぶん read して 1 つの解決表へ
   統合する形を前提にする。**5a で実装したのは読み手側だけ**（`Ledger::open_list()` が list を
   順番に read して 1 つの `Ledger` にまとめる / 破損 asset は §3.4 のとおり asset 単位で降りる）。
   書き手（`bank_split anchor` / 5b の昇格）の lock + rename は §4.3 の順序で Step 5b 側に実装する。
5. **Step 5b の昇格粒度は `StageGroup`（1〜N 枚の all-or-nothing）**: 基本は 1 バンク
   （`.bank128` 1 枚）だが、1 エキスパートが 128 MiB を越えるケースがあるため、論理昇格単位を
   **`StageGroup`（1〜N 枚のバンク集合）** とし、quota 予約・copy・CRC 検証・manifest 公開・
   LRU 退避を N 枚一括の all-or-nothing で扱う。**設計確定 / 実装は Step 5b**（5a は触らない）。

## 7. Step 6 / 7 への引き継ぎ境界

- **Step 6（使用後・アイドル時間の非同期量子化＆LoRA 結晶化）**: 推論で使った行を、別推論時・
  アイドル窓で量子化＋LoRA（差分バンク）化し、L4 へ置く。5b が作った「昇格ワーカーの窓」「manifest
  原子更新」「reload で hot path が次窓から読む」の 3 点の上に載る。**L1 昇格時量子化を廃止**する
  判断（昇格席は生 byte で置く）は Step 6 で決める（5a/5b は席の作り方を変えない）。
- **Step 7（異 GGUF 発火ルーティング＋蒸留パイプライン統合）**: 発火した行が母艦と同 GGUF なら
  ネイティブロード、異 GGUF なら蒸留してからロード、L5 → L4 の自動ステージングのしきい値
  （threshold=3 等）とクラスター一括読込の切り替え。5a の解決表世代差し替えが「新しい asset が
  走りでも止まらず編入される」唯一の土台になる。
- dense image core（SDXL 級 UNet の段階量子化と部分 MoE 化）は Step 5 の範囲外（未着手のまま）。

## 8. Step 5a as-built（2026-12-24 実装 / 載せた場所と、そこで決めた規則）

### 8.1 変更面（エンジン本線は 4 ファイル + 制御口 1 ファイル）

| ファイル | 追加 | 何をしたか |
|---|---|---|
| `engine/src/split/src/l4_reload.hpp` | 新設 222 行 | 1 回の reload を組み立てる場所（`Report` / `say()` / `run()` / `fields()`）。世代機構そのものではなく、`open_list()` → `publish()` → `adopt()` → `sweep()` の順序だけを持つ |
| `engine/src/split/src/l4_catalog.hpp` | +218 行 | `Snapshot`（`:636`）・`refs`（`:640`）・`current_slot()`（`:646`）・`hold()/drop()`（`:664` / `:679`）・`publish()`（`:705`）・`reclaim()`（`:732`）・`pending()`（`:752`）・`Guard`（`:760`）・門 2 本（`:614` / `:628`） |
| `engine/src/split/src/l4_bank.hpp` | +463 行 | `ledger_slot()` を atomic pointer 化（`:367`）、scratch の `table_epoch()`（`:378`）と `Slot::held_epoch`（`:325`）、`adopt()`（`:1319-1419`）、`sweep()`（`:1421-1461`）、監視 thread（`:1463-1512`）、idle TTL（`:129`） |
| `engine/src/split/src/bank128.hpp` | +6 行 | 読み取り側の `Reader` を世代から引ける形へ開けた（呼び出し側は変えていない） |
| `engine/src/split/tools/sfnx.cpp` | +40 行 | 制御口 `L4RELOAD [manifests=..]`（`:1396-1410`）と INFO の `l4_reload=1`（`:1616-1618`） |
| `terminal/serve/server.py` | +143 行 | `POST /v1/l4/catalog/reload`（`:10295`）・`Service.l4_catalog_reload()`（`:5858`）・engine が見る INFO 検査（`:5852`）・FIFO 側の side queue（`:829`）client（`:1619` / `:1634`） |
| `tools/l4_catalog_reload_test.cpp` | 新設 982 行 | Gate A の 10 case（次項） |
| `terminal/serve/test_l4_catalog_reload.py` | 新設 259 行 | HTTP 口 17 test（409 / 400 / 503 / 200・timeout_s / manifests 型検査） |

`engine/src/split/CMakeLists.txt:240` に `l4_catalog_reload_test` を追加。ビルド成果物は
`build_sm75/src/split/strata-split-2` の MD5 が `e50a960c4c93ee59192bc292c165deb8`、
出荷 `engine/strata-split-2-sm75` は `443db65350dbde071a851c9350f419be` のまま（非接触）。

### 8.2 世代の入れ替え方（読み手 lock-free を崩さない 1 手）

`current_slot()` は `std::atomic<const Snapshot*>` 1 本（`l4_catalog.hpp:646`）。読み手は

1. `current_slot().load(acquire)`（`:688`）→ `hold()`（`:664`）で `refs` を +1
2. **もう一度 load して同じ pointer か確かめる**（`:691`）。違った場合は drop してやり直す

という 2 段取りで、`exchange` の瞬間に古い表を掴んだまま新しい表の lease へ行くことを防いでいる。
`publish()`（`:705`）は新しい `Snapshot` を作って `exchange` するだけで、古い表を一切触らない。
差し替えた側は `retire()` → `sweep()`（`l4_bank.hpp:1429`）で、`refs` が 0 の世代だけを
CAS（`:674`）で -1 にして `reclaim()`（`:732`）が delete する。まだ踏んでいる世代の数は
`pending()`（`:752`）が出てくる `still pinned` 列で機械検証する。

### 8.3 scratch と memo を世代と整合させた（5a で実際に踏んだ穴）

`l4bank` の fill は決策を memo へ 1 行こぼし、scratch line には「どの席表の byte が入っているか」を
覚えていないと、**新しい表の下に古い表の byte が残り続ける**。そこで：

- `detail::table_epoch()`（`l4_bank.hpp:378`）を 1 本の atomic にし、`adopt()` が世代を差し替えるとき
  `fetch_add` する（`:1355`）。
- scratch line は `held`（世代）だけでなく `held_epoch`（`:325`）も持つ。fill は決策の前に epoch を
  読み（`:1135`）、byte を載せる行を再利用するか決める条件を `held != g || held_epoch != epoch`
  （`:1226`）に広げ、載せ終えたとき epoch も刻む（`:1243`）。
- `adopt()` は先に memo を落としてから `ledger_slot()`（`:367` / 格納は `:1413`）を差し替える。
  旧 `held = -1` の総なめは `slot->mu` と `s.mu` の取得順が fill 側と逆転するので**やめた**
  （§8.5 の TSan が 0 件である根拠）。
- `ledger_slot()` を素 pointer から atomic pointer へ変えたのは、reload が書き込む場所と
  ロックフリーの読み（`:772` / `:1041`）が同じ語になったからだ。書き手は boot の
  `use_ledger()`（`:592`）と `adopt()`（`:1413`）の 2 箇所だけで、読み手は release/acquire で読む。

### 8.4 終了時の thread 順序（`std::terminate` になった 1 件）

`start_watchdog()`（`l4_bank.hpp:1490`）は **静的 thread object を参照してから** `atexit` を
hook する（`:1495-1500`）。逆順にすると、hook 内の `stop_watchdog()` がまだ構築されていない
静的 object を参照して `std::terminate` になる（ASan 実行で実際に 1 本出た）。
`atexit` handler は静的破棄より先に走る、という規則に合わせた形。

### 8.5 拒否の形（fail-closed / 世代は 1 バイトも動かない）

| 条件 | 動き | 印字列のどこに出るか |
|---|---|---|
| `FNX_L4_CATALOG` 未設定 | `run()` が `attempted = false` で戻る。**印字 0 行**・何も開かない（`l4_reload.hpp:93`） | 印字そのものが無い |
| list を換える要求（ALLOW_LIST OFF） | 拒否。要求 list と起動 list を両方引用（`:100`） | `ok=0 gen N -> N ... asked for [...] / started with [...]` |
| manifest が読めない／JSON が途中で切れている | `open_list()` が false、または `ledgers_refused > 0`（`:118` / `:141`）で全体を拒否 | `ok=0 ... refused 1 ledger(s) ... the table before answered 512 row(s)` |
| 書きかけ `.bank128` / size が動いた | **asset 単位**で降ろす（行は模型の GGUF のまま） | `payload missing N / payload stale N（M stat）` |
| list に 1 枚も読める台帳が無い | 拒否（`:148`） | `the list named no ledger this engine could open` |

どの拒否でも `r.gen = r.from_gen`（`:108` / `:122` / `:145` / `:153`）で印字するので、
「走っていた世代のまま、1 バイトも動いていない」ことが 1 行から読める。

### 8.6 観測 1 行と HTTP 口

```
fnx: l4cat: reload: ok=1 gen 0 -> 1 in 41 ms: 1 ledger(s) and 11 asset(s) read, 512 of 24576 row(s) answer
  from a cut bank (512 at their recorded size), 24064 original(s) carry the rest; leases carried 11, opened 0,
  retired 0, closed 0, deferred 0; memo reset 512 row(s); generations freed 1, still pinned 0; refused 0
  ledger(s), 0 asset(s), 0 payload missing, 0 payload stale (11 stat); the table before answered 512 row(s)
```

- engine 側の制御口は `L4RELOAD [manifests=..]`（`sfnx.cpp:1405`）。成功は `L4RELOAD ok=1` +
  `l4reload::fields()`（`l4_reload.hpp:194`）、**試みて拒否した場合も `L4RELOAD ok=0` + 同じ fields +
  `why=<文>`**（`:1415`）。`ERR L4RELOAD: <文>` は試みてすらいない場合（`FNX_L4_CATALOG` 未設定など門が
  閉じている場合 = `attempted == false`）だけ（`:1410`）で、server 側はそれを 400 にする。
  `ok=0` の返事は `server.py:10320` の枝で **503 + fields そのまま**になる（§9.3）。
- INFO 線には門が開いている Run だけ ` l4_reload=1`（`sfnx.cpp:1618`）。server 側はこれを見て
  門が閉じている Run への POST を 400 にする（`server.py:5852`）ので、**OFF の Run は
  入口そのものが閉じている**ことが HTTP 側からも読める。
- `POST /v1/l4/catalog/reload`（`server.py:10295`）は `manifests`（文字列 / `:` 区切り）と
  `timeout_s` を受理し、FIFO を取ってから engine へ渡す。合図 4 本は 409 / 503 / 400 / 503、
  成功は fields をそのまま flatten した 200。`/v1/l2/status` の key 集合は 1 つも増やしていない。

### 8.7 Gate A / Gate B / ランナー（2026-12-24 実測 / GPU 非接触）

- **Gate A C++**: `cpp_tests=46 pass=45 fail=1 build_diag_total=0`（`logs/tmp/s5a_gateA_cpp.txt`）。
  fail は `card_check_test` 1 本だけ（GPU 要りの既知）。`l4_catalog_reload_test` は 10 case 全 ok
  （`logs/tmp/s5a_run6.txt`）: threads read while reloading（8t fill 中の連続 reload）/
  half a manifest stays out / list を変えられない / list を変えられる / platter は閉じたまま /
  leases carry and close（TTL と unlink）/ different asset set / OFF の Run は何もしない /
  recut reads again（epoch 判定）。**変異チェック**: epoch 判定（`:1226`）を外すと
  `recut_reads_again` が 6 FAIL（`logs/tmp/s5a_run*.txt`）。
- **ASan + UBSan / TSan**: `logs/tmp/s5a_all_asan.txt`（error 0・`std::terminate` 0）、
  `logs/tmp/s5a_tsan_*.txt`（warning 0）。case 8（OFF 無影響）は fork harness の env 継承で 1 度
  失敗し、`L4RL_ONE` で 1 case ずつ走る形へ直して確定させた。
- **Gate A Python**: 10 suite 全 rc=0（`logs/tmp/s5a_gateA_py.txt` / serve 側の
  `test_l4_catalog_reload` を含む）。
- **Gate B**: `build_rc=0`・警告 0・`cuobjdump --dump-resource-usage -arch sm_75` が
  `logs/tmp/s3i_res.txt`（7,533 行 / 3,542 シンボル）と**差分 0 行**（追加 0 / 変更 0 / 削除 0）、
  ELF `sm_75 34 / sm_120 35 / sm_120a 1` 不変。新ビルド
  `e50a960c4c93ee59192bc292c165deb8`（`logs/tmp/s5a_gateB.txt`）。
- **ランナー**: `run_gatec_step1.sh` へ `--step5a`（4a+4b+4c+4d+Run 13a/13b）を追加し、
  `SHIP_MD5` を新出荷 `443db65350dbde071a851c9350f419be`、`STAGE_MD5` を上の 5a ビルドへ同期
  （4a/4b/4c/4d も同じ stage symlink を読む）。`bash -n` RC=0、`--step4a` / `--step4b` /
  `--step4c` / `--step4d` / `--step5a` の `--dry-run` が **WARN 0 / FAIL 0**
  （4a〜4c PASS 20 / 4d・5a PASS 28）。`mock/mock_check.sh` は **RC=0 / 74 関数 / 判定向き
  277 件すべて一致**で、13 系の実印字同型 3 行と HTTP 本文 5 種（ok / 切れた manifest /
  payload 欠落 / fd を開き直した / 世代が飛んだ）を回帰に固定した。

### 8.8 実機で確認すること（次ターン）と要確認

- 実行: `FNX_L4_CATALOG=... bash logs/tmp/gatec_step1/run_gatec_step1.sh --step5a`
  （Run 13a = RELOAD 未設定、Run 13b = `FNX_L4_CATALOG_RELOAD=1` + 同一 list POST →
  壊れ manifest POST → 復元 POST、greedy は reload の前後で比較）。
- 期待: 13a は `fnx: l4cat: reload:` **0 行**・POST **400**。13b は前置きの 2 枚 promote で開いた
  lease が `gen 0 -> 1` でそのまま `carried` され（クリーン台帳でも 11 ではなく **開いた枚数だけ**）・
  `opened 0`・
  壊れ manifest で **503 / refused_ledgers 1 / gen は据わったまま**・復元 POST の
  `from_gen` が拒否前と同一・印字 3 行・greedy 一致・`banks_active == banks_total`・
  `VmSwap` 非増・`Xid 0`・`8010 /health=200`。
- ~~**要確認 1**: `carried` が台帳の asset 数より少ない Run では `opened` が 0 でなくなる~~ →
  **解決（§9.2）**: reload は 1 本も開かないので `opened` はどの Run でも 0。asset 数との差は
  `deferred`（まだ 1 行も読んでいない payload 数。platter asset もここへ数える）に出る。
- **要確認 2**: `memo reset` 列は 5a の実装が reload ごとに memo を落とす回数。実機で
  `l2_pf` の pass が reload と同じ窓に重なったとき、この分だけ再決策が走る（解は変わらない）。

## 9. 実機 Gate C 初走行（`run/20261224-032246`）で割れた 2 点と、その根治（2026-12-24）

### 9.1 実測の確定値

- 完走: **PASS 112 / WARN 22 / FAIL 4**（`--step5a` 通し = Run 9〜11・Run 12a/12b・Run 13a/13b）。
  `Xid 0`・`8010 /health=200`・出荷バイナリ `443db65350dbde071a851c9350f419be` 無傷。
- 4a / 4b / 4c / 4d は FAIL 0 で継続 PASS。4d の解（棚 3 tag の 18 フィールド一致・`travels < plain`・
  greedy 一致）は壊れていない。
- FAIL 4 件の原因は 2 つ:

  | FAIL | 一次証拠 | 原因 |
  |---|---|---|
  | `s5a_reload_ok` / `s5a_reload_fds` | `run/20261224-032246/s5aon/strata-tp.log:163` | §9.2（reload が 11 枚をまとめて開いた） |
  | `s4doff_seats` / `s4d_nat_equals_text` | `run/20261224-032246/s4doff/strata-tp.log:176-177` | §9.4（帰化 done 行がコピー回数を足していた） |

- WARN のうち `s5a_vmswap`（VmSwap **7,509,424 kB -> 8,200,548 kB = +691,124 kB**）は §9.2 の open と同じ原因。

### 9.2 原因 A — `adopt()` が reload で 11 枚をまとめて開いていた（boot の遅延 open が壊れていた）

一次証拠:

- `s5aon/strata-tp.log:163`（1 発目の POST）: `ok=1 gen 0 -> 1 in 27 ms ... leases **carried 0, opened 11**,
  retired 0, closed 0, would-not-open 1`。
- 同じログに `l4fill:` 印字が **0 本** = l4bank はこの POST まで 1 行も bank 読みしておらず、lease は 0 本。
  `carried 0` は嘘ではなく、**そもそも開いている fd が無かった**。
- `s5aon/strata-tp.log:166`（3 発目）: `ok=1 gen 1 -> 2 in 2 ms ... carried 11, opened 0, retired 1`。
  2 発目以降が通っているので、`(path, dev, ino, size, mtime)` 一致で carry する引き継ぎ側は最初から正しい。
- POST のあいだに VmSwap が +691,124 kB 増えた。11 枚の descriptor・行表・そのうしろの page cache を
  「行が要求するかもしれない」というだけで払っていた。

`l4_bank.hpp` の `adopt()`（修正前 `:1400-1411`）が `named_payloads()` を 1 本ずつ `bank_open()` していた。
**boot は遅延 open**（`fill_row()` / `fill_pf_row()` / `refill_card()` が最初の要求で `bank_open()` を呼ぶ）
なので、reload だけ eager に開くのが非対称だった。

修正（`l4_bank.hpp:1399-1417`）:

- `adopt()` は **open 済みの lease を carry するだけで 1 本も開かない**。未 open の named payload は
  `AdoptNote::deferred`（`:1326`）に数えて閉じたまま置く。要求が来た時点で boot と同じ
  `bank_open()`（`:703`）が開く。
- 「bank が開かないのか」を reload のその場で答える必要は無い。台帳は 1 手前（`open_list()`）で `stat` を
  済ませており、payload 欠落 / size 変更は `payload missing` / `payload stale` として新しい表から既に
  降りている。その行は model の GGUF のまま動く（boot と同一の fail-closed）。
- 列名を `would-not-open` → **`deferred`** へ（印字は `l4_reload.hpp:74`、HTTP の `deferred=` は `:210`）。
  **platter tier の payload は hot path で開かない規則なのでこの列に含まれる** = この列は
  「新しい表が名乗っているが、この run がまだ 1 行も読んでいない payload 数」であり
  「あとで開ける枚数」ではない。
- **契約**: reload の `opened` は常に 0。Gate C の Run 13b は POST の前に実 bank 読みを 1 本挟む
  （`room_run s5aprobe2` = 2 枚 demote → `promote(mode=restore)`、Step 4b の 2 枚プローブと同型）ことで、
  **実稼働中に開いた fd が `gen 0 -> 1` でそのまま引き継がれること**（`carried >= 1` / `opened 0`）を見る。
  ただし **この前提が成立するのは demote が clean drop になったときだけ**なので、Run 13a / 13b の boot env へ
  `FNX_L2_DEMOTE_RAM_FLOOR_MIB`（Run 10a / 10b と同じ算出）が要る。無いと demote は Host RAM コピー付きで
  降り、promote は RAM から戻すので l4bank は 1 行も読まない（`run/20261224-073720` がちょうどそれで、
  §9.6 に実測と根治を載せた）。
  VmSwap の基準もこの読みの直後に撮り直す（読み自身の page / swap を reload の会計に混ぜない）。
  `s5a_reload_verdict` / `s5a_reload_fds` は最初から `opened 0` を要求していたので、
  **期待が正しくて実装が壊れていた**側の FAIL だった。

### 9.3 原因 A の副次 — 拒否が 400 に潰れて fields が消えていた（`gen -1 -> -1` 表示）

- `run/20261224-032246/s5a_post2.json`（書きかけ manifest への POST）は
  `400 {"error":{"type":"invalid_request_error","message":"L4RELOAD: refused 1 ledger(s): ..."}}` で
  **fields を 1 列も含まない**。そのため runner は `gen -1 -> -1` と読んだ。エンジンログは同じ拒否を
  `s5aon/strata-tp.log:164` に `ok=0 gen 1 -> 1 ... refused 1 ledger(s)` と出しており、
  「世代が 1 バイトも動いていない」証明が HTTP 側から読めない状態だった。
- 一次原因は `sfnx.cpp` が拒否も `ERR L4RELOAD: <文>` に潰していたこと。server 側は `ERR` を例外化して
  400（`ValueError` 枝）へ流すので fields が 1 列も残らない。
- 修正（`sfnx.cpp:1405-1416`）: `attempted == false`（`FNX_L4_CATALOG` 未設定など門が閉じている場合）だけ
  `ERR L4RELOAD:` のまま **400**。試みて拒否した場合は `L4RELOAD ok=0` + `l4reload::fields()`（`:194`）+
  `why=<文>` を返し、server は `out["ok"]` が偽のときに 503 へ fields をそのまま載せる
  （`server.py:10320`）。**`server.py` は 1 文字も変えていない**。
- 仕様として確定: **400 = 入口が閉じている（fields 無し）/ 503 = engine が読んで拒否した（fields 有り）**。
  `s5a_refused_verdict` に `DOOR` 引数を足し、門の開いた Run（13b）で 400 が返れば FAIL
  （mock の `s5a_refused_door_open_400`）。

### 9.4 原因 B — 帰化の done 行が「コピーした回数」を足していた（`48 + 33 = 81` / organ 48）

一次証拠:

- `run/20261224-032246/s4doff/strata-tp.log:176-177`:
  `naturalize: 14 of 48 seat(s) hold a graduation's organs` →
  `done: **48 of 48** seat(s) hold a graduation's organs, **33 organ(s) already answered** from one,
  0 no card can hold, 0 refused by this build`。held 48 + already 33 = **81** を organ 48 で出している。
- 4f の `run/20261224-000726/s4doff/strata-tp.log:176-177` は `15 of 48` →
  `done: 15 of 48 ..., 33 already`（= 15 + 33 = 48 で成立）。Run 12b（`FNX_DELTA_FROM_CATALOG=1`）は
  どちらの Run でも無傷。**env と引数は `run.json` 比較で完全一致**で、差分は naturalize の印字だけ。
- `st.seated += landed` は**境界ごとの land 回数の総和**だった。境界定員が
  `std::min(tick_rows, quota - st.seated)`（`engine.cu:3078`、`tick_rows` は
  `FNX_L2_NATURALIZE_ROWS` の既定 16 / `engine.cu:1888-1891`）を同じカウンタから取るので、
  14 席のあと **14 + 16 + 16 + 2 = 48** で頭打ち（ログの 48 と完全一致）。arena が K/V へ席を貸している間
  `l2_naturalize.hpp` の `every_card_holds`（`slot_of >= 0`）が反転し、同じ organ が席を戻されて再 land
  していた。
- つまり **ビルド時間差で顕在化した潜在バグ**であり、catalog 差分棚の解そのものは壊れていない
  （`s4d_catalog_equals_text` と greedy 比較は FAIL していない）。

修正（会計を organ 単位へ）:

- `l2_naturalize.hpp:695` に `struct Tally{seated, answered, noroom, refused; whole()}`、`:703` に `fold()`
  （engine がインラインで持っていた verdict 更新）、`:719` に `tally(verdict, landed)`。`landed` は
  ledger 行ごとの flag で、**organ 単位のコピー重複を除外**する要になる。
- `engine.cu`: `NatState::landed_once`（`:1845`）を arm 時に `assign`（`:2405`）、apply で初回 land を
  マーク（`:3286-3288`）、`st.seated = fnx::nat::tally(...).seated`（`:3325`）、done 行は
  `tl.seated / tl.answered / tl.noroom / tl.refused`（`:3341`）。`already answers` の 16 行印字は
  fold の**前**の verdict を読む別ループへ移した（fold 後だと `held` が verdict に吸収されて消える）。
- progress 印字と `no_progress`（3 境界で終了判定）は **fresh**（この境界が新しい席を増やしたか）基準
  （`:3337`）。コピーを数えていた間は、席が arena と行ったり来たりする Run が永久に起き続き、
  自分の重複で境界定員を削っていた。
- ランナーは `nat_seat_verdict_4d`（`run_gatec_step1.sh:1932-1948`）で
  **`held + already + no_room == organ 数`** をすでに要求していたので、**runner 無変更で 12a を捕まえた**。
  mock には実測の形 `48 / 33 / 0 / 0`（FAIL）と修正後の形 `15 / 33 / 0 / 0`（PASS）を回帰に固定した
  （`s4d_seats_repeat_landed` / `s4d_seats_counted_once`）。

### 9.5 Gate A / Gate B / ランナー（§9.2〜§9.4 の修正後 / 2026-12-24 実測 / GPU 非接触）

- **Gate A C++**: `cpp_tests=46 pass=45 fail=1 build_diag_total=0`（`logs/tmp/s5a_gateA_cpp2.txt`）。
  fail は GPU 要りの `card_check_test` 1 本だけ（既知）。`l4_catalog_reload_test` は **9 case 全 ok**
  （`case_idle_lease_waits` の fd 期待を遅延 open 契約へ同期したあと）、
  `l2_naturalize_test` / `l4_bank_fill_test` は 0 failures。
- **変異チェック**（`logs/tmp/s5a_mut/`）:
  `tally()` が `landed` を無視すると `l2_naturalize_test` が 1 FAIL
  （「the run's proof outranks a later label」）、`adopt()` を eager open へ戻すと
  `l4_catalog_reload_test` が **4 case FAIL**（`leases_carry_and_close` / `idle_lease_waits` /
  `recut_reads_again` など、`opened=1` と fd 数 5->6 を捕まえる）。どちらも元へ戻して差分 0 を確認。
- **ASan + UBSan**: `logs/tmp/s5a_asan3.out` = `l4_catalog_reload_test` / `l2_naturalize_test` /
  `l4_bank_fill_test` の 3 本、build_diag 0・run_rc 0・**error 0 行**。
- **Gate A Python**: 10 suite 全 rc=0 / **320 tests**（`logs/tmp/s5a_gateA_py.txt`）。
  `serve.test_l4_catalog_reload` は 18 tests OK で、拒否が **503 + fields 全列**（`gen == from_gen`）と
  門閉の **400 / fields 無し**の両方を固定している。
- **Gate B**: `build_rc=0`・警告 0・`cuobjdump --dump-resource-usage -arch sm_75` が
  `logs/tmp/s3i_res.txt`（7,533 行 / 3,542 シンボル）と**差分 0 行**（追加 0 / 変更 0 / 削除 0）、
  ELF `sm_75 34 / sm_120 35 / sm_120a 1` 不変。新ビルド
  **`89168a31bf73c458104119cba935ace8`**（`logs/tmp/s5a_gateB.txt`）。
- **ランナー**: `STAGE_MD5` を上のビルドへ同期（`SHIP_MD5` は `443db65350dbde071a851c9350f419be`）。
  `bash -n` RC=0、`--step4a` / `--step4b` / `--step4c`（PASS 20）・`--step4d` / `--step5a`（PASS 28）の
  `--dry-run` が **WARN 0 / FAIL 0**。`mock/mock_check.sh` は **RC=0 / 74 関数 / 判定向き 281 件**で、
  §9.2〜§9.4 の回帰 4 件（`s5a_reload_probe_carry` / `s5a_refused_door_open_400` /
  `s4d_seats_repeat_landed` / `s4d_seats_counted_once`）を新規に固定した。


### 9.6 実機 Gate C 2 回目（`run/20261224-073720`）— `carried 0` の残り 3 件はランナーの env 欠落

実測の確定値（`--step5a` / GPU 占有あり / `Xid 0` / 本番 `8010` 復旧 / 出荷
`443db65350dbde071a851c9350f419be` 不変）:

| 区分 | 結果 |
| --- | --- |
| 全体 | **PASS 119 / WARN 17 / FAIL 3** |
| Step 4a / 4b / 4c / 4d / 4f | 全 PASS（`s4c_prompt_ms` も PASS 復帰） |
| Step 4d の Run 12a / 12b | **完全 PASS 復帰**（§9.4 の organ 単位会計が実機で効いた。`held 15 + already 33`、18 フィールド一致、帰化 `15/33/0/0`） |
| Step 5a の Run 13a | PASS（`s5a_off_endpoint` 400 / `s5a_off_quiet` 印字 0 行 / 監視 thread 0 本） |
| Step 5a の Run 13b | `s5a_reload_ok` / `s5a_reload_fds` / `s5a_reload_again_ok` が FAIL（**1 原因**） |

3 件とも落ちている箇所は同じ 1 列でした。`s5aon/strata-tp.log:165-167` の reload 3 行:

```
165  fnx: l4cat: reload: ok=1 gen 0 -> 1 in  5 ms: 1 ledger(s) and 12 asset(s) read,
     512 of 24576 row(s) answer from a cut bank ...; leases carried 0, opened 0,
     retired 0, closed 0, deferred 12; memo reset 24576 row(s)
166  fnx: l4cat: reload: ok=0 gen 1 -> 1 in  0 ms: ... leases carried 0, opened 0, ...
167  fnx: l4cat: reload: ok=1 gen 1 -> 2 in  4 ms: ... leases carried 0, opened 0, ...
```

reload 自身は毎回 1 台帳 / 12 asset / 512 行を読み直し、世代も `0 -> 1 -> 2` と動き、拒否は `gen 1 -> 1`
で fail-closed です。**`opened 0`（§9.2 の契約）も `deferred 12`（未 open を数える列）も正しい**。
割れたのは `carried` だけで、`s5a_reload_verdict` は `carried >= 1` を要求します（`run_gatec_step1.sh` の
`s5a_reload_verdict()` の `minc` 引数）。

#### 9.6.1 `carried 0` の直接原因（読み前置きが 1 枚も bank を開いていない）

- `s5aon/strata-tp.log:157-158`:
  `l4fill: refill: 0 row(s) ... (0 bank file(s) opened, 0 slice(s))` /
  `l4fill: promote: 0 row(s) ... (0 bank file(s) opened, 0 slice(s))`
  = この run で l4bank は **1 本も `.bank128` を開いていない**。lease が 0 本なら `carried 0` は嘘ではなく事実。
- `room_s5aprobe2.log:2`（読み前置きの本体）:
  `room lane: promote mode=restore wrote **127 row(s)** back over 2 bank(s), pf_bypass=0 (**demote said: -**)`
  括弧が `-` = demote が clean drop の会計を返していない。127 行は **Host RAM コピーから戻した**
  （= l4bank を 1 行も通っていない）。
- 対照として同じ run の Step 4b（floor あり）:
  `room_s4bon2.log:2` の demote 文は
  `127 rows with no host copy were dropped clean: they read back from the model file when they fire or on promote`、
  `s4bon/strata-tp.log:158` は `l4fill: promote: 1 row(s) and 2.54 MiB ... (1 bank file(s) opened, 2 slice(s))`。
  **同じ 2 枚 restore プロブでも、floor があれば bank が開く**ことを同 run が証明している。
- env の差（`logs/work.log:13072` と `logs/work.log:13090`）:
  `boot s4bon: env [... FNX_L4_CATALOG=... FNX_L2_DEMOTE_RAM_FLOOR_MIB=55122 FNX_L4_BANK_FILL=1]`
  `boot s5aon: env [... FNX_L4_CATALOG=... FNX_L4_BANK_FILL=1 FNX_L4_CATALOG_RELOAD=1]`（**floor が無い**）。
  `boot s5aoff`（`logs/work.log:13087`）にも無い。

`l2_banks.cu` の lane 選びは「park した RAM が `FNX_L2_DEMOTE_RAM_FLOOR_MIB` より下へ `MemAvailable` を
落とさない lane」なので、floor を `MemAvailable` より上へ置くと Host コピーを要する lane が弾かれて
clean lane（元 file / `.bank128` が答える）へ降ります。floor が無いと demote は RAM コピー付きで降り、
promote は RAM から戻すので `fill_row()` が `bank_open()` へ行きません。

#### 9.6.2 判定 — ランナー側の env 欠落（エンジン側は無罪）

`adopt()`（`l4_bank.hpp:1399-1417`）は **open 済みの lease を carry するだけで 1 本も開かない**契約で、
open 済み が 0 本なら `carried 0` が正しい答えです。同じビルドで
`run/20261224-032246` の 3 発目（`gen 1 -> 2`）は `carried 11 / opened 0` を実測しており
（§9.1）、`(path, dev, ino, size, mtime)` 一致の引き継ぎは壊れていません。
よって **C++ は変更せず**、ランナー（リポジトリ外の `logs/tmp/gatec_step1/run_gatec_step1.sh`）だけ直しました。

1. Run 13a / 13b の boot env へ **`FNX_L2_DEMOTE_RAM_FLOOR_MIB="$S5A_FLOOR"`**（`run_gatec_step1.sh:4167` で
   `s4b_ram_floor()` を呼び、Run 10a / 10b と同一の `MemAvailable + 512` 算出 / 未取得時 17724）。
   13a / 13b は「reload の ON / OFF」以外同じ env でなければならないので**両方**に入れてある
   （13a は読み前置きを持たないが、demote の lane 選びまで ON/OFF で変えないための対称条件）。
2. 読み前置きが本当に bank を開いたかを **reload の判定より先**に機械検証する
   **`s5a_probe_opened`** を追加（`run_gatec_step1.sh:4211-4214`）。
   実測式は `l4fill_label_fields promote` と `refill` の banks 列（第 3 列）の和で、0 枚なら
   `room_s5aprobe2.log` の restore 行数を添えて FAIL にし、**「carried 0 は reload の責任ではない」**と
   名前だけで切り分けられるようにした。
3. helper を 2 本（`run_gatec_step1.sh:1875-1893`）:
   `room_restore_rows TAG`（`room_<TAG>.log` の `wrote N row(s) back over` の最大値）と
   `s5a_probe_verdict BANK_FILES RESTORED_ROWS`。
4. `--step5a` の dry-run 説明へ floor 必要条件と `s5a_probe_opened` の 2 行を追記。
5. `mock/mock_check.sh` へ回帰 6 件を固定（fixture は `run/20261224-073720` の実ログ同型）:
   `room_restore_rows_probe`（127 が読める）/ `room_restore_rows_missing`（ファイル無しは 0）/
   **`s5a_probe_ram_copy_only`（floor 無し側の形 = FAIL）** / **`s5a_probe_bank_opened`（floor 有り側の形 = PASS）**/
   `s5a_probe_banks_ram`（banks 列合計 0）/ `s5a_probe_banks_bank`（banks 列合計 1）。

C++ を 1 行も触っていないので **再ビルド不要**で、`STAGE_MD5` は
**`89168a31bf73c458104119cba935ace8`**（§9.5 のビルド）のまま、`SHIP_MD5` は
`443db65350dbde071a851c9350f419be` を維持。

検証（GPU 非接触 / 2026-12-24）: `bash -n` RC=0、`--step4a` / `--step4b` / `--step4c`（PASS 20）・
`--step4d` / `--step5a`（PASS 28）の `--dry-run` がすべて **WARN 0 / FAIL 0**、
`mock/mock_check.sh` は **RC=0 / 76 関数 / 判定向き 287 件すべて一致**（74 関数 / 281 件から +2 関数 / +6 件）。

次の実機で期待する値: 読み前置きが `1 bank file(s) opened` 以上を返し、`s5a_probe_opened` PASS のうえで
`gen 0 -> 1` が **`carried >= 1 / opened 0`**、`gen 1 -> 2` も `carried >= 1 / opened 0`
（= `s5a_reload_ok` / `s5a_reload_fds` / `s5a_reload_again_ok` の 3 件が PASS へ戻る）。

### 9.7 実機 Gate C 3 回目（`run/20261224-085704`）— Step 5a 完全通過

§9.6 の预期どおりになった。`--step5a` の実機 Gate C が **PASS 121 / WARN 19 / FAIL 0** で完走した
（stage ビルド `89168a31bf73c458104119cba935ace8` / 出荷 `443db65350dbde071a851c9350f419be` 不変 /
`Xid 0` / 本番 `8010` 復旧）。

| 検証 | 実測 |
| --- | --- |
| `s5a_probe_opened` | **PASS** — 前置きが `.bank128` を 1 枚開いた（`s5aon/strata-tp.log:159` = `l4fill: promote: 1 row(s) and 2.54 MiB gathered out of .bank128 in 17 ms (1 bank file(s) opened, 2 slice(s))`）。`summary.txt:214` の floor は `FNX_L2_DEMOTE_RAM_FLOOR_MIB=54365` |
| `s5a_reload_ok` / `s5a_reload_fds` | **PASS** — `s5aon/strata-tp.log:166` = `ok=1 gen 0 -> 1 in 4 ms ... leases carried 1, opened 0, retired 0, closed 0, deferred 11`（1 台帳 / 12 asset / 512 行を 4 ms で読み直し） |
| `s5a_corrupt_fails_closed` | **PASS** — `:167` = `ok=0 gen 1 -> 1 in 0 ms`（`refused_ledgers 1`、世代も読み手の解も 1 バイトも動いていない） |
| `s5a_reload_again_ok` | **PASS** — `:168` = `ok=1 gen 1 -> 2 in 1 ms ... carried 1, opened 0`、`from_gen 1` が拒否前の gen と同一 |
| `s5a_print_count` | **PASS** — `l4cat: reload:` が 3 行（成功 / 拒否 / 成功）で POST の回数と一致 |
| `s5a_off_endpoint` / `s5a_off_quiet` | **PASS** — Run 13a（`FNX_L4_CATALOG_RELOAD` 未設定）は POST 400・印字 0 行・監視 thread 0 本 |
| `s5a_banks_after` | **PASS** — 解決表の入れ替えのあと `banks_active 47/47`（旧世代の fd は `refs` が 0 になるまで閉じない） |
| `s5a_vmswap` | **PASS** — `VmSwap 6088608 kB -> 6088008 kB`（reload は台帳と fd の話で重みを運ばない / 新規 pinned 0・mlock 増 0・新規 CUDA stream 0） |
| `s5a_reload_det` | **WARN** — greedy near-tie（`f3407554d8276838…` vs `71d129ef7e95115c…` / 共通前頭 0/460 文字）。同一バイナリでも run 間で分岐する既知の挙動で、reload の世代切替とは無関係 |

Step 4 側の残り WARN（本番挙動ではなく opt-in 側の性能WARNとして正直に残っている）:
`s4c_prompt_ms`（`17996.5 ms -> 25472.0 ms`）、`s4c_vmswap`（`1710764 kB -> 5391536 kB`）、
`s4d_vmswap`（`6640656 kB -> 7905020 kB`）。4f の並列 read・span advise・ロック最小化で
`promote`（`s4b_promote_ms` 2 枚 `900.9 ms -> 794.6 ms` PASS）と `VmSwap` は改善したが、
ゼロブート Prefill は 48 層ぶんを pass ごとに流すため 4c の `prompt_ms` はまだ OFF より遅い
（§18 の単一スレッド充填 + pass ごとの `DONTNEED` トレードオフ）。ここは Step 5b / 6 の側で扱う。

**Step 5a はこれで完了**（確定仕様 5 点 = §6 のとおりに実装・実機で機械検証済み）。
次は Step 5b（発火駆動の L5 → L4 自動ステージング / §4 の `StageGroup` 単位 all-or-nothing）。

## 10. Step 5b as-built（2026-12-24 実装 / 載せた場所と実測）

§4 の計画を `feat/step5b-l5-to-l4-staging` に載せた結果。**この §10 が現時点の一次事実**で、
§4.6 に書ききれなかった差分・実測・残課題をここに集める（実機 Gate C の確定記録は §10.11）。

### 10.1 変更面（CUDA は 1 行も触っていない）

| ファイル | 差分 | 中身 |
|---|---|---|
| `engine/src/split/src/l4_stage.hpp` | 新規 1,220 行 | 二重門・Counters・ジョブ台帳・`StageGroup`・コピー／audit・台帳 read-modify-write・quota / LRU 退避・1 行ログ・worker |
| `engine/src/split/src/l4_catalog.hpp` | +53 / -2 | `RefuseHook` と `refuse_hook_slot()`（`:266-274`）、`job_key()`（`:276`）／`job_stamp()`（`:282`）、`route_ok()` の拒否分支で ear を鳴らす（`:299-303`）、`stage_armed()`（`:675`）と `generations_armed()`（`:682`） |
| `engine/src/split/src/l4_reload.hpp` | +18 / -1 | 門を `cat::reload_armed()` → `cat::generations_armed()`（`:109`）へ、`reload_mutex()`（`:99`）＋ `lock_guard`（`:115`）を gate 直後に置く（制御口 reload と昇格 republish の直列化） |
| `engine/src/split/tools/sfnx.cpp` | +20 / -0 | `stage_republish()`（`:1558`）と `if (fnx::l4stage::stage_armed()) { bind_republish(...); start(); }`（`:1644-1646`）。INFO capability 列へ新トークンは**入れていない** |
| `engine/src/split/tools/l5_stage_test.cpp` | 新規 1,191 行 | Gate A の CPU 単体 7 case（fork 型 / `L5ST_ONE=<case>` で単独実行） |
| `engine/src/split/CMakeLists.txt` | +2 / -1 | `l5_stage_test` を test list へ |

`.cu` / `.cuh` /ビルド定義は対象外。Gate B は §10.8（`cuobjdump` 差分 0 行）。

### 10.2 二重門と既定 OFF（OFF 時に何も起きない証拠）

- 門は `l4cat::stage_armed()`（`l4_catalog.hpp:675`）1 箇所で、**`FNX_L5_STAGE` が非空かつ
  `FNX_L4_CATALOG` が非空**でないと false。`l4_stage.hpp:103` はそれを転写するだけで、
  `l4_stage.hpp` 側のノブ解析（`:107` / `:117` / `:128` / `:139`）は門の内側でしか呼ばれない。
- hot path が 5b のために払うのは、拒否がすでに起きていた箇所で
  `refuse_hook_slot()`（`l4_catalog.hpp:268`）を relaxed load 1 回するだけ（OFF では null なので仕事は 0 件）。
- 発火点は 2 経路を 1 箇所で束ねた。arena fill の `decide()`（`l4_bank.hpp:792`）と prompt batch の
  `l4_route_ok()`（`engine.cu:239`）はどちらも `Ledger::route_ok()`（`l4_catalog.hpp:289`）を通るので、
  ear の結線は `:301-302` の 2 行だけ。**差分バンク側の `delta_route_ok()`（`:309`）は鳴らさない**
  （差分 shelf は「 fold を提案した行」の話で昇格単位ではない / §10.10）。
- worker を起こすのは `tools/sfnx.cpp:1644-1646` の 3 行だけで、OFF では 1 行も実行されない。
  Gate A case 1（`off_is_nothing`）は thread 数・fd 数・directory listing を**実測**して
  「スレッド 0・job book 確保 0・`statvfs` 0・platter read 0・`l4stage:` 印字 0」を言っている。
- `/v1/l2/status` のキー集合は不変（INFO 列を変えていないので serve 側の既存テストは無修正で通る / §10.7）。

### 10.3 ジョブ台帳（64 枠・open addressing・stamp で世代を見る）

- 枠は `kJobs = 64`、probe は 16、group 上限 `kGroupMax = 16`（`l4_stage.hpp:189-191`）。
- `ear()`（`:219-291`）: 同じ key なら `asks` を加えるだけ（dup 枠を作らない）。空きがなければ
  `asks` が最小の枠を奪って `dropped` に計上する。**落としても hot path の挙動は 1 バイトも変わらない**。
- key は `(ledger << 32) | (asset + 1)`、stamp は `crc64_xz(size, mtime_ns, payload_crc64)`
  （`l4_catalog.hpp:276-285`）。昇格はこの 3 つを書き換えるので、**昇格をまたいだ古い job は
  stamp 不一致で `kStale`**（`l4_stage.hpp:425-427`）→ `skipped`（別 asset を昇格させない）。
- `finish_job()`（`:955-972`）: 成功は枠を空にする。拒否は `asks` を残したまま `cool_ms` を線形 backoff
  （既定 `kCoolMs = 2000 ms` / 上限 60 s）、連続 `kMaxFails = 5` で parked。満盤・破損 source を
  「大きく」ではなく「遅く」聞き直す。
- Gate A case 5（`job_book_accounting`）: ask 2 回 = 枠 1 個 / 窓が満ちたら最も冷たい key が落ちる /
  閾値未満は job にならない（`stage_lines=0`）。

### 10.4 `StageGroup` とコピー手順（all-or-nothing の実装）

1. `build_group()`（`:414-487`）: 同じ manifest・同じ `row_base`・`tier_hint == "hdd"`・非 GGUF を
   `kGroupMax` まで集める。`nvme_knob` が無ければ `kCap`、同名 payload を先に弾く（`:473-477`）。
   GGUF 原本は `kSkip`（`:429-431`＝原本には昇格対象の bank が無い）。
2. `copy_member()`（`:503-632`）: `<target>.tmp.<pid>.<n>` へ 1 MiB ずつ `pread`/`write` しながら
   CRC-64/XZ を畳む → `.idx` を **`tier_hint = nvme` で書き換えて** `write_idx` → `load_idx` →
   `verify_bank`（`bank128.hpp:1906`）で読み直し → **write 時 CRC と read-back CRC を突合** →
   `tier::check_asset`（`tier_catalog.hpp:657`）で台帳行と index の合意を見る。
3. `publish_group()`（`:650-669`）: 全 member の payload / idx を `rename` → 親 dir を `fsync`。
   **rename は audit を通った後だけ**（半 layer 露出の防止）。
4. `update_manifest()`（`:680-737`）: `<manifest>.lock` を `flock(LOCK_EX)` → **ロック内で
   `load_manifest` して再読込マージ**（`path_knob` が見つからなければ
   "another writer was here first" で `kVerify`）→ `write_manifest`（tmp → `fsync` → 原子的 `rename`）
   → 親 dir `fsync`。読み手はロック不要（§6-4 の確定仕様どおり）。
5. 1 枚でも `kVerify` / `kDisk` / `kCap` なら `discard_group()`（`:634`）が group の全 `.tmp` を
   `unlink` し、**manifest は 1 バイトも変わらず世代も動かない**（Gate A case 3
   `group_all_or_nothing` / case 4 `verify_fails_closed`）。
6. 世代は `republish("stage")`（`:903`）→ `l4reload::run()`。`l4reload` は
   `generations_armed()`（`l4_reload.hpp:109`）で開くので、`FNX_L4_CATALOG_RELOAD` 未設定でも
   昇格だけで世代が返る。`reload_mutex()`（`:99` / `:115`）で制御口 reload と直列化する。
   `l4reload::run()` は manifest list を `strcmp` で守るので、昇格が渡す list は必ず `nullptr`
   （起動 list）= §6-1 の「list は換えない」を昇格経路でも守っている。

### 10.5 容量（quota）・LRU 退避（部屋はコピーの前に空ける）

- `make_room()`（`:816-849`）: まず `statvfs` で **`FNX_L5_STAGE_FLOOR_MIB`（既定 512 MiB）** を割っていないか。
  次に quota（`FNX_L5_STAGE_QUOTA_MIB`、0 = 天井なし）超過分を `collect_staged()`（`:770-815`）で
  LRU victims として選ぶ（1 pass 最大 `kEvictMax = 16` 枚、**昇格中の group は名前で除外**）。
- `run_group()`（`:1015-1043`）は **copy の前に `apply_evictions()` を呼ぶ**。5b 実装当時見つけた穴がこれ
  （pre-copy で選んだ victims を適用せず、quota 超過の退避が常に「次の pass」にズレていた）。
  case 6（`quota_lru_and_floor`）は directory listing で退避を実測して詰めた。
- 退避は `unlink`（payload / idx）→ 台帳を `tier_hint: hdd` へ戻す（byte は動いていないので
  `payload_crc64` はそのまま / `apply_evictions()` `:850-887`）→ `republish("evict")`。
  **platter 原本は絶対に消さない**（`l4_stage.hpp:45-47` / `bank_split.hpp:864-866`）ので、退避は
  「manifest 1 行で元へ戻せる」仕事であり restore ではない。
- 退避で空けた部屋が quota の天井をまだ割っている場合は 2 回目の退避（`:1104-1141`）。割れないときは
  `refuse` を 1 行出して**昇格そのものを止める**（天井の下で昇格を繰り返さない）。
- **正直に書いておく窓**: `unlink` と台帳書き換えの間（ms 規模）、旧世代の読み手が nvme path を
  開けずにその asset を降りる行が出うる。答えは GGUF 側へ落ちるだけで 1 バイトも間違わない
  （4b の 1 バイト一致契約）ので、これは cost であり wrong answer ではない。すでに開いていた fd は
  `pread` が効いたまま（inode は生きている）で、Step 5a の lease が `refs == 0` で閉じる（§6-3 の
  `unlink` 即 `close()` 経路そのもの）。

### 10.6 観測 1 行（§4.5 の確定形）

`say()` は `l4_stage.hpp:923`。1 行、`ok=` と動詞（`promote` / `evict` / `refuse`）から始め、
event の detail を totals の前に置く（grep 1 本で「この盘動いた / この run 全体でこう」が読める）。

```
fnx: l4stage: <promote|evict|refuse>: ok=<0|1> <detail> in <ms> ms: gen A -> B;
  totals asked .., groups .., promoted .. (<r> row(s), <m> MiB), refused N (crc c, disk d, cap p),
  skipped .., retried .., evicted .. (<m2> MiB), dropped .., republish ..,
  platter read K bank(s) P MiB in T ms -- <why>
```

- `<detail>` は `group_detail()`（`:945`）=
  `ledger N row_base R: M bank(s) [leaf,...] to nvme, X row(s), Y MiB, crc re-read Z`
  （M が `StageGroup` の枚数 / Gate C の `s5b_platter_read` がここを読む）。
- 世代を動かす仕事（promote / evict）は `fnx: l4cat: stage:`（`l4_reload` の reload 行、
  `at="stage"`）と必ず対で出る。`s5b_gen_moved` はここの `gen A -> B` を機械判定する。
- OFF では `say()` を呼ぶ worker が存在しないので 0 行（Gate A case 1 / Gate C `s5b_off_quiet`）。

### 10.7 Gate A 実測（2026-12-24 / GPU 非接触・`CUDA_VISIBLE_DEVICES=""`）

| 検査 | 実測 | 記録 |
|---|---|---|
| C++ 全テスト（standalone `g++ -Wall -Wextra -O1`・47 本） | `cpp_tests=47 pass=46 fail=1 build_diag_total=0`（fail は `card_check_test` の GPU 要り既知）。`l5_stage_test: 7 cases` は 7/7 ok | `logs/tmp/s5b_gateA_cpp.txt` |
| ASan + UBSan（`l5_stage_test` 全 7 case） | `build_rc=0 build_diag=0 run_rc=0` / ASan・UBSan error **0 行** | `logs/tmp/s5b_asan.out`, `logs/tmp/s5b_asan/run.txt` |
| TSan（`threshold_then_promote` / `threads_read_while_staging`） | 2 本とも `run_rc=0` / TSan warning **0 行**（`build_rc=0 build_diag=0`） | `logs/tmp/s5b_tsan.out` |
| Python 全スイート（engine 窓・tier・serve・画像 10 modules） | 10 suites / 320 tests / 全 `rc=0`（1 suite に `skipped=1` を含む）/ 失敗 0 | `logs/tmp/s5b_gateA_py.txt` |

新規 `l5_stage_test.cpp` の 7 case（§5.1 の計画に対応）:

1. `off_is_nothing` — thread・fd・directory listing を実測して「OFF は 0 仕事」
2. `threshold_then_promote` — 拒否 2 回は昇格なし、3 回目で platter を 1 枚読み、拒否された行がその bank から 1 バイト同じで答える
3. `group_all_or_nothing` — 同じ `row_base` 2 枚を 1 昇格。1 枚のサイズが台帳と違うと group 全体が落ちる（露出 0・台帳 1 バイト不変・世代不変）。直すと 2 枚そろって着く
4. `verify_fails_closed` — 読み直した CRC が二度一致しない copy は reject（捨てる・台帳は立たない・key は backoff）
5. `job_book_accounting` — ask は bank 単位で 1 枠 / 窓が満ちたら coldest を落とす / 閾値未満は job にならない
6. `quota_lru_and_floor` — quota は新着を書く前に最も冷たい staged bank を返す。その行は昇格前とまったく同じ形で `archive` 拒否へ戻り、archive 原本はまだ在る
7. `threads_read_while_staging` — 8 スレッドが行を読む横で copy → verify → rename → publish → 世代切替。出た byte は cut した byte で、12 列の会計はこの header が無い頃と同じ

**変異チェック（検証・ロールバック判定を 1 箇所外して FAIL が出ることを確認 / 元へ戻して Gate を回し直した）:**

| 変異 | caught | FAIL を出した case |
|---|---|---|
| `m_discard_off`（`discard_group()` を空にする） | **1** | `group_all_or_nothing` |
| `m_evict_noop`（退避を unlink しない） | **1** | `quota_lru_and_floor` |
| `m_no_victims`（quota 超過で victims を選ばない） | **1** | `quota_lru_and_floor` |
| `m_floor_off`（`statvfs` floor を無効化） | **1** | `quota_lru_and_floor` |
| `m_aon_abort_off`（copy 直後の `out != kOk` 分岐を無効化） | **1** | `group_all_or_nothing` |
| `m_idx_tier_stale`（index の `tier_hint` を書き換えない） | **1** | `group_all_or_nothing`（`tier::check_asset` が tier 不一致で拒否） |
| `m_idx_crc_stale`（`write_idx` の封を再計算しない） | **1** | `verify_fails_closed` / `group_all_or_nothing` |
| `m_verify_reread_off`（読み直し audit を無効化） | 0（不発） | 読み直しは「 disk へ書いた後にだけ漂移する byte」を捕まえる設計で、tmpfs の desk 注入では write 時 CRC と read-back CRC が同じ値になる。`reread != crc`（`:602-605`）の歯は実機 Gate C の `s5b_no_refusal`（`refused_crc`）で見る |
| `m_ledger_agreement_off`（`tier::check_asset` 自体を無効化） | 0（不発） | fixture の台帳行と index が元から一致しているので、検査を消しても差分が見えない。同じ検査の **tier 突合**が歯を持っていることは `m_idx_tier_stale`（上の行）で確認済み |

回し方の罠を 1 つ記録しておく: `l5_stage_test.cpp` は `"../src/l4_stage.hpp"` を include するので、
変異は `src/` だけでなく **`tools/` も写したツリー**をビルドしないと元の header に落ちる
（1 回目が `caught=0` ばかりだった原因 / `logs/tmp/s5b_mutate3.sh` に注記）。

### 10.8 Gate B 実測（`build_sm75` 増分 / カーネル差分 0）

`logs/tmp/s5b_gateB.txt`:

- `build_rc=0`・`build_warning_lines=0`・`build_error_lines=0`
- `cuobjdump --dump-resource-usage -arch sm_75` = **7,533 行**、基準 `logs/tmp/s3i_res.txt` と
  **`raw_diff_lines=0`**・シンボル `3542 -> 3542`（added 0 / changed 0 / gone 0）
- ELF arch 別セクション `sm_75 = 34` / `sm_120 = 35` / `sm_120a = 1`（不変）
- **新ビルド MD5 `f49c13b1c4528e67e69835ac25eb0f50`**（`build_sm75/src/split/strata-split-2`）
- 出荷 `engine/strata-split-2-sm75` = **`443db65350dbde071a851c9350f419be`** のまま（非接触）

### 10.9 ランナー `--step5b`（Run 14a / 14b）と検証

- `logs/tmp/gatec_step1/run_gatec_step1.sh` へ `--step5b`（usage `:19` / 説明 `:205` 以降 /
  `STEP5B` `:287` / 引数 `:306` / `STAGE_MD5` 分岐）。ヘルパーは `:1935-2035`
  （`s5b_print_count` / `s5b_verb_count` / `s5b_lines` / `s5b_wait_promote` / `s5b_facts`（20 列）/
  `s5b_stage_line_facts` / `s5b_tmp_count` / `s5b_ledger_says_hdd` / `s5b_idx_says` / `s5b_off_verdict`）。
- 実装ブロックは `:4450-4604`。**Run 14a**（`FNX_L5_STAGE` 未設定）= `s5b_off_quiet` /
  `s5b_off_no_write`。**Run 14b**（`FNX_L5_STAGE=1` / `GATEC_S5B_MIN=1` / `GATEC_S5B_FLOOR_MIB=2048`）=
  `s5b_trap_refused` → `s5b_fired` → `s5b_gen_moved` → `s5b_platter_read` → `s5b_no_refusal` →
  `s5b_ledger_flipped` → `s5b_archive_released` → `s5b_stage_det`（greedy det）→ `s5b_banks_after` → `s5b_vmswap`。
- 昇格が書く台帳は **Run ローカルの `$RUNDIR/s5b_trap.manifest`**（`plans/l4a/l4a_anchored.manifest` の
  コピー / 層 47 の platter trap）だけで、本番 manifest へは 1 バイトも書かない。
  対象 leaf（実測 `gatec-l47-0008.bank128`）は manifest から解決し、RAM 退避 floor は Run 10 系と
  同じ `s4b_ram_floor()` を使う（5a で踏んだ「env 欠落で `carried 0`」の再現回避）。
- `STAGE_MD5` を 5b ビルド **`f49c13b1c4528e67e69835ac25eb0f50`** へ同期（`--step4a/4b/4c/4d/5a` 分岐も
  同じ 1 バイナリ）。`SHIP_MD5` は `443db65350dbde071a851c9350f419be` のまま。
- 検証: `bash -n` RC=0 / `--step4a` `PASS 20`・`--step4b` `PASS 20`・`--step4c` `PASS 20`・
  `--step4d` `PASS 28`・`--step5a` `PASS 28`・`--step5b` `PASS 28`（いずれも **WARN 0 / FAIL 0**、
  `CUDA_VISIBLE_DEVICES=""`）/ `mock/mock_check.sh` **RC=0**（86 関数を実呼び / 判定向き 308 件すべて一致、
  `s5b_*` 21 件を含む / `logs/tmp/s5b_mock.txt`）。
- 実機 Gate C の確定記録は §10.11。手元確認は
  `bash logs/tmp/gatec_step1/run_gatec_step1.sh --step5b`（Run 1〜14b のフル累積 / 約 20 分）、
  Step 5b 単体だけ速く見返す場合は `--step5b-only`（約 4〜5 分 / §10.11 の 2 本目のときに作った）。
  どちらも 8010 を一時的に止め、最後に復旧する。

### 10.10 Step 5c / Step 6 へ残した境界

- **位相ゲート未実装**: 昇格ワーカーは hot path（窓）の混雑を見ない（§4.6）。干渉は
  `kGapMs = 20 ms`・1 pass 4 slice・`FNX_L5_STAGE_KBPS` でしか絞っていない。実機で
  `s5b_vmswap` / `s4c_prompt_ms` が WARN になったら、まず KBPS、次に 5c の位相ゲート。
- **`POSIX_FADV_DONTNEED` drain 未実装**: 128 MiB のコピーが worker 側の page cache に残る
  （4f の `cool_run()` の形を 5b はまだ使っていない）。
- **差分バンクの拒否は昇格トリガではない**（`delta_route_ok()` に ear が無い / §10.2）。
  shelf の行が platter に在るケースは Step 6 の量子化＆LoRA 結晶化で扱う。
- **drop-in / shard manifest の書き手統合は未実装**（読み手は 5a で実装済み）。
  `update_manifest()` は 1 manifest 内のみ。Step 6 のマルチ蒸留が別 shard へ書く段でlock 方針を拡張する。
- **行単位の部分昇格（128 MiB 未満）は無い**。昇格単位は asset（1 枚）で、`StageGroup` は
  同一 `row_base` を束ねる。より細かい粒度は Step 5c の候補。
- quota 天井の下で退避が 1 pass 16 枚ずつしか進まない（`kEvictMax`）。大きな天井変更は数 pass かける。

### 10.11 実機 Gate C 確定記録（`run/20261224-114533` → `-123811` → `-130203`）

同じ 1 バイナリ（`STAGE_MD5 = f49c13b1c4528e67e69835ac25eb0f50` / §10.8 の Gate B 品）で 3 本走らせた。
**エンジン側は無罪**で、割れた 4 件（1 本目の `det_sanity` 3 件・2 本目の `s5b_ledger_flipped` 1 件）は
いずれもランナー側の計測の欠陥だった。確定値は 3 本目の **`PASS 45 / WARN 2 / FAIL 0`**。

#### 1 本目 `run/20261224-114533` — フル累積 `--step5b`（`PASS 136 / WARN 21 / FAIL 3`）

- Run 1〜13b（Step 1〜5a の回帰）はすべて `FAIL 0`。
- **Run 14a / 14b の Step 5b 本体 11 項目は初発で全 PASS**。昇格 1 行の実測
  （`logs/tmp/gatec_step1/run/20261224-114533/s5bon/strata-tp.log:159`）:
  `fnx: l4stage: promote: ok=1 ledger 0 row_base 24064: 1 bank(s) [gatec-l47-0008.bank128] to nvme, 50 row(s), 128 MiB, crc re-read 1 in 7439 ms: gen 0 -> 1`
  （`asked 1 / groups 1 / promoted 1 / refused 0 (crc 0, disk 0, cap 0) / skipped 0 / retried 0 / evicted 0 / dropped 0 / republish 1`）。
- 残った FAIL 3 件は `det_sanity_s5bprobe` / `det_sanity_s5bbefore` / `det_sanity_s5bafter` の
  「`det_s5boff.json` / `det_s5bon.json` が無い / 空」で、`det_run` が実際に書く
  `det_s5bprobe.json` / `det_s5bbefore.json` / `det_s5bafter.json` と判定側の tag だけがズレていた。
- 採取済み 3 本へ `det_sanity()` と同一の python を手動適用した実測（`logs/tmp/s5b_det_sanity_body.py`）:

  | 生成物 | `finish` | 文字化け | 素数列挙 | 手動判定 |
  |---|---|---|---|---|
  | `det_s5bprobe.json`（956 B） | `stop` | 0 | 20 個（昇順） | **PASS** |
  | `det_s5bbefore.json`（1,340 B） | `length` | 0 | 10 個（末尾 `"3"` は 31 の途中 = `max_tokens` 打ち切り） | WARN（内容異常 0） |
  | `det_s5bafter.json`（955 B） | `stop` | 0 | 20 個（昇順） | **PASS** |

  `probe` と `after` の sha256 が一致（`7a1f4bc6c323b7f1…`）= **platter→SSD 昇格の前後で答が動いていない**。

#### 2 本目 `run/20261224-123811` — `--step5b-only`（`PASS 44 / WARN 2 / FAIL 1`）

- `det_sanity` 3 件は tag 整合で消えた。Step 5b 本体は **`2,007 ms`** で完走（`gen 0 -> 1` / `refused 0`）。
- 唯一の FAIL `s5b_ledger_flipped` は **before 採取が late** だった。`MT0="$(stat -c %Y …)"` を
  `boot_run s5bon` のあとで読んでいたため 2,007 ms の `rename` に間に合わず、
  `1798083697 -> 1798083697`（同一秒）を観測した。実体は inode `711224`・`1798083697.088413700`
  へ差し替わっており、前 Run（`-114533`）の payload mtime `1798081840` から確かに動いている。
  **エンジン側は置換を完遂していた**（Run 14a の `s5b_off_no_write` は同じ boot 後採取で偶然 PASS して
  いただけ）。
- ランナー修正（`logs/tmp/gatec_step1/run_gatec_step1.sh`）: ① before 採取を **14a の boot より前**へ
  （`:4554-4555` / 14a の不変比較と 14b の置換比較の両方へ渡す）、② 置換判定を **inode 第一・
  秒+ナノ秒第二**へ（`s5b_payload_stat` `:2035` / `s5b_ts_gt` `:2042` / `s5b_payload_verdict` `:2060`）。
  `bash` の `[ -gt ]` が小数を弾くので `%.9Y` は秒と固定幅 9 桁へ分解して比べる。
- 回帰防止として `mock/mock_check.sh` へ 17 件 + 静的確認 `s5b_pre_stat_before_boot`（`:1598-1622`）と
  `det` tag 整合検査 `det_tag_matches_output`（`:1597-1629`）を追加した。変異 2 本（before 採取を boot
  後へ戻す / boot 後に stat を取り直させる）で FAIL が出ることを確認
  （`logs/tmp/s5brunner_preboot_check.txt`）。モック本体は **RC=0**（89 関数を実呼び / 判定向き 326 件が
  一致 / 未定義変数 0 件）。あわせて約 4〜5 分の `--step5b-only`（前提 → 資産 → 8010 停止 →
  `s5b_assets` → Run 14a → Run 14b → 終端）を追加し、フル累積の `--step5b` は無変更。

#### 3 本目 `run/20261224-130203` — `--step5b-only` 最終確定（`PASS 45 / WARN 2 / FAIL 0`）

| 検査 | 実測 |
|---|---|
| `s5b_off_quiet`（14a） | `FNX_L5_STAGE` 未指定で `l4stage:` 印字 0 行・書きかけ `.tmp` 0 個・platter 読み 0 バイト（拒否そのものは 1 件出ている = トラップ台帳は効いている） |
| `s5b_off_no_write`（14a） | 台帳 md5 `f3e6f56de7af` と payload の inode `711224`・mtime `1798083697.088413700`（boot 前採取比）が不変。コピーも rename も read-modify-write も 1 バイトも起きていない / thread 32 本は engine 標準の並び |
| `s5b_trap_refused`（14b） | platter バンクの帰化席が 1 行拒否された（`l4cat: naturalize:` / 同じ 1 行が 14a にもある = 発火条件が揃った） |
| `s5b_fired` | `fnx: l4stage: promote: ok=1 ledger 0 row_base 24064: 1 bank(s) [gatec-l47-0008.bank128] to nvme, 50 row(s), 128 MiB, crc re-read 1 in 2013 ms: gen 0 -> 1`（`run/20261224-130203/s5bon/strata-tp.log:158`） |
| `s5b_gen_moved` | 対になる `fnx: l4cat: stage: ok=1 gen 0 -> 1 in 1 ms`（`:157` / republish 1 回。`FNX_L4_CATALOG_RELOAD` 未設定でも `generations_armed()` が門なので世代が返る） |
| `s5b_platter_read` / `s5b_no_refusal` | platter を 1 枚 128 MiB 読み、working drive へ 128 MiB（50 行ぶん）置いて crc を読み直した（rename は読み直した crc が一致したときだけ）。`refused 0 (crc 0, disk 0, cap 0)`・`skipped 0`・`retried 0`・`evicted 0`・`dropped 0` |
| `s5b_ledger_flipped` | 台帳から `${ZB128_HDD}` の asset が 0 件になり（`.lock` + read-modify-write + `.tmp` → `fsync` → 原子的 `rename`）、payload は **inode `711224 -> 711203`**・mtime `1798083697.088413700 -> 1798085127.597069700`・`.idx` は `tier_hint=nvme`。platter 原本は残っている（退避は manifest 1 行で戻せる / archive を食べていない）で `.tmp` 残 0 個 |
| `s5b_archive_released` | 昇格後の greedy 1 本でも `promote 1 行 / refuse 0 行` から増えない = 昇格そのものの 1 行のまま新しい拒否が 0（台帳が nvme を答えるので `l4_catalog.hpp` の archive gate が通る） |
| `s5b_banks_after` | バンクを working drive へ写したあとも `banks_active 48/48`（昇格は解決表の入れ替えで席を落としていない） |
| `s5b_vmswap` | `VmSwap 5,444,220 kB -> 5,444,084 kB`（128 MiB のコピーは worker 側の page cache / 新規 pinned 0・mlock 増 0・新規 CUDA stream 0・thread 33 本） |
| 終端 | `prod_restore` rc=0 / 8010 `/health=200`（90s で復旧）/ kernel ログに `Xid` 0 件 |

- WARN 2 件はどちらも生成途中切れの話で、内容異常は 0（`det_sanity_s5bafter`: 素数 19 個・
  `finish=length` / `s5b_stage_det`: greedy near-tie 分岐で共通前頭 52/263 文字。同一 8010 バイナリでも
  run 間で sha が動く実測は `run/20261224-001413` と `run/20261224-010112` の `det_prod_base` にある）。
- §10.10 に残した課題（位相ゲート未実装・`POSIX_FADV_DONTNEED` の drain 未実装）はこの 3 本では
  表面化していない（`s5b_vmswap` PASS・hot path 側へ新しい拒否 0 行）。効き始めたら
  `FNX_L5_STAGE_KBPS`、次に 5c の位相ゲート、の順で絞る。
- Run は `logs/tmp/gatec_step1/stage_strata` の stage 版で回しており、出荷
  `engine/strata-split-2-sm75` は `443db65350dbde071a851c9350f419be` のまま（8010 は停止と復旧のみ）。

## 11. Step 5c（位相ゲート・`DONTNEED` drain・2 フェーズ退避）— 設計 → as-built → 実機 Gate C 確定（2026-12-24）

§10.10 に残した 3 点 —— ① 昇格ワーカーが窓の位相を読まない、② 128 MiB コピーが host の page cache に
残る、③ 退避の `unlink` 窓（§10.5 の「正直に書いておく窓」）—— を一度に潰す節。ここは**設計のみ**
（実装は次のターン）。根拠はすべて現行 `main`（`d35593b40` / Step 5b まで載った状態）のソースで、
該当行を毎回付す。

> 進捗の同期（同じ 2026-12-24）: **§11.0〜11.6 が設計**（起案時の文言をそのまま残す）、**§11.7 が as-built**
> （載った場所と Gate A / B 実測）、**§11.8 が実機 Gate C の往復と確定記録**（最終 Run
> `run/20261224-211049` / `PASS 48 / WARN 5 / FAIL 0` / §11.8.3）。「実装は次のターン」は解消済みで、
> 実機も 3 本目の Run で通っている。

### 11.0 現行の一次形（5c がどこを変えるかを先に固定する）

| 部品 | 現行の形（一次照合） | 5c で動く部分 |
|---|---|---|
| コピー本体 | `copy_member()`（`l4_stage.hpp:503-632`）: platter fd を `open`（`:506`）→ サイズ照合（`:518`）→ index を先に読む（`:527`）→ `.tmp` へ 1 MiB 刻み（`kChunk` `:192`）`pread`（`:540`）+ CRC-64/XZ fold（`:551`）+ `write_all`（`:552`）→ `throttle()`（`:563`、実装 `:371-382`）→ `fsync`（`:574`）→ 両 fd close（`:579-580`）→ index の `tier_hint=nvme` 書き換え（`:585-590`）→ 読み直し `verify_bank`（`:598`）と `reread != crc`（`:602-605`）→ 台帳との突合 `tier::check_asset`（`:628`） | 11.1 のゲートは `throttle()` と同じ chunk 境界（`:563`）に置く。11.2 の source 側 drain も同じ境界（`:579-580` の close より前）に置く |
| ワーカー | `run_pending()`（`:1145-1153`、group 間 `kGapMs = 20 ms` `:195`）、`worker_loop()`（`:1160-1171`、1 回 4 slice、空ぶら polls は 20 ms × 5 = `kPollMs = 100 ms` `:194`）、`start()`（`:1182-1197`）、`stop_worker()`（`:1172-1180`） | ゲート待ちは `worker_loop()` の slice 直前と copy 中の 2 箇所。既存の sleep 刻み（20 ms）をそのまま使う |
| 位相の witness | serve loop の `any_decoding()`（`tools/sfnx.cpp:650-654` = `decoding` または `paused`）、`const bool quiet = !any_decoding();`（`:1323`）、`fnx::seat::may_hydrate(quiet, hydrate_rows)`（`:1327` / `:1341`、`zero_boot.hpp:98`）、`e.set_pass_rows(any_decoding() ? 8192 : 0)`（`:1148` / `:1242`、`engine.hpp:75`） | 5c は **この `quiet` を 1 回 atomic store で写すだけ**。カーネルも `route_row()` も触らない |
| 退避 | `apply_evictions()`（`:850-887`）= `unlink`（payload `:855` / idx `:856`）→ 台帳を `tier_hint: hdd` へ戻す `Rewire`（`:858-865`）→ `update_manifest()`（`:680-746`、`<manifest>.lock` + `flock(LOCK_EX)` `:687`）→ `republish("evict")`（`:1044`）。呼ぶ所は copy 前（`:1030-1046`）と昇格後（`:1128-1140`） | 11.3 で **Phase A（台帳 → 世代）→ Phase B（`unlink`）** へ順序を入れ替える |
| lease / fd | `bank_open()`（`l4_bank.hpp:703-724`、**1 path 1 回だけ開く**／断りは `:708-711` に permanent に残る）、`adopt()`（`:1337-1420`: memo reset `:1343-1350`、epoch bump `:1364`、carry `:1381`、`moved_on` で `refs == 0` 即 close `:1386-1395`、TTL `:1397`、deferred `:1408-1415`）、`sweep()`（`:1436-1460`）、watchdog（`:1484-1515`、`reload_armed()` でしか立たない `:1503`）、`ref_claim()`（`:283`）、`l4cat::publish()`（`l4_catalog.hpp:756`）/ `retire()`（`:767`）/ `reclaim()`（`:783`）/ `pending()`（`:803`） | Phase B の「`refs == 0` かつ旧世代が回収済み」判定は**この sweep の中**に相乗りする（新スレッド 0 本） |
| drain の先例 | `bank128.hpp` の `warm_row()`（`:1405-1408`）/ `cool_row()`（`:1415-1418`）/ `warm_span()`（`:1428-1430`）/ `cool_span()`（`:1434-1437`）、`l4bank::warm_run()` / `cool_run()`（`l4_bank.hpp:991-997`）、prompt 側の実呼び `l2_pf.cu:2358`、圧力ゲート一式 `zero_boot.hpp:298`（`inner_pages()`）・`:331`（`swap_used_kib()`）・`:372`（`drain_why()`）・`:381`/`:385`（`want_drain()`）・`:418`（`pressure_kib()`）・`:429`（`drain_on()`）・`:439`（`drain_floor_kib()`）、`model.cpp:2397-2402` | 11.2 は**新しい規律を作らず**、この圧力ゲートを 2 番目の呼び出し先に移植するだけ |
| 観測 1 行 | `l4stage::say()`（`:919-944`）と `group_detail()`（`:945-954`）、対で出る `l4reload::say()`（`l4_reload.hpp:59-83`）と `fields()`（`:210-237`） | 11.4 は**既存列のスペル・順序を一切変えず**に末尾（`platter read ... in T ms` の直後、` -- <why>` の前）だけ足す |

### 11.1 位相ゲート（Phase Gate）

**なぜ要るか（実測根拠）**。同一バイナリ・同一 128 MiB の昇格が `run/20261224-114533` では
**7,439 ms**、`run/20261224-130203` では **2,013 ms**（§10.11）。3.7 倍の差は drive の側の混雑が
原因で、`FNX_L5_STAGE_KBPS`（既定 0 = 無制限）は「自分で送る量」しか絞れない。4c の `prompt_ms` が
WARN だった経緯（§10.10）も含め、**窓が動いているあいだに帯域を食わない**という規律が要る。

**形**。`l4_stage.hpp` に witness 1 本だけ新設する。

- `phase_slot()` … `std::atomic<int>`。値は `-1` = 未 publish（**待たない**）／ `0` = quiet（窓なし）／
  `1` = hot（decode / prefill 稼働）。既定は `-1`。
- 書き手は serve loop だけ: `quiet` を算出している `tools/sfnx.cpp:1323` の 1 行の直後に
  `l4stage::set_phase(quiet ? 0 : 1)` を足す。窓を admit した直後（`:1300` 前後の admitted 印字の所）と
  `set_pass_rows()` を叩いている `:1148` / `:1242` でも同じ store を置けばよい。
  **コストは boundary あたり relaxed store 1 回**（通常 5 s / refill 待ちな 25 ms ごと）で、
  ホットパスの分岐増 0・ロック 0・カーネル非接触。
- 読み手はワーカーだけ: copy の chunk 境界（`:563` の `throttle()` の直前）と `worker_loop()` の slice
  直前（`:1163`）。1 枚 128 MiB で最大 128 回の relaxed load。

**止める／戻す規則**。

1. ゲート ON かつ witness が `1` のあいだは、**chunk 1 枚ぶんコピーして 20 ms 単位で sleep**（20 ms は
   `worker_loop()` の poll 刻み `:1166` と同一。新しい timeunit を発明しない）。
2. `.tmp` へ書き終えた byte はそのまま残す（**ロールバックしない**）。`.tmp` は `rename`（`publish_group()`
   `:650-679`）するまで誰からも見えないので、一時停止は 1 バイトの余費にもならない（§10.4 の
   all-or-nothing は「`rename` の前か後か」で決まり、書きかけの `.tmp` の長さでは決まらない）。
3. **`publish_group()`（rename）と `update_manifest()`（flock）の途中ではゲートを待たない**。
   rename の途中で止まると group の半分だけ見えている時間が延びるし、flock を持ったまま眠ると
   別ワーカー（Step 6 のマルチ蒸留）を寝かせる。
4. 飽き対策: 1 group 内でゲートに待たせた合計 ms が `FNX_L5_STAGE_GATE_MAX_WAIT_MS`（既定 20,000 ms）を
   越えたら、**witness が `1` でも通過する**（＝遅れても必ず昇格する）。witness が `-1`
   （serve loop が存在しない desk 実行・`sfnx` 以外 front end）の場合は常に通過。
5. `FNX_L5_STAGE_KBPS` との優先順位: **ゲートが 1 次、KBPS が 2 次**。hot のあいだは送る量 0 なので
   KBPS は効かず、quiet になってから KBPS が「quiet 中の送り速度」を決める。2 つを掛けた最悪値は
   `FNX_L5_STAGE_GATE_MAX_WAIT_MS × (group の枚数)` で決まる（16 枚 group なら最悪 ~320 s）ため、
   **group を始めたなら 4 枚ぶんまで通す**（`kGroupMinRun = 4`）優先も入れて、細かな往復を避ける。
6. ゲートはジョブを**落とさない**。`ear()`（`:219-291`）の asks も `dropped` 会計も 5b のまま
   （§10.3）で、gate は「いつやるか」だけを変える。

**OFF 契約**。`FNX_L5_STAGE` 未設定なら worker が存在しないので witness は読まれない（`:563` まで
到達しない）。`FNX_L5_STAGE_GATE=0` なら copy 内で witness を 1 回も読まず、5b
（`STAGE_MD5=f49c13b1c4528e67e69835ac25eb0f50`）と同一の手順で走る。

### 11.2 `DONTNEED` drain（page cache 圧迫の抑止）

**問題の正体**。1 枚の昇格は ① platter を 128 MiB 読む、② SSD へ 128 MiB 書く、③ 検証のために SSD の
コピーをもう 1 度 128 MiB 読む（`verify_bank()` `:598`）。つまり 1 枚あたり最大 384 MiB が page cache を
通る。`zero_boot.hpp:285-292` が記録した教訓（i_zb1: 12,831 tok で `VmSwap 6.51 GiB` / majflt 469,242）は
**「読み捨ての page cache が、engine 自身の 27.5 GiB token table を swap へ押出す」**というもので、
5b の Gate C（`s5b_vmswap` `5,444,220 -> 5,444,084 kB`）は退避がまだ回っていないので助かっているだけ
（§10.10 の残課題 2 番目）。

**どちらの側を返すか（ここが判断の中心）**。

- **HDD source fd**（`copy_member()` の `fd` `:506`）: この byte を誰も二度読まない（昇格が終われば
  platter 原本は archive として warm ではない）。したがって**読み進めたぶんから返す**。
  `posix_fadvise(fd, off, n, POSIX_FADV_DONTNEED)` を chunk ごとでなく **slice ごと**（既定 16 MiB）に
  呼ぶ。理由は 4f で実測した advise コストそのもの —— `posix_fadvise` は**呼び出し回数**で金がかかる
  （1 回 1.26 ms / `l4_bank_fill_test.cpp:1788`、`bank128.hpp:1421-1426` に同じ教訓）。16 MiB 刻みなら
  1 枚 8 回 ≈ 10 ms で、128 回 ≈ 160 ms にならない。
- **SSD destination**（`.tmp` と、`rename` 後の確定 `.bank128`）: ここは**返してはいけない**。昇格の
  目的は「次回以降の発火を SSD から読む」ことで、land した直後の行が page cache を失うと、得たい
  ご褒美（platter rotation の消滅）は消えないが**読む相手が SSD に代わって速度は落ちる**。
  そこで drain の対象は **LRU で退避候補になった stage 済みバンク**（`collect_staged()` `:770-815` が既に
  `clock_of()` / mtime で warmth を見ている）だけ。新着は `FNX_L5_STAGE_KEEP_MIB`（既定 128 = 1 枚ぶん）
  のウィンドウで必ず残す。
- **`sync_file_range` は採らない**。永続化の契約は `rename` 前の `fsync(out)`（`:574`）で既に成立して
  いる（読み直し CRC がそれに勝つ順は §10.4 のとおり）。`sync_file_range` を足すと dirty flush の
  順序だけ変わり、`promote: ... in T ms` の基準が変わって 5b の実測比較（7,439 ms / 2,013 ms）が
  読めなくなる。コスト対効果が悪い。
- **圧力が無いあいだは何もしない**。`zero_boot.hpp` の規律をそのまま移植する:
  `drain_on()`（`:429`）・`pressure_kib()`（`:418`）・`want_drain()`（`:381` / `:385`）・
  `swap_used_kib()`（`:331`）＝ MemAvailable と cgroup room の**狭い方**が floor を割ったときだけ。
  5c の floor は `FNX_L5_STAGE_DRAIN_FLOOR_MIB`（既定 4096 = `FNX_ZB_DRAIN_FLOOR_MIB` と同じ数字、
  `zero_boot.hpp:439`）で、数字を 2 箇所で発明しない。
- **整列**。`madvise` と違い file の `posix_fadvise` は page 整列を要求しないが、**近傍の行と同じ page を
  返したくない**という論点は `inner_pages()`（`zero_boot.hpp:298`）と同じ。source 側の slice は
  `kChunk`（1 MiB `:192`）の倍数で区切るので、次に読む byte と page を共有しない。stage 済みバンクを
  返す側は**ファイル全体**（`off = 0, len = 0`）ではなく、`clock_of()` で見た warmth の無い bank ファイル
  単位で呼ぶ（1 枚 = 1 コール）。
- 段階（レベル）を明記する: **L1 = source 側のみ**（hot path にコスト 0。まずここ）。
  **L2 = 圧力下で退避候補の stage 済みバンク**（hot path はその bank をもう読まない約束で効く）。
  **L3 = land 直後の新着を返す**（**採らない**: 昇格の目的を自分で潰す。判断は §11.6-1）。

### 11.3 退避時 `unlink` 窓の完全封鎖（2 フェーズ退避）

**今の窓（一次事実）**。`apply_evictions()` は

1. `::unlink(payload)` / `::unlink(idx)`（`l4_stage.hpp:855-856`）、
2. 台帳を書き換える（`update_manifest()` `:884-886`、`flock` 内 read-modify-write）、
3. `republish("evict")`（`:1044`）→ `adopt()` で memo が飛ぶ（`l4_bank.hpp:1343-1350`）

の順で、**1 と 3 の間（ms 規模）現行世代はまだ asset を `nvme` と答えている**。このあいだに行が解決すると:

- `route_row()`（`l4_bank.hpp:772-872`）は archive gate を通して `bank_open(path)`（`:703`）を呼ぶ →
  `Reader::open()` が **ENOENT**（`:716-720`）→ その行は GGUF 側へ落ちる（1 バイト一致契約は守られる）が、
  **`bank_open()` は断りを path 単位で run の寿命まで記憶する**（`:708-711` "a bank is opened once per run"、
  `row_state = 2` `:818`）。断りの Bank は次の `adopt()` で落ちる（`:1384` `if (!b->rd) continue;`）ので
  毒は世代 1 回ぶんだが、**counters（`refused disk` 相当）と `l4bank` 側の行の断りが、実際には存在しなかった
  競合で汚れる**。§10.5 に「cost であって wrong answer ではない」と書いたのはこのことで、5c はこれを
  構造的に出さない方へ振る。

**Phase A（台帳と世代を先に進める）**。

1. 台帳を `tier_hint: hdd` へ戻す `Rewire` は 5b が既に持っている（`:858-865`: `stat_path` = platter twin、
   byte は動いていないので `payload_crc64` はそのまま）。**その 1 手だけ実行して**、
2. `republish("evict")` で世代を進める。新世代はその行を **archive gate の拒否**で答える
   （`tier_catalog.hpp:111-134`）ので、**以降のどの解決も nvme path を名乗らない**。
3. ここで `adopt()` が走り、nvme lease は retired（`l4_bank.hpp:1386-1397`）。`ident_of_path()` が生きている
   実体を見れば「単に不要になった」扱いで idle TTL（既定 60 s / `FNX_L4_READER_IDLE_TTL_S`）へ移る。

**Phase B（`unlink` は後で、誰も読まなくなったときに）**。

- 退避対象は `PendingUnlink` の小さな固定リストへ積む（`kPendingUnlink = 32`、
  `{payload, idx, ledger, asset, bytes, gen_after, queued_ms}`）。**新スレッドは 0 本**で、
  既に走っている watchdog の `sweep()`（`l4_bank.hpp:1436-1460`）に相乗りする。
- 削除の条件は 2 つ同時:
  1. **世代が前に進んでいる**: `current_gen() >= gen_after`（`l4_stage.hpp:910-913`）。Phase A の
     `republish()` が返す前にリストへ載せるが、この条件がある限り旧世代の読み手が nvme path を解いた
     まま open しようとしている時間には消えない。
  2. **誰も読んでいない**: その path の lease の `refs == 0`。`ref_claim()`（`l4_bank.hpp:283`）は poison
     （`-1` への CAS）なので**まず `refs == 0` を read-only で見て**、通ったら close 済みを確かめてから
     `unlink` する（`ref_claim` を unlink 判定に流用しない）。
- それでも `refs > 0` のまま `FNX_L5_STAGE_UNLINK_WAIT_MS`（既定 2,000 ms）を過ぎたら、**強制はせず
  次の sweep へ回す**（実体を余分に置くコストは quota に見えるが、reader を壊すコストより安い）。
  POSIX なので `unlink` 済み inode を持つ reader はそのまま `pread` できる —— 安全性ではなく
  「新規 open を出さない」ことが目的だと §11.0 の表に書いておく。
- **Phase A が失敗したら `unlink` は一度も起きない**（fail-closed）: 壊れ manifest で
  `update_manifest()` が落ちれば（`:692-695`）世代も動かないので、リストには載せず、stage 済みバンクは
  SSD に残り台帳は `nvme` のまま。今の 5b はここで「byte は消えた / 台帳は書き換わった / 世代は動いて
  いない」という半端な形になりうる（§10.5 の窓より悪い副作用）。
- **ロック順序（デッドロック非発生の証明）**。順序は 5b のまま一切 nesting を増やさない:
  `flock(<manifest>.lock)`（`update_manifest()` の中で取得・解放 `:681-691`）→ `reload_mutex()`
  （`l4_reload.hpp:99`）→ `l4bank::State::mu`（`adopt()` `:1338`）→ `reclaim_mu()`
  （`l4_catalog.hpp:702`、`retire()` `:776` / `reclaim()` `:786`）。Phase B は `sweep()` の
  `s.mu` を**手放したあとで** `unlink` を実行する（pending リストは `s.mu` の下でコピーし、`unlink` は
  lock の外）。よって「hot path が `s.mu` を待っているあいだ drive call が走る」こともない。
- **クラッシュ／再起動後の孤立ファイル**。SSD 側に残った「どの台帳も名乗らない `.bank128`」は
  `collect_staged()`（`:770-815`）が台帳の名前から探すので**quota 会計から完全に見えない**。
  5c の扱いは: `FNX_L5_STAGE` が立っている boot で 1 行数える
  （`fnx: l4stage: boot: N orphan(s) M MiB`）、**自動削除はしない**（§11.6-3）。ただし `.tmp.<pid>.<n>`
  名前空間（`:464`）は 5c の所有物なので、同じ pass で 1 run ぶん古ければ消してよい（公開済みバンクと
  名前が衝突しないことは `discard_group()` `:634-649` の論証と同じ根拠）。platter 原本は絶対に消さない
  （`:45-47` / `bank_split.hpp:864-866`）という 5b の規律はそのまま。

### 11.4 ノブ設計・既定値互換・後方互換

| ノブ（案） | 既定 | 単位・範囲 | OFF / 未設定時 |
|---|---|---|---|
| `FNX_L5_STAGE_GATE` | `1`（案 A / §11.6-1） | `0` / `1` | `0` なら witness を 1 回も読まず、5b と同一手順 |
| `FNX_L5_STAGE_GATE_MAX_WAIT_MS` | `20000` | `0`..`600000` | `0` = ゲート実質 OFF（chunk ごとに即通過） |
| `FNX_L5_STAGE_DRAIN` | `1`（案 A / 圧力ゲート付き） | `0` / `1` | `0` なら `posix_fadvise` 1 回も呼ばない |
| `FNX_L5_STAGE_DRAIN_SLICE_MIB` | `16` | `1`..`256` | source 側 advise の間隔（回数がコストなので coarse） |
| `FNX_L5_STAGE_DRAIN_FLOOR_MIB` | `4096` | MiB（`FNX_ZB_DRAIN_FLOOR_MIB` と同じ既定） | 圧力が無いと drain しない下限 |
| `FNX_L5_STAGE_KEEP_MIB` | `128` | MiB（1 枚ぶん） | L2 drain が絶対に落とさない新着ウィンドウ |
| `FNX_L5_STAGE_EVICT_PHASE` | `1`（案 A / §11.6-2） | `0` / `1` | `0` = 5b の unlink-first を保持（A/B 比較用） |
| `FNX_L5_STAGE_UNLINK_WAIT_MS` | `2000` | `0`..`600000` | 超過でも強制 unlink せず次回 sweep へ |
| `FNX_L5_STAGE_ORPHANS` | `1` | `0` / `1` | boot 時の孤立ファイル 1 行報告のみ（削除しない） |

- 読み所は既存 4 ノブ（`FNX_L5_STAGE` / `_MIN` / `_QUOTA_MIB` / `_KBPS` / `_FLOOR_MIB`、`:94-147`）と
  同じ門の内側だけ。**`FNX_L5_STAGE` が空なら 1 回も `getenv` を読まない**（5b の OFF 契約 §10.2 と同じ
  形を維持する）。
- **`/v1/l2/status` のキー集合は不変**。INFO 能力列（`tools/sfnx.cpp:1634-1640`）に新しい word を
  足さない（5a の `l4_reload=1` のように「門が開いているときだけ」ですら足さない）。管理口も増やさない
  （昇格は発火駆動で、制御口に意味が無い）。
- **ログの追加位置**（Step 5b 既存パーサ非破壊）: `say()`（`:919-944`）は totals の末尾
  `platter read K bank(s) P MiB in T ms` の**直後**、` -- <why>` の**前**にだけ列を足す。

  ```
  ... platter read K bank(s) P MiB in T ms; gated N (P ms paused), drained S MiB (src s, shelf r),
      unlink pending U, orphans O -- <why>
  ```

  既存の `asked / groups / promoted / refused (crc, disk, cap) / skipped / retried / evicted /
  dropped / republish / platter read` の**スペルと順序は一切変えない**。`s5b_facts` /
  `s5b_stage_line_facts` は名前付き token を左から読むので、末尾追加は既知チェックを壊さない
  （壊れたら 5b 側の runner を直すのではなく、列の位置を直す）。`l4reload::say()` 側は変更しない
  （Phase B の unlink は reload ではないので対の行を出さない）。

### 11.5 Gate A / Gate B / Gate C（`--step5c-only`）検証計画

**Gate A（CPU 単体・`CUDA_VISIBLE_DEVICES=""`）**。`tools/l5_stage_test.cpp` に case を足す
（または `l5_stage_c_test.cpp` を分け、`CMakeLists.txt` に 1 行）。

| # | case | 言明 |
|---|---|---|
| 1 | `gate_pauses_and_resumes` | witness を `1` に張って昇格させ、hot のあいだは**送られた byte が増えない**こと、quiet 後は同じ 50 行が 1 バイト同じで答えること、ロールバックしていないこと（`.tmp` の長さが単調） |
| 2 | `gate_unknown_never_waits` | 誰も publish していない（witness `-1`）desk 実行では 5b と同じ手順で終わり `gated 0` |
| 3 | `gate_max_wait_bounds` | hot 固定でも `FNX_L5_STAGE_GATE_MAX_WAIT_MS` + ε 以内に昇格が着地し、ジョブは落とされない（asks は台帳に残る） |
| 4 | `evict_two_phase_no_enoent` | 8 スレッドが stage 済みバンクを `pread` している横で quota 退避を走らせ、**`open` / `pread` の ENOENT 0 件**、読めた byte は全部一致、Phase B 後は実体が消え、答えは archive 拒否（GGUF）に戻る |
| 5 | `evict_phase_a_refusal_keeps_bytes` | Phase A の台帳書き換えを壊し（不正 manifest）→ **`unlink` 0 回**・SSD に実体が残る・台帳は `nvme` のまま・`gen` 不変（fail-closed） |
| 6 | `drain_calls_are_counted` | 圧力を強めて drain ON のとき advise 回数が `ceil(bytes / slice)` と等しいこと、OFF では **0 回**（4f の教訓 = 回数がコスト） |
| 7 | `drain_keeps_a_landed_bank` | land したばかりのバンクは keep ウィンドウ内なので drain 対象にならないこと（kernel の内部ではなく LRU リストの実測で言明する） |
| 8 | `pending_unlink_sweep` | Phase A の時点で `refs > 0` の lease があっても unlink は遅延し、reader が降りて 1 回の `sweep()` で実体が消えること（5a の test 同様に desk が `sweep()` を手で回す） |
| 9 | ASan + UBSan | 全 case で 0 行（witness と pending リストという新共有 object 2 本が狙い） |
| 10 | TSan | case 4 / 8 / 1 で 0 行（copy thread と reader、sweep と unlink の順序） |
| 11 | 変異チェック | (a) `current_gen() >= gen_after` を外す / (b) `refs == 0` 判定を外す / (c) ゲート上限を外す / (d) Phase A より前に unlink する（5b の順へ戻す）/ (e) keep ウィンドウを外す —— それぞれ指定 case を FAIL させる。不発が出たら正直に「不発」と書く（5b の `m_verify_reread_off` / `m_ledger_agreement_off` の扱いが§10.7 の先例） |

**Gate B**。5c は `.hpp` と `tools/sfnx.cpp` のみで **`.cu` / `.cuh` 非接触**の予定のままなら、
`cuobjdump --dump-resource-usage -arch sm_75` は `logs/tmp/s3i_res.txt`（7,533 行 / 3,542 シンボル）と
**差分 0 行**・ELF `sm_75 34 / sm_120 35 / sm_120a 1` 不変。新規カーネル 0。

**Gate C（ランナー `--step5c-only` / Run 15a・15b / 見積もり 4〜6 分）**。`--step5b-only` の
実行範囲（§10.11 の 2 本目で作ったもの）に Run 15 を足した形。`run/20261224-130203` の Run 14a/14b は
13:02:03 → 13:07:15（**5 分 12 秒**、2 boot 各 88 s + probe 2 本 + det 3 本）なので、15a/15b を足すと
**約 8〜9 分**、Run 14 を省いて 15a/15b だけなら **4〜6 分**に収まる（det の greedy near-tie WARN は
5b と同じ前提）。合否基準:

- `s5c_off_quiet`（15a / `FNX_L5_STAGE` 未設定）: `l4stage:` 印字 0 行・`drained` 列も `gated` 列も
  出ない。**strace / ptrace は 8010 に載せない**ので、advise 回数はエンジンの印字列と Run ローカル
  ディレクトリの inode 差分で確認する。
- `s5c_promote`（15b）: `promote: ok=1` が 1 行以上、`gated N (P ms paused)` の `P` が
  **det 実行中（8010 が decode しているあいだ）に 0 より大きい**こと。窓が完全に空いている時間で
  走る Run 14b 型では `gated 0` が正しいので、**昇格を decode と重ねる probe**（greedy 生成中に
  `s5b_trap_refused` と同じ 1 行を発火させる）を必ず入れる。
- `s5c_evict_two_phase`: `evict` 行の**あとに** payload の inode が消える順序を機械で見る
  （`gen A -> B` の採取が先 / payload `stat` が後）。Phase A の `gen` 変化と Phase B の inode 変化を
  別々に採取する（5b の `s5b_ledger_flipped` で学んだ「boot 前採取」の規律を守ったうえで、
  **順序判定は 2 つの独立サンプル**にする）。
- `s5c_no_enoent`: 退避中〜退避後の hot path（greedy 1 本）で `refuse` 行が増えないこと、
  `banks_active` が 48/48 に戻る（席を落としていない）こと。
- `s5c_unlink_pending` / `s5c_orphans`: `unlink pending` が最終 0、`orphans` 列が実測の孤立枚数と一致。
- `s5c_vmswap`: 昇格 2 枚ぶんを退避とセットで回した Run で `VmSwap` 増が 5b 相当以下であること
  （drain の効果はここでしか見えない。WARN が出たら §11.2 の floor を上げるのではなく L1/L2 の
  呼び出し位置を見直す）。

### 11.6 確定した 3 点（2026-12-24 の承認 / いずれも**案 A**）

上の 3 点は 2026-12-24 の承認で**いずれも案 A**に確定した。小案（B / C）は判断根拠として残し、実装は §11.7 のとおり。

1. **位相ゲートと drain の既定値 → 案 A。** `FNX_L5_STAGE_GATE=1`・`FNX_L5_STAGE_DRAIN=1`（圧力ゲート付き）を
   `FNX_L5_STAGE` の**内側**の既定に置く。門そのものは従来どおり `FNX_L5_STAGE` が空なら完全 OFF（1 回も `getenv`
   を読まない）なので、これまでに boot した全 run の 1 バイトは動かない。Run 14（5b）の `in T ms` 期待値は窓の混雑
   が変わるぶん動きうるため、**5b と同一手順へ戻す switch を 3 本残した**（`FNX_L5_STAGE_GATE=0`
   `FNX_L5_STAGE_DRAIN=0` `FNX_L5_STAGE_EVICT_PHASE=0`）。実機 A/B は同一ビルドでできる。
2. **Phase B の `unlink` → 案 A。** 新しいスレッドは足さず、5a の reload watchdog が回す `sweep()` の末尾で
   `current_gen() >= gen_after` と lease の `refs` の降りを確認してから消す（SSD の空きは ms〜1 s で戻る）。
3. **孤立 `.bank128` → 案 A。** 自動削除せず、boot 時に 1 行で枚数と MiB を報告するだけ。ただし 5b 自身が名前へ
   pid を刻んだ `.tmp.<pid>.<n>` は**その pid が死んでいるときだけ**掃除する（§11.7.5）。

### 11.7 Step 5c as-built（2026-12-24 実装 / 載せた場所と実測）

#### 11.7.1 変更面（CUDA は 1 行も触っていない）

`git diff --stat` = **4 files changed, 1446 insertions(+), 17 deletions(-)**

| ファイル | 差分 | 5c が載った場所 |
|---|---|---|
| `engine/src/split/src/l4_stage.hpp` | +706 | switch 9 本 `:155-249`・位相 witness `:319-377`・drain `:379-475` / `:1441-1444`・pending 台帳 `:1059-1151`・2 フェーズ退避 `:1199-1352` と `:1397-1456`・1 行 `:1461-1498`・孤立報告 `:1500-1587`・worker / sweep 相乗り `:1804` `:1844` `:1888` |
| `engine/src/split/src/l4_bank.hpp` | +63 | `SweepTail` 受け口 `:1470-1472`・`path_quiet()` `:1478`・`path_pin()` / `path_unpin()` `:1494` / `:1504`・`call_sweep_tail()` `:1540`・watchdog 相乗り `:1552` と停止直前の最後 pass `:1557` |
| `engine/src/split/tools/sfnx.cpp` | +8 | 位相 witness `:1327`（serve loop・`quiet` は `:1323` で確定）と boot 孤立報告 `:1654`（stage 門の内側） |
| `engine/src/split/tools/l5_stage_test.cpp` | +686 | case 10 本（`:1121`〜`:1722`、table `:1782-1793`） |

`.cu` / `.cuh` は 0 行。新規 CUDA stream・event 0、Graph 非接触も Gate B の **`raw_diff_lines=0`**（§11.7.8）で機械確認した。

#### 11.7.2 位相ゲート（§11.1 のとおり）

- witness は `phase_slot()`（`l4_stage.hpp:328`）の `atomic<int>` **1 本だけ**。`-1` = 未 publish（desk 実行・
  `sfnx` 以外の front end・最初の境界前）で **絶対に待たない**、`0` = quiet、`1` = hot（`:324-326`）。
- 書き手は serve loop の `sfnx.cpp:1327` で、`quiet = !any_decoding()`（`:1323`）を決めた直後。門が閉じていれば
  `stage_armed()`（`l4_stage.hpp:109`）1 回の test で終わる。コストは境界あたり relaxed store 1 回・ロック 0。
- 読み手は `gate_pause()`（`:360`）で、**呼び口は `copy_member()`（`:775`）の 1 MiB chunk 境界 1 箇所**（`:835`）。
  `publish_group()`・`flock` 保持中・CRC の読み直しには入らないので、**rename と manifest 更新は絶対に待たない**。
- step は 20 ms（`kGateStepMs` `:343`。worker の既存 poll tick と同じ目盛にして、2 本の待ちをズレさせない）。
  group の**先 4 chunk（4 MiB）は素通し**（`kGroupMinRunChunks` `:349` / `:363`）。根拠は run/20261224-130203 の
  2,013 ms 完走（§10.11）で、drive がすでに追込んでいる区間に chunk ごとの hand-off を払う価値が無いと実測で見た。
- 上限は **group あたり**（`GateNote` `:353`・`run_group()` の `GateNote gn;` `:1702`）で
  `FNX_L5_STAGE_GATE_MAX_WAIT_MS`（既定 20,000 ms / cap 600,000 ms、`:172`）。超過では **待つのをやめて送る**
  （`:364` = "late beats never"）ので **ジョブ破棄 0**（asks は台帳に残ったまま）。
- 5b の自前スロットル `FNX_L5_STAGE_KBPS`（`throttle()` `:639-646`）はそのままで 2 次。優先順位は**位相ゲート → KBPS**。

#### 11.7.3 `DONTNEED` drain（§11.2 のとおり）

- **source（platter fd）だけ**を進行中に返す。`advise_cold()`（`:379`）が `POSIX_FADV_DONTNEED` を打ち、`errno` で
  成功した call だけを計上する（断られた advise は hint であって copy の形は変わらない）。間隔は
  `FNX_L5_STAGE_DRAIN_SLICE_MIB`（既定 16 MiB / cap 256、`:190`）で **slice ごと**（`:838-841`）＋端数を最後に 1 回
  （`:857-858`）。128 MiB なら 8〜9 回。**advise は回数がコスト**（1.26 ms/回 = §9.2 の教訓、
  `tools/l4_bank_fill_test.cpp:1788`）なので coarse にしている。
- **SSD 側は落とさない**（`.tmp` への write と、land 直後の読み直しに advise しない）。§11.2 と同じ理由:
  昇格したバンクを次に読む窓のためにコピーしたのだから、そこ（work drive 側）の page を冷やすのは本末転倒。
- work drive（shelf）の page を落とすのは **退避 victim だけ**・**圧力があるときだけ**。ゲートは
  `shelf_pressure()`（`:461`）で `zero_boot.hpp` の規律をそのまま（MemAvailable と cgroup limit の狭い方、
  `read_number_file()` `:388`）。下限は `FNX_L5_STAGE_DRAIN_FLOOR_MIB`（既定 4096 MiB、`:203`）。打ち口は
  `reap_pending()` の unlink 直前（`:1441-1444`）で、**5b の unlink-first では届かなかった位置**。
- `sync_file_range` は不採用（§11.2 の方針どおり。page を返すだけで write-back の約束はしない）。

#### 11.7.4 2 フェーズ退避と pending unlink（§11.3 / §11.6-2 のとおり）

- **Phase A** = `apply_evictions()`（`:1285`）。two_phase のとき **`unlink` をしない**（`:1290-1293` でスキップ）し、
  manifest を `tier_hint: hdd` へ戻す `update_manifest()`（`:1315`）を先に走らせる。1 本でも失敗そこで return なので
  **`unlink` 0 回・SSD の実体不変・台帳は `nvme` のまま・世代不変**（case `evict_phase_a_refusal_keeps_bytes` 実測）。
- Phase A が済んだら `republish("evict")`（`:1687`）で世代を進める = 新しい行は archive 拒否へ戻る。その窓番号を
  `stamp_pending_gen(ev_to ? ev_to : ev_from + 1)`（`:1691` / 実装 `:1144`）でキューへ刻む。republish 未 bind（0）の
  ときは「次の世代」を刻み、待ちの側で解ける（engine は自分の境界で台帳を読み直す）。
- **pending 台帳**は `PendingUnlink` の**固定 32 枠**（`:1062-1068`）で、`queue_unlink()`（`:1101`）が積む。満杯は
  拒否ではなく「最も古い枠を今落とす」（台帳はすでに名乗っていないので、リスクは決定中の行が握る参照だけ）。
- **Phase B** = `reap_pending()`（`:1397`）。**先に `l4cat::reclaim()` を回してから**（`:1404`）4 条件を見る:
  1. `current_gen() >= gen_after`（Phase A がまだ着地していなければ待たせる）;
  2. `l4cat::pending() == 0`（世代の guard が全部降りた）なら即、残っていれば
     `FNX_L5_STAGE_UNLINK_WAIT_MS`（既定 2,000 ms / cap 600,000、`:236`）を過ぎた枠だけ（待ち越しは **強制**として
     `unlink_forced` に計上する。§11.4 の「次回 sweep まで」から **as-built で changed**、下の注）;
  3. `l4bank::path_quiet()`（`l4_bank.hpp:1478`）= fill 中の行が通っているなら待たせる（claim 済み `-1` は quiet）;
  4. 現行台帳が同じ path を取り戻していたら `unlink` せず **cancel**（`path_named_by_current()` `:1364` / `:1434`、
     `unlink_cancelled` に計上）。
  `unlink` は payload / idx のペアで、**すべて `State::mu` の外**（`:1430-1455`）。
- **相乗り先は既存 watchdog**（§11.6-2 案 A / 新規スレッド 0 本）: `l4bank::bind_sweep_tail(&reap_pending)`
  （`:1844`）→ `call_sweep_tail()`（`l4_bank.hpp:1540`）が `watchdog_loop()` の `sweep()` 末尾（`:1552`）と、停止直後の
  最後 pass（`:1557`）で呼ぶ。worker 側は pass の末尾（`:1804`）から直接呼ぶので、reload 門が閉ている run でも
  実体は残らない。stop 時に unbind（`:1888`）と witness の `-1` 戻し（`:1884`）。
- worker pass の末尾で呼ぶ理由をコードへ残した（`:1800-1803`）: group が死ぬまで持つ `l4cat::Guard` が `pending()` を
  0 にしないので、group の内側で reap すると全枠が timeout まで待つことになる。
- ロック全順序（`:1076-1079` に明記）: **`flock` → `reload_mutex()` → `State::mu` → `reclaim_mu()`**。`pending_mu()` は
  `reap_pending()` で先に取って**ファイル call の前に捨てる**（`:1413` / `:1428`）ので、この順序に割込む窓は無い。
- **§11.4 からの as-built 差分（正直に）**: `FNX_L5_STAGE_UNLINK_WAIT_MS` 超過は「強制 unlink せず次回 sweep へ」では
  なく、**待ちを捨てて unlink する**（`unlink_forced` 計上）。fd を残した reader は unlink 後も同じ byte を読める
  （unlink は open fd を殺さない）ので、quota の見かけの空きを 60 s 遅らせる案 B の欠点を取らない。fill 中の行
  （条件 3）は引き続き絶対に消えない。
- クラッシュ／再起動: 台帳が名乗らない実体は §11.7.5 の boot 報告に出て、削除はされない。`.tmp` は pid 確認つき。

#### 11.7.5 孤立ファイルの boot 報告（§11.6-3 案 A）

- `report_orphans()`（`:1509`）を `sfnx.cpp:1654` で **1 回だけ**（`start()` の直後・stage 門の内側）。
- 数えるのは、catalog が見える全 manifest（drop-in shard manifest も同じ足で辿る）が名乗らない `.bank128`
  （`:1546-1557`）。1 枚ぶん 128 MiB の重みなので、1 行で報告して operator に返す（案 A）。
- `.tmp.<pid>.<n>` は別物: 名前が自分の pid を刻んでいるので、`/proc/<pid>` が無いものはこの header の残骸
  （= `publish_group()` が生きていれば消していたもの）とみなして消す（`:1570-1573`）。生きている pid のものは
  他人の in-flight なので触らない。
- 印字は孤立 0 件・残骸 0 件のとき **0 行**（`:1580-1582`）。出るときは 5b と同じ `say()`（`:1586`）:

  ```
  fnx: l4stage: boot: ok=1 1 orphan bank(s) 128 MiB, 0 stale .tmp removed in 0 ms: gen 0 -> 0; totals ...
  ```

#### 11.7.6 ノブ（実測の既定値）

| ノブ | 既定 | 実装 | 効く場所 |
|---|---|---|---|
| `FNX_L5_STAGE_GATE` | `1` | `:164` | `gate_pause()` が witness を読むかどうか |
| `FNX_L5_STAGE_GATE_MAX_WAIT_MS` | `20000`（cap 600000） | `:172` | group あたりの待ち上限 |
| `FNX_L5_STAGE_DRAIN` | `1` | `:183` | source advise と shelf advise の両方 |
| `FNX_L5_STAGE_DRAIN_SLICE_MIB` | `16`（cap 256） | `:190` | source の advise 間隔 |
| `FNX_L5_STAGE_DRAIN_FLOOR_MIB` | `4096`（`FNX_ZB_DRAIN_FLOOR_MIB` と同じ既定・同じ意味） | `:203` | shelf 側の圧力下限 |
| `FNX_L5_STAGE_KEEP_MIB` | `128`（1 枚ぶん） | `:217` | victim 選定の keep window（`keep_window_count()` `:1199`）と drain 境界 |
| `FNX_L5_STAGE_EVICT_PHASE` | `1` | `:228` | `0` で 5b の unlink-first へ戻る（A/B 用） |
| `FNX_L5_STAGE_UNLINK_WAIT_MS` | `2000`（cap 600000） | `:236` | pending の待ち窓 |
| `FNX_L5_STAGE_ORPHANS` | `1` | `:247` | boot 孤立報告 |

9 本すべて **`FNX_L5_STAGE` の内側**で読む（門が閉じていれば `getenv` 0 回・`l4stage:` 印字 0 行）。既存の
`FNX_L5_STAGE` / `_MIN` / `_KBPS` / `_QUOTA_MIB` / `_FLOOR_MIB` はそのまま据え置き。

#### 11.7.7 1 行ログの追加列と後方互換

`say()`（`:1461`）は 5b の 12 列の末尾 `platter read K bank(s) P MiB in T ms` の**直後**・` -- <why>` の**前**に
5 群を足す（`:1465-1470`）:

```
; gated N (P ms paused), drained src S MiB (s call(s)), shelf R MiB (r call(s)),
  unlink pending U (V done, W forced, Z cancelled), orphans O
```

- 5b 側が grep する token（`asked` / `groups` / `promoted` / `refused (crc, disk, cap)` / `skipped` / `retried` /
  `evicted` / `dropped` / `republish` / `platter read`）のスペルと順序は 1 バイトも変えていない。`s5b_facts` は
  名前付き token を左から読むので末尾追加は壊れない — mock の `s5c_parser_compat_on_5c_line` が **5c の行から 5b
  の 20 field をそのまま読める**ことを機械で確認した（§11.7.9）。
- `/v1/l2/status` のキー集合は不変。INFO の能力列（`tools/sfnx.cpp:1634-1644`）に新しい word は足していない
  （`l4_stage=` も `l4_gate=` も出さない）。管理口も増やしていない（昇格は発火駆動で、制御口に意味が無い）。
- **`pread_ms` の注記（Step 4f から続いている仕様）**: 並列充填時はスレッド累計時間であり、wall 時間ではない
  （§10.11 と同じ。5c の `gated` 列も同様に**累積 paused ms** で、wall の待ち時間ではない）。

#### 11.7.8 Gate A / Gate B 実測（2026-12-24 / GPU 非接触・`CUDA_VISIBLE_DEVICES=""`）

**Gate A**

| 検査 | 実測 | 記録 |
|---|---|---|
| C++ 全テスト（standalone `g++ -Wall -Wextra -O1`・47 本） | `cpp_tests=47 pass=46 fail=1 build_diag_total=0`（fail は `card_check_test` の GPU 要り既知）。`l5_stage_test: 17 cases` は **17/17 ok** | `logs/tmp/s5c_gateA_cpp.txt` |
| ASan + UBSan（`l5_stage_test` 全 17 case を 1 process ずつ） | `build_rc=0 build_diag=0 run_rc=0` / error **0 行**（`ok` 17 本） | `logs/tmp/s5c_gateA_asan.txt`, `logs/tmp/s5c_asan/run.txt` |
| TSan（4 case） | `threads_read_while_staging` / `evict_two_phase_no_enoent` / `pending_unlink_waits_then_goes` / `gate_pauses_and_resumes` すべて `run_rc=0` / warning **0 行** | `logs/tmp/s5c_gateA_tsan.txt` |
| 変異チェック（10 種 / 元へ戻して gate を回し直した） | **10/10 caught**（下表） | `logs/tmp/s5c_gateA_mutate.txt` |
| Python 全スイート（engine 窓・tier・serve・画像） | 10 suites / 320 tests / 失敗 0（1 suite に `skipped=1` を含む） | `logs/tmp/s5c_gateA_py.txt`, `logs/tmp/s5c_py_all.log` |
| `python3 tools/check --only docs` | 7 passed / 0 failed | この節執筆時に再実行し、全 pass を確認 |

case 10 本（§11.5 の計画 1〜8 に対応。計画の `pending_unlink_sweep` は **`pending_unlink_waits_then_goes`** の名で実装した）:

| case | 実装 | 言明 |
|---|---|---|
| `gate_pauses_and_resumes` | `:1121` | hot のあいだ送る byte が増えず、quiet へ戻れば同じ 50 行が 1 バイト同じで答え、ロールバックしていない（`.tmp` の長さが単調） |
| `gate_unknown_never_waits` | `:1189` | witness を誰も publish していない desk では 5b と同じ手順で終わり `gated 0` |
| `gate_max_wait_bounds` | `:1229` | hot 固定でも上限 + ε 以内に昇格が着地し、ジョブは落とされない（asks は台帳に残る） |
| `evict_two_phase_no_enoent` | `:1271` | 8 thread が stage 済みバンクを `pread` している横で quota 退避。**`open` / `pread` の ENOENT 0 件**、読めた byte は一致、Phase B 後は実体が消え答えは archive 拒否へ戻る |
| `evict_phase_a_refusal_keeps_bytes` | `:1377` | Phase A の manifest 書き換えを壊すと **`unlink` 0 回**・SSD に実体残置・台帳は `nvme`・世代不変 |
| `drain_calls_are_counted` | `:1459` | advise 回数が `ceil(bytes / slice)` と一致し、OFF では **0 回** |
| `drain_off_is_silent` | `:1511` | `FNX_L5_STAGE_DRAIN=0` の run の列は `drained src 0 MiB (0 call(s))` |
| `drain_keeps_a_landed_bank` | `:1551` | land したばかりのバンクは keep window なので victim にも drain 対象にもならない |
| `pending_unlink_waits_then_goes` | `:1629` | `refs > 0` の reader が降りるあいだ unlink は遅延し、reader が返った後の 1 回の `sweep()` で実体が消える |
| `boot_orphans_are_reported` | `:1722` | 台帳が名乗らない `.bank128` を 1 行で報告し、**消していない** |

| 変異 | 外した歯 | caught | FAIL を出した case |
|---|---|---|---|
| `m5c_gate_never_waits` | `phase_now() != kPhaseHot` の早期 return | **1** | `gate_pauses_and_resumes` |
| `m5c_gate_no_ceiling` | `spent_ms >= gate_max_wait_ms()` の上限 | **1** | `gate_max_wait_bounds` |
| `m5c_drain_off` | slice 単位の source advise | **1** | `drain_calls_are_counted` |
| `m5c_drain_tail_off` | 端数分の tail advise | **1** | `drain_calls_are_counted` |
| `m5c_one_phase` | 2 フェーズ判定（常に unlink-first へ） | **1** | `pending_unlink_waits_then_goes`, `evict_two_phase_no_enoent` |
| `m5c_no_cancel` | `path_named_by_current()` の cancel | **1** | `pending_unlink_waits_then_goes` |
| `m5c_ignore_refs` | `path_quiet()` の参照待ち | **1** | `pending_unlink_waits_then_goes` |
| `m5c_reap_never` | pending 枠の回収そのもの | **1** | `pending_unlink_waits_then_goes`, `evict_two_phase_no_enoent` |
| `m5c_window_all` | keep window の break（全枠 victim 化） | **1** | `drain_keeps_a_landed_bank` |
| `m5c_orphan_delete` | 台帳が名乗る leaf を飛ばす判定 | **1** | `boot_orphans_are_reported` |

**Gate B**（`logs/tmp/s5c_gateB.txt`）

- `build_rc=0`・`build_warning_lines=0`・`build_error_lines=0`
- `cuobjdump --dump-resource-usage -arch sm_75` = **7,533 行**、基準 `logs/tmp/s3i_res.txt` と **`raw_diff_lines=0`**・
  シンボル `3542 -> 3542`（added 0 / changed 0 / gone 0）
- ELF arch 別セクション `sm_75 = 34` / `sm_120 = 35` / `sm_120a = 1`（不変）
- **新ビルド MD5 `415302fe7f0a134ac74e3962389d7d96`**（`build_sm75/src/split/strata-split-2`）
- 出荷 `engine/strata-split-2-sm75` = **`443db65350dbde071a851c9350f419be`** のまま（非接触）

#### 11.7.9 ランナー（`--step5c` / `--step5c-only`）と実機 Gate C

- helper 群 `:2114-2442`（`s5c_col_facts` 11 field / `s5c_evict_facts` 8 field / `s5c_verb_evict` / `s5c_boot_lines` /
  `s5c_wait_evict` / `s5c_wait_gone` / `s5c_count_orphans` / `s5c_off_verdict` / `s5c_gate_verdict` /
  `s5c_drain_verdict` / `s5c_two_phase_verdict` / `s5c_pending_verdict` / `s5c_orphan_verdict` /
  `s5c_archive_verdict` / `s5c_scenario_verdict` / `s5c_flipped_hdd` / `s5c_ledger_hdd_count`）。
- 退避の部屋は Run 15 が **台帳から計画**する（`make_s5c_staged.py` 新設 / `s5c_plan` `:2243` / `s5c_restore_staged` `:2253`）。
  quota を直渡しすると 1 枚ぶんと staged の関係が台帳と食い違ってコピー前へ `cap` で戻る（§11.8.2 の原因 A）。
- **Run 15a**（`:5145` / `s5coff`・`FNX_L5_STAGE` 未設定）: `s5c_off_quiet`（`l4stage:` 印字 0 行）・
  `s5c_off_no_write`（inode・mtime_ns を **boot 前**に採取して差分 0）・`s5c_off_orphan_report`（孤立報告 0 行）。
- **Run 15b**（`:5182` / `s5con`・`FNX_L5_STAGE=1` + `MIN=1` / `QUOTA` は計画値（staged と同じ MiB = 1 枚ぶん以上で
  `staged + 1 枚ぶん` 未満）/ `KEEP 128 MiB` / drive 下限 2048 MiB / slice 16 MiB / ゲート上限 20000 ms /
  `FNX_L2_DEMOTE_RAM_FLOOR_MIB`）:
  `s5c_assets` / `s5c_ledger_verify` / `s5c_scenario` / `s5c_new_columns` / `s5c_parser_compat_for_free` /
  `s5c_promote_ok` / `s5c_gate_state` /
  `s5c_drain_src` / `s5c_evict_two_phase`（Phase A の世代進行と Phase B の inode 消失を**別サンプル**で採取）/
  `s5c_unlink_pending` / `s5c_orphans` / `s5c_archive_back` / `s5c_banks_after` / `s5c_vmswap`。
- `STAGE_MD5` を **`415302fe7f0a134ac74e3962389d7d96`** へ同期（`--step4a/4b/4c/4d/5a/5b/5c` の stage はすべて最新ビルドへ
  貼るという §8.7 / §10.9 の前例どおり）。`SHIP_MD5` は **`443db65350dbde071a851c9350f419be`** のまま。
- 検証（GPU 非接触）: `bash -n` RC=0、`--step4a/4b/4c/4d/5a/5b/5b-only/5c/5c-only --dry-run` の 9 本すべて
  **WARN 0 / FAIL 0**（PASS 20 = 4a/4b/4c/5b-only/5c-only、PASS 28 = 4d/5a/5b/5c）、`mock/mock_check.sh` **RC=0**
  （109 関数を実呼び / 未定義変数 0 件 / 判定向き 375 件すべて一致）。
- 実機 Gate C の往復と、そこで割れた 2 原因（quota 配線・孤立枚数の計数規則）は **§11.8** に書いた。割れた 2 原因を
  根治した 3 本目が **`PASS 48 / WARN 5 / FAIL 0`** で通った（確定記録は **§11.8.3**）。手元確認:

  ```
  bash logs/tmp/gatec_step1/run_gatec_step1.sh --step5c-only   # Run 15a / 15b だけ / 約 5〜6 分
  bash logs/tmp/gatec_step1/run_gatec_step1.sh --step5c        # Run 1..15b のフル累積
  ```

### 11.8 実機 Gate C の往復（`run/20261224-182454` → `-192044` → `-211049`）とランナー根治（2026-12-24）

#### 11.8.1 `run/20261224-182454` — Run 15b が env なしで起動していた（FAIL 6）

- `[gatec] boot s5con: env []` で `FNX_L5_STAGE=1` が 1 つも渡らず、Run 15b が 420 s で切れた。env は今のランナーで
  `run_gatec_step1.sh:5183-5190` に 15 個（`ZB128_L4A` + 帰化条件 + 5c ノブ）の完全集合として明示してあり、`mock` 側が
  静的に env の同一論理行渡しと `FNX_L4_CATALOG=` / `FNX_L5_STAGE=1` の受信を確認する（`mock/mock_check.sh:1155-1250`）。
- `run_gatec_step1.sh:5099` の `THRC` 未定義で `set -u` が Run 15b の途中でプロセスを切っていた（Run 14 の変数名を
  そのまま踏んでいた）。今は Run 15 専用で、`THRB`（`:5154`）・`THRC`（`:5193`）を初期化してから読んでいる。
- `s5c_archive_back` が `refuse 0 -> 0` / `promote 0 -> 0` の空振りで PASS していた（`0 -ge 0`）。
  `s5c_archive_verdict`（`:2405`）は **promote 1 行以上・evict 1 行以上・platter へ戻った asset 1 枚以上**を要求し、
  refuse の増減は合否から外した（greedy が同じ窓で解ける場合、戻りの refuse は 0 円で済む）。

#### 11.8.2 `run/20261224-192044` — `PASS 43 / WARN 1 / FAIL 7`（残 FAIL は 2 原因に集約）

通過した項目: Run 15a の既定 OFF 契約（`l4stage:` 印字 0 行・boot 前採取比で inode / mtime_ns 不変）、`s5c_trap_refused`、
`s5c_new_columns`（追加 5 列は `platter read ... in T ms` の直後・`-- <why>` の前）、`s5c_unlink_pending`、
`s5c_banks_after 47/47`、`s5c_vmswap` 増 0、`Xid 0`、8010 復旧、出荷 MD5 `443db65350dbde071a851c9350f419be` 不変。

**原因 A（FAIL 6 = `refused 16 (crc 0, disk 0, cap 16)`）**

- 直接原因は Run 15b へ渡した `FNX_L5_STAGE_QUOTA_MIB=64`。`make_room()`（`l4_stage.hpp:1230-1270`）は
  `staged + g.bytes - quota` を victims で埋めきれず need が残ると `kCap` を返し、**コピー前**に拒否する
  （`s5con/strata-tp.log:158` の "the working drive's ceiling is 64 MiB and this bank alone wants 128 of them"）。
  quota が 1 枚ぶん未満だと candidates がいくら多くても need が消えない。
- その下に配線不良が残っていた。`collect_staged()`（`:1153-1193`）が「昇格済み」と見るのは
  **`tiers.hdd.path_knob` が解決する dir の直下**に archive 複写があるときだけ（`twin = hdd_dir + "/" + leaf` /
  `:1167-1169`）。Step 4a の罠台帳は複写を `$ZB128_HDD/gatec-l4a/<leaf>`（knob root から 1 階層深い）へ置く
  （`make_l4a_assets.py:138` と `:168`）ので 11 枚のうち 1 枚も staged に見えず、quota 会計は常に 0 MiB =
  **どの quota を渡しても退避が 0 円**だった（Run 14b は `QUOTA=0` で `evict` 印字 0 行 / `run/20261224-130203`）。
- 同じ台帳で 2 枚目の platter バンクを足す手も無い。`build_group()`（`:682`）は同一 `row_base`（層 47 = 24064）を
  1 枚へまとめ、`tier_catalog.hpp:714-716` は 1 model_id に 1 台帳で同じ model の 2 枚目 manifest を拒否する。
- 根治は **Run 15 の台帳の形**に置いた（C++ は非接触）。`make_s5c_staged.py`（新設）が
  1. Run ローカル台帳の `tiers.hdd.path_knob` を `${ZB128_L4A}`（= `$ZB128_HDD/gatec-l4a` そのもの）へフラット化し、
     罠行の payload / `.idx` を同じ knob へ寄せる（platter の実体は 1 バイトも動かしていない）、
  2. 罠以外の 1 枚（`gatec-l47-0010.bank128`）の platter 複写を `gatec-l4a/` へ置き「以前に昇格して両 drive に実体が
     在る」状態を再現する（payload は同一 crc、`.idx` は `tier_hint` を hdd へ封り直すだけ / `make_l4a_assets.py` と同じ）。
- `QUOTA = staged = 128 MiB`（1 枚ぶん以上・`staged + 1 枚ぶん` 未満）にすると、pre-check の need 128 MiB を
  keep window の fallback（`:1252-1262`）がちょうど 1 枚（`gatec-l47-0010.bank128`）へ返し、その 1 枚ぶんコピーで
  promote が着地する。Gate A の `quota_lru_and_floor`（`l5_stage_test.cpp:909`）と同じ手順の実機版になる。
  LRU の目盛も engine と同じで、`e.touch` は twin（platter 複写）の mtime から取る（`l4_stage.hpp:1186`）。
- 計画は boot 前に機械検証する（`s5c_scenario_verdict` `:2273`）。実測:

  ```
  trap=gatec-l47-0008.bank128 decoy=gatec-l47-0010.bank128 bank_mib=128 staged_mib=128 quota_mib=128 \
    victims=gatec-l47-0010.bank128
  ```

  同じ Run ローカル台帳はエンジンと同じ読み手でも通った（`bank_split verify` RC=0 / 11 banks / 512 absolute rows /
  row 24064..24575）。working drive の空きは 4,506 MiB で `128 MiB + 下限 2048 MiB` を引いても 2,330 MiB の余裕があり、
  空き不足の `kCap`（`:1232-1237`）と quota の `kCap` は別メッセージで区別して読める。
- Phase B は `FNX_L4_CATALOG_RELOAD` 未設定でも止まらない。reload watchdog（`l4_bank.hpp:1560`）は `reload_armed()`
  でしか立たないが、stage worker の `run_pending()`（`l4_stage.hpp:1793-1806`）が pass の末尾で同じ `reap_pending()`
  （`:1397`）を呼ぶ（`kPollMs = 100` ms / `:313`）。§11.6-2 案 A の「新スレッド 0 本」は watchdog の外でも成立している。

**原因 B（FAIL 1 = 孤立印字 54 / ランナー計数 55）**

- `report_orphans()`（`:1509-1573`）は walk する dir を **manifest の nvme knob** から解決し、名前は **knob を問わず**
  全 manifest の全 asset（GGUF を除く）の leaf で集める（`:1519-1538`）。ランナー側は `${ZB128_NVME}` 行だけを名前に
  数えていたため、platter 行が名乗る leaf の SSD 複写を実在のまま孤立に数えた。
- 差分 1 枚は **`gatec-l47-0008.bank128`**。working drive に実体（134,217,728 B）があり、罠台帳は同じ leaf を
  `${ZB128_HDD}/gatec-l4a/` 行で名乗っている。実測は実ファイル 65 枚 / 台帳が名乗る leaf 11 枚で孤立 **54**
  （エンジン側）、`${ZB128_NVME}` 行だけなら名前 10 枚で **55**。§11.3 / §11.7.5 の定義（「台帳が名乗らないもの」）は
  エンジン側が正なので **ランナー計数をエンジン側へ寄せた**（`s5c_count_orphans` `:2213`）。
- 退避が実体を消しても孤立枚数は動かない。消えるのは台帳が名乗っていた file（退避後は同じ leaf を platter 行で名乗る）で、
  孤立は「台帳が名乗らない file」だけを数えるから。Run 15b の `s5c_orphans` はこの不変性ごと check している。

**この変更面と検証（GPU 非接触）**

- 触ったのは `logs/tmp/gatec_step1/run_gatec_step1.sh` / `make_s5c_staged.py`（新設）/ `mock/mock_check.sh` のみ。
  C++ と `build_sm75` は非接触で **`STAGE_MD5=415302fe7f0a134ac74e3962389d7d96` 維持**、`SHIP_MD5` も不変。
- 回帰防止ケース（`mock/mock_check.sh:1100-1117`、`:1054-1069`）: `s5c_scenario_quota_below_bank`（1 枚ぶん未満の quota は
  必ず FAIL）、`s5c_scenario_no_twin`（1 階層深い gatec-l4a 配置をそのまま渡すと FAIL）、`s5c_scenario_quota_no_over`
  （余裕すぎる quota は退避 0 円で FAIL）、`s5c_orphan_counted`（platter 行が名乗る leaf の SSD 複写は孤立に数えない）、
  `s5c_flipped_victim` / `s5c_ledger_hdd_after`（knob 名に依存しない退避証拠）、`s5c_pre_stat_before_boot`、
  `s5c_run15_selfcontained`、`s5c_ledger_plan_wired`。
- 実測: `bash -n` 3 本 RC=0、`--step4a/4b/4c/4d/5a/5b/5b-only/5c/5c-only --dry-run` の 9 本すべて **WARN 0 / FAIL 0**
  （PASS 20 / 28）、`mock/mock_check.sh` **RC=0**（109 関数を実呼び / 未定義変数 0 件 / 判定向き 375 件すべて一致）。
  実機 Gate C の再走（`--step5c-only`）は 3 本目 **`run/20261224-211049`** で通り、**`PASS 48 / WARN 5 / FAIL 0`**
  だった。§10.11 と同じ形で実測を **§11.8.3** に追記する。

#### 11.8.3 `run/20261224-211049` — `--step5c-only` 確定記録（**`PASS 48 / WARN 5 / FAIL 0`**）

同じ 1 バイナリ（`STAGE_MD5 = 415302fe7f0a134ac74e3962389d7d96` / §11.7.8 の Gate B 品）で、§11.8.2 のランナー根治
だけを載せて 3 本目を走らせた（1 本目 `-182454` は env 渡し忘れ、2 本目 `-192044` は quota 配線と孤立枚数の計数）。
**C++ / `build_sm75` はこの往復でも 1 バイトも触っていない**。記録は
`logs/tmp/gatec_step1/summary.txt` と `logs/tmp/gatec_step1/run/20261224-211049/`。

**Run 15a — トラップ台帳 ON + `FNX_L5_STAGE` 未設定（既定 OFF 契約）**

| 項目 | 実測 |
|---|---|
| `boot_s5coff` | health 200 / wall 99 s / engine `loaded in 96.2 s` |
| `s5c_off_quiet` | `fnx: l4stage:` 印字 **0 行**（`gated` / `drained src` / `unlink pending` / `orphans` の列も 0 行）で参照拒否は 1 件 = 位相ゲートも drain も 2 フェーズ退避も起動していない |
| `s5c_off_no_write` | 台帳 md5 `c8444d526ed5`・`gatec-l47-0008.bank128` の inode `711203`・mtime `1798085127.597069700`（**boot 前**採取比）が不変で `.tmp` 残 0 個 = コピーも rename も advise も pending unlink も 1 バイトも起きていない |
| thread 数 | `s5coff` の thread **32 本** = engine 標準の並びと同一（ゲート・drain・退避のスレッド増 0） |
| `s5c_off_orphan_report` | 孤立 54 枚が実際に在る Run で `fnx: l4stage: boot:` が **0 行**（§11.6-3 案 A の「報告すら出ない」= 印字 0） |
| メモリ | `VmSwap 5,645,804 -> 5,633,476 kB`（**増 0**）/ `VmRSS 52,563,740 -> 51,898,456 kB` |

**Run 15b — 同一 env + `FNX_L5_STAGE=1`（ゲート / drain / 2 フェーズ退避の既定 ON が同時に走る）**

昇格計画は boot 前に機械検証した（`s5c_scenario` / §11.8.2 原因 A の根治形）: quota `128 MiB` = 1 枚ぶん、
staged `128 MiB`、罠 `gatec-l47-0008.bank128`、victim `gatec-l47-0010.bank128`。

| 項目 | 実測 |
|---|---|
| `boot_s5con` | health 200 / wall 99 s / engine `loaded in 94.2 s` |
| `s5c_trap_refused` | platter バンクの帰化席が 2 行拒否（`fnx: l4cat: naturalize:` / Run 15a と同じ拒否行 = 発火条件が揃った） |
| `s5c_promote_ok` | `s5con/strata-tp.log:162`: `promote: ok=1 … [gatec-l47-0008.bank128] to nvme, 50 row(s), 128 MiB, crc re-read 1 in 2336 ms: gen 1 -> 2`（`asked 1 / groups 1 / promoted 1 / refused 0 (crc 0, disk 0, cap 0) / skipped 0 / retried 0 / evicted 1 (128 MiB) / republish 2`） |
| `s5c_drain_src` | platter 側は **128 MiB を 8 回**（16 MiB 刻み）で `POSIX_FADV_DONTNEED`、SSD 側（`.tmp` と land 直後）は **0 MiB / 0 回** = 落としていない |
| `s5c_evict_two_phase` | **Phase A** が `s5con/strata-tp.log:159`（`evict: ok=1 back to the platter in 0 ms: gen 0 -> 1` / `republish 1` / `unlink pending 1`）で先に印字され、**Phase B** で victim の payload が `stat 696176 -> 0`（platter 原本は残存 = archive を食べていない / 台帳が platter を名乗る asset 1 件のうち victim が 1） |
| `s5c_orphans` | boot 報告（`s5con/strata-tp.log:147`）の **54 枚**とランナー実測 **54 枚**が一致（§11.8.2 原因 B の根治が実機でも成立） |
| `s5c_new_columns` | 5c の追加 5 列（`gated` / `drained src` / `shelf` / `unlink pending` / `orphans`）が `platter read … in T ms` の直後・` -- <why>` の前に出た（一致 3 本） |
| `s5c_parser_compat_for_free` | Step 5b の 20 列抽出（`s5b_facts`）が 5c の行から同じ値を読んだ（`ok=1` / `gen 1 -> 2` / promoted 128 MiB）= 追加は末尾側だけ、既存ログパーサ非破壊 |
| `s5c_archive_back` | promote 1 行 / evict 1 行 / platter へ戻った asset 1 枚（`gatec-l47-0010.bank128`）で PASS。refuse は `0 -> 0`（greedy が同じ窓から解ける場合、戻りの refuse は 0 円）。greedy の答えは `s5cbefore` と一致（`det_soft_cmp`）で ENOENT 系のもつれ 0 |
| `s5c_banks_after` | 昇格 + 退避の往復のあとも **`banks_active 47/47`**（2 フェーズ退避は席を落とさない / pending unlink は file lane の仕事） |
| 終端 | 8010 復旧 90 s（`prod_restore.log`）・kernel ログに **`Xid 0` 件**・出荷 `engine/strata-split-2-sm75` = `443db65350dbde071a851c9350f419be` 不変 |

**WARN 5 件（実測したまま / 誇張も棚上げもない）**

| WARN | 実測と解釈 |
|---|---|
| `s5c_gate_state` | `gated 0 (0 ms paused)` で昇格が着地 = コピーのあいだ witness が hot でなく、窓が空いていた。ゲートは「待たない設計」どおりだが、**停止そのものはこの実機 Run では未観測**。停止・再開は Gate A の `gate_pauses_and_resumes`（`l5_stage_test.cpp:1121`）で実証済み |
| `s5c_unlink_pending` | 最後に印字された `l4stage:` 行（promote）が `unlink pending 1 (0 done, 0 forced, 0 cancelled)` を載せ、以降 `l4stage:` 行が出ないため、ログのカウンタは**その行の時点の凍結値**。Phase B の実体削除は別のサンプル（上の `stat 696176 -> 0`）で証明済みで、**ログ可視性の限界**であって未動作ではない |
| `det_sanity_s5cafter` | 文字化け 0 で内容は健全だが素数の列挙が **0 個**。`max_tokens=256` で打ち切られた生成（`finish=length` / chars 757）が原因で、同じ Run の `det_s5cbefore`（`stop`）と `s5cprobe`（`stop`）は素数 20 個を列挙している |
| `s5c_stage_det` | 昇格前後の sha256 不一致（`d589f15a74148a2a…` vs `2ab9cf0f8055a4f2…` / 共通前頭 **0/282 文字**）。greedy の near-tie 分岐で、**出荷 8010 が同一（`443db65350dbde071a851c9350f419be`）でも run 間で答が動く**実測がある: `run/20261224-032246/det_prod_base.stats` は `2ab9cf0f8055a4f2…`、`run/20261224-073720` 以降の 8 run は `7a1f4bc6c323b7f1…`（content のみ sha）。内容異常は `det_sanity` 側で FAIL 化するので、この WARN は語彙差だけを意味する |
| `s5c_vmswap` | `VmSwap 7,411,668 -> 7,986,840 kB`（**+575,172 kB**）/ `VmRSS 53,492,836 -> 50,365,720 kB` / majflt `9,923 -> 18,210`。同じ Run の 15a が `5,645,804 -> 5,633,476 kB`（増 0）なので、**ON 側独有の page 動作**（128 MiB コピー + 退避）が由来。比較材料: 8010 の Run 前は `VmSwap 8,351,012 kB`（`mem_prod_before.txt`）で、これは Run 中の計測より高い。ランナーの採取値と `mem_s5con_end.txt` の値（`7,975,508 kB`）は同一 process の別瞬間なのでずれる。レバーは `FNX_L5_STAGE_KBPS`（2 次スロットル）と `FNX_L5_STAGE_DRAIN_FLOOR_MIB`（drain の圧力下限）で、`s5c_drain_src` が示すとおり SSD 側は 1 回も落としていない |

**この Run で証明したこと / 証明していないこと**

- 証明した 3 点: ① 既定 OFF の門は 1 バイトも動かさない（印字 0・thread 増 0・inode/mtime_ns/md5 不変・VmSwap 増 0）、
  ② 昇格は 2 フェーズ退避を先行させてから着地する（Phase A `gen 0 -> 1` → Phase B `stat 696176 -> 0`）＝ §11.3 の窓が
  実機でも閉じた、③ drain は platter 側だけ 16 MiB 刻みで、SSD 側（推論が読む側）は落としていない。
- この Run だけでは証明していない点: 位相ゲートの**停止**（`gated 0` / 上の WARN）、pending unlink の **done 側**
  （ログが凍結）、そして **`--step5c` フル累積（Run 1〜15b）をこの MD5 で回した実測**（Run 1〜13b の回帰は
  `f49c13b1c4528e67e69835ac25eb0f50` 品の §10.11 と、この MD5 の dry-run 9 本 / `mock` RC=0 が根拠）。

手元確認:

```
bash logs/tmp/gatec_step1/run_gatec_step1.sh --step5c-only   # Run 15a / 15b だけ / 実測 約 5 分
bash logs/tmp/gatec_step1/run_gatec_step1.sh --step5c        # Run 1..15b のフル累積
```

次の段（128 MiB をどこから取り、L2 のバイトをいつ量子化するか）は `docs/step6_idle_quant_and_heterogeneous_routing_design.md` に起案する。
