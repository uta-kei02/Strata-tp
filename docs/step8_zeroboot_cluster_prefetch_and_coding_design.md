> この文書は **ドラフト**（Step 8 実装前の一次調査と設計）。実装・ビルド・GPU 実行・本番 `8010` の操作は一切行っていない。
> 記載した数値はすべてリポジトリ内・手元の検証環境で実際に読んだ一次資料のもので、出典を §9 に列挙した。未確認は §9.2 に分けてある。

# Step 8: ゼロブートのコールド遅延を並列充填で解消し、DeepSeek 由来の少数エキスパートを Qwen3.8 のコード生成へ機能蒸留する

## 0. 結論（先に）

- **「母艦エキスパートを 1 個ずつ退役させる」構想は取り下げる。** 退役は L1 席の再配線を毎回組み替えることになり、決定性（`docs/step1_unified_128m_bank_design.md` 4.1.5）と会話継続性の両方で代价が大きい。代わりに **`FNX_ZERO_BOOT=1`（空席起動）＋ 128 MiB 単位書き戻しゼロの自動置換** を基本運用にする。どちらの仕組みもすでに実在する（`engine/src/split/src/zero_boot.hpp:1-16`、`engine/src/split/src/l6_direct.hpp:1-19`、`engine/src/split/src/l3_pool.hpp:1-24`）。
- 母艦は **Qwen3.8（`qwen4exp` / A6B 系・48 層・$d_{model}=2560$・512 専門家）のまま固定**する。実測のフィンガープリントは `sha256:32a3beb2dba37d44…`（`logs/tmp/step8_probe/qwen_hint.json`）。Step 7 までで確立した `@mf<mother16>` 刻印（PR #23 の 3 独立席）はこの母艦指紋に紐づいているので、母艦を変えないことがそのまま資産の続性になる。
- **柱 1（Step 8a）**は、ゼロブート時のコールド充填が **行の cut だけ単一スレッド**のままとになっている点（`engine/src/split/src/prefill.cu:1921-1944`、`:1974-1976`、`engine/src/split/src/l2_pf.cu:2271-2317`）を、**既存の `fan_out` / `cut_threads()`（既定 8 本）でロック外並列化**し、連続 3 行以上を **1 本の連続範囲へまとめるクラスタ一括読取り**と**次層先読み**で駆動遅延を縮める。すべて opt-in・既定 OFF。
- **柱 2（Step 8b）**は、DeepSeek-V4.1-Flash を教師にして **Qwen3.8 の表現空間へ少数エキスパート（または `LOWRANK_DELTA` 差分）を機能蒸留**し、`.bank128` 結晶 → 無停止 `republish` で着地させ、**コード生成だけを目標に**効かせるパイロット。Step 7 の幾何蒸留（重み変換）と `xmoe_rw` の機能蒸留（活性タップ）は役割が違うので、§4.1 で分工を明確にした。
- **柱 3（Step 8c）**は本番 `8010` への昇格手順。本番は今も 2026-12-22 ビルド（MD5 `7eb606540e4b51cf0e62c7dc9229582f`）で動いており、`out/Strata` の出荷コピー（`443db65350dbde071a851c9350f419be`）とは別物。**両者の `cuobjdump -arch sm_75` リソース表は 7,533 行で完全一致（差分 0 行）**なので、昇格は「カーネル変更なし・ホスト側のみ」であることを根拠にできる。
- 実装着手前に人間が確定すべき判断点は 4 件（§7）。各項の 1 行目が推奨案。

---

## 1. 方針と目的

### 1.1 前提を変える理由

Step 4f までで、ゼロブート（`FNX_ZERO_BOOT=1`）は「カードを全専門家の席だけ並べて起動し、中身は初めて触った時に来る」という形で実装済み・実機実測済みである（`docs/step0_to_step4_commit_report.md:477-480` 付近の 4.2 基盤一覧、`zero_boot.hpp:1-16`）。問題はその **来させ方** だけに残っている。

- 起動は 27 秒台まで縮んでいる（`docs/step0_to_step4_commit_report.md` 4.2）。
- 初手のプロンプトでコールド行を引くと、`prompt_ms` が **OFF 比 +9,962.7 ms**（`docs/step0_to_step4_commit_report.md:52`、`run/20261223-210851`）だった。Step 4f の読み出し並列化で **+4,639.6 ms（+26.9%）** まで縮み（`docs/step4_unified_bank_catalog_design.md:1553-1556`、`run/20261224-000726`）、直近の実測では **+4,381.9 ms（+22.2%）** まで来ている（`logs/tmp/gatec_step1/run/20261224-114533/det_s4plongoff.stats` 19,770.3 ms / `det_s4plongon.stats` 24,152.2 ms）。
- つまり **残っている +4.4 秒が柱 1 の対象**であり、+9,962.7 ms は 4f 以前の実測値である（§3.1 に経緯を固定する）。

一方、容量側はもう固定枠で回る形ができている。

- L3（Host RAM）は 128 MiB 座席プールとして固定上限で動き、**押し出された座席は書き戻さず捨てる**（原本がすべてのバイトを持っているため）。`l6_direct.hpp:1-19`、`:111-120`。
- 破棄したページは次回 `pread` でページキャッシュ速度で戻ってくる（`xmoe_rw/src/xmoe_rw/l4_policy.py:11-20` の clean drop と同じ設計判断を、エンジン側は Step 6a で実装している）。

したがって Step 8 は「退役させて枠を空ける」のではなく、**固定枠の自動置換を速くする**話になる。

### 1.2 全体アーキテクチャ（柱 3 本の関係）

```mermaid
flowchart LR
  subgraph boot["ゼロブート（空席起動）"]
    L1["L1: VRAM 常駐枠\n(coldest が被害者)"]
    L2["L2: GPU 128 MiB バンク\nL2DEMOTE / L2PROMOTE"]
    L3["L3: Host RAM 128 MiB 座席\n書き戻しゼロで自動置換"]
    L4["L4: NVMe .bank128 + .idx"]
    L5["L5: HDD アーカイブ\nhot path は拒否"]
  end
  FILL["Step 8a: ロック外並列 pread\n+ 連続 3 行クラスタ一括\n+ 次層先読み"]
  FILL --> L3
  FILL --> L2
  L3 --> L1
  L4 --> L3
  L5 --> L4
  subgraph distill["Step 8b: 機能蒸留（案 A）"]
    TAP["教師 DeepSeek と母艦の\n活性タップ h_pre / h_post"]
    FIT["低秩 bridge / 少数専門家行の適合\nheld-out で採点"]
    CUT[".bank128 結晶化\n@mf<mother16> 刻印"]
  end
  TAP --> FIT --> CUT
  CUT -->|"POST /v1/l4/catalog/reload"| L4
  CUT -->|"graduates 台帳"| L1
```

- 柱 1 は **土台の速度**。柱 2 はその土台の上に **新しい能力を載せる**。柱 3 は **載せたものを本番へ運ぶ**。
- 柱 2 が生む結晶は Step 7 と同じ出口（`bank_split` → `l7_adopt` → `.lock` → `republish`）を使うので、新しい永続形式は増やさない。

### 1.3 非スコープ

- 母艦の語彙・トークナイザ変更、KV / attention 側の異種化（Step 7 §1.3 と同じ境界を維持）。
- 新規 CUDA カーネル。Gate B の `cuobjdump -arch sm_75` 差分 0 行（7,533 行）を Step 4〜7 と同じ条件で維持する。
- モデル名・モダリティ名・構成名の専用分岐。**`image` / `audio` / `CLIP` / `T5` / `SDXL` / `FLUX` / `UNet` / `DiT` / `VAE` / `Illustrious` / `Qwen` / `DeepSeek` などを Step 8 の新規コード・分岐・スキーマへ入れない**（検体パスと検証ラベルはランナーとテストの引数だけ）。
- Decode 側の差分畳み込み（`FNX_DEC_DELTA_FOLD` はまだコードに存在しない。§4.3 のギャップ表参照）。

---

## 2. 一次調査：コールド充填の実装形態

### 2.1 充填の 3 経路と、単一スレッドのまま残っている箇所

| # | 経路 | 読み出し（並列） | **行の cut / 書き込み（実測状態）** | 根拠 |
|---|---|---|---|---|
| A | プロンプトの stage 行（`FNX_ZERO_BOOT`） | `fan_out(..., cut_threads())` で `touch_row` を 8 本（既定） | **単一スレッド**で `pool->ensure()` → `cudaMemcpyAsync` ×2 → バッチ末 `cudaStreamSynchronize` | `prefill.cu:1908-1919`（prewarm）、`prefill.cu:1921-1944`（cut / copy / release） |
| B | stage を超えた overflow 行 | 同上（`fan_out` / `touch_row`） | **単一スレッド**で `fill_row` を 1 行ずつ | `prefill.cu:1963-1967`（prewarm）、`prefill.cu:1974-1976`（cut）。コメント自身に「this one thread -- the slowest shape a file has」とある |
| C | L2PF の stream slot 充填 | `.bank128` 行だけ `fan_out` + `fill_pf_row_slices`（行単位）。**`layer_has_banks(q)` が真の層だけ** | **単一スレッド**で bank → だめなら `fill_row`（GGUF 原本）→ `cudaMemcpyAsync` | `l2_pf.cu:2123-2125`（run 単位 `warm_run`）、`:2246-2269`（bank 行の fan-out）、`:2271-2317`（copy 本体、`:2302` が GGUF 原本側） |

3 経路に共通しているのは、**「ページを持ってくる」だけ並列で、「行を組み立てて送り込む」部分は 1 本**という形になっている点である。

- 1 行の形は gate 半分 → up 半分 → down は出力行ごとに 32 値ブロックを寄せる strided gather で、**mmap からの memcpy**（`expert_fill.hpp:1-16`、`:208-232`）。
- 1 行 strided read の実測スループットは **1 スレッド 0.38 GiB/s / 4 スレッド 1.37 GiB/s / 8 スレッド 1.90 GiB/s**（`expert_fill.hpp:273-279`、`prefill.cu:1904-1913`）。デバイスは 6.4 GB/s なので、**1 本では带宽の 6%** しか使えていない。
- 既存の `read_spans(fg, e0, e1, out[3])` は **専門家範囲を跨いだ連続範囲**を 3 本（gate / up / down）で返す（`expert_fill.hpp:250-271`）。`coalesce_spans()` はアドレス順に並べて**隣接する span を 1 本の run へ畳む**（`expert_fill.hpp:305-330`）。**クラスタ一括読取りは、この 2 つの関数の使いどころを増やすだけで実装できる**（新しい算術は要らない）。

### 2.2 4f で何直し、何がまだ残っているか（実測）

| 実測 | 値 | 出典 |
|---|---|---|
| Run 11b `prompt_ms`（4e まで） | OFF 17,164.0 → ON 27,126.7（**+9,962.7 ms**） | `docs/step0_to_step4_commit_report.md:52` |
| 内訳（4e） | prewarm +4,553 ms / cut & copy +6,102 ms（うち `l4fill: prefill:` 6,173 ms ≒ 207 MiB/s） | `docs/step4_unified_bank_catalog_design.md:1393-1396` |
| 4f 後 | OFF 17,230.9 → ON 21,870.5（**+4,639.6 ms / +26.9%**、`s4c_prompt_ms` は WARN） | `docs/step4_unified_bank_catalog_design.md:1553-1556` |
| 最新実測（`run/20261224-114533`） | OFF 19,770.3 → ON 24,152.2（**+4,381.9 ms / +22.2%**） | 同 run の `det_s4plongoff.stats` / `det_s4plongon.stats` |
| pass 当たりカウンタ（同じ run、OFF） | `l2pf: slot rows prewarmed` 12,645.3 / 10,318.2 / 12,206.2 ms、`cut and copied` 5,705.0 / 5,557.1 / 5,578.4 ms（各 48 call、48.82 GiB） | `s4poff/strata-tp.log:160-161`、`:190-191`、`:214-215` |
| pass 当たりカウンタ（同じ run、ON） | prewarm 12,180.5 / 10,979.9 / 10,462.2 ms、`cut and copied` 9,951.9 / 9,696.8 / 9,804.1 ms | `s4pon/strata-tp.log:162-163`、`:192-193`、`:215-216` |
| bank が答えた行数（ON） | 512 / 1,300.00 MiB、GGUF 原本 24,064・`refused no entry` 24,064 | `s4pon/strata-tp.log:146` |

読み取れる事実を先に書く。

1. **bank が答えたのは 512 行だけで、98% は GGUF 原本側**（`s4pon/strata-tp.log:146`）。48 層のうち `.bank128` を持つのは層 47 だけ（`l4_bank.hpp` の `layer_has_banks()` は 1 層 1 バイトの記憶。`docs/step4_unified_bank_catalog_design.md:1411-1414`）。
2. ON 側は **cut & copy が pass あたり約 +4.2 秒悪化**している（5.6 s → 9.8 s）。bank 読取りそのものは 1,300 MiB ぶんだけで、`l4fill:` の秒数はスレッド数のぶんを累計した値（`docs/step4_unified_bank_catalog_design.md:1558-1562` に読み方の注意書きがある）。したがって悪化の主因は **`.bank128` がページキャッシュを押し出して GGUF 側の strided read が cold に戻る競合**と見るのが自然で、これは 4f の「要確認 2」（`docs/step4_unified_bank_catalog_design.md:1534-1536`）として残っていた項目と一致する。**Step 8a はこの押し出し競合を測って決める**（§3.5）。
3. **pass を跨ぐとページが返る**ので Pass 2 / Pass 3 も cold 経路に落ちる（`docs/step0_to_step4_commit_report.md:601`、`FNX_ZB_DRAIN` の規律は `prefill.cu:1981-1990`、`l2_pf.cu:2356-2359`）。次層先読みはここを狙う。

### 2.3 I/O 机上ベンチ（GPU 非接触・同一 11 バンク / 512 行 / 1,300 MiB）

| 形 | 本数 | 状態 | 合計 MiB/s | fadvise 呼数 | 出典 |
|---|---|---|---|---|---|
| 4e 相当（advise なし） | 1 | cold | 197.1 | 0 | `logs/tmp/s4f_io_bench.txt` |
| 4e 相当（行単位 prewarm） | 1 | cold | 168.1 | 512（1.29 ms/呼） | 同上 |
| 4f span prewarm | 2 | cold | 319.2 | 256 | 同上 |
| 4f span prewarm | 4 | cold | **376.5** | 256 | 同上 |
| 4f span prewarm | 8 | cold | 374.9 | 256 | 同上 |
| 4e 相当（advise なし） | 1 | warm | 413.3 | 0 | 同上 |
| 4f span prewarm | 4 | warm | **1,519.7** | 256 | 同上 |
| drain | 行単位 512 呼 | — | 82.0 ms | 512 → run 単位 256 呼で 0.0 ms | 同上 |

- **cold は 2 本で利得の大半に達し、4 本で頭打ち、8 本でも 413 MiB/s**（drive 側が律速）。
- `posix_fadvise` のコストは **advise したバイト数ではなく呼数に比例**（1 呼 1.26〜1.29 ms）。span へ広げても 1 呼のコストは変わらない（`docs/step4_unified_bank_catalog_design.md:1530-1533`）。
- 別 bench（`logs/tmp/s4j_io_bench.txt`）でも cold 1 本 202.7 MiB/s / warm 8 本 2,643.3 MiB/s で、**warm 側は本数を増やして効き、cold 側は 4 本で飽和**するという同じ形が出ている。

### 2.4 既存の保護規律（Step 8a が壊してはいけないもの）

- 充填窓は **scratch ring の 1 line（`ZB_SCRATCH_ROWS = 8` 行 × NCARD slice）に張り付く**。2 line 先 claim すると event record が copy の発行より前に積まれ、ring が書き換え済み line を読む（`l2_pf.cu:2150-2172`）。
- 解冷 pool は **1 行 1 builder（CAS）**、`ensure()` は参照を pin し、参照のある行は他所へ渡さない（`l3_pool.hpp:15-24`）。batch は pool の上限の 1/4 まで（`zero_boot.hpp:521-536`）。
- `fan_out` は呼び手スレッドを含む half-open 範囲分割で、**body は throw してはいけない**（`zero_boot.hpp:489-517`）。本数は `FNX_ZB_CUT_THREADS`（既定 8、1..16 に clamp。cgroup の CPU 数 16 に対し 9 本目以降は待ち行列を買う、という実測コメントが `zero_boot.hpp:469-471`）。
- ソース側は read 後に `POSIX_FADV_DONTNEED`、新規 pinned / mlock 増 0（`prefill.cu:1981-1990`、`l2_pf.cu:2356-2359`）。

---

## 3. Step 8a：ロック外並列 cut ＋ 動的しきい値 3 のクラスタ一括 ＋ 次層先読み

### 3.1 目的と定量目標

- 目的: `prompt_ms` の **ON − OFF 残差を +4.4 s から +1.0 s 以下**へ縮める（入口基準は §2.2 の最新実測。目標であって実測ではない）。
- 内訳の狙いは 3 つ。①**cut を並列化する**（1 本 0.38 GiB/s → 8 本 1.90 GiB/s の実測比 5 倍が上限）、②**strided read を run へ畳んで syscall と page fault をへらす**、③**pass・層を跨いだ cold 化を先読みで潰す**。

### 3.2 追加する opt-in ノブ（すべて既定 OFF・既定値で挙動は 1 バイトも変わらない）

| ノブ | 既定（off の形） | 読み手 | すること |
|---|---|---|---|
| `FNX_ZB_CUT_PARALLEL` | 未設定 = off（`env_says` = ちょうど `"1"`） | `zero_boot.hpp:498` | 経路 A / B / C の**行 cut そのもの**（モデル自身の mapping から専門家 1 行を切り出す memcpy）を `fan_out` で複数本に割る。off は copy と同じ 1 本で切る従来どおり |
| `FNX_ZB_CLUSTER_MIN_ROWS` | 未設定・0・解釈不能 = off（`env_int(..., 0)` → `clamp_cluster_min_rows()` で 1..64） | `zero_boot.hpp:533` / `:537` | 同一 tensor・同一カードで**連続専門家がこの行数以上**にまとまった run だけ、1 行 1 pread から 1 run 一括 read へ切り替える。判定は `cluster_worth()` = `min_rows > 0 && count >= min_rows`（`zero_boot.hpp:562`）。`.bank128` 行の 1 行 unit 契約は変えない |
| `FNX_ZB_LOOKAHEAD` | 未設定 = off | `zero_boot.hpp:510` | 層 $l$ の copy を発行した直後に、**層 $l+1$ が読む行を read-ahead hint としてカーネルへ申し出る**（`l2_pf.cu:2126` の `hint_streamed_rows()` → `hint_cluster()` / `hint_row()` → `madvise(MADV_WILLNEED)`）。**待ち込む page は 1 枚も無く、新規確保も stream 指名も 0**。先に届けば copy 側が cache hit し、間に合わなければその層へ届いてから従来どおり読む（結果は同じで、いつ読むかだけ前へ出る）。off は層へ到達してから prewarm する従来どおり。run/20261227-124508 で「同期コピーを先読みする形」は +27.6 s の悪化と決着したため、この非同期 hint へ置き換えた（§3.7） |
| `FNX_ZB_BANK_COOL` | 未設定 = off | `zero_boot.hpp:521` | `.bank128` を読んで行が line に載った直後に `posix_fadvise(DONTNEED)` で枠を返す。**bank 側の読みが GGUF 原本のページを押し出しているかを切り分ける測定スイッチ**（§3.5）として用意したが、run/20261227-124508 で **cut +12.2%・`pread` も悪化**し、押し出し競合では無く単なる手返しの損と決着した（§3.7）。源码・単体テスト・測定スイッチとしては残し、Gate C の 3 arm から外した。off は `FNX_ZB_DRAIN` が末尾でまとめて返す従来どおり |

- 4 ノブは `zero_boot.hpp` の既存の辞書の形で読む（`env_says()` はちょうど `"1"`、`env_int()` は例外を 0 へ倒す）。**engine 側の読み手はこの 4 つだけ**で、モデル名・モダリティ名・構成名は 1 語も書いていない。
- `FNX_ZB_CLUSTER_MIN_ROWS` の既定は **0（off）**。Run 22b ではランナー側既定の `3` を渡す（§6.3）。`1` にすると成立した run は行数に関係なく一括 read へ出る。
- **4 つとも 0・未設定・不正値のとき**は list を作らず、helper 本を起動せず、印字を 1 行も増やさず、`/v1/l2/status` のキー集合も変えない。off 契約は Gate A の `zb_cluster_fill_test`（CPU）と Run 22a（源码照合）で実測する。

### 3.3 変更対象ファイルと結線位置（2026-12-27 実装時点の実 line 番号）

| ファイル | 位置（2026-12-27 時点） | すること |
|---|---|---|
| `engine/src/split/src/zero_boot.hpp` | `:498`（`zb_cut_parallel()`）、`:509`（`zb_lookahead()`）、`:520`（`zb_bank_cool()`）、`:533` / `:537`（`clamp_cluster_min_rows()` / `zb_cluster_min_rows()`）、`:553`（`struct WarmRun`）、`:562`（`cluster_worth()`）、`:574`（`warm_runs()`） | ノブ 4 つと、run 組み立て（同一 tensor の連続行を `WarmRun` に集め、`Keep` で分断を残す）を追加。device 資源は 0 |
| `engine/src/split/src/expert_fill.hpp` | `:286`（`touch_runs(const Span*, size_t)`）、`:300`（`touch_spans()` = `touch_runs(sp, 3)`）、`:359`（`touch_cluster(fg, e0, e1)`）と **hull 上限ガード `:367`**、`:379`（`hint_runs()` = `madvise(MADV_WILLNEED)`）、`:386`（`hint_spans()`）、`:393`（`hint_row()`）、`:402`（`hint_cluster()`） | 3 span 固定だった page hand-back を run 一覧へ分離し、`read_spans()` + `coalesce_spans()` 経由のクラスタ prewarm を足した。今回の追記は 2 点だけ。① `touch_cluster()` に **hull 上限ガード**（run の外側に walk する byte が 1/4 を越えたら 0 を返して行単位の狭い walk へ倒す）。② **待ち込まない read-ahead の hint 群**（`hint_runs` / `hint_spans` / `hint_row` / `hint_cluster`）。新規 memcpy・新規確保は無く、読む byte は従来と同じ |
| `engine/src/split/src/l2_pf.cu` | `:2030`（`advise_bank_row_runs()` = bank span への `WILLNEED` 申込を 1 回に集めた所。warm / hint の両方が同じ要求を共有する）、`:2046`（`struct WarmLists`）/ `:2055`（`build_warm_runs()`）、`:2079`（`warm_streamed_rows()` = 自層の prewarm。bank run prewarm とクラスタ read の分岐本体）、`:2126`（`hint_streamed_rows()` = 次層向けの非同期 read-ahead）、`:2232`（prewarm 印字）、`:2235-2262`（**窓 1 line 規則**の注釈と claim）、`:2268-2281`（`enum CutState` / `cut_par` / `win_cut`）、`:2380`（cut の fan-out 範囲）、`:2435`（copy 側は fan-out 済みの状態表を採るだけ）、`:2470`（cut & copy 印字）、`:2528-2536`（`FNX_ZB_LOOKAHEAD` が `hint_streamed_rows(q + 1, nx)` を呼ぶ所と `l2pf: next layer rows prewarmed from the file` 印字） | 1 本残っていた行 cut を `fan_out` で割る。**claim / event の 1 line 規則（`:2235-2262`）は不変**で、cut は copy の前に state 表へ書くだけ。次層の要求は **待ち込む読みでは無い**（`madvise` だけ。新規確保 0・stream 指名 0） |
| `engine/src/split/src/prefill.cu` | `:1506`（`zb_warm_experts()`）、`:1945`（stage 経路の prewarm 呼出）、`:1957-1999`（batch 単位の行 cut fan-out と `row_of[]` による pinned 行の引き継ぎ）、`:2036`（overflow 経路の prewarm 呼出）、`:2048-2058`（overflow cut の fan-out と `miss[]`） | 経路 A（stage）と B（overflow）の行 cut を batch に割る。pinned は 1 batch のぶんだけ（既存 ring の枠内）で、**新規 stream / event 0** |
| `engine/src/split/CMakeLists.txt` | `:241`（テスト台の `foreach(_tt ...)`） | CPU 単体の `zb_cluster_fill_test` を 1 本 registration（Gate A で走らせる） |

- `engine.cu` は**非接触**（解冷 pool の `ensure()` は 1 行 1 builder のまま）。先読みが触るのは `touch_runs()` / `touch_cluster()` 側の read だけ。
- 変更は上の 5 ファイル（`+390 / -56` 行）だけで、`.cuh`・CUDA カーネル本体・ビルド設定は動かしていない。

### 3.4 保護制約（Gate B で確認する条件）

- **新規 CUDA カーネル 0・`cuobjdump -arch sm_75` リソース表 7,533 行で差分 0 行**（基準 `logs/tmp/s3i_res.txt`）。
- 新規 pinned alloc / `mlock` / CUDA stream / event **増 0**。使うのは既存 scratch ring・既存 pinned buffer・既存 `p.cs` / `s.sc` だけ。
- **新規スレッドは既存 `fan_out` の helper のみ**（窓 1 つにつき 1 回だけ呼ぶ。4f で既に同じ形になっている `l2_pf.cu:2246-2269`）。
- 既定 OFF のとき、`l4fill:` / `loadtrace:` の印字は 4f までと同一（Gate C のパーサ非破壊）。
- L1 forced 台帳（帰化席）へは **`max_tier=L2` の規律を維持したまま**（Step 7c §15.8 確定）。本設計は L1 の配置順を変えない。

### 3.5 実測で決めること（設計で決めない）

1. **押し出し競合の扱い**（§2.2 の 2）— **run/20261227-124508 で決着**。`.bank128` を読んだ直後へ `posix_fadvise(DONTNEED)` を返す `FNX_ZB_BANK_COOL=1` は cut を 9,134.8 → 10,253.1 ms（+12.2%）悪化させ、`pread` 側も 100,984 → 110,485 ms へ悪化した。bank の行は同一 pass 内で複数回読み直されるため **DONTNEED は押し出し競合を解くどころで自分側の手返しコストを増やす**だけで、GGUF 原本のページを bank が押し出している仮説は支持されない。§2.2 の残問（Step 4f の「要確認 2」）もここで閉じる（実測 §3.7）。
2. **cut 並列の採算**。cut 並列は host RAM の scratch を共有する（`l3_pool.hpp` の pool 上限、`FNX_PF_STAGE_MIB` の stage）。batch 端数が pool 上限を越えないことを `zb_batch_rows()` で決める既存形に乗せる。
3. **クラスタ成立率**。母艦の route は 1 層 10 専門家（`expert_used_count = 10`、`logs/tmp/step8_probe/qwen_hint.json`）で、プロンプトで触る行が連続 3 行にまとまる率は未測。`FNX_ZB_CLUSTER_MIN_ROWS` の実効呼数は Gate A の CPU テストと `l4fill:` 系の新しい列で測る。

### 3.6 期待短縮（一次数値からの算術。**実測ではない**）

- 経路 A / B の cut が 8 本で prewarm と同じ比（5.0 倍）まで行けば、`l2pf: slot rows cut and copied` の OFF 実測 5.7 s/pass（`s4poff/strata-tp.log:161`）は **約 1.1 s/pass**。
- ON 側の悪化 4.2 s/pass が押し出し競合だとすると、§3.5 の対処で 0 に近いところまで戻る。**両方が効いた場合の ON − OFF は +1 s 未満**になる計算だが、**この 2 つは独立に効かない可能性があるので実測で確定**する（判断点 1）。

### 3.7 実機 Gate C run/20261227-124508 の一次実測と、FAIL 6 件の根治（2026-12-27）

`--step8a-only` の Run 22a / 22b が **PASS 71 / WARN 4 / FAIL 6** で完走した。`Xid 0`・`8010` 自動復旧・原本 20 leaf と working drive の `.bank128` / `.idx` 枚数不変・出荷 `443db65350dbde071a851c9350f419be` 非改変は FAIL に交わっていない。一次実体は `logs/tmp/gatec_step1/run/20261227-124508/s8a/arm_{s8aoff,s8apara,s8acool}.txt` と各 `s8a{off,para,cool}/strata-tp.log`（当時の arm 構成は arm1 = 8a OFF / arm2 = `CUT_PARALLEL` + `CLUSTER_MIN_ROWS=3` + `LOOKAHEAD` / arm3 = arm2 + `BANK_COOL`）。

| 実測（`l2pf:` と `loaded in` / 長文 prompt） | arm1（8a OFF） | arm2（8a ON・同期先読み） | arm3（+ `BANK_COOL`） |
|---|---|---|---|
| `l2pf: slot rows cut and copied` | 10,413.1 ms / 48 calls | **9,134.8 ms / 48 calls（-12.3%）** | 10,253.1 ms（+12.2%） |
| `l2pf: slot rows prewarmed from the file` | 15,035.0 ms / 48 calls / 48.82 GiB（**3.25 GiB/s**） | 1,472.7 ms / 48 calls / 48.82 GiB（次層で先に読んだ cache hit） | 1,326.2 ms |
| `l2pf: next layer rows prewarmed from the file` | 印字 0 行 | **41,637.4 ms / 47 calls / 47.78 GiB（1.15 GiB/s）** | 40,120.7 ms / 47 calls |
| `loaded in` | 58.3 s | 87.4 s（+29.1 s） | 86.7 s |
| 長文 `prompt_ms`（同一プロンプト） | 21,348.4 ms | 43,009.0 ms（+101.5%） | 44,411.6 ms |
| `warm: the prompt path, 64 tokens`（loadtrace） | 27,769.6 ms | **55,366.0 ms（+27,596.4 ms）** | 55,504.2 ms |

**成果 1（cut 並列 + 連続 3 行 cluster）**: 判定 `s8a_cut_shorten` は hard mode（短縮しなければ FAIL）で **10,413.1 → 9,134.8 ms の -12.3% PASS**。読む byte・1 行 unit 契約・claim / event の窓 1 line 規則を変えず、行 cut の memcpy を `fan_out` で割っただけで短縮した。**判断点 1（`cut` まで並列化する）は実測で支持された**。

**成果 2（`FNX_ZB_BANK_COOL` の否定決着）**: 上の表のとおり cut / `pread` とも悪化。§3.5 の 1 番と §2.2 の残問（Step 4f の「要確認 2」）は**押し出し競合では無い**で閉じ、`BANK_COOL` は 3 arm から外した（源码と単体テスト、測定スイッチとしては残す）。

**FAIL 原因 1: `next-layer` 41,637.4 ms（同期先読みが fill を止めていた）**
- loadtrace 17 地点の差分で、**+29 s の正体は `warm: the prompt path` の窓だけ**。`model: every card placed` 8,131.0 → 8,119.2 ms、`gguf: the dense/small tensors converted` 8,530.1 → 8,542.0 ms、`model: word tables read and page-locked` 3,623.8 → 4,961.7 ms と、層より前の phase は ±1.5 s しか動いていない。`loaded in` の差 58.3 → 87.4 s（+29.1 s）は、`warm: the prompt path` の差 27,596.4 ms と、load trace 3 節の合計差（OFF 25,448.1 ms → ON 52,244.9 ms で +26,796.8 ms）の窓に収まる、つまり **fill の内側だけで増えた時間**である。
- 真因は `FNX_ZB_LOOKAHEAD` が `fill_slot(q)` の途中で **次層の `warm_streamed_rows(q + 1)`（page を 1 枚ずつ touch する待ち込む walk）**を呼んでいたこと（v1.1 実装の `l2_pf.cu:2493-2494` / §3.3 の v1.1 版。run の印字 `l2pf: next layer rows prewarmed from the file 41637.4 ms in 47 call(s), 47.78 GiB` がそのままその walk の請求書になっている）。次層は router の選択が未確定なので**行を絞れない** = その層の file 行 47.78 GiB 全部を、GPU 計算と重ならない時間にコールド 1.15 GiB/s で読んでいた。自層 prewarm が 15,035.0 → 1,472.7 ms へ下がったのは「同じ byte を先に読んだ cache hit」の見かけで、合計は 48.82 GiB を 2 回読む形（= 仕事を増やしていた）。
- 加えてクラスタ一括 read は run の **hull（先頭行の終端から最終行の先頭まで）**をまとめて touch するため、母艦 GGUF の geometry（ヘッダ read-only 算術: gate/up 634,130 B・down 925,000 B / 専門家 1 行、各 card は FF 断片の半分を所有）で **hull / 実際に要る byte = 1.27〜1.41**（= 5/4 超）となり、隙間ぶんだけ過剰に walk していた。
- 根治:
  1. **次層要求を待ち込まない read-ahead hint へ置き換え**（`l2_pf.cu:2126` `hint_streamed_rows()` → `expert_fill.hpp:379 / :393 / :402` の `hint_runs` / `hint_row` / `hint_cluster` = `madvise(MADV_WILLNEED)`）。page を 1 枚も fault せず、新規確保・stream 指名 0。間に合わなければ自層 prewarm が従来どおり読み、間に合えば copy が cache hit する。load trace の印字名 `l2pf: next layer rows prewarmed from the file` は**要求した量**の測定としてそのまま残し、その旨をコードコメントに明記した。
  2. `touch_cluster()` に **hull 上限ガード**（`expert_fill.hpp:367`）。walk する byte が実際に要る byte の 1/4 を越える run は 0 を返して行単位の狭い walk へ倒す。母艦の 1.27〜1.41 はこの門を越えるので実機では行単位 walk（= off と同じ byte）になり、**隙間無く並ぶ bank 側 run（128 MiB 枠）は hull ≈ walked なのでクラスタ一括 read がそのまま効く**。
  3. bank span への `WILLNEED` 申込を `advise_bank_row_runs()`（`l2_pf.cu:2030`）として切り出し、warm と hint が**同じ 1 回の要求**を共有するようにした（二重要求の排除）。

**FAIL 原因 2: `loaded in` 58.3 → 87.4 s（原因 1 + 順序バイアス）**
- 上の loadtrace 差分どおり、**+29 s の主要因は原因 1**（同期先読み）で、boot 側の別 phase ではない。
- ただし arm 間の**絶対値は順序バイアスで歪む**。arm1 は停止した `8010` が載せた重みの分だけページキャッシュが warm で prewarm 48.82 GiB が **3.25 GiB/s**、arm1 自身の 147.6 GiB ストリーム（`STREAM_MIB`）の後に起こった arm2 / arm3 の同じ読みは **1.15 GiB/s**（コールドの実速）。`/proc/sys/vm/drop_caches` は `0200 root` でこの環境の運用者から書けないため、**arm を起こす前に drop を試み、書けなかったら `DROP_CACHES=denied` と arm 記録へ残し、起動前の `Cached` / `MemAvailable` も採る**運用へ改めた。書けない環境では `loaded in` と `prompt_ms` の判定を**同じコールド条件の arm2 → arm3** で比べ、arm1 をまたいだ比較は所見として併記する。
- 原因 1 を消した後は、同じ warm/cold 配列でも arm3 の next-layer は申込ぶんだけで、`s8a_lookahead_async` が「next-layer が自層 prewarm の 25% を越えたら FAIL（同期コピーへ戻った合図）」として機械的に検出する。

**FAIL 原因 3: ランナー 3 件（`l2status_ref_off.json` と `load '?'`）**
- `s8a_status_keys_{s8aoff,s8apara,s8acool}` は `l2_cmp` が基準 JSON を読むが、`l2status_ref_off.json` を作っていたのは Run 5x 系の `run_gatec_step1.sh:4729` / `:4761` だけで、**`--step8a-only` では一度も生成されなかった**（Step 7c で踏み抜いた「前段 Run の残骸依存」と同じ形）。
- 根治: **Run 22 自身の中で基準を自己採取**する。Run 22b の先頭で同じ run/ の `baseline_8010_l2status.json` を copy し、arm 側ではそれが採れていなければ**その arm 自身の `/v1/l2/status` dump** を基準へ回す。判定は `[ -s "$RUNDIR/l2status_ref_off.json" ]` で守り、基準が無い環境では WARN（比較 skipped）に落とす。`s8a_arm_off` の `load '?' s` は未定義変数 `LOADED_S` を読んでいた表示漏れで、arm 記録の `LOADED_S` を読む形へ直した。
- mock へは `s8a_status_ref_seeded`（Run 22 が自己採取しているか）・`s8a_lookahead_nonblocking`（次層 hint が非同期で無ければいけない）・arm ノブ集合の更新（arm2 = 2 ノブ / arm3 = 3 ノブ / `BANK_COOL` を arm に混ぜない）を追加し、変異は (88)〜(96) の 9 本（`arm2_gains_lookahead` / `arm3_loses_lookahead` / `arm3_gains_settled_bank_cool` / `lookahead_back_to_sync_copy` / `cluster_hull_guard_loosened` / `readahead_waits` / `status_ref_baseline_seed_dropped` / `status_ref_arm_fallback_dropped` / `status_ref_guard_broken`）を追加した。

**arm 構成の改定（Run 22b）**: 「並列 + クラスタ単体の純粋な短縮効果」と「先読みの上乗せ」を分けて測るため、**arm1 = 8a OFF / arm2 = `CUT_PARALLEL=1` + `CLUSTER_MIN_ROWS=3`（先読みなし）/ arm3 = arm2 + `LOOKAHEAD=1`** へ改めた。判定は 20 本（`s8a_arm_cut`・`s8a_answer_cut`・`s8a_lookahead_worth`・`s8a_lookahead_async` を追加、`s8a_arm_cool`・`s8a_answer_cool`・`s8a_bank_cool_effect` を廃止）。


---

## 4. Step 8b：DeepSeek 教師 → Qwen3.8 少数エキスパート機能蒸留 → 推論接続パイロット

### 4.1 Step 7 の幾何蒸留と `xmoe_rw` の機能蒸留は別物（分工）

| 観点 | Step 7 の幾何蒸留（現に実装済み） | `xmoe_rw` の機能蒸留（read-only 参照 @ `2e852d3`） |
|---|---|---|
| 入力 | ドナー GGUF の**重み行列そのもの**（ヘッダ索引＋行単位 `pread`） | **活性タップ** `h_pre` / `h_post` と教師の条件テンソル（`src/xmoe_rw/distill_synth.py:629-685`） |
| 変換 | 次元軸の対応付け（pad / slice / transpose）＋再量子化 | 低秩 bridge の適合。`h~ = h_pre + alpha * up(down(h_pre))`、`alpha` 初期値 0 で**厳密な恒等から出発**（`src/xmoe_rw/cold_clone_rw.py:7-13`） |
| 採点 | bridge が自分で返した `teacher_targets` との cosine ≥ 0.50 と有限性・量程検査（`tools/l7_distill.py:56-60`、docstring `:16-20`） | `L_think = MSE(rms(h~), rms(h_post)) + (1 - cos(h~, h_post))`（`src/xmoe_rw/jit_synthesis.py:1203-1211`）。4 方式を同一 wall-clock 予算で比べ、`delta_cos_*`（空プロンプト差分）で採点（`src/xmoe_rw/distill_bench_methods.py:1-36`） |
| 母艦の**実行**を見ているか | **見ていない**（重み同士の照合だけ） | **見ている**（実推論のタップを使う） |
| 出力 | 母艦 shape のフル行 → `bank_split` で `.bank128` | 単一 `.safetensors` の 4 領域（`anchor_lora.*` / `bridge.*` / `guest_lora.*` / `coactivation.*`。`src/xmoe_rw/interface_lora.py:1-20`） |

**Step 8b は「機能蒸留の適合手段を使って、書き出し先だけ Step 7 の結晶（`.bank128`）に揃える」**のが核心。重み変換だけの Step 7 では、ドナーの**振る舞い**を移せず、形しか移せない（cosine 検査は重みの健全性を見ていて、会話の正しさを見ていない）。

### 4.2 教師と母艦の一次実測（ヘッダのみ、テンソル本体 read 0）

| 項目 | 母艦 Qwen3.8 | 教師 DeepSeek-V4.1-Flash | 検体 A Qwen4-35B-A3B（参考） |
|---|---|---|---|
| GGUF `arch_namespace` | `qwen4exp` | `deepseek41` | `qwen4exp` |
| 指紋 | `sha256:32a3beb2dba37d44…` | `sha256:e8c9f5cc48df1730…` | `sha256:14ef449496778fe9…` |
| 層数 | 48 | 40 | 41 |
| $d_{model}$ | 2,560 | 5,120 | 2,048 |
| $d_{ff}$（専門家） | 640 | 2,304 | 512 |
| 専門家数 / 使用数 | 512 / 10 | 384 / 6（+ shared 1） | 256 / 8 |
| 語彙 tokens SHA | `f307bf31f9c6130c…`（248,320） | `ab8d16d71b3a9d12…`（129,280） | **母艦と一致** |
| ファイル | 2 shard / 83,863,586,496 B | 7 shard / **303,703,617,056 B**（HDD） | 2 shard / 35,184,587,040 B（HDD） |
| 1 専門家あたり | 平均 1,998.4 KiB | 平均 **11,875.5 KiB** | 平均 1,926.2 KiB |
| 既知口の外側（`unknown_axes`） | 22 軸 | 31 軸 | 22 軸 |

出典: `logs/tmp/step8_probe/qwen_hint.json` / `ds_hint.json` / `a_hint.json`（`out/Strata/tools/l7_hints.py` で生成、テンソル本体 read 0）。

- 教師の生重みを母艦へ直接挿せない理由は数値で明確：**$d_{model}$ が 2,560 と 5,120 で違い、$d_{ff}$ も 640 と 2,304、専門家数も 512 と 384、語彙も別**。検体 A と違って pad でもembedできない。
- 教師は 1 専門家あたり母艦の **5.9 倍**（11,875.5 / 1,998.4）あるので、**「教師の専門家を持ってくる」ではなく「教師の振る舞いを母艦の 1 行へ凝縮する」**のが唯一現実的な形。

### 4.3 C++ 側の現状：既存フックと未接続部分（行番号付き）

**使える（すでに結線済み）**

| 目的 | 実在箇所 |
|---|---|
| 台帳の無停止世代切替（`POST /v1/l4/catalog/reload`） | `terminal/serve/server.py:10293`、`engine/src/split/src/l4_reload.hpp:1-31`、`:137`（reload は `open_list(..., model_id = "")` で台帳名の一致要求を迂回）、サーバ側の実行可否語 `l4_reload=1`（`server.py:5851-5856`） |
| 結晶行を arena / prefill の read に返す口 | `l4_bank.hpp`（`FNX_L4_BANK_FILL` `:77-80`、`FNX_L4_PF_BANK` `:92-98`）、`l2_pf.cu:2285-2299`（bank 優先）、`prefill.cu` 側も同じ door |
| 帰化席（L1 への forced 配置） | `l2_naturalize.hpp:1-3`（coldest を追い出して席を渡す）、`:14-16`（L1 24,460 席は定常状態ですべて所有者あり）、`:26-31`（席の書換は quiet 境界のみ）、`:583-591`（quota 既定 0、上限 4,096）、`:593-596`（`FNX_L2_NATURALIZE_SRC`） |
| **差分行を host で再構成して席へ載せる**（`FNX_L2_NAT_DELTA=1`） | `l2_naturalize.hpp:571-580`（off = 差分 organ を理由文で拒否 / on = 基準を開き digest を比較して 1 行ずつ再構成、`delta_decode.hpp`） |
| prefill 側の差分畳み込み（基底 GEMM の後に足す方式 C） | `delta_apply.hpp:1-24`、`delta_fold.hpp:1-20`、`l2_pf.cu` の `fold_plan()`。rank cap 既定 8（`delta_fold.hpp:55-74`、`DA_RANK_MAX = 8` は `delta_apply.hpp:45`）、MiB cap 既定 128（64 + 64）（`delta_fold.hpp:76-90`） |
| 差分 3 タグと検証 | `bank128.hpp:75-80`、`:681-683`、`:883-932` |
| 別 model_id 台帳の boot 時拒否／reload 時の扱い | `l4_catalog.hpp:361-365`（boot は厳密一致）、`tier_catalog.hpp:704-724`（同一 model_id の重複台帳は拒否）、`:766-770`（`find(model_id)`） |
| L4 階層の hot path 規律（HDD を decode で読まない） | `tier_catalog.hpp:772-781`、`l4_catalog.hpp:449-456`（asset 1 回だけ route 判定） |

**まだ結ばれていない（Step 8b が埋める場所）**

| # | ギャップ | 一次根拠 |
|---|---|---|
| G1 | **機能蒸留の本体（活性タップ適合）が Strata 側に無い**。`tools/l7_distill.py` は bridge が返した行を母艦 shape へ畳んで cosine ≥ 0.50 で検査するだけで、母艦の**実行結果**を見ていない（`tools/l7_distill.py:16-20`、`:56-60`）。`xmoe_rw` の `h_pre` / `h_post` 適合は Strata の結晶形式へ落ちていない |
| G2 | **差分結晶の出力口が閉じている**。`l7_distill.py` の CLI に差分指定は無く（`--payload-class` の既定は `COLD_STREAM`。`tools/l7_distill.py:1402-1433`）、Step 6b の結晶化も `target=delta` を明示拒否して `mother` しか書かない（`l6_idle.hpp:130-136`、`:490-497`） |
| G3 | **Decode 側の差分畳み込みが存在しない**。`FNX_DEC_DELTA_FOLD` はリポジトリ内に読み手が無い（grep 0 件。計画だけが `docs/step0_to_step4_commit_report.md:603` に残る）。差分を decode で効かせるには現状 `FNX_L2_NAT_DELTA=1` で host 再構成して席に載せるしかない（`l2_naturalize.hpp:577-580`） |
| G4 | **リクエスト単位の席選択 API が無い**。制御口は `/v1/l4/catalog/reload`（`server.py:10293`）、`/v1/l2/demote`（`:10370`）、`/load` / `/unload`（`:10203` / `:10213`）だけで、「このリクエストはコード生成だからこの結晶を効かせる」という口が無い |
| G5 | **品質ゲートが母艦の会話非劣化を測っていない**。Step 7 のゲートは重みの健全性（`tools/l7_distill.py:56-60`）と結晶の真正性（`l7_adopt`）で、golden 会話の回帰は Gate C が 1 バイト一致を見るが（PR #23 `s7c_answer_vs_before`）、**「結晶が効いた状態で一般会話が劣化しないか」を測る項目は無い** |

### 4.4 案 A パイロット（確定手順）

1. **教師実行**: 検証環境でもう 1 台（または同じ GPU の別プロセス）で DeepSeek-V4.1-Flash を動かし、コード生成プロンプト集で `h_post` 相当（最終 FFN 出力の層別タップ）を採取する。教師は HDD にあるため、hot path ではなく**オフライン採取**（`tier_catalog.hpp` の hot path 規律に触れない）。
2. **母艦タップ**: 同じプロンプトを母艦へ流し、層別の `h_pre` / `h_post` を採取。`xmoe_rw` のタップ語彙は `[N]` / `[1, N]` / `[T, N]` / `[B, T, N]` を正規化して扱う（`cold_clone_rw.py:22-27`）。
3. **適合**: 母艦の表現空間で ①低秩 bridge、②または少数の専門家行（母艦 1 行 = 平均 1,998.4 KiB）を、`held-out` セットで採点して選ぶ。採点関数は `distill_bench_methods.py` の 4 方式（closed-form ridge / ridge + residual MLP / ridge + fork SwiGLU / 現行 bridge）をそのまま参照実装として使い、**予算 wall-clock 固定で比較**する（`distill_bench_methods.py:3-13`）。
4. **結晶化**: 選れた行を `tools/l7_distill.py` の出口（`bank_split` → `l7_adopt` → `.lock` 台帳）へ流す。**`model_id` は PR #23 で確立した `<base>-<node16>@mf<mother16>` の座席名**を使い、母艦指紋 `32a3beb2dba37d44` を刻む。
5. **着地**: `POST /v1/l4/catalog/reload` で無停止編入。帰化席として L1 へ載せるかは**判断点 3**で決める（載せないなら L2/L3 の供給だけで効く行を選ぶ）。
6. **評価**: §4.6 の 3 本立て。

### 4.5 対象席の設計（何処へ何席）

- **被害者は「最も冷たい所有者」**で決まる（`l2_naturalize.hpp:14-16`、victim scan は `zero_boot.hpp:99-101`で空席を最優先、その次が heat 最低）。したがって**一般会話で滅多に fire しない行が追い出される**ので、副作用は構造的に小さい。この主張は heat で検証可能（`server.py:10031` の `/api/expert-heat`、`terminal/serve/expert_heat.py`）。
- 席数は **8 席から**（Step 7b / 7c の実機で `FNX_L2_NATURALIZE_QUOTA=8` を通した実績。上限は 4,096、`l2_naturalize.hpp:583`）。母艦 1 行 1,998.4 KiB × 8 = **15.6 MiB** で、prod の L2 空き 1,575 MiB（`/v1/l2/status` 実測 `tier_free_mib`）に対して 1% 未満。
- 層の選び方は専用语彙ではなく **heat 統計の上位 / 下位から**決める（コード生成プロンプトで fire 率が上がる層と、常時会話で低い層の交差）。`expert-routes.bin` の heat を根拠にする（`l2_naturalize.hpp:15-16` が参照しているファイル）。

### 4.6 コスト比較と副作用（一次数値からの算術）

| 形 | 1 席ぶんの実測コスト | 既存口 | 副作用と評価 |
|---|---|---|---|
| 母艦互換フル行（置換） | 1,998.4 KiB（母艦 hint 実測平均） | `FNX_L2_NATURALIZE`（席）、`FNX_L4_BANK_FILL` / `FNX_L4_PF_BANK`（供給） | 追い出された母艦 expert は cold。heat で fire 率 0 を確認できる行だけ選ぶ。一般会話の greedy 一致は Gate C で測る（G5） |
| 差分を host で再構成して席へ | 同上（席は 1 行ぶん）＋差分 bank の basis | `FNX_L2_NAT_DELTA=1`（`l2_naturalize.hpp:577-580`） | 母艦基底を残したまま挙動を変えられる。ただし再構成は host 1 行ずつ |
| prefill 差分畳み込み | **rank 1 项 = 4,915,200 ch × 4 B = 18.75 MiB**、基底 1 つ 2 × 1.27 MiB（`delta_fold.hpp:86-88`） | `FNX_PF_DELTA_FOLD`（既定 MiB cap 128 = 64+64） | rank 8 では basis 150 MiB で cap を越える。**rank ≤ 3 か MiB cap 引き上げが要る**。decode へは効かない（G3） |
| 専用切替（コード生成のときだけ台帳を差し替える） | 台帳ファイルの差だけ（reload 1 回） | `FNX_L4_CATALOG_RELOAD_ALLOW_LIST=1`（`l4_reload.hpp:20-26`、`:137`） | 既存 API で実現できる。ただし reload 自体は全 window に効く（会話中は `republish` の publish-first 規律で無傷、`l4_reload.hpp:23-31`） |
| 常時編入 | 同上 | 同上 | 全会話へ効く。非劣化の実測が必須（G5） |

**結論（設計としての推奨）**: 第 1 パイロットは **フル行 8 席（母艦互換）＋ reload による常時編入**とし、`LOWRANK_DELTA` は basis コスト（rank あたり 18.75 MiB）と decode 未接続（G3）を踏まえて **第 2 パイロット**に回す。

### 4.7 評価ベンチ（新規に用意するもの）

1. **コード生成**: 手元の `logs/tmp/gatec_step1/` にある greedy 比較資産（`det_soft_cmp` 系）と同じ形で、固定プロンプトで temperature 0 の一致率と pass/fail を測る。
2. **一般会話非劣化**: `terminal/serve/chat_golden.json`（既存）を結晶適用前後で比較し、**結晶の座席名が変わる前と 1 バイト同じ**であることを期待する項目ではなく**劣化の上限**として測る。
3. **コスト**: `prompt_ms` / decode tok/s / `/v1/l2/status` の `tier_free_mib`・`banks_demoted`・`last_promote_ms`（`server.py:10164`）。

（この 3 本の評価は Step 8b の**新規 Gate 項目**で、既存 Gate C の項目を置き換えない。）

---

## 5. Step 8c：本番 `8010` 昇格と即時ロールバック

### 5.1 本番の現状（read-only 実測）

| 項目 | 実測 | 出典 |
|---|---|---|
| 稼働中のバイナリ | `/run/media/utamaru/SSD-PUTU3C/strata-tp/Strata/engine/strata-split-2-sm75` = **`7eb606540e4b51cf0e62c7dc9229582f`**（2026-12-22 19:14） | `md5sum`、`ps` の起動経路 |
| 本番 home の git | `96371d5c8`（= PR #10 マージ、Step 1 時点） | `git -C .../strata-tp/Strata log --oneline -3` |
| 本番 home のロールバックコピー | `engine/strata-split-2-sm75.bak*` **15 件**（untracked） | `ls` 実測 |
| リポジトリ内の出荷コピー | `out/Strata/engine/strata-split-2-sm75` = **`443db65350dbde071a851c9350f419be`**（2026-12-24 02:11） | `md5sum` |
| 検証 stage | `logs/tmp/gatec_step1/stage_strata/engine/strata-split-2-sm75` → `build_sm75/src/split/strata-split-2` = **`0a79c225fd11d1483f5cdc852f18a7a1`** | `md5sum` |
| `cuobjdump -arch sm_75` リソース表 | 出荷 7,533 行 / stage 7,533 行、**差分 0 行** | 実測（ビルド非実行） |
| 階層設定 | `FNX_L2_BANK_MIB=128`、`FNX_L2_PF=1`、`FNX_L2_DEC=1`、`FNX_L2_GIB=8.0`、`FNX_L2_RESERVE_GIB=2.0`、`FNX_PF_STAGE_MIB=384`、`FNX_PF_PASS=2`、`FNX_L2_DYN=2`、`FNX_L2_DROP_HOST=2`、`FNX_RAM_LIMIT_GB=56` | `/proc/633555/environ` |
| L2 tier 実況 | `banks_total 51 / banks_active 51 / banks_demoted 0 / tier_free_mib 1575 / bank_mib 128` | `GET /v1/l2/status` |
| L4 系ノブ | **`FNX_L4_*` は 1 つも立っていない**（catalog 未使用） | `/proc/633555/environ`（grep 0 件） |
| 画像生成 | `backend = xmoe_rw_jit`（live） | `GET /v1/status` |
| conf | `/run/media/utamaru/SSD-PUTU3C/strata-tp/strata_tp.prod.conf`（`MEM_CAP_GIB 56` / `CPU_PCT 50` / `VRAM_PCT 100` / `HOST_RAM_GIB 32` 等） | `rg -n "FNX_\|ZB128"` |
| ラッパ | `out/run_strata_prod_8010.sh`（`STRATA_TP_HOME` / `STRATA_TP_CONF` を既定で設定。実験ノブは起動前に unset。pkill 不使用。`logs/prod_8010.opts` で同じ構成に復旧） | `out/run_strata_prod_8010.sh:43-44`、`:78-111` |

### 5.2 昇格手順（設計。実行は Step 8a / 8b 実機 Gate C の後）

1. **事前**: Gate B（`cuobjdump` 差分 0 行・警告 0）と Gate C（`--step8a-only` / `--step8b-only`）で `FAIL 0` を確認した stage バイナリを使う。
2. **本番停止**: `out/run_strata_prod_8010.sh` の復旧作法に従い、pidfile（`out/logs/prod_8010.pid`）が指す PGID だけを止める（pkill 不使用）。停止前に `GET /v1/l2/status` と temperature 0 の生成 sha を採取しておく（4f までの方針）。
3. **配置**: 本番 home へ新しいバイナリを置く。既存の慣例どおり、古いものは `engine/strata-split-2-sm75.bak.<日付>` で残す（実測 15 件が既に同じ運用）。**conf は変えない**（新規ノブはすべて既定 OFF なので、conf 追記なしで挙動は同一）。
4. **起動確認**: `--daemon` で起動 → `GET /health = 200` → 採取した sha との一致 → `/v1/l2/status` の `banks_active == banks_total`。
5. **ロールバック**: sha 不一致・health 非 200・`Xid` 検出のいずれかで `.bak.<日付>` を戻して同じ起動確認。**ロールバックに conf 編集は不要**（既定 OFF が本番挙動）。
6. **ノブ解放は段階的に**: `FNX_ZB_CUT_PARALLEL` → `FNX_ZB_LOOKAHEAD` →（Step 8b の結晶台帳）の順で**1 つずつ** conf キーへ加え、各段で sha / Xid / `tier_free_mib` を比較する。`run_strata_prod_8010.sh` は本番 conf にキーの無い実験ノブを unset する（`:78-111`）ので、**昇格させるノブは conf キーとして明示**すること（env 継承に頼らない）。

### 5.3 出荷バイナリと stage の差分（Step 8c の根拠）

- MD5 は異なる（`443db653…` と `0a79c225…`）が、**`cuobjdump --dump-resource-usage -arch sm_75` の出力は 7,533 行で完全一致**。つまり sm_75 のカーネル資源（REG / STACK / SHARED）は 4f 以降 1 つも動いていない。
- 差分はホスト側（C++ / Python）にある。**Step 8a はホスト側の read / copy 配線だけ**なので、この状況は変わらない（Gate B の差分 0 行が条件）。

---

## 6. Gate A / B / C 検証計画

### 6.1 Gate A（CPU・GPU 非接触）

- `l3_pool` / `expert_fill` の机上テストに **クラスタ run の一致**を追加：`read_spans(e0, e1)` の 1 run 一括 read と 1 行ずつの `fill_row` が**バイト一致**であること（境界 3 件：先頭 / 中間 / 末尾）。
- **cut 並列の決定性**：同一行集合を 1 本で切った結果と 8 本で切った結果が一致（`fan_out` の範囲分割は行単位）。
- **窓 1 line 規則の非破壊**（`l2_pf.cu:2150-2172`）：claim 順・event 記録順が変わっていないことをテストで固定。
- ノブ 4 つの **off 契約**：未設定時に `read_spans` 一括 path を呼ばず、新規スレッド 0・印字 0。
- Step 8b: 蒸留候補の**品質ゲート**（母艦実行を使うため CPU 再現は tap JSON の replay。`xmoe_rw/src/xmoe_rw/jit_replay.py:1-13` の形を参照）。
- 実測（2026-12-27・`CUDA_VISIBLE_DEVICES=""`）: C++ 単体 51 run のうち **50 pass / 1 fail**。fail 1 件は `card_check_test`（GPU 実機前提の環境既存 failで、Step 7 時点の基準 `logs/tmp/s7a_gateA_cpp.txt` / `logs/tmp/s7c_gateA_cpp.txt` と同じ収支。基準は 51 / 50 / 1）。新規 `zb_cluster_fill_test` は **35 check / 0 fail**（クラスタ成立の 3 行 / 2 行境界、連続・非連続の分断、1 本 cut と複数本 cut のバイト完全一致、異常入力と拒否時の fail-closed、4 ノブ既定 OFF で work と印字が増えないこと）。集計は `logs/tmp/s8a_gateA_cpp.txt`、ビルド警告 0 行（`-Wall -Wextra`）。

- 実測（2026-12-27 午後の根治後・`CUDA_VISIBLE_DEVICES=""`）: C++ 単体 **51 run 中 50 pass / 1 fail**（fail は `card_check_test` のみ = GPU 実機前提の環境既存 failで、Step 7 時点の基準 `logs/tmp/s7a_gateA_cpp.txt` / `logs/tmp/s7c_gateA_cpp.txt` と同じ収支）、**-Wall -Wextra の診断 0 行**（`build_diag_total=0`）。新規 `zb_cluster_fill_test` は **50 check / 0 fail**（v1.1 の 35 check から +15）。追加した 15 check は ① `touch_cluster()` の hull 上限が run/20261227-124508 の geometry で拒否され（カードが行列の半分ずつを所有する configuration で `touch_cluster(card, e0, e0+3) == 0`）、隙間の無い run では通ること、② `hint_row()` / `hint_cluster()` は `madvise(MADV_WILLNEED)` の申込だけで**宛先へ byte を 1 つも書かない**こと、③ 拒否範囲では false / 0 を返して呼び手の行単位 walk へ倒れること、④ 既定 OFF で work も印字も増えないこと。集計は `logs/tmp/s8a_gateA_cpp.txt`。

### 6.2 Gate B

- `build_sm75` 再ビルド・警告 0。
- `cuobjdump --dump-resource-usage -arch sm_75` = **7,533 行で `logs/tmp/s3i_res.txt` と差分 0 行**、`sm_75 34 / sm_120 35 / sm_120a 1` の ELF 構成不変、新規カーネル 0。
- 4 バイナリ MD5（出荷 `443db65350dbde071a851c9350f419be`・stage `0a79c225fd11d1483f5cdc852f18a7a1`・`bank_split` `bae5921f52bc1ec0ac1996f27fcdd5a1`・`l7_adopt` `9450b69a238585170eb657a37cf4996f`）と `draft_vocab_en.bin` の存在確認（stage 更新時は stage 側だけ新値へ同期し、**出荷は触らない**）。
- docs / links / Pages / 用語チェック（`tools/check --only docs`、`tools/check_links.py --anchors`、`tools/pages_build.py`、`logs/tmp/pages_verify.py`）。
- 実測（2026-12-27・`build_sm75` 増分ビルドのみ / 出荷は `--deploy` せず読むだけ）: ビルド rc=0・gcc 警告 0 行、**stage MD5 `b3d0f6490425e71ab7a7557a21a7fb15`**、`cuobjdump --dump-resource-usage -arch sm_75` は 7,533 行で基準 `logs/tmp/s3i_res.txt` と **差分 0 行**、シンボル 3,542 → 3,542（既存シンボルの増減 0・追加レコード 0）、ELF の arch 構成 sm_75 34 / sm_120 35 / sm_120a 1 のまま（`logs/tmp/s8a_gateB.txt`）。出荷 `engine/strata-split-2-sm75` は `443db65350dbde071a851c9350f419be` の不変を確認。
- 実測（2026-12-27 午後の再ビルド・`CUDA_VISIBLE_DEVICES=""` / `nice` 増分のみ / 出荷は読むだけ）: ビルド rc=0・gcc 警告 0 行・error 0 行、**stage MD5 `bf9cd9228ead86846d3fbea097268862`**（`build_sm75/src/split/strata-split-2` と `logs/tmp/gatec_step1/stage_strata/engine/strata-split-2-sm75` が同値）、`cuobjdump --dump-resource-usage -arch sm_75` は 7,533 行で基準 `logs/tmp/s3i_res.txt` と **差分 0 行**、シンボル表 3,542 → 3,542（既存の増減 0・追加レコード 0）、ELF arch 構成 sm_75 34 / sm_120 35 / sm_120a 1 のまま（`logs/tmp/s8a_gateB.txt`）。出荷 `engine/strata-split-2-sm75` は `443db65350dbde071a851c9350f419be` の不変。前段の実測（stage `b3d0f6490425e71ab7a7557a21a7fb15`）は run/20261227-124508 を走らせた stage で、上記の根治で置き換わった。

### 6.3 Gate C（実機・ランナー `logs/tmp/gatec_step1/run_gatec_step1.sh`）

- `--step8a` / `--step8a-only`（**Run 22a / 22b**・ランナー結線済み、**実機 Gate C は未実施**）:
  - **Run 22a（エンジン非起動）**: 4 ノブ既定 OFF を源码で一次確認（`env_says` = ちょうど `"1"` / `env_int("FNX_ZB_CLUSTER_MIN_ROWS", 0)` / clamp の 1..64）+ CPU 単体 5 本（`zb_cluster_fill_test`・`expert_fill_test`・`l3_pool_test`・`zb_fan_out_test`・`zb_page_drain_test`）+ Gate B の sm_75 収支照合 + 資産枚数。判定は `s8a_default_off` / `s8a_cpu_all` / `s8a_gate_res` / `s8a_assets`。
  - **Run 22b（stage を 3 回おこす同一条件対照）**: 共通 env は `FNX_ZERO_BOOT=1 FNX_PF_TIMING=1 FNX_L4_CATALOG=<4a のクリーン台帳> FNX_L4_PF_BANK=1`。**arm1 = 8a ノブ無し（現行）/ arm2 = `FNX_ZB_CUT_PARALLEL=1 FNX_ZB_CLUSTER_MIN_ROWS=3`（先読みなし）/ arm3 = arm2 + `FNX_ZB_LOOKAHEAD=1`**（同一プロンプト・同一 greedy）。arm を起こす前に `/proc/sys/vm/drop_caches` を試し、書けなかった arm は `DROP_CACHES=denied` と起動前 `Cached` / `MemAvailable` を arm 記録に残す（§3.7 の順序バイアス対策）。`FNX_ZB_BANK_COOL` は決着済みなので arm に入れない。
  - 判定 20 本: `s8a_arm_off` / `s8a_arm_cut` / `s8a_arm_para`、**`s8a_cut_shorten`**（`l2pf: slot rows cut and copied` の実 ms。判定 helper は `hard` mode = **短縮しなかったら FAIL**）、`s8a_warm_total`（arm2 の prewarm + cut。先読みを足さない純粋な効果）、`s8a_lookahead_worth`（arm2 → arm3 の上乗せ = 悪化しない契約）、**`s8a_lookahead_async`**（next-layer が自層 prewarm の 25% を越えたら FAIL = 同期コピーへ戻ったことの検出。run/20261227-124508 では 41,637.4 ms = 2,827%）、`s8a_load_seconds`（`loaded in X s`。drop を書けない環境は同条件の arm2 → arm3 で判定）、`s8a_prompt_ms`、`s8a_off_quiet`（`LOOKAHEAD` を立てない arm1 / arm2 に next-layer 印字が 1 行も無いこと）、`s8a_answer_cut` / `s8a_answer_para`（生成文一致）、`s8a_repeat_*`（同一プロセス内 greedy 2 本 1 バイト一致）、**`s8a_status_keys_*`（`/v1/l2/status` キー集合不変。基準 JSON は Run 22 自身が同じ run/ から自己採取する）**、`s8a_streams_*`、`s8a_bank_rows_*`、`s8a_banks_home_*`、`s8a_src_untouched`（原本 inode / size / mtime 不変）、`s8a_restore`、`s8a_binaries`（出荷 md5 非改変）、`s8a_time`。終端で既存の `Xid 0`・全バンク active・`8010` 自動復旧を踏む。
  - `--step8a-only` は Run 19 / 20 / 21 を走らせない（Run 19 の門は `STEP7B_ONLY`、Run 20 の門は `STEP7C_ONLY`、Run 21 の門は `STEP8A_ONLY` で除外）。生成物は `run/<stamp>/s8a/` の中だけ。
  - 実測は §3.7 に run/20261227-124508（cut -12.3% PASS・`BANK_COOL` 否定決着・次層同期読込 41,637.4 ms と `loaded in` +29.1 s の解析）を記録した。§3.6 の算術は**cut 側のみ実測で支持され、先読み側は同期実装だと悪化**するという反証付きで更新済み。非同期 hint へ改めた後の arm3 実測（Run 22b 再走）は未実施。
- `--step8b` / `--step8b-only`（Run 23a / 23b）: 結晶 0 枚基準 → 8 席結晶 → `republish` → **コード生成評価**・**golden 会話非劣化**・`tier_free_mib` 変化・結晶の `l7_adopt` 同母艦受理／別母艦拒否・座席名の重複 0。
- Run 20 / 21 の暗黙依存を無くす（Step 7c で実際に踏み抜いたので、`--step8*-only` は単独起動で自己完結させる）。

---

## 7. 判断点（4 点・2026-12-27 に確定 / 実装は確定案どおり）

### 判断点 1: Step 8a の並列化対象（cut までやるか、read 先読みだけか）

- **確定（2026-12-27）: `read` 先読みだけでなく `cut` まで並列化する**。`FNX_ZB_CUT_PARALLEL` / `FNX_ZB_CLUSTER_MIN_ROWS` / `FNX_ZB_LOOKAHEAD` / `FNX_ZB_BANK_COOL` の 4 ノブをすべて既定 OFF で実装し、Run 22b へ `FNX_ZB_BANK_COOL` の OFF vs ON 対照 arm を入れて、`.bank128` 読みが GGUF 原本のページキャッシュを押し出しているかを `s8a_bank_cool_effect` で実機切り分けできるようにした。
- 推奨根拠: 1 本 0.38 GiB/s / 8 本 1.90 GiB/s の実測（`expert_fill.hpp:273-279`）に対し、read 先読みだけでは ON 側 cut & copy の +4.2 s/pass（`s4pon/strata-tp.log:163`）に触れない。既存 scratch ring と event 規律（`l2_pf.cu:2150-2172`）を変えない形で入れ、bad case は fail-closed で従来 door に戻す。
- 代替: read だけ先読み（低リスク / 利得は §3.6 計算で半分かそれ未満）。
- 代替: cut 並列のみで `FNX_ZB_LOOKAHEAD` を切ると、pass 跨ぎ cold 化（Pass 2 / Pass 3）は残る。

### 判断点 2: 動的しきい値 3 の数え方（同一 tensor か、同一 `.bank128` run か）

- **確定（2026-12-27）: 同一 tensor・同一カードで連続専門家 3 行以上**（`.bank128` 行は既存の行 unit 契約を維持）。判定は `cluster_worth()` = `min_rows > 0 && count >= min_rows`（`zero_boot.hpp:562`）、ランナー側既定は 3。
- 推奨根拠: 「同一 tensor・同一カードで連続専門家 3 行以上」で run を組む（`read_spans()` は tensor ごとに 1 本しか返さず、`coalesce_spans()` はアドレス隣接で畳む。`.bank128` 行は 1 行 1 pread ですでに unit が決まっている `l2_pf.cu:2163-2172` のため、bank 側は既存の行 unit を崩さない）。
- 代替: 閾値を 4f の窓（8 行）に揃える。成立率は下がるが syscall 削減は大きい。
- 代替: 閾値を 1 にして常に run 化する。端数行で `read_spans` が 0 を返すケースが増え、従来 path との分岐が太る。

### 判断点 3: Step 8b の結晶を L1 席へ載せるか（`max_tier` の扱い）

- **確定（2026-12-27）: 第 1 段は `max_tier=L2` の供給のみ**（L1 載せはコード生成専用の Stage 2 に回す）。
- 推奨根拠: 第 1 パイロットは L2/L3 供給のみ（`max_tier=L2` を維持）。Step 7c で 42 回 handshake の実機実績があり、L1 forced 書込 0 を保てる（PR #23 §15.8 確定）。帰化席（L1）へ載せると決定性の議論（`l2_naturalize.hpp:29-34`）と追い出し会計が絡むので、**載せる場合はコード生成専用セッション限定**で Stage 2 に回す。
- 代替: 8 席を最初から L1（効果は最も見えやすい。一般会話の非劣化測定要）。
- 代替: 差分のみ（`FNX_L2_NAT_DELTA=1`）。basis コストと decode 未接続（G3）が重石。

### 判断点 4: コード生成専用切替の実現方法

- **確定（2026-12-27）: `FNX_L4_CATALOG_RELOAD_ALLOW_LIST=1` の台帳スコープ切替**（4 ms 無停止 `republish` で通常カタログ ↔ コード生成カタログを差し替える）を第 1 段階にする。
- 推奨根拠: 台帳スコープの切替（`FNX_L4_CATALOG_RELOAD_ALLOW_LIST=1` で reload list を差し替える）。既存 API・既存規律で動く（`l4_reload.hpp:20-26`、`:137`）。
- 代替: `/v1/l4/catalog/reload` に結晶の選択引数を足す（エンジン側に 1 個パラメータ増。fail-closed の前例は多いが、reload の原子性議論が増える）。
- 代替: 常時編入（実装は最小、ただし一般会話への非劣化を Gate C で必須計測）。

---

## 8. メモリ・容量試算（一次数値からの算術。**実測ではない**）

| 項目 | 値 | 根拠 |
|---|---|---|
| 母艦 1 専門家行（平均 / 最大） | 1,998.4 KiB / 2,600.0 KiB | `qwen_hint.json` `experts.per_expert_KiB` |
| 教師 1 専門家行（平均） | 11,875.5 KiB | `ds_hint.json` |
| Step 8b 8 席ぶん（母艦空間） | 15.6 MiB | 1,998.4 KiB × 8 |
| prod の L2 空き | 1,575 MiB（`tier_free_mib`） | `GET /v1/l2/status` 実測 |
| prefill 差分 fold の basis | rank 1 项 18.75 MiB（`4,915,200 ch × 4 B`） | `delta_fold.hpp:86-88` |
| prefill 差分 fold の基底 | 1 つ 2 × 1.27 MiB | 同上 |
| `FNX_PF_DELTA_FOLD_MIB` 既定 | 128 MiB（64 + 64） | `delta_fold.hpp:76-90` |
| scratch ring（zero boot 充填） | `ZB_SCRATCH_RING` × 8 行で約 110 MiB | `l2_pf.cu:53-56` のコメント |
| stage | `FNX_PF_STAGE_MIB=384`（本番実測 env） | `/proc/633555/environ` |
| Host RAM 枠 | 本番 cgroup `MEM_CAP_GIB=56`（`FNX_RAM_LIMIT_GB=56`）、`HOST_RAM_GIB=32` | `strata_tp.prod.conf` 実測、`/proc/.../environ` |

- Step 8a は新規 pinned を増やさない（§3.4）ので、Host 側増分は **scratch ring の中**に収まる。
- Step 8b のフル行 8 席は 15.6 MiB で、L2 空き 1,575 MiB に対して 1% 未満。`LOWRANK_DELTA` は rank 8 で basis 150 MiB になり、既定 MiB cap（128）を越えるため **rank ≤ 3** か cap 明示が必要（§4.6）。

---

## 9. 実測の出处と未確認事項

### 9.1 出处（すべて read-only で読んだ）

| 内容 | 所在 |
|---|---|
| +9,962.7 ms と内訳、残課題一覧 | `docs/step0_to_step4_commit_report.md:52`、`:601`、`:603` |
| Step 4f as-built・机上 bench・実機 `run/20261224-000726` | `docs/step4_unified_bank_catalog_design.md:1391-1560` |
| 最新 `prompt_ms` 実測 | `logs/tmp/gatec_step1/run/20261224-114533/det_s4plong{off,on}.stats` |

| Step 8a 実機 Gate C（Run 22a / 22b・run/20261227-124508） | `logs/tmp/gatec_step1/run/20261227-124508/s8a/arm_{s8aoff,s8apara,s8acool}.txt`・同 run の `s8a{off,para,cool}/strata-tp.log`（`fnx: loadtrace:` 17 地点と `l2pf:` 3 節）・`l2status_*.json`・`det_*.stats` |
| 母艦 GGUF の専門家 1 行ぶん geometry（hull 上限の算術根拠） | ヘッダ索引のみ（テンソル本体 read 0）で読んだ gate/up 634,130 B・down 925,000 B / 48 層 / 512 専門家と、カード別 FF 断片の所有者表。`out/Strata/tools/l7_hints.py` の出力 `logs/tmp/step8_probe/qwen_hint.json` |
| pass 当たり loadtrace・`l4fill: prefill:` | 同 run の `s4poff/strata-tp.log:160-161`・`:190-191`・`:214-215`、`s4pon/strata-tp.log:146`・`:162-163`・`:192-193`・`:215-216` |
| 机上 I/O bench 2 本 | `logs/tmp/s4f_io_bench.txt`、`logs/tmp/s4j_io_bench.txt` |
| 充填ループ実装 | `engine/src/split/src/prefill.cu:478-500`、`:1866-1990`；`l2_pf.cu:53-56`、`:2006`、`:2123-2127`、`:2140-2330`、`:2356-2359`；`engine.cu:52-107`、`:1605` |
| 行切断・span 算術 | `engine/src/split/src/expert_fill.hpp:1-21`、`:194-232`、`:244-330` |
| 解冷 pool・窓規律・本数 | `l3_pool.hpp:1-24`；`l2_pf.cu:2150-2172`；`zero_boot.hpp:469-536` |
| bank 口・48 層のうち 1 層のみ | `l4_bank.hpp:77-112`、`:769-830`、`:953-1097`；`docs/step4_unified_bank_catalog_design.md:1411-1414` |
| 帰化席・差分・畳み込み | `l2_naturalize.hpp:1-34`、`:571-596`；`delta_fold.hpp:1-90`；`delta_apply.hpp:1-24`、`:45`；`l4_catalog.hpp:332-460`；`l4_reload.hpp:1-31`、`:137`；`l6_idle.hpp:130-136`、`:490-497`；`l6_direct.hpp:1-36`、`:111-120` |
| 制御口 | `terminal/serve/server.py:10031`、`:10164`、`:10203`、`:10213`、`:10293`、`:10370`、`:5851-5856` |
| GGUF ヘッダ実測 3 本 | `logs/tmp/step8_probe/{qwen_hint,ds_hint,a_hint}.json`（`out/Strata/tools/l7_hints.py`、テンソル本体 read 0） |
| `xmoe_rw`（read-only） | `src/xmoe_rw/{cold_clone_rw.py:1-30,interface_lora.py:1-20,l4_policy.py:1-20,jit_synthesis.py:1203-1211,distill_bench_methods.py:1-36,distill_synth.py:629-685,jit_replay.py:1-13}` @ `2e852d3` |
| 本番状態 | `/proc/633555/environ`、`GET /health`（200）、`GET /v1/status`、`GET /v1/l2/status`、`/run/media/utamaru/SSD-PUTU3C/strata-tp/strata_tp.prod.conf`、`out/run_strata_prod_8010.sh` |

### 9.2 未確認（実測していない）

1. Step 8a の 3 対策のうち **cut 並列 + 連続 3 行 cluster は実測で短縮確認**（-12.3%、§3.7）。**次層先読みは同期実装だと悪化（+27.6 s）と実測決着**し、非同期 hint へ改めた後の実時間効果は**未実測**（Run 22b 再走で `s8a_lookahead_worth` / `s8a_lookahead_async` として確定する）。
2. ON 側 cut & copy の +4.2 s/pass の内訳は **run/20261227-124508 で押し出し競合では無い**と決着（`BANK_COOL=1` で cut / `pread` とも悪化、§3.7）。当時の ON 側悪化の主因は**次層の同期 read（41,637.4 ms）**で、非同期 hint へ改めた後の wall clock 分離は未実施。
3. クラスタ成立率（route が連続 3 行を作る率）。
4. Step 8b の**教師 tap 採取コスト**（DeepSeek を HDD から読む際の採取時間）。
5. コード生成評価ベンチの**基準点数**（まだ手元に固定資産が無い。Gate C 項目として新設する）。

---

## 10. 変更履歴

| 版 | 日付 | 内容 |
|---|---|---|
| v1（ドラフト） | 2026-12-27 | Step 8 一次調査（コールド充填 3 経路の単一スレッド箇所、4f 後の実測残差 +4,381.9 ms、GGUF ヘッダ 3 本、C++ 既存フックとギャップ G1〜G5、本番 `8010` の read-only 実測）と設計（8a 並列充填・8b 機能蒸留案 A・8c 昇格手順）、Gate A/B/C 計画、判断点 4 点。コード変更・ビルド・GPU 実行・本番操作なし |
| v1.1 | 2026-12-27 | 判断点 4 点を確定（§7）。**Step 8a を実装**（`zero_boot.hpp:498-574` の 4 ノブと run 組み立て、`expert_fill.hpp:285 / :299 / :350`、`l2_pf.cu:2036 / :2228-2350 / :2493-2494`、`prefill.cu:1506 / :1957-1999 / :2048-2058`、`CMakeLists.txt:241`）。§3.2 と §3.3 を実 line 番号へ更新。Gate A 実測（51 run 中 50 pass・環境既存 fail 1 件、新規 `zb_cluster_fill_test` は 35 check 0 fail、警告 0）、Gate B 実測（stage `b3d0f6490425e71ab7a7557a21a7fb15`・`cuobjdump --dump-resource-usage -arch sm_75` 差分 0 行・シンボル 3,542 個不変）。Gate C ランナーへ `--step8a` / `--step8a-only`（Run 22a / 22b・判定 19 本）を結線し、mock へ静的 16 検査と helper 実呼び、変異 20 本を追加。実機 Gate C・出荷バイナリ差し替え・本番 `8010` 操作は未実施 |

| v1.2 | 2026-12-27 | 実機 Gate C **run/20261227-124508（`--step8a-only` / PASS 71 / WARN 4 / FAIL 6）**の一次実測を §3.7 に記録。**成果**は cut 並列 + 連続 3 行 cluster で `l2pf: slot rows cut and copied` **10,413.1 → 9,134.8 ms（-12.3%）** の PASS、および `FNX_ZB_BANK_COOL=1` の **+12.2% 悪化 / `pread` も悪化**による押し出し競合仮説の否定決着。**FAIL 6 件の真因**は (1) 次層の**待ち込む read**（41,637.4 ms / 47 calls / 47.78 GiB = 1.15 GiB/s）が `fill_slot` の中で走り `warm: the prompt path` を 27,769.6 → 55,366.0 ms へ押し上げたこと（`loaded in` +29.1 s の正体。layer 前 phase は ±1.5 s）、(2) arm 間の絶対値の**順序バイアス**（arm1 の prewarm 3.25 GiB/s vs arm2 / arm3 の 1.15 GiB/s。`/proc/sys/vm/drop_caches` は運用者から書けない）、(3) `l2status_ref_off.json` を前段 Run の産物に依存（`--step8a-only` で未生成）。**根治**は ① 次層要求を `madvise(MADV_WILLNEED)` の非同期 hint へ（`l2_pf.cu:2030` / `:2126` / `:2528-2536`、`expert_fill.hpp:379` / `:386` / `:393` / `:402`）、② `touch_cluster()` の hull 上限ガード（`expert_fill.hpp:367`）、③ Run 22 自身での基準 JSON 自己採取 + 実在ガード + cold 条件記録（`DROP_CACHES` / `PREBOOT_CACHE_KB`）。§3.2・§3.3・§3.5・§6.1・§6.2・§6.3・§9.1・§9.2 を現状へ同期。Gate C ランナーは Run 22b を **arm1 = OFF / arm2 = `CUT_PARALLEL=1` + `CLUSTER_MIN_ROWS=3`（先読みなし）/ arm3 = arm2 + `LOOKAHEAD=1`** の 3 arm・判定 20 本へ改定（`s8a_arm_cut`・`s8a_answer_cut`・`s8a_lookahead_worth`・`s8a_lookahead_async` を追加、`s8a_arm_cool`・`s8a_answer_cool`・`s8a_bank_cool_effect` を廃止）し、mock 静的 18 検査（`s8a_status_ref_seeded`・`s8a_lookahead_nonblocking` を追加）と変異 9 本（(88)〜(96)）を追加。**Gate A** 実測 51 run 50 pass（環境既存 fail 1 件）・診断 0 行・`zb_cluster_fill_test` 50 check 0 fail、**Gate B** 実測 **stage MD5 `bf9cd9228ead86846d3fbea097268862`**・`cuobjdump --dump-resource-usage -arch sm_75` 差分 0 行・シンボル 3,542 個不変。dry-run 23 モード `WARN 0 / FAIL 0`。実機 Gate C 再走・出荷バイナリ差し替え・本番 `8010` 操作は未実施 |
