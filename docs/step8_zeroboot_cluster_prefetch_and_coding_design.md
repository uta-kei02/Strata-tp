> Step 8 の設計と実測の記録。**Step 8a は host 側だけ実装済み**（変更は `engine/src/split/src/zero_boot.hpp`・`expert_fill.hpp`・`l2_pf.cu`・`prefill.cu` と `engine/src/split/tools/zb_cluster_fill_test.cpp` の opt-in 部だけ。stage 増分ビルドの MD5 は最終 `42f4b6aadf80ad7e623da531df9bf42a`（4 ノブ既定 OFF・新規カーネル 0・`cuobjdump` 基準差分 0 行を維持）で、実機 Gate C を 9 走した結果と、そこで確定した 3.66 倍後退の根治・拒否ハル read-ahead の閉鎖、そして **run/20261228-012514 の `PASS 76 / WARN 7 / FAIL 0`（Gate C 通過）**を §3.7 〜 §3.15 に残す**）。**Step 8b-1（オフライン機能蒸留の段）は Python 側だけ実装済み**（`out/Strata/tools/l8_contract.py`・`l8_heat.py`・`l8_teacher.py`・`l8_fork.py`・`l8_gate.py` と設問 2 本・CPU 単体 145 本 OK。**C++ / CUDA は 0 行**で stage `42f4b6aadf80ad7e623da531df9bf42a` のまま。母艦が 2 shard 構成でも読める（`tools/l8_fork.py:87`）ことと、Gate C ランナーへ `--step8b1-only`（Run 23）を結んだことは §4.9.6。実母艦 × 実ドナーのパイロット実行は未実施・§4.9）、**8b-2 以降と Step 8c は設計段階**で、出荷バイナリの差し替え・本番 `8010` の操作・`main` への反映は未実施。 **2026-12-29 以降はこの 3 段も進みました**。冒頭は 8b-1 段階までの到達点として読み、**その後の実測は §4.10 〜 §4.17（8b-2 〜 8b-7）、§5.4（本番 `8010` の 2 ルート運用）、§5.5（Step 8z の速度・I/O 根治）**に残してあります。出荷バイナリは差し替えておらず（`443db65350dbde071a851c9350f419be`）、本番へ載っているのは stage 増分ビルドのバイナリです。
> 記載した数値はすべてリポジトリ内・手元の検証環境で実際に読んだ一次資料のもので、出典を §9 に列挙した。未確認は §9.2 に分けてある。

# Step 8: ゼロブートのコールド遅延を並列充填で解消し、DeepSeek 由来の少数エキスパートを Qwen3.8 のコード生成へ機能蒸留する

## 0. 結論（先に）

- **「母艦エキスパートを 1 個ずつ退役させる」構想は取り下げる。** 退役は L1 席の再配線を毎回組み替えることになり、決定性（`docs/step1_unified_128m_bank_design.md` 4.1.5）と会話継続性の両方で代償が大きい。代わりに **`FNX_ZERO_BOOT=1`（空席起動）＋ 128 MiB 単位書き戻しゼロの自動置換** を基本運用にする。どちらの仕組みもすでに実在する（`engine/src/split/src/zero_boot.hpp:1-16`、`engine/src/split/src/l6_direct.hpp:1-19`、`engine/src/split/src/l3_pool.hpp:1-24`）。
- 母艦は **Qwen3.8（`qwen4exp` / A6B 系・48 層・$d_{model}=2560$・512 専門家）のまま固定**する。実測のフィンガープリントは `sha256:32a3beb2dba37d44…`（`logs/tmp/step8_probe/qwen_hint.json`）。Step 7 までで確立した `@mf<mother16>` 刻印（PR #23 の 3 独立席）はこの母艦指紋に紐づいているので、母艦を変えないことがそのまま資産の続性になる。
- **柱 1（Step 8a）**は、ゼロブート時のコールド充填が **行の cut だけ単一スレッド**のままとになっている点（`engine/src/split/src/prefill.cu:1921-1944`、`:1974-1976`、`engine/src/split/src/l2_pf.cu:2271-2317`）を、**既存の `fan_out` / `cut_threads()`（既定 8 本）でロック外並列化**し、連続 3 行以上を **1 本の連続範囲へまとめるクラスタ一括読取り**と**次層先読み**で駆動遅延を縮める。すべて opt-in・既定 OFF。実機 4 走のうち 4 走目（run/20261227-164227）で **クラスタ結合が `fan_out` の worker 数を 8 → 2 へ潰す**ことを実測で突き止め、作業分割（`split_warm_runs()`）と hull 拒否時の非ブロッキング read-ahead で根治した（§3.10）。**9 走目 run/20261228-012514 で Gate C を `PASS 76 / WARN 7 / FAIL 0` で通過し、Step 8a をクローズした**。同一条件コールドの arm2（8a OFF）→ arm3（8a ON）で cut -16.1%、prewarm + cut 合計 -10.1%、`loaded in` -8.5%、長文 `prompt_ms` -6.7% を実測（§3.15）。`FNX_ZB_CLUSTER_MIN_ROWS` はこの母艦で wide 読みが 5/4 門を 1 度も通らないため既定 OFF のまま Step 8a の範囲外、`FNX_ZB_BANK_COOL` は押し出し競合では無く逆効果と決着済み（§3.7）。
- **柱 2（Step 8b）**は、**任意のドナーモデルの「振る舞い」を母艦の表現空間へ機能蒸留し、デコードと並走しながら段階的に効かせる**ライブ蒸留の設計（§4.8）。4 段 — ①ゼロブート起点、②L1 昇格トリガによる自動フォーク（`alpha=0` の恒等開始）、③`L2` 一時借用によるドナー教師採取とオンライン蒸留、④品質ゲートを通った分だけを `@mf<mother16>` 刻印の `.bank128` へ結晶化して 4 ms 無停止 `republish` で有効化 — を、モデル名・モダリティ名に依存しない形で定める。第 1 段の検証検体として DeepSeek-V4.1-Flash を教師に **Qwen3.8 の表現空間へ少数エキスパート（または `LOWRANK_DELTA` 差分）を機能蒸留**し、コード生成だけを目標に効かせる（§4.4 の案 A）。Step 7 の幾何蒸留（重み変換）と `xmoe_rw` の機能蒸留（活性タップ）は役割が違うので、§4.1 で分工を明確にした。 **8b-1 は 2026-12-28 に Python だけで実装済み**（§4.9）で、`alpha = 0` の恒等フォークが tier 自身の `bank_split` / `l7_adopt` を通り、帰化 3 行が `check_inputs.py` の白名单を rc 0 で通ることまで CPU 単体で確認した。教師は **応答テキスト**だけを使い、ドナーの重み・次元・語彙には依存しない。活性タップ（`h_pre` / `h_post`）が無いため、蒸留の目的関数は現在「教師の応答で pass@1」に置き換えてある（§4.9.3）。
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
- 柱 2 は「1 回蒸留して載せて終わり」ではなく **§4.8 のライフサイクル**として回す（熱くなった席をフォーク → ドナーを L2 へ一時借用して教師信号を採取 → 品質ゲート → 4 ms 無停止 `republish` で段階的に有効化）。母艦もドナーも検体名にすぎず、仕組みの側は任意の組み合わせで不変。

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
| `FNX_ZB_CLUSTER_MIN_ROWS` | 未設定・0・解釈不能 = off（`env_int(..., 0)` → `clamp_cluster_min_rows()` で 1..64） | `zero_boot.hpp:534` / `:538` | 同一 tensor・同一カードで**連続専門家がこの行数以上**にまとまった run だけ、1 行 1 pread から 1 run 一括 read へ切り替える。判定は `cluster_worth()` = `min_rows > 0 && count >= min_rows`（`zero_boot.hpp:563`）。**そのうえで `wide_warm_parts()`（`zero_boot.hpp:664`）が `cluster_hull_fits()` を通した part だけを wide 読みへ出し、門を落ちた行は plan の piece 順のまま 1 行ずつ walk する**（§3.13）。`.bank128` 行の 1 行 unit 契約は変えない |
| `FNX_ZB_LOOKAHEAD` | 未設定 = off | `zero_boot.hpp:510` | 層 $l$ の copy を発行した直後に、**層 $l+1$ が読む行を read-ahead hint としてカーネルへ申し出る**（`l2_pf.cu:2200` の `hint_streamed_rows()` → `hint_cluster_if_dense()` / `hint_row()` → `madvise(MADV_WILLNEED)`）。**待ち込む page は 1 枚も無く、新規確保も stream 指名も 0**。先に届けば copy 側が cache hit し、間に合わなければその層へ届いてから従来どおり読む（結果は同じで、いつ読むかだけ前へ出る）。off は層へ到達してから prewarm する従来どおり。run/20261227-124508 で「同期コピーを先読みする形」は +27.6 s の悪化と決着したため、この非同期 hint へ置き換えた（§3.7） |
| `FNX_ZB_BANK_COOL` | 未設定 = off | `zero_boot.hpp:521` | `.bank128` を読んで行が line に載った直後に `posix_fadvise(DONTNEED)` で枠を返す。**bank 側の読みが GGUF 原本のページを押し出しているかを切り分ける測定スイッチ**（§3.5）として用意したが、run/20261227-124508 で **cut +12.2%・`pread` も悪化**し、押し出し競合では無く単なる手返しの損と決着した（§3.7）。ソース・単体テスト・測定スイッチとしては残し、Gate C の 3 arm から外した。off は `FNX_ZB_DRAIN` が末尾でまとめて返す従来どおり |

- 4 ノブは `zero_boot.hpp` の既存の辞書の形で読む（`env_says()` はちょうど `"1"`、`env_int()` は例外を 0 へ倒す）。**engine 側の読み手はこの 4 つだけ**で、モデル名・モダリティ名・構成名は 1 語も書いていない。
- `FNX_ZB_CLUSTER_MIN_ROWS` の既定は **0（off）**。Run 22b は **既定ではこのノブをどの arm にも渡さない**（この母艦では wide 読みが fan-out の粒度で1 度も通らないと実測決着したため / §3.13）。`GATEC_S8A_CLUSTER_MIN_ROWS=<N>` を明示した環境だけ arm1 / arm3 の両方へ同じ値で添える（§6.3）。`1` にすると成立した run は行数に関係なく wide 読みへ出るが、密でないと判定された run は行単位の walk のまま。
- **4 つとも 0・未設定・不正値のとき**は list を作らず、helper 本を起動せず、印字を 1 行も増やさず、`/v1/l2/status` のキー集合も変えない。off 契約は Gate A の `zb_cluster_fill_test`（CPU）と Run 22a（ソース照合）で実測する。

### 3.3 変更対象ファイルと結線位置（2026-12-27 実装時点の実 line 番号）

| ファイル | 位置（2026-12-27 時点） | すること |
|---|---|---|
| `engine/src/split/src/zero_boot.hpp` | `:476`（`cut_threads()`）、`:498`（`zb_cut_parallel()`）、`:510`（`zb_lookahead()`）、`:521`（`zb_bank_cool()`）、`:534` / `:538`（`clamp_cluster_min_rows()` / `zb_cluster_min_rows()`）、`:554`（`struct WarmRun`）、`:563`（`cluster_worth()`）、`:575`（`warm_runs()`）、`:607`（`split_warm_runs()`）、**`:664`（`wide_warm_parts()` = = 密な part だけ wide 読みへ選ぶ）**、`:681`（`fan_out()`） | ノブ 4 つと、run 組み立て（同一 tensor の連続行を `WarmRun` に集め、`Keep` で分断を残す）、worker 数を取り戻す `split_warm_runs()`、幾何が実際に wide に読む part だけを選ぶ `wide_warm_parts()` を追加。device 資源は 0 |
| `engine/src/split/src/expert_fill.hpp` | `:251`（`read_spans()`）、`:286`（`touch_runs(const Span*, size_t)`）、`:300`（`touch_spans()` = `touch_runs(sp, 3)`）、`:304`（`touch_row()`）、`:321`（`coalesce_spans()`）、**`:354`（`cluster_hull_fits()` = 5/4 門）**、`:381`（`touch_cluster(fg, e0, e1)`）、`:396`（`hint_runs()` = `madvise(MADV_WILLNEED)`）、`:403`（`hint_spans()`）、`:410`（`hint_row()`）、**`:446`（`hint_cluster_if_dense()` = 密なハルだけ hint）** | 3 span 固定だった page hand-back を run 一覧へ分離し、`read_spans()` + `coalesce_spans()` 経由のクラスタ prewarm を足した。今回の追記は 2 点だけ。① `touch_cluster()` に **hull 上限ガード**（run の外側に walk する byte が 1/4 を越えたら 0 を返して行単位の狭い walk へ倒す）。② **待ち込まない read-ahead の hint 群**（`hint_runs` / `hint_spans` / `hint_row` / `hint_cluster`）。新規 memcpy・新規確保は無く、読む byte は従来と同じ |
| `engine/src/split/src/l2_pf.cu` | `:2030`（`advise_bank_row_runs()` = bank span への `WILLNEED` 申込を 1 回に集めた所。warm / hint の両方が同じ要求を共有する）、`:2046`（`struct WarmLists`）/ `:2055`（`build_warm_runs()`）、**`:2083`（`warm_streamed_rows()` = 自層の prewarm。wide part の選出と piece 順 walk の分岐本体。wide を名指した行は二重 touch しない）**、`:2200`（`hint_streamed_rows()` = 次層向けの非同期 read-ahead。`:2208` で `hint_cluster_if_dense()` を通った run だけ）、`:2305`（prewarm 印字）、`:2336-2363`（**窓 1 line 規則**の注釈と claim）、`:2341-2354`（`enum CutState` / `cut_par` / `win_cut`）、`:2453-2463`（cut の fan-out 範囲）、`:2508`（copy 側は fan-out 済みの状態表を採るだけ）、`:2543`（cut & copy 印字）、`:2600-2608`（`FNX_ZB_LOOKAHEAD` が `hint_streamed_rows(q + 1, nx)` を呼ぶ所と `l2pf: next layer rows prewarmed from the file` 印字） | 1 本残っていた行 cut を `fan_out` で割る。**claim / event の 1 line 規則（`:2235-2262`）は不変**で、cut は copy の前に state 表へ書くだけ。次層の要求は **待ち込む読みでは無い**（`madvise` だけ。新規確保 0・stream 指名 0） |
| `engine/src/split/src/prefill.cu` | **`:1512`（`zb_warm_experts()` = ここも `wide_warm_parts()` を通した part だけ wide に読み、他は cold pool の並びのまま 1 行ずつ）**、`:1976`（stage 経路の prewarm 呼出）、`:1988-2013`（batch 単位の行 cut fan-out と `row_of[]` による pinned 行の引き継ぎ）、`:2067`（overflow 経路の prewarm 呼出）、`:2079`（overflow cut の fan-out） | 経路 A（stage）と B（overflow）の行 cut を batch に割る。pinned は 1 batch のぶんだけ（既存 ring の枠内）で、**新規 stream / event 0** |
| `engine/src/split/CMakeLists.txt` | `:241`（テスト台の `foreach(_tt ...)`） | CPU 単体の `zb_cluster_fill_test` を 1 本 registration（Gate A で走らせる） |

- `engine.cu` は**非接触**（解冷 pool の `ensure()` は 1 行 1 builder のまま）。先読みが触るのは `touch_runs()` / `touch_cluster()` 側の read だけ。
- Step 8a の変更は上の 5 ファイル（`+709 / -57` 行）と CPU 単体 `zb_cluster_fill_test`（`+562` 行）だけで、`.cuh`・CUDA カーネル本体・ビルド設定は動かしていない（§3.12 の `l3_pool.hpp` / `l2_evac_book.hpp` / `l3_pool_test.cpp` は解冷 pool の別件で、branch 全体では 9 ファイル `+1,346 / -82` 行）。

### 3.4 保護制約（Gate B で確認する条件）

- **新規 CUDA カーネル 0・`cuobjdump -arch sm_75` リソース表 7,533 行で差分 0 行**（基準 `logs/tmp/s3i_res.txt`）。
- 新規 pinned alloc / `mlock` / CUDA stream / event **増 0**。使うのは既存 scratch ring・既存 pinned buffer・既存 `p.cs` / `s.sc` だけ。
- **新規スレッドは既存 `fan_out` の helper のみ**（窓 1 つにつき 1 回だけ呼ぶ。4f で既に同じ形になっている `l2_pf.cu:2246-2269`）。
- 既定 OFF のとき、`l4fill:` / `loadtrace:` の印字は 4f までと同一（Gate C のパーサ非破壊）。
- L1 forced 台帳（帰化席）へは **`max_tier=L2` の規律を維持したまま**（Step 7c §15.8 確定）。本設計は L1 の配置順を変えない。

### 3.5 実測で決めること（設計で決めない）

1. **押し出し競合の扱い**（§2.2 の 2）— **run/20261227-124508 で決着**。`.bank128` を読んだ直後へ `posix_fadvise(DONTNEED)` を返す `FNX_ZB_BANK_COOL=1` は cut を 9,134.8 → 10,253.1 ms（+12.2%）悪化させ、`pread` 側も 100,984 → 110,485 ms へ悪化した。bank の行は同一 pass 内で複数回読み直されるため **DONTNEED は押し出し競合を解くどころで自分側の手返しコストを増やす**だけで、GGUF 原本のページを bank が押し出している仮説は支持されない。§2.2 の残問（Step 4f の「要確認 2」）もここで閉じる（実測 §3.7）。
2. **cut 並列の採算**。cut 並列は host RAM の scratch を共有する（`l3_pool.hpp` の pool 上限、`FNX_PF_STAGE_MIB` の stage）。batch 端数が pool 上限を越えないことを `zb_batch_rows()` で決める既存形に乗せる。
3. **クラスタ成立率**。母艦の route は 1 層 10 専門家（`expert_used_count = 10`、`logs/tmp/step8_probe/qwen_hint.json`）で、プロンプトで触る行が連続 3 行にまとまる率は未測。`FNX_ZB_CLUSTER_MIN_ROWS` の実効呼数は Gate A の CPU テストと `l4fill:` 系の新しい列で測る。**run/20261228-012514 で方針を決着**: 48 層の実算術では part を 128 行 / 64 行のどちらに切っても hull が 5/4 門を通らない（`logs/tmp/s8a_hull_k.json` / §3.13）ので、この母艦では wide 読みを 1 回も呼ばない。route 自体の連続 3 行成立率は未測のまま、ノブを既定 OFF（Run 22b はどの arm にも渡さない）として Step 8a の範囲外にした。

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

**成果 2（`FNX_ZB_BANK_COOL` の否定決着）**: 上の表のとおり cut / `pread` とも悪化。§3.5 の 1 番と §2.2 の残問（Step 4f の「要確認 2」）は**押し出し競合では無い**で閉じ、`BANK_COOL` は 3 arm から外した（ソースと単体テスト、測定スイッチとしては残す）。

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

### 3.8 実機 Gate C run/20261227-142654 の一次実測と、ランナー 3 件の根治（2026-12-27）

`--step8a-only` / **PASS 73 / WARN 6 / FAIL 3**（`logs/tmp/gatec_step1/run/20261227-142654/`）。**エンジン側は無変更**（stage MD5 `bf9cd9228ead86846d3fbea097268862` のまま・`cuobjdump` 差分 0 行を維持）。残った FAIL 3 件は**すべてランナー側の比較・解析**で、Step 8a の実装は狙いどおりの動作だった。

**Run 22b の 3 arm 実測**（`s8a/arm_{s8aoff,s8acut,s8apara}.txt` / 共通 `FNX_ZERO_BOOT=1 FNX_L4_PF_BANK=1 FNX_PF_TIMING=1 FNX_L4_CATALOG=<4a のクリーン台帳>`）

| 測定 | arm1（8a OFF） | arm2（`CUT_PARALLEL` + `CLUSTER_MIN_ROWS=3`） | arm3（arm2 + `LOOKAHEAD=1`） |
|---|---|---|---|
| `l2pf: slot rows prewarmed from the file` | 14,267.1 ms / 48 calls / 48.82 GiB（**3.42 GiB/s**） | 46,588.8 ms / 48 / 48.82（**1.05 GiB/s**） | 48,387.2 ms / 48 / 48.82（1.01 GiB/s） |
| `l2pf: slot rows cut and copied` | 10,202.7 ms / 48 | **9,547.6 ms / 48（-6.4%）** | 9,727.1 ms / 48 |
| `l2pf: next layer rows prewarmed from the file` | 印字 0 行 | 印字 0 行 | **2.9 ms / 47 calls**（同期実装だった run/20261227-124508 の 41,637.4 ms の **0.007%**） |
| `sfnx: loaded in` | 57.2 s | 91.2 s | 91.9 s |
| 長文 prompt（1,794 token）の `prompt_ms` | 20,683.8 ms | 38,257.2 ms | **35,208.6 ms（arm2 比 -3,048.6 ms / -8.0%）** |
| 起動前の `Cached` | 27,099,632 kB | 41,696,328 kB | 39,025,552 kB |
| `/proc/sys/vm/drop_caches` | denied | denied | denied |
| prompt で bank から供給した行 / MiB / pass | 72,576 行 / 147,635 MiB / 3 | 73,344 / 149,189 / 3 | 73,216 / 148,929 / 3 |

- **成果 1（`s8a_cut_shorten` PASS）**: **cut 並列 + 連続 3 行 cluster** で `l2pf: slot rows cut and copied` が **10,202.7 → 9,547.6 ms（-6.4%）**。この判定は `hard` mode なので短縮しなければ FAIL になる。
- **成果 2（`s8a_lookahead_async` PASS）**: 次層要求を `madvise(MADV_WILLNEED)` の非同期 hint へ改めた効果で next-layer が **41,637.4 ms → 2.9 ms**（自層 prewarm 46,588.8 ms の **0.0%** / 上限 25%）。`fill_slot` を止める読みでは無くなったことが機械的に検出できる。
- **成果 3（同条件コールドの wall clock）**: 同じコールド条件の **arm2 → arm3** で長文 `prompt_ms` が **38,257.2 → 35,208.6 ms（-3,048.6 ms / -8.0%）**。`s8a_lookahead_worth` は 56,136.4 → 58,117.2 ms = +3.5% の WARN（許容 15% 以内）で、**仕事を増やさずに壁時計を 3.0 s 縮めた**側の実測として決着した。
- 生成文: arm3 は arm2 と 1 バイト一致（`s8a_answer_para` / sha256 `9489fc930bdd131d…`）、arm ごとの同一プロセス内 greedy 2 本も一致（`89820370d032d660…`）。arm1 と arm2 の長文 sha は greedy near-tie で WARN（§3.7 に記録した「同一 8010 バイナリでも run 間で sha が動く」実測事実と同じ）。`Xid 0`・全 44 バンク active・原本 20 leaf 不変・`8010` 自動復旧。

**FAIL 3 件はすべてランナー側（`logs/tmp/gatec_step1/run_gatec_step1.sh`）**

1. **`s8a_off_quiet` の `?` 誤判定** — 判定が使っていた `S8A_NEXTC` が `NEXT_MS`（ms 値）を読む行になっており、`FNX_ZB_LOOKAHEAD` 未設定の arm2 は印字 0 行なので `s8a_trace` が返す `? 0 0` の `?` を calls 数と誤認、「`0` 以外 = 印字が出た」として FAIL した（`summary.txt:96` の原文は `arm1 0 calls / arm2 ? calls`）。判定単位は **load trace の印字行数**なので、arm 記録へ `NEXT_LINES`（`grep -cF -- '- l2pf: next layer rows prewarmed from the file ' "$ENG_LOG"` の実測行数）を追加し、`s8a_no_print()`（未印字 = `?` / 空 / `0`）と `s8a_next_printed()`（行数で判定。行数キーの無い記録は calls と ms がともに未印字なら 0 行と同じ答えを返す後方互換）を新設して、**印字が 1 行以上出た arm だけを FAIL** にした。
2. **`s8a_warm_total` と `s8a_prompt_ms` の異条件比較** — `/proc/sys/vm/drop_caches` は `0200 root` でこの環境の運用者から書けないため、arm1 だけが停止直前まで稼働していた `8010` が載せた重みのページキャッシュで warm に起き（prewarm 48.82 GiB が **3.42 GiB/s**）、arm2 / arm3 はコールド（**1.05 / 1.01 GiB/s**）。arm1 をまたいだ合計は +129.4%、`prompt_ms` は +70.2% と見え、8a の良否を測れない（run/20261227-124508 の +105.3% / +101.5% も同じ形）。**`S8A_FAIR`（3 arm すべてで drop を書けたか）で比較ペアを選ぶ**形へ統一し、書けない環境では**同じコールド条件の arm2 → arm3** で判定する。arm1 の生値は消さず `参考対照` として同じ verdict 行に残し、arm 記録の `PREBOOT_CACHE_KB`（27,099,632 / 41,696,328 / 39,025,552 kB）で warm / cold の区別を summary から読めるようにした。`s8a_load_seconds` はすでに arm2 → arm3 で +0.8%（WARN）だった。
3. **`drop_caches` 試行の stderr 騒音** — `echo 3 > /proc/sys/vm/drop_caches 2>/dev/null` では「書き込みを開く失敗」を黙らせられない（stderr の再設定は open が失敗した**あと**に効く）ため、`{ echo 3 > /proc/sys/vm/drop_caches; } 2>/dev/null` へ改め、`DROP_CACHES=denied` の記録だけが残るようにした。

**mock / 変異の追従**（`logs/tmp/gatec_step1/mock/mock_check.sh` / `logs/tmp/s7b_mock_mutation.sh`）

- 静的検査を 18 → **21 本**。`s8a_off_quiet_line_count`（印字行数で判定しているか / `NEXT_CALLS` を calls として読んでいるか / counter 名を固定した `grep -cF` で行数を採っているか）、`s8a_fair_pair_compare`（drop の可否で比較ペアを選び、arm1 の生値を参考対照として同じ行に残しているか）、`s8a_drop_caches_quiet`（open の失敗を `{ …; } 2>/dev/null` で抑えているか）。
- fixture に**実測 3 arm の値**を採って判定の向きを固定した（`s8a_cmp_cut_shorten` = 10202.7 → 9547.6 / hard PASS、`s8a_cmp_fair_prompt` = 38.2572 → 35.2086 / PASS、`s8a_cmp_cross_prompt` = 20.6838 → 35.2086 / FAIL、`s8a_cmp_fair_warm` = 56136.4 → 58117.2 / WARN、`s8a_cmp_cross_warm` = 24469.8 → 56136.4 / FAIL、`s8a_cmp_fair_load` = 91.2 → 91.9 / WARN）。helper の実呼びは `s8a_no_print` 6 本と `s8a_next_printed` 5 本（印字あり / なし / 行数キーの無い旧記録 / 記録そのものがない arm）。
- 変異に **(97)〜(103)** の 7 本（`off_quiet_reads_ms_as_calls` / `off_quiet_line_helper_unused` / `next_lines_count_loosened` / `warm_total_crosses_arms_again` / `prompt_ms_crosses_arms_again` / `warm_total_reference_dropped` / `drop_caches_noise_back`）。

**Run 22b の arm 記録が測るもの**（再走で確認する条件）: `s8a_cut_shorten`（hard = 短縮必須）・`s8a_lookahead_async`（next-layer が自層 prewarm の 25% 以下）・`s8a_warm_total` と `s8a_prompt_ms`（drop が書けない環境では arm2 → arm3）・`s8a_off_quiet`（印字 0 行）。`FNX_ZB_BANK_COOL` は §3.7 で決着済みなので arm に入れない。


### 3.9 実機 Gate C run/20261227-152004 の一次実測と、arm 順の確定（2026-12-27）

`--step8a-only` / **PASS 75 / WARN 3 / FAIL 4**（`logs/tmp/gatec_step1/run/20261227-152004/`）。**エンジン側は無変更**（stage MD5 `bf9cd9228ead86846d3fbea097268862` のまま・`cuobjdump` 差分 0 行を維持）。Step 8a の実装はこの Run でも狙いどおりに動き、残った FAIL 4 件は 3 原因で**すべてランナー側**だった。

**このときの 3 arm 実測**（`s8a/arm_{s8aoff,s8acut,s8apara}.txt`。起動順は arm1 = 8a OFF（15:21）→ arm2 = `CUT_PARALLEL` + `CLUSTER_MIN_ROWS=3`（15:24）→ arm3 = arm2 + `LOOKAHEAD`（15:28）。§3.7 / §3.8 の表もこの旧番号）

| 測定 | arm1（8a OFF / 先頭） | arm2（cut 並列 + cluster） | arm3（arm2 + 次層 hint） |
|---|---|---|---|
| `l2pf: slot rows prewarmed from the file` | 12,211.9 ms / 48 calls | 47,310.9 ms / 48 | 46,892.0 ms / 48 |
| `l2pf: slot rows cut and copied` | 6,336.5 ms / 48 | 8,995.2 ms / 48 | **8,824.4 ms / 48** |
| `l2pf: next layer rows prewarmed from the file` | 印字 0 行（calls 0） | 印字 0 行（calls 0） | **3.0 ms / 47 calls** |
| `sfnx: loaded in` | 50.4 s | 91.9 s | **91.3 s** |
| 長文 prompt（1,794 token）の `prompt_ms` | 19,863.5 ms | 38,546.0 ms | **35,939.0 ms** |
| prewarm + cut（+ 次層 hint） | 18,548.4 ms | 56,306.1 ms | **55,719.4 ms** |
| 起動前の `Cached` | 28,075,768 kB | 41,571,000 kB | 40,762,140 kB |
| `/proc/sys/vm/drop_caches` | denied | denied | denied |

- **エンジン側の到達点（arm2 と arm3 は同じコールド条件）**: `l2pf: slot rows cut and copied` **8,995.2 → 8,824.4 ms（-1.9%）**、充填仕事の合計 **56,306.1 → 55,719.4 ms（-1.0%）**、長文 `prompt_ms` **38,546.0 → 35,939.0 ms（-2,607.0 ms / -6.8%）**、`sfnx: loaded in` **91.9 → 91.3 s（-0.7%）**。次層 hint は **3.0 ms / 47 calls**（自層 prewarm 47,310.9 ms の 0.0%）で、待ち込む読みへは戻っていない。生成文は `s8a_answer_cut` / `s8a_answer_para` が 1 バイト一致（sha256 `9489fc930bdd131d…`）、`Xid 0`・`8010` 自動復旧。
- **§3.8 の cut -6.4% は arm をまたいだ比較だった**: run/20261227-142654 の cut 比較は arm1（8a OFF / 温）と arm2（cut 並列 / 冷）を結んでいた。同じコールド条件で比べたこの Run の **-1.9%** が公平な実測差である。
- **順序バイアス 3 回目**: 先頭の arm1 だけが停止直前まで稼働していた `8010` のページキャッシュで **prewarm 12,211.9 ms / cut 6,336.5 ms**（コールドの arm2 は 47,310.9 / 8,995.2 ms）。run/20261227-124508 / -142654 / -152004 と 3 走連続で同じ形になったため、下記 2. のように **恩恵を受ける arm を先頭へ置いてページキャッシュを流し切る**構成へ切り替えた。

**FAIL 4 件の真因と根治**

1. **`s8a_off_quiet` の条件反転**（`logs/tmp/gatec_step1/summary.txt:96` の原文は「印字行数 arm1 0 / arm2 0・calls arm1 0 / arm2 0」）。helper `s8a_next_printed()` が **rc 0 = 印字 0 行** で返る実装だったのに、判定側は rc 0 を「印字が出た」と解釈していた（helper `logs/tmp/gatec_step1/run_gatec_step1.sh:9488-9497` / 判定 `:9814`）。helper を名前のとおりに直し、**rc 0 = 印字 1 行以上（FAIL 側）/ rc 1 = 印字 0 行（PASS 側）** へ統一。判定は `LOOKAHEAD` を立てない 2 arm の印字行数（`NEXT_LINES`）と calls（`NEXT_CALLS`）の両方を見る。
2. **`s8a_cut_shorten` が「温めた arm の OFF」と「コールドの ON」を比較**（`summary.txt:90` = 「arm1 OFF 6336.5 ms -> arm2 … 8995.2 ms（短縮しなかった / +42.0%）」）。8a OFF を最初に起こす配置では arm1 だけがページキャッシュの恩恵を受けるので、短縮判定が原理的に成立しない。**arm 起動順を `arm1 = CUT_PARALLEL=1 + CLUSTER_MIN_ROWS=3`（ウォームアップ兼参考対照・次層 hint 無し）→ `arm2 = 8a ノブ無し（基準・コールド）` → `arm3 = arm2 + LOOKAHEAD=1`（コールド）** へ並べ替え（`run_gatec_step1.sh:9704-9733`）、**`s8a_cut_shorten`・`s8a_warm_total`・`s8a_prompt_ms`・`s8a_load_seconds` の 4 判定を arm2 → arm3 の同一コールド条件 1 対 1** に固定した（`:9765-9800`）。arm1 が先に 148 GiB 級の流れ込みを受けると後続 arm の起動前 `Cached` は揃う（この Run でも arm2 41,571,000 kB / arm3 40,762,140 kB）。arm1 の生値は消さず、同じ verdict 行の `参考対照` として残す。
3. **`s8a_repeat_s8aoff` / `s8a_repeat_s8apara` の near-tie 誤 FAIL**（`summary.txt:59` / `:87`）。同一プロセスで同一 request を 2 回打った 2 本を直接読んだ。1 回目 `det_s8aoff.json` の content は `2,3,5,7,…,71`（55 字）、2 回目 `det_s8aoffb.json` は `2, 3, 5, 7, …, 71`（74 字）で、**違いはカンマの後の空白だけ**（reasoning は両者 217 字・`finish_reason=stop`・U+FFFD 0・非 ASCII 0・素数 20 個を重複なし昇順で列挙）。判定は共通前頭 2 / 273 文字（0%）を見て下限（64 字 / 25%）で FAIL にしていた。**両応答が `det_sanity` と同じ門（文字化け 0・素数 20 個を昇順）を通る場合は greedy near-tie として WARN** に改め（`run_gatec_step1.sh:1333-1366` の `sound()`、判定 `:1400-1403`）、文字化け・NaN・素数の欠落 / 重複・20 個未満・stats 未読は従来どおり FAIL を維持する。

**mock / 変異の追従**（`logs/tmp/gatec_step1/mock/mock_check.sh` / `logs/tmp/s7b_mock_mutation.sh`）

- 静的検査を 21 → **22 本**（`s8a_repeat_near_tie_gate` を追加）。`s8a_off_quiet_line_count` は逆転後の helper 極性・新しい判定行・`S8A_NEXTB`・PASS 文言を、`s8a_fair_pair_compare` は 13 個の比較ペア literal・4 個の参考対照 literal・**arm の起動順（行番号で検査）**・`S8A_OK_REF` / `S8A_FAIR` / `S8A_EQNOTE` を、新規検査は near-tie の門を作る 6 個の literal を、runner の実文字列で固定した。
- **実測 3 arm の値を fixture に採って判定の向きを固定**した 7 本: `s8a_cmp_152004_cut_cold`（8995.2 → 8824.4 / hard PASS）・`s8a_cmp_152004_cut_warm`（6336.5 → 8824.4 / hard FAIL）・`s8a_cmp_152004_prompt_cold`（38.546 → 35.939 / PASS）・`s8a_cmp_152004_prompt_warm`（19.8635 → 35.939 / FAIL）・`s8a_cmp_152004_load_cold`（91.9 → 91.3 / PASS）・`s8a_cmp_152004_warm_total`（56306.1 → 55716.4 / PASS・prewarm + cut の値だけ）・`s8a_cmp_152004_warm_cross`（18548.4 → 55716.4 / FAIL）。
- near-tie の門は実ログの形そのものの fixture で検証した。`det_repsane_a` = `2,3,…,71` と `det_repsane_b` = `2, 3, …, 71` は 2 方向とも WARN、`det_repsane_broken`（20 個のうち 9 個が素数以外）は FAIL。`s8a_next_printed` の実呼びは逆転後の極性へ更新し、未印字 arm / 印字あり arm / 行数キーの無い旧記録 / 記録そのものが無い arm の 4 系統を足した。
- 変異に **(104)〜(116)** の 13 本（`off_quiet_helper_polarity_inverted` / `off_quiet_judge_drops_arm2` / `off_quiet_nextb_reads_ms` / `warmup_arm_launch_dropped` / `cut_shorten_base_is_warm_arm` / `warm_total_base_is_warm_arm` / `prompt_ms_base_is_warm_arm` / `load_seconds_base_is_warm_arm` / `prompt_reference_dropped` / `near_tie_gate_never_fires` / `near_tie_gate_one_sided` / `near_tie_prime_floor_dropped` / `near_tie_read_fields_dropped`）。あわせて `s8a_verdict_words` は判定名の文字列が本文に残っているかではなく、**`rec` / `det_cmp` / `det_soft_cmp` / `det_repeat_cmp` の呼び出しとして立っているか**を要求する形へ改めた（コメントや dry-run の表示に名前が残っているだけで PASS になり、`cut_shorten_rec_dropped` がすり抜けていた）。

**Run 22b の新 arm 順が測るもの**: arm1（ウォームアップ兼参考対照）→ arm2（8a OFF 基準・コールド）→ arm3（8a ON・コールド）。`s8a_cut_shorten`（hard）・`s8a_warm_total`・`s8a_prompt_ms`・`s8a_load_seconds` は arm2 → arm3 の同条件。`s8a_lookahead_async` は arm3 の next-layer が自層 prewarm の 25% 以下。`s8a_off_quiet` は `LOOKAHEAD` を立てない arm1 / arm2 で印字 0 行。`s8a_answer_cut` / `s8a_answer_para` は 8a ON の arm の生成文が arm2（8a OFF）と 1 バイト一致。`s8a_repeat_*` は同一プロセス内 greedy の 2 本（健全な near-tie は WARN）。`FNX_ZB_BANK_COOL` は §3.7 で決着済みなので arm に入れない。

### 3.10 実機 Gate C run/20261227-164227 の一次実測と、`prewarm` 3.66 倍後退の根治（2026-12-27）

`--step8a-only` / **PASS 72 / WARN 6 / FAIL 4**（`logs/tmp/gatec_step1/run/20261227-164227/`）。arm 順は §3.9 で確定した **arm1 = `FNX_ZB_CUT_PARALLEL=1 FNX_ZB_CLUSTER_MIN_ROWS=3`（1 番目）→ arm2 = 8a ノブ無し（2 番目）→ arm3 = arm2 + `FNX_ZB_LOOKAHEAD=1`（3 番目）**。FAIL 4 件は `s8a_warm_total`・`s8a_lookahead_worth`・`s8a_load_seconds`・`s8a_prompt_ms`。**§3.8 / §3.9 と違い、今回は 4 件ともエンジン側の実劣化が対象**だった（エンジン実装は `bf9cd9228ead86846d3fbea097268862` のまま）。

**3 arm の一次実測**（`s8a/arm_{s8acut,s8aoff,s8apara}.txt` と `s8a{cut,off,para}/strata-tp.log` の `l2pf:` 3 節）

| 測定 | arm1（cut 並列 + cluster / 1 番目） | arm2（8a OFF / 2 番目） | arm3（arm2 + 次層 hint / 3 番目） |
|---|---|---|---|
| `slot rows prewarmed`（boot） | **49,126.7 ms** / 48 calls / 48.82 GiB | **13,431.0 ms** / 48 / 48.82 | **48,105.5 ms** / 48 / 48.82 |
| `slot rows cut and copied`（boot） | 5,969.3 ms / 48 | 9,899.2 ms / 48 | **9,517.7 ms / 48** |
| `next layer rows prewarmed`（boot） | 印字 0 行 | 印字 0 行 | **3.1 ms / 47 calls**（47.78 GiB） |
| `slot rows prewarmed`（64 token pass） | 22,412.9 ms / 48 / 48.31 GiB | 9,100.6 ms / 48 / 47.81 | 17,370.3 ms / 48 / 47.55 |
| `slot rows cut and copied`（同 pass） | 9,658.1 ms | 9,657.6 ms | **8,949.5 ms** |
| `next layer rows prewarmed`（同 pass） | 印字 0 行 | 印字 0 行 | 19.7 ms / 47 |
| `slot rows prewarmed`（長文 1,794 token pass） | 18,817.0 ms / 48 / 48.06 GiB | 8,331.8 ms / 48 / 47.55 | 14,866.0 ms / 48 / 47.30 |
| `slot rows cut and copied`（長文 pass） | 9,683.1 ms | 9,869.5 ms | **9,165.4 ms** |
| `next layer rows prewarmed`（長文 pass） | 印字 0 行 | 印字 0 行 | 33.0 ms / 47 |
| 長文 1 本の `prompt_ms` | 36,664.0 ms | **23,010.5 ms** | 30,928.5 ms |
| `sfnx: loaded in` | 89.2 s | **59.0 s** | 93.1 s |
| 起動前 `Cached`（`PREBOOT_CACHE_KB`） | **27,314,296 kB** | 42,732,628 kB | 42,053,788 kB |
| `/proc/sys/vm/drop_caches` | denied | denied | denied |
| 生成文・`Xid` | 1 バイト一致 / `Xid 0` | 基準 / `Xid 0` | 1 バイト一致 / `Xid 0` |

**順序バイアス仮説はここで否定された。** §3.7 / §3.8 / §3.9 は「1 番目の arm だけが `8010` の残存ページキャッシュで温まる」と書いたが、この Run で **1 番目の arm1 の `Cached` は 27,314,296 kB、2 番目の arm2 は 42,732,628 kB**（1.56 倍多い）だった。少ない方が prewarm 49,126.7 ms、多い方が 13,431.0 ms である。**ON/OFF 比は 49,126.7 / 13,431.0 = 3.66 倍**（arm3 でも 48,105.5 / 13,431.0 = 3.58 倍）。帯域に直すと **OFF 48.82 GiB / 13,431.0 ms = 3.635 GiB/s に対し ON は 0.994 / 1.015 GiB/s**。同じコールド条件の arm2 → arm3 でも `prompt_ms` は 23,010.5 → 30,928.5 ms（**+7,918.0 ms / +34.4%**）、`loaded in` も 59.0 → 93.1 s へ悪化した。cut 自体は **9,899.2 → 9,517.7 ms（-3.9%）**、長文 pass でも **9,869.5 → 9,165.4 ms（-7.1%）**で短縮しているので、**cut 並列は働き、prewarm が食われて全体が負けている**形が 3 節分立てで読める。

**真因 1: `fan_out()` の worker 数がクラスタ結合で 8 → 2 に崩れていた**（`logs/tmp/gatec_step1/run/20261227-164227` とソースの突合）

- `zero_boot.hpp:645-661` の `fan_out(n, threads, body)` は `nth = min(threads, n)`。**ITEM 数でしか並べない**。
- OFF の `warm_streamed_rows()` は `fan_out((int) v.size(), …)`（`l2_pf.cu:2083-2102`）で、`v` は 1 行 1 個の piece 列（数千個）→ worker 8 本。
- ON の同じ関数は `fan_out((int) w.runs.size(), …)` になっていた。`build_warm_runs()`（`l2_pf.cu:2055-2067`）は geometry ごとに `warm_runs()`（`zero_boot.hpp:575-592`）で**連続専門家の極大 run へ畳む**ので、1 層ぶんの prewarm は **カード 1 枚につき run 1 個** = この 2 枚構成で **ITEM 2 個**。`min(8, 2) = 2` worker。
- 比 8 / 2 = 4 が実測 3.66 倍とconsistent（8 本 3.635 GiB/s → 2 本 0.99 GiB/s は worker 数に比例）。**同じ bytes を同じ順序で読んでいるのに速さだけ落ちた**という意味で、後退は 100% 並列度である。
- prompt 側の `zb_warm_experts()`（`prefill.cu:1509-1536`）も同じ形だったので、リクエスト内充填も 9,100.6 → 22,412.9 ms（64 token pass）・8,331.8 → 18,817.0 ms（長文 pass）へ膨らんだ。長文 `prompt_ms` の arm2 → arm1 差 **+13,653.5 ms** の内訳は、長文 pass の prewarm **+10,485.2 ms** と cut **-186.4 ms** が主役で、残りは fill の外側（`warm: the prompt path` 64 token 段は 26,734.0 → 58,849.0 ms）。

**真因 2: この母艦ではクラスタ一括読みが走らない**（hull 算術を実 GGUF のヘッダ索引で解いた）

- `expert_fill.hpp:354-361` の `cluster_hull_fits()` は「run の hull が 1 行ずつ walk する byte の 5/4 を越えたら拒否」。拒否されると `touch_cluster()` は 0 を返し、呼び手は行単位 walk へ倒れる（`expert_fill.hpp:381-388`）。
- 実母艦（`Qwen3.8-Flash-Next-GSQ-RCO-abliterated-IQ3_S-00001-of-00002.gguf`、テンソル本体 read 0・ヘッダ索引のみ）で 48 層すべてを解いた。gate/up = `IQ3_XXS` dims `[2560, 640, 512]` → `rb_gu = 980`・`src_mat_gu = 627,200`、down = `IQ4_NL` dims `[640, 2560, 512]` → `src_row_dn = 360`・カード 1 枚の FF 半分ぶんの `rb_dn = 180`・`n_out = 2560`、`row_walk = 1,548,620`（算術は `l2_banks.cu:261-354` と `expert_fill.hpp:251-272` の一次実装そのまま。再計算スクリプトと JSON は `logs/tmp/s8a_hull_k.py` / `logs/tmp/s8a_hull_k.json`）。
- layer 0 の hull/walked 比は **k=1 で 1.0000（受理）・k=2 で 1.2026（受理）・k=3 で 1.2701（拒否）**。k → ∞ の極限は `(2*627,200 + 921,600) / 1,548,620 = 1.405` で、**5/4 を永久に越える**。
- **48 層の「最初に拒否される k」の分布: k=2 で拒否 9 層 / k=3 で 24 層 / k=4 で 15 層**（`logs/tmp/s8a_hull_k.json` の `first_refused_k_histogram`）。しきい値 3 のクラスタは **どの層でも一括読みにならず、3 行に達する前に reject される**（k=3 で受理される 9 層があっても、run は 512 専門家を 1 個の run に畳むので k は layer 単位で 48 以上の値へ走る）。
- つまり ON は「**worker を 2 本へ減らす代償だけ払い、買えるはずの一括読みは 1 バイトも買えていなかった**」。§2.3 の机上 bench（`logs/tmp/s4f_io_bench.txt`: 197.1 → 376.5 MiB/s）が効くのは hull が収まる geometry のだけで、**2 枚で fp16 合計を割り合わせる現行スライスでは gate 行列の半分ずつを 2 枚が所有するためハルが必ず隣专家の slice を跨ぐ**（`expert_fill.hpp:354-361` の comment に同じ算術を一次実装として残した）。

**根治（stage `a58d4b41c8a9515bf602568bee501665`）**

1. **`split_warm_runs()`（`zero_boot.hpp:607-634`）** — run を `total / threads` 行ぶんの part へ均等分割して fan-out へ渡す。part は (a) 自分の run の行を重複・欠損なく Exactly に覆う、(b) しきい値（`FNX_ZB_CLUSTER_MIN_ROWS`）未満へ細くしない、(c) 元の geometry（owner）を保つ、(d) `total < threads * floor` のときは素通し。**fan-out は再び worker 数ぶん以上の ITEM を受け取る**。`l2_pf.cu:2123-2124` と `prefill.cu:1523-1524` で `fan_out((int) parts.size(), …)` へ切り替えた。
2. **`cluster_hull_fits()` の分離と冒頭拒否（`expert_fill.hpp:354-361` / `:374-381`）** — 5/4 門を関数として独立させ、`touch_cluster()` は呼ばれる前に拒否を判定する。机上テストが門そのものを歩ける形にした（case 4）。
3. **拒否ハルは非ブロッキング read-ahead へ（`l2_pf.cu:2122-2137` / `prefill.cu:1522-1536`）** — 一括読みが使えない run には `hint_cluster()`（`expert_fill.hpp:419-425` の `madvise(MADV_WILLNEED)`）で **これから walk する範囲そのもの**を提前させ、ページを待たない。run/20261227-152004 / 164227 で次層 hint が **3.1 ms / 47 calls（47.78 GiB）**しかならない＝待た先に読みの実測済みコストが既に出ており、同じ door を自層の拒否ハルへも適用する形。walk 自体は従来どおりの行単位で、読む byte も順序も変えない。
4. **4 ノブすべて既定 OFF 維持** — OFF 側は `l2_pf.cu:2083-2102` の `fan_out((int) v.size(), …)` の一行から 1 バイトも変わっていない。`cuobjdump` 差分 0 行・新規カーネル 0・新規 pinned / mlock / CUDA stream 0（§6.2）。

**期待（一次数値からの算術。**実測ではない**）** — worker が 8 本へ戻るので prewarm は OFF の **3.635 GiB/s** が床になり、拒否ハルの read-ahead（47.78 GiB で 3.1 ms）が上乗せになる方向。OFF 比で cut 並列 -3.9%（boot）/ -7.1%（長文 pass）と長文 `prompt_ms` の短縮が実測で残るはず。**Run 22b の 5 走目（根治後 stage での実機対照）は未実施**。

**Gate A / B とランナー回帰（2026-12-27 夕方・`CUDA_VISIBLE_DEVICES=""`）**

- Gate A: C++ 単体 **51 run 中 50 pass / 1 fail**（fail は `card_check_test` だけ = GPU 実機前提の環境既存 fail。Step 7 基準 51 / 50 / 1 と同じ収支）、**-Wall -Wextra の診断 0 行**（`logs/tmp/s8a_gateA_cpp.txt`）。`zb_cluster_fill_test` は **74 check / 0 fail**（HEAD の 50 check から +24。case 4 に hull 門 6 check、case 7 に分割 18 check: run の 1 個 collapse 再現・part の exact tessellation・しきい値幅の維持・geometry 不変・`fan_out` への ITEM 数 ≥ worker 数・1 個 unsplit で worker 1 本 / 分割で 8 本・`threads * threshold` 未満のリストは素通し・part の空 0）。Python は l7 6 モジュール **Ran 224 tests / OK**。
- Gate B: `build_sm75` 増分のみ rc=0・warning 0 行・error 0 行、**stage MD5 `a58d4b41c8a9515bf602568bee501665`**、`cuobjdump --dump-resource-usage -arch sm_75` 7,533 行で基準 `logs/tmp/s3i_res.txt` と **差分 0 行**、シンボル 3,542 → 3,542（既存増減 0・追加 0）、ELF arch 構成 sm_75 34 / sm_120 35 / sm_120a 1 のまま、出荷 `engine/strata-split-2-sm75` `443db65350dbde071a851c9350f419be` は不変（`logs/tmp/s8a_gateB.txt`）。
- ランナー: 「arm1 がページキャッシュの恩恵を受ける」という §3.7〜§3.9 の前提文言を実測事実へ訂正（`S8A_WHOW` / `S8A_MHOW` / `S8A_LHOW` / `S8A_EQNOTE`・dry-run 表示）。stage MD5 梯子は STEP8A 含む 14 枝を `a58d4b41c8a9515bf602568bee501665` へ同期。`bash -n` 全本 RC=0、**全 23 モード `--dry-run` rc=0 / WARN 0 / FAIL 0**（`logs/tmp/s8a_dryrun5.txt`）、`mock/mock_check.sh` **MOCK: PASS**（157 関数実呼び・判定向き 808 件一致・`logs/tmp/s8a_mockJ.txt`）、`logs/tmp/s7b_mock_mutation.sh` **caught=153 / missed=0 / anchor_problems=0**（`logs/tmp/s8a_mutH.txt`。分割呼び口削除・helper リネーム・下限ガード解除・hull 拒否無効化・read-ahead 除去・fan_out へ素の run 列を返す、など engine 側変異 9 本を含む）。


### 3.11 実機 Gate C run/20261227-182945 の一次実測と、拒否ハルの read-ahead を閉じた根治（2026-12-27）

`--step8a-only` / **PASS 69 / WARN 11 / FAIL 2**（`logs/tmp/gatec_step1/run/20261227-182945/`）。§3.10 で入れた `split_warm_runs()` は狙いどおりに働き、**3.66 倍の後退はここで消えた**（boot prewarm 49,126.7 / 48,105.5 ms → **17,918.7 / 15,869.6 ms**、`loaded in` 89.2 / 93.1 s → **55.9 / 59.8 s**で 1 番目の arm1 は OFF の 59.0 s を 3.1 s 下回った）。`Xid` は 0 行、原本と working drive 資産は不変。残った FAIL は **`s8a_prompt_ms`**（+21.6% / +35.3%）と **`s8a_repeat_s8acut`** の 2 件で、前者はエンジン側（§3.10 の根治で足した「拒否ハルへの read-ahead」そのもの）、後者はランナー側の判定条件だった。

**3 arm の一次実測**（`s8a/arm_{s8acut,s8aoff,s8apara}.txt` と `s8a{cut,off,para}/strata-tp.log` の load trace。arm1 = `FNX_ZB_CUT_PARALLEL=1` + `FNX_ZB_CLUSTER_MIN_ROWS=3` / arm2 = 8a ノブ無し（基準）/ arm3 = arm1 + `FNX_ZB_LOOKAHEAD=1`。判定は arm2 → arm3 の同条件対照）

| 測定 | arm1（cut 並列 + cluster） | arm2（8a OFF / 基準） | arm3（arm1 + 次層先読み） |
|---|---|---|---|
| boot `slot rows prewarmed` | 17,918.7 ms / 48 calls / 48.82 GiB | **13,111.8 ms** / 48 / 48.82 | 15,869.6 ms / 48 / 48.82 |
| boot `slot rows cut and copied` | **5,677.8 ms** / 48 | 10,356.6 ms / 48 | **9,791.6 ms** / 48 |
| boot `next layer rows prewarmed` | 印字 0 行 | 印字 0 行 | 3.2 ms / 47 calls（47.78 GiB） |
| boot `warm: the prompt path, 64 tokens` | 26,084.3 ms | 27,035.9 ms | 28,767.1 ms |
| `sfnx: loaded in` | **55.9 s** | 59.0 s | 59.8 s |
| 長文 pass（1,794 token）prewarm | 14,353.2 ms / 48 / 48.31 GiB | **9,150.4 ms** / 48 / 48.56 | 17,963.9 ms / 48 / 48.31 |
| 長文 pass cut | 9,514.3 ms | 10,180.8 ms | **9,558.2 ms** |
| 長文 pass `next layer` | 印字 0 行 | 印字 0 行 | 9.7 ms / 47（47.29 GiB） |
| 長文 pass `l3: cold expert rows` | 30,948.3 ms / 14,420 calls / 14.53 GiB | **29,479.4 ms / 12,518 calls / 12.61 GiB** | 35,505.3 ms / 14,350 / 14.46 |
| 長文 1 本の `prompt_ms` | 28,774.2 ms | **23,659.0 ms** | 32,018.9 ms |
| 2 本目 pass（67 token / 256 生成）prewarm / cut | 14,787.5 / 9,643.3 ms | **8,438.1 / 10,182.2 ms** | 14,351.7 / 9,589.5 ms |
| 起動前 `Cached` | 26,743,392 kB | 39,868,160 kB | 42,128,388 kB |
| 長文応答の sha256 | `9489fc93…`（arm3 と一致） | `c823bc2c…`（基準） | `9489fc93…` |

長文応答は 3 arm とも `finish_reason=length`（256 token で推論が切れる）で、arm1 と arm3 は 1 バイト一致、arm2 とは 218 / 224 文字・共通前頭 209 文字（95.9%）の分岐だった。U+FFFD は 0。`det_soft_cmp` の契約どおりこれは WARN 側に数えられている（sha 不一致だけでは FAIL にしない = Step 1 からの既存運用）。

**FAIL 1 `s8a_prompt_ms` —— 伸びた金額は全部 prewarm の読み**

- pass ごとの内訳で、`prompt_ms` の増分と prewarm の増分がほぼ同じ金額だった。arm2 → arm1 は `prompt_ms` **+5,115.2 ms** に対し prewarm **+5,202.8 ms**（9,150.4 → 14,353.2 ms）、arm2 → arm3 は **+8,359.9 ms** に対し **+8,813.5 ms**（9,150.4 → 17,963.9 ms）。同じ pass で cut は短縮している（10,180.8 → 9,514.3 / 9,558.2 ms）。だから伸びたのは cut でも H2D でもカード計算でもなく、**ファイルから行を読む prewarm** である。
- ON 側が prewarm で読む行は OFF と同じ（`split_warm_runs()` は run を隙間・重複なく分け、拒否されたハルは行単位 walk へ倒れる）。OFF との違いは §3.10 の根治で入れた **拒否ハルに対する `hint_cluster()`（ハル範囲全体の `madvise(MADV_WILLNEED)`）** だけだった。
- **容疑 A（拒否ハルの over-read）は算術で確定**した。`logs/tmp/s8a_hull_k.json`（出荷 GGUF のヘッダ索引だけで 48 層を解いた一次計算・テンソル本体 read 0）では、**48 層平均でハルは walk が名指す byte の 1.2847 倍（k = 3）・1.3203 倍（k = 4）**（layer 0 だけなら 1.2701 / 1.3038、k = 8 で 1.5288 倍）。5/4 門を通る run は k = 2 で 39 層、k = 3 で 15 層、**k ≥ 4 は 0 層**なので、この母艦のクラスタは必ず門の外に落ち、**walk が読まない隙を 28.0%（k = 3）〜 31.5%（k = 4）分、drive に先に読ませる**形になる。
- 実ログにも同じ跡が出ている。同じ長文 pass で `l3: cold expert rows cut out of the file` が **12.61 GiB / 12,518 calls → 14.53 GiB / 14,420 calls**（+1.92 GiB / +15.2%）へ増えた。ハルが呼んだ隙のページが、decode が実際に待つ行をページキャッシュから押し出している。
- **容疑 B（`prefill.cu` 側の batch cut / fan-out のオーバーヘッド）は同じログで否定**できる。cut counter は 3 pass すべてで短縮（boot 10,356.6 → 5,677.8 / 9,791.6 ms、長文 10,180.8 → 9,514.3 / 9,558.2 ms、2 本目 10,182.2 → 9,643.3 / 9,589.5 ms）し、`ERR_LINES=0`。増加は prewarm と `l3` cold の側にだけ載っており、cut 側には載っていない。
- LOOKAHEAD の上乗せも同じ構造だった。印字上 next-layer は 3.2 ms（boot）/ 9.7 ms（長文 pass）で、申込が syscall だけであることは §3.8 の決着どおり。しかし**ページを受け取る側の層**で prewarm が arm1 14,353.2 → arm3 **17,963.9 ms（+3,610.7 ms）**、`prompt_ms` が 28,774.2 → **32,018.9 ms（+3,244.7 ms）** 伸びている。先読みは「待たない」のではなく、**同じ 1 台の drive と 1 個のページキャッシュと同じ充填と共有**していた。

**行単位の hint は代用にしない（実測床）**

`FNX_ZB_LOOKAHEAD` の先読みを行単位 `madvise` に落とすと、1 層ぶんで **24,320 行 × 3 span = 72,960 call**、pass あたり 3.4M call になる。`logs/tmp/s8a_madvise_bench.txt`（同マシン・同ファイルで実測）では **0.906 µs / call** が床で、**1 pass 3.11 s** が syscall だけのコスト。しかもこれは**ページがすべて resident な状態の床**なので、実-fetch はこの上に加算される。だから「行単位 hint」は拒否ハルの代替にならない。

**根治: 拒否ハルには read-ahead も頼まない（`hint_cluster_if_dense()`）**

- `engine/src/split/src/expert_fill.hpp:446-450` に dense 門を追加。`cluster_hull_fits()`（5/4 門）が false のハルは **0 を返して何も頼まない**し、true のときだけ `hint_cluster()`（`madvise(MADV_WILLNEED)`）を発行する。門の算術と上記実測値は `expert_fill.hpp:427-445` の comment に残した。
- 呼び出し側 3 箇所を実測どおりへ倒した。
  1. `engine/src/split/src/l2_pf.cu:2134-2141`（`warm_streamed_rows()` の fan-out 内）: `touch_cluster()` が拒否したら **行 walk だけ**（wide hint を消した）。読む byte は OFF と同一。
  2. `engine/src/split/src/l2_pf.cu:2181`（`hint_streamed_rows()` = `FNX_ZB_LOOKAHEAD`）: 次層は **dense なハルだけ** `hint_cluster_if_dense()` に通し、拒否 run は何も頼まない。行単位の hint fallback も削除（上記 3.11 s）。
  3. `engine/src/split/src/prefill.cu:1531-1537`（`zb_warm_experts()`）: prompt 側の充填も walk 側と同じ門。
- **契約は不変**: 4 ノブすべて既定 OFF、OFF 経路は 1 バイトも動いていない。新規 CUDA カーネル 0・新規 pinned 0・mlock 0・CUDA stream / event 0・CUDA Graph 非接触。`cuobjdump --dump-resource-usage -arch sm_75` は基準 `logs/tmp/s3i_res.txt` と **差分 0 行**、シンボル 3,542 → 3,542（§6.2）。
- 机上テストへ dense 門の検証を 8 check 追加（`zb_cluster_fill_test` は **82 check / 0 fail**）。①拒否ハルでは `hint_cluster_if_dense()` が 0 を返し、②密なハルでは 1 回の wide hint になり、③門の判定は `touch_cluster()` と必ず一致し、④hint は宛先へ byte を 1 つも書かない、ことを確認している（§6.1）。

**FAIL 2 `s8a_repeat_s8acut` —— `max_tokens=256` の正常打ち切りを FAIL にしていた**

- `det_s8acut.json` を直接読むと `finish_reason=length` で content は `2,3,5,7,11,13,17,19,23,29,`（**素数 10 個を先頭から誤りなく昇順**、U+FFFD 0、非 ASCII 0）。`det_s8acutb.json` は `finish_reason=stop` で素数 20 個完走。つまり 1 回目は 256 token で切れないと完走できない設問であり、`det_sanity_s8acut_a` は「内容は健全だが列挙が途中で切れた」で WARN になっていた（b の 20 個完走と sha が割れただけ）。
- `det_repeat_cmp` の `sound()` は「素数 20 個完走」だけを通す実装だったので、打ち切り側が理不尽に FAIL していた（§3.9 で入れた near-tie 門と揃っていない）。
- 根治（`logs/tmp/gatec_step1/run_gatec_step1.sh:1333-1339` と `:1341-1391`）: 門を 2 段にした。共通は ① 文字化け 0（非 ASCII / U+FFFD / 制御文字 / NaN）② 列挙が `first_primes(n)` と**先頭から途切れなく一致**（素数でない数・とび・重複・逆順は弾く）。そのうえで **`finish=stop` は 20 個以上**、**`finish=length` は 1 個以上**を内容健全（= `det_sanity` が WARN にする打ち切りと同じ扱い）とし、空・破綻・誤列・`stop` で 20 個未満は従来どおり FAIL に残した。WARN 文言には両応答の列挙個数（`素数 ${listed_a} + ${listed_b} 個`）を載せ、`finish=length` の末尾 1 トークン切り掛け（`…29,3` が 31 の途中）は既存の許容を維持。
- 回帰: `mock/mock_check.sh` へ実行時検証 4 本（`repeat_lenhealthy` = 健全な 10 個打ち切り → WARN、`repeat_lenbroken` = 素数でない数 → FAIL、`repeat_lennone` = 空 → FAIL、`repeat_halffinish` = `finish=length` で壊れた列 → FAIL）と静的検査 **(14c) `s8a_refused_hull_no_hint`**（walk 側が `hint_cluster` を呼んでいないこと・dense 門の 3 トークン・実測 run 名がソース comment に残っていること）を追加。変異は **(116b)(116c)(116d)**（`finish=length` branch・接頭辞検査・助手そのもの）、**(121)(122)**（walk 側 / prefill 側へ拒否ハル hint を戻す）、**(126)(127)(128)**（dense 門を外す 3 とおり）を追加・差し替えた。

**8a の到達点と Run 22b 6 走目への期待（一次数値からの算術。**実測ではない**）**

cut 並列は 3 pass すべてで短縮を実測済み（boot **-4,678.8 ms / -45.2%**、arm2 → arm3 で **-565.0 ms / -5.5%**、長文 pass **-622.6 ms / -6.1%**）。拒否ハルの read-ahead を閉じれば、ON 側の prewarm は OFF と同じ読み列に戻るはずで、その場合の床は OFF の **48.82 GiB / 13,111.8 ms = 3.72 GiB/s** である。**Run 22b 6 走目（stage `c399eff78828e2cceaecc447da962f8f` での実機対照）は未実施**。dense 門が開く構成（単卡 geometry や本 engine が自分で pack した `.bank128` の連続行）で wide read-ahead が実際に効くかも未実測のまま（§9.2）。
- この段の検証（2026-12-27 夜・拒否ハルの read-ahead を閉じた dense 門適用後・`CUDA_VISIBLE_DEVICES=""` で GPU と本番 `8010` 非接触）: `bash -n` 全本 RC=0、**全 23 モード `--dry-run` で rc=0 / WARN 0 / FAIL 0**（`logs/tmp/s8a_dryrun8.txt` の終端 `S8A_DRYRUN_DONE bad=0`）、`mock/mock_check.sh` **MOCK: PASS**（157 関数を実呼び・未定義変数 0 件・**判定向き 814 件**一致・`logs/tmp/s8a_mockL.txt`。Run 22 の静的検査 23 本、`det_repeat_cmp` の実行時 4 方向は `finish=length` の健全打ち切り = WARN / 素数でない数 = FAIL / 空 = FAIL / `finish=length` で壊れた列 = FAIL の期待どおり）、`logs/tmp/s7b_mock_mutation.sh` **caught=159 / missed=0 / anchor_problems=0**（`logs/tmp/s8a_mutK.txt`）。dense 門で `expert_fill.hpp` の `MADV_WILLNEED` が 2 箇所 → 3 箇所になったため `s8a_lookahead_nonblocking` の期待 anchor 数を 3 へ更新し、更新後は dense 門を閉す 3 とおり（`lookahead_wide_hint_unbounded` / `dense_gate_always_true` / `dense_gate_refusal_dropped`）と walk 側・prefill 側へ拒否ハルの read-ahead を戻す 2 とおり（`refused_hull_hint_back_in_walk_l2pf` / `refused_hull_hint_back_in_walk_prefill`）をすべて catch した。docs 4 点（`tools/check --only docs`・`tools/check_links.py --anchors`・`tools/pages_build.py`・`logs/tmp/pages_verify.py`）は RC=0、`PAGES VERIFY: PASS` / dangling 0、設計書の禁止簡体字 6 語は 0 件。 stage MD5 を §6.2 の最終ビルド値 `c399eff78828e2cceaecc447da962f8f` へ同期したあとも回帰を束で取り直した（`logs/tmp/s8a_final_chain.sh`）: mock **MOCK: PASS**（判定向き 814 件一致・`logs/tmp/s8a_mockL.txt`）、**全 23 モード `--dry-run` rc=0 / WARN 0 / FAIL 0**（`logs/tmp/s8a_dryrun8.txt` の `S8A_DRYRUN_DONE bad=0`）、変異 **caught=159 / missed=0 / anchor_problems=0**（`logs/tmp/s8a_mutK.txt`）で収支は変わっていない。

---

### 3.12 Run 22a の CPU 単体で `l3_pool_test` が出した `rc=139`（2026-12-27）

`--step8a-only` / **run/20261227-201539 = PASS 42 / WARN 0 / FAIL 10**（所要 5 s）。Run 22a の `s8a_cpu_l3_pool_test` が **`rc=139`（SIGSEGV）・ビルド警告 0 行・実出力 0 行**で落ち、`s8a_cpu_all` が FAIL になった。ランナーは fail-closed で Run 22b を走らせなかったので、FAIL のうち 9 件（`s8a_arm_*`・`s8a_cut_shorten`・`s8a_lookahead_async`・`s8a_load_seconds`・`s8a_answer_*`）は未実行の連鎖。`Xid` は 0 行で、出荷 4 バイナリ・`draft_vocab_en.bin`・原本・`8010` は無傷だった。直前の run/20261227-182945 の Run 22a では同じテストが `all cases ok` だった。

**再現実測（runner と同じ flags・`logs/tmp/gatec_step1/run_gatec_step1.sh:9666-9690`）**

| 実行条件（修正前のソース） | 結果 |
|---|---|
| 逐次 1 本 × 40（CPU 遊休時） | 40 / 40 pass |
| 8 プロセス並列 × 5 ラウンド = 40 回（12 cores 過積載） | **`rc=139` 4 回** / `rc=1` 28 回 / `rc=0` 8 回 |
| ASan + UBSan × 8（8 並列） | 報告 0 件 |
| TSan × 5（8 並列） | **4 回が data race** |

- gdb の backtrace はクラッシュ点を `memcpy (__dest=…, __src=0x0, __len=4096)`（`/usr/include/x86_64-linux-gnu/bits/string_fortified.h:29`）と示し、呼び手は `engine/src/split/tools/l3_pool_test.cpp:346` の `t8_stress` の lambda。**`ensure()` は OK を返しているのに、渡された行が `nullptr`** だった。
- TSan の報告は同じ窓の別側。読みは `tools/l3_pool_test.cpp:346` の `memcpy`、書き込みは `tools/l3_pool_test.cpp:94` の `sb_fill`（`src/l3_pool.hpp` の `src_.fill` 経由）、確保元は `tools/l3_pool_test.cpp:108` の `al_alloc` ← `take_row_locked`。**free list へ戻った行を別 expert の充填が書き換えている最中に、前の読み手がまだバイトを写していた**。

**真因（`engine/src/split/src/l3_pool.hpp` の pin と drop の順序対）**

- reader 側 `try_pin`（修正前 `:279-291`）は「参照を 1 足す → seq_cst fence → 状態を再読」。dropper 側は「状態を動かす → 参照を読む」という対（Dekker）でなければならない。`release(expert, keep=false)`（修正前 `:227-235`）はそのとおりに読んでいた。
- **eviction 経路だけ対になっていなかった**。`take_row_locked`（修正前 `:334-365`）は `pick_victim_locked`（修正前 `:294-302`）で `ref == 0` を確認してから `drop_locked`（修正前 `:313-323`）を呼ぶが、`drop_locked` は CAS で状態を ABSENT へ動かした**あとに参照を読み直さない**。scan から CAS のあいだに reader が 1 本入ると、drop はそのまま `addr` を 0 にして行を free list へ返す。
- `ensure_now` は `try_pin` が true を返した**あとに** `s.addr.load()` を読んでいた（修正前 `:146-152` と `:160-166`）。だからこの窓では「OK なのに `out == nullptr`」が起きる。行が別 expert へ再利用された場合は撕裂読みになり、TSan の報告はそちらの形だった。
- 窓は ns 級で、**pool が上限まで埋まって eviction が起きていること**と **CPU 過積載**の両方が必要。前 2 回の Run 22a は無負荷で、この run の 20:16 当時は別の変異ジョブ（`logs/tmp/s7b_mock_mutation.sh`）が 12 cores を圧迫していた。本番の充填でも同じ窓は通るため、実測で踏んだのは今回が最初。

**根治（engine・最小差分・4 ノブは既定 OFF のまま）**

1. `try_pin(Slot&, uintptr_t*)`（`engine/src/split/src/l3_pool.hpp:293-310`）。**参照を生きている間にアドレスを 1 度読んで呼び手へ渡す**形にし、負けた経路では必ず参照を返す。READY なのに `addr` が 0 の場合も false（呼び手がもう 1 度訊き直す）として、**OK とともに NULL が渡る経路を消した**。対の access（`ref` 加算・状態読 2 回・参照返却）は seq_cst。x86 では seq_cst load は acquire と同じ MOV で、実際に増える命令は drop 側の fence 1 本だけ。
2. `drop_locked`（`:337-355`）。CAS で ABSENT を publish した**直後に seq_cst fence を置いてから** `ref` を読む。非 0 なら CAS で READY へ戻して false を返し、`addr`・free list・カウンタには触らない。これで eviction 経路も release 経路と同じ対になった。
3. `take_row_locked` の eviction ループ（`:379-388`）。drop に断られた回数を `nexp_ + 1` で打ち切り、超えたら null（= REFUSED の fail-closed）で返す。rollback と張り合って mutex の下で空回りしないための床。
4. 新しいカウンタは 0。`/v1/l2/status` のキー集合は不変。

**根治（テスト・`engine/src/split/tools/l3_pool_test.cpp`）**

- t8 は「OK なのに行が無い」を `8: an OK answer always carried a row` として数える。クラッシュすると verdict ごと消える（stdout が pipe buffer に残ったまま死ぬ）ため、名前つきの FAIL に置き換えた。
- 再試行は 64 回を越えると `std::this_thread::yield()` し、上限は 2,000 回から **120 s の wall clock** へ替えた。BUILDING / REFUSED は「ほかの誰かが今読んでいる。あとで訊き直して」という答えで、12 cores に 8 プロセス × 8 thread が載ると、空回りする spinner が **builder に必要な CPU を握り続ける**。修正前は試行上限の枯渇（`ok=1599 / 1600` = 1 スレッドだけ饑えた）が 40 回中 28 回で、エンジンではなくテスト側の設定が原因だった。
- 修正後の反復（実測）: **8 並列 × 15 ラウンド = 120 回で `rc=0` 120 / 120**（修正前は SIGSEGV 4 回 / `rc=1` 28 回 / pass 8 回）、逐次 20 回 0 fail、**ASan + UBSan 16 回で報告 0 件**、**TSan 16 回で race 報告 0 件**（同じハーネスの修正前バイナリは 16 回中 15 回が race を報告）。

**ランナー側の根治（`logs/tmp/gatec_step1/run_gatec_step1.sh`）**

- Run 22a のテスト実行へ `stdbuf -o0` を追加（`:9690` 付近）。Gate A のハーネス（`logs/tmp/s8a_cpp.sh:13`）はすでに入れていた差で、Run 22a では出力が pipe buffer ごと消えて `l3_pool_test.out` が 0 行になっていた。非 0 終了は 139 = SIGSEGV のようにシグナル名を解いて載せ、FAIL 文言へ実バイナリと実出力のパスを載せる。
- **Run 22b が走っていないときの fail-closed 穴**を塞いだ。arm 記録が無いと `s8a_get` は `?` を返すだけだが、判定側の awk が `+0` でそれを 0 へ潰していた。実測で `s8a_warm_total` は `PASS … 0 -> 0 ms`、`s8a_prompt_ms` は `PASS ? ms`、`s8a_lookahead_worth` は `PASS ? + ?`、`s8a_off_quiet` は `PASS … 印字行数 arm1 ? ・ arm2 ?` だった。門は 2 つ。`s8a_missing` は比較に使う 8 key（`s8aoff` / `s8apara` の `CUT_MS` / `PRE_MS` / `LOADED_S` / `LONG_PROMPT_MS`）を名指しして欠落を数え、1 つでも欠ければ 5 判定（`s8a_cut_shorten` / `s8a_warm_total` / `s8a_lookahead_worth` / `s8a_load_seconds` / `s8a_prompt_ms`）を FAIL にする。`s8a_arm_ran` は arm 記録に `loaded in` が読めるかを見て、boot していない arm に対する既定 OFF 契約 `s8a_off_quiet` を未検証の FAIL にする。
- 回帰: mock へ静的行 `s8a_values_fail_closed`（helper の実在・`S8A_MISSV` の名指し・5 箇所の `NOFIT -> FAIL` 上書き・boot 門・`stdbuf -o0`）と helper 実呼び 7 本（run/20261227-182945 の実測値を写した arm fixture / key 1 個の欠落 / 記録その物が無い / boot 判定の 4 方向）を追加。変異は **(129)〜(134)**（門の消去 / FAIL を WARN へ緩める / `s8a_missing` に値を読ませない / `s8a_arm_ran` の key 違い / boot 門を外す / `stdbuf -o0` を落とす）を追加した。

- 回帰ハーネス側の穴も 1 件塞いだ。mock の静的検査 (17) は helper 本体を **行番号の 10 行固定窓**で切り出していたため、`s8a_missing` から値読み（`v="$(s8a_get "${tk%%.*}" "${tk##*.}")"`）を消した変異 `values_missing_helper_blind` が、窓へ混み出した次段の `s8a_arm_ran` とその comment 内の `s8a_get` に助かって PASS のまま残った（初回の実測収支は `MUT: caught=164 / missed=1 / anchor_problems=0`）。窓を閉じ brace `    }` で止める `helper_body()` へ差し替え、`s8a_arm_ran` の `LOADED_S` 検査も同じ締め方にした（`logs/tmp/gatec_step1/mock/mock_check.sh:8434-8455`）。組み直した後の再走実測: 変異は **`MUT: caught=165 / missed=0 / anchor_problems=0`**（`logs/tmp/s8a_mutN.txt`）で `values_missing_helper_blind` も `s8a_values_fail_closed` を FAIL にする側へ落ち、`mock/mock_check.sh` は **MOCK: PASS**（157 関数を実呼び・未定義変数 0 件・判定向き 822 件すべて一致・`logs/tmp/s8a_mockN.txt`）。

**この段の実機状態** — Run 22b（実機の 3 arm 対照）は未実行のまま。Step 8a の実装側の到達点は run/20261227-182945（§3.11）の数値で変わりない。

### 3.13 実機 Gate C run/20261227-211500 の一次実測と、`FNX_ZB_CLUSTER_MIN_ROWS` が walk の並びを壊していた確定（2026-12-27）

**run/20261227-211500（7 走目 / stage `b0f1f21044901dc3c843f5b96b22f4d2` / `--step8a-only`）= PASS 70 / WARN 11 / FAIL 1**

- Run 22a は `l3_pool_test` を含めて `all cases ok`。§3.12 の Dekker 対の根治（`engine/src/split/src/l3_pool.hpp:293-310` / `:337-355` / `:379-388`）は実機の CPU 単体でも通った。
- **「拒否ハルへの read-ahead が残っているのが犯人」という §3.11 までの見立ては、arm1 の数値で否定された**。arm1 は `FNX_ZB_LOOKAHEAD` を立てない（next-layer 印字 0 行）のに、長文 `prompt_ms` が最も悪い側の arm と同じだけ悪い。
- 残った FAIL は `s8a_prompt_ms` の 1 件だけ。**`s8a_cut_shorten` は `11,024.6 → 10,273.5 ms`（-6.8%）で PASS**、`s8a_lookahead_async` は `0.6 ms / 47 calls`（自層 prewarm の 0.0%）、`s8a_off_quiet` PASS、`s8a_warm_total` +4.2% / `s8a_load_seconds` +1.5% は WARN、生成文 1 バイト一致、`Xid 0`、`8010` 自動復旧（95 s）、保護項目はすべて PASS。

**3 arm の load trace 横並び（実ログから写した実数）**

| 実測 | arm1 `s8acut`（`CUT_PARALLEL=1` + `CLUSTER_MIN_ROWS=3`） | arm2 `s8aoff`（8a ノブ無し = 基準） | arm3 `s8apara`（arm1 + `LOOKAHEAD=1`） |
|---|---|---|---|
| boot `l2pf: slot rows prewarmed from the file` | 16,793.3 ms | **13,652.1 ms** | 15,431.4 ms |
| boot `l2pf: slot rows cut and copied` | 5,650.2 ms | 11,024.6 ms | 10,273.5 ms |
| boot `l2pf: next layer rows prewarmed from the file` | 印字無し（0 行） | 印字無し（0 行） | 0.6 ms / 47 calls |
| `sfnx: loaded in X s` | 57.3 s | 59.9 s | 60.8 s |
| 長文 pass の `l3: cold expert rows cut out of the file` | 32,091.3 ms / 14,156 calls / 14.24 GiB | 34,274.6 ms / 14,118 calls / 14.20 GiB | 32,772.7 ms / 13,714 calls / 13.81 GiB |
| 長文 pass の `l2pf: slot rows prewarmed from the file` | 17,742.9 ms / 47.81 GiB | **8,191.4 ms / 48.06 GiB** | 19,176.6 ms / 48.31 GiB |
| 長文 pass の `l2pf: slot rows cut and copied` | 9,793.2 ms | 10,617.8 ms | 10,038.8 ms |
| 長文 `prompt`（`slot 0: prompt 1794 tokens = ... in X ms`） | **32,620 ms** | **23,561 ms** | 33,461 ms |
| 起動前 `Cached` / `DROP_CACHES` | 26,724,476 kB / denied | 41,986,024 kB / denied | 40,006,116 kB / denied |

- 出处: `logs/tmp/gatec_step1/run/20261227-211500/s8a{cut,off,para}/strata-tp.log:141`（`warm: the prompt path`）、`:155-158`（boot の 4 counter）、`:176-184`（長文 pass の counters と `prompt` 行）、`s8a/arm_s8a{cut,off,para}.txt`（`PRE_MS` / `CUT_MS` / `NEXT_MS` / `LOADED_S` / `LONG_PROMPT_MS` / `PREBOOT_CACHE_KB` / `DROP_CACHES`）。
- **起動順のキャッシュ差では説明できない**（1 番目の arm1 の `Cached` が 26,724,476 kB で最小、2 番目の arm2 が 41,986,024 kB で最大。arm1 は不利な条件で prewarm を 3,141.2 ms 遅くしている）。`/proc/sys/vm/drop_caches` は運用者から書けない（3 arm とも `denied`）。

**+9,059.2 ms の内訳（counter 1 行単位で閉じた）**

- 長文 pass: prewarm `8,191.4 → 17,742.9 ms` = **+9,551.5 ms**、cut `10,617.8 → 9,793.2 ms` = **-824.6 ms**、`l3: cold expert rows` は逆に 2,183.3 ms 速い。合計 `+9,551.5 - 824.6 = +8,726.9 ms` で、**2 つの counter だけで実測の `prompt_ms` 差 +9,059.2 ms の 96.3 % を説明**できる（残り 332.3 ms は load trace に立たない待ち = fill の外側。層またぎの wait と見るのが自然だが、ここは推測）。
- boot: 同じ 2 counter が prewarm **+3,141.2 ms** / cut **-5,374.4 ms**。**cut の並列短縮は本物で、prewarm がそれを食い潰している**（boot では cut 側が大きくて `loaded in` は 2.6 s 速い）。
- **`FNX_ZB_CUT_PARALLEL` は prewarm の counter の内側で 1 度も読まれない**（`l2_pf.cu:2342` がこの flag の唯一の読み口で、prewarm 印字は `:2305`）。`FNX_ZB_LOOKAHEAD` も arm1 では未設定。**残った変数は `FNX_ZB_CLUSTER_MIN_ROWS` が変える walk の並びだけ**だった。
- **読んだ byte 自体は 3 arm で同じで、悪い側の arm1 は read 路ではむしろ速い**。boot の stream は arm1 **147,635 MiB / 72,576 rows**（3 pass）で arm2 は 148,152 MiB / 72,832 rows（arm record の `STREAM_MIB` / `STREAM_ROWS` / `STREAM_PASS`）。run 中の `l3: cold expert rows cut out of the file` も loadtrace の 3 dump 合計で arm1 **91,750.4 ms / 62,488 calls**、arm2 **93,987.5 ms / 63,143 calls**、arm3 96,196.3 ms / 63,444 calls（長文 pass だけなら arm1 32,091.3 ms vs arm2 34,274.6 ms = 2,183.3 ms 速い）。**つまり +9,059.2 ms は「byte を多く読んだ」結果では無い**（読む量は同じ）。page cache へ載せに行く walk の *並び* が fault のまとまり方を悪くし、fault ごとに map される page が次に欲しい byte を含まないことが原因だ（下の真因 1）。

**真因 1: geometry 順へ組み替えると、1 thread の要求列が matrix の中で飛ぶ**

- OFF の walk は plan の piece 順を 1 piece = 1 item で `fan_out()` へ割る。piece 順は「専門家 e の card 0 分の span → 同じ e の card 1 分の span → e+1 の card 0 分」と続いている（`l2_pf.cu:2364-2377` が `pc.card == t` を claim する形そのまま）。**続けて読む byte が同一 matrix 内で途切れない**。
- ON は `build_warm_runs()`（`l2_pf.cu:2055`）で同一 tensor・同一 card の連続専門家へ組み替える。1 thread は「片方の half の連続 128 専門家」を持って、**span ごとに `src_mat_gu - half` バイトを飛ぶ**。飛んだ隙は別 thread の担当なので、続けて読む範囲が連ならない。
- **並びだけを切り出した机上実測**（`logs/tmp/s8a_walk_bench.txt` / ソース `logs/tmp/s8a_walk_bench.cpp`。母艦自身の行番号、同じ ntfs3 ボリューム上の実ファイル、同じ 8 thread、エンジンと同じ `touch_row()` と `cluster_hull_fits()`、pass のたびにページを返す）:
  - layer 0: **piece 順 3,977.8 MiB/s に対し geometry 順 3,312.6 MiB/s = 1.20 倍遅い**（minor fault 19,262 + major 71 → **27,027 + 735**）
  - layer 2: 3,926.9 → 3,158.5 MiB/s = **1.24 倍遅い**
  - 飛んだ参照のまわりで map されるページには、walk が次に欲しい byte が入らないため fault が増える（major 71 → 735）。**実機の長文 pass で見える 2.17 倍（5.87 → 2.69 GiB/s）がこの 1.20 倍へ隙ページの fault とページ押し出しが乗った値である点は推測**で、実測で切り分けられるのは机上の 1.20 倍（並びのみ）と実機の 1.23 倍（boot）/ 2.17 倍（長文 pass）の 3 点まで。

**真因 2: wide 読みは、この母艦では fan-out の粒度で 1 度も得られない**

`logs/tmp/s8a_hull_k.json`（母艦 GGUF の shard 1 本のヘッダだけ読み、48 層ぶんの幾何を算術で出したもの）を、**fan-out が実際に使う part の大きさ**で読み直した（5/4 門 = `expert_fill.hpp:354` の `cluster_hull_fits()`）。

| part の大きさ | hull / walked の byte 比（48 層） | 5/4 門を通る層数 |
|---|---|---|
| `l2_pf.cu` 側 = 1 層 1,024 card slice / 8 worker = **1 mapping の 128 行** | **1.3602 〜 1.5997**（layer 0 = 1.4020、layer 2 = 1.3602） | **0 / 48** |
| `prefill.cu` 側 = 1 road 512 行 / 8 thread = **64 行** | **1.3573 〜 1.5950**（layer 0 = 1.3988、layer 2 = 1.3573） | **0 / 48** |
| 参考: 同じ幾何で行数だけ落とすと | `k=4` で 1.2723 〜 1.4533（0 / 48）、`k=3` で 1.2420 〜 1.4029（**15 / 48**） | 行単位まで下りて初めて門が通る |

- 2 card のこの layout では 1 つの expert の gate / up は**両 card に half ずつ**乗っている。だから k 行のハルは「walk が読む byte の 2 - 1/k 倍 + down 分」になり、**part を 64 行 / 128 行まで大きくした瞬間に 48 層すべてで門が落ちる**。
- 結論としてこの母艦では **wide に組むと walk より 1.36 〜 1.60 倍の byte を読むだけで、得る物は無い**。walk と同じドライブ・同じ page cache を削る損だけが残っていた。

**根治（エンジン側 / 4 ノブはすべて既定 OFF のまま）**

- `wide_warm_parts()`（`engine/src/split/src/zero_boot.hpp:664`、説明的 comment は `:636-663`）を追加した。呼び手は「幾何で組んだ part の list」「しきい値」「`cluster_hull_fits()` を呼ぶ callback」を渡し、**返るのは実際に wide 読みする part の index だけ**。
- 呼び口は 2 箇所（`warm_streamed_rows()` = `l2_pf.cu:2083` と `zb_warm_experts()` = `prefill.cu:1512`）。どちらも
  1. wide と決めた part だけを `fan_out()` で `touch_cluster()`（`expert_fill.hpp:381`）へ流す、
  2. **wide が名指しなかった行は plan の piece 順のまま 1 行ずつ `touch_row()`**（`expert_fill.hpp:304`）。wide が既に読んだ行は二重 touch しない（照合は mapping pointer と行範囲の両方。`l2_pf.cu:2092` の `struct WideSpan` と `:2161-2167` の skip 判定）。
- 密な part が 1 つも無い層では wide list が空になり、**walk も item 数も thread 数も OFF と完全に同じ**になる。`cluster_min <= 0`（既定）なら `build_warm_runs()` すら呼ばず、OFF 経路は 1 バイトも動かない。
- 拒否した part へ wide の read-ahead も出さない（§3.11 の決着を維持。`expert_fill.hpp:446` の `hint_cluster_if_dense()` は密なハルへしか `MADV_WILLNEED` を出さない）。
- `zb_cluster_fill_test` case 8（`engine/src/split/tools/zb_cluster_fill_test.cpp:28` と `:457-557`）は 2 種類の geometry（母艦と同じ 2 card half 配列と、1 card が matrix を丸ごと持つ合成形）で picker を実呼びし、**① 母艦のかたちでは picker が空を返す＝walk は piece 順のまま、② 空が返るのは list が短いからではなく `cluster_hull_fits()` が全 part を拒否した結果であること、③ 密な geometry では選んだ part が層を隙なく敷き詰め、同じ行を 2 度数えず抜けも無く、④ 密な card と拒否された card が並ぶ layer では密な側の part だけ取り、もう片方の同じ行番号は walk に残る、⑤ 2 行はしきい値 3 で選ばれず `min_rows=1` で選ばれ、既定 OFF では何も選ばず、入力が空なら前層の答えを残さず空で返す**ことを検査する。

**Run 22b の 3 arm 構成（2 つの効果を束ねるのをやめた）**

- `CLUSTER_MIN_ROWS` を `CUT_PARALLEL` と同じ arm に束ねたままでは、**cut の並列短縮と geometry 順 walk の損失が打ち消し合って、どちらの寄与も測れなかった**（上の 3 arm 表がその物だった）。
- そこで arm を **arm1 = `FNX_ZB_CUT_PARALLEL=1`（参考対照 / 先読み無し）→ arm2 = 8a ノブ無し（判定の基準）→ arm3 = arm2 + `FNX_ZB_CUT_PARALLEL=1` + `FNX_ZB_LOOKAHEAD=1`（判定側）** へ改めた。**`FNX_ZB_CLUSTER_MIN_ROWS` は既定ではどの arm にも渡さず**、`GATEC_S8A_CLUSTER_MIN_ROWS=<N>` を明示した環境だけ arm1 / arm3 の両方へ同じ値で添える（`run_gatec_step1.sh:9453-9457`）。
- 判定は arm2 → arm3 の 1 対 1 のまま（`s8a_cut_shorten` / `s8a_warm_total` / `s8a_lookahead_worth` / `s8a_load_seconds` / `s8a_prompt_ms`）。`s8a_off_quiet` は `LOOKAHEAD` を立てない arm1 / arm2 の next-layer 印字 0 行を見る。arm1 の生値は同じ行の `参考対照` として残す。
- mock へは新たな arm 構成と `wide_warm_parts()` の門の静的検査、変異へは arm の cluster 束ね戻し・picker の呼び口改名など対応する変異を追加した（実測値は §3.13 末尾の回帰欄）。

**この段の検証（2026-12-27 22:56 〜 23:18・`CUDA_VISIBLE_DEVICES=""`・GPU と本番 `8010` 非接触）**

- 前セッション末尾（22:39 〜 22:47）の dry-run / mock / 変異 / Python / Gate A は **ディスク不足で無効**だった（`df -h /run/media/utamaru/SSD-PUTU3C` = 空き 20 KB の 100 %、`logs/tmp/s8a_chain_v19_console.txt` に `No space left on device`。Gate A は 15 fail、Python は `lost sys.stderr` の rc=120、mock は `got=none` 280 件不一致、変異は `cp` 失敗、dry-run は `make_l4a_assets.py rc=1`）。**この節に書いた実測値その物は無傷**（run/ の実ログと arm 記録は消していない）で、消したのは C++ 単体テストが使い捨てる scratch（`logs/tmp/s8a_tests` の 408 ディレクトリと Step 6c / 7a / 7b / 7c の同種の物）だけ。空きは **20 KB → 221 GiB** になり、同じ束 `logs/tmp/s8a_final_chain_v20.sh` を 22:56 に撮り直して以下を揃え直した。
- **Gate A（CPU 単体）**: `logs/tmp/s8a_gateA_cpp.txt` = **`cpp_tests=51 pass=50 fail=1`**（fail は `card_check_test` のみ = GPU 実機前提の環境既存 failで Step 7 基準と同収支）・**ビルド診断 0 行**。`l3_pool_test` は `all cases ok`、`zb_cluster_fill_test` は `0 check(s) failed`（case 8 で 12 check 増）。テストバイナリはソース最終編集（22:40:44）より後にビルドした物を実行した。
- **Gate B（stage 増分ビルド）**: `logs/tmp/s8a_gateB.txt` = `build_rc=0` / `warning: 0 行` / `error: 0 行`、`cuobjdump --dump-resource-usage -arch sm_75` は 7,533 行で基準 `logs/tmp/s3i_res.txt` と **差分 0 行**、シンボル表は **3,542 → 3,542**（増減 0 = 既存 Decode カーネルの REG / STACK / SHARED / LOCAL すべて不変）、ELF arch 構成は sm_75 34 / sm_120 35 / sm_120a 1 のまま。**新しい stage MD5 は `42f4b6aadf80ad7e623da531df9bf42a`**（`build_sm75/src/split/strata-split-2` のみ更新。出荷 `engine/strata-split-2-sm75` は `443db65350dbde071a851c9350f419be` のまま）。ランナー（`run_gatec_step1.sh:555-581` の 14 枝）と変異ハーネス（`s7b_mock_mutation.sh` の 3 箇所）の stage MD5 梯子をこの値へ同期した。
- **ランナー回帰**: `bash -n` は本番ハーネス 3 本（`run_gatec_step1.sh` / `mock/mock_check.sh` / `s7b_mock_mutation.sh`）で RC=0。**全 23 モードの `--dry-run` は rc=0 / WARN 行 0 / FAIL 行 0**（`logs/tmp/s8a_dryrun13.txt` 終端の `S8A_DRYRUN_DONE bad=0`）。**mock は `MOCK: PASS`**（157 関数を実呼び / 未定義変数 0 件 / **判定向き 822 件すべて一致**・`logs/tmp/s8a_mockS.txt`）。**変異は `caught=173 / missed=0 / anchor_problems=0`**（`logs/tmp/s8a_mutR.txt`）。
- mock 側で 1 件直した。`s8a_cluster_min_locked` は「明示した env を arm 起動へ渡しているか」を `"$S8A_CLUSTER_ENV"` という字面探で見ていて、runner の実際の形 `${S8A_CLUSTER_ENV:+$S8A_CLUSTER_ENV}`（`run_gatec_step1.sh:9802` の arm1 と `:9818` の arm3）を掴まえていなかった。**runner 側が正しく mock の token が誤り**だったので、mock を「2 行そろって在ること」の数え検査へ改め、env を arm3 の起動行から外す変異 **(75c) `cluster_env_dropped_from_arm3`** を追加した。
- **Python**: `out/Strata/tools/test_l7*.py` = **Ran 224 tests / OK**（`logs/tmp/s8a_pyl7_v13.txt`）。
- **docs**: `tools/check --only docs` = passed 7 / failed 0 / skipped 0、`tools/check_links.py --anchors` = **154 current pages, all local links resolve**、`tools/pages_build.py --out <dir>` → `logs/tmp/pages_verify.py` = **PAGES VERIFY: PASS**（96 html / internal links 2,925 / **dangling 0**・`logs/tmp/s8a_pages_verify.txt`）。本設計書と変更したソース 4 ファイルの禁止簡体字 6 語は **0 件**。

**この段の実機状態** — 新 3 arm 構成（cluster を arm から外した形）での実機 Run 22b は **未実行**。`CUT_PARALLEL` 単体の `prompt_ms` 収支と、`wide_warm_parts()` 適用後の prewarm 収支は、実機で測り直すまで未確定。本番 `8010` は `GET /health` = 200 で稼働継続中、出荷バイナリと原本 20 leaf は非接触のまま。
---

### 3.14 実機 Gate C run/20261227-234150 の一次実測と、arm3 が prefill で out of memory を出した 1 件（2026-12-27）

**run/20261227-234150（8 走目 / stage `42f4b6aadf80ad7e623da531df9bf42a` / `--step8a-only`）= PASS 72 / WARN 9 / FAIL 1**（`logs/tmp/gatec_step1/summary.txt`）。**速度指標は arm2（8a OFF）→ arm3（8a ON）の 1 対 1 で全項目 OFF を上回った**。残った FAIL は arm3 の native engine が 2 本目の prefill で CUDA の out of memory を出して終了した 1 件だけで、その 1 件を **5 色（WARN / PASS）で緑化していたランナーの甘さ**が同時に見えた。

**3 arm の load trace 横並び（arm 記録と実ログから写した実数）**

| 実測 | arm1 `s8acut`（`CUT_PARALLEL=1`） | arm2 `s8aoff`（8a ノブ無し = 基準） | arm3 `s8apara`（arm2 + `CUT_PARALLEL=1` + `LOOKAHEAD=1`） |
|---|---|---|---|
| boot `l2pf: slot rows prewarmed from the file` | 14,713.2 ms / 48 calls | **11,980.8 ms / 48 calls** | 12,425.3 ms / 48 calls |
| boot `l2pf: slot rows cut and copied` | 5,481.4 ms / 48 calls | 10,060.5 ms / 48 calls | **9,781.3 ms / 48 calls** |
| boot `l2pf: next layer rows prewarmed from the file` | 印字無し（0 行） | 印字無し（0 行） | 0.6 ms / 47 calls |
| `sfnx: loaded in X s` | 54.4 s | 57.8 s | **56.9 s** |
| 長文 1794 token の `prompt_ms` | 21,087.2 ms（参考対照） | 24,044.9 ms | **22,660.3 ms** |
| 3 応答分の `l4fill: prefill` bank 行数 | 512 + 511 + 510 = 1,533 行（3,892.38 MiB） | 512 + 512 + 511 = 1,535 行（3,897.46 MiB） | 512 + 512 + **0** = 1,024 行（2,600.00 MiB） |
| boot 時点 card 2 free / arena | 9.64 GiB / 5.38 GiB | 9.66 GiB / 5.38 GiB | 9.55 GiB / 5.25 GiB |
| auto sizing（streamed / first tier） | 578 MiB ×4 / 1,157 MiB ×2 | 578 MiB ×4 / 1,157 MiB ×2 | **580 MiB ×4 / 1,160 MiB ×2** |
| host RAM 残りの宣言 | 31.1 GiB | 30.9 GiB | 31.7 GiB |
| 起動前 `Cached` / `DROP_CACHES` | 26,073,360 kB / denied | 40,176,488 kB / denied | 41,620,368 kB / denied |

- 出处: `logs/tmp/gatec_step1/run/20261227-234150/s8a/arm_s8a{cut,off,para}.txt`（`PRE_MS` / `CUT_MS` / `NEXT_MS` / `LOADED_S` / `LONG_PROMPT_MS` / `L4FILL_MIB` / `PREBOOT_CACHE_KB` / `DROP_CACHES`）、`s8a{cut,off,para}/strata-tp.log:79`（card 2 の arena と free）、`:130` / `:136` / `:14`（auto sizing と host RAM の宣言）、`:139` / `:172` / `:192`（arm1 の 3 本の `l4fill: prefill`）、arm2 は `:146` / `:175` / `:197`。

**速度収支（判定は arm2 → arm3 の 1 対 1）**

- **`s8a_load_seconds` `57.8 → 56.9 s`（-1.6% / PASS）**、**`s8a_cut_shorten` `10,060.5 → 9,781.3 ms`（-2.8% / PASS）**、**`s8a_prompt_ms` `24,044.9 → 22,660.3 ms`（-5.8% / PASS）**。
- **`s8a_lookahead_async` は next-layer `0.6 ms / 47 calls`** = arm3 自身の prewarm 12,425.3 ms の **0.0%**（上限 25%）。run/20261227-124508 の同期読込 41,637.4 ms（2,827%）へは戻っていない。
- `s8a_warm_total` は `22,041.3 → 22,206.6 ms`（+0.7%）、`s8a_lookahead_worth` は +0.8% で WARN（許容 15% 内）。prewarm の +444.5 ms を cut の -279.2 ms と next-layer 0.6 ms が上回って `prompt_ms` は **-1,384.6 ms**。
- `s8a_off_quiet` は PASS（arm1 / arm2 の next-layer 印字 0 行・calls 0）。生成文は arm3 の長文 1 本が arm2 と 1 バイト一致（sha256 `9489fc930bdd131d…` = `det_s8aparalong.stats`）。arm1 の 2 本目だけが冒頭トークンの near-tie で分岐し、`s8a_repeat_s8acut` / `s8a_answer_cut` は WARN。`Xid 0`（`xid.txt`）、`8010` 自動復旧、`s8a_src_untouched` / `s8a_restore` / `s8a_binaries` / `s8a_time`（475 s）は PASS。
- **§3.10 〜 §3.13 まで続いた「ON が prewarm を食い潰す」後退は、`FNX_ZB_CLUSTER_MIN_ROWS` を arm から外した（既定 OFF を維持した）ことで消えた**。cut の並列短縮と次層の非同期 hint だけが arm に残り、上の 3 判定がそろって OFF を下回った。

**FAIL 1 件（`s8a_status_keys_s8apara`）の正体 = arm3 の native engine が 2 本目の prefill で CUDA の out of memory を出して終了していた**

- `s8apara/strata-tp.log` は 190 行で終わる。`:176` に長文（1794 token / prompt 22,660 ms）の成功、`:186` に `conversation cache: parked 1841 tokens`、`:187` に `l2pf: pass 3 of 66 rows x 1 chunks: 24384 experts to card 2 (192 resident, 24192 streamed 49212 MiB into 580 MiB x4, ring 2)`、**:188** に `l4fill: prefill: 0 row(s) and 0.00 MiB gathered out of .bank128 in 0 ms (0 bank file(s) opened, 0 slice(s)); GGUF answered 1012, refused no entry 1012`、**:189** に `sfnx: failed: prefill: hc read: out of memory`、**:190** に `[strata] 2026-12-27 23:49:55 native ERR prefill: hc read: out of memory`。
- `hc read` は `out/Strata/engine/src/split/src/prefill.cu:716` の `ckc(cudaGetLastError(), "hc read")` で、hc up の GEMM（`:690-696`）と `k_hcb_mixinj`（`:698`）の launch 後に last error を拾う位置。**実際に確保へ失敗した CUDA call はログへ印字されていない**（非同期エラーをここで受け取っているため、失敗した call の名前はこの Run からは確定できない = 要確認）。
- `s8apara/launcher.log` の末尾は `[strata] the engine reported an error: prefill: hc read: out of memory` → `400 invalid request: ...` → `[strata] the engine stopped unexpectedly (process exited; status unavailable)` → `[guard] 自前だけ停止します (SIGTERM): pids = 2232205 2232221`。`journalctl` には arm3 の scope（`run-p2232205-i2216704.scope` / `45.6G memory peak` / `5.4G memory swap peak`）の通常終了記録だけで、**OOM killer の記録は 0 件**（host RAM の ceiling は 56.0 GiB、arm1 の peak も 45 G で同じ水準）。**Linux に kill されたのではなく CUDA 側の確保失敗**だった。
- 3 arm のうち arm3 だけが boot 時点で card 2 の free が 9.55 GiB（arm1 9.64 / arm2 9.66）と 0.09 - 0.11 GiB 狭く、arena も 5.25 GiB（他 2 arm は 5.38 GiB）。auto sizing は streamed slot を 578 → 580 MiB、first tier slot を 1,157 → 1,160 MiB へ膨らませた。**4 ノブは host 側の read / cut / hint だけで確保枠を組み替えない**（`prefill.cu` と `l2_pf.cu` の追加経路に `cudaMalloc` / pinned / stream は 0 行 / Gate B の `cuobjdump` 差分 0 行でも確認済み）ので、枠の差は **arm を起こした瞬間の GPU 側の残量**が原因。ここは判定の前提として下の `s8a_boot_conditions` に残した。

**3 つの疑問への一次回答**

1. **`/v1/l2/status` が `keys_same=1` なのに `enabled=false` / `BANKS=0/0` / `tier_free_mib=0` だった理由** — `l2status_s8apara.json`（23:49:57 = エラーから 2 s 後）は engine の実回答で、中身は `{"enabled": false, "state": "unavailable", "tier_gpu": -1, "tier_free_mib": 0, "banks_total": 0, "mode": ""}`。`out/Strata/engine/src/split/src/l2_banks.cu:1485` が `s.banks.empty()` の場合に `state = "unavailable"` を立てる形そのまま（既定値は `l2_banks.hpp:83`）で、**native engine が落ちたあとモデルを載せ直していないプロセスの状態を答えただけ**。arm1 / arm2 は `43/43` active（`l2status_s8a{cut,off}.json`）で、8a の読みが lease を残した痕跡ではない。
2. **`det_s8aparalong.json` は正常完走（chars=218）なのに `det_s8apara.json` / `det_s8aparab.json` が `chars=1` だった理由** — 前者は `content` が空で `reasoning_content` に 217 字の実文、`finish_reason=length`（`PROMPT_MS=22660.3` / 48 tokens）。後者 2 本は本文そのものが無い。**error document**だった。`det_s8apara.json` = `{"error": {"type": "invalid_request_error", "message": "prefill: hc read: out of memory"}}`（HTTP 400）、`det_s8aparab.json` = `{"error": {"type": "server_error", "message": "the engine stopped unexpectedly (process exited; status unavailable): prefill: hc read: out of memory; the next request restarts it"}}`（HTTP 500 / 2 s 後）。どちらからも本文抽出が改行 1 文字になり、sha256 は `01ba4719c80b6fe911b091a7c05124b64eeece964e09c058ef8f9805daca546b`。stats には `PROMPT_N=None` / `FINISH=None` で、`usage` も無い（= 生成が走っていない）。`max_tokens` の思考打ち切り（実測 chars=217 / 218）とは **`reasoning_content` に実体があるかないか**で完全に分かれる。
3. **`s8a_bank_rows_s8apara` だけ 1,024 行（arm1 1,533 / arm2 1,535 行）で `slice 2048`・`2,600.00 MiB` だった理由** — 3 本目の `l4fill: prefill` 印字（`:188`）が `0 row(s)` / `0 slice(s)` / `0 bank file(s) opened` で、**bank を 1 枚も開かずに GGUF 1,012 行だけを答えた時点で pass が死んでいる**。arm1 の同じ印字は 510 行 / 1,020 slice（`:192`）、arm2 は 511 行 / 1,022 slice（`:197`）。1 本目と 2 本目は 3 arm そろって 512 行 / 1,024 slice / 1,300.00 MiB。**3 pass 合計の 1,024 行は「死んだ pass が埋まらなかった結果」**であり、fill の挙動が変わった跡ではない。

**FAIL を緑していた 5 穴と塞ぎ方（`logs/tmp/gatec_step1/run_gatec_step1.sh`）**

| 穴 | 実測での化け方 | 塞いだ場所 |
|---|---|---|
| 応答が成立しているかを `det_sanity` が無いものとして内容だけ見た | error 応答の chars=1 が「内容は健全だが素数 0 個 = WARN」 | helper `det_answer_state()`（`:1472`）で `OK / EMPTY / ERROR` を 3 値で返し、`det_sanity`（`:1518`）が OK 以外を FAIL に。`ERROR` = error キー / JSON が読めない、`EMPTY` = `content` も `reasoning_content` も空白以外を持たない。**思考だけで `max_tokens` に当たって `content` が空**（chars=217 / 218）は `OK` のまま WARN |
| 空・error 応答同士の sha 一致を 1 バイト一致 PASS と読んだ | `"\n" == "\n"`（sha `01ba4719…`）が `s8a_repeat_s8apara` の PASS | `det_cmp`（`:1238-1239`）、`det_soft_cmp`（`:1266-1267`）、`det_repeat_cmp`（`:1318-1319`）が両側 `OK` を条件に加える（不一致の理由として state を名指す） |
| `banks_total == 0` を「全バンク active（0/0）」と読んだ | `s8a_banks_home_s8apara` = PASS（`BANKS=0/0`） | `s8a_banks_verdict()`（`:9664`）が `banks_total >= 1` を必須条件にし、0 と非数値は必ず FAIL、`banks_active` だけ読めないときは WARN |
| engine の異常印字を 0 行数えた | `sfnx: failed: ... out of memory` と `native ERR` を `s8a_engine_quiet_s8apara` が数えなかった | `S8A_ERR_RE`（`:9652`）へ `failed:` / `out of memory` / `native ERR` / `engine stopped unexpectedly` を追加し、`s8a_err_lines()`（`:9653`）へ抽出を寄せる（読めないログは 0。mock が関数本体だけ抜いて両方向を検査できる形） |
| boot しただけの arm を「完走」と読んだ | `s8a_arm_para` = PASS（応答は error 2 本・プロセスは消滅・`SWAP_END_KB=0`） | `s8a_arm_complete_verdict()`（`:9690`）が 5 材料（応答 3 本の state / arm 終了時点の engine 生存 / 異常印字 0 行 / `l4fill` が 0 行で終えた pass 0 本 / 記録 key の揃い）で FAIL 化。arm 記録へ `ERR_LINES` / `ANSWER_LONG` / `ANSWER_A` / `ANSWER_B` / `ENGINE_ALIVE_END` / `L4FILL_ZERO_ROWS` を積む（`:9811-9821`） |

- 追加で **`s8a_boot_conditions`**（`s8a_boot_conditions_verdict()` / `:9721`、`rec` は `:10038`）を新設し、3 arm の boot 時点の free（tier card / cards min / host 残り）を arm 記録の `BOOT_TIER_FREE_GIB` / `BOOT_VRAM_FREE_MIN_MIB` / `BOOT_HOST_LEFT_GIB` へ積んで比較する。engine の印字から取る（`nvidia-smi` は使わない）。run/20261227-234150 の値（tier 9.64 / 9.66 / 9.55 GiB・cards min 929 / 929 / 929 MiB（3 arm 同一）・host 31.1 / 30.9 / 31.7 GiB）なら arm2 と arm3 の tier 差 0.11 GiB で **WARN** になり、「判定ペアの絶対値が別の枠同士だった」可能性があることをゲージに残す。
- **engine 側は 1 行も変更していない**（stage MD5 は `42f4b6aadf80ad7e623da531df9bf42a` のまま・`cuobjdump --dump-resource-usage -arch sm_75` の基準差分 0 行も不変）。`FNX_ZB_LOOKAHEAD` の仕事は 47 calls で 0.6 ms（1 call 12.8 µs）で、同期コピーも確保も増やしていない。**OOM 自体がノブ起因かどうかは、次の Run で `s8a_boot_conditions` が WARN を出すか、同じ boot 枠で再発するかを見るまで確定できない**（その間は arm3 の応答系判定が必ず FAIL になるようにしてあるので、見逃しは起きない）。

**この段の検証（2026-12-28 01:10 - 01:18・`CUDA_VISIBLE_DEVICES=""`・GPU / 本番 `8010` / 出荷バイナリ非接触）**

- **C++ / CUDA ソースは未変更**なので `build_sm75` も stage も再ビルドしていない（`build_sm75/src/split/strata-split-2` と `logs/tmp/gatec_step1/stage_strata/engine/strata-split-2-sm75` は **`42f4b6aadf80ad7e623da531df9bf42a`** のまま）。Gate B の `cuobjdump --dump-resource-usage -arch sm_75` 基準 `logs/tmp/s3i_res.txt` 差分 0 行・シンボル 3,542 不変、Gate A（51 run 中 50 pass / 1 fail = `card_check_test` のみ）も §3.13 の記録から動いていない。
- `bash -n` は本番ハーネス 3 本（`run_gatec_step1.sh` / `mock/mock_check.sh` / `s7b_mock_mutation.sh`）で **RC=0**（`logs/tmp/s8a_rechain_v17.txt`）。
- **全 23 モードの `--dry-run` は rc=0 / WARN 行 0 / FAIL 行 0**（`logs/tmp/s8a_dryrun16.txt` 終端の `S8A_DRYRUN_DONE bad=0`）。
- **mock は `MOCK: PASS`**（**158 関数を実呼び / 未定義変数 0 件 / 判定向き 834 件すべて一致**・`logs/tmp/s8a_rechain_v17.txt`）。run/20261227-234150 の実 file を fixture に取って判定の向きを固定した（error 応答 2 本 `det_z234150err` / `det_z234150svc` ＝ sha `01ba4719…` が一致する同士の組合せ、思考のみ打ち切りの `det_z234150think`、content も reasoning も空の `det_z234150empty`、素数 20 個完走 2 本）。実呼びの内訳は `det_sanity` 5 本（`sanity_z_{err,svc,empty}` = FAIL / `sanity_z_think` = WARN / `sanity_z_ok` = PASS）、`det_repeat_cmp` 2 本（`repeat_z_empty_equal` = FAIL / `repeat_z_ok_same` = PASS）、engine ログ 3 向き（`s8a_errlines_{death,healthy,absent}` = 2 / 0 / 0）、arm 記録 3 向き（`s8a_arm_complete_{ok,dead,no_record}` = PASS / FAIL / FAIL で、FAIL 文言が応答 state・engine 生存・異常印字 2 行・0 行 pass 1 本をすべて名指すことを `s8a_dead_arm_verdict` で固定）、bank 5 向き（`s8a_banks_{zero,all,part,nostatus,undefined}` = FAIL / PASS / WARN / FAIL / FAIL）、boot 条件 3 向き（`s8a_bootcond_{skew,equal,missing}` = WARN / PASS / FAIL）。**静的検査は 3 本追加で 27 本**（`s8a_empty_answer_state_gate` / `s8a_dead_arm_fail_closed` / `s8a_boot_conditions_recorded`）。
- **変異は `MUT: PASS`（`caught=182 / missed=0 / anchor_problems=0`・`logs/tmp/s8a_mut_v17.txt`）**。新規 9 本は state 門の無効化 3 本（`sanity_state_door_never_fires` / `sanity_state_call_dropped` / `repeat_cmp_state_gate_dropped`）、engine 異常行の正規表現から `failed:` / `out of memory` / `native ERR` を落とす変異（`engine_err_regex_loosened` / 2 箇所まとめて）、`banks_total 0` を通す変異（`banks_zero_passes`）、arm3 の完走門を boot 判定へ戻す変異（`arm_complete_door_arm3_dropped`）、arm 記録 key の改名 2 本（`arm_record_answer_key_dropped` / `boot_tier_free_key_dropped`）、boot 条件ゲージの改名（`boot_conditions_gauge_dropped`）。
- **Python**: `out/Strata/tools/test_l7*.py` = **Ran 224 tests / OK**（`logs/tmp/s8a_pyl7_v15.txt`）。
- **docs / links / Pages**: `tools/check --only docs` = passed 7 / failed 0 / skipped 0、`tools/check_links.py --anchors` = **154 current pages, all local links resolve**、`tools/pages_build.py --out logs/tmp/pages_preview_s8a26` → `logs/tmp/pages_verify.py` = **PAGES VERIFY: PASS**（96 html / internal links 2,925 / **dangling 0**・`logs/tmp/s8a_docs_v19.txt` / `s8a_links_v19.txt` / `s8a_pages_verify_v19.txt`）。
- **禁止簡体字 6 語**は本設計書で **0 件**、変更したハーネス 3 本（`run_gatec_step1.sh` / `mock_check.sh` / `s7b_mock_mutation.sh`）でも **0 件**（`logs/tmp/s8a_words_v17.txt`）。6 語の生字は本節に列挙しない（本文に書くと自己参照で測れなくなるため）。設計書側に残っていた不自然な動詞表記 4 箇所（§3.10・§6.1・§6.3・§9.2）は「走らない」「出さない」「通らない」へ整えた（事実・数値は不変）。
- **保護確認**（`logs/tmp/s8a_protect_v18.txt`）: 出荷 `443db65350dbde071a851c9350f419be` / stage `42f4b6aadf80ad7e623da531df9bf42a` / `bank_split` `bae5921f52bc1ec0ac1996f27fcdd5a1` / `l7_adopt` `9450b69a238585170eb657a37cf4996f` の 4 本不変、`engine/draft_vocab_en.bin` 162,100 B（md5 `f674c9341b56f3f8c495f67daac6fd7c`）不変、本番 `GET /health` = **200**、`xmoe_rw`（`2e852d3`）は clean、原本 20 leaf（ComfyUI 9 + GGUF 11）は Step 7 基準 `logs/tmp/s7f_now_{organ,gguf}.txt` と **diff 0 行**、`out/Strata` の untracked は `engine/strata-split-2-sm75.bak_pre_*` 6 件だけで `git add` していない。

**この段の実機状態** — arm3 の out of memory が「boot 時点の GPU 残量の狭さ」由来か「`FNX_ZB_LOOKAHEAD`」由来かは、**`s8a_boot_conditions` を立てた次の Run 22b で切り分ける**（arm2 / arm3 の tier free 差が WARN に立たず、arm3 の応答 3 本がすべて `OK` なら、上の速度収支は 8a ON の実益として確定できる）。**この切り分けは run/20261228-012514 で完了し、`FNX_ZB_LOOKAHEAD` ではなく boot 時点の VRAM 枠の一時的な狭まりと決着した（§3.15）**。本番 `8010` は `GET /health` = 200 で稼働継続中、出荷バイナリ・原本 20 leaf・`xmoe_rw` は非接触のまま。`push` / PR / `--amend` / `rebase` は未実施。

---

### 3.15 実機 Gate C run/20261228-012514 の一次実測と Step 8a クローズ（2026-12-28）

**run/20261228-012514（9 走目 / stage `42f4b6aadf80ad7e623da531df9bf42a` / `--step8a-only`）= PASS 76 / WARN 7 / FAIL 0**（`logs/tmp/gatec_step1/summary.txt:112`・所要 554 s / 上限 2,700 s）。**Run 22a（4 ノブ既定 OFF のソース照合 + CPU 単体 5 本 + Gate B の sm_75 収支照合）と Run 22b（stage を 3 回おこす同一条件対照）の両方が通り、Step 8a の Gate C は FAIL 0 で終わった**。WARN 7 件は `det_sanity_s8a{cut,off,para}long` 3 本（`max_tokens=256` の正常な途中切れ）と `s8a_repeat_s8acut` / `s8a_repeat_s8aoff` / `s8a_answer_cut` / `s8a_answer_para`（greedy の冒頭トークン near-tie）で、内容の破綻は 0 件。

**3 arm の boot 時 load trace と長文 1 本（arm 記録・実ログ・`/v1/l2/status` から写した実数。強調は arm2 = 8a OFF を越えた arm3 の値で、arm1 は先読み無しの参考対照）**

| 実測 | arm1 `s8acut`（`CUT_PARALLEL=1` / 参考対照） | arm2 `s8aoff`（8a ノブ無し = 判定の基準） | arm3 `s8apara`（arm2 + `CUT_PARALLEL=1` + `LOOKAHEAD=1`） |
|---|---|---|---|
| `l2pf: slot rows prewarmed from the file` | 13,721.1 ms / 48 calls / 48.82 GiB | 13,031.0 ms / 48 calls / 48.82 GiB | **12,385.4 ms / 48 calls / 48.82 GiB** |
| `l2pf: slot rows cut and copied` | 8,665.5 ms / 48 calls | 11,326.0 ms / 48 calls | **9,506.8 ms / 48 calls** |
| `l2pf: next layer rows prewarmed from the file` | 印字無し（0 行） | 印字無し（0 行） | 0.6 ms / 47 calls |
| prewarm の実効（48.82 GiB を割った値） | 3.56 GiB/s | 3.75 GiB/s | **3.94 GiB/s** |
| `sfnx: loaded in X s` | 56.2 s | 62.0 s | **56.7 s** |
| 長文 1794 token の `prompt_ms` | 20,773.4 ms | 24,689.4 ms | **23,038.1 ms** |
| prefill 3 本の `l4fill: prefill` 行数（512 + 512 + 511 等）/ slice / 集めた MiB | 1,535 行 / 3,070 / 3,897.46 | 1,534 行 / 3,068 / 3,894.92 | 1,535 行 / 3,070 / 3,897.46 |
| 1 発 pread の合計（`s8a_bank_rows_*`） | 95,532 ms | 112,153 ms | 100,858 ms |
| `/v1/l2/status` の banks / `tier_free_mib` | 45/45 / 1,994 | 46/46 / 1,803 | 46/46 / 1,731 |
| boot 時点 free（tier / cards min / host） | 9.94 GiB / 929 MiB / 31.0 GiB | 10.02 GiB / 929 MiB / 31.5 GiB | 10.00 GiB / 929 MiB / 32.0 GiB |
| 起動前 `Cached` / `DROP_CACHES` | 26,152,668 kB / denied | 40,086,080 kB / denied | 38,524,520 kB / denied |
| 応答 3 本の state・`ERR_LINES`・`L4FILL_ZERO_ROWS` | OK / OK / OK・0・0 | OK / OK / OK・0・0 | OK / OK / OK・0・0 |

- 出处: `logs/tmp/gatec_step1/run/20261228-012514/s8a/arm_s8a{cut,off,para}.txt`、`s8acut/strata-tp.log:154-156`、`s8aoff/strata-tp.log:155-157`、`s8apara/strata-tp.log:161-163`（boot の 3 counter と `loaded in`）、`run/20261228-012514/l2status_s8a{cut,off,para}.json`、`logs/tmp/gatec_step1/summary.txt:48` 〜 `:103`（`s8a_bank_rows_*` の pread 実測）。

**判定の実測（arm2 = 8a OFF → arm3 = 8a ON の 1 対 1）**

- **`s8a_cut_shorten` `11,326.0 → 9,506.8 ms`（-16.1% / PASS）**。cut 並列だけを立てた arm1 は 8,665.5 ms で、短縮の主役が cut 並列であることは同じ Run の 2 本の arm から確認できた（arm1 は先読みを含まない別変形なので絶対値を arm をまたいで判定しない）。
- **`s8a_warm_total` `24,357.0 → 21,892.2 ms`（-10.1% / PASS）**、**`s8a_lookahead_worth` `24,357.0 → 21,892.8 ms`（-10.1% / PASS）**。内訳は prewarm **-645.6 ms**・cut **-1,819.2 ms**・next-layer **+0.6 ms** の合計 **-2,464.2 ms** で、次層 hint を足した arm3 が prewarm でも cut でも基準を下回った。§3.10 〜 §3.13 まで続いた prewarm 後退は完全に消えている。
- **`s8a_lookahead_async` は next-layer `0.6 ms / 47 calls`** = arm3 自身の prewarm 12,385.4 ms の **0.0%**（上限 25%）。run/20261227-124508 の同期読込 41,637.4 ms（2,827%）へは戻っていない。
- **`s8a_load_seconds` `62.0 → 56.7 s`（-8.5% / PASS）**、**`s8a_prompt_ms` `24,689.4 → 23,038.1 ms`（-6.7% / PASS）**（参考対照 arm1 = 56.2 s / 20,773.4 ms）。
- **`s8a_off_quiet` PASS**（arm1 / arm2 の next-layer 印字 0 行・calls 0）、**`s8a_status_keys_s8a{cut,off,para}` PASS**（キー集合・`bank_mib` / `tier_gpu` / `l2_pf` 一致 / `core_diff=-` / `BANKS_BASE=47` に対して 45/45・46/46・46/46）、**`s8a_banks_home_*` PASS**（全バンク active = 8a の読みは lease を残さない）、`s8a_streams_*` / `s8a_bank_rows_*` / `s8a_src_untouched` / `s8a_restore`（`.bank128` 65 枚・`.idx` 66 枚のまま）/ `s8a_binaries` / `s8a_time` PASS。終端で `Xid 0`（`run/20261228-012514/xid.txt`）と `8010` 自動復旧（`GET /health` = 200 @ 95 s / `run/20261228-012514/prod_restore.log`）。

**§3.14 の out of memory は boot 枠の一時狭まり（`s8a_boot_conditions` が切り分け）**

- **`s8a_boot_conditions` は PASS**で、判定ペア arm2 → arm3 の boot 時点 free は **tier 差 0.02 GiB / cards min 差 0 MiB / host 差 0.5 GiB**（3 arm で `9.94 / 10.02 / 10.00 GiB`・`929 / 929 / 929 MiB`・`31.0 / 31.5 / 32.0 GiB`）。run/20261227-234150 の arm3 は boot 時点の card 2 free が 9.55 GiB で auto sizing が 578 MiB ×4 を 580 へ膨らませ、その枠で 2 本目の prefill が `prefill: hc read: out of memory` を出した。同じ stage・同じ台帳・同じプロンプトで枠が揃った今回は 3 arm すべて応答 3 本 `OK`・`ERR_LINES=0`・`L4FILL_ZERO_ROWS=0` なので、**OOM は `FNX_ZB_LOOKAHEAD=1` の仕事量ではなく boot 時点の VRAM 残量の一時的な狭まり**と実機で決着した。失敗した CUDA call の API 名は今回もログへ印字されない（`prefill.cu:716` は `cudaGetLastError()` の門で、実際に失敗した call の名前は印字されていない / §3.14 の要確認は残る）。
- 生成文は arm3 の greedy 2 本が 1 バイト一致（`89820370d032d660…` = `s8a_repeat_s8apara` PASS）で、arm2 の 2 本目（`det_s8aoffb`）とも一致した。長文 1 本は arm1 / arm3（8a ON 同士）が `9489fc930bdd131d…` で一致し、arm2 だけ `3d6ed3868f4b4c13…`（共通前頭 30 / 163 文字）。**arm2（8a OFF）の長文 sha 自体が run/20261227-234150 では `9489fc930bdd131d…`** だったため、この分岐は 8a のノブではなく長文（`finish=length` / `reasoning_content` 163 〜 218 字）側の run 間 near-tie。`s8a_answer_cut` / `s8a_answer_para` は `det_sanity` と同じ門を通った分岐なので WARN に留めている。

**Step 8a の到達点（確定）**

- `FNX_ZB_CUT_PARALLEL=1` + `FNX_ZB_LOOKAHEAD=1`（2 つとも既定 OFF）で、**boot の cut -16.1% / prewarm + cut 合計 -10.1% / `loaded in` -8.5% / 長文 `prompt_ms` -6.7%** を同一条件コールドの 1 対 1 で実測した。prewarm の実効は OFF 3.75 GiB/s → ON 3.94 GiB/s で、§9.2 に置いていた「OFF の床（3.58 GiB/s）へ戻るかどうか」は上回って解消した。
- `FNX_ZB_CLUSTER_MIN_ROWS` は wide 読みが 5/4 門を 1 度も通らないため既定 OFF のまま範囲外（§3.13）、`FNX_ZB_BANK_COOL` は押し出し競合では無く逆効果（+12.2%）で決着済み（§3.7）。4 ノブすべて既定 OFF、Gate B は `res_lines=7533` の `raw_diff_lines=0`・`sym_records` 3,542 → 3,542・`existing_symbol_changed_or_gone=0`・`added_symbol_records=0`・ビルド警告 0 行（`logs/tmp/s8a_gateB.txt:1-11`）。新規カーネル 0・新規 pinned 0・新規 mlock 0・新規 CUDA stream / event 0。
- **Step 8a はここでクローズ**。次は Step 8b-1（§4.8.2）で、本番 `8010` への昇格（§5.2）は 8b の実測と合わせて判断する。

---

## 4. Step 8b：任意ドナーの「振る舞い」を母艦の表現空間へ機能蒸留し、デコードと並走して段階的に効かせる

正式形は §4.8 のライブ蒸留ライフサイクル（任意の母艦 × 任意のドナーで不変）で、§4.2 〜 §4.7 はその第 1 段を検証する concrete な手順として DeepSeek-V4.1-Flash を教師・Qwen3.8 を母艦にした検体話になっている。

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
- 層の選び方は専門用語ではなく **heat 統計の上位 / 下位から**決める（コード生成プロンプトで fire 率が上がる層と、常時会話で低い層の交差）。`expert-routes.bin` の heat を根拠にする（`l2_naturalize.hpp:15-16` が参照しているファイル）。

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

### 4.8 完全汎用のライブ蒸留ライフサイクル（Step 8b の正式形 / 2026-12-27）

§4.4 の案 A は「1 回蒸留して載せる」実験として書いたが、Step 8b の正式な形は下のライフサイクルにする。**母艦もドナーも検体名にすぎず、仕組みの側は任意の母艦 × 任意のドナーで不変**で、モデル名・モダリティ名・構成名の分岐は 1 つも足さない（境界は §1.3 と同じ）。§4.2 の実測（$d_{model}$ 2,560 vs 5,120、$d_{ff}$ 640 vs 2,304、専門家 512 vs 384、語彙 SHA 不一致）は「重みの直挿しが通用しない」ことの一次根拠であり、検体が替わっても残るのは**次元・語彙・層数の違いをブリッジで吸収する**という形だけである。

```mermaid
flowchart LR
  BOOT["ゼロブート（Dense 核・attention・router のみ L1 常駐）"] -->|"需要駆動で流入 / 冷えた行は書き戻しゼロ自動置換"| TIERS["L1〜L5（128 MiB 仮想バンク）"]
  TIERS -->|"L3 → L2 → L1 へ昇格した中核席を heat から検知"| FORK["フォーク生成（alpha = 0 = 恒等開始）\n母艦原本は read-only"]
  DONOR["任意のドナーモデル"] -->|"L5 HDD → L4 NVMe を応答を止めず非同期ステージング"| BORROW["L2 一時借用（promote mode=empty / L2DEMOTE）"]
  BORROW -->|"重みではなく教師信号だけ"| TAPS["応答テキストと h_pre / h_post タップ"]
  TAPS --> FIT["フォーク側だけ機能蒸留（held-out で採点）"]
  FORK --> FIT
  FIT --> GATE{"品質ゲート（held-out / 一般会話非劣化 / 発散）"}
  GATE -->|"通った分だけ"| CRY[".bank128 結晶（@mf<mother16> 刻印）"]
  GATE -->|"通らなかった分は 1 バイトも効かない"| KEEP["母艦の答えたまま"]
  CRY -->|"POST /v1/l4/catalog/reload（4 ms / allow-list スコープ）"| TIERS
```

#### 4.8.1 4 段の形と既存部品（行番号付き）

| 段 | やること | 既存部品 | 新規に足すもの |
|---|---|---|---|
| **1. ゼロブート起点** | 母艦は Dense 核・attention・router だけを L1 に常駐させて起こし、エキスパートは需要駆動で L1〜L5（128 MiB バンク）へ流入させる。冷えた行は L3 / L4 から**書き戻しゼロで自動置換**するので、「母艦エキスパートを 1 個ずつ退役」も固定配置も存在しない | `engine/src/split/src/zero_boot.hpp:1-16`（空席起動）、`l3_pool.hpp:1-24`（解冷 pool・書き戻しゼロ）、`tier_catalog.hpp:106` の route 表と `l4_catalog.hpp` の archive 門（hot path は platter を読まない） | なし（充填の速度だけ Step 8a §3.2 で上げる） |
| **2. L1 昇格トリガによる自動フォーク** | 回答は**まず母艦側（L1〜L4）で止めず即答を継続**する。継続トークンで熱くなり L3 → L2 → L1 へ昇格した母艦エキスパート（= 現在の文脈の中核席）を heat 統計から自動検知し、**母艦原本は read-only のまま**、その席へフォーク（`alpha = 0` の恒等開始）を 1 本生やす | 昇格・退避の実体は `l2_pf.cu` の `L2DEMOTE` / `L2PROMOTE` と victim scan（`zero_boot.hpp:99-101` は空席を最優先、次が heat 最低）。heat の読み口は `terminal/serve/server.py:10031`（`/api/expert-heat`）と `terminal/serve/expert_heat.py`。`alpha = 0` の恒等は `xmoe_rw/src/xmoe_rw/cold_clone_rw.py:7-13` | フォーク台帳（母艦行の指紋 → fork 席 → `alpha` の対応）。**母艦 GGUF への書込は 0 バイト** |
| **3. L2 一時借用によるドナー教師採取とオンライン蒸留** | 異種ドナーは座標系・次元・語彙が違うので**重みを挿さない**。①需要の無い行は L5（HDD）→ L4（NVMe）へ**トークンを止めずに**非同期で運ぶ、②`promote(mode="empty")` で空席だけを作り `L2DEMOTE` で冷えた行を退かして L2 を一時借用し、**教師信号（応答と活性タップ）だけ**を採取、③Step 7 のブリッジ（重みの形の変換）と `xmoe_rw` 型の `h_pre` / `h_post` タップ（機能）で**フォーク側だけ**を蒸留する | 非同期ステージングは `l4_stage.hpp:1-26`（拒否をイベントに、worker が tokens を答えながら platter からコピー。`FNX_L5_STAGE_MIN` 既定 3 回）。空席借用は `l2_bank_pick.hpp:315`（`promote(mode="empty")` が arena を返す）と `l2_banks.cu:2396`、`terminal/serve/images.py:2180`（"empty" は枠だけ返す）。タップの語彙正規化は `cold_clone_rw.py:22-27`、採点は `xmoe_rw/src/xmoe_rw/jit_synthesis.py:1203-1211` と `distill_bench_methods.py:1-36` | 採取ジョブの予算と idle 窓の約束（§4.4 の 1 と同じオフライン前提。hot path 側の新規確保・新規 CUDA stream は 0） |
| **4. デコード並走での段階的反映** | 品質ゲートを通ったフォークだけを `@mf<mother16>` 刻印の `.bank128` へ結晶化し、**4 ms の無停止 `republish`** で段階的に有効化する。通らなかったフォークは母艦の答えたまま = 1 バイトも効かない | 出口は Step 7 と同じ `tools/l7_distill.py` → `bank_split` → `l7_adopt` → `.lock`。座席名 `<base>-<node16>@mf<mother16>` と母艦刻印の規則は `tier_catalog.hpp:707-718`。reload の台帳差替は `l4_reload.hpp:15` / `:87` / `:126` と `l4_catalog.hpp:661`（`FNX_L4_CATALOG_RELOAD_ALLOW_LIST`） | ゲート合否を台帳へ反映する switch 1 本（既定 OFF） |

**品質ゲート（通らなければ効かせない）**: ①held-out のコード生成セットで `delta_cos` が有意に上がる（`distill_bench_methods.py:1-36` と同じ採点関数）、②一般会話の golden 生成が 1 バイト一致、または許容内の greedy near-tie（Step 7c の `s7c_answer_vs_before` と同じ形。near-tie は §3.8 の sha 揺れ実測を上限に使う）、③発散（文字化け・`finish=length`・素数列挙型 sanity の失敗）が出たら `republish` で allow-list を外した台帳へ戻す。**ロールバックは 1 回の 4 ms reload**なので、常時稼働のまま試せる。

#### 4.8.2 実装フェーズ（8b-1 → 8b-2 → 8b-3）

| フェーズ | 範囲 | 触る層 | Gate |
|---|---|---|---|
| **8b-1（オフライン・非同期）** | ①heat 上位席（= L1 まで昇格した中核席）の検知、②ドナーの教師採取（オフライン / hot path 非接触）、③`alpha = 0` フォークの機能蒸留、④`.bank128` 結晶化と評価ゲート（§4.7 のコード生成ベンチ + 一般会話非劣化）まで。**有効化は人間が 1 回 `republish` を撃つ** | Python（`out/Strata/tools/l7_*.py` と新規の採取・適合スクリプト）と `bank_split` / `l7_adopt` の既存 CLI。**C++ / CUDA は 0 行** | Gate A（CPU 単体）・Gate B（`cuobjdump --dump-resource-usage -arch sm_75` 差分 0 行 = C++ 非接触の一次証拠）・Gate C のオフライン段（結晶 0 枚 → 評価 → 手動 reload） |
| **8b-2（在線・自動）** | フォーク生成と有効化を**デコードと並走**させる。①昇格イベントを受けてフォークを組み、②採取と蒸留を推論の合間（idle 窓）で回し、③ゲート通過分だけを `FNX_L4_CATALOG_RELOAD_ALLOW_LIST=1` の **4 ms 無停止 `republish`** で自動編入、④`max_tier=L2`（判断点 3 で確定）なので L1 の席を侵食しない | Python + 既存の reload 口。engine 側へ switch を足す場合は**opt-in・既定 OFF・新規 device 資源 0**（Step 8a と同じ規律） | Gate C（§6.3 の Run 23a / 23b）で自動編入後の生成一致・`tier_free_mib`・`Xid 0`・原本非改変 |
| **8b-3（本番）** | 8b-2 で回ったループを本番 `8010` のカタログへ移植し、§5 の手順で昇格と即時ロールバックを行う | 設定と台帳のみ（バイナリ差し替えは §5.3 の差分 0 行を根拠に separate に判断） | §5.2 の手順 + §6.3 |

#### 4.8.3 8b の最小判断点（4 点・2026-12-28 に推奨案で確定）

1. **フォーク生成のトリガ**: heat 上位 N 席（`/api/expert-heat` の上位）で定期的に組むか、**実際に L3 → L2 → L1 へ昇格した行だけ**をイベントで拾うか。**推奨は昇格イベント**（現在の中核席だけを候補にし、一般会話でしか fire しない席をフォーク台帳へ入れない）。
2. **ドナー実行の場所**: 8b-1 は**別プロセス / 別 GPU のオフライン採取**、8b-2 で L2 一時借用（同一エンジン内）へ寄せられるかを測る。**推奨は 8b-1 の時点はオフライン**（hot path 規律と §1.3 の非スコープに触れない。借用は 8b-2 の Gate C で実測してから判断する）。
3. **有効化の単位**: フォーク 1 席ごとに `republish` するか、まとめて 1 台帳へ括って 1 回で反映するか。**推奨は 1 台帳にまとめて 1 回の reload**（Step 7c の 4 台帳一括 `republish` / `refused 0` の実測形状をそのまま使える。席数が増えると reload あたりの台帳数が増え、`refused_ledgers` の検出も楽になる）。
4. **コード生成専用か常時編入か**: 判断点 4 で確定した `FNX_L4_CATALOG_RELOAD_ALLOW_LIST=1` の**台帳スコープ切替**（通常カタログ ↔ コード生成カタログの 4 ms 差替）を維持するか、1 台帳へ常時編入するか。**推奨はスコープ切替**（一般会話の生成を 1 バイトも変えないまま検証でき、発散時のロールバックが「もう 1 回 reload」で済む）。

**4 点とも推奨案で確定した（2026-12-28）**。8b-1 の実装はそのままその確定に沿っている。

| 点 | 確定案 | 8b-1 での実装（`out/Strata/tools/`） | 8b-2 で残るもの |
|---|---|---|---|
| 1. フォーク生成のトリガ | 昇格イベント（現在の中核席だけを候補にする） | `l8_heat.py` が `/api/expert-heat` の**単一スナップショット**または**before / after 差分**（コード設問の前後）から上位 K 席（既定 8）を選ぶ。heat が順位しか運ばないため、8b-1 の時点は「昇格した席」を同等の条件で拾う形（`l8_heat.py:8-13`） | 昇格の瞬間を発表する engine 側の口（§4.9.3 の 4 番） |
| 2. ドナー実行の場所 | 8b-1 はオフライン採取（hot path 非接触） | `l8_teacher.py` は OpenAI 互換 HTTP を叩くか、JSONL キャッシュを読む。ドナー重み・次元・語彙には一切依存せず、`--dry-run` は `urlopen` を呼ばない | L2 一時借用（`L2 demote` / `promote(mode="empty")`）で同一エンジン内に教師を寝かせる段 |
| 3. 有効化の単位 | 1 台帳にまとめて 1 回の reload | `l8_gate.py` が `catalog_coding.list` を 1 本の `:` 区切りへ括り、`republish_coding.txt` へ 1 命令で書く（`l8_contract.republish_command` は `-d` を `shlex.quote` する） | 自動発火（ゲート通過時に engine へ 1 回 POST。8b-1 は絶対に発火しない） |
| 4. コード生成専用か常時編入か | 台帳スコープ切替 | ゲートが **`catalog_normal.list`（boot list の写し）と `catalog_coding.list`（boot list + 新席）の 2 本**を書き、戻し側は `republish_normal.txt` をもう 1 回撃つだけ | 切替の自動運用（コード生成セッションでのみ coding 目録へ寄る） |

### 4.9 Step 8b-1 実装（2026-12-28・C++ / CUDA 0 行で結んだオフライン段）

**先に結論。** 8b-1 の 4 段は `out/Strata/tools/` の Python 5 本 + 設問 JSONL 2 本 + CPU 単体 5 本（**145 本**）で結んだ。**C++ / CUDA は 0 行**で、stage は `42f4b6aadf80ad7e623da531df9bf42a` のまま、`bank_split` `bae5921f52bc1ec0ac1996f27fcdd5a1` と `l7_adopt` `9450b69a238585170eb657a37cf4996f` をそのまま呼ぶ。結晶は tier 自身の writer が切った 128 MiB バンクを読み直して行 CRC まで照合済み。**実母艦 × 実ドナーのパイロット実行は未実施**（§9.2 の 7）。実母艦が 2 shard であること、本番 `8010` の `/api/expert-heat` が 404 であること、その代わりに route 計数で熱を読む Run 23（`--step8b1-only`）を結んだことは §4.9.6 に残す。

**Qwen / DeepSeek は検証検体で、工具はモデル名を持たない。** 4 段が見るのは `/api/expert-heat` の答え・母艦 GGUF 1 本・教師のテキスト応答だけなので、任意の母艦 × 任意のドナーで同じ形のまま動く（§4.8 のライフサイクルどおり）。

#### 4.9.1 4 段の工具（file / 仕事 / 拒否の形）

| 役割 | 実装（行数） | 仕事 | fail-closed |
|---|---|---|---|
| 契約 | `tools/l8_contract.py`（598 行） | tier が bank へ刻む CRC-64/XZ（`engine/src/split/src/bank128.hpp:124-155`。反射多項式 `0xC96C5795D7870F42` + all-ones 初期化 + all-ones 最終 xor。`crc64_xz(b"123456789")` は公開値 `995dc9bbdf1939fa` を答える）、`/api/expert-heat` 読み（`parse_heat:150`）、帰化 1 行の白名单（`graduates_line:298` / `check_graduates:320`）、plan と ledger の語彙（`check_plan:400` / `check_ledger:442`）、`${NAME}` 解決（`expand_knob:116`）、`republish` 1 命令（`republish_command:577`）、文字化けと素数列挙（`text_health:509` / `first_primes:522`） | 標準ライブラリだけ。ファイルも socket も開かず、未知 key・knob 形違い・schema 移動は理由文付きで拒否 |
| Stage 1 | `tools/l8_heat.py`（295 行） | `/api/expert-heat` の単一スナップショット（`fetch_heat:52`）か、コード設問の before / after 差分（`pick:91`）から上位 K 席（既定 `DEFAULT_TOP_K = 8`、`:48`）を決定的に選び、母艦の portrait で 1 席の推定サイズを添える | 応答なし・404・schema 逸脱・ranked 席数が K 未満。heat が順位しか運ばないため resident を名乗らない |
| Stage 2 | `tools/l8_teacher.py`（454 行） | `collect` / `grade`。OpenAI 互換 HTTP（`ask:246`）か JSONL キャッシュ（`load_cache:277`）。コード設問は解答から fenced block を抜き（`extract_python:117`）、`python3 -I` + `TemporaryDirectory` の sandbox で設問自带の `check(ns)` を走らせる（`run_python_sandbox:160`、`SANDBOX_TIMEOUT_S = 20`、`:47`）。設問が自带する `max_tokens` を優先する（`:335`） | `--dry-run` は `urlopen` 0 回。空応答・解答なし・sandbox 失敗は grade に載る。ドナーの重み・次元・語彙に依存しない（text in / text out） |
| Stage 3 | `tools/l8_fork.py`（875 行） | `alpha = 0` の恒等フォーク（`blend_block:318`）→ staging GGUF 1 本（`staging_tensors:340`。母艦が 2 shard でも `resolve_mother_shards:87` が兄弟葉を全部集め、`MotherSet:116` / `read_at:164` が shard 単位に読む）→ `bank_split split` / `verify` / `anchors` の実呼び（`crystallize_one:579`、コマンド列は `:615-616`）→ `.bank128` + `.idx` を読み直して行 CRC を再計算（`cut_report:690`）→ 帰化 ledger（`graduates_text:743`）→ `l7_adopt` 判定（`grade_seat:784`） | 母艦原本は read-only（`l8_contract.py:468 snapshot_paths()` / `:482` が実行前後の dev・inode・size・mtime_ns を**解決した全 shard** へ突き合わせる）。CRC の動いた行と `l7_adopt` の非 0 で rc 1。`--alpha` が 0 を越えるのに `--prior` が無いと拒否（`:513`） |
| Stage 4 | `tools/l8_gate.py`（370 行） | ① 全 bank を実読して全行 CRC を再計算し `.idx` と座標行へ照合（`verify_bytes:117`）、② コード pass@1 の非劣化 + floor と一般会話健全（`decide:197`）、③ 白名单と `check_inputs.py` の実走（`run_check_inputs:181`）。**通過したときだけ** `catalog_normal.list` / `catalog_coding.list` と `republish_normal.txt` / `republish_coding.txt` を出す（`stage_catalogs:233`） | 未答 1 本でも、pass@1 低下・floor 未満・broken 増加・CRC 不一致・`check_inputs` の拒否でも台帳を出さない。`applied:false`（`:360`）で、8b-1 は絶対に自分で reload を撃たない |

設問 asset は 2 本で、どちらもモデル名を持たない。`tools/l8_bench_coding.jsonl` は 14 問（`kind=coding`、各設問が `check(ns)` を自带するので採点は「assert が通る」であって「文章がもっともらしい」ではない）、`tools/l8_bench_general.jsonl` は 6 問（`kind=general`、Gate C の sanity と同じ素数列挙と、文字化けだけ見る短文）。

#### 4.9.2 一次確認した既存契約（出处の行番号付き）

| 契約 | 出处 | 8b-1 の従い方 |
|---|---|---|
| `/api/expert-heat` の形 | `terminal/serve/expert_heat.py:43-68`（profile 未設定は 404、大きすぎ・読めない・不正は 200 + `error`）、route は `terminal/serve/server.py:10031-10037`。file は順位のみ（`expert_heat.py:5-7`） | heat は候補選定にだけ使う。resident も昇格も名乗らない |
| `reload` の body | `server.py:10293-10305`（`manifests` は `:` 区切り、空白は 400、null は起動時の列表へ戻る）、拒否 400 と失敗 503 は `:10315-10322` | `reload_request` が同じ校验を作り、`republish_command` は `-d` を `shlex.quote` する（paste で `-d {manifests: a:b}` に化けない） |
| 別の列表を許す switch | `engine/src/split/src/l4_catalog.hpp:656-663`（`FNX_L4_CATALOG_RELOAD_ALLOW_LIST`）、off なら `engine/src/split/src/l4_reload.hpp:124-131` が起動時と要求の両列表を引用して拒否 | 目録を normal / coding の 2 本にして、撃つのは人 1 回（判断点 4 の実装そのもの） |
| 1 回の cut は行を飛ばせない | `engine/src/split/src/bank_split.hpp:294-298` | 連続行ラン 1 本 = 1 バンクセット（`l8_fork.py:218-239`）。heat の席は flat row 空間で隣り合わない（`l8_contract.py:273-276`）ので、セット数は席数より少なくなる |
| `source.path_knob` は完全に `${NAME}` | `bank_split.hpp:418-421`、形は `engine/src/split/src/bank128.hpp:516-525`、未設定・空は拒否 `:527-541` | staging GGUF 1 本を全セットで共有し、既定ノブは `${ZB128_L8_STAGING}` / `${ZB128_L8_OUT}` / `${ZB128_HDD}`。plan と ledger が名を挙げるノブは実行シェルで export 必須（`l8_fork.py:53` の `require_exported`） |
| `payload_class = FREE` 拒否 | `bank_split.hpp:410-413` | tenant は `COLD_STREAM`（`l8_fork.py:807` の既定） |
| plan の `row_base` | `bank_split.hpp:1265-1270`（省略 = 0）で、`logs/tmp/gatec_step1/check_inputs.py:32-33` の `PLAN_KEYS` にその key が無い | 書かない。`first_row` は layer × 専門家数からの絶対行番号で数える |
| 帰化 1 行の語彙 | `engine/src/split/src/l2_naturalize.hpp:131-171`（既知 key 以外は `:166-170` で拒否）、`layer=` / `expert=` 必須は `:173-176`、`row=` は asset 内の行だと書くのは `:74-77` | `graduates_text` は `layer= expert= row= gen= crc64= organ= bank= tag=GGUF_ROW`。`quant=` は置かない（cut した行に自分の quant 名が無い） |
| 1 行の並びは gate → up → down | `tools/l7_distill.py:703-714`（expert 軸末尾で読む）と `engine/src/split/src/delta_fold.hpp:266-268`（wide row は gate → up → down、seed 0） | `l8_fork.py:50` の `TENSOR_WHICH` が同じ並び。照合は `.idx` の offset から読み直す |
| 席名 `<base>-<node 16 hex>@mf<mother 16 hex>` | `tools/l7_hints.py:1255-1257`（`STAMP_TAG` / `STAMP_HEX`）と `node_tag:1389-1394`。同一 `model_id` を 2 台帳が載せるのは `engine/src/split/src/tier_catalog.hpp:713-718` が拒否 | weave した id を ledger へ写し、`l7_adopt` へは `--model-id "<id>:<first_row>+<count>"` で渡す（呼び形は `tools/l7_distill.py:1167-1169`） |
| 台帳の ceiling | `tier_catalog.hpp:504-506`（`rows_per_bank_max >= 1`） | 既定 50 行 / 1 バンク（`l8_fork.py:55` = Gate C の cut と同じ行数） |
| L5 → L4 staging は別物 | `engine/src/split/src/l4_stage.hpp:1-12`（`FNX_L5_STAGE`） | 8b-1 は platter を触らず、作業ボリューム上の staging GGUF から直接 cut する |
| delta の 3 予約 slot | `bank_split.hpp:2087-2091` と `engine/src/split/tools/bank_split_main.cpp:462-478`（`encode-delta`）、読む側は `delta_fold.hpp:44-76`（`FNX_PF_DELTA_FOLD` / `_RANK`） | 8b-1 は `GGUF_ROW` の全文結晶。`LOWRANK_DELTA` は §4.9.3 の 2 で 8b-2 へ送る |

#### 4.9.3 C++ 0 行で完結する範囲と、8b-2 へ送る最小拡張

**完結している**（`tools/test_l8_fork.py` と `tools/test_l8_gate.py` が `bank_split` と `l7_adopt` を実呼びして証明する）:

1. 恒等フォーク → staging GGUF → `bank_split split` / `verify` → `.bank128` + `.idx` → 帰化 ledger → `l7_adopt` の判定 → 目録 2 本と手動 `republish` 2 本まで、**C++ を 1 行も足さずに** tier の現行語彙で通る。`alpha = 0` では演算が走らないので結晶行は母艦の行と byte 単位で一致し、`identity_rows` が cut 後にその一致を CRC で確認する。
2. 教師段はテキストだけ（`l8_teacher.py`）。ドナーは別マシン・別 mount・ただの JSONL キャッシュでよく、重みも GGUF も読まない。
3. 品質ゲートは sandbox の pass / fail（主観 0 件）、Gate C と同じ健全カウンタ（文字化け・制御文字・素数列挙）、`check_inputs.py` の実走、bank 実読の CRC-64 で構成される。

**8b-2 へ送る（8b-1 で「無い」と一次確認した口）**:

1. **活性タップ `h_pre` / `h_post`**。`xmoe_rw` の機能蒸留（`src/xmoe_rw/distill_synth.py:629-685`）が目的関数に使う中間活性を、engine 側は観測口として発表していない（§4.3）。よって 8b-1 の目的関数は**教師応答の pass@1 という proxy**であり、活性の MSE ではない（§9.2 の 8 に要確認として残す）。
2. **`LOWRANK_DELTA` の差分そのもの**。`bank_split encode-delta` は差分ファイルから delta バンクを切れる（`engine/src/split/tools/bank_split_main.cpp:194-207`、plan の `base` / `diff` key は `bank_split.hpp:2030`、`diff` は safetensors の float32 行で 1 行 = `elems_per_row * 4` バイト：`bank_split.hpp:1664-1692`）。**無いのは、その safetensors を母艦の表現空間で生む最適化**であり、それは 1 の観測口を待つ。8b-1 は `alpha = 0` で差分を 0 に置くので、結晶は `GGUF_ROW` の全文になる。
3. **L1 昇格イベントの発表口**。`/api/expert-heat` は順位だけで「いまこの席が L3 → L2 → L1 へ昇った」を発表しない（`terminal/serve/expert_heat.py:5-7`）。判断点 1 をイベントで拾う 8b-2 は、engine 側へ印字 1 本か status キー 1 個を要求する。8b-1 は heat 上位 K で同等の候補集めをする。

目録の**自動**発火（8b-1 が人に 1 回撃たせている所）は policy の話で、C++ を必要としない。

#### 4.9.4 手元で回す 8b-1 パイロット（人間が実行する。8b-1 自体は GPU を要求しない）

1. **Stage 1 — 熱度上位 8 席**: `python3 tools/l8_heat.py --heat before.json --heat-after after.json --hint-mother M.json --mother-fp 'sha256:…' --top-k 8 --out seats.json`。稼働中 engine から取るなら `--heat` の代わりに `--url http://127.0.0.1:8010/api/expert-heat`。
2. **Stage 2 — 教師と母艦の応答を採る**: `python3 tools/l8_teacher.py collect --set coding --role teacher --base-url <teacher endpoint> --cache teacher.jsonl --out teacher.answers.jsonl`、続いて `python3 tools/l8_teacher.py grade --set coding --responses teacher.answers.jsonl --json-out teacher.grade.json`。母艦側は `--role mother` を変えるだけ。既に応答のある席は `--cache` が再利用し、`--dry-run` は 1 回も叩かない。
3. **Stage 3 — `alpha = 0` の恒等フォークを結晶化**（母艦原本は read-only）: `export ZB128_L8_OUT=<out dir> ZB128_L8_STAGING="$ZB128_L8_OUT/l8fork-staging.gguf" ZB128_HDD=<platter dir>` してから `python3 tools/l8_fork.py --seats seats.json --mother-gguf <MOTHER-00001-of-00002.gguf> --mother-hint M.json --out-dir "$ZB128_L8_OUT" --meta-out "$ZB128_L8_OUT/fork.json" --graduates-out "$ZB128_L8_OUT/grad.manifest" --bank-split ../../logs/tmp/gatec_step1/bank_split --l7-adopt ../../logs/tmp/gatec_step1/l7_adopt`。`--dry-run` は配置せず、scratch を作って消す。母艦が 2 shard でもこの 1 本でよく、`--mother-gguf` に渡した 1 枚から同一 directory の兄弟葉を `l8_fork.py:87` がすべて解決する（§4.9.6）。
4. **Stage 4 — ゲート**: `python3 tools/l8_gate.py --fork-meta "$ZB128_L8_OUT/fork.json" --graduates "$ZB128_L8_OUT/grad.manifest" --coding-before mother.grade.json --coding-after teacher.grade.json --general-before mother.general.json --general-after teacher.general.json --normal-catalog <boot list> --check-inputs ../../logs/tmp/gatec_step1/check_inputs.py --out-dir "$ZB128_L8_OUT" --json-out "$ZB128_L8_OUT/gate.json"`。
5. **反映は人が 1 回**: 通過したときにだけ出ている `republish_coding.txt` の 1 行を、`FNX_L4_CATALOG_RELOAD_ALLOW_LIST=1` で boot した engine へ撃つ。戻すときは `republish_normal.txt` をもう 1 回。

上のコマンドは cwd を `out/Strata` に置いている（Gate C の `bank_split` / `l7_adopt` / `check_inputs.py` は `../../logs/tmp/gatec_step1/` にあり、`l7_distill.py` を走らせてきた場所と同じ置き場だ）。`ZB128_L8_OUT`・`ZB128_L8_STAGING`・`ZB128_HDD` は plan と ledger が名前を挙げるノブなので、**Stage 3 と Stage 4 を呼ぶシェルで export しておく**こと。なかでも `ZB128_L8_STAGING` はディレクトリではなく **`l8_fork.py` が実際に書く 1 本**（`<out-dir>/<asset-prefix>-staging.gguf`）でなければならない（§4.9.7 の 2）。`check_inputs.py` は解けないノブを "names a knob this run does not export" で弾く（`l8_fork.py:62-77` の `require_exported()`）。

#### 4.9.5 検証（`CUDA_VISIBLE_DEVICES=""`・GPU と本番 `8010` 非接触）

- 新規 CPU 単体 **164 本 OK / 警告 0**（`test_l8_contract.py` 32 / `test_l8_heat.py` 22 / `test_l8_teacher.py` 31 / `test_l8_fork.py` 43 / `test_l8_gate.py` 36。Run 23 初実走の根治で増えた分は §4.9.7）。中身は、合成 heat JSON と合成 route 計数からの上位 8 席、`--dry-run` で `urlopen` 0 回、`alpha = 0` の恒等性と母艦原本の dev / inode / size / mtime 不変、帰化 1 行と `.bank128` の白名单 + CRC 一致、ゲート通過時のみ台帳、コード劣化・一般会話劣化・`check_inputs` 拒否での fail-closed、**2 shard 合成母艦で shard を跨ぐ席の結晶化と shard 別読按**、設問自带の `max_tokens` 尊重。
- 既存の Python l7 **Ran 224 tests / OK**。ハーネスは `bash -n` 全本 RC=0、全 24 モード `--dry-run` `WARN 0 / FAIL 0`、`MOCK: PASS`、変異 `MUT: PASS`（caught=249 / missed=0 / anchor_problems=0）。
- docs: `tools/check --only docs` passed、`tools/check_links.py --anchors` all resolve、`tools/pages_build.py` と `logs/tmp/pages_verify.py` PASS、禁止簡体字 6 語 0 件。
- テストが disk へ出す実体は合成母艦（Q8_0・3 層・4 専門家・`d_model` 32 / `d_ff` 64）と、tier 自身の writer が切る 128 MiB バンクだけ。`STRATA_TEST_TMPDIR=/tmp/l8tmp` で tmpfs へ出し、tearDown で掃除するので SSD-PUTU3C に使い捨て fixture を残さない。

#### 4.9.6 実母艦は 2 shard・本番の `/api/expert-heat` は 404（2026-12-28 の一次確認と `--step8b1-only` の結線）

**母艦は 2 shard で、席は shard を跨ぎうる。** 検証検体の `Qwen3.8-Flash-Next-GSQ-RCO-abliterated-IQ3_S` は 2 枚組だった。一次情報は `logs/tmp/gatec_step1/run/20261226-220811/s7c/hint_mother.json` の `identity` で、1 枚目 `…-00001-of-00002.gguf` = 55,063,448,064 B / **1,223 tensor**、2 枚目 `…-00002-of-00002.gguf` = 28,800,138,432 B / **1 tensor**（`per_layer_token_embd.weight`）、合計 83,863,586,496 B、fingerprint `sha256:32a3beb2dba37d443b2b0c781bfcfee1`。`dims` は 48 層 × 512 専門家（`expert_used_count` 10）・`d_model` 2560・`d_ff_expert` 640。**expert 行列は 1 枚目に全部宣言されている**ので実走の 8 席は 1 枚目に座るが、2 枚目を解決できないと `l7_hints` が "half a model" で止まるため、fork も同じ解き方にした。

- **解決は Step 7 と同じ手。** `tools/l7_hints.py:146` の `shard_set()` が兄弟葉を集め、`tools/l7_hints.py:627` が `model_portrait(shard_set(pattern))` で肖像を作る。`l8_fork.py` の `resolve_mother_shards()`（`tools/l8_fork.py:87`）は `--mother-gguf` の 1 枚から同一 directory の N 枚を `lh.shard_set`（`:101`）で解決し、欠けた葉は名指しで拒否する（`:103`）。単一 GGUF では 1 枚の集合になる（完全互換）。
- **読むのも shard 単位。** `MotherSet`（`tools/l8_fork.py:116`）が tensor 名 → shard と file-relative offset を引き、`read_at()`（`:164`）が該当 shard だけを開く。読按は `mother_reads.per_shard`（`:181` / `:188`、report 送出は `:533`）に shard ごとの open / calls / bytes で残る。
- **Read-Only 検証も全 shard。** dev / inode / size / mtime_ns を before / after で突き合わせる（`tools/l8_contract.py:468` の `snapshot_paths()`、記録は `:482`）。結果は `report["mother_unchanged"]`（`tools/l8_fork.py:679`）に出る。
- **跨ぎは CPU 単体で証明した。** `tools/test_l8_fork.py` の 2 shard 合成母艦で、1 枚目と 2 枚目へまたがる席を選んで結晶化 → `bank_split split` / `verify` → `l7_adopt` → **両 shard** の inode / size / mtime 不変 → shard 別読按まで通る（`test_the_read_report_says_which_shard_each_seat_sat_in` ほか）。

**本番 `8010` の `/api/expert-heat` は 404 で、conf に `expert_profile_save` を足す案は C++ 0 行では通らない。** 一次確認は 3 点で閉じた。

1. `GET /api/expert-heat` は conf に `expert_profile_save` が無いモデルへ `404` + `this model does not save its expert profile (expert_profile_save in its config)` を返す（`terminal/serve/expert_heat.py:42-44`）。本番 conf にその key は無い。
2. key を書くと server は engine 引数へ `--expert-profile-save <path>` を足す（`terminal/serve/server_parts/engines.py:903-923`、引数そのものを足すのは `:912`）。
3. split engine はその引数を知らない。既知 opt の列末尾が `else throw std::runtime_error("unknown argument " + k);`（`engine/src/split/tools/sfnx.cpp:266`）で、`sfnx.cpp` の中に `expert-profile` は 1 回も出ない。stage `42f4b6aadf80ad7e623da531df9bf42a` の `strings` でも `expert-profile-save` は **0 件**。つまり conf 案は **8002 が起動しない**ので、Run 23 の一時 conf 追記は既定 OFF（`GATEC_S8B1_EXPERT_PROFILE=1` の環境だけ書く）にした。

**代わりに Run 23 は route 計数で熱を読む。** `FNX_ROUTE_COUNT=1` + `FNX_ROUTE_FILE=<path>` は応答のたびに `engine.route_counts()`（`engine/src/split/src/engine.hpp:148-149`）の u32 配列 `[decode | prompt][layers][experts]` を path へ書き、path 必須は model を読む前に検査される（`engine/src/split/tools/sfnx.cpp:707-781`、`check_route_env` は `:1468-1471`）。この母艦では 2 × 48 × 512 × 4 = **196,608 B**。`l8_heat.py` は `--routes` / `--routes-after`（`l8_contract.py` の `read_routes`）でそれを読み、`expert_profile_save` を持つ engine に対しては `--heat` / `--url`（`l8_heat.py:52`）がそのまま使える。**背数は累積して減らない**ため、コード設問のあとで席が入れ替わるのは順位側で起きる（`run_gatec_step1.sh:10720` の comment、`engine.cu:3500-3512`）。

**`--step8b1-only`（Run 23）は Step 8a と同じ安全構造で 4 段 + 無停止 `republish` を結んだ。** ランナー `logs/tmp/gatec_step1/run_gatec_step1.sh` の case 結線は `:515`、`MODEARG` は `:526`、dry-run の予定表示は `:4803-4804`、Run 21 系を省す門は `:8376`、本文は `:10457-11245`。判定は **42 本**（前提 12 / 4 段 + republish 24 / 終端 6）で、mock の静的検査 `S8B1STATIC`（21 検査）が同じ名簿を要求する。

| 段 | Run 23 の実走（runner の line） | 記録する判定 |
|---|---|---|
| 前提 | 4 バイナリと `draft_vocab_en.bin` の MD5、母艦 glob のスナップショット（`:10582`）、本番 `8010` の base 採取と停止、**本番 conf は編集せず** run 配下へコピー（`:10634`）、boot 台帳と hint 肖像 | `s8b1_binaries` / `s8b1_mother_shards` / `s8b1_snapshot` / `s8b1_catalog` / `s8b1_hint` / `s8b1_conf` |
| stage `8002` | `FNX_ZERO_BOOT=1 FNX_L4_CATALOG=<4a のクリーン台帳> FNX_L4_PF_BANK=1 FNX_L4_CATALOG_RELOAD=1 FNX_L4_CATALOG_RELOAD_ALLOW_LIST=1 FNX_ROUTE_COUNT=1 FNX_ROUTE_FILE=<routes>` で boot（`:10653-10658`） | `boot_s8b1` / `s8b1_routes_contract` / `s8b1_banks_home_boot` / `s8b1_status_keys_boot` |
| Stage 1 | 一般 6 問 → `routes_before.bin` → コード 14 問 → `routes_after.bin` → `l8_heat.py --routes … --routes-after …`（`:10804`）で上位 K 席（既定 8） | `routes_delta` / `heat_select` / `distinct_seats` |
| Stage 2 | stage `8002` 自身でコード 14 問と一般 6 問の before を採って sandbox 採点。教師は `GATEC_S8B1_TEACHER_CACHE=<JSONL>` を渡した環境だけ使い、未指定は WARN にして `alpha = 0` 恒等対照で通す（`:10852-10865`） | `general_baseline` / `coding_baseline` / `teacher` |
| Stage 3 | 実母艦（全 shard read-only）から `--alpha 0` の恒等フォークを run 配下へ結晶化（`:10871-10885`）。解決した shard 数と実際に開いた shard 数を照合（`:10909`）し、直後に母艦 snap を取り直す（`:10926`） | `fork` / `fork_shards` / `grad_lines` / `mother_ro_fork` |
| Stage 4 | `check_inputs.py` 実走 + bank 実読 CRC + pass@1 非劣化で 2 目録と 2 コマンドを出す（`:10936-11077`） | `gate` / `catalogs` |
| republish 往復 | `POST /v1/l4/catalog/reload {"manifests": <coding list>}`（`:10998`）→ banks と status keys → after 再評価 → 非劣化 → `{"manifests": <normal list>}` で無停止巻き戻し（`:11083`）→ `fnx: l4cat: reload:` の印字行数 = POST 数 | `republish_coding` / `banks_home_coding` / `status_keys_coding` / `coding_after` / `general_after` / `coding_non_degradation` / `general_non_degradation` / `gate_live` / `republish_normal` / `banks_home_normal` / `status_keys_normal` / `reload_prints` |
| 終端 | **staging GGUF を掃除**（`:11168-11170`）してから disk 检查、母艦 / 本番 conf / 4 バイナリ不変、`8010` 自動復旧と `Xid 0` | `s8b1_scratch` / `s8b1_mother_untouched` / `s8b1_drive_untouched` / `s8b1_binaries_unchanged` / `s8b1_prod_conf_untouched` / `s8b1_time` |

- env つまみ（すべて既定でそのまま走る）: `GATEC_S8B1_TOPK`（既定 8）・`GATEC_S8B1_PCT`・`GATEC_S8B1_TIME_CAP`・`GATEC_S8B1_TEACHER_CACHE`・`GATEC_S8B1_EXPERT_PROFILE`（既定 0）・`GATEC_S8B1_HINT_BYTES`（既定 200000）・`GATEC_S8B1_DRAFT_VOCAB` / `GATEC_S8B1_DRAFT_MD5`、`GATEC_S8B1_REASONING`（既定 `none` = 思考を抑えて採点する / §4.9.7 の 5）、および boot 台帳の `L4CAT_CLEAN`。
- **disk の使い方**: 結晶は run 配下（`$S8B1_FORK_DIR` = `$S8B1_OUT/fork`。`ZB128_L8_OUT` と `ZB128_L8_STAGING` が同じ席を指すように 1 席化している / §4.9.7 の 2）へ書き、作業用の staging GGUF（母艦の行を実際に読む 1 本）は run 終了前に `rm -f "$S8B1_FORK_DIR"/*-staging.gguf` と `rm -f "$S8B1_STAGING_DIR"/*.gguf`（`:11168-11170`）で消す。残すのは log・JSON・summary・`summary.txt` の行だけで、SSD-PUTU3C に使い捨ての実体を残さない。
- **席が実際に効くのは 8b-2**。帰化が母艦の席へ載せる経路は `FNX_L2_NATURALIZE_SRC` の記録列（`engine/src/split/src/l2_naturalize.hpp:591-594`）が担い、Run 23 が測るのは「8 席の `.bank128` が `l4_stage` / `l4_reload` を通り、4 ms 級のリロードで 2 目録が差し替わり、生成が非劣化」まで（§4.9.3）。

#### 4.9.7 Run 23 初実走（`run/20261228-104405`・PASS 51 / WARN 1 / FAIL 19）の一次実測と 7 点の根治（2026-12-28・C++ / CUDA 0 行のまま）

**一次状態（実ファイル）**。stage `42f4b6aadf80ad7e623da531df9bf42a` の boot は `s8b1/strata-tp.log:158` で **`loaded in 54.6 s`**、`FNX_ROUTE_FILE` は `routes_before.bin` / `routes_after.bin` / `routes_live.bin` いずれも **196,608 B**（2 pass × 48 層 × 512 専門家 × 4 B）で、コード 14 問と一般 6 問の before 採点までは狙いどおり通った。`s8b1/fork/`・`s8b1/banks/`・`s8b1/staging/` は**空**で、FAIL 19 件のうち **16 件は `s8b1_fork`（rc=1）の後段連鎖（未実行）**、単独 FAIL は `s8b1_mother_shards` と `s8b1_gate` の 2 件。所要 **1,243 s** は 1 周（before）だけで、2 周（before + after）は同じ上限に収まらない。

1. **`s8b1_mother_shards` が 2 枚揃っているのに FAIL（末尾へ `2` が混入）。** `s8b1/mother_shards.list` は 2 行で解決漏れは無かった。判定は解決枚数（`grep -c .` が返す `2`）を leaf 名から抜いた宣言枚数（`-of-00002` → `00002`）と `[ … = … ]` の**文字列比較**していた（`logs/tmp/gatec_step1/run_gatec_step1.sh:10568` と `:10570`）。根治は双方を 10 進として正規化してから比べる（`S8B1_SHARD_WANT_N="$((10#$…))"` / `S8B1_SHARD_GOT_N`、`:10573-10576`）形で、判定は正規化値同士の一致（`:10577`）、rec 文言は leaf 名が宣言した枚数をそのまま出す（`:10578`）。
2. **`s8b1_fork` rc=1（16 連鎖の大本）は工具ではなく Run 23 の結線誤り。** `s8b1/fork.log` の原文は `the staging file (--staging-knob) is ${ZB128_L8_STAGING} = …/s8b1/staging, and this run is working on …/s8b1/fork/l8fork-staging.gguf: name one place in the ledger and write in it`。`l7_distill.require_knob()`（`tools/l7_distill.py:1258-1279`）は **env の値 == `staging_path_for(out_dir, asset_prefix)`**（`tools/l8_fork.py:394-396`）を要求し、staging は必ず `<out-dir>/<prefix>-staging.gguf` へ書かれる（`tools/l8_fork.py:676` と `:883`）ので、`l8_fork.py` 側の fail-closed は正しい。根治は Run 23 を 1 席へ寄せる（`:10495-10501`）: `S8B1_FORK_DIR="$S8B1_OUT/fork"`・`S8B1_BANKS_DIR="$S8B1_FORK_DIR"`・`S8B1_STAGING_FILE="$S8B1_FORK_DIR/l8fork-staging.gguf"` を boot / fork / gate × 2 の 4 箇所（`:10654` / `:10870` / `:10935` / `:11067`）で同じ値にし、掃除も `rm -f "$S8B1_FORK_DIR"/*-staging.gguf` を足した（`:11168-11170`）。§4.9.4 の手元コマンドも同じ 1 席（`ZB128_L8_STAGING="$ZB128_L8_OUT/l8fork-staging.gguf"`）へ訂正した。
3. **`s8b1_gate` の「NaN words 1」は英文の部分一致。** `gate.json` の `after_health` は `pass_at_1 1.0` / `broken 0` / `cut 0`（6 問完走）なのに `nan_words 1` で、refusals へ `the general answer carries mojibake 0, control 0, NaN words 1` を出した。実文は `s8b1/resp_general_before.jsonl` の `plain-unit-note`（180 字・`finish_reason=stop`）の `A byte is a unit of digital information that typically consists of e…` で、`l8_contract.text_health()` が NaN / inf / infinity を**部分文字列**で数えていたため `information` の `inf` が NaN 語になった。根治は語境界（`tools/l8_contract.py:506` の `_NAN_WORD = re.compile(r"\b(?:nan|inf|infinity)\b", re.I)`、使用は `:524`）で、Gate C の `det_sanity`（`:1392` / `:1545`）が以前から使っている基準とそろえた。
4. **熱席 8 件が全部 `L0`・同値 `+19339`。** `seats.json` の 8 席はすべて `gain = 19339`（= `ranked_before` 19338 + 1 の sentinel）で、実発火は `count_after` = 11 / 54 / 7 / 71 / 21 / 38 / 68 / 163 とばらついていた。`routes_before.bin` と `routes_after.bin` を `l8_contract.read_routes()`（48 × 512 × 2 pass）で突き合わせると、**発火を増やした席は 21,572 件**あり、そのうち **3,875 件は before に 1 回も出ていない**（＝順位差分だけでは全部が同率になり、`(layer, expert)` の先頭順で L0/E11・E18・E26・E27・E28・E33・E38・E39 が座る）。実発火回数（decode + prompt の合計）の差分で測り直すと真の上位 8 席は **L24/E370 +3,892・L40/E449 +3,530・L8/E370 +3,404・L40/E141 +3,391・L27/E311 +3,338・L44/E402 +3,233・L3/E78 +3,086・L15/E494 +3,064**（当時の 8 席の実増分は 7 〜 163）。根治は `l8_heat.pick(before, after, …, counts_before, counts_after)`（`tools/l8_heat.py:94`）を**実発火回数の差分降順**にして、同率のときだけ `rank_gain` で決める（report へ `order_by` を `:197-199`、切った席と同値の幅 `tie_width_at_cut` を `:141` と `:200` として出す）。`/api/expert-heat` の**順位だけ**を渡す入力は `rank` / `rank_delta` の順のままで、既存の使い方とは互換を保つ。
5. **pass@1 0.071429（1/14）と 1 周 1,243 s の内訳。** `resp_coding_before.jsonl` は **14 問中 13 問が `content` 空・`finish_reason=length`** で、`reasoning_content` は 715 〜 1,253 字あった。採点側が `content or reasoning_content` へフォールバックして英文散文を `exec` したため、`grade_coding_before.json` の broken 13 件は `SyntaxError: unterminated string literal`（11 件）と `invalid syntax`（2 件）で、モデルの誤答ではない。時間は engine 側が律速で、`s8b1/strata-tp.log:172` の `prefill 24,669.9 ms`（67 tok）と `:181` の `173 generated in 34,561 ms`（5.0 tok/s）から **1 問 ≈ 59 s**。根治は 3 層:

   - **採点の正しさ**: `l8_teacher.grade()` は `content` が空の応答を散文として exec せず、`the answer stayed in reasoning_content (… characters, finish=…) and never reached content`（`tools/l8_teacher.py:401-408`）で fail し、`thinking_only` として数える（`:418` と `:426`）。**思考を答えに混ぜない**。
   - **思考の抑制と可視化**: `ask()` が `reasoning_effort` を body へ入れて送り（`:268-269`）、応答自身の `usage.completion_tokens_details.reasoning_tokens` と `elapsed_s` を残す（`:294-297` / `:376-377`）。cache key にも effort を含める（`:242-245`）ので思考 ON と OFF の応答が同じ席に潰えない。CLI は `--reasoning-effort`（`:468-469`）で、Run 23 は `S8B1_REASONING="${GATEC_S8B1_REASONING:-none}"`（`:10518`）をすべての収集へ渡す（`:10448`）。engine 側は `terminal/serve/frontend.py:773-778` が `reasoning_effort` / `reasoning.effort` を読み、`EFFORT` の変換は `:201`。
   - **設問の価格と時間**: `tools/l8_bench_coding.jsonl` 14 問の `max_tokens` を 256 → **512**（思考があっても content に届く）。1,243 s はタイムアウトではなく prefill と 256 token 思考の合計なので、`s8b1_time` の rec に一般 / コードの before・after の所要と生成 tok（うち思考 tok）を並べ、上限 `GATEC_S8B1_TIME_CAP`（既定 2,400 s）の根拠が読める形にした。
6. **合成母艦の fixture が Q8_0 に 18 B/block を書いていた。** `tools/test_l8_fork.py` の `_blocks()` は `Q8_0` 宣言で 18 B/block（= Q4_0 のサイズ）を作っており、tensor 実体 4,608 B に対して宣言 dims が 8,704 B を要求したため、遠い席が `short read of 2176 byte(s) at 31360 in eightmother-00001-of-00002.gguf` で落ちた。Q8_0 の実サイズは `(32, 34)`（`tools/l7_distill.py:81`）なので **32 quants** へ直し、宣言した dims と型が実際に置ける byte 数を検査する `test_a_declared_tensor_holds_the_bytes_its_dims_and_type_promise` を追加した。
7. **`l8_fork.py` は 1 層に 2 run が座ると壊れていた（heat は席を散らすので実走で起きる）。** staging GGUF の配置表 `layout["offsets"]` は tensor 名が key で、同一層の 2 run が `blk.<L>.ffn_gate_exps.weight` などを重複して置くため dict が**最後の配置だけ**を覚え、`_tensor_obj()`（`tools/l8_fork.py:485`）が別 run の offset を plan へ載せた。bank の実体は `row_id - first_row` で数を切る（`engine/src/split/src/bank_split.hpp:330`）ので違う bytes が切れて `row 0 came back as crc64 … the identity moved` になり、`set_fingerprint` も 2 set で同じ @mf 座標になった。根治は run 番号で tensors と配置を位置スライスする `run_tensors_and_offsets()`（`:579-603`、層と tensor 名の一致検査つき）、順序付きの `layout["placed"]`（`:683-686`）、`crystallize_one(..., order)`（`:608` と `:692`）、report へ読める順の `staging_layout`（`:691`）。CPU 単体の `EightNonNeighbourSeatsAcrossShards` で 2 shard 母艦 × 非連続 8 席 → **6 set**・first_rows `[0, 2, 5, 7, 8, 10]`・identity rows 8・帰化 8 行・`.bank128` 6 枚の CRC・shard 別読按・**両 shard** の inode / size / mtime 不変・**6 個の別 @mf** を実測した。共有 staging（`<out-dir>/<prefix>-staging.gguf`）を 2 set が同じ original を参照する形はそのまま（knob 名は 1 つ）で、Run 23 の allow-list `republish` 往復が「同時に解ける」ことを実測する段になる。

**更新した検証（`CUDA_VISIBLE_DEVICES=""`・GPU と本番 `8010` 非接触・C++ / CUDA 0 行 / stage `42f4b6aadf80ad7e623da531df9bf42a` 不変）**。CPU 単体 **164 本 OK / 警告 0**（`test_l8_contract.py` 32 / `test_l8_heat.py` 22 / `test_l8_teacher.py` 31 / `test_l8_fork.py` 43 / `test_l8_gate.py` 36、`logs/tmp/s8b1_py_l8_fix.txt`）、既存 Python l7 **Ran 224 tests / OK**、全 24 モード `--dry-run` `WARN 0 / FAIL 0`（`logs/tmp/s8b1_dryrun_fix.txt`）、`MOCK: PASS`（静的検査 `S8B1STATIC` の 21 検査が、shard 枚数の 10 進正規化・staging の 1 席・NaN 語境界・実発火回数順と `tie_width`・`reasoning_effort` と `thinking_only`・`run_tensors_and_offsets`・設問 512 token を名指しで要求）、変異 **`MUT: PASS` caught=249 / missed=0 / anchor_problems=0**（Run 23 の回帰変異を 22 本追加: shard 正規化の撤回 2 本と判定の文字列比較復帰、fork staging の掃除撤回、staging を dir へ戻す 2 本、banks 分割、NaN の部分文字列復帰、heat の `rank_delta` 順と `tie_width` 撤回、`reasoning_effort` 未送信、`reasoning_tokens` 記録撤回、思考だけ応答の fail 文言撤回、`thinking_only` 旗撤回、恒等フォークの run 番号化撤回、設問 256 token 復帰、テスト 6 本の削除）。
---

### 4.10 Step 8b-2 実装（2026-12-28・最小活性タップと RTX 5070 上の実 `LOWRANK_DELTA` 蒸留）

**先に結論。** 8b-2 の 2 本柱はどちらも実際に動いた。

1. **engine 側には `h_pre` / `h_post` の最小活性タップを 1 箇所だけ**足した。新規は `engine/src/split/src/l8_tap_rules.hpp`（340 行・pure C++ の規則と file 形）／ `engine/src/split/src/l8_tap.hpp`（47 行）／ `engine/src/split/src/l8_tap.cpp`（291 行・device 側）で、**本体既存ファイルの編集は `engine/src/split/src/prefill.cu` の 1 行（`:2411`）と `engine/src/split/CMakeLists.txt` の結線 16 行だけ**。既定 OFF（`FNX_TAP_SPEC` 未設定は relaxed bool 1 個で return / `l8_tap.cpp:198-209`）。
2. **Gate A / Gate B を通した**。Gate B の新 stage は **`f5b49abfd5be8acfb88a0d9b596ae6a0`**（card 席タップまでの実測。**tier 席へ広げた現在は `ef7ce41ca356b0b46c0d004657893b80`**で、いずれも `cuobjdump` 基準差分 0 行・シンボル 3,542 件不変を維持）で、`cuobjdump --dump-resource-usage -arch sm_75` は基準 `logs/tmp/s3i_res.txt` へ **差分 0 行**（`logs/tmp/s8b2_res_final_diff.txt` は 0 バイト）、**シンボル 3,542 件不変**・既存シンボルの改変 / 消滅 0 件・ビルド警告 0 行（`logs/tmp/s8b2_gateB.txt`）。Gate A は C++ 単体 **52 本中 51 pass**（fail は `card_check_test` のみ＝環境の既存 GPU 要・ビルド診断 0 行）、`l8_tap_rules_test` と `zb_cluster_fill_test` は ASan / UBSan を 3 回ずつ走らせて **run_rc 0 / sanitizer 出力 0 行**（`logs/tmp/s8b2_gateA_cpp.txt` / `logs/tmp/s8b2_gateA_asan.txt`）。
3. **RTX 5070（768 MiB 枠）で実母艦の重みを固定したまま `ΔW = B A` を実最適化し、`bank_split encode-delta` で結晶化した**（§4.10.3 の実測表）。MSE は `1.906578539490056e-08` → `5.039788586458371e-09`（**除去 73.566%**）・**0.609 s**、peak reserved **186 MiB**・カード実使用 **+515 MiB**、結晶は CRC-64/XZ problem 0 件・**読み直し誤差 rel_l2 `4.7617227531522986e-08`**。
4. **実測の途中で事故が 1 件**起きた（`l8b2_distill.py` が母艦 shard 1 を 11,766 B の JSON で上書き）。SSD 側原本コピーで戻し、**全文 MD5 一致**で byte 完全復旧した（`logs/tmp/s8b2_md5_verify.txt` / §4.10.4）。**`republish` を含めた実機往復は未実施**で、手元 1 発の台は `out/Strata/tools/l8b2_pilot.py`（§4.10.5・`--dry-run` は rc=0 / problems 0 を確認済み）。

**今回の運用**（巨大 Bash ハーネス凍結）に従い、`logs/tmp/gatec_step1/run_gatec_step1.sh` / `logs/tmp/gatec_step1/mock/mock_check.sh` / `logs/tmp/s7b_mock_mutation.sh` は 1 文字も編集せず、新規モード・mock・変異も足していない。8b-2 の検証は **Gate A（C++ 単体 + sanitizer）・Gate B・新規 Python 単体（`out/Strata/tools/test_l8b2_distill.py` / `out/Strata/tools/test_l8b2_pilot.py`）・既存 l7 回帰・RTX 5070 実走**で回った。

#### 4.10.1 `LOWRANK_DELTA` の実畳み込み契約（一次確認・行番号付き）

| 契約 | 実体 | 出处 |
|---|---|---|
| 畳み込みの式（method C / 出力側分離加算） | `out[p][r] = Σ_c W_base[r][c]·x[p][c] + Σ_c ( Σ_j coef[j]·basis[j][wide(r,c)] )·x[p][c]`。base の GEMM はそのまま読み、その後に 1 項だけ足すので**再量子化も format の codebook も無い** | `engine/src/split/src/delta_apply.hpp:6-13` |
| rank の上限 | `DA_RANK_MAX = 8`（tab の coef 配列が固定 8 個で、rank をメモリから読む依存追加を避けるため）。knob 側は `FNX_PF_DELTA_FOLD_RANK` を 1..8 へ clamp | `delta_apply.hpp:42-43`、`engine/src/split/src/delta_fold.hpp:55-70` |
| `alpha = 0` が恒等である理由 | 1 要素の差分は `v = fmaf(coef[j], basis[j*chans+w], v)` の昇順合成で、**coef が 0 の項は掛けずに飛ばす**。全 coef 0 の行は base の答へ 1 つも足さない | `delta_apply.hpp:186-196` |
| basis の載り方 | 差分 bank の **meta row** が `rank × chans` の float を**厳密に**載せる。byte 数が 1 つでも違えば `add_basis` が拒否する | `delta_fold.hpp:433-455` |
| meta row の寸法門 = **rank ≤ 席数** | `encode-delta` は meta row を **payload 範囲 = 行数 × diff の行幅** 内へ収める。1 席の bank に rank ≥ 2 は収まらず、実走で `row 1000000000 reaches outside the source's payload range` を受けて rc=1 になった（§4.10.3 の rank 4 実測） | `engine/src/split/src/bank_split.hpp:2475`、`engine/src/split/src/bank128.hpp:1726-1731` |
| 差分が実際に載る場所 | **tier 自身の prompt step の band**。gate/up の GEMM 直後・swiglu 前（`which = 0`）と、down の GEMM 直後（`which = 1`）。layer の差分 row count が 0 の step は launch 自体しない | `engine/src/split/src/l2_pf.cu:2732` / `:2741`、門は `:1421-1428` |
| plan の必須 key | delta plan の各 entry は `plane_index` を持つ（無いと plan が読めない） | `bank_split.hpp:2028-2032` / `:2060` / `:2143` |
| knob の形 | `${L8B2_DIFF}` は **diff JSON 1 本のファイル path**（dir を渡すと `encode-delta` 側の stat で止まった）。`${ZB128_L8_STAGING}` は staging **GGUF** の path（`l8_fork.staging_path_for` が決める形 / `out/Strata/tools/l8_fork.py:394-396`） | 実走の拒否文と `out/Strata/tools/l8b2_distill.py` の結線 |
| 結晶の行数と帰化行 | 実測の結晶は **rows 2** = payload row **12658**（席そのもの）+ meta row **1000000000**（bank 共有の basis）。帰化行は `layer= / expert= / row= / tag=LOWRANK_DELTA / bank= / base= / quant= / digest=` の文法（`delta_fold.cpp` の `parse_src_line` が読む形） | `logs/tmp/s8b2_distill_24_370.json` の `crystallized` |

#### 4.10.2 最小活性タップの実装（既定 OFF・新規 device 資源 0）

| 点 | 実装 | 出处 |
|---|---|---|
| knob | `FNX_TAP_SPEC="24:370,15:494"`（`,` 区切りの `(layer, expert)` のみ / 4,096 字超拒否 / 64 席超拒否 / 模型の layer・expert 範囲外拒否 / 先頭 0 拒否）、`FNX_TAP_OUT=<dir or prefix>`、`FNX_TAP_MAX_SAMPLES`（既定 2048・1..65536 へ clamp） | `l8_tap_rules.hpp:73-141` / `:146-157`、`l8_tap.cpp:109-131`（refusal は stderr 1 行） |
| 钩り所 1 箇所 | `Engine::prefill_pass` の MoE down GEMM（`prefill.cu:2401`）の**直後**。この位置なのは `p.xh` にまだこの chunk の FFN 入力、`p.part` にまだこの chunk の expert 答が座っているためで、タップが積む copy は**まさに seat が見た byte** へ乗る | `prefill.cu:2402-2411` |
| 新規 kernel / 新規 stream / 新規 pinned 常駐 | **0**。pair 表（`p.topi`）も活性行も、**その行を書いた stream 上の `cudaMemcpyAsync` + `cudaStreamSynchronize`** で寄越す。arena は `kRowsPerNote = 512` 行分（card あたり `part` と `xh` の 2 枚）だけ | `l8_tap.cpp:78-83` / `:220-223` / `:250-262`、`l8_tap.hpp:8-11` |
| 既定 OFF の 1 分岐 | `armed()` が relaxed bool を 1 個読むだけ。未設定なら mutex も allocation も file も 0 で、既定経路は 1 バイトも動かない | `l8_tap.cpp:198-209` |
| file 形 | magic `L8TAP1` + version 1 + 64 B header（dim / n_cards / cap / 席一覧）+ record（16 B 頭 = layer / expert / token_pos / seq、続いて `dim × 4 B` = `h_pre` と `h_post` の float16 2 行）。**card ごと 1 本**。split の 1 行は card ごとの部分和で、reader が header の card 数ぶん足し合わせる（`NCARD == 1` の部分和が答そのもの） | `l8_tap_rules.hpp:41-52` / `:171-184` / `:197-228`、`l8_tap.cpp:145-164`、`l8_tap.hpp:14-17` |
| 上限と自動停止 | 席ごとに `left` を減らし、`FNX_TAP_MAX_SAMPLES` を使い切った席は stderr へ 1 行（`FNX_TAP_MAX_SAMPLES is spent for it`）出して以後 0。席が全部埋まった層は `S.live` の bool が落ち、以後ロックすら取らない | `l8_tap.cpp:282-290`、`l8_tap_rules.hpp:332-337` |
| tier が走る席の拒否 | `run[expert] == 0`（tier が計算する席）は `p.part` が前 chunk の残骸なので **記録せず 1 行告げる**（`runs off-card: its row of part holds the previous chunk`）。無 tier（`run == nullptr`）は全件 card の答なので外さない | `l8_tap_rules.hpp:322-329`、`l8_tap.cpp:226-235` |
| build 上の約束 | `l8_tap.cpp` は CUDA build でも **host translation unit のまま**（kernel を launch しないのに .cu 扱いにすると空の sm_75 fatbin が 1 枚増え、Gate B の resource 表が動く）。HIP build だけ `hip_runtime.h` のため hipcc へ回す。include はその file だけへ `CUDA::cuda_driver` の dir を足す（他の source に新しい `-I` を渡さない） | `engine/src/split/CMakeLists.txt`（`set_source_files_properties` の 2 箇所と `foreach` 内の 3 行） |
| CPU 単体 | `engine/src/split/tools/l8_tap_rules_test.cpp`（spec 解析・範囲 / 上限拒否、`kRowsPerNote` と cap の適用順、header / record の byte 往復、`pick_pair_rows` の単一スレッド照合、off-card 判定）を `CMakeLists.txt` の test 名簿へ足した | `engine/src/split/CMakeLists.txt`（`l5_stage_test … l8_tap_rules_test` の行） |

#### 4.10.3 RTX 5070 上の実蒸留ベンチ（実測）

実行（`logs/tmp/s8b2_gpu_r5.sh` の実コマンド）: `PATH=<venv>/bin:$PATH CUDA_VISIBLE_DEVICES=GPU-c0281cc4-c3bb-ffe2-724c-25512b502892 nice -n 19 python3 out/Strata/tools/l8b2_distill.py --seat 24:370 --rank 1 --device cuda --make-base --mother-gguf <shard 1> --out-dir logs/tmp/s8b2_work --json-out logs/tmp/s8b2_distill_24_370.json`。`run_rc=0` / `seconds=61` と `free_before=1893` → `free_after=1893` は console `logs/tmp/s8b2_r5_console.txt`、値は `logs/tmp/s8b2_distill_24_370.json`。最適化は**母艦重み `W` を固定**したまま、bank が載せるのと同じ形（共有 basis `B` と席あたり係数 `coef`）だけを動かして `MSE || FFN(h_pre; W + ΔW) − h_post_target ||²` を下げる（`l8b2_distill.py:417-465`）。

| 実測項目 | 値 |
|---|---|
| 3 ガード（コード強制） | `CUDA_VISIBLE_DEVICES=GPU-c0281cc4-c3bb-ffe2-724c-25512b502892` 単独固定、確保前 free **1,893 MiB ≥ 1,536** で確保、`torch.cuda.set_per_process_memory_fraction(0.06, 0)`、枠 768 MiB（`l8b2_distill.py:99-133`）。RTX 2080 Ti ×2 と本番 `8010` は非接触 |
| 母艦の読み出し（Read-Only） | 2 shard を解決して **pread 3 回 / 1,971,200 B のみ**。`gate` IQ2_S 524,800 B @ 27,324,991,744・`up` IQ2_S 524,800 B @ 27,597,186,304・`down` IQ4_NL 921,600 B @ 26,998,207,744（3 つとも shard 1）。`mother_ro []`＝dev / inode / size / mtime 不変 |
| 量子化展開の正しさ | C++ の dequant oracle（`logs/tmp/s8b2_deq_pin`）と照合して **worst_abs_diff = 0.0**（gate / up / down の 3 tensor・各 1,638,400 値）。torch 側の展開が母艦の byte と 1 つも差わないことを先に確認している |
| 最適化（rank 1） | 行 64・`alpha = 0` 起点・compass search 12 周 + 9 点 grid + 3 回 refresh。**MSE `1.906578539490056e-08` → `5.039788586458371e-09`（除去 73.566%）／ 0.609 s ／ 972 fits**。既知変位をそのまま入れたときの MSE（`oracle_mse`）は 0.0 なので、rank 1 がその 73.566% を取ったという意味 |
| VRAM 実測 | peak alloc **171.84 MiB** / peak reserved **186 MiB**、カード実使用 9,882 → **10,397 MiB（+515 MiB）**、33 回採取、`inside_frame_budget true`。phase ごとの alloc / reserved を `memory_phases` へ残す |
| 結晶化 | `bank_split encode-delta` **rc=0** → `l8b2-0000.bank128` + `.idx` + `l8b2-l24-e370-r1.manifest`。**rows 2**（payload row **12658** = 24×512+370 / meta row **1000000000**）、**crc_problems []** |
| 読み直し誤差 | bank から読み直した `Σ coef·basis` と solver の `ΔW` の差 = **worst_abs `1.8189894035458565e-12`**（要素最大値比 `1.0230384159109481e-07`）・**rel_l2 `4.7617227531522986e-08`**。`encode-delta` は basis と coef を自分で fit し直すため符号は basis 側へ乗る（solver `coef -0.0037060546875` 対 bank `coef 0.0037060545291751623`）が、wide ベクトル自体は上の差で一致 |
| `alpha = 0` の base | `l8_fork` が同じ席から切った恒等 base：model_id **`l8b2-base-95a8b3c76dd47146@mf32a3beb2dba37d44`**（dtype `iq2_s` / row 12658 / crc_problems [] / `mother_unchanged true`） |
| rank 4（solver 品質） | 別 run（`logs/tmp/s8b2_r6_rank4.err`）で **MSE `7.96568019723054e-06` → `1.7809507824040338e-07`（除去 97.764%）／ 3.094 s**、peak alloc 284.34 / reserved 306 MiB、カード +635 MiB。**ただし 1 席 bank には rank 2 以上が入らない**（§4.10.1 の meta row 門）ので `encode-delta` は rc=1。従って **既定 rank は 1**（`l8b2_distill.py:69` の `DEFAULT_RANK`）で、rank を上げるにはフォーク席数を rank 以上にする |

**目的関数の入力は今回合成**だった（`source = "synthetic: a known rank-1 displacement of the same seat"`）。実母艦の実重み・実 shard に対して張ったが、**活性そのものは既知変位から作った pair** で、engine タップが書いた実 `h_pre` / `h_post` での蒸留は §4.10.5 の pilot 実走待ち（§9.2 の 9）。

#### 4.10.4 事故と byte 完全復旧（母艦 shard 1）

1. **何が起きた。** desk run `logs/tmp/run/20261228-152000` で `l8b2_distill.py` が `kc.dump_json(cmd[5], hint)` を呼んでおり、`cmd[5]` は `--mother-gguf` の値だったため、**母艦 shard 1（55,063,448,064 B）が 11,766 B の hint JSON で置き換わった**。`kc.dump_json` は `os.replace` なので名前警告では済まず、file そのものが化ける（`out/Strata/tools/l8b2_distill.py:608-617` に事故の記録を残した）。
2. **本番 `8010`。** 本番 engine（pid 2679936）は**事故前の inode を fd に保持していた**ため稼働は継続し、`GET /health` は 200 を保った（いまも `ls -l /proc/2679936/fd` の 3 番が `…-00001-of-00002.gguf (deleted)` を指し、fd 4 の shard 2 は元 inode のまま）。
3. **復旧と検証。** NVMe の leaf を SSD 側原本コピーで戻し、**全文 MD5** を突き合わせて **`b909d0682250f03b2cdfe21b4b01c568`（55,063,448,064 B）＝ 原本と一致**（`logs/tmp/s8b2_md5_verify.txt`・15:23 実測）。以後の distill 実走では母艦 2 shard の dev / inode / size / mtime が前後一致（`logs/tmp/s8b2_mother_before.txt` と `logs/tmp/s8b2_mother_after.txt`）。
   **ただし leaf そのものは 1 箇所変わって残る。** 復旧は新しい file として入り直したので shard 1 の **inode が 1524898 → 1524906** へ移り、**size（55,063,448,064 B）と mtime（1794330816）は元の値のままだ**（Dec 26 の基準 `logs/tmp/s7f_now_gguf.txt` と `logs/tmp/s8b2_now_gguf.txt` の diff はその 1 行＝11 leaf 中 1 leaf・`logs/tmp/s8b2_now_organ.txt` は organ 9 leaf diff 0 行）。本番 `8010` は旧 inode（1524898）を fd に持ったままなので、**新しい inode を読み直すのは `8010` の次回起動時**で、そのときは全文 MD5 一致の byte を読む。
4. **再発防止。** `refuse_mother_write()`（`out/Strata/tools/l8b2_distill.py:608-617`）が**母艦 leaf への write を即拒否**する（`a mother leaf is read-only to this tool`）。事故そのものを CPU 単体で回帰した（`out/Strata/tools/test_l8b2_distill.py:136-146`＝`cmd[5]` が母艦 leaf のとき `SystemExit`、そして file がそのまま残ること）。

#### 4.10.5 手元 1 発パイロット `tools/l8b2_pilot.py`（実行契約と確認点）

巨大ハーネスを使わず、**人間が 1 command で「本当に重みが動いて答が変わるか」を見る**台。11 段は `out/Strata/tools/l8b2_pilot.py:2-55` の docstring に実行順どおり書いてある: **0** guards（5070 単独 UUID・free 1,536 MiB 未満は fail-closed・4 バイナリと母艦 shard と出荷 engine のスナップショット）→ **1** 本番 `8010` を `out/logs/prod_8010.pid` の process group ごと TERM して port clear 待ち → **2** stage `logs/tmp/gatec_step1/stage_strata` を `8002` へ boot（**本番 conf のコピー**を使い、`FNX_TAP_SPEC` / `FNX_TAP_OUT` / `FNX_L4_CATALOG_RELOAD_ALLOW_LIST=1` を付与。この flag が無いと別台帳 list は拒否される / `l4_reload.hpp:126-131`）→ **3** before 採点（ヒント無し 14 問の pass@1）と tap `tap_before` 採取 → **4** 教師週（`--teacher-cache` の JSONL、または `--allow-self-hint` で before の合格答を解法ヒントに使う）。**tap は process あたり 1 file を "wb" で開く**ので 2 目起動して target を分離する（`l8_tap.cpp:145-164`）→ **5** `8002` を止めて solver の VRAM 窓を作る（guard 2 は free 1,536 MiB 未満で allocation を拒否し、boot 済みの 8002 は 5070 の 11.8 GiB 中 10.4 GiB を握って free が数百 MiB → 窓が無いと全席が `fail-closed, no allocation`。port close と free MiB を実測してから進む）→ **6** `l8b2_distill.py` を席ごとに RTX 5070 で実行 → `encode-delta` で結晶化 → **7** `8002` を 3 目起動（engine log と tap dir を切り直す）→ **8** `POST /v1/l4/catalog/reload`（**無停止**・ms 実測・`/v1/l2/status` 応答確認）→ **9** after 採点（同じ設問・同じ sampling・ヒント無し）→ **10** `manifests: null` で巻き戻し、8002 停止、`out/run_strata_prod_8010.sh` で `8010` 復旧・`/health` 待ち、scratch（128 MiB の恒等 bank と staging 全部）を掃除（**失敗週は `tap_before` / `tap_hinted` を残す**。1 回につき stage boot 1 回分の代价なので）

- **`--dry-run` 実測**: rc=0 / `ok true` / `missing []` / `binary_problems []`、out_dir を作らない（`logs/tmp/s8b2_pilot_dryrun.json`・15:35）。stage MD5 は `STAGE_MD5_WANTED = ef7ce41ca356b0b46c0d004657893b80`（tier 席タップ入りの現在の stage。card 席のみだった初回は `f5b49abfd5be8acfb88a0d9b596ae6a0`）を要求する（`tools/l8b2_pilot.py:88`）。`--dry-run` は solver 環境も決めて出す：`tried = [/usr/bin/python3 False, strata_env/venv/bin/python True]`・`commands.distill[0] = venv python`・`dry_run_problems []` / `missing []` / `binary_problems []`・`guards = {uuid 単独, 0.06, 1536, 768}`（`logs/tmp/s8b2b_dryrun2.json`）。
- **実走コマンド案**: `cd /run/media/utamaru/SSD-PUTU3C/codex_debug && python3 out/Strata/tools/l8b2_pilot.py --seat 24:370 --teacher-cache <JSONL>`（教師 JSONL が無いときは `--allow-self-hint`）。
- **実走 1 回目を 2026-12-28 16:18 – 16:59 に実施**（`logs/tmp/s8b2_pilot/`）。タップは実機で動き `tap_files.before = ["l8tap-dim2560-card0.bin"]`、before は **pass@1 0.928571**。**台の欠陥 3 点**（stage 停止の取りこぼし / solver 呼び出しの `--make-base` 漏れ / `ok` の無条件 true）が見つかり、`tools/l8b2_pilot.py` だけを根治して §4.10.7 に記録した。**`republish` 往復と after 採点はこの週には至っていない**。
- **実走で見る 2 点（要確認・§9.2 の 10）**: ① **タップが採るのは card が答える席**で、**差分が載るのは tier の step**（`l8_tap_rules.hpp:322-329` と `l2_pf.cu:2732` / `:2741`）。`republish` した差分が after に効くにはその席が tier 側で計算される（base bank が tier に座る）必要がある。② tier が走る席だと tap が `runs off-card` を告げて 0 行になり、`l8b2_distill.py` は `no tap file carries a row for layer … expert …` で fail-closed する（`l8b2_distill.py:385-390`）＝**空の蒸留を黙って PASS にしない**。

#### 4.10.6 Gate A / Gate B と保護（`logs/tmp/` の実ファイル）

| ゲート | 実測 | 記録 |
|---|---|---|
| Gate A（C++ 単体） | `cpp_tests=52 pass=51 fail=1 build_diag_total=0`・**fail は `card_check_test` のみ**（環境の既存 GPU 要）、`l8_tap_rules_test` は `ok: all l8 tap rules hold`、`zb_cluster_fill_test` は `0 check(s) failed` | `logs/tmp/s8b2_gateA_cpp.txt`（内訳 `logs/tmp/s8b2_tests/results.txt`） |
| Gate A（sanitizer） | `l8_tap_rules_test` / `zb_cluster_fill_test` を ASan + UBSan で **3 回ずつ**: `build_rc=0`・`build_diag=0`・`run_rc=0,0,0`・**`asan_ubsan_error_lines=0`** | `logs/tmp/s8b2_gateA_asan.txt` |
| Gate B（stage） | `build_rc=0`・警告 0 行・`res_lines=7533` / `res_err_lines=0`・**`raw_diff_lines=0`**・`sym_records_base=3542` = `sym_records_new=3542`・added 0 件・changed or gone 0 件 | `logs/tmp/s8b2_gateB.txt` / `logs/tmp/s8b2_res_final.txt` / `logs/tmp/s8b2_res_final_diff.txt` |
| 新 stage | **`f5b49abfd5be8acfb88a0d9b596ae6a0`**（`out/Strata/build_sm75/src/split/strata-split-2`）。出荷 `443db65350dbde071a851c9350f419be` は不変 | `logs/tmp/s8b2_gateB.txt` 。**tier 席へ広げた現在は `ef7ce41ca356b0b46c0d004657893b80` へ更新**（同じ門を通った証据は§ 4.10.8、`logs/tmp/s8b2b_gateB.txt`） |
| Python | 新規 `test_l8b2_distill.py` / `test_l8b2_pilot.py` を含む l8 系、および既存 **l7 = `Ran 224 tests / OK`** | `logs/tmp/s8b2_py_l8b.txt` / `logs/tmp/s8b2_py_l7.txt` |
| 保護 | 出荷 `443db65…` / `bank_split bae5921f…` / `l7_adopt 9450b69a…` / `draft_vocab_en.bin` 162,100 B `f674c934…` / 本番 `GET /health` = 200 / `xmoe_rw` `2e852d3` clean | `logs/tmp/s8b2_protect_before.txt` |
| 原本 20 leaf（`s7f_now_*` との diff） | **organ 9 leaf = diff 0 行**。**gguf 11 leaf は size / mtime まで一致**しているが、**shard 1 の inode だけ 1524898 → 1524906**（§4.10.4 の復旧。diff 1 行 / 全文 MD5 は原本一致） | `logs/tmp/s8b2_now_organ.txt` / `logs/tmp/s8b2_now_gguf.txt` |
| 凍結ハーネスとの既知の食い違い | `logs/tmp/gatec_step1/run_gatec_step1.sh` の stage MD5 梯子は `42f4b6aadf80ad7e623da531df9bf42a` を要求するが、`logs/tmp/gatec_step1/stage_strata/engine/strata-split-2-sm75` は `build_sm75` への symlink なので 8b-2 の tap build（`f5b49abf…`）に化けている。**編集禁止のため未更新**＝次回 `--step8a-only` / `--step8b1-only` 実走で stage MD5 項目が不一致で落ちる（そのとき梯子を 1 行更新する） | `run_gatec_step1.sh` の stage 検査と `ls -l` 実測 |

#### 4.10.7 手元実走（2026-12-28 16:18 – 16:59）で確定した台の欠陥 3 点と根治

`python3 out/Strata/tools/l8b2_pilot.py --seat 24:370 --allow-self-hint` を手元シェルで実走した（run dir `logs/tmp/s8b2_pilot/`）。**engine 側のタップは実機で機能した**: stage `f5b49abf…` の boot 下で `tap_files.before = ["l8tap-dim2560-card0.bin"]` が書き上がり、before 14 問は **`pass@1 0.928571`（13 / 14 問）・`thinking_only 0`・`broken 0`**、推論自体は 1 問 6 s 級で速い（`logs/tmp/s8b2_pilot/grade_before.json`）。**落ちた 1 問は `valid-brackets`** で、設問は `valid(s)` を要求しているのにモデルが **`def is_balanced(s)`** と別の名前へ答えた（`resp_before.jsonl` の defs = `['is_balanced']`）ため grader が `why: "no valid defined"`。health は mojibake 0 / control 0 / NaN 0 / non-ASCII 0、before 週は `finish=length`（512 token 打ち切り・`chars 2105`）でコード block 自体は冒頭に出ている、ヒント週は `finish=stop`（467 token）で同じ `is_balanced`。**runner の抽出バグでも文字化けでもなく、関数名约定を守らなかった模型的な取り違え**（`max_tokens` や抽出のせいではない）。

一方で **`tools/l8b2_pilot.py` 側に 3 つの欠陥**が出た。実行順の一次証拠と根治:

| # | 実測症状（run dir の実ファイル） | 一次真因 | 根治 |
|---|---|---|---|
| 1 | `stop_before` / `stop_stage` が `"already stopped"`。stage `8002` は生存し、`boot_hinted` は `waited_s: 0` で生存者へ相乗り（`engine_hinted.log` 末尾は `[guard] 起動を中止しました (rc=64): 起動ポート 8002 は既に別のプロセスが LISTEN しています`、`run_hinted.json` は未作成）、`tap_hinted` は空、`stage_port_cleared = {health: 200, waited_s: 180}`。`8002` が 5070 の枠を握ったままなので `out/run_strata_prod_8010.sh` が起こせず `restore_8010` は 1,800 s で health 0（`8010` 復旧は 16:59 に手元側で 8002 を止めたあと完了） | `boot()` が **`setsid` と `start_new_session=True` を同時に**使っていた。`start_new_session` で子はすでに group leader なので util-linux 2.41.3 の `setsid` は fork して親側が即 exit し、`Popen.pid` は死んだ wrapper だけになる。実測再現（CPU）: `setsid` 単独なら `popen_pid == launcher pid` / `setsid + start_new_session` なら `alive=False`・launcher は grandchild。ログの `engine_before.log:65` `[start] launcher pid=2811511 / server pid=2812094` は握っていた pid と別 | `boot()` から `start_new_session` を除き **`setsid` 単独**へ（`tools/l8b2_pilot.py:425-463`）。**`getpgid(proc.pid) == proc.pid` になるまで最大 3 s 待ち**、wrapper が exit していたら problem を返して fail-closed。`stop()` は pid ではなく **port 実測**（`port_open` / `wait_port_closed`）で判定し、`how` / `launcher_pid` / `killed_pids` / `port_still_open` / `waited_s` を JSON へ残す。生き残りがいるときだけ **この run の `run_before.json` / `run_hinted.json` を argv に持つ process の group 限定**で TERM → KILL（`owned_pids()`・本番 `8010` と旧 `8000` は absolute に触らない）。**`boot_hinted` の前に port が閉じていることと 5070 の free が floor へ戻っていること（`stage_freed`）を必須条件**化。`--restore-wait` は既定 1,800 s → **240 s**、失敗時は `out/logs/prod_8010.log` の末尾 40 行（`tail_file()` / `tools/l8b2_pilot.py:164-175`）を JSON へ残す |
| 2 | `distill[0].tail` = `a delta has to add itself onto whole rows: give --make-base, or --base-bank and --base-idx`（`rc=1`） | pilot の solver 呼び出しに **`--make-base` が無く**、`l8b2_distill.py:748-749` の門で止まっていた（恒等 base bank を切らずに差分を足そうとした） | `distill_argv()`（`tools/l8b2_pilot.py:261-271`）で **`--make-base` を固定**し、`plan()` の `commands.distill` も同じ関数から作る（人が読む予定と実際の呼び出しが二度と離れない）。solver 側の tap 報告（`rows_used` / `pre_cards` / `target_cards` / `problems`）も run JSON へ載せた |
| 3 | 最終 JSON が `"ok": true`（stage 生存・tap_hinted 空・distill 0 本・`restore_8010` health 0 でも）で exit 0 | `ok` は `plan()` で 1 度書かれるだけ、`main()` は最後 `return 0` 無条件。**値の欠落を PASS と区別していなかった** | `judge(doc)`（`tools/l8b2_pilot.py:278-424`、終了の exit は `tools/l8b2_pilot.py:796`）が終了時にすべての約束を数え直す: missing / binary_problems / `8010` 退避 / boot（**`waited_s == 0` は「生存者に相乗り」**、launcher pid とログの不一致も失敗）/ 3 採点週 / **tap の実 record 数と席別件数** / distill の rc と `encode_rc` / apply・rollback の HTTP / stage port が閉じたか / `restore_8010` の health / 母艦 RO / 出荷 MD5。`bail()` は中止理由を doc へ残し、**`ok` は problem 0 件のときだけ true**、`main()` は **`ok` が false なら exit 1**。`tap_stats()`（`tools/l8b2_pilot.py:212-260`）が sweep 前に **record 総数と席別件数**を実 framing（`l8_tap_rules.hpp:43-52` の header、`:184` の `record_bytes = 16 + dim*4`、`:223-228` の 4 × uint32 頭）で数えるので、空 tap は `records_total 0` として FAIL になる |

**検証**（`CUDA_VISIBLE_DEVICES=""`・GPU 実行 0・engine 起動 0・本番 `8010` 非接触・`engine/` 差分 0 行）: `out/Strata/tools/test_l8b2_pilot.py` を **9 → 22 本**へ増やし、`setsid + start_new_session` が pid を失う再現、`boot()` が session leader を返し `stop()` が実際に殺すこと、port が生きている間に free と言わないこと、sweep が自分の run.json を持つ process だけであること、tap record / 席別件数の集計、`--make-base` が予定と実呼びの両方にあること、生存者・空 tap・solver 失敗・`restore_8010` 失敗・母艦移動で `judge()` が problem を出すことを固定して **`Ran 22 tests / OK`**。`test_l8b2_distill.py` は `Ran 35 tests / OK`、`--dry-run` は rc=0 / `missing []` / `binary_problems []` / `--make-base` 入り（`logs/tmp/s8b3_dryrun.json`）。**既存 flake を 1 件発見**（本コミットは触っていない）: `out/Strata/tools/test_l8_contract.py:360` の `MotherReadOnly.test_a_moved_file_is_named` は「size と mtime の 2 件」を要求するが、`SSD-PUTU3C`（**ntfs3**）では遅延の無い書き換えで `st_mtime_ns` が **30 / 30 試行で不変**（`logs/tmp/` 配下で実測）ため 1 件しか出ない。`l8_contract.snapshot_paths()` は dev / ino / size / mtime_ns を見る（`l8_contract.py:468-483`）ので、**同一サイズのまま同じ inode へ在-place で書き換える事故は mtime では検めない**＝mtime 分解能の粗い fs では母艦 RO 検査にこの穴がある（実害は §4.10.4 のような切り替え事故では inode 変化として現れる）。

#### 4.10.8 tier 席のタップ記録（2026-12-28 夜・`records: 0` の一次真因と engine 側根治）

2 周目の手元実走（`python3 out/Strata/tools/l8b2_pilot.py --seat 24:370 --allow-self-hint`）は安全制御がすべて正しく働いた（所要 `348.1 s`・`stop_before` / `stop_stage` とも `stage_freed 10454 MiB`・`restore_8010 health=200 (87 s)`・`ok: false` で fail-closed・母艦 2 shard と出荷バイナリは無傷）。**残る欠陥は「タップが 0 件」の 1 点**に絞られた。一次証拠:

| 疑問 | 一次証拠（実ファイルの 1 行） | 確定した事実 |
|---|---|---|
| なぜ `tap_before` / `tap_hinted` が 64 B ヘッダだけか | `logs/tmp/s8b2_pilot/strata-tp.log:129-131`（`boot_hinted` 側の `:444-446` と `:675-677` にも同一文）: `fnx: l8tap: on: seats=24:370 dim=2560 cards=2 cap=2048 per seat` → `fnx: l8tap: card 0 -> …/tap_before/l8tap-dim2560-card0.bin` → **`fnx: l8tap: layer 24 expert 370 runs off-card: its row of part holds the previous chunk, so the tap records nothing for it`** | **`24:370` は L2 tier 席**。card 席だけを記録する実装だったので記録点を 1 度も通らず、ヘッダ 64 B だけが残った |
| 差分は実際にはどこに載るか | §4.10.1 の確定どおり `LOWRANK_DELTA` の加算は **tier 自身の prompt step**（`engine/src/split/src/l2_pf.cu:2732` = gate/up 直後の `which=0`、`:2741` = down 直後の `which=1`） | **タップできていた席（card）には差分が載らず、差分が載る席（tier）はタップできなかった**という完全なすれ違い。card 席だけが対象の 8b-2 初実装はこの席では原理的に使えない |

**実装点（新規 CUDA カーネル 0・新規 CUDA stream 0・新規 pinned 常駐 0・既定 OFF は `armed()` の 1 分岐で素通り）**。`l2_pf::step()` の 3 箇所に結んだ（呼び出しは `engine/src/split/src/l2_pf.cu:2712` / `:2749` / `:2767`、宣言と契約は `engine/src/split/src/l8_tap.hpp:52-54`）:

| 呼び | 位置 | やること | 同期が安全な理由 |
|---|---|---|---|
| `tier_open(l, tok0, run_card(l), s.topi[xs], P, lane)` | step の最初の GEMM 直前（`l2_pf.cu:2712`） | 席表から「この step が答える席」を選び、pair 表 1 枚だけをホストへ移す | 待つのは lane が写した card 0 の `record_rows` / `record_pairs`（`prefill.cu:2382` / `:2388`）＝**呼び出し側が既に渡した仕事**。まだ enqueue していない仕事を待たない |
| `tier_card(t, s.xin[xs], s.part, s.s5)` | `moe_down_mma`（`:2740`）と `fold_apply`（`:2741-2743`）の間 | **差分を畳む前の母艦自身の答**＝この card の `part` 行（席の down 積の partial）と `xin` の h_pre 行を、step の GEMM stream へ順に積む | stream 自身の順序が「fold 前」「次の card が `part` を潰す前」を決める |
| `tier_close(s.s5)` | t ループ末尾＝step の最後の仕事 | 積んだ写しを landing して record を追記し、pending を閉じる | 前になお残るのは本 step 自身の launch か、過去世に `cudaEventRecord` 済みの `ev_cons`（`:2745`）だけ。**throw した step では呼ばれず、次の step は空から始める** |

- **席の極性**（今回初めて一次確認）: device 側の `run_tier` は **1 = tier が実行**、host 側の `run_card()`（mapped pinned）は **0 = tier が実行**（`l2_pf.cu:109-110`、`take` から同時生成する `:1838`）。tap は **両側から同じ `run_card(l)` を読む**（`engine/src/split/src/l8_tap_rules.hpp` の `seat_answers_on_tier()` / `answered_on_exactly_one_side()`）ので、1 つの席が card と tier で二重に生きることも、どちらでもなくなることもない。
- **card 路は壊していない**: 記録の framing を `l8_tap.cpp:189-215` の `write_rows()` へ 1 本化し、同一 arena 内で `stage_off` を席ごとにずらすだけ。**1 step あたりの pinned 確保は card 路と同じ 1 個**。
- 1 record は「**その card の partial**（差分畳み込み前）」なので、`tools/l8b2_distill.py` の `load_tap_pairs()` が card 別ファイルを `token_pos` で結んで**合計**する（片方だけの token は捨てて半分合計しない＝`kernels.cu:901-907` の card 合計と同じ形）。

**Gate A / Gate B**（ビルドは `CUDA_VISIBLE_DEVICES=""`・GPU 実行 0・実機 0・本番 `8010` 非接触）:

| ゲート | 実測 | 記録 |
|---|---|---|
| Gate A（C++ 単体） | `cpp_tests=52 pass=51 fail=1 build_diag_total=0`・**fail は `card_check_test` のみ**（環境の既存 GPU 要）。`l8_tap_rules_test`（tier 往復ケース入り）は `ok: all l8 tap rules hold`、`zb_cluster_fill_test` は `0 check(s) failed` | `logs/tmp/s8b2b_gateA_cpp.txt` / `logs/tmp/s8b2b_tests/results.txt` |
| Gate A（sanitizer） | `l8_tap_rules_test` / `zb_cluster_fill_test` を ASan + UBSan で 3 回ずつ: `build_rc=0`・`build_diag=0`・`run_rc=0,0,0`・**`asan_ubsan_error_lines=0`** | `logs/tmp/s8b2b_gateA_asan.txt` |
| Gate B（stage 増分ビルド） | `build_rc=0`・警告 0 行・エラー 0 行・**`cuobjdump --dump-resource-usage -arch sm_75` は基準 `logs/tmp/s3i_res.txt` へ差分 0 行**・**シンボル 3,542 件不変**（added 0 / changed or gone 0） | `logs/tmp/s8b2b_gateB.txt`（台 `logs/tmp/s8b2b_gateB.sh`） |
| **新 stage** | **`ef7ce41ca356b0b46c0d004657893b80`**（`out/Strata/build_sm75/src/split/strata-split-2`）。出荷 `443db65350dbde071a851c9350f419be` は不変のまま | 同上 |

**`tools/l8b2_pilot.py` 側の 2 点**（`engine/` とは無関係に 2 周目を止めていた）:

| 症状（実ファイル） | 一次真因 | 根治 |
|---|---|---|
| `l8b2_distill.py` 呼びが `ModuleNotFoundError: No module named 'gguf'`（`rc=1`）で solver が起動しない | pilot が自分の `sys.executable`（`/usr/bin/python3`）で solver を起こした。`torch` / `gguf` があるのは `strata_env/venv` 側 | `resolve_solver_python()` が **`--solver-python` / `$STRATA_SOLVER_PYTHON` / アクティブ venv / 起動 python / desk venv / `PATH`** の順に `import torch, gguf` を probe して選び、JSON へ `tried` と解像度を書き出す。probe は `CUDA_VISIBLE_DEVICES=""` を空にして走らせるので**試走がカードを触らない**。dedupe は `realpath` ではなく `normpath`（desk venv の `bin/python` は `/usr/bin/python3` への symlink なので、realpath では「gguf のある interpreter」と「ない interpreter」が 1 本へ潰れる）。`--dry-run` でも probe し、無ければ `ok: false` |
| `boot_before` の `launcher_pid_log: 2811511` が**前回実行の旧 PID** | `engine_before.log` を truncate せず `"ab"` で開いていたので、前回 launch の `launcher pid=` 行が読めた（`boot_hinted` の `2835300` は一致していた） | `fresh_run_scratch(log_path, tap_dir)` を `boot()` 直前に置き、ログを `"wb"` へ、`tap_*` dir も作り直し。`launcher_pid_from_log()` は**末尾から（reversed）**読む |

**tier tap を実データへ通したから出た 2 つの実装誤り**（`tools/l8b2_distill.py`・RTX 5070 実測で確定。`logs/tmp/s8b2b_gpuB.err` の原文）:

| 症状 | 一次真因 | 根治 |
|---|---|---|
| `ValueError: too many values to unpack (expected 2, got 3)` | `load_tap_pairs()` は (rows, target rows, report) の **3 つ**を返すのに `main()` が 2 つで受取っていた。`--tap` はこれまで main を 1 度も通っていなかった（単体は `load_tap_pairs` を直接呼んでいた） | `tap_input()` を切って `(pairs, report)` に正規化し、main はそれだけを呼ぶ。arity を留める回帰テスト 2 本を追加 |
| `RuntimeError: mm: mat1 and mat2 shapes cannot be multiplied (48x2560 and 640x2560)` | **`ffn()` が転置していた**。母艦の GGUF が語る形は `gate / up = [2560, 640] = [n_model, ff]`、`down = [640, 2560] = [ff, n_model]`（`logs/tmp/s8b2b_distill_synth.json` の `mother.weights`）で、tap の `h_pre` は `n_model` 幅（`engine/src/split/src/l8_tap.cpp:266-271` が `xh` / `xin` の行そのものをを書く）。合成 path は自分の target を自分の `ffn()` で作っていたので転置が黙っていた | 転置を外し、**テンソル自身の input 軸で掛ける**（`ffn()` 頭注へ実測の tensor shape と tier の GEMM 順序を書く）。合成 row の幅も `shapes["gate"][0]` へ。テスト fixture を母艦と同じ軸（`gate [DMODEL, DFF]` / `down [DFF, DMODEL]`）へ直し、軸を直接留める `test_ffn_meets_the_row_on_the_tensors_own_input_axis` を追加 |

**RTX 5070 実測**（3 ガード: `CUDA_VISIBLE_DEVICES=GPU-c0281cc4-c3bb-ffe2-724c-25512b502892` 単独／空き `>= 1536 MiB` で fail-closed／`torch.cuda.set_per_process_memory_fraction(0.06, 0)`）。台は `logs/tmp/s8b2b_gpu.sh` と `logs/tmp/s8b2b_gpuB_retry.sh`。**5070 には本番 `8010`（pid 2837026・8502 MiB）が常駐**しており空きが 1431 – 1875 MiB で揺れるため、**床は下げず**に空き待ちして通した（`try=1 free_mib=1761`）。solver は pilot と同じ解決経路で `strata_env/venv/bin/python`（torch 2.15.0+cu132 / gguf）:

| 実測 | Run A（既知 rank-1 変位・合成活性） | Run B（**tier framing の実 tap**・自蒸留） |
|---|---|---|
| 入力 | 実母艦 2 shard から読んだ `24:370` の `gate / up / down`（IQ2_S / IQ2_S / IQ4_NL・dequant oracle の worst_abs_diff 0.0）、`rows 64` | 同席。**`l8tap-dim2560-card0.bin` + `l8tap-dim2560-card1.bin`**（tier の writer と同じ framing・各 492,352 B・48 record・`dim 2560`・`n_cards 2`・seats `[[24,370]]`）を `token_pos` で結んだ **48 行**（`tokens_dropped 96`・`first_token 1000` / `last_token 1141`・`problems []`） |
| MSE（before → after） | **`9.0608737e-08 → 5.8044431e-08`（`removed_pct 35.94%`）** | **`2.4971222e-03 → 2.4911766e-03`（`removed_pct 0.2381%`）** |
| 1 席の最適化秒 / 検索 | `0.736 s`（`fit_rounds 12`・`fits 972`・`grid_points 9`・rank 1） | `0.564 s`（同） |
| 実測 VRAM | `peak_alloc 171.8 MiB`・`peak_reserved 186.0 MiB`・**card delta `516 MiB`**（`inside_frame_budget true`／budget 768 MiB） | `peak_alloc 171.3 MiB`・`peak_reserved 186.0 MiB`・**card delta `525 MiB`**（`inside_frame_budget true`） |
| `bank_split encode-delta` → `.bank128 + .idx` | `encode_rc 0`・`rows 2`（payload row `12658` + meta row `1000000000`）・`crc_problems []`・読み直し worst_abs `1.819e-12` / rel_l2 `4.762e-08` | `encode_rc 0`・`rows 2`（payload row `12658` + meta row `1000000000`）・`crc_problems []`・読み直し worst_abs `2.328e-10` / rel_l2 `4.609e-08`・`‖ΔW‖₂ 0.8997` / absmax `3.017e-03` |
| 母艦 2 shard の RO | inode `1524906` / `1524897`・size・mtime **diff 0 行** | 同（`mother_unchanged=yes`） |
| 記録 | `logs/tmp/s8b2b_distill_synth.json` / `logs/tmp/s8b2b_gpuA.err` | `logs/tmp/s8b2b_distill_tier.json` / `logs/tmp/s8b2b_gpuB.err` |

Run B の改善が 0.238% と小さいのは **target が母艦自身の記録（自蒸留）**だからで、残差 `2.5e-3` は tier の fp16 GEMM accumulate と Python の fp32 再構成の差であり rank-1 で削れる成分ではない。**得たものは「tier 記録 → card partial 合計 → rank-1 最適化 → `encode-delta` 結晶 → 読み直し」が実データで 1 周した**という事実で、挙動を動かすには教師解法（`--teacher-cache`）またはヒント週の tap を target に差し替える（`tools/l8b2_pilot.py` の step 4 → 5）。

**tier 席ガイド（手元で叩くとき）**: `24:370` は一次ログのとおり tier 席なので **新 stage `ef7ce41c…` ならそのまま記録される**。card 席を指定したときは `fnx: l8tap: layer L expert E answers on a card: the tier holds no row for it` が出、tier 席の最初の行が出たときだけ 1 度 `fnx: l8tap: layer L expert E answers on the tier: its rows come off that step, ahead of the delta fold (l2_pf.cu:2740-2743), one partial per card file` と印字される（`engine/src/split/src/l8_tap.cpp:472-475`）。`--rank` は**既定 1 のまま**にすること（§4.10.1 の meta row 門が「rank ≤ 席数」なので、1 席 1 bank の結晶に rank ≥ 2 は収まらない）。席を増やすには `--seat 24:370,24:371` の形で渡し、solver は席ごとに 1 本ずつ走る。

---

### 4.11 Step 8b-3：1 プロセス無停止のオンライン蒸留と `fold_fired`（2026-12-29）

#### 4.11.1 実行契約（`tools/l8b2_online_idle.py`・推論サーバーを 1 度も止めない）

- 起動済みの 1 台（`--base-url http://127.0.0.1:8002`。`--boot` を付けた週だけ自前起動して最後まで止めない）へ向かう。順路は **表推論 → `POST /v1/l8/tap {action:"rotate"}` で窓を閉じて次窓へ → アイドル窓で RTX 5070（3 ガード）蒸留 → `POST /v1/l2/fold {action:"reload", ledger:...}` の無停止ホットスワップ → 同じプロセスへ確認設問 → ledger なし reload で無停止巻戻し**。エンジン本体の起動・停止はこの runner が 1 回だけやるか、完全に外部任せにする。
- 「再起動 0 回」は `same_process`（pid 一致 / `restarts: 0` / `fold_gen`・`tap_gen` の上昇）で数え、「差分が本当に推論へ載った」は `L2FOLD` status の `fired` / `fired_rows` で数える。`fired` は `k_delta_apply` を起動した回数（`l2_pf.cu:1615-1617` の host 側カウンタ・カーネルではない）、`fired_rows` はその起動が覆った行数。**台帳へ登録しただけの `noted` と、推論で加算された `fired` は別欄**（`sfnx.cpp:239-246`）で、`logs/work.log:20217-20220` が「両方無かったから区別できなかった」という記録。
- **手元実走**（`--seat 24:370 --allow-self-hint --rows 256 --boot`・stage `8fd3c57962655584deff8ed6ba042050`・所要 266.5 s・`logs/tmp/s8b3_online/run.json`）: `pid 2927851` が最初から最後まで同一で `restarts 0`、タップ窓は 0 = 6 行 → 1 = 1,104 行 → 2 = 2,080 行、RTX 5070 蒸留は `rc 0` / `0.734 s` / MSE `1.094e-3 → 8.434e-4`（**-22.90%**）/ `+517 MiB` / `encode_rc 0` / `crc_problems []`、無停止 `reload` は HTTP 200 / `took_ms 64.0` / `gen 0→1` / `noted 1 / nonzero 1 / seats 1 / off 0`、無停止巻戻しは HTTP 200 / `took_ms 1.0` / `gen 1→2` / `restored true`。答は 6 問中 `plain-unit-note` の 1 問だけ 284 → 276 tok へ動き、巻戻し後は 284 tok の**同一文面**へ戻った。**FAIL は `fired: 0 → 0`（`fired_rows 0`）の 1 件だけ**。

#### 4.11.2 `fold_fired: 0` の一次真因（短い prompt は 1 行も stream しない）

- 改版までの `fold_plan()` の候補条件は `l2_pf.cu:1176` の `if (!s.take[i] || s.off[i] < 0) continue;`（添え字 comment は "not streamed: nothing here could add anything"）で、**その pass が slot へ stream する行しか fold できなかった**。ところが tier の常駐席は `s.take[i] = 1` のまま `s.off[i]` が初期値 **-1** を保つ（`:1690` で -1 初期化、`:1788-1801` で resident は slot を買わず `:1999` で `lc.arena + lc.at[i]` を読む）。**熱い席ほど arena に残る**ので、まさに monitoring 対象の `24:370` が候補から落ちる。
- そして 19〜48 token の設問 pass は 1 行も stream しない。Step 3 の実走が自分の印字で示している: `pass 3 of 4 rows x 1 chunks: 3060 experts to card 2 (3060 resident, 0 streamed` に続けて `fold: 0 of 0 streamed rows`、`pass 4 of 62 rows` と `pass 5 of 4 rows` も同じ（`logs/tmp/gatec_step1/run/20261222-133005/s3bon/strata-tp.log:157,160,161,171,172`）。同じ run の 1024-row pass は `10310 streamed` に対して `fold: 7 of 10310`（同 `:153,154`）で、**差分の適用数は stream 行数とロックステップ**だった。
- 手順側の一次ログ: `logs/tmp/s8b3_online/strata-tp.log:602` = `1 streamed row(s) noted as a base plus a difference, 0 refused, 0 checked against the tier's own copies and 1 with no copy at this boundary`（常駐席は page-locked ミラーを返すので `no copy`）、`logs/tmp/s8b3_online/engine_online.log:180` = `fold reload: ok=True gen 1 rows 24576 noted 1 seats 1 nonzero 1 zero 0 fired 0`。**候補 0 → 層カウント `fold_ln[l]` 0 → `k_delta_apply` 未起動（`l2_pf.cu:2865` / `:2877` は `s.fold_ln[l]` が 0 のとき launch しない）→ `fired` 不変**という連鎖で、畳み込みの契約そのものは壊れていない。
- 動いた答 1 件の解釈（**判断**）: `fired 0` なので差分は 1 度も加算されていない。よって `plain-unit-note` の変化は差分の業ではなく、`l2: dyn` の席移動で GEMM が読む行の並びが変わった側（greedy でも残る揺れ。`sampling.note` のとおり engine には seed 欄が無い）と読むのが整合する。対照は `logs/tmp/s8b3_online/resp_confirm_{before,after,rolledback}.jsonl`。

#### 4.11.3 根治（既定 OFF の「席の門」`FNX_PF_DELTA_FOLD_SEAT`・実適用回数の可視化）

- `delta_fold.hpp:72` `seat_free()`（`knob_says` は文字 `1` のみを on と読む）と `:80` `row_is_candidate(seats, taken, off)`。**未設定の式は改版 `l2_pf.cu:1176` と 1 バイト違わない** `taken && off >= 0` で、`1` のときだけ arena 常駐席を候補へ入れる。既定 OFF の経路は 1 分岐のまま。
- 常駐席の基底を tier の store へコピーし直さない: `l2_pf.cu:1160` `arena_base_holds()` が **ep 表と同じ読み口**（`:1999` の `lc.arena + lc.at[i]`＝各 card のスライスを card 順に詰めた幅広行で、`l2_offload.cu:2757` が同じ並びで詰めている）から 1 行だけ D2H し、ミラー路と**同じ `wide_crc`**（同じ `WideGeo`・同じ `gu_len` / `dn_len`）を通して台帳の `base_crc` と照合する。一致したときだけ `fold_at = kArenaBase`（`-2`・`:1220`）にして検証は登録 1 回につき 1 回、不一致は `Digest` で拒否し何も加算しない。`fold_res` は 0 のまま（swap 台帳の 2 行は stream 行だけの話で、`sp.carry_*` を積む側は `:1914` で元から resident を含まない＝台帳の自己照合 `fold_unmatched` を動かさない）。
- 無停止の台帳差し替え `fold_reload_boundary()`（`:3082`）は `fold_at` を -1 へ戻す（`:3089`）ので、**新しい台帳では arena 行をもう一度検証**する（古い基底の上へ新しい差分を載せない）。
- 可視化: `l2_pf.hpp:181` / `:185` と `l2_pf.cu:3076` / `:3078`、`sfnx.cpp:245-246` が `L2FOLD` status へ **`arena_seats`**（最後の plan が arena 席へ差分を載せた数＝門を開けていなければ常に 0）と **`no_mirror`**（基底ミラーが無くて拒んだ stream 行数）を足した。Python 側 `l8b2_online_idle.py:205` `why_still_flat()` は `fired` が動かない理由をこの 2 数で言い表し、両方に応えない stage なら stage が古いと述べる。
- 付随 2 点: (a) タップ窓 2 が `24:370:2080:-32`（`FNX_TAP_MAX_SAMPLES=2048` の席へ 2,080 行）になったのは、tier 窓が **1 件の計画を card ぶんだけ書き出す**ため（`l8_tap.cpp:496`）。`l8_tap_rules.hpp:401` `rows_to_write()` が席の残り分数だけ書き、`left` が負へ行かない。(b) `l8b2_pilot.py:733` の apply 週 boot が `FNX_PF_DELTA_FOLD_SEAT=1` を立て、tap 週は従来どおり fold を付けない（`tools/test_l8b2_pilot.py` の `ApplyingTheDelta` が両側を固定）。
- **Gate B 通过**（`logs/tmp/s8b6_gateB.txt`）: `build_rc 0` / 警告 0 行 / 新規警告 0 行、**`cuobjdump --dump-resource-usage -arch sm_75` は基準 `logs/tmp/s3i_res.txt` へ差分 0 行**、**シンボル 3,542 件不変**（追加 0・改変 / 消滅 0）、`--list-elf` は sm_75 34 / sm_120 35 / sm_120a 1 のまま。**新 stage `0837ca79bfad5d62d62964daf753bc99`**（出荷 `443db65350dbde071a851c9350f419be` は不変）。

#### 4.11.4 Gate A・副次確認 2 点

- Gate A（C++ 単体 + sanitizer・`CUDA_VISIBLE_DEVICES=""`）: C++ 単体 **52 本中 51 pass**（fail は `card_check_test` のみ＝環境の既存 GPU 要・改版と同じ）、**ビルド診断合計 0 行**。門のケースを増やした `delta_fold_parity_test` は **433 checks / 0 failures**、`l8_tap_rules_test` は `ok: all l8 tap rules hold`、`l2_fold_parity_test` と `zb_cluster_fill_test` も 0 failed（`logs/tmp/s8b6_gateA_cpp.txt`）。`l8_tap_rules_test` / `delta_fold_parity_test` / `zb_cluster_fill_test` の ASan + UBSan を 3 回ずつ走らせて **build_diag 0 行 / run_rc 0,0,0 / sanitizer 出力 0 行**（`logs/tmp/s8b6_gateA_asan.txt`）
- 既存 Python（`CUDA_VISIBLE_DEVICES=""`・desk venv）: `test_l8b2_online_idle.py` + `test_l8b2_pilot.py` + `test_l8b2_distill.py` = **122 本 OK / 失敗 0**（`ResourceWarning` は既存テストの open 句の話で判定は不変）。`l8b2_online_idle.py --seat 24:370 --allow-self-hint --rows 256 --boot --dry-run` は `rc 0` / `ok true` / `missing []` / `dry_run_problems []`、`binaries` は `stage_md5 0837ca79…` と `ship_md5 443db653…` が一致、guards は `{uuid 単独, 0.06, 1536, 768}`（`logs/tmp/s8b6_dryrun_idle.json`）。
- **副次 (a) `sha_responses` の差**: `resp_confirm_before.jsonl` と `resp_confirm_rolledback.jsonl` の **本文 sha256 は一致**（`3965c8a6e46fe40b…`・200 文字）で、`confirm_after` だけが 165 文字へ変わっている。`sha_responses` が 3 通で別々だったのは `l8b2_pilot.py:879` が JSONL **全文**の md5（行内の `tag` と `elapsed_s` を含む）を返すためで、本文の差ではない。本文比較は `changed.changed_ids` が受けている。
- **副次 (b) `restoration_rel_l2: 0.0`**: `l8b2_distill.py:889` の `wide` は float32 へ丸めた差分そのもので、bank の payload も float32。読み直しは bit 一致（`restoration_worst_abs 0.0`）で、解いた float64 と float32 payload の差は係数で `2.384e-9`（`distilled.coef` と `crystallized.coef` がともに `-0.45171875`・rel `5.28e-9`・`basis_norm 1.0`）。**退化ではなく float32 表現の下限**で、過去の `2〜3e-8` とは比較基準が違う（`logs/tmp/s8b3_online/distill_24_370.json`）。

---

### 4.12 Step 8b-4 / フェーズ A：複数席同時蒸留・実教師・held-out（2026-12-29）

#### 4.12.1 複数席の命名衝突（一次真因）と席別 `--asset-prefix`

- **衝突していたのは 2 箇所で、どちらも「席」ではなく `--asset-prefix` が葉の名前を決めていた。** (a) 差分 bank の葉は `l8b2_distill.py:664` が plan へ渡す `asset_prefix` から bank_split が切るため、8b-3 の実走は席 24/370 なのに `logs/tmp/s8b3_online/l8b2-0000.bank128` へ収束した（同じ run の manifest だけが `l8b2-l24-e370-r1.manifest` で席を持っていた。こちらは `l8b2_distill.py:897` の `model_id`）。(b) 身分 cut の staging 葉も `l8_fork.py:394-396`（`l8b2_distill.py:921 / :926` から `<prefix>-id` で呼ばれる）で prefix 由来。**base bank 葉・差分 manifest・graduates の 3 箇所は席で別れていた**ので、2 席目を回すと bank と staging だけが前の席の上に書かれる状態だった。
- **engine 側の制約ではない。** 台帳は 1 本の `${L8B2_OUT}` / `${ZB128_L8_OUT}` のまま葉だけを分けられる（`bank128.hpp:1069-1090` `knob_ref_shape` は `${NAME}` と `${NAME}/相対パス` を許し `..` を拒否、解決は `engine.cu` の `resolve_ref`）。よって根治は tools 側だけ: `l8b2_pilot.py:402` `distill_argv(..., asset_prefix="")` に引数を足し、`l8b2_online_idle.py` の `seat_asset_prefix(seat)` が席ごとに `l8b2-<L>-<E>` を渡す。**`engine/` は 0 行、stage は `0837ca79bfad5d62d62964daf753bc99`（§ 4.11 の Gate B）のまま**。
- 席ループの付随 2 点: (a) 開始前に run 配下の `graduates_*.txt` を全部払う（`combine_fold_ledgers` は名前を付けた ledger しか読まないが、死んだ run の葉は次に reload される行なので先に消す）。(b) **どちらかの窓で 0 行の席は solve せず `distill.skipped_seats` へ理由付きで退避**する（`l2: dyn` は稼働中に席を動かすので、1 席の不在で 1 周を落とさない）。ただし **`L8TAP` が報告するのは名を挙げた席のうち先頭 8 席まで**（`src/l8_tap.hpp:81` `kStatsSeats = 8`）なので、9 席目以降は「報告が無かった」旨を理由へ添える（`FNX_TAP_SPEC` 自体は `src/l8_tap_rules.hpp:79 / :82` で 4,096 文字まで＝記録側は 8 席を越えられる）。
- **複数席の同時適用は engine 側は既に通る**（改版のまま確認した事実）: `delta_fold.hpp:1123` `load_src` は台帳の全行を読み、`engine.cu:2356` `fold_source_reload` は probe → `fold_reload_boundary()` → `clear_all()` → 全行を再 note するので、**N 行 = N 席が 1 回の reload で入り 1 回の reload で戻る**。席ごとの基底検証は `l2_pf.cu:1431` `arena_base_holds()` が候補行ごとに通し、`l2_pf.cu:1582` が `fold_arena_seats`（＝載った arena 席数）を数える。タップ側も tier は `l8_tap.cpp:425` の `stage_off` 案分（`kRowsPerNote = 512` を席で割る）、card 側は席ごとに同期してから書くので窓の干渉は無い。

#### 4.12.2 実教師（`--use-reference-teacher` / `--focus-failed`）と held-out（`--eval-set`）

- **`--allow-self-hint` には訂正が入らない。** 渡すヒントは `before` pass の **正解した** 答（`forward["ok_ids"]`）だけで、母艦が既に出来た答をもう一度読ませるだけ。オンライン運用の実経験は「失敗した答がテストや運用者によって直される」ことなので、その形を **各問の `reference` 欄**（`l8_teacher.py:57` の `ITEM_KEYS` に追加、`:116` で空欄拒否）で受け、`--use-reference-teacher` が hinted pass へ渡す。**採点器は `reference` を読まないので、同じ集合の採点は 8b-4 改版前と 1 バイト違わない**。`--teacher-cache` の同一 id が勝つ（後から届いた訂正が優先）。
- **`--focus-failed`** は hinted pass の設問を **`before` で落ちた問だけ**へ絞る（`narrow_items`。`check` / `test` / `max_tokens` は行ごとに残るので採点意味は変わらない）。窓 2 のタップ行は通貨なので、直らない答へ使わせるのではなく訂正のある答へ使う。教師が失敗問を 1 つも覆っていない場合は `hint.focus_failed.covered = 0` と `warning` を出す（self-hint だけで付けると、これが正直な答えになる）。
- **`--eval-set`** は reload **直前** / swap 後 / 巻戻し後の 3 度採点し、`shift_row()` が経験集合と held-out の `before → after` を並べて `delta`・`fixed_ids`・`broke_ids`・`improved`・`regressed` を出す。**FAIL にするのは held-out 側の劣化と破綻増だけ**（`judge()` は `doc["shift"]["problems"]` を集める）。経験集合は「覚え直した」では成果と言えず、**held-out はタップにもヒントにも出ていない設問**なので、そこが下がるなら差分は練習の反復にすぎない。
- **新設 2 集合（既存 `l8_bench_coding.jsonl` は不変）**: `tools/l8_bench_online_exp.jsonl` 12 問（経験用＝`scan-brackets-strict` / `merge-intervals-touching` / `topo-order-cycle` / `lru-ttl-store` / `calc-expr-floor-div` / `norm-path-hands` / `rate-window-allow` / `parse-duration-ordered` / `word-topk-stable` / `levenshtein-capped` / `rotated-array-find` / `grid-steps-around-walls`）と `tools/l8_bench_online_heldout.jsonl` 12 問（`rle-roundtrip-counts` / `paren-longest-keep` / `jump-can-reach` / `anagram-biggest-group` / `stream-median-two-heaps` / `number-literal-parse` / `matrix-spiral-order` / `ip-split-count` / `set-bit-total-range` / `paren-depth-score` / `subset-sum-divisible` / `kv-line-fields`）。`l8_teacher.py:45-50` の `SETS` に `online_exp` / `online_heldout` を足し、`--set` で読める。**全 24 問が自己完結 Python で、`reference` が自分の `check(ns)` を通し、各問の「ありそうな誤答」は 24/24 拒否、prose のみも 24/24 拒否**（`tools/test_l8_bench_online.py` 9 本。誤答ダミーは `l8_teacher.py:92` が未知の鍵を拒否するため集合ではなくテスト側に載せてある）。

#### 4.12.3 推奨 4 席 / 8 席（一次根拠）

- **コード設問で実際に増えた発火順**（`tools/l8_heat.py --routes logs/tmp/gatec_step1/run/20261228-104405/s8b1/routes_before.bin --routes-after …/routes_after.bin --hint-mother …/hint_mother.json --top-k 16 --dry-run` → `logs/tmp/s8b7_heat.json`。`FNX_ROUTE_FILE` の実回数差）: **`24:370` +3,892 / `40:449` +3,530 / `8:370` +3,404 / `40:141` +3,391 / `27:311` +3,338 / `44:402` +3,233 / `3:78` +3,086 / `15:494` +3,064**（次点は `11:311` +3,029）。1 席あたり `est_kib 1,998.4`。
- **tier / arena の側は `l2: dyn` の印字で分かった。** `l2: dyn: dry-run: first picks` は **arena の外側で熱い席**だけを書く（内側の常駐席は候補にすら出ない）。`logs/tmp/s8b3_online/strata-tp.log` での出現回数は `l27/e311` **94**・`l40/e141` **26**・`l44/e402` **8**（例 `:168` = `first picks: l27/e311 110 -> victim l17/e308; …`）で tier 側、`l24/e370` / `l40/e449` / `l15/e494` / `l8/e370` / `l3/e78` は **0 回**＝arena 常駐席。**常駐席へ差分を載せるのが § 4.11 の `FNX_PF_DELTA_FOLD_SEAT`** で、8b-3 の実測（`logs/tmp/s8b3_online/run2.json`）は窓 1 = 1,106 行・窓 2 = 2,048 行がすべて `tier_records`、`arena_seats 1`・`fired 160`・`fired_rows 160`・`no_mirror 0`・`took_ms 66.0`・再起動 0 回だった。
- **推奨 4 席 `24:370,40:449,27:311,15:494`**（層 15 / 24 / 27 / 40 へ散らし、常駐席 2 と tier 側 2 を混ぜる）。**推奨 8 席 `24:370,40:449,8:370,40:141,27:311,44:402,3:78,15:494`** ＝上の 8 件そのもので、同時に **報告の上限 8 席**（`src/l8_tap.hpp:81`）でもある。9 席以上は記録できるが窓の報告が 8 席までなので、 runner は 0 行の席を「発火 0 回」と「報告なし」を分けて書く。

#### 4.12.4 RTX 5070 4 席連続蒸留（実測・3 ガード・8010 稼働中の空き枠）

`logs/tmp/s8b7_gpu4.py` が **オンライン runner と同一の呼び出し**（`pilot.distill_argv` → `pilot.sh` → `l8b2_distill.py`、既定 rank 1、`--rows 256`、席別 `--asset-prefix`）で 4 席を連続して回す。3 ガードは `l8b2_distill.py:112-140` が持つ（UUID 単独固定・空き `>= 1,536 MiB` fail-closed・`set_per_process_memory_fraction(0.06, 0)`）。

| 席 | 活性 | rc | encode_rc / crc | MSE 前 → 後 | 除去 % | 1 席秒数 | 実測 card 増分 | 読み直し rel_l2 |
|---|---|---|---|---|---|---|---|---|
| `24:370` | 実タップ（8b-2 残置 555×2 / 1,045×2 から 69 行） | 0 | 0 / `[]` | 9.9656e-04 → 7.4621e-04 | 25.12% | 20.20 s（fit 0.646 s） | 517 MiB | 3.26e-08 |
| `40:449` | 合成 256 行 | 0 | 0 / `[]` | 1.0166e-07 → 6.2447e-08 | 38.57% | 20.43 s（fit 0.889 s） | 533 MiB | 4.17e-08 |
| `27:311` | 合成 256 行 | 0 | 0 / `[]` | 9.1417e-08 → 5.6931e-08 | 37.72% | 20.11 s（fit 0.723 s） | 533 MiB | 5.03e-08 |
| `15:494` | 合成 256 行 | 0 | 0 / `[]` | 8.8581e-08 → 5.4701e-08 | 38.25% | 20.73 s（fit 0.898 s） | 533 MiB | 8.89e-09 |

- **衝突 0 件**: 葉は 8 本（bank 4 ＋ `.idx` 4）で全部別名（`l8b2-<L>-<E>-0000.bank128[.idx]`）、manifest と graduates も席ごとに別。**結合台帳 `logs/tmp/s8b7_gpu4/fold_source_online.txt` は 4 行**で、各行が `layer= expert= row= tag=LOWRANK_DELTA bank=${L8B2_OUT}/… base=${ZB128_L8_OUT}/… digest=<16 桁>` の形（`delta_fold.hpp:933` `parse_src_line` の鍵の白名单と `bank128.hpp:1093-1108` の `${NAME}/相対パス` 契約を Python 側で照合して通過）。base 葉は身分 cut が切る名前で `l8b2-<L>-<E>-id-l<L>-r<ROW>-0000.bank128`。
- **母艦 2 shard の inode / size / mtime は走事前後で一致**（`s8b7_gpu4.json` の `mother_before` == `mother_after`）、`mother_ro` は 4 席とも `[]`。
- **4 席ぶんの壁時刻は 81.47 s**（脚本全体で `took_s 83.1`）で、run の終了時に sweep が **24 本 を 1,160,993,298 B 削除**（差分 bank 4 × 128 MiB 級・base bank・staging・`work/*.safetensors`）。残るのは検証ログとメタ JSON（manifest / plan / hint / graduates / `fold_source_online.txt`）だけ。
- 3 席の絶対 MSE が `1e-8` 級で `24:370` の `1e-3` 級より 4〜5 桁小さいのは、**実プロンプトの活性が揃っている席が `24:370` だけ**で、その他は既知 rank-1 変位の合成活性だからだ（**除去 % は 25.12 / 38.57 / 37.72 / 38.25 で order は変わらない**）。実 tap は `24:370` にしか存在しない（他の席はこれまで一度も arm されていない）ので、**フェーズ A の実機 1 周で 4 席ぶんの実活性が初めて揃う**。
- **束ね方は 1 席 rank 1 × N 席**（N 台帳行）で回した。engine の rank 上限は**席数ではなく 1 asset の basis 行**で、`delta_apply.hpp:44` `DA_RANK_MAX = 8`、`delta_fold.hpp:97` が `FNX_PF_DELTA_FOLD_RANK` を 1..8 へ clamp し、`:469` は 1..8 を外れた basis を拒否、`l2_pf.cu:1552` は tab へ 8 個までコピーする。**よって 1 席 rank 2 / rank 4 も engine 変更なしで合法**（`l8b2_distill.py` の `--rank` は fold 側 1..8、encoder 上限まで通る）。ただし差分 bank は 1 席 1 行のまま（`bank_split` の plan は `asset_prefix` ごとに席を切る）なので、4 席を 1 asset へ束ねる形にはならない。**8b-4 の実走は 4 席すべて rank 1**（各席 JSON の `rank_cap_fold: 8` が fold の上限）。次項の 1 周で実活性が揃うので、`--rank 2` / `--rank 4` の比較はそこでやる。

### 4.13 Step 8b-4b：教師ペアリングの混線根治と「どこで効くか」の一次確定（2026-12-29）

フェーズ A の実走（`logs/tmp/s8b8_online/run.json`・`ok: true` / 再起動 0 / `fired 528`）は配管として通ったのに、正答率が **`experience 6/12 → 6/12`・`held_out 7/12 → 7/12`（改善 0）** だった。本节は その一次真因を 1 本に絞って根治し、あわせて **差分が実際に効く経路**・**`arena_seats` の正しい読み方**・**`--rank` の実測上限** を engine の実 line 番号と RTX 5070 の実測で確定した段。**`engine/` は 0 行のまま stage `0837ca79bfad5d62d62964daf753bc99`（§4.11 の Gate B）を維持**している。

#### 4.13.1 混線の一次真因（ヒントは prefix・窓を跨いだ `token_pos` 衝突）と `--tap-pairs`

- **ヒントの配置は prefix で正しい。** `l8b2_pilot.py:629-630` が `"Reference solution:\n<解>\n\nStudy the reference, then answer the task yourself.\n\n<task>"` を **問題文の前**へ置く（`l8_teacher.py` は `--system` を先頭・item の `prompt` を其后に並べる）。因果マスク上、ヒントの情報はその後の task token に届く。ただし **task 領域の `token_pos` がヒント長 $H_q$ だけ丸ごと上がる**。
- **旧ペアリングは窓を 1 本ずつしか持たなかった。** 改版まで solver は「窓 1（素 12 問・1,104 行）の tap」と「窓 2（hint 6 問・2,090 行）」を **`token_pos` の整数だけで重ねていた**。窓は問題で区切られていないので **A 問の token_pos と B 問の token_pos が同じ整数**になり、実測は 4 席とも `seat_records_total 1,136〜1,334` に対し `seat_rows 87〜96`・`tokens_dropped 814〜1,096`。**別々の質問の `h_pre` と `h_post` が同じ行として最適化されていた**のが改善 0 の一次真因で、$H_q$ は問ごとに違うので単一の shift では直せない。
- **根治 1（採取）**: `l8b2_online_idle.py` は `--align-per-item`（`--focus-failed` 時に自動）で **1 問 1 窓の対**を採る。失敗問 $q$ ごとに「素の $q$」を 1 窓 → `L8TAP rotate`（実測 1〜3 ms）→「prefix に reference を置いた $q$」を次窓 → rotate。**各窓の先頭がその問いの始まり**なので問をまたぐ `token_pos` 衝突は 0 になる。窓の割当は `pairs_doc` に残り、cap（`FNX_TAP_MAX_SAMPLES`）で落ちた失敗問は `over_cap` と `uncovered`（`chosen` ベースで再計算）に正直に出る。
- **根治 2（結合）**: `l8b2_distill.py --tap-pairs <json>` は各ペアを **suffix 整列**で結ぶ。plain 側の prompt 末尾から hinted 側の prompt 末尾へ写るオフセットを、tap に載る実 token 数と行の存在範囲から探索し、**同じ質問トークン列の 1 対 1**だけを連結して 1 本の `(X_pre, Y_target)` にする。JSON には `alignment_mode: "per_item_suffix"`・`aligned_pairs`・`per_item_rows`（`shift` / `rows` / `first_token` / `last_token` / `question_tokens`）・`tokens_dropped`・`skipped_pairs` が出る。
- **実データで分かった限界（正直な記録）**: 連続した band では **row count では shift を区別できない**。実 tap（plain 86 token 相当）で shift 0..8 を走らすと **各 shift で 69 行が揃った**（`logs/tmp/s8b9_gpu/summary.json` の `shift_profile`）。したがって整列の根拠は **端点の `prompt_tokens` 差分**であり行数ではない。オフセットが絞れない pair は無理に足さず `skipped_pairs` へ落とす（単体 `test_a_search_finds_the_column_a_partial_window_hides` / `test_a_shift_the_search_cannot_reach_is_skipped_and_said_out_loud` / `test_a_contiguous_hinted_band_keeps_the_endpoints_nominal_shift`）。

#### 4.13.2 差分が畳めるのは prefill 側だけ（`l2_dec.cu` の fold 印字 0 件）

- **tap が書くのは 2 経路のみ**: `prefill.cu:2411`（card 席）と `l2_pf.cu:2843 / :2876 / :2895`（tier 席）。**生成トークン（decode）の行は存在しない。**
- **fold も prefill の tier step のみ**: `fold_apply` / `fold_apply_chan` / `fold_apply_plane`（本体 `l2_pf.cu:1609 / :1624 / :1635`、`++s.fold_fired` は :1615）の呼び出し元は `l2_pf.cu:2865 / :2870 / :2871 / :2877 / :2878 / :2879` の 6 箇所だけで、card 側 FFN（`prefill.cu:2401 moe_down_mma` 付近）には fold が付かない。
- **decode 側は差分を畳まない**: `engine/src/split/src/l2_dec.cu` を `grep -c -iE "fold|delta"` すると **0 件**（`l2_dec.hpp:1-13` は tier card の decode 役割を述べるのみ）。**＝ `LOWRANK_DELTA` が効くのはプロンプト読込み（prefill）だけ**。いま tap が採っているのも同じ経路なので teacher / solver の対象は推論側と整合している。**生成中の活性から生成自体を直す**には `l2_dec.cu` 側の tap と fold 追加（C++ 変更＋Gate A/B）が必要で、**本次元は未実施**（設計上の次候補として記録）。
- **これは 2026-12-29 時点の上程**。同じ日の §4.14.2 で **decode 窓（down 帯）にも畳めるようにした**（stage `1230bff3…`）。
  tap の方は今も prefill の 2 経路のみで、生成トークンの行は tap に存在しない。

#### 4.13.3 `arena_seats` の正しい読み方と s8b8 の `arena_seats 2/4`

- `arena_seats` は **「差分が適用される席数」ではない**。`l2_pf.cu:1266` の `const bool resident = s.off[i] < 0;`（tier がその行自身の bytes の上で動いている＝arena 常駐）で 2 分かれし、**resident は arena の行を 1 回読んで digest 照合し、其上に立つ**（`arena_base_holds()`：`l2_pf.cu:1160`、呼び出し `:1431`、base は動かず `++seat_folds`：`:1527`）。**非 resident は host 側の base を連れて来て同じ差分を適用する**（`s.fold_res[i] = 1; ++fp.fold_delta`：`:1530-1531`）。`s.fold_arena_seats = riding ? seat_folds : 0`（`:1582`）は **最後に通った plan の resident 席数**で、`l2: dyn` が席を動かせば同じ reload の中でも変わる。
- 拒否されるのは (a) tier がその pass でその席を走らせていない（`delta_fold.hpp:81 row_is_candidate(seats, taken, off)`）、(b) `arena_base_holds` の照合失敗（arena を出た／読込み失敗 → `Why::NoMirror`、arena が別 bytes を持っている → `Why::Digest`：`:1167-1171` と `:1207-1211`）、(c) rank / width / payload の門。**card 席・arena 外席でも差分は適用されうる**（base 旅行ぶんの cost が pass に載る）。
- **したがって適用の証拠は `noted / nonzero / fired`**（`arena_seats` はその下準備の内訳）。s8b8 実測: `apply` 応答 `arena_seats 0 / noted 4 / bases 4 / nonzero 4 / fired 0 / took_ms 380`、直後の status `arena_seats 2 / fired 528 / fired_rows 528 / no_mirror 0`、巻戻し `noted 0 / bases 0 / 1 ms`。ログ `logs/tmp/s8b8_online/strata-tp.log:394`「4 streamed row(s) noted … **1 checked against the tier's own copies and 3 with no copy at this boundary**」が resident 1 / 非 resident 3 の内訳そのもの（`engine_online.log:237` が reload、`:366` が `fired 528`）。
- **`l2: dyn` の身分印字は読めるが限界がある**: `l2_offload.cu:3553-3566` の dry-run は「**arena 外の hottest** を **arena 内の coldest**（victim）と入れ替える」で、`first picks` 行に載るのは**毎回先頭 5 件だけ**。s8b8 ログ 84 行で **`l27/e311` は pick 51 回・victim 0 回**（`l36/e311` 19 回、`l40/e141` 7 回）＝**arena 外（旅行側）で安定**。`24:370 / 40:449 / 15:494 / 8:370 / 44:402 / 3:78 / 11:311 / 32:260` は **pick 0・victim 0** で、**このログから常駐は確定できない**。実名で victim に出たのは `l17/e25`（6 回）・`l17/e354`（5 回）・`l0/e50`（5 回）など層 0 / 1 / 2 / 17 の冷席。counts 印字（`:3549-3552`）は `3060 experts resident` で一定（arena が常駐させるのは全 15,541 席のうち 3,060 席）。

#### 4.13.4 `--rank` の実測上限（1 席 1 bank は rank 1）と RTX 5070 実測

- engine 側の門: `delta_apply.hpp:44` `DA_RANK_MAX = 8`、`delta_fold.hpp:96-97` が `FNX_PF_DELTA_FOLD_RANK` を 1..8 へ clamp、`l2_pf.cu:1550` は `j < rank && j < DA_RANK_MAX`（超過は `Why::RankOver`）。encoder 側は `DELTA_RANK_MAX = 64`（`delta_decode.hpp:62`）。
- **実運用の上限は結晶化側が握っている**。`--make-base` が切るのは *その席 1 行* の identity base で、`bank_split encode-delta` は low-rank basis を **bank の meta row** へ置くため、meta は payload 1 行ぶんの幅しかない（`bank_split.hpp:2475` が `payload_bytes = count × row width`、`bank128.hpp:1726-1731` が meta row を payload の範囲へ bounds する）。**よって 1 席 1 bank は rank 1 が上限**。
- **RTX 5070 実測**（3 ガード・`8010` 稼働中の空き 2,074 MiB・実 24:370 重み・実 tap を suffix 整列 2 pair で結合。`logs/tmp/s8b9_gpu/summary_before_early_refusal.json`）:

| rank | 結果 | aligned / rows | MSE before → after | 除去 % | fit 秒 | card 増分 | `encode_rc` | 読み直し rel_l2 |
|---|---|---|---|---|---|---|---|---|
| 1 | **`rc 0`・bank 結晶化** | 2 pair / 96 行（dropped 166） | `1.0215e-03 → 7.8101e-04` | **23.55%** | 0.626 s | **519 MiB** | 0 | **1.97e-08** |
| 4 | fit まで進んでも結晶化で拒否 | 同上 | —（`removed_pct` 37.48% とのみ実測） | 37.48% | 3.09 s | 639 MiB | 走らず | — |
| 8 | 同上（768 MiB 予算も超） | 同上 | —（`removed_pct` 46.23% とのみ実測） | 46.23% | 6.00 s | **799 MiB** | 走らず | — |
| 9 | 同上（fold cap 8 を越える） | 同上 | —（`removed_pct` 47.35% とのみ実測） | 47.35% | 7.26 s | 919 MiB | 走らず | — |

rank 1 以外の `before_mse` / `after_mse` が表に無いのは、その 3 本が結晶化の拒否で report JSON を残さずに終わっているためで、**実測に残っているのは stdout の `l8b2: removed_pct = …` / `seconds` / `card_used_delta_mib` の 3 行**（`logs/tmp/s8b9_gpu/summary_before_early_refusal.json` の `problems` に逐語で残置）。**早期拒否を入れた同じ setup での更新再走**（`logs/tmp/s8b9_gpu/summary.json`・空き 2,076 MiB）は rank 1 が `rc 0` / fit 0.626 s / MSE `1.0215e-03 → 7.8101e-04`（-23.55%）/ **card 増分 520 MiB**（上の 519 MiB と 1 MiB 只差し）/ `encode_rc 0` / rel_l2 1.97e-08 を再現し、**rank 4 / 8 / 9 は各 0.2 s で card に触れずに拒否**された（`problems []`）。fit が rank を追うほど除去率が上がる（23.55 → 37.48 → 46.23 → 47.35%）一方で VRAM も上がる（519 → 639 → 799 → 919 MiB）ので、**768 MiB の枠に収まるのは rank 1〜4 まで**、そして **結晶化できるのは rank 1 のみ**という二重の上限になる。

- **高 rank は「1 席に 1 本」では使えない**。**`l8_fork.py --seats` で N 席 1 bank（N 行）を切り、`--base-bank` / `--base-idx` を渡す**運用だけが現行 engine で通る（1 bank に N 行あれば meta に N 個の basis が載る）。そこで **tools 側に早期拒否**を入れた（`l8b2_distill.py:969-982`）：`--make-base` ＋ `--rank > 1` を **guard・mother read・fork より前**で止め、`--rank 1` と fork による高 rank 化の両方の出口をメッセージで案内する。card に触れる前に答えることは単体で固定（`test_l8b2_distill.py::test_make_base_above_rank_1_is_refused_before_the_card_and_the_mother`）。**当面の推奨は「1 席 rank 1 × N 席（N 台帳行）」**（§4.12.4 の 4 席実測と同一形）。

#### 4.13.5 推奨席（heat × `l2: dyn` の身分印字）と次回 1 周

- 8b-4 が采った **`27:311` は arena 外（旅行側）で安定している席**（pick 51 / victim 0）と確定したので、次周の 4 席は **heat 上位かつ `first picks` に 1 度も出ない席**へ置き換える: **`24:370, 40:449, 8:370, 44:402`**（層 8 / 24 / 40 / 44 へ分散）。**8 席**は **+ `3:78, 15:494, 11:311, 32:260`**（heat 上位 8 件そのもので、`l8_tap.hpp:81` `kStatsSeats = 8` ＝窓報告の席上限と一致）。heat 数値は `logs/tmp/s8b7_heat.json`（`FNX_ROUTE_FILE` の実回数差：`24:370 +3,892 / 40:449 +3,530 / 8:370 +3,404 / 40:141 +3,391 / 27:311 +3,338 / 44:402 +3,233 / 3:78 +3,086 / 15:494 +3,064 / 11:311 +3,029 / 32:260 +2,808`）。
- ただし **4 席が全席 arena 常駐かどうかは稼働ログでしか確定できない**（上の pick/victim は先頭 5 件しか出ず、常駐 3,060 席の割当は pass ごとに動く）。 runner は `arena_seats` / `no_mirror` をそのまま書き、**apply 後 `noted / nonzero / fired` が 4 席ぶん動いたか**（status の `fired` と `fired_rows`）を数える。`fired` が増えない週は `why_still_flat()`（§4.11.2）が `arena_seats` と `no_mirror` の 2 数で理由を述べる。
- 次回 1 周（新 run dir・実教師・失敗問集中・held-out 同時評価・rank 1）:

```bash
python3 out/Strata/tools/l8b2_online_idle.py \
  --seat 24:370,40:449,8:370,44:402 \
  --coding-set out/Strata/tools/l8_bench_online_exp.jsonl \
  --eval-set out/Strata/tools/l8_bench_online_heldout.jsonl \
  --use-reference-teacher --focus-failed --per-item-cap 6 \
  --rank 1 --rows 256 --boot \
  --out-dir logs/tmp/s8b9_online --json-out logs/tmp/s8b9_online/run.json
```

### 4.14 Step 8b-5：`rank 4` の束ね結晶化と decode 窓への差分適用（2026-12-29）

§4.13 で混線を塞いだあとのフェーズ A-2 も **正答率の改善は 0**（`experience 5/12 -> 5/12`）だったのに、実発火自体は `arena_seats 3/3`・`fired 720` で出ていた。残る壁は (a) **容量**（1 席 1 bank の `rank 1` × 3 席）と (b) **経路**（コード本体を書いている数百トークンの decode が素の母艦）で、(a) は `85ec5719c`（Python のみ・`engine/` 0 行）、(b) が本コミット（C++ 最小）にあたる。

#### 4.14.1 (a) 母艦 48 層の量子化型と `8:370` の `Q2_0`、4 席 1 bank × `rank 4`

- **`ggml_type` の全数点検**（ヘッダメタのみ・本体展開なし。`logs/tmp/s8b10_census48.json`）: 48 層の `ffn_down_exps` は **IQ4_NL（type 20）39 層 / Q2_0（type 42）9 層**、`ffn_gate_exps` / `ffn_up_exps` は 同型ペアで **IQ3_XXS 17 / IQ2_S 20 / IQ3_S 10 / IQ4_XS 1** 層。**Q2_0 の down は層 1, 8, 10, 12, 13, 20, 21, 30, 36**。
- **`8:370` の `AttributeError: type object 'GGMLQuantizationType' has no attribute 'Q2_0'`** は venv の `gguf` が llama.cpp の type 42 をまだ名前解決できないためで、**落ちる理由はそこではない**。tier は `down` を **32 値ブロック**で切る（`engine/src/split/src/expert_fill.hpp:156`）のに対し **Q2_0 は 1 ブロック 64 値（QK2_0 = 64）** なので、FF 幅 640でも identity 行が 1 本も切れない。→ `tools/l8_fork.py:417-428` が card・mother read・fork より前に **型名とブロック値を名乗って終了**し、`l8b2_distill.py` / `l8b2_online_idle.py` はそれを `ok: false` の problem（`--dry-run` では `bundle.can false`）として返す。9 層は**結晶化以前に tier がスライスできない層**として白名单側で確定した。
- **N 席 1 bank 束ね**: `l8_fork.py --seats` が N 席を 1 本の multi-row base bank へ束ねると、meta row の幅は payload 1 行のまま**rank は bank の行数 `min(N, 8)`**（`delta_apply.hpp:47 DA_RANK_MAX = 8`）まで合法になる。`l8b2_distill.py` / `l8b2_online_idle.py` は `--rank 2 / 4`（または `--bundle-seats`）でこの経路に入り、早期拒否は「**1 席なら `rank <= 1`、束ね N 席なら `rank <= min(N, 8)`**」に整合させた。
- **RTX 5070 実測**（3 ガード・`8010` 稼働中の空き枠・`logs/tmp/s8b10_gpu_summary.json`）: **`24:370,24:371,24:372,24:373` の 4 席 1 bank・`rank 4`** → `solver_rc 0` / **MSE 除去率 -65.30%** / `card_used_delta_mib 638`（予算 768 内）/ `encode_rc 0` / `crc_problems []` / 結晶台帳 4 行すべて `parse_src_line` と `${...}` 参照契約を通過（`ledger_problems []`）。
- **`--distill-code-tokens`**: 失敗問ごとに `[質問 + 正解コード]`（plain 窓）と `[ヒント + 質問 + 正解コード]`（hinted 窓）を 1 問 1 窓で対採取して suffix 整列する。**コード本体を書いている区間の活性まで蒸留対象**になり、`max_tokens=1` の教師強制 prefill なので追加コストはほぼ 0。既存の「質問のみ」対はそのまま残る（後方互換）。

#### 4.14.2 (b) 同じ差分を decode 窓へ（本コミット・`engine/` 5 ファイル）

- **一次確定**: decode round は `l2_dec.cu:340-353`（共有 stream 側）と `:508-520`（card 別 stream の batch 既定側）で `moe_gate_up` → `moe_down` → **答えコピー**（box の `l2_y_out` への `cudaMemcpyAsync`）を 1 本の stream に積む。down の答えは `g.part` / `cd.bpart`（`[ROWS][N]` の float）で、**その形は prefill が fold する down 帯（`delta_fold.hpp band_dn`）と同一**。ただし `k_moe_down` は h = silu(gate)*up を共有メモリで組んで捨てる（`moe.cuh:611-617`）ので、窓は自分の h16 を持つ必要がある。
- **実装**（**新規 CUDA カーネル 0・新規 stream 0・新規 pinned 常駐 0**）:
  - `l2_dec.cu:181-208 fold_window()` — down GEMM の直後・答えコピーの直前に `swiglu_h16`（`moe_mma.cuh:526 k_swiglu_h16`。prefill が `l2_pf.cu:2877` で使うのと**同一 kernel・同一 `silu_`**）で h16 を作り、`l2::pf::dec_fold_apply()` を呼ぶ。指すのは**同じ帯・同じ表**なので、`L2FOLD reload` と巻戻しで prefill と decode が**同じ世代で同時に**切り替わる。
  - `l2_pf.cu:3146-3203` の `dec_fold_wanted` / `dec_fold_apply` / `dec_fold_fired` / `dec_fold_fired_rows` — 台帳はプロセス単位の 1 組の device 表（`fold_tabs` / `fold_chan_tabs` / `fold_plane_tabs` / `fold_bad` / `fold_band`）なので、**二重ロードも二重 VRAM も無い**。加算自体は既存 `delta_apply_launch`（`k_delta_apply`）をそのまま呼ぶ。
  - **job 記録のレイアウト差**: box の `Job`（`kernels.hpp:19-24`・`out[]` は byte 72）と kernel が読む `BigJob`（`:33-38`・`out[]` は byte 264）は別物で、`Job` を `BigJob` の位置で読むと**別レコードの答え行**に当たる。窓の行は `l2_dec.cu:164-179 upload_fold_jobs()` で拡幅し、レイアウトは `l2_dec.cu:39-41` の `static_assert`（`MAXT <= PF_JOB` と `offsetof(BigJob, y)` / `out`）がビルド時に固定する。
  - **既定 OFF**: `g.fold_dec = l2::pf::fold_armed() && FNX_PF_DELTA_FOLD_DEC != 0`（`l2_dec.cu:748`）。fold を組まない run（出荷 `8010` を含む）は h16・拡幅表の**確保自体が発生せず**、round あたり bool 1 回の分岐だけ。fold を組んでいても `dec_fold_wanted(layer)` が false の層は swiglu も launch もしない。
- **`dec_fired` の観測**: `L2FOLD status` の列の末尾（`no_mirror` の後・`took_ms` の前）へ **`dec_fired` / `dec_fired_rows`**（`sfnx.cpp:251-252`）。数え方は `fired` / `fired_rows` と同一規則（低ランク launch 1 回に 1、被覆行数をその横）で masked / plane は数えない。`server.py` の `_l2_parse`（`:1764`）は汎用 k=v 走査なので**サーバー側は無変更**で流れ、`l8b2_online_idle.py` の `run.json["fired"]` に **`dec_delta` / `after_dec_fired` / `after_dec_fired_rows` / `dec_problems` / `dec_reported`** として prefill 側と並ぶ。**列を持たない旧 stage は "not reported"**（`dec_reported: false`）で、失敗としては扱わない。
- **適用範囲の正直な限界**: decode 窓が畳めるのは **down 帯だけ**。gate|up 帯の加算には窓の token 活性（box の q8_1 `x_q8`）が必要で、`DeltaBand` の `x` には q8_1 を読む口が無い（f16 / f32 のみ）。よって**prefill の答えは両帯、decode の答えは down の項**を載せる。tap の方はいまも prefill の 2 経路のみ（§4.13.2）で、生成トークンの行は tap に存在しない。
- **Gate A**（完全直列・`logs/tmp/s8b12_gateA_cpp.txt` / `logs/tmp/s8b12_gateA_asan.txt`）: C++ 単体 **52 本中 51 pass**（fail は環境既存の `card_check_test` のみ＝GPU 要）・**ビルド診断合計 0 行**。`delta_fold_parity_test` は **465 check / 0 failures**（decode 窓の節を新設し、(1) 圧縮 row 番号でも kernel の記録と box の記録が同じ float に着くこと、(2) `Job` と `BigJob` の `out[]` が byte 72 / 264 で別レコードを読む罠、(3) `ok = 0` 席と係数ゼロ席が母艦答えをそのまま維持＝巻戻しの契約、(4) rank 4 席がNearly 全答え行を動かすこと）。ASan + UBSan を 3 本 × 3 回直列で **sanitizer 0 行**。
- **Gate B**（`nice -n 19 ninja -j 2` 増分・`logs/tmp/s8b12_gateB.txt`）: **警告 0 行 / error 0 行**、**`cuobjdump --dump-resource-usage -arch sm_75` は基準 `logs/tmp/s3i_res.txt` へ差分 0 行**、**シンボル 3,542 件不変**（追加 0・改変 / 消滅 0）、`--list-elf` は sm_75 34 / sm_120 35 / sm_120a 1 のまま。**新 stage `1230bff38f0ca4d0d66490afd2e9f704`**（出荷 `443db65350dbde071a851c9350f419be` は不変・差替なし）。
- **検証**（すべて `CUDA_VISIBLE_DEVICES=""`・直列）: serve `test_l2_fold_hot_reload` **29 OK**（decode 列 3 本）、`test_l8b2_online_idle` **68 OK**（`dec_*` の 5 本と 1 周 2 本）、`test_l8b2_pilot` **49 OK**、`test_l8b2_distill` **76 OK**、`test_l8_bench_online` **9 OK**。`--seat 24:370,24:371,24:372,24:373 --rank 4 --distill-code-tokens --use-reference-teacher --focus-failed --eval-set tools/l8_bench_online_heldout.jsonl --rows 256 --boot --dry-run` は **`ok: true` / `problems []` / `dry_run_problems []` / `missing []`**（`logs/tmp/s8b12_dryrun.json`・stage md5 一致）。
- **未実施**: 無停止 swap 後の `dec_fired > 0` の実数値は**次の実機 1 周で初めて出る**（本次元はエンジン起動禁止・GPU 不使用）。

#### 4.14.3 (c) 起動順ですれ違っていて、decode は一度も畳めていなかった（本コミット・`engine/` 4 ファイル）

- **実測**: `af957dc71`（stage `1230bff3…`）の 1 プロセス無停止実走は `ok: true` / `restarts: 0` / prefill **`fired: 240`** まで進んだのに **`dec_fired: 0`** だった（`logs/tmp/s8b12_online/run.json`）。
- **一次真因は起動順**（実ログと実行番号で確定）: `l2_dec.cu:748` の `g.fold_dec = l2::pf::fold_armed() && FNX_PF_DELTA_FOLD_DEC` は **`engine.cu:888`（card 別ループの中の `l2::dec::open()`）** で評価される。一方 tier が fold を組むのは **`engine.cu:1107/1141` → `prefill.cu:1348`（`l2::pf::setup`）→ `l2_pf.cu:865-872`（`fold_setup` → `s.fold_on = true`）** と**後ろ**。実ログでも `logs/tmp/s8b12_online/strata-tp.log:121` の `engine: l2::dec::open (...) 1.7 ms in 2 call(s)` が `:122` の `prefill stages` に先行し、`foldsrc`（`:126`）より前。したがって `fold_armed()` は**その process の生涯 false** で、`open_fold_tables()`（`l2_dec.cu:211-216`）も `fold_window()`（`:353` / `:520`）も**一度も実行されず**、h16 も拡幅 job 表も存在しなかった。
- **修正（最小・host のみ・新規 kernel 0）**: 窓の門を **ノブ 3 個だけの純関数** `delta_fold.hpp dec_window_armed(fold, swap, dec)` へ移し、`l2_dec.cu:759` は `dec_window_armed(deltafold::on(), evac::pf_delta_swap(), env_int("FNX_PF_DELTA_FOLD_DEC", 1) != 0)` で arm する（`prefill.cu` は含めず 4 ファイル）。**毎ラウンドの実行可否は従来どおり tier 側** `dec_fold_wanted(layer)`（`s.fold_on` と層別件数、`l2_pf.cu:3146`）が見るので、fold を組まない run（出荷 `8010`）は**確保 0・ログ 0 行・1 bool** のまま。armed になった時だけ `fnx: l2dec: fold armed ...` を 1 行 stderr へ出す（旧 stage との切り分けが起動ログでできる）。
- **第 2 関門の静的検算**（次の実機 1 発で `dec_fired > 0` を確実にするため、ビルド前に実コードで確定した）:
  - **`fold_band_ok[k0]`（down 帯）が埋まる時点**: `fold_plan()` が **`l2_pf.cu:1245` で全層 × 全 card 分を毎 plan 切り直す**（`fold_bands` → `delta_fold.hpp band_dn`）。`fold_reload_boundary()`（`l2_pf.cu:3094-3101`）が戻すのは層別件数・bump 済・device 表のキャッシュだけで、**帯は幾何なので残る**（`dec_fold_apply` の注記どおり）。よって reload 後の**最初の prefill plan が両 card の down 帯を埋め**、その後の decode 窓が同じ帯を読む。reload 自体が帯を埋める必要は無い。
  - **`b.ncols == dn_e.n_in` と `b.rows_out == dn_e.n_out`**: 帯は `delta_fold.hpp:286-296` で **ncols = その card の FF slice（`c.ff1 - c.ff0`）、rows_out = `g.dn_n_out`**（`fold_geo` は `m.cards[c].L[l].down_e.n_out` から読む）。decode 側の `x_stride` / `out_stride` は `l2_dec.cu:819` で**同じ `m.cards[t].L[l].down_e`** をコピーした値なので、構造的に同一。**実機の数は `ff_slice=320`（両 card・`logs/tmp/s8b12_online/strata-tp.log:93,98`）で FF 640・down `[640,2560,512]`**（dry-run の `seats_cut`）で、**prefill の `fold_band_fill`（`l2_pf.cu:1602`）は同じ ncols 検査を通って 240 回発火している** → 窓側に不一致は残っていない。
- **回帰テスト**（`delta_fold_parity_test`、**465 → 495 check**）: (1) `dec_arm_check()` — **実機と同じ瞬間**、つまり tier がまだ配線されておらず plan も ledger も device も無い時点でノブ 6 通りを検証する（`FOLD=1 / SWAP=1 / DEC 未設定` は armed、`SWAP` 無し・`DEC=0`・`FOLD` 未設定・`"0"` は off。`FOLD` は process 単位の latch なので fork 子供で読む）。(2) **機体形状** `ffn = 640 / n_in = 2560 / slices {0,320},{320,640}` を dedicated case にし、down 帯が **320 列 × 2560 行**・gate|up 帯が 2560 幅で split 320 であることを固定したうえで `cover` と `dec_window_check` を通す（窓の第 2 関門そのものを貼ったケース）。
- **Gate A**（完全直列・`logs/tmp/s8b13_gateA_cpp.txt` / `logs/tmp/s8b13_gateA_asan.txt`）: C++ 単体 **52 本中 51 pass**（fail は環境既存の GPU 要 `card_check_test` のみ）・**ビルド診断合計 0 行**・`delta_fold_parity_test` **495 check / 0 failures**。ASan + UBSan は 3 本 × 3 回直列で **`run_rc=0,0,0` / sanitizer 0 行**。
- **Gate B**（`nice -n 19 ninja -j 2 -C build_sm75`・`logs/tmp/s8b13_gateB.txt`）: `build_rc=0` / gcc 系**警告 0 行**（nvcc の `#177-D` 4 件は**未変更の `prefill.cu:80` と `:1100` の既存**で、`logs/tmp/b1_build_c6_s3.log` ほか旧 build log に同文が出る）。**`cuobjdump --dump-resource-usage -arch sm_75` は基準 `logs/tmp/s3i_res.txt` へ差分 0 行**、**シンボル 3,542 件不変**（追加 0・改変 / 消滅 0）、`--list-elf` は sm_75 34 / sm_120 35 / sm_120a 1。**新 stage `04112f5a212f74a7dae866b0fb50257a`**。stage leaf `logs/tmp/gatec_step1/stage_strata/engine/strata-split-2-sm75` は `build_sm75` への **symlink** なので再ビルドがそのまま配置であり、出荷 `443db65350dbde071a851c9350f419be` は不変。
- **検証**（`CUDA_VISIBLE_DEVICES=""`・完全直列・`logs/tmp/s8b13_py.txt`）: serve `test_l2_fold_hot_reload` **29 OK**、`test_l8b2_online_idle` **68 OK**、`test_l8b2_pilot` **49 OK**、`test_l8b2_distill` **76 OK**、`test_l8_bench_online` **9 OK**。`--seat 24:370,24:371,24:372,24:373 --rank 4 --distill-code-tokens --use-reference-teacher --focus-failed --eval-set tools/l8_bench_online_heldout.jsonl --rows 256 --boot --dry-run` は **`ok: true` / `problems []` / `dry_run_problems []` / `missing []`** で **stage md5 一致**（`logs/tmp/s8b13_dry/run.json`）。両ランナーの `STAGE_MD5_WANTED` を `04112f5a…` へ同期した。
- **未実施**: 無停止 swap 後の `dec_fired > 0` の**実測値**はこのターンも出ていない（エンジン起動禁止・GPU 不使用）。次回実機 1 周の `run.json["fired"]` に `dec_delta` として出る。

---

### 4.15 Step 8b-5c：decode 窓の実発火 2 周（s8b14 / s8b15_hot6）と、フェーズ B が塞ぐ 2 ギャップ（2026-12-29 実測）

`04112f5a212f74a7dae866b0fb50257a`（§4.14.3 の stage）で 1 プロセス無停止 1 周を 2 本走らせ、**decode 窓が実際に発火した**ことを数値で固定した。正答率はまだ動いていないので、動かない理由のうち運用側 2 件を本コミットで塞いだ。

- **`logs/tmp/s8b14_online/run.json`**（`24:370,24:371,24:372,24:373` の 4 席 1 bank・`rank 4`）: `restarts 0`（pid 3130644）/ `took_s 466.0`。蒸留 MSE `6.8084e-04 -> 3.4717e-04`（**-49.01%**）・`card_used_delta_mib 633`。`L2FOLD reload` 適用は HTTP 200 / `took_ms 201.0` / `noted 3`・`nonzero 3`・`bases 1`。**その後の推論で prefill `fired 240`（rows 528）と decode `dec_fired 5,844`（rows 11,688）が同時に増えた**（`fired.dec_delta`。`l2dec: fold armed` の 1 行が起動ログに出る）。巻戻しは HTTP 200 / `took_ms 5.0` / `gen 2` / `restored: true` / `noted 0`。
- **`logs/tmp/s8b15_hot6/run.json`**（`24:370,40:449,27:311,44:402,3:78,15:494` の 6 席散在・`rank 1`）: `restarts 0`（pid 3138851）/ `took_s 609.3`。6 席の MSE 除去率は **-19.86%（3:78）〜 -42.54%（44:402）**・各 `card_used_delta_mib 513`。適用 `took_ms 420.0` / `noted 6` / `bases 6` / `seats 6`。**prefill `fired 720`・decode `dec_fired 18,332`**、巻戻し **`took_ms 1.0`**（1 ms で母艦へ戻り `restored: true`）。
- **正答率**: s8b14 は experience `0.500 -> 0.417`（`parse-duration-ordered` が壊れた）／ held-out `0.667 -> 0.667`、s8b15_hot6 は experience `0.500 -> 0.500`／ held-out `0.667 -> 0.583`（`paren-depth-score`）。2 本とも `ok: false` で、**改善ゲートが正直に弾いている**（§4.16 の `decision` はこの判定をそのまま採用／巻戻しの分岐へ使う）。

#### 4.15.1 ギャップ 1：`FNX_PF_DELTA_FOLD_MIB` が多席で自動にならなかった

s8b15_hot6 の boot は **128 のまま**だった（`strata-tp.log:548`）。エンジン印字は

> `fnx: l2pf: foldsrc: .../fold_source_online.txt: 6 streamed row(s) noted ... (rank cap 8, 128 MiB of bases and vectors: 6 carry coefficients, 0 carry masked channels and 0 carry bit planes)`

で、これは **台帳（ledger）側の注記**だ。tier が実際に何 bank 分の basis を置けたかは `fp.fold_why[]` 側の `Why::BasisOverCap`  tally に出る（`l2_pf.cu:1324 / :1342 / :1384 / :1414`）が、**その 1 行はこのログには出ていないので、6 席のうち何席が basis を失ったかは要確認**。源码の算術はこうなる：

- `fold_setup()` はノブを **二分する**（`engine/src/split/src/l2_pf.cu:1078` が `mib_cap() / 2`、`l2_pf.cu:1093` が basis を同額に）。128 を頼むと base 64 MiB + basis 64 MiB。
- basis の 1 rank 項は `rank * chans * 4` バイト（`l2_pf.cu:1412`）で、1 行のチャンネル数は 4,915,200（`engine/src/split/src/delta_fold.hpp` の `Why::NotWorth` 注記）＝ **1 項 18.75 MiB**。よって basis 64 MiB は **3 項まで**、ノブ 256 の 128 MiB なら **6 項**。
- basis は **bank 単位で 1 回**上がる（`l2_pf.cu:1405-1420` の `fold_basis_dev[basis]`）。だから **束ね（N 席 1 bank × `rank R`）は R 項**、**散在 M 席（1 席 1 bank × `rank 1`）は M 項**。
- 参考：s8b15_hot6 の `fired 720` は s8b14 の `fired 240`（3 行）の 3 倍で、**basis 64 MiB に収まる 3 bank だけ発火した**という算術と一致する（推測。直接印字は上のとおり無い）。

**実装**（`engine/` 0 行）: `tools/l8b2_pilot.py:694-760` へ純関数 4 本（`fold_terms_capacity` / `fold_rank_terms` / `fold_mib_for_terms` / `fold_mib_choice`）を入れ、`boot_env()`（`tools/l8b2_pilot.py:801`）が fold 台帳を boot へ渡す時に **項数 4 以上なら自動で `FNX_PF_DELTA_FOLD_MIB=256`**（エンジン側の clamp は 256 が天井なので、Ask も 256 まで）。**operator が export した合法値（整数 `0..256`）は項数より優先**し、不正値（非整数・範囲外）は `env_rejected` として理由を残したうえで項数側が決める。決定値は `run.json` の `fold_mib` / `fold_mib_plan`（`tools/l8b2_online_idle.py:884-886`）と `l8b2_idle_loop.py --dry-run` に出る。

#### 4.15.2 ギャップ 2：512 トークンで切れて `SyntaxError (line 1)`

s8b15_hot6 の JSONL を数えると **`resp_before.jsonl` 12 問中 4 問**（`lru-ttl-store` / `calc-expr-floor-div` / `rate-window-allow` / `levenshtein-capped`）、**`resp_eval_before.jsonl` 3 問**、**`resp_eval_after.jsonl` 4 問**が `finish_reason=length` の `completion_tokens=512` で、コードブロックが閉じる前に切れていた。**測っている量がトークン上限の再測定**なので、設問側の上限を上げる。

- `tools/l8_bench_online_exp.jsonl` と `tools/l8_bench_online_heldout.jsonl` の **全 24 問の `max_tokens` を 512 -> 1024**（既存 `l8_bench_coding.jsonl` / `l8_bench_general.jsonl` は非接触）。
- `l8b2_online_idle.py` へ **`--coding-max-tokens`（既定 0＝設問 JSONL の値を尊重）**。0 より大きい時だけ `set_with_max_tokens()`（`tools/l8b2_online_idle.py:1511`）が **`<out_dir>` 配下に複製**を作り（ shipped set は編集しない）、`run.json` の `sets.floors` に「いくつ引き上げたか」を残す。
- 注記：`resp_hinted.jsonl` の 6 問は `completion_tokens=1` だがこれは **`--distill-code-tokens` の教師強制窓**（`max_tokens=1` で即返す）なので打ち切りではない。

### 4.16 Step 8b-6 / フェーズ B：常駐アイドル自動蒸留ループと Promote / Rollback 契約（2026-12-29・Python のみ）

§4.11〜§4.14 で 1 サイクルは「1 プロセス無停止・再起動 0 回」になったが、**評価後は必ず母艦（boot の空台帳）へ戻して bank を sweep していた**。フェーズ B は「改善したら採用して常駐させ、悪かったら直前の採用世代へ戻る」を自動化する。`engine/` は **0 行**、stage は `04112f5a212f74a7dae866b0fb50257a` のまま。

#### 4.16.1 `l8b2_online_idle.py` の採用ドア（後方互換）

- **`--keep-on-pass` / `--promote-dir <dir>`**（`tools/l8b2_online_idle.py:792 / :796`）: 改善ゲート通過時にロールバックせず **active のまま**維持し、bank・base・台帳を `<promote-dir>`（既定 `<out_dir>/adopted`）へ確定保存して `sweep` の保護リストへ入れる（`promote_place` `:1589` / `promote_cycle` `:1631`）。`--promote-dir` が **この run の `out_dir` の外**を指す場合は拒否する ―― 台帳は `bank=${L8B2_OUT}/...` の相対参照なので、run をまたいだ採用はエンジン側 `Engine::fold_source_reload` の `resolve_ref` で解けなくなる（`promote_place` の `why` に理由を残す）。
- **`--rollback-ledger <path>`**（`:801`）: 非改善・劣化時の戻り先を「直前に採用された有効台帳」にできる。未指定なら従来どおり boot の空台帳＝母艦。台帳がドライブに無い場合は boot の空台帳にフォールバックし、その旨を problem に残す（`:1420`）。
- **`--min-gain`（既定 0.0）** と **`decision`**（`promote_decision` `:1724`）: 採用の門は (1) `confirm` 一般 6 問が非空・health 異常 0・劣化 0、(2) `experience` と `held_out` が **ともに `regressed == False`**、(3) `experience.delta > 0` **または** `held_out.delta > 0`（`--min-gain` 越え）。`run.json["decision"]` は `action`（`promote` / `rollback`）・`reasons`・`min_gain`・`gain`・`experience_delta`・`held_out_delta`・`confirm_empty`・`promoted_ledger`・`problems` を出す。**判定はサイクルが測った数字だけで、採点のやり直しはしない**。

#### 4.16.2 新規 `out/Strata/tools/l8b2_idle_loop.py`

稼働中サーバ（既定 `http://127.0.0.1:8002`。本番 `8010` へは既定で繋がらない）のアイドル窓だけを使って、`l8b2_online_idle.py` を 1 サイクルずつ回す常駐ループ。

- **アイドル 6 扉**（`idle_checks()`）: 1 `/health == 200` → 2 `L2FOLD status` が `ok` かつ `armed == 1` → 3 `L8TAP status` が `ok` かつ `armed == 1` → 4 RTX 5070（UUID `GPU-c0281cc4-…`）空き `>= --free-mib-floor`（既定 1536 MiB、**fail-closed**）→ 5 前回サイクルからのクールダウン満了 → 6 サーバにアクティブ要求が無いこと（`GET /metrics` の `activity.in_flight`。 counter が無いサーバでは `--idle-settle-s` だけ空けて **両扉が同じ答を 2 回**返すこと）。1 つでも閉いていれば **実行せず `skipped` として記録**し、閉じている理由を全部名前出す。
- **状態と多重起動**: `<state-dir>/loop.lock` を `flock` で取り、**取れなければ fail-closed で終了**（二重蒸留は 2 倍の VRAM を要求してしまう）。`state.json` は temp → `fsync` → `os.replace` の原子書き込みで、`active_generation` / `active_ledger` / 採用履歴（世代・日時・席・rank・experience / held-out pass@1・`fired` / `dec_fired`・判定理由）/ `streak_no_promote` / `streak_errors` / `halted` / `next_eligible_at` を持つ。
- **世代の隔離と掃除**: 採用は `<state-dir>/live/adopted/gen_NNNN/`（`LEDGER_NAME = fold_source_adopted.txt`）。`--keep-generations`（既定 3）を超えた **非 active 世代だけ**消し、**エンジンが載っている世代は絶対に消さない**（`prune_generations()`）。不採用世代の取り残しは rollback 先と見誤らせるので消す。
- **抑制**: 非改善・失敗は `base_cooldown_s * 2**(streak-1)`（`max_cooldown_s` 上限）の指数バックオフ。測れた劣化は「結果」であって壊れたパイプラインではないので `streak_errors` を数えない。壊れたサイクル（例外・rc!=0・`aborted`・`decision.problems`）が `--max-consecutive-errors`（既定 3）で **サーキットブレーカー**（`halted` に理由を書き、ループは自分から終わる）。
- **`SIGTERM` / `SIGINT`**: サイクル中でも受け、**直前の active 台帳（無ければ母艦）へ無停止 `L2FOLD reload` で降ります**てから終わる（`_land_on_known_good()`）。半端な測定中の差分を稼働中エンジンに残さない。
- **CLI 5 種**: `--once`（1 回だけ扉を見て開いていれば実行、未達でも `rc 0`）／ 常駐（`--poll-s`）／ **`--dry-run`**（HTTP 0 回・nvidia-smi 0 回。母艦ヘッダだけで `cut_rules_or_none()` が **Q2_0 の 9 層**を事前拒否し、`fold_mib`・次 cycle の argv・prune 計画・状態を JSON へ）／ **`--status`**（`state.json` を人と JSON の両方へ）／ **`--rollback-to gen_0002` / `empty`**（無停止 reload で過去採用世代・母艦へ戻して `state.json` を更新）。

#### 4.16.3 検証と実機 1 サイクル

- 新規 `tools/test_l8b2_idle_loop.py` **24 OK**（fold_mib の自動・環境変数尊重・非法値拒否／ アイドル扉の安全スキップ／ promote・reject・指数バックオフ／ サーキットブレーカー／ `flock`・prune・`--rollback-to`・`--dry-run` の HTTP 0 回／ **ループが組む argv が `l8b2_online_idle.build_parser()` の実契約であること**）。既存は serve `test_l2_fold_hot_reload` **29 OK**・`test_l8b2_online_idle` **68 OK**・`test_l8b2_pilot` **49 OK**・`test_l8b2_distill` **76 OK**・`test_l8_bench_online` **9 OK**（`logs/tmp/s8b16_py.txt`）。
- `--seat 24:370,40:449,27:311,44:402,3:78,15:494 --rank 1 --distill-code-tokens --use-reference-teacher --focus-failed --coding-set tools/l8_bench_online_exp.jsonl --eval-set tools/l8_bench_online_heldout.jsonl --rows 256 --boot --dry-run` は **`ok: true` / `problems []` / `fold_mib: 256`（`source: count`, `terms: 6`）**（`logs/tmp/s8b16_dry/online_idle.json`）。`l8b2_idle_loop.py --dry-run` は **`ok: true` / `network_calls: 0` / `card_calls: 0` / `fold_mib: 256`**（`logs/tmp/s8b16_dry/loop_dryrun.json`）。
- **実機 1 サイクル（次ターンの 1 発）**:
  `python3 out/Strata/tools/l8b2_idle_loop.py --seat 24:370,40:449,27:311,44:402,3:78,15:494 --rank 1 --rows 256 --distill-code-tokens --use-reference-teacher --focus-failed --state-dir logs/tmp/s8b16_loop --once --json-out logs/tmp/s8b16_loop/run.json`

### 4.17 Step 8b-6b / 8b-7：常駐アイドルループの実機 2 走（s8b16_loop_r2 / s8b18_loop）とフェーズ A〜B の締め（2026-12-30・Python のみ）

§4.16.3 の 1 発を実機で 2 回叩いた。両走とも **`engine/` 0 行・ビルド 0**（stage `04112f5a212f74a7dae866b0fb50257a`）で、ループが喋ったのはその走のために起こした **stage `8002`**（`logs/tmp/s8b18_loop/console.log:10-11`＝`boot stage 8002` / `stage 8002 ready in 76.1s`）であり、本番 `8010` は退避（`console.log:6`）→ 走のあと **自動復旧**（`console.log:271-274`、復旧 launcher pid 3182353）している。RTX 5070 は 3 ガード（UUID `GPU-c0281cc4-c3bb-ffe2-724c-25512b502892` 単独固定 / 空き `>= 1536 MiB` fail-closed / `set_per_process_memory_fraction(0.06, 0)`）。

#### 4.17.1 `logs/tmp/s8b16_loop_r2/`（`af271a1ea`）— 判定 `promote` 初到達、壊れていたのは採用保存の最後の 1 行

- **アイドル 6 扉 → 1 サイクル**: `took_s 482.2` / **`restarts 0`** / `fold_mib 256`（`live/run_gen_0001.json`）。無停止 `L2FOLD reload` の適用は `gen=1 noted=6 bases=6 arena_seats=0 fired=0 dec_fired=0 took_ms=400.0`（この瞬間 0 なのはその通りで、载った直後の `L2FOLD status` が **`arena_seats=2` / prefill `fired=536` / decode `dec_fired=15,670`**）（`summary.txt`）。
- **5070 蒸留 6 席**: MSE 除去 **-20.16% 〜 -43.87%**、`card_delta` は 6 席とも **513 MiB**、`enc_rc=0`。engine 側の実台帳読み上げは「`6 streamed row(s) noted as a base plus a difference, 0 refused, 2 checked against the tier's own copies and 4 with no copy`（rank cap 8、**256 MiB** of bases and vectors、6 carry coefficients）」で、§4.16 で自動算出した `fold_mib=256` と一致している（`summary.txt` の `l2dec / foldsrc` 節）。
- **`max_tokens 1024` の効き**: `finish_reason=length` の打ち切りが before 2 / coding after 1（`grade_*` の `finish_length`）へ減り、§4.16 で塞いだ「コードブロックが閉じる前に切れる」採点ノイズが実機でも消えたことを確認した。
- **判定は `promote`**: `held_out 0.583333 -> 0.666667`（`anagram-biggest-group` が解けた）で `gain 0.083334`、`experience` は `8/12` のまま（`decision`）。confirm 一般 6 問は `changed: 1`（`plain-unit-note`）・`empty_ids: []`。
- **採用保存の最後の 1 行が壊れていた**: `problems: ["the cycle raised NameError: name 'io' is not defined"]`。`tools/l8b2_online_idle.py:1716`（当時 `:1650`）が `import io` 無しで `io.open(...)` を読んでいた ―― **promote の実ファイル書き出しを通るまで 1 度も実行されたことのない枝**だった。`649615853` で (a) 素の `with open(ledger_path, encoding="utf-8")` へ直し、(b) promote の **複製 / 台帳書き換え / 採用台帳への `L2FOLD reload`** のどれかが失敗・例外したらサーバに一時台帳（`gen=1`）を載せたまま終わらせず `--rollback-ledger`（無ければ boot の空台帳）へ無停止で戻す fail-closed を両側へ入れた（`tools/l8b2_online_idle.py:1416-1425` は reload が載らなければ rollback へ返し、`:1431-1443` の `except` は raising adopt をそのまま reject に落とす。`decision["promoted_reload"]` / `decision["promoted_raise"]` に成否が残る。ループ側は `tools/l8b2_idle_loop.py:565` と `:645`）。
- **ループの自己申告は正直だった**: `run_rc=0` / `active_gen=0` / `promotes=0` / `streak_no_promote=1` / **`streak_errors=1`** ―― 例外で壊れたサイクルは「測れた劣化」ではなくエラーとして数え、指数バックオフに乗る（§4.16.2）。

#### 4.17.2 `logs/tmp/s8b18_loop/`（`649615853`）— held-out 劣化を検知して `1.0 ms` で無停止巻戻し、壊れ方 0 件

- **扉は全部開いていた**: `health: 200` / `fold_armed: 1` / `tap_armed: 1` / **`free_mib 1707`**（floor 1536）/ `in_flight null` / `settled twice, 2.0 s apart` / `cooldown_left_s 0.0` → `ready: true`（`summary.txt` の idle checks 節）。
- **実発火**: 適用 `gen=1 noted=6 bases=6 took_ms=393.0` → swap 後 **`arena_seats=3` / prefill `fired=732` / decode `dec_fired=24,350`**、`took_s 592.8` / `restarts 0` / `fold_mib 256`。1 問 1 窓の対採取は window 2〜7（`grid-steps-around-walls` / `norm-path-hands` / `rate-window-allow` の plain と hinted、`console.log:15-20`）として窓に残っている。
- **held-out が下がった**: experience は `9/12` のまま、`held_out 0.666667 -> 0.583333`（`anagram-biggest-group` が壊れた）→ **`decision.action = "rollback"`** で `reasons` 2 件（held-out 低下／どちらも `--min-gain` 越えの上升なし）をそのまま理由に出した。
- **無停止で母艦へ**: 巻戻しは **`gen=2 noted=0 bases=0 took_ms=1.0`**（サーバも graph も capture もそのまま）で、巻戻し後の再採点 `held_out_rolled_back` は **0.666667（delta 0.0）** ―― adoption 前の答えへ完全に戻ったことを別の採点で確かめた。
- **5070 蒸留**: MSE **-17.41% 〜 -44.05%**、`card_delta` 511 / 513 MiB、`enc_rc=0`、`finish_length` は 0 / 1 / 3 / 3（`grade_*` の 4 本）。
- **状態は clean**: `run_rc=0` / `loop_ok=True` / `action=rollback` / **`streak_errors=0`** / `adopted_files(0)=[]`（採用 0 世代で、取り残した一時ファイル 0）。
- **所見（gate の目盛り）**: 同じ `anagram-biggest-group` が s8b16 では解け s8b18 では壊れた。TP2（2080 Ti × 2）で答えが揺れる設問で、**±1 問は held-out の gate 幅 `1/12 = 0.083334` と同じ大きさ**。運用は `--min-gain` をこの幅の上へ置いて「揺れを改善として採用する」確さを下げる（`scripts/prod_8010_ctl.sh:64` の既定 `LOOP_MIN_GAIN=0.08`）。

#### 4.17.3 フェーズ A〜B の締結と、まだ実測していない 1 件

- ここまで実機に出たもの: ① **1 プロセス無停止 1 サイクル**（`restarts 0`）、② **prefill と decode の両方**への差分適用と独立カウンタ（`fired` / `dec_fired`。§4.15 の `dec_fired 5,844` → 多層 6 席 `18,332` → ここでは **15,670 / 24,350**）、③ **アイドル 6 扉 → 蒸留 → 判定 → 採用 or 巻戻し**の自動連鎖（`flock`・原子 `state.json`・指数バックオフ・サーキットブレーカー）、④ **`1.0 ms` の無停止差分巻戻し**と **`393 / 400 ms` の無停止適用**。
- **まだ実測していない**: `adopted/gen_0001` は実機で 1 度も生まれていない ―― s8b16 は promote の 1 行で死に、s8b18 は不採用だった。生成・載せ替え・`--rollback-to gen_0001` は unit test の実ファイル経路（`tools/test_l8b2_online_idle.py` の promote 経路と `tools/test_l8b2_idle_loop.py` の世代 prune）で通っているだけなので、§9.2 の 12 へ移す。
- **`FNX_ZERO_BOOT=1` と差分成長（`FNX_PF_DELTA_*`）を同時に立てた実機走も無い**（s8b 系はゼロブート無しで起こし、Gate C のゼロブート走は差分を載せなかった）。読み合わせは §5.4.1、実運用の保険は §5.4 の自動フォールバック。
- よって Step 8 / 8a / 8b-1 … 8b-7 の**開発フェーズはここで一区切り**とし、次段は **本番 `8010` の 2 ルート運用**（§5.4）。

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

1. **事前**: Gate B（`cuobjdump` 差分 0 行・警告 0）と Gate C（`--step8a-only` / `--step8b-only`）で `FAIL 0` を確認した stage バイナリを使う。**Step 8a 側の条件は run/20261228-012514 の `FAIL 0` で充足**（§3.15）。Step 8b の Gate C は未実施なので、8c の実行判断は 8b の実測まで待つ。
2. **本番停止**: `out/run_strata_prod_8010.sh` の復旧作法に従い、pidfile（`out/logs/prod_8010.pid`）が指す PGID だけを止める（pkill 不使用）。停止前に `GET /v1/l2/status` と temperature 0 の生成 sha を採取しておく（4f までの方針）。
3. **配置**: 本番 home へ新しいバイナリを置く。既存の慣例どおり、古いものは `engine/strata-split-2-sm75.bak.<日付>` で残す（実測 15 件が既に同じ運用）。**conf は変えない**（新規ノブはすべて既定 OFF なので、conf 追記なしで挙動は同一）。
4. **起動確認**: `--daemon` で起動 → `GET /health = 200` → 採取した sha との一致 → `/v1/l2/status` の `banks_active == banks_total`。
5. **ロールバック**: sha 不一致・health 非 200・`Xid` 検出のいずれかで `.bak.<日付>` を戻して同じ起動確認。**ロールバックに conf 編集は不要**（既定 OFF が本番挙動）。
6. **ノブ解放は段階的に**: `FNX_ZB_CUT_PARALLEL` → `FNX_ZB_LOOKAHEAD` →（Step 8b の結晶台帳）の順で**1 つずつ** conf キーへ加え、各段で sha / Xid / `tier_free_mib` を比較する。`run_strata_prod_8010.sh` は本番 conf にキーの無い実験ノブを unset する（`:78-111`）ので、**昇格させるノブは conf キーとして明示**すること（env 継承に頼らない）。

### 5.3 出荷バイナリと stage の差分（Step 8c の根拠）

- MD5 は異なる（`443db653…` と `0a79c225…`）が、**`cuobjdump --dump-resource-usage -arch sm_75` の出力は 7,533 行で完全一致**。つまり sm_75 のカーネル資源（REG / STACK / SHARED）は 4f 以降 1 つも動いていない。
- 差分はホスト側（C++ / Python）にある。**Step 8a はホスト側の read / copy 配線だけ**なので、この状況は変わらない（Gate B の差分 0 行が条件）。

### 5.4 本番 `8010` の 2 ルート運用（`classic` / `zeroboot-grow`）と 2 段の即戻し（Step 8b-7・Python / Bash / Docs のみ）

フェーズ A〜B で測った「差分を载せて賢くする」稼働形态を、**今動いている本番の隣に置いて、いつでも切り、いつでも戻せる**形にする。スクリプトは `out/Strata/scripts/` に 2 本新設した（すべて `set -euo pipefail` / **`pkill` 不使用**（PID ファイルとポート所有者の PGID だけ）/ `CUDA_LAUNCH_BLOCKING` は起動前に拒否し子の環境からも必ず除去）。既存の `out/run_strata_prod_8010.sh` と `out/run_strata_tp.sh`（リポジトリ外）は **無改変**で使う。

| ルート | 何を起こすか | 載せる台帳 | 起動経路 |
|---|---|---|---|
| **`zeroboot-grow`**（既定） | `strata-tp/Strata-grow` に**実体コピー**した実証済み stage バイナリ（MD5 `04112f5a212f74a7dae866b0fb50257a`）で、ゼロブート + 差分成長 + タップ + 常駐成長ループ | `grow_state_8010/state.json` の `active_ledger`（採用世代が実在すればそれを、無ければ空台帳 `live/fold_source_boot.txt`）を `FNX_PF_DELTA_FOLD_SRC` へ自動で引き継ぐ（`prod_8010_ctl.sh:231-247`） | `out/run_strata_tp.sh --port 8010 --l2-gpu 0 --l2-pf 1 --l2-dec 1` を `setsid nohup`（`prod_8010_ctl.sh:249-266` / `:293-304`）。`/health=200` → `L2FOLD armed=1` → `L8TAP armed=1` を確認してループを常駐させる |
| **`classic`**（旧・Qwen 全モデル展開型） | 本番 home `strata-tp/Strata` と `strata_tp.prod.conf` のまま、成長ノブを **27 個 `env -u`** して落とす | 载せない（母艦そのもの） | `out/run_strata_prod_8010.sh --daemon` を無改変で（`prod_8010_ctl.sh:326-347`）。`--port` は 8010 以外を指定したときだけ足す（既定は `logs/prod_8010.opts` の復旧慣例を生かす） |

- **選択ルートは `strata-tp/prod_8010.route` に保存**し、`status` が「保存ルート / 稼働中 PID・PGID・稼働バイナリ MD5 / `GET /health` / `L2FOLD status` / `L8TAP status` / ループ稼働 / `state.json`（`active_generation`・promotes・`streak_*`）」を一括で出す。
- **即戻しは 2 段**ある：
  1. **`rollback-delta [empty|gen_NNNN]`（無停止・実測 `1.0 ms`）** ―― `8010` を止めず `l8b2_idle_loop.py --rollback-to`（`prod_8010_ctl.sh:446-454`）から `POST /v1/l2/fold` reload を打ち、**载った差分だけ**を差し替える。reload のドアは `engine/src/split/src/engine.cu:2358-2365`（`FNX_PF_DELTA_FOLD` と `l2::pf::fold_armed()` を要求）で、実測値は §4.17.2 の `gen=2 noted=0 bases=0 took_ms=1.0`。戻ったあとの答えが母艦のものだと再採点でも一致している（`held_out_rolled_back 0.666667`）。
  2. **`switch classic`（プロセス差し替え）** ―― `stop` → classic 起動 → `/health=200` 待機 → route 更新。**`zeroboot-grow` の起動 / 検診が失敗したら既定で即 classic へ自動フォールバック**して `8010` を復旧させる（`prod_8010_ctl.sh:482-501`、`--no-auto-fallback` で止められる）。
- **配置は実体コピー**（`scripts/deploy_prod_8010_grow.sh`）：`logs/tmp/` は掃除される箱なので、stage バイナリと `draft_vocab_en.bin`（`f674c9341b56f3f8c495f67daac6fd7c`）を **MD5 検証したうえで `install`**（`:115-116`）し、`engine/strata-split-2 -> strata-split-2-sm75` だけ symlink、`terminal/` `scripts/` `tools/` は tar で複製して `terminal/engine`・`logs`・`tmp`・`__pycache__`・`.pytest_cache`・`tmpl*` の残骸は载せない（`:119-134`）。`grow_state_8010/live/{tap,base,adopted}` と**空台帳 `fold_source_boot.txt`** を作るが、既存の `state.json` と `adopted/gen_*` は**温存**する（`:96-98`）。既存本番 `strata-tp/Strata` には触れない ―― 配置の前後で (a) 本番バイナリの MD5、(b) 配置中に `find "$CLASSIC_DIR" -newer <marker>` が 1 件でも生えたか を検査して fail-closed（`:139-159`）。`--dry-run` は mkdir もコピーもしない。
- **成長ループは保守設定で常駐**（`prod_8010_ctl.sh:362-372` / `:374-387`）: `--base-url http://127.0.0.1:8010` / `--out-dir $STATE_DIR/live` / 実発火済みの 6 席（`24:370,40:449,27:311,44:402,3:78,15:494`）/ `--rank 1` / `--rows 256` / `--tap-cap 2048` / `--free-mib-floor 1536` / `--poll-s 60` / `--base-cooldown-s 1800`（上限 21600）/ `--idle-settle-s 15` / **`--min-gain 0.08`** / `--max-consecutive-errors 3` / `--keep-generations 3` / `--distill-code-tokens --use-reference-teacher --focus-failed`。すべて env（`GROW_*` / `LOOP_*`）で上書き可。**`--boot` は一度も付けない** ―― ループが本番を自分で起こしにいかない。
- **`start` は空いたポートにだけ効く**（`prod_8010_ctl.sh:349-357`）: 稼働中の `8010` へ向かって `start` すると、`ss -ltnpH "sport = :<port>"` が拾った**所有者 PID を名指しして rc=64** で拒否する（`--dry-run` は計画だけを印字するのでポートを見ない）。守っているのは fail-open だ ―― 旧ルートが動き続けて `/health=200` を返し続けていると、自分の起動ではない成功を自分の成功に数えて route ファイルだけ `zeroboot-grow` に書き換わり、そのまま二重起動になる。切り替えは `switch`（`stop` を通る）、停止は `stop`。実測は `logs/tmp/s8b19_routes.txt` の `test_start_refuses_a_port_that_is_already_owned`（稼働中ポートで rc=64・**incumbent へ `/health` を 1 回も聞かない**・route も書かない）と `test_start_on_a_free_port_plans_the_grow_route`（同じ命令が空いたポートでは計画になる）。
- **掃除**: `stop` は先に `loop.pid` を安全停止（ループがサイクル最中にサーバを失うと载った差分を憶えられない）、それから `prod_8010_grow.pid` / `prod_8010.pid` / ポート 8010 の所有者（コマンドライン照合付き）だけを止めて解放を確認する。
- **残骸を置かない**: 本番非接触検査の目印は `/tmp` ではなく `<state>/​.deploy_marker.$$` に置く（`deploy_prod_8010_grow.sh:109-111` と `trap ... EXIT`）。`rm` が止まる環境では `/tmp` に 0 バイトの残骸が 3 件置き忘れた実測があり、pidfile 削除側も `|| true` で守った（`prod_8010_ctl.sh:188` と `:225`）ので、**削除が失敗しても stop と配置は成立する**。

#### 5.4.1 事前コード監査：ゼロブート × 差分成長 × 本番 conf（`engine/src/split/src/` は読み取りのみ・`engine/` 差分 0 行）

| 観点 | 結論 | 根拠（行番号） |
|---|---|---|
| ゼロブートのドア | `FNX_ZERO_BOOT` は **ちょうど `"1"` のときだけ** on、process life で 1 回だけ読む。`FNX_ZB_CUT_PARALLEL` / `FNX_ZB_LOOKAHEAD` も同じ読み方の read-once で、成長ノブと互いに干渉しない | `engine/src/split/src/zero_boot.hpp:44-51`、`:498-501`、`:510-513` |
| 本番 conf の `L2_DROP_HOST = 2` / `MLOCK_AFTER_DROP = 1` | **競合 0 件**。ゼロブートでは engine 側が両方を**呼ばない**（host copy を作っていない / 最初の page-lock 割当を語彙表が使い切っている）。ログは loadtrace の「skipped」1 行が増えるだけで、VRAM 増も conf 編集も無い | `engine.cu:1223-1226`、`:1238-1241`、conf `:95` と `:102`、実測 `logs/tmp/gatec_step1/run/20261228-012514/s8aoff/strata-tp.log:112-113` |
| `FNX_PF_STAGE_MIB`（唯一「値の効く」既存ノブ） | ラッパが既定 **384** を立てて必ず export するので、`pf_stage_bytes()` は **無名ではない枝**を通る（無名ならゼロブートは 1 層ぶんの `most` を返す）。**384 MiB を名指ししたままでもゼロブートは通る**ことを Gate C が実測済み。grow ルートは既定 384 のまま使い、`GROW_PF_STAGE_MIB` は付けない | `out/run_strata_tp.sh:321` と `:681`、`prefill.cu:1320-1329`（`:1328` が無名ゼロブートの枝）、実測 `…/s8aoff/run.json:57`（`FNX_ZERO_BOOT=1`）と `:84`（`FNX_PF_STAGE_MIB=384`）、`…/s8aoff/strata-tp.log:106-107`（`stages of 361 MiB`）・`:131-132`（`card 0/1 keeps a 207 MiB page-locked overflow stage`） |
| `--pf-stage-mib 0` は付けてはいけない | **0 を渡すと stage 自体が消え**、ゼロブートは in place 読みに戻れないので起動拒否になる（ソースからの導出・未実測） | `prefill.cu:1330`（0 を返す）→ `:1337`（`if (!p.stage_bytes) continue;`）→ `:1414-1417`（`throw Refused("prefill: a zero boot leaves no page-locked copy …")`） |
| 差分（`LOWRANK_DELTA`）のドア | `FNX_PF_DELTA_FOLD` を process life で 1 回読むだけ。`FNX_PF_DELTA_FOLD_MIB` は **0..256 に clamp**（既定 128 = bases 64 + vectors 64、1 rank 項 18.75 MiB → **6 席には 256 が要る**／§4.16）。`FNX_PF_DELTA_FOLD_SRC` も read-once | `delta_fold.hpp:48-53`、`:125-139`（clamp は `:135-136`）、`:1009-1012` |
| ホットリロードのドア | reload は `FNX_PF_DELTA_FOLD` **かつ** `l2::pf::fold_armed()`（= `FNX_PF_DELTA_SWAP=1` + tier が自分の部屋を取っていること）を要求する。**grow は 4 つ（SWAP / FOLD / FOLD_SEAT / FOLD_DEC）を必ずまとめて立てる**ので開く | `engine.cu:2358-2365`、`scripts/prod_8010_ctl.sh:255-256` |
| decode 窓 | 窓を開けるかどうかは**ノブだけ**（tier の返答ではない）。tier への毎ラウンドの照会は `l2_pf.hpp` の `dec_fold_wanted()` が `s.fold_on` で見るので、tier が差分を拒否した機体は 1 bool だけ余計に聞くだけ。armed の 1 行ログは on のときだけ | `l2_dec.cu:752-759`、`:769`、`:181-186` |
| タップ | spec が parse 不能、または `FNX_TAP_OUT` が無ければ **refusal 1 行で tap 0**（空蒸留を黙って PASS にしない）。spec は 4,096 字まで（6 席で 47 字） | `l8_tap.cpp:165-190`、`l8_tap_rules.hpp:81-84` |
| conf に grow ノブのキーは無い | `strata_tp.prod.conf` には `FNX_ZERO_BOOT` / `FNX_ZB_*` / `FNX_PF_DELTA_*` / `FNX_TAP_*` / `FNX_L4_*` / `PF_STAGE_MIB` のキーが **1 つも無い**（`rg` 実測 0 件）→ grow の env は conf に上書きされない。逆に **classic へ switch するときは env を消す側の仕事**（27 ノブを `env -u`）。継承した実験ノブを知らないバイナリが初期化で弾いた実事故の理屈そのもの | `prod_8010_ctl.sh:71-78`、`out/run_strata_prod_8010.sh:34-38` と `:78-111` |
| `DYN_DRAFT_META`（conf `:108`）は本番 home の絶対 path | **書き込みは起きない**：server は env に既に有れば触らない（`terminal/serve/server.py:4775`）、engine は読むだけ（`dyn_draft.hpp:53`）。grow が同じ conf を使っても `strata-tp/Strata/dyn_draft_meta-*.bin`（`2172746c51fb1e9a2f9ed55569aba223`）は読み取りで、万一 env が空でも server が書く先は **log dir 基準**（`:4777`） | `terminal/serve/server.py:4775-4792`、`dyn_draft.hpp:39-53` |

**結論**：`FNX_ZERO_BOOT=1` + `FNX_ZB_CUT_PARALLEL=1` + `FNX_ZB_LOOKAHEAD=1` と `FNX_PF_DELTA_SWAP/FOLD/FOLD_SEAT/FOLD_DEC=1` + `FNX_PF_DELTA_FOLD_MIB=256` + `FNX_TAP_SPEC` + 本番 conf（`L2_DROP_HOST=2` / `L2_DYN=2` / `L2_DYN_N=64` / `MLOCK_AFTER_DROP=1` / `MOE_WSHARE=1` / `DYN_DRAFT=1` / `PF_STAGE_ROWS=64`）の同時成立を**拒否・無効化・競合で止まる箇所は見付からなかった**（9 観点すべて行番号付きで上記）。ただし**同時に立てた実機走はまだ無い**（§4.17.3）ので、実運用は §5.4 の自動フォールバックで覆う。

#### 5.4.2 事前コード監査：`l8b2_online_idle.py` / `l8b2_idle_loop.py` を明示 `--base-url http://127.0.0.1:8010`（`--boot` なし）で繋いだとき

- **安全デフォルトは 8002 のまま**（`tools/l8b2_online_idle.py:723-724`、`tools/l8b2_idle_loop.py:55`）。`port_of()`（`l8b2_online_idle.py:81-88`）は base URL を読むだけで、**8010 を boot も stop しない**。
- **stage MD5 網は `--boot` のときだけ**掛かる（`l8b2_online_idle.py:842-844`）→ 本番バイナリ（`443db653…`）へ繋ぐサイクルは stage 網で止まらない。
- `ship_md5` 不一致は `doc["missing"]`（`:837-838`）へ入るが、`missing` を problem に拾うのは **dry-run の `:948` だけ** → live のサイクルは止まらない。**dry-run を grow ツリーで叩くと「the shipping binary moved」が出る**（grow ツリーの `engine/strata-split-2-sm75` は grow build のだから）ので、**ctl はループを repo ツリー（`prod_8010_ctl.sh:47` の `TOOLS`）から起動する**。
- **タップ窓はサーバの `L8TAP status` が返した `out=` を採用**する（`:1048-1049`）ので、`FNX_TAP_OUT` を grow state へ置いてあっても、書き捨て窓の dir を読み違えない。
- **守るべき 1 点（配線で担保済み）**: 台帳の `bank=${L8B2_OUT}/...` 相対参照を解くのはエンジン側なので、**boot 時に渡す `L8B2_OUT` とサイクルの `--out-dir` は同一の 1 本**でなければならない。ctl は `L8B2_OUT=$STATE_DIR/live`（`:260`）と `--out-dir $STATE_DIR/live`（`:364`）を同じ箱から出し、`rollback-delta` も同じ 1 本を渡す（`:452-453`）。
- **拒否・クラッシュ要因は 0 件**（上記 5 点で置き換え済み）。**未実測**は「明示 8010 への live 1 サイクル」そのもの（§9.2 の 12）で、次ターンの `prod_8010_ctl.sh loop once` が最初の 1 発になる。

#### 5.4.3 単体テストランナー自体の網羅監査（`__main__` の位置・**2 件見つかり 2 件とも根治**）

- **実測**: `python3 tools/test_l8b2_pilot.py` は **`Ran 9 tests`**、`python3 tools/test_l8b2_distill.py` は **`Ran 48 tests`** と言っていた。両ファイルとも `def test_` は **49 本**／**76 本**ある（`grep -c` 実測）。
- **真因**: ファイルの**途中**に `if __name__ == "__main__": unittest.main(verbosity=2)` が挟まっていた ―― pilot は `tools/test_l8b2_pilot.py:152`（`class Shape` の直後）、distill は `tools/test_l8b2_distill.py:959`（`class ForkBlockRule` の直後）。Python はその行で `unittest.main()` を走らせて `SystemExit` するため、**その後に定義されているクラスが 1 度も収集されない**（pilot は `FreshScratch` 以降 40 本、distill は `EngineContracts` / `FoldLedger` / `PerItemPairWindows` 28 本）。distill の 76 本が `unittest.TestLoader().loadTestsFromModule()` では正しく集まることも同じターンで確かめた（収集 76 / 実行 48）。
- **根治**: 途中のブロックを消し、**ファイル末尾に 1 本だけ**残した（pilot は EOF に既存の 1 本があったので削除だけ。distill は EOF へ移設）。実測は **`Ran 49 tests / OK`**（`logs/tmp/s8b19_pilot_full.txt`）と **`Ran 76 tests / OK`**（`logs/tmp/s8b19_distill.txt`）で、**死んでいた 68 本も全部 pass**。他の 5 ファイル（`test_l8b2_online_idle` 72／`test_l8b2_idle_loop` 27／`test_prod_8010_routes` 23／`test_l8_bench_online` 9／`terminal/serve/test_l2_fold_hot_reload` 29）は `def test_` の数と `Ran` が一致し、同種 0 件。
- **含み**: §4.12 で入れた **1 問 1 窓の suffix 整列回帰（`PerItemPairWindows` 15 本）は、その後のどのターンでも実行されていなかった**。今回の 1 周で初めて全部走った。

---

### 5.5 Step 8z：ゼロブートの速度・I/O 劣化の根治と、成長ループの自発的なスロット返却（PR #25・2026-12-30）

§5.4 で `zeroboot-grow` を本番の既定にして最初の 1 走を回したところ、**`classic` の 80〜90 tok/s に対して 30〜50 tok/s** まで落ち、定常的なディスク I/O が止まらない症状が出た。Step 8z はその 3 点を根治した段（PR #25 / ブランチ `feat/step8-zb-perf-fix`・**host 側 C++ と Python / Bash のみ**）。

#### 5.5.1 症状（本番 `8010`・`grow_state_8010/strata-tp.log` と `free -h` の read-only 実測）

| # | 症状 | 一次ログ |
|---|---|---|
| 1 | 空き RAM 27〜34 GiB あるのに**毎層ページキャッシュを返却し続ける**：`streamed expert pages handed back: 4912.0 GiB in all (1 MiB this layer), 34.5 GiB of room under a floor of 4096 MiB; this process has its own pages out on swap` | `logs/tmp/s8b22_step1_swapfloor_bench.log:31`（解析は `logs/tmp/s8b21_zb_perf_audit.md:47-48`） |
| 2 | `l2: dyn` が **0 件空振り**で 5070 ヒットが 9.6% に張り付き、`outside with none (a first-tier slot for good)` に 20,403 行が混ざっていた | `logs/tmp/s8b21_zb_perf_audit.md`（実ログは `grow_state_8010/strata-tp.log:1182-1198`） |
| 3 | 成長ループが対話の合間に走り、1 回は **41 分**スロットを占有した（`--idle-settle-s 15`） | `logs/tmp/s8b27_pr_body.md`（`grow_state_8010/grow_loop.log` の観測） |

症状 1 の真因は `FNX_ZB_SWAP_FLOOR_MIB`（既定 `0`）が **`VmSwap` の"level"**を見ていたこと。一度よそに追い出されたページは以後 `VmSwap` に残るので、**34 GiB の空きの下で毎層 `DONTNEED` が発火し続けた**。症状 2 は候補選出が**ローダのスナップショット `cw.ec_slot0`（`model.hpp:242` / `model.cpp:522`）**を見ていたことで、ゼロブートは着席時にカードの LIVE 表だけを書く（`engine.cu:1675-1706`）ため**この表は全 `-1` のまま**。結果、idle refill が埋めた **24,456 席（2 カードで 12,228 行）**の最ホット行を 5070 へ重複昇格させていた（`l2_offload.cu:3425-3443` に実測付きで記録）。

#### 5.5.2 実装（4 コミット・新規 CUDA カーネル 0・`cuobjdump` 差分 0 行）

| コミット | 内容 |
|---|---|
| `8ad03fd7a` | 成長ループが窓境界でスロットを返す：`GET /metrics` の **`live.state` / `live.queued`** を読む（`server.py:6412-6420`。この API には `activity` ブロック自体が無く、`activity.in_flight`（`server.py:6551-6553`）は別物）、連続無操作ゲート、`--max-cycle-s`、`SIGTERM` の窓境界着地 |
| `5abf49607` | スワップ床を**増分判定**へ（`zero_boot.hpp:478-530` の `parse_swap_gate`）、ゼロブートの**ファイル昇格**（`l2_offload.cu:3579 / :3603 / :3865`、`l2_offload.hpp:105-129`）、`FNX_L2_DYN_FILE` / `_N` |
| `15c9e5e94` | 2 本の 8010 ルートスクリプトを Step 2A build へ載せ替え、ベンチノブを `run.json` の `"env"` まで通す |
| `4506786ee` | **L1 既載行の重複昇格を止める**：`relay::held_by_a_first_tier_seat(zero_boot, plan_says, seat_says)`（`l2_relay_undo.hpp:145-147`）を idle refill / dry-run / 実 re-lay の 3 所で共通参照（`l2_offload.cu:3610 / :3659 / :3812`）。席計画（`l2_fill_order.hpp:79-134`）は**ゼロブートのときだけ**問い、`classic` は `ec_slot0` のまま 1 バイトも変わらない |

変更ファイルは `engine/src/split/src/{l2_offload.cu,l2_offload.hpp,l2_relay_undo.hpp,model.cpp,zero_boot.hpp}`・`engine/src/split/tools/{l2_relay_undo_test.cpp,zb_page_drain_test.cpp}`・`scripts/{deploy_prod_8010_grow.sh,prod_8010_ctl.sh}`・`tools/{l8b2_idle_loop.py,l8b2_online_idle.py,l8b2_pilot.py}` とテスト 3 本。**新規 CUDA カーネル 0・新規 stream 0**、Gate B は `cuobjdump --dump-resource-usage -arch sm_75` が基準比**差分 0 行・シンボル 3,542 個不変**（`logs/tmp/s8b26_gateB.txt`）。**stage バイナリは `5eeee89ebaa46d46dc92db01224f4a9b`**、出荷バイナリ `443db65350dbde071a851c9350f419be` は不変。

#### 5.5.3 ノブ（engine 既定と `zeroboot-grow` 既定は別物）

| engine env | engine 既定 | `zeroboot-grow` 既定 | 出处・撤退ノブ |
|---|---|---|---|
| `FNX_ZB_SWAP_FLOOR_MIB` | **未設定 = `VmSwap` 増分判定**（＋ ROOM 床） | 未設定のまま | `zero_boot.hpp:478-530`。明示数値 = 従来の絶対レベル、**`-1` = SWAP 節だけ無効**（`ZB_SWAP_FLOOR_MIB` で渡す） |
| `FNX_ZB_DRAIN_FLOOR_MIB` | **4,096 MiB**（`MemAvailable` と cgroup 空き の狭い方） | 同上 | `zero_boot.hpp:451 / :469`。`0` 以下で床なし（`zero_boot.hpp:363`） |
| `FNX_ZERO_BOOT_HYDRATE_ROWS` | **64 席** / quiet boundary | **1,024 席** | `sfnx.cpp:1396` / `prod_8010_ctl.sh:329`。`FNX_ZERO_BOOT_HYDRATE=0` で refill 自体を止める |
| `FNX_L3_CAP_MIB` | **4,096 MiB** | **8,192 MiB** | `zero_boot.hpp:196-208`。負値で上限なし |
| `FNX_L2_DYN_FILE` | **1**（ゼロブートのときだけ効く） | 1 | `l2_offload.hpp:105-116`。**`0` でファイル昇格だけ即無効** |
| `FNX_L2_DYN_FILE_N` | **16 行** / 1 回 | **64 行** / 1 回 | `l2_offload.hpp:129` / `prod_8010_ctl.sh:331` |
| `FNX_PF_DELTA_FOLD_MIB` | 128 MiB（上限 clamp 256） | **256 MiB**（6 rank 項を収容） | `delta_fold.hpp:120-132` |
| `FNX_PF_DELTA_FOLD_DEC` | 1（`FNX_PF_DELTA_FOLD` の内側でのみ） | 1 | `l2_dec.cu:760` |

3 つの grow 既定（`ZB_HYDRATE_ROWS` / `L3_CAP_MIB` / `L2_DYN_FILE_N`）は**運用者が同名 env を渡すとそれが優先**し、**明示的に空にすれば engine 既定へ戻る**（`prod_8010_ctl.sh:329-337`）。整数で無い値は `rc=66` ではねる。`switch classic` では `GROW_KNOBS`（`prod_8010_ctl.sh:87-95`）が 27 個を必ず `env -u` で消す。

#### 5.5.4 実測（同一機・同一 workloads・`logs/tmp/s8b26_step2b_defaults_bench.log`）

| 指標 | Step 8z 前（`s8b21` / `s8b22`） | Step 8z 既定（`s8b26`） |
|---|---|---|
| 毎層のページキャッシュ返却 | **4,912.0 GiB**（累計・毎層 1 MiB） | **32.0 GiB**（`s8b26_step2b_defaults_bench.log:80`） |
| `loaded in` | ―― | **48.6 s**（同 `:59`。idle refill はこの後に走り 2,970 席 / 5.87 GiB まで埋まる。同 `:63-67`） |
| 短文 Prefill（66〜76 token） | 8.1〜15.3 s | **2.16〜2.22 s**（起動直後の 1 発 9.16 s → 4.58 → 3.06 s と収束。同 `:83-100`） |
| Decode | 87〜848 ms / round | **27.32 ms / round**（同 `:100`）。`classic` は同一機で **26.25 ms**（`logs/tmp/s8b21_zb_perf_audit.md:153`）＝**約 4% 及ばず** |
| `l2: dyn` | 0 件空振り・9.6% 張り付き | 5070 ヒット 10.1〜15.2% が動き、境界ごとに `swap: 64 pairs (0 with a first-tier slot, 64 out of the model's file) in 7.5 ms`（推定 +2,567〜+11,701 picks）。同 `:84-102` |
| L1 既載の計上 | `0 held by a first-tier slot for good`（嘘） | **9,306〜9,675 件**を正しく計上（同 `:84-101`） |
| Host RAM / 5070 | ―― | `Mem: 27Gi available` / RTX 5070 空き **1,687 MiB**（同 `:104-107`） |

Gate A は C++ 51 run 中 52 本中 51 pass（fail は `card_check_test` 1 本＝GPU カード必須の既知項目）、ASan/UBSan 出力 0 行。CI の Checks は `main` と 17 job 完全一致で、`cpu CMake preset` の赤は `main` 側にもある既存の失敗（`convert_parallel_test.cpp.o`）。

#### 5.5.5 本番 `8010` の現状（read-only・2026-12-30 17:30 時点）

- `strata-tp/prod_8010.route` は **`zeroboot-grow`**、`GET /health` は **200**。
- 成長ループは常駐中（`grow_state_8010/loop.pid`）。`grow_loop.log` には新網が実発火した行が残っている：`skipped: the server is serving right now (live.state=reading, queued=0)`、`skipped: the slot was asked back while the loop waited 600.0 s for a quiet boundary: the server has a request to serve again (live.state=generating, queued=0)`、`SIGTERM received during a cycle`。
- 同じ 1 走は窓 0〜11 を閉じて `live/distill_*.json` と `live/graduates_*.txt` を 6 席分書き、**窓境界でスロットを返した**（`state.json` は `cycles: 0` / `promotes: 0` のまま＝採用には至っていない）。`live/adopted/` は**空**。
- 手動 `--rollback-to` の 1 発は `state.json` の history に `"action":"rollback_to","took_ms":3.0,"reason":"asked by hand"` として残った（**無停止 3 ms の実測**）。

#### 5.5.6 §5.4 から差し替わった点と、まだ実測していない点

- §5.4 の表に書いた stage MD5 **`04112f5a212f74a7dae866b0fb50257a` は `5eeee89ebaa46d46dc92db01224f4a9b` へ更新**（`prod_8010_ctl.sh:60`）。`--idle-settle-s 15` は **`600`（10 分連続無操作）** へ、`--max-cycle-s 1800` が加わった（`prod_8010_ctl.sh:79-80`）。`--min-gain 0.08` は §4.17 の TP2 ±1 問ゆらぎ決着のまま。
- **§5.4.2 の「明示 8010 への live 1 サイクル未実施」は解消**（上記 5.5.5 の窓 0〜11 と skip 実発火）。**未実施のまま**は ① 本番での **promote 1 件と `adopted/gen_0001` の実生成**（`s8b26` 走は `--no-loop` 相当でサイクル完走せず）、② `--pf-stage-mib 0` 起動拒否、③ `adopted/gen_NNNN` を載せた 8010 の長時間稼働。§9.2 の 12 はこの 3 点に絞って残す。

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

- 実測（2026-12-27 夕方・`split_warm_runs()` と hull 門の分離を入れた段・`CUDA_VISIBLE_DEVICES=""`）: C++ 単体 **51 run 中 50 pass / 1 fail**（fail は `card_check_test` のみ = GPU 実機前提の環境既存 failで、Step 7 基準 `logs/tmp/s7a_gateA_cpp.txt` / `logs/tmp/s7c_gateA_cpp.txt` と同じ収支 51 / 50 / 1）、**-Wall -Wextra の診断 0 行**（`logs/tmp/s8a_gateA_cpp.txt` の `build_diag_total=0`）。`zb_cluster_fill_test` は **74 check / 0 fail**（HEAD ソースを同じ flags で再コンパイルすると 50 check なので、今回の +24 が一次検証できる: case 4 の hull 門 6 check（1 行は常に受理・`cluster_hull_fits()` と `touch_cluster()` の判定一致・母艦型のスライスでは 2 行以上を拒否・拒否 run でも `hint_cluster()` は通り・model mapping へ 1 バイトも書かない）と case 7 の分割 18 check（1 層の連続専門家が 1 個の run へ畳まる collapse の再現、part が run を隙間・重複なく覆うこと、しきい値幅の維持、geometry 不変、`fan_out` へ worker 数以上の ITEM、unsplit 1 個なら worker 1 本 / 分割後なら 8 本、`threads * threshold` 未満は素通し、空 part 0）。Python は l7 6 モジュール **Ran 224 tests / OK**。
- 実測（2026-12-27 夜・拒否ハルの read-ahead を閉じた dense 門の段・`CUDA_VISIBLE_DEVICES=""`）: C++ 単体 **51 run 中 50 pass / 1 fail**（fail は `card_check_test` のみ = GPU 実機前提の環境既存 failで、Step 7 基準 `logs/tmp/s7a_gateA_cpp.txt` / `logs/tmp/s7c_gateA_cpp.txt` と同じ収支 51 / 50 / 1）、**-Wall -Wextra の診断 0 行**（`logs/tmp/s8a_gateA_cpp.txt` の `build_diag_total=0` / 実行記録 `logs/tmp/s8a_gateA_v9.log`）。`zb_cluster_fill_test` は **82 check / 0 fail**（§3.10 の 74 check から +8）。追加した 8 check は dense 門 `hint_cluster_if_dense()` の契約そのもので、①母艦型スライスで拒否されるハル（`card0` の 0..3・`card1` の 4..12・拒否 geometry）は **0 を返して madvise を 1 回も出さない**、②walk とちょうど同じ範囲のハルと 1 行 run は 1 回以上の wide hint、③**geometry 4 種 × 範囲総当りで `cluster_hull_fits()` の答えと完全一致**（密な範囲だけ先読みする）、④`read_spans()` が拒否する範囲（逆順・外側の expert・空）でも 0、⑤hint の出し入れで model mapping（gate / up / down 表）が 1 バイトも動かないこと。comment の実測値を 48 層平均（1.2847 / 1.3203 倍）へ訂正したあとのソースでも `zb_cluster_fill_test` 単体を同じ flags で再コンパイルし、**診断 0 行 / 82 check / 0 fail** を確認した（`logs/tmp/s8a_zb_recheck_build.txt`・`logs/tmp/s8a_zb_recheck.txt`）。Python は l7 6 モジュール **Ran 224 tests / OK**（`logs/tmp/s8a_pyl7_v8.txt`）。

- 実測（2026-12-27 深夜・`l3_pool.hpp` の pin / drop 順序対を閉じた段・`CUDA_VISIBLE_DEVICES=""` で GPU と本番 `8010` 非接触）: C++ 単体 **51 run 中 50 pass / 1 fail**（fail は `card_check_test` のみ = GPU 実機前提の環境既存 failで、Step 7 時点の基準 `logs/tmp/s7a_gateA_cpp.txt` / `logs/tmp/s7c_gateA_cpp.txt` と同じ収支 51 / 50 / 1）、**-Wall -Wextra の診断 0 行**（`logs/tmp/s8a_gateA_cpp.txt` の `build_diag_total=0`）。`l3_pool_test` は **`all cases ok`**（t8 stress は 64 回を越えた再試行で `yield` しながら 120 s の wall clock まで粘り、`all cases ok` で抜けた。§3.12 の 120 反復は同じソースの build に対する実測）、`zb_cluster_fill_test` は **82 check / 0 fail**（§3.11 の 82 check からソースを変えていないので同数のまま）。Python は l7 6 モジュール（`test_l7_artifact` / `test_l7_bundle` / `test_l7_hints` / `test_l7_scaffold` / `test_l7_synth` / `test_l7_distill`）で **Ran 224 tests / OK**（`logs/tmp/s8a_pyl7_v9.txt`）。テストバイナリ 51 本はすべてソースの最終編集（`l2_evac_book.hpp` の 20:42:48）より後にビルドしたものを走らせている（`find -newer` で 51 / 51）。

### 6.2 Gate B

- `build_sm75` 再ビルド・警告 0。
- `cuobjdump --dump-resource-usage -arch sm_75` = **7,533 行で `logs/tmp/s3i_res.txt` と差分 0 行**、`sm_75 34 / sm_120 35 / sm_120a 1` の ELF 構成不変、新規カーネル 0。
- 4 バイナリ MD5（出荷 `443db65350dbde071a851c9350f419be`・stage `0a79c225fd11d1483f5cdc852f18a7a1`・`bank_split` `bae5921f52bc1ec0ac1996f27fcdd5a1`・`l7_adopt` `9450b69a238585170eb657a37cf4996f`）と `draft_vocab_en.bin` の存在確認（stage 更新時は stage 側だけ新値へ同期し、**出荷は触らない**）。
- docs / links / Pages / 用語チェック（`tools/check --only docs`、`tools/check_links.py --anchors`、`tools/pages_build.py`、`logs/tmp/pages_verify.py`）。
- 実測（2026-12-27・`build_sm75` 増分ビルドのみ / 出荷は `--deploy` せず読むだけ）: ビルド rc=0・gcc 警告 0 行、**stage MD5 `b3d0f6490425e71ab7a7557a21a7fb15`**、`cuobjdump --dump-resource-usage -arch sm_75` は 7,533 行で基準 `logs/tmp/s3i_res.txt` と **差分 0 行**、シンボル 3,542 → 3,542（既存シンボルの増減 0・追加レコード 0）、ELF の arch 構成 sm_75 34 / sm_120 35 / sm_120a 1 のまま（`logs/tmp/s8a_gateB.txt`）。出荷 `engine/strata-split-2-sm75` は `443db65350dbde071a851c9350f419be` の不変を確認。
- 実測（2026-12-27 午後の再ビルド・`CUDA_VISIBLE_DEVICES=""` / `nice` 増分のみ / 出荷は読むだけ）: ビルド rc=0・gcc 警告 0 行・error 0 行、**stage MD5 `bf9cd9228ead86846d3fbea097268862`**（`build_sm75/src/split/strata-split-2` と `logs/tmp/gatec_step1/stage_strata/engine/strata-split-2-sm75` が同値）、`cuobjdump --dump-resource-usage -arch sm_75` は 7,533 行で基準 `logs/tmp/s3i_res.txt` と **差分 0 行**、シンボル表 3,542 → 3,542（既存の増減 0・追加レコード 0）、ELF arch 構成 sm_75 34 / sm_120 35 / sm_120a 1 のまま（`logs/tmp/s8a_gateB.txt`）。出荷 `engine/strata-split-2-sm75` は `443db65350dbde071a851c9350f419be` の不変。前段の実測（stage `b3d0f6490425e71ab7a7557a21a7fb15`）は run/20261227-124508 を走らせた stage で、上記の根治で置き換わった。

- 実測（2026-12-27 夕方・`split_warm_runs()` / `cluster_hull_fits()` / 拒否ハルの read-ahead 後・`build_sm75` 増分のみ / 出荷は読むだけ）: ビルド rc=0・gcc 警告 0 行・error 0 行、**stage MD5 `a58d4b41c8a9515bf602568bee501665`**、`cuobjdump --dump-resource-usage -arch sm_75` は 7,533 行で基準 `logs/tmp/s3i_res.txt` と **差分 0 行**、シンボル表 3,542 → 3,542（既存の増減 0・追加レコード 0）、ELF arch 構成 sm_75 34 / sm_120 35 / sm_120a 1 のまま（`logs/tmp/s8a_gateB.txt`）。出荷 `engine/strata-split-2-sm75` `443db65350dbde071a851c9350f419be`・`bank_split` `bae5921f52bc1ec0ac1996f27fcdd5a1`・`l7_adopt` `9450b69a238585170eb657a37cf4996f`・`draft_vocab_en.bin` 162,100 B はいずれも不変。前段の stage `bf9cd9228ead86846d3fbea097268862` は run/20261227-142654 / -152004 / -164227 を走らせたもので、上記の根治で置き換わった（`logs/tmp/gatec_step1/run_gatec_step1.sh` の stage MD5 梯子 14 枝と `logs/tmp/s7b_mock_mutation.sh` の梯子変異アンカーも同値へ同期）。
- 実測（2026-12-27 夜・拒否ハルの read-ahead を閉じた段・`build_sm75` 増分のみ / 出荷は読むだけ）: ビルド rc=0・gcc 警告 0 行・error 0 行、**stage MD5 `5c76ef63354426a5dc57559c7315caa9`**、`cuobjdump --dump-resource-usage -arch sm_75` は 7,533 行で基準 `logs/tmp/s3i_res.txt` と **差分 0 行**、シンボル表 3,542 → 3,542（既存の増減 0・追加レコード 0）、ELF arch 構成 sm_75 34 / sm_120 35 / sm_120a 1 のまま（`logs/tmp/s8a_gateB.txt`）。この段でソースへ足したのは `expert_fill.hpp:446-450` の dense 門だけで、新規 CUDA カーネル 0・新規 pinned 0・mlock 0・CUDA stream / event 0。直前段（`a58d4b41c8a9515bf602568bee501665`）からの再ビルドは comment の実測値訂正のみで、リンク成果物は同一 MD5 のまま（comment が byte に効かないことの確認）。出荷 `engine/strata-split-2-sm75` `443db65350dbde071a851c9350f419be`・`bank_split` `bae5921f52bc1ec0ac1996f27fcdd5a1`・`l7_adopt` `9450b69a238585170eb657a37cf4996f`・`draft_vocab_en.bin` 162,100 B は不変。（この stage 値はその後の再ビルドで置き換わった。dense 門の呼び手を配線し終えたソースで組み直した現行の stage MD5 と、runner 梯子の同期は下記の行）
- 実測（2026-12-27 19:58・dense 門とその呼び手 3 箇所を配線し終えた最終ソースでの再ビルド・`build_sm75` 増分のみ / 出荷は読むだけ）: ビルド rc=0・gcc 警告 0 行・error 0 行、**stage MD5 `c399eff78828e2cceaecc447da962f8f`**（`build_sm75/src/split/strata-split-2` の mtime 19:58:38 は 3 ファイルの最終編集 19:31:27 / 19:31:37 / 19:32:48 より後）、`cuobjdump --dump-resource-usage -arch sm_75` は 7,533 行 / 844,076 B で基準 `logs/tmp/s3i_res.txt` と **差分 0 行**、シンボル表 3,542 → 3,542（既存の増減 0・追加レコード 0 = 新規カーネル 0）、ELF arch 構成 sm_75 34 / sm_120 35 / sm_120a 1 のまま（`logs/tmp/s8a_gateB.txt`）。前段の 19:16 ビルド（そのときに記録した stage MD5 は `5c76ef63354426a5dc57559c7315caa9`）はソースの最終編集より前の成果物で、同じソースから組み直すと上記の `c399eff78828e2cceaecc447da962f8f` になった。この 3 ファイルに `__LINE__` 依存はないので、19:16 のあとに入った dense 門の呼び手配線が反映された結果と見る（実測で確定したのは「今のソース × 今のビルド」の MD5 の方）。runner の stage MD5 梯子 14 枝（`logs/tmp/gatec_step1/run_gatec_step1.sh:555-581`）と `logs/tmp/s7b_mock_mutation.sh:148 / :447 / :605` の梯子 anchor も同じ値へ同期した。出荷 `engine/strata-split-2-sm75` `443db65350dbde071a851c9350f419be`・`bank_split` `bae5921f52bc1ec0ac1996f27fcdd5a1`・`l7_adopt` `9450b69a238585170eb657a37cf4996f`・`draft_vocab_en.bin` 162,100 B は不変。
- 実測（2026-12-27 深夜・`l3_pool.hpp` の pin / drop 根治後の再ビルド・`build_sm75` 増分のみ / 出荷は読むだけ）: ビルド rc=0・gcc 警告 0 行・error 0 行、**stage MD5 `b0f1f21044901dc3c843f5b96b22f4d2`**（`build_sm75/src/split/strata-split-2` の mtime 20:49:46 は 4 ファイルの最終編集 20:42:48 より後。`logs/tmp/gatec_step1/stage_strata/engine/strata-split-2-sm75` はこの実体への symlink で同値）、`cuobjdump --dump-resource-usage -arch sm_75` は 7,533 行で基準 `logs/tmp/s3i_res.txt` と **差分 0 行**、シンボル表 3,542 → 3,542（既存の増減 0・追加レコード 0）、ELF arch 構成 sm_75 34 / sm_120 35 / sm_120a 1 のまま（`logs/tmp/s8a_gateB.txt`）。この段でソースへ足した命令は `l3_pool.hpp` の drop 側 fence 1 本と rollback の分岐だけで、**新規 CUDA カーネル 0・新規 pinned 0・mlock 0・CUDA stream / event 0**、4 ノブは既定 OFF。出荷 `engine/strata-split-2-sm75` `443db65350dbde071a851c9350f419be`・`bank_split` `bae5921f52bc1ec0ac1996f27fcdd5a1`・`l7_adopt` `9450b69a238585170eb657a37cf4996f`・`draft_vocab_en.bin` 162,100 B（`f674c9341b56f3f8c495f67daac6fd7c`）は不変。前段の stage `c399eff78828e2cceaecc447da962f8f` は run/20261227-201539（Run 22a で `rc=139` を踏んだ段）を走らせたもので、上記の根治で置き換わった（`logs/tmp/gatec_step1/run_gatec_step1.sh` の stage MD5 梯子 14 枝と `logs/tmp/s7b_mock_mutation.sh` の梯子アンカー 3 箇所も同値へ同期し、古い値は両ファイルから 0 件）。

### 6.3 Gate C（実機・ランナー `logs/tmp/gatec_step1/run_gatec_step1.sh`）

- `--step8a` / `--step8a-only`（**Run 22a / 22b**・ランナー結線済み、**実機 Gate C は run/20261228-012514 まで 9 走実施し、9 走目で `PASS 76 / WARN 7 / FAIL 0`（Gate C 通過）**（§3.7 〜 §3.15））:
  - **Run 22a（エンジン非起動）**: 4 ノブ既定 OFF をソースで一次確認（`env_says` = ちょうど `"1"` / `env_int("FNX_ZB_CLUSTER_MIN_ROWS", 0)` / clamp の 1..64）+ CPU 単体 5 本（`zb_cluster_fill_test`・`expert_fill_test`・`l3_pool_test`・`zb_fan_out_test`・`zb_page_drain_test`）+ Gate B の sm_75 収支照合 + 資産枚数。判定は `s8a_default_off` / `s8a_cpu_all` / `s8a_gate_res` / `s8a_assets`。
  - **Run 22b（stage を 3 回おこす同一条件対照 / arm 構成は run/20261227-211500 で確定）**: 共通 env は `FNX_ZERO_BOOT=1 FNX_PF_TIMING=1 FNX_L4_CATALOG=<4a のクリーン台帳> FNX_L4_PF_BANK=1`。**起動順は arm1 = `FNX_ZB_CUT_PARALLEL=1`（cut 並列のみ / 次層 hint 無し / 参考対照）→ arm2 = 8a ノブ無し（判定の基準）→ arm3 = arm2 + `FNX_ZB_CUT_PARALLEL=1` + `FNX_ZB_LOOKAHEAD=1`（8a ON / 判定側）**（同一プロンプト・同一 greedy）。**`FNX_ZB_CLUSTER_MIN_ROWS` は既定ではどの arm にも渡さない**（この母艦では fan-out の粒度で wide 読みが 1 度も通らず、`CUT_PARALLEL` と束ねたままでは cut の短縮と geometry 順 walk の損失が相殺して両方の寄与が測れなかったため / §3.13）。`GATEC_S8A_CLUSTER_MIN_ROWS=<N>` を明示した環境だけ arm1 / arm3 の両方へ同じ値で添える（`run_gatec_step1.sh:9453-9457`）。`FNX_ZB_BANK_COOL` は決着済みなので arm に入れない。
  - **「1 番目の arm が `8010` の残存ページキャッシュの恩恵を受ける」という §3.7 〜 §3.9 の前提は run/20261227-164227 で否定され、run/20261227-211500 でも裏付けられた**（1 番目の arm の起動前 `Cached` は 27,314,296 kB / 26,724,476 kB と毎回最小なのに prewarm が最も遅い。`/proc/sys/vm/drop_caches` は運用者から書けず 3 arm とも `DROP_CACHES=denied`）。**判定はノブ条件が 1 対 1 で揃う arm2 → arm3 だけで行う**（公平性は arm2 / arm3 の `Cached` 差で実測。run/20261227-164227 は 42,732,628 / 42,053,788 kB = 1.6 % 差）。arm 記録には `DROP_CACHES` と起動前 `Cached` / `MemAvailable`（`PREBOOT_CACHE_KB`）を残し、arm1 の生値は同じ行の `参考対照` として残す。
- 判定 20 本: `s8a_arm_off` / `s8a_arm_cut` / `s8a_arm_para`、**`s8a_cut_shorten`**（`l2pf: slot rows cut and copied` を **arm2（8a OFF / コールド）→ arm3（8a ON / コールド）** の 1 対 1 で比較。判定 helper は `hard` mode = **短縮しなかったら FAIL**）、`s8a_warm_total`（prewarm + cut の合計を arm2 → arm3。arm1 の生値は `参考対照` として同じ行に残す）、`s8a_lookahead_worth`（arm2 → arm3 の上乗せ = 仕事を増やさない契約。run/20261227-152004 では 56,306.1 → 55,719.4 ms = -1.0%）、**`s8a_lookahead_async`**（arm3 の next-layer が自層 prewarm の 25% を越えたら FAIL = 待ち込む読みへ戻ったことの検出。run/20261227-124508 では 41,637.4 ms = 2,827%、非同期 hint へ改めた run/20261227-142654 / -152004 では 2.9 ms / 3.0 ms = 0.0%）、`s8a_load_seconds`（`loaded in X s` を arm2 → arm3。run/20261227-152004 では 91.9 → 91.3 s）、`s8a_prompt_ms`（長文 1 本の `prompt_ms` を arm2 → arm3。run/20261227-152004 では 38,546.0 → 35,939.0 ms = -6.8%）、**`s8a_off_quiet`**（`LOOKAHEAD` を立てない arm1 / arm2 に next-layer 印字が 1 行も無いこと。**判定単位は load trace の印字行数**で、`s8a_next_printed()` は **rc 0 = 印字 1 行以上（FAIL 側）/ rc 1 = 印字 0 行（PASS 側）**。未印字の `?` / 空 / `0` は 0 calls と同じ意味）、`s8a_answer_cut` / `s8a_answer_para`（8a ON の arm の生成文が arm2（8a OFF）と 1 バイト一致）、`s8a_repeat_*`（同一プロセス内 greedy の 2 本。sha 一致 = PASS、**両応答が `det_sanity` と同じ 2 段門を通る冒頭トークンの near-tie は WARN**（門 = 文字化け 0 + 列挙が `first_primes(n)` と先頭から途切れなく一致し、`finish=stop` は 20 個以上 / `finish=length` は 1 個以上 = `max_tokens` の正常打ち切り）、文字化け・素数でない数・とび・重複・`stop` で 20 個未満・空・stats 未読は FAIL）、**`s8a_status_keys_*`（`/v1/l2/status` キー集合不変。基準 JSON は Run 22 自身が同じ run/ から自己採取する）**、`s8a_streams_*`、`s8a_bank_rows_*`、`s8a_banks_home_*`、`s8a_src_untouched`（原本 inode / size / mtime 不変）、`s8a_restore`、`s8a_binaries`（出荷 md5 非改変）、`s8a_time`。終端で既存の `Xid 0`・全バンク active・`8010` 自動復旧を踏む。
  - **応答・bank・arm 完走の fail-closed 門（run/20261227-234150 で塞いだ 5 穴 / §3.14）**: `det_answer_state`（`run_gatec_step1.sh:1472`）が応答を `OK / EMPTY / ERROR` の 3 値で返し、`det_sanity`（`:1518`）・`det_cmp`（`:1238-1239`）・`det_soft_cmp`（`:1266-1267`）・`det_repeat_cmp`（`:1318-1319`）は OK 以外を PASS にしない（error 応答や改行 1 文字だけの応答が WARN / 1 バイト一致 PASS に化けない）。**思考だけで `max_tokens` に当たって `content` が空**（実測 chars=217 / 218）は `OK` のまま WARN に留める。`s8a_banks_verdict`（`:9664`）は `banks_total >= 1` を必須条件にして `0/0` を必ず FAIL にする。`s8a_err_lines`（`:9653`）は `failed:` / `out of memory` / `native ERR` / `engine stopped unexpectedly` を数える（読めないログは 0）。`s8a_arm_complete_verdict`（`:9690`）は応答 3 本の state・arm 終了時点の engine 生存・異常印字 0 行・`l4fill` が 0 行で終えた pass 0 本・arm 記録の key 揃いの 5 材料で完走を見るので、`s8a_arm_{cut,off,para}` は boot 成功だけでは PASS にならない。追加の **`s8a_boot_conditions`**（`:9721` / rec `:10038`）は 3 arm の boot 時点 free（tier card / cards min / host 残り）を engine 印字から取り、判定ペア arm2 → arm3 が 同じ枠で boot したかを WARN として残す（`nvidia-smi` は呼ばないので GPU に触れない）。
（Run 19 の門は `STEP7B_ONLY`、Run 20 の門は `STEP7C_ONLY`、Run 21 の門は `STEP8A_ONLY` で除外）。生成物は `run/<stamp>/s8a/` の中だけ。
  - 実測は §3.7 に run/20261227-124508（cut -12.3% PASS・`BANK_COOL` 否定決着・次層同期読込 41,637.4 ms と `loaded in` +29.1 s の解析）、§3.8 に再走の run/20261227-142654（PASS 73 / WARN 6 / FAIL 3 = FAIL はランナー側 3 件だけ）、**§3.9 に run/20261227-152004（PASS 75 / WARN 3 / FAIL 4 = 3 原因すべてランナー側で、arm 順を確定させた Run）**を記録した。Step 8a の実装側の到達点は 9 走目 run/20261228-012514 で確定し、同じコールド条件の arm2 → arm3 で **cut 11,326.0 → 9,506.8 ms（-16.1%）**、**prewarm + cut 合計 24,357.0 → 21,892.2 ms（-10.1%）**、**長文 `prompt_ms` 24,689.4 → 23,038.1 ms（-6.7%）**、**`loaded in` 62.0 → 56.7 s（-8.5%）**、**次層 hint 0.6 ms / 47 calls（自層 prewarm 12,385.4 ms の 0.0%）** を実測して FAIL 0（§3.15）。§3.6 の算術は cut 側のみ実測で支持され、先読み側は同期実装だと悪化するという反証付きで更新した。**§3.10 に 4 走目 run/20261227-164227（+35 s が順序バイアスではなくエンジン側の 3.66 倍後退だと確定し、`fan_out` の worker 数崩壊と hull 5/4 門を 1 度も通らないことを真因として確定）**、**§3.11 に 5 走目 run/20261227-182945（`split_warm_runs()` で 3.66 倍後退が解消したことと、拒否ハルへの read-ahead が prewarm を boot +4,806.9 ms / 長文 pass +5,202.8 ms 悪化させることを確定）**、**§3.12 に 6 走目 run/20261227-201539（Run 22a の `l3_pool_test rc=139` を `l3_pool.hpp` の pin / drop の Dekker 対として確定）**、**§3.13 に 7 走目 run/20261227-211500（`long prompt_ms` +9,059.2 ms の真因が geometry 順へ組んだ walk の並びだと確定し、`wide_warm_parts()` で wide 読みを密な part だけへ閉じ、Run 22b から `CLUSTER_MIN_ROWS` を arm から外した）**を記録し、**§3.14 に 8 走目 run/20261227-234150（arm3 が 2 本目の prefill で `prefill: hc read: out of memory` を出し、それを WARN / PASS へ緑していた 5 穴を塞いだ）**、**§3.15 に 9 走目 run/20261228-012514（`PASS 76 / WARN 7 / FAIL 0` で Gate C 通過。`s8a_boot_conditions` が OOM を boot 時点の VRAM 枠の一時狭まりと切り分けた）**を追加した。arm 順・判定 helper・fixture・stage MD5 梯子を実測へ同期した。
  - mock の Run 22 静的検査は **27 本**（`s8a_empty_answer_state_gate` / `s8a_dead_arm_fail_closed` / `s8a_boot_conditions_recorded` / `s8a_off_quiet_line_count` / `s8a_fair_pair_compare` / `s8a_drop_caches_quiet` / `s8a_repeat_near_tie_gate` / **`s8a_refused_hull_no_hint`**）で、**実測 arm と実測応答の値を fixture に採って判定の向きを固定**している（§3.9 / §3.11）。arm の起動順そのものを行番号で検査し、判定名は `rec` などの呼び出しとして立っているかを要求する。Run 22 専用の helper（`s8a_no_print` / `s8a_next_printed` / `s8a_sec_cmp` / `s8a_trace`）は mock 側で実呼び。(14c) `s8a_refused_hull_no_hint` はソースを見て、walk 側に `hint_cluster` の直呼びが無いこと（`l2_pf.cu` / `prefill.cu` の両方）、`hint_cluster_if_dense()` の dense 門 3 トークンが `expert_fill.hpp` に在ること、次層先読みが dense 門を通っていること、実測 run 名 `run/20261227-182945` がソース comment に残っていることを要求する。生成内容側は `det_repeat_cmp` を実呼びし、run/20261227-182945 の実ファイル（`finish=length` で素数 10 個）を fixture に **健全な `max_tokens` 打ち切り = WARN / 素数でない数 = FAIL / 空 = FAIL / `finish=length` で壊れた列 = FAIL** の 4 方向を固定した（新 rec `s8a_repeat_truncated_healthy`）。変異は `logs/tmp/s7b_mock_mutation.sh` に (97)〜(103)・(104)〜(116) に続いて **(116b)(116c)(116d)**（`finish=length` の内容健全 branch・2 から途切れない昇順の接頭辞検査・接頭辞助手そのもの）、**(121)(122)**（walk 側と prefill 側へ拒否ハルの wide read-ahead を戻す）、**(126)(127)(128)**（次層先読みを dense 門の外へ戻す / dense 門の計算を消す / dense 門の return を無効化する）を追加・差し替えた。 2026-12-27 深夜の `l3_pool` 根治では静的検査を **24 本**（`s8a_values_fail_closed` を追加）+ helper 実呼び 7 本（`s8a_missing` の boot 済み / 半分だけ / 記録その物が無いの 3 方向と、`s8a_arm_ran` の 4 方向）へ増やし、静的検査が helper 本体を読む窓を閉じ brace `    }` で止める `helper_body()` へ締めた。変異は **(129)〜(134)**（`S8A_NOFIT` の門を消す / FAIL を WARN へ緩める / `s8a_missing` に値を読ませない / `s8a_arm_ran` の key を違える / 既定 OFF 契約の boot 門を外す / Run 22a の `stdbuf -o0` を落とす）を追加し、実測で **`caught=165 / missed=0 / anchor_problems=0`**（`logs/tmp/s8a_mutN.txt`）を確認した。
- `--step8b1-only`（**Run 23**・Step 8b-1 の 4 段パイロット / 結線済み・**実機未実施**）: 4 バイナリ MD5 と母艦 2 shard のスナップショット → 本番 `8010` の base（`/api/expert-heat` の応答形を含む）採取と停止 → 一時 conf で stage `8002` を `FNX_ZERO_BOOT=1` + `FNX_L4_CATALOG_RELOAD_ALLOW_LIST=1` + `FNX_ROUTE_COUNT=1 FNX_ROUTE_FILE=…` で boot → Stage 1（route 計数の before / after から上位 8 席）→ Stage 2（コード 14 問と一般 6 問の before 採点・教師は任意）→ Stage 3（`alpha = 0` 恒等フォークを run 配下で結晶化）→ Stage 4（`check_inputs` + CRC + 非劣化で 2 目録）→ **無停止 `republish` 往復**（coding へ切り、after を再評価し、normal へ巻き戻す）→ staging GGUF を掃除して終端。判定 42 本と実行契約は §4.9.6。
- `--step8b` / `--step8b-only`（**Run 23a / 23b・8b-2 の設計段階**）: 結晶 0 枚基準 → 8 席結晶 → `republish` → **コード生成評価**・**golden 会話非劣化**・`tier_free_mib` 変化・結晶の `l7_adopt` 同母艦受理／別母艦拒否・座席名の重複 0。帰化で母艦席へ載せる `l2_naturalize` の実効化と、L1 昇格イベントを拾うトリガは 8b-2 で結ぶ（§4.9.3）。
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
| Step 8a 実機 Gate C 再走（Run 22b・run/20261227-142654 / PASS 73 / WARN 6 / FAIL 3） | `logs/tmp/gatec_step1/run/20261227-142654/s8a/arm_{s8aoff,s8acut,s8apara}.txt`（`PRE_MS` / `CUT_MS` / `NEXT_MS` / `LOADED_S` / `LONG_PROMPT_MS` / `DROP_CACHES` / `PREBOOT_CACHE_KB` / `STREAM_*`）・同 run の `s8a{off,cut,para}/strata-tp.log`・`s8a/trace_*_{pre,cut,next}.txt`・`det_*.stats`・同 run の `summary.txt`（FAIL 3 件の原文） |
| Step 8a 実機 Gate C 4 走目（Run 22b・run/20261227-164227 / PASS 72 / WARN 6 / FAIL 4・arm 順は arm1 = cut + cluster / arm2 = 8a OFF / arm3 = arm2 + 次層 hint） | `logs/tmp/gatec_step1/run/20261227-164227/s8a/arm_{s8acut,s8aoff,s8apara}.txt`（`PRE_MS` / `CUT_MS` / `NEXT_MS` / `LOADED_S` / `LONG_PROMPT_MS` / `PREBOOT_CACHE_KB` / `DROP_CACHES`）・同 run の `s8a{cut,off,para}/strata-tp.log`（`l2pf:` が boot / 64 token pass / 長文 pass の 3 節） |
| hull 5/4 門の 48 層解（`first_refused_k` = k=2 で 9 層 / k=3 で 24 層 / k=4 で 15 層） | `logs/tmp/s8a_hull_k.py` と `logs/tmp/s8a_hull_k.json`。算術は `l2_banks.cu:261-354`・`expert_fill.hpp:251-272`・`:342-361` の一次実装そのまま。母艦 GGUF は `.../IQ3_S/Qwen3.8-Flash-Next-GSQ-RCO-abliterated-IQ3_S-00001-of-00002.gguf` のメタ + tensor info のみ（テンソル本体 read 0） |
| Step 8a 実機 Gate C 5 走目（Run 22b・run/20261227-182945 / PASS 69 / WARN 11 / FAIL 2） | `logs/tmp/gatec_step1/run/20261227-182945/s8a/arm_{s8acut,s8aoff,s8apara}.txt`・同 run の `s8a{cut,off,para}/strata-tp.log`（pass 内訳と `l3: cold expert rows`）・`det_s8acut{,b}.json` と `det_s8a{cut,off,para}long.stats`・`s8a/trace_*_{pre,cut,next}.txt`・`xid.txt`（0 行） |
| Step 8a 実機 Gate C 7 走目（Run 22b・run/20261227-211500 / PASS 70 / WARN 11 / FAIL 1・arm1 = `CUT_PARALLEL` のみ / arm2 = 8a OFF / arm3 = `CUT_PARALLEL` + `LOOKAHEAD`） | `logs/tmp/gatec_step1/run/20261227-211500/s8a/arm_{s8acut,s8aoff,s8apara}.txt`・同 run の `s8a{cut,off,para}/strata-tp.log:141`（`warm: the prompt path`）、`:155-158`（boot の counter）、`:176-184`（長文 pass の counter と `prompt` 行） |
| Step 8a 実機 Gate C 8 走目（Run 22b・run/20261227-234150 / PASS 72 / WARN 9 / FAIL 1） | `logs/tmp/gatec_step1/run/20261227-234150/s8a/arm_s8a{cut,off,para}.txt`・同 run の `s8apara/strata-tp.log:188-190`・`l2status_s8apara.json`・`det_s8apara{,b,long}.json` / `.stats`（§3.14） |
| Step 8a 実機 Gate C 9 走目 = **Gate C 通過**（Run 22a / 22b・run/20261228-012514 / `PASS 76 / WARN 7 / FAIL 0`） | `logs/tmp/gatec_step1/summary.txt:112`、`logs/tmp/gatec_step1/run/20261228-012514/s8a/arm_s8a{cut,off,para}.txt`・`s8acut/strata-tp.log:154-156`・`s8aoff/strata-tp.log:155-157`・`s8apara/strata-tp.log:161-163`・`l2status_s8a{cut,off,para}.json`・`prod_restore.log`・`xid.txt`、Gate B 収支は `logs/tmp/s8a_gateB.txt`（§3.15） |
| 並び（ordering）だけを切り出した机上 bench | `logs/tmp/s8a_walk_bench.cpp` と `logs/tmp/s8a_walk_bench.txt`（母艦の行番号・実 GGUF と同じ ntfs3 ボリューム・8 thread・引擎と同じ `touch_row()` / `cluster_hull_fits()` / pass ごとに `POSIX_FADV_DONTNEED`。layer 0 で piece 順 3,977.8 MiB/s 対 geometry 順 3,312.6 MiB/s、fault は 19,262 + 71 → 27,027 + 735） |
| fan-out 粒度（128 行 / 64 行）で読み直した 5/4 門の解 | `logs/tmp/s8a_hull_k.json` の `k` 表から part の大きさで補間（128 行 = 1.3602 〜 1.5997、64 行 = 1.3573 〜 1.5950、`k=3` = 15 / 48 層、`k=4` = 0 / 48 層） |
| `madvise(MADV_WILLNEED)` 1 call の床コスト（行単位 hint を代用にしない根拠） | `logs/tmp/s8a_madvise_bench.txt`（同 host・同 GGUF・resident 窓 8 MiB / 30,000 call / 0.906 us per call → 1 層 72,960 call = 0.07 s、1 pass 3.11 s） |
| dense 門の一次実装（拒否ハルは read-ahead も頼まない） | `engine/src/split/src/expert_fill.hpp:427-450`（comment の実測値を含む）と呼び手 `l2_pf.cu:2134-2141`・`:2178-2181`・`prefill.cu:1531-1537` |
| 分割 helper と hull 門の一次実装（Step 8a 根治） | `zero_boot.hpp:607-634`（`split_warm_runs()`）、`expert_fill.hpp:354-361`（`cluster_hull_fits()`）、`:374-381`（`touch_cluster()` の冒頭拒否）、`:405-430`（`hint_cluster()`）、`l2_pf.cu:2122-2137`、`prefill.cu:1522-1536` | ヘッダ索引のみ（テンソル本体 read 0）で読んだ gate/up 634,130 B・down 925,000 B / 48 層 / 512 専門家と、カード別 FF 断片の所有者表。`out/Strata/tools/l7_hints.py` の出力 `logs/tmp/step8_probe/qwen_hint.json` |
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
| Step 8b-1 の一次契約（heat・reload・帰化語彙・1 行の並び・1 run = 1 セット） | `terminal/serve/expert_heat.py:43-68`、`terminal/serve/server.py:10031-10037`・`:10293-10322`、`engine/src/split/src/l4_reload.hpp:124-131`、`engine/src/split/src/l4_catalog.hpp:656-663`、`engine/src/split/src/bank_split.hpp:294-298`・`:410-421`・`:1265-1270`・`:1664-1692`・`:2030`、`engine/src/split/src/bank128.hpp:124-155`・`:516-546`、`engine/src/split/src/l2_naturalize.hpp:74-77`・`:131-176`、`engine/src/split/src/delta_fold.hpp:44-76`・`:266-268`、`tools/l7_hints.py:1255-1257`・`:1389-1394`、`tools/l7_distill.py:703-714`・`:1167-1169`、`logs/tmp/gatec_step1/check_inputs.py:32-33`（§4.9.2） |
| Step 8b-1 の結晶が tier 自身の writer を通った証拠 | `tools/test_l8_fork.py`（`bank_split split` / `verify` / `anchors` と `l7_adopt` を実呼び。合成母艦は Q8_0・3 層・4 専門家・`d_model` 32 / `d_ff` 64）と `tools/test_l8_gate.py`（bank を実読しての CRC-64 照合と `check_inputs.py` 実走）。一時 dir は `STRATA_TEST_TMPDIR` の下で tearDown が掃除する（§4.9.5） |
| 本番状態 | `/proc/633555/environ`、`GET /health`（200）、`GET /v1/status`、`GET /v1/l2/status`、`/run/media/utamaru/SSD-PUTU3C/strata-tp/strata_tp.prod.conf`、`out/run_strata_prod_8010.sh` |
| フェーズ B 実機 2 走（`s8b16_loop_r2` / `s8b18_loop`） | `logs/tmp/s8b16_loop_r2/{console.log,boot_cfg.json,loop_once.json,summary.txt,state.json,status.json}`・同 `live/{run_gen_0001.json,engine_online.log,fold_source_online.txt,grade_*.json,resp_*.jsonl}`、`logs/tmp/s8b18_loop/` の同名一式（idle checks 節・apply / fold_after / rollback の status 行・`decision`・per-seat MSE と `card_delta`・`finish_length`） |
| 2 ルート運用の配線と事前監査（Step 8b-7） | `out/Strata/scripts/deploy_prod_8010_grow.sh:1-184`、`out/Strata/scripts/prod_8010_ctl.sh:1-513`、`out/Strata/tools/test_prod_8010_routes.py`（`bash -n` / 一時 dir 実配置 / `--dry-run` 計画 / 23 本）、`logs/tmp/s8b19_{routes.txt,idle_loop.txt,pilot_full.txt,online_idle.txt,distill.txt,bench.txt,serve_fold.txt,check_docs.txt,links.txt}`・`logs/tmp/s8b19_dry/{online_idle.json,loop.json}`、`/run/media/utamaru/SSD-PUTU3C/strata-tp/strata_tp.prod.conf`（読み取りのみ） |

### 9.2 未確認（実測していない）

1. Step 8a の 3 対策のうち **cut 並列 + 連続 3 行 cluster は実測で短縮確認**（run/20261227-124508 で -12.3%、run/20261227-142654 で -6.4%、§3.7 / §3.8）。**次層先読みは同期実装だと悪化（+27.6 s）と実測決着**し、非同期 hint へ改めた後は next-layer 2.9 ms / 47 calls と、同条件コールドの arm2 → arm3 で `prompt_ms` **-8.0%** を実測（§3.8）。**run/20261228-012514（9 走目）で arm2 → arm3 の 1 対 1 が PASS に転じ、合計仕事は -10.1%、next-layer は 0.6 ms / 47 calls = 0.0%**（§3.15）。**未実測は 1 点だけ**: 次層 hint が page cache を実際に提前させる量（cache hit 率そのものは測っていない。短縮の内訳は prewarm -645.6 ms・cut -1,819.2 ms・next-layer +0.6 ms の合計 -2,464.2 ms としてしか測っていない）。
   **run/20261227-164227 で **ON の prewarm が OFF の 3.66 倍（49,126.7 vs 13,431.0 ms）遅い**ことを実測で確定し、真因を (1) `fan_out` の ITEM 数崩壊（8 → 2 worker）と (2) この母艦で hull が 5/4 を越えて一括読みが 1 回も走らないこと（48 層の実算術）と特定した。根治（`split_warm_runs()` + 拒否ハルの `hint_cluster()`）を入れた stage `a58d4b41c8a9515bf602568bee501665` での **実機対照は未実施**。**run/20261228-012514 の 9 走目で実機対照が完了**し、prewarm は 48.82 GiB / 13,031.0 ms（OFF = 3.75 GiB/s）→ 12,385.4 ms（ON = 3.94 GiB/s）で床を越え、短縮は cut -1,819.2 ms・合計 -2,464.2 ms と実測した（§3.15）。同じ run での cut 短縮（arm2 → arm3: boot 9,899.2 → 9,517.7 ms = -3.9%、長文 pass 9,869.5 → 9,165.4 ms = -7.1%）は一次実測であり、§3.7 の -12.3% / §3.8 の -6.4% は arm をまたいだ比較だったことを §3.9 / §3.10 に区別して残す。
2. ON 側 cut & copy の +4.2 s/pass の内訳は **run/20261227-124508 で押し出し競合では無い**と決着（`BANK_COOL=1` で cut / `pread` とも悪化、§3.7）。当時の ON 側悪化の主因は**次層の同期 read（41,637.4 ms）**で、非同期 hint へ改めた run/20261227-142654 では cut 側は arm1（10,202.7 ms）比で悪化していない（arm3 9,727.1 ms = arm1 比 -4.7% / arm2 9,547.6 ms 比 +1.9%）。**run/20261228-012514 では cut が arm2（8a OFF）11,326.0 ms 対 arm3（8a ON）9,506.8 ms = -16.1% で、ON 側の cut 悪化は無くなった**（§3.15）。
3. クラスタ成立率（route が連続 3 行を作る率）は依然未測。ただし wide 読み側の判定は 48 層の実算術で決着し（part を 128 行 / 64 行のどちらに切っても hull が 5/4 門を通らない / `logs/tmp/s8a_hull_k.json`）、`FNX_ZB_CLUSTER_MIN_ROWS` は既定 OFF のまま Step 8a の範囲外とした（§3.15）。
4. Step 8b の**教師 tap 採取コスト**（DeepSeek を HDD から読む際の採取時間）。
5. コード生成評価ベンチの**基準点数**（まだ手元に固定資産が無い。Gate C 項目として新設する）。
6. **§3.13 の後に入れた根治（`wide_warm_parts()` で wide 読みを密な part だけへ閉じ、Run 22b の arm から `FNX_ZB_CLUSTER_MIN_ROWS` を外した）は run/20261228-012514 で実機測定会着**。① `FNX_ZB_CUT_PARALLEL=1` + `FNX_ZB_LOOKAHEAD=1` は長文 `prompt_ms` を 24,689.4 → 23,038.1 ms（-6.7%）へ、`loaded in` を 62.0 → 56.7 s（-8.5%）へ短縮し、② 並びを直した prewarm は OFF の床（13,031.0 ms / 48.82 GiB = 3.75 GiB/s）を越えて 12,385.4 ms（3.94 GiB/s）になった。机上 bench の 1.20 倍（`logs/tmp/s8a_walk_bench.txt`）は実機で prewarm -5.0% として現れ、cut 側に -16.1% の上乗せがあった（§3.15）。
7. **Step 8b-1 の実機パイロット（実母艦 2 shard × 実 boot の 4 段と `republish` 往復）は run/20261228-104405 で初実施**（PASS 51 / WARN 1 / FAIL 19・boot 54.6 s・routes 196,608 B・§4.9.7）。テストが通した `.bank128` は合成母艦（Q8_0・3 層・4 専門家 / 2 shard 合成を含む）だけで、実 mother の席へ `alpha = 0` の結晶を切って `POST /v1/l4/catalog/reload`（`FNX_L4_CATALOG_RELOAD_ALLOW_LIST=1`）で 2 目録を差し替えたときに生成 sha がどう動くかは、`bash logs/tmp/gatec_step1/run_gatec_step1.sh --step8b1-only`（§4.9.6）で人間が測る。`GATEC_S8B1_TEACHER_CACHE=<JSONL>` を渡すと Stage 2 の教師段がそのまま有効になる。初実走では Stage 3 の結線誤り（§4.9.7 の 2）で fork が止まり、**`republish` 往復と 2 目録の非劣化はまだ実測していない**。根治後の再走が次段。
8. **8b-1 の蒸留目的関数は教師応答の pass@1 という proxy**（`tools/l8_teacher.py` の sandbox 採点）で、`xmoe_rw` 型の活性 MSE ではない。engine 側に `h_pre` / `h_post` の観測口が無いので 8b-1 では MSE が組めない（§4.9.3 の 1）。pass@1 proxy が実ドナーでどこまで母艦のコード性能を運ぶかは**要確認**。

9. **§9.2 の 8 が書いた「engine 側に `h_pre` / `h_post` の観測口が無い」は Step 8b-2 で解消した**（`FNX_TAP_SPEC` の最小活性タップ / §4.10.2）。ただし **8b-2 の RTX 5070 実測（§4.10.3）は合成活性**で、`source = "synthetic: a known rank-1 displacement of the same seat"` から作った pair を使った。**engine タップが書いた実 `h_pre` / `h_post` での蒸留、および `POST /v1/l4/catalog/reload` を含めた実機往復（before → 結晶化 → 無停止適用 → after 採点 → 巻き戻し）は未実施**。台は `out/Strata/tools/l8b2_pilot.py` で、`--dry-run` は rc=0 / `missing []` / `binary_problems []` を実測済み（`logs/tmp/s8b2_pilot_dryrun.json`）。
10. **タップが採るのは card が答える席、差分が載るのは tier の step**（`engine/src/split/src/l8_tap_rules.hpp:322-329` と `engine/src/split/src/l2_pf.cu:2732` / `:2741`）。`republish` した `LOWRANK_DELTA` が pilot の `after` で効くには、その席が tier 側で計算される（base bank が tier に座る）必要がある。**pilot 実走で確認する最大の点**で、席が tier 側で計算されない場合は tap 側が `runs off-card` を告げて 0 行になる（`l8_tap.cpp:226-235`）ため、空の蒸留を黙って PASS にする形にはなっていない。

11. **pilot 実走 1 周目（2026-12-28 16:18 – 16:59 / `logs/tmp/s8b2_pilot/`）で分かったことを §4.10.7 に記録**。実測で決着したのは (a) **tap が実機の stage で実 file を書く**（`l8tap-dim2560-card0.bin`）こと、(b) before 14 問の基準が **pass@1 0.928571**（1 問 `valid-brackets` は設問の `valid` でなく `is_balanced` に答えた模型的な名前違い。抽出・文字化け・`max_tokens` が原因ではないと `resp_before.jsonl` で確認）こと、(c) 台の停止処理が `setsid` + `start_new_session` で効かず教師週が空 tap になったこと（根治済み）。**未了**は (i) 実 `h_pre` / `h_post` pair での蒸留（§9.2 の 9）と (ii) `republish` 往復後の after 採点＝差分が実際に答を動かすか（§9.2 の 10）。

12. **フェーズ B の実機 2 走（§4.17）でも `adopted/gen_0001` は実機に 1 度も生まれていない**（s8b16 は promote の最終 1 行が `NameError` で死に、s8b18 は held-out 劣化で不採用）。gen_0001 の生成・載せ替え・`--rollback-to gen_0001`・世代 prune（active を消さない）は unit test の実ファイル経路で通っているが、**実 bank 1 本に対する採用世代の往復**は未実測。同じ理由で **`FNX_ZERO_BOOT=1` と `FNX_PF_DELTA_FOLD=1` を同時に立てた実機走も未実施**（§5.4.1 は読み合わせ、§5.4 の自動フォールバックが保険）。**本番 `8010` への明示接続（`--base-url http://127.0.0.1:8010`・`--boot` なし）の live 1 サイクル**も未実施で、§5.4.2 の結論はソース根拠のみ。**`--pf-stage-mib 0` 起動拒否**も同じ枠（ソースからの導出）。 **Step 8z（§5.5）でこの枠の 2 点は解消した** ―― `FNX_ZERO_BOOT=1` と `FNX_PF_DELTA_FOLD=1` を同時に立てた 本番走（いま `zeroboot-grow` が稼働中）と、明示 `--base-url http://127.0.0.1:8010`（`--boot` なし）の live サイクル （窓 0〜11 を閉じ、`live.state` / `live.queued` の網が実発火）である。残る未実施は §5.5.6 の 3 点だけ（本番での promote と `adopted/gen_0001` の実生成 / `--pf-stage-mib 0` 起動拒否 / 採用世代を载せた長時間稼働）。

---

## 10. 変更履歴

| 版 | 日付 | 内容 |
|---|---|---|
| v1（ドラフト） | 2026-12-27 | Step 8 一次調査（コールド充填 3 経路の単一スレッド箇所、4f 後の実測残差 +4,381.9 ms、GGUF ヘッダ 3 本、C++ 既存フックとギャップ G1〜G5、本番 `8010` の read-only 実測）と設計（8a 並列充填・8b 機能蒸留案 A・8c 昇格手順）、Gate A/B/C 計画、判断点 4 点。コード変更・ビルド・GPU 実行・本番操作なし |
| v1.1 | 2026-12-27 | 判断点 4 点を確定（§7）。**Step 8a を実装**（`zero_boot.hpp:498-574` の 4 ノブと run 組み立て、`expert_fill.hpp:285 / :299 / :350`、`l2_pf.cu:2036 / :2228-2350 / :2493-2494`、`prefill.cu:1506 / :1957-1999 / :2048-2058`、`CMakeLists.txt:241`）。§3.2 と §3.3 を実 line 番号へ更新。Gate A 実測（51 run 中 50 pass・環境既存 fail 1 件、新規 `zb_cluster_fill_test` は 35 check 0 fail、警告 0）、Gate B 実測（stage `b3d0f6490425e71ab7a7557a21a7fb15`・`cuobjdump --dump-resource-usage -arch sm_75` 差分 0 行・シンボル 3,542 個不変）。Gate C ランナーへ `--step8a` / `--step8a-only`（Run 22a / 22b・判定 19 本）を結線し、mock へ静的 16 検査と helper 実呼び、変異 20 本を追加。実機 Gate C・出荷バイナリ差し替え・本番 `8010` 操作は未実施 |

| v1.2 | 2026-12-27 | 実機 Gate C **run/20261227-124508（`--step8a-only` / PASS 71 / WARN 4 / FAIL 6）**の一次実測を §3.7 に記録。**成果**は cut 並列 + 連続 3 行 cluster で `l2pf: slot rows cut and copied` **10,413.1 → 9,134.8 ms（-12.3%）** の PASS、および `FNX_ZB_BANK_COOL=1` の **+12.2% 悪化 / `pread` も悪化**による押し出し競合仮説の否定決着。**FAIL 6 件の真因**は (1) 次層の**待ち込む read**（41,637.4 ms / 47 calls / 47.78 GiB = 1.15 GiB/s）が `fill_slot` の中で走り `warm: the prompt path` を 27,769.6 → 55,366.0 ms へ押し上げたこと（`loaded in` +29.1 s の正体。layer 前 phase は ±1.5 s）、(2) arm 間の絶対値の**順序バイアス**（arm1 の prewarm 3.25 GiB/s vs arm2 / arm3 の 1.15 GiB/s。`/proc/sys/vm/drop_caches` は運用者から書けない）、(3) `l2status_ref_off.json` を前段 Run の産物に依存（`--step8a-only` で未生成）。**根治**は ① 次層要求を `madvise(MADV_WILLNEED)` の非同期 hint へ（`l2_pf.cu:2030` / `:2126` / `:2528-2536`、`expert_fill.hpp:379` / `:386` / `:393` / `:402`）、② `touch_cluster()` の hull 上限ガード（`expert_fill.hpp:367`）、③ Run 22 自身での基準 JSON 自己採取 + 実在ガード + cold 条件記録（`DROP_CACHES` / `PREBOOT_CACHE_KB`）。§3.2・§3.3・§3.5・§6.1・§6.2・§6.3・§9.1・§9.2 を現状へ同期。Gate C ランナーは Run 22b を **arm1 = OFF / arm2 = `CUT_PARALLEL=1` + `CLUSTER_MIN_ROWS=3`（先読みなし）/ arm3 = arm2 + `LOOKAHEAD=1`** の 3 arm・判定 20 本へ改定（`s8a_arm_cut`・`s8a_answer_cut`・`s8a_lookahead_worth`・`s8a_lookahead_async` を追加、`s8a_arm_cool`・`s8a_answer_cool`・`s8a_bank_cool_effect` を廃止）し、mock 静的 18 検査（`s8a_status_ref_seeded`・`s8a_lookahead_nonblocking` を追加）と変異 9 本（(88)〜(96)）を追加。**Gate A** 実測 51 run 50 pass（環境既存 fail 1 件）・診断 0 行・`zb_cluster_fill_test` 50 check 0 fail、**Gate B** 実測 **stage MD5 `bf9cd9228ead86846d3fbea097268862`**・`cuobjdump --dump-resource-usage -arch sm_75` 差分 0 行・シンボル 3,542 個不変。dry-run 23 モード `WARN 0 / FAIL 0`。実機 Gate C 再走・出荷バイナリ差し替え・本番 `8010` 操作は未実施 |
| v1.3 | 2026-12-27 | 実機 Gate C 再走 **run/20261227-142654（`--step8a-only` / PASS 73 / WARN 6 / FAIL 3）**の一次実測を §3.8 に記録。**成果**は cut 並列 + 連続 3 行 cluster で `l2pf: slot rows cut and copied` **10,202.7 → 9,547.6 ms（-6.4%）**、次層先読みを待ち込まない hint へ改めたことで `l2pf: next layer rows prewarmed from the file` が **41,637.4 ms → 2.9 ms（47 calls）**、同じコールド条件の arm2 → arm3 で `warm: the prompt path` **38,257.2 → 35,208.6 ms（-3,048.6 ms / -8.0%）**、`s8a_answer_para` は 1 バイト一致、`Xid 0`。**残る FAIL 3 件はすべてランナー側**で、真因は (1) `s8a_off_quiet` が `S8A_NEXTC` を `NEXT_MS`（ミリ秒）へ取り違え、未印字の `?` を呼び出し数と誤認、(2) `s8a_warm_total` と `s8a_prompt_ms` がページキャッシュ残存で温まった arm1 とコールドの arm2 / arm3 を絶対値で比較していた（`/proc/sys/vm/drop_caches` は運用者から書けないため `DROP_CACHES=denied`、arm1 の prewarm 3.42 GiB/s vs arm2 1.13 GiB/s を `PREBOOT_CACHE_KB` 実測で確定）、(3) `drop_caches` のエラー出力騒音（`echo 3 > file 2>/dev/null` はファイルを開く失敗を黙れられない）。**根治**は Run 22b 自身に hint の印字行数 `NEXT_LINES` を記録させ、`s8a_no_print()` / `s8a_next_printed()` で「未印字 = 0 calls」を正しく扱い、比較ペアを `S8A_FAIR` で **arm2 → arm3（同じコールド条件）** へ切り替えて arm1 は参考対照として生値を明記、`drop_caches` を `{ …; } 2>/dev/null` で静粛化。mock 静的検査を 18 → **21 本**（`s8a_off_quiet_line_count`・`s8a_fair_pair_compare`・`s8a_drop_caches_quiet`）と fixture 17 本・実測値向けの固定比較 6 本へ増やし、変異 (97)〜(103) の 7 本を追加。**C++ / CUDA / stage は非接触**（stage MD5 `bf9cd9228ead86846d3fbea097268862` 不変）、`bash -n` 全本 RC=0・dry-run 23 モード `WARN 0 / FAIL 0`・mock PASS・変異 `missed=0`。§0・§1.2・§4 を **任意母艦 × 任意ドナーで不変のライブ蒸留ライフサイクル**（§4.8: ゼロブート起点 → L1 昇格トリガによる自動 fork → L2 借用によるドナー教師採取 → デコード並走で段階反映、実装 8b-1 / 8b-2 / 8b-3 と最小判断点 4 点）へ刷新。実機 Gate C 再走・出荷バイナリ差し替え・本番 `8010` 操作は未実施 |
| v1.4 | 2026-12-27 | 実機 Gate C **run/20261227-152004（`--step8a-only` / PASS 75 / WARN 3 / FAIL 4）**の一次実測を §3.9 に記録。**C++ / CUDA / stage は非接触**（stage MD5 `bf9cd9228ead86846d3fbea097268862` 不変・`cuobjdump` 差分 0 行）で、同じコールド条件の arm2 → arm3 により **cut 8,995.2 → 8,824.4 ms（-1.9%）**、**長文 `prompt_ms` 38,546.0 → 35,939.0 ms（-6.8%）**、**充填仕事の合計 56,306.1 → 55,719.4 ms（-1.0%）**、**`loaded in` 91.9 → 91.3 s（-0.7%）**、**next-layer 3.0 ms / 47 calls（自層 prewarm の 0.0%）**、生成文 1 バイト一致、`Xid 0` を実測。**FAIL 4 件の真因 3 つはすべてランナー側**: (1) `s8a_off_quiet` の helper 返り値の極性と判定条件の反転（印字 0 行 / calls 0 の正当な arm が FAIL）、(2) `s8a_cut_shorten` がページキャッシュで温まった arm1（8a OFF / prewarm 12,211.9 ms）とコールドの arm2（47,310.9 ms）を比較して +42.0% と表示（3 走連続で同じ順序バイアスを実測）、(3) `s8a_repeat_*` が `2,3,5,…,71`（55 字）と `2, 3, 5, …, 71`（74 字）の第 3 文字分岐（両応答とも素数 20 個・U+FFFD 0・`finish_reason=stop`）を下限 64 字 / 25% で FAIL にした。**根治**は arm 起動順を **arm1 = `CUT_PARALLEL=1` + `CLUSTER_MIN_ROWS=3`（ウォームアップ兼参考対照）→ arm2 = 8a ノブ無し（コールド基準）→ arm3 = arm2 + `LOOKAHEAD=1`（コールド）** へ並べ替えて `s8a_cut_shorten` / `s8a_warm_total` / `s8a_prompt_ms` / `s8a_load_seconds` を arm2 → arm3 の 1 対 1 に固定、`s8a_next_printed()` を `rc 0 = 印字 1 行以上` へ正し、near-tie は両応答が `det_sanity` と同じ門を通るときだけ WARN に変更（文字化け・素数の欠落 / 重複・20 個未満・stats 未読は FAIL 維持）。mock 静的検査を 21 → **22 本**（`s8a_repeat_near_tie_gate` 追加・arm の起動順を行番号で検査・`s8a_verdict_words` は `rec` / `det_cmp` / `det_soft_cmp` / `det_repeat_cmp` の呼び出しを要求）、実測値を採った固定比較 7 本、変異 **(104)〜(116)** の 13 本を追加。文書先の前置きを Step 8a 実装済みの現状へ更新。`bash -n` 全本 RC=0・dry-run 23 モード `WARN 0 / FAIL 0`・mock PASS（判定向き 802 件一致）・変異 `caught=144 / missed=0`。実機 Gate C 再走・出荷バイナリ差し替え・本番 `8010` 操作は未実施 |
| v1.5 | 2026-12-27 | 実機 Gate C **run/20261227-164227（`--step8a-only` / PASS 72 / WARN 6 / FAIL 4・arm 順は arm1 = `CUT_PARALLEL` + `CLUSTER_MIN_ROWS=3` / arm2 = 8a OFF / arm3 = arm2 + `LOOKAHEAD`）**の一次実測を §3.10 に記録。**「1 番目の arm がページキャッシュの恩恵を受ける」という §3.7 〜 §3.9 の前提を否定**: arm1 の起動前 `Cached` 27,314,296 kB（arm2 は 42,732,628 kB）なのに prewarm は arm1 49,126.7 ms / arm3 48,105.5 ms に対し arm2 13,431.0 ms = **3.66 / 3.58 倍の後退**（3.635 GiB/s → 0.994 / 1.015 GiB/s）。同じコールド条件の arm2 → arm3 でも `prompt_ms` 23,010.5 → 30,928.5 ms（+34.4%）・`loaded in` 59.0 → 93.1 s。cut 自体は arm2 → arm3 で boot 9,899.2 → 9,517.7 ms（-3.9%）・長文 pass 9,869.5 → 9,165.4 ms（-7.1%）と短縮。**真因 2 つをソースと実測で確定**: (1) `zero_boot.hpp:645-661` の `fan_out()` は ITEM 数で `min(threads, items)` 本しか起こさず、ON 側は `build_warm_runs()`（`l2_pf.cu:2055-2067`）が 1 層を geometry あたり 1 run へ畳むため **worker が 8 → 2**（prompt 側の `zb_warm_experts` も同形で充填 9,100.6 → 22,412.9 ms / 8,331.8 → 18,817.0 ms）、(2) **hull 5/4 門がこの母艦で 1 発も通らない**（実 GGUF のヘッダ索引だけで 48 層を解くと最初の拒否 k が k=2 で 9 層 / k=3 で 24 層 / k=4 で 15 層、極限比 1.405 > 1.25。`logs/tmp/s8a_hull_k.py` / `.json`）。**根治**は `zero_boot.hpp:607-634` の `split_warm_runs()`（run を thread 数ぶんへ均等分割・しきい値未満へ細くしない・geometry と tessellation を保つ）で fan-out の ITEM を戻し、`expert_fill.hpp:354-361` の `cluster_hull_fits()` を分離して `touch_cluster()` 冒頭で拒否を判定、**拒否ハルは `hint_cluster()`（MADV_WILLNEED）で待た先に読み**（`l2_pf.cu:2122-2137` / `prefill.cu:1522-1536`）。4 ノブ既定 OFF・OFF 経路は 1 バイトも不変。**stage MD5 `a58d4b41c8a9515bf602568bee501665`**（`cuobjdump -arch sm_75` 7,533 行で基準 `logs/tmp/s3i_res.txt` と差分 0 行・シンボル 3,542 → 3,542・warning 0 行 / 出荷 `443db65350dbde071a851c9350f419be` 不変）。Gate A は C++ 単体 51 run 中 50 pass / 1 fail（`card_check_test` のみ = GPU 要）・診断 0 行、`zb_cluster_fill_test` は **74 check / 0 fail**（hull 門 6 + 分割 18 を追加）、Python l7 **224 tests OK**。runner は arm 順の誤前提文言と stage MD5 梯子 14 枝を実測へ同期。dry-run 23 モード `WARN 0 / FAIL 0`・mock PASS（判定向き 808 件一致）・変異 `caught=153 / missed=0 / anchor_problems=0`。**run/20261227-182945（5 走目）で `split_warm_runs()` が 3.66 倍後退を解消したこと**（boot prewarm 17,918.7 / 15,869.6 ms・`loaded in` 55.9 / 59.8 s）を実測で確認し、同じ Run で **拒否ハルの `hint_cluster()` が prewarm を boot +4,806.9 ms / 長文 pass +5,202.8 ms 悪化**させている真因も実測で確定して dense 門（`hint_cluster_if_dense()`）で閉じた。**dense 門適用後の実機対照（Run 22b 6 走目）は未実施**。 |
| v1.6 | 2026-12-27 | 実機 Gate C **run/20261227-182945（`--step8a-only` / 5 走目 / PASS 69 / WARN 11 / FAIL 2）**の一次実測を §3.11 に記録。**`split_warm_runs()` が §3.10 の 3.66 倍後退を解消**したことを実測で確定（boot prewarm 49,126.7 / 48,105.5 ms → **17,918.7 / 15,869.6 ms**、`sfnx: loaded in` 89.2 / 93.1 s → **55.9 / 59.8 s**で 1 番目の arm1 は 8a OFF の 59.0 s を 3.1 s 下回る）。cut 短縮は PASS（arm2 → arm3 で **10,356.6 → 9,791.6 ms = -5.5%**、boot arm1 **5,677.8 ms**、次層 hint **3.2 ms / 47 calls**）。残る FAIL 2 件の真因を一次確定: (1) **`s8a_prompt_ms`**（arm2 23,659.0 ms → arm1 28,774.2 ms = +21.6% → arm3 32,018.9 ms = +35.3%）は pass 内訳で prewarm の増分とほぼ同額（+5,115.2 / +8,359.9 ms に対し prewarm +5,202.8 / +8,813.5 ms）で、**§3.10 の根治で入れた「拒否ハルに対する `hint_cluster()`（ハル全体の `madvise(MADV_WILLNEED)`）」が過読込の原因**（`logs/tmp/s8a_hull_k.json` の 48 層算術でハルは walk が名指す byte の **1.2847 倍（k=3）/ 1.3203 倍（k=4）**、隙の 28.0% / 31.5% を先に読み、`l3: cold expert rows` が 12.61 GiB / 12,518 calls → 14.53 GiB / 14,420 calls へ増加）。`madvise` 1 回の床 0.906 µs では説明できず（1 pass 3.11 s）、行単位 hint は syscall 数で負けて 3.11 s 悪化したので却下。(2) **`s8a_repeat_s8acut`** は `det_s8acut.json` が `finish_reason=length` で素数 10 個を正しく昇順列挙（U+FFFD 0）＝`max_tokens=256` の正常打ち切りだったのに、`det_repeat_cmp` の `sound()` が「20 個完走」だけを通したための誤 FAIL。**根治**: `expert_fill.hpp:446-450` へ dense 門 `hint_cluster_if_dense()`（`cluster_hull_fits()` が false なら 0 を返して何も頼まない）を入れ、呼び手 3 箇所（`l2_pf.cu:2134-2141` / `l2_pf.cu:2178-2181` / `prefill.cu:1531-1537`）から拒否ハルの wide read-ahead を削除。runner は `sound()` を 2 段門（共通 = 文字化け 0 + `first_primes(n)` と先頭から途切れなく一致 / `finish=stop` は 20 個以上 / `finish=length` は 1 個以上）へ直し、WARN 文言へ列挙個数を載せ、stage MD5 梯子 14 枝を新値へ同期。mock 静的検査は **23 本**（`s8a_refused_hull_no_hint` を追加）+ 生成内容の実行時 4 方向、変異は **(116b)(116c)(116d)・(121)(122)・(126)(127)(128)** を追加し、`MADV_WILLNEED` の anchor 期待を 2 → 3 へ更新。**Gate A** 実測 C++ 単体 51 run 中 50 pass / 1 fail（`card_check_test` のみ）・診断 0 行、`zb_cluster_fill_test` は **82 check / 0 fail**（dense 門の 8 check を追加・comment 訂正後のソースで再コンパイルして再確認）、Python l7 **224 tests OK**。**Gate B** 実測 **stage MD5 `c399eff78828e2cceaecc447da962f8f`**・`cuobjdump --dump-resource-usage -arch sm_75` 7,533 行で基準 `logs/tmp/s3i_res.txt` と **差分 0 行**・シンボル 3,542 → 3,542・warning 0 行・ELF arch 構成 sm_75 34 / sm_120 35 / sm_120a 1 のまま、出荷 `443db65350dbde071a851c9350f419be` 不変。`bash -n` 全本 RC=0・**全 23 モード `--dry-run` rc=0 / WARN 0 / FAIL 0**・mock **MOCK: PASS**（判定向き 814 件一致）・変異 **caught=159 / missed=0 / anchor_problems=0**・docs / links / Pages RC=0（`PAGES VERIFY: PASS` / dangling 0）。4 ノブすべて既定 OFF・OFF 経路 1 バイト不変・新規 CUDA カーネル / pinned / mlock / stream 0。**dense 門適用後の実機対照（Run 22b 6 走目）は未実施**。出荷バイナリ差し替え・本番 `8010` 操作・`push` は未実施 |
| v1.7 | 2026-12-27 | 実機 Gate C **run/20261227-201539（`--step8a-only` / 6 走目 / PASS 42 / WARN 0 / FAIL 10）**の一次実測を §3.12 に記録。Run 22a の `s8a_cpu_l3_pool_test` が **`rc=139`（SIGSEGV・ビルド警告 0 行・実出力 0 行）**で落ち、fail-closed で Run 22b へ進まなかった（FAIL のうち 9 件は未実行の連鎖）。gdb でクラッシュ点を `memcpy(__src=0x0, len=4096)` ← `engine/src/split/tools/l3_pool_test.cpp:346`（`ensure()` が OK を返しているのに行が `nullptr`）と特定し、TSan（読み `:346` / 書き `:94` の `sb_fill` / 確保元 `:108` の `al_alloc` ← `take_row_locked`）と併せて **`src/l3_pool.hpp` の pin と drop の Dekker 対が eviction 経路で閉じていない**ことを真因として確定した（`pick_victim_locked` が `ref` を filter 読み → `drop_locked` が CAS のあとに `ref` を読み直さず `addr` を 0 にして free list へ返す。`ensure_now` は `try_pin` が true のあとに `addr` を読むので「OK なのに行が無い」が起きる）。再現条件は pool 上限 + CPU 過積載の窓で、逐次 40 回 0 crash に対し 8 並列 × 5 = 40 回で SIGSEGV 4 回 / `rc=1` 28 回 / pass 8 回、TSan は 4 / 5 が race。前 2 回の Run 22a が出さなかったのは無負荷で窓を踏まなかったため（この run の 20:16 は別の変異ジョブが 12 cores を圧迫していた）。**根治**は `try_pin(Slot&, uintptr_t*)`（`l3_pool.hpp:293-310` = 参照を生きている間に `addr` を 1 度読んで呼び手へ渡す / READY で `addr` が 0 なら false）、`drop_locked`（`:337-355` = CAS で ABSENT を publish した直後に seq_cst fence を置いて `ref` を読み、非 0 なら READY へ戻して `addr`・free list・カウンタに触らない）、`take_row_locked` の refused_drops 床（`:379-388` = `nexp_ + 1` を越えたら null = REFUSED）。新規カウンタ 0・`/v1/l2/status` のキー集合は不変。テストは OK で行が無い case を名前つき FAIL に数え、再試行 64 回を越えたら `yield` し、上限を 2,000 回から **120 s の wall clock** へ変えた（`rc=1` の饑えはエンジンでなくテスト側の設定）。**反復実測**は修正後 8 並列 × 15 = **`rc=0` 120 / 120**、逐次 20 回 0 fail、**ASan + UBSan 16 回で報告 0 件**、**TSan 16 回で race 報告 0 件**（同一ハーネスの修正前バイナリは 16 回中 15 回が race を報告）。ランナーは Run 22b 未実行時に `s8a_get` の `?` が awk の `+0` へ潰れて `s8a_warm_total` / `s8a_prompt_ms` / `s8a_lookahead_worth` / `s8a_off_quiet` が緑になる穴を塞ぎ、`s8a_missing`（比較に使う 8 key を名指し）で 5 判定を、`s8a_arm_ran`（`loaded in` が読めるか）で既定 OFF 契約を FAIL にした。Run 22a のテスト実行へ `stdbuf -o0` とシグナル解読（139 = SIGSEGV）を入れ、FAIL 文言へ実バイナリと実出力のパスを載せた。mock は静的検査を **24 本**（`s8a_values_fail_closed`）+ helper 実呼び 7 本へ増やし、helper 本体を読む窓を閉じ brace で止める `helper_body()` へ締めた（10 行固定窓のままでは `values_missing_helper_blind` が `caught=164 / missed=1` で 1 回見逃され、それを一次確認してから締めた）。変異は **(129)〜(134)** を追加。**Gate A** 実測は C++ 単体 **51 run 中 50 pass / 1 fail**（`card_check_test` のみ = GPU 要りの環境既存 failで Step 7 基準と同収支）・**診断 0 行**・`l3_pool_test` は `all cases ok`・`zb_cluster_fill_test` は **82 check / 0 fail**、Python l7 は **Ran 224 tests / OK**。**Gate B** 実測は **stage MD5 `b0f1f21044901dc3c843f5b96b22f4d2`**・`cuobjdump --dump-resource-usage -arch sm_75` 7,533 行で基準 `logs/tmp/s3i_res.txt` と **差分 0 行**・シンボル 3,542 → 3,542・warning 0 行・ELF arch 構成 sm_75 34 / sm_120 35 / sm_120a 1 のまま（`logs/tmp/s8a_gateB.txt`）。`bash -n` は本番ハーネスで RC=0、**全 23 モード `--dry-run` で rc=0 / WARN 0 / FAIL 0**（`logs/tmp/s8a_dryrun9.txt` の終端 `S8A_DRYRUN_DONE bad=0`）、mock は **MOCK: PASS**（判定向き 822 件一致）、変異は **caught=165 / missed=0 / anchor_problems=0**、docs / links / Pages は RC=0（`PAGES VERIFY: PASS` / dangling 0）。4 ノブすべて既定 OFF・OFF 経路 1 バイト不変・新規 CUDA カーネル / pinned / mlock / CUDA stream 0。**dense 門適用後の実機対照（Run 22b 6 走目）は未実施のまま**。出荷バイナリ差し替え・本番 `8010` 操作・`push` は未実施 |
| v1.8 | 2026-12-27 | 実機 Gate C **run/20261227-211500（`--step8a-only` / 7 走目 / PASS 70 / WARN 11 / FAIL 1）**の一次実測を §3.13 に記録。Run 22a は `l3_pool_test` を含めて `all cases ok`（§3.12 の Dekker 対根治が実機の CPU 単体でも通った）。残る FAIL は `s8a_prompt_ms` 1 件だけで、arm1（`CUT_PARALLEL=1` + `CLUSTER_MIN_ROWS=3`・`LOOKAHEAD` 未設定）の長文 `prompt_ms` が 32,620 ms（arm2 = 8a OFF の 23,561 ms 比 **+9,059.2 ms**）、boot prewarm も 13,652.1 → 16,793.3 ms（**+3,141.2 ms**）。**§3.11 までの「拒否ハルへの read-ahead が犯人」は arm1 の数値で否定**した（arm1 は next-layer 印字 0 行 / `FNX_ZB_CUT_PARALLEL` は prewarm counter の内側で 1 度も読まれない = `l2_pf.cu:2342` が唯一の読み口）。内訳は長文 pass の prewarm **+9,551.5 ms** から cut 改善 **824.6 ms** を引いた **+8,726.9 ms** で、実測差の 96.3 % を 2 つの counter だけで説明した。**真因 1** = `build_warm_runs()`（`l2_pf.cu:2055`）が geometry 順へ組み替えるため 1 thread が「片 half の連続専門家」を持ち、span ごとに `src_mat_gu - half` バイトを飛ぶ。並びだけを切り出した机上実測で 3,977.8 → 3,312.6 MiB/s（1.20 倍）、minor fault 19,262 + major 71 → 27,027 + 735（`logs/tmp/s8a_walk_bench.txt` / `s8a_walk_bench.cpp`）。**真因 2** = wide 読みがこの母艦では fan-out の粒度で 1 度も得られないこと（`logs/tmp/s8a_hull_k.json` を part の大きさで読み直すと 128 行で 1.3602 - 1.5997、64 行で 1.3573 - 1.5950 で **5/4 門は 0 / 48 層**。参考: `k=4` で 0 / 48、`k=3` で 15 / 48）。**根治**は `wide_warm_parts()`（`zero_boot.hpp:664`、説明的 comment は `:636-663`）で、**`cluster_hull_fits()` を通した part だけを wide 読みへ出し、門を落ちた行は plan の piece 順のまま 1 行ずつ walk** する（呼び口は `l2_pf.cu:2083` と `prefill.cu:1512` の 2 箇所 / wide が名指した行は二重 touch しない = `l2_pf.cu:2092` の `struct WideSpan` と `:2161-2167` の照合 / 拒否 part へ `MADV_WILLNEED` も出さない）。密な part が無い層では wide list が空になり **walk も item 数も thread 数も OFF と完全に同じ**で、`cluster_min <= 0`（既定）なら `build_warm_runs()` すら呼ばない。`zb_cluster_fill_test` へ case 8（`:457-557`・12 check）を追加し、母艦のかたちで picker が空を返すこと・空が `cluster_hull_fits()` の全拒否の結果であること・密な geometry では選んだ part が層を隙なく敷き詰めること・密な card と拒否 card が並ぶ layer では密な側だけ取ってもう片方の同番号は walk に残ること・しきい値と既定 OFF と空入力の境界を検査した。**Run 22b の 3 arm を束ね直し**、`FNX_ZB_CLUSTER_MIN_ROWS` を既定ではどの arm にも渡さない（arm1 = `CUT_PARALLEL=1` のみ / 参考対照 → arm2 = 8a OFF / 基準 → arm3 = arm2 + `CUT_PARALLEL=1` + `LOOKAHEAD=1` / 判定側。`GATEC_S8A_CLUSTER_MIN_ROWS=<N>` を明示した環境だけ arm1 / arm3 へ同じ値 / `run_gatec_step1.sh:9453-9457`）。**検証（2026-12-27 22:56 - 23:18・`CUDA_VISIBLE_DEVICES=""`）**: Gate A = C++ 単体 **51 run 中 50 pass / 1 fail**（`card_check_test` のみ = GPU 要りの環境既存 fail）・診断 0 行・`l3_pool_test` は `all cases ok`・`zb_cluster_fill_test` は **0 check(s) failed**（`logs/tmp/s8a_gateA_cpp.txt`）。Gate B = **stage MD5 `42f4b6aadf80ad7e623da531df9bf42a`**・ビルド warning / error 0 行・`cuobjdump --dump-resource-usage -arch sm_75` 7,533 行で基準 `logs/tmp/s3i_res.txt` と **差分 0 行**・シンボル 3,542 → 3,542・ELF arch 構成 sm_75 34 / sm_120 35 / sm_120a 1 のまま（`logs/tmp/s8a_gateB.txt`）。`bash -n` 全本 RC=0、**全 23 モード `--dry-run` rc=0 / WARN 0 / FAIL 0**（`logs/tmp/s8a_dryrun13.txt`）、**mock MOCK: PASS**（157 関数実呼び / 判定向き 822 件一致 / Run 22 静的検査 24 本）、**変異 caught=173 / missed=0 / anchor_problems=0**、Python l7 **Ran 224 tests / OK**、docs / links / Pages は RC=0（**`PAGES VERIFY: PASS` / dangling 0**）、禁止簡体字 6 語 **0 件**。mock 側で `s8a_cluster_min_locked` の token 1 件を実際の runner の形（`${S8A_CLUSTER_ENV:+$S8A_CLUSTER_ENV}` の 2 行）に合わせ、env を arm3 から外す変異 **(75c) `cluster_env_dropped_from_arm3`** を追加。セッション中にディスクが 100 %（空き 20 KB）へ詰まり、22:39 - 22:47 の検証束は ENOSPC で無効だったため、C++ 単体の使い捨て scratch（`logs/tmp/s8a_tests` ほか 408 ディレクトリ）だけを消して空き 221 GiB に戻し、同じ束 `logs/tmp/s8a_final_chain_v20.sh` で**上書き直した**（実測ログと run/ の産物は無傷）。用語整形として本設計書の `源码`（簡体字混入）26 箇所を `ソース` へ、runner コメント内の翻訳調 1 件を自然な日本語へ直した（事実・数値は不変）。**新 3 arm 構成での実機 Run 22b は未実行**（`CUT_PARALLEL` 単体の `prompt_ms` 収支と prewarm 収支は未確定）。4 ノブすべて既定 OFF・OFF 経路 1 バイト不変・新規 CUDA カーネル / pinned / mlock / CUDA stream 0。出荷バイナリ差し替え・本番 `8010` 操作・`push` は未実施 |
| v1.9 | 2026-12-28 | 実機 Gate C **run/20261227-234150（`--step8a-only` / 8 走目 / stage `42f4b6aadf80ad7e623da531df9bf42a` / PASS 72 / WARN 9 / FAIL 1）**の一次実測を §3.14 に記録。**速度指標は arm2（8a OFF）→ arm3（8a ON）の 1 対 1 で全項目 OFF を上回った**（`s8a_load_seconds` **57.8 → 56.9 s = -1.6%**、`s8a_cut_shorten` **10,060.5 → 9,781.3 ms = -2.8%**、`s8a_prompt_ms` **24,044.9 → 22,660.3 ms = -5.8%**、`s8a_lookahead_async` next-layer **0.6 ms / 47 calls = prewarm 12,425.3 ms の 0.0%**、`s8a_warm_total` +0.7% / `s8a_lookahead_worth` +0.8% は WARN、arm3 の長文生成文は arm2 と 1 バイト一致 `9489fc930bdd131d…`、`Xid 0`、`8010` 自動復旧、保護項目 PASS）。§3.10 〜 §3.13 まで続いた prewarm 後退は `FNX_ZB_CLUSTER_MIN_ROWS` を arm から外した（既定 OFF 維持）ことで消えた。唯一の FAIL `s8a_status_keys_s8apara` の真因は **arm3 の native engine が 2 本目の prefill（67 token）で `prefill: hc read: out of memory`（`engine/src/split/src/prefill.cu:716`）を出して終了していたこと**で、3 つの疑問へ一次回答した。(1) `BANKS=0/0` / `enabled=false` / `tier_free_mib=0` は `l2status_s8apara.json` が crash 2 s 後の engine 実回答で、`engine/src/split/src/l2_banks.cu:1485` が `s.banks.empty()` へ `state="unavailable"` を立てる形そのまま（既定値は `l2_banks.hpp:83`）＝モデルを載せ直していないプロセスの答えで、arm1 / arm2 の `43/43` active とは別物。(2) `det_s8apara.json` / `det_s8aparab.json` の `chars=1`（sha `01ba4719…`）は本文の無い **error document**（HTTP 400 の `invalid_request_error` と HTTP 500 の `server_error` / stats の `PROMPT_N=None` / `FINISH=None`）で、`det_s8aparalong.json` の chars=218（`content` 空 + `reasoning_content` 217 字 / `finish=length`）とは `reasoning_content` の実体で完全に切り分く。(3) `1,024 行`（`slice 2048` / 2,600.00 MiB / GGUF 48,884）は 3 本目の `l4fill: prefill` 印字（`s8apara/strata-tp.log:188`）が `0 row(s)` / `0 slice(s)` / GGUF 1,012 で死んだ pass を映した結果（arm1 は 512 + 511 + 510 = 1,533 行 / 3,892.38 MiB、arm2 は 1,535 行 / 3,897.46 MiB）。**OOM へ失敗した CUDA call の名前はログに印字されていないため要確認**（`journalctl` に OOM killer の記録は 0 件で host RAM 由来ではなく、arm3 だけ boot 時点 card 2 free が 9.55 GiB（arm1 9.64 / arm2 9.66）と 0.09 - 0.11 GiB 狭く auto sizing が 578 MiB×4 / 1,157 MiB×2 を 580 / 1,160 へ膨らませた）。同じ Run で **FAIL を緑していた 5 穴**も塞いだ（`det_answer_state` の 3 値門で error / 空応答を WARN でも 1 バイト一致 PASS にもしない・`s8a_banks_verdict` の `banks_total >= 1` で `0/0` を FAIL・`s8a_err_lines` へ `failed:` / `out of memory` / `native ERR` / `engine stopped unexpectedly` を追加・`s8a_arm_complete_verdict` の 5 材料で boot だけ完走を弾く・`s8a_boot_conditions` で 3 arm の boot 時点 free を engine 印字から残す）。**C++ / CUDA は未変更**（stage `42f4b6aadf80ad7e623da531df9bf42a` 不変・`cuobjdump` 基準差分 0 行・シンボル 3,542 不変）。**検証（01:10 - 01:18・`CUDA_VISIBLE_DEVICES=""`）**: `bash -n` 3 本 RC=0（`logs/tmp/s8a_rechain_v17.txt`）、全 23 モード `--dry-run` rc=0 / WARN 0 / FAIL 0（`s8a_dryrun16.txt` の `S8A_DRYRUN_DONE bad=0`）、**mock `MOCK: PASS`**（158 関数実呼び / 判定向き 834 件一致 / 静的検査 27 本 / run/20261227-234150 の実 file を fixture にした `det_sanity` 5 本と `det_repeat_cmp` 2 本・`s8a_errlines_*` 3 本・`s8a_arm_complete_*` 3 本・`s8a_banks_*` 5 本・`s8a_bootcond_*` 3 本）、**変異 `MUT: PASS`（caught=182 / missed=0 / anchor_problems=0）**（新規 9 本）、Python l7 **Ran 224 tests / OK**、`tools/check --only docs` passed 7 / failed 0、`check_links.py --anchors` 154 pages all resolve、`pages_verify.py` **PAGES VERIFY: PASS / dangling 0**、禁止簡体字 6 語 **0 件**（設計書側に残っていた不自然な動詞表記 4 箇所は自然な語へ整形）。保護は出荷 `443db65350dbde071a851c9350f419be` / stage `42f4b6aadf80ad7e623da531df9bf42a` / `bank_split` `bae5921f52bc1ec0ac1996f27fcdd5a1` / `l7_adopt` `9450b69a238585170eb657a37cf4996f` / `draft_vocab_en.bin` 162,100 B（`f674c9341b56f3f8c495f67daac6fd7c`）/ 本番 `/health` = 200 / `xmoe_rw` `2e852d3` clean / 原本 20 leaf は `logs/tmp/s7f_now_{organ,gguf}.txt` と diff 0 行 / untracked は `engine/strata-split-2-sm75.bak_pre_*` 6 件だけ。**次段**は boot 枠の狭さとノブの切り分け（`s8a_boot_conditions` が WARN を出さない同一枠での Run 22b 再走）。`push` / PR / `--amend` / `rebase` は未実施 |
| v2.0 | 2026-12-28 | **Step 8a を Gate C 通過でクローズ**。実機 Gate C **run/20261228-012514（`--step8a-only` / 9 走目 / stage `42f4b6aadf80ad7e623da531df9bf42a`）= PASS 76 / WARN 7 / FAIL 0**（所要 554 s・`Xid 0`・`8010` 自動復旧 @ 95 s / `logs/tmp/gatec_step1/summary.txt:112`）を §3.15 に記録。判定は arm2（8a OFF）→ arm3（`CUT_PARALLEL=1` + `LOOKAHEAD=1`）の同一条件コールド 1 対 1 で、**`s8a_cut_shorten` 11,326.0 → 9,506.8 ms = -16.1%**、**`s8a_warm_total` 24,357.0 → 21,892.2 ms = -10.1%**、**`s8a_lookahead_worth` 24,357.0 → 21,892.8 ms = -10.1%**、**`s8a_load_seconds` 62.0 → 56.7 s = -8.5%**、**`s8a_prompt_ms` 24,689.4 → 23,038.1 ms = -6.7%**、**next-layer 0.6 ms / 47 calls = prewarm 12,385.4 ms の 0.0%**。prewarm の実効は 3.75 GiB/s（OFF）→ 3.94 GiB/s（ON）で §9.2 の「OFF の床へ戻るか」を上回って解消。**`s8a_boot_conditions` PASS（tier 差 0.02 GiB / cards min 差 0 MiB / host 差 0.5 GiB）**により、run/20261227-234150 の `prefill: hc read: out of memory` は `FNX_ZB_LOOKAHEAD` の仕事量ではなく boot 時点の VRAM 枠の一時的な狭まりと実機で決着（失敗した CUDA call の API 名は印字されず要確認のまま）。greedy 2 本は 1 バイト一致 `89820370d032d660…`、長文は arm1 / arm3 が `9489fc930bdd131d…` で一致し arm2 だけ `3d6ed3868f4b4c13…`（共通前頭 30 / 163 文字）で、arm2 の長文 sha 自体が run/20261227-234150 では `9489fc930bdd131d…` だったため run 間 near-tie として WARN（3 arm の `det_sanity` は文字化け 0）。WARN 7 件 = `det_sanity_*long` 3 本（`max_tokens=256` の正常打ち切り）+ greedy / answer の near-tie 4 本。§0・§3.5・§5.2・§6.3・§9.1・§9.2 を同期（wide 読みは 5/4 門を 1 度も通らないので `FNX_ZB_CLUSTER_MIN_ROWS` は既定 OFF のまま範囲外、`BANK_COOL` は逆効果決着済み）。**C++ / CUDA は未変更**（stage `42f4b6aadf80ad7e623da531df9bf42a` 不変・`logs/tmp/s8a_gateB.txt` の `raw_diff_lines=0` / `sym_records` 3,542 → 3,542 / 警告 0 行）。検証は `bash -n` RC=0、全 23 モード `--dry-run` `S8A_DRYRUN_DONE bad=0`、`MOCK: PASS`（判定向き 834 件一致）、変異 `caught=182 / missed=0 / anchor_problems=0`、Python l7 `Ran 224 tests / OK`、`tools/check --only docs` passed 7 / failed 0、`check_links.py --anchors` 154 pages all resolve、`PAGES VERIFY: PASS` / dangling 0、禁止簡体字 6 語 0 件。保護は出荷 `443db65350dbde071a851c9350f419be` / `bank_split` `bae5921f52bc1ec0ac1996f27fcdd5a1` / `l7_adopt` `9450b69a238585170eb657a37cf4996f` / `draft_vocab_en.bin` 162,100 B（`f674c9341b56f3f8c495f67daac6fd7c`）/ 本番 `GET /health` = 200 / `xmoe_rw` `2e852d3` clean / 原本 20 leaf は基準 log と diff 0 行 / untracked は `engine/strata-split-2-sm75.bak_pre_*` 6 件だけ。**次段**は Step 8b-1（§4.8.2）。`push` / PR / `--amend` / `rebase` は未実施 |
| v2.1 | 2026-12-28 | **Step 8b-1（オフライン機能蒸留パイロット）を実装**し、その形と一次契約を §4.9 へ起こした。**C++ / CUDA は 0 行**で stage `42f4b6aadf80ad7e623da531df9bf42a` のまま、`bank_split` `bae5921f52bc1ec0ac1996f27fcdd5a1` と `l7_adopt` `9450b69a238585170eb657a37cf4996f` をそのまま呼ぶ。実装は `out/Strata/tools/` の Python 5 本 ＋ 設問 JSONL 2 本 ＋ CPU 単体 5 本で、`l8_contract.py`（527 行 = CRC-64/XZ・plan / ledger / 帰化の白名单・`${NAME}` 解決・`republish` 1 命令・文字化けと素数）、`l8_heat.py`（214 行 = Stage 1 の heat 上位 K 席、既定 K = 8）、`l8_teacher.py`（450 行 = Stage 2 の教師採取と sandbox 採点、`--dry-run` は `urlopen` 0 回）、`l8_fork.py`（737 行 = Stage 3 の `alpha = 0` 恒等フォーク → staging GGUF → `bank_split split` / `verify` / `anchors` 実呼び → `.bank128` + `.idx` 再読照合 → 帰化 ledger → `l7_adopt` 判定）、`l8_gate.py`（370 行 = Stage 4 の byte 照合 + pass@1 非劣化 + 一般会話健全 + 白名单 + `check_inputs.py` 実走 → **通過時のみ** 2 目録と 2 コマンド、`applied:false`）、`l8_bench_coding.jsonl`（14 問、各設問が `check(ns)` 自带）・`l8_bench_general.jsonl`（6 問）。**工具はモデル名を持たないので任意母艦 × 任意ドナーで同じ形**（Qwen / DeepSeek は検体）。§4.8.3 の 4 判断点（①昇格トリガ、②ドナー実行の場所、③有効化の単位は 1 台帳 1 reload、④コード専用は台帳スコープ切替）を推奨案で確定し、8b-1 の実装対応表を足した。一次確認した既存契約は §4.9.2: heat は順位のみ（`terminal/serve/expert_heat.py:5-7`、route は `terminal/serve/server.py:10031-10037`）、`reload` の body は `:` 区切りで null は起動時の列表へ戻る（`server.py:10293-10305`）、別の列表を許す switch は `engine/src/split/src/l4_catalog.hpp:656-663` で off なら両列表を引用して拒否（`l4_reload.hpp:124-131`）、1 回の cut は行を飛ばせない（`bank_split.hpp:294-298`）ので**連続行ラン 1 本 = 1 バンクセット**、`source.path_knob` は完全に `${NAME}`（`bank_split.hpp:418-421`、`bank128.hpp:516-525`）、`payload_class=FREE` 拒否（`bank_split.hpp:410-413`）、plan の `row_base` は `logs/tmp/gatec_step1/check_inputs.py:32-33` の `PLAN_KEYS` が受け無いので書かない、帰化 1 行の語彙は `l2_naturalize.hpp:131-176`（`row=` は bank 内の行 `:74-77`）、1 行の並びは gate → up → down（`tools/l7_distill.py:703-714`、`delta_fold.hpp:266-268`）。**C++ 0 行で完結する範囲**（恒等フォーク → 結晶 → `l7_adopt` → 帰化 ledger → 2 目録 + 人が 1 回撃つ `republish`）と、**8b-2 へ送る 3 口**（`h_pre` / `h_post` の活性タップ、`LOWRANK_DELTA` の差分 safetensors を母艦表現空間で生む最適化（`encode-delta` と fold 読む側は既存：`bank_split_main.cpp:194-207`・`bank_split.hpp:1664-1692`）、L1 昇格イベントの発表口）を §4.9.3 に分けた。検証（`CUDA_VISIBLE_DEVICES=""`・GPU / 本番 `8010` 非接触）: 新規 CPU 単体 **120 本 OK / 警告 0**（`test_l8_contract` 25 / `test_l8_heat` 11 / `test_l8_teacher` 21 / `test_l8_fork` 27 / `test_l8_gate` 36）、既存 Python l7 **Ran 224 tests / OK**、`bash -n` 全本 RC=0、全 23 モード `--dry-run` rc=0 / `WARN 0` / `FAIL 0`、`MOCK: PASS`、変異 `MUT: PASS`（caught=182 / missed=0 / anchor_problems=0）、`tools/check --only docs` passed、`tools/check_links.py --anchors` all resolve、`pages_build.py` + `logs/tmp/pages_verify.py` **PAGES VERIFY: PASS** / dangling 0、禁止簡体字 6 語 0 件。テストが disk へ出す実体は合成母艦（Q8_0・3 層・4 専門家・`d_model` 32 / `d_ff` 64）と tier 自身の writer が切る 128 MiB バンクだけで、`STRATA_TEST_TMPDIR` の tmpfs 上で tearDown が掃除し、SSD-PUTU3C に使い捨て fixture を残さない。保護は出荷 `443db65350dbde071a851c9350f419be` / stage `42f4b6aadf80ad7e623da531df9bf42a` / `bank_split` `bae5921f52bc1ec0ac1996f27fcdd5a1` / `l7_adopt` `9450b69a238585170eb657a37cf4996f` / `draft_vocab_en.bin` 162,100 B（`f674c9341b56f3f8c495f67daac6fd7c`）/ 本番 `GET /health` = 200 / `xmoe_rw` `2e852d3` clean / 原本 20 leaf は基準 log と diff 0 行 / untracked は `engine/strata-split-2-sm75.bak_pre_*` 6 件だけ。**未実施**は実母艦 × 実ドナーのパイロット（§4.9.4）と 8b-2 以降・8c・`push` / PR / `--amend` / `rebase` |

| v2.2 | 2026-12-28 | Step 8b-1 の実機パイロット事前確認で出た 2 点を C++ / CUDA 0 行で根治し、**Gate C ランナーへ `--step8b1-only`（Run 23）を結んだ**。(1) **母艦が 2 shard**（`…-00001-of-00002.gguf` 55,063,448,064 B / 1,223 tensor、`…-00002-of-00002.gguf` 28,800,138,432 B / 1 tensor = `per_layer_token_embd.weight` / fingerprint `sha256:32a3beb2dba37d443b2b0c781bfcfee1`）なので、`l8_fork.py` に `resolve_mother_shards()`（`:87`：`tools/l7_hints.py:146` の `shard_set()` で同一 dir の N 枚を解決し、欠けた葉は名指しで拒否）・`MotherSet`（`:116`）・shard 単位の `read_at()`（`:164`）・**解決した全 shard** の dev / inode / size / mtime_ns 比較（`l8_contract.py:468` / `:482`）を入れ、shard 別読按 `mother_reads.per_shard`（`:181` / `:188`）を report へ出した。単一 GGUF は 1 枚集合で従来どおり。(2) **本番 `8010` の `/api/expert-heat` は 404**（`terminal/serve/expert_heat.py:42-44`）で、conf 案は server が `--expert-profile-save` を engine へ渡す（`terminal/serve/server_parts/engines.py:912`）が split engine が `unknown argument` で throw するため C++ 0 行では通らない（`engine/src/split/tools/sfnx.cpp:266`・stage の `strings` で `expert-profile-save` 0 件）。よって Run 23 は **`FNX_ROUTE_COUNT=1` + `FNX_ROUTE_FILE` の route 計数**（`sfnx.cpp:707-781` / `:1468-1471`、`engine.hpp:148-149`。この母艦で 196,608 B）で熱を読む。Run 23 は stage `8002`（一時 conf・本番 conf は編集 0）の boot から無停止 `republish` 往復と staging GGUF の掃除までを結んだ **判定 42 本**（§4.9.6）。あわせて `l8_teacher.py` が設問自带の `max_tokens` を尊重し（`:335`）、素数 30 個の設問が 256 token で潰れなくなった。§4.9.1 / §4.9.2 の行数と line 参照を実ファイルへ同期し、§4.9.5 と §6.3 の収支を実測へ更新した。検証（`CUDA_VISIBLE_DEVICES=""`・GPU / 本番 `8010` 非接触）: 新規 CPU 単体 **145 本 OK**（contract 31 / heat 18 / teacher 23 / fork 37 / gate 36・`bank_split` と `l7_adopt` は実呼び）、既存 Python l7 **Ran 224 tests / OK**、`bash -n` 全本 RC=0、**全 24 モード** `--dry-run` rc=0 / `WARN 0` / `FAIL 0`、`MOCK: PASS`（172 関数実呼び / 未定義変数 0 / 判定向き 908 件一致）、変異 **`MUT: PASS`（caught=227 / missed=0 / anchor_problems=0）**、`tools/check --only docs` passed、`tools/check_links.py --anchors` all resolve、`pages_build.py` + `logs/tmp/pages_verify.py` **PAGES VERIFY: PASS**、禁止簡体字 6 語 0 件。**C++ / CUDA と stage は非接触**（`engine/` 差分 0 行・出荷 `443db65350dbde071a851c9350f419be` / stage `42f4b6aadf80ad7e623da531df9bf42a` / `bank_split` `bae5921f52bc1ec0ac1996f27fcdd5a1` / `l7_adopt` `9450b69a238585170eb657a37cf4996f` / `draft_vocab_en.bin` 162,100 B `f674c9341b56f3f8c495f67daac6fd7c` / 本番 `GET /health` = 200 / `xmoe_rw` `2e852d3` clean / 原本 20 leaf 不変 / untracked は `engine/strata-split-2-sm75.bak_pre_*` 6 件だけ）。**未実施**は Run 23 の実機実行と 8b-2 以降・8c・`push` / PR / `--amend` / `rebase` |
| v2.3 | 2026-12-28 | 実機 **Run 23 初走 `run/20261228-104405`（`--step8b1-only` / stage `42f4b6aadf80ad7e623da531df9bf42a` / PASS 51 / WARN 1 / FAIL 19・所要 1,243 s）**の一次実測を §4.9.7 に記録し、**C++ / CUDA 0 行のまま 7 点を根治**した（実測根拠はすべて run dir の実ファイル）。**boot 54.6 s・`FNX_ROUTE_FILE` 196,608 B・コード 14 問と一般 6 問の before 採点までは正常**で、FAIL 19 のうち 16 は `s8b1_fork`（rc=1）の連鎖・単独 FAIL は `s8b1_mother_shards` と `s8b1_gate`。(1) **shard 枚数の文字列比較**（`grep -c` の `2` と leaf 名 `00002`）→ 10 進正規化（`run_gatec_step1.sh:10573-10577`）、(2) **staging knob を dir へ渡していた**結線誤り → `l7_distill.py:1258-1279` の要求どおり `<out-dir>/l8fork-staging.gguf` へ 1 席化（`:10495-10501` と env 4 箇所 `:10654` / `:10870` / `:10935` / `:11067`、§4.9.4 の手元コマンドも同期）、(3) **NaN 誤爆**（`information` の `inf`。`gate.json` は pass@1 1.0 / 破綻 0 の一般会話を拒否）→ 語境界 `_NAN_WORD`（`tools/l8_contract.py:506` / `:524`）、(4) **熱席 8 件が全部 L0・`+19339`**（before 未出現 3,875 席が同率 / 増火席は 21,572 件）→ `l8_heat.pick()` を**実発火回数（decode + prompt 合計）の差分降順**へ（`tools/l8_heat.py:94`、`order_by` と `tie_width_at_cut` を報告。真の上位 8 席は L24/E370 +3,892 … L15/E494 +3,064 で、当時の 8 席の実増分は 7〜163）、(5) **pass@1 0.071429（1/14）と 1,243 s**（13/14 が `content` 空・`finish=length`・`reasoning_content` 715〜1,253 字。engine log は 1 問 ≈ 59 s = prefill 24.7 s + 256 tok 思考）→ 採点は content 空を `never reached content` で fail（`tools/l8_teacher.py:401-408`）、`reasoning_effort` を送り（`:268-269`、cache key へ `:242-245`）`reasoning_tokens` / `elapsed_s` を記録（`:294-297` / `:376-377`）、Run 23 は `GATEC_S8B1_REASONING`（既定 `none`）で揃え、設問は 256 → **512 token**、`s8b1_time` の rec に内訳、(6) **合成母艦 fixture が Q8_0 に 18 B/block**（実寸は `(32, 34)` / `tools/l7_distill.py:81`）→ 32 quants へ修正 + 宣言サイズ一致の検査追加、(7) **`l8_fork.py` が 1 層 2 run で別 bytes を切る**（`layout["offsets"]` が tensor 名 key → 恒等 CRC が動き @mf も衝突）→ `run_tensors_and_offsets()`（`:579-603`）と順序付き `layout["placed"]`（`:683-686`）で run 番号のスライス化、`EightNonNeighbourSeatsAcrossShards` で 2 shard × 非連続 8 席 → 6 set・6 個の別 @mf・両 shard RO 不変を実測。検証（`CUDA_VISIBLE_DEVICES=""`・GPU / 本番 `8010` 非接触）: **CPU 単体 164 本 OK / 警告 0**（contract 32 / heat 22 / teacher 31 / fork 43 / gate 36）、既存 l7 **Ran 224 tests / OK**、全 24 モード `--dry-run` `WARN 0 / FAIL 0`、`MOCK: PASS`（`S8B1STATIC` 21 検査が 7 点を実ファイルの文字列で要求）、変異 **`MUT: PASS` caught=249 / missed=0 / anchor_problems=0**（Run 23 の回帰変異 22 本追加）、`tools/check --only docs` passed、`tools/check_links.py --anchors` all resolve、`pages_build.py` + `logs/tmp/pages_verify.py` **PAGES VERIFY: PASS**、禁止簡体字 6 語 0 件。変更は `out/Strata/tools/` の Python 5 本と設問 JSONL 1 本と docs 1 本で、**`engine/` 差分 0 行・ビルド 0 回**（保護: 出荷 `443db65350dbde071a851c9350f419be` / stage `42f4b6aadf80ad7e623da531df9bf42a` / `bank_split` `bae5921f52bc1ec0ac1996f27fcdd5a1` / `l7_adopt` `9450b69a238585170eb657a37cf4996f` / `draft_vocab_en.bin` 162,100 B `f674c9341b56f3f8c495f67daac6fd7c` / 本番 `GET /health` = 200 / `xmoe_rw` `2e852d3` clean / 原本 20 leaf diff 0 行 / untracked は `.bak_pre_*` 6 件だけ）。**未実施**は根治後の Run 23 再走（`republish` 往復と 2 目録の非劣化の実測）と 8b-2 以降・8c・`push` / PR / `--amend` / `rebase` |
| v2.4 | 2026-12-28 | Step 8b-2 の 2 本柱を実装・実測し、§4.10 に記録した（実測値はすべて `logs/tmp/s8b2_*` の実ファイル）。**(1) engine 側へ最小活性タップを 1 箇所追加**: `FNX_TAP_SPEC` / `FNX_TAP_OUT` / `FNX_TAP_MAX_SAMPLES`（既定 OFF・未設定は relaxed bool 1 個で return）、呼び出しは `Engine::prefill_pass` の MoE down GEMM 直後の `engine/src/split/src/prefill.cu:2411` の 1 行と `engine/src/split/CMakeLists.txt` の結線 16 行だけ、新規は `src/l8_tap.hpp`（47 行）/ `src/l8_tap.cpp`（291 行）/ `src/l8_tap_rules.hpp`（340 行）+ `tools/l8_tap_rules_test.cpp`。**新規 kernel 0・新規 CUDA stream 0・新規 pinned 常駐 0**（pair 表も活性行も、その行を書いた stream 上の `cudaMemcpyAsync` + `cudaStreamSynchronize`だけ、arena は `kRowsPerNote = 512` 行分）。**Gate B**: 新 stage **`f5b49abfd5be8acfb88a0d9b596ae6a0`**・`cuobjdump --dump-resource-usage -arch sm_75` は基準 `logs/tmp/s3i_res.txt` へ **差分 0 行**（`logs/tmp/s8b2_res_final_diff.txt` は 0 バイト）・**シンボル 3,542 件不変**（added 0 / changed or gone 0）・ビルド警告 0 行。**Gate A**: C++ 単体 **52 本中 51 pass**（fail は `card_check_test` のみ＝環境の既存 GPU 要・ビルド診断 0 行）、`l8_tap_rules_test` と `zb_cluster_fill_test` は ASan + UBSan を 3 回ずつで **`run_rc=0,0,0` / sanitizer 0 行**。**(2) `LOWRANK_DELTA` の畳み込み契約を一次確定**（method C の出力側分離加算 `delta_apply.hpp:6-13`、`DA_RANK_MAX = 8`、coef が 0 の項は飛ばすので `alpha = 0` は恒等、basis は差分 bank の meta row が `rank × chans` float を厳密に載せ、**meta row が payload 範囲（= 行数 × diff の行幅）へ収まることで rank ≤ 席数**（`bank_split.hpp:2475` / `bank128.hpp:1726-1731`）、差分が実際に載るのは tier 自身の prompt step の band（`l2_pf.cu:2732` / `:2741`）、plan の各 entry は `plane_index` 必須）。**(3) RTX 5070 実測**（3 ガード code 強制: UUID `GPU-c0281cc4-…` 単独固定 / 確保前 free **1,893 MiB ≥ 1,536** / `set_per_process_memory_fraction(0.06, 0)` / 枠 768 MiB。RTX 2080 Ti ×2 と本番 `8010` は非接触）: 実母艦 2 shard から `L24/E370` の `gate`/`up`（IQ2_S）と `down`（IQ4_NL）を **pread 3 回 / 1,971,200 B** だけ読んで Read-Only 検証し、**dequant oracle 照合 worst_abs_diff 0.0**（3 tensor）、母艦重み固定で **rank 1 の `ΔW = B A`` を最適化して MSE `1.906578539490056e-08` → `5.039788586458371e-09`（除去 73.566%）・0.609 s・972 fits**、**peak alloc 171.84 MiB / peak reserved 186 MiB・カード実使用 +515 MiB（768 MiB 枠内）**、`bank_split encode-delta` **rc=0** で `.bank128` + `.idx`（**crc_problems []**・payload row **12658** + meta row **1000000000**）と帰化台帳を出力、**読み直し誤差 worst_abs `1.8189894035458565e-12` / rel_l2 `4.7617227531522986e-08`**、`alpha = 0` base は model_id **`l8b2-base-95a8b3c76dd47146@mf32a3beb2dba37d44`**。rank 4 は solver 品質 **97.764% 除去 / 3.094 s** まで出たが 1 席 bank では meta row 門で拒否されたので**既定 rank は 1**。**(4) 事故と byte 完全復旧**: 実測中に `l8b2_distill.py` が母艦 shard 1 を 11,766 B の hint JSON で上書き（`kc.dump_json` は `os.replace`）→ SSD 側原本コピーで**全文 MD5 `b909d0682250f03b2cdfe21b4b01c568`（55,063,448,064 B）一致**で復旧（`logs/tmp/s8b2_md5_verify.txt`。復旧で shard 1 の inode は 1524898 → 1524906 に入り、size / mtime と全文 MD5 は原本一致）、本番 `8010` は事故前の inode を fd に保持して稼働継続（`GET /health` 200）、`refuse_mother_write()`（`tools/l8b2_distill.py:608-617`）で再発防止＋CPU 単体回帰。**(5) 手元 1 発パイロット `tools/l8b2_pilot.py`**（9 段: guards → `8010` 退避 → `8002` boot（`FNX_TAP_*` + `FNX_L4_CATALOG_RELOAD_ALLOW_LIST=1`）→ before 採点 → 教師週（tap 分離の 2 目起動）→ distill → 無停止 `reload`（ms 実測）→ after 採点 → `manifests: null` で巻き戻しと `8010` 自動復旧・scratch 掃除）を用意し、`--dry-run` は rc=0 / `missing []` / `binary_problems []` を実測。**確認点**（§9.2 の 10）: tap が採るのは card が答える席で、差分が載るのは tier の step なので、`after` に効くにはその席が tier 側で計算される必要がある（tier 席なら tap が `runs off-card` を告げて 0 行 → distill は fail-closed）。検証: 新規 Python 単体 `test_l8b2_distill.py` / `test_l8b2_pilot.py` を含む l8 系と既存 **l7 = `Ran 224 tests / OK`**、`docs` 検査（`tools/check --only docs` / `tools/check_links.py --anchors` / `pages_build.py` + `logs/tmp/pages_verify.py` / 用語 6 語 0 件）。**巨大 Bash ハーネス 3 本は凍結**（編集 0・新規モード / mock / 変異なし）で、stage MD5 梯子 `42f4b6aadf80ad7e623da531df9bf42a` と tap build `f5b49abf…` の食い違いは §4.10.6 に記録した。**未実施**は pilot 実走（`republish` 往復と after 採点）・8b-3 / 8c・`push` / PR / `--amend` / `rebase` |
| v2.5 | 2026-12-28 | **`tools/l8b2_pilot.py` の手元実走 1 周目を一次精査して 3 点を根治**（`engine/` 差分 0 行・ビルド 0・GPU 実行 0・本番 `8010` 非接触）。**実測の功**: stage `f5b49abf…` の tap が `l8tap-dim2560-card0.bin` を書き、before 14 問が **pass@1 0.928571**（`broken 0`・`thinking_only 0`）。**真因 1**: `boot()` の `setsid` + `start_new_session=True` で util-linux `setsid` が fork して即 exit → `Popen.pid` は死んだ wrapper、`stop()` は "already stopped"、教師週は rc=64 で生存者へ相乗り（`engine_hinted.log`）・`tap_hinted` 空、`8002` が 5070 を握って `restore_8010` は 1,800 s で health 0。**根治 1**: `setsid` 単独 + `getpgid == pid` 検証（最大 3 s）、`stop()` は port 実測と run.json 限定 sweep、`boot_hinted` 前に port close と 5070 free 回収を必須化、`--restore-wait` 240 s + `prod_8010.log` tail。**真因 2**: solver 呼び出しに `--make-base` が無く `l8b2_distill.py:748-749` で rc=1 → `distill_argv()` で固定（`plan()` も同じ関数）。**真因 3**: `ok` が `plan()` 固定・`return 0` 無条件 → `judge()` が終了時に全項目を数え直し、空 tap（`tap_stats()` の実 record 数）、solver 失敗、HTTP 非 200、stage port 未 close、`restore_8010` 非 200、母艦移動、出荷 MD5 変化で **`ok: false` かつ exit 1**。検証は `test_l8b2_pilot` を 9 → **22 本**（`Ran 22 tests / OK`）、`test_l8b2_distill` 35 本 OK、`--dry-run` rc=0 / problems 0（`logs/tmp/s8b3_dryrun.json`）。既存 flake 1 件を記録（`test_l8_contract.py:360` が ntfs3 の mtime 分解能で落ちる／§4.10.7） |
| v2.6 | 2026-12-28 | **`tap_before` / `tap_hinted` の `records: 0` を engine 側で根治**（`l2_pf::step()` の tier 席タップ）。一次証拠は `logs/tmp/s8b2_pilot/strata-tp.log:129-131` の `fnx: l8tap: layer 24 expert 370 runs off-card: its row of part holds the previous chunk, so the tap records nothing for it`（3 boot 分で同一）で、**`24:370` は L2 tier 席**＝`LOWRANK_DELTA` の加算が載る `l2_pf.cu:2732` / `:2741` と記録点がすれ違っていたことが真因。`l8_tap.hpp` へ `tier_open` / `tier_card` / `tier_close` を宣言し、`l2_pf.cu:2712`（step の最初の GEMM 直前・pair 表 1 枚だけ host へ）・`:2749`（`moe_down_mma` と `fold_apply` の間・**差分畳み込み前の母艦自身の答**を card 別に積む）・`:2767`（step の最後の仕事として landing & 追記）へ結んだ。**新規 CUDA カーネル 0・新規 stream 0・新規 pinned 常駐 0**、既定 OFF は `armed()` の 1 分岐。席の極性は device 側 `run_tier` が 1 = tier 実行 / host 側 `run_card()` が 0 = tier 実行（`l2_pf.cu:109-110` / `:1838`）で、tap は両側から同じ `run_card(l)` を読む（`l8_tap_rules.hpp` の `seat_answers_on_tier()` / `answered_on_exactly_one_side()`）。card 路の framing は `l8_tap.cpp:189-215` の `write_rows()` へ 1 本化した。**Gate A** = C++ 単体 52 本中 51 pass（fail は `card_check_test` のみ・ビルド診断 0 行）＋ ASan / UBSan 3 回ずつで `asan_ubsan_error_lines=0`（`logs/tmp/s8b2b_gateA_cpp.txt` / `_asan.txt`）、**Gate B** = 警告 0 行・**`cuobjdump -arch sm_75` 基準差分 0 行**・**シンボル 3,542 件不変**・**新 stage `ef7ce41ca356b0b46c0d004657893b80`**（`logs/tmp/s8b2b_gateB.txt`）。Python 側は (1) solver の interpreter 自動解決（`resolve_solver_python()` が `--solver-python` / `$STRATA_SOLVER_PYTHON` / venv / 起動 python / desk venv / `PATH` を `import torch, gguf` で probe。probe は `CUDA_VISIBLE_DEVICES=""` を空にして走る＝試走がカードを触らない。dedupe は `normpath`＝desk venv の `bin/python` は `/usr/bin/python3` への symlink なので realpath では gguf の有無が潰れる）、(2) `fresh_run_scratch()` で boot 前に engine log を `"wb"` へ切り `tap_*` dir を作り直し、`launcher_pid_from_log()` は末尾から読む（前回実行の `launcher_pid_log: 2811511` 誤読の根治）を実施。**tier tap を実データへ通して初めて出た 2 点**も `tools/l8b2_distill.py` で根治：`main()` が 3 つ返る `load_tap_pairs()` を 2 つで受けていた `ValueError: too many values to unpack`（`tap_input()` へ正規化）、および **`ffn()` の転置**（母艦 GGUF は `gate / up = [2560, 640] = [n_model, ff]`・`down = [640, 2560]`で tap の h_pre は n_model 幅。実測の死文言は `mm: mat1 and mat2 shapes cannot be multiplied (48x2560 and 640x2560)`。転置除去＋fixture を実軸へ修正）。**RTX 5070 実測**（UUID 単独・空き `>= 1536 MiB` fail-closed・`set_per_process_memory_fraction(0.06, 0)`。5070 で本番 `8010` が 8502 MiB 常駐のため空き待ちして通過、床は未低下）: Run A（既知 rank-1 変位）= MSE `9.0608737e-08 → 5.8044431e-08`（35.94%）・`0.736 s`・`peak_reserved 186.0 MiB`・card delta `516 MiB`・`encode-delta rc 0` / 読み直し rel_l2 `4.762e-08`；Run B（**tier framing の実 tap 48 行 × 2 card partial**）= MSE `2.4971222e-03 → 2.4911766e-03`（0.238%・自蒸留ゆえ残差は fp16 accumulate 側）・`0.564 s`・card delta `525 MiB`・`encode-delta rc 0` / 読み直し worst_abs `2.328e-10`、**母艦 2 shard は inode / size / mtime diff 0 行**。`--dry-run` は `ok true` / `dry_run_problems []` / solver = desk venv。検証: `test_l8b2_distill.py` **38 本 OK**・`test_l8b2_pilot.py` **31 本 OK**・凍結 3 ファイル（`run_gatec_step1.sh` `8da93012…` / `mock_check.sh` `4f1a0cfa…` / `s7b_mock_mutation.sh` `20740eba…`）は**未編集**・出荷 `443db65350dbde071a851c9350f419be` / `bank_split` `bae5921f52bc1ec0ac1996f27fcdd5a1` / `l7_adopt` `9450b69a238585170eb657a37cf4996f` / `draft_vocab_en.bin` 162,100 B `f674c9341b56f3f8c495f67daac6fd7c` / 本番 `GET /health` = 200 / `xmoe_rw` `2e852d3` clean / 原本 20 leaf 不変 / untracked は `engine/strata-split-2-sm75.bak_pre_*` 6 件だけ。**未実施**は新 stage での実機パイロット 1 周（教師 target での蒸留）・8b-2 以降・8c・`push` / PR / `--amend` / `rebase` |
| v2.7 | 2026-12-28 | **実機パイロット 2 周目で残った 3 点を C++ / CUDA 0 行で根治**（`engine/` 差分 0 行・ビルド 0・凍結 3 ファイル未編集）。**(実測の功)** stage `ef7ce41c…` の tier タップが実機で貫通し `tap_before` = 555 行 × 2 card・`tap_hinted` = 1,036 行 × 2 card（`problems []`）、boot / stop / `8010` 自動復旧（84 s）は 360.9 s で全部成功。**真因 1（`No module named 'gguf'`）**: `resolve_solver_python()` は desk venv （torch 2.15.0+cu132 / gguf）を解決済みだったのに `main()` の solver 呼びが `distill_argv()` の interpreter 引数を省略し、既定値 `""` → `sys.executable`（= `/usr/bin/python3`・gguf 無し）で `l8b2_distill.py:168` の `from gguf import quants` が死んでいた → **既定値そのものを削除**（省略は TypeError）し、呼び側は `solver["path"]` を必須、未解決なら席を消費せず rc=127。**真因 2（tap が掃除で消える）**: 終了 sweep の述語が `taps_to_keep()` の正反対で、失敗週の tap を消し成功週の tap を残していた（`ls` で `tap_before` が消えていた）→ `sweep_targets()` へ分離して反転修正。**真因 3（構造的なすれ違い）**: distill が **boot 済み 8002 の隣**で走っていたため guard 2（free 1,536 MiB 未満で allocation 拒否 / `l8b2_distill.py:117-139`）が全席を弾く見込みだった（実測で 8002 は 5070 の 10,454 MiB を握る）→ **ヒント週停止 → 窓で distill → 3 目 boot で apply / after** へ組み替え、`solver_window` と `boot_apply` を `judge()` の必須項目化。**非対称タップ実測**（pilot と同一経路 `resolve_solver_python → distill_argv → sh`・555 行 × 2 vs 1,036 行 × 2・実母艦 2 shard Read-Only）: `rc=0` / 25.7 s / `tap.rows_used 64` / `tokens_dropped 2,472` / `problems []`（前後で件数が違っても `token_pos` の交差で組み、落ちない）、`encode-delta rc=0` / `crc_problems []`、guards は free `1,583 MiB`・fraction 0.06・card delta 515 MiB。**その副産物で fail-closed 2 点追加**: 合成標的では rank-1 fit が MSE を 0.0012% しか減らさず 8 B の差分行が `coef [0.0]`（`restoration_rel_l2 = 1.0`）で畳み込まれたので、**読み直し rel_l2 >= 0.5 の差分**と **bank の CRC 失敗**を `judge()` が FAIL にする（`encode-delta` rc=0 は適用の証明ではない）。検証: `test_l8b2_pilot.py` **37 本 OK** / `test_l8b2_distill.py` **39 本 OK** / `--dry-run` rc=0・`ok true`・`dry_run_problems []`（`logs/tmp/s8b2c_dryrun.json`）。保護: 4 バイナリ MD5 と `draft_vocab_en.bin` 不変・本番 `GET /health` = 200 / `xmoe_rw` `2e852d3` clean / 原本 20 leaf 不変 / untracked は `.bak_pre_*` 6 件だけ / 未 push |
| v2.8 | 2026-12-29 | **Step 8b-3 の 1 プロセス無停止オンライン蒸留 `tools/l8b2_online_idle.py` を実装**し、手元実走（stage `8fd3c579…`・266.5 s・再起動 0 回・RTX 5070 蒸留 MSE `-22.90%`・無停止 `reload` 200 / `took_ms 64.0` / `gen 0→1`・巻戻し 200 / `1.0 ms`）で残った **`fired: 0 → 0` を engine 側で根治**（§ 4.11）。**一次真因**: `fold_plan()` の候補条件が「その pass が slot へ stream する行」だけ（改版 `l2_pf.cu:1176`）で、tier 常駐席は `s.off[i] = -1` を保つ（`:1690` で -1 初期化 / `:1788-1801` で resident は slot を買わない）ため熱い席ほど候補から落ちる。しかも 19〜48 token の prompt は 1 行も stream しない（`logs/tmp/gatec_step1/run/20261222-133005/s3bon/strata-tp.log:157,160,161,171,172` の `3060 resident, 0 streamed` ＋ `fold: 0 of 0 streamed rows`、同じ run の 1024-row pass は `10310 streamed` / `fold: 7 of 10310`）。手順側は `logs/tmp/s8b3_online/strata-tp.log:602` の `1 streamed row(s) noted … 1 with no copy at this boundary` と `engine_online.log:180` の `noted 1 … fired 0`。**根治**: 既定 OFF の `FNX_PF_DELTA_FOLD_SEAT`（`delta_fold.hpp:72` `seat_free()` / `:80` `row_is_candidate()`。未設定は `taken && off >= 0` で改版と同一式）を開けたときだけ arena 常駐席を候補へ入れ、`l2_pf.cu:1160` `arena_base_holds()` が **ep 表と同じ読み口**（`:1999` の `lc.arena + lc.at[i]`）から 1 行だけ D2H して**同じ `wide_crc`** で台帳の `base_crc` と照合（一致は `kArenaBase -2`・不一致は `Digest` 拒否・store へコピーせず `fold_res` は 0 のまま）。**新規 CUDA カーネル 0・新規 stream 0・新規 pinned 常駐 0**。実適用の証拠は `L2FOLD` status へ **`arena_seats` / `no_mirror`** を足して区別できるようにした（`l2_pf.hpp:181,185`・`l2_pf.cu:3076,3078`・`sfnx.cpp:245-246`）。タップの cap 超過 `24:370:2080:-32` は tier 窓が 1 計画を card ぶん書くため（`l8_tap.cpp:496`）で `l8_tap_rules.hpp:401` `rows_to_write()` が残り分数に絞る。**Gate A** = C++ 単体 52 本中 51 pass（fail は `card_check_test` のみ＝環境の既存 GPU 要）・**ビルド診断合計 0 行**、`delta_fold_parity_test` 433 checks / 0 failures、ASan + UBSan 3 本 × 3 回で run_rc 0,0,0 / sanitizer 0 行（`logs/tmp/s8b6_gateA_cpp.txt` / `logs/tmp/s8b6_gateA_asan.txt`）。 **Gate B** = 警告 0 行・**`cuobjdump -arch sm_75` 基準差分 0 行**・**シンボル 3,542 件不変**（追加 0）で **新 stage `0837ca79bfad5d62d62964daf753bc99`**（`logs/tmp/s8b6_gateB.txt`／出荷 `443db65350dbde071a851c9350f419be` 不変）。Python 側は `l8b2_pilot.py:733` が apply 週で門を開け（tap 週は fold なし）、`why_still_flat()` が停止理由を 2 数で述べ、`STAGE_MD5_WANTED` を `0837ca79…` へ同期。検証: `test_l8b2_online_idle` + `test_l8b2_pilot` + `test_l8b2_distill` **122 本 OK**、`--boot --dry-run` `ok true` / `missing []` / `dry_run_problems []`（`logs/tmp/s8b6_dryrun_idle.json`）、`test_l8b2_online_idle.py` に「台帳が載っても arena 席 0／stream 拒否 1／載った 45」の 3 泳ぎ分けと `rows_to_write` の回帰を追加。副次確認 2 点: `confirm_before` と `confirm_rolledback` の**本文 sha256 は一致**（差は JSONL の `tag` / `elapsed_s` を読む `md5_of` 由来）、`restoration_rel_l2: 0.0` は float32 payload の bit 一致で係数の float64 → float32 丸め `2.384e-9` は別欄（`logs/tmp/s8b3_online/distill_24_370.json`）。保護: 凍結 3 ファイル（`run_gatec_step1.sh` `8da93012e834d55b8f5e998ac95e1ba4` / `mock_check.sh` `4f1a0cfaeeff1786f4de6c1877440fa6` / `s7b_mock_mutation.sh` `20740eba65cff331405e9283e5b121bd`）未編集、出荷 `443db65350dbde071a851c9350f419be` / `bank_split` `bae5921f52bc1ec0ac1996f27fcdd5a1` / `l7_adopt` `9450b69a238585170eb657a37cf4996f` / `draft_vocab_en.bin` 162,100 B `f674c9341b56f3f8c495f67daac6fd7c` / 本番 `GET /health` = 200（`8002` は非 LISTEN）/ `xmoe_rw` `2e852d3` clean / 原本 20 leaf は `logs/tmp/s8b4_now_*` と **diff 0 行** / untracked は `.bak_pre_*` 6 件だけ / 未 push（upstream 未設定）。**未実施**は新 stage `0837ca79…` での実機 1 周（`arena_seats > 0` と `fired > 0` を実測で見る）と 8c・`push` / PR / `--amend` / `rebase` |
| v2.9 | 2026-12-29 | **Step 8b-4 / フェーズ A の実装基盤**を §4.12 に記録し、**`engine/` は 0 行のまま stage `0837ca79bfad5d62d62964daf753bc99`（§ 4.11 の Gate B）を維持**した。**複数席の同時適用は engine 側は既に通る**: `delta_fold.hpp:1123` `load_src` が台帳の全行を読み、`engine.cu:2356` `fold_source_reload` は probe → `fold_reload_boundary()` → `clear_all()` → 全行を再 note するので N 行 = N 席が 1 回の reload で入り 1 回の reload で戻る（席ごとの基底検証は `l2_pf.cu:1431` `arena_base_holds()`、載った席数は `l2_pf.cu:1582` `fold_arena_seats`）。**塞がっていたのは tools 側の命名衝突 2 箇所**で、差分 bank の葉は `l8b2_distill.py:664` が plan へ渡す `asset_prefix` から切り、身分 cut の staging 葉も `l8_fork.py:394-396`（`l8b2_distill.py:921 / :926` から `<prefix>-id` で呼ぶ）で同じ prefix 由来だった＝2 席目を回すと前の席の上へ書かれる。base bank 葉・差分 manifest・graduates の 3 箇所だけが席を持っていた。**根治は tools だけ**: `l8b2_pilot.py:402` `distill_argv(..., asset_prefix="")` へ席名を渡す引数を増やし、`l8b2_online_idle.py` の `seat_asset_prefix()` が席ごとに `l8b2-<L>-<E>` を与える（`${L8B2_OUT}` / `${ZB128_L8_OUT}` は 1 本のまま葉だけを分けられる。`bank128.hpp:1069-1090` `knob_ref_shape` は `${NAME}` と `${NAME}/相対` を許し `..` を拒否）。付随 2 点として (a) 席ループ開始前に run 配下の `graduates_*.txt` を全部払う、(b) **どちらかの窓が 0 行の席は solve せず `distill.skipped_seats` へ理由付きで退避**する（`l2: dyn` は稼働中に席を動かすので 1 席の不在で 1 周を落とさない）。ただし **`L8TAP` の窓報告は名を挙げた席の先頭 8 席まで**（`src/l8_tap.hpp:81` `kStatsSeats = 8`）なので 9 席目以降は理由へ注記する（記録側の `FNX_TAP_SPEC` は `src/l8_tap_rules.hpp:79 / :82` で 4,096 文字まで）。**実教師**: `--use-reference-teacher` は各問の `reference` 欄を hinted pass へ渡す（`l8_teacher.py:57` の `ITEM_KEYS` へ追加、`:116` で空欄拒否。採点器は `reference` を読まないため同じ集合の採点は改版前と同一。`--teacher-cache` の同一 id が勝つ）、`--focus-failed` は `before` で落ちた問だけへ窓 2 を絞る（覆いが 0 件なら `hint.focus_failed.covered = 0` と `warning` を正直に出す）。**評価**: `--eval-set` は reload 直前 / swap 後 / 巻戻し後の 3 度採点し、`shift_row()` が経験集合と held-out の `before → after` を並べて `delta`・`fixed_ids`・`broke_ids`・`improved`・`regressed` を出す。**FAIL にするのは held-out 側の劣化と破綻増だけ**（経験集合の改善は自己反復なので成果数にしない）。新設 2 集合は `tools/l8_bench_online_exp.jsonl` 12 問（経験用）と `tools/l8_bench_online_heldout.jsonl` 12 問（held-out）で、id 共通 0 件・prompt 完全一致 0 件。**`reference` が 24/24 pass、ありそうな誤答ダミー 24/24 拒否、prose のみ 24/24 拒否**（`tools/test_l8_bench_online.py` 9 本。誤答ダミーは `l8_teacher.py:92` が未知の鍵を拒否するため集合でなくテスト側に載せてある）。**推奨席**は 2 つの一次根拠から: (1) `tools/l8_heat.py` の `FNX_ROUTE_FILE` 実回数差（`logs/tmp/s8b7_heat.json`）で **`24:370` +3,892 / `40:449` +3,530 / `8:370` +3,404 / `40:141` +3,391 / `27:311` +3,338 / `44:402` +3,233 / `3:78` +3,086 / `15:494` +3,064**、(2) `l2: dyn: dry-run: first picks` の tier 印字（`logs/tmp/s8b3_online/strata-tp.log` で `l27/e311` **94**・`l40/e141` **26**・`l44/e402` **8**、`24:370` / `40:449` / `15:494` は **0**＝arena 常駐）。そこで **4 席 `24:370,40:449,27:311,15:494`（層 15 / 24 / 27 / 40 へ散らし常駐 2 と tier 2）**、**8 席は上位 8 件そのもの**（報告上限と一致）。**RTX 5070 実測**（3 ガード・`8010` 稼働中の空き 1,867 MiB・`logs/tmp/s8b7_gpu4.py` が runner と同一呼び出し）は **`ok: true` / `problems []`** で 4 席とも `rc 0` / `encode_rc 0` / `crc_problems []`、MSE 除去 **25.12 / 38.57 / 37.72 / 38.25 %**、実測 card 増分 **517〜533 MiB**（`peak_alloc` 172.0〜178.9 MiB・`peak_reserved` 188〜204 MiB）、読み直し rel_l2 **8.89e-09〜5.03e-08**、**4 席ぶんの壁時刻 81.47 s**（fit は 1 席 0.646〜0.898 s）。**葉 8 本（bank 4 ＋ `.idx` 4）は全部別名で衝突 0**、結合台帳 `logs/tmp/s8b7_gpu4/fold_source_online.txt` 4 行は `delta_fold.hpp:933` `parse_src_line` の鍵白名单と `${...}` 参照契約を通過、母艦 2 shard の inode / size / mtime は前後一致。`sweep()` は `*.bank128[.idx]` / `base/*.bank128[.idx]` / `*staging*` / `work/*.safetensors` まで拡張し **24 本 1,160,993,298 B を削除**。検証（`CUDA_VISIBLE_DEVICES=`・GPU と本番 `8010` は蒸留の空き枠以外非接触）: `test_l8_bench_online` 9 / `test_l8b2_online_idle` 39 / `test_l8b2_pilot` 45 / `test_l8b2_distill` 44 の **Ran 137 tests / OK**、`--seat 24:370,40:449,27:311,15:494 --use-reference-teacher --focus-failed --coding-set …online_exp --eval-set …online_heldout --rows 256 --boot --dry-run` は **`ok: true` / `problems []` / `missing []`** で `seat_asset_prefixes` 4 件が正しい（`logs/tmp/s8b7_dryrun.json`）。保護: 凍結 3 ファイル（`run_gatec_step1.sh` `8da93012e834d55b8f5e998ac95e1ba4` / `mock_check.sh` `4f1a0cfaeeff1786f4de6c1877440fa6` / `s7b_mock_mutation.sh` `20740eba65cff331405e9283e5b121bd`）未編集、出荷 `443db65350dbde071a851c9350f419be`・stage `0837ca79bfad5d62d62964daf753bc99`・`bank_split` `bae5921f52bc1ec0ac1996f27fcdd5a1`・`l7_adopt` `9450b69a238585170eb657a37cf4996f`・`draft_vocab_en.bin` 162,100 B `f674c9341b56f3f8c495f67daac6fd7c` 不変、本番 `GET /health` = 200（`8002` は非 LISTEN）・`Xid` 0 件、`xmoe_rw` `2e852d3` clean、原本 20 leaf は `logs/tmp/s8b4_now_*` と **diff 0 行**、`engine/` 差分 0 行（`git diff --name-only engine/` 空）、untracked は `.bak_pre_*` 6 件だけ、未 push（upstream 未設定）。**未実施**は 4 席ぶんの実機 1 周（`arena_seats >= 1`・`fired > 0` の上で実活性 4 席を揃えた正答率改善と `--rank 2` / `--rank 4` 比較）と 8c、`push` / PR / `--amend` / `rebase` |
| v2.10 | 2026-12-29 | **Step 8b-4b**（§4.13）。**正答率改善 0 の一次真因を特定・根治**: 旧ペアリングは窓 1（素 12 問）と窓 2（hint 6 問）を `token_pos` だけで重ね、ヒントは prefix（`l8b2_pilot.py:629-630`）なので task 領域が $H_q$ だけ上がり、**別質問の活性が同じ行に混線**（実測 `seat_rows 87〜96` / `tokens_dropped 814〜1,096`）。`l8b2_online_idle.py` へ **1 問 1 窓の対採取（`--align-per-item`・`--focus-failed` 時自動）**、`l8b2_distill.py` へ **`--tap-pairs` の suffix 整列**（`alignment_mode: "per_item_suffix"` / `aligned_pairs` / `per_item_rows` / `tokens_dropped`）を入れ、cap で落ちた失敗問は `over_cap` / `uncovered` に正直化。**一次確定 3 点**: (1) tap も fold も **prefill の tier step のみ**（hook `prefill.cu:2411`・`l2_pf.cu:2843 / :2876 / :2895`、`fold_apply*` 呼び元 `l2_pf.cu:2865 / :2870 / :2871 / :2877 / :2878 / :2879`、**`l2_dec.cu` の fold/delta 印字 0 件＝decode は畳まない**）、(2) `arena_seats` は **適用席数ではなく base が arena に在った席数**（`l2_pf.cu:1266 / :1527 / :1530-1531 / :1582`、適用証拠は `noted / nonzero / fired`。s8b8 の `arena_seats 0→2 / fired 528` と `strata-tp.log:394` の resident 1 / 非 resident 3 を実値で記録）、(3) **`--rank` の実用上限は結晶化側**（meta row = payload 1 行幅＝`bank_split.hpp:2475` / `bank128.hpp:1726-1731`）で **1 席は rank 1**、高 rank は `l8_fork.py --seats` の N 行 bank が必要 → **`l8b2_distill.py:969-982` に card・mother read・fork より前の早期拒否**を追加。**RTX 5070 実測**（3 ガード・`8010` 稼働中・実 24:370 重み・実 tap 2 pair suffix 整列）: **rank 1 `rc 0` / MSE `1.0215e-03 → 7.8101e-04`（-23.55%）/ fit 0.626 s / card 519 MiB / `encode_rc 0` / `crc_problems []` / rel_l2 1.97e-08**、rank 4 / 8 / 9 は fit まで -37.48% / -46.23% / -47.35% で進んでも結晶化拒否（rank 8 は 799 MiB で 768 MiB 予算超）。**推奨席**を heat × `first picks`（`l2_offload.cu:3553-3566`・先頭 5 件のみ）で見直し **`24:370,40:449,8:370,44:402`**（`27:311` は pick 51 / victim 0 の arena 外席）/ 8 席は上位 8 件。**`engine/` は 0 行・stage `0837ca79bfad5d62d62964daf753bc99` 維持・ビルドなし**。検証: `test_l8_bench_online` 9 / `test_l8b2_online_idle` 49 / `test_l8b2_pilot` 46 / `test_l8b2_distill` 61 = **Ran 165 tests / OK**、4 席・`--use-reference-teacher`・`--focus-failed`・`--eval-set`・`--rows 256`・`--boot` の `--dry-run` は `ok: true` / `problems []` / `missing []`。保護: 凍結 3 ファイル未編集、出荷 `443db65350dbde071a851c9350f419be`・`bank_split`・`l7_adopt`・`draft_vocab_en.bin` 不変、本番 `GET /health` = 200・`Xid` 0 件、`xmoe_rw` `2e852d3` clean、原本 20 leaf 不変、untracked は `.bak_pre_*` 6 件だけ、未 push。RTX 5070 の使い捨ては 2 回の sweep で 757,621,035 B（早期拒否導入前）＋ 290,069,121 B（導入後・`rank 1` のみ結晶化）を掃除し、`logs/tmp/s8b9_gpu` は 118,983 B（ログとメタのみ）|
| v2.11 | 2026-12-29 | **Step 8b-5**（§4.14）。**(a) `85ec5719c`（Python のみ）**：母艦 48 層 × 3 テンソルの `ggml_type` をヘッダメタだけで全数点検し（`logs/tmp/s8b10_census48.json`）、`ffn_down_exps` が **IQ4_NL 39 層 / Q2_0（type 42・1 ブロック 64 値）9 層**（層 1, 8, 10, 12, 13, 20, 21, 30, 36）と確定。**`8:370` 落ちの真因は venv `gguf` の enum 欠落で、本質は tier が `down` を 32 値ブロックで切る `expert_fill.hpp:156`** → `l8_fork.py:417-428` が fork 前に型名で早期終了。**`l8_fork.py --seats` の N 席 1 base bank で `rank <= min(N, 8)` が合法**（`delta_apply.hpp:47 DA_RANK_MAX = 8`）になり、`l8b2_distill.py` / `l8b2_online_idle.py` に束ねモードと「1 席は `rank 1` / 束ねは `min(N, 8)`」の早期拒否、`--distill-code-tokens`（`[質問 + 正解コード]` vs `[ヒント + 質問 + 正解コード]` の 1 問 1 窓対）を追加。**RTX 5070 実測**（3 ガード・`8010` 稼働中）: 4 席 1 bank `rank 4` で **`solver_rc 0` / MSE 除去率 -65.30% / card 638 MiB / `encode_rc 0` / `crc_problems []` / 台帳 4 行すべて `parse_src_line` 通過**（`logs/tmp/s8b10_gpu_summary.json`）。**(b) 本コミット（C++ 最小・`engine/` 5 ファイル）**：無停止 `L2FOLD reload` が載せた**同じ** `LOWRANK_DELTA` を **decode 窓（down 帯）にも適用**（`l2_dec.cu:181-208 fold_window` が down GEMM と答えコピーの間で既存 `swiglu_h16` を使い、`l2_pf.cu:3146-3203 dec_fold_apply` が既存 `delta_apply_launch` / 既存帯をそのまま読む＝**二重ロード・二重 VRAM なし**）。box の `Job`（`out[]` byte 72）と kernel の `BigJob`（byte 264）は別物なので窓の行を拡幅して送る（`upload_fold_jobs`・`l2_dec.cu:39-41` の `static_assert` で固定）。既定 OFF（`l2_dec.cu:748`＝`fold_armed()` かつ `FNX_PF_DELTA_FOLD_DEC`）は確保も分岐 1 回。**`L2FOLD status` へ `dec_fired` / `dec_fired_rows`**（`sfnx.cpp:251-252`、`server.py` は汎用 k=v で無変更、`run.json` の `fired` セクションへ `dec_delta` 等）。**decode 窓は down 帯のみ**（gate\|up 帯は q8_1 活性が必要で `DeltaBand` に読み手が無い）。**Gate A** = C++ 単体 52 本中 51 pass（fail は環境既存 `card_check_test` のみ）・診断 0 行・`delta_fold_parity_test` **465 check / 0 fail**（decode 窓の回帰 4 条）・ASan/UBSan 3 本 × 3 回 **0 行**。**Gate B** = 警告 0 行・**`cuobjdump -arch sm_75` 基準差分 0 行**・**シンボル 3,542 不変**（追加 0）で **新 stage `1230bff38f0ca4d0d66490afd2e9f704`**（出荷 `443db65350dbde071a851c9350f419be` 不変）。Python: serve **29** / online_idle **68** / pilot **49** / distill **76** / bench **9** の OK、4 席・`--rank 4`・`--distill-code-tokens`・`--eval-set`・`--boot` の `--dry-run` は `ok: true`。保護: 凍結 3 ファイル未編集（md5 3 件一致）、`bank_split` / `l7_adopt` / `draft_vocab_en.bin` 不変、本番 `GET /health` = 200・`8002` 非 LISTEN・`Xid` 0 件、`xmoe_rw` `2e852d3` clean、原本 20 leaf は inode / size / mtime 差分 0 行、untracked は `.bak_pre_*` 6 件だけ、未 push。**未実施**は無停止 swap 後の `dec_fired > 0` 実測（エンジン起動禁止・GPU 不使用） |
| v2.12 | 2026-12-29 | **Step 8b-5b**（§4.14.3）。`af957dc71` の実機 1 周で prefill `fired: 240` に対し **`dec_fired: 0`**。一次真因は起動順で、`engine.cu:888` の `l2::dec::open()` が `engine.cu:1107/1141 -> prefill.cu:1348 -> l2_pf.cu:865-872`（`fold_setup`）より**先**に走るため、`l2_dec.cu:748` の `l2::pf::fold_armed()` が process の生涯 false だった（`logs/tmp/s8b12_online/strata-tp.log:121` が順序を実証）。窓の門を **3 ノブだけ**の純関数 `delta_fold.hpp dec_window_armed()` へ移して `l2_dec.cu:759` から呼ぶ形に修正（毎ラウンドの可否は従来どおり `dec_fold_wanted()` が `s.fold_on` で門）。armed 時だけ 1 行ログ。第 2 関門は事前検算で不一致なし（`fold_band_ok` は `fold_plan()` の `l2_pf.cu:1245` が毎 plan 両 card 分を切り、巻戻しは幾何を消さない。`b.ncols` = FF slice 320 = `down_e.n_in`、`b.rows_out` = 2560 = `down_e.n_out`）。**Gate A** = 52 本中 51 pass・診断 0 行・`delta_fold_parity_test` **495 check / 0 fail**（実機起動順の arm 表 6 通りと FF640/2 席 320 の機体形状を新設）・ASan/UBSan **0 行**。**Gate B** = 警告 0 行（nvcc `#177-D` は未変更 `prefill.cu` の既存）・**cuobjdump 差分 0 行・シンボル 3,542 不変**・sm_75 34 / sm_120 35 / sm_120a 1・**新 stage `04112f5a212f74a7dae866b0fb50257a`**（出荷 `443db653…` 不変）。Python: serve 29 / online_idle 68 / pilot 49 / distill 76 / bench_online 9 の OK、`--boot --dry-run` は `ok: true`。保護: 凍結 3 ファイル未編集、`bank_split` / `l7_adopt` / `draft_vocab_en.bin` 不変、本番 `GET /health` = 200、`xmoe_rw` `2e852d3` clean、原本 20 leaf 差分 0 行、untracked は `.bak_pre_*` 6 件だけ、未 push。**未実施**は `dec_fired > 0` の実測 （エンジン起動禁止） |
| v2.13 | 2026-12-29 | **Step 8b-6 / フェーズ B**（§4.15・§4.16）。**`engine/` 0 行・ビルド 0**で stage `04112f5a212f74a7dae866b0fb50257a` を維持。まず §4.15 に decode 実発火 2 周を固定（s8b14: prefill `fired 240` / **decode `dec_fired 5,844`（rows 11,688）**・MSE -49.01%・巻戻し 5.0 ms、s8b15_hot6 6 席散在: prefill `fired 720` / **decode `dec_fired 18,332`**・MSE 除去 -42.54%〜-19.86%・巻戻し 1.0 ms、両周 `restarts 0`）。**ギャップ 2 件の根治**: (1) `FNX_PF_DELTA_FOLD_MIB` を **rank 項数から自動決定**（`l8b2_pilot.py:694-760` の `fold_mib_choice` ほか。束ねは rank、散在 M 席は M 項。`fold_setup()` がノブを二分し 1 項 18.75 MiB なので 128=3 項・256=6 項。**4 項以上で自動 256**、operator の export（整数 0..256）は項数より優先、非法値は `env_rejected`）→ 6 席散在の dry-run で **`fold_mib: 256`**。(2) **512 トークン打ち切り**（`resp_before` 4/12・`resp_eval_before` 3/12・`resp_eval_after` 4/12 が `finish_reason=length`）→ online 2 set の **全 24 問 `max_tokens` 512→1024**、`--coding-max-tokens`（既定 0・複製を作って引上げ、shipped set は非編集）。**採用（Promote）対応**: `--keep-on-pass` / `--promote-dir` / `--rollback-ledger` / `--min-gain` と `run.json` の `decision`（confirm 非劣化 + experience/held-out とも非退行 + どちらかが `--min-gain` 超え上升）。**新規 `tools/l8b2_idle_loop.py`**（常駐アイドル自動蒸留）: アイドル 6 扉（health / `L2FOLD armed` / `L8TAP armed` / 5070 空き `>= --free-mib-floor` / クールダウン / `activity.in_flight`）、`flock` 二重起動拒否、`state.json` 原子書き込み、`adopted/gen_NNNN` 隔離と **active 世代を消さない** prune、指数バックオフと サーキットブレーカー、`SIGTERM` で直前台帳へ無停止復帰、`--once` / 常駐 / `--dry-run`（HTTP・GPU 0 回）/ `--status` / `--rollback-to`。**検証**: 新規 `test_l8b2_idle_loop` **24 OK**＋ serve 29 / online_idle 68 / pilot 49 / distill 76 / bench_online 9 の全 OK（完全直列・`CUDA_VISIBLE_DEVICES=""`）、`l8b2_online_idle.py` の 6 席 dry-run は `ok: true` / `fold_mib 256`、`l8b2_idle_loop.py --dry-run` は `ok: true` / `network_calls 0`。保護: **凍結 3 ファイル未編集**、出荷 `443db65350dbde071a851c9350f419be`・stage `04112f5a…`・`bank_split` / `l7_adopt` / `draft_vocab_en.bin` 不変、本番 `GET /health` = 200、`xmoe_rw` `2e852d3` clean、原本 20 leaf 差分 0 行、untracked は `.bak_pre_*` 6 件だけ、未 push。**未実施**はループの実機常駐（`--once` 1 サイクルも次ターン） |
| v2.14 | 2026-12-30 | **Step 8b-6b / 8b-7**（§4.17・§5.4）。**`engine/` 0 行・ビルド 0**（stage `04112f5a212f74a7dae866b0fb50257a`・`logs/tmp/s8b13_gateB.txt` 不変）で**開発フェーズを締めた**。実機 2 走: `logs/tmp/s8b16_loop_r2/`（`af271a1ea`：`took_s 482.2` / `restarts 0` / `fold_mib 256` / apply `noted=6 took_ms=400.0` → **prefill `fired 536` / decode `dec_fired 15,670`**・MSE -20.16〜-43.87%・`card_delta 513 MiB`・**`decision: promote`**（`held_out 0.583333 -> 0.666667`・`gain 0.083334`）、ただし採用保存の `tools/l8b2_online_idle.py` が `import io` 無しで `io.open` を読み `NameError` → `649615853` で素の `with open`（`:1716`）と **promote 失敗時の fail-closed 無停止 rollback**（`:1416-1425` / `:1431-1443`、`tools/l8b2_idle_loop.py:565` / `:645`）へ根治）と `logs/tmp/s8b18_loop/`（`649615853`：アイドル 6 扉 green（`free_mib 1707` / floor 1536）・apply `took_ms=393.0` → **`arena_seats=3` / prefill `fired 732` / decode `dec_fired 24,350`**・MSE -17.41〜-44.05%・held-out 劣化（`anagram-biggest-group`）を検知して **`rollback took_ms=1.0` の無停止復帰**・巻戻し後 `held_out_rolled_back 0.666667`・`streak_errors 0` / `adopted_files(0)=[]`）。**`8010` 2 ルート運用のスクリプト新設**: `scripts/deploy_prod_8010_grow.sh`（MD5 検証の実体コピー・`engine/strata-split-2` symlink・`live/{tap,base,adopted}` と空台帳・既存 `state.json` / `adopted` 温存・**本番 home 非接触 assert**・`--dry-run`）と `scripts/prod_8010_ctl.sh`（`status` / `start [zeroboot-grow|classic] [--no-loop]` / `stop` / `switch` / `rollback-delta` / `loop start|stop|status|once`、ルートは `prod_8010.route` に保存、採用世代の `FNX_PF_DELTA_FOLD_SRC` 自動引継ぎ、**grow 失敗時は既定で classic へ自動フォールバック**、`pkill` 不使用・PGID とポート所有者だけ、`CUDA_LAUNCH_BLOCKING` は除去、ループへ `--boot` を付けない、既定 `--min-gain 0.08`／`--poll-s 60`／`--base-cooldown-s 1800`）。**事前監査（読み取りのみ・行番号付き）**: §5.4.1 はゼロブート × 差分成長 × 本番 conf の**競合 0 件**（`engine.cu:1223-1226` / `:1238-1241` が `L2_DROP_HOST=2` / `MLOCK_AFTER_DROP=1` を呼ばない、`delta_fold.hpp:125-139` の 0..256 clamp、`engine.cu:2358-2365` の reload ドア、`l2_dec.cu:752-759`、`l8_tap.cpp:165-190`、conf に grow ノブのキー無し、`DYN_DRAFT_META` は読み取りだけ）。`FNX_PF_STAGE_MIB` はラッパ既定 384 のまま（`run_strata_tp.sh:321` / `:681`、`prefill.cu:1320-1329`。Gate C `run/20261228-012514/s8aoff` の `run.json:57`・`:84` と `strata-tp.log:106-107`・`:131-132` が同一値の実証。`--pf-stage-mib 0` はゼロブートで `prefill.cu:1414-1417` の Refused）。§5.4.2 は明示 `--base-url http://127.0.0.1:8010` を妨げるバグ **0 件**（stage MD5 網は `--boot` のみ／`ship_md5` note は dry-run のみ／tap 窓はサーバの `out=`／`L8B2_OUT` と `--out-dir` の一致は ctl が担保）。**検証**: 新規 `test_prod_8010_routes` **21 OK**・`test_l8b2_idle_loop` **27 OK**・`test_l8b2_online_idle` **72 OK**・`test_l8b2_pilot` **49 OK**（§5.4.3 で死んでいた 40 本を復旧）・`test_l8b2_distill` **76 OK**（同 28 本を復旧）・`test_l8_bench_online` **9 OK**・serve `test_l2_fold_hot_reload` **29 OK** の **合計 283 OK**（完全直列・`CUDA_VISIBLE_DEVICES=""`）。**テストランナー自体のバグ 2 件も同時根治**（`tools/test_l8b2_pilot.py:152` と `tools/test_l8b2_distill.py:959` の途中 `__main__` が 40 本 / 28 本を 1 度も実行せず `Ran 9` / `Ran 48` になっていた。末尾へ 1 本だけ残して復旧／§5.4.3）、6 席 `--boot --dry-run` は `ok: true` / `problems []` / `fold_mib: 256`、`l8b2_idle_loop.py --dry-run` は `ok: true` / `network_calls 0` / `card_calls 0`、`tools/check --only docs` / `check_links.py --anchors` / `pages_build` + `pages_verify` **PASS**。**本番完全非接触**: `strata-tp/` へ 1 バイトも書かなかった（`Strata-grow` 配置と切替実走は次ターン）、出荷 `443db65350dbde071a851c9350f419be`・`bank_split` / `l7_adopt` / `draft_vocab_en.bin` 不変、本番 `GET /health` = 200、`xmoe_rw` `2e852d3` clean、原本 20 leaf 差分 0 行、untracked は `.bak_pre_*` 6 件だけ、未 push。**未実施**は `adopted/gen_0001` の実生成、ゼロブート × 差分成長の同時実機走、`8010` への明示接続 1 サイクル（§9.2 の 12） |
| v2.15 | 2026-12-30 | **Step 8b-7 の締め / `start` が已在る `8010` を自分の成功に数えない**（§5.4）。**`engine/` 0 行・ビルド 0**（stage `04112f5a212f74a7dae866b0fb50257a`・`logs/tmp/s8b13_gateB.txt` 不変）。`scripts/prod_8010_ctl.sh:349-357` にポート所有ガードを追加 ―― `start` は `ss -ltnpH "sport = :<port>"` で所有者 PID を名指しして **rc=64** で拒否する（稼働中の classic が `/health=200` を返し続けるので、放っておくと route だけ `zeroboot-grow` に書き換わる fail-open。切り替えは `switch`／停止は `stop`）。`tools/test_prod_8010_routes.py` へ 2 本追加して **23 OK**（`logs/tmp/s8b19_routes.txt`）、`--dry-run` がポートを見ないことも同時に固定。**docs の行番号参照 18 本を現在の実ファイルへ同期**（配置マーカー移動のコミット `a9f3366ce` で末尾がずれていた `prod_8010_ctl.sh`（513 行）への 13 本と `deploy_prod_8010_grow.sh`（184 行）への 5 本。置換後に `sed -n '<行>p'` で各アンカーの実内容を 1 本ずつ照合した）。同一 1 周で `test_l8b2_idle_loop` **27 OK**・`test_l8b2_online_idle` **72 OK**・`test_l8b2_pilot` **49 OK**・`test_l8b2_distill` **76 OK**・`test_l8_bench_online` **9 OK**・serve `test_l2_fold_hot_reload` **29 OK**、`l8b2_online_idle.py … 6 席 --boot --dry-run` は `ok: true` / `problems []` / `fold_mib: 256`、`l8b2_idle_loop.py --dry-run` は `ok: true` / `network_calls 0` / `card_calls 0`、`tools/check --only docs` / `check_links.py --anchors` / `pages_build` + `pages_verify` **PASS**。**本番完全非接触は継続**（`strata-tp/` へ 0 バイト・`Strata-grow` / `grow_state_8010` / `prod_8010.route` は未作成、`GET /health`=200・稼働 pid 3182932 のまま、本番バイナリ `7eb606540e4b51cf0e62c7dc9229582f` と conf `a49afcbd69e832ba229fd354368cac7e` 不変）、出荷 `443db65350dbde071a851c9350f419be`・`bank_split` / `l7_adopt` / `draft_vocab_en.bin` 不変、凍結 3 ファイル未編集、原本 20 leaf 差分 0 行、untracked は `.bak_pre_*` 6 件だけ、未 push。**未実施**は `Strata-grow` の実配置と `switch` 実走（次ターン）、`adopted/gen_0001` の実生成、ゼロブート × 差分成長の同時実機走（§9.2 の 12） |
| v2.16 | 2026-12-30 | **Step 8z（§5.5・PR #25 / `feat/step8-zb-perf-fix`）**。本番 `zeroboot-grow` の **30〜50 tok/s への後退と定常 I/O** を根治：① `FNX_ZB_SWAP_FLOOR_MIB` を `VmSwap` **増分判定**へ（`zero_boot.hpp:478-530`、明示数値で従来の絶対レベル・`-1` で SWAP 節無効）、ROOM 床 `FNX_ZB_DRAIN_FLOOR_MIB` 4,096 MiB は維持、② ゼロブートの `l2: dyn` に**原本ファイルからの昇格**（`FNX_L2_DYN_FILE` 既定 1 / `FNX_L2_DYN_FILE_N` 既定 16・victim は clean drop）、③ **L1 既載行の重複昇格**を `relay::held_by_a_first_tier_seat`（`l2_relay_undo.hpp:145-147`）で除外（`classic` は `ec_slot0` のまま不変）、④ 成長ループが `GET /metrics` の **`live.state` / `live.queued`** を読み、**10 分連続無操作**（`--idle-settle-s 600`）と **`--max-cycle-s 1800` の窓境界中断**でスロットを返す。grow 既定 3 ノブ（`ZB_HYDRATE_ROWS=1024` / `L3_CAP_MIB=8192` / `L2_DYN_FILE_N=64`）と期待 stage MD5 **`5eeee89ebaa46d46dc92db01224f4a9b`** への同期。**実測**：返却 4,912.0 → **32.0 GiB**、`loaded in` **48.6 s**、短文 Prefill **2.16〜2.22 s**、Decode **27.32 ms/round**（`classic` 26.25 ms＝約 4% 差）、`held by a first-tier slot for good` **9,306**、`swap: 64 pairs ... in 7.5 ms`、`Mem 27Gi available` / 5070 空き 1,687 MiB。Gate A 51/52 pass・ASan/UBSan 0 行、Gate B `cuobjdump -arch sm_75` **差分 0 行・シンボル 3,542 個不変**。本番 read-only 実測 （route `zeroboot-grow` / `health 200` / ループ常駐・`live.state` 網が実発火 / `promotes: 0` / `adopted/` 空 / 手動 roll-back **3.0 ms**）を §5.5.5 に記録。**出荷 `443db65350dbde071a851c9350f419be` 不変・本番は読み取りのみ**・凍結 3 ファイル未編集・未 push |
