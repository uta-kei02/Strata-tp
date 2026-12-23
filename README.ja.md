# Strata-TP

**Transformer Parallel & Read-Write (RW) エンジン — 推論と並走して新しいエキスパートを蒸留・進化させるローカル AI エンジン**

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-green" alt="MIT license"></a>
  <img src="https://img.shields.io/badge/platform-Linux%20%C2%B7%20NVIDIA%20CUDA-76B9A4" alt="Linux with NVIDIA CUDA">
  <img src="https://img.shields.io/badge/engine-strata--split--2%20%C2%B7%20sm__75%20%C2%B7%20sm__120-0769AD" alt="engine target">
  <img src="https://img.shields.io/badge/xmoe__rw-bundled%20(git%20subtree)-6F42C1" alt="xmoe_rw bundled">
  <a href="https://github.com/uta-kei02/Strata-tp"><img src="https://img.shields.io/badge/repo-uta--kei02%2FStrata--tp-181717" alt="uta-kei02/Strata-tp"></a>
</p>

<p align="center"><a href="README.md"><b>English</b></a> | <b>日本語</b></p>

<p align="center"><sub>追加機能はすべて既定で <b>OFF</b> になっています。明示的に有効化しない限り、標準構成と同じ挙動で動作します。<br>
<code>strata-tp.conf</code> を削除するだけで簡単に元へ戻せます。</sub></p>

Strata-TP はもともと、**世代の異なる複数の GPU で 1 つのモデルを動かすテンソル並列（Tensor Parallel）拡張**として始まりました。
現在はその枠を超え、**異種 GPU による非対称 3 階層実行（L1 / L2 / L3）**と、**推論と並走するライブ Read-Write 蒸留ループ（同梱の `xmoe_rw`）**を 1 つに統合した **Transformer Parallel & Read-Write エンジン**へ進化しています。

補助 GPU（L2）は単なる受け身のキャッシュではなく、ミリ秒単位で貸し借りできる**書き換え可能な演算・学習作業台**として機能します。母艦モデルの重みは Read-Only のまま安全に保護しつつ、テキスト生成の裏で別モダリティ向けの新しいエキスパートをゼロから蒸留し、最終的には教師エンコーダなし（`teacher_blend = 0.0`）のエキスパート単体で画像を生成します。

```mermaid
flowchart LR
  TOK["トークン処理<br/>Decode + Prefill"] --> L1
  subgraph L1["L1 — Dense コア / Attention / Router<br/>広帯域インターコネクト (NVLink)"]
    DENSE["Dense 重み・テンソル並列"]
  end
  subgraph L2["L2 — 異種世代 PCIe GPU（エキスパート専用）"]
    EXP["常駐エキスパート枠<br/>2Q スワップ・オンデマンド補充"]
    RWG["xmoe_rw 蒸留・学習領域<br/>RW ワークスペース"]
  end
  subgraph L3["L3 — Host RAM + NVMe ストレージ"]
    PIN["ピン留め Host 領域<br/>ロード後に重複分を解放"]
    DISK["モデル実体（必要分のみ読込）"]
  end
  DENSE -- route --> EXP
  EXP <-. "2Q: commit 0.28 ms, bad = 0" .-> PIN
  PIN --> DISK
  TOK -. "tap: h_pre / h_post" .-> RWG
  RWG <-. "L2 demote / promote(mode=empty)" .-> EXP
```

## なぜ Strata-TP なのか — 一般的な Read-Only 階層オフロードとの違い

従来の Read-Only な 3 階層オフロードエンジン（GPU / RAM / SSD）が解決するのは「VRAM に収まらない静的モデルをどう動かすか」の 1 点だけです。Strata-TP はそれに加え、**推論しながら能力を育て、別モダリティへ接続する**仕組みをエンジン本体に組み込んでいます。

| 比較項目 | 一般的な Read-Only 階層オフロード | **Strata-TP** |
|---|---|---|
| 重みと階層の扱い | 階層間で静的にミラー配置（内容は不変） | **役割の異なる L1 / L2 / L3** に分離し、RW 領域は推論と並走して更新可能 |
| 補助 GPU（L2）の役割 | 待機、またはコールドエキスパートの実行のみ | エキスパート実行に加え、**ミリ秒単位で**蒸留・描画用ワークスペースとして貸出 |
| 導入後の学習・進化 | 不可（配布時の重みで固定） | **テキスト生成（Decode）と並走して**新規エキスパートをライブ蒸留 |
| 画像生成の条件付け | 別系統の固定 Text-to-Image エンコーダ | 育てたエキスパート単体（`teacher_blend = 0.0`・CLIP 非ロード） |

### 1. 異種 Transformer 並列（L1 / L2 / L3）

すべての GPU に均等な処理を配るのではなく、各ハードウェアの特性に合わせて役割を最適化します。

- **L1（常駐コア・テンソル並列）:** Dense 重み・Attention・Router を担当。同世代 GPU を NVLink や RCCL（または GPU を無駄にスピンさせない `futex` 待機併用の CPU 混成）で束ねます。
- **L2（異種 GPU キャッシュ＆作業台）:** 別世代の PCIe GPU をエキスパート専用階層として切り離します。Decode 用アリーナ、各世代アーキテクチャに最適化した Prefill 加算パス（`sm_120` では `HMMA.16816.F32` を使用）、2Q スワップキュー、そして後述のライブ蒸留用ワークスペースを兼ねます。
- **L3（Host RAM ＋ NVMe ストレージ）:** `FNX_L2_DROP_HOST` により、L2 へ常駐済みのエキスパートが持つページロック済み Host コピーをレイヤー単位で解放します。ピーク RAM を抑え、大規模 MoE モデルでも 64 GB のホスト RAM 環境へ収められます。

各 GPU の役割配分は機種名のハードコードではなく、**実測トポロジ**から自動決定します。各カードの PCIe 実効上限（上位ブリッジを含めた `gen.max` × `width.max`）と VRAM 帯域（`cuDeviceGetAttribute`、VRAM 消費ゼロ）を 5 軸ソルバーで評価するため、同一スクリプトのまま 2 枚 TP 構成にも 3 枚（L1＋L2 ブースター）構成にも対応できます。`install.sh --check` を実行すれば、ファイルを一切書き換えずに自動設計の結果だけを確認できます。

### 2. ライブ Read-Write 蒸留（`xmoe_rw` 内蔵）

Strata-TP の中核となる RW（読み書き）機能です。画像生成リクエストを外部の固定エンコーダへ丸投げするのではなく、**LLM の推論中に発生する隠れ状態を使って専用エキスパートをその場で育てます**。

- **隠れ状態タップ＆ウォームスタート:** 対象ターンごとに `h_pre`（プロンプト側の隠れ状態）、`h_post`（生成側の隠れ状態）、発火済みエキスパート一覧を軽量に記録します。頻度上位のエキスパート（最大 16 件の `warm_experts`）を引き継ぐことで、ゼロからの冷間開始を避けて高速に立ち上げられます。
- **無停止の L2 貸し借り（`L2 demote` / `promote(mode="empty")`）:** テキスト生成を止めないまま補助 GPU の L2 バンクを一時退避（`L2 demote`）して SDXL 条件翻訳の蒸留（Stage A-1）と描画を実行し、終了後は古い重みを戻さず空枠で返却（`promote(mode="empty")`）して 2Q スワップで自然に再充填します。再描画は必ず L2 退避区間内で実行し、VRAM 競合による OOM を防ぎます。
- **品質ゲートと発散ロールバック:** 母艦重みは Read-Only で保護し、育てたエキスパートはフォークプールで個別管理します。単なる過学習ではなく held-out 評価（`delta_cos` 等）と発散検知時の最良チェックポイント復元によって品質を担保します。
- **エキスパート単体出力（`teacher_blend = 0.0`）:** 十分に育った段階では教師 CLIP をロードせず、蒸留済みエキスパート単体で SDXL の条件ベクトルを生成します。

### 3. Progressive Re-render — 段階再描画による進化タイムラプス（既定 OFF）

`progressive_rerender` を有効にすると、長文（章立て）の執筆と並行してエキスパートが育っていく過程を、挿絵の変化としてそのまま可視化できます。

- **章ごとの非破壊リビジョン出力:** 各章の完了時点でエキスパート単体（`teacher_blend = 0.0`）による挿絵を出力し、学習が進んだ最新重みで過去章もまとめて再描画します（1 章後に `rev1`、2 章後に `rev2`、3 章後に `rev3`、4 章後に `rev4`）。
- **最終章後の継続蒸留:** 全章の執筆が終わったあとも、4 つのコサイン指標が目標値に達するまで（または時間・ステップ上限まで）継続蒸留し、全章を `final` として仕上げます。
- **単一フォーク・スロット固定:** 物語の最初から最後まで同じフォークとエキスパート枠を固定して引き継ぐため、章をまたいで学習成果がリセットされません。
- **元画像の保護と柔軟な切替:** 初期出力は上書きされず、4 章構成の完走時には計 18 枚（原画 4 枚＋リビジョン 14 枚）が保存されます。WebUI のトグル（10 言語対応）、設定ファイル、リクエストパラメータ、環境変数のいずれからでも切り替え可能です。

### 4. 全エキスパートを 1 つの目録で（既定 OFF・本機実測済み）

これまでエンジンはエキスパートへ 2 つの別の問いを投げていました。*常駐しているか*、そして *原本 GGUF のどこを切り出すか*。`FNX_L4_CATALOG` の内側ではそれを 1 つにまとめられます。**`tier_catalog` マニフェスト**は各行の寝床（NVMe の **128 MiB `.bank128` バンク** = L4、プラッター = L5、または原本ファイル）を宣言し、1 枚の表が 48 層母艦モデルの **24,576 行**を起動時に解像します。表がバンクで答えた行は strided walk の代わりに **`pread` 1 発**で読まれ、`route_allows()` は hot route（Decode または Prefill batch）がプラッターへ手を伸ばすことを fail-closed で拒否します。

- **バンク契約**（`engine/src/split/src/bank128.hpp`）: 128 MiB は不変、全バンクが CRC-64/XZ の検査値を運び、`.idx` が中身の名前（`GGUF_ROW`、または 3 つの delta タグのいずれか）を記録します。サイズ・dtype・quant・`crc`・幾何の不一致は劣化ではなく原本 GGUF へのフォールバックとして現れ、拒否として計上されます。
- **差分銀行を目録の第一級エントリへ**（`FNX_DELTA_FROM_CATALOG`）: `LOWRANK_DELTA` / `ACTIVE_CHAN_DELTA` / `BITPLANE_SLICE` は自己完結の独立 asset に住み、同じマニフェストへ第一級エントリとして登録されます。そのため 1 つの `global_row` の上で差分と行全体のバンクが互いに所有権を争わずに共存できます。bit-plane asset は後方互換の `.idx` 拡張（`delta.scale` / `delta.unit`、`bank128.hpp:748-914`）で自分の単位を持ち込み、メタ情報が欠落・非有限なら丸行へフォールバックします。
- **今日バンクを読んでいる経路:** L2 アリーナが席を明け渡して取り戻すとき（`FNX_L4_BANK_FILL`）、ゼロブートの Prefill stream slot（`FNX_ZERO_BOOT=1` + `FNX_L4_PF_BANK`）、卒業を書き込む席（`FNX_L2_NATURALIZE` / `FNX_L2_NAT_DELTA`）、プロンプト 1 pass が基底＋差分として流す行（`FNX_PF_DELTA_FOLD` / `FNX_PF_DELTA_SWAP`）。
- **これらの Step が従った規律:** OFF は出荷時挙動と 1 バイトも違わないこと（確保 0・`stat` 0・印字 0）、新規 pinned 領域 0、mlock 増 0、新規 CUDA stream / event 0、CUDA Graph 非接触。そして実際にバンクが名前を挙げるまで `/v1/l2/status` は従来どおりのキー集合を保ちます。

## 統合モノレポ構成（1 リポジトリ・4 レイヤー）

```text
Strata-tp/
  engine/          C++ / CUDA — 非対称 3 階層エンジン（L1 TP / L2 Tier / L3 Host + NVMe）
  terminal/serve/  HTTP + SSE サーバ、L2 リース制御、WebUI（10 言語対応）
  xmoe_rw/         Read-Write 蒸留エンジン（git subtree 統合・フォークプール・段階再描画）
  scripts/tp/      汎用インストーラ、ランチャー、トポロジ自動配置ソルバー
  docs/            各種ガイド・ハードウェア資料・退避した本家 README（docs/UPSTREAM_README.md）
```

別リポジトリを個別にクローンする必要はありません。`terminal/serve/` と `xmoe_rw/` は NDJSON パイプ経由で疎結合に連携するため、サーバ本体は `torch` を直接 import せず、RW 機能を使わない環境でも余計な依存は発生しません。

## 実測ハイライト

以下はすべて開発機での実測値（リポジトリ内のベンチマーク記録およびコミットログ由来）です。構成やハードウェアによって実測値は変わります。詳細な検証ログは [`README_tp_opt.md`](README_tp_opt.md) / [`README_tp_opt.en.md`](README_tp_opt.en.md) を参照してください。

**検証環境:** カスタム RTX 2080 Ti 22 GB ×2（`sm_75`、PCIe Gen3 x4、NVLink）＋ RTX 5070 12 GB（`sm_120`）  
（L1 TP＝RTX 2080 Ti ×2、L2＝RTX 5070）

| 実測項目 | 結果 |
|---|---|
| Decode 生成速度（6 ラウンド平均） | **84.11 tok/s**（ピーク 89.5 tok/s） |
| Prefill 速度（10K トークン級・Cold） | **1,432.3 tok/s** |
| Prefill 固定オーバーヘッド（5 トークン往復） | 259.0 ms |
| 2Q エキスパートスワップ | `commit_us = 0.28 ms`、`bad = 0`、`wait_l3` 1.96–2.90 ms → **0.85–1.31 ms** |
| 動的 Draft 語彙スワップ（1 回あたり） | `gather_us = 0.43 ms`、CUDA Graph 再捕捉 0 回 |
| Host ピン留め領域の重複解放（`L2_DROP_HOST`） | 1 ランあたり **5.14–5.26 GiB** 削減 |
| アーキテクチャ別 Prefill Tier 最適化 | `tier compute` 約 1,912 ms → **279 ms** |
| ハードニング後の安定性再実測（`9a6c44e88`） | **81.28 tok/s**（推奨設定）/ `L2_2Q=1` 時 81.45 tok/s、Xid / segfault / OOM **0 / 0 / 0** |

**Read-Write 側・回帰検証（CPU 単体検証含む: `CUDA_VISIBLE_DEVICES=""`・API キーなし）**

| 検証内容 | 結果 |
|---|---|
| Xid 13 根治（両 2080 Ti の失効 UVA 参照停止、`3e77df812`） | デスクテスト 10 項目 PASS、`-Wall -Wextra` 警告 0、`healed_total = 21`、`unnameable_total = 0`、`cuobjdump -arch sm_75` **バイト完全一致**（Decode カーネルのレジスタ変動ゼロ） |
| L2 空返却モード `promote(mode="empty")`（`67115c5a2`） | `terminal/serve/test_l2_tier.py` で両返却モードを E2E 検証済み |
| 段階再描画 4 章完走検証（`83bfaeeb7`） | `frames total=18`（原画 4＋リビジョン 14）、全リビジョン単一フォーク `F00002`・`teacher_blend = 0.0`、全返却が `mode="empty"` |
| L2 退避区間内の再描画保証（`fd8c55dff`） | serve 6 モジュール **208 OK**（1 skip、69.458 s）、4 章進行に対する `demote`/`promote` 5 往復の整合確認 |
| スロット固定・リターゲット耐性（`2e852d341`） | `xmoe_rw` 17 モジュール **264 OK**（213.242 s） |

## opt-in 階層制御 - 実装済み・実機検証済み・それでも既定 OFF

この節の 3 層は意図的に分けてあります。**(1)** 何も設定しなければエンジンは従来どおり動き、以下の全変数が OFF のため `/v1/l2/status` 契約・カーネル構成・出荷バイナリは無変更です。**(2)** opt-in の階層パスが何をするかは本機で実測し、[`docs/step0_to_step4_commit_report.md`](docs/step0_to_step4_commit_report.md) に記録しました。**(3)** 構想だけのものは *Planned / Roadmap* 配下に置き、実装していません。
以下の `logs/tmp/...` は本リポジトリの外側へ置いた検証ランの名前です。そこに載った数値はすべて上のレポート本文へ転記してあります。

| ノブ | 既定値 | ON にする内容 |
|---|---|---|
| `FNX_LOAD_TRACE` | OFF | 起動ものさし: `fnx: loadtrace: <phase> <ms> ms (cumulative <ms> ms)`、17 地点 |
| `FNX_ZERO_BOOT` | OFF | エキスパート席を空にして起動し、本体は最初に要求された時点でファイルから届く |
| `FNX_L4_CATALOG` | 未設定 | 起動時に `tier_catalog` マニフェストを読む: 24,576 行の解像表、L5（hdd）は両 hot route で拒否 |
| `FNX_L4_BANK_FILL` | OFF | L2 アリーナが解像済み行を `.bank128` から読む - `pread` 1 発、mutex の外で実行 |
| `FNX_L4_PF_BANK` | OFF | Prefill pass の stream slot が母艦 GGUF の代わりに `.bank128` から読む |
| `FNX_DELTA_FROM_CATALOG` | OFF | 差分銀行（3 タグ）が帰化と Prefill fold を手書き台帳ではなくマニフェストから解像する |
| `FNX_L2_NATURALIZE`, `FNX_L2_NAT_DELTA` | OFF | 卒業が L1 席へ書き込まれ、卒業済み行は基底＋差分で再構成されうる |
| `FNX_PF_DELTA_FOLD`, `FNX_PF_DELTA_SWAP` | OFF | streamed 行が基底＋差分で運ばれ、答えが書かれる場所で自身を加算する |

いずれも単一の変数です。`0`・ゴミ値・未設定のいずれでも従来の挙動が残ります。階層パスは pinned RAM を確保せず、mlock を増やさず、CUDA stream / event を開かず、CUDA Graph を書き換えません。

| Gate | 実測した内容 |
|---|---|
| Gate A（デスク検証、`CUDA_VISIBLE_DEVICES=""`） | C++ テストバイナリ 45 本中 **44 pass**（`card_check_test` のみカード要りの既知 fail）、`build_diag_total=0`。python 9 スイート 302 tests rc=0。Gate C ランナー自身の `mock/mock_check.sh` も **261** 判定で一致 |
| Gate B（出荷バイナリ非接触） | 増分 `build_sm75` が rc=0・**警告 0**。`cuobjdump --dump-resource-usage -arch sm_75` は **3,542 シンボルすべて差分 0 行**。ELF は `sm_75 34 / sm_120 35 / sm_120a 1`。差分 kernel は `k_delta_apply` / `k_delta_apply_chan` / `k_delta_apply_plane` のみ |
| Gate C（実機、`logs/tmp/gatec_step1/run/20261223-210851`） | **PASS 107 / WARN 16 / FAIL 0**、`Xid 0`、バンク **48/48 active**、本番 `8010 /health=200`、出荷バイナリ `7eb606540e4b51cf0e62c7dc9229582f` 無傷 |

| 実測値（opt-in） | 結果 |
|---|---|
| `.bank128` が答えたアリーナ行 | 2 枚 `promote` 中央値 **724.6 ms → 672.3 ms**。全 47 枚の手動復元は OFF 14,775.1 ms / ON 16,840.0 ms で、うち **1,799 ms** はエンジン自身が印字したバンク作業 |
| `.bank128` が答えた Prefill stream slot（`FNX_ZERO_BOOT=1`） | **11 枚のバンクファイルから 1,015 行 / 2,030 slice / 2,577.15 MiB**、硬い拒否 0、`rows + GGUF == streamed` 完全一致、`VmSwap` **5,385,968 kB → 2,436,008 kB**。ただし充填ループが単一スレッドのため 1,794 tok プロンプトは **+9,962.7 ms**（WARN） |
| マニフェストから読んだ差分銀行 | 手書き台帳と **18 字段**一致、帰化 `held / already / no_room / refused = 15 / 33 / 0 / 0`、定常 pass の往復量は **21,188 MiB**（plain 経路は 21,242 MiB）、プラッター上の delta 12 行は両 hot route で拒否 |
| mutex の外へ移したバンク読込 | 実在の 11 バンを対象にしたデスクベンチ: 8 スレッドで **mutex あり 415 MiB/s / なし 2,643 MiB/s**、cold は 1 スレッド 202.7 MiB/s / 4 スレッド 373.8 MiB/s（`logs/tmp/s4j_io_bench.txt`） |
| `FNX_ZERO_BOOT=1` での起動 | 本機で **27.5 s** 起動完了（全エキスパート積載に対して）。代償は、対応バンクが揃うまで発火済みエキスパートごとにファイルを読む cold decode 経路 |

## クイックスタート（1 クローン完結）

```bash
git clone [https://github.com/uta-kei02/Strata-tp.git](https://github.com/uta-kei02/Strata-tp.git) && cd Strata-tp
./scripts/tp/install.sh     # ハードウェア診断 → strata-tp.conf 生成 → エンジンビルド → venv 構築
nano strata-tp.conf         # MODEL / MTP / TOKENIZER / PACK のパスを設定
./scripts/tp/run.sh         # 事前チェック → メモリ保護設定 → サーバ起動
```

ビルド前に配置案だけ確認したい場合は `./scripts/tp/install.sh --check` を実行してください（ディスク変更なしで各 GPU の役割とメモリ予算を表示します）。また `./scripts/tp/run.sh --dry-run` でサーバへ渡される実際の設定を確認できます。

### Read-Write 蒸留・段階再描画を有効化する

設定ファイル・環境変数・リクエスト内 `image_options` のいずれでも同じ設定を指定できます。**明示的に指定しない限りすべて既定 OFF です。**

```jsonc
// run config の "images" セクション
{
  "xmoe_rw_dir": "auto",                // 同梱の ./xmoe_rw を自動解決（任意の絶対パスも指定可）
  "runner": "xmoe_rw_jit",              // run config では "runner"、API リクエストでは "backend"
  "xmoe_rw_use_default_encoder": false, // 教師エンコーダではなく育てたエキスパートを使用
  "xmoe_rw_progressive_rerender": true  // 段階再描画タイムラプスを有効化（既定 false）
}
```

環境変数で指定する場合:

```bash
export XMOE_RW_DIR=auto                        # リポジトリ同梱の ./xmoe_rw を自動解決
export XMOE_RW_USE_DEFAULT_ENCODER=0
export XMOE_RW_PROGRESSIVE_RERENDER=1          # 必要に応じて XMOE_RW_POST_CHAPTER_CONTINUE=1
```

WebUI から切り替える場合は、画像設定パネル内の **progressive re-render** トグルを ON にしてください（設定はブラウザに保存され、各リビジョンは元画像を消さず下に追加表示されます）。

| 設定キー（config `xmoe_rw_*` / env `XMOE_RW_*`） | 既定値 | 役割 |
|---|---|---|
| `progressive_rerender` | `false` | 執筆と並行して連続蒸留し、過去章を非破壊で再描画する |
| `post_chapter_continue` | 段階再描画 ON 時は `true` | 最終章完了あとも継続蒸留を行う |
| `final_target_score` | `0.90` | 最終出力（`final`）前に到達目標とする 4 種のコサイン類似度 |
| `post_chapter_budget_s` | `180.0` | 最終章後の継続蒸留における最大実行時間（秒） |
| `post_chapter_max_steps` | `800` | 最終章後の継続蒸留における最大ステップ数 |
| `post_chapter_rel_mse_ceiling` | `0.25` | 目標達成時に同時に満たすべき相対条件誤差の上限 |

主なワーカーコマンドとして、記憶済みシーンを最新重みで再描画する `rerender_chapters` と、蓄積シーンで追加学習してから再描画する `post_chapter_evolve` を備えています。

## ロードマップ（Planned / Roadmap）

以下は構想・設計中の項目です。実装済みと誤解されないよう、各項目の中でスイッチの内側にある部分と未実装の部分を分けて明示します。

- **育てたエキスパートをデータとして出荷する（一部はスイッチ内で稼働中、残りは未実装）:** 卒業したエキスパートを L1 席へ書き込む仕組み（`FNX_L2_NATURALIZE`）と、行を再量子化済みの本体の代わりに基底＋差分で運ぶ仕組み（`FNX_PF_DELTA_FOLD` / `FNX_DELTA_FROM_CATALOG`）は既に opt-in で動いています。**未実装**は、使用済みのエキスパートを別推論時やアイドル時間に INT4 / INT8 量子化＋LoRA 化して NVMe ウェアハウスへ `.bank128` として保管する仕組みと、起動中のエンジンが稼働中に見つかったマニフェスト項目を動的に編入する仕組みです。それまでは量子化席は従来どおり昇格時に書かれ、帰化と fold が読む台帳は起動時に選んだファイルです。
- **母艦 MoE の自己解体による高速起動（ゼロブートは実装済み、解体は未実装）:** `FNX_ZERO_BOOT` は本機で **27.5 s** の起動完了を実測済みで、全エキスパート席が空のまま、要求された行を L4 バンクまたは原本 GGUF から発火駆動で呼び込みます（プラッター = L5 は両 hot route で拒否）。**未実装**は、母艦を 1 エキスパート単位で退役させる運用、発火が集中した時点で動的しきい値 3 をトリガーにクラスタ一括リードへ切り替える制御、発火状況に駆動された L5 (HDD) から L4 (SSD) への自動ステージング、そしてサービング中のカタログ・ホットリロードです。
- **Dense 画像生成コアの段階的取り込み（未着手）:** SDXL 級 UNet などの Dense 画像コアを段階的に量子化・部分 MoE 化し、単一エンジン内へネイティブ統合。

## ドキュメント一覧

| 内容 | リンク |
|---|---|
| 異種並列・L2 Tier・環境変数・ベンチマーク履歴 | [`README_tp_opt.md`](README_tp_opt.md) / [`README_tp_opt.en.md`](README_tp_opt.en.md) |
| `xmoe_rw` Read-Write 蒸留サブシステム詳細 | [`xmoe_rw/README.md`](xmoe_rw/README.md)、[`xmoe_rw/docs/`](xmoe_rw/docs) |
| Step 0 - 4e コミット別開発レポート（何を載せ、何を測ったか） | [`docs/step0_to_step4_commit_report.md`](docs/step0_to_step4_commit_report.md) |
| 階層設計書 - 統一バンク / 差分銀行 / カタログ | [`docs/step1_unified_128m_bank_design.md`](docs/step1_unified_128m_bank_design.md)、[`docs/step2_delta_naturalize_design.md`](docs/step2_delta_naturalize_design.md)、[`docs/step3_delta_fold_design.md`](docs/step3_delta_fold_design.md)、[`docs/step4_unified_bank_catalog_design.md`](docs/step4_unified_bank_catalog_design.md) |
| ベースエンジン（モデル・ハードウェア・基本ガイド） | [`docs/`](docs)、[`docs/MODELS.md`](docs/MODELS.md) |
| 退避した本家 Strata の元 README | [`docs/UPSTREAM_README.md`](docs/UPSTREAM_README.md) |
| 技術リファレンス（エージェント・開発者向け） | [`AGENTS.md`](AGENTS.md) |

## クレジット & ライセンス

Strata-TP は **[Niko1221/Strata](https://github.com/Niko1221/Strata)** をベースとしたフォークです。再実装ではなく upstream の履歴を維持したまま拡張を積み上げており、土台となる優れた推論エンジンを開発・公開している本家作者およびコミュニティに深く感謝します。本家 Strata の元 README は [`docs/UPSTREAM_README.md`](docs/UPSTREAM_README.md) に、本家のスポンサー・サポーター案内は [SUPPORTERS.md](SUPPORTERS.md) にそのまま保存しています。

本フォークの拡張実装・検証スクリプト・ドキュメントは、実機検証を重ねながら AI との協働開発によって構築されています。

ライセンス: [MIT License](LICENSE)
