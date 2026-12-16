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

以下は現在構想・設計中の項目です（未実装）。

- **蒸留済みオリジナルエキスパートの永続化と階層移動:** 育てたエキスパートを INT4 / INT8 量子化し、単一 NVMe ストレージへ分散保存。L1〜L3 間を自由に昇降させ、ゼロからの再学習ではなく必要時のみ再蒸留できる仕組みを構築。
- **母艦 MoE の自己解体による高速起動:** 基本は 1 エキスパート単位でオンデマンド読み込みを行い、アクセスが集中した動的しきい値 3 のタイミングでクラスタ一括リードへ切り替えることで、起動時の読み込みと初期 RAM を最小化。
- **Dense 画像生成コアの段階的取り込み:** SDXL 級 UNet などの Dense 画像コアを段階的に量子化・部分 MoE 化し、単一エンジン内へネイティブ統合。

## ドキュメント一覧

| 内容 | リンク |
|---|---|
| 異種並列・L2 Tier・環境変数・ベンチマーク履歴 | [`README_tp_opt.md`](README_tp_opt.md) / [`README_tp_opt.en.md`](README_tp_opt.en.md) |
| `xmoe_rw` Read-Write 蒸留サブシステム詳細 | [`xmoe_rw/README.md`](xmoe_rw/README.md)、[`xmoe_rw/docs/`](xmoe_rw/docs) |
| ベースエンジン（モデル・ハードウェア・基本ガイド） | [`docs/`](docs)、[`docs/MODELS.md`](docs/MODELS.md) |
| 退避した本家 Strata の元 README | [`docs/UPSTREAM_README.md`](docs/UPSTREAM_README.md) |
| 技術リファレンス（エージェント・開発者向け） | [`AGENTS.md`](AGENTS.md) |

## クレジット & ライセンス

Strata-TP は **[Niko1221/Strata](https://github.com/Niko1221/Strata)** をベースとしたフォークです。再実装ではなく upstream の履歴を維持したまま拡張を積み上げており、土台となる優れた推論エンジンを開発・公開している本家作者およびコミュニティに深く感謝します。本家 Strata の元 README は [`docs/UPSTREAM_README.md`](docs/UPSTREAM_README.md) に、本家のスポンサー・サポーター案内は [SUPPORTERS.md](SUPPORTERS.md) にそのまま保存しています。

本フォークの拡張実装・検証スクリプト・ドキュメントは、実機検証を重ねながら AI との協働開発によって構築されています。

ライセンス: [MIT License](LICENSE)
