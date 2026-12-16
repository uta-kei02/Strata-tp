# Strata-TP

**Transformer Parallel & Read-Write (RW) エンジン - 回答しているあいだに自分のインターフェースを書き換え続けるローカル AI エンジン。**

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-green" alt="MIT license"></a>
  <img src="https://img.shields.io/badge/platform-Linux%20%C2%B7%20NVIDIA%20CUDA-76B9A4" alt="Linux with NVIDIA CUDA">
  <img src="https://img.shields.io/badge/engine-strata--split--2%20%C2%B7%20sm__75%20%C2%B7%20sm__120-0769AD" alt="engine target">
  <img src="https://img.shields.io/badge/xmoe__rw-bundled%20(git%20subtree)-6F42C1" alt="xmoe_rw bundled">
  <a href="https://github.com/uta-kei02/Strata-tp"><img src="https://img.shields.io/badge/repo-uta--kei02%2FStrata--tp-181717" alt="uta-kei02/Strata-tp"></a>
</p>

<p align="center"><a href="README.md"><b>English</b></a> | <b>日本語</b></p>

<p align="center"><sub>追加した挙動はすべて既定 <b>OFF</b> のスイッチの後ろに置いています。何も頼まないかぎり、<br>
これまでと同じ走らせ方で動きます。<code>strata-tp.conf</code> を消すだけで完全なアンインストールになります。</sub></p>

Strata-TP はもともと **異種 GPU のテンソル並列拡張** から始まりました - 世代のちがう 2 枚以上のカードで 1 つのモデルを動かすための拡張です。
いまは「マルチ GPU」という言葉では言い表せない形になっています。
**非対称の 3 階層実行（L1 / L2 / L3）** を備え、余らせた 1 枚はもはや受け身のキャッシュではなく **書き込める作業台** であり、
さらに **ライブの Read-Write 蒸留ループ（このリポジトリに同梱した `xmoe_rw`）** が、トークン列のとなりで新しいエキスパートを育て、
最終的には教師なしで絵まで描くようになります。

母艦となる重みは Read-Only のまま保護されています。**進化するのは母艦とその他のあいだのインターフェース** - そしてそれは、モデルが回答している最中に進化します。

```mermaid
flowchart LR
  TOK["トークン列<br/>decode + prefill"] --> L1
  subgraph L1["L1 - dense 核・attention・router<br/>旧世代だが大容量のリンク (NVLink)"]
    DENSE["dense 重み・テンソル並列"]
  end
  subgraph L2["L2 - 別世代の PCIe カードをエキスパート専用に"]
    EXP["常駐エキスパート枠<br/>2Q スワップ・ポイント制再充填"]
    RWG["xmoe_rw が育てる<br/>RW 作業台"]
  end
  subgraph L3["L3 - Host RAM + NVMe 倉庫"]
    PIN["ピン留め行<br/>ロード後に返却"]
    DISK["元のファイル・必要分だけ読む"]
  end
  DENSE -- route --> EXP
  EXP <-. "2Q: commit_us 0.28 ms, bad = 0" .-> PIN
  PIN --> DISK
  TOK -. "tap: h_pre / h_post" .-> RWG
  RWG <-. "L2 demote / promote mode=empty" .-> EXP
```

## なぜ Strata-TP なのか - 3 階層オフロードエンジンとの違い

Read-Only の 3 階層（GPU / RAM / SSD）エンジンが答える問いはひとつです: *カードに収まらないモデルをどう動かすか*。
Strata-TP はその問いに加えて 2 つを答えます。

| | Read-Only の階層オフロード | **Strata-TP** |
|---|---|---|
| 重みの置き方 | 階層に沿ってミラー化、内容は不変 | **役割のちがう L1 / L2 / L3**、そのうち 1 層のバイトは書き込める |
| 余りカードの役割 | 待つか、冷たいエキスパートを担ぐ | エキスパートを担ぎつつ、**ミリ秒単位で**蒸留に arena を貸す |
| インストール後の学習 | なし。モデルは固定 | **回答の decode 中に**新しいエキスパートを蒸留する |
| 絵を描く主体 | 別系統の凍った text-to-image | 育てたエキスパート自身、`teacher_blend = 0.0` で |

### 1. 異種 Transformer 並列（L1 / L2 / L3）

3 階層は同じものを 3 枚に配っただけではありません。それぞれのハードが本当に得意な仕事を割り当てます。

- **L1** - dense 重み・attention・router。世代のそろったカード群を、古いが**大容量**のリンク（NVLink 直接交換、RCCL、
  または GPU を回し詰めしない `futex park` の CPU 混成）でテンソル並列に束ねます。
- **L2** - **別の世代**のカードを 1 枚エキスパート専用に切り離します。decode の arena、そのカード自身の命令幅を使う
  Prefill の加算項ストリーム（`sm_120` は `HMMA.16816.F32` を実行）、**2Q** の第 2 スワップキュー、そして下記の**学習作業台**。
- **L3** - Host RAM と NVMe 倉庫。`FNX_L2_DROP_HOST` 以降、階層に常駐済みのエキスパートのページロック済み Host コピーは
  **ロード後に返却**される（1 レイヤーずつ）ため、ピーク RAM は横ばいのまま、10 GiB 級モデルが 64 GB に収まります。

役割は**実測**された配線から決めます。モデル名では決めません。各カードの PCIe 上限
（`gen.max` x `width.max`、上位のブリッジに対して項目ごとに最小化）と VRAM 帯域
（`cuDeviceGetAttribute`、確保 0 バイト）を 5 軸ソルバーに渡すので、同じスクリプトで 2 枚 TP 機も
3 枚の L1＋ブースター機も設計できます。`install.sh --check` はディスクに何も書かずにその判断結果をすべて出力します。

### 2. ライブ Read-Write 蒸留（`xmoe_rw` 内蔵）

Read-Only の階層にないのがこの部分です。画像の要求は、言葉を固定の text-to-image モデルへ渡しません。
**トークンの空き時間で 1 つを教え込む**方を LLM 母艦に頼みます。

- 参加したターンについて、エンジンがディスクに **tap** を残します: `h_pre`（プロンプトが後層へ押し通した行）と
  `h_post`（回答を終わらせた行）、それに階層自身の fired-expert 一覧。フォークは冷たい開始ではなく
  **warm** に始められます（`warm_experts`、順位付けして 16 件で上限）。
- 回答がまだ decode 中のあいだ、**Stage A-1** が SDXL 条件翻訳の蒸留を、余りカードの clone 済み cold MoE 枠で進めます。
  カードは **`L2 demote`** で借り、**`promote(mode="empty")`** で返します - 古い重みを注ぎ戻さずに bank を張り替える - そして
  再描画は**いつも階層を降ろした状態のあいだ**にしか要求しません。
- 母艦は Read-Only のまま。**フォークプール**が育てたエキスパートを 1 つずつ保持し、品質ゲート -
  丸暗記ではなく held-out の cosine と、最良チェックポイントへ戻す発散ロールバックとで卒業を判定します。
- 卒業したあとの章は **`teacher_blend = 0.0`** で描き、**CLIP は一度もロードしません**: 育てたエキスパート単体で、
  読みやめた教師と照合された実測値のとおりに出力します。

### 3. Progressive re-render - 進化タイムラプス（既定 OFF）

`progressive_rerender` は章サイクルを、その学習の目に見えるタイムラプスに変えます。

- 各章は**締切が来たらエキスパート単体**で出荷し、すでに描いた章は今の重みまでで描き直します -
  1 章後に `rev1`、2 章後に `rev2`、3 章後に `rev3`、4 章後に `rev4`。
- 最終章のあと、walk は 4 つの cosine が基準に届くまで（秒予算・ステップ上限に当たるまで）教え続け、
  その後 4 章ぶんをまとめて `final` として描きます。
- **1 つのフォークと 1 組のエキスパート枠を物語の最初から最後まで固定**するので、章をまたいだ retarget が
  walk の積み上げをリセットできません。
- 元画像は置き換えられません。完走すると **18 枚 - 触っていない原画 4 枚＋revision 14 枚**。
  トグルは WebUI（10 言語すべて）、設定ファイル、リクエストのいずれからでも入れられます。

## 1 つのリポジトリ、4 層

```text
Strata-tp/
  engine/          C++ / CUDA - 非対称 3 階層エンジン（L1 TP、L2 tier、L3 host + NVMe）
  terminal/serve/  HTTP + SSE サーバ、L2 リース制御、WebUI（10 ロケール）
  xmoe_rw/         Read-Write 側を git subtree で同梱 - 蒸留・フォークプール・描き直し walk
  scripts/tp/      汎用インストーラ・ランチャー・配置ソルバー（機種名を焼き込まない）
  docs/            ガイド・ハードウェアメモ、および退避した以前の表紙（docs/UPSTREAM_README.md）
```

2 度クローンする必要はありません。`xmoe_rw` はこのツリーの中に同梱され、serve 層は 1 本の NDJSON パイプでしか話さないため、
このサーバは `torch` を import せず、RW バックエンドのないマシンは単に選択肢に出ません。

## 実測ハイライト

以下の数値はすべてこのプロジェクト自身のハードウェアで実測されたもので、リポジトリ内のドキュメントとコミットメッセージから
引用しています。別の筐体なら別の数値になります。完全な表:
[`README_tp_opt.en.md`](README_tp_opt.en.md) / [`README_tp_opt.md`](README_tp_opt.md)。

**基準筐体: カスタム RTX 2080 Ti 22 GB x2（`sm_75`、Gen3 x4、NVLink）＋ RTX 5070 12 GB（`sm_120`）。
TP を 2080 Ti ペア、L2 を 5070 で。**

| 実測項目 | 数値 |
|---|---|
| Decode 生成のみ、6 回平均 | **84.11 tok/s**（最高 89.5） |
| Prefill 10K 級 cold | **1,432.3 tok/s** |
| Prefill 固定オーバーヘッド（5 トークン往復） | 259.0 ms |
| 2Q エキスパートスワップ | `commit_us = 0.28 ms`、`bad = 0`。`wait_l3` 1.96-2.90 ms -> **0.85-1.31 ms** |
| 動的 draft 語彙のスワップ 1 回 | `gather_us = 0.43 ms`、CUDA Graph 再捕捉 0 回 |
| ピン留め Host コピーの返却（`L2_DROP_HOST`） | 1 ランで **5.14-5.26 GiB** を返却 |
| arch が選んだ Prefill tier 幅 | `tier compute` 約 1,912 ms -> **279 ms** |
| 強化後の再実測（`9a6c44e88`） | **81.28 tok/s**（推奨）/ `L2_2Q=1` で 81.45。Xid / segfault / OOM **0 / 0 / 0** |

**Read-Write 側**（すべて CPU 実測: `CUDA_VISIBLE_DEVICES` 空、API キーなし）:

| 内容 | 結果 |
|---|---|
| Xid 13 の根治（両 2080 Ti が同一の失効 UVA で停止、`3e77df812`） | CPU 上の desk test 10 セクション、`-Wall -Wextra` クリーン、`healed_total = 21`、`unnameable_total = 0`。`cuobjdump --dump-resource-usage -arch sm_75` は**バイト一致**で、decode カーネルはレジスタを 1 つも動かしていない |
| 返却モード `promote(mode="empty")`（`67115c5a2`） | `terminal/serve/test_l2_tier.py` が両方の返却モードを end to end で網羅 |
| 段階再描画の 1 編の物語を完走（`83bfaeeb7`） | `frames total=18`、原画 4・revision 14。すべての描き直しが単一フォーク `F00002` の `teacher_blend 0.0` で行われ、台帳の階層返却は**すべて** `mode="empty"` |
| 階層を降ろした状態で再描画を要求（`fd8c55dff`） | serve 6 モジュール **208 OK**（1 skip）を 69.458 s。4 章 walk に対し demote / promote の 5 組がバランス |
| slot retarget を跨いだ pinned walk（`2e852d341`） | `xmoe_rw` 17 モジュール **264 OK** を 213.242 s |

## Quick Start（1 クローンで完結）

```bash
git clone https://github.com/uta-kei02/Strata-tp.git && cd Strata-tp
./scripts/tp/install.sh     # 筐体を診断 -> strata-tp.conf を書く -> エンジンをビルド -> venv を作る
nano strata-tp.conf         # MODEL / MTP / TOKENIZER / PACK を自分のパスへ向ける
./scripts/tp/run.sh         # preflight -> プロセスグループに制限を掛ける -> サーバを起動
```

ビルドする前に見る: `./scripts/tp/install.sh --check` は何も書かずに *どのカードがどれの役割を担い*、*この筐体ならいくら budget を出せるか* を答えます。
`./scripts/tp/run.sh --dry-run` はサーバが実際に読む run config をそのまま出力します。

### Read-Write 側を起動する

設定ファイル・環境変数・リクエストの `image_options` - 3 つの顔はすべて同じ答えに解決され、
**いずれも指定するまで OFF** です。

```jsonc
// run config の "images" セクション
{
  "xmoe_rw_dir": "auto",          // 同梱の ./xmoe_rw。自分のチェックアウトの絶対パスでもよい
  "runner": "xmoe_rw_jit",        // run config では "runner"、リクエストでは "backend" で指定
  "xmoe_rw_use_default_encoder": false,   // 育てたエキスパートに条件付けさせる
  "xmoe_rw_progressive_rerender": true    // タイムラプス walk。既定は false
}
```

同じ内容を環境変数で:

```bash
export XMOE_RW_DIR=auto                        # auto はこのチェックアウト内の ./xmoe_rw に解決
export XMOE_RW_USE_DEFAULT_ENCODER=0
export XMOE_RW_PROGRESSIVE_RERENDER=1          # XMOE_RW_POST_CHAPTER_CONTINUE=1 も可
```

WebUI なら: 画像設定を開き、encoder 行のとなりの **progressive re-render** トグルを使います -
ブラウザに記憶され、ON のときだけ送信され、各 revision は元画像を消さずその下に加えられます。

スケジュール系のキーと、それぞれが何を担うか:

| キー（config `xmoe_rw_*` / env `XMOE_RW_*`） | 既定 | 役割 |
|---|---|---|
| `progressive_rerender` | `false` | 時間区切りで連続蒸留し、過去の章を非破壊で描き直す |
| `post_chapter_continue` | walk が ON のとき `true` | 最終章のあとも教え続ける |
| `final_target_score` | `0.90` | walk が「最終」と呼ぶ前に狙う 4 つの cosine |
| `post_chapter_budget_s` | `180.0` | その追加学習の壁時間上限 |
| `post_chapter_max_steps` | `800` | 同じ学習のステップ上限 |
| `post_chapter_rel_mse_ceiling` | `0.25` | いっしょに満たすべき相対条件誤差の上限 |

これらの数値は worker 自身の文書化された既定が決めました。このサーバは渡されたものを転送し、指定がなければ黙ります。
覚えておくとよい worker コマンド: `rerender_chapters`（記憶したシーンを最新の重みで描き直す）、
`post_chapter_evolve`（蓄積シーンで教え、その後描き直す）。

## Planned / Roadmap

まだ実装していません。出荷済みの挙動と取り違えないよう、ここに書きます。

- **育てたエキスパートをデータとして出荷する。** 蒸留したオリジナルエキスパートの INT4 / INT8 量子化、
  単一の NVMe 倉庫への分散保存、L1 と L3 の自由移動、スクラッチからの再学習ではなく必要時の再蒸留。
- **母艦 MoE に自己解体させる。** 動的しきい値 3 で 1 エキスパートずつ退役させ、クラスタ一括の read へ一度に切り替えることで、
  cold start は実際に fire する最小分だけを運ぶようにする。
- **dense の画像核を取り込む。** SDXL 級 UNet の段階的量子化と部分的な MoE 化で、描画核が別系統の凍った塊でなくなるようにする。

## ドキュメント

| 主題 | 場所 |
|---|---|
| テンソル並列・L2 tier・スイッチ・実測履歴 | [`README_tp_opt.en.md`](README_tp_opt.en.md) / [`README_tp_opt.md`](README_tp_opt.md) |
| `xmoe_rw` - Read-Write エンジン | [`xmoe_rw/README.md`](xmoe_rw/README.md)、[`xmoe_rw/docs/`](xmoe_rw/docs) |
| 本家のガイド（モデル・ハードウェア・インストール） | [`docs/`](docs)、[`docs/MODELS.md`](docs/MODELS.md) |
| このリポジトリがかつて出していた表紙 | [`docs/UPSTREAM_README.md`](docs/UPSTREAM_README.md) |
| 機械可読の技術リファレンス | [`AGENTS.md`](AGENTS.md) |

## Credits & License

Strata-TP は **[Niko1221/Strata](https://github.com/Niko1221/Strata)** のフォークです - 再実装ではなく upstream merge なので、
`git log` は両方の歴史を carry し、fork の変更はすべてその上に乗っています。
このエンジンが育った土台を与えてくれた本家作者とコミュニティに感謝します。本家が出していた文言は
[`docs/UPSTREAM_README.md`](docs/UPSTREAM_README.md) に保存し、本家自身の sponsor・supporter 案内は
[SUPPORTERS.md](SUPPORTERS.md) に残しています。

ここで加えたもの - エンジンの diff、インストーラ、check スクリプト、`xmoe_rw`、そしてこの README - はすべて AI が書きました。
人間がやったのはコマンドを実行し、実測値を集めたことです。

[MIT ライセンス](LICENSE)。
