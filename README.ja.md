# Strata-TP

**Transformer Parallel & Read-Write (RW) — ローカルな Read-Write AI ランタイム: 5 階層のメモリを 128 MiB バンク規律で統一し、
重みの目録を回答の途中に動かし、出会ったことのないモデルは母艦自身が書いた橋で吸収する**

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
いまは「マルチ GPU」や「オフローダ」という言葉では括り切れないものになっています。

- **5 階層・1 つの契約** — L1（VRAM 常駐）／ L2（補助 GPU の動的エキスパート階層）／ L3（Host RAM）／ L4（CRC-64/XZ の検査値を刻んだ `.bank128` が並ぶ NVMe ウェアハウス）／ L5（アーカイブのプラッター）。その間を受け渡す単位は例外なく **128 MiB の仮想バンク**で、hot な役割の割り当ては機種名ではなく **実測トポロジ**から決まります。
- **回答の途中に席表が動く** — `POST /v1/l4/catalog/reload` は 24,576 行の席表の新しい世代を **4 ms** で差し替え、**すでに開いている L4 リースをそのまま引き継ぎ**、生成答案は 1 バイトも変わりません。
- **任意の外部能力の帰化（Step 7）** — 稼働中の母艦自身が、相手のコンテナの **ヘッダだけ**を読み、蒸留ブリッジの Python を自分で書き、**cgroup 内の別プロセス**で lint と 18 項目 dry-run を通し、そこで生まれた結晶を同じ reload の扉から編入します。**モデル固有の C++ は 0 行**で、1 個の GGUF でも 1 個の `.safetensors` でも N 本へ分散したバンドルでも、同じ契約の上を通ります。
- **推論と並走するライブ Read-Write 蒸留** — 同梱の `xmoe_rw` がトークン列の横で新しいエキスパートを育て、最終的には教師なしで画像を描くところまで進みます。

母艦モデルの重みは Read-Only のまま安全に保護されます。**進化するのは母艦とその他のすべてとのインターフェース**であり、それはサービングの最中に起こります。

## 一目でわかる実測（本機）

**検証環境:** カスタム RTX 2080 Ti 22 GB ×2（`sm_75`、PCIe Gen3 x4、NVLink）＋ RTX 5070 12 GB（`sm_120`）。L1 TP を 2080 Ti 2 枚、L2 アリーナを 5070 に置き、Host RAM は 64 GB 搭載（`/proc/meminfo` の答えは `MemTotal = 61.52 GiB`）。
以下はすべて本機での実測値で、他の箱では別の値になります。

| 項目 | 実測 |
|---|---|
| Decode 生成速度（6 ラウンド平均） | **84.11 tok/s**（ピーク 89.5 tok/s） |
| Prefill 速度（10K トークン級・Cold） | **1,432.3 tok/s** |
| エキスパート席を空にした起動（`FNX_ZERO_BOOT=1`） | **27.5 s**、加えて 1 ランあたり **5.14–5.26 GiB** の Host ピン留め領域を返却 |
| 2Q エキスパートスワップ | `commit_us = 0.28 ms`、`bad = 0` |
| サービング中の目録再読込 | **4 ms** — `gen 1 -> 2`・`ledgers 1 -> 4`・`assets 12 -> 18`・`516 of 24,576` 行がバンク解答・`carried 9`・`refused_ledgers 0` |
| 専用コードの無いコンテナの吸収 | **モデル固有 C++ 0 行**。4 検体（語彙もエキスパート幾何も異なる LLM 2 種・一体型 `.safetensors` 1 本・4 本と 9 本のバンドル）すべてを、母艦が自分で書き cgroup が検証した橋で通し、共通の `scaffold_version 1.1.3.1` を刻みました |
| 別のバンドルに同じ部品 | **9 node / 12,245,547,256 B** を**再合成 0 回・再蒸留 0 回**で再利用。既知 node への 2 回目の呼出は `ask_calls 0`（**0.004 s**） |
| 帰化した本体が触れて良い上限 | 実 `L2DEMOTE` / `L2PROMOTE` handshake **42 回**すべてで `max_tier = L2` を保ち、**L1 forced 台帳の書込 0** |
| バンクより大きい単一テンソル | `263,192,576 B` を **2 unit** に割って読み、1 unit で中断 → `resumed_from 1` で再開。誰も読めないコンテナは **8 byte** で拒否 |
| 安定性 | Xid / segfault / OOM **0 / 0 / 0**。Step 5a 〜 7c の実機ゲートはすべて **`FAIL 0`** で完走。出荷バイナリの translation unit 増 **0**、`cuobjdump --dump-resource-usage -arch sm_75` は**差分 0 行** |
| 姿勢 | 追加挙動はすべて**既定 OFF**。`install.sh --check` は 1 バイトも書く前に、この箱の役割分担と予算を答えます |

```mermaid
flowchart LR
  TOK["トークン処理<br/>Decode + Prefill"] --> L1
  subgraph L1["L1 — VRAM 常駐: Dense 重み / Attention / Router<br/>広帯域インターコネクト (NVLink) でテンソル並列"]
    DENSE["Dense 重み + Attention"]
  end
  subgraph L2["L2 — 別世代 GPU のエキスパート階層"]
    EXP["エキスパートアリーナ<br/>2Q スワップ 0.28 ms・128 MiB 単位で貸出"]
    RWG["xmoe_rw が育てる<br/>RW ワークスペース"]
  end
  subgraph L3["L3 — Host RAM"]
    PIN["SSD から直接読む固定席プール<br/>ピン留め済みコピーはロード後に返却"]
  end
  subgraph L4["L4 — NVMe ウェアハウス"]
    BANK[".bank128 + .idx<br/>全バンクに CRC-64/XZ"]
  end
  subgraph L5["L5 — アーカイブのプラッター"]
    PLAT["冷たい行・hot route では拒否"]
  end
  DENSE -- route --> EXP
  EXP <-. "L2DEMOTE / L2PROMOTE（ok でなければ stream_only）" .-> PIN
  PIN --> BANK
  BANK <-. "発火駆動のステージング（L5 -> L4）" .-> PLAT
  TOK -. "tap: h_pre / h_post" .-> RWG
  RWG <-. "promote(mode=empty)" .-> EXP
  CAT["tier_catalog — 24,576 行の寝床を書き出す席表"] -. "起動時に 1 度だけ読込" .-> BANK
  CAT == "POST /v1/l4/catalog/reload — 4 ms・リース引き継ぎ・再起動なし" ==> EXP
  NEW["未知のモデル / コンテナ<br/>ヘッダのみのヒント -> 母艦が自分で書く橋<br/>cgroup 検証 -> .bank128 結晶"] -. "Step 7: 同じ扉から編入" .-> CAT
```

## なぜ Strata-TP なのか — 一般的な Read-Only 階層オフロードとの違い

従来の Read-Only な 3 階層オフロードエンジン（GPU / RAM / SSD）が解決するのは「VRAM に収まらない静的モデルをどう動かすか」の 1 点だけです。Strata-TP はそれに加え、さらに 3 つの問いに、**サービングしながら**答えます。

| 比較項目 | 一般的な Read-Only 階層オフロード | **Strata-TP** |
|---|---|---|
| 重みと階層 | 3 階層へ静的にミラー配置（内容は不変） | **5 階層（L1〜L5）を 128 MiB バンク契約で統一**。全バンクが CRC-64/XZ の検査値と中身の名前を記した `.idx` を運び、不一致は劣化ではなく原本ファイルへのフォールバックとして計上されます |
| GPU 構成 | 同種カードの同一動作を前提 | **別世代を実測で配置**。各カードの PCIe 実効上限と VRAM 帯域を 5 軸ソルバーに入力して役割を決めるため、別アーキテクチャの余力カードは「2 枚目のコピー」ではなくエキスパート階層になります |
| 専用コードの無いモデルの追加 | 専用実装 → 再ビルド → 再起動 | **母艦がヘッダを読み、橋を書き、cgroup が検証し、4 ms の reload が結晶を編入**。別バンドルで既に帰化済みの部品は再合成されずそのまま再利用されます |
| 導入後のモデル | 配布時の重みで固定 | **`xmoe_rw` が回答の生成中に新しいエキスパートを蒸留**し、アイドル窓が行を再量子化して `.bank128` 結晶にします。育てたエキスパートは最終的に `teacher_blend = 0.0` で自ら画像を描きます |
| 安全な導入 | リリースノートへの信頼 | `install.sh --check` が設定を書く前に各 GPU の役割と箱の予算を表示し、追加挙動はすべて既定 OFF。`strata-tp.conf` を削除するだけで完全に取り除けます |

### 1. 異種 Transformer 並列 — L1 / L2 / L3 の役割分担

すべての GPU に均等な処理を配るのではなく、各ハードウェアの特性に合わせて役割を最適化します。この 3 つの hot な役割が最初の形であり、その周囲へ増えた L4（NVMe ウェアハウス）と L5（プラッター）は §5 にまとめてあります。

- **L1（常駐コア・テンソル並列）:** Dense 重み・Attention・Router を担当。同世代 GPU を NVLink や RCCL（または GPU を無駄にスピンさせない `futex` 待機併用の CPU 混成）で束ねます。
- **L2（異種 GPU キャッシュ＆作業台）:** 別世代の PCIe GPU をエキスパート専用階層として切り離します。Decode 用アリーナ、各世代アーキテクチャに最適化した Prefill 加算パス（`sm_120` では `HMMA.16816.F32` を使用）、2Q スワップキュー、そして後述のライブ蒸留用ワークスペースを兼ねます。
- **L3（Host RAM。この上の NVMe ウェアハウスとアーカイブのプラッターは §5 の L4 / L5 です）:** `FNX_L2_DROP_HOST` により、L2 へ常駐済みのエキスパートが持つページロック済み Host コピーをレイヤー単位で解放します。ピーク RAM を抑え、大規模 MoE モデルでも 64 GB のホスト RAM 環境へ収められます。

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

これまでエンジンはエキスパートへ 2 つの別の問いを投げていました。*常駐しているか*、そして *原本 GGUF のどこを切り出すか*。`FNX_L4_CATALOG` の内側ではそれを 1 つにまとめられます。**`tier_catalog` マニフェスト**は各行の寝床（NVMe の **128 MiB `.bank128` バンク** = L4、プラッター = L5、または原本ファイル）を宣言し、1 枚の表が 48 層母艦モデルの **24,576 行**を起動時に解決します。表がバンクで答えた行は strided walk の代わりに **`pread` 1 発**で読まれ、`route_allows()` は hot route（Decode または Prefill batch）がプラッターへ手を伸ばすことを fail-closed で拒否します。

- **バンク契約**（`engine/src/split/src/bank128.hpp`）: 128 MiB は不変、全バンクが CRC-64/XZ の検査値を運び、`.idx` が中身の名前（`GGUF_ROW`、または 3 つの delta タグのいずれか）を記録します。サイズ・dtype・quant・`crc`・幾何の不一致は劣化ではなく原本 GGUF へのフォールバックとして現れ、拒否として計上されます。
- **差分バンクを目録の第一級エントリへ**（`FNX_DELTA_FROM_CATALOG`）: `LOWRANK_DELTA` / `ACTIVE_CHAN_DELTA` / `BITPLANE_SLICE` は自己完結の独立 asset に住み、同じマニフェストへ第一級エントリとして登録されます。そのため 1 つの `global_row` の上で差分と行全体のバンクが互いに所有権を争わずに共存できます。bit-plane asset は後方互換の `.idx` 拡張（`delta.scale` / `delta.unit`、`bank128.hpp:748-914`）で自分の単位を持ち込み、メタ情報が欠落・非有限なら丸行へフォールバックします。
- **今日バンクを読んでいる経路:** L2 アリーナが席を明け渡して取り戻すとき（`FNX_L4_BANK_FILL`）、ゼロブートの Prefill stream slot（`FNX_ZERO_BOOT=1` + `FNX_L4_PF_BANK`）、卒業を書き込む席（`FNX_L2_NATURALIZE` / `FNX_L2_NAT_DELTA`）、プロンプト 1 pass が基底＋差分として流す行（`FNX_PF_DELTA_FOLD` / `FNX_PF_DELTA_SWAP`）。
- **これらの Step が従った規律:** OFF は出荷時挙動と 1 バイトも違わないこと（確保 0・`stat` 0・印字 0）、新規 pinned 領域 0、mlock 増 0、新規 CUDA stream / event 0、CUDA Graph 非接触。そして実際にバンクが名前を挙げるまで `/v1/l2/status` は従来どおりのキー集合を保ちます。

### 5. 5 階層と、回答の途中で行き先を読み直す目録

階層は 3 から 5 へ増え、各行の寝床を書き出す表は「起動時の事実」でなくなりました。

- **L1** は Dense 重み・Attention・Router を常駐させます。**L2** は補助 GPU 上のエキスパートアリーナで、128 MiB バンク単位で貸し出して回収します（`POST /v1/l2/demote` / `POST /v1/l2/promote`）。**L3** は Host RAM に加えて、SSD から 128 MiB の連なりを直接読む固定席プールを持ち、押し出した席は書き戻し 0 で捨てます（`FNX_L6_DIRECT`、`FNX_L6_DIRECT_L3_MIB`、`FNX_L6_CUT`）。**L4** は CRC-64/XZ の検査値と中身の名前を記した `.idx` を運ぶ `.bank128` の NVMe ウェアハウスです。**L5** はアーカイブのプラッターで、こちらでも hot route は引き続き拒否されます。
- **稼働中のエンジンの下で席表が動きます**（`FNX_L4_CATALOG_RELOAD`）: `POST /v1/l4/catalog/reload` は quiet window の合間に新しい世代を差し込み、**すでに開いている L4 リースをそのまま引き継ぎます** — 実測は `gen 1 -> 2`・`ledgers 1 -> 4`・`assets 12 -> 18`・`516 of 24,576` 行がバンクから解答・`carried 9`・`refused_ledgers 0`、所要 **4 ms** で、生成答案は 1 バイトも変わりませんでした（`logs/tmp/gatec_step1/run/20261226-220811`）。
- **冷たい行は自分で昇ります**（`FNX_L5_STAGE` と quota / floor / rate / gate の子変数）: 発火した行はプラッターからウェアハウスへの 128 MiB `.bank128` 切り出しとしてキューに乗り、quota と LRU 退避の下で進みます。上の reload が、その到着を高速階層へ変える部分です。
- **アイドル時間は量子化に使います**（`FNX_L6_IDLE_QUANT`、`FNX_L6_QUANT_CHUNK_MIB`、`FNX_L6_QUANT_TARGET`）: アイドル窓が行を再量子化して `.bank128` asset へ結晶化し、そのマニフェストを再起動待ちではなく同じ reload の扉へ渡します。

いずれも机上の空論ではありません。Step 5a / 5b / 5c は実機ゲートを `FAIL 0` で終え（`run/20261224-085704`、`run/20261224-130203`、`run/20261224-211049`）、Step 6a / 6b / 6c も同じでした（`PASS 45 / WARN 0 / FAIL 0`、`PASS 47 / WARN 1 / FAIL 0`、`PASS 57 / WARN 1 / FAIL 0`）。

### 6. 母艦が自分で書いた橋で、任意の外部能力を帰化する

Step 7 で「オフローダ」という言葉はこのエンジンを説明しなくなります。出会ったことのないモデル — 2 台目の LLM でも、専用コードを 1 行も持たない重みコンテナでも — が、上の階層がすでに理解している `.bank128` へ蒸留されます。**モデル固有の C++ も新規 kernel も 0** のままです。

- **ヘッダだけの肖像。** [`tools/l7_hints.py`](tools/l7_hints.py) は GGUF の KV ブロックでも `.safetensors` のテンソル索引でも、そこだけ読んで止まります。**テンソル本体の読取は 0 byte**、加えてサイズとヘッダ索引バイトからの決定論的指紋を持たせます。誰も読めないコンテナは **8 byte** で拒否され、pickle も大容量読込も起きません。閉じた既知軸辞書外の軸は `unknown_axes` としてそのまま運ばれるため、誰も出会っていないアーキテクチャはコード変更ではなくプロンプト側の問題にとどまります。
- **ファイルではなくバンドル。** 外部の能力は **1..N 本**の集合として届けられます — 一体型の 1 本でも、複数へ分散した組でも、GGUF と `.safetensors` の混在でも、同じスキーマで記述します。集合内の名前のクラスタごとに固有指紋を持つ **node** になり、同じ部品を含む別のバンドルは同じ node に着地します。本機実測では 4 本バンドル（9 node）と 9 本バンドル（22 node）が **9 node / 12,245,547,256 B** を共有し、後者は**再合成 0 回・再蒸留 0 回**で済みました。
- **母艦が橋を書きます。** [`tools/l7_synth.py`](tools/l7_synth.py) は 2 枚の肖像と固定ハーネス契約（8 フック・閉じた import 集合・engine が席に置ける型名）を 1 つのプロンプトにまとめ、稼働中の母艦（同じエンジンの stage、`/v1/chat/completions` 越し。本番ポートを使うのは opt-in 時）へアダプタ Python を依頼します。答えは AST lint（[`tools/l7_scaffold.py`](tools/l7_scaffold.py): 許可 import・禁止属性・import 時に実行しないこと）を通ったうえで、**cgroup 内の別プロセス** — 2 GiB・90 s — が極小テンソルで 18 項目の dry run を回します。失敗は具体的な違反としてそのまま返り、**最大 3 ラウンド**で直らなければその組は拒否され、どこにも 1 枚も書きません。棚は `(mother fingerprint, node fingerprint, scaffold version)` の鍵で管理されるため、教本文（prose）を書き換えても推論は 0 円です。2 回目の呼出は **`ask_calls 0`** で 0.004 s でした。
- **刻印された結晶を、サービング中に編入する。** [`tools/l7_distill.py`](tools/l7_distill.py) はドナーを母艦自身のエキスパート幾何へ畳み込み、再量子化して `.bank128` と `.idx` をアトミックに置きます。`model_id` は母艦のダイジェスト（`@mf<16 hex>`、`engine/src/split/src/l7_adopt.hpp:66`）**と** node 固有の席（`<base>-<node 16 hex>@mf<mother 16 hex>`、`tools/l7_distill.py:1190`）を運び、これが **4 台帳の同時読込を `refused_ledgers 0`** で通します。別の母艦に刻まれたバンクは fail-closed で拒否されます。
- **同じ 128 MiB 規律の内側へ。** [`tools/l7_bundle.py`](tools/l7_bundle.py) はバンドルの依存関係を DAG へ解き、3 分岐のいずれかを選びます — 全体が帰化済み / 前段が帰化済み / cold start（`tools/l7_bundle.py:75`）。`max_tier` は **L2** なので、帰化した器官が L1 forced 台帳を書くことはなく（実 handshake **42 回**で **L1 forced 書込 0**）、階層が貸せる部屋より大きい node は 128 MiB の連なりで流し、各連なりの直後に page cache を落とします。そのサイズを超える単一テンソルは自分自身の内部で割られ（**263,192,576 B を 2 unit**、中断して unit 1 から再開）、進捗 90 % 未満の pass はチェックポイントして次の quiet window で拾います。

3 つのサブステップはそれぞれ専用のランナーモードを持ち、すべてこの箱の実機ゲートを通過しました。

| Step | Gate C run | 合否 | engine 差分 |
|---|---|---|---|
| 7a — 契約・サンドボックス・受け入れの扉 | `run/20261225-230800` | **PASS 51 / WARN 0 / FAIL 0** | `l7_adopt.hpp`（470 行）に host-only のデスクツールと test 12 本、結線は `engine/src/split/CMakeLists.txt:241` と `:266`。**出荷 `strata-split-2` の translation unit 増 0** |
| 7b — 母艦が合成し、蒸留し、結晶化する | `run/20261226-140441` | **PASS 66 / WARN 3 / FAIL 0** | なし（差分 0 行） |
| 7c — 4 検体を 1 つのハーネスで | `run/20261226-220811` | **PASS 87 / WARN 5 / FAIL 0** | なし（差分 0 行） |

`cuobjdump --dump-resource-usage -arch sm_75` は基準に対して依然 **差分 0 行**、出荷 `engine/strata-split-2-sm75` は依然 `443db65350dbde071a851c9350f419be` です。

## 統合モノレポ構成 — 1 リポジトリにすべての層

```text
Strata-tp/
  engine/          C++ / CUDA — 128 MiB バンク規律で統一した 5 階層エンジン
                   （L1 TP / L2 アリーナ / L3 Host + SSD 直結席 / L4 .bank128 ウェアハウス / L5 プラッター）
  terminal/serve/  HTTP + SSE サーバ、L2 リース制御、目録 reload の扉、WebUI（10 言語対応）
  xmoe_rw/         Read-Write 蒸留エンジン（git subtree 統合・フォークプール・段階再描画）
  tools/           Step 7 土台 — l7_hints / l7_artifact / l7_scaffold / l7_synth / l7_distill / l7_bundle —
                   と、公開ページ・release manifest・capability table を検証する検査群
  scripts/tp/      汎用インストーラ、ランチャー、トポロジ自動配置ソルバー
  docs/            各種ガイド・ハードウェア資料・Step 0〜7 の設計記録・退避した本家 README（docs/UPSTREAM_README.md）
```

別リポジトリを個別にクローンする必要はありません。`terminal/serve/` と `xmoe_rw/` は NDJSON パイプ経由で疎結合に連携するため、サーバ本体は `torch` を直接 import せず、RW 機能を使わない環境でも余計な依存は発生しません。

Step 7 の土台はその隣に `tools/` として素の Python で置かれています — ヘッダのみのヒント抽出、128 MiB スライス付きのアーティファクトリーダ、lint と cgroup サンドボックス、合成ループ、蒸留、バンドルスケジューラ — そしてそのテストは `CUDA_VISIBLE_DEVICES=""` で CPU のまま走ります。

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

この節の 3 層は意図的に分けてあります。**(1)** 何も設定しなければエンジンは従来どおり動き、以下の全変数が OFF のため `/v1/l2/status` 契約・カーネル構成・出荷バイナリは無変更です。**(2)** opt-in の階層パスが何をするかは本機で実測し、[`docs/step0_to_step4_commit_report.md`](docs/step0_to_step4_commit_report.md) に、Step 5 〜 7 の分は *ドキュメント一覧* へ結んだ設計記録に記録しました。**(3)** 構想だけのものは *Planned / Roadmap* 配下に置き、実装していません。
以下の `logs/tmp/...` は本リポジトリの外側へ置いた検証ランの名前です。そこに載った数値はすべて上のレポート本文へ転記してあります。

| ノブ | 既定値 | ON にする内容 |
|---|---|---|
| `FNX_LOAD_TRACE` | OFF | 起動ものさし: `fnx: loadtrace: <phase> <ms> ms (cumulative <ms> ms)`、17 地点 |
| `FNX_ZERO_BOOT` | OFF | エキスパート席を空にして起動し、本体は最初に要求された時点でファイルから届く |
| `FNX_L4_CATALOG` | 未設定 | 起動時に `tier_catalog` マニフェストを読む: 24,576 行の解決表、L5（hdd）は両 hot route で拒否 |
| `FNX_L4_BANK_FILL` | OFF | L2 アリーナが解決済み行を `.bank128` から読む - `pread` 1 発、mutex の外で実行 |
| `FNX_L4_PF_BANK` | OFF | Prefill pass の stream slot が母艦 GGUF の代わりに `.bank128` から読む |
| `FNX_DELTA_FROM_CATALOG` | OFF | 差分バンク（3 タグ）が帰化と Prefill fold を手書き台帳ではなくマニフェストから解決する |
| `FNX_L2_NATURALIZE`, `FNX_L2_NAT_DELTA` | OFF | 卒業が L1 席へ書き込まれ、卒業済み行は基底＋差分で再構成されうる |
| `FNX_PF_DELTA_FOLD`, `FNX_PF_DELTA_SWAP` | OFF | streamed 行が基底＋差分で運ばれ、答えが書かれる場所で自身を加算する |
| `FNX_L4_CATALOG_RELOAD` | OFF | quiet window の合間に席表を読み直す（`POST /v1/l4/catalog/reload`）。すでに開いている L4 リースを新しい世代へ引き継ぐ |
| `FNX_L5_STAGE`（＋ `_QUOTA_MIB` / `_FLOOR_MIB` / `_KBPS` / `_GATE`） | OFF | 発火駆動で 128 MiB `.bank128` をプラッター（L5）からウェアハウス（L4）へ切り上げる。quota と LRU 退避の下で動く |
| `FNX_L6_DIRECT` / `FNX_L6_DIRECT_L3_MIB` / `FNX_L6_CUT` | OFF | SSD の原本を 128 MiB 仮想バンクで直接読む制御、固定の L3 席プール（`0` はプール無し）、プラッターのバンク化 |
| `FNX_L6_IDLE_QUANT`（＋ `_QUANT_CHUNK_MIB` / `_QUANT_TARGET`） | OFF | アイドル窓が行を再量子化して `.bank128` へ結晶化する。`target=delta` はまだ拒否 |
| `FNX_L7_ADOPT` / `FNX_L7_MOTHER_FINGERPRINT` / `FNX_L7_SIGNATURE_STRICT` / `FNX_L7_MAX_BANKS_PER_TICK` | OFF | 帰化したバンクの受け入れの扉: この run が宣言した母艦刻印を持つものだけを受け取り、1 quiet tick が扱うのは結晶 2 枚まで |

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
| マニフェストから読んだ差分バンク | 手書き台帳と **18 フィールド**一致、帰化 `held / already / no_room / refused = 15 / 33 / 0 / 0`、定常 pass の往復量は **21,188 MiB**（plain 経路は 21,242 MiB）、プラッター上の delta 12 行は両 hot route で拒否 |
| mutex の外へ移したバンク読込 | 実在の 11 バンクを対象にしたデスクベンチ: 8 スレッドで **mutex あり 415 MiB/s / なし 2,643 MiB/s**、cold は 1 スレッド 202.7 MiB/s / 4 スレッド 373.8 MiB/s（`logs/tmp/s4j_io_bench.txt`） |
| `FNX_ZERO_BOOT=1` での起動 | 本機で **27.5 s** 起動完了（全エキスパート積載に対して）。代償は、対応バンクが揃うまで発火済みエキスパートごとにファイルを読む cold decode 経路 |

## クイックスタート（1 クローン完結）

```bash
git clone https://github.com/uta-kei02/Strata-tp.git && cd Strata-tp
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

- **育てたエキスパートをデータとして出荷する（丸行は稼働中、差分棚は意図的に拒否のまま）:** 卒業したエキスパートを L1 席へ書き込み（`FNX_L2_NATURALIZE`）、行を基底＋差分で運び（`FNX_PF_DELTA_FOLD` / `FNX_DELTA_FROM_CATALOG`）、アイドル窓が行を再量子化して NVMe ウェアハウスへ `.bank128` として結晶化し（`FNX_L6_IDLE_QUANT`）、稼働中のエンジンがサービング中に現れたマニフェスト項目をそのまま編入する（`FNX_L4_CATALOG_RELOAD`）ところまで実装済みです。**未実装**は、6b が意図的に拒否している `FNX_L6_QUANT_TARGET=delta`（`engine/src/split/src/l6_idle.hpp:42`）と、使い終わったあとのエキスパートを LoRA へ折り込む工程です。
- **母艦 MoE に自分自身を解体させる（ゼロブート・動く目録・段階的な到着は実装済み、解体は未実装）:** `FNX_ZERO_BOOT` は本機で **27.5 s** の起動完了を実測済みで、全エキスパート席が空のまま、発火したものがプラッター行を SSD 上のバンクへステージし（`FNX_L5_STAGE`）、何も再起動せずに席表が読み直されます（`POST /v1/l4/catalog/reload`）。**未実装**は、母艦モデルを 1 エキスパート単位で退役させる運用と、クラスタ一括リードへ切り替える動的しきい値 3 です。
- **Dense の画像生成コアを内側へ折り込む（受け入れ契約は汎用、折り込みは未着手）:** Step 7c は単一ファイルのマルチコンポーネント・コンテナへヒントを与え、その node の 1 つに橋を書かせて結晶化させました。異物を受け取る経路は「それがどのモデルか」を問いません。**未実装**はそのコアの段階的量子化と部分 MoE 化なので、描画コアは現時点でも別置きの変更不可なかたまりです。

## ドキュメント一覧

| 内容 | リンク |
|---|---|
| 異種並列・L2 Tier・環境変数・ベンチマーク履歴 | [`README_tp_opt.md`](README_tp_opt.md) / [`README_tp_opt.en.md`](README_tp_opt.en.md) |
| `xmoe_rw` Read-Write 蒸留サブシステム詳細 | [`xmoe_rw/README.md`](xmoe_rw/README.md)、[`xmoe_rw/docs/`](xmoe_rw/docs) |
| Step 0 - 4e コミット別開発レポート（何を載せ、何を測ったか） | [`docs/step0_to_step4_commit_report.md`](docs/step0_to_step4_commit_report.md) |
| 階層設計書 - 統一バンク / 差分バンク / カタログ | [`docs/step1_unified_128m_bank_design.md`](docs/step1_unified_128m_bank_design.md)、[`docs/step2_delta_naturalize_design.md`](docs/step2_delta_naturalize_design.md)、[`docs/step3_delta_fold_design.md`](docs/step3_delta_fold_design.md)、[`docs/step4_unified_bank_catalog_design.md`](docs/step4_unified_bank_catalog_design.md) |
| Step 5 - 7 設計記録 - 目録の再読込とステージング / アイドル結晶化 / 外部能力の帰化 | [`docs/step5_dynamic_catalog_staging_design.md`](docs/step5_dynamic_catalog_staging_design.md)、[`docs/step6_idle_quant_and_heterogeneous_routing_design.md`](docs/step6_idle_quant_and_heterogeneous_routing_design.md)、[`docs/step7_heterogeneous_distillation_and_naturalization_design.md`](docs/step7_heterogeneous_distillation_and_naturalization_design.md) |
| ベースエンジン（モデル・ハードウェア・基本ガイド） | [`docs/`](docs)、[`docs/MODELS.md`](docs/MODELS.md) |
| 退避した本家 Strata の元 README | [`docs/UPSTREAM_README.md`](docs/UPSTREAM_README.md) |
| 技術リファレンス（エージェント・開発者向け） | [`AGENTS.md`](AGENTS.md) |

## クレジット & ライセンス

Strata-TP は **[Niko1221/Strata](https://github.com/Niko1221/Strata)** をベースとしたフォークです。再実装ではなく upstream の履歴を維持したまま拡張を積み上げており、土台となる優れた推論エンジンを開発・公開している本家作者およびコミュニティに深く感謝します。本家 Strata の元 README は [`docs/UPSTREAM_README.md`](docs/UPSTREAM_README.md) に、本家のスポンサー・サポーター案内は [SUPPORTERS.md](SUPPORTERS.md) にそのまま保存しています。

本フォークの拡張実装・検証スクリプト・ドキュメントは、実機検証を重ねながら AI との協働開発によって構築されています。

ライセンス: [MIT License](LICENSE)
