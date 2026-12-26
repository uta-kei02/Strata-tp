# Strata-TP

**Transformer Parallel & Read-Write (RW) — ローカルで動く Read-Write AI ランタイム: 5 階層のメモリを 128 MiB バンク単位で統一し、重みの配置カタログをサービング中に更新し、未知のモデルも母艦モデル自身が自動生成した蒸留アダプタで取り込む**

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-green" alt="MIT license"></a>
  <img src="https://img.shields.io/badge/platform-Linux%20%C2%B7%20NVIDIA%20CUDA-76B9A4" alt="Linux with NVIDIA CUDA">
  <img src="https://img.shields.io/badge/engine-strata--split--2%20%C2%B7%20sm__75%20%C2%B7%20sm__120-0769AD" alt="engine target">
  <img src="https://img.shields.io/badge/xmoe__rw-bundled%20(git%20subtree)-6F42C1" alt="xmoe_rw bundled">
  <a href="https://github.com/uta-kei02/Strata-tp"><img src="https://img.shields.io/badge/repo-uta--kei02%2FStrata--tp-181717" alt="uta-kei02/Strata-tp"></a>
</p>

<p align="center"><a href="README.md"><b>English</b></a> | <b>日本語</b></p>

<p align="center"><sub>追加機能はすべて既定で <b>OFF</b> です。明示的に有効化しない限り、標準構成と同じ挙動で動作します。<br>
<code>strata-tp.conf</code> を削除するだけで簡単に元へ戻せます。</sub></p>

Strata-TP はもともと、**世代の異なる複数の GPU で 1 つのモデルを動かすテンソル並列（Tensor Parallel）拡張**として始まりました。
いまは「マルチ GPU」や「オフローダ」という言葉では括り切れません。

- **5 階層・1 つの契約** — L1（VRAM 常駐）／ L2（補助 GPU の動的エキスパート階層）／ L3（Host RAM）／ L4（CRC-64/XZ の検査値を付けた `.bank128` が並ぶ NVMe ストレージ層）／ L5（HDD アーカイブ層）。その受け渡し単位は例外なく **128 MiB の仮想バンク**で、hot パスの役割分担は機種名ではなく **実測したトポロジ**から決まります。
- **サービング中に配置カタログが更新される** — `POST /v1/l4/catalog/reload` は 24,576 行の配置カタログを **4 ms** で新しい世代へ差し替え、**すでに開いている L4 リースをそのまま引き継ぎ**、生成結果は 1 バイトも変わりません。
- **任意の外部能力の帰化（Step 7）** — 稼働中の母艦モデルが、相手のコンテナの **ヘッダだけ**を読んで構造ヒントを引き出し、蒸留アダプタ（ブリッジコード）の Python を自分で生成します。生成物は **cgroup 内の別プロセス**で lint と 18 項目の dry-run を通過し、そこで生まれた結晶は同じリロード API からそのまま編入されます。**モデル固有の C++ は 0 行**のまま、1 個の GGUF でも 1 個の `.safetensors` でも N 本へ分散したバンドルでも、同じ契約の上を通ります。
- **推論と並走するライブ Read-Write 蒸留** — 同梱の `xmoe_rw` がトークン列の横で新しいエキスパートを育て、最終的には教師なしで画像を描くところまで進みます。

母艦モデルの重みは Read-Only のまま安全に保護されます。**進化するのは母艦と外部世界とのインターフェース**で、それはサービングの最中に起こります。

## 一目でわかる実測（本機）

**検証環境:** カスタム RTX 2080 Ti 22 GB ×2（`sm_75`、PCIe Gen3 x4、NVLink）＋ RTX 5070 12 GB（`sm_120`）。L1 TP を 2080 Ti 2 枚、L2 アリーナを 5070 に配置し、Host RAM は 64 GB 搭載（`/proc/meminfo` 上の値は `MemTotal = 61.52 GiB`）。
以下はすべて本機での実測値で、他の環境では別の値になります。

| 項目 | 実測 |
|---|---|
| Decode 生成速度（6 ラウンド平均） | **84.11 tok/s**（ピーク 89.5 tok/s） |
| Prefill 速度（10K トークン級・Cold） | **1,432.3 tok/s** |
| エキスパート枠を空にした起動（`FNX_ZERO_BOOT=1`） | **27.5 s**、加えて 1 ランあたり **5.14–5.26 GiB** の Host ピン留め領域を返却 |
| 2Q エキスパートスワップ | `commit_us = 0.28 ms`、`bad = 0` |
| サービング中のカタログ再読み込み | **4 ms** — `gen 1 -> 2`・`ledgers 1 -> 4`・`assets 12 -> 18`・`516 of 24,576` 行をバンクから供給・`carried 9`・`refused_ledgers 0` |
| 専用コードを持たないコンテナの取り込み | **モデル固有 C++ 0 行**。4 検体（語彙もエキスパート幾何も異なる LLM 2 種・一体型 `.safetensors` 1 本・4 本と 9 本のバンドル）すべてを、母艦が自動生成し cgroup が検証したアダプタで通し、共通の `scaffold_version 1.1.3.1` を刻みました |
| バンドル間の共通コンポーネント再利用 | **9 node / 12,245,547,256 B** を**再合成 0 回・再蒸留 0 回**で再利用。既知 node への 2 回目の呼び出しは `ask_calls 0`（**0.004 s**） |
| 帰化した外部モジュールが触れてよい上限 | 実際の `L2DEMOTE` / `L2PROMOTE` handshake **42 回**すべてで `max_tier = L2` を保ち、**L1 forced 台帳の書込 0** |
| 128 MiB バンクを超える単一テンソル | `263,192,576 B` を **2 unit** に分割して読み、1 unit で中断 → `resumed_from 1` で再開。未対応フォーマットのコンテナは **8 byte** 読んだ時点で拒否 |
| 安定性 | Xid / segfault / OOM **0 / 0 / 0**。Step 5a 〜 7c の実機ゲートはすべて **`FAIL 0`** で完走。出荷バイナリの translation unit 増 **0**、`cuobjdump --dump-resource-usage -arch sm_75` は**差分 0 行** |
| 安全性・既定挙動 | 追加挙動はすべて**既定 OFF**。`install.sh --check` は 1 バイトも書き込む前に、本機の GPU 役割分担とメモリ予算を出力します |

```mermaid
flowchart LR
  TOK["トークン処理<br/>Decode + Prefill"] --> L1
  subgraph L1["L1 — VRAM 常駐: Dense 重み / Attention / Router<br/>広帯域インターコネクト (NVLink) でテンソル並列"]
    DENSE["Dense 重み + Attention"]
  end
  subgraph L2["L2 — 別世代 GPU のエキスパート階層"]
    EXP["エキスパートアリーナ<br/>2Q スワップ 0.28 ms・128 MiB 単位で貸出と回収"]
    RWG["xmoe_rw がエキスパートを育成する<br/>RW ワークスペース"]
  end
  subgraph L3["L3 — Host RAM"]
    PIN["SSD から直接読む固定容量枠<br/>ピン留め済みコピーはロード後に返却"]
  end
  subgraph L4["L4 — NVMe ストレージ層"]
    BANK[".bank128 + .idx<br/>全バンクに CRC-64/XZ の検査値"]
  end
  subgraph L5["L5 — HDD アーカイブ層"]
    PLAT["低頻度行・hot route からのアクセスは拒否"]
  end
  DENSE -- route --> EXP
  EXP <-. "L2DEMOTE / L2PROMOTE（ok でなければ stream_only）" .-> PIN
  PIN --> BANK
  BANK <-. "トリガ駆動のステージング（L5 -> L4）" .-> PLAT
  TOK -. "tap: h_pre / h_post" .-> RWG
  RWG <-. "promote(mode=empty)" .-> EXP
  CAT["tier_catalog — 24,576 行のエキスパート配置マップ"] -. "起動時に 1 度だけ読込" .-> BANK
  CAT == "POST /v1/l4/catalog/reload — 4 ms・リース引き継ぎ・再起動なし" ==> EXP
  NEW["未知のモデル / コンテナ<br/>ヘッダのみから構造ヒントを抽出 → 母艦が蒸留アダプタを自動生成<br/>cgroup 検証 → .bank128 結晶"] -. "Step 7: 同じリロード API で編入" .-> CAT
```

## なぜ Strata-TP なのか — 一般的な Read-Only 階層オフロードとの違い

従来の Read-Only な 3 階層オフロードエンジン（GPU / RAM / SSD）が解決するのは「VRAM に収まらない静的モデルをどう動かすか」の 1 点だけです。Strata-TP はそれに加え、さらに 3 つの問いにも **サービングしながら** 答えます。

| 比較項目 | 一般的な Read-Only 階層オフロード | **Strata-TP** |
|---|---|---|
| 重みと階層 | 3 階層へ静的にミラー配置（内容は不変） | **5 階層（L1〜L5）を 128 MiB バンク契約で統一**。全バンクが CRC-64/XZ の検査値と内容名を記した `.idx` を持ちます。不一致は性能劣化ではなく原本ファイルへのフォールバックとして計上されます |
| GPU 構成 | 同種カードの同一動作を前提 | **別世代カードを実測で配置**。各カードの PCIe 実効上限と VRAM 帯域を 5 軸ソルバーに入力して役割を決めるため、アーキテクチャの違う空きカードは「2 枚目のコピー」ではなくエキスパート階層になります |
| 専用コードを持たないモデルの追加 | 専用実装 → 再ビルド → 再起動 | **母艦がヘッダだけを読んで蒸留アダプタを自動生成し、cgroup がそれを検証し、4 ms のリロードで結晶を編入**します。別のバンドルで既に帰化済みの部品は再合成されず、そのまま再利用されます |
| 導入後のモデル | 配布時の重みのまま固定 | **`xmoe_rw` が生成中に新しいエキスパートを蒸留**し、アイドル窓が行を再量子化して `.bank128` 結晶にします。育てたエキスパートは最終的に `teacher_blend = 0.0` で自ら画像を描きます |
| 安全な導入 | リリースノートへの信頼 | `install.sh --check` は設定を書き込む前に、各 GPU の役割と本機のメモリ予算を表示します。追加挙動はすべて既定 OFF で、`strata-tp.conf` を削除するだけで完全に取り除けます |

### 1. 異種 Transformer 並列 — L1 / L2 / L3 の役割分担

すべての GPU へ均等に処理を配るのではなく、各ハードウェアの特性に合わせて役割を最適化します。この 3 つが hot パスの基本形であり、後から加わった L4（NVMe ストレージ層）と L5（HDD アーカイブ層）は §5 にまとめてあります。

- **L1（常駐コア・テンソル並列）:** Dense 重み・Attention・Router を担当します。同世代 GPU は NVLink や RCCL、あるいは GPU を空回りにしない `futex` 待機を併用した CPU 混成並列で束ねます。
- **L2（異種 GPU のキャッシュ兼ワークスペース）:** 別世代の PCIe GPU をエキスパート専用階層として切り離します。Decode 用アリーナ、各世代アーキテクチャに最適化した Prefill 加算パス（`sm_120` では `HMMA.16816.F32` を使用）、2Q スワップキュー、そして後述のライブ蒸留用ワークスペースを兼ねます。
- **L3（Host RAM。この上にある NVMe ストレージ層と HDD アーカイブ層は §5 の L4 / L5 です）:** `FNX_L2_DROP_HOST` により、L2 へ常駐済みのエキスパートが持つページロック済み Host コピーをレイヤー単位で解放します。ピーク RAM を抑えられ、大規模 MoE モデルでも 64 GB の Host RAM 環境に収められます。

各 GPU の役割配分は機種名のハードコードではなく、**実測したトポロジ**から自動決定します。各カードの PCIe 実効上限（上位ブリッジを含めた `gen.max` × `width.max`）と VRAM 帯域（`cuDeviceGetAttribute`、VRAM 消費ゼロ）を 5 軸ソルバーで評価するため、同じスクリプトのまま 2 枚 TP 構成にも 3 枚（L1＋L2 ブースター）構成にも対応できます。`install.sh --check` を実行すれば、ファイルを一切書き換えずに自動設計の結果だけを確認できます。

### 2. ライブ Read-Write 蒸留（`xmoe_rw` 内蔵）

Strata-TP の中核となる RW（読み書き）機能です。画像生成リクエストを外部の固定エンコーダへ任せるのではなく、**LLM の推論中に発生する隠れ状態を使って専用エキスパートをその場で育てます**。

- **隠れ状態タップ＆ウォームスタート:** 対象ターンごとに `h_pre`（プロンプト側の隠れ状態）、`h_post`（生成側の隠れ状態）、発火済みエキスパート一覧を軽量に記録します。頻度上位のエキスパート（最大 16 件の `warm_experts`）を引き継ぐことで、ゼロからのコールドスタートを避け、高速に立ち上げられます。
- **サービングを止めない L2 の退避と返却（`L2 demote` / `promote(mode="empty")`）:** テキスト生成を止めないまま補助 GPU の L2 バンクを一時的に退避（`L2 demote`）し、SDXL 条件翻訳の蒸留（Stage A-1）と描画を実行します。終了後は古い重みを戻さず空枠のまま返却（`promote(mode="empty")`）し、2Q スワップで自然に再充填します。再描画は必ず L2 退避区間内で実行し、VRAM 競合による OOM を防ぎます。
- **品質ゲートと発散ロールバック:** 母艦重みは Read-Only で保護し、育てたエキスパートはフォークプールで個別管理します。過学習の数値だけで判断するのではなく、held-out 評価（`delta_cos` など）と発散検知時のベストチェックポイント復元によって品質を保証します。
- **エキスパート単体出力（`teacher_blend = 0.0`）:** 十分育った段階では教師 CLIP を読み込まず、蒸留済みエキスパートだけで SDXL の条件ベクトルを生成します。

### 3. Progressive Re-render — 段階再描画による進化タイムラプス（既定 OFF）

`progressive_rerender` を有効にすると、長文（章立て）の執筆と並行してエキスパートが育っていく過程を、挿絵の変化としてそのまま可視化できます。

- **章ごとの非破壊リビジョン出力:** 各章の完了時点でエキスパート単体（`teacher_blend = 0.0`）による挿絵を出力し、学習が進んだ最新重みで過去章もまとめて再描画します（1 章後に `rev1`、2 章後に `rev2`、3 章後に `rev3`、4 章後に `rev4`）。
- **最終章後の継続蒸留:** 全章の執筆が終わったあとも、4 つのコサイン指標が目標値に達するまで（または時間・ステップ上限まで）蒸留を続け、全章を `final` として仕上げます。
- **単一フォーク・スロット固定:** 物語の最初から最後まで同じフォークとエキスパート枠を固定して引き継ぐため、章をまたいで学習成果がリセットされません。
- **元画像の保護と柔軟な切り替え:** 初期出力は上書きされず、4 章構成の完走時には計 18 枚（原画 4 枚＋リビジョン 14 枚）が保存されます。切り替えは WebUI のトグル（10 言語対応）、設定ファイル、リクエストパラメータ、環境変数のいずれからでも可能です。

### 4. 全エキスパートを 1 つのカタログで（既定 OFF・本機実測済み）

これまでエンジンはエキスパートについて 2 つの別情報を扱っていました。*常駐しているか*、そして *原本 GGUF のどこを切り出すか* です。`FNX_L4_CATALOG` の内側では、それを 1 つにまとめられます。**`tier_catalog` マニフェスト**は各行の配置先（NVMe の **128 MiB `.bank128` バンク** = L4、HDD アーカイブ = L5、または原本ファイル）を宣言し、1 枚の表が 48 層母艦モデルの **24,576 行**を起動時に解決します。バンクに置いた行は strided walk の代わりに **`pread` 1 回**で読め、`route_allows()` は hot route（Decode または Prefill batch）が HDD アーカイブへアクセスすることを fail-closed で拒否します。

- **バンク契約**（`engine/src/split/src/bank128.hpp`）: 128 MiB は不変、全バンクが CRC-64/XZ の検査値を運び、`.idx` が内容の名前（`GGUF_ROW`、または 3 つの delta タグのいずれか）を記録します。サイズ・dtype・quant・`crc`・幾何の不一致は劣化ではなく原本 GGUF へのフォールバックとして現れ、拒否として計上されます。
- **差分（デルタ）バンクをカタログの第一級エントリへ**（`FNX_DELTA_FROM_CATALOG`）: `LOWRANK_DELTA` / `ACTIVE_CHAN_DELTA` / `BITPLANE_SLICE` は自己完結した独立 asset として置かれ、同じマニフェストへ第一級エントリとして登録されます。そのため 1 つの `global_row` の上で、差分とフル行のバンクが所有権を争わずに共存できます。bit-plane asset は後方互換の `.idx` 拡張（`delta.scale` / `delta.unit`、`bank128.hpp:748-914`）で自身のスケールを持ち込み、メタ情報が欠落・非有限ならフル重み行へフォールバックします。
- **現在バンクを読んでいる経路:** L2 アリーナが領域を返して取り戻すとき（`FNX_L4_BANK_FILL`）、ゼロブートの Prefill stream slot（`FNX_ZERO_BOOT=1` + `FNX_L4_PF_BANK`）、帰化（採用）したエキスパートを書き込む枠（`FNX_L2_NATURALIZE` / `FNX_L2_NAT_DELTA`）、Prefill 1 パスが基底＋差分で運ぶ行（`FNX_PF_DELTA_FOLD` / `FNX_PF_DELTA_SWAP`）。
- **これらの Step が守った制約:** OFF のときは出荷時挙動と完全同一（メモリ確保 0・`stat` 呼び出し 0・ログ出力 0）、新規 pinned 領域 0、mlock 増 0、新規 CUDA stream / event 0、CUDA Graph 非接触。そして実際にバンクが宣言されるまで、`/v1/l2/status` は従来のキー集合を保ちます。

### 5. 5 階層と、回答の途中で行き先を読み直すカタログ

階層は 3 から 5 へ増え、各行の配置先を書き出すカタログは「起動時に確定して以後変わらない情報」ではなくなりました。

- **L1** は Dense 重み・Attention・Router を常駐させます。**L2** は補助 GPU 上のエキスパートアリーナで、128 MiB バンク単位で貸し出して回収します（`POST /v1/l2/demote` / `POST /v1/l2/promote`）。**L3** は Host RAM に加えて、SSD から 128 MiB チャンクを直接読む固定容量枠を持ち、追い出した分は書き戻し 0 で破棄します（`FNX_L6_DIRECT`、`FNX_L6_DIRECT_L3_MIB`、`FNX_L6_CUT`）。**L4** は CRC-64/XZ の検査値と内容名を記した `.idx` を伴う `.bank128` を置く NVMe ストレージ層です。**L5** は HDD アーカイブ層で、ここへのアクセスも hot route からは引き続き拒否されます。
- **稼働中のエンジンで配置カタログが更新されます**（`FNX_L4_CATALOG_RELOAD`）: `POST /v1/l4/catalog/reload` は quiet window の合間に新しい世代を差し込み、**すでに開いている L4 リースをそのまま引き継ぎます**。実測は `gen 1 -> 2`・`ledgers 1 -> 4`・`assets 12 -> 18`・`516 of 24,576` 行をバンクから供給・`carried 9`・`refused_ledgers 0` で所要 **4 ms**、生成結果は 1 バイトも変わりませんでした（`logs/tmp/gatec_step1/run/20261226-220811`）。
- **低頻度行は必要になると自分で昇格します**（`FNX_L5_STAGE` と quota / floor / rate / gate の子変数）: 発火した行は HDD アーカイブから NVMe 層への 128 MiB `.bank128` ステージングとしてキューに乗り、quota と LRU 退避の下で進行します。前述のリロード API が、その到着分を高速階層へ反映します。
- **アイドル時間は再量子化に使います**（`FNX_L6_IDLE_QUANT`、`FNX_L6_QUANT_CHUNK_MIB`、`FNX_L6_QUANT_TARGET`）: アイドル窓が行を再量子化して `.bank128` asset へ結晶化し、そのマニフェストを再起動待ちではなく同じリロード API へ渡します。

いずれも机上の空論ではありません。Step 5a / 5b / 5c は実機ゲートを `FAIL 0` で終え（`run/20261224-085704`、`run/20261224-130203`、`run/20261224-211049`）、Step 6a / 6b / 6c も同じでした（`PASS 45 / WARN 0 / FAIL 0`、`PASS 47 / WARN 1 / FAIL 0`、`PASS 57 / WARN 1 / FAIL 0`）。

### 6. 母艦が自動生成したアダプタで、任意の外部能力を帰化する

Step 7 以降、このエンジンを「オフローダ」と呼ぶことはできません。未知のモデル — 2 台目の LLM でも、専用コードを 1 行も持たない重みコンテナでも — が、上位階層がすでに扱える `.bank128` へ蒸留されるからです。**モデル固有の C++ も新規 kernel も 0** のままです。

- **ヘッダだけから作る構造ヒント。** [`tools/l7_hints.py`](tools/l7_hints.py) は GGUF の KV ブロックでも `.safetensors` のテンソル索引でも、そのヘッダだけを読んで停止します。**テンソル本体の読取は 0 byte**で、サイズとヘッダ索引バイトから決まる決定論的な指紋を付与します。未対応フォーマットのコンテナは **8 byte** 読んだ時点で拒否され、pickle も大容量読み込みも発生しません。閉じた既知軸辞書に無い軸は `unknown_axes` としてそのまま運ばれるため、未知のアーキテクチャはコード変更ではなくプロンプト側で扱う問題にとどまります。
- **1 本ではなくバンドル。** 外部能力は **1..N 本**のファイル集合として渡されます。一体型の 1 本でも、複数へ分散した組でも、GGUF と `.safetensors` の混在でも、同じスキーマで記述します。集合内の名前クラスタごとに固有指紋を持つ **node** になり、同じ部品を含む別のバンドルは同じ node を指します。本機実測では 4 本バンドル（9 node）と 9 本バンドル（22 node）が **9 node / 12,245,547,256 B** を共有し、後者は**再合成 0 回・再蒸留 0 回**で済みました。
- **母艦がアダプタコードを書きます。** [`tools/l7_synth.py`](tools/l7_synth.py) は 2 つの構造ヒントと固定ハーネス契約（8 フック・閉じた import 集合・エンジンが配置枠に置ける型名）を 1 つのプロンプトにまとめ、稼働中の母艦（同じエンジンの stage、`/v1/chat/completions` 越し。本番ポートを使うのは opt-in 時）へアダプタ Python を依頼します。生成結果は AST lint（[`tools/l7_scaffold.py`](tools/l7_scaffold.py): 許可 import・禁止属性・import 時に実行しないこと）を通過したうえで、**cgroup 内の別プロセス** — 2 GiB・90 s — が極小テンソルで 18 項目の dry-run を実行します。失敗は違反内容そのまま返り、**最大 3 ラウンド**で修復されなければその組は拒否され、どこにも 1 枚も書きません。キャッシュは `(mother fingerprint, node fingerprint, scaffold version)` を鍵に管理されるため、教本テキスト（prose）を書き換えても再推論は発生しません（追加推論コストゼロ）。2 回目の呼び出しは **`ask_calls 0`** で 0.004 s でした。
- **刻印された結晶を、サービング中に編入する。** [`tools/l7_distill.py`](tools/l7_distill.py) はドナーを母艦自身のエキスパート幾何へ畳み込み、再量子化して `.bank128` と `.idx` をアトミックに書き込みます。`model_id` には母艦のダイジェスト（`@mf<16 hex>`、`engine/src/split/src/l7_adopt.hpp:66`）**と** node 固有の配置 ID（`<base>-<node 16 hex>@mf<mother 16 hex>`、`tools/l7_distill.py:1190`）が入るため、**4 台帳の同時読み込みも `refused_ledgers 0`** で通ります。別の母艦に刻まれたバンクは fail-closed で拒否されます。
- **同じ 128 MiB 制約の内側で。** [`tools/l7_bundle.py`](tools/l7_bundle.py) はバンドルの依存関係を DAG へ解き、3 分岐のいずれかを選びます — 全体が帰化済み / 前段が帰化済み / cold start（`tools/l7_bundle.py:75`）。`max_tier` は **L2** なので、帰化した外部モジュールが L1 forced 台帳へ書くことはなく（実 handshake **42 回**で **L1 forced 書込 0**）、階層が用意できる容量枠より大きい node は 128 MiB チャンクへ分割して流し、各チャンクの直後に page cache を破棄します。128 MiB を超える単一テンソルはさらに内部で分割され（**263,192,576 B を 2 unit**、中断して unit 1 から再開）、進捗 90 % 未満の処理はチェックポイントし、次の quiet window で再開します。

3 つのサブステップはいずれも専用のランナーモードを持ち、すべて本機の実機ゲートを通過しました。

| Step | Gate C run | 合否 | engine 差分 |
|---|---|---|---|
| 7a — 契約・サンドボックス・受け入れゲート | `run/20261225-230800` | **PASS 51 / WARN 0 / FAIL 0** | `l7_adopt.hpp`（470 行）に host 専用のデスクトップツールとテスト 12 本を追加、結線は `engine/src/split/CMakeLists.txt:241` と `:266`。**出荷 `strata-split-2` の translation unit 増 0** |
| 7b — 母艦がアダプタを合成し、蒸留して結晶化する | `run/20261226-140441` | **PASS 66 / WARN 3 / FAIL 0** | なし（差分 0 行） |
| 7c — 4 検体を 1 つのハーネスで | `run/20261226-220811` | **PASS 87 / WARN 5 / FAIL 0** | なし（差分 0 行） |

`cuobjdump --dump-resource-usage -arch sm_75` は基準に対して依然 **差分 0 行**、出荷 `engine/strata-split-2-sm75` は依然 `443db65350dbde071a851c9350f419be` です。

## 統合モノレポ構成 — 1 リポジトリにすべての層

```text
Strata-tp/
  engine/          C++ / CUDA — 128 MiB バンク単位で統一した 5 階層エンジン
                   （L1 TP / L2 アリーナ / L3 Host + SSD 直結枠 / L4 NVMe の .bank128 / L5 HDD アーカイブ）
  terminal/serve/  HTTP + SSE サーバ、L2 リース制御、配置カタログのリロード API、WebUI（10 言語対応）
  xmoe_rw/         Read-Write 蒸留エンジン（git subtree 統合・フォークプール・段階再描画）
  tools/           Step 7 の土台 — l7_hints / l7_artifact / l7_scaffold / l7_synth / l7_distill / l7_bundle —
                   と、公開ページ・release manifest・capability table を検証する検査群
  scripts/tp/      汎用インストーラ、ランチャー、トポロジ自動配置ソルバー
  docs/            各種ガイド・ハードウェア資料・Step 0〜7 の設計記録・退避した本家 README（docs/UPSTREAM_README.md）
```

別リポジトリを個別にクローンする必要はありません。`terminal/serve/` と `xmoe_rw/` は NDJSON パイプ経由で疎結合に連携するため、サーバ本体は `torch` を直接 import せず、RW 機能を使わない環境でも余計な依存は発生しません。

Step 7 の土台は、その隣に `tools/` として素の Python で置いてあります。ヘッダだけから読む構造ヒント抽出、128 MiB スライス対応のアチファクトリーダ、lint と cgroup サンドボックス、アダプタ合成ループ、蒸留、バンドルスケジューラで構成され、そのテストは `CUDA_VISIBLE_DEVICES=""` のまま CPU だけで実行できます。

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
| Host ピン留め領域の解放（`L2_DROP_HOST`） | 1 ランあたり **5.14–5.26 GiB** 削減 |
| アーキテクチャ別 Prefill Tier 最適化 | `tier compute` 約 1,912 ms → **279 ms** |
| ハードニング後の安定性再実測（`9a6c44e88`） | **81.28 tok/s**（推奨設定）/ `L2_2Q=1` 時 81.45 tok/s、Xid / segfault / OOM **0 / 0 / 0** |

**Read-Write 側の回帰検証（CPU のみの検証を含む: `CUDA_VISIBLE_DEVICES=""`・API キーなし）**

| 検証内容 | 結果 |
|---|---|
| Xid 13 の根治（2 枚の 2080 Ti で失効した UVA 参照を停止、`3e77df812`） | デスクトップテスト 10 項目 PASS、`-Wall -Wextra` 警告 0、`healed_total = 21`、`unnameable_total = 0`、`cuobjdump -arch sm_75` **バイト完全一致**（Decode カーネルのレジスタ変動ゼロ） |
| L2 空返却モード `promote(mode="empty")`（`67115c5a2`） | `terminal/serve/test_l2_tier.py` で両方の返却モードを E2E 検証済み |
| 段階再描画 4 章完走の検証（`83bfaeeb7`） | `frames total=18`（原画 4＋リビジョン 14）、全リビジョンが単一フォーク `F00002`・`teacher_blend = 0.0`、全返却が `mode="empty"` |
| L2 退避区間内で再描画を保証（`fd8c55dff`） | serve 6 モジュール **208 OK**（1 skip、69.458 s）、4 章の進行に対する `demote`/`promote` 5 往復の整合を確認 |
| スロット固定とリターゲット耐性（`2e852d341`） | `xmoe_rw` 17 モジュール **264 OK**（213.242 s） |

## opt-in 階層制御 - 実装済み・実機検証済み・それでも既定 OFF

この節の説明は、意図的に 3 分類へ分けてあります。**(1)** 何も設定しなければエンジンは従来どおり動き、以下の全変数が OFF のため `/v1/l2/status` 契約・カーネル構成・出荷バイナリは無変更です。**(2)** opt-in の階層パスが何をするかは本機で実測し、[`docs/step0_to_step4_commit_report.md`](docs/step0_to_step4_commit_report.md) に、Step 5 〜 7 の分は *ドキュメント一覧* へ結んだ設計記録に記録しました。**(3)** 構想だけのものは *Planned / Roadmap* 配下に置き、実装していません。
以下の `logs/tmp/...` は本リポジトリの外側へ置いた検証ランの名前です。そこに載った数値はすべて上のレポート本文へ転記してあります。

| ノブ | 既定値 | ON にする内容 |
|---|---|---|
| `FNX_LOAD_TRACE` | OFF | 起動プロファイラ: `fnx: loadtrace: <phase> <ms> ms (cumulative <ms> ms)`、17 地点 |
| `FNX_ZERO_BOOT` | OFF | エキスパート枠を空にして起動し、本体は最初に要求された時点でファイルから読み込む |
| `FNX_L4_CATALOG` | 未設定 | 起動時に `tier_catalog` マニフェストを読む: 24,576 行の解決表、L5（hdd）は両 hot route で拒否 |
| `FNX_L4_BANK_FILL` | OFF | L2 アリーナが解決済み行を `.bank128` から読む - `pread` 1 回、mutex の外で実行 |
| `FNX_L4_PF_BANK` | OFF | Prefill pass の stream slot が母艦 GGUF の代わりに `.bank128` から読む |
| `FNX_DELTA_FROM_CATALOG` | OFF | 差分バンク（3 タグ）が帰化と Prefill fold を手書き台帳ではなくマニフェストから解決する |
| `FNX_L2_NATURALIZE`, `FNX_L2_NAT_DELTA` | OFF | 帰化（採用）したエキスパートを L1 枠へ配置し、帰化済みの行は基底＋差分で再構成できる |
| `FNX_PF_DELTA_FOLD`, `FNX_PF_DELTA_SWAP` | OFF | ストリームで運ぶ行を基底＋差分で届け、結果が書かれる場所で自身を加算する |
| `FNX_L4_CATALOG_RELOAD` | OFF | quiet window の合間に配置カタログを読み直す（`POST /v1/l4/catalog/reload`）。すでに開いている L4 リースを新しい世代へ引き継ぐ |
| `FNX_L5_STAGE`（＋ `_QUOTA_MIB` / `_FLOOR_MIB` / `_KBPS` / `_GATE`） | OFF | 発火駆動で 128 MiB `.bank128` を HDD アーカイブ（L5）から NVMe 層（L4）へステージする。quota と LRU 退避の下で動く |
| `FNX_L6_DIRECT` / `FNX_L6_DIRECT_L3_MIB` / `FNX_L6_CUT` | OFF | SSD の原本を 128 MiB 仮想バンクで直接読む制御、固定の L3 容量枠（`0` は枠なし）、HDD アーカイブのバンク化 |
| `FNX_L6_IDLE_QUANT`（＋ `_QUANT_CHUNK_MIB` / `_QUANT_TARGET`） | OFF | アイドル窓が行を再量子化して `.bank128` へ結晶化する。`target=delta` はまだ拒否 |
| `FNX_L7_ADOPT` / `FNX_L7_MOTHER_FINGERPRINT` / `FNX_L7_SIGNATURE_STRICT` / `FNX_L7_MAX_BANKS_PER_TICK` | OFF | 帰化したバンクの受け入れゲート: この run が宣言した母艦刻印を持つものだけを受け取り、1 quiet tick が扱うのは結晶 2 枚まで |

いずれも単一の変数で制御します。`0`・不正な値・未設定のいずれでも従来の挙動が残ります。階層パスは pinned RAM を確保せず、mlock を増やさず、CUDA stream / event を開かず、CUDA Graph を書き換えません。

| Gate | 実測した内容 |
|---|---|
| Gate A（デスクトップ検証、`CUDA_VISIBLE_DEVICES=""`） | C++ テストバイナリ 45 本中 **44 pass**（`card_check_test` のみ GPU カードが必須の既知 fail）、`build_diag_total=0`。Python 9 スイート 302 tests rc=0。Gate C ランナー自身の `mock/mock_check.sh` も **261** 判定で一致 |
| Gate B（出荷バイナリ非接触） | 増分 `build_sm75` が rc=0・**警告 0**。`cuobjdump --dump-resource-usage -arch sm_75` は **3,542 シンボルすべて差分 0 行**。ELF は `sm_75 34 / sm_120 35 / sm_120a 1`。差分 kernel は `k_delta_apply` / `k_delta_apply_chan` / `k_delta_apply_plane` のみ |
| Gate C（実機、`logs/tmp/gatec_step1/run/20261223-210851`） | **PASS 107 / WARN 16 / FAIL 0**、`Xid 0`、バンク **48/48 active**、本番 `8010 /health=200`、出荷バイナリ `7eb606540e4b51cf0e62c7dc9229582f` 無傷 |

| 実測値（opt-in） | 結果 |
|---|---|
| `.bank128` が供給したアリーナ行 | 2 枚 `promote` 中央値 **724.6 ms → 672.3 ms**。全 47 枚の手動復元は OFF 14,775.1 ms / ON 16,840.0 ms で、うち **1,799 ms** はエンジンがログに出力したバンク処理分 |
| `.bank128` が供給した Prefill stream slot（`FNX_ZERO_BOOT=1`） | **11 個のバンクファイルから 1,015 行 / 2,030 slice / 2,577.15 MiB**、エラーによる拒否 0、`rows + GGUF == streamed` 完全一致、`VmSwap` **5,385,968 kB → 2,436,008 kB**。ただし充填ループが単一スレッドのため、1,794 tok プロンプトは **+9,962.7 ms**（WARN） |
| マニフェストから読んだ差分バンク | 手書き台帳と **18 フィールド**一致、帰化 `held / already / no_room / refused = 15 / 33 / 0 / 0`、定常パスの往復量は **21,188 MiB**（plain 経路は 21,242 MiB）、HDD アーカイブ上の delta 12 行は両 hot route で拒否 |
| mutex の外へ移したバンク読み込み | 実在する 11 バンクを対象にしたデスクトップベンチ: 8 スレッドで **mutex あり 415 MiB/s / なし 2,643 MiB/s**、cold は 1 スレッド 202.7 MiB/s / 4 スレッド 373.8 MiB/s（`logs/tmp/s4j_io_bench.txt`） |
| `FNX_ZERO_BOOT=1` での起動 | 本機で **27.5 s** 起動完了（全エキスパート積載に対して）。ただし対応バンクが揃うまでは、発火済みエキスパートごとにファイルを読む cold decode 経路を通ります |

## クイックスタート（1 クローン完結）

```bash
git clone https://github.com/uta-kei02/Strata-tp.git && cd Strata-tp
./scripts/tp/install.sh     # ハードウェア診断 → strata-tp.conf 生成 → エンジンビルド → venv 構築
nano strata-tp.conf         # MODEL / MTP / TOKENIZER / PACK のパスを設定
./scripts/tp/run.sh         # 事前チェック → メモリ保護設定 → サーバ起動
```

ビルド前に配置案だけを確認したい場合は `./scripts/tp/install.sh --check` を実行してください（ディスクを変更せず、各 GPU の役割とメモリ予算を表示します）。また `./scripts/tp/run.sh --dry-run` で、サーバへ渡される実際の設定を確認できます。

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

WebUI から切り替える場合は、画像設定パネル内の **progressive re-render** トグルを ON にしてください（設定はブラウザに保存され、各リビジョンは元画像を消さずに下へ追加表示されます）。

| 設定キー（config `xmoe_rw_*` / env `XMOE_RW_*`） | 既定値 | 役割 |
|---|---|---|
| `progressive_rerender` | `false` | 執筆と並行して連続蒸留し、過去章を非破壊で再描画する |
| `post_chapter_continue` | 段階再描画 ON 時は `true` | 最終章完了後も継続蒸留を行う |
| `final_target_score` | `0.90` | 最終出力（`final`）前に到達目標とする 4 種のコサイン類似度 |
| `post_chapter_budget_s` | `180.0` | 最終章後の継続蒸留における最大実行時間（秒） |
| `post_chapter_max_steps` | `800` | 最終章後の継続蒸留における最大ステップ数 |
| `post_chapter_rel_mse_ceiling` | `0.25` | 目標達成時に同時に満たすべき相対条件誤差の上限 |

主なワーカーコマンドとして、記憶済みシーンを最新重みで再描画する `rerender_chapters` と、蓄積シーンで追加学習してから再描画する `post_chapter_evolve` を備えています。

## ロードマップ（Planned / Roadmap）

以下は構想・設計中の項目です。実装済みと誤解されないよう、各項目の中でスイッチの内側にある部分と未実装の部分を分けて明示します。

- **育てたエキスパートをデータとして出荷する（フル重み行は稼働中、差分は意図的に拒否のまま）:** 帰化したエキスパートを L1 枠へ配置し（`FNX_L2_NATURALIZE`）、行を基底＋差分で運び（`FNX_PF_DELTA_FOLD` / `FNX_DELTA_FROM_CATALOG`）、アイドル窓が行を再量子化して NVMe ストレージ層へ `.bank128` として結晶化し（`FNX_L6_IDLE_QUANT`）、稼働中のエンジンがサービング中に現れたマニフェスト項目をそのまま編入する（`FNX_L4_CATALOG_RELOAD`）ところまで実装済みです。**未実装**は、6b が意図的に拒否している `FNX_L6_QUANT_TARGET=delta`（`engine/src/split/src/l6_idle.hpp:42`）と、使い終わったあとのエキスパートを LoRA へ折り込む工程です。
- **母艦 MoE 自身を段階的に解体する（ゼロブート・動くカタログ・段階的な読み込みは実装済み、解体は未実装）:** `FNX_ZERO_BOOT` は本機で **27.5 s** の起動完了を実測済みで、全エキスパート枠が空のまま、発火した行が HDD アーカイブの行を SSD 上のバンクへステージし（`FNX_L5_STAGE`）、再起動なしに配置カタログが読み直されます（`POST /v1/l4/catalog/reload`）。**未実装**は、母艦モデルから 1 エキスパートずつ退役させる運用と、クラスタ一括読み込みへ切り替える動的しきい値 3 です。
- **Dense な画像生成コアを内側へ取り込む（受け入れ契約は汎用、取り込みは未着手）:** Step 7c では、単一ファイルのマルチコンポーネントコンテナに構造ヒントを与え、その node の 1 つにアダプタを書かせて結晶化させました。外部コンポーネントを受け取る経路は「それがどのモデルか」を問いません。**未実装**なのはコアの段階的量子化と部分 MoE 化で、描画コアは現時点でも別置きの変更不可なかたまりです。

## ドキュメント一覧

| 内容 | リンク |
|---|---|
| 異種並列・L2 Tier・環境変数・ベンチマーク履歴 | [`README_tp_opt.md`](README_tp_opt.md) / [`README_tp_opt.en.md`](README_tp_opt.en.md) |
| `xmoe_rw` Read-Write 蒸留サブシステム詳細 | [`xmoe_rw/README.md`](xmoe_rw/README.md)、[`xmoe_rw/docs/`](xmoe_rw/docs) |
| Step 0 - 4e コミット別開発レポート（何を載せ、何を測ったか） | [`docs/step0_to_step4_commit_report.md`](docs/step0_to_step4_commit_report.md) |
| 階層設計書 - 統一バンク / 差分バンク / カタログ | [`docs/step1_unified_128m_bank_design.md`](docs/step1_unified_128m_bank_design.md)、[`docs/step2_delta_naturalize_design.md`](docs/step2_delta_naturalize_design.md)、[`docs/step3_delta_fold_design.md`](docs/step3_delta_fold_design.md)、[`docs/step4_unified_bank_catalog_design.md`](docs/step4_unified_bank_catalog_design.md) |
| Step 5 - 7 設計記録 - 配置カタログのリロードとステージング / アイドル結晶化 / 外部能力の帰化 | [`docs/step5_dynamic_catalog_staging_design.md`](docs/step5_dynamic_catalog_staging_design.md)、[`docs/step6_idle_quant_and_heterogeneous_routing_design.md`](docs/step6_idle_quant_and_heterogeneous_routing_design.md)、[`docs/step7_heterogeneous_distillation_and_naturalization_design.md`](docs/step7_heterogeneous_distillation_and_naturalization_design.md) |
| ベースエンジン（モデル・ハードウェア・基本ガイド） | [`docs/`](docs)、[`docs/MODELS.md`](docs/MODELS.md) |
| 退避した本家 Strata の元 README | [`docs/UPSTREAM_README.md`](docs/UPSTREAM_README.md) |
| 技術リファレンス（エージェント・開発者向け） | [`AGENTS.md`](AGENTS.md) |

## クレジット & ライセンス

Strata-TP は **[Niko1221/Strata](https://github.com/Niko1221/Strata)** をベースとしたフォークです。再実装ではなく upstream の履歴を維持したまま拡張を積み上げており、土台となる優れた推論エンジンを開発・公開している本家作者およびコミュニティに深く感謝します。本家 Strata の元 README は [`docs/UPSTREAM_README.md`](docs/UPSTREAM_README.md) に、本家のスポンサー・サポーター案内は [SUPPORTERS.md](SUPPORTERS.md) にそのまま保存しています。

本フォークの拡張実装・検証スクリプト・ドキュメントは、実機検証を重ねながら AI との協働開発によって構築されています。

ライセンス: [MIT License](LICENSE)
