# Strata-TP

**Transformer Parallel & Read-Write (RW) — ローカルで動く Read-Write AI ランタイム: 5 階層メモリを 128 MiB 仮想バンク規格で統一し、サービングを止めずに重みの配置カタログを更新し、未知のモデルも母艦モデル自身が自動生成した蒸留アダプタで取り込めます**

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

Strata-TP は、**世代の異なる複数の GPU で 1 つのモデルを動かすテンソル並列（Tensor Parallel）拡張**として始まりました。現在では「マルチ GPU」や「オフローダ」という言葉では説明しきれない働きをします。

- **5 階層メモリを 128 MiB 仮想バンク規格で統一** — L1（VRAM 常駐）／ L2（補助 GPU の動的エキスパート階層）／ L3（Host RAM）／ L4（CRC-64/XZ 検査値付き `.bank128` を置く NVMe ストレージ層）／ L5（HDD アーカイブ層）までを同じ扱いにしました。階層間の受け渡しは例外なく **128 MiB の仮想バンク**で、hot パスの役割分担は機種名のハードコードではなく **実測したトポロジ**から決めます。
- **配置カタログをサービング中に更新** — `POST /v1/l4/catalog/reload` は 24,576 行の配置カタログを **4 ms** で新しい世代へ切り替えます。すでに開いている **L4 リースはそのまま引き継がれる**ため、生成結果は 1 バイトも変わりません。
- **任意の外部能力の帰化（Step 7）** — 稼働中の母艦モデルが、対象コンテナの **ヘッダだけ**を読んで構造ヒントを引き出し、蒸留アダプタ（ブリッジコード）の Python を自動生成します。生成されたコードは **cgroup で隔離した別プロセス**で lint と 18 項目の dry-run を通過し、そこで得た `.bank128` バンク（以下では「結晶」と呼びます）を、同じリロード API 経由でエンジンを止めずにカタログへ組み込めます。1 個の GGUF でも 1 個の `.safetensors` でも、N 本へ分散したバンドルでも、**モデル固有の C++ は 0 行**のまま同じ共通パイプラインで処理できます。
- **推論と並走するライブ Read-Write 蒸留** — 同梱の `xmoe_rw` がテキスト生成と並行して新しいエキスパートを育成し、最終的には教師なしで画像を描くところまで進みます。

母艦モデルの重みは Read-Only のまま保護されます。**更新・拡張されるのは母艦モデルと外部機能をつなぐインターフェース側**で、これらの処理はすべてサービングを止めずに実行されます。

## 一目でわかる実測値（本機）

**検証環境:** カスタム RTX 2080 Ti 22 GB ×2（`sm_75`、PCIe Gen3 x4、NVLink）＋ RTX 5070 12 GB（`sm_120`）。L1 テンソル並列を 2080 Ti 2 枚、L2 アリーナを 5070 に配置し、Host RAM は 64 GB 搭載（`/proc/meminfo` 上の値は `MemTotal = 61.52 GiB`）。
以下はすべて本機での実測値で、他の環境では別の値になります。

| 項目 | 実測値 |
|---|---|
| Decode 生成速度（6 ラウンド平均） | **84.11 tok/s**（ピーク 89.5 tok/s） |
| Prefill 速度（10K トークン級・Cold） | **1,432.3 tok/s** |
| エキスパート枠を空にして起動（`FNX_ZERO_BOOT=1`） | **27.5 s**。加えて 1 ランあたり **5.14–5.26 GiB** の Host ピン留め領域を返却 |
| 2Q エキスパートスワップ | `commit_us = 0.28 ms`、`bad = 0` |
| サービング中のカタログ再読み込み | **4 ms** — `gen 1 -> 2`・`ledgers 1 -> 4`・`assets 12 -> 18`・`516 of 24,576`（24,576 行中 516 行）をバンクから供給・`carried 9`・`refused_ledgers 0` |
| 専用コードを持たないコンテナの取り込み | **モデル固有 C++ 0 行**。4 検体（語彙もエキスパート幾何も異なる LLM 2 種・一体型 `.safetensors` 1 本・4 本と 9 本のバンドル）を、母艦が自動生成し cgroup で隔離したサンドボックスで検証したアダプタで通し、共通の `scaffold_version 1.1.3.1` を記録しました |
| バンドル間の共通コンポーネント再利用 | **9 node / 12,245,547,256 B** を**再合成 0 回・再蒸留 0 回**で再利用。既知 node への 2 回目の呼び出しは `ask_calls 0`（**0.004 s**） |
| 帰化モジュールの配置階層上限（L1 保護） | 実際の `L2DEMOTE` / `L2PROMOTE` handshake **42 回**すべてで `max_tier = L2` を維持し、**L1 forced 台帳への書込 0** |
| 128 MiB バンクを超える単一テンソル | `263,192,576 B` を **2 unit** に分割して読み、1 unit で中断 → `resumed_from 1` で再開。未対応フォーマットのコンテナは **8 byte** 読んだ時点で拒否 |
| 安定性 | Xid / segfault / OOM **0 / 0 / 0**。Step 5a 〜 7c の実機検証ゲートはすべて **`FAIL 0`** で完走。出荷バイナリの translation unit 増 **0**、`cuobjdump --dump-resource-usage -arch sm_75` は**差分 0 行** |
| 安全性・既定挙動 | 追加機能はすべて**既定 OFF**。`install.sh --check` は 1 バイトも書き込む前に、本機の GPU 役割分担とメモリ予算を出力します |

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
    PIN["SSD から直接読む固定容量プール<br/>ピン留めコピーはロード後に返却"]
  end
  subgraph L4["L4 — NVMe ストレージ層"]
    BANK[".bank128 + .idx<br/>全バンクに CRC-64/XZ 検査値"]
  end
  subgraph L5["L5 — HDD アーカイブ層"]
    PLAT["低頻度の行（hot route からのアクセスは不可）"]
  end
  DENSE -- route --> EXP
  EXP <-. "L2DEMOTE / L2PROMOTE（ok でなければ stream_only）" .-> PIN
  PIN --> BANK
  BANK <-. "トリガ駆動のステージング（L5 -> L4）" .-> PLAT
  TOK -. "tap: h_pre / h_post" .-> RWG
  RWG <-. "promote(mode=empty)" .-> EXP
  CAT["tier_catalog — 24,576 行のエキスパート配置マップ"] -. "起動時に 1 度だけ読込" .-> BANK
  CAT == "POST /v1/l4/catalog/reload — 4 ms・リース引き継ぎ・再起動なし" ==> EXP
  NEW["未知のモデル / コンテナ<br/>ヘッダのみから構造ヒントを抽出 → 母艦が蒸留アダプタを自動生成<br/>cgroup サンドボックスで検証 → .bank128 へ格納"] -. "Step 7: 同じリロード API で<br/>エンジンを止めずに組み込み" .-> CAT
```

## なぜ Strata-TP なのか — 一般的な Read-Only 階層オフロードとの違い

従来の Read-Only な 3 階層オフロードエンジン（GPU / RAM / SSD）が解決するのは、「VRAM に収まらない静的モデルをどう動かすか」の 1 点だけです。Strata-TP はそれに加えて、以下の 3 つの課題も **サービングを止めずに** 解決します。

| 比較項目 | 一般的な Read-Only 階層オフロード | **Strata-TP** |
|---|---|---|
| 重みと階層 | 3 階層へ静的にミラー配置（内容は変化しない） | **5 階層（L1〜L5）を 128 MiB バンク仕様で統一**。全バンクが CRC-64/XZ の検査値と内容名を記した `.idx` を持ちます。サイズや検査値の不一致を検知した場合は、破損したデータを使わずに安全な原本ファイルへフォールバックして出力破綻を防ぎ、拒否件数として記録します |
| GPU 構成 | 同種 GPU の同一動作を前提 | **別世代 GPU を実測値で配置**。各カードの PCIe 実効上限と VRAM 帯域を 5 軸ソルバーに入力して役割を決めるため、アーキテクチャの違う空きカードも「2 枚目のコピー」ではなくエキスパート階層として使えます |
| 専用コードを持たないモデルの追加 | 専用実装 → 再ビルド → 再起動 | **母艦がヘッダだけを読んで蒸留アダプタを自動生成し、cgroup で隔離したサンドボックスがそれを検証し、4 ms のリロードで `.bank128` をカタログへ組み込みます**。別のバンドルで既に帰化済みの部品は再合成されず、そのまま再利用されます |
| 導入後のモデル | 配布時の重みのまま固定 | **`xmoe_rw` が生成中に新しいエキスパートを蒸留**し、アイドル時間帯（推論の合間）に行を再量子化して `.bank128` へ格納します。育成したエキスパートは最終的に `teacher_blend = 0.0` で自ら画像を描きます |
| 安全な導入 | リリースノートへの信頼 | `install.sh --check` は設定を書き込む前に、各 GPU の役割と本機のメモリ予算を表示します。追加機能はすべて既定 OFF で、`strata-tp.conf` を削除するだけで完全に取り除けます |

### 1. 異種 Transformer 並列 — L1 / L2 / L3 の役割分担

すべての GPU へ均等に処理を配るのではなく、各ハードウェアの特性に合わせて役割を割り当てます。この L1 / L2 / L3 が hot パスの基本形です。後から追加した L4（NVMe ストレージ層）と L5（HDD アーカイブ層）については §5 を参照してください。

- **L1（常駐コア・テンソル並列）:** Dense 重み・Attention・Router を担当します。同世代 GPU は NVLink や RCCL、あるいは GPU を空回りにしない `futex` 待機を併用した CPU 混成並列で束ねます。
- **L2（異種 GPU のキャッシュ兼ワークスペース）:** 別世代の PCIe GPU をエキスパート専用階層として切り離します。Decode 用アリーナ、各世代アーキテクチャに最適化した Prefill 加算パス（`sm_120` では `HMMA.16816.F32` を使用）、2Q スワップキュー、さらに後述のライブ蒸留用ワークスペースを兼ねます。
- **L3（Host RAM。下位の NVMe 層・HDD 層にあたる L4 / L5 は §5 を参照）:** `FNX_L2_DROP_HOST` により、L2 へ常駐済みのエキスパートが持つページロック済みの Host コピーをレイヤー単位で解放します。ピーク RAM を抑えられ、大規模 MoE モデルでも 64 GB の Host RAM 環境に収められます。

各 GPU の役割配分は機種名のハードコードではなく、**実測したトポロジ**から自動決定します。各カードの PCIe 実効上限（上位ブリッジを含めた `gen.max` × `width.max`）と VRAM 帯域（`cuDeviceGetAttribute`、VRAM 消費ゼロ）を 5 軸ソルバーで評価するため、同じスクリプトのまま 2 枚 TP 構成にも 3 枚（L1＋L2 ブースター）構成にも対応できます。`install.sh --check` を実行すると、ファイルを一切書き換えずに自動設計の結果だけを確認できます。

### 2. ライブ Read-Write 蒸留（`xmoe_rw` 内蔵）

Strata-TP の中核となる RW（読み書き）機能です。画像生成リクエストを外部の固定エンコーダへ任せるのではなく、**LLM の推論中に発生する隠れ状態を使って専用エキスパートをその場で育成します**。

- **隠れ状態の記録とウォームスタート:** 対象ターンごとに `h_pre`（プロンプト側の隠れ状態）、`h_post`（生成側の隠れ状態）、そのターンで選択されたエキスパートの一覧を軽量に記録します。頻度上位のエキスパート（最大 16 件の `warm_experts`）を引き継ぐことで、ゼロからのコールドスタートを避け、高速に立ち上げられます。
- **サービングを止めない L2 の退避と返却（`L2 demote` / `promote(mode="empty")`）:** テキスト生成を止めないまま補助 GPU の L2 バンクを一時的に退避（`L2 demote`）し、SDXL 条件翻訳の蒸留（Stage A-1）と描画を実行します。終了後は古い重みを戻さず空枠のまま返却（`promote(mode="empty")`）し、2Q スワップで自然に再充填します。再描画は必ず L2 を退避した区間内で実行し、VRAM 競合による OOM を防ぎます。
- **品質ゲートと発散時のロールバック:** 母艦重みは Read-Only で保護し、育成したエキスパートはフォークプールで個別管理します。過学習の数値だけで判断するのではなく、held-out 評価（`delta_cos` など）と、発散を検知した際のベストチェックポイント復元によって品質を保証します。
- **エキスパート単体での出力（`teacher_blend = 0.0`）:** 十分育った段階では教師 CLIP を読み込まず、蒸留済みエキスパートだけで SDXL の条件ベクトルを生成します。

### 3. Progressive Re-render — 段階再描画による進化タイムラプス（既定 OFF）

`progressive_rerender` を有効にすると、長文（章立て）の執筆と並行してエキスパートが育っていく過程を、挿絵の変化としてそのまま確認できます。

- **章ごとの非破壊リビジョン出力:** 各章の完了時点でエキスパート単体（`teacher_blend = 0.0`）による挿絵を出力し、学習が進んだ最新重みで過去章もまとめて再描画します（1 章後に `rev1`、2 章後に `rev2`、3 章後に `rev3`、4 章後に `rev4`）。
- **最終章のあとも蒸留を継続:** 全章の執筆が終わったあとも、4 つのコサイン指標が目標値に達するまで（または時間・ステップの上限まで）蒸留を続け、全章を `final` として仕上げます。
- **単一フォーク・スロット固定:** 物語の最初から最後まで同じフォークとエキスパート枠を固定して引き継ぐため、章をまたいで学習成果がリセットされません。
- **元画像の保護と柔軟な切り替え:** 初期出力は上書きされず、4 章構成を完走すると計 18 枚（原画 4 枚＋リビジョン 14 枚）が保存されます。切り替えは WebUI のトグル（10 言語対応）、設定ファイル、リクエストパラメータ、環境変数のいずれからでも可能です。

### 4. 全エキスパートを 1 つの配置カタログで管理（既定 OFF・本機実測済み）

これまでエンジンは、エキスパートについて 2 つの異なる情報を個別に扱っていました。*常駐しているか*、そして *原本 GGUF のどこを切り出すか* です。`FNX_L4_CATALOG` を有効にすると、これを 1 つのカタログへまとめられます。**`tier_catalog` マニフェスト**は各エキスパート行の配置先（NVMe の **128 MiB `.bank128` バンク** = L4、HDD アーカイブ = L5、または原本ファイル）を宣言し、1 枚の表で 48 層の母艦モデルにある **24,576 行**を起動時に解決します。バンクへ配置した行は strided walk の代わりに **`pread` 1 回**で読み込めます。`route_allows()` は、hot route（Decode または Prefill batch）が HDD アーカイブへアクセスしようとする場合は fail-closed で拒否します。

- **バンク仕様**（`engine/src/split/src/bank128.hpp`）: 128 MiB は固定です。全バンクが CRC-64/XZ の検査値を保持し、`.idx` が内容の名前（`GGUF_ROW`、または 3 つの delta タグのいずれか）を記録します。サイズ・dtype・quant・`crc`・幾何構成の不一致を検知した場合は、そのデータをそのまま使わずに原本 GGUF へフォールバックし、拒否として記録します。
- **差分（デルタ）バンクをカタログの第一級エントリへ**（`FNX_DELTA_FROM_CATALOG`）: `LOWRANK_DELTA` / `ACTIVE_CHAN_DELTA` / `BITPLANE_SLICE` は自己完結した独立 asset として置かれ、同じマニフェストへ第一級エントリとして登録されます。そのため 1 つの `global_row` 上で、差分とフル行のバンクが競合せず共存できます。bit-plane asset は後方互換の `.idx` 拡張（`delta.scale` / `delta.unit`、`bank128.hpp:748-914`）で自身のスケールを持ち込み、メタ情報が欠落している場合や非有限値の場合はフル重み行へフォールバックします。
- **現在バンクを読み込んでいる経路:** L2 アリーナが領域を返して取り戻すとき（`FNX_L4_BANK_FILL`）、ゼロブート時の Prefill stream slot（`FNX_ZERO_BOOT=1` + `FNX_L4_PF_BANK`）、帰化（採用）したエキスパートを書き込む枠（`FNX_L2_NATURALIZE` / `FNX_L2_NAT_DELTA`）、1 回の Prefill で基底＋差分として転送する行（`FNX_PF_DELTA_FOLD` / `FNX_PF_DELTA_SWAP`）。
- **Step 1〜4 で守ってきた制約:** OFF のときは出荷時挙動と完全同一（メモリ確保 0・`stat` 呼び出し 0・ログ出力 0）、新規 pinned 領域 0、mlock 増 0、新規 CUDA stream / event 0、CUDA Graph 非接触。そして実際にバンクが宣言されるまで、`/v1/l2/status` は従来のキー集合を保ちます。

### 5. 5 階層構成と、生成の最中にも読み直される配置カタログ

階層は 3 から 5 へ増え、各行の配置先を書き出すカタログは「起動時に確定して以後変わらない情報」ではなくなりました。

- **L1** は Dense 重み・Attention・Router を常駐させます。**L2** は補助 GPU 上のエキスパートアリーナで、128 MiB バンク単位で貸し出して回収します（`POST /v1/l2/demote` / `POST /v1/l2/promote`）。**L3** は Host RAM に加えて、SSD から 128 MiB チャンクを直接読む固定容量プールを持ち、追い出した分は書き戻し 0 で破棄します（`FNX_L6_DIRECT`、`FNX_L6_DIRECT_L3_MIB`、`FNX_L6_CUT`）。**L4** は、CRC-64/XZ の検査値と内容名を記した `.idx` を伴う `.bank128` を置く NVMe ストレージ層です。**L5** は HDD アーカイブ層で、ここへのアクセスも hot route からは拒否されたままです。
- **エンジンを止めずに配置カタログを更新できます**（`FNX_L4_CATALOG_RELOAD`）: `POST /v1/l4/catalog/reload` は推論の合間（quiet window）に新しい世代を差し込み、**すでに開いている L4 リースをそのまま引き継ぎます**。実測値は `gen 1 -> 2`・`ledgers 1 -> 4`・`assets 12 -> 18`・`516 of 24,576`（24,576 行中 516 行）をバンクから供給・`carried 9`・`refused_ledgers 0` で、所要 **4 ms**、生成結果は 1 バイトも変わりませんでした（`logs/tmp/gatec_step1/run/20261226-220811`）。
- **低頻度の行は、使われそうになったら上位階層へ昇格させます**（`FNX_L5_STAGE` と quota / floor / rate / gate の子変数）: 対象になった行は 128 MiB の `.bank128` に分割して HDD アーカイブから NVMe 層へステージし、quota と LRU 退避のポリシーに従って進行します。前述のリロード API が、ステージが完了した分を上位階層へ反映します。
- **アイドル時間帯（推論の合間）は再量子化に使います**（`FNX_L6_IDLE_QUANT`、`FNX_L6_QUANT_CHUNK_MIB`、`FNX_L6_QUANT_TARGET`）: 推論の合間に行を再量子化して `.bank128` asset へ格納し、そのマニフェストを再起動を待たずに同じリロード API へ渡します。

いずれも机上の空論ではありません。Step 5a / 5b / 5c は実機検証ゲートを `FAIL 0` で終え（`run/20261224-085704`、`run/20261224-130203`、`run/20261224-211049`）、Step 6a / 6b / 6c も同じ結果でした（`PASS 45 / WARN 0 / FAIL 0`、`PASS 47 / WARN 1 / FAIL 0`、`PASS 57 / WARN 1 / FAIL 0`）。

### 6. 母艦が自動生成したアダプタで、任意の外部能力を帰化する

Step 7 以降、このエンジンを「オフローダ」と呼ぶことはできません。未知のモデル — 2 台目の LLM でも、専用コードを 1 行も持たない重みコンテナでも — を、上位階層がすでに扱える `.bank128` 形式へ蒸留できるからです。**モデル固有の C++ も新規 kernel も 0** のままです。

- **ヘッダだけから構造ヒントを作る。** [`tools/l7_hints.py`](tools/l7_hints.py) は、GGUF の KV ブロックでも `.safetensors` のテンソル索引でも、ヘッダだけを読んで停止します。**テンソル本体の読取は 0 byte**です。さらに、サイズとヘッダの索引バイトから決まる決定論的なフィンガープリント（ハッシュ値）を付与します。未対応フォーマットのコンテナは **8 byte** 読んだ時点で拒否され、pickle も大容量読み込みも発生しません。既知の軸を列挙した閉じた辞書に存在しない軸は `unknown_axes` としてそのまま引き継ぐため、未知のアーキテクチャはコード変更ではなくプロンプト側で扱う問題にとどまります。
- **単一ファイルではなくバンドルとして扱う。** 外部能力は **1..N 本**のファイル集合として渡されます。一体型の 1 本でも、複数へ分散した組でも、GGUF と `.safetensors` の混在でも、同じスキーマで記述します。集合内の名前クラスタごとに、固有のフィンガープリントを持つ **node** を作ります。同じ部品を含む別のバンドルは同じ node を指すため、本機実測では 4 本バンドル（9 node）と 9 本バンドル（22 node）が **9 node / 12,245,547,256 B** を共有し、後者は**再合成 0 回・再蒸留 0 回**で済みました。
- **母艦がアダプタコードを生成する。** [`tools/l7_synth.py`](tools/l7_synth.py) は、2 つの構造ヒントと固定ハーネス仕様（8 フック・閉じた import 集合・エンジンが配置枠に置ける型名）を 1 つのプロンプトにまとめ、稼働中の母艦（同じエンジンの stage、`/v1/chat/completions` 越し。本番ポートを使うのは opt-in 時）へアダプタ Python を依頼します。生成されたコードは AST lint（[`tools/l7_scaffold.py`](tools/l7_scaffold.py): 許可した import・禁止属性・import 時に実行しないこと）を通過したうえで、**cgroup で隔離した別プロセス**（メモリ 2 GiB・制限時間 90 s）が、極小テンソルを使って 18 項目の dry-run を実行します。失敗した場合は違反内容をそのまま返して自己修復を試し、**最大 3 ラウンド**で直らなければその対象は拒否され、ファイルは 1 枚も書き込みません。キャッシュは `(mother fingerprint, node fingerprint, scaffold version)` を鍵に管理するため、プロンプトの文章（prose）を書き換えても再推論は発生しません（追加の推論コストはゼロ）。2 回目の呼び出しは **`ask_calls 0`** で 0.004 s でした。
- **検査値を付与した `.bank128` を、サービング中にカタログへ組み込む。** [`tools/l7_distill.py`](tools/l7_distill.py) は、ドナーを母艦自身のエキスパート幾何へ畳み込んで再量子化し、`.bank128` と `.idx` をアトミックに書き込みます。`model_id` には母艦のダイジェスト（`@mf<16 hex>`、`engine/src/split/src/l7_adopt.hpp:66`）**と** node 固有の配置 ID（`<base>-<node 16 hex>@mf<mother 16 hex>`、`tools/l7_distill.py:1190`）が入ります。この ID のおかげで、**4 台帳の同時読み込みも `refused_ledgers 0`** で通ります。母艦が異なる `.bank128` は fail-closed で拒否されます。
- **同じ 128 MiB 制約の中で動かす。** [`tools/l7_bundle.py`](tools/l7_bundle.py) はバンドルの依存関係を DAG へ解き、3 分岐のいずれかを選びます — 全体が帰化済み / 前段が帰化済み / cold start（`tools/l7_bundle.py:75`）。`max_tier` は **L2** なので、帰化した外部モジュールが L1 forced 台帳へ書き込むことはありません（実 handshake **42 回**で **L1 forced 書込 0**）。利用可能な容量を超える node は 128 MiB チャンクへ分割して逐次読み込み、各チャンクの直後に page cache を破棄します。128 MiB を超える単一テンソルも内部でさらに分割され（**263,192,576 B を 2 unit**、1 unit で中断して unit 1 から再開）、進捗が 90 % 未満の処理はチェックポイントして中断し、次の quiet window（推論の合間）で再開します。

3 つのサブステップはそれぞれ専用のランナーモードを持ち、すべて本機の実機検証ゲートを通過しました。

| Step | Gate C run | 合否 | engine 差分 |
|---|---|---|---|
| 7a — 共通仕様・サンドボックス・受け入れゲート | `run/20261225-230800` | **PASS 51 / WARN 0 / FAIL 0** | `l7_adopt.hpp`（470 行）に host 単体の CLI ツールとテスト 12 本を追加、結線は `engine/src/split/CMakeLists.txt:241` と `:266`。**出荷 `strata-split-2` の translation unit 増 0** |
| 7b — 母艦がアダプタを生成し、蒸留して `.bank128` にする | `run/20261226-140441` | **PASS 66 / WARN 3 / FAIL 0** | なし（差分 0 行） |
| 7c — 4 検体を 1 つのハーネスで | `run/20261226-220811` | **PASS 87 / WARN 5 / FAIL 0** | なし（差分 0 行） |

`cuobjdump --dump-resource-usage -arch sm_75` は基準との差分が依然 **0 行**で、出荷バイナリ `engine/strata-split-2-sm75` は `443db65350dbde071a851c9350f419be` のままです。

## リポジトリ構成 — すべての層を 1 か所に

```text
Strata-tp/
  engine/          C++ / CUDA — 128 MiB バンク単位で統一した 5 階層エンジン
                   （L1 TP / L2 アリーナ / L3 Host + SSD 直結枠 / L4 NVMe の .bank128 / L5 HDD アーカイブ）
  terminal/serve/  HTTP + SSE サーバ、L2 リース制御、配置カタログのリロード API、WebUI（10 言語対応）
  xmoe_rw/         Read-Write 蒸留エンジン（git subtree 統合・フォークプール・段階再描画）
  tools/           Step 7 の土台 — l7_hints / l7_artifact / l7_scaffold / l7_synth / l7_distill / l7_bundle —
                   と、公開ページ・release manifest・capability table を検証する検査群
  scripts/tp/      汎用インストーラ、ランチャー、トポロジ自動配置ソルバー
  docs/            各種ガイド・ハードウェア資料・Step 0〜7 の設計記録・保存してある本家 README（docs/UPSTREAM_README.md）
```

他のリポジトリを個別にクローンする必要はありません。`terminal/serve/` と `xmoe_rw/` は NDJSON パイプ経由で疎結合につないでいるため、サーバ本体が `torch` を直接 import することはなく、Read-Write 機能を使わない環境で余計な依存が増えることもありません。

Step 7 の土台は、その隣の `tools/` に標準ライブラリだけの Python として置いてあります。構成は、コンテナヘッダのみから読む構造ヒント抽出、128 MiB スライス対応のアーティファクトリーダ、静的検査（lint）と cgroup で隔離したサンドボックス、アダプタの自動生成ループ、蒸留、バンドルのスケジュール実行です。これらのテストも `CUDA_VISIBLE_DEVICES=""` の設定のまま CPU だけで実行できます。

## 実測ハイライト

以下の数値はすべて開発機で実測したもので、リポジトリ内のベンチマーク記録とコミットメッセージに出典があります。ハードウェアや構成が変われば実測値も変わります。検証ログの詳細は [`README_tp_opt.md`](README_tp_opt.md) / [`README_tp_opt.en.md`](README_tp_opt.en.md) をご覧ください。

**検証環境:** カスタム RTX 2080 Ti 22 GB ×2（`sm_75`、PCIe Gen3 x4、NVLink）＋ RTX 5070 12 GB（`sm_120`）  
（L1 TP＝RTX 2080 Ti ×2、L2＝RTX 5070）

| 実測項目 | 結果 |
|---|---|
| Decode 生成速度（6 ラウンド平均） | **84.11 tok/s**（ピーク 89.5 tok/s） |
| Prefill 速度（10K トークン級・Cold） | **1,432.3 tok/s** |
| Prefill の固定オーバーヘッド（5 トークンの往復） | 259.0 ms |
| 2Q エキスパートスワップ | `commit_us = 0.28 ms`、`bad = 0`、`wait_l3` 1.96–2.90 ms → **0.85–1.31 ms** |
| 動的 Draft 語彙スワップ（1 回あたり） | `gather_us = 0.43 ms`、CUDA Graph の再捕捉 0 回 |
| Host ピン留め領域の返却（`L2_DROP_HOST`） | 1 ランあたり **5.14–5.26 GiB** を削減 |
| アーキテクチャに応じた Prefill Tier 幅の選択 | `tier compute` 約 1,912 ms → **279 ms** |
| 堅牢化後の安定性再実測（`9a6c44e88`） | **81.28 tok/s**（推奨設定）/ `L2_2Q=1` で 81.45 tok/s、Xid / segfault / OOM は **0 / 0 / 0** |

**Read-Write 側の回帰検証**（CPU のみで実施: `CUDA_VISIBLE_DEVICES=""`・API キーなし）

| 検証内容 | 結果 |
|---|---|
| Xid 13 の根本修正（2 枚の 2080 Ti で失効した UVA 参照を停止、`3e77df812`） | CPU 単体（机上）テスト 10 項目 PASS、`-Wall -Wextra` で警告 0、`healed_total = 21`、`unnameable_total = 0`、`cuobjdump --dump-resource-usage -arch sm_75` は**バイト単位で完全一致**（Decode カーネルのレジスタ使用量に変化なし） |
| L2 を空枠として返すモード `promote(mode="empty")`（`67115c5a2`） | `terminal/serve/test_l2_tier.py` が両方の返却モードをエンドツーエンドで検証済み |
| 4 章のストーリーを通しで完走した検証（`83bfaeeb7`） | `frames total=18`（原画 4 ＋ リビジョン 14）、全リビジョンが単一フォーク `F00002`・`teacher_blend = 0.0`、台帳上の全返却が `mode="empty"` |
| L2 を退避している最中に再描画を要求した検証（`fd8c55dff`） | serve 6 モジュールで **208 OK**（1 skip、69.458 s）、4 章の進行に対して `demote` / `promote` の 5 往復が整合 |
| フォークとエキスパート枠を固定したまま枠を差し替えた検証（`2e852d341`） | `xmoe_rw` 17 モジュールで **264 OK**（213.242 s） |

## opt-in による階層制御 — 実装済み・実機検証済み、それでも既定は OFF

この節は意図的に 3 分類へ分けています。**(1)** 何も設定しなければエンジンは従来どおり動作します。以下の全変数が OFF のため、`/v1/l2/status` の仕様・カーネル構成・出荷バイナリは無変更です。**(2)** opt-in の階層パスが何をするかについては、本機で実測した内容を [`docs/step0_to_step4_commit_report.md`](docs/step0_to_step4_commit_report.md) に、Step 5〜7 の分は下の*ドキュメント一覧*からたどれる設計記録に記録しました。**(3)** 構想だけのものは下の *Planned / Roadmap* に置いてあり、実装していません。
以下の表にある `logs/tmp/...` は、本リポジトリの外側に置いてある検証ランのディレクトリ名です。そこに記載した数値はすべて上記のレポート本文へ転記したものです。

| スイッチ（環境変数） | 既定値 | ON にした場合の挙動 |
|---|---|---|
| `FNX_LOAD_TRACE` | OFF | 起動プロファイラ。`fnx: loadtrace: <phase> <ms> ms (cumulative <ms> ms)` を 17 地点で出力 |
| `FNX_ZERO_BOOT` | OFF | エキスパートの配置枠を空にした状態で起動し、各本体は最初に要求された時点でファイルから読み込みます |
| `FNX_L4_CATALOG` | 未設定 | 起動時に `tier_catalog` マニフェストを読み込みます（24,576 行の配置解決表）。L5（hdd）は両方の hot path で拒否します |
| `FNX_L4_BANK_FILL` | OFF | L2 アリーナが、配置解決済みの行を `.bank128` から読み込みます（`pread` 1 回、mutex の外で実行） |
| `FNX_L4_PF_BANK` | OFF | Prefill の stream slot が、母艦 GGUF の代わりに `.bank128` から読み込みます |
| `FNX_DELTA_FROM_CATALOG` | OFF | 差分バンク（3 タグ）が、帰化と Prefill fold の対象を手書きの台帳ではなくマニフェストから解決します |
| `FNX_L2_NATURALIZE`、`FNX_L2_NAT_DELTA` | OFF | 帰化（採用）したエキスパートを L1 枠へ配置します。帰化済みの行は基底＋差分で再構成できます |
| `FNX_PF_DELTA_FOLD`、`FNX_PF_DELTA_SWAP` | OFF | ストリームで転送する行を基底＋差分の形で届け、結果が書き込まれる場所で加算します |
| `FNX_L4_CATALOG_RELOAD` | OFF | 推論の合間（quiet window）に配置カタログを読み直します（`POST /v1/l4/catalog/reload`）。すでに開いている L4 リースは新しい世代へ引き継ぎます |
| `FNX_L5_STAGE`（＋ `_QUOTA_MIB` / `_FLOOR_MIB` / `_KBPS` / `_GATE`） | OFF | トリガに応じて 128 MiB の `.bank128` を HDD アーカイブ（L5）から NVMe 層（L4）へステージします。quota と LRU 退避の制約内で動作します |
| `FNX_L6_DIRECT` / `FNX_L6_DIRECT_L3_MIB` / `FNX_L6_CUT` | OFF | SSD 上の原本を 128 MiB 仮想バンクで直接読み込む制御、L3 の固定容量枠（`0` は枠なし）、HDD アーカイブのバンク化 |
| `FNX_L6_IDLE_QUANT`（＋ `_QUANT_CHUNK_MIB` / `_QUANT_TARGET`） | OFF | 推論の合間（アイドル時間帯）に行を再量子化して `.bank128` へ格納（結晶化）します。`target=delta` は現時点では拒否します |
| `FNX_L7_ADOPT` / `FNX_L7_MOTHER_FINGERPRINT` / `FNX_L7_SIGNATURE_STRICT` / `FNX_L7_MAX_BANKS_PER_TICK` | OFF | 帰化バンクの受け入れゲート。今回の起動が宣言した母艦フィンガープリントを持つものだけを受け付け、1 quiet tick でカタログへ組み込めるのは `.bank128` 2 枚までです |

いずれも単一の変数で切り替えられ、`0`・不正な値・未設定のいずれでも従来どおりの挙動になります。階層パスは pinned RAM を確保せず、mlock を増やさず、CUDA stream / event を開かず、CUDA Graph も書き換えません。

| 検証ゲート | 実測した内容 |
|---|---|
| Gate A（CPU 単体検証、`CUDA_VISIBLE_DEVICES=""`） | C++ テストバイナリ 45 本中 **44 pass**（`card_check_test` のみ GPU カードが必須のため fail になる既知の項目）、`build_diag_total=0`。Python は 9 スイート 302 tests が rc=0。Gate C ランナー自身の `mock/mock_check.sh` も **261** 件一致 |
| Gate B（出荷バイナリ非接触） | 増分ビルド `build_sm75` が rc=0・**警告 0**。`cuobjdump --dump-resource-usage -arch sm_75` は**全 3,542 シンボルで差分 0 行**。ELF は `sm_75 34 / sm_120 35 / sm_120a 1`。差分を持つ kernel は `k_delta_apply` / `k_delta_apply_chan` / `k_delta_apply_plane` の 3 つのみ |
| Gate C（実機、`logs/tmp/gatec_step1/run/20261223-210851`） | **PASS 107 / WARN 16 / FAIL 0**、`Xid 0`、バンク **48/48 active**、本番の `8010 /health=200`、出荷バイナリは `7eb606540e4b51cf0e62c7dc9229582f` のまま無変更 |

| 実測値（opt-in 時） | 結果 |
|---|---|
| `.bank128` が供給した L2 アリーナ行 | 2 枚 `promote` の中央値が **724.6 ms → 672.3 ms**。全 47 枚を手動で復元したケースは OFF が 14,775.1 ms / ON が 16,840.0 ms で、そのうち **1,799 ms** はエンジン自身がログに出力したバンク処理分です |
| `.bank128` が供給した Prefill stream slot（`FNX_ZERO_BOOT=1`） | **11 個のバンクファイルから 1,015 行 / 2,030 slice / 2,577.15 MiB**、エラーによる拒否 0、`rows + GGUF == streamed` が完全一致、`VmSwap` が **5,385,968 kB → 2,436,008 kB**。ただし充填ループが単一スレッドのため、1,794 トークンのプロンプトでは **+9,962.7 ms** の増加がありました（WARN） |
| マニフェストから読んだ差分バンク | 手書きの台帳と **18 フィールド**で一致、帰化の内訳は `held / already / no_room / refused = 15 / 33 / 0 / 0`、定常パスの転送量は **21,188 MiB**（差分を使わない経路は 21,242 MiB）。HDD アーカイブ上にある delta の 12 行は、両方の hot path で拒否します |
| バンク読み込みを mutex の外へ移した効果 | 実在する 11 バンクを対象にした CPU ベンチマークで、8 スレッド時に **mutex あり 415 MiB/s・なし 2,643 MiB/s**。cold は 1 スレッド 202.7 MiB/s、4 スレッド 373.8 MiB/s（`logs/tmp/s4j_io_bench.txt`） |
| `FNX_ZERO_BOOT=1` での起動 | 本機では **27.5 s** で起動完了（全エキスパートを積載した場合に対して）。ただし対応するバンクが揃うまでは、トリガ済みのエキスパートごとにファイルを読む cold decode 経路を通ります |

## クイックスタート（1 回のクローンで完結）

```bash
git clone https://github.com/uta-kei02/Strata-tp.git && cd Strata-tp
./scripts/tp/install.sh     # ハードウェア診断 → strata-tp.conf 生成 → エンジンビルド → venv 構築
nano strata-tp.conf         # MODEL / MTP / TOKENIZER / PACK のパスを設定
./scripts/tp/run.sh         # 事前チェック → メモリ保護設定 → サーバ起動
```

ビルド前に配置案だけを確認したい場合は `./scripts/tp/install.sh --check` を実行してください。ディスクを変更せず、各 GPU の役割とメモリ予算を表示します。サーバに渡される実際の設定は `./scripts/tp/run.sh --dry-run` で確認できます。

### Read-Write 蒸留・段階再描画を有効にする

設定ファイル・環境変数・リクエスト内の `image_options` のいずれからでも、同じ設定を指定できます。**明示的に指定しない限り、すべて既定は OFF です。**

```jsonc
// run config の "images" セクション
{
  "xmoe_rw_dir": "auto",                // 同梱の ./xmoe_rw を自動解決（任意の絶対パスも指定可）
  "runner": "xmoe_rw_jit",              // run config では "runner"、API リクエストでは "backend"
  "xmoe_rw_use_default_encoder": false, // 教師エンコーダではなく育成したエキスパートを使用
  "xmoe_rw_progressive_rerender": true  // 段階再描画タイムラプスを有効化（既定 false）
}
```

環境変数で指定する場合:

```bash
export XMOE_RW_DIR=auto                        # リポジトリ同梱の ./xmoe_rw を自動解決
export XMOE_RW_USE_DEFAULT_ENCODER=0
export XMOE_RW_PROGRESSIVE_RERENDER=1          # 必要に応じて XMOE_RW_POST_CHAPTER_CONTINUE=1
```

WebUI で切り替える場合は、画像設定パネル内の **progressive re-render** トグルを ON にします。設定はブラウザに保存され、各リビジョンは元の画像を消さずに下へ追記表示されます。

| 設定キー（config `xmoe_rw_*` / env `XMOE_RW_*`） | 既定値 | 役割 |
|---|---|---|
| `progressive_rerender` | `false` | テキスト生成と並行して連続蒸留し、過去章を非破壊で再描画します |
| `post_chapter_continue` | 段階再描画 ON 時は `true` | 最終章のあとも継続蒸留を続けます |
| `final_target_score` | `0.90` | 最終出力（`final`）の前に到達を目指す 4 種のコサイン類似度の目標値 |
| `post_chapter_budget_s` | `180.0` | 最終章後の継続蒸留で実行する最大時間（秒） |
| `post_chapter_max_steps` | `800` | 最終章後の継続蒸留で実行する最大ステップ数 |
| `post_chapter_rel_mse_ceiling` | `0.25` | 目標達成時に同時に満たすべき相対条件誤差の上限 |

ワーカーコマンドとして、保存済みのシーンを最新の重みで再描画する `rerender_chapters` と、蓄積したシーンで追加学習してから再描画する `post_chapter_evolve` を用意しています。

## ロードマップ（Planned / Roadmap）

以下は構想中・設計中の項目です。実装済みと誤解されないよう、各項目の中で**すでにスイッチで有効化済みの部分**と**未実装の部分**を分けて明記します。

- **育成したエキスパートをデータとして出荷する（フル重み行は稼働中、差分は意図的に拒否中のまま）:** 帰化（採用）したエキスパートを L1 枠へ配置し（`FNX_L2_NATURALIZE`）、行を基底＋差分の形で転送し（`FNX_PF_DELTA_FOLD` / `FNX_DELTA_FROM_CATALOG`）、推論の合間に行を再量子化して `.bank128` バンクへ格納（結晶化）し NVMe 層へ置き（`FNX_L6_IDLE_QUANT`）、稼働中のエンジンがサービング中に見つかったマニフェスト項目をそのままカタログへ組み込む（`FNX_L4_CATALOG_RELOAD`）ところまで実装済みです。**未実装**なのは、Step 6b で意図的に拒否している `FNX_L6_QUANT_TARGET=delta`（`engine/src/split/src/l6_idle.hpp:42`）と、役目を終えたエキスパートを LoRA へ折り込む工程です。
- **母艦 MoE 自身を段階的に解体する（ゼロブート・可動な配置カタログ・段階的な読み込みは実装済み、解体は未実装）:** `FNX_ZERO_BOOT` は本機で **27.5 s** の起動完了を実測済みです。全エキスパート枠が空の状態で起動し、トリガされた行が HDD アーカイブから SSD 上のバンクへステージされ（`FNX_L5_STAGE`）、再起動なしに配置カタログを読み直せます（`POST /v1/l4/catalog/reload`）。**未実装**なのは、母艦モデルからエキスパートを 1 つずつ退役させる運用と、クラスタ一括読み込みへ切り替える動的しきい値 3 です。
- **Dense な画像生成コアをエンジン内部へ取り込む（受け入れ仕様は汎用、取り込みは未着手）:** Step 7c では、単一ファイルのマルチコンポーネントコンテナから構造ヒントを引き出し、そのうち 1 つの node に対してアダプタを自動生成させて `.bank128` へ格納しました。外部コンポーネントを受け付ける経路は「それがどのモデルか」を問いません。**未実装**なのはコアの段階的量子化と部分 MoE 化で、描画コアは現時点でもエンジンとは別に置かれており、変更できません。

## ドキュメント一覧

| 内容 | リンク |
|---|---|
| 異種 GPU 並列・L2 Tier・環境変数・ベンチマーク履歴 | [`README_tp_opt.md`](README_tp_opt.md) / [`README_tp_opt.en.md`](README_tp_opt.en.md) |
| `xmoe_rw` Read-Write 蒸留サブシステムの詳細 | [`xmoe_rw/README.md`](xmoe_rw/README.md)、[`xmoe_rw/docs/`](xmoe_rw/docs) |
| Step 0〜4e のコミット別開発レポート（何を載せ、何を測ったか） | [`docs/step0_to_step4_commit_report.md`](docs/step0_to_step4_commit_report.md) |
| 階層設計書 — 統一バンク / 差分バンク / 配置カタログ | [`docs/step1_unified_128m_bank_design.md`](docs/step1_unified_128m_bank_design.md)、[`docs/step2_delta_naturalize_design.md`](docs/step2_delta_naturalize_design.md)、[`docs/step3_delta_fold_design.md`](docs/step3_delta_fold_design.md)、[`docs/step4_unified_bank_catalog_design.md`](docs/step4_unified_bank_catalog_design.md) |
| Step 5〜7 の設計記録 — 配置カタログのリロードとステージング / アイドル時間帯の量子化・結晶化 / 外部能力の帰化 | [`docs/step5_dynamic_catalog_staging_design.md`](docs/step5_dynamic_catalog_staging_design.md)、[`docs/step6_idle_quant_and_heterogeneous_routing_design.md`](docs/step6_idle_quant_and_heterogeneous_routing_design.md)、[`docs/step7_heterogeneous_distillation_and_naturalization_design.md`](docs/step7_heterogeneous_distillation_and_naturalization_design.md) |
| ベースエンジン（モデル・ハードウェア・基本ガイド） | [`docs/`](docs)、[`docs/MODELS.md`](docs/MODELS.md) |
| 保存してある本家 Strata の元の README | [`docs/UPSTREAM_README.md`](docs/UPSTREAM_README.md) |
| 技術リファレンス（エージェント・開発者向け） | [`AGENTS.md`](AGENTS.md) |

## クレジット & ライセンス

Strata-TP は **[Niko1221/Strata](https://github.com/Niko1221/Strata)** のフォークです。書き直しではなく upstream の履歴を維持したまま拡張を積み上げているため、`git log` には本家と本フォークの両方の履歴が入っており、フォークの変更はすべてその上に載っています。優れた推論エンジンを開発・公開してくださった本家作者とコミュニティに感謝します。本家 Strata の元の README は [`docs/UPSTREAM_README.md`](docs/UPSTREAM_README.md) に、本家のスポンサー・サポーター案内は [SUPPORTERS.md](SUPPORTERS.md) にそのまま保存しています。

本フォークが追加した実装・検証スクリプト・ドキュメントは、実機検証を重ねながら AI との協働開発で構築しています。

ライセンス: [MIT License](LICENSE)
