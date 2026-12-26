<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="../../app/host/public/brand/strata-lockup-dark.svg">
    <img src="../../app/host/public/brand/strata-lockup-light.svg" alt="Strata" width="340">
  </picture>
</p>

<h3 align="center">あなた自身のパソコンで、高性能な AI を。</h3>
<p align="center">チャット、コーディング、画像の処理を、すべてローカルで。</p>

<p align="center">
  <a href="#モデル">モデル</a> · <a href="#インストール"><b>インストール</b></a> ·
  <a href="#ハードウェア">ハードウェア</a> · <a href="#ツール">ツール</a> ·
  <a href="#ヘルプ">ヘルプ</a> · <a href="#strata-を支援する">支援</a>
</p>

<p align="center">
  <a href="https://github.com/Niko1221/Strata/releases/latest"><img src="https://img.shields.io/github/v/release/Niko1221/Strata?label=download&color=0ab887" alt="Strata をダウンロード"></a>
  <a href="../../LICENSE"><img src="https://img.shields.io/github/license/Niko1221/Strata" alt="MIT ライセンス"></a>
  <a href="https://github.com/sponsors/Niko1221"><img src="https://img.shields.io/badge/Sponsor-EA4AAA?logo=githubsponsors&logoColor=fff" alt="GitHub Sponsors で Strata を支援する"></a>
  <a href="https://buymeacoffee.com/strataengine"><img src="https://img.shields.io/badge/Buy_me_a_coffee-FFDD00?logo=buymeacoffee&logoColor=000" alt="Buy Me a Coffee で Strata を支援する"></a>
</p>

<p align="center"><sub><a href="../../README.md">English</a> · <a href="README.zh-CN.md">简体中文</a> · <b>日本語</b> · <a href="README.de.md">Deutsch</a> · <a href="README.fr.md">Français</a> · <a href="README.es.md">Español</a> · <a href="README.pt-BR.md">Português</a> · <a href="README.pl.md">Polski</a></sub></p>

**無料でオープンソース。自分の環境で動かせます。** デスクトップで、またはお好みのコーディングツールと一緒に Strata を使えます。アカウントは不要です。


## この fork（Strata-tp）の本家との違い

このツリーは [本家 Strata](https://github.com/Niko1221/Strata) への **マルチ GPU / 異種 GPU 対応の汎用テンソル並列
拡張** です。特定マシン前提は外してあり、`git clone` のあと `./scripts/tp/install.sh` を 1 回実行するだけで、その
マシンの GPU・CUDA・メモリ容量・memlock 上限からビルド対象と編集可能な `strata-tp.conf` を決めます。追加した挙動はすべて
既定 off のスイッチの後ろに置いたので、通常の利用では本家と同じ動作のままです。engine 側の差分・インストーラ・検証
スクリプト・この記載は 1 行残らず AI が書いています（人が担当したのはコマンド実行と実測値の回収のみ）。

現在のベースは本家 `03bb4f48b`（Strata **0.2.24** / engine **0.1.72**）です。通常の merge commit として取り込んだ
ので `git log` には両方の履歴が残り、fork の変更はすべてその上に載ります。

**クイックスタート（3 コマンド）**

```bash
git clone https://github.com/uta-kei02/Strata-tp.git && cd Strata-tp
./scripts/tp/install.sh     # マシンを診断 -> strata-tp.conf を生成 -> engine をビルド -> venv を作る
nano strata-tp.conf         # MODEL / MTP / TOKENIZER / PACK を自分のパスへ
./scripts/tp/run.sh         # 事前検査 -> プロセス群に上限を課す -> サーバー起動
```

`install.sh` は書き込む前に、そのマシンが答えるべき 2 つの質問に対する答えを出します。どの GPU にどの仕事をさせるか、そして
このマシンが確保できる上限がいくらかです。`--mode auto|tp|tp+booster|l1+booster|single` で役割を指定できます（端末で
動かすと実測の推奨が Enter に来る番号選択になります）。`--check` はディスクに触れず両方の答えを返し、`--model <dir>` は
分割 GGUF の一式をその場で解決し、`./scripts/tp/run.sh --print-systemd` は起動時に常駐させたい環境の unit ファイルを
表示します（登録はしません）。

**本家との主な違い**

- **世代を問わない NVIDIA GPU のテンソル並列** - card も arch もビルド対象も `nvidia-smi` から読みます（機種名を
  コードに書いていません）。NVLink の P2P direct exchange、RCCL（標準パス・conda・pip の `nvidia-nccl-cu*` から
  自動探索）、CPU Hybrid TP の待機を `futex park` に切り替える経路を持ちます。
- **実測した帯域から役割を決める**（推測で並べ替えない）- 各カードの PCIe 上限（`pcie.link.gen.max` ×
  `link.width.max`、query が空なら `/sys/bus/pci/.../max_link_*` で補い、**上位 bridge の値も gen・幅それぞれで
  最小化**する。太いカードを x4 の slot に差せば手に入る幅は x4 だから）と VRAM の理論メモリ帯域
  （`cuDeviceGetAttribute` の memory clock / bus width。GPU メモリを 1 B も確保しない）で役割を決めます。
  Decode 集団は **グループ合計メモリ帯域**が最大のグループ（VRAM は同点のときだけ効き、NVLink が実在すればボーナス）。
  Decode は token ごとに重みを読み切るためです。そのため同一ファミリーの 2 枚組は、高速な 1 枚構成より優れており、1 枚が全部を
  担う mode では速くても極端に小さいカードが大容量へ譲ります。Prefill は booster 側の link が decode プールより
  太いときだけ渡されます（細いか同じだと `L2_PF` は自動的に 2 = resident-only になり、booster は Host から重みを
  受け取らず、自前 arena の常駐分だけを演算します。理由も印字されます）。
- **異種 2 枚 = 1 枚で単独 decode ＋ ブースター（`strata-split-1`）** - `STRATA_SPLIT_CARDS=1` がビルドできるため、
  メモリ帯域の高速な 1 枚がリングなし（collective ライブラリ不要＝`libnccl.so` が無い環境でも起動）でモデルを
  丸ごと担い、余力の 1 枚がエキスパート枠を持ちます（link が太いときだけ Prefill もそこへ流れ、細いか同じなら
  `L2_PF = 2` で常駐分だけを演算します）。2 枚で異種のときの既定が `l1+booster` で、既存の L2 系スイッチは
  `L2_DIRECT_LOAD` を含めてそのまま使えます。
- **余力の 1 枚を L2 = エキスパート専用枠として追加する階層化** - 同種 2 枚で TP を組んだとき、別世代の 1 枚をエキスパート
  専用に切り、Prefill の加算項はそちらの命令幅（`sm_120 HMMA.16816`）で、Decode の arena 分はそこで演算します。参考環境（改造 RTX 2080 Ti 22GB `sm_75` x2 +
  RTX 5070 `sm_120`）の実測で 10K 級 cold **1,418〜1,445 tok/s**、`tier compute` 約 1,912 → 279 ms、短文の Prefill
  pass は常駐分だけを tier へ渡して **5 tok fixed 509 ms → 300 ms**。
- **Host pinned RAM の二重保持を返す（`FNX_L2_DROP_HOST=1|2`）** - tier に載せたエキスパートの RAM 側原本を、1 層ずつ
  「生存者だけの pinned 確保 → 表の張り直し → 旧 block free」で返します（**5.14〜5.26 GiB 返却**、本番サーバーでは
  `shared` 25 → 20 GiB・`available` 10 → 20 GiB）。ストリーム下限に足りない端数 pass も、返した原本を読みに行く
  代わりに tier 側へフォールバックします。これで 64 GB RAM の中に `MLOCK_MAX_GIB=10` が収まります。
- **エキスパート入れ替えを 2 本同時進行にする（`FNX_L2_2Q`・Phase 10）** - 次の交換を 1 ラウンドの空き時間に仕込むので、card 間交換の
  待ちが半減（`wait_l3` 1.96〜2.90 ms → 0.85〜1.31 ms）し、commit は `commit_us = 0.28 ms`・`bad = 0` です。
- **言語が変わっても追従する Draft 語彙（`FNX_DYN_DRAFT`・Phase 11）** - draft head の行を、会話が言語を切り替えた
  ときに **GPU の中で in-place に** 差し替えます（CUDA Graph の再キャプチャ 0 回・`gather_us = 0.43 ms`・全件
  `verify=ok`）。語彙分類は server.py が読み済みの tokenizer から作るため、GGUF / safetensors / Strata pack のどれでも
  使えます。参考環境の combined 実測は **6 回平均 84.11 tok/s（最速 89.5）**。
- **既定は何も動きません** - 追加したスイッチは既定 off（その機能が無い構成では export 自体しない）で、設定が要求しない
  限り本家挙動・1 枚構成の数値のままです。`strata-tp.conf` を消すだけで完全に戻せます。

スイッチ一覧・実測の経過・トラブルシューティングは [`README_tp_opt.md`](../../README_tp_opt.md)（日本語）と
[`README_tp_opt.en.md`](../../README_tp_opt.en.md)（英語）にあります。

## モデル

まず **ISTA-DASLab** をおすすめします。次に **Unsloth** などの提供元です。メモリに収まる互換モデルがある場合に選べます。

<details>
<summary><img src="../media/models/qwen.svg" width="22" alt="" align="middle"> &nbsp;<b>Qwen4-35B-A3B</b></summary>

| パック | サイズ | 対象 |
| --- | --- | --- |
| **Strata Compact** | 11.49 GB | 12 GiB のグラフィックスカード |
| **Strata Balanced** | 22.64 GB | 24 GiB のグラフィックスカード |
| **Strata Ultra** | 28.08 GB | 32 GiB のグラフィックスカード |

**Unsloth:** UD-Q4_K_XL, UD-IQ4_XS, UD-IQ3_XXS。

どのパックも、6 GiB のグラフィックスカードまたは 16 GiB の Mac で起動でき、メモリが多いほど高速に動きます。

[Hugging Face の Strata パック](https://huggingface.co/strata-engine/Qwen4-35B-A3B-Strata)

</details>

<details>
<summary><img src="../media/models/qwen.svg" width="22" alt="" align="middle"> &nbsp;<b>Qwen3.8-Flash-Next</b></summary>

| 提供元 | 選択肢 |
| --- | --- |
| **ISTA-DASLab · おすすめ** | Q2\_0, IQ2\_XS, IQ3\_XXS, IQ3\_S。[Coder: IQ1\_M](../MODELS.md#coder)（コーディング向け）。 |
| **Unsloth** | UD-IQ4\_XS, UD-Q4\_K\_XL, UD-Q5\_K\_XL, UD-Q6\_K\_XL, Q8\_0 |
| **Gyro · agentionai** | [Gyro-S, Gyro-M](https://huggingface.co/agentionai/Qwen3.8-Flash-Next-Gyro-GGUF)。メモリ使用量は少ないですが、動作は遅くなります。 |
| **その他の選択肢** | [Swift 1.5](../MODELS.md#swift-15), [NVFP4](../NVFP4.md), [OrcaRouter](../ORCA.md) |

[サイズ、必要なメモリ、互換性を比べる](../MODELS.md)。

</details>

<details>
<summary><img src="../media/models/hunyuan.svg" width="22" alt="" align="middle"> &nbsp;<b>Tencent Hy4-Flash</b></summary>

| パック | メモリ (RAM) | グラフィックスカード |
| --- | --- | --- |
| **SQ-64** | 64 GiB | 8、12 または 16 GiB |
| **SQ-96** | 96 GiB | 8 または 12 GiB |
| **SQ-128** | 128 GiB | 8 または 12 GiB |

名前の数字は、そのパックが想定しているメモリ容量 (RAM) です。

[Hugging Face の Hy4-Flash パック](https://huggingface.co/strata-engine/Hy4-Flash-Strata)

</details>

<details>
<summary><img src="../media/models/qwen.svg" width="22" alt="" align="middle"> &nbsp;<b>Qwen3.6-35B-A3B · Ornith-1.5-35B-A3B</b></summary>

**Unsloth:** UD-Q4_K_XL, UD-Q6_K_XL, Q8_0。現在、このモデルで文書化されているパックです。

**Ornith AI (MIT):** Q4_K_M、Q5_K_M、Q6_K、Q8_0。Qwen3.6-35B-A3B と同じアーキテクチャ、同じエンジン経路です。カタログ項目は eSPiYa のパッチによるものです。

[モデルガイドと互換性](../QWEN36.md) · [Ornith のサイズとセットアップ](../MODELS.md#ornith-15-35b-a3b)

</details>

<details>
<summary><picture><source media="(prefers-color-scheme: dark)" srcset="../media/models/thinking-machines-white.png"><img src="../media/models/thinking-machines.png" height="22" alt="Thinking Machines" align="middle"></picture> &nbsp;<b>Inkling 2 Mini</b></summary>

| 提供元 | 選択肢 |
| --- | --- |
| **Strata** | SQ-20 (19.37 GB), SQ-15 (14.35 GB), SQ-10 (10.47 GB) |
| **GSQ-RCO** | IQ3\_S (11.43 GB) |
| **Unsloth** | UD-Q4\_K\_XL (17.63 GB) |

SQ-20 は 24 GiB、SQ-15 は 16 GiB、SQ-10 は 12 GiB のグラフィックスカード向けです。4 GiB のカードから始められます。

[Hugging Face の Strata パック](https://huggingface.co/strata-engine/Inkling-2-Mini-Strata) · [Unsloth GGUF ファイル](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF) · [GSQ-RCO IQ3_S](https://huggingface.co/ISTA-DASLab/Inkling-2-Mini-GSQ-RCO-GGUF)

</details>

<a id="the-other-sizes"></a>

どれが動くかわからない場合は、[お使いのパソコンに合うモデルを選ぶ](../MODELS.md#pick-by-memory)。

## インストール

<a id="option-a-the-strata-app"></a>

### デスクトップアプリ

**[Windows、Linux、Mac 用の Strata をダウンロード →](https://github.com/Niko1221/Strata/releases/latest)**

アプリをインストールし、モデルを選んで、チャットを始めましょう。インストーラーはシステムごとに1つです。初回起動時に、アプリがお使いのグラフィックスカード用のエンジンをダウンロードします。[インストーラーのヘルプ](../INSTALL.md#the-app)。

<sub>ファイル: `Strata-0.2.29-windows-x64-setup.exe` · `Strata-0.2.29-linux-x86_64.AppImage` · `Strata-0.2.28-macos-arm64.dmg`</sub>

<p align="center">
  <img src="../media/app-chat.png" width="900" alt="チャットとライブのコードプレビューを並べて表示した Strata デスクトップアプリ">
  <br><sub>チャット、ファイル、ライブプレビューを1つのウィンドウで。</sub>
</p>

<a id="option-b-the-terminal-one-line"></a>

### ターミナルアプリ

ターミナルのほうが好みですか？ Strata をインストールして、**`strata launch`** を実行します。

<details open>
<summary><b>インストールコマンド</b></summary>

**Linux / Mac**

```sh
curl -fsSL --connect-timeout 15 --max-time 120 https://github.com/Niko1221/Strata/releases/latest/download/install.sh -o install.sh && sh install.sh
```

**Windows PowerShell**

```powershell
irm -TimeoutSec 120 https://github.com/Niko1221/Strata/releases/latest/download/install.ps1 | iex
```

Windows では、インストール後に新しいターミナルを開きます。そのあと:

```sh
strata launch
```

画面の案内に従って、モデルをダウンロードして起動します。[ターミナルガイド](../TERMINAL_LAUNCH.md)。

</details>

<p align="center">
  <img src="../media/terminal-monitor.png" width="900" alt="モデルの動作、速度、メモリ、最近のリクエストを表示する Strata ターミナルアプリ">
  <br><sub>動作中のモデルとハードウェアの状態を確認できます。</sub>
</p>

<a id="build-from-source"></a>

[ソースからビルド](../SOURCE_INSTALL.md) · [Docker](../DOCKER.md) · [インストールガイド（全文）](../INSTALL.md)

<a id="what-you-need"></a>

## ハードウェア

| 対応ハードウェア | ガイド |
| --- | --- |
| **NVIDIA GeForce RTX 20 / 30 / 40 / 50 シリーズ** | [NVIDIA のセットアップ](../INSTALL.md#what-you-need) |
| **AMD Radeon RX 7700 / 7800 / 7900、RX 9060 / 9070、AI PRO R9700** | [AMD のセットアップ](../AMD_HIP.md) |
| **AMD Radeon RX 6800 / 6900 · 試験的** | [RX 6000 のセットアップ](../AMD_HIP.md#rdna2-gfx1030) |
| **Intel Arc · Linux** | [Intel のセットアップ](../INTEL_ARC.md) |
| **Apple Silicon · M1 以降** | [Mac のセットアップ](../MAC.md) |
| **AMD Ryzen AI Max · Strix Halo** | [Strix Halo のセットアップ](../STRIX_HALO.md) |
| **NVIDIA DGX Spark · Linux** | [DGX Spark のセットアップ](../DGX_SPARK_LINUX.md) |

<a id="using-it"></a>

## ツール

**Claude Code · Codex CLI · OpenCode · oh-my-pi · pi.dev · Hermes Agent · OpenClaw**。OpenAI 互換と Anthropic 互換の API を通じて、ほかのツールも使えます。

**`strata connect`** を実行すると、お使いのツールの設定方法が表示されます。[接続ガイド](../TERMINAL_LAUNCH.md#connect-your-apps-strata-connect)。

<a id="guides"></a>
<a id="how-fast-is-it"></a>
<a id="how-does-it-work"></a>
<a id="something-went-wrong"></a>

## ヘルプ

[すべてのガイド](..) · [トラブルシューティング](../TROUBLESHOOTING.md) · [不具合を報告](https://github.com/Niko1221/Strata/issues/new/choose) ·
[ベンチマーク](../COMMUNITY_BENCHMARKS.md) · [仕組み](../HOW_IT_WORKS.md) · [貢献する](../../.github/CONTRIBUTING.md)

## Strata のスポンサー

<!-- Sponsor logos: one centred row with room for five, each 130 px wide. Add the next sponsor after Olares, with &nbsp;&nbsp;&nbsp;&nbsp; between two logos. -->
<p align="center">
  <a href="https://heylinger.com"><picture><source media="(prefers-color-scheme: dark)" srcset="../media/sponsors/linger-logo-white.svg"><img src="../media/sponsors/linger-logo-color.svg" alt="Linger" title="Linger" width="130" align="middle"></picture></a>
  &nbsp;&nbsp;&nbsp;&nbsp;
  <a href="https://www.olares.com/one"><picture><source media="(prefers-color-scheme: dark)" srcset="../media/sponsors/olares-logo-white.svg"><img src="../media/sponsors/olares-logo-color.svg" alt="Olares" title="Olares" width="130" align="middle"></picture></a>
</p>

## Strata を支援する

**ローカル AI をみんなに開かれたものに。** GitHub でのスポンサーやコーヒー1杯が、開発と、より多くのハードウェアでのテストの支えになります。

<a href="https://github.com/sponsors/Niko1221"><img src="https://img.shields.io/badge/Sponsor_on_GitHub-EA4AAA?style=for-the-badge&logo=githubsponsors&logoColor=white" alt="GitHub Sponsors: Strata を支援する" height="48"></a>
<a href="https://buymeacoffee.com/strataengine"><img src="https://cdn.buymeacoffee.com/buttons/v2/default-yellow.png" alt="Buy Me a Coffee: Strata を支援する" height="48"></a>

### いつも支えてくださる方々

Strata を支えてくださるすべての方に感謝します。

<!-- supporters:start (generated from the public GitHub sponsors: one row per level, the biggest supporters first and largest; private sponsors are not listed) -->
<a href="https://github.com/codeconduit-official"><img src="https://images.weserv.nl/?url=github.com/codeconduit-official.png&w=240&h=240&fit=cover&mask=circle&output=png" width="120" height="120" alt="codeconduit-official" title="codeconduit-official"></a>

<a href="https://github.com/kod88vn"><img src="https://images.weserv.nl/?url=github.com/kod88vn.png&w=160&h=160&fit=cover&mask=circle&output=png" width="80" height="80" alt="kod88vn" title="kod88vn"></a>
<a href="https://github.com/router0mail"><img src="https://images.weserv.nl/?url=github.com/router0mail.png&w=160&h=160&fit=cover&mask=circle&output=png" width="80" height="80" alt="router0mail" title="router0mail"></a>
<a href="https://github.com/kingdonb"><img src="https://images.weserv.nl/?url=github.com/kingdonb.png&w=160&h=160&fit=cover&mask=circle&output=png" width="80" height="80" alt="kingdonb" title="kingdonb"></a>
<a href="https://github.com/Daisame"><img src="https://images.weserv.nl/?url=github.com/Daisame.png&w=160&h=160&fit=cover&mask=circle&output=png" width="80" height="80" alt="Daisame" title="Daisame"></a>
<a href="https://github.com/monta42"><img src="https://images.weserv.nl/?url=github.com/monta42.png&w=160&h=160&fit=cover&mask=circle&output=png" width="80" height="80" alt="monta42" title="monta42"></a>
<a href="https://github.com/sudocarlos"><img src="https://images.weserv.nl/?url=github.com/sudocarlos.png&w=160&h=160&fit=cover&mask=circle&output=png" width="80" height="80" alt="sudocarlos" title="sudocarlos"></a>

<a href="https://github.com/ryan4yin"><img src="https://images.weserv.nl/?url=github.com/ryan4yin.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="ryan4yin" title="ryan4yin"></a>
<a href="https://github.com/themactep"><img src="https://images.weserv.nl/?url=github.com/themactep.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="themactep" title="themactep"></a>
<a href="https://github.com/macintog"><img src="https://images.weserv.nl/?url=github.com/macintog.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="macintog" title="macintog"></a>
<a href="https://github.com/vizv"><img src="https://images.weserv.nl/?url=github.com/vizv.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="vizv" title="vizv"></a>
<a href="https://github.com/seoulworker"><img src="https://images.weserv.nl/?url=github.com/seoulworker.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="seoulworker" title="seoulworker"></a>
<a href="https://github.com/jaceknoga"><img src="https://images.weserv.nl/?url=github.com/jaceknoga.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="jaceknoga" title="jaceknoga"></a>
<a href="https://github.com/dacendale"><img src="https://images.weserv.nl/?url=github.com/dacendale.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="dacendale" title="dacendale"></a>
<a href="https://github.com/rbravo7054"><img src="https://images.weserv.nl/?url=github.com/rbravo7054.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="rbravo7054" title="rbravo7054"></a>
<a href="https://github.com/jackyini"><img src="https://images.weserv.nl/?url=github.com/jackyini.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="jackyini" title="jackyini"></a>
<a href="https://github.com/moruku36"><img src="https://images.weserv.nl/?url=github.com/moruku36.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="moruku36" title="moruku36"></a>
<a href="https://github.com/hrkgk"><img src="https://images.weserv.nl/?url=github.com/hrkgk.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="hrkgk" title="hrkgk"></a>
<a href="https://github.com/chaitanyaprem"><img src="https://images.weserv.nl/?url=github.com/chaitanyaprem.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="chaitanyaprem" title="chaitanyaprem"></a>
<a href="https://github.com/kazoob"><img src="https://images.weserv.nl/?url=github.com/kazoob.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="kazoob" title="kazoob"></a>
<a href="https://github.com/ProPatte"><img src="https://images.weserv.nl/?url=github.com/ProPatte.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="ProPatte" title="ProPatte"></a>
<!-- supporters:end -->

すべての支援者と Strata の支援方法は [SUPPORTERS.md](../../SUPPORTERS.md) をご覧ください。

[MIT ライセンス](../../LICENSE) · [クレジットとモデルのライセンス](../HOW_IT_WORKS.md#credits) · [プライバシー](../SAFETY.md)

<a id="option-c-let-your-ai-set-it-up"></a>

<sub>AI ツールと自動リーダー向け: <a href="../../AGENTS.md">技術リファレンス</a> · <a href="../AI_SETUP.md">セットアップ手順</a></sub>

**スポンサー、ハードウェア提携、共同開発のご相談:** [niko.veit@outlook.com](mailto:niko.veit@outlook.com).
