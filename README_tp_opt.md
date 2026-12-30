# Strata テンソル並列 TP 拡張（マルチ GPU / 異種 GPU 対応）

> **Strata-TP の全体像は [`README.md`](README.md) / [`README.ja.md`](README.ja.md) にまとめてあります。**
> このリポジトリはテンソル並列拡張から始まりましたが、現在では異種 GPU 上の **5 階層**（L1 VRAM 常駐 / L2 補助 GPU の動的エキスパートアリーナ / L3 Host RAM / L4 の NVMe `.bank128` ストレージ層 / L5 の HDD アーカイブ層）を 128 MiB バンク規格で統一し、生成の最中に配置カタログを読み直し（Step 5）、推論の合間に行を再量子化して `.bank128` バンクへ格納（結晶化）し（Step 6）、専用コードを持たないコンテナには母艦モデル自身が蒸留アダプタを自動生成して取り込む（Step 7）、さらにテキスト生成と並行して新しいエキスパートを育成するライブ Read-Write 蒸留（同梱の `xmoe_rw`）まで束ねた **Transformer Parallel & Read-Write エンジン** になっています。
> ここからは engine 側の TP / L2 tier の実装詳細・スイッチ・実測履歴だけを扱います。RW 側は [`xmoe_rw/README.md`](xmoe_rw/README.md)、Step 5〜7 の実装と実測（各段の実機 Gate C の合否を含む）は [`docs/step5_dynamic_catalog_staging_design.md`](docs/step5_dynamic_catalog_staging_design.md)、[`docs/step6_idle_quant_and_heterogeneous_routing_design.md`](docs/step6_idle_quant_and_heterogeneous_routing_design.md)、[`docs/step7_heterogeneous_distillation_and_naturalization_design.md`](docs/step7_heterogeneous_distillation_and_naturalization_design.md) に、**Step 8（ゼロブートのクラスタ先読み・無停止オンライン蒸留と常駐アイドルループ・本番 `8010` の 2 ルート運用と Step 8z の速度根治）は [`docs/step8_zeroboot_cluster_prefetch_and_coding_design.md`](docs/step8_zeroboot_cluster_prefetch_and_coding_design.md) に**、Step 7 と Step 8 の Python 土台は [`tools/`](tools) に置いてあります。

本家 Strata の既定挙動を 1 バイトも変えずに、2 枚以上への **テンソル並列（TP）** と、余力のある 3 枚目を
**L2 = エキスパート専用枠**として足す階層化を実装した fork です。追加した挙動はすべて既定 off のスイッチの
後ろにあり、設定が要求しない限り実行は本家と同じです。

機種名・固定ポート・特定のフォルダといった前提は外してあります。`git clone` のあと `./scripts/tp/install.sh`
を 1 回実行するだけで、そのマシンの GPU・CUDA・メモリ容量・memlock 上限からビルド対象と設定ファイルを決めます。
手順全体は [`scripts/tp/install.sh`](scripts/tp/install.sh) と [`scripts/tp/run.sh`](scripts/tp/run.sh) の中に
あります（英語は [`README_tp_opt.en.md`](README_tp_opt.en.md)）。

> **注記**: この strata-tp（strata fork）は **100% AI** です（engine 側の差分・インストーラ・検証スクリプト・
> この README を含む。人が担当したのは実行コマンドと実測値の回収のみ）。

| 項目 | 値 |
|---|---|
| 本家 base SHA | `03bb4f48b`（upstream/main、**0.2.24 / engine 0.1.72**）。`origin/main` の `24dfc5ed1` から 308 コミットを `--no-ff` で取り込み済み |
| 作業ブランチ | `feat/tp-0172-split1-installer`（0.1.72 取り込み・1 枚 L1 対応・汎用インストーラ）。engine 側の Phase 9-11 とそのハードニング（`audit_tables` の厳密化、`dyn_draft` の継続会話誤リセット防止）は `feat/tp-p10-p11-hardening` までで確定し、PR #5 で main へ統合済み。L2 tier 側は `feat/m3-2-dynamic-l2`（rev.15-M3-2 step 1）までを同系統へ取り込み済みで、その前段が `feat/m3-1-l2-host-dedup` |
| push 先（origin） | https://github.com/uta-kei02/Strata-tp.git |
| 本家（upstream） | push 禁止（`git remote set-url --push upstream DISABLED`） |
| 差分 | `git diff --binary 03bb4f48b` |

## クイックスタート（3 コマンド）

```bash
git clone https://github.com/uta-kei02/Strata-tp.git && cd Strata-tp
./scripts/tp/install.sh        # マシンを診断 → strata-tp.conf を生成 → engine をビルド → venv を作る
nano strata-tp.conf            # MODEL / MTP / TOKENIZER / PACK の 4 行を自分のパスへ
./scripts/tp/run.sh            # 事前検査 → プロセス群に上限を課す → サーバー起動
```

モデルロードに数分かかります。ポートが 200 を返しはじめれば準備完了です。

```bash
curl -s -o /dev/null -w '%{http_code}\n' http://127.0.0.1:8080/health
```

ビルド前・起動前に中身だけ見たいときの定番です。

```bash
./scripts/tp/install.sh --check     # 診断のみ。何も書き込まず、何もビルドしない
./scripts/tp/install.sh --dry-run   # 診断＋実際に走る cmake / venv コマンドを印字だけ（必ず 0 で終わる）
./scripts/tp/run.sh --check         # conf を解決し、GPU・VRAM・RAM・memlock・ポートまで検査して起動しない
./scripts/tp/run.sh --dry-run       # 同じ土台で、server.py が読む run config を stdout へ
```

`install.sh` の主なフラグ: `--no-build` / `--sm "75;120"` / `--cards "2;3"` / `--jobs N` /
`--build-dir DIR` / `--deploy` / `--config PATH` / `--force` / `--skip-venv` / `--python PATH` /
`--mode <auto|tp|tp+booster|l1+booster|single>` / `--preset <recommended|upstream>` / `--yes`。
`run.sh` の主なフラグ: `--model` / `--mtp` / `--tokenizer` / `--pack` / `--draft-vocab` / `--gpus` /
`--l2-gpu` / `--l2-pf` / `--l2-dec` / `--l2-drop-host` / `--moe-wshare` / `--l2-2q` / `--l2-2q-k` /
`--dyn-draft` / `--dyn-draft-m` / `--dyn-draft-meta` / `--port` / `--host` / `--max-context` /
`--config` / `--check` / `--dry-run` / `--write-config` / `--print-systemd` / `--no-server` / `--wait` /
`--exe` / `--host-ram-bw`。`--model` は分割 GGUF が入ったディレクトリを渡すと `*-00001-of-*.gguf` へ自動で解決します。
`--mtp` を省略すると MTP と `dyn_draft` を安全に飛ばして起動します。

## 対応ハードウェアと推奨構成

GPU の一覧（index・機種名・VRAM・compute capability）は `nvidia-smi` から、リンク状況は
`nvidia-smi topo -m` から、リンクの太さとメモリ帯域は次節のとおり読みます。機種名をコードに書いていないので、
次の 4 パターンどれでも素直に動きます。

| 構成 | `GPUS` | `L2_GPU` | 何をする構成か |
|---|---|---|---|
| ① 同種 2 枚の対称 TP | `0,1` | 未指定 | 2 枚で重みを切り、card 間交換を direct exchange / RCCL / CPU Hybrid TP で行う。L2 関連のスイッチは export 自体しない |
| ④ 異種 2 枚の 1 枚 L1 + ブースター | MTP 込みで空きが収まる 1 枚（基本はメモリ帯域が太い側。収まらないときだけ大容量側へ退避） | 余力の 1 枚 | `strata-split-1`（`NCARD=1`）が 1 枚で全モデルを処理し、もう 1 枚がエキスパート枠を担う。集合通信が存在しないので **`libnccl.so` 不要**（`NCCL_LIB = none` で起動可）。ブースターの PCIe が L1 より**細いか同じ**なら Prefill を流さず `L2_PF = 2`（resident-only: 重みは L1 が自前の太い PCIe で読む）。どちらか 1 枚ではモデルを載せられない異種 2 枚構成の定番 |
| ② 大容量同種 2 枚 + 別世代 1 枚 | 同種の大容量 2 枚 | 余力の 1 枚 | L1 = 2 枚の TP、L2 = 3 枚目をエキスパート 専用に切り、Prefill の加算項と Decode の arena 分を 3 枚目で演算する |
| ③ 同種 3 枚の対称 TP | `0,1,2` | 未指定 | TP を 3 枚へ広げる（`strata-split-3`）。エキスパートを 3 枚で切り、1 枚あたりの常駐分へ減る |

`install.sh` はこの判定を 5 軸ソルバーで解きます（`scripts/tp/tp_solver.py`、次節）。同一・同等の 2〜3 枚
→ ①か③、同種 2 枚 + 別種 1 枚 → ②、家族の違う 2 枚 → ④ がその基本の解です。`--mode` で強制も、対話では
番号選択もできます。`nvidia-smi topo -m` が `NVLink` を見せるとそのまま使い、**同一 PEX switch 直結の `PIX`
も TP を組めるリンクとして解禁**しました（score には小さな link ペナルティだけが乗ります）。`PXB` / `PHB` /
`SYS` では TP を組まず、CPU Hybrid TP の待機が効いてきます（`--dry-run` の `p2p:` 行に測った接続形態が出ます）。

## 役割の自動配置（`--mode`）とリンク・メモリ帯域の計測

`install.sh` は GPU を 1 バイトも確保せず（`nvidia-smi` と `/sys` の読み取り、`libcuda.so.1` の属性取得のみ）、
次の 2 本の帯域を測って役割を決めます。

| 測るもの | 取得元 | 計算式 |
|---|---|---|
| PCIe の**実効**上限帯域 | `nvidia-smi --query-gpu=pcie.link.gen.max,pcie.link.width.max`（情報が取得できない card は `/sys/bus/pci/devices/<bdf>/max_link_speed` と `max_link_width` で補完）。さらに**その card の上の bridge / root port の `max_link_speed` と `max_link_width` も読む** | 片方向 GB/s = レーン数 × 世代係数（Gen1 `0.25` / Gen2 `0.50` / Gen3 `0.985` / Gen4 `1.97` / Gen5 `3.94` / Gen6 `7.56`）。**gen と レーン数は別々に最小値**を取る（card が x16 を返していても slot が x4 なら x4）。`--check` には `PCIe Gen5x16 (~63.0 GB/s)` と出し、現在の Gen が落ちていれば `running Gen4x16 (...)`、配線が card より細ければ `, slot-limited Gen3x4 (~3.9 GB/s)` を添える |
| VRAM のメモリ帯域 | `python3` と `ctypes` で `libcuda.so.1` の `cuDeviceGetAttribute`（`MEMORY_CLOCK_RATE` = 36、`GLOBAL_MEMORY_BUS_WIDTH` = 37）。VRAM 確保 0 B・context 作成なし | GB/s = 実効クロック × バス幅 / 8 × 2。未取得の card は空のままにし、**planner はそこを不利にしないよう他 card の平均で埋める** |

取得を上書き・停止する environment: `STRATA_TP_MEM_BW="0:616.0,1:448.0"`（推定値を直接与える）、
`STRATA_TP_NO_CUDA_PROBE=1`（CUDA probe を飛ばす）、`STRATA_TP_PCI_SYSFS=<dir>`（`/sys/bus/pci/devices` の読み替え）。
driver 非同梱・モック環境では自動でフォールバックします。

**`pcie.link.gen.current` は計画に使いません**（`scripts/tp/tp_common.sh:650`）。driver はアイドル中の card を省電力状態へ
退避させるので、実機では Gen5 x16 の card がアイドル時に `Gen2`、Gen3 x4 の card が `Gen1` を返します。この現在値を
実効帯域へ織り込むと、同じマシンで `--check` を 2 回実行しただけで Prefill の役割と L1 の選びが入れ替わります。
計画は常に**配線が転送できる量**、つまり `min(gen.max, slot の max_link_speed)` と `min(width.max, slot の max_link_width)`
で組みます。現在値は `running Gen2x16 (8.0 GB/s)` として添えるだけで、`gen.max` と slot 情報の両方が取れない card
だけが代替として現在値を使います（`width.max` が取れず現在値だけ狭い場合も、配線の下限として採用）。

**`auto` は 5 軸ソルバーが決めます**（`scripts/tp/tp_solver.py`・Python 標準ライブラリのみ・card は最大 8 枚）:

配置の判定は Bash の単純ルールから Python の総当たりへ切り出しました。`install.sh` も `run.sh` も既定で solver を呼びます（`scripts/tp/tp_common.sh:1514`）。python3 が無い環境だけが `STRATA_TP_SOLVER=0` の従来ルールへ移行します。候補は「L1 group × tier card × `L2_PF`」の全列挙で、同一 card ×8 の入力でも 1,031 候補を 23.9 ms で評価し終えます。モデル寸法は `run.sh` が実 GGUF の合算サイズと max ctx を渡すので（`scripts/tp/run.sh:395`）、78 GB 級の既定値で見積もったまま計画することはありません。

**① ハード制約**（通過しない候補は score を見る前に外れ、理由が `skipped:` 行に出ます）:

| 制約 | 内容 |
|---|---|
| toolchain 世代 | CUDA 13 以上は `sm_70` を build できないので、`sm_70` を含む候補は理由付きで除外し、残り（例: 2080 Ti ×2 + 5070）で最適解を出します（`scripts/tp/tp_solver.py:123`、除外の理由文は `:634`）。1 枚も build できなければ診断エラーで止まります |
| TP を組める group | 枚数は 1/2/3/4/6/8（エンジン `engine/src/split/CMakeLists.txt:140` の許可列と同一）、同 arch かつ VRAM 差 15% 以内、かつ全ペアが `NV#` か `PIX`（同一 PEX switch 直結）。chipset 越しの `SYS` / `PHB` では TP を組まず、`--mode tp` か `--force` のときだけ warning 付きで通します（`scripts/tp/tp_solver.py:425`） |
| MTP 必須の実空き VRAM | 搭載容量ではなく `free_gib` で比べます。1 枚 L1 は dense 重み + **MTP head** + KV cache で **12.90 GiB**（自動 reserve 10.00 + エキスパート枠の下限 2.90）、2 枚 group なら **9.55 GiB**（8.10 + 下限 1.45）を空ける必要があり、描画あり card（`display_active`、または 0.8 GiB 以上使われている card）からはさらに 1.0 GiB 控除します（`scripts/tp/tp_solver.py:291`、`:334`）。reserve は空きが豊かな card では 1 割の余白ぶん自動で上がるので、usable 21.00 GiB の 22 GB なら 1 枚の閾値は 13.55 GiB になります（次の「9 割」節）。収容できる card が無いときは MTP を勝手に off にせず、理由と対処案（大容量 card を足す / 軽量モデル / `--drafting off`）を出します |
| UMA（DGX Spark GB10 / Jetson AGX Thor 等）の二重計上 | 統合メモリ card は「L1/L2 割当 + Host 残余のエキスパート + 語彙表 + 6.0 GiB margin」が `ram_avail_gib` を超えた時点で候補から落ちます（`scripts/tp/tp_solver.py:345`）。tier に選ばれたときは `L2_DIRECT_LOAD = 1` を自動で強制して Host 側の二重保持を消します（`scripts/tp/tp_solver.py:893`）。`host_link` は物理直結なので `mem_bw` と同値として扱います。GB10（`sm_121`）・Jetson AGX Thor（`sm_110`）は 273 GB/s の共有メモリとして登録済みで、`nvidia-smi` が `memory.total` / `memory.free` を `[N/A]` で返す実機でも `/proc/meminfo` の `MemTotal` / `MemAvailable` へ自動でフォールバックするので読み取りに失敗しません（`scripts/tp/tp_common.sh:67`、統合メモリ名の判定は `:39`） |

**② 5 軸スコア**（通過候補ごとに「1 decode round の見積時間」を計算し、最小の 1 案を選びます）:

| 軸 | 内容 |
|---|---|
| L1 の合計メモリ帯域と TP 同期 | `mem_bw` の総和 × link 別係数（`N` 1.00 / `NV` 0.98 / `PIX` 0.94 / `PXB` 0.90 / `PHB`・`SYS` 0.85）× 1 枚増えるごとに 1.5% の同期コスト（`scripts/tp/tp_solver.py:86`、`:88`）。Decode は token ごとに重みを読み切るため、この値が実質のスループットです。UMA だけを L1 にした場合は共有メモリを 45% 使えると見ます（`:89`） |
| tier card の自前 VRAM × link 品質 | arena 常駐のエキスパートは tier が**自前のメモリ帯域**で読み、link を渡る分は window の activation と生成結果の受け渡しだけなので、`mem_bw × link 品質`（8 GB/s 以下で 0.85、30 GB/s 以上で 0.97）で評価します（`scripts/tp/tp_solver.py:152`、`:496`）。**同一 PEX switch の共有 uplink は枚数で按分**するので、switch 配下の 2 枚を足しても上流帯域を二重計上しません（`scripts/tp/tp_solver.py:452`） |
| Host 残余と Prefill 補正 | arena を出たエキスパートは熱度カーブ（27.5 GiB で読み取りの 86%、次の 5.5 GiB で +5 点という実測点に合わせた冪乗 0.34）で hit 率に直します。arena 外の総量には Prefill 補正 0.05 倍を足します（`scripts/tp/tp_solver.py:145`、`:496`） |
| 5 軸目: Host RAM の実効帯域 | どちらの card にも載らなかったエキスパート（L3 扱い）は `min(host_ram_bw_gbs, L1 pool の link 合計)` で読むとして見積もります（`scripts/tp/tp_solver.py:482`、`:531`）。2ch DDR4（約 35 GB/s）は 2ch DDR5（約 70 GB/s）の**約 2 倍**この枠を消費するので、DDR4 の環境では card 側の収容率と `L2_DIRECT_LOAD = 1` が強く選ばれます（`scripts/tp/tp_solver.py:891`、`:893`）。shared-memory card が絡む場合はさらに `UMA_L3_SHARE = 0.5` を掛けます。GPU が同じメモリバスを奪うためで、この構成では外付け dGPU = L1 / UMA 本体 = tier が自然に最良解になります（`scripts/tp/tp_solver.py:94`、`:535`）。`--host-ram-bw` / `STRATA_TP_HOST_RAM_BW` / conf の `HOST_RAM_BW` で実測値を上書きでき、未取得のときは DIMM 表 → SoC 名 → `uname -m` の順で推定します（`scripts/tp/tp_common.sh:893`）。`aarch64` で L3 残余が残るプランには CPU Hybrid TP に関する注記を添えます（`scripts/tp/tp_solver.py:915`） |
| 余力の案内 | 採用された解に含まれなかった card は `spare:`（待機させるか別ポートの補助モデルに使う）と `tier next time:`（エンジンが複数 tier に対応したとき、追加する価値のある順）に出します（`scripts/tp/tp_solver.py:914`） |

**③ 自動で決まるスイッチ**（`--check` はそれぞれの理由を 1 行ずつ出します）:

| キー | 決め方 |
|---|---|
| `L2_PF` | tier の実効 link が L1 の 1.5 倍以上太いか、tier が L1 全体の link 合計より太ければ `1`（streamed slot を抱えるフルブースター）。同等か細い場合は `2`（resident-only: tier は Host から重みを 1 バイトも受け取らず、arena 常駐分だけを演算して加算項を返す。Host 残余は pool が自前の link で読む。streamed slot が 0 B なのでその枠ごと arena に戻る）。UMA の tier は `1`（`scripts/tp/tp_solver.py:564`） |
| `L2_DIRECT_LOAD` | `L2_PF = 2`、UMA の tier、Host RAM が逼迫するとき（`ram_pressure`）のいずれかで `1`。arena 常駐のエキスパートを page-locked RAM に一度も載せません（`scripts/tp/tp_solver.py:893`） |
| `L2_DYN` / `L2_2Q` | L1 + tier でエキスパートの読み取りを 99% 以上賄えるなら `L2_DYN=0` `L2_2Q=0`（バックグラウンド転送に残った分が無い）。tier link が 15 GB/s 以上なら `L2_DYN=2`、計測後に `L2_2Q=1`（`K=8` / `HYS=2.0` / `MIN_HEAT=4.0`）が効く旨を添えます。8 GB/s 以下なら `L2_DYN=2` の path 境界主体で `L2_2Q=0`（細い回線をバックグラウンド転送に取られないため）。**`L2_2Q` は常に既定 off**（opt-in）です（`scripts/tp/tp_solver.py:586`） |
| `L2_GIB` | 見込みが 8 GiB を超えるときだけ conf へ書きます。`L2_PF=1` は `0.8 × GiB − 2`（streamed slot 4 枠ぶん）、`L2_PF=2` は `0.9 × GiB`（slot が無いぶん arena）。22 GB card なら 15 / 19、12 GB card はエンジン既定の 8.0 GiB のままです（`scripts/tp/tp_solver.py:470`、`:910`） |
| conf へ書く推奨値 | `--preset recommended`（既定）は `L2_PF=<auto>` / `L2_DEC=1` / `L2_DROP_HOST=2` / `L2_DYN=<auto>` / `MOE_WSHARE=1` / `DYN_DRAFT=1` / `DYN_DRAFT_M = 49152 × 枚数`（16384..131072）を自動で埋めます。`--preset upstream` は何も埋めず、conf のコメントアウト＝本家同一挙動です |

**④ 代表構成**（`out/_work` の solver テストで assert 済みの 11 構成）:

| 構成 | 選ばれた解 |
|---|---|
| DGX Spark GB10 128 GB UMA（273 GB/s）+ 外付け RTX 5060 Ti 16 GB（448 GB/s / USB4 x4） | L1 = 5060 Ti 16 GB（MTP あり）、tier = Spark UMA（`L2_PF=1` / `L2_DIRECT_LOAD=1` / `L2_2Q=0`）。Spark 単体の L1 は共有メモリ予算で除外されるので、Host RAM を二重に予約しません |
| RTX 5060 Ti 16 GB（Gen5 x8・描画あり空き 14 GiB）+ RTX 3060 12 GB（x4） | L1 = 5060 Ti、tier = 3060（`L2_PF=2` / `L2_DIRECT_LOAD=1` / バックグラウンド転送は保守設定） |
| RTX 5060 8 GB（空き 7 GiB）+ RTX 3060 12 GB（空き 11.5 GiB） | 5060 8 GB は 1 枚構成のデコーダが必要とする実空き（78 GB 級 64K・MTP 必須で 12.90 GiB、テストで assert した 48 GB 級 32K でも 9.05 GiB）を空き 7 GiB では満たせず自動除外 → L1 = 3060 12 GB、tier = 5060（`L2_PF=1` で Prefill を主導）。78 GB 級 64K のままでは 12 GB 単独も 12.90 GiB に足りないので、solver は MTP を勝手に切らず fail-closed します。物理スロットの入れ替えは不要 |
| RTX 5070 12 GB（Gen5x16・描画あり空き 9.1 GiB）+ RTX 2080 Ti 22 GB（Gen3x4・空き 21.3 GiB） | 描画あり 5070 は MTP 込みで収まらないため自動回避 → L1 = 2080 Ti 22 GB、tier = 5070（`L2_PF=1`） |
| RTX 2080 Ti 22 GB ×2（Gen3x4 + NVLink）+ RTX 5070 12 GB（Gen5x16） | `tp+booster`（`GPUS=1,2` / `L2_GPU=0` / `L2_PF=1` / `L2_DROP_HOST=2`）。本番と同じ形になります |
| V100 16 GB ×4（`sm_70` / NVLink）+ 2080 Ti 22 GB ×2 + 5070 12 GB の 7 枚 | CUDA 12.8 では L1 = V100 ×4（TP=4）+ tier = 5070、CUDA 13.1 では `sm_70` 4 枚が toolchain 除外され L1 = 2080 Ti ×2 + tier = 5070 へ warning 付きフォールバック。2080 Ti ×2 は `tier next time:` に残ります |
| PEX88048 switch 配下の RTX 3060 12 GB ×2（`PIX` / Gen4x16・共有 uplink Gen4x16） | `PIX` 検出で TP=2 が解禁（`GPUS=0,1`）。共有 uplink は按分されて片側 15.75 GB/s、L3 読みは 31.5 GB/s で二重計上なし |
| 同一 card ×8 | 8 枚の TP が解けること、50 ms 以内に結果が返ること |
| RTX 5060 8 GB 単体（78 GB 級・MTP 必須） | 収容不可 → MTP を切らずに理由付きで fail-closed |
| Jetson AGX Thor 128 GB（`sm_110` / 273 GB/s UMA / `aarch64`）+ 外付け RTX 5070 Ti 16 GB（896 GB/s / M.2 Gen5 x4） | L1 = 5070 Ti（MTP あり）、tier = Thor UMA（`L2_PF=1` / `L2_DIRECT_LOAD=1` / `L2_2Q=0` / L3 残余 0%）。Thor 1 枚を L1 にする構成より、外付け dGPU を L1 にした構成のほうが高速で、L3 残余が消えるので `aarch64` の CPU Hybrid TP 注記も出ません |
| 2ch DDR4（35 GB/s・64 GB RAM）+ RTX 5060 Ti 16 GB + RTX 3060 12 GB（x4） | 同じマシンで RAM 帯域だけ DDR5（70 GB/s）にすると L3 落ちコストが約半分（35 GB/s で 8.44 ms / 70 GB/s で 4.69 ms）。DDR4 では card 収容と `L2_DIRECT_LOAD = 1` がより強く選まれ、解は `L1 = 5060 Ti` / `tier = 3060` / `L2_PF=2`、`VRAM_RESERVE` は 8.4 GiB 以上になります |

**止まり方**: `install.sh` は指定した `--mode` がその枚数で成立しないとき **`rc 3`**（`scripts/tp/install.sh:334`、`:345`）。`--mode auto`（既定）は card 情報が何も取得できなくても warn に留まり、toolchain 診断と conf 生成は続けます。`run.sh` は `--gpus` / `--l2-gpu` で明示した card が MTP 込みで収まらないとき、起動前に **`rc 63`** で止まります（`scripts/tp/run.sh:799`、rc 一覧は `scripts/tp/run.sh:54`）。`--check` と `--dry-run` では warn に留まります（`scripts/tp/run.sh:818`）。`--force` は `SYS` / `PHB` の TP など soft rule を通すためのフラグで、MTP の収容制約を無視にはしません。

**実測例（本機で `--check` を実行した 2 例。GPU は占有していません。原文は 1 行の出力ですが、読みやすくするためここで折り返しています）**:

```text
# 3 枚（5070 12 GB / 672 GB/s / Gen5x16 ＋ 2080 Ti 22 GB ×2 / 各 616 GB/s / NVLink、Gen3x4 スロット）
$ ./scripts/tp/install.sh --check
  mode: tp+booster, recommended preset
  why:  pool[1,2] score 1189 GB/s combined VRAM bandwidth, NVLink link, reserve 8.94 GiB per card
  why:  card 1 keeps 21.00 GiB usable, 12.06 GiB free for experts, reads host RAM at 3.9 GB/s
  why:  booster[0] rtx 5070 (11.94 GiB, 672 GB/s VRAM, 63.0 GB/s to host RAM), arena 8.00 GiB,
        652 GB/s of VRAM answered over a 63.0 GB/s link
  why:  machine RAM answers 45.0 GB/s, so the reads that fell out of both cards cost 11.85 ms of a round,
        reached through 7.9 GB/s of pool link
  L2_PF would be 1: the booster card 0 link is 16.0x wider than the decode pool (3.9 GB/s), so prefill flows to it
  L2_DIRECT_LOAD would be 1: the tier's experts go straight into its arena, they never enter page-locked RAM
  back channel: the tier link is 63.0 GB/s, so the hot experts move in on their own: L2_DYN=2; ...
  fit:    pool 0.823 tier 0.084 host 0.093, about 31.203 ms per decode round
  room:   nothing on this box had enough VRAM free while the rest of it runs, so the cards were planned
          against their installed VRAM; free the desktop or add a card before trusting a tight fit
  note:   host RAM is tight for this plan: the 16.7 GiB that stays on RAM plus the tables needs 29.4 GiB
          and only 15.0 GiB is free, so the loader goes straight to the arena
  -> GPUS = 1,2   L2_GPU = 0   L2_PF = 1   L2_DYN = 2   L2_DROP_HOST = 2   L2_DIRECT_LOAD = 1   VRAM_RESERVE = 8.94

# 同じマシンで「1 枚 L1 + tier」の構成を指定した場合
$ ./scripts/tp/install.sh --mode l1+booster --check
  mode: l1+booster, recommended preset
  why:  pool[1] score 616 GB/s combined VRAM bandwidth, one card link, reserve 10.65 GiB per card
  why:  card 1 keeps 21.00 GiB usable, 10.35 GiB free for experts, reads host RAM at 3.9 GB/s
  fit:    pool 0.617 tier 0.133 host 0.251, about 98.621 ms per decode round
  spare:  card 2 is not in this plan: leave it idle or serve a second port with it
[warn]   skipped: card 0 (rtx 5070) has 0.82 GiB usable while the rest of the box runs; a 1-card pool must
         keep 12.90 GiB of that for the dense weights, the MTP head and the KV cache, which leaves less than
         the 2.90 GiB an expert pool needs
  -> GPUS = 1   L2_GPU = 0   L2_PF = 1   L2_DIRECT_LOAD = 1   VRAM_RESERVE = 10.65
```

上の 2 例は 5070 が描画中で空き 0.82 GiB、2080 Ti 側は本番サーバーが稼働しているため空き 0.15 / 0.17 GiB しかなかったので実空きでは全員落ち、`room:` 行が示すとおり **server を止めた状態の搭載 VRAM** で計画した結果です（2 例目では落ちた card の warn が 3 枚分、`spare:` のあとに出ます）。空き 9.1 GiB の描画あり 5070 を MTP 必須制約で除く挙動は、代表表の 4 行目（mock）で assert しています。2 例目の `reserve 10.65 GiB per card` は conf へ書く `VRAM_RESERVE = 10.65` と**同一の値**で、1 枚の基礎値 9.50 に 1 割の余白（1.15 GiB）を戻した自動値です。予約は solver が 1 箇所だけで決め、`install.sh` も `run.sh` もその値をそのまま書くので、表示と設定がズレることはありません。

arch の向きが逆でも形は変わりません。上の実測例は pool が旧 arch（`sm_75`）で tier が新 arch（`sm_120`）で、
逆に L1 が新 arch・tier が旧 arch でも同じ解き方です。エンジンは tier 側の capability を読むだけで分岐しません
（`engine/src/split/src/l2_offload.cu:2024` で記録し、`engine/src/split/src/l2_offload.cu:2315` の 1 行ログに
出すだけ。`l2_offload.cu` / `l2_dec.cu` / `l2_pf.cu` / `l2_q2_core.hpp` に `FNX_ARCH` 分岐は 1 本も無く、
アリーナ容量も tier 自身の空きから決まります）。build 対象の下限は**アクセスできる card のうち最古**に置き、新しい arch は
本物 SASS で同梱するので、どちらの card も JIT なしで動きます（`--check` の `build targets:` と
`plus real SASS for ...` の 2 行に出ます）。
ただし下限が `sm_75` であることは、`sm_80` 以上で有効な最適化（`engine/src/split/src/kernels.cu:1496`、
`attn_prompt_i8.cuh:17`、`gdn_tc_prompt.cuh:12`）が 5070 側でも働かないことを意味します。旧 card を残すための
安全側選択であり、5070 だけで動かす構成（`--mode single`）ではこれらの最適化が復活します。

TTY の対話でのみ、成立する配置を番号で選べます（Enter = 推奨）。`--yes` / `--check` / `--dry-run` /
パイプ実行では待ちません。

`run.sh` も同じ planner を使うので、`GPUS` が 1 枚で `L2_GPU` が入っていれば `strata-split-1` を自動解決し、
`libnccl.so` が無い環境でも `--check` / `--dry-run` / 起動ができます。

常駐させたい環境には `run.sh --print-systemd` が `systemd --user` の unit 雛形を stdout へ出します
（登録も起動もしません）。

必要になるもの:

- **ビルドに**: `nvcc`（CUDA Toolkit）・`cmake` 3.24 以上・`ninja` または `make`・`g++`。揃わなければ
  `install.sh` が導入コマンドを提示し、ビルドだけ `rc 61` になります（CUDA なしでも `--no-build` で設定だけ作れます）。
- **実行に**: CUDA が動く driver と **NCCL**。`libnccl.so.2` は標準パス・conda・pip の
  `nvidia-nccl-cu*`・`ldconfig` から自動探索し、見つからなければ engine 自身が起動時に dlopen します
  （`engine/src/split/src/hip/rccl_dl.hpp`）。NCCL 欠落はビルドの停止理由になりません。
- **メモリ**: `MEM_CAP_GIB` と `MLOCK_MAX_GIB` を RAM と `ulimit -l` から算出します。`memlock` が低い環境では
  major fault が増えて遅くなります（トラブルシューティング参照）。
- **Python**: `terminal/serve/server.py` 用 interpreter。`install.sh` が `.venv-tp` を作ります（git 管理外）。
  既存の環境を使うなら `--skip-venv` か `STRATA_TP_PYTHON` で指定できます。

## install.sh が自動で決めること

| 決めるもの | 入力 | 出力（`strata-tp.conf` へ書く） |
|---|---|---|
| 役割の配置（`GPUS` / `L2_GPU` / モード） | `nvidia-smi` の index・機種・VRAM・arch・PCIe、`libcuda.so.1` のメモリ帯域、`nvidia-smi topo -m`（前節の score 判定） | `GPUS = 1,2` / `L2_GPU = 0`、または 1 枚 L1 なら `GPUS = 1` / `L2_GPU = 0` |
| ビルド対象 arch | アクセスできる card のうち**最古**の capability | `-DSTRATA_SPLIT_ARCH`、他は `STRATA_SPLIT_FAT_ARCHS` で本物 SASS として同梱（PTX JIT なし） |
| ビルド対象 executables | 役割配置が決めた pool の枚数 | `-DSTRATA_SPLIT_CARDS=2`（1 枚 L1 なら `=1` の `strata-split-1`。`--cards "1;2"` で併せ持ち） |
| 並列数 | `MemAvailable`（nvcc / g++ 1 プロセス ≈ 3 GiB）と `nproc` | `--jobs = min(MemAvailable/3, nproc/2)`。総 RAM ではなく**空き RAM** 基準で決めるため、デスクトップ操作を阻害しません。明示 `--jobs N` が最優先 |
| メモリ上限 | RAM 合計・現在の available・`ulimit -l` | `MEM_CAP_GIB` / `MLOCK_MAX_GIB` / `MEM_SWAP_MAX`。上限は需要ではなく cap なので、engine に実際に空く分は `allowance` 行として出します（次の節） |
| VRAM 予約 | 1 枚あたりの空きから KV・workspace・runtime に残す分。**予約を課すのも clamp するのも `GPUS` の pool だけ**なので、その pool に入る最小 card の実容量だけを入力します（engine も `engine/src/split/src/model.cpp:1888` の loop で pool の card だけに予約を求める）。tier card は dense 重みを一切持たないので、**`L2_GPU` は予約の計算にも clamp にも入りません** | solver の `reserve_per_card` が単一の情報源です（`scripts/tp/tp_solver.py:291`）。2 枚以上は `max(8.2, 15.2) / 枚数`（22 GB 2 枚で **7.60** / 3 枚 5.07 / 4 枚 3.80）を 40 % × pool 最小 card と下限 2 GiB で clamp。**1 枚は分割先が無い**ので 48 層分の dense 全幅 + MTP + KV + workspace を単独で載せる frame **9.50 GiB**（78 GB 級・64K ctx・MTP ON で load のあとにも生き残る値。上限 11.50 と 60 % × card と `dense + MTP + KV` 8.2 GiB の下限、12 GB と 8 GB は下限の 8.20 が効く）。自動値には固定費を引いた残りの 1 割（下限 0.5 GiB）を余白として上乗せします（次の節、`scripts/tp/tp_solver.py:318`）。実測の auto は 22 GB ×1 で **10.65**、22 GB ×2 で **8.94**、16 GB で 10.05、12 GB で 8.70、12 GB ×2 で 5.42。`install.sh` も `run.sh` もこの値をそのまま `VRAM_RESERVE` に書くので、`why:` 行の `reserve ... per card` と conf の値は常に一致します。枠が効いたときは `--check` が理由を添えます。古い 6.80 では 12 GB の 1 枚 L1 が load 途中で溢れ、pool 側の 7.60 が tier の 12 GB で 4.78 まで引き下げられると実機で OOM しました |
| Host RAM の実効帯域 | `dmidecode` の DIMM 表（読み取れる環境だけ）→ SoC 名（GB10 / DGX Spark / Thor = 273、Grace = 500、Orin = 205）→ `uname -m`（`aarch64` 200 / それ以外 45）の順で推定 | conf には `HOST_RAM_BW` として残します（launcher と solver が読む値で、engine env にはしません）。`--host-ram-bw` / `STRATA_TP_HOST_RAM_BW` が最優先。5 軸目の L3 コストと `L2_DIRECT_LOAD` の自動判定に使い、`ram_bw` 行と理由行に実測値を出します |
| L2 のエキスパート枠 `L2_GIB` | ブースターの VRAMと `L2_PF` の 2 入力。`L2_PF = 1` は `0.8 × GiB − 2`（streamed slot 4 枠ぶんを空ける）、`L2_PF = 2` は slot が無いので `0.9 × GiB`。いずれも下限 8 GiB | 8 GiB を超えるときだけ書く（22 GB なら `L2_PF = 1` で 15 / `L2_PF = 2` で 19）。書かない場合はエンジン既定 8.0 GiB。実枠はエンジンの空き VRAM 計算がそこからさらに絞る |
| L2 常駐分のロード経路 | `L2_PF` の判定と同じ材料（実効 PCIe）。resident-only を選んだときだけ `L2_DIRECT_LOAD = 1` を添える | conf 生成時に `L2_PF = 2` の組のみ記入（既定 off）。`--l2-direct-load 1` でも切れる |
| CPU 上限 | thread 数と cgroup の可否 | `CPU_PCT`、`USE_CGROUP = auto` |

### 自動計算は card の最後の 1 割を予約へ戻します

自動で決まる予約は「ちょうど載る値」ではなく、固定費を引いた残りの **9 割だけをエキスパートに割り当て**、残り 1 割
（下限 0.5 GiB）を予約へ戻します。Prefill buffer と CUDA Graph がその領域をロードの **あと**に確保するからです。
実測で 22 GB 1 枚 L1・64K ctx・MTP ON の `VRAM_RESERVE = 8.50` は 12.82 GiB のエキスパートを割り当てて一度はロードを
通りましたが、dense 集合のあとの残り **2,071 MiB** へ KV cache が 940 MiB を確保した直後の Prefill buffer
（24 MiB）で **残り 3 MiB** が無くなりました。1 枚構成が単独で負担する固定費は **9.3〜9.5 GiB** なので基礎値は
9.50 GiB です（`scripts/tp/tp_solver.py:64`）。上乗せは `base + max(0.5, 0.10 x (pool 最小 card の実 usable - base))`
で、usable は pool の最小 card（`scripts/tp/tp_solver.py:283`）に対して見るため、空きが豊かな card ほど自動値も
閾値も上がります。本機で `--check` が出した値:

| pool | 基礎固定費 | 自動 `VRAM_RESERVE` | エキスパートに残る枠 |
|---|---|---|---|
| 22 GB ×1 | 9.50 | **10.65** | 10.35 GiB（usable 21.00） |
| 16 GB ×1 | 9.50 | 10.05 | |
| 12 GB / 8 GB ×1 | 8.20（`dense + MTP + KV` の下限） | 8.70 | |
| 22 GB ×2 | 7.60 | **8.94** | 12.06 GiB（usable 21.00） |
| 12 GB ×2 | 4.80 | 5.42 | |

pool に入れるかを見る実空き閾値は `自動 VRAM_RESERVE + エキスパート枠の下限`（1 枚 2.90、枚数で按分）で、1 枚なら最低
**12.90 GiB**、2 枚なら最低 **9.55 GiB** を空けている card だけです。明示した値はこの 9 割式を通らないので、
詰めたい人は conf の `VRAM_RESERVE` か `--vram-reserve-gib`（例: 22 GB ×2 なら `7.60`）で上書きできます。
tier card は dense 集合を持たないためこの予約にも clamp にも入らず、`run.sh` の空き検査も `L2_RESERVE_GIB`
+ arena 余白 0.5 GiB（既定 2.5 GiB）で**別枠**です（`scripts/tp/run.sh:723`）。

### メモリ上限は需要ではなく cap です

`MEM_CAP_GIB` は cgroup の `MemoryMax` として課す上限で、process group がそこを越えたときだけ効きます。
「いま空きが少ないから起動しない」値ではないので、`run.sh` の判定は engine が Host RAM を計画するときと
同じ数に揃えました。engine は `ram_allowance_gib()`（`engine/src/tpopt/tp_opt.hpp:102-107`）を読み、
上限からマシン上の他のプロセスがすでに確保している分（`MemTotal - MemAvailable`。kernel は clean な page cache を
available に数えるので、GGUF の読み込み cache はここへ出ません）を差し引き、さらに `MemAvailable` を
越えない範囲に収めた **engine に実際に空く残枠** を決めます。`run.sh` は同じ数を `tp_ram_allowance_gib()`
として同じ式で評価し、stop は 2 つだけに絞りました。

1. `MEM_CAP_GIB` が搭載 RAM を越えている → `rc 62`（どの cgroup でも確保できない値なので設定ミスとして停止）
2. 残枠から `RESERVE` を引いた値が 8 GiB 未満 → `rc 62`（Host RAM 上のエキスパート台帳を `FNX_RAM_MIN_GIB` 6.0
   （`model.cpp:2034`）の下限の上に載せ、`FNX_RAM_MARGIN_GIB` 4.0（`model.cpp:2035`）もそこへ収めるため）

61 GiB の環境で `MemAvailable = 51 GiB`・`MEM_CAP_GIB = 55` なら残枠は 45 GiB なので `--force` 無しに起動します。
`install.sh --check` は同じ残枠を `allowance` 行として出し、`run.sh` は起動前に
`[mem] ceiling 55 GiB of 61 GiB RAM: 45 GiB free for the engine` として出力します。止まるのは
`MemAvailable < MEM_CAP_GIB` のときではなく残枠が 8 GiB に届かないときだけで、本番サーバーが RAM を確保したままの状態で
既定 cap に到達して止まるのは正しい挙動です（そこは `--force` で警告へ落とせます）。

`--check` の `MISSING` 行は「何が無く、どのコマンドで入るか」を 1 行で出します。判定コード:

| rc | install.sh | run.sh |
|---|---|---|
| 0 | 診断で問題なし / `--dry-run` 完了 / インストール成功 | 起動完了・`--check` 全項目通過 |
| 2 | 引数が不正 | 引数が不正、または engine にビルドのある枚数でない |
| 3 | 役割配置が決まらない。`nvidia-smi` が応答しない／`--mode` を明示したのにその枚数で成立しない（`tp` に 1 枚、`tp+booster` に余りが無い 等）。`--mode auto` は warn に留まり診断と conf 生成は続く。MTP を載せられる card が 1 枚も無いときもここで、MTP は自動で off にしません | split engine の実行ファイルが無い（`install.sh` を実行するか `--exe` で指定する） |
| 4 | — | `USE_CGROUP=on` なのに `systemd-run --user` の scope が作れない |
| 5 | — | `terminal/serve/server.py` の python が無い（`--no-server` は engine 単体） |
| 6 | — | `--model` / `--mtp` / `--tokenizer` / `--pack` のパスに実体がない |
| 61 | CUDA ビルドを要求されたのに toolchain が足りない | TP card の空き VRAM が約束した予約を下回っている |
| 62 | — | メモリ上限がこのマシンに合っていない（搭載 RAM を越えているか、上限から engine に残る枠が 8 GiB に足りない） |
| 63 | — | `--gpus` / `--l2-gpu` で指定した card に MTP 込みのモデルが収まらない（`--check` と `--dry-run` は warn に留まる） |
| 64 | — | ポートが既に応答中、または `--l2-gpu` が TP 済みの card を指している |
| 65 | — | `CUDA_LAUNCH_BLOCKING` が立っている（この engine の集合通信 setup はハングする） |
| 66 | — | switch が互いに矛盾している（Host の MoE worker を閉じたまま、tier に Decode の演算と Host 原本なしのロードを要求した） |

`CUDA_LAUNCH_BLOCKING` は `--force` でも拒否です（安全側の絶対条件）。それ以外は `--force` で警告に落とせます。

## run.sh の解決順と設定ファイル

優先順位は **引数 > 環境変数 `STRATA_TP_*` > `strata-tp.conf` > 既定** です。どの経路でも設定しなかった値は
**export しません**。つまり「未設定」は「off にした」ではなく「engine 自身の既定」を意味し、conf も引数も
無い実行は environment のレベルまで本家の実行と同じになります。

`strata-tp.conf` は `KEY = VALUE` の 1 行 1 項目で、雛形は
[`scripts/tp/strata-tp.conf.example`](scripts/tp/strata-tp.conf.example) です。値がコメントアウトされた行は
「未設定」です。conf に無いキーを書くと 1 行警告して無視します。生成先は既定でリポジトリルート、`--config`
で変えられ、`.gitignore` 済みです。

conf キーと engine の env は、`FNX_` を除いた同名です。例外は次に限ります。

| conf / `STRATA_TP_*` | engine が読むもの |
|---|---|
| `VRAM_RESERVE` | `FNX_VRAM_RESERVE_GIB` |
| `HOST_RAM_GIB` | `FNX_EXPERT_RAM_GIB` |
| `MAX_CTX`（`MAX_CONTEXT` も可） | `FNX_MAX_CTX` |
| `MEM_CAP_GIB` | `FNX_RAM_LIMIT_GB`（cgroup の `MemoryMax` と同時に課す） |
| `CPU_PCT` | `FNX_CPU_PCT`（cgroup が無いときは `FNX_CPU_THREADS` も） |
| `NCCL_LIB` | `FNX_RCCL_LIB`（`none` = 探さない） |
| `HOST_RAM_BW` | engine env ではなく launcher と solver が読む（`--host-ram-bw`）。L3 読みの見積もりだけを変える |
| `WAIT_MODE` / `HOT_US` / `PARK_MS` / `IDLE_US` / `SPIN_PAUSES` / `SPIN_SLEEP_MS` / `WATCHDOG_S` | `FNX_TP_*` の同名 |
| `LOG` / `EXE` / `BUILD_DIR` / `RUN_JSON` / `DRAFTING` / `LAYER_SPLIT` / `VISION` | launcher か run config 側で使う（engine env ではない） |

回避策として、run config の `env` は `FNX_*` と `STRATA_TP_*` をそのまま残します。この docs に載っていない
新しい `FNX_*` も、シェルに export すれば engine まで届きます。

cgroup は `systemd-run --user` の scope で `MemoryMax` / `CPUQuota` / `MemorySwapMax` を課します。user systemd
が無い・cgroup v1・コンテナの中、といった環境では**自動でソフト上限（soft cap）へ移行します**（engine 自身の上限だけ使う）。
`USE_CGROUP = on` にすると scope が作れないとき起動を拒否するので、監査したい用途に使えます。

## 機能・チューニング一覧

すべて既定 off、`L2_GPU` を指定しない構成では `FNX_L2_*` すら export しません。

### 本番推奨（最も長く安定稼働している組み合わせ）

| 設定 | 値 | 入れ方 |
|---|---|---|
| Phase 9 のエキスパート 重み共有 | `MOE_WSHARE = 1` | conf、または `--moe-wshare 1` |
| L2 arena の動的入替 | `FNX_L2_DYN = 2` | conf キーは無い。起動するシェルで `export FNX_L2_DYN=2` |
| 動的 Draft 語彙 | `DYN_DRAFT = 1`、`DYN_DRAFT_M = 98304` | conf、または `--dyn-draft 1 --dyn-draft-m 98304` |
| 2 本目キュー（2Q） | `L2_2Q = 0`（既定） | on にするときだけ切り分ける。下記 Phase 10 の節 |

`FNX_L2_DYN` には conf キーも `run.sh` の引数もありません（未設定 = engine 既定の 0）。効かせるには
`run.sh` を起動するシェルで `export FNX_L2_DYN=2` してください（`run.sh` は environment をフィルタせずに exec する
ので engine まで届きます）。`2` は L2 pass の境界で arena を 1 対 1 に置き換える設定で、`L2_DROP_HOST = 2` と
組にして 131K ctx を枠に乗せている実戦値です。

`L2_2Q` は on にするときだけ検証してください（`--l2-2q 1 --l2-2q-verify 1`）。実測の注意書きは Phase 10 の節に
置いてあります。

### L2 tier（3 枚目のエキスパート枠）

| 目的 | env | 既定 |
|---|---|---|
| 3 枚目を L2 に（`nvidia-smi` の index） | `FNX_L2_GPU` | 未設定 = L2 なし |
| L2 枠サイズ・デスクトップ予約 | `FNX_L2_GIB` / `FNX_L2_RESERVE_GIB` | 8.0 / 2.0 GiB |
| L2 selftest・充填量 | `FNX_L2_SELFTEST` / `FNX_L2_FILL_MIB` | on / 自動 |
| Prefill の加算項を L2 で演算 | `FNX_L2_PF` / `FNX_L2_PF_STREAM` | 1（L2 有効時）/ 1。`FNX_L2_PF` は `0` = off、`1` = フルブースター、**`2` = resident-only**（Host ストリーミング枠 0 B、arena 常駐分のみ演算）。`2` では `FNX_L2_PF_STREAM` を読み替えず自動で off（`l2_offload.hpp:40`） |
| arena 常駐のエキスパートを Host RAM を経ずに L2 へ | `FNX_L2_DIRECT_LOAD` | 0（1 = ロード前に arena を確保・常駐 plan を確定し、pinned バウンス（エキスパート 1 つぶん）経由で直接 arena へ。`ec_host_gu/dn` と `cpu_host_gu/dn` は `nullptr` のまま。前提が崩れると 1 行出して通常ロードへ） |
| streamed slot の数（多重化） | `FNX_L2_PF_PIPE` | 4（0・1 で 2 枠） |
| slot 1 枠サイズ（下限） | `FNX_L2_PF_STAGE_MIB` | 320 MiB（実枠は空き VRAM から自動引き上げ） |
| addend リング深さ・tier 1 job 行数 | `FNX_L2_PF_RING` / `FNX_L2_PF_ROWS` | 2 / 0 = 上限なし |
| 1 chunk の行数 / 1 pass の chunk 数 | `FNX_PF_ROWS` / `FNX_PF_PASS` | 1024 / 2（採用値は 2048 x 2 = 4,096 行） |
| 加算項を f16 行で返す（0 で fp32） | `FNX_L2_PF_FP16` | 1 |
| card 0 の行 mark を router 前へ | `FNX_L2_PF_EARLY_IN` | 1 |
| Decode の arena 分を L2 で演算 | `FNX_L2_DEC` | 1（L2 有効時）/ L2 off では未 export |
| Host 側 MoE worker（tier の decode worker が開く外側） | `FNX_CPU_MOE` / `--cpu-moe` | 未設定 = 上流既定（off）。tier の decode worker はこの gate の **内側** で開く（`engine/src/split/src/engine.cu:434` の中に `engine/src/split/src/engine.cu:657`）ため、`--l2-gpu` 指定 ＋ `--l2-dec 1` では `run.sh` が自動で `1` を export します（`scripts/tp/run.sh:836`、plan 表示にも理由が出る）。`--cpu-moe 0` を明示すると arena 分は応答されずスキップされます |
| Decode の L2 hit 統計 | `FNX_L2_DEC_STATS` | 0 |
| 1 window が L2 へ送る選択（pick）上限（縮退用ノブ） | `FNX_L2_DEC_MAX` | 0 = 上限なし |
| arena 常駐のエキスパートの Host 原本を返却 | `FNX_L2_DROP_HOST` | 0（1 = arena 常駐のエキスパートの page-locked 原本をロード後に返却、2 はプライマリ swap slot を持つ arena 常駐分も返す。arena / `FNX_L2_PF` / `FNX_L2_DEC` / 両 card のテーブルが揃わなければ警告して off） |
| L2 アレーナの動的入替 | `FNX_L2_DYN` / `FNX_L2_DYN_N` / `FNX_L2_DYN_MIN_PICKS` / `FNX_L2_DYN_VERIFY` | 0 / 64 / 16384 / 0 |
| L2 側の内訳を 1 pass 1 行 | `FNX_L2_PF_TIMING` | 0（off の間は計装オーバーヘッドなし） |

### Step 8：ゼロブートの速度とオンライン成長（既定 OFF・本番 `zeroboot-grow` で実測）

Step 8a / 8z で増えたスイッチです。**エンジン既定は OFF または保守値**で、`classic` 起動時は `scripts/prod_8010_ctl.sh` が `GROW_KNOBS`（`scripts/prod_8010_ctl.sh:87-95`）で必ず `env -u` して消します。仕様・行番号・実測は [`docs/step8_zeroboot_cluster_prefetch_and_coding_design.md`](docs/step8_zeroboot_cluster_prefetch_and_coding_design.md) の §3 / §5.5 に残してあります。

| 目的 | env | エンジン既定 | 本番 `zeroboot-grow` が立てる値 |
|---|---|---|---|
| ゼロブートがストリーム済みページキャッシュを返す条件 | `FNX_ZB_SWAP_FLOOR_MIB` | 未設定 = **`VmSwap` 増分判定**（数値を名乗ると従来の絶対レベル、`-1` は SWAP 節だけ無効） | 未設定のまま |
| Host 側の空き床（OOM 保護） | `FNX_ZB_DRAIN_FLOOR_MIB` | **4,096 MiB**（`MemAvailable` と cgroup 空き の狭い方） | 同上 |
| 1 quiet boundary あたりの idle refill 席数 | `FNX_ZERO_BOOT_HYDRATE_ROWS` | **64 席**（`sfnx.cpp:1396`） | **1,024 席** |
| cold pool の上限 | `FNX_L3_CAP_MIB` | **4,096 MiB**（`zero_boot.hpp:196-208`） | **8,192 MiB** |
| ゼロブートの原本ファイルからの昇格 | `FNX_L2_DYN_FILE` / `FNX_L2_DYN_FILE_N` | **1**（`FNX_ZERO_BOOT` のときだけ効く）/ **16 行** | 1 / **64 行** |
| クラスタ一括読み込み | `FNX_ZB_CLUSTER_MIN_ROWS` | OFF | 本機では wide 読みが門を通らないため**立てない** |
| 差分の枠 / Decode 側加算 / 载せる台帳 | `FNX_PF_DELTA_FOLD_MIB` / `FNX_PF_DELTA_FOLD_DEC` / `FNX_PF_DELTA_FOLD_SRC` | 128 MiB（256 clamp）/ 1（`FNX_PF_DELTA_FOLD` の内側）/ 未設定 | **256** / 1 / 採用世代または空台帳 |
| 活性タップ | `FNX_TAP_SPEC` / `FNX_TAP_OUT` / `FNX_TAP_MAX_SAMPLES` | 未設定 = OFF | 実発火済みの 6 席 / state の `live/` / **2,048** |

実測（同一機・`classic` と比較・`logs/tmp/s8b26_step2b_defaults_bench.log` はリポジトリ外の運用ログ）：ページ返却 **4,912.0 GiB → 32.0 GiB**、`loaded in` **48.6 s**、短文 Prefill **2.16〜2.22 s**、Decode **27.32 ms / round**（`classic` は **26.25 ms**）、`l2: dyn` の 5070 ヒットが 9.6% 張り付きから **10.1〜15.2%** へ動き、境界ごとに `swap: 64 pairs (0 with a first-tier slot, 64 out of the model's file) in 7.5 ms`。L1 にすでに座る行は `held by a first-tier slot for good`（実測 **9,306**）として正しく計上され、昇格候補から外れます。

### `L2_PF = 2`（resident-only Prefill）と `L2_DIRECT_LOAD`

**どんな構成向けの機能か。** L2 の PCIe が L1 より細い構成（5070 L1 Gen5x16 + 2080 Ti L2 Gen3x4 など）では、
Prefill の重みを Host から L2 へ流す往復が演算の節約を上回ります。`FNX_L2_PF=2` は「流す側」を最初から
0 B にしたモードです。

- L2 は **自前 arena に常駐するエキスパート だけ**を計算して加算項を返す。長文・短文・末尾端数のどの pass でも
  常駐専用のプランを使い続ける（`engine/src/split/src/prefill.cu:1537` と、`dropped` のときの再プラン
  `engine/src/split/src/prefill.cu:1542` がその入口）
- Host に残ったエキスパートの加算項は **L1 が自前の PCIe で `stage_in`** して計算する
- streamed slot（従来 320 MiB × 4 の枠）を確保しないので、その分がそのまま arena のエキスパートになる
  （`engine/src/split/src/l2_offload.cu:1921-1930`）

同じエキスパートが二重に足される・どの経路も足さない・未初期化の addend を読む、という事故は、layer × エキスパートの粒度で
「① L1 常駐」「② L2 常駐（arena）」「③ L1 が Host からステージ」のちょうど 1 つに属することで防ぎます。Host 原本の
無いエキスパートを L1 側が読み違えないことは `FNX_L2_DROP_HOST` の `gone` 表が裏取りします
（`engine/src/split/src/l2_offload.cu:2457-2467`）。

**`FNX_L2_DIRECT_LOAD=1`（既定 off）。** arena 常駐分のエキスパートを、ロード中に **Host の page-locked RAM へ一度も
乗せず**、再利用の pinned バウンス（この layer のエキスパート 1 つぶん）経由でそのまま L2 アリーナへ書き込みます
（`engine/src/split/src/model.cpp:1042-1049` と `engine/src/split/src/model.cpp:1078-1092`）。78 GB 級 MoE を
61 GiB RAM のマシンでモデルを載せるためのスイッチで、 arena も常駐 plan も **Host pinned を確保する前**に確定します
（`engine/src/split/src/l2_offload.cu:1812` を `engine/src/split/src/model.cpp:2002-2017` から呼ぶ）。Host RAM の
見積りからもその分は最初から除外され、内訳が 1 行出ます:

```
fnx: l2: FNX_L2_DIRECT_LOAD: VRAM L1 = 4.34 GiB, VRAM L2 (direct) = 18.20 GiB on card 1 (NVIDIA GeForce RTX 2080 Ti), Host_RAM_experts = 26.28 GiB (6144 experts never page-locked, 17024 still in RAM)
```

前提が成立しない（L2 が初期化できない・plan が組めない・ファイルの寸法が plan と違う）場合は 1 行出して
通常のロードへ戻ります。`L2_PF = 1`（streaming）は Prefill 中に Host 原本を実際に読むので **組み合わせても
常駐分だけ**が直接配置になり、streaming 分は従来どおり page-locked に残ります。`L2_PF = 2` ＋ `L2_DEC = 1`
なら常駐分の Host 原本は Prefill でも Decode でも読まれないため、`L2_DROP_HOST=1|2` の前提と同じ意味になります。

`L2_DYN = 2` と `L2_2Q` は **Host に残った分だけ**の入替なので、直接配置した行（`ec_host_* = nullptr`）を
対象外にしたまま従来どおり動きます。返却済みの Host 原本を復活させないことも確認しています
（`engine/src/split/src/l2_offload.cu:2590-2598`）。

**さらに `FNX_CPU_MOE`（tier が Decode を処理するための worker）。** `FNX_L2_DEC=1` は arena 常駐分の演算を tier
へ渡しますが、tier 側の worker は Host 側 MoE worker を開く gate の **内側** で起動します（gate が
`engine/src/split/src/engine.cu:434`、その中が `engine/src/split/src/engine.cu:657`）。したがって `FNX_CPU_MOE` が
立っていないと、`--l2-dec 1` を指定しても arena 分は毎ラウンド **応答せずスキップされます**。`FNX_L2_DIRECT_LOAD=1` を
組み合わせると Host 原本が無いので、最初の window がその不足に当たり `illegal memory access` になります。よって
`run.sh` は `--l2-gpu` 指定 ＋ `--l2-dec 1` で自動で `FNX_CPU_MOE=1` を export し（plan 表示に理由が出るので、
engine 既定との差はそこで読めます）、`--cpu-moe 0` を明示したまま direct load を要求した組み合わせは **`rc 66`** で
起動前に止めます（`--force` は direct load を off にして起動し、decode 側は warn だけ通します）。`L2_GPU` の無い
素朴な起動では従来どおり `FNX_CPU_MOE` を一切 export せず、上流の既定は無変更です。

### Phase 9: kernel 側の共有

| 目的 | env | 既定 |
|---|---|---|
| エキスパート重み block を 1 window で 1 回展開して共有 | `FNX_MOE_WSHARE` | 0 |
| hyper-connection の down 重みを 16 byte 語で読む | `FNX_HC_W16` | 0 |
| 1 window の q / k / v を 1 launch にまとめる | `FNX_ATTN_QKV_FUSE` | 0 |

### Phase 10: 2Q（L2 枠の 2 本目キュー）

| 目的 | env | 既定 |
|---|---|---|
| 次のエキスパート入れ替えを 1 ラウンドの空き時間に仕込む | `FNX_L2_2Q` | 0（**opt-in**。off は分岐 1 本・追加メモリ 0 B） |
| 同時滞留させる round 数（frame 深さ K、1..16） | `FNX_L2_2Q_K` | 8 |
| 新規参入が既存枠の熱度を超えていないといけない比率 | `FNX_L2_2Q_HYS` | 2.0 |
| 昇格に必要な絶対ヒート値（1 回しか選択されないエキスパートで発動させない） | `FNX_L2_2Q_MIN_HEAT` | 4.0 |
| arena に届いた byte が送った byte か照合し、card が読むエキスパート表も監査（不一致は恒久停止） | `FNX_L2_2Q_VERIFY` | 0（診断用。**2Q を有効化するときまず 1**） |
| ルート台帳を直近側へ寄せる | `FNX_ROUTE_ALPHA` | 0.0 |

`L2_GPU` が無い構成では `FNX_L2_2Q` を渡しても効きません（`run.sh` が 1 行 warn して捨てます）。

**`L2_2Q` は opt-in の実験機能です。** 本番推奨は既定 OFF のままで、入れるときはまず
`--l2-2q 1 --l2-2q-verify 1` を実行して、周期ログが `bad=0` と `commit_us < 1 ms`、監査行が `new_bad=0` /
`overlap=0` / `bad_size=0` / `free_list_bad=0` であることを確認してください（読み方は「診断ログの読み方」）。

参考環境の実測を残しておきます。本番相当の条件（`L2_DROP_HOST=2` / `FNX_SWAP_SLOTS=256` / 131K ctx / `FNX_L2_2Q_K=8` /
`VERIFY=0`）で、2Q on の 3,000 ラウンド（`committed=1016`、`no_land=22307`）を抜けた後のデコード中に
`Xid 13 (Out Of Range Address)` を 1 回観測しました。同じマシンで `L2_2Q=0`（`FNX_L2_DYN=2` のみ）へ戻した後は
11,732 tok の連続生成を含めて Xid 0 です。当時の `no_land` 大量発生の真因は pinned 行の貸借台帳にありました
（大きいクラスへ返すはずの余りを小さいクラスへ貸して縮め、別名で並べ直していたため、大きいクラスが恒常的に不足し、
同じアドレスに free entry が 2 件載る経路もありました）。貸したサイズそのまま返す best-fit へ修正し、加えて
`VERIFY=1` の間は card が読むエキスパート表の全件（layer x エキスパート。既定ビルドでは 48 x 512 = 24,576 件 / card）
を監査します。`Xid 13` そのものは GPU 側が出す例外印字なので、engine は Host 側で整合性の取れないアドレスを
**publish 前に**検知して 2Q を停止するまでしかできません。ON のまま長時間運用する判断は、この監査が 0 を出し続けることを
確認した上で行ってください。

### Phase 11: 動的 Draft 語彙（`dyn_draft`）

draft head はモデル自身の `output.weight` から `M_card` 行だけ読みます。その「どの行か」を、推論中に
**GPU の中で in-place に** 差し替えるのが `dyn_draft` です。枠の寸法は起動時に固定なので、CUDA Graph も
その key も head の行数も capture 済みの pointer もそのままで、再キャプチャは 0 回です。

| 目的 | env | 既定 |
|---|---|---|
| 言語・会話内容への自動適応 | `FNX_DYN_DRAFT` | 0（off は null 判定 1 本・追加 VRAM 0 B・ビット同一） |
| 枠の総行数（16384..131072、各 card は `ceil(M / cards)` を自前の ID 範囲から確保） | `FNX_DYN_DRAFT_M` | 49152 |
| 差し替えた行を語彙台帳と突き合わせる | `FNX_DYN_DRAFT_VERIFY` | 0 |
| 語彙分類メタファイルの明示 | `FNX_DYN_DRAFT_META` | 未設定 = server.py が tokenizer から生成 |

VRAM 目安は `M_card x draft head 1 行のバイト数` です。1 行のバイト数は量子化形式が決める値で、engine は
load 時に実寸を読みます（モデルの隠れ層次元や語彙数をハードコードしていません）。参考: 1 行 ≈ 2.7 KB の
draft head なら `M = 98304` で 49,152 行 / card ≈ 130 MiB / card。**22 GiB 級なら `M = 98304` がペイする実測値、
小さい card では 49152 かそれ未満へ** 下げます。上限 131072 を越える指定は fail-closed で off になります。

モデル形式（GGUF / safetensors / Strata pack）を問いません。script 判定の元になる語彙分類は、
`terminal/serve/server.py` が**既に読み込んでいる tokenizer**（`tokenizer.json` / `vocab.json`）から起動時に
1 回だけファイルへ書き出し、engine のログと同じ場所へ置きます（`/tmp` は使いません）。`FNX_DYN_DRAFT` が
未設定か 0 のとき、server.py は environment を一切触りません。

### 計装（静か、要求したときだけ）

| 目的 | env | 既定 |
|---|---|---|
| Decode の L1 / L2 / L3 内訳 | `FNX_DEC_STATS` / `FNX_DEC_STATS_EVERY` | 0 / 2048 |
| 1 Decode window の GPU 内訳 | `FNX_DEC_PROF` | 0 |
| 1 ラウンドのエキスパート選択をダンプ | `FNX_ROUTE_TRACE` | 0 |
| Prefill の各相と会話 cache のコスト | `FNX_PF_TIMING` | 0 |
| GDN 数値比較・時間計測 | `FNX_PF_GDN_CHECK` / `FNX_GDN_TIME` | 0 |
| Prefill 失敗時の診断印字 | `FNX_PF_ERRDBG` | 0 |

待ち受け・スレッド系（`FNX_TP_WAIT_MODE` / `FNX_TP_HOT_US` / `FNX_TP_PARK_MS` / `FNX_TP_IDLE_US` /
`FNX_TP_SPIN_PAUSES` / `FNX_TP_SLEEP_MS` / `FNX_TP_WATCHDOG_S`）は未設定 = engine 既定です。既定の
`futex park` 待ち受けは GPU を空回りさせないため、デスクトップ利用と同じマシンで動かせます。

## 実測ベンチマーク（参考環境）

参考環境は **改造 RTX 2080 Ti 22 GB x2（`sm_75`、OCuLink / PCIe Gen3 x4）+ RTX 5070 12 GB（`sm_120`）**、
TP = 2080 Ti 2 枚・L2 = 5070、`FNX_L2_PF=1 FNX_L2_DEC=1 FNX_L2_2Q=1 FNX_DYN_DRAFT=1` の combined です。
数値はいずれも参考環境の実測値で、マシンや構成が変われば変動します。

| 測定 | 値 | 内容 |
|---|---|---|
| Decode（生成のみ、6 回平均） | **84.11 tok/s**（78.1 / 81.3 / 80.1 / 88.1 / 88.5 / **89.5**） | 3,021 tok を 35.917 s。prompt 読みと HTTP 往復は含まない |
| Decode（プロンプト長で割る） | 1.67〜1.81 tok / round | 342 tok 枠で 513 tok / 283 rounds、872 tok 枠で 494 tok / 296 rounds |
| 同一ベンチを HTTP 経由（3 本） | 81.21 tok/s（min 80.21 / max 81.78） | 3,072 tok を 37.830 s、往復込み |
| Prefill（10K 級 cold） | **1,432.3 tok/s** | 30,685 read tok を 21,423 ms |
| Prefill 固定オーバーヘッド | 259.0 ms | 5 tok read の短文往復 |
| 2Q の commit | `commit_us = 0.28 ms`・`bad = 0` | `FNX_L2_2Q_VERIFY=0` のコミット経路だけ（`verify_us` は別集計） |
| dyn_draft の 1 回 swap | `gather_us = 0.43 ms` | 全件 `verify=ok`、CUDA Graph の再キャプチャ 0 回 |

`wait_l3`（card 間交換の待ち）は 2Q 導入で 1.96〜2.90 ms → 0.85〜1.31 ms へ半減しました。上の 84.11 tok/s は
この 2Q + dyn_draft の combined で出した値です。

上の 84.11 tok/s は 2Q と dyn_draft を初めて統合したときの値です。hardening を入れた `9a6c44e88` で、同じ
6 スロットの日本語固定ベンチを測り直しました（131K ctx / `MOE_WSHARE=1` / `DYN_DRAFT=1`（`DYN_DRAFT_M=98304`）/
`L2_DROP_HOST=2`、`FNX_L2_2Q_VERIFY=0`・`FNX_DEC_PROF=0`）。

| 測定 | 推奨 `L2_2Q=0`（`FNX_L2_DYN=2`） | opt-in `L2_2Q=1`（`K=8`） |
|---|---|---|
| Decode（生成のみ、6 回平均） | **81.28 tok/s**（スロット最速 **87.4**） | **81.45 tok/s** |
| Decode 1 ラウンド | 1.75 tok / **21.49 ms** | 1.78 tok / 21.85 ms |
| Prefill（10K 級 cold） | **1,431.5 tok/s** | **1,449.1 tok/s** |
| Prefill 固定オーバーヘッド（5 read） | **277.0 ms** | **249.0 ms** |
| 2Q の commit | 発動せず（入替なし） | `bad = 0`・`commit_us = 233 µs` |
| engine 由来 major fault | `+236` 回 | `+1,869` 回 |
| `Xid` / segfault / OOM | 0 / 0 / 0 | 0 / 0 / 0 |

Decode 平均の差は 0.17 tok/s でほぼ同じです。`L2_2Q=1` は publish のたびに page-locked バッファを入れ替えるため major fault
が 8 倍近く多く（236 → 1,869 回）、Prefill 固定の 28 ms 得をするほど Decode が速くもなりません。なので **常用は
`L2_2Q=0`、`L2_2Q=1` は自分のマシンで `--l2-2q-verify 1` を通してから** という推奨は変わりません。on / off がどの env
に展開されるかは `run.sh --dry-run` が見せます。

### 修正後の全件監査（`L2_2Q=1` + `FNX_L2_2Q_VERIFY=1` + `FNX_DEC_PROF=1`）

- `at arm` から `1800R` までの 10 回、両カードとも **`exempt = 0 / new_bad = 0 / overlap = 0 / bad_size = 0 /
  free_list_bad = 0`**。`rules=4` の誤検知が消え、L1 重力スワップの新規昇格をもう除外しません
- `committed = 579`・`bad = 0`・`commit_us = 260 µs`
- dyn_draft は会話再利用ターンでの誤リセット 0 回（スワップ 7 回 → 4 回）。日本語の語彙枠を保ったままです
- 監査と計装そのものを載せた構成で平均 **76.59 tok/s**、重い計測を外した後半は 81.0 tok/s

## 実測の経過（rev.15 / L2 tier）

| フェーズ | 10K 級 cold Prefill | Decode | 内容 |
|---|---|---|---|
| rev.15-M1b（2 枚） | 360.7 tok/s | 1 ラウンド 28.6 ms | 計装のみ。1 パス 5,250 ms のうち enqueued 4,255 ms = Host 退避のエキスパート 10,938 MiB x 2 枚の OCuLink コピー待ち |
| rev.15-M2a | - | 56.51 tok/s / 28.79 ms | 3 枚目を L2 枠として確保（arena 7.88 GiB / selftest ok / pinned H2D 37.70 GB/s） |
| rev.15-M2b-1 | 426.0 tok/s（+18.1 %） | 55.00 tok/s / 29.59 ms | Prefill を 3 枚目で演算（既存 IQ3_S カーネル再利用 / 2 枠 pinned ストリーミング） |
| rev.15-M2b-1（0 streamed 解消） | 729.6 tok/s（+71.3 %） | 55.00 tok/s / 29.59 ms | card 0/1 のエキスパート転送 **0 MiB** / 10,938 MiB が L2 tier 上 |
| rev.15-M2b-1t | 832.7 tok/s（+14.1 %） | - | streamed slot の 4 枠化 + 2 層先読み / chunked GDN の 16 列変種 / 1 pass 4,096 行の通過確認 |
| rev.15-M2b-1u | 832.2 tok/s | 54.31 tok/s | streamed slot を 1 層必要量で自動分割・addend 専属 lane・`FNX_L2_PF_TIMING` |
| rev.15-M2b-1v | 988.1 tok/s（+18.7 %） | 54.62 tok/s | chunk 行を 3 枚目専属 lane へ / card 別 addend event / 2080 Ti と 5070 の重複実行 |
| rev.15-M2b-1w | **1,099.4 tok/s（+11.3 %）** | 55.04 tok/s / 28.82 ms | 加算項を f16 行へ（Host 中継 1,920 → 960 MiB / card・pass）・card 0 の行 mark を router 前へ |
| rev.15-M2b-2（実測） | 895.1 tok/s（`FNX_L2_DEC=1`） | **55.46 tok/s / 28.42 ms** | 5/5 完走・Xid 0・ring error 0。3 枚目の hit 82,252 / 82,432 request（card 0/1 対称）/ retire 0 件 |
| rev.15-M2c-arch | **1,410.3 tok/s（+71 %）** | - | MoE MMA の命令幅を device arch で選択（`sm_120` は `HMMA.16816.F32`）。`tier compute` 約 1,912 → 279 ms |
| rev.15-M3-1（実測 3 連） | 1,419.4 / 1,432.3 / 1,418.3 tok/s | 50.15 / 51.99 / **51.48 tok/s** | arena 常駐のエキスパートの page-locked 原本を 1 層ずつ返却（1,713 / 3.38 GiB、2,622 / 5.26 GiB、2,563 / 5.14 GiB）。majflt 454.5 → 344.0 回/s |
| rev.15-M3-1b（本番サーバー） | - | 短文往復 OK | 長文末尾の端数 pass（残りが `MAXT` = 16 行に満たない）も返した原本を読みに行かず tier 側へフォールバック。返却 2,620 exp / 5.25 GiB で `MLOCK_MAX_GIB=10` と同居 |
| rev.15-M3-2 step 1（実測 3 連） | **1,445.4 tok/s（+2.5 %）** | **52.25 tok/s / 30.24 ms** | pass 境界で route 回数上位のエキスパートを arena と 1 対 1 で入替。カバー率 10K prefill 帯 **15.0% → 23.4%**、decode 帯 **12.7% → 16.4%**、`5 tok fixed` 293.0 → 248.0 ms、majflt 411.2 → 399.3 回/s。`VERIFY=1` で 10 / 10 境界・640 ペア一致（mismatch 0） |
| Phase 9（`cd0d903c6` まで） | - | - | エキスパート重みの 1 回展開共有・16 byte 語読み取り・q/k/v gate。既存カーネルの実体は新規追加のみで無変更 |
| Phase 10（2Q） | 84.11 tok/s 側へ寄与 | `wait_l3` 半減 | `commit_us = 0.28 ms`・`bad = 0`。周期ログで `no_frame` / `no_piece` / `no_post` / `verify_us` を分離 |
| Phase 11（`dyn_draft`） | 同上 | 言語が変わっても追従 | 初回 swap `29.3% -> 100.0%`、`gather_us = 0.43 ms`、全件 `verify=ok`、再キャプチャ 0 回 |
| Hardening（`9a6c44e88`） | 1,431.5 tok/s（推奨 `L2_2Q=0`） | **81.28 tok/s / 21.49 ms** | slot 表の検査が「その slot の行」を読むようになった／page-locked 行は貸した寸法で返す／読み直した会話は言語を維持。全件監査 `exempt=0 / new_bad=0`・`bad=0`・Xid 0 |

## Commit 46 以降の進展（`xmoe_rw` 統合と RW 運用）

時系列の真実は `git log` にあります。ここでは RW 側に触れた主要進展だけを、各コミットメッセージに記録された
実測付きで抜粋します。トップページの要約は [`README.ja.md`](README.ja.md)、RW 実装の詳細は
[`xmoe_rw/README.md`](xmoe_rw/README.md)。すべて既定 off で、off のときは既存の挙動そのままです。

| コミット | 足したもの / 直したもの | 実測（コミットメッセージに記録された値） |
|---|---|---|
| `67115c5a2` | カードを貸しているあいだも tier 側が入れ替え処理を継続できるように。`L2PROMOTE` と `POST /v1/l2/promote` に `mode=empty`（bank を張り替えるだけの返却）を追加 | `terminal/serve/test_l2_tier.py` が 2 つの返却 mode を end to end で網羅 |
| `9e7acb61a` | 階層を下ろした描画（draw）だけが promote を返せる（所有権のない呼び出し元からの promote は `L2 promote: refused`）。章サイクルは outline 直後に自前で階層を下ろし（step down）、画像が出た瞬間に `mode=empty` で返す | `serve/test_images_chapter_jit.py` へ 33 テスト追加、serve 全件 **3229 PASS**（skipped 24）を CPU で完走（CUDA なし・稼働中サーバ非接触） |
| `ba780a1d2` | 階層が直前に選択（fire）したエキスパートを指定して返す（`warm_experts`、`JIT_WARM_CAP 16`）。フォークはコールドスタートではなくウォームスタートで開始できる | `warm_experts` / `fired_experts` は request 専用キーとして受理（設定キーではない） |
| `3e77df812` | Xid 13 第一段 - drop した側が解放済みの別名（alias）を消す。両 2080 Ti が同一の失効 UVA を読んでいた | CPU 単体テスト 10 セクション PASS、`-Wall -Wextra` 警告 0、`healed_total = 21` / `unnameable_total = 0`、`cuobjdump --dump-resource-usage -arch sm_75` は `ba780a1d2` と**バイト一致** |
| `9a0d0e955` | Xid 13 第二段 - arena を外している間は 2Q が stand down、page-locked 原本を nullptr へ書き込む前に card 側の stream 停止を待ち、copy をスキップした L1 枠を公開しない | `cuobjdump` 7516 行で行数不変、全 `k_moe_*` / gemv / gemm は**差分 0 行**。guard を入れた 4 kernel のレジスタのみ移動（`k_dmz_commit` 25 -> 26、`k_dmz_commit_tail` 24 -> 28、`k_cache_copy` 34 / `k_cache_copy_tail` 42 は不変）。serve 3 モジュール 94 tests OK、10 ループと 8002 フルランで Xid / NVRM 0 件 |
| `5d350a5ad` | Xid 13 第三段 - 解放した選択結果が stage frame を二重に解放していた（`g.pend` に幽霊エントリが残る）と、`take_land()` の best-fit が free list の position を cap と比較していた不具合（3,000 rounds で `no_land` 22,307 件） | 修正前の Host のみの生成走行（host-only walk）では 3 件の失敗（exit 3）、修正後は成功。`l2_table_guard_test` / `l2_bank_pick_test` / `expert_residency_test` も 0 failures、`cuobjdump` は 7516 行中**差分 0 行**、`FNX_L2_2Q=1` 10 ループと 8002 フルランで Xid / NVRM 0 件 |
| `83bfaeeb7` | `progressive_rerender`（段階再描画）- 6 キーを config / env / API の 3 経路で解決。`rerender_chapters` と `post_chapter_evolve` の 2 コマンドを追加。出力する画像は常に `teacher_blend 0.0` | 試走ログで `frames total = 18`（原画 4・revision 14）、全描き直しが単一フォーク `F00002` の `teacher_blend 0.0`、階層返却はすべて `mode="empty"`。`test_web_inline_pictures` 33 tests OK（実 `app.js` を node で実行） |
| `fd8c55dff` | 再描画は階層を降ろした状態でのみ要求する（promote 済みの 5070 で OutOfMemoryError になっていたリース順序） | serve 6 モジュール **208 OK**（1 skipped）69.458 s、4 章の生成走行に対して demote / promote の 5 組が整合 |
| `2e852d341` | slot 名の表記揺れを単一の読み取り経路へ統一（engine の `"L0/E86"` と pin の `"[0, 86]"`）。固定（ピン）した 8 枠へ各章の要求を振り向け、帰化（卒業）したあとも学習を継続 | `tests/test_progressive_pin_slot_rewrite` 11 OK、関連 17 モジュール **264 OK** を 213.242 s（CPU） |
| `94c1cdbe9` | `xmoe_rw` を `git subtree` で同梱し、engine / serve / RW / installer を 1 つのモノレポへ | serve 層は 1 本の NDJSON パイプでしか話さないため、このサーバは `torch` を import しない |

## 診断ログの読み方

2Q の周期ログ（`engine/src/split/src/l2_offload.cu:488-491`）:

```
fnx: l2: 2q: rounds=600 staged=2140 committed=2096 deferred=44 no_land=38 no_frame=12 no_piece=4 no_post=0 bad=0 commit_us=0/1 verify_us=3/9 verify=off
```

- `no_frame` / `no_land` / `no_piece` / `no_post` は「昇格・入替要求が不成立だった理由」を分けた計数です
  （`engine/src/split/src/l2_offload.cu:414-418`）。`no_frame` は K 枠が埋まっていた分（delay 1 なので 2 round
  で最大 2K）、`no_land` は pinned バッファが足りなかった分、`no_piece` は Host 側がエキスパートを記述できなかった分、
  `no_post` はコピーが失敗した分です。
- `commit_us` は **検証を含まないコミット経路だけ**、`verify_us` は `FNX_L2_2Q_VERIFY` の畳み込みだけを表します
  （`engine/src/split/src/l2_offload.cu:419-420`）。`avg/max` の形で出るので、本番（`VERIFY=0`）の純粋なコストは
  `commit_us` だけを見れば分かります。
- `bad` が 1 以上になったら、その byte が不一致だったことを 1 行出して、以降の run では 2Q を諦めます
  （`fnx: l2: 2q: off: ...`）。

`FNX_L2_2Q_VERIFY=1` のあいだは、照合に加えて **card が読むエキスパート表そのもの**の監査行が出ます。起動時
（`arm()`）に 1 枚、その後は 200 ラウンドごとに 1 枚で、静止境界でカードを 1 回待つので `verify_us` 側の
コストに計上されます（`engine/src/split/src/l2_offload.cu:955-958` と
`engine/src/split/src/l2_offload.cu:1737-1742`、監査本体は `engine/src/split/src/l2_offload.cu:542`）。

```
fnx: l2: 2q: audit: card 0 entries=8192 free=256 bytes=96.5 MiB overlap=0 bad_size=0 free_list_bad=0 exempt=0 new_bad=0 audit_us=1180 (at arm)
fnx: l2: 2q: audit: card 0 entries=8192 free=312 bytes=96.5 MiB overlap=0 bad_size=0 free_list_bad=0 exempt=0 new_bad=0 audit_us=1204
```

- `entries` / `free` / `bytes` は pinned 行の台帳の大きさです。`overlap` は同じアドレスを 2 件の entry が
  主張している件数、`bad_size` はこのモデルが想定し得るサイズと一致しない entry、`free_list_bad` は free list の
  二重登録・存在しない index・使用済みへの登録をまとめた数です
  （`engine/src/split/src/l2_offload.cu:601-636`）。
- エキスパート側は 4 規則です（`engine/src/split/src/l2_offload.cu:523-535`）。gate/up と down の片方だけが場所を
  指していないか、L1 slot を持つエキスパートのアドレスが **その slot の行そのもの**か、down が gate/up に定義済みの
  offset だけ後ろで始まっているか、slot / arena / pinned のいずれにも属さないエキスパートがないか。slot 番号は全 pool
  通算で `pool[p]` は pool ごとの独立配列です（読む場所は `pool[p] + (slot - s0[p]) * slot_bytes[p]`、
  `engine/src/split/src/kernels.cu:1868`）。なので同じ pool 内の別行を指していると拒否されます。
- `exempt` は `arm()` の初回監査（末尾が ` (at arm)` の行）が元から持っていた例外で、model 自身の並びなので
  以降の監査はそれを数えません（`engine/src/split/src/l2_offload.cu:537-541`）。正しく検査できていれば 0 です
  （0 でない数はその時点で検査側の窓の取り違えなので、`new_bad` を鵜呑みにする前に点検してください）。以降で
  `new_bad` が増えたら、
  整合性の取れないアドレスが新しく出たという意味です。1 行出力して、2Q は公開（publish）せずに停止します
  （`fnx: l2: 2q: off: an audit of the tables a card reads found a pointer it cannot explain`）。

`dyn_draft` の起動時・swap 時ログ（`engine/src/split/src/engine_common.cu:1535` と
`engine/src/split/src/engine_common.cu:1752-1754`）:

```
fnx: mtp: dyn_draft: on M=98304 M_card=49152+49152 meta=server-tokens vocab=248320 cards=2 verify=on
fnx: mtp: dyn_draft: swap #3 M_card=49152+49152 scripts=cjk_symbol+han+kana cover_before=29.3% -> after=100.0% reason=scripts miss=n/a gather_us=432 verify=ok
```

- `reason=scripts | prompt | decode` が、script 構成の変化 / プロンプトのカバー率 / デコード中の miss 率の
  どれがトリガしたかを示します。`miss` はデコード由来のときだけ数値が入り、他は `n/a` です。
- `meta=...` は語彙分類の出所です（`server-tokens` = server.py が tokenizer から生成、`gguf` = GGUF 内
  tokenizer、`seed` = 起動時 draft vocab）。3 つすべて無いときは fail-closed で `off` になります
  （`engine/src/split/src/dyn_draft.hpp:74-79`）。
- 照合不一致は `fnx: mtp: dyn_draft: off: swap #N verify=bad: ...` を 1 行出力して、diff を元に戻してから停止します。

会話キャッシュ（`--conversation-cache-mib`）の出力ログ行（`engine/src/split/src/session.cpp:378-495`、判定そのものは
`engine/src/split/src/conv_budget.hpp`）:

```
conversation cache: parked 7856 tokens in 77 ms, conv=370.5 MiB, parked=6 held=2056.7 MiB of 4096.0 MiB
conversation cache: 261544 tokens would park as 4302.1 MiB over a 4096.0 MiB budget: skipped, nothing allocated and nothing evicted for a conversation the cache could never hold
```

- `held` は **1 つの状態を 1 度数えた実体**です（`engine/src/split/src/session.cpp:378`）。lane の checkpoint と park
  した会話は同じ状態を共有するため、コンテナ別の合計（旧実装）では 4 GiB の park が 7.8 GiB と表示され、その見かけに
  合わせて退避が過剰に動作していました。
- 順序は **`evict` 先行 → park 後行**です（`engine/src/split/src/session.cpp:422` と `:477`）。`held + 新規実体 >
  budget` のとき、最も古い parked を必要分だけ返却してからコピーするので、park の途中だけで budget を超える山
  （一時的スパイク）が発生せず、そこに伴う OS のスワップアウトが消えます。LRU が選ぶ会話そのものは従来と同じ行を
  選ぶことが `engine/src/split/tools/conv_budget_test.cpp` の 64 ケース比較で固定されています。
- `skipped` 行は**機能の低下ではありません**。次回その会話が来たときに読み直しになるだけで、4 GiB の確保 + 約 0.9 s
  の D2H（上の `parked` 行の 370.5 MiB / 77 ms から換算）+ 直後の退避が消えます。`first_message` 単独パークも同じ
  契約です（`engine/src/split/src/session.cpp:313-344`）。

## トラブルシューティング

- **集合通信 setup で止まる**: `CUDA_LAUNCH_BLOCKING=1` が立っていると NCCL setup がハングします（実測で
  210 s 超の待ち）。`run.sh` はこれを `rc 65` で拒否します（`--force` でも通りません）。シェルに残っていないか
  `env | grep CUDA_LAUNCH_BLOCKING` で確認してください。
- **NCCL が無いと言われる**: `pip install nvidia-nccl-cu12` か conda の `nccl`、または自前の
  `libnccl.so.2` を `STRATA_TP_NCCL_LIB=/path/to/libnccl.so.2` で指します。探させたくないときは
  `NCCL_LIB = none`（engine が自分で dlopen します）。
- **VRAM 不足（`rc 61`）**: 検査は役割ごとに別枠です。`GPUS` の pool の card は `VRAM_RESERVE`、tier card は
  `L2_RESERVE_GIB` + arena 余白 0.5 GiB（未指定なら 2.5 GiB）と比べるので、10 GiB 超の予約を課された 1 枚 L1 の
  となりに 12 GB の tier があっても tier は L1 の予約で止まりません（`scripts/tp/run.sh:723`）。それでも止まるなら
  `VRAM_RESERVE` を下げるか、`DYN_DRAFT_M` を 49152 / 32768 へ下げます。`L2_GIB` / `L2_RESERVE_GIB` で 3 枚目の
  取り分も調整できます。`run.sh --check` が card ごとの空きを実測して 1 行で出します。
- **メモリ上限が止まる（`rc 62`）**: 見るのは「free が足りない」ことではなく **上限から engine に残る枠**
  （`min(MemAvailable, MEM_CAP_GIB - (MemTotal - MemAvailable))`）です。61 GiB の環境で `MemAvailable = 51 GiB`
  なら `MEM_CAP_GIB = 55` から 45 GiB 残るのでそのまま起動し、`MEM_CAP_GIB = 64` のように搭載 RAM を越えた
  指定だけ設定ミスとして止まります。本番サーバーが RAM を確保したままの状態で既定 cap に到達して止まるのは正常なので、
  空けるか上限を上げたうえで `run.sh --check` の `allowance` 行で確かめてください。
- **`Xid 13 (Out Of Range Address)`**: GPU 側が出す例外印字で、2Q を on にした長時間の実運用で 1 回観測して
  います（Phase 10 の節の実測記録）。第一の手当は `L2_2Q` を消すことです（既定に戻す）。on のまま切り分けたい
  ときは `--l2-2q-verify 1` を添えて走り、`bad=0` と `commit_us < 1 ms`、そして監査行の `new_bad` /
  `overlap` / `bad_size` / `free_list_bad` が 0 を保つかを見てください。監査が 0 を出し続けるなら Host 側の
  台帳は説明がついており、GPU 側の例外は Host からは見えません。
- **cgroup が作れない環境**: `USE_CGROUP = auto` のままにすると soft cap へ自動フォールバックします。
  `systemd-run --user` が無い（container、cgroup v1、user systemd 無し）環境で `on` にすると `rc 4` で止まります。
- **memlock 上限と major fault**: `ulimit -l` が低いとエキスパート台帳を page-locked にできず、major fault が
  増えて Decode が遅くなります。`MLOCK_MAX_GIB` はその上限の中で決められる値で、`install.sh` が
  `ulimit -l` を読んで算出します。`/etc/security/limits.conf` の `memlock` を上げるのが定番の対処です。
- **ポートが塞がっている（`rc 64`）**: `--port` か `PORT` で別のポートへ。既存のサーバーを落とさずに計測する
  のがこの fork の運用です。
- **split engine が見つからない（`rc 3`）**: `install.sh` は `build-tp/src/split/` に作ります。`engine/` へ
  並べたいときは `install.sh --deploy`（一時ファイル → mv でアトミックに配置）。既存の実体を置き換えるときは `--force` が要ります。

## アンインストール / 本家標準挙動へ戻す

追加機能はすべて既定 OFF なので、**設定を消すだけで本家と同じ実行**に戻ります。

```bash
rm -f strata-tp.conf strata-tp.run.json strata-tp.log   # launcher が作ったもの（全部 git 管理外）
rm -rf .venv-tp build-tp                                # venv とビルド木
```

`engine/strata-split-*-sm<arch>` を `--deploy` で置いた場合は、`git clean` か再ビルドで消せます（本家ビルドで
上書きすればそのまま本家です）。engine ソースの差分は残りますが、`FNX_*` を 1 つも設定しない実行は
追加の予約も分岐も VRAM も 0 のままです。

## 再ビルド

`install.sh` が組むコマンドは次の形です（`--dry-run` がそのまま印字します。`--deploy` を付けると
`engine/strata-split-N-sm<SM>` へ一時ファイル → mv でアトミックに配置します）。

```bash
cmake -S engine -B build-tp -G Ninja -DCMAKE_BUILD_TYPE=Release \
  "-DCMAKE_CUDA_ARCHITECTURES=75;120" \
  -DSTRATA_ENABLE_CUDA=ON -DSTRATA_BUILD_SPLIT=ON -DSTRATA_SPLIT_CARDS=2 \
  -DSTRATA_SPLIT_ARCH=75 -DSTRATA_SPLIT_FAT_ARCHS=120 -DSTRATA_BUILD_TESTS=OFF \
  -DSTRATA_SPLIT_PF_JOB=64 -DCMAKE_CUDA_RUNTIME_LIBRARY=Shared
cmake --build build-tp --target strata-split-2 -j 12
```

`ninja` が無い環境では generator は `Unix Makefiles` を自動選択します。`STRATA_SPLIT_ARCH` はアクセスできる card の
**最古**の capability、`STRATA_SPLIT_FAT_ARCHS` が残りの capability で、これ 1 本の実行ファイルを全 card が
native に動きます（PTX JIT なし）。`STRATA_SPLIT_CARDS` は 1 / 2 / 3 / 4 / 6 / 8 のいずれかです。
`1` は `strata-split-1`（1 枚 L1 + ブースター）で、ring も collective も生成されません。1 枚 L1 の構成では
`-DSTRATA_SPLIT_CARDS=1` と `--target strata-split-1` の組になります（`install.sh --mode l1+booster` がそのまま組みます）。

`engine/strata-split-*-sm75`（各 116 MB）は GitHub の 100 MB 制限を超えるため **git 管理外**（`.gitignore`）です。
clone 直後のツリーには無いので、`install.sh` のビルドか `--deploy` が配置の代替になります。

## 変更の所在

- `scripts/tp/tp_common.sh` - GPU / NCCL / cgroup / メモリの共通解決（`tp_find_nccl()` は `NCCL_LIB=none` で探索をオフにできる）
  - 帯域と役割: `tp_pcie_chain()` / `tp_pcie_eff()`（card 自身の `max_link_*` と**上位 bridge のそれを別々に最小化**して実効 PCIe）、`tp_pcie_rows()` / `tp_pcie_sysfix()` / `tp_pcie_label()`（gen・幅 → GB/s と `slot-limited` 表示）、`tp_mem_bw_rows()`（`libcuda.so.1` の属性のみで VRAM 帯域）、`tp_role_rows()` / `tp_role_units()` / `tp_score_of()` / `tp_pick()` / `tp_role_plan()`（**メモリ帯域優先**のグループ score・モード選択・`L2_PF` 自動・容量下限ガード）、`tp_vram_reserve_gib()`（枚数と **decode pool 最小 card** からの予約量。solver と同一値）、`tp_sys_mem_mib()`（`nvidia-smi` がメモリを `[N/A]` で返す UMA が参照する `/proc/meminfo` の値）、`tp_host_ram_bw_gbs()` / `tp_host_ram_bw_dimm()`（Host RAM 実効帯域を DIMM 表 → SoC 名 → `uname -m` で推定）、`tp_jobs_auto()`（空き RAM 基準の並列数）、`tp_resolve_model()`（`--model <dir>` の分割 GGUF 解決）
- `scripts/tp/install.sh` - 診断・`strata-tp.conf` 生成・cmake 組み立て・venv・`--deploy`
- `scripts/tp/run.sh` - 優先順位解決・事前検査・cgroup・run config 生成・サーバー起動
- `scripts/tp/run.sh --print-systemd` - `systemd --user` の unit 雛形を stdout へ（登録・起動・ファイル書き込みなし）
- `scripts/tp/strata-tp.conf.example` - 全ノブの説明付き雛形
- `engine/src/split/src/l2_offload.{hpp,cu}` - L2 arena・pinned 段・selftest・Phase 10 の 2Q（`q2` namespace）
- `engine/src/split/src/l2_pf.{hpp,cu}` - Prefill の L2 演算（resident / streamed tier、slot 多重化とその同期不変条件）
- `engine/src/split/src/l2_dec.{hpp,cu}` - Decode の L2 合流（router の 3 択排他・card 別 slice・Host worker との並列）
- `engine/src/split/src/dyn_draft{_core.hpp,.hpp,.cu}` - Phase 11 の決定論と、in-place 差し替え用の軽量 gather カーネル 1 本
- `engine/src/split/src/engine_common.cu` - `dyn_draft` の起動時組み立てと静止境界での swap
- `engine/src/split/src/prefill.cu` - 0 重みマスク・加算項の受け渡し・パス進行・プロンプト形状の観測
- `engine/src/split/src/moe.cuh` / `hc.cuh` / `kernels.cu` - Phase 9 の共有・16 byte 語・q/k/v gate（既存実体は無変更）
  - 1 枚構成: `engine/src/split/CMakeLists.txt` の許可リストと `strata-split-1` ターゲット、`kernels.cu` の `k_att_own` / `k_ring_local`（`#if FNX_NCARD == 1` のときだけ生成される。2 枚以上の生成コードとレジスタは 1 ビットも変わらない）、`engine.cu` の ring 結線を `if constexpr (NCARD > 1)` で囲み、`card_split.hpp` / `model.hpp` / `card_check.hpp` / `prefill.cu` / `l2_dec.cu` / `l2_offload.cu` の budget・添字・`Pend` 初期化を 1 枚基準へ
- `engine/src/tpopt/` - 待機ガード（`WaitGuard`）・ペア同期
- `engine/src/split/src/hip/rccl_dl.hpp` - dlopen 候補を汎用名のみへ（自前 NCCL は `FNX_RCCL_LIB`）
- `terminal/serve/server.py` と `terminal/tools/dyn_draft_meta.py` - tokenizer から語彙分類メタを 1 回生成（`FNX_DYN_DRAFT` が 0 のときは environment を触らない）
- `terminal/serve/images.py` - RW 側の要求解決（`xmoe_rw_*` キーと `XMOE_RW_*` 環境変数の 3 経路解決、`xmoe_rw_dir` の `auto` は同梱の `<repo>/xmoe_rw`、L2 の step down / `mode=empty` 返却、章サイクルの段階再描画と revision 払い出し）
- `terminal/serve/web/` - 画像設定のトグル（progressive re-render など、10 ロケール）。`xmoe_rw/` は `git subtree` 同梱で、別クローン不要
- 検証: `tools/check --only docs`（リポジトリ内の相対リンク）と、同梱の source guard / 停止プロトコル check

## 運用制約

- 稼働中のサーバーを落とさないこと（計測は別ポートで張り、`run.sh` は自分が起動した木だけを止めます）。
- GPU を占有する実験をしないこと（ビルドは `nice`、実機ベンチマークは人が実行する）。
- `engine/src` 配下へ個人環境パス（ユーザーの home 配下など）を入れないこと。
