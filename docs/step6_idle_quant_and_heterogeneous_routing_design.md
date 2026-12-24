# Step 6 設計案：最小階層構成・L2 アイドル非同期量子化・媒体別 128 MiB 取得・異種 LLM 経路

ブランチ `feat/step6-minimal-tier-idle-quant`（`main` = `c01fb5ec3` から分岐）。
本書は **設計のみ**（C++/CUDA の編集・ビルドなし、実装は §7 のサブステップで切り出す）。
出荷配置 `engine/strata-split-2-sm75` の MD5 は `443db65350dbde071a851c9350f419be` のまま不変、本番 `8010`・
`xmoe_rw`（`2e852d3`）・GPU は非接触で、本ターンで実行したコマンドはすべて read-only。

一次証拠は 2 種類のみ。

- `logs/tmp/s6_gguf_compare.txt`（実 GGUF 3 系列の **ヘッダのみ** read-only 解析。採集 `logs/tmp/s6_gguf_inspect.py`、
  生成 `logs/tmp/s6_gguf_render.py`、元 JSON `logs/tmp/s6_gguf_compare.json`。テンソル本体の読み書き 0 行）
- 稼働 8010 の `/proc/<pid>/status`・`/v1/l2/status`・`nvidia-smi --query-*`・`strata-tp.log`（行番号付きで引用）

## 0. 凡例と Step 6 の位置

層の略称は Step 1 設計書 `docs/step1_unified_128m_bank_design.md` §0（`docs/step1_unified_128m_bank_design.md:8`）
の 5 層をそのまま使う。L1 = ホット帯カード、L2 = 12 GB 級カード上の統一 128 MiB バンク・アリーナ、
L3 = Host RAM、L4 = NVMe、L5 = HDD。

Step 5 系（5a = カタログ無停止リロード、5b = 拒否駆動の L5→L4 昇格、5c = 位相ゲート・platter 側 `DONTNEED` drain・
2 フェーズ退避）は `main` に入り済み。Step 6 はその **上流**（128 MiB をどこから取るか）と **下流**
（L2 のバイトを誰がいつ量子化するか）を埋める。Step 5c の `quiet` witness（`engine/src/split/src/l4_stage.hpp:328`、
`engine/src/split/tools/sfnx.cpp:1323`）は Step 6 のアイドル判定そのものに再利用する。

## 1. 目標アーキテクチャと前提制約

### 1.1 最終目標（2 本柱）

1. 母艦 `Qwen3.8-Flash-Next 125B-A6B` を駆動しながら、HDD に寝かせてある `Qwen4-35B-A3B`・
   `DeepSeek-V4.1-Flash` を含む全モデルのエキスパートを、hot path を止めずに扱えること。
2. 最小限のエキスパート構成で L1（VRAM）・L2（128 MiB ワーク席／帰化席）・L3（RAM）を組めること。
   12 GB VRAM / 16 GB RAM 級を最小構成 A とし、2 枚目 GPU を L2 専任にした構成を拡張 B とする（§3）。

### 1.2 2×2 経路表（媒体別 × GGUF 異同別）

| 媒体 ＼ GGUF 異同 | 同一 GGUF（§6.1 の signature が母艦と一致） | 異種 GGUF（signature が異なる） |
| --- | --- | --- |
| **SSD の GGUF（分割生ファイル）** | 仮想バンク解決で 128 MiB を直接 `pread`（§4.1）。L3 固定席へ直コピーし、押し出した席は writeback 0 で破棄（§3.3） | 直接 `pread` で L2 ワーク席へ搬入 → 蒸留（§6.2/§6.3）→ **アイドル時量子化**（§5）→ `.bank128` 結晶として L4 に解決 |
| **HDD の GGUF（L5 原本）** | Step 5b/5c のワーカーが 128 MiB `.bank128` を SSD へ切出し昇格（§4.2）→ 5a リロードで fast tier 化 → L4/L3 解決 | 同様に SSD へ切出し → L2 搬入 → 蒸留 → アイドル時量子化 → 結晶 bank |

- どのセルでも **decode / prefill の hot path が L5（HDD）を同期読まない** 契約は変えない
  （`engine/src/split/src/tier_catalog.hpp:80` の `RouteDecodeHot`、`:116-126` の hdd 拒否）。
- どのセルでも 128 MiB は「payload のみ・ヘッダ／パディング無し」契約に従う
  （`engine/src/split/src/bank128.hpp:1-6`、索引は `<asset>.bank128.idx`＝`:55`）。
- 唯一の例外は SSD 直読の「128 MiB の複製を作らない」扱いで、これは §8 の判断点 2 で扱う。

### 1.3 崩せない前提

- **既定 OFF の二重門**（Step 5 と同形）。新規ノブはすべて既定 `0`（または現状維持の `1`）で、OFF 時は
  バックグラウンドスレッド 0 本・追加確保 0・ディスク I/O 0・ログ印字 0・`/v1/l2/status` キー集合不変。
- **128 MiB は 1 スケール**：アリーナ側もファイル側も 128 MiB（稼働 8010 の `/v1/l2/status` 実測
  `bank_mib: 128`・`banks_total: 47`）。
- **L3 に置く母艦由来バイトは clean**（原版＝GGUF なので writeback 不要）。蒸留由来バイト
  （`class DISTILL_RW`）は dirty なので、§5 の結晶化が終わるまで捨てない
  （`docs/step1_unified_128m_bank_design.md:229` の clean drop 禁止）。

## 2. 実 GGUF 3 系列の比較結果と構造差

下表は `logs/tmp/s6_gguf_compare.txt` の [1]〜[9] の抜粋。量子化型名と bits-per-weight（bpw）は
同ファイルで全テンソル実測した値（型名は `engine/third_party/strata-ggml/ggml/include/ggml.h:389-432` の
enum + 実測 bpw で検証一致）。サイズは同一シャード内 offset 差分（primary）で、末尾テンソルのみ
ファイル末尾差分（file-tail と明示）。

### 2.1 ファイル・配置媒体・規模

| 項目 | 母艦 A6B | Qwen4-35B-A3B | DeepSeek-V4.1-Flash |
| --- | --- | --- | --- |
| 実ファイル | `Qwen3.8-Flash-Next-GSQ-RCO-abliterated-IQ3_S-00001/2-of-00002.gguf` | `Qwen4-35B-A3B-abliterated-UD-Q4_K_M-00001/2-of-00002.gguf` | `DeepSeek-V4.1-Flash-1214-GSQ-RCO-Q2_K-Fast-00001..7-of-00007.gguf` |
| 配置媒体 | SSD（`/run/media/utamaru/68B64B4FB64B1D46/AI/models/…`） | HDD（`/run/media/utamaru/HDCZ-UT/data/ai_models/`） | 同 HDD |
| 合計サイズ | 78.10 GiB（51.28 + 26.82） | 32.77 GiB（22.04 + 10.73） | 282.85 GiB（shard3 単体 103.00 GiB） |
| tensor 数 / ヘッダ | 1,224 / 10.51 MiB | 912 / 10.50 MiB | 1,043 / 5.51 MiB（shard1） |
| サイズ根拠（delta / file-tail / 境界 Artifact） | 1,222 / 2 / 0（0.0 MiB） | 910 / 2 / 0（0.0 MiB） | 958 / 6 / **80 本**（計 0.0 MiB） |

### 2.2 構造パラメータ（KV メタデータ実測）

| 項目 | 母艦 A6B | Qwen4-35B-A3B | DeepSeek-V4.1-Flash |
| --- | --- | --- | --- |
| `general.architecture` | `qwen4exp` | `qwen4exp` | `deepseek41` |
| `block_count` / `embedding_length` | 48 / 2560 | 41 / 2048 | 40 / 5120 |
| `expert_count` / `expert_used_count` | 512 / 10 | 256 / 8 | 384 / 6 |
| `expert_feed_forward_length`（shared） | 640（640） | 512（512） | 2304（`expert_shared_count=1`） |
| attention | head 24・key=value 256・indexer 4/128・`full_attention_interval=4` | head 16・256・indexer 4/128・interval 4 | head 64・key=value **512**・`attention.output_group_count=8`（MLA）・indexer 32/128・`hash_layer_count=0` |
| GDN / SSM | `ssm.group_count=16`（36 blk） | 16（30 blk） | **無し**（0 blk。代わりに `blk.1`/`blk.14` に `engram_kv.weight` Q5_K `[6144,25600]` 103.1 MiB ずつ） |
| `context_length` | 262,144 | 1,048,576 | 1,048,576 |
| tokenizer（`pre`）/ 語彙サイズ | `gpt2`（`qwen35`）/ 248,320 | `gpt2`（`qwen4`）/ 248,320 | `gpt2`（`joyai-llm`）/ **129,280** |
| `token_embd.weight` / `output.weight` | IQ4_XS 322.1 MiB / Q6_K 497.3 MiB | Q5_K 333.4 MiB / Q8_0 515.3 MiB | Q5_K 434.0 MiB / Q5_K 434.0 MiB |
| PLE 単体 `per_layer_token_embd.weight` | IQ4_NL `[160, 320001536]` **27,466.0 MiB（26.82 GiB）**・1 行 90 B | IQ4_NL `[128, 160003584]` 10,986.6 MiB・1 行 72 B | IQ4_NL `[256, 768022850]` **105,471.9 MiB（103.00 GiB）**・1 行 144 B |
| PLE の所在 | shard2 先頭（offset 0.0 MiB） | shard2 先頭 | shard3 先頭 |
| MTP / nextn | **0 tensors** | `blk.40.nextn.*` 6 tensors 8.3 MiB（`eh_proj` Q5_K 5.5 ほか） | 0 tensors |
| blk 構成（GDN / full attn / indexer / engram / per-block PLE） | 36 / 48 / 12 / 0 / 1 | 30 / 41 / 11 / 0 / 1 | 0 / 40 / 8 / **2** / 0 |

### 2.3 エキスパート経済（128 MiB 基準）

| 項目 | 母艦 A6B | Qwen4-35B-A3B | DeepSeek-V4.1-Flash |
| --- | --- | --- | --- |
| `expert_packed` 合計 | 47,962.5 MiB / 144 tensors（= **375 banks**） | 19,744.0 MiB / 123（= **155 banks**） | 178,132.5 MiB / 120（= **1,392 banks**、層別 ceil 合算 1,419） |
| 1 (layer, expert) 実測 | 1,475–2,600 KiB（平均 2,048） | 1,792–2,248 KiB | 11,340–14,850 KiB |
| 128 MiB あたり収容 expert 枚数 | **65** | **68** | **11** |
| 1 層の expert 組合計 | 737.5–1,300.0 MiB（平均 999.2） | 448.0–562.0 MiB（平均 481.6） | 4,252.5–5,568.8 MiB（平均 4,453.3） |
| gate↔up↔down の物理 span | 486.3–880.0 MiB | 355.4–11,904.0 MiB（11.62 GiB） | 2,857.9–45,177.9 MiB（**複数シャード跨ぎ**・下注記） |
| expert 以外合計（PLE 除く Dense + 出力層 + MTP） | 4,539.5 MiB | 2,813.5 MiB | 6,024.4 MiB |
| token 1 回の expert 転送量（used × 平均 × 層数） | 0.93 GiB | 0.63 GiB | 3.00 GiB |

注：span は各テンソルの **シャード内 offset** 差分。母艦と Qwen4 は全 expert が 1 シャードに収まる
（`expert_tensors_shards` 実測 1 件）ので span は実シーク範囲そのもの。DeepSeek は expert tensors が
shard 4〜7 に分散しているため、span は「単一ファイル内の物理シーク距離」ではなく **跨ぎファイル数**
で評価する（`logs/tmp/s6_gguf_compare.txt` [9]）。

### 2.4 量子化型分布と層別 GSQ

| 項目 | 母艦 A6B | Qwen4-35B-A3B | DeepSeek-V4.1-Flash |
| --- | --- | --- | --- |
| expert で多い型 | down `IQ4_NL`(4.5) / `Q2_0`(2.25)、gate/up `IQ2_S`(2.5625) / `IQ3_XXS`(3.0625) / `IQ3_S`(3.4375) / `IQ4_XS`(4.25) | down `Q5_K`(5.5) / `Q6_K`(6.5625)、gate/up `IQ4_XS`(4.25) / `Q4_K`(4.5) / `Q5_K` | down・gate・up とも `Q2_K`(2.625) 中心、一部 `Q3_K`(3.4375) / `Q4_K`(4.5) |
| 層別組合せ（down × gate、全層実測） | **7 組合せ**（`IQ4_NL`×{`IQ2_S`,`IQ3_XXS`,`IQ3_S`,`IQ4_XS`}、`Q2_0`×{`IQ2_S`,`IQ3_S`,`IQ3_XXS`}） | **4 組合せ**（`Q5_K`×{`IQ4_XS`,`Q4_K`,`Q5_K`}、`Q6_K`×`Q5_K`） | **5 組合せ**（`Q2_K`/`Q3_K`/`Q4_K` × `Q2_K`/`Q3_K`） |
| 非 expert の大容量 | BF16 1,457.1 MiB・Q6_K 1,298.7 MiB（attn/GDN/hc 系） | Q8_0 2,290.0 MiB・IQ4_XS 2,176.0 MiB | Q5_K 5,082.3 MiB・F32 452.2 MiB |

### 2.5 この 3 系列から出る制約（反映先）

1. expert は **packed 3-D テンソルの dim2 スライス**（母艦 `[640,2560,512]`・Qwen4 `[512,2048,256]`・
   DeepSeek `[2304,5120,384]`）。1 expert を読むには gate / up / down の **3 箇所に分散**した span を跨ぐ
   → §4.1 の仮想バンクは「1 expert = 3 extent」で解決し、128 MiB の連続帯を前提にしない。
2. gate / up / down は **層ごとに量子化型が違う（GSQ）**。`engine/src/split/src/engine.cu:2870-2879` は
   「台帳が要求する量子化名は、その座席が実際に持つ形式でなければならない」と拒否するため、§5 の
   アイドル時量子化は **層別ターゲット形式表**（§2.4 の実測表）を従える。
3. PLE が単一テンソルで 26.82 / 10.73 / **103.00 GiB**。16 GB RAM では母艦ですら非滞留が前提
   → §3.4。DeepSeek は PLE が L5（HDD）に 103 GiB で寝ている。
4. 語彙は母艦と Qwen4 が 248,320 で一致、DeepSeek は 129,280 かつ `pre` が別
   （`joyai-llm` vs `qwen35` / `qwen4`）。トークン単位の挙動蒸留は Qwen4 までは素地で共通、
   DeepSeek は写像表が要る → §6。
5. DeepSeek は expert が shard 4〜7 に分散し、PLE（103 GiB）は shard3。**bank 切出しは
   「1 テンソル = 1 ファイル」を前提にできない**（境界 Artifact 80 本は計 0.0 MiB で実測）→ §4.2。
6. MTP tensor は Qwen4 のみ（8.3 MiB）。母艦は GGUF 側に 0 tensors で、本番は `--mtp …/mtp/rt` の
   runtime 側。L1 枠計算に効くので §3.6 の境界メモに置く。
7. 参考（エンジン側の数値）：稼働 8010 のログは母艦 full-const 時を `total_experts=48.82 GiB`
   （`strata-tp.log:611800`）と数える。GGUF ヘッダの `expert_packed` 47,962.5 MiB（= 46.84 GiB）との
   差 約 1.9 GiB は共有 expert・席の stride 等の要因と推定（**要確認**）。

## 3. 最小 L1 / L2 / L3 メモリ収支と低容量動作設計

### 3.1 現行 3 GPU / 64 GB RAM の実測内訳（稼働 8010）

| 項目 | 実測値 | 出典 |
| --- | --- | --- |
| L1 常駐 expert | 24.25 GiB（12.13 GiB/枚・RTX 2080 Ti ×2） | `strata-tp.log:611801`（Auto-offloaded 12346 experts） |
| L1 の枠計算 | 空き 21.33 / 21.49 GiB → 「MAX VRAM の 100% − 9.20 GiB reserve」 | `strata-tp.log:611798-611799`、`strata_tp.prod.conf:20,33`（`VRAM_PCT=100`／`VRAM_RESERVE=9.2`） |
| L2（RTX 5070 12 GB）アリーナ | 47 banks × 128 MiB = 5.875 GiB、`tier_free_mib=1851`（cap 8.0 GiB・reserve 2.0 GiB） | `/v1/l2/status` 実測、`engine/src/split/src/l2_offload.cu:2273-2274`（`FNX_L2_GIB` 既定 8.0／`FNX_L2_RESERVE_GIB` 既定 2.0） |
| L3 host expert | 24.57 GiB（pinned originals、pools 4279 / 5321 / 2294 / 336） | `strata-tp.log:611801` |
| word tables（PLE + token_embd + output） | 27.5 GiB。boot 時 mlock 3.0 GiB（5.0 GiB を reserve）→ tier の copy back 後に 5.0 GiB 追加、19.5 GiB は解凍のまま | `strata-tp.log:611795`、`strata-tp.log:611831`、`engine/src/split/src/model.cpp:2003-2014`、`engine/src/split/src/memlock.hpp:1-14` |
| 会話キャッシュ（host memory） | 4,096 MiB（`--conversation-cache-mib 4096`） | 起動 cmdline、`engine/src/split/tools/sfnx.cpp:213`（host memory と明記）・`:242`・`:627` |
| pinned index 等の計画余白 | 2.18 GiB（pinned index + 会話 cache + staging） | `strata_tp.prod.conf:27`（コメント実測） |
| プロセス合計 | VmRSS 44.17 GiB・VmSwap 7.96 GiB・VmHWM 52.78 GiB・VmLck 8.0 GiB・Threads 32 | `/proc/690934/status`（本ターン実測） |
| cgroup 上限 | 56 GiB | `strata_tp.prod.conf:6`（`MEM_CAP_GIB` → `FNX_RAM_LIMIT_GB`） |
| VRAM 実占有 | 5070 9,923 / 12,227 MiB、2080 Ti 21,142 / 22,528 MiB・21,124 / 22,528 MiB | `nvidia-smi --query-gpu=…`（本ターン実測） |

`/v1/l2/status` の `tier_gpu` と `--l2-gpu` の意味域は `engine/src/split/src/l2_offload.hpp:26-27`
（visible ordinal であって nvidia-smi index ではない）で解る。物理的には 5070 12 GB 側が L2 アリーナ。

### 3.2 最小構成 A（12 GB VRAM 1 枚 + 16 GB RAM）の枠割り

| 枠 | 現行値 | 最小構成 A の設計値 | 手段（一次根拠） |
| --- | --- | --- | --- |
| L1 expert | 12.13 GiB/枚 | **2.5–3.5 GiB** | `VRAM_RESERVE=9.2`（`strata_tp.prod.conf:33`）は 22 GB 前提の値。12 GB 級で組み替え、hot set だけ常駐 |
| L2 ワーク／帰化席 | cap 8.0 GiB（47 banks） | **1.0–2.0 GiB（8–16 バンク）** | `FNX_L2_GIB`（`l2_offload.cu:2273`）、`FNX_L2_RESERVE_GIB`（`:2274`） |
| L3 pinned expert originals | 24.57 GiB | **0 GiB** | `FNX_ZERO_BOOT=1`（`engine/src/split/src/zero_boot.hpp:1-3,49`：席はあるが byte は無い。pinned originals を最初から約束しない） |
| L3 cold pools | 4,096 MiB/card | **2,048 MiB 合計** | `FNX_L3_CAP_MIB`（`zero_boot.hpp:196-203`、既定 4096/card） |
| word tables | 27.5 GiB（mlock 8.0 GiB） | **非滞留**（mlock ≤ 2 GiB・prefault しない） | §3.4。テーブルは `engine/src/split/src/gguf.cpp:272` の `MAP_SHARED` mmap 経由なので需要ページングと `DONTNEED` がそのまま効く |
| 会話キャッシュ | 4,096 MiB | **512 MiB** | `--conversation-cache-mib`（`tools/sfnx.cpp:242,627`） |
| prefill stage | 384 MiB（既定） | 384 MiB（**要実測**） | `engine/src/split/src/prefill.cu:1319-1323`。ゼロブートでは既定 384 MiB が足りない旨のコメントが既にある（`:1322-1323`）ので Gate C で決める |
| 合計（推定） | 約 52 GiB（RSS + swap） | **約 11–13 GiB** | 16 GiB に対して OS・ページキャッシュ用 3–5 GiB を残す |

### 3.3 L3 固定席プール（同一 GGUF を 128 MiB 単位で直コピー）

- 席は **128 MiB バンク単位**で確保し、中身は §4 で解決した extent 群を読む。既存の「自分の写しを持たない
  行が原版をその場で読む」系譜は `RowHome::InPlace`（`engine/src/split/src/l2_bank_pick.hpp:409-420`）で、
  拒否との分岐は `:418-419` と `may_deref_gpu()`（`:424`）に既に書き分けられている。
- **押し出し = writeback 0**：席の中身が母艦 GGUF の複製である限り clean なので、元が原版であり
  単純破棄でよい。蒸留由来（dirty）は §5 の結晶化完了まで捨てない（§1.3）。
- 席の解放は世代参照と整合させる。L3 席が旧世代参照のまま消えると reader が迷うため、Step 5c の
  2 フェーズ退避（`engine/src/split/src/l4_stage.hpp:1285-1336`、`engine/src/split/src/l4_bank.hpp:1436-1452`）
  と同じ形 Adopt 「目録から外して republish する（Phase A）→ 旧世代と in-flight 参照 0 を確認してから解放
  （Phase B）」。RAM 席には `unlink` が無いので、Phase B は「解放」に読み替える。
- LRU はアリーナ側の冷热さ尺度に揃える（Step 1 設計書 `docs/step1_unified_128m_bank_design.md:48` の
  `pick_banks()` 系）。上限超過時に **同期確保しない**（満席なら待たず、解読先を L4 に戻す）。
  上限超過を待って確保すると §3.2 の枠割りが崩れ、`VmSwap` 増に直結する。

### 3.4 母艦 27.5 GiB の word tables を 16 GB RAM で非滞留にする

- 実測：PLE 単体 27,466.0 MiB・1 行 90 B・語彙 248,320 系統。ホストは 1 token で **約 24 行を散引**する
  （`engine/src/split/src/model.cpp:2012` のコメント「the host reads about 24 scattered rows of it a token
  against one row of the token embedding」）。
- 現行は起動時に全 table を RAM へ読み込み、mlock は「boot 3.0 GiB + tier copy back 後 5.0 GiB」
  （`strata-tp.log:611795`、`:611831`）。読み込みは `strata-tp.log:611796`
  「token_embd.weight and per_layer_token_embd.weight (29.5 GB) read in RAM in 0.3 s」。
  0.3 s という値はページキャッシュが温まっていた結果と解釈（**推測・要実測**）。16 GB 級では
  **この prefault 自体が RAM を押し潰す**。
- 設計（4 点）：
  1. mlock は上位スライスだけ。`engine/src/split/src/memlock.hpp:105-110` の budget は空き RAM と
     reserve を見るので、`FNX_RAM_MARGIN_GIB`（`strata_tp.prod.conf:27`）を上げるだけで縮む。
     after-drop credit（`engine/src/split/src/model.cpp:240-244`、`FNX_MLOCK_CREDIT_GIB` 既定 5.0）は
     16 GB 級では 0–1 GiB にする。
  2. 起動時 prefault（16 thread 読み込み、`memlock.hpp:13`）を止めるノブを新設
     （`FNX_TABLE_PREFAULT`、既定 `1`＝現状維持）。
  3. **PLE の行単位 `DONTNEED` はしない**（次に読む行が散引なので逆効果）。落とすのは expert 側
     ストリーミングページで、Step 5c の drain と同じ門を使う
     （`engine/src/split/src/l4_stage.hpp:379-388`、`zero_boot.hpp:424-443` `FNX_ZB_DRAIN`／
     `FNX_ZB_DRAIN_FLOOR_MIB` 既定 4096）。
  4. 監視は `VmSwap`。`FNX_ZB_SWAP_FLOOR_MIB`（既定 0、`zero_boot.hpp:452-460`）がしきい値になる。

### 3.5 L3 ミス時の分離設計（128 MiB 同期読みをデコードに入れない）

- 同期で読むのは **欠損 1 expert だけ**：母艦 2.0 MiB・Qwen4 2.2 MiB・DeepSeek 13.1 MiB（§2.3 の実測）。
  128 MiB を同期読むと 1 層あたり母艦 737.5–1,300.0 MiB / DeepSeek 4,252.5 MiB の流れの中で stall になる。
- 128 MiB バンク全体の搬入は **非同期**（§4.2 の 5b/5c ワーカー、または §3.3 の席プール充填ワーカー）。
  hot path は `quiet` を待たず、`RouteDecodeHot` の解決先が空なら Step 4a の archive 拒否と同じ流儀で
  拒否して上位に返す（`tier_catalog.hpp:116-126`）。
- 判定可能にするため、1 expert 同期読みと 128 MiB 非同期搬入は **別ログキー**にする
  （§5.4 の 1 行ログ様式に `hit=expert|bank` として出す）。

### 3.6 2 枚目 GPU（L2 専任）へ将来広げる口（境界メモ）

- L2 蒸留専任化：12 GB 級 1 枚では §5 のアイドル時量子化が L1 と枠を争う。2 枚目を L2 専任にすると
  `FNX_L2_GIB` を丸ごと蒸留専用にできる（`l2_offload.hpp:26-27` は visible ordinal の契約）。
- MTP 層の L2 退避で L1 枠を増やす案：本番は `--mtp …/mtp/rt` を L1 に置く。母艦 GGUF 側に MTP tensor は
  0（§2.2）で、Qwen4 だけが 8.3 MiB。MTP 席を L2 へ逃がすと draft 実行ごとに転送が乗るので、
  **増える枠と引き換え**。値は 6c で実測してから決める（設計で決めない）。

## 4. 媒体別 128 MiB バンク取得

### 4.1 SSD 生 GGUF の直接 `pread`（仮想バンク）

- 128 MiB の複製を作らず `(asset, row_base, ordinal)` → `[(shard fd, offset, len), …]` の extent 表で解決する。
  1 expert = gate / up / down の **3 extent**（§2.5 制約 1）。1 extent が 128 MiB を跨いでよい
  （1 expert 2 MiB 級なら 1 extent ≪ 128 MiB、DeepSeek では 3,780 KiB/expert × 3）。
- 索引形式の 2 案（§8 判断点 2）：
  - **(A) 仮想バンク表**：起動時に GGUF ヘッダ（KV + tensor info、実測 5.5–10.5 MiB）から導出し、
    マニフェストに載せる。ディスクに `.bank128` を作らない。fd は shard 每 1 本（`l4_bank.hpp` の lazy open
    と lease 参照に乗せる：`engine/src/split/src/l4_bank.hpp:294-296` の `refs`、`:1337-1393` の `adopt()`）。
    CRC は原 GGUF を信頼（fail-open）か、L3 席に着いた時点で 1 回だけ計算して manifest に寄せる。
  - **(B) `.idx` 実体生成**：128 MiB 每に `bank128.hpp` の索引（`:55` `.idx`、`:707` `payload_crc64`、
    `:718-719` `format_tag` / `family`）を書いて置く。既存契約そのものだが、母艦 375 枚・
    DeepSeek 1,392 枚分の小ファイルと CRC 1 回分のコストがある。
- 統合先は単一台帳（`engine/src/split/src/tier_catalog.hpp:1-14`）で、「home = GGUF 直読」の資産として
  既存の 128 MiB bank 資産と同列に扱う。台帳は既に「母艦 GGUF と分解済み bank を同じ 1 枚の台帳に載せる」
  設計（`:1-14`）なので、追加するのは asset の home と extent 解決のみ。

### 4.2 HDD GGUF は Step 5 のワーカーへ接続する

- 5b の昇格（`l4_stage.hpp:775` の `copy_member()`、`:1230` の `make_room()`、
  `.tmp` 書き出し → サイズ・CRC-64/XZ 検証 → `fsync` → 原子的 rename）と、5c の位相ゲート
  （`:328-379`）、platter 側 16 MiB slice `DONTNEED`（`:379-388`）、2 フェーズ退避（`:1285-1336`）をそのまま使う。
- Step 6 が足すのは **cut（1 expert 群の 128 MiB 束ね）**。5b の copy は「1 ファイル → 1 ファイル」なので、
  cut は extent 収集（ExtentGather）の追加になる。HDD 資産には `.bank128` が無いので、これは
  **6a の必須部品**（§7.1）。
- 複数シャード跨ぎ（DeepSeek）は extent 表で吸収し、1 bank が 4 ファイルに跨ってよい（§2.5 制約 5）。
- hot path の HDD 接触 0 は、昇格完了まで当該資産が `tier_hint = hdd` のまま拒否されることで保たれる
  （`tier_catalog.hpp:116-126`）。

## 5. L2 アイドル非同期量子化 ＆ `.bank128` 結晶化ワーカー（Step 6 コア）

### 5.1 いま同期に量子化している箇所（一次）

- `engine/src/split/src/engine.cu:3136-3185` の `stage_row()`：差分行を base に足して
  **座席の形式へ requantize** する。1 行ずつ、staging buffer 1 枚のみ（コメント
  「2b's contract is no bulk expansion」。`engine.cu:3136-3138`）。帰化（`src/l2_naturalize.hpp`）の
  境界で座席に着く瞬間に走る。
- ロード時変換：`engine/src/split/src/tensor_convert.hpp`（非対応型を dequant → 1 回 requant。
  `:231 quantize_q8_0`、`:243 wanted_type`、`:260 convert`、`:288 repack_q2_0_to_q4_0`）。呼び手は
  `engine/src/split/src/gguf.cpp:190`（`wanted_type`）と `:206`（`convert`）。稼働 8010 では
  起動時に `gguf: 676 dense/small tensors converted to Q8_0/F32 at load`（`strata-tp.log:611794`）で、
  routed experts は型を保っている。
- `engine/src/split/src/engine.cu:2809`：ggml に名前の無い block 型には requant できない（拒否）。

### 5.2 状態機械

```
IDLE --(witness == 0 && 量子化待ちの席がある)--> CLAIM
CLAIM -- chunk 每にスライス（既定 16 MiB）--> QUANT --全 chunk 完了--> VERIFY
VERIFY --サイズ & CRC-64/XZ 再読込一致--> LAND（.tmp → fsync → rename）
LAND --manifest を .lock(flock) + read-modify-write + .tmp → fsync → rename--> MANIFEST
MANIFEST --reload_mutex() で republish → adopt()--> RELOAD --> DONE
```

- **中断／再開**：`QUANT`／`VERIFY` の **chunk 境界で** `phase_slot()`（`l4_stage.hpp:328-339`）を読み、
  `1`（hot）なら `.tmp` を捨てて IDLE へ戻る（席のバイトは生かしたまま）。`-1`（未 publish）は待たない。
  上限は `FNX_L6_QUANT_MAX_WAIT_MS`（既定 20,000 ms。Step 5c の `FNX_L5_STAGE_GATE_MAX_WAIT_MS`
  ＝ `l4_stage.hpp:172` と同じ飢餓防止の形）。
- **投入元**：`quiet` 窓は既存（`engine/src/split/tools/sfnx.cpp:1323` の
  `const bool quiet = !any_decoding();` と `:1327` の `set_phase(quiet)`）。**新規スレッドは既定 0 本**で、
  ノブ ON 時のみ 1 本（5b/5c の job 表 `l4_stage.hpp:467-560` に job 種を足すか、別 worker 1 本。
  job の意味が違いすぎるので別 worker を推奨）。
- 既存の `stage_row()` は **そのまま残す**（6b で置換しない）。6b は「新規に量子化される席」だけを
  idle 窓へ移し、既存 2b 契約（bulk expansion 禁止）を変えない。

### 5.3 出力形式と解決経路

- 2 形式（§8 判断点 3）：
  - **(A) 母艦 GSQ の層別形式**：§2.4 の実測層別表をターゲット表として持ち、通常量子化の `.bank128` に結晶。
    `engine.cu:2870-2879` の要求と自然に合う。
  - **(B) Step 4d の差分 3 タグ**：`LOWRANK_DELTA` / `ACTIVE_CHAN_DELTA` / `BITPLANE_SLICE`
    （`engine/src/split/src/bank128.hpp:77-79`）。契約は既にあり、`.idx` に rank / chan mask / plane を
    記録する（`:681-683`、検証は `:884-921`）。base 依存になる。
- 着地は Step 5 と同じ 3 段：`.tmp` → 検証 → `fsync` → rename、manifest は `.lock` + read-modify-write +
  原子的 rename、`republish("idle")`（`l4_stage.hpp:1346-1349`）→ Step 5a の `reload_mutex()`
  （`engine/src/split/src/l4_reload.hpp:99`、`:115`）→ `adopt()`（`l4_bank.hpp:1337-1393`）で世代切替。
  以降その expert は **fast tier として解決**される。
- 資源：新規 pinned 0。`DONTNEED` は **source 側**（L2 ワーク席に対応するホスト staging と、読み直した
  HDD/SSD 原本）だけ。land 直後の SSD 側は落とさない（Step 5c §11.2 の決定と同一）。

### 5.4 観測ログと管理口

- 1 行ログ（新規キー）：`fnx: l6idle: quantize: ok=1 seats N experts M <detail> in T ms: gen A -> B; …`。
  様式は Step 5 の 1 行要約（`l4_stage.hpp:1461-1508`）を踏襲し、追加フィールドは Step 5b パーサ非破壊の
  位置（`platter read … in T ms` の直後・`-- <why>` の前）に置く。
- `/v1/l2/status` のキー集合は変えない。状態を見るなら専用エンドポイント（`POST /v1/l6/idle-quant` など）で、
  Step 5a の `POST /v1/l4/catalog/reload` と同列に置く。

## 6. Step 7（異種 LLM 蒸留・ルーティング）への接続仕様

### 6.1 GGUF 異同判定キーと自動ルーティングの契約

- signature := (`general.architecture`, `block_count`, `embedding_length`, `expert_count`,
  `expert_used_count`, `expert_feed_forward_length`, `attention.key_length`, `attention.value_length`,
  `attention.head_count`, `rope.dimension_count`, tokenizer `pre`, 語彙サイズ)。
- **signature 一致 → L3 直コピー経路**（§3.3）。**signature 不一致 → L2 蒸留経路**（§5）。
  構造距離が閾値超（下表の DeepSeek 行）→ **拒否（fail-closed・1 行ログ）**。
- 実測で 3 系列に当てた結果：

| 比較 | 判定 | 差分（実測値） |
| --- | --- | --- |
| 母艦 vs Qwen4-35B-A3B | 不一致（同 arch・同語彙） | block 48↔41、hidden 2560↔2048、experts 512↔256、used 10↔8、expert_ffn 640↔512、`pre` `qwen35`↔`qwen4`、MTP 0↔6 tensors |
| 母艦 vs DeepSeek-V4.1-Flash | 不一致（別 arch） | arch `qwen4exp`↔`deepseek41`、hidden 2560↔5120、key/value 256↔512、MLA `output_group_count=8`、GDN 16↔0、engram 0↔2 層、語彙 248,320↔129,280、`pre` `qwen35`↔`joyai-llm` |

- 契約の置き場：Step 5 確定仕様 4 の drop-in / shard manifest 統合読み込みに `model_id` と signature を載せる。
  `.idx` の `family`（`bank128.hpp:111-113`、`xmoe_rw` の 5 名辞書と同一）は解決器の選択に使うが、
  **signature の代用にはしない**（family は範囲が狭い）。

### 6.2 Qwen4-35B-A3B（近い系列）

- 量子化差の吸収：Qwen4 の expert は down `Q5_K`/`Q6_K`、gate/up `IQ4_XS`/`Q4_K`/`Q5_K`（§2.4）。
  L2 で FP16/BF16 に展開 → 蒸留 → アイドル時に母艦 GSQ（down `IQ4_NL`、gate/up `IQ2_S` 等）へ再量子化。
  展開は §5 の `CLAIM` 段（idle 窓）でやり、1 expert あたりの展開量は
  1,792–2,248 KiB → 約 5.4–6.6 MiB（bpw 4.25–6.5625 → 16 bit の 2.4–3.8 倍）。
- 次元差の吸収：**代数畳み込み** `W'_gate = (W_gate + ΔW) P`（`P` は hidden 2048 → 2560 の射影）。
  `expert_ffn` 512 → 640 は拡張ではなく **活性ベースの `d_ff` 圧縮**で埋める
  （`ACTIVE_CHAN_DELTA` の chan mask が既に契約にある：`bank128.hpp:682`、検証 `:892`）。
- 語彙一致（248,320）なので、トークン単位の挙動蒸留はそのまま使える。`pre` の差は前処理の話で、
  埋め込み行が同一位置かは未確認（**要実測**）。

### 6.3 DeepSeek-V4.1-Flash（遠い系列）

- 量子化差：expert が `Q2_K`(2.625) 中心。L2 で FP16 展開すると 1 expert 約 **67.5–88.4 MiB**
  （11,340–14,850 KiB の 6.1 倍）→ 12 GB 級では 1 expert ずつストリーム必須。
- 構造差：MLA（key/value 512・`output_group_count=8`）、GDN 不在、engram 2 層（`engram_kv.weight`
  Q5_K 103.1 MiB ×2）。母艦の GDN（`ssm.group_count=16`）と MLA は席の形が違うため、
  **expert だけ畳み込んでも attention 側が合わない**。
- 結論：expert 単位の畳み込み＋射影学習（挙動蒸留）が必要で、KV 側は別解（母艦 KV を使うなら
  teacher KV の射影）。実装は Step 7 の後段で、Step 6 の Gate には含めない。

### 6.4 計算コスト見積り（一次数値からの算術。実測ではない）

- Qwen4 を 1 回畳む：1 行列あたり `out × in × hidden_out × 2` FLOP。
  gate/up は `512 × 2048 × 2560 × 2 ≈ 5.4 GFLOP`、down も同規模 → **1 expert 3 本で約 16 GFLOP**。
  expert 総数 256 × 41 = 10,496 → **約 168 TFLOP**。GPU（2080 Ti Tensor 系）で数分、
  CPU 12 スレッド（`FNX_CPU_THREADS=12`）で 10–20 分と見積る（**要実測**）。
- DeepSeek：1 行列 `2304 × 5120 × 2560 × 2 ≈ 60 GFLOP` → 1 expert 約 181 GFLOP、
  expert 総数 384 × 40 = 15,360 → **約 2,800 TFLOP**。GPU 1 枚のアイドル窓で回すなら分割前提（**要実測**）。
- SDXL CLIP 蒸留の知見の横展開：`xmoe_rw` の graduation / distill 枠組み（教師 30 s → 差分 → 座席）が
  そのまま使える。接点（read-only 確認）：
  `src/xmoe_rw/cold_clone_rw.py:566`（`slots_for`）、`src/xmoe_rw/jit_synthesis.py:4948`
  （`_aim_cold_experts_at_pin`）、`:3671`（`release_card`）。12 GB 級で 2 モデルを L2 cache と並べられない
  問題は `release_card` の側で既に解決されている（docstring 実測）。

## 7. サブステップ分割・ノブ設計・Gate 計画

### 7.1 Step 6a — 最小 L3 固定席プール ＋ SSD GGUF 直接解決（HDD は cut 付き昇格）

- 範囲：1 expert 同期 `pread`（§3.5・§4.1）、L3 固定席プール（§3.3）、HDD cut（§4.2）。
- ノブ（すべて既定 OFF）：`FNX_L6_DIRECT`（`0`）、`FNX_L6_DIRECT_L3_MIB`（`0`＝席プール無し）、
  `FNX_L6_CUT`（`0`）。二重門は Step 5 と同様に `FNX_L4_CATALOG` との AND。
- ログ：`fnx: l6direct: ok=1 …`（1 行、§5.4 の様式）。
- Gate A（CPU 単体）：1 expert = 3 extent 解決／1 bank が 4 シャードに跨ぐケース／OFF 時 I/O 0・印字 0・
  スレッド 0／席押し出しが writeback 0／参照 0 確認まで解放しない／extent 範囲外読み拒否。
  ASan+UBSan（error 0）・TSan（warning 0）・変異 3 種（extent 検証を外す／世代確認を外す／LRU 上限を外す）。
- Gate B：`cuobjdump` 差分 0 行（§7.4）。
- Gate C `--step6a-only`（4–6 分）：Run 16a（OFF 無影響：`l6direct` 印字 0 行・Threads 32 据え置き・
  台帳 md5 と asset inode/mtime_ns 不変）／Run 16b（SSD 直読で 1 expert 解決 → archive 拒否解除 →
  `banks_active` 整合 → `VmSwap` 増 0）。

### 7.2 Step 6b — L2 アイドル非同期量子化＆結晶化

- 範囲：§5 の状態機械。**新規に量子化される席だけ**を idle 窓へ移し、既存 `stage_row()` は残す。
- ノブ：`FNX_L6_IDLE_QUANT`（`0`）、`FNX_L6_QUANT_CHUNK_MIB`（`16`）、
  `FNX_L6_QUANT_MAX_WAIT_MS`（`20000`）、`FNX_L6_QUANT_TARGET`（`mother`｜`delta`）。
- Gate A：witness `1` で停止・`0` で再開・MAX_WAIT で飢餓しない・land 失敗時に `.tmp` 全破棄・
  manifest 不変・世代不変・CRC 不一致 fail-closed・層別ターゲット表外の型を要求したら拒否・
  結晶 bank が次世代で fast tier 解決・8t 並列 read 中の結晶化で ENOENT 0。変異 4 種。
- Gate C `--step6b-only`（4–6 分）：Run 17a（OFF 無影響）／Run 17b（quiet 窓で 1 席結晶 → `gen` 進行 →
  L4 解決 → `VmSwap` 増 0 → Step 5b パーサ互換）。

### 7.3 Step 6c — 最小 L1/L2/L3 構成の実機検証

- 範囲：§3.2 の枠割りを gatec の新 run tag で組み、`VmSwap`・`banks_active`・`prompt_ms`・tok/s を測る。
  RAM 側は cgroup `memory.max` で 16 GB 級を模擬する（`strata_tp.prod.conf:6` と同じ仕組み）。
- ノブ：`FNX_TABLE_PREFAULT`（既定 `1`＝現状維持、`0` で prefault 停止）、
  `FNX_L6_PLE_KEEP_MIB`（既定 `0`＝cap 無し）。
- Gate C `--step6c-only`（6–10 分）：12 GB 級 1 枚相当＋RAM 上限 16 GiB で 1 往復推論。
  判定は `/health=200`・`VmSwap` 増が閾値未満・Xid 0・`banks_active` が 0 でないこと。

### 7.4 Gate B（全段共通）

- `build_sm75` 増分 RC=0・警告 0・`cuobjdump --dump-resource-usage -arch sm_75` が
  `logs/tmp/s3i_res.txt`（7,533 行・3,542 シンボル）と差分 0 行・ELF `sm_75 34 / sm_120 35 / sm_120a 1` 不変。
- 6a/6b の中身は CPU 側（extent 解決・manifest・idle ワーカー）なので `.cu` を触らない。
  量子化カーネルを GPU でやりたい場合は Gate B の new baseline が必要で、§8 判断点 3 の選択に効く。

## 8. 実装前にユーザー確認が必要な判断点（4 点）

1. **着手順**
   - (A) **6a → 6b → 6c（推奨）**：6a は既存 Step 5 の門の上で動き、メモリ枠の実測（§3.2）を先に固められる。
     6b の量子化は枠が決まってからでないとスパイク計測ができない。
   - (B) 6b 先行：量子化の目処を先に付けられるが、席の枠が未確定のままでは低容量動作の検証が遅れる。
2. **SSD GGUF 直読の索引形式**
   - (A) **仮想バンク表（推奨）**：追加ファイル 0・GGUF ヘッダ（5.5–10.5 MiB）から導出・
     CRC は原ファイルを信頼。ただし `bank128.hpp` の索引契約とは別系統の解決経路が増える。
   - (B) 128 MiB 每に `.idx` 実体：既存契約そのまま（CRC・format_tag・family が全部使える）。
     代价は母艦 375 枚・DeepSeek 1,392 枚分の小ファイルと CRC 1 回分。
3. **L2 アイドル量子化のターゲット形式**
   - (A) **母艦 GSQ の層別形式（推奨）**：`engine.cu:2870-2879` の座席形式契約と自然に適合し、
     解読路を増やさない。層別ターゲット表（§2.4）が必要。
   - (B) Step 4d の 3 タグ（`LOWRANK_DELTA` / `ACTIVE_CHAN_DELTA` / `BITPLANE_SLICE`）：容量は小さいが
     解読路 3 本と base 依存が増える。GPU カーネル追加なら Gate B の baseline 更新も必要（§7.4）。
4. **12 GB / 16 GB 級の検証台**
   - (A) **gatec の `--step6c-only` で cgroup `memory.max` を絞って 16 GB 級を模擬（推奨）**：
     現機 1 台で完走でき、本番 8010 とは別 run tag で守れる。
   - (B) 実 16 GB RAM の別機で測る：mlock とページキャッシュの挙動は現実値になるが、
     Gate C の反復環境が増える。

## 9. この設計がまだ証明していないこと（正直メモ）

- 本ターンは GGUF **ヘッダのみ read-only**（テンソル本体 read 0 行）。したがって以下は設計値：
  量子化・展開・畳み込みのスループット、射影 `P` の品質、16 GB 級でのページキャッシュ挙動、
  tok/s と `prompt_ms` の落ち方。
- 母艦 `pre=qwen35` と Qwen4 `pre=qwen4` の埋め込み行同一性は未確認。
- 稼働ログの `total_experts=48.82 GiB` と GGUF ヘッダ `expert_packed` 46.84 GiB の差 約 1.9 GiB の内訳は未確認。
- DeepSeek の gate↔down 距離は複数シャード跨ぎで、物理シーク距離は未測定（§2.3 注）。
- 実機 Gate C（`--step6*-only`）は未実行。`logs/tmp/gatec_step1/` 側のランナー追加は 6a/6b/6c の各段でやる。
