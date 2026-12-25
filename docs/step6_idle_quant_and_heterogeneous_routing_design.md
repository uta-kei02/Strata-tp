# Step 6 設計案：最小階層構成・L2 アイドル非同期量子化・媒体別 128 MiB 取得・異種 LLM 経路

ブランチ `feat/step6-minimal-tier-idle-quant`（`main` = `c01fb5ec3` から分岐）。
§1〜§9 が設計で、§10 / §11 / §12 は Step 6a / 6b / 6c の **実装確定記録**（結線行・ノブ既定値・Gate A / Gate B の
一次実測・実機 Gate C）、§13 が 3 段の確定値と Step 7 への入口。実機 Gate C は 3 段とも完走している（6a
`run/20261225-073454` / 6b `run/20261225-115415` / 6c `run/20261225-190630` / いずれも `FAIL 0`）。
出荷配置 `engine/strata-split-2-sm75` の MD5 は `443db65350dbde071a851c9350f419be` のまま不変、本番 `8010`・
`xmoe_rw`（`2e852d3`）・GPU は非接触で、設計起案ターンで実行したコマンドはすべて read-only。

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
- ノブ（すべて既定 OFF）：`FNX_L6_DIRECT`（未指定＝OFF）、`FNX_L6_DIRECT_L3_MIB`（`0`＝席プール無し）、
  `FNX_L6_CUT`（未指定＝OFF）。二重門は Step 5 と同様に `FNX_L4_CATALOG` との AND。
  実装で増えた補助ノブ 4 個（`FNX_L6_DIRECT_FILL_MIB` / `FNX_L6_DIRECT_DRAIN` /
  `FNX_L6_DIRECT_GATE_MAX_WAIT_MS` / `FNX_L6_DIRECT_LOG_EVERY`）の既定値は §10.2 に書く。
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
   - **確定（2026-12-25）: 案 A**。6a を `engine/src/split/src/l6_direct.hpp` として実装し、6b / 6c は未着手
     （§10）。
   - (A) **6a → 6b → 6c（推奨）**：6a は既存 Step 5 の門の上で動き、メモリ枠の実測（§3.2）を先に固められる。
     6b の量子化は枠が決まってからでないとスパイク計測ができない。
   - (B) 6b 先行：量子化の目処を先に付けられるが、席の枠が未確定のままでは低容量動作の検証が遅れる。
2. **SSD GGUF 直読の索引形式**
   - **確定（2026-12-25）: 案 A（仮想バンク表）**。追加ファイル 0 で、GGUF ヘッダから 1 expert = 3 extent
     を解決し 128 MiB 仮想バンクへ束ねる（`l6_direct.hpp:351-377`・`Table::load` `:2260`）。`.idx` 実体は作らない
     （§10.1）。
   - (A) **仮想バンク表（推奨）**：追加ファイル 0・GGUF ヘッダ（5.5–10.5 MiB）から導出・
     CRC は原ファイルを信頼。ただし `bank128.hpp` の索引契約とは別系統の解決経路が増える。
   - (B) 128 MiB 每に `.idx` 実体：既存契約そのまま（CRC・format_tag・family が全部使える）。
     代价は母艦 375 枚・DeepSeek 1,392 枚分の小ファイルと CRC 1 回分。
3. **L2 アイドル量子化のターゲット形式**
   - **確定（2026-12-25）: 案 A（母艦 GSQ の層別形式）**。Step 4d の差分 3 タグは Step 7 側の差分保存口として
     温存する。6a は量子化を 1 行も増やしていない（§10.7）。
   - (A) **母艦 GSQ の層別形式（推奨）**：`engine.cu:2870-2879` の座席形式契約と自然に適合し、
     解読路を増やさない。層別ターゲット表（§2.4）が必要。
   - (B) Step 4d の 3 タグ（`LOWRANK_DELTA` / `ACTIVE_CHAN_DELTA` / `BITPLANE_SLICE`）：容量は小さいが
     解読路 3 本と base 依存が増える。GPU カーネル追加なら Gate B の baseline 更新も必要（§7.4）。
4. **12 GB / 16 GB 級の検証台**
   - **確定（2026-12-25）: 案 A（cgroup `memory.max` で 16 GB 級模擬）**。6c の `--step6c-only` 側で効く話で、
     6a の Gate C とは別 run tag にする（§7.3）。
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
- 実機 Gate C は 3 段とも完走した（§10.8 / §11.9 / §12.9）。それでも残る未測定は、hot 窓での安全中断と再開
  （3 本とも `gated 0 (0 ms paused)` = quiet 窓でしか見ていない。CPU 単体の `hot_pauses_and_continues` が担保）、
  既存 8010 を止めずに 16 GiB 枠へ入る運用（Run 18b は 8010 を止めてから scope へ入っている）、異種 GGUF の
  実データに対する蒸留品質（Step 7）。

## 10. Step 6a 実装確定（結線行・ノブ既定値・Gate A / Gate B / ランナー結果）

2026-12-25 に `feat/step6-minimal-tier-idle-quant` で実装した 6a の確定記録。CPU 単体・sanitizer・ビルド・
ランナー dry-run / mock の一次結果はここで、実機 Gate C の確定値は §10.8（`run/20261225-073454`）に置く。

### 10.1 実装ファイルと結線位置

| 役割 | 場所 |
| --- | --- |
| 仮想バンク表（1 expert = 3 extent / 128 MiB 束ね） | `engine/src/split/src/l6_direct.hpp:351-377`（`Extent` / `Expert` / `VBank`）、積上げは `Table::build_experts()` `:2040`、シャード横断のヘッダ解読は `parse_shard_header()` `:1885` |
| 原本 `pread`（複製を作らない読み） | `read_extent()` `:499`（1 MiB 刻み・末尾 `POSIX_FADV_DONTNEED`）、`Table::read_expert()` `:544`、`Table::read_bank()` `:580`、hot route 用の解決は `Table::gather_read()` `:646` |
| 解決の門（archive 拒否はそのまま） | `resolve_row()` `:1677`（`tier::route_allows()` を通るので HDD 原本は hot path で拒否されたまま） |
| L3 固定席プール（writeback 0） | `Pool` `:711`・`pool_open()` `:727`・`pool_fill()` `:825`（claim → 読み → publish）・`pool_look()` `:809`・`pool_retire()` `:794`・`pool_reap()` `:765`（`writebacks` は 0 のまま） |
| HDD cut（Step 5 の昇格と同じ約束） | 依頼簿 `:1045-1073`・`ask_cut()` `:1080`・`cut_one()` `:1230`（`.tmp` → CRC → `fsync` → `rename` → 台帳 `.lock` 追記）・`run_cuts()` `:1432` |
| 無停止世代切替への合流 | `republish_slot()` `:1213`・`bind_republish()` `:1218`、受取口は `engine/src/split/tools/sfnx.cpp:1572-1577`（`l6_republish()` → `l4reload::run()`） |
| 読み手の門 | `l4_catalog.hpp:680-693`（`l6_armed()` を `generations_armed()` の 3 番目の門として追加。未指定時は静的 1 個と 0 との比較のまま） |
| idle tick 結線（新規スレッド 0） | `sfnx.cpp:1346-1352`（`may_hydrate()` が通った窓だけで `pump()` を呼ぶ） |
| boot 表（ヘッダのみ・1 回） | `sfnx.cpp:1670-1676` → `boot_report()` `l6_direct.hpp:1540` |
| 位相 witness（Step 5c の表を購読） | `phase_unknown_or_quiet()` `:475`、停止点は `gate_pause()` `:236` |

### 10.2 ノブと既定値（すべて既定 OFF／未指定時は 1 バイトも変わらない）

| ノブ | 既定 | 意味 |
| --- | --- | --- |
| `FNX_L6_DIRECT` | 未指定＝OFF | 仮想バンク表・L3 席・読み筋そのものの門（`l6_direct.hpp:101`） |
| `FNX_L6_CUT` | 未指定＝OFF | platter GGUF を 128 MiB `.bank128` へ切り出す経路（`:106`）。`FNX_L6_DIRECT` が閉じている限り呼ばれない |
| `FNX_L6_DIRECT_L3_MIB` | `0` | Host RAM の席上限 MiB。`0` は席プール無し（読みは席を通らず原本 `pread`）。128 未満は `pool_open()` が拒否（`:737-740`） |
| `FNX_L6_DIRECT_FILL_MIB` | `128` | 1 idle tick が動かせる上限（1 バンクぶん）（`:128`） |
| `FNX_L6_DIRECT_DRAIN` | `1`（門が開いているときだけ効く） | 読んだソース fd だけを 16 MiB 刻みで `POSIX_FADV_DONTNEED`（`:142`・`kDrainSlice` `:165`）。SSD 側は落とさない |
| `FNX_L6_DIRECT_GATE_MAX_WAIT_MS` | `20,000` | 位相ゲートが hot のあいだに待つ上限。超過したら進む（`:150`） |
| `FNX_L6_DIRECT_LOG_EVERY` | `1` | 何回目の着席で `fill:` 行を出すか（`:171`） |

### 10.3 1 行ログ契約（`say()` `l6_direct.hpp:1500-1531`）

`fnx: l6direct: <boot|cut|fill>: ok=N <detail> in T ms: gen A -> B; totals tables N (refused R), experts E,
banks B, reads RE expert / RB bank (RM MiB), seats S/C held H MiB (seated a, evicted b, pinned c, freed d,
oversized e, writeback f), drains D src call(s) DM MiB, gated G (GM ms paused), cut asked CA made CM refused CR
dropped CD requeued CQ (CB MiB), republish RP, route refusals RR [ -- why]`

- 31 フィールド。門が閉じていると `say()` が最初の 1 行で戻るため、印字は 0 行（§10.7）。
- ランナー側の読み筋は `logs/tmp/gatec_step1/run_gatec_step1.sh:2499-2556`（`s6a_line_facts`）。
  フィールド順を変えたときは `mock/mock_check.sh` の `s6a_line_facts_order` が即座に FAIL する。

### 10.4 Gate A（CPU 単体・sanitizer・変異）

- `l6_direct_test` 14 case 全 pass（`engine/src/split/tools/l6_direct_test.cpp:637-1685`）:
  `off_is_nothing` / `roundtrip_expert` / `bank_grouping` / `seat_pool_drops` / `oversized_bank` /
  `refusal_becomes_a_bank` / `multi_shard_cut_refused` / `write_refused_keeps_ledger` /
  `bad_headers_are_counted` / `drain_is_the_platters_side` / `gate_pauses_and_never_starves` /
  `threads_read_and_reseat` / `idle_tick_prints_what_it_seats` / `ggml_tables_are_pinned`。
  1 case = 1 process（fork）で、ケース横断の singleton 汚染を消してある。
- C++ 全テスト 48 本: pass 47 / fail 1（`card_check_test` のみ GPU 要りの既知 fail）・`build_diag_total=0`
  （`logs/tmp/s6a_gateA_cpp.txt`）。
- ASan + UBSan: ビルド rc 0・診断 0 行・実行 rc 0・エラー 0 行（`logs/tmp/s6a_gateA_asan.txt`）。
- TSan: 並列 case 8 本（`threads_read_and_reseat` / `refusal_becomes_a_bank` / `seat_pool_drops` /
  `drain_is_the_platters_side` / `gate_pauses_and_never_starves` / `roundtrip_expert` / `off_is_nothing` /
  `idle_tick_prints_what_it_seats`）で warning 0 行（`logs/tmp/s6a_gateA_tsan.txt`）。
- 変異 16 種で **15 種 caught**（`logs/tmp/s6a_gateA_mutate2.txt`）: payload base・席の二重 claim・
  oversized 見送り・参照中席の押し出し・route 常時 OK・台帳 append 除去・park 除去（5 拒否で key を休ませる）・
  ゲート常時 hot・ゲート上限除去・末尾 drain 除去・charge 計上除去・退避後 charge 戻し・reap charge 戻し・
  退避後の席再取得・BOOL(型 7) スカラー除去。
- **caught=0 が 1 種あるのは正直に載せる**: `m6a_cap_off`（`l6_direct.hpp:910` の
  `P.charged + b->payload > P.cap` を外す）は、public な呼び出し列では席上限を越えられないためテストが同じ答えを
  返す。理由は (1) 1 席を超える payload は `:833` で先に拒否される、(2) 席数は `pool_open()` が
  `cap / 128 MiB` で作る（`:748`）、(3) 空席 scan・最も冷たい席 scan は `filling` を見る（`:856-860`・`:868-872`）
  ので、空席が見つかる時点で `charged + payload <= cap` が成立つ。この guard は防御コードであり、guard が読む
  `charged` の計上自体は上の 3 変異（`m6a_no_charge` / `m6a_charge_held` / `m6a_charge_no_return`）で
  いずれも FAIL に転じている。
- Python 全スイート: 10 suites / 320 tests / fail 0。`tools/check --only docs` 7 pass、
  `tools/check_links.py --anchors` 切れ 0（`logs/tmp/s6a_gateA_py.txt`・`logs/tmp/s6a_docs_check.txt`・
  `logs/tmp/s6a_links.txt`）。

### 10.5 Gate B（`build_sm75` 増分・`cuobjdump`）

`logs/tmp/s6a_gateB.txt`:

- `ninja` 増分 rc 0・`warning:` 0 行・新規警告 0 行・`error:` 0 行。
- `cuobjdump --dump-resource-usage -arch sm_75` = 7,533 行・844,076 B、基準 `logs/tmp/s3i_res.txt` と
  **差分 0 行**・シンボル表 3,542 件で追加 0 / 変更 0 / 消滅 0。
- ELF: `sm_75 34 / sm_120 35 / sm_120a 1`（不変）。新規カーネル 0（6a は CPU 側だけ）。
- 新ビルド `build_sm75/src/split/strata-split-2` = **`4a10599ffeb7284672569877b0bed082`**。
  出荷 `engine/strata-split-2-sm75` = `443db65350dbde071a851c9350f419be` のまま（差し替えていない）。

### 10.6 ランナー同期（`--step6a` / `--step6a-only`）と mock

- `logs/tmp/gatec_step1/run_gatec_step1.sh`
  - `STAGE_MD5` を 6a ビルド `4a10599ffeb7284672569877b0bed082` へ同期（`SHIP_MD5` は
    `443db65350dbde071a851c9350f419be` のまま / stage symlink は常に最新ビルドなので 4a〜5c 側の期待値も同じ値へ更新）。
  - Run 16a（既定 OFF 無影響）/ Run 16b（`FNX_L6_DIRECT=1` で SSD 直読・L3 席充填）を `:5528-5663` に追加。
    boot 前に 台帳コピー `s6a_direct.manifest` の `bank_split verify`・GGUF asset 解決・原本の
    inode / mtime_ns / size・working drive の `.bank128` / `.idx` 枚数を取ってから起こす。
  - `--step6a-only` は `0. 前提 → 1b → 17 → 1. 8010 → s6a_assets → Run 16a → Run 16b → 終端処理` だけ回す。
  - `CUDA_VISIBLE_DEVICES=""` の dry-run（`logs/tmp/s6a_dryrun_all.txt`）:

    | mode | 結果 |
    | --- | --- |
    | `--step4a` / `--step4b` / `--step4c` | PASS 20 / WARN 0 / FAIL 0 |
    | `--step4d` / `--step5a` / `--step5b` / `--step5c` | PASS 28 / WARN 0 / FAIL 0 |
    | `--step5b-only` / `--step5c-only` | PASS 20 / WARN 0 / FAIL 0 |
    | `--step6a` | PASS 28 / WARN 0 / FAIL 0 |
    | `--step6a-only` | PASS 20 / WARN 0 / FAIL 0 |

- `logs/tmp/gatec_step1/mock/mock_check.sh`: rc 0・実呼び 121 関数・判定向き 418 件すべて一致・
  `set -u` 未定義 0 件。Step 6a で足したのは
  (1) `say()` の 1 行を写しで食わせて 31 フィールドの位置を固定する検査、
  (2) 6 つの判定関数（off / boot / read / drain / nocopy / cut）の向き、
  (3) GGUF asset 解決（bank asset を飛ばす）3 件、
  (4) ランナー本体の静的 5 検査（`s6a_boot_env_s6aon_full` / `s6a_boot_env_s6aoff_closed` /
  `s6a_run16_selfcontained` / `s6a_seat_cap_covers_a_bank` / `s6a_boot_preflight`）。
  5 検査は 5 種の変異でそれぞれ FAIL へ転じることを確認済み（`logs/tmp/s6a_mock_mut/results.txt`）＝
  5c の実機ですり抜けた「boot の env が空」「束縛の無い変数」「quota が 1 バンク未満」「boot 前の verify 無し」
  を Run 16 では通さない。
- 実機確認は **実行済み**（`--step6a-only` / `run/20261225-073454` = `PASS 45 / WARN 0 / FAIL 0`）。一次実測は §10.8。

### 10.7 OFF 時に 1 バイトも変わらない根拠

- `direct_armed()` は `FNX_L6_DIRECT` の語だけを 1 回読む（`l6_direct.hpp:90-105`、`static` 済み）。
- `sfnx.cpp` の 3 箇所の結線（`boot_report` / `pump` / `l6_republish`）はすべてこの門の内侧で呼ばれる。
- `say()` は冒頭で `direct_armed()` を見て戻る（`:1486`）ので、未指定 Run では `l6direct` という語自体が
  ログに出ない。テスト `off_is_nothing`（`l6_direct_test.cpp:637`）は GGUF の open 回数・fd 数・印字行数が
  すべて 0 であることを実文件で確認する。
- `l4_catalog.hpp` の変更は 3 番目の門を 1 つ足しただけで、未指定時は `l6_armed()` が静的 `false` を返す
  （`:680-693`）。Step 5a / 5b / 5c のログパーサと `/v1/l2/status` のキー集合は 6a で 1 つも変えていない。

### 10.8 Step 6a 実機 Gate C（`--step6a-only` / `run/20261225-073454`）

- 判定総計 **PASS 45 / WARN 0 / FAIL 0**（`logs/work.log:14705`）、`Xid 0`（`run/20261225-073454/xid.txt` は 0 行）、
  8010 は Run 終端で自動復旧。実行バイナリは 6a ビルド `4a10599ffeb7284672569877b0bed082`。
- **Run 16a（`FNX_L6_DIRECT` 未設定）**: `fnx: l6direct:` 印字 **0 行**（`grep -c` 実測 0）。門の外では GGUF ヘッダも
  席も開いていない。
- **Run 16b（`FNX_L6_DIRECT=1` / `L3_MIB=512` / `FILL_MIB=128` / `DRAIN=1` / `LOG_EVERY=1`）の 1 行ログ一次実測**
  （`run/20261225-073454/s6aon/strata-tp.log`）:

  | 観測 | 実測値 |
  | --- | --- |
  | `boot:` | tables 1 of 1 GGUF asset・**37 ms**・experts 24,576・banks 378・reads 0 expert / 0 bank・seats 0/4・cut 0 |
  | `fill:` 4 行 | virtual bank 0..3 を **126 MiB / 61 expert ずつ**、437 / 435 / 428 / 443 ms で着席 |
  | 最終 totals | reads **4 bank（506 MiB）**・seats **4/4** held **506 MiB**（上限 512 MiB 内）・seated 4 / evicted 0 / pinned 0 / freed 0・**oversized 0**・**writeback 0**・drains **732 src call(s) 506 MiB**・gated 0（0 ms paused）・cut 0・republish 0・route refusals 0 |
  | GGUF 原本 | `${ZB128_NVME}/Qwen3.8-Flash-Next-GSQ-RCO-abliterated-IQ3_S-00001-of-00002.gguf` を非改変。working drive にあるのは**実体へのシンボリックリンク**（inode 696145・160 B = リンク先文字列長）で、検査はそのリンク自身の inode / mtime / size を見ている。実体は `/run/media/utamaru/68B64B4FB64B1D46/AI/models/.../IQ3_S/...-00001-of-00002.gguf`（inode 1524898・55,063,448,064 B・mtime 2026-11-11 02:13:36）で、Step 6 の全 Run より前に止まっている |
  | Run 台帳 | `s6a_direct.manifest` の md5 = `073be49bd035292a28bce5b4070c2de9`（読み only なので不変） |
  | `/v1/l2/status` | `banks_active 49 / banks_total 49`（host 側の席は card の 128 MiB 席を降ろしていない） |
  | VmSwap | Run 16a 終 6,954,132 kB → Run 16b 終 6,408,124 kB（**増 0**。128 MiB 席は page cache 側で測れている） |
  | 追加ファイル | working drive の `.bank128` / `.idx` を 1 枚も増やしていない（§4.1 の「複製 0」どおり） |

- 着席は virtual bank 0〜3 の 4 枚（506 MiB）まで進んだ。判定 `s6a_direct_reads`
  （`logs/tmp/gatec_step1/run_gatec_step1.sh:5980`）は「1 枚以上・1 バンクぶん（`S6A_BANK_MIN_MIB`）以上・
  上限 512 MiB 以内・`writeback 0`・`oversized 0`」を見るので、4 枚でも契約内だった。
- この機能で一度 FAIL になった 3 件はすべてランナー側（`run/20261225-014007` の knob 未展開と `ZB128_L4A` 未束縛、
  `run/20261225-022442` の `s6a_read_verdict` の表示引数 1 個不足）で、エンジン本体は再ビルドしていない。

## 11. Step 6b 実装確定（結線行・ノブ既定値・状態機械・Gate A / Gate B / ランナー結果）

設計 §5・§7.2・§8 判断点 3 の案 A どおり、量子化ターゲットは **母艦 GSQ の層別形式**（`conv::wanted_type()` の
実測 §2.4 と同じ形）で、Step 4d の差分 3 タグ（`bank128.hpp:77-79`）は Step 7 の差分保存口としてそのまま温存した。

### 11.1 実装ファイルと結線位置

| file | 位置 | やること |
| --- | --- | --- |
| `engine/src/split/src/l6_idle.hpp` | 1,136 行（新規） | 門（`:92`）・job 表（`:254`）・plan（`:438`）・chunk encode（`:547`）・land（`:704`）・boot（`:870`）・idle tick（`:939`）・1 行ログ（`:406`） |
| `engine/src/split/tools/l6_idle_test.cpp` | 1,508 行（新規） | CPU 単体 10 case（1 case = 1 process。singleton 汚染を消してある） |
| `engine/src/split/src/l4_catalog.hpp:690-702` | 4 番目の門 | `l6idle_armed()`（`:694`）を `generations_armed()`（`:702`）に加える。未指定時は static `false` |
| `engine/src/split/src/l6_direct.hpp:1532-1631` | 表の共有 | ヘッダ走査を `build_tables()`（`:1542`）へ切り出し、6a と 6b を開いた Run でも GGUF ヘッダを 2 回読まない（`boot_report()` は `:1607`） |
| `engine/src/split/tools/sfnx.cpp:51` | include | `../src/l6_idle.hpp` |
| `engine/src/split/tools/sfnx.cpp:1356` | idle tick 2 本目 | `if (fnx::l6idle::idle_armed()) fnx::l6idle::pump();`。**新規スレッド 0 本**（5c と同じ tick 相乗り） |
| `engine/src/split/tools/sfnx.cpp:1688-1691` | boot | `fnx::l6direct::bind_republish(&l6_republish)`（6a と同じ 1 本の関数ポインタ / 2 回 bind しても同値）と `boot_report()` |
| `engine/src/split/CMakeLists.txt:239-241` | test 一覧 | `l6_idle_test` を追加 |

- **位相 witness は新設しない**: Step 5c の `l4stage::phase_now()`（`l4_stage.hpp:328-339`）を読むだけ。
  `-1`（未 publish）は待たない、`0`（quiet）で動き、`1`（hot）は chunk 境界でやめる。
- **job 表は固定 32 枠 inline**（`:256`）。`IdleBook`（`:254`）は static で生きるが、門が閉じていれば触られない。
- **ロック順序**: `Book::mu -> IdleBook::mu`（`:281-283` の注記）。drive・encode・republish hook のいずれでも
  mutex をまたがないので、Step 5 の `flock -> reload_mutex() -> State::mu -> reclaim_mu()` に新しい辺を足していない。
- **量子化の向き**（`:187-195`）: `f32 / f16 / bf16 -> Q8_0`（`conv::quantize_q8_0`）。q8_0 等の「すでに答え」は
  そのまま、graded の IQ / K-quant 型は **pass-through として計上**（host に encoder が q8_0 しかないため、
  勝手に再量子化しない）、辞書外の型は名指しで拒否。`FNX_L6_QUANT_TARGET=delta` は `plan_bank()`（`:463`）で拒否する。
- **rename 前の検査値**: gather 込み read が返す `src_crc` と workspace を fold した `ws_crc`（`:1037-1038`）を
  突き合わせて、不一致は `refuse`（§5.3 の「rename 前の検査値」を、GGUF 側に格納 crc が無い 1 脚へ適用した形）。
- **着地 3 段**（`land_job()` `:704`）: `build_bank()`（`bank128.hpp:1691`）の `.new` → 検証 → `fsync` → rename、
  → 台帳は `.lock`(flock) + read-modify-write + 原子的 rename、→ `republish("l6idle")`（`:844-851`）で Step 5a の
  `reload_mutex()` を通す。bank は着いたのに台帳がそれを拒否した場合は orphan として数え、削除ではなく次の pass が
  拾い直す（Step 5c §11.3 の孤立ファイル扱いと同じ）。
- **page cache**: `POSIX_FADV_DONTNEED` はソース側だけ（6a の read 経由。計上は `:1017-1029`）。land 直後の
  SSD 側は落とさない。新規 pinned 0・mlock 増 0。

### 11.2 ノブと既定値（既定完全 OFF）

| knob | 既定 | 意味 |
| --- | --- | --- |
| `FNX_L6_IDLE_QUANT` | 未指定 = OFF | 量子化と結晶化そのもの。Step 5a の `FNX_L4_CATALOG`／`FNX_L4_CATALOG_RELOAD` と組む二重門（`l4_catalog.hpp:694-698`） |
| `FNX_L6_QUANT_CHUNK_MIB` | `16` | encode の chunk 境界。32 値ブロックの整数個で無い値は boot で拒否（`:595`） |
| `FNX_L6_QUANT_MAX_WAIT_MS` | `20000` | hot が続く待ち上限（5c `FNX_L5_STAGE_GATE_MAX_WAIT_MS`・6a `FNX_L6_DIRECT_GATE_MAX_WAIT_MS` と同じ数値と意味）。超えても **ジョブは捨てない**：workspace を保ったまま cooldown で本窓をやめ、次の quiet 窓で停止位置から続ける |
| `FNX_L6_QUANT_TARGET` | `mother` | `delta` は Step 4d の 3 タグ（Step 7 の受け口）なので 6b では拒否（`:463`） |

- 未指定 Run のコストは語の比較 1 回だけ。thread 0 本・job 枠 0・GGUF open 0・drive byte 0・`l6idle` という語 0 行
  （`say()` は冒頭で門を見る `:408`）。テスト `off_is_nothing` は印字 0 行・`.tmp` / `.new` 残 0・台帳 md5 不変を
  実文件で確認する。

### 11.3 1 行ログ契約（`say()` `:406-433`）

```
fnx: l6idle: <boot|quantize|skip|refuse>: ok=N <detail> in T ms: gen A -> B; totals jobs J (claimed C, landed L,
refused R, skipped S, abandoned A, parked P), rows Q quant / P pass / R refused, bytes IN MiB in -> OUT MiB out,
reads N bank M MiB, drains D src call(s) DB MiB, gated G (GM ms paused), republish RP[ -- <why>]
```

- totals 句の列は上の順で固定（`l6_idle_test` と mock の fixture が列位置を固定している）。
- キーが新しい（`l6idle:`）なので、Step 5a / 5b / 5c / 6a のログパーサは 1 フィールドも触れない。5b の
  `platter read ... in T ms` の位置契約も不変。`/v1/l2/status` のキー集合も 18 のまま。
- 結晶が台帳へ乗って世代が動いたことは Step 5 と同じ reload 行 `fnx: l4cat: l6idle: ...`（tag は `:846`）で読める。

### 11.4 Gate A（CPU 単体・sanitizer・変異）

- `l6_idle_test` 10 case 全 pass（`logs/tmp/s6b_gateA_cpp.txt`）:
  `off_is_nothing` / `quiet_crystallizes_one_bank` / `hot_pauses_and_continues` / `graded_type_passes_through` /
  `delta_target_is_refused` / `nan_parks_and_moves_on` / `write_refused_keeps_ledger` /
  `answered_banks_cost_a_skip` / `threads_read_while_crystallizing` / `knobs_and_targets_are_pinned`。
- C++ 全テスト 49 本: pass 48 / fail 1（`card_check_test` のみ GPU 要りの既知 fail）・`build_diag_total=0`。
- ASan + UBSan: build rc 0・診断 0 行・実行 rc 0・**error 0 行**、10 case 全 pass（`logs/tmp/s6b_gateA_asan2.txt`）。
- TSan: 並列 case 8 本（`threads_read_while_crystallizing` / `quiet_crystallizes_one_bank` /
  `hot_pauses_and_continues` / `nan_parks_and_moves_on` / `answered_banks_cost_a_skip` /
  `write_refused_keeps_ledger` / `off_is_nothing` / `knobs_and_targets_are_pinned`）で **warning 0 行**
  （`logs/tmp/s6b_gateA_tsan2.txt`）。
- 変異 **15 種で 13 caught**（`logs/tmp/s6b_gateA_mutate.txt`・`logs/tmp/s6b_gateA_mutate2.txt`）:
  ゲート常時 hot（`m6b_gate_never`）・hot 判定の解放除去（`m6b_gate_no_release`）・待ち上限を 0 にする
  （`m6b_gate_ceiling_zero`）・NaN 検査 off（`m6b_nan_off`）・5 拒否の park 除去（`m6b_park_never`）・
  `delta` を受け入れる（`m6b_delta_ok`）・encode を止める（`m6b_no_encode`）・all-in skip 判定 off
  （`m6b_skip_allin_off`）・republish を外す（`m6b_republish_off`）・台帳 append を外す（`m6b_ledger_off`）・
  pass-through を外す（`m6b_passthru_off`）・`drains` の畳み込みを 0 にする（`m6b_drain_fold_off`）・
  台帳へ書く crc を 0 にする（`m6b_seal_zero`）。
- **caught=0 が 2 種あるのは正直に載せる**（いずれも「判定が消えても CPU case が同じ答えを返す」型）:
  - `m6b_ws_fold_off`（`:1038` の `ws_crc != src_crc` を外す）: 10 case は gather の最中にバイトを化けさせる
    fault injector を持たないので、guard を外しても結果が変わらない。guard が読む `src_crc` 側を叩く変異
    （`m6b_no_encode` / `m6b_seal_zero`）は FAIL に転じており、rename 前に検査値を見る契約自体は Step 5b の
    `StageGroup` 検証（`l5_stage_test` 17 case）が押さえている。
  - `m6b_cooldown_off`（`:959` の `cand.cool_ms > now` を外す）: cooldown は「次の quiet 窓でいつ再試すか」の
    **時刻**制御で、CPU case は時刻を assert していない（cursor 前進と park で同じ bank を取り返さないことは
    別の case が保証している）。待ちの向きは `m6b_gate_ceiling_zero` が FAIL で押さえている。
- docs: `tools/check --only docs` 7 pass・`tools/check_links.py --anchors` 切れ 0
  （`logs/tmp/s6b_docs_check.txt`・`logs/tmp/s6b_links.txt`）。Python: 10 suites / 320 tests / fail 0
  （`logs/tmp/s6b_py_all.log`）。
- 実機 Gate C で検証ツール `bank_split` の座席比較に欠けを見つけたため（§11.8）、`bank_split_test` へ絶対行の
  回帰 case を 2 つ足して Gate A をまるごと再走した。再走値は §11.8 の 7 項（`logs/tmp/s6bl_gateA_cpp.txt` /
  `logs/tmp/s6bl_gateA_asan.txt` / `logs/tmp/s6bl_gateA_tsan.txt` / `logs/tmp/s6bl_gateA_py.txt`）。

### 11.5 Gate B（`build_sm75` 増分・`cuobjdump`）

`logs/tmp/s6b_gateB.txt`:

- `ninja` 増分 rc 0・`error:` 0 行。新規ヘッダの追加で 471 ターゲットが再構成され、ビルドログには既存ファイルの
  警告 33 行（`core/layer.cpp` 5・`program/generate.cpp` 8・parity kernel 系など）が残ったが、**6b が触った
  4 ファイル由来の警告は 0 行**（`logs/tmp/s6b_warn.txt` を `l6_idle.hpp` / `l6_direct.hpp` / `l4_catalog.hpp` /
  `tools/sfnx.cpp` で `grep -c` して 0）。同一ツリーの no-op 再ビルドは **警告 0 行**（`logs/tmp/s6b_gateB2.txt`）。
- `cuobjdump --dump-resource-usage -arch sm_75` = 7,533 行・844,076 B、基準 `logs/tmp/s3i_res.txt` と
  **差分 0 行**・シンボル表 3,542 件で追加 0 / 変更 0 / 消滅 0。
- ELF: `sm_75 34 / sm_120 35 / sm_120a 1`（不変）。新規カーネル 0（6b も CPU 側だけ）。
- 新ビルド `build_sm75/src/split/strata-split-2` = **`9107d9242b862859f0f20a67c93019dd`**。
  出荷 `engine/strata-split-2-sm75` = `443db65350dbde071a851c9350f419be` のまま（差し替えていない）。
- `bank_split.hpp` を直したあとも `build_sm75` を再走して同じ答えであることを確認した（`logs/tmp/s6bl_gateB.txt`:
  `cuobjdump --dump-resource-usage -arch sm_75` 差分 0 行・3,542 シンボル不変・ELF `sm_75 34 / sm_120 35 /
  sm_120a 1`・stage md5 `9107d9242b862859f0f20a67c93019dd` のまま）。`bank_split.hpp` を include するのは
  `tools/bank_split_main.cpp` と 3 テストだけで、engine の実行系には入らない。

### 11.6 ランナー同期（`--step6b` / `--step6b-only`）と mock

- `logs/tmp/gatec_step1/run_gatec_step1.sh`
  - Run 17a / 17b を `:6032-6232` に追加（`s6b_assets` → `s6b_ledger_knobs` → `s6b_ledger_verify` →
    34. Run 17a → 35. Run 17b → `s6b_restore`）。`--step6b-only` は
    `0. 前提 → 1b → 17 → 1. 8010 → s6b_assets → Run 17a → Run 17b → 終端処理` だけ回す（`--step6b` は
    Run 1〜17b のフル累積のまま）。
  - 台帳は Run 10 / 13 / 16 と同じ `l4a_clean.manifest` の Run ローカルコピー `s6b_idle.manifest`。結晶は nvme
    tier へ降り、Run 末の `s6b_restore` で `l6idle-*` 接頭辞の生成物だけ消して boot 前枚数へ戻す（既存環境を汚さない）。
  - Run 17a: `FNX_L6_IDLE_QUANT` 未設定 → `fnx: l6idle:` 印字 0 行・`l6idle-*.bank128` 増 0・Run 台帳 md5 不変・
    thread は engine 標準の並び（結晶化ワーカー新設 0）。
  - Run 17b: 同一 env に `FNX_L6_IDLE_QUANT=1`（chunk 16 MiB / ゲート上限 20,000 ms / target `mother` /
    結晶化待ち 240 s）を足す。boot 行で tables・target・chunk・ceiling を読み、`fnx: l6idle: quantize: ok=1` を
    待って、`fnx: l4cat: l6idle:` の reload 行で answer 行数を読み、増えた `.bank128` / `.idx` が全部 `l6idle-*`
    の結晶で `.tmp` 残 0 であることを確認し、結晶後の台帳を `bank_split verify` で読み戻し、GGUF 原本の
    inode / mtime_ns / size 不変と `banks_active`・VmSwap・thread 本数を見る。
  - `STAGE_MD5` を 6b ビルド `9107d9242b862859f0f20a67c93019dd` へ同期（`SHIP_MD5` は
    `443db65350dbde071a851c9350f419be` のまま / stage symlink は常に最新ビルドなので 4a〜6a 側の期待値も同値へ更新、
    `:425-439`）。
  - `s6a_read_verdict` の PASS 文言は **表示引数が 1 個不足**していた（`%s` 9 個に引数 8 個）ので `"$rb"` を
    6 番目へ入れて直した（`run_gatec_step1.sh:2749-2750`）。判定の向きは元のまま。
  - `CUDA_VISIBLE_DEVICES=""` の dry-run（`logs/tmp/s6b_dryrun2.txt`）:

    | mode | 結果 |
    | --- | --- |
    | `--step4a` / `--step4b` / `--step4c` / `--step5b-only` / `--step5c-only` / `--step6a-only` / `--step6b-only` | PASS 20 / WARN 0 / FAIL 0 |
    | `--step4d` / `--step5a` / `--step5b` / `--step5c` / `--step6a` / `--step6b` | PASS 28 / WARN 0 / FAIL 0 |

- `logs/tmp/gatec_step1/mock/mock_check.sh`: rc 0・実呼び 139 関数・判定向き 497 件すべて一致・`set -u` 未定義 0 件
  （`logs/tmp/s6b_mock_run3.txt`）。Step 6b で足したのは
  (1) `say()` の 1 行を写しで食わせて totals 句の列位置を固定する検査、
  (2) 6 つの判定関数（off / boot / quantize / drain / files / restore）の向き、
  (3) 結晶枚数カウントが `l6idle-*` 接頭辞だけを見る検査、
  (4) ランナー本体の静的 5 検査（`s6b_boot_env_s6bon_full` / `s6b_boot_env_s6boff_closed` /
  `s6b_run17_selfcontained` / `s6b_knob_defaults_match_engine` / `s6b_boot_preflight`）。
  5 検査は 5 種の変異でそれぞれ FAIL へ転じ、fixture 側の regex を修正前の旧形（コロン要求）へ戻す 3 種も
  実印字ログで FAIL になる = **8/8 caught**（`logs/tmp/s6b_mock_mutation_out.txt`）。
  - 実機の `s6b_ledger_after` rc=6 を受けて検査を 3 つ足し直した（§11.8 の 5 項）。足したあとは判定向き
    **509 件**すべて一致・rc 0・実呼び 139 関数・`set -u` 未定義 0 件（`logs/tmp/s6bl_mock_run7.txt`）。
- 実機確認は **実行済み**（`--step6b-only` / `run/20261225-102528`、`PASS 44 / WARN 3 / FAIL 1`・`Xid 0`・
  8010 復旧）。FAIL 1 件（`s6b_ledger_after` rc=6）の一次原因と根治、表示ずれ 2 点の切り分けは §11.8:

  ```bash
  bash logs/tmp/gatec_step1/run_gatec_step1.sh --step6b-only
  ```

### 11.7 OFF 時に 1 バイトも変わらない根拠

- `idle_armed()`（`l6_idle.hpp:92`）は `FNX_L6_IDLE_QUANT` の語と `l4cat::armed()` を 1 回読むだけ（`static` 済み）。
- `sfnx.cpp` の結線は 2 箇所（`:1356` の tick と `:1688` の boot）で、どちらも門の内侧で呼ぶ。結晶の republish は
  6a と同じ 1 本の関数ポインタ（`l6_direct.hpp:1213-1218`）なので、門を 2 つ開いても hook は同じ 1 本。
- 門が閉じていれば `pump()` も `boot_report()` も最初のテストで戻る。job 枠 0・GGUF ヘッダ 0・
  `build_tables()` 呼び 0・drive byte 0 で、`l6idle` という語はログに出ない。
- `l4_catalog.hpp:702` に足した門は未指定時 static `false`。`/v1/l2/status` のキー集合、Step 5a / 5b / 5c / 6a の
  1 行ログの列位置は 6b で 1 つも変えていない。

### 11.8 Step 6b 実機 Gate C（`--step6b-only` / `run/20261225-102528`）と `s6b_ledger_after` rc=6

結論を先に書くと、**結晶化・台帳更新・無停止の世代切替は実機で通っている**。FAIL 1 件は検証ツール
`bank_split`（host tool）が行番号の座標系を違えていた誤検出で、engine の実行系は無罪だった。

実機 Run: **PASS 44 / WARN 3 / FAIL 1**（`logs/tmp/gatec_step1/run/20261225-102528`、`Xid` 0 件
（`run/20261225-102528/xid.txt`）・8010 は `prod_restore.log` のとおり復旧・出荷 MD5 不変）。FAIL は
`s6b_ledger_after`（rc=6）だけ。**WARN 3 件の名前は確定できない**（`logs/tmp/gatec_step1/summary.txt` は
regenerable で、この Run の後に走らせた dry-run が上書きしている。run dir へ per-check の 1 行を残していない）
= 要確認。

1. **結晶化が実機で進んでいた証拠（`run/20261225-102528/s6bon/strata-tp.log` の原文）**

   - boot: `fnx: l6idle: boot: ok=1 tables 1 of 1 GGUF asset(s): 378 virtual bank(s), 512 of 24576 row(s)
     already inside a bank, target mother, chunk 16 MiB, gate ceiling 20000 ms in 33 ms: gen 0 -> 0`
   - 停止時点の最後の 1 行: `... crystallized bank 4 of ${ZB128_NVME}/Qwen3.8-Flash-Next-GSQ-RCO-abliterated-IQ3_S-00001-of-00002.gguf:
     126 MiB read / 126 MiB of rows / 61 row(s) -> l6idle-4.bank128; rows 244+61 in 1837 ms: gen 4 -> 5; totals
     jobs 5 (claimed 5, landed 5, refused 0, skipped 0, abandoned 0, parked 0), rows 0 quant / 305 pass / 0
     refused, bytes 632 MiB in -> 632 MiB out, reads 5 bank 632 MiB, drains 915 src call(s) 632 MiB, gated 0
     (0 ms paused), republish 5`
   - reload: `fnx: l4cat: l6idle: ok=1 gen 4 -> 5 in 3 ms: 1 ledger(s) and 17 asset(s) read, 817 of 24576 row(s)
     answer from a cut bank (817 at their recorded size), 1 original(s) carry the rest`
   - `gated 0 (0 ms paused)` = この Run は常に quiet 窓で回った（hot 窓での中断は実機で見ていない）。
   - **`rows 0 quant / 305 pass` は正直に置いておく**: 源が母艦 GGUF（GSQ 層別）そのものなので、この Run の結晶は
     gather + pack + seal + 台帳 + republish が仕事で、量子化の**演算は pass-through**（`l4_stage` 側の 128 MiB 読み
     ・CRC・fsync・rename・世代切替までが実機で通った）。演算側は CPU 単体の `graded_type_passes_through` と
     encode 系 case がみる（§11.4）。
   - `s6b_restore` は PASS（`l6idle-*` 接頭辞の生成物だけを消して boot 前枚数へ復元）。

2. **`s6b_ledger_after` rc=6 の原文と発生元（一次）**

   - `run/20261225-102528/s6b_ledger_after.log`（1 行）:
     `fnx bank_split: the ledger does not answer: gatec-l47 seats row 0 in two banks at once: one expert, two seats, and a lease that cannot say which one it filled`
     rc=6 を返したのは `engine/src/split/tools/bank_split_main.cpp:286`。
   - 読み手は `engine/src/split/src/bank_split.hpp::verify_ledger()`。修正前は棚（shelf）へ **`.idx` の `row_id` を
     そのまま**積んでいた（重複検査は `bank_split.hpp:708-711`）。契約は
     `絶対行 = 台帳 line の row_base + .idx の row_id`（`engine/src/split/src/tier_catalog.hpp:271-277`、engine 側の
     読み手は `engine/src/split/src/l4_catalog.hpp:20`・`:470`・`:505` で絶対行）。
   - 実測値（`logs/tmp/gatec_step1/l4/*.idx` と `run/20261225-102528/s6b_idle.manifest`）:
     - cut 11 枚の `.idx` は plan 内の刻みで、`gatec-l47-0000` = 0..49、…、`gatec-l47-0010` = 500..511。11 行の
       `row_base` はすべて **24064** → 絶対行 24064..24575。boot 前の preflight verify は同じ CLI で
       `the anchors answer 512 absolute rows over 11 bank line(s), from row 24064 to row 24575`（PASS）。
     - 結晶 5 枚の台帳 line は `row_base` 欄が**無し**（= 0）で、`.idx` は自分の 0 から番号を書く。engine は 5 枚を
       別々の行として立てており、その合計が reload 行の `817`（= 512 + 61 × 5）に出ている
       （= engine は絶対行で解決していることの一次証拠）。
     - raw 比較では cut の 0..49 と結晶の 0..60 が重なるので「row 0 を 2 枚が占める」= **検証ツールの誤検出**。
       同じ台帳を engine が読んで 817 行が答えているので、実行的な欠陥ではない。
   - 同じツールの `anchors` 報告（`engine/src/split/tools/bank_split_main.cpp:385`）は最初から絶対行で、1 本の
     ツールのなかで 2 つの読み手が違う座標系を使っていた。

3. **C++ 修正（1 箇所・host tool のみ）**

   - `engine/src/split/src/bank_split.hpp:700-703` で `const long long anchor = a.row_base + idx.rows[r].row_id;`
     を棚へ積むよう直した。delta meta 行の skip 判定（`:693-699`）は `.idx` 側の raw 値のまま（差分バンクの basis 行は
     model の行ではなく、engine も棚で別扱いしているため・`l4_catalog.hpp:420-423`）。
   - 回帰 case を `engine/src/split/tools/bank_split_test.cpp` の mix ブロックに 2 つ追加: (c) `row_base` の違う
     別 leaf 2 枚は PASS、(d) 同じ絶対行を指す 2 枚は FAIL（`seats row`）。
   - 変異（`row_base` を外す）で `pool-full-7b seats row 0 in two banks at once` = 実機と同一の文が出ることを
     確認して復元（caught）。
   - **`build_sm75` の stage binary は不変**（`9107d9242b862859f0f20a67c93019dd`・§11.5 の再走）。ランナーの
     `STAGE_MD5`（`run_gatec_step1.sh:425-439`）はそのままでよい。
   - 検証 CLI だけ再ビルド: `logs/tmp/gatec_step1/bank_split` = `04a2377abe559c2d0dd8042c4da70ca9` →
     **`bae5921f52bc1ec0ac1996f27fcdd5a1`**（修正前は `logs/tmp/gatec_step1/bank_split.bak_pres6ledgefix` に保存）。
     既存資産 `logs/tmp/gatec_step1/plans/l4a/l4a_anchored.manifest` / `l4a_clean.manifest` の verify は修正前と
     同じ答え（11 枚・512 絶対行・24064..24575）で、すでに通っていた検査は壊れていない。
   - 正直メモ: 修正後 CLI を `run/20261225-102528` の結晶後台帳そのものへ当ててはいない（Run 末の `s6b_restore`
     が `l6idle-*` を消したあと）。同じ形は mock の fixture（下の 5 項）で押さえ、実機では次回の再 Run で
     `s6b_ledger_after` として通る。

4. **ランナー側の 2 点（`logs/tmp/gatec_step1/run_gatec_step1.sh`）**

   - **boot 行の「ヘッダ読解拒否 1 個」**: `s6b_boot_verdict`（`:2911-2926`）が「`tables N of M GGUF asset(s)`」の
     **M**（= walk した GGUF 資産の総数。engine の印字は `engine/src/split/src/l6_idle.hpp:927` で
     `built` / `built + refused`）を拒否件数として渡していた。1 資産から 1 表が解けた clean な `tables 1 of 1`
     で「拒否 1 個」になる。Run 側は `N` と `M` を分けて読み、拒否は **M − N**（`:6140-6144`）。判定関数は
     `OK TABLES ASSETS REFUSED BANKS MS TGT CHUNK CEIL` の 9 引数へ増やし、PASS 条件に「拒否 0 件」と
     「資産数 ≥ 表数」の実照合を入れた。
   - **2 枚 / 3 枚のズレと rc=6 の手伝い**: quantize totals・実文件枚数・台帳 md5・`bank_split verify` を engine の
     起動中に読んでいた。idle tick は起動中も 1 枚ずつ進めるので、別々の瞬間の値を突き合わせて
     「quantize 判定 2 枚（`gen 1 -> 2`）／実文件 3 枚／verify は書き換わり途中の 1 枚」になっていた。
     **`stop_run`（`:6176`）のあと・`l6idle-*` 削除（`:6225`）の前**の静止スナップショットへ移した
     （quantize 判定 `:6192`・枚数と台帳 md5 `:6201-6204`・verify `:6206-6210`）。greedy の答え・
     `/v1/l2/status`・`banks_active`・VmSwap は engine でしか採れないので起動中に残したままだ。

5. **mock 追加（`logs/tmp/gatec_step1/mock/mock_check.sh`）**

   - `s6b_static_snapshot`: quantize 判定・実文件枚数・台帳 md5・verify が `stop_run` より後かつ `l6idle-*` 削除より
     前であることを行順で固定（動いている最中に読む形を static で FAIL にする）。
   - `s6b_static_boot_parse`: Run 側が `tables N` と `of M` を別の sed で読み、拒否件数を **M − N** で決めること、
     `s6b_boot_verdict` の 4 番目引数へその値を渡していることを静的に確認。
   - boot の fixture 3 種（`tables 1 of 1` で拒否 0 件 → PASS／拒否 1 件 → FAIL／資産数 < 表数 → FAIL）と、
     **実機の boot 行を 1 行そのまま**食わせて「`GGUF 資産 1 件`・`読解拒否 0 件`」になることの検査
     （`378 virtual bank(s) ... in 33 ms` の写し）。
   - `s6bl_ledger_fixture` / `s6bl_ledger_anchors_apart` / `s6bl_ledger_anchors_collide`: 実 asset
     `logs/tmp/gatec_step1/l4/gatec-l47-0000.bank128(+.idx)` を別 leaf 2 枚へコピーし、`row_base` を離した台帳
     （24064 / 0）は PASS（`the anchors answer 100 absolute rows over 2 bank line(s), from row 0 to row 24113`）、
     同じ絶対行へ置いた台帳は FAIL（`seats row 24064 in two banks at once`）。

6. **変異 8 種 8 caught**（`logs/tmp/s6bl_mock_mutation.sh`）

   | 変異 | 落ちた検査 |
   | --- | --- |
   | `rec s6b_new_files` を `stop_run` より前へ | `s6b_static_snapshot` |
   | 結晶後の `bank_split verify` を消す | `s6b_static_snapshot` |
   | verify より前に `l6idle-*` を消す | `s6b_static_snapshot` |
   | 拒否件数を `M - N` でなく M そのものにする | `s6b_static_boot_parse` |
   | 判定関数へ 4 番目に拒否でなく資産総数を渡す | `s6b_static_boot_parse` |
   | `s6b_boot_verdict` の「拒否 0 件」照合を外す | fixture `s6b_boot_asset_refused` が PASS 化（mock FAIL） |
   | `bank_split` を修正前バイナリへ差し替える | `s6bl_ledger_anchors_apart` が FAIL（mock rc=1） |
   | `bank_split.hpp` を修正前へ戻して `bank_split_test` を再ビルド | `bank_split_test: FAILED (1 failures)` |

   （CLI とヘッダは復元済み: md5 `bae5921f52bc1ec0ac1996f27fcdd5a1` / `ff8e80b3f77a5b85fef51e7dbf3ca1b4`）

7. **Gate A / Gate B 再走（`bank_split.hpp` 修正後・GPU 非接触）**

   - C++ 全テスト 49 本: pass 48 / fail 1（`card_check_test` のみ GPU 要りの既知 fail）・`build_diag_total=0`
     （`logs/tmp/s6bl_gateA_cpp.txt`）。`bank_split_test: ok (0 failures)` / `l6_idle_test` 10 case /
     `l6_direct_test` 14 case / `l5_stage_test` 17 case。
   - ASan + UBSan: `bank_split_test` と `l6_idle_test` で **error 0 行**・実行 rc 0（`logs/tmp/s6bl_gateA_asan.txt`）。
   - TSan: **warning 0 行**・実行 rc 0（`logs/tmp/s6bl_gateA_tsan.txt`）。
   - Python: 10 suites / 320 tests / fail 0（`logs/tmp/s6bl_gateA_py.txt`）。`tools/check --only docs` 7 pass・
     `tools/check_links.py --anchors` 152 ページで切れ 0（`logs/tmp/s6bl_docs_check.txt`・
     `logs/tmp/s6bl_links.txt`）。
   - Gate B（`logs/tmp/s6bl_gateB.txt`）: `ninja` 増分 rc 0・警告 0 行・`error:` 0 行、`cuobjdump` は 7,533 行で
     基準 `logs/tmp/s3i_res.txt` と **差分 0 行**・3,542 シンボルで追加 0 / 変更 0 / 消滅 0。
   - dry-run 13 モード（`CUDA_VISIBLE_DEVICES=""`・`logs/tmp/s6bl_dryrun.txt`）: 全 rc 0・WARN 0 / FAIL 0
     （`--step4a` / `4b` / `4c` / `5b-only` / `5c-only` / `6a-only` / `6b-only` = PASS 20、`--step4d` / `5a` /
     `5b` / `5c` / `6a` / `6b` = PASS 28）。

8. **実機での再確認**

   ```bash
   bash logs/tmp/gatec_step1/run_gatec_step1.sh --step6b-only
   ```

   → 再確認は **`run/20261225-115415`** で完了し、`s6b_ledger_after` は PASS（**PASS 47 / WARN 1 / FAIL 0**）。
   一次実測は §11.9。

### 11.9 Step 6b 実機 Gate C 確定（`--step6b-only` / `run/20261225-115415`）

**`PASS 47 / WARN 1 / FAIL 0`**（`logs/tmp/gatec_step1/run/20261225-115415`）。§11.8 の `s6b_ledger_after`
rc=6 は消え、6b の実行系（gather → pack → seal → 台帳 → 無停止の世代切替 → 答の同一性 → 資産復元）が
そのまま実機で通った。`STAGE_MD5=9107d9242b862859f0f20a67c93019dd`、検証 CLI `bank_split` の md5 は
`bae5921f52bc1ec0ac1996f27fcdd5a1`（`logs/tmp/gatec_step1/bank_split`）。

| 検査 | 実測（原文） | 一次資料 |
| --- | --- | --- |
| `s6b_boot_table` | `fnx: l6idle: boot: ok=1 tables 1 of 1 GGUF asset(s): 378 virtual bank(s), 512 of 24576 row(s) already inside a bank, target mother, chunk 16 MiB, gate ceiling 20000 ms in 32 ms: gen 0 -> 0` → 読解拒否 **0 件**（M − N = 1 − 1） | `run/20261225-115415/s6bon/strata-tp.log` |
| `s6b_quantize_ok` | 最後の 1 行 = `... crystallized bank 2 of ${ZB128_NVME}/Qwen3.8-Flash-Next-GSQ-RCO-abliterated-IQ3_S-00001-of-00002.gguf: 126 MiB read / 126 MiB of rows / 61 row(s) -> l6idle-2.bank128; rows 122+61 in 1536 ms: gen 2 -> 3; totals jobs 3 (claimed 3, landed 3, refused 0, skipped 0, abandoned 0, parked 0), rows 0 quant / 183 pass / 0 refused, bytes 379 MiB in -> 379 MiB out, reads 3 bank 379 MiB, drains 549 src call(s) 379 MiB, gated 0 (0 ms paused), republish 3` → **3 枚 / 183 行 / 379 MiB / `gen 2 -> 3`** | 同上 |
| `s6b_rows_answer`（reload） | `fnx: l4cat: l6idle: ok=1 gen 2 -> 3 in 2 ms: 1 ledger(s) and 15 asset(s) read, 695 of 24576 row(s) answer from a cut bank (695 at their recorded size), 1 original(s) carry the rest` | 同上 |
| `s6b_new_files` | `.bank128` / `.idx` の増加枚数が結晶 3 枚と一致（§11.8 の 2 枚 vs 3 枚のタイミング差は解消） | `run_gatec_step1.sh` の `s6b_files_verdict` 呼び |
| `s6b_ledger_after` | `fnx bank_split: the anchors answer 695 absolute rows over 14 bank line(s), from row 0 to row 24575`（cut 11 行 + 結晶 3 行 = 14 行 / 絶対行で重複 0） | `run/20261225-115415/s6b_ledger_after.log` |
| `s6b_same_answers` | 結晶前後の greedy 答えが同一 SHA-256 `2ab9cf0f8055a4f2f770d8c729a99fed4f6fde57b8a013118ac6ec37f3be27f4`（171 token / 73.9 tok/s / `FINISH=stop`）で 1 バイトも違わない | `det_s6bprobe.stats` と `det_s6bafter.stats` |
| `s6b_drain_src` | `drains 549 src call(s) 379 MiB`（16 MiB 刻み / 3 枚ぶんの advise 数と一致） | 同上の 1 行 |
| `s6b_status_keys` | `/v1/l2/status` 18 キー不変（ON 側でも追加キー 0） | `l2status_s6boff.json` / `l2status_s6bon.json` |
| `banks_active` | 51 / 51（結晶化のあいだも card の 128 MiB 席を降ろしていない） | `l2status_s6bon.json` |
| `s6b_restore` | `l6idle-*` 接頭辞の Run 生成物だけを消して boot 前枚数へ復元 | `run_gatec_step1.sh` の結尾 |
| Xid / 8010 | `Xid` 0 件（`xid.txt` は 0 バイト）・8010 は `prod_restore.log` のとおり復旧・出荷 MD5 `443db65350dbde071a851c9350f419be` 不変 | `run/20261225-115415/` |

正直に置いておく 2 点。

- **WARN 1 件の名前は run dir に残っていない**。ランナーの per-check 1 行は `logs/tmp/gatec_step1/summary.txt`
  （regenerable）にしか出ず、この Run の後に走らせた dry-run が上書きしている（§11.8 と同じ制約）= 要確認。
- `gated 0 (0 ms paused)` = この Run も常に quiet 窓で回った。**hot 窓での安全中断・再開は実機ではまだ見ていない**
  （CPU 単体の `hot_pauses_and_continues` がみる / §11.4）。

## 12. Step 6c 実装確定（最小 L1/L2/L3・16 GB 級枠の模擬・6a & 6b 同時稼働）

§7.3 の 6c を実装し、Gate A / Gate B / ランナー同期（`--step6c` / `--step6c-only`）まで完了した。
**実機 Gate C も `--step6c-only` / `run/20261225-190630` で完走し `PASS 57 / WARN 1 / FAIL 0`**（確定値は §12.9）。

### 12.1 実装ファイルと結線位置

| 場所 | 仕事 |
| --- | --- |
| `engine/src/split/src/memlock.hpp:88-105` | `mlock_cap_bytes()`（`FNX_MLOCK_MAX_GIB` を byte へ。未指定・0・junk は 0 = 上限なし） |
| `engine/src/split/src/memlock.hpp:147-148` | `read_lock_env()` の末尾で `if (cap != 0 && e.limit > cap) e.limit = cap;`（上から抑えるだけ） |
| `engine/src/split/src/memlock.hpp:184`・`:211` | `lock_parts(..., bool read_in = true)`。`read_in` が 0 のときだけ locked prefix の先を touch しない |
| `engine/src/split/src/memlock.hpp:243-244`・`:258` | `lock_line(..., tail_override)`。standing sentence（読み込みを約束する文）を差し替えられる口 |
| `engine/src/split/src/model.cpp:247-256` | `table_prefault()` = `env_int("FNX_TABLE_PREFAULT", 1)`（既定 1 = 従来どおり） |
| `engine/src/split/src/model.cpp:258-262` | `kDemandPagingTail`（`FNX_TABLE_PREFAULT=0` のときだけ 1 行の末尾が「demand paging へ残した」に変わる） |
| `engine/src/split/src/model.cpp:272-273`・`:293`・`:298` | `lock_tables(..., bool read_in)` → `lock_parts(..., read_in)` → `lock_line(..., read_in ? "" : kDemandPagingTail)` |
| `engine/src/split/src/model.cpp:2033-2035`・`:2915` | 呼び出し 2 处（PLE + `tok_embd` / 語彙表）が `table_prefault()` を渡す |
| `engine/src/split/src/l6_idle.hpp:138-149` | `out_drain_on()` = `l4cat::word_on(std::getenv("FNX_L6_IDLE_DRAIN_OUT"))`（static 1 回・既定 off） |
| `engine/src/split/src/l6_idle.hpp:174-175` | `out_drain_calls` / `out_drain_bytes` の 2 個の atomic |
| `engine/src/split/src/l6_idle.hpp:428-434` | `out_drain_text()`。**calls 0 なら空文字**を返す（1 行の形が変わらない） |
| `engine/src/split/src/l6_idle.hpp:444`・`:461` | `say()` のフォーマット末尾 `republish %d%s%s%s`（`out drain` 節は `-- <why>` の直前） |
| `engine/src/split/src/l6_idle.hpp:738-752`・`:907` | `drain_landed()`（land した `.bank128` と `.idx` を `posix_fadvise(POSIX_FADV_DONTNEED)`）→ `land_job()` の成功経路 1 处 |
| `engine/src/split/tools/memlock_test.cpp:219`・`:328`・`:432-433` | `test_prefault()`（制御窓で「読まない」ことを測る）と `test_mlock_cap()` |
| `engine/src/split/tools/l6_idle_test.cpp:1420`・`:1539` | `drained_bank_still_answers`（drain 後も答えが同じ・`out drain 2 call(s) ` を期待） |
| `logs/tmp/gatec_step1/run_gatec_step1.sh:3148-3169` | Run 18 の枠ノブ（`GATEC_S6C_*` で上書き可） |
| `logs/tmp/gatec_step1/run_gatec_step1.sh:3171-3456` | 観測ヘルパ 13 本（`s6c_scope_dir` / `s6c_cg_facts` / `s6c_cg_stat` / 判定 9 本 / `s6c_ask` / `s6c_minbudget_facts`） |
| `logs/tmp/gatec_step1/run_gatec_step1.sh:6599`・`:6676` | Run 18a（既定 OFF 基準）/ Run 18b（16 GiB 枠 + 6a & 6b 同時 ON） |

### 12.2 ノブと既定値

エンジン側（**すべて既定 OFF / 未指定時は従来どおりの挙動**）:

| ノブ | 既定 | ON にすると |
| --- | --- | --- |
| `FNX_TABLE_PREFAULT` | `1`（従来どおり） | `0` で locked prefix より先を起動時に touch しない。1 行の末尾が `Its rows are left to demand paging (FNX_TABLE_PREFAULT=0): ...` になる |
| `FNX_MLOCK_MAX_GIB` | 未指定（上限なし） | `N` で lock 会計を `N * 1073741824` byte に clamp。`0` / junk は従来どおり |
| `FNX_L6_IDLE_DRAIN_OUT` | 未指定（off） | land 直後の `.bank128` と `.idx`（fsync 済みの clean page）を `DONTNEED` で枠へ返す。1 行へ `, out drain N call(s) M MiB` が増える |

ランナー側（Run 18 の既定値・`GATEC_S6C_*` で上書き）: `MEM_MAX_GIB=16` / `MEM_SWAP_MAX_GIB=16` /
`MLOCK_MAX_GIB=2` / `PREFAULT=0` / `VRAM_RESERVE=16` / `MIN_RAM_ALLOW=-64` / `ZERO_BOOT=1` /
`L3CAP_MIB=2048` / `MLOCK_CREDIT=0` / `RAM_MARGIN=1` / `CACHE_MIB=512` / `OUT_DRAIN=1` / `L3_MIB=256`
（= 128 MiB 席 2 枚ぶん）/ `ROUNDS=3` / `LONG_TOKENS=320` / `SWAP_WARN_MIB=4096` / `IDLE_WAIT_S=30` /
`SLICE_MIB=16`。

`MIN_RAM_ALLOW=-64` が必要なのは一次計算で、`out/run_strata_tp.sh:905` の guard は
`allow = cap - (MemTotal - MemAvailable)` を `MIN_RAM_ALLOW_GIB` と比べ、割っていれば rc=62 で止める
（`:911-913`）。実測 MemTotal 64,504,928 kB / MemAvailable 17,234,012 kB なので cap 16 GiB では
allow ≈ −29 GiB。既存の稼働 8010 を止めてから枠に入る Run 18 では、この guard の床を下げる以外的に
（8010 に触れないまま）枠を作れない。

`VRAM_RESERVE` は 1 度 4 に下げて失敗した実測がある（`run/20261225-143747`）。予約を 4 GiB にすると L1
エキスパートが 17 GiB/枚 超まで膨らみ、boot の末尾で `sfnx: failed: mtp card 0: cudaMalloc: out of memory`
になった。予約は「下げるほど expert 枠が膨らむ」方向的な逆指定なので、既定は本番基準
（`strata_tp.prod.conf` の `VRAM_RESERVE = 9.2`）以上に戻し、L1 を絞る仕事は `FNX_ZERO_BOOT=1` と
`FNX_L3_CAP_MIB=2048` 側へ逃がした。誤指定は boot 前に止めるため `s6c_reserve_floor_verdict`
（`logs/tmp/gatec_step1/run_gatec_step1.sh`）を入れ、mock の `s6c_reserve_floor_static` と
変異 `m6cm_reserve_reversed_4` が再発を止める。

### 12.3 cgroup v2 で 16 GB 級を模擬できるか（GPU・8010 非接触の一次確認）

- **ランチャーはすでに cgroup v2 scope を作っている**: `out/run_strata_tp.sh:1077-1090` の
  `cg_probe()` と `BASE_CG=(systemd-run --user --scope --property="MemoryMax=${MEM_CAP_GIB}G"
  --property="MemorySwapMax=${SWAPMAX_PROP}" --property="CPUQuota=...%")`。conf より env が勝つのは
  `out/run_strata_tp.sh:331`（`STRATA_TP_<key>` 指定済みなら conf の同名行を見送る）。
- **稼働中 8010 の枠実測**（engine pid 1063924 の `/proc/<pid>/cgroup` =
  `/user.slice/user-1000.slice/user@1000.service/app.slice/run-p1063912-i26267804.scope`）:
  `memory.max` 60,129,542,144（= 56 GiB）・`memory.current` 47,983,824,896・`memory.peak` 52,509,069,312・
  `memory.swap.max` 8,589,934,592（= 8 GiB）・`memory.swap.current` 8,589,783,040（**swap 枠は使い切り**）・
  `memory.events` の `oom_kill 0` / `max 0`・`memory.stat` は anon 5.8 GiB / file 38.6 GiB / **shmem 20.9 GiB**。
  = 56 GiB 枠の中で page cache と swap を回して生きている実物。shmem 20.9 GiB が枠の中に入っているのは
  §3.1 の内訳には立っていなかったので、16 GiB 級へ落とすときは shmem 側（`/dev/shm` の GPU 共有）も
  見る必要がある（§12.7 の要確認）。
- **非 root で枠を実際に作れる**（mock の実 probe 検査が每回これをやる）:

  ```bash
  systemd-run --user --scope -p MemoryMax=1073741824 -p MemorySwapMax=0 --quiet bash <probe>
  # -> scope run-p1118116-i26329213.scope / memory.max 1073741824 / memory.swap.max 0
  #    memory.events oom_kill 0 / memory.stat 読取り可
  ```

  `s6c_scope_verdict` は scope 名を自分で組み立てず、engine の `/proc/<pid>/cgroup` が指す dir の
  `memory.max` を `1073741824` 換算の期待値と突き合わせる（`run_gatec_step1.sh:3235`）。

### 12.4 Gate A（CPU 単体・sanitizer・変異）

- C++ 全テスト 49 本: **pass 48 / fail 1**（fail は `card_check_test` のみ = GPU 要りの既知）・
  `build_diag_total=0`（`logs/tmp/s6c_gateA_cpp.txt`）。`l6_idle_test` 11 case（新規 `drained_bank_still_answers`
  を含む）・`l6_direct_test` 14 case・`l5_stage_test` 17 case・`l4_catalog_reload_test` 9 case・
  `memlock_test`（新規 `test_prefault` / `test_mlock_cap`）all passed。
- **1 回だけ起きて再現しなかった fail を正直に残す**: Gate A 再走の 1 回目（`logs/tmp/s6c_tests/results.txt`）で
  `l2_evac_book_test` 1 本だけが `run=1`（`FAILED (1 failures)`）になった。同一条件の単独再実行 12 回 + CPU 12 本
  負荷下 24 回 + Gate A ループ再走 1 回の**合計 38 回すべて pass（0 failures）**で再現せず、`l2_evac_book.hpp` と
  `l2_evac_book_test.cpp` は本轮の差分 5 ファイルに入っていない（`git status -s` で確認）。検査本体は 8 スレッド
  書き込みと reader の race（`engine/src/split/tools/l2_evac_book_test.cpp:241-303`）なので、負荷依存の flaky と
  見なす（**要確認**・本轮では直さない）。
- ASan + UBSan: `l6_idle_test` run_rc=0 / **error 0 行**、`memlock_test` run_rc=0 / **error 0 行**
  （`logs/tmp/s6c_gateA_asan.txt`）。
- TSan: `l6_idle_test` の 9 case すべて run_rc=0 / **warning 0 行**（`logs/tmp/s6c_gateA_tsan.txt`）。
- C++ 変異 **8 種 8 caught**（`logs/tmp/s6c_gateA_mutation.txt`・変異後は元へ復元）:

  | 変異 | 落ちた検査 |
  | --- | --- |
  | `lock_tables` が `read_in` を無視して必ず読む | `test_prefault` |
  | `mlock_cap_bytes()` の cap を budget へ反映しない | `test_mlock_cap` |
  | `tail_override` を効かせない（1 行が約束を変えない） | `test_prefault` の語彙表側 assertions |
  | `land_job()` が `drain_landed()` を呼ばない | `drained_bank_still_answers` |
  | `drain_landed()` が即 return する | 同上 |
  | advise 成功でも `out_drain_bytes` を 0 で数える | 同上（`out drain 2 call(s) ` の MiB 欄） |
  | `.idx` を drain の対象から外す | 同上（calls が 1 になる） |
  | `FNX_L6_IDLE_DRAIN_OUT` の既定を ON にする | `off_is_nothing` / `knobs_and_targets_are_pinned` |

- Python: 10 suites（`serve.test_audio_window` / `test_l2_window` / `test_l2_tier` / `test_vram` / `test_images` /
  章 jit 3 本 / `test_images_warm_experts` / `test_l4_catalog_reload`）で **suites_failed=0 / Ran 320 / FAILED 0 行**
  （`logs/tmp/s6c_gateA_py.txt`）。`OK` は 10 行出るが `^(OK$)` 完全一致は 9 行（1 本が `OK (skipped=…)` 形式）で、
  これは Step 6b まで（`logs/tmp/s6b_gateA_py.txt`）とまったく同じ形。
- docs: `python3 tools/check --only docs` **7 pass / 0 fail**、`tools/check_links.py --anchors` は 152 ページで
  切れ 0、`tools/pages_build.py --out logs/tmp/pages_preview_6c` → `pages_verify.py` **PASS**
  （94 html / 内部リンク 2,496 件・dangling 0・`sitemap.xml` 93 URL parse OK）。**§12.5 の再確定追記のあとも**
  同じ 3 本を通し直して `docs 7 pass` / `152 ページで切れ 0` / `logs/tmp/pages_preview_6c2` で **PAGES VERIFY PASS**
  を再確認した。

### 12.5 Gate B（`build_sm75` 増分・`cuobjdump`）

`logs/tmp/s6c_gateB.txt`（`CUDA_VISIBLE_DEVICES=""`）:

- `ninja` 増分 **rc=0**・`warning:` **0 行**・`error:` **0 行**（`logs/tmp/s6c_warn.txt` に新規警告なし）。
- `cuobjdump --dump-resource-usage -arch sm_75` は 7,533 行で基準 `logs/tmp/s3i_res.txt` と **差分 0 行**
  （`raw_diff_lines=0`）。シンボル表 3,542 件のうち **追加 0 / 変更 0 / 消滅 0**。
- ELF: `sm_75` 34・`sm_120` 35・`sm_120a` 1（不変）。
- 新ビルド MD5 **`6611a43aae43f142ae12eb81d59cec9d`**（`build_sm75/src/split/strata-split-2`）を
  ランナーの `STAGE_MD5` 10 处（`--step4a` 〜 `--step6c-only` の各分岐）へ同期した。
- 出荷バイナリ `engine/strata-split-2-sm75` は `443db65350dbde071a851c9350f419be` のまま（非接触）。

**`STAGE_MD5` は「実行する現ビルド」の値であって、ソースの 함수（指纹）ではない**（本轮の一次実測）:

- `engine/src/split/src/model.cpp` に `touch` して増分ビルドし直すと（ソース実体は同一のまま）ビルド MD5 が
  `5d03e566f802e661225fecac3716a56c` → `e93033b33a20c6e71ad59d88a4de542a` → `6611a43aae43f142ae12eb81d59cec9d` と変わった。
- 2 本のビルドを `cmp -l` した差分は **3 バイトだけ**（ファイルオフセット 139,781,817 付近）で、中身は nvcc が
  シンボル表へ残す一時ファイル名 `tmpxft_0011719a_00000000-6_model.compute_120.cudafe1.cpp` →
  `tmpxft_0011725b_...`（nvcc 起動毎の連番）だった。`.note.gnu.build-id` は
  `e76699d565c245bde4250ae5fbad007cec7ff07d` で不変、`cuobjdump` の sm_75 リソース表差分は **0 行**。
- つまり **コードの意味は 1 バイトも変えずに** MD5 だけ動く。だから Gate C の `stage_binary` 検査は
  不一致でも FAIL ではなく **WARN 扱い**（`run_gatec_step1.sh:637-638`）にしてあり、ピンは「Gate B で作って
  Gate C で実行するあの 1 本」に合わせる。ビルドし直した瞬間にピンは外れる（再同期が必要）ことを明記する。

### 12.6 ランナー同期（`--step6c` / `--step6c-only`）・mock・検証結果

- モード結線: case `--step6c`（`:414`）と `--step6c-only`（`:415`）、`MODEARG`（`:426-427`）。Run 17 の門には
  `&& [ "${STEP6C_ONLY:-0}" = 0 ]`（`:6392`）を入れ、`--step6c-only` で Run 15 / 16 / 17 が二度走らないようにした。
- **Run 18a（既定 OFF 基準 / `:6599`）**: `s6c_assets`（knob 解決と GGUF 原本の inode / mtime_ns / size 採取）→
  `s6c_ledger_knobs` → `s6c_ledger_verify`（boot 前 preflight）→ `s6c_off_quiet`（`l6direct` 0 行・`l6idle` 0 行・
  demand paging 節 0 行・`out drain` 節 0 行・`.bank128` / `.idx` 増 0 枚・台帳 md5 不変）→
  `s6c_status_keys`（18 キー）→ `s6c_prefault_off`（既定では demand paging 節 0 行）。
- **Run 18b（最小構成 A / `:6676` / env 30 種）**: `s6c_scope`（engine の cgroup dir の `memory.max` = 16 GiB）→
  `s6c_prefault`（`left to demand paging` 節 1 行・standing 文 0 行）→ `s6c_round_topic1` / `s6c_round_topic2`
  （異話題 320 token・U+FFFD 0・生成 token と文字数）→ `s6c_frame`（`oom_kill 0`・`memory.peak` / `max` 発火 /
  `swap.current`）→ `s6c_budget`（VmSwap 増 4 GiB 線）→ `s6c_direct_reads` / `s6c_drain_src`（6a）→
  `s6c_quantize_ok` / `s6c_drain_src_6b` / `s6c_rows_answer` / `s6c_out_drain`（1 枚ぶん 2 回）・`s6c_new_files`
  → `s6c_ledger_after` → `s6c_src_untouched` → `s6c_banks_after` → `s6c_coexist`（6a と 6b が同じ世代を答える）→
  `s6c_restore`。SUMMARY へは `s6c frame` 転記行（boot / 各ラウンド後 / 停止直前の `memory.current`・`peak`・
  `oom_kill`・`swap.current`・`anon`・`file`・`shmem`・VmRSS・VmSwap・VmLck・thread 数）と
  `l6direct any` / `l6idle quantize` の 1 行原文を残す。
- **採取位置の契約**（run/20261225-102528 の rc=6 を 6c で繰り返さないため）: 枠の数値は `stop_run`（`:6764`）
  より前に読み切る（最終値は `:6733`）、log 行・実文件・`bank_split verify`（`:6803`）は `stop_run` のあと・
  `l6idle-*` 削除前の静止スナップショットで読む。mock の `s6c_snapshot_positions` が行順で固定している。
- **mock が実際に見つけたバグ 1 件**: `s6c_cg_facts()` は cgroup v2 の `memory.max` / `memory.current` /
  `memory.peak` / `memory.swap.*` を `memory.events` と同じ `"key value"` 形式で読んでおり、実ファイル
  （1 行目に値だけ / 無制限は `max`）では**常に −1** を返していた。`--step6c-only` の `s6c_scope` は必ず
  FAIL するところだった。`bare()`（値だけ読む）と `num()`（`memory.events` / `memory.stat`）へ分離して修正
  （`run_gatec_step1.sh:3179-3213`）。mock 側は 実ファイル形の fixture（`s6c_cg_facts_reads_scope`）と
  旧実装へ戻す変異 `m6cm_cg_reader_old_keyvalue` で再発を止めた。
- **実機 Gate C で出た FAIL 2 件は、どちらもランナー側の読み手の欠陥だった**（`run/20261225-151708`）。
  engine は 22 行すべてへ `, out drain 44 call(s) 2816 MiB` を出していたのに、(1) 1 行 reader
  （`s6b_last_line` / `s6a_last_line`）が解析源を 460 字で切っていたため **518 字行の末尾欄（488 字目）** が
  パーサから消えて `0 回` の偽 FAIL、(2) `FNX_TABLE_PREFAULT=0` の 1 行から「語」を抜く sed が容量の直前を `)` と
  誤った（実印字は `token_embd.weight and per_layer_token_embd.weight (29.5 GB) left to demand paging in RAM in
  0.1 s` = 直前は `(`）ため 1 語も取れず語 `"?"` の偽 FAIL。解析源を 1,200 字へ上げ、抽出は
  `s6c_prefault_facts` / `s6c_out_drain_facts` の helper 2 本へ寄せて固定した（判定契約＝0 回・上限超過・
  `writeback > 0` は厳格 FAIL のまま）。mock には実ログ原文そのものの fixture（518 字行・standing 混入行）と
  静的検査 `s6c_prefault_reader_shape` / `s6c_line_reader_tail_len`、変異 4 種
  （`m6cm_prefault_regex_old_shape` / `m6cm_outdrain_inline_sed` / `m6cm_prefault_facts_one_side` /
  `m6cm_reader_cut460`）を追加した。
| 検証 | 結果 |
| --- | --- |
| `bash -n`（`run_gatec_step1.sh` / `mock/mock_check.sh` / `mock/fns.sh`） | RC=0 |
| `mock/mock_check.sh` | **RC=0**（PASS 418 / WARN 28 / FAIL 143・判定向き 572 件すべて一致・`set -u` 未定義 0 件・対象関数 152 本） |
| mock 変異 10 種（`logs/tmp/s6c_mock_mutation.sh`） | **10 / 10 caught**（`STAGE_MD5` を `6611a43a…` へ同期したあとに再走させた `logs/tmp/s6c_mock_mutation_run4.txt` でも 10 / 10 caught、変異後の `run_gatec_step1.sh` と `mock_check.sh` は md5 一致で復元。内訳は boot env の 1 ノブ欠落 / Run 18 の未束縛変数 / 席上限 64 MiB / GiB→byte 換算 / `stop_run` と採取位置 / Run 17 門の `STEP6C_ONLY` 除去 / `out drain` 節の常時印字 / `FNX_TABLE_PREFAULT` 既定 0 / `FNX_MLOCK_MAX_GIB` 無視 / cgroup 読み手を旧実装へ戻す） |
| dry-run 15 モード（`CUDA_VISIBLE_DEVICES=""`・`logs/tmp/s6c_dryrun.txt`） | 全 rc=0・**WARN 0 / FAIL 0**（`--step4a` / `4b` / `4c` / `5b-only` / `5c-only` / `6a-only` / `6b-only` / `6c-only` = PASS 20、`--step4d` / `5a` / `5b` / `5c` / `6a` / `6b` / `6c` = PASS 28） |（`STAGE_MD5` を `6611a43aae43f142ae12eb81d59cec9d` へ同期した後の再走 `logs/tmp/s6c_dryrun2.txt` も全 rc=0・WARN 0 / FAIL 0）|
| Python 10 suites（`logs/tmp/s6c_gateA_py.txt`） | Ran 320・suites_failed=0・FAILED 0 行 |
| `tools/check --only docs` / `check_links.py --anchors` / `pages_verify.py` | 7 pass / 152 ページで切れ 0 / PAGES VERIFY PASS |
| 最終スナップショット（ランナー後続修正 3 ターン分・2026-12-25 15:5x） | `mock/mock_check.sh` **RC=0**（対象関数 **156 本** / 判定向き **607 件**すべて一致 / `set -u` 未定義 0 件）・mock 変異 **19 種 19 caught**（`logs/tmp/s6c_mock_mutation_run5.txt`）・dry-run 15 モード 全 rc=0 / **WARN 0 / FAIL 0**（`logs/tmp/s6c_dryrun3.txt`） |

### 12.7 OFF 時に 1 バイトも変わらない根拠

- `l6_idle.hpp`: `out_drain_on()` は `word_on` の結果を static に 1 回だけ覚える。off なら `drain_landed()` は
  fd を開かずに return、`out_drain_text()` は calls 0 で空文字 → **1 行の数値欄 23 個は不変**（6b のパーサ互換）。
- `model.cpp`: `table_prefault()` の既定 1 → `lock_tables(..., read_in=true)` → `lock_parts` の既定値と同一の
  経路。`tail_override` は `""` で standing sentence も不変。
- `memlock.hpp`: `FNX_MLOCK_MAX_GIB` 未指定・0・junk は `mlock_cap_bytes()` が 0 を返し、clamp しない
  （= budget は kernel と meminfo が言うとおりの従来どおり）。
- ランナー: Run 18 の門 1 处と dry-run 計画節だけ。既存モードの dry-run 数は不変
  （`logs/tmp/s6c_dryrun.txt` の `--step4a` 〜 `--step6b-only` が 6c 導入前と同じ PASS 20 / 28）。
- **解いた 1 点**: 「16 GiB 級で母艦を本当に駆動できるか」は Run 18b で実測した（§12.9）。engine が名乗った
  host expert 計画は 38.17 GiB（§3.2 の試算 24.57 GiB より 13.6 GiB 大きい）で、それを 16 GiB 枠へ入れると
  `memory.peak` は上限 17,179,869,184 byte に張り付き（`max` 発火 50,971 回）・`swap.current`
  10,646,134,784 byte まで退避したうえで `oom_kill 0` を保ち、295 / 320 token を U+FFFD 0 で答えた。
  つまり **動く**（クラッシュ 0・無限リトライ 0・文字化け 0）は証明、**快適** は未証明で、枠の中の生成速度は
  2.6〜3.6 tok/s（枠の外で同じ probe を走らせると 75.5 tok/s / 8010 の基準は 78.4 tok/s）だった。
- 稼働 8010 の枠実測に立っていた `shmem 20.9 GiB` の内訳（GPU 共有 / `/dev/shm`）は Run 18b でも切り分けて
  いない。Run 18b の anon / file 内訳（§12.9）は枠の中の数字であって、8010 を止めない運用の再現ではない。

### 12.8 手元実機での確認コマンド（実行済み / 確定値は §12.9）

```bash
bash logs/tmp/gatec_step1/run_gatec_step1.sh --step6c-only     # Run 18a -> 18b / 約 6〜10 分
```

Run 18b は Run ローカル（`logs/tmp/gatec_step1/run/<ts>`）の台帳・作業領域だけを使い、結尾で `l6idle-*`
生成物だけを消して資産を復元する。出荷バイナリ・本番 8010・`xmoe_rw`・GPU 以外の資産には触れない。

### 12.9 Step 6c 実機 Gate C 確定（`--step6c-only` / `run/20261225-190630`）

**`PASS 57 / WARN 1 / FAIL 0`**（`logs/tmp/gatec_step1/run/20261225-190630` / 実施は 2026-12-25）。実行バイナリは
`build_sm75/src/split/strata-split-2` = `6611a43aae43f142ae12eb81d59cec9d`、検証 CLI `bank_split` の md5 は
`bae5921f52bc1ec0ac1996f27fcdd5a1`。Run 18a（既定 OFF 基準）→ Run 18b（16 GiB 枠 + 最小構成 + 6a & 6b 同時 ON）が
1 本のスクリプトで続き、**16 GiB 枠の中で 6a と 6b が同じプロセス・同じ 1 台帳の下、競合 0 で完走した**。

**Run 18a（`FNX_TABLE_PREFAULT` 未指定 / 6a・6b・6c のノブ 0 個）**

| 検査 | 実測（原文） | 一次資料 |
| --- | --- | --- |
| `boot_s6coff` | `health 200 / wall 93s / engine 'loaded in 87.7 s' / trace 'cumulative 87693.4 ms'` | `logs/tmp/gatec_step1/summary.txt` |
| `s6c_off_quiet` | `fnx: l6direct:` **0 行**・`fnx: l6idle:` **0 行**・`demand paging` 節 **0 行**・`out drain` 節 **0 行**・`.bank128` 増 **0 枚**・`.idx` 増 **0 枚**・台帳 md5 `073be49bd035 -> 073be49bd035`（不変）・thread **32 本**（新規ワーカー 0） | `run/20261225-190630/s6coff/strata-tp.log` |
| `s6c_prefault_off` | `fnx: token_embd.weight and per_layer_token_embd.weight (29.5 GB) read in RAM in 3.5 s` = 従来どおりの standing 文 1 行 | 同上 |
| `s6c_status_keys` | `/v1/l2/status` **18 キー**一致（追加 0 / 欠落 0）・`banks_active 51 / banks_total 51`・`bank_cls=0` | `run/20261225-190630/l2status_s6coff.json` |

**Run 18b（env 30 種 / `STRATA_TP_MEM_CAP_GIB=16` + `FNX_TABLE_PREFAULT=0` + `FNX_MLOCK_MAX_GIB=2` + `FNX_L6_IDLE_DRAIN_OUT=1` + 6a & 6b ON）**

| 検査 | 実測（原文） | 一次資料 |
| --- | --- | --- |
| `s6c_reserve_floor` | VRAM 予約 **16 GiB/枚** は本番基準 **9.2 GiB** 以上（expert/枚 = 21.33 − 予約、MTP 直前の空き ≈ 12.80 GiB、5.96 GiB が実測通過包絡） | `strata_tp.prod.conf` の `VRAM_RESERVE` |
| `boot_s6con` | `health 200 / wall 60s / engine 'loaded in 56.6 s' / trace 'cumulative 56550.1 ms'` | `logs/tmp/gatec_step1/summary.txt` |
| `s6c_scope` | engine は `run-p1227374-i26408313.scope` の中でおかれ、`memory.max = 17179869184 byte`（= 16 GiB）・`memory.swap.max` も 16 GiB。boot 直後の `memory.current` 17177260032 byte / `anon` 10087301120 / `file` 6834507776 | `/proc/<pid>/cgroup` と cgroup v2 の dir |
| `s6c_prefault` | `fnx: token_embd.weight and per_layer_token_embd.weight (29.5 GB) left to demand paging in RAM in 0.1 s`（`demand paging` 節 2 行 / standing 文 0 行）= 27.5 GiB の PLE を起動時に枠へ住まわせていない | `run/20261225-190630/s6con/strata-tp.log:6` |
| `s6c_round_topic1` | U+FFFD **0**・**295 token**・1262 文字 / sha256 `e60e051bc4f7890b…` / **2.6 tok/s**（wall 137 s） | `run/20261225-190630/s6c_ask_topic1.stats` |
| `s6c_round_topic2` | U+FFFD **0**・**320 token**・1127 文字 / sha256 `789e2179de7a3f69…` / **3.6 tok/s**（wall 115 s） | `run/20261225-190630/s6c_ask_topic2.stats` |
| `det_sanity_s6cround` | 文字化け 0（non-ASCII / U+FFFD / 制御 / NaN すべて 0）・素数 20 個を昇順で列挙 | `logs/tmp/gatec_step1/summary.txt` |
| `s6c_minbudget` | engine 印字の host expert 計画 **38.17 GiB**・host pinned **0.00 GiB/枚**・auto-offload 19232 experts・VmRSS 16282760 kB / VmSwap 10192092 kB / **VmLck 2097152 kB**（PLE prefault 0 / zero boot 1 / cold pools 2048 MiB / 会話 cache 512 MiB） | `s6con/strata-tp.log` と `s6c frame` 転記行 |
| `s6c_frame` | **`oom_kill 0`** のまま枠の上限まで使った（`memory.peak` = 上限 17179869184 byte / **`max` 発火 50971 回** / `swap.current` 10646134784 byte）。停止直前 `current` 16819671040 / `anon` 379535360 / `file` 16155729920 = page cache を押し出しながら進んだ | cgroup v2 の `memory.events` / `memory.stat` |
| `s6c_direct_reads`（6a） | idle tick が GGUF 原本から直接 **45 バンク / 5720 MiB** を `pread` し、`FNX_L6_DIRECT_L3_MIB=256` の L3 席 **2 席**（占有 2/2・held **255 MiB**）へ累積 **23 枚**を座らせた。**押し出し 21 回・`writeback 0`・`oversized 0`**（原本へ 1 バイトも戻していない）・thread 32 本 | `s6con/strata-tp.log` の `fnx: l6direct:` totals 行 |
| `s6c_drain_src` | ソース側 advise **9528 回 / 5720 MiB**（16 MiB 刻み / SSD 側は落とさない設計のとおりに読んだ側だけ） | 同上 |
| `s6c_quantize_ok`（6b） | quiet 窓で仮想バンク **23 枚 / rows 1622** を結晶化（`gen 22 -> 23`・`republish 23`）、台帳は `.lock` の下で書き換わり無停止で新世代へ切替（読み手は古い lease を保持）。`gated 0 (0 ms paused)`・in 2924 MiB -> out 2924 MiB | `s6con/strata-tp.log` の `fnx: l6idle: quantize:` 最終行 |
| `s6c_out_drain` | 結晶 23 枚ぶん **`out drain 46 回 / 2944 MiB`**（1 枚につき 2 回 = `.bank128` と `.idx` を fsync 後に `DONTNEED` へ返した） | 同上の末尾欄 |
| `s6c_drain_src_6b` | 結晶化の gather で **4866 回 / 2924 MiB**（16 MiB 刻み） | 同上 |
| `s6c_rows_answer` | `l4cat: l6idle` reload 行が新世代で **answer 2134 / 24576**・recorded-size **2134**（量子化して乗った行が read 側で解ける） | `s6con/strata-tp.log` |
| `s6c_new_files` | `.bank128` 65 -> **88**・`.idx` 66 -> **89**・`l6idle` leaf 0 -> **23**・`.tmp` 残 0・台帳 md5 `073be49bd035 -> b0df81622931`（`.new` -> 検証 -> fsync -> rename -> `.lock` の順で着地の証拠） | working drive の実文件 |
| `s6c_ledger_after` | `fnx bank_split: the anchors answer 2134 absolute rows over 34 bank line(s), from row 0 to row 24575`（結晶後の台帳が engine と同じ読み手で読み戻せる） | `run/20261225-190630/s6c_ledger_after.log` |
| `s6c_src_untouched` | working drive の GGUF エントリ（シンボリックリンク / **inode 696145**・`mtime_ns 1797776356.784333700`・160 B）が不変（6a は読み only / 6b の量子化も原本を書き換えない）。リンク先の実体 inode 1524898・55,063,448,064 B・mtime 2026-11-11 02:13:36 も本 Run 後に動いていないことを `stat -L` で別確認した | `s6c_assets` の boot 前採取と照合 / `stat -L` |
| `s6c_banks_after` / `s6c_status_keys_on` | 最小構成・6a 席充填・6b 結晶化のあいだも `banks_active 48 / banks_total 48`（card の 128 MiB 席は降ろしていない）・18 キー一致（予約 16 GiB のぶん OFF 側 51 枚より少ない内訳） | `l2status_s6con.json` |
| `s6c_coexist` | 同一プロセスで 6a と 6b が**競合 0**（6a route refusals **0**・6b refused **0**）で、6a 最終 gen 22 / 6b 最終 gen 23・台帳 md5 `b0df81622931` | `s6con/strata-tp.log` |
| `s6c_restore` | `l6idle-*` 接頭辞の Run 生成物だけを消して boot 前枚数へ復元（`.bank128` 65 -> 65 / `.idx` 66 -> 66 / leaf 0 -> 0）。他の `.bank128` は 1 枚も触っていない | `run_gatec_step1.sh` の結尾 |
| Xid / 8010 | `Xid` **0 件**（`xid.txt`）・8010 は Run 終端で自動復旧・出荷 `engine/strata-split-2-sm75` = `443db65350dbde071a851c9350f419be` 不変 | `run/20261225-190630/` |

WARN 1 件の中身を誇張なく置く。

- **`WARN s6c_budget`**: `VmSwap 322644 kB -> 10192092 kB`（**+9638 MiB** / 注意線 4096 MiB）。host expert 計画
  38.17 GiB を 16 GiB 枠へ入れた極限条件の実測で、`oom_kill 0`・答えの健全性（U+FFFD 0）とは別の話として残す。
  起動時 VmRSS 18982792 kB -> 停止直前 16282760 kB（枠の内側へ収まった）・VmLck 2097152 kB（`FNX_MLOCK_MAX_GIB=2`
  の clamp どおり）・新規 pinned 0・thread 32 本 -> 32 本。
- 生成速度は枠の中で **2.6〜3.6 tok/s**（8010 の基準 78.4 tok/s、同じ probe を枠の外で走らせた 75.5 tok/s と比較）。
  「16 GB 級で動く」の一次証拠であって、快適性の証拠ではない。
- `gated 0 (0 ms paused)` = この Run でも quantize / direct とも常に quiet 窓で回った。**hot 窓での安全中断・再開は
  実機ではまだ見ていない**（CPU 単体の `hot_pauses_and_continues` がみる / §11.4）。

## 13. Step 6 まとめ（3 段の実機確定と Step 7 への入口）

| 段 | 実行 Run | 判定 | 実行バイナリ | 実機で確かめた核心 |
| --- | --- | --- | --- | --- |
| 6a（SSD GGUF 仮想バンク直読・L3 固定席） | `run/20261225-073454` | `PASS 45 / WARN 0 / FAIL 0` | `4a10599ffeb7284672569877b0bed082` | 複製 0 で GGUF 原本から 128 MiB 級を直接 `pread`・席は上限内で writeback 0 押し出し・原本 inode 非改変（§10.8） |
| 6b（L2 アイドル非同期量子化＆結晶化） | `run/20261225-115415` | `PASS 47 / WARN 1 / FAIL 0` | `9107d9242b862859f0f20a67c93019dd` | quiet 窓で母艦 GSQ 層別形式へ結晶化 → `.lock` 台帳 → 無停止世代切替 → 結晶前後の答えが同一 SHA-256（§11.9） |
| 6c（最小 L1/L2/L3・16 GB 級枠・6a & 6b 同時） | `run/20261225-190630` | `PASS 57 / WARN 1 / FAIL 0` | `6611a43aae43f142ae12eb81d59cec9d` | 16 GiB 枠（cgroup v2 実枠）で `oom_kill 0`・PLE 非 prereault・mlock 2 GiB clamp・out drain 46 回のうえで 6a と 6b が競合 0（§12.9） |

- 3 段とも `Xid` 0 件・8010 は Run 終端で自動復旧・出荷 `engine/strata-split-2-sm75` は
  `443db65350dbde071a851c9350f419be` のまま（ビルド差し替え 0）。
- Gate B は 3 段とも `cuobjdump --dump-resource-usage -arch sm_75` が基準 `logs/tmp/s3i_res.txt` と **差分 0 行**
  （7,533 行 / 3,542 シンボル / ELF `sm_75 34・sm_120 35・sm_120a 1`）で、新規 CUDA カーネル 0（Step 6 は CPU 側だけ）。
- 既定は 6a / 6b / 6c の全ノブが完全 OFF で、Run 16a・Run 18a が実機で「印字 0 行・ファイル増 0 枚・台帳 md5 不変・
  thread 32 本」を測っている（§10.8 / §12.9）。`/v1/l2/status` は 18 キーのまま、Step 5a / 5b / 5c のログパーサも
  非破壊（追加欄は `-- <why>` の直前、1 行の 23 数値欄は不変）。
- 実装中に一度も出荷バイナリへ触れていないので、Step 6 のコードは `build_sm75` の stage ビルドで検証した状態
  （`6611a43aae43f142ae12eb81d59cec9d`）。出荷へ乗せる判断は Step 7 の実機と合わせて行う。
- **次は Step 7（§6）**: 最初の異種ターゲットは `Qwen4-35B-A3B`（`pre=qwen4` / 次元差 / Q4_K_M）。量子化差は 6b の
  gather + L2 FP16 展開で吸収し、次元・残差座標系差は代数畳み込み（`W'_{gate} = (W_{gate} + \Delta W) P`）と
  挙動蒸留で寄せる。6b で温存した差分 3 タグ（`bank128.hpp:77-79`）が Step 7 の差分保存口になる。
- **Step 7 の設計は `docs/step7_heterogeneous_distillation_and_naturalization_design.md` へ移った**（任意の（母艦, ドナー）ペアを扱う汎用基盤として起案。上記の Qwen4 前提は 7 の中の「検証検体 A」に格下げ）。
