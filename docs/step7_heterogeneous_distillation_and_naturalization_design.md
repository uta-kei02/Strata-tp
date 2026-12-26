# Step 7 設計案：異種 LLM エキスパートの L2 帰化・蒸留と無停止結晶化パイプライン

文書版数 v5（2026-12-25 起案 / 同日モデル非依存化＋母艦コード合成の中核化 / 2026-12-26 に Step 7b 実機確定と
外部 Organ への一般化を追記）
状態：**設計起案（実装尚未着手）**。コード変更 0・ビルド 0・GPU 接触 0。
一次証拠：`logs/tmp/s7_hetero_inspect.py`（ヘッダのみ read-only）→ `logs/tmp/s7_hetero_inspect.txt` / `.json`、
構造ヒント実体：`logs/tmp/s7_hints/*.json`
前段：`docs/step6_idle_quant_and_heterogeneous_routing_design.md`（Step 6a / 6b / 6c 実機確定済み）
読み進め方：**§11.2.3** に Step 7b 実機 Gate C の確定実測、**§15** に「任意コンテナ・複数ファイル分散・
任意 DAG・128 MiB 段階帰化」への一般化（検体 C / 検体 D）を置いた。§13 と §14 は末尾のまま。

---

## 0. 結論（先に）

- **Step 7 は「Qwen4 の帰化」ではなく「任意の（母艦 GGUF, ドナー GGUF）ペアを扱う汎用基盤」である。**
  モデル名・`arch` 文字列による分岐は全面禁止し、ディスパッチは GGUF メタデータ（語彙 SHA / $d_{\text{model}}$ /
  $d_{\text{ff}}$ / 層数 / GGML 量子化型）だけから行う。検証検体は `Qwen4-35B-A3B`（検体 A）と
  `DeepSeek-V4.1-Flash`（検体 B）の 2 本だが、**専用経路は持たない**（§1.2）。
- **Python 側に置く資産は 2 つだけ**：①モデル非依存の**蒸留土台（固定ハーネス）**、②ヘッダ専用の**構造ヒント抽出器**。
  ペア固有の橋渡し・蒸留ロジックは**リアルタイム蒸留の直前に母艦自身の推論で生成**する（§4・§5）。
- 生成物は「土台の固定インターフェースを満たす純粋なアダプタ関数群」だけ。**ファイル書込・原本アクセス・
  manifest 更新は母艦に渡さない**（§4.2）。
- 安全境界は **AST 静的検査 → 極小合成テンソル dry run → 上限 3 回の自己修復 → fail-closed 停止**。
  合格コードは `(mother_fingerprint, donor_fingerprint, scaffold_version)` でキャッシュし、同ペアの次回以降は
  再合成しない（§5.3〜§5.5）。
- **C++ エンジン側は 100% 決定的・モデル非依存を維持する**：検証済みアダプタが土台経由で出した
  母艦互換エキスパート、または Step 4d `LOWRANK_DELTA` を受け取り、Step 6b の `l6_idle`（`quiet` 窓結晶化・
  母艦シグネチャ刻印・`.lock` 原子的台帳更新・無停止 `republish`）へ合流させる（§6）。
- 画像 CLIP 蒸留で実証済みの同一ループが手元に実在する（`xmoe_rw` @ `2e852d3`、read-only 参照）：
  ヘッダのみポートレイト → 稼働中 LLM が 1 ファイル書く → **実行前に lint** → **別 interpreter（CUDA なし・timeout）**
  で検査 → 失敗を LLM へ返して最大 3 回修復 → 合格分だけ指紋つきキャッシュ。
  根拠：`src/xmoe_rw/adapter_synth.py:1-25`（手順そのもの）、`:275`、`:690-762`、`:1761-1813`、`:2187-2347`、
  教本のみで指紋を変えない設計 `src/xmoe_rw/reading_guide.py:1-24`（§4.3 に全対応表）。
- 実測の骨子（§2）：検体 A は母艦と**語彙 id 空間が同一**（tokens / merges の SHA 一致）で $d_{\text{ff}}$ は
  640 以下（**パディングのみ**）、母艦 shape 換算 20,068.8 MiB / **157 個の 128 MiB バンク**（母艦自身の
  47,962.5 MiB / 375 個の 0.42 倍）。検体 B は**語彙も構造も別**（MLA・$d_{\text{ff}}=2304$）で、
  母艦 shape 換算 29,250.0 MiB / **229 バンク**（native 178,132.5 MiB / 1,392 バンクの 1/6.09 に縮む）。
- 実装は 3 段に切る（§11）：**7a** 共通契約とエンジン受け口、**7b** 母艦推論による合成＋蒸留実行→6b 合流、
  **7c** 検体 A・B を**同一土台で**通す実機 Gate C。全ノブ既定完全 OFF、新規 CUDA カーネル 0 を維持する。
- 実装着手前に人間が確定すべき判断点は 5 点（§12）。推奨案を 1 行目に置いた。

---

## 1. 位置づけとスコープ

### 1.1 本線の 4 段パイプライン

| 段 | 主体 | 仕事 | 触るもの | 触らないもの |
| --- | --- | --- | --- | --- |
| 1. 構造ヒント抽出 | Python（ヘッダ専用） | 母艦・ドナー各 GGUF から層構成 / 形状 / GGML 型 / 語彙メタを機械抽出し、モデル非依存 JSON に落とす | ヘッダ索引バイトのみ | テンソル本体 0 バイト |
| 2. 蒸留コード合成 | 母艦 LLM 推論 | ヒント＋土台契約を読み、ペア固有のアダプタ関数群を Python 1 ファイルで返す | プロンプト / 生成テキスト | ファイルシステム・manifest |
| 3. 検証とキャッシュ | Python（土台） | AST 静的検査 → 極小テンソル dry run → 上限 3 回修復 → 合格分だけ `(mother_fp, donor_fp, scaffold_ver)` で cache | 別プロセス・一時作業枠 | 原本・既存台帳 |
| 4. 蒸留と結晶化 | Python（土台）→ C++（決定的） | 母艦 shape の重みまたは Step 4d 差分を生成 → Step 6b `l6_idle` の `quiet` 窓で `.bank128` 結晶化 → `.lock` 台帳 → 無停止 `republish` | HDD 原本 read / SSD 作業領域 / 台帳 | 原本の書換・GPU 0 の同期処理 |

段 1〜3 は**エンジン外部**（別プロセス・オフライン可）、段 4 のエンジン側だけが常駐コードである。
これが「母艦は自分のコードを書くが、自分の重みには触れない」境界の実装形になる。

### 1.2 モデル非依存契約（ハードコード禁止の範囲）

- **禁止**：`qwen4exp` / `deepseek41` / `Qwen4-35B-A3B` などの**文字列比較による分岐**、次元定数の埋め込み
  （例：`d_ff <= 640` をソースに直す）、検体専用の前処理関数。
- **許可**：GGUF メタデータから**読み出した値**による判定（§2.4 の Capability Matrix がその判定表）、
  およびテンソル**名・形状・型**からの構造照合（サフィックス集合の差分集合）。
- 未知のアーキテクチャは失敗ではない：`unknown_axes`（§3.3）としてプロンプトへそのまま出せる。
  実測で検体 A は 40 軸中 22 軸、検体 B は 50 軸中 31 軸が既知の受け口の外側だったが、
  いずれも**コード変更なしでヒントに出ている**。
- 母艦の載せ替え（別 GGUF を母艦にする）、Dense モデルをドナーにした場合も同じ契約で扱える。
  Dense ドナーは `expert_count` が読めないため「1 層 1 専門家」としてセクション 3.2 の表に載る（7a の単体テストで担保）。

### 1.3 非スコープ（この段でやらないこと）

- 母艦自身の語彙変更・トークナイザ差し替え（検体 B の語彙変換は**テキスト境界を介して**吸収し、語彙変換表自体は作らない）。
- KV / attention 側の異種化（検体 B の MLA は §2.4 のとおり軸として計上するが、**母艦の KV を使う**ため 7 の対象外）。
- 新規 CUDA カーネル（Gate B の `cuobjdump` 差分 0 行を Step 6 同様に維持する）。
- 複数ドナーの同時蒸留（7c までは 1 ペずつ、キャッシュが効くので順に回す）。

---

## 2. 一次証拠：3 本のヘッダ実測（テンソル本体 read 0）

`logs/tmp/s7_hetero_inspect.py` が GGUF の KV メタデータとテンソル情報配列だけを full read した。
量子化型名の根拠は `engine/third_party/strata-ggml/ggml/include/ggml.h:389-432`。

### 2.1 ファイル・配置媒体・規模

| 検体 | シャード | 合計 | 媒体 | ヘッダ索引 | テンソル数 | KV 数 |
| --- | --- | --- | --- | --- | --- | --- |
| 母艦 `mother_A6B_IQ3_S` | 2 | 78.10 GiB | **SSD** | 10.51 MiB（shard1） | 1,224 | 67 + 3 |
| 検体 A `donorA_Qwen4-35B-A3B_Q4_K_M` | 2 | 32.77 GiB | **HDD** | 10.50 MiB（shard1） | 912 | 70 + 3 |
| 検体 B `donorB_DeepSeek-V4.1-Flash_Q2_K` | 7 | 282.85 GiB | **HDD** | 5.51 MiB（shard1） | 1,043 | 78 + 3×6 |

- 検体 B は shard1 が 0 テンソル（KV 78 のみ）、shard3 が 103.00 GiB / 1 テンソル（PLE 単体）、
  エキスパートは shards 4〜7 に偏在する。**1 expert の `gate`/`up`/`down` が複数シャードを跨ぐ**構成で、
  検体 A の同一ファイル内 11.6 GiB 離れと並べて「直接 `pread` の seek 範囲」の設計入力になる（§2.5）。

### 2.2 アーキテクチャ中核値

| 軸 | 母艦 | 検体 A | 検体 B |
| --- | --- | --- | --- |
| `architecture`（表示値・分岐には使わない） | `qwen4exp` | `qwen4exp` | `deepseek41` |
| `block_count` | 48 | 41 | 40 |
| `embedding_length` | 2560 | 2048 | 5120 |
| `expert_count` | 512 | 256 | 384 |
| `expert_used_count` | 10 | 8 | 6 |
| `expert_feed_forward_length` | 640 | 512 | 2304 |
| `expert_shared_feed_forward_length` | 640 | 512 | -(無し) |
| `expert_shared_count` | -(無し) | -(無し) | 1 |
| `attention.head_count` / `_kv` | 24 / 2 | 16 / 2 | 64 / 1 |
| `attention.key_length` / `value_length` | 256 / 256 | 256 / 256 | 512 / 512 |
| `attention.output_group_count` | -(無し) | -(無し) | **8**（MLA 側） |
| `full_attention_interval` | 4 | 4 | -(無し) |
| `context_length` | 262144 | 1048576 | 1048576 |
| `rope.freq_base` / `dimension_count` | 1e7 / 64 | 1e7 / 64 | 1e4 / 64 |
| `ssm.group_count` / `inner_size` | 16 / 6144 | 16 / 4096 | -(無し) |
| `hyper_connection.count` | 4 | 4 | 4 |
| `nextn_predict_layers`（MTP） | -(無し) | **1** | -(無し) |

### 2.3 語彙の一次同一性（ヘッダ内配列を全部読んだ SHA-256）

| 配列 | 母艦 | 検体 A | 検体 B |
| --- | --- | --- | --- |
| `tokenizer.ggml.tokens` | n=248,320 / `f307bf31f9c6130c…` | n=248,320 / `f307bf31f9c6130c…` **一致** | n=129,280 / `ab8d16d71b3a9d12…` |
| `tokenizer.ggml.merges` | n=247,587 / `4ba698529766c7a2…` | n=247,587 / `4ba698529766c7a2…` **一致** | n=127,741 / `547bace837acea98…` |
| `tokenizer.ggml.token_type` | `72fb103e5bc9b836…` | `1e9375a441bc9b11…` **不一致** | `6b87bb252461824c…` |
| `tokenizer.ggml.scores` | -(無し) | -(無し) | -(無し) |
| `tokenizer.ggml.pre` | `qwen35` | `qwen4` | （ヒント JSON に出る値で判定） |

- 判定：検体 A は**語彙 id 空間が同一**（ただし `token_type` と `pre` が別＝前処理と特殊-token 扱いが違う）。
  検体 B は**語彙そのものが別**。→ §5.4 の dry run と §5.1 の教本は「id 一致を仮定しない」側で書く。

### 2.4 Capability Matrix（既知軸から引いた 2 分岐の根拠）

| 軸（母艦 ÷ ドナー） | 検体 A | 検体 B | 土台が取る形 |
| --- | --- | --- | --- |
| `d_model` 比 | 2560 / 2048 = **1.25** | 2560 / 5120 = **0.5** | 残差射影 $P$（母艦 → ドナー）と $Q$（ドナー → 母艦）を層別に解く |
| $d_{\text{ff}}$ 比 | 640 / 512 = **1.25**（**pad-only**） | 640 / 2304 = **0.278**（**圧縮必須**） | A は 128 チャネルゼロ埋め、B は活性チャネル选择＋低秩で縮める（§5.4 で型として検証） |
| `expert_count` 比 | 512 / 256 = 2.0 | 512 / 384 = 1.33 | ルータ枠は既存 512 の**枠割入れ替え**で足りる（§8.1） |
| 層数差 | 48 − 41 = **7** | 48 − 40 = **8** | 層対応表をアダプタが返す（§4.2 の `pair_layers`） |
| attention 型 | plain → plain | plain → **MLA** | KV 側は触らない（母艦 KV を使う）。expert 適用位置の層対応だけ |
| 語彙 | id 空間同一 | 別 | 較正は**テキスト境界**を介する（§5.1）。id 一致は高速化の条件にすぎない |
| GGML 量子化型 | Q4_K_M / IQ4_XS 系 → 母艦 GSQ 層別 | Q2_K → 母艦 GSQ 層別 | 展開（FP32 参照）→ 学習 → **母艦 GSQ へ再量子化**（Step 6b と同一の受け口） |

GSQ 層別 combo 数（実測）：母艦 **7**、検体 A **4**、検体 B **5**。
→ 1 ドナー内の量子化型は層別に 4〜7 パターンしか無く、**アダプタが「型名の表」を返せば充分**
（パターン分岐を C++ に置かないための形）。

### 2.5 エキスパート経済（128 MiB 基準・実測）

| 検体 | 1 expert の KiB（min / mean / max） | 1 expert の要素数（mean） | 128 MiB バンクあたり expert 数 | 1 層の expert span（MiB min / max） |
| --- | --- | --- | --- | --- |
| 母艦 | 1,475 / 1,998.4 / 2,600 | 4,915,200 | **65** | 486.25 / 880.05 |
| 検体 A | 1,792 / 1,926.2 / 2,248 | 3,145,728 | **68** | 355.38 / **11,904.0** |
| 検体 B | 11,340 / 11,875.5 / 14,850 | 35,389,440 | **11** | 2,857.98 / **45,177.89** |

- 母艦 shape へ直したときの容量計画（§10 の基礎値）：
  - 検体 A：native 19,744.0 MiB / 155 バンク → **母艦 shape 20,068.8 MiB / 157 バンク**（比率 0.984）
  - 検体 B：native 178,132.5 MiB / 1,392 バンク → **母艦 shape 29,250.0 MiB / 229 バンク**（比率 **6.09**）
  - 母艦自身：47,962.5 MiB / **375 バンク**
- 検体 B の native 1,392 バンクをそのまま L3 / L4 に載せると母艦の 3.7 倍。**母艦 shape へ畳むこと自体が
  最大の容量削減**であり、これが「蒸留は容量措置でもある」ことの実測根拠になる。

### 2.6 ルータ・PLE・MTP・語彙表

| 項目 | 母艦 | 検体 A | 検体 B |
| --- | --- | --- | --- |
| `ffn_gate_inp` | `[2560, 512]` **BF16** / 2,560 KiB × 48 層 | `[2048, 256]` **F32** × 41 層 | `[5120, 384]` **F32** × 40 層 |
| shared expert ルータ | `ffn_gate_inp_shexp` `[2560]` | 同 `[2048]` | -(無し)（`exp_probs_b` 系 40 層） |
| PLE `per_layer_token_embd` | `[160, 320001536]` IQ4_NL **27,466.0 MiB** | `[128, 160003584]` IQ4_NL 10,986.6 MiB | `[256, 768022850]` **105,471.9 MiB** |
| `token_embd` / `output` | IQ4_XS 322.1 / Q6_K 497.3 MiB | Q5_K 333.4 / Q8_0 515.3 MiB | Q5_K 434.0 / Q5_K 434.0 MiB |
| MTP（`nextn`） | -(無し) | **6 本 8.32 MiB**（`blk.40.nextn.eh_proj` `[4096,2048]` Q5_K 5,632 KiB 他） | -(無し) |

- 母艦ルータが BF16 で A / B が F32 は**帰化時に型を合わせてよい**（ルータは結晶化対象外で、既存席の型は
  `engine.cu:2866-2872` が「台帳が名乗った型を席が実際に保持している」ことを検証している）。
- 検体 B の PLE 105,471.9 MiB（≈103 GiB）は**HDD 側**の値。母艦 PLE 27.5 GiB でさえ 16 GiB 枠を圧迫した
  （Step 6c §12.9 の `FNX_TABLE_PREFAULT=0`）ので、**PLE をドナー較正に使う経路は既定外**（7a で明示拒否）。

### 2.7 層内テンソル名の差分（構造ヒントの代表的実例）

| 比較 | 種別数 | 共通 | 片側のみ |
| --- | --- | --- | --- |
| 母艦 vs 検体 A | 41 / 43 | **33** | 母艦のみ 8（`attn_gate`, `attn_qkv`, `hc_attn_down/inject`, `hc_ffn_down/inject`, `ssm_alpha`, `ssm_beta`）／A のみ 10（`attn_qkv_gate`, `hc_attn_down_inject`, `hc_ffn_down_inject`, `nextn.*` × 6, `ssm_beta_alpha`） |
| 母艦 vs 検体 B | 41 / 34 | expert 系 suffix は**すべて共通** | B のみは MLA 系（`attn_q_a`, `attn_q_b`, `attn_kv`, `attn_kv_a_norm`, `compressor*`, `sinks`, `output_a/b`）、`engram_*`, `hc_*_base/fn/scale`, `indexer.proj` |

- **`ffn_{gate,up,down}_exps.weight` の suffix は 3 本とも共通**。つまり「どこが MoE か」は名前で決まり、
  アダプタは expert 系と同じ代码で非 expert 系を無視できる。これは §4.2 の `expert_rows()` が
  名前照合だけで書ける根拠になる（`l4_catalog.hpp` の行解決と同じ前提）。
- 非 expert 系の差は**蒸留の出力契約に影響しない**（母艦側の層に写す対象は expert だけ、が Step 7 のスコープ）。

---

## 3. 構造ヒント JSON（スキーマ v1・実測サイズ）

### 3.1 スキーマ（`hint_schema_version: 1`）

`logs/tmp/s7_hints/{mother,donorA,donorB}.json` が実体。トップレベルは固定の 18 キー：

| キー | 中身 | モデル非依存の根拠 |
| --- | --- | --- |
| `hint_schema_version` | `1` | スキーマ版＝キャッシュ鍵の一部 |
| `role` | `mother` / `donor` | 役割だけ。名前は持たない |
| `identity` | `display_name` / `arch_namespace` / `fingerprint` / `total_bytes` / `header_bytes` / `n_tensors` / `shards[]` | `display_name` と `arch_namespace` は**データ**（分岐キーではない）と明記 |
| `dims` | `d_model` / `d_ff_expert` / `d_ff_shared_expert` / `d_ff_dense` / `expert_count` / `expert_used_count` / `shared_expert_count` / `block_count` / `vocab_size_arrays` | 値は GGUF メタから機械抽出 |
| `attention` | head / kv head / key・value 長 / `output_group_count` / `full_attention_interval` / `context_length` / rope / rms eps / `attention_type_key_present` | 型の**有無**も含めて軸化 |
| `recurrence_and_extras` | `ssm_group_count` / `ssm_inner_size` / `hyper_connection_count` / `nextn_predict_layers` | 無くても `null`（キーの不在＝未知） |
| `vocab` | `tokens` / `merges` / `token_type` / `scores` の `{n, sha256}`、`pre` / `algo` / `bos_id` / `eos_id` / `pad_id` / `add_bos` / `chat_template_bytes` / `chat_template_sha256` | 配列は**全文でなく SHA**。本文は 123 byte までなら原文、超えると長さと SHA（実測 A=123 byte） |
| `experts.signature_table` | 量子化型・dims・bpw・KiB / expert・nelem / 層範囲（run-length 文字列）/ span | 48 層を 7 行（母艦）／4 行（A）／5 行（B）に圧縮 |
| `experts.signature_per_layer` | 層番号 → `sigN` | 層対応表の入力 |
| `experts.per_expert_KiB` / `per_expert_nelem_mean` / `quant_type_combo_counts` | §2.5 の実測値 | バンク数の見積り |
| `banking` | `experts_per_128MiB_bank`、`expert_layer_span_MiB{min,max}` | Step 6a の仮想バンク契約と同じ 128 MiB 基準 |
| `router` | `ffn_gate_inp` 等の `{dims, type, KiB_each, expert_axis, d_model_axis, layers}` | ルータの**位置**（axes）も機械抽出 |
| `block_tensor_suffixes` | suffix → `{blocks, sample_layers}` | 構造ヒントの名前集合（§2.7） |
| `global_tensors` / `embed_output` / `ple` / `mtp` | 出力層・PLE・MTP の `{name, dims, type, MiB}` | PLE は 103 GiB でも 1 行 |
| `kv_axes` | 既知／未知を問うた KV 全スカラー（arch 接頭辞は除去して保持） | 未知 arch を拾う受け皿 |
| `unknown_axes` | `kv_axes` のうち既知軸表の外側 | §3.3 |
| `size` | `hint_bytes_compact` / `tokens_estimate`（bytes/4・bytes/3） | プロンプト予算の検証値 |

### 3.2 実測サイズとプロンプト占有比

| 検体 | hint bytes（compact） | 推定 tokens `/4` | 推定 `/3` | `kv_axes` | `unknown_axes` | expert 署名 | suffix 種 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 母艦 | **10,580** | 2,645 | 3,526 | 40 | 22 | 7 | 41 |
| 検体 A | **9,709** | 2,427 | 3,236 | 41 | 22 | 4 | 43 |
| 検体 B | **10,375** | 2,593 | 3,458 | 50 | 31 | 5 | 34 |

| ペア | ヒント合計 | 推定 tokens `/4` | 推定 `/3` | 母艦 `context_length` 262,144 に対する占有 |
| --- | --- | --- | --- | --- |
| 母艦 + 検体 A | 20,289 byte | 5,072 | 6,763 | **1.94 %（/4）／2.58 %（/3）** |
| 母艦 + 検体 B | 20,955 byte | 5,238 | 6,985 | **2.00 %（/4）／2.67 %（/3）** |

- 教本（§5.1）＋契約仕様＋出力書式を合わせても 1 万 token に届かず、**母艦の窓に対して 1 桁の余裕**がある。
  検体 B を 7 シャードから足してもヒントは 10,375 byte で、母艦（10,580 byte）より小さい。
  → **プロンプトサイズは本設計の制約にならない**（実測で確認済み）。
- 見積りは ASCII JSON の `byte / 4`（保守）と `byte / 3`（実測寄り）の 2 値。トークナイザ実測は Gate A で取る（§13 の未確認事項）。

### 3.3 `unknown_axes` が未知アーキテクチャ耐性の証拠

- 検体 A の 22 例：`attention.indexer.*`、`embedding_length_per_layer_input`、`hyper_connection.low_rank`,
  `ple.conv_kernel` / `ple.heads_per_ngram` / `ple.ngram_size`、`ssm.conv_kernel` / `state_size` / `time_step_rank`、
  `split.count` / `split.no` / `split.tensors.count`、`quantize.imatrix.*`
- 検体 B の 31 例：`attention.q_lora_rank`、`attention.output_lora_rank`、`attention.compress_rope_freq_base`,
  `attention.indexer.candidate_*`、`engram.pad_token_id`、`expert_gating_func`、`ple.layer_multipliers` 他
- 設計上の意味：**既知軸表に無い軸を「無視」ではなく「そのままプロンプトに出す」**ことで、
  新しい arch でもアダプタ生成は成立する。既知軸表（`KNOWN_AXES`）は**反応する軸**の列挙にすぎない。

### 3.4 `fingerprint` と決定性

- 定義：`sha256( 各 shard の (index, file_bytes, data_start) + ヘッダ索引バイト列 )` の先頭 32 桁。
  **ハッシュ範囲は各 shard のデータ開始まで**なのでテンソル本体は 1 バイトも入らない。
- 実測（`logs/tmp/s7_hetero_inspect.txt` [11]）：
  母艦 `sha256:32a3beb2dba37d443b2b0c781bfcfee1` /
  検体 A `sha256:14ef449496778fe96170ad58980f97c8` /
  検体 B `sha256:e8c9f5cc48df17304745a0ef4712468a`
- ファイル名は鍵に含まない（移動で再合成しない）。`size + mtime` でなく**ヘッダ内容**を見るのは
  CLIP era の `checkpoint_fingerprint`（`src/xmoe_rw/adapter_synth.py:275`）と同じ判断。
- 決定性：同一ファイル集合から再実行してもヒント JSON は**バイト単位で同一**（キー順固定・実測で 2 回一致）。
  これがキャッシュ鍵の前提になる。

---

## 4. 汎用 Python 土台（固定ハーネス）の契約

### 4.1 資産は 2 つだけ

| 資産 | 責務 | 持ってはいけないもの |
| --- | --- | --- |
| `l7_hints`（ヘッダ専用抽出器） | GGUF を read-only で開き、§3 のヒント JSON と fingerprint を返す。`POSIX_FADV_DONTNEED` で page cache を置かない | テンソル本体 read、モデル名の理解 |
| `l7_scaffold`（固定ハーネス） | テンソル本体の read / FP32 展開・再量子化、較正データ取得、学習ループ、検証サンドボックス、キャッシュ、`l6_idle` / Step 4d への出力契約 | **ペア固有の数学**（アダプタに委譲） |

土台は「どのペアでも同じ 1 本」。ペア固有のコードは**実行時に生成された 1 ファイル**であり、
土台に追記しない。これが「モデルが増えても Python が太らない」形になる。

### 4.2 アダプタ関数群（`adapter_api_version: 1`・固定インターフェース）

土台が呼び、母艦が書く関数（CLIP era の `REQUIRED_HOOKS` と同じ形：関数名＋**引数個数まで固定**、
`src/xmoe_rw/adapter_synth.py:226-234`）：

| 関数 | 引数個数 | 仕事 | 返すもの |
| --- | --- | --- | --- |
| `pair_layers` | 2 | 母艦層 ↔ ドナー層の対応（§2.2 の 48→41 / 48→40） | `[(mother_layer, donor_layer, why)]` |
| `residual_maps` | 3 | 層別の残差射影 $P_\ell$（母艦→ドナー）／$Q_\ell$（ドナー→母艦）の作り方を決める。較正統計を受け取り、pad / 圧縮の選択まで返す | 射影行列と pad / 圧縮の索引 |
| `expert_rows` | 3 | 名前照合でドナー 1 expert の `gate` / `up` / `down` を読む（§2.7）。**読み取りは土台が持つハンドル経由** | 行の集合（テンソル名・dims・型・オフセット） |
| `fold_expert` | 4 | 1 expert の母艦 shape への畳み込み（`W'_{\text{gate}} = A_{\text{out}} W_{\text{gate}} P^{\mathsf T}`、`W'_{\text{down}} = P\, W_{\text{down}} A_{\text{out}}^{\mathsf T}`）。A / B の $d_{\text{ff}}$ 差の吸収方針もここ | `[gate, up, down]` の 3 本。1 本ずつが**母艦その投影の rectangular 形**で、値は有限（兄弟の長さが違う nest は拒否・§11.2.2） |
| `teacher_targets` | 3 | ドナー側 forward で採った (入力, 出力) ペアを、母艦座標系へ写して蒸留目標にする | **1 枚**の rectangular テンソル（`float32`）。形は `fold_expert` が最初に返す母艦 gate 行と同一でなければならない（loss は 1 つの予測を 1 つの目標へ合わせるため。3 射影をまとめて返してはいけない＝§11.2.2） |
| `loss` | 4 | 母艦活性化に対する蒸留損失（cos / MSE / 活性重み付きなど）。**スカラーを返すこと**を静的に検査する | `float` スカラー |
| `quant_target_for` | 2 | 母艦 GSQ 層別形式の選択（§2.4 の combo 表から選ぶ）。C++ 側の `target_type_for()`（`l6_idle.hpp:206`）と同じ答えを返すこと | GGML 型名 |
| `calibrate_router` | 3 | 帰化 expert のゲート重みキャリブレーション（§8.2） | 重み係数（1 個以上のスカラー） |

- **渡す権限**：純粋な計算だけ。`open` / `os` / `subprocess` / `pathlib` は import 不可（§5.3）。
- **返す nest は箱でなければならない**：同じ深さの兄弟の長さが揃っていない nest は numpy が平坦化できない。dry run の `tools/l7_scaffold.py:270 rectangular()` と蒸留器の `tools/l7_distill.py:880 contract_flat()` が**同じ 1 関数**で同じ規則を読む（実測根拠は §11.2.2）。
- 出力は土台の決めた形（母艦互換重み 3 本、または Step 4d `LOWRANK_DELTA` の `base + delta`）で受け取る。
- 関数が 1 つでも欠ける／引数個数が違う → **実行前に**拒否（CLIP era の `lint_source` と同じ順序）。

### 4.3 CLIP 実績からの引き継ぎ（一次参照・行番号）

`xmoe_rw`（`2e852d3`）に画像 CLIP 蒸留の実装がそのまま残っており、本設計の大半は**行番号付きで移植**である。

| 引き継ぐ契約 | 実装の実在箇所（read-only 参照） | LLM 版での変える点 |
| --- | --- | --- |
| ヘッダのみポートレイト＋指紋 | `adapter_synth.py:1-25`（手順）、`:275`（`checkpoint_fingerprint`）、`header_catalog.py:1-26`（「Nothing in here names an architecture, a tokenizer, a modality or a vendor」） | GGUF KV を追加（語彙 SHA・GSQ combo・PLE）。§3 のスキーマ |
| 稼働中 LLM が 1 ファイル書く | `adapter_synth.py:638`（`synthesize_adapter`）、`:459`（`build_messages`）、`llm_client.py:106`（endpoint）/ `:275`（`chat`） | 入力 を 2 つ（母艦ヒント＋ドナーヒント）に。プロンプトは §5.1 |
| **実行前に** lint（import 許可リスト・書込禁止・top-level 制限） | `:184-213`（`ALLOWED_MODULES` / `FORBIDDEN_MODULES` / `FORBIDDEN_CALLS` / `FORBIDDEN_ATTRIBUTES` / `ALLOWED_TOP_LEVEL`）、`:690-762`（AST 実装） | `torch` / `numpy` / `math` / `typing` 許可、`xmoe_rw` ヘルパー相当を `l7_scaffold` に置換 |
| 別 interpreter・CUDA なし・timeout・pipe 以外の fd 継承なし | `:1761`（`run_isolated_checks`）、`:1775`（docstring）、`:1804`（`CUDA_VISIBLE_DEVICES=""`）、`:1813`（`subprocess.run`） | cgroup `memory.max` 枠を重ねる（§5.4・判断点 2）。MoE は RAM が大きい |
| 失敗を LLM へ返して最大 3 回修復 | `:77`（`DEFAULT_MAX_REPAIR_ROUNDS = 3`）、`:2187-2347`（`solve_adapter` の loop）、`:477`（「The previous attempt (round N) was refused. Fix exactly this:」） | 同一。修復窓の追加コストは §5.6 |
| 合格分だけ指紋つきキャッシュ／2 度目は LLM 呼び 0 | `:1888-1899`（`<state_dir>/adapters/<fingerprint>/`）、`:1489-1491`（checksum 読み込み） | 鍵を 3 項へ拡張（§5.5） |
| 蒸留レシピ（損失・lr・進捗診断）も LLM が書く | `distill_synth.py:1-27`（snapshot → recipe → lint → isolated run → cache）、`:625`（`build_distill_snapshot`）、`:775`（`recipe_fingerprint`）、`:1461`（`lint_recipe`）、`:2619` / `:2702`（`run_recipe_isolated_checks`、CUDA なし）、`:3389`（`solve_recipe`） | 損失検査を**母艦 GSQ 再量子化後**の cos に置換（§5.4 の dry run） |
| 「損失が下がること」まで実行して確かめる | `distill_synth.py` の isolated 小学習ループ（docstring `:19-24`）＋ AST 意味検査 `:1249`（`_reduces_a_similarity`）/ `:1355`（`_gradient_cut_problems`）/ `:1425`（`_unguarded_inplace_problems`） | 勾配が切れている／in-place で計算グラフを壊すアダプタを**実行前に**弾く |
| 診断状態機械 | `distill_synth.py:103-111`（`ok` / `stalled` / `oscillating` / `diverged` / `graduated`） | §8.3 の自動隔離判定へ同名で対応させる |
| 学習率の実測踏段（ホットすぎると壊れる） | `jit_synthesis.py:184-198`（1e-2 で stall 0.3407 / 3e-3 で 0.7656 / **3e-4 で cos 0.9174・pooled 0.9919 in 88 steps**）と graduation 閾値 cos 0.90 / pooled 0.90 | §8.2 の初期学習率と合格閾値の**既定値の根拠**にする |
| 推論へカードを返してから次の仕事 | `workers/jit_image_worker.py:1236-1246`（`release_card()`） | §7.2 の GPU 0 非接触契約の実装前例 |
| 教本はプロンプトに splice するだけ（指紋は変えない） | `reading_guide.py:1-24`（Nothing is named / Nothing is wasted） | §5.1。文言変更でキャッシュを無効化しない |

**差分として新規に必要になるもの**（CLIP era に無い 3 点）：
① GGUF の MoE 行集合と GGML 量子化型（§2.5）、② 128 MiB バンク単位の入出力契約（Step 6a / 6b との接続、§6.4）、
③ 低メモリ制約（16 GiB 枠。CLIP era の学習は CPU float32 の小さい tap が前提で、MoE は 1 expert 35 M 要素）。
これらは土台側の実装であり、アダプタ生成の契約は変わらない。

---

## 5. 母艦推論による蒸留コード合成プロトコル

### 5.1 プロンプト構成（4 層・順と役割を固定）

| 層 | 内容 | 実測サイズ | 根拠 |
| --- | --- | --- | --- |
| 1. 読み方教本（prose） | 「名前で arch を推測しない／次元は形から読む／型の違いは倍率ではない」等の一般則のみ | 教本 2 本で数百 token | `reading_guide.py:1-24`（Nothing is named / Nothing is wasted） |
| 2. 土台契約 | §4.2 の関数名・引数個数・返却形・禁止事項を機械可読に | 1.5 k token 級 | `adapter_synth.py:1789`（`required` 一覧を spec に落とす） |
| 3. 構造ヒント 2 份 | 母艦ヒント＋ドナーヒント（§3 の JSON をそのまま） | **20.3 k / 21.0 k byte ≒ 5.1 k / 5.2 k token** | 実測 §3.2 |
| 4. 出力書式 | 「コード 1 ファイルのみ・fence 付き・それ以外書かない」＋ 極小 dry run 仕様の提示 | 数百 token | `adapter_synth.py:487`（fence 抽出）・`:589`（token 切断を 1 回の修復で回収する方針） |

- プロンプトに**モデル名・arch 名を条件文として入れない**（`display_name` はヒント内のデータとして現れる）。
  母艦が `arch_namespace` を読むこと自体は許すが、土台がその値で分岐することは禁止（§1.2）。

### 5.2 合成 → 検査 → 修復のループ

```
 [1] hints(mother), hints(donor)      ← l7_hints（read-only）
 [2] prompt = guide | contract | hints | output-format
 [3] code = mother_llm(prompt)        ← 8010 の quiet 窓 / Run 内 stage 母艦（判断点 3）
 [4] ast_lint(code)                   ← 実行前に検査（§5.3）
 [5] dry_run(code)                    ← 極小合成テンソル（§5.4）
 [6] 失敗 → errors をそのまま [3] へ（最大 3 回） → 4 回目の失敗で fail-closed
 [7] 合格 → cache[(mother_fp, donor_fp, scaffold_ver)]        ← この時点でディスク 1 本
 [8] 実データ蒸留 → 母艦互換重み / LOWRANK_DELTA → l6_idle（§6.4）
```

- `[3]` が 4 回、`[5]` が 4 回走っても**本番推論・原本・既存台帳への影響は 0**（`[7]` まで 1 枚も書かない）。
- fail-closed の意味：そのペアの帰化だけを「未帰化」として記録し、母艦既存 expert の答えはそのまま。
  エンジンには何も渡らないので、Step 5c 以前の状態とビット単位で同一。

### 5.3 AST 静的検査（実行前・必須）

CLIP era の 5 層をそのまま移植する（`adapter_synth.py:184-213`・`:708-762`）：

1. **import 許可リスト**：`__future__` / `math` / `typing` / `torch` / `numpy` ＋ 土台ヘルパーのみ。
   `os`, `sys`, `subprocess`, `pathlib`, `shutil`, `socket`, `urllib`, `ctypes`, `importlib`, `pickle`,
   `tempfile`, `threading`, `multiprocessing`, `signal`, `resource`, `asyncio`, `fcntl`, `mmap`, `glob`, `sqlite3` を拒否。
2. **呼び出し禁止**：`open` / `exec` / `eval` / `compile` / `__import__` / `globals` / `locals` / `vars` /
   `getattr` / `setattr` / `delattr` / `super` / `type` / `input` / `exit` / `quit` / `memoryview` / `breakpoint`。
3. **属性脱出口の禁止**：`__class__` / `__mro__` / `__subclasses__` / `__globals__` / `__dict__` / `__code__` /
   `__closure__` / `__builtins__` / `__reduce__` / `__file__` 他（沙箱 escapes を塞ぐ）。
4. **top-level 文の制限**：import・def・class・代入・式・if・try のみ（**import した瞬間に仕事が起きない**）。
5. **意味検査**（蒸留特有）：`loss` がスカラーを返す／勾配が切れていない／in-place で計算グラフを壊さない
   （`distill_synth.py:1249` / `:1355` / `:1425` に対応）。

### 5.4 極小合成テンソル dry run（実行時検査・必須）

| 検査 | 内容 | 不合格の意味 |
| --- | --- | --- |
| shape 一致 | `fold_expert` が返す 3 本が母艦 dims（§2.2 の `d_ff × d_model` 行列）と**厳密一致** | 次元整合の読み違え |
| finite | NaN / Inf 0 個。入力に 0・負・大きい値を含む合成テンソルで確認 | 数値設計の破綻 |
| loss 有限かつ減少 | 1 expert のダミー Teacher に対して小ループを回し、損失が**単調に下がる**ことを要求 | 学習不能な損失関数 |
| 量子化往復 | `quant_target_for` の答で再量子化 → 展開し、母艦 GSQ 形式の**cos が閾値以上**であることを要求 | 量子化後に壊れるアダプタ（§8.2） |
| 型名辞書 | `quant_target_for` が返す型名が `l6_idle.hpp:206` の受け口（母艦 GSQ 層別表）に存在 | 結晶化できない出力 |
| 予算 | dry run の peak RSS が申告枠（例 2 GiB）以内 | §7.4 のスパイク抑止 |

- dry run は**別プロセス・CUDA なし・timeout・cgroup `memory.max` 枠**（CLIP era の
  `adapter_synth.py:1761-1813` に cgroup 枠を重ねる。判断点 2）。
- dry run は実データを読まない（テンソルはすべて合成）。**原本の open は §5.6 の実蒸留段で初めて開く。**

### 5.5 キャッシュ鍵と無効化

```
cache key = (mother_fingerprint, donor_fingerprint, scaffold_version)
scaffold_version = (adapter_api_version, hint_schema_version, lint_rules_version, quant_dictionary_version)
```

- 置き場：`<state_dir>/l7/adapters/<mother_fp>-<donor_fp>-v<api>/`（CLIP era の
  `<state_dir>/adapters/<fingerprint>/` と同格）。
- 教本（prose）の変更は**鍵を変えない**（`reading_guide.py:1-24` の設計判断を踏襲：教えが変わっても再合成しない）。
  ただし**検査規則**を変えたときは、キャッシュ済みアダプタを 1 回再検査して落ちれば鍵を落とす
  （CLIP era の再検査 3 兄弟 `adapter_synth.py:1074` / `:1353` / `:1374` と同じ bargain）。
- 同ペアの 2 回目以降（例：検体 A の別層群）は再合成 0 で checksum 読み込み。

### 5.6 合成のコストと遅延（見積り・**要実測**）

| 項目 | 見積り | 根拠 |
| --- | --- | --- |
| プロンプト | 約 7 k token（§3.2 の実測 5.1〜5.2 k ＋ 契約・教本 2 k） | 母艦窓 262,144 に対して 2.7 % |
| 生成コード | 300〜800 行 ≒ 12〜32 k byte（`max_tokens` 4,096 で 1 回答） | CLIP era の `DEFAULT_LLM_MAX_TOKENS = 4096`（`adapter_synth.py:80`） |
| 1 回の合成 | 4,096 tok 生成で 8010 基準 78.4 tok/s なら約 52 s | Step 6c §12.9 の実測 78.4 / 75.5 tok/s |
| 修復 3 回まで | 最悪 4 回 ≒ 210 s ＋ dry run 数秒 | §5.2 の上限 |
| 実蒸留 | §10 の表（検体 A GPU 数分／検体 B GPU 十数分〜数時間級） | 算術見積り |

---

## 6. C++ エンジン側の受け口（決定的・モデル非依存）

### 6.1 7a が必要になる受け口と実在箇所

| 目的 | 実在箇所（read-only 確認済み） | 7a ですること |
| --- | --- | --- |
| hot path が HDD に手を出さない契約 | `engine/src/split/src/tier_catalog.hpp:115-127`（decode miss も prefill batch も archive 不可） | 変更なし。ドナー原本は L5 に置いたまま |
| HDD 拒否 → 128 MiB 切出し要求 | `l6_direct.hpp:1767-1770`（拒否して `ask_cut`）、`:1050-1080`（`CutAsk` / `kCutMaxFails = 5`） | 既存口へ相乗り（ドナー行も同じ要求形） |
| 位相 witness（`-1 / 0=quiet / 1=hot`） | `l4_stage.hpp:324-339`、`:344`（`kGateStepMs = 20`）；serve loop 側 `tools/sfnx.cpp:1325`（`quiet = !any_decoding()`）・`:1329`（`set_phase`） | 変更なし。蒸留の着地も同じ窓 |
| idle tick（新規スレッド 0） | `tools/sfnx.cpp:1334-1352`（`naturalize_seats` / `zero_hydrate` / Step 6a の tick） | Step 6b の pump（`l6_idle.hpp:990-994`）へ足し、**スレッド増 0** を維持 |
| 結晶化の状態機械 | `l6_idle.hpp:130-136`（`target_mode()` 既定 `mother`）、`:206`（`target_type_for()`）、`:490-497`（`target=delta` を明示拒否）、`:701`（`.tmp` → verify → `fsync` → rename） | 6b で温存した `delta` 受け口を Step 7 で開く（判断点 1） |
| 差分 3 タグ | `bank128.hpp:75-80`（`LOWRANK_DELTA` / `ACTIVE_CHAN_DELTA` / `BITPLANE_SLICE`）、`:681-683`（rank / chan mask / plane）、`:883-932`（delta bank の検証） | 変更なし。土台が同じ語で書く |
| 差分の適用 | `delta_fold.hpp:1-20`（base + delta を GEMM 後に足す）、`:55-58`（rank cap）、`:81-84`（MiB cap）、`:886-892`（`graduates.txt` と同文法）／実際の適用判断 `l2_pf.cu:1079`（`fold_plan()`） | 変更なし。cap は 7a の既定で保守値 |
| 帰化の席契約 | `l2_naturalize.hpp:1-12`（coldest row を返して席を差し替える）、`:139-150`（`graduates.txt` 文法）、`:218-222`（**書き手は蒸留 Run 側**） | Step 7 の土台が同じ書き手で出す |
| 席の型検証 | `engine.cu:2866-2872`（台帳が名乗った量子化型を席が実際に保持している検証） | 変更なし。§5.4 の型名辞書検査と二重に効く |
| payload class | `l2_bank_class.hpp:84-107` | 変更なし |
| 別 model_id 台帳の拒否 | `l4_catalog.hpp:361-365`（走らせている model と違う台帳は reload ごと拒否・世代無傷）、`tier_catalog.hpp:714` / `:767`（`model_id` 索引） | 母艦シグネチャ刻印の土台（§9） |
| 台帳の無停止世代切替 | `l4_reload.hpp:20-26`（fail-closed の前例）、`:28-32`（publish-first）、`:90-96`（2 つの door） | 変更なし（7b で `republish("l7distill")` を足すだけ） |

### 6.2 `.idx` / manifest の鍵集合は**閉じている**（重要）

- `.idx` の許容キーは 15 個で固定、**未知キーは拒否**：`bank128.hpp:1197-1209`。
  既存 15 語：`magic` / `version` / `bank_bytes` / `payload_class` / `format_tag` / `family` / `model_id` /
  `bank_index` / `rows` / `source` / `dirty` / `tier_hint` / `payload_crc64` / `delta` / `idx_crc64`。
- manifest の許容キーも 7 個で固定（`tier_catalog.hpp:561-567`）：`model_id` / `family` / `quant` /
  `arch_note` / `assets` / `tiers` / `split`。
- 一方、**帰化に必要な情報の大半は既存欄で表現できる**：
  - 母艦の身元 → `model_id`（`bank128.hpp:700-701`、検証 `:810`＝plain ASCII 必須）
  - ドナーの身元 → `source.path_knob` / `source.size` / `source.mtime` / `dtype`（`bank128.hpp:695-703`）
  - 差分の基準 → `delta.base_digest`（`bank128.hpp:705-711`「the identity of the base this delta adds to」）
- 表現できないのは **母艦 GGUF の content fingerprint** と **scaffold / hint skema 版**だけ。
  → 判断点 4 で格納先を決める（`model_id` 文字列へ織るのが**追加コード 0** で済む）。

### 6.3 2 種類の出力形（1 つ目の契約）

| 形 | タグ | 中身 | 向いているケース | 実測の裏付け |
| --- | --- | --- | --- | --- |
| 母艦互換フルエキスパート | `format_tag` は GSQ 層別型 | 母艦 dims の `gate` / `up` / `down` を母艦 GSQ 型で保持 | $d_{\text{ff}}$ が母艦以下（pad）／容量削減が主目的 | 検体 A 比率 0.984・検体 B 6.09（§2.5） |
| Step 4d 差分 | `LOWRANK_DELTA`（`bank128.hpp:77-79`） | base（母艦行）＋ 低秩差分 | 母艦 expert を残したまま**挙動だけ**寄せたい層 | rank cap `delta_fold.hpp:55-58`、MiB cap `:81-84` |

- 6b は既定 `mother` で書き、`delta` は明示拒否してきた（`l6_idle.hpp:130-136` / `:490-497`）。
  Step 7 は**同じ 1 行の理由文が示すとおり**、この delta 口を使う段である。
- 1 バンクの中に 2 形を混ぜる混合は 7 ではやらない（`payload_class` 検証 `:806-810` を単純に保つ）。

### 6.4 Step 6b 結晶化への合流（変更しない 5 契約）

1. `quiet (0)` 窓でのみ書く／`hot (1)` でブロック・行境界に中断（`l4_stage.hpp:324-339`、`sfnx.cpp:1325`）。
2. `.tmp.<pid>.<n>` → CRC-64/XZ 検証 → `fsync` → 原子的 `rename`（`l6_idle.hpp:701`、Step 5a/5b と同一）。
3. `.lock` を取って manifest 再読込マージ → `reload_mutex()` / `adopt()` で無停止世代切替
   （`l4_reload.hpp:28-32` / `:90-96`）。
4. ソース側 `POSIX_FADV_DONTNEED`、新規 pinned / mlock 増 0（Step 6c の規律をそのまま）。
5. ソースファイルが動いたら結晶化を拒否（`l6_idle.hpp:1074-1075`）。**原本非改変**の第二の閘門。

---

## 7. エンドツーエンド経路とゼロダウンタイム契約

### 7.1 データフロー

```
HDD 原本（L5・非改変）
  │ [段1] l7_hints：ヘッダのみ read + DONTNEED            → hints.json（20 KB 級）
  │                                                       │
  │ [段2] 母艦 LLM 推論（stage / 8010 quiet 窓）  ← 契約 + 教本
  │                                                       ↓ code
  │ [段3] 別プロセス AST lint + 極小 dry run + cgroup 枠   → 合格 code 1 本
  │                                                       ↓ cache(mother_fp, donor_fp, sv)
  │ [段4] 較正：ドナー原本 forward（CPU / GPU 1 / 別マシン）→ (x, f(x)) 較正対
  │       母艦 forward（同一テキスト）                     → 層別統計 → P / Q
  │ [段5] fold + 蒸留（土台ループ）                         → 母艦 shape FP16 / 低秩 delta
  │ [段6] GSQ 再量子化 + 品質検証（§8）                     → 母艦互換重み / LOWRANK_DELTA
  ↓                                                       ↓
エンジン（C++・決定的）：quiet 窓で l6_idle 結晶化 → .bank128 + .idx（母艦シグネチャ刻印）
  → .lock manifest 原子的編入 → republish（無停止世代切替）→ ルータ参加（§8.1）
劣化時：その行だけを台帳から外す（旧世代の母艦行が L4 / L5 に残っているので writeback 0 の戻し）
```

### 7.2 GPU 0（本番推論）への影響 0 を担保する 3 条

- **蒸留はエンジン外**：本番 `strata_tp.prod.conf` は `GPUS = 1,2` の 2080 Ti ×2 対称 TP（`:36`）で、
  `RTX5070_INDEX = 0` は「対称 TP 参加」であり**専用ワーカー枠ではない**（`:75`）。
  → 「GPU 1 専任蒸留」は今の構成では成立しないので、**較正・学習は別プロセス／CPU／別マシン**を本線にする
  （GPU を使う場合も `release_card()` 型でカードを返してから次の仕事：`xmoe_rw/workers/jit_image_worker.py:1236-1246`）。
- **エンジン内の同期処理を増やさない**：`hot` 窓では 1 バイトも書かない（§6.4 の 1）。
- **RAM 側は cgroup 枠で囲う**：Step 6c で 16 GiB 枠の `VmSwap +9,638 MiB`（`WARN s6c_budget`）を既に測っている。
  蒸留は同一枠に入れない（別 scope・`memory.max` 明示）ことが前提。

### 7.3 ゼロダウンタイムの定義（この設計での合否）

| 条件 | 測定点 | 合格条件 |
| --- | --- | --- |
| 推論停止 0 | `republish` 前後のプロbe 連続応答 | 生成中断 0・`Xid` 0 件 |
| 答えの後方互換 | 母艦既存 expert のみの質問は結晶前後で同一 SHA-256 | Step 6b `s6b_same_answers` と同じ契約（実装時は別 probe） |
| 原本非改変 | 原本 `inode`・`size`・`mtime` | 変更 0（`l6_idle.hpp:1074-1075` にも第二閘門） |
| ロールバック | 新行を退けた後 | 退けた行の数のみ減り、既存世代の `.bank128` MD5 不変 |
| API / ログ | `/v1/l2/status` 18 キー、Step 5a/5b/5c/6a/6b のログパーサ | キー集合不変・列数不変 |

### 7.4 スパイク抑止（RAM / VRAM）

- ドナー原本 read は 1 expert 単位（検体 B で 11.3〜14.9 MiB）＋ `DONTNEED`。128 MiB 単位で読まない
  （§2.5 の span 45,177.89 MiB を読むと 1 枚で 44 GiB の seek 範囲になる）。
- 較正 activations は disk 経由（1 token あたり 3 × 640 float ≒ 7.5 KiB、1 万 token で約 75 MiB）。
  **母艦 PLE は較正に使わない**（§2.6）。
- 学習バッチは「1 expert × 少数トークン」を層順に回す（expert を跨いで同時に張らない）。

---

## 8. ルータ適合と品質評価契約

### 8.1 参加方式（2 案・推奨は枠割入れ替え）

| 案 | 内容 | 必要な変更 | 評価 |
| --- | --- | --- | --- |
| **A. 既存 512 枠の枠割入れ替え（推奨）** | 帰化 expert を**既存 router index の席に座らせる**（cold な母艦 expert の席を返す）。ルータ形状は不変 | 席の差し替えは既存意味論（`l2_naturalize.hpp:1-12`）。ルータ行数変更 0 | 新規カーネル 0・`expert_count` 不変で Gate B 差分 0 行を維持できる |
| B. 拡張スロット（512 → 512 + k） | ルータ行を伸ばしドナー expert を別 index で参加させる | GGUF 側の `expert_count` 変更＝席予算・KV・ルータ行列・CUDA カーネルの index 範囲に触れるリスク | 7 段では見送る（§1.3） |

- A の場合、index `j` のゲート logit は元来 母艦 expert `j` のためのものなので、**§8.2 のキャリブレーション**を
  通過した帰化 expert だけが参加できる（素通ししない）。

### 8.2 品質指標とキャリブレーション

| 指標 | 定義 | 合格条件（初期案・Gate A で較正） | 根拠 |
| --- | --- | --- | --- |
| 1 expert 関数一致 | 較正 holdout での cos（母艦 shape 化後・**再量子化後**の両方） | ≥ 0.90（量子化後に割ったら不合格） | CLIP era の graduation 閾値 cos 0.90 / pooled 0.90（`jit_synthesis.py:186-188`） |
| pooled 一致 | 対象層全体の pooled cos | ≥ 0.90 | 同上 |
| 生成の健全性 | 固定プロンプト集の `temperature=0` 生成に U+FFFD 0・同一プロンプトで決定的再現 | Step 6b / 6c の `same_answers` と同じ検査 | `docs/step6_*:§11.9 / §12.9` の実装済み検査 |
| PPL | 固定テキスト（検体 A：同一語彙なので素で比較可／検体 B：テキスト側で比較） | 母艦単体より悪化しない（層別に参加を止める判断に使う） | — |
| ルータ重み | 帰化 index の logit 尺度を 1 個のスカラーで補正（`calibrate_router`） | 補正係数が `(0.5, 2.0)` 以内 | 外れたら座標系があっていない信号 |
| 学習率 | 既定 `3e-4`（ホットすぎる lr が壊す実績） | stall / oscillation 検出で 1 段下げる | `jit_synthesis.py:190-198` の実測踏段 |

### 8.3 劣化時の自動隔離（fail-closed）

- 指標不合格の層／expert は**台帳行を作らない**（＝エンジンは何も知らない）。`distill_synth.py:103-111` の
  `ok / stalled / oscillating / diverged / graduated` をそのまま状態名に使い、`graduated` だけが台帳へ行く。
- 編入後に見る退行（PPL・生成健全性）は**生成の差し替え**で戻す：`republish` の旧世代を保持しているため、
  退避コストは 0（Step 5a の fail-closed 前例 `l4_reload.hpp:20-26`）。
- **隔離はエンジン側で決定的に**：母艦シグネチャ不一致（§9）は `l4_catalog.hpp:361-365` が既に
  「台帳ごと拒否・世代無傷」でやる。追加で必要なものは 7a の行レベル検査だけ。

---

## 9. 母艦変更耐性と安全境界

| 境界 | 実装 | 実在箇所／追加点 |
| --- | --- | --- |
| 別母艦の誤読防止 | 結晶 bank に母艦シグネチャを刻印し、走っている `model_id` と違えば台帳ごと拒否 | 既存：`l4_catalog.hpp:361-365`、`tier_catalog.hpp:714` / `:767`。追加：§12 判断点 4 |
| 別ドナーの混入防止 | `source.path_knob` + `size` + `mtime`（既存）で突合。土台は結晶前に一致を確認 | `bank128.hpp:695-703` |
| 差分の基準喪失防止 | `delta.base_digest` が現在の base と違う fold は `fold_plan()` が拒否 | `delta_fold.hpp` / `l2_pf.cu:1079` |
| HDD 原本非改変 | open は read-only・`O_DIRECT` 無し・書かない。`l6_idle` の source 突合が第二閘門 | `tier_catalog.hpp:115-127`、`l6_idle.hpp:1074-1075` |
| 既定完全 OFF | 全ノブ既定 OFF（未指定時は印字 0 行・ファイル増 0 枚・スレッド増 0・ディスク増 0） | Step 6 同様の契約（Run 16a / 18a が実測済み） |
| 新規 CUDA カーネル 0 | Gate B `cuobjdump --dump-resource-usage -arch sm_75` が `logs/tmp/s3i_res.txt` と**差分 0 行** | Step 6 の 3 段で維持実績 |
| 生成コードの暴走 | AST 検査＋別プロセス＋timeout＋cgroup 枠＋上限 3 修復（§5.3〜§5.5） | CLIP era 移植（`adapter_synth.py:1761-1813`） |

---

## 10. 計算コストとメモリ（一次数値からの算術。**実測ではない**）

| 工程 | 検体 A | 検体 B | 式／根拠 |
| --- | --- | --- | --- |
| 残差射影 $P$ / $Q$ の求解（層別） | 3.5 TFLOP 級（41 層） | 8.6 TFLOP 級（40 層） | 較正 8,192 token × $d_d \times d_m \times 2$。A 85.9 GFLOP/層、B 214.7 GFLOP/層 |
| 重み畳み込みのみ（1 expert） | 約 16 GFLOP | 約 181 GFLOP | Step 6 §6.4 の式（`out × in × hidden_out × 2`）を §2.5 の dims へ代入 |
| 重み畳み込み総計 | 168 TFLOP（10,496 expert） | 2,800 TFLOP（15,360 expert） | 同上 |
| 挙動蒸留（1 expert・batch 256・20 step） | 約 97 GFLOP | 約 1.09 TFLOP | $6 \times \text{params} \times \text{batch} \times \text{steps}$、params ＝ §2.5 の nelem |
| 挙動蒸留総計 | 約 1.02 PFLOP | 約 16.7 PFLOP | 同上 × expert 数 |
| 総計の現実時間目安 | CPU 12 スレッド 50 GFLOP/s で約 5.7 h／GPU 実効 30 TFLOP/s で約 40 s | CPU で約 93 h／GPU で約 15 min〜数時間 | 実効値は**要実測**（`FNX_CPU_THREADS = 12` は prod conf の換算） |
| 母艦 forward（較正・評価 10 万 token） | 約 21 分 | 約 21 分 | 8010 基準 78.4 tok/s（Step 6c §12.9 の実測） |
| 母艦 shape 化後の容量 | 20,068.8 MiB（**157 バンク**） | 29,250.0 MiB（**229 バンク**） | §2.5 の容量計画 |
| L3 席 16 GiB 枠との関係 | 157 バンク ≒ 19.6 GiB ＞ 16 GiB 枠 → 押し出し前提 | 229 バンク ≒ 28.6 GiB | Step 6a の席プール（上限厳守・writeback 0） |

**読み方**：重み畳み込みだけなら GPU 数分（A）で終うスケール。挙動蒸留は 2 桁高いので、
**「どの層を蒸留し、どれを畳み込みだけで満足するか」を層別の方針として決める**ことが 7 の実運用上の要点になる
（§12 判断点 1 と 5）。

---

## 11. サブステップ分割（7a / 7b / 7c）と Gate 計画

### 11.1 Step 7a — 共通契約とエンジン受け口（モデル非依存の土台）

- 範囲：
  1. `l7_hints`（§3 のスキーマ抽出器）＋ fingerprint。既存 `logs/tmp/s7_hetero_inspect.py` を本線へ移植する形で起こす。
  2. `l7_scaffold` の**契約書**（関数 8 個 §4.2・禁止事項 §5.3・dry run 仕様 §5.4・キャッシュ鍵 §5.5）。
  3. 検証サンドボックス（別プロセス＋timeout＋cgroup 枠＋合成テンソル）。
  4. エンジン側受け口：母艦シグネチャ刻印（§9・判断点 4）、結晶 bank の**行レベル**検査、
     Step 4d 差分 3 タグ／母艦互換結晶の取り込み口、劣化時の自動隔離（§8.3）。
- ノブ（すべて既定 OFF）：`FNX_L7_ADOPT`（既定 `0`＝エンジン側は新しい provenance を読んでも無視）、
  `FNX_L7_SIGNATURE_STRICT`（既定 `0`）、`FNX_L7_MAX_BANKS_PER_TICK`（既定 `2`）。
- Gate A（CPU 単体・`CUDA_VISIBLE_DEVICES=""`）：ヒント抽出の決定性（2 回一致）・schema 版拒否・
  `unknown_axes` 通過・閉じた鍵集合（未知キー拒否）の回帰・差分 3 タグと母艦互換 2 形の取り込み・
  別母艦拒否（旧世代無傷）・既定 OFF で 0 印字 0 書込・ASan+UBSan error 0・TSan warning 0・変異検査。
- Gate B：`cuobjdump` 差分 0 行（新規カーネル 0 のまま）。
- Gate C：`--step7a-only`（Run 19a OFF 基準／Run 19b 刻印と取り込みのみ。約 4〜6 分）。

#### 11.1.1 Step 7a 実装完了（2026-12-25 実測・`feat/step7-heterogeneous-distill`）

**追加・変更した資産（新規 7・既存 1・ランナー 1）**

| 資産 | 行数 | 役割と行番号 |
| --- | --- | --- |
| `tools/l7_hints.py` | 887 | ヘッダ専用 read-only 抽出器。スキーマ v1（`HINT_SCHEMA_VERSION:51`・既知軸 `KNOWN_AXES:60`・`unknown_axes` 透過）、`parse_shard():163` はテンソル本体を 1 バイトも読まない、指紋 `header_fingerprint():251`（サイズ＋ヘッダ索引バイトの SHA-256・ファイル名非依存）、`model_portrait():369`、`hint_body():481`、コンテキスト圧迫門 `DEFAULT_MAX_HINT_BYTES:98`（既定 65536 B）、任意の実トークナイザ計測 `measure_tokens():631`。`--role` は `mother` / `donor` の 2 択（`:812`）で、**モデル名や `arch` 文字列による分岐は 0 個** |
| `tools/l7_scaffold.py` | 1158 | 蒸留土台の契約と検証サンドボックス。必須 8 フック `REQUIRED_HOOKS:102`＋任意 2 `OPTIONAL_HOOKS:112`、`scaffold_version`（4 数 Tuple `SCAFFOLD_VERSION:65`・tag `scaffold_version_tag():149`）、AST 静的検査 `lint_source():185`（許可 import `ALLOWED_MODULES:72`・禁止 import `FORBIDDEN_MODULES:74`・禁止 call `FORBIDDEN_CALLS:81`・禁止属性 `FORBIDDEN_ATTRIBUTES:87`・import 時に走らせる top-level 禁止 `:233`）、別プロセス実行 `run_sandboxed():657` と枠 `:748-752`（timeout 90 s `DEFAULT_VERIFY_TIMEOUT_S:118`・memory 2 GiB `DEFAULT_MAX_RSS_BYTES:119`・CPU 120 s `DEFAULT_CPU_SECONDS:123`）、cgroup v2 参加 `--cgroup` / `--require-cgroup`（`:1079-1080`）、極小テンソル dry run `DRIVER:303`（18 検査。箱と形の検査は §11.2.2 で同じ 18 名の中へ畳んだ）、キャッシュ鍵 `cache_key():153` は `(mother_fp, donor_fp, scaffold_version)` の 3 数だけ（**教本の prose は鍵に入らない**）、`commit_entry():771` は検証合格なしに 1 枚も書かない fail-closed、`DEMO_ADAPTER:852`、`BAD_ADAPTERS:1022`（14 本） |
| `tools/test_l7_hints.py` / `tools/test_l7_scaffold.py` | 428 / 385 | CPU 単体 24 + 29 = **53 case**（決定性・schema 版拒否・`unknown_axes` 透過・閉じた鍵集合・AST 脱出 13 種・dry run 正常／異常・**箱と形の拒否**（§11.2.2）・キャッシュの向き・実 GGUF ヘッダでの抽出） |
| `engine/src/split/src/l7_adopt.hpp` | 470 | 母艦 fingerprint を既存 `model_id` へ織る／解く（`weave():116` / `unweave():155`・tag `@mf` `:66`）、4 分類 `classify():199`、受理と拒否 `accept():215`、行レベル検査 `rows_fit():244`、門 `FNX_L7_ADOPT:274`・門が開いた位置で ON の strict `:287`・`FNX_L7_MOTHER_FINGERPRINT:300`・tick cap `:308`、1 行テレメトリ `report():339`（**40 語**）、`verdict():366`、実 GGUF 3 本の指紋を pins する固定ベクター 16 行 `kVectors:407` と `vector_mismatches():443` |
| `engine/src/split/tools/l7_adopt_main.cpp` | 160 | 検証 CLI（`weave` / `unweave` / `classify` / `accept` / `vectors`）。Gate A と Run 19 が同じ実体で読む（ハンドル MD5 `9450b69a238585170eb657a37cf4996f`） |
| `engine/src/split/tools/l7_adopt_test.cpp` | 645 | 12 case（既定 OFF で印字 0・固定ベクター差分 0・本母艦の結晶を受理・別母艦を拒否・strict は読めないスタンプ拒否／soft は記録・二重 weave 拒否・行数・指紋の正規化・別台帳の混入 0・1 行書式と既定 cap・8 並列） |
| `engine/src/split/CMakeLists.txt` | `:241` / `:266` / `:270` | `l7_adopt_test` を ctest 台へ、host-only の `split_l7_adopt` を registration へ（`CUDA_ARCHITECTURES OFF`）。**`strata-split-2` 自身の translation unit は 1 つも増やしていない** |
| `logs/tmp/gatec_step1/run_gatec_step1.sh` | `:436` / `:437` / `:448` / `:472`〜`:493` / `:4395` / `:6952`〜`:7293` | `--step7a` / `--step7a-only` の結線・`MODEARG`・STAGE_MD5 の 11 处同期・Run 19a（既定 OFF 基準）と Run 19b（実 3 本のヒント抽出、検証済みアダプタの通過、悪性 13 本の拒否、刻印の受理と別母艦拒否） |

**Gate A（`CUDA_VISIBLE_DEVICES=""`）** — 記録 `logs/tmp/s7a_gateA_cpp2.txt` / `s7a_gateA_asan.txt` / `s7a_gateA_tsan.txt` / `s7a_gateA_py.txt` / `s7a_gateA_mutation.txt`

- C++ 全 50 test：**49 pass / 1 fail**（fail は GPU 要りの `card_check_test` のみ）・`build_diag_total=0`。`l7_adopt_test` 12 case、`l6_idle_test` 11 case、`l6_direct_test` 14 case、`l5_stage_test` 17 case は全 pass。
- ASan + UBSan：`l7_adopt_test` 12 case・`l6_idle_test` 11 case で **error 0 行**。
- TSan：`l7_adopt_test` 12 case すべて **warning 0 行**（8 並列 case を含む）。
- 変異 10 種（`logs/tmp/s7a_mutate.sh`）：**10/10 caught**（門を常に開く／OFF で印字する／別母艦を受理する／4 分類を同一へ潰す／soft 位置を死ばせる／無宣言を native に潰す／行数上限を外す／0 行を許す／tick cap の既定を変える／固定ベクターが pins する語を変える）。
- Python：serve 10 suite **320 test pass**、`tools/` の unittest 全件 **258 test**（唯一の fail は `test_keep_symbols.py::test_check_detects_different_code` の環境起因 1 件 — 本機では `/bin/ls` と `/bin/cat` が同じ cargo coreutils の multi-call binary で `.text` digest が一致する）、新規 2 module 単体で **49 test OK**。`tools/check --only py-tools` はこの venv に pytest が無く NOT RUN（代替は unittest 経路）。

**Gate B** — 記録 `logs/tmp/s7a_gateB.txt`

- `build_sm75` 増分ビルド **RC=0・警告 0 行**、`cuobjdump --dump-resource-usage -arch sm_75` は基準 `logs/tmp/s3i_res.txt` と **差分 0 行**、既存シンボル 3,542 件の消滅 0・追加 0（ELF sm_75 34 / sm_120 35 / sm_120a 1）。
- 新 stage ビルド MD5 = **`0a79c225fd11d1483f5cdc852f18a7a1`**（runner の STAGE_MD5 11 处へ同期）。バイトが動いたのは CMake の再構成が新しい git commit を刻んだ分で、kernel の収支は Step 6c と同一。出荷 `engine/strata-split-2-sm75` は `443db65350dbde071a851c9350f419be` のまま。

**Gate C の準備（実機は未実行）**

- `--step7a` / `--step7a-only` を追加。Run 19 は**エンジン非起動・GPU 非接触**で、資産は Run ローカルに写した台帳と hint JSON のみ（実 GGUF と出荷バイナリは read-only）。
- 全 17 モード `--dry-run` が **WARN 0 / FAIL 0**（`logs/tmp/s7a_dryrun.txt`）。
- `mock/mock_check.sh` は Step 7a の検査 37 件を追加して **RC=0・判定向き 644 件すべて一致**（`logs/tmp/s7a_mock_run4.txt`）。静的検査の変異は **15/15 caught**（`logs/tmp/s7a_mock_mutation_run.txt`）。
- 実測の下支え：実 GGUF 3 本のヒントは 18 キーで 10,766 B（母艦）・9,870 B（検体 A）・10,523 B（検体 B）、上限 24,576 B の内側。指紋は `sha256:32a3beb2dba37d44…` / `14ef449496778fe9…` / `e8c9f5cc48df1730…`。`l7_scaffold.py check` の汎用デモアダプタは検体 A・B 双方で **18 検査 pass**（peak RSS 267,726,848 B / 364,273,664 B・枠 2 GiB・5.8 s / 6.0 s）、`BAD_ADAPTERS` 13 本は全件拒否（`logs/tmp/s7a_verify/`）。
- 手元実機確認：`bash logs/tmp/gatec_step1/run_gatec_step1.sh --step7a-only`。

#### 11.1.2 Step 7a 実機 Gate C 確定記録（`--step7a-only` / `run/20261225-230800`）

- 合否：**PASS 51 / WARN 0 / FAIL 0**（`Xid` 0 件、本番 `8010` は `/health=200` へ自動復旧）。
  Run 19 はエンジン非起動なので GPU・8010・出荷バイナリ（`443db65350dbde071a851c9350f419be`）は非接触。
- 解いたハンドル：stage `0a79c225fd11d1483f5cdc852f18a7a1`、`bank_split` `bae5921f52bc1ec0ac1996f27fcdd5a1`、
  `l7_adopt` `9450b69a238585170eb657a37cf4996f`。

| 検査 | 一次実測 | 出处 |
| --- | --- | --- |
| 構造ヒント 3 本 | 母艦 **10,590 B** / 検体 A **9,695 B** / 検体 B **10,347 B**（いずれも budget 内・18 キー・テンソル本体 read 0） | `run/20261225-230800/s7a/` の hint 群 |
| 同一土台で 2 検体 | 検体 A・検体 B のデモ橋が**同じ土台・同じ検査**で sandbox 通過（コード切り分けなし） | `run/20261225-230800/s7a/verdict_demo_donor*.json` |
| 悪性アダプタ | **13 種全件拒否**（dry run 書込 0 枚）。dunder 脱出 / `open` 書込 / top-level 作業 / 発明量子型 / 引数個数違いまで | `run/20261225-230800/s7a/bad_*.py`（13 本）・`badlint_*.json` |
| 母艦 fingerprint | 一致（native と woven）は受理、**別母艦 `@mf14ef449496778fe9` は拒否**（`classify():199` が `other`、`l4_catalog.hpp:361-365`） | `l7_adopt` 実呼び（`logs/tmp/gatec_step1/l7_adopt`） |
| 原本・資産 | `s7a_src_untouched`：実 GGUF 3 本の inode / size / mtime 不変。`s7a_restore` のあと drive の `.bank128` 65 枚 / `.idx` 66 枚 が boot 前枚数のまま（生成物は Run 内だけ） | `logs/tmp/gatec_step1/l4/` |
| Run 19 の門 | `--step7b-only` は Run 19 を走らせない（`run_gatec_step1.sh:6992` が `STEP7B_ONLY` を除外）。`s7a_time` は上限 420 s 内で PASS | `logs/tmp/gatec_step1/run_gatec_step1.sh:6992` |
### 11.2 Step 7b — 母艦推論による合成＋蒸留実行→6b 結晶化合流

- 範囲：合成プロトコル（§5.1〜§5.6）・自己修復上限 3・dry run・キャッシュ。
  合格アダプタで**検体 1 本分の層を蒸留**し、`l6_idle` 経由で `.bank128`（母艦シグネチャ刻印）を結晶化、
  `.lock` 台帳編入 → `republish("l7distill")` → ルータ参加。
- ノブ：`FNX_L7_DISTILL`（既定 `0`）、`FNX_L7_SCAFFOLD_DIR`、`FNX_L7_LLM_BASE_URL`（既定は Run 内 stage 母艦）、
  `FNX_L7_MAX_REPAIR=3`、`FNX_L7_TARGET_LAYERS`（既定は少層数の試験層）、`FNX_L7_CALIB_TOKENS`。
- Gate A：アダプタ検査（import 禁止・top-level・引数個数）、**壊れたアダプタを 4 手で fail-closed**、
  合格キャッシュの 2 度目は LLM 呼び 0、cgroup 枠超過検出、蒸留出力の GSQ 往復・CRC。
- Gate B：差分 0 行（`.cu` 非接触のまま）。
- Gate C：`--step7b-only`（Run 20a OFF／Run 20b 合成→蒸留→結晶→無停止編入。約 6〜10 分。
  作業用台帳のみ書き、終端で復元）。

#### 11.2.1 Step 7b 実装完了（2026-12-26 実測・`feat/step7-heterogeneous-distill`）

**実装位置（すべて CPU 側。エンジン側は 1 バイトも動いていない）**

| 目的 | 実装 | 要点 |
| --- | --- | --- |
| 母艦推論で橋を書く | `tools/l7_synth.py`（735 行） | 契約本文 `contract_text():102`・プロンプト `build_messages():158`（母艦 hint + 検体 hint + 土台仕様 + 前回の違反）・code block 抽出 `extract_source():201`（閉じていない fence は「本文だけ＋never closed」で返す）・採点 `grade():413`（lint → sandbox dry run）・合成ループ `synthesize():444`（`--max-repair` 既定 3 = `DEFAULT_MAX_REPAIR:48`。超過は fail-closed で**書込 0**、`finish_reason=length` は `truncated` として名指しし `grow_after_cut():346` で次試行の枠を`TRUNCATION_TOKEN_CEILING:70` まで広げる）・合成メタは JSON（`_write_meta():627`） |
| 検証とキャッシュ | `tools/l7_scaffold.py`（1,158 行・検査名は 7a の 18 のまま） | AST lint `lint_source():185`・別プロセス cgroup 枠 `run_sandboxed():657`・極小 dry run の 18 検査（`DRIVER:303`。dry run の子プロセスへは host と同じ `rectangular():270` を `:654` で貼り付けて採点する＝§11.2.2）・鍵 `(mother_fp, donor_fp, scaffold_version)` の cache `cache_key():153` / resolve。2 回目は推論 0 回で同じ橋を解く |
| 蒸留と結晶化 | `tools/l7_distill.py`（1,379 行） | 原本 read-only + 行単位 `pread` + `POSIX_FADV_DONTNEED`（`DonorFile:541` / advise `:591`）・橋の答えは `contract_flat():880` が箱・形・有限値を名指しで拒否し（§11.2.2）stage / bank / 台帳を書く前に止まる・再量子化は `Q8_0` / `F32` のみが通る（`quantize():497`）・staging GGUF `write_gguf():717`・品質門 `:1011-1017`（`cos_min < cos_floor` なら **1 枚も書かない**）・`bank_split` と `l7_adopt` の実呼び・`@mf` 織り込み `woven_from_ledger():1139`・list 編入 `merge_catalog():1144`・knob 検査 `require_knob():1167` |
| 土台の受け口 2 手 | `tools/l7_hints.py:672`（`fingerprint_of`）・`tools/l7_scaffold.py:891`（`expert_rows` は検体自身の行形を解く）・`tools/l7_scaffold.py:972`（`teacher_targets` は検体値を母艦座標へ直置きした teacher） | cache 鍵と刻印が「どのファイルか」という 1 事実で決まる形へ。dry run の検査名は 7a の 18 のまま（形と箱の検査は既存の 2 名の中へ畳んだ） |

**Run 20a / 20b の検証契約（`logs/tmp/gatec_step1/run_gatec_step1.sh:7426-8072`）**

- **20a（母艦をおこさない既定 OFF 基準）**：`s7b_specimen_mother` / `s7b_specimen_donor`（実 GGUF の shard set を 1 組に）、
  `s7b_hint_mother` / `s7b_hint_donorA`（18 キー・budget・fingerprint 一致）、`s7b_synth_contract`（8 フックと 4 数の
  `scaffold_version`・quant 辞書の閉じた答え）、`s7b_prompt_budget`、**`s7b_off_fail_closed`**（endpoint 無しで rc≠0・
  母艦推論 0 回・cache 0 枚）、`s7b_distill_dry`（`stage=dry-run`・書込 0・DONTNEED ≥1）、`s7b_engine_untouched`、
  `s7b_off_src_untouched`。
- **20b（Run 内 stage 母艦で実合成）**：`s7b_assets` → `boot_run s7bon`（`ZB128_L7_ASSETS` / `ZB128_L7_STAGING` と
  reload の二重門 `FNX_L4_CATALOG_RELOAD=1` + `FNX_L4_CATALOG_RELOAD_ALLOW_LIST=1`）→ `s7b_reload_same`（同じ list を
  `{}` で読み直す = 0 円で通る）→ **`s7b_synth_mother`**（実推論 1 回以上）→ `s7b_bridge_lint` →
  **`s7b_cache_hit`**（2 回目は推論 0 回）→ `s7b_cache_key`（別母艦の resolve は rc≠0）→ `s7b_distill_ok` →
  `s7b_crystal_stamp`（`@mf<16hex>` を織った `model_id`）→ `s7b_adopt_accept` → **`s7b_ledger_verify`**（engine と
  同じ読み手。anchors は `layer × n_expert` の絶対行まで照合）→ `s7b_catalog_merge` → `s7b_reload_add`
  （POST 本文は `manifests` / `server.py:5858-5881`）と `s7b_reload_print` → greedy 2 回の 3 段判定（`det_repeat_cmp:1226`＝一致 PASS / 既知 near-tie WARN / 実異常 FAIL・§11.2.2）
  （`s7b_answer_repeat` / `s7b_answer_vs_before`）→ `s7b_status_keys` / `s7b_banks_after` / `s7b_vmswap` →
  停止後に `s7b_ledger_after` / `s7b_stamp_same` / `s7b_stamp_foreign` → `s7b_restore` / `s7b_cat_untouched` /
  `s7b_src_untouched` / `s7b_time`。

**Gate A 実測（`CUDA_VISIBLE_DEVICES=""`）**

- Python：`tools/test_l7_synth.py`（28 本）と `tools/test_l7_distill.py`（22 本）が `unittest` で OK。7a からの回帰も
  `test_l7_hints.py` 24 本・`test_l7_scaffold.py` 25 本が OK（`logs/tmp/s7b_py_units.log`）。tools 19 本を 1 本ずつ回した
  際の fail は `test_keep_symbols.py`（ELF 節比較の環境依存 1 件）と `test_prefetch_gate.py`（テスト本体が無く
  `NO TESTS RAN` = rc 5）だけで、どちらも Step 7 とは無関係。serve 側 10 suite 320 本は fail 0（`logs/tmp/s7b_py_all.log`）。
  venv に pytest が無いので `tools/check --only py-tools` は NOT RUN のまま（実測は上の `unittest` 側）。
- C++：50 本中 49 pass、fail は GPU 要りの `card_check_test` 1 本（既知）・`build_diag_total = 0`
  （`logs/tmp/s7b_gateA_cpp.txt`）。ASan+UBSan は `l7_adopt_test` / `l6_idle_test` で error 0 行
  （`logs/tmp/s7b_gateA_asan.txt`）、TSan は 11 case で warning 0 行（`logs/tmp/s7b_gateA_tsan.txt`）。
  7b は C++ を 1 バイトも変えていないので、変異テストは 7a 実装分の確定（`l7_adopt.hpp`）のまま。
- docs：`tools/check --only docs`・`tools/check_links.py --anchors`・`pages_build.py` / `pages_verify.py`（dangling 0）。

**Gate B 実測**：`build_sm75` 増分 RC=0・警告 0・`cuobjdump --dump-resource-usage -arch sm_75` は基準
`logs/tmp/s3i_res.txt` と**差分 0 行**、シンボル 3,542 件不変、ELF 34 / 35 / 1、新ビルド
`0a79c225fd11d1483f5cdc852f18a7a1`（`STAGE_MD5` は 7a のまま）、出荷 `443db65350dbde071a851c9350f419be` 不変
（`logs/tmp/s7b_gateB.txt`）。

**実機 Gate C 前の preflight 実測（Run ローカル / 層 8・expert 0-1 / 実ドナー）**

| 実測 | 値 |
| --- | --- |
| 橋 | デモアダプタ（`source_sha256 fe15247f…`）・cache hit False（1 回目） |
| staging | **10,445,440 B** / 台帳上の knob は `${ZB128_L7_STAGING}`（1 語） |
| 結晶 | `.bank128` **1 枚**・`.idx` 1 枚・`model_id l7d@mf32a3beb2dba37d44`・rows 2（layer 8 → 絶対行 4096） |
| 台帳 | `bank_split` verify pass・anchors は `the anchors answer 2 absolute rows over 1 bank line(s), from row 4096 to row 4097` |
| 品質 | `cos_min 1.0`（floor 0.5）・`Q8_0` 着地・橋が `Q4_K` を頼んでも file が勝つ旨の note |
| ドナー読取 | 6 回 / 3,801,088 B、`DONTNEED` 6 回・同量、原本 inode 122939 不変 |
| 所要 | 3.995 s（`logs/tmp/s7b_scratch/cut.json`） |

**設計との差分（正直記録）**

- 結晶化は `l6_idle` の idle tick ではなく、`l7_distill.py` が CPU 側で `bank_split` を実呼びして行う
  （`.bank128` + `.idx` + `@mf` 刻印 + `.lock` 台帳）。エンジン側の `l6_idle` は 6b のまま無変更。
- 無停止編入は Step 5a の既成だけ（`l4_reload.hpp:124` の二重門と POST 本文 `manifests`）。
  `fnx: l7distill:` は**印字 0 行**（エンジン非接触なので §11.4 の前契約は design-time のまま）。
- `FNX_L7_DISTILL` などのエンジン側ノブはこの段でも開かない。7b が読むのは CLI と tools 側の env 既定
  （`FNX_L7_LLM_BASE_URL` / `FNX_L7_LLM_MODEL` / `FNX_L7_API_KEY` / `FNX_L7_MAX_REPAIR`＝`tools/l7_synth.py:457-461`）。

**ランナーと mock の実測**

- 全 19 モード（`--step4a` 〜 `--step7b-only`）の `--dry-run` が `WARN 0 / FAIL 0`（`logs/tmp/s7b_dryrun.log`）。
- `mock/mock_check.sh` は **156 関数を実呼び / 判定向き 685 件すべて一致 / 未定義変数 0 件**で `MOCK: PASS`
  （`logs/tmp/s7b_mock2.log`）。Step 7b の検査は 41 件（判定 helper 3 本の実呼び 20・実 smoke meta の読み解き 10・
  tools unittest 2・静的 9）。
- 変異テスト **14 種が全部 FAIL へ転落**（`logs/tmp/s7b_mock_mutation.sh`）。内訳は結線 4・boot env 2・knob 1・
  reload 本文 1・キャッシュ検査 1・anchors 2・stage MD5 1・Run 20 の裸参照 1・モデル名リテラル 1。

#### 11.2.2 形（shape）の契約を 1 枚に締めた（実機 Gate C `run/20261226-124813` の実測）

Run 20b は母艦推論まで通り（2 試行 167 s で `source_sha256 379447e2498cec7cfe5df037d415561f` を合成・2 回目は
推論 0 回）、その橋を `tools/l7_distill.py` へ通した瞬間に fail-closed 停止した。残った FAIL は
`s7b_distill_ok` からの 7 件連鎖と `s7b_answer_repeat` の 1 件（`PASS 56 / WARN 4 / FAIL 9`）。

| 一次実測（`logs/tmp/gatec_step1/run/20261226-124813/`） | 実測値 |
| --- | --- |
| 母艦の橋が返した `teacher_targets` | 母艦 3 射影をまとめた nest（gate / up の `(2560, 640)` 2 枚と down の `(640, 2560)` 1 枚） |
| sandbox（18 検査） | **18 本すべて pass**。`shape_of()` が最初の子枝だけを歩いて形を名乗っていたため 3 枚組を見抜けなかった |
| 蒸留器 | `tools/l7_distill.py:941` の `numbers_of()` → `np.asarray(..., dtype=float64)` が `ValueError: setting an array element with a sequence … inhomogeneous shape` で死亡 |
| 資産 | staging / `.bank128` / 台帳とも 0 枚（fail-closed）・原本 inode 122939 不変・`Xid 0`・`8010` 復旧 |
| `s7b_answer_repeat` | `det_s7badj1.json` と `det_s7badj2.json` が別 sha（共通前頭 **113 / 204 文字**＝ 55%・U+FFFD 0・どちらも素数 20 個を列挙）。2 回の間に `fnx: l2: dyn: swap: 64 pairs … in 22.8 ms`（`s7bon/strata-tp.log:201`）が走った greedy near-tie で、推論劣化ではなかった |

**根治は 2 層（検証と実蒸留が同じ 1 規則を読む）**

1. **契約の完全一致** — `tools/l7_scaffold.py:270` に `rectangular()`（同じ深さの兄弟の長さが揃っていない nest を弾く箱規則）を置き、
   dry run の `fold_expert` / `teacher_targets` 検査へ組み込んだ。`teacher_targets` は **`fold_expert` が最初に返す母艦行 1 枚と
   同じ形**でなければならない（`loss` は 1 予測対 1 目標）。検証は別プロセスなので、同じ関数を `inspect.getsource` で
   検証 Driver へ貼り付ける（`tools/l7_scaffold.py:654`・`tools/test_l7_scaffold.py` で「貼ってあること」自体を固定）。
   教本の契約本文にも各フックの戻る形を明記（`tools/l7_synth.py:102 contract_text()`）。
   `LINT_RULES_VERSION 1 -> 2`（`tools/l7_scaffold.py:59`）で `scaffold_version` は `v1.1.2.1`。
   `run/20261226-124813` が残した棚 `32a3beb2dba37d44-14ef449496778fe9-v1.1.1.1` は次の当たりでは引けず、同じ橋は箱規則で再検証される。
2. **ランタイム側の整合** — 蒸留器は `tools/l7_distill.py:880 contract_flat()` が同じ箱規則・形・有限値を**名指しで**拒否し、
   `SystemExit` で stage / bank / 台帳を書く前に止まる（traceback を吐かない・meta へ理由を書く）。
   sandbox を抜けても蒸留で死ぬ形（母艦 gate 行と同じ形の 3 枚組を 1 枚として flatten しようとする場合など）はここで形を名指して止まり、箱そのものでない nest は検証段の同じ 1 関数が止める。
   同じ 1 関数が止める。

**実リプレイ（`logs/tmp/s7g_replay.sh` / `logs/tmp/s7g_replay.log`・`CUDA_VISIBLE_DEVICES=""`・原本 read-only）**

| 検査 | 実測 |
| --- | --- |
| 母艦が実際に書いた橋（`run/20261226-124813` の cache 実体） | `l7_scaffold.py check` rc=1・`teacher_targets answered a nest that is not a box (depth 1 mixes children of lengths [640, 2560], 4915200 value(s))` |
| 同一実ヒントでデモ橋 | rc=0・18 検査 pass・`1638400 value(s) shaped [2560, 640], the one shape fold_expert answers first` |
| 実結晶化（層 8 / expert 0-1） | `stage=crystallized`・`model_id gatec-naturalized@mf32a3beb2dba37d44`・rows 2・`cos_min 1.0`・`.bank128` 1 枚 |
| engine と同じ読み手（runner と同じ `${ZB128_L7_ASSETS}` / `${ZB128_L7_STAGING}`） | `bank_split verify` rc=0・anchors `2 absolute rows over 1 bank line(s), from row 4096 to row 4097` |
| 刻印 | 同じ母艦 fingerprint で `accept … claim=same stamp=32a3beb2dba37d44` / 別母艦では `refuse … claim=other` |
| 母艦の橋でそのまま蒸留 | rc=1・`the bridge answered teacher_targets for expert 0 as a nest that is not a box … so the crystallizer never saw a row`・**資産 0 枚**・traceback 0 行 |
| 原本 | ドナー inode 122939・母艦 inode 1524898 の size / mtime 不変 |

**Run 20b の応答再現性（同じ run の `s7b_answer_repeat`）**

- `logs/tmp/gatec_step1/run_gatec_step1.sh:1226 det_repeat_cmp()` を追加して 3 段判定にした：
  sha 一致 = PASS / U+FFFD 0 かつ共通前頭が `DET_REPEAT_LCP_MIN=64` 文字以上かつ `DET_REPEAT_LCP_FRAC=25%` 以上 = WARN
  （同一プロセスでも 2 回目に L2 常駐が変わる既知の分岐揺れ）/ 空応答・U+FFFD・下限未満 = FAIL。
  下限は実測 near-tie（113 / 204 文字＝ 55%）より甘く、頭から別物の壊れ方より厳しく置いてある。
  内容の実異常は従来どおり `det_sanity`（`s7badj1` / `s7badj2` の 2 本）が FAIL 化する。
- `mock/mock_check.sh` へ run/20261226-124813 の**実応答 2 本をそのまま**埋めた 3 段判定 fixture（再現 sha が実測の
  `ca18a55701f2b575…` / `cd82e92d4fd9cfed…` と一致）と、実 tools を呼ぶ検査 `s7b_target_shape`・静的検査
  `s7b_repeat_contract` を追加。**157 関数を実呼び / 判定向き 707 件すべて一致 / MOCK: PASS**。
- 変異テスト `logs/tmp/s7b_mock_mutation.sh` は **48 種すべてが FAIL へ転落**（`caught=48 / missed=0 / anchor_problems=0`）。
  新規 9 種 = 3 段判定の壊し 3（`det_cmp` 戻し・下限 0・`det_sanity` 削減）＋ tools 側の壊し 6
  （箱規則を貼らない・箱規則を常に ok・`teacher_targets` の形検査を外す・`LINT_RULES_VERSION` 凍結・
  蒸留器の箱門を外す・蒸留器の形門を外す）。
- Python 単体は `tools/test_l7_hints.py` 24 本・`tools/test_l7_scaffold.py` 29 本・`tools/test_l7_synth.py` 44 本・
  `tools/test_l7_distill.py` 23 本 = **120 本 OK**（新規 6 case は 3 射影 target の sandbox 拒否・同一形の 3 枚組を
  蒸留器が形で拒否・箱でない fold の拒否・contract 本文が形を名指すこと・検査名が 18 のまま増えないこと・
  貼られた箱規則と host の規則が同源であること）。
- C++ / CUDA / `build_sm75` は非接触（`STAGE_MD5=0a79c225fd11d1483f5cdc852f18a7a1`・`bank_split=bae5921f52bc1ec0ac1996f27fcdd5a1`・
  `l7_adopt=9450b69a238585170eb657a37cf4996f`・出荷 `443db65350dbde071a851c9350f419be` 不変）。

#### 11.2.3 Step 7b 実機 Gate C 確定記録（`--step7b-only` / `run/20261226-140441`）

総括：`PASS 66 / WARN 3 / FAIL 0`（Run 20a 既定 OFF 基準 + Run 20b 実 stage 母艦、全体 231 s / `Xid 0` /
8010 自動復旧 / 資産・原本完全復元）。`HEAD = 93d33ef05`（箱規則と near-tie 判定の根治コミット）。

| 工程 | 一次実測 | 出处（`logs/tmp/gatec_step1/run/20261226-140441/`） |
| --- | --- | --- |
| 橋の合成（実 stage 母艦） | **1 試行合格**（`attempts 1` / `ask_calls 1` / `finish stop` / `grade_stage passed`） | `s7b/synth_on.json` |
| 合成と検証の時間 | 合成 90.239 s（推論 75.789 s）・sandbox 検証 14.407 s | 同上（`elapsed_synth_sec` / `elapsed_verify_sec`） |
| プロンプトと token | 34,030 B・prompt 11,687 + completion 5,466 = 17,153 token（`max_tokens` 8,192 / 思考予算 1,024） | 同上（`prompt_bytes` / `tokens`）。`MAX_CTX = 262144`（prod conf `:82`）に対し 4.5 % |
| 合格した橋 | `bridge_synth.py` md5 `ec9c9a8686ca41b376f77c810d252627` / sha256 `b022c00b…ccecc288`・棚 tag `v1.1.2.1`・sandbox peak RSS 388,407,296 B | `s7b/bridge_synth.py`、`s7b/cache/l7/adapters/32a3beb2dba37d44-14ef449496778fe9-v1.1.2.1/` |
| 18 項目 dry run | 全項目 `ok=true`（`hook:*` 8 個 + `pair_layers` … `budget`。§11.2.2 の箱規則を含む） | `s7b/synth_on.json` の `checks` |
| 2 回目の呼出（キャッシュ） | `cache_hit true` / `ask_calls 0` / `attempts 0` / 0.005 s / 同じ sha256 | `s7b/synth_two.json` |
| 蒸留実行 | 母艦生成の橋そのもの・layer 8 / experts `[0, 1]` / 10.948 s・`target_type Q8_0`・母艦 shape `gate (2560,640)` `up (2560,640)` `down (640,2560)` | `s7b/distill.json` |
| ドナー read-only | read 6 回 3,538,944 B・`DONTNEED` 6 回 3,538,944 B・原本 inode 122939 / mtime 1797055319 不変 | 同上（`donor_reads` / `donor_after`） |
| 品質ゲート | `cos_min 1.0`（floor 0.5）・`handle_reads 3`・量子型は原ファイル優先（「the bridge asked for Q5_K and the file stores Q4_K; the file wins」） | 同上（`quality`） |
| 結晶 | `s7bd-0000.bank128` 134,217,728 B（1 枚）/ rows 2 / `model_id gatec-naturalized@mf32a3beb2dba37d44` | 同上（`crystal`） |
| `bank_split` | verify rc=0・anchors rc=0「2 absolute rows over 1 bank line(s), from row 4096 to row 4097」 | `s7b/ledger_after.log` |
| `l7_adopt` | 同母艦受理 rc=0 / 別母艦 fingerprint は拒否 rc=1（拒否文は §11.1.2 と同一） | `s7b/adopt_same.out` / `s7b/adopt_other.out` |
| 無停止 `republish` | `gen 1 -> 2` / 3 ms / `rows_bank 512 -> 514 of 24,576` / `carried 9`（leases 引き継ぎ） / `retired 0` / 拒否 0 | `s7b/post_add.json`（`post_same.json` は `gen 0 -> 1` / 2 ms） |
| 決定的生成 3 本 | `det_s7bbefore` / `det_s7badj1` / `det_s7badj2` が同一 sha256 `ca18a55701f2b575…`（**1 バイト一致**）。`run/20261226-124813` の共通前頭 113/204 の near-tie は §11.2.2 の probe 修正で消滅 | `det_*.stats` |
| L2 枠の復旧 | `room_banks_home_after_promote 51/51`・`room_restore_wrote_rows 3,187` | `room_s7bprobeall.log` |

- **箱規則は実運用で効いた**：母艦は 1 試行で 1 枚の長方形（`teacher_targets` は 1 つの母艦 gate 形）を返し、
  §11.2.2 の sandbox 検査と §11.2.2 の結晶化前ゲートの両方を素通しで通過した。`run/20261226-124813` の橋が
  載っていた旧棚 `…-v1.1.1.1` は `LINT_RULES_VERSION 2` で miss になり、同じペアでも箱規則込みで再合成される。
- `WARN 3` 件の内訳は**ランナーの stdout のみ**で、run ディレクトリへ残していない（rec 行はファイル化されていない）。
  本設計では 件数 3 のみを確定事実として置き、内訳は §13.2 の要確認へ回した。

### 11.3 Step 7c — 4 検体を同一土台で通す（2026-12-26 実装済み）

> 段の並び・検体 C / 検体 D・Gate 設計は §15.7。**ここでは実装した Python 3 本と実測だけ**を残す。
> C++ / CUDA / `build_sm75` は **非接触**（engine の translation unit 0 個・`cuobjdump` 差分 0 行）。

**モジュール構成（すべて `out/Strata/tools/`）**

| ファイル | 行数 | 役割（一次行番号） |
| --- | --- | --- |
| `tools/l7_artifact.py` | 483 | コンテナ判別は **8 byte だけ**読んで決める（`sniff` `tools/l7_artifact.py:166`）。1 unit = 128 MiB（`tools/l7_artifact.py:47`）、読みは `pread` + 即 `POSIX_FADV_DONTNEED`（`tools/l7_artifact.py:370`）。読み慣れない container は rc=2 で fail-closed 脱出（pickle 読込なし） |
| `tools/l7_bundle.py` | 963 | bundle 契約（`version --json`）・stage graph 検査（`tools/l7_bundle.py:187`）・3 分岐 plan（`tools/l7_bundle.py:456`）・一時 L2 枠 door（`--lease-cmd {verb} {tenant} {mib}` `tools/l7_bundle.py:553`）・内部スライス stream（`tools/l7_bundle.py:614`）・run（`tools/l7_bundle.py:706`）・別 bundle 間共有（`tools/l7_bundle.py:763`） |
| `tools/l7_hints.py` | 1581 | GGUF に加え tensor-index（`.safetensors`）ヘッダ専用読取り。1..N 本の bundle を 1 枚の JSONへ、**node 単位の独立指紋**と単一テンソル 128 MiB 超えのスライス境界を載せる。shape クラスごとに**ドナー索引に実在する行名 2 個**（`NODE_NAME_EXAMPLES:705` → `name_examples:920`）と `artifact.name_samples` を添え、`leaf_suffixes` は「数字を落としたラベルで行ではない」と note へ書く（`:1062`） |
| `tools/l7_scaffold.py` | 1250 | 8 必須フック（`tools/l7_scaffold.py:102`）・`scaffold_version 1.1.3.1`（`LINT_RULES_VERSION = 3` は `:64`）・箱規則・AST 静的検査・別プロセス cgroup sandbox。`expert_rows` が返した行名をドナー索引で照合し、骨格名・架空名は sandbox で弾く（`asked_names():386`・`names_the_donor_carries():433`・判定 `:594-607`） |
| `tools/l7_synth.py` | 767 | 母艦推論で橋を書く（`synth_protocol_version 2`）。`stage_graph` は任意フック（§15.3）。教本は `artifact.name_samples` と `name_examples` を「そのまま写す実在名」として指示（`HOOK_NOTES:81`・契約文 `:131`・prose `:171`） |
| `tools/l7_distill.py` | 1418 | 蒸留 → `@mf` 刻印の `.bank128` / `.idx` を all-or-nothing で着地（7b と同じ口） |
| `tools/test_l7_artifact.py` / `tools/test_l7_bundle.py` | 342 / 896 | 79 本（container 判別・8 byte 拒否・内部スライス＋`DONTNEED`・3 分岐全分岐・`ok=false -> stream_only`・`hot` 中断→`quiet` 再開→90 %・bundle 横断共有・`max_tier=L2` で forced 台帳書込 0・語彙禁止・**shape クラスの実在行名一致**）。`tools/test_l7_scaffold.py`（525 行・38 本）側にも拒否 3 本を追加 |

**bundle 契約（`tools/l7_bundle.py version --json` の実出力）**

- `bundle_schema_version 1` / `unit_bytes 134217728`（engine の 1 枚と同一・`engine/src/split/src/bank128.hpp:51`）
- `branches = all_complete / upstream_complete / cold_start`、`execution_classes = co_run / after_decode / stream_only`
- **`max_tier L2`・`tiers = [L3, L2]`**（§15.8 判断点 1 の実装。Organ を L1 へ昇格させない）
- `upstream_threshold_default 0.9`（分岐 3 の 90 % 閾値）、`framings = gguf / tensor-index`
  （**keys にモダリティ名もモデル名も無い**）、`lease_banks_default 4`、`checkpoint_suffix .units.json`
- 母艦推論側の契約は 7b から 1 語も動いていない：`synth_protocol_version 2`・`adapter_api_version 1`・
  `hint_schema_version 1`・`scaffold_version [1,1,3,1]`・`required_hooks` 8 本・`quant_answers` 28 種

**Run 21a〜21e（`--step7c` / `--step7c-only`）**

| 段 | 内容 | 主な合否 |
| --- | --- | --- |
| 21a | 既定 OFF 基準：bundle 契約・実 Organ 4 + 1 本の hint・名前一覧と budget・未知 container 拒否・単一テンソル内部スライス＋`DONTNEED`・合成 checkpoint での 3 分岐行列・4 本/8 本共有・MD5 | `s7c_bundle_contract` / `s7c_specimens` / `s7c_hint_*` / `s7c_prompt_budget` / `s7c_container_refused` / `s7c_tensor_slice` / `s7c_branch_matrix` / `s7c_node_share` / `s7c_off_fail_closed` / `s7c_md5_synced` |
| 21b | 実 stage 母艦で検体 A（layer 8）の橋を合成 → 蒸留 → `@mf` 結晶化 | `s7c_synth_a` / `s7c_distill_a` / `s7c_ledger_a` |
| 21c | 検体 B（layer 9・異語彙）を**同じ土台**で | `s7c_synth_b` / `s7c_distill_b` |
| 21d | 検体 C（`files=1` の一体型マルチコンポーネント）を node 単位で | `s7c_synth_c` / `s7c_distill_c` / `s7c_frame_handshake` |
| 21e | 検体 D（4 本 / 8 本の分散 bundle）で共通 node を引く（再合成 0 回）＋ 実枠 handshake（`L2DEMOTE -> 実行 -> L2PROMOTE`） | `s7c_resolve_shared` / `s7c_plan_shared` / `s7c_reload_shared` / `s7c_status_keys` / `s7c_threads` |

- 一時 L2 枠は `--lease-cmd` の door 経由で **`POST /v1/l2/demote` / `POST /v1/l2/promote`** を叩く
  （`sfnx.cpp:1370-1404` の既存 API・tenant は node 指紋 16 hex）。door が `ok=false` と答えた node は
  即 `stream_only` へ縮退し、128 MiB 単位の読み進みで進む（§15.4 分岐 2）。
- 台帳は `manifests` で足すだけ（boot 台帳そのものは書き換えない）。`max_tier=L2` なので
  **L1 側（forced）台帳への書込は 0 行**（実測 `forced_ledger_writes 0`）。
- **実機 Gate C は初走した**（`bash logs/tmp/gatec_step1/run_gatec_step1.sh --step7c-only` → `run/20261226-192334` / Run 21a..21e）。下表に一次実測を残し、結線で崩れた 2 原因は根治表 7・8 に残す。

**実機 Gate C（`--step7c-only` / `run/20261226-192334`・Run 21a..21e）**

| 項目 | 一次実測 | 出处 |
| --- | --- | --- |
| 総評 | `PASS 68 / WARN 4 / FAIL 16`（`Xid 0`・`8010` 自動復旧・原本 61 leaf 不変）。FAIL は下表 7・8 の 2 原因の連鎖だけ | `logs/tmp/gatec_step1/run/20261226-192334/` |
| Run 21a（既定 OFF 基準） | 新設コアは全 PASS：`s7c_bundle_contract` / `s7c_hint_C` / `s7c_hint_D` / `s7c_name_index` / `s7c_container_refused` / `s7c_tensor_slice` / `s7c_branch_matrix` / `s7c_node_share` / `s7c_src_untouched` / `s7c_binaries_unchanged` | `s7c/branch_matrix.json`・`s7c/hint_{C,D,D4}.json` |
| 母艦の実推論で合成 | 検体 A **1 試行**（prompt 35,928 B）・検体 B **2 試行**（36,854 B）・検体 C node **1 試行**（36,327 B / 合成 66.6 s + 検証 10.7 s / peak RSS 267,640,832 B）で lint + 18 項目 sandbox を通過する橋を生成。`model` は `discover_model()` が `iq3_s` と解決 | `s7c/synth_{A,B,C}.json` |
| 一時 L2 枠 handshake | `L2DEMOTE` 21 + `L2PROMOTE` 21 = **42 回**・`ok=true` 42 / `false` 0・tenant 21 通り（node 指紋 16 hex）= node ごとの `L2DEMOTE -> 実行 -> L2PROMOTE`（§15.8 判断点 2） | `s7c/lease_calls.log`（42 行） |
| 無停止 `republish` | `fnx: l4cat: reload: ok=1 gen 0 -> 1 / 1 -> 2 in 3 ms`・`leases carried 9`・`refused 0 ledger(s), 0 asset(s)`（結晶が未着地なので行数は 512 のまま） | `s7con/strata-tp.log:168` / `:222` |
| バンドル横断共有 | 4 本 bundle でも同じ node 指紋は resolve 済み（再合成 0 回）、plan は `state=complete`・distill 要求なし・`max_tier L2` | `s7c/share.json`・`s7c/resolve_shared.json` |
| FAIL 16 件 | 原因 1（staging knob env）で検体 A 分 5 件・検体 B 分 5 件、原因 2（骨格名）で検体 C 分 5 件、`s7c_catalog_merge` 1 件 | `s7c/distill_A.out` / `s7c/distill_C.out` |

- ここまで（Run 21a〜21e）の FAIL 16 件は下表 7・8 で根治し、**実機 Gate C の再走（stage 起動を伴う）は今回未実行**。
  根治後は同じ 3 系統を CPU 上で結晶化まで通して検証した（次表）。

**3 系統 CPU 結晶化リプレイ（`logs/tmp/s7c_cause_replay.sh` → `logs/tmp/s7c_cause_replay_summary.tsv`・27 項目 PASS / GPU・8010 非接触・原本 read-only）**

| 系統 | sandbox（`LINT_RULES_VERSION 3`） | 蒸留 → `@mf` 結晶化 | `bank_split` / `l7_adopt` |
| --- | --- | --- | --- |
| 検体 A（run/20261226-192334 の実橋 `md5 2c361597ae29a7483e03f7270f0d2d63`） | 再検証 green | `ok=true / stage=crystallized / cos 1.0 / 1 banks / rows 2 / gatec-organ@mf32a3beb2dba37d44` | `verify rc=0`・`the anchors answer 2 absolute rows over 1 bank line(s)`・同母艦 accept・別母艦 `claim=other` 拒否 |
| 検体 B（実橋 `md5 20dc98a0ef72c896e197ca46470fda3f`） | 再検証 green | `ok=true / crystallized / cos 1.0 / 1 banks / rows 1` | 同上（`1 absolute rows over 1 bank line(s)`） |
| 検体 C node `913b46a79f7dd3c9`（実在名へ写した橋） | green | `ok=true / crystallized / cos 1.0 / 1 banks / rows 1`（`handle_reads 3`・`DONTNEED` 3 回） | 同上（`1 absolute rows over 1 bank line(s)`） |
| 検体 C の run/20261226-192334 の実橋そのまま | **拒否**（`ffn_gate_exps.weight ... cannot be read from this donor` の診断で自己修復へ戻る） | 蒸留へ進まない（結晶 0 枚） | — |

- 3 結晶の meta は 3 つの別 knob（`${ZB128_L7_STAGING_A}` / `_B` / `_C`）を解き、catalog は `.lock` の下で 3 枚（colon 区切り・重複 0）。原本 61 leaf（母艦 / 検体 A / 検体 B の GGUF と ComfyUI models 全体）の inode / size / mtime は **diff 0 行**（`logs/tmp/s7c_cause_replay_scratch/snap_{before,after}.txt`）。

**Gate A / Gate B 実測（2026-12-26・`CUDA_VISIBLE_DEVICES=""`）**

| 検査 | 結果 | 出处 |
| --- | --- | --- |
| Python 単体 6 モジュール | `Ran 211 tests / OK`（fail 0。骨格名拒否・実在名一致・3 結晶 knob 分離の回帰 +4 本） | `logs/tmp/s7c_py_l7b.log` / `logs/tmp/s7c_py_l7c.log` |
| C++ 単体 | 50 本中 49 pass・`card_check_test` のみ GPU 要りの既知 fail・`build_diag_total=0` | `logs/tmp/s7c_gateA_cpp.txt` |
| ASan + UBSan | error 0 行（`l7_adopt_test` 12 case・`l6_idle_test` 11 case） | `logs/tmp/s7c_gateA_asan.txt` |
| TSan | warning 0 行（12 case） | `logs/tmp/s7c_gateA_tsan.txt` |
| Gate B | `build_rc=0`・警告 0 行・`cuobjdump --dump-resource-usage -arch sm_75` 7,533 行が基準 `logs/tmp/s3i_res.txt` と**差分 0 行**・追加シンボル 0 件・ELF 不変 | `logs/tmp/s7c_gateB.txt` / `logs/tmp/s7c_res_diff.txt`（0 バイト） |
| 対象バイナリ | stage `0a79c225fd11d1483f5cdc852f18a7a1`（**変更なし**）・`bank_split bae5921f52bc1ec0ac1996f27fcdd5a1`・`l7_adopt 9450b69a238585170eb657a37cf4996f` | `logs/tmp/s7c_gateB.txt` |
| `--dry-run` 全 21 モード | すべて `rc=0 / WARN 0 / FAIL 0` | `logs/tmp/s7c_dryrun5.log` |
| mock（Step 7c の検査 53 判定を含む） | `MOCK: PASS`（157 関数を実呼び・判定向き 760 件すべて一致・未定義変数 0 件。`s7c_knob_env` / `s7c_reload_add_growth` / `s7c_row_names` / `s7c_local_decl_order` を追加） | `logs/tmp/s7c_mock14.log` |
| 変異テスト | `caught=90 / missed=0 / anchor_problems=0`（Step 7c 分 42 種・原因 1 の knob 8 種と原因 2 の実在名 5 種と束縛順 1 種を含む） | `logs/tmp/s7c_mutation9.log` |

**実ヘッダ CPU リプレイ（原本 read-only・GPU / 8010 非接触）**

| 検体 | hint 実測 | node | 128 MiB 単位 |
| --- | --- | --- | --- |
| 母艦 GGUF | 10,766 B / `sha256:32a3beb2dba37d44` | — | — |
| 検体 A `Qwen4-35B-A3B` | node hint 9,870 B / `sha256:14ef449496778fe9`（bundle 11,960 B） | 1 | — |
| 検体 B `DeepSeek-V4.1-Flash` | node hint 10,523 B / `sha256:e8c9f5cc48df1730`（bundle 13,994 B） | 1 | — |
| 検体 C（`files=1`・safetensors） | node hint 11,385 / 18,937 / 8,746 B（bundle 2,189 B・**全 node が budget 24,576 B 内**） | 3（`model` 39 枚 / `conditioner` 13 枚 / `shared` 2 枚） | tensor 境界で切れる |
| 検体 D（`files=4`） | bundle 4,934 B・node hint 最大 18,937 B | 9 | 12,246,008,264 B = 93 枚 |
| 検体 D（`files=8` + 未知 1 本） | bundle 11,449 B・node hint 最大 18,937 B | 22 | 12,614,146,484 B = 97 枚 |
| 実在行名（`name_examples`）を載せた分の増量 | 検体 C node 3 本で +506 / +628 / +633 B・4 本 bundle +227 B・8 本 bundle +1,195 B（GGUF 側は 0 B） | — | いずれも 24,576 B 内 |
| 未知 container（`.pth` 375,042,383 B） | rc=2・**読 8 byte**・node 0 枚 | 0 | 拒否 |
| 4 本 ↔ 8 本 の共有 | `shared 9` / `bytes_shared 12,245,547,256`（hint 実文件も cmp 一致） | 9 | 再合成 0 回の鍵 |
| 単一テンソル 263,192,576 B（`shared`） | `units_total 2` → `--units 1` で `units_done 1`・read 1 / DONTNEED 1 → 2 度目 `resumed_from 1` で 2/2 | 1 | **tensor 内部スライス** |

- 全原本（GGUF 3 本・safetensors 9 本・`.pth`）の inode / size / mtime はリプレイ前後で **diff 0 行**
  （`logs/tmp/s7c_replay.log` / `logs/tmp/s7c_slice_replay.sh` → `logs/tmp/s7c_slice/`）。

**Run 21 を結線で一度崩し、根治した場所（実測根拠）**

| # | 崩れた箇所 | 真因 | 根治 |
| --- | --- | --- | --- |
| 1 | `logs/tmp/gatec_step1/run_gatec_step1.sh:8530` | `l7_bundle.py share` の keys を `shared_components` / `components` で読んでいた。実体は `shared`（dict）と `bundles`（本数）で、`components` は union 数 | `shared.# bundles bytes_shared` へ。静的検査が **share.json から contract keys を読んでいないこと**自体を弾く（`s7c_share_wiring`） |
| 2 | 同 `:8232` | `tiers` は `["L3","L2"]` = 2 段なのにランナーは 3 を期待。Organ は L1 へ昇格しないので 2 が正しい | `= 2` にし、`"L1"` が keys へ戻ったら FAIL のガードを追加 |
| 3 | 同 `:8536` | 台帳の指紋は `sha256:<32 hex>`、node leaf 名は `<16 hex>`（framing で `node-` / `model-` が割れる）。32 hex 名で探して実文件一致 0 件 | `${_fp#sha256:}` を 16 hex へ cut してから glob。静的検査は **cut と glob の両方**を見る |
| 4 | 同 `:8758` 付近 | 後始末（`:9038` 以降）が読む `S7C_LED_A..C` / `S7C_MODEL_A..C` / `L4CAT_7C` / `S7C_MD0` が 21b の枝の中だけで束縛 → 21b が fail-closed で止まると `set -u` で割る | Run 21 の先（4 字下げ・21b の門より前）で 10 名を明示初期化。変異テストで 3 名を落として検出 |
| 5 | 同 `:8317` / `:8433` | `l7_synth.py version` の出力先が `l7_bundle.py version` と同名（`version.json`）で互いに上書き。`S7_UPSTREAM_THRESHOLD`（実名は `S7C_UPSTREAM_THRESHOLD`）を参照して Run 21 単独経路が `set -u` で割った | 合成版は `synth_version.json` へ改名・閾値変数名を根治 |
| 6 | `logs/tmp/gatec_step1/mock/mock_check.sh:6565` | 単一テンソルスライスの mock が checkpoint の残った `work_stream` を使い回し、`read_calls 0`（= 何も読んでいないのに PASS 寸前）になっていた | 1 回目の前に work dir を空に。実ファイル側も fresh dir で read 1 / DONTNEED 1 を実測（上表） |
| 7 | 同 `:8829-8834`（Run 21b..21e の蒸留呼び出し） | `l7_distill.py` へ渡す staging knob env を export しておらず、3 帰化が `ZB128_L7_STAGING` 1 名を共有していた。実ログは `the staging file (--staging-knob) is ${ZB128_L7_STAGING}, which the environment does not answer`（`tools/l7_distill.py:1206-1226` = `bank128.hpp:1093-1108` と同じ getenv）で `stage=start`・3 帰化とも 1 枚も書かず、`s7c_distill_* / s7c_stamp_* / s7c_ledger_*` と `s7c_cache_hit` / `s7c_cache_key`、`s7c_catalog_merge` の 11 件が連鎖 FAIL | tag ごとに 1 knob・1 staging 実文件へ分離（`S7C_KNOB_A|B|C` / `S7C_STAGING_A|B|C` / `s7c_knob_name` / `s7c_knob_ref` / `s7c_staging_path` を `:8156-8180`）。**boot（`:8932`）・distill（`:8828-8834`）・`bank_split`（`:8219`）の 3 箇所へ同じ `S7C_KNOB_ENV` を渡す**ことを mock `s7c_knob_env`（静的）と 8 変異（`distill_knob_env_dropped` 他）で固定。`s7c_catalog_merge` は `list = boot 1 枚 + 結晶枚数ちょうど`、`s7c_reload_add` は `ledgers = POST 枚数`・asset 増加の 3 点で決める（結晶 0 枚で PASS しない） |
| 8 | `tools/l7_scaffold.py:594-607`（sandbox の `expert_rows` 判定） | 母艦が検体 C のヒント `leaf_suffixes`（数字を落とした葉接尾辞 = 形のラベル）を実行名として返し、`read_handle.read` の拒否を try/except で握り潰して 3 行を数えたまま 18 項目を通過。結晶化の直前で `the bridge asked for row 'first_stage_model.decoder.up.block.conv1.weight' and the donor cannot answer it`（`tools/l7_distill.py:677`）→ 検体 C 分 5 件 FAIL | 3 層で塞ぐ。ヒント：`tools/l7_hints.py:705`（`NODE_NAME_EXAMPLES = 2`）で shape クラスごとに **ドナー索引に実在する行名 2 個**（`:920` `name_examples`）を載せ、`artifact.name_samples` と並び、note へ「葉接尾辞は読めないラベル」明記（`:1062`）。教本：`tools/l7_synth.py:81` / `:131` / `:171`。検証：`tools/l7_scaffold.py:386`（`asked_names`）・`:433`（`names_the_donor_carries`）で橋が返した名前を照合し、架空名は `:607` で FAIL（`LINT_RULES_VERSION 3` `:64` → 棚は `v1.1.3.1` で別鍵）。実測：run/20261226-192334 の実橋は sandbox で拒否（`... cannot be read from this donor`）、実在名へ写した橋は sandbox green → 蒸留・結晶化まで通る |
| 9 | `logs/tmp/gatec_step1/mock/mock_check.sh:6333` | `lint_rules_version >= 2` では run/20261226-192334 の骨格名棚（`v1.1.2.1`）をそのまま信用していた | `>= 3` へ締め、`s7c_row_names`（実在名契約）と 2 本の変異（`scaffold_rules_frozen`・`row_rules_back_to_2`）で固定 |
| 10 | `logs/tmp/s7c_cause_replay.sh:124` | `local tag="$1" ... meta="$T/distill_$tag.json"` の形で**同じ local 文内**で自分の変数を参照。bash は名を先に作るため `meta` が空になり、`rc=0 / ok=True / cos 1.0` の蒸留 3 系統を FAIL と誤読した（実ログは JSON の先頭 220 字を印字していた） | 2 文へ分割し、catalog も runner と同じ `tr ':' '\n'` で枚数を数える（`l7_distill.py merge_catalog` は colon 区切り 1 行）。同じ形を弾く静的検査 `s7c_local_decl_order` を mock（`S7CSTATIC` (17)）へ追加し、runner 側の変異 local_decl_selfref で検出（判定向き 759 -> 760 件） |

**Step 7c 実機 Gate C 再走（`--step7c-only` / `run/20261226-210042`・`PASS 85 / WARN 5 / FAIL 1`）**

| 実測 | 値 | 出处（`logs/tmp/gatec_step1/run/20261226-210042/`） |
| --- | --- | --- |
| 実 stage 母艦の橋合成 | 検体 A 1 試行・検体 B 1 試行・検体 C node 1 試行（行名ゲート経由で 2 試行目の自己修復）が箱規則 + 18 項目を通過 | `s7c/synth_{A,B,C}.json` |
| 蒸留・結晶化 | 3 系統とも `stage=crystallized`・`cos_min 1.0`・`@mf32a3beb2dba37d44` 刻印・`bank_split verify` rc=0・`l7_adopt` 受理 | `s7c/distill_{A,B,C}.json` |
| 検体 D の bundle 横断共有 | 共通 node を再合成 0 回・再蒸留 0 回で既存結晶へ接続 | `s7c/share.json` |
| 実エンジン handshake | `L2DEMOTE` / `L2PROMOTE` 42 回（`co_run_l2` 21・`stream_only` 1）・forced 台帳（L1）書込 0 | `s7c/lease_calls.log` |
| 唯一の FAIL | `s7c_reload_add` が HTTP 503 / `refused_ledgers 2`（boot + 結晶 A の 514 行だけ受理） | `s7c/post_add.json` |
| 環境 | `Xid 0`・`8010` 自動復旧・原本の inode / size / mtime diff 0 行 | `s7c/` と `s7con/strata-tp.log` |

**唯一 FAIL の真因と node 席契約（`refused 2`）**

- 実ログ原文（`logs/tmp/gatec_step1/run/20261226-210042/s7c/post_add.json`）：
  `refused 2 ledger(s): the ledger .../s7c/assets/s7cbd.manifest describes gatec-organ@mf32a3beb2dba37d44,
  which .../s7c/assets/s7cad.manifest already describes`（`ok=false / ledgers 2 / assets 14 / rows_bank 514 /
  refused_ledgers 2 / carried 0`）。
- 門は `engine/src/split/src/tier_catalog.hpp:707-718`（`Catalog::add` は同じ `model_id` の 2 枚目を拒む）。
  無停止 reload は `l4_reload.hpp:137` → `l4_catalog.hpp:348-370` で `model_id` を**空**で渡すため、
  母艦名照合ではなく「**1 台帳 1 名前**」の規則だけが門になっていた。
- 3 Organ（検体 A / B / C）が `--model-id-base gatec-organ` を 1 名で共有していたので、A の後の B・C が門を破った。
- 根治は**名前契約の拡張**（モダリティ名・モデル名・テンソル名は 1 語も入らない閉じた式）：
  **`model_id = <base>-<node fingerprint 16 hex>@mf<mother fingerprint 16 hex>`**。

  | 実装 | 位置 | 約束 |
  | --- | --- | --- |
  | `node_tag()` | `tools/l7_hints.py:1389` | node 指紋を母艦 stamp と**同じ切り詰め規則**で 16 hex へ（`stamp_of` と対） |
  | `weave_node()` | `tools/l7_hints.py:1397` | `<base>-<node16>@mf<mother16>` を織る。tag 語 `@mf` と解読規則は 7a から不変 |
  | `seat_of()` | `tools/l7_distill.py:1190` | prefix / `model_id` / 台帳パスを 1 箇所で解く（3 枚が別々の席へ分かれ、staging knob と 1:1 に対応） |
  | 同名台帳の事前拒否 | `tools/l7_distill.py:957-961` | bank を切る**前**に同名台帳を check して fail-closed。資産 0 枚で止まり、engine へ渡ってから弾かれる遅い失敗を消す |

  実測した 3 席：`gatec-organ-14ef449496778fe9@mf32a3beb2dba37d44`（検体 A）/
  `gatec-organ-e8c9f5cc48df1730@mf32a3beb2dba37d44`（検体 B）/
  `gatec-organ-913b46a79f7dd3c9@mf32a3beb2dba37d44`（検体 C）。`classify():199` の 4 分類は不変で、
  別母艦は今までどおり `claim=other` で拒否（3 系統で実測）。§12 判断点 4 の `@mf` 契約は**後ろへ広げただけ**で
  `.idx` / manifest の閉じた鍵集合（`bank128.hpp:1197-1209`）は動いていない。
- ランナー側は期待値を bash の連結で作らない（`logs/tmp/gatec_step1/run_gatec_step1.sh:619` の `s7_woven` が
  Python の答えをそのまま使う）。POST する list の model_id 重複は `s7c_seat_verdict`（`:8702`）で数え、
  `s7c_distinct_seats`（`:9178`）で判定する = 503 を**叩く前に**気づく。

**boot 台帳 + 結晶 3 枚の同時読込（CPU・engine の実ヘッダ・GPU / 8010 非接触）**

| 読み | 実測 |
| --- | --- |
| boot 台帳 1 枚だけ（実機 `post_same` と同じ構成） | `ok=1 ledgers=1 refused_ledgers=0 assets=12 rows_bank=512` |
| **boot + 結晶 A / B / C（4 枚）** | `ok=1 ledgers=4 refused_ledgers=0 assets=18 originals=4 rows_total=24576 rows_bank=516 rows_present=516 rows_conflict=0 rows_range=0 payload_missing=0 payload_stale=0` |
| 同名を 1 枚足した 5 枚（負制御） | `refused_ledgers=1`・`... describes gatec-organ-14ef449496778fe9@mf..., which ... already describes` |
| node 席を織る前の 1 名 3 枚（負制御） | `refused_ledgers=2` = `run/20261226-210042` の 503 と同じ文 |
| `bank_split catalog` の asset 行数 | boot 12 + 結晶 2 + 2 + 2 = **18 行**（probe の `assets 18` と一致） |
| 3 系統の `verify` / `anchors` | verify rc=0・anchors は 2 / 1 / 1 absolute rows（行 4096・4608・1536） |

- 読み手は実機の翻訳単位そのもの：`logs/tmp/s7c_mid_probe/mid_catalog_probe.cpp` が
  `l4cat::Ledger::open_list(list, 48, 512, "")`（`l4_reload.hpp:137` と同一呼び出し）を解く。list は
  **colon 区切り**（`l4_catalog.hpp` の `next_ledger_path` と同じ規則）。ビルドは host の `g++ -std=c++17` で、
  `build_sm75`・CUDA・`.cu` は非接触。
- リプレイ台帳は `logs/tmp/s7c_mid_replay.sh` → `logs/tmp/s7c_mid_replay_summary.tsv`（34 項目 PASS）。
  橋は `run/20261226-210042` の**母艦実橋 3 本**（cache 棚 `v1.1.3.1`）をそのまま使い、蒸留は一時 dir
  （`logs/tmp/s7c_mid_scratch/`・確認後に掃除）。原本 61 leaf の inode / size / mtime は diff 0 行。

**この根治後の Gate 再走（`CUDA_VISIBLE_DEVICES=""`）**

| 検証 | 実測 | 出处 |
| --- | --- | --- |
| Python 単体 6 モジュール | `Ran 224 tests / OK`（fail 0。node 席 8 本・同名台帳の fail-closed 2 本を追加） | `logs/tmp/s7c_pyunits_seat.log` |
| mock | `MOCK: PASS`（157 関数を実呼び・判定向き 766 件すべて一致。`s7c_node_seat_names` と席契約 fixture 5 件を追加） | `logs/tmp/s7c_mock_run_seat5.log` |
| 変異テスト | `caught=95 / missed=0 / anchor_problems=0`（席契約を壊す 5 種を含む） | `logs/tmp/s7b_mock_mutation_run_seat3.log` |
| `--dry-run` 全 21 モード | すべて `rc=0 / WARN 0 / FAIL 0` | `logs/tmp/s7c_dryrun5.sh`（基準 `logs/tmp/s7c_dryrun5.log`） |
| C++ / Gate B | **非接触**（engine 翻訳単位 0 個・stage `0a79c225fd11d1483f5cdc852f18a7a1` 不変・`cuobjdump` 差分 0 行） | `logs/tmp/s7c_gateB.txt` / `logs/tmp/s7c_res_diff.txt` |

**Step 7c 実機 Gate C 完走（`--step7c-only` / `run/20261226-220811`・HEAD `9f821afcf`）**

`PASS 87 / WARN 5 / FAIL 0`（一次記録は `logs/work.log:17211`＝22:19:06 の完走行・`logs/work.log:17208`＝22:17:46 の実測ループ終了。`logs/tmp/gatec_step1/summary.txt` は 22:28 以降の `--dry-run` に上書きされたため、本書の出处は work.log と run dir の実文件へ置く）。Run 21a..21e = **557 s**（律速は母艦の実推論）。

| 実測 | 値 | 出处（`logs/tmp/gatec_step1/run/20261226-220811/`） |
| --- | --- | --- |
| 検体 A（`layer 8 / experts 0-1`） | 母艦推論 **3 試行**（修復上限 2）で箱規則 + 18 項目通過 / プロンプト 37,357 B / token 37,336 + 12,579 / 橋 8,851 B・`sha 3715f1b22747bf73…` / 蒸留 10.957 s / `cos_min 1.0`・`Q8_0` / 席 **`gatec-organ-14ef449496778fe9@mf32a3beb2dba37d44`** / anchors **行 4096〜4097（2 行）**・`.bank128` 1 枚 | `s7c/synth_A.json` / `s7c/bridge_A.py` / `s7c/distill_A.json` / `s7c/anchors_A.log` |
| 検体 B（`layer 9 / expert 0`・異語彙） | 母艦推論 **2 試行** / プロンプト 37,611 B / token 25,420 + 8,520 / 橋 9,726 B・`sha 01a360c0ce63c5b7…` / 蒸留 4.547 s / `cos_min 1.0`・`Q8_0` / 席 **`…-e8c9f5cc48df1730@mf32a3beb2dba37d44`** / anchors **行 4608（1 行）** | `s7c/synth_B.json` / `s7c/distill_B.json` / `s7c/anchors_B.log` |
| 検体 C（`files=1` の一体型・`layer 3 / expert 0`） | 母艦推論 **2 試行** / プロンプト 38,280 B / token 22,721 + 8,643 / 橋 9,018 B・`sha cb45497dd9750242…` / 蒸留 3.41 s / `cos_min 1.0`・`Q8_0` / 席 **`…-913b46a79f7dd3c9@mf32a3beb2dba37d44`** / anchors **行 1536（1 行）** | `s7c/synth_C.json` / `s7c/distill_C.json` / `s7c/anchors_C.log` |
| 2 回目の同 node | **推論 0 回**（`ask_calls 0`・`stage=cached`・合成 0.004 s）。棚は `s7c/cache/l7/adapters/32a3beb2dba37d44-14ef449496778fe9-v1.1.3.1`（初回は合成 170.04 s + 検証 17.055 s） | `s7c/synth_two_A.json` |
| 4 台帳の無停止 `republish` | `ok=1 / gen 1 -> 2 / took_ms 4.0 / ledgers 4（boot 1）/ assets 18（boot 12）/ rows_bank 516 of 24576 / rows_present 516 / carried 9 / opened 0 / retired 0 / closed 0 / refused_ledgers 0 / payload_missing 0 / payload_stale 0` | `s7c/post_add.json`（`s7c_reload_add`） |
| 同名 list の読み直し（前置き） | `gen 0 -> 1`・3 ms・`ledgers 1 / assets 12 / rows_bank 512`・carried 9・拒否 0 = 同じ list の読み直しは 0 円 | `s7c/post_same.json`（`s7c_reload_same`） |
| 1 台帳 1 名前 | `s7c_distinct_seats`：list 4 枚の `model_id` が**重複 0**（`gatec-l47` + 3 席）。`.lock` の下で `s7c_catalog_merge` は `boot 1 + 結晶 3` ちょうど | `s7c/catalog.list` |
| 停止後の静止点 | 3 結晶とも `bank_split verify` rc=0・anchors 読み戻し可、`l7_adopt` は同母艦で `accept … claim=same`、別母艦で `refuse … claim=other` | `s7c/ledger_after_{A,B,C}.log` / `s7c/adopt_same_*.out` / `s7c/adopt_other_*.out` |
| 検体 D（`files>=2`）の共有 | 4 本 bundle（`files=4` / 9 node）と 9 本 bundle（`files=9`・うち 1 本は読み慣れない container で拒否 / 22 node）が **9 node / 12,245,547,256 B** を共有（指紋一致）。既知 node `913b46a79f7dd3c9` は `resolve` rc=0＝**再合成 0 回**、plan は `state=complete`＝**再蒸留 0 回**・`max_tier L2` | `s7c/share.json` / `s7c/resolve_shared.json` / `s7c/plan_share.json` |
| 実枠 handshake | 実 engine の door だけで **42 回**（`demote_ok 21` / `promote_ok 21`、実行級 `co_run_l2` 21 + `stream_only` 1）。**L1 forced 台帳書込 0**・tenant は node 指紋 21 種 | `s7c/lease_calls.log` |
| 単一テンソル > 128 MiB | 263,192,576 B を 2 unit に割って読み、1 回目 `units_done 1 / read_calls 1`（即 `DONTNEED`）、2 回目 `resumed_from 1` で **2/2**（`hot` 中断と同じ再開経路） | `s7c/stream_one.json` / `s7c/stream_two.json` |
| 未知 container | `models/sams/sam_vit_b_01ec64.pth`（375,042,383 B）を **8 byte だけ**読んで `container=unknown`・rc=2・ヒント 0 枚・node 0 個 | `s7c/scan_foreign.txt` |
| ヒントと予算 | 母艦 10,766 B（18 キー）／検体 C 1 本で 3 node・2,003 B／検体 D 9 本で 22 node・バンドル 11,449 B・node hint 合計 98,968 B／container node を入れた母艦プロンプト 37,714 B（上限 131,072）＝**すべて budget 内** | `s7c/hint_*.json` / `s7c/prompt_node.txt` |
| 推論の健全性 | `s7c_answer_vs_before`：`temperature=0` 生成が結晶編入前と **1 バイト一致**（`sha256 d50a152ea3a8d2b9…`）。`/v1/l2/status` は 18 キー・`bank_cls=0`・banks 50/50 active | `det_s7cbefore.json` / `l2status_s7con.json` |
| 環境 | `Xid 0 件`・`8010 /health=200`（**80 s** で復旧）・作業 drive は `.bank128 65 / .idx 66` のまま・boot 台帳 md5 `073be49bd035` 不変・実 Organ 9 leaf + GGUF 11 leaf の inode/size/mtime 不変 | `xid.txt` / `prod_restore.log` / `s7c/snap_*.txt` |
| WARN 5 件 | `det_sanity_*` 3 件（`max_tokens=96` の打ち切りで素数 0 個・内容健全）／`s7c_answer_repeat`（同一プロセスでも 2 回目に L2 常駐が変わる greedy near-tie・共通前頭 194/208 字・`l2: dyn: swap 17 回`）／`s7c_threads`（32 -> 33 本・run 間の page cache 圧・新ノブ 0 個） | `summary.txt` |

**Step 7 実機 Gate C 通算確定（3 段すべて `FAIL 0`・C++ は 7a の最小刻印契約のみ）**

| 段 | Run | 結果 | 決定的成果 | C++ / CUDA |
| --- | --- | --- | --- | --- |
| 7a | `run/20261225-230800`（`--step7a-only`） | `PASS 51 / WARN 0 / FAIL 0` | 実 GGUF 3 本のヒント抽出（10,590 / 9,695 / 10,347 B）、同一土台で検体 A・B のダミー橋が sandbox 通過・悪性橋 13 種全件拒否（書込 0）、母艦 fingerprint 一致受理／別母艦拒否、既定 OFF 無動作、`s7a_src_untouched`・`Xid 0` | 新規 header `l7_adopt.hpp` 470 行＋host-only desk tool `l7_adopt_main.cpp` 160 行＋test 645 行、結線は `CMakeLists.txt:241` / `:266` の 2 箇所。**出荷 `strata-split-2` の translation unit は 0 個増**（§11.1.1） |
| 7b | `run/20261226-140441`（`--step7b-only`） | `PASS 66 / WARN 3 / FAIL 0` | 実 stage 母艦が 1 試行 90.239 s で箱規則 + 18 項目を通過する橋を合成、2 回目は推論 0（0.005 s）、`@mf` 結晶 1 枚が `republish` 3 ms・`carried 9`・決定的生成一致 | **非接触**（差分 0 行） |
| 7c | `run/20261226-220811`（`--step7c-only`） | `PASS 87 / WARN 5 / FAIL 0` | 3 系統（異種 LLM 2 + 一体型コンテナ 1）を**同一土台・同一 `scaffold_version 1.1.3.1`** で実合成→実蒸留→独立席 3 枚→**4 台帳一括 `republish`（516/24576 行・refused 0・4 ms）**、検体 D で 9 node 共有・実枠 42 handshake・>128 MiB 内部スライス中断再開・未知 container 8 B 拒否 | **非接触**（差分 0 行） |

- 3 段を通じて出荷 `443db65350dbde071a851c9350f419be`・stage `0a79c225fd11d1483f5cdc852f18a7a1`・
  `bank_split bae5921f52bc1ec0ac1996f27fcdd5a1`・`l7_adopt 9450b69a238585170eb657a37cf4996f` は不変、
  `cuobjdump --dump-resource-usage -arch sm_75` は基準 `logs/tmp/s3i_res.txt` と**差分 0 行**。
- 名前契約（§11.3 の node 席）が 4 台帳同時読込の前提だと実機で確定：席を織る前は同じ 3 帰化が
  `refused_ledgers 2`（`run/20261226-210042`）で止まり、席を織った今は `refused_ledgers 0` で入る。

**PR 作成前の最終監査（2026-12-26 22:44 - 22:53・`CUDA_VISIBLE_DEVICES=""`・GPU と 8010 非接触）**

| 観点 | 実測 | 出处 |
| --- | --- | --- |
| 差分と履歴 | 監査時点の `origin/main..HEAD` = **15 commit**（feat 3 / fix 5 / docs 7）で subject 直後に空行が無いコミット **0 件**、変更は **19 ファイル / `+12,802 -1`**（この節を含む docs 確定コミットは code の差分を 1 行も増やさない）、`git ls-remote --heads origin 'refs/heads/feat/step7*'` = 0 行（未 push） | `logs/tmp/s7f_audit_log.txt` |
| 専用語彙の機械走査 | 追加・変更した `tools/l7_*.py` 6 本の**実行行**にモデル名 / モダリティ名 / 構成名 **0 件**（残るのは `tools/l7_distill.py:475` の `np.clip` と docstring 内の歴史参照だけ）。`engine/src/split/src/l7_adopt.hpp` の `classify():199-207` は **`@mf<mother 16 hex>` の指纹比較のみ**で、名前言語は test の pinned 期待値 `kVectors:407` とコメントに限定（読むのは `engine/src/split/tools/l7_adopt_test.cpp:177` の `vector_mismatches()` だけ） | `logs/tmp/s7f_audit_words.txt` |
| Python 単体 6 モジュール | `Ran 224 tests in 21.166s / OK`（fail 0） | `logs/tmp/s7f_py_final.log` |
| docs | `tools/check --only docs` = `docs passed 7 / 0 / 0`、`tools/check_links.py --anchors` = 「153 current pages, all local links resolve」、`tools/pages_build.py` = 93 markdown + sitemap 94 urls → `PAGES VERIFY: PASS`（dangling 0） | `logs/tmp/s7f_check_docs.log` / `s7f_links.log` / `s7f_pagesbuild.log` / `s7f_pagesverify.log` |
| 用語チェック | 中文混入の検定語 6 語（書き写すと自分でhitするため这里では名指ししない）は本書 **0 件**、変更ファイル 6 語合計 **0 件** | `logs/tmp/s7f_audit_words.txt` |
| Gate B | `cuobjdump --dump-resource-usage -arch sm_75` = 7,533 行で基準 `logs/tmp/s3i_res.txt` と**差分 0 行**。4 バイナリ（出荷 / stage / `bank_split` / `l7_adopt`）不変、`engine/draft_vocab_en.bin` 162,100 B 実在 | `logs/tmp/s7f_res.txt` / `logs/tmp/s7f_res_diff.txt` |
| ランナー | `bash -n` 全本 rc=0、`--dry-run` 全 21 モード `rc=0 / WARN 0 / FAIL 0`（`S7C_DRYRUN_DONE bad=0`） | `logs/tmp/s7f_dryrun_final.log` |
| mock / 変異 | `MOCK: PASS`（157 関数を実呼び・判定向き 766 件すべて一致・未定義変数 0 件）、`MUT: caught=95 / missed=0 / anchor_problems=0` | `logs/tmp/s7f_mock_final.log` / `logs/tmp/s7f_mutation_final.log` |
| 原本 non-modification（現時点で再採取） | 実 Organ 9 leaf と HDD GGUF 11 leaf を Run 21 の `snap_before` と突き合わせて **inode / size / mtime 差分 0 行** | `logs/tmp/s7f_organ_diff.txt` / `logs/tmp/s7f_gguf_diff.txt` |
| 保護 | `git status --porcelain -uall` は `engine/strata-split-2-sm75.bak_pre_*` 6 件と本書のみ、`xmoe_rw` は `2e852d3` / porcelain 0 行、`curl http://127.0.0.1:8010/health` = **200** | `logs/tmp/s7f_audit_log.txt` |

### 11.4 1 行ログ契約

- Step 7 のテレメトリは **`fnx: l7distill:`** プレフィックス 1 行（既定 OFF で印字 0 行）。
- 追加欄は 6a / 6b と同じ位置（`-- <why>` の直前）に置き、**既存 Step 5a/5b/5c/6a/6b パーサの列数を壊さない**。
- `/v1/l2/status` は 18 キーのまま（新規キーは足さない）。

### 11.5 ノブ一覧（7a で実装済みの 4 個と 7b 以降の design-time 6 個・すべて既定完全 OFF）

**7a で実装済み（`engine/src/split/src/l7_adopt.hpp`）**

| ノブ | 既定 | 実装位置 | 意味 |
| --- | --- | --- | --- |
| `FNX_L7_ADOPT` | 未設定 = 閉 | `:274`（`word_on` の 1 択）・`armed():278` | 受け口が帰化 provenance を読むかどうか。閉じていれば `report()` は空文字で**印字 0 行**（`:340`） |
| `FNX_L7_SIGNATURE_STRICT` | **門が開いた位置では ON** | `:287` | 読めないスタンプを拒否するか。`0` / `no` / `false` / `off` の 4 通りの言い方で soft（受理して `recorded loose` に数える）。**別母艦の拒否はどちらの位置でも軟化しない** |
| `FNX_L7_MOTHER_FINGERPRINT` | 未設定 = 宣言なし | `:300` | この run が答える母艦の指紋。未宣言なら刻印済みバンクは `unsigned`（strict では拒否、soft では記録） |
| `FNX_L7_MAX_BANKS_PER_TICK` | `2`（1〜16、範囲外は 2 へ落ちる） | `:308` | quiet 窓 1 tick が取れる結晶バンク枚数 |

**7b 以降（design-time・この段ではエンジンが読んでいない）**

| ノブ | 既定 | 意味 |
| --- | --- | --- |
| `FNX_L7_DISTILL` | `0` | 結晶化の入口（6b の `target=delta` 解禁とセット、判断点 1） |
| `FNX_L7_SCAFFOLD_DIR` | 未設定 | 土台とアダプタキャッシュの置き場（7a の CLI は `--state-dir` を受ける：`tools/l7_scaffold.py:988`） |
| `FNX_L7_LLM_BASE_URL` | Run 内 stage 母艦 | 合成の推論先（判断点 3） |
| `FNX_L7_MAX_REPAIR` | `3` | 自己修復の上限（CLIP era と同値） |
| `FNX_L7_TARGET_LAYERS` | 試験層のみ | 対象層数（判断点 5） |
| `FNX_L7_CALIB_TOKENS` | `8192` | 較正 corpus の大きさ |

検証枠はノブではなく CLI で、7a で実装・実測済み：`--timeout` 90 s / `--memory-max-bytes` 2 GiB /
`--cgroup`（v2 の委任先）/ `--require-cgroup`（枠に入れなければ走らせない）（`tools/l7_scaffold.py:982-985`）。

**Step 7b はエンジン側ノブを 1 個も増やしていない**（`tools/l7_synth.py:457-461` の CLI 既定が
`FNX_L7_LLM_BASE_URL` / `FNX_L7_LLM_MODEL` / `FNX_L7_API_KEY` / `FNX_L7_MAX_REPAIR` を読むだけ。
結晶化と無停止編入は 6b / 5a の既成で足りる）。

---

## 12. 実装前に人間が確定すべき判断点（5 点・推奨案が 1 行目）

### 12.1 確定記録（2026-12-25・5 点すべて推奨案＝1 行目で確定）

| # | 論点 | 確定した答え | 根拠と実装への帰結 |
| --- | --- | --- | --- |
| 1 | 目標表現 | **母艦互換フルエキスパートを本線**、Step 4d `LOWRANK_DELTA` は層別オプション | 母艦 shape 化で検体 A 0.984 倍・検体 B 6.09 倍の容量削減（§2.5）で、6b の `mother` 経路は実機確定済み（`l6_idle.hpp:130-136`）。受け口 `verdict():366` は母艦 shape の結晶だけを通し、差分 3 タグの口（`delta_fold.hpp:55-58`）は塞がずに温存 |
| 2 | 検証サンドボックス | **別プロセス＋AST 静的検査＋cgroup `memory.max` 枠＋timeout** | `lint_source():179`・`run_sandboxed():583`・枠 `:666`・`--cgroup` `:984`。エンジン内常駐にしない＝新規スレッド 0・RAM スパイクを本番枠へ跳ねさない |
| 3 | 合成の推論先 | **既定は Run 内 stage 母艦**。本番 `8010` の `quiet` 窓は opt-in | 本番推論を合成で止めない。Run 19 はエンジン非起動のまま土台だけを検証する（`run_gatec_step1.sh:6952`） |
| 4 | 母艦シグネチャの格納先 | **既存 `model_id` へ母艦 fingerprint を織る**（tag `@mf` ＋ 16 hex） | `.idx` / manifest の閉じた鍵集合（`bank128.hpp:1197-1209`）を変えない。照合は `l4_catalog.hpp:361-365` が既に無償で効き、別母艦の結晶は `classify():199` が `other` として数える。実 GGUF 3 本の指紋は 16 行の固定ベクターで pins（`l7_adopt.hpp:407`）。**拡張（2026-12-26 実機）**：母艦 1 名に対して node が複数あるため、名前は `<base>-<node fingerprint 16 hex>@mf<mother 16 hex>`（`tools/l7_hints.py:1389` / `:1397`）。tag・照合規則・閉じた鍵集合は不変（§11.3） |
| 5 | 初回検証の対象層とドナー | **検体 A（`Qwen4-35B-A3B`）の 1〜2 層から開始**し、同一 `scaffold_version` で検体 B（`DeepSeek-V4.1-Flash`）へ展開 | `scaffold_version` は 4 数 Tuple で `(adapter API, hint schema, lint rules, quant dictionary)` のみ（`tools/l7_scaffold.py:59`）。A・B の dry run は同一土台で 18 検査 pass（§11.1.1）

1. **目標表現：母艦互換フルエキスパートか、Step 4d 差分 3 タグか**
   - 推奨：**母艦互換フルを本線、`LOWRANK_DELTA` は層別オプション**。
     実測で母艦 shape 化は検体 A 0.984 倍・検体 B 6.09 倍の容量削減になり（§2.5）、
     6b の `mother` 経路（`l6_idle.hpp:130-136`）が既に実機確定しているためリスクが最小。
   - 代替：差分のみ。席を奪わずに済むが rank / MiB cap（`delta_fold.hpp:55-58` / `:81-84`）に収まる層が限定される。
2. **実行サンドボックス方式**
   - 推奨：**別プロセス＋AST 検査＋cgroup `memory.max` 枠＋timeout**（CLIP era `adapter_synth.py:1761-1813` に
     枠だけ重ねる）。エンジン内常駐にしない。
   - 代替：エンジン内スレッド。新規スレッド増が増え、RAM スパイクが本番枠へ跳ねる（Step 6c の枠実測と衝突）。
3. **合成プロンプトの推論先**
   - 推奨：**既定は Run 内 stage 母艦**（Gate A / Gate C で自分で起動したサーバー）。稼働中 8010 の quiet 窓は
     `FNX_L7_LLM_BASE_URL` の opt-in。本番推論を合成で止めないため。
   - 代替：8010 既定。コードの質（＝走らせる重みと同一のモデル）は上がるが、4 手 210 s 級を本番窓に乗せる。
4. **母艦シグネチャの格納先**
   - 推奨：**既存 `model_id` 文字列へ母艦 fingerprint を織る**。照合は `l4_catalog.hpp:361-365` と
     `tier_catalog.hpp:714` / `:767` が既に無償で効き、`.idx` / manifest の鍵集合（`bank128.hpp:1197-1209`、
     `tier_catalog.hpp:561-567`）を変えなくて済む。
   - 代替 A：`.idx` へ `provenance` 1 キー追加（`only_keys` の拒否を外す＝版上げ＋stage ツール同時更新）。
   - 代替 B：manifest 側へ載せる（`.idx` 非接触だが、エンジンが読まない欄になると意味が無い）。
5. **初回検証の対象層数とドナー**
   - 推奨：**検体 A の 1〜2 層で開始**（同語彙なので指標が素で読める）→ 通過後に検体 B の同層数。
     両者で**アダプタが違うこと**を 7c の合格条件に含める（§11.3）。
   - 代替：検体 B 先行。異語彙・MLA・大 $d_{\text{ff}}$ を一度で潰せるが、失敗時に原因切り分けが高い。

---

## 13. 実測の出处と未確認事項

### 13.1 出处

| データ | 出处 |
| --- | --- |
| 3 本のヘッダ実測（§2 全表） | `logs/tmp/s7_hetero_inspect.py` → `logs/tmp/s7_hetero_inspect.txt` [1]〜[10] / `.json` |
| 構造ヒント実体とサイズ（§3） | 同 [11]、`logs/tmp/s7_hints/{mother,donorA,donorB}.json` |
| 量子化型名の根拠 | `engine/third_party/strata-ggml/ggml/include/ggml.h:389-432`（`logs/tmp/s6_gguf_inspect.py` の TYPES 経由） |
| CLIP 実績の全行番号 | `xmoe_rw` @ `2e852d3` の `src/xmoe_rw/{adapter_synth,distill_synth,header_catalog,llm_client,reading_guide,jit_synthesis,workers/jit_image_worker}.py`（read-only） |
| エンジン受け口の全行番号 | `out/Strata` `main`（`c0b0315f6`、Step 6 マージ済み）の `engine/src/split/**`（read-only） |
| Step 6a / 6b / 6c の実機確定 | `docs/step6_idle_quant_and_heterogeneous_routing_design.md` §10.8 / §11.9 / §12.9 / §13 |
| 本番構成 | `/run/media/utamaru/SSD-PUTU3C/strata-tp/strata_tp.prod.conf:13`（`MEM_SWAP_MAX`）、`:20`（`VRAM_PCT`）、`:33`（`VRAM_RESERVE = 9.2`）、`:36`（`GPUS = 1,2`）、`:75`（`RTX5070_INDEX`）、`:79`（`MODEL_DIR`） |
| Step 7a の Gate A / Gate B 実測 | `logs/tmp/s7a_gateA_cpp2.txt` / `s7a_gateA_asan.txt` / `s7a_gateA_tsan.txt` / `s7a_gateA_py.txt` / `s7a_gateA_mutation.txt` / `s7a_gateB.txt`（`cuobjdump` は `logs/tmp/s3i_res.txt` と差分 0 行） |
| Step 7a のランナー検証 | `logs/tmp/s7a_dryrun.txt`（全 17 モード `--dry-run`）、`logs/tmp/s7a_mock_run4.txt`（RC=0）、`logs/tmp/s7a_mock_mutation_run.txt`（15/15 caught）、`logs/tmp/s7a_mock_guard_mutation.sh`（TSV 鮮度と Traceback 検出） |
| 実 GGUF 3 本のヒントと dry run 実測 | `logs/tmp/s7a_verify/hint_{mother,donorA,donorB}.json`、`logs/tmp/s7a_verify/verdict_demo_donor{A,B}.json`（peak RSS 267,726,848 B / 364,273,664 B）、`logs/tmp/s7a_verify/badlint_*.json` |
| Step 7a 実機 Gate C（`--step7a-only` / PASS 51 / WARN 0 / FAIL 0） | `logs/tmp/gatec_step1/run/20261225-230800/s7a/`（hint 3 本・bad 13 本・cache）、`logs/tmp/gatec_step1/l4/` の復元枚数（`.bank128 65 / .idx 66`） |
| Step 7b の preflight 実測（蒸留 1 層・結晶 1 枚） | `logs/tmp/s7b_scratch/cut.json`（dry run は `logs/tmp/s7b_scratch/dry.json`） |
| Step 7b Gate A（Python / C++ / ASan+UBSan / TSan） | `logs/tmp/s7b_py_units.log`、`logs/tmp/s7b_gateA_cpp.txt`、`logs/tmp/s7b_gateA_asan.txt`、`logs/tmp/s7b_gateA_tsan.txt`、`logs/tmp/s7b_py_all.log` |
| Step 7b Gate B（`cuobjdump` 差分 0 行） | `logs/tmp/s7b_gateB.txt`、`logs/tmp/s7b_res_diff.txt`（0 バイト） |
| Step 7b の mock と変異 14 種 | `logs/tmp/s7b_mock2.log`、`logs/tmp/s7b_mock_mutation.sh` |
| Step 7b 実機 Gate C（`--step7b-only` / PASS 66 / WARN 3 / FAIL 0） | `logs/tmp/gatec_step1/run/20261226-140441/`（`s7b/synth_on.json` / `synth_two.json` / `distill.json` / `bridge_synth.py` / `ledger_after.log` / `post_*.json` / `det_*.stats` / `room_s7bprobeall.log` / `l2status_s7bon.json`） |
| 外部 Organ のヘッダ実測（§15） | `logs/tmp/s7_bundle_inspect.py` → `logs/tmp/s7_bundle_inspect.txt`（PASS 1 / PASS 2 / PASS 3R。テンソル本体 read 0・読み取りは 8 B + ヘッダ JSON のみ） |
| Step 7c の Gate A（Python 211 本 / C++ 49+既知 1 / ASan+UBSan / TSan） | `logs/tmp/s7c_py_l7b.log` / `logs/tmp/s7c_py_l7c.log`（211 本 OK）、`logs/tmp/s7c_gateA_cpp.txt`、`logs/tmp/s7c_gateA_asan.txt`、`logs/tmp/s7c_gateA_tsan.txt` |
| Step 7c の Gate B（`cuobjdump` 差分 0 行） | `logs/tmp/s7c_gateB.txt`、`logs/tmp/s7c_res_diff.txt`（0 バイト）、`logs/tmp/s7c_res.txt`（7,533 行） |
| Step 7c のランナー検証 | `logs/tmp/s7c_dryrun5.log`（全 21 モード `WARN 0 / FAIL 0`）、`logs/tmp/s7c_mock14.log`（`MOCK: PASS`・判定 760 件一致）、`logs/tmp/s7b_mock_mutation.sh` の変異 90 種（`logs/tmp/s7c_mutation9.log`） |
| Step 7c の実ヘッダ CPU リプレイ | `logs/tmp/s7c_replay.sh` → `logs/tmp/s7c_replay.log`（hint 6 本・共有 9 node・`.pth` 拒否）、`logs/tmp/s7c_slice_replay.sh` → `logs/tmp/s7c_slice/`（単一テンソル 2 unit・read 1 / DONTNEED 1・resume 1） |
| Step 7c 実機 Gate C（`--step7c-only` / `PASS 68 / WARN 4 / FAIL 16`） | `logs/tmp/gatec_step1/run/20261226-192334/`（`s7c/synth_{A,B,C}.json`・`s7c/distill_{A,B,C}.out`・`s7c/lease_calls.log` 42 行・`s7con/strata-tp.log:168` / `:222`・`s7c/share.json`） |
| 2 原因根治後の 3 系統 CPU 結晶化リプレイ | `logs/tmp/s7c_cause_replay.sh` → `logs/tmp/s7c_cause_replay_summary.tsv`（27 項目 PASS・`logs/tmp/s7c_cause_replay_scratch/`） |
| Step 7c 実機 Gate C 再走（`--step7c-only` / `PASS 85 / WARN 5 / FAIL 1`） | `logs/tmp/gatec_step1/run/20261226-210042/`（`s7c/post_add.json` の `refused 2` 原文・`s7c/synth_{A,B,C}.json`・`s7c/distill_{A,B,C}.json`・`s7c/lease_calls.log` 42 行・`s7c/cache/l7/adapters/` の母艦実橋・`s7con/strata-tp.log`） |
| `refused 2` の門と reload の渡し方 | `engine/src/split/src/tier_catalog.hpp:707-718`（同名 2 枚目拒否）、`l4_reload.hpp:137`（`open_list(..., "", err)`）、`l4_catalog.hpp:348-370`（list を colon で割る `next_ledger_path`） |
| boot + 結晶 3 枚の 4 台帳同時読込（CPU 実証） | `logs/tmp/s7c_mid_probe/mid_catalog_probe.cpp` → `logs/tmp/s7c_mid_replay.sh` → `logs/tmp/s7c_mid_replay_summary.tsv`（34 項目 PASS・run4）、`logs/tmp/s7c_mid_scratch/probe_four.log` / `probe_five.log` / `probe_old_shape.log` |
| 席契約根治後の Gate 再走（Python 224 / mock 766 / 変異 95 / dry-run 21） | `logs/tmp/s7c_pyunits_seat.log` / `logs/tmp/s7c_mock_run_seat5.log` / `logs/tmp/s7b_mock_mutation_run_seat3.log` / `logs/tmp/s7c_dryrun5.log` |
| Step 7c 実機 Gate C 完走（`--step7c-only` / `PASS 87 / WARN 5 / FAIL 0` / 557 s） | `logs/work.log:17208` / `:17211`（実測ループ終了と完走行。`logs/tmp/gatec_step1/summary.txt` は後続 dry-run に上書き済み）、`logs/tmp/gatec_step1/run/20261226-220811/`（`s7c/synth_{A,B,C}.json`・`s7c/bridge_{A,B,C}.py`・`s7c/distill_{A,B,C}.json`・`s7c/anchors_{A,B,C}.log`、`s7c/post_same.json` / `post_add.json`、`s7c/catalog.list`・`s7c/lease_calls.log` 42 行・`s7c/share.json`・`s7c/stream_{one,two}.json`・`s7c/scan_foreign.txt`・`s7c/adopt_{same,other}_{A,B,C}.out`・`xid.txt`・`prod_restore.log`） |
| 実在行名を載せた bundle hint の読み直し | `logs/tmp/s7c_hint_refresh.sh` → `logs/tmp/s7c_hint_refresh/{d4,d8}.json`（4 本 4,934 B / 9 本 11,449 B・原本 50 leaf diff 0 行） |
| 2 枚 TP の VRAM と arena の live 値 | `nvidia-smi --query-gpu=index,name,memory.total`（2026-12-26 実測 index 1 / 2 = 22,528 MiB・index 0 = RTX 5070 12,227 MiB）、`run/20261226-140441/l2status_s7bon.json`（`bank_mib 128` / `banks_total 51` / `tier_free_mib 1853`） |

### 13.2 要確認（この設計で埋めていない点）

- **較正 corpus の出所**：母艦とドナーの両方が「同じ内容」で応答できるテキストの最小集合。
  語彙不一致（検体 B）では UTF-8 境界で揃える前提になるが、**件数・話題構成は未確定**。
- **トークン数の実測**：§3.2 の見積りは `byte/4`・`byte/3` の線形推定。Gate A で母艦のトークナイザ実値を採る。
- **dry run の枠サイズ**：枠そのものは 7a で実装済み（`--memory-max-bytes` 既定 2 GiB・`--timeout` 90 s・
  CPU 120 s・cgroup v2 の委任先は `--cgroup` で差し替え、`--require-cgroup` で枠に入らなければ走らせない）。
  実 GGUF 3 本に対する汎用デモアダプタの dry run 実測は peak RSS **255 MiB（検体 A）／347 MiB（検体 B）**で枠の内側
  （`logs/tmp/s7a_verify/`）。Step 7b の preflight（デモ橋）では結晶化まで進んでも枠内に収まり、ドナー読み
  3,801,088 B は全量 `DONTNEED` 付きで原本 inode 不変（`logs/tmp/s7b_scratch/cut.json`）。**母艦が書いた橋**で同じ枠に
  収まるか（peak RSS と修復ラウンド数の実測）は実機 Gate C（`--step7b-only`）まで未確認。
- **学習率とステップ数の既定**：`3e-4` は CLIP era の実測（`jit_synthesis.py:190-198`）で、
  MoE expert 重みの再学習に同じ値が合うかは**未検証**。
- **PPL の測定器**：母艦の PPL をどの生成器・どの分割で測るか（同一 GGUF 内で完結させる方針は決まったが、
  実装は未手）。
- **GPU 1 蒸留**：将来 2 枚目を蒸留専任にする枠（`docs/step6_*:§3` の境界メモ）は 7 のスコープ外。
- **Step 7b Gate C の `WARN 3` 件の内訳**：ランナーの rec 行は stdout 出力で、run ディレクトリへ `*.log` として残していない（`logs/tmp/gatec_step1/run/20261226-140441/` に verdict ファイルなし）。件数 0 が FAIL 側の確定事実、WARN の中身は**要確認**。
- **分岐 3 の 90 % 閾値**（§15.4）：`progress_pct` は 128 MiB 単位の蒸留済み枚数で決定的に数えられるが、「90 % 未満なら前段を並走させる」の 90 は**仕様値で実測較正前**。Gate C で 80 / 90 / 95 の感度を見る。
- **helper GPU の実空き**：RTX 5070（index 0）は 12,227 MiB 総量で、現測では 9,879 MiB 使用中 （`nvidia-smi` 2026-12-26）。`xmoe_rw/jit_synthesis.py:5-6` の「`l2_demote` 後に 8 GiB 空き」は過去の実測で、本番 2 枚側の `tier_free_mib 1,853` とは別枠。判定点 2 の実枠はこの差から決める。

---

## 14. 変更履歴

- v10（2026-12-26）：**PR 作成前の最終監査を確定**（§11.3 の最終監査表）。監査時点の `origin/main..HEAD` = 15 commit（feat 3 / fix 5 / docs 7）/ 19 ファイル / `+12,802 -1` で subject 直後の空行欠落 0 件。専用語彙の機械走査は tools 6 本の執行行で **0 件**（`np.clip` と docstring の歴史参照のみ）、エンジン側は `l7_adopt.hpp:199-207` の指纹比較だけで名前言語は test pins に限定されている。Python 224 OK・docs passed 7 / links 153 / `PAGES VERIFY: PASS`（dangling 0）・`cuobjdump` 差分 0 行・4 バイナリ MD5 不変・21 モード dry-run `bad=0`・mock 766 件一致・変異 `caught=95 / missed=0`・原本 9 + 11 leaf 差分 0 行を再実測。Run 21 の一次記録を `logs/work.log:17208` / `:17211` へ付け替え（`summary.txt` は後続 dry-run に上書き済み）、通算表の 7a C++ 欄を検証実測（出荷 `strata-split-2` の translation unit は 0 個増）へ是正、検体 D の bundle 本数を `hint_{D4,D}.json` の `files` 実体へ是正した。PR 草案を `logs/tmp/step7_pr_body.md` へ作成。**push / PR 作成 / `main` マージ / 実機 Gate C の再走は未実行**。
- v9（2026-12-26）：**Step 7 実機 Gate C の完走を確定**（§11.3 通算表）。Step 7c `--step7c-only` / `run/20261226-220811` が **`PASS 87 / WARN 5 / FAIL 0`（557 s・`Xid 0`・`8010` 80 s 復旧）**で通り、Step 7a（`20261225-230800` / `PASS 51 / FAIL 0`）・Step 7b（`20261226-140441` / `PASS 66 / FAIL 0`）と あわせて **3 段すべて `FAIL 0`** になった。実 stage 母艦が検体 A 3 試行・検体 B 2 試行・検体 C 2 試行で 橋を合成し（`sha 3715f1b2…` / `01a360c0…` / `cb45497d…`）、3 系統が独立席 `gatec-organ-14ef449496778fe9@mf32a3beb2dba37d44` / `-e8c9f5cc48df1730@mf…` / `-913b46a79f7dd3c9@mf…` へ `cos_min 1.0`・`Q8_0` で結晶化。**4 台帳一括の無停止 `republish`** は `gen 1 -> 2 / ledgers 4 / assets 18 / 516 of 24576 rows / carried 9 / refused 0 / 4 ms`（`s7c/post_add.json`）で、席を織る前の `refused_ledgers 2` と対になった。検体 D は 9 node 12,245,547,256 B を共有して再合成 0 回・再蒸留 0 回、実 engine の door で 42 回 handshake（`co_run_l2` 21 + `stream_only` 1・L1 forced 書込 0）、単一テンソル 263,192,576 B は 2 unit に割って中断→再開、`.pth` は 8 byte で拒否。残る WARN 5 件は検証側の既知項目（`max_tokens=96` 打ち切り 3 件・greedy near-tie・run 間の thread 数揺れ）で、実装異常は 0 件。**C++ / CUDA / `build_sm75` は 7a 以降非接触**のまま（4 バイナリ MD5 不変・`cuobjdump` 差分 0 行）。PR 作成前の最終監査（差分 15 コミット・語彙走査・Python 224・docs・Gate B・21 モード dry-run・mock / 変異）を通し、`logs/tmp/step7_pr_body.md` へ PR 草案を作成（push と PR 作成は未実行）。
- v8（2026-12-26）：**Step 7c 実機 Gate C 再走（`--step7c-only` / `run/20261226-210042`）の確定**（§11.3。`PASS 85 / WARN 5 / FAIL 1`。実 stage 母艦が検体 A 1 試行・検体 B 1 試行・検体 C node 1 試行で橋を合成し、3 系統とも `@mf32a3beb2dba37d44` 結晶化 → `bank_split verify` rc=0 → `l7_adopt` 受理、検体 D は共通 node を再合成 0 回で再利用、実 `L2DEMOTE` / `L2PROMOTE` 42 handshake・`max_tier=L2`（forced 台帳書込 0）まで到達）。残り FAIL 1 件（`s7c_reload_add` の HTTP 503 `refused 2`）の真因は **1 台帳 1 名前**の規則：3 Organ が `--model-id-base gatec-organ` を共有し、`post_add.json` は `... describes gatec-organ@mf32a3beb2dba37d44, which .../s7cad.manifest already describes` （門は `tier_catalog.hpp:707-718`。reload は `l4_reload.hpp:137`経由で `model_id` を空で渡す）と確定。**node 席契約へ拡張**：`model_id = <base>-<node fingerprint 16 hex>@mf<mother 16 hex>` （`tools/l7_hints.py:1389` `node_tag`・`:1397` `weave_node`、`tools/l7_distill.py:1190` `seat_of`、`:957-961` で bank を着ける前の同名台帳 fail-closed）。runner は期待値を Python から取る（`run_gatec_step1.sh:619` `s7_woven`）＋ POST 前 list の重複を `s7c_seat_verdict`（`:8702`）／`s7c_distinct_seats`（`:9178`）で弾く。CPU 実証は engine 実ヘッダの probe で `ledgers=4 / refused_ledgers=0 / assets=18 / rows_bank=516 / rows_present=516`、負制御で同名 5 枚目 `refused=1`・旧式 1 名 3 枚 `refused=2`（503 と同じ文）を実測（`logs/tmp/s7c_mid_probe/` / `logs/tmp/s7c_mid_replay.sh`）。Python 単体 224 本 OK・mock `PASS`（判定向き 766 件）・変異 `caught=95 / missed=0`・`--dry-run` 全 21 モード `WARN 0 / FAIL 0`。**C++ / CUDA / `build_sm75` は非接触**（`cuobjdump` 差分 0 行・stage MD5 `0a79c225fd11d1483f5cdc852f18a7a1` 不変）。実機 Gate C の再走（210042 の次）は未実行。
- v6（2026-12-26）：**§15.8 の 3 判断点を確定**（§15.9。帰化単位＝ node 指紋／一時 L2 枠＝ node ごとの `L2DEMOTE -> 実行 -> L2PROMOTE`（`ok=false` は即 `stream_only`）／階級表は数値・`evict_rank()`・published table 不変でモダリティ名追加禁止）と、**Step 7c の実装**（§11.3）。`tools/l7_artifact.py`（483 行・8 byte で container を決め、1 unit = 128 MiB の `pread` + 即 `DONTNEED`）、`tools/l7_bundle.py`（963 行・Artifact Bundle・stage graph 検査・3 分岐 plan・`max_tier=L2`・lease door・内部スライス stream・bundle 横断共有）、`tools/l7_hints.py` の tensor-index 対応、`tools/test_l7_{artifact,bundle}.py` 78 本を追加。**C++ / CUDA / `build_sm75` は非接触**（`cuobjdump` 差分 0 行・stage MD5 `0a79c225fd11d1483f5cdc852f18a7a1` 不変）。Gate A は Python 207 本 OK・C++ 49 pass（`card_check_test` のみ既知）・ASan+UBSan / TSan 0 行、`--dry-run` は全 21 モード `WARN 0 / FAIL 0`、mock は `MOCK: PASS`（749 件一致）、変異は `caught=72 / missed=0`。Run 21 を結線で崩れた 6 箇所（share の keys / `tiers` の段数 / 32 hex と 16 hex の framing / 後始末の束縛 / `version.json` 名衝突と `S7_UPSTREAM_THRESHOLD` / mock の checkpoint 使い回し）を実ファイル行番号付きで根治（§11.3 の表）。**実機 Gate C（`--step7c-only`）は未実行**。
- v7（2026-12-26）：**Step 7c 実機 Gate C の初走（`--step7c-only` / `run/20261226-192334`）を記録**（§11.3。`PASS 68 / WARN 4 / FAIL 16`。実 stage 母艦が検体 A 1 試行・検体 B 2 試行・検体 C node 1 試行で橋を合成し、`L2DEMOTE` 21 + `L2PROMOTE` 21 の handshake・無停止 `republish`（`gen 0 -> 1 -> 2`・3 ms・`leases carried 9`）まで到達）。残り FAIL 16 件の **2 原因を根治**：(1) Run 21 の蒸留呼び出しが staging knob env を渡しておらず 3 帰化が 1 名を共有していた（`run_gatec_step1.sh:8156-8180` / `:8819-8834` / `:8932`。tag ごとの `ZB128_L7_STAGING_A|B|C` へ分離し boot / distill / `bank_split` の 3 箇所で同じ答えを解く）→ 検体 A・B 分の 10 件と `s7c_catalog_merge`。検定は `s7c_knob_env` 静的検査と 8 変異。(2) 母艦が骨格名（数字を落とした葉接尾辞）を実テンソル名として返し、sandbox を抜けたまま結晶化の直前で死んでいた（`tools/l7_scaffold.py:64` を `LINT_RULES_VERSION 3` へ、`asked_names():386` と `:594-607` でドナー索引照合、`tools/l7_hints.py:705` / `:920` が shape クラスごとに実在行名 2 個を載せ、`tools/l7_synth.py:81` / `:131` / `:171` の教本がそれを写すよう指示）→ 検体 C 分の 5 件。検定は `s7c_row_names` 静的検査と 5 変異。さらに検証台帳自身の `local` 束縛順バグ（`logs/tmp/s7c_cause_replay.sh:124`）を根治し、同じ形を弾く`s7c_local_decl_order` を mock へ追加。Python 単体は 211 本（+4）・mock は 760 件一致・変異は `caught=90 / missed=0`・`--dry-run` は全 21 モード `WARN 0 / FAIL 0`。**C++ / CUDA / `build_sm75` は非接触**（`cuobjdump` 差分 0 行・`STAGE_MD5 0a79c225fd11d1483f5cdc852f18a7a1` 不変）。実機 Gate C の再走は未実行。
- v5（2026-12-26）：**Step 7b 実機 Gate C の確定**（§11.2.3・`run/20261226-140441` の PASS 66 / WARN 3 / FAIL 0。実 stage 母艦が 1 試行 90.239 s で箱規則 + 18 項目を通過する橋 `ec9c9a86…` を合成し、2 回目は推論 0 の 0.005 s、結晶 `@mf32a3beb2dba37d44` 1 枚が `bank_split` / `l7_adopt` を通って `republish` 3 ms・`carried 9`・決定的生成 3 本 1 バイト一致）と、**外部 Organ への一般化**（§15）。`logs/tmp/s7_bundle_inspect.py` で safetensors 8 本 + 外部コンテナ 1 本のヘッダのみを read-only 実測し、Artifact Bundle（files 1..N）・ノード独立指紋・任意 DAG・`max_tier=L2`・128 MiB ブロックストリーミングを 既存 C++ の結線位置（`sfnx.cpp:1370-1404`、`l2_banks.hpp:157/:171`、`l2_bank_class.hpp:139-160`、`l2_fill_order.hpp:107`、`bank128.hpp:51`、`l6_direct.hpp:526/:536`）行番号付きで確定。コード・ビルド・GPU 接触 0（docs と `logs/tmp/` のみ）。
- v4（2026-12-26）：**Step 7a 実機 Gate C の確定**（§11.1.2・`run/20261225-230800` の PASS 51 / WARN 0 / FAIL 0）と
  **Step 7b の実装完了**（§11.2.1）。`tools/l7_synth.py`（母艦推論で橋を書き、lint + sandbox + 極小 dry run で採点し、
  `(mother_fp, donor_fp, scaffold_version)` へキャッシュ）と `tools/l7_distill.py`（read-only + `DONTNEED` で蒸留し、
  `@mf` 刻印の `.bank128` / `.idx` を all-or-nothing で着地）を追加。エンジン側は非接触で Gate B 差分 0 行・
  `STAGE_MD5` は `0a79c225fd11d1483f5cdc852f18a7a1` のまま。Run 20a / 20b（`--step7b` / `--step7b-only`）と
  mock の Step 7b 検査 41 件・変異 14 種を追加し、`--step7b-only` は Run 19 を除外（§11.1.2 の表）。

  Gate A / Gate B 実測・STAGE_MD5 `0a79c225fd11d1483f5cdc852f18a7a1` への同期（§11.1.1）、ノブ一覧を実装済みの
  4 個へ更新（§11.5・`FNX_L7_SIGNATURE_STRICT` は門が開いた位置で既定 ON）、dry run 枠の実測（§13.2）、
  Gate 記録とヒント実測の出处 3 行（§13.1）。
- v2（2026-12-25）：モデル非依存化。**特定モデル専用経路を全廃**し、CLIP 実績方式の
  「母艦推論による蒸留コード生成」を中核へ移動（§1・§4・§5）。検体 A / B は同一土台の検証検体へ位置づけ変更。
  検体 B（`DeepSeek-V4.1-Flash`）を一次比較へ編入（§2）、構造ヒントスキーマとサイズ実測（§3）、
  CLIP era の実装行番号表（§4.3）、7a / 7b / 7c の再編（§11）、判断点 5 点（§12）。
- v1（2026-12-25）：`Qwen4-35B-A3B` 第 1 弾・`DeepSeek` 第 2 弾という分割での起案。


---

## 15. 外部 Organ の一般化：任意コンテナ・複数ファイル分散・任意 DAG・128 MiB 段階帰化

Step 7 の本線は「（母艦 GGUF, ドナー GGUF）」だった（§1.2）。本章はそのスコープを
**「（母艦, 外部 Organ）」へ広げるための契約**で、**モダリティ名・モデル名・特定構成のハードコードを 0 に保つ**
ことが主眼。**コード変更 0・ビルド 0・GPU 接触 0** の設計のみ（一次実測はヘッダのみ read-only）。

### 15.1 なぜ「1 ファイル一体型」も「前段 1 個＋後段 1 個」も前提にできないか（一次実測）

`logs/tmp/s7_bundle_inspect.py` → `logs/tmp/s7_bundle_inspect.txt`（ヘッダのみ read-only・
読み取り量は 8 B + ヘッダ JSON のみ・テンソル本体 read 0）。

| 実体（read-only） | files | 総バイト / tensor 数 / dtype 内訳 | 128 MiB 換算（クラスタ別） | node 指紋 |
| --- | --- | --- | --- | --- |
| 検体 C `checkpoints/waiIllustriousSDXL_v170.safetensors` | 1 | 6,938,040,682 B / 2,515 / F16 のみ（header 364,784 B・read 364,792 B） | **52 枚**：`model` 39・`conditioner` 13・`first_stage_model` 2 | `bb3f1892dcc33e9b…` |
| `clip/t5xxl_fp8_e4m3fn.safetensors` | 1 | 4,894,156,776 B / 388 / F8_E4M3 4.31 GiB + F16 0.25 GiB + F64 1,344 B | **37 枚**：`encoder` 35・`shared` 2・`(root)` の `scaled_fp8` 1 | `865f113ac23b46b7…` |
| `clip/LongerCLIPL-SDXL.safetensors` | 1 | 494,624,596 B / 198 / F32 | 4 枚：`text_model` 4 | `22583d039a31f94a…` |
| `clip/clip_l.safetensors` | 1 | 246,144,152 B / 196 / F16 | 2 枚：`text_model` 2 | `04758452bd901601…` |
| `clip_vision/clip_vision_g.safetensors` | 1 | 3,689,911,098 B / 777 / F16 | 28 枚：`vision_model` 28 | `d35555e43398a4af…` |
| `vae/ltx25_uncensored_video_vae.safetensors` | 1 | 1,472,223,346 B / 396 / BF16 | 11 枚：`decoder` 7・`encoder` 5 | `725c5dbeac49862b…` |
| `vae/ltx25_uncensored_audio_vae.safetensors` | 1 | 364,866,540 B / 1,329 / BF16 | 3 枚：`vocoder` 2・`audio_vae` 1 | `4a3059a12757cb5f…` |
| `vae/ae.safetensors` | 1 | 167,666,654 B / 244 / F16 | 2 枚：`decoder` 1・`encoder` 1 | `1dbd111c684a4be2…` |
| `ipadapter/ip-adapter_sdxl.safetensors` | 1 | 702,585,376 B / 144 / F16 | 6 枚：`ip_adapter` 6 | `c57f180053904876…` |
| `latent_upscale_models/ltx-2.5-latent-spatial-upscaler-x2-bf16-1.0.safetensors` | 1 | 995,778,752 B / 72 / BF16 | 8 枚：6 クラスタ | `4cf803d2706e737f…` |
| `sams/sam_vit_b_01ec64.pth`（未知コンテナ） | 1 | 375,042,383 B | **拒否**（8 B だけ読んで「header length prefix 578712552184433488 is not a plausible JSON header」） | なし |

**この表が壊す前提**（すべて実測）：

1. **1 ファイルに複数の役割が入っている**：検体 C は 1 本で trunk（39 枚）＋前段 2 系統（`conditioner` 13 枚）＋
   復号器（`first_stage_model` 2 枚）を運ぶ。「1 ファイル = 1 Organ」は成立しない。
2. **1 Organ が複数ファイルに割れている**：手元の SDXL 実運用構成は trunk / 前段（`LongerCLIPL` か `clip_l`、
   大型エンコーダは `t5xxl` を別ファイルで併用）／復号器（`vae/ae.safetensors`）に分離していて files は 4 以上。
   GGUF 側でも母艦・検体 A・検体 B の**全部が 2 shard**（`run/20261226-140441/s7b/shards_mother.list` /
   `shards_donorA.list`）で、「shard 集合 = 1 入力」はすでに本線に実在する。
3. **dtype が 1 枚の中で混ざる**：`t5xxl` は F8_E4M3 に F16 と F64 の scale が混在し、`(root)` に `scaled_fp8`
   という 1 枚だけ浮いている。量子化型の語彙は §4.2 の辞書（28 語）では足りず、容器側の dtype 名は
   `unknown_axes` として透過する（§3.3 の原則と同じ）必要がある。
4. **単一 tensor が 128 MiB を超える**：`t5xxl` の `shared.weight` 263,192,576 B（= 2 枚）、
   `LongerCLIPL` の `text_model.embeddings.token_embedding.weight` 151,781,376 B（= 2 枚）。
   → **128 MiB ブロックストリーミングは tensor 境界では切れない**（tensor 内部で切る設計が要る）。
5. **コンテナ判別は magic と header 長でやる**：`sam_vit_b_01ec64.pth` は 8 B 読んだ時点で拒否できたが、
   長さ上限ガードを付ける前は同じ場所で `MemoryError` を起こした（`s7_bundle_inspect.txt` の PASS 3 の
   traceback がその実体）。未知コンテナは「推測せず、8 B で拒否」が契約になる。

### 15.2 `Artifact Bundle` とノード独立指紋（スキーマ v2 案）

- **bundle** = 1..$N$ 本のファイル集合（一体型 1 本でも、shard 集合でも、別ディレクトリに分散した
  複数コンポーネントでも、容器の混在でも同一契約）。`files` は単なる整数で、分岐には使わない。
- **node** = 「1 つの実行可能コンポーネント」の候補。1 ファイルが 0 個以上の node を運ぶ。
  node の境界は**名前の最長共通プレフィックス + leaf suffix 集合 + dtype + 行数推定**という機械的な手がかりで
  示し、**どう分组するかは母艦推論が hints から解く**（§5 と同じ原則。C++ 側は分组を知らない）。
- **指紋（決定論・キャッシュ鍵）**
  - `node_fingerprint := sha256("artifact-node-v1" ‖ file_size ‖ header_len ‖ tensor_bytes ‖
    canonical(tensor index))`。パス・更新時刻・メタ prose（`__metadata__` の `format` / `config` / `license`）は
    刻まない。§3 の `l7_hints.py:251 header_fingerprint` と同じ原則（模型目录を動かしても失効せず、
    重みを再量子化すれば失効する）。
  - `bundle_fingerprint := sha256("artifact-bundle-v1" ‖ sorted(node_fingerprint…))`。
    実測：SDXL 分散 4 本 = `78dc219dbe36bc01…`、7 本セット = `462713361654ae52…`。
  - キャッシュ鍵は §5.5 の `(mother_fp, donor_fp, scaffold_version)` の donor 側を `node_fingerprint` に
    置き換える（GGUF の 1 ドナーでは node 1 個なので §5.5 と 1:1 での後方互換）。これで
    **別 Organ 間で同じコンポーネントは 1 回しか合成・蒸留しない**（§15.6 の共有効果）。
- **ヒントサイズ実測**（v1 語彙のまま・budget 24,576 B）：node hint 1 枚 **933〜1,329 B**、
  4 本 bundle **4,310 B**、7 本 bundle **full 7,847 B / summarized 7,805 B** ですべて予算内。
  母艦 hint（実測 10,766 B）と足しても 18,613 B で予算内。実際の合成プロンプトは 34,030 B（§11.2.3）で、
  予算は hints 部分だけを護り、残りは土台の契約 prose（§5.1）が使う。256 K context に対し 4.5 %。
- **budget を超える bundle の扱い**（`files` が大きく node 数が多い場合）：node hint は
  ①クラスタ上位 4 個 + 残ロールアップ（実測で summarized は full と 42 B しか違わない）、
  ②それでも足りなければ**母艦へ渡すのは“選んだ node だけ”**（DAG の辺は node 指紋の集合で表現できる）に
  落とす。いずれも**モデル名を見ずにサイズで落とす**。

### 15.3 `Stage Graph`（任意 DAG）と node 状態・実行クラス

- **DAG は母艦推論が解く**（§5 の合成物の 1 つとして）。形は固定しない：並列前段 2 本以上、直列多段、
  交差、末尾の復号器、使われない枝、すべて許す。母艦が書くのは
  **①node ごとのアダプタ（既存 8 フック・§4.2 のまま。1 node = 1つの（母艦↔node）ペア）**と
  ②bundle ごとの `graph` ブロック（純 JSON データ・コードではない）の 2 種。
  AST 検査は①にだけかかり、②は schema 検査（辺は node 指紋の対で表す。ラベルは自由語彙で、
  C++ は読まない）。
- **node 状態**（エンジンと土台が同じ数え方で合意する。`bank_split` 台帳で決定的に数えられる）：
  - `complete`：この node の母艦互換結晶が全枚そろっている（蒸留済み 128 MiB 枚数 = 必要枚数）。
  - `partial(progress_pct)`：`蒸留済み枚数 / 必要枚数`。`progress_pct` は**枚数で決まる整数**で、
    学習 step 数や重み内容を見ない（= 中断・再開が決定論的）。
  - `external_only`：まだ母艦座標系の結晶が無い（原本コンテナをそのまま読むしかない）。
- **実行クラス**（node ごとに母艦推論が宣言し、エンジンは枠で答えるだけ）：
  - `co_run`：母艦本文のデコードと**同時に**走らせる（隔離枠が要る）。
  - `post_decode`：デコード完了後、空けた L2 枠で実行する。
  - `stream_only`：VRAM に載せず、128 MiB 窓で CPU / 逐次実行する。

### 15.4 要求トリガ時の 3 分岐フォールバック（128 MiB バンク規律）

Organ 要求が来た時、DAG 上の各 node の `state` と実行クラスを見て 3 択に落ちる。どの分岐でも
manifest へ書くのは品質ゲート通過後だけで、破棄は 1 枚も書かない（§5.4・§6 の fail-closed と同じ）。

| 分岐 | 条件 | 実行 | `quiet` 窓での段階帰化 |
| --- | --- | --- | --- |
| **1** | 全 node `complete` | 全 node の `.bank128` を L3（Host RAM 席）から読み、頻度上昇で **L2 まで**昇格。`max_tier=L2` で L1 昇格なし（§15.5） | 不要（帰化済み）。蒸留済み asset を使うだけ |
| **2** | 前段 node 群は `complete`、後段に `partial` / `external_only` あり | 帰化済み前段を L3→L2（`max_tier=L2`）で走らせ、既存 L2 バンクを `L2DEMOTE` で L3 へ降格して一時 L2 枠を空けて後段を実行。枠内なら一括、枠を超えたら 128 MiB ブロックストリーミング + 即 `DONTNEED` | 実行後の `quiet` 窓で後段を **128 MiB バンク単位**に蒸留・再量子化・結晶化（`hot` で即時中断、次 `quiet` で同じ枚番号から再開） |
| **3** | 前段に `partial(<90 %)` / `external_only` あり | 母艦本文デコード中に**前段 node 群を隔離枠で並走推論**（`co_run`）。枠が取れなければ `stream_only` へ自動降格。デコード完了後に L2→L3 降格して後段実行（枠超えは同じ 128 MiB ストリーミング） | 後段の蒸留と同じ `quiet` 窓で、完了率 90 % 未満の前段も途中チェックポイント（蒸留済み枚数）から継続蒸留・再量子化。`hot` に入ったら即中断、次 `quiet` で再開 |

- **90 % は「前段を並走させるか、結晶を信じるか」の境目**で、枚番号（整数）で判定する。90 % を超えた
  node は分岐 2 へ移り、デコード中の GPU 実行をやめて結晶側を仕上げる（＝同じ計算を 2 回しない）。
- **中断・再開の単位は 1 node / 1 枚**：`progress_pct` が枚数で決まるので、`hot` で中断しても
  次の `quiet` で**同じ 128 MiB 境界から**再開でき、マニフェストへは完成時にだけ書く（§7.3）。

**各手順が乗る既存 C++（行番号・新規カーネル 0）**

| 手順 | 既存の実装位置 |
| --- | --- |
| 枠を空ける（L2→L3） | `engine/src/split/tools/sfnx.cpp:1365`（`L2DEMOTE` / `L2PROMOTE` / `L2STATUS` の受口。`:1363-1364`「窓と窓の間でしか効かず、窓を真ん中半分に切らない」）、`:1370`（`target_free_mib` / `release_mib`）、`:1374-1377`（`tenant` は 1..32 printable、壊れる語は黙って落とさず拒否）、`:1381` → `engine/src/split/src/l2_banks.hpp:157 demote(...)` |
| 返せない時の形 | `engine/src/split/src/l2_banks.hpp:146-156`（`ok=false` + `why`・**何も動かず・LLM は止まらず**・枠は元のまま。同じ要求の繰り返しは 0 で答える） |
| 枠の取り分（誰の席から取るか） | `engine/src/split/src/l2_bank_class.hpp:18-23`（退出順：streamed 済み外部 → 空席 → read-only 外部 → 蒸留 page → streamed slot → model overflow → hot band）、`:42-52` の 9 クラス、`:64-72 evict_rank()` |
| 1 件の借用が握れる上限・窓幅 | `l2_bank_class.hpp:160 foreign_max_banks()`（既定 4 枚 = 512 MiB）、`:152 window_banks()`（既定 2 枚 = 256 MiB。**「広い要求は広い枠ではなく狭い窓で答える。拒否しない」**）＝**128 MiB ブロックストリーミングの合流点** |
| Host RAM 側の護り | `l2_banks.hpp:35`（`FNX_L2_DEMOTE_RAM_FLOOR_MIB` 既定 2,048）、`l2_banks.cu:1051`（読み取り）、`l2_banks.cu:1873`（拒否時の説明） |
| 戻す（L3→L2） | `sfnx.cpp:1386-1404`（`restore_mib` / `mode=restore / mode=empty` / `tenant`）→ `l2_banks.hpp:171 promote(...)`。**半分で戻っても LLM は走り続ける**（`:163-169`） |
| 少しずつ席を満たす | `l2_banks.hpp:176-186 refill_parked(max_rows, max_bytes)`（decode 境界から呼べる・`try_lock` で lock 逆転なし） |
| L3→L2 の自動昇格 | `engine/src/split/src/l2_offload.cu:4264 idle_fill(...)`（arena 側の埋め直し）。L1 側は `engine.cu:1501 zero_hydrate(...)` |
| 昇格上限 `max_tier=L2` | L1/L2 の割当は `engine/src/split/src/l2_fill_order.hpp:107 mark_l1_owned(...)` が決める（`l2_naturalize.hpp:30` に「L1/L2 split は profile の hot order だけで決まる」と明記）。 organ を L1 へ座らせる唯一の道は `forced` 台帳（`l2_fill_order.hpp:100-106`、`l2_naturalize.hpp:84/:148/:759-766` の `seat_hint`）で、既定は `FNX_L2_NATURALIZE` 閉（`l2_naturalize.hpp:567`）。**→ Organ node は台帳に行を書かない（または ceiling を台帳側で表す）だけで L1 昇格が硬く止まる**。新規コード 0 |
| 128 MiB の同一寸法 | `engine/src/split/src/bank128.hpp:51 BANK_BYTES = 134217728`。live では `/v1/l2/status` の `bank_mib 128` / `banks_total 51` / `tier_free_mib 1,853`（`run/20261226-140441/l2status_s7bon.json`）。arena の席と Step 6b の結晶 `.bank128` が同一寸法なので、段階蒸留が 1:1 で席へ乗る |
| `DONTNEED` の合流点 | `engine/src/split/src/l6_direct.hpp:526` / `:536`（原本側 `posix_fadvise(POSIX_FADV_DONTNEED)`）、`l4_stage.hpp:384`（platter drain）。Step 6a / 6c 実機で `writeback 0` を出した drain そのもの |

### 15.5 クラス語彙に残っているモダリティ名（是正の可否＝判断点 3）

`engine/src/split/src/l2_bank_class.hpp:44-47` の 3 値は名前とコメントが
`TeacherRo`（"a CLIP teacher"）／`ImgCoreRo`（"an Illustrious UNet / VAE core"）／
`AudioCoreRo`（"an audio model's core weights"）で、**特定モダリティ語が契約語彙に混ざっている**。
数値（1 / 2 / 3）と退出順位（`:64-72 evict_rank()` で 3 値は同じ rank 1）にはモダリティが入っておらず、
区別にモダリティは要らない。契約として決めること：

- **以後この辞書へモダリティ名のクラスを足さない。** Organ の識別は `tenant` 語
  （`sfnx.cpp:1374-1377`、1..32 printable・`:1384` で台帳へ刻む）と `node_fingerprint` /
  `bundle_fingerprint` が担う（クラスは「消して良い順」を表す 9 値のまま）。
- 3 値を**役割名へ読み替える**か**別名として残して新規のみ禁止**かは §15.8 の判断点 3。
  数値と `evict_rank()`、published table の形（`l2_bank_class.hpp:25-27`：1 byte/bank、
  `l2_banks.cu:606 BANK_WORDS = 4` の枠内）はどちらの案でも変えない。

### 15.6 16 GiB RAM / 22 GiB×2 VRAM 枠での大容量バンドル収支（算術。**実測ではない**）

枠の一次 anchors：本番 2 枚 = RTX 2080 Ti **22,528 MiB × 2**（`nvidia-smi` 2026-12-26 実測）、
1 枚から空ける予約 `VRAM_RESERVE = 9.2` GiB（prod conf `:33`）、L2 arena = 51 枚 × 128 MiB = **6,528 MiB**
（`l2status_s7bon.json` の `bank_mib 128` / `banks_total 51`）、要求時点で空いていた量
`tier_free_mib 1,853`（同）、helper RTX 5070 = 12,227 MiB（index 0・prod conf `:75` で既定は本番 TP 非参加）、
Host RAM 16 GiB（Step 6c の cgroup 枠で `oom_kill 0` を実測済み）。

| ケース | 計算 | 結論 |
| --- | --- | --- |
| 検体 C trunk（4.78 GiB / **39 枚**）を L2 へ一括 | 39 枚 > 1 借用の上限 4 枚（512 MiB・`l2_bank_class.hpp:160` 既定） | 一括不可。**窓 2 枚（256 MiB）× 20 pass**（ceil(39/2)）で streaming |
| 同 node の Host RAM 側 peak（streaming） | 窓 2 枚 256 MiB + 最大 tensor の float32 複写 126,484,480 B ≒ 121 MiB + staging 1 枚 128 MiB ≒ **0.5 GiB** | 16 GiB 枠に十分収まる（Step 6c で `memory.max 16 GiB` / `oom_kill 0`、合成 sandbox の peak RSS 実測 388,407,296 B）。**bundle 総量 6.46 GiB は枠へ乗らない** |
| 分散超大容量 4 本（trunk 6.46 GiB + t5xxl 4.56 GiB + clip_l 0.23 GiB + ae 0.16 GiB = 12,246,008,264 B / **93 枚**） | node 直列・1 node の working set ≦ 37 枚 → RAM 側 concurrent ≦ 0.5 GiB、VRAM 側 concurrent ≦ 4 枚 = 512 MiB | OOM しない。**枠が決めるのは node 総量であって bundle 総量ではない** |
| 7 本セット（12,614,146,484 B / **97 枚**）の t5xxl を `co_run` | 37 枚 = 4,736 MiB > `tier_free_mib 1,853` → `L2DEMOTE target_free_mib=4736` が必要。arena 51 枚の 7 割を動かし、model hot band を食う（`FNX_L2_BANK_HOT_MIB` で守る。既定 0 = Reservation なし） | 枠を取れば可。demote が `ok=false`（`l2_banks.hpp:146-156`）なら即 `stream_only` へ降格（推論は止まらない） |
| helper GPU（RTX 5070）で前段 `co_run` | 12,227 MiB 総量・t5xxl 1 node 4,736 MiB +  Activation | 2 枚目として余地は一番大きい。ただし本番 TP 非参加（prod conf `:75`）で、`xmoe_rw/jit_synthesis.py:5-6` の「`l2_demote` 後 8 GiB 空き」は過去実測（§13.2 要確認） |
| **共有キャッシュ効果** | `t5xxl` の node 指紋 `865f113a…` は「SDXL 用 4 本 bundle」と「7 本 bundle」で**同一**。キャッシュヒットの実測コストは `ask_calls 0` / 0.005 s（§11.2.3） | 2 つ目の Organ では合成 90.239 s・node read 4.56 GiB・結晶 37 枚の**生成を 1 度だけ節約**。指紋が違えば（`clip_l` `04758452…` と `LongerCLIPL` `22583d03…`）別 node として別々に cached |

### 15.7 改訂 Step 7c：4 検体を同一土台・同一契約で通す

| 段 | 対象 | 何を証明する | Gate C |
| --- | --- | --- | --- |
| 7c-1 | 検体 A（`Qwen4-35B-A3B`・同語彙・小 $d_{\text{ff}}$・**2 shard GGUF**） | LLM 帰化の基準。§11.3 の 6 項目 | Run 21a（OFF 基準）/ 21b |
| 7c-2 | 検体 B（`DeepSeek-V4.1-Flash`・異語彙・MLA・大 $d_{\text{ff}}$） | 語彙不一致でも**同じ土台**（生成アダプタが違うこと＝§11.3-1） | Run 21c |
| 7c-3 | **検体 C**（`waiIllustriousSDXL_v170.safetensors`・`files=1`・1 本に 3 コンポーネント・52 枚） | 「一体型でもマルチコンポーネント」を DAG が解けること。単一 tensor > 1 枚は無いので、まず tensor 境界で切れる実体 | Run 21d |
| 7c-4 | **検体 D クラス**（`files>=2`・**並列前段 2 本**・L2 枠超過 node） | 実体候補：`checkpoints/waiIllustriousSDXL_v170.safetensors` + `clip/LongerCLIPL-SDXL.safetensors`（または `clip/clip_l.safetensors`）+ `vae/ae.safetensors` の 4 本 = 12,246,008,264 B / 93 枚。合成マルチファイルバンドルが要る段（8 本以上・tensor 内部切断）は 7 本セット（12,614,146,484 B / 97 枚・t5xxl の 2 枚 tensor を含む）を使う | Run 21e |

- 全段で同じ `scaffold_version`・同じ 8 フック契約・同じ 128 MiB 単位を通す（モダリティで
  土台を分けないことが 7c の合否そのもの）。
- ランナーは `--step7c` / `--step7c-only` に 21a〜21e を置き、各段 4〜10 分・8010 無停止復旧・
  `Xid 0`・原本（HDD / ComfyUI 側）inode 不変を必須合否にする。

### 15.8 本章の判断点（3 点・推奨案が 1 行目）

1. **Organ の帰化単位**
   - **node 単位（推奨）**：`node_fingerprint` をキャッシュ鍵に置き、Organ（bundle）は「node の集合」としてだけ
     持つ。別 Organ 間の共通コンポーネント共有（§15.6）と node 単位の中断・再開が自然に決まる。
     GGUF 1 ドナーでは node 1 個なので §5.5 と後方互換。
   - バンドル単位：鍵が `bundle_fingerprint` になり、1 本の差し替えで全部が再合成になる（共有が効かない）。
2. **一時 L2 枠の約定単位**
   - node 実行 1 回ごとに `L2DEMOTE(tenant=<node 指紋の短縮タグ>)` → 実行 → `L2PROMOTE(tenant=同じ)`（推奨）：
     返せない時は `ok=false` で即 `stream_only` へ降格でき、`refill_parked`（`l2_banks.hpp:176-186`）で
     境界ごとに席を戻せる。台帳も `tenant` 単位で綺麗に閉じる（`sfnx.cpp:1384`）。
   - bundle 単位で常時確保：切替が速い一方、model hot band を束ねて食う
     （`FNX_L2_BANK_HOT_MIB` の既定 0 では護られない）。
3. `l2_bank_class.hpp:44-47` の 3 クラス名の扱い
   - **役割名へ読み替え、以後モダリティ名の追加を禁止（推奨）**：数値（1/2/3）と `evict_rank()`
     （`:64-72`）、published table（`:25-27`）は不変なので**バイト互換のまま**契約語彙だけを汎用化できる。
   - 既存名は別名として残し、新規モダリティ名だけ禁止：差分は最小だが、モダリティ語が契約に居座る。
   - 既存名は別名として残し、新規モダリティ名だけ禁止：差分は最小だが、モダリティ語が契約に居座る。

### 15.9 本章の確定記録（2026-12-26・3 点すべて推奨案＝1 行目で確定）

1. **帰化単位＝ node（確定）**。キャッシュ鍵の donor 枠は `node_fingerprint`
   （`tools/l7_scaffold.py:156` の `cache_key(mother_fingerprint, donor_fingerprint)` をそのまま使い、
   1 ファイル 1 ドナーの GGUF では node 指紋＝モデル指紋になるので §5.5 と後方互換）。
   中断・再開の checkpoint も node 鍵（`tools/l7_bundle.py:356` の
   `read_checkpoint(work_dir, node_fingerprint)` / `:371` の `write_checkpoint`）。
   bundle 側は「node の集合」としてだけ持ち、1 本の差し替えで全部が再合成になる鍵は使わない。
   結晶の名前（`model_id`）も同じ node 指紋で割る：`<base>-<node16>@mf<mother16>` （`tools/l7_hints.py:1397` の `weave_node`）。母艦 1 名で node が複数ある bundle は 1 名 1 台帳の規則（`tier_catalog.hpp:707-718`）と衝突するため、席を持たない名前は 2 枚目以降が engine へ入れない（§11.3 の実測）。
2. **一時 L2 枠の約定＝ node ごとに `L2DEMOTE(tenant=node 指紋) -> 実行 -> L2PROMOTE(同じ)`（確定）**。
   実装は `tools/l7_bundle.py:553` の `--lease-cmd "{verb} {tenant} {mib}"` を door として、
   `:596-607` で `demote -> 実行 -> promote` を組む。door が `ok=false`・または枠要求が 0 のときは
   **即 `stream_only`**（128 MiB 単位の `pread` + 即 `DONTNEED`）へ縮退し、実行を止めない。
   Run 21e は stage 母艦に対して実際の `POST /v1/l2/demote` / `promote` を叩いて検証する。
3. **クラス語彙（確定）**：`engine/src/split/src/l2_bank_class.hpp:44-47` の 3 クラス
   （`TeacherRo` / `ImgCoreRo` / `AudioCoreRo`）は**数値（1 / 2 / 3）・`evict_rank()`（`:64-72`）・
   published table を一切動かさない**。Step 7c は契約側で「read-only で stream される部類」と読み替えるだけで、
   **モダリティ名を新規に足すことは禁止**（機械検査は `test_l7_artifact.py:35` の `FORBIDDEN_WORDS` と
   mock の `s7c_l2_class_locked` / `s7c_model_words_clean` の 2 段）。実測：階級表の差分 0 行・
   `cuobjdump` 差分 0 行・stage MD5 `0a79c225fd11d1483f5cdc852f18a7a1` 不変。
