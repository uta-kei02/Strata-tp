# Step 1 設計書：統一 128 MiB バンク制御による 5 層モデル分解

ブランチ `feat/step1-unified-128m-banks`（Phase 0 凍結点 `00cb89e86` から分岐）。
本書は **設計のみ**（C++/CUDA の編集・ビルドなし）。出荷配置 `engine/strata-split-2-sm75`
の MD5 は `ece65b410c61389b9ebd60f27138be17` のまま不変を前提とする。

## 0. 前提（確定済み 5 層）

| 層 | 実体 | 本設計での役割 |
| --- | --- | --- |
| L1 | RTX 2080 Ti x2 / NVLink | 母艦ホット帯＋L2 から帰化（汎化）した常駐器官。Decode ホットパス無劣化（~80 tok/s 維持） |
| L2 | RTX 5070 12 GB / PCIe 5.0 | **統一 128 MiB バンク・アリーナ**（母艦 L2・母艦コールド実行・他 LLM・Illustrious コア・音声・教師・蒸留の混在空間） |
| L3 | Host RAM 56 GiB 実用枠 | 共通ステージング＆高速退避（`cold_pool`、通過済みページは即 `drain`、`VmSwap ≈ 0` を全モデルへ適用） |
| L4 | NVMe ~6.4 GB/s | 現役 GGUF（母艦・常用他 LLM）＋**128 MiB 分解済みバンク資産**（Illustrious コア・音声・蒸留成果物） |
| L5 | HDD | コールド保管 GGUF・未分解原本・滅多に呼ばない教師原本・過去世代スナップショット |

56 GiB 実用枠の根拠：`out/logs/boottrace/m_zb1/launcher.log` の `[guard] RAM: MemTotal=61.52 GiB … cap 56 GiB`。

Phase 0 までの実測地点（`out/logs/boottrace/m_zb0` / `m_zb1`、同一バイナリ）：

- 起動 27.5 s（`m_zb1/strata-tp.log:146`）、`l2: banks: reserve` 計 **8.1 ms**（`m_zb1:73`）
- L2 アリーナ **5.25 GiB = 128 MiB x 42 バンク**（`m_zb1:79`、空き 9.55 / 予約 2.00 / cap 7.55、slots 1160 MiB x2）
- 実測帯域：**pageable probe 15.06 GB/s / D2H 42.41 GB/s**（`m_zb1:79`）。H2D pinned は同起動で experts 0 のため 0.00 表記 → **要実測**
- 背景充填：L1 24,460 席で満杯（`m_zb1:342`）、L2 は 2,624 席 / 5.19 GiB（5.25 GiB 中）で **空きバンク 0**（`m_zb1:263`）、以後 promote を待つ（`m_zb1:265`）。以後の pass では 2,656 席が resident（`m_zb1:359`）
  - **是正（ユーザー指摘）:** この「空きバンク 0」は L2 枯渇ではなく **アリーナが満席に着席した正常状態**（5.19 / 5.25 GiB を埋め切ったという表示）であり、被害の増幅要因ではない
- Decode：通常起動 80.1 tok/s（`m_zb0:159`）に対しゼロブート充填後 33.5 tok/s（`m_zb1:364`）。`CPU Hybrid TP` は 32,768 行/card を今もファイル直読（`m_zb1:362-363`）、`l2pf` は 19.32 GiB/pass（`m_zb1:356`）
  - **是正（ユーザー指摘・実ログで裏付け）:** 低下の要因は L2 枯渇ではなく **スワップを踏んだ状態での常時 `drain`** ＝ L3 ミスの NVMe 再読込。ユーザー外部計測で `VmSwap 4.72 GiB`。
    ログ側の根拠は `m_zb1:355` = `l3: cold expert rows cut out of the file 17176.6 ms in 27498 call(s), 27.32 GiB`、直後の pass では `m_zb1:370` = `5304.0 ms in 1330 call(s), 1.34 GiB` と call 数が 1/20 へ落ちる。
    drain 自体は `m_zb1:214-359` で 33 回発火し 512.0 GiB を返却（各末尾が `this process has its own pages out on swap (FNX_ZB_SWAP_FLOOR_MIB)`）。`VmSwap` の数値は strata-tp.log に出ないため、
    ログから確定できるのは発火回数と L3 再読込の秒数 / MiB まで（GiB 数は **要実測**）

→ Step 1 の存在理由はこの残ギャップ（L2 が満杯なのにファイル直読が消えない）である。

## 1. 現行 128 MiB バンク機構と `xmoe_rw` の棚卸し

### 1.1 VA 不動アーキテクチャ（CUDA Graph 非破壊の根拠）

- 1 本の予約 VA をバンクに切り、バンク単位で `cuMemUnmap` + `cuMemRelease` して物理だけ返す。VA は動かさないためアリーナポインタも `l2_dec` のデバイス側ポインタも不動 → **Decode の CUDA Graph は再構築しない**（`engine/src/split/src/l2_banks.cu:1-40`）
- L4 方針は冒頭に明文化済み：**clean drop ＋ demand load、スピンファイルなし、anonymous swap に決して預けない**（`l2_banks.cu:11-16`）
- `FNX_L2_BANK_MIB=0`（既定）なら本ファイルは何もしない（`l2_banks.cu:15`）。最小アリーナ 2048 MiB（`l2_banks.cu:61`）
- ドライバ呼び出し：`cuMemAddressReserve` `l2_banks.cu:158`、`cuMemUnmap` `:166`、`cuMemCreate` `:176`、`cuMemMap` `:177`、`cuMemSetAccess` `:186`（代替実装 `:196-235`）
- `reserve()` `l2_banks.cu:1099-1183`：`want_mib()` の要求から `logical = ask / bank * bank`、`bank % granule == 0` を要求（`:1140`）、`make_banks()`（`:1165`）、バンク別 map（`:1166-1171`）、台帳と park 表の公開（`:1180-1181`）。バンク化が組めない場合は 1 行出して素の `cudaMalloc` へ退避（`:1129-1136`）
- 実測：VA 予約 0.2 ms／全バンク create+map+access 2.6 ms（`m_zb1:70-71`）。**→ バンクの map/unmap 自体は起動コストとして無視可能。統一マネージャの追加 map/unmap も同じ桁で済む**（unmap 側の実測は 要実測）

### 1.2 バンク選定ロジック（拡張の中心点）

- `struct Bank {id, off, bytes, resident}` `engine/src/split/src/l2_bank_pick.hpp:33`、`make_banks()` `:42`、`banks_of()` `:57`
- 冷たさ = アリーナオフセット：`cold[i] = (double) c.at[i]`（`l2_banks.cu:1286`）、選定は `pick_banks()`（`l2_bank_pick.hpp:92`、呼出 `l2_banks.cu:1392`）。1 バンクの key は **そのバンクを跨ぐ行のうち最も熱い行**（`:105-108`）、L3 で答えられない行が跨るバンクは `-inf`（`:109`）、未踏バンクは `+inf` で最優先、`stable_sort` 降順・同値は低アドレス（`:115-119`）
- 空席探索 `free_seats()` `l2_bank_pick.hpp:300`（first-fit 低アドレス順）、`seat_fits()` `:339`、`seat_is_claimed()` `:346`、`park_is_stale()` `:358`
- 1 行の回答先を決める純関数 `RowHome` / `row_home()` `l2_bank_pick.hpp:379 / :381`、`may_deref_gpu()` `:394`
- **拡張点**：`pick_banks()` は CUDA を知らない純ヘッダ。ここに「クラス階層」を追加引数で渡すだけで Desk テスト可能（Gate A がそのまま使える）

### 1.3 `demote` / `promote` / 充填の制約

- `demote()` `l2_banks.cu:1231`：要求量は `release_mib` または `target_free_mib - free_before`（`:1259`）。行を 2 系統で価格付け（`price_rows()` `:1312`、ファイルレーン周回 `:1379`、`FNX_L2_DEMOTE_ALLOW_FILE` 既定 1 = L4 レーン `:233-237`）。退避ブロックは **`std::malloc` の pageable**（`:1477`）、D2H（`:1509`）。拒否 1 行は `:1430-1433` と `:1658-1660`
- `promote()` `l2_banks.cu:1676`：bank 0 = 最も熱い地面。部分復元は **小さい id から順**（`:1713-1726`）、`empty_slots` モード（`:1789`）、充填は `fill_row()`（`:1836`）
- `refill_parked()` `l2_banks.cu:1908`（呼出は `l2_offload.cu:2065` と `:4241`）
- ロック順序は常に **lease → table、table → lease は無し**（`l2_banks.cu:1235`、`promote()` 冒頭コメント `:1679-1683`）。リース状態は `l2_banks.cu:584` 前後に「1 リースが全状態／demote と promote は重複しない」と明記
- `clamp_demote_room()` `l2_banks.cu:716-728`、`Ctx::demote_room` `l2_offload.hpp:320`
- **park は pageable Scratch**（`l2_banks.cu:692` コメント、`struct Parked` `l2_park_release.hpp:79`、`LetGoRing` `:90`）。実測 pageable probe 15.06 GB/s（`m_zb1:79`）＝ **退避が pinned より約 2.8 倍遅い**（同ログの D2H 42.41 GB/s と比較。H2D pinned は 要実測）
- 台帳は原子的公開：`publish_ledger()` `l2_banks.cu:638`、`any_down()` `:990`、`parked_bits()` `:1013`、`span_live()` `:1023`、`mask_unmapped()` `:1038`。`BANK_WORDS = 4`（`l2_banks.cu:577`、`PARK_WORDS` `:581`、超幅時は `ledger_wide` `:617` で保守側へ倒す）は 256 バンクまで表現可能 → **現行 42 バンクは余裕がある**

### 1.4 `idle_fill`（ゼロブート背景充填）と充填順序

- エントリ `l2_offload.cu:4262`、発火条件 `zero_boot() && FNX_ZERO_BOOT_HYDRATE != 0`（`:4263`）、armed 1 行（`:4271`）
- **静止ゲート**：`banks_lease_mu` で排他 → `banks_lease > 0` なら 0 → `dec::quiescent() && dec::host_idle()`（`l2_offload.cu:4283-4289`）。待たない、次の境界で再試行
- バンク幅は `banks::want_mib()`（`:4290-4291`）、層別のファイル形状ゲート（`:4295-4310`、`cold_pool` の形状由来は `src/model.cpp:2501-2523`）
- L1 担当行の確定 `mark_l1_owned()`（呼出 `l2_offload.cu:4353`、実装 `l2_fill_order.hpp:98`）、走査カーソル `high_water()`（`:4366` / 実装 `:68`）、候補スキップ（`:4377`）、`first_seat()`（`:4391` / 実装 `:41`）、カード毎 fill（`:4405`）、H2D（`:4420`）
- 充填順序の設計思想：**熱い行をオフセット 0 側へ積むので、demote は末尾（冷たい）バンクから返せる**（`l2_fill_order.hpp:1-19`）
- `held_by_every_card()`（`l2_fill_order.hpp:121`）は `l2_pf.cu:979` が使い、全カード L1 着席済みを `l2_pf` の読込対象から外している

### 1.5 L3 / ページ drain の現行

- `engine/src/split/src/l3_pool.hpp:1-25`：起動では何も置かない／上限だけ宣言し small chunk を遅延 map／1 行 1 builder／release-acquire で公開／`ensure()` は参照を pinned し `release()` まで消さない
- `enum {OK=0, BUILDING=1, REFUSED=2}` `l3_pool.hpp:42-45`、`Source` `:52`、`Pool(...)` `:95`、`ensure(expert, out, wait=false, built=nullptr)` `:120`
- GGUF 行読込の唯一実装：`expert_fill.hpp` `RowGeo` `:35` / `row_geometry()` `:88` / `fill_row()` `:142`。**転送後に返却すべき 3 スパン**を導く `struct Span` / `read_spans()` `:177 / :182`、`touch_row()` `:210`
- drain 呼出箇所は 3 箇所のみ・すべてゼロブート限定：`engine.cu:1626-1637`（背景充填）、`prefill.cu:1998-2011`、`l2_pf.cu:1361-1370`。実装 `model.cpp:2641`（`zb_drain_wanted`）/ `:2689`（`zb_drain_spans`）/ `:2738`（進捗 1 行）
- 既定値（`zero_boot.hpp`）：`FNX_ZERO_BOOT` `:49`、`FNX_L3_CAP_MIB` 4096/card `:196-203`、`FNX_ZERO_BOOT_WARM_TOKENS` 64 `:226`、`FNX_PROMPT_TAIL_MIN` `:269-276`、`FNX_ZB_DRAIN` 1 `:432`、`FNX_ZB_DRAIN_FLOOR_MIB` 4096 `:443`、`FNX_ZB_SWAP_FLOOR_MIB` 0 `:460`、`FNX_ZB_CUT_THREADS` 8 `:469`

### 1.6 外部から見える単位（ここが問題の入口）

- `POST /v1/l2/demote` / `POST /v1/l2/promote` / `GET /v1/l2/status`：`terminal/serve/server.py:5769 / :5776 / :5745`、promote の `mode=empty` 説明は `:8203` と `:8937`
- CLI 側：`engine/src/split/tools/sfnx.cpp:1318`（demote）/ `:1330`（promote）、表示は `:131` / `:162`
- **要求単位が「MiB をまとめて」である**ため、外部ジョブは 1 回の demote で N バンクを一括借用する（`images.py:2611` の既定 `target_free_mib: 4000` ＝ 128 MiB 換算で 32 バンク相当。合成実行は常にこの政を強制する：`images.py:1449`）

### 1.7 `xmoe_rw` 側（別リポジトリ `main` @ `2e852d3`、読み取りのみ）

- `src/xmoe_rw/l4_policy.py:1-24`：**統合 L4（NVMe）需要ロード＋クリーンドロップ方針**。`L4SourceRef`（`:188`）は file / format / 絶対 payload offset / byte count / dtype。`dirty=False`（不変重み：母艦 MoE・SDXL UNet/VAE 等）なら clean drop、`dirty=True`（RW 差分・bridge・LoRA）なら clean drop 拒否（`CleanDropRefusedError` `:136`、`clean_droppable()` `:379-380`、`dirty` `:359`）。`MADV_DONTNEED = 4`（`:48`）、書式 `L4Format` `:78`、役割 `L4Role` `:103`、パス・ノブ `${NAME}` マスク `PATH_KNOB_ENV` `:46`
- `src/xmoe_rw/league.py:38-46`：`Tier` は **J1/J2/J3/JFL の 4 段のみ**（JFL = NVMe = 本設計の L4）。→ **L5（HDD）という階層がまだ存在しない＝拡張点**。`colder()` `:48`、`TierAffinity` `:84`、`max_tier` `:94`（`:101` で比較）
- `src/xmoe_rw/slot_abi.py:17-21`：`SourceFamily` = `qwen` / `gpt_oss` / `dense` / `sdxl_core`（＋`unknown`）。1 guest = 1 slot（`SlotKind` `:35`）＝ **バンクロード種別タグの先行実装**
- `src/xmoe_rw/header_catalog.py`：ヘッダのみの目録（`:13`）、`build_catalog()` `:387`、**`size + mtime` が動いたファイルだけ再読**（`:399-400`、`:422`）＝ L4/L5 カタログのそのままの先行実装
- `src/xmoe_rw/l2_fork_pool.py:1-31`：5070 上 prefill で発火した行を **fork** し、推論キャッシュの外にある永続 RW プールで `forked → maturing → gated_active` を歩ませる。台帳は `pool_manifest.json` / `fork_keys.safetensors` / `fork_<id>.safetensors` の 3 点、`l1_promoted=True` で母艦へ返した後もホスト行の eviction はしない。**L2→L1 汎化の既存の受け皿**（クラスは `L2ForkPool` `:521`、`ForkRecord` `:422`）
- `src/xmoe_rw/cold_clone_rw.py`：`ColdExpertCloneBank` `:436`（コールド `(layer, expert)` の書ける BF16/FP16 双子）、`slots_for()` `:566`、**1 バンクを 1 枚の `.safetensors`** にまとめる（`R_STATE_FILENAME` `:68`、書出し `:900`）
- `src/xmoe_rw/workers/jit_image_worker.py:1241`：章サイクルの前に `release_card()`（import `:89`）＝カード返却の既存口

### 1.8 「14〜26 バンク一括借用」の真因（構造的）

1. **見積もりが「1 塊の resident VRAM」である**
   - `jit_synthesis.py:128` `PHASE_A_BUDGET_GIB = 2.8`（`clip_teacher.py:8` に「phase A の ~2.8 GiB budget」と明記）→ 128 MiB 換算で **22.4 バンク**
   - `distill_synth.py:953` `estimate_vram_mib()` は 重み + optimizer state（倍率既定 4.0 `:229`）+ activation（1 行あたり plane 10.0 `:245`、pass 2 回 `:236`）+ CUDA context 320 MiB（`:241`）+ fragment margin 10%（`:235`）を **合計 1 塊**で出す
2. **要求量がバンクリースに直結する**
   - `jit_synthesis.py:4115` `plan_bg_room_mib()`：`target = estimated * factor + margin`（`BG_ROOM_CAP_RATIO = 0.90` `:4043`、`BG_ROOM_SAFETY_CEIL = 4.0` `:4047` → `:4169`）、`sheet = bank_mib`（`:4188`）、**`k_demote = ceil(shortfall / sheet)`**（`:4207-4208`）、`k_park` / `k_clean` 分割は RAM floor（`:4058` → `:4193`）と pinned floor（`:4194-4196`）で決める（`:4214-4219`）。上限 `BG_STRAND_CAP_DEFAULT_MIB = 3200.0`（`:4053` → `:4197`）＝ **25 バンク**
   - 要求は 1 発：`jit_synthesis.py:8568` `llm_client.l2_demote(base, target_free_mib=…, all=False)` → `llm_client.py:512`（`L2_DEMOTE_PATH = "/v1/l2/demote"` `:477`）→ エンジン `l2_banks.cu:1231` が **最も冷たい N バンクを 1 リースで一括**退避
3. **スライディングウィンドウが存在しない**：エンジンの unmap 単位はバンク 1 枚だが、「この 2 枚だけ、この計算の間だけ、終わったら戻す」という API がない。よって借用中は 22〜32 枚が丸ごと消える
 4. **「0 free bank」は満席の表示であり、被害の増幅要因ではない（是正）**：`m_zb1:263` の空き 0 は 5.19 / 5.25 GiB を埋め切った正常状態（§0 の是正参照）。しかも `m_zb1` には `l2_demote` の形跡がなく、`l2: banks:` は reserve 6 行（`m_zb1:69-73`）のみ＝**この run で demote は一度も起きていない**。したがって「42 枚中 22 枚を奪う」は `jit_synthesis.py:128` の 2.8 GiB ÷ 128 MiB から出る**要求算術の推導値**で、実測ではない（実借用枚数・実占用秒数は **要実測**）。奪い返しが起きる場合の埋め直し経路は promote `mode=empty`（`server.py:8203`）後の `refill_parked()`（`l2_banks.cu:1908`）で、その PCIe 再転送コストも **要実測**

## 2. 統一 128 MiB バンク・マネージャ設計

### 2.1 バンク種別タグと所有権

`Bank`（`l2_bank_pick.hpp:33`）は POD のまま保ち、**別置のホスト側台帳**で class / owner / generation を持つ（`l2_banks.cu` の `G&` に追加、`BANK_WORDS` の 256 バンク枠内＝42 バンクで余裕）。

| class | 内容 | 既定定員 | 追い出し順序 | 更新 |
| --- | --- | --- | --- | --- |
| `L2_HOT` | 母艦の L2 定常ホット帯（`m.score` 上位、充填済み） | 充填結果次第 | 最後（`all` 要求でのみ） | 読み取り可・書換不可 |
| `L2_COLD` | 母艦コールド expert の L2 常駐（溢れ帯） | 充填結果次第 | 4 番目（**高オフセット端から**） | 同上 |
| `COLD_STREAM` | Prefill ストリーミング slot（`l2_pf` の env 領域） | `stage_envelope()` 決定（`l2_offload.cu:2697`） | 3 番目（層完了直後に解放可） | 通過後は無価値 |
| `DISTILL_RW` | 蒸留 RW / fork / cold clone | ≤ 4 バンク | 2 番目（dirty なら clean drop 不可） | 書換あり |
| `TEACHER_RO` | CLIP 教師 | ≤ 2 バンク | 1 番目（通過済み） | 読み取りのみ |
| `IMG_CORE_RO` | Illustrious UNet / VAE コア | ≤ 2 バンク | 1 番目（通過済み） | 読み取りのみ |
| `AUDIO_CORE_RO` | 音声モデル | ≤ 2 バンク | 1 番目（通過済み） | 読み取りのみ |

- `owner = {class, job_id, generation}`。**generation** は現行 park の stale 判定（`park_is_stale()` `l2_bank_pick.hpp:358`）と同じ考え方で行い、取り違え promote を防ぐ
- 空席（ゼロブート由来の `owner == -1`、Commit 7 系）は class `FREE` 扱いで**最優先上書き対象**（Phase 0 の空席設計と同一の規則）
- 外部ジョブは class を**宣言できるが上書きできない**。宣言できない class は `L2_COLD` として扱い、追い出し順序で最後に来る（安全側）

### 2.2 台帳の公開順序

- class 変更は **必ずリースの下で**行う（`l2_banks.cu:584`「1 リースが全状態」、順序 `:1235` / `:1679-1683`）。リース外で読む `status()`（`:1063-1097`）は原子的読み取り専用
- 行の回答先は `row_home()`（`l2_bank_pick.hpp:381`）が既存の 5 値（`Slot / Tier / Stage / InPlace / None`）で決める。**外部ペイロードが占うバンクは、そのバンク上の母艦行について `InPlace` を返してはならない** → `span_live()`（`l2_banks.cu:1023`）／`mask_unmapped()`（`:1038`）が「外部占有＝母艦行には live でない」と正しく答えることが必須条件
- 新規の原子的 ledger は作らず、既存の up / parked ビットに class を**マッピングし直す**（追加 bitfield は `l2::banks` の内部だけで公開形を変えない）

### 2.3 追い出し順序（`pick_banks()` の拡張）

`l2_bank_pick.hpp:92` に比較要素を 1 組追加する（純ヘッダなので Desk テストで全順路を網羅できる）：

```
order_key(bank) = (
  1. passed_through(class) && class in {TEACHER_RO, IMG_CORE_RO, DISTILL_RW} ? 0 : 1,   // 通過済み外部が最前
  2. class_evict_rank(class),                      // FREE < 外部 RO < DISTILL_RW < COLD_STREAM < L2_COLD < L2_HOT
  3. 逆向き bank id                                // L2_COLD は高オフセット端から（1.2 の既存規則と一致）
  4. 既存の warmest-row key                        // 同格のときの tie-break（:105-119）
)
```

- 既存の `-inf`（答えのない行が跨るバンク、`:109`）は **1 より前**に置く（退避しても答えが無く、母艦行を壊すだけなので最優先で避ける現状維持）
- `all=true`（promote/demote の `all`）のときは `L2_HOT` も対象に入れる（`sfnx.cpp:1318` の `all` 引数と互換）
- OFF 時（`FNX_L2_BANK_CLASS=0`）はクラス行列を渡さない分岐を保ち、**key は従来と 1 ビット違わない**

### 2.4 スライディングウィンドウ制御仕様

外部ペイロード（教師 / Illustrious / 音声 / 蒸留）は「アリーナの一部を借りる」のではなく、**ストリームしている 1〜2 バンクだけを一時的に占う**：

```
window = banks::window_open(cls, need_banks, job_id, why)   // need_banks <= FNX_L2_WINDOW_BANKS（既定 2）
  └ 台帳が空席 or 通過済み外部を拾えなければ、追い出し順序（2.3）で L2_COLD 高オフセット端から退避
     退避した各母艦行は 2.5 の退避メタブックへ記録（unmap の前に公開）
map(bank) → pread/payload → compute(slice) → unmap(bank)   // slice の計算が終わった瞬間に unmap
banks::window_close(window)                                 // lease を離す。promote は呼ばない
```

- **同一 lease の中で完結させる**（`l2_banks.cu:584` の前提を壊さない）。外部ジョブは HTTP の `demote`/`promote` を**呼ばない**。Phase 0 の静止ゲート（`l2_offload.cu:4283-4289`）がすでに「リース中有の background fill 回避」を保証している
- `cuMemMap` / `cuMemUnmap` のコストは create+map+access で 2.6 ms（42 バンク分、`m_zb1:71`）＝ 1 枚あたり 0.1 ms 未満（unmap 側は 要実測）。よって **1 slice 1 回の map/unmap は律速にならない**
- VA は動かさない（1.1）ので、外部ジョブ側のデバイスポインタは `arena + bank * 128 MiB` で不動。**Graph を使う外部ワーカー（SDXL 側）でも再キャプチャ不要**（SDXL ワーカーが Graph を使うかは 要実測）
- 上限 `FNX_L2_FOREIGN_MAX_BANKS`（既定 4）を超えて map できない。超過要求は拒否でなく **窓を絞って受け、残りは次 slice へ回す**
- 追い出された `L2_COLD` 行は、promote されるまで `l3_pool`（`l3_pool.hpp:120`）または GGUF `fill_row()`（`l2_banks.cu:351`）で答える（Phase 0 の clean-drop 規律のまま）

**1c 実装時点の反映（Commit 33 `bd9447b07`、`FNX_IMG_WINDOW` 既定 OFF）**

- 窓は **Python 側に作った**（`terminal/serve/l2_window.py`、270 行）。Phase 0 のエンジンには窓 API が無く、外部ワーカーが叩ける扉は HTTP の `demote` / `promote`（`server.py:1576` / `:1593`、`Service` 側 `:5793` / `:5800`、共通土台 `_l2_move()` `:5826`）だけだからである。上の `banks::window_open()` / `window_close()` は **C++ 側の窓として将来へ譲る**（呼び側は `WindowDoor`（`:214`）の 2 本を差し替えるだけで済む形に切り分けてある）
- ノブは `FNX_IMG_WINDOW`（`:41`、既定 OFF）、`FNX_IMG_WINDOW_BANKS`（`:57`、既定 2、1..ceiling）、`FNX_IMG_WINDOW_MAX`（`:63`、既定 4、1..64）。2.6 の `FNX_L2_WINDOW_BANKS` / `FNX_L2_FOREIGN_MAX_BANKS` は **C++ 窓が実装されるときの予約**で、1c は Python 側 3 ノブで同じ値を受ける
- 骨子：`plan_slices()` `:73` が 128 MiB 毎の `(offset, bytes)` を組み、`Window.borrow()` `:123` が **二重に絞って**要求する（窓と、盤がすでに空けている分の両方。空き 0 は 1 回だけ半減してから 0 を返し、0 は「叩き直さず止まる」合図）。`Window.hand_back()` `:151` は slice が終わり次第 **同一 lease のまま返す**（冪等）。`Window.walk()` `:161` は slice ごとに borrow → compute → hand_back を繰り返し `peak_banks` を報告する。満窗判定は `_banks_open()` `:197`（60 MiB でも 128 MiB でも **0 枚なら 0**）
- 「外部ジョブは `demote`/`promote` を呼ばない」は **close が全量 promote を呼ばない**という意味に読み替えた。`Window.close()` `:187` は lease を離すだけ。返却は `WindowDoor.hand_back()` `:246` が `promote` を `mode="empty"`（空いた席だけを埋める）。母艦 hot 帯の埋め戻しは画像側の既存周期（`images.py:2256` の `_l2_promote_move()`）に委ねる
- 漏斗は `images.py:_l2_window_room()` `:2096`（3 経路共通）。ask を ceiling へ上限し figures へ `mode_used` を残す。`_l2_step_down()` `:2129` は **tenant 名（`l2_window.IMG_TENANT` = `img_core`、`:33`）を付与**して降ろし、**窓 ON では `mode="all"` を target-demote へ反転**させる（`:2140`。`all` は 45 枚全降ろしなので ceiling が無意味になるため）。引擎側が `tenant` を知らなければ `TypeError` で従来呼びへ戻る
- 外部要求の元値 2.8 GiB（`xmoe_rw/src/xmoe_rw/jit_synthesis.py:128 PHASE_A_BUDGET_GIB`＝22.4 枚、`main @ 2e852d3` で凍結）への対応は **Strata 側の `bounded_room()` `:252`**（`cap = free + ceiling * 128 MiB`）であり、`xmoe_rw` は編集していない
- 検証は `terminal/serve/test_l2_window.py`（24 tests）：2.8 GiB が 12 slice で **peak 2 枚**（末尾 51 MiB は 1 枚）／32 枚要求も ceiling 4 枚の worker で完走／slice 例外と `with` 離脱で lease が返る／部屋が無いなら半減→`short`／既存の空きだけで満たす／全 ask に tenant が付く／**窓 OFF 時は呼び形が従来と 1 バイトも変わらない**

### 2.5 退避メタブック（evacuation book）と即時バースト復元

**現状の損失**：退避ブロックが `std::malloc` の pageable（`l2_banks.cu:1477`、コメント `:692`、`Parked` `l2_park_release.hpp:79`）。実測 pageable probe 15.06 GB/s（`m_zb1:79`）で、pinned D2H 42.41 GB/s と比較して約 1/2.8。 pageable 退避は RAM も圧迫する（56 GiB 枠）。

**設計**：退避そのものを RAM に写さず、**行の居所を記録するだけ**の本を持つ。

```
struct EvacEntry {                 // 1 行 1 件、unmap の前に公開（release）、promote 側は acquire
  int row_id;                      // layer * NEXP + expert（既存の行番号体系）
  size_t arena_off, bytes;         // 元居た場所（bank_of()/bank_start(): l2_fill_order.hpp:62-63）
  uint64_t generation, crc64;
  Home home;                       // L3_CHUNK | GGUF_SPAN | PARK_BLOCK | NONE
  int l3_chunk_id;                 // L3_CHUNK のとき：l3_pool の chunk（l3_pool.hpp:95-104）
  Span gguf[3];                    // GGUF_SPAN のとき：expert_fill::read_spans()（expert_fill.hpp:182）
};
```

- **L3_CHUNK**：Phase 0 の `cold_pool` にすでに pinned にある行は、写しを作らず chunk id だけ記録する → 復元は **chunk 単位 1 本の H2D**（行あたり呼び出しをやめる）
- **GGUF_SPAN**：pinned に無い行は 3 スパン（`read_spans()`）で GGUF を指す。復元は pread + 量子化（`fill_row()` の既存手順、`expert_fill.hpp:142`）
- **PARK_BLOCK**：既存 pageable 退避は互換のため残すが、**新しい退避では使わない**（`FNX_L2_PARK_PAGEABLE=1` で従来動作に戻せる）
- 復元バースト：promote（`l2_banks.cu:1676`）と `refill_parked()`（`:1908`）に「**本に載っている行だけ、home 別に束ねて返す**」モードを追加。期待効果は pinned H2D 実測（要実測）で確定させる。5.19 GiB 満杯アリーナ（`m_zb1:263`）の一括復元が現状どれだけ遅いかも **要実測**

**1a-ii 実装時点の反映（Commit 24 `d869efea0`、`FNX_L2_BOOK=0` 既定）**

- 実体は `src/l2_evac_book.hpp`（namespace `fnx::l2::evac`、CPU 専用・286 行）。設計スケッチとの差分は意図的なもの：**`crc64` と `Span gguf[3]` は持たない**（GGUF 側のスパンは復元時に `FileGeo.rg` ＋ `expert_fill::read_spans()` から毎回導出する方が正しく、写しを持つと層配置が変わった瞬間に古くなる）。`l3_chunk_id` の代わりに `src`（ホストバイトの実アドレス）を持ち、追い出し順序の手がかりとして `bank` を持つ。
- 行番号は `row = layer * NEXP + expert`（`c.at[]` の添字そのもの）。公開は `note()` 内で **claim（absent→building）→ stage → publish（release）**、読取は `get()` で state→copy→state（`l3_pool.hpp:276-289` と同形）。**同一 row の書手は 1 人**：demote / promote / refill はいずれも `l2_banks.cu` の `G::mu` を取っているためで、アトミックは「書手の肩越しに読む側」用。
- **世代（generation）**はlease カウンタ（`l2_banks.cu:650`）。新しい demote が古い Ready 行を上書きするのは `s->e.gen < gen` のときだけ（`l2_evac_book.hpp:141`）。旧世代が新行を消そうとしても refuse される。
- 復元バーストは設計スケッチの「home 別に**コピーを束ねる**」ではなく、**既存の `fill_row()` を変えずに、その前に GGUF 側だけ先読みする**形にした（`burst_warm()` `l2_banks.cu:1121-1183`）。L3_CHUNK / PARK_BLOCK の行は RAM が答えるので **touch しない**（=ページキャッシュを「読み直す必要のないバイト」で汚さない）。GGUF_SPAN の行だけ `expert_fill::touch_row()`（`expert_fill.hpp:210`、1T 0.38 GiB/s・4T 1.37 GiB/s・8T 1.90 GiB/s 実測済み）を `FNX_L2_BURST_THREADS`（既定 4、clamp 0..32＝0 で先読みだけ OFF）＋呼び出し側のスレッドで当てる。promote `:2038-2047` と `refill_parked()` `:2188-2197` の 2 箇所から呼び、`FNX_LOAD_TRACE=1` では `l2: promote: / l2: refill: read ahead ...` の区間行、ログ本体は 1 回目と 64 回目ごとに 1 行（過去 114 万行スパムの教訓）。
- 延期した項目（1b 以降・要実測）：**L3_CHUNK の chunk 単位 1 本 H2D**（行あたり `cudaMemcpy` をやめる束ねコピー）、`refill_card()` の per-row `std::vector<char> tmp(whole)` 再利用（`l2_banks.cu:947`、RLIMIT_MEMLOCK と相談）、park ブロック 1 枚共有の参照カウント手術、そして burst 自体の GiB/s 実測（Gate C）。
- Gate A に `tools/l2_evac_book_test.cpp`（33 本目）を追加済み：home 3 種のラウンドトリップ、状態機械（building 中は読めない／abort で復帰）、世代の手渡し、`plan_burst` の home 優先と `max_rows`/`max_bytes` 境界、8 スレッドで同一 row の claim 成功は 1 件、writer 2000 回の肩越し reader が半分でも答えを受け取ること。

### 2.6 新規ノブ（すべて既定 OFF）

`FNX_L2_BANK_CLASS=0`（総スイッチ）、`FNX_L2_WINDOW_BANKS=2`、`FNX_L2_FOREIGN_MAX_BANKS=4`、`FNX_L2_BOOK=0`、`FNX_L2_PARK_PAGEABLE=1`。OFF 時は `pick_banks()` にクラス行列を渡さない分岐を通し、**API・ログ・テーブル NULL 集合・ドライバ呼び出し順は現行と完全一致**を Gate A/B で確認する。

- 1a-i 実装時点の反映：HOT 帯の境界は `FNX_L2_BANK_HOT_MIB`（既定 0＝HOT 帯を作らない）で受け、`l2_banks.cu` の割当側が resident 行のバンク跨ぎから埋める。`pick_banks()` の `through[]`（通過済みフラグ）は **1a では常に 0 を渡す**＝通過判定の実供給は 1c のスライディングウィンドウ側で行う。`cls[]` / `through[]` / `max_foreign` は既定引数で、OFF 時は `nullptr` / `nullptr` / `-1` を渡すため比較器も walk も従来コードそのものを通る（Gate B 差分 0 行で確認済み）

## 3. モデル分解フォーマットと L4/L5 混在カタログ

### 3.1 バンク資産のファイル契約（128 MiB 不変が生命線）

```
<asset>.bank128        # ちょうど 128 MiB。ペイロードのみ（ヘッダを内包しない）
<asset>.bank128.idx    # 小メタ 1 枚（JSON）。ペイロードと同一ディレクトリ
<asset>.manifest       # モデル単位の台帳（3.2）
```

- **ヘッダを 128 MiB の中に食わせない**。`bank_of()` / `bank_start()`（`l2_fill_order.hpp:62-63`）とアリーナオフセット算術を 1 文字も変えないため（`bank % granule == 0` 検査 `l2_banks.cu:1140` も自動的に成立）。5070 の granule 実値は 要実測
- 1 行は **バンを跨がない**（`row_geometry()` `expert_fill.hpp:88` の `row_bytes` で決まる）。跨ぐ場合は行表で 2 片に分けて記録する（現行 GGUF 直読は 1 行 = 3 スパンなので、跨ぎ支持は分解ツール側の仕事）
- `.idx` の必須項目：`magic FNBX` / `version` / `bank_bytes=134217728` / `payload_class`（2.1 の 7 種）/ `format_tag`（下表）/ `family`（`slot_abi.py:17-21` と同語彙）/ `model_id` / `bank_index` / `rows[{row_id, off_in_bank, bytes, dtype, quant, crc64}]` / `source{file_format, path_knob, payload_off, payload_bytes, dtype, size, mtime}` / `dirty` / `tier_hint=nvme|hdd` / `payload_crc64` / `delta{kind, base_digest, rank, chan_mask_off, plane_index}` / `idx_crc64`
- `source` は `l4_policy.py:188` の `L4SourceRef` と同型（file / format / 絶対 payload offset / byte count / dtype）。`path_knob` は `${NAME}` マスク（`l4_policy.py:46`）を使って個人の絶対パスを台帳に残さない
- `dirty=true` の資産は **clean drop 不可**（`l4_policy.py:379-380`）→ L2 から外すとき必ず L3 に保持し、`iface.safetensors` へ flush してから捨てる

`format_tag` の語彙（未知の値は**読み込み拒否を 1 行で出す**。推測しない）：

`RAW` / `GGUF_ROW` / `SAFETENSORS_TENSOR` / `LOWRANK_DELTA` / `ACTIVE_CHAN_DELTA` / `BITPLANE_SLICE` / `AUDIO_FRAME`

- as-built（Commit 27 `src/bank128.hpp:58-107`＝tag 辞書 `:58-68`、`tag_name()` `:70-81`、`tag_from_name()` `:87-91`）：上記 7 語が辞書で、`RAW` は「構造を何も主張しない opaque な 1 枚」（行表を空で持つ唯一の形）。大小含めて完全一致のみで、近似名は `TagUnknown` → 拒否。`RESERVED_<数字>` は辞書がまだ取っていない枠として弁別し、拒否文で「typo ではなく未実装の tag 名」であると書く（`tag_reserved_name()` `:102-107`、拒否文は `:1118-1121`）
- 差分 3 語（`LOWRANK_DELTA` / `ACTIVE_CHAN_DELTA` / `BITPLANE_SLICE`）は `delta_tag()` `:96-98` が真を返し、その場合 `.idx` は `delta{}` を必ず持つ（単独 clean drop 不可。書込み側 `:699-706`、読込み検証側 `:824-842`）

### 3.2 L4/L5 統一マニフェスト

```
{
  "model_id", "family", "quant", "arch_note",
  "assets": [{"path_knob", "idx_knob", "tier_hint": "nvme"|"hdd", "payload_class",
              "size", "mtime_ns", "payload_crc64", "resident_default": bool}],
  "tiers": {"nvme": {"path_knob"}, "hdd": {"path_knob"}},
  "split": {"bank_bytes": 134217728, "rows_per_bank_max": N, "generated_at", "tool_version"}
}
```

- 目録の無効化は `header_catalog` の規則をそのまま使う：**`size + mtime` が動いたファイルだけ再読**（`header_catalog.py:13, :399-400, :422`、`build_catalog()` `:387`）。アセット数が増えても stat 1 回/枚で済む
- 母艦 GGUF も同一マニフェストに「`payload_class = GGUF_ROW`、`tier_hint = nvme`、`resident_default = true`」の 1 エントリとして乗せる。これで**GGUF 直読と分解バンクが同じ目録上の同格になる**

as-built（Commit 28、実装 `engine/src/split/src/tier_catalog.hpp`／検証 `engine/src/split/tools/tier_catalog_test.cpp`）。上記の契約を、語彙を重複させずに `bank128` の上へ乗せた：

- `fnx::tier` は `bank128` の JSON パーサ・knob 検査・`write_atomic` をそのまま使う（`tier_catalog.hpp:44-45`）。tier 語彙も `bank128::tier_hint_known()` に一任（`tier_from_name()` `:66-70`、呼出 `:67`）し、辞書が 2 本になる事故を防ぐ
- `payload_class` は 2.1 の **L2 テナント辞書そのもの**（`l2_bank_class.hpp:41-115` の 7 種）。`FREE` は「空席」で借り手ではないので宣言を拒否する（`tier_catalog.hpp:294`。要求側は `BankRequest::check()` `:223`）
- `format_tag` は 3.1 の語彙（`bank128.hpp:58-107`）。**誰の席か（class）と中身の形（tag）は別軸**で、両方が `.idx` の記録と一致しなければリースは出ない（`check_asset()` `:639-672`。model / family / tier / crc も含む）
- 判別式は **「`idx_knob` が無い＝原本」**。原本は `format_tag == GGUF_ROW` かつ `payload_crc64 == 0` に限る（`:310-318`＝そこから切り出した bank が 1 枚も無い、という意味）。それ以外は `size == 134217728` かつ `idx_knob == path_knob + ".idx"`（`:321-328`。パス規約は `bank128.hpp:947`）
- アセットは宣言済み tier のノブ配下にしか置けない（`:472`）。同一 `path_knob` を 2 エントリに載せない（`:478`）、`path_knob` は **1 ファイルを名乗る**（`${NAME}` 単体のディレクトリは拒否：`:287`。mtime 失効判定と重複判定が意味を失うため）、`size > 0` と `mtime_ns > 0` も必須（`:302, :306`）
- 台帳ファイル自身に crc は無い（`:386-387`）。失効は **ledger file の `size + mtime`**（`Catalog::refresh()` `:715-742`）。動いた台帳だけ再読し、1 枚でも読めなければ**台帳は最後の正常値を残す**。戻り値は再読枚数で、`0`（動き無し）と `-1`（壊れた）を区別する
- 書き込みは `write_manifest()` `:630-633` ＝ `check()` → `bank128::write_atomic()`（`bank128.hpp:919-944` の `.new` + rename）。半書きの台帳は存在しないのと同じ
- `resident_default` は as-built でも持つ（`:269`）。既定 `false`（外部資産は不常駐）で、母艦 GGUF だけ推奨値として宣言する。実際の常駐判断は L2 側の充填順序（`l2_fill_order.hpp`）が決める

### 3.3 L5（HDD）導入とホットパス境界条件

- `league.py:38-46` の `Tier` に **`JHL`（HDD）を JFL の下（rank 5）**として追加し、`colder()` / `hotter()`（`:48-56`）の順に組み込む。既存の `TierAffinity.max_tier`（`:94`、比較 `:101`）で「レンダリングブロックは JFL まで」等の事実を宣言しているため、**HDD を上限に含む guest を 0 個に保つことが HDD シーク回避の第一の防御**になる
- エンジン側の絶対条件（ホットパスに HDD を混ぜない）：
  1. Decode の miss 応答が参照してよいのは **L1 / L2 / L3 / L4（NVMe）まで**。`tier_hint = hdd` の資産は miss 応答の候補にしない（回答先決定は `row_home()` `l2_bank_pick.hpp:381`）
  2. HDD を読むのは (a) オフライン昇格コピー、(b) 128 MiB 分解、(c) 目録生成 の 3 箇所だけ
  3. **（Step 1c 補正）Prefill 批量も HDD を読まない。** `route_allows()` は `hdd` を `prefill_batch` でも全面拒否とし、HDD を読んでよいのは昇格・分解・目録の 3 経路だけになった。ページ返却誓約（`hand_back_pages`）は **L4（NVMe SSD）側の規律**として要求に残す（既存 drain 規律：`prefill.cu:1998-2011` / `l2_pf.cu:1361-1370` / `model.cpp:2689`）
- L5→L4 昇格＆分解パイプライン（オフライン CLI、既定は手動実行）：
  1. 原本のヘッダのみ読む（`header_catalog.py:387`）→ 行表を作る（GGUF は `row_geometry()` と同じ規則、safetensors は index をそのまま）
  2. 128 MiB 単位で行を詰める（行は跨がない）→ `.bank128` ＋ `.idx` を L4 ディレクトリへ書く
  3. crc と `size + mtime` を記録し、マニフェストの `tier_hint` を `nvme` へ更新（HDD 原本はそのまま残す＝アーカイブ）
  as-built（Commit 31 `c2cdd794c`）：上記 1〜3 は **オフライン CLI として実装済み**。`engine/src/split/src/bank_split.hpp`（1,354 行）が `GgufRows`（`:205`、`expert_fill::row_geometry()` と同じ行切断）→ `FlatRows`（`:133`）→ `cut_banks()`（`:392`）で `.bank128` + `.idx` を書き、`verify_ledger()`（`:629`）が盤上の 1 枚をヘッダから検算し、`promote_copy()`（`:756`）が L5→L4 昇格コピーを担う（`hdd` からホットパスへ出ようとする要求は拒否）。CLI は `engine/src/split/tools/bank_split_main.cpp`（`do_split`:103 / `do_promote`:171 / `do_verify`:196 / `do_catalog`:209 / `main`:249）で、`split_bank_split` ターゲット（`engine/src/split/CMakeLists.txt:255-260`、`EXCLUDE_FROM_ALL`）。**推論ホットパスは 1 行も触っていない**（Gate B 差分 0 行で確認）

### 3.4 母艦コールドと他モデルのミックスロード IF

エンジンが見るのは 1 種類の要求だけ：

```
struct BankRequest {
  SourceRef   src;          // GGUF（RowGeo）でも分解バンク（.idx 行表）でも同じ形
  PayloadClass cls;         // 2.1
  int         need_banks;   // 2.4 の窓
  int         priority;     // 2.3 の order_key に寄与
  bool        must_answer;  // false のとき枠が無くても待たない（非必須経路）
};
```

- 実体読み込みは 2 系統を**同じリース・同じ drain 規律**で回す：GGUF 行は `expert_fill::fill_row()`（`l2_banks.cu:351`）、分解済み資産は `.idx` 行表に基づく新リーダー（`pread` 1 発 → `cuMemcpyHtoD`）
- 呼び出し側は `must_answer` の扱いだけ既存の規則に合わせる：Decode の必須行は `l3_pool::ensure(..., wait=true)`（`l3_pool.hpp:120`）で必ず実体化、非必須（arena refill 等）は従来どおりスキップ

as-built（Commit 28）。`fnx::tier::BankRequest` は宣言どおりの 7 字段（`tier_catalog.hpp:211-241`）：`src` / `cls` / `tier_hint` / `need_banks` / `priority` / `must_answer` / `hand_back_pages`。`PayloadClass` は 1 バイトで運ぶため `bankcls` の数値をそのまま使い、`Free` は要求側でも拒否する（`:223`）

- `SourceRef` の kind は 2 種だけ（`:139-143`）：`GGUF_ROWS`（`expert_fill` の `row_geometry()` と同じ行切断。`payload_off` / `payload_bytes` / `dtype` を名乗り、bank も行も持たない）と `BANK128`（`.idx` の行表が教えた `bank_index` / `row_id` を名乗り、1 バンク超の要求は拒否）。**kind を間違えると check が落ちる**（`:178-197`）
- パスは絶対パスも `..` も許さない `${NAME}` 系のみ（`SourceRef::check()` の shape 検査 `:169-171`、規則は `bank128.hpp:971-993` ＋ `resolve_ref()` `:995-1010`）。解錠は読み手の判断（`resolve()` `:202-207`）で、**未設定ノブは台帳の不正ではなく実行時の拒否**
- _HOT パスの絶対条件は `route_allows()` の表になった（`:106-133`）。`nvme` は 5 ルート全て可。`hdd` は `catalog` / `split` / `promote` の 3 経路だけ可で、`decode_hot` は常に拒否（拒否文は「先に nvme へ昇格」を名指し：`:116-119`）、**`prefill_batch` も Step 1c の境界補正で全面拒否**（`:121-131`。拒否文は「返却誓約は NVMe 上の批量を安全にする規律であって、プラッターの通行証ではない」と述べる）。`hand_back_pages` は NVMe 側の規律として要求字段に残す
- 呼び出し側が尋ねる問いは 2 つだけ：`BankRequest::answerable(route, err)`（`:238-240`）と `Catalog::allow(asset, route, hand_back_pages, err)`（`:754-761`）。どちらも**ファイルを 1 回も読まず**に desk テストで全組合せを網羅できる（`tier_catalog_test.cpp` が route × tier × promise を全走査）
- as-built（Commit 30 `6245e1e8c`）：`.idx` 行表に基づく実リーダーと `fill_row()` の `BANK128` 分岐を **1c で実装した**。`bank128::Reader`（`src/bank128.hpp:1216`、`open()` `:1227` / `index()` `:1285` / `verify_rows()` `:1292` / `read_row()` `:1298`（1 発 `pread`）ともう 1 形 `:1346` / `fresh()` `:1366`）が 3.1 の契約を読み、`expert_fill` 側は `RowGeo` に `bank` / `bank_dtype` / `bank_quant`（`src/expert_fill.hpp:93-95`）を載せるだけで `fill_row()` `:200` が `fill_row_from_bank()` `:186` へ分岐する（`read_spans()` `:242` も bank 対応、`BankRow` `:43` / `Bank` `:55`）。**`bank` を渡さない呼び手は GGUF 経路を 1 行も進まない**（既定 OFF。Gate A で 1 バイト一致）
- as-built（Commit 32 `375a3fd4a`）：リースは **誰の席か** を憶える。`demote` / `promote` の `tenant` 列（`server.py:1576` / `:1593` / `Service` 側 `:5793` / `:5800`、`_l2_move()` `:5826`、`ask["tenant"]` `:5844`）→ エンジン側台帳 `bankcls` の Tenants（`src/l2_bank_class.hpp:245` / `:258`、登録 `src/l2_banks.cu:1308`）→ `L2STATUS` の `bank_tenants`（`tools/sfnx.cpp:1333` / `:1346`）。**`FNX_L2_BANK_CLASS=1` のときだけ**露出し、OFF 時は `L2STATUS` が 1 バイトも動かない（`terminal/serve/test_l2_tier.py:688` / `:701`）

## 4. L2→L1 汎化（帰化）と OCuLink 差分スワップの予約口

### 4.1 帰化契約

1. 既存の受け皿：`l2_fork_pool.py:1-31`（`forked → maturing → gated_active`、3 点台帳、`l1_promoted`）と `cold_clone_rw.py:436` の clone bank（1 枚 `.safetensors` `:900`、`slots_for()` `:566`）
2. 卒業時に **帰化レコード**を L4 資産として書く：`{organ_id, layer, expert|delta, bank 参照, payload_crc64, quant_target, gate 証跡, l1_seat_hint, generation}`
3. エンジンはそれを **class `DISTILL_RW` の 1 バンク**として L2 に上げ、客観ゲートを通過したものだけ「同格昇格」レコードで **L1 席（`ec.slot_of`）へ書く**。L1 席の書込み権限は Phase 0 の `cache_plan` 系統（`engine.cu:1311` 注記が前提）と 2Q（`FNX_L2_2Q`、`engine.cu:1177-1182`）の両方から 1 箇所に集約する
4. **決定性**：L1/L2 の担当分割は現在 `mark_l1_owned()`（`l2_fill_order.hpp:98`）が profile の.hot 順一意に決める。帰化器官はこの順序へ**明示的な上書きリスト**として加え、起動ごとに同じ分割になることを保証する（Commit 20 の L1/L2 非重複前提を壊さない）
5. 定員：L1 は 24,460 席で満杯（`m_zb1:342`）。帰化器官を入れるには**追い出される行の選定規則**（hot 順末尾との交換）が要る。実測効果（33.5 tok/s → 目標 60〜80 tok/s）は **要実測**

as-built（Step 1d、Commit 34..39）。契約はそのまま実装に降りた（既定 off、`FNX_ZERO_BOOT=0` の起動は 1 行も変わらない）：

- 帰化レコードとゲートは `engine/src/split/src/l2_naturalize.hpp`（読み取り専用の `graduates.txt`、1 行 1 器官）。`format_tag` は `bank128` の辞書でしか解釈せず、差分 3 種は `delta_refusal()`（`l2_naturalize.hpp:218-223`）が「Step 2 の復号器待ち」を両数値付きで 1 行拒否する＝**契約は通るが実体は書かない**境界を明示した
- 席の実書き込みは `Engine::naturalize_seats()`（`engine.cu:1778-2246`）。書く前に 4 つの質問へ答える（`l2_naturalize.hpp:313-329` の `Quiet` / `may_write()`、呼び出し側 `engine.cu:1877-1891`）＝① カードの stream が同期済み ② CUDA Graph が non in-flight（`warming_` と `warm_pass::on()` が両方下りている） ③ 他 tenant の lease が無い ④ 画像／音声ワーカーが動いていない。1 つでも足りなければ 1 席も書かず次の静止境界へ回す
- 1 境界で書く器官数は `FNX_L2_NATURALIZE_ROWS`（既定 16、`engine.cu:1727-1735`）。帰化定員は record の `l1_seat_hint` と各プール定員 `ec.n[p]` の交差で決まり、追い出した行の owner は表ごと巻き戻る（復帰は `engine.cu:2201-2219`）。Xid 13 を踏まないため書き込みは `cudaDeviceSynchronize()` の後 only
- 決定性：`mark_l1_owned()`（`l2_fill_order.hpp:98`）が profile の hot 順で組んだ計画へ**上書きリストとしてだけ**加わる。同じ `graduates.txt` から同じ席が入ることは `l2_naturalize_test.cpp:865-971`（group 11 の (a)-(h)）が GPU なしで検証する
- idle ループの配線は `sfnx.cpp:1305-1325`：`zero_hydrate()` より先に `naturalize_seats()` を置く（帰化が予約済みの席を refill に踏ませない）。両 pass は自分のノブが off なら即 return するので、通常起動のループは 1 命令も増えない
- ノブ：`FNX_L2_NATURALIZE`（既定 off）／`FNX_L2_NATURALIZE_SRC`／`FNX_L2_NATURALIZE_ROWS`。off のとき Gate B の `cuobjdump` 差分は 0 行

### 4.2 128 MiB バンクヘッダのペイロード種別予約口

- `.idx` の `format_tag` と `delta{}` が予約口。将来の差分スワップは **同じ 1 バンク契約のまま `format_tag` を差し替える**だけで、ローダは新分岐を増やさない（未知 tag は 1 行で拒否）
- 差分種の要求条件：`base_digest` が**基底行を一意に名乗ること**（母艦行は量子化 IQ3_S で保持されているため、基底の量子化名＋crc まで記録する）。差分が IQ3_S 基底の上で元の出力を再現できるかは **要実測**
- OCuLink（PCIe Gen3 x4）の実測帯域は本設計では未測定 → **要実測**。設計上の要求は「1 行の `gs + ds` 全量を送らず、基底行＋差分（rank / channel mask / bitplane）で同等の更新を済ませる」こと

### 4.3 Prefill 並走先読み

`l2_pf.cu` の slot env は `s.env + reg[l].base * slot_bytes` で張られ（`:162-165`）、`plan()` はパスキー単位で組む（`:904`）。差分要求・次回層の行はこの**層境界の空きバーストに相乗り**させる（新しいストリームを作らない）。既存の drain 点（`:1361-1370`）の直前に発行する。

## 5. 段階実装ロードマップと Gate

| Step | 内容 | 触る場所 | 既定 | 期待効果 |
| --- | --- | --- | --- | --- |
| **1a** | C++ の バンク クラス台帳 ＋ 追い出し順序 ＋ 退避メタブック ＋ 復元バースト | `l2_bank_pick.hpp:92`（比較要素）、`l2_banks.cu`（台帳・demote/promote・refill）、`l2_offload.cu:4262`（静止ゲート） | 全 OFF | 退避を pinned/GGUF 基準にし、promote 復元を行単位 D2H から束ねた H2D へ |
| **1b** | 128 MiB 分解フォーマット（`.bank128`/`.idx`/`.manifest`）＋ L4/L5 統一カタログ＋ホットパスの route ゲート | 新規 `engine/src/split/src/bank128.hpp`、`src/tier_catalog.hpp`、`tools/bank128_test.cpp`、`tools/tier_catalog_test.cpp`（`CMakeLists.txt:236` に登録） | OFF | GGUF 直読（19.32 GiB/pass、`m_zb1:356`）を分解済み L4 資産の 1 発 pread へ置換える土台。**1b は契約と目録までで、エンジン実行経路は不変** |
| **1c** | Illustrious コア／教師（CLIP）の 128 MiB スライディング実行 | `jit_synthesis.py:4115` の 一括 demote → window lease、`images.py:2611` の 4000 MiB 要求 | OFF | 借用ピーク **22.4〜32 バンク → ≤ 4 バンク**（42 枚中 38 枚を母艦に残す） |
| **1d** | 音声モデル＋L2→L1 汎化接続 | 4.1 の 3・4（`mark_l1_owned()` 上書きリスト、L1 席 書込み） | OFF | Decode 33.5 → 60〜80 tok/s（要実測） |

1a のコミット分割：`1a-i` クラス台帳と `pick_banks()` 順序（クラス OFF で完全互換）／`1a-ii` 退避メタブックと復元バースト（`refill_parked()` に home 別束ねモード）。

**1b の配置方針（ユーザー方針訂正を反映）**：`xmoe_rw` は Strata-TP と同一システムなので独立させない。1b の実装・検証は **Strata の `feat/step1-unified-128m-banks` に一本化**し、`xmoe_rw` は `main @ 2e852d3` を clean に保ったまま読み取り参照だけする（`header_catalog.py:399-400` の stamp 規則と `league.py:38-56` の `Tier` 順序は、HDD 昇格 CLI を書く時点で踏襲すれば足りる）。1b のコミット分割は `1b-i` 分解フォーマット（`bank128.hpp`）／`1b-ii` burst 返却・`L2STATUS` 内訳（Commit 26）／`1b-iii` 統一カタログと route ゲート（`tier_catalog.hpp`）。

**1c のコミット分割（as-built・Commit 30〜34）**：`1c-i` `.idx` 実リーダー＋`fill_row()` の `BANK128` 分岐（Commit 30 `6245e1e8c`）／`1c-ii` L5→L4 昇格＆128 MiB 分解 CLI（Commit 31 `c2cdd794c`、`src/bank_split.hpp` + `tools/bank_split_main.cpp`）／`1c-iii` `L2STATUS` の tenant 露出（Commit 32 `375a3fd4a`）／`1c-iv` Illustrious／教師の 128 MiB スライディングウィンドウ（Commit 33 `bd9447b07`、`terminal/serve/l2_window.py`）／`1c-v` 本書の as-built と Gate C 事実補正（Commit 34）。**1d（音声モデル＋L2→L1 汎化接続）は未着手**。
### Gate A（CPU 机上・`CUDA_VISIBLE_DEVICES=""`）

- 現行テスト全通過＋新規。as-built（Commit 28）：`engine/src/split/CMakeLists.txt:230-236` の 35 本を `-Wall -Wextra` でビルド（`warn_total=0`・`build_diag` 合計 0）、34 pass、唯一の fail は GPU 要りの既知 `card_check_test`
  - クラス OFF で `pick_banks()` の key が従来と 1 ビット違わないこと（総当たり）
  - クラス ON の追い出し順序が 2.3 の 4 要素辞書順どおりであること（`-inf` が常に前、`L2_COLD` 高オフセット端、同値 tie-break）
  - 退避メタブックの `absent → evac → home(L3_CHUNK|GGUF_SPAN)` 遷移と unmap 前公開（release/acquire）、generation 取り違え拒否
  - `.idx` 行表の 1 行バイト一致・行の跨ぎ検出・ crc 不一致拒否・未知 `format_tag` 拒否
  - 窓の上限超過時に**絞って受け**、`must_answer=false` は待たない

**Step 1b で追加した 2 テスト（Commit 27 / 28、as-built）**

- `bank128_test`（`tools/bank128_test.cpp`、Commit 27 `b7299b9fe`、`check()` 呼び出し 97 箇所）：`build_bank()` → `verify_bank()` の 128 MiB 往復で行が index の記録どおり 1 バイト違わず着くこと・末尾 padding が 0 であること・行の重なり/超え拒否・crc-64/XZ が published 値に一致・**1 文字の移動を行番号で名指し**・未知 tag（typo と `RESERVED_<数字>` の弁別）・`${NAME}` マスクと再解決・原本の `size + mtime`（秒）が変わった瞬間に index が失効すること
- `tier_catalog_test`（`tools/tier_catalog_test.cpp`、Commit 28）：マニフェストの `check()` → `dump()` → 再 parse 往復、**台帳の嘘 19 種**（呼び出し 19 件は `tier_catalog_test.cpp:281-382`、`refuses` ラムダ自体は `:269-275`＝tier 外配置・重複 path・原本に idx・cut bank が 128 MiB でない・class に `FREE`・tag 辞書外・size/mtime 欠落・`bank_bytes` 不一致など）と **path 形の不正 7 種**（`kBad` `:393-394` の 6 種 ＋ ディレクトリ単体の `` `:400-405`）の拒否、`utimensat()` の nsec 込み `mtime_ns` 失効と `Catalog::refresh()` の**アトミック性**（1 枚が壊れたら全 entry が最後の正常値を残し、戻り値 `-1`）、route × tier × promise 全組合せ（`hdd` + `decode_hot` は常に拒否）、`write_manifest()` の残骸（`.new`）が残らないこと
- `build_diag=0`

**Step 1c で追加した 3 テスト（Commit 30 / 31 / 33、as-built）**

- `bank128_read_test`（`engine/src/split/tools/bank128_read_test.cpp`、584 行）：`.idx` 行表からの 1 発 `pread` が **生 GGUF 直読（`expert_fill::fill_row()`）と 1 バイト違わない**こと・4 サイズ（最小層〜最大層）で 512 行完走・1 行が跨いだ 2 片の接続・crc 不一致と未知 tag で Reader が座って沈黙しないこと・`RowGeo.bank` を渡さない限り GGUF 分岐は従来コードそのもの
- `bank_split_test`（`engine/src/split/tools/bank_split_test.cpp`、1,184 行）：分解 → `verify_ledger()` → 再読みの **往復一致**・`slot_bytes` より大きい層をサブバッチ分割しても 1 バッチ版とバイト同一・失敗経路に `.new` の残骸が残らない・L5→L4 昇格コピーの往復と **`hdd` 拒否**
- `test_l2_window`（`terminal/serve/test_l2_window.py`、24 tests）：ピーク借用 ≤ 窓／上限 4 枚で 32 枚要求を回す／例外・`with` 離脱で lease 返却／**窓 OFF 時は demote / promote の呼び形が従来と同一**
- 実施結果（`CUDA_VISIBLE_DEVICES=""`）：C++ **37 本 = 36 pass / 1 fail（GPU 要りの既知 `card_check_test`）・`warn_total=0`**（`logs/tmp/c33_tests/results.txt`。C30 = 36 本、C31 以降 = 37 本で同じ形）、Python **8 スイート 276 本 OK**（`logs/tmp/c33_py_all.log`）

### Gate B（出荷バイナリ非侵襲）

- 増分ビルド error 0・新規 warning 0
- `cuobjdump --dump-resource-usage -arch sm_75`：1a は **ホスト専用なので差分 0 行**、1c/1d でカーネルを触る場合は変更カーネル行のみ明示。ELF 数 `sm_75` 33 / `sm_120` 34 不変
- 新 MD5 を記録するが、**`engine/strata-split-2-sm75` への配置はユーザー判断まで行わない**（本ターンは MD5 `ece65b410c61389b9ebd60f27138be17` を保持）

**as-built（Step 1c、Commit 30 / 31 / 32 / 33 通し実測）**

- 増分ビルド RC=0・新規警告 0、`cuobjdump --dump-resource-usage -arch sm_75` は基準 `logs/tmp/b_res_c15.txt` に対して **差分 0 行**、ELF 数 `sm_75` 33 / `sm_120` 34 不変（`logs/tmp/c33_gateb.txt`）。1c で触れたのはホスト側（C++ ヘッダ・CLI・Python）だけで、`l2_banks.cu` の変更（C32）もホストの台帳のみ＝カーネルは 1 本も再コンパイルしていない
- ビルド生成物の MD5 は **`cd0f4f88c67dcd67221277e557fc9c42`**（記録のみ）。出荷 `engine/strata-split-2-sm75` は **`ece65b410c61389b9ebd60f27138be17` のまま配置せず**保持（本番 `8010` 非接触）

**as-built（Step 1d、Commit 34..39 通し実測）**

- 増分ビルド RC=0・新規警告 0、`cuobjdump --dump-resource-usage -arch sm_75` は基準 `logs/tmp/b_res_c15.txt` に対して **差分 0 行**（7,516 行）、ELF 数 `sm_75` 33 / `sm_120` 34 不変、ビルド生成物 MD5 **`e6006de07384b49e83aeda803f49d3b0`**（記録のみ・出荷配置せず）
- **Gate B を 1 枚ふやした犯人は C++ の 1 行だった（次に同じ目を見る人のために残す）**: `engine/src/split/src/bank128.hpp:879` の 1 引数 `out.resize(n)` は 2 引数版へ委譲され、その `basic_string::resize(size_type, char)` の weak 定義はこのツリーのどのアーカイブにも無い。リンクが解決先を引いた先は `libstrata_core.a(pinned.cu.o)` で、**デバイス関数 0 個の空 fatbin（`.nv_fatbin 0x1068`）**が 1 枚足され ELF が 33 → 34 になった。`out.assign(n, '\0')`（呼ぶのは `_M_replace_aux` 1 個。定義はどのメンバにも無く共有 `libstdc++.so.6` が export）へ置くと挙動はバイト同一のまま、pull 集合は 58 メンバで HEAD と差分 0 に戻った（`logs/tmp/probe_c39/members_head.txt` / `members_c39fix.txt`、map は `map_head.txt` / `map_c39fix.txt`）

### Gate C（dev 8002 実測）

**Step 1a の基準（ユーザー確定版に更新）**

- 通常起動（`FNX_ZERO_BOOT=0`、80.1 tok/s 帯 `m_zb0:159`）での `demote` → `promote` / `refill_parked()` 復元時間の短縮と L2 ヒット復帰（`CPU Hybrid TP` のファイル直読行数が減ること）
- 既定 OFF（`FNX_L2_BANK_CLASS=0` / `FNX_L2_BOOK=0`）時の**完全無劣化**：起動秒数・`temperature=0` 生成一致・`L2STATUS` 出力・`cuobjdump` が現行と同一
- `FNX_ZERO_BOOT=1` は起動 ≤ 30 s を維持（現在 27.5 s、`m_zb1:146`）、`VmSwap ≈ 0`、`majflt` 非爆増、Xid 0

**Step 1c の基準（1a では実証しない）**

- 蒸留／画像ターン中の free bank ピーク借用 ≤ 4 バンクとターン終了後の 42 バンク復旧（`GET /v1/l2/status`、`server.py:5745`）。`m_zb1` では demote が一度も起きていないため（§1.8-4）、4 枚上限の実証はスライディングウィンドウが実際に動く 1c 以降の専用 run に分ける
- 補助観測：`det` / `pf10k` / `dec_after_idle` の tok/s と `l2pf` GiB/pass（基準 `m_zb1:356` = 19.32 GiB、`m_zb1:364` = 33.5 tok/s ＝ `VmSwap` 起因の常時 drain 下での値）

**事実補正（ユーザー実測 `m_zb1` の読み方・Step 1a 着手時に確定）**

- 「42 枚 0 バンク空き」（`m_zb1:263`）は **L2 枯渇ではなく 2,656 席が満席着席した正常状態**（§1.8-4 と同じ読み）。見るべきは空き枚数ではなく、その席が**誰のバンクを踏んでいるか**（Commit 32 の tenant 台帳が初めて観測できるようにした）
- `80.1 → 33.5 tok/s`（`m_zb0:159` → `m_zb1:364`）の低下要因は **`VmSwap 4.72 GiB` による常時 drain**（L3 ミスが毎回 NVMe を再読込する）であって、4 枚の借用ではない。**Gate C は `VmSwap` を 0 へ戻した状態でのみ回す**こと（でないと窓の効き目が drain の影に埋もれる）
- **外部 ≤4 枚上限の実証は Step 1c の Gate C 基準**（1a の基準ではない）。実測は dev `8002` でユーザーが行い、実装ターンの Gate A/B では GPU を占有しない

**Step 1b の基準（分解資産が実際に読めること）**

- `bank_split` で生成した `.bank128` + `.idx` + `.manifest` の CRC-64/XZ 検証と往復（原子的配置・既存資産の上書き不可）、および L5（HDD）登録資産が `DecodeHot` でも `PrefillBatch` でも拒否され、昇格／分解／目録の 3 経路だけが通ること

**Step 1d の基準（帰化が実際に Decode を戻すこと）**

- `FNX_L2_NATURALIZE=1` で `fnx: naturalize: armed` → 進捗 → `done: N of M seat(s) hold a graduation's organs` が出、Decode が 33.5 tok/s 帯から 60〜80 帯へ戻る（`m_zb1:364` 基準）。席を書いた瞬間にリクエストが動いていれば `no seat is written at this boundary` だけで 0 席、次境界で入ること。off／on で `temperature=0` 生成が一致し、on のまま再起動しても同じ席へ入る（決定性）

**dev `8002` で 1 回でまとめて回す手順（1a..1d 共通）**

1. 前提：`VmSwap ≈ 0` を確認してから測る（drain の影が残っていると窓の効き目が読めない）
2. 通常起動（既定・全ノブ off）：起動秒数、`temperature=0` の 256 tok 生成、`det` / `pf10k` / `dec_after_idle` の tok/s（基準 `m_zb0:159` = 80.1）、`L2STATUS` が 1 バイトも変わっていないこと
3. 1a：`FNX_L2_BANK_CLASS=1` + `FNX_L2_BOOK=1` でクラス内訳と tenant タグが出ること、生成は 2 と一致、`demote` → `promote` / `refill_parked()` の復元秒数（満杯 5.19 GiB の復元はここまで 要実測）
4. 1b：1 資産を real 分解して CRC 検証・往復、L5 要求が `DecodeHot` / `PrefillBatch` とも拒否されること
5. 1c：Illustrious／CLIP ターン中のピーク借用 ≤ 4 枚とターン終了後の 42 バンク復旧（`GET /v1/l2/status`）、例外・キャンセル経路でも lease が必ず返ること
6. 1d（音声）：音声ターンを同じ窓で動かし、画像と同時でも合計 ≤ 4 枚・通過即解放・混在競合がないこと
7. 1d（帰化）：上記の Step 1d 基準。`graduates.txt` を差分 tag に差し替えると 1 行拒否で起動し、拒否数がログに出ること（実復号は Step 2）
8. 終始：Xid 0、`VmSwap` 非増、`majflt` 非爆増、本番 `8010` 非接触

## 6. 未確定・要実測一覧

- pinned H2D の実効 GB/s（`m_zb1:79` は experts 0 で 0.00 表記。D2H 42.41 GB/s は実測済み）
- 満杯アリーナ 5.19 GiB の promote 復元時間（現在 要実測）と、home 別束ねによる短縮幅
- `cuMemUnmap` 1 枚あたりの実時間（create+map+access 2.6 ms / 42 枚は実測、unmap は未測定）
- 5070 の `allocationGranularity` 実値（`l2_banks.cu:1140` の検査を通る値であることは起動ログから自明だが、数値はログに出ていない）
- SDXL／音声ワーカーが CUDA Graph を使うか（使っても VA 不動で非破壊、ただし 要実測）
- IQ3_S 基底の上での低_RANK 差分・活性チャネル差分の出力忠実度
- OCuLink（PCIe Gen3 x4）の現行実効帯域
- 帰化器官の L1 定員（追い出す行の選定）と Decode 改善幅
