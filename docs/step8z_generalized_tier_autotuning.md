# Step 8z: 機種固定をやめ、箱とモデルから自分で決めるゼロブート（汎用化 M1 / M2 / M3 確定 ＋ Phase O1）

対象: `feat/step8z-generalized-m1` のコミット `427880934`（M1 `a25e56128` → M2 `271541b70` → M3 `427880934`）に
**M3b（5070 `reserve` の 2 段契約、`16b5332d3`）**と **M3b-2（その見積り是正と `prefill: hc read` の OOM 根治、`15685d2a1`）**、
**M3c（2 段契約の領収書 1 行の印字順訂正）**、その後の **Phase O1（オンライン蒸留 1 段目: `clean` レーン先行と
非 `park` 空席リフィル、§9）**を足したもの。
stage バイナリは Phase O1 の `6634cdbfaf9d03e5b5640f87492835a8`（`logs/tmp/s8z_o1_gateB.txt`。M3c は
`4a37856c91c3dc789682304c18693ab1` で、本番 8010 はその stage で稼働中のまま O1 を確定した ＝ 反映は手元の
`prod_8010_ctl.sh switch zeroboot-grow`）、
出荷バイナリ `443db65350dbde071a851c9350f419be`（**本ステップでも上書きしていない**）。
**M3b の stage `4146e11eb27a2bd5daaec678a902d385` では `zeroboot-grow` が起動に失敗した**（`reserve: settled` 直後の
64-token ウォームで `sfnx: failed: prefill: hc read: out of memory`、`grow_state_8010/strata-tp.log:44745`)。
**M3b-2 の stage `c4aece7d229db2be221e95c400b3b883` で `zeroboot-grow` は完走し、8010 は現在 zeroboot-grow 稼働中**
（同一ログの次の起動ブロック: `reserve: settled: ... 1.77 GiB of 11.5 is free and 1.50 GiB was promised ... -- kept`
`strata-tp.log:44789` → `warm: prompt path (64 tokens)` `:44794` → `warm: prompt path done` `:44809`、
そのブロック内の `answered zero` / `SIGSEGV` / `out of memory` は **0 件**。実測は §6・§7-3）。
新規 CUDA カーネル 0、リンク後 `cuobjdump -arch sm_75` の SASS md5 `c900ea9d9ceede5adeee41a814250396`（14,410,335 行）と**差分 0 行**、
既存シンボル **3,542 不変・追加 0**（`logs/tmp/s8z_gen_m3c_gateB.txt` の `GATE_B=PASS`）。

前提の参照設計は [step8_zeroboot_cluster_prefetch_and_coding_design.md](step8_zeroboot_cluster_prefetch_and_coding_design.md)（Step 8a / 8b）。
本ファイルは「**8010 で今動いている零ブートを、この箱の RAM / cgroup / CPU 数 / GPU 世代 / モデル構造から自動で決める**」
汎用化の確定仕様・撤退ノブ・検証基盤・実測をまとめる。環境変数の一般一覧は [SETTINGS.md](SETTINGS.md)。

## 0. 結論（先に）

1. **固定値を全廃した。** `MLOCK` / `L3_CAP` / `CPU_PCT` / `MEM_SWAP_MAX` / `L2_PF_MIN_ROWS` / `ZB_FILL_SCRATCH_MIB` /
   `L2_RESERVE_GIB` はすべて `auto`（または未設定）で Planner・モデル実値から決まり、**運用者が同名の env で数値を渡すとそれが勝つ**。
   算出根拠は起動時に 1 行ずつ印字される（`fnx: plan:` / `fnx: cpu:` / `fnx: l2pf: short-pass gate ...` / `fnx: l2: reserve: ...`）。
2. **3 ターン合計は M2 完全 `auto` の 77.75 s → M3 完全 `auto` で 64.39 s（-17.2%）**（同一 2080 Ti 180 W・OCuLink Gen3 x4・
   計装 ON・同一プロンプト 3 本。§5）。Decode は `long-A` 31.4 → **59.3 tok/s**、`short-warm` 37.9 → **78.9 tok/s**、
   `long-B-warm` 66.8 → **77.3 tok/s**。
3. **破綻は消えた。** 実測ログ上 `answered zero` は M3 起動ブロックで **0 件**（`grow_state_8010/strata-tp.log` の
   39,494〜41,886 行と 41,887 行以降。旧値 344,064 件は 34,228〜34,229 行までの記録）、`SIGSEGV` / `abort` / `watchdog` は
   grow ログ全体で **0 件**（観測 2027-01-01 10:0x 時点で 42,181 行）。
4. **L3 プールで「既に在った」率は 11.1% → 33.1%**、`refused` は 71,066 → 45,906（-35%）（M2 arm の 36,878 行 vs M3 arm の 41,878 行）。
   種蒔き（`l3_pool::seed_if_room()`）を**両 tier**へ繋いだ結果で、M2 arm のプール行には無い `seeded` 勘定が M3 には出る
   （41,878 行の行末 `19350 seeded, 0 frames back from promoted rows`）。
5. **No-Go を 2 件、実測で決めた**（§7）: 短文パスの「router が選んだ expert だけ切る」は host C++ では**層毎同期の代価が利得を上回る**ため不採用、
   `.bank128`（`FNX_L4_PF_BANK`）は NVMe 48.8 GiB 生成コストに見合う短縮が実証できず不採用継続。

## 1. 「汎用化」の意味（3 つの固定を壊す）

| 壊したもの | 壊し方 | 撤退 |
|---|---|---|
| RAM / mlock の機種固定（`MLOCK=8` 相当・56 GiB ガードの二重控除） | `fnx::mem::plan()` が**自分の非回収分**を引いてから他プロセス分を引き、`room` の中で lock と L3 を配賦する | 同名 env に数値（`MLOCK_MAX_GIB=24` 等） |
| Prefill 短文の固定 256 行しきい | `fnx::l2pf::gate_decide()` が `NEXP` / `TOPK` / 実測 `p_cold` / 1 行の実測 ms から決める | `FNX_L2_PF_MIN_ROWS=0`（gate 完全 off）または数値 |
| 5070 前提の 2.0 GiB 固定 reserve と 256 pairs 固定入替 | `fnx::l2res::decide()`（カード総量・外部床・宣言）と `fnx::l2dyn::ref_picks()`（`tokens x TOPK x NL`） | `FNX_L2_RESERVE_GIB=<数値>` / `FNX_L2_DYN_SHAPE=0` |

`classic`（`FNX_ZERO_BOOT=0`）は**どのファイルでも `zero_boot()` が偽のあいだは動きません**。加えて `scripts/prod_8010_ctl.sh` の
`CLASSIC_STRIP`（178 行目〜）が grow 系 env を`switch classic`と自動フォールバックの両方で必ず `env -u` する（実測:
`logs/tmp/s8z_gen_m3_live_ab.txt:105` の復帰 PLAN に 96 個の `-u` が並ぶ）。

## 2. 確定アーキテクチャ（実 line 番号）

### 2.1 統一 Host RAM Planner（`engine/src/tpopt/tp_opt.hpp`）

- 純関数 `fnx::mem::plan(const MemSnap&, const ModelSnap&, const PlanEnv&)`（**:529**）。`/proc` 読みは別（**:763** で
  `VmLck` / `RssAnon` / `RssShmem` を読んで `self_nonreclaimable_bytes()`（**:441**）を埋める）。
- **単位バグの根治**（M2-bugfix）: `self` は total RSS でも `memory.current` でもなく **`VmLck + RssAnon + RssShmem`**。
  clean file cache は誰の負債でもない（**:504** の式コメント）ので `others = max(0, MemTotal - MemAvailable - self_nonreclaimable)`、
  `room = hard - others`。自分の mlock が外部需要として二重控除されず、`MLOCK=24 + L3=6144` が 56 GiB 枠を**通る**。
- ページキャッシュ予約 `kPlanCacheKeepGiB = 10.5`（**:499**）。`leftover` を無制限にプールへ渡さず
  `give = left_before - kPlanCacheKeepGiB`（**:565**）で上限を切る。明示 `FNX_L3_CAP_MIB` は増えも減りもしない。
- 単位はここで 1 回だけ換算する: `plan_l3_cap_mib()`（**:922**）が GiB → MiB（切り捨て）を変換し、
  `boot_l3_cap_mib()`（**:930**）がプール側の入口に MiB を渡す。**Bug A（`auto` で 7 GiB が 13 MiB になった件）はこの seam の欠落**。
- CPU 需給: `plan_cpu_share(logical_cpus, ncard)`（**:877**）= 空ける本数で決める
  （OS 2 + manager 1/枚 + `max(2, n/8)` を file I/O と page-cache 回収に残す）。32 論理 / 2 枚 → **75%（24 CPU）**.
  ランチャー `out/run_strata_tp.sh` の `CPU_PCT=auto` は同じ式を実装している（M3 パッチ、バックアップ
  `logs/tmp/run_strata_tp.sh.bak_pre_m3`）。
- 2 段ロック配賦 `plan_lock_two_stage()`（**:610** の `floor_bytes` / **:618** `tok_floor_bytes()`）。
  `engine/src/split/src/memlock.hpp` の `LockPart::floor_bytes`（**:49**）と `plan_lock()`（**:163**）がこれを読み、
  予算未満でも `tok_embd` の床を守ったうえで残余を PLE へ回す（床の既定は `min(tok_bytes, 1024 MiB)`）。
- 起動ガードとプールは**同一の計算**（`:engine/src/split/src/model.cpp:2395` が `boot_plan()` を読み、**:2414** が根拠 1 行を印字、
  **:2615** が `fnx::seat::cold_pool_sizing()` を同じ memo から呼ぶ）。

### 2.2 Prefill 短文バイパスと host pinned stage（`l2_pf.cu` / `prefill.cu`）

- gate の seam は 1 行: `if (do_stream && rows < short_pass_gate_rows(s, l1_slots)) do_stream = false;`
  （`engine/src/split/src/l2_pf.cu:1741`、関数本体 **:1691**、契約说明 **:1684-1687**）。
- **未充填ウォームの誤発火防止**（M2-fix）: `p_cold >= 0.95`（= どのカードも 1 層分の copy を持たない起动ウォーム）では
  `do_stream` を落とさず、**閾値の凍結もしない**（`l2_pf_min_rows.hpp` の `gate_decide()` / `wait_line()` が
  「not deciding yet」を 1 回だけ印字。実測 `strata-tp.log:37015`・`39617`・`41926`）。
- 短文に落とす先は**カード側の host pinned stage**（`engine/src/split/src/prefill.cu:1378` の
  `zero_boot() && zb_pf_direct() && zb_pf_cut_host()` で `p.stage` を `palloc<char>()` ではなく pinned 席へ。**:1408**）。
  **Bug B（`do_stream=false` で 108 行返却直後に `__memmove_avx_unaligned_erms` が SIGSEGV）の根治**で、
  経緯コメントは `prefill.cu:475`、`alloc_bytes`（**:483**）が確保量を数える。
- 境界の Fail-Fast: 切断先ポインタと `offset + row_bytes <= alloc_bytes` を host 側で検証してから切る
  （`prefill.cu:2075-2136` の `cut` lambda と `zb_warm_experts`（**:1583**））。
- L8TAP（`FNX_TAP_SPEC`）と L2FOLD（`gen_0005` の 6 シート）は短文バイパスでも**無変更**で、稼働中の現行起動で
  `L2FOLD armed=1 gen=0 noted=6 arena_seats=3 fired=1472 dec_fired=26300` / `L8TAP armed=1 cap=2048` を維持している
  （`out/Strata/scripts/prod_8010_ctl.sh status` 実出力、§6）。

### 2.3 3 階層の排他キャッシュと DMA 寿命保証（`fill_arena.hpp` / `l3_pool.hpp` / `engine.cu`）

- `engine/src/split/src/fill_arena.hpp` は**カード所有の pinned リング**。`take()` は空なら**自卡だけ**
  `cudaStreamSynchronize(0)`（呼び出し側が `cudaSetDevice` を明示する。理由コメント **:33**）で drain してから取る。
  drain は**まず世代を記録**してから同期するので、publish と drain が生存転送の周りで入れ替わらない（**:25**）。
  - `arena_refill`（同期 `cudaMemcpy`）: 写しが終わった瞬間に slot を返す（`engine.cu:1640` / **:1663**）。
  - `zero_hydrate`（非同期 `cudaMemcpyAsync`）: 未完了 slot を保持し、リングが一周したら当該カードを fence してから再利用
    （`engine.cu:1768` / **:1820**、error 分岐でも返却）。既定 `FNX_ZB_FILL_SCRATCH=1`、`0` で即従来（l3_pool 経由）へ。
- `engine/src/split/src/l3_pool.hpp` の `seed_if_room()`（**:468**）は**空き枠だけを種蒔く**（追い出ししないので `dropped` を増やさない）。
  `drop_if_unpinned()`（**:549**）は上位階層がその行を持ったとき**pin 中の席を絶対に離さずに**枠を返す。
  TSan が摘んだ 1 件（`free_rows_.size()` を lock-free の door から読む `row_at_` の競合）は
  mutex 下で更新する mirror で解消（**:733-738** に理由を記録）。
- 接続点は**両 tier**: カード側切断 `prefill.cu:2131` と、tier の slot 充填 `l2_pf.cu:2543`（`fill_seed`）→ **:2855-2856**
  （`pool_fill()` で既に READY の行は読まない。**:2847**。二重ファイル読込 0 を Gate S phase 8 / 10 で検証）。

### 2.4 異種 Tier GPU の VRAM reserve SSOT（`engine/src/split/src/l2_reserve.hpp`）

- 式は 1 本: `clamp(max(kAutoGib 1.0, kAutoShare 0.10 x total, external), kFloorGib 0.5, kCeilShare 0.25 x total)`
  （**:55-58**、`decide()` **:72**）。`FNX_L2_RESERVE_GIB` は**3 状態**（**:59-60**、`named_gib()` **:109**）:
  未設定 = `classic` の 2.0 GiB をそのまま、`auto` = 式、数値 = そのまま（`0` は「宣言なし」の意味にならない）。
- 外部床は `FNX_L2_EXTERNAL_RESERVE_GIB`。成長ループの要求床（`--free-mib-floor 1536`）は `prod_8010_ctl.sh` の
  `GROW_FREE_MIB_FLOOR=1536`（**:160**）から** 1.500 GiB として 1 回だけ変換**される。
- 実稼働ログ（`strata-tp.log:39543` / **:41899**）:
  `fnx: l2: reserve: 1.50 GiB of 11.5 kept (driver=external, auto=1.0/10% share, external=1.50 [FNX_L2_EXTERNAL_RESERVE_GIB], FNX_L2_RESERVE_GIB=auto, ceiling=2.87)`
  → arena は M2 arm の **5.88 GiB**（`:36959`）から M3 arm で **6.50 GiB**（`:39561`）、現行稼働起動では空きを見て **7.50 GiB**（`:41901`）。

#### 2.4.1 M3b: 予約を「確保した瞬間」ではなく「稼働中の約束」にする 2 段契約（`engine/src/split/src/l2_defer.hpp`）

- **実測で確定した欠陥**（`logs/tmp/s8z_gen_m3_systest_report.md` §6-2）: `expert_budget_gib()` が答える
  「free − reserve」は **arena を切った 1 瞬**の事実だった。その "後" に同じ 5070 へ載る自前確保
  （`l2_pf.cu` run table **:949** / expert maps **:959** / 差分 fold store・basis・4 表 **:1240-:1268**、
  `l2_dec.cu` 共有窓 **:775-:778**・card 別 expert 卓 **:824**・batch 窓 **:889-:892**・fold 窓表 **:214-:216**、
  `l2_offload.cu` probe scratch **:3401**・verify 対 **:4321-:4322**）は 1 つも予約を見ず、
  `cudaMalloc` が「ドライバが no と言うまで」halve する。結果: 予約 1.50 GiB 宣言（`:41899`）に対して
  稼働後 free **1,174 MiB**（床 1,536 MiB より **362 MiB** 割れ）→ 成長ループが fail-closed で蒸留を中止。
  内訳は `11.26 − 7.50(arena) − 2.144(slots x2) − 1.146(実測) = **0.470 GiB（481 MiB）**`。
- **契約（`l2_defer.hpp`、host のみ・純関数）**: tier 1 は §2.4 の予約そのもの（変更なし）。tier 2 は **起動時に交渉の余地が
  ない分** ― fold / 卓 / decode 窓 / probe / **1 prompt chunk の行バッファ**（M3b-2 でここへ入った）/ ランタイム余白 ― を
  `demand()` **:205** で合計し、arena と stream slot の envelope `envelope_after()` **:221** から先に控除する。交渉として
  残るのは「chunk をさらに halve する」ことと「stream slot を広げる」ことで、どちらも床を割る ask を
  **`TierRoom`（`l2_pf.cu:550-:571`）と `widen_room_bytes()`（`l2_defer.hpp:185`）が 0 にして最初から試みない**
  （ドライバへ「絶対通らない ask」を出さない＝後述の last-error 汚染の根絶）。
- **余白 `FNX_L2_DEFER_MARGIN_GIB`（既定 `auto`）**: `clamp(max(0.20, 0.02 x card), 0.20, 0.75)`（**:64-66**）。
  cublasLt の handle・algorithm cache・graph pool など「エンジンが byte を数えるのをやめた後」に伸びる分で、
  5070 の 481 MiB のうち名前の付いた部分以外をここが受け持つ（Gate S phase 12（`lifecycle_sim_test.cpp` の `g4_another_gpus_reserve()`）が `reserved_gib >= 481 MiB` を assert）。
- **ログ 2 行（契約 ON のときだけ）**: `fnx: l2: reserve: two-tier contract: ...`（外部床 / 後続遅延確保の内訳 /
  余白 / envelope 実効 / その全てが載った後に残る空き）と、`fnx: l2: reserve: settled: ...`
  （`l2_pf.cu` setup 末尾で `cudaMemGetInfo` を読み直し、「宣言」と実測が違った方が名指しで出る）。
- **撤退と `classic` 非影響**: `FNX_L2_DEFER_CONTRACT=0` で envelope は `budget` と同一（Gate S phase 6 と
  3 層契約 Case 3 が assert）。`contract_on()`（**:107**）が `fnx::zero_boot()` を先看所以、`classic` は名前が
  残っていても 1 バイトも変わらない。`FNX_L2_RESERVE_GIB` の明示数値は従来どおり尊重される。
- 5070 実測値での数値実証（Gate S phase 12）: M3b は `budget 9.76 → envelope 9.25 GiB / 予約 0.51 GiB /
  全 ask 着地後 1,536 MiB` と答え、契約 OFF の再現は **1,055 MiB**（実測 1,174 MiB と同じ側へ落ちた）。
  **M3b-2** では chunk が予約へ入って `budget 9.76 → envelope 9.09 GiB / 予約 0.67 GiB`（named 0.444 + 余白 0.23）になり、
  全 ask 着地後の **1,536 MiB** に加えて **床の上 0.230 GiB ≧ chunk 0.163 GiB** まで数値実証（次節）。

##### M3b-2: 領収書の「次の 1 パス」で床が割れていた（`grow_state_8010/strata-tp.log:44713-:44745`）

M3b の stage `4146e11e` を `zeroboot-grow` で起こした実機は、`settled` の 1 行までは契約どおりに進み、その 4 行後に落ちた。
確定した 3 点（すべて実ログとソース行で特定、推測なし）:

1. **`prompt chunk` が予約の外に残っていた**。`:44714` は「a prompt chunk wants 0.16 GiB and is bounded above that rather
   than reserved」と宣言していたが、chunk は setup の `alloc_rows()`（`l2_pf.cu:1057-:1063`）が **`settled` より前に**確保する。
   よって `:44716`（arena 7.00 GiB・slots 1111 MiB x2・残 2.09 GiB）から `:44736`（`settled` 1.66 GiB）の **0.43 GiB** は
   `fold 0.253 + 卓 0.003 + decode 0.007 + chunk 0.167`（Gate S phase 12 が本番の `fold_bytes()` / `table_bytes()` /
   `dec_bytes()` / `chunk_bytes()` で 0.444 GiB と照合）で、**過小計上は chunk ただ 1 個**。領収書の時点で床 1.50 GiB の上の
   余裕は 0.16 GiB ＝ chunk 1 個未満で、契約が守るべき「以降の ask」を 1 個も収容できなかった。
   → **`chunk_bytes()`（`l2_defer.hpp:162`）を新設**して `demand()` が `rows_b` を加算（`l2_pf.cu:541` の `row_ask()` が同じ
   関数を呼ぶので、envelope を切る数と実際に card へ行く byte が離れない。テストは数式を再実装しない）。
2. **stream slot の拡張が「旧 envelope を持ったまま」新旧合計を要求**していた。拡張は「新しい envelope を先に確保 → 旧を free」
   なので HEAD の `room = free - keep`（**:695**）に対する `cudaMalloc(&bigger, s.env_bytes + grow)`（**:700**）は本機で
   **2.33 GiB** を要求し、free 1.66 GiB の 5070 では必ずドライバが拒否した（旧 arena 7.50 GiB の臂は `free < keep` で room 0
   のため試みず、旧 stage は助かっていた）。→ **`widen_room_bytes()`（`l2_defer.hpp:185`）**で `free - keep - env` を測り、
   本機では ask 0（拡張を試みない＝拒否もエラーも生まれない）。拒否したときは 3 回まで 1 行出す
   （`fnx: l2pf: slots: ... cannot grow here`、`l2_pf.cu:717-:722`）。
3. **`sfnx: failed: prefill: hc read: out of memory`（`:44745`）は自分の確保の失敗ではなかった**。throw 元は
   `prefill.cu:735` の `ckc(cudaGetLastError(), "hc read")`（失敗した boot のツリーでは :726）で、`pf_hc_read()`
   （**:687-:735**）は cudaMalloc を 1 回も呼ばない（確保するのは `FNX_PF_HC_CHECK` のデバッグ分岐 :718-:734 だけ）。
   error 2 は 2. の拒否が thread の last-error に残したもので、何行も下流の checkpoint が代理署名した。
   → **エンジンが「答え」として受け取る ask（cudaMalloc / cudaMemset / cudaHostAlloc）は必ず `(void) cudaGetLastError()`
   で流す**ことを `l2_pf.cu`（**:594 / :624 / :634 / :715 / :816 / :919 / :951 / :1268 / :1277 / :1289 / :2655**）と
   `pf_hc_read()` 冒頭（`prefill.cu:697`）へ徹底。この関数自身の launch 失敗は従来どおり :735 の check が報告する。

Gate S phase 12 にこの boot をそのまま再現する `g4_the_boot_that_died_at_hc_read()`（`lifecycle_sim_test.cpp:1514`）を常設した:
**① chunk 0.163 GiB は実機印字 0.16 と一致・named asks 0.444 GiB は実測 0.43 と一致、② 全 ask が着地しても `free >= 1.50 GiB`
で床の上に chunk 1 個分以上残る＝初回ウォームが拒否されない、③ `widen_room_bytes(1.66 GiB, 1.50 GiB, 2.17 GiB) = 0`＝doomed ask
そのものが出ない、④ 8 / 12 / 16 / 24 GiB card でも同じ不変条件**。撤退は `FNX_L2_DEFER_CONTRACT=0`（envelope = budget に即復帰）、
`classic` は `contract_on()`（**:107**）が `fnx::zero_boot()` を先看所以、1 バイトも変わらない。

- **棚卸しの残り（予約しない物・実測サイズ付き）**: 動的入替の arm は `l2_offload.cu:1043` で stage frame を
  `g.k` 個（`kMaxFrames = 16`、**:346**）× `fb`（= 1 expert 行を両 card で足した幅。本機 Qwen3.8 では
  `gu_e_stride + down_e_stride` の合計 **1,086,208 B = 1.04 MiB**、`:3998-:4014` の `ly.need`）だけ買う。
  最大でも **16.7 MiB** で、`do_verify` 側の台帳（`:1056-:1057` = `fold_cap 64 x seg_cap 4 x sizeof(Seg)`）は
  **数 KiB**。1 prompt chunk の行バッファ（`l2_pf.cu alloc_rows()`、交渉できる分）は予約せず `TierRoom` が止める。
  予約した named 分 **0.296 GiB** ＋ 余白 **0.23 GiB** = **0.51 GiB** は、実測の後続確保 **0.469 GiB** を
  上回る（Gate S phase 12 の `reserved_gib >= 481 MiB` がこれを assert）。frame を予約へ足さなかったのは
  上限が 16.7 MiB で余白の 7 % であり、arena をその分だけ削る方が L2 カバーで高く付くため（推測ではなく
  `strata-tp.log` の arena 7.50 GiB とカバー 21.9%（`:41875`）を引いてある）。

##### M3c: 領収書の 1 行が「ラベル 1 枠分」左の数字を印字していた（`grow_state_8010/strata-tp.log:44767`）

M3b-2 の boot は契約どおりに完走したが、`l2_defer.hpp::line()` の 1 行が**数字とラベルを組違えて**印字していた。
実機が吐いた原文（`:44767`）と、同じ行の別枠が明かしていた実値:

| ラベル | 印字された値 | 実値（同じ行・Gate S phase 12 の同じ関数で確定） |
|---|---|---|
| `one prompt chunk` | 0.23 GiB | **0.16 GiB**（末尾の枠へ座っていた `gib_of(d.rows_b)`） |
| `runtime margin` | 9.11 GiB | **0.23 GiB** |
| `the arena and its slots take` | 9.76 GiB | **9.11 GiB**（`arena 6.88` + `slots 1116 MiB x2` = 9.06 の上、`:44769` と整合） |
| `of the X GiB envelope` | 1.50 GiB | **9.76 GiB**（`expert_budget_gib` の解。`:44714` の臂と同じ） |
| `X GiB is still free` | 0.16 GiB | **1.50 GiB**（`free_after_envelope` の解） |

仕組は単純で、M3b-2 が本文字列へ `+ one prompt chunk %.2f GiB` を差し込んだとき、引数 `gib_of(d.rows_b)` を
**引数リストの末尾（12 枠目）に残した**ままだったこと。snprintf は「ラベル」ではなく「場所」で数えるため、
8 枠目以降が丸ごと左へ 1 つ shifted。渡す値は 12 個すべて `double` で型も個数も正しかったので、
`-Wall -Wextra` の `-Wformat` はどの呼び出しでも何も言わず、Gate S の plain build は診断 0 行のまま通っていた。
運用者が「chunk は 0.16 GiB」と読むべき所を 0.23、「まだ空いている」を 0.16 と読む = **領収書が数値を嘘でなく
別名で渡していた**。

→ **`gib_of(d.rows_b)` を 8 枠目（`one prompt chunk` の真下）へ戻した**（`l2_defer.hpp:247-:263`、引数リストは `:256-:258`）。
防御線として Gate S phase 12 へ **ラベルの真下に来た数値を実値と突合する検査**（`printed_as()`、
`lifecycle_sim_test.cpp:97`）を常設し、あわせて「この印字が最も長くなる形（`FNX_PF_ROWS` 未指名 + overdrawn）でも
snprintf の固定バッファで文が切れ無いこと」を assert した。印字順は実機ログそのものに現れる契約なので、
この検査は `line()` の文言を将来変えたときにも同じ形で効く。

### 2.5 汎用 L2 ワークロード保護（`engine/src/split/src/l2_dyn_shape.hpp`）

- 分母をモデル実値へ: `ref_picks(ref_tokens, topk, nlayers) = ref_tokens x TOPK x NL`（**:106**、既定 `kRefTokens = 2048` **:88**）。
  `pairs_ask()`（**:135**）は `named_pairs x frac`（下限 1）。`l2_offload.cu:4061-4065` が実 picks（`since`）と組にして呼び、
  根拠を 1 行印字する（`shape_line()` **:157**）。
- **`classic` 非影響**（レビュー 3）: `shape_on()`（**:72**）の未設定既定は `fnx::zero_boot() ? 1 : 0`。
- 実運用での実発火（現行起動）: `57 of 256 pairs`短文 turn（`short-warm` 相当）では `57 of 256 pairs`（evidence 221,550 / 983,040 = 0.225 turn）が `:40989` で実発火し、
  現行稼働ではMixed turn で `162 / 109 / 201 / 148 / 174 of 256` と証拠比例に絞り、純長文では `251 pairs`（full ask）と
  **従来と同一**へ戻ります（`:42008` 以降）。

### 2.6 運用制御（`scripts/prod_8010_ctl.sh` / `out/run_strata_tp.sh`）

- `wait_health <limit_s> [watch_pid]`（**:258**）: 第 2 引数の PID が死んだら待たずに return 1 ＋ ログ末尾表示。
  （Step 1 実測で「11.5 s で dead なのに 900 s 待つ」を実測したバグの根治）
- `CLASSIC_STRIP`（**:199**〜）: `GROW_KNOBS` に加え `FNX_ZB_*` / `FNX_L2_PF_*` / `FNX_L2_RESERVE_GIB` /
  `FNX_L2_DYN_SHAPE*` / `FNX_DEC_*` / `STRATA_TP_MLOCK_MAX_GIB` / `STRATA_TP_MEM_SWAP_MAX` / `STRATA_TP_CPU_PCT` 等を網羅。
- fail-closed 配線: `autoword`（`auto` または整数）と `numauto`（`auto` または小数。`FNX_L2_RESERVE_GIB` は小数ノブなので
  `1.5` を 66 で弾かない。**:402-403**）。不正値は **rc=66**。
- `STRATA_TP_*` 優先継承: 短縮名が未設定なら運用者が渡した `STRATA_TP_*` を優先（`prefer_named` **:477** に実測根拠）。

## 3. ノブ一覧（`auto` 契約・すべて 1 変数で撤退）

| ノブ | `zeroboot-grow` 既定 | 意味 | 撤退 |
|---|---|---|---|
| `STRATA_TP_MLOCK_MAX_GIB` / `MLOCK_MAX_GIB` | `auto` | ページロック上限。Planner が `tok_embd + PLE` 実サイズ・cgroup 上限・MemAvailable から決める | 数値（`24` 等）。空文字でラッパ既定へ |
| `FNX_L3_CAP_MIB` | `auto` | コールドプール総量（MiB、1 カード単位へ換算）。`leftover` は 10.5 GiB 予約の後 | 数値（`6144` 等）/ `0` でプール無し |
| `FNX_L2_PF_MIN_ROWS` | `auto` | 短文バイパス閾値（`NEXP` / `TOPK` / 実測 `p_cold` から。本機で 102 rows） | `0` で gate off、数値で固定 |
| `FNX_ZB_PF_CUT_HOST` | 1（零ブート時） | カード側切断先を pinned host 席へ（Bug B 根治） | `0` |
| `FNX_ZB_FILL_SCRATCH` / `_MIB` | 1 / `auto` | `FillArena` リング（`l3_pool` を起動時に汚さない） | `0` |
| `FNX_ZB_PF_SEED` | 1 | 両 tier の切断済み行をプールへ種蒔く（空き枠だけ） | `0` |
| `FNX_L3_DROP_PROMOTED` | 1 | 上位階層が持った行の枠を回収 | `0` |
| `FNX_L2_RESERVE_GIB` | `auto` | 5070 等の reserve（3 状態。未設定は `classic` の 2.0） | 数値（`0` も 0 のまま） |
| `FNX_L2_EXTERNAL_RESERVE_GIB` | 1.500 | 成長ループ等の外部床（`GROW_FREE_MIB_FLOOR` から 1 回換算） | 数値 |
| `FNX_L2_DEFER_CONTRACT` | 1（零ブート時） | tier 自らの後続確保（fold / 卓 / decode 窓 / probe / **1 prompt chunk**）を arena envelope から先に控除（§2.4.1・M3b-2 で chunk も予約内） | `0`（envelope = budget に即復帰） |
| `FNX_L2_DEFER_MARGIN_GIB` | `auto` | cublasLt / graph pool 等のランタイム余白（2% of card、0.20..0.75） | 数値（`0` で「名前の付いた分だけ」） |
| `FNX_L2_DYN_SHAPE` / `_REF_TOKENS` | 1 / 2048 | 動的入替 pairs を turn 証拠で絞る（`classic` 既定 0） | `0` |
| `FNX_L2_BANK_CLEAN_FIRST` | 1（零ブート時） | bank `demote` の値付け順。開ファイル（clean）レーンを先に値付け、再構成可能な未改変行を `blk_bytes == 0` で落とす（§9.1） | `0`（park 先行＝従来）/ `FNX_L2_DEMOTE_ALLOW_FILE=0` で両レーン閉鎖 |
| `FNX_L2_SEAT_FILL` | 1（零ブート時） | `promote(mode="empty")` や arena tail が残す「誰のもでもない席」の自動充填（§9.3） | `0` |
| `FNX_L2_BANK_SEAT_FILL_ROWS` / `_MIB` | 8 / 256 | 1 回の充填の上限（rows / MiB。64 / 2048 まで） | `0` |
| `STRATA_TP_CPU_PCT` / `STRATA_TP_MEM_SWAP_MAX` | `auto` / `auto` | CPU 割合（32 論理 2 枚で 75%）/ swap 上限（56 GiB 枠で 28 GiB） | 数値 |

## 4. 検証基盤（GPU 起動なしで確定まで行く）

| ゲート | 中味 | 実行 |
|---|---|---|
| **Gate S-v2** | `engine/src/split/tools/lifecycle_sim_test.cpp` の **15 phase**（起動計画→実プール容量 / 未充填ウォーム / `FillArena` リング / 長文 / 短文 108・400 行切断 / `classic` 退行 / G1 切断量 / G2 空プール→種蒔き→Decode 50 窓 / G2 高競合 TSan / **G2-long（tier 側の 6,144 rows 種蒔き）** / G3 4 環境校正 / G4 8・12・16・24 GiB reserve ＋ **M3b の 2 段契約**（5070 実測 481 MiB を予約で覆う）＋ **M3b-2 の `hc read` 起動再現**（chunk 0.163 GiB 予約内・床の上 0.230 GiB・doomed ask 0）/ G4 実 picks スケール + **Phase O1 の 2 phase**（§9.1 のレーン順序と契約内バンク、§9.3 の `clean drop` → `promote(mode="empty")` → 無主席の収束と lease 拒否）を plain + **ASan&UBSan x3** + **TSan x3** | `bash logs/tmp/s8z_gen_m3c_gates.sh`（M3c の runner。M3b-2 は `logs/tmp/s8z_gen_m3_resfix2_gates.sh`、M3 確定は `logs/tmp/s8z_gen_m3_final_gates.sh`、**Phase O1 は `logs/tmp/s8z_o1_gates.sh`**） |
| **3 層直結契約** | `prod_8010_ctl.sh --dry-run` の PLAN → **実体 `out/run_strata_tp.sh`** の `auto` 解決 → `lifecycle_sim_test --check-env`（C++ 実パーサ）を 1 気通貫で 6 ケース | `CUDA_VISIBLE_DEVICES="" python -m unittest tools.test_three_layer_contract` |
| **Gate A** | C++ 単体 56 件（唯一の赤は既知の GPU 必須 `card_check_test`）・ASan 17 unit x3・TSan 4 unit x3・ビルド診断 0 | 上記 runner の Gate A 部 |
| **Gate B（本則）** | stage 増分ビルド（`nice -n 19 ninja -j 2 -C build_sm75 strata-split-2`）後、**リンク後**バイナリの resource 表 7,533 行 = baseline `logs/tmp/s3i_res.txt` と**差分 0 行**・シンボル 3,542 不変・SASS md5 差分 0 行 | `bash logs/tmp/s8z_gen_m3c_build.sh` → `bash logs/tmp/s8z_gen_m3c_gateB.sh`（M3c の runner。ビルド中の 8010 を止めないよう nice / j 2 固定）。Phase O1 は `bash logs/tmp/s8z_o1_build.sh` → `bash logs/tmp/s8z_o1_gateB.sh` |

最新の通過記録（M3c・本コミット）: `logs/tmp/s8z_gen_m3c_gateS.txt`（`GATE_S=PASS`・13 / 13 phase・ASan&UBSan x3 = 0 行・
TSan x3 = 0 行・3 層契約 6 / 6。phase 12 の `hc-read replay` 6 行は実機値と一致したうえで、**2 段契約の領収書をラベルごとに
実値へ突合**して `one prompt chunk 0.16 GiB, runtime margin 0.23 GiB ... take 9.09 of the 9.76 GiB envelope and
1.50 GiB is still free`（§2.4.1 M3c）を通過条件にしている）、
`logs/tmp/s8z_gen_m3c_gateA.txt`（C++ 56 件 55 pass・唯一の赤は GPU 必須の `card_check_test`・`build_diag_total=0`・
ASan 15 unit x3 clean・TSan 3 unit x3 clean。docs 書き換え後に素体（sanitizer なし）だけを実体ツリーで再走査した結果が
`logs/tmp/s8z_gen_m3c_gateA_plain.txt`（`tests=57 pass=56 fail=1`・`build_diag_total=0`・赤は `card_check_test` のみ。
57 行は `engine/src/split/CMakeLists.txt` の `foreach(_tt ...)` が `generalized_m1_test` を 2 度並べる重複行を含んだ数で、
重複を除いた単体数は 56 件のまま。この重複は M3c より前からのもので、本ターンでは直していない）、
`logs/tmp/s8z_gen_m3c_build.log`（`BUILD_RC=0`・4 本だけを増分ビルド・warning / error 0 行）と
`logs/tmp/s8z_gen_m3c_gateB.txt`（`GATE_B=PASS`・resource 表 7,533 行 0 差分・シンボル 3,542 不変・追加 0・
SASS md5 `c900ea9d9ceede5adeee41a814250396`（14,410,335 行）差分 0 行・stage `6634cdbfaf9d03e5b5640f87492835a8`・
出荷 `443db65350dbde071a851c9350f419be` 不変）、`logs/tmp/s8z_gen_m3c_py.txt`（Python 12 群 357 / 357 pass）、
および markdown を最後に書き直した**あと**の整合再確認 `logs/tmp/s8z_gen_m3c_docs_recheck.txt`（docs が読まれる 4 群
`test_check_links` / `test_settings_register` / `test_capability_table` / `test_bench_results_index` ＋ 3 層契約 ＋
`serve.test_l2_fold_hot_reload` の 6 / 6 OK）。
その一歩前（M3b-2）の記録は `logs/tmp/s8z_gen_m3_resfix2_gateS.txt` / `_gateA.txt` / `_gateA_plain.txt` / `_build.log` /
`_gateB.txt`（stage `c4aece7d229db2be221e95c400b3b883`）/ `_py.txt`、さらに前（M3 確定時点）は
`logs/tmp/s8z_gen_m3_final_gateS.txt` / `logs/tmp/s8z_gen_m3_gateB.txt`（stage `aef6d554f6533a42a8b5a048ae6236f4`）/
`logs/tmp/s8z_gen_m3_final_py.txt`。

## 5. 実機 A/B 実測（同一条件・計装 ON）

条件: 2080 Ti 22 GB x2 を 180 W 固定・OCuLink PCIe Gen3 x4・5070 を L2 tier・`FNX_PF_TIMING=1 FNX_LOAD_TRACE=1`・
`FNX_PF_PASS=6`・同一 3 ターン（`long-A-cold` 17,445 tok / 240 生成、`short-warm` 70 tok / 320 生成、
`long-B-warm` 22,389 tok / 400 生成）。出典は `logs/tmp/s8z_gen_m1m2_live_ab_v3.txt`（M2）と
`logs/tmp/s8z_gen_m3_live_ab.txt`（M3）、および本番 `grow_state_8010/strata-tp.log` の該当起動ブロック。

| 指標 | M2 完全 `auto`（arm `m1m2_full_auto`） | M3 完全 `auto`（arm `m3_full_auto`） | 根拠 |
|---|---|---|---|
| 3 ターン合計 elapsed | **77.75 s**（32.12 + 13.75 + 31.88） | **64.39 s**（28.23 + 11.06 + 25.10） | v3 `:65-67` / M3 `:69-71` |
| `long-A` prefill（read） | 24,248 ms | 23,374 ms | `strata-tp.log:35144` / `:40341` |
| `long-A` decode | 31.4 tok/s | **59.3 tok/s** | 同上 |
| `short-warm` prefill（read） | 4,803 ms | 4,890 ms | `:35910` / `:40984` |
| `short-warm` decode | 37.9 tok/s | **78.9 tok/s** | 同上 |
| `long-B-warm` prefill（read） | 24,504 ms | **19,777 ms** | `:36874` / `:41874` |
| `long-B-warm` decode | 66.8 tok/s | **77.3 tok/s** | 同上 |
| `workingset_refault_file`（当該 cgroup） | 20,003,035 | **8,865,213** | v3 `:90` / M3 `:94` |
| 5070 arena | 5.88 GiB（reserve 2.00） | **6.50 GiB**（reserve 1.50） | `strata-tp.log:36959` / `:39561` |
| L3 プールの「既に在った」率 | 24,678 / 223,304 = **11.1%** | 72,164 / 218,248 = **33.1%** | `:36878` / `:41878` |
| `refused since boot` | 71,066 | **45,906** | 同上 |
| `answered zero` | 0（M2-bugfix 以降） | **0** | 39,494〜41,886 行に 0 件 |
| 5070 の arena カバー（picks 基準） | 14.7% 帯 | **21.9%**（`:41875`） | `:41875` |

明示値臂（M2 `m1m2_24_6144`: `MLOCK=24` / `L3_CAP_MIB=6144` / `CPU_PCT=75`）は 3 ターン 69.90 s（v3 `:218-220`）で、
`long-A` 34.1 / `short-warm` 52.6 / `long-B-warm` 65.3 tok/s。**`lock 24` は Prefill を削るが Decode を損なう**（表の臂で逆転が実測済み）。

## 6. 本番 `zeroboot-grow` の稼働観測（2027-01-01）

- `prod_8010_ctl.sh status`: 保存ルート `zeroboot-grow` / `health=200` / grow bin `aef6d554f6533a42a8b5a048ae6236f4` /
  `L2FOLD armed=1 noted=6 arena_seats=3 fired=1472 dec_fired=26300` / `L8TAP armed=1 cap=2048` /
  `state.json active_generation=5 promotes=5 streak_errors=0 halted=`。
- 実プロセス（engine pid 12838）: `VmLck 28,784,740 kB`（= 27.45 GiB・PLE + `tok_embd` を 100% ロック）、
  `VmRSS 55,052,408 kB`、`RssShmem 15,101,868 kB`、`VmSwap 10,709,328 kB`、Threads 40。
- cgroup（`memory.max` **60,129,542,144 = 56.0 GiB**）: `memory.current 60,032,212,992`（55.91 GiB・枠の 99.8%）、
  `memory.swap.max 30,064,771,072 = 28.0 GiB`（`auto` の解）、`cpu.max 2400000 100000`（= 24 CPU = 75%）、
  `workingset_refault_file 12,617,801`、`pgscan_direct 86,564,989`、`pgmajfault 492,177`。
- 起動 1 行（`:41887`）: `fnx: plan: cap 56.0 GiB hard 56.0 self 36.0 others 3.0 room 53.0 | tables 27.45 lock 27.45 (named) |
  l3 12.8 total = 6.39/card (auto) grew-with-room anon 2.2 | need 42.5 left 10.5 -> ok`。
- 実戦 Codex turn（`grow_8010.log` 末尾）: 82.8 / 83.4 / 86.3 / **87.0 tok/s**。エンジン側 `slot 0` 実測は
  prompt cache を 142,603 / 142,681 行 reuse して **86〜100 tok/s**（`:42127`〜`:42148`）。
- 異常: `answered zero` **0**、`SIGSEGV` / `abort` / `watchdog` **0**（grow ログ 42,181 行全体、観測 2027-01-01 10:0x）。
  唯一の `out of memory` は 3,710 行（Step 8a 時代のアーム）で、以後再発なし。
- **同一箱の再取得（2027-01-01 10:13、このドキュメント作業と全テスト実行を 8010 が処理した後の読み取り専用監査）**:
  `health=200` 維持、engine pid 12838 の `VmLck 27.45 GiB` / `VmRSS 51.46 GiB` / `VmSwap 8.69 GiB`、
  `memory.current` は 56.0 GiB 枠の **99.999%**、`memory.events` は `oom 0 / oom_kill 0`（`max` の計数は上限到達時の回収スロットル）、
  5070 free **1,174 MiB**（§7-3 の床問題が生きている）。`l3_pool` は found **1,875,699 / 2,824,924 = 66.4%**（`:42506`、
  `19350 seeded`）まで伸び、M2 臂の 11.1%（`:36878`）→ M3 A/B 臂 33.1%（`:41878`）→ 実戦長期 **66.4%** の順で温まっている。
  実戦 turn は `grow_8010.log` 末尾で **88.9〜108.4 tok/s**、エンジン `slot 0` は 209,688 / 213,888 / 216,672 token の prompt を
  20 万超のまま reuse して 81.6 / 88.1 / 97.0 tok/s（`:42411` / `:42434` / `:42458`）。全文監査は `logs/tmp/s8z_gen_m3_systest_report.md`。
- **M3b 追加**: 同じ監査で確定した「5070 空き 1,174 MiB」は §2.4.1 の 2 段契約で根治した。
- **M3b-2 追加（実機・2027-01-01 15:0x）**: M3b stage `4146e11e` で `zeroboot-grow` を起こした運用は
  `l2: reserve: settled: ... 1.66 GiB ... -- kept`（`:44736`）の 4 行後、`warm: prompt path (64 tokens)`（`:44741`）で
  **`sfnx: failed: prefill: hc read: out of memory`**（`:44745`）を吐いて起動失敗し、**8010 は `classic` へ自動フォールバックして
  稼働中**（`state.json` は `halted=` / `active_generation=5` のまま、grow 側は `state` を切り替えずに classic で再起動）。
  短発 gate は `:44742` で `p_cold=1.000` を「未充填ウォーム」と正しく見抜き発火せず、overflow stage も `:44743-:44744` で
  確保済み＝**落ちたのは L2/L3 の設計ではなく §2.4.1（M3b-2）の 1.〜3.**。この節の速度数値は引き続き M3 arm の実測で、
  M3b-2 の grow 実機 A/B は**未実施**（§7-3）。
- **M3c 追加（実機・2027-01-01 18:0x、読み取り専用監査）**: M3b-2 stage `c4aece7d229db2be221e95c400b3b883` の
  `zeroboot-grow` が**完走して稼働中**であることを確認した（`strata-tp.log` の起動ブロック `:44750`〜末尾）。
  `l2: reserve: 1.50 GiB ... kept`（`:44766`）→ `two-tier contract`（`:44767`・印字順の欠陥は §2.4.1 M3c）→
  `arena 6.88 GiB ... slots 1116 MiB x2`（`:44769`）→ **`reserve: settled: ... 1.77 GiB of 11.5 is free and
  1.50 GiB was promised ... -- kept`（`:44789`）** → `warm: prompt path (64 tokens)`（`:44794`）→
  `warm: prompt path done`（`:44809`）。`hc read` の out of memory は再発していない。
  * `nvidia-smi`（2027-01-01 18:1x 実測）: 5070 free **1,778 MiB** / total 12,227 MiB = 床 1,536 MiB の上 **242 MiB**。
    `settled` が約束した 1.50 GiB は領収書の時点でも `nvidia-smi` の時点でも割れていない。
  * `l2: dyn: counts`: **3,476 experts resident**（`:45073` 以降）、arena が保持 picks 13.0〜19.1%。
    短発 gate は充填後に `p_cold=0.875` で凍結発火（`:44827`）＝ §2.2 の動作。
  * 本番 Codex ターン（`grow_8010.log`）: 水和後の実測レンジは **68.5 tok/s**（`:27272`）〜 **89.4 tok/s**（`:27853`）、
    直近 40 ターンの done 行は **81.9〜111.2 tok/s**。
  * 異常: 当該ブロックの `answered zero` **0 件**・`sfnx: failed` / `SIGSEGV` / `abort` / `watchdog` / `out of memory`
    **0 件**（45,330 行まで監査）。`grow_loop.log` の「床が割っている」中止（`holds 1174 MiB free and the floor is 1536`）は
    `:2768` を最後に **0 件**で、以降の `skipped` は「サーバが要求を処理中」のみ（＝蒸留が床で止まる状態は解消、§7-3）。

## 7. No-Go・既知のトレードオフ・未実測（推測で埋めない）

1. **短文の routing 限定切断は No-Go（M3 で作らない）**。層 `l+1` の top-k はデバイス側にしか出ない
   （`p.topi` 書込先 `prefill.cu:2641`）のに `stage_in(l+1)` は層 `l` の計算完了前に走る（`prefill.cu:2481`）ため、
   CPU が選んでから切るには**層毎の同期**が要る。利得上限は coupon 計算で cut+prewarm の 25.6%（**856 ms 試算・未実測**）で、
   短文 4.80 s が最良で 3.95 s になる程度。同期の臨界経路化がそれを飲み込む。将来枠（層毎同期を測った prototype）。
2. **`.bank128`（`FNX_L4_PF_BANK`）は No-Go 継続**。NVMe に 48.8 GiB の銀行を切る生成コスト・メンテに対して
   `slot fills`（温 1.2 s）の実短縮が実証できない。
3. **5070 の空きが成長ループの床を割っていた（M3b / M3b-2 で根治、実機で確認完了）**。`nvidia-smi` は 5070 free
   **1,174 MiB**（total 12,227 MiB）と答え、`grow_loop.log` は
   `skipped: GPU-... holds 1174 MiB free and the floor is 1536: the idle window is not big enough to distil in`
   を繰り返していた（**クラッシュではなく安全な中止**）。原因は §2.4.1 のとおり「予約が確保の瞬間しか見ていなかった」こと。
   `FNX_L2_DEFER_CONTRACT=1`（grow 既定）で arena と slot の envelope が後続確保を先に控除し、Gate S phase 12 が
   5070 実測値で **稼働後 1,536 MiB 以上** を数値実証した（M3b: 予約 0.51 GiB → **M3b-2: 予約 0.67 GiB・envelope 9.09 GiB**）。
   M3b の boot は §2.4.1（M3b-2）の 1.〜3. で**起動自体に失敗**（`strata-tp.log:44745`）し、M3b-2 stage
   `c4aece7d229db2be221e95c400b3b883` で完走した。**実機で確認できたのは**（§6 の M3c 項目、読み取り専用）:
   `settled 1.77 GiB ... -- kept`（`:44789`）、`nvidia-smi` の 5070 free **1,778 MiB >= 1,536 MiB**、
   `arena 6.88 GiB` / **3,476 experts resident**（`:44769` / `:45073`）、水和後 **68.5〜89.4 tok/s**、
   `answered zero` **0 件**、`grow_loop.log` の床中止 **0 件**（`:2768` が最後）。
   **残るは §2.4.1（M3c）の印字順 1 件**で、数値そのものは契約どおりだった。M3c 以降の grow 実機 A/B（速度の
   前後比較）は**本ターンでは未実施**（8010 を止められないため。起動手は `prod_8010_ctl.sh switch zeroboot-grow`）。
4. **`L3_CAP=auto` と `MLOCK` の最適点が turn に応じて逆**。§5 の臂で Prefill と Decode の勝者が入れ替わった。
   M3 の自動解答（`lock 27.45` / `l3 9.8〜12.8`）が実戦長文でどちらへ転ぶかは**本番長期観測が必要**。
5. **「Step 1 = 80.25 s」は本リポジトリのログで再現できない**。Step 1 の三ターン合計は
   `t1_mem_cpu_p4` で **70.25 s**（`logs/tmp/s8z_tier1_bench.txt:37-39`）、`t1_mem_cpu_p6` で **64.47 s**（`:149-151`）。
   80.25 s という数値はどの arm 総和にも一致しないので、§5 の表には入れていない（**要確認**）。
6. `prod_8010_ctl.sh:30` の古い既定コメント（`L3_CAP_MIB` を「8192 MiB / 1 カード」と書いていた行）は M3b で
   実既定（`auto` = Planner の解、代入行 **:551**）へ更新した。

## 8. 版历史

| 版 | 日付 | 内容 |
|---|---|---|
| M1 `a25e56128` | 2026-12-31 | Planner 純関数・`FNX_L2_PF_MIN_ROWS`・`wait_health(watch_pid)`・`CLASSIC_STRIP` |
| M2 `271541b70` | 2027-01-01 | Planner 実接続・2 段 `plan_lock`・`FillArena`・ランチャー `auto`。Bug A（MiB/GiB）と Bug B（host stage SIGSEGV）を根治、Gate S を新設 |
| M3 `427880934` | 2027-01-01 | 柱 1 No-Go 判定・両 tier への `seed_if_room`・`kPlanCacheKeepGiB=10.5` と `plan_cpu_share()`・`l2_reserve.hpp` / `l2_dyn_shape.hpp`・TSan race 根治・Gate S-v2（13 phase + 3 層契約） |
| docs（本節） | 2027-01-01 | 確定仕様・実測・No-Go を本ファイルへ集約。README へ要約と参照を追加。稼働中の実戦システムテスト観測は `logs/tmp/s8z_gen_m3_systest_report.md` |
| M3b `16b5332d3` | 2027-01-01 | 5070 の `reserve` 2 段契約（`l2_defer.hpp` / `TierRoom` / `FNX_L2_DEFER_MARGIN_GIB`）、Gate S phase 12 拡張（481 MiB の実測内訳で `free >= 1,536 MiB` を数値実証）、`prod_8010_ctl.sh:30` の既定コメント是正、3 層契約 Case 1/3 へ 2 ノブ追加 |
| M3b-2（本節） | 2027-01-01 | 実機 grow 起動失敗（`prefill: hc read: out of memory`）の根治: `chunk_bytes()` を新設して **1 prompt chunk を予約内**へ（`l2_defer.hpp:162` / `demand()` **:205**）、`widen_room_bytes()`（**:185**）で slot 拡張を「新旧合計」で測定、tolerated ask 全面の last-error 流し（`l2_pf.cu` 11 箇所・`pf_hc_read()` 冒頭）、Gate S phase 12 へ `g4_the_boot_that_died_at_hc_read()` を常設。stage `c4aece7d229db2be221e95c400b3b883` |
| M3c（本節） | 2027-01-01 | `l2_defer.hpp::line()` の引数 1 枠シフト訂正（`gib_of(d.rows_b)` を `one prompt chunk` の真下・8 枠目へ）。Gate S phase 12 へ **ラベルの真下の数値を実値と突合する**回帰（`printed_as()`）と固定バッファ非切断の assert を常設。§2.4.1 / §6 / §7-3 を `c4aece7d` の実機確認（`settled 1.77 GiB`・5070 free 1,778 MiB・arena 6.88 GiB / 3,476 experts・68.5〜89.4 tok/s・`answered zero` 0 件）で完了状態へ更新。stage `4a37856c91c3dc789682304c18693ab1` |
| Phase O1（本節 §9） | 2027-01-01 | `zeroboot` × `FNX_L2_BANK_MIB=128` の `clean drop` を確立: `clean_lane_first()` / `lane_probe_order()` を `l2_bank_pick.hpp:473` / `:488` へ（`l2_banks.cu:1871-1872` が従う）、`reserve()` の丸めを `bank_logical_bytes()`（`:452`、**切り捨て**＝2 段契約の床を割らない）へ。`promote(mode="empty")` / arena tail / stale 記録が残す「誰のもでもない席」を `l2_banks.cu:2613 fill_seats()` が埋める（供給は `l3_pool::peek()` → `file_or_bank_into()` の順で二重読込 0、席は `plan_seat_fill()`）。接続 4 点 = `l2_offload.cu:4126`（turn 境界・swap より前）/ `:2228`（2Q）/ `:4888`（re-lay 末尾）/ `:5108`（idle refill）、trade ゲート `:2251`。ノブ 4 つ（`FNX_L2_BANK_CLEAN_FIRST` / `FNX_L2_SEAT_FILL` / `FNX_L2_BANK_SEAT_FILL_ROWS` / `_MIB`、既定は `fnx::zero_boot()`）を `CLASSIC_STRIP` へ。Gate S を 15 phase 化（§9.4）、`l2_bank_pick_test` へ exact offsets 回帰、3 層契約 Case 1/2/3 へ 2 キー。stage `6634cdbfaf9d03e5b5640f87492835a8`（Gate B 本則 0 行差分・シンボル 3,542 不変） |

## 9. Phase O1（オンライン蒸留 1 段目: `zeroboot` × `128 MiB bank` の `clean drop` と非 `park` 空席リフィル）

Stage 2（発火 → 128 MiB L2 バンク押出し → ネイティブ量子化ベイク → `promote(mode="empty")` → L1〜L3 自動スワップ）の
土台だけを作るフェーズ。L3 CoW オーバーレイ・`xmoe_rw` 接続・DeepSeek 読込（Phase O2 / O3）は本節の対象外。

### 9.1 clean レーンを先に値付ける（`FNX_L2_BANK_CLEAN_FIRST`）

- **事実**: `demote()` はこれまで **park レーンを先に**値付けていた（改造前の `l2_banks.cu:1862` の
  `for (int file_lane = 0; file_lane <= (allow_file_lane() ? 1 : 0); ...)`）。`FNX_ZERO_BOOT` は負荷時に大半の行を
  page-lock しないので、park 先行は「ほどなくファイルが答えるバイトの RAM 複製」を毎回買う意味になった
  （1 レーンの値付けは `l2_bank_pick.hpp:204-232 row_answer()` が決める）。
- **実装**: 順序そのものは純関数へ移した — `l2_bank_pick.hpp:473 clean_lane_first()`（既定 = `fnx::zero_boot()`、
  不正値は既定へ倒す）と `:488 lane_probe_order()`（ファイルレーン閉鎖時は 1 値付けのみ＝従来と同一）。
  `l2_banks.cu:1871-1872` がその順に反復するだけ。ゼロブートでは原本 GGUF / `expert_fill::fill_row` で再構成できる
  未改変行が `Lane.blk_bytes == 0`（malloc 0 回・Host RAM 増分 0）で落ち、`why` 文言に clean-first である旨が出る
  （`l2_banks.cu:2178` / `:2183`）。`park` フォールバック・`FNX_L2_DEMOTE_ALLOW_FILE`・RAM 床
  （`l2_banks.cu:1084` 周辺の `ram_floor_mib()`）は不変。
- **撤退**: `FNX_L2_BANK_CLEAN_FIRST=0`（park 先行＝従来順）。`FNX_L2_BANK_MIB=0`（出荷・本番既定）なら bank arena
  が無く `demote()` 自体が走らない。

### 9.2 128 MiB の丸めは 2 段契約の内側（床を割らない）

- `l2_banks.cu:1562` の丸めが `l2_bank_pick.hpp:452 bank_logical_bytes()` へ移動した。**切り捨て**なので、
  `l2_defer.hpp::envelope_after()`（§2.4.1）が外部床と後続確保の後へ残した額より 1 バイトも大きくはならない。
  全体 bank が arena 床（`:439 kMinArenaBytes` = 2 GiB）に満たない場合は 0 を返し、単一確保の従来動作へ戻る。
- Gate S phase 14 は 8 / 12 / 16 / 24 GiB と本機 5070 の実数（free 11.26 GiB・slots 1,116 MiB ×2・envelope 9.10 GiB）で
  「bank 后の空き ≥ plain の空き」かつ **稼働後 1,536 MiB 以上**を数値で実証する
  （実測 print: arena ask 7,090 MiB → banked 7,040 MiB / 55 banks、kept 1.50 GiB plain / **1.55 GiB banked**）。

### 9.3 `promote(mode="empty")` が残す「誰のもでもない席」を埋める

- **ギャップ**: `l2_banks.cu` の `refill_parked()`（改造前 :2460）は **park 行だけ**を戻す。clean drop →
  `promote(mode="empty")` で返った空席、`drop_stale()` で記録が死んだスパン、そして初回充填の cursor が_walk った
  後 tail には**主体が無かった**。点方針の trade は victim を要求するので、より冷たい行を追い出さない限り空席は
  開いたまま。`seats_free()`（`l2_banks.cu:682` / `publish_park()`）は park 由来だけを数えるため、fill の gate に
  使ってはいけない（tail は 0 と答える）。
- **実装**: `l2_banks.cu:2613 fill_seats()`。
  - 席の選定は純関数 — `l2_bank_pick.hpp:571 seat_census()`（`free_seats()` の edge 閉じ）と
    `:602 plan_seat_fill()`（heat 降順・最小有席優先・seated span と park 中スパンを除外・`heat == 0` は
    「not wanted」、rows と bytes 両方 cap）。
  - 供給は呼び出し側の `SeatSupply`（`l2_banks.hpp:184` 以降）。L3 プールは **`peek()` のみ**（page-locked 増分 0・
    `release(i, true)` で返す）で、無い行は `file_or_bank_into()`（`l2_banks.cu:995` 付近。refill と**同一の道**を
    共通化したものなので二重ファイル読込・二重切断は起きない。park 中の行は候補にすら入らない）。
  - arena は device-only access（`l2_banks.cu:173-192`）なので書込は全て `cudaMemcpy`（host memcpy は不正答）。
  - 鍵順は **BanksLease → table mutex** を厳守: 入口で `banks_lease_held()` を読み、自分の mutex は `try_lock`
    （demote / promote が横断中は待つのでなく.skip）。publish は `dec::relayout()` 1 回（空席はどの map にも
    載っていなかった＝table → map の順で安全）、relayout 失敗は着席した全 claim を巻き戻す。
  - 台帳は `Status.seat_fill_rows / seat_fill_mib`（`l2_banks.hpp:98` / `l2_banks.cu:1507`）で park 側の
    `free_mib / free_slots / rows_out` とは別建て（片は RAM 負債、片は arena の収束）。`FNX_L2_BANK_MIB=0` では
    両方 0 のまま＝既定稼働の status 行は 1 バイトも変わらない。
- **接続 4 点**（`l2_offload.cu`、共通の入口は `:339 fill_empty_seats()`）:
  1. **turn 境界（主力）**: re-lay の 1-for-1 swap より前（**:4121-4126**）。heat はこの look の picks から
     「第 1 階層が既に持つの行」を 0 へ引き算したもの（`first_tier_holds`）。上限は
     `min(FNX_L2_BANK_SEAT_FILL_ROWS, FNX_L2_DYN_N)`。空席が埋まれば同じ境界で通常の swap へ自然に移行する。
  2. **`2Q` 静止点**: parked refill の直後（**:2228**）。trade ゲート（**:2251 seats_wait**）は
     「cap を全部埋めた＝まだ席が残っている」ラウンドだけ swap を次ラウンドへ回し、cap 未満で止まれば即 trade 復帰。
     延長量は cap で縛られるので stall ではない。
  3. **re-lay 末尾**（**:4888**）: 早期停止した re-lay でも静止点には到達しているので、そこにある席を埋める。
  4. **idle refill**（**:5108**）: cursor は前進のみなので、後に残った穴（empty promote の返却・stale 記録）は
     このループのものではない。同じ安全予算で別に埋め、cursor と `c.moved`（＝カード自身の demote 書込先）は触らない。
- **撤退**: `FNX_L2_SEAT_FILL=0`（既定 = `fnx::zero_boot()`）、`FNX_L2_BANK_SEAT_FILL_ROWS`（既定 8・0..64）、
  `FNX_L2_BANK_SEAT_FILL_MIB`（既定 256・0..2048）。4 つとも `scripts/prod_8010_ctl.sh` の `GROW_KNOBS` へ載せた
  （= `CLASSIC_STRIP` で `env -u`。`FNX_L2_BANK_MIB` 自体は classic も読むので据え置き）。

### 9.4 検証と Phase O2 への申し送り

- **Gate S phase 14 / 15**（`lifecycle_sim_test.cpp:1837` / `:1969`）: レーン順序 4 種・既定と knob・
  `bank_logical_bytes` × 64/128/256 MiB と 2 GiB 床・4 GPU と 5070 実数の契約内バンク・
  `clean drop`（123 行・Host RAM 増分 0）→ `promote(mode="empty")` → park 123 席と無主席 369 席が
  **victim 0・重複 0・cap 内**で収束（`seats_free -> 0`・常駐 1,968 へ単調増加）・`lease > 0` では全拒否と
  `promote` 直後の即再開。plain / ASan&UBSan ×3 / TSan ×3 / 3 層契約 6 件で全 PASS。
- **`l2_bank_pick_test.cpp`**（本番ヘッダを直接呼ぶ）: 上記の純関数すべてに exact offsets 込みの回帰を追加。
- **3 層直結契約**（Case 1 / 2 / 3）: grow では C++ 側で `bank_clean_first=1 bank_seat_fill=1`、
  `switch classic` の strip 後では両方 `0`。4 ノブ名は strip list に追加済み。
- **申し送り（Phase O2）**:
  1. `fill_seats()` は turn 境界では **quiesce の前**に走る。埋める席はどの pick map からも参照されていない
     （`at[i] == -1`）ので書込は安全で、可視化は `relayout()` の「table → map」順に依存。L3 CoW オーバーレイ（O2）が
     同じ席を使うなら、この「未参照スパンへ書いてから publish」の順序を壊さないこと。
  2. 供給は現状 `l3_pool::peek()` とファイル / 断行 bank の 2 本だけ。CoW レイヤの `(layer, expert)` を混ぜるには
     `SeatSupply::acquire` に 1 段足す（`expert_fill.hpp:209` / `cpu_host_gu/dn` 透過は O2 の仕事）。
  3. lease 中の停止は `seat_fill_may_run()`（`l2_bank_pick.hpp:559`）と `fill_seats()` 内の
     `banks_lease_held()` の二重。`nat::may_write()`（`l2_naturalize.hpp:608`）の 4 条件のうち
     stream sync / graph inflight は未参照席では不要と判断して要求していない。**「既に常駐中の席の上書き」へ
     広げるなら** `Quiet` の 4 条件を要求すること。
