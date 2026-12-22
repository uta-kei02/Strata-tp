# Step 3 設計書: カード側 fold による OCuLink 実転送量（`travels`）削減

対象: `feat/step3-delta-fold`（基点 `main 88099fb46`）。
前提: Step 1（128 MiB 統一バンク・退避メタブック・帰化）と Step 2（差分エンコーダ・ホスト復号・
差分スワップ計画）は `main` へマージ済みで、本設計はその上にのみ載る（Step 1/2 の挙動は変えない）。
本ファイルの行番号は 3a 実装コミット時点の実測（`rg -n` で機械確認済み）をそのまま書く。

## 0. 確定方針（ユーザー回答 5 点）

### 0.1 数値の正典 — 方式 C は fp32 出力側加算

- 方式 C（出力側分離加算）は **fp32 の出力残差加算を正典**とする。重みを合成しないので
  量子化形式・GPU 世代・TP 分割数に依存せず、再量子化も 0 回である。
- Gate A は **CPU 参照 fp32 出力との数値一致**（ゼロ差分は bit-exact、非ゼロ差分は fp64 oracle に対し
  相対 RMSE と cos 類似度の閾値）で判定する。Gate C は `det_sanity` + `det_soft_cmp`（near-tie 許容）。
- **L1 永続席の正典は変えない**: Step 2b の「1 回だけ再量子化して着席」が L1 の席の作り方であり、
  3a の fold は **tier（5070）の Prefill stream slot だけ**に載る（0.5）。

### 0.2 Gate B 定義の改訂（人間確定 2 点）

- 基準は `logs/tmp/s2b3_res.txt`（7,516 行、`logs/tmp/s2b3_warn.txt` は 0 行）。
- 合格条件は **「既存全シンボル（特に `k_moe_mma` / `k_moe_gu` / `k_moe_down` / `k_l2_*`）の
  REG / STACK / SHARED / LOCAL 差分 0 行」＋「新規独立シンボル（`delta_apply` 系）の追加行と
  ELF 増分のみ」**。
- 従って Step 3 は **新規 TU に関係コードを置く**（`src/delta_apply.cu` / `src/delta_apply.hpp`）。
  既存 hot カーネルの `.cuh` へ 1 行も入れない。新規シンボルの REG/STACK/SHARED/LOCAL は
  別建てで台帳化し、Gate B レポートに全件明記する。

### 0.3 `BITPLANE_SLICE` の単位問題

3a では **非接触**。`.idx` に scale / unit を持たせる形式拡張（後方互換つき）として **3b′** で
根本修正するまで、`BITPLANE_SLICE` の行は fold 台帳で **`tag` 拒否**（`delta_fold.hpp:130-146` の
`Why::Tag`）とし、全行転送のままにする。

### 0.4 基底（basis）常駐ポリシー

- `l2_bank_class.hpp:50` に **`DeltaBaseRo = 8`**（`Count = 9`）を追加し、統一 128 MiB バンの
  追い出し管理へ組み込む。順序は `evict_rank`（`l2_bank_class.hpp:63-77`）で
  `Free(0) < 通過済み stream slot(ColdStream) < DELTA_BASE_RO(4) < L2_COLD(5) < L2_HOT(6)`。
  `is_foreign` は false（`:79`、外部 tenant の借用では追い出せない）、`through_gate` は 1
  （`:87`、「通過済み」の扱い自体が基底には逆向き）。
- 上限は **`rank <= 8`**（`delta_apply.hpp:45` の `DA_RANK_MAX`）。
- 新規ノブ（すべて既定 OFF・`delta_fold.hpp:43-95`、初回呼び出しでラッチ）:

| ノブ | 既定 | 意味と clamp |
| --- | --- | --- |
| `FNX_PF_DELTA_FOLD` | `0` | 総スイッチ。`on()` は値がちょうど `"1"` のときだけ true（`:43` `knob_says`） |
| `FNX_PF_DELTA_FOLD_RANK` | `8` | rank 上限。`rank_cap()`（`:53`）が 1..8 へ clamp、0 以下は 1 |
| `FNX_PF_DELTA_FOLD_MIB` | `128` | tier の予約総枠（MiB）。`mib_cap()`（`:79`）が 0..256 へ clamp、**store と basis で半分こ**（`l2_pf.cu:1023-1041`） |

### 0.5 射程と将来互換

- 配線は **tier（`l2_pf.cu`）の Prefill stream slot 限定**。Decode の永続席・L1 側の fold は 3c。
- `delta_apply` カーネルは **純 FMA（Tensor Core 非依存）かつステートレス**（`x` / `basis` /
  `coeffs` / `out` をすべて引数で受ける）とし、将来の
  `sm_70`（V100・INT8 MMA 非搭載）・UMA（L2 tier なし）・HIP（`gfx11`/`gfx12`）、
  および多人数・多セッション（基底 1 拷贝＋セッション別係数）へそのまま再利用できる ABI にする。

## 1. 方式 C の数理

### 1.1 たし算の中身

帯（band）= 既存 GEMM 1 本の出力。1 つのexpert・1 つのカードで:

```
out_base[p][r]  = SUM_c W_base[r][c] * x[p][c]          # 既存 moe_mma が既に書いた値
out[p][r]       = out_base[p][r] + SUM_c D[r][c] * x[p][c]
D[r][c]         = SUM_j coef_j * basis_j[ wide(r, c) ]  # j = 0..rank-1
```

- `basis_j` は **bank 単位で 1 組**（`LOWRANK_DELTA` の meta が rank × chans の f32）。
  並び順は Step 2b の `delta_decode.hpp:88 lowrank_compose_row` が読む並びと同一で、
  `delta_apply.hpp:152 da_delta_at` が同じ順（j 昇順・各項 1 回丸め）で畳む。
  「1 つのプログラムで切った差分が、別の場所で同じ意味になる」唯一の根拠がこれ。
- `coef_j == 0` の項は掛けない（`delta_apply.hpp:158`）。全係数が 0 の差分は
  **出力の 1 ビットも動かさない**（Gate A で bit-exact に検証）。

### 1.2 `wide(r, c)` — 2 つの band とチャネル写像

行（wide row）は `l2_naturalize.hpp` の並び（gate 行 → up 行 → down 行）そのもの。
`delta_fold.hpp:173 band_geom()` が `WideGeo` から 3 つの数値
（`low_base` / `up_base` / `row_stride_vals`）を組み、`delta_apply.hpp:107 da_wide()` が使う。

| band | rows_out | split_at | low_base | up_base | ncols（入力幅） |
| --- | --- | --- | --- | --- | --- |
| `gu`（gate\|up） | `2 * slice` | `slice` | `ff0 * gu_n_in` | `ffn * gu_n_in + low_base` | `gu_n_in` |
| `dn`（down） | `dn_n_out` | `rows_out`（up 分岐を取らない） | `2 * ffn * gu_n_in + ff0` | — | `slice` |

- up の開始位置は `l2_naturalize.hpp:479` の `up_at = gu_bytes / 2`、カードスライスの開始は
  同 `:478` の `gu_from = ff0 * gu_row_bytes` を、カーネルが掛け算できる数値に直しただけ。
- `band_geom` は **カードが行の中にある順に並んでいること**（`:153-166`）と
  **最大 index が行の終端を超えること**（`:201-208`）を検証する。ここが
  「別モデル向けに切った差分バン크」を読み飛ばしではなく拒否に変える場所。
- 網羅性はテストで機械確認: `cover()` が **全 band 要素を walk し、各 channel がちょうど 1 回**
  現れることを small（`ffn=64, n_in=64`, chans=12,288）と wide（`ffn=1024, n_in=1600`,
  **chans=4,915,200 = 実モデル実測値**）の両方で見る。2 回なら二重計上、0 回なら
  「その channel だけ基底の答えが残る」という静かな破損になる。

### 1.3 fp32 のたし算順が正典（lane ツリー）

- tile は `DA_TILE = 512`（`delta_apply.hpp:50`）、1 warp = 1 出力行、lane stride 32、
  1 lane あたり `DA_PER_LANE = 16` 個。
- 差分 `wv[u]` は **(tile, lane) 単位**で 1 回だけ計算し、token ループで使い回す
  （`delta_apply.hpp:169 da_wv_tile`）。差分は token に依存しないので、これは順序を変えない。
  `col0` は **lane 自身の値**（tile base + lane）でなければならない — tile 共通の base を
  使うと「ある行の差分を別行の activation に掛ける」。3a の実装直後、この 1 件で
  fp64 oracle との cos が **-0.27 → +0.05 前後**（= 無相関）に崩れ、`wv` を lane 単位へ
  直して回復した（`delta_apply.hpp:163-167` にコメントとして残す）。
- 32 lane の畳み込みは `shfl_xor(16,8,4,2,1)` と同一の対応・同一の「前の値」を使う
  （`delta_apply.hpp:199 da_fold_rows` が host 側の同じ畳み込み）。tile は昇順、
  lane 0 の値を `total` へ足す順もカーネルと同一。

### 1.4 帯の幅を越えた列を読まない

`delta_apply.hpp:180 da_lane_acc` は `c >= b.ncols` で **break** する。最後の tile
（幅が 512 の倍数でない帯）で Activation バッファの背後のバイトを読むと、**f16 行ではそこが
NaN になりうる**。差分 0 を NaN に掛けても 0 のままとは限らないので、
「そもそも読まない」が正解（0 倍で済ませる実装は host と device で一致しなくなる）。

### 1.5 NaN ガードは緩めない

- カーネルは `isfinite(acc)` のときだけ足し、そうでなければ **出力へ一切書かず**
  `bad[w] = 1` を立てる（`delta_apply.cu:71-76`）。
- `l2_pf.cu:1060 fold_readback()` が mark を読み、その行は `delta_fold.hpp:558 mark_unusable` で
  **以降すべて全行転送**になり、tier の基底行の台帳行も返す。
  「差分が壊れている」を「重みを丸めた結果」に化けさせないためで、ここを緩めると
  Step 2b の Gate C で通った NaN 着席が再発する。

## 2. `travels`（実転送量）モデル

### 2.1 何が減るか

fold した行は、**pass ごとに slot へ入れるコピーそのものが消える**:

- `l2_pf.cu:1618` — 充填 piece を組むループで `if (row_folds(s.fold_res, i)) continue;`。
  host pinned ミラー → tier slot の H2D がこの行分だけ発行されない。
- `l2_pf.cu:1589` — hep（expert ポインタ表）はこの行について arena でも slot でもなく
  **`s.fold_store + fat`**（tier が既に持っている基底）を指す。GEMM はいつもと同じ stride で
  そのアドレスを読むだけ。カード側の link 往復（基底を読む分）は従来と同じ。

削減量は 1 行あたり `gs + ds`（= slot 1 席の実体）で、母艦 layer 47 では **1.27 MiB/card**
（Phase 0 実測 `i_zb1/strata-tp.log:141-148`「512 rows = 650 MiB/card」）→ NCARD=2 で
**2.54 MiB / pass / 行**。

### 2.2 初回だけ払うもの

- **基底の H2D**（1 行 1 回）: `l2_pf.cu:1153-1196` が pinned ミラー（`cpu_host_gu` / `cpu_host_dn`）
  から `fold_store` へ載せ、`fold_at[row * NCARD + card]` に位置を控える。
  2 回目以降の pass は `fold_at >= 0` なのでコピー自体がない。
- **bank の basis の H2D**（1 bank 1 回）: `l2_pf.cu:1124-1143`。サイズは
  `rank * chans * 4 B` = **rank 1 項あたり 18.75 MiB**（chans=4,915,200）。
  `delta_fold.hpp:388 add_basis` は `(src, rank, chans)` で dup を寄せる so、
  同じ bank の 2 行目以降の basis コストは 0。

### 2.3 上限規律（tier を食い潰さない）

- `FNX_PF_DELTA_FOLD_MIB` は **予約総枠**。`fold_setup()`（`l2_pf.cu:1016-1054`）は
  その半分の store（基底用）と半分の basis（bank ベクトル用）を確保し、確保に失敗したら
  **折半しながら** retries し、それでも無ければ fold だけ off にして run はそのまま続ける。
- 既定 128 → store 64 MiB（layer 47 の基底 **約 25 行**）＋ basis 64 MiB（**rank <= 3**）。
  上限 256 → 約 50 行 / rank <= 6。枠を越えた行は理由付きで全行転送に残る
  （`Why::StoreOverCap` / `Why::BasisOverCap`、`l2_pf.cu:1179` / `:1129`）。
- **新規 pinned 0 個・新規 `cudaStreamCreate` 0 個・新規 `__global__` は `delta_apply.cu` の 1 個**。
  `cudaMalloc` は `fold_setup` の 4 個（store / basis / tabs / bad）だけで、
  `FNX_PF_DELTA_FOLD=0` では **1 回も呼ばれない**（`l2_pf.cu:805-814` の gate の内側）。
- 実行順序は既存の `s.sc → s.s5` を維持し、fold の launch は **GEMM と同じ `s.s5` lane** へ
  相乗りする（`l2_pf.cu:1989` / `:1992`）。新しい列を作らないので、CUDA Graph も壊れない。
- host 側で増えるのは **fold 台帳の 3.0 MiB だけ**（`Entry` 128 バイト × `NL*NEXP` = 24,576 行、
  `delta_fold.hpp:352` / `:464`）。通常の heap であり pinned でも mlock でもない（Gate C の
  `VmRSS` / `smaps_rollup` で確認できる）。`FNX_PF_DELTA_FOLD=0` では **この 3.0 MiB も確保しない**。

### 2.4 タグ別の成立

| tag | 3a | 理由 |
| --- | --- | --- |
| `LOWRANK_DELTA` | **成立** | 係数と basis で `D[r][c]` が復元できる。出力側加算そのもの |
| `ACTIVE_CHAN_DELTA` | 3b | 触れた列だけの疎寄与。`da_delta_at` の代替（列 index 表を張る）が必要 |
| `BITPLANE_SLICE` | 3b′（0.3） | 位面のスライス単位が `.idx` に無い。`Why::Tag` で拒否して全行転送 |

## 3. 実装 as-built

### 3.1 `src/delta_apply.hpp`（host / device 共通の算術）

`DA_*` 定数（`:45-53`）、`DeltaTab`（`:70`）、`DeltaBand`（`:87`）、
`da_wide`（`:107`）/ `da_h2f`（`:116`）/ `da_xval`（`:143`）/ `da_delta_at`（`:152`）/
`da_wv_tile`（`:169`）/ `da_lane_acc`（`:180`）/ `da_fold_rows`（`:199`）/
`da_row_token`（`:209`・fp32 参照）/ `da_row_token_f64`（`:233`・fp64 oracle）、
`delta_apply_launch` 宣言（`:248`）。`BigJob` は **前方宣言だけ**で
`kernels.hpp` を引っ張らない — 素の C++ テストが同じヘッダを include するための条件。

`da_h2f` は 16→32 bit を **IEEE の並びの組み替えとして**実装している（0・denormal・inf・NaN を含む
全 65,536 パターンで `frexp`/`ldexp` から独立に作った期待値と一致。`half_check()`）。
tier の activation 行は f16 なので、ここで 1 ビット違えば誰も気づけない重みになる。

### 3.2 `src/delta_apply.cu`（Step 3 の唯一のカーネル）

- `k_delta_apply`（`:45`）grid = `(njobs_cap, ceil(rows_out / DA_RPB))`、block = `DA_THREADS = 256`
  （8 warp = 8 出力行）。`ji >= *njobs` で即 return（上の GEMM と同じ guard）。
- tile 内で `wv` を hoist し、job の activation 行（`jb.y[i]`）ごとに 1 回の lane ツリー、
  lane 0 が `out[jb.out[i] * out_stride + row] += acc`。
  **アドレス規約は `moe_mma.cuh:521` の `out[jb.out[j] * w.nrows + row]` と同一**、
  activation は同 `:309` の `x[jb.y[j] * ldx + k]` と同一（`jb.y` / `jb.out` は行 index の int 配列、
  `kernels.hpp:33-38`）。
- `da_load_job`（`:31`）は自前に持つ。`moe_mma.cuh` の `load_bigjob()` は同じことをするが、それは
  Gate B が watch している header に住んでいる。helper が 1 行動くと、それを使う kernel も動く。
- `delta_apply_launch`（`:83`）は band / tabs / jobs / bad のいずれかを欠いていれば launch しない。

### 3.3 `src/delta_fold.hpp`（判断と台帳）

- ノブ（0.4）、`Why` と印字名（`:130` / `:146`）、band 幾何（`:173`）、
  **基底の名前 `DA_DIGEST_HEX`（`:105`）/ `digest_hex_ok()`（`:107`）**、
  **未確保台帳の読み口 `row_folds()`（`:120`）**、
  **基底の身分証明 `wide_crc`（`:268`）**、`Basis`（`:343`）/ `Entry`（`:352`）/
  台帳 `State`（`:374`）、`add_basis`（`:388`）/ `ensure_rows`（`:464`）/ `note_row`（`:476`）/
  `get_row`（`:554`）/ `forget_row`（`:564`）/ `mark_unusable`（`:577`）。
- 基底の身元は **CRC-64/XZ を 16 文字の小文字 hex** で書く。`bank128.hpp:592` が manifest へ
  出し、`bank128.hpp:830` が読み返して検証し、`delta_decode.hpp:173` が `base=` として復元する。
  `Entry::digest` の箱は evac 台帳と同じ 33 バイト（`l2_evac_book.hpp:293`）だが、
  **受理する桁数は 16** である（9.2）。
- `wide_crc()` は `l2_naturalize.hpp:445 gather_card()` を **内側に返した**もの:
  tier が実際に持っているカード別 seat（gu ミラーと dn ミラー）を、gather と同じ順
  （gate 行 → up 行 → out 行 1 行ずつ）で walk し、一時バッファ（1 行 2.6 MiB）を作らずに
  `bank128.hpp:147 crc64_xz`（seed 0、chain）で `base_crc` を再現する。
  padding のある stride は「walk できない」と拒否する（**部分検証の値を検証済みと呼ばない**）。
- `note_row()` の拒否は **台帳へ何も書かない**（`:479-514`, `:532-538`）。
  拒否された行が半端な entry を残すと、tier は係数の無い差分を畳もうとする。
  「この行は差分ではない」は「全行で運ぶ」と同じ答えなので、どちらでも動きは同じだが、
  外から見た台帳の意味が 1 つになる。
- reach 上限（`:545`）: `SUM_j |coef_j| * max|basis_j|` が `1e30` を越える行は拒否。
  float が加算を保持できるかの境界であり、テストは 1e32（拒否）と 1e29（受理）の両側を踏む。
- **台帳を誰が確保するか（`ensure_rows(nl, nexp)`、`:464`）**: 行番号は `layer * NEXP + expert`
  のフラットな座標なので、台帳はモデルのかたち（`NL * NEXP`）だけが分かっていれば確保できる。
  呼び手は 3 箇所、どれも `on()`（非常駐台帳では `src_on()`）の内側だけ:
  1. 起動直後の差分台帳読み込み（`engine.cu:1930`、`Engine::fold_source_note()`（`:2115`）経由）—
     warm prompt より前に書く手（10.10）。
  2. 帰化の静止境界（`engine.cu:2684`）— **最初の行を書く手**が書く前に確保する。起動は
     「席を埋める → 静止境界で帰化 → その後に最初の prefill」の順なので、`fold_setup()` を
     待っていたでは遅い（9.4）。
  3. `fold_setup()`（`l2_pf.cu:1053`）— デバイス側の同形テーブル（`fold_tabs` / `fold_res`）と
     同じ末尾で host 台帳を確保し、`fold_plan()` が読む台帳を空のままにしない。
  同じ `n` での再確保は no-op（`reset_rows`（`:438`）が size 一致で何もしない）なので 3 手は互いの
  記入を消さない。`on()` でないときは **1 バイトも確保しない**。`note_row()` 側は範囲外行を
  **伸ばして受理せず**拒否する（呼び手がモデルを誤って説明した事実を隠さない）。

### 3.4 `src/l2_pf.cu` の配線

| 場所 | 行 | やること |
| --- | --- | --- |
| 台帳フィールド | `:129-145` | `fold_on` / `fold_store` / `fold_basis` / `fold_tabs` / `fold_bad` / `fold_at` / `fold_res` / `fold_hgen` / `fold_ln` / `fold_band` / カウンタ / `fold_why[16]` |
| setup | `:802-814` | ep テーブルの直後。`on()` でないは何もしない。SWAP OFF・確保失敗は理由を 1 行出して fold だけ off |
| `fold_setup` | `:1016-1054` | store/basis/tabs/bad を確保（2.3 の折半リトライ）。`fold_at` / `fold_res` に行ぶんの箱を割り当てる唯一の場所（`:1044-1045`）で、host 台帳 `deltafold::ensure_rows(NL, NEXP)` も同じ末尾（`:1053`） |
| pass 頭 | `:1499-1506` | `fold_readback()` → `fold_plan()`（層境界・既存の判断地点で 1 回） |
| `fold_plan` | `:1079-1254` | 台帳照会 → 幅照合 → basis 載せ → `wide_crc` → digest 一致 → store 枠 → hep 用の位置決定 → `DeltaTab` 記入。理由を全部 count |
| hep | `:1586-1591` | fold 行は `fold_store + fat`（`pre` を足さない）を指す。`fat` は `row_folds()` で聞く（9.1） |
| 充填 | `:1618` | fold 行は piece を作らない（= slot へコピーしない）。ここも `row_folds()` |
| step | `:1989` / `:1992` | `moe_gate_up_mma` 直後（`s.gu` へ）と `moe_down_mma` 直後（`s.part` へ）。同じ `s.s5` |
| band 生成 | `:1001-1012` | pass の計画時に (layer, card) ごとへ解決。step では計算しない |
| 解放 | `:368-381` | `free_all` で 4 種解放・`fold_at = -1` / `fold_hgen = 0` / `fold_res = 0` |
| 印字 | `:1677-1706` | 既存 pass 行の **後に** `fnx: l2pf: fold: ...` を 1 行（OFF は 1 バイトも変えない） |

`fold_apply()`（`:1258`）は band の `ncols` と実際の GEMM 入力幅
（`L.gu_e.n_in` / `L.down_e.n_in`）が食い違ったら黙って何もしない（`:1260`）。
基底だけの答え = 従来と同じ答えなので、安全側の停止である。

### 3.5 `src/engine.cu`（帰化の静止境界で差分を登録）

- `:18` `#include "delta_fold.hpp"`、`:1791` `NatState::fold_said`。
- `:2684` — 登録の前に `deltafold::ensure_rows(NL, NEXP)`。**最初の行を書く手が確保する**
  契約の実側で、これを欠くと起動時の帰化が空台帳へ当たって差分行が全行配送に戻る（9.4）。
- `:2680-2723` — `pf_delta_swap()` の下で帰化した行のうち `nr.is_delta && on()` のものだけを、
  `LOWRANK_DELTA` に限定して登録: bank meta から `add_basis`、
  payload から係数を読んで `note_row(row, rank, chans, ffn, basis, coef, base_hex, base_row,
  row_bytes, base_crc, gen)`。拒否は `fold_said < 8` の間だけ 1 行出す。
- `:3050` — 帰化取消（undo）では `forget_row(expert, gen)` を先に呼ぶ。
  世代が新しい行は消さない（`l2_evac_book.hpp` と同じ規律）。
- 基底の実体（`base_crc = wide 行の crc64_xz(seed 0)`）は 2c の台帳が既に知っている値で、
  fold の `wide_crc` は **その値が tier の手元で今も成立しているか**を確かめる第二の照合。

### 3.6 `CMakeLists.txt`

`:101` の `_sp_engine` へ `${_sp}/src/delta_apply.cu`、`:116` の HIP ソース属性、
`:239` のテスト foreach へ `delta_fold_parity_test`。

## 4. 既定 OFF の契約と非侵襲の保ち方

- `FNX_PF_DELTA_FOLD=0`（既定）:
  - `deltafold::on()` false → setup を呼ばない → `cudaMalloc` 0 個、pinned 0 個、launch 0 回。
  - `plan()` の fold 節は `if (s.fold_on)` の内側（`:1499-1506`）なので、
    `fold_readback` / `fold_plan` は呼ばれず、デバイス操作（readback の D2H）も 0 回。
  - 印字は既存 pass 行のみ。fold 行は 1 行も出ない。
  - `engine.cu` の登録も `on()` を条件にするので、差分台帳にも書かない。host 台帳の確保
    （`ensure_rows`、`delta_fold.hpp:464`）も `on()` の内側なので、OFF の process では
    **台帳の箱すら空**のまま（Gate A item 10）。
  - カーネルは新規 TU の新規シンボルだけ。既存 hot カーネルの REG/STACK/SHARED/LOCAL は
    **差分 0 行**（0.2 の Gate B）。
  - fold の行表 `fold_res` を割り当てるのは `fold_setup()`（`l2_pf.cu:1044-1045`）だけなので、
    OFF の process では **箱そのものが空** である。計画の 2 箇所（hep `:1586`・充填 `:1618`）
    は vector を直接読まず `row_folds()`（`delta_fold.hpp:120`）で読み、空は「全行で運ぶ」と
    答える。実測 1 巡目ではここが空 vector の境界越えで、OFF の 6 Run すべてが warm prompt の
    1 発目に SIGSEGV した（9.1）。
- スペルは「ちょうど `1`」だけ ON。`""` / `0` / `11` / `yes` / `true` / 未設定は OFF
  （`delta_fold.hpp:43`）。ラッチは初回読み取りで、run の途中で触っても変わらない。
  どちらも **プロセス生涯**の性質なので、テストはつづりごとに子プロセスを割って検証する
  （`tools/delta_fold_parity_test.cpp` の `knob_check()`、`l2_naturalize_test.cpp:1082` と同じ形）。
- `FNX_PF_DELTA_FOLD=1` かつ `FNX_PF_DELTA_SWAP=0` は fold **off**（`l2_pf.cu:805-814`）。
  差分を書き残した台帳が無い tier には、基底の身分を証明する手段が無いから。

## 5. `prompt_ms +1.77 s` の切り分け（`run/20261221-212651`）

一次ソース（`logs/tmp/gatec_step1/run/20261221-212651/det_*.json`）から確定した事実:

| ファイル | `prompt_n` | `cache_n` | `prompt_ms` | `prompt_per_token_ms` |
| --- | --- | --- | --- | --- |
| `det_s2coff.json`（swap OFF・1 発目） | 67 | 0 | 2939.1 | 43.87 |
| `det_s2con.json`（swap ON・1 発目） | 67 | 0 | **2857.3** | 42.65 |
| `det_s2conb.json`（swap ON・2 発目） | **5** | **62** | 4708.5 | 941.7 |

- **ON の 1 発目は OFF の 1 発目より 81.8 ms 速い**。`plan_swap()` 側に過剰コストは無い
  （変更は `FNX_PF_DELTA_SWAP` の gate の内側のみ）。
- 差のように見えた 4708.5 ms は **別物**: 2 発目は 67 token 中 62 がキャッシュ済みで、
  測っているのは **5 token の末尾パス**（実測 941.7 ms/token）。
  末尾トークンは計算量がほぼ無く、ストリーム充填と link 往復だけが乗る区間なので、
  1 発目のフル prompt とは分母が違う。
- ランナーはその 2 つを突き合わせていた:
  OFF 基準を 1 発目から取る `logs/tmp/gatec_step1/run_gatec_step1.sh:1422` に対し、
  比較を 2 発目で行うのが `:1495-1497`。OFF 側の 2 発目（`det_s2coffb`）はこの run に
  **存在しない**（`ls det_*` で確認）。
- 对策は **コード変更なし**、`--step3a` では **OFF / ON を同一系列（両方 1 発目、両方 2 発目）**
  で採ること。キャッシュ条件まで揃えるため、同一リクエストを 2 回投げて 1 発目・2 発目を
  両方記録し、同じ位相比较を出す。

## 6. 検証ゲート

### Gate A（CPU 机上・`CUDA_VISIBLE_DEVICES=""`）

`tools/delta_fold_parity_test.cpp`（新規・CMake 登録済み）が 204 checks を数える。対象:

1. ノブ（既定 OFF・clamp・スペル・ラッチ）を子プロセス 10 通りで。
2. **band のチャネル写像**が行を重複も漏れなく 1 回だけ覆う（small / wide の 4,915,200 channel）。
   gate 末尾・up 先頭・up 末尾・down 先頭はカード相対の値で検証し、
   「card 0 の最後の gate channel の次に card 1 の最初の gate channel が来る」continuity も見る。
3. **`wide_crc` が `gather_card` と同じ値を返す**（実 row の CRC と一致）＋
   最後のカードの dn 末尾 1 バイトを変えると値が変わる＋ padding のある seat は拒否。
4. `da_h2f` が全 65,536 パターンで IEEE と一致（NaN 2,046 パターンを含む）。
5. **たし算**: ゼロ差分が 1 ビットも動かさないこと、fp32 参照が fp64 oracle と
   相対 RMSE < 1e-4 / cos > 0.99999、2 回聞いて同じ float（決定性）、
   f16 行が同じ値を返す — を band 2 種 × card 2 枚 × rank 1/4/8 と wide shape で。
6. **台帳**: rank 9 拒否・別幅 basis 拒否・基底 unnamed 拒否・
   係数 NaN 拒否・reach 超過拒否（1e32）と受理（1e29）、いずれも**台帳を残さない**。
   digest は **CRC-64/XZ の 16 hex を受理**し、15 文字・17 文字・32 文字・空・`nullptr`・
   非 hex・大文字を拒否する（9.2。実 bank の `5a43dd85f6b147f4` を正例に使う）。
7. **mark と取消**: `mark_unusable` で Why を覚えて全行へ戻す、
   `forget_row`（`delta_fold.hpp:545`）は世代が古ければ消さない（`l2_evac_book.hpp:635` の `clear_delta` と同じ規律）。
8. **`DELTA_BASE_RO`**: 辞書・境界・追い出し順序・`is_foreign` false・`through_gate`・
   名前の往復・crossing bank の class 決定。
9. **既定 OFF の計画読み口**: `row_folds()`（`delta_fold.hpp:120`）が **未確保の表では 0
   （= 全行で運ぶ）**、確保済みの表では行ごとに答え、末尾越えでも落ちない。ノブ子プロセス
   側（`knob_child()`）でも OFF で同じ答えを要求する（9.1 の SIGSEGV の回帰）。
10. **台帳を誰がいつ確保するか**（`boot_order_check()`）: 未確保（`rows()==0`）で
    `note_row(24564)` を当てると **「outside a ledger of 0 rows」で拒否**（9.4 の実ログと同じ答えを
    まず再現する）。`ensure_rows(48, 512)` の後は **layer 47 / expert 500 と 503（24564・24567）が
    実登録**され、digest・base row・base_crc まで往復する。末尾 24,575 は受理、24,576 と -1 は
    「ledger of 24576 rows」で拒否。同じ `n` の再確保も `ensure_rows(0, …)` / `(-1, -1)` も
    **記入を消さない**。未記入の行は「差分なし」。ノブ子プロセス側では **OFF のとき
    `ensure_rows(48, 512)` でも `rows()==0`**（確保 0）を要求する。

基準: **全 41 テスト中 40 pass（GPU 要りの `card_check_test` のみ既知 fail）、
`build_diag_total = 0`**、Python 9スイート rc=0。

### Gate B（出荷バイナリ非侵襲・0.2 の改訂基準）

`logs/tmp/s3a_gateB.sh`:

- `ninja -C build_sm75` RC=0、`warning:` 0 行（基準 `logs/tmp/s2b3_warn.txt` との diff も 0 行）。
- `cuobjdump --dump-resource-usage -arch sm_75` を **シンボル単位で正規化**して
  `logs/tmp/s2b3_res.txt`（7,516 行）と比較:
  **基準側にあって新ビルドで消えた/変わったシンボル 0 件**、
  追加は `k_delta_apply` のブロックのみ（REG / STACK / SHARED / LOCAL を台帳化）。
- `--list-elf` の構成を記録（基準 sm_75 33 / sm_120 34 / sm_120a 1 からの増分を明示）。
- 新ビルド MD5 を記録し、**出荷 `engine/strata-split-2-sm75` は上書きしない**。
- 実測（9 章の修正後・`logs/tmp/s3a_gateB.txt`）: `build_rc=0`、`warning:` 0 行、
  `existing_symbol_changed_or_gone=0`、追加シンボルは `k_delta_apply` 1 件
  （`REG:63 STACK:56 SHARED:520 LOCAL:0`）、`--list-elf` は sm_75 34 / sm_120 35 /
  sm_120a 1（新規 TU ぶん +1）、新ビルド MD5 `89f63c598e8b1d3afbb166889050f608`、
  出荷は `34b605623a3de9ec38cbdb20fc682acf` のまま。
  （ビルドし直すと fatbin の埋め込み値が動いて MD5 も変わる。stage は
  `build_sm75/src/split/strata-split-2` への symlink なので、作り直した場合は
  `GATEC_STAGE_MD5=<新しい MD5>` を実行コマンドに添える。）

### Gate C（dev 8002・ユーザー実測・`--step3a`）

`logs/tmp/gatec_step1/run_gatec_step1.sh --step3a`（Run 7a / 7b）:

- Run 7a `FNX_PF_DELTA_FOLD=0` → Run 7b `FNX_PF_DELTA_FOLD=1 FNX_PF_DELTA_SWAP=1`。
  両方 **同一リクエストを 2 回**投げ、1 発目 / 2 発目を両方記録して同位相で比べる（5 章）。
- 見る値: `fnx: l2pf: fold: N of M streamed rows ...` の N、
  `travels`（`swap ... for X of Y MiB`）、`prompt_ms` / decode tok/s、
  `det_sanity` + `det_soft_cmp`、`VmSwap` 非増（`smaps_rollup` 併記）、Xid 0、
  終了後の 8010 自動復旧（`/health=200`）。
- `fold: ...` 行の内訳（`store_over` / `basis_over` / `digest` / `no_mirror`）が
  2.3 の上限と相談する材料になる。既定 128 MiB では rank 4 以上の差分は畳めない。
- 台帳登録の合否は `s3aon_register` が **拒否 0 行**を要求する（`fold_reg_verdict()`）。
  `naturalize: fold:` 印字は `LOWRANK_DELTA` の拒否にしか出ない（`engine.cu:2680-2723` は
  他 2 タグだと黙る）ので、1 行でも出れば FAIL。1 巡目は「拒否を理由付きで読めれば PASS」
  としており、これが緩かった（9.2）。

## 7. 3b / 3c への境界

- **3b**: `ACTIVE_CHAN_DELTA` の疎列寄与（列 index 表を `DeltaTab` へ足す）・
  **3b′**: `BITPLANE_SLICE` の単位（`.idx` の scale/unit 拡張、後方互換）。
- **3c**: Decode の永続席・L1 側 fold・**多セッション**（基底 1 拷贝＋セッション別 `coef`）。
  `delta_apply_launch(band, tabs, jobs, njobs, cap, bad, st)` は
  `x` / `basis` / `coef` / `out` をすべてポインタで受けるので、
  `tabs` をセッション別に差し替えるだけで同じ基底を共有できる。
- 世代・バックエンド: `k_delta_apply` は純 `fmaf` only。`sm_70` は 0.5 のとおりに別ブランチで
  ビルドを通す（V100 実機 + CUDA 12.9 導入時）。HIP は `#if FNX_HIP` の既存ガードに乗る。

## 8. 未確定・要実測

- 実 `travels` 削減率（Gate C）。slot 予約自体は fold 行でも残っている（`s.off[i] >= 0`）ので、
  slot を返す余地は 3b/3c の課題として残る。
- `FNX_PF_DELTA_FOLD_MIB` の既定値の妥当性。rank 8 を実用的に畳むには
  basis を 16 bit 化するかカードスライス単位で持つ（半分の 9.375 MiB/項）必要がある（3b 論点）。
- PF_JOB=64（1 warp が 64 token を回す）ときの fold のコスト。fp32 出力側加算の token 数依存は
  Gate C の decode tok/s でしか見えない。

## 9. 実測 1 巡目（`logs/tmp/gatec_step1/run/20261222-013741`）で判明した 2 件

### 9.1 `FNX_PF_DELTA_FOLD=0` の 6 Run が warm prompt の 1 発目で落ちていた

- 症状（`run1` / `s2probe` / `s2off` / `s2on` / `s2bad` / `s3aoff` の 6 Run すべて）:
  `fnx: warm: prompt path (1100 tokens) ...` の直後で
  `the engine process ended: killed by signal 11 (SIGSEGV, Segmentation fault)`
  （`run1/launcher.log:89`）→ ランチャは `[exit] server pid=... exit=1`（`:111`）。
  `Xid` は 0 で、GPU 側ではなく host の Segfault である。唯一 `FNX_PF_DELTA_FOLD=1` の `s3aon` だけが
  起動した（**ON が助かり OFF が死む**という形なので、原因は fold の有無そのもの）。
- 真因: fold の行表 `fold_at` / `fold_res` へ箱を割り当てるのは `fold_setup()`
  （`l2_pf.cu:1044-1045`）だけであり、それは門（`l2_pf.cu:805-814`）の内側。ところが計画側は
  `s.fold_res[i]` を無条件に読んでいた（hep `:1586`・充填 `:1618` の位置）。`i` は 0..NL*NEXP-1
  （24,576）まで回るので、空 vector の `operator[]` は境界越えの読み取りであり、読めた値が
  0 でないと `fold_at`（これも空）と `fold_store`（nullptr）を足したアドレスを hep へ書く。
  warm prompt の 1100 token 目あたりでそのアドレスが踏まれて落ちる。
- 修正: 読み口を `fnx::deltafold::row_folds(res, row)`（`delta_fold.hpp:120`）に集約した。
  **未確保なら 0 =「全行で運ぶ」**、確保済みなら行ごとに答える。書き手（`fold_plan` の
  `:1229`）と消し手（`:1088`・`free_all` の `:381`）は `fold_on` の内側だけなので変えていない。
  つまり ON のときの挙動は 1 バイトも変わらず、OFF は「常に 0」を安全に読むだけ。
- 回帰: `delta_fold_parity_test.cpp` の `registry_check()` が未確保 / 確保済み / 末尾越えの
  3 通りを数え、`knob_child()` は OFF の子プロセスでも同じ答えを要求する（Gate A item 9）。

### 9.2 `LOWRANK_DELTA` の 2 行が fold 台帳に入れなかった（基底の名前の桁数）

- 症状（`s3aon/strata-tp.log:154-155`）:
  `naturalize: fold: gatec-s2-zero-l47r500/500: a row was noted without its coefficients or
  without a 32 character base digest`（`rank1-l47r501` も同じ）。
- 真因: `note_row()` が `strlen(digest) == 32` を要求し 33 バイトを `memcpy` していた。
  この木で基底の名前として書くのは **CRC-64/XZ を 16 文字の小文字 hex** であり
  （`bank128.hpp:592` が出力・`bank128.hpp:830` が読み返して検証・
  `delta_decode.hpp:173` が `base=` として復元）、32 文字を書くものは存在しない。
  `base=` に 32 文字を書いた資産はこの世に無いので、**正当な差分 2 行が毎回拒否**されていた。
  おまけに 33 バイトのコピーは 17 バイトの文字列から 16 バイト先まで読む（境界越え読み）。
- 修正: `DA_DIGEST_HEX = 16`（`delta_fold.hpp:105`）と `digest_hex_ok()`（`:107`）を設け、
  受理・コピー（`memcpy` は 16 バイト＋末尾 0 を `digest[16]` へ）・拒否文言を 16 hex へ統一。
  `l2_evac_book.hpp:288` の「32 lower hex」コメントも実態へ合わせた。
  箱 `char digest[33]`（`delta_fold.hpp:366` / `l2_evac_book.hpp:293`）は evac 台帳と共通なので不変。
- 回帰: 16 hex 受理／15・17・32 文字拒否／空・`nullptr`・非 hex・大文字拒否＋
  `digest_hex_ok()` 自身の境界（Gate A item 6）。正例は実 bank の `5a43dd85f6b147f4`。
- ランナー: `s3aon_register` は 1 巡目「拒否 2 行でも理由が読めれば PASS」だった。
  `naturalize: fold:` 印字は `LOWRANK_DELTA` の拒否にしか出ない（`engine.cu:2680-2723`）のだから、
  **拒否 0 行**を要求する向きへ是正した（`fold_reg_verdict()` / `mock_check.sh` に 5 ケース）。

### 9.3 `s3aon_nat_intact`（held 2 / answered 2）は 9.1 の連鎖

- `s3aon/strata-tp.log:153` は `armed ...: 4 organ(s)`、`:156-157` は
  `gatec-s2-rank1-l47r501` / `gatec-s2-active-l47r502` が
  `already answers from the cards' own seats: nothing moves`。layer 47 の expert 501 / 502 は
  **既存 L1 常駐席そのもの**なので、帰化は「すでに答えている」と答えただけである。
- 空席を選ぶプロブ（`boot_s2probe`）は 9.1 の SIGSEGV で起動しておらず、
  `graduates_step2.txt` は 2b 実測で通った席（500..503）のまま。よって
  `held 2 / answered 2` は fold ON が帰化を壊した結果ではなく、**標的席が常駐席だった**結果。
- fold ON 側に帰化の破損が無い根拠は同じ log の `:159`
  `done: ... 0 no card can hold, 0 refused by this build` と、`s3aon_banks_home`（46/46 active）
  および `s3aon_vmswap`（VmSwap 非増）である。

### 9.4 実測 2 巡目（`logs/tmp/gatec_step1/run/20261222-022247`）: 台帳を誰も確保していなかった

- 症状（`s3aon/strata-tp.log:155-156`）:
  `naturalize: fold: gatec-s2-zero-l47r500/500: row 24564 is outside a ledger of 0 rows`
  （`rank1-l47r503` も 24567 で同じ）。9.2 の digest 修正後は **登録拒否 0 行**になるはずが、
  拒否の理由が「桁数」から「空台帳」へ変わっただけだった。
  同じ Run の `:134` `l2pf: fold: 0 of 10310 streamed rows ...: no_entry 10310` も同じ事故の
  下請けで、`fold_plan()`（`l2_pf.cu:1079`）が `get_row()`（`:1114`）を **1 行もヒットせず**に全行
  `NoEntry` へ落としている。
- 真因: host 台帳 `deltafold` の行表を確保する `reset_rows()` を呼ぶ場所が **テストしかなかった**。
  `l2_pf.cu` が確保していたのはデバイス側の同形テーブル（`fold_tabs` / `fold_res` /
  `fold_at` / `fold_bad` / `fold_band`）だけで、`evac::swap_ledger().reset_rows()`
  （`engine.cu:2652`・`l2_pf.cu:1540`）は **2c の別台帳**。`delta_fold.hpp` の `s.rows` は
  `Entry{}` 0 個のまま boot を迎え、静止境界の `note_row(24564)` が范围 checks で落ちた。
  ON の Run だけがこの道を通るので、OFF の 6 Run（9.1 とは別）は以前どおり正常だった。
- 修正: `ensure_rows(nl, nexp)`（`delta_fold.hpp:464`）を新設し、**最初の行を書く手**
  （`engine.cu:2684`・帰化の静止境界）と **tier の setup**（`l2_pf.cu:1053`）の 2 箇所から呼んだ
  （10.10 で起動直後の `engine.cu:1930` も加わって 3 手）。
  - `on()` でないときはいずこでも **確保 0**（OFF 契約は 4 章のまま、印字も確保も launch も 0）。
  - 同じ `n` での再確保は no-op なので、boot の記入を後から tier が消すこともない。
  - `note_row()` 側の范围拒否は残した（伸ばして受理するのは「呼び手がモデルを誤説明した」
    事実を隠す）。NaN ガード・digest 16 hex・`rank > cap` 拒否も不変。
- 回帰（Gate A item 10）: `boot_order_check()` が (a) 未確保で 24564 が「ledger of 0 rows」で
  拒否されること（実ログと同じ文言）を**先に**再現し、(b) `ensure_rows(48, 512)` 後は
  24564 / 24567 が実登録されて digest・base row・base_crc まで往復すること、(c) 末尾 24,575 は
  受理・24,576 と -1 は拒否、(d) 再確保と `ensure_rows(0,…)` / `(-1,-1)` が記入を消さないこと、
  (e) 未記入行は「差分なし」を答えることを数える。`knob_child()` は OFF の子プロセスで
  `ensure_rows(48, 512)` を呼んでも `rows()==0`（**確保 0**）であることを要求する。

## 10. Step 3b-1: 非着席の streamed 行を fold 台帳へ（`FNX_PF_DELTA_FOLD_SRC`）

### 10.1 3a で実際に畳めなかった理由（一次ログ）

実測 `logs/tmp/gatec_step1/run/20261222-041141/s3aon/strata-tp.log:133`:

```
fnx: l2pf: fold: 0 of 10310 streamed rows arrive as a base plus a difference (…): no_entry 10310 …
```

`note_row()` を通るのは **L1 へ帰化した席だけ**（`engine.cu` の帰化静止境界）で、tier の Prefill が
流す行（＝帰化していない行）は 1 行も台帳に無く、全部 `Why::NoEntry` で全行転送になっていた。
3a の配線（hep 差し替え・piece スキップ・`k_delta_apply`）は生きたままだが、**対象行が 0 行**だった。

### 10.2 入口（新規ノブ・既定 OFF）

| ノブ | 既定 | 契約 |
|---|---|---|
| `FNX_PF_DELTA_FOLD_SRC` | 未設定 | `FNX_PF_DELTA_FOLD=1` と併用のときだけ読む。**非常駐 streamed 行**の差分台帳（1 行 1 レコード）。設定しても `FNX_PF_DELTA_FOLD=0` ならファイルを開かず確保 0・登録 0・launch 0・印字 0（4 章の OFF 契約は変わらない）。 |

- 書式は `graduates.txt` と同じ文法を意図的に再利用（`l2_naturalize.hpp:139-160`）:
  空白区切り `k=v`、**未知 key は即拒否**、`#` は行頭コメントのみ（行末コメント不可＝typos を黙って飲み込まない）。
- key 白名单: `layer` `expert` `row` `tag` `bank` `base`（必須）＋ `quant` `digest`（省略可）。
- `tag` は bank128 辞書に無い名前は即拒否、辞書に在っても **`LOWRANK_DELTA` 以外は拒否**
  （`ACTIVE_CHAN_DELTA` は列を、`BITPLANE_SLICE` はビットを名乗るだけで、掛ける数を持たない → 3b-2 / 3b′）。
- コード: 解釈は `src/delta_fold.hpp:609-771`（`src_path` 609 / `src_on` 616 / `SrcRow` 621 /
  `parse_src_line` 636 / `load_src` 728、CUDA 非依存なので机上演習が同じ語彙をそのまま検証できる）。
  登録は `src/engine.cu:1914` `nat_fold_src_note()`（銀行開けは帰化と同じ `nat_open_bank()` 1864）、
  呼び出しは 2 手: 静止境界の頭 `src/engine.cu:2151` と、**起動直後** `src/engine.cu:2115`
  `Engine::fold_source_note()`（`src/engine.hpp:198` 宣言・`tools/sfnx.cpp:1550` から呼ぶ・10.10）
  （**帰化が席を書いたかどうかに関係なく**、また **1 プロセスで 1 回だけ**読む）。
- 印字は `fnx: l2pf: foldsrc: …`（`fnx: l2pf: fold:` でも `fnx: naturalize: fold:` でもない。
  3 つのカウンタが互いに読み違えられないようにするため）。拒否は 8 行まで、最後に 1 行サマリ。

### 10.3 基底解決（fail-closed）

登録時点で照合するのは次の順。**1 つでも外れた行は台帳に入れない**（入らない行は従来どおり全行転送）。

1. wide 幾何: その層の席が実際に何をどこまで持つのか（`CardW`/`LayerW` から `nat::wide_geometry`、
   帰化と同じ手順・同じ数値から）。
2. 差分銀行: 開いて tag が `LOWRANK_DELTA`、`row` が行表に在る。
3. 基底銀行: `base=` を開き、同じ `row_id` の行が **その層の席の幅と 1 バイト違わず一致**。
4. digest: 差分銀行自身の `delta.base_digest` と、基底銀行の行表から fold した
   `delta::base_digest_of_index()` が **一致**（「似ている別銀行」へ差分を足さない）。`digest=` を書いた行は
   そちらとも 3 WAY 一致を見る。
5. 量子化名: `quant=` は基底行の `quant` **または** `dtype` に一致すれば受理する。
   GGUF から切った銀行は形式名を `dtype` へ書き `quant` は空、差分銀行は再量子化の目標を `quant` へ書く
   （`bank_split.hpp` の 2 つの切り口）ため、同じ形式の名前がファイルによって別 field に居る。
   どちらも違うなら拒否（解釈はせず名前だけ比べる）。
6. basis / 係数: meta row（basis）のバイト数が `delta_meta_bytes(tag, rank, chans)` と一致、
   `add_basis` は `rank ≤ FNX_PF_DELTA_FOLD_RANK`（上限 8）と非有限値拒否、係数は `read_row_raw` で読み
   `note_row` の reach 上限（float が加重を足せる範囲）を通す。

**tier の実バイト（host ミラー）照合**: `cpu_host_gu/cpu_host_dn` は銀行の lease に合わせて
差し替わる（`l2_banks.cu:1915-1929`）ので、静止境界では通常 **在らない**。在った行だけその場で
`deltafold::wide_crc()`（= `gather_card` を内側から返したwalk）で実バイトを fold して基底行 crc と比べ、
**不一致なら登録しない**（理由 1 行）。不在の行は `unchecked` として数えだけする — 実バイトの最終判断は
`fold_plan()` がその pass の該当行で必ず同じ walk をやり直しており、不一致なら `Why::Digest` で全行転送に
なる（`l2_pf.cu:1173-1178`）。登記だけ通って実バイトが違う行が畳まれる経路は無い。

### 10.4 `travels` が実際に減る根拠（会計と実体の一致）

3b-1 の変更前は、fold 行でも swap 台帳へ **「差分行」の line が無かった**ため `plan_swap()` は
その行を `whole` に数え、`travels()` と `plain()` が同値のままだった（= 削減 0 表示）。実体はすでに
(1) hep を `fold_store` へ差し替え（`l2_pf.cu:1586-1591`）、(2) slot への piece を作らない（`l2_pf.cu:1618`）、
(3) read-ahead burst も基底 held + 差分 line の行を GGUF span から除外（`l2_banks.cu:1177-1195`）していた。
そこで `fold_plan()` は基底を載せたとき **同じ生成で** `note_delta()` も書く（`l2_pf.cu:1214-1224`）:

- payload 幅 = 差分銀行自身の行幅 = `delta::delta_row_bytes(LOWRANK_DELTA, rank, chans, 0)` = `round8(rank×4)`
  （rank 1 → **8 B**。basis 自体は 1 銀行 1 回の upload で、これは 2.2 の「初回だけ払うもの」）
- `row_bytes` = wide 行幅（このモデル 1 行 2,662,400 B）

よって `travels = Σ payload + whole`、`plain = Σ full + whole` で、**畳んだ行 1 行あたり
≈ 2.54 MiB**（2,662,400 − 8 B）がPass ごとに減る。実測の見た目は
`fnx: l2pf: pass … swap N delta / M whole for <travels> of <plain> MiB` の 2 数値。

### 10.5 畳まなくなった行の返却（会計が実体から前に進まない）

`fold_plan()` は pass ごとに fold 表を塗り直す。前 pass で畳んで今回畳まなかった行
（`mark_unusable` で NaN 確定、store/basis 枠から押し出された、行が stream から外れた）は、
**自分が書いた生成で** `clear_delta()` / `clear_held()` を呼んで 2 つの line を返す（`l2_pf.cu:1245-1251`）。
無条件 `clear()` にしないのは、同じ行へ**帰化が後から書いた** line（`engine.cu:2665`）を
plan が消してしまうと、席の答えを tier の側から消すことになるため（世代規律は
`l2_evac_book.hpp:635-646` と同じ）。返却された行は `Whole` に戻る＝安全側。

### 10.6 上限と実容量（このモデルの実数）

- basis 1 組 = `rank × chans × 4 B`。chans = 4,915,200（gate+up+down の和）なので **rank 1 で 18.75 MiB**。
  `FNX_PF_DELTA_FOLD_MIB=128` は 2 分割（basis 64 MiB / store 64 MiB、2.3 章）なので
  basis は高々 **3 組**、store には 1 行 ≈2.54 MiB で **25 行程度**。
- Gate C 資産は 2 銀行（ゼロ差分 + rank 1、basis 2 組 = 37.5 MiB）× 数行で、この枠内に収める。
- rank 8 を実用に畳むには basis の 16 bit 化 / カードスライス化が必要（8 章の論点のまま、3b で扱う）。

### 10.7 3b-2 / 3b′ との境界

- **3b-2**: `ACTIVE_CHAN_DELTA` の疎列寄与（列 index 表を `DeltaTab` へ足す。掛ける数を持たない tag なので
  方式 C の出力側加算の形が変わる）。3b-1 の `parse_src_line()` は今、この tag を「3b-2 まで未対応」と明示拒否している。
- **3b′**: `BITPLANE_SLICE` の単位（`.idx` の scale/unit 拡張・後方互換）。7 章および 0.3 のまま。
- 非常駐行の差分を **L1 席へ帰化する**（＝1 回だけ合成して席へ書く）道は Step 2b の正典のまま触っていない。
  3b-1 が開けたのは「席を書かずに Prefill の実転送だけ減らす」道まで。

### 10.8 Gate B が実際に捕まえたもの（`std::string` 1 個が cubin を増やした）

`src_path()` の初版は関数局部の `static std::string` を返していた。静的オブジェクトの破棄関数を登録するには
そのアドレスが必要で、標準ライブラリは `basic_string` を extern template 宣言しているためアドレスは
**未定義シンボル**。リンク行で最初に出会う archive — `libstrata_kernels.a(router_top10.cu.o)` — がそれを
満たすので、この build は一度も launch しない `k_router_*` 3 カーネルと埋め込み cubin が画像へ増え、
ELF `sm_75 34 -> 35` になった。訂正は `l2_naturalize.hpp:524-527` と同じ **`static const char*`** の形
（根拠コメントを `src/delta_fold.hpp:603-608` に残す）。

- **教訓:** host-only header の function-local static で destructor を作らない（環境変数は `char*` で保持する）。
  既存 hot カーネルに一切触れていなくても、**追加シンボル台帳（1 行 = `k_delta_apply` のみ）でしか
  見えない侵襲**になる。Gate B の ELF 構成確認（`sm_75 33 / sm_120 34` 基準 + fold のとき +1）はまさにこのため、つまり「追加台帳以外に差分を出さない」ことを見るためにある。

### 10.9 3b-1 の検証台帳（この変更が通ったゲート）

- 新規・拡張テスト:
  - `tools/delta_fold_parity_test.cpp`: `decode_parity_check()`（host `delta_apply()` と `delta_decode.hpp`
    の合成一致）537 行、`stream_ledger_check()`（非常駐台帳の解析・`note_delta`/`clear_delta` の会計が
    `travels` に載る）616 行、`knob_child()` は `FNX_PF_DELTA_FOLD=0` の子で `src_on() == false` を要求する
    （848 行）。**231 checks / 0 failures**。
  - `tools/l2_swap_plan_test.cpp`: 3b-1 の会計ケース（payload `p1 == 8`・`p8 == 32`、実チャネル幅
    `row_bytes = 2,662,400`、`travels < plain`、line を返すと全行コストへ戻る）。
- **Gate A:** `cpp_tests=42 pass=41 fail=1 build_diag_total=0`（fail は GPU 要りの `card_check_test` のみ・既知）
  ／ Python 9 suites 302 tests・`suites_failed=0`。
- **Gate B（改訂基準・基準 `logs/tmp/s2b3_res.txt` 7,516 行）:** 増分ビルド rc=0・警告 0・
  `cuobjdump --dump-resource-usage -arch sm_75` の既存シンボル 3,539 件 **差分 0 行**、追加 1 件は
  `k_delta_apply`（`REG:63 STACK:56 SHARED:520 LOCAL:0`）、ELF `sm_75 34 / sm_120 35 / sm_120a 1`。
  新ビルド MD5 `4ce2e03b537c0843dc8c6bc29a4619ba`（出荷 `6c8f612c3a638e9d2a78ba11ceab5890` は非接触・不変）。

### 10.10 実測 3 巡目（`logs/tmp/gatec_step1/run/20261222-074007`）: 登録が warm の後、数字が前 pass の残り

実測は `PASS 76 / WARN 17 / FAIL 2` で、FAIL は `s3b_fold_engaged`（`folded > 0` が 0）と
`s3b_travels`（`travels < plain` が出ない）の 2 件。どちらも 3b-1 の実体（hep 差し替え・piece 削除・
`note_delta` 会計）ではなく、**台帳を読む順番**と**印字する数字の持ち主**の事故だった。

- **真因 1: `foldsrc:` の登録が、この process が唯一 1 万行以上流す pass の後だった。**
  `s3bon/strata-tp.log:132-134` の `warm: prompt path (1100 tokens)` が `streamed 10310`（`21115 MiB`）の
  唯一 pass で、台帳読込（`:154` `l2pf: foldsrc:`）はその **後**。以降のリクエスト（`:158` / `:161` / `:171`）は
  `62 / 4 / 4 rows` で `0 streamed` だから、畳む機会そのものが無い。
  - 修正（エンジン）: `Engine::fold_source_note()`（`src/engine.cu:2115`、宣言 `src/engine.hpp:198`）を
    `Server` を起こす直前（`tools/sfnx.cpp:1550`）から呼ぶ。host だけ（bank は pread、基底照合も host、
    書くのも `delta_fold.hpp` の host 行表）なので静止境界を要らず、warm より前に置ける。
    帰化の静止境界（`src/engine.cu:2151`）も従来どおり同じ手をたずね、`NatState::fold_src_done`（`:1794`）で
    済みと判る。**`FNX_PF_DELTA_FOLD=0` ではファイルを開かず・登録せず・印字もせず**（`src_on()` の門）。
  - 修正（ランナー）: 登録完了後に **tier streaming を確実に踏む長文（1,100 token 相当・末尾に素数 20 個の
    決定性指示）** を 1 本投げ、`folded` / `travels` / `prompt_ms` / `det_sanity` をその pass から読む
    （`--step3b` の Run 8a / 8b 双方に `long_run` 位相を追加。`LONG_MIN_PROMPT_TOKENS=1000` 未満なら FAIL）。
- **真因 2: `0 streamed` pass が前 pass の数字をそのまま印字していた（4 回繰り返し）。**
  `s.carry_*`（swap 会計）・`s.fold_*` / `s.fold_why[16]`（fold 会計）は `S` のメンバだったため、
  plan が何も書かなかった pass（`0 streamed 0 MiB`）が前 pass の
  `swap 0 delta / 10310 whole for 21115 of 21115 MiB` と `no_entry 10310` を再印字した
  （`s3bon/strata-tp.log:158-172`）。`folded` と `travels` を pass 数で割っていたランナーの集計は、
  これを 4 倍に水増しして読んだ。
  - 修正: **pass の数字は pass 自分のもの**にした。新規 `src/pf_pass_stats.hpp` が
    `SwapPass`（`:29`）と `FoldPass`（`:40`）と `fold_tally()`（`:46`）を受け、`plan()` は pass ごとに
    ローカルを作る（`l2_pf.cu:1497-1498`）なので、**構築そのものがリセット**。`fold_readback()`（`:1060`）と
    `fold_plan()`（`:1079`）はその参照先を受け取り、印字（`:1677-1706`）もそのローカルから読む。
    `S` に残るのは pass をまたぐ実体だけ（store の基底・1 回だけ載せる basis 行表・次 pass が読む行表）。
    `fold_basis_used`（basis の積載量）は**実体側**のままなので pass ごとにリセットしない。
  - 修正（ランナー）: `swap_totals_live` / `fold_totals_live` / `fold_why_live`（`streamed > 0` の pass 行だけ
    数える）を `s3b_fold_engaged` / `s3b_travels` の集計に使う。昔の総量 helper は 3b-1 までの Run を
    読むために残し、`mock/mock_check.sh` に「残留 pass を混ぜた旧集計と live 集計が違う」ケースを追加した。

数値の正典（1 章）は変えていない: fold された行の加算は fp32 出力側、基底・係数・payload の CRC は
`base_digest` 16 hex のまま、基底が不一致の行は全行転送（`Why::Digest`）に落ちる。

- **期待削減（この asset の実数）:** 台帳は `LOWRANK_DELTA` 8 行で、うち **host ミラー実照合まで通った 5 行**
  （`foldsrc: ... 8 streamed row(s) noted ..., 0 refused, 5 checked against the tier's own copies and 3 with
  no copy at this boundary`）が 1 pass で畳める見込み。
  1 行 = `gs + ds` = 2.54 MiB（NCARD=2、layer 47 の実測 1.27 MiB/card）なので **約 12.7 MiB / pass**。
  残る 3 行は host ミラー未 resident（`Why::NoMirror`）で、plan が pass ごとに実バイトを walk して
  全行転送へ安全フォールバックする。store 枠（既定 128 → store 64 MiB ≒ 基底 25 行）と basis 枠
  （rank 8 まで）は 2.3 のまま。
- **Gate A:** `cpp_tests=42 pass=41 fail=1 build_diag_total=0`（fail は GPU 要りの `card_check_test` のみ・既知）
  ／ Python 9 suites 302 tests・`suites_failed=0`。`tools/delta_fold_parity_test.cpp` の
  `pass_stats_check()`（`:858`）が「pass が何も stream さなければ SwapPass / FoldPass の数字は 0、
  `fold_tally()` は名前の付いた slot だけ増やす（index 0 = off は空のまま）」を検証し、
  **240 checks / 0 failures**（10.9 の 231 から増えた分はこれ）。
- **Gate B（改訂基準・基準 `logs/tmp/s2b3_res.txt` 7,516 行）:** 増分ビルド rc=0・警告 0・
  既存シンボル 3,539 件 **差分 0 行**、追加 1 件は `k_delta_apply`
  （`REG:63 STACK:56 SHARED:520 LOCAL:0`）、ELF `sm_75 34 / sm_120 35 / sm_120a 1`。
  新ビルド MD5 `3c1f911353c3c3f5a98380226af60182`（出荷 `6c8f612c3a638e9d2a78ba11ceab5890` は非接触・不変、
  記録のみで配置していない）。**10.9 の `4ce2e03b537c0843dc8c6bc29a4619ba`、および 2 巡目の
  `2edbbd4eda989e5d6b1955cb207d625a` はこの値に置き換わる**（同一ブランチの作り直し）。
- **ランナー:** `bash logs/tmp/gatec_step1/run_gatec_step1.sh --step3b`（dev 8002 のみ、本番 8010 は
  `trap` で自動復旧）。`--dry-run` は `PASS 26 / WARN 0 / FAIL 0`、`mock/mock_check.sh` は
  27 関数を実呼び・未定義変数 0 件・判定向き 82 件一致。
- **3b′ との境界（10.7）は 3b-2 で半分進んだ。** `ACTIVE_CHAN_DELTA`（疎列）は 11 章で受理した。
  いま非常駐台帳が明示拒否するのは `BITPLANE_SLICE`（単位）だけ -- `src/delta_fold.hpp:737
  src_tag_ok()` と `parse_src_line()`（`:822`）が「3b′ が .idx へ scale を入れるまで」断る。
  （この bullet は 3b-2 で更新した。3b-1 の時点でACTIVE を拒否していた頃の話は 10.7 に残る。）

---

## 11. Step 3b-2: 会計を 1 pass に同期し、`ACTIVE_CHAN_DELTA` を非常駐 streamed 行へ疎適用

10.10 の修正後実測（`logs/tmp/gatec_step1/run/20261222-094759`）は FAIL 0 だったが、印字された 2 行の数字が
**同じ pass の答えではなかった**。3b-2 は (1) その会計の根治、(2) 2 番目に畳める tag
`ACTIVE_CHAN_DELTA` の tier Prefill 開通（既定 OFF・方式 C の疎適用）。`BITPLANE_SLICE` は 3b′
（`.idx` の scale / unit）まで非接触のまま据え置き。

### 11.1 ズレの一次証拠と、切り分けた 3 原因

| pass | `l2pf: pass` の swap 会計 | `l2pf: fold:` の fold 会計 |
| --- | --- | --- |
| 1（`s3bon/strata-tp.log:133-134`） | `swap 0 delta / 10310 whole … no_line 10310`（`-0 MiB`） | `fold: 5 of 10310`（基底 12 MiB・vec 37 MiB・新規 2） |
| 2（`s3bon/strata-tp.log:157-158`） | `swap 3 delta / 10307 whole … not_smaller 1 … no_line 10306`（`-7 MiB`） | `fold: 7 of 10310`（基底 5 MiB・新規 0） |

- **原因 A — swap 台帳の確保が fold の後だった。** `plan()` は swap 節（旧 `l2_pf.cu` の `plan_swap()` 直前）で
  `reset_rows()` していたのに対し、fold はその**前**に `note_held()` / `note_delta()` を書く。未確保の行表への
  note は全て拒否されるので、1 pass 目の 10,310 行がまるごと `no_line` になっていた。
  → fold の前に確保する口を増やした（`src/l2_pf.cu:1643-1646`）。下の `reset_rows()`（`:1666-1667`）は
  同じサイズなら no-op なので、**`FNX_PF_DELTA_FOLD=0`（既定）の動作は 1 バイトも変わらない**。
- **原因 B — note が「基底が着いた pass」にしか書かれず、generation も進まなかった。** `note_delta()` /
  `note_held()` は `have >= gen` を拒否する（`src/l2_evac_book.hpp:469-505` / `:624-656`）。fold は線を 1 度
  しか書かなかったため、2 pass 目以降は**前 pass の線をそのまま印字**していた（`fold: 7` に対して
  `3 delta + 1 not_smaller`）。→ pass ごとに `gen = ++evac::swap_gen()`（`src/l2_pf.cu:1120`）で counter を
  前に出し、**畳んだ行は毎回自分の 2 行を書く**（`src/l2_pf.cu:1318-1341`。基底着席の分岐の外へ移した）。
  graduation が同じ行へ書く線（`src/engine.cu:2954` 付近）より新しいこともこれで保証される。
- **原因 C — 基底と basis が cross した byte がどこにも課金されていなかった。** payload 8 byte の差分が
  18.75 MiB の basis を伴って来る pass の実転送を「8 byte 動いた」と印字していた。
  `Delta::landing_bytes`（`src/l2_evac_book.hpp:377`）と `SwapCount::landing`（`:430`）を追加し、
  `travels()` へ含めた（`:433`、`plan_swap()` `:618` / `counts()` `:687`）。
  `plain()` は「fold が無かった pass が動かした量」のままなので、**初回 pass は正直に `travels > plain`**
  と出る。`landing %zu MiB` を pass 行の末尾へ出した（`src/l2_pf.cu:1851-1855`）ので、読者は 1 行から
  節約の内訳（ペイロード / 基底初載せ / basis 初載せ）を复元できる。

### 11.2 目标不変条件（コードと印字の両方で機械検査する）

1. **同一 pass で `fold:` の畳んだ行数 == `swap` 会計の `delta` 行数。** pass 自分の自己照合として
   `fold_unmatched` を数える（`src/l2_pf.cu:1705-1713`。畳んだ行を `plan_swap()` が差分として運んでいるかを
   `resolve()` で確かめ、pass 行末尾に `fold_unmatched %d` として印字）。0 でなければ会計が割れている。
2. **`travels == payload + landing`（基底・basis が cross した pass）／ `travels == payload`（以降）。**
   課金は 1 度だけ（`landing` はその pass の変数で、後 pass は 0 を渡す）。
   `plain()` は据え置きなので `saved()` は水増しされない。
3. **畳まなくなった行は両線を generation 付きで返す**（`src/l2_pf.cu:1362-1370`）。席側が同じ行へ新しい線を
   書いていればその線は消えない（`clear_delta()` / `clear_held()` の gen 守り）。
4. **採算の答えは 1 つ。** payload が行以上の差分は `fold_plan()` が `Why::NotWorth` で先に拒否する
   （`src/l2_pf.cu:1147-1156`）。`plan_swap()` は同じ行を `payload_not_smaller`（`Why::NotWorth`）で Whole に
   運ぶ（`src/l2_evac_book.hpp:569-571`）ので、**片方が「畳んだ」と言い片方が「全行」と言う**状態が起きない。

### 11.3 `ACTIVE_CHAN_DELTA` の疎適用（方式 C・host / device 共通算術）

Step 2b の復号（`src/delta_decode.hpp:98 active_chan_compose_row`）は masked float を**行へ書き戻す**。
方式 C はその行を作らない。必要なのは「どの float がどの通道か」だけなので、bank の meta（bit mask、
`delta_meta_bytes()` = `round8((chans+7)/8)`・`delta_decode.hpp:139`）を**裏返して昇順の通道一覧**にする。

- `struct Chan`（`src/delta_fold.hpp:370`）がその一覧。bank ごとに 1 回登録（`add_chan_mask()` `:479`、
  同じ bank path + 幅なら再登録せず同じ index を返す `:493-494`）。bit → 通道の読み方は
  `delta_decode.hpp:75 chan_get()` をそのまま使い、walk 順も `active_chan_compose_row()` と同じ昇順。
  行幅を越えた padding bit は無視（`chan_count()` と同じ）。
- `struct DeltaChanTab {w, vals, n, ok}`（`src/delta_apply.hpp:90`）が 1 行の加算材料。`w` は bank 共有、
  `vals` はその行の payload（`delta_row_bytes(TagActiveChanDelta,0,chans,active)` = `round8(active*4)`）。
- 1 行が実際に読む通道区間は `da_chan_span()`（`src/delta_apply.hpp:202`）。band 行 r の wide 通道は
  `da_wide(b,r,0)` から `+ncols` まで連続（`src/delta_apply.hpp:126`、cover 検査で既に証明済み）なので、
  昇順の `w` に対する**2 回の lower bound**で決まる（要素ごとの探索なし・行ごとの list コピーなし）。
- 加算は `da_chan_lane_acc()`（`:229`）が lane ごとに fmaf で accumulation、`k_delta_apply_chan`
  （`src/delta_apply.cu:90`）が 1 warp = 1 出力行で shuffle fold。**純 FMA・Tensor Core 非依存・
  ステートレス ABI（`x` / `w` / `vals` / `out` をポインタで受ける）**は 3a の `k_delta_apply` と同じで、
  `sm_70` / `sm_120` / UMA / HIP でそのまま使える。
- host 参照は `da_chan_row_token()`（`src/delta_apply.hpp:303`、lane 木をなぞる fp32）と
  `da_chan_row_token_f64()`（`:313`、fp64 oracle）。Gate A はこれを `active_chan_compose_row` の fp64 dot と
  **bit 一致**で突き合わせる（tools/delta_fold_parity_test.cpp の `chan_add_check()`）。
- 注入点は 3a と同一: `s.gu`（swiglu 前）と `s.part`（reduce 前）、stream は **`s.s5` のみ**
  （`src/l2_pf.cu:2156` / `:2160`）。新規 `cudaStreamCreate` 0・新規 event 0・CUDA Graph 非破壊。
  低ランク側とは layer 単位のカウンタで分かれる（`fold_ln` / `fold_chan_ln`）ので、masked 行だけの layer は
  `k_delta_apply` を呼ばず、その逆も呼ばない。
- **この card の slice に masked channel が無い run は何も書かない**（= 差分なしと同答）。
  加算結果が非有限なら**書かない**＋`bad[w]=1`（`src/delta_apply.cu:108-118`）で、次 pass からはその行を
  全行転送へ落とす（`marked`）。NaN ガードは 3a から緩めていない。

### 11.4 メモリ規律（新規 pinned 0・mlock 増 0・1 行逐次のまま）

| 載せるもの | 大きさ（このモデル） | 回数 | 枠 |
| --- | --- | --- | --- |
| bank の通道一覧（mask） | 614,400 B | bank 1 回 | basis 枠（既定 128 MiB の半分 = 64 MiB） |
| 1 行の payload float | 307,200 B | **行の noting 1 回だけ** | 同上 |
| basis 行列（低ランク） | 18.75 MiB / rank | bank 1 回 | 同上 |
| 基底行コピー | 2,662,400 B | 行 1 回 | store 枠（同じ 64 MiB） |

- `fold_val_at` / `fold_val_gen`（`src/l2_pf.cu:143-145`）が「どの noting の copy か」を憶えるので、同じ
  float を pass のたびに載し直さない。枠を超えた行は `Why::BasisOverCap` で全行転送
  （`src/l2_pf.cu:1183-1189` / `:1204-1210`）。
- `cudaMalloc` は `fold_setup()` の 1 回（`src/l2_pf.cu:1048`）に 1 枚増えただけで、新規 pinned・mlock 増は 0。
  stream slot の大きさ・ring 深さ・`s.sc → s.s5` の順序（1 章）は不変。行をまとめて展開する経路は無い。

### 11.5 fail-closed（拒否は理由付き、無音の破損なし）

| 条件 | 言う場所 | 結果 |
| --- | --- | --- |
| `tag` が畳めない（`BITPLANE_SLICE`） | `src/delta_fold.hpp:700-745`（`parse_src_line()`） | 台帳ごと起動しない（1 行でもbadなら line 番号付き拒否） |
| bank 自身の `format_tag` と行の `tag` が違う | `src/engine.cu:1973-1979` | その行だけ拒否（`foldsrc: … R refused`） |
| meta が mask の期待幅と違う | `src/engine.cu:2034-2040` | 同上（両方の byte 数を出す） |
| mask が何も名乗らない | `src/delta_fold.hpp:501-505` | 同上 |
| payload float 数 != mask の数 | `src/delta_fold.hpp:676-681` | 同上 |
| `base_digest`（16 hex）が基底行の実 CRC と違う | `src/engine.cu` の 3-WAY 照合、plan では `Why::Digest` | 全行転送（`digest` 計上） |
| payload に非有限値 | `src/delta_fold.hpp:692-698` | 登録拒否（触る前に言う） |
| payload >= 基底行 byte | `entry_payload_bytes()`（`src/delta_fold.hpp:726`）→ `Why::NotWorth` | 全行転送（両帳で同じ答え） |
| mask / basis / store が枠超過 | `Why::BasisOverCap` / `Why::StoreOverCap` | 全行転送 |
| 加算結果が非有限 | kernel が `bad[w]=1` | 次 pass から全行転送（`marked`） |

`FNX_PF_DELTA_FOLD=0`（既定）では台帳ファイルを開かず・確保 0・登録 0・launch 0・印字 0 の契約は 3b-1 のまま
（`src/delta_fold.hpp` の `src_on()` 門・Run 8a が印字 0 行で機械検証する）。

### 11.6 採算（density rule）と asset の実数

このモデルの expert 行は **4,915,200 通道 / 量子化後 2,662,400 B**（`plans/geometry.json` の
`row_wide_bytes`、基底 `gatec-l47-0010` の実 `.idx`）。`ACTIVE_CHAN_DELTA` が畳める条件は

```
round8(active * 4) < row_bytes        # この行幅では active <= 665,600（約 1 通道 / 7.4 未満）
```

- 既存 `gatec-s2-active-0000`（1 通道 / 7、active 702,172）→ payload **2,808,688 B** で行より 146,288 B 大きい。
  → **畳まない**（`not_worth`）。無理に畳むと pass は損をするので、これは仕様である。
- 新規 `gatec-s2-thin-0000`（1 通道 / 64、active 76,800）→ payload **307,200 B**、
  1 行 1 pass あたり **2,355,200 B = 2.246 MiB** の実削減。
- `LOWRANK_DELTA` rank 1（payload 8 B）は 1 行 **2.540 MiB**。
- Run 8b の想定台帳（`LOWRANK_DELTA` 4 行 + thin 3 行 + dense 1 行）では定常で **約 16.9 MiB / streamed pass**。
  初回 pass にはそこへ基底 7 行（17.8 MiB）+ basis 2 組（37.5 MiB）+ mask / vals 1.5 MiB の
  **landing 約 56.8 MiB** が載る（`travels` に正直に課金される）。
- そこで Gate C の `s3b_travels` は **定常 pass（最後の `streamed > 0` pass）** で `travels < plain` を判定し、
  `landing` は `s3b_landing` として別建て（畳んだ行が出た run で landing が 0 なら会計が嘘をついている）。
  旧来どおり全 pass 総和だけを見ると、初回の基底・basis 初載せが節約を潰して見えるため、両方印字する。

### 11.7 3b′ との境界

`BITPLANE_SLICE` は 3b-2 でも畳まない。32 平面整数分割の 1 平面は `.idx` に scale / unit が無い限り
出力へ加算できる値を持たない（`src/delta_fold.hpp:737 src_tag_ok()` が white list の単一回答、
`src/engine.cu:1973` が bank 自身の tag で同じ答えを返す）。3b′ は `.idx` 後方互換拡張として根本解決し、
その上で 11.3 と同じ疎適用経路（あるいは 3c のカード側 fold）へ載せる。

### 11.8 印字契約（1 pass の 2 行が同じ件数を答えるための字段）

`FNX_PF_DELTA_FOLD=0`（既定）ではこれらの行そのものが出ない（門は `src/l2_pf.cu:807` と
`src/delta_fold.hpp` の `src_on()` / `on()`）。ON のときだけ増える字段は次の 3 处で、既存の文面は
1 バイトも動かない（`pass N of ... (M streamed ... MiB ...)` の形は Step 3 導入前と同型）。

| 印字 | 位置 | 3b-2 で足した字段 | 何を保証するか |
| --- | --- | --- | --- |
| pass 行（swap 会計） | `src/l2_pf.cu:1848-1855` | `landing %zu MiB` / `fold_unmatched %d` | 基底・basis・mask・vals の初回載せを**同じ pass** の実転送へ計上していること、畳んだ行が `plan_swap()` で `BasePlusDelta` に解けていること |
| fold 行（fold 会計） | `src/l2_pf.cu:1858-1868` | 内訳 12 種目 `not_worth %d`、末尾 `: %d low-rank plus %d masked differences` | 畳まなかった行の理由を `no_entry`（台帳に無い）と混めないこと、2 つの kernel（`k_delta_apply` / `k_delta_apply_chan`）が実際に走ったこと |
| foldsrc サマリ | `src/engine.cu:2139-2147` | `%d carry coefficients and %d carry masked channels` | 登録の側もタグの内訳を答える = refused 0 でも片タグ 0 行なら実測されていない |

`fold: N of M streamed rows ...` の行は `folded + Σ(no_entry..not_worth) == streamed` を満たす
（1 行につき理由は 1 つだけ tallies する -- `pf_pass_stats.hpp:57 fold_tally()`）。pass 行の
`swap N delta` は同じ pass の `folded` と一致しなければならない。この対応を Gate C が機械で検査する
（`logs/tmp/gatec_step1/run_gatec_step1.sh` の `swap_pass_fields()` / `fold_pass_fields()` /
`fold_swap_ledger()`。突合条件は 4 つ: `delta == folded`・pass 行と fold 行の `streamed` 一致・
`folded + Σwhy == streamed`・`fold_unmatched == 0`。加えて `streamed == 0` の pass に前 pass の数字が
残っていたら別建てで数える -- `run/20261222-074007` の 4 倍水増しの回帰）。

### 11.9 検証台帳（3b-2）

- **資産（`logs/tmp/gatec_step1/make_step2_assets.py`）**
  - 5 枚目の差分銀行 `l4/gatec-s2-thin-0000.bank128`（`ACTIVE_CHAN_DELTA` / 64 本に 1 本 = active 76,800 ch、
    行 payload **307,200 B** < 行 2,662,400 B）。既存 4 枚（zero / rank1 / active / plane）の
    `.bank128` と `.idx` は再生成後も MD5 一致（`plans/delta/*.manifest` は `generated_at` と
    `mtime_ns` だけ更新、`payload_crc64` は同一）。帰化席 4 枚は `written[:4]` のまま = 不変。
  - 濃い方 `gatec-s2-active-0000`（7 本に 1 本）は行 payload **2,808,688 B > 行 2,662,400 B** なので
    fold は `not_worth` で断念する -- 同じ ACTIVE で採算の割れる実例を資産として置く。
  - 台帳は `FOLD_CYCLE = (zero, thin, rank1, thin, active)` の順で非帰化行 8 行に配る
    （LOWRANK 4 + thin 3 + 濃い ACTIVE 1）。各行は自分の銀行の tag を名乗る
    （`engine.cu:1976-1979` が銀行自身の tag と違う名を弾くため、台帳は推測できない）。
  - 修正 1 件: 新しい差分 knob（`ZB128_DIFF_THIN`）を `env_dirs` に入れるだけでは同じ呼び出しの
    `encode-delta` に見えない（CLI は自分の `os.environ` を読む -- `make_step2_assets.py:252-254`）。
    追加した knob はその場で `os.environ` にも立てる（初回生成が `path knob ... is not set` で
    落ちる実バグだった）。
- **Gate A（CPU）:** `cpp_tests=42 / pass=41 / fail=1 / build_diag_total=0`（fail は GPU 要りの
  `card_check_test` のみ・既知）／ Python 9 suites 302 tests・`suites_failed=0`。
  `tools/delta_fold_parity_test.cpp` は **334 checks / 0 failures**（`chan_add_check()` が
  `src/delta_decode.hpp:98 active_chan_compose_row()` と fp64 で bit-exact に合い、ゼロ差分は完全一致、
  RMSE < 1e-4・cos > 0.99999、`chan_pad_check()` / `chan_refuse_check()` / `mixed_src_check()` が
  範囲外チャネル・空 mask・行数不一致・`BITPLANE_SLICE` 拒否を each 名前付きで弾く）。
  `tools/l2_swap_plan_test.cpp` は block `10c` で **同一 pass の landing 課金・pass ごとの generation
  （2 pass 目で同じ行を再 note できる）・density rule（1/7 は whole + `not_worth`、1/64 は delta）** を検証。
  根拠: `logs/tmp/s3f_gateA_cpp.txt` / `logs/tmp/s3f_tests/results.txt`。
- **Gate B（改訂基準・基準 `logs/tmp/s2b3_res.txt` 7,516 行）:** 増分ビルド rc=0・警告 0・
  **既存シンボル 3,539 件 差分 0 行**、追加 2 件のみ --
  `k_delta_apply` `REG:63 STACK:56 SHARED:520 LOCAL:0`、
  `k_delta_apply_chan` `REG:64 STACK:0 SHARED:520 LOCAL:0`（どちらも `LOCAL:0` = スピルなし）、
  ELF `sm_75 34 / sm_120 35 / sm_120a 1`。新ビルド MD5 **`258048f4a8c7c67f50bbf070c20cc181`**
  （`out/Strata/build_sm75/src/split/strata-split-2`）。出荷
  `out/Strata/engine/strata-split-2-sm75` = `6c8f612c3a638e9d2a78ba11ceab5890` は非接触・不変。
  根拠: `logs/tmp/s3g_gateB.txt` / `logs/tmp/s3g_res_diff.txt`（差分 16 行はすべて追加分）。
- **ランナー（GPU 非接触）:** `bash -n` OK／`--step3b --dry-run` は **PASS 27 / WARN 0 / FAIL 0**／
  `logs/tmp/gatec_step1/mock/mock_check.sh` は **30 関数を実呼び・未定義変数 0 件・判定向き 89 件一致**
  （新規 `fold_swap_ledger` 7 ケース: 正常一致・094759 型の 1 pass 遅延 mismatch・074007 型の残留 carry・
  fold 行だけ余る印字・ログ無しで定常不在 `-1`・字段表 2 種）。
  実測は `bash logs/tmp/gatec_step1/run_gatec_step1.sh --step3b`（dev 8002、本番 8010 は `trap` で自動復旧）。
- **Run 8b の期待値（この資産での見立て）:** 定常 pass で `folded 7`（low-rank 4 + masked 3）・
  `not_worth 1`・`overflows 0`、`travels` 削減 ≒ **16.9 MiB / streamed pass**
  （LOWRANK 1 行 2,662,392 B + 薄い ACTIVE 1 行 2,355,200 B）、初回 streamed pass には
  `landing` ≒ 56.8 MiB（基底 17.8 + basis 37.5 + mask / vals 1.5）。`VmSwap` 非増・`Xid 0`・
  `det_sanity` PASS・全バンク active 復帰・8010 `/health=200` が残りの合格条件。

## 12. Step 3b-3: この pass の畳みが唯一の真実源、そして定常 pass を測る長文 2 本

### 12.1 一次証拠（`logs/tmp/gatec_step1/run/20261222-133005/s3bon/strata-tp.log`）

| 行 | 印字 | 読み取れる事実 |
|---|---|---|
| 130 | `foldsrc: ...: 8 streamed row(s) noted ... 0 refused, 5 checked ... 3 with no copy ... 4 carry coefficients and 4 carry masked channels` | 両タグが登録済み（拒否 0） |
| 133–134 | 帰化前 pass 1: `swap 5 delta / 10305 whole for 21136 of 21115 MiB: no_line 10305 ... landing 32 MiB fold_unmatched 0` / `fold: 5 of 10310 ... 5 new` | **完全一致**（`delta == folded`、`no_line == no_entry`）で、初回載せ 32 MiB を同 line に計上 |
| 156–158 | 帰化 4 席の `done:` 直後の pass 2: `swap 8 delta / 10302 whole for 21120 of 21115 MiB: no_line 10301 no_payload 0 not_smaller 1 ... landing 23 MiB fold_unmatched 0` / `fold: 7 of 10310 ... 1 new ... no_entry 10303 ... not_worth 0: 4 low-rank plus 3 masked` | **`swap 8` ≠ `fold 7`**、`no_line 10301` ≠ `no_entry 10303`、`travels 21120 > plain 21115` |
| 160 以降 | `0 streamed 0 MiB ... landing 0 MiB fold_unmatched 0` | pass ローカルリセットは無傷（3b-2 の効き確認） |

### 12.2 真因 1: 2 人の書き手が同じ pass を別々に答えていた

席に着いた器官は **着いた tag そのまま**差分台帳へ 1 行書く（`engine.cu:2712` の `note_delta`）。一方 fold 台帳へは fold が係数または channel mask を运べる行しか入らない（`engine.cu:2740` 以降は `LOWRANK_DELTA` を送り、`src_tag_ok()` は `BITPLANE_SLICE` を 3b′ まで明示拒否）。結果として pass 2 では

- swap 台帳: 器官 4 席ぶんの差分 line（`LOWRANK` 2 + 濃い `ACTIVE` 1 + `BITPLANE` 1）。うち `BITPLANE` は `payload >= row` で `payload_not_smaller` の Whole、残り 3 行は `BasePlusDelta` に解ける → pass 1 の 5 行と合わせて **8 delta**。
- fold 台帳: 同じ境界で増えたのは畳めた 2 行だけ → **7 folded**。

`plan_swap()` は swap 台帳だけ見ていたので、畳まれていない 1 行を「割引済み」と数え、`travels` は実在しない 2 MiB を差し引いた。`fold_unmatched` は「畳んだのに whole で運んだ」方向しか見ておらず、しかも計画の後で別ループ読んでいたため、この逆方向（差分 line があるのに畳んでいない）を捕まえられなかった。

### 12.3 修正: `plan_swap()` に pass の畳みマスクを渡す（`l2_pf.cu:1697-1712` / `l2_evac_book.hpp:596-651`）

- `plan_swap()` の末尾引数に `const unsigned char* fold_ok`（`rows[]`と同順・1 行 1 バイト）を追加。既定 `nullptr` は Step 2c 側の従来の答えで、**fold が OFF のときは 1 バイトも挙動が変わらない**。
- `l2_pf.cu` は `s.fold_on` のときだけ、`fold_plan()` が埋めた `s.fold_res` からマスクを作る。`fold_res` は slot piece と read-ahead が同じ pass で読む表そのものなので、**会計と実配送が同じ真実源を見る**。
- `offered == BasePlusDelta` なのにマスクが 0 の行は `Whole` へ落ち、理由として新種 **`Why::FoldUnpicked`（印字 `fold_declined`）** を計上する。`whole = no_line + no_payload + payload_not_smaller + base_unnamed + base_not_held + base_mismatch + fold_declined` が常に成立し、pass 2 なら `10301 + 1 + 1 = 10303 = fold の no_entry` になる。
- 自己照合は `plan_swap()` の中（= 決定が起こる場所）で**双方向**行う。`fold_unmatched` は「実際に取った決定」とマスクの矛盾だけを数える（`mask 1 なのに Whole` / `delta で運んだのに mask 0`）。veto は正当な返事なので `fold_veto` 側に落ち、`fold_unmatched` は 0 のまま = バグ専用のカウンタでいられる。
- 印字は swap 行の末尾に `fold_declined %d` を追加しただけ（追加字段。既存 17 字段の順序は不変）。`SwapPass` には `carry_fold_veto` を追加（`pf_pass_stats.hpp:41`）。

### 12.4 真因 2: 測るべき定常 pass が存在しなかった

pass 2（長文 1 本目）は帰化が足した 2 行分の初回載せ `bases 5 MiB + vectors 19 MiB = landing 23 MiB` を運ぶ**過渡 pass**で、`travels 21120 > plain 21115` はこの pass では正しい答えだった。実行ログには以降 `0 streamed` の短文 pass しか続かず、**`new 0 / landing 0` の定常 pass が 1 本も無かった**。

ランナー（`logs/tmp/gatec_step1/run_gatec_step1.sh` Run 8a / 8b）は `naturalize done` の後、キャッシュ非ヒットの決定性長文を **2 本**投げる。

- `long_run <tag>`（`long1`）= 過渡 pass。landing が乗ることを `s3b_landing` が実測で確認する。
- `long_run <tag>2 "$PORT" 2`（`long2`）= **定常 pass**。`long_req_write` の `PHASE` で本文の先頭に 1 文足すだけ（トークン数はほぼ同一・8a/8b で同一文字列）なので、プロンプト再利用で `0 streamed` にならない。
- `fold_swap_ledger` は最後に `streamed > 0` だった pass を定常として `landing`（swap 字段 16）と `new`（fold 字段 5）まで返し、`s3b_steady_calm` が `new == 0 && landing == 0` を検査する（満たさないが削減が実在なら WARN、`travels >= plain` なら FAIL）。位相比較（`prompt_ms` / `det_sanity` / `det_soft_cmp`）も long2 同士になった。

### 12.5 期待値（実ログから逆算した byte 会計）

| pass | 畳んだ行数 | `landing` | 期待 `travels - plain` |
|---|---|---|---|
| pass 1（warm） | 5 | 32 MiB | `21115 - (21136-32) = -11 MiB` の割引 − 32 MiB の載せ = **+21 MiB**（過渡） |
| pass 2（long1） | 7 | 23 MiB | `21115 - (21120-23) = -18 MiB` の割引 − 23 MiB = **+5 MiB**（過渡） |
| long2（定常） | 7 | 0 MiB | **`travels = plain - 18 MiB`（約 21097 of 21115 MiB / 0.085%）** |

畳んだ行 1 行あたりの payload 割引は low-rank rank-1 で約 2.2 MiB、masked（1/64）で 0.15 MiB 弱。基底と basis は 1 回だけ載せれば以降 0 なので、定常の削減は行数に比例する（`3b′` で `BITPLANE_SLICE` が加われれば 8 行ぶんへ増える）。

### 12.6 検証台帳（3b-3）

| ゲート | 実測 | 根拠 |
|---|---|---|
| Gate A C++ | `cpp_tests=42 pass=41 fail=1 build_diag_total=0`（`card_check_test` は GPU 要りの既知 fail） | `logs/tmp/s3f_gateA_cpp.txt` |
| Gate A 追加検査 | `l2_swap_plan_test` の 10d: マスクありで `delta == folded`・`fold_veto == 1`・`fold_unmatched == 0`、双方向の矛盾検知、マスク無しは従来の答え、定常 pass で `landing 0` かつ `travels < plain`（1 行ぶんの差分Exactly） | `engine/src/split/tools/l2_swap_plan_test.cpp` の 10d |
| Gate A Python | 9スイート 302 tests rc=0 | `logs/tmp/s3f_gateA_py.txt` |
| Gate B | `build_rc=0` / 警告 0 / 新規警告 0。`cuobjdump --dump-resource-usage -arch sm_75` を `logs/tmp/s2b3_res.txt`（7,516 行）と比較して **既存 3,539 シンボルの REG/STACK/SHARED/LOCAL 差分 0 行**、追加は `k_delta_apply` / `k_delta_apply_chan` の 2 件のみ（`REG:63 STACK:56` / `REG:64 STACK:0`、SHARED 520・LOCAL 0）。ELF は `sm_75 34 / sm_120 35 / sm_120a 1` | `logs/tmp/s3g_gateB.txt` / `s3g_syms_gone.txt`（0 行） |
| ビルド MD5 | `f2f1d7f01696db2f7e40c3bce18b0c47`（`build_sm75/src/split/strata-split-2`）。出荷 `engine/strata-split-2-sm75` は `6c8f612c3a638e9d2a78ba11ceab5890` のまま不変 | 同上 |
| ランナー検査 | `bash -n` OK / `--step3b --dry-run` = `PASS 27 / WARN 0 / FAIL 0` / `mock/mock_check.sh` = RC 0（30 関数実呼び・未定義変数 0・判定向き 92 件一致） | `logs/tmp/s3h_dryrun.txt` / mock サマリ |

---

## 13. Step 3b′: ビットプレーンへ単位を与えて 3 タグをそろえる（もう 1 列、印字の話も）

### 13.1 ① `l2pf: pass` に無かった 1 列（`logs/tmp/gatec_step1/run/20261222-164200` の唯一の FAIL）

実ログではエンジン実動作は全 8 pass で一致していた。Pass 2 と Pass 4 の
`no_line 10301 + not_smaller 1 + 畳み辞退 1 = whole 10303 == no_entry 10303` は正しく、
違っていたのは **印字だけ** だった。

| 見た場所 | 実ログが実際に答えていたこと | ランナーの期待 | 事故の形 |
|---|---|---|---|
| `l2pf: pass` 行 | `fold_declined` が印字されていない（`pf_pass_stats.hpp` の `carry_fold_veto` は立っていた） | `fold_swap_ledger` は 18 字段を読む | 1 列ずつ左へズレ、fold 行の `not_worth` が `fold_declined 合計` の座に座った |

直前の 3b-3 が `plan_swap()` へ渡した pass の畳みマスク（`l2_pf.cu:1697-1712`）は辞退件数を
`carry_fold_veto` として数え始めていたのに、`l2_pf.cu:1944` の printf がその 1 本を渡していなかった。
「印字を正として直す」ならパーサを 17 字段へ戻すことになるが、辞退は実在する会計なので **印字側へ足す** 方を選んだ。

- `l2_pf.cu:1944`: swap 句の末尾を `... base_mismatch %d landing %zu MiB fold_unmatched %d fold_declined %d)` へ（18 字段）
- `l2_pf.cu:1958-1960`: fold 行の末尾を `...: %d low-rank plus %d masked and %d bit-plane differences` へ（21 字段）。
  3 つの加算は 3 つの独立 kernel が応えるので、「どの kernel が何歩動か走ったか」を 1 行で答えさせる列でもある。

**ログの無い mock でも列ズレを落とす**。`--dry-run` では実印字を見ないため、パーサだけ先へ進む変更は
そのまま通ってしまう。`logs/tmp/gatec_step1/mock/printf_shape_check.py` は `l2_pf.cu` / `engine.cu` の
printf 書式リテラルを（隣接連結した形で）拾い、`fold_swap_ledger` / `foldsrc_counts` が末尾まで読む必須句
（anchor: `fold_unmatched %d fold_declined %d)` / `low-rank plus %d masked and %d bit-plane differences` /
`carry coefficients, %d carry masked channels and %d carry bit planes)`）を含む書式にだけサンプル行を
完全一致させる。`mock_check.sh` の `shape_print`（6 サンプル）がそれで、逆方向 — 印字から列が落ちた形 — を
`col_swap_old17`（18 → 17 列に縮む）と `col_fold_old0`（fold 行が 0 本になる）として検査する。

### 13.2 ② `BITPLANE_SLICE` には単位がなかった（3a で 3b′ へ回した論点）

2b の復号器は「set bit = 2^plane」という規約で重みへ戻していた（`src/delta_decode.hpp:136` の注記と
`bitplane_apply_row()`）。これは整数 split をそのまま slice した場合の規約で、重み 1e-2 台の行を unit 1 で
切った差分は量子 1 未満なので **0 に丸まる**。つまり unit 1 のまま方式 C で足すと、asset が一度も意味し
なかった数を出力へ足すことになる。3b′ はその単位を銀行の index の中へ書く、というだけの話である。

### 13.3 `.idx` の後方互換拡張（`scale` / `unit`）

| 項目 | 実装 | 規則 |
|---|---|---|
| 2 つの小数 | `src/bank128.hpp:690-691` の `delta.scale` / `delta.unit`（文字列） | どちらも**任意**。無い日は 2b の規約（scale 1 / unit 2^plane）で、Step 1 / Step 2 の `.idx`・manifest・`bank128` テスト・`naturalize` は 1 バイトも変わらない |
| 綴り | `bank128.hpp:603 j_float()`（`snprintf("%.9g")`） | index は cat して diff する文書で、crc は**本文テキスト**を見る。なので綴りは `j_float()` が書く形と同一でなければならない（`bank128.hpp:612 float_of_canonical_text()` が検査）。`2^-20` は `9.53674316e-07`（`9.5367432e-07` ではない） |
| 片方だけ | `bank128.hpp:897-908` | 「unit の無い scale」は単位を失った半分の数なので、推測せず拒否 |
| 値域 | 同上 | scale が 0・負・非有限は拒否（割る数が 0 の split は無い）、unit が 0・非有限も拒否（set bit が何も足さない平面は畳まない） |
| 相互整合 | `bank128.hpp:925-938` | `unit == scale × 2^plane`（plane 31 は符号）でなければならない。手編集された index はここで落ちる |
| RAW 銀行 | `bank128.hpp:748 / :938` | 量子化された float をそのまま載せる RAW 銀行に scale は付けない（付けたら事故の元なので書く側も読む側も拒否） |
| 書き手 | `src/bank_split.hpp` の `encode-delta` | `BITPLANE_SLICE` のときだけ `"scale"` を plan へ載せる。`LOWRANK_DELTA` / `ACTIVE_CHAN_DELTA` に scale は出ない |

fold 側の答えは「単位が言えていない plane は畳まない」である。bank を開いた境界で
`idx.delta.unit.empty()` を見て理由を 1 行言い、その行は従来どおり全行で運ぶ
（streamed 台帳は `src/engine.cu:2046`、帰化席は `src/engine.cu:2785`）。旧資産は無傷で、
`k_delta_apply_plane` は一度も走らない。

### 13.4 方式 C の算術（`src/delta_apply.hpp`）

- `DeltaPlaneTab{bits, unit, chans, ok}` — 1 set bit が足す値は `unit` だけ。`scale` は unit を決めるための数で、
  加算そのものには出てこない。bank 共有の meta row（basis / mask）を持たない唯一のタグなので、行の payload
  自体がテーブルである。
- `da_bit()` は `delta_decode.hpp:75 chan_get` と同じ bit 規約（byte `c/8` の bit `c%8`）を cubin 側で言い直した
  もの（host-only header を cubin が引きずらないため）。
- 幅の門は band の列ではなく **channel** である（`da_plane_wv_tile()` で `row_base + c < t.chans`）。自分の行より
  狭い row 用に切られた plane の残り byte が、行ったことのない channel の値として足されるのを防ぐ。
  2026-12-22 の実ログで channel `1642592` を非有限へしたのと同じ種類の「行をまたいだ読み」を、カーネル側で
  構造的に不允许にしている。
- `da_plane_row_token()`（fp32）は `k_delta_apply_plane` と**同じ tile / lane / fold** を歩く。テストが 2 つの別々の
  和を突き合わせることにならないためだ。`da_plane_row_token_f64()`（fp64）が RMSE / cos の基準側。

### 13.5 新規独立カーネル `k_delta_apply_plane`

- `src/delta_apply.cu:133`（本体）/ `:189`（`delta_apply_plane_launch()`）。純 FMA、Tensor Core 非依存、
  `x / bits / unit / out` をポインタで受けるステートレス ABI（将来のセッション別差分・`sm_70`・UMA・HIP に
  そのまま使える形）。非有限の `x` は `out` へ書かない（`bad` mark 側へ逃がす）。
- 配線は既存 stream `s.s5` のみ。`l2_pf.cu:2253`（`s.gu` / swiglu 前）と `l2_pf.cu:2258`（`s.part` / reduce 前）で、
  どちらも `s.fold_on && s.fold_plane_ln[l]` の門の中。**新規 CUDA stream 0・新規 event 0・CUDA Graph 非破壊**。
- 追加した device メモリは `DeltaPlaneTab` の `NL * NEXP` 個だけ（`l2_pf.cu` の fold 確保ブロック内、
  `FNX_PF_DELTA_FOLD=0` ではこのブロック自体に入らないので確保 0）。新規 pinned 0・mlock 増 0。
- Gate B（改訂基準）で既存 3,539 シンボルは 1 行も動かない。追加は `k_delta_apply` / `k_delta_apply_chan` /
  `k_delta_apply_plane` の 3 件だけで、`LOCAL:0`（スピル無し）を保つ。

### 13.6 台帳入口・fail-closed・会計

- `src/delta_fold.hpp:838 src_tag_ok()` が 3 タグすべて受理する（3b-1 が LOWRANK、3b-2 が ACTIVE、3b′ が
  BITPLANE）。plane の畳める／畳めないは tag では答えられないので、bank を開いた場所
  （`src/engine.cu:2041-2060`）で決める。`parse_src_line()` の白名单は unchanged（未知 key は即拒否）。
- `note_plane_row()`（`src/delta_fold.hpp:742`）が拒否する理由の一覧（すべて全行転送へフォールバックし、
  理由カウンタへ計上される）:
  | 条件 | 言い分 |
  |---|---|
  | bits が無い / digest が 16 hex でない | `a row was noted without its plane bits or without the 16 hex characters of a base digest` |
  | `plane_index` が 0..31 の外 | `plane N is outside the 0 to 31 an integer split has` |
  | bits 長が行幅と合わない | `... bytes of plane bits were offered for N channels ...: a plane cut for another width is another row's plane` |
  | `unit` が 0・非有限 | `this plane's unit is ...` |
  | 到達値 `|unit| x chans >= 1e30` | `the plane was cut at too large a scale`（float が載せられない範囲） |
  | `base_digest` が基底行表の値と違う | 基底解決の拒否（3b-1 と同じ門） |
- payload が全行より減らない plane は `Why::NotWorth` で辞退する（`entry_payload_bytes()`
  `src/delta_fold.hpp:823` が `delta_row_bytes(TagBitplaneSlice, ...)` を答える）。basis 枠
  （`FNX_PF_DELTA_FOLD_RANK` 上限 8 / `FNX_PF_DELTA_FOLD_MIB` 上限 256 clamp）超過は `Why::BasisOverCap`。
- 会計は 3b-3 のまま：`plan_swap()` は同じ pass の `fold_plan()` が畳んだ行だけを `delta` にする。plane が
  加わっても `swap delta == folded` は壊れない（`l2_swap_plan_test` の 10d が検査）。

### 13.7 3 タグがそろった状態と期待削減（実 asset の実数）

expert 行は 4,915,200 通道 / 量子化後 2,662,400 B（`plans/geometry.json` の `row_wide_bytes`）。

| タグ | 1 行が運ぶ payload | 1 行 1 pass あたり削減 | Run 8b 台帳での行数 |
|---|---|---|---|
| `LOWRANK_DELTA`（rank 1・payload 8 B） | 係数 8 B（basis は bank 共有で初回 landing） | **2.540 MiB** | 3 行（504 / 506 / 510） |
| `ACTIVE_CHAN_DELTA`（薄い 1/64・active 76,800） | 307,200 B | **2.246 MiB** | 3 行（505 / 507 / 511） |
| `BITPLANE_SLICE`（1 平面 = chans bit） | 614,400 B | **1.953 MiB** | 1 行（509） |
| `ACTIVE_CHAN_DELTA`（濃い 1/7・active 702,172） | 2,808,688 B（行より 146,288 B 大きい） | 畳まない（`not_worth`） | 1 行（508） |

定常 pass（`new 0` / `landing 0 MiB`）での期待は **約 16.3 MiB / streamed pass**（`travels = plain - 16.3 MiB`）、
`folded 7 / not_worth 1`、タグ内訳は `low-rank 3 / masked 3 / bit-plane 1`。初回 pass には基底 7 行ぶん・basis・
mask・plane bits の初載せ（landing）が同じ pass に課金されるので、過渡 pass が `plain` を上回るのは仕様
（3b-3 の long1 / long2 2 本で測る）。

### 13.8 3b′ で解消する境界

- 11.7 の「`BITPLANE_SLICE` は畳まない」はここで解消する。畳まない残りはいない（`BITPLANE_SLICE` の
  旧 index ＝ unit の無い銀行と、濃い ACTIVE の `not_worth` だけ）。
- 3c（カード側 fold）へ残る論点は 3b′ では変わらない: ここで増えたのは **host 側台帳と独立 kernel** までで、
  stream slot を埋める copy は従来どおり host が握っている。

### 13.9 検証台帳（3b′）

| ゲート | 実測 | 根拠 |
|---|---|---|
| Gate A C++ | `cpp_tests=42 pass=41 fail=1 build_diag_total=0`（`card_check_test` は GPU 要りの既知 fail） | `logs/tmp/s3f_gateA_cpp.txt` |
| Gate A 追加検査（index） | `bank128_delta_test: ok (0 failures)`。`scale` 付き plan の受理・綴りは `j_float()` の canonical 形のみ（`0.06250` は拒否）・crc が本文テキストで生きること・fold 後整数 = 差分 / 量子 の一致、`LOWRANK_DELTA` / `ACTIVE_CHAN_DELTA` への scale 混入拒否、index 側の契約拒否 10 件（片方だけ / 非 canonical / nan / 量子 0 / unit 0 / `unit != scale x plane` / RAW への scale） | `engine/src/split/tools/bank128_delta_test.cpp` |
| Gate A 追加検査（fold） | `delta_fold_parity: 400 checks, 0 failures`。plane の fp32 = カーネルと同じ tile / lane / fold、fp64 oracle（= `delta_decode` の規約）との RMSE / cos、同一台帳 2 回で同一値、f16 行、行窓の locality（行 probe をまたいでも値が移らない）、自分の行より狭い plane の width 門、拒否（幅不一致 / bits 無し / plane -1・32 / unit 0・NaN・inf / 到達値 over / 32 桁 digest / unnamed base / 台帳外）、拒否後も行は無傷、3 タグ混在 src と `GGUF_ROW` / `RAW` / `SAFETENSORS_TENSOR` の tag 拒否、`not_worth` の plane、`forget_row` の隔離、pass 統計の 3 タグ列 | `engine/src/split/tools/delta_fold_parity_test.cpp` |
| Gate A 追加検査（会計） | `l2_swap_plan_test: ok (0 failures)`（3b-3 の 10d: 同じ pass の畳みと `swap delta` の一致、双方向 `fold_unmatched`） | `engine/src/split/tools/l2_swap_plan_test.cpp` |
| Gate A Python | 9 スイート 302 tests、`rc=0` x 9（1 スイートに skip 1 件）、suites_failed=0 | `logs/tmp/s3f_py_all.log` / `s3f_gateA_py.txt` |
| Gate B | `build_rc=0` / 警告 0 / 新規警告 0。`cuobjdump --dump-resource-usage -arch sm_75` を `logs/tmp/s2b3_res.txt`（7,516 行）と比較して差分は**追加 17 行・削除 0 行**、既存 3,539 シンボルの REG/STACK/SHARED/LOCAL 差分 0 行。追加は `k_delta_apply` / `k_delta_apply_chan` / `k_delta_apply_plane` の 3 件だけ（`REG:63 STACK:56 SHARED:520 LOCAL:0` x1、`REG:64 STACK:0 SHARED:520 LOCAL:0` x2）。ELF は `sm_75 34 / sm_120 35 / sm_120a 1` | `logs/tmp/s3i_gateB.txt` / `s3i_res_diff.txt` |
| ビルド MD5 | `7eb606540e4b51cf0e62c7dc9229582f`（`build_sm75/src/split/strata-split-2`）。出荷 `engine/strata-split-2-sm75` は `6c8f612c3a638e9d2a78ba11ceab5890` のまま不変 | 同上 |
| ランナー検査 | `bash -n` OK / `--step3b --dry-run` = `PASS 27 / WARN 0 / FAIL 0` / `mock/mock_check.sh` = RC 0（30 関数実呼び・未定義変数 0・判定向き 98 件一致。うち 6 件が 13.1 の印字形状と列数検査） | `logs/tmp/s3ip/dry3b_final.txt` / mock サマリ |
| アセット側（repo 外） | `make_step2_assets.py` は `BITPLANE_SLICE` の plan へ `scale=9.53674316e-07`（`2^-20` の canonical 綴り）を出し、差分値を `1.0 + scale`（量子 1 未満なので plane 0 の bit が実際に立つ位置）へ、`gatec-s2-plane-0000` を fold 台帳の cycle へ追加。`check_inputs.py` も同じ契約をミラー。旧 `bank_split` CLI は `scale` キーを拒否するので、3b′ の CLI へ更新した | `logs/tmp/gatec_step1/make_step2_assets.py:45,122,146,193,200` / `check_inputs.py` |
