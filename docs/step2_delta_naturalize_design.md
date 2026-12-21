# Step 2 設計書：差分バンク（delta bank）による L2→L1 帰化と OCuLink 差分スワップ

Step 1 は 128 MiB バンクという単一の単位を、母艦 L2・外部モデル・蒸留・教師まで共通の台帳で扱えるようにした。
Step 2 が埋めるのは、Step 1 が「-slot だけ予約しておいた」三つの `format_tag` である
（`engine/src/split/src/bank128.hpp:64-66`）。slot の中身が埋まらない限り、蒸留の成果物は必ず
**母艦の行を丸ごと**書き直すことになり、L2→L1 の帰化も OCuLink の転送量も、差分が得られるはずの利得を
1 バイトも受け取れない。

本設計の中心は次の一点に集約される。**差分はそれ単体では意味を持たない。だから差分バンクは
「どの行へ乗る差分なのか」を自分の検値として持つ**（`base_digest`）。載せる先を名乗れない差分は
モデルの縮小版ではなく、ただの第二のモデルである。

## 0. 確定方針（ユーザー回答 5 点）

### 0.1 差分の生成者は Strata 側 CLI

`bank_split encode-delta <plan.json> [--dry-run]`（`engine/src/split/tools/bank_split_main.cpp:180`、
dispatch は `:343-359`、usage は `:310`）。`xmoe_rw` 側（`jit_synthesis.py` 等）は非接触のまま据え置き、
蒸留が書き出す差分テンソルを **読み取る側だけ** Strata が担う。生成ロジックを二箇所に置かない。

### 0.2 合成・再量子化は 1 行単位のホスト逐次

`合成 → 再量子化 → カードスライス → 即解放` を 1 行ずつ回す。22〜25 バンクを一括展開して
「まとめて直してから載せる」やり方は禁止する（56 GiB 実用枠と `VmSwap ≈ 0` 規律のため）。
エンコーダ側はすでにこの規律で書かれている。1 バンク分の差分ブロックだけをメモリに載せ
（`MemRows`、`engine/src/split/src/bank_split.hpp:1832`）、ブロックの上限は 1 GiB
（`DELTA_BLOCK_BYTES_MAX`、`:1506`、超過は `:2244-2249` で明示拒否）。
カード側カーネル（`sm_75`）は Step 2 でも変更しない。**合成はホストの 1 行ループで起きる。**

### 0.3 精度と Gate 基準

- Gate A（机上・数学的忠実度）で厳密に検証するもの:
  完全ゼロ差分の往復（bit 一致）、低ランク近似の RMSE / cos 類似度、活性チャネル配置の bit 一致、
  32 プレイン再構成が元の整数へ戻る事、行ごとの CRC-64/XZ、`base_digest` の二路一致。
- Gate C（dev 8002 実機・Step 2b/2c）は **`det_sanity` ＋ `det_soft_cmp`（near-tie 許容）** とする。
  差分を載せた系と載せない系の生成が 1 ULP で分岐することは想定内であり、sha 一致を要求しない
  （Step 1 Gate C でも greedy 1-ULP 分岐は実測済み）。要求するのは
  **速度改善・Xid 0・`VmSwap` 非増・本番 8010 の自動復旧**。

### 0.4 L5（HDD）安全弁

カタログ走査・入力解決の時点で未完拡張子を自動除外し、multi-part の片欠損は **破損処理せず明示拒否**する。
`incomplete_leaf()`（`:704`、`.crdownload` / `.part` / `.tmp` など末尾 8 種）、
`shard_leaf()` / `shard_set_complete()`（`:726` / `:754`、`*-NNNNN-of-MMMMM` の組が揃っているか）、
`input_guard()`（`:797`）を `split` / `promote` / `encode-delta` の入力解決へ配線した。
メッセージは「何も切らず、何も消さなかった」ことを必ず言い添える（`:786-790`）。
ツールが片付けたくなるのは自然だが、**ダウンロード中のファイルを消す道具は再ダウンロードを呼ぶ**。
ホットパス側の L5 遮断は Step 1c 済みで、`DecodeHot` / `PrefillBatch` とも全面拒否
（`engine/src/split/src/tier_catalog.hpp:116` / `:121`）。

### 0.5 `sm_70`（Volta）は本ブランチの範囲外

V100 実機と CUDA 12.9 の導入時に別ブランチで着手する。Step 2 のどの Gate にも `sm_70` を条件として含めない。

## 1. 三つの `format_tag` が載せるもの（ペイロード仕様）

### 1.1 共通の不変条件

1. **バンクに自前のヘッダはない。** 128 MiB のペイロードは行を隙間なく並べ、末尾をゼロで埋めたもので、
   インデックスこそがヘッダである（`bank128.hpp:1601-1700`、要点は `bank_split.hpp:1486-1488`）。
   だから自己記述は **行として** 運ぶ。それがメタ行の定義であり、三 tag のうち二つがそれを使う。
2. **行が自分の検値を持つ**（`bank128.hpp:699-706`）。基底ベクトル 1 本の破損は、2 時間後にその層を読んだ
   者がではなく、それを含む行が捕まえる。
3. **行の幅は 8 バイトへ切り上げる**（`DELTA_ALIGN`、`:1500`、`delta_round8`、`:1510`）。行内の float は
   自然整列し、行末の pad バイトはゼロで、その pad も行の検値へ含まれる。幅が動けば crc が動く。
4. **delta record は index 側に載る**（`bank128.hpp:699-712` に書き出され、`:824-845` で検証される）。
   `kind`（自分の `format_tag` と一致しなければならない）・`base_digest`（16 桁 hex）・`rank`・
   `plane_index`・`chan_mask_off` の五つで、delta でないバンクが record を持つことは拒否される
   （`bank128.hpp:843-846`）。**delta でないのに record を持つ**でも、**delta なのに record が無い**でもなく、
   読み手が誤読するほうで落ちる。
5. **モデルが名乗れる行 id とメタ行 id は住み分け**る。メタ行は
   `DELTA_META_ROW_ID0 + first_bank_index + bank_index`（`:1497`、`:2366`）で、
   `BaseRef::check()` は基底行 id がこの帯へ入ること自体を拒否する（`:1631-1634`）。

### 1.2 `LOWRANK_DELTA` — 行の座標と、その居場所となる基底

| 項目 | 内容 |
| --- | --- |
| 行 | `rank` 個の float32 座標。`row_bytes = round8(rank*4)`（`delta_row_bytes`、`:1723-1726`）。行 id は基底の行 id そのもの |
| メタ行 | `rank` × `chans` の float32 基底（正規直交・単位ノルム）。`meta_bytes = round8(rank*chans*4)`（`delta_meta_bytes`、`:1735-1738`）。**同じバンクの末尾**に座る |
| record | `kind="LOWRANK_DELTA"`, `rank=plan.rank`, `base_digest`, `plane_index=0`, `chan_mask_off=0`（`:2403-2409`） |
| 合成 | `out[c] = Σ_j coef[j] * basis[j*chans + c]`（`lowrank_compose_row`、`:1518`）。**基底を fetch しない**で自己完結する。1 バンク借りればその行は再構成できる |

適合は冪乗反復（`lowrank_fit`、`:1775`）で、乱数を用いない。開始ベクトルは
`floor((j+0.5)*chans/rank)` と決定的に選ばれ（`:1782-1786`）、正規直交化は double で 3 通（`:1746`）。
**差分が完全ゼロのとき特別扱いしない**: 方向が見つからず（`zero_block`、`:1800`）基底は開始位置に留まり、
全座標がゼロになり、合成は bit でゼロを返す。ゼロを「学習しすぎた成果物」として載せても基底行が bit で
戻ることを、Gate A は実際にバンクを切って検証する。

`rank` の上限は 64（`DELTA_RANK_MAX`、`:1498`）で、`rank > chans` は「行より広い基底」として拒否される
（`:2104-2112`）。行より広い基底は行そのものなので、差分ではなく重みである。

### 1.3 `ACTIVE_CHAN_DELTA` — 差分が実際に触れた列だけ

| 項目 | 内容 |
| --- | --- |
| 行 | 活性チャネルを **チャネル番号の昇順**に詰めた float32。`row_bytes = round8(active*4)`（`:1727`） |
| メタ行 | `(chans+7)/8` バイトのビットマスク（`meta_bytes`、`:1738`）。**同じバンクの末尾**に座り、`record.chan_mask_off` はそのメタ行のペイロード内オフセット（`rows * row_bytes`、`:2409`） |
| record | `kind="ACTIVE_CHAN_DELTA"`, `rank=0`, `plane_index=0`, `chan_mask_off`, `base_digest` |
| 合成 | 配置のみ（`active_chan_compose_row`、`:1528`）。演算が無いので **bit 一致** |

マスクは plan が約束せず、**差分自身から読み出す**（`delta_shape` の 1 周、`:2195-2219`）。触れていない列を
載せてもよく、触れた列を落とすと答えが間違るからで、1 周は「全列が埋まった時点で打ち切る」
（46 GiB を二回読まない）。マスクは **plan 全域で単一**であり、各バンクのメタ行へ同じものが書かれる
（行幅がバンク間で一定であるために必要）。だから 1 バンクを持っていれば、各行の float がどの列かを
外部の台帳なしに言える。

差分が全チャネルゼロなら拒否（`:2221-2225`）。ゼロの活性差分は行に 1 バイトも入れず、
「ゼロである行」をリースとして空扱うより拒否のほうが安い。

### 1.4 `BITPLANE_SLICE` — 階層ビットプレーンの 1 面

| 項目 | 内容 |
| --- | --- |
| 行 | `ceil(chans/8)` バイト。チャネル c の bit は「差分を nearest-integer 丸めした整数」の `plane_index` ビット（`:2345-2358`）。`row_bytes = round8(ceil(chans/8))`（`:1728`） |
| メタ行 | **無し**（`delta_meta_bytes` は 0 を返す、`:1740`）。面番号はすでに index の字段なので、空のメタ行は席だけ取って何も答えらない（`bank128.hpp:781` のゼロ長行拒否と同じ理由） |
| record | `kind="BITPLANE_SLICE"`, `plane_index = plan.plane_index`（0..31）、`rank=0`, `chan_mask_off=0` |
| 復元 | 32 面を `bitplane_apply_row`（`:1535`）で 1 つの unsigned int アキュムレータへ畳む。符号は 2 の補数の規約で戻す（Gate A は負値込みで 32 面を往復させる） |

`int32` に収まらない値はエンコード時点で拒否（`:2349-2357`）。**分数は載せられない**（整数の各平面だけを
運ぶため）。小数成分まで必要なら `LOWRANK_DELTA` 側の仕事であり、この tag は量子化された整数の差分
（ビットプレーン差分スワップ）のための予約である。

### 1.5 `base_digest` の畳み込み順（基底の身分証明書）

`base_digest()`（`:1876`）は次の順で CRC-64/XZ を畳む。数値は 8 バイト little-endian（`fold_num`、`:1545`）、
文字列はそのまま（`fold_text`、`:1550`）。

1. 固定文言 `"strata-bank128-base-v1"`（`:1898`）
2. `path_knob`（`${NAME}` または `${NAME}/相対path`。解決前 **名前**を畳む。実パスを畳むと、同じ基底が
   マシンごと別物になる）
3. `payload_off`, `row_bytes`, `first_row`, `count`（`:1899-1902`）
4. 行の昇順で `(row id, row bytes, row crc)`（flat 路 `:1959-1961` / idx 路 `:1934-1936`）。
   行 crc はバイト列への crc64_xz（シード 0）で、これはバンクの index が行について書き写す検値と同一
   （`bank128.hpp:1786` 近傍）。

だから **同じバイトが動かない限り、時刻が動いても基底は同じ基底**で、**1 バイト動けば基底は別人**になる。
`mtime` を信用しない設計はこれによって成立している（Step 1 の invalidation と同じ方向）。

畳む道は二本あり、**同じ答えを返すことを Gate A が実測する**:

- flat 路: 未 index の 1 ファイルの範囲。行を読み、crc をここで畳む（`:1939-1965`）。
- idx 路: 基底がバンクとして分解済み。その `.idx` がすでに書き写した行検値を信用し、128 MiB を読み直さない
  （`:1905-1938`）。index を名指しした場合はその行表が **途切れのない昇順の続き**であること、行幅、
  `dtype` が plan と一致することも要求する（`:1918-1933`）。

二路が食い違う典型は「ファイルは動いたが index の検値が古い」であり、**index を信用する路だけが拒否する**
べきではない（ファイルの今の bytes が真実）。この非対称も Gate A が両側から叩く。

## 2. `graduates.txt` の拡張契約（`quant=` / `base=`）

### 2.1 現行のキー辞書とその境界（Step 2a 時点）

`layer`, `expert`, `row`, `gen`, `crc64`, `seat`, `organ`, `quant`, `gate`, `bank`, `tag` の 11 キー
（`engine/src/split/src/l2_naturalize.hpp:134-152`）。未知キーは黙って無視せず拒否する
（`:153-157`）—「無視されたキーは、誰かが設定したつもりになった規則」である。

現在 `tag=` は三つの delta 名を **パース段階で拒否**する（`:144-152`、
`tag_reserved_name`）。Step 1d の Gate C で `tag=LOWRANK_DELTA` の 1 行が落ちたのはこれで、
これは仕様どおりの動作だった。

### 2.2 Step 2b で開く境界

- `tag=` の三 delta 名を **パースでは通し**、計画段階で判定する。判定関数は既にある
  （`organ_is_delta`、`:216`）し、拒否文も一枚で済むようにしてある（`delta_refusal`、`:219-224`）。
  つまり 2b の変更は「辞書を開く」ことであって、拒否の骨格を新設しない。
- 新規キー `base=`: 差分が **どの基底行へ乗るか** を名乗る。値は `bank=` と同じ解決
  （`${NAME}` または `${NAME}/相対path`）。解決した資産の `.idx` が delta record を持ち、
  `record.base_digest` と **今から載せようとする行の `base_digest`** が一致することを持って着席。
  不一致は「席を着けない」で終わり、部分書込みは起きない。
- `quant=` の意味を確定する。現状は比較するだけで解釈しない（`:141`、`Organ::quant_target` `:82`）。
  2b では **合成後にどの量子名へ切り直すか** を意味づけ、カードの席が持つ dtype と突き合わせる
  （不一致は organ を拒否）。空は「delta の dtype がそのまま通る」（Step 2a で言えば `f32`）。

### 2.3 帰化の順序とロールバック（Step 1d から変えないもの）

Step 1d が確立した `armed → done`、稼働中 0 席ガード、静止境界（カード stream 同期済み・CUDA Graph 非破壊・
Xid 13 防止）書込み、および復元順序の決定性はそのまま引き継ぐ。delta 着席はこの順序に
**「合成 → 再量子化 → 検値照合」** の一段を差し込むだけで、合成が失敗した場合は 1d のロールバック
（元の L1 席へ戻す）がそのまま効く位置に置く。**合成の失敗をカード上で気づかせる**設計は取らない
（graph の下の誤答は最も高い種類の誤答である）。

TP=2 の見方も 1d から変えない。1 行は両カードの slice を **カード順に連結したものと 1 とおり**に決まり
（`l2_naturalize.hpp:17`、`:21`、`:225-235`）、合成は連結行の上で起きる。差分をカード側で足してから
slice する順にすると、両カードで和が一致しなくなる。

## 3. フェーズ分割

### 3.1 Step 2a（本コミット）: 差分を **切れる** ようにする

- 変更: `engine/src/split/src/bank_split.hpp`（delta 部一式と L5 安全弁）、
  `engine/src/split/tools/bank_split_main.cpp`（`encode-delta`）、
  `engine/src/split/tools/bank128_delta_test.cpp`（新設）、`engine/src/split/CMakeLists.txt`（テスト登録）。
- **`.cu` は非変更**。ランタイムのパスは 1 バイトも動かない。新規ノブは無い（`encode-delta` は机の道具であり、
  起動時動作に現れない）。
- 到達点: 三 tag の `.bank128` / `.idx` / `.manifest` が **既存の検証を 1 カ所も変更せず**通る
  （`bank128.hpp:699` の index 検査と `:824` の delta 条項）。**実デコードはまだ動かない**（意図した境界）。

### 3.2 Step 2b: 差分を **載せられる** ようにする（ホスト合成・既定 OFF）

- 新規ノブ `FNX_L2_NAT_DELTA=0`（既定 OFF で Step 1d の帰化と 1 バイト同一）。
- `graduates.txt` の `tag=` 三 delta 受付と `base=` 追加（2.2）。
- 合成・再量子化の 1 行ホスト逐次（0.2）。`lowrank_compose_row` / `active_chan_compose_row` /
  `bitplane_apply_row`（`:1518` / `:1528` / `:1535`）は 2a で既に本物として書かれており、
  2b はこれを **読む側** に載せるだけ。
- 読みは既存の `bank128` リーダ（`expert_fill` の `BANK128` 分岐、Step 1c）を使う。差分行も基底行も
  同じ lease 契約の下で、行単位で取得・解放する。
- 停止条件: 基底解決失敗・digest 不一致・合成後の再量子化名が席と不一致・静止境界が取れない —
  いずれも organ を拒否し、席は 1 つも動かない。

#### 3.2.1 Step 2b 実装完了（本コミット・as-built）

3.2 は 2a 時点の計画なので、実装で動いた場所を先に書く。合成 3 関数は `bank_split.hpp:1518` / `:1528` /
`:1535` から **`delta_decode.hpp:88` / `:98` / `:105`** へ移った（`bank_split.hpp` 側は using alias で
旧名を残す）。切った差分と載せ戻る差分が同じ畳み込みを共有しなければならないためで、`base_fold_*` と
`base_digest_of_index()`（`delta_decode.hpp:181`）も同じ理由でこちらへ出した。1.1 と 3.1 の実行番号は
そのままだが、合成を読んでいる行番号は 2b 以降ここである。

- ノブ `FNX_L2_NAT_DELTA` は既定 OFF・起動時に 1 回だけ読む。`l2_naturalize.hpp:289` の `knob_says` は
  文字列 `"1"` のみを true とし、`:303` の `delta_on()` がそれを返す。OFF のときの拒否文は Step 1 の
  `engine.cu:2024`（commit 96371d5c8）から 1 文字も変えていない（いま `engine.cu:2091-2094`）。台帳側の
  拒否文は `l2_naturalize.hpp:223` の `delta_refusal()` の 1 枚で、全文一致をテストに固定した。
- 辞書 `base=`（`l2_naturalize.hpp:148`、解決は `bank=` と同じ `bank128::resolve_ref`）。delta タグは
  `base=` を必須とし（`engine.cu:2098-2104`）、解決した基底資産の `.idx` から `base_digest_of_index()` を
  作って差分側の `base_digest` と突き合わせる（`engine.cu:2170`）。flat 路（母艦 GGUF 直読）か idx 路
  （分解済み `.bank128`）かは 6 の判断ではなく **台帳が 1 行ごとに名乗る**（`resolve_ref` が両方を通す）。
- `quant=` は行の検値名との比較（`engine.cu:2132-2135`）に加えて、**合成後の再量子化先が席が実際に持つ
  2 dtype のどちらかであること**を要求する（`engine.cu:2249-2258`）。席が持たない名を頼んだ場合は
  存在しない重量でその層が答えることになるので、こちらは拒否側である。
- 1 行ずつの合成: `engine.cu:2336` の `stage_row` が基底行を `read_row` で、差分行を `read_row_raw`
  （`bank128.hpp:1319` / `:1383`）で読み、`delta_decode.hpp:364` の `decode_row` へ渡す。解いた行は
  1 席ぶんだけを確保し、席へ写したその場で捨てる（0.2 の一括展開禁止の規律）。
- ggml 橋渡しは `ds4_gg_cpu.cpp:287`（`gg_type_name`）/ `:292`（`gg_row_to_f32`）/ `:302`
  （`gg_row_bytes`）/ `:309`（`gg_quant_row`）。imatrix を要求する型と block に割り切れない値数は err 付き
  で拒否する。ggml を含まないビルドでは `:362-365` の同一シンボルが false / 0 を返すだけで不変。
- `__global__` / `__device__` は 1 つも増やしていない（`engine.cu` の変更は host 制御のみ）。Gate B 実測:
  増分ビルド RC=0・`build_warning_lines=0`・`cuobjdump --dump-resource-usage -arch sm_75` 差分 0 行
  （7,516 行一致）・ELF `sm_75 33` / `sm_120 34` 不変。
- 精度（Gate A 実測）: 3 タグのラウンドトリップで RMSE 4e-8 / cos 1.0（ゼロ差分は基底バイトの恒等一致）、
  CRC-64/XZ 一致、`rank=0`・範囲外 `chan_mask_off`・負 `plane_index`・不正 `base_digest`・未完
  `.crdownload`・multi-part 片欠損を明示拒否。BITPLANE は plane 31 が `-2^31` で、面の差分を基底へは
  乗せない（32 面の合計が 2 の補数の差分になることをケースで固定）。
- **幅の契約（Gate C 実測後に確定した 1 とおり）**: 席が持つ幅は **基底行の幅**である。`engine.cu:2147-2162` は
  delta 行に対して `seat_bytes = brow->bytes`（基底 `.idx` の行表）を席幅に使い、差分自身の幅は
  `nr.delta_bytes` として **読込専用にもう 1 列**保持する（`ACTIVE_CHAN_DELTA` の自前 72 B や plane 1 面は
  席の幅にならない）。ただし **1 行の中身は「カード順に連結した行」ではない**: 実 bank128 の wide 行は
  `gate` 512 行 → `up` 512 行 → `down` 行を **3 段すべて FF 全幅で**並べた 2,662,400 B
  （4,915,200 ch）で、カードの席はその **3 段それぞれを自分の `ff0..ff1` で割ったスライス**である
  （`l2_naturalize.hpp:331` の `wide_geometry()` と `:444` の `gather_card()`）。
  2b 初版は `l2_naturalize.hpp:250` の `row_slices(seat_bytes, …)` でカード幅ぶんを先頭から切り、カード 0 の
  `down` 段が `up` 段の IQ4_XS 領域を IQ4_NL で読む重ね置きをした（総和は一致するため検値では静か）。
  Gate C の Run 5b で channel 1,642,592 が非有限になり、席を書かない拒否としてsurface化した（5.1 参照）。
- `quant=` の実地: Gate C 用資産は母艦と同じ **`iq4_xs`**（`logs/tmp/gatec_step1/plans/graduates_step2.txt` の
  4 行すべて）。名前は行の quant 名（`engine.cu:2131-2136`）と席が実際に持つ 2 dtype（`:2249-2258`）の
  両方へ照合されるので、母艦席が持たない型を名乗った差分は stage 前に落ちる。
- `[High]` 実機裏取り: 上記の幅契約と席順の自己整合は机で証明済みだが、生成一致は Gate C の `det_soft_cmp`
  で裏取って初めて確定する（1.1 の 6 と同じ境界）。

##### 3.2.2 Gate C 実測 FAIL 2 件の根治（2b-fix・同一コミット）

dev 8002 の `--step2` 実測（`logs/tmp/gatec_step1/run/20261221-134316`）で FAIL 3 件が出た。内訳は
実バグ 2 件と判定の不整合 1 件で、`det_run1_vs_prod`（既知の greedy 1-ULP near-tie）以外は本節の通り直す。

- **真因 1: wide 行のカード分割を重ね置きしていた（`FAIL s2on_no_refusal`）**。Run 5b の
  `s2on/strata-tp.log` は `gatec-s2-plane-l47r503: the delta leaves channel 1642592 a value no seat can hold`
  を出し、`BITPLANE_SLICE` だけが 12 行（他 3 種は 13 行）で切れていた。行数差は正常（BITPLANE には
  meta row が無い）で、壊れていたのは合成側のみ。上書き直後の **3 段契約**（3.2.1 の幅の契約）へ直し、
  合成後の wide 行から `gather_card()` でカード席を切って載せる。NaN を弾くガード
  （`delta_decode.hpp:505-510`）は緩めていない。**機上の裏付け**: `bank128_delta_test.cpp` の wide ケースが
  実チャネル幅（1,642,592 付近を含む 4,915,200 ch）で 3 タグの往復と有限性を通す。
- **真因 2: 拒否理由が黙り、done 行の内訳が二重計上されていた（`FAIL s2bad_digest` / `s2bad_one_seat` 偽 PASS）**。
  旧実装は `nr.why` を立てるだけで organ 単位に印字せず、`done` 行は「終身の累計」と「最終 1 pass の結果」を
  まぜて出していた。Run 5b は `done: 1 of 4 … 3 organ(s) already answered from one`、Run 5c は
  `0 hold / 2 already answered` と読み、base を差し替えた席の digest 拒否が聚合から消えていた。
  直した契約は 3 点:
  1. **organ 毎の終身判定**を持つ（`l2_naturalize.hpp:577-581` の `verdict[]` と `Plan.outcome`（`:615`））。
     `OUT_SEATED` は書き換えず、`OUT_HELD` / `OUT_NO_ROOM` / `OUT_REFUSED` だけを確定させる。
  2. **拒否は organ ごとに 1 文、必ず声に出す**（`engine.cu:2374-2400`）。16 件まで実体、残りは
     `the other %d refused organ(s) say the same and are not repeated`。`base_digest` 不一致は
     `was learned on a base that folds …`（`engine.cu:2249`）、席が非有限値を拒否するのは
     `… and its seat stays empty`（`engine.cu:2388-2392`）で、 runner は **両方を含む行**だけを digest 拒否として数える。
  3. **`done` 行は 4 数**（`engine.cu:2637-2641`）: 実着席 / 既存席で回答 / 席が出ない / **このビルドが拒否**。
     既存席で回答した organ は `… already answers from the cards' own seats: nothing moves`
     （`engine.cu:2417-2433`）で 1 席ぶん印字される。ランナーの `nat_done_counts()` は 5 フィールド
     （held / answered / no room / refused / done 行）で読む。
- **維持した文言**: `this build seats whole rows` と `waiting on a Step 2 decoder`（`FNX_L2_NAT_DELTA=0` の
  Run 4 互換）、`armed` 定型、`none of the N organ(s) can be seated by this build`。新規の印字は追加のみ。
- **席の選び方（Run 5p）**: layer 47 の experts 500..503 のうち 501 / 502 は既存 L1 席が埋めており、
  差分 4 席がそこへ重なると復号が 1 回も通らない（`OUT_HELD` で即回答）。そこで Run 5p が基底 12 行を
  `GGUF_ROW` で先に着席させ、**カードが応えなかった行だけ**を `pick_free_seats.py` で選んで差分席へ結び直す
  （詳細は 5.1）。

### 3.3 Step 2c: **差分で運ぶ**（OCuLink 差分スワップ）

L2→L1 の昇格、および L1 が持たない行の埋め合わせを、**行の再送ではなく差分で**送る経路。
128 MiB バンクのペイロード種別フィールド（1.1 の 4）がそのまま配送単位の識別になるため、
ヘッダ拡張は不要である（Step 1 設計 4.2 の予約口がここで回収される）。

**本節は as-built**。2c が実装したのは **計画と帳簿**（`l2_evac_book.hpp` の台帳 + `l2_pf.cu` /
`l2_banks.cu` / `engine.cu` の読み書き口）。今日実測で動くのは **read-ahead（SSD/L3 側）の削減とカウンタ**
だけであり、**OCuLink の「行 → payload」置換自体は Step 3 のカード側 fold kernel 実装時の上限値**になる
（3.3.4。ここを盛ると、実測できない利得を約束ことになる）。

#### 3.3.1 ノブ契約（すべて既定 OFF）

| ノブ | 既定 | 意味 |
| --- | --- | --- |
| `FNX_PF_DELTA_SWAP` | `0` | 差分スワップ計画の総开关。OFF は既存の Prefill・L2 スワップ・Step 1/2b の挙動を 1 バイトも変えない |
| `FNX_PF_DELTA_SWAP_ROWS` | `32`（1..4096） | 1 バースト枠へ載せる差分行数の上限。`pf_delta_burst_rows()`（`l2_evac_book.hpp:755-764`）が clamp し、0 は 32 へ戻る |
| `FNX_PF_DELTA_SWAP_MIB` | `64`（0 = 無制限） | 1 バースト枠の差分合計 MiB 上限。`plan_swap()`（`:585-632`）は上限を越えた行を **trim せず skip** する |

いずれも `env_safe()`（`l2_evac_book.hpp:728`）で読む。`l2_bank_class.hpp:119` と同じ安全読みで、
不正値・負値は既定へ落ちる。差分台帳は 1a の退避メタブックとは **別台帳**なので `FNX_L2_BOOK=0` でも動く。

#### 3.3.2 差分台帳（`Ledger`）と 6 種の拒否

- 行索引は **扁平 `layer * NEXP + expert`**（48 × 512 = 24,576）。`engine.cu` / `l2_pf.cu` / `l2_banks.cu`
  の全経路が同一索引を使う（2b の `delta_decode` と同じ）。
- `Ledger`（`l2_evac_book.hpp:441-660`）は 1 席あたり **差分 1 行**と **現在そこで答えている基底 1 行**を持つ。
  書き手は 2 箇所だけ:
  - `engine.cu:2386-2400` — 帰化の静止境界で `note_delta`。base 検値・tag・payload 幅・行幅を記録する。
    基底行そのものは「自分を基底として」record するので、次世代の差分に照合先が残る。
  - `engine.cu:2627-2641` — 着席した席の実体を `note_held`。delta 席は `base_hex`、全行席は `land_hex`。
- 読み手は 3 箇所:
  - `l2_pf.cu:1131-1168` — 層境界で `held_keys()` + `plan_swap()` を 1 回。cap 0 は「この pass は全部」。
  - `l2_banks.cu:1173-1194` — read-ahead から「基底を既に持っていて差分で戻せる行」の file span を落とす。
    前提 guard は `:1144` の `book_on()`。
  - `l2_banks.cu:1937-1943` — demote でメタブックを採寸する日と同じ日に台帳を採寸する。**clear はしない**
    （「行が何で出来ているか」は帰化の属性であって、席の位置ではない）。
- `resolve()`（`:548-583`）は 3 値（`Carry`: `:322-336`）。差分が使えないときは必ず **`Whole`**、
  つまり「このスイッチが存在しなかった run と同じ答え」になる。理由 6 種はすべて counted
  （`Why`: `:337-345` / 印字名 `name_of(Why)`: `:346-356`）:
  `no_line` / `no_payload` / `payload_not_smaller` / `base_unnamed` / `base_not_held` / `base_mismatch`。
  **無音の破損を禁ずる** = この 6 件を数えるので、swap が止まった run は外から見て区別できる
  （2b の Gate C で「拒否 0 行」を鵜呑みにした失敗が既にここへ繋がっている）。

#### 3.3.3 バースト相乗り（新規ストリームを作らない）

- `plan()` の判断は **既存の層境界**で走る（`l2_pf.cu:1131-1168`）。新規 CUDA ストリームは作らない:
  `git diff` の追加行に `cudaStreamCreate` / `__global__` / `__device__` / `cudaMalloc` は **0 件**。
- burst の印字も既存行の末尾へ句を足すだけ（`l2_banks.cu:1246-1258`）。OFF は従来の行を byte 単位で印字する。
- CUDA Graph は非破壊。席書込みは 1d の静止境界ガードの下だけ（2b と同じ）。1 行逐次のメモリ規律も保つ
  （差分 payload は数バイト〜数百 KiB をその場で読み、台帳へ渡して捨てる）。

#### 3.3.4 転送量モデル

- `SwapCount`（`l2_evac_book.hpp:419-440`）が pass ごとに 2 本の和を持つ。`plain()` = Σ row_bytes
  （swap しなかった場合の運搬量）、`travels()` = Σ payload（基底が既にそこにある行）+ Σ row_bytes（他）。
  `l2_pf.cu:1279-1293` の pass 行は ON のとき末尾に
  `, swap N delta / M whole for X of Y MiB: no_line …` として両方を出す。
- 実測スケールでの比（行幅の式は 1.2〜1.4）: 母艦 layer 47 の 1 行はカード側で **1.27 MiB**
  （Phase 0 実測ログ `i_zb1/strata-tp.log:141-148` の「512 rows = 650 MiB/card」）。
  `LOWRANK_DELTA rank=8` の行は `round8(8*4) = 32 B` なので payload/行 ≈ **1/40,000**。
  `BITPLANE_SLICE` は `round8(ceil(chans/8))` ≈ 200 KiB、`ACTIVE_CHAN_DELTA` は実際に触れた列数に比例する。
- **今日削減が実測できるのは read-ahead 側**（`l2_banks.cu:1173-1194`）: 基底が既にそこにある行は
  GGUF の file span を warm しにいかない。burst 行末尾の
  `, N answerable from a base already held (G GiB not read ahead)`（`:1253-1258`）が実測値になる。
  stream slot へ載せる実体は現在も全行なので、`travels` の減少は Step 3 の fold kernel 実装後を待つ。
- Gate C は dev 8002 で `--dry-run` 検証済みの単発スクリプト（8010 自動復旧つき）により、
  0.3 の実測項目を満たすこと（5.2）。

### 3.4 既定 OFF と `sm_75` 非侵襲の保ち方

- 2a: 机の道具。ビルド成果物（`strata-split-2`）の `cuobjdump --dump-resource-usage -arch sm_75` 差分 0 行、
  ELF 数不変を毎回確認する。
- 2b: ノブ既定 OFF。`FNX_L2_NAT_DELTA=0` では Step 1d の `L2STATUS` 出力・実行パス・カーネルが完全不変。
  delta 合成の算術は host（`bank_split.hpp` の inline）に置き、`sm_75` カーネルへは new kernel を増やさない。
- 2c: 転送経路の変更であり、カーネル不变を崩さないために「合成済み行を載せる」既存の書込み口を使う。
  as-built でも `cuobjdump --dump-resource-usage -arch sm_75` は **差分 0 行**（2b 基準 7,516 行と突き合わせ）、
  ELF `sm_75 33` / `sm_120 34` / `sm_120a 1` 不変。変更したのは host 側の計画・採寸・印字だけである。

## 4. リスクと判断事項

- `[High]` **基底の同一性**。同じ expert でも量子化が違えば差分は別物。`base_digest` は行単位（0.1 ではなく
  1.5 の行検値）で取っており、`dtype` も比較する（`:1929-1933`）。判断事項: 母艦の量子化形式が変わったとき
  差分資産を無効化して作り直す運用を推奨するか、`quant=` で再適合を自動化するか。2b では **無効化** を既定と
  したい。
- `[High]` **静止境界**。L1 席書込みは 1d のガード（graph 非破壊・stream 同期済み・Xid 13 防止）の下에서만。
  delta 合成が失敗したときのロールバックは 1d の席復元に依存するため、2b の合成失敗処理は 1d のロールバック
  記録を残した状態で書く。
- `[Medium]` **`lowrank_fit` の決定性**。乱数は無く累算順も固定だが、double の SIMD 再結合は
  コンパイラ/ハードで最下位ビットを動かしうる。よって「同じ plan を再エンコードして bit 一致」は
  **同一マシン内の保証**とし、跨マシンはバンクの `payload_crc64` が一致することでもって同一性を認める
  （要確認: 2b で実際の蒸留成果物を 2 台で切り、crc が揃うか実測）。
- `[Medium]` **`ACTIVE_CHAN_DELTA` のマスクは plan 全域単一**。層やバンクごとに活性列が違うと、1 つのマスクは
  行幅を全バンクで最悪に揃える（無駄な列を全行へ載せる）。母艦 MoE の層ごとに 1 台帳へ切る
  （= asset ごとに 1 plan）ことを既定としたい。
- `[Medium]` **BITPLANE は整数のみ**。分数を運べないことを運用側が知らないと、丸め誤差を「差分の精度」と
  誤解する。量子化後の整数差分专用。
- `[Low]` **L5 安全弁は名前レベル**。`incomplete_leaf` / `shard_set_complete`（`:704` / `:754`）は拡張子と
  ファイル名の組を見るだけで、中身は検証しない。中身の担保は `verify` の crc 往復に委ねる。

## 5. 検証ゲート仕様

### Gate A（CPU 机上・`CUDA_VISIBLE_DEVICES=""`）

- `bash logs/tmp/step1d_gate.sh <tag> <変更したコード path>` が 3 点を一発で回す
  （C++ 全テスト / `build_sm75` / `cuobjdump` 差分 / ELF 数 / 追加行衛生 / Python 9 suite）。
- 新規 `bank128_delta_test` の 8 ケース（`engine/src/split/tools/bank128_delta_test.cpp`）:
  1. `lowrank-zero`: 完全ゼロ差分 8 行 / rank 2 → 1 バンク・基底正規直交 1e-9・合成がゼロへ bit 一致
  2. `lowrank-fit`: rank 1 近似 → RMSE ≤ 1e-4・cos ≥ 0.9999・基底ノルム ±1e-6
  3. `multi-bank`: 9 行 / 4 行每バンク / `first_bank=5`・`first_row=100` → 3 バンク・行表 5,5,2・
     メタ行 id が `1e9+5/6/7`・バンクごとに自基底で RMSE ≤ 1e-4
  4. `active-chan`: 活性 17 列 → `row_bytes=72`・`meta_bytes=8`・`chan_mask_off == 8*72`・
     マスク実読一致・pad 4 バイトゼロ・合成 bit 完全
  5. `bitplanes`: 32 面すべて cut → 畳み込みで元整数（負値込み）一致・`.bank128`/`.idx`/`.manifest` 各 32・
     digest は 32 面すべて同一
  6. `digest-roads`: flat 路と idx 路の一致・1 バイト移動で不一致・古い crc でも不一致
  7. `refusals`: plan 級 12 件＋encoder 級 4 件の明示拒否（`rank=0`・`rank>64`・行より広い基底・
     RAW を名乗る delta・plane 不整合・plane 範囲外・差分 short・NaN・int32 範囲外・全ゼロ活性差分）
  8. `index-contract`: delta record の 3 tag 往復＋不正 digest・不正 kind・範囲外 rank/plane/`chan_mask_off` 拒否
- L5 拒否は「**断ったあと入力がその場所に残っていること**」と「**バンクが 1 枚も書かれていないこと**」を
  実測で確認する（`refusals` の末尾）。
- 期待値: 全テスト pass（GPU 要りの `card_check_test` のみ既知 fail）、`build_diag_total=0`。

### Gate B（出荷バイナリ非侵襲）

- `build_sm75` 増分ビルド `build_rc=0`・`build_error_lines=0`・`build_warning_lines=0`。
  （`warn_diff_lines=6` は増分ビルド由来の想定内で、基準 `logs/tmp/c26_build_warn_ref.txt` はフルビルド集計。
  「新規警告 0」は `build_warning_lines=0` で担保する。）
- `cuobjdump --dump-resource-usage -arch sm_75` 差分 0 行、ELF `sm_75 33` / `sm_120 34` 不変。
- 出荷配置 `out/Strata/engine/strata-split-2-sm75` は非接触（2a のビルド成果物は **記録のみ**、配置しない）。

### Gate C（dev 8002・Step 2b/2c）

- `logs/tmp/gatec_step1/run_gatec_step1.sh` と同じ流式（8010 ベースライン採取 → 安全停止 →
  `trap` で `--daemon` 復旧と `/health=200` 確認）で、追加する実測項目は
  `det_sanity`（生成が壊れていない）、`det_soft_cmp`（near-tie 許容の差分比較）、
  帰化前後の Decode tok/s、`VmSwap` 非増、Xid 0。
  2b 向けは同じ-runner の `--step2` モードで、実 `.bank128` へ `encode-delta` を走らせて
  `graduates_step2.txt`（`tag=... base=... quant=...`）を作り、`FNX_L2_NAT_DELTA=0`（Run 4 互換の拒否）と
  `=1`（`naturalize: armed -> done`・delta 拒否 0 行）の 2 起跑を 1 コマンドで回す。
- 差分が実際に **行の再送より少ないバイトで** 帰化したことを、`promote` の転送バイト実測で示す
  （2c の主目的。2b ではまだ行再送なので、この数値は 2c で初めて改善が出る）。

#### 5.1 Gate C の `--step2` モード（as-built・Run 5a / 5b / 5c）

`logs/tmp/gatec_step1/run_gatec_step1.sh --step2` が 2b の実機裏取りを 1 コマンドで回す（Step 1 の Run 1 は
必ず一緒に走り、Run 2/3/3b/4 は走らない）。資産は `step_2a()` が実 `.bank128` から毎回切り直す。

- **資産**: `make_step2_assets.py` が layer 47 の実基底 `gatec-l47-0010.bank128` へ `encode-delta` を走らせ、
  `l4/gatec-s2-{zero,rank1,active,plane}-0000.bank128`（各 128 MiB・`.idx` 付き）と `plans/delta/*.manifest` を書く。
  台帳は `plans/graduates_step2.txt` の 4 行（tag は `LOWRANK_DELTA` × 2・`ACTIVE_CHAN_DELTA`・
  `BITPLANE_SLICE`、`base=${ZB128_NVME}/gatec-l47-0010.bank128`、`quant=iq4_xs`）と、
  1 行目だけ `base` を `gatec-l47-0010.copy.bank128` へ差し替えた `graduates_step2_mismatch.txt`。
  **row 番号は Run 5p が実機で選ぶ**（下の Run 5p を参照。既定の 504/506/508/510 は候補で、実測時は
  `--ledger-only --rows <4 行>` へ結び直される）。
  `ZB128_*` は `plans/geometry.json` の `env` から復元する（`load_zb128_env()`）。
- **Run 5a（`FNX_L2_NAT_DELTA=0`）**: 3 tag すべてが `carries <TAG>` で拒否され、`armed from …` の Step 2 待ち
  カウントが出て、`done: 0 of …`（1 席も書かない）ことを見る。文言は Step 1 のまま（`l2_naturalize.hpp:223`、
  `engine.cu:2093`）。
- **Run 5p（空席プロブ・新規）**: 基底銀行 12 行（experts 500..511）を `GGUF_ROW` の `graduates_probe.txt` で
  起動 → `naturalize` を走らせ、**カードが既に答えていた行を除外**して `pick_free_seats.py` が空席 4 行を選ぶ
  （`done` 行の `… already answers from the cards' own seats` と席番号を突き合わせる）。選べた行番号で
  `make_step2_assets.py --ledger-only --rows` をもう 1 度走らせ、差分 4 tag をその空席へ結び直す。
  空席が 4 行未満なら `probe_free_seats` FAIL（`GATEC_LAYER` で別層へ移して回す）。
- **Run 5b（`=1`）**: `armed` → `done`、`done` 行の **4 数**が `実着席 = 4 席 / already answered 0 / no room 0 /
  refused 0`（= Run 5p の空席 4 席すべてへ実着席）であることを PASS とし、拒否 6 種
  （`add onto a base` / `was learned on a base that folds` / `holds no row` / `the ledger asked for` /
  `the ledger says` / `its seat stays empty`）0 行、`det_sanity`、Run 1 との `det_soft_cmp`、Decode tok/s、
  `VmSwap` 非増、Xid 0 を見る。1 席でも `already answered` が混ざれば FAIL（復号が通っていない証拠）。
- **Run 5c（mismatch 台帳）**: 差し替えた 1 席だけが `was learned on a base that folds …`（`engine.cu:2249`）で
  拒否され、**`and its seat stays empty` を含む行がちょうど 1 行**（`dig_refusal_counts()` が数える）、
  `done` 行が `実着席 3 / refused 1 / already answered 0` であること。**「拒否行が 1 行ある」だけでは PASS にしない**
  （NaN 等の他拒否を digest 拒否と誤認する偽陽性が実際に出た）。
- **stage / 出荷**: 実測バイナリは `logs/tmp/gatec_step1/stage_strata`（`build_sm75/src/split/strata-split-2` への
  symlink）で、`--step2` の期待 MD5 既定は 2b ビルド、Step 1 既定は昇格ビルド（`STAGE_MD5_ENV` で上書き）。
  出荷 `out/Strata/engine/strata-split-2-sm75` は非接触のまま。
- **机上の実測（GPU 非接触）**: `--step2 --dry-run` は `PASS 24 / WARN 0 / FAIL 0`、Step 1 の `--dry-run` は
  `PASS 14 / WARN 1 / FAIL 0`。`logs/tmp/gatec_step1/mock/mock_check.sh` は 11 関数（`dig_refusal_counts` を追加）を
  `set -u` で実呼びし、未定義変数 0 件・判定向き 28 件一致。`nat_done_counts` は engine の実文言 7 ケース
  （`refused by this build` あり / Step 1 の旧文言 / 拒否 1 の Run 5c 形 / done 行なし）で、`dig_refusal_counts` は
  **digest 拒否だけ / NaN 拒否だけ（偽陽性の再現）/ 両方混在 / 拒否なし**の 4 ケースで区別を検証する。

#### 5.2 Gate C の `--step2c` モード（as-built・Run 6a / 6b）

`bash logs/tmp/gatec_step1/run_gatec_step1.sh --step2c` は `--step2` の Run 5 系を内包したまま
（`--step2c` が `STEP2=1; STEP2C=1` を立てる: `run_gatec_step1.sh:107`）、Run 5c の後に
**Run 6a / 6b を 1 コマンドで直列に**回す。stage の期待 MD5 はモード別既定
（`:116-125`: Step 1 = 昇格ビルド、`--step2` = 2b-fix、`--step2c` = 2c ビルド `f1d7ec31…`）で、
`GATEC_STAGE_MD5=<md5>` が常に優先する。出荷 `out/Strata/engine/strata-split-2-sm75` は非接触。

- **起動 env（6a / 6b 共通）**: `FNX_L2_NATURALIZE=1` + `FNX_L2_NATURALIZE_SRC=$BOOK2`
  + `FNX_L2_NATURALIZE_QUOTA=$NAT_STEP2` + `FNX_L2_NAT_DELTA=1` + `FNX_L2_BOOK=1` +
  `FNX_PF_TIMING=1`（6a: `run_gatec_step1.sh:1352-1354` / 6b: `:1391-1393`）。
  差分 **0 席の台帳では swap は永遠に計画されない**ので、2b で実着席を実証済みの delta 4 席を
  そのまま基準に使う（6a と 6b の違いは `FNX_PF_DELTA_SWAP` の 0/1 だけ = 対照が成立する）。
- **`FNX_PF_TIMING=1` が無いと比較不能**: l2pf の pass 行自体が出ないため swap 節の有無を
  観察できない。この場合 `s2coff_print_unchanged` は黙って PASS せず **FAIL** で
  「印字経路が通っていない」を宣言する（`:1365`）。
- **Run 6a（`FNX_PF_DELTA_SWAP=0`）の判定 3 本**: `s2coff_print_unchanged`
  （古典 pass 行 N 件のまま / swap 節 **0 行** / burst の read-ahead 節 **0 行** →
  `l2_pf.cu:1278-1284`・`l2_banks.cu:1246-1252` の OFF 不変性の機械証拠）、
  `s2coff_nat`（OFF 基準でも差分席は実着席 = 2b の挙動不変）、`s2coff_vmswap`。
- **Run 6b（`=1`）の判定 6 本**: `s2con_swap_planned`（pass 行数・delta/whole 行数・
  travels/plain MiB）、`s2con_no_mismatch`（`base_mismatch` 0）、`s2con_burst_readahead`
  （read-ahead を省略した行数と GiB = **2c の実削減**）、`s2con_nat_intact`（帰化内訳が無傷）、
  `s2con_banks_home`（全バンク active 復帰）、`s2con_vmswap`（1 行逐次規律）。
  生成は 6b 対 6a の `det_soft_cmp`（`det_sanity` 必須・sha 不一致は near-tie 許容で WARN、`:1434`）。
- **数え手 3 本**（`run_gatec_step1.sh:874-894`）: `swap_totals`（pass 行の swap 節 5 件）、
  `swap_why_breakdown`（3.3.2 の 6 理由の内訳）、`burst_delta_rows`（burst 末尾の read-ahead 節）。
- **踏んだ回帰（`tr` が改行を潰す）**: `tr -c '0-9' ' '` は既定で **改行も潰す**ため、
  pf10k のように pass 行が 7 本出ると 1 レコードへ merge され、2 本目以降の数値が
  `$5` 以降へ流れて無視された（1 本目の内訳だけ合計される偽計測）。
  mock の `swap_val_check` が 7 本ログでこれを検出し、`tr -c '0-9\n' ' '`
  （burst は小数点を通す `'0-9.\n'`）へ修正した（`:879-880`・`:886-887`・`:892-893`）。
  **行単位カウンタは文字集合へ `\n` を残すのが前提**という一般則として mock に常設した。
- **数の読み方（過大評価しない）**: 2c が今日実際に減らすのは read-ahead 側だけなので、
  実測の利得は `s2con_burst_readahead` の GiB に出る。stream slot へは現在も全行が載るため
  pass 行の `travels` は plain と同量でよく、**delta 計上 0 は「正しい内訳」**なので
  `s2con_no_mismatch` は WARN に留める（FAIL にして Step 3 の仕事を前倒しにしない）。
- **机上の実測（GPU 非接触）**: `--step2c --dry-run` = `PASS 24 / WARN 0 / FAIL 0`、
  `--step2 --dry-run` = `PASS 23 / WARN 1 / FAIL 0`（期待 MD5 が 2b Fix のためで、
  `GATEC_STAGE_MD5=f1d7ec31…` を与えると 24/0/0）、Step 1 既定 = `PASS 14 / WARN 1 / FAIL 0`、
  `--only-run2` = `PASS 14 / WARN 1 / FAIL 0`。`mock/mock_check.sh` は 14 関数を実呼び
  （`swap_totals` / `swap_why_breakdown` / `burst_delta_rows` を追加）、未定義変数 0 件・
  判定向き 38 件一致・`rec: PASS 30 / WARN 3 / FAIL 6`（FAIL は期待どおり）で RC=0。
  追加した 10 ケース（`mock_check.sh:222-250`）は **OFF 印字 0 件 / ON 2 行の合計 /
  OFF+ON 混在 / ログ無し**を張り、`tr` 回帰と既定 OFF 契約の偽陰性を同時に潰している。

## 6. 未確定・要実測（as-built で残ったもの）

- **カード側の合成（Step 3 の本丸）**: stream slot へ載せる実体は 2c でも **全行**のまま
  （`__global__` は 1 行も増やしていない）。`base + payload` を載せる fold kernel と、
  3.3.4 の `travels` が実測で効き始めるのは Step 3 以降。ここを盛るまで swap の OCuLink 利得は
  上限値（モデル）であり、Run 6b の `travels` を実測利得として報告しないこと。
- **帰化取消と差分台帳（解決済み・Step 2c 仕上げコミット）**: 取消は `undo()`
  （`engine/src/split/src/l2_naturalize.hpp:798`、第 3 引数に新設の `Cancel`（`:788`）を既定 `nullptr` で受ける）が
  席を戻した直後、**organ（action）ごとに 1 回** `cx->forget(expert, seated_gen)` を呼ぶ（`:812`）。
  `seated_gen` は `Action` の新フィールド（`:605`）で、席を埋めた側＝`engine.cu:2672` が書き手の世代を刻む。
  台帳側は `Ledger::cancel_graduation(row, gen)`（`engine/src/split/src/l2_evac_book.hpp:653`）が
  `clear_delta()`（`:634`）と `clear_held()` の 2 行を一緒に消し、既定 OFF を尊重する free ラッパ
  `evac::cancel_graduation()`（`:774`）が呼び口の門になる。取消後の `resolve()` は `Whole`（`Why::NoLedger`）へ
  倒れるので、**swap の行数カウンタは実席と一致する**（回帰: `engine/src/split/tools/l2_swap_plan_test.cpp`
  「7b」ブロック取消→`counts().delta == 0`、世代不一致は消えない、`gen == 0` は arena 再確保相当で全消し、
  既定 OFF では共有台帳を 1 行も触らない）。
  engine の**実取消経路は `arena_set()` の貸出側**（`engine/src/split/src/engine.cu:2777` の `to > from`）で、
  `FNX_PF_DELTA_SWAP` ON 限定の `nat_take_back_lent()`（`:2737`）が `NatState::seats`（`:1786`、席を埋めた側が
  `:2663` で記録）から貸された枠 `[from, to)` に座る帰化席を引いて、同じ `Cancel` 実装経由で台帳を消す。
  `FNX_PF_DELTA_SWAP=0` では `seats` は空のまま・`nat_take_back_lent()` は即 return で、**既定は 1 バイトも変わらない**。
  尚、席そのものの返却语义（貸出時に organ の表がどこへ戻るが）は既存 arena の挙動のまま（Step 3 の実測事項）。
- 蒸留成果物の実テンソル形状（`xmoe_rw` 側 jit_synthesis の出力 dtype / 形状）と、
  1.2 の `rank` 上限 64・1.4 の int32 制約が実データで足りるか（**2a/2b/2c はいずれも合成データで
  検証済み。実教師成果物では未検証**）。
- 基底二路の運用既定: 実 Gate C（`run/20261221-165723`）は分解済み `.bank128`（idx 路）を
  `base=` にして通した。母艦 GGUF 直読（flat 路）を既定にするかは、
  2c の read-ahead 省略率が flat 路でどう出るかを見てから決める（Step 3 の実測項目）。
- `LOWRANK_DELTA` の基底をバンク内メタ行でなく共有バンクへ寄せる最適化（現状は 1 バンク自己完結が
  生命線なので、**やるなら Step 3 以降・自己完結を壊さない形**）。要判断。
