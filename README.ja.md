# NVIDIA DGX Spark (GB10) 上で純粋 TinyGrad により Qwen4-35B-A3B を実行

[English](README.md) | [繁體中文](README.zh-TW.md) | [简体中文](README.zh-CN.md) | 日本語

![Qwen4-35B-A3B: レジスタスピルゼロ、フル帯域幅](assets/banner.png)

[![DGX Spark 1台の実測（v0.12.0）：ab_bench.py 単一デコード 65.72 tok/s、4並列合計 154.16 tok/s、約9K コールド初回トークン 3.52 秒；40層 混合精度 L0..L13 MXFP8+NVFP4 ハイライト（フル MXFP8 比 -9.14 GiB）：P4 231.6 tok/s（+16.7%）、P1 169.2 tok/s（+28.4%）、8K Prefill 2,901 tok/s、B=2 138.8 tok/s（+25.6%）、Needlefish low-x3 83.06% リコール / 0.00% FP / 91.53% 均衡（フル MXFP8 比 +4.37pp）、269/269 sm_121a 0B/0B スピル、1,578 テンソル SHA-256 ビット一致、混合 40L 3/3 + ゲート 3 PASS。](assets/hero.ja.png)](docs/BENCHMARKS.md#8c-unmodified-tonyd2wildab_benchpy-512-tok-thinkingoff-dropped_cachestrue--published-single-spark-references)

単一の NVIDIA DGX Spark（GB10、128 GiB ユニファイド LPDDR5X メモリ、理論ピーク帯域幅 273 GB/s）向けに設計された [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B) 用ネイティブ `sm_121a` 推論エンジンです。HCQ ランタイムを一切改変しない上流の素の TinyGrad（`tinygrad/tinygrad@bbb064c`）、NumPy、および Python 3.12 標準ライブラリのみで直接構築されています。PyTorch・`transformers`・`tiktoken`・`safetensors`・vLLM・SGLang は一切不要です。監査済み **269/269** 個の `sm_121a` CUDA/PTX カーネルが **`0B/0B` の PTXAS レジスタスピル**で動作し（`v0.12.0` 更新後：`test_mxfp8_moe_qwen4.py` **`7/7`**・`test_packed_reader_qwen4.py` **`2/2`**・`test_server_qwen4.py` **`14/14`**・`eval_gb10.py --mode static` **`25/25`**・混合 `L0..L13` 40L `test_parity_real_qwen4.py` **`3/3`** & ゲート 3 `verify_bf16_ref_40l.py` PASS、`0` スキップ；`v0.11.1`：`test_dflash2_qwen4.py` **`19/19`**・`test_context_copy_dflash2_qwen4.py` **`5/5`**・40L MXFP8 **`3/3`**；ベースライン `3bf4dac` **`99/99`**・`v0.10.1` NVFP4 **`3/3`**・`compute-sanitizer` 0 エラー）、キャプチャ済み CUDA Graph 内で **GB10 理論 DRAM 帯域幅の最大 89.2%（`243.6 / 273 GB/s`）**を達成しています。

## ヘッドライン・ベンチマーク（単一 GB10 上のフル 40 層モデル）

すべての計測は単一の NVIDIA DGX Spark（`sm_121a`、実効 DRAM 上限 約 235–244 GB/s）上で、ロスレス FP16 QSA KV キャッシュ、フル 248,320 語彙、Linux OS ページキャッシュリークゼロ（`PLE mincore_pages = 0`）の条件下で実施しています。

| ワークロード / モード | コンテキスト（FP16 KV） | スループット | 補足と検証 |
|---|---:|---:|---|
| **純粋 `B=1` Decode**（Stage 2C exact-FP32） | 4K / 長系列 | **52.7–54.3 tok/s** | `52.7–53.2 tok/s`（4K）、`53.7–54.3 tok/s`（長系列診断）；`256K` FP16 KV：**`51.4 tok/s`** |
| **内蔵 1L Hybrid MTP（`K=2`）** | 32K / 256K | **68–96 tok/s** | 5 プロンプト CLI 平均 **`83.8 tok/s`**；`256K` `PY_code`：**`95.6 tok/s`**（`acc=1.75/2`） |
| **Batched MTP（`K=2`）HTTP サーバー** | 256K | **134.3 / 144.6 tok/s** | `B=1`: `74.7 tok/s`、`B=2`: **`134.3 tok/s`**、`B=4`: **`144.6 tok/s`**（`avg_acc=1.28`） |
| **純粋 TinyGrad DFlash2（`B=1`, 適応型 `T_v`）** | 4K / 32K | **最大 187.3 tok/s** | 4K CLI：`PY_code` **`187.3 tok/s`**（`AL=6.33`）、`EN_math` `110.1`、`ZHTW_dgx` `67.9`；0-ULP `B=1 == T_v=4 == T_v=8` |
| **Batched DFlash2 HTTP サーバー（`--dflash2`）** | 32K（`B=4`、`fp16` / 任意 `nvfp4`） | **180.3 / 217.4 / 223.9 tok/s** | `v0.5.0` Hybrid Tree+Block（`--dflash2-tree`、適応型 `T_v ∈ {4,8}`）：`B=1` 最大 **`+19.8%`**（`prose` `79.04` / `T=0.6` `code` **`103.55`** / `structured` **`140.79 tok/s`**）、`B=4` 貪欲 **`214.07`**（`T=0.9` **`215.78 tok/s`**）、`0-ULP` + `50k` Monte Carlo 無偏；線形 `v6 device_accept`：**`217.40`**（`fp16`）/ **`223.85 tok/s`**（`nvfp4` KV、`3.56x` 圧縮） |
| **`v0.7.0` DFlash2 Tree（`B=1..4`、ネイティブ `B=3`）** | 40L 実機（`4K` `fp16` KV） | **102.8 / 233.9 / 287.0 tok/s** | `UNCENSORED-NVFP4` ロスレス A/B（`PLE mincore=0`、`spec_prefetched=27,648`）：`1x4` **`102.8`**（`+3.7%`）、`2x4` **`167.4`**、ネイティブ `3x4` **`233.9`**（`41.15 ms`、`78.0`/本）、`4x4` **`287.0`**（`+7.7%`、`45.74 ms`）、`4x8` **`251.6 tok/s`**（`+7.7%`、`61.61 ms`）；Target Verify **`-4.1%` ～ `-20.8%`** |
| **`v0.8.0` ロスレス DFlash2 Tree + TC Attention** | 40L 実機（`4K` `fp16` KV） | **104.85 / 228.59 / 245.01 tok/s** | `Cyber-Frost-35B` 対 `v0.7.0` ロスレス A/B（`PLE mincore=0`、`0-ULP` `B=1`）：`1x4` **`104.85`**（**`+8.2%`**、`29.09 ms`）、`2x4` **`161.94`**（`+2.9%`）、`4x4` **`228.59`**（`+2.1%`）、`4x8` **`245.01 tok/s`**（**`+3.4%`**）；ドラフター 5L Attention **`3.1x–5.4x`**（`0.082–0.115 ms`）、コールド 40L `80-HC M=32` **`+25.3%`**（`-1.083 ms`） |
| **`v0.9.0` `--ple-resident`・Conv1D リング・`--gguf`** | 40L 実機（`2K` `fp16` KV） | **55.33 / 475.98 / 383.75 tok/s** | 任意 `--ple-resident` 対 NVMe デフォルト（`PLE mincore=0`）：`decode_b1` `54.11 -> 55.33`（`+2.3%`）、`blk_1x8` `133.89 -> 136.31`（`+1.8%`）、`blk_4x8` `465.48 -> 475.98`（`+2.3%`）；`tree_4x4`/`4x8` は NVMe デフォルトが高速（`383.75` / `366.52 tok/s`）。リング `conv1d`（`0-ULP` `pos=33` ckpt）＋ `--gguf` オラクル `cos 0.9974–0.9986`（`166777c` & `bbb064c`） |
| **`v0.10.0` MXFP8 MoE・Context Copy・思考上限** | 40L 実機 `:8892`（`PLE mincore=0`） | **189.62 / 106.58 / 7.73 ms/L** | ネイティブ `--expert-fmt mxfp8` MoE＋`S=4` ストライプ Prefill（`7.9362 -> 7.7310 ms/L`、`+2.59%` `0-ULP`；`7.3K` TTFT `-47.3 ms`）、ロスレス Context Copy DFlash2（逐次コード編集 `temp=0/1` **`189.62`/`189.21 tok/s`**・一致率 `81.0%`；貪欲編集 `102.08 -> 106.58 tok/s`）、全経路の思考トークン上限 |
| **`v0.10.1` 40L MXFP8/NVFP4 パリティ・`split_k=24`・4K–195K 負荷検証** | 40L MXFP8 & NVFP4（`PLE mincore=0`） | **`cos 1.000000` / `0.9927` vs BF16** | `BT<=12` QSA `split_k=24` 統一（`B=1/2/3/4` バッチ MTP 双方 `0-ULP` `iso_cos=1.000000` & `vs_B1=1.000000`；`ctx=1024` `1.647 -> 1.343 ms`）、`checkpoint.py` HTTP Range リトライ、MXFP8（`B=1 cos 0.9927, KL 0.0134, top10 10/10`）& NVFP4（`0.9898, KL 0.0300`）ゲート 1/2/2b/3 全 PASS、`:8892` `4K–195K` `low`/`high` 再検証 `0/14` ループ・`100%` リコール |
| **`v0.11.0` V2 MXFP8 MoE Prefill/Verify・6-gram Context Copy・NVMe PLE** | 40L MXFP8 + DFlash2（`MAX_BATCH=2`、内蔵 NVMe PLE、`PLE mincore=0`） | **8K Prefill `2,637.1 tok/s`（`+36.31%`）**；**`P4 199.26` / `P1 132.66` / `P6 112.98 tok/s`** | V2 レジスタ重み MXFP8 MoE Prefill（`TILE_M=128, K_STEP=128, S=8`、`@TinyJit` `M=1024` 偏斜 `7.003->4.066 ms` `1.72x`、`0-ULP`）& Verify `64L R=2`（`M=32 +16.8%`）、厳格化 `6-gram` 全スロット Context Copy（Mode B 削除）、`--ple-dir` で内蔵 PCIe NVMe へ `ple_packed_mxfp8.bin` 移行＋`PREFIX_SSD_GB=32`＋`PREFILL_DECODE_STEPS=2`；`P5` prefill `4.63->3.39s` |
| **`v0.11.1` ロスレス動的 DFlash2 ツリー・`t128` ガード・40L MXFP8 パリティ** | 40L オフライン & `:8892`（`PLE mincore=0`） | **8K Prefill `2,664.7 tok/s`**；**`P2 T=1.0 76.60`（`+9.88%`） / `P4 198.47 tok/s`** | 動的ツリーの `is_chain` Block-Verify ショートカットを削除（`df2_accept_tree_*` smem -> `928B` `0B/0B` スピル、TVD `0.0309->0.0033` / `0.0344->0.0028`；固定長チェーン用 `accept_block` は維持）、非 Qwen4 `t128+s4` ガード追加、重複デッドコード 14 行削除、`QWEN4_PLE_DIR` 接続；`:8892` `P1/P3/P4/P6/8.6K` **EXACT**；40L MXFP8 **`3/3` PASS**；Needlefish `low-x1` `0.00%` FP / `54.15 tok/s` + `c=1/c=4` 分散監査 |
| **`v0.12.0` 混合精度 `L0..L13` MXFP8+NVFP4 MoE**（`-9.14 GiB`） | 40L 混合 & `:8892`（`PLE mincore=0`） | **`2,901.2` PF / `231.6` `P4` / `169.2` `P1` / `138.8` `B=2`** | 層別混合 `L0..L13` MXFP8 + `L14..L39` NVFP4（`expert_fmt="mixed(14mxfp8/26nvfp4)"`、`26.269 GiB` GPU、`--expert-fmt mixed` / `--mix-from-*`）：`P5 8K PF` **`+8.88%`**、`P1` **`+28.37%`**、`P3` **`+15.52%`**、`P4` **`+16.69%`**、`P6 B=2` **`+25.57%`**、`P7 B=2` **`+22.71%`**（`MemAvail 58.93->57.69 GiB`）；14 ターン `4K–195K` `low` **`0/14` ループ**・`100%` リコール・**`70.31 tok/s`**（MXFP8 比 `+22.9%`）；ゲート 3（`cos 0.9920 / KL 0.0220`）& 40L パリティ **`3/3` PASS**；Needlefish `low-x3` **`83.06%` / `0.00%` FP** |
| **Prefill & プレフィックス・チェックポイント（`chunk=1024`）** | 32K–256K / `1M`（`B=1`） | **3,398.6 / 3,199.1 tok/s**（`1K / 9K`） | `v0.5.1` `S=8` Striped MoE（対 `v0.5.0` Bit 完全一致）：`real_1k` **`301.30 ms`**（`3,398.6 tok/s`）、`syn_1k` **`286.97 ms`**（`3,568.3 tok/s`）、`real_9k` **`2,860.22 ms`**（`3,199.1 tok/s`）、`syn_9k` **`2,719.82 ms`**（`3,364.2 tok/s`）；分岐 Split Checkpointing（`align=64`, `MAX_CHECKPOINTS=48`）：HTTP TTFT **`1,186.65 -> 344.18 ms`**（**`3.45x`**、`32/32` 一致） |
| **ネイティブ `1M` コンテキスト（`1,048,576`、`v0.6.0`）** | `1M`（`B=1`、`fp16` KV） | **2,831.5 / 79.07 tok/s** | `v0.6.0` 10L QSA Indexer + Top-K（`0-ULP`、`T=1` `1M` **`2.82x`** / Prefill **`7.06x`**）：`1,047,552` tok コールド Prefill **`369.96s`**（`v0.1` 比 **`1.73x`**）、`pos ~ 1M` decode Pure `B=1` **`42.99`** / DFlash2 Tree **`79.07 tok/s`**；61 ファイル非反復 `1M` NIAH & 4 版履歴チェーン PASS |
| **ネイティブ Vision（`Qwen4VisionModel`, 27L ViT）** | `--vision`（`851.8 MiB` BF16） | **88.4–101.7 tok/s** decode | 3D インターリーブ MRoPE（`ROPE_SLOT_STRIDE`）、外部依存ゼロの JPEG/PNG/WebP/BMP/PPM デコード、画像・テキスト混在スロット同時処理、`6/6` E2E & `10/10` 単体テスト PASS（`PLE mincore=0`） |
| **マルチストリーム `B=1..8 × 256K` Decode** | 256K/スロット（計 2M KV） | **51.3 -> 192.1 tok/s** | `B=1: 51.3`、`B=2: 87.9`、`B=4: 131.8`、`B=8: 192.1 tok/s`（残り `16.24 GiB` MemAvail） |
| **フル `256K` & ネイティブ `1M` コンテキスト** | 262K / 1,048,576 | **1,951.5 / 2,831.5 tok/s** prefill | `256K`（decode `45.1 tok/s`）・`1M`（`369.96s`、`1.73x`；`pos=1M` 純 decode `42.99` / DFlash2 Tree `79.07 tok/s`、`1%..97%` 高難度マルチニードル NIAH PASS） |
| **Graph 内ピークカーネルメモリ帯域幅** | 40L CUDA Graph | **243.6 GB/s（ピーク比 89.2%）** | GDN `out_proj` `243.6`、`bf16x` LM head `230.3`、GDN `in_proj` `214.2`、MoE `compact_gu` `212.3 GB/s` |
| **カーネル & Sanitizer 監査** | `sm_121a` | **0B/0B スピル（`269/269` `sm_121a`）** | `269/269` `test_m0_qwen4.py` カーネルが `0B/0B` スピル；`v0.12.0` 更新後 `test_mxfp8_moe_qwen4.py` **7/7**・`test_packed_reader_qwen4.py` **2/2**・`test_server_qwen4.py` **14/14**・`eval_gb10.py --mode static` **25/25**・混合 `L0..L13` 40L `test_parity_real_qwen4.py` **3/3** & ゲート 3 `verify_bf16_ref_40l.py` PASS（`0` スキップ）、独立チェックポイント `1,578/1,578` テンソル SHA-256 ビット一致；`v0.11.1` `test_dflash2_qwen4.py` **19/19**・`test_context_copy_dflash2_qwen4.py` **5/5**・40L MXFP8 **3/3**；ベースライン `3bf4dac` **99/99**・`v0.10.1` NVFP4 **3/3** |
| **Needlefish `public87`（`high-x3`, 261 ドロー）** | 256K（`B=4` MTP `K=2`） | **92.86% バランス / 0.00% FP** | リコール `86.89%`（`T1 95.24% / T2 88.89% / T3 79.63%`）、平均 `121.6s`、計 `2h14m55s`、`1,385/1,385` リクエスト |
| **Needlefish `public87`（`high-x3`, 261 ドロー）** | 256K（`B=4` DFlash2 v5） | **92.90% バランス / 0.00% FP** | リコール `85.79%`（`T1 90.48% / T2 88.89% / T3 77.78%`）、平均 `100.3s` / 中央値 `73.7s`、**`1h49m26s`**（MTP 比 `-25m29s`）、`1,803/1,803` リクエスト（`37.69 tok/s`、`avg_acc=1.770`、`81.3%` プレフィックスヒット） |
| **Needlefish `public87`（`low-x3`, 261 ドロー）** | 256K（`B=2` 混合 `L0..L13` DFlash2 Tree） | **91.53% バランス / 0.00% FP** | リコール **`83.06%`**（`152/183`, CI `77.0–87.8%`；**プール済み純 MXFP8 `low` `78.69%` 比 `+4.37 pp`**）、`T1 90.48% / T2 87.04% / T3 72.22%`、`verdictMatch = 91.19%`、平均 `101.6s` / 中央値 `82.8s`、加重デコード **`61.37 tok/s`**、プレフィックスヒット `76.24%`、`PLE mincore=0` |
| **AIME 2024 / 2025（`30/30` 全問、`B=4` DFlash2）** | 256K（`fp16` KV） | **28/30 (93.33%) / 265.66 tok/s** | `AIME 2025`（`bf16+bf16x`, `temp=1.0`）：`28/30`（`93.33%`, `225.65 tok/s`）；`v0.2.0`（`MXFP8+nvfp4`, `high`）：`AIME 2024` **`28/30`**（`246.59` `u0.6` / `245.72 tok/s` `think=0.9/out=0.6`）、`AIME 2025`（`0.9/0.6`）`27/30`（`265.66 tok/s`）、誤答 `0` |
| **MATH-500（層化 `100` 問、`B=4` `bf16+bf16x`）** | 256K（`fp16` KV） | **92% 厳格 (99% 等価) / 220.93 tok/s** | 誤答 `0`（`16K` 上限打ち切り `1`）、出力 `103,758` トークン、`avg_acc=3.081`、`PLE mincore=0` |
| **公開 `sparkDash` / `ab_bench` / `sxuff` スイート** | 64K–256K（`fp16` KV） | **196.2 / 154.2 / 98.6 tok/s** | `v0.2.0`（`MXFP8+nvfp4`）：`ab_bench` **`65.72 / 154.16 tok/s`**、`9K` コールド TTFT **`3.52 s`**（`v0.1.0` `5.21 s` 比 `-32.4%`）；`sxuff` **`98.62 tok/s`**（`+6.9%`、ビット一致 greedy `sha256`、`5/5` QA）；詳細は [docs/BENCHMARKS.md#8-public-third-party-benchmarks--standard-math-accuracy](docs/BENCHMARKS.md#8-public-third-party-benchmarks--standard-math-accuracy) |

詳細な内訳、ルーフライン表、パリティゲート、およびスイープ実測値は [docs/BENCHMARKS.md](docs/BENCHMARKS.md) に記載しています。

## ショーケース

Qwen4 が 6 つの自己完結型 HTML アニメーションを生成しました。モデルが各シーンの HTML コードを出力し、ブラウザ上でそのコードを実行してビジュアルをレンダリングしています。

![Qwen4 が生成した HTML からレンダリングされた錦鯉の池アニメーション](assets/showcase/koi-pond.gif)

2026 年 12 月 6 日の単一実行において、1 台の NVIDIA DGX Spark が MTP `K=2`、4 並列リクエスト、`high` reasoning、`temperature=1`、`top-p=0.95`、`top-k=20` の設定で、全 6 リクエストを **490.3 秒**で完了しました。

[全 6 アニメーションを視聴（MP4）](assets/showcase/qwen4-japan-six.mp4) · [プロンプトを見る（JSON）](assets/showcase/prompts.json)

動画内の新幹線パートは見やすさのためクロップおよび拡大しています。以下に収録した生成済み HTML は一切手を加えていません。

- [錦鯉の池](assets/showcase/koi-pond.html)
- [富士山と鳥居](assets/showcase/fuji-torii.html)
- [伏見稲荷](assets/showcase/fushimi-inari.html)
- [紅葉の金閣寺](assets/showcase/kinkakuji-momiji.html)
- [大阪の桜](assets/showcase/osaka-sakura.html)
- [新幹線と富士山](assets/showcase/shinkansen-fuji.html)

## 主なエンジニアリング上の特徴

1. **ルーフライン級 `sm_121a` カーネルスイート（`0B/0B` PTXAS スピル）**：すべての dense 射影（MXFP8）、ルーテッド MoE エキスパートスタック（NVFP4）、Hyper-Connection 変換（`bf16x`）、GDN リカレンス / チャンク WY、QSA スパースアテンション + radix Top-K、ネイティブ NVFP4 QSA KV 量子化/逆量子化、および DFlash2 ブロック拡散ドラフター + デバイス側検証は、`cuGraphLaunch` グラフ内で起動されるカスタム `sm_121a` PTX/CUDA カーネルによりレジスタスピルゼロで実行されます（`141/141` `test_m0_qwen4.py`、`25/25` `eval_gb10.py --mode static`、`6/6` `test_hibana_ideas_qwen4.py`；ターゲットアーキテクチャは `QWEN4_NVCC_ARCH` で変更可能）。詳細は [docs/ARCHITECTURE.md#3-kernel-suite-map](docs/ARCHITECTURE.md#3-kernel-suite-map) を参照してください。
2. **ビット完全一致・ロスレス 12-Bit `bf16x` 圧縮（`230.3 GB/s` LM Head）**：指数ベースパッキングとインライン PTX `bf16x_dec` / `ld.global.nc.L1::no_allocate` ストリーミングにより、BF16 重み（`lm_head` および 80 個の Hyper-Connection 射影）を量子化誤差ゼロで 25% 圧縮し、40 層 CUDA Graph 内で `230.3 GB/s` に到達します。詳細は [docs/ARCHITECTURE.md#4-lossless-12-bit-bf16x-compression](docs/ARCHITECTURE.md#4-lossless-12-bit-bf16x-compression) を参照してください。
3. **ゼロページキャッシュ NVMe PLE オフロード（`O_DIRECT` + `io_uring` + S3-FIFO）**：160,003,584 行（パック済み MXFP8 `19.670 GiB`）の Per-Layer N-gram Embedding テーブルを、ソート済みページ結合 `io_uring` `O_DIRECT` 読み込み、有界 `2 GiB` S3-FIFO ホットキャッシュ、および 2 ステージ CUDA Graph オーバーラップ（Layer 0 の演算と Layer 1 の PLE I/O を並列実行）によって NVMe から直接ストリーミングし、`mincore_pages = 0` を検証しているため、ユニファイド LPDDR5X メモリを一切汚染しません。詳細は [docs/ARCHITECTURE.md#5-nvme-ple-pipeline-and-two-stage-graph-overlap](docs/ARCHITECTURE.md#5-nvme-ple-pipeline-and-two-stage-graph-overlap) を参照してください。
4. **0-ULP 統一厳密 FP32 Small-M 累積 + 2 フェーズ RO GDN 検証**：`M=1..12` の MXFP8 射影を 256B 結合の厳密 FP32 リダクションスケジュールに統合し（`M=1 == T_v=4 == T_v=8` が 0 ULP で一致）、冗長な GDN ロールバック用状態コピーを、読み取り専用投機検証（`gdn_recurrence_verify_ro`）と `0.663 ms` のコンパクト状態コミット（`gdn_recurrence_commit`）へ置き換えています。詳細は [docs/ARCHITECTURE.md#6-zero-ulp-small-m-unification-and-two-phase-gdn-verify](docs/ARCHITECTURE.md#6-zero-ulp-small-m-unification-and-two-phase-gdn-verify) を参照してください。
5. **純粋 TinyGrad DFlash2 + デバイス常駐検証 & オプション NVFP4 KV**：5 層ブロック拡散ドラフター（`RadixArk/Qwen4-35B-A3B-Dflash2`、`block_size=8`、5L `draft_graph` `2.931 ms`、うち NVFP4 ドラフト LM head `1.369 ms`）を実装し、ロスレスな Sun et al. ブロック検証 + Leviathan `min(1, p/q)` 投機サンプリングを GPU 上で直接実行（Philox-4x32-10 PRNG 使用の `cuda_dflash2_accept_block`）、さらに GPU 駆動 DFlash2 tap 取り込みとオーバーラップさせています（`B=4, T_v=4` で `46.46 ms/step`、ホスト DtoH 往復比 `-1.66 ms/step`、`50k L1=0.0200`、`memcheck` エラー 0）。デフォルトのロスレス `fp16` KV（`262K` `public87` `92.90%` バランス、`37.69 tok/s`）に加え、オプトインのネイティブ NVFP4 block-16 QSA KV（`--kv-format nvfp4`、KV メモリ `3.56x` 削減、`B=4 × 32K` で最大 `223.85 tok/s`）を選択できます。詳細は [docs/ARCHITECTURE.md#7-speculative-decoding-hybrid-mtp--multi-way-batched-dflash2](docs/ARCHITECTURE.md#7-speculative-decoding-hybrid-mtp--multi-way-batched-dflash2) を参照してください。
6. **256-Token Radix プレフィックスキャッシュ & オプション `O_DIRECT` SSD 階層を備えた本番対応 OpenAI HTTP サーバー**：`server_qwen4.py` は連続チャンク化 Prefill インターリーブ、GPU 厳密 Top-64 サンプリング（`cuda_topk_batch_f32`）、制御トークン分離済み `<think>` / `<tool_call>` SSE ストリーミング、および `32 MiB` ピン留めホストステージング（取得 `9.5–30.7 ms`、復元 `17.2 ms`、`max_abs = 0.0`）を基盤とする 256 トークン重複排除 Radix `PrefixCheckpointCache`（`prefix_radix.py`）を提供し、さらに CRC32 検証付き `O_DIRECT` NVMe SSD オフロード（`--prefix-ssd-dir`、`--prefix-ssd-gb`、`fp16` / `nvfp4` KV 双方で `mincore = 0`、`max_abs = 0.0`）にも対応しています。詳細は [docs/ARCHITECTURE.md#8-execution-contracts-and-prefix-checkpoint-cache](docs/ARCHITECTURE.md#8-execution-contracts-and-prefix-checkpoint-cache) を参照してください。
7. **`v0.2.0` ネイティブ Vision（27 層 ViT + 3D MRoPE）、`1.5x` Prefill パイプライン & 思考/出力分離温度**：`vision_qwen4.py`（外部依存ゼロの JPEG/PNG/WebP/BMP/PPM デコード、Catmull-Rom バイキュービック前処理、`q4_vit_qkv_rope` / `q4_vit_flash_attn` による 27 層 `Qwen4VisionModel`、スロット単位の 3D インターリーブ MRoPE、マルチモーダル時のプレフィックスキャッシュ分離）を追加し、`sm_121a` BF16-TC Prefill カーネルとダブルバッファ非同期 DFlash2/MTP オーバーラップにより Prefill を **`1.52x–1.59x`** 高速化（`9K` コールド HTTP TTFT を `5.21 s` -> `3.52 s` に短縮）、さらに思考・出力で独立した温度設定（`serve.sh` デフォルト `DEFAULT_THINKING_TEMPERATURE=0.9`、`DEFAULT_TEMPERATURE=0.6`、リクエスト毎の `"thinking_temperature"` 指定・無効化に対応し、`temperature=0` / `top_k=1` の貪欲デコードは上書きしない）に対応しました。
8. **`v0.3.0` オプトイン DFlash2 ツリー検証（`--dflash2-tree`）& `v0.4.0` ロスレス `1.26x` 9K Prefill**：`v0.3.0` ではオプトインかつロスレスな確率誘導 `T_v=8` ツリー検証（`--dflash2-tree`：`B=1` 散文貪欲デコード `+19.8%`、`B=4` で線形 `T_v=8` 比 `+9.4%`）を追加。`v0.4.0` では 4-query 共有和集合 QSA（共有メモリ bitonic ソート + 厳密 `sum8` リダクションを備えた `q4_qsa_fp_gqa_tc_tq4`、単体 `4.30x–6.72x`）、高速 256E MoE ソート + BF16 活性化 `t128` GU & ゼロアトミック `O128` Down（MoE Prefill `1.31x`）、および `M>512` Hyper-Connections（`bf16x_hc_di_pf` `NT=2`、`bf16x_hc_up_64x128`）により決定論的大 `M` Prefill を高速化し、`1K` `+14.8%`（`311.18 ms`）・`9K` `+25.9%`（`2,934.82 ms`、`3,117.7 tok/s`）を達成しつつ `175/175` カーネルの `0B/0B` スピルと `chunk=256/1024` 完全等価を維持しています。詳細は [docs/BENCHMARKS.md#d-v040-lossless-1k9k-prefill-optimization-115x126x-over-v030-deterministic-sm_121a](docs/BENCHMARKS.md#d-v040-lossless-1k9k-prefill-optimization-115x126x-over-v030-deterministic-sm_121a) を参照してください。
9. **`v0.5.0` ロスレス Hybrid Tree+Block DFlash2 検証（`--dflash2-tree`、`DFLASH2_TREE=1`）**：ツリー投機デコードを適応型 `T_v in {4, 8}`（`tree4` / `tree8`）、非復元抽出 Gumbel-Top-K 確率ツリー展開（Gumbel キー非参照の確率誘導親選択）、GPU 常駐 `cuda_dflash2_accept_tree` Hybrid Tree+Block 検証（分岐ノードの逐次非復元残差検証＋非分岐サブツリーへの Sun et al. ブロック検証）および GPU 駆動 `tree_commit_dev` + `run_ingest_taps_batch_dev`・C 高速化 `q4_ple_batch_tree_row_ids` + `col0_buf` プリフェッチへ刷新しました。`B=1` 貪欲で `79.04 / 81.60 / 141.01 / 140.79 tok/s`（線形適応比 `+2.0%`–`+19.8%`）を達成し、`v0.3.0` の `T=0.9` 低下（`-6.3%`–`-11.8%`）を **`+9.3%`–`+17.8%`**（`pp0` `tree_adaptive`：prose `90.10`、code `89.24`）および **`+3.1%`–`+12.5%`**（`pp15` `tree_adaptive`：`80.38` / `80.85`）へ逆転、`B=4` でも貪欲 `214.07 tok/s`（`tree4`、`+5.9%`、`48.18 ms/step`）・`T=0.9` `215.78 tok/s`（`tree8`）を記録しました。全 `186/186` カーネルで `0B/0B` スピル、5 万回 CPU/GPU モンテカルロ不偏性検証（`L1 < 0.025`）、`>2048` スパース QSA 完全一致、`PLE mincore_pages=0` を達成しています。詳細は [docs/BENCHMARKS.md#e-v050-lossless-hybrid-treeblock-dflash2-verification-adaptive-t_v-in-4-8](docs/BENCHMARKS.md#e-v050-lossless-hybrid-treeblock-dflash2-verification-adaptive-t_v-in-4-8) を参照してください。
10. **`v0.5.1` 共有プレフィックス分割チェックポイント & `S=8` ストライプ MoE と `v0.6.0` ロスレス `0-ULP` 単一ストリーム `1M` QSA 高速化**：`v0.5.1` では 64-token 境界アライン済み分割チェックポイントのキャプチャ・復元（HTTP ストリーミング TTFT `1,186.65 -> 344.18 ms`、`3.45x`）と L2 常駐 `S=8` 列ストライプ MoE Prefill（`9K` `2,860.22 ms`、`3,199.1 tok/s`）を追加しました。`v0.6.0` では `B=1` ネイティブ `1M` コンテキスト向けに 256-thread shared-K 8-shfl `bfly` + 並列 radix top-k（`T<=8` decode/verify `10L` `2.82x–3.42x`）と 2-pass pilot-threshold FP16-TC フィルタ＋決定的フォールバック（`1M T=1024` `10L` `466.4 -> 66.03 ms`、**`7.06x`**、実テキストフォールバック率 `0%`）を実装し、40 層ネイティブ `1M fp16` コールド Prefill を `1,638.9`（`639.7s`）から **`2,831.5 tok/s`**（**`369.96s`**、**`1.73x`**）へ引き上げ、`pos=1M` 純 decode **`42.99 tok/s`**（`23.22 ms`）／DFlash2 Tree **`79.07 tok/s`** を達成しました。さらに非重複 61 ファイル `1M` 高難度 NIAH（最深部 `1%`、`>50%` 3 ニードル、`15/54/72/91/97%` 4 版改訂チェーン）すべてに合格し、`208/208` カーネル `0B/0B` スピル、`41/41` ユニットテスト合格、`compute-sanitizer` 0 エラー・0 ハザード（`_QSA_IDX_SCORE_TREE_EXTRA_TMPL` の RoPE shared-memory WAR race 修正を含む）を達成しています。詳細は [docs/BENCHMARKS.md#g-v060-native-1m-single-stream-b1-qsa-indexer--top-k-acceleration-lossless-0-ulp](docs/BENCHMARKS.md#g-v060-native-1m-single-stream-b1-qsa-indexer--top-k-acceleration-lossless-0-ulp) を参照してください。
11. **`v0.7.0` ロスレス DFlash2 Tree & Small-`M` 検証高速化（`B=1..4`・ネイティブ `B=3`）と提供品質・安定性強化**：`M=3` NVFP4 `shx` ドラフトヘッド、ネイティブ `B=3`（`3x4, M=12`）グラフ＋`prefer_bf16tc=use_ro_gdn`、128-thread TC Split-K Union QSA、Dual-BF16 パイプライン化 `cuda_bf16_router_tc` + 0-ULP 融合ルーターソート、`bf16x_hc_down_inj` K-split（`17 <= M <= 32`）＋`_MXFP8_GEMM_SMALLM_BF16TC_SHX_TMPL`（`M <= 32`）、GDN ツリー SMEM ステージング、およびツリー対応投機 PLE プリフェッチ（`q4_ple_spec_build_rids_tree`）により、40 層 DFlash2 Tree 実測を `1x4` `102.8`・ネイティブ `3x4` **`233.9`**・`4x4` **`287.0`**・`4x8` **`251.6 tok/s`** へ高速化しました（Target Verify **`-4.1%`～`-20.8%`**、`PLE mincore_pages=0`、`spec_prefetched_total=27,648`）。あわせて正確性と運用安定性も強化しています：`stop` 設定時の `<think>` 突入前および `finish()` でのバッファ吐き出し、全 6 系統の CPU/C/CUDA サンプラーでの `min_p <= 1.0` 対応、ウィンドウ／オンデマンド拡張型スロット MRoPE（`512` 行テール/`2048` 行拡張/dirty HWM リセット）、デフォルトチェックポイント上限の `6.0 GiB` 化と SSD `capture_limit_bytes` 計上、decode 後の `_slot_last_hyper_x` 無効化、マルチモーダルチェックポイントの `rope_delta` + テール MRoPE 保存、`generate_batch_greedy`/`generate_mtp` の容量境界修正、さらに PLE タイムアウト隔離・thinking 途中温度切替・ワーカー致命的エラー終了（`fae90ee`）を実装しています（`226/226` `sm_121a` `0B/0B` スピル、8 スイート **`68/68`** 単体テスト PASS）。詳細は [docs/BENCHMARKS.md#h-v070-lossless-dflash2-tree--small-m-verify-acceleration-native-b3-qsa-tc-union-fused-router-speculative-ple](docs/BENCHMARKS.md#h-v070-lossless-dflash2-tree--small-m-verify-acceleration-native-b3-qsa-tc-union-fused-router-speculative-ple) を参照してください。
12. **`v0.8.0` ロスレス DFlash2 ドラフター TC Attention・ゼロ同期 GPU チェイニング & Small-`M` HC81 高速化**：causal モードの `T_v=4` ドラフト向けに `blk_eff = d_eff + 1` 切り詰め（`dflash2_qwen4.py`）と Shared-KV BF16 Tensor Core DFlash2 Attention（`_DFLASH2_ATTN_TC_PART_TMPL`、5 層 Attention **`3.1x–5.4x`** 高速化、`0.082–0.115 ms`）を導入し、単一 CUDA stream 上で `draft_graph -> vpre` をゼロ同期チェイニング（`chain_vpre_dst`、`_ev_draft_done`、`vpre_already_launched`、`sync_commit` prefetch 終了処理）。さらに `17 <= M <= 32` の `bf16x_hc_down_inj_ks` と `bf16x_hc_up_mix` へ BF16 `xn`（`KT == 8` 時 `w=8, tc=8`、コールド 40 層 `80-HC M=32` **`+25.3%`** / `-1.083 ms`）を通しつつ、`M <= 16` の FP32 `xn` と `B=1`（`M <= 8`）の `0-ULP` FP32 厳密一致を保持しました。Prefill 融合 `cuda_router_topk_xbf16`（`0-ULP`）および Tree `{4, 8}` 適応型 `T_v` しきい値再調整により、`1x4` **`+8.2%`**（`96.92 -> 104.85 tok/s`）、`2x4` `+2.9%`、`4x4` `+2.1%`、`4x8` **`+3.4%`**（`237.06 -> 245.01 tok/s`）を達成（`239/239` `sm_121a` `0B/0B` スピル、コア **47/47** / 8 スイート **70/70** PASS）。詳細は [docs/BENCHMARKS.md#i-v080-lossless-dflash2-drafter-tc-attention-zero-sync-gpu-chaining--small-m-hc81-acceleration](docs/BENCHMARKS.md#i-v080-lossless-dflash2-drafter-tc-attention-zero-sync-gpu-chaining--small-m-hc81-acceleration) を参照してください。
13. **`v0.9.0` オプトイン GPU 常駐 PLE（`--ple-resident`）・Conv1D リングバッファ状態 & 直接 GGUF 変換（`pack_qwen4.py --gguf`）**：オプトインの GPU 常駐 PLE（`--ple-resident` / `PLE_RESIDENT=1`、チャンク化 `O_DIRECT` 読み込みで `ple_mincore_pages=0` 維持、`cuda_ple_resident_gather`、ゼロ同期 GPU チェイン、`generate_greedy` 1-tok/マルチ token および DFlash2 block/tree 共通パス；`decode_b1` `55.33` `+2.3%`・`blk_1x8` `136.31` `+1.8%`・`blk_4x8` `475.98 tok/s` `+2.3%`、一方 `tree_4x4`/`4x8` が優位な NVMe `O_DIRECT` + `io_uring` をデフォルト維持）、`R=16`（GDN `D=1`）/ `R=32`（PLE `D=3`）の 10 種の `conv1d_ring_*` カーネル（`pos=33` で `0-ULP` 正規 `(s_len, C)` `PrefixCheckpoint` 互換）、および `pack_qwen4.py --gguf` 直接ストリーミング変換（`--ple-fmt`、`--tokenizer-dir`、PR `#19722`/`#19530`、`_untile_gdn_v_heads` GDN V-head アンタイリング、アトミック `.staging` 切替 & ロールバック、NextN/MTP 出力、`qwen4exp.attention.recurrent_layers` スライス、事前 `tiktoken.model` 検証）を追加し、`test_gguf_oracle_qwen4.py` が `166777c` と固定版 `bbb064c` の双方で `5/5` PASS（`256/256` `sm_121a` `0B/0B` スピル、11 スイート **`82/82`** 単体テスト `0` スキップで PASS）。詳細は [docs/BENCHMARKS.md#j-v090-opt-in-gpu-resident-ple-ring-buffer-conv1d-state--direct-gguf-compatibility](docs/BENCHMARKS.md#j-v090-opt-in-gpu-resident-ple-ring-buffer-conv1d-state--direct-gguf-compatibility) を参照してください。
14. **`v0.10.0` ネイティブ `sm_121a` MXFP8 ルーテッド MoE・ロスレス Context Copy DFlash2 & 思考トークン上限**：ネイティブ `sm_121a` MXFP8 ルーテッド MoE（`--expert-fmt mxfp8`、`MXFP8ExpertStack`、融合 Gate+Up+SiLU 量子化 `cuda_mxfp8_moe_grouped_tc_gu_q` ＋ Prefill CUDA Graph 向け `S=4` 列ストライプ Down `cuda_mxfp8_moe_grouped_tc_down_wsum_striped`：`7.9362 -> 7.7310 ms/L`・`+2.59%`・`0-ULP`・`7.3K` 実機 TTFT `-47.3 ms`）、DFlash2 Tree 内ロスレス Context Copy 投機（増分 3-gram `ContextCopyIndex`、Mode A 8-token 線形バイパス＋ Mode B 4+4 Hybrid Tree 接合、`has_q=2` GPU 分離・ホスト互換フォールバック・`/health` 指標・`--no-context-copy` / `CONTEXT_COPY=0`；逐次コード編集 `temp=0/1` **`189.62`/`189.21 tok/s`**・一致率 `81.0%`、貪欲編集 `102.08 -> 106.58 tok/s`）、全デコード/投機経路での思考トークン上限（`--default-max-thinking-tokens`、`DEFAULT_MAX_THINKING_TOKENS`、リクエスト別 `"max_thinking_tokens"`）、常駐 PLE バッチ MTP、および GGUF アトミック公開ロックを追加（`266/266` `sm_121a` `0B/0B` スピル、コア **52/52**・14 スイート **`94/94`** 単体テスト `0` スキップで PASS）。詳細は [docs/BENCHMARKS.md#k-v0100-native-sm_121a-mxfp8-routed-moe-prefill-striped-quantdown-lossless-context-copy-dflash2--thinking-token-budget](docs/BENCHMARKS.md#k-v0100-native-sm_121a-mxfp8-routed-moe-prefill-striped-quantdown-lossless-context-copy-dflash2--thinking-token-budget) を参照してください。
15. **`v0.10.1` `BT<=12` QSA `split_k=24` 統一・チェックポイント HTTP リトライ・MXFP8/NVFP4 実 40 層完全パリティ & `4K–195K` 負荷再検証**：`cuda_qsa_flash_attn` と `cuda_qsa_flash_attn_tree` を `split_k = 24 if BT <= 12 else 4` へ統一（`get_kernel_sources()` の `bmtp_qsa_fd_s1_bm_t3` / `qsa_fd_s1_nvfp4_bm_t4` も `SPLIT_K=24` へ同期）し、`B=4, T=3` バッチ MTP の密 QSA online-softmax リダクション差を解消して 40 層 MXFP8・NVFP4 双方で `iso_cos >= 1.000000` と `vs_B1_GEMV min_cos = 1.000000` を達成（`ctx=1024` 単層 `1.647 -> 1.343 ms`、`memcheck` エラー 0）。`checkpoint.py` に有界指数バックオフ HTTP Range リトライ（一時的切断/タイムアウト/5xx/短読みは最大 5 回再試行、非一時的 `4xx` は即時失敗）を追加し、`test_parity_real_qwen4.py` の僅差 top-2 入れ替え許容を MXFP8 W8A8 prefill 対 W8A32 decode のみに限定しました。さらに実機 `:8892` での `4K–195K` 過思考／反復ループ再検証（`low`/`high` とも `0/14` ループ・リコール `100.0%`、強制上限 `low` `0/14`・`high` `5/14`）を含め、コア **53/53**・14 スイート **96/96**＋実 40 層 MXFP8 **3/3** & NVFP4 **3/3** がすべて PASS（`0` スキップ）しています。詳細は [docs/BENCHMARKS.md#l-v0101-unified-qsa-split_k24-checkpoint-http-retries--full-mxfp8nvfp4-40l-parity](docs/BENCHMARKS.md#l-v0101-unified-qsa-split_k24-checkpoint-http-retries--full-mxfp8nvfp4-40l-parity) を参照してください。
16. **`v0.11.0` V2 レジスタ重み MXFP8 MoE Prefill/Verify・厳格化 `6-gram` Context Copy・`--ple-dir` 内蔵 NVMe 移行**：V2 レジスタ重み MXFP8 MoE Prefill カーネル（`TILE_M=128, K_STEP=128, stripes=8`、`0B/0B` スピル、`@TinyJit` `M=1024` 偏斜 `7.003 -> 4.066 ms` `1.72x`・`174.7 GB/s`、準均一 256E `4.547 ms`・`182.6 GB/s`、`0-ULP`）および Verify 64-lane `R=2` カーネル（`1024 < I <= 2048`、偏斜 `M=32 +16.8%`・`0.920 ms`、`0-ULP`）を追加しました。DFlash2 Context Copy は `6-gram / bucket=16 / mlen>=10 / cont>=4` の全スロットバイパスへ厳格化し（デッドコードの Mode B 混接を削除）、`--no-warmup` コンパイルプール保持修正、`--max-reasoning-effort`・`--prefill-decode-steps=2` を導入しました。さらに `--ple-dir`（`PLE_DIR`）により `20.1 GB` のホット `ple_packed_mxfp8.bin` と `PREFIX_SSD_GB=32` を内蔵 PCIe NVMe へ移行し（静的ウェイトは `MODEL_DIR` に維持）、実機 `:8892` 計測で 8K Prefill が `4.63 -> 3.39s`（`2,637.1 tok/s`、**`+36.31%`**）、`P1` `132.66 tok/s`（**`+4.03%`**, EXACT）、`P6` `112.98 tok/s`（**`+5.51%`**, EXACT）、`P7` `99.86 tok/s`（**`+6.06%`**）、`ple_mincore_pages=0` を確認しました。`269/269` `sm_121a` ゼロスピル監査・`test_mxfp8_moe_qwen4.py`（`5/5`）・`test_server_qwen4.py`（`14/14`）・`eval_gb10.py --mode static`（`25/25`）がすべて PASS しています。詳細は [docs/BENCHMARKS.md#m-v0110-v2-register-weight-mxfp8-moe-prefillverify-hardened-context-copy--nvme-ple](docs/BENCHMARKS.md#m-v0110-v2-register-weight-mxfp8-moe-prefillverify-hardened-context-copy--nvme-ple) を参照してください。
17. **`v0.11.1` ロスレス動的 DFlash2 ツリー検証・非 Qwen4 `t128` ガード・実 40 層オフライン MXFP8 パリティ完了**：`_DFLASH2_ACCEPT_TREE_TMPL`（`smem -> 928B`、`0B/0B` スピル）および `_verify_dflash2_tree_step` から動的ツリーの `is_chain` / `len(ch_list) == 1` Block-Verify ショートカットを削除し、サンプル済みドラフトトークンに依存する動的ツリートポロジーでの約 `3%` TVD 周辺バイアスを解消しました（TVD `0.0309 -> 0.0033` / `0.0344 -> 0.0028`、固定長チェーン向け `cuda_dflash2_accept_block` は維持）。さらに `_moe_forward_mxfp8` へ `(tile_m <= 64 or (D // 4) % 128 == 0)` の非ストライプ V2 安全フォールバックを追加し、`_NVFP4_SEP_DOT_HW` の重複デッドコード 14 行を削除、`test_parity_real_qwen4.py` に `QWEN4_PLE_DIR` を接続しました。`v0.11.1` では **269/269** `0B/0B` スピル、`eval_gb10.py --mode static`、`test_dflash2_qwen4.py`（`19/19`）、`test_context_copy_dflash2_qwen4.py`（`5/5`）、`test_mxfp8_moe_qwen4.py`（`6/6`）、実 40 層オフライン MXFP8 パリティ（`3/3`、`393.0s`、`PLE mincore_pages=0`）がすべて PASS し、実機 `:8892` で `P2 (T=1.0)` `76.60 tok/s`（`+9.88%`）、`P5 8K Prefill` `2,664.7 tok/s`（`+1.05%` vs `v0.11.0` / `+37.73%` vs Arm A）、貪欲 `EXACT` 一致、ならびに Needlefish `public87` `low-x1`（`0.00%` FP、`54.15 tok/s` 加重デコード）および `c=1/c=4` 分散監査を確認済みです。詳細は [docs/BENCHMARKS.md#n-v0111-lossless-dynamic-dflash2-tree-non-qwen4-mxfp8-guard--full-40l-offline-mxfp8-parity](docs/BENCHMARKS.md#n-v0111-lossless-dynamic-dflash2-tree-non-qwen4-mxfp8-guard--full-40l-offline-mxfp8-parity) を参照してください。
18. **`v0.12.0` ネイティブ層別混合 `MXFP8 + NVFP4` MoE（`L0..L13` MXFP8 / `L14..L39` NVFP4）**：40 層単層・マルチプロンプト感度スイープ（`779.8s`、`mixed_moe_sensitivity_40l.json`）により、量子化感度が層種別（QSA vs GDN）ではなく深さ前面（`L00..L13` `mp_mean_kl = 0.0130–0.0184`、対して `L26..L39` `0.0009–0.0040`）に集中することを実証しました。`L0..L13` を MXFP8、`L14..L39` を NVFP4 で構成することで、フル MXFP8 比 **`9.14 GiB` 削減**（GPU 重み `26.269 GiB`）しつつ、ゲート 3 精度（`B=1 cos 0.991952 / KL 0.0220`、`11-pos mean_KL 0.0432`）と 40 層 `test_parity_real_qwen4.py`（`3/3`, `304.1s`）を完全維持しています。あわせて `pack_qwen4.py` へ `--expert-fmt mixed`・`--mxfp8-layers`・ロスレスシャード再構成（`--mix-from-mxfp8` + `--mix-from-nvfp4`）・GGUF/HF 混合パック・`--skip-ple` を実装し（独立ゼロ symlink パックは `1,578/1,578` テンソル SHA-256 ビット完全一致を検証）、`model_qwen4.py` の全層 `expert_fmt` 判定（`"mixed(14mxfp8/26nvfp4)"`）、`verify_bf16_ref_40l.py` `--ple-dir`、`test_parity_real_qwen4.py` gate 2、`test_mxfp8_moe_qwen4.py` `test_06`（`7/7` PASS、`test_packed_reader_qwen4` `2/2`、`test_server_qwen4` `14/14`、`eval_gb10.py --mode static` PASS）を追加しました。実機 `:8892`（`PLE mincore=0`）では 8K Prefill **`2,901.2 tok/s`**（`+8.88%`）、decode **`+15.5%–28.4%`**（`P1 169.18`・`P3 224.04`・`P4 231.60 tok/s`）、`B=2` **`+22.7%–25.6%`**（`138.75`/`118.23 agg`）、14 ターン `4K–195K` `low` 負荷試験 `0/14` ループ・`100%` リコール・**`70.31 tok/s`**（`+22.9%`）、Needlefish `public87 low-x3`（261 ドロー）で **`83.06%`** リコール・**`0.00%`** FP・**`91.53%`** 均衡（プール済み純 MXFP8 `low` 比 `+4.37 pp`、加重デコード **`61.37 tok/s`**）を達成しました。詳細は [docs/BENCHMARKS.md#o-v0120-per-layer-mixed-mxfp8-nvfp4-moe-l0l13-mxfp8-l14l39-nvfp4](docs/BENCHMARKS.md#o-v0120-per-layer-mixed-mxfp8-nvfp4-moe-l0l13-mxfp8-l14l39-nvfp4) を参照してください。

## クイックスタート

### 1. 前提条件

- **ハードウェア**：NVIDIA DGX Spark（GB10、`sm_121a`、128 GiB ユニファイドメモリ）、CUDA Toolkit（`PATH` に `nvcc` があること）、NVMe ストレージ（パック済み重みに `>= 45 GiB` 空き容量；生シャードを保持する場合はピーク時 `>= 150 GiB`）。
- **ソフトウェア**：Python 3.12、NumPy、および上流の素の [TinyGrad](https://github.com/tinygrad/tinygrad)（改変なし HCQ の `bbb064c` で検証済み）。任意：`urllib3` は `verify_bf16_ref_40l.py` を実行する場合のみ必要です。

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
# 任意：verify_bf16_ref_40l.py を実行する場合のみ必要
# pip install urllib3

export DEV=CUDA
export HCQ_RUNTIME_DEV=CPU:CLANG
export PATH=/usr/local/cuda/bin:$PATH
# 任意：ターゲット SM アーキテクチャの上書き（GB10 のデフォルトは sm_121a）
# export QWEN4_NVCC_ARCH=sm_121a
```

### 2. 任意：大容量ダウンロード不要のハードウェアプローブ

チェックポイントシャードをダウンロードする前に、`sm_121a` NVFP4/MXFP8/`bf16x` コンパイル、Tensor Core 実行、および Hugging Face HTTP Range の精度を確認できます。

```bash
python probe_gb10.py
```

### 3. `Qwen/Qwen4-35B-A3B` のパッキング（`105.84 GiB` BF16 -> `41.02 GiB` パック済み）

`pack_qwen4.py` は Hugging Face から生の BF16 シャードをストリーミング取得し、GPU 重み（23 シャード計 `21.347 GiB`：NVFP4 ルーテッドエキスパート、MXFP8 dense 射影、ロスレス `bf16x` LM head + HC 射影、および 1 層 Hybrid MTP）を量子化して、NVMe PLE フラットテーブル（`ple_packed_mxfp8.bin`、`19.670 GiB`）を書き出し、`--keep-raw` を指定しない限り処理済みの生シャードを逐次削除します。

```bash
export QWEN4_MODEL_DIR=/path/to/qwen4-35b-a3b/packed
python pack_qwen4.py --out-dir "$QWEN4_MODEL_DIR" --raw-dir /path/to/qwen4-35b-a3b/raw

# 任意：HTTP Range 経由で 851.8 MiB BF16 Vision タワー（visual.safetensors、333 テンソル）を追加パック
python pack_qwen4.py --pack-vision --out-dir "$QWEN4_MODEL_DIR"

# 任意：カスタム BF16 フォークや事前量子化済み ModelOpt `NVFP4` + `F8_E4M3` PLE チェックポイントも `--repo <hf_owner/model>`（`--revision <rev>`）でそのまま変換可能（エキスパートは再量子化なし・ロスレスで結合）：
# python pack_qwen4.py --repo <owner/model> --out-dir "$QWEN4_MODEL_DIR" --raw-dir /path/to/raw
# python pack_qwen4.py --repo <owner/model> --pack-vision --out-dir "$QWEN4_MODEL_DIR"

# 任意：層別混合精度 MXFP8+NVFP4 の新規パック／既存パックからのロスレス再結合（v0.12.0、L0..L13 MXFP8 + L14..L39 NVFP4、GPU 26.269 GiB）：
# python pack_qwen4.py --expert-fmt mixed --mxfp8-layers 0-13 --out-dir "$QWEN4_MODEL_DIR" --raw-dir /path/to/raw
# python pack_qwen4.py --mix-from-mxfp8 /path/to/mxfp8/packed --mix-from-nvfp4 /path/to/nvfp4/packed \
#   --mxfp8-layers 0-13 --out-dir "$QWEN4_MODEL_DIR" --skip-ple
```

`pack_report.json` で確認された量子化精度下限：NVFP4 ルーテッドエキスパート（`123/123`）`min cos = 0.995468`、MXFP8 dense（`328/328`）`min cos = 0.999611`、MXFP8 PLE `min cos = 0.999645`。

#### 動作確認済みのドロップイン対応 Hugging Face チェックポイント

本リポジトリは推論エンジンとパッカーのコードのみを提供し、重みの再アップロードは行いません。各チェックポイントは元のライセンスのもと上流の Hugging Face リポジトリから直接取得されます。その他の `Qwen4-35B-A3B` ベース BF16 や NVIDIA ModelOpt `NVFP4`（+ `F8_E4M3` PLE）派生モデルも、`pack_qwen4.py --repo <owner/model>`（Vision 搭載時は `--pack-vision` を併用）と `QWEN4_MODEL_DIR=<packed_dir> ./serve.sh start` によりそのまま利用できます。

| Hugging Face チェックポイント | 元の形式・構成 | パック後容量 | パック引数・検証メモ |
|---|---|---|---|
| [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B) | 公式 BF16（`105.84 GiB`）+ Vision + MTP | `21.347 GiB` GPU（`1,620` テンソル）+ `19.670 GiB` MXFP8 PLE | デフォルト（`--repo` 省略可）；40 層パリティ & ベンチマーク基準モデル |
| [`dealignai/Qwen4-35B-A3B-UNCENSORED-NVFP4`](https://huggingface.co/dealignai/Qwen4-35B-A3B-UNCENSORED-NVFP4) | コミュニティ事前量子化済み ModelOpt `NVFP4` + `F8_E4M3` PLE + Vision + MTP | `21.347 GiB` GPU（`1,620` テンソル）+ `19.670 GiB` MXFP8 PLE | `--repo dealignai/Qwen4-35B-A3B-UNCENSORED-NVFP4`（+ `--pack-vision`）；40 層ルーテッド NVFP4 エキスパートを再量子化なしでロスレス結合；Vision、`B=4`、DFlash2 Tree E2E 検証済み |
| [`OBLITERATUS/Qwen4-35B-A3B-OBLITERATED`](https://huggingface.co/OBLITERATUS/Qwen4-35B-A3B-OBLITERATED) | コミュニティ BF16 + Vision（MTP 層なし） | `20.855 GiB` GPU（`1,574` テンソル）+ `19.670 GiB` MXFP8 PLE | `--repo OBLITERATUS/Qwen4-35B-A3B-OBLITERATED`（+ `--pack-vision`）；`nvfp4_experts min cos = 0.995468`；Vision & DFlash2 Tree E2E 検証済み（MTP 欠落時は `mtp` を自動無効化） |
| [`RadixArk/Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) | 5 層 DFlash2 投機デコード・ドラフター | `config.json` + `model.safetensors` | 上記すべてのターゲット重みに対し `--dflash2` / `--dflash2-tree` で共通利用可能 |

### 4. 任意：DFlash2 ドラフター重みのダウンロード

ブロック拡散による投機的デコード（`180–187 tok/s`）を利用する場合は、[`RadixArk/Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2)（`config.json` + `model.safetensors`）をダウンロードしてください。

```bash
export QWEN4_DFLASH2_DIR=/path/to/qwen4-35b-a3b-dflash2
pip install huggingface_hub
hf download RadixArk/Qwen4-35B-A3B-Dflash2 --local-dir "$QWEN4_DFLASH2_DIR"
```

### 5. オフライン合成単体テスト & `sm_121a` ゼロスピル監査（チェックポイント不要）

量子化テスト、`sm_121a` PTXAS `0B/0B` スピル監査、FP64 カーネルパリティ、4 層合成エンドツーエンド MTP / DFlash2 / マルチストリームバッチ / Radix+SSD `PrefixCheckpointCache` / NVFP4 KV / Device-Accept / HTTP サーバーテスト、および Qwen4 BPE ゴールデンテストを実行します。

```bash
python -m unittest -v \
  test_m0_qwen4.py \
  test_model_qwen4.py \
  test_mtp_qwen4.py \
  test_dflash2_qwen4.py \
  test_batch_multiway_qwen4.py \
  test_server_qwen4.py \
  test_vision_qwen4.py \
  test_hibana_ideas_qwen4.py

# または静的ハイジーン検査 + PTXAS スピル監査のみを実行（推論用モデル不要）：
python test_hibana_ideas_qwen4.py --cpu-only
python scripts/eval_gb10.py --mode static
```

### 6. CLI 推論 & ベンチマーク（`run_qwen4.py`、Contract A）

```bash
# 純粋な B=1 decode（デフォルト契約：enable_mtp=False）
python run_qwen4.py --model-dir "$QWEN4_MODEL_DIR" --max-context 32768 --ple-cache-mb 2048 --bench

# 内蔵 1 層 Hybrid MTP（K=2、コンパクトグループ化 MoE、NVFP4 ドラフト LM head）
python run_qwen4.py --model-dir "$QWEN4_MODEL_DIR" --max-context 32768 --ple-cache-mb 2048 --mtp --bench

# 純粋 TinyGrad DFlash2（block_size=8、適応型 T_v ∈ {4, 8}、0-ULP ロスレス；任意の --kv-format nvfp4）
python run_qwen4.py --model-dir "$QWEN4_MODEL_DIR" --dflash2 "$QWEN4_DFLASH2_DIR" \
  --max-context 32768 --ple-cache-mb 2048 --bench

# 実験的 3.56x 省メモリ NVFP4 QSA KV キャッシュ（CLI 明示指定）
python run_qwen4.py --model-dir "$QWEN4_MODEL_DIR" --dflash2 "$QWEN4_DFLASH2_DIR" \
  --kv-format nvfp4 --max-context 262144 --ple-cache-mb 2048 --bench

# 256K FP16 KV マルチストリーム並列スケーリング（B=1, 2, 4, 8 x 256K = 計 2M KV）
python run_qwen4.py --model-dir "$QWEN4_MODEL_DIR" --max-context 262144 --ple-cache-mb 2048 \
  --bench-batch 1,2,4,8 --max-tokens 128
```

### 7. OpenAI 互換 HTTP サーバー（`server_qwen4.py` / `./serve.sh`、Contract B）

`server_qwen4.py` は `GET /health`、`GET /v1/models`、`POST /v1/chat/completions`（SSE ストリーミング・非ストリーミング・OpenAI `image_url` 画像入力・`reasoning_content`・`tool_calls`・リクエスト単位の `"thinking_temperature"` と `"max_thinking_tokens"` 対応）、および `POST /v1/completions`（デフォルトポート `8892`）を提供します。`visual.safetensors` がある場合はネイティブ Vision を自動ロードし（`--vision` / `--no-vision`、`--allow-local-images`）、DFlash2 ツリーモード時はロスレス Context Copy が既定で有効化されます（`--no-context-copy` / `CONTEXT_COPY=0` で無効化可）。`--ple-dir`（`PLE_DIR`）を指定すると、ホットな `ple_packed.json` と `ple_packed_mxfp8.bin` のみを内蔵 PCIe NVMe 上に配置し、残りの静的ウェイトは `MODEL_DIR` に残せます。`./serve.sh` のデフォルトは `PREFILL_CHUNK=1024`、`PREFILL_DECODE_STEPS=1`（`--prefill-decode-steps`）、`DEFAULT_TEMPERATURE=0.6`、`DEFAULT_THINKING_TEMPERATURE=0.9` で（`""`・`none`・`off` で無効化、貪欲指定 `temperature=0` / `top_k=1` は常に維持）、`--default-max-thinking-tokens`（`DEFAULT_MAX_THINKING_TOKENS`）および `--max-reasoning-effort`（`MAX_REASONING_EFFORT`）にも対応します。

```bash
# マルチストリーム・バッチ DFlash2 の直接起動（--dflash2-tree で Hybrid Tree+Block 検証を有効化、チャンク化 Prefill 1024）
python server_qwen4.py \
  --model "$QWEN4_MODEL_DIR" \
  --dflash2 "$QWEN4_DFLASH2_DIR" \
  --dflash2-tree --max-checkpoints 48 \
  --max-context 262144 --max-batch 4 --prefill-chunk 1024 --ple-cache-mb 2048

# ネイティブ 1M（1,048,576）コンテキスト単一ストリーム（B=1）起動例：
python server_qwen4.py \
  --model "$QWEN4_MODEL_DIR" \
  --dflash2 "$QWEN4_DFLASH2_DIR" \
  --dflash2-tree --max-context 1048576 --max-batch 1 --prefill-chunk 1024 --ple-cache-mb 2048

# または serve.sh プロセスグループ管理ラッパー経由（デフォルト MAX_CHECKPOINTS=48、MAX_CHECKPOINT_GB=6.0、DEFAULT_THINKING_TEMPERATURE=0.9、DFLASH2_TREE=0；DFLASH2_TREE=1、KV_FORMAT=nvfp4、DEVICE_ACCEPT=1、PREFIX_SSD_DIR=... に対応）
QWEN4_MODEL_DIR="$QWEN4_MODEL_DIR" QWEN4_DFLASH2_DIR="$QWEN4_DFLASH2_DIR" DFLASH2_TREE=1 ./serve.sh start
# O_DIRECT SSD Radix プレフィックス・オフロード有効時：
QWEN4_MODEL_DIR="$QWEN4_MODEL_DIR" QWEN4_DFLASH2_DIR="$QWEN4_DFLASH2_DIR" \
  PREFIX_SSD_DIR=./prefix_ssd PREFIX_SSD_GB=16 ./serve.sh start
./serve.sh status
./serve.sh stop

# Batched MTP K=2 サーバー（QWEN4_DFLASH2_DIR を省略）
QWEN4_MODEL_DIR="$QWEN4_MODEL_DIR" ./serve.sh start

# 投機的デコード・プレフィックスチェックポイント無効の純粋な B=1 サーバー
QWEN4_MODEL_DIR="$QWEN4_MODEL_DIR" MTP=0 MAX_BATCH=1 MAX_CHECKPOINTS=0 ./serve.sh start
```

### 8. 実チェックポイント・パリティゲート（フル 40 層モデル）

必ず **最初にゲート 3（`verify_bf16_ref_40l.py`）を実行** してください。HTTP Range により Hugging Face から未量子化フル 40 層 BF16 重みをストリーミング取得し（計 `13.807 GiB` 転送、巨大ファイルのディスク書き込みなし）、`test_parity_real_qwen4.py` 内のゲート 2b に必要な約 11.7 MiB のローカル参照 NPZ キャッシュを作成します。

```bash
# ステップ A：ゲート 3 —— 独立した 40 層ストリーミング未量子化 HF BF16 参照（ローカル参照キャッシュ作成）
python verify_bf16_ref_40l.py --reuse-cache

# ステップ B：ゲート 1・2・2b —— 単層 HF BF16 パリティ、40 層 248K 語彙 logits パリティ、
# Batched MTP / コンパクト B=2 / GPU Top-64 / PrefixCheckpointCache パリティ
python -m unittest -v test_parity_real_qwen4.py
```

## リポジトリ構成

| ファイル | 行数 | 役割 |
|---|---:|---|
| [cuda_kernels_qwen4.py](cuda_kernels_qwen4.py) | 27,800 | `sm_121a` CUDA/PTX カーネル（`269/269` ゼロスピル）：MXFP8/NVFP4、V2 レジスタ重み MXFP8 Prefill 融合 `gu_q` + `S=8` Striped Down & Verify 64-lane `R=2`、Dual-BF16 router TC + 融合ソート/`xbf16`、`S=8` Striped BF16-TC MoE、GDN、リング `conv1d`、1M QSA（FP16/NVFP4 KV, Indexer+Top-K, 128t TC Union）、TC DFlash2 Attn + ロスレスデバイス検証（`has_q=2` Context Copy、`928B` tree smem）、GPU 常駐 PLE gather |
| [model_qwen4.py](model_qwen4.py) | 8,995 | 40 層 `Qwen4TinygradModel`、MXFP8 / NVFP4 / 混合精度（`mixed(n_mx mxfp8/n_nv nvfp4)`）MoE ローダー、Prefill/Decode/MTP/DFlash2（`B=1..4`・6-gram 全スロット `ContextCopyIndex` バイパス）ランナー、GPU 常駐 PLE（バッチ MTP 含む）+ リング `conv1d`、ウィンドウ MRoPE、分岐 `PrefixCheckpointCache`（`align=64`） |
| [ple_nvme.py](ple_nvme.py) | 3,419 | NVMe `O_DIRECT` + `io_uring` ソート済みバッチリーダー + S3-FIFO ホットキャッシュ + ツリー投機 PLE プリフェッチ + オプトイン `O_DIRECT` 分割 GPU 常駐 PLE（`mincore=0`） |
| [server_qwen4.py](server_qwen4.py) | 2,845 | OpenAI 互換 HTTP/SSE サーバー、画像入力、thinking 温度切替 & `"max_thinking_tokens"`・`--max-reasoning-effort` 上限、`stop`+`<think>` 保護、`max_checkpoints=48` / `6.0 GiB`、Radix/SSD、1M、`--ple-dir`、`--prefill-decode-steps`、`--dflash2-tree`、`--no-context-copy`、`--kv-format`、`--ple-resident` |
| [bf16x_qwen4.py](bf16x_qwen4.py) | 2,484 | ロスレス 12-bit `bf16x` パッカー + Blackwell BF16 Tensor Core GEMM & HC（`17<=M<=32` K-split + BF16 `xn` 含む）カーネル |
| [cuda_runtime.py](cuda_runtime.py) | 2,146 | CUDA コンパイル（`sm_121a` / `QWEN4_NVCC_ARCH`）、`cuGraphLaunch` キャプチャ/ストリップ & ゼロ同期チェイン・デバイス検証 / 常駐 PLE ランナー |
| [pack_qwen4.py](pack_qwen4.py) | 1,939 | ストリーミング BF16 / `--repo` / `--expert-fmt nvfp4|mxfp8|mixed`（`--mxfp8-layers`、ロスレス `--mix-from-*`、`--skip-ple`） / ModelOpt / 直接 GGUF v2/v3（`--gguf` + アトミック公開ロック）-> 統合パッカー |
| [vision_qwen4.py](vision_qwen4.py) | 1,825 | 外部依存ゼロの画像デコーダ、バイキュービック前処理、27 層 `Qwen4VisionModel`、ViT FlashAttn/RoPE、3D インターリーブ MRoPE |
| [prefix_radix.py](prefix_radix.py) | 1,425 | 256-token Radix（デフォルト `6.0 GiB`、マルチモーダル `rope_delta` 保存）+ `align=64` 分岐 Split チェックポイント + 任意 CRC32 `O_DIRECT` NVMe SSD 階層 |
| [dflash2_qwen4.py](dflash2_qwen4.py) | 1,184 | 純粋 TinyGrad 5 層 DFlash2 ブロック拡散ドラフター + causal `blk_eff` 切り詰め、Hybrid Tree+Block `T_v` 制御 & チェイン非同期インジェスト |
| [encoding_qwen4.py](encoding_qwen4.py) | 867 | Qwen4 チャット & マルチモーダルプロトコル・エンコーダー（`EncodeSegment` 制御トークン分離）& アシスタント応答パーサー |
| [verify_bf16_ref_40l.py](verify_bf16_ref_40l.py) | 748 | ゲート 3：独立 40 層ストリーミング未量子化 HF BF16 参照フォワードパス（`--ple-dir` 対応） |
| [scripts/eval_gb10.py](scripts/eval_gb10.py) | 505 | 単一 GPU 静的ハイジーン / PTXAS + fast/mid 40 層評価ツール |
| [quant_sm121.py](quant_sm121.py) | 350 | NVFP4（`E2M1` + `E4M3` + FP32）・MXFP8（`E4M3` + `UE8M0`）量子化器および FP64 逆量子化器 |
| [probe_gb10.py](probe_gb10.py) | 261 | 大容量ダウンロード不要の HF HTTP Range ハードウェア & カーネル健全性プローブ |
| [tokenizer_qwen4.py](tokenizer_qwen4.py) | 241 | 外部依存ゼロの純粋 Python Qwen4 `tiktoken.model` BPE トークナイザ（`248,320` 語彙） |
| [run_qwen4.py](run_qwen4.py) | 234 | CLI エントリポイント（純粋 `B=1`、`--mtp`、`--dflash2`、`--dflash2-tree`、`--kv-format`、`--ple-resident`、`--bench`、`--bench-batch`） |
| [safetensors_io.py](safetensors_io.py) | 234 | 最小限・依存ゼロの safetensors リーダー & ライター |
| [serve.sh](serve.sh) | 226 | プロセスグループ管理型サーバー起動スクリプト（`run`/`start`/`stop`/`status`、デフォルト `MAX_CHECKPOINTS=48` / `MAX_CHECKPOINT_GB=6.0` / `DEFAULT_THINKING_TEMPERATURE=0.9` / `CONTEXT_COPY=1` / `DFLASH2_TREE=0` / `PLE_RESIDENT=0`、`PLE_DIR`・`PREFILL_DECODE_STEPS`・`DEFAULT_MAX_THINKING_TOKENS`・`MAX_REASONING_EFFORT` 対応） |
| [checkpoint.py](checkpoint.py) | 178 | Hugging Face チェックポイントマニフェスト & リトライ付き HTTP Range シャードクライアント（`4xx` 即時失敗） |
| `test_*.py`（15 スイート、`v0.12.0` 更新後 `test_mxfp8_moe_qwen4.py` `7/7`・`test_packed_reader_qwen4.py` `2/2`・`test_server_qwen4.py` `14/14`・`eval_gb10.py --mode static` `25/25`・混合 `L0..L13` 40L `test_parity_real_qwen4.py` `3/3` & ゲート 3 `verify_bf16_ref_40l.py` PASS、`0` スキップ；`v0.11.1` `test_dflash2_qwen4.py` `19/19`・`test_context_copy_dflash2_qwen4.py` `5/5`・40L MXFP8 `3/3`；ベースライン `3bf4dac` `99/99`、`v0.10.1` NVFP4 `3/3`） | 16,799 | 単体テスト、`269/269` `sm_121a` ゼロスピル監査、`eval_gb10.py --mode static`（`25/25`）、`test_mxfp8_moe_qwen4.py` / `test_context_copy_dflash2_qwen4.py` / `test_packed_reader_qwen4.py` / `test_gguf_oracle_qwen4.py`、合成 4L & 実 40L（`test_parity_real_qwen4.py`）パリティゲート |
| [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) | — | モデルアーキテクチャ詳細、カーネルスイート対応表、`bf16x`、PLE `io_uring`、2 フェーズ GDN、DFlash2 & サーバー内部設計 |
| [docs/BENCHMARKS.md](docs/BENCHMARKS.md) | — | GB10 ルーフライン計測、Prefill / MTP / DFlash2 / 256K / 1M / バッチベンチマーク、パリティゲート & Needlefish 評価 |

## ライセンスと謝辞

- エンジンソースコード：Apache-2.0 —— [LICENSE](LICENSE) および [NOTICE](NOTICE) を参照してください。
- 元モデルの重み：[`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B)（Apache-2.0）。
- 投機的ドラフターの重み：[`RadixArk/Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2)。
- ランタイムフレームワーク：上流の素の [TinyGrad](https://github.com/tinygrad/tinygrad)（`bbb064c`、MIT）。
