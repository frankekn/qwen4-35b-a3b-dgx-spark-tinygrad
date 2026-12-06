# NVIDIA DGX Spark (GB10) 上で純粋 TinyGrad により Qwen4-35B-A3B を実行

[English](README.md) | [繁體中文](README.zh-TW.md) | [简体中文](README.zh-CN.md) | 日本語

![Qwen4-35B-A3B: レジスタスピルゼロ、フル帯域幅](assets/banner.png)

[![DGX Spark 1台の実測：単一ストリームのデコード 60.17 tok/s、4並列の合計 131.05 tok/s、約9Kトークンのコールド時の初回トークンまで 5.20 秒。SGLang はコミュニティの測定値です。](assets/hero.png)](docs/BENCHMARKS.md#8c-unmodified-tonyd2wildab_benchpy-512-tok-thinkingoff-dropped_cachestrue--published-single-spark-references)

単一の NVIDIA DGX Spark（GB10、128 GiB ユニファイド LPDDR5X メモリ、理論ピーク帯域幅 273 GB/s）向けに設計された [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B) 用ネイティブ `sm_121a` 推論エンジンです。HCQ ランタイムを一切改変しない上流の素の TinyGrad（`tinygrad/tinygrad@bbb064c`）、NumPy、および Python 3.12 標準ライブラリのみで直接構築されています。PyTorch・`transformers`・`tiktoken`・`safetensors`・vLLM・SGLang は一切不要です。監査済み **141/141** 個のコア `sm_121a` CUDA/PTX カーネルと NVFP4 KV / Device-Accept カーネルが **`0B/0B` の PTXAS レジスタスピル**で動作し、キャプチャ済み CUDA Graph 内で **GB10 理論 DRAM 帯域幅の最大 89.2%（`243.6 / 273 GB/s`）**を達成しています。

## ヘッドライン・ベンチマーク（単一 GB10 上のフル 40 層モデル）

すべての計測は単一の NVIDIA DGX Spark（`sm_121a`、実効 DRAM 上限 約 235–244 GB/s）上で、ロスレス FP16 QSA KV キャッシュ、フル 248,320 語彙、Linux OS ページキャッシュリークゼロ（`PLE mincore_pages = 0`）の条件下で実施しています。

| ワークロード / モード | コンテキスト（FP16 KV） | スループット | 補足と検証 |
|---|---:|---:|---|
| **純粋 `B=1` Decode**（Stage 2C exact-FP32） | 4K / 長系列 | **52.7–54.3 tok/s** | `52.7–53.2 tok/s`（4K）、`53.7–54.3 tok/s`（長系列診断）；`256K` FP16 KV：**`51.4 tok/s`** |
| **内蔵 1L Hybrid MTP（`K=2`）** | 32K / 256K | **68–96 tok/s** | 5 プロンプト CLI 平均 **`83.8 tok/s`**；`256K` `PY_code`：**`95.6 tok/s`**（`acc=1.75/2`） |
| **Batched MTP（`K=2`）HTTP サーバー** | 256K | **134.3 / 144.6 tok/s** | `B=1`: `74.7 tok/s`、`B=2`: **`134.3 tok/s`**、`B=4`: **`144.6 tok/s`**（`avg_acc=1.28`） |
| **純粋 TinyGrad DFlash2（`B=1`, 適応型 `T_v`）** | 4K / 32K | **最大 187.3 tok/s** | 4K CLI：`PY_code` **`187.3 tok/s`**（`AL=6.33`）、`EN_math` `110.1`、`ZHTW_dgx` `67.9`；0-ULP `B=1 == T_v=4 == T_v=8` |
| **Batched DFlash2 HTTP サーバー（`--dflash2`）** | 32K（`B=4`、`fp16` / 任意 `nvfp4`） | **180.3 / 217.4 / 223.9 tok/s** | `B=1`: **`180.3`**；`B=2`（`T_v=4`）：**`187.3`**（`B=1` 比 0-ULP）；`B=4` v6 `device_accept`：**`46.46 ms/step`**（ホスト経由比 `-1.66 ms/step`、`217.40 tok/s` `fp16` `32K` / **`223.85 tok/s`** `--kv-format nvfp4`、KV メモリ `3.56x` 削減） |
| **Prefill（`chunk=1024`, W8A8 + W4A16 BF16-TC）** | 32K | **2,422–2,476 tok/s**（1K） | 4K：**`2,189–2,298 tok/s`**；`chunk=256/512/1024` 間でビット完全一致（`cos=1.00000000`、`max_abs=0.0`） |
| **マルチストリーム `B=1..8 × 256K` Decode** | 256K/スロット（計 2M KV） | **51.3 -> 192.1 tok/s** | `B=1: 51.3`、`B=2: 87.9`、`B=4: 131.8`、`B=8: 192.1 tok/s`（残り `16.24 GiB` MemAvail） |
| **フル `256K` & ネイティブ `1M` コンテキスト** | 262K / 1,048,576 | **1,951.5 / 1,638.9 tok/s** prefill | `256K`（decode `45.1 tok/s`）・`1M`（`pos=1M` decode `38.1 tok/s`）双方で `3/3` NIAH リコール達成 |
| **Graph 内ピークカーネルメモリ帯域幅** | 40L CUDA Graph | **243.6 GB/s（ピーク比 89.2%）** | GDN `out_proj` `243.6`、`bf16x` LM head `230.3`、GDN `in_proj` `214.2`、MoE `compact_gu` `212.3 GB/s` |
| **カーネル & Sanitizer 監査** | `sm_121a` | **0B/0B スピル（`141` + `26` + `6`）** | `141/141` `test_m0_qwen4.py` + `26/26` Batched DFlash2 + `6/6` NVFP4 KV / Device-Accept カーネルが `0B/0B` スピル；`compute-sanitizer`（`memcheck` / `racecheck` / `synccheck`）：エラー 0、ハザード 0 |
| **Needlefish `public87`（`high-x3`, 261 ドロー）** | 256K（`B=4` MTP `K=2`） | **92.86% バランス / 0.00% FP** | リコール `86.89%`（`T1 95.24% / T2 88.89% / T3 79.63%`）、平均 `121.6s`、計 `2h14m55s`、`1,385/1,385` リクエスト |
| **Needlefish `public87`（`high-x3`, 261 ドロー）** | 256K（`B=4` DFlash2 v5） | **92.90% バランス / 0.00% FP** | リコール `85.79%`（`T1 90.48% / T2 88.89% / T3 77.78%`）、平均 `100.3s` / 中央値 `73.7s`、**`1h49m26s`**（MTP 比 `-25m29s`）、`1,803/1,803` リクエスト（`37.69 tok/s`、`avg_acc=1.770`、`81.3%` プレフィックスヒット） |
| **AIME 2025（`30/30` 全問、`B=4` DFlash2 `bf16+bf16x`）** | 256K（`fp16` KV） | **28/30 (93.33%) / 225.65 tok/s** | 誤答 `0`（`32K` 上限打ち切り `2`）、出力 `296,041` トークン、`avg_acc=2.96`、`PLE mincore=0` |
| **MATH-500（層化 `100` 問、`B=4` `bf16+bf16x`）** | 256K（`fp16` KV） | **92% 厳格 (99% 等価) / 220.93 tok/s** | 誤答 `0`（`16K` 上限打ち切り `1`）、出力 `103,758` トークン、`avg_acc=3.081`、`PLE mincore=0` |
| **公開 `sparkDash` / `ab_bench` / `sxuff` スイート** | 256K（`fp16` KV） | **196.2 / 164.1 / 92.2 tok/s** | `MXFP8+nvfp4`；整合 `BF16+bf16x`：`172.3` / `145.7` / `89.6 tok/s`、`5/5` QA、ビット一致 greedy `sha256`；詳細は [docs/BENCHMARKS.md#8-public-third-party-benchmarks--standard-math-accuracy](docs/BENCHMARKS.md#8-public-third-party-benchmarks--standard-math-accuracy) |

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
```

`pack_report.json` で確認された量子化精度下限：NVFP4 ルーテッドエキスパート（`123/123`）`min cos = 0.995468`、MXFP8 dense（`328/328`）`min cos = 0.999611`、MXFP8 PLE `min cos = 0.999645`。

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

`server_qwen4.py` は `GET /health`、`GET /v1/models`、`POST /v1/chat/completions`（SSE ストリーミング・非ストリーミング・`reasoning_content`・`tool_calls` 対応）、および `POST /v1/completions`（デフォルトポート `8892`）を提供します。

```bash
# マルチストリーム・バッチ DFlash2 の直接起動（B=1 適応型 T_v、B=2/4 固定 T_v=4）
python server_qwen4.py \
  --model "$QWEN4_MODEL_DIR" \
  --dflash2 "$QWEN4_DFLASH2_DIR" \
  --max-context 262144 --max-batch 4 --ple-cache-mb 2048

# または serve.sh プロセスグループ管理ラッパー経由（KV_FORMAT=nvfp4、DEVICE_ACCEPT=1、PREFIX_SSD_DIR=... に対応）
QWEN4_MODEL_DIR="$QWEN4_MODEL_DIR" QWEN4_DFLASH2_DIR="$QWEN4_DFLASH2_DIR" ./serve.sh start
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
| [cuda_kernels_qwen4.py](cuda_kernels_qwen4.py) | 15,987 | `sm_121a` CUDA/PTX カーネル：MXFP8/NVFP4 GEMM/GEMV、MoE、GDN、QSA（FP16 & NVFP4 KV）、Top-K、DFlash2 + デバイス検証 |
| [model_qwen4.py](model_qwen4.py) | 5,864 | 40 層 `Qwen4TinygradModel`、重みローダー、Prefill/Decode/MTP/DFlash2 ランナー、`PrefixCheckpointCache` |
| [ple_nvme.py](ple_nvme.py) | 2,974 | NVMe `O_DIRECT` + `io_uring` ソート済みバッチリーダー + S3-FIFO ホットキャッシュ（`mincore=0`） |
| [server_qwen4.py](server_qwen4.py) | 2,117 | OpenAI 互換 HTTP/SSE サーバー、チャンク化 Prefill インターリーブ、Radix/SSD プレフィックスキャッシュ、`--kv-format` |
| [cuda_runtime.py](cuda_runtime.py) | 1,815 | CUDA コンパイル（`sm_121a` / `QWEN4_NVCC_ARCH`）、`cuGraphLaunch` キャプチャ/ストリップ & デバイス検証ランナー |
| [bf16x_qwen4.py](bf16x_qwen4.py) | 1,724 | ロスレス 12-bit `bf16x` パッカー + Blackwell BF16 Tensor Core GEMM & HC カーネル |
| [prefix_radix.py](prefix_radix.py) | 1,265 | 256-token 重複排除 Radix プレフィックスキャッシュ + 任意 CRC32 `O_DIRECT` NVMe SSD 階層 |
| [dflash2_qwen4.py](dflash2_qwen4.py) | 828 | 純粋 TinyGrad 5 層 DFlash2 ブロック拡散ドラフター + GPU 駆動インジェスト・オーバーラップ |
| [encoding_qwen4.py](encoding_qwen4.py) | 815 | Qwen4 チャットプロトコル・エンコーダー（`EncodeSegment` 制御トークン分離）& アシスタント応答パーサー |
| [verify_bf16_ref_40l.py](verify_bf16_ref_40l.py) | 744 | ゲート 3：独立 40 層ストリーミング未量子化 HF BF16 参照フォワードパス |
| [pack_qwen4.py](pack_qwen4.py) | 515 | ストリーミング BF16 -> パック済み NVFP4 / MXFP8 / `bf16x` / NVMe PLE ビルダー（`pack_report.json` 出力） |
| [scripts/eval_gb10.py](scripts/eval_gb10.py) | 502 | 単一 GPU 静的ハイジーン / PTXAS + fast/mid 40 層評価ツール |
| [quant_sm121.py](quant_sm121.py) | 350 | NVFP4（`E2M1` + `E4M3` + FP32）・MXFP8（`E4M3` + `UE8M0`）量子化器および FP64 逆量子化器 |
| [probe_gb10.py](probe_gb10.py) | 261 | 大容量ダウンロード不要の HF HTTP Range ハードウェア & カーネル健全性プローブ |
| [tokenizer_qwen4.py](tokenizer_qwen4.py) | 237 | 外部依存ゼロの純粋 Python Qwen4 `tiktoken.model` BPE トークナイザ（`248,320` 語彙） |
| [run_qwen4.py](run_qwen4.py) | 229 | CLI エントリポイント（純粋 `B=1`、`--mtp`、`--dflash2`、`--kv-format`、`--bench`、`--bench-batch`） |
| [safetensors_io.py](safetensors_io.py) | 221 | 最小限・依存ゼロの safetensors リーダー & ライター |
| [serve.sh](serve.sh) | 184 | プロセスグループ管理型サーバー起動スクリプト（`run` / `start` / `stop` / `status`） |
| [checkpoint.py](checkpoint.py) | 148 | Hugging Face チェックポイントマニフェスト & 認証付き HTTP Range シャードクライアント |
| `test_*.py`（8 スイート、`test_hibana_ideas_qwen4.py` を含む） | 6,932 | 単体テスト、`sm_121a` ゼロスピル監査、`compute-sanitizer` 検証、合成 4L & 実 40L パリティゲート |
| [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) | — | モデルアーキテクチャ詳細、カーネルスイート対応表、`bf16x`、PLE `io_uring`、2 フェーズ GDN、DFlash2 & サーバー内部設計 |
| [docs/BENCHMARKS.md](docs/BENCHMARKS.md) | — | GB10 ルーフライン計測、Prefill / MTP / DFlash2 / 256K / 1M / バッチベンチマーク、パリティゲート & Needlefish 評価 |

## ライセンスと謝辞

- エンジンソースコード：Apache-2.0 —— [LICENSE](LICENSE) および [NOTICE](NOTICE) を参照してください。
- 元モデルの重み：[`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B)（Apache-2.0）。
- 投機的ドラフターの重み：[`RadixArk/Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2)。
- ランタイムフレームワーク：上流の素の [TinyGrad](https://github.com/tinygrad/tinygrad)（`bbb064c`、MIT）。
