# 在 NVIDIA DGX Spark (GB10) 上以純 TinyGrad 執行 Qwen4-35B-A3B

[English](README.md) | 繁體中文 | [简体中文](README.zh-CN.md) | [日本語](README.ja.md)

![Qwen4-35B-A3B：零暫存器溢出，滿載記憶體頻寬](assets/banner.png)

[![單台 DGX Spark 實測：單路解碼 60.17 tok/s、四路合計 131.05 tok/s、約 9K token 冷快取測試的首 token 延遲 5.20 秒。SGLang 採用社群實測與其原有權重及快取格式。](assets/hero.zh-TW.png)](docs/BENCHMARKS.md#8c-unmodified-tonyd2wildab_benchpy-512-tok-thinkingoff-dropped_cachestrue--published-single-spark-references)

專為單台 NVIDIA DGX Spark（GB10，128 GiB 統一 LPDDR5X 記憶體，理論峰值頻寬 273 GB/s）打造的 [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B) 原生 `sm_121a` 推論引擎，直接建構於未修改 HCQ 執行時期的上游原版 TinyGrad（`tinygrad/tinygrad@bbb064c`）、NumPy 與 Python 3.12 標準函式庫之上。零 PyTorch、零 `transformers`、零 `tiktoken`、零 `safetensors`、零 vLLM、零 SGLang——透過 **141/141** 個經過審計的核心 `sm_121a` CUDA/PTX kernel 與 NVFP4 KV / Device-Accept kernel，實現 **`0B/0B` PTXAS 暫存器溢出（register spills）**，並在已擷取的 CUDA Graph 內達成高達 **GB10 理論 DRAM 頻寬的 89.2%（`243.6 / 273 GB/s`）**。

## 核心基準測試（單台 GB10 完整 40 層模型）

所有測試均於單台 NVIDIA DGX Spark（`sm_121a`，實際 DRAM 頻寬上限約 235–244 GB/s）執行，採用無損 FP16 QSA KV 快取、完整 248,320 詞表，且 Linux 作業系統頁面快取零洩漏（`PLE mincore_pages = 0`）。

| 工作負載 / 模式 | 上下文視窗（FP16 KV） | 吞吐量 | 說明與驗證 |
|---|---:|---:|---|
| **純 `B=1` Decode**（Stage 2C exact-FP32） | 4K / 長序列 | **52.7–54.3 tok/s** | `52.7–53.2 tok/s`（4K）、`53.7–54.3 tok/s`（長序列診斷）；`256K` FP16 KV：**`51.4 tok/s`** |
| **內建 1L Hybrid MTP（`K=2`）** | 32K / 256K | **68–96 tok/s** | 5 題 CLI 平均 **`83.8 tok/s`**；`256K` `PY_code`：**`95.6 tok/s`**（`acc=1.75/2`） |
| **Batched MTP（`K=2`）HTTP 伺服器** | 256K | **134.3 / 144.6 tok/s** | `B=1`: `74.7 tok/s`，`B=2`: **`134.3 tok/s`**，`B=4`: **`144.6 tok/s`**（`avg_acc=1.28`） |
| **純 TinyGrad DFlash2（`B=1`, 自適應 `T_v`）** | 4K / 32K | **最高 187.3 tok/s** | 4K CLI：`PY_code` **`187.3 tok/s`**（`AL=6.33`）、`EN_math` `110.1`、`ZHTW_dgx` `67.9`；0-ULP `B=1 == T_v=4 == T_v=8` |
| **Batched DFlash2 HTTP 伺服器（`--dflash2`）** | 32K（`B=4`，`fp16` / 選用 `nvfp4`） | **180.3 / 217.4 / 223.9 tok/s** | `B=1`: **`180.3`**；`B=2`（`T_v=4`）：**`187.3`**（相對 `B=1` 0-ULP）；`B=4` v6 `device_accept`：**`46.46 ms/step`**（較主機端省 `1.66 ms/step`，`217.40 tok/s` `fp16` `32K` / **`223.85 tok/s`** `--kv-format nvfp4`，KV 記憶體省 `3.56x`） |
| **Prefill（`chunk=1024`, W8A8 + W4A16 BF16-TC）** | 32K | **2,422–2,476 tok/s**（1K） | 4K：**`2,189–2,298 tok/s`**；跨 `chunk=256/512/1024` 位元級一致（`cos=1.00000000`、`max_abs=0.0`） |
| **多路併發 `B=1..8 × 256K` Decode** | 每槽 256K（總計 2M KV） | **51.3 -> 192.1 tok/s** | `B=1: 51.3`、`B=2: 87.9`、`B=4: 131.8`、`B=8: 192.1 tok/s`（剩餘 `16.24 GiB` MemAvail） |
| **完整 `256K` 與原生 `1M` 上下文** | 262K / 1,048,576 | **1,951.5 / 1,638.9 tok/s** prefill | `256K`（`45.1 tok/s` decode）與 `1M`（`pos=1M` `38.1 tok/s` decode）均為 `3/3` NIAH 全數召回 |
| **Graph 內峰值 Kernel 記憶體頻寬** | 40L CUDA Graph | **243.6 GB/s（89.2% 峰值）** | GDN `out_proj` `243.6`、`bf16x` LM head `230.3`、GDN `in_proj` `214.2`、MoE `compact_gu` `212.3 GB/s` |
| **Kernel 與 Sanitizer 審計** | `sm_121a` | **0B/0B 溢出（`141` + `26` + `6`）** | `141/141` `test_m0_qwen4.py` + `26/26` Batched DFlash2 + `6/6` NVFP4 KV / Device-Accept kernels 均 `0B/0B` 溢出；`compute-sanitizer`（`memcheck` / `racecheck` / `synccheck`）：0 錯誤、0 競爭風險 |
| **Needlefish `public87`（`high-x3`, 261 次評測）** | 256K（`B=4` MTP `K=2`） | **92.86% 平衡分數 / 0.00% 誤報** | 召回率 `86.89%`（`T1 95.24% / T2 88.89% / T3 79.63%`），平均 `121.6s`，總耗時 `2h14m55s`，`1,385/1,385` 請求 |
| **Needlefish `public87`（`high-x3`, 261 次評測）** | 256K（`B=4` DFlash2 v5） | **92.90% 平衡分數 / 0.00% 誤報** | 召回率 `85.79%`（`T1 90.48% / T2 88.89% / T3 77.78%`），平均 `100.3s` / 中位數 `73.7s`，**`1h49m26s`**（較 MTP 快 `25m29s`），`1,803/1,803` 請求（`37.69 tok/s`、`avg_acc=1.770`、`81.3%` 前綴命中） |
| **AIME 2025（`30/30` 全量，`B=4` DFlash2 `bf16+bf16x`）** | 256K（`fp16` KV） | **28/30 (93.33%) / 225.65 tok/s** | `0` 題錯誤（`2` 題於 `32K` 截斷），`296,041` 輸出 token，`avg_acc=2.96`，`PLE mincore=0` |
| **MATH-500（分層 `100` 題，`B=4` `bf16+bf16x`）** | 256K（`fp16` KV） | **92% 嚴格 (99% 等價) / 220.93 tok/s** | `0` 題錯誤（`1` 題於 `16K` 截斷），`103,758` 輸出 token，`avg_acc=3.081`，`PLE mincore=0` |
| **公開 `sparkDash` / `ab_bench` / `sxuff` 題庫** | 256K（`fp16` KV） | **196.2 / 164.1 / 92.2 tok/s** | `MXFP8+nvfp4`；對齊 `BF16+bf16x`：`172.3` / `145.7` / `89.6 tok/s`，`5/5` QA，位元級一致 greedy `sha256`；詳見 [docs/BENCHMARKS.md#8-public-third-party-benchmarks--standard-math-accuracy](docs/BENCHMARKS.md#8-public-third-party-benchmarks--standard-math-accuracy) |

完整拆解、屋頂線（Roofline）表格、等價性關卡與掃描實測詳見 [docs/BENCHMARKS.md](docs/BENCHMARKS.md)。

## 展示

Qwen4 產生了六個獨立可執行的 HTML 動畫。模型為每個場景輸出 HTML 程式碼，再由瀏覽器執行該程式碼渲染出視覺畫面。

[![單台 DGX Spark 上生成的六段 Qwen4 HTML 動畫截圖](assets/showcase/six-scenes.zh-TW.png)](assets/showcase/six-scenes.zh-TW.png)

![由 Qwen4 產生的 HTML 渲染而成的錦鯉池動畫](assets/showcase/koi-pond.gif)

在 2026 年 12 月 6 日的單次實測中，單台 NVIDIA DGX Spark 以 MTP `K=2`、4 路併發、高強度推理（`high` reasoning）、`temperature=1`、`top-p=0.95`、`top-k=20` 設定，在 **490.3 秒**內完成全部六個請求。

[觀看全部六段動畫（MP4）](assets/showcase/qwen4-japan-six.mp4) · [檢視提示詞（JSON）](assets/showcase/prompts.json)

影片中的新幹線片段為了便於觀賞經過裁切與放大；以下產生的 HTML 檔案均未經人工修改。

- [錦鯉池](assets/showcase/koi-pond.html)
- [富士山與鳥居](assets/showcase/fuji-torii.html)
- [伏見稻荷](assets/showcase/fushimi-inari.html)
- [秋日金閣寺](assets/showcase/kinkakuji-momiji.html)
- [大阪櫻花](assets/showcase/osaka-sakura.html)
- [新幹線與富士山](assets/showcase/shinkansen-fuji.html)

## 關鍵工程亮點

1. **Roofline 等級 `sm_121a` Kernel 套件（`0B/0B` PTXAS 溢出）**：所有稠密投影（MXFP8）、路由 MoE 專家堆疊（NVFP4）、Hyper-Connection 轉換（`bf16x`）、GDN 遞迴/分塊 WY、QSA 稀疏注意力 + 基數 Top-K、原生 NVFP4 QSA KV 量化/反量化，以及 DFlash2 區塊擴散草稿器與裝置端驗證，全部以客製 `sm_121a` PTX/CUDA kernel 在 `cuGraphLaunch` 圖內執行，零暫存器溢出（`141/141` `test_m0_qwen4.py`、`25/25` `eval_gb10.py --mode static`、`6/6` `test_hibana_ideas_qwen4.py`；架構可透過 `QWEN4_NVCC_ARCH` 覆寫）。詳見 [docs/ARCHITECTURE.md#3-kernel-suite-map](docs/ARCHITECTURE.md#3-kernel-suite-map)。
2. **位元級無損 12-Bit `bf16x` 壓縮（`230.3 GB/s` LM Head）**：透過指數基底封裝與行內 PTX `bf16x_dec` / `ld.global.nc.L1::no_allocate` 串流，將 BF16 權重（`lm_head` 與 80 個 Hyper-Connection 投影）零量化誤差壓縮 25%，於 40 層 CUDA Graph 內達到 `230.3 GB/s`。詳見 [docs/ARCHITECTURE.md#4-lossless-12-bit-bf16x-compression](docs/ARCHITECTURE.md#4-lossless-12-bit-bf16x-compression)。
3. **零頁面快取 NVMe PLE 卸載（`O_DIRECT` + `io_uring` + S3-FIFO）**：以排序頁面合併的 `io_uring` `O_DIRECT` 讀取直接從 NVMe 串流 160,003,584 列（`19.670 GiB` 封裝 MXFP8）的 Per-Layer N-gram Embedding 表，搭配有界 `2 GiB` S3-FIFO 熱快取與雙階段 CUDA Graph 重疊執行（第 0 層運算與第 1 層 PLE I/O 並行），並經 `mincore_pages = 0` 驗證絕不污染統一 LPDDR5X 記憶體。詳見 [docs/ARCHITECTURE.md#5-nvme-ple-pipeline-and-two-stage-graph-overlap](docs/ARCHITECTURE.md#5-nvme-ple-pipeline-and-two-stage-graph-overlap)。
4. **0-ULP 統一精確 FP32 Small-M 累加 + 雙階段唯讀 GDN 驗證**：將 `M=1..12` 的 MXFP8 投影統一至 256B 合併的精確 FP32 歸約排程（`M=1 == T_v=4 == T_v=8` 達 0 ULP 一致），並以唯讀投機驗證（`gdn_recurrence_verify_ro`）加上 `0.663 ms` 緊湊狀態提交（`gdn_recurrence_commit`）取代冗餘的 GDN 回滾狀態拷貝。詳見 [docs/ARCHITECTURE.md#6-zero-ulp-small-m-unification-and-two-phase-gdn-verify](docs/ARCHITECTURE.md#6-zero-ulp-small-m-unification-and-two-phase-gdn-verify)。
5. **純 TinyGrad DFlash2 + 裝置端常駐驗證與選用 NVFP4 KV**：實作 5 層區塊擴散草稿模型（`RadixArk/Qwen4-35B-A3B-Dflash2`，`block_size=8`，5L `draft_graph` 僅 `2.931 ms`，含 `1.369 ms` NVFP4 草稿 LM head），搭配直接於 GPU 執行的無損 Sun et al. 整塊驗證 + Leviathan `min(1, p/q)` 投機取樣（`cuda_dflash2_accept_block` 結合 Philox-4x32-10 PRNG），並與 GPU 驅動的 DFlash2 tap 注入重疊執行（`B=4, T_v=4` 下 `46.46 ms/step`，較主機往返快 `1.66 ms/step`；50k 蒙地卡羅 `L1=0.0200`、`memcheck` 0 錯誤）；除預設無損 `fp16` KV（`262K` `public87` `92.90%` 平衡分數、`37.69 tok/s`）外，亦提供選用 `--kv-format nvfp4` 原生 block-16 QSA KV（KV 記憶體節省 `3.56x`，`B=4 × 32K` 最高達 `223.85 tok/s`）。詳見 [docs/ARCHITECTURE.md#7-speculative-decoding-hybrid-mtp--multi-way-batched-dflash2](docs/ARCHITECTURE.md#7-speculative-decoding-hybrid-mtp--multi-way-batched-dflash2)。
6. **生產級 OpenAI HTTP 伺服器：256-Token Radix 前綴快取與選用 `O_DIRECT` SSD 分層**：`server_qwen4.py` 提供連續分塊 Prefill 穿插排程、GPU 精確 Top-64 取樣（`cuda_topk_batch_f32`）、控制 token 隔離的 `<think>` / `<tool_call>` SSE 串流，以及基於 `32 MiB` 鎖頁主機緩衝區（擷取 `9.5–30.7 ms`、還原 `17.2 ms`、`max_abs = 0.0`）的 256-token 去重 Radix `PrefixCheckpointCache`（`prefix_radix.py`），並支援經 CRC32 校驗的 `O_DIRECT` NVMe SSD 卸載（`--prefix-ssd-dir`、`--prefix-ssd-gb`，`fp16` 與 `nvfp4` KV 皆驗證 `mincore = 0`、`max_abs = 0.0`）。詳見 [docs/ARCHITECTURE.md#8-execution-contracts-and-prefix-checkpoint-cache](docs/ARCHITECTURE.md#8-execution-contracts-and-prefix-checkpoint-cache)。

## 快速上手

### 1. 環境需求

- **硬體**：NVIDIA DGX Spark（GB10，`sm_121a`，128 GiB 統一記憶體），具備 CUDA Toolkit（`PATH` 內含 `nvcc`）與 NVMe 儲存空間（封裝權重需 `>= 45 GiB` 可用空間；若保留原始分片峰值需 `>= 150 GiB`）。
- **軟體**：Python 3.12、NumPy 與上游原版 [TinyGrad](https://github.com/tinygrad/tinygrad)（已於未修改 HCQ 的 `bbb064c` 驗證）。選用：`urllib3` 僅在執行 `verify_bf16_ref_40l.py` 時需要。

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
# 選用：僅執行 verify_bf16_ref_40l.py 時需要
# pip install urllib3

export DEV=CUDA
export HCQ_RUNTIME_DEV=CPU:CLANG
export PATH=/usr/local/cuda/bin:$PATH
# 選用：覆寫目標 SM 架構（GB10 預設為 sm_121a）
# export QWEN4_NVCC_ARCH=sm_121a
```

### 2. 選用：免大檔案下載的硬體探測

在下載任何權重分片前，先驗證 `sm_121a` NVFP4/MXFP8/`bf16x` 編譯、Tensor Core 執行與 Hugging Face HTTP Range 準確度：

```bash
python probe_gb10.py
```

### 3. 封裝 `Qwen/Qwen4-35B-A3B`（`105.84 GiB` BF16 -> `41.02 GiB` 封裝檔案）

`pack_qwen4.py` 會從 Hugging Face 串流原始 BF16 分片、量化 GPU 權重（共 23 個分片合計 `21.347 GiB`：NVFP4 路由專家、MXFP8 稠密投影、無損 `bf16x` LM head + HC 投影，以及 1 層 Hybrid MTP）、寫入 NVMe PLE 平面表（`ple_packed_mxfp8.bin`，`19.670 GiB`），並在未指定 `--keep-raw` 時即時清理原始分片以節省空間。

```bash
export QWEN4_MODEL_DIR=/path/to/qwen4-35b-a3b/packed
python pack_qwen4.py --out-dir "$QWEN4_MODEL_DIR" --raw-dir /path/to/qwen4-35b-a3b/raw
```

已在 `pack_report.json` 驗證的量化下限：NVFP4 路由專家（`123/123`）`min cos = 0.995468`、MXFP8 稠密層（`328/328`）`min cos = 0.999611`、MXFP8 PLE `min cos = 0.999645`。

### 4. 選用：下載 DFlash2 草稿模型權重

若要啟用區塊擴散投機解碼（`180–187 tok/s`），請下載 [`RadixArk/Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2)（`config.json` + `model.safetensors`）：

```bash
export QWEN4_DFLASH2_DIR=/path/to/qwen4-35b-a3b-dflash2
pip install huggingface_hub
hf download RadixArk/Qwen4-35B-A3B-Dflash2 --local-dir "$QWEN4_DFLASH2_DIR"
```

### 5. 離線合成單元測試與 `sm_121a` 零溢出審計（無需權重）

執行量化測試、`sm_121a` PTXAS `0B/0B` 溢出審計、FP64 kernel 等價測試、4 層合成端到端 MTP / DFlash2 / 多路批次 / Radix+SSD `PrefixCheckpointCache` / NVFP4 KV / Device-Accept / HTTP 伺服器測試，以及 Qwen4 BPE Golden 測試：

```bash
python -m unittest -v \
  test_m0_qwen4.py \
  test_model_qwen4.py \
  test_mtp_qwen4.py \
  test_dflash2_qwen4.py \
  test_batch_multiway_qwen4.py \
  test_server_qwen4.py \
  test_hibana_ideas_qwen4.py

# 或單獨執行靜態衛生檢核與 PTXAS 溢出審計（無需 GPU 推論負載）：
python test_hibana_ideas_qwen4.py --cpu-only
python scripts/eval_gb10.py --mode static
```

### 6. CLI 推論與基準測試（`run_qwen4.py`，Contract A）

```bash
# 純 B=1 decode（預設契約：enable_mtp=False）
python run_qwen4.py --model-dir "$QWEN4_MODEL_DIR" --max-context 32768 --ple-cache-mb 2048 --bench

# 內建 1 層 Hybrid MTP（K=2、緊湊分組 MoE、NVFP4 草稿 LM head）
python run_qwen4.py --model-dir "$QWEN4_MODEL_DIR" --max-context 32768 --ple-cache-mb 2048 --mtp --bench

# 純 TinyGrad DFlash2（block_size=8、自適應 T_v ∈ {4, 8}、0-ULP 無損；可選 --kv-format nvfp4）
python run_qwen4.py --model-dir "$QWEN4_MODEL_DIR" --dflash2 "$QWEN4_DFLASH2_DIR" \
  --max-context 32768 --ple-cache-mb 2048 --bench

# 實驗性 3.56x 節省空間的 NVFP4 QSA KV 快取（CLI 顯式啟用）
python run_qwen4.py --model-dir "$QWEN4_MODEL_DIR" --dflash2 "$QWEN4_DFLASH2_DIR" \
  --kv-format nvfp4 --max-context 262144 --ple-cache-mb 2048 --bench

# 256K FP16 KV 多路併發擴展測試（B=1, 2, 4, 8 x 256K = 總計 2M KV）
python run_qwen4.py --model-dir "$QWEN4_MODEL_DIR" --max-context 262144 --ple-cache-mb 2048 \
  --bench-batch 1,2,4,8 --max-tokens 128
```

### 7. OpenAI 相容 HTTP 伺服器（`server_qwen4.py` / `./serve.sh`，Contract B）

`server_qwen4.py` 提供 `GET /health`、`GET /v1/models`、`POST /v1/chat/completions`（支援串流 SSE 與非串流、`reasoning_content`、`tool_calls`）及 `POST /v1/completions`（預設埠號 `8892`）。

```bash
# 直接啟動多路批次 DFlash2（B=1 自適應 T_v，B=2/4 固定 T_v=4）
python server_qwen4.py \
  --model "$QWEN4_MODEL_DIR" \
  --dflash2 "$QWEN4_DFLASH2_DIR" \
  --max-context 262144 --max-batch 4 --ple-cache-mb 2048

# 或透過 serve.sh 行程組管理腳本（支援 KV_FORMAT=nvfp4、DEVICE_ACCEPT=1、PREFIX_SSD_DIR=...）
QWEN4_MODEL_DIR="$QWEN4_MODEL_DIR" QWEN4_DFLASH2_DIR="$QWEN4_DFLASH2_DIR" ./serve.sh start
# 啟用 O_DIRECT SSD Radix 前綴卸載：
QWEN4_MODEL_DIR="$QWEN4_MODEL_DIR" QWEN4_DFLASH2_DIR="$QWEN4_DFLASH2_DIR" \
  PREFIX_SSD_DIR=./prefix_ssd PREFIX_SSD_GB=16 ./serve.sh start
./serve.sh status
./serve.sh stop

# Batched MTP K=2 伺服器（不設定 QWEN4_DFLASH2_DIR）
QWEN4_MODEL_DIR="$QWEN4_MODEL_DIR" ./serve.sh start

# 純 B=1 伺服器（停用投機解碼與前綴檢查點）
QWEN4_MODEL_DIR="$QWEN4_MODEL_DIR" MTP=0 MAX_BATCH=1 MAX_CHECKPOINTS=0 ./serve.sh start
```

### 8. 真實權重等價性關卡（完整 40 層模型）

請**先執行關卡 3（`verify_bf16_ref_40l.py`）**——它會透過 HTTP Range 從 Hugging Face 串流未量化的完整 40 層 BF16 權重（共串流 `13.807 GiB`，不落盤大型檔案），並產生 `test_parity_real_qwen4.py` 中關卡 2b 所需的約 11.7 MiB 本地參考 NPZ 快取：

```bash
# 步驟 A：關卡 3 —— 獨立 40 層串流未量化 HF BF16 參考基準（建立本地參考快取）
python verify_bf16_ref_40l.py --reuse-cache

# 步驟 B：關卡 1、2 與 2b —— 單層 HF BF16 等價性、40 層 248K 詞表 logits 等價性、
# Batched MTP / 緊湊 B=2 / GPU Top-64 / PrefixCheckpointCache 等價性
python -m unittest -v test_parity_real_qwen4.py
```

## 程式碼庫導覽

| 檔案 | 行數 | 用途 |
|---|---:|---|
| [cuda_kernels_qwen4.py](cuda_kernels_qwen4.py) | 15,987 | `sm_121a` CUDA/PTX kernels：MXFP8/NVFP4 GEMM/GEMV、MoE、GDN、QSA（FP16 與 NVFP4 KV）、Top-K、DFlash2 + 裝置端驗證 |
| [model_qwen4.py](model_qwen4.py) | 5,864 | 40 層 `Qwen4TinygradModel`、權重載入器、Prefill/Decode/MTP/DFlash2 執行器、`PrefixCheckpointCache` |
| [ple_nvme.py](ple_nvme.py) | 2,974 | NVMe `O_DIRECT` + `io_uring` 排序批次讀取器 + S3-FIFO 熱快取（`mincore=0`） |
| [server_qwen4.py](server_qwen4.py) | 2,117 | OpenAI 相容 HTTP/SSE 伺服器、分塊 Prefill 穿插排程、Radix/SSD 前綴快取、`--kv-format` |
| [cuda_runtime.py](cuda_runtime.py) | 1,815 | CUDA 編譯（`sm_121a` / `QWEN4_NVCC_ARCH`）、`cuGraphLaunch` 擷取/剝離與裝置端驗證執行器 |
| [bf16x_qwen4.py](bf16x_qwen4.py) | 1,724 | 無損 12-bit `bf16x` 封裝器 + Blackwell BF16 Tensor Core GEMM 與 HC kernels |
| [prefix_radix.py](prefix_radix.py) | 1,265 | 256-token 去重 Radix 前綴快取 + 選用 CRC32 `O_DIRECT` NVMe SSD 分層 |
| [dflash2_qwen4.py](dflash2_qwen4.py) | 828 | 純 TinyGrad 5 層 DFlash2 區塊擴散草稿模型 + GPU 驅動 tap 注入重疊 |
| [encoding_qwen4.py](encoding_qwen4.py) | 815 | Qwen4 對話協定編碼器（`EncodeSegment` 控制 token 隔離）與助理回應解析器 |
| [verify_bf16_ref_40l.py](verify_bf16_ref_40l.py) | 744 | 關卡 3：獨立 40 層串流未量化 HF BF16 參考前向傳播 |
| [pack_qwen4.py](pack_qwen4.py) | 515 | 串流 BF16 -> 封裝 NVFP4 / MXFP8 / `bf16x` / NVMe PLE 建構器（輸出 `pack_report.json`） |
| [scripts/eval_gb10.py](scripts/eval_gb10.py) | 502 | 單 GPU 靜態衛生 / PTXAS + fast/mid 40 層基準評測器 |
| [quant_sm121.py](quant_sm121.py) | 350 | NVFP4（`E2M1` + `E4M3` + FP32）與 MXFP8（`E4M3` + `UE8M0`）量化器及 FP64 反量化器 |
| [probe_gb10.py](probe_gb10.py) | 261 | 免大檔案下載的 HF HTTP Range 硬體與 kernel 健全性探測 |
| [tokenizer_qwen4.py](tokenizer_qwen4.py) | 237 | 零外部相依純 Python Qwen4 `tiktoken.model` BPE 分詞器（`248,320` 詞表） |
| [run_qwen4.py](run_qwen4.py) | 229 | CLI 進入點（純 `B=1`、`--mtp`、`--dflash2`、`--kv-format`、`--bench`、`--bench-batch`） |
| [safetensors_io.py](safetensors_io.py) | 221 | 極簡零相依 safetensors 讀寫模組 |
| [serve.sh](serve.sh) | 184 | 行程組管理的伺服器啟動腳本（`run` / `start` / `stop` / `status`） |
| [checkpoint.py](checkpoint.py) | 148 | Hugging Face 檢查點清單與認證 HTTP Range 分片用戶端 |
| `test_*.py`（8 套測試，含 `test_hibana_ideas_qwen4.py`） | 6,932 | 單元測試、`sm_121a` 零溢出審計、`compute-sanitizer` 檢查、合成 4L 與真實 40L 等價關卡 |
| [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) | — | 完整模型架構、kernel 套件對照表、`bf16x`、PLE `io_uring`、雙階段 GDN、DFlash2 與伺服器內部實作 |
| [docs/BENCHMARKS.md](docs/BENCHMARKS.md) | — | GB10 roofline 分析、Prefill / MTP / DFlash2 / 256K / 1M / 批次基準測試、等價關卡與 Needlefish 評測 |

## 授權與致謝

- 引擎原始碼：Apache-2.0 —— 詳見 [LICENSE](LICENSE) 與 [NOTICE](NOTICE)。
- 原始模型權重：[`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B)（Apache-2.0）。
- 投機解碼草稿模型權重：[`RadixArk/Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2)。
- 執行時期框架：上游原版 [TinyGrad](https://github.com/tinygrad/tinygrad)（`bbb064c`，MIT）。
