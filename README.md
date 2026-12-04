# Qwen4-35B-A3B · tinygrad / DGX Spark (GB10)

在單台 NVIDIA DGX Spark（GB10，`sm_121a`，128 GiB 統一記憶體 / OS 可見 `121 GiB`，理論頻寬 `273 GB/s`）上，以 tinygrad CUDA 後端原生執行 [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B)。

所有載入器、NVMe `O_DIRECT` + `io_uring` PLE 查表、`sm_121a` CUDA kernel、內建 1 層 Hybrid MTP 投機解碼與實機驗證測試均集中於本 private repo，不推送至公開的 `frankekn/tinygrad`。

## 執行契約與相依鎖定

- **預設執行路徑（`enable_mtp=False`）**：`load_qwen4_packed()` 與 `run_qwen4.py` 預設**不載入** MTP 權重，走純 40 層 `B=1` 雙階段重疊 CUDA Graph（`PLE O_DIRECT` 與 GPU 計算重疊）；加上 `--mtp`（或 `enable_mtp=True`）才會啟用內建 1 層 Hybrid MTP（預設 `--mtp-k 2`、`--verify-moe grouped`、`--draft-lm-head nvfp4`）。
- **停止詞預設契約**：`generate_greedy()` 與 `generate_mtp()` 在未指定 `stop_ids` 時，預設使用 checkpoint 定義的 `{eos_token_id, eot_token_id} = {248044, 248046}`。
- **Prefill 精度預設契約**：`prefill_w4a4_moe=False`（預設），`M >= 128` Prefill 採用 **W8A8 MXFP8 Dense + W4A16 BF16-TC MoE**，避免對原生 BF16 活化做 4-bit FP4 量化造成 40 層 logits 失真（實驗性 W4A4 FP4-TC MoE 保留於 `prefill_w4a4_moe=True`）。
- **上下文規格與實機驗證範圍**：模型架構規格支援 `1,048,576`（1M）上下文；目前 DGX Spark 實機已驗證無損 FP16 KV 上下文為 **`32K`（`32,768`）與 `256K`（`262,144`）**，更高長度待後續實機驗證後再行標註。
- **TinyGrad 版本鎖定**：固定使用 `/home/termtek/repos/tinygrad` commit **`166777c`**（透過 `PYTHONPATH=/home/termtek/repos/tinygrad` 載入），避免私有 `UOp` / `KernelInfo` 介面隨 upstream 漂移。
- **DGX Spark `sm_121a` 實作路線說明**：本專案以 GB10 單機實戰推論效能為核心目標，刻意透過 tinygrad `Tensor.custom_kernel` 結合 `sm_121a` 原生 PTX（`0B/0B` PTXAS spills）與 CUDA Driver `cuGraphLaunch` 降低 40 層 kernel launch 開銷；不追求 100% pure-UOp upstream 可攜性。

## 模型架構與自打包規格

- **來源模型**：[`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B)（`qwen4_moe`，Apache-2.0，33 個 safetensors 分片，`1,466` 個張量，BF16 總計 **`105.842 GiB`**）
- **層數與配置**：`40` 層 = `10 × (3 × Gated DeltaNet + 1 × Qwen Sparse Attention)`，`hidden_size = 2048`，`vocab_size = 248,320`，模型架構規格 `max_position_embeddings = 1,048,576`
- **Gated DeltaNet（30 層）**：`H_K = 16`，`H_V = 32`（`GROUP = 2`），`head_dim = 128`，`conv_kernel = 4`，FP32 recurrence state
- **Qwen Sparse Attention（10 層）**：`H_Q = 16`，`H_KV = 2`，`head_dim = 256`，`partial_rotary_factor = 0.25`（RoPE 64 維，`rope_theta = 10,000,000`）；Compressed Indexer 為 `4Q / 1K`，`indexer_head_dim = 128`，`indexer_budget = 2048`，`indexer_compress_ratio = 4`
- **Mixture of Experts（40 層）**：`256` 個 routed experts（`top-8`，`moe_intermediate_size = 512`）+ `1` 個 shared expert（`512`）
- **Hyper-Connections（4-stream Gated Residual）**：`hc_count = 4`，`hc_lowrank = 256`（`bf16x` 12-bit 無損壓縮）
- **Per-Layer N-gram Embedding（PLE，`layers.1`）**：`128` 分片共 `160,003,584 × 128`（`16` heads，`ngram_size = 3`，`D=3` 膨脹因果 `conv_kernel = 4`），以 MXFP8（`132 B/row`）打包為 `19.670 GiB` 扁平檔駐留 NVMe，透過 `O_DIRECT` + `io_uring` + `2 GiB` S3-FIFO 熱快取讀取，實測 Linux OS page cache 洩漏 **`mincore_pages = 0`**
- **自打包成品（`/mnt/x10/qwen4-35b-a3b/packed`，總計 `41.02 GiB`）**：
  - GPU 權重 23 分片（含 40 層 + 1 層 Hybrid MTP + `embed_tokens` + `lm_head`，略過 Vision）：**`21.347 GiB`**
  - NVMe PLE（`ple_packed_mxfp8.bin`）：**`19.670 GiB`**
  - 量化餘弦相似度下限（`pack_report.json`）：NVFP4 routed experts (`123/123`) `min = 0.995468`、MXFP8 dense (`328/328`) `min = 0.999611`、MXFP8 PLE `min = 0.999645`

## DGX Spark 實測效能（40 層全模型，與線上 `:8891` 共存）

### 1. M1 純 `B=1` 基準 vs M2.5 內建 Hybrid MTP（官方 `run_qwen4.py` CLI 實測）

| 配置（`ple-cache-mb 2048`） | 上下文（無損 FP16 KV） | 載入時間 | 解碼吞吐量（Steady） | Prefill 1K / 4K | 執行後 `MemAvail` | PLE `mincore_pages` |
|---|---:|---:|---|---:|---:|---:|
| **M1 純 `B=1`（預設，無 MTP）** | `32K` | `39.45s` | **`49.57–51.09 tok/s`**（`post_gpu med=18.65–18.72 ms`） | `1,251.5 / 1,273.9 tok/s`\* | `~55 GiB` | `0` |
| **M1 純 `B=1`（預設，無 MTP）** | `256K` | `30.69s` | **`50.60 tok/s`**（`post_gpu med=18.80 ms`） | — | `51.21 GiB` | `0` |
| **M2.5 MTP (`K=2`, `grouped`, `nvfp4` draft head)** | `32K` | `40.40s` | **`67.48–91.82 tok/s`**（見下表，`step med=27.73–29.23 ms`） | `995.0 / 964.9 tok/s`† | `49.77 GiB` | `0` |
| **M2.5 MTP (`K=2`, `grouped`, `nvfp4` draft head)** | `256K` | `38.78s` | **`99.31 tok/s`**（`PY_code`，`acc=1.83/2`，`med=28.34 ms`） | — | `45.54 GiB` | `0` |

> \* M1 1K/4K prefill 係於啟用 W4A4 MoE 前版本測得；改為預設 `W8A8 MXFP8 + W4A16 BF16-TC MoE` 後，不含 MTP KV 同步之 1K prefill 為 **`1,102.6 tok/s`**（`929 ms`）。  
> † 含 1 層 MTP KV prefill 同步與預設 `W8A8 MXFP8 + W4A16 BF16-TC MoE`。

### 2. M2.5 GPU 元件剖析（40 層實權重，CUDA Graph 純 GPU 時間 `T=1` vs `T=4`）

| 元件 | `T=1` | `T=4`（M2 優化前） | **`T=4`（M2.5 優化後）** | `T=4 / T=1` 倍率 | 優化方式 |
|---|---:|---:|---:|---:|---|
| `81× HC_pre` (`bf16x`) | `3.38 ms` | `5.54 ms` | **`3.41 ms`** | **`1.01×`** | 擴充 `bf16x_hc_down_inj` 至 `1 <= M <= 8` |
| `30× GDN` (`MXFP8`) | `6.55 ms` | `14.21 ms` | **`7.07 ms`** | **`1.08×`** | 零 smem 256B-coalesced exact-FP32 `smallm_fp32` |
| `10× QSA` (`MXFP8`) | `1.50 ms` | `3.78 ms` | **`1.64 ms`** | **`1.09×`** | 同上（`200 GB/s`，`1.03–1.05×` M=1） |
| `40× MoE` (`NVFP4`) | `4.49 ms` | `14.66 ms`（舊 grp） | **`6.86 ms`**（`ung=8.77 ms`） | **`1.53×`** | 緊湊活躍專家排程 `grid_y = min(E, M*K)`（2 rows/warp） |
| `1× LM_head` (`bf16x`) | `3.26 ms` | `3.22 ms` | **`3.35 ms`** | **`1.03×`** | 原生 `bf16x` 12-bit 無損壓縮 GEMM |
| **40 層 GPU 合計** | **`19.19 ms`** | **`39.39 ms`**（`2.08×`） | **`22.33 ms`** | **`1.16×`** | 節省 **`17.06 ms`**（Verify 加速 **`1.76×`**） |

### 3. M2.5 MTP `K = 2, 3, 4, 5` 掃描實測（32K、`verify_moe=grouped`、`draft_lm_head=nvfp4`）

單次載入 5-prompt 掃描結果（`K=2` 全面勝出，已設為 `--mtp-k` 預設值）：

| Prompt | `K=2` (`T_v=3`) | `K=3` (`T_v=4`) | `K=4` (`T_v=5`) | `K=5` (`T_v=6`) | 官方 CLI `K=2`（`W8A8+W4A16`） |
|---|---:|---:|---:|---:|---:|
| `EN_math` | **`99.81 tok/s`** (`1.80/2`) | `83.42 tok/s` (`1.80/3`) | `78.92 tok/s` (`2.33/4`) | `75.17 tok/s` (`2.33/5`) | `85.29 tok/s` (`1.50/2`) |
| `PY_code` | **`97.59 tok/s`** (`1.69/2`) | `92.42 tok/s` (`2.03/3`) | `83.75 tok/s` (`2.27/4`) | `73.72 tok/s` (`2.00/5`) | `91.82 tok/s` (`1.69/2`) |
| `ZHTW_dgx` | **`79.51 tok/s`** (`1.19/2`) | `70.38 tok/s` (`1.29/3`) | `56.01 tok/s` (`1.13/4`) | `56.49 tok/s` (`1.29/5`) | `77.53 tok/s` (`1.21/2`) |
| `THINK_dice` (`low`) | `80.99 tok/s` (`1.24/2`) | **`81.28 tok/s`** (`1.66/3`) | `70.70 tok/s` (`1.60/4`) | `66.29 tok/s` (`1.63/5`) | `84.93 tok/s` (`1.38/2`) |
| `Steady 128-tok` | **`70.98 tok/s`** (`0.95/2`) | `64.14 tok/s` (`1.13/3`) | `60.18 tok/s` (`1.23/4`) | `44.60 tok/s` (`0.84/5`) | `67.48 tok/s` (`0.90/2`) |
| **5-Prompt 均速** | **`85.78 tok/s`**（`step=27.5 ms`） | `78.33 tok/s` (`32.2 ms`) | `69.91 tok/s` (`37.4 ms`) | `63.25 tok/s` (`40.2 ms`) | **`81.41 tok/s`**（`PLE mincore=0`） |

## Real Checkpoint Parity Gate 實測結果（`test_parity_real_qwen4.py`）

以真實 `Qwen/Qwen4-35B-A3B` 權重進行兩階段對照驗證（全數通過）：

### Gate 1：單層實機打包引擎 vs HF 原始 BF16 HTTP Range 純 NumPy FP64 參考（8 個真實 `EN_math` token）

| 項目 | 實測指標 | 判定 |
|---|---|---|
| `embed_tokens`（8 列 HTTP Range） | `max_abs = 0.000e+00`（逐位一致） | PASS |
| Layer 0 GDN（`16k32v GROUP=2`，MXFP8 vs HF BF16） | `cos = 0.999707` | PASS (`>= 0.998`) |
| Layer 0 MoE Router（256E top-8） | 隔離 `max_abs = 1.176e-06`（`8.00/8.0`）；串接 `cos = 0.999999`（`7.75/8.0`） | PASS |
| Layer 0 MoE + HC 完整輸出（48 個活躍專家 NVFP4/MXFP8 vs HF BF16） | `moe_cos = 0.998288`，`full_L0_cos = 0.998875` | PASS (`>= 0.995`) |
| Layer 1 PLE（`O_DIRECT` MXFP8 vs 128 列 HF BF16 + `D=3` conv1d） | `cos = 0.999993`，`mincore_pages = 0` | PASS (`>= 0.998`) |
| Layer 3 QSA（`16q2kv D=256`）+ Indexer（`4Q/1K D=128 CR=4`）+ HC | `qsa_cos = 0.999153`，`idx_blk_cos = 0.999839`，`attn_blk_cos = 0.999975` | PASS (`>= 0.998`) |

### Gate 2：完整 40 層 `248,320` 詞表 Logits 與逐 Token Parity

| 對照項目 | `EN_math`（42 prompt toks） | `PY_code`（46 prompt toks） | 判定 |
|---|---|---|---|
| **40L `B=1` CUDA Graph vs `B=1` Eager**（12 toks） | `cos = 1.00000000`，`max_abs = 0.000e+00`，`argmax = True` | — | PASS |
| **40L Prefill（`chunk=256`, `W8A8+W4A16`）vs `B=1` Decode** | `cos = 0.954530`，`top1 = True (16/16)`，`top5 = 5/5` | `cos = 0.980850`，`top1 = True (71093/71093)`，`top5 = 4/5` | PASS |
| **40L `B=1` Decode vs `MTP(K=2, grouped)` Verify** | `step0 cos = 0.999999`，`tokens = 16/16` 完全一致 | `step0 cos = 0.999998`，`tokens = 16/16` 完全一致 | PASS |

## 快速啟動與測試指令

```bash
export DEV=CUDA HCQ_RUNTIME_DEV=CPU:CLANG PATH=/usr/local/cuda/bin:$PATH
export PYTHONPATH=/home/termtek/repos/tinygrad   # pinned commit 166777c
PY=/home/termtek/repos/tinygrad/.venv/bin/python

# 1. 離線單元測試 + 78 個 sm_121a kernel 0-spill 稽核 + 4 層合成 parity（含 QSA T=640 子分塊測試）
$PY -m unittest -v test_m0_qwen4.py test_model_qwen4.py test_mtp_qwen4.py

# 2. 真實 checkpoint parity gate（需 /mnt/x10/qwen4-35b-a3b/packed 與網路連線 HF HTTP Range）
$PY -m unittest -v test_parity_real_qwen4.py

# 3. 預設純 B=1 推論（不載入 MTP）
$PY run_qwen4.py --max-context 32768 --ple-cache-mb 2048 --bench

# 4. 啟用內建 Hybrid MTP（K=2, grouped compact MoE, NVFP4 draft LM head）
$PY run_qwen4.py --max-context 32768 --ple-cache-mb 2048 --mtp --bench

# 5. 256K 無損 FP16 KV + MTP 驗證
$PY run_qwen4.py --max-context 262144 --ple-cache-mb 2048 --mtp --max-tokens 128 \
  --prompt "Write a concise Python function is_prime(n: int) -> bool using 6k+-1 optimization."
```

## 測試套件一覽

- `test_m0_qwen4.py`（8 項）：NVFP4/MXFP8 量化、**78/78 `sm_121a` PTXAS `0B/0B` spills 稽核**、GDN `GROUP=2`、QSA、256E MoE、4-stream HC `bf16x`、PLE 雜湊與 `O_DIRECT` `mincore=0`、Qwen4 `tiktoken` 黃金集。
- `test_model_qwen4.py`（1 項）：4 層完整模型 Prefill vs Decode vs `TC-64` parity 與 CUDA Graph 決定性驗證。
- `test_mtp_qwen4.py`（3 項）：M2 / M2.5 kernel FP64 驗證、4 層 MTP vs `B=1` 逐 token 一致性與狀態回滾、QSA `T=640 > 512` 子分塊 parity。
- `test_parity_real_qwen4.py`（2 項）：真實 40 層 checkpoint Gate 1（HF BF16 HTTP Range 單層對照）與 Gate 2（40 層 248,320 詞表全路徑 logits / token 對照）。
