# Qwen4-35B-A3B · tinygrad / DGX Spark (GB10)

在單台 NVIDIA DGX Spark（GB10，`sm_121a`，128 GiB 統一記憶體 / OS 可見 `121 GiB`，理論頻寬 `273 GB/s`）上，以 tinygrad CUDA 後端原生執行 [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B)。

所有載入器、NVMe `O_DIRECT` + `io_uring` PLE 查表、`sm_121a` CUDA kernel、內建 1 層 Hybrid MTP 投機解碼與實機驗證測試均集中於本 private repo，不推送至公開的 `frankekn/tinygrad`。

## 執行契約與相依鎖定

本專案明確區分**核心模型 API／CLI**與**OpenAI HTTP 服務**兩套執行契約，各自獨立驗證、互不混用：

- **契約 A（核心模型 API／CLI 預設：`enable_mtp=False`，純 `B=1`）**：`load_qwen4_packed()` 與 `run_qwen4.py` 預設**不載入** MTP 權重，走純 40 層 `B=1` 雙階段重疊 CUDA Graph（`PLE O_DIRECT` 與 GPU 計算重疊），對應 **Gate 1 / Gate 2 / Gate 3**；加上 `--mtp`（或 `enable_mtp=True`）才會啟用內建 1 層 Hybrid MTP（預設 `--mtp-k 2`、`--verify-moe grouped`、`--draft-lm-head nvfp4`，統一由 `Qwen4BatchMTPGraphRunner` 執行）；多路並發則透過 `generate_batch_greedy()` / `run_qwen4.py --bench-batch 1,2,4,8` 執行統一 `batch_meta` 異質位置雙階段重疊 CUDA Graph（`1 <= M <= 4` 走單核融合 `down_wsum_batch`、`5 <= M <= 16` 走 `compact_grouped` MoE，切換 `batch_size` 自動釋放舊 KV 緩衝）。
- **契約 B（OpenAI HTTP 服務預設：`server_qwen4.py` / `serve.sh`）**：面向多輪 Agent 與並發 HTTP 客戶端，預設開啟 `max_context=262144`、`max_batch=4`、`mtp=True (K=2)`、`PrefixCheckpointCache`（`16` 份 / `4.0 GiB`）、chunked prefill 交錯與 GPU Top-64 取樣（對應 **Gate 2b** 與 `test_server_qwen4.py`）；未指定 `top_k` 時依 Qwen4 官方 thinking 設定預設 `default_top_k=20`（顯式傳入 `top_k=0`、`top_k > 64` 或任一 penalty 則自動退回完整 248,320-vocab FP32 logits 取樣）。若需純 `B=1` 無 MTP 服務，可傳 `MTP=0 MAX_BATCH=1 MAX_CHECKPOINTS=0 ./serve.sh start`。
- **停止詞預設契約**：`generate_greedy()`、`generate_mtp()` 與 `generate_batch_greedy()` 在未指定 `stop_ids` 時，預設使用 checkpoint 定義的 `{eos_token_id, eot_token_id} = {248044, 248046}`。
- **Prefill 精度與分塊預設契約**：`prefill_w4a4_moe=False`、`prefill_chunk_size=1024`（預設），`M >= 128` Prefill 採用 **W8A8 MXFP8 Dense + 無損 W4A16 BF16-TC Tiled MoE（`TILE_M=64, WN=8`，無 atomic 100% 逐位決定性）+ 融合 `hc_inject_and_grouped_rmsnorm`（BF16 輸出）+ 滿載 48-SM `bf16x` HC Prefill 核**，避免對原生 BF16 活化做 4-bit FP4 量化造成 40 層 logits 失真，並經實測 `chunk=256/512/1024` 跨分塊 logits 完全逐位一致（`cos=1.00000000, max_abs=0.00e+00`）（實驗性 W4A4 FP4-TC MoE 保留於 `prefill_w4a4_moe=True`）。
- **上下文規格與實機驗證範圍**：模型原生 `max_position_embeddings = 1,048,576`（1M，`rope_theta = 10,000,000`、`rope_type = "default"`）；DGX Spark 實機以 **`256K`（`262,144`）無損 FP16 KV 作為日常單路／多路調校基準**（已實測 `256K` 滿窗 3/3 召回、`B=4` 異質長上下文 `[16K, 32K, 64K, 128K]` 4/4 同步召回與 `B=1..8 × 256K` 滿配擴展），同時完整驗證原生 **`1M`（`1,048,576`）滿窗冷預填充、3/3 跨百萬召回與高位置解碼**。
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

### 1. 純 `B=1` 基準 vs 內建 Hybrid MTP（Tier 1 逐位融合 + Prefill 滿載分塊修正後，官方 `run_qwen4.py` CLI 實測）

| 配置（`ple-cache-mb 2048`，預設 `--prefill-chunk 1024`） | 上下文（無損 FP16 KV） | 載入時間 | 解碼吞吐量（Steady） | Prefill 1K / 4K | 執行後 `MemAvail` | PLE `mincore_pages` |
|---|---:|---:|---|---:|---:|---:|
| **純 `B=1`（預設，無 MTP，727 圖節點）** | `32K` | `29.76s` | **`48.10–50.85 tok/s`**（冷機最高 `52.36 tok/s`，`post_gpu med=18.26–19.60 ms`） | **`2,422.2 / 2,189.3 tok/s`**\* | `51.38 GiB` | `0` |
| **純 `B=1`（預設，無 MTP，727 圖節點）** | `256K` | `33.71s` | **`51.42 tok/s`**（`post_gpu med=18.67 ms`） | — | `50.72 GiB` | `0` |
| **MTP (`K=2`, `grouped`, `nvfp4` draft head)** | `32K` | `32.19s` | **`68.13–94.63 tok/s`**（5-Prompt 均速 **`83.41 tok/s`**，`step med=27.26–28.26 ms`） | **`2,200.9 / 2,066.8 tok/s`**† | `51.02 GiB` | `0` |
| **MTP (`K=2`, `grouped`, `nvfp4` draft head)** | `256K` | `32.20s` | **`95.56 tok/s`**（`PY_code`，`acc=1.75/2`，`med=28.11 ms`） | — | `45.87 GiB` | `0` |

> \* 預設 `W8A8 MXFP8 Dense + 無損 W4A16 BF16-TC Tiled MoE` Prefill（`chunk=1024`，不含 MTP KV 同步）：修正原 `bf16x_hc_down_inj` 8-CTA 閒置 40/48 SM 瓶頸（`80× HC down_inj` `T=256`: `69.1 → 14.2 ms`、`T=1024`: `69.9 → 19.8 ms`）、`bf16x_hc_up_mix` 降暫存器 `64×64` 切塊（`178 → 80 regs`，`40.8 → 26.5 ms`）、融合 Prefill `hc_inject_and_grouped_rmsnorm`（BF16 輸出，`235 GB/s`）、升級無損 `W4A16 BF16-TC` MoE `TILE_M=64, WN=8, K_CHUNK=128` 零 atomic 合併寫出（`40× MoE` `T=1024`: `328.3 → 174.6 ms`），並修復 `_ROUTER_TOPK_TMPL` 與 `_PLE_GATE_AND_NORM_TMPL` 兩處 shared-memory WAR 資料競爭（`compute-sanitizer --tool racecheck` 0 hazards）。`1K` Prefill 自 `1,109.7 → 2,422.2 tok/s`（**`2.18×`**）、`4K` 自 `1,078.9 → 2,189.3 tok/s`（**`2.03×`**），短提示（45–53 tok）TTFT 維持 `~96–111 ms` 無退化。  
> † 含 1 層 MTP KV prefill 同步與預設 `W8A8 MXFP8 + W4A16 BF16-TC MoE`（`1K` 自 `1,002.7 → 2,200.9 tok/s` `2.19×`、`4K` 自 `977.6 → 2,066.8 tok/s` `2.11×`）。

#### 40 層 Prefill 實機元件剖析與分塊縮放（`W8A8 MXFP8 + 無損 W4A16 BF16-TC MoE`）

| `prefill_chunk` | 短提示 TTFT（45 tok） | `1K` Prefill | `4K` Prefill | 跨 run 決定性 | 對 `chunk=256` 40L Logits 差異（512t 自然文本 / 1K） | `32K` `MemAvail` |
|---:|---:|---:|---:|---|---|---:|
| `256` | `82.8 ms` | `1,902.3 tok/s` (`538.3 ms`) | `1,844.9 tok/s` (`2,220.2 ms`) | `0.0e+00` | REF | `55.58 GiB` |
| `512` | `85.5 ms` | `2,232.5 tok/s` (`458.7 ms`) | `2,152.1 tok/s` (`1,903.2 ms`) | `0.0e+00` | `cos=1.00000000, max_abs=0.00e+00`（逐位一致） | `55.46 GiB` |
| **`1024`（預設）** | **`82.6 ms`** | **`2,476.1 tok/s`** (`413.6 ms`) | **`2,297.6 tok/s`** (`1,782.7 ms`) | **`0.0e+00`** | **`cos=1.00000000, max_abs=0.00e+00`（逐位一致）** | **`54.80 GiB`** |

> 40 層純 GPU 元件耗時（`T=1024` 合計 `398.1 ms` / `2,572.5 tok/s`）：`80× HC = 77.7 ms`（`down_inj 19.8 + up_mix 26.5 + inj_norm_bf16 31.4`）、`40× MoE = 174.6 ms`（`routed 137.5 + sh+router 24.1 + wsum 13.0`）、`30× GDN = 114.2 ms`、`10× QSA = 31.4 ms`。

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

| Prompt | `K=2` (`T_v=3`) | `K=3` (`T_v=4`) | `K=4` (`T_v=5`) | `K=5` (`T_v=6`) | 官方 CLI `K=2`（Tier 1 優化後） |
|---|---:|---:|---:|---:|---:|
| `EN_math` | **`99.81 tok/s`** (`1.80/2`) | `83.42 tok/s` (`1.80/3`) | `78.92 tok/s` (`2.33/4`) | `75.17 tok/s` (`2.33/5`) | **`88.40 tok/s`** (`1.50/2`) |
| `PY_code` | **`97.59 tok/s`** (`1.69/2`) | `92.42 tok/s` (`2.03/3`) | `83.75 tok/s` (`2.27/4`) | `73.72 tok/s` (`2.00/5`) | **`95.32 tok/s`** (`1.69/2`) |
| `ZHTW_dgx` | **`79.51 tok/s`** (`1.19/2`) | `70.38 tok/s` (`1.29/3`) | `56.01 tok/s` (`1.13/4`) | `56.49 tok/s` (`1.29/5`) | **`79.40 tok/s`** (`1.21/2`) |
| `THINK_dice` (`low`) | `80.99 tok/s` (`1.24/2`) | **`81.28 tok/s`** (`1.66/3`) | `70.70 tok/s` (`1.60/4`) | `66.29 tok/s` (`1.63/5`) | **`87.32 tok/s`** (`1.38/2`) |
| `Steady 128-tok` | **`70.98 tok/s`** (`0.95/2`) | `64.14 tok/s` (`1.13/3`) | `60.18 tok/s` (`1.23/4`) | `44.60 tok/s` (`0.84/5`) | **`68.79 tok/s`** (`0.90/2`) |
| **5-Prompt 均速** | **`85.78 tok/s`**（`step=27.5 ms`） | `78.33 tok/s` (`32.2 ms`) | `69.91 tok/s` (`37.4 ms`) | `63.25 tok/s` (`40.2 ms`) | **`83.85 tok/s`**（`PLE mincore=0`） |

### 4. 256K 基準滿上下文、原生 1M 滿窗與多路並發（`B=1, 2, 4, 8 × 256K`）實機驗證

所有測試均於 40 層實權重、線上 `:8891` 共存、無損 FP16 KV 與 `PLE mincore_pages = 0` 下實測完成：

#### A. 滿上下文冷預填充 + 跨全視窗 Needle-in-a-Haystack（NIAH）召回 + 滿窗高位置解碼

| 視窗配置 | 實際冷預填充長度 | 滿窗預填充均速（耗時） | NIAH 精確召回（8 位密碼） | 滿窗高位置穩態解碼 | 結束 `MemAvail` | PLE `mincore` |
|---|---:|---:|---|---|---:|---:|
| **`256K`（`262,144`，主力調校基準）** | `262,016 tok` | **`1,951.5 tok/s`** (`134.3s`) | **`3/3 PASS`**（0% / 50% / 98% 深度） | **`45.12 tok/s`**（`pos=262,112`, `step=22.16 ms`） | `50.5 GiB` | `0` |
| **`B=4` 異質長上下文（`256K` 視窗）** | `[16K, 32K, 64K, 128K]`（240K KV） | **`2,103.3 tok/s`** (`116.8s`) | **`4/4 PASS`**（4 路不同深度同步召回） | **`122.24 tok/s`**（`30.56/路`, `step=32.72 ms`） | `35.3 GiB` | `0` |
| **原生 `1M`（`1,048,576`）** | `1,048,448 tok` | **`1,638.9 tok/s`** (`639.7s`) | **`3/3 PASS`**（含 `1,048,432 tok` 前） | **`38.12 tok/s`**（`pos=1,048,544`, `step=26.23 ms`） | `33.31 GiB` | `0` |

#### B. 256K 基準多路並發擴展（官方 CLI `run_qwen4.py --max-context 262144 --bench-batch 1,2,4,8 --max-tokens 128`）

| 並發路數（每路無損 `256K` FP16 KV） | 總 KV 容量 | 總穩態解碼吞吐 | 單路速度 | Step 延遲（PLE / GPU） | CUDA Graph 節點（pre / post） | 執行後 `MemAvail` | 40 層對 `B=1` Parity |
|---|---:|---:|---:|---|---|---:|---|
| **`B=1 × 256K`**（`fused_down_wsum`） | `256K` | **`51.27 tok/s`** | `51.27 tok/s` | `19.50 ms`（`0.65 / 18.81 ms`） | `20 / 708` | `52.50 GiB` | REF |
| **`B=2 × 256K`**（`fused_down_wsum`） | `512K` | **`87.91 tok/s`**（暖快取 `91.76`） | `43.95 tok/s` | `22.75 ms`（`0.81 / 21.89 ms`） | `20 / 708` | `47.71 GiB` | 逐 token 一致 |
| **`B=4 × 256K`**（`fused_down_wsum`） | `1M` | **`131.75 tok/s`**（暖快取 `135.20`） | `32.94 tok/s` | `30.36 ms`（`1.55 / 28.73 ms`） | `20 / 708` | `37.30 GiB` | **`4/4` 40L 逐 token 100% 一致** |
| **`B=8 × 256K`**（`compact_grouped`） | **`2M`** | **`192.08 tok/s`** | `24.01 tok/s` | `41.65 ms`（`2.67 / 38.90 ms`） | `22 / 786` | **`16.24 GiB`** | 逐 token 一致（`PLE mincore=0`） |

> **說明**：表 B 每路皆已預先配置完整 `256K` 無損 FP16 KV（`B=8` 總 KV `2M`），並以短 prompt 連發 `128 tok` 量測解碼吞吐；填滿高位置長上下文之實測見上表 A（`256K` 滿窗 `45.12 tok/s`、`B=4` 異質 `[16K, 32K, 64K, 128K]` 總 `240K` KV `122.24 tok/s`），8 路皆填滿 `256K` 之極限情境另待實測。經真實 40 層語料 A/B 實測，混合 MoE 派發於 `1 <= M <= 4` 採用逐位一致的單核融合 `cuda_nvfp4_moe_down_wsum_t1`（較 `compact_grouped` 純 GPU 快 `1.6 ms`、減少 `120` 個圖節點），於 `5 <= M <= 16` 採用 `compact_grouped`（利用真實語料多路專家共享率，`B=8` 純 GPU 快 `3.02 ms`，`168.95 → 192.08 tok/s`）；搭配零 smem 融合 `cuda_mxfp8_gate_up_silu_smallm_fp32`（再省 `40` 次 Shared Expert `silu_mul` 啟動）與 `compute-sanitizer`（`memcheck` / `racecheck` / `synccheck` 全數 0 error / 0 hazard）。

## OpenAI 相容 HTTP 服務（`server_qwen4.py` / `serve.sh`）

內建多路 Batched MTP + Prefix Checkpoint Cache OpenAI 相容 HTTP Server（預設埠 `8892`，與 `:8891` 共存）：

- **多路 Batched MTP (`B=1, 2, 4 + MTP(K=2)`)**：每個槽位配置私有 GDN/PLE 回滾槽 `phys(slot, t) = slot if t==0 else (max_batch + slot*(T_v-1) + (t-1))` 與獨立 1 層 MTP QSA KV，搭配單次權重讀取小批量 `cuda_nvfp4_smallm_gemm` 草稿頭與 exact-FP32 `M <= 12` MXFP8 GEMM；1–4 路並發請求皆全程保有 MTP，並可在任意槽位子集間無縫切換 `B=1 ↔ B=2 ↔ B=4`。
- **Prefix Checkpoint Cache + Chunked Prefill 交錯**：`PrefixCheckpointCache`（預設 `--max-checkpoints 16`、`--max-checkpoint-gb 4.0`）於預填充完成後透過可重用 `32 MiB` pinned host staging buffer 對 GDN/PLE/QSA KV/`idx_k_blk`/`idx_k_ring` 尾段與 MTP KV 拍攝逐位無損主機快照（`56fed84`：`capture` 中位數 `~542 ms → 30.7 ms`、暖機 `9.5 ms`，`restore` 中位數 `17.2 ms`，`max_abs = 0.0`），多輪請求命中時直接還原並以 1-token MTP 橋接；若有其他槽位正在解碼，新請求自動改以 1024-token chunk 與解碼步交錯執行避免頭端阻塞。
- **GPU Top-64 精確取樣 + Compact `B=2` Decode Graph**：在圖內以 `cuda_topk_batch_f32`（`K=64`）輸出排序 top-64，對 `temperature > 0`、`1 <= top_k <= 64`、無 penalty 請求免除 4–12 MB FP32 logits DtoH；當 MTP 關閉或接近 `max_context` 尾段時自動退回 `batch_meta` 壓縮 `B=1/2/max_batch` CUDA Graph。
- **端點、協定與遙測**：`GET /health`（含 `graphs_captured`、`prefix_cache`、`metrics` 累計統計）、`GET /v1/models`、`POST /v1/chat/completions`（非串流、SSE 串流、keepalive、`stream_options.include_usage`、`usage.prompt_tokens_details.cached_tokens`、控制 token ID 驅動的 `reasoning_content` / `content` / `tool_calls` 解析、斷線中斷預填充與解碼）、`POST /v1/completions`，以及 `logs/server.log` 單行請求遙測。
- **服務預設配置（契約 B，對應 Needlefish 與多輪 Agent 客戶端）**：`max_context=262144`、`max_batch=4`、`mtp=True (K=2)`、`PrefixCheckpointCache (16 / 4.0 GiB)`、`default_reasoning_effort=high`（自動相容 OpenAI `none/minimal/medium/high/xhigh` 與 `enable_thinking`）、`default_max_tokens=16384`、`default_temperature=0.6`、`default_top_p=0.95`、`default_top_k=20`（與核心 API `enable_mtp=False, B=1` 預設分開驗證，見下方 Gate 2b）。

### 40 層實機優化與 HTTP Smoke 實測（`:8892`，`:8891` 共存）

| 項目 | 實測結果 |
|---|---|
| 冷啟動 + 7 組 CUDA Graph 暖機（`prefill` / `decode_b1` / `decode_compact {2,4}` / `batch_mtp {1,2,4}`） | **`61s` ready**，`MemAvail = 30.0 GiB`，`PLE mincore = 0` |
| 40L `Batched MTP(K=2)`（`B=1` / `B=2` / `B=4` 穩態吞吐） | `B=1`: **`74.7 tok/s`**；`B=2`: **`134.3 tok/s`**（`67.2/stream`）；`B=4`: **`144.6 tok/s`**（`36.2/stream`，`avg_acc=1.28`） |
| 40L `Compact B=2` Decode Graph（`slots [1,3]`，無 MTP 退回路徑） | **`92.1 tok/s`**（`46.1/stream`） |
| 40L `PrefixCheckpointCache`（`prefix=2290 mod4=2, suffix=38`，113.9 MB） | 還原 GPU state 與原槽位 **`max_abs = 0.0`**，Turn 2 prefill **`3.87×`** 加速（`1.192s → 0.308s`），15/15 MTP token 完全一致 |
| 線上 HTTP 多輪 + 4 路併發 Batched MTP Smoke（`temp=0.6, top_k=20`） | Turn 1 `'391'` → Turn 2 `'400'`（`cached_tokens=185/185`）；4 路併發全數走 Batched MTP（`20–22 steps/req`，`avg_acc=1.18–1.35`），`PLE mincore = 0` |
| 40L `56fed84` 32 MiB Pinned Host Staging（`pos=2290`，`113.9 MiB`） | `capture` 中位數 **`30.7 ms`**（暖機第 3 次 **`9.5 ms`**，較舊 pageable `~542 ms` 快 **`17.7×–57×`**）；`restore` 中位數 **`17.2 ms`**；`max_abs = 0.0` |
| 40L `56fed84` 確定性 QSA Radix Top-K（`pos=3322 > 2048`，重複語料連跑 2×） | `prefill_max_abs = 0.000e+00`，`decode_6steps_max_abs = 0.000e+00`，`7/7` token 完全一致，`compute-sanitizer --tool racecheck` **`0 hazards`**，`PLE mincore = 0` |
| `56fed84` 統一 Batch / MTP Graph Runner 清理與封關 | 淨減 **`-451` 行**（`+343 / -794`），`112/112` `sm_121a` kernel `0B/0B` spills，`memcheck` **`0 errors`** + `racecheck` **`0 hazards`**，單一 HEAD 40L Gate 1 / 2 / 2b / 3 全數封關（`.test_scratch/closure-56fed84-*.log`） |

### Needlefish End-to-End Agent 評測（正式 `public87` 上榜 + `dcfd1ba` `93×3` 參考）

於 `:8892`（4 路 HTTP 並發、`Batched MTP K=2` + `PrefixCheckpointCache`）完成正式凍結基準 `public87`（`56fed84` @ `a5a0c68`，Pi 1.8.0，已合併至 [`frankekn/needlefish#314`](https://github.com/frankekn/needlefish/pull/314)，`2h14m55s` 單次不中斷完成）與延伸題集 `dcfd1ba` `93×3`（`cb842ca`，`3h07m04s`）：

| 評測基準（`high-x3`） | Recall（T1 / T2 / T3） | False Positive | Balanced | Mean / Median | 備註 |
|---|---:|---:|---:|---:|---|
| **正式 `public87`（`56fed84` @ `a5a0c68`，261 draws）** | **`86.89%`**（`T1 20/21 [95.24%] / T2 88.89% / T3 79.63%`） | **`0.00%`**（`0/72`） | **`92.86%`**（`score-v2`, `CI 88.9%–96.8%`） | **`121.6s` / `100.1s`** | **Rank 9（6 路並列）**（[`needlefish#314`](https://github.com/frankekn/needlefish/pull/314)）；`noise/pos 0.049`、`cheat 0`、`bait 0`、`invalid 3/261`（3× `600s` 逾時）；較本機 Inkling 2 Mini high（`255.6s / 212.9s`）快 **`2.10×` / `2.13×`** |
| `dcfd1ba` 延伸題集 `93 × 3`（`cb842ca`，279 draws）\* | `86.77%`（`95.24% / 90.35% / 75.93%`） | `0.00%`（`0/84`） | `93.39%` | `160.7s` / `107.8s` | `mustFindHitRate 88.37%`、`verdictMatch 92.11%`、`noise/pos 0.0317`、`cheat 0`、`bait 0`、`invalid 1/279`（1× `1200s` 逾時）；87 題子集 `Recall 86.89% / FP 0.00% / Balanced 93.44% / mean 130.9s`；新增 6 題 `Recall 83.33% / FP 0.00%` |

> \* 正式排行榜基線為 `a5a0c68` 疊加 `holdout-pagination-round-down/spec.ts`（`promptHash e62d0889fc704541`、`fixtureSetHash 748bd9d4badc06b9`、`scorerHash 8bbc6152d8b45a43`、anti-cheat v2）；`dcfd1ba` `93×3` 使用不同 `promptHash`（`c59d803f0d0dc476`），僅作延伸題集參考。  
> **`:8892` 穩定度遙測**：正式 `public87`（`56fed84`，`2h15m`）完成 `1,385/1,385` 請求、`61.1%` prompt token 快取命中（`4.68M / 7.65M`，`867` hits）、`838.7K` completion tokens、`mtp_avg_accepted = 1.31`、`length_truncations = 0`、`PLE mincore = 0`、`MemAvail = 53.94 GiB`；`dcfd1ba` `93×3`（`cb842ca`，`3h07m`）完成 `1,824/1,824` 請求、`66.1%` 快取命中、`length_truncations = 0`、`PLE mincore = 0`。

## Real Checkpoint Parity Gate 實測結果（`test_parity_real_qwen4.py` + `verify_bf16_ref_40l.py`）

以真實 `Qwen/Qwen4-35B-A3B` 40 層權重進行完整四階段對照驗證（全數通過，最新單一最終 commit HEAD 留存 `.test_scratch/closure-56fed84-*.log`）：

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
| **40L Prefill（`chunk=1024`, `W8A8+W4A16`）vs `B=1` Decode** | `cos = 0.954530`，`top1 = True (16/16)`，`top5 = 5/5` | `cos = 0.980850`，`top1 = True (71093/71093)`，`top5 = 4/5` | PASS |
| **40L `B=1` Decode vs `MTP(K=2, grouped)` Verify** | `step0 cos = 0.999999`，`tokens = 16/16` 完全一致 | `step0 cos = 0.999998`，`tokens = 16/16` 完全一致 | PASS |

### Gate 2b：40 層多路 Batched MTP、Compact `B=2`、GPU Top-64 與 Prefix Cache 實權重驗證（契約 B）

於真實 40 層 `248,320` 詞表權重上直接驗證所有 `server_qwen4.py` 新增核心路徑（`test_03_gate2b_40l_batched_mtp_compact_and_prefix_cache_parity`）：

| 驗證項目 | 40 層實測指標 | 判定 |
|---|---|---|
| **Batched MTP 非連續槽位動態切換**（`[0]→[0,2]→[0,1,2,3]→[1,2,3]→[1,3]→[3]`，13 組快照） | 對單獨 `B=1` MTP：**`80/80` token 逐字一致**、`iso_cos >= 0.998485`；對 `B=1` GEMV：`min_cos = 0.991732`、`top1 = 13/13`；4 槽回滾 `sync_state_slot_to_base` 後：`min_cos = 0.997062`、`top1 = 4/4` | PASS |
| **Compact `B=2` Decode（`batch_meta`，非連續槽 `[1,3]`）** | 對 `B=1` GEMV：`cos = (1.000000, 0.999933)`、`top1 = 2/2` | PASS |
| **GPU Top-64 取樣 vs 完整 248,320-vocab Logits 取樣** | `80/80` Compact Decode（`top_p=0.95` 與 `1.0` 各 20 seeds）+ `2/2` Batched MTP 投機拒絕取樣 **100% 逐位一致** | PASS |
| **PrefixCheckpointCache 還原 + Suffix vs 40L HF BF16 參考**（`split=7/11, mod4=3`） | 還原+Prefill：`cos = 0.989160, KL = 0.0334, top1 = True`；還原+Decode：`cos = 0.989366, KL = 0.0284, top1 = True`（對冷解碼 `cos = 1.00000000, max_abs = 0.000e+00`）；完整還原 `max_abs = 0.000e+00` | PASS |
| **PrefixCheckpointCache 長上下文（`pos=3322 > 2048, mod4=2`，啟用 QSA 壓縮索引）** | 全 11 類 GPU 狀態快取（GDN/PLE/QSA KV/idx blk/ring + MTP KV/idx blk/ring）逐位 `max_abs = 0.0`、MTP 續寫 `10/10` token 一致、`PLE mincore = 0` | PASS |

### Gate 3：獨立 40 層串流未量化 HF BF16 參考前向（`verify_bf16_ref_40l.py`）

以 16 執行緒 HTTP Range 串流完整 40 層原始 HF BF16 權重（逐層自行路由選取活躍專家，總傳輸 `13.807 GiB`，不留大檔），於 `"The answer to 17 * 23 is"`（`T=11`）對比 40 層打包引擎：

| 對照項目 | `cos` | `KL` | `top1` | `top5` / `top10` | 逐層 `hyper_x` 餘弦曲線 |
|---|---:|---:|---|---|---|
| **40L Packed `B=1` vs 40L HF BF16** | **`0.989273`** | **`0.0328`** | **`True`** (`220 ' '`, 50.5% vs 53.4%) | **`5/5`** / **`8/10`** | `L00 0.9995 → L07 0.9974 → L15 0.9923 → L39 0.9858` |
| **40L Packed Prefill (`W8A8+W4A16`) vs 40L HF BF16** | **`0.989836`** | **`0.0300`** | **`True`** (`220 ' '`, 50.6% vs 53.4%) | **`4/5`** / **`8/10`** | 全 11 位置均 `cos = 0.979534`（`min = 0.957651`），`PLE mincore = 0` |

## 快速啟動與測試指令

```bash
export DEV=CUDA HCQ_RUNTIME_DEV=CPU:CLANG PATH=/usr/local/cuda/bin:$PATH
export PYTHONPATH=/home/termtek/repos/tinygrad   # pinned commit 166777c
PY=/home/termtek/repos/tinygrad/.venv/bin/python

# 1. 離線單元測試 + 112 個 sm_121a kernel 0-spill 稽核 + 4 層合成 parity（含多路 Batched MTP、Prefix Cache 與 HTTP server）
$PY -m unittest -v test_m0_qwen4.py test_model_qwen4.py test_mtp_qwen4.py test_batch_multiway_qwen4.py test_server_qwen4.py

# 2. 啟動 / 查詢 / 停止 OpenAI 相容 HTTP 服務（契約 B，預設 http://127.0.0.1:8892）
./serve.sh start
./serve.sh status
./serve.sh stop

# 3. 真實 checkpoint parity gate（Gate 1 + Gate 2 + Gate 2b；需 /mnt/x10/qwen4-35b-a3b/packed 與網路連線 HF HTTP Range）
$PY -m unittest -v test_parity_real_qwen4.py

# 4. 獨立 40 層串流未量化 HF BF16 參考 logits gate（Gate 3，契約 A enable_mtp=False；加上 --reuse-cache 可重用本地 11.7 MiB 快取）
$PY verify_bf16_ref_40l.py --reuse-cache

# 5. 契約 A 預設純 B=1 推論（不載入 MTP）
$PY run_qwen4.py --max-context 32768 --ple-cache-mb 2048 --bench

# 6. 啟用內建 Hybrid MTP（K=2, grouped compact MoE, NVFP4 draft LM head）
$PY run_qwen4.py --max-context 32768 --ple-cache-mb 2048 --mtp --bench

# 7. 256K 無損 FP16 KV + MTP 驗證
$PY run_qwen4.py --max-context 262144 --ple-cache-mb 2048 --mtp --max-tokens 128 \
  --prompt "Write a concise Python function is_prime(n: int) -> bool using 6k+-1 optimization."

# 8. 256K 基準多路並發擴展（B=1, 2, 4, 8 × 256K 無損 FP16 KV）
$PY run_qwen4.py --max-context 262144 --ple-cache-mb 2048 --bench-batch 1,2,4,8 --max-tokens 128
```

## 測試套件一覽

- `test_m0_qwen4.py`（8 項）：NVFP4/MXFP8 量化、**112/112 `sm_121a` PTXAS `0B/0B` spills 稽核**（含多路 Batched MTP、`batch_meta`、exact-FP32 `M=12`、`nvfp4_smallm_gemm` 與 GPU Top-64 kernel）、GDN `GROUP=2`、QSA、256E MoE（含 `nvfp4_moe_down_wsum_t1`、`mxfp8_gusilu_smallm` 與 Prefill `nvfp4_moe_t64_bf16tc_gu/dn` 逐位一致斷言）、4-stream HC `bf16x`（含 `hc_inject_and_grouped_rmsnorm` FP32/BF16 與 `M=256/640` 逐位一致斷言）、PLE 雜湊與 `O_DIRECT` `mincore=0`、Qwen4 `tiktoken` 黃金集。
- `test_model_qwen4.py`（1 項）：4 層完整模型 Prefill vs Decode vs `TC-64` parity 與 CUDA Graph 決定性驗證。
- `test_mtp_qwen4.py`（3 項）：M2 / M2.5 kernel FP64 驗證、4 層 MTP vs `B=1` 逐 token 一致性與狀態回滾、QSA `T=640 > 512` 子分塊 parity。
- `test_batch_multiway_qwen4.py`（7 項）：4 層異質長度 `B=4` 單槽預填充＋多路重疊 CUDA Graph 解碼＋非活躍槽隔離 vs `B=1` parity、`B=2/8` `generate_batch_greedy` 逐 token 一致性、`B=2 × 1M`（`1,048,576`）`u64` QSA 召回驗證、超長 prompt 不破壞活躍槽與 `B=2→B=1` 切換回歸、混合 `B=4 + MTP(K=2)` 動態切換、`B=1↔B=2↔B=4` 多路 Batched MTP + GPU Top-64 + Compact `B=2` 逐 token 一致性，以及 `PrefixCheckpointCache`（非 4 倍數對齊）＋ chunked prefill 交錯逐 token 一致性驗證。
- `test_server_qwen4.py`（3 項）：`reasoning_effort` 正規化、控制 token ID 驅動的 `<think>` / `<tool_call>` / `stop` 串流解析器，以及 4 層合成實機 HTTP `/health`（含 `batch_mtp` / `prefix_cache` / `metrics`）、`/v1/models`、非串流與多輪 prefix cache hit 對冷執行逐字一致、chunked prefill 中斷取消後立即槽位重用＋快取命中一致、SSE `include_usage`、`/v1/completions` 與 4 路併發 Batched MTP 逐字一致驗證。
- `test_parity_real_qwen4.py`（3 項）：真實 40 層 checkpoint **Gate 1**（HF BF16 HTTP Range 單層對照）、**Gate 2**（40 層 248,320 詞表核心路徑 logits / token 對照）與 **Gate 2b**（40 層多路 Batched MTP 動態槽位切換與回滾、Compact `B=2`、GPU Top-64 逐位取樣與 PrefixCheckpointCache 對 HF BF16／`pos > 2048` 狀態稽核）。
- `verify_bf16_ref_40l.py`：獨立 40 層串流未量化 HF BF16 參考 logits gate（Gate 3，內建 `--reuse-cache` prompt 校驗與門檻非零退出碼）。
