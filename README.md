# Qwen4-35B-A3B · tinygrad / DGX Spark (GB10)

在單台 NVIDIA DGX Spark（GB10，`sm_121a`，128 GiB 統一記憶體 / OS 可見 `121 GiB`，理論頻寬 `273 GB/s`）上，以 tinygrad CUDA 後端原生執行 [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B)。

所有載入器、NVMe `O_DIRECT` PLE 查表、`sm_121a` CUDA kernel、投機解碼與驗證測試均集中於本 private repo，不推送至公開的 `frankekn/tinygrad`。

## 模型架構規格（實測自 HF `config.json` 與 33 個 safetensors 標頭）

- **來源模型**：[`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B)（`qwen4_moe`，Apache-2.0，33 個 safetensors 分片，共 `1,466` 個張量，BF16 總計 **`105.842 GiB`**）
- **層數與配置**：`40` 層 = `10 × (3 × Gated DeltaNet + 1 × Qwen Sparse Attention)`，`hidden_size = 2048`，`vocab_size = 248,320`，原生上下文長度 **`1,048,576`（1M）**
- **Gated DeltaNet（30 層）**：`H_K = 16`，`H_V = 32`，`head_dim = 128`，`conv_kernel = 4`，`mamba_ssm_dtype = float32`
- **Qwen Sparse Attention（10 層）**：`H_Q = 16`，`H_KV = 2`，`head_dim = 256`，`partial_rotary_factor = 0.25`（RoPE 64 維，interleaved MRoPE `[11, 11, 10]`，`rope_theta = 10,000,000`）；Indexer 為 MQA `4Q / 1K`，`indexer_head_dim = 128`，`indexer_budget = 2048`（`indexer_compress_ratio = 4`）
- **Mixture of Experts（40 層）**：`256` 個 routed experts（`top-8`，`moe_intermediate_size = 512`）+ `1` 個 shared expert（`shared_expert_intermediate_size = 512`）
- **Hyper-Connections（4-stream Gated Residual）**：`hc_count = 4`，`hc_lowrank = 256`
- **Per-Layer N-gram Embedding（PLE，掛於 `layers.1` / `ple_layer_ids = [2]`）**：`128` 分片 × `[1,250,028, 128]` = `160,003,584 × 128` BF16（`16` heads，`ngram_size = 3`，`conv_kernel = 4`，**`38.148 GiB`**）
- **內建 Hybrid MTP**：`1` 層 `full_attention` + `256` 專家 MoE（`1.599 GiB`）
- **Vision Tower**：`qwen4_moe_vision`（27 層 ViT，`0.832 GiB`，首期純文字推論可略過）
- **Tokenizer**：`tiktoken.model` + `encoding_qwen4.py` / `tokenization_qwen4.py`，原生支援 `reasoning_effort`（`off` / `low` / `high` / `xhigh`）與 `preserve_thinking`

## 原版 BF16 權重容量細分（`105.842 GiB`）

| 模組 | 張量數 | BF16 容量（GiB） | 備註 |
|---|---:|---:|---|
| `routed_experts`（40L × 256E） | 80 | 60.000 | 每 token 僅啟用 `8 / 256`（BF16 約 `1.875 GiB/tok`，NVFP4 約 `0.53 GiB/tok`） |
| `ple_ngram_table`（Layer 1） | 131 | 38.148 | 駐留 NVMe `O_DIRECT` + 限額 S3-FIFO/LRU 熱快取，零 VRAM 常駐 |
| `embed_lm_head` | 2 | 1.895 | `[248320, 2048]` × 2（各 `0.95 GiB`） |
| `linear_attn_gdn`（30L） | 270 | 1.884 | GDN QKV / Z / Out / Conv1D / A_log / dt_bias |
| `mtp`（1L hybrid） | 31 | 1.599 | 內建 1 層 `full_attention` + 256E MoE 投機解碼頭 |
| `vision`（27L ViT） | 333 | 0.832 | 首期純文字可略過 |
| `hyper_connections` | 323 | 0.639 | 4-stream gated residual 投影與 norm |
| `full_attn_qsa`（10L） | 90 | 0.532 | QSA Q/K/V/O + Indexer QK 投影 |
| `shared_and_router`（40L） | 200 | 0.274 | Shared expert 與 router gate |
| `ple_proj_conv`（Layer 1） | 6 | 0.039 | PLE conv1d 與 key/value 投影 |
| **合計** | **1,466** | **105.842** | — |

## DGX Spark（GB10 `sm_121a`）記憶體與精度路線

與同源架構專案 `flash-next-dgx-spark-tinygrad` 高度相容，可直接複用並適配 `O_DIRECT` NVMe PLE（`ple_nvme.py` / `pack_ple.py`）、`sm_121a` NVFP4/MXFP8/BF16x kernel、GDN/QSA 融合 kernel 與單次 `cuGraphLaunch` 執行期。

1. **PLE 零 page-cache 膨脹**：將 `38.15 GiB` n-gram 表（或打包為 FP8/NVFP4）放於內建 NVMe，以 `O_DIRECT` 4096-byte 對齊讀取搭配 `2–4 GiB` 使用者態熱快取，避免統一記憶體 page cache 擠壓 CUDA VRAM。
2. **三條候選精度路線**：
   - **路線 A（原版 BF16 自打包 `sm_121a` NVFP4 Routed Experts + 無損 BF16/MXFP8 Dense）**：`routed_experts` 壓至 `~16.9 GiB`，保留 GDN/QSA/HC/LM-Head 高精度（`~5.3 GiB`），常駐 VRAM 僅 **`~22–24 GiB`**；單 token 讀取降至 `~2.6–4.8 GiB`，純 `B=1` 預估 `45–95 tok/s`，搭 MTP / DFlash2 預估 `100–200+ tok/s`，並可輕鬆撐滿 256K–1M 無損 KV（10 層 `H_KV=2, D=256` 僅 `20 KB/tok`）。
   - **路線 B（官方 [`Qwen/Qwen4-35B-A3B-FP8`](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8)，總計 `56.05 GiB`）**：常駐 VRAM 約 `~34 GiB` + NVMe FP8 PLE `~19 GiB`，`128×128` block FP8 原生直讀。
   - **路線 C（原版無損 BF16 骨幹）**：跳過 Vision 後常駐約 `~66.9 GiB` + NVMe PLE `38.15 GiB`，單機獨佔可完整放入 `121 GiB` 統一記憶體，無損基準對照用。
3. **投機解碼選項**：內建 1 層 Hybrid MTP（`K = 2..4`）或 [`RadixArk/Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2)（`0.74 GiB`）。

## 里程碑規劃

- **M0**：零大檔 HTTP Range 探測與 `sm_121a` 單層 kernel 數值對齊（`0B/0B` PTXAS spills、4-stream Hyper-Connections、GDN/QSA + Indexer、PLE 雜湊與 `O_DIRECT` 0-page-cache、`tiktoken` Qwen4 tokenizer 驗證）。
- **M1**：完整 40 層純文字 tinygrad CUDA Graph `B=1` 推論引擎（KV cache、零 CPU-GPU 同步 router、端到端精度與多主題正確性驗證）。
- **M2**：內建 1 層 Hybrid MTP（與可選 DFlash2）投機解碼、`sm_121a` kernel profiling 與效能調校。
- **M3**：OpenAI 相容 HTTP 服務與完整長上下文 / 吞吐量基準驗證（調校驗證完畢後再評估上線部署）。
