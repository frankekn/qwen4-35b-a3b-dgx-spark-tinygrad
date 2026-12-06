# Qwen4-35B-A3B on NVIDIA DGX Spark (GB10) in Pure TinyGrad

English | [繁體中文](README.zh-TW.md) | [简体中文](README.zh-CN.md) | [日本語](README.ja.md)

![Qwen4-35B-A3B: zero spills, full bandwidth](assets/banner.png)

[![Single-Spark Qwen4 benchmark: 60.17 tok/s single-stream decode, 131.05 tok/s across four streams, 5.20 s cold first-token latency for a ~9K prompt. SGLang community reference shown with its own weights and KV format.](assets/hero.png)](docs/BENCHMARKS.md#8c-unmodified-tonyd2wildab_benchpy-512-tok-thinkingoff-dropped_cachestrue--published-single-spark-references)

Native `sm_121a` inference engine for [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B) on a single NVIDIA DGX Spark (GB10, 128 GiB unified LPDDR5X, 273 GB/s theoretical peak), built directly on stock upstream TinyGrad (`tinygrad/tinygrad@bbb064c`, unmodified HCQ runtime), NumPy, and the Python 3.12 standard library. Zero PyTorch, zero `transformers`, zero `tiktoken`, zero `safetensors`, zero vLLM, and zero SGLang — with **141/141** audited core `sm_121a` CUDA/PTX kernels plus NVFP4 KV & Device-Accept kernels at **`0B/0B` PTXAS register spills** and up to **89.2% of GB10 theoretical DRAM bandwidth (`243.6 / 273 GB/s`)** inside captured CUDA Graphs.

## Headline Benchmarks (Full 40-Layer Model on Single GB10)

All measurements run on a single NVIDIA DGX Spark (`sm_121a`, practical DRAM ceiling ~235–244 GB/s) with lossless FP16 QSA KV cache, full 248,320-token vocabulary, and zero Linux OS page-cache leakage (`PLE mincore_pages = 0`).

| Workload / Mode | Context (FP16 KV) | Throughput | Notes & Verification |
|---|---:|---:|---|
| **Pure `B=1` Decode** (Stage 2C exact-FP32) | 4K / long-seq | **52.7–54.3 tok/s** | `52.7–53.2 tok/s` (4K), `53.7–54.3 tok/s` (long-seq diag); `256K` FP16 KV: **`51.4 tok/s`** |
| **Built-in 1L Hybrid MTP (`K=2`)** | 32K / 256K | **68–96 tok/s** | 5-prompt CLI avg **`83.8 tok/s`**; `256K` `PY_code`: **`95.6 tok/s`** (`acc=1.75/2`) |
| **Batched MTP (`K=2`) HTTP Server** | 256K | **134.3 / 144.6 tok/s** | `B=1`: `74.7 tok/s`, `B=2`: **`134.3 tok/s`**, `B=4`: **`144.6 tok/s`** (`avg_acc=1.28`) |
| **Pure-TinyGrad DFlash2 (`B=1`, `adaptive T_v`)** | 4K / 32K | **up to 187.3 tok/s** | 4K CLI: `PY_code` **`187.3 tok/s`** (`AL=6.33`), `EN_math` `110.1`, `ZHTW_dgx` `67.9`; 0-ULP `B=1 == T_v=4 == T_v=8` |
| **Batched DFlash2 HTTP Server (`--dflash2`)** | 32K at `B=4` (`fp16` / opt-in `nvfp4`) | **180.3 / 217.4 / 223.9 tok/s** | `B=1`: **`180.3`**; `B=2` (`T_v=4`): **`187.3`** (0-ULP vs `B=1`); `B=4` v6 `device_accept`: **`46.46 ms/step`** (`-1.66 ms/step` vs host, `217.40 tok/s` `fp16` `32K` / **`223.85 tok/s`** `--kv-format nvfp4` with `3.56x` KV savings) |
| **Prefill (`chunk=1024`, W8A8 + W4A16 BF16-TC)** | 32K | **2,422–2,476 tok/s** (1K) | 4K: **`2,189–2,298 tok/s`**; bit-identical across `chunk=256/512/1024` (`cos=1.00000000`, `max_abs=0.0`) |
| **Multi-Way `B=1..8 x 256K` Decode** | 256K/slot (2M total) | **51.3 -> 192.1 tok/s** | `B=1: 51.3`, `B=2: 87.9`, `B=4: 131.8`, `B=8: 192.1 tok/s` (`16.24 GiB` MemAvail) |
| **Full `256K` & Native `1M` Context** | 262K / 1,048,576 | **1,951.5 / 1,638.9 tok/s** prefill | `3/3` NIAH recall at both `256K` (`45.1 tok/s` decode) and `1M` (`38.1 tok/s` decode at `pos=1M`) |
| **Peak Inside-Graph Kernel Bandwidth** | 40L CUDA Graph | **243.6 GB/s (89.2% peak)** | GDN `out_proj` `243.6`, `bf16x` LM head `230.3`, GDN `in_proj` `214.2`, MoE `compact_gu` `212.3 GB/s` |
| **Kernel & Sanitizer Audit** | `sm_121a` | **0B/0B spills (`141` + `26` + `6`)** | `141/141` `test_m0_qwen4.py` + `26/26` Batched DFlash2 + `6/6` NVFP4 KV / Device-Accept kernels at `0B/0B` spills; `compute-sanitizer` (`memcheck` / `racecheck` / `synccheck`): 0 errors, 0 hazards |
| **Needlefish `public87` (`high-x3`, 261 draws)** | 256K (`B=4` MTP `K=2`) | **92.86% Balanced / 0.00% FP** | Recall `86.89%` (`T1 95.24% / T2 88.89% / T3 79.63%`), `121.6s` mean, `2h14m55s`, `1,385/1,385` reqs |
| **Needlefish `public87` (`high-x3`, 261 draws)** | 256K (`B=4` DFlash2 v5) | **92.90% Balanced / 0.00% FP** | Recall `85.79%` (`T1 90.48% / T2 88.89% / T3 77.78%`), `100.3s` mean / `73.7s` median, **`1h49m26s`** (`-25m29s` vs MTP), `1,803/1,803` reqs (`37.69 tok/s`, `avg_acc=1.770`, `81.3%` prefix hit) |
| **AIME 2025 (`30/30`, `B=4` DFlash2 `bf16+bf16x`)** | 256K (`fp16` KV) | **28/30 (93.33%) / 225.65 tok/s** | `0` wrong finished (`2` truncations @ `32K`), `296,041` comp toks, `avg_acc=2.96`, `PLE mincore=0` |
| **MATH-500 (`100` stratified, `B=4` `bf16+bf16x`)** | 256K (`fp16` KV) | **92% strict (99% equiv) / 220.93 tok/s** | `0` wrong finished (`1` truncation @ `16K`), `103,758` comp toks, `avg_acc=3.081`, `PLE mincore=0` |
| **Public `sparkDash` / `ab_bench` / `sxuff` Suites** | 256K (`fp16` KV) | **196.2 / 164.1 / 92.2 tok/s** | `MXFP8+nvfp4` drafter; matched `BF16+bf16x`: `172.3` / `145.7` / `89.6 tok/s`, `5/5` QA, bit-identical greedy `sha256`; see [docs/BENCHMARKS.md#8-public-third-party-benchmarks--standard-math-accuracy](docs/BENCHMARKS.md#8-public-third-party-benchmarks--standard-math-accuracy) |

Full breakdowns, roofline tables, parity gates, and sweep measurements are documented in [docs/BENCHMARKS.md](docs/BENCHMARKS.md).

## Showcase

Qwen4 generated six self-contained HTML animations. The model output HTML code for each scene, and a browser ran that code to render the visuals.

[![Six Qwen4-generated HTML scenes from one DGX Spark](assets/showcase/six-scenes.png)](assets/showcase/six-scenes.png)

![Koi pond animation rendered from Qwen4-generated HTML](assets/showcase/koi-pond.gif)

In a single run on December 6, 2026, one NVIDIA DGX Spark completed all six requests in **490.3 seconds** using MTP `K=2`, four concurrent requests, high reasoning, temperature `1`, top-p `0.95`, and top-k `20`.

[Watch all six animations (MP4)](assets/showcase/qwen4-japan-six.mp4) · [View the prompts (JSON)](assets/showcase/prompts.json)

The Shinkansen segment in the video is cropped and enlarged for visibility; the generated HTML below is unedited.

- [Koi pond](assets/showcase/koi-pond.html)
- [Mount Fuji and torii gate](assets/showcase/fuji-torii.html)
- [Fushimi Inari](assets/showcase/fushimi-inari.html)
- [Kinkaku-ji in autumn](assets/showcase/kinkakuji-momiji.html)
- [Osaka cherry blossoms](assets/showcase/osaka-sakura.html)
- [Shinkansen and Mount Fuji](assets/showcase/shinkansen-fuji.html)

## Key Engineering Highlights

1. **Roofline-Grade `sm_121a` Kernel Suite (`0B/0B` PTXAS Spills)**: Every dense projection (MXFP8), routed MoE expert stack (NVFP4), Hyper-Connection transform (`bf16x`), GDN recurrence/chunk-WY, QSA sparse attention + radix top-K, native NVFP4 QSA KV quant/dequant, and DFlash2 block-diffusion drafter + device acceptance runs via custom `sm_121a` PTX/CUDA kernels launched inside `cuGraphLaunch` graphs with zero register spills (`141/141` `test_m0_qwen4.py`, `25/25` `eval_gb10.py --mode static`, `6/6` `test_hibana_ideas_qwen4.py`; architecture overridable via `QWEN4_NVCC_ARCH`). See [docs/ARCHITECTURE.md#3-kernel-suite-map](docs/ARCHITECTURE.md#3-kernel-suite-map).
2. **Bit-Exact Lossless 12-Bit `bf16x` Compression (`230.3 GB/s` LM Head)**: Compresses BF16 weights (`lm_head` and 80 Hyper-Connection projections) by 25% with zero quantization error using exponent-base packing and inline PTX `bf16x_dec` / `ld.global.nc.L1::no_allocate` streaming, reaching `230.3 GB/s` inside the 40-layer CUDA Graph. See [docs/ARCHITECTURE.md#4-lossless-12-bit-bf16x-compression](docs/ARCHITECTURE.md#4-lossless-12-bit-bf16x-compression).
3. **Zero Page-Cache NVMe PLE Offload (`O_DIRECT` + `io_uring` + S3-FIFO)**: Streams the 160,003,584-row (`19.670 GiB` packed MXFP8) Per-Layer N-gram Embedding table directly from NVMe with sorted page-coalesced `io_uring` `O_DIRECT` reads, a bounded `2 GiB` S3-FIFO hot cache, and 2-stage CUDA Graph overlap (Layer 0 runs concurrently with Layer 1 PLE I/O), verified at `mincore_pages = 0` so unified LPDDR5X memory is never polluted. See [docs/ARCHITECTURE.md#5-nvme-ple-pipeline-and-two-stage-graph-overlap](docs/ARCHITECTURE.md#5-nvme-ple-pipeline-and-two-stage-graph-overlap).
4. **0-ULP Unified Exact-FP32 Small-M Accumulation + 2-Phase RO GDN Verify**: Unifies `M=1..12` MXFP8 projections onto a 256B-coalesced exact-FP32 reduction schedule (`M=1 == T_v=4 == T_v=8` at 0 ULP) and replaces redundant GDN rollback state copies with read-only speculative verification (`gdn_recurrence_verify_ro`) plus a `0.663 ms` compact state commit (`gdn_recurrence_commit`). See [docs/ARCHITECTURE.md#6-zero-ulp-small-m-unification-and-two-phase-gdn-verify](docs/ARCHITECTURE.md#6-zero-ulp-small-m-unification-and-two-phase-gdn-verify).
5. **Pure-TinyGrad DFlash2 + Device-Resident Verification & Optional NVFP4 KV**: Implements the 5-layer block-diffusion drafter (`RadixArk/Qwen4-35B-A3B-Dflash2`, `block_size=8`, `2.931 ms` 5L `draft_graph` including `1.369 ms` NVFP4 draft LM head) with lossless Sun et al. Block Verification + Leviathan `min(1, p/q)` speculative sampling executed directly on GPU (`cuda_dflash2_accept_block` with Philox-4x32-10 PRNG) overlapped with GPU-driven DFlash2 tap ingest (`46.46 ms/step` @ `B=4, T_v=4`, `-1.66 ms/step` vs host DtoH round-trip; `50k L1=0.0200`, `memcheck` 0 errors), plus opt-in native NVFP4 block-16 QSA KV (`--kv-format nvfp4`, `3.56x` KV memory reduction, up to `223.85 tok/s` @ `B=4 x 32K`) alongside lossless default `fp16` KV (`262K` `public87` `92.90%` Balanced, `37.69 tok/s`). See [docs/ARCHITECTURE.md#7-speculative-decoding-hybrid-mtp--multi-way-batched-dflash2](docs/ARCHITECTURE.md#7-speculative-decoding-hybrid-mtp--multi-way-batched-dflash2).
6. **Production OpenAI HTTP Server with 256-Token Radix Prefix Cache & Optional `O_DIRECT` SSD Tier**: `server_qwen4.py` delivers continuous chunked-prefill interleaving, GPU exact Top-64 sampling (`cuda_topk_batch_f32`), control-token-isolated `<think>` / `<tool_call>` SSE streaming, and a 256-token chunk-deduplicating Radix `PrefixCheckpointCache` (`prefix_radix.py`) backed by `32 MiB` pinned-host staging (`capture` `9.5–30.7 ms`, `restore` `17.2 ms`, `max_abs = 0.0`) and optional CRC32-verified `O_DIRECT` NVMe SSD offload (`--prefix-ssd-dir`, `--prefix-ssd-gb`, `mincore = 0`, `max_abs = 0.0` for both `fp16` and `nvfp4` KV). See [docs/ARCHITECTURE.md#8-execution-contracts-and-prefix-checkpoint-cache](docs/ARCHITECTURE.md#8-execution-contracts-and-prefix-checkpoint-cache).

## Quickstart

### 1. Prerequisites

- **Hardware**: NVIDIA DGX Spark (GB10, `sm_121a`, 128 GiB unified memory) with CUDA Toolkit (`nvcc` in `PATH`) and NVMe storage (`>= 45 GiB` free for packed weights; `>= 150 GiB` peak if keeping raw shards).
- **Software**: Python 3.12, NumPy, and stock upstream [TinyGrad](https://github.com/tinygrad/tinygrad) (`bbb064c` verified with unmodified HCQ). Optional: `urllib3` only if running `verify_bf16_ref_40l.py`.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
# Optional: only needed for verify_bf16_ref_40l.py
# pip install urllib3

export DEV=CUDA
export HCQ_RUNTIME_DEV=CPU:CLANG
export PATH=/usr/local/cuda/bin:$PATH
# Optional: override target SM architecture (defaults to sm_121a on GB10)
# export QWEN4_NVCC_ARCH=sm_121a
```

### 2. Optional Zero-Download Hardware Probe

Verify `sm_121a` NVFP4/MXFP8/`bf16x` compilation, Tensor Core execution, and HF HTTP Range accuracy before downloading any checkpoint shards:

```bash
python probe_gb10.py
```

### 3. Pack `Qwen/Qwen4-35B-A3B` (`105.84 GiB` BF16 -> `41.02 GiB` Packed)

`pack_qwen4.py` streams raw BF16 shards from Hugging Face, quantizes GPU weights (`21.347 GiB` across 23 shards: NVFP4 routed experts, MXFP8 dense projections, lossless `bf16x` LM head + HC projections, plus 1-layer Hybrid MTP), writes the NVMe PLE flat table (`ple_packed_mxfp8.bin`, `19.670 GiB`), and deletes raw shards on the fly unless `--keep-raw` is passed.

```bash
export QWEN4_MODEL_DIR=/path/to/qwen4-35b-a3b/packed
python pack_qwen4.py --out-dir "$QWEN4_MODEL_DIR" --raw-dir /path/to/qwen4-35b-a3b/raw
```

Quantization floor verified in `pack_report.json`: NVFP4 routed experts (`123/123`) `min cos = 0.995468`, MXFP8 dense (`328/328`) `min cos = 0.999611`, MXFP8 PLE `min cos = 0.999645`.

### 4. Optional: Download DFlash2 Drafter Weights

For block-diffusion speculative decoding (`180–187 tok/s`), download [`RadixArk/Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) (`config.json` + `model.safetensors`):

```bash
export QWEN4_DFLASH2_DIR=/path/to/qwen4-35b-a3b-dflash2
pip install huggingface_hub
hf download RadixArk/Qwen4-35B-A3B-Dflash2 --local-dir "$QWEN4_DFLASH2_DIR"
```

### 5. Offline & Synthetic Unit Tests and `sm_121a` 0-Spill Audit (No Checkpoint Required)

Runs quantization tests, the `sm_121a` PTXAS `0B/0B` spill audits, FP64 kernel parity, 4-layer synthetic end-to-end MTP / DFlash2 / multi-way batching / Radix+SSD PrefixCheckpointCache / NVFP4 KV / Device-Accept / HTTP server tests, and Qwen4 BPE golden tests:

```bash
python -m unittest -v \
  test_m0_qwen4.py \
  test_model_qwen4.py \
  test_mtp_qwen4.py \
  test_dflash2_qwen4.py \
  test_batch_multiway_qwen4.py \
  test_server_qwen4.py \
  test_hibana_ideas_qwen4.py

# Or run static hygiene + PTXAS spill audit standalone (no GPU required):
python test_hibana_ideas_qwen4.py --cpu-only
python scripts/eval_gb10.py --mode static
```

### 6. CLI Inference & Benchmarks (`run_qwen4.py`, Contract A)

```bash
# Pure B=1 decode (default contract: enable_mtp=False)
python run_qwen4.py --model-dir "$QWEN4_MODEL_DIR" --max-context 32768 --ple-cache-mb 2048 --bench

# Built-in 1-layer Hybrid MTP (K=2, compact grouped MoE, NVFP4 draft LM head)
python run_qwen4.py --model-dir "$QWEN4_MODEL_DIR" --max-context 32768 --ple-cache-mb 2048 --mtp --bench

# Pure-TinyGrad DFlash2 (block_size=8, adaptive T_v in {4, 8}, 0-ULP lossless; optional --kv-format nvfp4)
python run_qwen4.py --model-dir "$QWEN4_MODEL_DIR" --dflash2 "$QWEN4_DFLASH2_DIR" \
  --max-context 32768 --ple-cache-mb 2048 --bench

# Experimental 3.56x-smaller NVFP4 QSA KV cache (CLI opt-in)
python run_qwen4.py --model-dir "$QWEN4_MODEL_DIR" --dflash2 "$QWEN4_DFLASH2_DIR" \
  --kv-format nvfp4 --max-context 262144 --ple-cache-mb 2048 --bench

# 256K FP16 KV multi-way concurrency scaling (B=1, 2, 4, 8 x 256K = 2M total KV)
python run_qwen4.py --model-dir "$QWEN4_MODEL_DIR" --max-context 262144 --ple-cache-mb 2048 \
  --bench-batch 1,2,4,8 --max-tokens 128
```

### 7. OpenAI-Compatible HTTP Server (`server_qwen4.py` / `./serve.sh`, Contract B)

`server_qwen4.py` exposes `GET /health`, `GET /v1/models`, `POST /v1/chat/completions` (streaming SSE + non-streaming + `reasoning_content` + `tool_calls`), and `POST /v1/completions` (default port `8892`).

```bash
# Direct invocation with Multi-Way Batched DFlash2 (B=1 adaptive T_v, B=2/4 T_v=4)
python server_qwen4.py \
  --model "$QWEN4_MODEL_DIR" \
  --dflash2 "$QWEN4_DFLASH2_DIR" \
  --max-context 262144 --max-batch 4 --ple-cache-mb 2048

# Or via serve.sh daemon wrapper (supports KV_FORMAT=nvfp4, DEVICE_ACCEPT=1, PREFIX_SSD_DIR=...)
QWEN4_MODEL_DIR="$QWEN4_MODEL_DIR" QWEN4_DFLASH2_DIR="$QWEN4_DFLASH2_DIR" ./serve.sh start
# With O_DIRECT SSD Radix Prefix offload:
QWEN4_MODEL_DIR="$QWEN4_MODEL_DIR" QWEN4_DFLASH2_DIR="$QWEN4_DFLASH2_DIR" \
  PREFIX_SSD_DIR=./prefix_ssd PREFIX_SSD_GB=16 ./serve.sh start
./serve.sh status
./serve.sh stop

# Batched MTP K=2 server (omit QWEN4_DFLASH2_DIR)
QWEN4_MODEL_DIR="$QWEN4_MODEL_DIR" ./serve.sh start

# Pure B=1 server without speculative decoding or prefix checkpoints
QWEN4_MODEL_DIR="$QWEN4_MODEL_DIR" MTP=0 MAX_BATCH=1 MAX_CHECKPOINTS=0 ./serve.sh start
```

### 8. Real-Checkpoint Parity Gates (Full 40-Layer Model)

Run **Gate 3 (`verify_bf16_ref_40l.py`) first** — it streams full unquantized 40-layer BF16 weights from Hugging Face via HTTP Range (`13.807 GiB` streamed, no large files written) and writes the local ~11.7 MiB reference NPZ cache required by Gate 2b inside `test_parity_real_qwen4.py`:

```bash
# Step A: Gate 3 — Independent 40L streaming unquantized HF BF16 reference (creates local reference cache)
python verify_bf16_ref_40l.py --reuse-cache

# Step B: Gates 1, 2, and 2b — Single-layer HF BF16 parity, 40L 248K-vocab logits parity,
# Batched MTP / Compact B=2 / GPU Top-64 / PrefixCheckpointCache parity
python -m unittest -v test_parity_real_qwen4.py
```

## Repository Map

| File | LOC | Role |
|---|---:|---|
| [cuda_kernels_qwen4.py](cuda_kernels_qwen4.py) | 15,987 | `sm_121a` CUDA/PTX kernels: MXFP8/NVFP4 GEMM/GEMV, MoE, GDN, QSA (FP16 & NVFP4 KV), Top-K, DFlash2 + Device Accept |
| [model_qwen4.py](model_qwen4.py) | 5,864 | 40L `Qwen4TinygradModel`, weight loader, prefill/decode/MTP/DFlash2 runners, `PrefixCheckpointCache` |
| [ple_nvme.py](ple_nvme.py) | 2,974 | NVMe `O_DIRECT` + `io_uring` sorted batch reader + S3-FIFO hot cache (`mincore=0`) |
| [server_qwen4.py](server_qwen4.py) | 2,117 | OpenAI-compatible HTTP/SSE server, chunked prefill interleaving, Radix/SSD prefix cache, `--kv-format` |
| [cuda_runtime.py](cuda_runtime.py) | 1,815 | CUDA compilation (`sm_121a` / `QWEN4_NVCC_ARCH`), `cuGraphLaunch` capture/strip + device-accept runners |
| [bf16x_qwen4.py](bf16x_qwen4.py) | 1,724 | Lossless 12-bit `bf16x` packer + Blackwell BF16 Tensor Core GEMM & HC kernels |
| [prefix_radix.py](prefix_radix.py) | 1,265 | 256-token deduplicated Radix prefix cache + optional CRC32 `O_DIRECT` NVMe SSD tier |
| [dflash2_qwen4.py](dflash2_qwen4.py) | 828 | Pure-TinyGrad 5-layer DFlash2 block-diffusion drafter + GPU-driven ingest overlap |
| [encoding_qwen4.py](encoding_qwen4.py) | 815 | Qwen4 chat protocol encoder (`EncodeSegment` control-token isolation) & assistant response parser |
| [verify_bf16_ref_40l.py](verify_bf16_ref_40l.py) | 744 | Gate 3: independent 40L streaming unquantized HF BF16 reference forward pass |
| [pack_qwen4.py](pack_qwen4.py) | 515 | Streaming BF16 -> packed NVFP4 / MXFP8 / `bf16x` / NVMe PLE builder (`pack_report.json`) |
| [scripts/eval_gb10.py](scripts/eval_gb10.py) | 502 | Single-GPU static hygiene/PTXAS + fast/mid 40L evaluator |
| [quant_sm121.py](quant_sm121.py) | 350 | NVFP4 (`E2M1` + `E4M3` + FP32) and MXFP8 (`E4M3` + `UE8M0`) quantizers & FP64 dequantizers |
| [probe_gb10.py](probe_gb10.py) | 261 | Zero-large-download HF HTTP Range hardware & kernel sanity probe |
| [tokenizer_qwen4.py](tokenizer_qwen4.py) | 237 | Zero-dependency pure-Python Qwen4 `tiktoken.model` BPE tokenizer (`248,320` vocab) |
| [run_qwen4.py](run_qwen4.py) | 229 | CLI entry point (pure `B=1`, `--mtp`, `--dflash2`, `--kv-format`, `--bench`, `--bench-batch`) |
| [safetensors_io.py](safetensors_io.py) | 221 | Minimal zero-dependency safetensors reader & writer |
| [serve.sh](serve.sh) | 184 | Process-group-managed server launcher (`run` / `start` / `stop` / `status`) |
| [checkpoint.py](checkpoint.py) | 148 | Hugging Face checkpoint manifest & authenticated HTTP Range shard client |
| `test_*.py` (8 suites, incl. `test_hibana_ideas_qwen4.py`) | 6,932 | Unit tests, `sm_121a` 0-spill audits, `compute-sanitizer` checks, synthetic 4L & real 40L parity gates |
| [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) | — | Full model architecture, kernel suite map, `bf16x`, PLE `io_uring`, 2-phase GDN, DFlash2 & server internals |
| [docs/BENCHMARKS.md](docs/BENCHMARKS.md) | — | GB10 roofline profiles, prefill/MTP/DFlash2/256K/1M/batch benchmarks, parity gates, Needlefish eval |

## License & Attribution

- Engine source code: Apache-2.0 — see [LICENSE](LICENSE) and [NOTICE](NOTICE).
- Source model weights: [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B) (Apache-2.0).
- Speculative drafter weights: [`RadixArk/Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2).
- Runtime framework: stock upstream [TinyGrad](https://github.com/tinygrad/tinygrad) (`bbb064c`, MIT).
