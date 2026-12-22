# Qwen4-35B-A3B on NVIDIA DGX Spark (GB10) in Pure TinyGrad

English | [繁體中文](README.zh-TW.md) | [简体中文](README.zh-CN.md) | [日本語](README.ja.md)

![Qwen4-35B-A3B: zero spills, full bandwidth](assets/banner.png)

[![Single-Spark Qwen4 benchmark (v0.12.0): ab_bench.py 65.72 tok/s single-stream decode, 154.16 tok/s across four streams, 3.52 s ~9K cold TTFT; verified 40L Mixed L0..L13 MXFP8+NVFP4 highlights (-9.14 GiB vs full MXFP8): P4 231.6 tok/s (+16.7%), P1 169.2 tok/s (+28.4%), P5 8K 2,901 tok/s cold prefill, B=2 138.8 tok/s (+25.6%), Needlefish low-x3 83.06% recall / 0.00% FP / 91.53% Bal (+4.37 pp vs full MXFP8), 269/269 sm_121a 0B/0B spills, 1,578/1,578 SHA256 bit-exact, 40L Mixed 3/3 parity + Gate 3 PASS.](assets/hero.png)](docs/BENCHMARKS.md#8c-unmodified-tonyd2wildab_benchpy-512-tok-thinkingoff-dropped_cachestrue--published-single-spark-references)

Native `sm_121a` inference engine for [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B) on a single NVIDIA DGX Spark (GB10, 128 GiB unified LPDDR5X, 273 GB/s theoretical peak), built directly on stock upstream TinyGrad (`tinygrad/tinygrad@bbb064c`, unmodified HCQ runtime), NumPy, and the Python 3.12 standard library. Zero PyTorch, zero `transformers`, zero `tiktoken`, zero `safetensors`, zero vLLM, and zero SGLang — with **269/269** audited `sm_121a` CUDA/PTX kernels at **`0B/0B` PTXAS register spills** (`v0.12.0`: post-edit `test_mxfp8_moe_qwen4` **7/7**, `test_packed_reader_qwen4` **2/2**, `test_server_qwen4` **14/14**, `eval_gb10.py --mode static` **25/25**, plus Mixed `L0..L13` 40L `test_parity_real_qwen4` **3/3** & Gate 3 `verify_bf16_ref_40l.py` PASS; `v0.11.1`: `test_dflash2_qwen4` **19/19**, `test_context_copy_dflash2_qwen4` **5/5**, 40L MXFP8 **3/3**; baseline `99/99` across 14 offline suites on `3bf4dac`, **3/3** 40L NVFP4 at `v0.10.1`, and `compute-sanitizer` 0 errors / 0 hazards), and up to **89.2% of GB10 theoretical DRAM bandwidth (`243.6 / 273 GB/s`)** inside captured CUDA Graphs.

## Headline Benchmarks (Full 40-Layer Model on Single GB10)

All measurements run on a single NVIDIA DGX Spark (`sm_121a`, practical DRAM ceiling ~235–244 GB/s) with lossless FP16 QSA KV cache, full 248,320-token vocabulary, and zero Linux OS page-cache leakage (`PLE mincore_pages = 0`).

| Workload / Mode | Context (FP16 KV) | Throughput | Notes & Verification |
|---|---:|---:|---|
| **Pure `B=1` Decode** (Stage 2C exact-FP32) | 4K / long-seq | **52.7–54.3 tok/s** | `52.7–53.2 tok/s` (4K), `53.7–54.3 tok/s` (long-seq diag); `256K` FP16 KV: **`51.4 tok/s`** |
| **Built-in 1L Hybrid MTP (`K=2`)** | 32K / 256K | **68–96 tok/s** | 5-prompt CLI avg **`83.8 tok/s`**; `256K` `PY_code`: **`95.6 tok/s`** (`acc=1.75/2`) |
| **Batched MTP (`K=2`) HTTP Server** | 256K | **134.3 / 144.6 tok/s** | `B=1`: `74.7 tok/s`, `B=2`: **`134.3 tok/s`**, `B=4`: **`144.6 tok/s`** (`avg_acc=1.28`) |
| **Pure-TinyGrad DFlash2 (`B=1`, `adaptive T_v`)** | 4K / 32K | **up to 187.3 tok/s** | 4K CLI: `PY_code` **`187.3 tok/s`** (`AL=6.33`), `EN_math` `110.1`, `ZHTW_dgx` `67.9`; 0-ULP `B=1 == T_v=4 == T_v=8` |
| **Batched DFlash2 HTTP Server (`--dflash2`, `--dflash2-tree`)** | 32K at `B=4` (`fp16` / opt-in `nvfp4`) | **180.3 / 217.4 / 223.9 tok/s** | `v0.5.0` Hybrid Tree+Block (`DFLASH2_TREE=1`): `B=1` greedy `79.04–141.01`, `T=0.9` `90.10` prose / `89.24` code; `B=4` `214.07` greedy / `215.78` `T=0.9` (`tree4`/`tree8`); linear `v6 device_accept` `217.40` (`fp16`) / `223.85` (`nvfp4`, `3.56x` KV savings) |
| **`v0.7.0` DFlash2 Tree (`B=1..4`, Native `B=3`)** | 40L Real (`4K` `fp16` KV) | **102.8 / 233.9 / 287.0 tok/s** | Lossless A/B on `UNCENSORED-NVFP4` (`PLE mincore=0`, `spec_prefetched=27,648`): `1x4` **`102.8`** (`+3.7%`), `2x4` **`167.4`**, native `3x4` **`233.9`** (`41.15 ms`, `78.0`/stream), `4x4` **`287.0`** (`+7.7%`, `45.74 ms`), `4x8` **`251.6 tok/s`** (`+7.7%`, `61.61 ms`); Target Verify **`-4.1%` to `-20.8%`** |
| **`v0.8.0` Lossless DFlash2 Tree + TC Attn** | 40L Real (`4K` `fp16` KV) | **104.85 / 228.59 / 245.01 tok/s** | Lossless A/B on `Cyber-Frost-35B` vs `v0.7.0` (`PLE mincore=0`, `0-ULP` `B=1`): `1x4` **`104.85`** (**`+8.2%`**, `29.09 ms`), `2x4` **`161.94`** (`+2.9%`), `4x4` **`228.59`** (`+2.1%`), `4x8` **`245.01 tok/s`** (**`+3.4%`**); Drafter 5L Attn **`3.1x–5.4x`** (`0.082–0.115 ms`), cold 40L `80-HC M=32` **`+25.3%`** (`-1.083 ms`) |
| **`v0.9.0` `--ple-resident`, Conv1D Ring & `--gguf`** | 40L Real (`2K` `fp16` KV) | **55.33 / 475.98 / 383.75 tok/s** | Opt-in `--ple-resident` vs NVMe default (`PLE mincore=0`): `decode_b1` `54.11 -> 55.33` (`+2.3%`), `blk_1x8` `133.89 -> 136.31` (`+1.8%`), `blk_4x8` `465.48 -> 475.98` (`+2.3%`); `tree_4x4`/`4x8` remain faster on NVMe default (`383.75` / `366.52 tok/s`). Ring `conv1d` (`0-ULP` `pos=33` ckpt) + `--gguf` oracle `cos 0.9974–0.9986` (`166777c` & `bbb064c`) |
| **`v0.10.0` MXFP8 MoE, Context Copy & Thinking Budget** | 40L Live `:8892` (`PLE mincore=0`) | **189.62 / 106.58 / 7.73 ms/L** | Native `--expert-fmt mxfp8` MoE + `S=4` striped prefill (`7.9362 -> 7.7310 ms/L`, `+2.59%` `0-ULP`; `7.3K` TTFT `-47.3 ms`), lossless Context Copy DFlash2 (`189.62`/`189.21 tok/s` verbatim code copy at `temp=0/1`, `81.0%` accept; `102.08 -> 106.58 tok/s` greedy code edit), thinking token cap across all paths |
| **`v0.10.1` 40L MXFP8/NVFP4 Parity, `split_k=24` & 4K–195K Stress** | 40L MXFP8 & NVFP4 (`PLE mincore=0`) | **`cos 1.000000` / `0.9927` vs BF16** | Unified `BT<=12` QSA `split_k=24` (`B=1/2/3/4` Batched MTP `0-ULP` `iso_cos=1.000000` & `vs_B1=1.000000` on both formats; `ctx=1024` `1.647 -> 1.343 ms`), `checkpoint.py` HTTP Range retries, Gate 1/2/2b/3 PASS on MXFP8 (`B=1 cos 0.9927, KL 0.0134, top10 10/10`) & NVFP4 (`0.9898, KL 0.0300`), and `0/14` loops / `100%` recall (`low` & `high`) on `:8892` `4K–195K` stress |
| **`v0.11.0` V2 MXFP8 MoE Prefill/Verify & NVMe `--ple-dir`** | 40L Live `:8892` (`PLE mincore=0`) | **`2,637.1` PF / `199.3` `B=1` / `113.0` `B=2`** | Register-weight `K_STEP=128, TILE_M=128, S=8` MXFP8 prefill MoE (`M=1024` `7.003 -> 4.066 ms/L` skewed / `4.547 ms/L` 256E `0-ULP`) & 64-lane `R=2` verify `compact_gu_silu` (`+7.7%` `M=16` / `+16.8%` `M=32`); live `:8892` 8K prefill **`+36.3%`** (`4.63 -> 3.39 s`), decode `+1.4%–4.2%`, `B=2` **`+5.5%–6.1%`** (`EXACT` greedy parity, NVMe `--ple-dir` + 32 GB SSD) |
| **`v0.11.1` Lossless Dynamic Tree, `t128` Guard & 40L MXFP8** | 40L Offline & `:8892` (`PLE mincore=0`) | **`2,664.7` PF / `76.60` `T=1` / `198.5` CC** | Removed dynamic-tree `is_chain` Block-Verify shortcut (`df2_accept_tree_*` smem -> `928B` `0B/0B` spills, TVD `0.0309 -> 0.0033` / `0.0344 -> 0.0028`; fixed-chain `accept_block` untouched), guarded non-Qwen4 `t128+s4` dispatch, removed `14` dead lines, wired `QWEN4_PLE_DIR`; `:8892` `P2 T=1.0` **`+9.88%`** (`acc 1.37->1.78`), `P5 8K PF` **`+37.7%`** vs Arm A, `P1/P3/P4/P6/8.6K` **EXACT**; 40L MXFP8 **`3/3` PASS**; Needlefish `low-x1` **`0.00%` FP / `54.15 tok/s`** + `c=1/c=4` variance audit |
| **`v0.12.0` Mixed `L0..L13` MXFP8+NVFP4 MoE** (`-9.14 GiB`) | 40L Mixed & `:8892` (`PLE mincore=0`) | **`2,901.2` PF / `231.6` `P4` / `169.2` `P1` / `138.8` `B=2`** | Per-layer `L0..L13` MXFP8 + `L14..L39` NVFP4 (`expert_fmt="mixed(14mxfp8/26nvfp4)"`, `26.269 GiB` GPU, `--expert-fmt mixed` / `--mix-from-*`): `P5 8K PF` **`+8.88%`**, `P1` **`+28.37%`**, `P3` **`+15.52%`**, `P4` **`+16.69%`**, `P6 B=2` **`+25.57%`**, `P7 B=2` **`+22.71%`** (`MemAvail 58.93->57.69 GiB`); 14-turn `4K–195K` `low` **`0/14` loops**, `100%` recall, **`70.31 tok/s`** (`+22.9%` vs full MXFP8); Gate 3 (`cos 0.9920 / KL 0.0220`) & 40L parity **`3/3` PASS**; Needlefish `low-x3` **`83.06%` / `0.00%` FP** |
| **Prefill (`chunk=1024`, `S=8` Striped MoE BF16-TC)** | 32K / 64K | **3,398.6 / 3,199.1 tok/s** (`1K / 9K`) | `v0.5.1` `S=8` column-striped MoE (`v0.4.0` QSA TQ4 + `t128`/`O128` base): `real_1k` **`301.30 ms`** (`3,398.6 tok/s`), `syn_1k` **`286.97 ms`** (`3,568.3 tok/s`), `real_9k` **`2,860.22 ms`** (`3,199.1 tok/s`, wall `2,861.56 ms`), `syn_9k` **`2,719.82 ms`** (`3,364.2 tok/s`), bit-exact `cos=1.0, max_abs=0.0` |
| **Shared-Prefix Split Checkpointing (`align=64`)** | HTTP E2E (`max_checkpoints=48`) | **344.18 ms TTFT (`3.45x`)** | `v0.5.1` (`3,072 + 768` tok, DFlash2 tree, `PLE mincore=0`): warm split-hit **`344.18 ms`** vs `1,186.65 ms` cold (`-842.47 ms`, `10.39 ms` capture / `7.74 ms` restore, `32/32` exact parity) |
| **Native Vision (`Qwen4VisionModel`, 27L ViT)** | `--vision` (`851.8 MiB` BF16) | **88.4–101.7 tok/s** decode | 3D interleaved MRoPE (`ROPE_SLOT_STRIDE`), zero-dep JPEG/PNG/WebP/BMP/PPM, concurrent image+text slots, `6/6` E2E & `10/10` unit PASS (`PLE mincore=0`) |
| **Multi-Way `B=1..8 x 256K` Decode** | 256K/slot (2M total) | **51.3 -> 192.1 tok/s** | `B=1: 51.3`, `B=2: 87.9`, `B=4: 131.8`, `B=8: 192.1 tok/s` (`16.24 GiB` MemAvail) |
| **Full `256K` & Native `1M` Context** | 262K / 1,048,576 | **1,951.5 / 2,831.5 tok/s** prefill | `256K` (`45.1 tok/s` decode) and `1M` (`369.96s`, `1.73x`; `pos=1M` `42.99` pure / `79.07 tok/s` DFlash2 Tree, `1%..97%` hard multi-needle NIAH PASS) |
| **Peak Inside-Graph Kernel Bandwidth** | 40L CUDA Graph | **243.6 GB/s (89.2% peak)** | GDN `out_proj` `243.6`, `bf16x` LM head `230.3`, GDN `in_proj` `214.2`, MoE `compact_gu` `212.3 GB/s` |
| **Kernel & Sanitizer Audit** | `sm_121a` | **0B/0B spills (`269/269` `sm_121a`)** | `269/269` `test_m0_qwen4.py` kernels at `0B/0B` spills; `v0.12.0` post-edit `test_mxfp8_moe_qwen4` **7/7**, `test_packed_reader_qwen4` **2/2**, `test_server_qwen4` **14/14**, `eval_gb10.py --mode static` **25/25**, Mixed `L0..L13` 40L `test_parity_real_qwen4` **3/3** & Gate 3 `verify_bf16_ref_40l.py` PASS (`0` skipped), plus `1,578/1,578` standalone SHA-256 parity; `v0.11.1` `test_dflash2_qwen4` **19/19**, `test_context_copy_dflash2_qwen4` **5/5**, MXFP8 40L **3/3**; baseline `99/99` 14-suite `3bf4dac` & NVFP4 **3/3** `v0.10.1` |
| **Needlefish `public87` (`high-x3`, 261 draws)** | 256K (`B=4` MTP `K=2`) | **92.86% Balanced / 0.00% FP** | Recall `86.89%` (`T1 95.24% / T2 88.89% / T3 79.63%`), `121.6s` mean, `2h14m55s`, `1,385/1,385` reqs |
| **Needlefish `public87` (`high-x3`, 261 draws)** | 256K (`B=4` DFlash2 v5) | **92.90% Balanced / 0.00% FP** | Recall `85.79%` (`T1 90.48% / T2 88.89% / T3 77.78%`), `100.3s` mean / `73.7s` median, **`1h49m26s`** (`-25m29s` vs MTP), `1,803/1,803` reqs (`37.69 tok/s`, `avg_acc=1.770`, `81.3%` prefix hit) |
| **Needlefish `public87` (`low-x3`, 261 draws)** | 256K (`B=2` Mixed `L0..L13` DFlash2 Tree) | **91.53% Balanced / 0.00% FP** | Recall **`83.06%`** (`152/183`, CI `77.0–87.8%`; **`+4.37 pp`** vs pooled full MXFP8 `low` `78.69%`), `T1 90.48% / T2 87.04% / T3 72.22%`, `verdictMatch = 91.19%`, `101.6s` mean / `82.8s` med, **`61.37 tok/s`** weighted decode, `76.24%` prefix hit, `PLE mincore=0` |
| **AIME 2024 / 2025 (`30/30`, `B=4` DFlash2)** | 256K (`fp16` KV) | **28/30 (93.33%) / 265.66 tok/s** | `AIME 2025` (`bf16+bf16x`, `temp=1.0`): `28/30` (`93.33%`, `225.65 tok/s`); `v0.2.0` (`MXFP8+nvfp4`, `high`): `AIME 2024` **`28/30`** (`246.59` `u0.6` / `245.72 tok/s` `think=0.9/out=0.6`), `AIME 2025` (`0.9/0.6`) `27/30` (`265.66 tok/s`), `0` wrong finished |
| **MATH-500 (`100` stratified, `B=4` `bf16+bf16x`)** | 256K (`fp16` KV) | **92% strict (99% equiv) / 220.93 tok/s** | `0` wrong finished (`1` truncation @ `16K`), `103,758` comp toks, `avg_acc=3.081`, `PLE mincore=0` |
| **Public `sparkDash` / `ab_bench` / `sxuff` Suites** | 64K–256K (`fp16` KV) | **196.2 / 154.2 / 98.6 tok/s** | `v0.2.0` (`MXFP8+nvfp4`): `ab_bench` **`65.72 / 154.16 tok/s`**, `9K` cold TTFT **`3.52 s`** (`-32.4%` vs `v0.1.0` `5.21 s`); `sxuff` **`98.62 tok/s`** (`+6.9%`, bit-identical `sha256`, `5/5` QA); see [docs/BENCHMARKS.md#8-public-third-party-benchmarks--standard-math-accuracy](docs/BENCHMARKS.md#8-public-third-party-benchmarks--standard-math-accuracy) |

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
7. **`v0.2.0` Native Vision (27L ViT + 3D MRoPE), `1.5x` Prefill Pipeline & Split Thinking Temperature**: Adds `vision_qwen4.py` (zero-dependency JPEG/PNG/WebP/BMP/PPM decoding, Catmull-Rom bicubic preprocessing, 27-layer `Qwen4VisionModel` via `q4_vit_qkv_rope` / `q4_vit_flash_attn`, per-slot 3D interleaved MRoPE, multimodal prefix-cache isolation), SM121 BF16-TC prefill kernels + async pinned-ring DFlash2/MTP prefill overlap lifting prefill by **`1.52x–1.59x`** (`9K` cold HTTP TTFT `5.21 s -> 3.52 s`), and split thinking/output temperature (`DEFAULT_THINKING_TEMPERATURE=0.9` with `DEFAULT_TEMPERATURE=0.6` in `serve.sh`, plus per-request `"thinking_temperature"`, preserving greedy `temperature=0` and `top_k=1`).
8. **`v0.3.0` Opt-in DFlash2 Tree Verify (`--dflash2-tree`) & `v0.4.0` Lossless `1.26x` 9K Prefill**: `v0.3.0` adds opt-in lossless probability-guided `T_v=8` tree verification (`--dflash2-tree`: `+19.8%` `B=1` prose greedy, `+9.4%` `B=4` vs linear `T_v=8`). `v0.4.0` speeds up deterministic large-`M` prefill with 4-query shared-union QSA (`q4_qsa_fp_gqa_tc_tq4` with in-smem bitonic sort + exact `sum8` reduction, `4.30x–6.72x` isolated), fast 256E MoE sort + BF16-activation `t128` GU & zero-atomic `O128` down (`1.31x` MoE prefill), and `M>512` Hyper-Connections (`bf16x_hc_di_pf` `NT=2`, `bf16x_hc_up_64x128`), achieving `+14.8%` `1K` (`311.18 ms`) and `+25.9%` `9K` (`2,934.82 ms`, `3,117.7 tok/s`) speedup with `0B/0B` spills across `175/175` kernels and exact `chunk=256/1024` parity. See [docs/BENCHMARKS.md#d-v040-lossless-1k9k-prefill-optimization-115x126x-over-v030-deterministic-sm_121a](docs/BENCHMARKS.md#d-v040-lossless-1k9k-prefill-optimization-115x126x-over-v030-deterministic-sm_121a).
9. **`v0.5.0` Lossless Hybrid Tree+Block DFlash2 Verification (`--dflash2-tree`, `DFLASH2_TREE=1`)**: Upgrades tree speculative decoding to adaptive `T_v in {4, 8}` (`tree4` & `tree8`), without-replacement Gumbel-Top-K stochastic tree expansion with Gumbel-blind parent scoring, GPU-resident `cuda_dflash2_accept_tree` Hybrid Tree+Block Verification (sequential residual verification at branching nodes + Sun et al. Joint Block Verification on unbranched subtrees) overlapped with GPU-driven `tree_commit_dev` + `run_ingest_taps_batch_dev`, and C-accelerated `q4_ple_batch_tree_row_ids` + `col0_buf` overlap. Delivers `B=1` greedy `79.04 / 81.60 / 141.01 / 140.79 tok/s` (`+2.0%` to `+19.8%` vs `linear_adaptive`), reverses `v0.3.0`'s `T=0.9` regression (`-6.3%` to `-11.8%`) into **`+9.3%` to `+17.8%`** (`pp0` `tree_adaptive`: `90.10` prose / `89.24` code) and **`+3.1%` to `+12.5%`** (`pp15` `tree_adaptive`: `80.38` / `80.85`), and reaches `214.07 tok/s` (`B=4` greedy `tree4`, `+5.9%`, `48.18 ms/step`) and `215.78 tok/s` (`B=4` `T=0.9` `tree8`) with `186/186` kernels at `0B/0B` spills, 50k Monte Carlo unbiasedness (`L1 < 0.025`), exact `>2048` sparse QSA parity, and `PLE mincore_pages=0`. See [docs/BENCHMARKS.md#e-v050-lossless-hybrid-treeblock-dflash2-verification-adaptive-t_v-in-4-8](docs/BENCHMARKS.md#e-v050-lossless-hybrid-treeblock-dflash2-verification-adaptive-t_v-in-4-8).
10. **`v0.5.1` Shared-Prefix Split Checkpointing & `S=8` Striped MoE and `v0.6.0` Lossless `0-ULP` `B=1` Native `1M` QSA Acceleration**: `v0.5.1` adds 64-token aligned shared-prefix split checkpoint capture/restore (`1,186.65 -> 344.18 ms` streaming HTTP TTFT, `3.45x`) and L2-resident `S=8` column-striped MoE prefill (`9K` `2,860.22 ms`, `3,199.1 tok/s`). `v0.6.0` targets `B=1` native `1M` context with 256-thread shared-K 8-shfl `bfly` + parallel radix top-k (`T<=8` decode/verify `10L` `2.82x–3.42x`) and 2-pass pilot-threshold FP16-TC filtering + deterministic exact fallback (`1M T=1024` `10L` `466.4 -> 66.03 ms`, **`7.06x`**, `0%` real-text fallback), accelerating 40L `1M fp16` cold prefill from `1,638.9` (`639.7s`) to **`2,831.5 tok/s`** (**`369.96s`**, **`1.73x`**) and `pos=1M` decode to **`42.99 tok/s`** pure (`23.22 ms`) / **`79.07 tok/s`** DFlash2 Tree, passing non-repeating 61-file `1M` hard multi-needle & `>50%` NIAH tests (`1%..97%` incl. 4-version revision chain) with `208/208` kernels at `0B/0B` spills, `41/41` unittests PASS, and `compute-sanitizer` `0` errors / `0` hazards (fixing a pre-existing `_QSA_IDX_SCORE_TREE_EXTRA_TMPL` RoPE shared-memory WAR race). See [docs/BENCHMARKS.md#g-v060-native-1m-single-stream-b1-qsa-indexer--top-k-acceleration-lossless-0-ulp](docs/BENCHMARKS.md#g-v060-native-1m-single-stream-b1-qsa-indexer--top-k-acceleration-lossless-0-ulp).
11. **`v0.7.0` Lossless DFlash2 Tree & Small-`M` Verify Acceleration (`B=1..4`, Native `B=3`) and Serving Hardening**: Accelerates 40L DFlash2 Tree end-to-end (`1x4` `102.8`, native `3x4` **`233.9`**, `4x4` **`287.0`**, `4x8` **`251.6 tok/s`**; Target Verify **`-4.1%` to `-20.8%`**, `PLE mincore_pages=0`, `spec_prefetched_total=27,648`) via `M=3` NVFP4 `shx` draft head, native `B=3` (`3x4, M=12`) graph support + `prefer_bf16tc=use_ro_gdn`, 128-thread TC Split-K Union QSA, Dual-BF16 pipelined `cuda_bf16_router_tc` + 0-ULP fused router/sort, `bf16x_hc_down_inj` K-split (`17 <= M <= 32`) + `_MXFP8_GEMM_SMALLM_BF16TC_SHX_TMPL` (`M <= 32`), GDN tree SMEM staging, and tree-aware speculative PLE prefetch (`q4_ple_spec_build_rids_tree`). Also hardens correctness and reliability: flushing pre-`<think>` text under `stop` + `finish()`; enforcing `min_p <= 1.0` across all 6 CPU/C/CUDA paths; windowed/lazy per-slot mRoPE updates (`512`/`2048`/dirty HWM); `6.0 GiB` default checkpoint cap + `capture_limit_bytes` SSD accounting; post-decode `_slot_last_hyper_x` invalidation; multimodal checkpoint `rope_delta`/tail mRoPE persistence; `generate_batch_greedy`/`generate_mtp` capacity edge fixes; PLE timeout isolation, mid-block thinking-temperature switching, and fatal worker exit (`226/226` `sm_121a` `0B/0B` spills, `68/68` unit tests PASS). See [docs/BENCHMARKS.md#h-v070-lossless-dflash2-tree--small-m-verify-acceleration-native-b3-qsa-tc-union-fused-router-speculative-ple](docs/BENCHMARKS.md#h-v070-lossless-dflash2-tree--small-m-verify-acceleration-native-b3-qsa-tc-union-fused-router-speculative-ple).
12. **`v0.8.0` Lossless DFlash2 Drafter TC Attention, Zero-Sync GPU Chaining & Small-`M` HC81 Acceleration**: Speeds up causal `T_v=4` drafting via `blk_eff = d_eff + 1` truncation (`dflash2_qwen4.py`) paired with Shared-KV BF16 Tensor Core DFlash2 Attention (`_DFLASH2_ATTN_TC_PART_TMPL`, **`3.1x–5.4x`** 5L speedup, `0.082–0.115 ms`), zero-sync single-stream GPU `draft_graph -> vpre` chaining (`chain_vpre_dst`, `_ev_draft_done`, `vpre_already_launched`, plus `sync_commit` prefetch cleanup), `17 <= M <= 32` BF16 `xn` across `bf16x_hc_down_inj_ks` and `bf16x_hc_up_mix` (`w=8, tc=8` for `KT == 8`, **`+25.3%`** / `-1.083 ms` on cold 40L `80-HC M=32`) while preserving `M <= 16` FP32 `xn` and `M <= 8` `0-ULP` FP32 verify parity, prefill fused `cuda_router_topk_xbf16` (`0-ULP`), and recalibrated Tree `{4, 8}` adaptive `T_v` thresholds (`1x4` **`+8.2%`** `96.92 -> 104.85 tok/s`, `2x4` `+2.9%`, `4x4` `+2.1%`, `4x8` **`+3.4%`** `237.06 -> 245.01 tok/s`; `239/239` `sm_121a` `0B/0B` spills, **47/47** core / **70/70** unit tests PASS). See [docs/BENCHMARKS.md#i-v080-lossless-dflash2-drafter-tc-attention-zero-sync-gpu-chaining--small-m-hc81-acceleration](docs/BENCHMARKS.md#i-v080-lossless-dflash2-drafter-tc-attention-zero-sync-gpu-chaining--small-m-hc81-acceleration).
13. **`v0.9.0` Opt-In GPU-Resident PLE (`--ple-resident`), Ring-Buffer Conv1D State & Streaming GGUF Converter (`pack_qwen4.py --gguf`)**: Adds opt-in GPU-resident PLE (`--ple-resident` / `PLE_RESIDENT=1`, `O_DIRECT` chunked load preserving `ple_mincore_pages=0`, `cuda_ple_resident_gather`, zero-sync chaining, and shared resident paths across greedy CLI 1-tok/multi-tok and DFlash2 block/tree entry points, lifting `decode_b1` to `55.33` `+2.3%`, `blk_1x8` to `136.31` `+1.8%`, `blk_4x8` to `475.98 tok/s` `+2.3%`, while keeping NVMe `O_DIRECT` + `io_uring` default where `tree_4x4`/`4x8` lead at `383.75`/`366.52 tok/s`), `R=16` (GDN `D=1`) / `R=32` (PLE `D=3`) ring-buffer `conv1d` kernels across all decode/verify/prefill/`tree_commit` paths with `0-ULP` canonical `(s_len, C)` `PrefixCheckpoint` compatibility at `pos=33`, and direct streaming `pack_qwen4.py --gguf` conversion (`--ple-fmt`, `--tokenizer-dir`, PR `#19722`/`#19530`, `_untile_gdn_v_heads` GDN V-head untiling, atomic `.staging` swap + rollback, NextN/MTP export, `qwen4exp.attention.recurrent_layers` slicing, and `test_gguf_oracle_qwen4.py` `5/5` PASS on both `166777c` and pinned `bbb064c`; `256/256` `sm_121a` `0B/0B` spills, `82/82` unit tests across 11 suites PASS). See [docs/BENCHMARKS.md#j-v090-opt-in-gpu-resident-ple-ring-buffer-conv1d-state--direct-gguf-compatibility](docs/BENCHMARKS.md#j-v090-opt-in-gpu-resident-ple-ring-buffer-conv1d-state--direct-gguf-compatibility).
14. **`v0.10.0` Native `sm_121a` MXFP8 Routed MoE, Lossless Context Copy DFlash2 & Thinking Token Budget**: Adds native `sm_121a` MXFP8 routed MoE (`--expert-fmt mxfp8`, `MXFP8ExpertStack`, `cuda_mxfp8_moe_grouped_tc_gu_q` fused gate+up+SiLU+UE8M0/E4M3 quant and `cuda_mxfp8_moe_grouped_tc_down_wsum_striped` `S=4` in prefill CUDA Graphs: `7.9362 -> 7.7310 ms/L`, `+2.59%`, `0-ULP`, `-47.3 ms` `7.3K` live TTFT), lossless Context Copy speculation in DFlash2 Tree (`ContextCopyIndex`, Mode A 8-token linear bypass + Mode B 4+4 Hybrid Tree grafting with `has_q=2` GPU isolation, host fallback parity, `/health` counters, and `--no-context-copy` / `CONTEXT_COPY=0`, delivering `189.62` / `189.21 tok/s` verbatim code copy at `temp=0/1` with `81.0%` accept and `102.08 -> 106.58 tok/s` greedy code edit), thinking token budget capping (`--default-max-thinking-tokens`, `DEFAULT_MAX_THINKING_TOKENS`, per-request `"max_thinking_tokens"` across all decode/speculative paths), resident PLE batch MTP, and an atomic GGUF publish lock (`266/266` `sm_121a` `0B/0B` spills, **52/52** core / **94/94** across 14 suites PASS, `0` skipped). See [docs/BENCHMARKS.md#k-v0100-native-sm_121a-mxfp8-routed-moe-prefill-striped-quantdown-lossless-context-copy-dflash2--thinking-token-budget](docs/BENCHMARKS.md#k-v0100-native-sm_121a-mxfp8-routed-moe-prefill-striped-quantdown-lossless-context-copy-dflash2--thinking-token-budget).
15. **`v0.10.1` Unified `BT<=12` QSA `split_k=24`, Checkpoint HTTP Retries, Full MXFP8/NVFP4 40L Parity & `4K–195K` Stress Verification**: Unifies `cuda_qsa_flash_attn` & `cuda_qsa_flash_attn_tree` `split_k = 24 if BT <= 12 else 4` (with `get_kernel_sources()` `bmtp_qsa_fd_s1_bm_t3` / `qsa_fd_s1_nvfp4_bm_t4` synced to `SPLIT_K=24`), fixing `B=4, T=3` Batched MTP dense-QSA online-softmax reduction drift so both 40L MXFP8 and NVFP4 reach `iso_cos >= 1.000000` and `vs_B1_GEMV min_cos = 1.000000` (with isolated `ctx=1024` QSA `1.647 -> 1.343 ms` and `memcheck` `0` errors); adds bounded exponential-backoff HTTP Range retries (`5` attempts on transient errors/short reads, fail-fast on non-transient `4xx`) in `checkpoint.py`; scopes mutual top-2 near-tie swaps strictly to MXFP8 W8A8 prefill vs W8A32 decode in `test_parity_real_qwen4.py`; and passes live `:8892` `4K–195K` overthinking/loop stress re-testing at `0/14` loops and `100.0%` recall for both `low` (`0/14` forced caps) and `high` (`5/14` forced caps), with **53/53** core, **96/96** across 14 offline/synthetic suites, and **3/3** MXFP8 + **3/3** NVFP4 real 40L parity PASS (`0` skipped). See [docs/BENCHMARKS.md#l-v0101-unified-qsa-split_k24-checkpoint-http-retries--full-mxfp8nvfp4-40l-parity](docs/BENCHMARKS.md#l-v0101-unified-qsa-split_k24-checkpoint-http-retries--full-mxfp8nvfp4-40l-parity).
16. **`v0.11.0` V2 Register-Weight MXFP8 MoE Prefill/Verify, Hardened Context Copy & Local NVMe `--ple-dir`**: Upgrades MXFP8 prefill MoE to register-weight `K_STEP=128, TILE_M=128` (`_MXFP8_MOE_GROUPED_TC_GU_Q_V2_TMPL` & `_MXFP8_MOE_GROUPED_TC_DOWN_V2_TMPL`, `stripes=8`, `126–128` regs, `0B/0B` spills, `M=1024` `7.003 -> 4.066 ms` skewed / `4.547 ms` 256E `0-ULP`) and switches verify `compact_gu_silu` (`1024 < I <= 2048`) to 64-lane `ITERS=1` `R=2` `TB=2/1` (`179` regs, `10,240B` smem, `0B/0B` spills, `0-ULP` parity `M=1..32`, `+7.7%` `M=16` / `+16.8%` `M=32` skewed); hardens `ContextCopyIndex` to 6-gram / `max_bucket=16` / `min_match=10` / all-slot `B>=2` gating (dropping dead Mode B hybrid grafting); and adds `--max-reasoning-effort`, `--prefill-decode-steps`, SIGTERM pool fixes, and `--ple-dir` (`PLE_DIR`) for local NVMe PLE offload (`ple_mincore_pages=0`), lifting live `:8892` 8K prefill `+36.3%` (`2,637.1 tok/s`) and decode/B=2 `+1.4%–6.1%` across **269/269** `sm_121a` `0B/0B` spill kernels (`test_mxfp8_moe_qwen4` `5/5`, `test_server_qwen4` `14/14`, `eval_gb10.py --mode static` PASS). See [docs/BENCHMARKS.md#m-v0110-v2-register-weight-mxfp8-moe-prefillverify-hardened-context-copy--nvme-ple](docs/BENCHMARKS.md#m-v0110-v2-register-weight-mxfp8-moe-prefillverify-hardened-context-copy--nvme-ple).
17. **`v0.11.1` Lossless Dynamic DFlash2 Tree, Non-Qwen4 `t128` Guard & Full 40L Offline MXFP8 Parity**: Removes the dynamic-tree `is_chain` / `len(ch_list) == 1` Block-Verification shortcut from `_DFLASH2_ACCEPT_TREE_TMPL` (`smem -> 928B`, `0B/0B` spills) and `_verify_dflash2_tree_step` (eliminating `~3%` TVD sampling bias on dynamically expanded trees while keeping fixed-chain `cuda_dflash2_accept_block` intact; TVD `0.0309 -> 0.0033` / `0.0344 -> 0.0028`), adds `(tile_m <= 64 or (D // 4) % 128 == 0)` unstriped V2 fallback in `_moe_forward_mxfp8`, deletes `14` duplicate dead lines from `_NVFP4_SEP_DOT_HW`, and wires `QWEN4_PLE_DIR` into `test_parity_real_qwen4.py`. Verified on `v0.11.1` across **269/269** `0B/0B` spill kernels, `eval_gb10.py --mode static`, `test_dflash2_qwen4` (`19/19`), `test_context_copy_dflash2_qwen4` (`5/5`), `test_mxfp8_moe_qwen4` (`6/6`), **3/3** full 40L offline real MXFP8 parity (`393.0s`, `PLE mincore_pages=0`), live `:8892` `P2 (T=1.0)` `76.60 tok/s` (`+9.88%`) / `P5 8K PF` `2,664.7 tok/s` / `EXACT` greedy parity, and Needlefish `public87` `low-x1` (`0.00%` FP, `54.15 tok/s` weighted decode + `c=1/c=4` variance audit). See [docs/BENCHMARKS.md#n-v0111-lossless-dynamic-dflash2-tree-non-qwen4-mxfp8-guard--full-40l-offline-mxfp8-parity](docs/BENCHMARKS.md#n-v0111-lossless-dynamic-dflash2-tree-non-qwen4-mxfp8-guard--full-40l-offline-mxfp8-parity).
18. **`v0.12.0` First-Class Per-Layer Mixed `MXFP8 + NVFP4` MoE (`L0..L13` MXFP8 / `L14..L39` NVFP4)**: A 40-layer sensitivity sweep (`779.8s`, `mixed_moe_sensitivity_40l.json`) proved sensitivity is strictly front-loaded by layer depth (`L00..L13` `mp_mean_kl = 0.0130–0.0184` vs `L26..L39` `0.0009–0.0040`, independent of QSA vs GDN). Retaining MXFP8 on `L0..L13` and NVFP4 on `L14..L39` (`-9.14 GiB` vs full MXFP8, `26.269 GiB` GPU weights) preserves top Gate 3 fidelity (`B=1 cos 0.991952 / KL 0.0220`, `11-pos mean_KL 0.0432`), passes 40L parity `test_parity_real_qwen4.py` (`3/3`, `304.1s`), and adds first-class mixed support across `pack_qwen4.py` (`--expert-fmt mixed`, `--mxfp8-layers`, lossless `--mix-from-mxfp8` + `--mix-from-nvfp4`, `--skip-ple`, GGUF/HF mixed packing; standalone zero-symlink checkpoint verified `1,578/1,578` tensors bit-exact via SHA-256), `model_qwen4.py` (`expert_fmt -> "mixed(14mxfp8/26nvfp4)"`), `verify_bf16_ref_40l.py` (`--ple-dir`), `test_parity_real_qwen4.py`, and `test_mxfp8_moe_qwen4.py` (`test_06`, `7/7` PASS, plus `test_packed_reader_qwen4` `2/2`, `test_server_qwen4` `14/14`, `eval_gb10.py --mode static` PASS). Live `:8892` (`PLE mincore=0`) gains `+8.88%` 8K prefill (`2,901.2 tok/s`), `+15.5%–28.4%` decode (`P1 169.18`, `P3 224.04`, `P4 231.60 tok/s`), `+22.7%–25.6%` `B=2` (`138.75`/`118.23 agg`), `0/14` loops / `100%` recall / `70.31 tok/s` (`+22.9%`) on 14-turn `low` stress, and **`83.06%`** recall / **`0.00%`** FP / **`91.53%`** Balanced (`+4.37 pp` vs pooled full MXFP8 `low`, **`61.37 tok/s`** weighted decode) on `public87 low-x3` (`261` draws). See [docs/BENCHMARKS.md#o-v0120-per-layer-mixed-mxfp8-nvfp4-moe-l0l13-mxfp8-l14l39-nvfp4](docs/BENCHMARKS.md#o-v0120-per-layer-mixed-mxfp8-nvfp4-moe-l0l13-mxfp8-l14l39-nvfp4).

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

# Optional: append the 851.8 MiB BF16 Vision tower (`visual.safetensors`, 333 tensors) via HTTP Range
python pack_qwen4.py --pack-vision --out-dir "$QWEN4_MODEL_DIR"

# Also supports `--repo <hf_owner/model>` (`--revision <rev>`) for custom BF16 forks or
# pre-quantized ModelOpt `NVFP4` + `F8_E4M3` PLE checkpoints (stacks experts zero-loss without re-quantizing):
# python pack_qwen4.py --repo <owner/model> --out-dir "$QWEN4_MODEL_DIR" --raw-dir /path/to/raw
# python pack_qwen4.py --repo <owner/model> --pack-vision --out-dir "$QWEN4_MODEL_DIR"

# Or pack/remix per-layer Mixed MXFP8+NVFP4 (v0.12.0, L0..L13 MXFP8 + L14..L39 NVFP4, 26.269 GiB GPU):
# python pack_qwen4.py --expert-fmt mixed --mxfp8-layers 0-13 --out-dir "$QWEN4_MODEL_DIR" --raw-dir /path/to/raw
# python pack_qwen4.py --mix-from-mxfp8 /path/to/mxfp8/packed --mix-from-nvfp4 /path/to/nvfp4/packed \
#   --mxfp8-layers 0-13 --out-dir "$QWEN4_MODEL_DIR" --skip-ple
```

Quantization floor verified in `pack_report.json`: NVFP4 routed experts (`123/123`) `min cos = 0.995468`, MXFP8 dense (`328/328`) `min cos = 0.999611`, MXFP8 PLE `min cos = 0.999645`.

#### Supported & Verified Hugging Face Checkpoints (Drop-In)

This repository hosts engine and packer code only (no weights re-uploaded); all checkpoints are fetched directly from their upstream Hugging Face repositories under their original licenses, and any other `Qwen4-35B-A3B` BF16 or NVIDIA ModelOpt `NVFP4` (+ `F8_E4M3` PLE) derivative works drop in via `pack_qwen4.py --repo <owner/model>` (`--pack-vision` if vision weights are present) and `QWEN4_MODEL_DIR=<packed_dir> ./serve.sh start`:

| Hugging Face Checkpoint | Source Format & Contents | Packed Footprint | Packer Flags & Notes |
|---|---|---|---|
| [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B) | Official BF16 (`105.84 GiB`) + Vision + MTP | `21.347 GiB` GPU (`1,620` tensors) + `19.670 GiB` MXFP8 PLE | Default (`--repo` omitted); full 40L parity & benchmark reference |
| [`dealignai/Qwen4-35B-A3B-UNCENSORED-NVFP4`](https://huggingface.co/dealignai/Qwen4-35B-A3B-UNCENSORED-NVFP4) | Community ModelOpt `NVFP4` + `F8_E4M3` PLE + Vision + MTP | `21.347 GiB` GPU (`1,620` tensors) + `19.670 GiB` MXFP8 PLE | `--repo dealignai/Qwen4-35B-A3B-UNCENSORED-NVFP4` (+ `--pack-vision`); zero re-quantization on 40L routed NVFP4 experts (lossless stacking); verified E2E with Vision, `B=4`, and DFlash2 Tree |
| [`OBLITERATUS/Qwen4-35B-A3B-OBLITERATED`](https://huggingface.co/OBLITERATUS/Qwen4-35B-A3B-OBLITERATED) | Community BF16 + Vision (no MTP layer) | `20.855 GiB` GPU (`1,574` tensors) + `19.670 GiB` MXFP8 PLE | `--repo OBLITERATUS/Qwen4-35B-A3B-OBLITERATED` (+ `--pack-vision`); `nvfp4_experts min cos = 0.995468`; verified E2E with Vision & DFlash2 Tree (`mtp` auto-disabled when absent) |
| [`RadixArk/Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) | Companion 5-layer DFlash2 speculative drafter | `config.json` + `model.safetensors` | Works drop-in across all target checkpoints above via `--dflash2` / `--dflash2-tree` |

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
  test_vision_qwen4.py \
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

`server_qwen4.py` exposes `GET /health`, `GET /v1/models`, `POST /v1/chat/completions` (streaming SSE + non-streaming + OpenAI `image_url` vision inputs + `reasoning_content` + `tool_calls` + per-request `"thinking_temperature"` and `"max_thinking_tokens"`), and `POST /v1/completions` (default port `8892`). Native Vision auto-loads when `visual.safetensors` is present (`--vision` / `--no-vision`, `--allow-local-images`); lossless Context Copy in DFlash2 tree mode is enabled by default (`--no-context-copy`, `CONTEXT_COPY=1`); `--ple-dir` (`PLE_DIR`) optionally points the PLE reader and `/health` `ple_mincore_pages` check at local NVMe storage separately from `--model`; and `./serve.sh` defaults `PREFILL_CHUNK=1024`, `PREFILL_DECODE_STEPS=1` (`--prefill-decode-steps`), `DEFAULT_TEMPERATURE=0.6`, and `DEFAULT_THINKING_TEMPERATURE=0.9` (set `""`, `none`, or `off` to disable; greedy `temperature=0` / `top_k=1` is never overridden) with `--default-max-thinking-tokens` (`DEFAULT_MAX_THINKING_TOKENS`) and `--max-reasoning-effort` (`MAX_REASONING_EFFORT`). For `pi >= 1.9.1` clients, opt-in `--strip-pi-model-section` (`STRIP_PI_MODEL_SECTION=1`, default **OFF**) enables a non-standard client-compatibility filter that removes `<model>You are powered by the model ...</model>` from incoming `system`/`developer` prompts (preventing ~2.5x Qwen4 `effort=low` thinking inflation) while recording every stripped request in `/health` (`strip_pi_model_section`, `metrics.pi_model_section_stripped`), `[req]` logs (`pi_model_stripped=1`), and response `timings` (`pi_model_section_stripped: true`).

```bash
# Direct invocation with Multi-Way Batched DFlash2 + Hybrid Tree+Block verify (DFLASH2_TREE=1, max_checkpoints=48, chunk=1024)
python server_qwen4.py \
  --model "$QWEN4_MODEL_DIR" \
  --dflash2 "$QWEN4_DFLASH2_DIR" --dflash2-tree \
  --max-context 262144 --max-batch 4 --prefill-chunk 1024 --ple-cache-mb 2048

# Or via serve.sh daemon wrapper (defaults MAX_CHECKPOINTS=48, MAX_CHECKPOINT_GB=6.0, DEFAULT_THINKING_TEMPERATURE=0.9; supports DFLASH2_TREE=1, KV_FORMAT=nvfp4, DEVICE_ACCEPT=1, PREFIX_SSD_DIR=...)
QWEN4_MODEL_DIR="$QWEN4_MODEL_DIR" QWEN4_DFLASH2_DIR="$QWEN4_DFLASH2_DIR" DFLASH2_TREE=1 ./serve.sh start
# Native 1M single-stream serving (B=1 x 1,048,576 fp16 KV):
QWEN4_MODEL_DIR="$QWEN4_MODEL_DIR" QWEN4_DFLASH2_DIR="$QWEN4_DFLASH2_DIR" \
  MAX_CONTEXT=1048576 MAX_BATCH=1 KV_FORMAT=fp16 DFLASH2_TREE=1 ./serve.sh start
# With O_DIRECT SSD Radix Prefix offload:
QWEN4_MODEL_DIR="$QWEN4_MODEL_DIR" QWEN4_DFLASH2_DIR="$QWEN4_DFLASH2_DIR" \
  DFLASH2_TREE=1 PREFIX_SSD_DIR=./prefix_ssd PREFIX_SSD_GB=16 ./serve.sh start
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
| [cuda_kernels_qwen4.py](cuda_kernels_qwen4.py) | 27,800 | `sm_121a` CUDA/PTX kernels: V2 register-weight `K_STEP=128, TILE_M=128` MXFP8 prefill `gu_q`/`dn` & 64-lane `R=2` verify `compact_gu_silu`, NVFP4 GEMM/GEMV, Dual-BF16 router TC + fused sort/`xbf16`, BF16-TC + `S=8` striped MoE prefill, GDN, ring `conv1d`, QSA (`1M`, 128t TC Union, FP16/NVFP4 KV, MRoPE), Top-K, TC DFlash2 Attn + lossless Device Accept (`ContextCopy` 6-gram, `928B` tree smem), GPU-resident PLE gather |
| [model_qwen4.py](model_qwen4.py) | 8,995 | 40L `Qwen4TinygradModel`, MXFP8 / NVFP4 / Mixed (`mixed(n_mx mxfp8/n_nv nvfp4)`) MoE loaders, async prefill/decode/MTP/DFlash2 (`B=1..4`, 6-gram all-slot `ContextCopyIndex` bypass) runners, opt-in GPU-resident PLE + ring `conv1d` paths, windowed mRoPE, `PrefixCheckpointCache` (`align=64`) |
| [ple_nvme.py](ple_nvme.py) | 3,419 | NVMe `O_DIRECT` + `io_uring` sorted batch reader + S3-FIFO hot cache + tree-aware speculative PLE prefetch + opt-in `O_DIRECT` chunked GPU-resident PLE table (`mincore=0`) |
| [server_qwen4.py](server_qwen4.py) | 2,845 | OpenAI-compatible HTTP/SSE server, vision inputs, thinking temp switch + `"max_thinking_tokens"` & `--max-reasoning-effort` caps, opt-in `--strip-pi-model-section` compat filter (audited in `/health`, logs & `timings`), `stop`+`<think>` flush, Radix/SSD prefix cache (`6.0 GiB`), `--prefill-decode-steps`, `--ple-dir`, `--dflash2-tree`, `--no-context-copy`, `--kv-format`, `--ple-resident` |
| [bf16x_qwen4.py](bf16x_qwen4.py) | 2,484 | Lossless 12-bit `bf16x` packer + Blackwell BF16 Tensor Core GEMM & HC (incl. `17<=M<=32` K-split + BF16 `xn`) kernels |
| [cuda_runtime.py](cuda_runtime.py) | 2,146 | CUDA compilation (`sm_121a` / `QWEN4_NVCC_ARCH`), `cuGraphLaunch` capture/strip + zero-sync chained device-accept & resident PLE runners |
| [pack_qwen4.py](pack_qwen4.py) | 1,939 | Streaming BF16, ModelOpt `NVFP4`/`F8_E4M3` (`--repo`), `--expert-fmt nvfp4|mxfp8|mixed` (`--mxfp8-layers`, lossless `--mix-from-*`, `--skip-ple`), & direct GGUF v2/v3 (`--gguf` + atomic publish lock) -> packed builder |
| [vision_qwen4.py](vision_qwen4.py) | 1,825 | Zero-dep image decoder, bicubic resize, 27L `Qwen4VisionModel`, ViT FlashAttn/RoPE, 3D interleaved MRoPE |
| [prefix_radix.py](prefix_radix.py) | 1,425 | 256-token + 64-aligned split Radix prefix cache (`6.0 GiB` default, multimodal `rope_delta` snapshots) + optional CRC32 `O_DIRECT` NVMe SSD tier |
| [dflash2_qwen4.py](dflash2_qwen4.py) | 1,184 | Pure-TinyGrad 5-layer DFlash2 block-diffusion drafter + causal `blk_eff` truncation & GPU-driven async ingest/tree expansion |
| [encoding_qwen4.py](encoding_qwen4.py) | 867 | Qwen4 chat/multimodal protocol encoder (`EncodeSegment` control-token isolation) & assistant response parser |
| [verify_bf16_ref_40l.py](verify_bf16_ref_40l.py) | 748 | Gate 3: independent 40L streaming unquantized HF BF16 reference forward pass (supports `--ple-dir`) |
| [scripts/eval_gb10.py](scripts/eval_gb10.py) | 505 | Single-GPU static hygiene/PTXAS + fast/mid 40L evaluator |
| [quant_sm121.py](quant_sm121.py) | 350 | NVFP4 (`E2M1` + `E4M3` + FP32) and MXFP8 (`E4M3` + `UE8M0`) quantizers & FP64 dequantizers |
| [probe_gb10.py](probe_gb10.py) | 261 | Zero-large-download HF HTTP Range hardware & kernel sanity probe |
| [tokenizer_qwen4.py](tokenizer_qwen4.py) | 241 | Zero-dependency pure-Python Qwen4 `tiktoken.model` BPE tokenizer (`248,320` vocab) |
| [run_qwen4.py](run_qwen4.py) | 234 | CLI entry point (pure `B=1`, `--mtp`, `--dflash2`, `--kv-format`, `--ple-resident`, `--bench`, `--bench-batch`) |
| [safetensors_io.py](safetensors_io.py) | 234 | Minimal zero-dependency safetensors reader & writer |
| [serve.sh](serve.sh) | 226 | Process-group-managed server launcher (`run`/`start`/`stop`/`status`, `PLE_DIR`, `PREFILL_DECODE_STEPS`, `DFLASH2_TREE`, `CONTEXT_COPY`, `PLE_RESIDENT`, `DEFAULT_MAX_THINKING_TOKENS`, `MAX_REASONING_EFFORT`, `MAX_CHECKPOINTS=48`) |
| [checkpoint.py](checkpoint.py) | 178 | Hugging Face checkpoint manifest & retrying HTTP Range shard client (fail-fast `4xx`) |
| `test_*.py` (15 suites, incl. `test_mxfp8_moe_qwen4.py`, `test_context_copy_dflash2_qwen4.py`, `test_packed_reader_qwen4.py`) | 16,799 | Unit tests (`v0.12.0` post-edit: `test_mxfp8_moe_qwen4` **7/7**, `test_packed_reader_qwen4` **2/2**, `test_server_qwen4` **14/14**, `eval_gb10.py --mode static` **25/25**, Mixed `L0..L13` 40L `test_parity_real_qwen4` **3/3** & Gate 3 `verify_bf16_ref_40l.py` PASS, `0` skipped; `v0.11.1` `test_dflash2_qwen4` **19/19**, `test_context_copy_dflash2_qwen4` **5/5**, 40L MXFP8 **3/3**; baseline `99/99` 14-suite `3bf4dac`, 40L NVFP4 **3/3** `v0.10.1`), **269/269** `sm_121a` 0-spill audits, `test_gguf_oracle_qwen4.py` (`166777c` & `bbb064c`), synthetic 4L & real 40L (`test_parity_real_qwen4.py`) parity gates |
| [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) | — | Full model architecture, kernel suite map, `bf16x`, PLE `io_uring`, 2-phase GDN, DFlash2 & server internals |
| [docs/BENCHMARKS.md](docs/BENCHMARKS.md) | — | GB10 roofline profiles, prefill/MTP/DFlash2/256K/1M/batch benchmarks, parity gates, Needlefish eval |

## License & Attribution

- Engine source code: Apache-2.0 — see [LICENSE](LICENSE) and [NOTICE](NOTICE).
- Source model weights: [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B) (Apache-2.0).
- Speculative drafter weights: [`RadixArk/Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2).
- Runtime framework: stock upstream [TinyGrad](https://github.com/tinygrad/tinygrad) (`bbb064c`, MIT).
