# Benchmarks, Roofline Profiles & Parity Verification

All measurements were recorded on a single **NVIDIA DGX Spark (GB10, `sm_121a`)** with 128 GiB unified LPDDR5X (`273 GB/s` theoretical peak; practical DRAM ceiling `~235–244 GB/s`), stock upstream TinyGrad (`tinygrad/tinygrad@bbb064c`, unmodified HCQ), full 40-layer `Qwen/Qwen4-35B-A3B` packed weights (`21.347 GiB` NVFP4 or `26.269 GiB` Mixed `L0..L13` GPU + `19.670 GiB` NVMe PLE), lossless FP16 QSA KV cache, full `248,320`-token vocabulary, and `PLE mincore_pages = 0`.

The `test_m0_qwen4.py` audit reports **`0B/0B` PTXAS register spills** across **269/269 `sm_121a` CUDA/PTX kernels**. **`compute-sanitizer`** checks (`memcheck`, `racecheck`, `synccheck`) report **0 errors / 0 hazards**.

---

## 1. GB10 Inside-Graph Kernel Bandwidth Roofline (Stage 2C, Real 40L)

Measured directly inside the captured 40-layer CUDA Graph on GB10 (`273 GB/s` theoretical peak; `~235–244 GB/s` practical LPDDR5X ceiling):

| Kernel / Operation | Weight Format | Effective Bandwidth | % of 273 GB/s Peak |
|---|---|---:|---:|
| **GDN `out_proj`** | MXFP8 (`smallm_fp32`) | **243.6 GB/s** | **89.2%** |
| **Target `lm_head`** | Lossless 12-bit `bf16x` | **230.3 GB/s** | **84.4%** |
| **GDN `in_proj`** | MXFP8 (`smallm_fp32`) | **214.2 GB/s** | **78.5%** |
| **MoE `compact_gu`** | NVFP4 (routed experts) | **212.3 GB/s** | **77.8%** |
| **QSA `qkvi`** | MXFP8 (`smallm_fp32`) | **212.2 GB/s** | **77.7%** |
| **HC `up_mix`** | Lossless 12-bit `bf16x` | **210.9 GB/s** | **77.3%** |
| **NVFP4 Draft `lm_head`** | NVFP4 (`smallm_gemm`) | **209.1 GB/s** | **76.6%** |
| **QSA `o_proj`** | MXFP8 (`smallm_fp32`) | **207.0 GB/s** | **75.8%** |
| **MoE `compact_down_nit1_r4`** | NVFP4 (4 rows/warp) | **201.6 GB/s** | **73.8%** |
| **HC `down_inj`** | Lossless 12-bit `bf16x` | **198.5 GB/s** | **72.7%** |

---

## 2. Pure `B=1` Decode, Built-in Hybrid MTP & Prefill Scaling

### A. Pure `B=1` Decode vs Built-in 1-Layer Hybrid MTP (`K=2`)

| Configuration (`ple-cache-mb 2048`, `prefill-chunk 1024`) | Context (FP16 KV) | Load Time | Steady Decode Throughput | Prefill 1K / 4K | Post-Run `MemAvail` | PLE `mincore` |
|---|---:|---:|---|---:|---:|---:|
| **Pure `B=1` (Stage 2C unified exact-FP32)** | `4K` / long-seq | — | **`52.7–53.2 tok/s`** (4K) / **`53.7–54.3 tok/s`** (long-seq diag) | — | — | `0` |
| **Pure `B=1` (CLI baseline, 727 graph nodes)** | `32K` | `29.76s` | `48.10–50.85 tok/s` (cold peak `52.36`, `post_gpu med=18.26–19.60 ms`) | **`2,422.2 / 2,189.3 tok/s`**\* | `51.38 GiB` | `0` |
| **Pure `B=1` (CLI baseline, 727 graph nodes)** | `256K` | `33.71s` | **`51.42 tok/s`** (`post_gpu med=18.67 ms`) | — | `50.72 GiB` | `0` |
| **Built-in Hybrid MTP (`K=2`, `grouped`, `nvfp4` head)** | `32K` | `32.19s` | **`68.13–94.63 tok/s`** (5-prompt avg **`83.8 tok/s`**, `step med=27.26–28.26 ms`) | **`2,200.9 / 2,066.8 tok/s`**† | `51.02 GiB` | `0` |
| **Built-in Hybrid MTP (`K=2`, `grouped`, `nvfp4` head)** | `256K` | `32.20s` | **`95.56 tok/s`** (`PY_code`, `acc=1.75/2`, `med=28.11 ms`) | — | `45.87 GiB` | `0` |

> \* Default `W8A8 MXFP8 Dense + lossless W4A16 BF16-TC Tiled MoE` prefill (`chunk=1024`, without MTP KV sync). Replacing the 8-CTA `bf16x_hc_down_inj` bottleneck (`80x HC down_inj` `T=256`: `69.1 -> 14.2 ms`, `T=1024`: `69.9 -> 19.8 ms`), register-reduced `64x64` `bf16x_hc_up_mix` (`178 -> 80` regs, `40.8 -> 26.5 ms`), fused BF16 `hc_inject_and_grouped_rmsnorm` (`235 GB/s`), and zero-atomic `TILE_M=64, WN=8, K_CHUNK=128` W4A16 BF16-TC MoE (`40x MoE` `T=1024`: `328.3 -> 174.6 ms`) lifted 1K prefill by **`2.18x`** (`1,109.7 -> 2,422.2 tok/s`) and 4K prefill by **`2.03x`** (`1,078.9 -> 2,189.3 tok/s`).  
> † Includes 1-layer MTP KV prefill sync (`1K`: `1,002.7 -> 2,200.9 tok/s`, **`2.19x`**; `4K`: `977.6 -> 2,066.8 tok/s`, **`2.11x`**).

### B. 40-Layer Prefill Chunk Scaling & Component Breakdown (`W8A8 MXFP8 + W4A16 BF16-TC MoE`)

| `prefill_chunk` | Short Prompt TTFT (45 tok) | `1K` Prefill | `4K` Prefill | Cross-Run Determinism | 40L Logits Diff vs `chunk=256` (512t / 1K) | `32K` `MemAvail` |
|---:|---:|---:|---:|---|---|---:|
| `256` | `82.8 ms` | `1,902.3 tok/s` (`538.3 ms`) | `1,844.9 tok/s` (`2,220.2 ms`) | `0.0e+00` | REF | `55.58 GiB` |
| `512` | `85.5 ms` | `2,232.5 tok/s` (`458.7 ms`) | `2,152.1 tok/s` (`1,903.2 ms`) | `0.0e+00` | `cos=1.00000000, max_abs=0.00e+00` (bit-exact) | `55.46 GiB` |
| **`1024` (default)** | **`82.6 ms`** | **`2,476.1 tok/s`** (`413.6 ms`) | **`2,297.6 tok/s`** (`1,782.7 ms`) | **`0.0e+00`** | **`cos=1.00000000, max_abs=0.00e+00` (bit-exact)** | **`54.80 GiB`** |

40-layer pure GPU component breakdown at `T=1024` (total `398.1 ms` / `2,572.5 tok/s` pure GPU):

| Component | Count | Pure GPU Time (`T=1024`) | Share |
|---|---:|---:|---:|
| Routed + Shared MoE (`routed 137.5 + sh/router 24.1 + wsum 13.0`) | `40x` | `174.6 ms` | `43.9%` |
| Gated DeltaNet (`MXFP8` + chunk WY TF32) | `30x` | `114.2 ms` | `28.7%` |
| Hyper-Connections (`down_inj 19.8 + up_mix 26.5 + inj_norm_bf16 31.4`) | `80x` | `77.7 ms` | `19.5%` |
| Qwen Sparse Attention (`MXFP8` + GQA TC + Indexer) | `10x` | `31.4 ms` | `7.9%` |

### C. `v0.2.0` Prefill Optimization (`1.52x–1.59x` Speedup, `chunk=1024`, Pure TinyGrad + `sm_121a`)

Measured apples-to-apples on the full 40-layer model (`max_context=32768`, `prefill_chunk=1024`, lossless `fp16` QSA KV, `PLE mincore_pages = 0`) against the `v0.1.0` baseline:

| Benchmark Stage | `v0.1.0` Baseline | `v0.2.0` Integrated | Speedup |
|---|---:|---:|---:|
| **`pf_jit` `T=1024` Pure GPU Median** | `521.31 ms` (`1,964.3 tok/s`) | **`344.05 ms` (`2,976.3 tok/s`)** | **`1.52x`** |
| **`prefill_slot` `T=1024` (`mtp+df2`)** | `563.92 ms` (`1,815.9 tok/s`) | **`354.23 ms` (`2,890.8 tok/s`)** | **`1.59x`** |
| **`prefill_slot` `T=1024` (`no_sync`)** | `533.09 ms` (`1,920.9 tok/s`) | **`352.32 ms` (`2,906.4 tok/s`)** | **`1.51x`** |
| **`prefill_slot` `T=2048` (`mtp+df2` / `no_sync`)** | — | **`739.21 ms` (`2,770.5 tok/s`)** / `732.77 ms` | — |
| **`prefill_slot` `T=9150` (`mtp+df2`)** | `5,505.40 ms` (`1,662.0 tok/s`) | **`3,591.41 ms` (`2,547.7 tok/s`)** | **`1.53x`** |
| **`prefill_slot_one_chunk` `T=9150` (`mtp+df2`)** | `5,493.63 ms` (`1,665.6 tok/s`) | **`3,581.38 ms` (`2,554.9 tok/s`)** | **`1.53x`** |

End-to-end HTTP `9K` cold TTFT (`9,028` prompt tokens, `dropped_caches=true`, `PLE mincore=0`) improves from **`5.21 s`** (`v0.1.0`) to **`3.524 s`** (`-32.4%`; warm `9,023` tokens: `3.494 s`; short prompt TTFT: `0.087 s`). Enabled by SM121 BF16 Tensor Core GEMMs (`bf16_gemm_ex` / `bf16_gemm_tc`), vectorized `bf16x_hc_up_32x128`, optimized `q4_nvfp4_moe_t64_bf16tc_gu/dn`, `gdn_chunk_state_tf32o`, `conv1d_silu_par`, `moe_wsum_add_1c`, `quant_mxfp8_opt`, async ping-pong `prefill_slot_one_chunk`, DFlash2 sliding-window prefill gating with 4-slot `CUevent`-guarded pinned ring async `ingest_taps`, and double-buffered async `_MtpPrefillRunner` with MXFP8 `fc_embedding`/`fc_hidden` (7 newly audited kernels all at `0B/0B` PTXAS spills and `compute-sanitizer --tool memcheck` 0 errors).

### D. `v0.4.0` Lossless `1K`/`9K` Prefill Optimization (`1.15x–1.26x` over `v0.3.0`, Deterministic `sm_121a`)

Measured apples-to-apples on the full 40-layer model (`max_context=12288`, `prefill_chunk=1024`, lossless `fp16` QSA KV, host embedding and PLE lookup precomputed before chunk CUDA-event timing, `PLE mincore_pages = 0`) against `v0.3.0` (`98e2262`):

| Benchmark Stage | `v0.3.0` Baseline | `v0.4.0` Integrated | Speedup |
|---|---:|---:|---:|
| **`real_1k` (`1,024` tok, `sp=0` median)** | `357.36 ms` (`2,865.5 tok/s`) | **`311.18 ms` (`3,290.7 tok/s`)** | **`1.15x` (`+14.8%`)** |
| **`syn_1k` (`1,024` tok, `sp=0` median)** | `345.28 ms` (`2,965.7 tok/s`) | **`299.01 ms` (`3,424.6 tok/s`)** | **`1.15x` (`+15.5%`)** |
| **`real_9k` (`9,150` tok, CUDA event sum)** | `3,694.25 ms` (`2,476.8 tok/s`) | **`2,934.82 ms` (`3,117.7 tok/s`)** | **`1.26x` (`+25.9%`, `-759.4 ms`)** |
| **`real_9k` (`9,150` tok, wall median)** | `3,701.68 ms` | **`2,943.28 ms`** | **`1.26x` (`+25.8%`)** |
| **`syn_9k` (`9,150` tok, CUDA event sum)** | `3,554.27 ms` (`2,574.4 tok/s`) | **`2,812.01 ms` (`3,253.9 tok/s`)** | **`1.26x` (`+26.4%`, `-742.3 ms`)** |
| **`real_9k` sparse chunk `sp=2048` (`1,024` tok)** | `422.53 ms` | **`328.06 ms`** | **`1.29x` (`+28.8%`, `-94.5 ms`)** |
| **`real_9k` sparse chunk `sp=8192` (`958` tok)** | `403.44 ms` | **`319.23 ms`** | **`1.26x` (`+26.4%`)** |

Isolated `M=1024` component gains: QSA `TQ4` (`q4_qsa_fp_gqa_tc_tq4` with 4-query shared union, in-smem bitonic sort, and exact `sum8` softmax reduction) accelerates QSA prefill at `sp=0` `1.8632 -> 0.3574 ms` (`5.21x`), `sp=1024` `5.2772 -> 0.7851 ms` (`6.72x`), `sp=2048` `7.9344 -> 1.6293 ms` (`4.87x`), and `sp=4096` `7.9504 -> 1.8487 ms` (`4.30x`); deterministic W4A16 BF16-TC MoE (`moe_gsort_tiles_fast` + `q4_fp32_to_bf16` + `t128` `gu_bf16` + zero-atomic `down_o128_bf16in` + `moe_wsum_add`) improves MoE prefill `3.747 -> 2.854 ms/layer` (`1.31x`, `40L` est. `149.88 -> 114.16 ms`); and `M>512` Hyper-Connections (`bf16x_hc_di_pf` `NT=2` + `bf16x_hc_up_64x128`) trims `80x` HC calls `73.39 -> 70.00 ms`.

Lossless determinism and parity: `real_1k` vs `v0.3.0` `cos=1.0, max_abs=0.0`; `chunk=256` vs `chunk=1024` (`2,560` tok) `cos=1.0, max_abs=0.0`; `real_9k` run-to-run `cos=1.0, max_abs=0.0`; `4/4` `greedy_400` (`prose`, `code`, `math`, `structured`) exact match; `eval_gb10.py --mode fast` PASS (`nontie_min_cos=0.999977`, `b1 fixed8/adaptive exact64/96=true`, `PLE mincore_pages=0`); and all `175/175` kernels in `get_kernel_sources()` compile on `sm_121a` with `0B/0B` PTXAS spills. Decode paths are intentionally untouched in `v0.4.0` (tree verification landed in `v0.3.0` via opt-in `--dflash2-tree`).

### E. `v0.5.0` Lossless Hybrid Tree+Block DFlash2 Verification (Adaptive `T_v in {4, 8}`)

Measured apples-to-apples on the full 40-layer model (`max_context=12288`, `batch_size=4`, `MXFP8+NVFP4` DFlash2, lossless `fp16` QSA KV, `PLE mincore_pages = 0`, `top_p=0.95`, `top_k=20` for stochastic runs):

#### 1. `B=1` Greedy (`400` tokens, exact 4/4 parity across all modes)

| Prompt | `linear_adaptive` | `v0.5.0 tree4` | `v0.5.0 tree8` | `v0.5.0 tree_adaptive` | Best Gain vs Linear |
|---|---:|---:|---:|---:|---:|
| **`prose`** | `65.95 tok/s` (`acc=1.07`) | `77.43 tok/s` (`1.21`) | **`79.04 tok/s`** (`1.69`) | `76.26 tok/s` (`1.37`) | **`+19.8%`** |
| **`code`** | `73.66 tok/s` (`acc=1.35`) | `79.61 tok/s` (`1.27`) | **`81.60 tok/s`** (`1.79`) | `79.61 tok/s` (`1.54`) | **`+10.8%`** |
| **`math`** | `126.08 tok/s` (`acc=3.28`) | `115.05 tok/s` (`2.20`) | **`141.01 tok/s`** (`3.67`) | `137.35 tok/s` (`3.67`) | **`+11.8%`** |
| **`structured`** | `135.53 tok/s` (`acc=3.46`) | `110.43 tok/s` (`2.18`) | `138.30 tok/s` (`3.81`) | **`140.79 tok/s`** (`3.75`) | **`+3.9%`** |

#### 2. `B=1` Stochastic (`200` tokens, `T=0.6` and `T=0.9`, GPU `pp0` & penalized `pp15`)

| Setting | Prompt | `linear_adaptive` | `v0.3.0 tree8` | `v0.5.0 tree4` | `v0.5.0 tree8` | `v0.5.0 tree_adaptive` |
|---|---|---:|---:|---:|---:|---:|
| **`T=0.9` (`pp0`, GPU accept)** | `prose` | `76.47 tok/s` | `—` | `84.65 tok/s` | `86.19 tok/s` | **`90.10 tok/s` (`+17.8%`)** |
| **`T=0.9` (`pp0`, GPU accept)** | `code` | `81.67 tok/s` | `—` | **`90.41 tok/s` (`+10.7%`)** | `78.16 tok/s` | `89.24 tok/s` (`+9.3%`) |
| **`T=0.9` (`pp0`, GPU accept)** | `math` | **`135.13 tok/s`** | `—` | `103.63 tok/s` | `132.70 tok/s` (`acc=3.44`) | `126.72 tok/s` |
| **`T=0.6` (`pp0`, GPU accept)** | `prose` | `83.92 tok/s` | `—` | **`96.09 tok/s` (`+14.5%`)** | `91.45 tok/s` | `72.16 tok/s` |
| **`T=0.6` (`pp0`, GPU accept)** | `code` | `86.55 tok/s` | `—` | **`103.55 tok/s` (`+19.6%`)** | `91.83 tok/s` | `92.48 tok/s` |
| **`T=0.6` (`pp0`, GPU accept)** | `math` | `99.55 tok/s` | `—` | `97.95 tok/s` | `105.98 tok/s` | **`117.82 tok/s` (`+18.4%`)** |
| **`T=0.9` (`pp15`, penalty)** | `prose` | `71.45 tok/s` | `62.22` (`-11.8%`) | `74.72 tok/s` | `70.53 tok/s` | **`80.38 tok/s` (`+12.5%`)** |
| **`T=0.9` (`pp15`, penalty)** | `code` | `78.43 tok/s` | `72.71` (`-6.3%`) | **`84.57 tok/s` (`+7.8%`)** | `74.15 tok/s` | `80.85 tok/s` (`+3.1%`) |

#### 3. `B=4` Batched (`200` tokens across all 4 prompts concurrently, aggregate steady `tok/s`)

| Condition | `linear_tv4` | `linear_tv8` | `v0.5.0 tree4` | `v0.5.0 tree8` | Notes |
|---|---:|---:|---:|---:|---|
| **Greedy** | `202.11` (`49.26 ms`) | `187.13` (`63.87 ms`) | **`214.07`** (`48.18 ms`, **`+5.9%`**) | `203.81` (`65.07 ms`) | `4/4` exact parity (`tree4==tv4`, `tree8==tv8`) |
| **`T=0.6` (`pp0`)** | `208.16` (`48.61 ms`) | `183.63` (`66.06 ms`) | `213.38` (`49.42 ms`, `+2.5%`) | **`213.54`** (`67.87 ms`, **`+2.6%`**, `acc=2.69`) | GPU `cuda_dflash2_accept_tree` + `tree_commit_dev` |
| **`T=0.9` (`pp0`)** | `214.87` (`48.87 ms`) | `174.76` (`65.25 ms`) | `214.55` (`49.36 ms`) | **`215.78`** (`67.81 ms`, **`+0.4%`**, `acc=2.71`) | Eliminates `T_v=8` `B=4` `T=0.9` deficit |

Sparse QSA `>2048` (`2,100`-token prompt -> `32` greedy tokens): exact match against `B=1` baseline for `linear`, `tree4`, and `tree8` (`sha256` prefix `312f751f8d6fbb43`). Unbiasedness & kernel audit: 50,000-trial CPU (`test_14`) and GPU (`test_15`) Monte Carlo checks both pass at `L1 < 0.025`; `T_v=4` conv1d/GDN/QSA & C `q4_ple_batch_tree_row_ids` pass (`test_16`); `186/186` audited `sm_121a` kernels in `get_kernel_sources()` compile at `0B/0B` PTXAS spills; and `eval_gb10.py --mode fast` passes (`nontie_min_cos=0.999977`, `b1 fixed8/adaptive exact64/96=true`, `PLE mincore_pages=0`).

### F. `v0.5.1` Shared-Prefix Split Checkpointing & Column-Striped MoE Prefill (Lossless)

#### 1. Shared-Prefix Split-Point Checkpointing (`align=64`, HTTP E2E `40L`)

Measured on the full 40-layer HTTP server (`server_qwen4.py`, `max_context=12288`, `prefill_chunk=1024`, `max_batch=1`, `MXFP8+nvfp4` DFlash2 tree, `fp16` KV, `max_checkpoints=48`, `PLE mincore_pages = 0`) across `3,840`-token prompts sharing an identical `3,072`-token prefix (`A+B`, `A+C`, `A+D`; `max_tokens=32`, `temperature=0.0`):

| HTTP Request | Prompt (`Prefix+Suffix`) | Recovered Tokens | Split Checkpoint Capture | Restore Time | Streaming HTTP TTFT | Total Wall |
|---|---|---:|---:|---:|---:|---:|
| **`Req 1` (`A+B`)** | `3,072 + 768` | `0` | `—` (end `43.85 ms`) | `—` | `1,250.18 ms` | `1,395.53 ms` |
| **`Req 2` (`A+C`)** | `3,072 + 768` | `0` | **`10.39 ms`** @ `3,072` (`+11.4 ms` end) | `—` | `1,220.51 ms` | `1,363.88 ms` |
| **`Req 3` Warm (`A+D`)** | `3,072 + 768` | **`3,072`** | `—` (end `32.88 ms`) | **`7.74 ms`** | **`344.18 ms`** | **`490.51 ms`** |
| **`Req 3` Cold (`A+D`)** | `3,072 + 768` (cleared) | `0` | `—` (end `10.98 ms`) | `—` | `1,186.65 ms` | `1,330.45 ms` |

Result: detecting shared divergence across requests and snapping to GDN's `64`-token TF32 WY boundary turns KV-deduplicated prefixes (`185.62 MB` saved) into real GPU prefill skips, cutting streaming TTFT from **`1,186.65 ms`** to **`344.18 ms`** (**`3.45x`**, **`-842.47 ms`**) with **`32/32` exact greedy parity** (`Req 3` warm == cold).

#### 2. L2-Resident `S=8` Column-Striped MoE `down_o128 + wsum_add` (`40L`, Bit-Exact)

Striping `cuda_nvfp4_moe_tiled_bf16tc_down_o128` + `cuda_moe_weighted_sum_add` into `S=8` column slices (`D_S=256`, single shared `8 MiB` FP32 `d_stripe` buffer, strict `k=0..7` summation order) eliminates `64 MiB/layer` (`5 GiB` logical traffic over `40L`) of off-chip FP32 DRAM intermediate round-trips during CUDA Graph prefill (`M >= 128`):

| Benchmark Stage (`40L`, `chunk=1024`) | `v0.5.0` Baseline | `S=8` Striped MoE | Delta / Speedup |
|---|---:|---:|---:|
| **`real_1k` (`1,024` tok, `sp=0` median)** | `311.18 ms` (`3,290.7 tok/s`) | **`301.30 ms` (`3,398.6 tok/s`)** | **`-9.88 ms`** (`1.033x`) |
| **`syn_1k` (`1,024` tok, `sp=0` median)** | `299.01 ms` (`3,424.6 tok/s`) | **`286.97 ms` (`3,568.3 tok/s`)** | **`-12.03 ms`** (`1.042x`) |
| **`real_9k` (`9,150` tok, CUDA event sum)** | `2,934.82 ms` (`3,117.7 tok/s`) | **`2,860.22 ms` (`3,199.1 tok/s`)** | **`-74.60 ms`** |
| **`real_9k` (`9,150` tok, wall median)** | `2,943.28 ms` | **`2,861.56 ms`** | **`-81.72 ms`** |
| **`syn_9k` (`9,150` tok, CUDA event sum)** | `2,812.01 ms` (`3,253.9 tok/s`) | **`2,719.82 ms` (`3,364.2 tok/s`)** | **`-92.19 ms`** |

Lossless parity & scope decisions: `2,560`-token logits vs `v0.5.0` `cos=1.0, max_abs=0.0`; `real_1k` `cos=1.0, max_abs=0.0`; `chunk=256` (`tile_m=64`) vs `chunk=1024` (`tile_m=128`) `cos=1.0, max_abs=0.0`; `4/4` `greedy_400` exact match; `190/190` `sm_121a` kernels compile at `0B/0B` PTXAS spills; `eval_gb10.py --mode fast` PASS (`b1 fixed8=122.12`, `adaptive=131.54 tok/s`, `PLE mincore_pages=0`); and `38/38` CUDA unit tests PASS. Explicit L2 persisting-window pinning on `d_stripe` (`8 MiB`) and alternate Hyper-Connections `inj_grp_rmsnorm` kernel variants (`evict`, `shared_xn`, row-striping, `1-CTA-per-row`) were benchmarked and excluded because `inj_grp_rmsnorm` already saturates DRAM bandwidth (`~211 GB/s`) and persisting L2 pinning starved adjacent 40L GDN/QSA working sets (`+71.4 ms` slower on 40L `real_9k`).

### G. `v0.6.0` Native `1M` Single-Stream (`B=1`) QSA Indexer & Top-K Acceleration (Lossless `0-ULP`)

#### 1. 10-Layer QSA Indexer + Top-K Microbenchmarks (In-Graph Pure GPU, `0-ULP` Exact)

| Workload (10L Indexer + Top-K) | Context | `v0.5.1` Baseline | `v0.6.0` Optimized | Speedup | Implementation Highlights |
|---|---:|---:|---:|---:|---|
| **`Decode (T=1)`** | `32K` | `0.93 ms` | **`0.28 ms`** | **`3.32x`** | Shared-K + 8-shfl `bfly` + parallel radix top-k |
| **`Decode (T=1)`** | `1M` | `8.97 ms` | **`3.18 ms`** | **`2.82x`** | 256-thread shared-K + 8-shfl `bfly` histogram + parallel radix top-k |
| **`Verify (T=4)`** | `1M` | `13.42 ms` | **`3.92 ms`** | **`3.42x`** | Multi-CTA parallel bucket top-k |
| **`Verify (T=8)`** | `1M` | `19.99 ms` | **`5.96 ms`** | **`3.35x`** | Multi-CTA parallel bucket top-k |
| **`Verify Tree (T=8)`** | `1M` | `19.99 ms` | **`5.98 ms`** | **`3.34x`** | Tree committed histogram + RoPE extra (`__syncthreads()` WAR fix) |
| **`Prefill (T=1024)`** | `32K` | `8.46 ms` | **`6.02 ms`** | **`1.41x`** | 2-pass pilot-threshold FP16-TC filtering |
| **`Prefill (T=1024)`** | `1M` | `466.4 ms` | **`66.03 ms`** | **`7.06x`** | 2-pass pilot-threshold FP16-TC filtering + exact fallback (`0 / 30,720 = 0.000%` real-text fallback) |

#### 2. Full 40L Native `1M` (`1,048,576`, `fp16` KV, `B=1`, `PLE mincore_pages = 0`) End-to-End

| Metric | `v0.1` Baseline | `v0.6.0` (`B=1 1M`) | Delta / Speedup | Notes |
|---|---:|---:|---:|---|
| **Cold Prefill (`1,047,552 tok`)** | `1,638.9 tok/s` (`639.7s`) | **`2,831.5 tok/s`** (**`369.96s`**) | **`1.73x`** (`-269.7s`) | `tail_16k` `2,658.9 tok/s` (`6.16s`); load `68.96s` |
| **Pure `B=1` Decode (`pos ~ 1M`)** | `38.12 tok/s` (`26.23 ms`) | **`42.99 tok/s`** (**`23.22 ms`** median) | **`+12.8%`** (`-3.01 ms/tok`) | `pos=1,047,728` |
| **DFlash2 Linear Decode (`tv=8`)** | — | **`60.41 tok/s`** (`avg_acc=1.67`) | `44.14 ms/step` | `pos=1,047,661` |
| **DFlash2 Tree Decode (`tv=8`)** | — | **`79.07 tok/s`** (`avg_acc=2.54`) | `44.79 ms/step` | `pos=1,047,569`; standalone live `:8892` idle `MemAvail=42.56 GiB` |
| **Single-Needle NIAH (`pos=1,047,552`)** | `PASS` | **`PASS`** (`73918462`) | Exact match | Verified post-prefill on full 40L window |

#### 3. Hard Non-Repeating 61-File `1M` (`1,047,552 tok`, `fp16` KV) Multi-Needle & `>50%` Depth NIAH Suite

Executed against the live 40L `fp16` KV `1M` runtime (`last_fb_cnt = 0`, `PLE mincore_pages = 0`) over a non-repeating 61-file codebase/docs haystack (`1,336,176` source tokens):

| Test Case | Needle Depth Layout | Prefill Time (Mean Speed) | Result |
|---|---|---:|---|
| **`T1` (Deepest 1% + 5 distractors)** | Target `1%` (`~10K`); distractors `20/40/60/75/90%` (`thinking=False`, `max_new=96`) | `404.12s` (`2,592.2 tok/s`) | **`PASS`** — exact `84920371`, zero distractor leakage |
| **`T2A` (`>50%` 3-Needle + 5 distractors)** | Targets `58% / 76% / 93%`; distractors `5/22/38/66/88%` (`thinking=False`, `max_new=256`) | `392.97s` (`2,665.7 tok/s`) | **`PASS`** — all 3 keys & badges exact (`NORTH-6: 58291047/COBALT`, `EAST-4: 91406328/AMBER`, `SOUTH-9: 47382915/CRIMSON`, `miss=[]`, `bad=[]`) |
| **`T3` (`>50%` 4-Ver Revision Chain)** | `v1@15%` -> `v2@54%` -> `v3@72%` -> `v4@91%` + `FALCON@97%` distractor (`thinking=False`, `max_new=256`) | `395.18s` (`2,650.8 tok/s`) | **`PASS`** — traced all 4 versions and resolved `v4 = 94827165`, suffix `QZ-449`, separated `FALCON` |

> Note on `T2B` (`84%` 2-hop compliance directive + all 8 sectors, `thinking=True`, `max_new=512`): the model verbatim-recalled the `84%` directive and all 8 sectors (`5%..93%`) inside `<think>`, confirming `1%..97%` attention retrieval integrity, before hitting the `512`-token thinking budget while deliberating whether the embedded directive was a prompt injection.

Verification & scope decisions: `0-ULP` bit-exact parity; `41/41` unittests PASS (`0` skipped); `208/208` `sm_121a` kernels compile at `0B/0B` PTXAS spills; `eval_gb10.py --mode static` & `--mode fast` PASS (`PLE mincore_pages=0`); and `compute-sanitizer` (`memcheck` / `racecheck` / `synccheck`) reports `0` errors / `0` hazards (fixing a pre-existing cross-warp shared-memory RoPE WAR race in `_QSA_IDX_SCORE_TREE_EXTRA_TMPL`). Data-driven rejections: `_QSA_FLASH_PREFILL_GQA_TC_TQ8_TMPL` (`242` regs, `62.5 KB` smem, `1` CTA/SM -> `0.78x–0.99x` vs `TQ4`) and `split_k < 24` decode grid tuning (breaks `0-ULP` / `<= 3%` noise).

### H. `v0.7.0` Lossless DFlash2 Tree & Small-M Verify Acceleration (Native `B=3`, QSA TC Union, Fused Router, Speculative PLE)

Measured apples-to-apples on the full 40-layer model (`dealignai/Qwen4-35B-A3B-UNCENSORED-NVFP4`, `FP16` KV, `max_context=4096`, `tinygrad 166777c`, `PLE mincore_pages = 0`, `spec_prefetched_total = 27,648`) combining: (1) `M=3` NVFP4 `shx` draft LM head (`2 <= M <= 8`), (2) native `B=3` DFlash2 graph support + `M=9..12` `prefer_bf16tc=use_ro_gdn`, (3) 128-thread TC Split-K Union QSA (`_QSA_TREE_UNION_BLOCKS_TMPL` / `_QSA_FLASH_DECODE_GQA_TREE_UNION_TMPL`), (4) Dual-BF16 pipelined `cuda_bf16_router_tc` (`12 <= M <= 32`) + 0-ULP fused `cuda_router_topk_group_sort_compact` / `tiles_xbf16`, (5) `bf16x_hc_down_inj` K-split (`sk=4`, `17 <= M <= 32`) + `_MXFP8_GEMM_SMALLM_BF16TC_SHX_TMPL` (`M <= 32`), (6) GDN tree recurrence SMEM staging (`warp_id < T_V`), and (7) tree-aware speculative PLE prefetch (`q4_ple_spec_build_rids_tree`, `want_ple_spec`).

#### 1. 40L Target Verify Component Breakdown (`TOT`, Baseline vs `v0.7.0`)

| Batch x `T_v` (`M`) | Baseline `TOT` | **`v0.7.0` `TOT`** | Delta | Key Component Shifts (`Baseline -> v0.7.0`, ms) |
|---|---:|---:|---:|---|
| **`1x4` (`M=4`)** | `24.01 ms` | **`20.22 ms`** | **`-15.8%`** | `HC81 3.09->2.91`, `GDN30 5.94->5.68 [ro 0.67->0.49]`, `QSA10 2.37->2.22 [attn 0.62->0.37]`, `MoE40 9.12->5.97` |
| **`1x8` (`M=8`)** | `28.11 ms` | **`26.96 ms`** | **`-4.1%`** | `GDN30 6.71->5.98 [ro 1.22->0.79]`, `QSA10 2.89->2.28 [attn 1.08->0.43]` |
| **`2x4` (`M=8`)** | `30.27 ms` | **`28.09 ms`** | **`-7.2%`** | `GDN30 6.58->6.11 [ro 1.16->0.79]`, `QSA10 2.85->2.19 [attn 1.06->0.37]`, `MoE40 14.67->13.73` |
| **`3x4` (`M=12`, native `B=3`)** | `41.85 ms` | **`33.15 ms`** | **`-20.8%`** | `HC81 3.41->2.94`, `GDN30 11.35->6.83 [ro 1.62->1.08]`, `QSA10 4.76->2.56 [attn 1.64->0.55]`, `MoE40 18.73->17.30` |
| **`4x4` (`M=16`)** | `39.40 ms` | **`35.34 ms`** | **`-10.3%`** | `GDN30 8.07->7.39 [ro 2.11->1.43]`, `QSA10 4.42->2.59 [attn 2.48->0.57]`, `MoE40 19.94->18.52` |
| **`4x8` (`M=32`)** | `55.58 ms` | **`46.24 ms`** | **`-16.8%`** | `HC81 6.32->4.41 [di 4.04->2.22]`, `GDN30 10.96->9.19 [ro 4.08->2.35]`, `QSA10 6.65->3.18 [attn 4.33->0.77]`, `MoE40 27.80->25.69` |

#### 2. Live 40L DFlash2 Tree End-to-End (`B=1..4`, Native `B=3`)

| Batch x `T_v` | Wall (`Base -> v0.7.0`) | Agg Throughput (`Base -> v0.7.0`) | Per-Stream (`per_req`) | Notes (`gpu_sum`, `spec_prefetched`, `acc`) |
|---|---:|---:|---:|---|
| **`1x4`** | `29.00 -> 27.96 ms` | `99.1` -> **`102.8 tok/s`** (**`+3.7%`**) | `102.8 tok/s` | `acc=1.88`, `draft 3.55->2.81 ms`, `vpost 22.91->22.50 ms`, `gpu_sum 27.19->26.02 ms`, `spec_prefetched=2,304` |
| **`1x8`** | `34.02 -> 33.82 ms` | `88.2` -> **`88.7 tok/s`** | `88.7 tok/s` | `acc=2.00`, `draft 2.96->2.88 ms`, `spec_prefetched=2,304` |
| **`2x4`** | `35.96 -> 35.10 ms` | `166.8` -> **`167.4 tok/s`** | `83.4 -> 83.7 tok/s` | `acc 2.00->1.94`, `vpost 30.97->29.31 ms`, `gpu_sum 35.61->33.76 ms`, `spec_prefetched=3,456` |
| **`3x4` (Native `B=3`)** | *(prev `4x4` `47.38 ms`)* -> **`41.15 ms`** | **`233.9 tok/s`** | **`78.0 tok/s`** | Native `B=3` (no `B=4` padding): `acc=2.21`, `draft=3.88`, `vpre=0.95`, `vpost=36.20`, `gpu_sum=41.40 ms`, `spec_prefetched=3,456` |
| **`4x4`** | `47.38 -> 45.74 ms` | `266.5` -> **`287.0 tok/s`** (**`+7.7%`**) | `66.6` -> **`71.7 tok/s`** | `acc 2.16->2.28`, `vpost 40.28->39.19 ms`, `gpu_sum 45.96->44.57 ms`, `spec_prefetched=6,912` |
| **`4x8`** | `64.71 -> 61.61 ms` | `233.7` -> **`251.6 tok/s`** (**`+7.7%`**) | `58.4` -> **`62.9 tok/s`** | `acc 2.78->2.88`, `vpost 53.93->51.37 ms`, `gpu_sum 60.37->57.54 ms`, `spec_prefetched=9,216` |

Verification & correctness hardening: `226/226` `sm_121a` kernels (`224` in `get_kernel_sources()` + `2` in `quant_sm121.py`) compile at `0B/0B` PTXAS spills; `scripts/eval_gb10.py --mode static` PASS (`hygiene_total=0`, `25/25` audited, `max_regs=102`); **46/46** core unit tests (`test_m0_qwen4.py`, `test_dflash2_qwen4.py`, `test_server_qwen4.py`, `test_batch_multiway_qwen4.py`) and **68/68** tests across all 8 offline/synthetic suites PASS (`0` skipped); `PLE mincore_pages = 0` (`spec_prefetched_total = 27,648`). Release correctness & service-cost fixes include: flushing buffered pre-`<think>` text under `stop` conditions before entering `in_think` + `finish()`; enforcing `min_p <= 1.0` across all 6 CPU, C (`q4_filtered_topk_probs`), and CUDA (`df2_filter_top16`, `df2_filter_row`) sampling paths; windowed/lazy per-slot mRoPE updates (`512`-row initial tail, `2048`-row lazy growth, dirty high-water mark reset); raising default prefix checkpoint cap to `6.0 GiB` with `capture_limit_bytes` SSD-tier accounting; post-decode `_slot_last_hyper_x` invalidation across all decode paths; multimodal checkpoint `rope_delta` + tail mRoPE persistence; `generate_batch_greedy` per-slot `max_context` deactivation + `generate_mtp` tail fallback; and PLE prefetch timeout isolation, mid-block thinking-temperature switching, and fatal worker exit handling (`fae90ee`).

### I. `v0.8.0` Lossless DFlash2 Drafter TC Attention, Zero-Sync GPU Chaining & Small-M HC81 Acceleration

Measured apples-to-apples on the full 40-layer model (`Blackfrost-AI/Cyber-Frost-35B` packed NVFP4/MXFP8 + `RadixArk/Qwen4-35B-A3B-Dflash2`, `FP16` KV, `max_context=4096`, `tinygrad 166777c`, `PLE mincore_pages = 0`) relative to `v0.7.0` (`f5fe674`), combining: (1) causal DFlash2 `blk_eff = d_eff + 1` block truncation (`dflash2_qwen4.py`), (2) Shared-KV BF16 Tensor Core DFlash2 Attention (`_DFLASH2_ATTN_TC_PART_TMPL`), (3) zero-sync GPU `draft_graph -> vpre` chaining (`chain_vpre_dst` + `_ev_draft_done` + `vpre_already_launched`, with `sync_commit` `cancel_spec_prefetch()` cleanup), (4) `17 <= M <= 32` BF16 `xn` + `up_mix w=8,tc=8` for `KT == 8` (`bf16x_qwen4.py`, keeping `M <= 16` FP32 `xn` untouched), (5) prefill fused `cuda_router_topk_xbf16`, and (6) Tree `{4, 8}` adaptive `T_v` threshold recalibration. Cold-DRAM `B=1` verify (`M <= 8`) intentionally retains `m_fp32_max = 8` / `m_tc_min = 9` so `B=1 == T_v=4 == T_v=8` preserves `0-ULP` bit-exact FP32 parity.

#### 1. 40L DFlash2 5-Layer Attention (`ctx=1024`) & Interleaved Cold-DRAM CUDA Graph Microbenchmarks

| Component / Shape | `v0.7.0` Latency | **`v0.8.0` Latency** | Speedup / Delta | Notes |
|---|---:|---:|---:|---|
| **Drafter 5L Attn `1x4`** (`blk 8->4`) | `0.262 ms` | **`0.082 ms`** | **`3.2x`** | Causal `blk_eff=4` + `_DFLASH2_ATTN_TC_PART_TMPL` (`regs=168, 0B/0B`) |
| **Drafter 5L Attn `1x8`** (`blk=8`) | `0.258 ms` | **`0.082 ms`** | **`3.1x`** | Shared-KV BF16 TC Tensor Core attention |
| **Drafter 5L Attn `3x4`** (`blk 8->4`) | `0.440 ms` | **`0.102 ms`** | **`4.3x`** | `S=3, blk_eff=4, ch=12` |
| **Drafter 5L Attn `4x4`** (`blk 8->4`) | `0.594 ms` | **`0.110 ms`** | **`5.4x`** | `S=4, blk_eff=4, ch=12` |
| **Drafter 5L Attn `4x8`** (`blk=8`) | `0.593 ms` | **`0.115 ms`** | **`5.2x`** | `S=4, blk_eff=8, ch=12` |
| **Cold 40L `80-HC` `M=32`** (`SimpleCUDAGraph`) | `5.361 ms` | **`4.279 ms`** | **`+25.3%`** (`-1.083 ms`) | `cuda_grouped_rmsnorm_bf16` + `BF16 xn` + `up_mix w=8,tc=8` (`KT==8`) |
| **Prefill `1024` (`chunk=1024`)** | `307.47 ms` | **`306.87 ms`** | **`+0.2%`** | `cuda_router_topk_xbf16` (`3,330.4 -> 3,336.9 tok/s`, `0-ULP`) |

#### 2. Live 40L DFlash2 Tree Greedy End-to-End (`v0.7.0` vs `v0.8.0`)

| Batch x `T_v` | Wall (`v0.7.0 -> v0.8.0`) | Agg Throughput (`v0.7.0 -> v0.8.0`) | Delta | Notes (`avg_acc`, `PLE mincore_pages=0`) |
|---|---:|---:|---:|---|
| **`1x4`** | `31.47 -> 29.09 ms` | `96.92` -> **`104.85 tok/s`** | **`+8.2%`** | `draft 5.01->3.15 ms`, `vpre+ple 3.10->1.88 ms`, `acc 2.05->2.05` (exact `B=1` parity) |
| **`1x8`** | `34.12 -> 33.97 ms` | `111.37` -> **`111.88 tok/s`** | **`+0.5%`** | `vpre+ple 1.95->1.47 ms`, `acc 2.80->2.80` (exact `B=1` parity) |
| **`2x4`** | `36.37 -> 35.51 ms` | `157.40` -> **`161.94 tok/s`** | **`+2.9%`** | `draft 3.96->3.30 ms`, `acc 1.863->1.875` |
| **`3x4`** | `42.20 -> 42.33 ms` | `177.15` -> **`177.76 tok/s`** | **`+0.3%`** | `acc 1.492->1.508`, `ple_hits=5,042` |
| **`4x4`** | `45.35 -> 45.17 ms` | `223.84` -> **`228.59 tok/s`** | **`+2.1%`** | `draft 4.70->4.51 ms`, `acc 1.538->1.581` |
| **`4x8`** | `60.01 -> 60.10 ms` | `237.06` -> **`245.01 tok/s`** | **`+3.4%`** | `HC81 4.39->4.03 ms`, `acc 2.556->2.681`, `ple_hits=13,758` |

Verification: **239/239** `sm_121a` kernels (`test_m0_qwen4.py`) compile at **`0B/0B`** PTXAS spills; `scripts/eval_gb10.py --mode static` PASS (`hygiene_total=0`, `25/25` audited, `max_regs=102`); **47/47** core tests and **70/70** across all 8 offline/synthetic suites PASS (`0` skipped); `PLE mincore_pages = 0`.

### J. `v0.9.0` Opt-In GPU-Resident PLE, Ring-Buffer Conv1D State & Direct GGUF Compatibility

`v0.9.0` delivers three opt-in/structural packages plus entry-point and converter hardening while keeping NVMe `O_DIRECT` + `io_uring` as the default PLE path so large-context batched serving (`256K` `B=4`) preserves `~62 GiB` available unified memory:

1. **Opt-In GPU-Resident PLE (`--ple-resident`, `PLE_RESIDENT=1`)**: Loads the entire quantized PLE table into GPU device memory via `O_DIRECT` chunked reads (`ple_mincore_pages = 0`), executes `cuda_ple_resident_gather` inside CUDA Graphs with zero-sync GPU chaining, and shares the resident path across `generate_greedy()` (1-token and multi-token prompts), `generate_dflash2()` (block and tree verify), `run_qwen4.py`, `server_qwen4.py`, and `serve.sh` (`ple_resident` reported in `/health`).
2. **Ring-Buffer `conv1d` State (`R=16` GDN `D=1`, `R=32` PLE `D=3`)**: Adds 10 `conv1d_ring_*` kernels across decode, verify, tree verify, prefill, and `tree_commit` while keeping all legacy `conv1d` kernels intact and preserving canonical `(s_len, C)` `PrefixCheckpoint` capture/restore compatibility (`test_conv_ring_qwen4.py`: `3/3` PASS).
3. **Direct Streaming GGUF Conversion (`pack_qwen4.py --gguf`) & Offline Numerical Oracle**: Streams local GGUF v2/v3 checkpoints directly into `sm_121a` shards (`--ple-fmt nvfp4|mxfp8|bf16`, `--tokenizer-dir`, `--allow-missing-tokenizer`), adding PR `#19722` fused weight names, PR `#19530` NVFP4 type 40, `_untile_gdn_v_heads` tiled-to-grouped GDN V-head untiling, atomic `.staging` swap with rollback on interrupted re-packs, NextN/MTP `blk.{num_layers}.*` / `.nextn.*` export, formal `qwen4exp.attention.recurrent_layers` slicing, and fail-fast `tiktoken.model` validation (`test_gguf_oracle_qwen4.py`: `5/5` PASS on both `tinygrad 166777c` and pinned `requirements.txt` `bbb064c`, 7-step logits cosine `0.9974–0.9986` vs upstream `Transformer.from_gguf`, MXFP8 vs BF16 PLE cosine `0.999953–0.999981`).

#### 1. Live 40L Default NVMe (`O_DIRECT`) vs `--ple-resident` (`Blackfrost-AI/Cyber-Frost-35B`, `max_context=2048`)

| Mode / Shape | Default NVMe (`O_DIRECT`) | **`--ple-resident`** | Delta | Notes (`PLE mincore_pages=0`) |
|---|---:|---:|---:|---|
| **`decode_b1`** | `18.53 ms` (`54.11 tok/s`) | **`17.95 ms` (`55.33 tok/s`)** | **`+2.3%`** | CUDA Graphs captured; greedy 1-tok & 2-tok exact match |
| **`decode_b4`** | `25.95 ms` (`153.04 tok/s`) | **`25.81 ms` (`153.58 tok/s`)** | **`+0.4%`** | Batched decode (`B=4`) |
| **`blk_1x4`** | `27.65 ms` (`108.30 tok/s`) | **`26.76 ms` (`109.54 tok/s`)** | **`+1.1%`** | DFlash2 block verify (`B=1, T_v=4`) |
| **`blk_1x8`** | `33.81 ms` (`133.89 tok/s`) | **`32.61 ms` (`136.31 tok/s`)** | **`+1.8%`** | DFlash2 block verify (`B=1, T_v=8`) |
| **`blk_4x8`** | `41.00 ms` (`465.48 tok/s`) | **`40.38 ms` (`475.98 tok/s`)** | **`+2.3%`** | DFlash2 block verify (`B=4, T_v=8`) |
| **`tree_1x4`** | `26.81 ms` (`115.57 tok/s`) | **`26.55 ms` (`116.45 tok/s`)** | **`+0.8%`** | DFlash2 tree verify (`B=1, T_v=4`) |
| **`tree_4x4`** | **`32.76 ms` (`383.75 tok/s`)** | `33.37 ms` (`361.02 tok/s`) | `-5.9%` | DRAM contention favors NVMe `O_DIRECT` + `io_uring` default |
| **`tree_4x8`** | `41.28 ms` (**`366.52 tok/s`**) | `41.01 ms` (`360.71 tok/s`) | `-1.6%` | DRAM contention favors NVMe `O_DIRECT` + `io_uring` default |

40L CLI entry-point parity (`generate_greedy` 1-token and 2-token prompts, `generate_dflash2` block and tree): exact token match between default NVMe `O_DIRECT` and `--ple-resident` (`ple_mincore_pages = 0`). 40L `PrefixCheckpoint` ring-wraparound parity at `pos=33` (crossing `R=16` GDN and `R=32` PLE): `ckpt_bytes == est_bytes == 66,890,240`, 4-step decode `max_abs_diff = 0.0` (`0-ULP`) on both NVMe default and `--ple-resident`.

Verification: **256/256** `sm_121a` kernels (`test_m0_qwen4.py`) compile at **`0B/0B`** PTXAS spills; `scripts/eval_gb10.py --mode static` PASS (`hygiene_total=0`, `25/25` audited, `max_regs=102`); **47/47** core tests and **82/82** across all 11 offline/synthetic suites PASS (`0` skipped, including `test_m0_qwen4.py` with `QWEN4_MODEL_DIR`); `test_gguf_oracle_qwen4.py` (`5/5`) also PASS on pinned `tinygrad@bbb064c`; `PLE mincore_pages = 0`.

### K. `v0.10.0` Native `sm_121a` MXFP8 Routed MoE, Prefill Striped Quant/Down, Lossless Context Copy DFlash2 & Thinking Token Budget

`v0.10.0` adds native `sm_121a` MXFP8 routed MoE execution (`pack_qwen4.py --expert-fmt mxfp8`, `MXFP8ExpertStack` in `model_qwen4.py`), accelerates MXFP8 prefill MoE with fused Gate+Up+SiLU quantization (`cuda_mxfp8_moe_grouped_tc_gu_q`) and `S=4` column-striped Down (`cuda_mxfp8_moe_grouped_tc_down_wsum_striped`), ships lossless Context Copy speculation inside DFlash2 Tree (`ContextCopyIndex`, Mode A linear copy bypass + Mode B 4+4 Hybrid Tree grafting, `has_q=2` GPU isolation, `--no-context-copy` / `CONTEXT_COPY=0`), and adds thinking token budget control (`--default-max-thinking-tokens`, `DEFAULT_MAX_THINKING_TOKENS`, per-request `"max_thinking_tokens"`), resident PLE batch MTP, and an atomic GGUF publish lock.

#### 1. Isolated `TinyJit` CUDA Graph MXFP8 Prefill MoE A/B (`M=1024, E=256, K=8, D=2048, I=512, tile_m=64`, 30 interleaved iters)

| Kernel Schedule | Mean Latency (`max_abs_diff = 0.0`) | Delta vs Baseline | Notes |
|---|---:|---:|---|
| Baseline Unstriped (`old_full`) | `7.9362 ms` | — | Unfused activation quant + unstriped down |
| Fused `gu_q` + Unstriped Down (`guq_dnold`) | `7.7458 ms` | `-0.1904 ms/L` (`+2.46%`) | `cuda_mxfp8_moe_grouped_tc_gu_q` (`UE8M0`/`E4M3` quant) |
| **Fused `gu_q` + Striped `S=4` Down (`guq_s4`, shipped)** | **`7.7310 ms`** | **`-0.2052 ms/L` (`+2.59%`, `1.0265x`)** | Projected `-8.21 ms / 40L`; wired at `S=4` in prefill CUDA Graph |
| Fused `gu_q` + Striped `S=8` Down (`guq_s8`) | `7.7924 ms` | `-0.1438 ms/L` (`+1.84%`) | `S=4` outperforms `S=8` under L2 working-set fit |

#### 2. Live `:8892` 40L MXFP8 + DFlash2 Tree (`PLE mincore_pages=0`, `mem_avail = 58.37 GiB`) A/B & Verbatim Context-Copy Probe

| Workload | Before (`1e19bab` baseline) | After (`v0.10.0` live `:8892`) | Delta / Context-Copy Telemetry |
|---|---|---|---|
| **`prefill_4k_temp0`** (`7,290 -> 16` toks) | TTFT `3.3777 s`, decode `70.02 tok/s` | **TTFT `3.3304 s`, decode `70.15 tok/s`** | **`-47.3 ms` TTFT** (`S=4` striped MXFP8 prefill MoE) |
| **`code_edit_temp0`** (`170` prompt toks) | `256` comp, `2.8594 s`, `102.08 tok/s` | **`250` comp, `2.7255 s`, `106.58 tok/s`** | **`+4.4%` decode rate**, `-133.9 ms` wall |
| **`code_edit_temp1`** (`170` prompt, `temp=1.0`) | `236` comp, `118.89 tok/s` | `256` comp, `99.78 tok/s` | Sampling variance across thinking length; 3-run `/health` delta: `dflash2_steps=126` (`avg_accepted=3.135`), `bypass=31`, `hybrid=5`, `context_copy_accepted=197` (`37.7%` of `522` toks) |
| **Verbatim Code Copy (`401 -> 347`, `thinking=off`, `temp=0.0`)** | — | **`189.62 tok/s`** (`ttft=0.4506 s`, `total=2.2753 s`) | `42/45` bypass steps (`tv8=45`), `281/347` (**`81.0%`**) context-copy accepted |
| **Verbatim Code Copy (`401 -> 347`, `thinking=off`, `temp=1.0, top_p=0.95, top_k=20`)** | — | **`189.21 tok/s`** (`ttft=0.0271 s`, `total=1.8557 s`) | `42/45` bypass steps (`tv8=45`), `281/347` (**`81.0%`**) context-copy accepted |

Verification: **266/266** `sm_121a` kernels (`test_m0_qwen4.py`: `264` main + `2` quant) compile at **`0B/0B`** PTXAS spills; `scripts/eval_gb10.py --mode static` PASS (`hygiene_total=0`, `25/25` audited, `max_regs=102`); **52/52** core tests and **94/94** across all **14** offline/synthetic suites PASS (`0` skipped; `test_parity_real_qwen4.py` omitted while `:8892` service is live); `test_context_copy_dflash2_qwen4.py` (`4/4`, `0-ULP` 4L `B=1/B=2`, `<0.015` `max_abs_prob_diff` over 20k draws); `test_mxfp8_moe_qwen4.py` (`5/5`); `test_server_qwen4.py` (`12/12`, incl. thinking cap across all paths); `test_packed_reader_qwen4.py` (`1/1`); `PLE mincore_pages = 0`.

### L. `v0.10.1` Unified QSA `split_k=24`, Checkpoint HTTP Retries & Full MXFP8/NVFP4 40L Parity

`v0.10.1` resolves three full-40-layer parity and download-reliability gaps uncovered when verifying `test_parity_real_qwen4.py` end-to-end across both packed **MXFP8** (`--expert-fmt mxfp8`) and **NVFP4** (`--expert-fmt nvfp4`) checkpoints:

1. **Unified `BT <= 12` QSA `split_k=24` (`cuda_kernels_qwen4.py`)**: `cuda_qsa_flash_attn` and `cuda_qsa_flash_attn_tree` previously dropped `split_k` from `24` (`BT <= 8`) to `6` (`BT = 12`, used by `B=4, T=3` Batched MTP verify). On dense QSA steps (`pos > 24`), that reduction-order shift introduced a 1-ULP rounding difference across online-softmax splits that flipped a top-8 routed MoE expert across 40 layers (degrading `P3_B4` `cos` to `0.9924` MXFP8 / `0.9859` NVFP4 in Gate 2b). Unifying `split_k = 24 if BT <= 12 else 4` (and syncing `bmtp_qsa_fd_s1_bm_t3` / `qsa_fd_s1_nvfp4_bm_t4` in `get_kernel_sources()` to `SPLIT_K=24`) restores exact `0.0 ULP` parity across `B=1/2/3/4` (`iso_cos >= 1.000000`, `vs_B1_GEMV min_cos = 1.000000` on both 40L MXFP8 and NVFP4), verified with `compute-sanitizer --tool memcheck` (`0` errors) and regression test `test_09_dense_qsa_b4_mtp_0ulp_parity` (`test_batch_multiway_qwen4.py`). Isolated `B=4, T=3` QSA latency (50 iters on GB10): `ctx=64` `1.353 -> 1.367 ms`, **`ctx=1024` `1.647 -> 1.343 ms`** (`+22.6%`), and `ctx=2048` `1.351 -> 1.351 ms`.
2. **Bounded HTTP Range Retries (`checkpoint.py`)**: Added `_call_with_http_retry` (`5` attempts with exponential backoff on transient `URLError`/`HTTPException`/`TimeoutError`/HTTP `{408, 429, 500, 502, 503, 504}` and short reads; fail-fast on non-transient `4xx` such as `404`) across `read_file_bytes` and `read_range`, covered by `test_checkpoint_http_range_retries_transient_and_fails_fast_on_404` (`test_packed_reader_qwen4.py`).
3. **Scoped MXFP8 W8A8 vs W8A32 Near-Tie Top-2 Check (`test_parity_real_qwen4.py`)**: On `EN_math`, MXFP8 W8A8 prefill (`E4M3` activations on dense + routed MoE) vs W8A32 FP32 decode swaps mutual top-2 near-tie tokens (`dec_margin = 0.7577`, `[16, 18]` vs `[18, 16]`, `top5 = 5/5`, `cos = 0.956693`). `test_02_gate2_full_40l_logits_parity` permits mutual top-2 swaps only for `expert_fmt == "mxfp8"` with `dec_margin < 1.0` and `top5 == 5/5`, while keeping NVFP4 and `dec_margin >= 1.0` on strict `top1_pf == top1_dec`.

#### Long-Context Overthinking & Repetition Stress Re-Test (`4K–195K`, `14` Turns `S0–S3`, `B=2` Concurrent, `:8892`)

Evaluated on the live `v0.10.1` `:8892` service (`Official MXFP8 + Context Copy + DFlash2 Tree`, `MAX_BATCH=2`, `cap=10250`, `temp=1.0, top_p=0.95, top_k=20`, `PLE mincore_pages = 0`) across `low` (live production default) and explicit `high` against the `2026-12-09` baselines:

| Arm | Effort | Turns | Reason Loop | Content Loop | Any Loop | Forced Cap (`10,250`) | Empty Content | Mean / Median / Max Think | Recall (Content / Any) | Mean Decode tok/s (`S0–S3`) | Live `/health` Delta (`PLE mincore=0`) |
|---|---|---:|---:|---:|---:|---:|---:|---|---:|---:|---|
| `q4_df2` (baseline `2026-12-09`) | NVFP4 `high` | 14 | 2/14 | 1/14 | 3/14 | 1/14 | 0/14 | `5195.4` / `5000.5` / `10252` | `100.0%` / `100.0%` | `77.51` | Isolated `:8895` (`Tree`, no Context Copy) |
| `q4_mxfp8_df2` (pre-`v0.10.0`) | MXFP8 `high` | 14 | 0/14 | 1/14 | 1/14 | 7/14 | 0/14 | `7206.3` / `7659.5` / `10253` | `83.3%` / `83.3%` | `64.37` | Pre-`v0.10.0` `:8892` (`Tree`, no Context Copy) |
| **`v0101_mxfp8_low` (`v0.10.1` live default)** | **MXFP8 `low`** | **14** | **0/14** | **0/14** | **0/14** | **0/14** | **0/14** | **`2081.4` / `1642.0` / `4951`** | **`100.0%` / `100.0%`** | **`57.19`** (`62.5–70.5` `B=1`, `18.9–43.1` `B=2`) | `1467.42s`, `16` reqs (incl. `S4`), `df2=29,001`, `cc_bypass=3,280`, `cc_hybrid=2,848`, `cc_acc=6,817`, `forced=0` |
| **`v0101_mxfp8_high` (`v0.10.1` explicit)** | **MXFP8 `high`** | **14** | **0/14** | **0/14** | **0/14** | **5/14** | **0/14** | **`6951.0` / `7914.5` / `10250`** | **`100.0%` / `100.0%`** | **`60.05`** (`63.9–71.4` `B=1`, `32.6–47.3` `B=2`) | `2514.04s`, `14` reqs, `df2=58,008`, `cc_bypass=9,042`, `cc_hybrid=6,981`, `cc_acc=21,078`, `forced=5` |

Verification: **266/266** `sm_121a` kernels (`test_m0_qwen4.py`: `264` main + `2` quant) compile at **`0B/0B`** PTXAS spills; `scripts/eval_gb10.py --mode static` PASS (`hygiene_total=0`, `25/25` audited, `max_regs=102`); **53/53** core tests and **96/96** across all **14** offline/synthetic suites PASS (`0` skipped: `test_m0_qwen4` `10/10`, `test_model_qwen4` `1/1`, `test_mtp_qwen4` `3/3`, `test_batch_multiway_qwen4` `9/9`, `test_dflash2_qwen4` `18/18`, `test_server_qwen4` `12/12`, `test_hibana_ideas_qwen4` `10/10`, `test_vision_qwen4` `10/10`, `test_ple_resident_qwen4` `4/4`, `test_conv_ring_qwen4` `3/3`, `test_gguf_oracle_qwen4` `5/5`, `test_mxfp8_moe_qwen4` `5/5`, `test_context_copy_dflash2_qwen4` `4/4`, `test_packed_reader_qwen4` `2/2`); **3/3** MXFP8 (`345.122s`) and **3/3** NVFP4 (`295.448s`) real 40L `test_parity_real_qwen4.py` PASS (`0` skipped) and Gate 3 (`verify_bf16_ref_40l.py`) PASS on both formats (Section 6); `PLE mincore_pages = 0`.

### M. `v0.11.0` V2 Register-Weight MXFP8 MoE Prefill/Verify, Hardened Context Copy & NVMe PLE

`v0.11.0` delivers three targeted throughput and reliability upgrades across the live MXFP8 + DFlash2 Tree stack on GB10 (`sm_121a`):

1. **V2 Register-Weight MXFP8 Prefill MoE (`K_STEP=128`, `TILE_M in {64, 128}`, `stripes=8`)**: Replaces shared-memory weight staging in `_MXFP8_MOE_GROUPED_TC_GU_Q_V2_TMPL` (`N_TILE=64`, `K_STEP=128`, `126–128` regs, `0B/0B` spills) and `_MXFP8_MOE_GROUPED_TC_DOWN_V2_TMPL` (`N_TILE=128`, `K_STEP=128`, `128` regs, `0B/0B` spills) with `ldg_nc_evict_v8` register weight loads + 4-shuffle in-warp `mxfp8_transpose_4x4_lanes` + 1 barrier per `K=128` chunk, wiring `tile_m=128` (`M >= 512`) and `stripes=8` (`(D // 8) % 128 == 0`) in `model_qwen4.py`. Isolated `@TinyJit` `M=1024, E=256, K=8, D=2048, I=512` CUDA Graph benchmark (`0-ULP` bit-exact vs unfused reference):
   - **Skewed routing** (`act_e=219`, `710.4 MB` active weights, `tiles 288->244`): `gu_q 4.193 -> 2.268 ms` (`t64=2.201 ms`, `215.2 GB/s`), `dn_st8 + wsum 2.505 -> 1.564 ms`, **full MoE layer `7.003 -> 4.066 ms` (`-41.9%`, `1.72x`, `174.7 GB/s`)**.
   - **Near-uniform routing** (`act_e=256`, `830.5 MB` active weights, `tiles 268->256`): `gu_q = 2.524 ms` (`219.4 GB/s`), **full MoE layer `t128_st8 = 4.547 ms` (`182.6 GB/s`)** vs `t128_st4 = 4.616 ms` vs `t64_st4 = 5.001 ms` (and vs pre-V2 `~7.73 ms/L`).
2. **64-Lane `ITERS=1` `R=2` MXFP8 Verify MoE (`compact_gu_silu` V2)**: Isolated profiling showed `cuda_mxfp8_moe_compact_down` (`R=4`) already saturates GB10 DRAM (`243–258.6 GB/s` @ `M=4..16`) and `cuda_moe_weighted_sum_add` adds `0–4 us/layer`, whereas `compact_gu_silu` (`R=1`, `32`-lane `ITERS=2`, `168` regs) bottlenecked skewed verify batches. Switching `1024 < I <= 2048` (`32 < NB <= 64`) to `_MXFP8_MOE_COMPACT_GU_SILU_V2_64L_R2_TMPL` (`256` threads = 4 × 64-lane groups, `TB=2/1` token reuse, `179` regs, `10,240B` smem, **`0B/0B` spills**, **`0-ULP` bit-exact** across `M=1..32` vs `gate_up_silu`) cuts isolated latency on `compact_gu_silu`:
   - **Uniform routing**: `M=4 0.280 -> 0.279 ms` (`+0.5%`), `M=8 0.527 -> 0.527 ms` (`-0.1%`), `M=16 0.953 -> 0.893 ms` (**`+6.3%`**, `242.1 GB/s`), `M=32 1.524 -> 1.410 ms` (**`+7.5%`**, `233.2 GB/s`).
   - **Skewed routing**: `M=4 0.239 -> 0.235 ms` (`+1.4%`), `M=8 0.426 -> 0.418 ms` (`+2.0%`), `M=16 0.683 -> 0.631 ms` (**`+7.7%`**, `212.6 GB/s`), `M=32 1.106 -> 0.920 ms` (**`+16.8%`**, `171.6 GB/s`).
3. **Hardened Context Copy, Server Knobs, `--ple-dir` NVMe Offload & Drafter A/B**:
   - Upgraded `ContextCopyIndex` (`model_qwen4.py`) from 3-gram/`max_bucket=8` to 6-gram/`max_bucket=16`, `min_match=10` + `len(cont)>=4`, all-slot `nv==cur_tv-1` gating on `B>=2` (removing dead Mode B hybrid grafting & `context_copy_hybrid_*` counters), bounded `max_window=32768`; added `--max-reasoning-effort`, `--prefill-decode-steps`, `--ple-dir` / `PLE_DIR` (with `ple_bin_path` resolved against `--ple-dir`), and fixed SIGTERM worker pool hang / `--no-warmup` pool termination.
   - Live `:8892` cold-cache drafter A/B on `MXFP8 + MAX_BATCH=2` (`P1..P7`): `bf16 + bf16x` changed `B=1` decode avg `-0.37%` (non-copy `-0.39%`) and `B=2` avg `-8.75%` (`P6 -3.55%`, `P7 -13.96%`) vs `mxfp8 + nvfp4`, confirming `DFLASH2_FMT=mxfp8` + `DRAFT_LM_HEAD=nvfp4` remains the optimal default.

#### Live `:8892` Before (`Arm A`: V1 + USB PLE) vs After (`Post-Opt`: V2 MoE + Local NVMe `--ple-dir` + 32 GB SSD + `PREFILL_DECODE_STEPS=2`)

Cold prefix cache after clean restart (`MAX_BATCH=2`, `DFLASH2_FMT=mxfp8`, `DRAFT_LM_HEAD=nvfp4`, `CONTEXT_COPY=1`, `PLE mincore_pages=0`, `mem_avail_gib=56.98`):

| Workload | Metric | `Arm A` (V1 + USB PLE) | `Post-Opt` (V2 + NVMe + PDS=2) | Delta | `Avg Acc A -> P` / Greedy Parity |
|---|---|---:|---:|---:|---|
| **`P5_long8k_reason_t1`** (`8,949` tok) | `prefill_s` | `4.63 s` | **`3.39 s`** | **`-26.64%`** | TTFT |
| **`P5_long8k_reason_t1`** (`8,949` tok) | `pf_tok/s` | `1,934.7` | **`2,637.1`** | **`+36.31%`** | Cold `8,949` tok |
| `P1_code_greedy` (`T=0`, `off`) | `dec_tps` | `127.52` | **`132.66`** | **`+4.03%`** | `4.47 -> 4.47` / **EXACT** |
| `P2_zhtw_reason_t1` (`T=1.0`, `low`) | `dec_tps` | `66.90` | **`69.71`** | **`+4.20%`** | `1.37 -> 1.37` / `T=1.0` |
| `P3_code_edit_t0` (`T=0`, `low`) | `dec_tps` | `191.46` | **`194.71`** | **`+1.70%`** | `6.88 -> 6.88` / **EXACT** |
| `P4_verbatim_copy_off` (`T=0`, `off`) | `dec_tps` | `195.87` | **`199.26`** | **`+1.73%`** | `6.96 -> 6.96` / **EXACT** |
| `P5_long8k_reason_t1` (`T=1.0`, `low`) | `dec_tps` | `165.12` | **`167.40`** | **`+1.38%`** | `6.17 -> 6.17` / `T=1.0` |
| `P6_b2_mixed` (`B=2`, `T=0`, `off`) | `agg_tps` | `107.08` | **`112.98`** | **`+5.51%`** | `2.93 -> 2.93` / **EXACT** |
| `P7_b2_dual_reason_t1` (`B=2`, `T=1.0`) | `agg_tps` | `94.15` | **`99.86`** | **`+6.06%`** | `1.30 -> 1.30` / `T=1.0` |

Verification (after final `.py`/`.sh` edits): **269/269** `sm_121a` kernels (`test_m0_qwen4.TestM0Qwen4.test_02_sm121a_zero_spill_audit`: `71.806s`) compile at **`0B/0B`** PTXAS spills; `scripts/eval_gb10.py --mode static` PASS (`hygiene_total=0`, `25/25` audited, `max_regs=102`); `test_mxfp8_moe_qwen4.py` (`5/5`, `97.181s`, incl. Qwen4-dim `tile_m=128` 0-ULP parity & `t128` spill audits) PASS; `test_server_qwen4.py` (`14/14`, `143.804s`) PASS; `test_context_copy_dflash2_qwen4.py` (`5/5`, `77.727s`) & `test_dflash2_qwen4.py` (`18/18`, `88.254s`) passed on `3bf4dac`; real 40L parity (`test_parity_real_qwen4.py` `3/3` MXFP8 & NVFP4 + Gate 3) verified at `v0.10.1` (`cfcd268`) plus live `:8892` 40L `P1..P7` greedy `EXACT` parity and `PLE mincore_pages = 0` after all `v0.11.0` edits.

### N. `v0.11.1` Lossless Dynamic DFlash2 Tree, Non-Qwen4 MXFP8 Guard & Full 40L Offline MXFP8 Parity

`v0.11.1` resolves three code-audit findings on `v0.11.0` and closes the full 40-layer offline MXFP8 parity gate against unquantized HF BF16:

1. **Lossless Dynamic DFlash2 Tree Verification (`_DFLASH2_ACCEPT_TREE_TMPL` & `_verify_dflash2_tree_step`)**:
   - **Root Cause**: `_DFLASH2_TREE_SELECT_TMPL` chooses tree topology dynamically using `fail_prob[u] * max_unused_q[u]`, making chain-vs-branch dependent on sampled draft tokens (`x_{d+1}`). Applying Sun et al. Joint Block Verification (`is_chain` shortcut) conditioned on that dynamic outcome violated the martingale/coupling prerequisite and skewed accepted marginals (Monte Carlo TVD: `T_V=4` step-0 `0.0309`, `T_V=8` step-1 `0.0344`, adversarial peaked distribution `-8.41%` / `+7.00%`).
   - **Fix**: Removed the `is_chain` shortcut and its oversized shared arrays from `_DFLASH2_ACCEPT_TREE_TMPL` in `cuda_kernels_qwen4.py` (`df2_accept_tree_*` shared memory reduced to `928B` at `47–80` regs, `0B/0B` spills) and removed the matching `if len(ch_list) == 1:` shortcut in `_verify_dflash2_tree_step` (`model_qwen4.py`), keeping sequential SpecInfer/Sequoia residual verification + bonus-token child matching across dynamic trees while leaving fixed-chain `cuda_dflash2_accept_block` untouched (`diffs <= 0.0017`). Dynamic tree TVD drops to noise floor: `T_V=4` step-0 `0.0309 -> 0.0033`, `T_V=8` step-1 `0.0344 -> 0.0028` (`avg_acc 1.570 -> 1.660`), adversarial case `<0.006`. Added regression test `test_15b_tree_peaked_dynamic_topology_step0_step1_unbiased` (`test_dflash2_qwen4.py`).
2. **Non-Qwen4 MXFP8 Prefill `tile_m=128 + stripes=4` Guard & Dead Helper Cleanup**:
   - Added `and (tile_m <= 64 or (D // 4) % 128 == 0)` to `_moe_forward_mxfp8` `stripes = 4` dispatch (`model_qwen4.py`) so non-Qwen4 dimensions (`D in {256, 768, 1280, 1792}` at `M >= 512, I % 128 == 0`) fall back cleanly to unstriped V2 `cuda_mxfp8_moe_grouped_tc_down(..., tile_m=128)`. Added `test_02c_prefill_tile128_d256_unstriped_dispatch_parity` (`test_mxfp8_moe_qwen4.py`).
   - Deleted `14` duplicate dead lines (`dot_e4m3_4_init` / `dot_e4m3_4_acc`) accidentally pasted into `_NVFP4_SEP_DOT_HW` (`cuda_kernels_qwen4.py`), preserving the live copy in `_MXFP8_DOT_HELPER`.
   - Wired `QWEN4_PLE_DIR` (`PLE_DIR`) into `test_parity_real_qwen4.py` so real 40-layer parity runs against internal NVMe PLE with `mincore_pages=0`.

#### Live `:8892` `v0.11.0` (`post_opt_arm`) vs `v0.11.1` (Lossless Dynamic Tree, Same Server Stack)

Clean `:8892` restart (`MAX_BATCH=2`, `PREFILL_DECODE_STEPS=2`, `DFLASH2_FMT=mxfp8`, `DRAFT_LM_HEAD=nvfp4`, internal NVMe `PLE_DIR`, `32 GB` SSD, `PLE mincore_pages=0`, `mem_avail_gib=53.56`):

| Workload | Metric | `v0.11.0` | **`v0.11.1`** | Delta | `Avg Acc` / Parity |
|---|---|---:|---:|---:|---|
| **`P5_long8k_reason_t1`** (`8,949` tok) | `pf_tok/s` | `2,637.1` | **`2,664.7`** | **`+1.05%`** | Cold `8,949` tok (`+37.73%` vs `Arm A` `1,934.7`) |
| `P1_code_greedy` (`T=0`, `off`) | `dec_tps` | `132.66` | `131.79` | `-0.66%` | `4.47 -> 4.47` / **EXACT** |
| **`P2_zhtw_reason_t1`** (`T=1.0`, `low`) | `dec_tps` | `69.71` | **`76.60`** | **`+9.88%`** | `1.37 -> 1.78` / `T=1.0` |
| `P3_code_edit_t0` (`T=0`, `low`) | `dec_tps` | `194.71` | `193.94` | `-0.40%` | `6.88 -> 6.88` / **EXACT** |
| `P4_verbatim_copy_off` (`T=0`, `off`) | `dec_tps` | `199.26` | `198.47` | `-0.40%` | `6.96 -> 6.96` / **EXACT** |
| `P5_long8k_reason_t1` (`T=1.0`, `low`) | `dec_tps` | `167.40` | `166.55` | `-0.51%` | `6.17 -> 6.18` / `T=1.0` |
| `P6_b2_mixed` (`B=2`, `T=0`, `off`) | `agg_tps` | `112.98` | `110.50` | `-2.20%` | `2.93 -> 2.93` / **EXACT** |
| `P7_b2_dual_reason_t1` (`B=2`, `T=1.0`) | `agg_tps` | `99.86` | `96.35` | `-3.51%` | `1.30 -> 1.28` / `T=1.0` |

> Live multi-chunk `8,635`-token stress test (`T=0`, `900` generated tokens): `cold == warm == b2_interleaved` (`PREFILL_DECODE_STEPS=2`) `== b2_both_cc` (`1,984` chars bit-identical; `df2_acc = 6.282` `B=1` / `6.055–6.224` `B=2`).

Verification (after final `v0.11.1` `.py` edits): **269/269** `sm_121a` kernels (`test_m0_qwen4.TestM0Qwen4.test_02_sm121a_zero_spill_audit`) compile at **`0B/0B`** PTXAS spills (`df2_accept_tree_*` `47–80` regs, `928B` smem); `scripts/eval_gb10.py --mode static` PASS (`hygiene_total=0`, `25/25` audited, `max_regs=102`); `test_dflash2_qwen4.py` (**19/19**) + `test_context_copy_dflash2_qwen4.py` (**5/5**) = **24/24** PASS (`315.7s`); `test_mxfp8_moe_qwen4.py` (**6/6**) PASS; synthetic `E=256, K=8, D=2048, I=512` V2 MXFP8 MoE (`compact_gu_silu` `M=4/8/16/32` & prefill `t128+st8` `M=1024`) `0-ULP` (`max_abs=0.000e+00`) and sparse QSA `tr_union` (`pos=5500/6103`, `B=2, T=8`) `<= 1.79e-6` vs `B=1` / `<= 3.92e-4` vs FP32; **full 40-layer offline real MXFP8 parity (`test_parity_real_qwen4.py` with `QWEN4_PLE_DIR`) PASS `3/3` (`393.0s`)** — Gate 1 (`cos >= 0.9991`, `PLE mincore_pages=0`), Gate 2 (Graph vs Eager `max_abs=0.000e+00`, `B=1 vs MTP 1.000000` `16/16`), Gate 2b (`84/84` EXACT, `80/80 + 2/2` Top-64 EXACT, PrefixCache `pos=3322 max_abs=0.0`, plus cached HF BF16 Gate 3 reference `cos 0.9938 / KL 0.0131`). Baseline references: `test_server_qwen4.py` (`14/14`, `143.804s` on `v0.11.0` `15f12c5`), `99/99` across 14 offline/synthetic suites (`3bf4dac`), and NVFP4 40L parity `3/3` (`v0.10.1` `cfcd268`).

### O. `v0.12.0` Per-Layer Mixed MXFP8-NVFP4 MoE (`L0..L13` MXFP8, `L14..L39` NVFP4)

Promotes first-class per-layer mixed precision for 256-expert routed MoE so the quality-critical early layers retain native **MXFP8** precision (`L0..L13`) while the remaining depth (`L14..L39`) uses compact **NVFP4** weights — cutting `9.14 GiB` vs full MXFP8 (`26.269 GiB` GPU weights across 23 shards) and recovering NVFP4-class decode throughput inside the same captured 40-layer CUDA Graph:

1. **40-Layer Sensitivity Sweep & Pareto Selection (`sweep_mixed_moe_40l.py` -> `mixed_moe_sensitivity_40l.json`, `779.76 s`)**:
   - Single-layer NVFP4 replacement across all 40 layers proved quantization sensitivity is strongly front-loaded by layer depth rather than QSA vs GDN attention type (`L00..L13` multi-prompt `mp_mean_kl = 0.01297–0.01843`, led by `L02=0.01843`, `L01=0.01766`, `L06=0.01713`, `L05=0.01701`, `L04=0.01700`, `L00=0.01688`, tapering smoothly down to `L26..L39` `0.00090–0.00402`).

| Recipe | MXFP8 Layers | Saved vs Full MXFP8 | Multi-Prompt `top1_agree` | Multi-Prompt `KL` vs MXFP8 | Gate 3 `B=1` `cos` / `KL` | Gate 3 11-Pos `mean_cos` / `mean_KL` |
|---|---|---:|---:|---:|---:|---:|
| `all_nvfp4` | `0` (none) | `14.06 GiB` | `93.44%` | `0.05096` | `0.989777` / `0.0300` | `0.980671` / `0.1909` |
| `mp_top8` | `0–7` | `11.25 GiB` | `95.00%` | `0.03053` | `0.988558` / `0.0280` | `0.982135` / `0.0728` |
| `mp_top12` | `0–9,11–12` | `9.84 GiB` | `96.88%` | `0.02482` | `0.989816` / `0.0309` | `0.983057` / `0.0887` |
| `heur_fl_qsa_k13` | `0,1,all_qsa,38,39` | `9.49 GiB` | `93.75%` | `0.02822` | `0.988817` / `0.0185` | `0.980500` / `0.1556` |
| **`mp_top14` (selected)** | **`0–13`** (`14` MX / `26` NV) | **`9.14 GiB`** | **`96.25%`** | **`0.02367`** | **`0.991952` / `0.0220`** | **`0.984338` / `0.0432`** |
| `mp_top16` | `0–15` | `8.44 GiB` | `97.19%` | `0.02317` | `0.989639` / `0.0263` | `0.985530` / `0.1039` |
| `mp_top20` | `0–19` | `7.03 GiB` | `95.94%` | `0.01533` | `0.990845` / `0.0289` | `0.985444` / `0.1092` |

2. **Packer, Runtime Detection & Parity Tooling (`pack_qwen4.py`, `model_qwen4.py`, `verify_bf16_ref_40l.py`, `test_parity_real_qwen4.py`)**:
   - `pack_qwen4.py`: Adds `parse_layer_spec` / `_resolve_mxfp8_layer_set`, `--expert-fmt mixed`, `--mxfp8-layers <spec>`, lossless packed shard remixing (`pack_mixed_from_packed` via `--mix-from-mxfp8` + `--mix-from-nvfp4`), GGUF (`--gguf`) & HF mixed packing, and `--skip-ple`. Remixed standalone zero-symlink `qwen4-35b-a3b-mixed-l0l13/packed` (`76.6 s`, `23` shards, `1,578` tensors, `26.269 GiB` GPU weights, `0` symlinks, `expert_fmt="mixed(14mxfp8/26nvfp4)"`), verified **1,578/1,578 tensors** plus config/tokenizer/`visual.safetensors` **bit-exact** via pure-CPU SHA-256 against the symlink prototype.
   - `model_qwen4.py`: `Qwen4TinygradModel.expert_fmt` inspects loaded `lyr.moe.gate_exps` across all 40 layers, reporting `"mixed(14mxfp8/26nvfp4)"` while preserving `"mxfp8"` / `"nvfp4"` on uniform models.
   - `verify_bf16_ref_40l.py`: Adds `--ple-dir` (`PLE_DIR`) for decoupled internal NVMe PLE parity runs (`mincore_pages=0`); `test_parity_real_qwen4.py` updates Gate 2 W8A8-vs-W8A32 near-tie tolerance to match `m.expert_fmt.startswith("mixed(")`.

#### Live `:8892` `v0.11.1` (Full MXFP8) vs `v0.12.0` (`Mixed L0..L13` MXFP8+NVFP4, Same Server Stack)

Clean `:8892` restart (`MAX_BATCH=2`, `PREFILL_DECODE_STEPS=2`, `DFLASH2_FMT=mxfp8`, `DRAFT_LM_HEAD=nvfp4`, internal NVMe `PLE_DIR`, `PLE mincore_pages=0`; `MemAvail`: `53.56 GiB` Full MXFP8 -> `58.93->57.69 GiB` Mixed):

| Workload | Metric | `v0.11.1` (Full MXFP8) | **`v0.12.0` (Mixed `L0..L13`)** | Delta | `Avg Acc` (`v0.11.1 -> v0.12.0`) |
|---|---|---:|---:|---:|---|
| **`P5_long8k_reason_t1`** (`8,949` tok) | `pf_tok/s` | `2,664.7` | **`2,901.2`** | **`+8.88%`** | Cold `8,949` tok (`mincore=0`) |
| **`P1_code_greedy`** (`T=0`, `off`) | `dec_tps` | `131.79` | **`169.18`** | **`+28.37%`** | `4.47 -> 5.08` |
| **`P2_zhtw_reason_t1`** (`T=1.0`, `low`) | `dec_tps` | `76.60` | **`80.42`** | **`+4.99%`** | `1.37–1.78 -> 1.43` (`T=1.0`) |
| **`P3_code_edit_t0`** (`T=0`, `low`) | `dec_tps` | `193.94` | **`224.04`** | **`+15.52%`** | `6.88 -> 6.80` |
| **`P4_verbatim_copy_off`** (`T=0`, `off`) | `dec_tps` | `198.47` | **`231.60`** | **`+16.69%`** | `6.96 -> 6.96` |
| **`P5_long8k_reason_t1`** (`T=1.0`, `low`) | `dec_tps` | `166.55` | **`178.36`** | **`+7.09%`** | `6.18 -> 5.49` (`T=1.0`) |
| **`P6_b2_mixed`** (`B=2`, `T=0`, `off`) | `agg_tps` | `110.50` | **`138.75`** | **`+25.57%`** | `a=5.15, b=2.57` |
| **`P7_b2_dual_reason_t1`** (`B=2`, `T=1.0`) | `agg_tps` | `96.35` | **`118.23`** | **`+22.71%`** | `a=1.49, b=1.33` (`T=1.0`) |

> **14-Turn Long-Context Overthinking & Repetition Stress Test (`4K–195K`)**:
> - `mixed_low`: **`0/14`** reason loops, **`0/14`** content loops, **`1/14`** forced caps (`max_think=10,251`, `mean_think=2,150.5`), `0/14` empty, **`100.0%/100.0%` recall**, **`70.31 tok/s`** mean decode (**`+22.9%`** vs `v0.10.1` Full MXFP8 `low` `57.19 tok/s`).
> - `mixed_high`: **`100.0%/100.0%` recall**, **`75.90 tok/s`** mean decode, `6/14` forced caps (`mean_think=7,652.3`), `3/14` any-loop flags (`2/14` reason, `1/14` content, `0` consecutive b64 repeats) — confirming `DEFAULT_REASONING_EFFORT=low` stays optimal on Mixed `L0..L13`.

Offline, Parity & Needlefish Verification (`v0.12.0`): **269/269** `sm_121a` kernels (`0B/0B` PTXAS spills); `scripts/eval_gb10.py --mode static` PASS (`hygiene_total=0`, `25/25`, `max_regs=102`); `test_mxfp8_moe_qwen4.py` (**7/7**, `2,045.9s`, incl. new `test_06_mixed_per_layer_moe_pack_remix_and_graph_parity`), `test_packed_reader_qwen4.py` (**2/2**), and `test_server_qwen4.py` (**14/14**, `211.9s`) PASS (`0` skipped); **40-layer Mixed `L0..L13` Gate 3 (`verify_bf16_ref_40l.py --reuse-cache`, `53s`) & Parity (`test_parity_real_qwen4.py`, `304.083s`) PASS `3/3`** (Gate 1 `L0 GDN 0.999707 / MoE 0.999672 / PLE 0.999993 / L3 QSA 0.999153`, Gate 2 Graph vs Eager `0.000e+00`, `EN_math`/`PY_code` strict `top1=True`, `16/16` MTP exact, Gate 2b `81/81` batched MTP exact, `80/80 + 2/2` Top-64 exact, PrefixCache `rest_pf KL=0.0171 / rest_dec KL=0.0166`, `pos=3322 max_abs=0.0`, `PLE mincore=0`); and **`public87 low-x3` (`261` draws)** reaches **`83.06%`** recall (`152/183`, **`+4.37 pp`** over pooled Full MXFP8 `low` `78.69%`), **`0.00%` FP (`0/75`)**, **`91.53%` Balanced**, **`91.19%` Verdict Match**, **`61.37 tok/s`** weighted decode, and `PLE mincore=0` (see [Section 7](#7-needlefish-public87-end-to-end-agent-evaluation)).

---

## 3. M2.5 Speculative Verify Scaling (`T=1` vs `T=4`) & MTP `K` Sweep

### A. 40-Layer CUDA Graph Pure GPU Time: `T=1` vs `T=4`

| Component | `T=1` | `T=4` (Pre-M2.5) | **`T=4` (M2.5)** | `T=4 / T=1` | Optimization |
|---|---:|---:|---:|---:|---|
| `81x HC_pre` (`bf16x`) | `3.38 ms` | `5.54 ms` | **`3.41 ms`** | **`1.01x`** | Extended `bf16x_hc_down_inj` to `1 <= M <= 8` |
| `30x GDN` (`MXFP8`) | `6.55 ms` | `14.21 ms` | **`7.07 ms`** | **`1.08x`** | Zero-smem 256B-coalesced exact-FP32 `smallm_fp32` |
| `10x QSA` (`MXFP8`) | `1.50 ms` | `3.78 ms` | **`1.64 ms`** | **`1.09x`** | Same (`~200 GB/s`, `1.03–1.05x` vs `M=1`) |
| `40x MoE` (`NVFP4`) | `4.49 ms` | `14.66 ms` (old grp) | **`6.86 ms`** (`ung=8.77 ms`) | **`1.53x`** | Compact active-expert scheduler `grid_y = min(E, M*K)` |
| `1x lm_head` (`bf16x`) | `3.26 ms` | `3.22 ms` | **`3.35 ms`** | **`1.03x`** | Native 12-bit lossless `bf16x` GEMM |
| **40L Total GPU** | **`19.19 ms`** | `39.39 ms` (`2.08x`) | **`22.33 ms`** | **`1.16x`** | Saves **`17.06 ms`** (**`1.76x`** verify speedup) |

### B. Built-in Hybrid MTP `K = 2, 3, 4, 5` Sweep (`32K`, `verify_moe=grouped`, `draft_lm_head=nvfp4`)

| Prompt | `K=2` (`T_v=3`) | `K=3` (`T_v=4`) | `K=4` (`T_v=5`) | `K=5` (`T_v=6`) | Official CLI `K=2` (Post-Tier 1) |
|---|---:|---:|---:|---:|---:|
| `EN_math` | **`99.81 tok/s`** (`1.80/2`) | `83.42 tok/s` (`1.80/3`) | `78.92 tok/s` (`2.33/4`) | `75.17 tok/s` (`2.33/5`) | **`88.40 tok/s`** (`1.50/2`) |
| `PY_code` | **`97.59 tok/s`** (`1.69/2`) | `92.42 tok/s` (`2.03/3`) | `83.75 tok/s` (`2.27/4`) | `73.72 tok/s` (`2.00/5`) | **`95.32 tok/s`** (`1.69/2`) |
| `ZHTW_dgx` | **`79.51 tok/s`** (`1.19/2`) | `70.38 tok/s` (`1.29/3`) | `56.01 tok/s` (`1.13/4`) | `56.49 tok/s` (`1.29/5`) | **`79.40 tok/s`** (`1.21/2`) |
| `THINK_dice` (`low`) | `80.99 tok/s` (`1.24/2`) | **`81.28 tok/s`** (`1.66/3`) | `70.70 tok/s` (`1.60/4`) | `66.29 tok/s` (`1.63/5`) | **`87.32 tok/s`** (`1.38/2`) |
| `Steady 128-tok` | **`70.98 tok/s`** (`0.95/2`) | `64.14 tok/s` (`1.13/3`) | `60.18 tok/s` (`1.23/4`) | `44.60 tok/s` (`0.84/5`) | **`68.79 tok/s`** (`0.90/2`) |
| **5-Prompt Average** | **`85.78 tok/s`** (`27.5 ms`) | `78.33 tok/s` (`32.2 ms`) | `69.91 tok/s` (`37.4 ms`) | `63.25 tok/s` (`40.2 ms`) | **`83.85 tok/s`** (`PLE mincore=0`) |

---

## 4. Pure-TinyGrad DFlash2 & Multi-Way Batched DFlash2

Drafter checkpoint: [`RadixArk/Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) (`5` layers, `block_size=8`, MXFP8 weights, NVFP4 draft LM head). Target verification achieves **0-ULP bit-exact parity across `B=1 == T_v=4 == T_v=8`**.

### A. Inside-Graph 40-Layer GPU Step Breakdown (`B=1`)

| Phase | GPU Time | Notes |
|---|---:|---|
| 5-Layer `draft_graph` (total) | **`2.931 ms`** | Includes NVFP4 draft LM head (`1.369 ms` / `209.1 GB/s`) |
| Target tap `ingest` | **`0.179 ms`** | Conv + context KV ring ingestion |
| 30-Layer `gdn_commit` | **`0.663 ms`** | Compact in-place commit of accepted steps only |
| 40-Layer Target Verify (`T_v=8`) | **`27.016 ms`** | Full step GPU total: **`30.789 ms`** |
| 40-Layer Target Verify (`T_v=4`) | **`23.052 ms`** | Full step GPU total: **`26.825 ms`** |

### B. Single-Stream CLI Throughput (`4K` Warm & `32K` 5-Prompt Suite)

| Prompt | `4K` Warm CLI (`adaptive_tv`) | `32K` CLI (`fixed8`) | `32K` CLI (`adaptive_tv`) | Lossless Exact Parity vs `B=1` |
|---|---:|---:|---:|---|
| `PY_code` | **`187.3 tok/s`** (`AL=6.33`) | **`176.0 tok/s`** | `172.6 tok/s` | **0-ULP bit-exact `96/96`** |
| `THINK_dice` | — | **`147.2 tok/s`** | `144.6 tok/s` | **0-ULP bit-exact `256/256`** |
| `EN_math` | **`110.1 tok/s`** | `71.2 tok/s` | **`72.1 tok/s`** | Exact greedy parity |
| `ZHTW_dgx` | **`67.9 tok/s`** | `58.9 tok/s` | **`66.8 tok/s`** | Exact greedy parity |
| `Steady` | — | `51.6 tok/s` | **`57.8 tok/s`** | Exact greedy parity |

### C. Multi-Way Batched DFlash2 HTTP Server (`server_qwen4.py --dflash2`, 40L Live Warm)

| Concurrency & Mode | Combined Decode | Wall-Clock Throughput | Per-Stream Breakdown & Key Kernels |
|---|---:|---:|---|
| **`B=1`** (`adaptive T_v in {4, 8}`, 0-ULP) | **`180.3 tok/s`** | — | `PY_code`: `180.3 tok/s`, `avg_acc = 5.53 / 7` |
| **`B=2`** (`T_v=4, M=8`, **0-ULP bit-exact vs `B=1`**) | **`187.3 tok/s`** | `153.3 tok/s` | `100.2 + 87.1 tok/s`; stays in exact-FP32 `M <= 12` regime |
| **`B=4`** (`T_v=4, M=16`, mixed 4-prompt HTTP) | **`167.4 tok/s`** | `125.7 tok/s` | `PY_code 50.6`, `THINK_dice 50.8`, `EN_math 43.3`, `ZHTW_dgx 22.7`; `PLE mincore_pages = 0` |
| **`B=4` v4 Zero-Loss** (`T_v=4 / T_v=8`, 40L warm, `temp=0.6`) | **`177.9 / 151.5 tok/s`** | `55.64 / 76.55 ms/step` | `4x4`: `64.78 -> 55.64 ms/step` (`44.48 tok/s/stream`); `4x8`: `87.42 -> 76.55 ms/step` (`37.89 tok/s/stream`); `10x` QSA radix top-K @ `pos=4096`: `1.84 -> 0.10 ms`; 2-bank deferred GDN commit `2.38 -> 0.00 ms`; `26/26` new kernels `0B/0B` spills; `B=1` 0-ULP bit-exact |
| **`B=4` v6 Zero-Loss + Device-Accept** (`fp16` KV, `32K`, 40L warm, `temp=0.6`) | **`217.40 / 190.07 tok/s`** (`fast`: `207.35 / 184.61`) | **`46.46 / 62.21 ms/step`** | `4x4`: `-1.66 ms/step` vs host (`48.12 -> 46.46`, `ingest_ms: 0.06 -> 0.0`, `avg_acc=1.525` vs host `218.72 @ 1.631`); `4x8`: `-1.55 ms/step` (`63.76 -> 62.21`); `B=1 vs B=4` `nontie_min_cos = 0.999977`; `B=1` 0-ULP `130.38 tok/s`; `50k L1=0.0200`; `memcheck` `0 errors` |
| **`B=4` v6 Opt-In NVFP4 KV** (`--kv-format nvfp4`, `32K`, 40L warm, `temp=0.6`) | **`223.85 / 207.79 tok/s`** | `49.14 / 64.37 ms/step` | **`3.56x` KV cache compression** (`167.8 -> 47.2 MB` @ `B=2, 4K`); `acc=1.750 / 2.344`; `B=1 vs B=4` parity `[0.999409, 0.999947, 0.989656, 0.999977]`; 4 real prompts `8/8` `top1`; 4-bit KV noise (`cos=0.9516, kl=0.193` on sensitive prompt) keeps lossless `fp16` as default |

---

## 5. Long-Context (`256K` & Native `1M`), Multi-Way `2M` KV Scaling & HTTP Server

### A. Full-Window Cold Prefill, NIAH Recall & High-Position Decode (`PLE mincore = 0`)

| Window Configuration | Cold Prefill Length | Mean Prefill Speed (Elapsed) | NIAH Exact Recall (8-Digit Key) | High-Position Steady Decode | Post-Run `MemAvail` |
|---|---:|---:|---|---|---:|
| **`256K` (`262,144`, primary baseline)** | `262,016 tok` | **`1,951.5 tok/s`** (`134.3s`) | **`3/3 PASS`** (0% / 50% / 98% depth) | **`45.12 tok/s`** (`pos=262,112`, `step=22.16 ms`) | `50.5 GiB` |
| **`B=4` Heterogeneous (`256K` slots)** | `[16K, 32K, 64K, 128K]` (`240K` KV) | **`2,103.3 tok/s`** (`116.8s`) | **`4/4 PASS`** (4 depths concurrently) | **`122.24 tok/s`** (`30.56/stream`, `step=32.72 ms`) | `35.3 GiB` |
| **Native `1M` (`1,048,576`, `v0.6.0`)** | `1,047,552 tok` | **`2,831.5 tok/s`** (`369.96s`) | **`PASS`** (`1%..97%` hard 61-file multi-needle & 4-ver revision chain) | **`42.99 tok/s`** pure (`23.22 ms`) / **`79.07 tok/s`** DFlash2 Tree (`pos=1M`) | `42.56 GiB` (live `:8892` idle) |

### B. Multi-Way `B=1..8 x 256K` Concurrency Scaling (`run_qwen4.py --max-context 262144 --bench-batch 1,2,4,8`)

Each slot pre-allocates full `256K` lossless FP16 KV (`B=8` allocates `2M` total KV tokens) and runs `128`-token burst decode:

| Batch & MoE Dispatch | Total KV | Aggregate Decode | Per-Stream | Step Latency (PLE / GPU) | Graph Nodes (pre / post) | Post-Run `MemAvail` | 40L Parity vs `B=1` |
|---|---:|---:|---:|---|---|---:|---|
| **`B=1 x 256K`** (`fused_down_wsum`) | `256K` | **`51.27 tok/s`** | `51.27 tok/s` | `19.50 ms` (`0.65 / 18.81 ms`) | `20 / 708` | `52.50 GiB` | REF |
| **`B=2 x 256K`** (`fused_down_wsum`) | `512K` | **`87.91 tok/s`** (warm `91.76`) | `43.95 tok/s` | `22.75 ms` (`0.81 / 21.89 ms`) | `20 / 708` | `47.71 GiB` | Token-exact |
| **`B=4 x 256K`** (`fused_down_wsum`) | `1M` | **`131.75 tok/s`** (warm `135.20`) | `32.94 tok/s` | `30.36 ms` (`1.55 / 28.73 ms`) | `20 / 708` | `37.30 GiB` | **`4/4` 100% token-exact** |
| **`B=8 x 256K`** (`compact_grouped`) | **`2M`** | **`192.08 tok/s`** | `24.01 tok/s` | `41.65 ms` (`2.67 / 38.90 ms`) | `22 / 786` | **`16.24 GiB`** | Token-exact (`PLE mincore=0`) |

> Hybrid MoE dispatch is empirically tuned on real 40L workloads: `1 <= M <= 4` uses fused single-kernel `cuda_nvfp4_moe_down_wsum_t1` (`1.6 ms` faster and `120` fewer graph nodes than `compact_grouped`); `5 <= M <= 16` switches to `compact_grouped` to exploit cross-request expert sharing (`3.02 ms` faster at `B=8`, lifting `168.95 -> 192.08 tok/s`), paired with fused zero-smem `cuda_mxfp8_gate_up_silu_smallm_fp32` (removing 40 shared-expert `silu_mul` launches).

### C. OpenAI HTTP Server (`server_qwen4.py`) Batched MTP & Prefix Cache Metrics

| Feature / Benchmark | Measured 40-Layer Result |
|---|---|
| Cold startup + 7 CUDA Graphs warmup (`prefill` / `decode_b1` / `decode_compact {2,4}` / `batch_mtp {1,2,4}`) | **`61s` ready**, `MemAvail = 30.0 GiB`, `PLE mincore = 0` |
| 40L Batched MTP (`K=2`) steady throughput | `B=1`: **`74.7 tok/s`**; `B=2`: **`134.3 tok/s`** (`67.2/stream`); `B=4`: **`144.6 tok/s`** (`36.2/stream`, `avg_acc=1.28`) |
| 40L Compact `B=2` Decode Graph (non-contiguous slots `[1,3]`, MTP fallback) | **`92.1 tok/s`** (`46.1/stream`) |
| `PrefixCheckpointCache` (`32 MiB` pinned host staging, `pos=2290 mod4=2`, `113.9 MiB`) | `capture` median **`30.7 ms`** (warm **`9.5 ms`**, **`17.7x–57x`** faster than pageable `~542 ms`); `restore` median **`17.2 ms`**; GPU state **`max_abs = 0.0`**; Turn 2 prefill **`3.87x`** faster (`1.192s -> 0.308s`), 15/15 MTP tokens identical |
| Deterministic QSA Radix Top-K (`pos=3322 > 2048`, repeated 2x) | `prefill_max_abs = 0.000e+00`, `decode_6steps_max_abs = 0.000e+00`, `7/7` tokens exact, `racecheck` **0 hazards**, `PLE mincore = 0` |
| 256-Token Radix Prefix Cache + `O_DIRECT` SSD Tier (`prefix_radix.py`, 40L `fp16` & `nvfp4`) | 256-token chunk deduplication across multi-turn branches; CRC32 integrity; `O_DIRECT` SSD spill/restore `resident_page_count = 0` (`mincore=0`); post-restore decode `max_abs = 0.0` for both `fp16` and `nvfp4` KV |

---

## 6. Real-Checkpoint Parity Gates (`verify_bf16_ref_40l.py` + `test_parity_real_qwen4.py`, `v0.10.1` Verified on MXFP8 & NVFP4)

### Gate 1: Single-Layer Packed Engine vs Raw HF BF16 HTTP Range Pure-NumPy FP64 Reference (`8` `EN_math` Tokens)

| Layer / Operator | MXFP8 Packed | NVFP4 Packed | Status |
|---|---|---|---|
| `embed_tokens` (8 rows HTTP Range) | `max_abs = 0.0` (bit-exact) | `max_abs = 0.0` (bit-exact) | PASS |
| Layer 0 GDN (`16k32v GROUP=2`, MXFP8 vs HF BF16) | `cos = 0.999707` | `cos = 0.999707` | PASS (`>= 0.998`) |
| Layer 0 MoE Router (`256E top-8`) | Isolated `8.6174e-07` (`8.00/8.0`); chained `cos = 0.999999` (`7.75/8.0`) | `>= 0.999` | PASS |
| Layer 0 MoE + HC full output (`48` active experts vs HF BF16) | `moe_cos = 0.999672`, `full_L0_cos = 0.999712` | `moe_cos = 0.998288`, `full_L0_cos = 0.998875` | PASS (`>= 0.995`) |
| Layer 1 PLE (`O_DIRECT` MXFP8 vs 128 HF BF16 rows + `D=3` conv1d) | `cos = 0.999993`, `mincore_pages = 0` | `cos = 0.999993`, `mincore_pages = 0` | PASS (`>= 0.998`) |
| Layer 3 QSA (`16q2kv D=256`) + Indexer (`4Q/1K D=128 CR=4`) + HC | `qsa = 0.999153`, `idx_blk = 0.999839`, `attn_blk = 0.999975` | `qsa = 0.999153`, `idx_blk = 0.999839`, `attn_blk = 0.999975` | PASS (`>= 0.998`) |

### Gate 2: Full 40-Layer `248,320`-Vocab Logits & Token Parity (Contract A)

| Comparison | MXFP8 (`EN_math` / `PY_code`) | NVFP4 (`EN_math` / `PY_code`) | Status |
|---|---|---|---|
| **40L `B=1` CUDA Graph vs `B=1` Eager** (12 toks) | `cos = 1.0`, `max_abs = 0.0`, `argmax = True` | `cos = 1.0`, `max_abs = 0.0`, `argmax = True` | PASS |
| **40L Prefill (`chunk=1024`) vs `B=1` Decode** | `EN_math`: `cos = 0.956693` (`dec_margin = 0.7577`, mutual top-2 `[16,18]`/`[18,16]`, `top5 = 5/5`); `PY_code`: `cos = 0.960735`, `top1 = True (71093/71093)`, `top5 = 4/5` | `EN_math`: `cos = 0.972617`, `top1 = True (16/16)`, `top5 = 5/5`; `PY_code`: `cos = 0.982663`, `top1 = True (71093/71093)`, `top5 = 5/5` | PASS |
| **40L `B=1` Decode vs `MTP(K=2, grouped)` Verify** | `EN_math` & `PY_code`: `step0 cos = 1.000000`, `max_abs = 0.0`, `tokens = 16/16` (`n_acc0 = 2`) | `EN_math` & `PY_code`: `step0 cos = 1.000000`, `max_abs = 0.0`, `tokens = 16/16` (`n_acc0 = 1, 2`) | PASS |

### Gate 2b: Full 40-Layer Batched MTP, Compact `B=2`, GPU Top-64 & Prefix Cache (`v0.10.1` Unified `split_k=24`)

| Check | MXFP8 40-Layer Measurement | NVFP4 40-Layer Measurement | Status |
|---|---|---|---|
| **Batched MTP non-contiguous transitions** (`B=1/2/3/4`, 13 snapshots + rollback) | vs isolated `B=1` MTP: **`84/84` exact**, **`iso_cos >= 1.000000`**; vs `B=1` GEMV: `min_cos = 1.000000 (13/13)`; post-rollback: `min_cos = 1.000000 (4/4)` | vs isolated `B=1` MTP: **`79/79` exact**, **`iso_cos >= 1.000000`**; vs `B=1` GEMV: `min_cos = 1.000000 (13/13)`; post-rollback: `min_cos = 1.000000 (4/4)` | PASS |
| **Compact `B=2` Decode (`batch_meta`, slots `[1,3]`)** | `cos = (1.000000, 1.000000)`, `top1 = 2/2` | `cos = (1.000000, 1.000000)`, `top1 = 2/2` | PASS |
| **GPU Top-64 Sampling vs Full 248,320-Vocab FP32** | `80/80` Compact Decode + `2/2` Batched MTP **100% bit-exact** | `80/80` Compact Decode + `2/2` Batched MTP **100% bit-exact** | PASS |
| **PrefixCheckpointCache Restore + Suffix vs 40L HF BF16** (`split=7/11`) | Restore+Prefill: `cos = 0.993099, KL = 0.0232, top1 = True`; Restore+Decode: `cos = 0.993843, KL = 0.0131, top1 = True` (cold/restore `max_abs = 0.0`) | Restore+Prefill: `cos = 0.988598, KL = 0.0401, top1 = True`; Restore+Decode: `cos = 0.989582, KL = 0.0320, top1 = True` (cold/restore `max_abs = 0.0`) | PASS |
| **PrefixCheckpointCache Long Context (`pos=3322`)** | All 11 GPU states `max_abs = 0.0`, MTP `9/9` exact, `PLE mincore = 0` | All 11 GPU states `max_abs = 0.0`, MTP `9/9` exact, `PLE mincore = 0` | PASS |

> **`v0.12.0` Mixed `L0..L13` (`MXFP8` `L0..L13` + `NVFP4` `L14..L39`) Gates 1/2/2b (`3/3` PASS, `304.083s`, `PLE mincore = 0`)**: Gate 1 (`L0 GDN 0.999707`, `L0 MoE 0.999672`, `L1 PLE 0.999993`, `L3 QSA 0.999153`), Gate 2 (Graph vs Eager `max_abs=0.000e+00`, `EN_math` `16/16` & `PY_code` `71093/71093` strict `top1=True`, `16/16` MTP exact), Gate 2b (`81/81` batched MTP exact, `80/80 + 2/2` GPU Top-64 exact, PrefixCache vs HF BF16 `rest_pf KL=0.0171 / rest_dec KL=0.0166`, `pos=3322 max_abs=0.0`).

### Gate 3: Independent 40-Layer Streaming Unquantized HF BF16 Reference (`verify_bf16_ref_40l.py`)

Streams full unquantized 40-layer BF16 weights from Hugging Face via 16-thread HTTP Range (`13.807 GiB` streamed, independent router selection per layer) on `"The answer to 17 * 23 is"` (`T=11`):

| Format & Comparison | `cos` (final pos) | `KL` (final pos) | `top1` | `top5` / `top10` | All-11-Pos `cos` & Telemetry |
|---|---:|---:|---|---|---|
| **MXFP8 `B=1` vs 40L HF BF16** | **`0.992686`** | **`0.0134`** | **`True`** (`220`) | **`5/5`** / **`10/10`** | Final-position `top10 = 10/10`, `PLE mincore = 0` |
| **MXFP8 Prefill vs 40L HF BF16** | **`0.994265`** | **`0.0213`** | **`True`** (`220`) | **`4/5`** / **`10/10`** | 11-pos mean `cos = 0.990135` (`min = 0.979174`), `mean_KL = 0.0189`, `top1 = 10/11`, `mean_top5 = 4.73/5.0`, `PLE mincore = 0` |
| **NVFP4 `B=1` vs 40L HF BF16** | **`0.989777`** | **`0.0300`** | **`True`** (`220`) | **`5/5`** / **`8/10`** | Final-position `top10 = 8/10`, `PLE mincore = 0` |
| **NVFP4 Prefill vs 40L HF BF16** | **`0.989698`** | **`0.0354`** | **`True`** (`220`) | **`5/5`** / **`8/10`** | 11-pos mean `cos = 0.980671` (`min = 0.961650`), `mean_KL = 0.1909`, `top1 = 7/11`, `mean_top5 = 4.64/5.0`, `PLE mincore = 0` |
| **Mixed `L0..L13` `B=1` vs 40L HF BF16** (`v0.12.0`) | **`0.991952`** | **`0.0220`** | **`True`** (`220`) | **`4/5`** / **`9/10`** | 11-pos `mean_cos = 0.984338` (`min = 0.969390`), `mean_KL = 0.0432`, `top1 = 9/11`, `mean_top5 = 4.45/5.0`, `PLE mincore = 0` |
| **Mixed `L0..L13` Prefill vs 40L HF BF16** (`v0.12.0`) | **`0.990755`** | **`0.0317`** | **`True`** (`220`) | **`5/5`** / **`9/10`** | Final-position `top5 = 5/5`, `top10 = 9/10`, `PLE mincore = 0` |

---

## 7. Needlefish `public87` End-to-End Agent Evaluation

Evaluated end-to-end against the OpenAI HTTP server (`server_qwen4.py`, 4-way concurrency, `256K` context, `PrefixCheckpointCache`, `reasoning_effort=high`, 3 draws per task = `261` draws on the frozen `public87` benchmark):

| Serving Engine (`high-x3`, 4-Way HTTP) | Recall (`T1 / T2 / T3`) | False Positive | Balanced (`score-v2`) | Mean / Median | Wall Time & Server Telemetry |
|---|---:|---:|---:|---:|---|
| **Batched MTP (`K=2`)** (`public87`, 261 draws) | **`86.89%`** (`T1 95.24% / T2 88.89% / T3 79.63%`) | **`0.00%`** (`0/72`) | **`92.86%`** (`CI 88.9%–96.8%`) | **`121.6s` / `100.1s`** | **`2h14m55s`** uninterrupted; `1,385/1,385` reqs, `61.1%` prefix cache hit (`4.68M / 7.65M` prompt toks, `867` hits), `838.7K` completion toks, `mtp_avg_accepted = 1.31`, `length_truncations = 0`, `PLE mincore = 0`, `MemAvail = 53.94 GiB` |
| **Batched DFlash2 (`--dflash2`, v4 zero-loss)** (`public87`, 261 draws) | **`85.25%`** (`T1 90.48% / T2 89.81% / T3 74.07%`) | **`0.00%`** (`0/72`) | **`92.62%`** (`CI 88.8%–96.4%`) | **`100.8s` / `85.6s`** | **`1h49m51s`** uninterrupted (`-25m04s` / `1.23x` vs MTP `K=2`); `1,389/1,389` reqs (`33.71 tok/s` weighted decode), `62.1%` prefix cache hit (`4.80M / 7.73M` prompt toks, `873` hits), `810.3K` completion toks, `dflash2_avg_accepted = 1.567` (`tv4 307,497 / tv8 8,828`), `length_truncations = 0`, `PLE mincore = 0`, `MemAvail = 54.87 GiB` |
| **Batched DFlash2 (`--dflash2`, v5 zero-loss)** (`public87`, 261 draws) | **`85.79%`** (`T1 90.48% / T2 88.89% / T3 77.78%`) | **`0.00%`** (`0/72`) | **`92.90%`** (`CI 89.4%–96.4%`) | **`100.3s` / `73.7s`** | **`1h49m26s`** uninterrupted (`-25m29s` / `1.23x` vs MTP `K=2`); `1,803/1,803` reqs (`37.69 tok/s` weighted decode, `+11.8%` vs v4), `81.3%` prefix cache hit (`15.07M / 18.54M` prompt toks, `1,261` hits), `862.4K` completion toks, `dflash2_avg_accepted = 1.770` (`tv4 228,275 / tv6 69,781 / tv8 14,028`), `length_truncations = 0`, `PLE mincore = 0`, `MemAvail = 51.78 GiB` |

> Extended 93-task reference sweep (`93 x 3 = 279` draws, different prompt hash, Batched MTP `K=2`): Recall `86.77%` (`95.24% / 90.35% / 75.93%`), FP `0.00%` (`0/84`), Balanced `93.39%`, Mean/Median `160.7s / 107.8s`, Wall `3h07m04s` (`1,824/1,824` reqs, `66.1%` prefix cache hit, `length_truncations = 0`, `PLE mincore = 0`).

#### `effort=low` Single-Draw (`low-x1`, 87 draws) MXFP8 + DFlash2 Tree Reference & Variance Note

For rapid iteration on the **MXFP8 + DFlash2 Tree** serving stack, single-draw sweeps (`--effort low --draws 1 --concurrency 4`, `promptHash = e62d0889fc704541`, `pi` runner) exhibit substantially higher per-run stochastic variance (~13 percentage points across identical hardware/weights) than the 261-draw (`x3`) benchmark above:

| Run (`low-x1`, MXFP8 + DFlash2 Tree) | Server Stack | Recall (`T1 / T2 / T3`) | False Positive | `mustFindHitRate` | Mean / Median | Wall Time & Server Telemetry |
|---|---|---:|---:|---:|---:|---|
| **`12-09` (`1e19bab`, `pi 1.8.0`)** | `B=4`, USB PLE | **`86.89%`** (`53/61` gate-R; `85.7% / 91.7% / 77.8%`) | **`0.00%`** (`0/25`) | `88.17%` | `96.0s` | `513` reqs, `comp = 245,857`, `think = 87,751`, `tv4 96,276 / tv8 372` |
| **`v0.11.0` (`fd73357`, `pi 1.9.0`)** | `B=2`, `PDS=2`, NVMe PLE | **`75.41%`** (`46/61` gate-R; `100.0% / 75.0% / 66.7%`) | **`0.00%`** (`0/25`) | `76.34%` | `104.5s` | `invalidJson = 1.15%` (`1/87`; `600s` timeout on `real-pr4-options-not-forwarded`), `verdictMatch = 87.36%`, `0/25` FP |
| **`v0.11.1` (fixed, `pi 1.9.0`)** | `B=2`, `PDS=2`, NVMe PLE | **`73.77%`** (`45/61` gate-R; `100.0% / 75.0% / 61.1%`) | **`0.00%`** (`0/25`) | `74.73%` | **`101.4s` / `86.3s`** | **`37m21s`**; `500/500 finish=stop`, `invalidJson = 0.00%`, `0` errors, **`54.15 tok/s`** weighted decode (`df2_avg_acc = 1.729`, `tv4 72,443 / tv8 8,789`, `cc_bypass = 1,698 / cc_acc = 9,958`), `74.1%` prefix hit, `PLE mincore = 0`, `MemAvail = 46.82 GiB` |

**Controlled 10-Fixture A/B Variance Audit**: Rerunning all 10 fixtures where `12-09` passed and `v0.11.1` missed against the exact same live `v0.11.1` server yielded **`6/10` (`60%`, `comp = 480.0`, `think = 160.2`, `41.0s` mean)** at `concurrency=1` (`dflash2_b1`) and **`7/10` (`70%`, `T3 2/2`, `comp = 501.4`, `think = 190.0`, `113.4s` mean)** at `concurrency=4` (`batch_dflash2_b2`, `PREFILL_DECODE_STEPS=2`), with **`9/10` union pass** (the sole dual miss `real-pr1-gh-cli-missing-repo-flag` also scored `0/3` under `12-06 high-x3`). Combined with sparse QSA `tr_union` (`B=2, T=8` vs `B=1, T=8` `<= 1.79e-6` at `pos=5500/6103`) and 40L offline MXFP8 parity (`3/3` PASS), this confirms no `B=2`/engine regression and motivates keeping `draws=3` (`261` draws) as the primary evaluation standard below.

#### `effort=low` Primary 261-Draw (`low-x3`) Evaluation: Full MXFP8 Pooled vs Mixed `L0..L13` (`v0.12.0`)

| Engine Profile (`effort=low`, `draws=3` / `261` Draws, `pi`) | Recall (`T1 / T2 / T3`) | False Positive | Balanced (`score-v2`) | Verdict / `mustFind` | Mean / Median | Wall Time & Server Telemetry |
|---|---|---:|---:|---|---:|---|
| **Full MXFP8 Pooled (`3x87 = 261` draws)** (`12-09` + `v0.11.0` + `v0.11.1`) | **`78.69%`** (`144/183`, CI `72.2–84.0%`; `95.24% / 80.56% / 68.52%`) | **`0.00%`** (`0/75`) | **`89.34%`** | `verdict = 86.21%` (`225/261`), `mustFind = 78.11%` (`157/201` item-weighted; `79.75%` 3-run mean) | `100.6s` | Combined 3x87 (`invJson = 0.38%`, `1/261` `600s` timeout) |
| **`v0.12.0` Mixed `L0..L13` (`low-x3`, `261` draws, `pi 1.9.0`)** (`B=2`, `PDS=2`, NVMe PLE, DFlash2 Tree) | **`83.06%`** (`152/183`, CI `77.0–87.8%`; **`90.48% / 87.04% / 72.22%`**) | **`0.00%`** (`0/75`) | **`91.53%`** | **`verdict = 91.19%` (`238/261`)**, **`mustFind = 84.32%`** | **`101.6s` / `82.8s`** | **`1h52m16s`** runner (`6,748s` / `1h52m28s` health span); draws `[81.97%, 83.61%, 83.61%]`; `1,556` reqs (`1,555 stop`, `1 cancelled`, `0` errs/`len`/`forced`); **`61.37 tok/s`** weighted decode (`health 61.24`); `76.24%` prefix hit (`8.04M / 10.55M`), `df2_avg_acc = 1.73` (`tv4 240,643 / tv8 28,879`), `cc_bypass = 5,449 / cc_acc = 31,687`, `invJson = 0.77%` (`2/261` `spawn pi ETIMEDOUT`), `PLE mincore = 0`, `MemAvail 62.62 -> 53.20 GiB` |

---

## 8. Public Third-Party Benchmarks & Standard Math Accuracy

All evaluations below were measured on a single **NVIDIA DGX Spark (GB10, `sm_121a`)** using `server_qwen4.py` (`max_context=262144`, `max_batch=4`, `ple_cache_mb=2048`, lossless **`--kv-format fp16`** QSA KV, lossless `bf16x` LM head + HC, MXFP8 NVMe PLE at **`PLE mincore_pages = 0`**).

Two DFlash2 drafter precision profiles were tested against the same packed target model (`$QWEN4_MODEL_DIR`):
- **Matched high-precision drafter (`--dflash2-fmt bf16 --draft-lm-head bf16x`)**: full BF16 5-layer DFlash2 body + 12-bit lossless `bf16x` draft LM head.
- **Default fast drafter (`--dflash2-fmt mxfp8 --draft-lm-head nvfp4`)**: MXFP8 5-layer DFlash2 body + NVFP4 draft LM head (identical target logits and lossless verification).

### 8A. Standard Math Accuracy & Sustained 4-Way Throughput

Measured under official Qwen4 reasoning defaults (`reasoning_effort=high`, `temperature=1.0`, `top_p=0.95`, `top_k=20`, `B=4` concurrent HTTP requests) using the matched **`BF16 + bf16x`** drafter:

| Benchmark | Problems | Score | Truncations (`length`) | Aggregate Output | Mean Stream Decode | `dflash2_avg_accepted` | Wall Time |
|---|---:|---|---:|---:|---:|---:|---:|
| **AIME 2025** (`MathArena/aime_2025`, full) | `30 / 30` | **`28 / 30` (`93.33%`)** strict `\boxed{}` | `2` (at `32,768` limit; `0` wrong finished) | **`225.65 tok/s`** (`296,041` toks) | `66.69 tok/s` | `2.96` (`+72,271` steps) | `1312.0 s` |
| **MATH-500** (stratified Lv1–5 × 20, `seed=42`) | `100 / 500` | **`92 / 100` (`92.0%`)** strict / **`99 / 100` (`99.0%`)** math-equiv* | `1` (at `16,384` limit; `0` wrong finished) | **`220.93 tok/s`** (`103,758` toks) | `76.84 tok/s` | `3.081` (`+23,113` steps) | `469.6 s` |
| **5-Problem QA Gate** (`top_k=1`) | `5 / 5` | **`5 / 5` (`100%`)** (`18`, `2`, `165`, `48`, `8`) | `0` | — | **`123.7–165.3`** (`bf16`) / **`130.0–175.0 tok/s`** (`nvfp4`) | — | — |

*Missed 8 strict MATH-500 items audit: 6 formatting/ordering variations match identically (`137 1/2 miles`, `2.87%` extra note, `11+11*sqrt(5)`, `-2, 1`, `3+-2*sqrt(2)`, `\begin{pmatrix}` spacing), 1 includes `(remainder -2)` inside `\boxed{}` after the exact quotient `x^5-x^4+x^3-x^2+x-1`, and 1 reached the `16,384`-token limit (`test/geometry/826.json`).*

**`v0.2.0` Split Thinking/Output Temperature Evaluation (`MXFP8 + nvfp4` drafter, `B=4`, `top_p=0.95`, `top_k=20`, `reasoning_effort=high`, `max_tokens=32768`, `fp16` KV, `PLE mincore=0`):**

| Benchmark | Config | Problems | Score | Truncations (`length`) | Aggregate Output | Mean Stream Decode | Wall Time |
|---|---|---:|---|---:|---:|---:|---:|
| **AIME 2024** | Uniform `temp=0.6` | `30 / 30` | **`28 / 30` (`93.33%`)** strict `\boxed{}` | `2` (`0` wrong finished) | **`246.59 tok/s`** (`212,514` toks) | `76.45 tok/s` | `861.8 s` |
| **AIME 2024** | Split `think=0.9 / out=0.6` | `30 / 30` | **`28 / 30` (`93.33%`)** strict `\boxed{}` | `2` (`0` wrong finished) | **`245.72 tok/s`** (`226,534` toks) | `76.06 tok/s` | `921.9 s` |
| **AIME 2025** | Split `think=0.9 / out=0.6` | `30 / 30` | **`27 / 30` (`90.00%`)** strict `\boxed{}` | `3` (`0` wrong finished) | **`265.66 tok/s`** (`304,095` toks) | `75.44 tok/s` | `1,144.7 s` |

### 8B. Unmodified `sparkDash` (`DecodeBench.js`, `c=1,2,4`, `maxTokens=500`, `enable_thinking=true`, `ignore_eos=true`, `fp16` KV)

| TinyGrad Profile | `c=1` Mean / Agg | `c=2` Per-Stream / Agg | `c=4` Mean / Median / Agg | `PLE mincore` |
|---|---:|---:|---:|---:|
| **`BF16` DFlash2 + `bf16x` Head** (`fp16` KV) | **`114.58 tok/s`** | `67.29` / **`123.67 tok/s`** | `48.93` / `50.17` / **`172.32 tok/s`** | `0` |
| **`MXFP8` DFlash2 + `nvfp4` Head** (`fp16` KV) | `95.22 tok/s` | `62.02` / `120.34 tok/s` | **`55.11` / `55.07` / `196.19 tok/s`** | `0` |

### 8C. Unmodified `tonyd2wild/ab_bench.py` (`512` tok, `thinking=off`, `dropped_caches=true`) & Published Single-Spark References

The TinyGrad rows are local measurements on one DGX Spark. The [SGLang run JSON](https://github.com/tonyd2wild/Qwen4-35B-A3B-DGX-Spark/blob/d7c3e1bf7fcf55a54570e03f47ed7ad4f0d4e986/bench/results/ab_sgl_nvfp4_dflash2.json) and [vLLM run JSON](https://github.com/tonyd2wild/Qwen4-35B-A3B-DGX-Spark/blob/d7c3e1bf7fcf55a54570e03f47ed7ad4f0d4e986/bench/results/ab_vllm_nvfp4_mtp1.json) are community measurements on another single DGX Spark. The [benchmark client](https://github.com/tonyd2wild/Qwen4-35B-A3B-DGX-Spark/blob/d7c3e1bf7fcf55a54570e03f47ed7ad4f0d4e986/bench/ab_bench.py) reports decode rate after the first token for `B=1` and total output tokens divided by elapsed batch time for `B=4`. Cold TTFT measures the first token after dropping the OS page cache.

| Engine / Profile | Target & KV Precision | Drafter | `presence_penalty` | `B=1` Decode | `B=4` Aggregate Output | `9K` Cold TTFT |
|---|---|---|---|---:|---:|---:|
| **SGLang NVFP4 + DFlash2** *(published reference)* | RadixArk NVFP4 + BF16 KV | BF16 DFlash2 | `1.5` | `49.1 tok/s` | `115.6 tok/s` | `2.15 s` |
| **vLLM NVFP4 + MTP=1** *(published reference)* | RadixArk NVFP4 + FP8 KV | MTP-1 | `1.5` | `48.1 tok/s` | `140.9 tok/s` | `1.79 s` |
| **TinyGrad `BF16+bf16x` (matched drafter, `v0.1.0`)** | BF16->packed NVFP4/MXFP8 + **FP16 KV** | **BF16 + `bf16x`** | `1.5` | **`60.17 tok/s`** | **`131.05 tok/s`** | `5.20 s` |
| **TinyGrad `MXFP8+nvfp4` (default fast, `v0.1.0`)** | BF16->packed NVFP4/MXFP8 + **FP16 KV** | MXFP8 + `nvfp4` | `1.5` | **`65.14 tok/s`** | **`142.57 tok/s`** | `5.21 s` |
| **TinyGrad `MXFP8+nvfp4` (`v0.2.0`, `64K` ctx)** | BF16->packed NVFP4/MXFP8 + **FP16 KV** | MXFP8 + `nvfp4` | `1.5` | **`65.72 tok/s`** | **`154.16 tok/s`** | **`3.52 s`** |
| **TinyGrad `BF16+bf16x` (matched drafter, `v0.1.0`)** | BF16->packed NVFP4/MXFP8 + **FP16 KV** | **BF16 + `bf16x`** | `none` | **`63.75 tok/s`** | **`145.67 tok/s`** | `5.20 s` |
| **TinyGrad `MXFP8+nvfp4` (default fast, `v0.1.0`)** | BF16->packed NVFP4/MXFP8 + **FP16 KV** | MXFP8 + `nvfp4` | `none` | **`65.96 tok/s`** | **`164.13 tok/s`** | `5.05 s` |
| **TensorFold Lossless** *(published reference)* | RadixArk NVFP4 | BF16 DFlash2 | `none` (400 if set) | `59.7 tok/s` | `146.6 tok/s` | — |
| **TensorFold `fast` / `fast-plus`** *(published reference)* | MXFP8 dense / head | BF16 DFlash2 | `none` (400 if set) | `71.6 / 78.2 tok/s` | `151.2 / 166.4 tok/s` | — |

*Precision & capability differences: this engine self-packs from official `Qwen/Qwen4-35B-A3B` BF16 weights (`NVFP4` experts, `MXFP8` dense/PLE with `PLE mincore_pages = 0`, lossless 12-bit `bf16x` LM head + HC, and `FP16` QSA KV) and supports `presence_penalty` (`1.5`). Published SGLang/vLLM/TensorFold rows run RadixArk NVFP4 weights (where SGLang uses BF16 KV and TensorFold `fast-plus` quantizes LM head/HC to MXFP8). Starting in `v0.2.0`, the engine adds native multimodal vision (`--vision`, 27L BF16 ViT) and cuts `9K` cold TTFT from `5.21 s` to **`3.52 s`** (warm `9K` TTFT `3.49 s`, short TTFT `0.087 s`).*

### 8D. Verbatim `sxuff` 4-Prompt Greedy Decode (`top_k=1`, `max_tokens=400`, 3-run median)

TinyGrad `v0.1.0` and `v0.2.0` produced **bit-identical greedy `sha256` output hashes across all runs and both drafter precisions** (`066aa66a5e`, `f6ee55fece`, `b3bff5aabc`, `79ce4ee279`), confirming zero-loss target verification (`5/5` QA PASS in `v0.2.0` at `131.9–178.5 tok/s`):

| Engine / Profile | `code` | `math` | `prose` | `structured` | 4-Prompt Mean |
|---|---:|---:|---:|---:|---:|
| **HyperFlare Stock `dflash2`** *(published reference)* | `55.00` | `79.99` | `48.61` | `59.07` | `60.67 tok/s` |
| **HyperFlare `v1` Opt** *(published reference)* | `69.58` | `97.51` | `59.28` | `69.64` | `74.00 tok/s` |
| **TinyGrad `v0.1.0 BF16+bf16x`** (`fp16` KV, `mincore=0`) | **`71.70`** | **`120.79`** | **`67.93`** | **`98.09`** | **`89.63 tok/s`** |
| **TinyGrad `v0.1.0 MXFP8+nvfp4`** (`fp16` KV, `mincore=0`) | **`74.52`** | **`123.47`** | **`65.93`** | **`105.05`** | **`92.24 tok/s`** |
| **TinyGrad `v0.2.0 MXFP8+nvfp4`** (`fp16` KV, `mincore=0`) | **`80.84`** | **`134.26`** | **`71.90`** | **`107.49`** | **`98.62 tok/s`** |
| **HyperFlare `v2` Opt** *(published reference; NVFP4 PLE + FP8 KV)* | `83.80` | `132.97` | `75.08` | `106.55` | `99.64 tok/s` |

### 8E. Native Multimodal Vision E2E Verification (`v0.2.0`)

Verified on full 40-layer weights plus `visual.safetensors` (`851.8 MiB`, 333 BF16 tensors) via `server_qwen4.py --vision` (`MXFP8+nvfp4` DFlash2, `PLE mincore_pages = 0` before and after):

| E2E Check | Prompt Tokens | Prefill Latency | Decode Throughput | Notes |
|---|---:|---:|---:|---|
| Synthetic Red/Blue Split PNG | `111` | `287.5 ms` | `28.37 tok/s` (`3` toks) | Exact color identification |
| High-Res Real Photo (JPEG) | `1,965` | `2,881.3 ms` | **`100.29 tok/s`** (`512` toks) | Detailed scene & gauge OCR |
| Repository Banner (`assets/banner.png`) | `1,042` | `2,332.3 ms` | **`88.35 tok/s`** (`256` toks) | Text/chart layout readback |
| Multi-Turn Interleaved MRoPE | `148` | `1,145.8 ms` | **`101.68 tok/s`** (`15` toks) | Exact follow-up `TOP=#FF0000, BOTTOM=#0000FF` |
| Concurrent Mixed Image + Text Slots | Image + Text | `290.3 ms` / `79.8 ms` | `40.15` / `57.49 tok/s` | Zero cross-slot MRoPE interference |

Offline/synthetic coverage: `test_vision_qwen4.py` (`10/10` PASS) verifies image decoding, Catmull-Rom bicubic preprocessing, ViT attention/RoPE (`0B/0B` PTXAS spills), 3D MRoPE index/cos/sin generation, multimodal prefix-cache isolation, and HTTP OpenAI `image_url` validation.
