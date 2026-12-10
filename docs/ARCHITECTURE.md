# Architecture & Kernel Systems Reference

This document details the model layout, packed quantization formats, `sm_121a` CUDA/PTX kernel architecture, NVMe PLE streaming pipeline, CUDA Graph execution model, speculative decoding engines (Hybrid MTP and DFlash2), and HTTP serving internals of `qwen4-35b-a3b-dgx-spark-tinygrad`.

## 1. Hardware Target & Dependency Model

- **Target Hardware**: Single NVIDIA DGX Spark (GB10, Blackwell `sm_121a`, 48 SMs, 128 GiB unified LPDDR5X / ~121 GiB OS-visible, `273 GB/s` theoretical peak memory bandwidth, practical DRAM ceiling `~235–244 GB/s`).
- **Software Stack**: Stock upstream [TinyGrad](https://github.com/tinygrad/tinygrad) (`tinygrad/tinygrad@bbb064c`, unmodified HCQ runtime), NumPy, and Python 3.12 standard library (`urllib3` optional only for `verify_bf16_ref_40l.py`). Zero PyTorch, zero `transformers`, zero `tiktoken`, zero `safetensors`, zero vLLM, and zero SGLang.
- **Compilation & Graph Execution Strategy**: The engine prioritizes single-node GB10 throughput over pure-UOp backend portability. Hot kernels are emitted through TinyGrad `Tensor.custom_kernel` with `sm_121a` PTX (architecture overridable via `QWEN4_NVCC_ARCH`), audited at **269/269 kernels with `0B/0B` PTXAS register spills** and 0 `compute-sanitizer` (`memcheck` / `racecheck` / `synccheck`) errors/hazards, and dispatched via CUDA Driver `cuGraphLaunch` (`cuda_runtime.py`) to eliminate Python and kernel-launch overhead across 40 layers.
- **Tokenizer & Chat Protocol**: `tokenizer_qwen4.py` loads `tiktoken.model` (`248,044` base BPE ranks) + `tokenizer_config.json` (`276` reserved/special slots -> `248,320` vocab) in pure Python. `encoding_qwen4.py` encodes OpenAI chat messages and tool schemas as typed `EncodeSegment(text, allow_special)` spans so user payload can never inject control tokens.

## 2. Qwen4-35B-A3B Model Architecture & Packed Layout

Source checkpoint: [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B) (`qwen4_moe`, Apache-2.0, 33 safetensors shards, `1,466` tensors, `105.842 GiB` BF16).

### Layer Topology (`40` Layers)

```text
Input token_id -> embed_tokens (248,320 x 2048, BF16) -> expand_hyper_x (4 streams)
  Repeat 10 blocks (layers 0..39):
    3 x Gated DeltaNet (GDN) layers  [layers 0,1,2; 4,5,6; ...; 36,37,38]
      - Layer 1 additionally fuses Per-Layer N-gram Embedding (PLE) from NVMe
    1 x Qwen Sparse Attention (QSA) layer [layers 3, 7, 11, ..., 39]
    Every layer wraps Attention/Recurrence and 256E MoE inside 4-stream Hyper-Connections (HC)
Final RMSNorm -> lm_head (248,320 x 2048, lossless 12-bit bf16x)
Optional: Built-in 1-layer Hybrid MTP head OR standalone 5-layer DFlash2 drafter
```

| Subsystem | Architectural Dimensions | Precision / State Format |
|---|---|---|
| **Backbone** | `40` layers, `hidden_size = 2048`, `vocab_size = 248,320`, native `max_position_embeddings = 1,048,576` (1M) | Activations FP32 / BF16 |
| **Gated DeltaNet (30L)** | `H_K = 16`, `H_V = 32` (`GROUP = 2`), `head_dim = 128`, `conv_kernel = 4` | MXFP8 projections; **FP32** recurrence state (`H_V x 128 x 128`) & conv state |
| **Qwen Sparse Attention (10L)** | `H_Q = 16`, `H_KV = 2`, `head_dim = 256`, `partial_rotary_factor = 0.25` (RoPE 64 dims, `rope_theta = 10,000,000`). Compressed Indexer: `4Q / 1K`, `indexer_head_dim = 128`, `indexer_budget = 2048`, `indexer_compress_ratio = 4` | MXFP8 projections; **lossless FP16** KV cache + compressed indexer block/ring caches; deterministic radix Top-K when `pos > 2048` |
| **Mixture of Experts (40L)** | `256` routed experts (`top-8`, `moe_intermediate_size = 512`) + `1` shared expert (`512`) | Uniform **NVFP4** (`E2M1` + `E4M3` + FP32), uniform **MXFP8** (`--expert-fmt mxfp8`), or **`v0.12.0` per-layer mixed** (`L0..L13` **MXFP8** + `L14..L39` **NVFP4**, `--expert-fmt mixed --mxfp8-layers 0-13`); shared expert **MXFP8**; router weights FP32/BF16 |
| **Hyper-Connections (80x)** | `hc_count = 4` streams, `hc_lowrank = 256` (`attn_hc` + `mlp_hc` per layer) | **Lossless 12-bit `bf16x`** |
| **PLE (`layers.1`)** | `128` shards -> `160,003,584 x 128` (`16` heads, `ngram_size = 3`, `D=3` dilated causal `conv_kernel = 4`) | **MXFP8** (`132 B/row`) flat NVMe file (`19.670 GiB`) |
| **LM Head** | `248,320 x 2048` (`lm_head`), optional NVFP4 draft head for MTP/DFlash2 | Target: **lossless 12-bit `bf16x`**; Draft head: **NVFP4** |

### Packed Artifact Breakdown (`41.02 GiB` NVFP4 / `45.94 GiB` Mixed `L0..L13`)

Built by `pack_qwen4.py` (supports `--repo` / `--revision` for custom or pre-quantized ModelOpt `NVFP4` + `F8_E4M3` PLE checkpoints, `--expert-fmt {nvfp4,mxfp8,mixed}`, `--mxfp8-layers`, lossless shard remixing via `--mix-from-mxfp8` + `--mix-from-nvfp4`, and `--skip-ple`; vision tower skipped unless `--include-vision` or appended standalone via `--pack-vision`):

- **GPU Weight Shards (`23` shards for BF16/Mixed sources; `6` shards for stacked ModelOpt `NVFP4`)**: **`21.347 GiB`** uniform NVFP4 (`26.269 GiB` for standalone `v0.12.0` **`mixed(14mxfp8/26nvfp4)`** `L0..L13` MXFP8 + `L14..L39` NVFP4, saving **`9.14 GiB`** vs full MXFP8; all 40 layers + 1L Hybrid MTP when present + `embed_tokens` + `lm_head`; ModelOpt per-expert `weight` / `weight_scale` / `weight_scale_2` are stacked zero-loss without re-quantization while `input_scale` is omitted).
- **NVMe PLE Flat Table (`ple_packed_mxfp8.bin`)**: **`19.670 GiB`** (`160,003,584` rows x `132 B`; accepts both `BF16` and `F8_E4M3` + `ngram_embedding.weight_scale` sources).
- **Optional Vision Tower (`visual.safetensors`, `v0.2.0`)**: **`851.8 MiB`** (`893,179,592` B, 333 BF16 `model.visual.*` tensors plus `preprocessor_config.json` and `processor_config.json`), streamed independently via `python pack_qwen4.py --pack-vision` or packed alongside base weights via `--include-vision`.
- **Verified Quantization Cosine Floor (`pack_report.json`)**:
  - NVFP4 routed experts (`123/123` tensors): `min cos = 0.995468`
  - MXFP8 dense projections (`328/328` tensors): `min cos = 0.999611`
  - MXFP8 PLE table: `min cos = 0.999645`

## 3. Kernel Suite Map

`cuda_kernels_qwen4.py` (`27,800` LOC) paired with `bf16x_qwen4.py` (`2,484` LOC), `vision_qwen4.py` (`1,825` LOC), and `quant_sm121.py` (`350` LOC) executes across `sm_121a` CUDA/PTX kernels verified at `0B/0B` PTXAS register spills (`269/269` `test_m0_qwen4.py` audited kernels via `nvcc --ptxas-options=-v`, `scripts/eval_gb10.py --mode static` PASS `25/25`, `v0.12.0` post-edit `test_mxfp8_moe_qwen4.py` `7/7`, `test_packed_reader_qwen4.py` `2/2`, `test_server_qwen4.py` `14/14`, plus `L0..L13` mixed 40L `test_parity_real_qwen4.py` `3/3` and Gate 3 `verify_bf16_ref_40l.py` PASS; `v0.11.1` `test_dflash2_qwen4.py` `19/19`, `test_context_copy_dflash2_qwen4.py` `5/5`, 40L MXFP8 `3/3`; baseline `99/99` across 14 offline/synthetic suites on `3bf4dac`, NVFP4 40L `3/3` at `v0.10.1`, and `compute-sanitizer` `memcheck`/`racecheck`/`synccheck` `0` errors / `0` hazards).

In `v0.2.0`, prefill adds SM121 BF16 Tensor Core GEMMs (`build_bf16_gemm_exact_src` / `build_bf16_gemm_tc_src`), vectorized `bf16x_hc_up_32x128`, optimized `q4_nvfp4_moe_t64_bf16tc_gu/dn`, `gdn_chunk_state_tf32o`, `conv1d_silu_par`, `moe_wsum_add_1c`, and `quant_mxfp8_opt`, while Vision/MRoPE adds ViT attention/RoPE (`q4_vit_qkv_rope`, `q4_vit_flash_attn`) and per-slot `ROPE_SLOT_STRIDE` support in QSA RoPE kernels.

In `v0.3.0`, opt-in lossless DFlash2 probability-guided tree verification (`--dflash2-tree`) adds QSA/PLE/GDN tree kernels and 5-column GDN tree commit metadata; `v0.4.0` accelerates deterministic large-`M` prefill with 4-query shared-union QSA (`_QSA_FLASH_PREFILL_GQA_TC_TQ4_TMPL` with in-smem bitonic sort and exact `sum8` softmax reduction), fast 256E tile sort (`_MOE_GROUP_SORT_TILES_FAST_TMPL`), BF16-activation `TILE_M=128` W4A16 MoE (`_NVFP4_MOE_TILED_BF16TC_GU_BF16_T128_TMPL` and deterministic zero-atomic `_NVFP4_MOE_TILED_BF16TC_DOWN_O128_T128_TMPL` with `L2::evict_first` `v8` loads), and `M>512` Hyper-Connection kernels (`_BF16X_HC_DOWN_INJ_PF_NT2_BODY`, `_BF16X_HC_UP_MIX_64x128_BODY`).

In `v0.5.0`, `--dflash2-tree` (`DFLASH2_TREE=1` in `serve.sh`) upgrades tree speculative decoding to lossless Hybrid Tree+Block Verification with adaptive `T_v in {4, 8}`: `_DFLASH2_TREE_SELECT_TMPL` runs without-replacement Gumbel-Top-K tree expansion with Gumbel-blind probability-guided parent scoring, `_DFLASH2_ACCEPT_TREE_TMPL` executes GPU-resident sequential residual verification at branching nodes and Sun et al. Joint Block Verification on unbranched subtrees overlapped with GPU-driven `tree_commit_dev` + `run_ingest_taps_batch_dev`, `ple_nvme.py` adds C `q4_ple_batch_tree_row_ids` + `col0_buf` overlap, and `T_v=4` tree conv1d/GDN/QSA kernels (`t_per_req=4`) run across `186/186` `get_kernel_sources()` kernels at `0B/0B` PTXAS spills.

In `v0.5.1` and `v0.6.0`, the engine adds shared-prefix split checkpointing and native `1M` single-stream acceleration: `v0.5.1` introduces 64-token GDN WY-aligned diverging prefix split checkpoint capture/restore (`prefix_radix.py`, `model_qwen4.py`, `server_qwen4.py`, raising default `max_checkpoints` from `16` to `48`; streaming HTTP TTFT `1,186.65 -> 344.18 ms`, `3.45x`) and L2-resident `S=8` column-striped MoE prefill (`cuda_nvfp4_moe_tiled_bf16tc_down_wsum_striped`, `real_1k 301.30 ms` / `3,398.6 tok/s`, `real_9k 2,860.22 ms` / `3,199.1 tok/s`, `cos=1.0, max_abs=0.0`). `v0.6.0` accelerates `B=1` native `1M` (`1,048,576`) context with `0-ULP` lossless QSA indexer/top-k kernels (256-thread shared-K 8-shfl `bfly` histogram + multi-CTA parallel radix top-k for `T<=8` at `2.82x–3.42x`, plus 2-pass pilot-threshold FP16-TC filtering with deterministic exact fallback for `T>=64`, speeding `1M T=1024` `10L` indexer `466.4 -> 66.03 ms` / `7.06x` with `0%` real-text fallback), per-layer/step `scratch_key` graph isolation, and a `__syncthreads()` RoPE WAR race fix in `_QSA_IDX_SCORE_TREE_EXTRA_TMPL`, lifting 40L `1M fp16` cold prefill from `1,638.9` to `2,831.5 tok/s` (`369.96s`, `1.73x`) and `pos=1M` decode to `42.99 tok/s` pure / `79.07 tok/s` DFlash2 Tree (`208/208` `sm_121a` kernels at `0B/0B` spills).

In `v0.7.0`, lossless DFlash2 Tree and small-`M` verify throughput scales across `B=1..4` with: `M=3` NVFP4 `shx` draft LM head (`_nvfp4_smallm_use_shx` extended to `2 <= M <= 8`), native `B=3` (`3x4`, `M=12`) DFlash2 graph support and `M=9..12` `prefer_bf16tc=use_ro_gdn`, 128-thread TC Split-K Union QSA (`_QSA_TREE_UNION_BLOCKS_TMPL` + `_QSA_FLASH_DECODE_GQA_TREE_UNION_TMPL`), Dual-BF16 pipelined `cuda_bf16_router_tc` (`12 <= M <= 32`) + 0-ULP fused `cuda_router_topk_group_sort_compact` / `tiles_xbf16`, `bf16x_hc_down_inj` K-split (`sk=4`, `17 <= M <= 32`) + `_MXFP8_GEMM_SMALLM_BF16TC_SHX_TMPL` (`M <= 32`), GDN tree recurrence SMEM staging (`warp_id < T_V`), and tree-aware speculative PLE prefetch (`q4_ple_spec_build_rids_tree` + `want_ple_spec`). Correctness, service-cost, and stability fixes harden: pre-`<think>` `_stop_buf` flush on `stop` + `finish()`; `min_p <= 1.0` across all 6 CPU/C/CUDA paths; windowed/lazy per-slot mRoPE updates (`512` tail / `2048` growth / dirty HWM reset); `6.0 GiB` default checkpoint cap + `capture_limit_bytes` SSD accounting; post-decode `_slot_last_hyper_x` invalidation; multimodal checkpoint `rope_delta` + tail mRoPE persistence; `generate_batch_greedy` full-slot isolation + `generate_mtp` tail fallback; and PLE prefetch timeout isolation, mid-block thinking-temperature switching, and fatal worker exit handling (`fae90ee`).

In `v0.8.0`, lossless DFlash2 drafter attention, zero-sync GPU chaining, small-`M` Hyper-Connection transforms, and prefill routing are further accelerated while keeping `B=1` verify (`M <= 8`) on exact FP32 arithmetic (`0-ULP` parity): causal DFlash2 `blk_eff = d_eff + 1` truncation (`dflash2_qwen4.py`) paired with Shared-KV BF16 Tensor Core DFlash2 Attention (`_DFLASH2_ATTN_TC_PART_TMPL`, `3.1x–5.4x` 5L speedup); zero-sync GPU `draft_graph -> vpre` chaining on one CUDA stream (`chain_vpre_dst`, `_ev_draft_done`, and `vpre_already_launched` in `cuda_runtime.py`, plus `sync_commit` `cancel_spec_prefetch()` cleanup); `17 <= M <= 32` BF16 `xn` across `bf16x_hc_down_inj_ks` and `bf16x_hc_up_mix` (`w=8, tc=8` for `KT == 8`, `-25.3%` cold 40L `80-HC M=32`) while preserving `M <= 16` FP32 `xn`; prefill `cuda_router_topk_xbf16` fusion (`0-ULP`, `pos_buf[1]`-aware); and recalibrated Tree `{4, 8}` adaptive `T_v` thresholds (`1.80/1.50` for `B=1`, `2.50/2.20` for `B=2`, `2.75/2.45` for `B>=3`). All `239/239` `sm_121a` kernels compile at `0B/0B` spills and `70/70` unit tests across 8 suites pass.

In `v0.9.0`, the engine adds opt-in GPU-resident PLE (`--ple-resident` / `PLE_RESIDENT=1`, chunked `O_DIRECT` table load preserving `ple_mincore_pages=0`, `cuda_ple_resident_gather`, zero-sync GPU chaining, and shared resident paths across greedy CLI 1-token/multi-token and DFlash2 block/tree entry points, while retaining NVMe `O_DIRECT` + `io_uring` as default), ring-buffer `conv1d` state (`R=16` GDN `D=1`, `R=32` PLE `D=3`, 10 `conv1d_ring_*` kernels across decode/verify/tree/prefill/`tree_commit`, preserving canonical `(s_len, C)` `PrefixCheckpoint` capture/restore), and direct streaming GGUF conversion (`pack_qwen4.py --gguf`, `--tokenizer-dir`, `--ple-fmt nvfp4|mxfp8|bf16`, PR `#19722` fused names, PR `#19530` NVFP4 type 40, `_untile_gdn_v_heads` GDN V-head untiling, atomic `.staging` swap + rollback, NextN/MTP export, formal `qwen4exp.attention.recurrent_layers` slicing, and upfront `tiktoken.model` validation) paired with `test_gguf_oracle_qwen4.py` (`5/5` PASS on both `166777c` and pinned `bbb064c`). All `256/256` `sm_121a` kernels compile at `0B/0B` spills and `82/82` unit tests across 11 offline/synthetic suites pass (`0` skipped).

In `v0.10.0`, the engine adds native `sm_121a` MXFP8 routed MoE (`--expert-fmt mxfp8` in `pack_qwen4.py`, `MXFP8ExpertStack`, `cuda_mxfp8_moe_grouped_tc_gu_q` fused gate+up+SiLU+UE8M0/E4M3 quantization and `cuda_mxfp8_moe_grouped_tc_down_wsum_striped` wired at `S=4` in prefill CUDA Graphs, `-0.2052 ms/layer` / `+2.59%` isolated and `-47.3 ms` `7.3K` live TTFT), lossless Context Copy speculation in DFlash2 Tree (`ContextCopyIndex` incremental 3-gram index, Mode A 8-token linear copy bypass + Mode B 4+4 Hybrid Tree grafting with `has_q=2` GPU isolation, zeroed proposal rows, host fallback parity, `/health` counters, and `--no-context-copy` / `CONTEXT_COPY=0`, delivering `189.62` / `189.21 tok/s` on verbatim code copy at `temp=0/1` with `81.0%` accept), thinking token budget capping (`--default-max-thinking-tokens`, `DEFAULT_MAX_THINKING_TOKENS`, and per-request `"max_thinking_tokens"`), resident PLE batch MTP (`ple_resident_gpu` safe fallback + GPU-resident MTP), and an atomic GGUF publish lock. All `266/266` `sm_121a` kernels compile at `0B/0B` spills and `94/94` unit tests across 14 offline/synthetic suites pass (`0` skipped; `test_parity_real_qwen4.py` omitted while `:8892` is live).

In `v0.10.1`, `cuda_qsa_flash_attn` and `cuda_qsa_flash_attn_tree` unify `split_k = 24 if BT <= 12 else 4` (with `bmtp_qsa_fd_s1_bm_t3` and `qsa_fd_s1_nvfp4_bm_t4` in `get_kernel_sources()` synced to `SPLIT_K=24`), eliminating the 1-ULP online-softmax reduction drift at `BT = 12` (`B=4, T=3` Batched MTP) so both 40L MXFP8 and NVFP4 reach `iso_cos >= 1.000000` and `vs_B1_GEMV min_cos = 1.000000` (with isolated `ctx=1024` QSA latency `1.647 -> 1.343 ms` and `memcheck` `0` errors); `checkpoint.py` adds bounded exponential-backoff HTTP Range retries (`5` attempts on transient errors/short reads, fail-fast on non-transient `4xx`); `test_parity_real_qwen4.py` scopes mutual top-2 near-tie swaps strictly to MXFP8 W8A8 prefill vs W8A32 decode; and live `:8892` 4K–195K stress re-testing passes at `0/14` loops and `100.0%` recall for both `low` (`0/14` forced caps) and `high` (`5/14` forced caps). All `266/266` `sm_121a` kernels compile at `0B/0B` spills, `53/53` core and `96/96` unit tests across 14 offline/synthetic suites pass (`0` skipped), and real 40L `test_parity_real_qwen4.py` (`3/3`) + Gate 3 HF BF16 pass on both MXFP8 and NVFP4.

In `v0.11.0`, MXFP8 prefill and verify MoE kernels are redesigned around register-resident streaming weights and lower barrier counts while hardening server scheduling and storage separation: `_MXFP8_MOE_GROUPED_TC_GU_Q_V2_TMPL` and `_MXFP8_MOE_GROUPED_TC_DOWN_V2_TMPL` replace shared-memory weight buffering with `ldg_nc_evict_v8` + `mxfp8_transpose_4x4_lanes`, `K_STEP=128`, `N_TILE=128` (`down`), and 1 barrier per `K=128` chunk (`126–128` regs, `0B/0B` spills), wired at `tile_m=128` (`M >= 512`) and `stripes=8` in `model_qwen4.py` (`M=1024` full MoE layer `7.003 -> 4.066 ms` skewed / `4.547 ms` 256E, `0-ULP` parity); `_MXFP8_MOE_COMPACT_GU_SILU_V2_64L_R2_TMPL` introduces a 64-lane `ITERS=1` `R=2` `TB=2/1` schedule for `1024 < I <= 2048` (`179` regs, `10,240B` smem, `0B/0B` spills, `0-ULP` parity across `M=1..32`, `+7.7%` `M=16` / `+16.8%` `M=32` skewed); `ContextCopyIndex` upgrades to 6-gram / `max_bucket=16` / `min_match=10` / bounded `max_window=32768` with all-slot bypass gating on `B>=2` (removing dead Mode B hybrid grafting); and `server_qwen4.py` / `serve.sh` add `--max-reasoning-effort` (`MAX_REASONING_EFFORT`), `--prefill-decode-steps` (`PREFILL_DECODE_STEPS`), SIGTERM pool hang & `--no-warmup` pool termination fixes, and `--ple-dir` (`PLE_DIR`) so the 20.1 GB PLE table can sit on local PCIe NVMe (`ple_bin_path` resolved against `--ple-dir`, preserving `ple_mincore_pages=0`). All `269/269` `sm_121a` kernels compile at `0B/0B` spills (`test_mxfp8_moe_qwen4.py` `5/5`, `test_server_qwen4.py` `14/14`, `eval_gb10.py --mode static` PASS), and live `:8892` `P1..P7` acceptance reaches `2,637.1 tok/s` (`+36.31%`) on 8K prefill and `+1.38%` to `+6.06%` decode/B=2 speedups with `EXACT` greedy parity and `PLE mincore_pages=0`.

In `v0.11.1`, dynamic DFlash2 tree verification is restored to strict unbiasedness alongside a non-Qwen4 `tile_m=128` guard, dead-code cleanup, and full 40L offline MXFP8 parity closure: `_DFLASH2_ACCEPT_TREE_TMPL` (`cuda_kernels_qwen4.py`) and `_verify_dflash2_tree_step` (`model_qwen4.py`) remove the `is_chain` / `len(ch_list) == 1` Block-Verification shortcut on dynamic `T_v in {4, 8}` trees (since `_DFLASH2_TREE_SELECT_TMPL` constructs chain-vs-branch topology from sampled token scores, conditioning Block Verification on dynamic chain shape introduced `~3%` TVD bias; removing it shrinks `df2_accept_tree_*` shared memory to `928B` at `47–80` regs / `0B/0B` spills and drops TVD to `0.0033`/`0.0028` while preserving `cuda_dflash2_accept_block` for fixed chains); `_moe_forward_mxfp8` guards `stripes = 4` with `(tile_m <= 64 or (D // 4) % 128 == 0)` for clean unstriped V2 fallback on non-Qwen4 widths; `14` duplicate dead lines (`dot_e4m3_4_*`) are deleted from `_NVFP4_SEP_DOT_HW`; and `test_parity_real_qwen4.py` gains `QWEN4_PLE_DIR` (`PLE_DIR`) support and passes `3/3` full 40L offline real MXFP8 parity (`393.0s`, `PLE mincore_pages=0`), alongside `test_dflash2_qwen4.py` `19/19` (`test_15b`), `test_context_copy_dflash2_qwen4.py` `5/5`, `test_mxfp8_moe_qwen4.py` `6/6` (`test_02c`), `269/269` `0B/0B` spills, and live `:8892` `P2 (T=1.0)` `76.60 tok/s` (`+9.88%`) & `P5 8K prefill` `2,664.7 tok/s` with greedy `EXACT` parity.

In `v0.12.0`, the engine promotes first-class per-layer mixed **MXFP8 + NVFP4** routed MoE (`L0..L13` MXFP8 + `L14..L39` NVFP4, saving **`9.14 GiB`** vs full MXFP8) grounded in a 40-layer single-layer & multi-prompt sensitivity sweep (`mixed_moe_sensitivity_40l.json`, proving sensitivity is front-loaded by depth rather than QSA vs GDN type): `pack_qwen4.py` (`1,939` LOC) adds `parse_layer_spec` / `_resolve_mxfp8_layer_set`, `--expert-fmt mixed`, `--mxfp8-layers`, lossless packed shard remixing (`pack_mixed_from_packed` via `--mix-from-mxfp8` + `--mix-from-nvfp4`), GGUF/HF mixed packing, and `--skip-ple` (building a standalone zero-symlink `qwen4-35b-a3b-mixed-l0l13/packed` checkpoint: `23` shards, `1,578` tensors, `26.269 GiB`, verified `1,578/1,578` tensors + metadata/vision bit-exact via pure-CPU SHA-256); `model_qwen4.py` (`8,995` LOC) updates `expert_fmt` to inspect all 40 layers (`"mixed(14mxfp8/26nvfp4)"`); `verify_bf16_ref_40l.py` (`748` LOC) adds `--ple-dir`; `test_parity_real_qwen4.py` extends Gate 2 near-tie tolerance to `mixed(` stacks; and `test_mxfp8_moe_qwen4.py` adds `test_06_mixed_per_layer_moe_pack_remix_and_graph_parity` (`7/7` PASS, `test_packed_reader_qwen4.py` `2/2`, `test_server_qwen4.py` `14/14`, `eval_gb10.py --mode static` PASS `25/25`, `269/269` `0B/0B` spills, 40L Gate 3 & parity `3/3` PASS, `:8892` `P1..P7` `+5.0%..+28.4%`, Needlefish `low-x3` `83.06%` / `0.00%` FP / `61.37 tok/s` weighted decode).

| Module & Line Range | Section / Functional Group | Key Kernels & Responsibilities |
|---|---|---|
| `cuda_kernels_qwen4.py:171–420` | Dynamic Activation Quantizers | `_QUANT_MXFP8_TMPL`, `_QUANT_NVFP4_TMPL` (on-the-fly MXFP8 `UE8M0` and NVFP4 block-16 quantizers for prefill TC paths) |
| `cuda_kernels_qwen4.py:421–1572` | MoE Routing, Sort & NVFP4 Expert GEMV/GEMM | `_MOE_GROUP_SORT_TILES_TMPL`, `_NVFP4_SEP_GEMV_TMPL`, `_NVFP4_MOE_GATE_UP_SILU_TMPL`, `_NVFP4_MOE_GROUPED_TC_GU/DOWN_TMPL`, experimental FP4-TC MoE |
| `cuda_kernels_qwen4.py:1573–2486` | Dense MXFP8/BF16 GEMV/GEMM & Core Ops | `_MXFP8_GEMV_TMPL`, `_MXFP8_GATE_UP_SILU_TMPL`, `_MXFP8_GEMM_TC_TMPL`, `_GROUPED_RMSNORM_TMPL`, `_HC_INJECT_ADD_TMPL`, `_ROUTER_TOPK_TMPL` (256E top-8), `_SILU_MUL_TMPL` |
| `cuda_kernels_qwen4.py:2487–2594` | PLE Decode & Gated Norm | `_PLE_BF16_DECODE_TMPL`, `_PLE_GATE_AND_NORM_TMPL` (NVMe MXFP8/BF16 decode + `D=3` dilated conv1d + gating) |
| `cuda_kernels_qwen4.py:2595–3382` | Gated DeltaNet (`GROUP=2`, FP32 State) | `_GDN_RECURRENCE_TMPL`, `_GDN_RECURRENCE_FUSED_INPLACE_TMPL`, `_GDN_CHUNK_PREP_WY_TMPL`, `_GDN_CHUNK_STATE_TF32_TMPL`, `_RMSNORM_GATED_SIGMOID_TMPL`, `_CAUSAL_CONV1D_SILU[_INPLACE]_TMPL` |
| `cuda_kernels_qwen4.py:3383–4770` | QSA Sparse Attention, Indexer & Argmax | `_QSA_PREP_CACHE_FUSED_TMPL`, `_QSA_UPDATE_IDX_BLKS_TMPL`, `_QSA_IDX_SCORE[_BATCH/_TC]_TMPL`, `_QSA_IDX_RADIX_TOPK_TMPL` (deterministic 2048-budget radix Top-K), `_QSA_FLASH_PREFILL_GQA_TC_TMPL`, `_QSA_FLASH_DECODE_GQA_S1/S2_TMPL`, `_ARGMAX_STAGE1/2_TMPL` |
| `cuda_kernels_qwen4.py:4771–7172` | Source Builders & Python Launchers | Parameterized kernel builders, dispatch routers (`cuda_mxfp8_dense_gemm`, MoE/GDN/QSA launchers), `Tensor.custom_kernel` wrappers |
| `cuda_kernels_qwen4.py:7173–7868` | **M2**: 1-Layer Hybrid MTP & Multi-Slot Verify | `_EMBED_LOOKUP_TMPL`, `_RMSNORM_1D_TMPL`, `_MTP_ADD_BROADCAST_TMPL`, `_CAUSAL_CONV1D_SILU_VERIFY_TMPL`, `_GDN_RECURRENCE_VERIFY_TMPL`, `_ARGMAX_BATCH_STAGE1/2_TMPL`, `_COPY_SLOT_TO_ZERO_TMPL` |
| `cuda_kernels_qwen4.py:7869–9776` | **M2.5 / Stage 2C**: Unified Exact-FP32 Small-M, Compact MoE & W4A16 Prefill MoE | `_MXFP8_GEMM_SMALLM_FP32[_2R]_TMPL`, `_MXFP8_GU_SILU_SMALLM_FP32_TMPL`, `_MXFP8_GEMM_SMALLM_BF16TC_TMPL` (`M=13..16`), `_MOE_GROUP_SORT_COMPACT_TMPL`, `_NVFP4_MOE_COMPACT_GU_SILU_TMPL`, `_NVFP4_MOE_COMPACT_DOWN[_NIT1_R4]_TMPL`, `_NVFP4_MOE_DOWN_WSUM_T1_TMPL`, `_HC_INJECT_GROUPED_RMSNORM_TMPL`, `_NVFP4_MOE_TILED_BF16TC_GU/DOWN_TMPL` (`TILE_M=64, WN=8`, zero-atomic) |
| `cuda_kernels_qwen4.py:9777–11097` | **M3**: Multi-Way Batched Verify, `shx1r` Draft Head, 2-Phase RO GDN & GPU Top-K | `_NVFP4_SMALLM_GEMM[_SHX/_SHX1R]_TMPL`, `_CAUSAL_CONV1D_SILU_VERIFY_BATCH_TMPL`, `_GDN_RECURRENCE_VERIFY_RO_TMPL`, `_GDN_RECURRENCE_COMMIT_TMPL`, `_COPY_SLOT_TO_BASE_TMPL`, `_TOPK_BATCH_STAGE1/2_TMPL` (`K=64`) |
| `cuda_kernels_qwen4.py:11098–12179` | **DFlash2**: Pure-TinyGrad Block-Diffusion Drafter Kernels | `_DFLASH2_CONV_TMPL`, `_DFLASH2_SWIGLU_TMPL`, `_DFLASH2_BLOCK_QKV_TMPL`, `_DFLASH2_CTX_KV_TMPL`, `_DFLASH2_ATTN_PART/MERGE_TMPL`, `_DFLASH2_TOP16_PART/MERGE_TMPL`, `_DFLASH2_SELECT_TMPL`, `_WRITE_TAP_SLICE_BF16_TMPL` |
| `bf16x_qwen4.py:1–1691` | Lossless 12-Bit `bf16x` Format & HC/LM-Head Kernels | `pack_bf16_to_bf16x`, `cuda_dense_bf16x_gemm`, `cuda_bf16x_hc_down_inj`, `cuda_bf16x_hc_up_mix` |
| `cuda_runtime.py:1–1205` | Compilation, Pinned Memory & CUDA Graph Runners | `Qwen4DecodeGraphRunner`, `Qwen4PrefillGraphRunner`, `Qwen4BatchDecodeGraphRunner`, `Qwen4BatchMTPGraphRunner`, `Qwen4DFlash2VerifyGraphRunner`, `SimpleCUDAGraph` |

## 4. Lossless 12-Bit `bf16x` Compression

`lm_head` (`248,320 x 2048` -> `970 MiB` in BF16) and the 80 Hyper-Connection projections (`hc_down` / `hc_up`) are sensitive to quantization error yet strictly memory-bandwidth-bound at small `M`. `bf16x_qwen4.py` compresses BF16 matrices to **12 bits per element (25% bandwidth reduction, 0-bit lossless reconstruction)**:

1. **Tile Packing (`pack_bf16_to_bf16x`)**: Weights are grouped into `8 x 8` micro-tiles matching warp `ldmatrix` / `mma.sync.aligned.m16n8k16` geometry. For each tile:
   - Each BF16 value splits into `(sign[1], exp[8], mantissa[7])`.
   - The `sign + mantissa` (8 bits) packs verbatim into `sm_buf` (`uint2` per 8 elements).
   - If the tile's exponent span fits within 4 bits relative to a per-tile base exponent `hb`, the 4-bit exponent deltas pack into `exp_buf` (`uint32` for 8 elements), and `hdr_buf` records `hb >= 0`.
   - Outlier tiles whose exponent spread exceeds 15 set the sign bit in `hdr_buf` (`h < 0`) and store their exact raw BF16 values in `raw_buf` as a lossless fallback.
2. **Inline PTX Streaming Decode**:
   - `bf16x_ldg` issues predicated `ld.global.nc.L1::no_allocate` vector loads (`v4.u32` on raw fallback, `v2.u32 + u32` on compressed tiles) so streaming weight reads never thrash L1/L2 caches holding activations or KV caches.
   - `bf16x_dec` reconstructs 8 exact BF16 values in registers using `__byte_perm` + `mad.lo.u32` (`bf16x_mad_imm`) with zero branches.
3. **Prefill & Decode Specialization**:
   - Decode LM head reaches **`230.3 GB/s`** inside the 40L CUDA Graph (`84.4%` of GB10 theoretical peak).
   - `cuda_bf16x_hc_down_inj` handles `1 <= M <= 8` in decode (`198.5 GB/s`, `T=4 / T=1 = 1.01x`) and scales across all 48 SMs in prefill (`80x HC down_inj` at `T=1024`: `19.8 ms`).
   - `cuda_bf16x_hc_up_mix` uses a register-reduced `64 x 64` tiling (`178 -> 80` regs, `0B` spills, `210.9 GB/s` decode, `26.5 ms` across 80 prefill calls at `T=1024`).

## 5. NVMe PLE Pipeline and Two-Stage Graph Overlap

Qwen4 places a `160,003,584 x 128` Per-Layer N-gram Embedding (PLE) table at `layers.1`. Storing it in unified LPDDR5X RAM would consume `19.67 GiB` (MXFP8) or `38.15 GiB` (BF16) and displace KV cache capacity. Worse, standard buffered Linux file I/O (`pread` / `mmap`) pulls accessed 4 KiB pages into the OS page cache, causing unbounded unified-memory pressure on DGX Spark.

`ple_nvme.py` eliminates both problems:

1. **`O_DIRECT` + `io_uring` Batch Reader (`_IoUringBatchReader`)**:
   - Opens `ple_packed_mxfp8.bin` with `O_DIRECT` and allocates 4 KiB-aligned bounce buffers.
   - Given a batch of token n-gram hashes (`row_ids` / `batch_row_ids`), missing rows are sorted by disk offset and coalesced into aligned 4 KiB page spans submitted in a single `io_uring_enter` syscall.
   - Verified via Linux `mincore(2)` (`count_resident_pages`) across all tests, CLI runs, and multi-hour server benchmarks: **`mincore_pages = 0`**.
2. **Bounded `2 GiB` S3-FIFO Hot Cache (`PLEStorage`)**:
   - Uses a fixed-memory S3-FIFO (Small/Main/Ghost queues) cache sized by `--ple-cache-mb` (default `2048 MiB`, holding ~15M hot 132 B rows) in pinned/owned memory to serve recurring n-grams without disk I/O while keeping total host RAM strictly bounded.
3. **Two-Stage CUDA Graph Overlap (`PLEPrefetcher` + Graph Runners)**:

```text
Host Thread (PLEPrefetcher) : [ compute n-gram row_ids -> S3-FIFO / O_DIRECT io_uring -> copy to pinned buf ]
                                                    | (overlapped with Layer 0 GPU compute)
GPU Stream (cuGraphLaunch)  : [ Pre-Graph: embed + Layer 0 (GDN+MoE+HC) ] --(event sync)--> [ Post-Graph: H2D PLE + Layers 1..39 + LM Head ]
```

Because `PLE` is consumed at `layers.1`, every decode and verify runner splits the 40-layer forward pass into a **Pre-Graph** (`embed_tokens` + `layers.0`, ~20 graph nodes) and a **Post-Graph** (`layers.1..39` + `lm_head`, ~708–786 graph nodes). Launching the Pre-Graph immediately hides NVMe `io_uring` latency behind Layer 0 compute.

## 6. Zero-ULP Small-M Unification and Two-Phase GDN Verify

### Unified Small-M MXFP8 & MoE Dispatch (Stage 2C)

Naive speculative verification changes floating-point reduction trees between `M=1` (GEMV) and `M=4/8` (GEMM), introducing 1–2 ULP drift that can flip borderline argmax tokens across 40 layers. Stage 2C eliminates this divergence:

- **MXFP8 Dense Projections (`cuda_mxfp8_dense_gemm`)**:
  - `1 <= M <= 12`: Always dispatches `cuda_mxfp8_dense_gemm_smallm_fp32` (256B-coalesced weight loads, zero shared memory, exact FP32 warp reduction). Because `M=1`, `M=4`, `M=8`, and `M=12` execute identical K-reduction order per output row, target logits achieve **0-ULP bit-exact parity across `B=1 == T_v=4 == T_v=8`** (and `B=2 x T_v=4`, `M=8`).
  - `13 <= M <= 16` (e.g., Batched DFlash2 `B=4 x T_v=4`, `M=16`): Dispatches zero-smem W8A16 BF16 Tensor Core `cuda_mxfp8_dense_gemm_smallm_bf16tc`.
  - `17 <= M < 128`: Dispatches W8A16 BF16 Tensor Core `cuda_mxfp8_dense_gemm_tc`.
  - `M >= 128` (Prefill): Dispatches `128 x 128` hardware `sm_121a` W8A8 MXFP8 Tensor Core (`cuda_mxfp8_dense_gemm_128x128_hw`).
- **Routed MoE Dispatch (NVFP4, MXFP8 & Per-Layer Mixed `L0..L13`)**: Layers are independently loaded as either `MXFP8ExpertStack` (`L0..L13` in `v0.12.0` default mixed recipe) or NVFP4 stacks (`L14..L39`), allowing both kernel families to execute natively inside the same captured 40-layer CUDA Graph (`expert_fmt -> "mixed(14mxfp8/26nvfp4)"`):
  - **NVFP4 layers (`L14..L39` or uniform NVFP4)**:
    - `1 <= M <= 4` (decode): Single-kernel fused `cuda_nvfp4_moe_down_wsum_t1` (saves `1.6 ms` GPU time and `120` graph nodes vs compact-grouped on 40L).
    - `5 <= M <= 16` (batch decode & speculative verify): Compact active-expert scheduler `cuda_moe_group_sort_compact` (`grid_y = min(E, M*K)`) + `compact_gu_silu` (`212.3 GB/s`) + `compact_down_nit1_r4` (`201.6 GB/s`, 4 rows/warp, 1 iteration).
    - `M >= 128` (Prefill): **Lossless W4A16 BF16-TC Tiled MoE** (`TILE_M=64, WN=8, K_CHUNK=128`, zero atomics, 100% deterministic) paired with fused `hc_inject_and_grouped_rmsnorm` (BF16 output, `235 GB/s`). Avoids 4-bit activation quantization distortion while delivering bit-identical logits across `chunk = 256 / 512 / 1024` (`cos = 1.00000000`, `max_abs = 0.00e+00`).
  - **MXFP8 layers (`L0..L13` or uniform MXFP8)**: Register-weight V2 `K_STEP=128, TILE_M=128, stripes=8` prefill (`M >= 512`) and `64L R=2` / compact MXFP8 verify kernels.

### Two-Phase Read-Only GDN Verify + Compact Commit

In speculative decoding over 30 GDN layers, each layer holds an FP32 recurrent state of `32 x 128 x 128 x 4 B = 2.0 MiB` (`60 MiB` across 30 layers per slot). Writing speculative states for all `T_v` steps to separate rollback slots (`T_v x 60 MiB` of DRAM traffic) destroys memory bandwidth on GB10.

Instead, the engine runs a **2-phase verify/commit protocol**:

1. **Phase 1 — Read-Only Verify (`_GDN_RECURRENCE_VERIFY_RO_TMPL`)**: Reads each active slot's base FP32 GDN state **read-only** into registers, steps the recurrence through `t = 0 .. T_v-1` purely in registers to emit all `T_v` layer outputs, and writes only the tiny per-step scalar/vector projections (`q/k/v/beta/g`, `CACHE_STRIDE = H_K*128 + H_V*128 + 2*H_V` floats per step) to a compact `step_cache`. Zero extra state writes during verify.
2. **Phase 2 — Compact Commit (`_GDN_RECURRENCE_COMMIT_TMPL`)**: After rejection sampling determines `n_accept` (`1 <= n_accept <= T_v`), a lightweight `SimpleCUDAGraph` replays only `n_accept` steps from `step_cache` in-place onto `state_base` across all 30 GDN layers in **`0.663 ms`** total GPU time.

## 7. Speculative Decoding: Hybrid MTP & Multi-Way Batched DFlash2

### Built-in 1-Layer Hybrid MTP (`--mtp`, default `K=2`)

- Uses Qwen4's native 1-layer QSA MTP head (`MTPWeights`) plus an NVFP4 draft LM head (`cuda_nvfp4_smallm_gemm`).
- Managed uniformly for `B in {1, 2, 4}` by `Qwen4BatchMTPGraphRunner`, with per-slot private rollback buffers (`phys(slot, t) = slot if t==0 else (max_batch + slot*(T_v-1) + (t-1))`) and seamless dynamic transitions across arbitrary slot subsets (`B=1 <-> B=2 <-> B=4`).

### Pure-TinyGrad DFlash2 (`--dflash2`, `RadixArk/Qwen4-35B-A3B-Dflash2`)

`dflash2_qwen4.py` implements the 5-layer block-diffusion speculative drafter (`block_size = 8`, `depth = 7` drafted tokens per cycle, `sliding_window = 2048`, `selector_rank = 256`, `selector_top_k = 16`, `head_dim = 128`, MXFP8 weights by default) completely in TinyGrad + `sm_121a` CUDA kernels:

1. **Target Feature Taps**: During target prefill and verify, `_WRITE_TAP_SLICE_BF16_TMPL` captures post-HC-mix hidden states at `tap_capture_layers = tuple(k + 1 for k in target_layer_ids)` into a per-slot ring buffer (`win = 2048`) and ingests them via `_DFLASH2_CONV_TMPL` + `_DFLASH2_CTX_KV_TMPL` (`0.179 ms` GPU).
2. **5-Layer Block-Diffusion Draft Graph**: Captured as a `SimpleCUDAGraph` executing all 5 drafter layers (`_DFLASH2_BLOCK_QKV_TMPL`, split-K `_DFLASH2_ATTN_PART/MERGE_TMPL`, `_DFLASH2_TOP16_PART/MERGE_TMPL` + `_DFLASH2_SELECT_TMPL`, `_DFLASH2_SWIGLU_TMPL`) followed by the NVFP4 draft LM head (`1.369 ms / 209.1 GB/s`). Total 5L `draft_graph` latency: **`2.931 ms`**.
3. **Adaptive `T_v in {4, 8}` (`B=1`)**: Each request tracks an exponential moving average of accepted tokens (`dflash2_ema_acc`). High-acceptance regimes (code, structured reasoning) run `T_v=8` (`30.789 ms` full GPU step: `2.931 draft + 0.179 ingest + 0.663 commit + 27.016 verify`); low-acceptance regimes (dense prose, multilingual) dynamically drop to `T_v=4` (`26.825 ms` full GPU step: `23.052 ms` verify) without recompiling or breaking 0-ULP target parity (`B=1 == T_v=4 == T_v=8`).
4. **Multi-Way Batched DFlash2 (`B=2`, Native `B=3` & `B=4` in `server_qwen4.py`)**:
   - **`B=2` (`T_v=4, M=8`)**: Stays inside the `1 <= M <= 12` exact-FP32 MXFP8 regime, preserving **0-ULP bit-exact parity against `B=1`**.
   - **Native `B=3` (`T_v=4, M=12`)**: Captured directly for `3`-request batches (avoiding `B=4` padding), using `M=3` NVFP4 `shx` draft LM head, `prefer_bf16tc=use_ro_gdn` (`M=9..12`), and 128-thread TC Split-K Union QSA (`41.15 ms/step`, `233.9 tok/s` on 40L Tree E2E).
   - **`B=4` (`T_v=4, M=16` / `T_v=8, M=32`)**: Target verify uses `_MXFP8_GEMM_SMALLM_BF16TC_SHX_TMPL` (`M <= 32`), `bf16x_hc_down_inj` K-split (`17 <= M <= 32`), `cuda_bf16_router_tc` + fused 0-ULP router/sort, GDN tree SMEM staging, and compact NVFP4 MoE (`287.0 tok/s` @ `4x4`, `251.6 tok/s` @ `4x8`); the batched drafter projects all `4 x 7 = 28` draft positions (`M=28`) in a **single weight-read** NVFP4 draft LM head kernel (`_NVFP4_SMALLM_GEMM_SHX1R_TMPL`, `shx1r` shared-X single-read).
   - Warmup pre-captures graphs for `B=1..max_batch` (`B=1` at `T_v=8` & `T_v=4`, plus `B=2, 3, 4` up to `max_batch` at `T_v=4` and Tree modes), plus compact decode fallback graphs for requests nearing `max_context`.
5. **Device-Resident Acceptance + GPU-Driven Ingest Overlap (`cuda_dflash2_accept_block`, `step_device_accept`)**: For standard unpenalized sampling (`1 <= top_k <= top_k_out` or `temperature <= 0`), `_DFLASH2_ACCEPT_BLOCK_TMPL` evaluates greedy or lossless Sun et al. Block Verification on GPU (`Philox-4x32-10` PRNG, unified 0-temp & tie-safe `df2_filter_row` / `df2_sample_cat64`), writes accepted tokens and ingest metadata directly into device buffers, and overlaps GPU-driven DFlash2 tap ingest (`run_ingest_taps_batch_dev`) before syncing only the compact `(B, T_v + 1)` packed emission array (opt-out via `--no-device-accept`; penalized or wide `top_k > 64` traffic falls back seamlessly to host/certified paths).

## 8. Execution Contracts and Prefix Checkpoint Cache

### Dual Execution Contracts

The repository enforces two cleanly separated execution contracts so core model parity never drifts from serving defaults:

- **Contract A (Core API & CLI: `load_qwen4_packed()`, `run_qwen4.py`)**:
  - Defaults to `enable_mtp=False`, pure `B=1` 2-stage overlapped CUDA Graph (Gates 1, 2, 3).
  - Speculative decoding is opt-in via `--mtp` (`K=2`, `verify_moe=grouped`, `draft_lm_head=nvfp4`) or `--dflash2 <dir>`.
  - Multi-way batching (`generate_batch_greedy()` / `--bench-batch 1,2,4,8`) uses unified `batch_meta` heterogeneous-position graphs and automatically frees old KV buffers on `batch_size` resize.
- **Contract B (OpenAI HTTP Server: `server_qwen4.py` / `serve.sh`)**:
  - Defaults to `max_context=262144`, `max_batch=4`, `prefill_chunk=1024`, `mtp=True (K=2)` (superseded when `--dflash2` is passed; opt-in Hybrid Tree+Block verification via `--dflash2-tree` / `DFLASH2_TREE=1`), `PrefixCheckpointCache` (`48` entries / `6.0 GiB` with `capture_limit_bytes` SSD-tier awareness and 64-token aligned split-point capture/restore), chunked prefill interleaving (`1024`-token chunks interleaved between active decode steps to prevent head-of-line blocking), native Vision (`--vision` auto-loaded when `visual.safetensors` is present; opt-out via `--no-vision`; `--allow-local-images` defaults to true only on loopback binds), and Qwen4 thinking defaults (`default_reasoning_effort=high` with optional upper-bound clamping via `--max-reasoning-effort` / `MAX_REASONING_EFFORT`, `default_max_tokens=16384`, `default_temperature=0.6`, `serve.sh` `DEFAULT_THINKING_TEMPERATURE=0.9`, `default_top_p=0.95`, `default_top_k=20`).
  - **Split Thinking / Output Temperature (`v0.2.0`)**: Per-request `"thinking_temperature"` (`null` disables) and CLI `--default-thinking-temperature` apply a higher sampling temperature only while `req.in_thinking` is true, automatically switching back to `temperature` once `</think>` closes. Explicit greedy requests (`temperature=0.0` or `top_k=1`) are never overridden.
  - **GPU Exact Top-64 Sampling**: Inside the CUDA Graph, `cuda_topk_batch_f32` (`K=64`) returns sorted top-64 probabilities/indices so requests with `temperature > 0`, `1 <= top_k <= 64`, and no frequency/presence/repetition penalties avoid `4–12 MB` FP32 logits DtoH transfers. Explicit `top_k=0`, `top_k > 64`, or any penalty falls back automatically to full 248,320-vocab FP32 sampling.
  - **DFlash2 Context Copy** skips the drafter when every active slot has a history match of at least 10 tokens and a continuation that fills the verifier (3 tokens at `T_v=4`, 7 at `T_v=8`). The full batch uses the neural drafter when any slot falls short. A copy-triggered increase to `T_v=8` requires a seven-token continuation in every active DFlash2 slot.
- **Native Multimodal Vision & 3D Interleaved MRoPE (`vision_qwen4.py`, `v0.2.0`)**:
  - **Zero-Dependency Image Pipeline**: Decodes base64 data URLs, HTTP(S) URLs, and (when allowed) local images via optional `PIL` or system shared libraries (`libjpeg.so.8`, `libpng16.so.16` + pure-Python fallback, `libwebp.so.7`, BMP/PPM), resizes with Catmull-Rom antialiased bicubic interpolation, and runs the 27-layer `Qwen4VisionModel` (`H=1152`, `2x2` spatial merger -> `2048`) with `q4_vit_qkv_rope` and `q4_vit_flash_attn`.
  - **3D MRoPE & Prefill Integration**: `compute_rope_index` and `compute_interleaved_mrope_cos_sin` write per-slot cosine/sine tables using windowed/lazy updates (`512`-row initial tail window, `2048`-row lazy growth, dirty high-water mark reset on slot clear) via `rope_slot_stride` (synchronized on the CUDA stream via `_write_rope_segment` / `pf_runner.sync()`), scatter vision embeddings at `<|image_pad|>` while preserving raw `input_ids` for NVMe PLE lookup, persist multimodal `rope_delta` + tail MRoPE slices across checkpoints, and bypass text-only HTTP radix prefix reuse for multimodal requests to isolate visual embeddings cleanly across concurrent slots.
- **Shared Contracts**:
  - **Stop tokens**: Default `stop_ids = {eos_token_id, eot_token_id} = {248044, 248046}` whenever unspecified.
  - **Prefill precision**: `prefill_w4a4_moe=False`, `prefill_chunk_size=1024` (W8A8 MXFP8 dense + lossless W4A16 BF16-TC MoE; bit-identical across `chunk=256/512/1024`). Experimental W4A4 FP4-TC MoE remains opt-in via `prefill_w4a4_moe=True`.
  - **QSA KV Cache (`--kv-format {fp16,nvfp4}`)**: Defaults to lossless `fp16` (`256K` baseline; `1M` `u64` index verified). Opt-in `--kv-format nvfp4` stores block-16 E2M1 K/V payloads + unsigned E4M3 scales (`3.56x` smaller KV memory), fused directly into QSA prep and quantized/dequantized on GPU inside prefill TC, split-K decode, and fallback attention kernels.

### Radix `PrefixCheckpointCache` (`32 MiB` Pinned Staging + Optional `O_DIRECT` SSD Tier)

Multi-turn agent loops repeatedly re-send long conversation prefixes. `PrefixCheckpointCache` (`model_qwen4.py`, backed by `RadixPrefixCache` in `prefix_radix.py`) splits and indexes shared prefixes in a compressed radix tree, deduplicates full `256`-token QSA KV blocks across diverging turns, and snapshots/restores all **11 GPU state families** bit-for-bit (`max_abs = 0.0`, supporting both `fp16` and `nvfp4` KV formats):

- 30L GDN FP32 recurrence states + causal conv1d tail states
- Layer 1 PLE dilated conv1d state (`D=3`, exact `mod 4` phase preservation)
- 10L QSA K/V caches (FP16 payloads or NVFP4 codes + E4M3 scales) + compressed indexer `idx_k_blk` & `idx_k_ring` tails (`pos > 2048` and arbitrary non-4-aligned split positions)
- Optional 1L MTP QSA KV + indexer state, OR DFlash2 target-tap ring buffer (`dflash2_ring_u16`)

Transfers stream through a reusable **`32 MiB` pinned host staging buffer** (`_alloc_pinned_np`), cutting capture latency on a `113.9 MiB` (`pos=2290`) state snapshot from `~542 ms` (pageable) to **`30.7 ms` median (`9.5 ms` warm)** and restore to **`17.2 ms` median** (`17.7x–57x` speedup), with `0.0` bit error against cold execution. When configured (`--prefix-ssd-dir`, `--prefix-ssd-gb`), RAM pressure asynchronously spills evicted blocks and recurrent snapshots to 4 KiB-aligned `os.O_DIRECT` SSD files with CRC32 headers (`mincore = 0`, bounded disk LRU eviction).
