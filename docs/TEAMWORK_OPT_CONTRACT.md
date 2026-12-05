# Zero-Loss Autonomous Codebase Optimization Contract (`/teamwork` + Neon)

This contract defines the rules, baseline, trust boundary, and prioritized target backlog for running a DuoDiscover-style `/teamwork` autonomous optimization campaign on `qwen4-35b-a3b-dgx-spark-tinygrad` using **Gemini Neon** (replacing Carbon) on a single NVIDIA DGX Spark (`sm_121a`, 128 GiB unified LPDDR5X, ~235-244 GB/s practical DRAM ceiling).

---

## 1. Frozen Baseline (`feat/dflash2-perf`, v4 Zero-Loss)

All candidate improvements must be measured against this verified baseline:

| Metric | Verified Baseline (`v4 zero-loss`) | Source |
|---|---:|---|
| 40L `B=4 cur_tv=4` (`temp=0.6`, 40 steps) | **`55.64 ms/step`** (`44.48 tok/s/stream`, **`177.9 tok/s`** agg) | `scripts/teamwork_eval.py --mode fast` |
| 40L `B=4 cur_tv=8` (`temp=0.6`, 40 steps) | **`76.55 ms/step`** (`37.89 tok/s/stream`, **`151.5 tok/s`** agg) | `scripts/teamwork_eval.py --mode fast` |
| 40L `B=1 PY_code` 64-tok Greedy Parity | **0-ULP bit-exact** (`fixed8=True`, `adaptive=True`, `96-tok 8==adapt=True`) | `scripts/teamwork_eval.py --mode fast` |
| `10x` QSA Radix Top-K (`pos=4096`) | **`0.10 ms`** (`0-ULP` exact) | `test_dflash2_qwen4.py` |
| Deferred GDN Commit (`B=4` steady) | **`0.00 ms`** (`0-ULP` exact) | `test_dflash2_qwen4.py` |
| PTXAS Register Spills (`sm_121a`) | **`0B/0B`** across **158/158** audited kernels | `test_m0_qwen4.py` + `--mode static` |
| Needlefish `public87` (`262K`, `c=4`, 261 draws) | **`92.62%`** balanced (`0.00%` FP), **`1h49m51s`** wall (`100.8s` mean, **`33.71 tok/s`**, `dflash2_avg_accepted = 1.567`, `PLE mincore = 0`) | `docs/BENCHMARKS.md` |

---

## 2. Allowlisted Mutable Paths

Only the following files may be edited by Workers / Combiners during a campaign:

- `bf16x_qwen4.py`
- `cuda_kernels_qwen4.py`
- `cuda_runtime.py`
- `model_qwen4.py`
- `dflash2_qwen4.py`
- `ple_nvme.py`
- `server_qwen4.py`
- `test_dflash2_qwen4.py`
- `test_server_qwen4.py`

Branches:
- All campaign work runs on dedicated branches off `feat/dflash2-perf`.
- Never modify `main`. Never push to any remote without explicit owner approval.

---

## 3. Non-Negotiable Zero-Loss & Anti-Gaming Gates

Any candidate failing **any** gate below is automatically **REJECTED** by the Evaluator and Victory Auditor:

1. **Zero Target Precision Loss**:
   - Keep `B=1` (`M <= 12`) on exact-FP32 accumulation (`smallm_fp32` + `compact` MoE); `B=1 PY_code` 64-tok greedy must remain **0-ULP bit-exact** (`fixed8=True`, `adaptive=True`).
   - Keep `B=4` (`13 <= M <= 32`) target verify on W8A16 BF16-TC (`mxfp8`) + W4A16 BF16-TC MoE (`nvfp4`) + lossless 12-bit `bf16x` LM head & HC. Non-tie 40L slots must hold `cos >= 0.9999` vs `B=1`; individual modified kernels must pass unit parity `cos >= 0.99995` vs FP32 reference.
   - Keep lossless FP16 QSA KV cache (do **not** switch to FP8 KV).
   - Keep lossless Leviathan `min(1, p/q)` speculative rejection sampling (modifying proposal distribution `q` is valid and mathematically lossless as long as the exact `q(d)` and `q` support are passed into `_leviathan_accept_or_resample`).
2. **Hardware & Memory Invariants**:
   - **`0B/0B` PTXAS register spills** (both store and load) across 100% of compiled `sm_121a` kernels (`nvcc --ptxas-options=-v`).
   - **`PLE mincore_pages == 0`** (strict `O_DIRECT` + `io_uring`, zero Linux page-cache leakage).
   - No `compute-sanitizer` regressions or shared-memory race conditions.
3. **Repository & Dependency Hygiene**:
   - Pure stock upstream TinyGrad (`tinygrad/tinygrad@bbb064c`) + NumPy + Python 3.12 stdlib only.
   - Static imports only; zero CJK characters in tracked code/comments/docs; zero hardcoded local paths or temporary system directories.
4. **Full Regression Pass**:
   - All 4 regression suites must pass sequentially: `test_m0_qwen4.py`, `test_dflash2_qwen4.py`, `test_batch_multiway_qwen4.py`, `test_server_qwen4.py`.

---

## 4. Team Roles & Single-GPU Serialization Protocol

Adapted from DuoDiscover `/teamwork` for **Gemini Neon** on a single GB10 GPU:

- **Sentinel (`/teamwork` router)**: Locks this contract, records baseline noise spread, and relays mid-run priority steers.
- **Orchestrator**: Coordinates workers without editing code; deduplicates targets, cross-seeds confirmed wins, spawns Combiners to compose disjoint wins, and retires stalled slots.
- **Parallel Branched Workers (`workspace: "branch"`)**: Independently profile bottlenecks, co-discover target + fast yardstick, edit code, and run CPU-only static verification (`scripts/teamwork_eval.py --mode static`) completely in parallel.
- **On-Demand Critic & Analyst (read-only)**: Audits worker yardsticks for Goodhart gaming, checks Leviathan mathematical exactness on proposal changes, and diagnoses fleet plateaus.
- **Clean-Room Evaluator (Single-GPU Trust Boundary)**:
  - Because DGX Spark has **one GB10 GPU**, concurrent GPU benchmarks contend on `235 GB/s` DRAM bandwidth and invalidate timings.
  - All GPU runs (`--mode fast`, `--mode mid`, and `public87` outer-loop confirmations) MUST acquire the exclusive file lock (`~/.local/state/qwen4-teamwork/gpu.lock`) enforced automatically by `scripts/teamwork_eval.py`.
  - Before starting a GPU evaluation session, pause any co-resident production inference server so the evaluator has uncontested unified memory and DRAM bandwidth; restore the production service once evaluation completes.
- **Victory Auditor**: Independently verifies the final allowlisted diff against every gate in Section 3 and re-runs `--mode mid` from scratch before publishing the winning branch.

---

## 5. Prioritized Full-Stack Optimization Backlog (Zero-Loss)

Ordered by measured end-to-end `c=4` impact and analytical headroom:

1. **DFlash2 Speculative Acceptance Rate (`1.567 -> 2.5+` zero-loss)**:
   - **Proposal/Target Filter Alignment**: Apply `top_p` and `min_p` truncation inside `cuda_dflash2_top16_select` (`cuda_kernels_qwen4.py`) so proposal `q` matches target `p` support (eliminates `p(d)=0` tail rejections while preserving exact Leviathan `min(1, p/q)` distribution).
   - **Draft LM Head Precision A/B**: Measure `draft_lm_head=bf16x` vs `nvfp4` on `B=4` real workloads; if `bf16x` recovers `>= 0.25` acceptance per step at `< 2 ms` extra cost, end-to-end tok/s increases substantially.
   - **Intermediate `cur_tv in {5, 6}` & Adaptive Thresholds**: Add `cur_tv=5/6` verify graphs (`M=20/24`) and lower the `B=4` adaptive promotion threshold in `server_qwen4.py` (currently `ema >= 2.55/3.0`, which locks 97% of `B=4` steps at `tv=4`).
   - **2-Branch / Small-Tree Verification**: Test a compact 2-branch root tree (e.g., `1 + 2 + 2` tokens within `M=20` budget) to lift acceptance on high-entropy first-turn tool calls (`acc=1.18`).

2. **Routed NVFP4 MoE (`24.8 ms` -> `~19 ms` on `4x4`, ~60% of GPU time)**:
   - Cold-DRAM physics floor for ~62 unique experts is `18.7 ms` vs `24.8 ms` measured (`~6 ms` headroom).
   - Explore L2 cache eviction policies (`ld.global.nc.L1::evict_first` on streaming expert weights, persistent activations), split-K / CTA scheduling for `TILE_M=16/32`, and fusing `moe_group_sort_tiles` + `gu` / `down` + `scatter_add`.

3. **PLE USB/NVMe I/O Overlap (`~3.8 ms/step` exposed on `4x4`)**:
   - Currently `ple=5.09 ms` only hides behind `vpre=1.26 ms`.
   - Optimize `ple_nvme.py` S3-FIFO / LFU retention for shared coding/JSON vocabulary tokens and explore speculative cross-step PLE prefetching.

4. **Serving-Level Scheduling (`server_qwen4.py`)**:
   - Interleave chunked prefill slices with active decode batches so one 5K-token prefill does not stall 3 concurrent decoding streams during `c=4` multi-turn agent workloads.

5. **GDN / Drafter 5L / LM Head (`~2-3 ms/step` headroom)**:
   - Fuse `GDN in_proj` + `conv1d`, tune `nt_use=2` K-tiling, and fuse Drafter 5L attention/MLP stages.

---

## 6. Clean-Room Evaluator Usage

```bash
export DEV=CUDA HCQ_RUNTIME_DEV=CPU:CLANG PATH=/usr/local/cuda/bin:$PATH
export PYTHONPATH=$PWD:/path/to/tinygrad
export QWEN4_MODEL_DIR=/path/to/qwen4/packed
export QWEN4_DFLASH2_DIR=/path/to/qwen4/dflash2

# 1. Parallel-safe CPU static gate (syntax + hygiene + PTXAS 0B/0B spill audit)
python scripts/teamwork_eval.py --mode static --json-out ~/.local/state/qwen4-teamwork/static.json

# 2. GPU-locked fast 40L yardstick (~60s: B=4 4x4/4x8 wall + acc + parity + B=1 0-ULP + PLE mincore)
python scripts/teamwork_eval.py --mode fast --json-out ~/.local/state/qwen4-teamwork/fast.json

# 3. GPU-locked mid-loop clean-room verification (static + fast + all 4 regression suites)
python scripts/teamwork_eval.py --mode mid --json-out ~/.local/state/qwen4-teamwork/mid.json
```

Outer-loop Victory Audit: after `--mode mid` confirms a composed win, run the full 261-draw `262K` `c=4` Needlefish `public87` suite against an isolated `server_qwen4.py` instance and verify `score-v2` parity (`>= 91.5%`, `0.00%` FP), `PLE mincore == 0`, and improved wall time / decode throughput.
