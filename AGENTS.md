# AGENTS.md — qwen4-35b-a3b-dgx-spark-tinygrad

Repository-specific operating rules, parity contracts, and verification gates for Qwen4-35B-A3B on NVIDIA DGX Spark (GB10, `sm_121a`).

---

## 1. Hard Engineering Invariants

1. **Pure TinyGrad & Public Boundary**:
   - Runtime uses stock `tinygrad`, NumPy, and Python stdlib. Zero PyTorch, `transformers`, `vLLM`, `llama.cpp`, `cuBLAS`, or `CUTLASS` runtime dependencies.
   - Public repository must stay 100% self-contained (zero imports of private infrastructure or parity packages), and must keep ledgers/docs free of host paths, hostnames, IPs, or local ports.
   - Canonical `spec_scheduler.py` is kept stdlib-only and verbatim with zero model/framework imports.
2. **Kernel Safety & `sm_121a` Spill Gate**:
   - Every CUDA kernel must compile with **`0 bytes spill stores, 0 bytes spill loads`** under `nvcc -arch=sm_121a --ptxas-options=-v` (verified via `scripts/eval_gb10.py --mode static` and `test_hibana_ideas_qwen4.py --cpu-only`).
   - Pointer-only ABI, no unguarded shared-memory races, and no dead kernel sprawl.
3. **Intra-Version Parity & Sampling Contract**:
   - Prefill vs decode, greedy vs MTP / DFlash-2, and `B=1` vs multi-way batching must match bit-for-bit (`0B` KV/GDN/assistant state diff and exact token parity) on identical arithmetic paths (`M <= 8` FP32 verify; `M >= 9` BF16-TC paths assert finiteness, ring sync, and matched reference behavior).
   - In sampled mode, `conf` confidence scheduling reads pre-draw `cand_buf` unary logits scaled by `1 / temperature` so `T_v` selection never depends on sampled draft outcomes; note that the pre-existing DFlash-2 draft/accept path still derives both draft and accept seeds from the request RNG (not yet isolated per committed position across `MTP=0`/`MTP=1`-style byte-exact sampled parity).
4. **Execution, GPU Lock & Workspace Hygiene**:
   - Interpreter: Python 3.12 virtualenv with `tinygrad` (including `Ops.ALLOC`) and `numpy`.
   - Never write to `/tmp`; put temporary scratch files under `.test_scratch/` (delete before committing) or a user-private state directory.
   - Always acquire cooperative GPU exclusivity before exclusive GB10 runs, never disturb unrelated live services, and release the lock cleanly on exit.
   - Single-variable commits only; no AI-attribution commit trailers.
   - Independent code reviews use direct Astra 6.3 (`codex exec -m gpt-6.3-astra --effort high -s read-only`, performing the review directly without delegating); do NOT use Claude Opus (blocked by Anthropic safety classifiers on LLM inference optimization reviews; owner decision 2026-12-25).

---

## 2. Standard Verification Gates

- **Gate 0 (Offline CPU + static `nvcc`)**: `py_compile`, `bash -n serve.sh`, canonical `spec_scheduler.py` drift check (`MATCH`), offline unit tests (`DEV=CPU CUDA_VISIBLE_DEVICES=""`), `test_hibana_ideas_qwen4.py --cpu-only`, and `scripts/eval_gb10.py --mode static` (`0B/0B` spill).
- **Gate 1–3 (GB10 GPU)**: real 40L parity (`B=1` greedy `0B` KV/GDN/PLE/idx/ring parity, `B=2 max_tv=4 (M=8)` pure FP32 exact tokens vs `B=1`, `B=2/4 (M>=9 BF16-TC)` finiteness, ring sync, and matched reference diagnostics, plus sampled finiteness/ring sync and distribution-unbiasedness CPU regression) plus controlled `ABBA` throughput comparison before promotion.
- **Review**: direct Astra 6.3 read-only review returning `VERDICT: PASS (0 P0/P1)`.
