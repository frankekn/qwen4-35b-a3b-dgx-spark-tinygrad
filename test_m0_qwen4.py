"""M0 comprehensive offline unit tests and sm_121a 0-spill audit for Qwen4-35B-A3B."""

from __future__ import annotations

import math
import os
from pathlib import Path
import re
import subprocess
import time
import unittest
from unittest.mock import patch

import numpy as np
from tinygrad import Device, Tensor, dtypes

from bf16x_qwen4 import (
  cuda_bf16x_hc_down_inj,
  cuda_bf16x_hc_up_mix,
  cuda_dense_bf16x_gemm,
  pack_bf16_to_bf16x,
)
from cuda_kernels_qwen4 import (
  cuda_bf16_linear,
  cuda_bf16_ple_decode,
  cuda_causal_conv1d_silu_inplace,
  cuda_gdn_recurrence_fused_inplace,
  cuda_grouped_rmsnorm,
  cuda_grouped_rmsnorm_bf16,
  cuda_hc_inject_add,
  cuda_hc_inject_and_grouped_rmsnorm,
  cuda_moe_group_sort,
  cuda_moe_group_sort_tiles,
  cuda_moe_init_shared_out,
  cuda_moe_weighted_sum_add,
  cuda_mxfp8_dense_gemm,
  cuda_mxfp8_gate_up_silu,
  cuda_mxfp8_ple_decode,
  cuda_nvfp4_moe_down_wsum_t1,
  cuda_nvfp4_moe_gate_up_silu,
  cuda_nvfp4_moe_grouped_down,
  cuda_nvfp4_moe_grouped_fp4tc_down_add,
  cuda_nvfp4_moe_grouped_fp4tc_gu,
  cuda_nvfp4_moe_grouped_gate_up_silu,
  cuda_nvfp4_moe_tiled_bf16tc_down,
  cuda_nvfp4_moe_tiled_bf16tc_gu,
  cuda_nvfp4_ple_decode,
  cuda_nvfp4_sep_gemv,
  cuda_ple_gate_and_norm,
  cuda_qsa_flash_attn,
  cuda_qsa_indexer_topk,
  cuda_qsa_prep_and_cache_update_fused,
  cuda_qsa_update_idx_blocks,
  cuda_quant_mxfp8,
  cuda_quant_nvfp4,
  cuda_rmsnorm_gated_sigmoid,
  cuda_router_topk,
  get_kernel_sources,
)
from cuda_runtime import (
  _supports_hw_fp4,
  _supports_sm12x_block_scaled_mma,
)
from ple_nvme import (
  PLEPrefetcher,
  PLEStorage,
  batch_row_ids,
  count_resident_pages,
  decode_ple_rows_f64,
)
from quant_sm121 import (
  dequant_mxfp8,
  dequant_nvfp4,
  get_quant_kernel_sources,
  quantize_mxfp8_cuda,
  quantize_mxfp8_np,
  quantize_nvfp4_cuda,
  quantize_nvfp4_np,
)
from tokenizer_qwen4 import load_qwen4_tokenizer

REPO_ROOT = Path(__file__).resolve().parent
SCRATCH = REPO_ROOT / ".test_scratch"


def _cos_sim(a: np.ndarray, b: np.ndarray) -> float:
  af = a.astype(np.float64).reshape(-1)
  bf = b.astype(np.float64).reshape(-1)
  return float(np.dot(af, bf) / (np.linalg.norm(af) * np.linalg.norm(bf) + 1e-18))


def _bf16_tensor(arr_f32: np.ndarray, device: str = "CUDA") -> Tensor:
  u16 = (np.ascontiguousarray(arr_f32, dtype=np.float32).view(np.uint32) >> 16).astype(np.uint16)
  return Tensor(u16, dtype=dtypes.uint16, device=device).bitcast(dtypes.bfloat16).realize()


def _bf16_round_f64(arr_f32: np.ndarray) -> np.ndarray:
  u16 = (np.ascontiguousarray(arr_f32, dtype=np.float32).view(np.uint32) >> 16).astype(np.uint16)
  return (u16.astype(np.uint32) << 16).view(np.float32).astype(np.float64)


class TestM0Qwen4(unittest.TestCase):
  def test_01_quant_nvfp4_and_mxfp8(self):
    rng = np.random.default_rng(101)
    for shape in ((512, 2048), (2048, 512)):
      w = (rng.standard_normal(shape) * 0.04).astype(np.float32)
      w[0, :32] = 0.0  # zero block edge case

      # NVFP4 GPU vs CPU
      w_np, s_np, s2_np = quantize_nvfp4_np(w)
      wg_t, sg_t, s2g_t = quantize_nvfp4_cuda(Tensor(w, device="CUDA").realize())
      Tensor.realize(wg_t, sg_t, s2g_t)
      dq_np = dequant_nvfp4(w_np, s_np, s2_np)
      dq_gpu = dequant_nvfp4(wg_t.numpy(), sg_t.numpy(), float(s2g_t.numpy()[0]))
      self.assertLess(float(np.max(np.abs(dq_np - dq_gpu))), 1e-6, f"NVFP4 GPU vs CPU mismatch on {shape}")
      cos4 = _cos_sim(w, dq_gpu)
      self.assertGreater(cos4, 0.994, f"NVFP4 cos too low: {cos4}")

      # MXFP8 GPU vs CPU
      w8_np, s8_np = quantize_mxfp8_np(w)
      w8g_t, s8g_t = quantize_mxfp8_cuda(Tensor(w, device="CUDA").realize())
      Tensor.realize(w8g_t, s8g_t)
      dq8_np = dequant_mxfp8(w8_np, s8_np)
      dq8_gpu = dequant_mxfp8(w8g_t.numpy(), s8g_t.numpy())
      self.assertLess(float(np.max(np.abs(dq8_np - dq8_gpu))), 1e-6, f"MXFP8 GPU vs CPU mismatch on {shape}")
      cos8 = _cos_sim(w, dq8_gpu)
      self.assertGreater(cos8, 0.999, f"MXFP8 cos too low: {cos8}")

  def test_02_sm121a_zero_spill_audit(self):
    audit_dir = SCRATCH / "ptxas_audit"
    audit_dir.mkdir(parents=True, exist_ok=True)
    sources = {}
    sources.update(get_kernel_sources())
    sources.update(get_quant_kernel_sources())
    arch = os.environ.get("QWEN4_NVCC_ARCH", "sm_121a")
    print(f"\n=== Qwen4-35B-A3B {arch} PTXAS 0-Spill Audit ({len(sources)} kernels) ===", flush=True)
    failures = []
    for kname, src in sources.items():
      cu_path = audit_dir / f"{kname}.cu"
      ptx_path = audit_dir / f"{kname}.ptx"
      cu_path.write_text(src, encoding="utf-8")
      proc = subprocess.run(
        ["nvcc", f"-arch={arch}", "--ptxas-options=-v", "-cubin", str(cu_path), "-o", str(ptx_path)],
        capture_output=True, text=True, check=False,
      )
      cu_path.unlink(missing_ok=True)
      ptx_path.unlink(missing_ok=True)
      if proc.returncode != 0:
        failures.append(f"{kname}: nvcc failed: {proc.stderr[-300:]}")
        continue
      txt = proc.stderr + proc.stdout
      m_reg = re.search(r"Used (\d+) registers", txt)
      m_sp = re.search(r"(\d+) bytes spill stores,\s*(\d+) bytes spill loads", txt)
      m_smem = re.search(r"(\d+) bytes smem", txt)
      regs = int(m_reg.group(1)) if m_reg else -1
      ss = int(m_sp.group(1)) if m_sp else 0
      sl = int(m_sp.group(2)) if m_sp else 0
      smem = int(m_smem.group(1)) if m_smem else 0
      print(f"  [ptxas] {kname:36s}: regs={regs:3d} smem={smem:6d}B spills={ss}B/{sl}B", flush=True)
      if ss > 0 or sl > 0:
        failures.append(f"{kname}: spills={ss}B/{sl}B")
    self.assertEqual(failures, [], f"Spill/compile failures: {failures}")

  def test_03_gdn_qwen4_group2(self):
    rng = np.random.default_rng(103)
    H_K, H_V, D = 16, 32, 128  # Qwen4 GROUP = 32 // 16 = 2
    conv_dim = H_K * 256 + H_V * 128  # 8192
    v_dim = H_V * 128  # 4096
    total_dim = conv_dim + v_dim + 2 * H_V  # 12352
    T = 64

    fused = (rng.standard_normal((1, T, total_dim)) * 0.15).astype(np.float32)
    w_conv = (rng.standard_normal((conv_dim, 4)) * 0.25).astype(np.float32)
    a_log = rng.uniform(-3.0, -0.5, size=(H_V,)).astype(np.float32)
    neg_exp_a = (-np.exp(a_log)).astype(np.float32)
    dt_bias = rng.uniform(-0.5, 0.5, size=(H_V,)).astype(np.float32)
    norm_w = (rng.standard_normal((D,)) * 0.1 + 1.0).astype(np.float32)

    # Exact FP64 sequential reference
    conv_st = np.zeros((3, conv_dim), dtype=np.float64)
    gdn_st = np.zeros((H_V, D, D), dtype=np.float64)
    ref_out = np.zeros((T, H_V * D), dtype=np.float64)
    for t in range(T):
      x_t = fused[0, t, :conv_dim].astype(np.float64)
      win = np.vstack([conv_st, x_t[None, :]])  # [4, conv_dim]
      acc = np.sum(win * w_conv.T.astype(np.float64), axis=0)
      c_t = acc / (1.0 + np.exp(-acc))
      conv_st = np.vstack([conv_st[1:], x_t[None, :]])

      q = c_t[:H_K * D].reshape(H_K, D)
      k = c_t[H_K * D:2 * H_K * D].reshape(H_K, D)
      v = c_t[2 * H_K * D:].reshape(H_V, D)
      q = q / np.sqrt(np.sum(q * q, axis=-1, keepdims=True) + 1e-6) / math.sqrt(D)
      k = k / np.sqrt(np.sum(k * k, axis=-1, keepdims=True) + 1e-6)
      b_vec = fused[0, t, conv_dim + v_dim:conv_dim + v_dim + H_V].astype(np.float64)
      a_vec = fused[0, t, conv_dim + v_dim + H_V:].astype(np.float64)
      z_vec = fused[0, t, conv_dim:conv_dim + v_dim].reshape(H_V, D).astype(np.float64)
      for hv in range(H_V):
        hk = hv // 2
        bt = 1.0 / (1.0 + math.exp(-b_vec[hv]))
        av = a_vec[hv] + float(dt_bias[hv])
        sp = math.log1p(math.exp(av)) if av < 20.0 else av
        dec = math.exp(float(neg_exp_a[hv]) * sp)
        gdn_st[hv] *= dec
        kv_mem = gdn_st[hv] @ k[hk]
        delta = (v[hv] - kv_mem) * bt
        gdn_st[hv] += np.outer(delta, k[hk])
        o = gdn_st[hv] @ q[hk]
        o = o / math.sqrt(float(np.mean(o * o)) + 1e-6) * norm_w.astype(np.float64)
        o = o / (1.0 + np.exp(-z_vec[hv]))  # output_gate_type = sigmoid
        ref_out[t, hv * D:(hv + 1) * D] = o

    # GPU incremental T=1 decode
    w_conv_t = Tensor(w_conv, device="CUDA").realize()
    na_t = Tensor(neg_exp_a, device="CUDA").realize()
    dt_t = Tensor(dt_bias, device="CUDA").realize()
    nw_t = Tensor(norm_w, device="CUDA").realize()
    c_st_dec = Tensor.zeros((1, 3, conv_dim), dtype=dtypes.float32, device="CUDA").realize()
    g_st_dec = Tensor.zeros((1, H_V, D, D), dtype=dtypes.float32, device="CUDA").realize()
    dec_outs = []
    for t in range(T):
      pb = Tensor([t, 1, 0, 0], dtype=dtypes.int32, device="CUDA").realize()
      f_t = Tensor(fused[:, t:t + 1, :], device="CUDA").realize()
      co = cuda_causal_conv1d_silu_inplace(f_t, w_conv_t, c_st_dec, pb, dilation=1, x_stride=total_dim)
      core = cuda_gdn_recurrence_fused_inplace(
        co, f_t, f_t, na_t, dt_t, g_st_dec, pb,
        h_k=H_K, h_v=H_V, ba_stride=total_dim, b_offset=conv_dim + v_dim, a_offset=conv_dim + v_dim + H_V,
      )
      gated = cuda_rmsnorm_gated_sigmoid(core, f_t, nw_t, eps=1e-6, z_stride=total_dim, z_offset=conv_dim)
      Tensor.realize(co, core, gated)
      dec_outs.append(gated.numpy()[0, 0])
    dec_np = np.stack(dec_outs, axis=0)
    self.assertLess(float(np.max(np.abs(dec_np - ref_out))), 2e-4)

    # GPU chunkwise T=64 prefill
    c_st_pf = Tensor.zeros((1, 3, conv_dim), dtype=dtypes.float32, device="CUDA").realize()
    g_st_pf = Tensor.zeros((1, H_V, D, D), dtype=dtypes.float32, device="CUDA").realize()
    pb_pf = Tensor([0, T, 0, 0], dtype=dtypes.int32, device="CUDA").realize()
    f_all = Tensor(fused, device="CUDA").realize()
    co_pf = cuda_causal_conv1d_silu_inplace(f_all, w_conv_t, c_st_pf, pb_pf, dilation=1, x_stride=total_dim)
    core_pf = cuda_gdn_recurrence_fused_inplace(
      co_pf, f_all, f_all, na_t, dt_t, g_st_pf, pb_pf,
      h_k=H_K, h_v=H_V, ba_stride=total_dim, b_offset=conv_dim + v_dim, a_offset=conv_dim + v_dim + H_V,
    )
    gated_pf = cuda_rmsnorm_gated_sigmoid(core_pf, f_all, nw_t, eps=1e-6, z_stride=total_dim, z_offset=conv_dim, pos_buf=pb_pf)
    Tensor.realize(co_pf, core_pf, gated_pf)
    self.assertLess(float(np.max(np.abs(gated_pf.numpy()[0] - ref_out))), 2e-3)
    self.assertLess(float(np.max(np.abs(g_st_pf.numpy()[0] - gdn_st))), 2e-3)

  def test_04_qsa_qwen4_dims(self):
    rng = np.random.default_rng(104)
    H_Q, H_KV, HD, RDIM = 16, 2, 256, 64
    IDX_H, IDX_D, CR, BUDGET = 4, 128, 4, 16
    MAX_CTX, RING_SZ = 64, 64
    T = 24
    qkvi_dim = H_Q * HD * 2 + H_KV * HD * 2 + (IDX_H + 1) * IDX_D  # 9856

    fused = (rng.standard_normal((1, T, qkvi_dim)) * 0.15).astype(np.float32)
    q_norm = (rng.standard_normal((HD,)) * 0.1 + 1.0).astype(np.float32)
    k_norm = (rng.standard_normal((HD,)) * 0.1 + 1.0).astype(np.float32)
    iq_norm = (rng.standard_normal((IDX_D,)) * 0.1 + 1.0).astype(np.float32)
    ik_norm = (rng.standard_normal((IDX_D,)) * 0.1 + 1.0).astype(np.float32)

    inv_freq = 1.0 / (10_000_000.0 ** (np.arange(0, RDIM, 2, dtype=np.float64) / RDIM))
    freqs = np.outer(np.arange(MAX_CTX, dtype=np.float64), inv_freq)
    cos_t = Tensor(np.concatenate([np.cos(freqs), np.cos(freqs)], axis=-1).astype(np.float32), device="CUDA").realize()
    sin_t = Tensor(np.concatenate([np.sin(freqs), np.sin(freqs)], axis=-1).astype(np.float32), device="CUDA").realize()
    qn_t = Tensor(q_norm, device="CUDA").realize()
    kn_t = Tensor(k_norm, device="CUDA").realize()
    iqn_t = Tensor(iq_norm, device="CUDA").realize()
    ikn_t = Tensor(ik_norm, device="CUDA").realize()

    def run_seq(chunk_lens: list[int]) -> np.ndarray:
      kv_k = Tensor.zeros((1, H_KV, MAX_CTX, HD), dtype=dtypes.float16, device="CUDA").realize()
      kv_v = Tensor.zeros((1, H_KV, MAX_CTX, HD), dtype=dtypes.float16, device="CUDA").realize()
      idx_r = Tensor.zeros((1, RING_SZ, IDX_D), dtype=dtypes.float16, device="CUDA").realize()
      idx_b = Tensor.zeros((1, MAX_CTX // CR, IDX_D), dtype=dtypes.float16, device="CUDA").realize()
      pos = 0
      outs = []
      for cl in chunk_lens:
        pb = Tensor([pos, cl, 0, 0], dtype=dtypes.int32, device="CUDA").realize()
        ft = Tensor(fused[:, pos:pos + cl, :], device="CUDA").realize()
        q, gate, iq, kv_k, kv_v, idx_r = cuda_qsa_prep_and_cache_update_fused(
          ft, qn_t, kn_t, iqn_t, cos_t, sin_t, kv_k, kv_v, idx_r, pb,
          h_q=H_Q, h_kv=H_KV, head_dim=HD, rope_dim=RDIM, idx_n_heads=IDX_H, idx_head_dim=IDX_D, eps=1e-6,
        )
        idx_b = cuda_qsa_update_idx_blocks(
          idx_r, idx_b, ikn_t, cos_t, sin_t, pb,
          T=cl, compress_ratio=CR, idx_head_dim=IDX_D, rope_dim=RDIM, eps=1e-6,
        )
        sel_b, sel_m = cuda_qsa_indexer_topk(
          iq, idx_b, pb, indexer_budget=BUDGET, compress_ratio=CR, idx_n_heads=IDX_H, idx_head_dim=IDX_D,
        )
        ao = cuda_qsa_flash_attn(
          q, gate, kv_k, kv_v, sel_b, sel_m, pb,
          h_q=H_Q, h_kv=H_KV, head_dim=HD, compress_ratio=CR, block_topk=BUDGET // CR,
        )
        Tensor.realize(ao, kv_k, kv_v, idx_r, idx_b)
        outs.append(ao.numpy()[0])
        pos += cl
      return np.concatenate(outs, axis=0)

    out_pf = run_seq([T])
    out_dec = run_seq([1] * T)
    self.assertLess(float(np.max(np.abs(out_pf - out_dec))), 2e-3)

    # Deterministic Radix Top-K at pos=3322 > 2048 with heavy exact score ties at the 512th cutoff
    MAX_CTX_L, BUDGET_L, CR_L = 4096, 2048, 4
    N_BLKS_L = MAX_CTX_L // CR_L  # 1024
    POS_L = 3322  # n_blocks = (3322 + 1) // 4 = 830 > 512
    n_valid_blks = (POS_L + 1) // CR_L
    iq_det = np.zeros((1, 1, IDX_H, IDX_D), dtype=np.float32)
    iq_det[0, 0, :, 0] = 1.0
    blks_det = np.zeros((1, N_BLKS_L, IDX_D), dtype=np.float16)
    # 200 strictly higher-scoring blocks scattered across indices, 400 exact tie blocks, rest 0
    high_ids = sorted(rng.choice(n_valid_blks, size=200, replace=False).tolist())
    rem_ids = [i for i in range(n_valid_blks) if i not in set(high_ids)]
    tie_ids = sorted(rng.choice(rem_ids, size=400, replace=False).tolist())
    for rank, b_id in enumerate(high_ids):
      blks_det[0, b_id, 0] = np.float16(2.0 + 0.01 * (rank % 37))
    for b_id in tie_ids:
      blks_det[0, b_id, 0] = np.float16(1.0)
    iq_det_t = Tensor(iq_det, device="CUDA").realize()
    blks_det_t = Tensor(blks_det, device="CUDA").realize()
    pb_det = Tensor([POS_L, 1, 0, 0], dtype=dtypes.int32, device="CUDA").realize()
    expected_sb = np.array(high_ids + tie_ids[:(512 - len(high_ids))], dtype=np.int32)
    first_sb = None
    for _ in range(10):
      sb_t, sm_t = cuda_qsa_indexer_topk(
        iq_det_t, blks_det_t, pb_det, indexer_budget=BUDGET_L, compress_ratio=CR_L,
        idx_n_heads=IDX_H, idx_head_dim=IDX_D,
      )
      Tensor.realize(sb_t, sm_t)
      sb_np = sb_t.numpy()[0].copy()
      sm_np = sm_t.numpy()[0].copy()
      self.assertEqual(int(sm_np[0]), 512)
      self.assertEqual(int(sm_np[1]), n_valid_blks * CR_L)
      np.testing.assert_array_equal(sb_np, expected_sb)
      if first_sb is None:
        first_sb = sb_np
      else:
        np.testing.assert_array_equal(sb_np, first_sb)

  def test_05_moe_qwen4_256e_top8(self):
    rng = np.random.default_rng(105)
    E, K, D, INTER = 256, 8, 2048, 512

    # Build small subset of active experts + zero-rest for fast full-E=256 verification
    x_f32 = (rng.standard_normal((1, D)) * 0.25).astype(np.float32)
    r_sh = (rng.standard_normal((E + 1, D)) * 0.05).astype(np.float32)
    r_sh_t = _bf16_tensor(r_sh)
    r_sh_f64 = _bf16_round_f64(r_sh)

    # Quantize 16 distinct experts and tile them across E=256 to keep unit test fast (<1s)
    wg_sub = np.empty((16, INTER, D // 2), dtype=np.uint8)
    sg_sub = np.empty((16, INTER, D // 16), dtype=np.uint8)
    s2g_sub = np.empty((16,), dtype=np.float32)
    wu_sub = np.empty((16, INTER, D // 2), dtype=np.uint8)
    su_sub = np.empty((16, INTER, D // 16), dtype=np.uint8)
    s2u_sub = np.empty((16,), dtype=np.float32)
    wd_sub = np.empty((16, D, INTER // 2), dtype=np.uint8)
    sd_sub = np.empty((16, D, INTER // 16), dtype=np.uint8)
    s2d_sub = np.empty((16,), dtype=np.float32)
    for e in range(16):
      g_w = (rng.standard_normal((INTER, D)) * 0.03).astype(np.float32)
      u_w = (rng.standard_normal((INTER, D)) * 0.03).astype(np.float32)
      d_w = (rng.standard_normal((D, INTER)) * 0.03).astype(np.float32)
      wg_sub[e], sg_sub[e], s2g_sub[e] = quantize_nvfp4_np(g_w)
      wu_sub[e], su_sub[e], s2u_sub[e] = quantize_nvfp4_np(u_w)
      wd_sub[e], sd_sub[e], s2d_sub[e] = quantize_nvfp4_np(d_w)

    wg_t = Tensor(np.tile(wg_sub, (E // 16, 1, 1)), device="CUDA").realize()
    sg_t = Tensor(np.tile(sg_sub, (E // 16, 1, 1)), device="CUDA").realize()
    s2g_t = Tensor(np.tile(s2g_sub, E // 16), device="CUDA").realize()
    wu_t = Tensor(np.tile(wu_sub, (E // 16, 1, 1)), device="CUDA").realize()
    su_t = Tensor(np.tile(su_sub, (E // 16, 1, 1)), device="CUDA").realize()
    s2u_t = Tensor(np.tile(s2u_sub, E // 16), device="CUDA").realize()
    wd_t = Tensor(np.tile(wd_sub, (E // 16, 1, 1)), device="CUDA").realize()
    sd_t = Tensor(np.tile(sd_sub, (E // 16, 1, 1)), device="CUDA").realize()
    s2d_t = Tensor(np.tile(s2d_sub, E // 16), device="CUDA").realize()

    # Shared expert in MXFP8
    sh_gu_f = (rng.standard_normal((2 * INTER, D)) * 0.03).astype(np.float32)
    sh_dn_f = (rng.standard_normal((D, INTER)) * 0.03).astype(np.float32)
    sh_gu_w, sh_gu_s = quantize_mxfp8_np(sh_gu_f)
    sh_dn_w, sh_dn_s = quantize_mxfp8_np(sh_dn_f)
    sh_gu_wt, sh_gu_st = Tensor(sh_gu_w, device="CUDA").realize(), Tensor(sh_gu_s, device="CUDA").realize()
    sh_dn_wt, sh_dn_st = Tensor(sh_dn_w, device="CUDA").realize(), Tensor(sh_dn_s, device="CUDA").realize()

    # B=1 decode path
    x_t = Tensor(x_f32, device="CUDA").realize()
    sh_mid = cuda_mxfp8_gate_up_silu(sh_gu_wt, sh_gu_st, x_t)
    sh_out = cuda_mxfp8_dense_gemm(sh_dn_wt, sh_dn_st, sh_mid)
    r_logits = cuda_bf16_linear(r_sh_t, x_t)
    sel_t, w_t = cuda_router_topk(r_logits, k=K, norm_topk=True, num_experts=E)
    mid = cuda_nvfp4_moe_gate_up_silu(wg_t, sg_t, s2g_t, wu_t, su_t, s2u_t, x_t, sel_t, x_share=K)
    d_out = cuda_nvfp4_sep_gemv(wd_t, sd_t, s2d_t, mid, sel=sel_t, x_share=1)
    out = cuda_moe_weighted_sum_add(d_out, w_t, sh_out, r_logits, k=K, sh_gate_stride=E + 1, sh_gate_offset=E)
    Tensor.realize(out, sel_t, w_t)

    # Exact FP64 reference
    x64 = x_f32[0].astype(np.float64)
    logits64 = r_sh_f64 @ x64
    rl = logits64[:E]
    rl = rl - np.max(rl)
    probs = np.exp(rl) / np.sum(np.exp(rl))
    top_idx = np.argsort(-probs, kind="stable")[:K]
    top_w = probs[top_idx]
    top_w = top_w / np.sum(top_w)
    ref = np.zeros((D,), dtype=np.float64)
    for e_id, ew in zip(top_idx.tolist(), top_w.tolist()):
      s_id = e_id % 16
      g = dequant_nvfp4(wg_sub[s_id], sg_sub[s_id], float(s2g_sub[s_id])) @ x64
      u = dequant_nvfp4(wu_sub[s_id], su_sub[s_id], float(s2u_sub[s_id])) @ x64
      h = (g / (1.0 + np.exp(-g))) * u
      ref += ew * (dequant_nvfp4(wd_sub[s_id], sd_sub[s_id], float(s2d_sub[s_id])) @ h)
    sh_gu64 = dequant_mxfp8(sh_gu_w, sh_gu_s) @ x64
    sh_h = (sh_gu64[:INTER] / (1.0 + np.exp(-sh_gu64[:INTER]))) * sh_gu64[INTER:]
    sh_o64 = dequant_mxfp8(sh_dn_w, sh_dn_s) @ sh_h
    sh_g = 1.0 / (1.0 + math.exp(-float(logits64[E])))
    ref += sh_g * sh_o64

    self.assertLess(float(np.max(np.abs(out.numpy()[0] - ref))), 2e-3)

    # Tier 1 fused B=1 routed down + weighted sum must be bit-exact vs sep_gemv + moe_weighted_sum_add
    out_fused = cuda_nvfp4_moe_down_wsum_t1(
      wd_t, sd_t, s2d_t, mid, sel_t, w_t, sh_out, r_logits, sh_gate_off=E,
    ).realize()
    self.assertEqual(float(np.max(np.abs(out_fused.numpy() - out.numpy()))), 0.0)

    # Lossless W4A16 BF16-TC tiled prefill (TILE_M=64, WN=8) with partial active rows (pos_buf[1]=97)
    M, active_m = 128, 97
    x128 = (rng.standard_normal((M, D)) * 0.25).astype(np.float32)
    x128_t = Tensor(x128, device="CUDA").realize()
    pb_part = Tensor([0, active_m, 0, 0], dtype=dtypes.int32, device="CUDA").realize()
    sh_m128 = cuda_mxfp8_gate_up_silu(sh_gu_wt, sh_gu_st, x128_t, pos_buf=pb_part)
    sh_o128 = cuda_mxfp8_dense_gemm(sh_dn_wt, sh_dn_st, sh_m128, pos_buf=pb_part)
    rl128 = cuda_bf16_linear(r_sh_t, x128_t, pos_buf=pb_part)
    sel128, w128 = cuda_router_topk(rl128, k=K, norm_topk=True, num_experts=E, pos_buf=pb_part)

    eo_ref, sp_ref = cuda_moe_group_sort(sel128, pb_part, E=E, K=K, M=M)
    m_ref = cuda_nvfp4_moe_grouped_gate_up_silu(wg_t, sg_t, s2g_t, wu_t, su_t, s2u_t, x128_t, eo_ref, sp_ref, E=E, K=K, M=M)
    d_ref = cuda_nvfp4_moe_grouped_down(wd_t, sd_t, s2d_t, m_ref, eo_ref, sp_ref, E=E, K=K, M=M)
    o_ref = cuda_moe_weighted_sum_add(d_ref, w128, sh_o128, rl128, k=K, sh_gate_stride=E + 1, sh_gate_offset=E, pos_buf=pb_part)

    sp64, tm64, tc64 = cuda_moe_group_sort_tiles(sel128, pb_part, E=E, K=K, M=M, tile_m=64)
    mr64 = cuda_nvfp4_moe_tiled_bf16tc_gu(wg_t, sg_t, s2g_t, wu_t, su_t, s2u_t, x128_t, sp64, tm64, tc64, E=E, K=K, M=M)
    d64 = cuda_nvfp4_moe_tiled_bf16tc_down(wd_t, sd_t, s2d_t, mr64, sp64, tm64, tc64, E=E, K=K, M=M)
    o_tiled = cuda_moe_weighted_sum_add(d64, w128, sh_o128, rl128, k=K, sh_gate_stride=E + 1, sh_gate_offset=E, pos_buf=pb_part)
    Tensor.realize(o_ref, o_tiled)
    self.assertEqual(float(np.max(np.abs(o_tiled.numpy()[:active_m] - o_ref.numpy()[:active_m]))), 0.0)

    # Also smoke-test M=128 FP4-TC grouped prefill path at E=256, K=8, D=2048, INTER=512
    pb = Tensor([0, M, 0, 0], dtype=dtypes.int32, device="CUDA").realize()
    sh_m128f = cuda_mxfp8_gate_up_silu(sh_gu_wt, sh_gu_st, x128_t, pos_buf=pb)
    sh_o128f = cuda_mxfp8_dense_gemm(sh_dn_wt, sh_dn_st, sh_m128f, pos_buf=pb)
    rl128f = cuda_bf16_linear(r_sh_t, x128_t, pos_buf=pb)
    sel128f, w128f = cuda_router_topk(rl128f, k=K, norm_topk=True, num_experts=E, pos_buf=pb)
    sp, tmeta, tcnt = cuda_moe_group_sort_tiles(sel128f, pb, E=E, K=K, M=M, tile_m=128)
    xq, xsc, xs2 = cuda_quant_nvfp4(x128_t, pos_buf=pb)
    mr = cuda_nvfp4_moe_grouped_fp4tc_gu(wg_t, sg_t, s2g_t, wu_t, su_t, s2u_t, xq, xsc, xs2, sp, tmeta, tcnt, E=E, K=K, M=M)
    mq, msc, ms2 = cuda_quant_nvfp4(mr, pos_buf=pb, rows_per_tok=K)
    oi = cuda_moe_init_shared_out(sh_o128f, rl128f, sh_gate_stride=E + 1, sh_gate_offset=E, pos_buf=pb)
    out128 = cuda_nvfp4_moe_grouped_fp4tc_down_add(oi, wd_t, sd_t, s2d_t, mq, msc, ms2, w128f, sp, tmeta, tcnt, E=E, K=K, M=M)
    out128_np = out128.realize().numpy()
    self.assertTrue(np.all(np.isfinite(out128_np)))

  def test_06_hc_bf16x_qwen4(self):
    rng = np.random.default_rng(106)
    HC, D, LR = 4, 2048, 256
    I_HC = HC * D
    hc_norm_w = (rng.standard_normal((I_HC,)) * 0.1 + 1.0).astype(np.float32)
    down_w = (rng.standard_normal((LR, I_HC)) * 0.04).astype(np.float32)
    up_w = (rng.standard_normal((I_HC, LR)) * 0.04).astype(np.float32)
    inj_w = (rng.standard_normal((HC, I_HC)) * 0.04).astype(np.float32)

    di_bf16 = _bf16_tensor(np.vstack([down_w, inj_w]))
    up_perm = up_w.reshape(HC, D, LR).transpose(1, 0, 2).reshape(I_HC, LR)
    up_bf16 = _bf16_tensor(up_perm)
    di_pk = pack_bf16_to_bf16x(di_bf16, LR + HC, I_HC)
    up_pk = pack_bf16_to_bf16x(up_bf16, I_HC, LR)
    hc_nw_t = Tensor(hc_norm_w, device="CUDA").realize()

    down64 = _bf16_round_f64(down_w)
    up64 = _bf16_round_f64(up_w)
    inj64 = _bf16_round_f64(inj_w)

    for M in (1, 4, 64, 256, 640):
      active_m = (M - 19) if M >= 128 else M
      use_bf16 = (M >= 128)
      hx = (rng.standard_normal((1, M, I_HC)) * 0.3).astype(np.float32)
      sub = (rng.standard_normal((1, M, D)) * 0.2).astype(np.float32)
      hx_t = Tensor(hx, device="CUDA").realize()
      sub_t = Tensor(sub, device="CUDA").realize()
      pb = Tensor([0, active_m, 0, 0], dtype=dtypes.int32, device="CUDA").realize() if M > 1 else None

      if use_bf16:
        xn = cuda_grouped_rmsnorm_bf16(hx_t, hc_nw_t, HC, D, 1e-6, pos_buf=pb)
      else:
        xn = cuda_grouped_rmsnorm(hx_t, hc_nw_t, HC, D, 1e-6, pos_buf=pb)
      mix_mid, inj_out = cuda_bf16x_hc_down_inj(
        *di_pk[:4], xn.reshape(M, I_HC), M=M, LR=LR, HC=HC, I=I_HC, has_inject=True, pos_buf=pb, x_is_bf16=use_bf16,
      )
      mixed = cuda_bf16x_hc_up_mix(
        *up_pk[:4], mix_mid, xn.reshape(M, I_HC), M=M, D=D, LR=LR, hc_count=HC, pos_buf=pb, x_is_bf16=use_bf16,
      )
      hx_after = cuda_hc_inject_add(hx_t, sub_t, inj_out, hc_count=HC, pos_buf=pb)
      Tensor.realize(mixed, inj_out, hx_after)

      # Fused HC inject + next grouped RMSNorm (FP32 for B=1/M=4, BF16+pos_buf for Prefill M>=128) must be bit-exact
      if M in (1, 4):
        hx_f, xn_f = cuda_hc_inject_and_grouped_rmsnorm(hx_t, sub_t, inj_out, hc_nw_t, hc_count=HC, eps=1e-6)
        xn_next_ref = cuda_grouped_rmsnorm(hx_after, hc_nw_t, HC, D, 1e-6, pos_buf=None)
        Tensor.realize(hx_f, xn_f, xn_next_ref)
        self.assertEqual(float(np.max(np.abs(hx_f.numpy() - hx_after.numpy()))), 0.0, f"HC fused hx M={M}")
        self.assertEqual(float(np.max(np.abs(xn_f.numpy() - xn_next_ref.numpy()))), 0.0, f"HC fused xn M={M}")
      elif use_bf16:
        hx_f, xn_f = cuda_hc_inject_and_grouped_rmsnorm(
          hx_t, sub_t, inj_out, hc_nw_t, hc_count=HC, eps=1e-6, out_bf16=True, pos_buf=pb,
        )
        xn_next_ref = cuda_grouped_rmsnorm_bf16(hx_after, hc_nw_t, HC, D, 1e-6, pos_buf=pb)
        Tensor.realize(hx_f, xn_f, xn_next_ref)
        self.assertEqual(float(np.max(np.abs(hx_f.numpy()[0, :active_m] - hx_after.numpy()[0, :active_m]))), 0.0, f"HC fused bf16 hx M={M}")
        self.assertTrue(np.array_equal(xn_f.numpy()[0, :active_m], xn_next_ref.numpy()[0, :active_m]), f"HC fused bf16 xn M={M}")

      # Exact modeling_qwen4_moe.py lines 1509-1519 reference
      hx64 = hx[0, :active_m].astype(np.float64)
      hx_g = hx64.reshape(active_m, HC, D)
      xn64 = (hx_g / np.sqrt(np.mean(hx_g * hx_g, axis=-1, keepdims=True) + 1e-6)).reshape(active_m, I_HC) * hc_norm_w.astype(np.float64)
      d_out = (xn64 @ down64.T) / HC
      d_silu = d_out / (1.0 + np.exp(-d_out))
      u_sig = 1.0 / (1.0 + np.exp(-(d_silu @ up64.T)))
      ref_mixed = np.mean(u_sig.reshape(active_m, HC, D) * xn64.reshape(active_m, HC, D), axis=1)
      ref_inj = 2.0 / (1.0 + np.exp(-((xn64 @ inj64.T) / HC)))
      ref_after = hx64 + (sub[0, :active_m].astype(np.float64)[:, None, :] * ref_inj[:, :, None]).reshape(active_m, I_HC)

      tol = 4e-3 if use_bf16 else 2e-3
      self.assertLess(float(np.max(np.abs(mixed.numpy()[:active_m] - ref_mixed))), tol, f"HC mixed M={M}")
      self.assertLess(float(np.max(np.abs(inj_out.numpy()[:active_m] - ref_inj))), tol, f"HC inj M={M}")
      self.assertLess(float(np.max(np.abs(hx_after.numpy()[0, :active_m] - ref_after))), tol, f"HC after M={M}")

  def test_07_ple_hash_decode_and_odirect_zero_pagecache(self):
    # Real Qwen4-35B-A3B PLE metadata constants
    eos = 248044
    multipliers = [23703573157769, 20109073645365, 8052911324071]
    offsets = [0, 10000019, 20000098, 30000201, 40000322, 50000461, 60000602, 70000771,
               80000960, 90001183, 100001412, 110001659, 120001912, 130002173, 140002444, 150002747]
    sizes = [10000019, 10000079, 10000103, 10000121, 10000139, 10000141, 10000169, 10000189,
             10000223, 10000229, 10000247, 10000253, 10000261, 10000271, 10000303, 10000339]

    # Verify incremental history matches full-sequence hashing, including EOS segment reset
    seq = [42, 73, 19, eos, 100, 200, 300]
    full_ids = batch_row_ids([seq], [[]], eos, multipliers, sizes, offsets)[0]
    for i in range(len(seq)):
      step_ids = batch_row_ids([[seq[i]]], [seq[:i]], eos, multipliers, sizes, offsets)[0, 0]
      self.assertTrue(np.array_equal(full_ids[i], step_ids), f"PLE hash mismatch at pos {i}")
    # Immediately after EOS (index 4, token 100), history must behave identically to fresh sequence [100]
    fresh_100 = batch_row_ids([[100]], [[]], eos, multipliers, sizes, offsets)[0, 0]
    self.assertTrue(np.array_equal(full_ids[4], fresh_100), "EOS did not reset PLE window")

    # Verify all 3 GPU PLE decoders (NVFP4 72B, MXFP8 132B, BF16 256B) at row_dim=128 vs FP64
    rng = np.random.default_rng(107)
    n_rows = 32
    vals = (rng.standard_normal((n_rows, 128)) * 0.25).astype(np.float32)

    w4, s4, s2 = quantize_nvfp4_np(vals)
    raw72 = np.concatenate([w4, s4], axis=-1)
    out4 = cuda_nvfp4_ple_decode(Tensor(raw72, device="CUDA").realize(), Tensor([s2], dtype=dtypes.float32, device="CUDA").realize(), row_dim=128).realize().numpy()
    self.assertLess(float(np.max(np.abs(out4 - decode_ple_rows_f64(raw72, fmt="nvfp4", scale2=s2)))), 1e-6)

    w8, s8 = quantize_mxfp8_np(vals)
    raw132 = np.concatenate([w8, s8], axis=-1)
    out8 = cuda_mxfp8_ple_decode(Tensor(raw132, device="CUDA").realize(), row_dim=128).realize().numpy()
    self.assertLess(float(np.max(np.abs(out8 - decode_ple_rows_f64(raw132, fmt="mxfp8")))), 1e-6)

    u16 = (vals.view(np.uint32) >> 16).astype(np.uint16)
    raw256 = u16.view(np.uint8).reshape(n_rows, 256)
    out16 = cuda_bf16_ple_decode(Tensor(raw256, device="CUDA").realize(), row_dim=128).realize().numpy()
    self.assertLess(float(np.max(np.abs(out16 - decode_ple_rows_f64(raw256, fmt="bf16")))), 1e-7)

    # Verify cuda_ple_gate_and_norm at Qwen4 dims (hc=4, D=2048) vs modeling_qwen4_moe.py lines 978-985
    HC, D = 4, 2048
    k_np = (rng.standard_normal((1, 4, HC * D)) * 0.2).astype(np.float32)
    q_np = (rng.standard_normal((1, 4, HC * D)) * 0.2).astype(np.float32)
    v_np = (rng.standard_normal((1, 4, D)) * 0.2).astype(np.float32)
    nc_w = (rng.standard_normal((HC * D,)) * 0.1 + 1.0).astype(np.float32)
    g_t, c_t = cuda_ple_gate_and_norm(
      Tensor(k_np, device="CUDA"), Tensor(v_np, device="CUDA"),
      Tensor(q_np, device="CUDA"), Tensor(nc_w, device="CUDA"),
      hc_count=HC, eps=1e-6,
    )
    Tensor.realize(g_t, c_t)
    k64 = k_np[0].reshape(4, HC, D).astype(np.float64)
    q64 = q_np[0].reshape(4, HC, D).astype(np.float64)
    v64 = v_np[0].astype(np.float64)
    dot = np.sum(k64 * q64, axis=-1, keepdims=True) / math.sqrt(D)
    g_val = np.sqrt(np.maximum(np.abs(dot), 1e-6)) * np.sign(dot)
    ref_g = (1.0 / (1.0 + np.exp(-g_val))) * v64[:, None, :]
    ref_c = (ref_g / np.sqrt(np.mean(ref_g * ref_g, axis=-1, keepdims=True) + 1e-6)).reshape(4, HC * D) * nc_w.astype(np.float64)
    self.assertLess(float(np.max(np.abs(g_t.numpy()[0] - ref_g.reshape(4, HC * D)))), 1e-5)
    self.assertLess(float(np.max(np.abs(c_t.numpy()[0] - ref_c))), 1e-5)

    # Verify O_DIRECT + io_uring 0 OS page-cache pages via mincore
    SCRATCH.mkdir(parents=True, exist_ok=True)
    test_bin = SCRATCH / "ple_odirect_test.bin"
    total_rows = 4096
    row_bytes = 132
    payload = rng.integers(0, 255, size=(total_rows, row_bytes), dtype=np.uint8)
    # Pad to 4096-byte multiple for O_DIRECT
    raw_bytes = payload.tobytes()
    pad = (-len(raw_bytes)) % 4096
    test_bin.write_bytes(raw_bytes + b"\x00" * pad)
    # Drop write-back page cache before O_DIRECT test
    fd_ev = os.open(str(test_bin), os.O_RDONLY)
    try:
      os.fsync(fd_ev)
      os.posix_fadvise(fd_ev, 0, 0, os.POSIX_FADV_DONTNEED)
    finally:
      os.close(fd_ev)
    self.assertEqual(count_resident_pages(test_bin), 0, "Expected 0 resident pages before O_DIRECT read")

    st = PLEStorage.from_flat_file(test_bin, total_rows=total_rows, fmt="mxfp8", max_cache_bytes=16384, use_o_direct=True)
    try:
      self.assertTrue(st.o_direct_active, "O_DIRECT must be active on local NVMe")
      q_ids = rng.integers(0, total_rows, size=(2, 16), dtype=np.int64)
      got = st.lookup_rows_raw(q_ids)
      self.assertTrue(np.array_equal(got, payload[q_ids]))
      self.assertEqual(count_resident_pages(test_bin), 0, "O_DIRECT read must leave 0 resident OS page-cache pages")
    finally:
      st.close()
      test_bin.unlink(missing_ok=True)

  def test_08_tokenizer_qwen4_golden(self):
    tok_dir = SCRATCH / "tok"
    if not (tok_dir / "tiktoken.model").is_file():
      env_dir = os.environ.get("QWEN4_MODEL_DIR")
      if env_dir:
        tok_dir = Path(env_dir)
    if not (tok_dir / "tiktoken.model").is_file():
      self.skipTest("Set QWEN4_MODEL_DIR or place tiktoken.model in .test_scratch/tok")
    tok = load_qwen4_tokenizer(tok_dir)
    self.assertEqual(tok.vocab_size, 248320)

    # Exact official golden trace from Qwen/Qwen4-35B-A3B README-tokenizer.md
    msgs = [{"role": "user", "content": "Write a Python function to merge two sorted linked lists. <think>"}]
    ids = tok.render_messages(msgs, tools=[], add_generation_prompt=True, reasoning_effort="high", preserve_thinking=True)
    golden_prefix = [248045, 8678, 198, 24342, 286, 4879, 369, 716, 310, 1496, 13, 248046, 198, 248045, 846, 198, 7734, 264, 12654]
    self.assertEqual(ids[:len(golden_prefix)], golden_prefix, f"Golden prefix mismatch: got {ids[:len(golden_prefix)]}")

    # Literal "<think>" inside user content MUST NOT be encoded as special token!
    think_special_id = tok._special_tokens.get("<think>")
    if think_special_id is not None:
      user_start = ids.index(846)  # 'user'
      user_end = ids.index(248046, user_start)
      self.assertNotIn(think_special_id, ids[user_start:user_end], "User '<think>' leaked as special token!")

    # Single-digit rule (\p{N}) + English + Traditional Chinese + code round-trip
    num_ids = tok.encode("123456", allow_special=False)
    self.assertEqual(len(num_ids), 6, f"Expected 6 single-digit tokens for '123456', got {num_ids}")
    for sample in (
      "繁體中文測試：DGX Spark 統一記憶體架構！",
      "def merge_lists(a, b):\n    return sorted(a + b)\n",
      "Mixed 2026-12-04 Qwen4-35B-A3B <think> literal",
    ):
      enc = tok.encode(sample, allow_special=False)
      self.assertEqual(tok.decode(enc), sample)

  def test_09_driver_and_kernel_hardening_regressions(self):
    rng = np.random.default_rng(202612059)

    # 1. SM100 (B200) vs SM12x (RTX 5090 / GB10) block-scaled MMA predicate split
    self.assertTrue(_supports_hw_fp4("CUDA"))
    self.assertTrue(_supports_sm12x_block_scaled_mma("CUDA"))
    with patch("cuda_runtime._cuda_target_cached", return_value="sm_100"):
      self.assertTrue(_supports_hw_fp4("CUDA"))
      self.assertFalse(_supports_sm12x_block_scaled_mma("CUDA"))
    with patch("cuda_runtime._cuda_target_cached", return_value="sm_120"):
      self.assertTrue(_supports_hw_fp4("CUDA"))
      self.assertTrue(_supports_sm12x_block_scaled_mma("CUDA"))

    # 2. CTA barrier deadlock regression: O=257 (O % 4 != 0) on grouped NVFP4 MoE gate_up_silu
    E, K, M, O_odd, I_dim = 4, 2, 2, 257, 256
    wg_l, sg_l, s2g_l, wu_l, su_l, s2u_l = [], [], [], [], [], []
    wg_dq, wu_dq = [], []
    for _ in range(E):
      w_g = (rng.standard_normal((O_odd, I_dim)) * 0.05).astype(np.float32)
      w_u = (rng.standard_normal((O_odd, I_dim)) * 0.05).astype(np.float32)
      q_g, s_g, c_g = quantize_nvfp4_np(w_g)
      q_u, s_u, c_u = quantize_nvfp4_np(w_u)
      wg_l.append(q_g); sg_l.append(s_g); s2g_l.append(c_g)
      wu_l.append(q_u); su_l.append(s_u); s2u_l.append(c_u)
      wg_dq.append(dequant_nvfp4(q_g, s_g, float(c_g)).astype(np.float64))
      wu_dq.append(dequant_nvfp4(q_u, s_u, float(c_u)).astype(np.float64))
    sel_odd = np.array([[0, 1], [1, 3]], dtype=np.int32)
    x_odd = (rng.standard_normal((M, I_dim)) * 0.25).astype(np.float32)
    pb_moe = Tensor(np.array([0, M, 0], dtype=np.int32), dtype=dtypes.int32, device="CUDA").realize()
    ep, sp = cuda_moe_group_sort(Tensor(sel_odd, device="CUDA"), pb_moe, E=E, K=K, M=M)
    got_odd = cuda_nvfp4_moe_grouped_gate_up_silu(
      Tensor(np.stack(wg_l), device="CUDA"), Tensor(np.stack(sg_l), device="CUDA"), Tensor(np.array(s2g_l, dtype=np.float32), device="CUDA"),
      Tensor(np.stack(wu_l), device="CUDA"), Tensor(np.stack(su_l), device="CUDA"), Tensor(np.array(s2u_l, dtype=np.float32), device="CUDA"),
      Tensor(x_odd, device="CUDA"), ep, sp, E=E, K=K, M=M,
    ).numpy()
    ref_odd = np.zeros((M * K, O_odd), dtype=np.float64)
    for mi in range(M):
      for ki in range(K):
        e = int(sel_odd[mi, ki])
        gv = x_odd[mi].astype(np.float64) @ wg_dq[e].T
        uv = x_odd[mi].astype(np.float64) @ wu_dq[e].T
        ref_odd[mi * K + ki] = (gv / (1.0 + np.exp(-gv))) * uv
    cos_odd = float(np.dot(got_odd.reshape(-1).astype(np.float64), ref_odd.reshape(-1)) /
                    (np.linalg.norm(got_odd.astype(np.float64)) * np.linalg.norm(ref_odd) + 1e-18))
    self.assertGreater(cos_odd, 0.9999, f"Odd-O grouped MoE cos={cos_odd}")

    # 3. Misaligned float4 load regression: max_blocks=625 (non-4-aligned) on QSA radix top-k
    T_q, max_blks, budget = 4, 625, 256
    iq_t = Tensor(rng.standard_normal((1, T_q, 4, 128)).astype(np.float32), device="CUDA").realize()
    blk_t = Tensor(rng.standard_normal((1, max_blks, 128)).astype(np.float16), device="CUDA").realize()
    pb_t = Tensor(np.array([2400, T_q, 0], dtype=np.int32), dtype=dtypes.int32, device="CUDA").realize()
    sel_blks, sel_m = cuda_qsa_indexer_topk(iq_t, blk_t, pb_t, budget, 4, 4, 128)
    sb_np, sm_np = sel_blks.numpy(), sel_m.numpy()
    self.assertEqual(sb_np.shape, (T_q, budget // 4))
    self.assertTrue(np.all(sm_np[:, 0] == budget // 4))
    self.assertTrue(np.all((sb_np >= 0) & (sb_np < max_blks)))

    # 4. Sub-warp divergent shuffle regression: I=192 (I % 128 == 64) in cuda_quant_mxfp8
    x_192 = (rng.standard_normal((4, 192)) * 0.5).astype(np.float32)
    q8_t, s8_t = cuda_quant_mxfp8(Tensor(x_192, device="CUDA"))
    dq_192 = dequant_mxfp8(q8_t.numpy(), s8_t.numpy()).astype(np.float64)
    cos_192 = float(np.dot(dq_192.reshape(-1), x_192.reshape(-1).astype(np.float64)) /
                    (np.linalg.norm(dq_192) * np.linalg.norm(x_192.astype(np.float64)) + 1e-18))
    self.assertGreater(cos_192, 0.999, f"I=192 quant_mxfp8 cos={cos_192}")

    # 5. NVFP4 PLE decode SW fallback (use_hw=False) vs HW (use_hw=True)
    n_ple = 16
    ple_f32 = (rng.standard_normal((n_ple, 128)) * 0.25).astype(np.float32)
    p4_w, p4_s, p4_s2 = quantize_nvfp4_np(ple_f32)
    ple_raw = Tensor(np.concatenate([p4_w, p4_s], axis=-1), device="CUDA").realize()
    p4_s2_t = Tensor([float(p4_s2)], dtype=dtypes.float32, device="CUDA").realize()
    out_hw = cuda_nvfp4_ple_decode(ple_raw, p4_s2_t, row_dim=128).numpy()
    with patch("cuda_kernels_qwen4._supports_hw_fp4", return_value=False):
      out_sw = cuda_nvfp4_ple_decode(ple_raw, p4_s2_t, row_dim=128).numpy()
    self.assertLess(float(np.max(np.abs(out_hw - out_sw))), 1e-3)

    # 6. PLEPrefetcher full-queue early cancellation must exit quickly (< 0.5s) without 5s deadlock
    #    plus vectorized count_resident_pages check
    test_bin = SCRATCH / f"hardening_ple_{os.getpid()}.bin"
    total_rows = 256
    payload = rng.integers(0, 255, size=(total_rows, 132), dtype=np.uint8)
    raw_bytes = payload.tobytes()
    test_bin.write_bytes(raw_bytes + b"\x00" * ((-len(raw_bytes)) % 4096))
    fd_ev = os.open(str(test_bin), os.O_RDONLY)
    try:
      os.fsync(fd_ev)
      os.posix_fadvise(fd_ev, 0, 0, os.POSIX_FADV_DONTNEED)
    finally:
      os.close(fd_ev)
    self.assertEqual(count_resident_pages(test_bin), 0)
    st = PLEStorage.from_flat_file(test_bin, total_rows=total_rows, fmt="mxfp8", max_cache_bytes=16384, use_o_direct=True)
    try:
      chunks = [rng.integers(0, total_rows, size=(4, 16), dtype=np.int64) for _ in range(20)]
      with PLEPrefetcher(st, chunks, max_ahead=2) as pf:
        time.sleep(0.05)  # allow producer to fill bounded queue
        t_exit0 = time.perf_counter()
      t_exit = time.perf_counter() - t_exit0
      self.assertLess(t_exit, 0.5, f"PLEPrefetcher cancel stalled for {t_exit:.3f}s")
      self.assertEqual(count_resident_pages(test_bin), 0)
    finally:
      st.close()
      test_bin.unlink(missing_ok=True)

  def test_10_qsa_1m_step1_and_step2_exact_parity(self):
    from tinygrad.renderer import Estimates
    from tinygrad.uop.ops import KernelInfo, Ops, UOp
    from cuda_kernels_qwen4 import (
      _compile_cuda,
      build_qsa_idx_radix_topk_src,
      build_qsa_idx_score_src,
      ceildiv,
    )

    rng = np.random.default_rng(202612)
    BUDGET, CR, BLOCK_TOPK = 2048, 4, 512

    def _ref_topk_from_scores(sc_np: np.ndarray, ep_list: list[int]) -> tuple[np.ndarray, np.ndarray]:
      n_rows = len(ep_list)
      sb_ref = np.zeros((n_rows, BLOCK_TOPK), dtype=np.int32)
      sm_ref = np.zeros((n_rows, 2), dtype=np.int32)
      for r, ep in enumerate(ep_list):
        if ep <= BUDGET:
          sm_ref[r] = [-1, 0]
          continue
        nb = ep // CR
        kp = min(BLOCK_TOPK, nb)
        sm_ref[r] = [kp, nb * CR]
        if nb <= BLOCK_TOPK:
          sb_ref[r, :nb] = np.arange(nb, dtype=np.int32)
          continue
        s = np.where(sc_np[r, :nb] <= 0.0, np.float32(0.0), sc_np[r, :nb]).astype(np.float32)
        nth = np.partition(s, nb - kp)[nb - kp]
        hi = np.where(s > nth)[0].astype(np.int32)
        eq = np.where(s == nth)[0].astype(np.int32)
        if len(hi) + len(eq) <= kp:
          sb_ref[r, :kp] = np.sort(np.concatenate([hi, eq]))
        else:
          sb_ref[r, :kp] = np.concatenate([hi, eq[: kp - len(hi)]])
      return sb_ref, sm_ref

    # Step 1: 1M T=1 == T=4 == T=8 0-ULP + reference sel_blocks, plus nb=512, ties, overflow CAP=8192
    k1m = rng.normal(0.0, 0.4, (1, 262144, 128)).astype(np.float16)
    k1m_d = Tensor(k1m, device="CUDA").realize()
    iq8 = rng.normal(0.0, 0.4, (1, 8, 4, 128)).astype(np.float32)
    sc1 = Tensor.zeros((1, 262144), dtype=dtypes.float32, device="CUDA").realize()
    sb1, sm1 = cuda_qsa_indexer_topk(
      Tensor(np.ascontiguousarray(iq8[:, 7:8]), device="CUDA").realize(), k1m_d,
      Tensor(np.array([1047552 + 7, 1, 0, 0], dtype=np.int32), device="CUDA").realize(),
      BUDGET, CR, 4, 128, idx_scores_buf=sc1,
    )
    sc4 = Tensor.zeros((4, 262144), dtype=dtypes.float32, device="CUDA").realize()
    sb4, sm4 = cuda_qsa_indexer_topk(
      Tensor(np.ascontiguousarray(iq8[:, 4:8]), device="CUDA").realize(), k1m_d,
      Tensor(np.array([1047552 + 4, 4, 0, 0], dtype=np.int32), device="CUDA").realize(),
      BUDGET, CR, 4, 128, idx_scores_buf=sc4, batch_meta=True,
    )
    sc8 = Tensor.zeros((8, 262144), dtype=dtypes.float32, device="CUDA").realize()
    sb8, sm8 = cuda_qsa_indexer_topk(
      Tensor(iq8, device="CUDA").realize(), k1m_d,
      Tensor(np.array([1047552, 8, 0, 0], dtype=np.int32), device="CUDA").realize(),
      BUDGET, CR, 4, 128, idx_scores_buf=sc8, batch_meta=True,
    )
    # Also test scratch-only T=1 at 1M against exact reference
    sb1_sc, sm1_sc = cuda_qsa_indexer_topk(
      Tensor(np.ascontiguousarray(iq8[:, 7:8]), device="CUDA").realize(), k1m_d,
      Tensor(np.array([1047552 + 7, 1, 0, 0], dtype=np.int32), device="CUDA").realize(),
      BUDGET, CR, 4, 128, scratch={},
    )
    Tensor.realize(sb1, sm1, sb4, sm4, sb8, sm8, sb1_sc, sm1_sc)
    nb1 = (1047552 + 8) // CR
    s1_np = sc1.numpy()[:, :nb1]
    self.assertTrue(np.array_equal(s1_np[0], sc4.numpy()[3, :nb1]))
    self.assertTrue(np.array_equal(s1_np[0], sc8.numpy()[7, :nb1]))
    self.assertTrue(np.array_equal(sb1.numpy()[0], sb8.numpy()[7]))
    self.assertTrue(np.array_equal(sb4.numpy()[3], sb8.numpy()[7]))
    self.assertTrue(np.array_equal(sb1_sc.numpy()[0], sb8.numpy()[7]))
    sb_ref_1, sm_ref_1 = _ref_topk_from_scores(s1_np, [1047560])
    self.assertTrue(np.array_equal(sb1.numpy(), sb_ref_1))
    self.assertTrue(np.array_equal(sm1.numpy(), sm_ref_1))
    # Verify exact old _QSA_IDX_SCORE_TMPL + _QSA_IDX_RADIX_TOPK_TMPL parity at T=1 1M
    ns_old, ss_old = build_qsa_idx_score_src(BUDGET, CR, 4, 128, 262144, BT=1)
    nt_old, st_old = build_qsa_idx_radix_topk_src(BUDGET, CR, 262144, T_SUB_OFF=0)
    ls_old = _compile_cuda("CUDA", ns_old, ss_old)
    lt_old = _compile_cuda("CUDA", nt_old, st_old)
    sc_old = Tensor.zeros((1, 262144), dtype=dtypes.float32, device="CUDA")
    sb_old = Tensor.zeros((1, 512), dtype=dtypes.int32, device="CUDA")
    sm_old = Tensor.zeros((1, 2), dtype=dtypes.int32, device="CUDA")
    pos1_d = Tensor(np.array([1047552 + 7, 1, 0, 0], dtype=np.int32), device="CUDA").realize()
    iq1_d = Tensor(np.ascontiguousarray(iq8[:, 7:8]), device="CUDA").realize()
    sc_old = sc_old.custom_kernel(iq1_d, k1m_d, pos1_d, fxn=lambda *u: UOp(Ops.PROGRAM, src=(
      (sk := UOp.sink(*(x.base for x in u), UOp.special(128, "lidx0"), UOp.special(ceildiv(262144, 4), "gidx0"), UOp.special(1, "gidx1"), arg=KernelInfo(name=ns_old, estimates=Estimates(ops=1, mem=1)))),
      UOp(Ops.LINEAR, src=(*sk.src, sk)), UOp(Ops.SOURCE, arg=ss_old), UOp(Ops.BINARY, arg=ls_old),
    )))[0]
    res_old = sb_old.custom_kernel(sm_old, sc_old, pos1_d, fxn=lambda *u: UOp(Ops.PROGRAM, src=(
      (sk := UOp.sink(*(x.base for x in u), UOp.special(256, "lidx0"), UOp.special(1, "gidx0"), UOp.special(1, "gidx1"), arg=KernelInfo(name=nt_old, estimates=Estimates(ops=1, mem=1)))),
      UOp(Ops.LINEAR, src=(*sk.src, sk)), UOp(Ops.SOURCE, arg=st_old), UOp(Ops.BINARY, arg=lt_old),
    )))
    Tensor.realize(res_old[0], res_old[1])
    self.assertTrue(np.array_equal(sb1_sc.numpy(), res_old[0].numpy()))
    self.assertTrue(np.array_equal(sm1_sc.numpy(), res_old[1].numpy()))
    del k1m_d, sc1, sc4, sc8, sc_old, sb_old, sm_old

    # Step 1 overflow CAP=8192 & nb=512
    k_ovf = np.zeros((1, 32768, 128), dtype=np.float16)
    k_ovf[:, :200, :] = np.float16(0.5)
    k_ovf[:, 200:12000, :] = np.float16(0.25)
    iq_ovf = Tensor(np.ones((1, 1, 4, 128), dtype=np.float32) * 0.25, device="CUDA").realize()
    sc_ovf = Tensor.zeros((1, 32768), dtype=dtypes.float32, device="CUDA").realize()
    sb_ovf, sm_ovf = cuda_qsa_indexer_topk(
      iq_ovf, Tensor(k_ovf, device="CUDA").realize(),
      Tensor(np.array([65536, 1, 0, 0], dtype=np.int32), device="CUDA").realize(),
      BUDGET, CR, 4, 128, idx_scores_buf=sc_ovf, scratch={},
    )
    Tensor.realize(sb_ovf, sm_ovf)
    sb_r_ovf, sm_r_ovf = _ref_topk_from_scores(sc_ovf.numpy(), [65537])
    self.assertTrue(np.array_equal(sb_ovf.numpy(), sb_r_ovf))
    self.assertTrue(np.array_equal(sm_ovf.numpy(), sm_r_ovf))

    # Step 2 Prefill T=1024: cross_2048 (incl t=248 nb=512 zero ties), graph_partial_300, all_equal_fb, and 1M
    pf_cases = [
      ("cross_2048", 1800, 1024, 1024, 2048, rng.normal(0.0, 0.5, (1, 1024, 4, 128)).astype(np.float32), rng.normal(0.0, 0.5, (1, 2048, 128)).astype(np.float16), False, True),
      ("partial_300", 8192, 1024, 300, 4096, rng.normal(0.0, 0.5, (1, 1024, 4, 128)).astype(np.float32), rng.normal(0.0, 0.5, (1, 4096, 128)).astype(np.float16), False, True),
      ("all_equal_fb", 8192, 128, 128, 4096, np.ones((1, 128, 4, 128), dtype=np.float32) * 0.125, np.ones((1, 4096, 128), dtype=np.float16) * np.float16(0.25), False, False),
      ("1M", 1047552, 1024, 1024, 262144, rng.normal(0.0, 0.4, (1, 1024, 4, 128)).astype(np.float32), k1m, True, True),
    ]
    for label, pos0, t_buf, n_tok, m_blks, iq_np, k_np, use_sl, expect_no_fb in pf_cases:
      iq_d = Tensor(iq_np, device="CUDA").realize()
      k_d = Tensor(k_np, device="CUDA").realize()
      pos_d = Tensor(np.array([pos0, n_tok, 0, 0], dtype=np.int32), device="CUDA").realize()
      pf_sc: dict = {}
      got_sb, got_sm = cuda_qsa_indexer_topk(iq_d, k_d, pos_d, BUDGET, CR, 4, 128, use_slot_id=use_sl, scratch=pf_sc)
      ref_dummy = Tensor.empty((t_buf, m_blks), dtype=dtypes.float32, device="CUDA")
      ref_sb, ref_sm = cuda_qsa_indexer_topk(iq_d, k_d, pos_d, BUDGET, CR, 4, 128, idx_scores_buf=ref_dummy, use_slot_id=use_sl)
      Tensor.realize(got_sb, got_sm, ref_sb, ref_sm)
      fb_cnt = int(next(iter(pf_sc.values()))["fb_cnt"].numpy()[0])
      if expect_no_fb:
        self.assertEqual(fb_cnt, 0, f"{label}: expected fb_cnt=0, got {fb_cnt}")
      self.assertTrue(np.array_equal(got_sm.numpy()[:n_tok], ref_sm.numpy()[:n_tok]), f"{label}: sel_meta mismatch")
      gsb, rsb = got_sb.numpy(), ref_sb.numpy()
      sm_np = ref_sm.numpy()
      for t in range(n_tok):
        kp = int(sm_np[t, 0])
        if kp > 0:
          self.assertTrue(np.array_equal(gsb[t, :kp], rsb[t, :kp]), f"{label}: sel_blocks mismatch at t={t}")

    # Multi-layer shared scratch dict in one lazy graph must use distinct scratch_key per layer
    ml_sc: dict = {}
    k_ml = Tensor(rng.normal(0.0, 0.4, (1, 4096, 128)).astype(np.float16), device="CUDA").realize()
    iq_ml = Tensor(rng.normal(0.0, 0.4, (1, 1, 4, 128)).astype(np.float32), device="CUDA").realize()
    pos_ml = Tensor(np.array([3000, 1, 0, 0], dtype=np.int32), device="CUDA").realize()
    sb_l0, sm_l0 = cuda_qsa_indexer_topk(iq_ml, k_ml, pos_ml, BUDGET, CR, 4, 128, use_slot_id=True, scratch=ml_sc, scratch_key=0)
    iq_ml2 = iq_ml + (sb_l0.sum().cast(dtypes.float32) * 0.0)
    sb_l1, sm_l1 = cuda_qsa_indexer_topk(iq_ml2, k_ml, pos_ml, BUDGET, CR, 4, 128, use_slot_id=True, scratch=ml_sc, scratch_key=1)
    Tensor.realize(sb_l0, sm_l0, sb_l1, sm_l1)
    self.assertTrue(np.array_equal(sb_l0.numpy(), sb_l1.numpy()))
    self.assertTrue(np.array_equal(sm_l0.numpy(), sm_l1.numpy()))


if __name__ == "__main__":
  unittest.main()
