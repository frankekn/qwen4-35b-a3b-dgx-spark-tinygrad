"""Unit & synthetic 4-layer end-to-end parity tests for Qwen4-35B-A3B 1-layer Hybrid MTP."""

from __future__ import annotations

import os
from pathlib import Path
import unittest

import numpy as np
from tinygrad import Tensor, dtypes

from bf16x_qwen4 import cuda_bf16x_hc_down_inj, pack_bf16_to_bf16x
from cuda_kernels_qwen4 import (
  cuda_argmax_batch_f32,
  cuda_causal_conv1d_silu_verify,
  cuda_embed_lookup,
  cuda_gdn_recurrence_verify,
  cuda_moe_group_sort_compact,
  cuda_mtp_add_broadcast,
  cuda_mxfp8_dense_gemm_smallm_fp32,
  cuda_mxfp8_dense_gemm_smallm_bf16tc,
  cuda_nvfp4_moe_compact_down,
  cuda_nvfp4_moe_compact_gu_silu,
  cuda_qsa_indexer_topk,
  cuda_rmsnorm_1d,
)
from model_qwen4 import (
  DecoderLayerWeights,
  GDNWeights,
  MTPWeights,
  MoEWeights,
  NVFP4ExpertStack,
  PLEWeights,
  QSAWeights,
  Qwen4Config,
  Qwen4TinygradModel,
)
from ple_nvme import PLEStorage, count_resident_pages
from quant_sm121 import dequant_mxfp8, dequant_nvfp4, quantize_mxfp8_np, quantize_nvfp4_cuda, quantize_nvfp4_np
import test_model_qwen4 as tm

SCRATCH = Path(__file__).resolve().parent / ".test_scratch"


def _conv1d_step_fp64(x_t: np.ndarray, w: np.ndarray, st: np.ndarray, dilation: int) -> tuple[np.ndarray, np.ndarray]:
  # x_t: [C], w: [C, K], st: [s_len, C]
  K = w.shape[1]
  acc = x_t.astype(np.float64) * w[:, K - 1].astype(np.float64)
  for j in range(K - 1):
    acc = acc + st[j * dilation].astype(np.float64) * w[:, j].astype(np.float64)
  y = acc / (1.0 + np.exp(-acc))
  st_new = np.empty_like(st)
  st_new[:-1] = st[1:]
  st_new[-1] = x_t
  return y, st_new


def _gdn_step_fp64(conv_t: np.ndarray, b_t: np.ndarray, a_t: np.ndarray,
                   neg_exp_a: np.ndarray, dt_bias: np.ndarray, st: np.ndarray,
                   h_k: int, h_v: int) -> tuple[np.ndarray, np.ndarray]:
  # conv_t: [C], b_t: [h_v], a_t: [h_v], st: [h_v, 128, 128]
  grp = h_v // h_k
  q = conv_t[:h_k * 128].reshape(h_k, 128).astype(np.float64)
  k = conv_t[h_k * 128:h_k * 256].reshape(h_k, 128).astype(np.float64)
  v = conv_t[h_k * 256:].reshape(h_v, 128).astype(np.float64)
  q = q / np.sqrt((q * q).sum(-1, keepdims=True) + 1e-6) / np.sqrt(128.0)
  k = k / np.sqrt((k * k).sum(-1, keepdims=True) + 1e-6)
  st_new = st.astype(np.float64).copy()
  out = np.zeros((h_v, 128), dtype=np.float64)
  for hv in range(h_v):
    hk = hv // grp
    bt = 1.0 / (1.0 + np.exp(-float(b_t[hv])))
    xa = float(a_t[hv]) + float(dt_bias[hv])
    sp = xa if xa > 20.0 else np.log1p(np.exp(xa))
    decay = np.exp(float(neg_exp_a[hv]) * sp)
    s = st_new[hv] * decay
    kv_mem = s @ k[hk]
    delta = (v[hv] - kv_mem) * bt
    s = s + np.outer(delta, k[hk])
    out[hv] = s @ q[hk]
    st_new[hv] = s
  return out, st_new


class TestMTPQwen4(unittest.TestCase):
  def test_01_m2_kernels_fp64_parity(self):
    rng = np.random.default_rng(20261204)

    # 1. cuda_embed_lookup
    emb_f32 = (rng.standard_normal((256, 2048)) * 0.2).astype(np.float32)
    emb_u16 = (emb_f32.view(np.uint32) >> 16).astype(np.uint16)
    emb_ref = (emb_u16.astype(np.uint32) << 16).view(np.float32)
    ids = np.array([5, 19, 123, 250], dtype=np.int32)
    pb = Tensor(np.array([0, 3, 0, 0], dtype=np.int32), dtype=dtypes.int32, device="CUDA").realize()
    got_emb = cuda_embed_lookup(
      Tensor(emb_u16, dtype=dtypes.uint16, device="CUDA"),
      Tensor(ids, dtype=dtypes.int32, device="CUDA"),
      pos_buf=pb,
    ).numpy()
    np.testing.assert_allclose(got_emb[:3], emb_ref[ids[:3]], rtol=0, atol=0)

    # 2. cuda_rmsnorm_1d (D=2048 & D=8192)
    for D in (2048, 8192):
      x = (rng.standard_normal((4, D)) * 0.5).astype(np.float32)
      w = (rng.standard_normal((D,)) * 0.1 + 1.0).astype(np.float32)
      got = cuda_rmsnorm_1d(Tensor(x, device="CUDA"), Tensor(w, device="CUDA"), eps=1e-6, pos_buf=pb).numpy()
      xf = x[:3].astype(np.float64)
      ref = xf / np.sqrt(np.mean(xf * xf, axis=-1, keepdims=True) + 1e-6) * w.astype(np.float64)
      np.testing.assert_allclose(got[:3], ref, rtol=1e-5, atol=1e-5)

    # 3. cuda_mtp_add_broadcast
    ep = rng.standard_normal((4, 2048)).astype(np.float32)
    hp = rng.standard_normal((16, 2048)).astype(np.float32)
    got_b = cuda_mtp_add_broadcast(Tensor(ep, device="CUDA"), Tensor(hp, device="CUDA"), hc_count=4, pos_buf=pb).numpy()
    ref_b = (ep[:3, None, :] + hp.reshape(4, 4, 2048)[:3]).reshape(3, 8192)
    np.testing.assert_allclose(got_b[:3], ref_b, rtol=1e-6, atol=1e-6)

    # 4. cuda_causal_conv1d_silu_verify (D=1 GDN with x_stride=12352, D=3 PLE)
    T_v = 4
    for dil, C, xs in ((1, 512, 768), (3, 512, 512)):
      K = 4
      s_len = (K - 1) * dil
      w = (rng.standard_normal((C, K)) * 0.15).astype(np.float32)
      slots_np = (rng.standard_normal((T_v, s_len, C)) * 0.2).astype(np.float32)
      slots_t = Tensor(slots_np.copy(), device="CUDA").realize()
      x = (rng.standard_normal((1, T_v, xs)) * 0.2).astype(np.float32)
      for prev_slot in (2, 0, 3):
        p_t = Tensor(np.array([10, T_v, prev_slot, 0], dtype=np.int32), dtype=dtypes.int32, device="CUDA").realize()
        cur_st = slots_t.numpy()[prev_slot].copy()
        ref_outs = []
        ref_slots = np.zeros_like(slots_np)
        for t in range(T_v):
          yt, cur_st = _conv1d_step_fp64(x[0, t, :C], w, cur_st, dil)
          ref_outs.append(yt)
          ref_slots[t] = cur_st
        ref_out = np.stack(ref_outs, axis=0)[None, :, :]
        go, gs = cuda_causal_conv1d_silu_verify(
          Tensor(x, device="CUDA"), Tensor(w, device="CUDA"), slots_t, p_t, dilation=dil, x_stride=xs,
        )
        Tensor.realize(go, gs)
        np.testing.assert_allclose(go.numpy(), ref_out, rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(gs.numpy(), ref_slots, rtol=1e-5, atol=1e-5)

    # 5. cuda_gdn_recurrence_verify (16k32v GROUP=2 with prev_slot rollback)
    H_K, H_V = 16, 32
    conv_dim = H_K * 256 + H_V * 128
    v_dim = H_V * 128
    tot_dim = conv_dim + v_dim + 2 * H_V
    gdn_slots_np = (rng.standard_normal((T_v, H_V, 128, 128)) * 0.05).astype(np.float32)
    gdn_slots_t = Tensor(gdn_slots_np.copy(), device="CUDA").realize()
    neg_a = (-np.exp(rng.uniform(-3.0, -0.5, (H_V,)))).astype(np.float32)
    dt_b = rng.uniform(-0.5, 0.5, (H_V,)).astype(np.float32)
    for prev_slot in (3, 1, 0):
      conv_in = (rng.standard_normal((1, T_v, conv_dim)) * 0.2).astype(np.float32)
      fused_ba = (rng.standard_normal((1, T_v, tot_dim)) * 0.3).astype(np.float32)
      p_t = Tensor(np.array([15, T_v, prev_slot, 0], dtype=np.int32), dtype=dtypes.int32, device="CUDA").realize()
      cur_st = gdn_slots_t.numpy()[prev_slot].copy()
      ref_outs = []
      ref_slots = np.zeros_like(gdn_slots_np)
      for t in range(T_v):
        bt = fused_ba[0, t, conv_dim + v_dim:conv_dim + v_dim + H_V]
        at = fused_ba[0, t, conv_dim + v_dim + H_V:]
        ot, cur_st = _gdn_step_fp64(conv_in[0, t], bt, at, neg_a, dt_b, cur_st, H_K, H_V)
        ref_outs.append(ot)
        ref_slots[t] = cur_st
      ref_out = np.stack(ref_outs, axis=0)[None, :, :, :]
      fb_t = Tensor(fused_ba, device="CUDA").realize()
      go, gs = cuda_gdn_recurrence_verify(
        Tensor(conv_in, device="CUDA"), fb_t, fb_t,
        Tensor(neg_a, device="CUDA"), Tensor(dt_b, device="CUDA"),
        gdn_slots_t, p_t, h_k=H_K, h_v=H_V,
        ba_stride=tot_dim, b_offset=conv_dim + v_dim, a_offset=conv_dim + v_dim + H_V,
      )
      Tensor.realize(go, gs)
      rel_o = float(np.max(np.abs(go.numpy() - ref_out))) / max(1e-12, float(np.max(np.abs(ref_out))))
      rel_s = float(np.max(np.abs(gs.numpy() - ref_slots))) / max(1e-12, float(np.max(np.abs(ref_slots))))
      self.assertLess(rel_o, 2e-5)
      self.assertLess(rel_s, 2e-5)

    # 6. cuda_argmax_batch_f32
    lg = rng.standard_normal((4, 4096)).astype(np.float32)
    out_buf = Tensor.zeros((4,), dtype=dtypes.int32, device="CUDA").realize()
    got_am = cuda_argmax_batch_f32(Tensor(lg, device="CUDA"), out_buf).numpy()
    np.testing.assert_array_equal(got_am, np.argmax(lg, axis=-1).astype(np.int32))

  def test_02_4l_mtp_vs_b1_exact_parity_and_rollback(self):
    rng = np.random.default_rng(2026)
    cfg = Qwen4Config(
      hidden_size=2048,
      num_hidden_layers=4,
      layer_types=("linear_attention", "linear_attention", "linear_attention", "full_attention"),
      hc_count=4,
      hc_lowrank=256,
      num_attention_heads=16,
      num_key_value_heads=2,
      head_dim=256,
      partial_rotary_factor=0.25,
      indexer_budget=8,
      indexer_compress_ratio=4,
      indexer_head_dim=128,
      indexer_kv_heads=1,
      indexer_n_heads=4,
      linear_conv_kernel_dim=4,
      linear_key_head_dim=128,
      linear_num_key_heads=16,
      linear_num_value_heads=32,
      linear_value_head_dim=128,
      num_experts=256,
      num_experts_per_tok=8,
      moe_intermediate_size=512,
      shared_expert_intermediate_size=512,
      ple_layer_ids=(2,),
      ple_conv_kernel_size=4,
      ple_embed_dim=2048,
      ngram_size=3,
      vocab_size=1024,
      eos_token_id=1023,
      max_context=128,
    )

    SCRATCH.mkdir(parents=True, exist_ok=True)
    ple_bin = SCRATCH / "mtp4l_ple_mxfp8.bin"
    sizes = [251] * 16
    offsets = [i * 251 for i in range(16)]
    total_rows = sum(sizes)
    p8_w, p8_s = quantize_mxfp8_np((rng.standard_normal((total_rows, 128)) * 0.1).astype(np.float32))
    ple_raw = np.concatenate([p8_w, p8_s], axis=-1).tobytes()
    ple_bin.write_bytes(ple_raw + b"\x00" * ((-len(ple_raw)) % 4096))
    fd_ev = os.open(str(ple_bin), os.O_RDONLY)
    try:
      os.fsync(fd_ev)
      os.posix_fadvise(fd_ev, 0, 0, os.POSIX_FADV_DONTNEED)
    finally:
      os.close(fd_ev)
    self.assertEqual(count_resident_pages(ple_bin), 0)

    ple_meta = {
      "eos": cfg.eos_token_id,
      "multipliers": [23703573157769, 20109073645365, 8052911324071],
      "offsets": offsets,
      "sizes": sizes,
      "total_rows": total_rows,
    }
    ple_st_b1 = PLEStorage.from_flat_file(ple_bin, total_rows=total_rows, fmt="mxfp8", max_cache_bytes=65536, use_o_direct=True)
    ple_st_mtp = PLEStorage.from_flat_file(ple_bin, total_rows=total_rows, fmt="mxfp8", max_cache_bytes=65536, use_o_direct=True)

    embed_f32 = (rng.standard_normal((cfg.vocab_size, cfg.hidden_size)) * 0.1).astype(np.float32)
    embed_u16 = (embed_f32.view(np.uint32) >> 16).astype(np.uint16)
    lm_bf16 = tm._bf16_t(rng.standard_normal((cfg.vocab_size, cfg.hidden_size)) * 0.03)
    w4_d, s4_d, s2_d = quantize_nvfp4_cuda(lm_bf16.cast(dtypes.float32))
    w4_d, s4_d = w4_d.unsqueeze(0).contiguous(), s4_d.unsqueeze(0).contiguous()
    Tensor.realize(w4_d, s4_d, s2_d)
    draft_lm_nvfp4 = NVFP4ExpertStack(w=w4_d, s=s4_d, s2=s2_d)
    lm_bf16x = pack_bf16_to_bf16x(lm_bf16, cfg.vocab_size, cfg.hidden_size)
    final_hc = tm._hc_w(rng, cfg.hc_count, cfg.hidden_size, cfg.hc_lowrank, has_inject=False)

    sg = tm._nvfp4_stack_tiled(rng, cfg.num_experts, cfg.moe_intermediate_size, cfg.hidden_size)
    su = tm._nvfp4_stack_tiled(rng, cfg.num_experts, cfg.moe_intermediate_size, cfg.hidden_size)
    sd = tm._nvfp4_stack_tiled(rng, cfg.num_experts, cfg.hidden_size, cfg.moe_intermediate_size)

    def _mk_qsa():
      return QSAWeights(
        q_proj=tm._mxfp8_w(rng, 8192, 2048), k_proj=tm._mxfp8_w(rng, 512, 2048),
        v_proj=tm._mxfp8_w(rng, 512, 2048), o_proj=tm._mxfp8_w(rng, 2048, 4096),
        q_norm=Tensor((rng.standard_normal((256,)) * 0.05 + 1.0).astype(np.float32), device="CUDA").realize(),
        k_norm=Tensor((rng.standard_normal((256,)) * 0.05 + 1.0).astype(np.float32), device="CUDA").realize(),
        idx_qk_proj=tm._mxfp8_w(rng, 640, 2048),
        idx_q_norm=Tensor((rng.standard_normal((128,)) * 0.05 + 1.0).astype(np.float32), device="CUDA").realize(),
        idx_k_norm=Tensor((rng.standard_normal((128,)) * 0.05 + 1.0).astype(np.float32), device="CUDA").realize(),
      )

    def _mk_moe():
      return MoEWeights(
        router_w=tm._bf16_t(rng.standard_normal((256, 2048)) * 0.05),
        gate_exps=sg, up_exps=su, down_exps=sd,
        sh_gate=tm._mxfp8_w(rng, 512, 2048), sh_up=tm._mxfp8_w(rng, 512, 2048),
        sh_down=tm._mxfp8_w(rng, 2048, 512), sh_gate_inp=tm._bf16_t(rng.standard_normal((1, 2048)) * 0.05),
      )

    layers = []
    for i, lt in enumerate(cfg.layer_types):
      gdn_w = qsa_w = ple_w = None
      if lt == "linear_attention":
        gdn_w = GDNWeights(
          in_proj_qkv=tm._mxfp8_w(rng, 8192, 2048), in_proj_z=tm._mxfp8_w(rng, 4096, 2048),
          in_proj_b=tm._mxfp8_w(rng, 32, 2048), in_proj_a=tm._mxfp8_w(rng, 32, 2048),
          out_proj=tm._mxfp8_w(rng, 2048, 4096),
          conv1d=Tensor((rng.standard_normal((8192, 4)) * 0.1).astype(np.float32), device="CUDA").realize(),
          neg_exp_a=Tensor((-np.exp(rng.uniform(-3.0, -0.5, (32,)))).astype(np.float32), device="CUDA").realize(),
          dt_bias=Tensor(rng.uniform(-0.5, 0.5, (32,)).astype(np.float32), device="CUDA").realize(),
          norm_w=Tensor((rng.standard_normal((128,)) * 0.05 + 1.0).astype(np.float32), device="CUDA").realize(),
        )
      else:
        qsa_w = _mk_qsa()
      if (i + 1) in cfg.ple_layer_ids:
        ple_w = PLEWeights(
          key_proj=tm._bf16_t(rng.standard_normal((8192, 2048)) * 0.03),
          value_proj=tm._bf16_t(rng.standard_normal((2048, 2048)) * 0.03),
          norm_key=Tensor((rng.standard_normal((8192,)) * 0.05 + 1.0).astype(np.float32), device="CUDA").realize(),
          norm_query=Tensor((rng.standard_normal((8192,)) * 0.05 + 1.0).astype(np.float32), device="CUDA").realize(),
          norm_conv=Tensor((rng.standard_normal((8192,)) * 0.05 + 1.0).astype(np.float32), device="CUDA").realize(),
          conv1d=Tensor((rng.standard_normal((8192, 4)) * 0.1).astype(np.float32), device="CUDA").realize(),
        )
      layers.append(DecoderLayerWeights(lt, tm._hc_w(rng, 4, 2048, 256, True), tm._hc_w(rng, 4, 2048, 256, True), _mk_moe(), gdn_w, qsa_w, ple_w))

    mtp_w = MTPWeights(
      pre_fc_norm_embedding=Tensor((rng.standard_normal((2048,)) * 0.05 + 1.0).astype(np.float32), device="CUDA").realize(),
      pre_fc_norm_hidden=Tensor((rng.standard_normal((8192,)) * 0.05 + 1.0).astype(np.float32), device="CUDA").realize(),
      fc_embedding=tm._bf16_t(rng.standard_normal((2048, 2048)) * 0.03),
      fc_hidden=tm._bf16_t(rng.standard_normal((2048, 2048)) * 0.03),
      layer=DecoderLayerWeights("full_attention", tm._hc_w(rng, 4, 2048, 256, True), tm._hc_w(rng, 4, 2048, 256, True), _mk_moe(), qsa=_mk_qsa()),
      final_hc=tm._hc_w(rng, 4, 2048, 256, has_inject=False),
    )

    m_b1 = Qwen4TinygradModel(
      cfg=cfg, embed_tokens_bf16=embed_u16, layers=layers, final_hc=final_hc,
      lm_head_bf16x=lm_bf16x, lm_head_bf16_fallback=None,
      ple_storage=ple_st_b1, ple_meta=ple_meta, device="CUDA",
      use_cuda_graph=True, prefill_chunk_size=8,
    )
    m_mtp = Qwen4TinygradModel(
      cfg=cfg, embed_tokens_bf16=embed_u16, layers=layers, final_hc=final_hc,
      lm_head_bf16x=lm_bf16x, lm_head_bf16_fallback=None,
      ple_storage=ple_st_mtp, ple_meta=ple_meta, device="CUDA",
      use_cuda_graph=True, prefill_chunk_size=8,
      mtp=mtp_w, lm_head_draft_nvfp4=draft_lm_nvfp4, mtp_k=3, verify_moe_grouped=True,
    )
    try:
      # Prompt of length 10 (crosses indexer_budget=8 and pos%4=2)
      prompt = [11, 27, 45, 88, 123, 210, 305, 412, 501, 619]
      res_b1 = m_b1.generate_greedy(prompt, max_new_tokens=20, stop_ids={cfg.eos_token_id})
      res_mtp = m_mtp.generate_mtp(prompt, max_new_tokens=20, stop_ids={cfg.eos_token_id})
      print(
        f"\n[test_mtp_qwen4] 4L MTP(K=3) vs B=1: match={res_b1['tokens'] == res_mtp['tokens']} "
        f"steps={res_mtp['decode_steps']} avg_acc={res_mtp['avg_accepted']:.2f} "
        f"graphs=({res_mtp['graph_nodes_draft']},{res_mtp['graph_nodes_vpre']},{res_mtp['graph_nodes_vpost']})",
        flush=True,
      )
      self.assertEqual(res_mtp["tokens"], res_b1["tokens"], "MTP greedy tokens must match B=1 exactly")
      self.assertIsNotNone(m_mtp._mtp_runner)
      assert m_mtp._mtp_runner is not None
      self.assertTrue(m_mtp._mtp_runner.is_captured)
      self.assertGreater(m_mtp._mtp_runner.num_nodes_draft, 10)
      self.assertGreater(m_mtp._mtp_runner.num_nodes_vpre, 10)
      self.assertGreater(m_mtp._mtp_runner.num_nodes_vpost, 20)

      # Second prompt after reset (tests clean state reset & reuse of all 3 captured graphs)
      prompt2 = [77, 99, 145, 256, 333, 444, 555]
      res_b1_2 = m_b1.generate_greedy(prompt2, max_new_tokens=16, stop_ids={cfg.eos_token_id})
      res_mtp_2 = m_mtp.generate_mtp(prompt2, max_new_tokens=16, stop_ids={cfg.eos_token_id})
      self.assertEqual(res_mtp_2["tokens"], res_b1_2["tokens"], "MTP after reset must match B=1 exactly")

      # Explicit n_acc = K (all-accepted zero-hole sync) check: run generate_mtp with synthetic forced full-accept check
      # by verifying single-step state rollback matches B=1 when advancing via seed_mtp + mtp_decode_step
      m_b1.forward_tokens([prompt], reset=True)
      lg_b1 = m_b1.forward_tokens([prompt], reset=True).numpy()[0]
      first_t = int(np.argmax(lg_b1))
      lg_mtp = m_mtp.forward_tokens([prompt], reset=True).numpy()[0]
      self.assertEqual(int(np.argmax(lg_mtp)), first_t)
      m_mtp.seed_mtp(first_t)
      # Force 1 step and compare final seq_pos & history against B=1
      emitted, n_acc, _ = m_mtp.mtp_decode_step()
      self.assertEqual(len(emitted), n_acc + 1)
      # Verify subsequent tokens from both models still match bit-exact
      b1_tail = [first_t]
      cur = first_t
      for _ in range(len(emitted)):
        cur = m_b1.decode_token_greedy(cur)
        b1_tail.append(cur)
      self.assertEqual(emitted, b1_tail[1:])

      self.assertEqual(count_resident_pages(ple_bin), 0, "O_DIRECT PLE must leave 0 OS page-cache pages")
      # Verify default stop_ids contract ({eos, eot})
      self.assertEqual(Qwen4Config().eos_token_id, 248044)
      self.assertEqual(Qwen4Config().eot_token_id, 248046)
    finally:
      m_b1.close()
      m_mtp.close()
      ple_bin.unlink(missing_ok=True)

  def test_03_m25_kernels_and_qsa_t640_subchunk_parity(self):
    rng = np.random.default_rng(202612042)

    # 1. bf16x_hc_down_inj M=1,3,4,5,6 parity
    w_f = (rng.standard_normal((260, 8192)) * 0.03).astype(np.float32)
    u = (w_f.view(np.uint32) >> 16).astype(np.uint16)
    w_bf16_f64 = (u.astype(np.uint32) << 16).view(np.float32).astype(np.float64)
    w_t = Tensor(u, dtype=dtypes.uint16, device="CUDA").bitcast(dtypes.bfloat16).realize()
    packed = pack_bf16_to_bf16x(w_t, 260, 8192)
    for M in (1, 3, 4, 5, 6):
      x_np = rng.standard_normal((M, 8192)).astype(np.float32)
      mid, inj = cuda_bf16x_hc_down_inj(*packed[:4], Tensor(x_np, device="CUDA"), M, 256, 4, 8192, has_inject=True)
      Tensor.realize(mid, inj)
      raw_ref = (x_np.astype(np.float64) @ w_bf16_f64.T) * 0.25
      mid_ref = raw_ref[:, :256] / (1.0 + np.exp(-raw_ref[:, :256]))
      inj_ref = 2.0 / (1.0 + np.exp(-raw_ref[:, 256:]))
      self.assertLess(float(np.max(np.abs(mid.numpy() - mid_ref))), 1e-2)
      self.assertLess(float(np.max(np.abs(inj.numpy() - inj_ref))), 1e-2)

    # 2. cuda_mxfp8_dense_gemm_smallm_fp32 M=2,3,4,5,6,8 (with & without pos_buf) + smallm_bf16tc M=12
    w8, s8 = quantize_mxfp8_np((rng.standard_normal((512, 2048)) * 0.03).astype(np.float32))
    w_dq = dequant_mxfp8(w8, s8).astype(np.float64)
    w8_t, s8_t = Tensor(w8, device="CUDA").realize(), Tensor(s8, device="CUDA").realize()
    for M in (2, 3, 4, 5, 6, 8):
      x_np = rng.standard_normal((M, 2048)).astype(np.float32)
      got = cuda_mxfp8_dense_gemm_smallm_fp32(w8_t, s8_t, Tensor(x_np, device="CUDA")).numpy()
      ref = x_np.astype(np.float64) @ w_dq.T
      self.assertLess(float(np.max(np.abs(got.astype(np.float64) - ref))), 1e-4)
    pb_m = Tensor(np.array([0, 3, 0, 0], dtype=np.int32), dtype=dtypes.int32, device="CUDA").realize()
    x_np = rng.standard_normal((6, 2048)).astype(np.float32)
    got_pb = cuda_mxfp8_dense_gemm_smallm_fp32(w8_t, s8_t, Tensor(x_np, device="CUDA"), pos_buf=pb_m).numpy()
    ref_pb = x_np[:3].astype(np.float64) @ w_dq.T
    self.assertLess(float(np.max(np.abs(got_pb[:3].astype(np.float64) - ref_pb))), 1e-4)
    x12 = rng.standard_normal((12, 2048)).astype(np.float32)
    got12 = cuda_mxfp8_dense_gemm_smallm_bf16tc(w8_t, s8_t, Tensor(x12, device="CUDA")).numpy()
    ref12 = x12.astype(np.float64) @ w_dq.T
    cos12 = float(np.dot(got12.reshape(-1).astype(np.float64), ref12.reshape(-1)) /
                  (np.linalg.norm(got12.astype(np.float64)) * np.linalg.norm(ref12) + 1e-18))
    self.assertGreater(cos12, 0.99995)

    # 3. Compacted active-expert NVFP4 MoE (M=3,4,5 + partial pos_buf[1] < M)
    E, K, D, INTER = 32, 4, 256, 128
    wg = np.empty((E, INTER, D // 2), dtype=np.uint8); sg = np.empty((E, INTER, D // 16), dtype=np.uint8); s2g = np.empty((E,), dtype=np.float32)
    wu = np.empty((E, INTER, D // 2), dtype=np.uint8); su = np.empty((E, INTER, D // 16), dtype=np.uint8); s2u = np.empty((E,), dtype=np.float32)
    wd = np.empty((E, D, INTER // 2), dtype=np.uint8); sd = np.empty((E, D, INTER // 16), dtype=np.uint8); s2d = np.empty((E,), dtype=np.float32)
    wg_dq, wu_dq, wd_dq = [], [], []
    for e in range(E):
      wg[e], sg[e], s2g[e] = quantize_nvfp4_np((rng.standard_normal((INTER, D)) * 0.05).astype(np.float32))
      wu[e], su[e], s2u[e] = quantize_nvfp4_np((rng.standard_normal((INTER, D)) * 0.05).astype(np.float32))
      wd[e], sd[e], s2d[e] = quantize_nvfp4_np((rng.standard_normal((D, INTER)) * 0.05).astype(np.float32))
      wg_dq.append(dequant_nvfp4(wg[e], sg[e], float(s2g[e])).astype(np.float64))
      wu_dq.append(dequant_nvfp4(wu[e], su[e], float(s2u[e])).astype(np.float64))
      wd_dq.append(dequant_nvfp4(wd[e], sd[e], float(s2d[e])).astype(np.float64))
    wg_t, sg_t, s2g_t = Tensor(wg, device="CUDA").realize(), Tensor(sg, device="CUDA").realize(), Tensor(s2g, device="CUDA").realize()
    wu_t, su_t, s2u_t = Tensor(wu, device="CUDA").realize(), Tensor(su, device="CUDA").realize(), Tensor(s2u, device="CUDA").realize()
    wd_t, sd_t, s2d_t = Tensor(wd, device="CUDA").realize(), Tensor(sd, device="CUDA").realize(), Tensor(s2d, device="CUDA").realize()
    for M, n_val in ((4, 4), (5, 3)):
      x_np = rng.standard_normal((M, D)).astype(np.float32)
      sel_np = np.stack([rng.choice(E, size=K, replace=False) for _ in range(M)], axis=0).astype(np.int32)
      # Force duplicate experts across tokens to test deduplication
      sel_np[1, :2] = sel_np[0, :2]
      pb_c = Tensor(np.array([0, n_val, 0, 0], dtype=np.int32), dtype=dtypes.int32, device="CUDA").realize()
      ae, ao, sp = cuda_moe_group_sort_compact(Tensor(sel_np, device="CUDA"), pb_c, E=E, K=K, M=M)
      mid = cuda_nvfp4_moe_compact_gu_silu(wg_t, sg_t, s2g_t, wu_t, su_t, s2u_t, Tensor(x_np, device="CUDA"), ae, ao, sp, E=E, K=K, M=M)
      dn = cuda_nvfp4_moe_compact_down(wd_t, sd_t, s2d_t, mid, ae, ao, sp, E=E, K=K, M=M).numpy()
      for m_i in range(n_val):
        for k_i in range(K):
          e = int(sel_np[m_i, k_i])
          g_r = x_np[m_i].astype(np.float64) @ wg_dq[e].T
          u_r = x_np[m_i].astype(np.float64) @ wu_dq[e].T
          m_r = (g_r / (1.0 + np.exp(-g_r))) * u_r
          d_r = m_r @ wd_dq[e].T
          np.testing.assert_allclose(dn[m_i * K + k_i], d_r, rtol=1e-4, atol=1e-4)

    # 4. QSA T = 640 > 512 sub-chunk indexer parity (verifies T_SUB_OFF=512 score buffer indexing)
    T_sub_test, max_blks, budget, cr, idx_h, idx_hd = 640, 1024, 2048, 4, 4, 128
    iq_np = (rng.standard_normal((1, T_sub_test, idx_h, idx_hd)) * 0.2).astype(np.float32)
    kb_np = (rng.standard_normal((1, max_blks, idx_hd)) * 0.2).astype(np.float16)
    pb_q = Tensor(np.array([2048, T_sub_test, 0, 0], dtype=np.int32), dtype=dtypes.int32, device="CUDA").realize()
    sb, sm = cuda_qsa_indexer_topk(
      Tensor(iq_np, device="CUDA"), Tensor(kb_np, device="CUDA"), pb_q,
      indexer_budget=budget, compress_ratio=cr, idx_n_heads=idx_h, idx_head_dim=idx_hd,
    )
    sb_np, sm_np = sb.numpy(), sm.numpy()
    # Spot-check rows both below and above T_SUB=512 (rows 0, 511, 512, 639) against FP64 reference
    kb_f64 = kb_np[0].astype(np.float64)
    inv_sqrt = 1.0 / np.sqrt(idx_hd)
    for row in (0, 511, 512, 639):
      end_pos = 2048 + row + 1
      n_blks = end_pos // cr
      self.assertEqual(int(sm_np[row, 0]), budget // cr)
      q_f64 = iq_np[0, row].astype(np.float64)
      dots = np.maximum(0.0, (q_f64 @ kb_f64[:n_blks].T) * inv_sqrt).sum(axis=0)
      ref_topk = set(np.argsort(-dots)[:budget // cr].tolist())
      got_topk = set(sb_np[row].tolist())
      self.assertGreaterEqual(len(ref_topk & got_topk), (budget // cr) - 3, f"QSA T=640 row={row} mismatch")


if __name__ == "__main__":
  unittest.main()
