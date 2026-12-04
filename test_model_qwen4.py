"""Synthetic 4-layer end-to-end parity & CUDA Graph test for Qwen4TinygradModel."""

from __future__ import annotations

import os
from pathlib import Path
import unittest

import numpy as np
from tinygrad import Tensor, dtypes

from bf16x_qwen4 import pack_bf16_to_bf16x
from model_qwen4 import (
  DecoderLayerWeights,
  GDNWeights,
  GatedResidualWeights,
  MXFP8Weight,
  MoEWeights,
  NVFP4ExpertStack,
  PLEWeights,
  QSAWeights,
  Qwen4Config,
  Qwen4TinygradModel,
)
from ple_nvme import PLEStorage, count_resident_pages
from quant_sm121 import quantize_mxfp8_np, quantize_nvfp4_np

SCRATCH = Path(__file__).resolve().parent / ".test_scratch"


def _bf16_t(arr: np.ndarray) -> Tensor:
  u16 = (np.ascontiguousarray(arr, dtype=np.float32).view(np.uint32) >> 16).astype(np.uint16)
  return Tensor(u16, dtype=dtypes.uint16, device="CUDA").bitcast(dtypes.bfloat16).realize()


def _mxfp8_w(rng: np.random.Generator, O: int, I: int, scale: float = 0.03) -> MXFP8Weight:
  w, s = quantize_mxfp8_np((rng.standard_normal((O, I)) * scale).astype(np.float32))
  return MXFP8Weight(w=Tensor(w, device="CUDA").realize(), s=Tensor(s, device="CUDA").realize())


def _nvfp4_stack_tiled(rng: np.random.Generator, E: int, O: int, I: int, tile_unique: int = 8) -> NVFP4ExpertStack:
  w_sub = np.empty((tile_unique, O, I // 2), dtype=np.uint8)
  s_sub = np.empty((tile_unique, O, I // 16), dtype=np.uint8)
  s2_sub = np.empty((tile_unique,), dtype=np.float32)
  for e in range(tile_unique):
    w_sub[e], s_sub[e], s2_sub[e] = quantize_nvfp4_np((rng.standard_normal((O, I)) * 0.03).astype(np.float32))
  rep = E // tile_unique
  return NVFP4ExpertStack(
    w=Tensor(np.tile(w_sub, (rep, 1, 1)), device="CUDA").realize(),
    s=Tensor(np.tile(s_sub, (rep, 1, 1)), device="CUDA").realize(),
    s2=Tensor(np.tile(s2_sub, rep), device="CUDA").realize(),
  )


def _hc_w(rng: np.random.Generator, hc: int, D: int, lr: int, has_inject: bool = True) -> GatedResidualWeights:
  I_hc = hc * D
  return GatedResidualWeights(
    hc_norm_w=Tensor((rng.standard_normal((I_hc,)) * 0.05 + 1.0).astype(np.float32), device="CUDA").realize(),
    down_w=_bf16_t(rng.standard_normal((lr, I_hc)) * 0.03),
    up_w=_bf16_t(rng.standard_normal((I_hc, lr)) * 0.03),
    inject_w=_bf16_t(rng.standard_normal((hc, I_hc)) * 0.03) if has_inject else None,
    has_inject=has_inject,
  )


class TestModelQwen4(unittest.TestCase):
  def test_01_prefill_vs_decode_parity_and_cuda_graphs(self):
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

    # Create O_DIRECT MXFP8 PLE binary under .test_scratch/
    SCRATCH.mkdir(parents=True, exist_ok=True)
    ple_bin = SCRATCH / "model4l_ple_mxfp8.bin"
    sizes = [251] * 16
    offsets = [i * 251 for i in range(16)]
    total_rows = sum(sizes)
    ple_vals = (rng.standard_normal((total_rows, 128)) * 0.1).astype(np.float32)
    p8_w, p8_s = quantize_mxfp8_np(ple_vals)
    ple_raw = np.concatenate([p8_w, p8_s], axis=-1).tobytes()
    pad = (-len(ple_raw)) % 4096
    ple_bin.write_bytes(ple_raw + b"\x00" * pad)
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
    ple_storage = PLEStorage.from_flat_file(ple_bin, total_rows=total_rows, fmt="mxfp8", max_cache_bytes=65536, use_o_direct=True)

    embed_f32 = (rng.standard_normal((cfg.vocab_size, cfg.hidden_size)) * 0.1).astype(np.float32)
    embed_u16 = (embed_f32.view(np.uint32) >> 16).astype(np.uint16)
    lm_bf16 = _bf16_t(rng.standard_normal((cfg.vocab_size, cfg.hidden_size)) * 0.03)
    lm_bf16x = pack_bf16_to_bf16x(lm_bf16, cfg.vocab_size, cfg.hidden_size)
    final_hc = _hc_w(rng, cfg.hc_count, cfg.hidden_size, cfg.hc_lowrank, has_inject=False)

    # Share tiled expert stacks across the 4 synthetic layers to keep unit test memory/time tiny
    shared_gate = _nvfp4_stack_tiled(rng, cfg.num_experts, cfg.moe_intermediate_size, cfg.hidden_size)
    shared_up = _nvfp4_stack_tiled(rng, cfg.num_experts, cfg.moe_intermediate_size, cfg.hidden_size)
    shared_down = _nvfp4_stack_tiled(rng, cfg.num_experts, cfg.hidden_size, cfg.moe_intermediate_size)

    layers: list[DecoderLayerWeights] = []
    for i, ltype in enumerate(cfg.layer_types):
      gdn_w = None
      qsa_w = None
      if ltype == "linear_attention":
        gdn_w = GDNWeights(
          in_proj_qkv=_mxfp8_w(rng, 8192, 2048),
          in_proj_z=_mxfp8_w(rng, 4096, 2048),
          in_proj_b=_mxfp8_w(rng, 32, 2048),
          in_proj_a=_mxfp8_w(rng, 32, 2048),
          out_proj=_mxfp8_w(rng, 2048, 4096),
          conv1d=Tensor((rng.standard_normal((8192, 4)) * 0.1).astype(np.float32), device="CUDA").realize(),
          neg_exp_a=Tensor((-np.exp(rng.uniform(-3.0, -0.5, (32,)))).astype(np.float32), device="CUDA").realize(),
          dt_bias=Tensor(rng.uniform(-0.5, 0.5, (32,)).astype(np.float32), device="CUDA").realize(),
          norm_w=Tensor((rng.standard_normal((128,)) * 0.05 + 1.0).astype(np.float32), device="CUDA").realize(),
        )
      else:
        qsa_w = QSAWeights(
          q_proj=_mxfp8_w(rng, 8192, 2048),
          k_proj=_mxfp8_w(rng, 512, 2048),
          v_proj=_mxfp8_w(rng, 512, 2048),
          o_proj=_mxfp8_w(rng, 2048, 4096),
          q_norm=Tensor((rng.standard_normal((256,)) * 0.05 + 1.0).astype(np.float32), device="CUDA").realize(),
          k_norm=Tensor((rng.standard_normal((256,)) * 0.05 + 1.0).astype(np.float32), device="CUDA").realize(),
          idx_qk_proj=_mxfp8_w(rng, 640, 2048),
          idx_q_norm=Tensor((rng.standard_normal((128,)) * 0.05 + 1.0).astype(np.float32), device="CUDA").realize(),
          idx_k_norm=Tensor((rng.standard_normal((128,)) * 0.05 + 1.0).astype(np.float32), device="CUDA").realize(),
        )
      ple_w = None
      if (i + 1) in cfg.ple_layer_ids:
        ple_w = PLEWeights(
          key_proj=_bf16_t(rng.standard_normal((8192, 2048)) * 0.03),
          value_proj=_bf16_t(rng.standard_normal((2048, 2048)) * 0.03),
          norm_key=Tensor((rng.standard_normal((8192,)) * 0.05 + 1.0).astype(np.float32), device="CUDA").realize(),
          norm_query=Tensor((rng.standard_normal((8192,)) * 0.05 + 1.0).astype(np.float32), device="CUDA").realize(),
          norm_conv=Tensor((rng.standard_normal((8192,)) * 0.05 + 1.0).astype(np.float32), device="CUDA").realize(),
          conv1d=Tensor((rng.standard_normal((8192, 4)) * 0.1).astype(np.float32), device="CUDA").realize(),
        )
      moe_w = MoEWeights(
        router_w=_bf16_t(rng.standard_normal((256, 2048)) * 0.05),
        gate_exps=shared_gate,
        up_exps=shared_up,
        down_exps=shared_down,
        sh_gate=_mxfp8_w(rng, 512, 2048),
        sh_up=_mxfp8_w(rng, 512, 2048),
        sh_down=_mxfp8_w(rng, 2048, 512),
        sh_gate_inp=_bf16_t(rng.standard_normal((1, 2048)) * 0.05),
      )
      layers.append(DecoderLayerWeights(
        layer_type=ltype,
        attn_hc=_hc_w(rng, 4, 2048, 256, has_inject=True),
        mlp_hc=_hc_w(rng, 4, 2048, 256, has_inject=True),
        moe=moe_w, gdn=gdn_w, qsa=qsa_w, ple=ple_w,
      ))

    model = Qwen4TinygradModel(
      cfg=cfg, embed_tokens_bf16=embed_u16, layers=layers, final_hc=final_hc,
      lm_head_bf16x=lm_bf16x, lm_head_bf16_fallback=None,
      ple_storage=ple_storage, ple_meta=ple_meta,
      device="CUDA", use_cuda_graph=True, prefill_chunk_size=8,
    )
    model_tc = Qwen4TinygradModel(
      cfg=cfg, embed_tokens_bf16=embed_u16, layers=layers, final_hc=final_hc,
      lm_head_bf16x=lm_bf16x, lm_head_bf16_fallback=None,
      ple_storage=ple_storage, ple_meta=ple_meta,
      device="CUDA", use_cuda_graph=True, prefill_chunk_size=64,
    )
    try:
      seq = [11, 27, 45, 88, 123, 210, 305, 412, 501, 619, 77, 99, 145, 256, 333, 444, 555, 666,
             18, 72, 134, 289, 410, 512, 601, 709, 815, 920]
      # 1. Multi-chunk async CUDA Graph prefill (28 = 8+8+8+4, crosses indexer_budget=8)
      lg_pf = model.forward_tokens([seq], reset=True).numpy()[0].copy()
      self.assertFalse(np.isnan(lg_pf).any())

      # 2. Prefill(18) + 10x dual-stage overlapped B=1 CUDA Graph decode
      _ = model.forward_tokens([seq[:18]], reset=True)
      lg_inc = None
      for tok in seq[18:]:
        lg_inc = model.forward_tokens([[tok]], reset=False).numpy()[0].copy()
      assert lg_inc is not None

      # 3. Reset + 28x B=1 CUDA Graph decode from pos=0 (crosses dense<=8 -> sparse>8)
      model.reset(1)
      lg_dec = None
      for tok in seq:
        lg_dec = model.forward_tokens([[tok]], reset=False).numpy()[0].copy()
      assert lg_dec is not None

      # 4. Repeat after reset: bit-exact determinism
      model.reset(1)
      lg_dec_rep = None
      for tok in seq:
        lg_dec_rep = model.forward_tokens([[tok]], reset=False).numpy()[0].copy()
      assert lg_dec_rep is not None
      np.testing.assert_allclose(lg_dec_rep, lg_dec, rtol=1e-5, atol=1e-5)

      # 5. BF16 Tensor Core prefill path (chunk=64)
      lg_tc = model_tc.forward_tokens([seq], reset=True).numpy()[0].copy()

      def _rel_cos(a: np.ndarray, b: np.ndarray) -> tuple[float, float, float]:
        ma = float(np.max(np.abs(a - b)))
        mr = ma / max(1e-12, float(np.max(np.abs(a))))
        c = float(np.dot(a.astype(np.float64), b.astype(np.float64)) /
                  (np.linalg.norm(a.astype(np.float64)) * np.linalg.norm(b.astype(np.float64)) + 1e-18))
        return ma, mr, c

      ma_inc, mr_inc, cos_inc = _rel_cos(lg_pf, lg_inc)
      ma_dec, mr_dec, cos_dec = _rel_cos(lg_pf, lg_dec)
      ma_tc, mr_tc, cos_tc = _rel_cos(lg_tc, lg_dec)
      print(
        f"\n[test_model_qwen4] 4L parity:"
        f"\n  pf(28) vs pf(18)+10dec: max_abs={ma_inc:.4e} max_rel={mr_inc:.4e} cos={cos_inc:.8f}"
        f"\n  pf(28) vs 28x dec     : max_abs={ma_dec:.4e} max_rel={mr_dec:.4e} cos={cos_dec:.8f}"
        f"\n  tc64   vs 28x dec     : max_abs={ma_tc:.4e} max_rel={mr_tc:.4e} cos={cos_tc:.8f}",
        flush=True,
      )
      # Prefill uses MXFP8/NVFP4 Tensor Core / BM=8 while decode uses FP32 GEMV; expect max_rel < 2e-2 & exact argmax
      self.assertLess(mr_inc, 2.0e-2)
      self.assertLess(mr_dec, 2.0e-2)
      self.assertLess(mr_tc, 2.0e-2)
      self.assertGreater(cos_inc, 0.9999)
      self.assertGreater(cos_dec, 0.9999)
      self.assertGreater(cos_tc, 0.9998)
      self.assertEqual(int(np.argmax(lg_pf)), int(np.argmax(lg_inc)))
      self.assertEqual(int(np.argmax(lg_pf)), int(np.argmax(lg_dec)))
      self.assertEqual(int(np.argmax(lg_tc)), int(np.argmax(lg_dec)))

      self.assertIsNotNone(model._prefill_runner)
      assert model._prefill_runner is not None
      self.assertIsNotNone(model._prefill_runner.gexec)
      self.assertIsNotNone(model._decode_runner)
      assert model._decode_runner is not None
      self.assertEqual(model._ple_split_idx, 1)
      self.assertTrue(model._decode_runner.is_captured)
      self.assertGreater(model._decode_runner.num_graph_nodes_pre, 0)
      self.assertGreater(model._decode_runner.num_graph_nodes_post, 0)
      self.assertGreater(model._decode_runner.num_graph_nodes, 20)
      self.assertEqual(count_resident_pages(ple_bin), 0, "O_DIRECT PLE must leave 0 OS page-cache pages")
    finally:
      model.close()
      model_tc.close()
      ple_bin.unlink(missing_ok=True)


if __name__ == "__main__":
  unittest.main()
