"""Unit & synthetic 4-layer end-to-end parity tests for pure-TinyGrad DFlash2 (block_size=8)."""

from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import struct
import tracemalloc
import unittest

import numpy as np
from tinygrad import Device, Tensor, dtypes

from bf16x_qwen4 import cuda_bf16x_hc_down_inj, pack_bf16_to_bf16x
from cuda_kernels_qwen4 import (
  cuda_bf16_linear,
  cuda_bf16_router_tc,
  cuda_causal_conv1d_silu_verify_tree,
  cuda_dflash2_accept_block,
  cuda_dflash2_accept_tree,
  cuda_dflash2_attn,
  cuda_dflash2_block_qkv,
  cuda_dflash2_conv,
  cuda_dflash2_ctx_kv,
  cuda_dflash2_ctx_kv_batch,
  cuda_dflash2_swiglu,
  cuda_dflash2_top16_select,
  cuda_dflash2_top16_tree_select,
  cuda_gdn_recurrence_commit,
  cuda_gdn_recurrence_verify_ro,
  cuda_gdn_recurrence_verify_ro_fused,
  cuda_gdn_recurrence_verify_ro_fused_tree,
  cuda_moe_group_sort_compact,
  cuda_moe_group_sort_tiles,
  cuda_moe_group_sort_tiles_xbf16,
  cuda_moe_weighted_sum_add,
  cuda_mxfp8_dense_gemm,
  cuda_mxfp8_dense_gemm_smallm_fp32,
  cuda_mxfp8_gate_up_silu,
  cuda_mxfp8_gate_up_silu_smallm_fp32,
  cuda_nvfp4_draft_lm_head,
  cuda_nvfp4_moe_compact_down,
  cuda_nvfp4_moe_compact_gu_silu,
  cuda_nvfp4_moe_down_wsum_t1,
  cuda_nvfp4_moe_gate_up_silu,
  cuda_nvfp4_moe_tiled_bf16tc_down,
  cuda_nvfp4_moe_tiled_bf16tc_gu,
  cuda_nvfp4_smallm_bf16tc_gemm,
  cuda_nvfp4_smallm_gemm,
  cuda_qsa_flash_attn,
  cuda_qsa_flash_attn_tree,
  cuda_qsa_indexer_topk,
  cuda_qsa_indexer_topk_tree,
  cuda_qsa_prep_and_cache_update_fused,
  cuda_qsa_prep_and_cache_update_fused_nvfp4,
  cuda_qsa_prep_and_cache_update_fused_tree,
  cuda_qsa_tree_commit_idx_ring,
  cuda_qsa_tree_commit_kv,
  cuda_qsa_update_idx_blocks,
  cuda_router_topk,
  cuda_router_topk_group_sort_compact,
  cuda_router_topk_group_sort_tiles_xbf16,
  cuda_taps_tree_commit,
  cuda_write_tap_slice_bf16,
)
from dflash2_qwen4 import DFlash2Qwen4Drafter
from model_qwen4 import (
  DecoderLayerWeights,
  GDNWeights,
  MoEWeights,
  NVFP4ExpertStack,
  PLEWeights,
  QSAWeights,
  Qwen4Config,
  Qwen4TinygradModel,
  _filtered_lists_from_topk,
  _leviathan_accept_or_resample,
  _verify_dflash2_tree_step,
)
from ple_nvme import (
  PLE_CACHE_ENTRY_OVERHEAD_BYTES,
  PLEStorage,
  batch_row_ids,
  batch_tree_row_ids,
  batch_tree_row_ids_fast,
  count_resident_pages,
)
from quant_sm121 import dequant_mxfp8, dequant_nvfp4, quantize_mxfp8_np, quantize_nvfp4_cuda, quantize_nvfp4_np
import test_model_qwen4 as tm
import test_mtp_qwen4 as tmtp

SCRATCH = Path(__file__).resolve().parent / ".test_scratch"


def _f32_to_bf16_u16(arr: np.ndarray) -> np.ndarray:
  a = np.ascontiguousarray(arr, dtype=np.float32)
  u = a.view(np.uint32)
  # Round-to-nearest-even to BF16
  rounding = np.uint32(0x7FFF) + ((u >> np.uint32(16)) & np.uint32(1))
  return ((u + rounding) >> np.uint32(16)).astype(np.uint16)


def _bf16_u16_to_f32(u16: np.ndarray) -> np.ndarray:
  return (u16.astype(np.uint32) << np.uint32(16)).view(np.float32)


def _bf16_round_f64(arr: np.ndarray) -> np.ndarray:
  return _bf16_u16_to_f32(_f32_to_bf16_u16(arr)).astype(np.float64)


def _rmsnorm_fp64(x: np.ndarray, w: np.ndarray, eps: float = 1e-6) -> np.ndarray:
  xf = x.astype(np.float64)
  wf = w.astype(np.float64)
  inv = 1.0 / np.sqrt(np.mean(xf * xf, axis=-1, keepdims=True) + eps)
  return (xf * inv) * wf


def _rope_neox_fp64(x: np.ndarray, pos: np.ndarray, theta: float = 10000000.0) -> np.ndarray:
  # x: [..., 128], pos: [..., 1] or broadcastable
  xf = x.astype(np.float64)
  d = np.arange(64, dtype=np.float64)
  inv = np.exp(-2.0 * d * (np.log(theta) / 128.0))
  ang = pos.astype(np.float64)[..., None] * inv
  cs = np.cos(ang)
  sn = np.sin(ang)
  a = xf[..., :64]
  b = xf[..., 64:]
  return np.concatenate([a * cs - b * sn, b * cs + a * sn], axis=-1)


def _conv_fp64(z: np.ndarray, dyn: np.ndarray, base: np.ndarray, which: int,
               res: np.ndarray | None = None, block_size: int = 8, group_size: int = 16) -> np.ndarray:
  M, C = z.shape
  G = C // group_size
  zf = z.astype(np.float64)
  df = dyn.astype(np.float64).reshape(M, 2, 2, G)
  bf = base.astype(np.float64).reshape(2, 2, C)
  out = np.zeros((M, C), dtype=np.float64)
  for r in range(M):
    t = r % block_size
    w0 = bf[which, 0] + np.repeat(df[r, which, 0], group_size)
    y = w0 * zf[r]
    if t > 0:
      w1 = bf[which, 1] + np.repeat(df[r, which, 1], group_size)
      y = y + w1 * zf[r - 1]
    out[r] = y if res is None else (res[r].astype(np.float64) + y)
  return out


def _write_safetensors_bf16(path: Path, tensors: dict[str, np.ndarray]) -> None:
  header: dict[str, dict] = {}
  chunks: list[bytes] = []
  off = 0
  for name, arr in tensors.items():
    u16 = _f32_to_bf16_u16(arr)
    raw = u16.tobytes()
    header[name] = {
      "dtype": "BF16",
      "shape": list(arr.shape),
      "data_offsets": [off, off + len(raw)],
    }
    chunks.append(raw)
    off += len(raw)
  h_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
  pad = (-len(h_bytes)) % 8
  if pad:
    h_bytes += b" " * pad
  with open(path, "wb") as f:
    f.write(struct.pack("<Q", len(h_bytes)))
    f.write(h_bytes)
    for c in chunks:
      f.write(c)


def _make_synth_dflash2_dir(
  out_dir: Path,
  rng: np.random.Generator,
  n_layers: int = 5,
  hidden_size: int = 2048,
  inter_size: int = 6144,
  vocab_size: int = 1024,
  target_layer_ids: list[int] | None = None,
  sliding_window: int = 2048,
  is_causal: bool = True,
) -> dict[str, np.ndarray]:
  out_dir.mkdir(parents=True, exist_ok=True)
  if target_layer_ids is None:
    target_layer_ids = [0, 1, 2]
  n_taps = len(target_layer_ids)
  q_heads, kv_heads, hd = 16, 2, 128
  cfg = {
    "hidden_size": hidden_size,
    "vocab_size": vocab_size,
    "draft_vocab_size": vocab_size,
    "num_hidden_layers": n_layers,
    "intermediate_size": inter_size,
    "num_attention_heads": q_heads,
    "num_key_value_heads": kv_heads,
    "head_dim": hd,
    "sliding_window": sliding_window,
    "is_causal": is_causal,
    "rms_norm_eps": 1e-6,
    "rope_theta": 10000000.0,
    "has_embed_tokens": False,
    "dflash_config": {
      "block_size": 8,
      "target_layer_ids": target_layer_ids,
      "mask_token_id": vocab_size - 2,
      "conv_kernel_size": 2,
      "conv_group_size": 16,
      "selector_rank": 256,
      "selector_top_k": 16,
      "final_logit_softcapping": None,
    },
  }
  (out_dir / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")

  st: dict[str, np.ndarray] = {}
  st["fc.weight"] = (rng.standard_normal((hidden_size, n_taps * hidden_size)) * 0.02).astype(np.float32)
  st["hidden_norm.weight"] = (rng.standard_normal((hidden_size,)) * 0.05 + 1.0).astype(np.float32)
  st["norm.weight"] = (rng.standard_normal((hidden_size,)) * 0.05 + 1.0).astype(np.float32)
  st["candidate_selector.hidden_projection.weight"] = (rng.standard_normal((256, hidden_size)) * 0.03).astype(np.float32)
  st["candidate_selector.predecessor_codebook"] = (rng.standard_normal((vocab_size, 256)) * 0.05).astype(np.float32)
  st["candidate_selector.successor_codebook"] = (rng.standard_normal((vocab_size, 256)) * 0.05).astype(np.float32)

  for li in range(n_layers):
    pfx = f"layers.{li}."
    st[pfx + "input_layernorm.weight"] = (rng.standard_normal((hidden_size,)) * 0.05 + 1.0).astype(np.float32)
    st[pfx + "post_attention_layernorm.weight"] = (rng.standard_normal((hidden_size,)) * 0.05 + 1.0).astype(np.float32)
    st[pfx + "self_attn.q_norm.weight"] = (rng.standard_normal((hd,)) * 0.05 + 1.0).astype(np.float32)
    st[pfx + "self_attn.k_norm.weight"] = (rng.standard_normal((hd,)) * 0.05 + 1.0).astype(np.float32)
    st[pfx + "self_attn.q_proj.weight"] = (rng.standard_normal((q_heads * hd, hidden_size)) * 0.02).astype(np.float32)
    st[pfx + "self_attn.k_proj.weight"] = (rng.standard_normal((kv_heads * hd, hidden_size)) * 0.02).astype(np.float32)
    st[pfx + "self_attn.v_proj.weight"] = (rng.standard_normal((kv_heads * hd, hidden_size)) * 0.02).astype(np.float32)
    st[pfx + "self_attn.o_proj.weight"] = (rng.standard_normal((hidden_size, q_heads * hd)) * 0.02).astype(np.float32)
    st[pfx + "mlp.gate_proj.weight"] = (rng.standard_normal((inter_size, hidden_size)) * 0.02).astype(np.float32)
    st[pfx + "mlp.up_proj.weight"] = (rng.standard_normal((inter_size, hidden_size)) * 0.02).astype(np.float32)
    st[pfx + "mlp.down_proj.weight"] = (rng.standard_normal((hidden_size, inter_size)) * 0.02).astype(np.float32)
    st[pfx + "attention_conv.kernel_projection.weight"] = (rng.standard_normal((512, hidden_size)) * 0.02).astype(np.float32)
    st[pfx + "mlp_conv.kernel_projection.weight"] = (rng.standard_normal((512, hidden_size)) * 0.02).astype(np.float32)
    ab = np.zeros((2, 2, hidden_size), dtype=np.float32)
    ab[:, 0, :] = 1.0 + rng.standard_normal((2, hidden_size)) * 0.05
    ab[:, 1, :] = rng.standard_normal((2, hidden_size)) * 0.05
    mb = np.zeros((2, 2, hidden_size), dtype=np.float32)
    mb[:, 0, :] = 1.0 + rng.standard_normal((2, hidden_size)) * 0.05
    mb[:, 1, :] = rng.standard_normal((2, hidden_size)) * 0.05
    st[pfx + "attention_conv.base_kernel"] = ab
    st[pfx + "mlp_conv.base_kernel"] = mb

  _write_safetensors_bf16(out_dir / "model.safetensors", st)
  # Return BF16-rounded FP64 copies matching exact loaded values
  return {k: _bf16_round_f64(v) for k, v in st.items()}


class TestDFlash2Qwen4(unittest.TestCase):
  def test_01_dflash2_kernels_fp64_parity(self):
    rng = np.random.default_rng(202612051)

    # 1. cuda_dflash2_conv (which=0 no res, which=1 with res)
    z = (rng.standard_normal((16, 2048)) * 0.3).astype(np.float32)
    dyn = (rng.standard_normal((16, 512)) * 0.1).astype(np.float32)
    base = (rng.standard_normal((2, 2, 2048)) * 0.2 + 0.5).astype(np.float32)
    res = (rng.standard_normal((16, 2048)) * 0.3).astype(np.float32)
    got0 = cuda_dflash2_conv(Tensor(z, device="CUDA"), Tensor(dyn, device="CUDA"), Tensor(base, device="CUDA"), which=0).numpy()
    ref0 = _conv_fp64(z, dyn, base, which=0)
    np.testing.assert_allclose(got0, ref0, rtol=1e-5, atol=1e-5)

    got1 = cuda_dflash2_conv(
      Tensor(z, device="CUDA"), Tensor(dyn, device="CUDA"), Tensor(base, device="CUDA"),
      which=1, res=Tensor(res, device="CUDA"),
    ).numpy()
    ref1 = _conv_fp64(z, dyn, base, which=1, res=res)
    np.testing.assert_allclose(got1, ref1, rtol=1e-5, atol=1e-5)

    # 2. cuda_dflash2_swiglu
    gu = (rng.standard_normal((16, 12288)) * 0.4).astype(np.float32)
    got_sw = cuda_dflash2_swiglu(Tensor(gu, device="CUDA")).numpy()
    gf, uf = gu[:, :6144].astype(np.float64), gu[:, 6144:].astype(np.float64)
    ref_sw = (gf / (1.0 + np.exp(-gf))) * uf
    np.testing.assert_allclose(got_sw, ref_sw, rtol=1e-5, atol=1e-5)

    # 3. cuda_dflash2_block_qkv (including large pos=100000)
    qkv = (rng.standard_normal((16, 2560)) * 0.3).astype(np.float32)
    qn = (rng.standard_normal((128,)) * 0.1 + 1.0).astype(np.float32)
    kn = (rng.standard_normal((128,)) * 0.1 + 1.0).astype(np.float32)
    bpos = np.array([0, 1, 2, 3, 4, 5, 6, 7, 100000, 100001, 100002, 100003, 100004, 100005, 100006, 100007], dtype=np.int32)
    qt, kbt, vbt = cuda_dflash2_block_qkv(
      Tensor(qkv, device="CUDA"), Tensor(qn, device="CUDA"), Tensor(kn, device="CUDA"),
      Tensor(bpos, dtype=dtypes.int32, device="CUDA"),
      q_heads=16, kv_heads=2, eps=1e-6, theta=10000000.0,
    )
    Tensor.realize(qt, kbt, vbt)
    q_got = qt.cast(dtypes.float32).numpy()
    kb_got = kbt.cast(dtypes.float32).numpy()
    vb_got = vbt.cast(dtypes.float32).numpy()
    q_ref = _rope_neox_fp64(_rmsnorm_fp64(qkv[:, :2048].reshape(16, 16, 128), qn), bpos[:, None], 10000000.0)
    k_ref = _rope_neox_fp64(_rmsnorm_fp64(qkv[:, 2048:2304].reshape(16, 2, 128), kn), bpos[:, None], 10000000.0)
    v_ref = _bf16_round_f64(qkv[:, 2304:2560].reshape(16, 2, 128))
    np.testing.assert_allclose(q_got, _bf16_round_f64(q_ref), rtol=2e-2, atol=2e-2)
    np.testing.assert_allclose(kb_got, _bf16_round_f64(k_ref), rtol=2e-2, atol=2e-2)
    np.testing.assert_allclose(vb_got, v_ref, rtol=0, atol=0)

    # 4. cuda_dflash2_ctx_kv (ring wrap across win=2048 + partial n_valid)
    win, n_layers = 2048, 5
    ring = Tensor.zeros((2, n_layers, 2, win, 2, 128), dtype=dtypes.bfloat16, device="CUDA").realize()
    kv_in = (rng.standard_normal((16, 512)) * 0.3).astype(np.float32)
    pos0, n_valid, slot_id, layer_idx = 2044, 11, 1, 3
    meta = Tensor(np.array([slot_id, pos0, n_valid, 0], dtype=np.int32), dtype=dtypes.int32, device="CUDA").realize()
    ring_out = cuda_dflash2_ctx_kv(
      Tensor(kv_in, device="CUDA"), Tensor(kn, device="CUDA"), ring, meta, layer_idx,
      kv_heads=2, win=win, n_layers=n_layers, eps=1e-6, theta=10000000.0,
    ).realize()
    ring_np = ring_out.cast(dtypes.float32).numpy()
    for r in range(n_valid):
      p = pos0 + r
      rp = p % win
      kr = _rope_neox_fp64(_rmsnorm_fp64(kv_in[r, :256].reshape(2, 128), kn), np.array([p]), 10000000.0)
      vr = _bf16_round_f64(kv_in[r, 256:].reshape(2, 128))
      np.testing.assert_allclose(ring_np[slot_id, layer_idx, 0, rp], _bf16_round_f64(kr), rtol=2e-2, atol=2e-2)
      np.testing.assert_allclose(ring_np[slot_id, layer_idx, 1, rp], vr, rtol=0, atol=0)
    # Untouched slot right after n_valid must remain 0
    self.assertEqual(float(np.max(np.abs(ring_np[slot_id, layer_idx, :, (pos0 + n_valid) % win]))), 0.0)

    # 5. cuda_dflash2_attn (causal + non-causal, short ctx & wrapped sliding window pos > 2048)
    ring_fill = (rng.standard_normal((1, n_layers, 2, win, 2, 128)) * 0.2).astype(np.float32)
    ring_u16 = _f32_to_bf16_u16(ring_fill)
    ring_f64 = _bf16_u16_to_f32(ring_u16).astype(np.float64)
    ring_t = Tensor(ring_u16, dtype=dtypes.uint16, device="CUDA").bitcast(dtypes.bfloat16).realize()

    q_a = _f32_to_bf16_u16((rng.standard_normal((8, 16, 128)) * 0.25).astype(np.float32))
    kb_a = _f32_to_bf16_u16((rng.standard_normal((8, 2, 128)) * 0.25).astype(np.float32))
    vb_a = _f32_to_bf16_u16((rng.standard_normal((8, 2, 128)) * 0.25).astype(np.float32))
    q_t = Tensor(q_a, dtype=dtypes.uint16, device="CUDA").bitcast(dtypes.bfloat16).realize()
    kb_t = Tensor(kb_a, dtype=dtypes.uint16, device="CUDA").bitcast(dtypes.bfloat16).realize()
    vb_t = Tensor(vb_a, dtype=dtypes.uint16, device="CUDA").bitcast(dtypes.bfloat16).realize()
    q64 = _bf16_u16_to_f32(q_a).astype(np.float64)
    kb64 = _bf16_u16_to_f32(kb_a).astype(np.float64)
    vb64 = _bf16_u16_to_f32(vb_a).astype(np.float64)

    for is_causal in (True, False):
      for start_pos in (12, 2060):
        smeta = Tensor(np.array([[0, start_pos, 0]], dtype=np.int32), dtype=dtypes.int32, device="CUDA").realize()
        got_att = cuda_dflash2_attn(
          q_t, kb_t, vb_t, ring_t, smeta, layer_idx=2,
          q_heads=16, kv_heads=2, win=win, n_layers=n_layers, block_size=8, is_causal=is_causal, ch=12,
        ).numpy().reshape(8, 16, 128)
        ref_att = np.zeros((8, 16, 128), dtype=np.float64)
        for j in range(8):
          p = start_pos + j
          lo = max(0, p - (win - 1))
          n_ctx = max(0, start_pos - lo)
          n_blk = (j + 1) if is_causal else 8
          ks = [ring_f64[0, 2, 0, (lo + n) % win] for n in range(n_ctx)] + [kb64[b] for b in range(n_blk)]
          vs = [ring_f64[0, 2, 1, (lo + n) % win] for n in range(n_ctx)] + [vb64[b] for b in range(n_blk)]
          k_mat = np.stack(ks, axis=0)  # [T, 2, 128]
          v_mat = np.stack(vs, axis=0)
          for h in range(16):
            kh = h // 8
            sc = (k_mat[:, kh, :] @ q64[j, h]) / np.sqrt(128.0)
            sc -= sc.max()
            w = np.exp(sc)
            w /= w.sum()
            ref_att[j, h] = w @ v_mat[:, kh, :]
        max_err = float(np.max(np.abs(got_att - ref_att)))
        self.assertLess(max_err, 2e-3, f"attn mismatch causal={is_causal} start={start_pos}: {max_err}")

    # 5b. Shared-KV BF16 TC DFlash2 Attention across S in (1, 2), block_size in (4, 6, 8), start_pos=-1 & wraparound
    ring2_fill = (rng.standard_normal((2, n_layers, 2, win, 2, 128)) * 0.2).astype(np.float32)
    ring2_u16 = _f32_to_bf16_u16(ring2_fill)
    ring2_f64 = _bf16_u16_to_f32(ring2_u16).astype(np.float64)
    ring2_t = Tensor(ring2_u16, dtype=dtypes.uint16, device="CUDA").bitcast(dtypes.bfloat16).realize()
    for blk_tc in (4, 6, 8):
      q_tc = q_a[:blk_tc]
      kb_tc = kb_a[:blk_tc]
      vb_tc = vb_a[:blk_tc]
      q64_tc = q64[:blk_tc]
      kb64_tc = kb64[:blk_tc]
      vb64_tc = vb64[:blk_tc]
      for is_c in (True, False):
        # S=1: short ctx, boundary wrap (2045 + j crosses win=2048), wrapped window, and inactive start_pos=-1
        for sp_tc in (-1, 12, 2045, 2060):
          qt1 = Tensor(q_tc, dtype=dtypes.uint16, device="CUDA").bitcast(dtypes.bfloat16).realize()
          kbt1 = Tensor(kb_tc, dtype=dtypes.uint16, device="CUDA").bitcast(dtypes.bfloat16).realize()
          vbt1 = Tensor(vb_tc, dtype=dtypes.uint16, device="CUDA").bitcast(dtypes.bfloat16).realize()
          sm1 = Tensor(np.array([[1, sp_tc, 0]], dtype=np.int32), dtype=dtypes.int32, device="CUDA").realize()
          got1 = cuda_dflash2_attn(
            qt1, kbt1, vbt1, ring2_t, sm1, layer_idx=2,
            q_heads=16, kv_heads=2, win=win, n_layers=n_layers, block_size=blk_tc, is_causal=is_c,
          ).numpy().reshape(blk_tc, 16, 128)
          if sp_tc < 0:
            self.assertEqual(float(np.max(np.abs(got1))), 0.0, f"TC blk={blk_tc} inactive row must be exact 0")
            continue
          ref1 = np.zeros((blk_tc, 16, 128), dtype=np.float64)
          for j in range(blk_tc):
            p = sp_tc + j
            lo = max(0, p - (win - 1))
            n_ctx = max(0, sp_tc - lo)
            n_blk = (j + 1) if is_c else blk_tc
            ks = [ring2_f64[1, 2, 0, (lo + n) % win] for n in range(n_ctx)] + [kb64_tc[b] for b in range(n_blk)]
            vs = [ring2_f64[1, 2, 1, (lo + n) % win] for n in range(n_ctx)] + [vb64_tc[b] for b in range(n_blk)]
            k_mat = np.stack(ks, axis=0)
            v_mat = np.stack(vs, axis=0)
            for h in range(16):
              kh = h // 8
              sc = (k_mat[:, kh, :] @ q64_tc[j, h]) / np.sqrt(128.0)
              sc -= sc.max()
              w = np.exp(sc)
              w /= w.sum()
              ref1[j, h] = w @ v_mat[:, kh, :]
          self.assertLess(float(np.max(np.abs(got1 - ref1))), 2e-3, f"TC S=1 blk={blk_tc} causal={is_c} sp={sp_tc}")
          if blk_tc == 4 and is_c and sp_tc == 2045:
            # Causal blk_eff=4 truncation must match first 4 rows of full block_size=8 within BF16 tolerance
            got_b8 = cuda_dflash2_attn(
              q_t, kb_t, vb_t, ring2_t, sm1, layer_idx=2,
              q_heads=16, kv_heads=2, win=win, n_layers=n_layers, block_size=8, is_causal=True,
            ).numpy().reshape(8, 16, 128)[:4]
            self.assertLess(float(np.max(np.abs(got1 - got_b8))), 2e-3)
        # S=2: mixed slot 0 (sp=-1) and slot 1 (sp=2045) in one batch
        q2_u16 = np.concatenate([q_tc, _f32_to_bf16_u16(q64_tc * -0.5 + 0.1)], axis=0)
        kb2_u16 = np.concatenate([kb_tc, _f32_to_bf16_u16(kb64_tc * 0.7 - 0.05)], axis=0)
        vb2_u16 = np.concatenate([vb_tc, _f32_to_bf16_u16(vb64_tc * 0.8 + 0.05)], axis=0)
        qt2 = Tensor(q2_u16, dtype=dtypes.uint16, device="CUDA").bitcast(dtypes.bfloat16).realize()
        kbt2 = Tensor(kb2_u16, dtype=dtypes.uint16, device="CUDA").bitcast(dtypes.bfloat16).realize()
        vbt2 = Tensor(vb2_u16, dtype=dtypes.uint16, device="CUDA").bitcast(dtypes.bfloat16).realize()
        sm2 = Tensor(np.array([[0, -1, 0], [1, 2045, 0]], dtype=np.int32), dtype=dtypes.int32, device="CUDA").realize()
        got2 = cuda_dflash2_attn(
          qt2, kbt2, vbt2, ring2_t, sm2, layer_idx=2,
          q_heads=16, kv_heads=2, win=win, n_layers=n_layers, block_size=blk_tc, is_causal=is_c, ch=12,
        ).numpy().reshape(2, blk_tc, 16, 128)
        self.assertEqual(float(np.max(np.abs(got2[0]))), 0.0)
        q2_s1 = _bf16_u16_to_f32(q2_u16[blk_tc:]).astype(np.float64)
        kb2_s1 = _bf16_u16_to_f32(kb2_u16[blk_tc:]).astype(np.float64)
        vb2_s1 = _bf16_u16_to_f32(vb2_u16[blk_tc:]).astype(np.float64)
        ref2_s1 = np.zeros((blk_tc, 16, 128), dtype=np.float64)
        for j in range(blk_tc):
          p = 2045 + j
          lo = max(0, p - (win - 1))
          n_ctx = max(0, 2045 - lo)
          n_blk = (j + 1) if is_c else blk_tc
          ks = [ring2_f64[1, 2, 0, (lo + n) % win] for n in range(n_ctx)] + [kb2_s1[b] for b in range(n_blk)]
          vs = [ring2_f64[1, 2, 1, (lo + n) % win] for n in range(n_ctx)] + [vb2_s1[b] for b in range(n_blk)]
          k_mat = np.stack(ks, axis=0)
          v_mat = np.stack(vs, axis=0)
          for h in range(16):
            kh = h // 8
            sc = (k_mat[:, kh, :] @ q2_s1[j, h]) / np.sqrt(128.0)
            sc -= sc.max()
            w = np.exp(sc)
            w /= w.sum()
            ref2_s1[j, h] = w @ v_mat[:, kh, :]
        self.assertLess(float(np.max(np.abs(got2[1] - ref2_s1))), 2e-3, f"TC S=2 blk={blk_tc} causal={is_c}")

    # 6. cuda_dflash2_top16_select (cap=0.0 greedy & cap=30.0 sampled)
    vocab = 248320
    logits_np = (rng.standard_normal((7, vocab)) * 1.5).astype(np.float32)
    g_np = (rng.standard_normal((7, 256)) * 0.2).astype(np.float32)
    pred_u16 = _f32_to_bf16_u16((rng.standard_normal((vocab, 256)) * 0.1).astype(np.float32))
    succ_u16 = _f32_to_bf16_u16((rng.standard_normal((vocab, 256)) * 0.1).astype(np.float32))
    pred_f64 = _bf16_u16_to_f32(pred_u16).astype(np.float64)
    succ_f64 = _bf16_u16_to_f32(succ_u16).astype(np.float64)
    pred_t = Tensor(pred_u16, dtype=dtypes.uint16, device="CUDA").bitcast(dtypes.bfloat16).realize()
    succ_t = Tensor(succ_u16, dtype=dtypes.uint16, device="CUDA").bitcast(dtypes.bfloat16).realize()
    anc_t = Tensor(np.array([42], dtype=np.int32), dtype=dtypes.int32, device="CUDA").realize()
    keys_greedy = Tensor(np.array([[0, 0, 0, 10]], dtype=np.int32), dtype=dtypes.int32, device="CUDA").realize()
    w_t, ch_t, ci_t, cp_t = cuda_dflash2_top16_select(
      Tensor(logits_np, device="CUDA"), Tensor(g_np, device="CUDA"), anc_t, pred_t, succ_t, keys_greedy,
      vocab_size=vocab, cap=0.0,
    )
    Tensor.realize(w_t, ch_t, ci_t, cp_t)
    w_got = w_t.numpy()[0]
    ci_got = ci_t.numpy()[0]
    cp_got = cp_t.numpy()[0]
    prev = 42
    ref_walk = [42]
    for d in range(7):
      row = logits_np[d]
      top_idx = np.argpartition(row, -16)[-16:]
      top_idx = top_idx[np.lexsort((top_idx, -row[top_idx]))]
      np.testing.assert_array_equal(ci_got[d], top_idx.astype(np.int32))
      pg = pred_f64[prev] * g_np[d].astype(np.float64)
      sc = row[top_idx].astype(np.float64) + succ_f64[top_idx] @ pg
      best_c = int(np.argmax(sc))
      prev = int(top_idx[best_c])
      ref_walk.append(prev)
      # Greedy draft (inv_t == 0) must report deterministic delta distribution (1 at best_c, 0 elsewhere)
      pr = np.zeros((16,), dtype=np.float64)
      pr[best_c] = 1.0
      np.testing.assert_allclose(cp_got[d], pr, rtol=1e-6, atol=1e-6)
      self.assertAlmostEqual(float(ch_t.numpy()[0, d + 1]), 1.0, places=6)
    np.testing.assert_array_equal(w_got, np.array(ref_walk, dtype=np.int32))

    # Also verify cap=30.0 with temperature sampling produces valid top-16 tokens & normalized probs
    inv_t_bits = int(np.array([1.25], dtype=np.float32).view(np.int32)[0])
    keys_samp = Tensor(np.array([[12345, 67890, inv_t_bits, 10]], dtype=np.int32), dtype=dtypes.int32, device="CUDA").realize()
    ws_t, chs_t, cis_t, cps_t = cuda_dflash2_top16_select(
      Tensor(logits_np, device="CUDA"), Tensor(g_np, device="CUDA"), anc_t, pred_t, succ_t, keys_samp,
      vocab_size=vocab, cap=30.0,
    )
    Tensor.realize(ws_t, chs_t, cis_t, cps_t)
    ws = ws_t.numpy()[0]
    cis = cis_t.numpy()[0]
    cps = cps_t.numpy()[0]
    self.assertEqual(int(ws[0]), 42)
    for d in range(7):
      self.assertIn(int(ws[d + 1]), set(int(x) for x in cis[d]))
      self.assertAlmostEqual(float(np.sum(cps[d])), 1.0, places=4)

    # Verify keys_stride=7 draft-side top_p=0.80 nucleus alignment matches exact renormalized reference
    top_p_bits = int(np.array([0.80], dtype=np.float32).view(np.int32)[0])
    min_p_bits = int(np.array([0.0], dtype=np.float32).view(np.int32)[0])
    keys_filt = Tensor(np.array([[12345, 67890, inv_t_bits, 10, top_p_bits, min_p_bits, 0]], dtype=np.int32), dtype=dtypes.int32, device="CUDA").realize()
    wf_t, chf_t, cif_t, cpf_t = cuda_dflash2_top16_select(
      Tensor(logits_np, device="CUDA").realize(), Tensor(g_np, device="CUDA").realize(), anc_t, pred_t, succ_t, keys_filt,
      vocab_size=vocab, cap=30.0,
    )
    Tensor.realize(wf_t, chf_t, cif_t, cpf_t)
    wf_np = wf_t.numpy()[0]
    chf_np = chf_t.numpy()[0]
    cif_np = cif_t.numpy()[0]
    cpf_np = cpf_t.numpy()[0]
    prev_f = 42
    for d in range(7):
      top_idx = cif_np[d]
      pg = pred_f64[prev_f] * g_np[d].astype(np.float64)
      sc_d = logits_np[d, top_idx].astype(np.float64) + succ_f64[top_idx] @ pg
      scaled_d = 30.0 * np.tanh(sc_d / 30.0) * 1.25
      scaled_d -= np.max(scaled_d)
      pr_d = np.exp(scaled_d)
      pr_d /= np.sum(pr_d)
      ord_d = np.lexsort((top_idx, -scaled_d))
      cs_d = np.cumsum(pr_d[ord_d])
      cut_d = int(np.searchsorted(cs_d, 0.80)) + 1
      keep_d = ord_d[: max(1, min(cut_d, 16))]
      ref_q = np.zeros((16,), dtype=np.float64)
      ref_q[keep_d] = pr_d[keep_d]
      ref_q /= np.sum(ref_q)
      np.testing.assert_allclose(cpf_np[d], ref_q, rtol=1e-4, atol=1e-4)
      pos_w = np.flatnonzero(top_idx == int(wf_np[d + 1]))
      self.assertEqual(pos_w.size, 1)
      self.assertGreater(float(cpf_np[d, pos_w[0]]), 0.0)
      self.assertAlmostEqual(float(chf_np[d + 1]), float(cpf_np[d, pos_w[0]]), places=5)
      prev_f = int(wf_np[d + 1])

    # 7. cuda_write_tap_slice_bf16 (with and without pos_buf)
    taps = Tensor.zeros((1, 8, 5, 2048), dtype=dtypes.bfloat16, device="CUDA").realize()
    src_tap = (rng.standard_normal((1, 8, 2048)) * 0.5).astype(np.float32)
    pb_tap = Tensor(np.array([0, 5, 0, 0], dtype=np.int32), dtype=dtypes.int32, device="CUDA").realize()
    taps = cuda_write_tap_slice_bf16(taps, Tensor(src_tap, device="CUDA"), tap_idx=2, pos_buf=pb_tap).realize()
    taps_np = taps.cast(dtypes.float32).numpy()
    np.testing.assert_allclose(taps_np[0, :5, 2, :], _bf16_round_f64(src_tap[0, :5, :]), rtol=0, atol=0)
    self.assertEqual(float(np.max(np.abs(taps_np[0, 5:, 2, :]))), 0.0)
    self.assertEqual(float(np.max(np.abs(taps_np[0, :, 0, :]))), 0.0)

  def test_02_drafter_5layer_e2e_parity(self):
    rng = np.random.default_rng(202612052)
    df_dir = SCRATCH / "synth_df2_5l"
    if df_dir.exists():
      shutil.rmtree(df_dir)

    vocab_size = 1024
    hidden_size = 2048
    n_layers = 5
    target_layer_ids = [0, 1, 2]
    n_taps = len(target_layer_ids)

    class _MockCfg:
      def __init__(self):
        self.hidden_size = hidden_size
        self.vocab_size = vocab_size

    class _MockTarget:
      def __init__(self, emb_u16: np.ndarray, lm_w_f32: np.ndarray):
        self.device = "CUDA"
        self.batch_size = 1
        self.cfg = _MockCfg()
        self.embed_tokens_gpu = Tensor(emb_u16, dtype=dtypes.uint16, device="CUDA").realize()
        self._lm_w = Tensor(lm_w_f32, dtype=dtypes.float32, device="CUDA").realize()

      def _draft_lm_head(self, x: Tensor) -> Tensor:
        return (x @ self._lm_w.T).realize()

    try:
      w64 = _make_synth_dflash2_dir(
        df_dir, rng, n_layers=n_layers, hidden_size=hidden_size, inter_size=6144,
        vocab_size=vocab_size, target_layer_ids=target_layer_ids, sliding_window=2048, is_causal=True,
      )
      emb_u16 = _f32_to_bf16_u16((rng.standard_normal((vocab_size, hidden_size)) * 0.1).astype(np.float32))
      emb_f64 = _bf16_u16_to_f32(emb_u16).astype(np.float64)
      lm_w = (rng.standard_normal((vocab_size, hidden_size)) * 0.04).astype(np.float32)
      lm_w64 = lm_w.astype(np.float64)
      target = _MockTarget(emb_u16, lm_w)

      # Reference FP64 DFlash2 state
      taps_pf_u16 = _f32_to_bf16_u16((rng.standard_normal((1, 16, n_taps, hidden_size)) * 0.2).astype(np.float32))
      taps_pf_f64 = _bf16_u16_to_f32(taps_pf_u16).astype(np.float64)[0]  # [16, 3, 2048]
      taps_pf_t = Tensor(taps_pf_u16, dtype=dtypes.uint16, device="CUDA").bitcast(dtypes.bfloat16).realize()

      # 4 block ingests (5 tokens each) to trigger CUDA Graph capture on call #3 and replay on call #4
      blk_taps_list = []
      for _ in range(4):
        bu16 = _f32_to_bf16_u16((rng.standard_normal((1, 8, n_taps, hidden_size)) * 0.2).astype(np.float32))
        blk_taps_list.append((
          Tensor(bu16, dtype=dtypes.uint16, device="CUDA").bitcast(dtypes.bfloat16).realize(),
          _bf16_u16_to_f32(bu16).astype(np.float64)[0],
        ))

      def _ref_forward(all_taps: np.ndarray, anchor_tok: int, anchor_pos: int) -> np.ndarray:
        ctx_in = all_taps.reshape(anchor_pos, n_taps * hidden_size)
        ctx = _rmsnorm_fp64(ctx_in @ w64["fc.weight"].T, w64["hidden_norm.weight"])
        pos_ctx = np.arange(anchor_pos, dtype=np.int64)
        ids = np.array([anchor_tok] + [vocab_size - 2] * 7, dtype=np.int64)
        bpos = np.arange(anchor_pos, anchor_pos + 8, dtype=np.int64)
        x = emb_f64[ids]
        for li in range(n_layers):
          pfx = f"layers.{li}."
          k_ctx = _bf16_round_f64(_rope_neox_fp64(
            _rmsnorm_fp64((ctx @ w64[pfx + "self_attn.k_proj.weight"].T).reshape(anchor_pos, 2, 128), w64[pfx + "self_attn.k_norm.weight"]),
            pos_ctx[:, None], 10000000.0,
          ))
          v_ctx = _bf16_round_f64((ctx @ w64[pfx + "self_attn.v_proj.weight"].T).reshape(anchor_pos, 2, 128))

          y = _rmsnorm_fp64(x, w64[pfx + "input_layernorm.weight"])
          dyn = y @ w64[pfx + "attention_conv.kernel_projection.weight"].T
          y2 = _conv_fp64(y, dyn, w64[pfx + "attention_conv.base_kernel"], which=0)
          q = _bf16_round_f64(_rope_neox_fp64(
            _rmsnorm_fp64((y2 @ w64[pfx + "self_attn.q_proj.weight"].T).reshape(8, 16, 128), w64[pfx + "self_attn.q_norm.weight"]),
            bpos[:, None], 10000000.0,
          ))
          kb = _bf16_round_f64(_rope_neox_fp64(
            _rmsnorm_fp64((y2 @ w64[pfx + "self_attn.k_proj.weight"].T).reshape(8, 2, 128), w64[pfx + "self_attn.k_norm.weight"]),
            bpos[:, None], 10000000.0,
          ))
          vb = _bf16_round_f64((y2 @ w64[pfx + "self_attn.v_proj.weight"].T).reshape(8, 2, 128))
          k_all = np.concatenate([k_ctx, kb], axis=0)
          v_all = np.concatenate([v_ctx, vb], axis=0)
          att = np.zeros((8, 16, 128), dtype=np.float64)
          for j in range(8):
            T_j = anchor_pos + j + 1
            for h in range(16):
              kh = h // 8
              sc = (k_all[:T_j, kh, :] @ q[j, h]) / np.sqrt(128.0)
              sc -= sc.max()
              pw = np.exp(sc)
              pw /= pw.sum()
              att[j, h] = pw @ v_all[:T_j, kh, :]
          a = att.reshape(8, 2048) @ w64[pfx + "self_attn.o_proj.weight"].T
          x = _conv_fp64(a, dyn, w64[pfx + "attention_conv.base_kernel"], which=1, res=x)

          y = _rmsnorm_fp64(x, w64[pfx + "post_attention_layernorm.weight"])
          dyn_m = y @ w64[pfx + "mlp_conv.kernel_projection.weight"].T
          y2_m = _conv_fp64(y, dyn_m, w64[pfx + "mlp_conv.base_kernel"], which=0)
          g_m = y2_m @ w64[pfx + "mlp.gate_proj.weight"].T
          u_m = y2_m @ w64[pfx + "mlp.up_proj.weight"].T
          act = (g_m / (1.0 + np.exp(-g_m))) * u_m
          am = act @ w64[pfx + "mlp.down_proj.weight"].T
          x = _conv_fp64(am, dyn_m, w64[pfx + "mlp_conv.base_kernel"], which=1, res=x)

        y_fin = _rmsnorm_fp64(x, w64["norm.weight"])[1:]
        lg = y_fin @ lm_w64.T
        g = y_fin @ w64["candidate_selector.hidden_projection.weight"].T
        pred_cb = w64["candidate_selector.predecessor_codebook"]
        succ_cb = w64["candidate_selector.successor_codebook"]
        prev = anchor_tok
        walk = [prev]
        for d in range(7):
          row = lg[d]
          ti = np.argpartition(row, -16)[-16:]
          ti = ti[np.lexsort((ti, -row[ti]))]
          sc = row[ti] + succ_cb[ti] @ (pred_cb[prev] * g[d])
          prev = int(ti[int(np.argmax(sc))])
          walk.append(prev)
        return np.array(walk, dtype=np.int32)

      # BF16 drafter must match FP64 reference walk exactly across prefill + 4 block ingests + 4 drafts (capture + replay)
      df_bf16 = DFlash2Qwen4Drafter(target, df_dir, weight_fmt="bf16")
      try:
        df_bf16.ingest_taps(0, taps_pf_t, 0, 12, src_batch_idx=0)
        all_taps = taps_pf_f64[:12]
        cur_pos = 12
        for bi, (bt_t, bt_f64) in enumerate(blk_taps_list):
          anc_tok = 17 + bi * 13
          got_w = df_bf16.draft_blocks([0], [anc_tok], [cur_pos], [0.0], [0])[0]
          ref_w = _ref_forward(all_taps, anc_tok, cur_pos)
          np.testing.assert_array_equal(got_w, ref_w)
          df_bf16.ingest_taps(0, bt_t, cur_pos, 5, src_batch_idx=0)
          all_taps = np.concatenate([all_taps, bt_f64[:5]], axis=0)
          cur_pos += 5
        self.assertTrue(df_bf16._ingest_blk_graph.is_captured)
        self.assertTrue(df_bf16._draft_states[1][0].is_captured)

        # Verify async ingest_taps(..., sync=False) for n_valid > block_size across 5 consecutive calls
        df_bf16.reset_slot(0)
        df_bf16.ingest_taps(0, taps_pf_t, 0, 12, src_batch_idx=0, sync=True)
        df_bf16.ingest_taps(0, taps_pf_t, 12, 12, src_batch_idx=0, sync=True)
        df_bf16.ingest_taps(0, taps_pf_t, 24, 12, src_batch_idx=0, sync=True)
        df_bf16.ingest_taps(0, taps_pf_t, 36, 12, src_batch_idx=0, sync=True)
        df_bf16.ingest_taps(0, taps_pf_t, 48, 10, src_batch_idx=0, sync=True)
        ring_sync = df_bf16.ring_bf16.numpy()[0].copy()

        df_bf16.reset_slot(0)
        df_bf16.ingest_taps(0, taps_pf_t, 0, 12, src_batch_idx=0, sync=False)
        df_bf16.ingest_taps(0, taps_pf_t, 12, 12, src_batch_idx=0, sync=False)
        df_bf16.ingest_taps(0, taps_pf_t, 24, 12, src_batch_idx=0, sync=False)
        df_bf16.ingest_taps(0, taps_pf_t, 36, 12, src_batch_idx=0, sync=False)
        df_bf16.ingest_taps(0, taps_pf_t, 48, 10, src_batch_idx=0, sync=False)
        Device["CUDA"].synchronize()
        ring_async = df_bf16.ring_bf16.numpy()[0].copy()
        np.testing.assert_array_equal(ring_async, ring_sync, err_msg="sync=False ingest_taps must match sync=True bit-for-bit")
      finally:
        df_bf16.close()

      # MXFP8 drafter must also capture graphs cleanly and run without NaN / invalid IDs
      df_fp8 = DFlash2Qwen4Drafter(target, df_dir, weight_fmt="mxfp8")
      try:
        df_fp8.ingest_taps(0, taps_pf_t, 0, 12, src_batch_idx=0)
        cur_pos = 12
        for bi, (bt_t, _bt_f64) in enumerate(blk_taps_list):
          anc_tok = 17 + bi * 13
          got_w = df_fp8.draft_blocks([0], [anc_tok], [cur_pos], [0.0], [0])[0]
          self.assertEqual(int(got_w[0]), anc_tok)
          self.assertTrue(all(0 <= int(x) < vocab_size for x in got_w))
          df_fp8.ingest_taps(0, bt_t, cur_pos, 5, src_batch_idx=0)
          cur_pos += 5
        self.assertTrue(df_fp8._ingest_blk_graph.is_captured)
        self.assertTrue(df_fp8._draft_states[1][0].is_captured)
      finally:
        df_fp8.close()
    finally:
      shutil.rmtree(df_dir, ignore_errors=True)

  def test_03_4layer_synthetic_target_dflash2_lossless_parity(self):
    rng = np.random.default_rng(202612053)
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
    ple_bin = SCRATCH / "df2_4l_ple_mxfp8.bin"
    df_dir = SCRATCH / "synth_df2_4l"
    df_win16_dir = SCRATCH / "synth_df2_4l_w16"
    for d in (df_dir, df_win16_dir):
      if d.exists():
        shutil.rmtree(d)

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
    ple_st_df = PLEStorage.from_flat_file(ple_bin, total_rows=total_rows, fmt="mxfp8", max_cache_bytes=65536, use_o_direct=True)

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

    _make_synth_dflash2_dir(
      df_dir, rng, n_layers=2, hidden_size=2048, inter_size=6144,
      vocab_size=cfg.vocab_size, target_layer_ids=[0, 1, 2], sliding_window=2048, is_causal=True,
    )
    _make_synth_dflash2_dir(
      df_win16_dir, rng, n_layers=2, hidden_size=2048, inter_size=6144,
      vocab_size=cfg.vocab_size, target_layer_ids=[0, 1, 2], sliding_window=16, is_causal=True,
    )

    m_b1 = Qwen4TinygradModel(
      cfg=cfg, embed_tokens_bf16=embed_u16, layers=layers, final_hc=final_hc,
      lm_head_bf16x=lm_bf16x, lm_head_bf16_fallback=None,
      ple_storage=ple_st_b1, ple_meta=ple_meta, device="CUDA",
      use_cuda_graph=True, prefill_chunk_size=8,
    )
    m_df = Qwen4TinygradModel(
      cfg=cfg, embed_tokens_bf16=embed_u16, layers=layers, final_hc=final_hc,
      lm_head_bf16x=lm_bf16x, lm_head_bf16_fallback=None,
      ple_storage=ple_st_df, ple_meta=ple_meta, device="CUDA",
      use_cuda_graph=True, prefill_chunk_size=8,
      lm_head_draft_nvfp4=draft_lm_nvfp4, verify_moe_grouped=True, dflash2_t_v=8,
    )
    try:
      m_df.attach_dflash2(df_dir, weight_fmt="mxfp8")

      # 1. Prompt 1 (length 10 -> crosses prefill_chunk=8 and indexer_compress_ratio=4)
      prompt1 = [11, 27, 45, 88, 123, 210, 305, 412, 501, 619]
      res_b1 = m_b1.generate_greedy(prompt1, max_new_tokens=32, stop_ids={cfg.eos_token_id})
      res_df = m_df.generate_dflash2(prompt1, max_new_tokens=32, stop_ids={cfg.eos_token_id}, adaptive_tv=False)
      print(
        f"\n[test_dflash2_qwen4] 4L DFlash2(B=8) vs B=1: match={res_df['tokens'] == res_b1['tokens']} "
        f"steps={res_df['decode_steps']} avg_acc={res_df['avg_accepted']:.2f} "
        f"graphs=(d:{res_df['graph_nodes_draft']}, ig:{res_df['graph_nodes_ingest']}, "
        f"gc:{res_df['graph_nodes_commit']}, vp:{res_df['graph_nodes_vpre']}, vo:{res_df['graph_nodes_vpost']})",
        flush=True,
      )
      self.assertEqual(res_df["tokens"], res_b1["tokens"], "DFlash2 greedy tokens must match B=1 exactly")
      self.assertGreater(res_df["graph_nodes_draft"], 10)
      self.assertGreater(res_df["graph_nodes_ingest"], 5)
      self.assertEqual(len(m_df._gdn_pending), 0)
      self.assertGreater(res_df["graph_nodes_vpre"], 10)
      self.assertGreater(res_df["graph_nodes_vpost"], 20)

      # 1b. Adaptive T_v (8 -> 4 -> 8) parity check
      res_adapt = m_df.generate_dflash2(prompt1, max_new_tokens=32, stop_ids={cfg.eos_token_id}, adaptive_tv=True)
      self.assertEqual(res_adapt["tokens"], res_b1["tokens"], "Adaptive T_v DFlash2 must match B=1 exactly")
      self.assertGreater(res_adapt["tv8_steps"], 0)
      self.assertGreater(res_adapt["tv4_steps"], 0)
      self.assertIn((1, 3), m_df.dflash2._draft_states_short, "CLI adaptive T_v=4 must use short-draft state")

      # 1c. Bit-exact 0-ULP logit equality on verify step 0 (j=0) for both T_v=8 and T_v=4 vs B=1
      lg_pf_b1 = m_b1.prefill_slot(0, prompt1, reset_slot=True).numpy()[0].copy()
      tok0 = int(np.argmax(lg_pf_b1))
      _, lg_step1_b1 = m_b1.decode_slot_step(0, tok0, return_logits=True)
      lg_step1_b1 = lg_step1_b1.reshape(-1).copy()
      for tv_chk in (8, 4):
        m_df.prefill_slot(0, prompt1, reset_slot=True, sync_dflash2=True)
        anc_chk = int(m_df.seq_positions[0])
        walks_chk = m_df.dflash2.draft_blocks([0], [tok0], [anc_chk], [0.0], [0])
        cand_chk = np.ascontiguousarray(walks_chk[:, :tv_chk], dtype=np.int32)
        vr_chk, vp_chk, vo_chk = m_df._ensure_dflash2_verify_runner(1, t_v=tv_chk)
        vr_chk.step(
          vp_chk, vo_chk, [0], cand_chk, [anc_chk], [0],
          lambda hc: m_df._lookup_ple_raw([[int(t) for t in hc[0]]], slot_ids=[0]),
        )
        self.assertIsNone(vr_chk._h_vlogits, "Pinned host logits buffer must stay unallocated until read_vlogits()")
        lg_df_j0 = vr_chk.read_vlogits()[0, 0].copy()
        self.assertIsNotNone(vr_chk._h_vlogits)
        np.testing.assert_array_equal(lg_df_j0, lg_step1_b1, err_msg=f"4L DFlash2 T_v={tv_chk} j=0 logits must be 0-ULP bit-exact vs B=1")

      # 1d. Pre-capture checkpoint size estimate exactness & oversized skip without DMA/allocation
      m_df.prefill_slot(0, prompt1, reset_slot=True, sync_dflash2=True)
      est_bytes = m_df.estimate_slot_checkpoint_bytes(0)
      self.assertGreater(est_bytes, 0)
      orig_ensure_pin = m_df._ensure_ckpt_pinned_buf
      def _fail_if_called(*_a, **_kw):
        raise AssertionError("_ensure_ckpt_pinned_buf must not be called when estimate > max_bytes")
      m_df._ensure_ckpt_pinned_buf = _fail_if_called
      try:
        self.assertIsNone(m_df.capture_slot_checkpoint(0, max_bytes=est_bytes - 1))
      finally:
        m_df._ensure_ckpt_pinned_buf = orig_ensure_pin
      ckpt_exact = m_df.capture_slot_checkpoint(0, max_bytes=est_bytes)
      self.assertIsNotNone(ckpt_exact)
      assert ckpt_exact is not None
      self.assertEqual(ckpt_exact.nbytes, est_bytes)

      # 2. Prompt 2 after reset (tests clean reset & graph reuse)
      prompt2 = [77, 99, 145, 256, 333, 444, 555]
      res_b1_2 = m_b1.generate_greedy(prompt2, max_new_tokens=20, stop_ids={cfg.eos_token_id})
      res_df_2 = m_df.generate_dflash2(prompt2, max_new_tokens=20, stop_ids={cfg.eos_token_id}, adaptive_tv=True)
      self.assertEqual(res_df_2["tokens"], res_b1_2["tokens"], "DFlash2 after reset must match B=1 exactly")

      # 3. Forced partial-accept + full-accept + zero-accept + adaptive 8->4->8 transitions
      gold_all = m_b1.generate_greedy(prompt1, max_new_tokens=32, stop_ids=set())["tokens"]
      orig_draft = m_df.dflash2.draft_blocks
      forced_accs = [0, 0, 0, 3, 7, 5]
      step_idx = [0]

      def _forced_draft(slot_ids, pending_toks, anchors, temps, seeds):
        w = orig_draft(slot_ids, pending_toks, anchors, temps, seeds)
        si = step_idx[0]
        step_idx[0] += 1
        pos_rel = anchors[0] - len(prompt1)
        if si < len(forced_accs):
          k_want = forced_accs[si]
          for j in range(1, 8):
            g_idx = pos_rel + j
            if g_idx < len(gold_all):
              if j <= k_want:
                w[0, j] = gold_all[g_idx]
              else:
                w[0, j] = (gold_all[g_idx] + 7) % (cfg.vocab_size - 4)
        return w

      m_df.dflash2.draft_blocks = _forced_draft
      try:
        res_forced = m_df.generate_dflash2(prompt1, max_new_tokens=24, stop_ids=set(), adaptive_tv=True)
      finally:
        m_df.dflash2.draft_blocks = orig_draft
      self.assertEqual(res_forced["tokens"], gold_all[:24], "Forced 8->4->8 adaptive rollback must match B=1")
      self.assertGreater(res_forced["tv4_steps"], 0)
      self.assertGreater(res_forced["tv8_steps"], 2)
      # Verify fallback to B=1 decode_token_greedy after DFlash2 calls sync_state_slot_to_base cleanly
      # Note: generate_dflash2 leaves pending_tok = emitted[-1] not yet fed into target;
      # continuing from res_forced['tokens'][-1] when seq_pos == len(prompt1) + len(tokens) - 1 must match gold_all!
      b1_cont_cur = res_forced["tokens"][-1]
      # Advance B=1 to exact same position (len(prompt1) + seq_pos_after)
      n_fed = m_df.seq_positions[0] - len(prompt1)
      self.assertEqual(b1_cont_cur, gold_all[n_fed])
      next_from_df = m_df.decode_token_greedy(b1_cont_cur)
      self.assertEqual(next_from_df, gold_all[n_fed + 1], "sync_state_slot_to_base after DFlash2 must match B=1")

      # 3b. Multi-Way Batched DFlash2 (B=2, B=4, B=3 padded to 4, plus dummy-row draft_blocks bit-exact parity)
      m_df.reset(batch_size=4)
      prompts_4 = [
        [11, 27, 45, 88, 123, 210, 305, 412, 501, 619],
        [77, 99, 145, 256, 333, 444, 555],
        [15, 31, 63, 127, 255, 511, 102, 204],
        [9, 18, 27, 36, 45, 54, 63, 72, 81],
      ]
      b1_refs_4 = [m_b1.generate_greedy(pr, max_new_tokens=16, stop_ids=set())["tokens"] for pr in prompts_4]
      pends_4 = []
      for s_i, pr in enumerate(prompts_4):
        lg_s = m_df.prefill_slot(s_i, pr, reset_slot=True, sync_dflash2=True).numpy()[0]
        pends_4.append(int(np.argmax(lg_s)))
      # Verify draft_blocks S=4 with 1 dummy row (anc=-1) matches unpadded S=4 bit-identically on active slots [0, 2, 3]
      w_s4_full = m_df.dflash2.draft_blocks(
        [0, 2, 3, 1],
        [pends_4[0], pends_4[2], pends_4[3], pends_4[1]],
        [int(m_df.seq_positions[0]), int(m_df.seq_positions[2]), int(m_df.seq_positions[3]), int(m_df.seq_positions[1])],
        [0.0, 0.0, 0.0, 0.0],
        [0, 0, 0, 0],
      )
      w_s4_pad = m_df.dflash2.draft_blocks(
        [0, 2, 3, 0],
        [pends_4[0], pends_4[2], pends_4[3], 0],
        [int(m_df.seq_positions[0]), int(m_df.seq_positions[2]), int(m_df.seq_positions[3]), -1],
        [0.0, 0.0, 0.0, 0.0],
        [0, 0, 0, 0],
      )
      for r_i in range(3):
        np.testing.assert_array_equal(w_s4_pad[r_i], w_s4_full[r_i], err_msg=f"draft_blocks S=4 padded row {r_i} diverged from unpadded S=4")
      np.testing.assert_array_equal(w_s4_pad[3], np.zeros(8, dtype=np.int32))

      # B=2, T_v=4 (M=8, 0-ULP FP32 exact) across 4 steps -> exact token match vs B=1
      em_b2 = {0: [pends_4[0]], 1: [pends_4[1]]}
      cur_b2 = [pends_4[0], pends_4[1]]
      for _ in range(4):
        em_map, _, _ = m_df.dflash2_decode_batch_step([0, 1], cur_b2, cur_tv=4, sync_commit=True)
        for idx_s, s_i in enumerate((0, 1)):
          em_b2[s_i].extend(em_map[s_i])
          cur_b2[idx_s] = em_map[s_i][-1]
      for s_i in (0, 1):
        self.assertEqual(em_b2[s_i], b1_refs_4[s_i][:len(em_b2[s_i])], f"B=2 T_v=4 Batched DFlash2 slot {s_i} must match B=1")
      self.assertTrue(m_df._dflash2_verify_runners[(2, 4)][0].is_captured)

      # B=4, T_v=4 (M=16) across 4 steps + B=3 padded to 4 on non-contiguous slots [0, 2, 3]
      pends_b4 = []
      for s_i, pr in enumerate(prompts_4):
        lg_s = m_df.prefill_slot(s_i, pr, reset_slot=True, sync_dflash2=True).numpy()[0]
        pends_b4.append(int(np.argmax(lg_s)))
      # Verify max_tv=4 M_draft slicing matches full max_tv=8 bit-identically on positions 0..3 (both greedy & sampled)
      hook_hits = [0]
      pos_p4 = [int(m_df.seq_positions[s_i]) for s_i in range(4)]
      w_full_s, ch_full_s, ci_full_s, cp_full_s = m_df.dflash2.draft_blocks(
        [0, 1, 2, 3], pends_b4, pos_p4, [0.6, 0.0, 0.7, 0.0], [311, 0, 322, 0], return_proposal=True, max_tv=8,
      )
      w_sh_s, ch_sh_s, ci_sh_s, cp_sh_s = m_df.dflash2.draft_blocks(
        [0, 1, 2, 3], pends_b4, pos_p4, [0.6, 0.0, 0.7, 0.0], [311, 0, 322, 0],
        return_proposal=True, max_tv=4, on_gpu_launched=lambda: hook_hits.__setitem__(0, hook_hits[0] + 1),
      )
      self.assertEqual(hook_hits[0], 1, "on_gpu_launched hook must run once per draft_blocks call")
      self.assertEqual(w_sh_s.shape, (4, 4))
      self.assertEqual(ci_sh_s.shape, (4, 3, 16))
      # Verify S=1 max_tv=4 (M_draft=3) vs max_tv=8 (M_draft=7) matches walks/cids exactly and probabilities within FP32 reduction tol
      # (On synthetic 4L without NVFP4 draft LM head, M=3 uses bf16_gemv while M=7 uses bf16_gemm_bm8 -> ~5e-5 reduction order diff.)
      w_f1, ch_f1, ci_f1, cp_f1 = m_df.dflash2.draft_blocks(
        [0], [pends_b4[0]], [pos_p4[0]], [0.6], [411], return_proposal=True, max_tv=8,
      )
      w_s1, ch_s1, ci_s1, cp_s1 = m_df.dflash2.draft_blocks(
        [0], [pends_b4[0]], [pos_p4[0]], [0.6], [411], return_proposal=True, max_tv=4,
      )
      np.testing.assert_array_equal(w_s1, w_f1[:, :4], err_msg="S=1 max_tv=4 walks mismatch vs max_tv=8")
      np.testing.assert_allclose(ch_s1, ch_f1[:, :4], rtol=2e-3, atol=2e-4)
      np.testing.assert_array_equal(ci_s1, ci_f1[:, :3, :], err_msg="S=1 max_tv=4 cids mismatch vs max_tv=8")
      np.testing.assert_allclose(cp_s1, cp_f1[:, :3, :], rtol=2e-3, atol=2e-4)
      # Verify S=2 max_tv=4 batch-isolation & causal-truncation parity vs two independent S=1 max_tv=4 calls
      w_s1_b, ch_s1_b, ci_s1_b, cp_s1_b = m_df.dflash2.draft_blocks(
        [1], [pends_b4[1]], [pos_p4[1]], [0.0], [0], return_proposal=True, max_tv=4,
      )
      w_s2, ch_s2, ci_s2, cp_s2 = m_df.dflash2.draft_blocks(
        [0, 1], pends_b4[:2], pos_p4[:2], [0.6, 0.0], [411, 0], return_proposal=True, max_tv=4,
      )
      np.testing.assert_array_equal(w_s2[0], w_s1[0], err_msg="S=2 max_tv=4 row 0 walks mismatch vs S=1")
      np.testing.assert_array_equal(w_s2[1], w_s1_b[0], err_msg="S=2 max_tv=4 row 1 walks mismatch vs S=1")
      np.testing.assert_array_equal(ci_s2[0], ci_s1[0], err_msg="S=2 max_tv=4 row 0 cids mismatch vs S=1")
      np.testing.assert_array_equal(ci_s2[1], ci_s1_b[0], err_msg="S=2 max_tv=4 row 1 cids mismatch vs S=1")
      np.testing.assert_allclose(ch_s2[0], ch_s1[0], rtol=1e-2, atol=1e-3)
      np.testing.assert_allclose(ch_s2[1], ch_s1_b[0], rtol=1e-2, atol=1e-3)
      np.testing.assert_allclose(cp_s2[0], cp_s1[0], rtol=1e-2, atol=1e-3)
      np.testing.assert_allclose(cp_s2[1], cp_s1_b[0], rtol=1e-2, atol=1e-3)
      # Verify S=2 max_tv=8 shapes, probability normalization, and strong top-16 candidate overlap vs S=2 max_tv=4
      w_f2, ch_f2, ci_f2, cp_f2 = m_df.dflash2.draft_blocks(
        [0, 1], pends_b4[:2], pos_p4[:2], [0.6, 0.0], [411, 0], return_proposal=True, max_tv=8,
      )
      self.assertEqual(w_f2.shape, (2, 8))
      self.assertEqual(ci_f2.shape, (2, 7, 16))
      np.testing.assert_array_equal(w_s2[:, 0], w_f2[:, 0])
      self.assertTrue(np.allclose(cp_f2.sum(axis=-1), 1.0, atol=1e-4))
      self.assertTrue(np.all(np.isfinite(ch_f2)))
      for r_i in range(2):
        for k_i in range(3):
          ov = len(set(ci_s2[r_i, k_i].tolist()) & set(ci_f2[r_i, k_i].tolist()))
          self.assertGreaterEqual(ov, 12, f"S=2 max_tv=4 vs 8 top-16 overlap too low at row={r_i} k={k_i}: {ov}")

      cur_b4 = list(pends_b4)
      for _ in range(4):
        em_map, _, _ = m_df.dflash2_decode_batch_step([0, 1, 2, 3], cur_b4, cur_tv=4, sync_commit=True)
        cur_b4 = [em_map[s_i][-1] for s_i in range(4)]
      self.assertTrue(m_df._dflash2_verify_runners[(4, 4)][0].is_captured)
      self.assertTrue(m_df.dflash2._draft_states_short[(4, 3)][0].is_captured)
      self.assertTrue(m_df.dflash2._ingest_batch_states[(4, 4)][0].is_captured)
      self.assertTrue(m_df._gdn_commit_graphs[4][0].is_captured)
      # Exercise B=4 cur_tv=8 (M=32 tiled_bf16tc MoE + M_draft=28 BF16x draft LM head + batched ingest 4x8)
      for _ in range(4):
        em_map8, _, _ = m_df.dflash2_decode_batch_step([0, 1, 2, 3], cur_b4, cur_tv=8, sync_commit=True)
        cur_b4 = [em_map8[s_i][-1] for s_i in range(4)]
      self.assertTrue(m_df._dflash2_verify_runners[(4, 8)][0].is_captured)
      self.assertTrue(m_df.dflash2._draft_states[4][0].is_captured)
      self.assertTrue(m_df.dflash2._ingest_batch_states[(4, 8)][0].is_captured)
      # Non-contiguous B=3 -> padded to B_eff=4 (also tests mixed greedy + Leviathan temp=0.6 sampling)
      pos_before_b3 = [int(m_df.seq_positions[s_i]) for s_i in (0, 1, 2, 3)]
      w_prop, ch_prop, ci_prop, cp_prop = m_df.dflash2.draft_blocks(
        [0, 2, 3, 0], [cur_b4[0], cur_b4[2], cur_b4[3], 0],
        [pos_before_b3[0], pos_before_b3[2], pos_before_b3[3], -1],
        [0.6, 0.0, 0.7, 0.0], [111, 0, 222, 0], return_proposal=True,
      )
      for r_chk in (0, 2):
        for k_chk in range(7):
          self.assertAlmostEqual(float(np.sum(cp_prop[r_chk, k_chk])), 1.0, places=4)
          tok_k = int(w_prop[r_chk, k_chk + 1])
          pos_m = np.flatnonzero(ci_prop[r_chk, k_chk] == tok_k)
          self.assertEqual(pos_m.size, 1)
          self.assertAlmostEqual(float(ch_prop[r_chk, k_chk + 1]), float(cp_prop[r_chk, k_chk, pos_m[0]]), places=5)
      em_b3, _, _ = m_df.dflash2_decode_batch_step(
        [0, 2, 3], [cur_b4[0], cur_b4[2], cur_b4[3]], cur_tv=4,
        params_by_slot={
          0: {"temperature": 0.6, "top_p": 0.95, "top_k": 20, "rng": np.random.default_rng(701)},
          2: {"temperature": 0.0},
          3: {"temperature": 0.7, "top_p": 0.95, "top_k": 20, "rng": np.random.default_rng(703)},
        },
        sync_commit=True,
      )
      self.assertEqual(int(m_df.seq_positions[1]), pos_before_b3[1], "Inactive slot 1 must not advance during B=3 padded DFlash2")
      for s_i in (0, 2, 3):
        self.assertGreater(int(m_df.seq_positions[s_i]), pos_before_b3[s_i])
        self.assertGreaterEqual(len(em_b3[s_i]), 1)
      m_df.reset(batch_size=1)

      # 4. Sliding-window wrap test (win=16, prompt length 20 + 16 generated -> pos crosses win twice)
      m_df.attach_dflash2(df_win16_dir, weight_fmt="mxfp8")
      prompt_wrap = [(i * 37 + 13) % 900 for i in range(20)]
      res_b1_w = m_b1.generate_greedy(prompt_wrap, max_new_tokens=16, stop_ids={cfg.eos_token_id})
      res_df_w = m_df.generate_dflash2(prompt_wrap, max_new_tokens=16, stop_ids={cfg.eos_token_id})
      self.assertEqual(res_df_w["tokens"], res_b1_w["tokens"], "DFlash2 sliding-window wrap must match B=1")

      # 5. Sliding-window gating test (win=16, chunk=8, prompt=40 -> chunks [0,8,16] skipped; only [24,32] ingested!)
      prompt_gate = [(i * 29 + 7) % 900 for i in range(40)]
      ref_gate = m_b1.generate_greedy(prompt_gate, max_new_tokens=16, stop_ids={cfg.eos_token_id})
      orig_ingest = m_df.dflash2.ingest_taps
      ingest_calls: list[tuple[int, int]] = []

      def _spy_ingest(slot_id, taps_bf16, pos0, n_valid, src_batch_idx=0, sync=True):
        ingest_calls.append((int(pos0), int(n_valid)))
        return orig_ingest(slot_id, taps_bf16, pos0, n_valid, src_batch_idx=src_batch_idx, sync=sync)

      m_df.dflash2.ingest_taps = _spy_ingest
      try:
        res_gate = m_df.generate_dflash2(prompt_gate, max_new_tokens=16, stop_ids={cfg.eos_token_id})
        self.assertEqual(res_gate["tokens"], ref_gate["tokens"], "Window-gated DFlash2 prefill must match B=1")
        pf_calls = [c for c in ingest_calls if c[0] < 40]
        self.assertEqual(pf_calls, [(24, 8), (32, 8)], f"Expected early chunks [0,8,16] skipped, got {pf_calls}")

        # Also verify sliding-window gating in prefill_slot_one_chunk across reset_slot=False continuation
        ingest_calls.clear()
        m_df.prefill_slot(0, prompt_gate[:16], reset_slot=True, sync_dflash2=True)
        ingest_calls.clear()
        off_g = 0
        lg_g = None
        while lg_g is None:
          off_g, lg_g = m_df.prefill_slot_one_chunk(0, prompt_gate[16:], off_g, reset_slot=False, sync_dflash2=True)
        self.assertEqual(ingest_calls, [(24, 8), (32, 8)], f"One-chunk continuation must skip early chunks, got {ingest_calls}")
        self.assertEqual(m_df.dflash2.ring_from[0], 24)
        self.assertEqual(m_df.dflash2.ring_end[0], 40)
        tok_g0 = int(np.argmax(lg_g.numpy()[0]))
        self.assertEqual(tok_g0, ref_gate["tokens"][0])
        em_g, _, _ = m_df.dflash2_decode_step(0, tok_g0, cur_tv=8, sync_commit=True)
        self.assertEqual(em_g, ref_gate["tokens"][1:1 + len(em_g)])
      finally:
        m_df.dflash2.ingest_taps = orig_ingest

      self.assertEqual(count_resident_pages(ple_bin), 0, "O_DIRECT PLE must leave 0 OS page-cache pages")
    finally:
      m_b1.close()
      m_df.close()
      ple_bin.unlink(missing_ok=True)
      shutil.rmtree(df_dir, ignore_errors=True)
      shutil.rmtree(df_win16_dir, ignore_errors=True)

  def test_04_stage2_kernels_fp64_parity(self):
    rng = np.random.default_rng(202612054)

    # 1. High-bandwidth NVFP4 small-M GEMM (M=2,4,7,8 shx2r + M=14,28 shx1r + draft_lm_head fallback M=35)
    w_f = (rng.standard_normal((2048, 2048)) * 0.05).astype(np.float32)
    w4, s4, s2 = quantize_nvfp4_np(w_f)
    w_dq = dequant_nvfp4(w4, s4, float(s2)).astype(np.float64)
    w4_t = Tensor(w4, device="CUDA").realize()
    s4_t = Tensor(s4, device="CUDA").realize()
    s2_t = Tensor(np.array([s2], dtype=np.float32), device="CUDA").realize()
    sel0_t = Tensor.zeros((1, 1), dtype=dtypes.int32, device="CUDA").realize()
    for M in (2, 4, 7, 8, 14, 28):
      x_np = (rng.standard_normal((M, 2048)) * 0.3).astype(np.float32)
      x_t = Tensor(x_np, device="CUDA").realize()
      got = cuda_nvfp4_smallm_gemm(w4_t, s4_t, s2_t, x_t).numpy()
      ref = x_np.astype(np.float64) @ w_dq.T
      cos = float(np.dot(got.reshape(-1).astype(np.float64), ref.reshape(-1)) /
                  (np.linalg.norm(got.astype(np.float64)) * np.linalg.norm(ref) + 1e-18))
      self.assertGreater(cos, 0.99999, f"nvfp4_smallm M={M} cos={cos}")
      self.assertLess(float(np.max(np.abs(got.astype(np.float64) - ref))), 2e-2)
      if M in (14, 28):
        # 0-ULP bit-exact equality vs stacked M=7 shx2r
        ref_shx2r = np.concatenate([
          cuda_nvfp4_smallm_gemm(w4_t, s4_t, s2_t, Tensor(x_np[r0:r0+7], device="CUDA")).numpy()
          for r0 in range(0, M, 7)
        ], axis=0)
        np.testing.assert_array_equal(got, ref_shx2r, err_msg=f"nvfp4_smallm shx1r M={M} must be 0-ULP vs shx2r M=7")
        got_head = cuda_nvfp4_draft_lm_head(w4_t.unsqueeze(0).contiguous(), s4_t.unsqueeze(0).contiguous(), s2_t, x_t, sel0_t).numpy()
        cos_h = float(np.dot(got_head.reshape(-1).astype(np.float64), got.reshape(-1).astype(np.float64)) /
                      (np.linalg.norm(got_head.astype(np.float64)) * np.linalg.norm(got.astype(np.float64)) + 1e-18))
        self.assertGreaterEqual(cos_h, 0.9999, f"cuda_nvfp4_draft_lm_head M={M} cos={cos_h}")
        np.testing.assert_allclose(got_head, got, rtol=1e-2, atol=2e-2, err_msg=f"cuda_nvfp4_draft_lm_head M={M} mismatch")
    # Chunked fallback M=35 (> 32)
    x35 = (rng.standard_normal((35, 2048)) * 0.3).astype(np.float32)
    got35 = cuda_nvfp4_draft_lm_head(w4_t.unsqueeze(0).contiguous(), s4_t.unsqueeze(0).contiguous(), s2_t, Tensor(x35, device="CUDA"), sel0_t).numpy()
    ref35 = x35.astype(np.float64) @ w_dq.T
    cos35 = float(np.dot(got35.reshape(-1).astype(np.float64), ref35.reshape(-1)) /
                  (np.linalg.norm(got35.astype(np.float64)) * np.linalg.norm(ref35) + 1e-18))
    self.assertGreater(cos35, 0.99999, f"nvfp4_draft_lm_head M=35 fallback cos={cos35}")

    # Full-vocab O=248320, M=7 sanity check
    w_big = (rng.standard_normal((248320, 2048)) * 0.03).astype(np.float32)
    w4b, s4b, s2b = quantize_nvfp4_cuda(Tensor(w_big, device="CUDA"))
    Tensor.realize(w4b, s4b, s2b)
    x7 = (rng.standard_normal((7, 2048)) * 0.3).astype(np.float32)
    got7 = cuda_nvfp4_smallm_gemm(w4b, s4b, s2b, Tensor(x7, device="CUDA")).numpy()
    w_big_dq = dequant_nvfp4(w4b.numpy()[:64], s4b.numpy()[:64], float(s2b.numpy()[0])).astype(np.float64)
    ref7 = x7.astype(np.float64) @ w_big_dq.T
    self.assertLess(float(np.max(np.abs(got7[:, :64].astype(np.float64) - ref7))), 2e-2)
    del w4b, s4b, s2b

    # 2. Shared-x FP32-exact MXFP8 small-M GEMM + Gate-Up-SiLU
    for O, I in ((12352, 2048), (2048, 4096), (512, 2048), (2048, 512), (9856, 2048)):
      w8, s8 = quantize_mxfp8_np((rng.standard_normal((O, I)) * 0.03).astype(np.float32))
      w8_dq = dequant_mxfp8(w8, s8).astype(np.float64)
      w8_t, s8_t = Tensor(w8, device="CUDA").realize(), Tensor(s8, device="CUDA").realize()
      for M in (1, 2, 4, 7, 8, 16):
        x_np = (rng.standard_normal((M, I)) * 0.3).astype(np.float32)
        got = cuda_mxfp8_dense_gemm_smallm_fp32(w8_t, s8_t, Tensor(x_np, device="CUDA")).numpy()
        if M == 16:
          halves = [cuda_mxfp8_dense_gemm_smallm_fp32(w8_t, s8_t, Tensor(part, device="CUDA")).numpy()
                    for part in np.split(x_np, 2)]
          np.testing.assert_array_equal(got, np.concatenate(halves))
        ref = x_np.astype(np.float64) @ w8_dq.T
        self.assertLess(float(np.max(np.abs(got.astype(np.float64) - ref))), 1e-4, f"mxfp8 shx M={M} {O}x{I}")
      pb = Tensor(np.array([0, 5, 0, 0], dtype=np.int32), dtype=dtypes.int32, device="CUDA").realize()
      x8 = (rng.standard_normal((8, I)) * 0.3).astype(np.float32)
      got_pb = cuda_mxfp8_dense_gemm_smallm_fp32(w8_t, s8_t, Tensor(x8, device="CUDA"), pos_buf=pb).numpy()
      self.assertLess(float(np.max(np.abs(got_pb[:5].astype(np.float64) - x8[:5].astype(np.float64) @ w8_dq.T))), 1e-4)

    wgu8, sgu8 = quantize_mxfp8_np((rng.standard_normal((1024, 2048)) * 0.03).astype(np.float32))
    wgu_dq = dequant_mxfp8(wgu8, sgu8).astype(np.float64)
    wgu_t, sgu_t = Tensor(wgu8, device="CUDA").realize(), Tensor(sgu8, device="CUDA").realize()
    for M in (1, 4, 8, 16):
      x_np = (rng.standard_normal((M, 2048)) * 0.3).astype(np.float32)
      got = cuda_mxfp8_gate_up_silu_smallm_fp32(wgu_t, sgu_t, Tensor(x_np, device="CUDA")).numpy()
      if M == 16:
        halves = [cuda_mxfp8_gate_up_silu_smallm_fp32(wgu_t, sgu_t, Tensor(part, device="CUDA")).numpy()
                  for part in np.split(x_np, 2)]
        np.testing.assert_array_equal(got, np.concatenate(halves))
      g_r = x_np.astype(np.float64) @ wgu_dq[:512].T
      u_r = x_np.astype(np.float64) @ wgu_dq[512:].T
      ref = (g_r / (1.0 + np.exp(-g_r))) * u_r
      self.assertLess(float(np.max(np.abs(got.astype(np.float64) - ref))), 1e-4)

    # 3. Single-pass p0+=8 compact NVFP4 MoE (testing cnt=8 all tokens hitting same expert + mixed cnt=1..7)
    E, K, D, INTER, M = 16, 4, 2048, 512, 8
    wg = np.empty((E, INTER, D // 2), dtype=np.uint8); sg = np.empty((E, INTER, D // 16), dtype=np.uint8); s2g = np.empty((E,), dtype=np.float32)
    wu = np.empty((E, INTER, D // 2), dtype=np.uint8); su = np.empty((E, INTER, D // 16), dtype=np.uint8); s2u = np.empty((E,), dtype=np.float32)
    wd = np.empty((E, D, INTER // 2), dtype=np.uint8); sd = np.empty((E, D, INTER // 16), dtype=np.uint8); s2d = np.empty((E,), dtype=np.float32)
    wg_dq, wu_dq, wd_dq = [], [], []
    for e in range(E):
      wg[e], sg[e], s2g[e] = quantize_nvfp4_np((rng.standard_normal((INTER, D)) * 0.04).astype(np.float32))
      wu[e], su[e], s2u[e] = quantize_nvfp4_np((rng.standard_normal((INTER, D)) * 0.04).astype(np.float32))
      wd[e], sd[e], s2d[e] = quantize_nvfp4_np((rng.standard_normal((D, INTER)) * 0.04).astype(np.float32))
      wg_dq.append(dequant_nvfp4(wg[e], sg[e], float(s2g[e])).astype(np.float64))
      wu_dq.append(dequant_nvfp4(wu[e], su[e], float(s2u[e])).astype(np.float64))
      wd_dq.append(dequant_nvfp4(wd[e], sd[e], float(s2d[e])).astype(np.float64))
    sel_np = np.zeros((M, K), dtype=np.int32)
    for m_i in range(M):
      sel_np[m_i] = [0, 1 if m_i < 6 else 2, 3 if m_i < 5 else (4 + m_i), (5 + m_i) % E]
    x_np = (rng.standard_normal((M, D)) * 0.2).astype(np.float32)
    ae, ao, sp = cuda_moe_group_sort_compact(Tensor(sel_np, device="CUDA"), None, E=E, K=K, M=M)
    mid = cuda_nvfp4_moe_compact_gu_silu(
      Tensor(wg, device="CUDA"), Tensor(sg, device="CUDA"), Tensor(s2g, device="CUDA"),
      Tensor(wu, device="CUDA"), Tensor(su, device="CUDA"), Tensor(s2u, device="CUDA"),
      Tensor(x_np, device="CUDA"), ae, ao, sp, E=E, K=K, M=M,
    )
    dn = cuda_nvfp4_moe_compact_down(
      Tensor(wd, device="CUDA"), Tensor(sd, device="CUDA"), Tensor(s2d, device="CUDA"),
      mid, ae, ao, sp, E=E, K=K, M=M,
    ).numpy()
    for m_i in range(M):
      for k_i in range(K):
        e = int(sel_np[m_i, k_i])
        g_r = x_np[m_i].astype(np.float64) @ wg_dq[e].T
        u_r = x_np[m_i].astype(np.float64) @ wu_dq[e].T
        m_r = (g_r / (1.0 + np.exp(-g_r))) * u_r
        d_r = m_r @ wd_dq[e].T
        np.testing.assert_allclose(dn[m_i * K + k_i], d_r, rtol=2e-4, atol=2e-4)

    # 4. 2-phase Read-Only Verify + In-Place Commit GDN recurrence (T_v=4 & 8, n_keep=1..8)
    h_k, h_v = 16, 32
    conv_dim = h_k * 256 + h_v * 128
    cache_stride = h_k * 128 + h_v * 128 + 2 * h_v
    neg_exp_a = (-np.exp(rng.uniform(-3.0, -0.5, (h_v,)))).astype(np.float32)
    dt_bias = rng.uniform(-0.5, 0.5, (h_v,)).astype(np.float32)
    na_t, dt_t = Tensor(neg_exp_a, device="CUDA").realize(), Tensor(dt_bias, device="CUDA").realize()
    for T_v, n_keeps in ((8, (1, 4, 7, 8)), (4, (1, 2, 4))):
      for n_keep in n_keeps:
        st_init = (rng.standard_normal((1, h_v, 128, 128)) * 0.1).astype(np.float32)
        st_t = Tensor(st_init.copy(), device="CUDA").realize()
        sc_t = Tensor.zeros((1, 8, cache_stride), dtype=dtypes.float32, device="CUDA").realize()
        conv_np = (rng.standard_normal((1, T_v, conv_dim)) * 0.2).astype(np.float32)
        b_np = (rng.standard_normal((1, T_v, h_v)) * 0.3).astype(np.float32)
        a_np = (rng.standard_normal((1, T_v, h_v)) * 0.3).astype(np.float32)
        meta_t = Tensor(np.array([[10, T_v, 0, 0]], dtype=np.int32), dtype=dtypes.int32, device="CUDA").realize()
        out_t, sc_after = cuda_gdn_recurrence_verify_ro(
          Tensor(conv_np, device="CUDA"), Tensor(b_np, device="CUDA"), Tensor(a_np, device="CUDA"),
          na_t, dt_t, st_t, sc_t, meta_t, h_k=h_k, h_v=h_v,
        )
        Tensor.realize(out_t, sc_after)
        # state_base MUST be untouched after read-only verify
        np.testing.assert_array_equal(st_t.numpy(), st_init)
        cmeta_t = Tensor(np.array([[10, n_keep, 0, 0]], dtype=np.int32), dtype=dtypes.int32, device="CUDA").realize()
        st_after = cuda_gdn_recurrence_commit(st_t, sc_after, cmeta_t, h_k=h_k, h_v=h_v).realize()

        cur_st = st_init[0].copy()
        ref_outs = []
        ref_kept = None
        for t in range(T_v):
          ot, cur_st = tmtp._gdn_step_fp64(conv_np[0, t], b_np[0, t], a_np[0, t], neg_exp_a, dt_bias, cur_st, h_k, h_v)
          ref_outs.append(ot)
          if t + 1 == n_keep:
            ref_kept = cur_st.copy()
        np.testing.assert_allclose(out_t.numpy()[0], np.stack(ref_outs, axis=0), rtol=2e-4, atol=2e-4)
        np.testing.assert_allclose(st_after.numpy()[0], ref_kept, rtol=2e-4, atol=2e-4)

    # 5. Bit-exact 0-ULP parity across M=1, 4, 8 (guarantees lossless B=1 == T_v=4 == T_v=8)
    for O_b, I_b in ((2048, 2048), (256, 512)):
      wm_u8, sm_u8 = quantize_mxfp8_np((rng.standard_normal((O_b, I_b)) * 0.05).astype(np.float32))
      wm_t, sm_t = Tensor(wm_u8, device="CUDA").realize(), Tensor(sm_u8, device="CUDA").realize()
      xm8 = Tensor((rng.standard_normal((8, I_b)) * 0.3).astype(np.float32), device="CUDA").realize()
      ym1 = cuda_mxfp8_dense_gemm(wm_t, sm_t, xm8[:1].contiguous().realize()).numpy()
      ym4 = cuda_mxfp8_dense_gemm(wm_t, sm_t, xm8[:4].contiguous().realize()).numpy()[:1]
      ym8 = cuda_mxfp8_dense_gemm(wm_t, sm_t, xm8).numpy()[:1]
      np.testing.assert_array_equal(ym4, ym1, err_msg=f"mxfp8_dense M=4 vs M=1 {O_b}x{I_b}")
      np.testing.assert_array_equal(ym8, ym1, err_msg=f"mxfp8_dense M=8 vs M=1 {O_b}x{I_b}")

    xgu8 = Tensor((rng.standard_normal((8, 2048)) * 0.3).astype(np.float32), device="CUDA").realize()
    g1 = cuda_mxfp8_gate_up_silu(wgu_t, sgu_t, xgu8[:1].contiguous().realize()).numpy()
    g4 = cuda_mxfp8_gate_up_silu(wgu_t, sgu_t, xgu8[:4].contiguous().realize()).numpy()[:1]
    g8 = cuda_mxfp8_gate_up_silu(wgu_t, sgu_t, xgu8).numpy()[:1]
    np.testing.assert_array_equal(g4, g1, err_msg="mxfp8_gate_up_silu M=4 vs M=1")
    np.testing.assert_array_equal(g8, g1, err_msg="mxfp8_gate_up_silu M=8 vs M=1")

    wb_t = tm._bf16_t(rng.standard_normal((257, 2048)) * 0.05)
    b1 = cuda_bf16_linear(wb_t, xgu8[:1].contiguous().realize()).numpy()
    b4 = cuda_bf16_linear(wb_t, xgu8[:4].contiguous().realize()).numpy()[:1]
    b8 = cuda_bf16_linear(wb_t, xgu8).numpy()[:1]
    np.testing.assert_array_equal(b4, b1, err_msg="bf16_linear M=4 vs M=1")
    np.testing.assert_array_equal(b8, b1, err_msg="bf16_linear M=8 vs M=1")

    iq8_t = Tensor(rng.standard_normal((1, 8, 4, 128)).astype(np.float32), device="CUDA").realize()
    blk_t = Tensor(rng.standard_normal((1, 128, 128)).astype(np.float16), device="CUDA").realize()
    q8_t = Tensor(rng.standard_normal((1, 8, 16, 256)).astype(np.float32), device="CUDA").realize()
    gt8_t = Tensor(rng.standard_normal((1, 8, 16 * 256)).astype(np.float32), device="CUDA").realize()
    kvk_t = Tensor(rng.standard_normal((1, 2, 512, 256)).astype(np.float16), device="CUDA").realize()
    kvv_t = Tensor(rng.standard_normal((1, 2, 512, 256)).astype(np.float16), device="CUDA").realize()
    p1_t = Tensor(np.array([75, 1, 0], dtype=np.int32), device="CUDA").realize()
    p4_t = Tensor(np.array([[75, 4, 0, 0]], dtype=np.int32), device="CUDA").realize()
    p8_t = Tensor(np.array([[75, 8, 0, 0]], dtype=np.int32), device="CUDA").realize()
    sb1, sm1 = cuda_qsa_indexer_topk(iq8_t[:, :1].contiguous().realize(), blk_t, p1_t, 2048, 4, 4, 128)
    sb4, sm4 = cuda_qsa_indexer_topk(iq8_t[:, :4].contiguous().realize(), blk_t, p4_t, 2048, 4, 4, 128, batch_meta=True)
    sb8, sm8 = cuda_qsa_indexer_topk(iq8_t, blk_t, p8_t, 2048, 4, 4, 128, batch_meta=True)
    qa1 = cuda_qsa_flash_attn(q8_t[:, :1].contiguous().realize(), gt8_t[:, :1].contiguous().realize(), kvk_t, kvv_t, sb1, sm1, p1_t, 16, 2, 256, 4, 512).numpy()
    qa4 = cuda_qsa_flash_attn(q8_t[:, :4].contiguous().realize(), gt8_t[:, :4].contiguous().realize(), kvk_t, kvv_t, sb4, sm4, p4_t, 16, 2, 256, 4, 512, batch_meta=True).numpy()[:, :1]
    qa8 = cuda_qsa_flash_attn(q8_t, gt8_t, kvk_t, kvv_t, sb8, sm8, p8_t, 16, 2, 256, 4, 512, batch_meta=True).numpy()[:, :1]
    np.testing.assert_array_equal(qa4, qa1, err_msg="qsa_flash_attn BT=4 vs BT=1")
    np.testing.assert_array_equal(qa8, qa1, err_msg="qsa_flash_attn BT=8 vs BT=1")

    # MoE compact_down (R=4, including cnt=8 & cnt=6) + weighted_sum_add vs M=1 down_wsum_t1
    rl_m = Tensor(rng.standard_normal((M, E + 1)).astype(np.float32), device="CUDA").realize()
    sh_m = Tensor(rng.standard_normal((M, D)).astype(np.float32), device="CUDA").realize()
    _, wt_m = cuda_router_topk(rl_m, k=K, norm_topk=True, num_experts=E)
    sel_t8 = Tensor(sel_np, dtype=dtypes.int32, device="CUDA").realize()
    wg_t, sg_t, s2g_t = Tensor(wg, device="CUDA").realize(), Tensor(sg, device="CUDA").realize(), Tensor(s2g, device="CUDA").realize()
    wu_t, su_t, s2u_t = Tensor(wu, device="CUDA").realize(), Tensor(su, device="CUDA").realize(), Tensor(s2u, device="CUDA").realize()
    wd_t, sd_t, s2d_t = Tensor(wd, device="CUDA").realize(), Tensor(sd, device="CUDA").realize(), Tensor(s2d, device="CUDA").realize()
    x_t8 = Tensor(x_np, device="CUDA").realize()
    mid_m1 = cuda_nvfp4_moe_gate_up_silu(wg_t, sg_t, s2g_t, wu_t, su_t, s2u_t, x_t8[:1].contiguous().realize(), sel_t8[:1].contiguous().realize(), x_share=K)
    out_m1 = cuda_nvfp4_moe_down_wsum_t1(wd_t, sd_t, s2d_t, mid_m1, sel_t8[:1].contiguous().realize(), wt_m[:1].contiguous().realize(), sh_m[:1].contiguous().realize(), rl_m[:1].contiguous().realize(), sh_gate_off=E).numpy()
    out_m8 = cuda_moe_weighted_sum_add(Tensor(dn, device="CUDA"), wt_m, sh_m, rl_m, k=K, sh_gate_stride=E + 1, sh_gate_offset=E).numpy()[:1]
    np.testing.assert_array_equal(out_m8, out_m1, err_msg="moe compact_down_r4 + wsum vs M=1 down_wsum_t1")

  def test_block_verification_joint_law(self):
    # Enumerate every two-token draft, verification coin and correction. Complete
    # short outputs from the target to check joint probabilities at a fixed horizon.
    from itertools import product
    from model_qwen4 import _verify_dflash2_topk_block

    class Branch(Exception):
      pass

    class Decisions:
      def __init__(self, path):
        self.path = iter(path)

      def branch(self, outcomes):
        try:
          return next(self.path)
        except StopIteration:
          raise Branch(outcomes)

      def binomial(self, n, p):
        return self.branch([(0, 1 - p), (1, p)])

      def choice(self, ids, p):
        return self.branch(list(zip(ids, p)))

    target = np.array([[0.4, 0.6], [0.8, 0.2], [0.25, 0.75]])
    proposal = np.array([[0.8, 0.2], [0.3, 0.7], [0.55, 0.45]])
    actual = np.zeros((2, 2, 2))
    accepted = chain_accepted = 0.0
    for a, b in product(range(2), repeat=2):
      p = target[[0, 1 + a, 1 + b]]
      q = proposal[[0, 1 + a]]
      topi = np.argsort(-p, axis=1)
      topv = np.log(np.take_along_axis(p, topi, axis=1))
      draft_mass = q[0, a] * q[1, b]
      first = min(1, p[0, a] / q[0, a])
      chain_accepted += draft_mass * first * (1 + min(1, p[1, b] / q[1, b]))
      paths = [([], draft_mass)]
      while paths:
        path, mass = paths.pop()
        try:
          emitted, keep = _verify_dflash2_topk_block(
            np.array([a, b]), topv, topi, np.tile([0, 1], (2, 1)), q, 1., 1., 2, 0., Decisions(path),
          )
        except Branch as branch:
          paths.extend((path + [v], mass * w) for v, w in branch.args[0] if w > 0)
          continue
        accepted += mass * keep
        for suffix in product(range(2), repeat=3 - len(emitted)):
          tokens = emitted + list(suffix)
          tail_mass = mass
          for j in range(len(emitted), 3):
            tail_mass *= target[1 + tokens[j - 1], tokens[j]]
          actual[tuple(tokens)] += tail_mass
    expected = np.array([target[0, a] * target[1 + a, b] * target[1 + b, c]
                         for a, b, c in product(range(2), repeat=3)]).reshape(2, 2, 2)
    np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-14)
    self.assertGreater(accepted, chain_accepted)

  def test_05_leviathan_speculative_sampling_lossless_marginal(self):
    # Verify exact marginal invariance P(emit x) == p(x) for _leviathan_accept_or_resample
    # across partial-overlap supports (where q contains tokens outside support(p) and vice versa)
    rng = np.random.default_rng(202612055)
    idx_k = np.array([10, 20, 30, 40, 50], dtype=np.int32)
    probs_k = np.array([0.40, 0.25, 0.15, 0.12, 0.08], dtype=np.float64)
    q_ids = np.array([10, 20, 30, 99, 100], dtype=np.int32)
    q_probs = np.array([0.30, 0.35, 0.10, 0.15, 0.10], dtype=np.float64)
    n_trials = 50000
    counts = {int(t): 0 for t in idx_k}
    n_acc = 0
    draws = rng.choice(q_ids.size, size=n_trials, p=q_probs)
    for di in draws:
      accepted, tok = _leviathan_accept_or_resample(idx_k, probs_k, int(q_ids[di]), float(q_probs[di]), q_ids, q_probs, rng)
      if accepted:
        n_acc += 1
      self.assertIn(tok, counts)
      counts[tok] += 1
    emp = np.array([counts[int(t)] / n_trials for t in idx_k], dtype=np.float64)
    self.assertLess(float(np.max(np.abs(emp - probs_k))), 0.01, f"Marginal mismatch: emp={emp} ref={probs_k}")
    # Expected acceptance rate = sum_x min(p(x), q(x)) = 0.30 + 0.25 + 0.10 = 0.65 (vs greedy max p = 0.40)
    self.assertAlmostEqual(n_acc / n_trials, 0.65, delta=0.015)

    # Identical distribution p == q must accept 100%
    acc_eq, tok_eq = _leviathan_accept_or_resample(idx_k, probs_k, 30, 0.15, idx_k, probs_k, rng)
    self.assertTrue(acc_eq)
    self.assertEqual(tok_eq, 30)

  def test_05b_certified_penalty_topk_and_block_verify(self):
    from model_qwen4 import (
      _certify_penalized_topk,
      _filtered_distribution,
      _filtered_distribution_from_topk,
      _try_verify_dflash2_penalized_cert,
    )

    rng = np.random.default_rng(202612058)
    for trial in range(16):
      logits = rng.normal(0.0, 2.0, size=(4096,)).astype(np.float32)
      if trial % 2 == 1:
        logits -= 3.0  # exercise negative-logit repetition_penalty multiplication
      topi = np.argpartition(logits, -64)[-64:]
      topi = topi[np.lexsort((topi, -logits[topi]))].astype(np.int32)
      topv = logits[topi].astype(np.float32)
      seen = set(topi[:32].tolist()) | set(rng.integers(0, 4096, size=40).tolist())

      for rp, pp, k in ((1.15, 0.2, 20), (1.25, 0.0, 10), (1.0, 0.5, 16), (1.1, 0.1, 1)):
        cert = _certify_penalized_topk(topv, topi, top_k=k, repetition_penalty=rp, presence_penalty=pp, seen_tokens=seen)
        if cert is not None:
          pv, pi = cert
          idx_c, probs_c = _filtered_distribution_from_topk(pv, pi, temperature=0.7, top_p=0.95, top_k=k, min_p=0.05)
          idx_r, probs_r = _filtered_distribution(
            logits, temperature=0.7, top_p=0.95, top_k=k, min_p=0.05,
            repetition_penalty=rp, presence_penalty=pp, seen_tokens=seen,
          )
          np.testing.assert_array_equal(idx_c, idx_r)
          np.testing.assert_allclose(probs_c, probs_r, rtol=1e-12, atol=1e-12)

    # Penalty > 0 dropping k-th score below floor must abstain (return None)
    flat_topv = np.linspace(10.0, 1.0, 64, dtype=np.float32)
    flat_topi = np.arange(64, dtype=np.int32)
    self.assertIsNone(
      _certify_penalized_topk(flat_topv, flat_topi, top_k=20, repetition_penalty=1.0, presence_penalty=10.0, seen_tokens=set(range(64))),
    )
    # Invalid penalty direction (<1.0 rep or <0.0 pres) must abstain
    self.assertIsNone(
      _certify_penalized_topk(flat_topv, flat_topi, top_k=20, repetition_penalty=0.9, presence_penalty=0.0, seen_tokens={0}),
    )

    # Joint block verification with penalties updates seen_tokens incrementally across draft positions
    drafts = np.array([0, 1, 2], dtype=np.int32)
    tv_b = np.tile(np.linspace(10.0, 1.0, 64, dtype=np.float32), (4, 1))
    ti_b = np.tile(np.arange(64, dtype=np.int32), (4, 1))
    res_b = _try_verify_dflash2_penalized_cert(
      drafts, tv_b, ti_b, None, None, 0.6, 0.95, 20, 0.0, 1.15, 0.2, {5, 6}, 64, rng,
    )
    self.assertIsNotNone(res_b)
    em_g, acc_g = _try_verify_dflash2_penalized_cert(
      drafts, tv_b, ti_b, None, None, 0.0, 1.0, 0, 0.0, 1.0, 5.0, {0}, 64, None,
    )
    # Token 0 was penalized by 5.0 (10.0 -> 5.0 < token 1's 9.857), so greedy must pick token 1
    self.assertEqual(acc_g, 0)
    self.assertEqual(em_g, [1])

  def test_05c_penalized_block_verify_unbiased_across_cert_fallback(self):
    from model_qwen4 import (
      _verify_dflash2_penalized_or_full_block,
      _apply_penalties,
      DFlash2Qwen4Drafter,
    )

    V = 64
    base_logits = np.full((4, V), -20.0, dtype=np.float32)
    # Pos 0: exact 50/50 target between tok 10 and tok 11 (floor_val in top_k_out=8 is 1.0)
    base_logits[0, 10] = 10.0
    base_logits[0, 11] = 10.0
    base_logits[0, 20:26] = np.linspace(2.0, 1.0, 6, dtype=np.float32)
    # Pos 1: exact 50/50 target between tok 12 and tok 13 (matches q_1 so mass_1 == 0)
    base_logits[1, 12] = 10.0
    base_logits[1, 13] = 10.0
    base_logits[1, 20:26] = np.linspace(2.0, 1.0, 6, dtype=np.float32)
    # Pos 2: exact 50/50 target between tok 14 and tok 15 (matches q_2 so mass_2 == 0; draft tok 16 has p_2(16)=0 -> w_3=0)
    base_logits[2, 14] = 10.0
    base_logits[2, 15] = 10.0
    base_logits[2, 20:26] = np.linspace(2.0, 1.0, 6, dtype=np.float32)
    # Pos 3 (bonus): tok 13=10.0, tok 17=9.0, floor=8.0 -> draft B [10, 13, 16] puts 13 in seen_3 -> drops 10-2=8.0<=8.0 -> uncertifies!
    base_logits[3, 13] = 10.0
    base_logits[3, 17] = 9.0
    base_logits[3, 20:26] = np.linspace(8.0, 7.5, 6, dtype=np.float32)

    top_k_out = 8
    topi_b = np.argsort(-base_logits, axis=-1, kind="stable")[:, :top_k_out].astype(np.int32)
    topv_b = np.take_along_axis(base_logits, topi_b, axis=-1).astype(np.float32)

    q_ids = np.array([
      [10, 11, 20, 21],
      [12, 13, 20, 21],
      [14, 15, 20, 21],
    ], dtype=np.int32)
    q_probs = np.array([
      [0.5, 0.5, 0.0, 0.0],
      [0.5, 0.5, 0.0, 0.0],
      [0.5, 0.5, 0.0, 0.0],
    ], dtype=np.float32)

    # Draft A [10, 12, 16] certifies at all 4 positions; Draft B [10, 13, 16] abstains cert at pos 3.
    # On buggy main, Draft A ran Block Verification (P(10)=0.5) while Draft B fell back to per-token Leviathan (P(10)=1.0),
    # yielding ~75% combined bias for the identical target distribution.
    draft_a = np.array([10, 12, 16], dtype=np.int32)
    draft_b = np.array([10, 13, 16], dtype=np.int32)

    rng = np.random.default_rng(202612061)
    read_calls = [0]

    def _read_full():
      read_calls[0] += 1
      return base_logits

    # 1. Direct unit test of the counterexample (used to be ~75% vs 50% true target marginal)
    cnt_a10 = 0
    cnt_b10 = 0
    for _ in range(4096):
      em_a, _ = _verify_dflash2_penalized_or_full_block(
        draft_a, topv_b, topi_b, _read_full, q_ids, q_probs,
        temperature=1.0, top_p=1.0, top_k=2, min_p=0.0,
        rep_pen=1.0, pres_pen=2.0, seen_tokens={9}, top_k_out=top_k_out, rng=rng,
      )
      em_b, _ = _verify_dflash2_penalized_or_full_block(
        draft_b, topv_b, topi_b, _read_full, q_ids, q_probs,
        temperature=1.0, top_p=1.0, top_k=2, min_p=0.0,
        rep_pen=1.0, pres_pen=2.0, seen_tokens={9}, top_k_out=top_k_out, rng=rng,
      )
      cnt_a10 += int(em_a[0] == 10)
      cnt_b10 += int(em_b[0] == 10)

    rate_all = (cnt_a10 + cnt_b10) / 8192.0
    self.assertLess(abs(cnt_a10 / 4096.0 - 0.5), 0.03, f"certified draft A biased: {cnt_a10}/4096")
    self.assertLess(abs(cnt_b10 / 4096.0 - 0.5), 0.03, f"fallback draft B biased: {cnt_b10}/4096")
    self.assertLess(abs(rate_all - 0.5), 0.025, f"combined marginal biased: {cnt_a10+cnt_b10}/8192")
    self.assertEqual(read_calls[0], 0, "Certified / early-zero-weight positions must not read full logits")

    # 2. Force lazy fallback read on an uncertified visited position (pos 0 abstains because logits[0] has tok 10=12.0 seen)
    fb_logits = base_logits.copy()
    fb_logits[0, 10] = 12.0
    fb_logits[0, 11] = 12.0
    fb_logits[0, 20:26] = 10.0  # floor_val=10.0; penalized 10 & 11 become 10.0 <= floor -> must abstain & call _read_fb_full()
    fb_topi = np.argsort(-fb_logits, axis=-1, kind="stable")[:, :top_k_out].astype(np.int32)
    fb_topv = np.take_along_axis(fb_logits, fb_topi, axis=-1).astype(np.float32)
    fb_calls = [0]

    def _read_fb_full():
      fb_calls[0] += 1
      return fb_logits

    cnt_c10 = 0
    for _ in range(1024):
      em_c, _ = _verify_dflash2_penalized_or_full_block(
        draft_a, fb_topv, fb_topi, _read_fb_full, q_ids, q_probs,
        temperature=1.0, top_p=1.0, top_k=2, min_p=0.0,
        rep_pen=1.0, pres_pen=2.0, seen_tokens={10, 11}, top_k_out=top_k_out, rng=rng,
      )
      cnt_c10 += int(em_c[0] == 10)
    self.assertGreater(fb_calls[0], 0, "Uncertified visited position must read full logits lazily")
    self.assertLess(abs(cnt_c10 / 1024.0 - 0.5), 0.05)

    # 3. Greedy penalized verification must match full-vocab argmax(_apply_penalties)
    em_g, acc_g = _verify_dflash2_penalized_or_full_block(
      np.array([10, 12, 16], dtype=np.int32), topv_b, topi_b, _read_full, None, None,
      temperature=0.0, top_p=1.0, top_k=2, min_p=0.0,
      rep_pen=1.0, pres_pen=5.0, seen_tokens={10, 12}, top_k_out=top_k_out, rng=None,
    )
    self.assertEqual(acc_g, 0)
    self.assertEqual(em_g, [int(np.argmax(_apply_penalties(base_logits[0], 1.0, 5.0, {10, 12})))])

    # 4. Exercise real dflash2_decode_step() & dflash2_decode_batch_step() production paths (lines 5268 & 5688)
    # Pos 1 uncertifies when draft_b puts tok 13 -> Wait: force pos 1 abstention by setting logits[1] floor close to tok 14,
    # and make logits[2] uncertify ONLY for draft B [10, 13, 16] vs draft A [10, 12, 16], matching the counterexample.
    class _StubVRunner:
      def __init__(self, lg_arr: np.ndarray, tv_arr: np.ndarray, ti_arr: np.ndarray):
        self.lg_arr = lg_arr
        self.tv_arr = tv_arr
        self.ti_arr = ti_arr
        self.top_k_out = top_k_out
        self.read_calls = 0

      def step(self, *_a, **_kw):
        b = self.lg_arr.shape[0]
        return self.tv_arr[:b], self.ti_arr[:b], None, {"ple_overlap_s": 0.0, "verify_post_s": 0.0}

      def read_vlogits(self):
        self.read_calls += 1
        return self.lg_arr

    class _StubDF:
      block_size = 8
      depth = 7
      num_taps = 5
      tap_layer_map = (0,)
      def __init__(self):
        self.next_walks: np.ndarray = np.zeros((1, 4), dtype=np.int32)
        self.next_chances: np.ndarray = np.ones((1, 4), dtype=np.float32)
        self.next_cids: np.ndarray = np.zeros((1, 3, 4), dtype=np.int32)
        self.next_cprobs: np.ndarray = np.zeros((1, 3, 4), dtype=np.float32)

      def draft_blocks(self, slot_ids, *_a, return_proposal=False, **_kw):
        n = len(slot_ids)
        if return_proposal:
          return self.next_walks[:n], self.next_chances[:n], self.next_cids[:n], self.next_cprobs[:n]
        return self.next_walks[:n]

      def ingest_taps(self, *_a, **_kw):
        pass

      def ingest_taps_batch(self, *_a, **_kw):
        pass

    for batch_mode in (False, True):
      b_dim = 2 if batch_mode else 1
      lg_b = np.broadcast_to(base_logits[None, :, :], (b_dim, 4, V)).copy()
      tv_b = np.broadcast_to(topv_b[None, :, :], (b_dim, 4, top_k_out)).copy()
      ti_b = np.broadcast_to(topi_b[None, :, :], (b_dim, 4, top_k_out)).copy()
      vrunner = _StubVRunner(lg_b, tv_b, ti_b)
      df_stub = _StubDF()
      df_stub.next_chances = np.full((b_dim, 4), 0.5, dtype=np.float32)
      df_stub.next_cids = np.broadcast_to(q_ids[None, :, :], (b_dim, 3, 4)).copy()
      df_stub.next_cprobs = np.broadcast_to(q_probs[None, :, :], (b_dim, 3, 4)).copy()

      m_stub = object.__new__(Qwen4TinygradModel)
      m_stub.cfg = Qwen4Config(max_context=128, vocab_size=V)
      m_stub.dflash2 = df_stub
      m_stub.batch_size = 2
      m_stub.t_v = 4
      m_stub.use_cuda_graph = True
      m_stub.use_device_accept = False
      m_stub.ple_storage = None
      m_stub.ple_meta = None
      m_stub.num_ple_heads = 1
      m_stub.ple_row_bytes = 4
      m_stub._gdn_step_caches = {}
      m_stub._gdn_pending = {}
      m_stub._gdn_cache_bank = 0
      m_stub._prepare_gdn_verify_meta = lambda *_a, **_kw: (np.zeros((1,), dtype=np.int32), 0)
      m_stub._lookup_ple_raw = lambda *_a, **_kw: None
      m_stub._ensure_dflash2_verify_runner = lambda *_a, **_kw: (vrunner, object(), object())

      m_rng = np.random.default_rng(202612062 + int(batch_mode))
      hits = [0, 0]
      n_trials = 2048
      for ti in range(n_trials * 2):
        # Reset slot state each trial so step sees identical target logits[0..3]
        m_stub.token_histories = [[1], [1]]
        m_stub.seq_positions = [5, 5]
        m_stub.seq_pos = 5
        m_stub._mtp_slots = [0, 0]
        m_stub._mtp_active_slots = [False, False]
        m_stub._dflash2_active_slots = [True, True]
        m_stub._mtp_base_positions = [0, 0]
        m_stub._mtp_prev_emitted_slots = [[], []]
        m_stub._slot_mtp_synced_pos = [-1, -1]
        is_b = ti % 2
        w_row = [1, 10, 13, 16] if is_b else [1, 10, 12, 16]
        df_stub.next_walks = np.broadcast_to(np.array([w_row], dtype=np.int32), (b_dim, 4)).copy()
        p_slot = {
          "temperature": 1.0, "top_p": 1.0, "top_k": 2, "min_p": 0.0,
          "repetition_penalty": 1.0, "presence_penalty": 2.0, "seen_tokens": {9}, "rng": m_rng,
        }
        if batch_mode:
          em_map, _, _ = m_stub.dflash2_decode_batch_step(
            [0, 1], [1, 1], cur_tv=4, params_by_slot={0: p_slot, 1: p_slot},
          )
          tok0 = em_map[0][0]
        else:
          em_s, _, _ = m_stub.dflash2_decode_step(0, 1, cur_tv=4, params=p_slot)
          tok0 = em_s[0]
        hits[is_b] += int(tok0 == 10)

      r_a = hits[0] / n_trials
      r_b = hits[1] / n_trials
      r_tot = sum(hits) / (2 * n_trials)
      self.assertLess(abs(r_a - 0.5), 0.035, f"batch={batch_mode} cert draft rate={r_a}")
      self.assertLess(abs(r_b - 0.5), 0.035, f"batch={batch_mode} fallback draft rate={r_b}")
      self.assertLess(abs(r_tot - 0.5), 0.03, f"batch={batch_mode} total rate={r_tot}")

      # 4b. Force lazy read_vlogits() inside decode_step / decode_batch_step when seen_tokens={12, 13} abstains pos 1
      fb_lg_1 = np.full((4, V), -20.0, dtype=np.float32)
      fb_lg_1[0] = base_logits[0]
      fb_lg_1[1, 12] = 12.0
      fb_lg_1[1, 13] = 12.0
      fb_lg_1[1, 20:26] = 10.0  # 12 - 2 == floor(10.0) -> pos 1 uncertifies when seen={12, 13} while 12 < 13 < 20..25 keeps 50/50!
      fb_lg_1[2] = base_logits[2]
      fb_lg_1[3] = base_logits[3]
      fb_ti_1 = np.argsort(-fb_lg_1, axis=-1, kind="stable")[:, :top_k_out].astype(np.int32)
      fb_tv_1 = np.take_along_axis(fb_lg_1, fb_ti_1, axis=-1).astype(np.float32)
      vrunner.lg_arr = np.broadcast_to(fb_lg_1[None, :, :], (b_dim, 4, V)).copy()
      vrunner.tv_arr = np.broadcast_to(fb_tv_1[None, :, :], (b_dim, 4, top_k_out)).copy()
      vrunner.ti_arr = np.broadcast_to(fb_ti_1[None, :, :], (b_dim, 4, top_k_out)).copy()
      vrunner.read_calls = 0
      df_stub.next_walks = np.broadcast_to(np.array([[1, 10, 12, 16]], dtype=np.int32), (b_dim, 4)).copy()
      p_fb = {
        "temperature": 1.0, "top_p": 1.0, "top_k": 2, "min_p": 0.0,
        "repetition_penalty": 1.0, "presence_penalty": 2.0, "seen_tokens": {12, 13}, "rng": m_rng,
      }
      fb_hits = 0
      for _ in range(512):
        m_stub.token_histories = [[1], [1]]
        m_stub.seq_positions = [5, 5]
        m_stub.seq_pos = 5
        m_stub._mtp_slots = [0, 0]
        m_stub._mtp_active_slots = [False, False]
        m_stub._dflash2_active_slots = [True, True]
        if batch_mode:
          em_map, _, _ = m_stub.dflash2_decode_batch_step(
            [0, 1], [1, 1], cur_tv=4, params_by_slot={0: p_fb, 1: p_fb},
          )
          fb_hits += int(em_map[0][0] == 10)
        else:
          em_s, _, _ = m_stub.dflash2_decode_step(0, 1, cur_tv=4, params=p_fb)
          fb_hits += int(em_s[0] == 10)
      self.assertGreater(vrunner.read_calls, 0, f"batch={batch_mode} must lazily read_vlogits() on uncertified pos 1")
      self.assertLess(abs(fb_hits / 512.0 - 0.5), 0.06, f"batch={batch_mode} fallback marginal={fb_hits}/512")


  def test_06_b4_acceleration_kernels_parity(self):
    rng = np.random.default_rng(202612056)

    # 1. cuda_mxfp8_dense_gemm (W8A16 smallm_bf16tc MT=1/2) at M=16, 24, 32 vs FP64 reference
    for O_m, I_m in ((2048, 2048), (1024, 2048), (2048, 4096)):
      w_f = (rng.standard_normal((O_m, I_m)) * 0.05).astype(np.float32)
      w_u8, s_u8 = quantize_mxfp8_np(w_f)
      w_dq = dequant_mxfp8(w_u8, s_u8).astype(np.float64)
      wt, st = Tensor(w_u8, device="CUDA").realize(), Tensor(s_u8, device="CUDA").realize()
      for M_m in (16, 24, 32):
        x_np = (rng.standard_normal((M_m, I_m)) * 0.3).astype(np.float32)
        got = cuda_mxfp8_dense_gemm(wt, st, Tensor(x_np, device="CUDA").realize()).numpy()
        ref = (x_np.astype(np.float64) @ w_dq.T).astype(np.float64)
        self.assertTrue(np.all(np.isfinite(got)), f"Non-finite in mxfp8 M={M_m} {O_m}x{I_m}")
        cos = float(np.sum(got.astype(np.float64) * ref) / (np.linalg.norm(got.astype(np.float64)) * np.linalg.norm(ref) + 1e-12))
        self.assertGreaterEqual(cos, 0.9999, f"mxfp8 W8A16 smallm_bf16tc M={M_m} {O_m}x{I_m} cos={cos}")

    # 2. cuda_dflash2_ctx_kv_batch 0-ULP bit-exact parity vs sequential cuda_dflash2_ctx_kv
    B_kv, T_cap, kvh, win, nl = 4, 4, 2, 16, 5
    kv_np = (rng.standard_normal((B_kv, T_cap, 2 * kvh * 128)) * 0.4).astype(np.float32)
    kn_np = (rng.standard_normal((128,)) * 0.1 + 1.0).astype(np.float32)
    kn_t = Tensor(kn_np, device="CUDA").realize()
    meta_rows = [
      (0, 14, 4, 0),  # wraps around win=16 (positions 14, 15, 0, 1)
      (2, 5, 1, 0),   # partial n_valid=1
      (3, 8, 3, 0),   # n_valid=3
      (0, -1, 0, 0),  # padded dummy row (must NOT overwrite slot 0!)
    ]
    ring_seq = Tensor.zeros((B_kv, nl, 2, win, kvh, 128), dtype=dtypes.bfloat16, device="CUDA").realize()
    ring_bat = Tensor.zeros((B_kv, nl, 2, win, kvh, 128), dtype=dtypes.bfloat16, device="CUDA").realize()
    for r, (sid, pos0, nv, _) in enumerate(meta_rows):
      if pos0 < 0 or nv <= 0:
        continue
      kv_r = Tensor(kv_np[r], device="CUDA").realize()
      m_r = Tensor(np.array([sid, pos0, nv, 0], dtype=np.int32), device="CUDA").realize()
      ring_seq = cuda_dflash2_ctx_kv(kv_r, kn_t, ring_seq, m_r, layer_idx=2, kv_heads=kvh, win=win, n_layers=nl).realize()
    kv_all = Tensor(kv_np.reshape(B_kv * T_cap, 2 * kvh * 128), device="CUDA").realize()
    m_all = Tensor(np.array(meta_rows, dtype=np.int32), device="CUDA").realize()
    ring_bat = cuda_dflash2_ctx_kv_batch(
      kv_all, kn_t, ring_bat, m_all, layer_idx=2, t_cap=T_cap, kv_heads=kvh, win=win, n_layers=nl,
    ).realize()
    np.testing.assert_array_equal(
      ring_bat.bitcast(dtypes.uint16).numpy(),
      ring_seq.bitcast(dtypes.uint16).numpy(),
      err_msg="cuda_dflash2_ctx_kv_batch must be 0-ULP bit-exact vs sequential cuda_dflash2_ctx_kv",
    )

  def test_07_zero_loss_acceleration_kernels(self):
    rng = np.random.default_rng(202612057)

    # 1. bf16x_hc_down_inj fast 32-warp K-split TC for M=16, 24, 32
    LR, HC, I_hc = 144, 4, 512
    O_hc = LR + HC
    w_hc = (rng.standard_normal((O_hc, I_hc)) * 0.1).astype(np.float32)
    w_hc_u16 = (w_hc.view(np.uint32) >> 16).astype(np.uint16)
    w_hc_ex = (w_hc_u16.astype(np.uint32) << 16).view(np.float32)
    sm_hc, ex_hc, hd_hc, rw_hc, _, _ = pack_bf16_to_bf16x(
      Tensor(w_hc_u16, dtype=dtypes.uint16, device="CUDA").realize(), O_hc, I_hc,
    )
    for M_hc in (16, 24, 32):
      x_hc = (rng.standard_normal((M_hc, I_hc)) * 0.2).astype(np.float32)
      mid_t, inj_t = cuda_bf16x_hc_down_inj(
        sm_hc, ex_hc, hd_hc, rw_hc, Tensor(x_hc, device="CUDA").realize(),
        M=M_hc, LR=LR, HC=HC, I=I_hc, has_inject=True,
      )
      Tensor.realize(mid_t, inj_t)
      ref = (x_hc @ w_hc_ex.T) / float(HC)
      ref_mid = ref[:, :LR] / (1.0 + np.exp(-ref[:, :LR]))
      ref_inj = 2.0 / (1.0 + np.exp(-ref[:, LR:]))
      mid_g, inj_g = mid_t.numpy(), inj_t.numpy()
      cos_m = float(np.dot(mid_g.ravel(), ref_mid.ravel()) / (np.linalg.norm(mid_g) * np.linalg.norm(ref_mid)))
      cos_i = float(np.dot(inj_g.ravel(), ref_inj.ravel()) / (np.linalg.norm(inj_g) * np.linalg.norm(ref_inj)))
      self.assertGreaterEqual(cos_m, 0.9999)
      self.assertGreaterEqual(cos_i, 0.9999)

    # 2. MoE tiled BF16-TC TILE_M=16/32 0-ULP parity vs TILE_M=64
    E_m, K_m, D_m, O_i = 16, 4, 256, 128
    wg = Tensor(rng.integers(0, 256, size=(E_m, O_i, D_m // 2), dtype=np.uint8), device="CUDA").realize()
    sg = Tensor(rng.integers(32, 96, size=(E_m, O_i, D_m // 16), dtype=np.uint8), device="CUDA").realize()
    s2g = Tensor(np.full((E_m,), 0.01, dtype=np.float32), device="CUDA").realize()
    wu = Tensor(rng.integers(0, 256, size=(E_m, O_i, D_m // 2), dtype=np.uint8), device="CUDA").realize()
    su = Tensor(rng.integers(32, 96, size=(E_m, O_i, D_m // 16), dtype=np.uint8), device="CUDA").realize()
    s2u = Tensor(np.full((E_m,), 0.01, dtype=np.float32), device="CUDA").realize()
    wd = Tensor(rng.integers(0, 256, size=(E_m, D_m, O_i // 2), dtype=np.uint8), device="CUDA").realize()
    sd = Tensor(rng.integers(32, 96, size=(E_m, D_m, O_i // 16), dtype=np.uint8), device="CUDA").realize()
    s2d = Tensor(np.full((E_m,), 0.01, dtype=np.float32), device="CUDA").realize()
    for M_m, tm_v in ((16, 16), (32, 32)):
      sel_t = Tensor(np.stack([rng.choice(E_m, size=K_m, replace=False) for _ in range(M_m)]).astype(np.int32), dtype=dtypes.int32, device="CUDA").realize()
      x_t = Tensor((rng.standard_normal((M_m, D_m)) * 0.2).astype(np.float32), device="CUDA").realize()
      sp64, tm64, tc64 = cuda_moe_group_sort_tiles(sel_t, None, E=E_m, K=K_m, M=M_m, tile_m=64)
      d64 = cuda_nvfp4_moe_tiled_bf16tc_down(
        wd, sd, s2d, cuda_nvfp4_moe_tiled_bf16tc_gu(wg, sg, s2g, wu, su, s2u, x_t, sp64, tm64, tc64, E=E_m, K=K_m, M=M_m, tile_m=64),
        sp64, tm64, tc64, E=E_m, K=K_m, M=M_m, tile_m=64,
      ).realize().numpy()
      spo, tmo, tco = cuda_moe_group_sort_tiles(sel_t, None, E=E_m, K=K_m, M=M_m, tile_m=tm_v)
      do = cuda_nvfp4_moe_tiled_bf16tc_down(
        wd, sd, s2d, cuda_nvfp4_moe_tiled_bf16tc_gu(wg, sg, s2g, wu, su, s2u, x_t, spo, tmo, tco, E=E_m, K=K_m, M=M_m, tile_m=tm_v),
        spo, tmo, tco, E=E_m, K=K_m, M=M_m, tile_m=tm_v,
      ).realize().numpy()
      np.testing.assert_array_equal(do, d64, err_msg=f"MoE tiled_bf16tc M={M_m} tile_m={tm_v} must be 0-ULP vs tile_m=64")

    # 3. Fused MXFP8 gate+up+SiLU BF16-TC (M=16, 32) vs FP64 reference
    wf_gu = (rng.standard_normal((1024, 512)) * 0.1).astype(np.float32)
    wq_gu, ws_gu = quantize_mxfp8_np(wf_gu)
    w_dq_gu = dequant_mxfp8(wq_gu, ws_gu).astype(np.float64)
    wt_gu, st_gu = Tensor(wq_gu, device="CUDA").realize(), Tensor(ws_gu, device="CUDA").realize()
    for M_g in (16, 32):
      x_g = (rng.standard_normal((M_g, 512)) * 0.2).astype(np.float32)
      y_g = cuda_mxfp8_gate_up_silu(wt_gu, st_gu, Tensor(x_g, device="CUDA").realize()).realize().numpy()
      gu_r = x_g.astype(np.float64) @ w_dq_gu.T
      g_r, u_r = gu_r[:, :512], gu_r[:, 512:]
      y_r = (g_r / (1.0 + np.exp(-g_r))) * u_r
      cos_gu = float(np.sum(y_g.astype(np.float64) * y_r) / (np.linalg.norm(y_g.astype(np.float64)) * np.linalg.norm(y_r)))
      self.assertGreaterEqual(cos_gu, 0.9999)

    # 4. Parallel 256-thread QSA radix top-k exactness (random, tied, all-zero)
    BUDGET, CR, IDX_H, IDX_HD, MAX_BLKS = 2048, 32, 4, 128, 512
    BLOCK_TOPK = BUDGET // CR
    for mode in ("random", "tied", "zeros"):
      k_np = rng.standard_normal((4, MAX_BLKS, IDX_HD)).astype(np.float16)
      if mode == "tied":
        k_np[:, 10:150, :] = k_np[:, 10:11, :]
      k_t = Tensor(k_np, dtype=dtypes.half, device="CUDA").realize()
      iq_np = np.zeros((4, 4, IDX_H, IDX_HD), dtype=np.float32) if mode == "zeros" else (rng.standard_normal((4, 4, IDX_H, IDX_HD)) * 0.5).astype(np.float32)
      meta_np = np.array([[256 * CR - 4, 4, s, 0] for s in range(4)], dtype=np.int32)
      sc_buf = Tensor.empty((16, MAX_BLKS), dtype=dtypes.float32, device="CUDA").realize()
      sb_t, sm_t = cuda_qsa_indexer_topk(
        Tensor(iq_np, device="CUDA").realize(), k_t, Tensor(meta_np, dtype=dtypes.int32, device="CUDA").realize(),
        indexer_budget=BUDGET, compress_ratio=CR, idx_n_heads=IDX_H, idx_head_dim=IDX_HD,
        idx_scores_buf=sc_buf, batch_meta=True,
      )
      Tensor.realize(sb_t, sm_t, sc_buf)
      sb, sm, sc_g = sb_t.numpy(), sm_t.numpy(), sc_buf.numpy()
      for bt in (0, 7, 15):
        r, ti = bt // 4, bt % 4
        nb = (int(meta_np[r, 0]) + ti + 1) // CR
        sc = np.maximum(0.0, sc_g[bt, :nb])
        u = np.where(sc <= 0.0, np.uint32(0), sc.view(np.uint32))
        ref_blks = np.sort(np.lexsort((np.arange(nb), -u.astype(np.int64)))[:BLOCK_TOPK]).astype(np.int32)
        np.testing.assert_array_equal(np.sort(sb[bt, :sm[bt, 0]]), ref_blks)

    # 5. Deferred fused GDN commit 0-ULP parity across 5 steps (reset, permutation, drop, re-add, flush)
    B_MAX, TV_g, H_K, H_V = 4, 4, 4, 8
    CONV_D = H_K * 256 + H_V * 128
    V_D = H_V * 128
    TOT_D = CONV_D + V_D + 2 * H_V
    C_STR = H_K * 128 + H_V * 128 + 2 * H_V
    neg_a = Tensor(-np.exp(rng.standard_normal(H_V).astype(np.float32) * 0.5), device="CUDA").realize()
    dt_b = Tensor(rng.standard_normal(H_V).astype(np.float32) * 0.2, device="CUDA").realize()
    st0 = (rng.standard_normal((B_MAX, H_V, 128, 128)) * 0.1).astype(np.float32)
    st_r, st_d = Tensor(st0.copy(), device="CUDA").realize(), Tensor(st0.copy(), device="CUDA").realize()
    sc_r = Tensor.zeros((B_MAX, TV_g, C_STR), dtype=dtypes.float32, device="CUDA").realize()
    sc_d = Tensor.zeros((B_MAX, 2, TV_g, C_STR), dtype=dtypes.float32, device="CUDA").realize()
    pending: dict[int, tuple[int, int, int, int]] = {}
    cur_bk = 0
    for sids, sps, nkeeps in (
      ([0, 1, 2, 3], [0, 10, 20, 30], [3, 2, 4, 1]),
      ([2, 0, 3, 1], [24, 3, 31, 12], [1, 4, 2, 3]),
      ([0, 2], [7, 25], [2, 3]),
      ([3, 1, 0, 2], [33, 15, 9, 28], [3, 1, 2, 4]),
    ):
      B_s = len(sids)
      c_t = Tensor((rng.standard_normal((B_s, TV_g, CONV_D)) * 0.2).astype(np.float32), device="CUDA").realize()
      f_t = Tensor((rng.standard_normal((B_s, TV_g, TOT_D)) * 0.2).astype(np.float32), device="CUDA").realize()
      m_t = Tensor(np.array([[sps[r], TV_g, sids[r], 0] for r in range(B_s)], dtype=np.int32), dtype=dtypes.int32, device="CUDA").realize()
      o_r, sc_r = cuda_gdn_recurrence_verify_ro(c_t, f_t, f_t, neg_a, dt_b, st_r, sc_r, m_t, H_K, H_V, TOT_D, CONV_D + V_D, CONV_D + V_D + H_V)
      Tensor.realize(o_r, sc_r)
      cm_r = Tensor(np.array([[sps[r], nkeeps[r], sids[r], 0] for r in range(B_s)], dtype=np.int32), dtype=dtypes.int32, device="CUDA").realize()
      st_r = cuda_gdn_recurrence_commit(st_r, sc_r, cm_r, H_K, H_V).realize()

      if any(s not in set(sids) for s in pending):
        its = sorted(pending.items())
        cm_f = np.array([[v[0], v[1], s, (v[2] & 0xFFFF) | ((v[3] & 1) << 16)] for s, v in its], dtype=np.int32)
        st_d = cuda_gdn_recurrence_commit(st_d, sc_d, Tensor(cm_f, dtype=dtypes.int32, device="CUDA").realize(), H_K, H_V).realize()
        pending.clear()
      gp = np.zeros((B_s, 4), dtype=np.int32)
      for r, sid in enumerate(sids):
        if sid in pending:
          pa, pnk, pr, pbk = pending[sid]
          gp[r] = (pa, pnk, pr, (pbk & 1) | ((cur_bk & 1) << 1))
        else:
          gp[r] = (-1, 0, 0, (cur_bk & 1) << 1)
      o_d, sc_d, st_d = cuda_gdn_recurrence_verify_ro_fused(
        c_t, f_t, f_t, neg_a, dt_b, st_d, sc_d, m_t, Tensor(gp, dtype=dtypes.int32, device="CUDA").realize(),
        H_K, H_V, TOT_D, CONV_D + V_D, CONV_D + V_D + H_V,
      )
      Tensor.realize(o_d, sc_d, st_d)
      for sid in sids:
        pending.pop(sid, None)
      for r, sid in enumerate(sids):
        pending[sid] = (sps[r], nkeeps[r], r, cur_bk)
      cur_bk = 1 - cur_bk
      np.testing.assert_array_equal(o_d.numpy(), o_r.numpy())
    its = sorted(pending.items())
    cm_f = np.array([[v[0], v[1], s, (v[2] & 0xFFFF) | ((v[3] & 1) << 16)] for s, v in its], dtype=np.int32)
    st_d = cuda_gdn_recurrence_commit(st_d, sc_d, Tensor(cm_f, dtype=dtypes.int32, device="CUDA").realize(), H_K, H_V).realize()
    np.testing.assert_array_equal(st_d.numpy(), st_r.numpy())

    # 6. NVFP4 W4A16 BF16-TC draft LM head parity (even & odd O, M=12 & M=28)
    for O_n, I_n in ((131, 512), (2048, 512)):
      wn = Tensor(rng.integers(0, 256, size=(1, O_n, I_n // 2), dtype=np.uint8), device="CUDA").realize()
      sn = Tensor(rng.integers(32, 96, size=(1, O_n, I_n // 16), dtype=np.uint8), device="CUDA").realize()
      s2n = Tensor(np.array([0.015], dtype=np.float32), device="CUDA").realize()
      for M_n in (12, 28):
        xn = Tensor((rng.standard_normal((M_n, I_n)) * 0.2).astype(np.float32), device="CUDA").realize()
        ytc = cuda_nvfp4_smallm_bf16tc_gemm(wn, sn, s2n, xn).realize().numpy()
        yref = cuda_nvfp4_smallm_gemm(wn, sn, s2n, xn).realize().numpy()
        cos_n = float(np.dot(ytc.ravel(), yref.ravel()) / (np.linalg.norm(ytc) * np.linalg.norm(yref)))
        self.assertGreaterEqual(cos_n, 0.9999)

  def test_08_audit_fixes_and_memory_guards(self):
    rng = np.random.default_rng(202612058)

    # 1. Low positive temperature (0 < temp <= 1e-6 -> inv_t=0.0 greedy draft) must report delta q (1, 0, ...)
    #    so Leviathan verification stays lossless on 16 tied candidates.
    V_t, depth_t = 4096, 3
    logits_tie = np.full((depth_t, V_t), -50.0, dtype=np.float32)
    tied_ids = np.arange(16, dtype=np.int32)
    logits_tie[:, tied_ids] = 1.0
    g_zero = np.zeros((depth_t, 256), dtype=np.float32)
    pred_zero = np.zeros((V_t, 256), dtype=np.uint16)
    succ_zero = np.zeros((V_t, 256), dtype=np.uint16)
    keys_low_t = np.array([[123, 0, 0, 1]], dtype=np.int32)  # inv_t = 0.0 (same as 0 < temp <= 1e-6)
    walks_t, ch_t, cids_t, cprobs_t = cuda_dflash2_top16_select(
      Tensor(logits_tie, device="CUDA").realize(),
      Tensor(g_zero, device="CUDA").realize(),
      Tensor(np.array([7], dtype=np.int32), device="CUDA").realize(),
      Tensor(pred_zero, dtype=dtypes.uint16, device="CUDA").bitcast(dtypes.bfloat16).realize(),
      Tensor(succ_zero, dtype=dtypes.uint16, device="CUDA").bitcast(dtypes.bfloat16).realize(),
      Tensor(keys_low_t, dtype=dtypes.int32, device="CUDA").realize(),
      vocab_size=V_t, cap=0.0, depth=depth_t,
    )
    Tensor.realize(walks_t, ch_t, cids_t, cprobs_t)
    w_np, ch_np, ci_np, cp_np = walks_t.numpy(), ch_t.numpy(), cids_t.numpy(), cprobs_t.numpy()
    self.assertAlmostEqual(float(ch_np[0, 1]), 1.0, places=6)
    self.assertAlmostEqual(float(np.sum(cp_np[0, 0])), 1.0, places=6)
    self.assertEqual(int(np.count_nonzero(cp_np[0, 0] > 0.0)), 1)
    d_tok = int(w_np[0, 1])
    best_pos = int(np.flatnonzero(ci_np[0, 0] == d_tok)[0])
    self.assertAlmostEqual(float(cp_np[0, 0, best_pos]), 1.0, places=6)

    # End-to-end drafter->verifier boundary across 4,096 draws against uniform 1/16 target
    p_unif = np.full((16,), 1.0 / 16.0, dtype=np.float64)
    counts = np.zeros((16,), dtype=np.int64)
    for _ in range(4096):
      _, out_tok = _leviathan_accept_or_resample(
        ci_np[0, 0], p_unif, d_tok, float(ch_np[0, 1]), ci_np[0, 0], cp_np[0, 0], rng,
      )
      counts[int(np.flatnonzero(ci_np[0, 0] == out_tok)[0])] += 1
    self.assertTrue(np.all(counts > 0), f"All 16 tied tokens must appear, got counts={counts}")
    self.assertLess(float(np.max(np.abs(counts / 4096.0 - 1.0 / 16.0))), 0.025)

    # 2. CLI generate_dflash2() tail fallback when remaining context < 4 (max_context=16, prompt=13, max_new_tokens=3/5)
    class _FakeDF:
      block_size = 8
      depth = 7
      _draft_states: dict[int, object] = {}
      _draft_states_short: dict[tuple[int, int], object] = {}
      _ingest_blk_graph = type("_G", (), {"num_nodes": 0, "is_captured": False, "num_stripped_nodes": 0})()
      def draft_blocks(self, *_a, **_kw):
        raise AssertionError("DFlash2 draft_blocks must not run when anchor + 4 > max_context")

    m_tail = object.__new__(Qwen4TinygradModel)
    m_tail.cfg = Qwen4Config(max_context=16)
    m_tail.t_v = 8
    m_tail.dflash2 = _FakeDF()
    m_tail.use_cuda_graph = False
    m_tail._dflash2_verify_runners = {}
    m_tail._gdn_commit_graphs = {}
    m_tail._gdn_step_caches = {}
    m_tail._gdn_pending = {}
    m_tail.ple_storage = None
    m_tail.seq_positions = [0]
    m_tail.seq_pos = 0
    m_tail._mtp_slots = [0]
    m_tail._mtp_active_slots = [False]
    m_tail._dflash2_active_slots = [False]

    def _fake_reset(bs: int = 1):
      m_tail.seq_positions = [0] * bs
      m_tail.seq_pos = 0

    def _fake_prefill(slot: int, toks: list[int], reset_slot: bool = True, sync_dflash2: bool = True):
      m_tail.seq_positions[slot] = len(toks)
      m_tail.seq_pos = len(toks)
      lg = np.full((1, 32), -10.0, dtype=np.float32)
      lg[0, 20] = 10.0
      return Tensor(lg, device="CPU")

    def _fake_decode(slot: int, tok: int, return_logits: bool = False):
      assert m_tail.seq_positions[slot] < m_tail.cfg.max_context
      m_tail.seq_positions[slot] += 1
      m_tail.seq_pos = m_tail.seq_positions[slot]
      return tok + 1, None

    m_tail.reset = _fake_reset
    m_tail.prefill_slot = _fake_prefill
    m_tail.decode_slot_step = _fake_decode
    m_tail.flush_pending_gdn_commit = lambda sync=False: None

    res3 = Qwen4TinygradModel.generate_dflash2(m_tail, list(range(13)), max_new_tokens=3, stop_ids={99})
    self.assertEqual(res3["tokens"], [20, 21, 22])
    self.assertEqual(res3["decode_steps"], 2)
    res5 = Qwen4TinygradModel.generate_dflash2(m_tail, list(range(13)), max_new_tokens=5, stop_ids={99})
    self.assertEqual(res5["tokens"], [20, 21, 22, 23])
    self.assertEqual(m_tail.seq_positions[0], 16)

    # 3. PLEStorage host-RAM-aligned max_entries & tracemalloc budget check
    class _DummyReader:
      o_direct = False
      align = 4096
      def close(self) -> None:
        pass

    budget = 1 * 1024 * 1024  # 1 MiB
    ple_st = PLEStorage(fmt="mxfp8", row_dim=128, row_bytes=132, total_rows=50000, max_cache_bytes=budget, flat_reader=_DummyReader())
    self.assertEqual(ple_st.max_entries, budget // (132 + PLE_CACHE_ENTRY_OVERHEAD_BYTES))
    payload = b"\x5a" * 132
    tracemalloc.start()
    try:
      _, _ = tracemalloc.get_traced_memory()
      for rid in range(ple_st.max_entries + 1000):
        ple_st._cache_put(rid, bytes(payload))
      cur_b, _ = tracemalloc.get_traced_memory()
    finally:
      tracemalloc.stop()
      ple_st.close()
    self.assertLessEqual(cur_b, int(budget * 1.25), f"PLE cache traced memory {cur_b} exceeded budget {budget}")

  def test_09_tree_kernels_fp64_parity(self):
    rng = np.random.default_rng(202612061)

    def _build_tree_meta(parents: list[int]) -> tuple[np.ndarray, list[list[int]]]:
      tmeta = np.zeros((8, 4), dtype=np.int32)
      paths: list[list[int]] = []
      for t in range(8):
        p = int(parents[t])
        assert (t == 0 and p == -1) or (0 <= p < t)
        path = [0] if t == 0 else [*paths[p], t]
        paths.append(path)
        mask = 0
        pack = 0
        for d, nd in enumerate(path):
          mask |= (1 << nd)
          pack |= ((nd & 7) << (3 * d))
        tmeta[t, 0] = p
        tmeta[t, 1] = len(path) - 1
        tmeta[t, 2] = mask
        tmeta[t, 3] = pack
      return tmeta, paths

    # 1. cuda_dflash2_top16_tree_select vs FP64 reference greedy expansion
    S_t, V_t, rank_t = 2, 4096, 256
    logits_np = (rng.standard_normal((S_t * 7, V_t)) * 0.4).astype(np.float32)
    g_np = (rng.standard_normal((S_t * 7, rank_t)) * 0.3).astype(np.float32)
    pred_f32 = (rng.standard_normal((V_t, rank_t)) * 0.25).astype(np.float32)
    succ_f32 = (rng.standard_normal((V_t, rank_t)) * 0.25).astype(np.float32)
    pred_f64 = _bf16_round_f64(pred_f32)
    succ_f64 = _bf16_round_f64(succ_f32)
    pred_t = Tensor(_f32_to_bf16_u16(pred_f32), dtype=dtypes.uint16, device="CUDA").bitcast(dtypes.bfloat16).realize()
    succ_t = Tensor(_f32_to_bf16_u16(succ_f32), dtype=dtypes.uint16, device="CUDA").bitcast(dtypes.bfloat16).realize()
    anc_np = np.array([42, 137], dtype=np.int32)
    for tree_temp in (1.0, 0.6):
      inv_t_bits = int(np.array([1.0 / tree_temp], dtype=np.float32).view(np.int32)[0])
      keys_np = np.array([[11, 22, inv_t_bits, 0, 0, 0, 0], [33, 44, inv_t_bits, 0, 0, 0, 0]], dtype=np.int32)
      tt_t, tm_t, *_ = cuda_dflash2_top16_tree_select(
        Tensor(logits_np, device="CUDA").realize(),
        Tensor(g_np, device="CUDA").realize(),
        Tensor(anc_np, dtype=dtypes.int32, device="CUDA").realize(),
        pred_t, succ_t,
        Tensor(keys_np, dtype=dtypes.int32, device="CUDA").realize(),
        vocab_size=V_t, cap=0.0,
      )
      Tensor.realize(tt_t, tm_t)
      tt_got, tm_got = tt_t.numpy(), tm_t.numpy()
      for s in range(S_t):
        cand_lp_ref = np.full((7, 16), -np.inf, dtype=np.float64)
        cand_tok_ref = np.zeros((7, 16), dtype=np.int32)
        cand_used_ref = np.zeros((7, 16), dtype=bool)
        node_tok = [int(anc_np[s])]
        node_par = [-1]
        node_dep = [0]
        node_msk = [1]
        node_pck = [0]
        node_lp = [0.0]
        for step in range(7):
          d_cur = node_dep[step]
          r_idx = s * 7 + d_cur
          row_l = logits_np[r_idx]
          top16 = np.lexsort((np.arange(V_t), -row_l))[:16]
          pg = pred_f64[node_tok[step]] * g_np[r_idx].astype(np.float64)
          sc = (row_l[top16].astype(np.float64) + succ_f64[top16] @ pg) * (1.0 / tree_temp)
          mx = float(np.max(sc))
          z = float(np.sum(np.exp(sc - mx)))
          cand_lp_ref[step] = node_lp[step] + (sc - mx) - np.log(z)
          cand_tok_ref[step] = top16
          best_lp, best_u, best_c = -np.inf, 1024, 1024
          for u in range(step + 1):
            for c in range(16):
              if not cand_used_ref[u, c]:
                lp = float(cand_lp_ref[u, c])
                if lp > best_lp or (lp == best_lp and (c < best_c or (c == best_c and u < best_u))):
                  best_lp, best_u, best_c = lp, u, c
          cand_used_ref[best_u, best_c] = True
          nk = step + 1
          nd = node_dep[best_u] + 1
          node_tok.append(int(cand_tok_ref[best_u, best_c]))
          node_par.append(best_u)
          node_dep.append(nd)
          node_msk.append(node_msk[best_u] | (1 << nk))
          node_pck.append(node_pck[best_u] | (nk << (3 * nd)))
          node_lp.append(best_lp)
        np.testing.assert_array_equal(tt_got[s], np.array(node_tok, dtype=np.int32))
        np.testing.assert_array_equal(tm_got[s, :, 0], np.array(node_par, dtype=np.int32))
        np.testing.assert_array_equal(tm_got[s, :, 1], np.array(node_dep, dtype=np.int32))
        np.testing.assert_array_equal(tm_got[s, :, 2], np.array(node_msk, dtype=np.int32))
        np.testing.assert_array_equal(tm_got[s, :, 3], np.array(node_pck, dtype=np.int32))

    # Build two distinct non-linear topological trees for conv1d, GDN, and QSA tests
    pars_batch = [
      [-1, 0, 0, 1, 2, 2, 4, 5],  # path [0, 2, 5] -> last_node=5
      [-1, 0, 1, 0, 3, 1, 4, 6],  # path [0, 3, 4, 6, 7] -> last_node=7
    ]
    tm0, paths0 = _build_tree_meta(pars_batch[0])
    tm1, paths1 = _build_tree_meta(pars_batch[1])
    tmeta_b2 = np.stack([tm0, tm1], axis=0)
    paths_b2 = [paths0, paths1]
    tmeta_b2_t = Tensor(tmeta_b2, dtype=dtypes.int32, device="CUDA").realize()

    # 2. cuda_causal_conv1d_silu_verify_tree (D=1 and D=3, B=2, 2 chained steps with prev_t > 0)
    K_c, C_c = 4, 256
    for D_c in (1, 3):
      s_len = (K_c - 1) * D_c
      w_conv = (rng.standard_normal((C_c, K_c)) * 0.25).astype(np.float32)
      st0_conv = (rng.standard_normal((2 * 8, s_len, C_c)) * 0.2).astype(np.float32)
      st_gpu = Tensor(st0_conv.copy(), device="CUDA").realize()
      w_gpu = Tensor(w_conv, device="CUDA").realize()
      base_hist = [st0_conv[r].astype(np.float64).copy() for r in range(2)]

      for step_i, (sp_list, prev_nodes, wins) in enumerate((
        ([10, 14], [0, 0], ([0, 2, 5], paths1[7])),
        ([13, 18], [5, 7], ([0, 1, 3], [0, 3, 4])),
      )):
        x_np = (rng.standard_normal((2, 8, C_c + 16)) * 0.3).astype(np.float32)
        meta_c = np.array([[sp_list[r], 8, r, prev_nodes[r]] for r in range(2)], dtype=np.int32)
        out_c, st_gpu = cuda_causal_conv1d_silu_verify_tree(
          Tensor(x_np, device="CUDA").realize(), w_gpu, st_gpu,
          Tensor(meta_c, dtype=dtypes.int32, device="CUDA").realize(), tmeta_b2_t,
          max_batch=2, dilation=D_c, x_stride=C_c + 16, state_t_v=8,
        )
        Tensor.realize(out_c, st_gpu)
        out_np = out_c.numpy()
        wf64 = w_conv.astype(np.float64)
        for r in range(2):
          next_hist = None
          for t in range(8):
            st_cur = base_hist[r].copy()
            y_ref = None
            for nd in paths_b2[r][t]:
              xv = x_np[r, nd, :C_c].astype(np.float64)
              acc = wf64[:, K_c - 1] * xv
              for j in range(K_c - 1):
                lag = (K_c - 1 - j) * D_c
                acc += wf64[:, j] * st_cur[s_len - lag]
              y_ref = acc / (1.0 + np.exp(-acc))
              st_cur = np.concatenate([st_cur[1:], xv[None, :]], axis=0)
              if nd == wins[r][-1]:
                next_hist = st_cur.copy()
            np.testing.assert_allclose(out_np[r, t], y_ref, rtol=1e-4, atol=1e-4, err_msg=f"conv D={D_c} step={step_i} r={r} t={t}")
          assert next_hist is not None
          base_hist[r] = next_hist

    # 3. cuda_gdn_recurrence_verify_ro_fused_tree + 5-col cuda_gdn_recurrence_commit (B=2, H_K=4, H_V=8)
    h_k_g, h_v_g = 4, 8
    conv_dg = h_k_g * 256 + h_v_g * 128
    v_dg = h_v_g * 128
    tot_dg = conv_dg + v_dg + 2 * h_v_g
    cstr_g = h_k_g * 128 + h_v_g * 128 + 2 * h_v_g
    na_g = (-np.exp(rng.uniform(-2.5, -0.5, (h_v_g,)))).astype(np.float32)
    dt_g = rng.uniform(-0.4, 0.4, (h_v_g,)).astype(np.float32)
    st_g_init = (rng.standard_normal((2, h_v_g, 128, 128)) * 0.1).astype(np.float32)
    st_g_t = Tensor(st_g_init.copy(), device="CUDA").realize()
    sc_g_t = Tensor.zeros((2, 2, 8, cstr_g), dtype=dtypes.float32, device="CUDA").realize()
    na_gt, dt_gt = Tensor(na_g, device="CUDA").realize(), Tensor(dt_g, device="CUDA").realize()
    ref_st_g = [st_g_init[r].astype(np.float64).copy() for r in range(2)]

    win_s1 = ([0, 2, 5], paths1[7])
    pack_s1 = [sum((nd & 7) << (3 * k) for k, nd in enumerate(w)) for w in win_s1]
    c_g1 = (rng.standard_normal((2, 8, conv_dg)) * 0.2).astype(np.float32)
    f_g1 = (rng.standard_normal((2, 8, tot_dg)) * 0.25).astype(np.float32)
    m_g1 = Tensor(np.array([[10, 8, 0, 0], [20, 8, 1, 0]], dtype=np.int32), dtype=dtypes.int32, device="CUDA").realize()
    gp_g1 = Tensor(np.array([[-1, 0, 0, 0, -1], [-1, 0, 0, 0, -1]], dtype=np.int32), dtype=dtypes.int32, device="CUDA").realize()
    o_g1, sc_g_t, st_g_t = cuda_gdn_recurrence_verify_ro_fused_tree(
      Tensor(c_g1, device="CUDA").realize(), Tensor(f_g1, device="CUDA").realize(), Tensor(f_g1, device="CUDA").realize(),
      na_gt, dt_gt, st_g_t, sc_g_t, m_g1, gp_g1, tmeta_b2_t,
      h_k=h_k_g, h_v=h_v_g, ba_stride=tot_dg, b_offset=conv_dg + v_dg, a_offset=conv_dg + v_dg + h_v_g,
    )
    Tensor.realize(o_g1, sc_g_t, st_g_t)
    o_g1_np = o_g1.numpy()
    for r in range(2):
      st_next = None
      for t in range(8):
        cur_s = ref_st_g[r].copy()
        ot_ref = None
        for nd in paths_b2[r][t]:
          ot_ref, cur_s = tmtp._gdn_step_fp64(
            c_g1[r, nd], f_g1[r, nd, conv_dg + v_dg : conv_dg + v_dg + h_v_g],
            f_g1[r, nd, conv_dg + v_dg + h_v_g : tot_dg], na_g, dt_g, cur_s, h_k_g, h_v_g,
          )
        np.testing.assert_allclose(o_g1_np[r, t], ot_ref, rtol=3e-4, atol=3e-4)
        if t == win_s1[r][-1]:
          st_next = cur_s.copy()
      assert st_next is not None
      ref_st_g[r] = st_next

    # Step 2: deferred fused path commit (from bank 0 into bank 1) + standalone 5-col commit
    win_s2 = ([0, 1, 3], [0, 3, 4])
    pack_s2 = [sum((nd & 7) << (3 * k) for k, nd in enumerate(w)) for w in win_s2]
    c_g2 = (rng.standard_normal((2, 8, conv_dg)) * 0.2).astype(np.float32)
    f_g2 = (rng.standard_normal((2, 8, tot_dg)) * 0.25).astype(np.float32)
    m_g2 = Tensor(np.array([[13, 8, 0, 5], [24, 8, 1, 7]], dtype=np.int32), dtype=dtypes.int32, device="CUDA").realize()
    gp_g2 = Tensor(np.array([
      [10, len(win_s1[0]), 0, (0 & 1) | (1 << 1), pack_s1[0]],
      [20, len(win_s1[1]), 1, (0 & 1) | (1 << 1), pack_s1[1]],
    ], dtype=np.int32), dtype=dtypes.int32, device="CUDA").realize()
    o_g2, sc_g_t, st_g_t = cuda_gdn_recurrence_verify_ro_fused_tree(
      Tensor(c_g2, device="CUDA").realize(), Tensor(f_g2, device="CUDA").realize(), Tensor(f_g2, device="CUDA").realize(),
      na_gt, dt_gt, st_g_t, sc_g_t, m_g2, gp_g2, tmeta_b2_t,
      h_k=h_k_g, h_v=h_v_g, ba_stride=tot_dg, b_offset=conv_dg + v_dg, a_offset=conv_dg + v_dg + h_v_g,
    )
    Tensor.realize(o_g2, sc_g_t, st_g_t)
    cm_g2 = Tensor(np.array([
      [13, len(win_s2[0]), 0, (0 & 0xFFFF) | (1 << 16), pack_s2[0]],
      [24, len(win_s2[1]), 1, (1 & 0xFFFF) | (1 << 16), pack_s2[1]],
    ], dtype=np.int32), dtype=dtypes.int32, device="CUDA").realize()
    st_g_t = cuda_gdn_recurrence_commit(st_g_t, sc_g_t, cm_g2, h_k=h_k_g, h_v=h_v_g).realize()
    o_g2_np, st_g_np = o_g2.numpy(), st_g_t.numpy()
    for r in range(2):
      st_next = None
      for t in range(8):
        cur_s = ref_st_g[r].copy()
        ot_ref = None
        for nd in paths_b2[r][t]:
          ot_ref, cur_s = tmtp._gdn_step_fp64(
            c_g2[r, nd], f_g2[r, nd, conv_dg + v_dg : conv_dg + v_dg + h_v_g],
            f_g2[r, nd, conv_dg + v_dg + h_v_g : tot_dg], na_g, dt_g, cur_s, h_k_g, h_v_g,
          )
        np.testing.assert_allclose(o_g2_np[r, t], ot_ref, rtol=3e-4, atol=3e-4)
        if t == win_s2[r][-1]:
          st_next = cur_s.copy()
      assert st_next is not None
      np.testing.assert_allclose(st_g_np[r], st_next, rtol=3e-4, atol=3e-4)

    # 4. QSA tree verify + tree commit (BOTH fp16 and nvfp4 KV, B=2 crossing BUDGET=16 & CR=4, plus taps commit)
    H_Q, H_KV, HD, ROPE_D = 16, 2, 256, 64
    IDX_H, IDX_HD, CR_q, BUDGET_q, MAX_CTX_q = 4, 128, 4, 16, 64
    MAX_BLKS_q = MAX_CTX_q // CR_q
    RING_q = MAX_CTX_q
    TOT_QKVI = H_Q * 2 * HD + H_KV * HD * 2 + (IDX_H + 1) * IDX_HD
    qn_t = Tensor((rng.standard_normal((HD,)) * 0.1 + 1.0).astype(np.float32), device="CUDA").realize()
    kn_t = Tensor((rng.standard_normal((HD,)) * 0.1 + 1.0).astype(np.float32), device="CUDA").realize()
    iqn_t = Tensor((rng.standard_normal((IDX_HD,)) * 0.1 + 1.0).astype(np.float32), device="CUDA").realize()
    ikn_t = Tensor((rng.standard_normal((IDX_HD,)) * 0.1 + 1.0).astype(np.float32), device="CUDA").realize()
    pos_r = np.arange(MAX_CTX_q, dtype=np.float64)
    inv_r = np.exp(-2.0 * np.arange(ROPE_D // 2, dtype=np.float64) * (np.log(10000.0) / ROPE_D))
    ang_r = np.outer(pos_r, inv_r)
    rc_base = np.concatenate([np.cos(ang_r), np.cos(ang_r)], axis=-1).astype(np.float32)
    rs_base = np.concatenate([np.sin(ang_r), np.sin(ang_r)], axis=-1).astype(np.float32)
    rc_t = Tensor(np.stack([rc_base, np.roll(rc_base, 1, axis=0)], axis=0), device="CUDA").realize()
    rs_t = Tensor(np.stack([rs_base, np.roll(rs_base, 1, axis=0)], axis=0), device="CUDA").realize()

    SP_Q = 15  # sp % CR == 3, crosses BUDGET=16 at dep >= 1 and CR=4 block boundary!
    qkvi_pf = (rng.standard_normal((2, SP_Q, TOT_QKVI)) * 0.2).astype(np.float32)
    qkvi_tr = (rng.standard_normal((2, 8, TOT_QKVI)) * 0.2).astype(np.float32)
    qkvi_post = (rng.standard_normal((2, 1, TOT_QKVI)) * 0.2).astype(np.float32)

    for kv_fmt in ("fp16", "nvfp4"):
      is_fp4 = (kv_fmt == "nvfp4")

      def _alloc_qsa_state(b_n: int):
        if is_fp4:
          kk = Tensor.zeros((b_n, H_KV, MAX_CTX_q, HD // 2), dtype=dtypes.uint8, device="CUDA").realize()
          kv = Tensor.zeros((b_n, H_KV, MAX_CTX_q, HD // 2), dtype=dtypes.uint8, device="CUDA").realize()
          ks = Tensor.zeros((b_n, H_KV, MAX_CTX_q, HD // 16), dtype=dtypes.uint8, device="CUDA").realize()
          vs = Tensor.zeros((b_n, H_KV, MAX_CTX_q, HD // 16), dtype=dtypes.uint8, device="CUDA").realize()
        else:
          kk = Tensor.zeros((b_n, H_KV, MAX_CTX_q, HD), dtype=dtypes.float16, device="CUDA").realize()
          kv = Tensor.zeros((b_n, H_KV, MAX_CTX_q, HD), dtype=dtypes.float16, device="CUDA").realize()
          ks = vs = None
        ir = Tensor.zeros((b_n, RING_q, IDX_HD), dtype=dtypes.float16, device="CUDA").realize()
        ib = Tensor.zeros((b_n, MAX_BLKS_q, IDX_HD), dtype=dtypes.float16, device="CUDA").realize()
        return kk, kv, ks, vs, ir, ib

      def _qsa_lin_step(kk, kv, ks, vs, ir, ib, inp_t, sp_v: int, n_tok: int, slot_v: int):
        if n_tok == 1 and inp_t.shape[0] == 1:
          pb_t = Tensor(np.array([sp_v, 1, slot_v], dtype=np.int32), dtype=dtypes.int32, device="CUDA").realize()
          use_sl, bm = True, False
        else:
          pb_t = Tensor(np.array([[sp_v, n_tok, slot_v, 0]], dtype=np.int32), dtype=dtypes.int32, device="CUDA").realize()
          use_sl, bm = False, True
        if is_fp4:
          q_o, g_o, iq_o, kk, kv, ir, ks, vs = cuda_qsa_prep_and_cache_update_fused_nvfp4(
            inp_t, qn_t, kn_t, iqn_t, rc_t, rs_t, kk, kv, ir, ks, vs, pb_t,
            H_Q, H_KV, HD, ROPE_D, IDX_H, IDX_HD, use_slot_id=use_sl, batch_meta=bm,
          )
        else:
          q_o, g_o, iq_o, kk, kv, ir = cuda_qsa_prep_and_cache_update_fused(
            inp_t, qn_t, kn_t, iqn_t, rc_t, rs_t, kk, kv, ir, pb_t,
            H_Q, H_KV, HD, ROPE_D, IDX_H, IDX_HD, use_slot_id=use_sl, batch_meta=bm,
          )
        ib = cuda_qsa_update_idx_blocks(
          ir, ib, ikn_t, rc_t, rs_t, pb_t, T=n_tok, compress_ratio=CR_q, idx_head_dim=IDX_HD,
          rope_dim=ROPE_D, use_slot_id=use_sl, batch_meta=bm,
        )
        sb, sm = cuda_qsa_indexer_topk(iq_o, ib, pb_t, BUDGET_q, CR_q, IDX_H, IDX_HD, use_slot_id=use_sl, batch_meta=bm)
        ao = cuda_qsa_flash_attn(
          q_o, g_o, kk, kv, sb, sm, pb_t, H_Q, H_KV, HD, CR_q, BUDGET_q // CR_q,
          use_slot_id=use_sl, batch_meta=bm, kv_k_scales=ks, kv_v_scales=vs,
        )
        Tensor.realize(ao, kk, kv, ir, ib)
        return ao.numpy(), kk, kv, ks, vs, ir, ib

      # Verify every (r, t) tree node against sequential single-token QSA along its exact ancestor path
      for r in range(2):
        for t in range(8):
          l_kk, l_kv, l_ks, l_vs, l_ir, l_ib = _alloc_qsa_state(2)
          _, l_kk, l_kv, l_ks, l_vs, l_ir, l_ib = _qsa_lin_step(
            l_kk, l_kv, l_ks, l_vs, l_ir, l_ib, Tensor(qkvi_pf[r : r + 1], device="CUDA").realize(), 0, SP_Q, r,
          )
          ao_node = None
          for d_i, nd in enumerate(paths_b2[r][t]):
            ao_node, l_kk, l_kv, l_ks, l_vs, l_ir, l_ib = _qsa_lin_step(
              l_kk, l_kv, l_ks, l_vs, l_ir, l_ib,
              Tensor(qkvi_tr[r : r + 1, nd : nd + 1].copy(), device="CUDA").realize(),
              SP_Q + d_i, 1, r,
            )
          if t == 0:
            # Reuse prefix setup later for post-commit test by checking full B=2 tree in one shot
            pass
          # Store linear reference per (r, t)
          if r == 0 and t == 0:
            lin_node_refs = np.zeros((2, 8, H_Q * HD), dtype=np.float32)
          lin_node_refs[r, t] = ao_node[0, 0]

      t_kk, t_kv, t_ks, t_vs, t_ir, t_ib = _alloc_qsa_state(2)
      for r in range(2):
        _, t_kk, t_kv, t_ks, t_vs, t_ir, t_ib = _qsa_lin_step(
          t_kk, t_kv, t_ks, t_vs, t_ir, t_ib, Tensor(qkvi_pf[r : r + 1], device="CUDA").realize(), 0, SP_Q, r,
        )
      t_ikv = Tensor.zeros((2, 8, IDX_HD), dtype=dtypes.float16, device="CUDA").realize()
      pos_tr = Tensor(np.array([[SP_Q, 8, 0, 0], [SP_Q, 8, 1, 0]], dtype=np.int32), dtype=dtypes.int32, device="CUDA").realize()
      q_tr, g_tr, iq_tr, t_kk, t_kv, t_ikv, t_ks, t_vs = cuda_qsa_prep_and_cache_update_fused_tree(
        Tensor(qkvi_tr, device="CUDA").realize(), qn_t, kn_t, iqn_t, rc_t, rs_t,
        t_kk, t_kv, t_ikv, pos_tr, tmeta_b2_t, H_Q, H_KV, HD, ROPE_D, IDX_H, IDX_HD,
        kv_k_scales=t_ks, kv_v_scales=t_vs,
      )
      sb_tr, sm_tr = cuda_qsa_indexer_topk_tree(
        iq_tr, t_ib, t_ir, t_ikv, ikn_t, rc_t, rs_t, pos_tr, tmeta_b2_t, BUDGET_q, CR_q, IDX_H, IDX_HD, ROPE_D,
      )
      ao_tr = cuda_qsa_flash_attn_tree(
        q_tr, g_tr, t_kk, t_kv, sb_tr, sm_tr, pos_tr, tmeta_b2_t, H_Q, H_KV, HD, CR_q, BUDGET_q // CR_q,
        kv_k_scales=t_ks, kv_v_scales=t_vs,
      )
      Tensor.realize(ao_tr, t_kk, t_kv, t_ikv, *([t_ks, t_vs] if is_fp4 else []))
      np.testing.assert_allclose(
        ao_tr.numpy(), lin_node_refs, rtol=2e-4, atol=2e-4,
        err_msg=f"QSA tree verify {kv_fmt} mismatch vs sequential path replay",
      )

      # Tree commit on both r=0 ([0,2,5]) and r=1 ([0,3,4,6,7]) -> post-commit single-token QSA must match sequential replay!
      nk_tr = [len(w) for w in win_s1]
      cmeta_tr = Tensor(np.array([
        [SP_Q, nk_tr[0], 0, pack_s1[0]],
        [SP_Q, nk_tr[1], 1, pack_s1[1]],
      ], dtype=np.int32), dtype=dtypes.int32, device="CUDA").realize()
      t_kk, t_kv, t_ks, t_vs = cuda_qsa_tree_commit_kv(t_kk, t_kv, cmeta_tr, kv_k_scales=t_ks, kv_v_scales=t_vs)
      t_ir = cuda_qsa_tree_commit_idx_ring(t_ir, t_ikv, cmeta_tr)
      t_ib = cuda_qsa_update_idx_blocks(
        t_ir, t_ib, ikn_t, rc_t, rs_t, cmeta_tr, T=8, compress_ratio=CR_q, idx_head_dim=IDX_HD,
        rope_dim=ROPE_D, batch_meta=True, B_eff=2,
      )
      Tensor.realize(t_kk, t_kv, t_ir, t_ib, *([t_ks, t_vs] if is_fp4 else []))

      for r in range(2):
        l_kk, l_kv, l_ks, l_vs, l_ir, l_ib = _alloc_qsa_state(2)
        _, l_kk, l_kv, l_ks, l_vs, l_ir, l_ib = _qsa_lin_step(
          l_kk, l_kv, l_ks, l_vs, l_ir, l_ib, Tensor(qkvi_pf[r : r + 1], device="CUDA").realize(), 0, SP_Q, r,
        )
        for d_i, nd in enumerate(win_s1[r]):
          _, l_kk, l_kv, l_ks, l_vs, l_ir, l_ib = _qsa_lin_step(
            l_kk, l_kv, l_ks, l_vs, l_ir, l_ib,
            Tensor(qkvi_tr[r : r + 1, nd : nd + 1].copy(), device="CUDA").realize(),
            SP_Q + d_i, 1, r,
          )
        ao_ref_post, l_kk, l_kv, l_ks, l_vs, l_ir, l_ib = _qsa_lin_step(
          l_kk, l_kv, l_ks, l_vs, l_ir, l_ib, Tensor(qkvi_post[r : r + 1], device="CUDA").realize(),
          SP_Q + nk_tr[r], 1, r,
        )
        ao_got_post, t_kk, t_kv, t_ks, t_vs, t_ir, t_ib = _qsa_lin_step(
          t_kk, t_kv, t_ks, t_vs, t_ir, t_ib, Tensor(qkvi_post[r : r + 1], device="CUDA").realize(),
          SP_Q + nk_tr[r], 1, r,
        )
        np.testing.assert_allclose(
          ao_got_post, ao_ref_post, rtol=2e-4, atol=2e-4,
          err_msg=f"QSA post-tree-commit {kv_fmt} slot {r} diverged from sequential replay",
        )

    # Taps tree commit compaction check (for both B=2 non-identity paths)
    taps_src = _f32_to_bf16_u16((rng.standard_normal((2, 8, 5, 2048)) * 0.5).astype(np.float32))
    taps_gpu = Tensor(taps_src.copy(), dtype=dtypes.uint16, device="CUDA").bitcast(dtypes.bfloat16).realize()
    cmeta_taps = Tensor(np.array([[10, len(win_s1[0]), 0, pack_s1[0]], [20, len(win_s1[1]), 1, pack_s1[1]]], dtype=np.int32), dtype=dtypes.int32, device="CUDA").realize()
    taps_after = cuda_taps_tree_commit(taps_gpu, cmeta_taps).bitcast(dtypes.uint16).realize().numpy()
    np.testing.assert_array_equal(taps_after[0, :len(win_s1[0])], taps_src[0, win_s1[0]])
    np.testing.assert_array_equal(taps_after[1, :len(win_s1[1])], taps_src[1, win_s1[1]])

    # 5. batch_tree_row_ids with branching parents and EOS resets (history + internal node)
    eos_t = 999
    mults_p = [23703573157769, 20109073645365, 8052911324071]
    sizes_p = [251] * 16
    offs_p = [i * 251 for i in range(16)]
    toks_tr_p = [
      [12, 34, 56, 78, 999, 91, 102, 113],  # node 4 resets via EOS!
      [21, 43, 65, 87, 109, 121, 133, 145],
    ]
    hists_p = [[1, 2, 3, 4], [5, 999, 8]]
    rids_tree = batch_tree_row_ids(toks_tr_p, pars_batch, hists_p, eos_t, mults_p, sizes_p, offs_p)
    for r in range(2):
      for t in range(8):
        seq = [toks_tr_p[r][nd] for nd in paths_b2[r][t]]
        rids_lin = batch_row_ids([seq], [hists_p[r]], eos_t, mults_p, sizes_p, offs_p)[0, -1]
        np.testing.assert_array_equal(rids_tree[r, t], rids_lin, err_msg=f"PLE tree row_id mismatch r={r} t={t}")

  def _run_4l_tree_suite(self, kv_format: str) -> None:
    rng = np.random.default_rng(202612062)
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
    ple_bin = SCRATCH / f"df2_4l_tree_ple_{kv_format}.bin"
    df_dir = SCRATCH / f"synth_df2_4l_tree_{kv_format}"
    if df_dir.exists():
      shutil.rmtree(df_dir)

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
    ple_st_df = PLEStorage.from_flat_file(ple_bin, total_rows=total_rows, fmt="mxfp8", max_cache_bytes=65536, use_o_direct=True)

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

    _make_synth_dflash2_dir(
      df_dir, rng, n_layers=2, hidden_size=2048, inter_size=6144,
      vocab_size=cfg.vocab_size, target_layer_ids=[0, 1, 2], sliding_window=2048, is_causal=True,
    )
    m_b1 = Qwen4TinygradModel(
      cfg=cfg, embed_tokens_bf16=embed_u16, layers=layers, final_hc=final_hc,
      lm_head_bf16x=lm_bf16x, lm_head_bf16_fallback=None,
      ple_storage=ple_st_b1, ple_meta=ple_meta, device="CUDA",
      use_cuda_graph=True, prefill_chunk_size=8, kv_format=kv_format,
    )
    m_df = Qwen4TinygradModel(
      cfg=cfg, embed_tokens_bf16=embed_u16, layers=layers, final_hc=final_hc,
      lm_head_bf16x=lm_bf16x, lm_head_bf16_fallback=None,
      ple_storage=ple_st_df, ple_meta=ple_meta, device="CUDA",
      use_cuda_graph=True, prefill_chunk_size=8, kv_format=kv_format,
      lm_head_draft_nvfp4=draft_lm_nvfp4, verify_moe_grouped=True, dflash2_t_v=8,
    )
    try:
      m_df.attach_dflash2(df_dir, weight_fmt="mxfp8")
      prompt1 = [11, 27, 45, 88, 123, 210, 305, 412, 501, 619]
      gold1 = m_b1.generate_greedy(prompt1, max_new_tokens=24, stop_ids=set())["tokens"]

      # 1. Eager tree_mode=True B=1 bit-exact vs B=1 baseline (only for fp16 to save time; graph runs both)
      if kv_format == "fp16":
        m_df.use_cuda_graph = False
        res_eager = m_df.generate_dflash2(prompt1, max_new_tokens=20, stop_ids=set(), tree_mode=True)
        self.assertEqual(res_eager["tokens"], gold1[:20], "Eager 4L tree_mode=True must match B=1")
        m_df.use_cuda_graph = True

      # 2. CUDA Graph tree_mode=True B=1 bit-exact vs B=1 baseline crossing indexer_budget=8
      res_tr = m_df.generate_dflash2(prompt1, max_new_tokens=24, stop_ids=set(), tree_mode=True)
      self.assertEqual(res_tr["tokens"], gold1, f"Graph 4L {kv_format} tree_mode=True must match B=1")
      self.assertTrue(res_tr["tree_mode"])
      self.assertTrue(m_df.dflash2._draft_tree_states[(1, 7)][0].is_captured)
      vr_b1 = m_df._dflash2_tree_verify_runners[(1, 8)][0]
      self.assertTrue(vr_b1.is_captured)
      self.assertEqual(len(m_df._gdn_pending), 0)
      self.assertIsNotNone(m_df.dflash2._ev_draft_done)
      if kv_format == "fp16":
        vr_b1.allow_chain_vpre = False
        try:
          res_nochain = m_df.generate_dflash2(prompt1, max_new_tokens=16, stop_ids=set(), tree_mode=True)
        finally:
          vr_b1.allow_chain_vpre = True
        self.assertEqual(res_nochain["tokens"], gold1[:16], "Fallback allow_chain_vpre=False must match B=1")

      # 3. Forced non-diagonal branching tree acceptance ([0,2,5], [0,3,6,7], [0]) + sync_state_slot_to_base handoff
      def _mk_tree_meta_from_parents(pars: list[int]) -> np.ndarray:
        tm_arr = np.zeros((8, 4), dtype=np.int32)
        ps: list[list[int]] = []
        for t in range(8):
          p = int(pars[t])
          path = [0] if t == 0 else [*ps[p], t]
          ps.append(path)
          msk = 0
          pck = 0
          for d, nd in enumerate(path):
            msk |= (1 << nd)
            pck |= ((nd & 7) << (3 * d))
          tm_arr[t] = (p, len(path) - 1, msk, pck)
        return tm_arr

      orig_dt = m_df.dflash2.draft_trees
      pars_forced = [-1, 0, 0, 0, 1, 2, 3, 6]
      tmeta_forced = _mk_tree_meta_from_parents(pars_forced)
      forced_paths = ([0, 2, 5], [0, 3, 6, 7], [0])
      step_f = [0]

      def _forced_draft_trees(slot_ids, pending_toks, anchors, **_kw):
        toks_out, tm_out = orig_dt(slot_ids, pending_toks, anchors, **_kw)
        si = step_f[0]
        step_f[0] += 1
        if si < len(forced_paths):
          tm_out[0] = tmeta_forced
          pos_rel = anchors[0] - len(prompt1)
          path = forced_paths[si]
          for nd in range(1, 8):
            toks_out[0, nd] = (toks_out[0, nd] + 19) % (cfg.vocab_size - 4)
          for d_i in range(1, len(path)):
            g_idx = pos_rel + d_i
            if g_idx < len(gold1):
              toks_out[0, path[d_i]] = gold1[g_idx]
          # Prevent earlier sibling collision on forced branch
          for d_i in range(1, len(path)):
            g_idx = pos_rel + d_i
            if g_idx < len(gold1) and toks_out[0, 1] == gold1[g_idx] and path[d_i] != 1:
              toks_out[0, 1] = (gold1[g_idx] + 37) % (cfg.vocab_size - 4)
        return toks_out, tm_out

      m_df.dflash2.draft_trees = _forced_draft_trees
      try:
        lg_pf_f = m_df.prefill_slot(0, prompt1, reset_slot=True, sync_dflash2=True).numpy()[0]
        tok_f = int(np.argmax(lg_pf_f))
        gen_f = [tok_f]
        em_f0, acc_f0, _ = m_df.dflash2_decode_step(0, tok_f, tree_mode=True, sync_commit=False)
        self.assertEqual(acc_f0, 2)
        self.assertEqual(m_df._mtp_slots[0], 5, "Must track last accepted tree node index 5, not n_acc=2")
        gen_f.extend(em_f0)
        em_f1, acc_f1, _ = m_df.dflash2_decode_step(0, gen_f[-1], tree_mode=True, sync_commit=False)
        self.assertEqual(acc_f1, 3)
        self.assertEqual(m_df._mtp_slots[0], 7)
        gen_f.extend(em_f1)
        em_f2, acc_f2, _ = m_df.dflash2_decode_step(0, gen_f[-1], tree_mode=True, sync_commit=False)
        self.assertEqual(acc_f2, 0)
        self.assertEqual(m_df._mtp_slots[0], 0)
        gen_f.extend(em_f2)
        self.assertEqual(gen_f, gold1[:len(gen_f)], "Forced branching tree path acceptances must match B=1")
        # Handoff via sync_state_slot_to_base -> standard B=1 decode_token_greedy
        nxt_hand = m_df.decode_token_greedy(gen_f[-1])
        self.assertEqual(nxt_hand, gold1[len(gen_f)], f"4L {kv_format} sync_state_slot_to_base after tree step must match B=1")
      finally:
        m_df.dflash2.draft_trees = orig_dt

      # 4. Batched B=2, B=4, and B=3 padded to 4 tree_mode=True vs per-slot B=1 baseline + handoff
      m_df.reset(batch_size=4)
      prompts_4 = [
        [11, 27, 45, 88, 123, 210, 305, 412, 501, 619],
        [77, 99, 145, 256, 333, 444, 555],
        [15, 31, 63, 127, 255, 511, 102, 204],
        [9, 18, 27, 36, 45, 54, 63, 72, 81],
      ]
      b1_refs = [m_b1.generate_greedy(pr, max_new_tokens=20, stop_ids=set())["tokens"] for pr in prompts_4]
      for act_slots in ([0, 1], [0, 1, 2, 3], [0, 2, 3]):
        pends_a = []
        for s_i in range(4):
          if s_i in act_slots:
            lg_a = m_df.prefill_slot(s_i, prompts_4[s_i], reset_slot=True, sync_dflash2=True).numpy()[0]
            pends_a.append(int(np.argmax(lg_a)))
          else:
            pends_a.append(0)
        em_hist = {s_i: [pends_a[s_i]] for s_i in act_slots}
        cur_p = [pends_a[s_i] for s_i in act_slots]
        pos_slot1_before = int(m_df.seq_positions[1])
        for _ in range(3):
          em_map, _, _ = m_df.dflash2_decode_batch_step(act_slots, cur_p, tree_mode=True, sync_commit=False)
          for idx_s, s_i in enumerate(act_slots):
            em_hist[s_i].extend(em_map[s_i])
            cur_p[idx_s] = em_map[s_i][-1]
        if 1 not in act_slots:
          self.assertEqual(int(m_df.seq_positions[1]), pos_slot1_before)
          self.assertIn((3, 4), m_df._dflash2_tree_verify_runners)
        for s_i in act_slots:
          self.assertEqual(em_hist[s_i], b1_refs[s_i][:len(em_hist[s_i])], f"4L {kv_format} batch {act_slots} slot {s_i} tree mismatch")
          m_df.sync_state_slot_to_base(s_i)
          n_tok, _ = m_df.decode_slot_step(s_i, cur_p[act_slots.index(s_i)], return_logits=False)
          self.assertEqual(n_tok, b1_refs[s_i][len(em_hist[s_i])], f"4L {kv_format} handoff slot {s_i} mismatch")

      self.assertEqual(count_resident_pages(ple_bin), 0, "O_DIRECT PLE must leave 0 OS page-cache pages")
    finally:
      m_b1.close()
      m_df.close()
      ple_bin.unlink(missing_ok=True)
      shutil.rmtree(df_dir, ignore_errors=True)

  def test_10_4layer_dflash2_tree_lossless_parity(self):
    self._run_4l_tree_suite("fp16")
    self._run_4l_tree_suite("nvfp4")

    # Lossless penalized stochastic tree verification (_verify_dflash2_tree_step exact 50/50 marginal under presence_penalty=2.0, top_k=2)
    rng = np.random.default_rng(202612063)
    vocab = 16
    parents = np.array([-1, 0, 0, 1, 2, 3, 4, 5], dtype=np.int32)
    # After presence_penalty=2.0 on seen={0}: logit(0)=12->10.0, logit(1)=10->10.0 (exact 50/50);
    # alt=0 uses top_k_out=2 (triggers lazy full-vocab fallback), alt=1 uses top_k_out=3 (triggers certified top-K).
    full_row0 = np.full((8, vocab), -30.0, dtype=np.float32)
    full_row0[:, 0] = 12.0
    full_row0[:, 1] = 10.0
    seen = {0}
    c0 = 0
    for trial in range(4096):
      alt = trial & 1
      t_toks = np.array([9, alt, 1 - alt, 5, 6, 7, 8, 9], dtype=np.int32)
      top_i = np.argsort(-full_row0, axis=-1)[:, : (3 if alt else 2)].astype(np.int32)
      top_v = np.take_along_axis(full_row0, top_i, axis=-1)
      emitted, n_acc, win_path, _ = _verify_dflash2_tree_step(
        t_toks, parents, top_v, top_i, lambda l_arr=full_row0: l_arr,
        temperature=1.0, top_p=1.0, top_k=2, min_p=0.0, rep_pen=1.0, pres_pen=2.0,
        seen_tokens=seen, top_k_out=int(top_i.shape[1]), rng=rng,
      )
      self.assertIn(emitted[0], (0, 1))
      self.assertEqual(len(win_path), n_acc + 1)
      if emitted[0] == 0:
        c0 += 1
    rate0 = c0 / 4096.0
    self.assertLess(abs(rate0 - 0.5), 0.025, f"Tree penalized stochastic root marginal shifted: {rate0:.4f}")

  def test_14_tree_stochastic_unbiased_cpu(self):
    rng = np.random.default_rng(202612071)
    vocab = 8
    parents = np.array([-1, 0, 0, 0, 1, 2, 4, 5], dtype=np.int32)
    base_logits = np.array([
      [2.1, 1.8, 1.5, 0.9, 0.6, 0.3, -0.2, -0.8],
      [1.2, 2.3, 0.7, 1.1, 0.2, -0.1, -0.4, -0.7],
      [0.8, 0.9, 2.2, 1.4, 0.1, -0.2, -0.5, -0.9],
      [0.4, 1.3, 0.9, 2.0, 0.2, 0.1, -0.3, -0.6],
      [1.5, 1.1, 0.4, 0.2, 2.1, 0.6, -0.2, -0.5],
      [0.5, 1.9, 0.8, 0.3, 0.1, 1.7, -0.1, -0.4],
      [1.0, 0.7, 1.8, 0.4, 0.2, 0.1, 1.6, -0.3],
      [0.9, 0.6, 0.5, 1.9, 0.1, 0.2, -0.2, 1.4],
    ], dtype=np.float32)

    q_raw_probs = np.array([
      [0.05, 0.35, 0.30, 0.15, 0.08, 0.04, 0.02, 0.01],
      [0.10, 0.40, 0.15, 0.15, 0.10, 0.05, 0.03, 0.02],
      [0.12, 0.18, 0.38, 0.16, 0.08, 0.04, 0.02, 0.02],
      [0.08, 0.22, 0.20, 0.34, 0.08, 0.04, 0.02, 0.02],
      [0.24, 0.20, 0.12, 0.10, 0.24, 0.05, 0.03, 0.02],
      [0.10, 0.32, 0.18, 0.12, 0.08, 0.14, 0.04, 0.02],
      [0.18, 0.14, 0.32, 0.12, 0.08, 0.06, 0.07, 0.03],
      [0.16, 0.14, 0.12, 0.32, 0.08, 0.06, 0.04, 0.08],
    ], dtype=np.float32)
    cids = np.broadcast_to(np.arange(vocab, dtype=np.int32)[None, :], (7, vocab)).copy()
    cprobs = q_raw_probs[:7].copy()

    def _exact_filtered_p(row_logits: np.ndarray, temp: float, top_p: float, top_k: int, min_p: float,
                          rep_pen: float = 1.0, pres_pen: float = 0.0, seen: set[int] | None = None) -> np.ndarray:
      l = row_logits.astype(np.float64).copy()
      if seen:
        for t in seen:
          l[t] = (l[t] / rep_pen if l[t] > 0 else l[t] * rep_pen) - pres_pen
      order = np.argsort(-l, kind="stable")[:top_k]
      lv = l[order] / temp
      lv -= np.max(lv)
      probs = np.exp(lv)
      probs /= np.sum(probs)
      keep = probs >= min_p * probs[0]
      if np.any(keep):
        probs = probs[keep]
        order = order[keep]
        probs /= np.sum(probs)
      cs = np.cumsum(probs)
      cut = int(np.searchsorted(cs, top_p, side="left")) + 1
      order = order[:cut]
      probs = probs[:cut]
      probs /= np.sum(probs)
      out = np.zeros(vocab, dtype=np.float64)
      out[order] = probs
      return out

    n_trials = 50000
    for name, seen_s, rep_p, pres_p in (
      ("unpenalized", None, 1.0, 0.0),
      ("penalized", {1, 3}, 1.2, 1.5),
    ):
      temp, top_p, top_k, min_p = 0.9, 0.95, 6, 0.05
      p_target = _exact_filtered_p(base_logits[0], temp, top_p, top_k, min_p, rep_p, pres_p, seen_s)
      counts = np.zeros(vocab, dtype=np.int64)
      all_ids = np.arange(vocab, dtype=np.int32)
      top_i = np.argsort(-base_logits, axis=-1)[:, :vocab].astype(np.int32)
      top_v = np.take_along_axis(base_logits, top_i, axis=-1)
      # Sample trees without replacement at nodes 0, 1, 2 for children [1,2,3], [4,6], [5,7]
      for _ in range(n_trials):
        t_toks = np.zeros(8, dtype=np.int32)
        c0 = rng.choice(all_ids, size=3, replace=False, p=q_raw_probs[0])
        c1 = rng.choice(all_ids, size=2, replace=False, p=q_raw_probs[1])
        c2 = rng.choice(all_ids, size=2, replace=False, p=q_raw_probs[2])
        t_toks[1], t_toks[2], t_toks[3] = c0[0], c0[1], c0[2]
        t_toks[4], t_toks[6] = c1[0], c1[1]
        t_toks[5], t_toks[7] = c2[0], c2[1]
        emitted, n_acc, win_path, _ = _verify_dflash2_tree_step(
          t_toks, parents, top_v, top_i, lambda l_arr=base_logits: l_arr,
          temperature=temp, top_p=top_p, top_k=top_k, min_p=min_p,
          rep_pen=rep_p, pres_pen=pres_p, seen_tokens=seen_s,
          top_k_out=vocab, rng=rng, cand_ids=cids, cand_probs=cprobs,
        )
        self.assertEqual(len(emitted), n_acc + 1)
        self.assertEqual(len(win_path), n_acc + 1)
        counts[emitted[0]] += 1
      emp = counts / float(n_trials)
      l1 = float(np.sum(np.abs(emp - p_target)))
      self.assertLess(l1, 0.025, f"CPU stochastic tree ({name}) L1={l1:.5f} >= 0.025 (emp={emp}, ref={p_target})")

    # Greedy parity check with cand_ids/probs provided
    top_i = np.argsort(-base_logits, axis=-1)[:, :vocab].astype(np.int32)
    top_v = np.take_along_axis(base_logits, top_i, axis=-1)
    t_toks_g = np.array([0, 0, 1, 2, 1, 2, 0, 3], dtype=np.int32)
    g1 = _verify_dflash2_tree_step(
      t_toks_g, parents, top_v, top_i, lambda l_arr=base_logits: l_arr,
      0.0, 1.0, 0, 0.0, 1.0, 0.0, None, vocab, None, cand_ids=None, cand_probs=None,
    )
    g2 = _verify_dflash2_tree_step(
      t_toks_g, parents, top_v, top_i, lambda l_arr=base_logits: l_arr,
      0.0, 1.0, 0, 0.0, 1.0, 0.0, None, vocab, None, cand_ids=cids, cand_probs=cprobs,
    )
    self.assertEqual(g1, g2)

  def test_15_tree_stochastic_unbiased_gpu_device_accept(self):
    rng = np.random.default_rng(202612072)
    vocab_r, k_out, rank = 64, 64, 256
    temp, top_p, top_k, min_p = 0.9, 0.92, 12, 0.04
    pred_f32 = (rng.standard_normal((vocab_r, rank)) * 0.25).astype(np.float32)
    succ_f32 = (rng.standard_normal((vocab_r, rank)) * 0.25).astype(np.float32)
    pred_t = Tensor(_f32_to_bf16_u16(pred_f32), dtype=dtypes.uint16, device="CUDA").bitcast(dtypes.bfloat16).realize()
    succ_t = Tensor(_f32_to_bf16_u16(succ_f32), dtype=dtypes.uint16, device="CUDA").bitcast(dtypes.bfloat16).realize()

    # Fixed per-node target logits across slots so root token marginal matches exact target p_target
    base_targ = (rng.standard_normal((8, vocab_r)) * 1.4).astype(np.float32)
    topi_row = np.argsort(-base_targ, axis=-1, kind="stable")[:, :k_out].astype(np.int32)
    topv_row = np.take_along_axis(base_targ, topi_row, axis=-1)

    # Compute exact filtered target distribution for root row 0
    lv0 = topv_row[0, :top_k].astype(np.float64) / temp
    lv0 -= np.max(lv0)
    p0 = np.exp(lv0)
    p0 /= np.sum(p0)
    ord0 = topi_row[0, :top_k]
    km = p0 >= min_p * p0[0]
    if np.any(km):
      p0 = p0[km]
      ord0 = ord0[km]
      p0 /= np.sum(p0)
    cs0 = np.cumsum(p0)
    cut0 = int(np.searchsorted(cs0, top_p, side="left")) + 1
    p0 = p0[:cut0]
    ord0 = ord0[:cut0]
    p0 /= np.sum(p0)
    p_target = np.zeros(vocab_r, dtype=np.float64)
    p_target[ord0] = p0

    for blk in (8, 4):
      depth = blk - 1
      # Greedy + anchor<0 zeroing check first on B=3 (slot 2 padded anchor=-1)
      b_g = 3
      d_lg = (rng.standard_normal((b_g * depth, vocab_r)) * 1.2).astype(np.float32)
      d_g = (rng.standard_normal((b_g * depth, rank)) * 0.2).astype(np.float32)
      anc_g = np.array([5, 11, -1], dtype=np.int32)
      keys_g = np.zeros((b_g, 7), dtype=np.int32)
      tt_g, tm_g, ci_g, cp_g = cuda_dflash2_top16_tree_select(
        Tensor(d_lg, device="CUDA").realize(), Tensor(d_g, device="CUDA").realize(),
        Tensor(anc_g, dtype=dtypes.int32, device="CUDA").realize(), pred_t, succ_t,
        Tensor(keys_g, dtype=dtypes.int32, device="CUDA").realize(),
        vocab_size=vocab_r, cap=0.0, block=blk,
      )
      tv_g = np.broadcast_to(topv_row[None, :blk, :], (b_g, blk, k_out)).copy()
      ti_g = np.broadcast_to(topi_row[None, :blk, :], (b_g, blk, k_out)).copy()
      par_g = np.zeros((b_g, 9), dtype=np.int32)
      for r in range(b_g):
        par_g[r, 0] = r + 1
        par_g[r, 1] = int(anc_g[r])
      pk_g = Tensor.zeros((b_g, blk + 3), dtype=dtypes.int32, device="CUDA").realize()
      cm_g = Tensor.zeros((b_g, 4), dtype=dtypes.int32, device="CUDA").realize()
      im_g = Tensor.zeros((b_g, 4), dtype=dtypes.int32, device="CUDA").realize()
      pk_g, cm_g, im_g = cuda_dflash2_accept_tree(
        tt_g, tm_g, Tensor(tv_g, device="CUDA").realize(), Tensor(ti_g, dtype=dtypes.int32, device="CUDA").realize(),
        ci_g, cp_g, Tensor(par_g, dtype=dtypes.int32, device="CUDA").realize(), pk_g, cm_g, im_g,
      )
      Tensor.realize(pk_g, cm_g, im_g, tt_g, tm_g)
      pk_np, cm_np, im_np = pk_g.numpy(), cm_g.numpy(), im_g.numpy()
      tt_np, tm_np = tt_g.numpy(), tm_g.numpy()
      np.testing.assert_array_equal(pk_np[2], 0)
      np.testing.assert_array_equal(cm_np[2], np.array([-1, 0, 3, -1], dtype=np.int32))
      np.testing.assert_array_equal(im_np[2], np.array([0, -1, 0, 0], dtype=np.int32))
      for r in range(2):
        em_ref, acc_ref, wp_ref, pack_ref = _verify_dflash2_tree_step(
          tt_np[r], tm_np[r, :, 0], tv_g[r], ti_g[r], lambda r_i=r: base_targ[:blk],
          0.0, 1.0, 0, 0.0, 1.0, 0.0, None, k_out, None,
        )
        self.assertEqual(int(pk_np[r, 0]), acc_ref)
        self.assertEqual(int(pk_np[r, 1]), wp_ref[-1])
        self.assertEqual(int(pk_np[r, 2]), pack_ref)
        self.assertEqual(pk_np[r, 3 : 3 + acc_ref + 1].tolist(), em_ref)
        self.assertEqual(cm_np[r].tolist(), [int(anc_g[r]), acc_ref + 1, r + 1, pack_ref])
        self.assertEqual(im_np[r].tolist(), [r + 1, int(anc_g[r]), acc_ref + 1, 0])

      # 50,000-trial GPU stochastic tree unbiasedness test (B=500 x 100 rounds)
      B_mc, n_rounds = 500, 100
      d_lg_mc = Tensor((rng.standard_normal((B_mc * depth, vocab_r)) * 1.1).astype(np.float32), device="CUDA").realize()
      d_g_mc = Tensor((rng.standard_normal((B_mc * depth, rank)) * 0.2).astype(np.float32), device="CUDA").realize()
      anc_mc_np = np.full((B_mc,), 25, dtype=np.int32)
      anc_mc = Tensor(anc_mc_np, dtype=dtypes.int32, device="CUDA").realize()
      tv_mc = Tensor(np.broadcast_to(topv_row[None, :blk, :], (B_mc, blk, k_out)).copy(), device="CUDA").realize()
      ti_mc = Tensor(np.broadcast_to(topi_row[None, :blk, :], (B_mc, blk, k_out)).copy(), dtype=dtypes.int32, device="CUDA").realize()
      inv_t_b = np.float32(1.0 / temp).view(np.int32).item()
      tp_b = np.float32(top_p).view(np.int32).item()
      mp_b = np.float32(min_p).view(np.int32).item()
      t_b = np.float32(temp).view(np.int32).item()

      counts = np.zeros(vocab_r, dtype=np.int64)
      pk_mc = Tensor.zeros((B_mc, blk + 3), dtype=dtypes.int32, device="CUDA").realize()
      cm_mc = Tensor.zeros((B_mc, 4), dtype=dtypes.int32, device="CUDA").realize()
      im_mc = Tensor.zeros((B_mc, 4), dtype=dtypes.int32, device="CUDA").realize()
      for rd in range(n_rounds):
        keys_np = np.zeros((B_mc, 7), dtype=np.int32)
        par_np = np.zeros((B_mc, 9), dtype=np.int32)
        dsd = rng.integers(1, (1 << 62), size=B_mc, dtype=np.int64)
        asd = rng.integers(1, (1 << 62), size=B_mc, dtype=np.int64)
        keys_np[:, 0] = (dsd & 0xFFFFFFFF).astype(np.uint32).view(np.int32)
        keys_np[:, 1] = ((dsd >> 32) & 0xFFFFFFFF).astype(np.uint32).view(np.int32)
        keys_np[:, 2] = inv_t_b
        keys_np[:, 3] = 26 + rd
        keys_np[:, 4] = tp_b
        keys_np[:, 5] = mp_b
        keys_np[:, 6] = top_k

        par_np[:, 0] = np.arange(B_mc, dtype=np.int32) % 4
        par_np[:, 1] = 25 + rd
        par_np[:, 2] = t_b
        par_np[:, 3] = tp_b
        par_np[:, 4] = mp_b
        par_np[:, 5] = top_k
        par_np[:, 6] = 1
        par_np[:, 7] = (asd & 0xFFFFFFFF).astype(np.uint32).view(np.int32)
        par_np[:, 8] = ((asd >> 32) & 0xFFFFFFFF).astype(np.uint32).view(np.int32)

        tt_mc, tm_mc, ci_mc, cp_mc = cuda_dflash2_top16_tree_select(
          d_lg_mc, d_g_mc, anc_mc, pred_t, succ_t, Tensor(keys_np, dtype=dtypes.int32, device="CUDA").realize(),
          vocab_size=vocab_r, cap=0.0, block=blk,
        )
        pk_mc, cm_mc, im_mc = cuda_dflash2_accept_tree(
          tt_mc, tm_mc, tv_mc, ti_mc, ci_mc, cp_mc,
          Tensor(par_np, dtype=dtypes.int32, device="CUDA").realize(), pk_mc, cm_mc, im_mc,
        )
        Tensor.realize(pk_mc, cm_mc, im_mc)
        em0 = pk_mc.numpy()[:, 3]
        counts += np.bincount(em0, minlength=vocab_r)[:vocab_r]
      emp = counts / float(B_mc * n_rounds)
      l1 = float(np.sum(np.abs(emp - p_target)))
      self.assertLess(l1, 0.025, f"GPU tree accept block={blk} L1={l1:.5f} >= 0.025")

  def test_15b_tree_peaked_dynamic_topology_step0_step1_unbiased(self):
    rng = np.random.default_rng(202612101)
    vocab_r, k_out, rank = 64, 64, 256
    temp, top_p, top_k, min_p = 1.0, 0.95, 20, 0.0

    # Adversarial peaked mismatch where Gumbel-Top-K tree topology dynamically alternates
    # between single-child chains (when tok 0 is drawn at root) and branches (otherwise).
    topv_d0 = np.full(k_out, -20.0, dtype=np.float32)
    topv_d0[:3] = np.log([0.40, 0.35, 0.25]).astype(np.float32)
    topv_d1 = np.full(k_out, -20.0, dtype=np.float32)
    topv_d1[:3] = np.log([0.50, 0.30, 0.20]).astype(np.float32)
    topi_row = np.arange(k_out, dtype=np.int32)
    ref0_ids, ref0_p = _filtered_lists_from_topk(topv_d0, topi_row, temp, top_p, top_k, min_p)
    p0_ex = {int(i): float(p) for i, p in zip(ref0_ids, ref0_p)}
    ref1_ids, ref1_p = _filtered_lists_from_topk(topv_d1, topi_row, temp, top_p, top_k, min_p)
    p1_ex = {int(i): float(p) for i, p in zip(ref1_ids, ref1_p)}

    pred_t = Tensor.zeros((vocab_r, rank), dtype=dtypes.bfloat16, device="CUDA").realize()
    succ_t = Tensor.zeros((vocab_r, rank), dtype=dtypes.bfloat16, device="CUDA").realize()

    B_gpu = 2048
    n_rounds = 12
    for blk in (4, 8):
      depth = blk - 1
      base_logits_d = np.full((depth, vocab_r), -20.0, dtype=np.float32)
      base_logits_d[0, :3] = np.log([0.80, 0.15, 0.05]).astype(np.float32)
      for d in range(1, depth):
        base_logits_d[d, :3] = np.log([0.70, 0.20, 0.10]).astype(np.float32)
      d_lg = Tensor(np.tile(base_logits_d[None, :, :], (B_gpu, 1, 1)).reshape(B_gpu * depth, vocab_r), device="CUDA").realize()
      d_g = Tensor.zeros((B_gpu * depth, rank), dtype=dtypes.float32, device="CUDA").realize()
      anc = Tensor(np.full((B_gpu,), 5, dtype=np.int32), dtype=dtypes.int32, device="CUDA").realize()
      ti = Tensor(np.broadcast_to(topi_row, (B_gpu, blk, k_out)).copy(), dtype=dtypes.int32, device="CUDA").realize()
      pk = Tensor.zeros((B_gpu, blk + 3), dtype=dtypes.int32, device="CUDA").realize()
      cm = Tensor.zeros((B_gpu, 4), dtype=dtypes.int32, device="CUDA").realize()
      im = Tensor.zeros((B_gpu, 4), dtype=dtypes.int32, device="CUDA").realize()

      c0: dict[int, int] = {}
      c1: dict[int, int] = {}
      n0 = n1 = n_br = 0
      inv_t_b = np.float32(1.0 / temp).view(np.int32).item()
      tp_b = np.float32(top_p).view(np.int32).item()
      mp_b = np.float32(min_p).view(np.int32).item()
      t_b = np.float32(temp).view(np.int32).item()

      for rd in range(n_rounds):
        keys_np = np.zeros((B_gpu, 7), dtype=np.int32)
        par_np = np.zeros((B_gpu, 13), dtype=np.int32)
        dsd = rng.integers(1, (1 << 62), size=B_gpu, dtype=np.int64)
        asd = rng.integers(1, (1 << 62), size=B_gpu, dtype=np.int64)
        keys_np[:, 0] = (dsd & 0xFFFFFFFF).astype(np.uint32).view(np.int32)
        keys_np[:, 1] = ((dsd >> 32) & 0xFFFFFFFF).astype(np.uint32).view(np.int32)
        keys_np[:, 2] = inv_t_b
        keys_np[:, 3] = 100 + rd
        keys_np[:, 4] = tp_b
        keys_np[:, 5] = mp_b
        keys_np[:, 6] = top_k

        par_np[:, 0] = np.arange(B_gpu, dtype=np.int32) % 4
        par_np[:, 1] = 100 + rd
        par_np[:, 2] = t_b
        par_np[:, 3] = tp_b
        par_np[:, 4] = mp_b
        par_np[:, 5] = top_k
        par_np[:, 6] = 1
        par_np[:, 7] = (asd & 0xFFFFFFFF).astype(np.uint32).view(np.int32)
        par_np[:, 8] = ((asd >> 32) & 0xFFFFFFFF).astype(np.uint32).view(np.int32)
        par_np[:, 9] = t_b
        par_np[:, 11] = -1
        par_np[:, 12] = -1

        tt, tm, ci, cp = cuda_dflash2_top16_tree_select(
          d_lg, d_g, anc, pred_t, succ_t, Tensor(keys_np, dtype=dtypes.int32, device="CUDA").realize(),
          vocab_size=vocab_r, cap=0.0, block=blk,
        )
        tm_np = tm.numpy()
        n_br += int(np.sum(np.sum(tm_np[:, 1:, 0] == 0, axis=1) > 1))
        tv_np = np.where(tm_np[:, :, 1:2] == 0, topv_d0[None, None, :], topv_d1[None, None, :]).astype(np.float32)
        pk, cm, im = cuda_dflash2_accept_tree(
          tt, tm, Tensor(tv_np, device="CUDA").realize(), ti, ci, cp,
          Tensor(par_np, dtype=dtypes.int32, device="CUDA").realize(), pk, cm, im,
        )
        Tensor.realize(pk, cm, im)
        pk_np = pk.numpy()
        for r in range(B_gpu):
          t0 = int(pk_np[r, 3])
          c0[t0] = c0.get(t0, 0) + 1
          n0 += 1
          if int(pk_np[r, 0]) >= 1:
            t1 = int(pk_np[r, 4])
            c1[t1] = c1.get(t1, 0) + 1
            n1 += 1

      self.assertGreater(n_br, 0, f"blk={blk}: expected some branching trees")
      self.assertLess(n_br, n0, f"blk={blk}: expected some non-branching root trees")
      l1_0 = sum(abs(c0.get(k, 0) / n0 - p0_ex.get(k, 0.0)) for k in set(p0_ex) | set(c0))
      max0 = max(abs(c0.get(k, 0) / n0 - p0_ex.get(k, 0.0)) for k in set(p0_ex) | set(c0))
      l1_1 = sum(abs(c1.get(k, 0) / n1 - p1_ex.get(k, 0.0)) for k in set(p1_ex) | set(c1))
      max1 = max(abs(c1.get(k, 0) / n1 - p1_ex.get(k, 0.0)) for k in set(p1_ex) | set(c1))
      self.assertLess(l1_0, 0.025, f"GPU blk={blk} step0 L1={l1_0:.5f} max={max0:.5f}")
      self.assertLess(max0, 0.015, f"GPU blk={blk} step0 max={max0:.5f}")
      self.assertLess(l1_1, 0.025, f"GPU blk={blk} step1(N={n1}) L1={l1_1:.5f} max={max1:.5f}")
      self.assertLess(max1, 0.015, f"GPU blk={blk} step1(N={n1}) max={max1:.5f}")

    # CPU reference parity on the same blk=4 adversarial dynamic trees
    tt_cpu_all, tm_cpu_all, ci_cpu_all, cp_cpu_all = [], [], [], []
    base4 = np.full((3, vocab_r), -20.0, dtype=np.float32)
    base4[0, :3] = np.log([0.80, 0.15, 0.05]).astype(np.float32)
    base4[1:, :3] = np.log([0.70, 0.20, 0.10]).astype(np.float32)
    B_cpu = 4096
    d_lg4 = Tensor(np.tile(base4[None, :, :], (B_cpu, 1, 1)).reshape(B_cpu * 3, vocab_r), device="CUDA").realize()
    d_g4 = Tensor.zeros((B_cpu * 3, rank), dtype=dtypes.float32, device="CUDA").realize()
    anc4 = Tensor(np.full((B_cpu,), 5, dtype=np.int32), dtype=dtypes.int32, device="CUDA").realize()
    cpu_c0: dict[int, int] = {}
    cpu_c1: dict[int, int] = {}
    cpu_n0 = cpu_n1 = 0
    for rd in range(4):
      keys4 = np.zeros((B_cpu, 7), dtype=np.int32)
      dsd = rng.integers(1, (1 << 62), size=B_cpu, dtype=np.int64)
      keys4[:, 0] = (dsd & 0xFFFFFFFF).astype(np.uint32).view(np.int32)
      keys4[:, 1] = ((dsd >> 32) & 0xFFFFFFFF).astype(np.uint32).view(np.int32)
      keys4[:, 2] = np.float32(1.0 / temp).view(np.int32).item()
      keys4[:, 3] = 200 + rd
      keys4[:, 4] = np.float32(top_p).view(np.int32).item()
      keys4[:, 6] = top_k
      tt4, tm4, ci4, cp4 = cuda_dflash2_top16_tree_select(
        d_lg4, d_g4, anc4, pred_t, succ_t, Tensor(keys4, dtype=dtypes.int32, device="CUDA").realize(),
        vocab_size=vocab_r, cap=0.0, block=4,
      )
      tt_np, tm_np, ci_np, cp_np = tt4.numpy(), tm4.numpy(), ci4.numpy(), cp4.numpy()
      for r in range(B_cpu):
        tv_r = np.where(tm_np[r, :, 1:2] == 0, topv_d0[None, :], topv_d1[None, :]).astype(np.float32)
        ti_r = np.broadcast_to(topi_row, (4, k_out))
        em_cpu, _, _, _ = _verify_dflash2_tree_step(
          tt_np[r], tm_np[r, :, 0], tv_r, ti_r, lambda: np.zeros((4, vocab_r), dtype=np.float32),
          temp, top_p, top_k, min_p, 1.0, 0.0, None, k_out, rng, cand_ids=ci_np[r], cand_probs=cp_np[r],
        )
        cpu_c0[em_cpu[0]] = cpu_c0.get(em_cpu[0], 0) + 1
        cpu_n0 += 1
        if len(em_cpu) >= 2:
          cpu_c1[em_cpu[1]] = cpu_c1.get(em_cpu[1], 0) + 1
          cpu_n1 += 1
    cpu_max0 = max(abs(cpu_c0.get(k, 0) / cpu_n0 - p0_ex.get(k, 0.0)) for k in set(p0_ex) | set(cpu_c0))
    cpu_max1 = max(abs(cpu_c1.get(k, 0) / cpu_n1 - p1_ex.get(k, 0.0)) for k in set(p1_ex) | set(cpu_c1))
    self.assertLess(cpu_max0, 0.015, f"CPU dynamic tree step0 max={cpu_max0:.5f}")
    self.assertLess(cpu_max1, 0.015, f"CPU dynamic tree step1(N={cpu_n1}) max={cpu_max1:.5f}")

  def test_16_tree_tv4_kernels_and_ple_c_parity(self):
    rng = np.random.default_rng(202612073)

    # 1. C batch_tree_row_ids_fast exact parity (col_start=0 and col_start=1, branching + EOS resets)
    eos_t = 999
    mults_p = [23703573157769, 20109073645365, 8052911324071]
    sizes_p = [251] * 16
    offs_p = [i * 251 for i in range(16)]
    pars_arr = np.array([
      [-1, 0, 0, 2, 1, 4, 0, 5],
      [-1, 0, 1, 0, 3, 2, 5, 6],
    ], dtype=np.int32)
    toks_arr = np.array([
      [12, 34, 999, 78, 56, 91, 102, 113],
      [21, 999, 65, 87, 109, 121, 133, 145],
    ], dtype=np.int32)
    prev_arr = np.array([[4, 3], [8, eos_t]], dtype=np.int64)
    hists_py = [[1, 2, 3, 4], [5, eos_t, 8]]
    rids_py = batch_tree_row_ids(toks_arr.tolist(), pars_arr.tolist(), hists_py, eos_t, mults_p, sizes_p, offs_p)
    rids_c0 = batch_tree_row_ids_fast(toks_arr, pars_arr, prev_arr, eos_t, mults_p, sizes_p, offs_p, col_start=0)
    rids_c1 = batch_tree_row_ids_fast(toks_arr, pars_arr, prev_arr, eos_t, mults_p, sizes_p, offs_p, col_start=1)
    np.testing.assert_array_equal(rids_c0, rids_py)
    np.testing.assert_array_equal(rids_c1, rids_py[:, 1:, :])

    # 2. T_v=4 conv1d_silu_verify_tree & GDN verify_ro_fused_tree (chained T_v=4 -> T_v=8 -> T_v=4)
    pars4 = np.array([[-1, 0, 0, 1], [-1, 0, 1, 2]], dtype=np.int32)
    tm4 = np.zeros((2, 4, 4), dtype=np.int32)
    for r in range(2):
      for t in range(4):
        p = int(pars4[r, t])
        path = [0] if t == 0 else [0, t] if p == 0 else ([0, 1, 3] if r == 0 else [0, 1, 2, 3])
        if r == 1 and t == 2:
          path = [0, 1, 2]
        elif r == 1 and t == 1:
          path = [0, 1]
        msk = sum(1 << nd for nd in path)
        pck = sum((nd & 7) << (3 * d) for d, nd in enumerate(path))
        tm4[r, t] = (p, len(path) - 1, msk, pck)
    tm4_t = Tensor(tm4, dtype=dtypes.int32, device="CUDA").realize()

    C_c, K_c, D_c = 256, 4, 1
    s_len = K_c - 1
    w_conv = (rng.standard_normal((C_c, K_c)) * 0.25).astype(np.float32)
    st0 = (rng.standard_normal((2 * 8, s_len, C_c)) * 0.2).astype(np.float32)
    x4 = (rng.standard_normal((2, 4, C_c)) * 0.3).astype(np.float32)
    meta4 = Tensor(np.array([[10, 4, 0, 0], [20, 4, 1, 0]], dtype=np.int32), dtype=dtypes.int32, device="CUDA").realize()
    out4_c, _st4_c = cuda_causal_conv1d_silu_verify_tree(
      Tensor(x4, device="CUDA").realize(), Tensor(w_conv, device="CUDA").realize(),
      Tensor(st0.copy(), device="CUDA").realize(), meta4, tm4_t,
      max_batch=2, dilation=D_c, x_stride=C_c, state_t_v=8,
    )
    out4_np = out4_c.realize().numpy()
    wf64 = w_conv.astype(np.float64)
    paths4 = ([[0], [0, 1], [0, 2], [0, 1, 3]], [[0], [0, 1], [0, 1, 2], [0, 1, 2, 3]])
    for r in range(2):
      for t in range(4):
        st_cur = st0[r].astype(np.float64).copy()
        y_ref = None
        for nd in paths4[r][t]:
          xv = x4[r, nd].astype(np.float64)
          acc = wf64[:, K_c - 1] * xv + sum(wf64[:, j] * st_cur[s_len - (K_c - 1 - j)] for j in range(K_c - 1))
          y_ref = acc / (1.0 + np.exp(-acc))
          st_cur = np.concatenate([st_cur[1:], xv[None, :]], axis=0)
        np.testing.assert_allclose(out4_np[r, t], y_ref, rtol=1e-4, atol=1e-4)

    # 3. T_v=4 GDN verify_ro_fused_tree + T_v=4 QSA prep/topk/attn/commit parity
    h_k_g, h_v_g = 4, 8
    conv_dg = h_k_g * 256 + h_v_g * 128
    v_dg = h_v_g * 128
    tot_dg = conv_dg + v_dg + 2 * h_v_g
    cstr_g = h_k_g * 128 + h_v_g * 128 + 2 * h_v_g
    na_g = (-np.exp(rng.uniform(-2.5, -0.5, (h_v_g,)))).astype(np.float32)
    dt_g = rng.uniform(-0.4, 0.4, (h_v_g,)).astype(np.float32)
    st_g = (rng.standard_normal((2, h_v_g, 128, 128)) * 0.1).astype(np.float32)
    sc_g = Tensor.zeros((2, 2, 8, cstr_g), dtype=dtypes.float32, device="CUDA").realize()
    c_g4 = (rng.standard_normal((2, 4, conv_dg)) * 0.2).astype(np.float32)
    f_g4 = (rng.standard_normal((2, 4, tot_dg)) * 0.25).astype(np.float32)
    gp_g4 = Tensor(np.array([[-1, 0, 0, 0, -1], [-1, 0, 0, 0, -1]], dtype=np.int32), dtype=dtypes.int32, device="CUDA").realize()
    o_g4, sc_g, st_g_t = cuda_gdn_recurrence_verify_ro_fused_tree(
      Tensor(c_g4, device="CUDA").realize(), Tensor(f_g4, device="CUDA").realize(), Tensor(f_g4, device="CUDA").realize(),
      Tensor(na_g, device="CUDA").realize(), Tensor(dt_g, device="CUDA").realize(),
      Tensor(st_g.copy(), device="CUDA").realize(), sc_g, meta4, gp_g4, tm4_t,
      h_k=h_k_g, h_v=h_v_g, ba_stride=tot_dg, b_offset=conv_dg + v_dg, a_offset=conv_dg + v_dg + h_v_g,
    )
    o_g4_np = o_g4.realize().numpy()
    grp_g = h_v_g // h_k_g
    for r in range(2):
      for t in range(4):
        S_r = st_g[r].astype(np.float64).copy()
        o_ref = None
        for nd in paths4[r][t]:
          c_row, f_row = c_g4[r, nd].astype(np.float64), f_g4[r, nd].astype(np.float64)
          o_ref = np.zeros((h_v_g, 128), dtype=np.float64)
          for hv in range(h_v_g):
            hk = hv // grp_g
            qv = c_row[hk * 128 : (hk + 1) * 128]
            kv = c_row[h_k_g * 128 + hk * 128 : h_k_g * 128 + (hk + 1) * 128]
            vv = c_row[h_k_g * 256 + hv * 128 : h_k_g * 256 + (hv + 1) * 128]
            qn = qv / np.sqrt(np.sum(qv * qv) + 1e-6) * (128 ** -0.5)
            kn = kv / np.sqrt(np.sum(kv * kv) + 1e-6)
            bt = 1.0 / (1.0 + np.exp(-f_row[conv_dg + v_dg + hv]))
            xa = f_row[conv_dg + v_dg + h_v_g + hv] + float(dt_g[hv])
            decay = np.exp(float(na_g[hv]) * (xa if xa > 20.0 else np.log1p(np.exp(xa))))
            S_r[hv] = S_r[hv] * decay
            S_r[hv] += np.outer(vv - S_r[hv] @ kn, kn) * bt
            o_ref[hv] = S_r[hv] @ qn
        assert o_ref is not None
        np.testing.assert_allclose(o_g4_np[r, t], o_ref, rtol=5e-4, atol=5e-4)

    # T_v=4 QSA prep/attn/commit with tree_ikv_buf allocated at max T=8 (stride check!)
    H_Q, H_KV, HD, ROPE_D = 16, 2, 256, 64
    IDX_H, IDX_HD, CR_q, BUDGET_q, MAX_C, RING_S = 4, 128, 4, 8, 64, 1040
    qkvi_dim = 2 * H_Q * HD + 2 * H_KV * HD + (IDX_H + 1) * IDX_HD
    qn_t = Tensor((rng.standard_normal((HD,)) * 0.2 + 1.0).astype(np.float32), device="CUDA").realize()
    kn_t = Tensor((rng.standard_normal((HD,)) * 0.2 + 1.0).astype(np.float32), device="CUDA").realize()
    iqn_t = Tensor((rng.standard_normal((IDX_HD,)) * 0.2 + 1.0).astype(np.float32), device="CUDA").realize()
    ikn_t = Tensor((rng.standard_normal((IDX_HD,)) * 0.2 + 1.0).astype(np.float32), device="CUDA").realize()
    th_p = rng.uniform(-1.0, 1.0, (MAX_C, ROPE_D)).astype(np.float32)
    rc_t, rs_t = Tensor(np.cos(th_p), device="CUDA").realize(), Tensor(np.sin(th_p), device="CUDA").realize()
    t_kk = Tensor.zeros((2, H_KV, MAX_C, HD), dtype=dtypes.float16, device="CUDA").realize()
    t_kv = Tensor.zeros((2, H_KV, MAX_C, HD), dtype=dtypes.float16, device="CUDA").realize()
    t_ir = Tensor.zeros((2, RING_S, IDX_HD), dtype=dtypes.float16, device="CUDA").realize()
    t_ib = Tensor.zeros((2, MAX_C // CR_q, IDX_HD), dtype=dtypes.float16, device="CUDA").realize()
    t_ikv = Tensor.zeros((2, 8, IDX_HD), dtype=dtypes.float16, device="CUDA").realize()  # T=8 allocated buffer!
    SP_Q = 10
    qkvi_pf = (rng.standard_normal((2, SP_Q, qkvi_dim)) * 0.3).astype(np.float32)
    qkvi_4 = (rng.standard_normal((2, 4, qkvi_dim)) * 0.3).astype(np.float32)
    qkvi_post4 = (rng.standard_normal((2, 1, qkvi_dim)) * 0.3).astype(np.float32)

    def _qsa_step_ref(kk, kv, ir, ib, x_t, sp_p, nv_p, sl_p):
      if nv_p == 1:
        pos_t = Tensor(np.array([sp_p, 1, sl_p], dtype=np.int32), dtype=dtypes.int32, device="CUDA").realize()
        use_sl, bm = True, False
      else:
        pos_t = Tensor(np.array([[sp_p, nv_p, sl_p, 0]], dtype=np.int32), dtype=dtypes.int32, device="CUDA").realize()
        use_sl, bm = False, True
      q_, g_, iq_, kk, kv, ir = cuda_qsa_prep_and_cache_update_fused(
        x_t, qn_t, kn_t, iqn_t, rc_t, rs_t, kk, kv, ir, pos_t,
        H_Q, H_KV, HD, ROPE_D, IDX_H, IDX_HD, use_slot_id=use_sl, batch_meta=bm,
      )
      ib = cuda_qsa_update_idx_blocks(
        ir, ib, ikn_t, rc_t, rs_t, pos_t,
        nv_p, CR_q, IDX_HD, ROPE_D, use_slot_id=use_sl, batch_meta=bm,
      )
      sb, sm = cuda_qsa_indexer_topk(
        iq_, ib, pos_t,
        BUDGET_q, CR_q, IDX_H, IDX_HD, use_slot_id=use_sl, batch_meta=bm,
      )
      ao = cuda_qsa_flash_attn(
        q_, g_, kk, kv, sb, sm, pos_t,
        H_Q, H_KV, HD, CR_q, BUDGET_q // CR_q, use_slot_id=use_sl, batch_meta=bm,
      )
      Tensor.realize(ao, kk, kv, ir, ib)
      return ao.numpy(), kk, kv, ir, ib

    for r in range(2):
      _, t_kk, t_kv, t_ir, t_ib = _qsa_step_ref(t_kk, t_kv, t_ir, t_ib, Tensor(qkvi_pf[r : r + 1], device="CUDA").realize(), 0, SP_Q, r)
    meta4_qsa = Tensor(np.array([[SP_Q, 4, 0, 0], [SP_Q, 4, 1, 0]], dtype=np.int32), dtype=dtypes.int32, device="CUDA").realize()
    q4, g4, iq4, t_kk, t_kv, t_ikv, _, _ = cuda_qsa_prep_and_cache_update_fused_tree(
      Tensor(qkvi_4, device="CUDA").realize(), qn_t, kn_t, iqn_t, rc_t, rs_t,
      t_kk, t_kv, t_ikv, meta4_qsa, tm4_t, H_Q, H_KV, HD, ROPE_D, IDX_H, IDX_HD,
    )
    sb4, sm4 = cuda_qsa_indexer_topk_tree(
      iq4, t_ib, t_ir, t_ikv, ikn_t, rc_t, rs_t, meta4_qsa, tm4_t, BUDGET_q, CR_q, IDX_H, IDX_HD, ROPE_D,
    )
    ao4 = cuda_qsa_flash_attn_tree(q4, g4, t_kk, t_kv, sb4, sm4, meta4_qsa, tm4_t, H_Q, H_KV, HD, CR_q, BUDGET_q // CR_q)
    Tensor.realize(ao4, t_kk, t_kv, t_ikv)

    win4 = ([0, 1, 3], [0, 1, 2, 3])
    cmeta4 = Tensor(np.array([
      [SP_Q, len(win4[0]), 0, int(tm4[0, 3, 3])],
      [SP_Q, len(win4[1]), 1, int(tm4[1, 3, 3])],
    ], dtype=np.int32), dtype=dtypes.int32, device="CUDA").realize()
    t_kk, t_kv, _, _ = cuda_qsa_tree_commit_kv(t_kk, t_kv, cmeta4)
    t_ir = cuda_qsa_tree_commit_idx_ring(t_ir, t_ikv, cmeta4, t_per_req=4)
    t_ib = cuda_qsa_update_idx_blocks(
      t_ir, t_ib, ikn_t, rc_t, rs_t, cmeta4, T=4, compress_ratio=CR_q, idx_head_dim=IDX_HD,
      rope_dim=ROPE_D, batch_meta=True, B_eff=2,
    )
    Tensor.realize(t_kk, t_kv, t_ir, t_ib)

    ao4_np = ao4.numpy()
    for r in range(2):
      l_kk = Tensor.zeros((2, H_KV, MAX_C, HD), dtype=dtypes.float16, device="CUDA").realize()
      l_kv = Tensor.zeros((2, H_KV, MAX_C, HD), dtype=dtypes.float16, device="CUDA").realize()
      l_ir = Tensor.zeros((2, RING_S, IDX_HD), dtype=dtypes.float16, device="CUDA").realize()
      l_ib = Tensor.zeros((2, MAX_C // CR_q, IDX_HD), dtype=dtypes.float16, device="CUDA").realize()
      _, l_kk, l_kv, l_ir, l_ib = _qsa_step_ref(l_kk, l_kv, l_ir, l_ib, Tensor(qkvi_pf[r : r + 1], device="CUDA").realize(), 0, SP_Q, r)
      ao_win_last = None
      for di, nd in enumerate(win4[r]):
        ao_win_last, l_kk, l_kv, l_ir, l_ib = _qsa_step_ref(l_kk, l_kv, l_ir, l_ib, Tensor(qkvi_4[r : r + 1, nd : nd + 1].copy(), device="CUDA").realize(), SP_Q + di, 1, r)
      assert ao_win_last is not None
      np.testing.assert_allclose(ao4_np[r, 3], ao_win_last[0, 0], rtol=2e-4, atol=2e-4)
      ao_ref_p, l_kk, l_kv, l_ir, l_ib = _qsa_step_ref(l_kk, l_kv, l_ir, l_ib, Tensor(qkvi_post4[r : r + 1], device="CUDA").realize(), SP_Q + len(win4[r]), 1, r)
      ao_got_p, t_kk, t_kv, t_ir, t_ib = _qsa_step_ref(t_kk, t_kv, t_ir, t_ib, Tensor(qkvi_post4[r : r + 1], device="CUDA").realize(), SP_Q + len(win4[r]), 1, r)
      np.testing.assert_allclose(ao_got_p, ao_ref_p, rtol=2e-4, atol=2e-4)

  def test_16b_tree_sparse_cutoff_matches_decode(self):
    # The last block scores 0 with decode's nested FMA, but 2**-24 before
    # scaling with a per-element tree reduction. Block 511 sits in between.
    q = np.zeros((1, 1, 4, 128), dtype=np.float32)
    q[0, 0, 0, :4] = [1, 2**-25, -1, 2**-25]
    keys = np.zeros((1, 1024, 128), dtype=np.float16)
    keys[0, :511, 0] = 1
    keys[0, 511, 1] = 1
    ring = Tensor.ones((1, 1040, 128), dtype=dtypes.float16, device="CUDA").realize()
    norm = Tensor.ones(128, device="CUDA").realize()
    cos = Tensor.ones(4096, 64, device="CUDA").realize()
    sin = Tensor.zeros(4096, 64, device="CUDA").realize()
    pos = Tensor([2051, 1, 0, 0], device="CUDA").realize()
    cache = cuda_qsa_update_idx_blocks(ring, Tensor(keys.copy(), device="CUDA").realize(), norm, cos, sin, pos, 1, 4, 128, 64)
    blocks, meta = cuda_qsa_indexer_topk(Tensor(q, device="CUDA").realize(), cache, pos, 2048, 4, 4, 128)
    Tensor.realize(blocks, meta)
    np.testing.assert_array_equal(blocks.numpy()[0], np.arange(512))
    for tv, start in ((4, 2048), (8, 2051)):
      # Complete the block using four speculative keys or three ring keys and the root.
      nodes = [[t - 1, t, 0, sum(i << (3 * i) for i in range(t + 1))] for t in range(tv)]
      tree_blocks, tree_meta = cuda_qsa_indexer_topk_tree(
        Tensor(q.repeat(tv, axis=1), device="CUDA").realize(), Tensor(keys, device="CUDA").realize(), ring,
        Tensor.ones(1, tv, 128, dtype=dtypes.float16, device="CUDA").realize(), norm, cos, sin,
        Tensor([start, tv, 0, 0], device="CUDA").realize(), Tensor(nodes, device="CUDA").realize(),
        2048, 4, 4, 128, 64, match_decode=True,
      )
      Tensor.realize(tree_blocks, tree_meta)
      row = 2051 - start
      np.testing.assert_array_equal(tree_meta.numpy()[row], meta.numpy()[0])
      np.testing.assert_array_equal(tree_blocks.numpy()[row], blocks.numpy()[0])

    # Exercise the first partial warp and both ends of the scalar tail.
    for count in (516, 639, 640):
      keys[0, :count, 0] = np.arange(1, count + 1)
      pos = Tensor([count * 4 - 1, 1, 0, 0], device="CUDA").realize()
      blocks, meta = cuda_qsa_indexer_topk(Tensor(q, device="CUDA").realize(), Tensor(keys.copy(), device="CUDA").realize(),
                                          pos, 2048, 4, 4, 128)
      Tensor.realize(blocks, meta)
      np.testing.assert_array_equal(blocks.numpy()[0], np.arange(count - 512, count))

  def test_17_qsa_tree_1m_parallel_hist_topk_parity(self):
    from tinygrad.renderer import Estimates
    from tinygrad.uop.ops import KernelInfo, Ops, UOp
    from cuda_kernels_qwen4 import (
      _compile_cuda,
      build_qsa_idx_radix_topk_tree_src,
      build_qsa_idx_score_tree_srcs,
      ceildiv,
    )

    rng = np.random.default_rng(7717)
    BUDGET, CR, MAX_BLKS, RING_S, IDX_H, IDX_HD, ROPE_D = 2048, 4, 262144, 1040, 4, 128, 64
    k1m_tr = Tensor(rng.normal(0.0, 0.4, (1, MAX_BLKS, IDX_HD)).astype(np.float16), device="CUDA").realize()
    ring_d = Tensor(rng.normal(0.0, 0.4, (1, RING_S, IDX_HD)).astype(np.float16), device="CUDA").realize()
    ikn_d = Tensor(rng.uniform(0.5, 1.5, (IDX_HD,)).astype(np.float32), device="CUDA").realize()
    rc_d = Tensor(rng.normal(0.0, 1.0, (MAX_BLKS * CR, ROPE_D)).astype(np.float32), device="CUDA").realize()
    rs_d = Tensor(rng.normal(0.0, 1.0, (MAX_BLKS * CR, ROPE_D)).astype(np.float32), device="CUDA").realize()

    for T_tr in (4, 8):
      iq_tr = Tensor(rng.normal(0.0, 0.4, (1, T_tr, IDX_H, IDX_HD)).astype(np.float32), device="CUDA").realize()
      tikv = Tensor(rng.normal(0.0, 0.4, (1, T_tr, IDX_HD)).astype(np.float16), device="CUDA").realize()
      anc_pack = sum(i << (3 * i) for i in range(T_tr))
      deps = [0, 1, 1, 2] if T_tr == 4 else [0, 1, 1, 2, 2, 2, 3, 4]
      tm_np = np.array([[[(-1 if t == 0 else (t - 1) // 2), deps[t], 0, anc_pack] for t in range(T_tr)]], dtype=np.int32)
      tm_d = Tensor(tm_np, device="CUDA").realize()
      pos_d = Tensor(np.array([1047552, T_tr, 0, 0], dtype=np.int32), device="CUDA").realize()

      got_sb, got_sm = cuda_qsa_indexer_topk_tree(
        iq_tr, k1m_tr, ring_d, tikv, ikn_d, rc_d, rs_d, pos_d, tm_d,
        BUDGET, CR, IDX_H, IDX_HD, ROPE_D, 1e-6, scratch={},
      )

      nc, sc_s, ne, se_s = build_qsa_idx_score_tree_srcs(BUDGET, CR, IDX_H, IDX_HD, ROPE_D, MAX_BLKS, RING_S, 1e-6, T_per_req=T_tr)
      nt, st_s = build_qsa_idx_radix_topk_tree_src(BUDGET, CR, MAX_BLKS, T_per_req=T_tr)
      lc, le, lt = _compile_cuda("CUDA", nc, sc_s), _compile_cuda("CUDA", ne, se_s), _compile_cuda("CUDA", nt, st_s)
      sc_ref = Tensor.zeros((T_tr, MAX_BLKS), dtype=dtypes.float32, device="CUDA")
      sb_ref = Tensor.zeros((T_tr, BUDGET // CR), dtype=dtypes.int32, device="CUDA")
      sm_ref = Tensor.zeros((T_tr, 2), dtype=dtypes.int32, device="CUDA")
      g0_c = min(ceildiv(MAX_BLKS, 4), 256 if T_tr <= 2 else (128 if T_tr <= 6 else 64))
      extra_blks = ceildiv(T_tr + CR - 1, CR)
      sc1 = sc_ref.custom_kernel(iq_tr, k1m_tr, pos_d, tm_d, fxn=lambda *u: UOp(Ops.PROGRAM, src=(
        (sk := UOp.sink(*(x.base for x in u), UOp.special(128, "lidx0"), UOp.special(g0_c, "gidx0"), UOp.special(T_tr, "gidx1"), arg=KernelInfo(name=nc, estimates=Estimates(ops=1, mem=1)))),
        UOp(Ops.LINEAR, src=(*sk.src, sk)), UOp(Ops.SOURCE, arg=sc_s), UOp(Ops.BINARY, arg=lc),
      )))[0]
      sc2 = sc1.custom_kernel(iq_tr, ring_d, tikv, ikn_d, rc_d, rs_d, pos_d, tm_d, fxn=lambda *u: UOp(Ops.PROGRAM, src=(
        (sk := UOp.sink(*(x.base for x in u), UOp.special(128, "lidx0"), UOp.special(extra_blks, "gidx0"), UOp.special(T_tr, "gidx1"), arg=KernelInfo(name=ne, estimates=Estimates(ops=1, mem=1)))),
        UOp(Ops.LINEAR, src=(*sk.src, sk)), UOp(Ops.SOURCE, arg=se_s), UOp(Ops.BINARY, arg=le),
      )))[0]
      res_r = sb_ref.custom_kernel(sm_ref, sc2, pos_d, tm_d, fxn=lambda *u: UOp(Ops.PROGRAM, src=(
        (sk := UOp.sink(*(x.base for x in u), UOp.special(256, "lidx0"), UOp.special(1, "gidx0"), UOp.special(T_tr, "gidx1"), arg=KernelInfo(name=nt, estimates=Estimates(ops=1, mem=1)))),
        UOp(Ops.LINEAR, src=(*sk.src, sk)), UOp(Ops.SOURCE, arg=st_s), UOp(Ops.BINARY, arg=lt),
      )))
      Tensor.realize(got_sb, got_sm, res_r[0], res_r[1])
      self.assertTrue(np.array_equal(got_sm.numpy(), res_r[1].numpy()), f"tree T={T_tr}: sel_meta mismatch")
      self.assertTrue(np.array_equal(got_sb.numpy(), res_r[0].numpy()), f"tree T={T_tr}: sel_blocks mismatch")

  def test_18_step3_6_kernel_parity(self):
    rng = np.random.default_rng(20261208)

    # 1. QSA 128t TC Split-K Union: boundary/overlap/early-exit across B in (1, 3, 4), T in (4, 8)
    H_Q, H_KV, HD, CR, BTOPK, MAX_CTX = 16, 2, 256, 4, 64, 512
    kv_g = H_Q // H_KV
    kk_np = (rng.standard_normal((4, H_KV, MAX_CTX, HD)) * 0.25).astype(np.float16)
    kv_np = (rng.standard_normal((4, H_KV, MAX_CTX, HD)) * 0.25).astype(np.float16)
    kk_t = Tensor(kk_np, device="CUDA").realize()
    kv_t = Tensor(kv_np, device="CUDA").realize()
    for B, T in ((1, 4), (3, 8), (4, 8)):
      q_np = (rng.standard_normal((B, T, H_Q, HD)) * 0.25).astype(np.float32)
      g_np = (rng.standard_normal((B, T, H_Q, HD)) * 0.5).astype(np.float32)
      sb_np = np.zeros((B * T, BTOPK), dtype=np.int32)
      sm_np = np.zeros((B * T, 2), dtype=np.int32)
      tm_np = np.zeros((B, T, 4), dtype=np.int32)
      # Test overlapping blocks, disjoint blocks, tail overlap, nv<=4 early-exit (r=1 when B>=3), padded sp=-1 (r=3 when B=4)
      pos_rows = []
      for r in range(B):
        if B == 4 and r == 3:
          pos_rows.append([-1, 0, r, 0])
          continue
        nv_r = 2 if (T == 8 and B >= 3 and r == 1) else (min(3, T) if (T == 8 and r == 2) else T)
        sp_r = 128 + r * 19 + (1 if r % 2 == 0 else 0)  # test aligned & unaligned sp boundary
        sp_full = sp_r // CR
        pos_rows.append([sp_r, nv_r, r, 0])
        pars = [-1] + [max(0, t // 2 - (1 if t % 2 == 0 else 0)) for t in range(1, T)]
        for t in range(T):
          path = [0]
          if t > 0:
            cur = t
            chain = []
            while cur >= 0:
              chain.append(cur)
              cur = pars[cur]
            path = list(reversed(chain))
          pck = sum((nd & 7) << (3 * d) for d, nd in enumerate(path))
          tm_np[r, t] = [pars[t], len(path) - 1, 0, pck]
          b = r * T + t
          if T == 8 and r == 0 and t == 5:
            sm_np[b] = [-1, sp_r]  # mixed dense + sparse within same slot
            continue
          if t % 2 == 0:
            blks = [1, 2, 5 + (t % 3), 10] + ([sp_full] if sp_r % CR != 0 else [])
          else:
            blks = [2, 3, 7 + t, 10]
          blks = sorted(set(blk for blk in blks if blk < (sp_r + CR - 1) // CR))
          sb_np[b, : len(blks)] = blks
          sm_np[b] = [len(blks), sp_r]
      got = cuda_qsa_flash_attn_tree(
        Tensor(q_np, device="CUDA").realize(), Tensor(g_np, device="CUDA").realize(),
        kk_t, kv_t, Tensor(sb_np, device="CUDA").realize(), Tensor(sm_np, device="CUDA").realize(),
        Tensor(np.array(pos_rows, dtype=np.int32), device="CUDA").realize(),
        Tensor(tm_np, dtype=dtypes.int32, device="CUDA").realize(),
        H_Q, H_KV, HD, CR, BTOPK,
      ).numpy().reshape(B, T, H_Q, HD)
      for r, (sp_r, nv_r, slot_r, _) in enumerate(pos_rows):
        if sp_r < 0:
          continue
        sp_full = sp_r // CR
        sp_floor = sp_full * CR
        for t in range(nv_r):
          b = r * T + t
          ns, ts = int(sm_np[b, 0]), int(sm_np[b, 1])
          dep, ap = int(tm_np[r, t, 1]), int(tm_np[r, t, 3])
          blk_set = set(range(sp_full)) if ns < 0 else set(int(blk) for blk in sb_np[b, :ns])
          p_list = [blk * CR + j for blk in sorted(b_i for b_i in blk_set if b_i < sp_full) for j in range(CR)]
          for p_log in range(sp_floor, sp_r + dep + 1):
            if (ns < 0) or (p_log >= ts) or ((p_log // CR) in blk_set):
              p_list.append(p_log if p_log < sp_r else sp_r + ((ap >> (3 * (p_log - sp_r))) & 7))
          p_arr = np.array(p_list, dtype=np.int32)
          for h in range(H_Q):
            hkv = h // kv_g
            kf = kk_np[slot_r, hkv, p_arr, :].astype(np.float64)
            vf = kv_np[slot_r, hkv, p_arr, :].astype(np.float64)
            qf = q_np[r, t, h, :].astype(np.float64) / (HD ** 0.5)
            sc = kf @ qf
            sc -= np.max(sc)
            w = np.exp(sc)
            w /= np.sum(w)
            sig = 1.0 / (1.0 + np.exp(-g_np[r, t, h, :].astype(np.float64)))
            ref = (w @ vf) * sig
            np.testing.assert_allclose(got[r, t, h], ref, rtol=2e-3, atol=2e-3, err_msg=f"QSA union B={B} T={T} r={r} t={t} h={h}")

    # 2. Fused Router TopK + Group Sort (0-ULP vs unfused, incl. tied logits) & cuda_bf16_router_tc
    E_m, K_m, D_x = 256, 8, 2048
    for M_r in (2, 4, 8, 9, 12, 16, 24, 32):
      lg_np = rng.standard_normal((M_r, E_m + 1)).astype(np.float32) * 1.5
      lg_np[0, 10:16] = lg_np[0, 10]  # exact tie-breaking check (lowest index wins)
      lg_t = Tensor(np.ascontiguousarray(lg_np[:, :E_m]), device="CUDA").realize()
      lg_strided = Tensor(lg_np, device="CUDA").realize()
      sel_ref, wt_ref = cuda_router_topk(lg_t, k=K_m, norm_topk=True, num_experts=E_m)
      ae_ref, ao_ref, sp_ref = cuda_moe_group_sort_compact(sel_ref, None, E=E_m, K=K_m, M=M_r)
      wt_fus, ae_fus, ao_fus, sp_fus = cuda_router_topk_group_sort_compact(lg_strided, E=E_m, K=K_m, M=M_r, norm_topk=True)
      Tensor.realize(wt_ref, ae_ref, ao_ref, sp_ref, wt_fus, ae_fus, ao_fus, sp_fus)
      ae_n, ao_n = ae_fus.numpy(), ao_fus.numpy()
      spf_n, spr_n = sp_fus.numpy(), sp_ref.numpy()
      np.testing.assert_array_equal(wt_fus.numpy(), wt_ref.numpy())
      np.testing.assert_array_equal(ae_n, ae_ref.numpy())
      np.testing.assert_array_equal(ao_n, ao_ref.numpy())
      for ei in range(len(ae_n)):
        if ae_n[ei] < 0 or ao_n[ei + 1] <= ao_n[ei]:
          break
        np.testing.assert_array_equal(np.sort(spf_n[ao_n[ei] : ao_n[ei + 1]]), np.sort(spr_n[ao_n[ei] : ao_n[ei + 1]]))

      if M_r >= 9:
        xr_np = rng.standard_normal((M_r, D_x)).astype(np.float32) * 0.3
        xr_t = Tensor(xr_np, device="CUDA").realize()
        sp_tr, tm_tr, tc_tr, xb_tr = cuda_moe_group_sort_tiles_xbf16(sel_ref, xr_t, E=E_m, K=K_m, M=M_r, tile_m=16)
        wt_tf, sp_tf, tm_tf, tc_tf, xb_tf = cuda_router_topk_group_sort_tiles_xbf16(lg_strided, xr_t, E=E_m, K=K_m, M=M_r, tile_m=16, norm_topk=True)
        Tensor.realize(sp_tr, tm_tr, tc_tr, xb_tr, wt_tf, sp_tf, tm_tf, tc_tf, xb_tf)
        tc_val = int(tc_tr.numpy()[0])
        tmf_n = tm_tf.numpy()[:tc_val]
        sptf_n, sptr_n = sp_tf.numpy(), sp_tr.numpy()
        np.testing.assert_array_equal(wt_tf.numpy(), wt_ref.numpy())
        np.testing.assert_array_equal(tc_tf.numpy(), tc_tr.numpy())
        np.testing.assert_array_equal(tmf_n, tm_tr.numpy()[:tc_val])
        for _eid, off, cnt in tmf_n:
          np.testing.assert_array_equal(np.sort(sptf_n[off : off + cnt]), np.sort(sptr_n[off : off + cnt]))
        np.testing.assert_array_equal(xb_tf.numpy(), xb_tr.numpy())

    w_rtr = (rng.standard_normal((257, 2048)) * 0.05).astype(np.float32)
    w_rtr_u16 = (w_rtr.view(np.uint32) >> 16).astype(np.uint16)
    w_rtr_f64 = ((w_rtr_u16.astype(np.uint32) << 16).view(np.float32)).astype(np.float64)
    w_rtr_t = Tensor(w_rtr_u16, dtype=dtypes.uint16, device="CUDA").bitcast(dtypes.bfloat16).realize()
    for M_rt in (12, 16, 24, 32):
      xr_np = (rng.standard_normal((M_rt, 2048)) * 0.3).astype(np.float32)
      got_rt = cuda_bf16_router_tc(w_rtr_t, Tensor(xr_np, device="CUDA").realize()).numpy()
      ref_rt = xr_np.astype(np.float64) @ w_rtr_f64.T
      cos_rt = float(np.dot(got_rt.ravel(), ref_rt.ravel()) / (np.linalg.norm(got_rt) * np.linalg.norm(ref_rt) + 1e-12))
      self.assertGreaterEqual(cos_rt, 0.999999)
      self.assertLessEqual(float(np.max(np.abs(got_rt - ref_rt))), 1e-3)

    # 3. bf16x_hc_down_inj K-split (real I=8192, M=16, 24, 32) & MXFP8 SHX (M=12, 24, 32, pos_buf, prefer_bf16tc)
    LR, HC, I_hc = 144, 4, 8192
    w_hc = (rng.standard_normal((LR + HC, I_hc)) * 0.05).astype(np.float32)
    w_hc_u16 = (w_hc.view(np.uint32) >> 16).astype(np.uint16)
    w_hc_ex = ((w_hc_u16.astype(np.uint32) << 16).view(np.float32)).astype(np.float64)
    sm_hc, ex_hc, hd_hc, rw_hc, _, _ = pack_bf16_to_bf16x(Tensor(w_hc_u16, dtype=dtypes.uint16, device="CUDA").realize(), LR + HC, I_hc)
    for M_hc in (16, 24, 32):
      x_hc = (rng.standard_normal((M_hc, I_hc)) * 0.2).astype(np.float32)
      mid_t, inj_t = cuda_bf16x_hc_down_inj(sm_hc, ex_hc, hd_hc, rw_hc, Tensor(x_hc, device="CUDA").realize(), M=M_hc, LR=LR, HC=HC, I=I_hc, has_inject=True)
      Tensor.realize(mid_t, inj_t)
      ref_hc = (x_hc.astype(np.float64) @ w_hc_ex.T) / float(HC)
      ref_mid = ref_hc[:, :LR] / (1.0 + np.exp(-ref_hc[:, :LR]))
      ref_inj = 2.0 / (1.0 + np.exp(-ref_hc[:, LR:]))
      mid_g, inj_g = mid_t.numpy(), inj_t.numpy()
      self.assertGreaterEqual(float(np.dot(mid_g.ravel(), ref_mid.ravel()) / (np.linalg.norm(mid_g) * np.linalg.norm(ref_mid))), 0.9999)
      self.assertGreaterEqual(float(np.dot(inj_g.ravel(), ref_inj.ravel()) / (np.linalg.norm(inj_g) * np.linalg.norm(ref_inj))), 0.9999)

    for O_m, I_m in ((8192, 2048), (2048, 4096)):
      w_f = (rng.standard_normal((O_m, I_m)) * 0.05).astype(np.float32)
      w_u8, s_u8 = quantize_mxfp8_np(w_f)
      w_dq = dequant_mxfp8(w_u8, s_u8).astype(np.float64)
      wt, st = Tensor(w_u8, device="CUDA").realize(), Tensor(s_u8, device="CUDA").realize()
      for M_m in (12, 24, 32):
        x_np = (rng.standard_normal((M_m, I_m)) * 0.3).astype(np.float32)
        xt = Tensor(x_np, device="CUDA").realize()
        ref = x_np.astype(np.float64) @ w_dq.T
        for pbf in (True, False) if M_m == 12 else (False,):
          got = cuda_mxfp8_dense_gemm(wt, st, xt, prefer_bf16tc=pbf).numpy()
          self.assertGreaterEqual(float(np.dot(got.ravel(), ref.ravel()) / (np.linalg.norm(got) * np.linalg.norm(ref) + 1e-12)), 0.9999)
        m_act = M_m - 3
        pb = Tensor(np.array([0, m_act, 0, 0], dtype=np.int32), device="CUDA").realize()
        got_pb = cuda_mxfp8_dense_gemm(wt, st, xt, pos_buf=pb).numpy()[:m_act]
        self.assertGreaterEqual(float(np.dot(got_pb.ravel(), ref[:m_act].ravel()) / (np.linalg.norm(got_pb) * np.linalg.norm(ref[:m_act]) + 1e-12)), 0.9999)

    # 3b. cuda_mxfp8_gate_up_silu with prefer_bf16tc=True at M=12
    O_sh, I_sh = 1024, 2048
    wgu_f = (rng.standard_normal((2 * O_sh, I_sh)) * 0.05).astype(np.float32)
    wgu_u8, sgu_u8 = quantize_mxfp8_np(wgu_f)
    wgu_dq = dequant_mxfp8(wgu_u8, sgu_u8).astype(np.float64)
    wgu_t, sgu_t = Tensor(wgu_u8, device="CUDA").realize(), Tensor(sgu_u8, device="CUDA").realize()
    for M_sh in (12,):
      x_sh = (rng.standard_normal((M_sh, I_sh)) * 0.25).astype(np.float32)
      got_sh = cuda_mxfp8_gate_up_silu(wgu_t, sgu_t, Tensor(x_sh, device="CUDA").realize(), prefer_bf16tc=True).numpy()
      gu_ref = x_sh.astype(np.float64) @ wgu_dq.T
      g_ref, u_ref = gu_ref[:, :O_sh], gu_ref[:, O_sh:]
      ref_sh = (g_ref / (1.0 + np.exp(-g_ref))) * u_ref
      self.assertGreaterEqual(float(np.dot(got_sh.ravel(), ref_sh.ravel()) / (np.linalg.norm(got_sh) * np.linalg.norm(ref_sh) + 1e-12)), 0.9999)

    # 4. CUDA min_p=1.0 filtering parity (df2_filter_top16 & df2_filter_row across draft + accept kernels)
    vocab_mp, rank_mp = 64, 256
    zero_g = Tensor.zeros((1, rank_mp), dtype=dtypes.float32, device="CUDA").realize()
    zero_pred = Tensor.zeros((vocab_mp, rank_mp), dtype=dtypes.bfloat16, device="CUDA").realize()
    zero_succ = Tensor.zeros((vocab_mp, rank_mp), dtype=dtypes.bfloat16, device="CUDA").realize()
    logits_8020 = np.full((1, vocab_mp), -40.0, dtype=np.float32)
    logits_8020[0, 5] = float(np.log(0.8))
    logits_8020[0, 6] = float(np.log(0.2))
    anc_mp = Tensor(np.array([1], dtype=np.int32), dtype=dtypes.int32, device="CUDA").realize()
    keys_mp = np.array([[1234567, 0, np.float32(1.0).view(np.int32), 1, np.float32(1.0).view(np.int32), np.float32(1.0).view(np.int32), 0]], dtype=np.int32)
    _, _, cid_s, cpr_s = cuda_dflash2_top16_select(
      Tensor(logits_8020, device="CUDA").realize(), zero_g, anc_mp, zero_pred, zero_succ,
      Tensor(keys_mp, dtype=dtypes.int32, device="CUDA").realize(), vocab_size=vocab_mp, cap=0.0, depth=1,
    )
    _, _, cid_t, cpr_t = cuda_dflash2_top16_tree_select(
      Tensor(logits_8020.repeat(7, axis=0), device="CUDA").realize(), Tensor.zeros((7, rank_mp), dtype=dtypes.float32, device="CUDA").realize(),
      anc_mp, zero_pred, zero_succ, Tensor(keys_mp, dtype=dtypes.int32, device="CUDA").realize(),
      vocab_size=vocab_mp, cap=0.0, block=8,
    )
    Tensor.realize(cid_s, cpr_s, cid_t, cpr_t)
    cid_sn, cpr_sn = cid_s.numpy()[0, 0], cpr_s.numpy()[0, 0]
    self.assertAlmostEqual(float(cpr_sn[cid_sn == 5][0]), 1.0, places=5)
    self.assertEqual(float(cpr_sn[cid_sn == 6][0]), 0.0)
    cid_tn, cpr_tn = cid_t.numpy()[0, 0], cpr_t.numpy()[0, 0]
    self.assertAlmostEqual(float(cpr_tn[cid_tn == 5][0]), 1.0, places=5)
    self.assertEqual(float(cpr_tn[cid_tn == 6][0]), 0.0)

    # Verification accept kernels (block & tree): draft [5] (100% after min_p=1) vs target [0.8 on tok 7, 0.2 on tok 5] -> bonus MUST always be 7!
    tv_mp = np.full((1, 2, 16), -40.0, dtype=np.float32)
    ti_mp = np.broadcast_to(np.arange(16, dtype=np.int32)[None, None, :], (1, 2, 16)).copy()
    tv_mp[0, :, 7] = float(np.log(0.8))
    tv_mp[0, :, 5] = float(np.log(0.2))
    ci_ab = np.zeros((1, 1, 16), dtype=np.int32)
    cp_ab = np.zeros((1, 1, 16), dtype=np.float32)
    ci_ab[0, 0, 0] = 6  # filtered draft proposes token 6 (miss) so position 0 resamples bonus from filtered target
    cp_ab[0, 0, 0] = 1.0
    ap_mp = Qwen4TinygradModel._pack_dflash2_accept_params([0], [1], [1.0], [1.0], [1.0], [0], [123456], [1])
    pk_ab, im_ab = cuda_dflash2_accept_block(
      Tensor(np.array([[1, 6]], dtype=np.int32), device="CUDA").realize(),
      Tensor(tv_mp, device="CUDA").realize(), Tensor(ti_mp, dtype=dtypes.int32, device="CUDA").realize(),
      Tensor(ci_ab, dtype=dtypes.int32, device="CUDA").realize(), Tensor(cp_ab, device="CUDA").realize(),
      Tensor(ap_mp, dtype=dtypes.int32, device="CUDA").realize(),
      Tensor.zeros((1, 3), dtype=dtypes.int32, device="CUDA").realize(),
      Tensor.zeros((1, 4), dtype=dtypes.int32, device="CUDA").realize(),
    )
    tv_tr_mp = Tensor(np.broadcast_to(tv_mp[:, :1, :], (1, 4, 16)).copy(), device="CUDA").realize()
    ti_tr_mp = Tensor(np.broadcast_to(ti_mp[:, :1, :], (1, 4, 16)).copy(), dtype=dtypes.int32, device="CUDA").realize()
    ci_tr_mp = Tensor(np.broadcast_to(ci_ab, (1, 3, 16)).copy(), dtype=dtypes.int32, device="CUDA").realize()
    cp_tr_mp = Tensor(np.broadcast_to(cp_ab, (1, 3, 16)).copy(), device="CUDA").realize()
    tmeta_mp = Tensor(np.array([[[-1, 0, 1, 0], [0, 1, 3, 1 << 3], [0, 1, 5, 2 << 3], [0, 1, 9, 3 << 3]]], dtype=np.int32), dtype=dtypes.int32, device="CUDA").realize()
    ttok_mp = Tensor(np.array([[1, 6, 6, 6]], dtype=np.int32), dtype=dtypes.int32, device="CUDA").realize()
    pk_tr, _, _ = cuda_dflash2_accept_tree(
      ttok_mp, tmeta_mp, tv_tr_mp, ti_tr_mp, ci_tr_mp, cp_tr_mp,
      Tensor(ap_mp, dtype=dtypes.int32, device="CUDA").realize(),
      Tensor.zeros((1, 7), dtype=dtypes.int32, device="CUDA").realize(),
      Tensor.zeros((1, 4), dtype=dtypes.int32, device="CUDA").realize(),
      Tensor.zeros((1, 4), dtype=dtypes.int32, device="CUDA").realize(),
    )
    Tensor.realize(pk_ab, pk_tr)
    self.assertEqual(int(pk_ab.numpy()[0, 1]), 7)
    self.assertEqual(int(pk_tr.numpy()[0, 3]), 7)


if __name__ == "__main__":
  unittest.main(verbosity=2)
