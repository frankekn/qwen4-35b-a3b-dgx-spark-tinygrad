"""Unit and 4L model parity tests for circular ring-buffer GDN/PLE conv1d kernels."""

from __future__ import annotations

import gc
import json
import os
from pathlib import Path
import shutil
import struct
import unittest

import numpy as np
from tinygrad import Device, Tensor, dtypes

from cuda_kernels_qwen4 import (
  cuda_causal_conv1d_silu_inplace,
  cuda_causal_conv1d_silu_ring_inplace,
  cuda_causal_conv1d_silu_ring_verify_batch,
  cuda_causal_conv1d_silu_ring_verify_tree,
  cuda_causal_conv1d_silu_verify_batch,
  cuda_causal_conv1d_silu_verify_tree,
  cuda_conv1d_ring_tree_commit,
)
from cuda_runtime import _supports_hw_fp4, _supports_sm12x_block_scaled_mma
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
  pack_bf16_to_bf16x,
)
from ple_nvme import PLEStorage
from quant_sm121 import quantize_mxfp8_np, quantize_nvfp4_np

SCRATCH = Path(__file__).resolve().parent / ".test_scratch"


def _bf16_t(arr: np.ndarray) -> Tensor:
  f32 = np.asarray(arr, dtype=np.float32)
  u16 = (f32.view(np.uint32) >> 16).astype(np.uint16)
  return Tensor(u16, dtype=dtypes.uint16, device="CUDA").realize()


def _mxfp8_w(rng: np.random.Generator, out_dim: int, in_dim: int, scale: float = 0.03) -> MXFP8Weight:
  q, s = quantize_mxfp8_np((rng.standard_normal((out_dim, in_dim)) * scale).astype(np.float32))
  return MXFP8Weight(w=Tensor(q, dtype=dtypes.uint8, device="CUDA").realize(), s=Tensor(s, dtype=dtypes.uint8, device="CUDA").realize())


def _nvfp4_stack_tiled(rng: np.random.Generator, num_exp: int, out_dim: int, in_dim: int, tile: int = 8) -> NVFP4ExpertStack:
  w_sub = np.empty((tile, out_dim, in_dim // 2), dtype=np.uint8)
  s_sub = np.empty((tile, out_dim, in_dim // 16), dtype=np.uint8)
  s2_sub = np.empty((tile,), dtype=np.float32)
  for e in range(tile):
    w_sub[e], s_sub[e], s2_sub[e] = quantize_nvfp4_np((rng.standard_normal((out_dim, in_dim)) * 0.03).astype(np.float32))
  rep = (num_exp + tile - 1) // tile
  return NVFP4ExpertStack(
    w=Tensor(np.ascontiguousarray(np.tile(w_sub, (rep, 1, 1))[:num_exp]), dtype=dtypes.uint8, device="CUDA").realize(),
    s=Tensor(np.ascontiguousarray(np.tile(s_sub, (rep, 1, 1))[:num_exp]), dtype=dtypes.uint8, device="CUDA").realize(),
    s2=Tensor(np.ascontiguousarray(np.tile(s2_sub, (rep,))[:num_exp]), dtype=dtypes.float32, device="CUDA").realize(),
  )


def _hc_w(rng: np.random.Generator, hc: int, dim: int, lr: int, has_inject: bool = True) -> GatedResidualWeights:
  return GatedResidualWeights(
    hc_norm_w=Tensor((rng.standard_normal((hc * dim,)) * 0.05 + 1.0).astype(np.float32), device="CUDA").realize(),
    down_w=_bf16_t(rng.standard_normal((lr, hc * dim)) * 0.03),
    up_w=_bf16_t(rng.standard_normal((hc * dim, lr)) * 0.03),
    inject_w=_bf16_t(rng.standard_normal((hc, hc * dim)) * 0.03) if has_inject else None,
    has_inject=has_inject,
  )


def _write_safetensors_bf16(path: Path, tensors: dict[str, np.ndarray]) -> None:
  hdr: dict[str, object] = {}
  chunks: list[bytes] = []
  off = 0
  for name, arr in tensors.items():
    f32 = np.ascontiguousarray(arr, dtype=np.float32)
    u16 = (f32.view(np.uint32) >> 16).astype("<u2")
    raw = u16.tobytes()
    hdr[name] = {"dtype": "BF16", "shape": list(f32.shape), "data_offsets": [off, off + len(raw)]}
    chunks.append(raw)
    off += len(raw)
  h_bytes = json.dumps(hdr, separators=(",", ":")).encode("utf-8")
  h_bytes += b" " * ((-len(h_bytes)) % 8)
  with open(path, "wb") as f:
    f.write(struct.pack("<Q", len(h_bytes)))
    f.write(h_bytes)
    for c in chunks:
      f.write(c)


def _evict_file(path: Path) -> None:
  fd = os.open(str(path), os.O_RDONLY)
  try:
    os.fsync(fd)
    if hasattr(os, "posix_fadvise") and hasattr(os, "POSIX_FADV_DONTNEED"):
      os.posix_fadvise(fd, 0, path.stat().st_size, os.POSIX_FADV_DONTNEED)
  finally:
    os.close(fd)


class TestConvRingQwen4(unittest.TestCase):
  def setUp(self) -> None:
    self.work_dir = SCRATCH / f"conv_ring_{self._testMethodName}"
    self.work_dir.mkdir(parents=True, exist_ok=True)

  def tearDown(self) -> None:
    gc.collect()
    try:
      Device["CUDA"].synchronize()
      Device["CUDA"].allocator.free_cache()
    except Exception:
      pass
    shutil.rmtree(self.work_dir, ignore_errors=True)

  def test_01_ring_kernel_parity_d1_d3(self) -> None:
    rng = np.random.default_rng(71)
    for D, R, C, X_STRIDE in ((1, 16, 256, 384), (3, 32, 256, 256)):
      K = 4
      S_LEN = (K - 1) * D
      B_MAX = 4
      w_np = (rng.standard_normal((C, K)) * 0.2).astype(np.float32)
      w_t = Tensor(w_np, dtype=dtypes.float32, device="CUDA").realize()

      st_leg = Tensor.zeros((B_MAX, S_LEN, C), dtype=dtypes.float32, device="CUDA").realize()
      st_rng = Tensor.zeros((B_MAX, R, C), dtype=dtypes.float32, device="CUDA").realize()

      # 1. Chunk 1: T=16 (scalar inplace path), n_tok=13 on slot 1 via use_slot_id
      x1_np = rng.standard_normal((1, 16, X_STRIDE)).astype(np.float32)
      x1_t = Tensor(x1_np, dtype=dtypes.float32, device="CUDA").realize()
      pb1 = Tensor(np.array([0, 13, 1, 0], dtype=np.int32), dtype=dtypes.int32, device="CUDA").realize()
      y1_leg = cuda_causal_conv1d_silu_inplace(x1_t, w_t, st_leg, pb1, dilation=D, x_stride=X_STRIDE, use_slot_id=True)
      y1_rng = cuda_causal_conv1d_silu_ring_inplace(x1_t, w_t, st_rng, pb1, dilation=D, x_stride=X_STRIDE, use_slot_id=True)
      Tensor.realize(y1_leg, y1_rng)
      self.assertEqual(float(np.max(np.abs(y1_leg.numpy()[:, :13] - y1_rng.numpy()[:, :13]))), 0.0)

      # 2. Chunk 2: T=128 (parallel PAR path!), n_tok=25 crossing R=16 and R=32 wraparound!
      x2_np = rng.standard_normal((1, 128, X_STRIDE)).astype(np.float32)
      x2_t = Tensor(x2_np, dtype=dtypes.float32, device="CUDA").realize()
      pb2 = Tensor(np.array([13, 25, 1, 0], dtype=np.int32), dtype=dtypes.int32, device="CUDA").realize()
      y2_leg = cuda_causal_conv1d_silu_inplace(x2_t, w_t, st_leg, pb2, dilation=D, x_stride=X_STRIDE, use_slot_id=True)
      y2_rng = cuda_causal_conv1d_silu_ring_inplace(x2_t, w_t, st_rng, pb2, dilation=D, x_stride=X_STRIDE, use_slot_id=True)
      Tensor.realize(y2_leg, y2_rng)
      self.assertEqual(float(np.max(np.abs(y2_leg.numpy()[:, :25] - y2_rng.numpy()[:, :25]))), 0.0)

      # 3. Chunk 3: T=128 full chunk across multiple PAR blocks (BT=64 -> tb=0 and tb=1)
      x3_np = rng.standard_normal((1, 128, X_STRIDE)).astype(np.float32)
      x3_t = Tensor(x3_np, dtype=dtypes.float32, device="CUDA").realize()
      pb3 = Tensor(np.array([38, 128, 1, 0], dtype=np.int32), dtype=dtypes.int32, device="CUDA").realize()
      y3_leg = cuda_causal_conv1d_silu_inplace(x3_t, w_t, st_leg, pb3, dilation=D, x_stride=X_STRIDE, use_slot_id=True)
      y3_rng = cuda_causal_conv1d_silu_ring_inplace(x3_t, w_t, st_rng, pb3, dilation=D, x_stride=X_STRIDE, use_slot_id=True)
      Tensor.realize(y3_leg, y3_rng)
      self.assertEqual(float(np.max(np.abs(y3_leg.numpy() - y3_rng.numpy()))), 0.0)

      # 4. Single-token decode loop across wraparound (pos = 166 .. 205)
      for step_i in range(40):
        pos = 166 + step_i
        xd = Tensor(rng.standard_normal((1, 1, X_STRIDE)).astype(np.float32), dtype=dtypes.float32, device="CUDA").realize()
        pbd = Tensor(np.array([pos, 1, 1, 0], dtype=np.int32), dtype=dtypes.int32, device="CUDA").realize()
        yd_l = cuda_causal_conv1d_silu_inplace(xd, w_t, st_leg, pbd, dilation=D, x_stride=X_STRIDE, use_slot_id=True)
        yd_r = cuda_causal_conv1d_silu_ring_inplace(xd, w_t, st_rng, pbd, dilation=D, x_stride=X_STRIDE, use_slot_id=True)
        Tensor.realize(yd_l, yd_r)
        self.assertEqual(float(np.max(np.abs(yd_l.numpy() - yd_r.numpy()))), 0.0)

      # 5. batch_meta B=3 (slots [1, 3, 0], with slot 0 reset at pos=0 and row 2 at slot=2 inactive pos=-1)
      for step_i in range(12):
        xb = Tensor(rng.standard_normal((4, 1, X_STRIDE)).astype(np.float32), dtype=dtypes.float32, device="CUDA").realize()
        meta = np.array([
          [206 + step_i, 1, 1, 0],
          [step_i, 1, 3, 0],
          [-1, 0, 2, 0],
          [step_i, 1, 0, 0],
        ], dtype=np.int32)
        pbm = Tensor(meta, dtype=dtypes.int32, device="CUDA").realize()
        yb_l = cuda_causal_conv1d_silu_inplace(xb, w_t, st_leg, pbm, dilation=D, x_stride=X_STRIDE, batch_meta=True)
        yb_r = cuda_causal_conv1d_silu_ring_inplace(xb, w_t, st_rng, pbm, dilation=D, x_stride=X_STRIDE, batch_meta=True)
        Tensor.realize(yb_l, yb_r)
        self.assertEqual(float(np.max(np.abs(yb_l.numpy() - yb_r.numpy()))), 0.0)

      # 6. per_slot_pos B=4 (slots 0..3)
      for step_i in range(6):
        xp = Tensor(rng.standard_normal((4, 1, X_STRIDE)).astype(np.float32), dtype=dtypes.float32, device="CUDA").realize()
        pos_p = Tensor(np.array([12 + step_i, 218 + step_i, -1, 12 + step_i], dtype=np.int32), dtype=dtypes.int32, device="CUDA").realize()
        yp_l = cuda_causal_conv1d_silu_inplace(xp, w_t, st_leg, pos_p, dilation=D, x_stride=X_STRIDE, per_slot_pos=True)
        yp_r = cuda_causal_conv1d_silu_ring_inplace(xp, w_t, st_rng, pos_p, dilation=D, x_stride=X_STRIDE, per_slot_pos=True)
        Tensor.realize(yp_l, yp_r)
        self.assertEqual(float(np.max(np.abs(yp_l.numpy() - yp_r.numpy()))), 0.0)

  def test_02_ring_verify_batch_rollback_and_tree_commit(self) -> None:
    rng = np.random.default_rng(137)
    for D, R, C, X_STRIDE in ((1, 16, 256, 384), (3, 32, 256, 256)):
      K = 4
      S_LEN = (K - 1) * D
      B_MAX = 4
      T_V = 8
      w_np = (rng.standard_normal((C, K)) * 0.2).astype(np.float32)
      w_t = Tensor(w_np, dtype=dtypes.float32, device="CUDA").realize()

      st_leg = Tensor.zeros((B_MAX * T_V, S_LEN, C), dtype=dtypes.float32, device="CUDA").realize()
      st_rng = Tensor.zeros((B_MAX, R, C), dtype=dtypes.float32, device="CUDA").realize()

      # Warm up slots 0..3 past wraparound points
      init_pos = [R - 3, R - 2, 13, 29]
      for s, plen in enumerate(init_pos):
        xp = Tensor(rng.standard_normal((1, plen, X_STRIDE)).astype(np.float32), dtype=dtypes.float32, device="CUDA").realize()
        pb = Tensor(np.array([0, plen, s, 0], dtype=np.int32), dtype=dtypes.int32, device="CUDA").realize()
        yl = cuda_causal_conv1d_silu_inplace(xp, w_t, st_leg, pb, dilation=D, x_stride=X_STRIDE, use_slot_id=True)
        yr = cuda_causal_conv1d_silu_ring_inplace(xp, w_t, st_rng, pb, dilation=D, x_stride=X_STRIDE, use_slot_id=True)
        Tensor.realize(yl, yr)
        self.assertEqual(float(np.max(np.abs(yl.numpy() - yr.numpy()))), 0.0)

      # Snapshot canonical pre-verify state BEFORE verify_batch mutates st_leg[0..3]
      st_ref = Tensor(st_leg[:B_MAX].numpy().copy(), dtype=dtypes.float32, device="CUDA").realize()

      # Linear verify batch T_v=8 across slots [0, 1, 2, 3], then rollback to n_keep=[1, 3, 2, 5] + 4 decode steps
      xv = Tensor(rng.standard_normal((4, T_V, X_STRIDE)).astype(np.float32), dtype=dtypes.float32, device="CUDA").realize()
      meta_v = Tensor(np.array([
        [init_pos[0], T_V, 0, 0],
        [init_pos[1], T_V, 1, 0],
        [init_pos[2], T_V, 2, 0],
        [init_pos[3], T_V, 3, 0],
      ], dtype=np.int32), dtype=dtypes.int32, device="CUDA").realize()
      yvl, stl_after = cuda_causal_conv1d_silu_verify_batch(xv, w_t, st_leg, meta_v, max_batch=B_MAX, dilation=D, x_stride=X_STRIDE, state_t_v=T_V)
      yvr, str_after = cuda_causal_conv1d_silu_ring_verify_batch(xv, w_t, st_rng, meta_v, max_batch=B_MAX, dilation=D, x_stride=X_STRIDE)
      Tensor.realize(yvl, stl_after, yvr, str_after)
      self.assertEqual(float(np.max(np.abs(yvl.numpy() - yvr.numpy()))), 0.0)

      # Reference sequential inplace over accepted n_keep tokens per slot
      nkeeps = [1, 3, 2, 5]
      cur_pos = list(init_pos)
      xv_np = xv.numpy()
      for r, (s, nk) in enumerate(zip(range(4), nkeeps)):
        x_acc = Tensor(xv_np[r:r + 1, :nk], dtype=dtypes.float32, device="CUDA").realize()
        pb_acc = Tensor(np.array([cur_pos[r], nk, s, 0], dtype=np.int32), dtype=dtypes.int32, device="CUDA").realize()
        cuda_causal_conv1d_silu_inplace(x_acc, w_t, st_ref, pb_acc, dilation=D, x_stride=X_STRIDE, use_slot_id=True).realize()
        cur_pos[r] += nk

      # Now run 6 batch_meta decode steps WITHOUT copying ring conv state on rollback!
      for step_i in range(6):
        xd_np = rng.standard_normal((4, 1, X_STRIDE)).astype(np.float32)
        xd_t = Tensor(xd_np, dtype=dtypes.float32, device="CUDA").realize()
        m_dec = np.array([[cur_pos[r] + step_i, 1, r, 0] for r in range(4)], dtype=np.int32)
        pbd = Tensor(m_dec, dtype=dtypes.int32, device="CUDA").realize()
        y_ref = cuda_causal_conv1d_silu_inplace(xd_t, w_t, st_ref, pbd, dilation=D, x_stride=X_STRIDE, batch_meta=True)
        y_ring = cuda_causal_conv1d_silu_ring_inplace(xd_t, w_t, st_rng, pbd, dilation=D, x_stride=X_STRIDE, batch_meta=True)
        Tensor.realize(y_ref, y_ring)
        self.assertEqual(float(np.max(np.abs(y_ref.numpy() - y_ring.numpy()))), 0.0)
      cur_pos = [p + 6 for p in cur_pos]

      # Tree verify T_v=8 + tree commit for winning non-linear path across wraparound
      # Tree structure (per req): 0(root,dep=0), 1(p=0,dep=1), 2(p=0,dep=1), 3(p=1,dep=2), 4(p=2,dep=2),
      # 5(p=2,dep=2), 6(p=4,dep=3), 7(p=5,dep=3). Winning path: [0, 2, 4, 6] (n_keep=4).
      parents = [-1, 0, 0, 1, 2, 2, 4, 5]
      tmeta_rows = np.zeros((B_MAX, T_V, 4), dtype=np.int32)
      for nd in range(T_V):
        path = []
        p = nd
        while p >= 0:
          path.append(p)
          p = parents[p]
        path.reverse()
        dep = len(path) - 1
        anc_pack = 0
        for d_i, node_idx in enumerate(path):
          anc_pack |= (node_idx & 7) << (3 * d_i)
        tmeta_rows[:, nd, 0] = parents[nd]
        tmeta_rows[:, nd, 1] = dep
        tmeta_rows[:, nd, 2] = 0
        tmeta_rows[:, nd, 3] = anc_pack
      tmeta_t = Tensor(tmeta_rows, dtype=dtypes.int32, device="CUDA").realize()
      meta_tr = Tensor(np.array([
        [cur_pos[0], T_V, 0, 0],
        [-1, 0, 1, 0],
        [cur_pos[2], T_V, 2, 0],
        [0, T_V, 3, 0],
      ], dtype=np.int32), dtype=dtypes.int32, device="CUDA").realize()
      st_tr_leg = Tensor.zeros((B_MAX * T_V, S_LEN, C), dtype=dtypes.float32, device="CUDA").realize()
      st_tr_leg[:B_MAX].assign(st_ref).realize()
      st_tr_rng = Tensor(st_rng.numpy().copy(), dtype=dtypes.float32, device="CUDA").realize()
      tree_x_buf = Tensor.zeros((B_MAX, T_V, C), dtype=dtypes.float32, device="CUDA").realize()

      xt_np = rng.standard_normal((B_MAX, T_V, X_STRIDE)).astype(np.float32)
      xt_t = Tensor(xt_np, dtype=dtypes.float32, device="CUDA").realize()
      ytl, sttl_a = cuda_causal_conv1d_silu_verify_tree(xt_t, w_t, st_tr_leg, meta_tr, tmeta_t, max_batch=B_MAX, dilation=D, x_stride=X_STRIDE, state_t_v=T_V)
      ytr, tx_a = cuda_causal_conv1d_silu_ring_verify_tree(xt_t, w_t, st_tr_rng, tree_x_buf, meta_tr, tmeta_t, max_batch=B_MAX, dilation=D, x_stride=X_STRIDE)
      Tensor.realize(ytl, sttl_a, ytr, tx_a)
      self.assertEqual(float(np.max(np.abs(ytl.numpy() - ytr.numpy()))), 0.0)

      # Commit winning paths: slot 0 -> [0,2,4,6] (n_keep=4); slot 2 -> [0,1,3] (n_keep=3); slot 3 (pos=0) -> [0,2] (n_keep=2)
      def _pack(nodes: list[int]) -> int:
        v = 0
        for k_i, nd_i in enumerate(nodes):
          v |= (nd_i & 7) << (3 * k_i)
        return v

      cmeta_np = np.array([
        [cur_pos[0], 4, 0, _pack([0, 2, 4, 6])],
        [-1, 0, 1, -1],
        [cur_pos[2], 3, 2, _pack([0, 1, 3])],
        [0, 2, 3, _pack([0, 2])],
      ], dtype=np.int32)
      cmeta_t = Tensor(cmeta_np, dtype=dtypes.int32, device="CUDA").realize()
      cuda_conv1d_ring_tree_commit(st_tr_rng, tree_x_buf, cmeta_t, t_per_req=T_V).realize()

      # Sequential ground-truth commit + 10 decode steps
      st_tr_ref = Tensor(st_ref.numpy().copy(), dtype=dtypes.float32, device="CUDA").realize()
      for r, slot, sp_v, nodes in [(0, 0, cur_pos[0], [0, 2, 4, 6]), (2, 2, cur_pos[2], [0, 1, 3]), (3, 3, 0, [0, 2])]:
        xsel = np.ascontiguousarray(xt_np[r:r + 1, nodes])
        pb_s = Tensor(np.array([sp_v, len(nodes), slot, 0], dtype=np.int32), dtype=dtypes.int32, device="CUDA").realize()
        cuda_causal_conv1d_silu_inplace(Tensor(xsel, dtype=dtypes.float32, device="CUDA").realize(), w_t, st_tr_ref, pb_s, dilation=D, x_stride=X_STRIDE, use_slot_id=True).realize()

      post_pos = [cur_pos[0] + 4, cur_pos[1], cur_pos[2] + 3, 2]
      for step_i in range(10):
        xd2 = Tensor(rng.standard_normal((4, 1, X_STRIDE)).astype(np.float32), dtype=dtypes.float32, device="CUDA").realize()
        m2 = np.array([
          [post_pos[0] + step_i, 1, 0, 0],
          [-1, 0, 1, 0],
          [post_pos[2] + step_i, 1, 2, 0],
          [post_pos[3] + step_i, 1, 3, 0],
        ], dtype=np.int32)
        pbm2 = Tensor(m2, dtype=dtypes.int32, device="CUDA").realize()
        yr_l = cuda_causal_conv1d_silu_inplace(xd2, w_t, st_tr_ref, pbm2, dilation=D, x_stride=X_STRIDE, batch_meta=True)
        yr_r = cuda_causal_conv1d_silu_ring_inplace(xd2, w_t, st_tr_rng, pbm2, dilation=D, x_stride=X_STRIDE, batch_meta=True)
        Tensor.realize(yr_l, yr_r)
        self.assertEqual(float(np.max(np.abs(yr_l.numpy() - yr_r.numpy()))), 0.0)

  def test_03_4l_checkpoint_wraparound_and_spec_decode_switch(self) -> None:
    if not (_supports_sm12x_block_scaled_mma("CUDA") and _supports_hw_fp4("CUDA")):
      self.skipTest("Requires sm_121a CUDA NVFP4/MXFP8 support")
    rng = np.random.default_rng(2027)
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

    ple_bin = self.work_dir / "conv_ring_ple_mxfp8.bin"
    sizes = [251] * 16
    offsets = [i * 251 for i in range(16)]
    total_rows = sum(sizes)
    p8_w, p8_s = quantize_mxfp8_np((rng.standard_normal((total_rows, 128)) * 0.1).astype(np.float32))
    ple_raw = np.concatenate([p8_w, p8_s], axis=-1).tobytes()
    ple_bin.write_bytes(ple_raw + b"\x00" * ((-len(ple_raw)) % 4096))
    _evict_file(ple_bin)

    df_dir = self.work_dir / "dflash2_4l"
    df_dir.mkdir(parents=True, exist_ok=True)
    df_cfg = {
      "hidden_size": 2048,
      "vocab_size": cfg.vocab_size,
      "draft_vocab_size": cfg.vocab_size,
      "num_hidden_layers": 2,
      "intermediate_size": 512,
      "num_attention_heads": 16,
      "num_key_value_heads": 2,
      "head_dim": 128,
      "sliding_window": 2048,
      "is_causal": True,
      "rms_norm_eps": 1e-6,
      "rope_theta": 10000000.0,
      "has_embed_tokens": False,
      "dflash_config": {
        "block_size": 8,
        "target_layer_ids": [1, 2, 3],
        "mask_token_id": 1022,
        "conv_kernel_size": 2,
        "conv_group_size": 16,
        "selector_rank": 256,
        "selector_top_k": 16,
        "final_logit_softcapping": None,
      },
    }
    (df_dir / "config.json").write_text(json.dumps(df_cfg), encoding="utf-8")
    df_tensors: dict[str, np.ndarray] = {
      "fc.weight": rng.standard_normal((2048, 3 * 2048)) * 0.02,
      "hidden_norm.weight": rng.standard_normal((2048,)) * 0.05 + 1.0,
      "norm.weight": rng.standard_normal((2048,)) * 0.05 + 1.0,
      "candidate_selector.hidden_projection.weight": rng.standard_normal((256, 2048)) * 0.03,
      "candidate_selector.predecessor_codebook": rng.standard_normal((cfg.vocab_size, 256)) * 0.05,
      "candidate_selector.successor_codebook": rng.standard_normal((cfg.vocab_size, 256)) * 0.05,
    }
    for li in range(2):
      p = f"layers.{li}"
      df_tensors[f"{p}.input_layernorm.weight"] = rng.standard_normal((2048,)) * 0.05 + 1.0
      df_tensors[f"{p}.post_attention_layernorm.weight"] = rng.standard_normal((2048,)) * 0.05 + 1.0
      df_tensors[f"{p}.self_attn.q_proj.weight"] = rng.standard_normal((2048, 2048)) * 0.03
      df_tensors[f"{p}.self_attn.k_proj.weight"] = rng.standard_normal((256, 2048)) * 0.03
      df_tensors[f"{p}.self_attn.v_proj.weight"] = rng.standard_normal((256, 2048)) * 0.03
      df_tensors[f"{p}.self_attn.o_proj.weight"] = rng.standard_normal((2048, 2048)) * 0.03
      df_tensors[f"{p}.self_attn.q_norm.weight"] = rng.standard_normal((128,)) * 0.05 + 1.0
      df_tensors[f"{p}.self_attn.k_norm.weight"] = rng.standard_normal((128,)) * 0.05 + 1.0
      df_tensors[f"{p}.mlp.gate_proj.weight"] = rng.standard_normal((512, 2048)) * 0.03
      df_tensors[f"{p}.mlp.up_proj.weight"] = rng.standard_normal((512, 2048)) * 0.03
      df_tensors[f"{p}.mlp.down_proj.weight"] = rng.standard_normal((2048, 512)) * 0.03
      df_tensors[f"{p}.attention_conv.kernel_projection.weight"] = rng.standard_normal((512, 2048)) * 0.02
      df_tensors[f"{p}.mlp_conv.kernel_projection.weight"] = rng.standard_normal((512, 2048)) * 0.02
      ab = np.zeros((2, 2, 2048), dtype=np.float32)
      ab[:, 0, :] = 1.0 + rng.standard_normal((2, 2048)) * 0.05
      ab[:, 1, :] = rng.standard_normal((2, 2048)) * 0.05
      mb = np.zeros((2, 2, 2048), dtype=np.float32)
      mb[:, 0, :] = 1.0 + rng.standard_normal((2, 2048)) * 0.05
      mb[:, 1, :] = rng.standard_normal((2, 2048)) * 0.05
      df_tensors[f"{p}.attention_conv.base_kernel"] = ab
      df_tensors[f"{p}.mlp_conv.base_kernel"] = mb
    _write_safetensors_bf16(df_dir / "model.safetensors", df_tensors)

    layers: list[DecoderLayerWeights] = []
    for li, lt in enumerate(cfg.layer_types):
      ple_w = None
      if (li + 1) in cfg.ple_layer_ids:
        ple_w = PLEWeights(
          key_proj=_bf16_t(rng.standard_normal((8192, 2048)) * 0.02),
          value_proj=_bf16_t(rng.standard_normal((2048, 2048)) * 0.02),
          norm_key=Tensor((rng.standard_normal((8192,)) * 0.05 + 1.0).astype(np.float32), device="CUDA").realize(),
          norm_query=Tensor((rng.standard_normal((8192,)) * 0.05 + 1.0).astype(np.float32), device="CUDA").realize(),
          norm_conv=Tensor((rng.standard_normal((8192,)) * 0.05 + 1.0).astype(np.float32), device="CUDA").realize(),
          conv1d=Tensor((rng.standard_normal((8192, 4)) * 0.1).astype(np.float32), device="CUDA").realize(),
        )
      gdn_w = None
      qsa_w = None
      if lt == "linear_attention":
        gdn_w = GDNWeights(
          in_proj_qkv=_mxfp8_w(rng, 8192, 2048),
          in_proj_z=_mxfp8_w(rng, 4096, 2048),
          in_proj_b=_mxfp8_w(rng, 32, 2048, scale=0.2),
          in_proj_a=_mxfp8_w(rng, 32, 2048, scale=0.2),
          out_proj=_mxfp8_w(rng, 2048, 4096),
          conv1d=Tensor((rng.standard_normal((8192, 4)) * 0.1).astype(np.float32), device="CUDA").realize(),
          neg_exp_a=Tensor((-np.exp(rng.standard_normal((32,)) * 0.2 - 1.0)).astype(np.float32), device="CUDA").realize(),
          dt_bias=Tensor((rng.standard_normal((32,)) * 0.1).astype(np.float32), device="CUDA").realize(),
          norm_w=Tensor((rng.standard_normal((128,)) * 0.05 + 1.0).astype(np.float32), device="CUDA").realize(),
        )
      else:
        qsa_w = QSAWeights(
          q_proj=_mxfp8_w(rng, 8192, 2048),
          k_proj=_mxfp8_w(rng, 512, 2048),
          v_proj=_mxfp8_w(rng, 512, 2048),
          idx_qk_proj=_mxfp8_w(rng, 640, 2048),
          o_proj=_mxfp8_w(rng, 2048, 4096),
          q_norm=Tensor((rng.standard_normal((256,)) * 0.05 + 1.0).astype(np.float32), device="CUDA").realize(),
          k_norm=Tensor((rng.standard_normal((256,)) * 0.05 + 1.0).astype(np.float32), device="CUDA").realize(),
          idx_q_norm=Tensor((rng.standard_normal((128,)) * 0.05 + 1.0).astype(np.float32), device="CUDA").realize(),
          idx_k_norm=Tensor((rng.standard_normal((128,)) * 0.05 + 1.0).astype(np.float32), device="CUDA").realize(),
        )
      layers.append(DecoderLayerWeights(
        layer_type=lt,
        attn_hc=_hc_w(rng, 4, 2048, 256, has_inject=True),
        mlp_hc=_hc_w(rng, 4, 2048, 256, has_inject=True),
        moe=MoEWeights(
          router_w=_bf16_t(rng.standard_normal((256, 2048)) * 0.03),
          sh_gate_inp=_bf16_t(rng.standard_normal((1, 2048)) * 0.03),
          gate_exps=_nvfp4_stack_tiled(rng, 256, 512, 2048),
          up_exps=_nvfp4_stack_tiled(rng, 256, 512, 2048),
          down_exps=_nvfp4_stack_tiled(rng, 256, 2048, 512),
          sh_gate=_mxfp8_w(rng, 512, 2048),
          sh_up=_mxfp8_w(rng, 512, 2048),
          sh_down=_mxfp8_w(rng, 2048, 512),
        ),
        gdn=gdn_w,
        qsa=qsa_w,
        ple=ple_w,
      ))

    embed_u16 = ((rng.standard_normal((cfg.vocab_size, cfg.hidden_size)) * 0.05).astype(np.float32).view(np.uint32) >> 16).astype(np.uint16)
    lm_head_bf16 = _bf16_t(rng.standard_normal((cfg.vocab_size, cfg.hidden_size)) * 0.03)
    lm_head_bf16x = pack_bf16_to_bf16x(lm_head_bf16, cfg.vocab_size, cfg.hidden_size)
    ple_meta = {
      "eos": 1023,
      "multipliers": np.array([1000003, 2000003, 3000017], dtype=np.int64),
      "sizes": np.array(sizes, dtype=np.int64),
      "offsets": np.array(offsets, dtype=np.int64),
    }
    ple_st = PLEStorage.from_flat_file(
      ple_bin, total_rows=total_rows, fmt="mxfp8", row_dim=128,
      max_cache_bytes=1024 * 1024, use_o_direct=True,
      resident_gpu=True, device="CUDA",
    )
    m = Qwen4TinygradModel(
      cfg=cfg,
      embed_tokens_bf16=embed_u16,
      layers=layers,
      final_hc=_hc_w(rng, 4, 2048, 256, has_inject=False),
      lm_head_bf16x=lm_head_bf16x,
      lm_head_bf16_fallback=lm_head_bf16,
      ple_storage=ple_st,
      ple_meta=ple_meta,
      use_cuda_graph=True,
      prefill_chunk_size=32,
      batch_size=4,
      dflash2_t_v=8,
      use_device_accept=True,
    )
    try:
      m.attach_dflash2(df_dir, weight_fmt="bf16")
      gdn_s_len = cfg.linear_conv_kernel_dim - 1
      ple_s_len = (cfg.ple_conv_kernel_size - 1) * cfg.ngram_size

      # Checkpoint tests at pre-full (pos=2), and ring wraparound boundaries pos=15,16,17,31,32,33
      for test_pos in (2, 15, 16, 17, 31, 32, 33):
        m.reset(batch_size=4)
        prompt = [int((i * 19 + 5) % (cfg.vocab_size - 4)) for i in range(test_pos)]
        lg0 = m.prefill_slot(0, prompt, reset_slot=True).numpy()[0].copy()
        est = m.estimate_slot_checkpoint_bytes(0)
        ckpt = m.capture_slot_checkpoint(0)
        assert ckpt is not None
        self.assertEqual(est, ckpt.nbytes)
        self.assertEqual(ckpt.gdn_conv[0].shape, (gdn_s_len, 8192))
        self.assertEqual(ckpt.ple_conv[1].shape, (ple_s_len, 4 * 2048))

        lg2_t = m.restore_slot_checkpoint(2, ckpt, next_token=None, sync_dflash2=False)
        assert lg2_t is not None
        self.assertEqual(float(np.max(np.abs(lg0 - lg2_t.numpy()[0]))), 0.0)

        for st_dict, s_len in ((m.gdn_conv_states, gdn_s_len), (m.ple_conv_states, ple_s_len)):
          for st in st_dict.values():
            arr = st.numpy()
            ring_sz = int(arr.shape[1])
            n_val = min(test_pos, s_len)
            rows = [((test_pos - n_val + k) % ring_sz) for k in range(n_val)]
            self.assertEqual(float(np.max(np.abs(arr[0, rows] - arr[2, rows]))), 0.0)

        nt = int(np.argmax(lg0))
        _, d_lg0 = m.decode_slot_step(0, nt, return_logits=True)
        _, d_lg2 = m.decode_slot_step(2, nt, return_logits=True)
        assert d_lg0 is not None and d_lg2 is not None
        self.assertEqual(float(np.max(np.abs(d_lg0 - d_lg2))), 0.0)

      # Speculative DFlash2 block + tree steps across wraparound, then direct switch to decode without reset()
      for tree_mode in (False, True):
        m.reset(batch_size=4)
        p_init = [int((i * 23 + 7) % (cfg.vocab_size - 4)) for i in range(28)]
        lg_s0 = m.prefill_slot(0, p_init, reset_slot=True, sync_dflash2=True)
        pend = int(np.argmax(lg_s0.numpy()[0]))
        for _ in range(3):
          em, _na, _info = m.dflash2_decode_step(0, pend, cur_tv=8, tree_mode=tree_mode)
          pend = em[-1]
        # Switch directly to normal decode_slot_step without reset() and check exact match vs slot 1 full history replay
        nt_sw, lg_sw = m.decode_slot_step(0, pend, return_logits=True)
        assert lg_sw is not None

        hist_before_dec = list(m.token_histories[0])
        m.prefill_slot(1, hist_before_dec[:-1], reset_slot=True, sync_dflash2=False)
        nt_ref, lg_ref = m.decode_slot_step(1, hist_before_dec[-1], return_logits=True)
        assert lg_ref is not None
        self.assertEqual(nt_sw, nt_ref)
        self.assertEqual(float(np.max(np.abs(lg_sw - lg_ref))), 0.0)
    finally:
      m.close()
      del m


if __name__ == "__main__":
  unittest.main()
