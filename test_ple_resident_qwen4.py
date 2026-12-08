"""Unit and end-to-end 0-ULP parity tests for opt-in GPU-resident PLE + zero-sync chaining."""

from __future__ import annotations

import gc
import json
import os
from pathlib import Path
import shutil
import unittest

import numpy as np
from tinygrad import Device, Tensor, dtypes

from cuda_kernels_qwen4 import cuda_ple_resident_gather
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
from ple_nvme import (
  PLEStorage,
  batch_row_ids,
  batch_tree_row_ids,
  count_resident_pages,
)
from quant_sm121 import quantize_mxfp8_np, quantize_nvfp4_np


SCRATCH = Path(__file__).resolve().parent / ".test_scratch"


def _bf16_t(arr: np.ndarray) -> Tensor:
  f32 = np.asarray(arr, dtype=np.float32)
  u16 = (f32.view(np.uint32) >> 16).astype(np.uint16)
  return Tensor(u16, dtype=dtypes.uint16, device="CUDA").realize()


def _mxfp8_w(rng: np.random.Generator, O: int, I: int, scale: float = 0.03) -> MXFP8Weight:
  q, s = quantize_mxfp8_np((rng.standard_normal((O, I)) * scale).astype(np.float32))
  return MXFP8Weight(w=Tensor(q, dtype=dtypes.uint8, device="CUDA").realize(), s=Tensor(s, dtype=dtypes.uint8, device="CUDA").realize())


def _nvfp4_stack_tiled(rng: np.random.Generator, E: int, O: int, I: int, tile: int = 8) -> NVFP4ExpertStack:
  w_sub = np.empty((tile, O, I // 2), dtype=np.uint8)
  s_sub = np.empty((tile, O, I // 16), dtype=np.uint8)
  s2_sub = np.empty((tile,), dtype=np.float32)
  for e in range(tile):
    w_sub[e], s_sub[e], s2_sub[e] = quantize_nvfp4_np((rng.standard_normal((O, I)) * 0.03).astype(np.float32))
  rep = (E + tile - 1) // tile
  q_all = np.tile(w_sub, (rep, 1, 1))[:E]
  s_all = np.tile(s_sub, (rep, 1, 1))[:E]
  s2_all = np.tile(s2_sub, (rep,))[:E]
  return NVFP4ExpertStack(
    w=Tensor(np.ascontiguousarray(q_all), dtype=dtypes.uint8, device="CUDA").realize(),
    s=Tensor(np.ascontiguousarray(s_all), dtype=dtypes.uint8, device="CUDA").realize(),
    s2=Tensor(np.ascontiguousarray(s2_all), dtype=dtypes.float32, device="CUDA").realize(),
  )


def _hc_w(rng: np.random.Generator, hc: int, D: int, lr: int, has_inject: bool = True) -> GatedResidualWeights:
  return GatedResidualWeights(
    hc_norm_w=Tensor((rng.standard_normal((hc * D,)) * 0.05 + 1.0).astype(np.float32), device="CUDA").realize(),
    down_w=_bf16_t(rng.standard_normal((lr, hc * D)) * 0.03),
    up_w=_bf16_t(rng.standard_normal((hc * D, lr)) * 0.03),
    inject_w=_bf16_t(rng.standard_normal((hc, hc * D)) * 0.03) if has_inject else None,
    has_inject=has_inject,
  )


def _write_safetensors_bf16(path: Path, tensors: dict[str, np.ndarray]) -> None:
  import struct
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
  pad = (-len(h_bytes)) % 8
  h_bytes += b" " * pad
  with open(path, "wb") as f:
    f.write(struct.pack("<Q", len(h_bytes)))
    f.write(h_bytes)
    for c in chunks:
      f.write(c)


def _make_synth_dflash2(out_dir: Path, rng: np.random.Generator, vocab_size: int = 1024) -> None:
  out_dir.mkdir(parents=True, exist_ok=True)
  H, inter, n_layers = 2048, 6144, 5
  q_heads, kv_heads, hd = 16, 2, 128
  cfg = {
    "hidden_size": H,
    "vocab_size": vocab_size,
    "draft_vocab_size": vocab_size,
    "num_hidden_layers": n_layers,
    "intermediate_size": inter,
    "num_attention_heads": q_heads,
    "num_key_value_heads": kv_heads,
    "head_dim": hd,
    "sliding_window": 2048,
    "is_causal": True,
    "rms_norm_eps": 1e-6,
    "rope_theta": 10000000.0,
    "has_embed_tokens": False,
    "dflash_config": {
      "block_size": 8,
      "target_layer_ids": [1, 2, 3],
      "mask_token_id": vocab_size - 2,
      "conv_kernel_size": 2,
      "conv_group_size": 16,
      "selector_rank": 256,
      "selector_top_k": 16,
      "final_logit_softcapping": None,
    },
  }
  (out_dir / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
  st: dict[str, np.ndarray] = {
    "fc.weight": (rng.standard_normal((H, 3 * H)) * 0.02).astype(np.float32),
    "hidden_norm.weight": (rng.standard_normal((H,)) * 0.05 + 1.0).astype(np.float32),
    "norm.weight": (rng.standard_normal((H,)) * 0.05 + 1.0).astype(np.float32),
    "candidate_selector.hidden_projection.weight": (rng.standard_normal((256, H)) * 0.03).astype(np.float32),
    "candidate_selector.predecessor_codebook": (rng.standard_normal((vocab_size, 256)) * 0.05).astype(np.float32),
    "candidate_selector.successor_codebook": (rng.standard_normal((vocab_size, 256)) * 0.05).astype(np.float32),
  }
  for li in range(n_layers):
    pfx = f"layers.{li}."
    st[pfx + "input_layernorm.weight"] = (rng.standard_normal((H,)) * 0.05 + 1.0).astype(np.float32)
    st[pfx + "post_attention_layernorm.weight"] = (rng.standard_normal((H,)) * 0.05 + 1.0).astype(np.float32)
    st[pfx + "self_attn.q_norm.weight"] = (rng.standard_normal((hd,)) * 0.05 + 1.0).astype(np.float32)
    st[pfx + "self_attn.k_norm.weight"] = (rng.standard_normal((hd,)) * 0.05 + 1.0).astype(np.float32)
    st[pfx + "self_attn.q_proj.weight"] = (rng.standard_normal((q_heads * hd, H)) * 0.02).astype(np.float32)
    st[pfx + "self_attn.k_proj.weight"] = (rng.standard_normal((kv_heads * hd, H)) * 0.02).astype(np.float32)
    st[pfx + "self_attn.v_proj.weight"] = (rng.standard_normal((kv_heads * hd, H)) * 0.02).astype(np.float32)
    st[pfx + "self_attn.o_proj.weight"] = (rng.standard_normal((H, q_heads * hd)) * 0.02).astype(np.float32)
    st[pfx + "mlp.gate_proj.weight"] = (rng.standard_normal((inter, H)) * 0.02).astype(np.float32)
    st[pfx + "mlp.up_proj.weight"] = (rng.standard_normal((inter, H)) * 0.02).astype(np.float32)
    st[pfx + "mlp.down_proj.weight"] = (rng.standard_normal((H, inter)) * 0.02).astype(np.float32)
    st[pfx + "attention_conv.kernel_projection.weight"] = (rng.standard_normal((512, H)) * 0.02).astype(np.float32)
    st[pfx + "mlp_conv.kernel_projection.weight"] = (rng.standard_normal((512, H)) * 0.02).astype(np.float32)
    ab = np.zeros((2, 2, H), dtype=np.float32)
    ab[:, 0, :] = 1.0 + rng.standard_normal((2, H)) * 0.05
    ab[:, 1, :] = rng.standard_normal((2, H)) * 0.05
    mb = np.zeros((2, 2, H), dtype=np.float32)
    mb[:, 0, :] = 1.0 + rng.standard_normal((2, H)) * 0.05
    mb[:, 1, :] = rng.standard_normal((2, H)) * 0.05
    st[pfx + "attention_conv.base_kernel"] = ab
    st[pfx + "mlp_conv.base_kernel"] = mb
  _write_safetensors_bf16(out_dir / "model.safetensors", st)


def _write_flat_ple(path: Path, fmt: str, total_rows: int, rng: np.random.Generator) -> np.ndarray:
  vals = (rng.standard_normal((total_rows, 128)) * 0.1).astype(np.float32)
  if fmt == "mxfp8":
    w, s = quantize_mxfp8_np(vals)
    raw = np.ascontiguousarray(np.concatenate([w, s], axis=-1), dtype=np.uint8)
  elif fmt == "nvfp4":
    w, s, _s2 = quantize_nvfp4_np(vals)
    raw = np.ascontiguousarray(np.concatenate([w, s], axis=-1), dtype=np.uint8)
  elif fmt == "bf16":
    u16 = (vals.view(np.uint32) >> 16).astype(np.uint16)
    raw = np.ascontiguousarray(u16.view(np.uint8).reshape(total_rows, 256))
  else:
    raise ValueError(fmt)
  b = raw.tobytes()
  pad = (-len(b)) % 4096
  path.write_bytes(b + b"\x00" * pad)
  fd = os.open(str(path), os.O_RDONLY)
  try:
    os.fsync(fd)
    os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
  finally:
    os.close(fd)
  return raw


def _build_4l_pair_member(
  ple_bin: Path, df_dir: Path, *, seed: int = 4401, resident: bool = False,
  use_cuda_graph: bool = True, batch_size: int = 4,
) -> Qwen4TinygradModel:
  rng = np.random.default_rng(seed)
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
  sizes = [251] * 16
  offsets = [i * 251 for i in range(16)]
  total_rows = sum(sizes)
  if not ple_bin.is_file():
    _write_flat_ple(ple_bin, "mxfp8", total_rows, np.random.default_rng(seed + 1))
  else:
    rng_skip = np.random.default_rng(seed + 1)
    _ = rng_skip
  ple_meta = {
    "bin_file": ple_bin.name,
    "fmt": "mxfp8",
    "row_bytes": 132,
    "row_dim": 128,
    "eos": cfg.eos_token_id,
    "multipliers": [23703573157769, 20109073645365, 8052911324071],
    "sizes": sizes,
    "offsets": offsets,
    "total_rows": total_rows,
  }
  ple_storage = PLEStorage.from_flat_file(
    ple_bin, total_rows=total_rows, fmt="mxfp8", max_cache_bytes=65536, use_o_direct=True,
    resident_gpu=resident, device="CUDA",
  )

  embed_f32 = (rng.standard_normal((cfg.vocab_size, cfg.hidden_size)) * 0.05).astype(np.float32)
  embed_u16 = (embed_f32.view(np.uint32) >> 16).astype(np.uint16)
  final_hc = _hc_w(rng, cfg.hc_count, cfg.hidden_size, cfg.hc_lowrank, has_inject=False)
  lm_bf16 = _bf16_t(rng.standard_normal((cfg.vocab_size, cfg.hidden_size)) * 0.03)
  lm_bf16x = pack_bf16_to_bf16x(lm_bf16, cfg.vocab_size, cfg.hidden_size)

  D = cfg.hidden_size
  conv_dim = cfg.linear_num_key_heads * 256 + cfg.linear_num_value_heads * 128
  v_dim = cfg.linear_num_value_heads * 128
  h_v = cfg.linear_num_value_heads
  layers: list[DecoderLayerWeights] = []
  for i in range(cfg.num_hidden_layers):
    ltype = cfg.layer_types[i]
    attn_hc = _hc_w(rng, cfg.hc_count, D, cfg.hc_lowrank, has_inject=True)
    mlp_hc = _hc_w(rng, cfg.hc_count, D, cfg.hc_lowrank, has_inject=True)
    gdn_w = None
    qsa_w = None
    if ltype == "linear_attention":
      gdn_w = GDNWeights(
        in_proj_qkv=_mxfp8_w(rng, conv_dim, D),
        in_proj_z=_mxfp8_w(rng, v_dim, D),
        in_proj_b=_mxfp8_w(rng, h_v, D),
        in_proj_a=_mxfp8_w(rng, h_v, D),
        out_proj=_mxfp8_w(rng, D, v_dim),
        conv1d=Tensor((rng.standard_normal((conv_dim, 4)) * 0.1).astype(np.float32), device="CUDA").realize(),
        neg_exp_a=Tensor((-np.exp(rng.standard_normal((h_v,)) * 0.2 - 1.0)).astype(np.float32), device="CUDA").realize(),
        dt_bias=Tensor((rng.standard_normal((h_v,)) * 0.1).astype(np.float32), device="CUDA").realize(),
        norm_w=Tensor((rng.standard_normal((128,)) * 0.05 + 1.0).astype(np.float32), device="CUDA").realize(),
      )
    else:
      qsa_w = QSAWeights(
        q_proj=_mxfp8_w(rng, cfg.num_attention_heads * 2 * cfg.head_dim, D),
        k_proj=_mxfp8_w(rng, cfg.num_key_value_heads * cfg.head_dim, D),
        v_proj=_mxfp8_w(rng, cfg.num_key_value_heads * cfg.head_dim, D),
        idx_qk_proj=_mxfp8_w(rng, (cfg.indexer_n_heads + 1) * cfg.indexer_head_dim, D),
        o_proj=_mxfp8_w(rng, D, cfg.num_attention_heads * cfg.head_dim),
        q_norm=Tensor((rng.standard_normal((cfg.head_dim,)) * 0.05 + 1.0).astype(np.float32), device="CUDA").realize(),
        k_norm=Tensor((rng.standard_normal((cfg.head_dim,)) * 0.05 + 1.0).astype(np.float32), device="CUDA").realize(),
        idx_q_norm=Tensor((rng.standard_normal((cfg.indexer_head_dim,)) * 0.05 + 1.0).astype(np.float32), device="CUDA").realize(),
        idx_k_norm=Tensor((rng.standard_normal((cfg.indexer_head_dim,)) * 0.05 + 1.0).astype(np.float32), device="CUDA").realize(),
      )
    ple_w = None
    if (i + 1) in cfg.ple_layer_ids:
      I_hc = cfg.hc_count * D
      ple_w = PLEWeights(
        key_proj=_bf16_t(rng.standard_normal((I_hc, cfg.ple_embed_dim)) * 0.03),
        value_proj=_bf16_t(rng.standard_normal((D, cfg.ple_embed_dim)) * 0.03),
        norm_key=Tensor((rng.standard_normal((I_hc,)) * 0.05 + 1.0).astype(np.float32), device="CUDA").realize(),
        norm_query=Tensor((rng.standard_normal((I_hc,)) * 0.05 + 1.0).astype(np.float32), device="CUDA").realize(),
        norm_conv=Tensor((rng.standard_normal((I_hc,)) * 0.05 + 1.0).astype(np.float32), device="CUDA").realize(),
        conv1d=Tensor((rng.standard_normal((I_hc, 4)) * 0.1).astype(np.float32), device="CUDA").realize(),
      )
    moe_w = MoEWeights(
      router_w=_bf16_t(rng.standard_normal((cfg.num_experts, D)) * 0.05),
      sh_gate_inp=_bf16_t(rng.standard_normal((1, D)) * 0.05),
      gate_exps=_nvfp4_stack_tiled(rng, cfg.num_experts, cfg.moe_intermediate_size, D),
      up_exps=_nvfp4_stack_tiled(rng, cfg.num_experts, cfg.moe_intermediate_size, D),
      down_exps=_nvfp4_stack_tiled(rng, cfg.num_experts, D, cfg.moe_intermediate_size),
      sh_gate=_mxfp8_w(rng, cfg.shared_expert_intermediate_size, D),
      sh_up=_mxfp8_w(rng, cfg.shared_expert_intermediate_size, D),
      sh_down=_mxfp8_w(rng, D, cfg.shared_expert_intermediate_size),
    )
    layers.append(DecoderLayerWeights(
      layer_type=ltype, attn_hc=attn_hc, mlp_hc=mlp_hc, moe=moe_w, gdn=gdn_w, qsa=qsa_w, ple=ple_w,
    ))

  if not df_dir.is_dir():
    _make_synth_dflash2(df_dir, np.random.default_rng(seed + 2), vocab_size=cfg.vocab_size)

  model = Qwen4TinygradModel(
    cfg=cfg,
    embed_tokens_bf16=embed_u16,
    layers=layers,
    final_hc=final_hc,
    lm_head_bf16x=lm_bf16x,
    lm_head_bf16_fallback=None,
    ple_storage=ple_storage,
    ple_meta=ple_meta,
    device="CUDA",
    use_cuda_graph=use_cuda_graph,
    prefill_chunk_size=32,
    batch_size=batch_size,
    dflash2_t_v=8,
    use_device_accept=True,
  )
  model.attach_dflash2(df_dir, weight_fmt="bf16")
  return model


class TestPLEResidentQwen4(unittest.TestCase):
  @classmethod
  def setUpClass(cls) -> None:
    if not (_supports_sm12x_block_scaled_mma("CUDA") and _supports_hw_fp4("CUDA")):
      raise unittest.SkipTest("sm_12x Blackwell CUDA required")
    SCRATCH.mkdir(parents=True, exist_ok=True)

  def test_01_ple_storage_resident_gpu_odirect_mincore_and_close(self) -> None:
    rng = np.random.default_rng(44001)
    for fmt in ("mxfp8", "nvfp4", "bf16"):
      p = SCRATCH / f"res_ple_{fmt}_{os.getpid()}.bin"
      try:
        raw_ref = _write_flat_ple(p, fmt, 4096, rng)
        st = PLEStorage.from_flat_file(p, total_rows=4096, fmt=fmt, use_o_direct=True, resident_gpu=True, device="CUDA")
        try:
          self.assertTrue(st.resident_gpu_active)
          self.assertIsNotNone(st.gpu_table_ptr_t)
          self.assertEqual(count_resident_pages(p), 0)
          self.assertLessEqual(st.max_cache_bytes, 1024 * 1024)
          rids = np.array([[0, 17, 4095, 255]], dtype=np.int64)
          np.testing.assert_array_equal(st.lookup_rows_raw(rids), raw_ref[rids])
          self.assertEqual(count_resident_pages(p), 0)
        finally:
          st.close()
        self.assertFalse(st.resident_gpu_active)
        self.assertIsNone(st.gpu_table_ptr_t)
      finally:
        p.unlink(missing_ok=True)
    print("[PASS] test_01_ple_storage_resident_gpu_odirect_mincore_and_close")

  def test_02_cuda_ple_resident_gather_0ulp_linear_and_tree(self) -> None:
    rng = np.random.default_rng(44002)
    eos = 1023
    H = 16
    sizes = [251] * H
    offsets = [i * 251 for i in range(H)]
    total_rows = sum(sizes)
    mults = [23703573157769, 20109073645365, 8052911324071]
    n_prev = 2
    meta_gpu = Tensor(
      np.asarray([eos, *mults, *sizes, *offsets], dtype=np.int64), dtype=dtypes.int64, device="CUDA",
    ).realize()

    for fmt in ("mxfp8", "nvfp4", "bf16"):
      p = SCRATCH / f"res_gather_{fmt}_{os.getpid()}.bin"
      try:
        raw_ref = _write_flat_ple(p, fmt, total_rows, rng)
        st = PLEStorage.from_flat_file(p, total_rows=total_rows, fmt=fmt, use_o_direct=True, resident_gpu=True, device="CUDA")
        try:
          rb = st.row_bytes
          # Linear tests including eos resets & has_pb tail masking
          for B, T in ((1, 1), (4, 1), (1, 4), (4, 8), (1, 72)):
            histories = [
              [],
              [12],
              [10, eos],
              [41, eos, 7],
            ][:B]
            if len(histories) < B:
              histories.extend([[3, 99, 105]] * (B - len(histories)))
            toks = rng.integers(0, 1020, size=(B, T), dtype=np.int32)
            if T >= 3:
              toks[0, 1] = eos
            if B > 1 and T >= 2:
              toks[1, 0] = eos
            prev_np = np.full((B, n_prev), eos, dtype=np.int64)
            for b in range(B):
              for tok in histories[b][-n_prev:]:
                if tok == eos:
                  prev_np[b, :] = eos
                else:
                  prev_np[b, 1:] = prev_np[b, :-1]
                  prev_np[b, 0] = int(tok)
            ref_rids = batch_row_ids(toks.tolist(), histories, eos, mults, sizes, offsets)
            ref_bytes = raw_ref[ref_rids.reshape(-1)]

            out = cuda_ple_resident_gather(
              st.gpu_table_ptr_t,
              Tensor(toks, dtype=dtypes.int32, device="CUDA").realize(),
              Tensor(prev_np, dtype=dtypes.int64, device="CUDA").realize(),
              meta_gpu, H=H, n_prev=n_prev, row_bytes=rb, total_rows=total_rows,
            ).numpy()
            np.testing.assert_array_equal(out, ref_bytes)

            if B == 1 and T > 8:
              n_val = 23
              pb = Tensor(np.array([5, n_val, 0, 0], dtype=np.int32), dtype=dtypes.int32, device="CUDA").realize()
              out_pb = cuda_ple_resident_gather(
                st.gpu_table_ptr_t,
                Tensor(toks, dtype=dtypes.int32, device="CUDA").realize(),
                Tensor(prev_np, dtype=dtypes.int64, device="CUDA").realize(),
                meta_gpu, H=H, n_prev=n_prev, row_bytes=rb, total_rows=total_rows, pos_buf=pb,
              ).numpy()
              np.testing.assert_array_equal(out_pb[:n_val * H], ref_bytes[:n_val * H])

          # Tree tests (T=4 and T=8, B=1 and B=4) with parent branching & eos in tree
          for B, T in ((1, 4), (4, 8)):
            parents = np.full((B, T), -1, dtype=np.int32)
            for b in range(B):
              for t in range(1, T):
                parents[b, t] = 0 if t <= 2 else (t - 2 if (t % 2 == 1) else t - 1)
            tmeta = np.zeros((B, T, 4), dtype=np.int32)
            tmeta[:, :, 0] = parents
            toks = rng.integers(0, 1020, size=(B, T), dtype=np.int32)
            toks[0, 0] = eos
            if B > 1:
              toks[1, 1] = eos
            histories = [[5, 8], [eos], [11], []][:B]
            prev_np = np.full((B, n_prev), eos, dtype=np.int64)
            for b in range(B):
              for tok in histories[b][-n_prev:]:
                if tok == eos:
                  prev_np[b, :] = eos
                else:
                  prev_np[b, 1:] = prev_np[b, :-1]
                  prev_np[b, 0] = int(tok)
            ref_rids = batch_tree_row_ids(toks.tolist(), parents.tolist(), histories, eos, mults, sizes, offsets)
            ref_bytes = raw_ref[ref_rids.reshape(-1)]
            out_tr = cuda_ple_resident_gather(
              st.gpu_table_ptr_t,
              Tensor(toks, dtype=dtypes.int32, device="CUDA").realize(),
              Tensor(prev_np, dtype=dtypes.int64, device="CUDA").realize(),
              meta_gpu, H=H, n_prev=n_prev, row_bytes=rb, total_rows=total_rows,
              tree_meta_i32=Tensor(tmeta, dtype=dtypes.int32, device="CUDA").realize(),
            ).numpy()
            np.testing.assert_array_equal(out_tr, ref_bytes)
        finally:
          st.close()
      finally:
        p.unlink(missing_ok=True)
    print("[PASS] test_02_cuda_ple_resident_gather_0ulp_linear_and_tree")

  def test_03_end_to_end_model_ple_resident_0ulp_parity(self) -> None:
    ple_bin = SCRATCH / f"e2e_res_ple_{os.getpid()}.bin"
    df_dir = SCRATCH / f"e2e_res_df2_{os.getpid()}"
    try:
      def _run_suite(resident: bool) -> dict[str, object]:
        m = _build_4l_pair_member(ple_bin, df_dir, seed=44003, resident=resident)
        try:
          if resident:
            def _forbid(*_a, **_kw):
              raise AssertionError("CPU PLE lookup called when ple_resident_gpu=True")
            m._lookup_ple_raw = _forbid  # type: ignore[method-assign]
            m._lookup_ple_into = _forbid  # type: ignore[method-assign]

          res: dict[str, object] = {}
          prompt = [11, 22, 33, 44, 55, 66, 77, 88, 99, 100, 111, 122, 133, 144, 155, 166,
                    177, 188, 199, 200, 211, 222, 233, 244, 255, 266, 277, 288, 299, 300,
                    311, 322, 333, 344, 355]
          # 1. Multi-chunk prefill (chunk=32 -> 2 chunks)
          lg0 = m.prefill_slot(0, prompt, reset_slot=True, sync_dflash2=True).numpy().copy()
          res["pf_lg"] = lg0
          # 2. Decode B=1
          t_b1, lg_b1 = m.decode_slot_step(0, int(np.argmax(lg0)), return_logits=True)
          assert lg_b1 is not None
          res["dec_b1"] = (t_b1, lg_b1.copy())
          # 3. Decode batch B=4
          m.reset(batch_size=4)
          for s in range(4):
            m.prefill_slot(s, prompt[:10 + s * 3], reset_slot=True, sync_dflash2=True)
          btoks, (_tv, _ti), blg = m.decode_slots_batch_step([0, 1, 2, 3], [5, 6, 7, 8], return_logits=True)
          assert blg is not None
          res["dec_b4"] = (btoks, blg.copy())

          # 4. DFlash2 Block B=1 greedy (5 steps: warms calls 0-2, then zero-sync chained on calls 3-4)
          m.reset(batch_size=4)
          m.prefill_slot(0, prompt[:20], reset_slot=True, sync_dflash2=True)
          pend = 123
          blk_b1_toks: list[int] = []
          for _ in range(5):
            em, _na, _info = m.dflash2_decode_step(0, pend, cur_tv=4)
            blk_b1_toks.extend(em)
            pend = em[-1]
          res["df2_blk_b1"] = blk_b1_toks

          # 5. DFlash2 Block B=1 sampled (temperature=0.8, 5 steps -> chained sampled verification)
          m.reset(batch_size=4)
          m.prefill_slot(0, prompt[:20], reset_slot=True, sync_dflash2=True)
          rng_s = np.random.default_rng(7711)
          pend = 123
          blk_samp_toks: list[int] = []
          for _ in range(5):
            em, _na, _info = m.dflash2_decode_step(
              0, pend, cur_tv=4, params={"temperature": 0.8, "top_p": 0.9, "top_k": 32, "rng": rng_s},
            )
            blk_samp_toks.extend(em)
            pend = em[-1]
          res["df2_blk_b1_samp"] = blk_samp_toks

          # 6. DFlash2 Batch Block B=4 cur_tv=4 greedy & sampled (5 steps -> chained)
          m.reset(batch_size=4)
          pends = [10, 20, 30, 40]
          for s in range(4):
            m.prefill_slot(s, prompt[:14 + s * 2], reset_slot=True, sync_dflash2=True)
          bb_toks: list[list[int]] = [[] for _ in range(4)]
          rngs_b = {s: np.random.default_rng(8800 + s) for s in range(4)}
          for st_i in range(5):
            p_map = (
              {s: {"temperature": 0.7, "top_p": 0.9, "top_k": 16, "rng": rngs_b[s]} for s in range(4)}
              if st_i >= 2 else None
            )
            em_map, _acc, _info = m.dflash2_decode_batch_step([0, 1, 2, 3], pends, cur_tv=4, params_by_slot=p_map)
            for s in range(4):
              bb_toks[s].extend(em_map[s])
              pends[s] = em_map[s][-1]
          res["df2_blk_b4"] = bb_toks

          # 7. DFlash2 Tree B=1 cur_tv=8 & Batch Tree B=4 cur_tv=8 (5 steps -> chained)
          m.reset(batch_size=4)
          pends = [15, 25, 35, 45]
          for s in range(4):
            m.prefill_slot(s, prompt[:16 + s], reset_slot=True, sync_dflash2=True)
          tr_toks: list[list[int]] = [[] for _ in range(4)]
          rngs_t = {s: np.random.default_rng(9900 + s) for s in range(4)}
          for st_i in range(5):
            p_map = (
              {s: {"temperature": 0.7, "top_p": 0.9, "top_k": 16, "rng": rngs_t[s]} for s in range(4)}
              if st_i >= 2 else None
            )
            em_map, _acc, _info = m.dflash2_decode_batch_step(
              [0, 1, 2, 3], pends, cur_tv=8, params_by_slot=p_map, tree_mode=True,
            )
            for s in range(4):
              tr_toks[s].extend(em_map[s])
              pends[s] = em_map[s][-1]
          res["df2_tree_b4"] = tr_toks

          self.assertEqual(count_resident_pages(ple_bin), 0)
          return res
        finally:
          m.close()
          gc.collect()
          Device["CUDA"].synchronize()
          Device["CUDA"].allocator.free_cache()

      ref = _run_suite(resident=False)
      res = _run_suite(resident=True)

      self.assertEqual(float(np.max(np.abs(ref["pf_lg"] - res["pf_lg"]))), 0.0)  # type: ignore[operator]
      self.assertEqual(ref["dec_b1"][0], res["dec_b1"][0])  # type: ignore[index]
      self.assertEqual(float(np.max(np.abs(ref["dec_b1"][1] - res["dec_b1"][1]))), 0.0)  # type: ignore[index,operator]
      self.assertEqual(ref["dec_b4"][0], res["dec_b4"][0])  # type: ignore[index]
      self.assertEqual(float(np.max(np.abs(ref["dec_b4"][1] - res["dec_b4"][1]))), 0.0)  # type: ignore[index,operator]
      self.assertEqual(ref["df2_blk_b1"], res["df2_blk_b1"])
      self.assertEqual(ref["df2_blk_b1_samp"], res["df2_blk_b1_samp"])
      self.assertEqual(ref["df2_blk_b4"], res["df2_blk_b4"])
      self.assertEqual(ref["df2_tree_b4"], res["df2_tree_b4"])
      print("[PASS] test_03_end_to_end_model_ple_resident_0ulp_parity (all paths 0.0 / exact)")
    finally:
      ple_bin.unlink(missing_ok=True)
      shutil.rmtree(df_dir, ignore_errors=True)

  def test_04_cli_entrypoints_resident_parity(self) -> None:
    ple_bin = SCRATCH / f"cli_res_ple_{os.getpid()}.bin"
    df_dir = SCRATCH / f"cli_res_df2_{os.getpid()}"
    try:
      for use_cg in (True, False):
        out_by_mode: dict[bool, dict[str, list[int]]] = {}
        for resident in (False, True):
          m = _build_4l_pair_member(
            ple_bin, df_dir, seed=44004, resident=resident, use_cuda_graph=use_cg, batch_size=1,
          )
          try:
            if resident:
              def _forbid(*_a, **_kw):
                raise AssertionError("CPU PLE lookup called during CLI resident mode")
              m._lookup_ple_raw = _forbid  # type: ignore[method-assign]
              m._lookup_ple_into = _forbid  # type: ignore[method-assign]

            g1 = m.generate_greedy([11], max_new_tokens=5, stop_ids={999999})
            self.assertFalse(bool(resident and g1["overlap"]))
            g2 = m.generate_greedy([11, 22], max_new_tokens=5, stop_ids={999999})
            self.assertFalse(bool(resident and g2["overlap"]))
            df_blk = m.generate_dflash2([11, 22], max_new_tokens=5, stop_ids={999999}, adaptive_tv=False, tree_mode=False)
            recs: dict[str, list[int]] = {
              "g1": list(g1["tokens"]),
              "g2": list(g2["tokens"]),
              "df_blk": list(df_blk["tokens"]),
            }
            if use_cg:
              df_tr = m.generate_dflash2([11, 22], max_new_tokens=5, stop_ids={999999}, adaptive_tv=False, tree_mode=True)
              recs["df_tr"] = list(df_tr["tokens"])
            self.assertEqual(count_resident_pages(ple_bin), 0)
            out_by_mode[resident] = recs
          finally:
            m.close()
            gc.collect()
            Device["CUDA"].synchronize()
            Device["CUDA"].allocator.free_cache()

        for key in out_by_mode[False]:
          self.assertEqual(
            out_by_mode[False][key], out_by_mode[True][key],
            f"CLI parity mismatch for use_cg={use_cg} mode={key}",
          )
      print("[PASS] test_04_cli_entrypoints_resident_parity (greedy 1/2 tok + dflash2 blk/tree, cg+eager)")
    finally:
      ple_bin.unlink(missing_ok=True)
      shutil.rmtree(df_dir, ignore_errors=True)


if __name__ == "__main__":
  unittest.main(verbosity=2)
