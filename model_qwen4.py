"""Qwen4-35B-A3B 40-layer standalone TinyGrad CUDA inference engine for DGX Spark (GB10 sm_121a).

Architecture (verified against HF modeling_qwen4_moe.py):
- 40 layers = 10 x (3 x Gated DeltaNet [H_K=16, H_V=32, D=128] + 1 x Qwen Sparse Attention [H_Q=16, H_KV=2, D=256])
- 256 routed experts (top-8, inter=512, sm_121a NVFP4) + 1 shared expert (inter=512, MXFP8)
- 4-stream Hyper-Connections (hc_count=4, hc_lowrank=256, lossless 12-bit bf16x)
- Layer 1 Per-Layer N-gram Embedding (PLE, 160M x 128, O_DIRECT + io_uring + S3-FIFO MXFP8/NVFP4/BF16)
- Lossless 12-bit bf16x 248,320-vocab LM Head
- Dual-stage overlapped B=1 CUDA Graph (Layer 0 overlapped with NVMe PLE) + Dual-slot async T_CHUNK CUDA Graph Prefill
"""

from __future__ import annotations

from dataclasses import dataclass
import gc
import json
import os
from pathlib import Path
import time

import numpy as np
from tinygrad import Device, Tensor, TinyJit, dtypes

from bf16x_qwen4 import (
  cuda_bf16x_hc_down_inj,
  cuda_bf16x_hc_up_mix,
  cuda_dense_bf16x_gemm,
  pack_bf16_to_bf16x,
)
from cuda_kernels_qwen4 import (
  cuda_add3,
  cuda_argmax_f32,
  cuda_bf16_linear,
  cuda_bf16_ple_decode,
  cuda_causal_conv1d_silu_inplace,
  cuda_expand_hyper_x,
  cuda_gather_last_row,
  cuda_gdn_recurrence_fused_inplace,
  cuda_grouped_rmsnorm,
  cuda_grouped_rmsnorm_bf16,
  cuda_hc_inject_add,
  cuda_moe_group_sort,
  cuda_moe_group_sort_tiles,
  cuda_moe_init_shared_out,
  cuda_moe_weighted_sum_add,
  cuda_mxfp8_dense_gemm,
  cuda_mxfp8_gate_up_silu,
  cuda_mxfp8_ple_decode,
  cuda_nvfp4_moe_gate_up_silu,
  cuda_nvfp4_moe_grouped_down,
  cuda_nvfp4_moe_grouped_fp4tc_down_add,
  cuda_nvfp4_moe_grouped_fp4tc_gu,
  cuda_nvfp4_moe_grouped_gate_up_silu,
  cuda_nvfp4_ple_decode,
  cuda_nvfp4_sep_gemv,
  cuda_ple_gate_and_norm,
  cuda_qsa_flash_attn,
  cuda_qsa_indexer_topk,
  cuda_qsa_prep_and_cache_update_fused,
  cuda_qsa_update_idx_blocks,
  cuda_quant_nvfp4,
  cuda_rmsnorm_gated_sigmoid,
  cuda_router_topk,
)
from cuda_runtime import Qwen4DecodeGraphRunner, Qwen4PrefillGraphRunner, _supports_hw_fp4
from ple_nvme import PLEPrefetcher, PLEStorage, batch_row_ids
from safetensors_io import ShardedSafetensorsReader, bf16_bytes_to_f32


def read_meminfo_gib() -> dict[str, float]:
  out: dict[str, float] = {}
  with open("/proc/meminfo", "r", encoding="utf-8") as f:
    for line in f:
      k, rest = line.split(":", 1)
      if k in ("MemTotal", "MemFree", "MemAvailable", "Cached", "SwapTotal", "SwapFree"):
        out[k] = int(rest.strip().split()[0]) / (1024.0 * 1024.0)
  return out


@dataclass
class Qwen4Config:
  hidden_size: int = 2048
  num_hidden_layers: int = 40
  layer_types: tuple[str, ...] = ()
  hc_count: int = 4
  hc_lowrank: int = 256
  rms_norm_eps: float = 1e-6
  num_attention_heads: int = 16
  num_key_value_heads: int = 2
  head_dim: int = 256
  partial_rotary_factor: float = 0.25
  rope_theta: float = 10_000_000.0
  indexer_budget: int = 2048
  indexer_compress_ratio: int = 4
  indexer_head_dim: int = 128
  indexer_kv_heads: int = 1
  indexer_n_heads: int = 4
  linear_conv_kernel_dim: int = 4
  linear_key_head_dim: int = 128
  linear_num_key_heads: int = 16
  linear_num_value_heads: int = 32
  linear_value_head_dim: int = 128
  num_experts: int = 256
  num_experts_per_tok: int = 8
  moe_intermediate_size: int = 512
  shared_expert_intermediate_size: int = 512
  norm_topk_prob: bool = True
  ple_layer_ids: tuple[int, ...] = (2,)
  ple_conv_kernel_size: int = 4
  ple_embed_dim: int = 2048
  ngram_size: int = 3
  vocab_size: int = 248320
  eos_token_id: int = 248044
  max_context: int = 32768

  @property
  def rope_dim(self) -> int:
    return int(self.head_dim * self.partial_rotary_factor)

  @classmethod
  def from_hf_config(cls, cfg: dict, max_context: int = 32768) -> Qwen4Config:
    tc = cfg["text_config"]
    eos = tc["eos_token_id"]
    if isinstance(eos, list):
      eos = eos[0]
    rp = tc.get("rope_parameters", {})
    return cls(
      hidden_size=int(tc["hidden_size"]),
      num_hidden_layers=int(tc["num_hidden_layers"]),
      layer_types=tuple(tc["layer_types"]),
      hc_count=int(tc["hc_count"]),
      hc_lowrank=int(tc["hc_lowrank"]),
      rms_norm_eps=float(tc["rms_norm_eps"]),
      num_attention_heads=int(tc["num_attention_heads"]),
      num_key_value_heads=int(tc["num_key_value_heads"]),
      head_dim=int(tc["head_dim"]),
      partial_rotary_factor=float(rp.get("partial_rotary_factor", tc.get("partial_rotary_factor", 0.25))),
      rope_theta=float(rp.get("rope_theta", tc.get("rope_theta", 10_000_000.0))),
      indexer_budget=int(tc["indexer_budget"]),
      indexer_compress_ratio=int(tc["indexer_compress_ratio"]),
      indexer_head_dim=int(tc["indexer_head_dim"]),
      indexer_kv_heads=int(tc["indexer_kv_heads"]),
      indexer_n_heads=int(tc["indexer_n_heads"]),
      linear_conv_kernel_dim=int(tc["linear_conv_kernel_dim"]),
      linear_key_head_dim=int(tc["linear_key_head_dim"]),
      linear_num_key_heads=int(tc["linear_num_key_heads"]),
      linear_num_value_heads=int(tc["linear_num_value_heads"]),
      linear_value_head_dim=int(tc["linear_value_head_dim"]),
      num_experts=int(tc["num_experts"]),
      num_experts_per_tok=int(tc["num_experts_per_tok"]),
      moe_intermediate_size=int(tc["moe_intermediate_size"]),
      shared_expert_intermediate_size=int(tc["shared_expert_intermediate_size"]),
      norm_topk_prob=bool(tc.get("norm_topk_prob", True)),
      ple_layer_ids=tuple(int(x) for x in tc.get("ple_layer_ids", ())),
      ple_conv_kernel_size=int(tc.get("ple_conv_kernel_size", 4)),
      ple_embed_dim=int(tc.get("ple_embed_dim", tc["hidden_size"])),
      ngram_size=int(tc.get("ngram_size", 3)),
      vocab_size=int(tc["vocab_size"]),
      eos_token_id=int(eos),
      max_context=max_context,
    )


def _bf16_tensor_from_bytes(raw: bytes, shape: tuple[int, ...], device: str = "CUDA") -> Tensor:
  u16 = np.frombuffer(raw, dtype=np.uint16).reshape(shape).copy()
  return Tensor(u16, dtype=dtypes.uint16, device=device).bitcast(dtypes.bfloat16).realize()


def _f32_tensor_from_raw(raw: bytes, dtype_str: str, shape: tuple[int, ...],
                         add_one: bool = False, device: str = "CUDA") -> Tensor:
  if dtype_str == "BF16":
    arr = bf16_bytes_to_f32(raw, shape).copy()
  elif dtype_str == "F32":
    arr = np.frombuffer(raw, dtype=np.float32).reshape(shape).copy()
  elif dtype_str == "F16":
    arr = np.frombuffer(raw, dtype=np.float16).astype(np.float32).reshape(shape).copy()
  else:
    raise ValueError(f"Unsupported float dtype: {dtype_str}")
  if add_one:
    arr = arr + 1.0
  return Tensor(arr, dtype=dtypes.float32, device=device).realize()


def _u8_tensor_from_bytes(raw: bytes, shape: tuple[int, ...], device: str = "CUDA") -> Tensor:
  arr = np.frombuffer(raw, dtype=np.uint8).reshape(shape).copy()
  return Tensor(arr, dtype=dtypes.uint8, device=device).realize()


def _mxfp8_linear(x: Tensor, w_u8: Tensor, s_u8: Tensor, pos_buf: Tensor | None = None) -> Tensor:
  orig = x.shape[:-1]
  x2 = x.reshape(-1, int(x.shape[-1]))
  y = cuda_mxfp8_dense_gemm(w_u8, s_u8, x2, pos_buf=pos_buf)
  return y.reshape(*orig, int(w_u8.shape[0]))


def _concat_mxfp8(parts: list[MXFP8Weight]) -> MXFP8Weight:
  w = parts[0].w.cat(*[p.w for p in parts[1:]], dim=0).contiguous().realize()
  s = parts[0].s.cat(*[p.s for p in parts[1:]], dim=0).contiguous().realize()
  return MXFP8Weight(w=w, s=s)


@dataclass
class MXFP8Weight:
  w: Tensor  # [O, I] uint8 (E4M3FN)
  s: Tensor  # [O, I//32] uint8 (UE8M0)


@dataclass
class NVFP4ExpertStack:
  w: Tensor   # [E, O, I//2] uint8
  s: Tensor   # [E, O, I//16] uint8
  s2: Tensor  # [E] float32


@dataclass
class GatedResidualWeights:
  hc_norm_w: Tensor  # [hc_count * D] f32 (with +1.0 applied)
  down_w: Tensor | None = None
  up_w: Tensor | None = None
  inject_w: Tensor | None = None
  has_inject: bool = True
  down_inj_bf16x: tuple[Tensor, Tensor, Tensor, Tensor, int, int] | None = None
  up_bf16x: tuple[Tensor, Tensor, Tensor, Tensor, int, int] | None = None


@dataclass
class PLEWeights:
  key_proj: Tensor    # [hc_count * D, ple_embed_dim] bf16
  value_proj: Tensor  # [D, ple_embed_dim] bf16
  norm_key: Tensor    # [hc_count * D] f32 (+1.0)
  norm_query: Tensor  # [hc_count * D] f32 (+1.0)
  norm_conv: Tensor   # [hc_count * D] f32 (+1.0)
  conv1d: Tensor      # [hc_count * D, K] f32


@dataclass
class GDNWeights:
  in_proj_qkv: MXFP8Weight | None = None
  in_proj_z: MXFP8Weight | None = None
  in_proj_a: MXFP8Weight | None = None
  in_proj_b: MXFP8Weight | None = None
  out_proj: MXFP8Weight | None = None
  conv1d: Tensor | None = None     # [conv_dim, K] f32
  neg_exp_a: Tensor | None = None  # [H_v] f32 (-exp(A_log))
  dt_bias: Tensor | None = None    # [H_v] f32
  norm_w: Tensor | None = None     # [head_v_dim] f32 (direct weight, NO +1.0!)
  in_proj_fused: MXFP8Weight | None = None


@dataclass
class QSAWeights:
  q_proj: MXFP8Weight | None = None
  k_proj: MXFP8Weight | None = None
  v_proj: MXFP8Weight | None = None
  o_proj: MXFP8Weight | None = None
  q_norm: Tensor | None = None      # [head_dim] f32 (+1.0)
  k_norm: Tensor | None = None      # [head_dim] f32 (+1.0)
  idx_qk_proj: MXFP8Weight | None = None
  idx_q_norm: Tensor | None = None  # [idx_head_dim] f32 (+1.0)
  idx_k_norm: Tensor | None = None  # [idx_head_dim] f32 (+1.0)
  qkvi_fused: MXFP8Weight | None = None


@dataclass
class MoEWeights:
  router_w: Tensor | None = None
  gate_exps: NVFP4ExpertStack | None = None
  up_exps: NVFP4ExpertStack | None = None
  down_exps: NVFP4ExpertStack | None = None
  sh_gate: MXFP8Weight | None = None
  sh_up: MXFP8Weight | None = None
  sh_down: MXFP8Weight | None = None
  sh_gate_inp: Tensor | None = None
  sh_gu_fused: MXFP8Weight | None = None
  router_sh_w: Tensor | None = None


@dataclass
class DecoderLayerWeights:
  layer_type: str
  attn_hc: GatedResidualWeights
  mlp_hc: GatedResidualWeights
  moe: MoEWeights
  gdn: GDNWeights | None = None
  qsa: QSAWeights | None = None
  ple: PLEWeights | None = None


def _pack_hc_weights(hc: GatedResidualWeights, hc_count: int, hidden_size: int, hc_lowrank: int) -> GatedResidualWeights:
  if hc.down_inj_bf16x is not None and hc.up_bf16x is not None:
    return hc
  assert hc.down_w is not None and hc.up_w is not None
  I_hc = hc_count * hidden_size
  if hc.inject_w is not None:
    di_bf16 = hc.down_w.cat(hc.inject_w, dim=0).contiguous().realize()
    O_di = hc_lowrank + hc_count
  else:
    di_bf16 = hc.down_w
    O_di = hc_lowrank
  down_inj_bf16x = pack_bf16_to_bf16x(di_bf16, O_di, I_hc)
  up_perm = hc.up_w.reshape(hc_count, hidden_size, hc_lowrank).transpose(0, 1).contiguous().reshape(I_hc, hc_lowrank).realize()
  up_bf16x = pack_bf16_to_bf16x(up_perm, I_hc, hc_lowrank)
  return GatedResidualWeights(
    hc_norm_w=hc.hc_norm_w,
    down_w=None,
    up_w=None,
    inject_w=None,
    has_inject=(hc.inject_w is not None),
    down_inj_bf16x=down_inj_bf16x,
    up_bf16x=up_bf16x,
  )


class Qwen4TinygradModel:
  """Complete 40-layer text-only Qwen4-35B-A3B TinyGrad CUDA Graph engine."""

  def __init__(
    self,
    cfg: Qwen4Config,
    embed_tokens_bf16: np.ndarray,
    layers: list[DecoderLayerWeights],
    final_hc: GatedResidualWeights,
    lm_head_bf16x: tuple[Tensor, Tensor, Tensor, Tensor, int, int] | None,
    lm_head_bf16_fallback: Tensor | None,
    ple_storage: PLEStorage | None,
    ple_meta: dict | None,
    device: str = "CUDA",
    use_cuda_graph: bool = True,
    prefill_chunk_size: int = 256,
  ):
    self.cfg = cfg
    self.device = device
    self.use_cuda_graph = bool(use_cuda_graph)
    self.prefill_chunk_size = min(int(prefill_chunk_size), int(cfg.max_context))
    self.embed_tokens_u16 = embed_tokens_bf16
    self.layers = layers
    self.final_hc = final_hc
    self.lm_head_bf16x = lm_head_bf16x
    self.lm_head_bf16_fallback = lm_head_bf16_fallback
    self.ple_storage = ple_storage
    self.ple_meta = ple_meta
    self.num_ple_heads = len(ple_meta["sizes"]) if ple_meta else 0
    self.ple_row_bytes = ple_storage.row_bytes if ple_storage is not None else 132
    self.ple_fmt = ple_storage.fmt if ple_storage is not None else "mxfp8"
    self.ple_row_dim = ple_storage.row_dim if ple_storage is not None else 128
    self.ple_scale2_t = (
      Tensor(np.array([ple_storage.scale2], dtype=np.float32), device=device).realize()
      if (ple_storage is not None and ple_storage.fmt == "nvfp4") else None
    )

    first_ple = next((i for i, lyr in enumerate(self.layers) if lyr.ple is not None), None)
    self._ple_split_idx: int | None = first_ple if (first_ple is not None and first_ple > 0) else None

    self._ensure_packed_weights()

    rdim = cfg.rope_dim
    inv_freq = 1.0 / (cfg.rope_theta ** (np.arange(0, rdim, 2, dtype=np.float64) / rdim))
    pos = np.arange(cfg.max_context, dtype=np.float64)
    freqs = np.outer(pos, inv_freq)
    cos_np = np.concatenate([np.cos(freqs), np.cos(freqs)], axis=-1).astype(np.float32)
    sin_np = np.concatenate([np.sin(freqs), np.sin(freqs)], axis=-1).astype(np.float32)
    self.rope_cos = Tensor(cos_np, device=device).realize()
    self.rope_sin = Tensor(sin_np, device=device).realize()

    self._decode_runner: Qwen4DecodeGraphRunner | None = None
    self._decode_jit: TinyJit | None = None
    self._decode_jit_pre: TinyJit | None = None
    self._decode_jit_post: TinyJit | None = None
    self._prefill_runner: Qwen4PrefillGraphRunner | None = None
    self._prefill_jit: TinyJit | None = None
    self._head_jit: TinyJit | None = None
    self._prefill_pos_buf = Tensor.zeros((4,), dtype=dtypes.int32, device=device).realize()
    self._last_ple_wall_s: float = 0.0
    self._last_post_ple_s: float = 0.0

    self._init_caches(batch_size=1)

  def _ensure_packed_weights(self) -> None:
    cfg = self.cfg
    self.final_hc = _pack_hc_weights(self.final_hc, cfg.hc_count, cfg.hidden_size, cfg.hc_lowrank)
    for layer in self.layers:
      layer.attn_hc = _pack_hc_weights(layer.attn_hc, cfg.hc_count, cfg.hidden_size, cfg.hc_lowrank)
      layer.mlp_hc = _pack_hc_weights(layer.mlp_hc, cfg.hc_count, cfg.hidden_size, cfg.hc_lowrank)
      if layer.gdn is not None and layer.gdn.in_proj_fused is None:
        g = layer.gdn
        assert g.in_proj_qkv is not None and g.in_proj_z is not None and g.in_proj_b is not None and g.in_proj_a is not None
        g.in_proj_fused = _concat_mxfp8([g.in_proj_qkv, g.in_proj_z, g.in_proj_b, g.in_proj_a])
        g.in_proj_qkv = g.in_proj_z = g.in_proj_b = g.in_proj_a = None
      if layer.qsa is not None and layer.qsa.qkvi_fused is None:
        q = layer.qsa
        assert q.q_proj is not None and q.k_proj is not None and q.v_proj is not None and q.idx_qk_proj is not None
        q.qkvi_fused = _concat_mxfp8([q.q_proj, q.k_proj, q.v_proj, q.idx_qk_proj])
        q.q_proj = q.k_proj = q.v_proj = q.idx_qk_proj = None
      m = layer.moe
      if m.sh_gu_fused is None:
        assert m.sh_gate is not None and m.sh_up is not None
        m.sh_gu_fused = _concat_mxfp8([m.sh_gate, m.sh_up])
        m.sh_gate = m.sh_up = None
      if m.router_sh_w is None:
        assert m.router_w is not None and m.sh_gate_inp is not None
        m.router_sh_w = m.router_w.cat(m.sh_gate_inp, dim=0).contiguous().realize()
        m.router_w = m.sh_gate_inp = None

  def _init_caches(self, batch_size: int) -> None:
    if self._decode_runner is not None:
      self._decode_runner.close()
      self._decode_runner = None
    if self._prefill_runner is not None:
      self._prefill_runner.close()
      self._prefill_runner = None
    self._decode_jit = None
    self._decode_jit_pre = None
    self._decode_jit_post = None
    self._prefill_jit = None
    self._head_jit = None

    cfg = self.cfg
    self.batch_size = batch_size
    self.seq_pos = 0
    self.token_histories: list[list[int]] = [[] for _ in range(batch_size)]

    conv_dim = cfg.linear_num_key_heads * cfg.linear_key_head_dim * 2 + cfg.linear_num_value_heads * cfg.linear_value_head_dim
    gdn_conv_len = cfg.linear_conv_kernel_dim - 1
    ple_conv_len = (cfg.ple_conv_kernel_size - 1) * cfg.ngram_size
    cr = cfg.indexer_compress_ratio
    max_blocks = cfg.max_context // cr
    tc = self.prefill_chunk_size
    ring_size = max(64, ((tc + 16 + cr - 1) // cr) * cr)

    self.gdn_conv_states: dict[int, Tensor] = {}
    self.gdn_rec_states: dict[int, Tensor] = {}
    self.ple_conv_states: dict[int, Tensor] = {}
    self.kv_k_caches: dict[int, Tensor] = {}
    self.kv_v_caches: dict[int, Tensor] = {}
    self.idx_k_rings: dict[int, Tensor] = {}
    self.idx_k_blk_caches: dict[int, Tensor] = {}

    for i, layer in enumerate(self.layers):
      if layer.ple is not None:
        self.ple_conv_states[i] = Tensor.zeros(
          batch_size, ple_conv_len, cfg.hc_count * cfg.hidden_size, dtype=dtypes.float32, device=self.device
        ).realize()
      if layer.layer_type == "linear_attention":
        self.gdn_conv_states[i] = Tensor.zeros(
          batch_size, gdn_conv_len, conv_dim, dtype=dtypes.float32, device=self.device
        ).realize()
        self.gdn_rec_states[i] = Tensor.zeros(
          batch_size, cfg.linear_num_value_heads, cfg.linear_value_head_dim, cfg.linear_key_head_dim,
          dtype=dtypes.float32, device=self.device
        ).realize()
      else:
        self.kv_k_caches[i] = Tensor.zeros(
          batch_size, cfg.num_key_value_heads, cfg.max_context, cfg.head_dim,
          dtype=dtypes.float16, device=self.device
        ).realize()
        self.kv_v_caches[i] = Tensor.zeros(
          batch_size, cfg.num_key_value_heads, cfg.max_context, cfg.head_dim,
          dtype=dtypes.float16, device=self.device
        ).realize()
        self.idx_k_rings[i] = Tensor.zeros(
          batch_size, ring_size, cfg.indexer_head_dim,
          dtype=dtypes.float16, device=self.device
        ).realize()
        self.idx_k_blk_caches[i] = Tensor.zeros(
          batch_size, max_blocks, cfg.indexer_head_dim,
          dtype=dtypes.float16, device=self.device
        ).realize()

  def reset(self, batch_size: int = 1) -> None:
    if batch_size != self.batch_size:
      self._init_caches(batch_size)
      return
    self.seq_pos = 0
    self.token_histories = [[] for _ in range(batch_size)]

  def close(self) -> None:
    if self._decode_runner is not None:
      self._decode_runner.close()
      self._decode_runner = None
    if self._prefill_runner is not None:
      self._prefill_runner.close()
      self._prefill_runner = None
    if self.ple_storage is not None:
      self.ple_storage.close()
      self.ple_storage = None

  def _embed_np(self, token_ids_np: np.ndarray) -> np.ndarray:
    u16 = self.embed_tokens_u16[token_ids_np]
    return (u16.astype(np.uint32) << 16).view(np.float32)

  def _lookup_ple_raw(self, batch_tokens: list[list[int]]) -> np.ndarray | None:
    if self.ple_storage is None or self.ple_meta is None:
      return None
    rids = batch_row_ids(
      batch_tokens, self.token_histories,
      self.ple_meta["eos"], self.ple_meta["multipliers"], self.ple_meta["sizes"], self.ple_meta["offsets"]
    )
    return self.ple_storage.lookup_rows_raw(rids)

  def _gated_residual_pre(self, hyper_x: Tensor, hc: GatedResidualWeights,
                          pos_buf: Tensor | None = None) -> tuple[Tensor, Tensor | None]:
    assert hc.down_inj_bf16x is not None and hc.up_bf16x is not None
    cfg = self.cfg
    B, T, _ = hyper_x.shape
    M = B * T
    I_hc = cfg.hc_count * cfg.hidden_size
    use_bf16_xn = (M >= 128 and I_hc % 64 == 0 and cfg.hc_lowrank % 64 == 0)
    if use_bf16_xn:
      xn = cuda_grouped_rmsnorm_bf16(hyper_x, hc.hc_norm_w, cfg.hc_count, cfg.hidden_size, cfg.rms_norm_eps, pos_buf=pos_buf)
    else:
      xn = cuda_grouped_rmsnorm(hyper_x, hc.hc_norm_w, cfg.hc_count, cfg.hidden_size, cfg.rms_norm_eps, pos_buf=pos_buf)
    xn2 = xn.reshape(M, I_hc)
    sm_d, ex_d, hd_d, rw_d, _, _ = hc.down_inj_bf16x
    mix_mid, inj_w = cuda_bf16x_hc_down_inj(
      sm_d, ex_d, hd_d, rw_d, xn2, M=M, LR=cfg.hc_lowrank, HC=cfg.hc_count, I=I_hc,
      has_inject=hc.has_inject, pos_buf=pos_buf, x_is_bf16=use_bf16_xn,
    )
    sm_u, ex_u, hd_u, rw_u, _, _ = hc.up_bf16x
    mixed = cuda_bf16x_hc_up_mix(
      sm_u, ex_u, hd_u, rw_u, mix_mid, xn2, M=M, D=cfg.hidden_size, LR=cfg.hc_lowrank,
      hc_count=cfg.hc_count, pos_buf=pos_buf, x_is_bf16=use_bf16_xn,
    )
    return mixed.reshape(B, T, cfg.hidden_size), inj_w

  def _gated_residual_inject(self, hyper_x: Tensor, sub_out: Tensor, inj_w: Tensor,
                             pos_buf: Tensor | None = None) -> Tensor:
    return cuda_hc_inject_add(hyper_x, sub_out, inj_w, hc_count=self.cfg.hc_count, pos_buf=pos_buf)

  def _ple_forward(self, layer_idx: int, hyper_x: Tensor, ple_w: PLEWeights,
                   ple_raw_u8: Tensor, pos_buf: Tensor, use_pb: bool = False) -> Tensor:
    cfg = self.cfg
    B, T, _ = hyper_x.shape
    pb = pos_buf if use_pb else None
    rpt = max(1, self.num_ple_heads)
    if self.ple_fmt == "mxfp8":
      emb = cuda_mxfp8_ple_decode(ple_raw_u8, pos_buf=pb, rows_per_tok=rpt, row_dim=self.ple_row_dim)
    elif self.ple_fmt == "bf16":
      emb = cuda_bf16_ple_decode(ple_raw_u8, pos_buf=pb, rows_per_tok=rpt, row_dim=self.ple_row_dim)
    elif self.ple_fmt == "nvfp4":
      assert self.ple_scale2_t is not None
      emb = cuda_nvfp4_ple_decode(ple_raw_u8, self.ple_scale2_t, pos_buf=pb, rows_per_tok=rpt, row_dim=self.ple_row_dim)
    else:
      raise ValueError(f"Unsupported PLE fmt: {self.ple_fmt}")
    emb = emb.reshape(B, T, cfg.ple_embed_dim)
    k = cuda_grouped_rmsnorm(
      cuda_bf16_linear(ple_w.key_proj, emb, pos_buf=pb), ple_w.norm_key, cfg.hc_count, cfg.hidden_size, cfg.rms_norm_eps,
      pos_buf=pb,
    )
    v = cuda_bf16_linear(ple_w.value_proj, emb, pos_buf=pb)
    q = cuda_grouped_rmsnorm(hyper_x, ple_w.norm_query, cfg.hc_count, cfg.hidden_size, cfg.rms_norm_eps, pos_buf=pb)
    gated, conv_in = cuda_ple_gate_and_norm(k, v, q, ple_w.norm_conv, hc_count=cfg.hc_count, eps=cfg.rms_norm_eps, pos_buf=pb)
    conv_out = cuda_causal_conv1d_silu_inplace(
      conv_in, ple_w.conv1d, self.ple_conv_states[layer_idx], pos_buf, dilation=cfg.ngram_size
    )
    return cuda_add3(hyper_x, gated, conv_out, pos_buf=pb)

  def _gdn_forward(self, layer_idx: int, x: Tensor, w: GDNWeights, pos_buf: Tensor,
                   use_pb: bool = False) -> Tensor:
    assert w.in_proj_fused is not None and w.out_proj is not None
    assert w.conv1d is not None and w.neg_exp_a is not None and w.dt_bias is not None and w.norm_w is not None
    cfg = self.cfg
    conv_dim = cfg.linear_num_key_heads * 256 + cfg.linear_num_value_heads * 128
    v_dim = cfg.linear_num_value_heads * 128
    h_v = cfg.linear_num_value_heads
    total_dim = conv_dim + v_dim + 2 * h_v
    pb = pos_buf if use_pb else None

    fused = _mxfp8_linear(x, w.in_proj_fused.w, w.in_proj_fused.s, pos_buf=pb)
    conv_out = cuda_causal_conv1d_silu_inplace(
      fused, w.conv1d, self.gdn_conv_states[layer_idx], pos_buf, dilation=1, x_stride=total_dim
    )
    core = cuda_gdn_recurrence_fused_inplace(
      conv_out, fused, fused, w.neg_exp_a, w.dt_bias, self.gdn_rec_states[layer_idx], pos_buf,
      h_k=cfg.linear_num_key_heads, h_v=h_v,
      ba_stride=total_dim, b_offset=conv_dim + v_dim, a_offset=conv_dim + v_dim + h_v,
    )
    gated = cuda_rmsnorm_gated_sigmoid(
      core, fused, w.norm_w, eps=cfg.rms_norm_eps, z_stride=total_dim, z_offset=conv_dim, pos_buf=pb,
    )
    return _mxfp8_linear(gated, w.out_proj.w, w.out_proj.s, pos_buf=pb)

  def _qsa_forward(self, layer_idx: int, x: Tensor, w: QSAWeights, pos_buf: Tensor,
                   is_prefill_graph: bool = False) -> Tensor:
    assert w.qkvi_fused is not None and w.o_proj is not None
    assert w.q_norm is not None and w.k_norm is not None and w.idx_q_norm is not None and w.idx_k_norm is not None
    cfg = self.cfg
    B, T, _ = x.shape
    assert B == 1

    fused_qkvi = _mxfp8_linear(x, w.qkvi_fused.w, w.qkvi_fused.s, pos_buf=(pos_buf if is_prefill_graph else None))
    q, gate, iq, kv_k_after, kv_v_after, idx_k_ring_after = cuda_qsa_prep_and_cache_update_fused(
      fused_qkvi, w.q_norm, w.k_norm, w.idx_q_norm,
      self.rope_cos, self.rope_sin,
      self.kv_k_caches[layer_idx], self.kv_v_caches[layer_idx], self.idx_k_rings[layer_idx],
      pos_buf,
      h_q=cfg.num_attention_heads, h_kv=cfg.num_key_value_heads,
      head_dim=cfg.head_dim, rope_dim=cfg.rope_dim,
      idx_n_heads=cfg.indexer_n_heads, idx_head_dim=cfg.indexer_head_dim,
      eps=cfg.rms_norm_eps,
    )
    idx_k_blk_after = cuda_qsa_update_idx_blocks(
      idx_k_ring_after, self.idx_k_blk_caches[layer_idx],
      w.idx_k_norm, self.rope_cos, self.rope_sin, pos_buf,
      T=T, compress_ratio=cfg.indexer_compress_ratio,
      idx_head_dim=cfg.indexer_head_dim, rope_dim=cfg.rope_dim,
      eps=cfg.rms_norm_eps,
    )
    sel_blocks_after, sel_meta_after = cuda_qsa_indexer_topk(
      iq, idx_k_blk_after, pos_buf,
      indexer_budget=cfg.indexer_budget, compress_ratio=cfg.indexer_compress_ratio,
      idx_n_heads=cfg.indexer_n_heads, idx_head_dim=cfg.indexer_head_dim,
    )
    attn_out = cuda_qsa_flash_attn(
      q, gate, kv_k_after, kv_v_after,
      sel_blocks_after, sel_meta_after, pos_buf,
      h_q=cfg.num_attention_heads, h_kv=cfg.num_key_value_heads,
      head_dim=cfg.head_dim, compress_ratio=cfg.indexer_compress_ratio,
      block_topk=cfg.indexer_budget // cfg.indexer_compress_ratio,
    )
    return _mxfp8_linear(attn_out, w.o_proj.w, w.o_proj.s, pos_buf=(pos_buf if is_prefill_graph else None))

  def _moe_forward(self, layer_idx: int, x: Tensor, w: MoEWeights, pos_buf: Tensor,
                   is_prefill_graph: bool = False) -> Tensor:
    assert w.sh_gu_fused is not None and w.sh_down is not None and w.router_sh_w is not None
    assert w.gate_exps is not None and w.up_exps is not None and w.down_exps is not None
    cfg = self.cfg
    B, T, D = x.shape
    M = B * T
    E = cfg.num_experts
    K = cfg.num_experts_per_tok
    x2 = x.reshape(M, D)
    pb = pos_buf if is_prefill_graph else None

    sh_mid = cuda_mxfp8_gate_up_silu(w.sh_gu_fused.w, w.sh_gu_fused.s, x2, pos_buf=pb)
    sh_out = cuda_mxfp8_dense_gemm(w.sh_down.w, w.sh_down.s, sh_mid, pos_buf=pb)

    router_sh_logits = cuda_bf16_linear(w.router_sh_w, x2, pos_buf=pb)
    sel_t, weights_t = cuda_router_topk(router_sh_logits, k=K, norm_topk=cfg.norm_topk_prob, num_experts=E, pos_buf=pb)

    if is_prefill_graph and M >= 128 and D % 128 == 0 and cfg.moe_intermediate_size % 64 == 0 and _supports_hw_fp4(self.device):
      tile_m = 256 if M > 4096 else 128
      sp, tmeta, tcnt = cuda_moe_group_sort_tiles(sel_t, pos_buf, E=E, K=K, M=M, tile_m=tile_m)
      xq, xsc, xs2 = cuda_quant_nvfp4(x2, pos_buf=pos_buf)
      mid_rank = cuda_nvfp4_moe_grouped_fp4tc_gu(
        w.gate_exps.w, w.gate_exps.s, w.gate_exps.s2,
        w.up_exps.w, w.up_exps.s, w.up_exps.s2,
        xq, xsc, xs2, sp, tmeta, tcnt, E=E, K=K, M=M,
      )
      mq, msc, ms2 = cuda_quant_nvfp4(mid_rank, pos_buf=pos_buf, rows_per_tok=K)
      out_init = cuda_moe_init_shared_out(
        sh_out, router_sh_logits, sh_gate_stride=E + 1, sh_gate_offset=E, pos_buf=pos_buf,
      )
      out = cuda_nvfp4_moe_grouped_fp4tc_down_add(
        out_init, w.down_exps.w, w.down_exps.s, w.down_exps.s2,
        mq, msc, ms2, weights_t, sp, tmeta, tcnt, E=E, K=K, M=M,
      )
      return out.reshape(B, T, D)

    if is_prefill_graph:
      exp_off_a, sorted_a = cuda_moe_group_sort(sel_t, pos_buf, E=E, K=K, M=M)
      mid = cuda_nvfp4_moe_grouped_gate_up_silu(
        w.gate_exps.w, w.gate_exps.s, w.gate_exps.s2,
        w.up_exps.w, w.up_exps.s, w.up_exps.s2,
        x2, exp_off_a, sorted_a, E=E, K=K, M=M,
      )
      d = cuda_nvfp4_moe_grouped_down(
        w.down_exps.w, w.down_exps.s, w.down_exps.s2,
        mid, exp_off_a, sorted_a, E=E, K=K, M=M,
      )
    else:
      mid = cuda_nvfp4_moe_gate_up_silu(
        w.gate_exps.w, w.gate_exps.s, w.gate_exps.s2,
        w.up_exps.w, w.up_exps.s, w.up_exps.s2,
        x2, sel_t, x_share=K,
      )
      d = cuda_nvfp4_sep_gemv(w.down_exps.w, w.down_exps.s, w.down_exps.s2, mid, sel=sel_t, x_share=1)

    out = cuda_moe_weighted_sum_add(
      d, weights_t, sh_out, router_sh_logits, k=K, sh_gate_stride=E + 1, sh_gate_offset=E, pos_buf=pb
    )
    return out.reshape(B, T, D)

  def _lm_head(self, x_last: Tensor) -> Tensor:
    B = int(x_last.shape[0])
    if self.lm_head_bf16x is not None:
      sm_b, exp_b, hdr_b, raw_b, O, I = self.lm_head_bf16x
      return cuda_dense_bf16x_gemm(sm_b, exp_b, hdr_b, raw_b, x_last, B, O, I)
    assert self.lm_head_bf16_fallback is not None
    return cuda_bf16_linear(self.lm_head_bf16_fallback, x_last)

  def _run_layers_static(self, emb_buf: Tensor | None, ple_raw_buf: Tensor | None, pos_buf: Tensor,
                         is_prefill_graph: bool, start_layer: int = 0, end_layer: int | None = None,
                         init_hx: Tensor | None = None) -> Tensor:
    cfg = self.cfg
    pb = pos_buf if is_prefill_graph else None
    if init_hx is not None:
      hyper_x = init_hx
    else:
      assert emb_buf is not None
      hyper_x = cuda_expand_hyper_x(emb_buf, hc_count=cfg.hc_count, pos_buf=pb)
    stop = len(self.layers) if end_layer is None else int(end_layer)
    for i in range(start_layer, stop):
      layer = self.layers[i]
      if layer.ple is not None:
        assert ple_raw_buf is not None
        hyper_x = self._ple_forward(i, hyper_x, layer.ple, ple_raw_buf, pos_buf, use_pb=is_prefill_graph)
        if is_prefill_graph:
          hyper_x = hyper_x.realize()

      mixed, inj_w = self._gated_residual_pre(hyper_x, layer.attn_hc, pos_buf=pb)
      assert inj_w is not None
      if layer.layer_type == "linear_attention":
        assert layer.gdn is not None
        sub = self._gdn_forward(i, mixed, layer.gdn, pos_buf, use_pb=is_prefill_graph)
      else:
        assert layer.qsa is not None
        sub = self._qsa_forward(i, mixed, layer.qsa, pos_buf, is_prefill_graph=is_prefill_graph)
      hyper_x = self._gated_residual_inject(hyper_x, sub, inj_w, pos_buf=pb)
      if is_prefill_graph:
        hyper_x = hyper_x.realize()

      mixed_m, inj_m = self._gated_residual_pre(hyper_x, layer.mlp_hc, pos_buf=pb)
      assert inj_m is not None
      moe_out = self._moe_forward(i, mixed_m, layer.moe, pos_buf, is_prefill_graph=is_prefill_graph)
      hyper_x = self._gated_residual_inject(hyper_x, moe_out, inj_m, pos_buf=pb)
      if is_prefill_graph:
        hyper_x = hyper_x.realize()
    return hyper_x

  def _decode_graph_body(self, emb_buf: Tensor, ple_raw_buf: Tensor, pos_buf: Tensor,
                         logits_buf: Tensor, out_tok_buf: Tensor) -> None:
    hyper_x = self._run_layers_static(emb_buf, ple_raw_buf, pos_buf, is_prefill_graph=False)
    final_hidden, _ = self._gated_residual_pre(hyper_x, self.final_hc, pos_buf=None)
    logits = self._lm_head(final_hidden.reshape(1, self.cfg.hidden_size))
    tok_after, logits_after = cuda_argmax_f32(logits, out_tok_buf, logits_buf)
    Tensor.realize(tok_after, logits_after)

  def _decode_pre_body(self, emb_buf: Tensor, pos_buf: Tensor, mid_hx_buf: Tensor) -> None:
    assert self._ple_split_idx is not None and self._ple_split_idx > 0
    hyper_x = self._run_layers_static(
      emb_buf, None, pos_buf, is_prefill_graph=False, start_layer=0, end_layer=self._ple_split_idx
    )
    mid_hx_buf.assign(hyper_x).realize()

  def _decode_post_body(self, mid_hx_buf: Tensor, ple_raw_buf: Tensor, pos_buf: Tensor,
                        logits_buf: Tensor, out_tok_buf: Tensor) -> None:
    assert self._ple_split_idx is not None and self._ple_split_idx > 0
    hyper_x = self._run_layers_static(
      None, ple_raw_buf, pos_buf, is_prefill_graph=False,
      start_layer=self._ple_split_idx, end_layer=len(self.layers), init_hx=mid_hx_buf,
    )
    final_hidden, _ = self._gated_residual_pre(hyper_x, self.final_hc, pos_buf=None)
    logits = self._lm_head(final_hidden.reshape(1, self.cfg.hidden_size))
    tok_after, logits_after = cuda_argmax_f32(logits, out_tok_buf, logits_buf)
    Tensor.realize(tok_after, logits_after)

  def _prefill_graph_body(self, emb_buf: Tensor, ple_raw_buf: Tensor, pos_buf: Tensor,
                          last_hx_buf: Tensor) -> None:
    hyper_x = self._run_layers_static(emb_buf, ple_raw_buf, pos_buf, is_prefill_graph=True)
    last_after = cuda_gather_last_row(hyper_x, pos_buf, last_hx_buf)
    last_after.realize()

  def _head_body(self, last_hx: Tensor) -> Tensor:
    final_hidden, _ = self._gated_residual_pre(last_hx, self.final_hc, pos_buf=None)
    return self._lm_head(final_hidden.reshape(1, self.cfg.hidden_size)).realize()

  def _ensure_decode_runner(self) -> Qwen4DecodeGraphRunner:
    if self._decode_runner is None:
      self._decode_runner = Qwen4DecodeGraphRunner(
        self.device, self.cfg.hidden_size, self.cfg.vocab_size,
        hc_count=self.cfg.hc_count, num_ple_heads=self.num_ple_heads,
        ple_row_bytes=self.ple_row_bytes,
      )
    if self._ple_split_idx is not None:
      if self._decode_jit_pre is None:
        self._decode_jit_pre = TinyJit(self._decode_pre_body)
      if self._decode_jit_post is None:
        self._decode_jit_post = TinyJit(self._decode_post_body)
    elif self._decode_jit is None:
      self._decode_jit = TinyJit(self._decode_graph_body)
    return self._decode_runner

  def _ensure_prefill_runner(self) -> tuple[Qwen4PrefillGraphRunner, TinyJit, TinyJit]:
    if self._prefill_runner is None:
      self._prefill_runner = Qwen4PrefillGraphRunner(
        self.device, self.prefill_chunk_size, self.cfg.hidden_size,
        hc_count=self.cfg.hc_count, num_ple_heads=self.num_ple_heads,
        ple_row_bytes=self.ple_row_bytes,
      )
    if self._prefill_jit is None:
      self._prefill_jit = TinyJit(self._prefill_graph_body)
    if self._head_jit is None:
      self._head_jit = TinyJit(self._head_body)
    return self._prefill_runner, self._prefill_jit, self._head_jit

  def decode_token_greedy(self, token_id: int) -> int:
    assert self.batch_size == 1
    assert self.seq_pos < self.cfg.max_context, f"Exceeded max_context={self.cfg.max_context}"
    runner = self._ensure_decode_runner()
    emb_np = self._embed_np(np.asarray([[int(token_id)]], dtype=np.int64))
    if self._ple_split_idx is not None:
      assert self._decode_jit_pre is not None and self._decode_jit_post is not None
      next_tok, _, ple_wall_s, post_ple_s = runner.step_overlapped(
        self._decode_jit_pre, self._decode_jit_post, emb_np,
        lambda: self._lookup_ple_raw([[int(token_id)]]),
        self.seq_pos, return_logits=False,
      )
      self._last_ple_wall_s = ple_wall_s
      self._last_post_ple_s = post_ple_s
    else:
      assert self._decode_jit is not None
      t0 = time.perf_counter()
      ple_raw_np = self._lookup_ple_raw([[int(token_id)]])
      t1 = time.perf_counter()
      next_tok, _ = runner.step(self._decode_jit, emb_np, ple_raw_np, self.seq_pos, return_logits=False)
      t2 = time.perf_counter()
      self._last_ple_wall_s = t1 - t0
      self._last_post_ple_s = t2 - t1
    self.seq_pos += 1
    self.token_histories[0].append(int(token_id))
    return next_tok

  def forward_tokens(self, batch_tokens: list[list[int]], reset: bool = False) -> Tensor:
    B = len(batch_tokens)
    T = len(batch_tokens[0])
    assert B == self.batch_size and B == 1 and all(len(r) == T for r in batch_tokens)
    if reset:
      self.reset(B)
    assert self.seq_pos + T <= self.cfg.max_context

    if T == 1 and self.use_cuda_graph:
      runner = self._ensure_decode_runner()
      tok = int(batch_tokens[0][0])
      emb_np = self._embed_np(np.asarray([[tok]], dtype=np.int64))
      if self._ple_split_idx is not None:
        assert self._decode_jit_pre is not None and self._decode_jit_post is not None
        runner.step_overlapped(
          self._decode_jit_pre, self._decode_jit_post, emb_np,
          lambda: self._lookup_ple_raw([[tok]]),
          self.seq_pos, return_logits=False,
        )
      else:
        assert self._decode_jit is not None
        ple_raw_np = self._lookup_ple_raw([[tok]])
        runner.step(self._decode_jit, emb_np, ple_raw_np, self.seq_pos, return_logits=False)
      self.seq_pos += 1
      self.token_histories[0].append(tok)
      return runner.logits_buf

    if self.use_cuda_graph:
      pf_runner, pf_jit, head_jit = self._ensure_prefill_runner()
      chunk = self.prefill_chunk_size
      slot = 0
      if self.ple_storage is not None and self.ple_meta is not None and T > chunk:
        n_prev = len(self.ple_meta["multipliers"]) - 1
        hist_cur = list(self.token_histories[0][-n_prev:]) if n_prev > 0 else []
        chunk_rids: list[np.ndarray] = []
        for off in range(0, T, chunk):
          sub = batch_tokens[0][off:min(T, off + chunk)]
          rids = batch_row_ids(
            [sub], [hist_cur],
            eos=self.ple_meta["eos"], multipliers=self.ple_meta["multipliers"],
            sizes=self.ple_meta["sizes"], offsets=self.ple_meta["offsets"],
          )
          chunk_rids.append(rids)
          if n_prev > 0:
            hist_cur = (hist_cur + sub)[-n_prev:]
        with PLEPrefetcher(self.ple_storage, chunk_rids, max_ahead=2) as prefetcher:
          for off in range(0, T, chunk):
            end = min(T, off + chunk)
            sub_toks = batch_tokens[0][off:end]
            n_valid = len(sub_toks)
            emb_np = self._embed_np(np.asarray([sub_toks], dtype=np.int64))
            ple_raw_np = prefetcher.next()
            pf_runner.stage_slot(slot, emb_np, ple_raw_np, start_pos=self.seq_pos, n_valid=n_valid)
            pf_runner.launch_slot(pf_jit, slot)
            self.seq_pos += n_valid
            self.token_histories[0].extend(sub_toks)
            slot ^= 1
      else:
        for off in range(0, T, chunk):
          end = min(T, off + chunk)
          sub_toks = batch_tokens[0][off:end]
          n_valid = len(sub_toks)
          emb_np = self._embed_np(np.asarray([sub_toks], dtype=np.int64))
          ple_raw_np = self._lookup_ple_raw([sub_toks])
          pf_runner.stage_slot(slot, emb_np, ple_raw_np, start_pos=self.seq_pos, n_valid=n_valid)
          pf_runner.launch_slot(pf_jit, slot)
          self.seq_pos += n_valid
          self.token_histories[0].extend(sub_toks)
          slot ^= 1
      last_hx = pf_runner.sync()
      return head_jit(last_hx)

    logits: Tensor | None = None
    for tok in batch_tokens[0]:
      pos_arr = np.array([self.seq_pos, 1, 0, 0], dtype=np.int32)
      self._prefill_pos_buf.assign(Tensor(pos_arr, dtype=dtypes.int32, device=self.device)).realize()
      emb_t = Tensor(self._embed_np(np.asarray([[tok]], dtype=np.int64)), dtype=dtypes.float32, device=self.device)
      ple_raw = self._lookup_ple_raw([[tok]])
      ple_t = (
        Tensor(ple_raw.reshape(-1, self.ple_row_bytes), dtype=dtypes.uint8, device=self.device)
        if ple_raw is not None else Tensor.zeros((1, self.ple_row_bytes), dtype=dtypes.uint8, device=self.device)
      )
      hx = self._run_layers_static(emb_t, ple_t, self._prefill_pos_buf, is_prefill_graph=False)
      self.seq_pos += 1
      self.token_histories[0].append(int(tok))
      logits = self._head_body(hx)
    assert logits is not None
    return logits

  def generate_greedy(self, prompt_tokens: list[int], max_new_tokens: int = 128,
                      stop_ids: set[int] | None = None) -> dict:
    assert len(prompt_tokens) > 0 and max_new_tokens > 0
    stop = stop_ids or set()

    t_pf0 = time.perf_counter()
    logits = self.forward_tokens([prompt_tokens], reset=True)
    next_tok = int(np.argmax(logits.numpy()[0]))
    t_pf1 = time.perf_counter()

    generated: list[int] = [next_tok]
    step_times: list[float] = []
    ple_times: list[float] = []
    gpu_times: list[float] = []
    if next_tok not in stop:
      for _ in range(max_new_tokens - 1):
        ts0 = time.perf_counter()
        if self.use_cuda_graph and self.batch_size == 1:
          next_tok = self.decode_token_greedy(next_tok)
          ple_times.append(self._last_ple_wall_s)
          gpu_times.append(self._last_post_ple_s)
        else:
          lg = self.forward_tokens([[next_tok]], reset=False)
          next_tok = int(np.argmax(lg.numpy()[0]))
          ple_times.append(0.0)
          gpu_times.append(time.perf_counter() - ts0)
        ts1 = time.perf_counter()
        step_times.append(ts1 - ts0)
        generated.append(next_tok)
        if next_tok in stop:
          break

    pf_s = t_pf1 - t_pf0
    dec_all_s = sum(step_times)
    n_warm = 0
    if self._decode_runner is not None and self._decode_runner.is_captured:
      n_warm = 3 if (len(step_times) > 3 and max(step_times[:3]) > 2.0 * float(np.median(step_times[3:]))) else 0
    steady_times = step_times[n_warm:] if len(step_times) > n_warm else step_times
    steady_ple = ple_times[n_warm:] if len(ple_times) > n_warm else ple_times
    steady_gpu = gpu_times[n_warm:] if len(gpu_times) > n_warm else gpu_times
    dec_steady_s = sum(steady_times)

    return {
      "tokens": generated,
      "prompt_len": len(prompt_tokens),
      "prefill_s": pf_s,
      "prefill_tok_s": len(prompt_tokens) / max(pf_s, 1e-9),
      "prefill_graph_nodes": self._prefill_runner.num_graph_nodes if self._prefill_runner is not None else 0,
      "decode_steps": len(step_times),
      "decode_all_s": dec_all_s,
      "decode_all_tok_s": len(step_times) / max(dec_all_s, 1e-9) if step_times else 0.0,
      "decode_steady_steps": len(steady_times),
      "decode_steady_s": dec_steady_s,
      "decode_steady_tok_s": len(steady_times) / max(dec_steady_s, 1e-9) if steady_times else 0.0,
      "decode_steady_ple_ms": (sum(steady_ple) * 1e3 / len(steady_ple)) if steady_ple else 0.0,
      "decode_steady_gpu_ms": (sum(steady_gpu) * 1e3 / len(steady_gpu)) if steady_gpu else 0.0,
      "decode_steady_gpu_med_ms": round(float(np.median(steady_gpu)) * 1e3, 2) if steady_gpu else 0.0,
      "overlap": self._ple_split_idx is not None,
      "graph_nodes_pre": self._decode_runner.num_graph_nodes_pre if self._decode_runner is not None else 0,
      "graph_nodes_post": self._decode_runner.num_graph_nodes_post if self._decode_runner is not None else 0,
      "stripped_nodes": self._decode_runner.num_stripped_nodes if self._decode_runner is not None else 0,
    }


def load_qwen4_packed(
  packed_dir: str | Path,
  max_context: int = 32768,
  ple_cache_mb: int = 2048,
  ple_dir: str | Path | None = None,
  device: str = "CUDA",
  use_cuda_graph: bool = True,
  prefill_chunk_size: int = 256,
  use_bf16x_head: bool = True,
  verbose: bool = True,
) -> Qwen4TinygradModel:
  """Stream-load packed Qwen4-35B-A3B safetensors + O_DIRECT PLE with page-cache eviction."""
  t0 = time.perf_counter()
  root = Path(packed_dir)
  ple_root = Path(ple_dir) if ple_dir is not None else root
  # Open CUDA context before host allocations on unified-memory GB10
  _ = Device[device]

  raw_cfg = json.loads((root / "config.json").read_text(encoding="utf-8"))
  cfg = Qwen4Config.from_hf_config(raw_cfg, max_context=max_context)

  ple_meta = json.loads((ple_root / "ple_packed.json").read_text(encoding="utf-8"))
  ple_storage = PLEStorage.from_packed_dir(
    ple_root, max_cache_bytes=int(ple_cache_mb) * 1024 * 1024, use_o_direct=True,
  )
  if verbose:
    mi = read_meminfo_gib()
    print(
      f"[load] PLE ready: fmt={ple_storage.fmt} ({ple_storage.row_bytes}B/row), "
      f"o_direct={ple_storage.o_direct_active}, io_uring={ple_storage.io_uring_active}, "
      f"rows={ple_meta['total_rows']:,}, MemAvail={mi.get('MemAvailable', 0):.1f} GiB",
      flush=True,
    )

  reader = ShardedSafetensorsReader(root)

  def _load_mxfp8(prefix: str) -> MXFP8Weight:
    wm = reader.meta(prefix + ".weight")
    sm = reader.meta(prefix + ".weight_scale")
    return MXFP8Weight(
      w=_u8_tensor_from_bytes(reader.read_bytes(prefix + ".weight"), tuple(wm["shape"]), device=device),
      s=_u8_tensor_from_bytes(reader.read_bytes(prefix + ".weight_scale"), tuple(sm["shape"]), device=device),
    )

  def _load_nvfp4_stack(prefix: str) -> NVFP4ExpertStack:
    wm = reader.meta(prefix + ".weight")
    sm = reader.meta(prefix + ".weight_scale")
    s2m = reader.meta(prefix + ".weight_scale_2")
    return NVFP4ExpertStack(
      w=_u8_tensor_from_bytes(reader.read_bytes(prefix + ".weight"), tuple(wm["shape"]), device=device),
      s=_u8_tensor_from_bytes(reader.read_bytes(prefix + ".weight_scale"), tuple(sm["shape"]), device=device),
      s2=_f32_tensor_from_raw(reader.read_bytes(prefix + ".weight_scale_2"), s2m["dtype"], tuple(s2m["shape"]), device=device),
    )

  def _load_bf16(name: str) -> Tensor:
    m = reader.meta(name)
    return _bf16_tensor_from_bytes(reader.read_bytes(name), tuple(m["shape"]), device=device)

  def _load_f32(name: str, add_one: bool = False) -> Tensor:
    m = reader.meta(name)
    return _f32_tensor_from_raw(reader.read_bytes(name), m["dtype"], tuple(m["shape"]), add_one=add_one, device=device)

  def _load_hc(prefix: str, has_inject: bool = True) -> GatedResidualWeights:
    hc = GatedResidualWeights(
      hc_norm_w=_load_f32(prefix + ".hc_norm.weight", add_one=True),
      down_w=_load_bf16(prefix + ".input_mix_weight_down.weight"),
      up_w=_load_bf16(prefix + ".input_mix_weight_up.weight"),
      inject_w=_load_bf16(prefix + ".block_inject_weight.weight") if has_inject else None,
      has_inject=has_inject,
    )
    return _pack_hc_weights(hc, cfg.hc_count, cfg.hidden_size, cfg.hc_lowrank)

  # Embed tokens kept in host uint16 BF16 (only 0.95 GiB, zero VRAM)
  emb_key = "model.language_model.embed_tokens.weight"
  emb_m = reader.meta(emb_key)
  embed_tokens_u16 = np.frombuffer(reader.read_bytes(emb_key), dtype=np.uint16).reshape(tuple(emb_m["shape"])).copy()

  # Final hyper_connection_mixer & LM Head
  final_hc = _load_hc("model.language_model.hyper_connection_mixer", has_inject=False)
  lm_bf16 = _load_bf16("lm_head.weight")
  if use_bf16x_head:
    lm_head_bf16x = pack_bf16_to_bf16x(lm_bf16, cfg.vocab_size, cfg.hidden_size)
    lm_head_fallback = None
    del lm_bf16
  else:
    lm_head_bf16x = None
    lm_head_fallback = lm_bf16

  # Load 40 decoder layers
  layers: list[DecoderLayerWeights] = []
  for i in range(cfg.num_hidden_layers):
    p = f"model.language_model.layers.{i}"
    ltype = cfg.layer_types[i]
    attn_hc = _load_hc(f"{p}.attn_hyper_connection", has_inject=True)
    mlp_hc = _load_hc(f"{p}.mlp_hyper_connection", has_inject=True)

    gdn_w: GDNWeights | None = None
    qsa_w: QSAWeights | None = None
    if ltype == "linear_attention":
      in_qkv = _load_mxfp8(f"{p}.linear_attn.in_proj_qkv")
      in_z = _load_mxfp8(f"{p}.linear_attn.in_proj_z")
      in_b = _load_mxfp8(f"{p}.linear_attn.in_proj_b")
      in_a = _load_mxfp8(f"{p}.linear_attn.in_proj_a")
      in_fused = _concat_mxfp8([in_qkv, in_z, in_b, in_a])
      del in_qkv, in_z, in_b, in_a
      out_proj = _load_mxfp8(f"{p}.linear_attn.out_proj")
      c_m = reader.meta(f"{p}.linear_attn.conv1d.weight")
      c_arr = bf16_bytes_to_f32(reader.read_bytes(f"{p}.linear_attn.conv1d.weight"), tuple(c_m["shape"])).reshape(-1, cfg.linear_conv_kernel_dim).copy()
      a_arr = reader.read_f32(f"{p}.linear_attn.A_log")
      neg_exp_a = Tensor((-np.exp(a_arr)).astype(np.float32), device=device).realize()
      gdn_w = GDNWeights(
        in_proj_fused=in_fused,
        out_proj=out_proj,
        conv1d=Tensor(c_arr, dtype=dtypes.float32, device=device).realize(),
        neg_exp_a=neg_exp_a,
        dt_bias=_load_f32(f"{p}.linear_attn.dt_bias", add_one=False),
        norm_w=_load_f32(f"{p}.linear_attn.norm.weight", add_one=False),
      )
    else:
      qp = _load_mxfp8(f"{p}.self_attn.q_proj")
      kp = _load_mxfp8(f"{p}.self_attn.k_proj")
      vp = _load_mxfp8(f"{p}.self_attn.v_proj")
      ip = _load_mxfp8(f"{p}.self_attn.indexer.index_qk_proj")
      qkvi = _concat_mxfp8([qp, kp, vp, ip])
      del qp, kp, vp, ip
      qsa_w = QSAWeights(
        qkvi_fused=qkvi,
        o_proj=_load_mxfp8(f"{p}.self_attn.o_proj"),
        q_norm=_load_f32(f"{p}.self_attn.q_norm.weight", add_one=True),
        k_norm=_load_f32(f"{p}.self_attn.k_norm.weight", add_one=True),
        idx_q_norm=_load_f32(f"{p}.self_attn.indexer.q_layernorm.weight", add_one=True),
        idx_k_norm=_load_f32(f"{p}.self_attn.indexer.k_layernorm.weight", add_one=True),
      )

    ple_w: PLEWeights | None = None
    if (i + 1) in cfg.ple_layer_ids:
      pc_m = reader.meta(f"{p}.ple.conv1d.weight")
      pc_arr = bf16_bytes_to_f32(reader.read_bytes(f"{p}.ple.conv1d.weight"), tuple(pc_m["shape"])).reshape(-1, cfg.ple_conv_kernel_size).copy()
      ple_w = PLEWeights(
        key_proj=_load_bf16(f"{p}.ple.key_proj.weight"),
        value_proj=_load_bf16(f"{p}.ple.value_proj.weight"),
        norm_key=_load_f32(f"{p}.ple.norm_key.weight", add_one=True),
        norm_query=_load_f32(f"{p}.ple.norm_query.weight", add_one=True),
        norm_conv=_load_f32(f"{p}.ple.norm_conv.weight", add_one=True),
        conv1d=Tensor(pc_arr, dtype=dtypes.float32, device=device).realize(),
      )

    sh_g = _load_mxfp8(f"{p}.mlp.shared_expert.gate_proj")
    sh_u = _load_mxfp8(f"{p}.mlp.shared_expert.up_proj")
    sh_gu = _concat_mxfp8([sh_g, sh_u])
    del sh_g, sh_u
    rt_w = _load_bf16(f"{p}.mlp.gate.weight")
    sg_w = _load_bf16(f"{p}.mlp.shared_expert_gate.weight")
    rt_sh = rt_w.cat(sg_w, dim=0).contiguous().realize()
    del rt_w, sg_w
    moe_w = MoEWeights(
      router_sh_w=rt_sh,
      gate_exps=_load_nvfp4_stack(f"{p}.mlp.experts.gate_proj"),
      up_exps=_load_nvfp4_stack(f"{p}.mlp.experts.up_proj"),
      down_exps=_load_nvfp4_stack(f"{p}.mlp.experts.down_proj"),
      sh_gu_fused=sh_gu,
      sh_down=_load_mxfp8(f"{p}.mlp.shared_expert.down_proj"),
    )

    layers.append(DecoderLayerWeights(
      layer_type=ltype, attn_hc=attn_hc, mlp_hc=mlp_hc, moe=moe_w,
      gdn=gdn_w, qsa=qsa_w, ple=ple_w,
    ))
    if verbose and ((i + 1) % 10 == 0 or i + 1 == cfg.num_hidden_layers):
      mi = read_meminfo_gib()
      print(f"[load] {i + 1:2d}/{cfg.num_hidden_layers} layers loaded | MemAvail={mi.get('MemAvailable', 0):.1f} GiB", flush=True)

  for sh in reader.shards_in_order():
    reader.drop_shard_cache(sh)
  gc.collect()

  model = Qwen4TinygradModel(
    cfg=cfg,
    embed_tokens_bf16=embed_tokens_u16,
    layers=layers,
    final_hc=final_hc,
    lm_head_bf16x=lm_head_bf16x,
    lm_head_bf16_fallback=lm_head_fallback,
    ple_storage=ple_storage,
    ple_meta=ple_meta,
    device=device,
    use_cuda_graph=use_cuda_graph,
    prefill_chunk_size=prefill_chunk_size,
  )
  if verbose:
    mi = read_meminfo_gib()
    print(
      f"[load] Qwen4-35B-A3B ready in {time.perf_counter() - t0:.2f}s "
      f"(max_ctx={cfg.max_context}, MemAvail={mi.get('MemAvailable', 0):.1f} GiB, Cached={mi.get('Cached', 0):.1f} GiB)",
      flush=True,
    )
  return model
