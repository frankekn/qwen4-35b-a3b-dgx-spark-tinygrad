"""Unit, PTXAS 0-spill, and 4-layer MXFP8 MoE end-to-end parity tests for Qwen4-35B-A3B."""

from __future__ import annotations

import gc
import inspect
import json
import os
from pathlib import Path
import re
import shutil
import struct
import subprocess
from types import SimpleNamespace
import unittest
import uuid

import numpy as np
from tinygrad import Device, Tensor, dtypes

from cuda_kernels_qwen4 import (
  cuda_moe_group_sort_compact,
  cuda_moe_group_sort_tiles,
  cuda_moe_weighted_sum_add,
  cuda_mxfp8_moe_compact_down,
  cuda_mxfp8_moe_compact_gu_silu,
  cuda_mxfp8_moe_down_wsum_t1,
  cuda_mxfp8_moe_gate_up_silu,
  cuda_mxfp8_moe_grouped_tc_down,
  cuda_mxfp8_moe_grouped_tc_down_wsum_striped,
  cuda_mxfp8_moe_grouped_tc_gu,
  cuda_mxfp8_moe_grouped_tc_gu_q,
  cuda_quant_mxfp8,
  cuda_router_topk,
  get_kernel_sources,
)
from model_qwen4 import MXFP8ExpertStack, NVFP4ExpertStack, MoEWeights, PrefixCheckpointCache, Qwen4TinygradModel, load_qwen4_packed
from pack_qwen4 import (
  _pack_routed_down,
  _pack_routed_gate_up,
  _resolve_mxfp8_layer_set,
  pack_from_gguf,
  pack_mixed_from_packed,
  parse_layer_spec,
  write_safetensors,
)
from quant_sm121 import dequant_mxfp8, quantize_mxfp8_np
from safetensors_io import SafetensorsReader

REPO_ROOT = Path(__file__).resolve().parent
SCRATCH = REPO_ROOT / ".test_scratch"

GGML_TYPE_F32 = 0
GGML_TYPE_BF16 = 30
GGUF_TYPE_UINT32 = 4
GGUF_TYPE_FLOAT32 = 6
GGUF_TYPE_BOOL = 7
GGUF_TYPE_STRING = 8
GGUF_TYPE_ARRAY = 9


def _cos_sim(a: np.ndarray, b: np.ndarray) -> float:
  af = np.asarray(a, dtype=np.float64).reshape(-1)
  bf = np.asarray(b, dtype=np.float64).reshape(-1)
  return float(np.dot(af, bf) / (np.linalg.norm(af) * np.linalg.norm(bf) + 1e-18))


def _silu_f64(x: np.ndarray) -> np.ndarray:
  xf = np.asarray(x, dtype=np.float64)
  return xf / (1.0 + np.exp(-xf))


def _free_cuda() -> None:
  gc.collect()
  try:
    Device["CUDA"].synchronize()
    Device["CUDA"].allocator.free_cache()
  except Exception:
    pass


def _f32_to_bf16_u16(arr: np.ndarray) -> np.ndarray:
  u32 = np.ascontiguousarray(arr, dtype=np.float32).view(np.uint32)
  rounding = np.uint32(0x7FFF) + ((u32 >> np.uint32(16)) & np.uint32(1))
  return ((u32 + rounding) >> np.uint32(16)).astype(np.uint16)


def _write_safetensors_bf16(path: Path, tensors: dict[str, np.ndarray]) -> None:
  packed = {k: ("BF16", list(v.shape), _f32_to_bf16_u16(v).tobytes()) for k, v in tensors.items()}
  write_safetensors(path, packed)


def _pack_gguf_str(s: str) -> bytes:
  b = s.encode("utf-8")
  return struct.pack("<Q", len(b)) + b


def _pack_gguf_kv(key: str, val_type: int, val: object) -> bytes:
  out = bytearray(_pack_gguf_str(key))
  out.extend(struct.pack("<I", val_type))
  if val_type == GGUF_TYPE_UINT32:
    out.extend(struct.pack("<I", int(val)))  # type: ignore[arg-type]
  elif val_type == GGUF_TYPE_FLOAT32:
    out.extend(struct.pack("<f", float(val)))  # type: ignore[arg-type]
  elif val_type == GGUF_TYPE_BOOL:
    out.extend(struct.pack("<?", bool(val)))
  elif val_type == GGUF_TYPE_STRING:
    out.extend(_pack_gguf_str(str(val)))
  elif val_type == GGUF_TYPE_ARRAY:
    elem_type, items = val  # type: ignore[misc]
    out.extend(struct.pack("<IQ", int(elem_type), len(items)))
    for it in items:
      if elem_type == GGUF_TYPE_UINT32:
        out.extend(struct.pack("<I", int(it)))
      elif elem_type == GGUF_TYPE_BOOL:
        out.extend(struct.pack("<?", bool(it)))
      elif elem_type == GGUF_TYPE_STRING:
        out.extend(_pack_gguf_str(str(it)))
      else:
        raise ValueError(f"Unsupported GGUF array element type: {elem_type}")
  else:
    raise ValueError(f"Unsupported GGUF KV type: {val_type}")
  return bytes(out)


def _write_gguf_v3(
  path: Path,
  kvs: list[tuple[str, int, object]],
  tensors: list[tuple[str, tuple[int, ...], int, bytes]],
) -> None:
  hdr = bytearray()
  hdr.extend(b"GGUF")
  hdr.extend(struct.pack("<IQQ", 3, len(tensors), len(kvs)))
  for k, vt, v in kvs:
    hdr.extend(_pack_gguf_kv(k, vt, v))
  data_off = 0
  for name, shape, typ, blob in tensors:
    gguf_dims = tuple(reversed(shape))
    hdr.extend(_pack_gguf_str(name))
    hdr.extend(struct.pack("<I", len(gguf_dims)))
    for d in gguf_dims:
      hdr.extend(struct.pack("<Q", int(d)))
    hdr.extend(struct.pack("<iQ", int(typ), data_off))
    data_off += len(blob) + ((-len(blob)) % 32)
  hdr_pad = (-len(hdr)) % 32
  with path.open("wb") as f:
    f.write(hdr)
    if hdr_pad:
      f.write(b"\x00" * hdr_pad)
    for _, _, _, blob in tensors:
      f.write(blob)
      pad = (-len(blob)) % 32
      if pad:
        f.write(b"\x00" * pad)


def _make_synth_4l_gguf(gguf_path: Path, rng: np.random.Generator) -> dict[str, int]:
  D = 2048
  hc = 4
  hc_lr = 256
  I_hc = hc * D
  n_heads = 16
  n_kv = 2
  hd = 256
  rope_dim = 64
  idx_nh = 4
  idx_hd = 128
  h_k = 16
  h_v = 32
  v_dim = h_v * 128
  conv_dim = h_k * 128 * 2 + v_dim
  E = 256
  moe_inter = 512
  sh_inter = 512
  vocab = 1024
  eos_id = 1023
  ple_sizes = [251] * 16
  ple_rows = sum(ple_sizes)
  ple_row_dim = 128
  mults = [1000003, 2000003, 3000017]

  def _tile_exp(O: int, I: int, tile: int = 8) -> np.ndarray:
    sub = (rng.standard_normal((tile, O, I)) * 0.03).astype(np.float32)
    return np.ascontiguousarray(np.tile(sub, (E // tile, 1, 1)))

  def _blob(arr: np.ndarray) -> tuple[int, bytes]:
    if arr.ndim == 1:
      return GGML_TYPE_F32, np.ascontiguousarray(arr, dtype="<f4").tobytes()
    return GGML_TYPE_BF16, _f32_to_bf16_u16(arr).tobytes()

  w: dict[str, np.ndarray] = {
    "token_embd.weight": (rng.standard_normal((vocab, D)) * 0.05).astype(np.float32),
    "output.weight": (rng.standard_normal((vocab, D)) * 0.03).astype(np.float32),
    "output_hc_norm.weight": (rng.standard_normal((I_hc,)) * 0.05 + 1.0).astype(np.float32),
    "output_hc_down.weight": (rng.standard_normal((hc_lr, I_hc)) * 0.03).astype(np.float32),
    "output_hc_up.weight": (rng.standard_normal((I_hc, hc_lr)) * 0.03).astype(np.float32),
    "per_layer_token_embd.weight": (rng.standard_normal((ple_rows, ple_row_dim)) * 0.08).astype(np.float32),
  }

  for i in range(4):
    g = f"blk.{i}"
    for hcn in ("hc_attn", "hc_ffn"):
      w[f"{g}.{hcn}_norm.weight"] = (rng.standard_normal((I_hc,)) * 0.05 + 1.0).astype(np.float32)
      w[f"{g}.{hcn}_down.weight"] = (rng.standard_normal((hc_lr, I_hc)) * 0.03).astype(np.float32)
      w[f"{g}.{hcn}_up.weight"] = (rng.standard_normal((I_hc, hc_lr)) * 0.03).astype(np.float32)
      w[f"{g}.{hcn}_inject.weight"] = (rng.standard_normal((hc, I_hc)) * 0.03).astype(np.float32)

    if i < 3:
      w[f"{g}.attn_qkv.weight"] = (rng.standard_normal((conv_dim, D)) * 0.03).astype(np.float32)
      w[f"{g}.attn_gate.weight"] = (rng.standard_normal((v_dim, D)) * 0.03).astype(np.float32)
      w[f"{g}.ssm_beta.weight"] = (rng.standard_normal((h_v, D)) * 0.1).astype(np.float32)
      w[f"{g}.ssm_alpha.weight"] = (rng.standard_normal((h_v, D)) * 0.1).astype(np.float32)
      w[f"{g}.ssm_out.weight"] = (rng.standard_normal((D, v_dim)) * 0.03).astype(np.float32)
      w[f"{g}.ssm_conv1d.weight"] = (rng.standard_normal((conv_dim, 4)) * 0.1).astype(np.float32)
      w[f"{g}.ssm_a"] = (-np.exp(rng.uniform(-3.0, -0.5, (h_v,)))).astype(np.float32)
      w[f"{g}.ssm_dt.bias"] = rng.uniform(-0.5, 0.5, (h_v,)).astype(np.float32)
      w[f"{g}.ssm_norm.weight"] = (rng.standard_normal((128,)) * 0.05 + 1.0).astype(np.float32)
    else:
      w[f"{g}.attn_q.weight"] = (rng.standard_normal((n_heads * 2 * hd, D)) * 0.03).astype(np.float32)
      w[f"{g}.attn_k.weight"] = (rng.standard_normal((n_kv * hd, D)) * 0.03).astype(np.float32)
      w[f"{g}.attn_v.weight"] = (rng.standard_normal((n_kv * hd, D)) * 0.03).astype(np.float32)
      w[f"{g}.attn_output.weight"] = (rng.standard_normal((D, n_heads * hd)) * 0.03).astype(np.float32)
      w[f"{g}.indexer.q_proj.weight"] = (rng.standard_normal((idx_nh * idx_hd, D)) * 0.03).astype(np.float32)
      w[f"{g}.indexer.k_proj.weight"] = (rng.standard_normal((idx_hd, D)) * 0.03).astype(np.float32)
      w[f"{g}.attn_q_norm.weight"] = (rng.standard_normal((hd,)) * 0.05 + 1.0).astype(np.float32)
      w[f"{g}.attn_k_norm.weight"] = (rng.standard_normal((hd,)) * 0.05 + 1.0).astype(np.float32)
      w[f"{g}.indexer.q_norm.weight"] = (rng.standard_normal((idx_hd,)) * 0.05 + 1.0).astype(np.float32)
      w[f"{g}.indexer.k_norm.weight"] = (rng.standard_normal((idx_hd,)) * 0.05 + 1.0).astype(np.float32)

    if i == 1:
      w[f"{g}.ple_key.weight"] = (rng.standard_normal((I_hc, D)) * 0.03).astype(np.float32)
      w[f"{g}.ple_value.weight"] = (rng.standard_normal((D, D)) * 0.03).astype(np.float32)
      w[f"{g}.ple_norm_key.weight"] = (rng.standard_normal((I_hc,)) * 0.05 + 1.0).astype(np.float32)
      w[f"{g}.ple_norm_query.weight"] = (rng.standard_normal((I_hc,)) * 0.05 + 1.0).astype(np.float32)
      w[f"{g}.ple_norm_conv.weight"] = (rng.standard_normal((I_hc,)) * 0.05 + 1.0).astype(np.float32)
      w[f"{g}.ple_conv1d.weight"] = (rng.standard_normal((I_hc, 4)) * 0.1).astype(np.float32)

    w[f"{g}.ffn_gate_inp.weight"] = (rng.standard_normal((E, D)) * 0.05).astype(np.float32)
    w[f"{g}.ffn_gate_inp_shexp.weight"] = (rng.standard_normal((D,)) * 0.05).astype(np.float32)
    w[f"{g}.ffn_gate_shexp.weight"] = (rng.standard_normal((sh_inter, D)) * 0.03).astype(np.float32)
    w[f"{g}.ffn_up_shexp.weight"] = (rng.standard_normal((sh_inter, D)) * 0.03).astype(np.float32)
    w[f"{g}.ffn_down_shexp.weight"] = (rng.standard_normal((D, sh_inter)) * 0.03).astype(np.float32)
    w[f"{g}.ffn_gate_exps.weight"] = _tile_exp(moe_inter, D)
    w[f"{g}.ffn_up_exps.weight"] = _tile_exp(moe_inter, D)
    w[f"{g}.ffn_down_exps.weight"] = _tile_exp(D, moe_inter)

  toks = [f"<t{i}>" for i in range(vocab)]
  kvs: list[tuple[str, int, object]] = [
    ("general.architecture", GGUF_TYPE_STRING, "qwen4exp"),
    ("tokenizer.ggml.tokens", GGUF_TYPE_ARRAY, (GGUF_TYPE_STRING, toks)),
    ("tokenizer.ggml.eos_token_id", GGUF_TYPE_UINT32, eos_id),
    ("qwen4exp.context_length", GGUF_TYPE_UINT32, 128),
    ("qwen4exp.block_count", GGUF_TYPE_UINT32, 4),
    ("qwen4exp.embedding_length", GGUF_TYPE_UINT32, D),
    ("qwen4exp.attention.head_count", GGUF_TYPE_UINT32, n_heads),
    ("qwen4exp.attention.head_count_kv", GGUF_TYPE_UINT32, n_kv),
    ("qwen4exp.attention.key_length", GGUF_TYPE_UINT32, hd),
    ("qwen4exp.attention.value_length", GGUF_TYPE_UINT32, hd),
    ("qwen4exp.attention.layer_norm_rms_epsilon", GGUF_TYPE_FLOAT32, 1e-6),
    ("qwen4exp.attention.compress_ratios", GGUF_TYPE_ARRAY, (GGUF_TYPE_UINT32, [4, 4, 4, 4])),
    ("qwen4exp.attention.indexer.head_count", GGUF_TYPE_UINT32, idx_nh),
    ("qwen4exp.attention.indexer.key_length", GGUF_TYPE_UINT32, idx_hd),
    ("qwen4exp.attention.indexer.top_k", GGUF_TYPE_UINT32, 2),
    ("qwen4exp.attention.indexer.block_size", GGUF_TYPE_UINT32, 4),
    ("qwen4exp.rope.dimension_count", GGUF_TYPE_UINT32, rope_dim),
    ("qwen4exp.rope.freq_base", GGUF_TYPE_FLOAT32, 10_000_000.0),
    ("qwen4exp.rope.dimension_sections", GGUF_TYPE_ARRAY, (GGUF_TYPE_UINT32, [11, 11, 10, 0])),
    ("qwen4exp.hyper_connection.count", GGUF_TYPE_UINT32, hc),
    ("qwen4exp.hyper_connection.low_rank", GGUF_TYPE_UINT32, hc_lr),
    ("qwen4exp.ssm.conv_kernel", GGUF_TYPE_UINT32, 4),
    ("qwen4exp.ssm.state_size", GGUF_TYPE_UINT32, 128),
    ("qwen4exp.ssm.group_count", GGUF_TYPE_UINT32, h_k),
    ("qwen4exp.ssm.time_step_rank", GGUF_TYPE_UINT32, h_v),
    ("qwen4exp.ssm.inner_size", GGUF_TYPE_UINT32, v_dim),
    ("qwen4exp.expert_count", GGUF_TYPE_UINT32, E),
    ("qwen4exp.expert_used_count", GGUF_TYPE_UINT32, 8),
    ("qwen4exp.expert_feed_forward_length", GGUF_TYPE_UINT32, moe_inter),
    ("qwen4exp.expert_shared_feed_forward_length", GGUF_TYPE_UINT32, sh_inter),
    ("qwen4exp.attention.recurrent_layers", GGUF_TYPE_ARRAY, (GGUF_TYPE_BOOL, [True, True, True, False])),
    ("qwen4exp.ple.layers", GGUF_TYPE_ARRAY, (GGUF_TYPE_UINT32, [1])),
    ("qwen4exp.ple.layer_multipliers", GGUF_TYPE_ARRAY, (GGUF_TYPE_UINT32, mults)),
    ("qwen4exp.ple.head_vocab_sizes", GGUF_TYPE_ARRAY, (GGUF_TYPE_UINT32, ple_sizes)),
    ("qwen4exp.ple.eos_token_id", GGUF_TYPE_UINT32, eos_id),
    ("qwen4exp.ple.conv_kernel", GGUF_TYPE_UINT32, 4),
  ]
  entries = [(k, tuple(v.shape), *_blob(v)) for k, v in w.items()]
  _write_gguf_v3(gguf_path, kvs, entries)
  return {"vocab_size": vocab, "eos_token_id": eos_id}


def _make_synth_dflash2_dir(out_dir: Path, rng: np.random.Generator, vocab_size: int = 1024) -> None:
  out_dir.mkdir(parents=True, exist_ok=True)
  hidden_size, inter_size, n_layers = 2048, 6144, 2
  q_heads, kv_heads, hd = 16, 2, 128
  target_layer_ids = [0, 1, 2]
  cfg = {
    "hidden_size": hidden_size,
    "vocab_size": vocab_size,
    "draft_vocab_size": vocab_size,
    "num_hidden_layers": n_layers,
    "intermediate_size": inter_size,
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
  st: dict[str, np.ndarray] = {
    "fc.weight": (rng.standard_normal((hidden_size, len(target_layer_ids) * hidden_size)) * 0.02).astype(np.float32),
    "hidden_norm.weight": (rng.standard_normal((hidden_size,)) * 0.05 + 1.0).astype(np.float32),
    "norm.weight": (rng.standard_normal((hidden_size,)) * 0.05 + 1.0).astype(np.float32),
    "candidate_selector.hidden_projection.weight": (rng.standard_normal((256, hidden_size)) * 0.03).astype(np.float32),
    "candidate_selector.predecessor_codebook": (rng.standard_normal((vocab_size, 256)) * 0.05).astype(np.float32),
    "candidate_selector.successor_codebook": (rng.standard_normal((vocab_size, 256)) * 0.05).astype(np.float32),
  }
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


class TestMXFP8MoEQwen4(unittest.TestCase):
  def setUp(self) -> None:
    SCRATCH.mkdir(parents=True, exist_ok=True)
    self.work_dir = SCRATCH / f"mxfp8_moe_{os.getpid()}_{uuid.uuid4().hex[:8]}"
    self.work_dir.mkdir(parents=True, exist_ok=True)

  def tearDown(self) -> None:
    shutil.rmtree(self.work_dir, ignore_errors=True)
    _free_cuda()

  def test_01_decode_and_compact_0ulp_parity(self):
    rng = np.random.default_rng(202612091)
    E, O_gu, I_gu, K = 16, 512, 2048, 8
    wg_w = np.empty((E, O_gu, I_gu), dtype=np.uint8)
    wg_s = np.empty((E, O_gu, I_gu // 32), dtype=np.uint8)
    wu_w = np.empty((E, O_gu, I_gu), dtype=np.uint8)
    wu_s = np.empty((E, O_gu, I_gu // 32), dtype=np.uint8)
    wg_dq = np.empty((E, O_gu, I_gu), dtype=np.float64)
    wu_dq = np.empty((E, O_gu, I_gu), dtype=np.float64)
    wd_w = np.empty((E, I_gu, O_gu), dtype=np.uint8)
    wd_s = np.empty((E, I_gu, O_gu // 32), dtype=np.uint8)
    wd_dq = np.empty((E, I_gu, O_gu), dtype=np.float64)
    for e in range(E):
      g_f = (rng.standard_normal((O_gu, I_gu)) * 0.05).astype(np.float32)
      u_f = (rng.standard_normal((O_gu, I_gu)) * 0.05).astype(np.float32)
      d_f = (rng.standard_normal((I_gu, O_gu)) * 0.05).astype(np.float32)
      wg_w[e], wg_s[e] = quantize_mxfp8_np(g_f)
      wu_w[e], wu_s[e] = quantize_mxfp8_np(u_f)
      wd_w[e], wd_s[e] = quantize_mxfp8_np(d_f)
      wg_dq[e] = dequant_mxfp8(wg_w[e], wg_s[e]).astype(np.float64)
      wu_dq[e] = dequant_mxfp8(wu_w[e], wu_s[e]).astype(np.float64)
      wd_dq[e] = dequant_mxfp8(wd_w[e], wd_s[e]).astype(np.float64)

    wg_wt = Tensor(wg_w, device="CUDA").realize()
    wg_st = Tensor(wg_s, device="CUDA").realize()
    wu_wt = Tensor(wu_w, device="CUDA").realize()
    wu_st = Tensor(wu_s, device="CUDA").realize()
    wd_wt = Tensor(wd_w, device="CUDA").realize()
    wd_st = Tensor(wd_s, device="CUDA").realize()

    for M in (1, 2, 4, 8, 16):
      x = (rng.standard_normal((M, I_gu)) * 0.5).astype(np.float32)
      sel = np.stack([rng.choice(E, size=K, replace=False) for _ in range(M)], axis=0).astype(np.int32)
      # Force duplicate active experts on M>=2 so cnt>1 register reuse is tested.
      if M >= 2:
        sel[:, 0] = sel[0, 0]
      weights = rng.uniform(0.05, 0.3, size=(M, K)).astype(np.float32)
      sh_out = (rng.standard_normal((M, I_gu)) * 0.3).astype(np.float32)
      router_logits = (rng.standard_normal((M, E + 1)) * 0.5).astype(np.float32)

      x_t = Tensor(x, device="CUDA").realize()
      sel_t = Tensor(sel, dtype=dtypes.int32, device="CUDA").realize()
      wt_t = Tensor(weights, device="CUDA").realize()
      sho_t = Tensor(sh_out, device="CUDA").realize()
      rl_t = Tensor(router_logits, device="CUDA").realize()

      mid_dec = cuda_mxfp8_moe_gate_up_silu(wg_wt, wg_st, wu_wt, wu_st, x_t, sel_t, x_share=K).numpy()
      act_e, act_off, sorted_a = cuda_moe_group_sort_compact(sel_t, None, E=E, K=K, M=M)
      mid_cmp_t = cuda_mxfp8_moe_compact_gu_silu(
        wg_wt, wg_st, wu_wt, wu_st, x_t, act_e, act_off, sorted_a, E=E, K=K, M=M,
      )
      mid_cmp = mid_cmp_t.numpy()

      np.testing.assert_array_equal(mid_cmp, mid_dec, err_msg=f"M={M} gate_up_silu vs compact_gu_silu 0-ULP mismatch")

      ref_mid = np.empty((M * K, O_gu), dtype=np.float64)
      for m in range(M):
        for k_i in range(K):
          eid = int(sel[m, k_i])
          g_val = wg_dq[eid] @ x[m].astype(np.float64)
          u_val = wu_dq[eid] @ x[m].astype(np.float64)
          ref_mid[m * K + k_i] = _silu_f64(g_val) * u_val
      self.assertGreater(_cos_sim(mid_dec, ref_mid), 0.999999)
      self.assertLess(float(np.max(np.abs(mid_dec.astype(np.float64) - ref_mid))), 1e-4)

      if M in (1, 2, 4):
        out_t1 = cuda_mxfp8_moe_down_wsum_t1(
          wd_wt, wd_st, mid_cmp_t, sel_t, wt_t, sho_t, rl_t, sh_gate_off=E,
        ).numpy()
        d_cmp = cuda_mxfp8_moe_compact_down(
          wd_wt, wd_st, mid_cmp_t, act_e, act_off, sorted_a, E=E, K=K, M=M,
        )
        out_cmp = cuda_moe_weighted_sum_add(
          d_cmp, wt_t, sho_t, rl_t, k=K, sh_gate_stride=E + 1, sh_gate_offset=E, pos_buf=None,
        ).numpy()
        np.testing.assert_array_equal(out_t1, out_cmp, err_msg=f"M={M} down_wsum_t1 vs compact_down+wsum 0-ULP mismatch")

    # Also test general compact_down path with I > 512 (I=1024).
    E_g, O_g, I_g, M_g, K_g = 8, 256, 1024, 6, 4
    w_gen = np.empty((E_g, O_g, I_g), dtype=np.uint8)
    s_gen = np.empty((E_g, O_g, I_g // 32), dtype=np.uint8)
    w_gen_dq = np.empty((E_g, O_g, I_g), dtype=np.float64)
    for e in range(E_g):
      arr = (rng.standard_normal((O_g, I_g)) * 0.04).astype(np.float32)
      w_gen[e], s_gen[e] = quantize_mxfp8_np(arr)
      w_gen_dq[e] = dequant_mxfp8(w_gen[e], s_gen[e]).astype(np.float64)
    mid_g = (rng.standard_normal((M_g * K_g, I_g)) * 0.4).astype(np.float32)
    sel_g = rng.integers(0, E_g, size=(M_g, K_g), dtype=np.int32)
    sel_g[:, 0] = 0
    sel_gt = Tensor(sel_g, dtype=dtypes.int32, device="CUDA").realize()
    act_e, act_off, sorted_a = cuda_moe_group_sort_compact(sel_gt, None, E=E_g, K=K_g, M=M_g)
    d_gen = cuda_mxfp8_moe_compact_down(
      Tensor(w_gen, device="CUDA").realize(), Tensor(s_gen, device="CUDA").realize(),
      Tensor(mid_g, device="CUDA").realize(), act_e, act_off, sorted_a, E=E_g, K=K_g, M=M_g,
    ).numpy()
    ref_gen = np.empty_like(d_gen, dtype=np.float64)
    for m in range(M_g):
      for k_i in range(K_g):
        ref_gen[m * K_g + k_i] = w_gen_dq[int(sel_g[m, k_i])] @ mid_g[m * K_g + k_i].astype(np.float64)
    self.assertGreater(_cos_sim(d_gen, ref_gen), 0.999999)
    self.assertLess(float(np.max(np.abs(d_gen.astype(np.float64) - ref_gen))), 1e-4)

  def test_02_grouped_tc_prefill_verify_and_partial_pos_buf(self):
    rng = np.random.default_rng(202612092)
    E, O_gu, I_gu, K = 16, 512, 2048, 8
    wg_w = np.empty((E, O_gu, I_gu), dtype=np.uint8)
    wg_s = np.empty((E, O_gu, I_gu // 32), dtype=np.uint8)
    wu_w = np.empty((E, O_gu, I_gu), dtype=np.uint8)
    wu_s = np.empty((E, O_gu, I_gu // 32), dtype=np.uint8)
    wd_w = np.empty((E, I_gu, O_gu), dtype=np.uint8)
    wd_s = np.empty((E, I_gu, O_gu // 32), dtype=np.uint8)
    wg_dq = np.empty((E, O_gu, I_gu), dtype=np.float64)
    wu_dq = np.empty((E, O_gu, I_gu), dtype=np.float64)
    wd_dq = np.empty((E, I_gu, O_gu), dtype=np.float64)
    for e in range(E):
      g_f = (rng.standard_normal((O_gu, I_gu)) * 0.05).astype(np.float32)
      u_f = (rng.standard_normal((O_gu, I_gu)) * 0.05).astype(np.float32)
      d_f = (rng.standard_normal((I_gu, O_gu)) * 0.05).astype(np.float32)
      wg_w[e], wg_s[e] = quantize_mxfp8_np(g_f)
      wu_w[e], wu_s[e] = quantize_mxfp8_np(u_f)
      wd_w[e], wd_s[e] = quantize_mxfp8_np(d_f)
      wg_dq[e] = dequant_mxfp8(wg_w[e], wg_s[e]).astype(np.float64)
      wu_dq[e] = dequant_mxfp8(wu_w[e], wu_s[e]).astype(np.float64)
      wd_dq[e] = dequant_mxfp8(wd_w[e], wd_s[e]).astype(np.float64)

    wg_wt = Tensor(wg_w, device="CUDA").realize()
    wg_st = Tensor(wg_s, device="CUDA").realize()
    wu_wt = Tensor(wu_w, device="CUDA").realize()
    wu_st = Tensor(wu_s, device="CUDA").realize()
    wd_wt = Tensor(wd_w, device="CUDA").realize()
    wd_st = Tensor(wd_s, device="CUDA").realize()

    configs = [
      (16, 32, None),
      (32, 32, None),
      (48, 64, None),
      (140, 64, None),
      (64, 64, 19),
      (64, 64, 37),
    ]
    for M, tile_m, n_eff in configs:
      n_valid = n_eff if n_eff is not None else M
      x = (rng.standard_normal((M, I_gu)) * 0.5).astype(np.float32)
      sel = np.stack([rng.choice(E, size=K, replace=False) for _ in range(M)], axis=0).astype(np.int32)
      # Concentrate many tokens onto expert 0 so hot experts span multiple tiles.
      sel[: max(1, M // 2), 0] = 0
      weights = rng.uniform(0.05, 0.3, size=(M, K)).astype(np.float32)
      sh_out = (rng.standard_normal((M, I_gu)) * 0.3).astype(np.float32)
      router_logits = (rng.standard_normal((M, E + 1)) * 0.5).astype(np.float32)

      x_t = Tensor(x, device="CUDA").realize()
      sel_t = Tensor(sel, dtype=dtypes.int32, device="CUDA").realize()
      wt_t = Tensor(weights, device="CUDA").realize()
      sho_t = Tensor(sh_out, device="CUDA").realize()
      rl_t = Tensor(router_logits, device="CUDA").realize()
      pb_t = Tensor(np.array([0, n_valid, 0, 0], dtype=np.int32), dtype=dtypes.int32, device="CUDA").realize() if n_eff is not None else None

      sp, tmeta, tcnt = cuda_moe_group_sort_tiles(sel_t, pb_t, E=E, K=K, M=M, tile_m=tile_m)
      xq_t, xsc_t = cuda_quant_mxfp8(x_t, pos_buf=pb_t, rows_per_tok=1)
      mid_rank_t = cuda_mxfp8_moe_grouped_tc_gu(
        wg_wt, wg_st, wu_wt, wu_st, xq_t, xsc_t, sp, tmeta, tcnt, E=E, K=K, M=M, tile_m=tile_m,
      )
      mq_t, msc_t = cuda_quant_mxfp8(mid_rank_t, pos_buf=pb_t, rows_per_tok=K)
      d_t = cuda_mxfp8_moe_grouped_tc_down(
        wd_wt, wd_st, mq_t, msc_t, sp, tmeta, tcnt, E=E, K=K, M=M, tile_m=tile_m,
      )
      out_t = cuda_moe_weighted_sum_add(
        d_t, wt_t, sho_t, rl_t, k=K, sh_gate_stride=E + 1, sh_gate_offset=E, pos_buf=pb_t,
      )
      Tensor.realize(sp, xq_t, xsc_t, mid_rank_t, mq_t, msc_t, d_t, out_t)

      sp_np = sp.numpy()
      xq_np = xq_t.numpy()[:n_valid]
      xsc_np = xsc_t.numpy()[:n_valid]
      mq_np = mq_t.numpy()[: n_valid * K]
      msc_np = msc_t.numpy()[: n_valid * K]
      mid_rank_np = mid_rank_t.numpy()[: n_valid * K]
      d_np = d_t.numpy()[: n_valid * K]
      out_np = out_t.numpy()[:n_valid]

      x_act_dq = dequant_mxfp8(xq_np, xsc_np).astype(np.float64)
      m_act_dq = dequant_mxfp8(mq_np, msc_np).astype(np.float64)

      # Exact FP64 dequantized-activation parity on both sorted mid_rank and scattered d.
      ref_mid_sorted = np.empty_like(mid_rank_np, dtype=np.float64)
      ref_d = np.empty_like(d_np, dtype=np.float64)
      for rank in range(n_valid * K):
        pair = int(sp_np[rank])
        tok = pair // K
        k_i = pair % K
        eid = int(sel[tok, k_i])
        g_val = wg_dq[eid] @ x_act_dq[tok]
        u_val = wu_dq[eid] @ x_act_dq[tok]
        ref_mid_sorted[rank] = _silu_f64(g_val) * u_val
        ref_d[pair] = wd_dq[eid] @ m_act_dq[rank]

      sg = 1.0 / (1.0 + np.exp(-router_logits[:n_valid, E].astype(np.float64)))
      ref_out_q = (
        (weights[:n_valid, :, None].astype(np.float64) * ref_d.reshape(n_valid, K, I_gu)).sum(axis=1)
        + sh_out[:n_valid].astype(np.float64) * sg[:, None]
      )
      self.assertGreater(_cos_sim(mid_rank_np, ref_mid_sorted), 0.99999, f"M={M} tile={tile_m} n_eff={n_eff} mid_rank cos too low")
      self.assertGreater(_cos_sim(d_np, ref_d), 0.99999, f"M={M} tile={tile_m} n_eff={n_eff} d cos too low")
      self.assertGreater(_cos_sim(out_np, ref_out_q), 0.99999, f"M={M} tile={tile_m} n_eff={n_eff} out vs FP64 quantized ref too low")

      # Full SIMT reference parity across two W8A8 activation quantization stages (E4M3 + UE8M0).
      act_e, act_off, sorted_a = cuda_moe_group_sort_compact(sel_t[:n_valid], None, E=E, K=K, M=n_valid)
      simt_mid = cuda_mxfp8_moe_compact_gu_silu(
        wg_wt, wg_st, wu_wt, wu_st, x_t[:n_valid], act_e, act_off, sorted_a, E=E, K=K, M=n_valid,
      )
      simt_d = cuda_mxfp8_moe_compact_down(
        wd_wt, wd_st, simt_mid, act_e, act_off, sorted_a, E=E, K=K, M=n_valid,
      )
      simt_out = cuda_moe_weighted_sum_add(
        simt_d, wt_t[:n_valid], sho_t[:n_valid], rl_t[:n_valid], k=K, sh_gate_stride=E + 1, sh_gate_offset=E, pos_buf=None,
      ).numpy()
      self.assertGreater(_cos_sim(out_np, simt_out), 0.9985, f"M={M} tile={tile_m} n_eff={n_eff} full out vs SIMT cos too low")

  def test_02b_grouped_tc_fused_q_and_striped_0ulp_parity(self):
    rng = np.random.default_rng(202612095)
    E, K, D, I = 16, 4, 512, 128
    wg = (rng.standard_normal((E, I, D)) * 0.1).astype(np.float32)
    wu = (rng.standard_normal((E, I, D)) * 0.1).astype(np.float32)
    wd = (rng.standard_normal((E, D, I)) * 0.1).astype(np.float32)

    def _pack_w(w: np.ndarray):
      qs, scs = [], []
      for eid in range(E):
        q, sc = quantize_mxfp8_np(w[eid])
        qs.append(q)
        scs.append(sc)
      return (
        Tensor(np.stack(qs, axis=0), dtype=dtypes.uint8, device="CUDA").realize(),
        Tensor(np.stack(scs, axis=0), dtype=dtypes.uint8, device="CUDA").realize(),
      )

    wg_wt, wg_st = _pack_w(wg)
    wu_wt, wu_st = _pack_w(wu)
    wd_wt, wd_st = _pack_w(wd)

    for M, n_eff in ((128, None), (256, 137)):
      n_valid = M if n_eff is None else n_eff
      x = (rng.standard_normal((M, D)) * 0.4).astype(np.float32)
      sel = np.stack([rng.choice(E, size=K, replace=False) for _ in range(M)], axis=0).astype(np.int32)
      sel[: max(1, M // 2), 0] = 0
      wt = rng.uniform(0.05, 0.3, size=(M, K)).astype(np.float32)
      sh_out = (rng.standard_normal((M, D)) * 0.25).astype(np.float32)
      rl = (rng.standard_normal((M, E + 1)) * 0.5).astype(np.float32)

      x_t = Tensor(x, device="CUDA").realize()
      sel_t = Tensor(sel, dtype=dtypes.int32, device="CUDA").realize()
      wt_t = Tensor(wt, device="CUDA").realize()
      sho_t = Tensor(sh_out, device="CUDA").realize()
      rl_t = Tensor(rl, device="CUDA").realize()
      pb_t = Tensor(np.array([0, n_valid, 0, 0], dtype=np.int32), dtype=dtypes.int32, device="CUDA").realize() if n_eff is not None else None

      sp, tmeta, tcnt = cuda_moe_group_sort_tiles(sel_t, pb_t, E=E, K=K, M=M, tile_m=64)
      xq_t, xsc_t = cuda_quant_mxfp8(x_t, pos_buf=pb_t, rows_per_tok=1)
      # Unfused reference path
      mid_ref = cuda_mxfp8_moe_grouped_tc_gu(wg_wt, wg_st, wu_wt, wu_st, xq_t, xsc_t, sp, tmeta, tcnt, E=E, K=K, M=M, tile_m=64)
      mq_ref, msc_ref = cuda_quant_mxfp8(mid_ref, pos_buf=pb_t, rows_per_tok=K)
      d_ref = cuda_mxfp8_moe_grouped_tc_down(wd_wt, wd_st, mq_ref, msc_ref, sp, tmeta, tcnt, E=E, K=K, M=M, tile_m=64)
      out_ref = cuda_moe_weighted_sum_add(d_ref, wt_t, sho_t, rl_t, k=K, sh_gate_stride=E + 1, sh_gate_offset=E, pos_buf=pb_t)
      # Fused gu+quant + striped down+wsum paths (S=4 and S=8)
      mq_new, msc_new = cuda_mxfp8_moe_grouped_tc_gu_q(wg_wt, wg_st, wu_wt, wu_st, xq_t, xsc_t, sp, tmeta, tcnt, E=E, K=K, M=M, tile_m=64)
      outs_new = [
        (st_s, cuda_mxfp8_moe_grouped_tc_down_wsum_striped(
          wd_wt, wd_st, mq_new, msc_new, sp, tmeta, tcnt, wt_t, sho_t, rl_t,
          E=E, K=K, M=M, sh_gate_stride=E + 1, sh_gate_offset=E, pos_buf=pb_t, tile_m=64, stripes=st_s,
        ))
        for st_s in (4, 8)
      ]
      Tensor.realize(mq_ref, msc_ref, out_ref, mq_new, msc_new, *(o for _, o in outs_new))
      np.testing.assert_array_equal(mq_new.numpy()[: n_valid * K], mq_ref.numpy()[: n_valid * K])
      np.testing.assert_array_equal(msc_new.numpy()[: n_valid * K], msc_ref.numpy()[: n_valid * K])
      out_ref_np = out_ref.numpy()[:n_valid]
      for st_s, out_new in outs_new:
        out_new_np = out_new.numpy()[:n_valid]
        out_diff = float(np.max(np.abs(out_new_np - out_ref_np)))
        self.assertEqual(out_diff, 0.0, f"M={M} n_eff={n_eff} stripes={st_s} fused+striped out_diff={out_diff} != 0.0")
        np.testing.assert_array_equal(out_new_np, out_ref_np)

    # Also test Qwen4 dimensions (D=2048, I=512, K=8) with tile_m=128 vs tile_m=64 vs unfused ref (0-ULP).
    Eq, Kq, Dq, Iq = 16, 8, 2048, 512
    wgq = (rng.standard_normal((Eq, Iq, Dq)) * 0.06).astype(np.float32)
    wuq = (rng.standard_normal((Eq, Iq, Dq)) * 0.06).astype(np.float32)
    wdq = (rng.standard_normal((Eq, Dq, Iq)) * 0.06).astype(np.float32)
    wgq_wt, wgq_st = _pack_w(wgq)
    wuq_wt, wuq_st = _pack_w(wuq)
    wdq_wt, wdq_st = _pack_w(wdq)
    Mq = 160
    xq_f = (rng.standard_normal((Mq, Dq)) * 0.35).astype(np.float32)
    selq = np.stack([rng.choice(range(2, Eq), size=Kq, replace=False) for _ in range(Mq)], axis=0).astype(np.int32)
    selq[:135, 0] = 0  # >128 tokens on expert 0
    selq[:70, 1] = 1   # >64 tokens on expert 1
    wtq = rng.uniform(0.05, 0.3, size=(Mq, Kq)).astype(np.float32)
    shq = (rng.standard_normal((Mq, Dq)) * 0.25).astype(np.float32)
    rlq = (rng.standard_normal((Mq, Eq + 1)) * 0.5).astype(np.float32)

    xq_t = Tensor(xq_f, device="CUDA").realize()
    selq_t = Tensor(selq, dtype=dtypes.int32, device="CUDA").realize()
    wtq_t = Tensor(wtq, device="CUDA").realize()
    shq_t = Tensor(shq, device="CUDA").realize()
    rlq_t = Tensor(rlq, device="CUDA").realize()

    for n_eff in (None, 137):
      n_valid = Mq if n_eff is None else n_eff
      pb_t = Tensor(np.array([0, n_valid, 0, 0], dtype=np.int32), dtype=dtypes.int32, device="CUDA").realize() if n_eff is not None else None
      sp64, tm64, tc64 = cuda_moe_group_sort_tiles(selq_t, pb_t, E=Eq, K=Kq, M=Mq, tile_m=64)
      sp128, tm128, tc128 = cuda_moe_group_sort_tiles(selq_t, pb_t, E=Eq, K=Kq, M=Mq, tile_m=128)
      xq_q, xsc_q = cuda_quant_mxfp8(xq_t, pos_buf=pb_t, rows_per_tok=1)

      mid_ref = cuda_mxfp8_moe_grouped_tc_gu(wgq_wt, wgq_st, wuq_wt, wuq_st, xq_q, xsc_q, sp64, tm64, tc64, E=Eq, K=Kq, M=Mq, tile_m=64)
      mq_ref, msc_ref = cuda_quant_mxfp8(mid_ref, pos_buf=pb_t, rows_per_tok=Kq)
      d_ref = cuda_mxfp8_moe_grouped_tc_down(wdq_wt, wdq_st, mq_ref, msc_ref, sp64, tm64, tc64, E=Eq, K=Kq, M=Mq, tile_m=64)
      out_ref = cuda_moe_weighted_sum_add(d_ref, wtq_t, shq_t, rlq_t, k=Kq, sh_gate_stride=Eq + 1, sh_gate_offset=Eq, pos_buf=pb_t)

      mq64, msc64 = cuda_mxfp8_moe_grouped_tc_gu_q(wgq_wt, wgq_st, wuq_wt, wuq_st, xq_q, xsc_q, sp64, tm64, tc64, E=Eq, K=Kq, M=Mq, tile_m=64)
      mq128, msc128 = cuda_mxfp8_moe_grouped_tc_gu_q(wgq_wt, wgq_st, wuq_wt, wuq_st, xq_q, xsc_q, sp128, tm128, tc128, E=Eq, K=Kq, M=Mq, tile_m=128)
      out_t64_st4 = cuda_mxfp8_moe_grouped_tc_down_wsum_striped(
        wdq_wt, wdq_st, mq64, msc64, sp64, tm64, tc64, wtq_t, shq_t, rlq_t,
        E=Eq, K=Kq, M=Mq, sh_gate_stride=Eq + 1, sh_gate_offset=Eq, pos_buf=pb_t, tile_m=64, stripes=4,
      )
      out_t128_st4 = cuda_mxfp8_moe_grouped_tc_down_wsum_striped(
        wdq_wt, wdq_st, mq128, msc128, sp128, tm128, tc128, wtq_t, shq_t, rlq_t,
        E=Eq, K=Kq, M=Mq, sh_gate_stride=Eq + 1, sh_gate_offset=Eq, pos_buf=pb_t, tile_m=128, stripes=4,
      )
      out_t128_st8 = cuda_mxfp8_moe_grouped_tc_down_wsum_striped(
        wdq_wt, wdq_st, mq128, msc128, sp128, tm128, tc128, wtq_t, shq_t, rlq_t,
        E=Eq, K=Kq, M=Mq, sh_gate_stride=Eq + 1, sh_gate_offset=Eq, pos_buf=pb_t, tile_m=128, stripes=8,
      )
      Tensor.realize(
        sp64, sp128, mq_ref, msc_ref, mq64, msc64, mq128, msc128,
        out_ref, out_t64_st4, out_t128_st4, out_t128_st8,
      )
      n_pairs = n_valid * Kq
      ord64 = np.argsort(sp64.numpy()[:n_pairs])
      ord128 = np.argsort(sp128.numpy()[:n_pairs])
      np.testing.assert_array_equal(mq64.numpy()[ord64], mq_ref.numpy()[ord64])
      np.testing.assert_array_equal(msc64.numpy()[ord64], msc_ref.numpy()[ord64])
      np.testing.assert_array_equal(mq128.numpy()[ord128], mq_ref.numpy()[ord64])
      np.testing.assert_array_equal(msc128.numpy()[ord128], msc_ref.numpy()[ord64])
      ref_q_np = out_ref.numpy()[:n_valid]
      for tag, cand in (("t64_st4", out_t64_st4), ("t128_st4", out_t128_st4), ("t128_st8", out_t128_st8)):
        cand_np = cand.numpy()[:n_valid]
        self.assertEqual(float(np.max(np.abs(cand_np - ref_q_np))), 0.0, f"Qwen4 shape n_eff={n_eff} {tag} non-zero diff")
        np.testing.assert_array_equal(cand_np, ref_q_np)

  def test_02c_prefill_tile128_d256_unstriped_dispatch_parity(self):
    # Regression test: M>=512, I%128==0, D=256 (D%1024!=0 and (D//4)%128!=0)
    # picks tile_m=128 and must skip stripes=4 (fallback to unstriped V2 down).
    rng = np.random.default_rng(202612102)
    E, K, D, I, M, n_valid = 16, 4, 256, 128, 512, 317

    def _pack_w(w: np.ndarray) -> MXFP8ExpertStack:
      qs, scs = [], []
      for eid in range(E):
        q, sc = quantize_mxfp8_np(w[eid])
        qs.append(q)
        scs.append(sc)
      return MXFP8ExpertStack(
        w=Tensor(np.stack(qs, axis=0), dtype=dtypes.uint8, device="CUDA").realize(),
        s=Tensor(np.stack(scs, axis=0), dtype=dtypes.uint8, device="CUDA").realize(),
      )

    w = MoEWeights(
      gate_exps=_pack_w((rng.standard_normal((E, I, D)) * 0.08).astype(np.float32)),
      up_exps=_pack_w((rng.standard_normal((E, I, D)) * 0.08).astype(np.float32)),
      down_exps=_pack_w((rng.standard_normal((E, D, I)) * 0.08).astype(np.float32)),
    )
    stub = SimpleNamespace(
      device="CUDA",
      cfg=SimpleNamespace(
        num_experts=E,
        num_experts_per_tok=K,
        norm_topk_prob=True,
        moe_intermediate_size=I,
      ),
      _pf_moe_d_stripe_bufs={},
    )
    x_t = Tensor((rng.standard_normal((1, M, D)) * 0.35).astype(np.float32), device="CUDA").realize()
    sho_t = Tensor((rng.standard_normal((M, D)) * 0.2).astype(np.float32), device="CUDA").realize()
    rl_t = Tensor((rng.standard_normal((M, E + 1)) * 0.5).astype(np.float32), device="CUDA").realize()
    pb_t = Tensor(np.array([0, n_valid, 0, 0], dtype=np.int32), dtype=dtypes.int32, device="CUDA").realize()

    out_disp = Qwen4TinygradModel._moe_forward_mxfp8(stub, x_t, w, sho_t, rl_t, pb_t, is_prefill_graph=True)

    sel_ref, wt_ref = cuda_router_topk(rl_t, k=K, norm_topk=True, num_experts=E, pos_buf=pb_t)
    sp_ref, tm_ref, tc_ref = cuda_moe_group_sort_tiles(sel_ref, pb_t, E=E, K=K, M=M, tile_m=128)
    xq_ref, xsc_ref = cuda_quant_mxfp8(x_t.reshape(M, D), pos_buf=pb_t, rows_per_tok=1)
    mq_ref, msc_ref = cuda_mxfp8_moe_grouped_tc_gu_q(
      w.gate_exps.w, w.gate_exps.s, w.up_exps.w, w.up_exps.s,
      xq_ref, xsc_ref, sp_ref, tm_ref, tc_ref, E=E, K=K, M=M, tile_m=128,
    )
    d_ref = cuda_mxfp8_moe_grouped_tc_down(
      w.down_exps.w, w.down_exps.s, mq_ref, msc_ref, sp_ref, tm_ref, tc_ref, E=E, K=K, M=M, tile_m=128,
    )
    out_ref = cuda_moe_weighted_sum_add(
      d_ref, wt_ref, sho_t, rl_t, k=K, sh_gate_stride=E + 1, sh_gate_offset=E, pos_buf=pb_t,
    )
    Tensor.realize(out_disp, out_ref)
    self.assertEqual(stub._pf_moe_d_stripe_bufs, {})
    np.testing.assert_array_equal(out_disp.numpy()[0, :n_valid], out_ref.numpy()[:n_valid])

  def test_03_ptxas_sm121a_zero_spill_audit(self):
    srcs = get_kernel_sources()
    expected = [
      "mxfp8_moe_gu_silu_512x2048",
      "mxfp8_moe_dn_ws_t1_2048x512",
      "mxfp8_moe_cmp_gu_512x2048",
      "mxfp8_moe_cmp_dn_r4_2048x512",
      "mxfp8_moe_grp_tc_gu_t32_512x2048",
      "mxfp8_moe_grp_tc_gu_t64_512x2048",
      "mxfp8_moe_grp_tc_gu_q_512x2048",
      "mxfp8_moe_grp_tc_gu_q_t128_512x2048",
      "mxfp8_moe_grp_tc_dn_t32_2048x512",
      "mxfp8_moe_grp_tc_dn_t64_2048x512",
      "mxfp8_moe_grp_tc_dn_t128_2048x512",
      "mxfp8_moe_grp_tc_dn_st_2048x512",
      "mxfp8_moe_grp_tc_dn_st_t128_2048x512",
    ]
    nvcc = "/usr/local/cuda/bin/nvcc"
    for kname in expected:
      self.assertIn(kname, srcs)
      cu = self.work_dir / f"{kname}.cu"
      cubin = self.work_dir / f"{kname}.cubin"
      cu.write_text(srcs[kname], encoding="utf-8")
      res = subprocess.run(
        [nvcc, "-arch=sm_121a", "--ptxas-options=-v", "-O3", "--use_fast_math", "-cubin", str(cu), "-o", str(cubin)],
        capture_output=True, text=True, check=False,
      )
      info = res.stderr + res.stdout
      self.assertEqual(res.returncode, 0, f"{kname} nvcc failed:\n{info}")
      m_spill = re.search(r"(\d+) bytes stack frame, (\d+) bytes spill stores, (\d+) bytes spill loads", info)
      self.assertIsNotNone(m_spill, f"{kname} missing ptxas spill info:\n{info}")
      assert m_spill is not None
      self.assertEqual(tuple(int(g) for g in m_spill.groups()), (0, 0, 0), f"{kname} spilled:\n{info}")

  def test_04_packed_4l_mxfp8_reload_dflash2_and_checkpoint_parity(self):
    rng = np.random.default_rng(202612094)

    # 1. HF safetensors _pack_routed_gate_up & _pack_routed_down with expert_fmt='mxfp8'.
    hf_st_path = self.work_dir / "hf_experts.safetensors"
    hf_arrs = {
      "model.language_model.layers.0.mlp.experts.gate_up_proj": (rng.standard_normal((4, 128, 128)) * 0.05).astype(np.float32),
      "model.language_model.layers.0.mlp.experts.down_proj": (rng.standard_normal((4, 128, 64)) * 0.05).astype(np.float32),
    }
    _write_safetensors_bf16(hf_st_path, hf_arrs)
    hf_reader = SafetensorsReader(hf_st_path)
    out_t: dict[str, tuple[str, list[int], bytes]] = {}
    cos_hf: list[float] = []
    _pack_routed_gate_up(hf_reader, "model.language_model.layers.0.mlp.experts.gate_up_proj", out_t, cos_hf, expert_fmt="mxfp8")
    _pack_routed_down(hf_reader, "model.language_model.layers.0.mlp.experts.down_proj", out_t, cos_hf, expert_fmt="mxfp8")
    stem = "model.language_model.layers.0.mlp.experts"
    for proj in ("gate_proj", "up_proj", "down_proj"):
      self.assertIn(f"{stem}.{proj}.weight", out_t)
      self.assertIn(f"{stem}.{proj}.weight_scale", out_t)
      self.assertNotIn(f"{stem}.{proj}.weight_scale_2", out_t)
    self.assertGreaterEqual(min(cos_hf), 0.9995)

    # 2. Pack 4L synthetic GGUF (Qwen4 dims) with expert_fmt='mxfp8' -> reload -> DFlash2 & PrefixCheckpoint parity.
    gguf_path = self.work_dir / "synth_4l.gguf"
    packed_dir = self.work_dir / "packed_4l_mxfp8"
    df_dir = self.work_dir / "dflash2_2l"
    cfg_vals = _make_synth_4l_gguf(gguf_path, rng)
    _pack_kw: dict[str, object] = {"ple_fmt": "mxfp8", "expert_fmt": "mxfp8"}
    if "require_tokenizer" in inspect.signature(pack_from_gguf).parameters:
      _pack_kw["require_tokenizer"] = False
    report = pack_from_gguf(gguf_path, packed_dir, **_pack_kw)
    gguf_path.unlink(missing_ok=True)
    self.assertEqual(report["expert_fmt"], "mxfp8")
    self.assertGreaterEqual(float(report["quant_cos"]["mxfp8_experts"]["min"]), 0.9995)  # type: ignore[index]
    disk_report = json.loads((packed_dir / "pack_report.json").read_text(encoding="utf-8"))
    self.assertEqual(disk_report["expert_fmt"], "mxfp8")
    _make_synth_dflash2_dir(df_dir, rng, vocab_size=cfg_vals["vocab_size"])

    prompt1 = [11, 27, 45, 88, 123, 210, 305, 412, 501, 619, 77, 89, 102, 240, 311, 419, 520, 630, 740, 811, 90, 145, 222, 333]
    prompts_4 = [
      prompt1,
      [77, 99, 145, 256, 333, 444, 555, 666, 777, 888, 12, 34, 56, 78, 90, 101, 202, 303],
      [15, 31, 63, 127, 255, 511, 102, 204, 408, 19, 38, 76, 152, 304, 608, 111, 222, 333],
      [9, 18, 27, 36, 45, 54, 63, 72, 81, 90, 99, 108, 117, 126, 135, 144, 153, 162],
    ]

    m_b1 = load_qwen4_packed(
      packed_dir, max_context=128, ple_cache_mb=32, use_cuda_graph=True,
      prefill_chunk_size=16, batch_size=1, verbose=False,
    )
    try:
      self.assertEqual(m_b1.expert_fmt, "mxfp8")
      res_b1 = m_b1.generate_greedy(prompt1, max_new_tokens=16, stop_ids={cfg_vals["eos_token_id"]})
      b1_refs_4 = [m_b1.generate_greedy(pr, max_new_tokens=16, stop_ids=set())["tokens"] for pr in prompts_4]
      lg_pf_b1 = m_b1.prefill_slot(0, prompt1, reset_slot=True).numpy()[0].copy()
      tok0 = int(np.argmax(lg_pf_b1))
      _, lg_step1_b1 = m_b1.decode_slot_step(0, tok0, return_logits=True)
      assert lg_step1_b1 is not None
      lg_step1_b1_np = lg_step1_b1.reshape(-1).copy()

      # Capture exactPrefixCheckpoint of prefix (first 16 tokens) + suffix (remaining 8 tokens) baseline.
      prefix16 = prompt1[:16]
      suffix8 = prompt1[16:]
      cache = PrefixCheckpointCache(max_checkpoints=4, max_bytes=256 * 1024 * 1024)
      m_b1.reset(batch_size=1)
      m_b1.prefill_slot(0, prefix16, reset_slot=True, sync_mtp=False)
      ckpt = m_b1.capture_slot_checkpoint(0)
      self.assertIsNotNone(ckpt)
      assert ckpt is not None
      cache.put(ckpt)
      hit = cache.match(prompt1, min_prefix=8)
      self.assertIsNotNone(hit)
      assert hit is not None
      m_b1.restore_slot_checkpoint(0, hit, next_token=suffix8[0], sync_mtp=False)
      off = 0
      logits_rest = None
      while logits_rest is None:
        off, logits_rest = m_b1.prefill_slot_one_chunk(0, suffix8, off, reset_slot=False, sync_mtp=False)
      rest_lg = logits_rest.numpy()[0].copy()
      self.assertGreaterEqual(_cos_sim(rest_lg, lg_pf_b1), 0.999999)
      self.assertLessEqual(float(np.max(np.abs(rest_lg - lg_pf_b1))), 5e-4)
      self.assertEqual(int(np.argmax(rest_lg)), tok0)
      nxt_ckpt, lg_ckpt = m_b1.decode_slot_step(0, tok0, return_logits=True)
      assert lg_ckpt is not None
      self.assertEqual(nxt_ckpt, res_b1["tokens"][1])
      self.assertGreaterEqual(_cos_sim(lg_ckpt.reshape(-1), lg_step1_b1_np), 0.999999)
    finally:
      m_b1.close()
      del m_b1
      _free_cuda()

    m_df = load_qwen4_packed(
      packed_dir, max_context=128, ple_cache_mb=32, use_cuda_graph=True,
      prefill_chunk_size=16, dflash2_dir=df_dir, dflash2_weight_fmt="mxfp8",
      draft_lm_head_mode="nvfp4", verify_moe_grouped=True, batch_size=4, verbose=False,
    )
    try:
      self.assertEqual(m_df.expert_fmt, "mxfp8")
      res_df8 = m_df.generate_dflash2(prompt1, max_new_tokens=16, stop_ids={cfg_vals["eos_token_id"]}, adaptive_tv=False)
      self.assertEqual(res_df8["tokens"], res_b1["tokens"], "MXFP8 DFlash2 T_v=8 must match B=1")
      res_adapt = m_df.generate_dflash2(prompt1, max_new_tokens=16, stop_ids={cfg_vals["eos_token_id"]}, adaptive_tv=True)
      self.assertEqual(res_adapt["tokens"], res_b1["tokens"], "MXFP8 adaptive DFlash2 must match B=1")

      # 0-ULP verify step 0 j=0 logit parity for T_v=8 and T_v=4 vs B=1.
      for tv_chk in (8, 4):
        assert m_df.dflash2 is not None
        m_df.reset(batch_size=1)
        m_df.prefill_slot(0, prompt1, reset_slot=True, sync_dflash2=True)
        anc_chk = int(m_df.seq_positions[0])
        walks_chk = m_df.dflash2.draft_blocks([0], [tok0], [anc_chk], [0.0], [0])
        cand_chk = np.ascontiguousarray(walks_chk[:, :tv_chk], dtype=np.int32)
        vr_chk, vp_chk, vo_chk = m_df._ensure_dflash2_verify_runner(1, t_v=tv_chk)
        vr_chk.step(
          vp_chk, vo_chk, [0], cand_chk, [anc_chk], [0],
          lambda hc: m_df._lookup_ple_raw([[int(t) for t in hc[0]]], slot_ids=[0]),
        )
        lg_df_j0 = vr_chk.read_vlogits()[0, 0].copy()
        np.testing.assert_array_equal(lg_df_j0, lg_step1_b1_np, err_msg=f"4L MXFP8 DFlash2 T_v={tv_chk} j=0 0-ULP mismatch")

      # B=4 batched DFlash2 at cur_tv=4 and cur_tv=8.
      for cur_tv in (4, 8):
        m_df.reset(batch_size=4)
        em_b4: dict[int, list[int]] = {}
        cur_b4: list[int] = []
        for s_i, pr in enumerate(prompts_4):
          lg_s = m_df.prefill_slot(s_i, pr, reset_slot=True, sync_dflash2=True).numpy()[0]
          first_tok = int(np.argmax(lg_s))
          em_b4[s_i] = [first_tok]
          cur_b4.append(first_tok)
        for _ in range(3):
          em_map, _, _ = m_df.dflash2_decode_batch_step([0, 1, 2, 3], cur_b4, cur_tv=cur_tv, sync_commit=True)
          for idx_s, s_i in enumerate((0, 1, 2, 3)):
            em_b4[s_i].extend(em_map[s_i])
            cur_b4[idx_s] = em_map[s_i][-1]
        for s_i in range(4):
          self.assertEqual(em_b4[s_i], b1_refs_4[s_i][: len(em_b4[s_i])], f"B=4 T_v={cur_tv} slot {s_i} mismatch")
    finally:
      m_df.close()
      del m_df
      _free_cuda()

  def test_06_mixed_per_layer_moe_pack_remix_and_graph_parity(self):
    self.assertEqual(parse_layer_spec("0-13", 40), set(range(14)))
    self.assertEqual(parse_layer_spec("0, 1, 38-39", 40), {0, 1, 38, 39})
    for bad in ("", "3-1", "40", "0,foo"):
      with self.assertRaises(ValueError):
        parse_layer_spec(bad, 40)
    with self.assertRaises(ValueError):
      _resolve_mxfp8_layer_set("mixed", "0-3", 4)
    with self.assertRaises(ValueError):
      _resolve_mxfp8_layer_set("nvfp4", "0-1", 4)

    rng = np.random.default_rng(202612106)
    gguf_path = self.work_dir / "synth_4l_mix.gguf"
    dir_direct = self.work_dir / "packed_4l_mixed_direct"
    dir_mx = self.work_dir / "packed_4l_mx_src"
    dir_nv = self.work_dir / "packed_4l_nv_src"
    dir_remix = self.work_dir / "packed_4l_mixed_remix"
    df_dir = self.work_dir / "dflash2_2l_mix"
    cfg_vals = _make_synth_4l_gguf(gguf_path, rng)
    _make_synth_dflash2_dir(df_dir, rng, vocab_size=cfg_vals["vocab_size"])

    rep_direct = pack_from_gguf(
      gguf_path, dir_direct, ple_fmt="mxfp8", expert_fmt="mixed", mxfp8_layers="0-1", require_tokenizer=False,
    )
    self.assertEqual(rep_direct["expert_fmt"], "mixed(2mxfp8/2nvfp4)")
    self.assertEqual(rep_direct["mxfp8_layers"], [0, 1])
    self.assertEqual(rep_direct["nvfp4_layers"], [2, 3])
    self.assertIn("mxfp8_experts", rep_direct["quant_cos"])
    self.assertIn("nvfp4_experts", rep_direct["quant_cos"])
    disk_rep = json.loads((dir_direct / "pack_report.json").read_text(encoding="utf-8"))
    self.assertEqual(disk_rep["expert_fmt"], "mixed(2mxfp8/2nvfp4)")

    pack_from_gguf(gguf_path, dir_mx, ple_fmt="mxfp8", expert_fmt="mxfp8", require_tokenizer=False)
    pack_from_gguf(gguf_path, dir_nv, ple_fmt="mxfp8", expert_fmt="nvfp4", require_tokenizer=False)
    gguf_path.unlink(missing_ok=True)

    rep_remix = pack_mixed_from_packed(dir_mx, dir_nv, dir_remix, mxfp8_layers="0-1", skip_ple=False)
    self.assertEqual(rep_remix["expert_fmt"], "mixed(2mxfp8/2nvfp4)")
    self.assertEqual(rep_remix["mxfp8_layers"], [0, 1])
    self.assertEqual(rep_remix["nvfp4_layers"], [2, 3])
    self.assertEqual([p for p in dir_remix.rglob("*") if p.is_symlink()], [])

    prompt = [11, 27, 45, 88, 123, 210, 305, 412, 501, 619, 77, 89, 102, 240, 311, 419]
    prompts_2 = [prompt, [77, 99, 145, 256, 333, 444, 555, 666, 777, 888, 12, 34, 56, 78, 90, 101]]

    m_dir = load_qwen4_packed(
      dir_direct, max_context=128, ple_cache_mb=32, use_cuda_graph=True,
      prefill_chunk_size=16, dflash2_dir=df_dir, dflash2_weight_fmt="mxfp8",
      draft_lm_head_mode="nvfp4", verify_moe_grouped=True, batch_size=2, verbose=False,
    )
    try:
      self.assertEqual(m_dir.expert_fmt, "mixed(2mxfp8/2nvfp4)")
      self.assertIsInstance(m_dir.layers[0].moe.gate_exps, MXFP8ExpertStack)
      self.assertIsInstance(m_dir.layers[1].moe.gate_exps, MXFP8ExpertStack)
      self.assertIsInstance(m_dir.layers[2].moe.gate_exps, NVFP4ExpertStack)
      self.assertIsInstance(m_dir.layers[3].moe.gate_exps, NVFP4ExpertStack)

      lg_dir_pf = m_dir.prefill_slot(0, prompt, reset_slot=True, sync_dflash2=False).numpy()[0].copy()
      b1_ref = [m_dir.generate_greedy(pr, max_new_tokens=12, stop_ids=set())["tokens"] for pr in prompts_2]
      for cur_tv in (4, 8):
        m_dir.reset(batch_size=2)
        em_b2: dict[int, list[int]] = {}
        cur_b2: list[int] = []
        for s_i, pr in enumerate(prompts_2):
          first_tok = int(np.argmax(m_dir.prefill_slot(s_i, pr, reset_slot=True, sync_dflash2=True).numpy()[0]))
          em_b2[s_i] = [first_tok]
          cur_b2.append(first_tok)
        for _ in range(3):
          em_map, _, _ = m_dir.dflash2_decode_batch_step([0, 1], cur_b2, cur_tv=cur_tv, sync_commit=True)
          for idx_s, s_i in enumerate((0, 1)):
            em_b2[s_i].extend(em_map[s_i])
            cur_b2[idx_s] = em_map[s_i][-1]
        for s_i in range(2):
          self.assertEqual(em_b2[s_i], b1_ref[s_i][: len(em_b2[s_i])])
    finally:
      m_dir.close()
      del m_dir
      _free_cuda()

    m_rem = load_qwen4_packed(
      dir_remix, max_context=128, ple_cache_mb=32, use_cuda_graph=True,
      prefill_chunk_size=16, batch_size=1, verbose=False,
    )
    try:
      self.assertEqual(m_rem.expert_fmt, "mixed(2mxfp8/2nvfp4)")
      lg_rem_pf = m_rem.prefill_slot(0, prompt, reset_slot=True, sync_dflash2=False).numpy()[0].copy()
      np.testing.assert_array_equal(lg_rem_pf, lg_dir_pf)
      self.assertEqual(m_rem.generate_greedy(prompt, max_new_tokens=12, stop_ids=set())["tokens"], b1_ref[0])
    finally:
      m_rem.close()
      del m_rem
      _free_cuda()


if __name__ == "__main__":
  unittest.main()
