"""Cross-engine GGUF conversion tests and numerical oracle vs upstream tinygrad Transformer."""

from __future__ import annotations

import base64
import contextlib
import gc
import json
import math
import os
from pathlib import Path
import shutil
import struct
import subprocess
import sys
import unittest
from typing import Iterator
from unittest import mock

import numpy as np
from tinygrad import Device, Tensor, dtypes
from tinygrad.helpers import getenv

from cuda_runtime import _supports_hw_fp4, _supports_sm12x_block_scaled_mma
from model_qwen4 import load_qwen4_packed
from pack_qwen4 import _gguf_build_config, pack_from_gguf
from quant_sm121 import E4M3FN_LUT
from tokenizer_qwen4 import EXPECTED_VOCAB_SIZE, NUM_RESERVED_SPECIAL_TOKENS, load_qwen4_tokenizer

SCRATCH = Path(__file__).resolve().parent / ".test_scratch"

GGML_TYPE_F32 = 0
GGML_TYPE_BF16 = 30
GGML_TYPE_NVFP4 = 40

GGUF_TYPE_UINT32 = 4
GGUF_TYPE_INT32 = 5
GGUF_TYPE_FLOAT32 = 6
GGUF_TYPE_BOOL = 7
GGUF_TYPE_STRING = 8
GGUF_TYPE_ARRAY = 9


def _write_tokenizer(root: Path) -> None:
  with (root / "tiktoken.model").open("wb") as f:
    for rank in range(EXPECTED_VOCAB_SIZE - NUM_RESERVED_SPECIAL_TOKENS):
      token = base64.b64encode(rank.to_bytes(1 if rank < 256 else 3, "big"))
      f.write(token + b" " + str(rank).encode() + b"\n")
  (root / "tokenizer_config.json").write_text("{}\n", encoding="utf-8")


def _cos_sim(a: np.ndarray, b: np.ndarray) -> float:
  af = np.asarray(a, dtype=np.float64).reshape(-1)
  bf = np.asarray(b, dtype=np.float64).reshape(-1)
  return float(np.dot(af, bf) / (np.linalg.norm(af) * np.linalg.norm(bf) + 1e-18))


def _f32_to_bf16_bytes(arr: np.ndarray) -> bytes:
  f32 = np.ascontiguousarray(arr, dtype=np.float32)
  u32 = f32.view(np.uint32)
  rounding = np.uint32(0x7FFF) + ((u32 >> np.uint32(16)) & np.uint32(1))
  return ((u32 + rounding) >> np.uint32(16)).astype("<u2").tobytes()


def _encode_ggml_nvfp4(arr: np.ndarray) -> tuple[bytes, np.ndarray]:
  """Encode a contiguous float32 array (last dim % 64 == 0) to GGML NVFP4 (type 40, 36B / 64 elems) and return decoded float32."""
  f32 = np.ascontiguousarray(arr, dtype=np.float32)
  assert f32.shape[-1] % 64 == 0
  flat = f32.reshape(-1, 4, 16)
  n_blk = flat.shape[0]
  pos_luts = np.asarray(E4M3FN_LUT[:0x7F], dtype=np.float32)
  # Wait: in upstream gguf.py type 40, scale is decoded as ((e>>3)+119) vs standard 120 (0.5x), while fp4 LUT is 2x ({0,1,2,3,4,6,8,12}).
  # Net product (e4m3_std_scale) * fp4_std_val is identical to quantize_nvfp4_np with global scale2=1.0!
  # Standard positive FP4 levels: 0, 0.5, 1, 1.5, 2, 3, 4, 6; max is 6.0.
  std_fp4 = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=np.float32)
  blk_bytes = bytearray(n_blk * 36)
  dec_out = np.empty_like(flat, dtype=np.float32)

  for bi in range(n_blk):
    base = bi * 36
    for sb in range(4):
      vals = flat[bi, sb]
      amax = float(np.max(np.abs(vals)))
      target_sc = min(amax / 6.0, float(pos_luts[-1]))
      if target_sc <= 0.0:
        sc_byte = 0
        sc_val = 0.0
      else:
        sc_byte = int(np.argmin(np.abs(pos_luts - target_sc)))
        sc_val = float(pos_luts[sc_byte])
      blk_bytes[base + sb] = sc_byte
      if sc_val > 0.0:
        q_abs = np.abs(vals) / sc_val
        idxs = np.argmin(np.abs(q_abs[:, None] - std_fp4[None, :]), axis=-1).astype(np.uint8)
        signs = (vals < 0.0).astype(np.uint8) << 3
        nibbles = idxs | signs
        dec_out[bi, sb] = np.where(vals < 0.0, -std_fp4[idxs], std_fp4[idxs]) * sc_val
      else:
        nibbles = np.zeros((16,), dtype=np.uint8)
        dec_out[bi, sb] = 0.0
      sb_off = base + 4 + sb * 8
      for j in range(8):
        blk_bytes[sb_off + j] = int(nibbles[j]) | (int(nibbles[j + 8]) << 4)
  return bytes(blk_bytes), dec_out.reshape(f32.shape)


def _pack_gguf_str(s: str) -> bytes:
  b = s.encode("utf-8")
  return struct.pack("<Q", len(b)) + b


def _pack_gguf_kv(key: str, val_type: int, val: object) -> bytes:
  out = bytearray(_pack_gguf_str(key))
  out.extend(struct.pack("<I", val_type))
  if val_type == GGUF_TYPE_UINT32:
    out.extend(struct.pack("<I", int(val)))  # type: ignore[arg-type]
  elif val_type == GGUF_TYPE_INT32:
    out.extend(struct.pack("<i", int(val)))  # type: ignore[arg-type]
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
      elif elem_type == GGUF_TYPE_INT32:
        out.extend(struct.pack("<i", int(it)))
      elif elem_type == GGUF_TYPE_BOOL:
        out.extend(struct.pack("<?", bool(it)))
      elif elem_type == GGUF_TYPE_STRING:
        out.extend(_pack_gguf_str(str(it)))
      else:
        raise ValueError(f"Unsupported array elem type: {elem_type}")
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
    pad = (-len(blob)) % 32
    data_off += len(blob) + pad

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


def _build_synthetic_qwen4exp_weights(rng: np.random.Generator) -> tuple[dict[str, object], dict[str, np.ndarray]]:
  D = 512
  hc = 4
  hc_lr = 128
  I_hc = hc * D  # 2048
  n_heads = 4
  n_kv = 2
  hd = 256
  rope_dim = 64
  idx_nh = 4
  idx_hd = 128
  h_k = 8
  h_v = 32
  conv_dim = h_k * 256 + h_v * 128  # 6144
  v_dim = h_v * 128  # 4096
  E = 256
  moe_inter = 256
  sh_inter = 256
  vocab = 256
  eos_id = 255
  ple_sizes = [64, 64, 64, 64]
  ple_rows = sum(ple_sizes)
  ple_row_dim = 128

  cfg_info = {
    "D": D, "hc": hc, "hc_lr": hc_lr, "I_hc": I_hc,
    "n_heads": n_heads, "n_kv": n_kv, "hd": hd, "rope_dim": rope_dim,
    "idx_nh": idx_nh, "idx_hd": idx_hd, "h_k": h_k, "h_v": h_v,
    "conv_dim": conv_dim, "v_dim": v_dim, "E": E,
    "moe_inter": moe_inter, "sh_inter": sh_inter,
    "vocab": vocab, "eos_id": eos_id, "ple_sizes": ple_sizes,
    "ple_rows": ple_rows, "ple_row_dim": ple_row_dim,
    "multipliers": [1000003, 2000003, 3000017],
  }

  def _tile_exp(O: int, I: int, tile: int = 8) -> np.ndarray:
    sub = (rng.standard_normal((tile, O, I)) * 0.03).astype(np.float32)
    return np.ascontiguousarray(np.tile(sub, (E // tile, 1, 1)))

  w: dict[str, np.ndarray] = {
    "token_embd.weight": (rng.standard_normal((vocab, D)) * 0.05).astype(np.float32),
    "output.weight": (rng.standard_normal((vocab, D)) * 0.03).astype(np.float32),
    "output_hc_norm.weight": (rng.standard_normal((I_hc,)) * 0.05 + 1.0).astype(np.float32),
    "output_hc_down.weight": (rng.standard_normal((hc_lr, I_hc)) * 0.03).astype(np.float32),
    "output_hc_up.weight": (rng.standard_normal((I_hc, hc_lr)) * 0.03).astype(np.float32),
    "per_layer_token_embd.weight": (rng.standard_normal((ple_rows, ple_row_dim)) * 0.08).astype(np.float32),
  }

  for i in range(2):
    g = f"blk.{i}"
    for hcn in ("hc_attn", "hc_ffn"):
      w[f"{g}.{hcn}_norm.weight"] = (rng.standard_normal((I_hc,)) * 0.05 + 1.0).astype(np.float32)
      w[f"{g}.{hcn}_down.weight"] = (rng.standard_normal((hc_lr, I_hc)) * 0.03).astype(np.float32)
      w[f"{g}.{hcn}_up.weight"] = (rng.standard_normal((I_hc, hc_lr)) * 0.03).astype(np.float32)
      w[f"{g}.{hcn}_inject.weight"] = (rng.standard_normal((hc, I_hc)) * 0.03).astype(np.float32)

    if i == 0:
      w[f"{g}.attn_qkv.weight"] = (rng.standard_normal((conv_dim, D)) * 0.03).astype(np.float32)
      w[f"{g}.attn_gate.weight"] = (rng.standard_normal((v_dim, D)) * 0.03).astype(np.float32)
      w[f"{g}.ssm_beta.weight"] = (rng.standard_normal((h_v, D)) * 0.1).astype(np.float32)
      w[f"{g}.ssm_alpha.weight"] = (rng.standard_normal((h_v, D)) * 0.1).astype(np.float32)
      w[f"{g}.ssm_out.weight"] = (rng.standard_normal((D, v_dim)) * 0.03).astype(np.float32)
      w[f"{g}.ssm_conv1d.weight"] = (rng.standard_normal((conv_dim, 4)) * 0.1).astype(np.float32)
      w[f"{g}.ssm_a"] = (-np.exp(rng.standard_normal((h_v,)) * 0.2 - 1.0)).astype(np.float32)
      w[f"{g}.ssm_dt.bias"] = (rng.standard_normal((h_v,)) * 0.1).astype(np.float32)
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
      w[f"{g}.ple_key.weight"] = (rng.standard_normal((I_hc, 4 * ple_row_dim)) * 0.03).astype(np.float32)
      w[f"{g}.ple_value.weight"] = (rng.standard_normal((D, 4 * ple_row_dim)) * 0.03).astype(np.float32)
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

  return cfg_info, w


def _common_kvs(
  cfg_info: dict[str, object],
  *,
  use_recurrent_layers: bool,
  use_attention_prefix: bool = False,
  recurrent_flags: list[bool] | None = None,
  nextn_layers: int = 0,
) -> list[tuple[str, int, object]]:
  toks = [f"<t{i}>" for i in range(int(cfg_info["vocab"]))]  # type: ignore[arg-type]
  block_count = 2 + int(nextn_layers)
  kvs: list[tuple[str, int, object]] = [
    ("general.architecture", GGUF_TYPE_STRING, "qwen4exp"),
    ("tokenizer.ggml.tokens", GGUF_TYPE_ARRAY, (GGUF_TYPE_STRING, toks)),
    ("tokenizer.ggml.eos_token_id", GGUF_TYPE_UINT32, int(cfg_info["eos_id"])),  # type: ignore[arg-type]
    ("qwen4exp.context_length", GGUF_TYPE_UINT32, 64),
    ("qwen4exp.block_count", GGUF_TYPE_UINT32, block_count),
    ("qwen4exp.embedding_length", GGUF_TYPE_UINT32, int(cfg_info["D"])),  # type: ignore[arg-type]
    ("qwen4exp.attention.head_count", GGUF_TYPE_UINT32, int(cfg_info["n_heads"])),  # type: ignore[arg-type]
    ("qwen4exp.attention.head_count_kv", GGUF_TYPE_UINT32, int(cfg_info["n_kv"])),  # type: ignore[arg-type]
    ("qwen4exp.attention.key_length", GGUF_TYPE_UINT32, int(cfg_info["hd"])),  # type: ignore[arg-type]
    ("qwen4exp.attention.value_length", GGUF_TYPE_UINT32, int(cfg_info["hd"])),  # type: ignore[arg-type]
    ("qwen4exp.attention.layer_norm_rms_epsilon", GGUF_TYPE_FLOAT32, 1e-6),
    ("qwen4exp.attention.compress_ratios", GGUF_TYPE_ARRAY, (GGUF_TYPE_UINT32, [4, 4])),
    ("qwen4exp.attention.indexer.head_count", GGUF_TYPE_UINT32, int(cfg_info["idx_nh"])),  # type: ignore[arg-type]
    ("qwen4exp.attention.indexer.key_length", GGUF_TYPE_UINT32, int(cfg_info["idx_hd"])),  # type: ignore[arg-type]
    ("qwen4exp.attention.indexer.top_k", GGUF_TYPE_UINT32, 2),
    ("qwen4exp.attention.indexer.block_size", GGUF_TYPE_UINT32, 4),
    ("qwen4exp.rope.dimension_count", GGUF_TYPE_UINT32, int(cfg_info["rope_dim"])),  # type: ignore[arg-type]
    ("qwen4exp.rope.freq_base", GGUF_TYPE_FLOAT32, 10_000_000.0),
    ("qwen4exp.rope.dimension_sections", GGUF_TYPE_ARRAY, (GGUF_TYPE_UINT32, [11, 11, 10, 0])),
    ("qwen4exp.hyper_connection.count", GGUF_TYPE_UINT32, int(cfg_info["hc"])),  # type: ignore[arg-type]
    ("qwen4exp.hyper_connection.low_rank", GGUF_TYPE_UINT32, int(cfg_info["hc_lr"])),  # type: ignore[arg-type]
    ("qwen4exp.ssm.conv_kernel", GGUF_TYPE_UINT32, 4),
    ("qwen4exp.ssm.state_size", GGUF_TYPE_UINT32, 128),
    ("qwen4exp.ssm.group_count", GGUF_TYPE_UINT32, int(cfg_info["h_k"])),  # type: ignore[arg-type]
    ("qwen4exp.ssm.time_step_rank", GGUF_TYPE_UINT32, int(cfg_info["h_v"])),  # type: ignore[arg-type]
    ("qwen4exp.ssm.inner_size", GGUF_TYPE_UINT32, int(cfg_info["v_dim"])),  # type: ignore[arg-type]
    ("qwen4exp.expert_count", GGUF_TYPE_UINT32, int(cfg_info["E"])),  # type: ignore[arg-type]
    ("qwen4exp.expert_used_count", GGUF_TYPE_UINT32, 8),
    ("qwen4exp.expert_feed_forward_length", GGUF_TYPE_UINT32, int(cfg_info["moe_inter"])),  # type: ignore[arg-type]
    ("qwen4exp.expert_shared_feed_forward_length", GGUF_TYPE_UINT32, int(cfg_info["sh_inter"])),  # type: ignore[arg-type]
    ("qwen4exp.ple.layers", GGUF_TYPE_ARRAY, (GGUF_TYPE_UINT32, [1])),
    ("qwen4exp.ple.layer_multipliers", GGUF_TYPE_ARRAY, (GGUF_TYPE_UINT32, cfg_info["multipliers"])),
    ("qwen4exp.ple.head_vocab_sizes", GGUF_TYPE_ARRAY, (GGUF_TYPE_UINT32, cfg_info["ple_sizes"])),
    ("qwen4exp.ple.eos_token_id", GGUF_TYPE_UINT32, int(cfg_info["eos_id"])),  # type: ignore[arg-type]
    ("qwen4exp.ple.conv_kernel", GGUF_TYPE_UINT32, 4),
  ]
  if nextn_layers > 0:
    kvs.append(("qwen4exp.nextn_predict_layers", GGUF_TYPE_UINT32, int(nextn_layers)))
  if use_recurrent_layers:
    rec_key = "qwen4exp.attention.recurrent_layers" if use_attention_prefix else "qwen4exp.recurrent_layers"
    flags = recurrent_flags if recurrent_flags is not None else ([True, False] + [False] * int(nextn_layers))
    kvs.append((rec_key, GGUF_TYPE_ARRAY, (GGUF_TYPE_BOOL, flags)))
  else:
    kvs.append(("qwen4exp.full_attention_interval", GGUF_TYPE_UINT32, 2))
  return kvs


def _to_gguf_blob(arr: np.ndarray) -> tuple[int, bytes]:
  if arr.ndim == 1:
    return GGML_TYPE_F32, np.ascontiguousarray(arr, dtype="<f4").tobytes()
  return GGML_TYPE_BF16, _f32_to_bf16_bytes(arr)


def _free_cuda() -> None:
  gc.collect()
  try:
    Device["CUDA"].synchronize()
    Device["CUDA"].allocator.free_cache()
  except Exception:
    pass


@contextlib.contextmanager
def _env_override(**overrides: str) -> Iterator[None]:
  prev = {k: os.environ.get(k) for k in overrides}
  for k, v in overrides.items():
    os.environ[k] = v
  getenv.cache_clear()
  try:
    yield
  finally:
    for k, old in prev.items():
      if old is None:
        os.environ.pop(k, None)
      else:
        os.environ[k] = old
    getenv.cache_clear()


def _upstream_forward_logits(
  up_model,
  tok_list: list[int],
  start_pos: int,
  *,
  force_compat: bool = False,
) -> np.ndarray:
  """Extract last-token logits across both newer (`_forward_body`) and bbb064c upstream tinygrad Transformer."""
  dev = up_model.token_embd.weight.device
  toks_t = Tensor([tok_list], dtype=dtypes.int32, device=dev)
  sp_t: tuple[int, ...] = (start_pos,)
  if not force_compat and hasattr(up_model, "_forward_body"):
    return up_model._forward_body(toks_t, sp_t).numpy().reshape(-1).astype(np.float32)

  x = up_model.token_embd(toks_t).float()
  if hasattr(up_model, "token_embd_norm"):
    x = up_model.token_embd_norm(x)
  hc = up_model.config.hc
  if hc is not None:
    x = x.unsqueeze(2).expand(*x.shape[:2], hc.count, x.shape[-1]).contiguous()
  elif up_model.config.attn_res_block_size:
    x = x.unsqueeze(2)
  idx_mask, pre = None, None
  blocks = up_model.looped_blk if up_model.config.loop else up_model.blk
  for block in blocks:
    x, idx_mask, pre = block(x, sp_t, idx_mask, toks_t, pre)
  if pre is not None:
    raise RuntimeError("Unexpected delayed pre in Qwen4 upstream compat path")
  if hc is not None:
    x = up_model.output_hc.mix(x)[0] if hasattr(up_model, "output_hc") else x.mean(2)
  elif up_model.config.attn_res_block_size:
    x = up_model.output_res_score.mix(x)
  logits = up_model.output(up_model.output_norm(x[:, -1:]))[:, -1]
  return logits.numpy().reshape(-1).astype(np.float32)


class TestGGUFOracleQwen4(unittest.TestCase):
  @classmethod
  def setUpClass(cls) -> None:
    if not (_supports_sm12x_block_scaled_mma("CUDA") and _supports_hw_fp4("CUDA")):
      raise unittest.SkipTest("sm_12x Blackwell CUDA required")

  def setUp(self) -> None:
    self.work_dir = SCRATCH / f"gguf_oracle_{self._testMethodName}"
    self.work_dir.mkdir(parents=True, exist_ok=True)

  def tearDown(self) -> None:
    _free_cuda()
    shutil.rmtree(self.work_dir, ignore_errors=True)

  def test_01_gguf_pack_and_upstream_transformer_oracle(self) -> None:
    from tinygrad.llm.model import Transformer

    rng = np.random.default_rng(2033)
    cfg_info, weights = _build_synthetic_qwen4exp_weights(rng)
    gguf_path = self.work_dir / "synth_unfused.gguf"
    tensor_entries = [(k, tuple(v.shape), *_to_gguf_blob(v)) for k, v in weights.items()]
    _write_gguf_v3(gguf_path, _common_kvs(cfg_info, use_recurrent_layers=False), tensor_entries)

    prompt = [5, 19, 42, 77, 13, 88, 101, 23]
    spark_logits_by_mode: dict[bool, list[np.ndarray]] = {}
    spark_toks_by_mode: dict[bool, list[int]] = {}

    for ple_fmt, res_gpu in (("bf16", False), ("bf16", True), ("mxfp8", False)):
      packed_dir = self.work_dir / f"packed_{ple_fmt}"
      if not packed_dir.is_dir():
        pack_from_gguf(gguf_path, packed_dir, ple_fmt=ple_fmt, require_tokenizer=False)
      m = load_qwen4_packed(
        packed_dir, max_context=64, use_cuda_graph=True, prefill_chunk_size=32,
        batch_size=1, ple_resident=res_gpu, verbose=False,
      )
      try:
        m.reset(batch_size=1)
        lg_pf = m.prefill_slot(0, prompt, reset_slot=True).numpy().reshape(-1).astype(np.float32)
        lgs = [lg_pf]
        cur = int(np.argmax(lg_pf))
        toks = [cur]
        for step_idx in range(6):
          feed_tok = cur if ple_fmt == "bf16" else spark_toks_by_mode[False][step_idx]
          nxt, lg_d = m.decode_slot_step(0, feed_tok, return_logits=True)
          assert lg_d is not None
          lgs.append(lg_d.reshape(-1).astype(np.float32))
          cur = nxt
          toks.append(cur)
        if ple_fmt == "bf16":
          spark_logits_by_mode[res_gpu] = lgs
          spark_toks_by_mode[res_gpu] = toks
        else:
          for step_i, (lg_b, lg_m) in enumerate(zip(spark_logits_by_mode[False], lgs)):
            cos_m = _cos_sim(lg_b, lg_m)
            self.assertGreater(cos_m, 0.995, f"MXFP8 vs BF16 PLE step {step_i} cos={cos_m:.6f}")
      finally:
        m.close()
        del m
        _free_cuda()

    # Exact 0-ULP parity between NVMe and resident GPU PLE on GGUF-packed model
    self.assertEqual(spark_toks_by_mode[False], spark_toks_by_mode[True])
    for la, lb in zip(spark_logits_by_mode[False], spark_logits_by_mode[True]):
      self.assertEqual(float(np.max(np.abs(la - lb))), 0.0)

    # Now load the exact same GGUF in upstream tinygrad Transformer.from_gguf as the numerical oracle
    up_model = None
    with _env_override(HALF="0", CUDA_FP8_WEIGHTS="0"):
      try:
        up_model, _kv = Transformer.from_gguf(gguf_path, max_context=64, realize=True)
        all_tokens = list(prompt)
        # Prefill prompt in upstream model (and verify compat path matches _forward_body when present)
        up_model.blk[1].ple.write_rows(all_tokens, 0, len(prompt), 64)
        lg_up_pf = _upstream_forward_logits(up_model, prompt, 0)
        if hasattr(up_model, "_forward_body"):
          lg_up_compat = _upstream_forward_logits(up_model, prompt, 0, force_compat=True)
          self.assertEqual(float(np.max(np.abs(lg_up_pf - lg_up_compat))), 0.0)
        oracle_logits = [lg_up_pf]
        pos = len(prompt)
        for step_tok in spark_toks_by_mode[False][:-1]:
          all_tokens.append(step_tok)
          up_model.blk[1].ple.write_rows(all_tokens, pos, 1, 64)
          lg_up_d = _upstream_forward_logits(up_model, [step_tok], pos)
          oracle_logits.append(lg_up_d)
          pos += 1

        for step_i, (lg_sp, lg_up) in enumerate(zip(spark_logits_by_mode[False], oracle_logits)):
          cos = _cos_sim(lg_sp, lg_up)
          self.assertGreater(cos, 0.996, f"Step {step_i} cosine={cos:.6f}")
          sp_top1 = int(np.argmax(lg_sp))
          up_top3 = {int(x) for x in np.argsort(lg_up)[-3:]}
          self.assertIn(sp_top1, up_top3, f"Top-1 {sp_top1} outside upstream top-3 {up_top3} at step {step_i}")
          s_up = np.sort(lg_up)
          margin = float(s_up[-1] - s_up[-2])
          if margin > 0.15 * float(np.std(lg_up)):
            self.assertEqual(sp_top1, int(np.argmax(lg_up)), f"Top-1 argmax mismatch at step {step_i}")
      finally:
        del up_model
        _free_cuda()

  def test_02_fused_pr19722_and_nvfp4_type40_gguf_pack(self) -> None:
    rng = np.random.default_rng(2029)
    cfg_info, unfused = _build_synthetic_qwen4exp_weights(rng)

    # First pack unfused BF16 GGUF as reference logits
    unfused_gguf = self.work_dir / "ref_unfused.gguf"
    _write_gguf_v3(
      unfused_gguf,
      _common_kvs(cfg_info, use_recurrent_layers=False),
      [(k, tuple(v.shape), *_to_gguf_blob(v)) for k, v in unfused.items()],
    )
    ref_dir = self.work_dir / "packed_ref"
    pack_from_gguf(unfused_gguf, ref_dir, ple_fmt="bf16", require_tokenizer=False)
    prompt = [7, 29, 63, 11, 90]
    m_ref = load_qwen4_packed(
      ref_dir, max_context=64, use_cuda_graph=True, prefill_chunk_size=32,
      batch_size=1, ple_resident=False, verbose=False,
    )
    try:
      m_ref.reset(batch_size=1)
      ref_lgs = [m_ref.prefill_slot(0, prompt, reset_slot=True).numpy().reshape(-1).astype(np.float32)]
      cur = int(np.argmax(ref_lgs[0]))
      ref_toks = [cur]
      for _ in range(4):
        nxt, lg_d = m_ref.decode_slot_step(0, cur, return_logits=True)
        assert lg_d is not None
        ref_lgs.append(lg_d.reshape(-1).astype(np.float32))
        cur = nxt
        ref_toks.append(cur)
    finally:
      m_ref.close()
      del m_ref
      _free_cuda()

    # Build fused PR #19722 + NVFP4 type 40 GGUF encoding exact same weights
    fused_entries: list[tuple[str, tuple[int, ...], int, bytes]] = []
    consumed: set[str] = set()
    for i in range(2):
      g = f"blk.{i}"
      for hcn in ("hc_attn", "hc_ffn"):
        dk, ik = f"{g}.{hcn}_down.weight", f"{g}.{hcn}_inject.weight"
        di = np.concatenate([unfused[dk], unfused[ik]], axis=0)
        consumed.update((dk, ik))
        fused_entries.append((f"{g}.{hcn}_down_inject.weight", tuple(di.shape), *_to_gguf_blob(di)))
      if i == 0:
        qk, gk = f"{g}.attn_qkv.weight", f"{g}.attn_gate.weight"
        qkvg = np.concatenate([unfused[qk], unfused[gk]], axis=0)
        consumed.update((qk, gk))
        fused_entries.append((f"{g}.attn_qkv_gate.weight", tuple(qkvg.shape), *_to_gguf_blob(qkvg)))
        bk, ak = f"{g}.ssm_beta.weight", f"{g}.ssm_alpha.weight"
        ba = np.concatenate([unfused[bk], unfused[ak]], axis=0)
        consumed.update((bk, ak))
        fused_entries.append((f"{g}.ssm_beta_alpha.weight", tuple(ba.shape), *_to_gguf_blob(ba)))
      gk, uk, dk = f"{g}.ffn_gate_exps.weight", f"{g}.ffn_up_exps.weight", f"{g}.ffn_down_exps.weight"
      gu_arr = np.concatenate([unfused[gk], unfused[uk]], axis=1)
      dn_arr = unfused[dk]
      consumed.update((gk, uk, dk))
      gu_blob, _ = _encode_ggml_nvfp4(gu_arr)
      dn_blob, _ = _encode_ggml_nvfp4(dn_arr)
      fused_entries.append((f"{g}.ffn_gate_up_exps.weight", tuple(gu_arr.shape), GGML_TYPE_NVFP4, gu_blob))
      fused_entries.append((f"{g}.ffn_down_exps.weight", tuple(dn_arr.shape), GGML_TYPE_NVFP4, dn_blob))

    for k, v in unfused.items():
      if k not in consumed:
        fused_entries.append((k, tuple(v.shape), *_to_gguf_blob(v)))

    tok_dir = self.work_dir / "tok_src"
    tok_dir.mkdir(parents=True, exist_ok=True)
    _write_tokenizer(tok_dir)

    fused_gguf = self.work_dir / "synth_fused_nvfp4.gguf"
    _write_gguf_v3(fused_gguf, _common_kvs(cfg_info, use_recurrent_layers=True), fused_entries)
    fused_dir = self.work_dir / "packed_fused_nvfp4"
    pack_from_gguf(fused_gguf, fused_dir, ple_fmt="mxfp8", tokenizer_dir=tok_dir)
    self.assertTrue((fused_dir / "tiktoken.model").is_file())
    self.assertTrue((fused_dir / "tokenizer_config.json").is_file())

    m_f = load_qwen4_packed(
      fused_dir, max_context=64, use_cuda_graph=True, prefill_chunk_size=32,
      batch_size=1, ple_resident=True, verbose=False,
    )
    try:
      m_f.reset(batch_size=1)
      f_lgs = [m_f.prefill_slot(0, prompt, reset_slot=True).numpy().reshape(-1).astype(np.float32)]
      for tok in ref_toks[:-1]:
        _, lg_d = m_f.decode_slot_step(0, tok, return_logits=True)
        assert lg_d is not None
        f_lgs.append(lg_d.reshape(-1).astype(np.float32))
      for step_i, (ra, fb) in enumerate(zip(ref_lgs, f_lgs)):
        self.assertTrue(np.all(np.isfinite(fb)), f"Non-finite logits at step {step_i}")
        self.assertGreater(_cos_sim(ra, fb), 0.99, f"Fused NVFP4 step {step_i} cosine too low")
    finally:
      m_f.close()
      del m_f

  def test_03_atomic_staging_preserves_existing_dir_on_failure(self) -> None:
    rng = np.random.default_rng(2030)
    cfg_info, weights = _build_synthetic_qwen4exp_weights(rng)
    gguf_path = self.work_dir / "synth_atomic.gguf"
    _write_gguf_v3(
      gguf_path,
      _common_kvs(cfg_info, use_recurrent_layers=False),
      [(k, tuple(v.shape), *_to_gguf_blob(v)) for k, v in weights.items()],
    )

    out_dir = self.work_dir / "existing_packed"
    out_dir.mkdir(parents=True, exist_ok=True)
    sentinel_cfg = b'{"sentinel": true}\n'
    sentinel_ple = b"SENTINEL_PLE_BYTES"
    sentinel_idx = b'{"metadata":{"format":"qwen4_35b_a3b_sm121a_v1","ple_fmt":"mxfp8"},"weight_map":{}}\n'
    (out_dir / "config.json").write_bytes(sentinel_cfg)
    (out_dir / "ple_packed_mxfp8.bin").write_bytes(sentinel_ple)
    (out_dir / "model.safetensors.index.json").write_bytes(sentinel_idx)
    _write_tokenizer(out_dir)
    old_tokenizer = (out_dir / "tiktoken.model").read_bytes()
    unowned = self.work_dir / "other_output"
    unowned.mkdir()
    sidecar = unowned / "generation_config.json"
    sidecar.write_bytes(b"original")
    with self.assertRaisesRegex(ValueError, "without a packed index"):
      pack_from_gguf(gguf_path, unowned, require_tokenizer=False)
    self.assertEqual(sidecar.read_bytes(), b"original")
    with self.assertRaisesRegex(ValueError, "Source GGUF"):
      pack_from_gguf(out_dir / "source.gguf", out_dir)
    vision = out_dir / "visual.safetensors"
    vision.write_bytes(b"existing vision")
    with self.assertRaisesRegex(ValueError, "visual.safetensors"):
      pack_from_gguf(gguf_path, out_dir)
    self.assertEqual(vision.read_bytes(), b"existing vision")
    vision.unlink()

    with mock.patch("pack_qwen4._pack_gguf_ple_table", side_effect=RuntimeError("injected ple write failure")):
      with self.assertRaisesRegex(RuntimeError, "injected ple write failure"):
        pack_from_gguf(gguf_path, out_dir, ple_fmt="mxfp8")

    self.assertEqual((out_dir / "config.json").read_bytes(), sentinel_cfg)
    self.assertEqual((out_dir / "ple_packed_mxfp8.bin").read_bytes(), sentinel_ple)
    self.assertEqual((out_dir / "model.safetensors.index.json").read_bytes(), sentinel_idx)
    leftovers = [p.name for p in self.work_dir.iterdir() if ".staging." in p.name or ".old." in p.name]
    self.assertEqual(leftovers, [])

    # Successful overwrite preserves existing tokenizer files without needing --tokenizer-dir again
    report = pack_from_gguf(gguf_path, out_dir, ple_fmt="mxfp8")
    self.assertEqual(Path(str(report["out_dir"])), out_dir)
    self.assertEqual((out_dir / "tiktoken.model").read_bytes(), old_tokenizer)
    self.assertTrue((out_dir / "pack_report.json").is_file())
    leftovers_after = [p.name for p in self.work_dir.iterdir() if ".staging." in p.name or ".old." in p.name]
    self.assertEqual(leftovers_after, [])

    # Kill a two-rename publisher in its gap, or an atomic publisher just after the exchange.
    stage = self.work_dir / "stage"
    stage.mkdir()
    (stage / "config.json").write_bytes(b"new model")
    child = subprocess.run([sys.executable, "-c", (
      "import os, sys\nfrom pathlib import Path\nfrom pack_qwen4 import _gguf_output_snapshot, _publish_gguf\n"
      "stage, dest = map(Path, sys.argv[1:])\nrename = Path.rename\n"
      "def interrupt_rename(path, target):\n"
      "  result = rename(path, target)\n  if path == dest: os._exit(72)\n  return result\n"
      "Path.rename = interrupt_rename\n_publish_gguf(stage, dest, _gguf_output_snapshot(dest))\nos._exit(72)"
    ), str(stage), str(out_dir)], check=False)
    self.assertEqual(child.returncode, 72)
    self.assertEqual((out_dir / "config.json").read_bytes(), b"new model")
    self.assertTrue((stage / "model.safetensors.index.json").is_file())

  def test_04_formal_recurrent_key_nextn_mtp_pack_and_load(self) -> None:
    rng = np.random.default_rng(2031)
    cfg_info, unfused = _build_synthetic_qwen4exp_weights(rng)
    D = int(cfg_info["D"])  # type: ignore[arg-type]
    hc = int(cfg_info["hc"])  # type: ignore[arg-type]
    hc_lr = int(cfg_info["hc_lr"])  # type: ignore[arg-type]
    I_hc = int(cfg_info["I_hc"])  # type: ignore[arg-type]

    # Verify non-uniform formal qwen4exp.attention.recurrent_layers parsing ([False, True, False] -> full, linear)
    cfg_nonunif = _gguf_build_config(
      {
        "general.architecture": "qwen4exp",
        "qwen4exp.block_count": 3,
        "qwen4exp.nextn_predict_layers": 1,
        "qwen4exp.attention.recurrent_layers": [False, True, False],
        "qwen4exp.embedding_length": D,
        "qwen4exp.attention.head_count": cfg_info["n_heads"],
        "qwen4exp.attention.head_count_kv": cfg_info["n_kv"],
        "qwen4exp.attention.layer_norm_rms_epsilon": 1e-6,
        "qwen4exp.attention.compress_ratios": [4, 4, 4],
        "qwen4exp.attention.indexer.head_count": cfg_info["idx_nh"],
        "qwen4exp.attention.indexer.key_length": cfg_info["idx_hd"],
        "qwen4exp.attention.indexer.top_k": 2,
        "qwen4exp.attention.indexer.block_size": 4,
        "qwen4exp.ssm.conv_kernel": 4,
        "qwen4exp.ssm.state_size": 128,
        "qwen4exp.ssm.group_count": cfg_info["h_k"],
        "qwen4exp.ssm.time_step_rank": cfg_info["h_v"],
        "qwen4exp.ssm.inner_size": cfg_info["v_dim"],
        "qwen4exp.hyper_connection.count": hc,
        "qwen4exp.hyper_connection.low_rank": hc_lr,
        "tokenizer.ggml.tokens": [f"<t{i}>" for i in range(int(cfg_info["vocab"]))],  # type: ignore[arg-type]
      },
      {},
    )
    self.assertEqual(cfg_nonunif["text_config"]["layer_types"], ["full_attention", "linear_attention"])

    # Add blk.2 (NextN full_attention + nextn glue) mirroring public blk.40.nextn.* schema
    entries: list[tuple[str, tuple[int, ...], int, bytes]] = [
      (k, tuple(v.shape), *_to_gguf_blob(v)) for k, v in unfused.items()
    ]
    for k, v in unfused.items():
      if k.startswith("blk.1.") and not k.startswith("blk.1.ple"):
        entries.append((f"blk.2.{k[len('blk.1.'):]}", tuple(v.shape), *_to_gguf_blob(v)))
    nextn_extra = {
      "blk.2.nextn.enorm.weight": (rng.standard_normal((D,)) * 0.05 + 1.0).astype(np.float32),
      "blk.2.nextn.hnorm.weight": (rng.standard_normal((I_hc,)) * 0.05 + 1.0).astype(np.float32),
      "blk.2.nextn.eh_proj.weight": (rng.standard_normal((D, 2 * D)) * 0.03).astype(np.float32),
      "blk.2.nextn.hc_head_norm.weight": (rng.standard_normal((I_hc,)) * 0.05 + 1.0).astype(np.float32),
      "blk.2.nextn.hc_head_down.weight": (rng.standard_normal((hc_lr, I_hc)) * 0.03).astype(np.float32),
      "blk.2.nextn.hc_head_up.weight": (rng.standard_normal((I_hc, hc_lr)) * 0.03).astype(np.float32),
    }
    for k, v in nextn_extra.items():
      entries.append((k, tuple(v.shape), *_to_gguf_blob(v)))

    gguf_mtp = self.work_dir / "synth_nextn.gguf"
    kvs_mtp = _common_kvs(
      cfg_info, use_recurrent_layers=True, use_attention_prefix=True,
      recurrent_flags=[True, False, False], nextn_layers=1,
    )
    _write_gguf_v3(gguf_mtp, kvs_mtp, entries)

    packed_mtp = self.work_dir / "packed_nextn"
    report = pack_from_gguf(gguf_mtp, packed_mtp, ple_fmt="mxfp8", require_tokenizer=False)
    self.assertTrue(bool(report["has_mtp"]))
    cfg_written = json.loads((packed_mtp / "config.json").read_text(encoding="utf-8"))
    self.assertEqual(cfg_written["text_config"]["layer_types"], ["linear_attention", "full_attention"])
    self.assertEqual(cfg_written["text_config"]["rope_parameters"]["mrope_section"], [11, 11, 10])

    # Load with server default enable_mtp=True and verify both slot MTP & generate_mtp under NVMe and resident PLE
    gen_by_res: dict[bool, list[int]] = {}
    host_steps = []
    for res_gpu in (False, True):
      m = load_qwen4_packed(
        packed_mtp, max_context=64, use_cuda_graph=True, prefill_chunk_size=32,
        enable_mtp=True, mtp_k=2, batch_size=4, ple_resident=res_gpu, verbose=False,
      )
      try:
        self.assertEqual(m.ple_resident_gpu, res_gpu)
        m.reset(batch_size=4)
        for sid in range(4):
          lg = m.prefill_slot(sid, [5 + sid, 19 - sid], reset_slot=True, sync_mtp=True).numpy().reshape(-1)
          self.assertTrue(np.all(np.isfinite(lg)))
          m.seed_mtp_slot(sid, int(np.argmax(lg)))
        with contextlib.ExitStack() as guards:
          if res_gpu:
            for method in ("lookup_rows_raw", "lookup_rows_into", "lookup_rows_raw_bg"):
              guards.enter_context(mock.patch.object(m.ple_storage, method, side_effect=AssertionError(method)))
          for step, slots in enumerate(([0, 1, 2, 3], [2, 0, 3], [1, 2, 3, 0], [3, 1, 2])):
            emitted, accepted, _ = m.mtp_decode_batch_step(slots)
            runner = m._batch_mtp_runners[4][0]
            logits = runner.read_vlogits()[:len(slots)]
            self.assertTrue(np.all(np.isfinite(logits)))
            self.assertEqual(runner.is_captured, step >= 2)
            if res_gpu:
              tokens, counts, expected = host_steps[step]
              self.assertEqual((emitted, accepted), (tokens, counts))
              np.testing.assert_array_equal(logits, expected)
            else:
              host_steps.append((emitted, accepted, logits))
          res_gen = m.generate_mtp([5, 19], max_new_tokens=5, stop_ids={999999})
          gen_by_res[res_gpu] = list(res_gen["tokens"])
      finally:
        m.close()
        del m
        _free_cuda()
    self.assertEqual(gen_by_res[False], gen_by_res[True])

  def test_05_tokenizer_validation_fail_fast(self) -> None:
    rng = np.random.default_rng(2032)
    cfg_info, weights = _build_synthetic_qwen4exp_weights(rng)
    gguf_path = self.work_dir / "synth_tok.gguf"
    _write_gguf_v3(
      gguf_path,
      _common_kvs(cfg_info, use_recurrent_layers=False),
      [(k, tuple(v.shape), *_to_gguf_blob(v)) for k, v in weights.items()],
    )

    out_missing = self.work_dir / "out_no_tok"
    with self.assertRaisesRegex(ValueError, "tokenizer-dir"):
      pack_from_gguf(gguf_path, out_missing, ple_fmt="mxfp8")
    self.assertFalse(out_missing.exists())

    incomplete_tok = self.work_dir / "incomplete_tok"
    incomplete_tok.mkdir(parents=True, exist_ok=True)
    (incomplete_tok / "tokenizer_config.json").write_text('{"model_max_length": 64}\n', encoding="utf-8")
    with self.assertRaisesRegex(FileNotFoundError, "tiktoken.model"):
      pack_from_gguf(gguf_path, out_missing, ple_fmt="mxfp8", tokenizer_dir=incomplete_tok)
    self.assertFalse(out_missing.exists())

    valid_tok = self.work_dir / "valid_tok"
    valid_tok.mkdir(parents=True, exist_ok=True)
    (valid_tok / "tiktoken.model").write_bytes(b"BPE_DATA")
    (valid_tok / "tokenizer_config.json").write_text('{"model_max_length": 64}\n', encoding="utf-8")
    with mock.patch("pack_qwen4.Device") as device:
      with self.assertRaises(ValueError):
        pack_from_gguf(gguf_path, out_missing, tokenizer_dir=valid_tok)
      device.__getitem__.assert_not_called()
    self.assertFalse(out_missing.exists())
    _write_tokenizer(valid_tok)
    pack_from_gguf(gguf_path, out_missing, ple_fmt="mxfp8", tokenizer_dir=valid_tok)
    tok = load_qwen4_tokenizer(out_missing)
    self.assertEqual(tok.vocab_size, EXPECTED_VOCAB_SIZE)
    self.assertEqual(tok.decode(tok.encode("Qwen 測試")), "Qwen 測試")
    self.assertTrue((out_missing / "tokenizer_config.json").is_file())


if __name__ == "__main__":
  unittest.main()
