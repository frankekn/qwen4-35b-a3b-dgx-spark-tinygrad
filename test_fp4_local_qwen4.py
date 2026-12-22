"""Offline unit and 4-layer graph-parity tests for nvidia/Qwen4-35B-A3B-FP4-Local support."""

from __future__ import annotations

import gc
import json
import os
from pathlib import Path
import shutil
import unittest
import uuid

import numpy as np
from tinygrad import Device, Tensor, dtypes

from cuda_kernels_qwen4 import cuda_mxfp8_dense_gemm
from model_qwen4 import load_qwen4_packed
from pack_qwen4 import (
  MODELOPT_EXP_RE,
  PLE_WEIGHT_SCALE_2_KEY,
  _dequantize_visual_tensors_to_bf16,
  _pack_hf_shard,
  _pack_modelopt_nvfp4_experts,
  _pack_ple_shard,
  _pack_prequant_mxfp8,
  write_safetensors,
)
from ple_nvme import ALIGN_BYTES, PLE_ROW_BYTES_BY_FMT, count_resident_pages, decode_ple_rows_f64
from quant_sm121 import (
  dequant_mxfp8,
  dequant_mxfp8_cuda,
  dequant_nvfp4,
  quantize_mxfp8_np,
  quantize_nvfp4_np,
)
from safetensors_io import SafetensorsReader, ShardedSafetensorsReader, f32_to_bf16_u16
from vision_qwen4 import Qwen4VisionModel

REPO_ROOT = Path(__file__).resolve().parent
SCRATCH = REPO_ROOT / ".test_scratch"


def _cos_sim(a: np.ndarray, b: np.ndarray) -> float:
  af = np.asarray(a, dtype=np.float64).reshape(-1)
  bf = np.asarray(b, dtype=np.float64).reshape(-1)
  return float(np.dot(af, bf) / (np.linalg.norm(af) * np.linalg.norm(bf) + 1e-18))


def _assert_byte_exact_f32(tc: unittest.TestCase, actual: np.ndarray, expected: np.ndarray, msg: str) -> None:
  a = np.ascontiguousarray(actual, dtype=np.float32)
  b = np.ascontiguousarray(expected, dtype=np.float32)
  tc.assertEqual(a.shape, b.shape, f"{msg}: shape {a.shape} != {b.shape}")
  tc.assertGreater(a.size, 0, f"{msg}: empty array")
  tc.assertTrue(np.all(np.isfinite(a)), f"{msg}: non-finite actual")
  tc.assertTrue(np.all(np.isfinite(b)), f"{msg}: non-finite expected")
  tc.assertTrue(np.array_equal(a.view(np.uint8), b.view(np.uint8)), f"{msg}: max_abs={float(np.max(np.abs(a - b)))}")


def _free_cuda() -> None:
  gc.collect()
  try:
    Device["CUDA"].synchronize()
    Device["CUDA"].allocator.free_cache()
  except Exception:
    pass


def _bf16_entry(arr: np.ndarray) -> tuple[str, list[int], bytes]:
  u16 = f32_to_bf16_u16(arr)
  return "BF16", list(u16.shape), u16.tobytes()


def _f32_entry(arr: np.ndarray, scalar_0d: bool = False) -> tuple[str, list[int], bytes]:
  a = np.ascontiguousarray(arr, dtype=np.float32)
  shape = [] if scalar_0d else list(a.shape)
  return "F32", shape, a.tobytes()


def _i64_entry(vals: list[int]) -> tuple[str, list[int], bytes]:
  a = np.asarray(vals, dtype="<i8")
  return "I64", list(a.shape), a.tobytes()


def _mxfp8_entries(
  rng: np.random.Generator, stem: str, shape: tuple[int, int], std: float = 0.03,
) -> tuple[dict[str, tuple[str, list[int], bytes]], np.ndarray]:
  w = (rng.standard_normal(shape) * std).astype(np.float32)
  w_u8, s_u8 = quantize_mxfp8_np(w)
  return (
    {
      f"{stem}.weight": ("F8_E4M3", list(w_u8.shape), w_u8.tobytes()),
      f"{stem}.weight_scale": ("U8", list(s_u8.shape), s_u8.tobytes()),
    },
    dequant_mxfp8(w_u8, s_u8).astype(np.float32),
  )


def _nvfp4_entries(
  rng: np.random.Generator, stem: str, shape: tuple[int, int], std: float = 0.03,
  *, include_input_scale: bool = False,
) -> tuple[dict[str, tuple[str, list[int], bytes]], np.ndarray]:
  w = (rng.standard_normal(shape) * std).astype(np.float32)
  w_u8, s_u8, s2 = quantize_nvfp4_np(w)
  d: dict[str, tuple[str, list[int], bytes]] = {
    f"{stem}.weight": ("U8", list(w_u8.shape), w_u8.tobytes()),
    f"{stem}.weight_scale": ("F8_E4M3", list(s_u8.shape), s_u8.tobytes()),
    f"{stem}.weight_scale_2": ("F32", [], np.asarray(s2, dtype=np.float32).tobytes()),
  }
  if include_input_scale:
    d[f"{stem}.input_scale"] = ("F32", [], np.asarray(0.125, dtype=np.float32).tobytes())
  return d, dequant_nvfp4(w_u8, s_u8, s2).astype(np.float32)


def _add_modelopt_experts(
  out: dict[str, tuple[str, list[int], bytes]],
  rng: np.random.Generator,
  prefix: str,
  E: int,
  D: int,
  inter: int,
  *,
  include_input_scale: bool,
) -> None:
  # Quantize 2 unique patterns per proj and tile across experts for fast deterministic synthesis.
  for proj, shape in (("gate_proj", (inter, D)), ("up_proj", (inter, D)), ("down_proj", (D, inter))):
    q_pats = [quantize_nvfp4_np((rng.standard_normal(shape) * 0.03).astype(np.float32)) for _ in range(2)]
    for e in range(E):
      w_u8, s_u8, s2 = q_pats[e & 1]
      stem = f"{prefix}.{e}.{proj}"
      out[f"{stem}.weight"] = ("U8", list(w_u8.shape), w_u8.tobytes())
      out[f"{stem}.weight_scale"] = ("F8_E4M3", list(s_u8.shape), s_u8.tobytes())
      out[f"{stem}.weight_scale_2"] = ("F32", [], np.asarray(s2, dtype=np.float32).tobytes())
      if include_input_scale:
        out[f"{stem}.input_scale"] = ("F32", [], np.asarray(0.125, dtype=np.float32).tobytes())


class TestFP4LocalQwen4(unittest.TestCase):
  def setUp(self) -> None:
    self.work_dir = SCRATCH / f"fp4_local_{uuid.uuid4().hex[:8]}"
    self.work_dir.mkdir(parents=True, exist_ok=True)

  def tearDown(self) -> None:
    shutil.rmtree(self.work_dir, ignore_errors=True)
    _free_cuda()

  def test_01_dequant_mxfp8_cuda_exact(self):
    # All 254 finite E4M3FN byte codes across representative UE8M0 scales.
    finite_codes = np.array([c for c in range(256) if (c & 0x7F) != 0x7F], dtype=np.uint8)
    # Pad to multiple of 32 (256 = 8 * 32) using 0x00.
    row = np.zeros(256, dtype=np.uint8)
    row[: finite_codes.size] = finite_codes
    # Test all 254 finite E4M3FN byte codes across UE8M0 scales whose full range stays finite in FP32,
    # plus scale=254 on codes that fit in FP32 (<= 1.0).
    scales_to_check = [0, 64, 127, 130, 245]
    w_u8 = np.repeat(row[None, :], len(scales_to_check), axis=0)
    s_u8 = np.repeat(np.asarray(scales_to_check, dtype=np.uint8)[:, None], 8, axis=1)

    ref_f32 = dequant_mxfp8(w_u8, s_u8).astype(np.float32)
    got_t = dequant_mxfp8_cuda(Tensor(w_u8, dtype=dtypes.uint8, device="CUDA"), Tensor(s_u8, dtype=dtypes.uint8, device="CUDA")).realize()
    got_f32 = got_t.numpy()
    self.assertTrue(np.all(np.isfinite(got_f32)), "dequant_mxfp8_cuda produced non-finite output")
    self.assertTrue(
      np.array_equal(got_f32.view(np.uint8), ref_f32.view(np.uint8)),
      f"0-ULP mismatch: max_abs={float(np.max(np.abs(got_f32 - ref_f32)))}",
    )

    # Scale 254 (2^127) with unit E4M3FN codes (1.0 -> 2^127, finite in FP32).
    w_hi = np.full((1, 32), 0x38, dtype=np.uint8)  # E4M3FN +1.0
    s_hi = np.full((1, 1), 254, dtype=np.uint8)
    ref_hi = dequant_mxfp8(w_hi, s_hi).astype(np.float32)
    got_hi = dequant_mxfp8_cuda(Tensor(w_hi, dtype=dtypes.uint8, device="CUDA"), Tensor(s_hi, dtype=dtypes.uint8, device="CUDA")).realize().numpy()
    self.assertTrue(np.all(np.isfinite(got_hi)))
    self.assertTrue(np.array_equal(got_hi.view(np.uint8), ref_hi.view(np.uint8)))

    # Larger lm_head-like shape check.
    rng = np.random.default_rng(401)
    w_big = (rng.standard_normal((4096, 2048)) * 0.03).astype(np.float32)
    wb_u8, sb_u8 = quantize_mxfp8_np(w_big)
    ref_big = dequant_mxfp8(wb_u8, sb_u8).astype(np.float32)
    got_big = dequant_mxfp8_cuda(
      Tensor(wb_u8, dtype=dtypes.uint8, device="CUDA"),
      Tensor(sb_u8, dtype=dtypes.uint8, device="CUDA"),
    ).realize().numpy()
    self.assertTrue(np.all(np.isfinite(got_big)))
    self.assertTrue(np.array_equal(got_big.view(np.uint8), ref_big.view(np.uint8)))

  def test_02_mxfp8_lm_head_real_vocab_shape_and_parity(self):
    rng = np.random.default_rng(402)
    O, I = 248320, 2048
    # Tile 4096 rows to build a real-vocab 248320x2048 MXFP8 lm_head quickly on CPU.
    w_tile = (rng.standard_normal((4096, I)) * 0.03).astype(np.float32)
    wt_u8, st_u8 = quantize_mxfp8_np(w_tile)
    reps = (O + 4095) // 4096
    w_u8 = np.ascontiguousarray(np.tile(wt_u8, (reps, 1))[:O])
    s_u8 = np.ascontiguousarray(np.tile(st_u8, (reps, 1))[:O])
    w_t = Tensor(w_u8, dtype=dtypes.uint8, device="CUDA").realize()
    s_t = Tensor(s_u8, dtype=dtypes.uint8, device="CUDA").realize()

    x_all = (rng.standard_normal((32, I)) * 0.25).astype(np.float32)
    sample_idx = np.unique(np.concatenate([np.arange(64), np.linspace(0, O - 1, 128, dtype=np.int64), np.arange(O - 64, O)]))
    w_sample_f64 = dequant_mxfp8(w_u8[sample_idx], s_u8[sample_idx])

    outputs: dict[int, np.ndarray] = {}
    for M in (1, 4, 8, 12, 16, 32):
      x_t = Tensor(np.ascontiguousarray(x_all[:M]), dtype=dtypes.float32, device="CUDA").realize()
      out_no_buf = cuda_mxfp8_dense_gemm(w_t, s_t, x_t).realize().numpy()
      self.assertEqual(out_no_buf.shape, (M, O))
      self.assertTrue(np.all(np.isfinite(out_no_buf)))

      out_buf_t = Tensor(np.full((M, O), np.nan, dtype=np.float32), dtype=dtypes.float32, device="CUDA").realize()
      res_buf_t = cuda_mxfp8_dense_gemm(w_t, s_t, x_t, out_buf=out_buf_t).realize()
      _assert_byte_exact_f32(self, out_buf_t.numpy(), out_no_buf, f"lm_head out_buf M={M}")
      _assert_byte_exact_f32(self, res_buf_t.numpy(), out_no_buf, f"lm_head res_buf M={M}")

      ref = (x_all[:M].astype(np.float64) @ w_sample_f64.T).astype(np.float32)
      cos_m = _cos_sim(out_no_buf[:, sample_idx], ref)
      min_cos = 0.999999 if M <= 12 else 0.9999
      self.assertGreaterEqual(cos_m, min_cos, f"lm_head M={M} cos={cos_m}")
      outputs[M] = out_no_buf

    # Exact FP32 small-M unification across 1, 4, 8, 12.
    for M in (4, 8, 12):
      _assert_byte_exact_f32(self, outputs[M][0], outputs[1][0], f"lm_head 0-ULP M={M}[0] vs M=1[0]")

  def test_03_pack_fp4_local_prequant_helpers_and_negative_tests(self):
    rng = np.random.default_rng(403)

    # 1. _pack_prequant_mxfp8 passthrough & negative checks
    good_mx, _ = _mxfp8_entries(rng, "model.language_model.layers.0.linear_attn.in_proj_a", (32, 128))
    mx_path = self.work_dir / "prequant_mx.safetensors"
    write_safetensors(mx_path, good_mx)
    r_mx = SafetensorsReader(mx_path)
    out_mx: dict[str, tuple[str, list[int], bytes]] = {}
    _pack_prequant_mxfp8(
      r_mx,
      "model.language_model.layers.0.linear_attn.in_proj_a.weight",
      "model.language_model.layers.0.linear_attn.in_proj_a.weight_scale",
      out_mx,
    )
    self.assertEqual(out_mx["model.language_model.layers.0.linear_attn.in_proj_a.weight"][0], "U8")
    self.assertEqual(
      out_mx["model.language_model.layers.0.linear_attn.in_proj_a.weight"][2],
      good_mx["model.language_model.layers.0.linear_attn.in_proj_a.weight"][2],
    )

    for bad_label, bad_dict in (
      (
        "nan_w_0x7f",
        {
          "x.weight": ("F8_E4M3", [2, 32], bytes([0x7F] + [0] * 63)),
          "x.weight_scale": ("U8", [2, 1], bytes([127, 127])),
        },
      ),
      (
        "nan_w_0xff",
        {
          "x.weight": ("F8_E4M3", [2, 32], bytes([0xFF] + [0] * 63)),
          "x.weight_scale": ("U8", [2, 1], bytes([127, 127])),
        },
      ),
      (
        "nan_s_0xff",
        {
          "x.weight": ("F8_E4M3", [2, 32], bytes([0] * 64)),
          "x.weight_scale": ("U8", [2, 1], bytes([127, 255])),
        },
      ),
      (
        "bad_shape",
        {
          "x.weight": ("F8_E4M3", [2, 64], bytes([0] * 128)),
          "x.weight_scale": ("U8", [2, 1], bytes([127, 127])),
        },
      ),
    ):
      bp = self.work_dir / f"bad_mx_{bad_label}.safetensors"
      write_safetensors(bp, bad_dict)
      with self.assertRaises(ValueError, msg=bad_label):
        _pack_prequant_mxfp8(SafetensorsReader(bp), "x.weight", "x.weight_scale", {})

    # 2. MODELOPT_EXP_RE + _pack_modelopt_nvfp4_experts for backbone (with input_scale) & MTP (without input_scale)
    exp_raw: dict[str, tuple[str, list[int], bytes]] = {}
    _add_modelopt_experts(exp_raw, rng, "model.language_model.layers.0.mlp.experts", 4, 64, 32, include_input_scale=True)
    _add_modelopt_experts(exp_raw, rng, "mtp.layers.0.mlp.experts", 4, 64, 32, include_input_scale=False)
    ep = self.work_dir / "exps.safetensors"
    write_safetensors(ep, exp_raw)
    re_ = SafetensorsReader(ep)
    grouped: dict[tuple[str, str], dict[int, dict[str, str]]] = {}
    for k in re_.keys():
      m = MODELOPT_EXP_RE.match(k)
      self.assertIsNotNone(m, f"MODELOPT_EXP_RE failed on {k}")
      assert m is not None
      stem, e_s, proj, kind = m.groups()
      grouped.setdefault((stem, proj), {}).setdefault(int(e_s), {})[kind] = k
    packed_exps: dict[str, tuple[str, list[int], bytes]] = {}
    _pack_modelopt_nvfp4_experts(re_, grouped, 4, packed_exps)
    for pref in ("model.language_model.layers.0.mlp.experts", "mtp.layers.0.mlp.experts"):
      for proj in ("gate_proj", "up_proj", "down_proj"):
        self.assertIn(f"{pref}.{proj}.weight", packed_exps)
        self.assertIn(f"{pref}.{proj}.weight_scale", packed_exps)
        self.assertIn(f"{pref}.{proj}.weight_scale_2", packed_exps)

    # 3. _pack_ple_shard for NVFP4 source (lossless nvfp4 72B/row, mxfp8 132B/row, and negative tests)
    n_rows, row_dim = 128, 128
    ple_f32 = (rng.standard_normal((n_rows, row_dim)) * 0.08).astype(np.float32)
    pw_u8, ps_u8, ps2 = quantize_nvfp4_np(ple_f32)
    ple_src_key = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight"
    ple_scl_key = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight_scale"
    ple_src_path = self.work_dir / "ple_nvfp4.safetensors"
    write_safetensors(ple_src_path, {
      ple_src_key: ("U8", list(pw_u8.shape), pw_u8.tobytes()),
      ple_scl_key: ("F8_E4M3", list(ps_u8.shape), ps_u8.tobytes()),
    })
    r_ple = SafetensorsReader(ple_src_path)

    bin_nv = self.work_dir / "ple_out_nvfp4.bin"
    fd_nv = os.open(str(bin_nv), os.O_RDWR | os.O_CREAT | os.O_TRUNC, 0o664)
    try:
      _pack_ple_shard(r_ple, ple_src_key, 0, fd_nv, "nvfp4", n_rows, row_dim, [], ple_scale2=None)
    finally:
      os.close(fd_nv)
    raw_nv = np.frombuffer(bin_nv.read_bytes(), dtype=np.uint8).reshape(n_rows, PLE_ROW_BYTES_BY_FMT["nvfp4"])
    dq_nv_out = decode_ple_rows_f64(raw_nv, fmt="nvfp4", row_dim=row_dim, scale2=ps2)
    dq_nv_ref = dequant_nvfp4(pw_u8, ps_u8, ps2)
    self.assertEqual(float(np.max(np.abs(dq_nv_out - dq_nv_ref))), 0.0)

    bin_mx = self.work_dir / "ple_out_mxfp8.bin"
    fd_mx = os.open(str(bin_mx), os.O_RDWR | os.O_CREAT | os.O_TRUNC, 0o664)
    cos_ple: list[float] = []
    try:
      _pack_ple_shard(r_ple, ple_src_key, 0, fd_mx, "mxfp8", n_rows, row_dim, cos_ple, ple_scale2=ps2)
    finally:
      os.close(fd_mx)
    raw_mx = np.frombuffer(bin_mx.read_bytes(), dtype=np.uint8).reshape(n_rows, PLE_ROW_BYTES_BY_FMT["mxfp8"])
    dq_mx_out = decode_ple_rows_f64(raw_mx, fmt="mxfp8", row_dim=row_dim)
    self.assertGreater(_cos_sim(dq_mx_out, dq_nv_ref), 0.999)

    bad_ps = ps_u8.copy()
    bad_ps[0, 0] = 0x7F
    bad_ple_path = self.work_dir / "ple_bad_scale.safetensors"
    write_safetensors(bad_ple_path, {
      ple_src_key: ("U8", list(pw_u8.shape), pw_u8.tobytes()),
      ple_scl_key: ("F8_E4M3", list(bad_ps.shape), bad_ps.tobytes()),
    })
    with self.assertRaises(ValueError):
      fd_bad = os.open(str(self.work_dir / "ple_bad.bin"), os.O_RDWR | os.O_CREAT | os.O_TRUNC, 0o664)
      try:
        _pack_ple_shard(SafetensorsReader(bad_ple_path), ple_src_key, 0, fd_bad, "nvfp4", n_rows, row_dim, [])
      finally:
        os.close(fd_bad)

    bf16_ple_path = self.work_dir / "ple_bf16.safetensors"
    write_safetensors(bf16_ple_path, {ple_src_key: _bf16_entry(ple_f32)})
    with self.assertRaises(ValueError):
      fd_bad2 = os.open(str(self.work_dir / "ple_bad2.bin"), os.O_RDWR | os.O_CREAT | os.O_TRUNC, 0o664)
      try:
        _pack_ple_shard(SafetensorsReader(bf16_ple_path), ple_src_key, 0, fd_bad2, "nvfp4", n_rows, row_dim, [])
      finally:
        os.close(fd_bad2)

    # 4. _dequantize_visual_tensors_to_bf16 + Qwen4VisionModel.from_packed_dir + _pack_hf_shard(skip_vision=False)
    vis_dir = self.work_dir / "vis_packed"
    vis_dir.mkdir(parents=True, exist_ok=True)
    vh, vi, vo = 128, 256, 128
    vis_cfg = {
      "vision_config": {
        "depth": 1, "hidden_size": vh, "intermediate_size": vi, "num_heads": 4,
        "patch_size": 16, "spatial_merge_size": 2, "temporal_patch_size": 2,
        "in_channels": 3, "num_position_embeddings": 4, "out_hidden_size": vo,
      },
    }
    (vis_dir / "config.json").write_text(json.dumps(vis_cfg), encoding="utf-8")
    vis_raw: dict[str, tuple[str, list[int], bytes]] = {
      "model.visual.patch_embed.proj.weight": _bf16_entry((rng.standard_normal((vh, 3, 2, 16, 16)) * 0.02).astype(np.float32)),
      "model.visual.patch_embed.proj.bias": _bf16_entry((rng.standard_normal((vh,)) * 0.01).astype(np.float32)),
      "model.visual.pos_embed.weight": _bf16_entry((rng.standard_normal((4, vh)) * 0.02).astype(np.float32)),
      "model.visual.blocks.0.norm1.weight": _bf16_entry(np.ones((vh,), dtype=np.float32)),
      "model.visual.blocks.0.norm1.bias": _bf16_entry(np.zeros((vh,), dtype=np.float32)),
      "model.visual.blocks.0.norm2.weight": _bf16_entry(np.ones((vh,), dtype=np.float32)),
      "model.visual.blocks.0.norm2.bias": _bf16_entry(np.zeros((vh,), dtype=np.float32)),
      "model.visual.blocks.0.attn.qkv.bias": _bf16_entry(np.zeros((3 * vh,), dtype=np.float32)),
      "model.visual.blocks.0.attn.proj.bias": _bf16_entry(np.zeros((vh,), dtype=np.float32)),
      "model.visual.blocks.0.mlp.linear_fc1.bias": _bf16_entry(np.zeros((vi,), dtype=np.float32)),
      "model.visual.blocks.0.mlp.linear_fc2.bias": _bf16_entry(np.zeros((vh,), dtype=np.float32)),
      "model.visual.merger.norm.weight": _bf16_entry(np.ones((vh,), dtype=np.float32)),
      "model.visual.merger.norm.bias": _bf16_entry(np.zeros((vh,), dtype=np.float32)),
      "model.visual.merger.linear_fc1.bias": _bf16_entry(np.zeros((4 * vh,), dtype=np.float32)),
      "model.visual.merger.linear_fc2.bias": _bf16_entry(np.zeros((vo,), dtype=np.float32)),
    }
    expected_bf16: dict[str, bytes] = {}
    for stem, shp in (
      ("model.visual.blocks.0.attn.qkv", (3 * vh, vh)),
      ("model.visual.blocks.0.attn.proj", (vh, vh)),
    ):
      ents, dq = _mxfp8_entries(rng, stem, shp)
      vis_raw.update(ents)
      expected_bf16[f"{stem}.weight"] = f32_to_bf16_u16(dq).tobytes()
    for stem, shp in (
      ("model.visual.blocks.0.mlp.linear_fc1", (vi, vh)),
      ("model.visual.blocks.0.mlp.linear_fc2", (vh, vi)),
      ("model.visual.merger.linear_fc1", (4 * vh, 4 * vh)),
      ("model.visual.merger.linear_fc2", (vo, 4 * vh)),
    ):
      ents, dq = _nvfp4_entries(rng, stem, shp, include_input_scale=True)
      vis_raw.update(ents)
      expected_bf16[f"{stem}.weight"] = f32_to_bf16_u16(dq).tobytes()

    vis_bf16 = _dequantize_visual_tensors_to_bf16(vis_raw)
    self.assertFalse(any(k.endswith((".weight_scale", ".weight_scale_2", ".input_scale")) for k in vis_bf16))
    for k, exp_bytes in expected_bf16.items():
      self.assertEqual(vis_bf16[k][0], "BF16")
      self.assertEqual(vis_bf16[k][2], exp_bytes, f"Visual BF16 mismatch for {k}")

    # Verify orphan scale rejection
    bad_vis = dict(vis_raw)
    bad_vis["model.visual.orphan.weight_scale"] = ("U8", [1, 1], b"\x7f")
    with self.assertRaises(ValueError):
      _dequantize_visual_tensors_to_bf16(bad_vis)

    # Verify _pack_hf_shard(skip_vision=False) also dequantizes visual tensors cleanly.
    vis_sh_path = self.work_dir / "vis_shard.safetensors"
    write_safetensors(vis_sh_path, vis_raw)
    vis_from_sh, _, _, _, _ = _pack_hf_shard(
      SafetensorsReader(vis_sh_path), None, {"ple_meta": {}, "cos": {}},
      ple_fmt="nvfp4", rows_per_shard=n_rows, row_dim=row_dim,
      num_experts=4, expert_fmt="nvfp4", mx_set=set(), skip_vision=False,
    )
    self.assertEqual(sorted(vis_from_sh.keys()), sorted(vis_bf16.keys()))
    write_safetensors(vis_dir / "visual.safetensors", vis_from_sh)
    vm = Qwen4VisionModel.from_packed_dir(vis_dir, device="CUDA")
    self.assertEqual(vm.cfg.depth, 1)
    self.assertEqual(vm.cfg.hidden_size, vh)

  def test_04_end_to_end_fp4_local_pack_load_and_graph_parity(self):
    rng = np.random.default_rng(404)
    D = 2048
    hc = 4
    hc_lr = 256
    I_hc = hc * D
    n_heads, n_kv, hd, rope_dim = 16, 2, 256, 64
    idx_nh, idx_hd = 4, 128
    h_k, h_v = 16, 32
    v_dim = h_v * 128
    conv_dim = h_k * 128 * 2 + v_dim
    E, moe_inter, sh_inter = 16, 512, 512
    vocab, eos_id = 2048, 2047
    ple_sizes = [64] * 16
    ple_rows = sum(ple_sizes)
    ple_offsets = [i * 64 for i in range(16)]
    ple_mults = [1000003, 2000003, 3000017]
    ple_row_dim = 128

    raw_dir = self.work_dir / "fp4_local_raw"
    packed_dir = self.work_dir / "fp4_local_packed"
    raw_dir.mkdir(parents=True, exist_ok=True)
    packed_dir.mkdir(parents=True, exist_ok=True)

    # Shard 1: layers 0..3 + PLE shard_0 (NO weight_scale_2 here to test cross-shard ordering!)
    sh1: dict[str, tuple[str, list[int], bytes]] = {}
    for i in range(4):
      p = f"model.language_model.layers.{i}"
      for hcn in ("attn_hyper_connection", "mlp_hyper_connection"):
        sh1[f"{p}.{hcn}.hc_norm.weight"] = _f32_entry((rng.standard_normal((I_hc,)) * 0.05).astype(np.float32))
        sh1[f"{p}.{hcn}.input_mix_weight_down.weight"] = _bf16_entry((rng.standard_normal((hc_lr, I_hc)) * 0.03).astype(np.float32))
        sh1[f"{p}.{hcn}.input_mix_weight_up.weight"] = _bf16_entry((rng.standard_normal((I_hc, hc_lr)) * 0.03).astype(np.float32))
        sh1[f"{p}.{hcn}.block_inject_weight.weight"] = _bf16_entry((rng.standard_normal((hc, I_hc)) * 0.03).astype(np.float32))

      if i < 3:
        for nm, shp, std in (
          ("in_proj_qkv", (conv_dim, D), 0.03),
          ("in_proj_z", (v_dim, D), 0.03),
          ("in_proj_b", (h_v, D), 0.1),
          ("in_proj_a", (h_v, D), 0.1),
          ("out_proj", (D, v_dim), 0.03),
        ):
          ents, _ = _mxfp8_entries(rng, f"{p}.linear_attn.{nm}", shp, std=std)
          sh1.update(ents)
        sh1[f"{p}.linear_attn.conv1d.weight"] = _bf16_entry((rng.standard_normal((conv_dim, 1, 4)) * 0.1).astype(np.float32))
        sh1[f"{p}.linear_attn.A_log"] = _bf16_entry(rng.uniform(-3.0, -0.5, (h_v,)).astype(np.float32))
        sh1[f"{p}.linear_attn.dt_bias"] = _bf16_entry(rng.uniform(-0.5, 0.5, (h_v,)).astype(np.float32))
        sh1[f"{p}.linear_attn.norm.weight"] = _bf16_entry((rng.standard_normal((128,)) * 0.05 + 1.0).astype(np.float32))
      else:
        for nm, shp in (
          ("q_proj", (n_heads * 2 * hd, D)),
          ("k_proj", (n_kv * hd, D)),
          ("v_proj", (n_kv * hd, D)),
          ("o_proj", (D, n_heads * hd)),
          ("indexer.index_qk_proj", ((idx_nh + 1) * idx_hd, D)),
        ):
          ents, _ = _mxfp8_entries(rng, f"{p}.self_attn.{nm}", shp, std=0.03)
          sh1.update(ents)
        sh1[f"{p}.self_attn.q_norm.weight"] = _bf16_entry((rng.standard_normal((hd,)) * 0.05).astype(np.float32))
        sh1[f"{p}.self_attn.k_norm.weight"] = _bf16_entry((rng.standard_normal((hd,)) * 0.05).astype(np.float32))
        sh1[f"{p}.self_attn.indexer.q_layernorm.weight"] = _bf16_entry((rng.standard_normal((idx_hd,)) * 0.05).astype(np.float32))
        sh1[f"{p}.self_attn.indexer.k_layernorm.weight"] = _bf16_entry((rng.standard_normal((idx_hd,)) * 0.05).astype(np.float32))

      if i == 1:
        sh1[f"{p}.ple.key_proj.weight"] = _bf16_entry((rng.standard_normal((I_hc, D)) * 0.03).astype(np.float32))
        sh1[f"{p}.ple.value_proj.weight"] = _bf16_entry((rng.standard_normal((D, D)) * 0.03).astype(np.float32))
        sh1[f"{p}.ple.norm_key.weight"] = _f32_entry((rng.standard_normal((I_hc,)) * 0.05).astype(np.float32))
        sh1[f"{p}.ple.norm_query.weight"] = _f32_entry((rng.standard_normal((I_hc,)) * 0.05).astype(np.float32))
        sh1[f"{p}.ple.norm_conv.weight"] = _f32_entry((rng.standard_normal((I_hc,)) * 0.05).astype(np.float32))
        sh1[f"{p}.ple.conv1d.weight"] = _bf16_entry((rng.standard_normal((I_hc, 1, 4)) * 0.1).astype(np.float32))
        sh1[f"{p}.ple.ple_embedding.layer_multipliers"] = _i64_entry(ple_mults)
        sh1[f"{p}.ple.ple_embedding.ngram_heads_offsets"] = _i64_entry(ple_offsets)
        sh1[f"{p}.ple.ple_embedding.ngram_heads_vocab_sizes"] = _i64_entry(ple_sizes)
        ple_f32 = (rng.standard_normal((ple_rows, ple_row_dim)) * 0.08).astype(np.float32)
        pw_u8, ps_u8, ple_s2 = quantize_nvfp4_np(ple_f32)
        sh1[f"{p}.ple.ple_embedding.ngram_embedding.shard_0.weight"] = ("U8", list(pw_u8.shape), pw_u8.tobytes())
        sh1[f"{p}.ple.ple_embedding.ngram_embedding.shard_0.weight_scale"] = ("F8_E4M3", list(ps_u8.shape), ps_u8.tobytes())

      sh1[f"{p}.mlp.gate.weight"] = _bf16_entry((rng.standard_normal((E, D)) * 0.05).astype(np.float32))
      sh1[f"{p}.mlp.shared_expert_gate.weight"] = _bf16_entry((rng.standard_normal((1, D)) * 0.05).astype(np.float32))
      for nm, shp in (("gate_proj", (sh_inter, D)), ("up_proj", (sh_inter, D)), ("down_proj", (D, sh_inter))):
        ents, _ = _mxfp8_entries(rng, f"{p}.mlp.shared_expert.{nm}", shp, std=0.03)
        sh1.update(ents)
      _add_modelopt_experts(sh1, rng, f"{p}.mlp.experts", E, D, moe_inter, include_input_scale=True)

    # Shard 2: embed_tokens, final HC, MXFP8 lm_head, PLE weight_scale_2, and 1L MTP (BF16 dense + NVFP4 experts w/o input_scale)
    sh2: dict[str, tuple[str, list[int], bytes]] = {
      "model.language_model.embed_tokens.weight": _bf16_entry((rng.standard_normal((vocab, D)) * 0.05).astype(np.float32)),
      "model.language_model.hyper_connection_mixer.hc_norm.weight": _f32_entry((rng.standard_normal((I_hc,)) * 0.05).astype(np.float32)),
      "model.language_model.hyper_connection_mixer.input_mix_weight_down.weight": _bf16_entry((rng.standard_normal((hc_lr, I_hc)) * 0.03).astype(np.float32)),
      "model.language_model.hyper_connection_mixer.input_mix_weight_up.weight": _bf16_entry((rng.standard_normal((I_hc, hc_lr)) * 0.03).astype(np.float32)),
      PLE_WEIGHT_SCALE_2_KEY: _f32_entry(np.asarray([ple_s2], dtype=np.float32)),
    }
    lm_ents, _ = _mxfp8_entries(rng, "lm_head", (vocab, D), std=0.03)
    sh2.update(lm_ents)

    # MTP block (BF16 dense, NVFP4 experts without input_scale)
    sh2["mtp.fc_embedding.weight"] = _bf16_entry((rng.standard_normal((D, D)) * 0.03).astype(np.float32))
    sh2["mtp.fc_hidden.weight"] = _bf16_entry((rng.standard_normal((D, D)) * 0.03).astype(np.float32))
    sh2["mtp.pre_fc_norm_embedding.weight"] = _bf16_entry((rng.standard_normal((D,)) * 0.05).astype(np.float32))
    sh2["mtp.pre_fc_norm_hidden.weight"] = _bf16_entry((rng.standard_normal((I_hc,)) * 0.05).astype(np.float32))
    sh2["mtp.hyper_connection_mixer.hc_norm.weight"] = _bf16_entry((rng.standard_normal((I_hc,)) * 0.05).astype(np.float32))
    sh2["mtp.hyper_connection_mixer.input_mix_weight_down.weight"] = _bf16_entry((rng.standard_normal((hc_lr, I_hc)) * 0.03).astype(np.float32))
    sh2["mtp.hyper_connection_mixer.input_mix_weight_up.weight"] = _bf16_entry((rng.standard_normal((I_hc, hc_lr)) * 0.03).astype(np.float32))
    mp = "mtp.layers.0"
    for hcn in ("attn_hyper_connection", "mlp_hyper_connection"):
      sh2[f"{mp}.{hcn}.hc_norm.weight"] = _bf16_entry((rng.standard_normal((I_hc,)) * 0.05).astype(np.float32))
      sh2[f"{mp}.{hcn}.input_mix_weight_down.weight"] = _bf16_entry((rng.standard_normal((hc_lr, I_hc)) * 0.03).astype(np.float32))
      sh2[f"{mp}.{hcn}.input_mix_weight_up.weight"] = _bf16_entry((rng.standard_normal((I_hc, hc_lr)) * 0.03).astype(np.float32))
      sh2[f"{mp}.{hcn}.block_inject_weight.weight"] = _bf16_entry((rng.standard_normal((hc, I_hc)) * 0.03).astype(np.float32))
    sh2[f"{mp}.self_attn.q_proj.weight"] = _bf16_entry((rng.standard_normal((n_heads * 2 * hd, D)) * 0.03).astype(np.float32))
    sh2[f"{mp}.self_attn.k_proj.weight"] = _bf16_entry((rng.standard_normal((n_kv * hd, D)) * 0.03).astype(np.float32))
    sh2[f"{mp}.self_attn.v_proj.weight"] = _bf16_entry((rng.standard_normal((n_kv * hd, D)) * 0.03).astype(np.float32))
    sh2[f"{mp}.self_attn.o_proj.weight"] = _bf16_entry((rng.standard_normal((D, n_heads * hd)) * 0.03).astype(np.float32))
    sh2[f"{mp}.self_attn.indexer.index_qk_proj.weight"] = _bf16_entry((rng.standard_normal(((idx_nh + 1) * idx_hd, D)) * 0.03).astype(np.float32))
    sh2[f"{mp}.self_attn.q_norm.weight"] = _bf16_entry((rng.standard_normal((hd,)) * 0.05).astype(np.float32))
    sh2[f"{mp}.self_attn.k_norm.weight"] = _bf16_entry((rng.standard_normal((hd,)) * 0.05).astype(np.float32))
    sh2[f"{mp}.self_attn.indexer.q_layernorm.weight"] = _bf16_entry((rng.standard_normal((idx_hd,)) * 0.05).astype(np.float32))
    sh2[f"{mp}.self_attn.indexer.k_layernorm.weight"] = _bf16_entry((rng.standard_normal((idx_hd,)) * 0.05).astype(np.float32))
    sh2[f"{mp}.mlp.gate.weight"] = _bf16_entry((rng.standard_normal((E, D)) * 0.05).astype(np.float32))
    sh2[f"{mp}.mlp.shared_expert_gate.weight"] = _bf16_entry((rng.standard_normal((1, D)) * 0.05).astype(np.float32))
    sh2[f"{mp}.mlp.shared_expert.gate_proj.weight"] = _bf16_entry((rng.standard_normal((sh_inter, D)) * 0.03).astype(np.float32))
    sh2[f"{mp}.mlp.shared_expert.up_proj.weight"] = _bf16_entry((rng.standard_normal((sh_inter, D)) * 0.03).astype(np.float32))
    sh2[f"{mp}.mlp.shared_expert.down_proj.weight"] = _bf16_entry((rng.standard_normal((D, sh_inter)) * 0.03).astype(np.float32))
    _add_modelopt_experts(sh2, rng, f"{mp}.mlp.experts", E, D, moe_inter, include_input_scale=False)

    sh1_path = raw_dir / "model-00001-of-00002.safetensors"
    sh2_path = raw_dir / "model-00002-of-00002.safetensors"
    write_safetensors(sh1_path, sh1)
    write_safetensors(sh2_path, sh2)

    ple_bin_path = packed_dir / "ple_packed_nvfp4.bin"
    ple_aligned = ((ple_rows * PLE_ROW_BYTES_BY_FMT["nvfp4"] + ALIGN_BYTES - 1) // ALIGN_BYTES) * ALIGN_BYTES
    prog: dict = {"done": {}, "ple_meta": {}, "cos": {"mxfp8_dense": [], "ple": []}}
    ple_fd = os.open(str(ple_bin_path), os.O_RDWR | os.O_CREAT | os.O_TRUNC, 0o664)
    try:
      os.ftruncate(ple_fd, ple_aligned)
      # Pack shard 1 first (NO weight_scale_2 available yet!).
      p1, ple1, exp1, mx1, _ = _pack_hf_shard(
        SafetensorsReader(sh1_path), ple_fd, prog,
        ple_fmt="nvfp4", rows_per_shard=ple_rows, row_dim=ple_row_dim,
        num_experts=E, expert_fmt="nvfp4", mx_set=set(), skip_vision=True,
      )
      self.assertNotIn("scale2", prog["ple_meta"])
      self.assertEqual(ple1, 1)
      self.assertEqual(exp1, 12)
      self.assertGreater(mx1, 0)
      # Pack shard 2 second (captures weight_scale_2, lm_head MXFP8, and MTP).
      p2, ple2, exp2, mx2, _ = _pack_hf_shard(
        SafetensorsReader(sh2_path), ple_fd, prog,
        ple_fmt="nvfp4", rows_per_shard=ple_rows, row_dim=ple_row_dim,
        num_experts=E, expert_fmt="nvfp4", mx_set=set(), skip_vision=True,
      )
      self.assertAlmostEqual(float(prog["ple_meta"]["scale2"]), float(ple_s2), places=9)
      self.assertEqual(ple2, 0)
      self.assertEqual(exp2, 3)  # MTP gate/up/down
      self.assertEqual(mx2, 9)   # lm_head MXFP8 + 5 MTP attn + 3 MTP shared_expert
      os.fsync(ple_fd)
    finally:
      os.close(ple_fd)

    # Also test cross-shard scale2 prefetch path when converting NVFP4 PLE -> MXFP8.
    s2_prefetched = float(SafetensorsReader(sh2_path).read_f32(PLE_WEIGHT_SCALE_2_KEY).reshape(-1)[0])
    ple_mx_bin = self.work_dir / "ple_cross_mxfp8.bin"
    fd_mx = os.open(str(ple_mx_bin), os.O_RDWR | os.O_CREAT | os.O_TRUNC, 0o664)
    try:
      _pack_hf_shard(
        SafetensorsReader(sh1_path), fd_mx,
        {"done": {}, "ple_meta": {"scale2": s2_prefetched}, "cos": {"mxfp8_dense": [], "ple": []}},
        ple_fmt="mxfp8", rows_per_shard=ple_rows, row_dim=ple_row_dim,
        num_experts=E, expert_fmt="nvfp4", mx_set=set(), skip_vision=True,
      )
    finally:
      os.close(fd_mx)
    self.assertEqual(ple_mx_bin.stat().st_size, ple_rows * PLE_ROW_BYTES_BY_FMT["mxfp8"])

    # Finalize packed_dir metadata.
    wm: dict[str, str] = {}
    out1 = packed_dir / "model-00001-of-00002.safetensors"
    out2 = packed_dir / "model-00002-of-00002.safetensors"
    write_safetensors(out1, p1)
    write_safetensors(out2, p2)
    for k in p1:
      wm[k] = out1.name
    for k in p2:
      wm[k] = out2.name
    (packed_dir / "model.safetensors.index.json").write_text(json.dumps({"weight_map": wm}, indent=2), encoding="utf-8")
    (packed_dir / "ple_packed.json").write_text(json.dumps({
      "format": "qwen4_ple_nvfp4_v1",
      "fmt": "nvfp4",
      "bin_file": "ple_packed_nvfp4.bin",
      "row_dim": ple_row_dim,
      "row_bytes": 72,
      "total_rows": ple_rows,
      "flat_offset": 0,
      "eos": eos_id,
      "multipliers": prog["ple_meta"]["multipliers"],
      "offsets": prog["ple_meta"]["offsets"],
      "sizes": prog["ple_meta"]["sizes"],
      "scale2": float(prog["ple_meta"]["scale2"]),
    }, indent=2), encoding="utf-8")
    (packed_dir / "config.json").write_text(json.dumps({
      "model_type": "qwen4_moe",
      "text_config": {
        "hidden_size": D,
        "num_hidden_layers": 4,
        "layer_types": ["linear_attention", "linear_attention", "linear_attention", "full_attention"],
        "hc_count": hc,
        "hc_lowrank": hc_lr,
        "rms_norm_eps": 1e-6,
        "num_attention_heads": n_heads,
        "num_key_value_heads": n_kv,
        "head_dim": hd,
        "partial_rotary_factor": 0.25,
        "rope_theta": 10_000_000.0,
        "indexer_budget": 2048,
        "indexer_compress_ratio": 4,
        "indexer_head_dim": idx_hd,
        "indexer_kv_heads": 1,
        "indexer_n_heads": idx_nh,
        "linear_conv_kernel_dim": 4,
        "linear_key_head_dim": 128,
        "linear_num_key_heads": h_k,
        "linear_num_value_heads": h_v,
        "linear_value_head_dim": 128,
        "num_experts": E,
        "num_experts_per_tok": 8,
        "moe_intermediate_size": moe_inter,
        "shared_expert_intermediate_size": sh_inter,
        "norm_topk_prob": True,
        "ple_layer_ids": [2],
        "ple_conv_kernel_size": 4,
        "ple_embed_dim": D,
        "ngram_size": 3,
        "ple_embedding_dtype": "nvfp4",
        "vocab_size": vocab,
        "eos_token_id": eos_id,
        "split_ngram_parts": 1,
      },
    }, indent=2), encoding="utf-8")

    # Sanity-check packed reader has MXFP8 lm_head & stacked NVFP4 MTP experts.
    pr = ShardedSafetensorsReader(packed_dir)
    self.assertTrue(pr.has("lm_head.weight_scale"))
    self.assertTrue(pr.has("mtp.layers.0.mlp.experts.down_proj.weight_scale_2"))

    prompt1 = [11, 27, 45, 88, 123, 210, 305, 412, 501, 619, 77, 89, 102, 240, 311, 419, 520, 630, 740, 811]
    prompt2 = [77, 99, 145, 256, 333, 444, 555, 666, 777, 888, 12, 34, 56, 78, 90, 101]

    # Load 1: NVMe O_DIRECT NVFP4 PLE + MTP
    m_nvme = load_qwen4_packed(
      packed_dir, max_context=128, ple_cache_mb=8, enable_mtp=True, mtp_k=2,
      use_cuda_graph=True, prefill_chunk_size=16, batch_size=2, ple_resident=False, verbose=False,
    )
    try:
      self.assertIsNotNone(m_nvme.lm_head_mxfp8)
      self.assertIsNone(m_nvme.lm_head_bf16x)
      self.assertIsNotNone(m_nvme.lm_head_draft_nvfp4)
      self.assertEqual(m_nvme.ple_fmt, "nvfp4")
      self.assertEqual(m_nvme.ple_row_bytes, 72)

      # Verify NVFP4 draft LM head matches MXFP8 target LM head closely.
      x_chk = Tensor(np.ascontiguousarray((rng.standard_normal((4, D)) * 0.25).astype(np.float32)), device="CUDA").realize()
      lg_tgt = m_nvme._lm_head(x_chk).realize().numpy()
      lg_drf = m_nvme._draft_lm_head(x_chk).realize().numpy()
      self.assertGreater(_cos_sim(lg_drf, lg_tgt), 0.994)

      # Prefill vs streaming decode check (exact argmax & tight cosine).
      lg_pf = m_nvme.prefill_slot(0, prompt1, reset_slot=True, sync_mtp=True).numpy()[0].copy()
      tok0 = int(np.argmax(lg_pf))
      tok1_b1, lg_step1_nvme = m_nvme.decode_slot_step(0, tok0, return_logits=True)
      assert lg_step1_nvme is not None
      lg_step1_nvme_np = lg_step1_nvme.reshape(-1).copy()

      # MTP verify (M=3) j=0 logit 0-ULP byte-exact parity vs B=1 (M=1).
      m_nvme.reset(batch_size=1)
      m_nvme.prefill_slot(0, prompt1, reset_slot=True, sync_mtp=True)
      m_nvme.seed_mtp_slot(0, tok0)
      assert m_nvme.mtp_v_hyper_x_slots is not None
      bmtp_r, bmtp_d, bmtp_pre, bmtp_post = m_nvme._ensure_batch_mtp_runner(1)
      pos0 = int(m_nvme.seq_positions[0])
      bmtp_r.step(
        bmtp_d, bmtp_pre, bmtp_post,
        m_nvme.mtp_v_hyper_x_slots,
        [0], [pos0], [m_nvme._mtp_slots[0]], [m_nvme._mtp_base_positions[0]],
        [list(m_nvme._mtp_prev_emitted_slots[0])],
        lambda hc: m_nvme._lookup_ple_raw([[int(t) for t in hc[0]]], slot_ids=[0]),
      )
      lg_mtp_j0 = bmtp_r.read_vlogits()[0, 0].copy()
      _assert_byte_exact_f32(self, lg_mtp_j0, lg_step1_nvme_np, "FP4-Local MTP T_v=3 j=0 vs B=1")

      # B=2 batch decode slot 0 logit 0-ULP byte-exact parity vs B=1.
      m_nvme.reset(batch_size=2)
      m_nvme.prefill_slot(0, prompt1, reset_slot=True, sync_mtp=False)
      m_nvme.prefill_slot(1, prompt2, reset_slot=True, sync_mtp=False)
      _, lg_b2 = m_nvme.decode_batch_greedy([tok0, 5], return_logits=True)
      assert lg_b2 is not None
      _assert_byte_exact_f32(self, lg_b2[0].reshape(-1), lg_step1_nvme_np, "FP4-Local B=2[0] vs B=1")

      # Streaming decode vs prefill check on the same prompt.
      m_nvme.reset(batch_size=1)
      for t_in in prompt1:
        _, lg_str = m_nvme.decode_slot_step(0, t_in, return_logits=True)
      assert lg_str is not None
      self.assertGreater(_cos_sim(lg_str.reshape(-1), lg_pf), 0.9998)
      self.assertEqual(int(np.argmax(lg_str)), tok0)

      # Verify NVMe O_DIRECT leaves 0 resident OS page-cache pages.
      self.assertEqual(count_resident_pages(ple_bin_path), 0)
    finally:
      m_nvme.close()
      del m_nvme
      _free_cuda()

    # Load 2: GPU-resident NVFP4 PLE vs NVMe O_DIRECT byte-exact parity.
    m_res = load_qwen4_packed(
      packed_dir, max_context=128, ple_cache_mb=8, enable_mtp=True, mtp_k=2,
      use_cuda_graph=True, prefill_chunk_size=16, batch_size=2, ple_resident=True, verbose=False,
    )
    try:
      assert m_res.ple_storage is not None
      self.assertTrue(m_res.ple_storage.resident_gpu_active)
      lg_pf_res = m_res.prefill_slot(0, prompt1, reset_slot=True, sync_mtp=True).numpy()[0].copy()
      _assert_byte_exact_f32(self, lg_pf_res, lg_pf, "FP4-Local resident vs NVMe prefill logits")
      tok1_res, lg_step1_res = m_res.decode_slot_step(0, tok0, return_logits=True)
      assert lg_step1_res is not None
      self.assertEqual(tok1_res, tok1_b1)
      _assert_byte_exact_f32(self, lg_step1_res.reshape(-1), lg_step1_nvme_np, "FP4-Local resident vs NVMe decode logits")
    finally:
      m_res.close()
      del m_res
      _free_cuda()


if __name__ == "__main__":
  unittest.main()
