"""Comprehensive unit & integration tests for Qwen4 Vision, mRoPE, QSA slot-stride, scatter, and OpenAI HTTP multimodal API."""

from __future__ import annotations

import base64
import http.client
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
import math
import os
from pathlib import Path
import struct
import subprocess
import tempfile
import threading
import unittest
from unittest.mock import patch
import zlib

import numpy as np
from tinygrad import Device, Tensor, dtypes

from cuda_kernels_qwen4 import (
  build_qsa_prep_cache_fused_src,
  build_qsa_update_idx_blks_src,
  cuda_qsa_prep_and_cache_update_fused,
  cuda_qsa_prep_and_cache_update_fused_nvfp4,
  cuda_qsa_update_idx_blocks,
)
from encoding_qwen4 import IMAGE_PAD, IM_END, IM_START, THINK_C, THINK_O, TOOL_CALL_C, TOOL_CALL_O, VISION_END, VISION_START
from ple_nvme import count_resident_pages
from pack_qwen4 import pack_vision_only
from safetensors_io import drop_file_cache, write_safetensors
from server_qwen4 import Qwen4ServerEngine, create_http_server
from test_batch_multiway_qwen4 import _build_synthetic_4l
from tokenizer_qwen4 import Qwen4Tokenizer
import vision_qwen4 as vq
from vision_qwen4 import (
  Qwen4ImageProcessorConfig,
  Qwen4VisionConfig,
  Qwen4VisionModel,
  VisionBlockWeights,
  compute_interleaved_mrope_cos_sin,
  compute_rope_index,
  decode_image_bytes,
  expand_image_pad_ids,
  extract_visuals_from_messages,
  get_vision_kernel_sources,
  load_image_rgb,
  preprocess_images,
  resize_bicubic_rgb,
  smart_resize,
)

REPO_ROOT = Path(__file__).resolve().parent
SPILL_RE_STORE = "bytes spill stores"


def _cos_sim(a: np.ndarray, b: np.ndarray) -> float:
  af = a.astype(np.float64).reshape(-1)
  bf = b.astype(np.float64).reshape(-1)
  return float(np.dot(af, bf) / (np.linalg.norm(af) * np.linalg.norm(bf) + 1e-18))


def _make_png(w: int, h: int, color_type: int, rows: list[bytes], plte: bytes | None = None, trns: bytes | None = None) -> bytes:
  def _chunk(tag: bytes, data: bytes) -> bytes:
    return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

  ihdr = struct.pack(">IIBBBBB", w, h, 8, color_type, 0, 0, 0)
  raw = b"".join(b"\x00" + r for r in rows)
  parts = [b"\x89PNG\r\n\x1a\n", _chunk(b"IHDR", ihdr)]
  if plte is not None:
    parts.append(_chunk(b"PLTE", plte))
  if trns is not None:
    parts.append(_chunk(b"tRNS", trns))
  parts.append(_chunk(b"IDAT", zlib.compress(raw)))
  parts.append(_chunk(b"IEND", b""))
  return b"".join(parts)


def _make_bmp_24(rgb: np.ndarray, top_down: bool = False) -> bytes:
  h, w, _ = rgb.shape
  stride = ((w * 3 + 3) // 4) * 4
  pad = stride - w * 3
  rows = []
  order = range(h) if top_down else range(h - 1, -1, -1)
  for y in order:
    bgr = rgb[y, :, ::-1].tobytes()
    rows.append(bgr + (b"\x00" * pad))
  pix = b"".join(rows)
  file_hdr = struct.pack("<2sIHHI", b"BM", 54 + len(pix), 0, 0, 54)
  dib_hdr = struct.pack("<IiiHHIIiiII", 40, w, -h if top_down else h, 1, 24, 0, len(pix), 2835, 2835, 0, 0)
  return file_hdr + dib_hdr + pix


def _make_ppm(rgb: np.ndarray) -> bytes:
  h, w, _ = rgb.shape
  return f"P6\n{w} {h}\n255\n".encode("ascii") + rgb.tobytes()


def _system_pil_available() -> bool:
  if not Path("/usr/bin/python3").is_file():
    return False
  p = subprocess.run(["/usr/bin/python3", "-c", "import PIL.Image"], capture_output=True, check=False)
  return p.returncode == 0


def _build_synthetic_vision_tokenizer(vocab_size: int = 1024) -> Qwen4Tokenizer:
  ranks: dict[bytes, int] = {bytes([b]): b for b in range(256)}
  for tid in range(256, 990):
    ranks[f"t{tid}".encode("ascii")] = tid
  special_list = [
    "<|endoftext|>",
    IM_START,
    IM_END,
    THINK_O,
    THINK_C,
    TOOL_CALL_O,
    TOOL_CALL_C,
    VISION_START,
    VISION_END,
    IMAGE_PAD,
  ]
  specials = {tag: 990 + i for i, tag in enumerate(special_list)}
  for tid in range(990 + len(special_list), vocab_size):
    specials[f"<|reserved_{tid}|>"] = tid
  return Qwen4Tokenizer(
    ranks,
    specials,
    eos_id=specials["<|endoftext|>"],
    eot_id=specials[IM_END],
    pad_id=specials["<|endoftext|>"],
  )


def _build_synthetic_vision_model(
  seed: int = 707,
  depth: int = 2,
  out_hidden_size: int = 256,
  device: str = "CUDA",
) -> tuple[Qwen4VisionModel, dict[str, np.ndarray]]:
  rng = np.random.default_rng(seed)
  vcfg = Qwen4VisionConfig(
    depth=depth,
    hidden_size=1152,
    intermediate_size=4304,
    num_heads=16,
    patch_size=16,
    spatial_merge_size=2,
    temporal_patch_size=2,
    in_channels=3,
    num_position_embeddings=2304,
    out_hidden_size=out_hidden_size,
  )
  pcfg = Qwen4ImageProcessorConfig(min_pixels=32 * 32, max_pixels=512 * 512)
  raw_np: dict[str, np.ndarray] = {}

  def _bf16_pair(key: str, shape: tuple[int, ...], std: float = 0.02) -> tuple[Tensor, Tensor]:
    w = (rng.standard_normal(shape) * std).astype(np.float32)
    u32 = w.view(np.uint32)
    u16 = ((u32 + np.uint32(0x7FFF) + ((u32 >> np.uint32(16)) & np.uint32(1))) >> np.uint32(16)).astype(np.uint16)
    f_exact = (u16.astype(np.uint32) << np.uint32(16)).view(np.float32)
    raw_np[key] = f_exact.astype(np.float64)
    if len(shape) == 2:
      t = Tensor(np.ascontiguousarray(u16.T), dtype=dtypes.uint16, device=device).bitcast(dtypes.bfloat16).realize()
    else:
      t = Tensor(u16, dtype=dtypes.uint16, device=device).bitcast(dtypes.bfloat16).realize()
    return t, Tensor(f_exact, dtype=dtypes.float32, device=device).realize()

  def _f32_arr(key: str, shape: tuple[int, ...], val_ones: bool = False) -> Tensor:
    arr = (np.ones(shape, dtype=np.float32) if val_ones else (rng.standard_normal(shape) * 0.02).astype(np.float32))
    raw_np[key] = arr.astype(np.float64)
    return Tensor(arr, dtype=dtypes.float32, device=device).realize()

  patch_w_raw = (rng.standard_normal((1152, 1536)) * 0.02).astype(np.float32)
  u32 = patch_w_raw.view(np.uint32)
  u16 = ((u32 + np.uint32(0x7FFF) + ((u32 >> np.uint32(16)) & np.uint32(1))) >> np.uint32(16)).astype(np.uint16)
  raw_np["patch_w"] = (u16.astype(np.uint32) << np.uint32(16)).view(np.float32).astype(np.float64)
  patch_w_t = Tensor(np.ascontiguousarray(u16.T), dtype=dtypes.uint16, device=device).bitcast(dtypes.bfloat16).realize()
  _, patch_b = _bf16_pair("patch_b", (1152,), std=0.01)

  pe_f32 = (rng.standard_normal((2304, 1152)) * 0.02).astype(np.float32)
  raw_np["pos_embed"] = pe_f32.astype(np.float64)

  blocks: list[VisionBlockWeights] = []
  for i in range(depth):
    p = f"b{i}"
    n1w = _f32_arr(f"{p}.n1w", (1152,), val_ones=True)
    n1b = _f32_arr(f"{p}.n1b", (1152,))
    qkvw, _ = _bf16_pair(f"{p}.qkvw", (3456, 1152), std=0.02)
    _, qkvb = _bf16_pair(f"{p}.qkvb", (3456,), std=0.01)
    projw, _ = _bf16_pair(f"{p}.projw", (1152, 1152), std=0.02)
    _, projb = _bf16_pair(f"{p}.projb", (1152,), std=0.01)
    n2w = _f32_arr(f"{p}.n2w", (1152,), val_ones=True)
    n2b = _f32_arr(f"{p}.n2b", (1152,))
    fc1w, _ = _bf16_pair(f"{p}.fc1w", (4304, 1152), std=0.02)
    _, fc1b = _bf16_pair(f"{p}.fc1b", (4304,), std=0.01)
    fc2w, _ = _bf16_pair(f"{p}.fc2w", (1152, 4304), std=0.02)
    _, fc2b = _bf16_pair(f"{p}.fc2b", (1152,), std=0.01)
    blocks.append(VisionBlockWeights(
      norm1_w=n1w, norm1_b=n1b, qkv_w_t=qkvw, qkv_b=qkvb, proj_w_t=projw, proj_b=projb,
      norm2_w=n2w, norm2_b=n2b, fc1_w_t=fc1w, fc1_b=fc1b, fc2_w_t=fc2w, fc2_b=fc2b,
    ))

  mnw = _f32_arr("mnw", (1152,), val_ones=True)
  mnb = _f32_arr("mnb", (1152,))
  mfc1w, _ = _bf16_pair("mfc1w", (4608, 4608), std=0.015)
  _, mfc1b = _bf16_pair("mfc1b", (4608,), std=0.01)
  mfc2w, _ = _bf16_pair("mfc2w", (out_hidden_size, 4608), std=0.015)
  _, mfc2b = _bf16_pair("mfc2b", (out_hidden_size,), std=0.01)

  vm = Qwen4VisionModel(
    vcfg, pcfg,
    patch_proj_w_t=patch_w_t, patch_proj_b=patch_b, pos_embed_f32=pe_f32,
    blocks=blocks,
    merger_norm_w=mnw, merger_norm_b=mnb,
    merger_fc1_w_t=mfc1w, merger_fc1_b=mfc1b,
    merger_fc2_w_t=mfc2w, merger_fc2_b=mfc2b,
    device=device,
  )
  return vm, raw_np


def _vit_fp64_reference(
  pv: np.ndarray,
  grid_thw: np.ndarray,
  raw_np: dict[str, np.ndarray],
  depth: int,
) -> np.ndarray:
  def _ln(x: np.ndarray, w: np.ndarray, b: np.ndarray) -> np.ndarray:
    m = np.mean(x, axis=-1, keepdims=True)
    d = x - m
    v = np.mean(d * d, axis=-1, keepdims=True)
    return (d / np.sqrt(v + 1e-6)) * w + b

  def _gelu_t(x: np.ndarray) -> np.ndarray:
    return 0.5 * x * (1.0 + np.tanh(math.sqrt(2.0 / math.pi) * (x + 0.044715 * x**3)))

  v_erf = np.vectorize(math.erf)

  def _gelu_e(x: np.ndarray) -> np.ndarray:
    return 0.5 * x * (1.0 + v_erf(x / math.sqrt(2.0)))

  def _rhalf(z: np.ndarray) -> np.ndarray:
    return np.concatenate([-z[..., 36:], z[..., :36]], axis=-1)

  idx_p, wt_p = vq._vision_pos_embed_indices_and_weights(grid_thw, 48, 2)
  cos_r, sin_r = vq._vision_rotary_cos_sin(grid_thw, 2, 72, 10000.0)
  c64 = cos_r[:, None, :].astype(np.float64)
  s64 = sin_r[:, None, :].astype(np.float64)

  x = pv.astype(np.float64) @ raw_np["patch_w"].T + raw_np["patch_b"]
  x = x + np.sum(raw_np["pos_embed"][idx_p] * wt_p[:, :, None], axis=1)

  cu = [0]
  for t_g, h_g, w_g in grid_thw.tolist():
    for _ in range(int(t_g)):
      cu.append(cu[-1] + int(h_g) * int(w_g))

  n_tok = int(pv.shape[0])
  for i in range(depth):
    p = f"b{i}"
    h1 = _ln(x, raw_np[f"{p}.n1w"], raw_np[f"{p}.n1b"])
    qkv = (h1 @ raw_np[f"{p}.qkvw"].T + raw_np[f"{p}.qkvb"]).reshape(n_tok, 3, 16, 72)
    qr = qkv[:, 0] * c64 + _rhalf(qkv[:, 0]) * s64
    kr = qkv[:, 1] * c64 + _rhalf(qkv[:, 1]) * s64
    vr = qkv[:, 2]
    ao = np.zeros((n_tok, 16, 72), dtype=np.float64)
    for a, b in zip(cu[:-1], cu[1:]):
      qh = qr[a:b].transpose(1, 0, 2)
      kh = kr[a:b].transpose(1, 0, 2)
      vh = vr[a:b].transpose(1, 0, 2)
      sc = np.matmul(qh, kh.transpose(0, 2, 1)) / math.sqrt(72.0)
      sc -= np.max(sc, axis=-1, keepdims=True)
      pr = np.exp(sc)
      pr /= np.sum(pr, axis=-1, keepdims=True)
      ao[a:b] = np.matmul(pr, vh).transpose(1, 0, 2)
    x = x + (ao.reshape(n_tok, 1152) @ raw_np[f"{p}.projw"].T + raw_np[f"{p}.projb"])
    h2 = _ln(x, raw_np[f"{p}.n2w"], raw_np[f"{p}.n2b"])
    fc1 = h2 @ raw_np[f"{p}.fc1w"].T + raw_np[f"{p}.fc1b"]
    x = x + (_gelu_t(fc1) @ raw_np[f"{p}.fc2w"].T + raw_np[f"{p}.fc2b"])

  m = _ln(x, raw_np["mnw"], raw_np["mnb"]).reshape(-1, 4608)
  m = _gelu_e(m @ raw_np["mfc1w"].T + raw_np["mfc1b"])
  return m @ raw_np["mfc2w"].T + raw_np["mfc2b"]


class TestVisionPack(unittest.TestCase):
  def test_append_checkpoint_vision_config_to_gguf(self):
    scratch_root = Path(__file__).resolve().parent / ".test_scratch"
    scratch_root.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=scratch_root) as directory, patch.dict(os.environ, QWEN4_CHECKPOINT_DIR=directory):
      source = Path(directory)
      packed = source / "packed"
      packed.mkdir()
      config = packed / "config.json"
      gguf = {"text_config": {"hidden_size": 16}, "model_type": "qwen4_moe"}
      config.write_text(json.dumps(gguf))
      vision = {"depth": 2, "out_hidden_size": 16}
      hf_config = source / "config.json"
      hf_config.write_text(json.dumps({"vision_config": {"out_hidden_size": 32}}))
      with self.assertRaisesRegex(ValueError, "out_hidden_size"):
        pack_vision_only(packed)
      self.assertEqual(json.loads(config.read_text()), gguf)
      hf_config.write_text(json.dumps({"text_config": {"hf_only": True}, "vision_config": vision}))
      for name in ("preprocessor_config.json", "processor_config.json"):
        (source / name).write_text("{}")
      weight = "model.visual.pos_embed.weight"
      shard = "vision.safetensors"
      index = source / "model.safetensors.index.json"
      index.write_text(json.dumps({"weight_map": {}}))
      with self.assertRaisesRegex(RuntimeError, "No model.visual"):
        pack_vision_only(packed)
      self.assertEqual(json.loads(config.read_text()), gguf)
      index.write_text(json.dumps({"weight_map": {weight: shard}}))
      write_safetensors(source / shard, {weight: ("U8", [1], b"x")})
      unrelated = packed / "config.json.tmp"
      unrelated.write_bytes(b"keep")
      config.chmod(0o640)
      before = set(packed.iterdir())
      with patch("pack_qwen4.json.dump", side_effect=OSError("write failed")), self.assertRaisesRegex(OSError, "write failed"):
        pack_vision_only(packed)
      self.assertEqual(set(packed.iterdir()), before | {packed / "visual.safetensors"})
      self.assertEqual(json.loads(config.read_text()), gguf)
      self.assertEqual(pack_vision_only(packed)["visual_tensors"], 1)
      self.assertEqual(unrelated.read_bytes(), b"keep")
      self.assertEqual(config.stat().st_mode & 0o777, 0o640)
      self.assertEqual(json.loads(config.read_text()), {**gguf, "vision_config": vision})
      hf_config.unlink()
      self.assertEqual(pack_vision_only(packed)["visual_tensors"], 1)


class TestVisionDecodersAndPreproc(unittest.TestCase):
  def test_01_png_all_modes_bmp_ppm_and_malformed(self):
    # 1. PNG RGB, RGBA (composited on white), L, LA, indexed P + tRNS
    png_rgb = _make_png(2, 2, 2, [bytes([10, 20, 30, 40, 50, 60]), bytes([70, 80, 90, 100, 110, 120])])
    arr_rgb = decode_image_bytes(png_rgb)
    self.assertEqual(arr_rgb.shape, (2, 2, 3))
    self.assertEqual(arr_rgb[0, 0].tolist(), [10, 20, 30])
    self.assertEqual(arr_rgb[1, 1].tolist(), [100, 110, 120])

    png_rgba = _make_png(
      2, 2, 6,
      [bytes([10, 20, 30, 0, 10, 20, 30, 128]), bytes([10, 20, 30, 255, 0, 100, 200, 77])],
    )
    arr_rgba = decode_image_bytes(png_rgba)
    self.assertEqual(arr_rgba[0, 0].tolist(), [255, 255, 255])
    self.assertEqual(arr_rgba[0, 1].tolist(), [132, 137, 142])
    self.assertEqual(arr_rgba[1, 0].tolist(), [10, 20, 30])
    self.assertEqual(arr_rgba[1, 1].tolist(), [178, 208, 238])

    png_l = _make_png(2, 1, 0, [bytes([42, 200])])
    self.assertEqual(decode_image_bytes(png_l).tolist(), [[[42, 42, 42], [200, 200, 200]]])

    png_la = _make_png(2, 1, 4, [bytes([0, 0, 0, 255])])
    self.assertEqual(decode_image_bytes(png_la).tolist(), [[[255, 255, 255], [0, 0, 0]]])

    png_p = _make_png(
      2, 2, 3,
      [bytes([0, 1]), bytes([2, 0])],
      plte=bytes([255, 0, 0, 0, 255, 0, 0, 0, 255]),
      trns=bytes([128, 255, 0]),
    )
    arr_p = decode_image_bytes(png_p)
    self.assertEqual(arr_p[0, 0].tolist(), [255, 127, 127])
    self.assertEqual(arr_p[0, 1].tolist(), [0, 255, 0])
    self.assertEqual(arr_p[1, 0].tolist(), [255, 255, 255])

    # Pure-Python PNG fallback must match libpng16 pixel-for-pixel
    for payload in (png_rgb, png_rgba, png_l, png_la, png_p):
      np.testing.assert_array_equal(decode_image_bytes(payload), vq._decode_png_pure_python(payload))

    # 2. BMP & PPM
    samp = np.array([[[255, 0, 0], [0, 255, 0]], [[0, 0, 255], [12, 34, 56]]], dtype=np.uint8)
    np.testing.assert_array_equal(decode_image_bytes(_make_bmp_24(samp, top_down=False)), samp)
    np.testing.assert_array_equal(decode_image_bytes(_make_bmp_24(samp, top_down=True)), samp)
    np.testing.assert_array_equal(decode_image_bytes(_make_ppm(samp)), samp)

    # 3. Malformed PNG / JPEG / WebP / base64 MUST raise ValueError (never exit/abort!)
    for bad in (
      b"",
      b"notanimage",
      b"\x89PNG\r\n\x1a\nbadchunk",
      b"\xff\xd8\xff\xe0badjpeg",
      b"RIFF\x00\x00\x00\x00WEBPbad",
    ):
      with self.assertRaises(ValueError):
        decode_image_bytes(bad)

  def test_02_system_pil_jpeg_webp_and_bicubic_parity(self):
    if not _system_pil_available():
      self.skipTest("/usr/bin/python3 PIL not available for fixture generation")
    script = (
      "import io, json, base64\n"
      "from PIL import Image\n"
      "im = Image.new('RGB', (97, 65))\n"
      "px = [( (x*17 + y*31) % 256, (x*7 + y*13) % 256, (x*29 + y*5) % 256 ) for y in range(65) for x in range(97)]\n"
      "im.putdata(px)\n"
      "b_jpg = io.BytesIO(); im.save(b_jpg, format='JPEG', quality=95)\n"
      "im_jpg = Image.open(io.BytesIO(b_jpg.getvalue())).convert('RGB')\n"
      "b_webp = io.BytesIO(); im.save(b_webp, format='WEBP', lossless=True)\n"
      "im_res = im.resize((64, 64), Image.Resampling.BICUBIC)\n"
      "print(json.dumps({"
      "'jpg_b64': base64.b64encode(b_jpg.getvalue()).decode(),"
      "'jpg_rgb': base64.b64encode(im_jpg.tobytes()).decode(),"
      "'webp_b64': base64.b64encode(b_webp.getvalue()).decode(),"
      "'orig_rgb': base64.b64encode(im.tobytes()).decode(),"
      "'res_rgb': base64.b64encode(im_res.tobytes()).decode()"
      "}))\n"
    )
    proc = subprocess.run(["/usr/bin/python3", "-c", script], capture_output=True, text=True, check=True)
    data = json.loads(proc.stdout)
    jpg_bytes = base64.b64decode(data["jpg_b64"])
    jpg_ref = np.frombuffer(base64.b64decode(data["jpg_rgb"]), dtype=np.uint8).reshape(65, 97, 3)
    webp_bytes = base64.b64decode(data["webp_b64"])
    orig_ref = np.frombuffer(base64.b64decode(data["orig_rgb"]), dtype=np.uint8).reshape(65, 97, 3)
    res_ref = np.frombuffer(base64.b64decode(data["res_rgb"]), dtype=np.uint8).reshape(64, 64, 3)

    np.testing.assert_array_equal(decode_image_bytes(jpg_bytes), jpg_ref)
    np.testing.assert_array_equal(decode_image_bytes(webp_bytes), orig_ref)
    res_got = resize_bicubic_rgb(orig_ref, 64, 64)
    self.assertLessEqual(int(np.max(np.abs(res_got.astype(np.int32) - res_ref.astype(np.int32)))), 1)

  def test_03_load_sources_data_uri_http_and_local_guards(self):
    png_rgb = _make_png(2, 2, 2, [bytes([1, 2, 3, 4, 5, 6]), bytes([7, 8, 9, 10, 11, 12])])
    b64 = base64.b64encode(png_rgb).decode("ascii")
    arr = load_image_rgb(f"data:image/png;base64,{b64}")
    self.assertEqual(arr.shape, (2, 2, 3))

    with self.assertRaises(ValueError):
      load_image_rgb("data:text/plain;base64,aGVsbG8=")
    with self.assertRaises(ValueError):
      load_image_rgb("data:image/png;base64,!!!notbase64!!!")

    local_img = REPO_ROOT / f".tmp_test_img_{os.getpid()}.png"
    local_img.write_bytes(png_rgb)
    try:
      np.testing.assert_array_equal(load_image_rgb(str(local_img), allow_local_paths=True), arr)
      np.testing.assert_array_equal(load_image_rgb(f"file://{local_img}", allow_local_paths=True), arr)
      with self.assertRaises(ValueError):
        load_image_rgb(str(local_img), allow_local_paths=False)
      with self.assertRaises(ValueError):
        load_image_rgb(f"file://{local_img}", allow_local_paths=False)
    finally:
      local_img.unlink(missing_ok=True)

    # HTTP fetch via loopback test server
    class _ImgHandler(BaseHTTPRequestHandler):
      def log_message(self, fmt, *args):
        return

      def do_GET(self):
        if self.path == "/ok.png":
          self.send_response(200)
          self.send_header("Content-Type", "image/png")
          self.send_header("Content-Length", str(len(png_rgb)))
          self.end_headers()
          self.wfile.write(png_rgb)
        else:
          self.send_response(404)
          self.end_headers()

    httpd = HTTPServer(("127.0.0.1", 0), _ImgHandler)
    th = threading.Thread(target=httpd.serve_forever, daemon=True)
    th.start()
    try:
      port = httpd.server_address[1]
      fetched = load_image_rgb(f"http://127.0.0.1:{port}/ok.png")
      np.testing.assert_array_equal(fetched, arr)
      with self.assertRaises(ValueError):
        load_image_rgb(f"http://127.0.0.1:{port}/missing.png")
    finally:
      httpd.shutdown()
      httpd.server_close()

  def test_04_smart_resize_and_patchify_layout(self):
    self.assertEqual(smart_resize(256, 256, factor=32, min_pixels=65536, max_pixels=16777216), (256, 256))
    self.assertEqual(smart_resize(2048, 968, factor=32, min_pixels=65536, max_pixels=16777216), (2048, 960))
    rh, rw = smart_resize(64, 64, factor=32, min_pixels=65536, max_pixels=16777216)
    self.assertEqual((rh % 32, rw % 32), (0, 0))
    self.assertGreaterEqual(rh * rw, 65536)
    with self.assertRaises(ValueError):
      smart_resize(10, 5000, factor=32)

    # Exact patch permutation check on 64x64 image (grid 4x4 -> 2x2 merge blocks)
    rng = np.random.default_rng(123)
    img = rng.integers(0, 256, size=(64, 64, 3), dtype=np.uint8)
    pcfg = Qwen4ImageProcessorConfig(min_pixels=64 * 64, max_pixels=128 * 128, patch_size=16, merge_size=2, temporal_patch_size=2)
    pv, grid = preprocess_images([img], pcfg)
    self.assertEqual(grid.tolist(), [[1, 4, 4]])
    self.assertEqual(pv.shape, (16, 1536))
    x_norm = (img.astype(np.float32) / 255.0 - 0.5) / 0.5  # (64, 64, 3)
    # Patch 1 belongs to (bh=0, bw=0, mh=0, mw=1) -> rows [0:16], cols [16:32]
    p1 = pv[1].reshape(3, 2, 16, 16)
    np.testing.assert_allclose(p1[:, 0], x_norm[0:16, 16:32].transpose(2, 0, 1), atol=1e-6)
    np.testing.assert_allclose(p1[:, 1], x_norm[0:16, 16:32].transpose(2, 0, 1), atol=1e-6)


class TestVisionModelAndMRoPE(unittest.TestCase):
  def test_05_ptxas_zero_spills_vision_and_qsa_rope_slot_stride(self):
    kernels: dict[str, str] = {}
    kernels.update(get_vision_kernel_sources())
    for rs in (0, 262144 * 64):
      for kv_fmt in ("fp16", "nvfp4"):
        for mode_kw in (
          {"use_slot_id": True},
          {"per_slot_pos": True},
          {"batch_meta": True},
        ):
          t_sz = 4 if mode_kw.get("batch_meta") else 1
          n, s = build_qsa_prep_cache_fused_src(
            t_sz, 16, 2, 256, 64, 4, 128, 262144, 1040, 1e-6,
            kv_format=kv_fmt, rope_slot_stride=rs, **mode_kw,
          )
          kernels[n] = s
      for mode_kw in (
        {"use_slot_id": True},
        {"per_slot_pos": True},
        {"batch_meta": True},
      ):
        t_sz = 4 if mode_kw.get("batch_meta") else 1
        n, s = build_qsa_update_idx_blks_src(
          t_sz, 4, 128, 64, 65536, 1040, 1e-6,
          rope_slot_stride=rs, **mode_kw,
        )
        kernels[n] = s

    scratch = REPO_ROOT / f".ptxas_vis_{os.getpid()}"
    scratch.mkdir(parents=True, exist_ok=True)
    try:
      for kname, ksrc in kernels.items():
        cu = scratch / f"{kname}.cu"
        cubin = scratch / f"{kname}.cubin"
        cu.write_text(ksrc, encoding="utf-8")
        proc = subprocess.run(
          ["nvcc", "-cubin", "-arch=sm_121a", "--ptxas-options=-v", "-o", str(cubin), str(cu)],
          capture_output=True, text=True, check=False,
        )
        self.assertEqual(proc.returncode, 0, f"nvcc failed for {kname}: {proc.stderr}")
        out = proc.stdout + "\n" + proc.stderr
        self.assertNotIn(SPILL_RE_STORE, out.replace("0 bytes spill stores", ""), f"Spill detected in {kname}: {out}")
        self.assertIn("0 bytes spill stores, 0 bytes spill loads", out, f"Expected 0B/0B spills for {kname}: {out}")
    finally:
      for f in scratch.iterdir():
        f.unlink(missing_ok=True)
      scratch.rmdir()

  def test_06_vit_forward_vs_fp64_reference_ragged_and_real_optional(self):
    # Multi-image ragged synthetic ViT parity (CUDA vs FP64 ref AND CPU fallback vs FP64 ref)
    vm, raw_np = _build_synthetic_vision_model(seed=707, depth=2, out_hidden_size=256, device="CUDA")
    rng = np.random.default_rng(808)
    img1 = rng.integers(0, 256, size=(64, 64, 3), dtype=np.uint8)
    img2 = rng.integers(0, 256, size=(96, 64, 3), dtype=np.uint8)
    pv, grid = preprocess_images([img1, img2], vm.proc_cfg)
    got_cuda = vm(pv, grid).numpy()
    ref_f64 = _vit_fp64_reference(pv, grid, raw_np, depth=2)
    self.assertEqual(got_cuda.shape, ref_f64.shape)
    c_cuda = _cos_sim(got_cuda, ref_f64)
    self.assertGreaterEqual(c_cuda, 0.9995, f"Synthetic CUDA ViT cos={c_cuda}")

    # CPU fallback check
    vm_cpu, raw_cpu = _build_synthetic_vision_model(seed=707, depth=2, out_hidden_size=256, device="CPU")
    got_cpu = vm_cpu(pv, grid).numpy()
    c_cpu = _cos_sim(got_cpu, _vit_fp64_reference(pv, grid, raw_cpu, depth=2))
    self.assertGreaterEqual(c_cpu, 0.9995, f"Synthetic CPU ViT cos={c_cpu}")

    # Real 27L visual.safetensors parity if QWEN4_MODEL_DIR is set and contains visual.safetensors
    mdir_s = os.environ.get("QWEN4_MODEL_DIR", "")
    if mdir_s and (Path(mdir_s) / "visual.safetensors").is_file():
      vm_real = Qwen4VisionModel.from_packed_dir(mdir_s, device="CUDA")
      img_rb = np.zeros((256, 256, 3), dtype=np.uint8)
      img_rb[:128, :, 0] = 255
      img_rb[128:, :, 2] = 255
      pv_r, grid_r = preprocess_images([img_rb], vm_real.proc_cfg)
      got_real = vm_real(pv_r, grid_r).numpy()
      self.assertEqual(got_real.shape, (64, 2048))
      self.assertTrue(np.isfinite(got_real).all())
      drop_file_cache(Path(mdir_s) / "visual.safetensors")

  def test_07_3d_mrope_exactness_vs_1d_and_interleaved_layout(self):
    # 1. Pure text must be bit-exact with 1D RoPE
    rdim = 64
    theta = 10_000_000.0
    inv_freq = 1.0 / (theta ** (np.arange(0, rdim, 2, dtype=np.float64) / rdim))
    L_txt = 25
    freqs_1d = np.outer(np.arange(L_txt, dtype=np.float64), inv_freq)
    cos_1d = np.concatenate([np.cos(freqs_1d), np.cos(freqs_1d)], axis=-1).astype(np.float32)
    sin_1d = np.concatenate([np.sin(freqs_1d), np.sin(freqs_1d)], axis=-1).astype(np.float32)

    pos_txt, next_p, delta = compute_rope_index(list(range(L_txt)), [0] * L_txt, None)
    self.assertEqual(next_p, L_txt)
    self.assertEqual(delta, 0)
    cos_m, sin_m = compute_interleaved_mrope_cos_sin(pos_txt, rope_theta=theta, rope_dim=rdim)
    np.testing.assert_array_equal(cos_m, cos_1d)
    np.testing.assert_array_equal(sin_m, sin_1d)

    # 2. Mixed text + image(4x6 patches -> 2x3 merged=6 tokens) + text
    img_tok = 999
    unexp = [10, 11, 997, img_tok, 998, 12, 13]
    grid = np.array([[1, 4, 6]], dtype=np.int64)
    exp_ids, mm_types = expand_image_pad_ids(unexp, grid, image_token_id=img_tok, merge_size=2)
    self.assertEqual(exp_ids, [10, 11, 997] + [img_tok] * 6 + [998, 12, 13])
    self.assertEqual(mm_types, [0, 0, 0] + [1] * 6 + [0, 0, 0])

    pos_3d, next_p2, delta2 = compute_rope_index(exp_ids, mm_types, grid, spatial_merge_size=2, start_position=0)
    # Prefix text: 0,1,2 -> cur=3. Image (2x3): T=3, H=[3,3,3,4,4,4], W=[3,4,5,3,4,5], cur=3+max(4,6)//2=6. Suffix: 6,7,8 -> next=9
    self.assertEqual(pos_3d[:, :3].tolist(), [[0, 1, 2], [0, 1, 2], [0, 1, 2]])
    self.assertEqual(pos_3d[0, 3:9].tolist(), [3, 3, 3, 3, 3, 3])
    self.assertEqual(pos_3d[1, 3:9].tolist(), [3, 3, 3, 4, 4, 4])
    self.assertEqual(pos_3d[2, 3:9].tolist(), [3, 4, 5, 3, 4, 5])
    self.assertEqual(pos_3d[:, 9:].tolist(), [[6, 7, 8], [6, 7, 8], [6, 7, 8]])
    self.assertEqual(next_p2, 9)
    self.assertEqual(delta2, 9 - 12)

    cos_mm, sin_mm = compute_interleaved_mrope_cos_sin(pos_3d, rope_theta=theta, rope_dim=rdim)
    # Check interleaved frequencies at token 4 (T=3, H=3, W=4): idx%3==2 uses W=4, idx%3==1 uses H=3, idx%3==0 uses T=3
    t_cos = np.cos(3.0 * inv_freq)
    w_cos = np.cos(4.0 * inv_freq)
    for k in range(32):
      exp_v = w_cos[k] if (k < 30 and k % 3 == 2) else t_cos[k]
      self.assertAlmostEqual(float(cos_mm[4, k]), float(exp_v), places=6)
      self.assertAlmostEqual(float(cos_mm[4, k + 32]), float(exp_v), places=6)


class TestMultimodalModelAndServer(unittest.TestCase):
  def test_08_qsa_rope_slot_stride_and_chunk_spanning_scatter_and_mtp(self):
    # Direct kernel test for QSA RoPE slot-stride (FP16 & NVFP4 & update_idx_blocks)
    rng = np.random.default_rng(909)
    B, T, H_Q, H_KV, HD, ROPE_DIM = 2, 1, 16, 2, 256, 64
    IDX_H, IDX_HD, MAX_CTX, RING_SZ = 4, 128, 32, 64
    qkvi_np = (rng.standard_normal((B, T, H_Q * 2 * HD + 2 * H_KV * HD + (IDX_H + 1) * IDX_HD)) * 0.2).astype(np.float32)
    qn = np.ones((HD,), dtype=np.float32)
    kn = np.ones((HD,), dtype=np.float32)
    iqn = np.ones((IDX_HD,), dtype=np.float32)
    rcos = (rng.standard_normal((B, MAX_CTX, ROPE_DIM)) * 0.8).astype(np.float32)
    rsin = (rng.standard_normal((B, MAX_CTX, ROPE_DIM)) * 0.8).astype(np.float32)
    # Make slot 1 distinct from slot 0 at pos=4
    rcos[1, 4] = -rcos[0, 4]
    rsin[1, 4] = -rsin[0, 4]

    pb = Tensor(np.array([4, 1, 1, 0, 4, 1, 0, 0], dtype=np.int32), dtype=dtypes.int32, device="CUDA").realize()
    kv_k = Tensor.zeros((B, H_KV, MAX_CTX, HD), dtype=dtypes.float16, device="CUDA").realize()
    kv_v = Tensor.zeros((B, H_KV, MAX_CTX, HD), dtype=dtypes.float16, device="CUDA").realize()
    ring = Tensor.zeros((B, RING_SZ, IDX_HD), dtype=dtypes.float16, device="CUDA").realize()
    q_s, _, _, _, _, _ = cuda_qsa_prep_and_cache_update_fused(
      Tensor(qkvi_np, device="CUDA"), Tensor(qn, device="CUDA"), Tensor(kn, device="CUDA"), Tensor(iqn, device="CUDA"),
      Tensor(rcos, device="CUDA"), Tensor(rsin, device="CUDA"), kv_k, kv_v, ring, pb,
      h_q=H_Q, h_kv=H_KV, head_dim=HD, rope_dim=ROPE_DIM, idx_n_heads=IDX_H, idx_head_dim=IDX_HD,
      batch_meta=True,
    )
    q_np = q_s.numpy()
    # Compare row 0 (slot 1, pos 4) against 2D slot-1 table with stride 0
    pb0 = Tensor(np.array([4, 1, 0, 0], dtype=np.int32), dtype=dtypes.int32, device="CUDA").realize()
    q_ref1, _, _, _, _, _ = cuda_qsa_prep_and_cache_update_fused(
      Tensor(qkvi_np[0:1], device="CUDA"), Tensor(qn, device="CUDA"), Tensor(kn, device="CUDA"), Tensor(iqn, device="CUDA"),
      Tensor(rcos[1], device="CUDA"), Tensor(rsin[1], device="CUDA"),
      Tensor.zeros((1, H_KV, MAX_CTX, HD), dtype=dtypes.float16, device="CUDA"),
      Tensor.zeros((1, H_KV, MAX_CTX, HD), dtype=dtypes.float16, device="CUDA"),
      Tensor.zeros((1, RING_SZ, IDX_HD), dtype=dtypes.float16, device="CUDA"),
      pb0, h_q=H_Q, h_kv=H_KV, head_dim=HD, rope_dim=ROPE_DIM, idx_n_heads=IDX_H, idx_head_dim=IDX_HD,
    )
    np.testing.assert_allclose(q_np[0, 0, :, :ROPE_DIM], q_ref1.numpy()[0, 0, :, :ROPE_DIM], atol=1e-5)

    # Full 4L synthetic model test: chunk-spanning scatter + multi-slot isolation + MTP + reset
    model, ple_bin = _build_synthetic_4l(seed=2041, max_context=256, prefill_chunk=32, with_mtp=True, mtp_k=2)
    try:
      vm, _ = _build_synthetic_vision_model(seed=2042, depth=2, out_hidden_size=model.cfg.hidden_size, device="CUDA")
      model.cfg.image_token_id = 999
      model.attach_vision(vm)
      model.reset(batch_size=4)
      self.assertEqual(tuple(int(d) for d in model.rope_cos.shape), (4, 256, 64))

      img_rgb = np.zeros((128, 128, 3), dtype=np.uint8)
      img_rgb[:64, :, 0] = 255
      img_rgb[64:, :, 2] = 255
      # 128x128 -> grid [1,8,8] -> 16 image tokens! Start at offset 20 so it spans chunk boundary 32!
      unexp = list(range(10, 30)) + [997, 999, 998] + list(range(30, 42))
      prep = model.prepare_multimodal_inputs(unexp, [img_rgb])
      exp_toks = prep["tokens"]
      self.assertEqual(len(exp_toks), 20 + 2 + 16 + 12)  # 50 tokens -> spans chunk 0 (0..32) and chunk 1 (32..50)

      # 1. Pure-text baseline on slot 1
      txt_toks = list(range(50, 90))
      ref_txt_lg = model.prefill_slot(1, txt_toks, reset_slot=True, sync_mtp=True).numpy().reshape(-1).copy()
      ref_txt_d0, _ = model.decode_slot_step(1, int(np.argmax(ref_txt_lg)), return_logits=False)

      # 2. Multimodal prefill on slot 0 (CUDA Graph) vs chunked prefill on slot 2 vs eager on slot 3
      lg_mm_s0 = model.prefill_slot(
        0, exp_toks, reset_slot=True, sync_mtp=True,
        image_embeds=prep["image_embeds"], mrope_cos=prep["mrope_cos"],
        mrope_sin=prep["mrope_sin"], next_rope_pos=prep["next_rope_pos"],
      ).numpy().reshape(-1)
      off_c, lg_c = model.prefill_slot_one_chunk(
        2, exp_toks, 0, reset_slot=True, sync_mtp=True,
        image_embeds=prep["image_embeds"], mrope_cos=prep["mrope_cos"],
        mrope_sin=prep["mrope_sin"], next_rope_pos=prep["next_rope_pos"],
      )
      self.assertIsNone(lg_c)
      self.assertEqual(off_c, 32)
      off_c2, lg_c2 = model.prefill_slot_one_chunk(
        2, exp_toks, off_c, reset_slot=False, sync_mtp=True,
        image_embeds=prep["image_embeds"],
      )
      self.assertIsNotNone(lg_c2)
      self.assertEqual(off_c2, len(exp_toks))
      self.assertGreater(_cos_sim(lg_mm_s0, lg_c2.numpy().reshape(-1)), 0.99999)

      # Eager comparison
      model.use_cuda_graph = False
      lg_eager = model.prefill_slot(
        3, exp_toks, reset_slot=True, sync_mtp=False,
        image_embeds=prep["image_embeds"], mrope_cos=prep["mrope_cos"],
        mrope_sin=prep["mrope_sin"], next_rope_pos=prep["next_rope_pos"],
      ).numpy().reshape(-1)
      model.use_cuda_graph = True
      self.assertGreater(_cos_sim(lg_mm_s0, lg_eager), 0.999)
      self.assertEqual(int(np.argmax(lg_mm_s0)), int(np.argmax(lg_eager)))

      # 3. Verify slot 1 pure-text decode was completely isolated from slot 0 multimodal mRoPE
      model.prefill_slot(1, txt_toks, reset_slot=True, sync_mtp=True)
      got_txt_d0, _ = model.decode_slot_step(1, int(np.argmax(ref_txt_lg)), return_logits=False)
      self.assertEqual(got_txt_d0, ref_txt_d0)

      # 4. MTP decode on multimodal slot 0 runs cleanly
      model.seed_mtp_slot(0, int(np.argmax(lg_mm_s0)))
      em_s0, acc_s0, _ = model.mtp_decode_batch_step([0])
      self.assertGreaterEqual(len(em_s0[0]), 1)
      self.assertGreaterEqual(acc_s0[0], 0)

      # 5. Pure-text prompt on slot 0 after multimodal MUST reset rope_cos[0] cleanly and match slot 1!
      lg_s0_after = model.prefill_slot(0, txt_toks, reset_slot=True, sync_mtp=True).numpy().reshape(-1)
      self.assertGreater(_cos_sim(lg_s0_after, ref_txt_lg), 0.99999)
      np.testing.assert_array_equal(lg_s0_after, ref_txt_lg)
      self.assertEqual(count_resident_pages(ple_bin), 0)
    finally:
      model.close()

  def test_09_openai_http_multimodal_validation_health_and_prefix_cache_safety(self):
    tok = _build_synthetic_vision_tokenizer(1024)
    model, ple_bin = _build_synthetic_4l(seed=2091, max_context=256, prefill_chunk=32, with_mtp=True, mtp_k=2)
    model.cfg.image_token_id = tok._special_tokens[IMAGE_PAD]
    model.cfg.vision_start_token_id = tok._special_tokens[VISION_START]
    model.cfg.vision_end_token_id = tok._special_tokens[VISION_END]
    vm, _ = _build_synthetic_vision_model(seed=2092, depth=2, out_hidden_size=model.cfg.hidden_size, device="CUDA")
    model.attach_vision(vm)

    engine = Qwen4ServerEngine(
      model, tok, model_alias="qwen4-mm-test", max_batch=2, use_mtp=True,
      ple_bin_path=ple_bin, default_reasoning_effort="off", default_max_tokens=8,
      default_temperature=0.0, min_prefix_cache_tokens=4,
    )
    srv = None
    srv_thread = None
    try:
      engine.warmup()
      engine.start()
      srv = create_http_server("127.0.0.1", 0, engine)
      port = int(srv.server_address[1])
      srv_thread = threading.Thread(target=srv.serve_forever, daemon=True)
      srv_thread.start()

      def _req(method: str, path: str, body: dict | None = None) -> tuple[int, dict]:
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=30.0)
        try:
          headers = {"Content-Type": "application/json"} if body is not None else {}
          conn.request(method, path, body=(json.dumps(body).encode("utf-8") if body is not None else None), headers=headers)
          resp = conn.getresponse()
          return resp.status, json.loads(resp.read().decode("utf-8"))
        finally:
          conn.close()

      # 1. /health vision field
      st, h = _req("GET", "/health")
      self.assertEqual(st, 200)
      self.assertTrue(h["vision"])

      # 2. Valid multimodal OpenAI image_url + HF image part
      png_red = _make_png(32, 32, 2, [bytes([255, 0, 0] * 32) for _ in range(32)])
      png_blue = _make_png(32, 32, 2, [bytes([0, 0, 255] * 32) for _ in range(32)])
      b64_red = base64.b64encode(png_red).decode("ascii")
      b64_blue = base64.b64encode(png_blue).decode("ascii")

      st_r, r_red = _req("POST", "/v1/chat/completions", {
        "model": "qwen4-mm-test",
        "messages": [{"role": "user", "content": [
          {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64_red}"}},
          {"type": "text", "text": "describe"},
        ]}],
        "max_tokens": 4,
        "temperature": 0.0,
      })
      self.assertEqual(st_r, 200)
      self.assertEqual(engine.prefix_cache.stats()["entries"], 0, "Multimodal request must not pollute prefix cache")

      # Second request with different pixels (same prompt shape) must NOT hit prefix cache
      st_b, r_blue = _req("POST", "/v1/chat/completions", {
        "model": "qwen4-mm-test",
        "messages": [{"role": "user", "content": [
          {"type": "image", "base64": b64_blue},
          {"type": "text", "text": "describe"},
        ]}],
        "max_tokens": 4,
        "temperature": 0.0,
      })
      self.assertEqual(st_b, 200)
      self.assertEqual(int(r_blue["usage"]["prompt_tokens_details"]["cached_tokens"]), 0)
      self.assertEqual(engine.prefix_cache.stats()["entries"], 0)

      # 3. Verify extract_visuals_from_messages order matches ref_processing_qwen4
      msgs_order = [
        {"role": "user", "content": [
          {"type": "image", "image": "a.png"},
          {"type": "image_url", "image_url": {"url": "b.png"}},
        ]},
      ]
      imgs_ex, vids_ex = extract_visuals_from_messages(msgs_order)
      self.assertEqual(imgs_ex, [("a.png", False), ("b.png", False)])
      self.assertEqual(vids_ex, [])

      # 4. Malformed requests -> HTTP 400
      for bad_msg in (
        [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "data:image/png;base64,BAD!!!"}}]}],
        [{"role": "user", "content": [{"type": "image_url"}]}],
        [{"role": "user", "content": [{"type": "image", "image": f"data:image/png;base64,{base64.b64encode(b'notpng').decode()}"}]}],
        [{"role": "user", "content": [{"type": "video_url", "video_url": {"url": "http://example.com/v.mp4"}}]}],
      ):
        st_bad, err_bad = _req("POST", "/v1/chat/completions", {"model": "qwen4-mm-test", "messages": bad_msg})
        self.assertEqual(st_bad, 400, f"Expected 400 for {bad_msg}, got {st_bad}: {err_bad}")

      # 5. Vision disabled -> HTTP 400 and /health vision=False
      saved_vis = model.vision
      model.vision = None
      try:
        _, h_off = _req("GET", "/health")
        self.assertFalse(h_off["vision"])
        st_off, _ = _req("POST", "/v1/chat/completions", {
          "model": "qwen4-mm-test",
          "messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64_red}"}}]}],
        })
        self.assertEqual(st_off, 400)
      finally:
        model.vision = saved_vis

      # 6. Subsequent pure-text request works cleanly with prefix cache and mincore=0
      st_t, r_txt = _req("POST", "/v1/chat/completions", {
        "model": "qwen4-mm-test",
        "messages": [{"role": "user", "content": "hello world test text"}],
        "max_tokens": 4,
        "temperature": 0.0,
      })
      self.assertEqual(st_t, 200)
      self.assertEqual(count_resident_pages(ple_bin), 0)
    finally:
      if srv is not None:
        srv.shutdown()
        srv.server_close()
      if srv_thread is not None:
        srv_thread.join(timeout=5.0)
      engine.close()
      model.close()


if __name__ == "__main__":
  unittest.main()
