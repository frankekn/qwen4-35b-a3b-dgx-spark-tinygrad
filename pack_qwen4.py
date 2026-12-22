"""Resumable streaming downloader & Blackwell sm_121a packer for Qwen/Qwen4-35B-A3B.

Streams the 33 BF16 Hugging Face shards (105.85 GiB) with overlapped 2-stage download + GPU packing:
  - Routed Experts (40L + 1L MTP, 256E): sm_121a NVFP4 (split gate/up/down, per-expert scale2)
  - Dense GDN / QSA / Shared Expert (40L + 1L MTP): sm_121a MXFP8 (block-32 UE8M0 + E4M3FN)
  - Hyper-Connections, Norms, Router, Embed, LM Head, PLE proj/conv, MTP glue: lossless BF16/F32/I64
  - Layer 1 PLE n-gram table (160,003,584 x 128): flat 4096B-aligned O_DIRECT MXFP8 binary (19.67 GiB)
  - Vision tower (model.visual.*): skipped by default for text-first inference

Deletes each raw shard immediately after its packed output is fsynced (pass `--keep-raw` to retain raw shards),
keeping peak disk usage around ~47 GiB instead of 147 GiB and avoiding OS page-cache bloat.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import ctypes
import gc
import itertools
import json
import math
import os
from pathlib import Path
import re
import shutil
from statistics import median
import subprocess
from tempfile import NamedTemporaryFile
import time

import numpy as np
from tinygrad import Device, Tensor, dtypes

from checkpoint import QWEN4_35B_A3B, Checkpoint, Shard, fetch_json, read_file_bytes, read_range
from ple_nvme import ALIGN_BYTES, PLE_ROW_BYTES_BY_FMT, PLE_ROW_DIM
from quant_sm121 import (
  E4M3FN_LUT,
  dequant_mxfp8,
  dequant_nvfp4,
  quantize_mxfp8_cuda,
  quantize_nvfp4_cuda,
)
from safetensors_io import (
  DTYPE_BYTES,
  SafetensorsReader,
  ShardedSafetensorsReader,
  bf16_bytes_to_f32,
  drop_file_cache,
  f32_to_bf16_u16,
  np_array_to_st_dtype_and_bytes,
  packed_parent_lock,
  write_safetensors,
)
from tokenizer_qwen4 import load_qwen4_tokenizer

META_FILES = (
  "config.json",
  "generation_config.json",
  "tiktoken.model",
  "tokenizer_config.json",
  "encoding_qwen4.py",
)
REQUIRED_GGUF_TOKENIZER_FILES = ("tiktoken.model", "tokenizer_config.json")
VISION_META_FILES = (
  "config.json",
  "preprocessor_config.json",
  "processor_config.json",
)

MXFP8_SUFFIXES = (
  ".linear_attn.in_proj_qkv.weight",
  ".linear_attn.in_proj_z.weight",
  ".linear_attn.in_proj_b.weight",
  ".linear_attn.in_proj_a.weight",
  ".linear_attn.out_proj.weight",
  ".self_attn.q_proj.weight",
  ".self_attn.k_proj.weight",
  ".self_attn.v_proj.weight",
  ".self_attn.o_proj.weight",
  ".self_attn.indexer.index_qk_proj.weight",
  ".mlp.shared_expert.gate_proj.weight",
  ".mlp.shared_expert.up_proj.weight",
  ".mlp.shared_expert.down_proj.weight",
)

PLE_SHARD_RE = re.compile(r"^model\.language_model\.layers\.1\.ple\.ple_embedding\.ngram_embedding\.shard_(\d+)\.weight$")
PLE_SHARD_SCALE_RE = re.compile(
  r"^model\.language_model\.layers\.1\.ple\.ple_embedding\.ngram_embedding\.shard_(\d+)\.weight_scale$"
)
PLE_WEIGHT_SCALE_KEY = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.weight_scale"
PLE_WEIGHT_SCALE_2_KEY = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.weight_scale_2"
LAYER_EXP_RE = re.compile(r"^model\.language_model\.layers\.(\d+)\.mlp\.experts\.")
MODELOPT_EXP_RE = re.compile(
  r"^((?:model\.language_model|mtp)\.layers\.\d+\.mlp\.experts)\.(\d+)\.(gate_proj|up_proj|down_proj)\.(weight|weight_scale|weight_scale_2|input_scale)$"
)


def parse_layer_spec(spec: str | set[int] | list[int] | tuple[int, ...], num_layers: int) -> set[int]:
  """Parse a layer selection spec such as '0-13' or '0-13,39' into validated layer indices."""
  if num_layers < 1:
    raise ValueError(f"num_layers must be >= 1, got {num_layers}")
  if not isinstance(spec, str):
    out = {int(x) for x in spec}
    if not out:
      raise ValueError("mxfp8 layer selection cannot be empty")
    bad = [x for x in sorted(out) if x < 0 or x >= num_layers]
    if bad:
      raise ValueError(f"Layer index out of range 0..{num_layers - 1}: {bad}")
    return out
  raw = spec.strip()
  if not raw:
    raise ValueError("mxfp8 layer specification string cannot be empty")
  out_set: set[int] = set()
  for tok in raw.split(","):
    part = tok.strip()
    if not part:
      raise ValueError(f"Empty token in layer specification: {spec!r}")
    if "-" in part:
      bounds = part.split("-", 1)
      try:
        lo = int(bounds[0].strip())
        hi = int(bounds[1].strip())
      except ValueError as exc:
        raise ValueError(f"Invalid layer range {part!r} in {spec!r}") from exc
      if lo > hi or lo < 0 or hi >= num_layers:
        raise ValueError(f"Layer range {part!r} out of valid bounds 0..{num_layers - 1}")
      out_set.update(range(lo, hi + 1))
    else:
      try:
        idx = int(part)
      except ValueError as exc:
        raise ValueError(f"Invalid layer index {part!r} in {spec!r}") from exc
      if idx < 0 or idx >= num_layers:
        raise ValueError(f"Layer index {idx} out of valid bounds 0..{num_layers - 1}")
      out_set.add(idx)
  return out_set


def _resolve_mxfp8_layer_set(
  expert_fmt: str,
  mxfp8_layers: str | set[int] | list[int] | tuple[int, ...] | None,
  num_layers: int,
) -> set[int]:
  if expert_fmt not in ("nvfp4", "mxfp8", "mixed"):
    raise ValueError(f"Unsupported expert_fmt={expert_fmt!r}; expected 'nvfp4', 'mxfp8', or 'mixed'")
  if expert_fmt != "mixed":
    if mxfp8_layers is not None:
      raise ValueError("--mxfp8-layers requires --expert-fmt mixed (or --mix-from-mxfp8)")
    return set(range(num_layers)) if expert_fmt == "mxfp8" else set()
  if mxfp8_layers is None:
    if num_layers < 14:
      raise ValueError(f"Default mixed recipe '0-13' requires num_layers >= 14 (got {num_layers}); pass mxfp8_layers explicitly")
    spec: str | set[int] | list[int] | tuple[int, ...] = "0-13"
  else:
    spec = mxfp8_layers
  mx_set = parse_layer_spec(spec, num_layers)
  if len(mx_set) == 0 or len(mx_set) == num_layers:
    raise ValueError(
      f"Mixed format requires strictly 0 < len(mxfp8_layers) < {num_layers}; got {len(mx_set)}/{num_layers}"
    )
  return mx_set


def _format_expert_fmt_label(expert_fmt: str, mxfp8_layers: set[int], num_layers: int) -> str:
  if expert_fmt != "mixed":
    return expert_fmt
  if len(mxfp8_layers) == 0 or len(mxfp8_layers) == num_layers:
    raise ValueError(f"Mixed format requires 0 < len(mxfp8_layers) < {num_layers}")
  return f"mixed({len(mxfp8_layers)}mxfp8/{num_layers - len(mxfp8_layers)}nvfp4)"


def _cos_sim(a: np.ndarray, b: np.ndarray) -> float:
  af = a.astype(np.float64).reshape(-1)
  bf = b.astype(np.float64).reshape(-1)
  return float(np.dot(af, bf) / (np.linalg.norm(af) * np.linalg.norm(bf) + 1e-18))


def _fetch_shard_sizes(checkpoint: Checkpoint = QWEN4_35B_A3B) -> dict[str, int]:
  local_dir = os.environ.get("QWEN4_CHECKPOINT_DIR")
  if local_dir:
    root = Path(local_dir)
    if root.is_dir():
      return {p.name: p.stat().st_size for p in root.glob("*.safetensors") if p.is_file()}
  from urllib.request import Request, urlopen
  req = Request(
    f"https://huggingface.co/api/models/{checkpoint.model}/tree/{checkpoint.revision}",
    headers={"User-Agent": "qwen4-35b-a3b-dgx-spark-tinygrad/0.1"},
  )
  with urlopen(req, timeout=30) as resp:
    items = json.loads(resp.read().decode("utf-8"))
  return {it["path"]: int(it.get("size", 0)) for it in items if it["path"].endswith(".safetensors")}


def _download_shard(shard_name: str, raw_dir: Path, expected_size: int, checkpoint: Checkpoint = QWEN4_35B_A3B) -> Path:
  dst = raw_dir / shard_name
  if dst.is_file() and (expected_size <= 0 or dst.stat().st_size == expected_size):
    return dst
  part = raw_dir / f"{shard_name}.part"
  url = f"https://huggingface.co/{checkpoint.model}/resolve/{checkpoint.revision}/{shard_name}"
  cmd = [
    "curl", "-fL", "-C", "-",
    "--connect-timeout", "20",
    "--speed-limit", "1048576",
    "--speed-time", "25",
    "--retry", "2",
    "--retry-delay", "2",
    "-sS", "-o", str(part), url,
  ]
  tok = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
  if tok:
    cmd[1:1] = ["-H", f"Authorization: Bearer {tok}"]
  t0 = time.perf_counter()
  last_rc = 0
  for attempt in range(1, 17):
    if part.is_file() and expected_size > 0 and part.stat().st_size == expected_size:
      last_rc = 0
      break
    res = subprocess.run(cmd, check=False)
    last_rc = res.returncode
    if last_rc == 0:
      break
    cur_sz = part.stat().st_size if part.is_file() else 0
    if expected_size > 0 and cur_sz == expected_size:
      last_rc = 0
      break
    print(
      f"  [dl-retry {attempt}/16] {shard_name} rc={last_rc} at {cur_sz / 1024**2:.1f} MiB, reconnecting...",
      flush=True,
    )
    time.sleep(2)
  else:
    raise RuntimeError(f"Download failed for {shard_name} after 16 attempts (last rc={last_rc})")
  sz = part.stat().st_size
  if expected_size > 0 and sz != expected_size:
    raise RuntimeError(f"Size mismatch for {shard_name}: got {sz}, expected {expected_size}")
  part.replace(dst)
  drop_file_cache(dst)
  dt = time.perf_counter() - t0
  print(f"  [dl] {shard_name} ({sz / 1024**3:.2f} GiB in {dt:.1f}s, {sz / (dt * 1024**2):.1f} MiB/s)", flush=True)
  return dst


def _pwrite_all(fd: int, data: bytes | memoryview, offset: int) -> None:
  mv = memoryview(data)
  written = 0
  while written < len(mv):
    n = os.pwrite(fd, mv[written:], offset + written)
    if n <= 0:
      raise OSError(f"Short pwrite at offset {offset + written}")
    written += n


def _pack_ple_shard(
  reader: SafetensorsReader,
  tname: str,
  shard_idx: int,
  ple_fd: int,
  ple_fmt: str,
  rows_per_shard: int,
  row_dim: int,
  cos_out: list[float],
  ple_weight_scale: float | None = None,
  ple_scale2: float | None = None,
) -> None:
  meta = reader.meta(tname)
  shape = tuple(meta["shape"])
  dt = str(meta["dtype"])
  row_bytes = PLE_ROW_BYTES_BY_FMT[ple_fmt]
  chunk_rows = 131072
  base_off = shard_idx * rows_per_shard * row_bytes

  if dt == "U8":
    scale_tname = tname[:-len(".weight")] + ".weight_scale"
    if scale_tname not in reader.header:
      raise ValueError(f"Missing NVFP4 PLE scale tensor {scale_tname} for {tname}")
    s_meta = reader.meta(scale_tname)
    assert shape == (rows_per_shard, row_dim // 2), f"Unexpected NVFP4 PLE shard shape {shape}"
    if s_meta["dtype"] not in ("F8_E4M3", "U8"):
      raise ValueError(f"Expected F8_E4M3/U8 scale for {scale_tname}, got {s_meta['dtype']!r}")
    assert tuple(s_meta["shape"]) == (rows_per_shard, row_dim // 16), f"Unexpected NVFP4 PLE scale shape {s_meta['shape']}"
    code_bytes = row_dim // 2
    scale_bytes = row_dim // 16
    for off in range(0, rows_per_shard, chunk_rows):
      cnt = min(chunk_rows, rows_per_shard - off)
      w_u8 = np.frombuffer(reader.read_slice(tname, off * code_bytes, cnt * code_bytes), dtype=np.uint8).reshape(cnt, code_bytes)
      s_u8 = np.frombuffer(reader.read_slice(scale_tname, off * scale_bytes, cnt * scale_bytes), dtype=np.uint8).reshape(cnt, scale_bytes)
      if s_u8.size and int(s_u8.max()) >= 0x7F:
        raise ValueError(f"NVFP4 PLE weight_scale contains NaN/negative E4M3FN byte >= 0x7F in {scale_tname}")
      if ple_fmt == "nvfp4":
        packed = np.empty((cnt, row_bytes), dtype=np.uint8)
        packed[:, :code_bytes] = w_u8
        packed[:, code_bytes:] = s_u8
        out_bytes = packed.tobytes()
        del w_u8, s_u8, packed
      else:
        if ple_scale2 is None or not math.isfinite(ple_scale2) or ple_scale2 <= 0.0:
          raise ValueError(f"Missing/invalid ple_scale2 for NVFP4 PLE shard {tname}: {ple_scale2!r}")
        f32 = dequant_nvfp4(w_u8, s_u8, ple_scale2).astype(np.float32)
        del w_u8, s_u8
        if ple_fmt == "bf16":
          out_bytes = f32_to_bf16_u16(f32).tobytes()
          del f32
        elif ple_fmt == "mxfp8":
          w8_t, s8_t = quantize_mxfp8_cuda(Tensor(f32, device="CUDA").realize())
          Tensor.realize(w8_t, s8_t)
          w8_np = w8_t.numpy()
          s8_np = s8_t.numpy()
          if off == 0 and shard_idx in (0, 64, 127):
            dq = dequant_mxfp8(w8_np[:2048], s8_np[:2048])
            cos_out.append(_cos_sim(f32[:2048], dq))
          packed = np.empty((cnt, row_bytes), dtype=np.uint8)
          packed[:, :row_dim] = w8_np
          packed[:, row_dim:] = s8_np
          out_bytes = packed.tobytes()
          del f32, w8_t, s8_t, w8_np, s8_np, packed
        else:
          raise ValueError(f"Unsupported streaming PLE fmt: {ple_fmt}")
      _pwrite_all(ple_fd, out_bytes, base_off + off * row_bytes)
      if hasattr(os, "posix_fadvise") and hasattr(os, "POSIX_FADV_DONTNEED"):
        if hasattr(os, "fdatasync"):
          os.fdatasync(ple_fd)
        try:
          os.posix_fadvise(ple_fd, base_off + off * row_bytes, len(out_bytes), os.POSIX_FADV_DONTNEED)
        except OSError:
          pass
    return

  if ple_fmt == "nvfp4":
    raise ValueError("Unsupported streaming PLE fmt 'nvfp4' for non-NVFP4 source; use --ple-fmt mxfp8 or bf16")
  assert shape == (rows_per_shard, row_dim), f"Unexpected PLE shard shape {shape}"

  for off in range(0, rows_per_shard, chunk_rows):
    cnt = min(chunk_rows, rows_per_shard - off)
    if dt == "BF16":
      raw_bf16 = reader.read_slice(tname, off * row_dim * 2, cnt * row_dim * 2)
      f32 = None
    elif dt == "F8_E4M3":
      if ple_weight_scale is None or not math.isfinite(ple_weight_scale) or ple_weight_scale <= 0.0:
        raise ValueError(f"Missing/invalid ple_weight_scale for F8_E4M3 PLE shard {tname}: {ple_weight_scale!r}")
      raw_u8 = np.frombuffer(reader.read_slice(tname, off * row_dim, cnt * row_dim), dtype=np.uint8).reshape(cnt, row_dim)
      f32 = (E4M3FN_LUT[raw_u8] * np.float64(ple_weight_scale)).astype(np.float32)
      raw_bf16 = f32_to_bf16_u16(f32).tobytes() if ple_fmt == "bf16" else b""
      del raw_u8
    else:
      raise ValueError(f"Unsupported PLE shard dtype {dt!r} for {tname}")

    if ple_fmt == "bf16":
      out_bytes = raw_bf16
    elif ple_fmt == "mxfp8":
      if f32 is None:
        f32 = bf16_bytes_to_f32(raw_bf16, (cnt, row_dim))
      w8_t, s8_t = quantize_mxfp8_cuda(Tensor(f32, device="CUDA").realize())
      Tensor.realize(w8_t, s8_t)
      w8_np = w8_t.numpy()
      s8_np = s8_t.numpy()
      if off == 0 and shard_idx in (0, 64, 127):
        dq = dequant_mxfp8(w8_np[:2048], s8_np[:2048])
        cos_out.append(_cos_sim(f32[:2048], dq))
      packed = np.empty((cnt, row_bytes), dtype=np.uint8)
      packed[:, :row_dim] = w8_np
      packed[:, row_dim:] = s8_np
      out_bytes = packed.tobytes()
      del f32, w8_t, s8_t, w8_np, s8_np, packed
    else:
      raise ValueError(f"Unsupported streaming PLE fmt: {ple_fmt}")
    _pwrite_all(ple_fd, out_bytes, base_off + off * row_bytes)
    if hasattr(os, "posix_fadvise") and hasattr(os, "POSIX_FADV_DONTNEED"):
      if hasattr(os, "fdatasync"):
        os.fdatasync(ple_fd)
      try:
        os.posix_fadvise(ple_fd, base_off + off * row_bytes, len(out_bytes), os.POSIX_FADV_DONTNEED)
      except OSError:
        pass


def _pack_modelopt_nvfp4_experts(
  reader: SafetensorsReader,
  grouped_keys: dict[tuple[str, str], dict[int, dict[str, str]]],
  num_experts: int,
  out_tensors: dict[str, tuple[str, list[int], bytes]],
) -> None:
  """Stack pre-quantized ModelOpt NVFP4 routed experts without re-quantization."""
  expected_ids = list(range(num_experts))
  for (stem, proj), by_exp in sorted(grouped_keys.items()):
    got_ids = sorted(by_exp.keys())
    if got_ids != expected_ids:
      raise ValueError(f"Incomplete ModelOpt experts for {stem}.{proj}: got {len(got_ids)}/{num_experts}")
    m0_w = reader.meta(by_exp[0]["weight"])
    m0_s = reader.meta(by_exp[0]["weight_scale"])
    if m0_w["dtype"] != "U8":
      raise ValueError(f"Expected U8 NVFP4 weight for {by_exp[0]['weight']}, got {m0_w['dtype']!r}")
    if m0_s["dtype"] not in ("F8_E4M3", "U8"):
      raise ValueError(f"Expected F8_E4M3/U8 scale for {by_exp[0]['weight_scale']}, got {m0_s['dtype']!r}")
    out_dim, in_half = (int(x) for x in m0_w["shape"])
    in_scale = int(m0_s["shape"][1])
    assert tuple(m0_s["shape"]) == (out_dim, in_scale) and in_half == in_scale * 8

    w_arr = np.empty((num_experts, out_dim, in_half), dtype=np.uint8)
    s_arr = np.empty((num_experts, out_dim, in_scale), dtype=np.uint8)
    s2_arr = np.empty((num_experts,), dtype=np.float32)
    for e in range(num_experts):
      ek = by_exp[e]
      wb = reader.read_bytes(ek["weight"])
      sb = reader.read_bytes(ek["weight_scale"])
      s2_meta = reader.meta(ek["weight_scale_2"])
      if s2_meta["dtype"] != "F32":
        raise ValueError(f"Expected F32 weight_scale_2 for {ek['weight_scale_2']}, got {s2_meta['dtype']!r}")
      s2b = reader.read_bytes(ek["weight_scale_2"])
      assert len(wb) == out_dim * in_half and len(sb) == out_dim * in_scale and len(s2b) == 4
      w_arr[e] = np.frombuffer(wb, dtype=np.uint8).reshape(out_dim, in_half)
      s_arr[e] = np.frombuffer(sb, dtype=np.uint8).reshape(out_dim, in_scale)
      s2_arr[e] = float(np.frombuffer(s2b, dtype=np.float32)[0])

    if s_arr.size and int(s_arr.max()) >= 0x7F:
      raise ValueError(f"NVFP4 weight_scale contains NaN/negative E4M3FN byte >= 0x7F in {stem}.{proj}")
    if not (np.all(np.isfinite(s2_arr)) and np.all(s2_arr > 0.0)):
      raise ValueError(f"Invalid NVFP4 weight_scale_2 values in {stem}.{proj}")

    out_tensors[f"{stem}.{proj}.weight"] = np_array_to_st_dtype_and_bytes(w_arr)
    out_tensors[f"{stem}.{proj}.weight_scale"] = np_array_to_st_dtype_and_bytes(s_arr)
    out_tensors[f"{stem}.{proj}.weight_scale_2"] = np_array_to_st_dtype_and_bytes(s2_arr)


def _alloc_expert_stack_buffers(
  num_experts: int,
  out_dim: int,
  in_dim: int,
  expert_fmt: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
  if expert_fmt == "mxfp8":
    assert in_dim % 32 == 0, f"MXFP8 routed expert requires in_dim % 32 == 0, got {in_dim}"
    return (
      np.empty((num_experts, out_dim, in_dim), dtype=np.uint8),
      np.empty((num_experts, out_dim, in_dim // 32), dtype=np.uint8),
      None,
    )
  if expert_fmt == "nvfp4":
    assert in_dim % 16 == 0, f"NVFP4 routed expert requires in_dim % 16 == 0, got {in_dim}"
    return (
      np.empty((num_experts, out_dim, in_dim // 2), dtype=np.uint8),
      np.empty((num_experts, out_dim, in_dim // 16), dtype=np.uint8),
      np.empty((num_experts,), dtype=np.float32),
    )
  raise ValueError(f"Unsupported expert_fmt={expert_fmt!r}; expected 'nvfp4' or 'mxfp8'")


def _quant_store_expert_slice(
  w_f32: np.ndarray,
  expert_fmt: str,
  w_dst: np.ndarray,
  s_dst: np.ndarray,
  s2_dst: np.ndarray | None,
  e: int,
  cos_out: list[float] | None,
) -> None:
  t = Tensor(np.ascontiguousarray(w_f32, dtype=np.float32), device="CUDA").realize()
  if expert_fmt == "mxfp8":
    w_t, s_t = quantize_mxfp8_cuda(t)
    Tensor.realize(w_t, s_t)
    w_dst[e], s_dst[e] = w_t.numpy(), s_t.numpy()
    if cos_out is not None:
      cos_out.append(_cos_sim(w_f32, dequant_mxfp8(w_dst[e], s_dst[e])))
    return
  w_t, s_t, s2_t = quantize_nvfp4_cuda(t)
  Tensor.realize(w_t, s_t, s2_t)
  w_dst[e], s_dst[e] = w_t.numpy(), s_t.numpy()
  s2_val = float(s2_t.numpy()[0])
  assert s2_dst is not None
  s2_dst[e] = s2_val
  if cos_out is not None:
    cos_out.append(_cos_sim(w_f32, dequant_nvfp4(w_dst[e], s_dst[e], s2_val)))


def _write_expert_stack_tensors(
  out_tensors: dict[str, tuple[str, list[int], bytes]],
  prefix: str,
  w_a: np.ndarray,
  s_a: np.ndarray,
  s2_a: np.ndarray | None,
) -> None:
  out_tensors[f"{prefix}.weight"] = np_array_to_st_dtype_and_bytes(w_a)
  out_tensors[f"{prefix}.weight_scale"] = np_array_to_st_dtype_and_bytes(s_a)
  if s2_a is not None:
    out_tensors[f"{prefix}.weight_scale_2"] = np_array_to_st_dtype_and_bytes(s2_a)


def _pack_routed_gate_up(
  reader: SafetensorsReader,
  tname: str,
  out_tensors: dict[str, tuple[str, list[int], bytes]],
  cos_out: list[float],
  *,
  expert_fmt: str = "nvfp4",
) -> None:
  E, two_inter, D = (int(x) for x in reader.meta(tname)["shape"])
  inter = two_inter // 2
  assert two_inter == 2 * inter
  stem = tname[:-len("gate_up_proj")]
  wg, sg, s2g = _alloc_expert_stack_buffers(E, inter, D, expert_fmt)
  wu, su, s2u = _alloc_expert_stack_buffers(E, inter, D, expert_fmt)
  exp_bytes = two_inter * D * 2
  for e in range(E):
    raw_e = reader.read_slice(tname, e * exp_bytes, exp_bytes)
    gu = bf16_bytes_to_f32(raw_e, (two_inter, D))
    cos_e = cos_out if e == 0 else None
    _quant_store_expert_slice(np.ascontiguousarray(gu[:inter]), expert_fmt, wg, sg, s2g, e, cos_e)
    _quant_store_expert_slice(np.ascontiguousarray(gu[inter:]), expert_fmt, wu, su, s2u, e, cos_e)
  _write_expert_stack_tensors(out_tensors, stem + "gate_proj", wg, sg, s2g)
  _write_expert_stack_tensors(out_tensors, stem + "up_proj", wu, su, s2u)


def _pack_routed_down(
  reader: SafetensorsReader,
  tname: str,
  out_tensors: dict[str, tuple[str, list[int], bytes]],
  cos_out: list[float],
  *,
  expert_fmt: str = "nvfp4",
) -> None:
  E, D, inter = (int(x) for x in reader.meta(tname)["shape"])
  wd, sd, s2d = _alloc_expert_stack_buffers(E, D, inter, expert_fmt)
  exp_bytes = D * inter * 2
  for e in range(E):
    raw_e = reader.read_slice(tname, e * exp_bytes, exp_bytes)
    d_f32 = bf16_bytes_to_f32(raw_e, (D, inter)).copy()
    _quant_store_expert_slice(d_f32, expert_fmt, wd, sd, s2d, e, cos_out if e == 0 else None)
  _write_expert_stack_tensors(out_tensors, tname, wd, sd, s2d)


def _pack_dense_mxfp8_arr(
  w_f32: np.ndarray,
  stem: str,
  out_tensors: dict[str, tuple[str, list[int], bytes]],
  cos_out: list[float],
) -> None:
  w_f32_c = np.ascontiguousarray(w_f32, dtype=np.float32)
  w8_t, s8_t = quantize_mxfp8_cuda(Tensor(w_f32_c, device="CUDA").realize())
  Tensor.realize(w8_t, s8_t)
  w8_np, s8_np = w8_t.numpy(), s8_t.numpy()
  cos_out.append(_cos_sim(w_f32_c, dequant_mxfp8(w8_np, s8_np)))
  out_tensors[stem + ".weight"] = np_array_to_st_dtype_and_bytes(w8_np)
  out_tensors[stem + ".weight_scale"] = np_array_to_st_dtype_and_bytes(s8_np)


def _pack_dense_mxfp8(
  reader: SafetensorsReader,
  tname: str,
  out_tensors: dict[str, tuple[str, list[int], bytes]],
  cos_out: list[float],
) -> None:
  w_f32 = reader.read_f32(tname)
  stem = tname[:-len(".weight")]
  _pack_dense_mxfp8_arr(w_f32, stem, out_tensors, cos_out)


def _pack_prequant_mxfp8(
  reader: SafetensorsReader,
  tname: str,
  scale_tname: str,
  out_tensors: dict[str, tuple[str, list[int], bytes]],
) -> None:
  """Validate and pass through pre-quantized ModelOpt MXFP8 dense weights without re-quantization."""
  w_meta = reader.meta(tname)
  s_meta = reader.meta(scale_tname)
  if w_meta["dtype"] not in ("F8_E4M3", "U8"):
    raise ValueError(f"Expected F8_E4M3/U8 MXFP8 weight for {tname}, got {w_meta['dtype']!r}")
  if s_meta["dtype"] != "U8":
    raise ValueError(f"Expected U8 UE8M0 scale for {scale_tname}, got {s_meta['dtype']!r}")
  w_shape = [int(x) for x in w_meta["shape"]]
  s_shape = [int(x) for x in s_meta["shape"]]
  if len(w_shape) != 2 or w_shape[1] % 32 != 0:
    raise ValueError(f"Invalid MXFP8 weight shape for {tname}: {w_shape}")
  if s_shape != [w_shape[0], w_shape[1] // 32]:
    raise ValueError(f"MXFP8 scale shape mismatch for {scale_tname}: {s_shape} vs expected {[w_shape[0], w_shape[1] // 32]}")
  w_raw = reader.read_bytes(tname)
  s_raw = reader.read_bytes(scale_tname)
  if len(w_raw) != w_shape[0] * w_shape[1]:
    raise ValueError(f"MXFP8 weight byte length mismatch for {tname}: {len(w_raw)} != {w_shape[0] * w_shape[1]}")
  if len(s_raw) != s_shape[0] * s_shape[1]:
    raise ValueError(f"MXFP8 scale byte length mismatch for {scale_tname}: {len(s_raw)} != {s_shape[0] * s_shape[1]}")
  w_u8 = np.frombuffer(w_raw, dtype=np.uint8)
  if w_u8.size and bool(np.any((w_u8 & np.uint8(0x7F)) == np.uint8(0x7F))):
    raise ValueError(f"MXFP8 weight contains E4M3FN NaN byte (0x7F/0xFF) in {tname}")
  s_u8 = np.frombuffer(s_raw, dtype=np.uint8)
  if s_u8.size and int(s_u8.max()) == 255:
    raise ValueError(f"MXFP8 weight_scale contains UE8M0 NaN byte (0xFF) in {scale_tname}")
  out_tensors[tname] = ("U8", w_shape, w_raw)
  out_tensors[scale_tname] = ("U8", s_shape, s_raw)


def _dequantize_visual_tensors_to_bf16(
  raw_vis: dict[str, tuple[str, list[int], bytes]],
) -> dict[str, tuple[str, list[int], bytes]]:
  """Dequantize ModelOpt MXFP8/NVFP4 visual tensors to BF16 while passing unquantized tensors verbatim."""
  consumed: set[str] = set()
  out: dict[str, tuple[str, list[int], bytes]] = {}
  for tname in sorted(raw_vis.keys()):
    if tname.endswith((".weight_scale", ".weight_scale_2", ".input_scale")):
      continue
    if tname.endswith(".weight"):
      stem = tname[:-len(".weight")]
      s_key = stem + ".weight_scale"
      s2_key = stem + ".weight_scale_2"
      in_key = stem + ".input_scale"
      if s_key in raw_vis:
        w_dt, w_shape, w_raw = raw_vis[tname]
        s_dt, s_shape, s_raw = raw_vis[s_key]
        if s2_key in raw_vis:
          s2_dt, s2_shape, s2_raw = raw_vis[s2_key]
          if w_dt != "U8":
            raise ValueError(f"Expected U8 NVFP4 visual weight for {tname}, got {w_dt!r}")
          if s_dt not in ("F8_E4M3", "U8"):
            raise ValueError(f"Expected F8_E4M3/U8 NVFP4 visual scale for {s_key}, got {s_dt!r}")
          if s2_dt != "F32" or len(s2_raw) != 4 or s2_shape not in ([], [1]):
            raise ValueError(f"Invalid NVFP4 visual weight_scale_2 for {s2_key}: dtype={s2_dt!r}, shape={s2_shape}")
          if len(w_shape) != 2 or len(s_shape) != 2 or s_shape[0] != w_shape[0] or w_shape[1] != s_shape[1] * 8:
            raise ValueError(f"NVFP4 visual shape mismatch for {tname}: weight={w_shape}, scale={s_shape}")
          if len(w_raw) != w_shape[0] * w_shape[1] or len(s_raw) != s_shape[0] * s_shape[1]:
            raise ValueError(f"NVFP4 visual byte length mismatch for {tname}")
          w_u8 = np.frombuffer(w_raw, dtype=np.uint8).reshape(tuple(w_shape))
          s_u8 = np.frombuffer(s_raw, dtype=np.uint8).reshape(tuple(s_shape))
          s2_val = float(np.frombuffer(s2_raw, dtype=np.float32)[0])
          if not math.isfinite(s2_val) or s2_val <= 0.0:
            raise ValueError(f"Invalid NVFP4 visual weight_scale_2 value in {s2_key}: {s2_val!r}")
          if s_u8.size and int(s_u8.max()) >= 0x7F:
            raise ValueError(f"NVFP4 visual weight_scale contains byte >= 0x7F in {s_key}")
          f32 = dequant_nvfp4(w_u8, s_u8, s2_val).astype(np.float32)
          consumed.add(s_key)
          consumed.add(s2_key)
          if in_key in raw_vis:
            consumed.add(in_key)
        else:
          if w_dt not in ("F8_E4M3", "U8"):
            raise ValueError(f"Expected F8_E4M3/U8 MXFP8 visual weight for {tname}, got {w_dt!r}")
          if s_dt != "U8":
            raise ValueError(f"Expected U8 MXFP8 visual scale for {s_key}, got {s_dt!r}")
          if len(w_shape) != 2 or w_shape[1] % 32 != 0 or s_shape != [w_shape[0], w_shape[1] // 32]:
            raise ValueError(f"MXFP8 visual shape mismatch for {tname}: weight={w_shape}, scale={s_shape}")
          if len(w_raw) != w_shape[0] * w_shape[1] or len(s_raw) != s_shape[0] * s_shape[1]:
            raise ValueError(f"MXFP8 visual byte length mismatch for {tname}")
          w_u8 = np.frombuffer(w_raw, dtype=np.uint8).reshape(tuple(w_shape))
          s_u8 = np.frombuffer(s_raw, dtype=np.uint8).reshape(tuple(s_shape))
          if w_u8.size and bool(np.any((w_u8 & np.uint8(0x7F)) == np.uint8(0x7F))):
            raise ValueError(f"MXFP8 visual weight contains E4M3FN NaN in {tname}")
          if s_u8.size and int(s_u8.max()) == 255:
            raise ValueError(f"MXFP8 visual scale contains UE8M0 NaN in {s_key}")
          f32 = dequant_mxfp8(w_u8, s_u8).astype(np.float32)
          consumed.add(s_key)
          if in_key in raw_vis:
            consumed.add(in_key)
        out[tname] = np_array_to_st_dtype_and_bytes(f32, "BF16")
        continue
    out[tname] = raw_vis[tname]

  leftover = sorted(
    k for k in raw_vis.keys()
    if k.endswith((".weight_scale", ".weight_scale_2", ".input_scale")) and k not in consumed
  )
  if leftover:
    raise ValueError(f"Unconsumed quantized visual metadata tensors: {leftover[:10]}")
  return out


def _pack_hf_shard(
  reader: SafetensorsReader,
  ple_fd: int | None,
  prog: dict,
  *,
  ple_fmt: str,
  rows_per_shard: int,
  row_dim: int,
  num_experts: int,
  expert_fmt: str,
  mx_set: set[int],
  skip_vision: bool,
) -> tuple[dict[str, tuple[str, list[int], bytes]], int, int, int, int]:
  """Pack one HF safetensors shard (BF16 or pre-quantized ModelOpt FP4-Local)."""
  reader_keys = reader.keys()
  reader_key_set = set(reader_keys)
  ple_meta = prog.setdefault("ple_meta", {})
  if PLE_WEIGHT_SCALE_KEY in reader_key_set:
    ple_meta["weight_scale"] = float(reader.read_f32(PLE_WEIGHT_SCALE_KEY).reshape(-1)[0])
  if PLE_WEIGHT_SCALE_2_KEY in reader_key_set:
    s2_meta = reader.meta(PLE_WEIGHT_SCALE_2_KEY)
    if s2_meta["dtype"] != "F32":
      raise ValueError(f"Expected F32 for {PLE_WEIGHT_SCALE_2_KEY}, got {s2_meta['dtype']!r}")
    s2_arr = reader.read_f32(PLE_WEIGHT_SCALE_2_KEY).reshape(-1)
    if s2_arr.size != 1 or not math.isfinite(float(s2_arr[0])) or float(s2_arr[0]) <= 0.0:
      raise ValueError(f"Invalid {PLE_WEIGHT_SCALE_2_KEY}: {s2_arr.tolist()}")
    ple_meta["scale2"] = float(s2_arr[0])

  prequant_mxfp8_pairs: dict[str, str] = {}
  prequant_mxfp8_scales: set[str] = set()
  for k in reader_keys:
    if (k.endswith(MXFP8_SUFFIXES) or k == "lm_head.weight") and reader.meta(k)["dtype"] == "F8_E4M3":
      s_key = k[:-len(".weight")] + ".weight_scale"
      if s_key not in reader_key_set:
        raise ValueError(f"Missing MXFP8 scale tensor {s_key} for pre-quantized weight {k}")
      prequant_mxfp8_pairs[k] = s_key
      prequant_mxfp8_scales.add(s_key)

  out_tensors: dict[str, tuple[str, list[int], bytes]] = {}
  shard_vis_raw: dict[str, tuple[str, list[int], bytes]] = {}
  modelopt_exps: dict[tuple[str, str], dict[int, dict[str, str]]] = {}
  ple_count = 0
  exp_count = 0
  mx_count = 0
  pass_count = 0
  prog_cos = prog.setdefault("cos", {})

  for tname in reader_keys:
    if tname.startswith("model.visual."):
      if not skip_vision:
        meta = reader.meta(tname)
        shard_vis_raw[tname] = (meta["dtype"], list(meta["shape"]), reader.read_bytes(tname))
      continue
    if (
      tname == PLE_WEIGHT_SCALE_KEY
      or tname == PLE_WEIGHT_SCALE_2_KEY
      or PLE_SHARD_SCALE_RE.match(tname)
      or tname in prequant_mxfp8_scales
    ):
      continue
    m_exp = MODELOPT_EXP_RE.match(tname)
    if m_exp:
      stem, exp_idx_s, proj, kind = m_exp.groups()
      modelopt_exps.setdefault((stem, proj), {}).setdefault(int(exp_idx_s), {})[kind] = tname
      continue
    m_ple = PLE_SHARD_RE.match(tname)
    if m_ple:
      if ple_fd is None:
        raise ValueError(f"Encountered PLE shard {tname} without an open ple_fd")
      sp = int(m_ple.group(1))
      _pack_ple_shard(
        reader, tname, sp, ple_fd, ple_fmt, rows_per_shard, row_dim,
        prog_cos.setdefault("ple", []),
        ple_weight_scale=ple_meta.get("weight_scale"),
        ple_scale2=ple_meta.get("scale2"),
      )
      ple_count += 1
    elif tname.endswith(".mlp.experts.gate_up_proj") or tname.endswith(".mlp.experts.down_proj"):
      m_lay = LAYER_EXP_RE.match(tname)
      if expert_fmt == "mixed":
        l_efmt = "mxfp8" if (m_lay is not None and int(m_lay.group(1)) in mx_set) else "nvfp4"
      else:
        l_efmt = expert_fmt
      l_cos_key = "mxfp8_experts" if l_efmt == "mxfp8" else "nvfp4_experts"
      if tname.endswith(".gate_up_proj"):
        _pack_routed_gate_up(reader, tname, out_tensors, prog_cos.setdefault(l_cos_key, []), expert_fmt=l_efmt)
      else:
        _pack_routed_down(reader, tname, out_tensors, prog_cos.setdefault(l_cos_key, []), expert_fmt=l_efmt)
      exp_count += 1
    elif tname in prequant_mxfp8_pairs:
      _pack_prequant_mxfp8(reader, tname, prequant_mxfp8_pairs[tname], out_tensors)
      mx_count += 1
    elif tname.endswith(MXFP8_SUFFIXES):
      _pack_dense_mxfp8(reader, tname, out_tensors, prog_cos.setdefault("mxfp8_dense", []))
      mx_count += 1
    else:
      meta = reader.meta(tname)
      raw_b = reader.read_bytes(tname)
      out_tensors[tname] = (meta["dtype"], list(meta["shape"]), raw_b)
      pass_count += 1
      if tname.endswith("ple_embedding.layer_multipliers"):
        ple_meta["multipliers"] = np.frombuffer(raw_b, dtype="<i8").tolist()
      elif tname.endswith("ple_embedding.ngram_heads_offsets"):
        ple_meta["offsets"] = np.frombuffer(raw_b, dtype="<i8").tolist()
      elif tname.endswith("ple_embedding.ngram_heads_vocab_sizes"):
        ple_meta["sizes"] = np.frombuffer(raw_b, dtype="<i8").tolist()

  if shard_vis_raw:
    vis_bf16 = _dequantize_visual_tensors_to_bf16(shard_vis_raw)
    out_tensors.update(vis_bf16)
    pass_count += len(vis_bf16)

  if modelopt_exps:
    if expert_fmt != "nvfp4":
      raise ValueError(
        f"--expert-fmt {expert_fmt} is unsupported for pre-quantized ModelOpt NVFP4 checkpoints; use a BF16 or GGUF source"
      )
    _pack_modelopt_nvfp4_experts(reader, modelopt_exps, num_experts, out_tensors)
    exp_count += len(modelopt_exps)

  return out_tensors, ple_count, exp_count, mx_count, pass_count


def _untile_gdn_v_heads(
  arr: np.ndarray,
  *,
  axis: int,
  h_k: int,
  h_v: int,
  head_dim: int = 1,
) -> np.ndarray:
  """Convert llama.cpp/GGUF tiled (group, h_k) GDN V-head ordering into grouped (h_k, group) layout."""
  assert h_k > 0 and h_v % h_k == 0, f"Invalid GDN head counts h_k={h_k}, h_v={h_v}"
  group = h_v // h_k
  if group <= 1:
    return arr
  ax = axis % arr.ndim
  assert arr.shape[ax] == h_v * head_dim, f"Expected axis {ax} size {h_v * head_dim}, got {arr.shape[ax]}"
  new_shape = (*arr.shape[:ax], group, h_k, head_dim, *arr.shape[ax + 1 :])
  return np.ascontiguousarray(arr.reshape(new_shape).swapaxes(ax, ax + 1).reshape(arr.shape))


def _gguf_quant_geom(ggml_type: int) -> tuple[int, int]:
  from tinygrad.llm.gguf import _GGML_NATIVE, _GGML_QUANT
  if ggml_type in _GGML_NATIVE:
    return 1, int(_GGML_NATIVE[ggml_type].itemsize)
  if ggml_type in _GGML_QUANT:
    blk, bsz = _GGML_QUANT[ggml_type]
    return int(blk), int(bsz)
  raise ValueError(f"Unsupported GGML type: {ggml_type}")


def _read_gguf_slice_f32(
  entry: tuple[Tensor, tuple[int, ...], int],
  row_start: int,
  row_count: int,
) -> np.ndarray:
  from tinygrad.llm.gguf import ggml_data_to_tensor
  data_u8, shape, ggml_type = entry
  inner = math.prod(shape[1:]) if len(shape) > 1 else 1
  block, bsz = _gguf_quant_geom(ggml_type)
  if inner % block == 0:
    row_bytes = (inner // block) * bsz
    sub_u8 = data_u8[row_start * row_bytes : (row_start + row_count) * row_bytes].contiguous()
    dec = ggml_data_to_tensor(sub_u8.to("CUDA"), row_count * inner, ggml_type).float()
    return np.ascontiguousarray(dec.reshape((row_count, *shape[1:])).numpy(), dtype=np.float32)
  # Superblock spans multiple dim-0 rows (e.g. Q4_K block=256 over width=128): align slice to full blocks
  rows_per_step = math.lcm(block, inner) // inner
  a_row = (row_start // rows_per_step) * rows_per_step
  b_end = min(int(shape[0]), ((row_start + row_count + rows_per_step - 1) // rows_per_step) * rows_per_step)
  a_cnt = b_end - a_row
  start_byte = ((a_row * inner) // block) * bsz
  end_byte = ((b_end * inner) // block) * bsz
  sub_u8 = data_u8[start_byte:end_byte].contiguous()
  dec = ggml_data_to_tensor(sub_u8.to("CUDA"), a_cnt * inner, ggml_type).float().reshape((a_cnt, *shape[1:]))
  rel0 = row_start - a_row
  return np.ascontiguousarray(dec[rel0 : rel0 + row_count].numpy(), dtype=np.float32)


def _read_gguf_full_f32(entry: tuple[Tensor, tuple[int, ...], int]) -> np.ndarray:
  from tinygrad.llm.gguf import ggml_data_to_tensor
  data_u8, shape, ggml_type = entry
  total = math.prod(shape)
  dec = ggml_data_to_tensor(data_u8.contiguous().to("CUDA"), total, ggml_type).float()
  return np.ascontiguousarray(dec.reshape(shape).numpy(), dtype=np.float32)


def _gguf_build_config(kv: dict, entries: dict[str, tuple[Tensor, tuple[int, ...], int]]) -> dict:
  arch = str(kv["general.architecture"])
  num_layers = int(kv[f"{arch}.block_count"]) - int(kv.get(f"{arch}.nextn_predict_layers", 0))
  rec_key = next((k for k in (f"{arch}.attention.recurrent_layers", f"{arch}.recurrent_layers") if k in kv), None)
  if rec_key is not None:
    rec_val = list(kv[rec_key])
    if len(rec_val) >= num_layers and all(isinstance(x, bool) for x in rec_val):
      layer_types = ["linear_attention" if x else "full_attention" for x in rec_val[:num_layers]]
    else:
      rec_set = {int(x) for x in rec_val if 0 <= int(x) < num_layers}
      layer_types = ["linear_attention" if i in rec_set else "full_attention" for i in range(num_layers)]
  else:
    fai = int(kv.get(f"{arch}.full_attention_interval", 4))
    layer_types = ["linear_attention" if ((i + 1) % fai != 0) else "full_attention" for i in range(num_layers)]

  hidden_size = int(kv[f"{arch}.embedding_length"])
  n_heads = int(kv[f"{arch}.attention.head_count"])
  head_dim = int(kv.get(f"{arch}.attention.key_length", hidden_size // n_heads))
  rope_dim = int(kv.get(f"{arch}.rope.dimension_count", head_dim))
  partial_rotary = float(rope_dim) / float(head_dim)
  rope_theta = float(kv.get(f"{arch}.rope.freq_base", 10_000_000.0))
  rope_params: dict[str, object] = {"partial_rotary_factor": partial_rotary, "rope_theta": rope_theta}
  dim_sections = kv.get(f"{arch}.rope.dimension_sections")
  if isinstance(dim_sections, (list, tuple)) and len(dim_sections) >= 3:
    rope_params["mrope_section"] = [int(x) for x in dim_sections[:3]]

  compress_ratios = kv.get(f"{arch}.attention.compress_ratios")
  block_size = int(kv.get(f"{arch}.attention.indexer.block_size", 0))
  cr = int(max(compress_ratios)) if compress_ratios else (block_size or int(kv.get(f"{arch}.attention.indexer.kpool", 4)))
  idx_top_k = int(kv[f"{arch}.attention.indexer.top_k"])
  indexer_budget = idx_top_k * (block_size if block_size > 0 else 1)

  ssm_h_v = int(kv[f"{arch}.ssm.time_step_rank"])
  ssm_inner = int(kv[f"{arch}.ssm.inner_size"])

  ple_layers_0 = [int(x) for x in kv.get(f"{arch}.ple.layers", ())]
  ple_mults = [int(x) for x in kv.get(f"{arch}.ple.layer_multipliers", ())]
  ple_head_vs = [int(x) for x in kv.get(f"{arch}.ple.head_vocab_sizes", ())]
  ple_entry = entries.get("per_layer_token_embd.weight")
  ple_row_dim = int(ple_entry[1][1]) if ple_entry is not None else PLE_ROW_DIM
  ple_embed_dim = (len(ple_head_vs) * ple_row_dim) if ple_head_vs else hidden_size

  if "token_embd.weight" in entries:
    vocab_size = int(entries["token_embd.weight"][1][0])
  else:
    vocab_size = len(kv["tokenizer.ggml.tokens"])
  eos_id = int(kv.get("tokenizer.ggml.eos_token_id", kv.get(f"{arch}.ple.eos_token_id", 0)))

  return {
    "model_type": "qwen4_moe",
    "text_config": {
      "hidden_size": hidden_size,
      "num_hidden_layers": num_layers,
      "layer_types": layer_types,
      "hc_count": int(kv[f"{arch}.hyper_connection.count"]),
      "hc_lowrank": int(kv[f"{arch}.hyper_connection.low_rank"]),
      "rms_norm_eps": float(kv.get(f"{arch}.attention.layer_norm_epsilon") or kv[f"{arch}.attention.layer_norm_rms_epsilon"]),
      "num_attention_heads": n_heads,
      "num_key_value_heads": int(kv[f"{arch}.attention.head_count_kv"]),
      "head_dim": head_dim,
      "partial_rotary_factor": partial_rotary,
      "rope_theta": rope_theta,
      "rope_parameters": rope_params,
      "indexer_budget": indexer_budget,
      "indexer_compress_ratio": cr,
      "indexer_head_dim": int(kv[f"{arch}.attention.indexer.key_length"]),
      "indexer_kv_heads": 1,
      "indexer_n_heads": int(kv[f"{arch}.attention.indexer.head_count"]),
      "linear_conv_kernel_dim": int(kv[f"{arch}.ssm.conv_kernel"]),
      "linear_key_head_dim": int(kv[f"{arch}.ssm.state_size"]),
      "linear_num_key_heads": int(kv[f"{arch}.ssm.group_count"]),
      "linear_num_value_heads": ssm_h_v,
      "linear_value_head_dim": ssm_inner // ssm_h_v,
      "num_experts": int(kv.get(f"{arch}.expert_count", 0)),
      "num_experts_per_tok": int(kv.get(f"{arch}.expert_used_count", 0)),
      "moe_intermediate_size": int(kv.get(f"{arch}.expert_feed_forward_length", kv.get(f"{arch}.feed_forward_length", 0))),
      "shared_expert_intermediate_size": int(kv.get(f"{arch}.expert_shared_feed_forward_length", 0)),
      "norm_topk_prob": bool(kv.get(f"{arch}.expert_weights_norm", True)),
      "ple_layer_ids": [x + 1 for x in ple_layers_0],
      "ple_conv_kernel_size": int(kv.get(f"{arch}.ple.conv_kernel", 4)),
      "ple_embed_dim": ple_embed_dim,
      "ngram_size": max(1, len(ple_mults)),
      "vocab_size": vocab_size,
      "eos_token_id": eos_id,
    },
  }


def _pack_gguf_experts_pair(
  entries: dict[str, tuple[Tensor, tuple[int, ...], int]],
  stem_g: str,
  stem_h: str,
  num_experts: int,
  moe_inter: int,
  out_tensors: dict[str, tuple[str, list[int], bytes]],
  cos_out: list[float],
  *,
  expert_fmt: str = "nvfp4",
) -> None:
  fused_key = f"{stem_g}.ffn_gate_up_exps.weight"
  down_key = f"{stem_g}.ffn_down_exps.weight"
  if fused_key in entries:
    fe = entries[fused_key]
    _, two_inter, d_dim = (int(x) for x in fe[1])
    assert two_inter == 2 * moe_inter
    wg, sg, s2g = _alloc_expert_stack_buffers(num_experts, moe_inter, d_dim, expert_fmt)
    wu, su, s2u = _alloc_expert_stack_buffers(num_experts, moe_inter, d_dim, expert_fmt)
    for e in range(num_experts):
      gu_f32 = _read_gguf_slice_f32(fe, e, 1)[0]
      cos_e = cos_out if e == 0 else None
      _quant_store_expert_slice(np.ascontiguousarray(gu_f32[:moe_inter]), expert_fmt, wg, sg, s2g, e, cos_e)
      _quant_store_expert_slice(np.ascontiguousarray(gu_f32[moe_inter:]), expert_fmt, wu, su, s2u, e, cos_e)
  else:
    ge = entries[f"{stem_g}.ffn_gate_exps.weight"]
    ue = entries[f"{stem_g}.ffn_up_exps.weight"]
    _, g_inter, d_dim = (int(x) for x in ge[1])
    assert g_inter == moe_inter
    wg, sg, s2g = _alloc_expert_stack_buffers(num_experts, moe_inter, d_dim, expert_fmt)
    wu, su, s2u = _alloc_expert_stack_buffers(num_experts, moe_inter, d_dim, expert_fmt)
    for e in range(num_experts):
      cos_e = cos_out if e == 0 else None
      _quant_store_expert_slice(_read_gguf_slice_f32(ge, e, 1)[0], expert_fmt, wg, sg, s2g, e, cos_e)
      _quant_store_expert_slice(_read_gguf_slice_f32(ue, e, 1)[0], expert_fmt, wu, su, s2u, e, cos_e)

  de = entries[down_key]
  _, out_d, in_inter = (int(x) for x in de[1])
  wd, sd, s2d = _alloc_expert_stack_buffers(num_experts, out_d, in_inter, expert_fmt)
  for e in range(num_experts):
    _quant_store_expert_slice(_read_gguf_slice_f32(de, e, 1)[0], expert_fmt, wd, sd, s2d, e, cos_out if e == 0 else None)

  for proj, w_a, s_a, s2_a in (
    ("gate_proj", wg, sg, s2g),
    ("up_proj", wu, su, s2u),
    ("down_proj", wd, sd, s2d),
  ):
    _write_expert_stack_tensors(out_tensors, f"{stem_h}.{proj}", w_a, s_a, s2_a)


def _pack_gguf_ple_table(
  ple_entry: tuple[Tensor, tuple[int, ...], int],
  ple_fd: int,
  ple_fmt: str,
  row_dim: int,
  cos_out: list[float],
) -> tuple[int, int, float | None]:
  total_rows, got_dim = (int(x) for x in ple_entry[1])
  assert got_dim == row_dim, f"Unexpected GGUF PLE row_dim={got_dim}, expected {row_dim}"
  row_bytes = PLE_ROW_BYTES_BY_FMT[ple_fmt]
  chunk_rows = 65536
  scale2_val: float | None = None
  scale2_t: Tensor | None = None
  if ple_fmt == "nvfp4":
    amax = 0.0
    for off in range(0, total_rows, chunk_rows):
      cnt = min(chunk_rows, total_rows - off)
      c_f32 = _read_gguf_slice_f32(ple_entry, off, cnt)
      if c_f32.size:
        amax = max(amax, float(np.max(np.abs(c_f32))))
    scale2_val = (amax / (6.0 * 448.0)) if amax > 0.0 else 1.0
    scale2_t = Tensor([scale2_val], dtype=dtypes.float32, device="CUDA").realize()

  for off in range(0, total_rows, chunk_rows):
    cnt = min(chunk_rows, total_rows - off)
    f32 = _read_gguf_slice_f32(ple_entry, off, cnt)
    if ple_fmt == "bf16":
      out_bytes = f32_to_bf16_u16(f32).tobytes()
    elif ple_fmt == "mxfp8":
      w8_t, s8_t = quantize_mxfp8_cuda(Tensor(f32, device="CUDA").realize())
      Tensor.realize(w8_t, s8_t)
      w8_np, s8_np = w8_t.numpy(), s8_t.numpy()
      if off == 0:
        dq = dequant_mxfp8(w8_np[:min(cnt, 2048)], s8_np[:min(cnt, 2048)])
        cos_out.append(_cos_sim(f32[:min(cnt, 2048)], dq))
      packed = np.empty((cnt, row_bytes), dtype=np.uint8)
      packed[:, :row_dim] = w8_np
      packed[:, row_dim:] = s8_np
      out_bytes = packed.tobytes()
      del w8_t, s8_t, w8_np, s8_np, packed
    elif ple_fmt == "nvfp4":
      assert scale2_t is not None and scale2_val is not None
      w4_t, s4_t, _ = quantize_nvfp4_cuda(Tensor(f32, device="CUDA").realize(), scale2_override=scale2_t)
      Tensor.realize(w4_t, s4_t)
      w4_np, s4_np = w4_t.numpy(), s4_t.numpy()
      if off == 0:
        n_samp = min(cnt, 2048)
        cos_out.append(_cos_sim(f32[:n_samp], dequant_nvfp4(w4_np[:n_samp], s4_np[:n_samp], scale2_val)))
      packed = np.empty((cnt, row_bytes), dtype=np.uint8)
      packed[:, : row_dim // 2] = w4_np
      packed[:, row_dim // 2 :] = s4_np
      out_bytes = packed.tobytes()
      del w4_t, s4_t, w4_np, s4_np, packed
    else:
      raise ValueError(f"Unsupported PLE fmt: {ple_fmt}")
    _pwrite_all(ple_fd, out_bytes, off * row_bytes)
    if hasattr(os, "posix_fadvise") and hasattr(os, "POSIX_FADV_DONTNEED"):
      if hasattr(os, "fdatasync"):
        os.fdatasync(ple_fd)
      try:
        os.posix_fadvise(ple_fd, off * row_bytes, len(out_bytes), os.POSIX_FADV_DONTNEED)
      except OSError:
        pass
  return total_rows, row_bytes, scale2_val


def _gguf_pick(entries: dict[str, tuple[Tensor, tuple[int, ...], int]], *keys: str) -> str:
  for k in keys:
    if k in entries:
      return k
  raise KeyError(f"Missing GGUF tensor among {keys}")


def _pack_gguf_hc_pair(
  entries: dict[str, tuple[Tensor, tuple[int, ...], int]],
  stem_g: str,
  stem_h: str,
  hc_count: int,
  hc_lowrank: int,
  out_tensors: dict[str, tuple[str, list[int], bytes]],
) -> None:
  for g_hc, h_hc in (("hc_attn", "attn_hyper_connection"), ("hc_ffn", "mlp_hyper_connection")):
    nk = _gguf_pick(entries, f"{stem_g}.{g_hc}_norm.weight", f"{stem_g}.{g_hc}.norm.weight")
    out_tensors[f"{stem_h}.{h_hc}.hc_norm.weight"] = np_array_to_st_dtype_and_bytes(_read_gguf_full_f32(entries[nk]) - 1.0)
    uk = _gguf_pick(entries, f"{stem_g}.{g_hc}_up.weight", f"{stem_g}.{g_hc}.up.weight")
    out_tensors[f"{stem_h}.{h_hc}.input_mix_weight_up.weight"] = np_array_to_st_dtype_and_bytes(_read_gguf_full_f32(entries[uk]), "BF16")
    fused_di = next((k for k in (f"{stem_g}.{g_hc}_down_inject.weight", f"{stem_g}.{g_hc}.down_inject.weight") if k in entries), None)
    if fused_di is not None:
      di_f32 = _read_gguf_full_f32(entries[fused_di])
      down_f32 = np.ascontiguousarray(di_f32[:hc_lowrank])
      inj_f32 = np.ascontiguousarray(di_f32[hc_lowrank : hc_lowrank + hc_count])
    else:
      dk = _gguf_pick(entries, f"{stem_g}.{g_hc}_down.weight", f"{stem_g}.{g_hc}.down.weight")
      ik = _gguf_pick(entries, f"{stem_g}.{g_hc}_inject.weight", f"{stem_g}.{g_hc}.inject.weight")
      down_f32 = _read_gguf_full_f32(entries[dk])
      inj_f32 = _read_gguf_full_f32(entries[ik])
    out_tensors[f"{stem_h}.{h_hc}.input_mix_weight_down.weight"] = np_array_to_st_dtype_and_bytes(down_f32, "BF16")
    out_tensors[f"{stem_h}.{h_hc}.block_inject_weight.weight"] = np_array_to_st_dtype_and_bytes(inj_f32, "BF16")


def _pack_gguf_qsa_block(
  entries: dict[str, tuple[Tensor, tuple[int, ...], int]],
  stem_g: str,
  stem_h: str,
  out_tensors: dict[str, tuple[str, list[int], bytes]],
  cos_dense: list[float],
) -> None:
  _pack_dense_mxfp8_arr(_read_gguf_full_f32(entries[f"{stem_g}.attn_q.weight"]), f"{stem_h}.self_attn.q_proj", out_tensors, cos_dense)
  _pack_dense_mxfp8_arr(_read_gguf_full_f32(entries[f"{stem_g}.attn_k.weight"]), f"{stem_h}.self_attn.k_proj", out_tensors, cos_dense)
  _pack_dense_mxfp8_arr(_read_gguf_full_f32(entries[f"{stem_g}.attn_v.weight"]), f"{stem_h}.self_attn.v_proj", out_tensors, cos_dense)
  _pack_dense_mxfp8_arr(_read_gguf_full_f32(entries[f"{stem_g}.attn_output.weight"]), f"{stem_h}.self_attn.o_proj", out_tensors, cos_dense)
  iq_k = _gguf_pick(entries, f"{stem_g}.indexer.q_proj.weight", f"{stem_g}.indexer.attn_q_b.weight")
  ik_k = _gguf_pick(entries, f"{stem_g}.indexer.k_proj.weight", f"{stem_g}.indexer.attn_k.weight")
  qk_idx = np.concatenate([_read_gguf_full_f32(entries[iq_k]), _read_gguf_full_f32(entries[ik_k])], axis=0)
  _pack_dense_mxfp8_arr(qk_idx, f"{stem_h}.self_attn.indexer.index_qk_proj", out_tensors, cos_dense)
  out_tensors[f"{stem_h}.self_attn.q_norm.weight"] = np_array_to_st_dtype_and_bytes(_read_gguf_full_f32(entries[f"{stem_g}.attn_q_norm.weight"]) - 1.0)
  out_tensors[f"{stem_h}.self_attn.k_norm.weight"] = np_array_to_st_dtype_and_bytes(_read_gguf_full_f32(entries[f"{stem_g}.attn_k_norm.weight"]) - 1.0)
  out_tensors[f"{stem_h}.self_attn.indexer.q_layernorm.weight"] = np_array_to_st_dtype_and_bytes(
    _read_gguf_full_f32(entries[f"{stem_g}.indexer.q_norm.weight"]) - 1.0,
  )
  out_tensors[f"{stem_h}.self_attn.indexer.k_layernorm.weight"] = np_array_to_st_dtype_and_bytes(
    _read_gguf_full_f32(entries[f"{stem_g}.indexer.k_norm.weight"]) - 1.0,
  )


def _pack_gguf_moe_block(
  entries: dict[str, tuple[Tensor, tuple[int, ...], int]],
  stem_g: str,
  stem_h: str,
  hidden_size: int,
  num_experts: int,
  moe_inter: int,
  out_tensors: dict[str, tuple[str, list[int], bytes]],
  cos_dense: list[float],
  cos_experts: list[float],
  *,
  expert_fmt: str = "nvfp4",
) -> None:
  rt_f32 = _read_gguf_full_f32(entries[f"{stem_g}.ffn_gate_inp.weight"])
  out_tensors[f"{stem_h}.mlp.gate.weight"] = np_array_to_st_dtype_and_bytes(rt_f32, "BF16")
  sh_gi_f32 = _read_gguf_full_f32(entries[f"{stem_g}.ffn_gate_inp_shexp.weight"]).reshape(1, hidden_size)
  out_tensors[f"{stem_h}.mlp.shared_expert_gate.weight"] = np_array_to_st_dtype_and_bytes(sh_gi_f32, "BF16")
  _pack_dense_mxfp8_arr(_read_gguf_full_f32(entries[f"{stem_g}.ffn_gate_shexp.weight"]), f"{stem_h}.mlp.shared_expert.gate_proj", out_tensors, cos_dense)
  _pack_dense_mxfp8_arr(_read_gguf_full_f32(entries[f"{stem_g}.ffn_up_shexp.weight"]), f"{stem_h}.mlp.shared_expert.up_proj", out_tensors, cos_dense)
  _pack_dense_mxfp8_arr(_read_gguf_full_f32(entries[f"{stem_g}.ffn_down_shexp.weight"]), f"{stem_h}.mlp.shared_expert.down_proj", out_tensors, cos_dense)
  _pack_gguf_experts_pair(entries, stem_g, f"{stem_h}.mlp.experts", num_experts, moe_inter, out_tensors, cos_experts, expert_fmt=expert_fmt)


def _gguf_output_snapshot(out_dir: Path) -> dict[str, tuple[int, int]] | None:
  if out_dir.is_symlink():
    raise ValueError(f"Choose a real directory for GGUF output: {out_dir}")
  if not out_dir.exists():
    return None
  index = out_dir / "model.safetensors.index.json"
  owned = set(META_FILES[1:]) | {"tokenizer.json"}
  if index.is_file() and not index.is_symlink():
    idx = json.loads(index.read_text(encoding="utf-8"))
    if idx.get("metadata", {}).get("format") == "qwen4_35b_a3b_sm121a_v1":
      owned.update((index.name, "config.json", "ple_packed.json", "pack_report.json"))
      owned.update(name for name in idx["weight_map"].values() if re.fullmatch(r"model-\d{5}-of-\d{5}\.safetensors", name))
      fmt = idx["metadata"].get("ple_fmt")
      if fmt in PLE_ROW_BYTES_BY_FMT:
        owned.add(f"ple_packed_{fmt}.bin")
  stat = out_dir.stat()
  snapshot = {".": (stat.st_ino, stat.st_ctime_ns)}
  for path in out_dir.iterdir():
    if path.name not in owned or path.is_symlink() or not path.is_file():
      raise ValueError(f"GGUF output contains a file outside this pack: {path}. Choose a new output directory.")
    stat = path.stat()
    snapshot[path.name] = (stat.st_ino, stat.st_ctime_ns)
  return snapshot


def _publish_gguf(stage_dir: Path, out_dir: Path, original: dict[str, tuple[int, int]] | None) -> None:
  with packed_parent_lock(out_dir, exclusive=True) as parent_fd:
    if _gguf_output_snapshot(out_dir) != original:
      raise RuntimeError(f"GGUF output changed during conversion: {out_dir}")
    if original is None:
      stage_dir.rename(out_dir)
      return
    # RENAME_EXCHANGE publishes the complete new model without removing the live path.
    exchange = getattr(ctypes.CDLL(None, use_errno=True), "renameat2", None)
    if exchange is None:
      raise OSError("Atomic directory exchange is unavailable. Choose a new output directory.")
    if exchange(parent_fd, os.fsencode(stage_dir.name), parent_fd, os.fsencode(out_dir.name), 2) != 0:
      err = ctypes.get_errno()
      raise OSError(err, os.strerror(err), str(out_dir))


def pack_mixed_from_packed(
  mxfp8_dir: Path,
  nvfp4_dir: Path,
  out_dir: Path,
  mxfp8_layers: str | set[int] | list[int] | tuple[int, ...] = "0-13",
  *,
  skip_ple: bool = False,
) -> dict[str, object]:
  """Assemble a standalone per-layer mixed MXFP8+NVFP4 checkpoint from existing local packed directories."""
  t_all = time.perf_counter()
  mxfp8_dir = Path(mxfp8_dir)
  nvfp4_dir = Path(nvfp4_dir)
  out_dir = Path(out_dir)

  cfg_obj = json.loads((mxfp8_dir / "config.json").read_text(encoding="utf-8"))
  tc = cfg_obj["text_config"]
  num_layers = int(tc["num_hidden_layers"])
  mx_set = _resolve_mxfp8_layer_set("mixed", mxfp8_layers, num_layers)
  nv_set = set(range(num_layers)) - mx_set
  fmt_label = _format_expert_fmt_label("mixed", mx_set, num_layers)

  if out_dir.is_symlink():
    raise ValueError(f"Output directory must not be a symlink: {out_dir}")
  if out_dir.exists():
    if any(out_dir.iterdir()):
      raise FileExistsError(f"Output directory already exists and is not empty: {out_dir}")
    stage_dir = out_dir
    rename_on_done = False
  else:
    out_dir.parent.mkdir(parents=True, exist_ok=True)
    stage_dir = out_dir.parent / f".{out_dir.name}.staging.{os.getpid()}.{time.time_ns()}"
    stage_dir.mkdir(parents=True, exist_ok=False)
    rename_on_done = True

  mx_reader = ShardedSafetensorsReader(mxfp8_dir)
  nv_reader = ShardedSafetensorsReader(nvfp4_dir)
  mx_idx_path = mxfp8_dir / "model.safetensors.index.json"
  mx_idx_meta = json.loads(mx_idx_path.read_text(encoding="utf-8")).get("metadata", {}) if mx_idx_path.is_file() else {}
  ple_fmt = str(mx_idx_meta.get("ple_fmt", "mxfp8"))
  source_model = str(mx_idx_meta.get("source_model", mxfp8_dir))

  nv_layer_keys: dict[int, list[str]] = {}
  nv_mtp_keys: list[str] = []
  for nk in nv_reader.keys():
    m_exp = LAYER_EXP_RE.match(nk)
    if m_exp is not None:
      nv_layer_keys.setdefault(int(m_exp.group(1)), []).append(nk)
    elif nk.startswith("mtp.layers.0.mlp.experts."):
      nv_mtp_keys.append(nk)

  try:
    copy_files = (
      "config.json",
      "generation_config.json",
      "tiktoken.model",
      "tokenizer_config.json",
      "encoding_qwen4.py",
      "preprocessor_config.json",
      "processor_config.json",
      "tokenizer.json",
      "visual.safetensors",
    )
    for fn in copy_files:
      src = (mxfp8_dir / fn) if (mxfp8_dir / fn).is_file() else ((nvfp4_dir / fn) if (nvfp4_dir / fn).is_file() else None)
      if src is not None:
        dst = stage_dir / fn
        shutil.copy2(src, dst)
        if fn == "visual.safetensors":
          drop_file_cache(src)
          drop_file_cache(dst)

    if not skip_ple:
      ple_src_dir = (
        mxfp8_dir if (mxfp8_dir / "ple_packed.json").is_file()
        else (nvfp4_dir if (nvfp4_dir / "ple_packed.json").is_file() else None)
      )
      if ple_src_dir is None:
        raise FileNotFoundError(f"Missing ple_packed.json in {mxfp8_dir} and {nvfp4_dir} (pass --skip-ple to omit)")
      ple_meta = json.loads((ple_src_dir / "ple_packed.json").read_text(encoding="utf-8"))
      ple_fmt = str(ple_meta.get("fmt", ple_fmt))
      bin_name = str(ple_meta["bin_file"])
      shutil.copy2(ple_src_dir / "ple_packed.json", stage_dir / "ple_packed.json")
      shutil.copy2(ple_src_dir / bin_name, stage_dir / bin_name)
      drop_file_cache(ple_src_dir / bin_name)
      drop_file_cache(stage_dir / bin_name)

    mx_shards = mx_reader.shards_in_order()
    n_out = len(mx_shards)
    weight_map: dict[str, str] = {}
    total_gpu_bytes = 0
    emitted_nv_layers: set[int] = set()
    emitted_nv_mtp = False
    nv_shards_touched: set[str] = set()

    for idx_s, sh_name in enumerate(mx_shards, 1):
      out_tensors: dict[str, tuple[str, list[int], bytes]] = {}
      deferred_nv_layers: set[int] = set()
      need_nv_mtp = False
      mx_cnt = 0
      nv_cnt = 0

      for k in mx_reader.keys_in_shard(sh_name):
        m_exp = LAYER_EXP_RE.match(k)
        if m_exp is not None:
          li = int(m_exp.group(1))
          if li in mx_set:
            meta = mx_reader.meta(k)
            out_tensors[k] = (meta["dtype"], list(meta["shape"]), mx_reader.read_bytes(k))
            mx_cnt += 1
          else:
            deferred_nv_layers.add(li)
        elif k.startswith("mtp.layers.0.mlp.experts."):
          need_nv_mtp = True
        else:
          meta = mx_reader.meta(k)
          out_tensors[k] = (meta["dtype"], list(meta["shape"]), mx_reader.read_bytes(k))

      mx_reader.drop_shard_cache(sh_name)

      for li in sorted(deferred_nv_layers):
        if li in emitted_nv_layers:
          continue
        for nk in sorted(nv_layer_keys.get(li, ())):
          nv_shards_touched.add(nv_reader.weight_map[nk])
          meta = nv_reader.meta(nk)
          out_tensors[nk] = (meta["dtype"], list(meta["shape"]), nv_reader.read_bytes(nk))
          nv_cnt += 1
        emitted_nv_layers.add(li)

      if need_nv_mtp and not emitted_nv_mtp and nv_mtp_keys:
        for nk in sorted(nv_mtp_keys):
          nv_shards_touched.add(nv_reader.weight_map[nk])
          meta = nv_reader.meta(nk)
          out_tensors[nk] = (meta["dtype"], list(meta["shape"]), nv_reader.read_bytes(nk))
          nv_cnt += 1
        emitted_nv_mtp = True

      out_sh_name = f"model-{idx_s:05d}-of-{n_out:05d}.safetensors"
      nbytes = write_safetensors(
        stage_dir / out_sh_name,
        out_tensors,
        metadata={
          "format": "qwen4_35b_a3b_sm121a_v1",
          "ple_fmt": ple_fmt,
          "expert_fmt": fmt_label,
        },
      )
      for k in out_tensors:
        weight_map[k] = out_sh_name
      total_gpu_bytes += nbytes
      print(
        f"[mix {idx_s:2d}/{n_out}] -> {out_sh_name} ({len(out_tensors)} tensors, "
        f"mx_exp={mx_cnt}, nv_exp={nv_cnt}, {nbytes / 1024**3:.2f} GiB)",
        flush=True,
      )
      del out_tensors
      gc.collect()

    for nv_sh in sorted(nv_shards_touched):
      nv_reader.drop_shard_cache(nv_sh)

    if emitted_nv_layers != nv_set:
      missing = sorted(nv_set - emitted_nv_layers)
      raise RuntimeError(f"Mixed pack missing NVFP4 expert layers: {missing}")

    index_obj = {
      "metadata": {
        "format": "qwen4_35b_a3b_sm121a_v1",
        "source_model": source_model,
        "source_mxfp8": str(mxfp8_dir),
        "source_nvfp4": str(nvfp4_dir),
        "ple_fmt": ple_fmt,
        "expert_fmt": fmt_label,
        "mxfp8_layers": sorted(mx_set),
        "nvfp4_layers": sorted(nv_set),
        "total_size": total_gpu_bytes,
      },
      "weight_map": weight_map,
    }
    (stage_dir / "model.safetensors.index.json").write_text(json.dumps(index_obj, indent=2) + "\n", encoding="utf-8")

    # Verify per-layer format invariants on the materialized checkpoint
    check_reader = ShardedSafetensorsReader(stage_dir)
    for li in range(num_layers):
      expect_nv = li in nv_set
      for proj in ("gate_proj", "up_proj", "down_proj"):
        pref = f"model.language_model.layers.{li}.mlp.experts.{proj}"
        if not check_reader.has(pref + ".weight") or not check_reader.has(pref + ".weight_scale"):
          raise RuntimeError(f"Mixed checkpoint missing tensor for {pref}")
        has_s2 = check_reader.has(pref + ".weight_scale_2")
        if has_s2 != expect_nv:
          raise RuntimeError(f"Layer {li} {proj}: weight_scale_2={has_s2}, expected={expect_nv}")

    report: dict[str, object] = {
      "source_model": source_model,
      "source_mxfp8": str(mxfp8_dir),
      "source_nvfp4": str(nvfp4_dir),
      "out_dir": str(out_dir),
      "ple_fmt": ple_fmt,
      "skip_ple": skip_ple,
      "expert_fmt": fmt_label,
      "mxfp8_layers": sorted(mx_set),
      "nvfp4_layers": sorted(nv_set),
      "k_mxfp8": len(mx_set),
      "k_nvfp4": len(nv_set),
      "gpu_shards": n_out,
      "gpu_tensors": len(weight_map),
      "gpu_bytes": total_gpu_bytes,
      "gpu_gib": round(total_gpu_bytes / 1024**3, 3),
      "elapsed_s": round(time.perf_counter() - t_all, 1),
    }
    (stage_dir / "pack_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if rename_on_done:
      stage_dir.rename(out_dir)
    return report
  except BaseException:
    if rename_on_done:
      shutil.rmtree(stage_dir, ignore_errors=True)
    raise


def pack_from_gguf(
  gguf_path: Path,
  out_dir: Path,
  *,
  ple_fmt: str = "mxfp8",
  expert_fmt: str = "nvfp4",
  mxfp8_layers: str | set[int] | list[int] | tuple[int, ...] | None = None,
  tokenizer_dir: Path | None = None,
  require_tokenizer: bool = True,
) -> dict[str, object]:
  """Stream-convert a local GGUF v2/v3 file into packed Blackwell sm_121a shards + PLE binary atomically."""
  from tinygrad.llm.gguf import gguf_parse

  if expert_fmt not in ("nvfp4", "mxfp8", "mixed"):
    raise ValueError(f"Unsupported expert_fmt={expert_fmt!r}; expected 'nvfp4', 'mxfp8', or 'mixed'")

  gguf_path = Path(gguf_path)
  out_dir = Path(out_dir)
  if gguf_path.resolve().is_relative_to(out_dir.resolve()):
    raise ValueError(f"Source GGUF must be outside the output directory: {gguf_path}")
  original = _gguf_output_snapshot(out_dir)
  tok_copy_src: Path | None = None
  if tokenizer_dir is not None:
    tok_src = Path(tokenizer_dir)
    if not tok_src.is_dir():
      raise FileNotFoundError(f"Tokenizer directory not found: {tok_src}")
    missing = [fn for fn in REQUIRED_GGUF_TOKENIZER_FILES if not (tok_src / fn).is_file()]
    if missing:
      raise FileNotFoundError(f"Missing required tokenizer files in {tok_src}: {', '.join(missing)}")
    tok_copy_src = tok_src
  elif all((out_dir / fn).is_file() for fn in REQUIRED_GGUF_TOKENIZER_FILES):
    tok_copy_src = out_dir
  elif require_tokenizer:
    raise ValueError(
      "--tokenizer-dir with tiktoken.model and tokenizer_config.json is required for CLI/server loading "
      "(pass --allow-missing-tokenizer to pack weights only)"
    )

  if original and len(original) > 1 and "model.safetensors.index.json" not in original:
    if tok_copy_src is None or not tok_copy_src.samefile(out_dir):
      raise ValueError(f"Output directory contains existing files without a packed index: {out_dir}. Choose a new output directory.")

  t_all = time.perf_counter()
  out_dir.parent.mkdir(parents=True, exist_ok=True)
  stage_dir = out_dir.parent / f".{out_dir.name}.staging.{os.getpid()}.{time.time_ns()}"
  stage_dir.mkdir(parents=True, exist_ok=False)
  has_mtp = False
  try:
    for fn in (*META_FILES[1:], "tokenizer.json"):
      src_p = tok_copy_src / fn if tok_copy_src is not None else out_dir / fn
      if fn not in REQUIRED_GGUF_TOKENIZER_FILES and not src_p.is_file() and original and fn in original:
        src_p = out_dir / fn
      if src_p.is_file():
        shutil.copy2(src_p, stage_dir / fn)

    if require_tokenizer:
      load_qwen4_tokenizer(stage_dir)

    _ = Device["CUDA"]
    kv, entries = gguf_parse(gguf_path)
    arch = str(kv["general.architecture"])
    cfg_obj = _gguf_build_config(kv, entries)

    tc = cfg_obj["text_config"]
    hidden_size = int(tc["hidden_size"])
    num_layers = int(tc["num_hidden_layers"])
    nextn_layers = int(kv.get(f"{arch}.nextn_predict_layers", 0))
    hc_count = int(tc["hc_count"])
    hc_lowrank = int(tc["hc_lowrank"])
    h_k = int(tc["linear_num_key_heads"])
    d_k = int(tc["linear_key_head_dim"])
    h_v = int(tc["linear_num_value_heads"])
    d_v = int(tc["linear_value_head_dim"])
    qk_dim = h_k * d_k * 2
    conv_dim = qk_dim + h_v * d_v
    num_experts = int(tc["num_experts"])
    moe_inter = int(tc["moe_intermediate_size"])
    ple_layer_set = set(int(x) for x in tc["ple_layer_ids"])

    mx_set = _resolve_mxfp8_layer_set(expert_fmt, mxfp8_layers, num_layers)
    nv_set = set(range(num_layers)) - mx_set
    fmt_label = _format_expert_fmt_label(expert_fmt, mx_set, num_layers)

    cos: dict[str, list[float]] = {"mxfp8_dense": [], "ple": []}
    if mx_set:
      cos["mxfp8_experts"] = []
    if nv_set or expert_fmt == "nvfp4":
      cos["nvfp4_experts"] = []
    packed_shards: list[tuple[str, list[str], int]] = []
    (stage_dir / "config.json").write_text(json.dumps(cfg_obj, indent=2) + "\n", encoding="utf-8")

    # 1. Stream PLE table into flat aligned binary + ple_packed.json
    row_dim = PLE_ROW_DIM
    row_bytes = PLE_ROW_BYTES_BY_FMT[ple_fmt]
    ple_bin_name = f"ple_packed_{ple_fmt}.bin"
    ple_bin_path = stage_dir / ple_bin_name
    ple_entry = entries.get("per_layer_token_embd.weight")
    total_ple_rows = int(ple_entry[1][0]) if ple_entry is not None else 0
    ple_aligned_bytes = ((max(total_ple_rows, 1) * row_bytes + ALIGN_BYTES - 1) // ALIGN_BYTES) * ALIGN_BYTES
    scale2_val: float | None = None
    if ple_entry is not None:
      ple_fd = os.open(str(ple_bin_path), os.O_RDWR | os.O_CREAT | os.O_TRUNC, 0o664)
      try:
        os.ftruncate(ple_fd, ple_aligned_bytes)
        total_ple_rows, row_bytes, scale2_val = _pack_gguf_ple_table(ple_entry, ple_fd, ple_fmt, row_dim, cos["ple"])
        os.fsync(ple_fd)
      finally:
        os.close(ple_fd)
      drop_file_cache(ple_bin_path)

    sizes = [int(x) for x in kv.get(f"{arch}.ple.head_vocab_sizes", ())]
    offsets = ([0] + list(itertools.accumulate(sizes))[:-1]) if sizes else []
    ple_meta_out: dict[str, object] = {
      "format": f"qwen4_ple_{ple_fmt}_v1",
      "fmt": ple_fmt,
      "bin_file": ple_bin_name,
      "row_dim": row_dim,
      "row_bytes": row_bytes,
      "total_rows": total_ple_rows,
      "flat_offset": 0,
      "eos": int(kv.get(f"{arch}.ple.eos_token_id", tc["eos_token_id"])),
      "multipliers": [int(x) for x in kv.get(f"{arch}.ple.layer_multipliers", ())],
      "offsets": offsets,
      "sizes": sizes,
    }
    if scale2_val is not None:
      ple_meta_out["scale2"] = float(scale2_val)
    (stage_dir / "ple_packed.json").write_text(json.dumps(ple_meta_out, indent=2) + "\n", encoding="utf-8")

    # 2. Pack each decoder layer into its own safetensors shard
    for i in range(num_layers):
      g = f"blk.{i}"
      p = f"model.language_model.layers.{i}"
      ltype = str(tc["layer_types"][i])
      layer_tensors: dict[str, tuple[str, list[int], bytes]] = {}

      _pack_gguf_hc_pair(entries, g, p, hc_count, hc_lowrank, layer_tensors)

      if ltype == "linear_attention":
        fused_qkvg = f"{g}.attn_qkv_gate.weight"
        if fused_qkvg in entries:
          qkvg = _read_gguf_full_f32(entries[fused_qkvg])
          qkv_arr = np.array(qkvg[:conv_dim], copy=True)
          z_arr = qkvg[conv_dim:]
        else:
          qkv_arr = _read_gguf_full_f32(entries[f"{g}.attn_qkv.weight"]).copy()
          z_arr = _read_gguf_full_f32(entries[f"{g}.attn_gate.weight"])
        qkv_arr[qk_dim:] = _untile_gdn_v_heads(qkv_arr[qk_dim:], axis=0, h_k=h_k, h_v=h_v, head_dim=d_v)
        z_arr = _untile_gdn_v_heads(z_arr, axis=0, h_k=h_k, h_v=h_v, head_dim=d_v)
        _pack_dense_mxfp8_arr(qkv_arr, f"{p}.linear_attn.in_proj_qkv", layer_tensors, cos["mxfp8_dense"])
        _pack_dense_mxfp8_arr(z_arr, f"{p}.linear_attn.in_proj_z", layer_tensors, cos["mxfp8_dense"])

        fused_ba = f"{g}.ssm_beta_alpha.weight"
        if fused_ba in entries:
          ba = _read_gguf_full_f32(entries[fused_ba])
          b_arr, a_arr = ba[:h_v], ba[h_v : 2 * h_v]
        else:
          b_arr = _read_gguf_full_f32(entries[f"{g}.ssm_beta.weight"])
          a_arr = _read_gguf_full_f32(entries[f"{g}.ssm_alpha.weight"])
        _pack_dense_mxfp8_arr(
          _untile_gdn_v_heads(b_arr, axis=0, h_k=h_k, h_v=h_v),
          f"{p}.linear_attn.in_proj_b", layer_tensors, cos["mxfp8_dense"],
        )
        _pack_dense_mxfp8_arr(
          _untile_gdn_v_heads(a_arr, axis=0, h_k=h_k, h_v=h_v),
          f"{p}.linear_attn.in_proj_a", layer_tensors, cos["mxfp8_dense"],
        )

        out_arr = _untile_gdn_v_heads(
          _read_gguf_full_f32(entries[f"{g}.ssm_out.weight"]),
          axis=1, h_k=h_k, h_v=h_v, head_dim=d_v,
        )
        _pack_dense_mxfp8_arr(out_arr, f"{p}.linear_attn.out_proj", layer_tensors, cos["mxfp8_dense"])
        c_f32 = _read_gguf_full_f32(entries[f"{g}.ssm_conv1d.weight"]).copy()
        c_f32[qk_dim:] = _untile_gdn_v_heads(c_f32[qk_dim:], axis=0, h_k=h_k, h_v=h_v, head_dim=d_v)
        layer_tensors[f"{p}.linear_attn.conv1d.weight"] = np_array_to_st_dtype_and_bytes(c_f32, "BF16")
        a_f32 = _untile_gdn_v_heads(_read_gguf_full_f32(entries[f"{g}.ssm_a"]), axis=0, h_k=h_k, h_v=h_v)
        layer_tensors[f"{p}.linear_attn.A_log"] = np_array_to_st_dtype_and_bytes(np.log(np.maximum(-a_f32, 1e-30)).astype(np.float32))
        dt_f32 = _untile_gdn_v_heads(_read_gguf_full_f32(entries[f"{g}.ssm_dt.bias"]), axis=0, h_k=h_k, h_v=h_v)
        layer_tensors[f"{p}.linear_attn.dt_bias"] = np_array_to_st_dtype_and_bytes(dt_f32)
        layer_tensors[f"{p}.linear_attn.norm.weight"] = np_array_to_st_dtype_and_bytes(_read_gguf_full_f32(entries[f"{g}.ssm_norm.weight"]))
      else:
        _pack_gguf_qsa_block(entries, g, p, layer_tensors, cos["mxfp8_dense"])

      if (i + 1) in ple_layer_set:
        fused_ple_kv = next((k for k in (f"{g}.ple_kv.weight", f"{g}.ple.kv.weight") if k in entries), None)
        if fused_ple_kv is not None:
          kv_arr = _read_gguf_full_f32(entries[fused_ple_kv])
          k_width = hc_count * hidden_size
          ple_k_f32 = np.ascontiguousarray(kv_arr[:k_width])
          ple_v_f32 = np.ascontiguousarray(kv_arr[k_width:])
        else:
          ple_k_f32 = _read_gguf_full_f32(entries[_gguf_pick(entries, f"{g}.ple_key.weight", f"{g}.ple.key.weight")])
          ple_v_f32 = _read_gguf_full_f32(entries[_gguf_pick(entries, f"{g}.ple_value.weight", f"{g}.ple.value.weight")])
        layer_tensors[f"{p}.ple.key_proj.weight"] = np_array_to_st_dtype_and_bytes(ple_k_f32, "BF16")
        layer_tensors[f"{p}.ple.value_proj.weight"] = np_array_to_st_dtype_and_bytes(ple_v_f32, "BF16")
        for g_nm, h_nm in (("norm_key", "norm_key"), ("norm_query", "norm_query"), ("norm_conv", "norm_conv")):
          nk = _gguf_pick(entries, f"{g}.ple_{g_nm}.weight", f"{g}.ple.{g_nm}.weight")
          layer_tensors[f"{p}.ple.{h_nm}.weight"] = np_array_to_st_dtype_and_bytes(_read_gguf_full_f32(entries[nk]) - 1.0)
        ck = _gguf_pick(entries, f"{g}.ple_conv1d.weight", f"{g}.ple.conv1d.weight")
        layer_tensors[f"{p}.ple.conv1d.weight"] = np_array_to_st_dtype_and_bytes(_read_gguf_full_f32(entries[ck]), "BF16")

      layer_efmt = "mxfp8" if i in mx_set else "nvfp4"
      layer_cos_key = "mxfp8_experts" if layer_efmt == "mxfp8" else "nvfp4_experts"
      _pack_gguf_moe_block(
        entries, g, p, hidden_size, num_experts, moe_inter, layer_tensors,
        cos["mxfp8_dense"], cos[layer_cos_key], expert_fmt=layer_efmt,
      )

      sh_name = f"packed-{i + 1:05d}.safetensors"
      sh_bytes = write_safetensors(
        stage_dir / sh_name,
        layer_tensors,
        metadata={"format": "qwen4_35b_a3b_sm121a_v1", "ple_fmt": ple_fmt, "expert_fmt": fmt_label},
      )
      packed_shards.append((sh_name, sorted(layer_tensors.keys()), sh_bytes))
      del layer_tensors
      gc.collect()

    # 3. Optional NextN / 1-layer Hybrid MTP block (blk.{num_layers})
    mtp_g = f"blk.{num_layers}"
    if nextn_layers >= 1 and f"{mtp_g}.attn_q.weight" in entries and f"{mtp_g}.nextn.enorm.weight" in entries:
      has_mtp = True
      mp = "mtp.layers.0"
      mtp_tensors: dict[str, tuple[str, list[int], bytes]] = {}
      _pack_gguf_hc_pair(entries, mtp_g, mp, hc_count, hc_lowrank, mtp_tensors)
      _pack_gguf_qsa_block(entries, mtp_g, mp, mtp_tensors, cos["mxfp8_dense"])
      mtp_efmt = "nvfp4" if expert_fmt == "mixed" else expert_fmt
      mtp_cos_key = "mxfp8_experts" if mtp_efmt == "mxfp8" else "nvfp4_experts"
      _pack_gguf_moe_block(
        entries, mtp_g, mp, hidden_size, num_experts, moe_inter, mtp_tensors,
        cos["mxfp8_dense"], cos[mtp_cos_key], expert_fmt=mtp_efmt,
      )

      mtp_tensors["mtp.pre_fc_norm_embedding.weight"] = np_array_to_st_dtype_and_bytes(
        _read_gguf_full_f32(entries[f"{mtp_g}.nextn.enorm.weight"]) - 1.0,
      )
      mtp_tensors["mtp.pre_fc_norm_hidden.weight"] = np_array_to_st_dtype_and_bytes(
        _read_gguf_full_f32(entries[f"{mtp_g}.nextn.hnorm.weight"]) - 1.0,
      )
      if f"{mtp_g}.nextn.eh_proj.weight" in entries:
        eh_f32 = _read_gguf_full_f32(entries[f"{mtp_g}.nextn.eh_proj.weight"])
        assert eh_f32.shape == (hidden_size, 2 * hidden_size), f"Unexpected nextn.eh_proj shape {eh_f32.shape}"
        fc_e_f32 = np.ascontiguousarray(eh_f32[:, :hidden_size])
        fc_h_f32 = np.ascontiguousarray(eh_f32[:, hidden_size : 2 * hidden_size])
      else:
        fc_e_f32 = _read_gguf_full_f32(entries[f"{mtp_g}.nextn.fc_embedding.weight"])
        fc_h_f32 = _read_gguf_full_f32(entries[f"{mtp_g}.nextn.fc_hidden.weight"])
      mtp_tensors["mtp.fc_embedding.weight"] = np_array_to_st_dtype_and_bytes(fc_e_f32, "BF16")
      mtp_tensors["mtp.fc_hidden.weight"] = np_array_to_st_dtype_and_bytes(fc_h_f32, "BF16")
      mtp_tensors["mtp.hyper_connection_mixer.hc_norm.weight"] = np_array_to_st_dtype_and_bytes(
        _read_gguf_full_f32(entries[f"{mtp_g}.nextn.hc_head_norm.weight"]) - 1.0,
      )
      mtp_tensors["mtp.hyper_connection_mixer.input_mix_weight_down.weight"] = np_array_to_st_dtype_and_bytes(
        _read_gguf_full_f32(entries[f"{mtp_g}.nextn.hc_head_down.weight"]), "BF16",
      )
      mtp_tensors["mtp.hyper_connection_mixer.input_mix_weight_up.weight"] = np_array_to_st_dtype_and_bytes(
        _read_gguf_full_f32(entries[f"{mtp_g}.nextn.hc_head_up.weight"]), "BF16",
      )

      mtp_sh_name = f"packed-{num_layers + 1:05d}.safetensors"
      mtp_sh_bytes = write_safetensors(
        stage_dir / mtp_sh_name,
        mtp_tensors,
        metadata={"format": "qwen4_35b_a3b_sm121a_v1", "ple_fmt": ple_fmt, "expert_fmt": fmt_label},
      )
      packed_shards.append((mtp_sh_name, sorted(mtp_tensors.keys()), mtp_sh_bytes))
      del mtp_tensors
      gc.collect()

    # 4. Top-level embed, final hyper-connection mixer, and lm_head shard
    top_tensors: dict[str, tuple[str, list[int], bytes]] = {}
    emb_f32 = _read_gguf_full_f32(entries["token_embd.weight"])
    top_tensors["model.language_model.embed_tokens.weight"] = np_array_to_st_dtype_and_bytes(emb_f32, "BF16")
    out_f32 = _read_gguf_full_f32(entries["output.weight"]) if "output.weight" in entries else emb_f32
    top_tensors["lm_head.weight"] = np_array_to_st_dtype_and_bytes(out_f32, "BF16")
    del emb_f32, out_f32
    on_k = _gguf_pick(entries, "output_hc_norm.weight", "output_hc.norm.weight")
    od_k = _gguf_pick(entries, "output_hc_down.weight", "output_hc.down.weight")
    ou_k = _gguf_pick(entries, "output_hc_up.weight", "output_hc.up.weight")
    top_tensors["model.language_model.hyper_connection_mixer.hc_norm.weight"] = np_array_to_st_dtype_and_bytes(_read_gguf_full_f32(entries[on_k]) - 1.0)
    top_tensors["model.language_model.hyper_connection_mixer.input_mix_weight_down.weight"] = np_array_to_st_dtype_and_bytes(_read_gguf_full_f32(entries[od_k]), "BF16")
    top_tensors["model.language_model.hyper_connection_mixer.input_mix_weight_up.weight"] = np_array_to_st_dtype_and_bytes(_read_gguf_full_f32(entries[ou_k]), "BF16")

    top_idx = num_layers + (2 if has_mtp else 1)
    top_name = f"packed-{top_idx:05d}.safetensors"
    top_bytes = write_safetensors(
      stage_dir / top_name,
      top_tensors,
      metadata={"format": "qwen4_35b_a3b_sm121a_v1", "ple_fmt": ple_fmt, "expert_fmt": fmt_label},
    )
    packed_shards.append((top_name, sorted(top_tensors.keys()), top_bytes))
    del top_tensors, kv, entries
    gc.collect()

    n_out = len(packed_shards)
    weight_map: dict[str, str] = {}
    total_gpu_bytes = 0
    for idx_o, (old_name, keys, nbytes) in enumerate(packed_shards, 1):
      final_name = f"model-{idx_o:05d}-of-{n_out:05d}.safetensors"
      old_p = stage_dir / old_name
      new_p = stage_dir / final_name
      if old_p.exists() and old_p != new_p:
        old_p.replace(new_p)
      for k in keys:
        weight_map[k] = final_name
      total_gpu_bytes += nbytes

    index_meta: dict[str, object] = {
      "format": "qwen4_35b_a3b_sm121a_v1",
      "source_model": str(gguf_path),
      "ple_fmt": ple_fmt,
      "expert_fmt": fmt_label,
      "total_size": total_gpu_bytes,
    }
    if expert_fmt == "mixed":
      index_meta["mxfp8_layers"] = sorted(mx_set)
      index_meta["nvfp4_layers"] = sorted(nv_set)
    index_obj = {"metadata": index_meta, "weight_map": weight_map}
    (stage_dir / "model.safetensors.index.json").write_text(json.dumps(index_obj, indent=2) + "\n", encoding="utf-8")

    def _stats(vals: list[float]) -> dict[str, float]:
      return {"count": len(vals), "min": min(vals), "median": median(vals), "max": max(vals)} if vals else {}

    report: dict[str, object] = {
      "source_model": str(gguf_path),
      "out_dir": str(out_dir),
      "ple_fmt": ple_fmt,
      "expert_fmt": fmt_label,
      "ple_bytes": ple_aligned_bytes,
      "ple_gib": round(ple_aligned_bytes / 1024**3, 3),
      "has_mtp": has_mtp,
      "gpu_shards": n_out,
      "gpu_tensors": len(weight_map),
      "gpu_bytes": total_gpu_bytes,
      "gpu_gib": round(total_gpu_bytes / 1024**3, 3),
      "quant_cos": {k: _stats(v) for k, v in cos.items()},
      "elapsed_s": round(time.perf_counter() - t_all, 1),
    }
    if expert_fmt == "mixed":
      report["mxfp8_layers"] = sorted(mx_set)
      report["nvfp4_layers"] = sorted(nv_set)
    (stage_dir / "pack_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
  except BaseException:
    shutil.rmtree(stage_dir, ignore_errors=True)
    raise

  try:
    _publish_gguf(stage_dir, out_dir, original)
  except (OSError, ValueError, RuntimeError):
    shutil.rmtree(stage_dir, ignore_errors=True)
    raise
  if original is not None:
    for name in original.keys() - {"."}:
      (stage_dir / name).unlink()
    stage_dir.rmdir()
  return report


def _read_range_retry(
  rel_path: str,
  start: int,
  size: int,
  *,
  checkpoint: Checkpoint = QWEN4_35B_A3B,
  max_attempts: int = 5,
) -> bytes:
  last_err: Exception | None = None
  for attempt in range(max_attempts):
    try:
      return read_range(rel_path, start, size, checkpoint=checkpoint)
    except Exception as e:
      last_err = e
      if attempt + 1 < max_attempts:
        time.sleep(min(8.0, float(1 << attempt)))
  assert last_err is not None
  raise last_err


def pack_vision_only(
  out_dir: Path,
  raw_dir: Path | None = None,
  checkpoint: Checkpoint = QWEN4_35B_A3B,
) -> dict[str, object]:
  """Stream-pack only `model.visual.*` tensors via HTTP Range into `<out_dir>/visual.safetensors`."""
  t0 = time.perf_counter()
  out_dir.mkdir(parents=True, exist_ok=True)
  config_path = out_dir / "config.json"
  merged_config = None
  if config_path.is_file():
    packed_config = json.loads(config_path.read_text(encoding="utf-8"))
    if "vision_config" not in packed_config:
      vision_config = fetch_json("config.json", checkpoint=checkpoint).get("vision_config")
      if not isinstance(vision_config, dict) or not vision_config:
        raise ValueError("Checkpoint config.json is missing a nonempty vision_config")
      hidden_size = packed_config.get("text_config", {}).get("hidden_size")
      if hidden_size is not None and vision_config.get("out_hidden_size", hidden_size) != hidden_size:
        raise ValueError("Checkpoint vision_config.out_hidden_size differs from packed text_config.hidden_size")
      merged_config = {**packed_config, "vision_config": vision_config}
  for fn in VISION_META_FILES:
    dst = out_dir / fn
    if not dst.is_file():
      dst.write_bytes(read_file_bytes(fn, checkpoint=checkpoint))
      print(f"[vision-meta] downloaded {fn} ({dst.stat().st_size:,} B)", flush=True)

  src_idx_path = (raw_dir / "source_index.json") if raw_dir is not None else None
  if src_idx_path is not None and src_idx_path.is_file():
    src_idx_data = json.loads(src_idx_path.read_text(encoding="utf-8"))
  else:
    src_idx_data = fetch_json("model.safetensors.index.json", checkpoint=checkpoint)

  weight_map: dict[str, str] = src_idx_data.get("weight_map", {})
  vis_by_shard: dict[str, list[str]] = {}
  for tname, sh_name in weight_map.items():
    if tname.startswith("model.visual."):
      vis_by_shard.setdefault(sh_name, []).append(tname)
  if not vis_by_shard:
    raise RuntimeError("No model.visual.* tensors found in checkpoint index")

  vis_tensors: dict[str, tuple[str, list[int], bytes]] = {}
  max_chunk_bytes = 64 * 1024 * 1024
  total_raw_bytes = 0
  range_requests = 0

  for sh_name in sorted(vis_by_shard.keys()):
    sh = Shard(sh_name, checkpoint=checkpoint)
    spans: list[tuple[int, int, str, str, list[int]]] = []
    for tname in vis_by_shard[sh_name]:
      meta = sh.tensor_meta(tname)
      s_off, e_off = int(meta["data_offsets"][0]), int(meta["data_offsets"][1])
      dt = str(meta["dtype"])
      shape = [int(x) for x in meta["shape"]]
      expected_len = math.prod(shape) * DTYPE_BYTES[dt]
      if e_off - s_off != expected_len:
        raise ValueError(f"{tname} byte size mismatch: {e_off - s_off} != {expected_len}")
      spans.append((s_off, e_off, tname, dt, shape))
    spans.sort(key=lambda it: it[0])

    # Coalesce contiguous tensor ranges into <= 64 MiB HTTP Range spans.
    groups: list[tuple[int, int, list[tuple[int, int, str, str, list[int]]]]] = []
    for item in spans:
      s_off, e_off, _, _, _ = item
      if (
        groups
        and s_off == groups[-1][1]
        and (e_off - groups[-1][0]) <= max_chunk_bytes
      ):
        g_start, _, g_items = groups[-1]
        g_items.append(item)
        groups[-1] = (g_start, e_off, g_items)
      else:
        groups.append((s_off, e_off, [item]))

    shard_bytes = 0
    for g_start, g_end, g_items in groups:
      buf = _read_range_retry(sh_name, sh.data_start + g_start, g_end - g_start, checkpoint=checkpoint)
      range_requests += 1
      shard_bytes += len(buf)
      for s_off, e_off, tname, dt, shape in g_items:
        vis_tensors[tname] = (dt, shape, buf[s_off - g_start:e_off - g_start])
    total_raw_bytes += shard_bytes
    print(
      f"  [vision-dl] {sh_name}: {len(spans)} tensors, {shard_bytes / 1024**2:.2f} MiB "
      f"({len(groups)} Range reqs)",
      flush=True,
    )

  vis_tensors = _dequantize_visual_tensors_to_bf16(vis_tensors)
  out_path = out_dir / "visual.safetensors"
  written_bytes = write_safetensors(
    out_path,
    vis_tensors,
    metadata={"format": "qwen4_35b_a3b_vision_v1", "source_model": checkpoint.model},
  )
  if merged_config is not None:
    tmp = NamedTemporaryFile(mode="w", encoding="utf-8", dir=out_dir, delete=False)
    config_tmp = Path(tmp.name)
    try:
      with tmp:
        json.dump(merged_config, tmp, indent=2)
        tmp.write("\n")
        os.fchmod(tmp.fileno(), config_path.stat().st_mode & 0o777)
      config_tmp.replace(config_path)
    finally:
      config_tmp.unlink(missing_ok=True)
  vis_count = len(vis_tensors)
  del vis_tensors
  gc.collect()

  report = {
    "source_model": checkpoint.model,
    "out_path": str(out_path),
    "visual_tensors": vis_count,
    "shards": sorted(vis_by_shard.keys()),
    "range_requests": range_requests,
    "raw_bytes": total_raw_bytes,
    "file_bytes": written_bytes,
    "file_mib": round(written_bytes / 1024**2, 2),
    "elapsed_s": round(time.perf_counter() - t0, 2),
  }
  print("\n=== PACK VISION COMPLETE ===", flush=True)
  print(json.dumps(report, indent=2), flush=True)
  return report


def main() -> None:
  ap = argparse.ArgumentParser(description=__doc__)
  ap.add_argument("--repo", default=QWEN4_35B_A3B.model, help="Hugging Face source model repo")
  ap.add_argument("--revision", default=QWEN4_35B_A3B.revision, help="Hugging Face git revision/branch")
  ap.add_argument("--out-dir", type=Path, default=Path(os.environ.get("QWEN4_MODEL_DIR", "./models/qwen4-35b-a3b/packed")))
  ap.add_argument("--raw-dir", type=Path, default=None, help="Raw BF16 shard cache directory (mutually exclusive with --gguf)")
  ap.add_argument("--gguf", type=Path, default=None, help="Local GGUF v2/v3 file to pack directly into sm_121a shards")
  ap.add_argument("--tokenizer-dir", type=Path, default=None, help="Directory containing tiktoken.model and tokenizer_config.json to copy")
  ap.add_argument(
    "--allow-missing-tokenizer", action="store_true", default=False,
    help="Allow --gguf conversion without tiktoken.model/tokenizer_config.json (weights-only output)",
  )
  ap.add_argument("--ple-fmt", choices=("mxfp8", "nvfp4", "bf16"), default=None, help="PLE output format (default: nvfp4 for NVFP4-PLE sources, else mxfp8)")
  ap.add_argument("--expert-fmt", choices=("nvfp4", "mxfp8", "mixed"), default="nvfp4")
  ap.add_argument("--mxfp8-layers", default=None, help="Layer spec kept in MXFP8 when --expert-fmt mixed or --mix-from-mxfp8 (e.g. '0-13')")
  ap.add_argument("--mix-from-mxfp8", type=Path, default=None, help="Standalone remix source packed MXFP8 directory (requires --mix-from-nvfp4)")
  ap.add_argument("--mix-from-nvfp4", type=Path, default=None, help="Standalone remix source packed NVFP4 directory (requires --mix-from-mxfp8)")
  ap.add_argument("--skip-ple", action="store_true", default=False, help="Omit copying PLE table when assembling a mixed checkpoint (use --ple-dir at runtime)")
  ap.add_argument("--keep-raw", action="store_true", default=False, help="Keep raw BF16 shards instead of deleting after packing")
  ap.add_argument("--include-vision", action="store_true", default=False)
  ap.add_argument("--pack-vision", action="store_true", default=False, help="Stream-pack ONLY model.visual.* tensors via HTTP Range into <out-dir>/visual.safetensors")
  args = ap.parse_args()

  if args.mix_from_mxfp8 is not None or args.mix_from_nvfp4 is not None:
    if args.mix_from_mxfp8 is None or args.mix_from_nvfp4 is None:
      raise ValueError("--mix-from-mxfp8 and --mix-from-nvfp4 must be passed together")
    if args.gguf is not None or args.raw_dir is not None or args.pack_vision:
      raise ValueError("--mix-from-* is mutually exclusive with --gguf, --raw-dir, and --pack-vision")
    if args.expert_fmt not in ("nvfp4", "mixed"):
      raise ValueError("--mix-from-* builds a mixed checkpoint; omit --expert-fmt or pass --expert-fmt mixed")
    report = pack_mixed_from_packed(
      args.mix_from_mxfp8,
      args.mix_from_nvfp4,
      args.out_dir,
      mxfp8_layers=args.mxfp8_layers if args.mxfp8_layers is not None else "0-13",
      skip_ple=args.skip_ple,
    )
    print("\n=== MIX PACK COMPLETE ===", flush=True)
    print(json.dumps(report, indent=2), flush=True)
    return

  if args.gguf is not None:
    if args.raw_dir is not None:
      raise ValueError("--gguf and --raw-dir are mutually exclusive")
    if args.pack_vision:
      raise ValueError("--gguf and --pack-vision are mutually exclusive")
    report = pack_from_gguf(
      args.gguf,
      args.out_dir,
      ple_fmt=args.ple_fmt or "mxfp8",
      expert_fmt=args.expert_fmt,
      mxfp8_layers=args.mxfp8_layers,
      tokenizer_dir=args.tokenizer_dir,
      require_tokenizer=not args.allow_missing_tokenizer,
    )
    print("\n=== PACK GGUF COMPLETE ===", flush=True)
    print(json.dumps(report, indent=2), flush=True)
    return

  ckpt = Checkpoint(model=args.repo, revision=args.revision, count=QWEN4_35B_A3B.count)
  out_dir: Path = args.out_dir
  raw_dir: Path = args.raw_dir if args.raw_dir is not None else Path(os.environ.get("QWEN4_RAW_DIR", "./models/qwen4-35b-a3b/raw"))
  if args.pack_vision:
    pack_vision_only(out_dir, raw_dir=raw_dir, checkpoint=ckpt)
    return
  out_dir.mkdir(parents=True, exist_ok=True)
  raw_dir.mkdir(parents=True, exist_ok=True)
  stream_delete_raw = not args.keep_raw
  skip_vision = not args.include_vision

  # Initialize CUDA context upfront
  _ = Device["CUDA"]

  # 1. Fetch metadata & tokenizer files
  for fn in META_FILES:
    dst = out_dir / fn
    if not dst.is_file():
      dst.write_bytes(read_file_bytes(fn, checkpoint=ckpt))
      print(f"[meta] downloaded {fn} ({dst.stat().st_size:,} B)", flush=True)

  src_idx_path = raw_dir / "source_index.json"
  if not src_idx_path.is_file():
    src_idx_data = fetch_json("model.safetensors.index.json", checkpoint=ckpt)
    src_idx_path.write_text(json.dumps(src_idx_data, indent=2), encoding="utf-8")
  else:
    src_idx_data = json.loads(src_idx_path.read_text(encoding="utf-8"))

  cfg = json.loads((out_dir / "config.json").read_text(encoding="utf-8"))
  tc = cfg["text_config"]
  num_layers = int(tc.get("num_hidden_layers", 40))
  mx_set = _resolve_mxfp8_layer_set(args.expert_fmt, args.mxfp8_layers, num_layers)
  nv_set = set(range(num_layers)) - mx_set
  fmt_label = _format_expert_fmt_label(args.expert_fmt, mx_set, num_layers)
  num_experts = int(tc.get("num_experts", 256))
  eos = tc["eos_token_id"]
  eos = int(eos[0] if isinstance(eos, list) else eos)
  split_parts = int(tc.get("split_ngram_parts", 128))
  rows_per_shard = 1_250_028
  total_ple_rows = split_parts * rows_per_shard
  row_dim = PLE_ROW_DIM
  is_nvfp4_ple_src = (
    (PLE_WEIGHT_SCALE_2_KEY in src_idx_data.get("weight_map", {}))
    or (tc.get("ple_embedding_dtype") == "nvfp4")
  )
  ple_fmt = args.ple_fmt if args.ple_fmt is not None else ("nvfp4" if is_nvfp4_ple_src else "mxfp8")
  row_bytes = PLE_ROW_BYTES_BY_FMT[ple_fmt]
  ple_bin_name = f"ple_packed_{ple_fmt}.bin"
  ple_bin_path = out_dir / ple_bin_name
  ple_aligned_bytes = ((total_ple_rows * row_bytes + ALIGN_BYTES - 1) // ALIGN_BYTES) * ALIGN_BYTES

  ple_fd = os.open(str(ple_bin_path), os.O_RDWR | os.O_CREAT, 0o664)
  if os.fstat(ple_fd).st_size < ple_aligned_bytes:
    os.ftruncate(ple_fd, ple_aligned_bytes)

  # 2. Load resume progress
  prog_path = out_dir / "pack_progress.json"
  if prog_path.is_file():
    prog = json.loads(prog_path.read_text(encoding="utf-8"))
  else:
    prog = {"done": {}, "ple_meta": {}, "cos": {"mxfp8_dense": [], "ple": []}}
  prog_cos = prog.setdefault("cos", {})
  if mx_set:
    prog_cos.setdefault("mxfp8_experts", [])
  if nv_set or args.expert_fmt == "nvfp4":
    prog_cos.setdefault("nvfp4_experts", [])

  # Prefetch PLE weight_scale_2 upfront when converting an NVFP4-PLE checkpoint to MXFP8/BF16
  if is_nvfp4_ple_src and ple_fmt != "nvfp4" and "scale2" not in prog["ple_meta"]:
    s2_shard = src_idx_data.get("weight_map", {}).get(PLE_WEIGHT_SCALE_2_KEY)
    if s2_shard is None:
      raise ValueError(f"Source checkpoint indicates NVFP4 PLE but {PLE_WEIGHT_SCALE_2_KEY} is missing from index")
    local_s2_path = raw_dir / s2_shard
    local_ckpt_env = os.environ.get("QWEN4_CHECKPOINT_DIR")
    if local_s2_path.is_file():
      s2_arr = SafetensorsReader(local_s2_path).read_f32(PLE_WEIGHT_SCALE_2_KEY).reshape(-1)
    elif local_ckpt_env and (Path(local_ckpt_env) / s2_shard).is_file():
      s2_arr = SafetensorsReader(Path(local_ckpt_env) / s2_shard).read_f32(PLE_WEIGHT_SCALE_2_KEY).reshape(-1)
    else:
      s2_bytes = Shard(s2_shard, checkpoint=ckpt).tensor_bytes(PLE_WEIGHT_SCALE_2_KEY)
      s2_arr = np.frombuffer(s2_bytes, dtype=np.float32).reshape(-1)
    if s2_arr.size != 1 or not math.isfinite(float(s2_arr[0])) or float(s2_arr[0]) <= 0.0:
      raise ValueError(f"Invalid prefetched {PLE_WEIGHT_SCALE_2_KEY}: {s2_arr.tolist()}")
    prog["ple_meta"]["scale2"] = float(s2_arr[0])

  shard_sizes = _fetch_shard_sizes(ckpt)
  all_shards = sorted(set(src_idx_data["weight_map"].values()))
  pending_shards = [sh for sh in all_shards if sh not in prog["done"]]
  print(f"[pack] {ckpt.model} -> {out_dir} | expert_fmt={fmt_label} | ple_fmt={ple_fmt} ({ple_aligned_bytes/1024**3:.3f} GiB) | pending={len(pending_shards)}/{len(all_shards)} shards", flush=True)

  t_all = time.perf_counter()
  try:
    with ThreadPoolExecutor(max_workers=1) as dl_pool:
      next_fut = None
      if pending_shards:
        sh0 = pending_shards[0]
        next_fut = dl_pool.submit(_download_shard, sh0, raw_dir, shard_sizes.get(sh0, 0), ckpt)

      for idx_i, sh_name in enumerate(pending_shards):
        assert next_fut is not None
        raw_path = next_fut.result()
        # Immediately kick off download of next shard while GPU packs this one
        if idx_i + 1 < len(pending_shards):
          sh_next = pending_shards[idx_i + 1]
          next_fut = dl_pool.submit(_download_shard, sh_next, raw_dir, shard_sizes.get(sh_next, 0), ckpt)
        else:
          next_fut = None

        t_sh = time.perf_counter()
        reader = SafetensorsReader(raw_path)
        out_tensors, ple_count, exp_count, mx_count, pass_count = _pack_hf_shard(
          reader, ple_fd, prog,
          ple_fmt=ple_fmt,
          rows_per_shard=rows_per_shard,
          row_dim=row_dim,
          num_experts=num_experts,
          expert_fmt=args.expert_fmt,
          mx_set=mx_set,
          skip_vision=skip_vision,
        )

        packed_shard_name = None
        packed_bytes = 0
        packed_keys: list[str] = []
        if out_tensors:
          m_num = re.search(r"model-(\d+)-of-", sh_name)
          snum = int(m_num.group(1)) if m_num else (idx_i + 1)
          packed_shard_name = f"packed-{snum:05d}.safetensors"
          packed_bytes = write_safetensors(
            out_dir / packed_shard_name,
            out_tensors,
            metadata={"format": "qwen4_35b_a3b_sm121a_v1", "ple_fmt": ple_fmt, "expert_fmt": fmt_label},
          )
          packed_keys = sorted(out_tensors.keys())
        del out_tensors, reader
        gc.collect()

        drop_file_cache(raw_path)
        if stream_delete_raw:
          raw_path.unlink(missing_ok=True)

        prog["done"][sh_name] = {
          "packed_shard": packed_shard_name,
          "packed_bytes": packed_bytes,
          "keys": packed_keys,
        }
        tmp_prog = prog_path.with_suffix(".json.tmp")
        tmp_prog.write_text(json.dumps(prog), encoding="utf-8")
        tmp_prog.replace(prog_path)

        dt_sh = time.perf_counter() - t_sh
        done_n = len(prog["done"])
        elapsed = time.perf_counter() - t_all
        eta = elapsed * (len(pending_shards) - idx_i - 1) / (idx_i + 1)
        print(
          f"[pack {done_n:2d}/{len(all_shards)}] {sh_name} -> {packed_shard_name or 'PLE-only'} "
          f"(ple={ple_count}, exp={exp_count}, mx={mx_count}, pass={pass_count}, "
          f"{packed_bytes/1024**3:.2f} GiB, pack={dt_sh:.1f}s, ETA={eta/60:.1f}m)",
          flush=True,
        )

    os.fsync(ple_fd)
  finally:
    os.close(ple_fd)
  drop_file_cache(ple_bin_path)

  # 3. Finalize index, ple_packed.json, and pack_report.json
  packed_shards = sorted(
    (info["packed_shard"], info["keys"], info["packed_bytes"])
    for info in prog["done"].values()
    if info["packed_shard"] is not None
  )
  n_out = len(packed_shards)
  weight_map: dict[str, str] = {}
  total_gpu_bytes = 0
  for i, (old_name, keys, nbytes) in enumerate(packed_shards, 1):
    final_name = f"model-{i:05d}-of-{n_out:05d}.safetensors"
    old_p = out_dir / old_name
    new_p = out_dir / final_name
    if old_p.exists() and old_p != new_p:
      old_p.replace(new_p)
    for k in keys:
      weight_map[k] = final_name
    total_gpu_bytes += nbytes

  index_meta: dict[str, object] = {
    "format": "qwen4_35b_a3b_sm121a_v1",
    "source_model": ckpt.model,
    "ple_fmt": ple_fmt,
    "expert_fmt": fmt_label,
    "total_size": total_gpu_bytes,
  }
  if args.expert_fmt == "mixed":
    index_meta["mxfp8_layers"] = sorted(mx_set)
    index_meta["nvfp4_layers"] = sorted(nv_set)
  index_obj = {"metadata": index_meta, "weight_map": weight_map}
  (out_dir / "model.safetensors.index.json").write_text(json.dumps(index_obj, indent=2) + "\n", encoding="utf-8")

  ple_meta_out: dict[str, object] = {
    "format": f"qwen4_ple_{ple_fmt}_v1",
    "fmt": ple_fmt,
    "bin_file": ple_bin_name,
    "row_dim": row_dim,
    "row_bytes": row_bytes,
    "total_rows": total_ple_rows,
    "flat_offset": 0,
    "eos": eos,
    "multipliers": prog["ple_meta"]["multipliers"],
    "offsets": prog["ple_meta"]["offsets"],
    "sizes": prog["ple_meta"]["sizes"],
  }
  if ple_fmt == "nvfp4":
    scale2_final = prog["ple_meta"].get("scale2")
    if scale2_final is None or not math.isfinite(float(scale2_final)) or float(scale2_final) <= 0.0:
      raise ValueError(f"Missing/invalid {PLE_WEIGHT_SCALE_2_KEY} for nvfp4 ple_packed.json: {scale2_final!r}")
    ple_meta_out["scale2"] = float(scale2_final)
  (out_dir / "ple_packed.json").write_text(json.dumps(ple_meta_out, indent=2) + "\n", encoding="utf-8")

  def _stats(vals: list[float]) -> dict[str, float]:
    if not vals:
      return {}
    return {"count": len(vals), "min": min(vals), "median": median(vals), "max": max(vals)}

  report: dict[str, object] = {
    "source_model": ckpt.model,
    "out_dir": str(out_dir),
    "ple_fmt": ple_fmt,
    "expert_fmt": fmt_label,
    "ple_bytes": ple_aligned_bytes,
    "ple_gib": round(ple_aligned_bytes / 1024**3, 3),
    "gpu_shards": n_out,
    "gpu_tensors": len(weight_map),
    "gpu_bytes": total_gpu_bytes,
    "gpu_gib": round(total_gpu_bytes / 1024**3, 3),
    "quant_cos": {k: _stats(v) for k, v in prog["cos"].items()},
    "elapsed_s": round(time.perf_counter() - t_all, 1),
  }
  if args.expert_fmt == "mixed":
    report["mxfp8_layers"] = sorted(mx_set)
    report["nvfp4_layers"] = sorted(nv_set)
  (out_dir / "pack_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
  prog_path.unlink(missing_ok=True)
  if stream_delete_raw:
    try:
      src_idx_path.unlink(missing_ok=True)
      raw_dir.rmdir()
    except OSError:
      pass
  print("\n=== PACK COMPLETE ===", flush=True)
  print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
  main()
