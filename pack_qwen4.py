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
import gc
import json
import math
import os
from pathlib import Path
import re
from statistics import median
import subprocess
import time

import numpy as np
from tinygrad import Device, Tensor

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
  bf16_bytes_to_f32,
  drop_file_cache,
  f32_to_bf16_u16,
  np_array_to_st_dtype_and_bytes,
  write_safetensors,
)

META_FILES = (
  "config.json",
  "generation_config.json",
  "tiktoken.model",
  "tokenizer_config.json",
  "encoding_qwen4.py",
)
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
PLE_WEIGHT_SCALE_KEY = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.weight_scale"
MODELOPT_EXP_RE = re.compile(
  r"^(model\.language_model\.layers\.\d+\.mlp\.experts)\.(\d+)\.(gate_proj|up_proj|down_proj)\.(weight|weight_scale|weight_scale_2|input_scale)$"
)


def _cos_sim(a: np.ndarray, b: np.ndarray) -> float:
  af = a.astype(np.float64).reshape(-1)
  bf = b.astype(np.float64).reshape(-1)
  return float(np.dot(af, bf) / (np.linalg.norm(af) * np.linalg.norm(bf) + 1e-18))


def _fetch_shard_sizes(checkpoint: Checkpoint = QWEN4_35B_A3B) -> dict[str, int]:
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
) -> None:
  meta = reader.meta(tname)
  shape = tuple(meta["shape"])
  dt = str(meta["dtype"])
  assert shape == (rows_per_shard, row_dim), f"Unexpected PLE shard shape {shape}"
  row_bytes = PLE_ROW_BYTES_BY_FMT[ple_fmt]
  chunk_rows = 131072
  base_off = shard_idx * rows_per_shard * row_bytes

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


def _pack_routed_gate_up(
  reader: SafetensorsReader,
  tname: str,
  out_tensors: dict[str, tuple[str, list[int], bytes]],
  cos_out: list[float],
) -> None:
  E, two_inter, D = (int(x) for x in reader.meta(tname)["shape"])
  inter = two_inter // 2
  assert two_inter == 2 * inter and D % 16 == 0
  stem = tname[:-len("gate_up_proj")]
  wg = np.empty((E, inter, D // 2), dtype=np.uint8)
  sg = np.empty((E, inter, D // 16), dtype=np.uint8)
  s2g = np.empty((E,), dtype=np.float32)
  wu = np.empty((E, inter, D // 2), dtype=np.uint8)
  su = np.empty((E, inter, D // 16), dtype=np.uint8)
  s2u = np.empty((E,), dtype=np.float32)
  exp_bytes = two_inter * D * 2
  for e in range(E):
    raw_e = reader.read_slice(tname, e * exp_bytes, exp_bytes)
    gu = bf16_bytes_to_f32(raw_e, (two_inter, D))
    g_f32 = np.ascontiguousarray(gu[:inter])
    u_f32 = np.ascontiguousarray(gu[inter:])
    wg_t, sg_t, s2g_t = quantize_nvfp4_cuda(Tensor(g_f32, device="CUDA").realize())
    wu_t, su_t, s2u_t = quantize_nvfp4_cuda(Tensor(u_f32, device="CUDA").realize())
    Tensor.realize(wg_t, sg_t, s2g_t, wu_t, su_t, s2u_t)
    wg[e], sg[e], s2g[e] = wg_t.numpy(), sg_t.numpy(), float(s2g_t.numpy()[0])
    wu[e], su[e], s2u[e] = wu_t.numpy(), su_t.numpy(), float(s2u_t.numpy()[0])
    if e == 0:
      cos_out.append(_cos_sim(g_f32, dequant_nvfp4(wg[0], sg[0], float(s2g[0]))))
      cos_out.append(_cos_sim(u_f32, dequant_nvfp4(wu[0], su[0], float(s2u[0]))))
  out_tensors[stem + "gate_proj.weight"] = np_array_to_st_dtype_and_bytes(wg)
  out_tensors[stem + "gate_proj.weight_scale"] = np_array_to_st_dtype_and_bytes(sg)
  out_tensors[stem + "gate_proj.weight_scale_2"] = np_array_to_st_dtype_and_bytes(s2g)
  out_tensors[stem + "up_proj.weight"] = np_array_to_st_dtype_and_bytes(wu)
  out_tensors[stem + "up_proj.weight_scale"] = np_array_to_st_dtype_and_bytes(su)
  out_tensors[stem + "up_proj.weight_scale_2"] = np_array_to_st_dtype_and_bytes(s2u)


def _pack_routed_down(
  reader: SafetensorsReader,
  tname: str,
  out_tensors: dict[str, tuple[str, list[int], bytes]],
  cos_out: list[float],
) -> None:
  E, D, inter = (int(x) for x in reader.meta(tname)["shape"])
  assert inter % 16 == 0
  wd = np.empty((E, D, inter // 2), dtype=np.uint8)
  sd = np.empty((E, D, inter // 16), dtype=np.uint8)
  s2d = np.empty((E,), dtype=np.float32)
  exp_bytes = D * inter * 2
  for e in range(E):
    raw_e = reader.read_slice(tname, e * exp_bytes, exp_bytes)
    d_f32 = bf16_bytes_to_f32(raw_e, (D, inter)).copy()
    wd_t, sd_t, s2d_t = quantize_nvfp4_cuda(Tensor(d_f32, device="CUDA").realize())
    Tensor.realize(wd_t, sd_t, s2d_t)
    wd[e], sd[e], s2d[e] = wd_t.numpy(), sd_t.numpy(), float(s2d_t.numpy()[0])
    if e == 0:
      cos_out.append(_cos_sim(d_f32, dequant_nvfp4(wd[0], sd[0], float(s2d[0]))))
  out_tensors[tname + ".weight"] = np_array_to_st_dtype_and_bytes(wd)
  out_tensors[tname + ".weight_scale"] = np_array_to_st_dtype_and_bytes(sd)
  out_tensors[tname + ".weight_scale_2"] = np_array_to_st_dtype_and_bytes(s2d)


def _pack_dense_mxfp8(
  reader: SafetensorsReader,
  tname: str,
  out_tensors: dict[str, tuple[str, list[int], bytes]],
  cos_out: list[float],
) -> None:
  shape = tuple(int(x) for x in reader.meta(tname)["shape"])
  w_f32 = reader.read_f32(tname)
  w8_t, s8_t = quantize_mxfp8_cuda(Tensor(w_f32, device="CUDA").realize())
  Tensor.realize(w8_t, s8_t)
  w8_np, s8_np = w8_t.numpy(), s8_t.numpy()
  cos_out.append(_cos_sim(w_f32, dequant_mxfp8(w8_np, s8_np)))
  stem = tname[:-len(".weight")]
  out_tensors[stem + ".weight"] = np_array_to_st_dtype_and_bytes(w8_np)
  out_tensors[stem + ".weight_scale"] = np_array_to_st_dtype_and_bytes(s8_np)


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

  out_path = out_dir / "visual.safetensors"
  written_bytes = write_safetensors(
    out_path,
    vis_tensors,
    metadata={"format": "qwen4_35b_a3b_vision_v1", "source_model": checkpoint.model},
  )
  del vis_tensors
  gc.collect()

  report = {
    "source_model": checkpoint.model,
    "out_path": str(out_path),
    "visual_tensors": sum(len(v) for v in vis_by_shard.values()),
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
  ap.add_argument("--raw-dir", type=Path, default=Path(os.environ.get("QWEN4_RAW_DIR", "./models/qwen4-35b-a3b/raw")))
  ap.add_argument("--ple-fmt", choices=("mxfp8", "bf16"), default="mxfp8")
  ap.add_argument("--keep-raw", action="store_true", default=False, help="Keep raw BF16 shards instead of deleting after packing")
  ap.add_argument("--include-vision", action="store_true", default=False)
  ap.add_argument("--pack-vision", action="store_true", default=False, help="Stream-pack ONLY model.visual.* tensors via HTTP Range into <out-dir>/visual.safetensors")
  args = ap.parse_args()

  ckpt = Checkpoint(model=args.repo, revision=args.revision, count=QWEN4_35B_A3B.count)
  out_dir: Path = args.out_dir
  raw_dir: Path = args.raw_dir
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
  num_experts = int(tc.get("num_experts", 256))
  eos = tc["eos_token_id"]
  eos = int(eos[0] if isinstance(eos, list) else eos)
  split_parts = int(tc.get("split_ngram_parts", 128))
  rows_per_shard = 1_250_028
  total_ple_rows = split_parts * rows_per_shard
  row_dim = PLE_ROW_DIM
  row_bytes = PLE_ROW_BYTES_BY_FMT[args.ple_fmt]
  ple_bin_name = f"ple_packed_{args.ple_fmt}.bin"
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
    prog = {"done": {}, "ple_meta": {}, "cos": {"nvfp4_experts": [], "mxfp8_dense": [], "ple": []}}

  shard_sizes = _fetch_shard_sizes(ckpt)
  all_shards = sorted(set(src_idx_data["weight_map"].values()))
  pending_shards = [sh for sh in all_shards if sh not in prog["done"]]
  print(f"[pack] {ckpt.model} -> {out_dir} | ple_fmt={args.ple_fmt} ({ple_aligned_bytes/1024**3:.3f} GiB) | pending={len(pending_shards)}/{len(all_shards)} shards", flush=True)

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
        reader_keys = reader.keys()
        if PLE_WEIGHT_SCALE_KEY in reader_keys:
          prog["ple_meta"]["weight_scale"] = float(reader.read_f32(PLE_WEIGHT_SCALE_KEY).reshape(-1)[0])
        out_tensors: dict[str, tuple[str, list[int], bytes]] = {}
        modelopt_exps: dict[tuple[str, str], dict[int, dict[str, str]]] = {}
        ple_count = 0
        exp_count = 0
        mx_count = 0
        pass_count = 0

        for tname in reader_keys:
          if skip_vision and tname.startswith("model.visual."):
            continue
          if tname == PLE_WEIGHT_SCALE_KEY:
            continue
          m_exp = MODELOPT_EXP_RE.match(tname)
          if m_exp:
            stem, exp_idx_s, proj, kind = m_exp.groups()
            modelopt_exps.setdefault((stem, proj), {}).setdefault(int(exp_idx_s), {})[kind] = tname
            continue
          m_ple = PLE_SHARD_RE.match(tname)
          if m_ple:
            sp = int(m_ple.group(1))
            _pack_ple_shard(
              reader, tname, sp, ple_fd, args.ple_fmt, rows_per_shard, row_dim,
              prog["cos"]["ple"], ple_weight_scale=prog["ple_meta"].get("weight_scale"),
            )
            ple_count += 1
          elif tname.endswith(".mlp.experts.gate_up_proj"):
            _pack_routed_gate_up(reader, tname, out_tensors, prog["cos"]["nvfp4_experts"])
            exp_count += 1
          elif tname.endswith(".mlp.experts.down_proj"):
            _pack_routed_down(reader, tname, out_tensors, prog["cos"]["nvfp4_experts"])
            exp_count += 1
          elif tname.endswith(MXFP8_SUFFIXES):
            _pack_dense_mxfp8(reader, tname, out_tensors, prog["cos"]["mxfp8_dense"])
            mx_count += 1
          else:
            meta = reader.meta(tname)
            raw_b = reader.read_bytes(tname)
            out_tensors[tname] = (meta["dtype"], list(meta["shape"]), raw_b)
            pass_count += 1
            if tname.endswith("ple_embedding.layer_multipliers"):
              prog["ple_meta"]["multipliers"] = np.frombuffer(raw_b, dtype="<i8").tolist()
            elif tname.endswith("ple_embedding.ngram_heads_offsets"):
              prog["ple_meta"]["offsets"] = np.frombuffer(raw_b, dtype="<i8").tolist()
            elif tname.endswith("ple_embedding.ngram_heads_vocab_sizes"):
              prog["ple_meta"]["sizes"] = np.frombuffer(raw_b, dtype="<i8").tolist()

        if modelopt_exps:
          _pack_modelopt_nvfp4_experts(reader, modelopt_exps, num_experts, out_tensors)
          exp_count += len(modelopt_exps)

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
            metadata={"format": "qwen4_35b_a3b_sm121a_v1", "ple_fmt": args.ple_fmt},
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

  index_obj = {
    "metadata": {
      "format": "qwen4_35b_a3b_sm121a_v1",
      "source_model": ckpt.model,
      "ple_fmt": args.ple_fmt,
      "total_size": total_gpu_bytes,
    },
    "weight_map": weight_map,
  }
  (out_dir / "model.safetensors.index.json").write_text(json.dumps(index_obj, indent=2) + "\n", encoding="utf-8")

  ple_meta_out = {
    "format": f"qwen4_ple_{args.ple_fmt}_v1",
    "fmt": args.ple_fmt,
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
  (out_dir / "ple_packed.json").write_text(json.dumps(ple_meta_out, indent=2) + "\n", encoding="utf-8")

  def _stats(vals: list[float]) -> dict[str, float]:
    if not vals:
      return {}
    return {"count": len(vals), "min": min(vals), "median": median(vals), "max": max(vals)}

  report = {
    "source_model": ckpt.model,
    "out_dir": str(out_dir),
    "ple_fmt": args.ple_fmt,
    "ple_bytes": ple_aligned_bytes,
    "ple_gib": round(ple_aligned_bytes / 1024**3, 3),
    "gpu_shards": n_out,
    "gpu_tensors": len(weight_map),
    "gpu_bytes": total_gpu_bytes,
    "gpu_gib": round(total_gpu_bytes / 1024**3, 3),
    "quant_cos": {k: _stats(v) for k, v in prog["cos"].items()},
    "elapsed_s": round(time.perf_counter() - t_all, 1),
  }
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
