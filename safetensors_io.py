"""Pure-Python + NumPy streaming safetensors reader and writer with page-cache eviction.

Zero dependency on torch or the safetensors package. Supports BF16/F16/F32/U8/I32/I64.
"""

from __future__ import annotations

from contextlib import contextmanager
import fcntl
import json
import os
from pathlib import Path
import struct

import numpy as np

DTYPE_BYTES = {
  "U8": 1,
  "I8": 1,
  "F8_E4M3": 1,
  "F8_E5M2": 1,
  "BF16": 2,
  "F16": 2,
  "I16": 2,
  "U16": 2,
  "F32": 4,
  "I32": 4,
  "U32": 4,
  "F64": 8,
  "I64": 8,
  "U64": 8,
}


@contextmanager
def packed_parent_lock(packed_dir: Path, *, exclusive: bool = False):
  """Lock the stable parent inode across packed directory exchanges."""
  fd = os.open(packed_dir.parent, os.O_RDONLY | os.O_DIRECTORY)
  try:
    fcntl.flock(fd, fcntl.LOCK_EX if exclusive else fcntl.LOCK_SH)
    yield fd
  finally:
    os.close(fd)


def drop_file_cache(path: str | Path) -> None:
  """Advise Linux kernel to evict a file's OS page cache (critical on GB10 unified RAM)."""
  if not hasattr(os, "posix_fadvise") or not hasattr(os, "POSIX_FADV_DONTNEED"):
    return
  try:
    fd = os.open(str(path), os.O_RDONLY)
    try:
      os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
    finally:
      os.close(fd)
  except OSError:
    pass


def bf16_bytes_to_f32(raw: bytes | memoryview, shape: tuple[int, ...]) -> np.ndarray:
  u16 = np.frombuffer(raw, dtype=np.uint16)
  u32 = u16.astype(np.uint32) << 16
  return u32.view(np.float32).reshape(shape)


def f32_to_bf16_u16(arr: np.ndarray) -> np.ndarray:
  """Round-to-nearest-even FP32 -> BF16 (stored as uint16)."""
  x = np.ascontiguousarray(arr, dtype=np.float32)
  u32 = x.view(np.uint32)
  is_nan = (u32 & np.uint32(0x7FFFFFFF)) > np.uint32(0x7F800000)
  rounding = np.uint32(0x7FFF) + ((u32 >> np.uint32(16)) & np.uint32(1))
  rounded = ((u32 + rounding) >> np.uint32(16)).astype(np.uint16)
  if np.any(is_nan):
    rounded = np.where(is_nan, np.uint16(0x7FC0), rounded)
  return rounded


def np_array_to_st_dtype_and_bytes(arr: np.ndarray, st_dtype: str | None = None) -> tuple[str, list[int], bytes]:
  arr = np.ascontiguousarray(arr)
  if st_dtype == "BF16":
    if arr.dtype == np.uint16:
      return "BF16", list(arr.shape), arr.tobytes()
    u16 = f32_to_bf16_u16(arr)
    return "BF16", list(arr.shape), u16.tobytes()
  if st_dtype is None:
    if arr.dtype == np.uint8:
      st_dtype = "U8"
    elif arr.dtype == np.float16:
      st_dtype = "F16"
    elif arr.dtype == np.float32:
      st_dtype = "F32"
    elif arr.dtype == np.int32:
      st_dtype = "I32"
    elif arr.dtype == np.int64:
      st_dtype = "I64"
    elif arr.dtype == np.uint16:
      st_dtype = "U16"
    else:
      raise ValueError(f"Unsupported numpy dtype: {arr.dtype}")
  return st_dtype, list(arr.shape), arr.tobytes()


class SafetensorsReader:
  """Lightweight single-shard safetensors reader supporting slice reads."""

  def __init__(self, path: str | Path):
    self.path = Path(path)
    with self.path.open("rb") as f:
      header_len, = struct.unpack("<Q", f.read(8))
      if not 2 <= header_len <= 200_000_000:
        raise ValueError(f"Invalid safetensors header length {header_len} in {self.path}")
      self.header: dict[str, dict] = json.loads(f.read(header_len).decode("utf-8"))
    self.metadata = self.header.pop("__metadata__", None)
    self.data_start = 8 + header_len

  def keys(self) -> list[str]:
    return list(self.header.keys())

  def meta(self, name: str) -> dict:
    return self.header[name]

  def read_bytes(self, name: str) -> bytes:
    start, end = self.header[name]["data_offsets"]
    with self.path.open("rb") as f:
      f.seek(self.data_start + start)
      data = f.read(end - start)
    if len(data) != end - start:
      raise ValueError(f"Short read for {name} in {self.path}")
    return data

  def read_slice(self, name: str, byte_offset: int, nbytes: int) -> bytes:
    start, end = self.header[name]["data_offsets"]
    if byte_offset < 0 or nbytes < 0 or start + byte_offset + nbytes > end:
      raise ValueError(f"Slice out of bounds for {name}: offset={byte_offset}, nbytes={nbytes}, size={end - start}")
    with self.path.open("rb") as f:
      f.seek(self.data_start + start + byte_offset)
      data = f.read(nbytes)
    if len(data) != nbytes:
      raise ValueError(f"Short slice read for {name} in {self.path}")
    return data

  def read_f32(self, name: str) -> np.ndarray:
    m = self.header[name]
    dt = m["dtype"]
    shape = tuple(m["shape"])
    raw = self.read_bytes(name)
    if dt == "BF16":
      return bf16_bytes_to_f32(raw, shape)
    if dt == "F32":
      return np.frombuffer(raw, dtype=np.float32).reshape(shape).copy()
    if dt == "F16":
      return np.frombuffer(raw, dtype=np.float16).reshape(shape).astype(np.float32)
    raise ValueError(f"Cannot read dtype {dt} as f32 for {name}")


class ShardedSafetensorsReader:
  """Read tensors from a directory with model.safetensors.index.json or single model.safetensors."""

  def __init__(self, root: str | Path):
    self.root = Path(root)
    idx_path = self.root / "model.safetensors.index.json"
    if idx_path.exists():
      self.weight_map: dict[str, str] = json.loads(idx_path.read_text(encoding="utf-8"))["weight_map"]
    else:
      single = self.root / "model.safetensors"
      if not single.exists():
        raise FileNotFoundError(f"No safetensors index or model.safetensors in {self.root}")
      r = SafetensorsReader(single)
      self.weight_map = {k: "model.safetensors" for k in r.keys()}
    self._readers: dict[str, SafetensorsReader] = {}

  def _reader(self, shard: str) -> SafetensorsReader:
    if shard not in self._readers:
      self._readers[shard] = SafetensorsReader(self.root / shard)
    return self._readers[shard]

  def shards_in_order(self) -> list[str]:
    return sorted(set(self.weight_map.values()))

  def keys_in_shard(self, shard: str) -> list[str]:
    return [k for k, sh in self.weight_map.items() if sh == shard]

  def drop_shard_cache(self, shard: str) -> None:
    drop_file_cache(self.root / shard)

  def keys(self) -> list[str]:
    return list(self.weight_map.keys())

  def has(self, name: str) -> bool:
    return name in self.weight_map

  def meta(self, name: str) -> dict:
    return self._reader(self.weight_map[name]).meta(name)

  def read_bytes(self, name: str) -> bytes:
    return self._reader(self.weight_map[name]).read_bytes(name)

  def read_f32(self, name: str) -> np.ndarray:
    return self._reader(self.weight_map[name]).read_f32(name)


def write_safetensors(
  path: str | Path,
  tensors: dict[str, tuple[str, list[int], bytes]],
  metadata: dict[str, str] | None = None,
) -> int:
  """Write a single safetensors file atomically with 8-byte aligned offsets and drop page cache."""
  path = Path(path)
  path.parent.mkdir(parents=True, exist_ok=True)
  header: dict[str, object] = {}
  if metadata:
    header["__metadata__"] = {str(k): str(v) for k, v in metadata.items()}
  offset = 0
  ordered_names = sorted(tensors.keys())
  for name in ordered_names:
    dt, shape, raw = tensors[name]
    end = offset + len(raw)
    header[name] = {"dtype": dt, "shape": shape, "data_offsets": [offset, end]}
    offset = end
  header_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
  pad = (-len(header_bytes)) % 8
  if pad:
    header_bytes += b" " * pad
  tmp_path = path.with_suffix(path.suffix + ".tmp")
  with tmp_path.open("wb") as f:
    f.write(struct.pack("<Q", len(header_bytes)))
    f.write(header_bytes)
    for name in ordered_names:
      f.write(tensors[name][2])
    f.flush()
    os.fsync(f.fileno())
  tmp_path.replace(path)
  drop_file_cache(path)
  return 8 + len(header_bytes) + offset
