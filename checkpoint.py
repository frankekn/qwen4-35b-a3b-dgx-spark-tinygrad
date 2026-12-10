"""Safetensors loader for Qwen/Qwen4-35B-A3B supporting local directories and zero-download HTTP Range."""

from __future__ import annotations

from dataclasses import dataclass
import http.client
import json
import os
from pathlib import Path
import re
import struct
import time
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

_TRANSIENT_HTTP_STATUS = frozenset({408, 429, 500, 502, 503, 504})


class _ShortRemoteReadError(ValueError):
  pass


def _call_with_http_retry(fn, *, retries: int = 5, base_delay_s: float = 0.5):
  for attempt in range(retries):
    try:
      return fn()
    except HTTPError as exc:
      if exc.code not in _TRANSIENT_HTTP_STATUS or attempt + 1 >= retries:
        raise
    except (http.client.HTTPException, TimeoutError, ConnectionError, URLError, OSError, _ShortRemoteReadError):
      if attempt + 1 >= retries:
        raise
    time.sleep(min(4.0, base_delay_s * (2 ** attempt)))


@dataclass(frozen=True)
class Checkpoint:
  model: str
  revision: str
  count: int
  prefix: str = ""
  tensor_bytes: int = 0


QWEN4_35B_A3B = Checkpoint(
  model="Qwen/Qwen4-35B-A3B",
  revision="main",
  count=33,
  prefix="",
  tensor_bytes=113_646_523_896,
)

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


def shard_names(checkpoint: Checkpoint = QWEN4_35B_A3B) -> list[str]:
  return [
    f"{checkpoint.prefix}model-{i:05d}-of-{checkpoint.count:05d}.safetensors"
    for i in range(1, checkpoint.count + 1)
  ]


def _resolve_local_dir(local_dir: str | Path | None) -> Path | None:
  if local_dir is not None:
    return Path(local_dir)
  env_dir = os.environ.get("QWEN4_CHECKPOINT_DIR")
  return Path(env_dir) if env_dir else None


def _auth_headers() -> dict[str, str]:
  headers = {"User-Agent": "qwen4-35b-a3b-dgx-spark-tinygrad/0.1", "Accept-Encoding": "identity"}
  tok = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
  if tok:
    headers["Authorization"] = f"Bearer {tok}"
  return headers


def read_file_bytes(rel_path: str, local_dir: str | Path | None = None,
                    checkpoint: Checkpoint = QWEN4_35B_A3B) -> bytes:
  root = _resolve_local_dir(local_dir)
  if root is not None:
    return (root / rel_path).read_bytes()
  url = f"https://huggingface.co/{checkpoint.model}/resolve/{checkpoint.revision}/{rel_path}"
  req = Request(url, headers=_auth_headers())

  def _fetch() -> bytes:
    with urlopen(req, timeout=60) as resp:
      return resp.read()

  return _call_with_http_retry(_fetch)


def fetch_json(rel_path: str, local_dir: str | Path | None = None,
               checkpoint: Checkpoint = QWEN4_35B_A3B) -> dict:
  return json.loads(read_file_bytes(rel_path, local_dir=local_dir, checkpoint=checkpoint).decode("utf-8"))


def read_range(rel_path: str, start: int, size: int, local_dir: str | Path | None = None,
               checkpoint: Checkpoint = QWEN4_35B_A3B) -> bytes:
  if size < 0 or start < 0:
    raise ValueError(f"Invalid range: start={start}, size={size}")
  if size == 0:
    return b""
  root = _resolve_local_dir(local_dir)
  if root is not None:
    with (root / rel_path).open("rb") as f:
      f.seek(start)
      data = f.read(size)
    if len(data) != size:
      raise ValueError(f"{rel_path} short local read: expected {size}, got {len(data)}")
    return data
  end = start + size - 1
  url = f"https://huggingface.co/{checkpoint.model}/resolve/{checkpoint.revision}/{rel_path}"
  headers = _auth_headers()
  headers["Range"] = f"bytes={start}-{end}"
  req = Request(url, headers=headers)

  def _fetch() -> bytes:
    with urlopen(req, timeout=60) as resp:
      interval = resp.headers.get("Content-Range", "")
      if resp.status != 206 or not re.fullmatch(rf"bytes {start}-{end}/\d+", interval):
        raise ValueError(f"{rel_path} HTTP Range failed: status={resp.status}, Content-Range={interval!r}")
      data = resp.read(size + 1)
    if len(data) != size:
      raise _ShortRemoteReadError(f"{rel_path} short HTTP read: expected {size}, got {len(data)}")
    return data

  return _call_with_http_retry(_fetch)


class Shard:
  """Lightweight safetensors shard header & on-demand tensor/slice reader."""

  def __init__(self, rel_path: str, local_dir: str | Path | None = None,
               checkpoint: Checkpoint = QWEN4_35B_A3B):
    self.rel_path = rel_path
    self.local_dir = _resolve_local_dir(local_dir)
    self.checkpoint = checkpoint
    length, = struct.unpack("<Q", read_range(rel_path, 0, 8, local_dir=self.local_dir, checkpoint=checkpoint))
    if not 2 <= length <= 100_000_000:
      raise ValueError(f"{rel_path} abnormal safetensors header length: {length}")
    self.header: dict[str, dict] = json.loads(
      read_range(rel_path, 8, length, local_dir=self.local_dir, checkpoint=checkpoint).decode("utf-8")
    )
    self.metadata = self.header.pop("__metadata__", None)
    self.data_start = 8 + length

  def tensor_meta(self, name: str) -> dict:
    return self.header[name]

  def tensor_bytes(self, name: str) -> bytes:
    start, end = self.header[name]["data_offsets"]
    if not 0 <= start <= end:
      raise ValueError(f"{name} invalid data_offsets: {(start, end)}")
    return read_range(self.rel_path, self.data_start + start, end - start,
                      local_dir=self.local_dir, checkpoint=self.checkpoint)

  def tensor_slice(self, name: str, byte_offset: int, nbytes: int) -> bytes:
    start, end = self.header[name]["data_offsets"]
    if byte_offset < 0 or nbytes < 0 or start + byte_offset + nbytes > end:
      raise ValueError(f"{name} slice out of bounds: offset={byte_offset}, nbytes={nbytes}, size={end - start}")
    return read_range(self.rel_path, self.data_start + start + byte_offset, nbytes,
                      local_dir=self.local_dir, checkpoint=self.checkpoint)
