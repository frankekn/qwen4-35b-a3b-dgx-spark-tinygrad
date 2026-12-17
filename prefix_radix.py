"""Radix prefix cache with 256-token KV deduplication and optional O_DIRECT NVMe SSD tier."""
from __future__ import annotations

from collections import OrderedDict
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
import ctypes
import ctypes.util
import errno
import hashlib
import json
import mmap
import os
from pathlib import Path
import shutil
import struct
import threading
import time
from typing import Any, Sequence
import zlib

import numpy as np

from ple_nvme import count_resident_pages

BLOCK_TOKENS = 256
ALIGN_BYTES = 4096
_SSD_MAGIC = b"Q4PRXSSD"
_SSD_VERSION = 1
_SSD_HDR_STRUCT = struct.Struct("<8sIIIIQ")
_DEFAULT_MAX_INFLIGHT_BYTES = 256 * 1024 * 1024

_LIBC_NAME = ctypes.util.find_library("c") or "libc.so.6"
_LIBC = ctypes.CDLL(_LIBC_NAME, use_errno=True)
_LIBC.read.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_size_t]
_LIBC.read.restype = ctypes.c_ssize_t
_LIBC.write.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_size_t]
_LIBC.write.restype = ctypes.c_ssize_t


def _round_up_4k(n: int) -> int:
  return ((int(n) + ALIGN_BYTES - 1) // ALIGN_BYTES) * ALIGN_BYTES


def _mmap_ptr(mm: mmap.mmap) -> int:
  return int(ctypes.addressof(ctypes.c_char.from_buffer(mm)))


def _odirect_write_file(path: Path, raw_bytes: bytes | bytearray | memoryview) -> None:
  total = len(raw_bytes)
  aligned = max(ALIGN_BYTES, _round_up_4k(total))
  flags = os.O_WRONLY | os.O_CREAT | os.O_TRUNC | os.O_DIRECT
  tmp_path = path.with_suffix(path.suffix + f".tmp.{os.getpid()}.{threading.get_ident()}")
  path.parent.mkdir(parents=True, exist_ok=True)
  mm = mmap.mmap(-1, aligned, mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS, mmap.PROT_READ | mmap.PROT_WRITE)
  fd = -1
  try:
    mv = memoryview(mm)
    mv[:total] = raw_bytes
    if aligned > total:
      mv[total:aligned] = b"\x00" * (aligned - total)
    mv.release()
    base_ptr = _mmap_ptr(mm)
    if base_ptr % ALIGN_BYTES != 0:
      raise OSError(errno.EINVAL, f"mmap buffer not {ALIGN_BYTES}-byte aligned: {base_ptr:#x}")
    fd = os.open(str(tmp_path), flags, 0o644)
    off = 0
    while off < aligned:
      chunk = min(aligned - off, 16 * 1024 * 1024)
      rc = _LIBC.write(fd, ctypes.c_void_p(base_ptr + off), chunk)
      if rc < 0:
        err = ctypes.get_errno()
        if err == errno.EINTR:
          continue
        raise OSError(err, f"O_DIRECT write failed on {tmp_path}: {os.strerror(err)}")
      if rc == 0:
        raise OSError(errno.EIO, f"O_DIRECT zero-byte write on {tmp_path}")
      off += int(rc)
    os.close(fd)
    fd = -1
    os.replace(tmp_path, path)
  except BaseException:
    if fd >= 0:
      try:
        os.close(fd)
      except OSError:
        pass
    try:
      if tmp_path.exists():
        tmp_path.unlink()
    except OSError:
      pass
    raise
  finally:
    mm.close()


def _odirect_read_file(path: Path) -> bytes:
  flags = os.O_RDONLY | os.O_DIRECT
  fd = os.open(str(path), flags)
  try:
    st = os.fstat(fd)
    fsize = int(st.st_size)
    if fsize < ALIGN_BYTES or (fsize % ALIGN_BYTES) != 0:
      raise ValueError(f"Invalid O_DIRECT file size {fsize} for {path}")
    mm = mmap.mmap(-1, fsize, mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS, mmap.PROT_READ | mmap.PROT_WRITE)
    try:
      base_ptr = _mmap_ptr(mm)
      off = 0
      while off < fsize:
        chunk = min(fsize - off, 16 * 1024 * 1024)
        rc = _LIBC.read(fd, ctypes.c_void_p(base_ptr + off), chunk)
        if rc < 0:
          err = ctypes.get_errno()
          if err == errno.EINTR:
            continue
          raise OSError(err, f"O_DIRECT read failed on {path}: {os.strerror(err)}")
        if rc == 0:
          raise EOFError(f"Unexpected EOF reading {path} at {off}/{fsize}")
        off += int(rc)
      return bytes(memoryview(mm)[:fsize])
    finally:
      mm.close()
  finally:
    os.close(fd)


def _encode_array_bundle(key: str, meta: dict[str, Any], arrays: dict[str, np.ndarray]) -> bytes:
  manifest_entries: list[list[Any]] = []
  data_parts: list[bytes] = []
  data_off = 0
  for name in sorted(arrays.keys()):
    arr_c = np.ascontiguousarray(arrays[name])
    raw = arr_c.tobytes()
    manifest_entries.append([name, list(arr_c.shape), str(arr_c.dtype), data_off, len(raw)])
    data_parts.append(raw)
    data_off += len(raw)
  manifest_obj = {"meta": meta, "arrays": manifest_entries}
  manifest_b = json.dumps(manifest_obj, separators=(",", ":"), sort_keys=True).encode("utf-8")
  key_b = key.encode("utf-8")
  body = bytearray(key_b)
  body.extend(manifest_b)
  for part in data_parts:
    body.extend(part)
  crc = zlib.crc32(body) & 0xFFFFFFFF
  hdr = _SSD_HDR_STRUCT.pack(_SSD_MAGIC, _SSD_VERSION, crc, len(key_b), len(manifest_b), data_off)
  out = bytearray(hdr)
  out.extend(body)
  return bytes(out)


def _decode_array_bundle(raw_page_bytes: bytes, expected_key: str) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
  if len(raw_page_bytes) < _SSD_HDR_STRUCT.size:
    raise ValueError("Truncated SSD prefix header")
  magic, ver, crc_exp, key_len, man_len, data_len = _SSD_HDR_STRUCT.unpack_from(raw_page_bytes, 0)
  if magic != _SSD_MAGIC or ver != _SSD_VERSION:
    raise ValueError(f"Bad SSD prefix magic/version: {magic!r} v{ver}")
  end = _SSD_HDR_STRUCT.size + key_len + man_len + data_len
  if end > len(raw_page_bytes):
    raise ValueError("Truncated SSD prefix payload")
  body = memoryview(raw_page_bytes)[_SSD_HDR_STRUCT.size:end]
  if (zlib.crc32(body) & 0xFFFFFFFF) != crc_exp:
    raise ValueError("CRC32 mismatch on SSD prefix object")
  key_got = bytes(body[:key_len]).decode("utf-8")
  if key_got != expected_key:
    raise ValueError(f"Key mismatch: expected {expected_key!r}, got {key_got!r}")
  man_raw = bytes(body[key_len : key_len + man_len]).decode("utf-8")
  manifest = json.loads(man_raw)
  data_mv = body[key_len + man_len : key_len + man_len + data_len]
  arrays: dict[str, np.ndarray] = {}
  for name, shape, dt_str, off, nb in manifest["arrays"]:
    arr = np.frombuffer(data_mv[off : off + nb], dtype=np.dtype(dt_str)).reshape(tuple(shape)).copy()
    arrays[str(name)] = arr
  return dict(manifest["meta"]), arrays


class SsdPrefixStore:
  """Content-addressed O_DIRECT NVMe store with CRC32 verification and LRU disk eviction."""

  def __init__(
    self,
    root_dir: str | Path,
    max_bytes: int,
    *,
    max_workers: int = 2,
    max_inflight_bytes: int = _DEFAULT_MAX_INFLIGHT_BYTES,
  ):
    self.root_dir = Path(root_dir)
    self.max_bytes = max(0, int(max_bytes))
    self.max_inflight_bytes = max(ALIGN_BYTES, int(max_inflight_bytes))
    self._epoch_dir = self.root_dir / f"e{int(time.time())}_{os.getpid()}"
    if self.enabled:
      self._epoch_dir.mkdir(parents=True, exist_ok=True)
    self._lock = threading.Lock()
    self._objects: OrderedDict[tuple[str, str], tuple[Path, int]] = OrderedDict()
    self._inflight: dict[tuple[str, str], Future[None]] = {}
    self._inflight_bytes = 0
    self.used_bytes = 0
    self.writes = 0
    self.hits = 0
    self.misses = 0
    self.evictions = 0
    self.crc_errors = 0
    self._closed = False
    self._pool: ThreadPoolExecutor | None = (
      ThreadPoolExecutor(max_workers=max(1, int(max_workers)), thread_name_prefix="q4-ssd")
      if self.enabled else None
    )

  @property
  def enabled(self) -> bool:
    return self.max_bytes >= ALIGN_BYTES

  def _obj_path(self, kind: str, key: str) -> Path:
    return self._epoch_dir / key[:2] / f"{key}.{kind}"

  def contains(self, kind: str, key: str) -> bool:
    with self._lock:
      return (kind, key) in self._objects or (kind, key) in self._inflight

  def submit_write(self, kind: str, key: str, meta: dict[str, Any], arrays: dict[str, np.ndarray], est_bytes: int) -> bool:
    if not self.enabled:
      return False
    disk_need = _round_up_4k(est_bytes + ALIGN_BYTES)
    if disk_need > self.max_bytes:
      return False
    tag = (kind, key)
    with self._lock:
      if self._closed or self._pool is None:
        return False
      if tag in self._objects:
        self._objects.move_to_end(tag)
        return True
      if tag in self._inflight:
        return True
      if self._inflight_bytes + disk_need > self.max_inflight_bytes:
        return False
      self._inflight_bytes += disk_need

    def _task() -> None:
      path = self._obj_path(kind, key)
      try:
        blob = _encode_array_bundle(key, meta, arrays)
        actual_bytes = _round_up_4k(len(blob))
        if actual_bytes > self.max_bytes:
          return
        _odirect_write_file(path, blob)
        with self._lock:
          if self._closed:
            try:
              if path.exists():
                path.unlink()
            except OSError:
              pass
            return
          while self._objects and self.used_bytes + actual_bytes > self.max_bytes:
            _, (ev_path, ev_sz) = self._objects.popitem(last=False)
            self.used_bytes -= ev_sz
            self.evictions += 1
            try:
              if ev_path.exists():
                ev_path.unlink()
            except OSError:
              pass
          old = self._objects.pop(tag, None)
          if old is not None:
            self.used_bytes -= old[1]
          self._objects[tag] = (path, actual_bytes)
          self.used_bytes += actual_bytes
          self.writes += 1
      finally:
        with self._lock:
          self._inflight_bytes = max(0, self._inflight_bytes - disk_need)
          self._inflight.pop(tag, None)

    with self._lock:
      if self._closed or self._pool is None:
        self._inflight_bytes = max(0, self._inflight_bytes - disk_need)
        return False
      self._inflight[tag] = self._pool.submit(_task)
    return True

  def write_sync(self, kind: str, key: str, meta: dict[str, Any], arrays: dict[str, np.ndarray]) -> bool:
    """Synchronous O_DIRECT persist helper used for deterministic spill & verification."""
    if not self.enabled:
      return False
    tag = (kind, key)
    fut: Future[None] | None = None
    with self._lock:
      if tag in self._objects:
        self._objects.move_to_end(tag)
        return True
      fut = self._inflight.get(tag)
    if fut is not None:
      fut.result()
      with self._lock:
        if tag in self._objects:
          return True
    blob = _encode_array_bundle(key, meta, arrays)
    actual_bytes = _round_up_4k(len(blob))
    if actual_bytes > self.max_bytes:
      return False
    path = self._obj_path(kind, key)
    _odirect_write_file(path, blob)
    with self._lock:
      while self._objects and self.used_bytes + actual_bytes > self.max_bytes:
        _, (ev_path, ev_sz) = self._objects.popitem(last=False)
        self.used_bytes -= ev_sz
        self.evictions += 1
        try:
          if ev_path.exists():
            ev_path.unlink()
        except OSError:
          pass
      old = self._objects.pop(tag, None)
      if old is not None:
        self.used_bytes -= old[1]
      self._objects[tag] = (path, actual_bytes)
      self.used_bytes += actual_bytes
      self.writes += 1
    return True

  def load(self, kind: str, key: str) -> tuple[dict[str, Any], dict[str, np.ndarray]] | None:
    if not self.enabled:
      return None
    tag = (kind, key)
    fut: Future[None] | None = None
    with self._lock:
      fut = self._inflight.get(tag)
    if fut is not None:
      try:
        fut.result()
      except Exception:
        pass
    with self._lock:
      entry = self._objects.get(tag)
      if entry is None:
        self.misses += 1
        return None
      path, sz = entry
      self._objects.move_to_end(tag)
    try:
      raw = _odirect_read_file(path)
      meta, arrays = _decode_array_bundle(raw, key)
      with self._lock:
        self.hits += 1
      return meta, arrays
    except Exception:
      with self._lock:
        cur = self._objects.pop(tag, None)
        if cur is not None:
          self.used_bytes -= cur[1]
        self.crc_errors += 1
        self.misses += 1
      try:
        if path.exists():
          path.unlink()
      except OSError:
        pass
      return None

  def list_paths(self) -> list[Path]:
    with self._lock:
      return [p for p, _ in self._objects.values() if p.exists()]

  def resident_page_count(self) -> int:
    total = 0
    for p in self.list_paths():
      total += count_resident_pages(p)
    return total

  def flush(self) -> None:
    with self._lock:
      futs = list(self._inflight.values())
    for fut in futs:
      fut.result()

  def clear(self) -> None:
    self.flush()
    with self._lock:
      for path, _ in self._objects.values():
        try:
          if path.exists():
            path.unlink()
        except OSError:
          pass
      self._objects.clear()
      self.used_bytes = 0

  def close(self) -> None:
    self.flush()
    pool = self._pool
    with self._lock:
      self._closed = True
      self._pool = None
    if pool is not None:
      pool.shutdown(wait=True)
    if self._epoch_dir.exists():
      shutil.rmtree(self._epoch_dir, ignore_errors=True)

  def stats(self) -> dict[str, Any]:
    with self._lock:
      return {
        "enabled": self.enabled,
        "entries": len(self._objects),
        "used_mb": round(self.used_bytes / (1024**2), 2),
        "max_mb": round(self.max_bytes / (1024**2), 2),
        "hits": self.hits,
        "writes": self.writes,
        "evictions": self.evictions,
        "crc_errors": self.crc_errors,
      }


@dataclass
class _KvBlockChunk:
  key: str
  kv_format: str
  qsa_layers: tuple[int, ...]
  kv_k: dict[int, np.ndarray] | None
  kv_v: dict[int, np.ndarray] | None
  kv_k_scales: dict[int, np.ndarray] | None
  kv_v_scales: dict[int, np.ndarray] | None
  idx_k_blk: dict[int, np.ndarray] | None
  mtp_kv_k: np.ndarray | None = None
  mtp_kv_v: np.ndarray | None = None
  mtp_kv_k_scales: np.ndarray | None = None
  mtp_kv_v_scales: np.ndarray | None = None
  mtp_idx_k_blk: np.ndarray | None = None
  payload_nbytes: int = 0
  ram_nbytes: int = 0
  in_ram: bool = True
  on_ssd: bool = False
  ref_count: int = 0


@dataclass
class _RecurrentSnapshot:
  key: str
  tokens: tuple[int, ...]
  block_keys: tuple[str, ...]
  pos: int
  kv_format: str
  has_mtp: bool
  has_dflash2: bool
  last_hx_present: bool
  gdn_conv: dict[int, np.ndarray] | None
  gdn_rec: dict[int, np.ndarray] | None
  ple_conv: dict[int, np.ndarray] | None
  idx_k_ring_tail: dict[int, np.ndarray] | None
  tail_kv_k: dict[int, np.ndarray] | None
  tail_kv_v: dict[int, np.ndarray] | None
  tail_kv_k_scales: dict[int, np.ndarray] | None
  tail_kv_v_scales: dict[int, np.ndarray] | None
  tail_idx_k_blk: dict[int, np.ndarray] | None
  mtp_tail_kv_k: np.ndarray | None
  mtp_tail_kv_v: np.ndarray | None
  mtp_tail_kv_k_scales: np.ndarray | None
  mtp_tail_kv_v_scales: np.ndarray | None
  mtp_tail_idx_k_blk: np.ndarray | None
  mtp_idx_k_ring_tail: np.ndarray | None
  mtp_start_pos: int
  dflash2_ring_u16: np.ndarray | None
  dflash2_ring_from: int
  dflash2_ring_end: int
  last_hyper_x: np.ndarray | None
  rope_delta: int = 0
  rope_tail_cos: np.ndarray | None = None
  rope_tail_sin: np.ndarray | None = None
  payload_nbytes: int = 0
  ram_nbytes: int = 0
  in_ram: bool = True
  on_ssd: bool = False


class _RadixNode:
  __slots__ = ("edge_tokens", "parent", "children", "snap_keys")

  def __init__(self, edge_tokens: tuple[int, ...] = (), parent: _RadixNode | None = None):
    self.edge_tokens = edge_tokens
    self.parent = parent
    self.children: dict[int, _RadixNode] = {}
    self.snap_keys: list[str] = []


def _chunk_hash(parent_key: str, kv_format: str, has_mtp: bool, block_tokens: tuple[int, ...]) -> str:
  h = hashlib.sha256()
  h.update(parent_key.encode("utf-8"))
  h.update(f"|{kv_format}|{int(has_mtp)}|".encode("utf-8"))
  h.update(np.asarray(block_tokens, dtype=np.int32).tobytes())
  return h.hexdigest()[:32]


def _snap_hash(tokens: tuple[int, ...], kv_format: str, has_mtp: bool, has_dflash2: bool, rope_delta: int = 0) -> str:
  h = hashlib.sha256()
  rd_tag = f"rd{int(rope_delta)}|" if int(rope_delta) != 0 else ""
  h.update(f"{kv_format}|{int(has_mtp)}|{int(has_dflash2)}|{rd_tag}".encode("utf-8"))
  h.update(np.asarray(tokens, dtype=np.int32).tobytes())
  return h.hexdigest()[:32]


def _pack_chunk_arrays(ch: _KvBlockChunk) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
  assert ch.kv_k is not None and ch.kv_v is not None and ch.idx_k_blk is not None
  arrs: dict[str, np.ndarray] = {}
  for li in ch.qsa_layers:
    arrs[f"k_{li}"] = ch.kv_k[li]
    arrs[f"v_{li}"] = ch.kv_v[li]
    arrs[f"ib_{li}"] = ch.idx_k_blk[li]
    if ch.kv_k_scales is not None and ch.kv_v_scales is not None:
      arrs[f"ks_{li}"] = ch.kv_k_scales[li]
      arrs[f"vs_{li}"] = ch.kv_v_scales[li]
  has_mtp_chunk = ch.mtp_kv_k is not None and ch.mtp_kv_v is not None and ch.mtp_idx_k_blk is not None
  if has_mtp_chunk:
    assert ch.mtp_kv_k is not None and ch.mtp_kv_v is not None and ch.mtp_idx_k_blk is not None
    arrs["mk"] = ch.mtp_kv_k
    arrs["mv"] = ch.mtp_kv_v
    arrs["mib"] = ch.mtp_idx_k_blk
    if ch.mtp_kv_k_scales is not None and ch.mtp_kv_v_scales is not None:
      arrs["mks"] = ch.mtp_kv_k_scales
      arrs["mvs"] = ch.mtp_kv_v_scales
  meta = {
    "kv_format": ch.kv_format,
    "qsa_layers": list(ch.qsa_layers),
    "has_mtp": has_mtp_chunk,
    "payload_nbytes": ch.payload_nbytes,
  }
  return meta, arrs


def _unpack_chunk_arrays(key: str, meta: dict[str, Any], arrs: dict[str, np.ndarray]) -> _KvBlockChunk:
  layers = tuple(int(li) for li in meta["qsa_layers"])
  kv_fmt = str(meta["kv_format"])
  kv_k = {li: arrs[f"k_{li}"] for li in layers}
  kv_v = {li: arrs[f"v_{li}"] for li in layers}
  idx_k_blk = {li: arrs[f"ib_{li}"] for li in layers}
  kv_ks = {li: arrs[f"ks_{li}"] for li in layers} if kv_fmt == "nvfp4" else None
  kv_vs = {li: arrs[f"vs_{li}"] for li in layers} if kv_fmt == "nvfp4" else None
  mtp_k = arrs.get("mk") if meta.get("has_mtp") else None
  mtp_v = arrs.get("mv") if meta.get("has_mtp") else None
  mtp_ib = arrs.get("mib") if meta.get("has_mtp") else None
  mtp_ks = arrs.get("mks") if (meta.get("has_mtp") and kv_fmt == "nvfp4") else None
  mtp_vs = arrs.get("mvs") if (meta.get("has_mtp") and kv_fmt == "nvfp4") else None
  nb = int(meta["payload_nbytes"])
  return _KvBlockChunk(
    key=key, kv_format=kv_fmt, qsa_layers=layers,
    kv_k=kv_k, kv_v=kv_v, kv_k_scales=kv_ks, kv_v_scales=kv_vs, idx_k_blk=idx_k_blk,
    mtp_kv_k=mtp_k, mtp_kv_v=mtp_v, mtp_kv_k_scales=mtp_ks, mtp_kv_v_scales=mtp_vs,
    mtp_idx_k_blk=mtp_ib, payload_nbytes=nb, ram_nbytes=nb, in_ram=True, on_ssd=True,
  )


def _pack_snap_arrays(sn: _RecurrentSnapshot) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
  assert sn.gdn_conv is not None and sn.gdn_rec is not None and sn.ple_conv is not None
  assert sn.idx_k_ring_tail is not None and sn.tail_kv_k is not None and sn.tail_kv_v is not None and sn.tail_idx_k_blk is not None
  arrs: dict[str, np.ndarray] = {}
  for li, a in sn.gdn_conv.items():
    arrs[f"gc_{li}"] = a
  for li, a in sn.gdn_rec.items():
    arrs[f"gr_{li}"] = a
  for li, a in sn.ple_conv.items():
    arrs[f"pc_{li}"] = a
  for li, a in sn.idx_k_ring_tail.items():
    arrs[f"ir_{li}"] = a
    arrs[f"tk_{li}"] = sn.tail_kv_k[li]
    arrs[f"tv_{li}"] = sn.tail_kv_v[li]
    arrs[f"tb_{li}"] = sn.tail_idx_k_blk[li]
    if sn.tail_kv_k_scales is not None and sn.tail_kv_v_scales is not None:
      arrs[f"tks_{li}"] = sn.tail_kv_k_scales[li]
      arrs[f"tvs_{li}"] = sn.tail_kv_v_scales[li]
  if sn.last_hyper_x is not None:
    arrs["lhx"] = sn.last_hyper_x
  if sn.rope_tail_cos is not None and sn.rope_tail_sin is not None:
    arrs["rtc"] = sn.rope_tail_cos
    arrs["rts"] = sn.rope_tail_sin
  if sn.dflash2_ring_u16 is not None:
    arrs["df2"] = sn.dflash2_ring_u16
  if sn.has_mtp and sn.mtp_tail_kv_k is not None and sn.mtp_tail_kv_v is not None and sn.mtp_tail_idx_k_blk is not None and sn.mtp_idx_k_ring_tail is not None:
    arrs["mtk"] = sn.mtp_tail_kv_k
    arrs["mtv"] = sn.mtp_tail_kv_v
    arrs["mtb"] = sn.mtp_tail_idx_k_blk
    arrs["mtr"] = sn.mtp_idx_k_ring_tail
    if sn.mtp_tail_kv_k_scales is not None and sn.mtp_tail_kv_v_scales is not None:
      arrs["mtks"] = sn.mtp_tail_kv_k_scales
      arrs["mtvs"] = sn.mtp_tail_kv_v_scales
  meta = {
    "tokens": list(sn.tokens),
    "block_keys": list(sn.block_keys),
    "pos": sn.pos,
    "kv_format": sn.kv_format,
    "has_mtp": sn.has_mtp,
    "has_dflash2": sn.has_dflash2,
    "last_hx_present": sn.last_hx_present,
    "gdn_layers": sorted(sn.gdn_conv.keys()),
    "ple_layers": sorted(sn.ple_conv.keys()),
    "qsa_layers": sorted(sn.idx_k_ring_tail.keys()),
    "mtp_start_pos": sn.mtp_start_pos,
    "dflash2_ring_from": sn.dflash2_ring_from,
    "dflash2_ring_end": sn.dflash2_ring_end,
    "rope_delta": int(sn.rope_delta),
    "payload_nbytes": sn.payload_nbytes,
    "snap_ram_nbytes": sn.ram_nbytes,
  }
  return meta, arrs


def _lcp_len(a: tuple[int, ...], b: tuple[int, ...], start_min: int = 0) -> int:
  lim = min(len(a), len(b))
  lo = max(0, int(start_min))
  if lim < lo or (lo > 0 and a[:lo] != b[:lo]):
    return 0
  hi = lim
  while lo < hi:
    mid = (lo + hi + 1) // 2
    if a[lo:mid] == b[lo:mid]:
      lo = mid
    else:
      hi = mid - 1
  return lo


class RadixPrefixCache:
  """Radix prefix cache with 256-token KV block deduplication and optional O_DIRECT SSD tier."""

  def __init__(
    self,
    max_checkpoints: int = 48,
    max_bytes: int = 6 * 1024**3,
    ssd_dir: str | Path | None = None,
    ssd_max_bytes: int = 0,
    ckpt_cls: type[Any] | None = None,
  ):
    self.max_checkpoints = max(0, int(max_checkpoints))
    self.max_bytes = max(0, int(max_bytes))
    self._ckpt_cls = ckpt_cls
    self._ssd: SsdPrefixStore | None = (
      SsdPrefixStore(ssd_dir, int(ssd_max_bytes))
      if (ssd_dir is not None and int(ssd_max_bytes) >= ALIGN_BYTES and self.max_checkpoints > 0 and self.max_bytes > 0)
      else None
    )
    self._lock = threading.Lock()
    self._root = _RadixNode()
    self._chunks: OrderedDict[str, _KvBlockChunk] = OrderedDict()
    self._snaps: OrderedDict[str, _RecurrentSnapshot] = OrderedDict()
    self._recent_prompts: OrderedDict[tuple[int, ...], None] = OrderedDict()
    self._recent_prompts_cap = 64
    self.chunks_ram_bytes = 0
    self.snaps_ram_bytes = 0
    self.dedup_saved_bytes = 0
    self.split_checkpoints_captured = 0
    self.hits = 0
    self.misses = 0

  @property
  def enabled(self) -> bool:
    return self.max_checkpoints > 0 and self.max_bytes > 0

  @property
  def total_bytes(self) -> int:
    return self.chunks_ram_bytes + self.snaps_ram_bytes

  @property
  def capture_limit_bytes(self) -> int:
    if self._ssd is not None and self._ssd.enabled:
      return self.max_bytes + self._ssd.max_bytes
    return self.max_bytes

  @property
  def ssd_store(self) -> SsdPrefixStore | None:
    return self._ssd

  def __len__(self) -> int:
    with self._lock:
      return len(self._snaps)

  def _resolve_ckpt_cls(self):
    if self._ckpt_cls is not None:
      return self._ckpt_cls
    from model_qwen4 import PrefixCheckpoint
    return PrefixCheckpoint

  def _find_or_insert_node(self, tokens: tuple[int, ...]) -> _RadixNode:
    cur = self._root
    pos = 0
    n = len(tokens)
    while pos < n:
      tok0 = tokens[pos]
      child = cur.children.get(tok0)
      if child is None:
        leaf = _RadixNode(tokens[pos:], parent=cur)
        cur.children[tok0] = leaf
        return leaf
      edge = child.edge_tokens
      elen = len(edge)
      common = 0
      lim = min(elen, n - pos)
      while common < lim and edge[common] == tokens[pos + common]:
        common += 1
      if common == elen:
        cur = child
        pos += common
        continue
      mid = _RadixNode(edge[:common], parent=cur)
      cur.children[tok0] = mid
      child.edge_tokens = edge[common:]
      child.parent = mid
      mid.children[child.edge_tokens[0]] = child
      if pos + common == n:
        return mid
      leaf = _RadixNode(tokens[pos + common:], parent=mid)
      mid.children[leaf.edge_tokens[0]] = leaf
      return leaf
    return cur

  def _remove_node_if_empty(self, node: _RadixNode) -> None:
    cur: _RadixNode | None = node
    while cur is not None and cur is not self._root and not cur.snap_keys and not cur.children:
      par = cur.parent
      if par is not None and cur.edge_tokens:
        par.children.pop(cur.edge_tokens[0], None)
      cur = par
    if cur is not None and cur is not self._root and not cur.snap_keys and len(cur.children) == 1:
      only = next(iter(cur.children.values()))
      par = cur.parent
      if par is not None:
        only.edge_tokens = cur.edge_tokens + only.edge_tokens
        only.parent = par
        par.children[only.edge_tokens[0]] = only

  def _spill_chunk(self, ch: _KvBlockChunk) -> bool:
    if not ch.in_ram:
      return True
    if self._ssd is None or not self._ssd.enabled:
      return False
    meta, arrs = _pack_chunk_arrays(ch)
    if (ch.on_ssd and self._ssd.contains("blk", ch.key)) or self._ssd.submit_write("blk", ch.key, meta, arrs, ch.payload_nbytes):
      ch.kv_k = ch.kv_v = ch.kv_k_scales = ch.kv_v_scales = ch.idx_k_blk = None
      ch.mtp_kv_k = ch.mtp_kv_v = ch.mtp_kv_k_scales = ch.mtp_kv_v_scales = ch.mtp_idx_k_blk = None
      ch.in_ram = False
      ch.on_ssd = True
      self.chunks_ram_bytes -= ch.ram_nbytes
      ch.ram_nbytes = 0
      return True
    return False

  def _spill_snap(self, sn: _RecurrentSnapshot) -> bool:
    if not sn.in_ram:
      return True
    if self._ssd is None or not self._ssd.enabled:
      return False
    meta, arrs = _pack_snap_arrays(sn)
    if (sn.on_ssd and self._ssd.contains("snap", sn.key)) or self._ssd.submit_write("snap", sn.key, meta, arrs, sn.ram_nbytes):
      sn.gdn_conv = sn.gdn_rec = sn.ple_conv = sn.idx_k_ring_tail = None
      sn.tail_kv_k = sn.tail_kv_v = sn.tail_kv_k_scales = sn.tail_kv_v_scales = sn.tail_idx_k_blk = None
      sn.mtp_tail_kv_k = sn.mtp_tail_kv_v = sn.mtp_tail_kv_k_scales = sn.mtp_tail_kv_v_scales = None
      sn.mtp_tail_idx_k_blk = sn.mtp_idx_k_ring_tail = None
      sn.dflash2_ring_u16 = sn.last_hyper_x = None
      sn.in_ram = False
      sn.on_ssd = True
      self.snaps_ram_bytes -= sn.ram_nbytes
      sn.ram_nbytes = 0
      return True
    return False

  def _drop_snap_key(self, sn_key: str) -> None:
    sn = self._snaps.pop(sn_key, None)
    if sn is None:
      return
    if sn.in_ram:
      self.snaps_ram_bytes -= sn.ram_nbytes
      sn.in_ram = False
      sn.ram_nbytes = 0
    for bk in sn.block_keys:
      ch = self._chunks.get(bk)
      if ch is not None:
        ch.ref_count = max(0, ch.ref_count - 1)
        if ch.ref_count == 0 and (not ch.on_ssd or self._ssd is None):
          self._chunks.pop(bk, None)
          if ch.in_ram:
            self.chunks_ram_bytes -= ch.ram_nbytes
    node = self._find_node_exact(sn.tokens)
    if node is not None:
      try:
        node.snap_keys.remove(sn_key)
      except ValueError:
        pass
      self._remove_node_if_empty(node)

  def _find_node_exact(self, tokens: tuple[int, ...]) -> _RadixNode | None:
    cur = self._root
    pos = 0
    n = len(tokens)
    while pos < n:
      child = cur.children.get(tokens[pos])
      if child is None:
        return None
      edge = child.edge_tokens
      elen = len(edge)
      if pos + elen > n or tokens[pos : pos + elen] != edge:
        return None
      cur = child
      pos += elen
    return cur

  def _evict_ram_budget(self, reserve_bytes: int = 0, reserve_snaps: int = 0) -> None:
    for sk in list(self._snaps.keys()):
      if len(self._snaps) + reserve_snaps <= self.max_checkpoints and self.total_bytes + reserve_bytes <= self.max_bytes:
        break
      sn = self._snaps[sk]
      if len(self._snaps) + reserve_snaps > self.max_checkpoints:
        self._drop_snap_key(sk)
        continue
      if self._spill_snap(sn):
        self._snaps.move_to_end(sk)
      else:
        self._drop_snap_key(sk)
    if self.total_bytes + reserve_bytes > self.max_bytes:
      for bk in list(self._chunks.keys()):
        if self.total_bytes + reserve_bytes <= self.max_bytes:
          break
        ch = self._chunks[bk]
        if self._spill_chunk(ch):
          self._chunks.move_to_end(bk)
        elif ch.ref_count == 0:
          self._chunks.pop(bk, None)
          if ch.in_ram:
            self.chunks_ram_bytes -= ch.ram_nbytes

  def record_prompt(self, prompt_ids: Sequence[int]) -> None:
    if not self.enabled:
      return
    pt = tuple(int(t) for t in prompt_ids)
    if not pt:
      return
    with self._lock:
      self._recent_prompts[pt] = None
      self._recent_prompts.move_to_end(pt)
      while len(self._recent_prompts) > self._recent_prompts_cap:
        self._recent_prompts.popitem(last=False)

  def find_split_target(
    self,
    prompt_ids: Sequence[int],
    *,
    min_prefix: int = BLOCK_TOKENS,
    matched_len: int = 0,
    min_gain: int = BLOCK_TOKENS,
    align: int = 64,
    require_mtp: bool = False,
    require_dflash2: bool = False,
  ) -> int | None:
    """Return 64-aligned shared prefix boundary where an intermediate checkpoint should be captured, or None."""
    if not self.enabled:
      return None
    pt = tuple(int(t) for t in prompt_ids)
    n_p = len(pt)
    align_i = max(1, int(align))
    matched_i = max(0, int(matched_len))
    thresh = max(int(min_prefix), matched_i + int(min_gain), 1)
    if n_p <= thresh:
      return None

    with self._lock:
      radix_lcp = 0
      cur = self._root
      pos = 0
      while pos < n_p:
        child = cur.children.get(pt[pos])
        if child is None:
          break
        edge = child.edge_tokens
        elen = len(edge)
        lim = min(elen, n_p - pos)
        if edge[:lim] == pt[pos : pos + lim]:
          pos += lim
          radix_lcp = pos
          if lim < elen:
            break
          cur = child
          continue
        lo, hi = 0, lim
        while lo < hi:
          mid = (lo + hi + 1) // 2
          if edge[lo:mid] == pt[pos + lo : pos + mid]:
            lo = mid
          else:
            hi = mid - 1
        radix_lcp = pos + lo
        break

      best_lcp = radix_lcp if radix_lcp < n_p else 0
      cur_req = max(thresh, best_lcp + 1)
      for prev_pt in reversed(self._recent_prompts):
        if prev_pt == pt or len(prev_pt) < cur_req:
          continue
        lcp = _lcp_len(pt, prev_pt, start_min=cur_req)
        if lcp >= cur_req and lcp < n_p:
          best_lcp = lcp
          cur_req = best_lcp + 1
          if cur_req >= n_p:
            break

      if best_lcp < thresh or best_lcp >= n_p:
        return None

      target = (matched_i + ((best_lcp - matched_i) // align_i) * align_i) if align_i > 1 else best_lcp
      if target < thresh or target >= n_p:
        return None

      node: _RadixNode | None = self._root
      wpos = 0
      while wpos < target and node is not None:
        ch = node.children.get(pt[wpos])
        if ch is None:
          node = None
          break
        edge = ch.edge_tokens
        elen = len(edge)
        if wpos + elen > target or pt[wpos : wpos + elen] != edge:
          node = None
          break
        node = ch
        wpos += elen
      if node is not None and wpos == target:
        for sk in node.snap_keys:
          sn = self._snaps.get(sk)
          if sn is None:
            continue
          if require_mtp and not sn.has_mtp:
            continue
          if require_dflash2 and not sn.has_dflash2:
            continue
          if sn.last_hx_present:
            return None

    return int(target)

  def put(self, ckpt: Any, *, is_split: bool = False) -> None:
    if not self.enabled:
      return
    tokens = tuple(int(t) for t in ckpt.tokens)
    pos = len(tokens)
    if pos == 0:
      return
    kv_fmt = str(getattr(ckpt, "kv_format", "fp16"))
    has_mtp = bool(ckpt.has_mtp)
    has_df2 = bool(ckpt.has_dflash2)
    cr = 4
    qsa_layers = tuple(sorted(ckpt.kv_k.keys()))
    n_full = pos // BLOCK_TOKENS
    mtp_pos = (pos - 1) if has_mtp else 0
    tail_start = n_full * BLOCK_TOKENS

    new_chunks: list[_KvBlockChunk] = []
    reused_keys: list[str] = []
    block_keys: list[str] = []
    dedup_bytes = 0
    with self._lock:
      parent_k = "root"
      for bi in range(n_full):
        s0 = bi * BLOCK_TOKENS
        s1 = s0 + BLOCK_TOKENS
        blk_hash = _chunk_hash(parent_k, kv_fmt, has_mtp and (s1 <= mtp_pos), tokens[s0:s1])
        block_keys.append(blk_hash)
        existing = self._chunks.get(blk_hash)
        # SSD eviction can leave a referenced chunk in the index without a payload.
        if existing is not None and (
          existing.in_ram or (existing.on_ssd and self._ssd is not None and self._ssd.contains("blk", blk_hash))
        ):
          self._chunks.move_to_end(blk_hash)
          reused_keys.append(blk_hash)
          dedup_bytes += existing.payload_nbytes
          parent_k = blk_hash
          continue
        kv_k_sl = {li: ckpt.kv_k[li][:, s0:s1, :].copy() for li in qsa_layers}
        kv_v_sl = {li: ckpt.kv_v[li][:, s0:s1, :].copy() for li in qsa_layers}
        b0, b1 = s0 // cr, s1 // cr
        idx_sl = {li: ckpt.idx_k_blk[li][b0:b1, :].copy() for li in qsa_layers}
        ks_sl = {li: ckpt.kv_k_scales[li][:, s0:s1, :].copy() for li in qsa_layers} if (kv_fmt == "nvfp4" and ckpt.kv_k_scales is not None) else None
        vs_sl = {li: ckpt.kv_v_scales[li][:, s0:s1, :].copy() for li in qsa_layers} if (kv_fmt == "nvfp4" and ckpt.kv_v_scales is not None) else None
        c_nb = sum(a.nbytes for a in kv_k_sl.values()) + sum(a.nbytes for a in kv_v_sl.values()) + sum(a.nbytes for a in idx_sl.values())
        if ks_sl is not None and vs_sl is not None:
          c_nb += sum(a.nbytes for a in ks_sl.values()) + sum(a.nbytes for a in vs_sl.values())
        mk = mv = mks = mvs = mib = None
        if has_mtp and s1 <= mtp_pos and ckpt.mtp_kv_k is not None and ckpt.mtp_kv_v is not None and ckpt.mtp_idx_k_blk is not None:
          mk = ckpt.mtp_kv_k[:, s0:s1, :].copy()
          mv = ckpt.mtp_kv_v[:, s0:s1, :].copy()
          mib = ckpt.mtp_idx_k_blk[b0:b1, :].copy()
          c_nb += mk.nbytes + mv.nbytes + mib.nbytes
          if kv_fmt == "nvfp4" and getattr(ckpt, "mtp_kv_k_scales", None) is not None and getattr(ckpt, "mtp_kv_v_scales", None) is not None:
            mks = ckpt.mtp_kv_k_scales[:, s0:s1, :].copy()
            mvs = ckpt.mtp_kv_v_scales[:, s0:s1, :].copy()
            c_nb += mks.nbytes + mvs.nbytes
        new_chunks.append(_KvBlockChunk(
          key=blk_hash, kv_format=kv_fmt, qsa_layers=qsa_layers,
          kv_k=kv_k_sl, kv_v=kv_v_sl, kv_k_scales=ks_sl, kv_v_scales=vs_sl, idx_k_blk=idx_sl,
          mtp_kv_k=mk, mtp_kv_v=mv, mtp_kv_k_scales=mks, mtp_kv_v_scales=mvs, mtp_idx_k_blk=mib,
          payload_nbytes=c_nb, ram_nbytes=c_nb, in_ram=True,
        ))
        parent_k = blk_hash

      tb0 = tail_start // cr
      tail_k = {li: ckpt.kv_k[li][:, tail_start:, :].copy() for li in qsa_layers}
      tail_v = {li: ckpt.kv_v[li][:, tail_start:, :].copy() for li in qsa_layers}
      tail_ib = {li: ckpt.idx_k_blk[li][tb0:, :].copy() for li in qsa_layers}
      tail_ks = {li: ckpt.kv_k_scales[li][:, tail_start:, :].copy() for li in qsa_layers} if (kv_fmt == "nvfp4" and ckpt.kv_k_scales is not None) else None
      tail_vs = {li: ckpt.kv_v_scales[li][:, tail_start:, :].copy() for li in qsa_layers} if (kv_fmt == "nvfp4" and ckpt.kv_v_scales is not None) else None
      g_conv = {li: a.copy() for li, a in ckpt.gdn_conv.items()}
      g_rec = {li: a.copy() for li, a in ckpt.gdn_rec.items()}
      p_conv = {li: a.copy() for li, a in ckpt.ple_conv.items()}
      ir_tail = {li: a.copy() for li, a in ckpt.idx_k_ring_tail.items()}

      mtp_s0 = min(tail_start, mtp_pos)
      if has_mtp and (n_full > 0 and n_full * BLOCK_TOKENS > mtp_pos):
        mtp_s0 = max(0, (n_full - 1) * BLOCK_TOKENS)
      mtp_b0 = mtp_s0 // cr
      mt_k = ckpt.mtp_kv_k[:, mtp_s0:, :].copy() if (has_mtp and ckpt.mtp_kv_k is not None) else None
      mt_v = ckpt.mtp_kv_v[:, mtp_s0:, :].copy() if (has_mtp and ckpt.mtp_kv_v is not None) else None
      mt_ib = ckpt.mtp_idx_k_blk[mtp_b0:, :].copy() if (has_mtp and ckpt.mtp_idx_k_blk is not None) else None
      mt_r = ckpt.mtp_idx_k_ring_tail.copy() if (has_mtp and ckpt.mtp_idx_k_ring_tail is not None) else None
      mt_ks = ckpt.mtp_kv_k_scales[:, mtp_s0:, :].copy() if (has_mtp and kv_fmt == "nvfp4" and getattr(ckpt, "mtp_kv_k_scales", None) is not None) else None
      mt_vs = ckpt.mtp_kv_v_scales[:, mtp_s0:, :].copy() if (has_mtp and kv_fmt == "nvfp4" and getattr(ckpt, "mtp_kv_v_scales", None) is not None) else None
      df2_arr = ckpt.dflash2_ring_u16.copy() if ckpt.dflash2_ring_u16 is not None else None
      last_hx = ckpt.last_hyper_x.copy() if ckpt.last_hyper_x is not None else None
      r_delta = int(getattr(ckpt, "rope_delta", 0))
      r_tcos_src = getattr(ckpt, "rope_tail_cos", None)
      r_tsin_src = getattr(ckpt, "rope_tail_sin", None)
      r_tcos = r_tcos_src.copy() if r_tcos_src is not None else None
      r_tsin = r_tsin_src.copy() if r_tsin_src is not None else None

      s_nb = (
        sum(a.nbytes for a in g_conv.values()) + sum(a.nbytes for a in g_rec.values())
        + sum(a.nbytes for a in p_conv.values()) + sum(a.nbytes for a in ir_tail.values())
        + sum(a.nbytes for a in tail_k.values()) + sum(a.nbytes for a in tail_v.values()) + sum(a.nbytes for a in tail_ib.values())
      )
      if tail_ks is not None and tail_vs is not None:
        s_nb += sum(a.nbytes for a in tail_ks.values()) + sum(a.nbytes for a in tail_vs.values())
      for opt in (mt_k, mt_v, mt_ib, mt_r, mt_ks, mt_vs, df2_arr, last_hx, r_tcos, r_tsin):
        if opt is not None:
          s_nb += opt.nbytes

      need_ram = s_nb + sum(c.ram_nbytes for c in new_chunks)
      if need_ram > self.max_bytes and (self._ssd is None or not self._ssd.enabled):
        return

      for bk in reused_keys:
        self._chunks[bk].ref_count += 1

      sn_key = _snap_hash(tokens, kv_fmt, has_mtp, has_df2, rope_delta=r_delta)
      if sn_key in self._snaps:
        self._drop_snap_key(sn_key)

      self._evict_ram_budget(reserve_bytes=need_ram, reserve_snaps=1)
      for ch in new_chunks:
        # Count references after replacing the old snapshot and evicting any others.
        previous = self._chunks.get(ch.key)
        ch.ref_count = 1 + (previous.ref_count if previous is not None else 0)
        self._chunks[ch.key] = ch
        self.chunks_ram_bytes += ch.ram_nbytes
      for bk in block_keys:
        if bk in self._chunks:
          self._chunks.move_to_end(bk)

      sn = _RecurrentSnapshot(
        key=sn_key, tokens=tokens, block_keys=tuple(block_keys), pos=pos, kv_format=kv_fmt,
        has_mtp=has_mtp, has_dflash2=has_df2, last_hx_present=(last_hx is not None),
        gdn_conv=g_conv, gdn_rec=g_rec, ple_conv=p_conv, idx_k_ring_tail=ir_tail,
        tail_kv_k=tail_k, tail_kv_v=tail_v, tail_kv_k_scales=tail_ks, tail_kv_v_scales=tail_vs,
        tail_idx_k_blk=tail_ib, mtp_tail_kv_k=mt_k, mtp_tail_kv_v=mt_v,
        mtp_tail_kv_k_scales=mt_ks, mtp_tail_kv_v_scales=mt_vs, mtp_tail_idx_k_blk=mt_ib,
        mtp_idx_k_ring_tail=mt_r, mtp_start_pos=mtp_s0,
        dflash2_ring_u16=df2_arr, dflash2_ring_from=int(ckpt.dflash2_ring_from),
        dflash2_ring_end=int(ckpt.dflash2_ring_end), last_hyper_x=last_hx,
        rope_delta=r_delta, rope_tail_cos=r_tcos, rope_tail_sin=r_tsin,
        payload_nbytes=int(ckpt.nbytes), ram_nbytes=s_nb, in_ram=True,
      )
      self._snaps[sn_key] = sn
      self.snaps_ram_bytes += s_nb
      node = self._find_or_insert_node(tokens)
      if sn_key not in node.snap_keys:
        node.snap_keys.insert(0, sn_key)
      self.dedup_saved_bytes += dedup_bytes
      if is_split:
        self.split_checkpoints_captured += 1
      if self._ssd is not None and self.total_bytes > self.max_bytes:
        self._evict_ram_budget(reserve_bytes=0)

  def _materialize_chunk(self, bk: str) -> _KvBlockChunk | None:
    with self._lock:
      ch = self._chunks.get(bk)
      if ch is None:
        return None
      if ch.in_ram:
        self._chunks.move_to_end(bk)
        return _KvBlockChunk(
          key=ch.key, kv_format=ch.kv_format, qsa_layers=ch.qsa_layers,
          kv_k=dict(ch.kv_k) if ch.kv_k is not None else None,
          kv_v=dict(ch.kv_v) if ch.kv_v is not None else None,
          kv_k_scales=dict(ch.kv_k_scales) if ch.kv_k_scales is not None else None,
          kv_v_scales=dict(ch.kv_v_scales) if ch.kv_v_scales is not None else None,
          idx_k_blk=dict(ch.idx_k_blk) if ch.idx_k_blk is not None else None,
          mtp_kv_k=ch.mtp_kv_k,
          mtp_kv_v=ch.mtp_kv_v,
          mtp_kv_k_scales=ch.mtp_kv_k_scales,
          mtp_kv_v_scales=ch.mtp_kv_v_scales,
          mtp_idx_k_blk=ch.mtp_idx_k_blk,
          payload_nbytes=ch.payload_nbytes, ram_nbytes=ch.ram_nbytes, in_ram=True, on_ssd=ch.on_ssd,
        )
      on_ssd = ch.on_ssd
    if self._ssd is None or not on_ssd:
      return None
    loaded = self._ssd.load("blk", bk)
    if loaded is None:
      with self._lock:
        ch_now = self._chunks.get(bk)
        if ch_now is not None and not ch_now.in_ram:
          ch_now.on_ssd = False
      return None
    return _unpack_chunk_arrays(bk, loaded[0], loaded[1])

  def _materialize_snap(self, sn: _RecurrentSnapshot) -> _RecurrentSnapshot | None:
    with self._lock:
      cur = self._snaps.get(sn.key, sn)
      if cur.in_ram:
        return _RecurrentSnapshot(
          key=cur.key, tokens=cur.tokens, block_keys=cur.block_keys, pos=cur.pos, kv_format=cur.kv_format,
          has_mtp=cur.has_mtp, has_dflash2=cur.has_dflash2, last_hx_present=cur.last_hx_present,
          gdn_conv=dict(cur.gdn_conv) if cur.gdn_conv is not None else None,
          gdn_rec=dict(cur.gdn_rec) if cur.gdn_rec is not None else None,
          ple_conv=dict(cur.ple_conv) if cur.ple_conv is not None else None,
          idx_k_ring_tail=dict(cur.idx_k_ring_tail) if cur.idx_k_ring_tail is not None else None,
          tail_kv_k=dict(cur.tail_kv_k) if cur.tail_kv_k is not None else None,
          tail_kv_v=dict(cur.tail_kv_v) if cur.tail_kv_v is not None else None,
          tail_kv_k_scales=dict(cur.tail_kv_k_scales) if cur.tail_kv_k_scales is not None else None,
          tail_kv_v_scales=dict(cur.tail_kv_v_scales) if cur.tail_kv_v_scales is not None else None,
          tail_idx_k_blk=dict(cur.tail_idx_k_blk) if cur.tail_idx_k_blk is not None else None,
          mtp_tail_kv_k=cur.mtp_tail_kv_k,
          mtp_tail_kv_v=cur.mtp_tail_kv_v,
          mtp_tail_kv_k_scales=cur.mtp_tail_kv_k_scales,
          mtp_tail_kv_v_scales=cur.mtp_tail_kv_v_scales,
          mtp_tail_idx_k_blk=cur.mtp_tail_idx_k_blk,
          mtp_idx_k_ring_tail=cur.mtp_idx_k_ring_tail,
          mtp_start_pos=cur.mtp_start_pos,
          dflash2_ring_u16=cur.dflash2_ring_u16,
          dflash2_ring_from=cur.dflash2_ring_from,
          dflash2_ring_end=cur.dflash2_ring_end,
          last_hyper_x=cur.last_hyper_x,
          rope_delta=cur.rope_delta,
          rope_tail_cos=cur.rope_tail_cos,
          rope_tail_sin=cur.rope_tail_sin,
          payload_nbytes=cur.payload_nbytes, ram_nbytes=cur.ram_nbytes, in_ram=True, on_ssd=cur.on_ssd,
        )
      snap_key = cur.key
      on_ssd = cur.on_ssd
    if self._ssd is None or not on_ssd:
      return None
    loaded = self._ssd.load("snap", snap_key)
    if loaded is None:
      return None
    meta, arrs = loaded
    g_ls = [int(x) for x in meta["gdn_layers"]]
    p_ls = [int(x) for x in meta["ple_layers"]]
    q_ls = [int(x) for x in meta["qsa_layers"]]
    kv_fmt = str(meta["kv_format"])
    has_mtp = bool(meta["has_mtp"])
    return _RecurrentSnapshot(
      key=sn.key,
      tokens=tuple(int(t) for t in meta["tokens"]),
      block_keys=tuple(str(k) for k in meta["block_keys"]),
      pos=int(meta["pos"]),
      kv_format=kv_fmt,
      has_mtp=has_mtp,
      has_dflash2=bool(meta["has_dflash2"]),
      last_hx_present=bool(meta["last_hx_present"]),
      gdn_conv={li: arrs[f"gc_{li}"] for li in g_ls},
      gdn_rec={li: arrs[f"gr_{li}"] for li in g_ls},
      ple_conv={li: arrs[f"pc_{li}"] for li in p_ls},
      idx_k_ring_tail={li: arrs[f"ir_{li}"] for li in q_ls},
      tail_kv_k={li: arrs[f"tk_{li}"] for li in q_ls},
      tail_kv_v={li: arrs[f"tv_{li}"] for li in q_ls},
      tail_kv_k_scales={li: arrs[f"tks_{li}"] for li in q_ls} if kv_fmt == "nvfp4" else None,
      tail_kv_v_scales={li: arrs[f"tvs_{li}"] for li in q_ls} if kv_fmt == "nvfp4" else None,
      tail_idx_k_blk={li: arrs[f"tb_{li}"] for li in q_ls},
      mtp_tail_kv_k=arrs.get("mtk") if has_mtp else None,
      mtp_tail_kv_v=arrs.get("mtv") if has_mtp else None,
      mtp_tail_kv_k_scales=arrs.get("mtks") if (has_mtp and kv_fmt == "nvfp4") else None,
      mtp_tail_kv_v_scales=arrs.get("mtvs") if (has_mtp and kv_fmt == "nvfp4") else None,
      mtp_tail_idx_k_blk=arrs.get("mtb") if has_mtp else None,
      mtp_idx_k_ring_tail=arrs.get("mtr") if has_mtp else None,
      mtp_start_pos=int(meta["mtp_start_pos"]),
      dflash2_ring_u16=arrs.get("df2"),
      dflash2_ring_from=int(meta["dflash2_ring_from"]),
      dflash2_ring_end=int(meta["dflash2_ring_end"]),
      last_hyper_x=arrs.get("lhx"),
      rope_delta=int(meta.get("rope_delta", 0)),
      rope_tail_cos=arrs.get("rtc"),
      rope_tail_sin=arrs.get("rts"),
      payload_nbytes=int(meta["payload_nbytes"]),
      ram_nbytes=int(meta["snap_ram_nbytes"]),
      in_ram=True,
      on_ssd=True,
    )

  def _assemble_checkpoint(self, sn_src: _RecurrentSnapshot, chunks: list[_KvBlockChunk]) -> Any:
    sn = self._materialize_snap(sn_src)
    if sn is None:
      return None
    assert sn.gdn_conv is not None and sn.gdn_rec is not None and sn.ple_conv is not None
    assert sn.idx_k_ring_tail is not None and sn.tail_kv_k is not None and sn.tail_kv_v is not None and sn.tail_idx_k_blk is not None
    qsa_layers = sorted(sn.tail_kv_k.keys())
    kv_k: dict[int, np.ndarray] = {}
    kv_v: dict[int, np.ndarray] = {}
    idx_k_blk: dict[int, np.ndarray] = {}
    kv_ks: dict[int, np.ndarray] | None = {} if sn.kv_format == "nvfp4" else None
    kv_vs: dict[int, np.ndarray] | None = {} if sn.kv_format == "nvfp4" else None

    for li in qsa_layers:
      k_parts = [ch.kv_k[li] for ch in chunks if ch.kv_k is not None] + [sn.tail_kv_k[li]]
      v_parts = [ch.kv_v[li] for ch in chunks if ch.kv_v is not None] + [sn.tail_kv_v[li]]
      ib_parts = [ch.idx_k_blk[li] for ch in chunks if ch.idx_k_blk is not None] + [sn.tail_idx_k_blk[li]]
      assert len(k_parts) == len(chunks) + 1 and len(v_parts) == len(chunks) + 1 and len(ib_parts) == len(chunks) + 1
      kv_k[li] = np.concatenate(k_parts, axis=1) if len(k_parts) > 1 else k_parts[0].copy()
      kv_v[li] = np.concatenate(v_parts, axis=1) if len(v_parts) > 1 else v_parts[0].copy()
      idx_k_blk[li] = np.concatenate(ib_parts, axis=0) if len(ib_parts) > 1 else ib_parts[0].copy()
      if kv_ks is not None and kv_vs is not None:
        ks_parts = [ch.kv_k_scales[li] for ch in chunks if ch.kv_k_scales is not None]
        vs_parts = [ch.kv_v_scales[li] for ch in chunks if ch.kv_v_scales is not None]
        if sn.tail_kv_k_scales is not None and sn.tail_kv_v_scales is not None:
          ks_parts.append(sn.tail_kv_k_scales[li])
          vs_parts.append(sn.tail_kv_v_scales[li])
        assert len(ks_parts) == len(chunks) + 1 and len(vs_parts) == len(chunks) + 1
        kv_ks[li] = np.concatenate(ks_parts, axis=1) if len(ks_parts) > 1 else ks_parts[0].copy()
        kv_vs[li] = np.concatenate(vs_parts, axis=1) if len(vs_parts) > 1 else vs_parts[0].copy()

    mk = mv = mks = mvs = mib = mt_ring = None
    if sn.has_mtp and sn.mtp_tail_kv_k is not None and sn.mtp_tail_kv_v is not None and sn.mtp_tail_idx_k_blk is not None:
      n_mtp_full = sn.mtp_start_pos // BLOCK_TOKENS
      mtp_chunks = chunks[:n_mtp_full]
      mk_parts = [ch.mtp_kv_k for ch in mtp_chunks if ch.mtp_kv_k is not None] + [sn.mtp_tail_kv_k]
      mv_parts = [ch.mtp_kv_v for ch in mtp_chunks if ch.mtp_kv_v is not None] + [sn.mtp_tail_kv_v]
      mib_parts = [ch.mtp_idx_k_blk for ch in mtp_chunks if ch.mtp_idx_k_blk is not None] + [sn.mtp_tail_idx_k_blk]
      mk = np.concatenate(mk_parts, axis=1) if len(mk_parts) > 1 else mk_parts[0].copy()
      mv = np.concatenate(mv_parts, axis=1) if len(mv_parts) > 1 else mv_parts[0].copy()
      mib = np.concatenate(mib_parts, axis=0) if len(mib_parts) > 1 else mib_parts[0].copy()
      mt_ring = sn.mtp_idx_k_ring_tail.copy() if sn.mtp_idx_k_ring_tail is not None else None
      if sn.kv_format == "nvfp4" and sn.mtp_tail_kv_k_scales is not None and sn.mtp_tail_kv_v_scales is not None:
        mks_parts = [ch.mtp_kv_k_scales for ch in mtp_chunks if ch.mtp_kv_k_scales is not None] + [sn.mtp_tail_kv_k_scales]
        mvs_parts = [ch.mtp_kv_v_scales for ch in mtp_chunks if ch.mtp_kv_v_scales is not None] + [sn.mtp_tail_kv_v_scales]
        mks = np.concatenate(mks_parts, axis=1) if len(mks_parts) > 1 else mks_parts[0].copy()
        mvs = np.concatenate(mvs_parts, axis=1) if len(mvs_parts) > 1 else mvs_parts[0].copy()

    ckpt_cls = self._resolve_ckpt_cls()
    return ckpt_cls(
      tokens=sn.tokens,
      gdn_conv={li: a.copy() for li, a in sn.gdn_conv.items()},
      gdn_rec={li: a.copy() for li, a in sn.gdn_rec.items()},
      ple_conv={li: a.copy() for li, a in sn.ple_conv.items()},
      kv_k=kv_k,
      kv_v=kv_v,
      idx_k_blk=idx_k_blk,
      idx_k_ring_tail={li: a.copy() for li, a in sn.idx_k_ring_tail.items()},
      mtp_kv_k=mk,
      mtp_kv_v=mv,
      mtp_idx_k_blk=mib,
      mtp_idx_k_ring_tail=mt_ring,
      dflash2_ring_u16=sn.dflash2_ring_u16.copy() if sn.dflash2_ring_u16 is not None else None,
      dflash2_ring_from=sn.dflash2_ring_from,
      dflash2_ring_end=sn.dflash2_ring_end,
      last_hyper_x=sn.last_hyper_x.copy() if sn.last_hyper_x is not None else None,
      rope_delta=int(sn.rope_delta),
      rope_tail_cos=sn.rope_tail_cos.copy() if sn.rope_tail_cos is not None else None,
      rope_tail_sin=sn.rope_tail_sin.copy() if sn.rope_tail_sin is not None else None,
      nbytes=sn.payload_nbytes,
      kv_format=sn.kv_format,
      kv_k_scales=kv_ks,
      kv_v_scales=kv_vs,
      mtp_kv_k_scales=mks,
      mtp_kv_v_scales=mvs,
    )

  def match(
    self,
    prompt_ids: list[int],
    min_prefix: int = 64,
    require_mtp: bool = False,
    require_dflash2: bool = False,
    allow_exact: bool = True,
  ) -> Any | None:
    pt = tuple(int(t) for t in prompt_ids)
    n_p = len(pt)
    if n_p < min_prefix:
      with self._lock:
        self.misses += 1
      return None

    candidates: list[_RecurrentSnapshot] = []
    with self._lock:
      if not self._snaps:
        self.misses += 1
        return None
      cur = self._root
      pos = 0
      while pos <= n_p:
        for sk in cur.snap_keys:
          sn = self._snaps.get(sk)
          if sn is None:
            continue
          if require_mtp and not sn.has_mtp:
            continue
          if require_dflash2 and not sn.has_dflash2:
            continue
          max_ok = n_p if (allow_exact and sn.last_hx_present) else (n_p - 1)
          if pos >= min_prefix and pos <= max_ok:
            candidates.append(sn)
        if pos == n_p:
          break
        child = cur.children.get(pt[pos])
        if child is None:
          break
        edge = child.edge_tokens
        elen = len(edge)
        if pos + elen > n_p or pt[pos : pos + elen] != edge:
          break
        cur = child
        pos += elen

    for sn in reversed(candidates):
      chunks: list[_KvBlockChunk] = []
      ok = True
      for bk in sn.block_keys:
        ch = self._materialize_chunk(bk)
        if ch is None:
          ok = False
          break
        chunks.append(ch)
      if not ok:
        continue
      ckpt = self._assemble_checkpoint(sn, chunks)
      if ckpt is not None:
        with self._lock:
          if sn.key in self._snaps:
            self._snaps.move_to_end(sn.key)
          self.hits += 1
        return ckpt

    with self._lock:
      self.misses += 1
    return None

  def spill_lru_to_ssd(self) -> int:
    """Persist eligible RAM snapshots and unpinned chunks synchronously to the SSD tier."""
    if self._ssd is None or not self._ssd.enabled:
      return 0
    spilled = 0
    with self._lock:
      snap_items = [(k, sn) for k, sn in self._snaps.items() if sn.in_ram]
    for k, sn in snap_items:
      meta, arrs = _pack_snap_arrays(sn)
      if self._ssd.write_sync("snap", k, meta, arrs):
        with self._lock:
          cur = self._snaps.get(k)
          if cur is not None and cur.in_ram:
            cur.gdn_conv = cur.gdn_rec = cur.ple_conv = cur.idx_k_ring_tail = None
            cur.tail_kv_k = cur.tail_kv_v = cur.tail_kv_k_scales = cur.tail_kv_v_scales = cur.tail_idx_k_blk = None
            cur.mtp_tail_kv_k = cur.mtp_tail_kv_v = cur.mtp_tail_kv_k_scales = cur.mtp_tail_kv_v_scales = None
            cur.mtp_tail_idx_k_blk = cur.mtp_idx_k_ring_tail = None
            cur.dflash2_ring_u16 = cur.last_hyper_x = None
            cur.in_ram = False
            cur.on_ssd = True
            self.snaps_ram_bytes -= cur.ram_nbytes
            cur.ram_nbytes = 0
            spilled += 1
    with self._lock:
      blk_items = [(k, ch) for k, ch in self._chunks.items() if ch.in_ram]
    for k, ch in blk_items:
      meta, arrs = _pack_chunk_arrays(ch)
      if self._ssd.write_sync("blk", k, meta, arrs):
        with self._lock:
          cur = self._chunks.get(k)
          if cur is not None and cur.in_ram:
            cur.kv_k = cur.kv_v = cur.kv_k_scales = cur.kv_v_scales = cur.idx_k_blk = None
            cur.mtp_kv_k = cur.mtp_kv_v = cur.mtp_kv_k_scales = cur.mtp_kv_v_scales = cur.mtp_idx_k_blk = None
            cur.in_ram = False
            cur.on_ssd = True
            self.chunks_ram_bytes -= cur.ram_nbytes
            cur.ram_nbytes = 0
            spilled += 1
    return spilled

  def clear(self) -> None:
    with self._lock:
      self._root = _RadixNode()
      self._chunks.clear()
      self._snaps.clear()
      self._recent_prompts.clear()
      self.chunks_ram_bytes = 0
      self.snaps_ram_bytes = 0
    if self._ssd is not None:
      self._ssd.clear()

  def close(self) -> None:
    if self._ssd is not None:
      self._ssd.close()

  def stats(self) -> dict[str, Any]:
    ssd_st = self._ssd.stats() if self._ssd is not None else {
      "enabled": False, "entries": 0, "used_mb": 0.0, "max_mb": 0.0, "hits": 0, "writes": 0, "evictions": 0, "crc_errors": 0,
    }
    with self._lock:
      kv_blocks_ram = sum(1 for c in self._chunks.values() if c.in_ram)
      out: dict[str, Any] = {
        "enabled": self.enabled,
        "entries": len(self._snaps),
        "max_entries": self.max_checkpoints,
        "used_mb": round(self.total_bytes / (1024**2), 1),
        "max_mb": round(self.max_bytes / (1024**2), 1),
        "hits": self.hits,
        "misses": self.misses,
        "split_checkpoints_captured": self.split_checkpoints_captured,
        "kv_blocks_ram": kv_blocks_ram,
        "kv_blocks_total": len(self._chunks),
        "kv_blocks_dedup_saved_mb": round(self.dedup_saved_bytes / (1024**2), 2),
        "ssd_enabled": ssd_st["enabled"],
        "ssd_entries": ssd_st["entries"],
        "ssd_used_mb": ssd_st["used_mb"],
        "ssd_max_mb": ssd_st["max_mb"],
        "ssd_hits": ssd_st["hits"],
        "ssd_writes": ssd_st["writes"],
        "ssd_evictions": ssd_st["evictions"],
      }
    return out
