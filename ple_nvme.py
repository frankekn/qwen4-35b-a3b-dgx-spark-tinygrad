"""GB10 unified-memory safe NVMe PLE lookup for Qwen4-35B-A3B.

Supports O_DIRECT + io_uring sorted page-coalesced reads + S3-FIFO bounded hot cache
with zero Linux OS page-cache growth (verified via mincore), parameterized for
Qwen4's row_dim=128 in NVFP4 (72 B/row), MXFP8 (132 B/row), or lossless BF16 (256 B/row).
"""

from __future__ import annotations

from collections import OrderedDict, deque
import ctypes
import ctypes.util
import json
import mmap
import os
from pathlib import Path
import queue
import sys
import threading
from typing import Sequence

import numpy as np

from checkpoint import QWEN4_35B_A3B, Checkpoint, Shard, fetch_json
from quant_sm121 import dequant_mxfp8, dequant_nvfp4


PLE_ROW_DIM = 128
PLE_ROW_BYTES_BY_FMT = {
  "nvfp4": PLE_ROW_DIM // 2 + PLE_ROW_DIM // 16,  # 72 B
  "mxfp8": PLE_ROW_DIM + PLE_ROW_DIM // 32,       # 132 B
  "bf16": PLE_ROW_DIM * 2,                         # 256 B
}
ALIGN_BYTES = 4096
IO_URING_SLOT_BYTES = 16384

_LIBC_NAME = ctypes.util.find_library("c") or "libc.so.6"
_LIBC = ctypes.CDLL(_LIBC_NAME, use_errno=True)
_LIBC.pread.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_longlong]
_LIBC.pread.restype = ctypes.c_ssize_t
_LIBC.syscall.restype = ctypes.c_long

_NR_IO_URING_SETUP = 425
_NR_IO_URING_ENTER = 426
_IORING_OP_READ = 22
_IORING_ENTER_GETEVENTS = 1
_IORING_OFF_SQ_RING = 0
_IORING_OFF_CQ_RING = 0x8000000
_IORING_OFF_SQES = 0x10000000


class _IoSqringOffsets(ctypes.Structure):
  _fields_ = [
    ("head", ctypes.c_uint32), ("tail", ctypes.c_uint32), ("ring_mask", ctypes.c_uint32),
    ("ring_entries", ctypes.c_uint32), ("flags", ctypes.c_uint32), ("dropped", ctypes.c_uint32),
    ("array", ctypes.c_uint32), ("resv1", ctypes.c_uint32), ("user_addr", ctypes.c_uint64),
  ]


class _IoCqringOffsets(ctypes.Structure):
  _fields_ = [
    ("head", ctypes.c_uint32), ("tail", ctypes.c_uint32), ("ring_mask", ctypes.c_uint32),
    ("ring_entries", ctypes.c_uint32), ("overflow", ctypes.c_uint32), ("cqes", ctypes.c_uint32),
    ("flags", ctypes.c_uint32), ("resv1", ctypes.c_uint32), ("user_addr", ctypes.c_uint64),
  ]


class _IoUringParams(ctypes.Structure):
  _fields_ = [
    ("sq_entries", ctypes.c_uint32), ("cq_entries", ctypes.c_uint32), ("flags", ctypes.c_uint32),
    ("sq_thread_cpu", ctypes.c_uint32), ("sq_thread_idle", ctypes.c_uint32), ("features", ctypes.c_uint32),
    ("wq_fd", ctypes.c_uint32), ("resv", ctypes.c_uint32 * 3),
    ("sq_off", _IoSqringOffsets), ("cq_off", _IoCqringOffsets),
  ]


class _IoUringSqe(ctypes.Structure):
  _fields_ = [
    ("opcode", ctypes.c_uint8), ("flags", ctypes.c_uint8), ("ioprio", ctypes.c_uint16),
    ("fd", ctypes.c_int32), ("off", ctypes.c_uint64), ("addr", ctypes.c_uint64),
    ("len", ctypes.c_uint32), ("rw_flags", ctypes.c_int32), ("user_data", ctypes.c_uint64),
    ("buf_index", ctypes.c_uint16), ("personality", ctypes.c_uint16), ("splice_fd_in", ctypes.c_int32),
    ("addr3", ctypes.c_uint64), ("_pad2", ctypes.c_uint64),
  ]


class _IoUringCqe(ctypes.Structure):
  _fields_ = [("user_data", ctypes.c_uint64), ("res", ctypes.c_int32), ("flags", ctypes.c_uint32)]


assert ctypes.sizeof(_IoUringSqe) == 64 and ctypes.sizeof(_IoUringCqe) == 16


class _IoUringBatchReader:
  """Zero-dependency ctypes Linux io_uring batch O_DIRECT reader."""

  def __init__(self, qd: int = 256, slot_bytes: int = IO_URING_SLOT_BYTES, align: int = ALIGN_BYTES):
    self.qd = int(qd)
    self.slot_bytes = int(slot_bytes)
    self.align = int(align)
    self._ring_fd = -1
    self._sq_mm: mmap.mmap | None = None
    self._cq_mm: mmap.mmap | None = None
    self._sqes_mm: mmap.mmap | None = None
    self._bounce_mm: mmap.mmap | None = None
    self._sq_tail = None
    self._sq_mask = 0
    self._sq_arr = None
    self._cq_head = None
    self._cq_mask = 0
    self._cqes = None
    self._sqes = None
    self._bounce_arr = None
    self._bounce_addr = 0
    self._bounce_mv: memoryview | None = None
    self.active = False

    if sys.platform != "linux":
      return
    p = _IoUringParams()
    fd = int(_LIBC.syscall(ctypes.c_long(_NR_IO_URING_SETUP), ctypes.c_long(self.qd), ctypes.byref(p)))
    if fd < 0:
      return
    try:
      self._ring_fd = fd
      self.qd = min(self.qd, int(p.sq_entries))
      sring_sz = int(p.sq_off.array) + int(p.sq_entries) * 4
      cring_sz = int(p.cq_off.cqes) + int(p.cq_entries) * 16
      self._sq_mm = mmap.mmap(fd, sring_sz, mmap.MAP_SHARED, mmap.PROT_READ | mmap.PROT_WRITE, offset=_IORING_OFF_SQ_RING)
      self._cq_mm = mmap.mmap(fd, cring_sz, mmap.MAP_SHARED, mmap.PROT_READ | mmap.PROT_WRITE, offset=_IORING_OFF_CQ_RING)
      self._sqes_mm = mmap.mmap(fd, int(p.sq_entries) * 64, mmap.MAP_SHARED, mmap.PROT_READ | mmap.PROT_WRITE, offset=_IORING_OFF_SQES)
      self._bounce_mm = mmap.mmap(-1, self.qd * self.slot_bytes)

      self._sq_tail = ctypes.c_uint32.from_buffer(self._sq_mm, int(p.sq_off.tail))
      self._sq_mask = int(ctypes.c_uint32.from_buffer(self._sq_mm, int(p.sq_off.ring_mask)).value)
      self._sq_arr = (ctypes.c_uint32 * int(p.sq_entries)).from_buffer(self._sq_mm, int(p.sq_off.array))
      self._cq_head = ctypes.c_uint32.from_buffer(self._cq_mm, int(p.cq_off.head))
      self._cq_mask = int(ctypes.c_uint32.from_buffer(self._cq_mm, int(p.cq_off.ring_mask)).value)
      self._cqes = (_IoUringCqe * int(p.cq_entries)).from_buffer(self._cq_mm, int(p.cq_off.cqes))
      self._sqes = (_IoUringSqe * int(p.sq_entries)).from_buffer(self._sqes_mm)
      self._bounce_arr = (ctypes.c_char * (self.qd * self.slot_bytes)).from_buffer(self._bounce_mm)
      self._bounce_addr = ctypes.addressof(self._bounce_arr)
      self._bounce_mv = memoryview(self._bounce_mm)
      self.active = True
    except OSError:
      self.close()

  def read_batch(self, jobs: list[tuple[int, int, int]]) -> list[bytes]:
    if not jobs:
      return []
    assert self.active and self._sq_tail is not None and self._sq_arr is not None
    assert self._cq_head is not None and self._cqes is not None and self._sqes is not None
    assert self._bounce_mv is not None

    results: list[bytes] = [b""] * len(jobs)
    align = self.align
    slot_sz = self.slot_bytes
    for base in range(0, len(jobs), self.qd):
      chunk = jobs[base:base + self.qd]
      meta: list[tuple[int, int, int, int]] = []
      tail = int(self._sq_tail.value)
      for s, (fd, off, length) in enumerate(chunk):
        a_off = (off // align) * align
        a_end = ((off + length + align - 1) // align) * align
        a_len = a_end - a_off
        if a_len > slot_sz:
          raise ValueError(f"io_uring read exceeds slot size: {a_len} > {slot_sz}")
        idx = tail & self._sq_mask
        sqe = self._sqes[idx]
        sqe.opcode = _IORING_OP_READ
        sqe.flags = 0
        sqe.ioprio = 0
        sqe.fd = fd
        sqe.off = a_off
        sqe.addr = self._bounce_addr + s * slot_sz
        sqe.len = a_len
        sqe.rw_flags = 0
        sqe.user_data = s
        sqe.buf_index = 0
        sqe.personality = 0
        sqe.splice_fd_in = 0
        sqe.addr3 = 0
        sqe._pad2 = 0
        self._sq_arr[idx] = idx
        tail = (tail + 1) & 0xFFFFFFFF
        meta.append((s, off - a_off, length, a_len))
      self._sq_tail.value = tail
      n_sub = len(chunk)
      ret = int(_LIBC.syscall(
        ctypes.c_long(_NR_IO_URING_ENTER), ctypes.c_int(self._ring_fd),
        ctypes.c_uint(n_sub), ctypes.c_uint(n_sub), ctypes.c_uint(_IORING_ENTER_GETEVENTS),
        ctypes.c_void_p(0), ctypes.c_size_t(0),
      ))
      if ret < 0:
        err = ctypes.get_errno()
        raise OSError(err, f"io_uring_enter failed: errno={err}")
      head = int(self._cq_head.value)
      for _ in range(n_sub):
        cqe = self._cqes[head & self._cq_mask]
        s = int(cqe.user_data)
        res = int(cqe.res)
        head = (head + 1) & 0xFFFFFFFF
        _, rel, length, _ = meta[s]
        if res < rel + length:
          raise OSError(f"io_uring read short/error: res={res}, need={rel + length}")
        b_start = s * slot_sz + rel
        results[base + s] = bytes(self._bounce_mv[b_start:b_start + length])
      self._cq_head.value = head
    return results

  def close(self) -> None:
    self.active = False
    if self._bounce_mv is not None:
      self._bounce_mv.release()
      self._bounce_mv = None
    self._bounce_arr = None
    self._sq_tail = None
    self._sq_arr = None
    self._cq_head = None
    self._cqes = None
    self._sqes = None
    for attr in ("_bounce_mm", "_sqes_mm", "_cq_mm", "_sq_mm"):
      mm = getattr(self, attr, None)
      if mm is not None:
        mm.close()
        setattr(self, attr, None)
    if self._ring_fd >= 0:
      try:
        os.close(self._ring_fd)
      except OSError:
        pass
      self._ring_fd = -1


def row_ids(tokens: Sequence[int], history: Sequence[int], eos: int,
            multipliers: Sequence[int], sizes: Sequence[int], offsets: Sequence[int]) -> list[list[int]]:
  """Exact Qwen4 64-bit signed n-gram hash (matches modeling_qwen4_moe.py lines 830-902).

  history: prior token IDs for this sequence (oldest to newest); EOS resets rolling window.
  Returns shape [len(tokens), len(sizes)] (16 heads for Qwen4-35B-A3B).
  """
  n_prev = len(multipliers) - 1
  heads_per_order = len(sizes) // n_prev
  previous = [eos] * n_prev
  for tok in history[-n_prev:]:
    previous = [eos] * n_prev if tok == eos else [tok, *previous[:-1]]

  out: list[list[int]] = []
  for tok in tokens:
    mixed = int(tok) * int(multipliers[0])
    ids: list[int] = []
    for order, old in enumerate(previous):
      mixed ^= int(old) * int(multipliers[order + 1])
      signed = ((mixed + (1 << 63)) % (1 << 64)) - (1 << 63)
      base_h = order * heads_per_order
      for h in range(base_h, base_h + heads_per_order):
        ids.append(int(offsets[h]) + (signed % int(sizes[h])))
    out.append(ids)
    previous = [eos] * n_prev if tok == eos else [tok, *previous[:-1]]
  return out


def batch_row_ids(batch_tokens: Sequence[Sequence[int]], batch_histories: Sequence[Sequence[int]],
                  eos: int, multipliers: Sequence[int], sizes: Sequence[int],
                  offsets: Sequence[int]) -> np.ndarray:
  if len(batch_tokens) != len(batch_histories):
    raise ValueError("batch_tokens and batch_histories batch sizes differ")
  rows = [row_ids(toks, hist, eos, multipliers, sizes, offsets) for toks, hist in zip(batch_tokens, batch_histories)]
  return np.asarray(rows, dtype=np.int64)


class _DirectFileReader:
  """O_DIRECT + 4096-aligned pread bypassing Linux OS page cache."""

  def __init__(self, path: Path, use_o_direct: bool = True, align: int = ALIGN_BYTES):
    self.path = Path(path)
    self.align = align
    self.o_direct = False
    flags = os.O_RDONLY
    if use_o_direct and hasattr(os, "O_DIRECT"):
      try:
        self.fd = os.open(str(self.path), flags | os.O_DIRECT)
        self.o_direct = True
      except OSError:
        self.fd = os.open(str(self.path), flags)
    else:
      self.fd = os.open(str(self.path), flags)
    self.file_size = os.fstat(self.fd).st_size
    self._buf_cap = max(align * 4, 16384)
    self._buf = mmap.mmap(-1, self._buf_cap)

  def _ensure_buf(self, need: int) -> None:
    if need <= self._buf_cap:
      return
    new_cap = ((need + self.align - 1) // self.align) * self.align
    self._buf.close()
    self._buf = mmap.mmap(-1, new_cap)
    self._buf_cap = new_cap

  def pread(self, offset: int, length: int) -> bytes:
    if offset < 0 or length < 0 or offset + length > self.file_size:
      raise ValueError(f"Out-of-bounds read: {self.path} offset={offset} length={length} size={self.file_size}")
    if length == 0:
      return b""
    a_start = (offset // self.align) * self.align
    a_end = ((offset + length + self.align - 1) // self.align) * self.align
    a_len = a_end - a_start

    if self.o_direct:
      self._ensure_buf(a_len)
      c_arr = (ctypes.c_char * a_len).from_buffer(self._buf)
      n = _LIBC.pread(self.fd, ctypes.addressof(c_arr), a_len, a_start)
      if n < (offset + length - a_start):
        err = ctypes.get_errno()
        raise OSError(err, f"O_DIRECT pread failed ({self.path}): ret={n}, errno={err}")
      rel = offset - a_start
      return bytes(self._buf[rel:rel + length])

    data = os.pread(self.fd, length, offset)
    if len(data) != length:
      raise OSError(f"Short pread ({self.path}): expected {length}, got {len(data)}")
    if hasattr(os, "posix_fadvise") and hasattr(os, "POSIX_FADV_DONTNEED"):
      try:
        os.posix_fadvise(self.fd, a_start, a_len, os.POSIX_FADV_DONTNEED)
      except OSError:
        pass
    return data

  def close(self) -> None:
    if getattr(self, "_buf", None) is not None:
      self._buf.close()
      self._buf = None
    if getattr(self, "fd", -1) >= 0:
      os.close(self.fd)
      self.fd = -1


class PLEStorage:
  """O_DIRECT + io_uring + S3-FIFO bounded hot-cache PLE storage for Qwen4-35B-A3B.

  Supports flat packed binary files (`ple_packed.bin`) in `nvfp4` (72 B), `mxfp8` (132 B),
  or `bf16` (256 B) format, with zero OS page-cache growth.
  """

  def __init__(self, *, fmt: str, row_dim: int, row_bytes: int, total_rows: int,
               scale2: float = 1.0, max_cache_bytes: int = 2 * 1024 * 1024 * 1024,
               flat_reader: _DirectFileReader, flat_offset: int = 0):
    self.fmt = fmt
    self.row_dim = int(row_dim)
    self.row_bytes = int(row_bytes)
    self.total_rows = int(total_rows)
    self.scale2 = float(scale2)
    self.max_cache_bytes = max(self.row_bytes, int(max_cache_bytes))
    self.max_entries = max(1, self.max_cache_bytes // self.row_bytes)
    self._flat_reader = flat_reader
    self._flat_offset = int(flat_offset)

    # S3-FIFO hot cache (10% probation small queue + 90% main queue + ghost set)
    self._small_cap = max(1, self.max_entries // 10)
    self._main_cap = max(1, self.max_entries - self._small_cap)
    self._ghost_cap = self._main_cap
    self._small_q: deque[int] = deque()
    self._main_q: deque[int] = deque()
    self._ghost_q: deque[int] = deque()
    self._ghost_set: set[int] = set()
    self._freq: dict[int, int] = {}
    self._data: dict[int, bytes] = {}

    self._ring = _IoUringBatchReader() if self._flat_reader.o_direct else None
    self._lock = threading.Lock()
    self.hits = 0
    self.misses = 0
    self.bytes_read_disk = 0

  @classmethod
  def from_flat_file(cls, path: str | Path, *, total_rows: int, fmt: str = "nvfp4",
                     row_dim: int = PLE_ROW_DIM, scale2: float = 1.0,
                     max_cache_bytes: int = 2 * 1024 * 1024 * 1024,
                     use_o_direct: bool = True, flat_offset: int = 0) -> PLEStorage:
    row_bytes = PLE_ROW_BYTES_BY_FMT[fmt]
    reader = _DirectFileReader(Path(path), use_o_direct=use_o_direct)
    expected = flat_offset + total_rows * row_bytes
    if reader.file_size < expected:
      reader.close()
      raise ValueError(f"Flat PLE file too small: {reader.file_size} < {expected}")
    return cls(
      fmt=fmt, row_dim=row_dim, row_bytes=row_bytes, total_rows=total_rows,
      scale2=scale2, max_cache_bytes=max_cache_bytes, flat_reader=reader, flat_offset=flat_offset,
    )

  @classmethod
  def from_packed_dir(cls, packed_dir: str | Path, max_cache_bytes: int = 2 * 1024 * 1024 * 1024,
                      use_o_direct: bool = True) -> PLEStorage:
    root = Path(packed_dir)
    meta = json.loads((root / "ple_packed.json").read_text(encoding="utf-8"))
    return cls.from_flat_file(
      root / meta["bin_file"],
      total_rows=int(meta["total_rows"]),
      fmt=str(meta["fmt"]),
      row_dim=int(meta["row_dim"]),
      scale2=float(meta.get("scale2", 1.0)),
      max_cache_bytes=max_cache_bytes,
      use_o_direct=use_o_direct,
      flat_offset=int(meta.get("flat_offset", 0)),
    )

  @property
  def o_direct_active(self) -> bool:
    return self._flat_reader.o_direct

  @property
  def io_uring_active(self) -> bool:
    return self._ring is not None and self._ring.active

  def _cache_put(self, rid: int, raw: bytes) -> None:
    if rid in self._data:
      self._freq[rid] = min(3, self._freq.get(rid, 0) + 1)
      return
    if rid in self._ghost_set:
      self._ghost_set.discard(rid)
      self._evict_main_if_full()
      self._main_q.append(rid)
      self._freq[rid] = 0
      self._data[rid] = raw
    else:
      self._evict_small_if_full()
      self._small_q.append(rid)
      self._freq[rid] = 0
      self._data[rid] = raw

  def _evict_small_if_full(self) -> None:
    while len(self._small_q) >= self._small_cap:
      cand = self._small_q.popleft()
      if cand not in self._data:
        continue
      if self._freq.get(cand, 0) > 0:
        self._evict_main_if_full()
        self._main_q.append(cand)
        self._freq[cand] = 0
      else:
        del self._data[cand]
        self._freq.pop(cand, None)
        if cand not in self._ghost_set:
          self._ghost_q.append(cand)
          self._ghost_set.add(cand)
          while len(self._ghost_q) > self._ghost_cap:
            old = self._ghost_q.popleft()
            self._ghost_set.discard(old)

  def _evict_main_if_full(self) -> None:
    while len(self._main_q) >= self._main_cap:
      cand = self._main_q.popleft()
      if cand not in self._data:
        continue
      f = self._freq.get(cand, 0)
      if f > 0:
        self._freq[cand] = f - 1
        self._main_q.append(cand)
      else:
        del self._data[cand]
        self._freq.pop(cand, None)

  def lookup_rows_raw(self, row_indices: np.ndarray) -> np.ndarray:
    flat = np.asarray(row_indices, dtype=np.int64).reshape(-1)
    n = int(flat.size)
    rb = self.row_bytes
    out = bytearray(n * rb)
    mv = memoryview(out)
    missing_pos: list[tuple[int, int]] = []
    unique_missing: OrderedDict[int, None] = OrderedDict()

    with self._lock:
      for i, rid_np in enumerate(flat):
        rid = int(rid_np)
        hit = self._data.get(rid)
        if hit is not None:
          self.hits += 1
          self._freq[rid] = min(3, self._freq.get(rid, 0) + 1)
          mv[i * rb:(i + 1) * rb] = hit
        else:
          self.misses += 1
          missing_pos.append((i, rid))
          unique_missing[rid] = None

      if unique_missing:
        # Sort by disk offset & coalesce reads within the same 4 KiB NVMe page
        sorted_rids = sorted(unique_missing.keys())
        fetched: dict[int, bytes] = {}
        fo = self._flat_offset
        fd = self._flat_reader.fd
        if self._ring is not None and self._ring.active and len(sorted_rids) > 1:
          # Coalesce adjacent rows within 12 KiB windows into single io_uring read
          groups: list[list[int]] = []
          for rid in sorted_rids:
            if groups:
              g0 = groups[-1][0]
              span = (rid - g0 + 1) * rb
              a_start = ((fo + g0 * rb) // ALIGN_BYTES) * ALIGN_BYTES
              a_end = ((fo + (rid + 1) * rb + ALIGN_BYTES - 1) // ALIGN_BYTES) * ALIGN_BYTES
              if a_end - a_start <= IO_URING_SLOT_BYTES and (a_end - a_start) <= ALIGN_BYTES * 2 and span <= ALIGN_BYTES * 2:
                groups[-1].append(rid)
                continue
            groups.append([rid])
          jobs = [(fd, fo + g[0] * rb, (g[-1] - g[0] + 1) * rb) for g in groups]
          blobs = self._ring.read_batch(jobs)
          for g, blob in zip(groups, blobs):
            g0 = g[0]
            for rid in g:
              rel = (rid - g0) * rb
              fetched[rid] = blob[rel:rel + rb]
        else:
          for rid in sorted_rids:
            fetched[rid] = self._flat_reader.pread(fo + rid * rb, rb)
        self.bytes_read_disk += len(sorted_rids) * rb
        for rid, raw in fetched.items():
          self._cache_put(rid, raw)
        for i, rid in missing_pos:
          mv[i * rb:(i + 1) * rb] = fetched[rid]

    mv.release()
    return np.frombuffer(out, dtype=np.uint8).reshape(*row_indices.shape, rb).copy()

  def close(self) -> None:
    if self._ring is not None:
      self._ring.close()
      self._ring = None
    self._flat_reader.close()


class PLEPrefetcher:
  """Background producer prefetching PLE chunks for multi-chunk prefill overlap."""

  def __init__(self, storage: PLEStorage, chunk_rids: list[np.ndarray], max_ahead: int = 2):
    self._storage = storage
    self._chunks = chunk_rids
    self._q: queue.Queue[np.ndarray | BaseException | None] = queue.Queue(maxsize=max(1, max_ahead))
    self._stop = threading.Event()
    self._thread: threading.Thread | None = None

  def _worker(self) -> None:
    try:
      for rids in self._chunks:
        if self._stop.is_set():
          return
        arr = self._storage.lookup_rows_raw(rids)
        while not self._stop.is_set():
          try:
            self._q.put(arr, timeout=0.05)
            break
          except queue.Full:
            continue
    except BaseException as exc:
      self._q.put(exc)
    finally:
      self._q.put(None)

  def __enter__(self) -> PLEPrefetcher:
    self._thread = threading.Thread(target=self._worker, daemon=True)
    self._thread.start()
    return self

  def next(self) -> np.ndarray:
    item = self._q.get()
    if isinstance(item, BaseException):
      raise item
    assert item is not None
    return item

  def __exit__(self, *exc) -> None:
    self._stop.set()
    if self._thread is not None:
      self._thread.join(timeout=5.0)
      self._thread = None


def decode_ple_rows_f64(raw_rows: np.ndarray, *, fmt: str, row_dim: int = PLE_ROW_DIM,
                        scale2: float = 1.0) -> np.ndarray:
  """Exact FP64 reference decode of raw PLE rows [..., row_bytes] -> [..., row_dim]."""
  if fmt == "bf16":
    u16 = np.ascontiguousarray(raw_rows).view(np.uint16).reshape(*raw_rows.shape[:-1], row_dim)
    return (u16.astype(np.uint32) << 16).view(np.float32).astype(np.float64)
  if fmt == "mxfp8":
    w = raw_rows[..., :row_dim]
    s = raw_rows[..., row_dim:]
    return dequant_mxfp8(w, s)
  if fmt == "nvfp4":
    code_b = row_dim // 2
    w = raw_rows[..., :code_b]
    s = raw_rows[..., code_b:]
    return dequant_nvfp4(w, s, scale2)
  raise ValueError(f"Unknown PLE format: {fmt}")


def fetch_ple_meta_and_rows_hf(
  tokens: Sequence[int],
  history: Sequence[int] = (),
  local_dir: str | Path | None = None,
  checkpoint: Checkpoint = QWEN4_35B_A3B,
) -> tuple[dict, np.ndarray, np.ndarray]:
  """Zero-large-download helper: fetch Qwen4 Layer 1 PLE metadata & exact BF16 rows via HTTP Range."""
  cfg = fetch_json("config.json", local_dir=local_dir, checkpoint=checkpoint)
  tc = cfg["text_config"]
  eos = tc["eos_token_id"]
  eos = eos[0] if isinstance(eos, list) else int(eos)
  idx = fetch_json("model.safetensors.index.json", local_dir=local_dir, checkpoint=checkpoint)["weight_map"]

  prefix = "model.language_model.layers.1.ple.ple_embedding."
  shards_cache: dict[str, Shard] = {}

  def _shard(name: str) -> Shard:
    sh_name = idx[name]
    if sh_name not in shards_cache:
      shards_cache[sh_name] = Shard(sh_name, local_dir=local_dir, checkpoint=checkpoint)
    return shards_cache[sh_name]

  def _i64(suffix: str) -> list[int]:
    k = prefix + suffix
    return np.frombuffer(_shard(k).tensor_bytes(k), dtype="<i8").tolist()

  multipliers = _i64("layer_multipliers")
  offsets = _i64("ngram_heads_offsets")
  sizes = _i64("ngram_heads_vocab_sizes")

  s0_key = prefix + "ngram_embedding.shard_0.weight"
  rows_per_shard = int(_shard(s0_key).tensor_meta(s0_key)["shape"][0])
  row_dim = int(_shard(s0_key).tensor_meta(s0_key)["shape"][1])
  split_parts = int(tc.get("split_ngram_parts", 128))
  total_rows = rows_per_shard * split_parts

  rids = np.asarray(row_ids(tokens, history, eos, multipliers, sizes, offsets), dtype=np.int64)
  last_rids = rids[-1]
  raw_bf16 = np.empty((len(last_rids), row_dim * 2), dtype=np.uint8)
  for h, rid in enumerate(last_rids.tolist()):
    sp = rid // rows_per_shard
    lr = rid % rows_per_shard
    sk = f"{prefix}ngram_embedding.shard_{sp}.weight"
    raw_bf16[h] = np.frombuffer(_shard(sk).tensor_slice(sk, lr * row_dim * 2, row_dim * 2), dtype=np.uint8)

  meta = {
    "eos": eos,
    "multipliers": multipliers,
    "offsets": offsets,
    "sizes": sizes,
    "rows_per_shard": rows_per_shard,
    "row_dim": row_dim,
    "total_rows": total_rows,
  }
  return meta, rids, raw_bf16


def count_resident_pages(path: Path) -> int:
  """Count Linux OS page-cache resident pages of a file via mincore (0 == zero page cache)."""
  size = path.stat().st_size
  if size == 0:
    return 0
  page_sz = os.sysconf("SC_PAGE_SIZE")
  n_pages = (size + page_sz - 1) // page_sz
  fd = os.open(str(path), os.O_RDONLY)
  try:
    mm = mmap.mmap(fd, size, mmap.MAP_SHARED, mmap.PROT_READ)
    try:
      addr = int(np.frombuffer(mm, dtype=np.uint8).ctypes.data)
      vec = (ctypes.c_ubyte * n_pages)()
      _LIBC.mincore.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.POINTER(ctypes.c_ubyte)]
      _LIBC.mincore.restype = ctypes.c_int
      if _LIBC.mincore(addr, size, vec) != 0:
        raise OSError(ctypes.get_errno(), "mincore failed")
      return sum(1 for b in vec if b & 1)
    finally:
      mm.close()
  finally:
    os.close(fd)
