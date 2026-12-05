"""GB10 unified-memory safe NVMe PLE lookup for Qwen4-35B-A3B.

Supports O_DIRECT + io_uring sorted page-coalesced reads + S3-FIFO bounded hot cache
with zero Linux OS page-cache growth (verified via mincore), parameterized for
Qwen4's row_dim=128 in NVFP4 (72 B/row), MXFP8 (132 B/row), or lossless BF16 (256 B/row).
"""

from __future__ import annotations

from collections import OrderedDict, deque
import ctypes
import ctypes.util
import errno
import json
import mmap
import os
from pathlib import Path
import platform
import queue
import shutil
import subprocess
import sys
import threading
from typing import Callable, Sequence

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
if hasattr(_LIBC, "mincore"):
  _LIBC.mincore.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.POINTER(ctypes.c_ubyte)]
  _LIBC.mincore.restype = ctypes.c_int

_RING_BARRIER_LOCK = threading.Lock()
_RING_ATOMICS_LOCK = threading.Lock()
_RING_ATOMICS_LIB: ctypes.CDLL | None = None
_RING_ATOMICS: tuple[Callable[[int], int], Callable[[int, int], None]] | None = None

_RING_ATOMIC_C_SRC = """\
#include <stdint.h>
uint32_t q4_u32_load_acquire(const uint32_t *p) { return __atomic_load_n(p, __ATOMIC_ACQUIRE); }
void q4_u32_store_release(uint32_t *p, uint32_t v) { __atomic_store_n(p, v, __ATOMIC_RELEASE); }
"""


def _addr_to_int(addr: int | ctypes.c_void_p) -> int:
  return int(addr.value or 0) if isinstance(addr, ctypes.c_void_p) else int(addr)


def _fallback_load_acquire_u32(addr: int | ctypes.c_void_p) -> int:
  with _RING_BARRIER_LOCK:
    return int(ctypes.c_uint32.from_address(_addr_to_int(addr)).value)


def _fallback_store_release_u32(addr: int | ctypes.c_void_p, value: int) -> None:
  with _RING_BARRIER_LOCK:
    ctypes.c_uint32.from_address(_addr_to_int(addr)).value = int(value) & 0xFFFFFFFF


def _bind_ring_atomics_lib(so_path: Path) -> tuple[ctypes.CDLL, Callable[[int], int], Callable[[int, int], None]]:
  lib = ctypes.CDLL(str(so_path))
  load_fn = lib.q4_u32_load_acquire
  load_fn.argtypes = [ctypes.c_void_p]
  load_fn.restype = ctypes.c_uint32
  store_fn = lib.q4_u32_store_release
  store_fn.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
  store_fn.restype = None
  return lib, load_fn, store_fn


def _load_ring_atomics() -> tuple[Callable[[int], int], Callable[[int, int], None]]:
  """Return thread-safe (load_acquire_u32, store_release_u32) on raw uint32 addresses."""
  global _RING_ATOMICS, _RING_ATOMICS_LIB
  if _RING_ATOMICS is not None:
    return _RING_ATOMICS
  with _RING_ATOMICS_LOCK:
    if _RING_ATOMICS is not None:
      return _RING_ATOMICS
    raw_machine = platform.machine() or "unknown"
    machine = "".join(c if c.isalnum() or c in "._-" else "_" for c in raw_machine)
    cache_dir = Path.home() / ".cache" / "qwen4_tinygrad"
    so_path = cache_dir / f"libq4_ring_atomic_{machine}.so"
    if so_path.exists():
      try:
        lib, load_fn, store_fn = _bind_ring_atomics_lib(so_path)
        _RING_ATOMICS_LIB = lib
        _RING_ATOMICS = (load_fn, store_fn)
        return _RING_ATOMICS
      except OSError:
        pass
    compiler = shutil.which("clang") or shutil.which("cc")
    if compiler is not None:
      pid = os.getpid()
      tid = threading.get_ident()
      tmp_c = cache_dir / f".q4_ring_atomic_{machine}_{pid}_{tid}.c"
      tmp_so = cache_dir / f".q4_ring_atomic_{machine}_{pid}_{tid}.so"
      try:
        cache_dir.mkdir(parents=True, exist_ok=True)
        tmp_c.write_text(_RING_ATOMIC_C_SRC, encoding="utf-8")
        env = dict(os.environ)
        env["TMPDIR"] = str(cache_dir)
        subprocess.run(
          [compiler, "-O2", "-shared", "-fPIC", str(tmp_c), "-o", str(tmp_so)],
          check=True,
          stdout=subprocess.DEVNULL,
          stderr=subprocess.DEVNULL,
          timeout=30,
          env=env,
        )
        os.replace(tmp_so, so_path)
        lib, load_fn, store_fn = _bind_ring_atomics_lib(so_path)
        _RING_ATOMICS_LIB = lib
        _RING_ATOMICS = (load_fn, store_fn)
        return _RING_ATOMICS
      except (OSError, subprocess.SubprocessError):
        pass
      finally:
        for p in (tmp_c, tmp_so):
          try:
            p.unlink(missing_ok=True)
          except OSError:
            pass
    _RING_ATOMICS = (_fallback_load_acquire_u32, _fallback_store_release_u32)
    return _RING_ATOMICS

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

  def __init__(self, qd: int = 512, slot_bytes: int = IO_URING_SLOT_BYTES, align: int = ALIGN_BYTES):
    self.qd = int(qd)
    self.align = int(align)
    self.slot_bytes = max(int(slot_bytes), IO_URING_SLOT_BYTES, 2 * self.align)
    self._ring_fd = -1
    self._sq_mm: mmap.mmap | None = None
    self._cq_mm: mmap.mmap | None = None
    self._sqes_mm: mmap.mmap | None = None
    self._bounce_mm: mmap.mmap | None = None
    self._sq_tail = None
    self._sq_tail_addr = 0
    self._sq_mask = 0
    self._sq_arr = None
    self._cq_head = None
    self._cq_head_addr = 0
    self._cq_tail = None
    self._cq_tail_addr = 0
    self._cq_mask = 0
    self._cqes = None
    self._sqes = None
    self._bounce_arr = None
    self._bounce_addr = 0
    self._bounce_mv: memoryview | None = None
    self._load_acquire, self._store_release = _load_ring_atomics()
    self._broken = False
    self.active = False

    if sys.platform != "linux":
      return
    p = _IoUringParams()
    fd = int(_LIBC.syscall(ctypes.c_long(_NR_IO_URING_SETUP), ctypes.c_long(self.qd), ctypes.byref(p)))
    if fd < 0:
      return
    try:
      self._ring_fd = fd
      self.qd = min(self.qd, int(p.sq_entries), int(p.cq_entries))
      sring_sz = int(p.sq_off.array) + int(p.sq_entries) * 4
      cring_sz = int(p.cq_off.cqes) + int(p.cq_entries) * 16
      self._sq_mm = mmap.mmap(fd, sring_sz, mmap.MAP_SHARED, mmap.PROT_READ | mmap.PROT_WRITE, offset=_IORING_OFF_SQ_RING)
      self._cq_mm = mmap.mmap(fd, cring_sz, mmap.MAP_SHARED, mmap.PROT_READ | mmap.PROT_WRITE, offset=_IORING_OFF_CQ_RING)
      self._sqes_mm = mmap.mmap(fd, int(p.sq_entries) * 64, mmap.MAP_SHARED, mmap.PROT_READ | mmap.PROT_WRITE, offset=_IORING_OFF_SQES)
      self._bounce_mm = mmap.mmap(-1, self.qd * self.slot_bytes)

      self._sq_tail = ctypes.c_uint32.from_buffer(self._sq_mm, int(p.sq_off.tail))
      self._sq_tail_addr = ctypes.addressof(self._sq_tail)
      self._sq_mask = int(ctypes.c_uint32.from_buffer(self._sq_mm, int(p.sq_off.ring_mask)).value)
      self._sq_arr = (ctypes.c_uint32 * int(p.sq_entries)).from_buffer(self._sq_mm, int(p.sq_off.array))
      self._cq_head = ctypes.c_uint32.from_buffer(self._cq_mm, int(p.cq_off.head))
      self._cq_head_addr = ctypes.addressof(self._cq_head)
      self._cq_tail = ctypes.c_uint32.from_buffer(self._cq_mm, int(p.cq_off.tail))
      self._cq_tail_addr = ctypes.addressof(self._cq_tail)
      self._cq_mask = int(ctypes.c_uint32.from_buffer(self._cq_mm, int(p.cq_off.ring_mask)).value)
      self._cqes = (_IoUringCqe * int(p.cq_entries)).from_buffer(self._cq_mm, int(p.cq_off.cqes))
      self._sqes = (_IoUringSqe * int(p.sq_entries)).from_buffer(self._sqes_mm)
      self._bounce_arr = (ctypes.c_char * (self.qd * self.slot_bytes)).from_buffer(self._bounce_mm)
      self._bounce_addr = ctypes.addressof(self._bounce_arr)
      self._bounce_mv = memoryview(self._bounce_mm)
      self.active = True
    except OSError:
      self.close()
    except BaseException:
      self.close()
      raise

  def __enter__(self) -> _IoUringBatchReader:
    return self

  def __exit__(self, *exc) -> None:
    self.close()

  def __del__(self) -> None:
    try:
      self.close()
    except Exception:
      pass

  def read_batch(self, jobs: list[tuple[int, int, int]]) -> list[bytes]:
    if self._broken:
      raise OSError(errno.EIO, "io_uring ring disabled after fatal error")
    if not jobs:
      return []
    assert self.active and self._sq_tail is not None and self._sq_arr is not None
    assert self._cq_head is not None and self._cq_tail is not None
    assert self._cqes is not None and self._sqes is not None
    assert self._bounce_mv is not None

    results: list[bytes] = [b""] * len(jobs)
    align = self.align
    slot_sz = self.slot_bytes
    for base in range(0, len(jobs), self.qd):
      chunk = jobs[base:base + self.qd]
      n_sub = len(chunk)
      meta: list[tuple[int, int, int, int]] = []
      sq_tail = int(self._sq_tail.value)
      for s, (fd, off, length) in enumerate(chunk):
        a_off = (off // align) * align
        a_end = ((off + length + align - 1) // align) * align
        a_len = a_end - a_off
        if a_len > slot_sz:
          raise ValueError(f"io_uring read exceeds slot size: {a_len} > {slot_sz}")
        idx = (sq_tail + s) & self._sq_mask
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
        meta.append((s, off - a_off, length, a_len))
      self._store_release(self._sq_tail_addr, (sq_tail + n_sub) & 0xFFFFFFFF)

      submitted = 0
      while submitted < n_sub:
        ret = int(_LIBC.syscall(
          ctypes.c_long(_NR_IO_URING_ENTER), ctypes.c_int(self._ring_fd),
          ctypes.c_uint(n_sub - submitted), ctypes.c_uint(n_sub), ctypes.c_uint(_IORING_ENTER_GETEVENTS),
          ctypes.c_void_p(0), ctypes.c_size_t(0),
        ))
        if ret < 0:
          err = ctypes.get_errno()
          if err == errno.EINTR:
            continue
          self._broken = True
          raise OSError(err, f"io_uring_enter submit failed: {os.strerror(err)}")
        if ret == 0:
          self._broken = True
          raise OSError(errno.EIO, "io_uring_enter submitted 0 SQEs")
        submitted += ret

      cq_head = int(self._cq_head.value)
      while True:
        ready = (int(self._load_acquire(self._cq_tail_addr)) - cq_head) & 0xFFFFFFFF
        if ready >= n_sub:
          break
        need = n_sub - ready
        ret = int(_LIBC.syscall(
          ctypes.c_long(_NR_IO_URING_ENTER), ctypes.c_int(self._ring_fd),
          ctypes.c_uint(0), ctypes.c_uint(need), ctypes.c_uint(_IORING_ENTER_GETEVENTS),
          ctypes.c_void_p(0), ctypes.c_size_t(0),
        ))
        if ret < 0:
          err = ctypes.get_errno()
          if err == errno.EINTR:
            continue
          self._broken = True
          raise OSError(err, f"io_uring_enter wait failed: {os.strerror(err)}")

      consumed = 0
      first_err: OSError | None = None
      try:
        for _ in range(n_sub):
          cqe = self._cqes[(cq_head + consumed) & self._cq_mask]
          s = int(cqe.user_data)
          res = int(cqe.res)
          consumed += 1
          if s < 0 or s >= n_sub:
            if first_err is None:
              first_err = OSError(errno.EIO, f"io_uring invalid user_data={s} for batch size {n_sub}")
            continue
          _, rel, length, _ = meta[s]
          if res < 0:
            err_code = -res
            if first_err is None:
              first_err = OSError(err_code, f"io_uring read failed: {os.strerror(err_code)}")
            continue
          if res < rel + length:
            if first_err is None:
              first_err = OSError(errno.EIO, f"io_uring read short: res={res}, need={rel + length}")
            continue
          b_start = s * slot_sz + rel
          results[base + s] = bytes(self._bounce_mv[b_start:b_start + length])
      finally:
        self._store_release(self._cq_head_addr, (cq_head + consumed) & 0xFFFFFFFF)
      if first_err is not None:
        raise first_err
    return results

  def close(self) -> None:
    self.active = False
    mv = getattr(self, "_bounce_mv", None)
    if mv is not None:
      mv.release()
      self._bounce_mv = None
    self._bounce_arr = None
    self._sq_tail = None
    self._sq_tail_addr = 0
    self._sq_arr = None
    self._cq_head = None
    self._cq_head_addr = 0
    self._cq_tail = None
    self._cq_tail_addr = 0
    self._cqes = None
    self._sqes = None
    for attr in ("_bounce_mm", "_sqes_mm", "_cq_mm", "_sq_mm"):
      mm = getattr(self, attr, None)
      if mm is not None:
        mm.close()
        setattr(self, attr, None)
    fd = getattr(self, "_ring_fd", -1)
    if fd >= 0:
      try:
        os.close(fd)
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
  """O_DIRECT + aligned pread bypassing Linux OS page cache."""

  def __init__(self, path: Path, use_o_direct: bool = True, align: int = ALIGN_BYTES):
    self.path = Path(path)
    self.align = int(align)
    self.o_direct = False
    self.fd = -1
    self._buf: mmap.mmap | None = None
    self._buf_cap = 0
    self._page_size = int(os.sysconf("SC_PAGE_SIZE")) if hasattr(os, "sysconf") else ALIGN_BYTES
    flags = os.O_RDONLY
    if use_o_direct and hasattr(os, "O_DIRECT"):
      try:
        self.fd = os.open(str(self.path), flags | os.O_DIRECT)
        self.o_direct = True
      except OSError:
        self.fd = os.open(str(self.path), flags)
    else:
      self.fd = os.open(str(self.path), flags)
    try:
      self.file_size = os.fstat(self.fd).st_size
      self._buf_cap = max(self.align * 4, 16384)
      self._buf = mmap.mmap(-1, self._buf_cap)
    except BaseException:
      self.close()
      raise

  def __enter__(self) -> _DirectFileReader:
    return self

  def __exit__(self, *exc) -> None:
    self.close()

  def __del__(self) -> None:
    try:
      self.close()
    except Exception:
      pass

  def _ensure_buf(self, need: int) -> None:
    if self._buf is not None and need <= self._buf_cap:
      return
    new_cap = ((need + self.align - 1) // self.align) * self.align
    new_buf = mmap.mmap(-1, new_cap)
    old_buf = self._buf
    self._buf = new_buf
    self._buf_cap = new_cap
    if old_buf is not None:
      old_buf.close()

  def pread(self, offset: int, length: int) -> bytes:
    if self.fd < 0:
      raise RuntimeError("_DirectFileReader is closed")
    if offset < 0 or length < 0 or offset + length > self.file_size:
      raise ValueError(f"Out-of-bounds read: {self.path} offset={offset} length={length} size={self.file_size}")
    if length == 0:
      return b""
    a_start = (offset // self.align) * self.align
    a_end = ((offset + length + self.align - 1) // self.align) * self.align
    a_len = a_end - a_start

    if self.o_direct:
      self._ensure_buf(a_len)
      assert self._buf is not None
      c_arr = (ctypes.c_char * a_len).from_buffer(self._buf)
      base_addr = ctypes.addressof(c_arr)
      need_bytes = offset + length - a_start
      total = 0
      while total < need_bytes:
        remaining = a_len - total
        n = int(_LIBC.pread(self.fd, base_addr + total, remaining, a_start + total))
        if n < 0:
          err = ctypes.get_errno()
          if err == errno.EINTR:
            continue
          raise OSError(err, f"O_DIRECT pread failed ({self.path}): {os.strerror(err)}")
        if n == 0:
          raise OSError(errno.EIO, f"Short O_DIRECT pread ({self.path}): read={total}, need={need_bytes}")
        total += n
      rel = offset - a_start
      return bytes(self._buf[rel:rel + length])

    chunks: list[bytes] = []
    got = 0
    while got < length:
      chunk = os.pread(self.fd, length - got, offset + got)
      if not chunk:
        raise OSError(errno.EIO, f"Short pread ({self.path}): expected {length}, got {got}")
      chunks.append(chunk)
      got += len(chunk)
    data = chunks[0] if len(chunks) == 1 else b"".join(chunks)
    if hasattr(os, "posix_fadvise") and hasattr(os, "POSIX_FADV_DONTNEED"):
      try:
        p_start = (offset // self._page_size) * self._page_size
        p_end = ((offset + length + self._page_size - 1) // self._page_size) * self._page_size
        os.posix_fadvise(self.fd, p_start, p_end - p_start, os.POSIX_FADV_DONTNEED)
      except OSError:
        pass
    return data

  def close(self) -> None:
    buf = getattr(self, "_buf", None)
    if buf is not None:
      buf.close()
      self._buf = None
      self._buf_cap = 0
    fd = getattr(self, "fd", -1)
    if fd >= 0:
      try:
        os.close(fd)
      except OSError:
        pass
      self.fd = -1


# Per-entry Python dict/deque/bytes/int overhead measured via tracemalloc (~132 B on top of raw payload).
PLE_CACHE_ENTRY_OVERHEAD_BYTES = 136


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
    self.entry_overhead_bytes = PLE_CACHE_ENTRY_OVERHEAD_BYTES
    self.effective_entry_bytes = self.row_bytes + self.entry_overhead_bytes
    self.max_cache_bytes = max(self.effective_entry_bytes, int(max_cache_bytes))
    self.max_entries = max(1, self.max_cache_bytes // self.effective_entry_bytes)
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

    self._ring = _IoUringBatchReader(align=self._flat_reader.align) if self._flat_reader.o_direct else None
    self._lock = threading.Lock()
    self._closed = False
    self.hits = 0
    self.misses = 0
    self.bytes_read_disk = 0

  def __enter__(self) -> PLEStorage:
    return self

  def __exit__(self, *exc) -> None:
    self.close()

  def __del__(self) -> None:
    try:
      self.close()
    except Exception:
      pass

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
    return self._ring is not None and self._ring.active and not self._ring._broken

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
      if self._closed:
        raise RuntimeError("PLEStorage is closed")
      for i, rid_np in enumerate(flat):
        rid = int(rid_np)
        if rid < 0 or rid >= self.total_rows:
          raise ValueError(f"Row index out of bounds: {rid} (total_rows={self.total_rows})")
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
        # Sort by disk offset & coalesce reads within the same aligned window
        sorted_rids = sorted(unique_missing.keys())
        fetched: dict[int, bytes] = {}
        fo = self._flat_offset
        fd = self._flat_reader.fd
        used_ring = False
        if self._ring is not None and self._ring.active and not self._ring._broken and len(sorted_rids) > 1:
          ring_align = self._ring.align
          ring_slot = self._ring.slot_bytes
          groups: list[list[int]] = []
          for rid in sorted_rids:
            if groups:
              g0 = groups[-1][0]
              span = (rid - g0 + 1) * rb
              a_start = ((fo + g0 * rb) // ring_align) * ring_align
              a_end = ((fo + (rid + 1) * rb + ring_align - 1) // ring_align) * ring_align
              if a_end - a_start <= ring_slot and (a_end - a_start) <= ring_align * 2 and span <= ring_align * 2:
                groups[-1].append(rid)
                continue
            groups.append([rid])
          jobs = [(fd, fo + g[0] * rb, (g[-1] - g[0] + 1) * rb) for g in groups]
          try:
            blobs = self._ring.read_batch(jobs)
            for g, blob in zip(groups, blobs):
              g0 = g[0]
              for rid in g:
                rel = (rid - g0) * rb
                fetched[rid] = blob[rel:rel + rb]
            used_ring = True
          except OSError:
            if self._ring is not None and self._ring._broken:
              self._ring.close()
              self._ring = None
              fetched.clear()
            else:
              raise
        if not used_ring:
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
    lock = getattr(self, "_lock", None)
    if lock is None:
      return
    with lock:
      self._closed = True
      ring = getattr(self, "_ring", None)
      if ring is not None:
        ring.close()
        self._ring = None
      reader = getattr(self, "_flat_reader", None)
      if reader is not None:
        reader.close()


class PLEPrefetcher:
  """Background producer prefetching PLE chunks for multi-chunk prefill overlap."""

  def __init__(self, storage: PLEStorage, chunk_rids: list[np.ndarray], max_ahead: int = 2):
    self._storage = storage
    self._chunks = chunk_rids
    self._q: queue.Queue[np.ndarray | BaseException | None] = queue.Queue(maxsize=max(1, max_ahead))
    self._stop = threading.Event()
    self._thread: threading.Thread | None = None

  def _put_cancellable(self, item: np.ndarray | BaseException | None) -> bool:
    while not self._stop.is_set():
      try:
        self._q.put(item, timeout=0.05)
        return True
      except queue.Full:
        continue
    return False

  def _worker(self) -> None:
    try:
      for rids in self._chunks:
        if self._stop.is_set():
          return
        arr = self._storage.lookup_rows_raw(rids)
        if not self._put_cancellable(arr):
          return
    except BaseException as exc:
      self._put_cancellable(exc)
    finally:
      if not self._stop.is_set():
        self._put_cancellable(None)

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
    while True:
      try:
        self._q.get_nowait()
      except queue.Empty:
        break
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
  page_sz = os.sysconf("SC_PAGE_SIZE")
  fd = os.open(str(path), os.O_RDONLY)
  try:
    size = os.fstat(fd).st_size
    if size == 0:
      return 0
    n_pages = (size + page_sz - 1) // page_sz
    mm = mmap.mmap(fd, size, mmap.MAP_SHARED, mmap.PROT_READ)
    try:
      addr = int(np.frombuffer(mm, dtype=np.uint8).ctypes.data)
      vec = (ctypes.c_ubyte * n_pages)()
      if _LIBC.mincore(addr, size, vec) != 0:
        err = ctypes.get_errno()
        raise OSError(err, f"mincore failed: {os.strerror(err)}")
      return int(np.count_nonzero(np.frombuffer(vec, dtype=np.uint8) & 1))
    finally:
      mm.close()
  finally:
    os.close(fd)
